# Plan 9b：策略梯度定理与 REINFORCE、baseline 与优势、Actor-critic Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 第二阶段第 6 批（D100：`rl-basics` → `rl-gym` → `pretraining`）的第二份计划，也是 `rl-basics` 模块三份计划（9a、9b、9c）的第二份。9b 写 order 4–6 的三页：策略梯度定理与 REINFORCE、baseline 与优势、Actor-critic，共 16 题。三页是一条推导链：score function → 减一个不依赖动作的 baseline 不改变期望 → baseline 换成学出来的价值、再拿它自举。另外按前沿文件 D 节之后「9b」一条，从 ppo-dpo-grpo、loss-aggregation、latent-reasoning（Task 2）、grpo-variants、rlhf-rlaif（Task 4）、ppo-clip-gae（Task 6）各加一句指过来，9a 的 mdp-bellman、td-q-learning（Task 6）把讲到 actor-critic 的那一句接上链接；loss-aggregation、rlhf-rlaif、ppo-clip-gae、mdp-bellman、td-q-learning 的 `related` 双向加上 9b 的页（被改的页面都是 `reviewed: false`）。

本计划登记一个缩写：`REINFORCE`（`topic: 'policy-gradient'`，Task 2）。做完以后 rl-basics 模块有 6 个知识点、33 道题，首页「RL 基础」的卡片是「6 个知识点 · 33 题」，「手撕代码」是「63 个知识点 · 62 题」。约定见 `.superpowers/sdd/batch1-conventions.md`；本计划的决定追加在那里的「9b 决定」一节（计划作者已经先写好了一版，执行时按实际情况更新）。本计划写成后放在 `docs/superpowers/plans/2026-12-17-plan-9b-policy-gradient.md`。

| 知识点 | order | 图 | 手撕 | 题数 |
|---|---|---|---|---|
| `policy-gradient`（策略梯度定理与 REINFORCE） | 4 | Stepper（`PolicyGradientStepper`，6 步，示意）：词表 {A, B, C}、长度 2 的玩具策略，verifier 判对 5 条回答，$J = 0.49$；对第 1 个 token 的 logits 求梯度，① 精确梯度 → ② score function → ③ 4 条固定样本上的 REINFORCE → ④ 加 KL 惩罚时整条回报和 reward-to-go 的方差 → ⑤ 代理 loss → ⑥ 只在对的回答上做 SFT | 必做，NumPy（测试里用 CPU 的 PyTorch 对照自动求导）：`policy_gradient.py`（`score`、`exact_gradient`、`reinforce`、`token_rewards`、`per_token`、`surrogate_loss`、`sft_on_correct`） | 6 |
| `baseline-advantage`（baseline、优势与方差缩减） | 5 | Explorable（`BaselineExplorer`，示意）：一道题、4 个一步生成完的候选回答（π = 0.4、0.3、0.2、0.1，后两个对）；滑块是常数 baseline $b$ 和组的大小 $G$；左边是方差随 $b$ 的抛物线，标出 0、$\mathbb E[R]$、$b^*$，右边是 $G$ 条回答时留一和减组均值的方差乘上 $G$ | 必做，NumPy：`baseline_advantage.py`（`moments`、`optimal_baseline`、`loo_advantages`、`mean_advantages`、`std_advantages`、`group_moments`） | 5 |
| `actor-critic`（Actor-critic：critic、TD 误差与 n 步回报） | 6 | Explorable（`ActorCriticExplorer`，示意）：8 步的链，每步的 reward 以 1/2 的概率是 1；滑块是 critic 的系统偏差 $\Delta$、噪声 $\sigma$ 和步数 $n$；从 $s_0$ 出发的 $n$ 步回报的偏差平方、方差和均方误差随 $n$ 的曲线，标出均方误差最小的 $n$ | 必做，NumPy：`actor_critic.py`（`td_errors`、`n_step_advantages`、`chain_error`、`critic_step`、`actor_critic`），测试对照 `ppo_clip_gae.gae` | 5 |

**Architecture:**
- **Task 1、3、5 是三张图，各排在用它的知识点之前。**
  - 数据和几何放在 `src/lib/`，是纯函数，用 Vitest 测；组件用 `renderToStaticMarkup` 测。
  - `PolicyGradientStepper` 是 Stepper（`client:visible`），画图的是命名导出的 `PolicyGradientFigure({ step })`；`BaselineExplorer`、`ActorCriticExplorer` 是 Explorable（`client:visible`），画图的是 `BaselinePlot({ b, G })`、`ActorCriticPlot({ offset, sigma, n })`。单元测试直接渲染这三个，不经过按钮和滑块。
- **三张图的数都是精确算的，不用随机数。** 玩具策略穷举 9 条回答；baseline 的例子按每个回答被采到的次数枚举（$G \le 8$）；链按前 $n$ 步 reward 之和（二项分布）和 critic 的噪声 $\varepsilon = \pm 1$ 枚举。TS 和 Python 两边用同一套公式，测试锁同样的读数。只有三个解法的测试里各有一条用 9a 的 `mulberry32` 固定种子采样的检查（样本平均接近精确值、TD(0) 和 actor-critic 收敛），只做区间断言。
- **Task 2、4、6 各写一个知识点：** 解法和 pytest（`solutions/rl-basics/`）、内容（MDX，`src/content/topics/rl-basics/`）、E2E，以及已有页面的指向和 `related`。代码里带 `@hl` 的行和图联动。`actor_critic.py` 从 `mdp_bellman` 导入网格，测试从 `ppo_clip_gae` 导入 `gae`（`pytest.ini` 的 `pythonpath` 已经有 `solutions/alignment-rl`），`pytest.ini` 不用改。
- **模块从 3 页变成 6 页：** 每个页面任务多一页（80 → 81 → 82 → 83 页），模块页、首页、`samples.spec.ts`、`smoke.spec.ts` 都按 `src/content` 自动算，不用改。要跟着改的 spec 只有本计划写的 `policy-gradient.spec.ts`、`baseline-advantage.spec.ts` 和 9a 的 `td-q-learning.spec.ts`（`#related a` 的断言和测试名）。
- **已有页面只加指向、改 `related`：** 一共 34 处「原文 / 改成」。
  - 25 处的原文在 9b 开始以前就在 `main` 上，锚在 19 个位置上：README 的三个固定位置（图组件清单、联动 key 清单、现有的解法）各用 3 次，`src/data/glossary.ts` 的词条列表末尾 1 次，第 2 批、第 3 批页面上的一句或 `related` 各 1 次（ppo-dpo-grpo、loss-aggregation 两处、latent-reasoning、grpo-variants、rlhf-rlaif 两处、ppo-clip-gae 两处），9a 页面上的 6 处各 1 次（mdp-bellman 的 `related` 和一句、td-q-learning 的一句和 `related`、`td-q-learning.spec.ts` 的两行）。
  - 另外 9 处的原文是本计划写的（policy-gradient 的 `related` 两次、baseline-advantage 的一句和 `related`，两个 spec 的 `others` 清单和测试名）。
  - 前一类在末尾「依赖已有页面的原文」一节逐条列出，每条都给了检查命令和对不上时怎么办。`src/styles/viz.css` 另有 3 处「末尾追加」（Task 1、3、5），不用原文。
- **缩写和 `related` 在用到的那个任务里补齐。** 构建检查 `related` 必须双向、指向的知识点必须存在，所以每个任务把两边一起改；反向链接排在新页面写好以后。

**Tech Stack:**
- Astro 7.5（static）+ MDX、React 19（`@astrojs/react`）
- Vitest 4（`react-dom/server` 的 `renderToStaticMarkup`）、Playwright
- Python 3.12+ / pytest 9、NumPy、CPU 的 PyTorch（都是已有的依赖）。`test_policy_gradient.py` 用 `torch` 的自动求导对照代理 loss 的梯度，`test_actor_critic.py` 通过 `ppo_clip_gae.gae` 用到 `torch`；三个解法本身只用 NumPy 和 `math`。计划作者本机的 Python 带 torch 2.12，CI 是 Python 3.13、numpy 2.5.5、pytest 9.2.0、torch 2.15.0，两边都跑过，结果一样；用到的只有 `torch.tensor`、`log_softmax`、`backward` 和 `gae` 里的加减乘，不依赖哪个版本才有的行为。
- 不新增依赖

**相关文档：**
- Spec：`docs/superpowers/specs/2026-12-14-llm-interview-review-site-design.md`。主要看 §3 里 rl-basics 那一行、§5.2 头部字段、§5.3 手撕代码、§7.2 交互组件（Stepper、Explorable）、§7.3 对比规则、§7.4 联动、§9 准确性、§10 质量检查。
- 前沿检索：`.superpowers/sdd/phase2-batch6-rl-basics-frontier.md`。相关的条目：
  - A 节：A4 policy-gradient、A5 baseline-advantage、A6 actor-critic，以及它们引用的 B、C 条目（B1、B3、B5、B11、B12、B13 等）；`rl-gym` 前沿文件 `.superpowers/sdd/phase2-batch6-rl-gym-frontier.md` 的 B25（2610.22263）。
  - D 节：表格的第 4–6 行和表格之后的说明（9b 的反向链接、建议的 `related`、题目 id 前缀 `pg-`、`baseline-`、`ac-`、解法文件名、写作口径、要核对的 [记忆] 条目）。
  - E 节（D101：全部按建议执行）：E4（已有页面只加一句）、E5（缩写）、E6（记号）、E7（顺序）、E8 和 E16（2026 年 6 月以后的论文只放面试追问，带作者自己的限定）、E11（日期和出处）、E13（对比题）、E14（示意数据）。D102 在 `.superpowers/sdd/progress.md`。
- 第 1 批约定和 5a–9a 的决定：`.superpowers/sdd/batch1-conventions.md`（4a 终审的措辞、「5c 审核后确认的事实」里的公式宽度规则、「6a」到「8d 审核后确认的事实」、「9a 决定」，以及「9a 审核后确认的事实（9b 起照用）」）。
- 上一份计划：`docs/superpowers/plans/2026-12-17-plan-9a-mdp-td-bandits.md`，格式、检查顺序和同一个模块的写法都和本计划一样。
- 内容范例：9a 的三页（`src/content/topics/rl-basics/`）、`src/content/topics/alignment-rl/ppo-clip-gae.mdx`（GAE、value model 的写法）、`src/content/topics/alignment-rl/grpo-variants.mdx`（RLOO 和只减均值）、`src/components/viz/Stepper.tsx`、`src/components/viz/Explorable.tsx`、`src/components/viz/BanditExplorer.tsx`（Explorable 的写法）。

**前置条件和分支：** 9a 已经合进 `main`（`d7edfd7`）。控制方从 `main` 建 `plan-9b-policy-gradient` 分支，把本计划作为一个只加这一个文件的文档提交放上去；执行也在这个分支上。计划作者演练和重放用的 base 就是 `d7edfd7`（重放时同样先放了一个只加计划文件的提交）。开始前确认：

```bash
git switch plan-9b-policy-gradient
test -f docs/superpowers/plans/2026-12-17-plan-9b-policy-gradient.md && test -f src/content/topics/rl-basics/mdp-bellman.mdx && test -f src/content/topics/rl-basics/td-q-learning.mdx && test -f src/content/topics/rl-basics/exploration-bandits.mdx && test ! -e src/content/topics/rl-basics/policy-gradient.mdx && test ! -e src/content/topics/rl-basics/baseline-advantage.mdx && test ! -e src/content/topics/rl-basics/actor-critic.mdx && test ! -e src/lib/policy-gradient.ts && test ! -e src/lib/baseline-advantage.ts && test ! -e src/lib/actor-critic.ts && test ! -e solutions/rl-basics/policy_gradient.py && test -f solutions/rl-basics/mulberry32.py && test -f solutions/rl-basics/mdp_bellman.py && command grep -q "^def gae(rewards, values, mask, gamma=1.0, lam=0.95):" solutions/alignment-rl/ppo_clip_gae.py && command grep -q "solutions/alignment-rl" pytest.ini && command grep -qx "title: PPO 细节：clip、GAE 与 value model" src/content/topics/alignment-rl/ppo-clip-gae.mdx && command grep -qx "title: MDP、回报与 Bellman 方程" src/content/topics/rl-basics/mdp-bellman.mdx && command grep -qx "title: TD 学习、Q-learning 与 DQN" src/content/topics/rl-basics/td-q-learning.mdx && [ "$(command grep -c '^reviewed: false$' src/content/topics/alignment-rl/ppo-clip-gae.mdx src/content/topics/alignment-rl/ppo-dpo-grpo.mdx src/content/topics/alignment-rl/grpo-variants.mdx src/content/topics/alignment-rl/rlhf-rlaif.mdx src/content/topics/alignment-rl/loss-aggregation.mdx src/content/topics/reasoning/latent-reasoning.mdx src/content/topics/rl-basics/mdp-bellman.mdx src/content/topics/rl-basics/td-q-learning.mdx | command grep -c ':1$')" = 8 ] && ! command grep -q "term: 'REINFORCE'" src/data/glossary.ts && [ "$(command grep -c 'pgs__\|blx__\|acx__' src/styles/viz.css)" = 0 ] && echo "ready for plan 9b"
```

Expected：打印 `ready for plan 9b`。没有打印就停下，找控制方确认分支。然后按末尾「依赖已有页面的原文」一节的检查命令逐条确认；有对不上的，按那一节的说明处理。

## Design decisions

1. **对比题：三页各一道（E13）。** `pg-vs-sft`（第 ③ 步的 REINFORCE 和第 ⑥ 步只在对的回答上做 SFT）、`baseline-compare`（不减、减 $\mathbb E[R]$、留一、减组均值四种做法的期望和方差）、`ac-compare`（蒙特卡洛回报减 $\hat V$、TD 误差、$n$ 步优势、GAE 四种优势估计，并算一条 3 步的轨迹；前沿文件 A6 把计算题并进了这一道）都是 Stepper 或 Explorable 页的，照 6a–9a 的做法。题干都以「对照本页「图示」一节，」开头。`ac-compare` 里的 GAE 和蒙特卡洛回报减 $\hat V$ 图上只画了 $n = 1$ 和 $n = 8$ 两端，GAE 没有画（「9a 审核后确认的事实」的「对比题对着图没画的东西」）。**要用户在批次审核时确认这三道**：不同意的话改成「概念」题（id、题数不变），对应 spec 里「↑ 回看图示对比」的计数（`.qi__fig`）和 `data-type="对比"` 的计数改成 0；三道都改时题库是概念 116、对比 65。
2. **任务顺序、order 和前缀（E7）。** `PolicyGradientStepper`（Task 1）→ policy-gradient（2）→ `BaselineExplorer`（3）→ baseline-advantage（4）→ `ActorCriticExplorer`（5）→ actor-critic（6）。order 按前沿文件 D 表：4、5、6。题目 id 前缀 `pg-`、`baseline-`、`ac-`；CSS 前缀 `pgs__`、`blx__`、`acx__`（`ac__` 已经是 AnnotatedCode 的前缀，所以 actor-critic 的图用 `acx__`；开始前的检查确认 `viz.css` 里没有这三个前缀）。
3. **三个例子（Task 1、3、5）。**
   - **玩具策略。** 词表 {A, B, C}、长度 2；第 1 个 token 的分布 (0.5, 0.3, 0.2)，第 2 个 token 按第 1 个各一行（A 后 0.6、0.2、0.2，B 后 0.5、0.3、0.2，C 后 0.3、0.1、0.6），logits 取概率的对数；AB、BA、BC、CA、CC 对（$R = 1$），$J = 0.49$。梯度只画第 1 个 token 的 3 个 logit（12 个参数都测）。4 条固定样本 AA、BA、CC、AC，两对两错，让第 ⑥ 步的 SFT 正好是第 ③ 步的估计除以 $\hat p = 0.5$。第 ④ 步给每个 token 加 KL 惩罚 $-\beta \log(\pi / \pi_{\text{ref}})$（$\beta = 0.5$、$\pi_{\text{ref}}$ 均匀），这样 reward 才不只在结尾、reward-to-go 才和整条回报不同；方差指 12 个参数上方差之和，按 π 精确平均（0.755 → 0.732）。页面的「推导」写了反例：每个 token 扣 0.2 时 reward-to-go 反而让方差变大（0.278 → 0.330）。
   - **baseline 的例子。** 一道题、4 个候选回答一步生成完，softmax 的概率 0.4、0.3、0.2、0.1，后两个对；梯度对 4 个 logit 求，方差指协方差矩阵的迹（Greensmith 等 2004 的口径）。$b^* = 0.4143$、$\mathbb E[R] = 0.3$，方差 0.1229、0.1320，不减 0.2430；$G$ 条回答按每个回答被采到的次数枚举（$G \le 8$），留一的方差乘上 $G$ 等于 $0.132 + 0.194/(G - 1)$，减组均值的期望正好是 $(G - 1)/G$ 倍、方差是留一的 $((G - 1)/G)^2$ 倍。
   - **链。** 8 步，每步的 reward 以 1/2 的概率是 1、否则是 0，$\gamma = 1$，$V(s_t) = (8 - t)/2$；critic 在 $s_t$ 的估计是 $V(s_t) + \frac{8-t}{8}(\Delta + \sigma\varepsilon)$，$\varepsilon$ 以 1/2 的概率取 ±1，终点是 0。从 $s_0$ 出发的 $n$ 步回报的偏差是 $\frac{8-n}{8}\Delta$，方差是 $n/4 + (\frac{8-n}{8})^2\sigma^2$；均方误差最小的 $n$ 在 critic 准时是 1，$\Delta = \sigma = 1$ 时是 4（1.5，TD 目标 1.781，蒙特卡洛回报 2），$\Delta = \sigma = 2$ 时是 7；相差不到 $10^{-12}$ 时取小的（$\Delta = 0.8$、$\sigma = 1.6$ 时 $n = 5$、6 打平，取 5，两边的测试都锁）。前沿文件 A6 写的是「每步以概率 $q$ 继续、走到底奖励 1，$V(s_t) = q^{T-t}$」的链；本计划换成每步独立的伯努利 reward：reward 的方差逐步累加、critic 的误差按离终点的距离缩小，偏差和方差都是闭式，$n$ 的折中一眼看得出（记进「9b 决定」）。
4. **图和测试里的数是计划作者按公式算的。** 三张图的读数（$J = 0.49$、(−0.145, 0.063, 0.082)、0.755 → 0.732、1.004 → 2.885；0.4143、0.1229、0.1320、0.2430、0.3260、0.0815；1.5、1.781、2 等）、`pg-softmax-calc`、`baseline-optimal` 的数、`ac-compare` 的 3 步轨迹（reward (0, 0, 1)、$\hat V$ 0.6、0.3、0.9 → TD 误差 (−0.3, 0.6, 0.1)、$n$ 步优势 (−0.3, 0.3, 0.4)、$\lambda = 0.5$ 的 GAE 0.025）和 token 树上的 $A(\text{根}, a) = -0.0125$ 都是计划作者用本计划的代码算的，任务里写明，不当成论文的数。读数只钉不会碰到舍入并列的位数（JS 的 `toFixed` 和 Python 的 `round` 在恰好一半时不同）。三个解法测试里的随机部分（`mulberry32` 种子 2026，见 Architecture）只做区间断言，页面写「固定种子」。
5. **示意（E14）。** 三张图的图注都有「示意」二字，写明数是精确算的、例子是编的；不当成论文的曲线。图里没有截断：三张图的纵轴都放得下所有的值（actor-critic 的纵轴上限在 2、4、8 里按最大值换）。
6. **记号（E6，和 9a 的三页一致）。** 回报写 $R_t$（不写 $G_t$，$G$ 是组的大小）；步长 $\eta$；$\delta_t$ 只表示 TD 误差；真实的优势 $A^\pi$、估计 $\hat A_t$（和 ppo-clip-gae 一样）；LLM 的动作 $y_t$；组的大小 $G$；$b$ 只表示 baseline，所以 actor-critic 页 critic 的系统偏差写 $\Delta$（代码里是 `offset`），噪声 $\sigma$、$\varepsilon$，critic 的误差 $e(s) = \hat V(s) - V^\pi(s)$；$n$ 步回报 $R_t^{(n)}$。policy-gradient 页的 $J$ 是期望回报、$z$ 是 logits；ppo-dpo-grpo 把动作写成 $o_t$，Task 2 加的那句话写明。一页里一个符号一个意思。
7. **baseline 的写法（前沿文件 D 节的写作口径）。** 「无偏」都写对什么无偏：对当前策略 $\pi_\theta$ 下期望回报的梯度 $\nabla J$。不依赖这一步动作的 baseline 不改变期望（可以依赖状态、题目、同组其余的回答，甚至 actor 看不到的信息），依赖动作的会改变（softmax 下多出 $-\pi \odot (b - \mathbb E_\pi b)$，测试锁）。「最优 baseline」写明是让协方差矩阵的迹最小，按 $\|\nabla \log \pi\|^2$ 加权，一般不等于 $\mathbb E[R]$；按单个分量最小化时最优的 $b$ 又不一样（页面说一句）。留一和减组均值正好差 $(G - 1)/G$ 倍（Kool 等 2019 附录 B）。GRPO 除以组内 std 是乘一个随机的倍数，是缩放、不是 baseline，用偏差换方差，不写「更稳定」（和 grpo-variants 的写法一致）。
8. **论文的数都核对过。** 前沿文件标 [记忆] 的条目（Williams 1992、Sutton 等 1999、Greensmith 等 2004、Kool 等 2019、Konda & Tsitsiklis、`A2C` 和 `A3C` 的出处、Sutton & Barto §13.5）都读了原文或出版方的页面；书和没有 arXiv 编号的论文按 doi 或出版方的页面引用（E11），见「核对过的数字」。页面里不写核对不了的数。
9. **缩写（E5，D101）。**
   - 登记 `REINFORCE`（Task 2，`topic: 'policy-gradient'`）。`full` 是 Williams 1992 第 234 页的原话「REward Increment = Nonnegative Factor × Offset Reinforcement × Characteristic Eligibility」。policy-gradient「直觉」里第一次出现时写出这个全称。`GAE`、`TD`、`RLOO`、`GRPO`、`PPO` 已经登记，不动。
   - 正文里不写：`PG`、`VPG`、`IS`、`MC`、`ESS`、`NPG`、`TRPO`、`LOO`、`SC`、`CV`、`SNR`、`PI`、`VI`（policy-gradient 页另外不写 `OOD`、`EOS`、`PMD`、`CPI`、`GPI`、`DP`、`MLE`、`POMDP`、`CG`、`MAB`、`PDL`、`DDQN`），蒙特卡洛、留一、自然策略梯度写中文或全称；`MSE` 没登记，均方误差写中文（图里也是）。每个页面任务的完整检查里有一条 `command grep -nwE` 核对（论文标题里的不算），图的任务也查代码注释。policy-gradient 页的回答 `AA`、`BA` 等在正文和答案里都放进反引号（图注、README 和代码里不受限制）。
   - 只在反引号里写：`A2C`、`A3C`（没登记，actor-critic 的 `summary`、`stats` 是纯文字，写成「异步的 actor-critic」）、`DDPG`、`OTB`、`VC-PPO`、`VAPO`、`TETHER`、`TPPO`、`πPPO`、`PS-PPO`、`WAPO`，以及模型名（`Nemotron-4B`、`Qwen3-4B-Base`、`DeepSeekMath-7B` 等）。题干以反引号开头的那一行（`ac-a3c`）整行加单引号（YAML 的普通标量不能以反引号开头）。
   - 方法名直接写：REINFORCE、ReMax、RLOO、GRPO、Dr. GRPO、VinePPO、GenAC、MaxRL、ProbePO、Score Centering。
   - 标题、`summary`、`stats` 的 `label` 和 `value`、词条的 `full` / `zh` / `desc` 是纯文字（D49）：没有 `$` 公式和反引号，也不能有没登记的全大写词；新词条的 `zh`、`desc` 过了禁用词。
10. **指向和 `related`（9b 做完以后）。** policy-gradient `[mdp-bellman, baseline-advantage, actor-critic, loss-aggregation]`；baseline-advantage `[policy-gradient, actor-critic, rlhf-rlaif]`；actor-critic `[policy-gradient, baseline-advantage, td-q-learning, ppo-clip-gae]`（和前沿文件 D 节末尾建议的一致，policy-gradient 的 trust-region 留给 9c）。已有页面：mdp-bellman 加 policy-gradient（Task 2，3 个）；loss-aggregation 加 policy-gradient（Task 2，4 个）；rlhf-rlaif 加 baseline-advantage（Task 4，5 个）；ppo-clip-gae 加 actor-critic（Task 6，5 个，9a 留下的位置）；td-q-learning 加 actor-critic（Task 6，2 个）。ppo-dpo-grpo（已有 8 个，上限）、grpo-variants（6 个）、latent-reasoning 只加一句、`related` 不改。指向 9c 的页面（importance-sampling、on-off-policy、trust-region、maxent-rl）和还不存在的模块（`rl-gym`、`pretraining`、`sft-peft` 等）只写纯文字，不加链接；9c 和那些模块再换成链接。
11. **2026 年 6 月以后的论文（arXiv 编号 2606 起）严格只放进面试追问（D36、E11、E8、E16）。**
    - 它们不出现在 keyPoints、stats、summary、正文的 `Callout`、「直觉」「推导」、图注和图里的文字里（D39）；只在题目答案里以「**追问…**」开头的段落里出现，限定词照搬摘要，摘要没写的设置写明，作者数写明，都只看了摘要。本计划用到的：policy-gradient 的 2606.29238（3 位作者）、2606.29758（`PS-PPO`，2 位作者）、2606.16154（`WAPO`，9 位作者）；baseline-advantage 的 2609.20807（Score Centering，2 位作者，摘要没写减去的是什么，页面不替它写）、2610.22263（2 位作者，作者自称「note」）；actor-critic 的 2608.16739（3 位作者，摘要没说特权信息是什么）、2610.16794（`TPPO`，9 位作者）、2609.37825（`πPPO`，8 位作者）、2610.24515（ProbePO，5 位作者，NeurIPS 2026 的 workshop 论文）。
    - 2026 年 6 月以前的 2026 年论文可以进正文：2602.02710（MaxRL，v3）、2601.23135（v2）、2602.07078（`OTB`，v2）、2604.10701（GenAC，v2）。
12. **解法的语言。** 三个解法都用 NumPy；`policy_gradient.py` 不 import `torch`，它的测试拿 `torch` 的自动求导对照代理 loss；`actor_critic.py` 从 `mdp_bellman` 导入网格、从 `mulberry32` 取随机数，测试拿 `ppo_clip_gae.gae`（torch）对照 TD 误差、$n$ 步优势和 GAE。表格型的 actor-critic 在 9a 的 4 × 4 网格上跑，起点是格子 12，学到的策略在起点的价值只做区间断言（`np.exp` 依赖平台的 libm）。
13. **写作口径。** 「无偏」写对谁无偏（Design decision 7）；书和论文的结论写「说」「证明」，推测写「认为」，作者自己的限定照搬（GAE 论文说偏差随 $k$ 增大「generally」变小，页面写「一般」；Mei 等的结论只对随机的自然策略梯度、状态价值 baseline 成立；ReMax 的方差缩减只在两臂老虎机、最优动作的概率不超过约 1/2 时证明了，论文自己说最坏情况可能增大方差）；版本不同时标版本（Sutton & Barto §13.5 的 2018 和 2020 两种写法、MaxRL 的 v1 和 v2+、2601.23135 的 v1 和 v2、VinePPO 的 v1 和 v2）；论文的 up to 写「最多」；博客写明是博客（`A2C`）。
14. **已有页面的最小改动（E4、E10）。** 被改的页面都不改 `reviewed`、`updated`；没有 `reviewed: true` 的页面被改（transformer 模块的 11 页一处都不碰）。
    - ppo-dpo-grpo（第 2 批）：「推导」里「**PPO（RLHF 版）。**」那一段的最后加一句，说 $\rho_t = 1$ 时 clip 目标的梯度就是以 $\hat A_t$ 为权重的策略梯度，指向 policy-gradient，并写明那一页把动作写成 $y_t$、本页写 $o_t$（Task 2）。
    - loss-aggregation（第 2 批）：「直觉」第一句后面加括号，说每个 token 的那一项是策略梯度的代理 loss，指向 policy-gradient；`related` 加 policy-gradient（Task 2）。前沿文件写的位置是下一句「汇总的方式决定了每个 token 在梯度里占多大分量：」，那一句以冒号引出列表，加在那里会把列表和引子拆开，所以挪到前一句。
    - latent-reasoning（第 3 批）：`latent-rl` 的答案里「**为什么难做 RL。**」那一段的第一句加括号，说对数导数技巧把梯度写成对采样的期望，指向 policy-gradient（Task 2）。
    - grpo-variants（第 2 批）：「推导」里「**RLOO 和只减均值。**」那一段公式下面「Dr. GRPO 的附录也指出……」那一句后面加一句，指向 baseline-advantage（Task 4）。
    - rlhf-rlaif（第 2 批）：`rlhf-compare` 的答案里「RLAIF 论文用的是带基线的策略梯度」那个括号后面加一句，说它的 baseline 是学出来的价值函数，指向 baseline-advantage；`related` 加 baseline-advantage（Task 4）。
    - ppo-clip-gae（第 2 批，等用户审）：「直觉」第二段的最后加「这就是 actor-critic，见……那一页。」；`related` 加 actor-critic（Task 6）。
    - mdp-bellman（9a）：`related` 加 policy-gradient（Task 2）；`mdp-pi-vi` 的答案里「**LLM 里。**」那一条最后加一句，说 critic 怎么用 TD 误差给 actor 估优势，指向 actor-critic（Task 6）。
    - td-q-learning（9a）：`tdq-dqn-llm` 的答案里「**LLM 里为什么以策略梯度为主。**」下面的第三条最后加一句，说 PPO 也学价值函数、但只拿它当 critic 给策略梯度估优势，指向 actor-critic；`related` 加 actor-critic（Task 6）；`td-q-learning.spec.ts` 的 `#related a` 计数 1 → 2、测试名跟着改。
    - 改了什么都列进「9b 决定」，让用户在批次审核时一起看。
15. **图里文字的宽度和命中（D43、D48）。** 三张图里每类 SVG 文字都由各自的 spec 用 `getBBox` 量过，不出 viewBox、不相碰（表格的列、柱子的标签、图例、刻度、`b*` 和「最小」的标签、链上的节点和 critic 的框）。曲线下面垫一条 10px 宽的透明命中线（`__hit`，`stroke: transparent`）；链上用到的那几段垫一个透明的 `rect.acx__hitbox`；要接鼠标的方块都有填充色。
16. **只读了摘要的论文。** 2026 年 6 月以后的 9 篇和 2604.10701、2602.07078 只用了 arXiv 摘要，措辞照摘要，限定词照搬。其余读了原文或书的相关小节（见「核对过的数字」）；2601.23135、VinePPO、MaxRL 另外查了正文的相关小节。

### 联动 key

| 页面 | key | 图里 | 代码里（`@hl` 行） |
|---|---|---|---|
| policy-gradient | `score` | 第 ② 步的 9 行和读数 | `score` 里 z₁ 那一行 |
| | `exact` | 灰色的柱子和精确值那一行读数（每一步） | `exact_gradient` 里算权重的一行 |
| | `est` | 第 ③ 步的 4 行、第 ③ 和 ⑤ 步的主色柱子和读数 | `reinforce` 里每条的系数 |
| | `rtg` | 第 ④ 步的 9 行、主色柱子和方差那一行 | `per_token` 里第 2 个 token 的系数 |
| | `loss` | 第 ⑤ 步的 4 行和 loss 那一行 | `surrogate_loss` 的 return |
| | `sft` | 第 ⑥ 步留下的 2 行、主色柱子和读数 | `sft_on_correct` 里累加的一行 |
| baseline-advantage | `var` | 左边的抛物线和第 1 行读数 | `moments` 里算方差的一行 |
| | `bstar` | $b^*$ 的点和第 2 行 | `optimal_baseline` 的 return |
| | `loo` | 留一的折线和第 3 行 | `loo_advantages` 的 return |
| | `mean` | 减组均值的折线和第 4 行 | `mean_advantages` 的 return |
| actor-critic | `td` | $n = 1$ 处的灰色小圈、「TD 目标」和第 4 行 | `td_errors` 的 return |
| | `nstep` | 链上用到的几段和 critic 的框、第 1 行 | `n_step_advantages` 里算 $n$ 步回报的一行 |
| | `bias` | 偏差平方的曲线和第 2 行 | `chain_error` 里算偏差的一行 |
| | `var` | 方差的曲线和第 3 行 | `chain_error` 里算方差的一行 |

### 核对过的数字

计划作者和核对 agent 读了原文或出版方的页面（arXiv 的摘要页和 PDF 是 2026-12-17 能取到的版本；Sutton & Barto 读的是作者网站上第 2 版 2020 年修订的 PDF，书页码等于 PDF 页码减 22，§13.3 和 §13.5 另外对照了 2018 年的 PDF）；标「摘要」的只读了 arXiv 摘要页。前沿文件里标 [记忆] 的条目都在下面核对过。**事实核对时请重新读一遍这些小节**，尤其是「最需要核对的事实」（「9b 决定」里列出）。

**书：Sutton & Barto，《Reinforcement Learning: An Introduction》第 2 版**
- §13.1 式 13.2（action preference 上的 softmax）；§13.2 式 13.4、13.5：回合制时 $\nabla J \propto \sum_s \mu(s) \sum_a q_\pi(s, a) \nabla \pi(a \mid s)$，比例常数是回合的平均长度，$\mu$ 是归一化的 on-policy 分布（第 199 页的框）。
- §13.3 REINFORCE 式 13.8；2020 年的版本写「∝」和「expectation is proportional to the gradient」，2018 年的写「=」和「equal」；伪代码里的 $\gamma^t$。§13.4 式 13.10、13.11：baseline「can be any function, even a random variable, as long as it does not vary with a」。
- §13.5 式 13.12–13.14 和第 332 页的伪代码（$I \leftarrow \gamma I$）。2020 年版第 331 页：「the bias in the gradient estimate is not due to bootstrapping as such; the actor would be biased even if the critic was learned by a Monte Carlo method」；2018 年版同一页写的是只当 baseline 用的不算 actor-critic、「only through bootstrapping do we introduce bias」。页面两种都写，标明版本。
- §7.1 式 7.1–7.3（$n$ 步回报、误差缩减性质：期望的最大误差不超过 $\gamma^n$ 倍）。

**policy-gradient**
- Williams 1992（Machine Learning 8(3–4):229–256，doi 10.1007/BF00992696）：第 234 页的更新 $\Delta w_{ij} = \alpha_{ij}(r - b_{ij})e_{ij}$、baseline 在给定 $W$ 和输入时与输出条件独立、缩写的原话、定理 1（$\alpha_{ij}$ 都相同时更新的期望等于 $\alpha \nabla_W \mathbb E\{r \mid W\}$）；§5 回合制的式 11。
- Sutton 等 1999（NIPS 12，第 1057–1063 页，出版方页面）：定理 1（第 1059 页）、没有 $\partial d^\pi / \partial\theta$ 一项、从起点出发时 $d^\pi(s) = \sum_t \gamma^t \Pr\{s_t = s\}$ 是不归一化的折扣权重；同页说 REINFORCE 用 $R_t$ 代替 $Q$。
- 1908.00261（Agarwal 等，v5，JMLR 22(98) 2021）：定理 10，表格型 softmax、精确梯度、$\eta \le (1 - \gamma)^3/8$、起始分布处处为正时渐近收敛到 $V^*$，没有给速度。
- 2402.14740（v2）§2.2：reward 只在结尾给时把整条回答当一个动作。
- 2602.02710（MaxRL，v3）：摘要「prove … first-order approximation」（v1 写的是「observe … lower-order」）、「up to 20×」、在所有测过的模型和任务上 Pareto 占优；§3.1 把 $\log p$ 按 $1 - p$ 展开。
- 2026 年 6 月以后（摘要）：2606.29238（3 位作者：只有结果奖励时每个 token 的优势相同、梯度稀疏随训练加剧、`Nemotron-4B` 和 GSM8K 上有效秩约 2、推出 GRPO 的 baseline 最优的条件但摘要没写条件）、2606.29758（`PS-PPO`，v2，ICML 2026：按题目条件的截断分布、只对前缀反传、重要性权重让截断的估计对整条轨迹的目标无偏）、2606.16154（`WAPO`：只在正优势的回答上更新）。

**baseline-advantage**
- Williams 1992 第 234 页（baseline 的条件）、§8.3（第 245–246 页：方差最小的 baseline 不是平均 reward，Dayan 的模拟只显示略有改善）。
- Greensmith、Bartlett、Baxter 2004（JMLR 5:1471–1530，出版方页面）：§3.5（第 1480 页，方差取协方差矩阵的迹）、定理 11 和 13（方差最小的常数 baseline 按 $\|\nabla \log \mu\|^2$ 加权）、推论 12（用 $\mathbb E_\pi J_\beta$ 多出的方差）、例 1（第 1491 页，两臂时 $b^* = \mu_{u_2}\mathbb E[r \mid u_1] + \mu_{u_1}\mathbb E[r \mid u_2]$）。设置是平均回报和 GPOMDP。
- Kool、van Hoof、Welling 2019（ICLR 2019 的 workshop「Deep RL Meets Structured Prediction」，OpenReview r1lgTGL5DE；线上页面挡了自动访问，读的是 Wayback 的存档）：式 7、8，附录 B 的 $(k - 1)/k$（正文说证明在附录 C，其实在附录 B）。
- 1802.10031（Tucker 等，v3，ICML 2018）、1803.07246（Wu 等，ICLR 2018）：依赖动作的 baseline。
- 2301.06276（Mei 等，NeurIPS 2022）：摘要「the primary effect of the value baseline is to reduce the aggressiveness of the updates rather than their variance」，对象是 on-policy 的随机自然策略梯度和状态价值 baseline。
- 2310.10505（ReMax，v4，ICML 2024）：命题 1（无偏，只要 baseline 和采到的回答独立）、命题 3（两臂老虎机，最优动作的概率不超过约 1/2 时方差更小，论文说最坏情况可能更大）。
- 2402.14740（v2）§2.3：RLOO 归给 Kool 等 2019。2503.20783（Dr. GRPO，v2，COLM 2025）§3.1（除以 std 的题目难度偏差）、附录 A（减组均值和 RLOO 差一个常数倍）。
- 2601.23135（v2）：std 归一化是自适应的梯度，1.5B 上的结果只在 v2 里；2602.07078（`OTB`，v2，摘要）：组大小 4 达到 32 的表现和训练稳定性、token 消耗降低 65% 以上。
- 2026 年 6 月以后（摘要）：2609.20807（2 位作者：训练和推理引擎之间的漂移是主要原因、加性的修正项、0.6B 到 30B、量化下比重要性采样好或持平、可以和重要性采样叠加）、2610.22263（2 位作者：截断、mask 或 clip 以后的重要性加权梯度不再对 reward 的常数平移不变，组均值是样本均值、score centering 是总体均值）。

**actor-critic**
- Konda & Tsitsiklis（NIPS 12，第 1008–1014 页，出版方页面）：摘要（两个时间尺度、critic 是线性的 TD 学习、critic 的特征张成由 actor 的参数化决定的子空间）、第 1013 页的步长条件（actor 比 critic 慢）。
- Sutton 等 1999 第 1058 页：用满足一定条件的近似价值函数，可以从经验得到梯度的无偏估计。
- 1506.02438（GAE，v6，ICLR 2016）：式 10（$V = V^{\pi,\gamma}$ 时 TD 误差是 $A^{\pi,\gamma}$ 的无偏估计）、式 11–15（$k$ 步优势，偏差「generally」随 $k$ 变小）、式 16–18。
- 1602.01783（`A3C`，v2，ICML 2016）：§4（一台机器上的多个 CPU 线程、Hogwild! 式的更新、不用经验回放、并行的 actor 承担经验回放的稳定作用）、第 4 页的优势估计（$k \le t_{\max}$）、共享除输出层以外的层；补充材料第 8 节（16 个线程、不用 GPU、$t_{\max} = 5$、熵系数 0.01）。
- OpenAI 博客「OpenAI Baselines: ACKTR & A2C」（2017-08-18）：同步、确定性，等每个 actor 跑完一段再平均更新；更能用好 GPU；「performs better than our asynchronous implementations」（开头一句写的是「gives equal performance」）。
- 1509.02971（`DDPG`，v6，ICLR 2016）：确定性策略梯度的 actor-critic，连续动作，经验回放和目标网络。
- 2410.01679（VinePPO，v2，ICML 2025）：摘要（value network 对期望回报的估计常常很差、比较候选步骤时几乎不比随机好、up to 3.0x 的墙钟时间）、§4 式 5（从中间状态采 $K$ 条续写）、图 8b（5 个候选的下一步，大部分训练时间接近随机）、§7（`DeepSeekMath 7B`、MATH、256 次采样当真值，PPO 的 value network 到 65%，VinePPO 70% 到 90%）。
- 2604.10701（GenAC，v2，4 位作者，摘要）。
- 2026 年 6 月以后（摘要）：2608.16739（特权 value function、`TETHER`）、2610.16794（`TPPO`：log-odds 上的加性更新，`Qwen3-4B-Base` +7.0、`Qwen3-8B-Base` +8.4，是数学推理的综合分、相对 PPO）、2609.37825（`πPPO`：同一道题已验证的成功和失败回答当对比证据，小得多的 critic 也有效）、2610.24515（ProbePO：18 组里 16 组最高，和 VinePPO 比六个 benchmark 都更高、端到端训练时间少 76%）。
- **计划作者自己算的（不是论文的数）：** 三张图的全部读数；`pg-softmax-calc`（更新一次以后的 0.303、0.604、0.164 等）、`baseline-optimal`（两个动作时的 $b^*$ 和例子里的数）、`ac-compare` 的 3 步轨迹、token 树上的 $-0.0125$；解法测试里 TD(0) 的最大误差 0.0881、actor-critic 学到的 0.2907（最优 0.2975、均匀策略 −0.4136）。

### 维度表和公式的余量

计划作者在演练树（`d7edfd7` 加 Task 1–6 的提交）上用 `npx astro preview --port 4393 --host 127.0.0.1` 量过（执行时换成 4399）；表格余量是 1280 宽时表格容器宽减去表格按 `max-content` 排开的宽度，公式余量是每个 `.katex-display` 的 `clientWidth` 减去 `.katex-html > .katex-base` 的总宽，答案全部展开；代码块是每个 `pre` 和 AnnotatedCode 的 `.ac__code` 的 `scrollWidth − clientWidth`：

| 页面 | 表格余量（1280） | display 公式 | 最小余量（1280） | 390 页面横向溢出 | 390 会滚动的公式 | 1280 会滚动的代码块 |
|---|---|---|---|---|---|---|
| policy-gradient | 没有表格 | 8 | 410px | 0 | 无 | 无 |
| baseline-advantage | 没有表格 | 7 | 412px | 0 | 无 | 无 |
| actor-critic | 没有表格 | 7 | 475px | 0 | 无 | 无 |

亮暗两种主题一样。三页都没有 `\qquad`。390 上三页的 AnnotatedCode 在自己的框里横向滚动（229px、258px、323px），页面没有横向溢出。

被改的已有页面（只加了一句或 `related`，量出来和改之前一样）：ppo-dpo-grpo 表格余量 98px（760 − 662），4 个公式最小余量 64px，390 上原来就有 3 个横向滚动的公式；grpo-variants 表格余量 94px（760 − 666），6 个公式最小 125px，390 上原来就有 5 个滚动的公式；rlhf-rlaif 表格余量 193px（760 − 567），4 个公式最小 92px，390 上原来就有 4 个；latent-reasoning 表格余量 54px（760 − 706），2 个公式最小 515px；loss-aggregation 3 个公式最小 506px；ppo-clip-gae 4 个公式最小 358px，390 上原来就有 2 个（52px、19px）；mdp-bellman 7 个最小 426px、td-q-learning 6 个最小 416px，390 上都不滚动。1280 上 ppo-dpo-grpo（65px）、loss-aggregation（48px）、ppo-clip-gae（136px）的 AnnotatedCode 超出，是改动之前就有的（D62 的全站清单，D89），本计划只改这几页的文字和 `related`，不碰代码；其余被改的页面 1280 上 `pre` 和 AnnotatedCode 都不滚动。

## Global Constraints

- **端口：** 绝不使用、也不探测 4321 端口（本机另有一个无关的服务）。
  - E2E 只用这一种方式运行：`env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`。只跑某个文件时在后面加路径，例如 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/actor-critic.spec.ts`。4399 是 6a–9a 执行时用的端口；控制方指定别的端口时，全文的 4399 一起换（计划作者演练时用的是 4393）。
  - E2E 测的是 `dist/`，改了代码或内容要先 `npm run build`。
  - Playwright 的 `webServer` 会复用已经在这个端口上的服务：跑 E2E 前先停掉自己开的 preview，否则测到的是旧的 `dist`。同一个检查出口只占一个端口；端口上已经有别人的服务时换一个空端口，不要动别人的进程。
  - 跑完用 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 确认没有输出，也就是没有残留进程。停服务只停自己开的，按自己启动时记下的、或 `lsof` 查到的自己那个进程的 PID 停（`astro preview` 在有的终端里会自己转到后台，`Ctrl+C` 停不掉时按 PID 停；进程名显示成 `node …/astro.mjs preview`）。别的代理可能同时在 4393–4398 上跑服务，那些进程一律不碰。跑完也查一下有没有自己留下的无头 Chromium。
  - 只监听本机：预览用 `npx astro preview --port 4399 --host 127.0.0.1`，不绑定 `0.0.0.0`。
- **shell：** 有的环境里 `grep`、`find` 被包了一层 shell 函数、在代理里会失败，所以本计划的命令都写 `command grep`、`command find`。macOS 的 `sed -i` 要写成 `sed -i ''`。
- **每个任务的检查顺序：** `npm run typecheck` → `npx vitest run` → `npm run test:py`（和 CI 版本的 Python，见下） → `npm run build` → E2E 全量 → 题数和措辞的 `command grep`、`papers` 的核对。每一步的预期输出写在任务里。只加单元测试的任务也跑 E2E 全量：它的数字应该不变。本地 E2E 全量大约 3 分钟。机器负载很高时，偶尔有和本计划无关的测试在 `page.goto` 或点击上超时；单独重跑那个 spec 能过的，不算失败。
- **依赖：** 不新增任何 npm 或 Python 依赖。
- **日志和备份：** 写进 `.superpowers/sdd/9b-logs/`（`.superpowers/` 已经 gitignore；开始前 `mkdir -p .superpowers/sdd/9b-logs`），不要只放在 `/tmp`。这个目录里已经有计划作者演练时的日志和快照（`rec/`、`tmpl/`、`work/`、`bak-*/`、`shots/`、`t*-*.log`、几个脚本和两份核对笔记），不用管，备份文件的名字（`*.py.bak`、`*.ts.bak`、`*.tsx.bak`）和它们不冲突。
- **测量工具就地运行：** `.superpowers/sdd/tools/measure.mjs`、`pre-scroll.mjs` 在仓库根目录直接 `node .superpowers/sdd/tools/…` 运行，不要拷进仓库根目录。
- **Python：** 用 `npm run test:py`，有 `.venv/` 就用里面的 Python。不要往全局 Python 里 `pip install`。只跑一个文件时在后面加路径：`npm run test:py -- solutions/rl-basics/test_actor_critic.py`。
  - CI 是 Python 3.13、numpy 2.5.5、pytest 9.2.0、torch 2.15.0。本机有 CI 版本的 venv 时（计划作者用的是 `/private/tmp/p8d-t215`），每个任务的完整检查也用它跑一遍 `python -m pytest`；没有就跳过，在报告里说。本计划的测试不依赖哪个版本的库才有的行为（见 Tech Stack）。
  - 做「确认测试抓得住典型的错误」那几步时，先执行 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`，并在命令前加 `PYTHONDONTWRITEBYTECODE=1`：同一秒内改了文件、文件大小又没变时，Python 会用旧的 `.pyc`。加 `-o addopts=` 能看到失败的测试名。
  - 这几步改的文件都还没提交：恢复要靠备份，**不要用 git 的检出或还原命令恢复文件**，那会把同一任务里其他还没提交的修改也一起冲掉。改之前 `cp <文件> .superpowers/sdd/9b-logs/<文件名>.bak`，看完 `cp` 回来，再用 `cmp` 确认和备份一样。
  - 变异检查和完整检查不要同时跑（AnnotatedCode 在构建时读解法文件）。
- **import 路径：**
  - `src/lib/**` 和 `src/components/viz/**` 用相对路径（`../../lib/actor-critic`），因为 Vitest 没有 `@/` 别名；
  - MDX 和 `.astro` 用 `@/`；
  - 解法和测试按模块名 import：`from policy_gradient import …`、`from baseline_advantage import …`、`from actor_critic import …`、`from mulberry32 import mulberry32`、`from mdp_bellman import …`、`from ppo_clip_gae import gae`。
- **内容规则：**
  - 界面和正文用中文，技术术语保留英文。只用公开资料，网站对整个互联网公开。使用包容性用语。
  - 新页面的头部：`reviewed: false`、`updated: 2026-12-17`；不用 YAML 锚点和 `<<:` 合并键。被改的已有页面不改 `updated`，也不改 `reviewed`。
  - YAML 的普通标量（不加引号的字符串）里不能有「空格 + 冒号 + 空格」，也不能以反引号开头（这样的行整行加单引号）。keyPoints 不能以反引号开头，最多 5 条（schema 的上限）。
  - `related` 只能指向已经存在的知识点，而且必须双向，最多 8 个。构建检查，`samples.spec.ts` 也查。每个任务结束时都要双向成立。
  - 正文的二级标题只有 `## 直觉`、`## 图示`、`## 推导`、`## 手撕`，按这个顺序（`samples.spec.ts` 查）。「面试追问」和「论文」由页面自动生成。
  - 题目 `id` 用 kebab-case、全站唯一，前缀：`pg-`、`baseline-`、`ac-`。
  - 题目 `type` ∈ 概念 / 对比 / 计算 / 开放 / 手撕。答案是 Markdown + KaTeX。正文和答案都**不用表格**，用列表。
  - 「对比」题只写本页图示里真的画出来的对比，题干以「对照本页「图示」一节，」开头（用「，」不用「：」）：每道对比题都会出现「↑ 回看图示对比」。
  - 论文的 `year` 用 arXiv 编号的年份（`1602.01783` 是 2016，`2604.10701` 是 2026）；没有 arXiv 编号的书、期刊论文、会议论文和博客写 `url`（doi 或出版方的页面）和发表的年份，和 arXiv 的条目一起按年份排。`papers` 里的 arXiv 条目按 id 排序，标题和别的页面已有的写法一致（Sutton & Barto 第 2 版、Williams 1992、2402.14740、2310.10505 在用到的几页写法相同）。页面里按 id 引用的论文都进 `papers`（每个页面任务的完整检查里有一条命令核对），没引用的不进。
  - **2026 年 6 月以后的论文（D36）：** 见 Design decision 11。本计划里的内容已经按这个要求写好，照抄即可，不要自行增补数字。
  - keyPoint 写单篇论文的结论时带上 arXiv 号。
  - 全大写缩写（至少两个大写字母）必须已经登记在 `src/data/glossary.ts`，否则构建失败。代码、公式、反引号、链接地址、MDX 组件的属性、论文标题里的不算；头部的 `title`、`summary`、`keyPoints`、`stats` 的 `label` 和题目都要算。本计划登记的见 Design decision 9。每个新登记的缩写在正文里第一次出现时写出全称或中文（词表的弹出说明不算）。
  - **写作口径：** 见 Design decision 7、13。
  - 措辞（4a 终审）：
    - 乘一个小于 1 的数写「乘上 x」或「降到原来的 1/x」，不写「缩小 x 倍」「少 x 倍」；完整检查里的 `command grep` 查「缩小」「少…倍」（同一行里先有「少」后有「倍」就会命中，所以同一段里写倍数时不用「少」，「至少」也算）；倍数写「系数是它的 x 倍」「正好是它的 (G − 1)/G 倍」，不写「比它大 x 倍」；
    - 引用别的页面写「〈页面标题〉那一页」，引用本页写「本页「〈节名〉」一节」，不写「下一题」，也不用「一节」指别的页面；
    - 正文里的数学符号放进 `$…$`，代码标识符放进反引号（`n_step_advantages`、`optimal_baseline`）；
    - 一句话里不出现两个全角冒号（页面标题里的冒号也算，所以 keyPoints 里不按标题指别的页面；「Actor-critic：critic、TD 误差与 n 步回报」「PPO 细节：clip、GAE 与 value model」这两个标题各带一个冒号，引用它的那一句里不能再有别的全角冒号，两个标题要分成两句）。每个页面任务的完整检查里有一条命令核对。
  - 「6a」到「9a 审核后确认的事实」照用：给写作者看的话不要漏进页面（「窗口内」「带作者的限定」「计划作者」「计划正文」「区域外」）；限定词要同步；注释跟着正文改；2026 年 6 月以后的论文 id 也不进图注和图里的字（D39）；多个版本时标版本；公式记号全页一致，常见的符号（$\gamma$、$R_t$、$J$）也在本页第一次出现时说一句是什么；孪生实现两边都有能区分方案的测试，并列的规则两边都钉住；人工看一遍要做全四种（1280 / 390 × 亮 / 暗）加悬停；事实核查改了一句，全页找同一说法的兄弟句；百分点和百分比分开写；标题、`summary`、`stats`、词条是纯文字（D49）；数值性质写清条件；颜色词两个主题都成立（写「颜色淡」、主色、警示色、灰色，不写「越深 / 越浅」「浅色」「全白」）；比较的对象照论文；每页自己定义符号；结论还是推测看论文自己怎么说；理由归给说这句话的论文；指向别页时目标页要真的讲到，而且用目标页自己的说法；新加的指针会把目标页的记号冲突带出来，加之前读一遍目标页用到的同一批符号；答案里的代码块和 AnnotatedCode 在 1280 不横向滚；测试里每个 `max(...)`、`min(...)`、argmax 两边都走到，并列取小的有测试；组件测试每一步断言没有 `<!-- -->`；版本相关的库行为不进测试和正文，除非写明版本；曲线之间的「一直高于」「从第几步起」逐点查过；上界写「不超过」；一条测试里有多次导航和点按时加 `test.slow()`；测试改了，README 和页面「测试要查的」跟着改。
  - 引用的页面标题要和页面头部的 `title` 完全一致：「PPO 细节：clip、GAE 与 value model」「PPO、DPO 与 GRPO」「GRPO 变体：RLOO / Dr. GRPO / DAPO / GSPO / CISPO」「token 级与序列级 loss 聚合」「熵塌缩与 clip-higher」，9a 的「MDP、回报与 Bellman 方程」「TD 学习、Q-learning 与 DQN」，以及本计划的三页「策略梯度定理与 REINFORCE」「baseline、优势与方差缩减」「Actor-critic：critic、TD 误差与 n 步回报」。
  - 指向还没有的页面和模块只写纯文字，不加链接（Design decision 10）。
  - 手机上的行内代码：正文里不要写很长的行内代码。`smoke.spec.ts` 在 390 宽下检查每一页有没有横向溢出。
  - 公式宽度（5c 的教训）：1280 宽下不能有被截断的公式；不要用 `\qquad` 把两个式子连成一行；答案里的公式要短；公式里的中文 `\text{…}` 也算宽度；量每个 display 的余量是不是负的，不要只看能不能滚动。
  - 代码块宽度（7c、8a 的教训）：答案里的代码块和 AnnotatedCode 在 1280 上不能横向滚动（`scrollWidth − clientWidth ≤ 0`），注释写短、不要对齐注释，长的一行拆成两行；每个页面任务的量宽度一步用 `pre-scroll.mjs` 核对。
  - MDX 里组件属性不能出现 `>`（例如 `=>`、`->`）。正文里公式以外不要写 `{`、`}`。
- **代码：**
  - 手撕代码用 `# @step:n`、`# @hl:key`、`# @region:main` / `# @endregion` 标记；⚠️ 和 💡 的注释各占一行。
  - 一个页面里的 `data-hl` key 不重复（三页的 key 见「联动 key」）。
- **图：**
  - 颜色只用 `src/styles/tokens.css` 的变量。文字只用 `--text`、`--text-2`、`--accent`、`--warn-text`；主色方块上的字用 `--on-accent`。本计划没有新的文字和背景组合，`tests/unit/contrast.test.ts` 不用改。
  - CSS 只追加到 `src/styles/viz.css` 末尾，不改已有规则。类名前缀：`pgs__`（Task 1）、`blx__`（Task 3）、`acx__`（Task 5）。
  - HTML 元素（读数的行）要能高亮，就在自己那一节里写 `[data-hl-on]` 的规则；SVG 元素用全站的通用规则（`--link-hl` 的描边）。
  - 要接鼠标的 SVG 方块不要 `fill: none`（接不到指针事件）：用表面色或主色的底填充；细线加透明的命中线（Design decision 15）。
  - SVG 里的文字宽度要实测（D43）：见 Design decision 15。
  - React 组件里相邻的文字节点之间，`renderToStaticMarkup` 会插入 `<!-- -->`：一段文字里有变量时，用一个模板字符串写成一个文字节点，或者把变量放进自己的元素（组件已经这样写了）。
  - 组件单元测试用 `renderToStaticMarkup`。E2E 只用 `toHaveText` / `toContainText` / 计数 / 属性 / 计算样式断言，不比较 HTML。
  - 手机上的点击：E2E 在 390 的项目里用 `tap`，不用 `click`（`viz-helpers.ts` 的 `point()` 已经这样做）。Stepper 和 Explorable 用 `hydrate()` 等水合以后再操作。
  - 测试要能区分方案：每个任务的「确认测试抓得住典型的错误」一步写了换一种实现时应该失败的测试（依赖动作的 baseline、留一和组均值对调、reward-to-go 和整条回报对调、$n$ 步回报差一步、critic 更新的符号反了，都在里面）。
  - 每张图都要在 1280×800 和 390×844 下、亮色和暗色主题下各看一遍（Task 2、4、6 的「人工看一遍」）。
- **修改已有文件：** 每处修改都写成「原文 / 改成」两个代码块。
  - 原文在文件里恰好出现一次，可能只是一行里的一段（例如 README 的长段落、答案里的一句）。
  - 代码块末尾的换行只是排版，不算在原文里；原文是一整句时，替换只换这一句。
  - 用编辑工具做精确替换，不要凭印象重写整段。
  - 「末尾追加（前面空一行）」是在文件末尾先加一个空行，再加代码块的内容和一个换行（代码块的第一行不是空行）。
  - 原文是 9b 之前就有的那些，对不上时按「依赖已有页面的原文」一节处理。
- **网址：** 线上地址是 `/llm-knowledge/<module>/<id>/`，本地 preview 的 base 是 `/`。E2E 里写相对路径（`rl-basics/actor-critic/`）。
- **分支与提交：** 在 `plan-9b-policy-gradient` 分支上工作，每个任务一个提交，提交信息逐字使用任务里给的。`git add` 只加任务里列出的文件（不要 `git add -A`；`node_modules` 可能是符号链接）。git 的用户名和 noreply 邮箱已经配好，不要改 git config。不要 push、不要合并，由控制方合并和部署。
- **评审快照：** 评审要拷一份树时，`node_modules` 用 `cp -cR` 克隆，不要软链（「7a 审核后确认的事实」）；同时跑的两个评审用不同端口。

---

## File Structure

| 文件 | 职责 | 任务 |
|---|---|---|
| `src/lib/policy-gradient.ts`、`src/components/viz/PolicyGradientStepper.tsx`、`tests/unit/policy-gradient.test.tsx`（新） | 玩具策略、精确梯度、score、REINFORCE、reward-to-go、代理 loss、SFT，policy-gradient 的 Stepper | 1 |
| `src/styles/viz.css`（末尾追加） | `pgs__`、`blx__`、`acx__` 各一节 | 1、3、5 |
| `solutions/rl-basics/policy_gradient.py` + `test_policy_gradient.py`（新） | 同一个玩具策略上的 score function、精确梯度、REINFORCE、reward-to-go、代理 loss、SFT（NumPy；测试用 torch 对照） | 2 |
| `src/content/topics/rl-basics/policy-gradient.mdx`、`tests/e2e/policy-gradient.spec.ts`（新；Task 4、6 加 `related`，改 spec 的清单和测试名） | 知识点内容和 E2E | 2 |
| `src/data/glossary.ts`（改） | 登记 `REINFORCE` | 2 |
| `src/content/topics/alignment-rl/ppo-dpo-grpo.mdx`、`loss-aggregation.mdx`、`src/content/topics/reasoning/latent-reasoning.mdx`、`src/content/topics/rl-basics/mdp-bellman.mdx`（改） | 一句指向；loss-aggregation、mdp-bellman 加 `related` | 2 |
| `src/lib/baseline-advantage.ts`、`src/components/viz/BaselineExplorer.tsx`、`tests/unit/baseline-advantage.test.tsx`（新） | 单状态 4 动作的精确方差、$b^*$、留一和减组均值，baseline-advantage 的 Explorable | 3 |
| `solutions/rl-basics/baseline_advantage.py` + `test_baseline_advantage.py`（新） | 同一套算法（NumPy） | 4 |
| `src/content/topics/rl-basics/baseline-advantage.mdx`、`tests/e2e/baseline-advantage.spec.ts`（新；Task 6 加一句和 `related`，改 spec 的清单和测试名） | 知识点内容和 E2E | 4 |
| `src/content/topics/alignment-rl/grpo-variants.mdx`、`rlhf-rlaif.mdx`（改） | 一句指向；rlhf-rlaif 加 `related` | 4 |
| `src/lib/actor-critic.ts`、`src/components/viz/ActorCriticExplorer.tsx`、`tests/unit/actor-critic.test.tsx`（新） | 8 步的链、critic 的误差、$n$ 步回报的偏差和方差，actor-critic 的 Explorable | 5 |
| `solutions/rl-basics/actor_critic.py` + `test_actor_critic.py`（新） | TD 误差、$n$ 步优势、链的偏差和方差、TD(0) 的 critic、表格型的 actor-critic（NumPy；测试对照 `ppo_clip_gae.gae`） | 6 |
| `src/content/topics/rl-basics/actor-critic.mdx`、`tests/e2e/actor-critic.spec.ts`（新） | 知识点内容和 E2E | 6 |
| `src/content/topics/alignment-rl/ppo-clip-gae.mdx`、`src/content/topics/rl-basics/mdp-bellman.mdx`、`td-q-learning.mdx`、`tests/e2e/td-q-learning.spec.ts`（改） | 一句指向；ppo-clip-gae、td-q-learning 加 `related`，spec 跟着改 | 6 |
| `README.md`（改） | 图组件、联动 key、现有的解法 | 1–6 |

## 预期的数字

**基线：** 计划作者在 `d7edfd7` 的副本上跑了一遍完整检查，又在上面逐个任务演练、再在另一份新副本上从头重放了一遍：typecheck 退出码 0、Vitest 102 个文件 825 个测试、pytest 590（本机的 Python 和 CI 版本的 venv 一样）、80 页（79 个 `index.html` 加 404）、E2E `1091 passed`、`11 skipped`、题库 354 道（概念 107、对比 65、计算 60、开放 68、手撕 54），首页「RL 基础」的卡片是「3 个知识点 · 17 题」，「手撕代码」是「60 个知识点 · 59 题」。和「9a 决定」里的终态一样。

> 分支在 9b 开始前如果又有提交改了测试的个数，下表每一格按同样的差值平移；**增量**（最后一列）不变。开始前先跑一次完整检查，记下实际的基线。

每个任务结束时：

| 任务结束后 | Vitest（文件 / 测试） | pytest | 页面 | E2E passed / skipped | 题库 | 增量从哪来 |
|---|---|---|---|---|---|---|
| 开始前（`d7edfd7`） | 102 / 825 | 590 | 80 | 1091 / 11 | 354 | — |
| Task 1 | 103 / 839 | 590 | 80 | 1091 / 11 | 354 | `policy-gradient.test.tsx` 14 个 |
| Task 2 | 103 / 839 | 605 | 81 | 1109 / 11 | 360 | `test_policy_gradient.py` 15 个；`policy-gradient.spec.ts` 8 个 × 2 个项目 + samples 2 个 |
| Task 3 | 104 / 853 | 605 | 81 | 1109 / 11 | 360 | `baseline-advantage.test.tsx` 14 个 |
| Task 4 | 104 / 853 | 626 | 82 | 1127 / 11 | 365 | `test_baseline_advantage.py` 21 个；`baseline-advantage.spec.ts` 8 × 2 + 2 |
| Task 5 | 105 / 861 | 626 | 82 | 1127 / 11 | 365 | `actor-critic.test.tsx` 8 个 |
| Task 6 | 105 / 861 | 643 | 83 | 1145 / 11 | 370 | `test_actor_critic.py` 17 个；`actor-critic.spec.ts` 8 × 2 + 2 |

skipped 一直是 11：新的 spec 不写只在一个项目里跑的 `test.skip`。CI 版本的 venv 上 pytest 的数和本机一样。被改的 spec（`td-q-learning.spec.ts`、Task 4 和 6 改的 `policy-gradient.spec.ts`、Task 6 改的 `baseline-advantage.spec.ts`）只改断言和测试名，个数不变。

**站点级的数字：**
- 题库：Task 2 后 360 道（概念 110、对比 66、计算 61、开放 68、手撕 55），Task 4 后 365 道（111、67、62、69、56），Task 6 后 370 道（概念 113、对比 68、计算 62、开放 70、手撕 57）。9b 加了 16 道：policy-gradient 6（概念 3，计算、对比、手撕各 1）、baseline-advantage 5（概念、计算、对比、开放、手撕各 1）、actor-critic 5（概念 2，对比、开放、手撕各 1）。
- 首页卡片：「RL 基础」从「3 个知识点 · 17 题」到 Task 2 后「4 个知识点 · 23 题」、Task 4 后「5 个知识点 · 28 题」、Task 6 后「6 个知识点 · 33 题」；「手撕代码」从「60 个知识点 · 59 题」到 Task 2 后「61 个知识点 · 60 题」、Task 4 后「62 个知识点 · 61 题」、Task 6 后「63 个知识点 · 62 题」（三页都有 `## 手撕` 一节和一道手撕题）；其他模块不变。
- 模块页 `/rl-basics/`：Task 6 后 6 张卡片，policy-gradient 写「6 道面试题 · 含手撕」，baseline-advantage、actor-critic 写「5 道面试题 · 含手撕」。
- E2E 里的这些数字由 `tests/e2e/content.ts` 在测试时读 `src/content` 算出，不用手改测试；Task 2、4、6 的完整检查用 `command grep` 核对一次题数。

---

## Tasks

### Task 1: policy-gradient 的分步图（`PolicyGradientStepper`）

**推荐模型：** standard（数都按公式精确算；和 Task 2 的 NumPy 是同一个策略、同一组样本）

**Files:**
- Create: `src/lib/policy-gradient.ts`、`src/components/viz/PolicyGradientStepper.tsx`、`tests/unit/policy-gradient.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `pgs__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`Stepper`（`label`、`steps: StepDef[]`、`children(step)`）、`Board`。
- Produces：
  - `src/lib/policy-gradient.ts`：策略 `PG_VOCAB`（`['A', 'B', 'C']`）、`PG_P1`（`[0.5, 0.3, 0.2]`）、`PG_P2`（3 × 3，第 i 行接在第 i 个 token 后面）、`PG_CORRECT`（`['AB', 'BA', 'BC', 'CA', 'CC']`）、`PG_SAMPLES`（`['AA', 'BA', 'CC', 'AC']`）、`PG_BETA`（0.5）、`PG_ANSWERS`（AA 到 CC 的 9 条）；类型 `PgGrad`（`{ z1: number[]; z2: number[][] }`，参数和梯度都用它）；`pgInitLogits()`（logits 取概率的对数）、`pgLogSoftmax(z)`、`pgIndex(y)`、`pgReward(y)`、`pgLogProb(th, y)`、`pgProb(th, y)`、`pgObjective(th, R?)`（J）、`pgScore(th, y)`、`pgExact(th, R?)`、`pgReinforce(th, samples, shift?, R?)`、`pgTokenRewards(th, y, beta?)`（`[r₁, r₂]`）、`pgObjectiveKl(th, beta?)`（J_β）、`pgPerToken(th, y, toGo, beta?)`、`pgVariance(th, est)`（`{ variance, mean }`，12 个 logit 上的方差之和，按 π 精确平均）、`pgSurrogate(th, samples, shift?)`、`pgSft(th, samples)`；图 `PgPanel`、`pgPanel(step)`（`{ exact, est }`，都是 z₁ 的 3 个分量，第 ①、② 步 `est` 是 `null`）；几何 `PG`（`W` 320、`H` 196、四列的横坐标 `COL_Y` 12、`COL_P` 42、`COL_R` 76、`COL_C` 96，第一行 `ROW0` 26、行高 `ROW_H` 15，行底 `ROW_X` 6、`ROW_W` 196，柱子三组的中心 `BAR_CX` 232、264、296，宽 `BAR_W` 11，零线 `ZERO_Y` 88，每 1.0 的高度 `PER` 120，图例 `LEGEND_Y` 178）、`pgRowY(n)`、`pgBar(v)`（`{ y, h }`）；格式 `pgFmt(v, digits?)`（真正的负号，绝对值不到半个末位写 0）、`pgVec(v, digits?)`。
  - `src/components/viz/PolicyGradientStepper.tsx`：默认导出 `PolicyGradientStepper()`（页面里 `client:visible`），具名导出 `PolicyGradientFigure({ step })`、`PG_STEP_DEFS`（6 步）。`div.pgs[data-step]`；表的行 `g.pgs__row[data-y]`（4 条样本从第 ③ 步起加 `pgs__row--sample`，对的回答加 `pgs__row--ok`），行里 `rect` 和 `text.pgs__y`、`pgs__p`、`pgs__r`、`pgs__c`，表头 `text.pgs__head`；柱子 `g.pgs__exact[data-hl="exact"]` 里 3 个 `rect.pgs__bar--exact[data-k]`，第 ③ 步起 `g.pgs__est` 里 3 个 `rect.pgs__bar--est[data-k]`；零线 `line.pgs__zero`、刻度 `text.pgs__tick`、图例 `g.pgs__legend`；读数 `div.pgs__read` 里的 `p.pgs__line`，`b[data-v]` 是 `J`、`exact`（第 ①）、`mean0`、`exact`（第 ②）、`est`、`exact`（第 ③）、`Jb`、`exact`、`full`、`rtg`（第 ④）、`L`、`L1`、`est1`（第 ⑤）、`sft`、`phat`、`glog`（第 ⑥）。
  - 联动 key：`score`（第 ② 步的 9 行和读数）、`exact`（灰色的柱子和精确值那一行读数，每一步都有）、`est`（第 ③ 步的 4 行、第 ③ 和 ⑤ 步的主色柱子和读数）、`rtg`（第 ④ 步的 9 行、主色柱子和方差那一行）、`loss`（第 ⑤ 步的 4 行和 loss 那一行）、`sft`（第 ⑥ 步留下的 2 行、主色柱子和读数）。Task 2 的 `policy_gradient.py` 用同样的六个 key（`score` 里 z₁ 那一行、`exact_gradient` 里算权重的一行、`reinforce` 里每条的系数、`per_token` 里第 2 个 token 的系数、`surrogate_loss` 的 return、`sft_on_correct` 里累加的一行）。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/policy-gradient.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { PG_STEP_DEFS, PolicyGradientFigure } from '../../src/components/viz/PolicyGradientStepper';
import {
  PG,
  PG_ANSWERS,
  PG_P1,
  PG_P2,
  PG_SAMPLES,
  pgBar,
  pgExact,
  pgFmt,
  pgInitLogits,
  pgLogProb,
  pgObjective,
  pgObjectiveKl,
  pgPanel,
  pgPerToken,
  pgProb,
  pgReinforce,
  pgReward,
  pgRowY,
  pgScore,
  pgSft,
  pgSurrogate,
  pgTokenRewards,
  pgVariance,
  pgVec,
  type PgGrad,
} from '../../src/lib/policy-gradient';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const th = pgInitLogits();
const r3 = (v: number[]) => v.map((x) => +x.toFixed(3));
const flat = (g: PgGrad) => [...g.z1, ...g.z2.flat()];
/** 第 k 个参数（0–2 是 z₁，3–11 是 z₂ 按行）加上 h */
function bump(g: PgGrad, k: number, h: number): PgGrad {
  const z1 = [...g.z1];
  const z2 = g.z2.map((row) => [...row]);
  if (k < 3) z1[k] += h;
  else z2[Math.floor((k - 3) / 3)][(k - 3) % 3] += h;
  return { z1, z2 };
}
/** 中心差分 */
const fd = (f: (g: PgGrad) => number) => Array.from({ length: 12 }, (_, k) => (f(bump(th, k, 1e-6)) - f(bump(th, k, -1e-6))) / 2e-6);
/** 按 π 精确平均一个单条样本的估计 */
const expect9 = (est: (y: string) => PgGrad) =>
  PG_ANSWERS.reduce((t, y) => t.map((v, k) => v + pgProb(th, y) * flat(est(y))[k]), new Array(12).fill(0));

describe('the toy policy', () => {
  it('the logits are log probabilities, the 9 answers add up to one, and J = 0.49', () => {
    expect(PG_ANSWERS).toEqual(['AA', 'AB', 'AC', 'BA', 'BB', 'BC', 'CA', 'CB', 'CC']);
    expect(PG_ANSWERS.reduce((t, y) => t + pgProb(th, y), 0)).toBeCloseTo(1, 12);
    expect(pgProb(th, 'AA')).toBeCloseTo(PG_P1[0] * PG_P2[0][0], 12);
    expect(pgProb(th, 'CB')).toBeCloseTo(0.02, 12);
    expect(pgObjective(th)).toBeCloseTo(0.49, 12);
    expect(PG_ANSWERS.filter((y) => pgReward(y) === 1)).toEqual(['AB', 'BA', 'BC', 'CA', 'CC']);
  });

  it('the score is one-hot minus the probabilities, token by token, and has mean zero under π', () => {
    const s = pgScore(th, 'BA');
    expect(s.z1.map((v) => +v.toFixed(12))).toEqual([-0.5, 0.7, -0.2]);
    expect(s.z2[1].map((v) => +v.toFixed(12))).toEqual([0.5, -0.3, -0.2]);
    expect(s.z2[0]).toEqual([0, 0, 0]);
    expect(s.z2[2]).toEqual([0, 0, 0]);
    for (const v of expect9((y) => pgScore(th, y))) expect(Math.abs(v)).toBeLessThan(1e-12);
  });

  it('the exact gradient equals finite differences of J on all 12 logits, and P1 times (V − J) on z1', () => {
    const g = flat(pgExact(th));
    const num = fd((x) => pgObjective(x));
    g.forEach((v, k) => expect(v, `logit ${k}`).toBeCloseTo(num[k], 8));
    expect(r3(pgExact(th).z1)).toEqual([-0.145, 0.063, 0.082]);
    // 第 1 个 token 是 A、B、C 以后的期望 reward 是 0.2、0.7、0.9
    expect(pgExact(th).z1[2]).toBeCloseTo(0.2 * (0.9 - 0.49), 12);
    expect(r3(pgExact(th).z2[0])).toEqual([-0.06, 0.08, -0.02]);
  });
});

describe('the estimators', () => {
  it('REINFORCE on the 4 fixed samples, and its average over π is the exact gradient, with or without a constant added to R', () => {
    expect(r3(pgReinforce(th, PG_SAMPLES).z1)).toEqual([-0.25, 0.1, 0.15]);
    expect(r3(pgReinforce(th, PG_SAMPLES, 1).z1)).toEqual([-0.25, 0.05, 0.2]);
    const exact = flat(pgExact(th));
    for (const shift of [0, 1, -0.4]) {
      const m = expect9((y) => pgReinforce(th, [y], shift));
      m.forEach((v, k) => expect(v, `shift ${shift}, logit ${k}`).toBeCloseTo(exact[k], 12));
    }
  });

  it('with a per-token KL penalty, reward-to-go and the full return have the same mean, the gradient of J_β, and 0.755 against 0.732 variance', () => {
    expect(pgObjectiveKl(th)).toBeCloseTo(0.388, 3);
    const num = fd((x) => pgObjectiveKl(x));
    const full = pgVariance(th, (y) => pgPerToken(th, y, false));
    const rtg = pgVariance(th, (y) => pgPerToken(th, y, true));
    rtg.mean.forEach((v, k) => expect(v, `logit ${k}`).toBeCloseTo(num[k], 7));
    full.mean.forEach((v, k) => expect(v, `logit ${k}`).toBeCloseTo(num[k], 7));
    expect(full.variance.toFixed(3)).toBe('0.755');
    expect(rtg.variance.toFixed(3)).toBe('0.732');
    // z₁ 的部分两种做法一样：第 1 个 token 乘的都是 r₁ + r₂
    expect(pgPerToken(th, 'BA', true).z1).toEqual(pgPerToken(th, 'BA', false).z1);
    expect(pgTokenRewards(th, 'AA')[0].toFixed(4)).toBe('-0.2027');
  });

  it('with the outcome reward only, reward-to-go is the full return', () => {
    for (const y of PG_ANSWERS) expect(pgPerToken(th, y, true, 0)).toEqual(pgPerToken(th, y, false, 0));
    expect(pgVariance(th, (y) => pgPerToken(th, y, true, 0)).variance.toFixed(4)).toBe('0.6319');
  });

  it('the surrogate loss is 1.004 (2.885 with R + 1), and its gradient with R held fixed is minus the REINFORCE estimate', () => {
    expect(pgSurrogate(th, PG_SAMPLES).toFixed(3)).toBe('1.004');
    expect(pgSurrogate(th, PG_SAMPLES, 1).toFixed(3)).toBe('2.885');
    for (const shift of [0, 1]) {
      const num = fd((x) => pgSurrogate(x, PG_SAMPLES, shift));
      flat(pgReinforce(th, PG_SAMPLES, shift)).forEach((v, k) => expect(-v, `shift ${shift}, logit ${k}`).toBeCloseTo(num[k], 8));
    }
  });

  it('SFT on the correct samples is the estimate over p̂ = 0.5, and the grey bars of step 6 are ∇J / J', () => {
    const sft = flat(pgSft(th, PG_SAMPLES));
    flat(pgReinforce(th, PG_SAMPLES)).forEach((v, k) => expect(sft[k]).toBeCloseTo(v / 0.5, 12));
    expect(r3(pgSft(th, PG_SAMPLES).z1)).toEqual([-0.5, 0.2, 0.3]);
    expect(r3(pgPanel(5).exact)).toEqual([-0.296, 0.129, 0.167]);
  });
});

describe('the figure', () => {
  it('the bars of each step', () => {
    expect(pgPanel(0).est).toBeNull();
    expect(pgPanel(1).est).toBeNull();
    expect(r3(pgPanel(2).est!)).toEqual([-0.25, 0.1, 0.15]);
    expect(r3(pgPanel(3).exact)).toEqual([-0.232, 0.099, 0.133]);
    expect(r3(pgPanel(3).est!)).toEqual([-0.282, 0.11, 0.172]);
    expect(r3(pgPanel(4).est!)).toEqual([-0.25, 0.05, 0.2]);
    expect(r3(pgPanel(5).est!)).toEqual([-0.5, 0.2, 0.3]);
  });

  it('bars grow up from the zero line when positive and down when negative, and every bar and row stays on the board', () => {
    expect(pgBar(0.25)).toEqual({ y: PG.ZERO_Y - 30, h: 30 });
    expect(pgBar(-0.5)).toEqual({ y: PG.ZERO_Y, h: 60 });
    for (let s = 0; s < 6; s++) {
      const { exact, est } = pgPanel(s);
      for (const v of [...exact, ...(est ?? [])]) {
        const b = pgBar(v);
        expect(b.y).toBeGreaterThan(20);
        expect(b.y + b.h).toBeLessThan(158);
      }
    }
    expect(pgRowY(8) + 4).toBeLessThan(PG.H);
  });

  it('numbers use a true minus sign and round tiny values to 0', () => {
    expect(pgFmt(-0.145)).toBe('−0.145');
    expect(pgFmt(1e-17)).toBe('0');
    expect(pgFmt(-0.0004)).toBe('0');
    expect(pgFmt(0.3, 1)).toBe('0.3');
    expect(pgVec([0.5, -0.3, -0.2], 1)).toBe('(0.5, −0.3, −0.2)');
  });

  it('renders six steps, the readouts of each, and no stray comment nodes', () => {
    expect(PG_STEP_DEFS).toHaveLength(6);
    const want: Record<string, string>[] = [
      { J: '0.490', exact: '(−0.145, 0.063, 0.082)' },
      { mean0: '(0, 0, 0)', exact: '(−0.145, 0.063, 0.082)' },
      { est: '(−0.250, 0.100, 0.150)', exact: '(−0.145, 0.063, 0.082)' },
      { Jb: '0.388', exact: '(−0.232, 0.099, 0.133)', full: '0.755', rtg: '0.732' },
      { L: '1.004', L1: '2.885', est1: '(−0.250, 0.050, 0.200)' },
      { sft: '(−0.500, 0.200, 0.300)', phat: '0.5', glog: '(−0.296, 0.129, 0.167)' },
    ];
    for (let s = 0; s < 6; s++) {
      const html = renderToStaticMarkup(<PolicyGradientFigure step={s} />);
      expect(html, `step ${s}`).not.toContain('<!-- -->');
      expect(html).toContain(`data-step="${s}"`);
      expect(count(html, /class="pgs__row[ "]/g)).toBe(9);
      expect(count(html, /pgs__bar--exact/g)).toBe(3);
      expect(count(html, /pgs__bar--est/g)).toBe(s >= 2 ? 3 : 0);
      for (const [k, v] of Object.entries(want[s])) expect(html, `step ${s} ${k}`).toContain(`data-v="${k}">${v}</b>`);
    }
  });

  it('marks the 4 samples from step 3 on, and gives each step its own linked rows and bars', () => {
    const rows = (s: number, key: string) => count(renderToStaticMarkup(<PolicyGradientFigure step={s} />), new RegExp(`<g class="pgs__row[^"]*" data-y="[A-C]{2}" data-hl="${key}"`, 'g'));
    const html = (s: number) => renderToStaticMarkup(<PolicyGradientFigure step={s} />);
    expect(count(html(1), /pgs__row--sample/g)).toBe(0);
    for (const s of [2, 3, 4, 5]) expect(count(html(s), /pgs__row--sample/g), `step ${s}`).toBe(4);
    expect(rows(1, 'score')).toBe(9);
    expect(rows(2, 'est')).toBe(4);
    expect(rows(3, 'rtg')).toBe(9);
    expect(rows(4, 'loss')).toBe(4);
    expect(rows(5, 'sft')).toBe(2);
    expect(html(5)).toContain('data-y="BA" data-hl="sft"');
    expect(html(5)).toContain('data-y="CC" data-hl="sft"');
    expect(html(3)).toContain('<g class="pgs__est" data-hl="rtg">');
    expect(html(4)).toContain('<g class="pgs__est" data-hl="est">');
    expect(html(5)).toContain('<g class="pgs__est" data-hl="sft">');
    expect(html(0)).not.toContain('data-hl="score"');
    // 第 ④ 步的一列是第 1 个 token 的 KL 惩罚 r₁：A 开头 −0.20、B 开头 0.05、C 开头 0.26
    expect(html(3)).toContain('<text class="pgs__c" x="96" y="26">−0.20</text>');
    expect(html(3)).toContain('<text class="pgs__c" x="96" y="146">0.26</text>');
    // 第 ⑤ 步的一列是样本的 log π，不是样本的那几行空着
    expect(html(4)).toContain('>−2.303</text>');
    expect(count(html(4), /<text class="pgs__c" x="96" y="\d+"><\/text>/g)).toBe(5);
  });

  it('the log probabilities of the samples', () => {
    expect(PG_SAMPLES.map((y) => pgLogProb(th, y).toFixed(3))).toEqual(['-1.204', '-1.897', '-2.120', '-2.303']);
  });
});
```

读数都是计划作者按公式算的（Design decision 4），Task 2 的 pytest 锁同样的数。几个能手算：$J = 0.10 + 0.15 + 0.06 + 0.06 + 0.12 = 0.49$；第 1 个 token 是 A、B、C 以后的期望 reward 是 $0.2$、$0.7$、$0.9$，所以 $\partial J / \partial z_1 = \pi_1 \odot (V - J) = (0.5 \times (-0.29),\ 0.3 \times 0.21,\ 0.2 \times 0.41) = (-0.145, 0.063, 0.082)$；4 条样本里对的是 BA、CC，score 的 z₁ 部分是 $(-0.5, 0.7, -0.2)$ 和 $(-0.5, -0.3, 0.8)$，加起来除以 4 是 $(-0.25, 0.1, 0.15)$。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/policy-gradient.test.tsx`
Expected：`Test Files  1 failed (1)`，`Error: Cannot find module '../../src/components/viz/PolicyGradientStepper'`（或 `../../src/lib/policy-gradient`）。

- [ ] **Step 3: 策略、梯度、估计和几何**

新建 `src/lib/policy-gradient.ts`：

```ts
/**
 * policy-gradient 页的玩具策略：词表 {A, B, C}、长度 2，第 1 个 token 一组 logits z₁，第 2 个 token 按第 1 个 token 各一行 logits z₂。
 * 9 条回答可以全部枚举，所以精确的梯度、score function、REINFORCE 的估计、reward-to-go 的方差、代理 loss 和只在对的回答上做 SFT
 * 都按公式精确算出；和 solutions/rl-basics/policy_gradient.py 是同一套算法。
 */

export const PG_VOCAB = ['A', 'B', 'C'] as const;
/** 第 1 个 token 的分布 */
export const PG_P1 = [0.5, 0.3, 0.2];
/** 第 2 个 token 的分布，第 i 行接在第 i 个 token 后面 */
export const PG_P2 = [
  [0.6, 0.2, 0.2],
  [0.5, 0.3, 0.2],
  [0.3, 0.1, 0.6],
];
/** verifier 判对的 5 条回答（reward 1，其余 0） */
export const PG_CORRECT = ['AB', 'BA', 'BC', 'CA', 'CC'];
/** 图里固定的 4 条样本 */
export const PG_SAMPLES = ['AA', 'BA', 'CC', 'AC'];
/** 第 ④ 步每个 token 的 KL 惩罚的系数，参考策略是均匀分布 */
export const PG_BETA = 0.5;

/** 9 条回答，按 AA、AB、……、CC 的顺序 */
export const PG_ANSWERS = PG_VOCAB.flatMap((a) => PG_VOCAB.map((b) => a + b));

/** 一个点上的梯度：z₁ 的 3 个分量和 z₂ 的 3 × 3 */
export interface PgGrad {
  z1: number[];
  z2: number[][];
}

/** 图里的策略：logits 取概率的对数，softmax 以后正好是 PG_P1、PG_P2 */
export function pgInitLogits(): PgGrad {
  return { z1: PG_P1.map(Math.log), z2: PG_P2.map((row) => row.map(Math.log)) };
}

export function pgLogSoftmax(z: number[]): number[] {
  const m = Math.max(...z);
  const s = z.map((v) => v - m);
  const lse = Math.log(s.reduce((t, v) => t + Math.exp(v), 0));
  return s.map((v) => v - lse);
}

export function pgIndex(y: string): [number, number] {
  return [PG_VOCAB.indexOf(y[0] as 'A'), PG_VOCAB.indexOf(y[1] as 'A')];
}

export function pgReward(y: string): number {
  return PG_CORRECT.includes(y) ? 1 : 0;
}

const zeros = (): PgGrad => ({ z1: [0, 0, 0], z2: [0, 1, 2].map(() => [0, 0, 0]) });
const axpy = (g: PgGrad, c: number, s: PgGrad): PgGrad => ({
  z1: g.z1.map((v, k) => v + c * s.z1[k]),
  z2: g.z2.map((row, i) => row.map((v, k) => v + c * s.z2[i][k])),
});
const scale = (g: PgGrad, c: number): PgGrad => axpy(zeros(), c, g);

/** log π(y) = log π(y₁) + log π(y₂ | y₁) */
export function pgLogProb(th: PgGrad, y: string): number {
  const [i, j] = pgIndex(y);
  return pgLogSoftmax(th.z1)[i] + pgLogSoftmax(th.z2[i])[j];
}

export function pgProb(th: PgGrad, y: string): number {
  return Math.exp(pgLogProb(th, y));
}

/** J = Σ_y π(y) R(y)，枚举 9 条回答 */
export function pgObjective(th: PgGrad, R: (y: string) => number = pgReward): number {
  return PG_ANSWERS.reduce((t, y) => t + pgProb(th, y) * R(y), 0);
}

/** score function：log softmax 对 logits 的梯度是 one-hot 减概率；第 2 个 token 只动 z₂ 的第 y₁ 行 */
export function pgScore(th: PgGrad, y: string): PgGrad {
  const [i, j] = pgIndex(y);
  const p1 = pgLogSoftmax(th.z1).map(Math.exp);
  const p2 = pgLogSoftmax(th.z2[i]).map(Math.exp);
  const g = zeros();
  g.z1 = p1.map((p, k) => (k === i ? 1 : 0) - p);
  g.z2[i] = p2.map((p, k) => (k === j ? 1 : 0) - p);
  return g;
}

/** 精确的梯度：∇J = Σ_y π(y) R(y) ∇log π(y) */
export function pgExact(th: PgGrad, R: (y: string) => number = pgReward): PgGrad {
  return PG_ANSWERS.reduce((g, y) => axpy(g, pgProb(th, y) * R(y), pgScore(th, y)), zeros());
}

/** REINFORCE：样本上 (R + shift) ∇log π 的平均 */
export function pgReinforce(th: PgGrad, samples: string[], shift = 0, R: (y: string) => number = pgReward): PgGrad {
  return scale(
    samples.reduce((g, y) => axpy(g, R(y) + shift, pgScore(th, y)), zeros()),
    1 / samples.length,
  );
}

/** 每个 token 的 reward：KL 惩罚 −β log(π / π_ref)（π_ref 均匀），结果奖励加在第 2 个 token 上；惩罚当成数，不对它求导 */
export function pgTokenRewards(th: PgGrad, y: string, beta = PG_BETA): [number, number] {
  const [i, j] = pgIndex(y);
  const r1 = -beta * (pgLogSoftmax(th.z1)[i] + Math.log(3));
  const r2 = -beta * (pgLogSoftmax(th.z2[i])[j] + Math.log(3)) + pgReward(y);
  return [r1, r2];
}

/** 带 KL 惩罚的目标 J_β = Σ_y π(y)(r₁ + r₂) */
export function pgObjectiveKl(th: PgGrad, beta = PG_BETA): number {
  return PG_ANSWERS.reduce((t, y) => {
    const [r1, r2] = pgTokenRewards(th, y, beta);
    return t + pgProb(th, y) * (r1 + r2);
  }, 0);
}

/** 单条样本的估计：第 1 个 token 的 score 乘 r₁ + r₂；第 2 个 token 的乘 r₂（reward-to-go）或 r₁ + r₂（整条的回报） */
export function pgPerToken(th: PgGrad, y: string, toGo: boolean, beta = PG_BETA): PgGrad {
  const [r1, r2] = pgTokenRewards(th, y, beta);
  const s = pgScore(th, y);
  const c2 = toGo ? r2 : r1 + r2;
  return { z1: s.z1.map((v) => (r1 + r2) * v), z2: s.z2.map((row) => row.map((v) => c2 * v)) };
}

const flat = (g: PgGrad) => [...g.z1, ...g.z2.flat()];

/** 单条样本的估计在 12 个 logit 上的方差之和（协方差矩阵的迹），按 π 精确平均；同时返回期望 */
export function pgVariance(th: PgGrad, est: (y: string) => PgGrad): { variance: number; mean: number[] } {
  const p = PG_ANSWERS.map((y) => pgProb(th, y));
  const g = PG_ANSWERS.map((y) => flat(est(y)));
  const mean = g[0].map((_, k) => g.reduce((t, row, n) => t + p[n] * row[k], 0));
  const variance = g.reduce((t, row, n) => t + p[n] * row.reduce((u, v, k) => u + (v - mean[k]) ** 2, 0), 0);
  return { variance, mean };
}

/** 代理 loss：−mean((R + shift) · log π)，把 R 当成常数求导，梯度是 −REINFORCE 的估计 */
export function pgSurrogate(th: PgGrad, samples: string[], shift = 0): number {
  return -samples.reduce((t, y) => t + (pgReward(y) + shift) * pgLogProb(th, y), 0) / samples.length;
}

/** 只在 reward 为 1 的样本上做 SFT：score 的平均 */
export function pgSft(th: PgGrad, samples: string[]): PgGrad {
  const keep = samples.filter((y) => pgReward(y) === 1);
  return scale(
    keep.reduce((g, y) => axpy(g, 1, pgScore(th, y)), zeros()),
    1 / keep.length,
  );
}

/** 图的六步各自的数：灰色柱子（精确）和主色柱子（这一步的估计）都只画 z₁ 的 3 个分量 */
export interface PgPanel {
  exact: number[];
  est: number[] | null;
}

export function pgPanel(step: number): PgPanel {
  const th = pgInitLogits();
  const exact = pgExact(th).z1;
  if (step <= 1) return { exact, est: null };
  if (step === 2) return { exact, est: pgReinforce(th, PG_SAMPLES).z1 };
  if (step === 3) {
    // 带 KL 惩罚的目标：每条回答的 reward 换成 r₁ + r₂（惩罚当成数）
    const kl = (y: string) => pgTokenRewards(th, y).reduce((t, r) => t + r, 0);
    return { exact: pgExact(th, kl).z1, est: pgReinforce(th, PG_SAMPLES, 0, kl).z1 };
  }
  if (step === 4) return { exact, est: pgReinforce(th, PG_SAMPLES, 1).z1 };
  const J = pgObjective(th);
  return { exact: exact.map((v) => v / J), est: pgSft(th, PG_SAMPLES).z1 };
}

/** 几何（viewBox 宽 320）：左边是 9 条回答的表，右边是 z₁ 的 3 个分量的柱子 */
export const PG = {
  W: 320,
  H: 196,
  /** 表的列：回答、π(y)、R、这一步的一列 */
  COL_Y: 12,
  COL_P: 42,
  COL_R: 76,
  COL_C: 96,
  ROW0: 26,
  ROW_H: 15,
  ROW_X: 6,
  ROW_W: 196,
  /** 柱子：三组的中心、每根的宽、零线和每 0.1 的高度 */
  BAR_CX: [232, 264, 296],
  BAR_W: 11,
  ZERO_Y: 88,
  PER: 120,
  LEGEND_Y: 178,
};

export const pgRowY = (n: number) => PG.ROW0 + n * PG.ROW_H;

/** 柱子的上沿和高度（负的往下画） */
export function pgBar(v: number): { y: number; h: number } {
  const h = Math.abs(v) * PG.PER;
  return { y: v >= 0 ? PG.ZERO_Y - h : PG.ZERO_Y, h };
}

/** 真正的负号；绝对值小于 0.0005 写 0 */
export function pgFmt(v: number, digits = 3): string {
  if (Math.abs(v) < 0.5 * 10 ** -digits) return '0';
  const s = Math.abs(v).toFixed(digits);
  return v < 0 ? `−${s}` : s;
}

export const pgVec = (v: number[], digits = 3) => `(${v.map((x) => pgFmt(x, digits)).join(', ')})`;
```

- [ ] **Step 4: 组件**

新建 `src/components/viz/PolicyGradientStepper.tsx`：

```tsx
import {
  PG,
  PG_ANSWERS,
  PG_SAMPLES,
  PG_VOCAB,
  pgBar,
  pgExact,
  pgFmt,
  pgInitLogits,
  pgLogProb,
  pgObjective,
  pgObjectiveKl,
  pgPanel,
  pgPerToken,
  pgProb,
  pgReinforce,
  pgReward,
  pgRowY,
  pgScore,
  pgSft,
  pgSurrogate,
  pgTokenRewards,
  pgVariance,
  pgVec,
} from '../../lib/policy-gradient';
import { Board } from './primitives/Board';
import { Stepper, type StepDef } from './Stepper';

/** 6 步：精确的梯度 → score function → REINFORCE 的估计 → reward-to-go → 代理 loss → 只在对的回答上做 SFT */
export const PG_STEP_DEFS: StepDef[] = [
  {
    title: '① 9 条回答和精确的梯度',
    caption:
      '词表只有 A、B、C，回答长 2 个 token。策略是两层 softmax：第 1 个 token 用一组 logits z₁（3 个数），第 2 个 token 按第 1 个 token 各用一行 logits，共 12 个参数。verifier 判对 AB、BA、BC、CA、CC 这 5 条（R = 1），其余 R = 0。回答只有 9 条，目标 J = Σ π(y)R(y) 能精确算出来；右边灰色的柱子是 J 对 z₁ 的精确梯度。策略和 reward 都是编的，示意。',
  },
  {
    title: '② score function',
    caption:
      '∇log π(y) 叫 score function。log softmax 对 logits 的梯度是 one-hot 减去概率，所以第 1 个 token 是 A 的回答，z₁ 那一部分是 (1, 0, 0) − (0.5, 0.3, 0.2)。按 π 平均，score 的期望是 0；乘上 R 再按 π 平均，正好是灰色的精确梯度，这就是策略梯度定理。',
  },
  {
    title: '③ REINFORCE：用 4 条样本估计',
    caption:
      '回答一多就枚举不了，只能采样。这里固定用 4 条样本 AA、BA、CC、AC（表里标出的几行），把 R ∇log π 平均，得到主色的柱子。它的期望等于精确梯度（对 ∇J 无偏），但一次的估计离精确值不近；两条错的回答 R = 0，对估计没有贡献。',
  },
  {
    title: '④ reward-to-go：每个 token 只乘它之后的 reward',
    caption:
      '只有结果奖励时，每个 token 之后的 reward 加起来都是 R，reward-to-go 什么也不改。这一步给每个 token 加上 KL 惩罚 −β log(π / π_ref) 当 reward（β = 0.5，π_ref 是均匀分布，惩罚不求导），目标变成 J_β，灰色的柱子换成它的精确梯度。reward-to-go 让第 2 个 token 的 score 只乘它自己的 reward，去掉第 1 个 token 的惩罚 r₁（表里那一列）。z₁ 的部分两种做法一样，主色的柱子只有一组；两种做法的期望也一样，在这个例子里单条样本的估计的方差从 0.755 降到 0.732。',
  },
  {
    title: '⑤ 代理 loss',
    caption:
      '实现时写一个 loss L = −mean(R · log π(y))，把 R 当常数交给自动求导，梯度就是第 ③ 步的估计取负号。给每条的 R 都加 1，L 从 1.004 变成 2.885，这一次的估计也变了（主色的柱子），期望的梯度却不变。L 的值不说明策略好不好，不能当成普通的 loss 看它降了多少。',
  },
  {
    title: '⑥ 只在对的回答上做 SFT',
    caption:
      '把 4 条样本里对的 BA、CC 留下来做 SFT（最大化它们的 log π），方向是第 ③ 步的估计除以对的比例 p̂ = 0.5。灰色的柱子换成 ∇log J = ∇J / J，方向和 ∇J 一样，长短是它的 1/J 倍。只训对的回答，样本多时估的是 log J 的梯度：对的比例越低，同一个方向放大得越多。',
  },
];

/** 表里第 4 列的表头 */
const COL_HEAD = ['π(y)R(y)', '∇log π 的 z₁ 部分', 'R ∇log π（样本）', 'r₁ = −β log(π / π_ref)', 'log π(y)（样本）', 'SFT 用不用（样本）'];

/** 每一步的行带哪个联动 key（null 是不带），以及第 4 列写什么 */
function cell(step: number, y: string): { text: string; hl: string | null } {
  const th = pgInitLogits();
  const sampled = PG_SAMPLES.includes(y);
  if (step === 0) return { text: pgFmt(pgProb(th, y) * pgReward(y), 2), hl: null };
  if (step === 1) return { text: pgVec(pgScore(th, y).z1, 1), hl: 'score' };
  if (step === 3) return { text: pgFmt(pgTokenRewards(th, y)[0], 2), hl: 'rtg' };
  if (!sampled) return { text: '', hl: null };
  if (step === 2) return { text: pgVec(pgScore(th, y).z1.map((v) => pgReward(y) * v), 1), hl: 'est' };
  if (step === 4) return { text: pgFmt(pgLogProb(th, y)), hl: 'loss' };
  return pgReward(y) === 1 ? { text: '用', hl: 'sft' } : { text: '不用', hl: null };
}

/** 主色柱子的联动 key */
const EST_KEY = [null, null, 'est', 'rtg', 'est', 'sft'];

function Table({ step }: { step: number }) {
  return (
    <g className="pgs__table">
      <text className="pgs__head" x={PG.COL_Y} y={14}>
        回答
      </text>
      <text className="pgs__head" x={PG.COL_P} y={14}>
        π(y)
      </text>
      <text className="pgs__head" x={PG.COL_R} y={14}>
        R
      </text>
      <text className="pgs__head" x={PG.COL_C} y={14}>
        {COL_HEAD[step]}
      </text>
      {PG_ANSWERS.map((y, n) => {
        const c = cell(step, y);
        const sample = step >= 2 && PG_SAMPLES.includes(y);
        const cls = ['pgs__row', sample ? 'pgs__row--sample' : '', pgReward(y) === 1 ? 'pgs__row--ok' : '']
          .filter(Boolean)
          .join(' ');
        return (
          <g key={y} className={cls} data-y={y} data-hl={c.hl ?? undefined}>
            <rect x={PG.ROW_X} y={pgRowY(n) - 10} width={PG.ROW_W} height={PG.ROW_H - 1} rx={2} />
            <text className="pgs__y" x={PG.COL_Y} y={pgRowY(n)}>
              {y}
            </text>
            <text className="pgs__p" x={PG.COL_P} y={pgRowY(n)}>
              {pgFmt(pgProb(pgInitLogits(), y), 2)}
            </text>
            <text className="pgs__r" x={PG.COL_R} y={pgRowY(n)}>
              {String(pgReward(y))}
            </text>
            <text className="pgs__c" x={PG.COL_C} y={pgRowY(n)}>
              {c.text}
            </text>
          </g>
        );
      })}
    </g>
  );
}

function Bars({ step }: { step: number }) {
  const { exact, est } = pgPanel(step);
  const key = EST_KEY[step];
  return (
    <g className="pgs__bars">
      <text className="pgs__head" x={PG.BAR_CX[1]} y={14} textAnchor="middle">
        对 z₁ 的梯度
      </text>
      <line className="pgs__zero" x1={PG.BAR_CX[0] - 16} y1={PG.ZERO_Y} x2={PG.BAR_CX[2] + 16} y2={PG.ZERO_Y} />
      <g className="pgs__exact" data-hl="exact">
        {exact.map((v, k) => {
          const b = pgBar(v);
          return <rect key={k} className="pgs__bar pgs__bar--exact" data-k={k} x={PG.BAR_CX[k] - PG.BAR_W - 1} y={b.y} width={PG.BAR_W} height={b.h} />;
        })}
      </g>
      {est && (
        <g className="pgs__est" data-hl={key ?? undefined}>
          {est.map((v, k) => {
            const b = pgBar(v);
            return <rect key={k} className="pgs__bar pgs__bar--est" data-k={k} x={PG.BAR_CX[k] + 1} y={b.y} width={PG.BAR_W} height={b.h} />;
          })}
        </g>
      )}
      {PG.BAR_CX.map((x, k) => (
        <text key={k} className="pgs__tick" x={x} y={166} textAnchor="middle">
          {PG_VOCAB[k]}
        </text>
      ))}
      <g className="pgs__legend">
        <rect className="pgs__key pgs__key--exact" x={PG.BAR_CX[0] - 16} y={PG.LEGEND_Y - 7} width={8} height={8} />
        <text x={PG.BAR_CX[0] - 5} y={PG.LEGEND_Y}>
          精确值
        </text>
        <rect className="pgs__key pgs__key--est" x={PG.BAR_CX[1] + 2} y={PG.LEGEND_Y - 7} width={8} height={8} />
        <text x={PG.BAR_CX[1] + 13} y={PG.LEGEND_Y}>
          样本的估计
        </text>
      </g>
    </g>
  );
}

function Readouts({ step }: { step: number }) {
  const th = pgInitLogits();
  const exact = pgExact(th).z1;
  if (step === 0)
    return (
      <>
        <p className="pgs__line">
          {'J = Σ π(y)R(y) = '}
          <b data-v="J">{pgFmt(pgObjective(th))}</b>
        </p>
        <p className="pgs__line" data-hl="exact">
          {'精确梯度 ∂J/∂z₁ = '}
          <b data-v="exact">{pgVec(exact)}</b>
        </p>
      </>
    );
  if (step === 1) {
    const mean0 = PG_ANSWERS.reduce((t, y) => t.map((v, k) => v + pgProb(th, y) * pgScore(th, y).z1[k]), [0, 0, 0]);
    return (
      <>
        <p className="pgs__line" data-hl="score">
          {'Σ π(y) ∇log π(y) = '}
          <b data-v="mean0">{pgVec(mean0)}</b>
        </p>
        <p className="pgs__line" data-hl="exact">
          {'Σ π(y) R(y) ∇log π(y) = '}
          <b data-v="exact">{pgVec(exact)}</b>
        </p>
      </>
    );
  }
  if (step === 2)
    return (
      <>
        <p className="pgs__line" data-hl="est">
          {'4 条样本的估计 = '}
          <b data-v="est">{pgVec(pgReinforce(th, PG_SAMPLES).z1)}</b>
        </p>
        <p className="pgs__line" data-hl="exact">
          {'精确梯度 = '}
          <b data-v="exact">{pgVec(exact)}</b>
        </p>
      </>
    );
  if (step === 3) {
    const full = pgVariance(th, (y) => pgPerToken(th, y, false)).variance;
    const rtg = pgVariance(th, (y) => pgPerToken(th, y, true)).variance;
    return (
      <>
        <p className="pgs__line" data-hl="exact">
          {'J_β = '}
          <b data-v="Jb">{pgFmt(pgObjectiveKl(th))}</b>
          {'，∂J_β/∂z₁ = '}
          <b data-v="exact">{pgVec(pgPanel(3).exact)}</b>
        </p>
        <p className="pgs__line" data-hl="rtg">
          {'单条样本的方差（12 个 logit 加起来）：整条回报 '}
          <b data-v="full">{pgFmt(full)}</b>
          {'，reward-to-go '}
          <b data-v="rtg">{pgFmt(rtg)}</b>
        </p>
      </>
    );
  }
  if (step === 4)
    return (
      <>
        <p className="pgs__line" data-hl="loss">
          {'代理 loss L = '}
          <b data-v="L">{pgFmt(pgSurrogate(th, PG_SAMPLES))}</b>
          {'，R 都加 1 以后 '}
          <b data-v="L1">{pgFmt(pgSurrogate(th, PG_SAMPLES, 1))}</b>
        </p>
        <p className="pgs__line" data-hl="est">
          {'R 都加 1 以后的估计 = '}
          <b data-v="est1">{pgVec(pgReinforce(th, PG_SAMPLES, 1).z1)}</b>
        </p>
      </>
    );
  return (
    <>
      <p className="pgs__line" data-hl="sft">
        {'SFT 的方向 = '}
        <b data-v="sft">{pgVec(pgSft(th, PG_SAMPLES).z1)}</b>
        {'，对的比例 p̂ = '}
        <b data-v="phat">{String(PG_SAMPLES.filter((y) => pgReward(y) === 1).length / PG_SAMPLES.length)}</b>
      </p>
      <p className="pgs__line" data-hl="exact">
        {'∇log J = ∇J / J = '}
        <b data-v="glog">{pgVec(pgPanel(5).exact)}</b>
      </p>
    </>
  );
}

/**
 * 第 step 步：左边是 9 条回答的表（π(y)、R 和这一步的一列，第 ③ 到 ⑥ 步标出 4 条样本），右边是对 z₁ 的梯度，
 * 灰色是精确值（第 ④ 步换成带 KL 惩罚的 J_β，第 ⑥ 步换成 ∇log J），主色是这一步样本上的估计。
 * 联动 key：score（第 ② 步的 9 行和读数 ↔ score 里 z₁ 那一行）、exact（灰色的柱子和读数 ↔ exact_gradient 里的权重）、
 * est（第 ③、⑤ 步的样本行、主色柱子和读数 ↔ reinforce 里每条的系数）、rtg（第 ④ 步 ↔ per_token 里第 2 个 token 的系数）、
 * loss（第 ⑤ 步的样本行和 loss 的读数 ↔ surrogate_loss 的 return）、sft（第 ⑥ 步留下的两行、主色柱子和读数 ↔ sft_on_correct 里累加的一行）。
 */
export function PolicyGradientFigure({ step }: { step: number }) {
  return (
    <div className="pgs" data-step={step}>
      <Board width={PG.W} height={PG.H} label={`策略梯度第 ${step + 1} 步：${PG_STEP_DEFS[step].title}`}>
        <Table step={step} />
        <Bars step={step} />
      </Board>
      <div className="pgs__read mono">
        <Readouts step={step} />
      </div>
    </div>
  );
}

/** policy-gradient 页「图示」：词表 {A, B, C}、长度 2 的玩具策略上，从精确的梯度走到 REINFORCE、reward-to-go、代理 loss 和只在对的回答上做 SFT，六步 */
export default function PolicyGradientStepper() {
  return (
    <Stepper label="策略梯度：词表 3、长度 2 的玩具策略上的精确梯度、score function、REINFORCE 的估计、reward-to-go、代理 loss 和只在对的回答上做 SFT" steps={PG_STEP_DEFS}>
      {(step) => <PolicyGradientFigure step={step} />}
    </Stepper>
  );
}
```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/policy-gradient.test.tsx`
Expected：`Tests  14 passed (14)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- PolicyGradientStepper（policy-gradient 的「图示」：词表 3、长度 2 的玩具策略上的精确梯度、REINFORCE、reward-to-go、代理 loss 和只在对的回答上做 SFT） ---------- */
.pgs .viz-svg { max-width: 560px; margin-inline: auto; }
.viz-svg .pgs__head { font-size: 8px; fill: var(--text-2); }
/* 表的每一行垫一块表面色的底，接得到指针；字不接指针 */
.pgs__row rect { fill: var(--surface); stroke: none; }
.viz-svg .pgs__row text { font-size: 8px; fill: var(--text); pointer-events: none; }
/* 4 条样本：主色描边 */
.pgs__row--sample rect { stroke: var(--accent); stroke-width: 1; }
/* 对的回答：R 那一列用主色 */
.viz-svg .pgs__row--ok .pgs__r { fill: var(--accent); font-weight: 700; }
/* 柱子：灰色是精确值，主色是样本上的估计 */
.pgs__zero { stroke: var(--viz-muted); stroke-width: 1; }
.pgs__bar--exact, .pgs__key--exact { fill: color-mix(in srgb, var(--text-2) 55%, transparent); }
.pgs__bar--est, .pgs__key--est { fill: var(--accent); }
.viz-svg .pgs__tick { font-size: 8px; fill: var(--text-2); }
.viz-svg .pgs__legend text { font-size: 8px; fill: var(--text-2); }
.pgs__read { margin: 8px 0 0; font-size: 0.78rem; line-height: 1.7; }
.pgs__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.pgs__read b { color: var(--accent); }
.pgs__line[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
```

表的每一行垫一块表面色的底，接得到指针（D48），字不接指针；4 条样本用主色描边，对的回答的 R 用主色。灰色的柱子是 `--text-2` 的 55%（两个主题都是灰色），主色的柱子是 `--accent`。没有新的文字和背景组合，`contrast.test.ts` 不用改。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/policy-gradient.test.tsx`，看到失败后恢复（先 `cp src/lib/policy-gradient.ts .superpowers/sdd/9b-logs/policy-gradient.ts.bak`，看完 `cp` 回来，再 `cmp` 确认一样；第 11 到 13 条改的是 `PolicyGradientStepper.tsx`，同样备份）：
1. score 不减概率：`g.z1 = p1.map((p, k) => (k === i ? 1 : 0) - p);` 改成 `g.z1 = p1.map((_, k) => (k === i ? 1 : 0));`：`9 failed`。
2. reward-to-go 和整条回报对调：`const c2 = toGo ? r2 : r1 + r2;` 改成 `const c2 = toGo ? r1 + r2 : r2;`：`2 failed`。
3. 反过来去掉后面的 reward（第 1 个 token 只乘 r₁）：`return { z1: s.z1.map((v) => (r1 + r2) * v),` 改成 `return { z1: s.z1.map((v) => r1 * v),`：`3 failed`。
4. REINFORCE 除以对的样本数：`    1 / samples.length,` 改成 `    1 / samples.filter((y) => R(y) > 0).length,`：`5 failed`。
5. SFT 除以全部样本数：`    1 / keep.length,` 改成 `    1 / samples.length,`：`3 failed`。
6. 代理 loss 忘了加常数：`(pgReward(y) + shift) * pgLogProb(th, y)` 改成 `pgReward(y) * pgLogProb(th, y)`：`2 failed`。
7. 精确梯度不按 π 加权：`axpy(g, pgProb(th, y) * R(y), pgScore(th, y))` 改成 `axpy(g, R(y), pgScore(th, y))`：`6 failed`。
8. KL 惩罚的符号反了：`const r1 = -beta * (pgLogSoftmax(th.z1)[i] + Math.log(3));` 改成 `const r1 = beta * (pgLogSoftmax(th.z1)[i] + Math.log(3));`：`4 failed`。
9. 负的柱子也往上画：`return { y: v >= 0 ? PG.ZERO_Y - h : PG.ZERO_Y, h };` 改成 `return { y: PG.ZERO_Y - h, h };`：`1 failed`。
10. 很小的数不写 0：`if (Math.abs(v) < 0.5 * 10 ** -digits) return '0';` 改成 `if (v === 0) return '0';`：`2 failed`。
11. 第 ④ 步的主色柱子连错 key：`const EST_KEY = [null, null, 'est', 'rtg', 'est', 'sft'];` 改成 `const EST_KEY = [null, null, 'est', 'est', 'est', 'sft'];`：`1 failed`。
12. 第 ② 步就标出样本：`const sample = step >= 2 && PG_SAMPLES.includes(y);` 改成 `const sample = step >= 1 && PG_SAMPLES.includes(y);`：`1 failed`。
13. 错的样本也连 `sft`：`{ text: '不用', hl: null }` 改成 `{ text: '不用', hl: 'sft' }`：`1 failed`。
14. 第 ⑥ 步的灰色柱子还是 ∇J：`return { exact: exact.map((v) => v / J), est: pgSft(th, PG_SAMPLES).z1 };` 改成 `return { exact, est: pgSft(th, PG_SAMPLES).z1 };`：`2 failed`。

第 1 到 8 条在 Task 2 的 Python 一侧有对应的错误，那边的测试也抓得住。

- [ ] **Step 8: README**

`README.md`，图组件清单，在 `MlpBackpropStepper` 那一条前面：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `PolicyGradientStepper`（policy-gradient，`client:visible`）：Stepper，6 步。词表 {A, B, C}、长度 2 的玩具策略：第 1 个 token 的分布 (0.5, 0.3, 0.2)，第 2 个 token 按第 1 个 token 各一行（A 后面 0.6、0.2、0.2，B 后面 0.5、0.3、0.2，C 后面 0.3、0.1、0.6），logits 取概率的对数；verifier 判对 AB、BA、BC、CA、CC（R = 1），J = 0.49。左边是 9 条回答的表（π(y)、R 和每步的一列），右边是对第 1 个 token 的 logits z₁ 的梯度：灰色是精确值，主色是固定的 4 条样本 AA、BA、CC、AC 上的估计。① 精确梯度 (−0.145, 0.063, 0.082)；② score function，按 π 平均是 0；③ REINFORCE 的估计 (−0.250, 0.100, 0.150)；④ 每个 token 加 KL 惩罚 −β log(π / π_ref)（β = 0.5、π_ref 均匀），J_β = 0.388，单条样本的估计在 12 个 logit 上的方差之和整条回报 0.755、reward-to-go 0.732；⑤ 代理 loss 1.004，R 都加 1 以后 2.885，估计变成 (−0.250, 0.050, 0.200)；⑥ 只在对的两条上做 SFT，方向 (−0.500, 0.200, 0.300)，是第 ③ 步的估计除以 p̂ = 0.5，灰色换成 ∇log J = (−0.296, 0.129, 0.167)。联动 key：`score`、`exact`、`est`、`rtg`、`loss`、`sft`。数据和几何在 `src/lib/policy-gradient.ts`，和 `solutions/rl-basics/policy_gradient.py` 是同一个策略、同一组样本；`[data-hl-on]` 的样式在 `viz.css` 的 `pgs__` 一节。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  103 passed (103)`、`Tests  839 passed (839)`；pytest `590 passed`（CI 版本的 venv 一样）；`80 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1091 passed`、`11 skipped`（这个任务只加单元测试，图还没有页面用）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -nE '^\s*(//|/\*|\*)' src/lib/policy-gradient.ts src/components/viz/PolicyGradientStepper.tsx | command grep -wE "PG|IS|MC|ESS|OOD|EOS|NPG|PMD|CPI|GPI|DP|MLE|BC|POMDP|CG|MAB|PDL|DDQN|LOO"`
Expected：没有输出。只查注释：代码里的常量 `PG` 和回答 `'BC'` 不是缩写（页面正文里回答都放进反引号，见 Design decision 4）。

- [ ] **Step 10: 提交**

```bash
git add src/lib/policy-gradient.ts src/components/viz/PolicyGradientStepper.tsx tests/unit/policy-gradient.test.tsx src/styles/viz.css README.md
git commit -m "feat: PolicyGradientStepper for policy-gradient (a toy policy over {A, B, C} with answers of length 2 and five correct ones, the exact gradient of J = 0.49 from all nine answers, the score function and its zero mean, REINFORCE on four fixed samples, reward-to-go under a per-token KL penalty with the variance of one sample going from 0.755 to 0.732, the surrogate loss and what adding 1 to R changes, and SFT on the correct samples as the estimate over the pass rate against ∇log J)"
```

---

### Task 2: policy-gradient 知识点（NumPy 解法 + 页面 + E2E）；登记 `REINFORCE`，ppo-dpo-grpo、loss-aggregation、latent-reasoning 指过来

**推荐模型：** standard（内容照抄；三处已有页面的指向和两处 `related` 按原文替换）

**Files:**
- Create: `solutions/rl-basics/policy_gradient.py`、`solutions/rl-basics/test_policy_gradient.py`、`src/content/topics/rl-basics/policy-gradient.mdx`、`tests/e2e/policy-gradient.spec.ts`
- Modify: `src/data/glossary.ts`（末尾加 `REINFORCE`）、`src/content/topics/alignment-rl/ppo-dpo-grpo.mdx`（一句）、`src/content/topics/alignment-rl/loss-aggregation.mdx`（一句、`related`）、`src/content/topics/reasoning/latent-reasoning.mdx`（一句）、`src/content/topics/rl-basics/mdp-bellman.mdx`（`related`）、`README.md`（联动 key、现有的解法）

**Interfaces:**
- Consumes：Task 1 的 `PolicyGradientStepper`（默认导出）、六个联动 key 和 Task 1 Interfaces 里列的类名、`data-v`；`solutions/rl-basics/mulberry32.py`（9a，`mulberry32(seed)` 返回一个无参函数，每次调用给一个 [0, 1) 的数）。
- Produces：
  - 页面 `rl-basics/policy-gradient`：标题「策略梯度定理与 REINFORCE」，`order: 4`，6 道题 `pg-log-derivative`（概念）、`pg-theorem`（概念）、`pg-softmax-calc`（计算）、`pg-surrogate`（概念）、`pg-vs-sft`（对比）、`pg-code`（手撕）；`related: [mdp-bellman, loss-aggregation]`（Task 4 加 baseline-advantage，Task 6 加 actor-critic）。
  - `policy_gradient.py`：`init_logits()` 返回 `(z1, z2)`；`score(z1, z2, y)`、`exact_gradient(z1, z2, R=reward)`、`reinforce(z1, z2, samples, R=reward, shift=0.0)`、`sft_on_correct(z1, z2, samples, R=reward)` 都返回 `(g1, g2)`（形状 `(3,)` 和 `(3, 3)`）；`token_rewards(z1, z2, y, beta=BETA, cost=0.0)` 返回 `(r1, r2)`；`per_token(z1, z2, y, to_go=True, beta=BETA, cost=0.0)`；`surrogate_loss(z1, z2, samples, R=reward, shift=0.0)`；`variance(estimator, z1, z2)` 返回 `(方差之和, 期望)`；`sample(z1, z2, rng)`；常量 `VOCAB`、`P1`、`P2`、`CORRECT`、`SAMPLES`、`BETA`。
  - 词表 `REINFORCE`（`topic: 'policy-gradient'`）。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/rl-basics/test_policy_gradient.py`：

```python
import numpy as np
import pytest
import torch

from mulberry32 import mulberry32
from policy_gradient import (
    P1,
    P2,
    SAMPLES,
    answers,
    exact_gradient,
    flat,
    init_logits,
    log_prob,
    log_softmax,
    objective,
    per_token,
    reinforce,
    reward,
    sample,
    score,
    sft_on_correct,
    surrogate_loss,
    token_rewards,
    variance,
)

Z1, Z2 = init_logits()


def r3(v):
    return [round(float(x), 3) for x in v]


def bump(k, h):
    """第 k 个参数加 h：0–2 是 z1，3–11 是 z2 按行展开。"""
    z1, z2 = Z1.copy(), Z2.copy()
    if k < 3:
        z1[k] += h
    else:
        z2[(k - 3) // 3, (k - 3) % 3] += h
    return z1, z2


def fd(f, h=1e-6):
    """中心差分，12 个参数。"""
    return np.array([(f(*bump(k, h)) - f(*bump(k, -h))) / (2 * h) for k in range(12)])


def expect(est):
    """按 π 精确平均一个单条样本的估计 est(y) → (g1, g2)。"""
    return sum(np.exp(log_prob(Z1, Z2, y)) * flat(*est(y)) for y in answers())


def kl_return(z1, z2):
    return lambda y: sum(token_rewards(z1, z2, y))


def test_the_policy_is_the_figure_and_J_is_049():
    assert answers() == ["AA", "AB", "AC", "BA", "BB", "BC", "CA", "CB", "CC"]
    p = np.array([np.exp(log_prob(Z1, Z2, y)) for y in answers()])
    assert p.sum() == pytest.approx(1, abs=1e-12)
    assert p[0] == pytest.approx(P1[0] * P2[0, 0], abs=1e-12)
    assert objective(Z1, Z2) == pytest.approx(0.49, abs=1e-12)


def test_the_score_is_one_hot_minus_the_probabilities_and_has_mean_zero():
    g1, g2 = score(Z1, Z2, "BA")
    assert np.allclose(g1, [-0.5, 0.7, -0.2], atol=1e-12)
    assert np.allclose(g2[1], [0.5, -0.3, -0.2], atol=1e-12)
    assert not g2[0].any() and not g2[2].any()
    assert np.abs(expect(lambda y: score(Z1, Z2, y))).max() < 1e-12


def test_the_exact_gradient_is_the_derivative_of_J():
    g = flat(*exact_gradient(Z1, Z2))
    assert np.allclose(g, fd(objective), atol=1e-8)
    assert r3(exact_gradient(Z1, Z2)[0]) == [-0.145, 0.063, 0.082]
    # 第 1 个 token 是 A、B、C 以后的期望 reward 是 0.2、0.7、0.9：∂J/∂z1 = π1 (V − J)
    assert np.allclose(exact_gradient(Z1, Z2)[0], P1 * (np.array([0.2, 0.7, 0.9]) - 0.49), atol=1e-12)


@pytest.mark.parametrize("shift", [0.0, 1.0, -0.4])
def test_reinforce_is_unbiased_with_or_without_a_constant_added(shift):
    m = expect(lambda y: reinforce(Z1, Z2, [y], shift=shift))
    assert np.allclose(m, flat(*exact_gradient(Z1, Z2)), atol=1e-12)


def test_reinforce_on_the_four_samples_of_the_figure():
    assert r3(reinforce(Z1, Z2, SAMPLES)[0]) == [-0.25, 0.1, 0.15]
    assert r3(reinforce(Z1, Z2, SAMPLES, shift=1.0)[0]) == [-0.25, 0.05, 0.2]


def test_reinforce_approaches_the_exact_gradient_with_many_samples():
    rng = mulberry32(2026)
    ys = [sample(Z1, Z2, rng) for _ in range(20000)]
    # 采到的频率接近 π
    assert ys.count("AA") / len(ys) == pytest.approx(0.30, abs=0.01)
    err = np.abs(flat(*reinforce(Z1, Z2, ys)) - flat(*exact_gradient(Z1, Z2))).max()
    assert err < 0.01


def test_reward_to_go_keeps_the_mean_and_lowers_the_variance_here():
    num = fd(lambda a, b: objective(a, b, kl_return(a, b)))
    full, m_full = variance(lambda y: per_token(Z1, Z2, y, to_go=False), Z1, Z2)
    rtg, m_rtg = variance(lambda y: per_token(Z1, Z2, y, to_go=True), Z1, Z2)
    assert np.allclose(m_full, num, atol=1e-7) and np.allclose(m_rtg, num, atol=1e-7)
    assert np.allclose(m_rtg, flat(*exact_gradient(Z1, Z2, kl_return(Z1, Z2))), atol=1e-12)
    assert (round(full, 3), round(rtg, 3)) == (0.755, 0.732)
    # 只有结果奖励时两种做法是同一个估计
    for y in answers():
        a, b = per_token(Z1, Z2, y, True, beta=0.0), per_token(Z1, Z2, y, False, beta=0.0)
        assert np.array_equal(flat(*a), flat(*b))


def test_reward_to_go_can_raise_the_variance():
    # 每个 token 固定扣 0.2（没有 KL）：整条回报给第 2 个 token 的系数是 R − 0.4，reward-to-go 是 R − 0.2
    full, m_full = variance(lambda y: per_token(Z1, Z2, y, False, beta=0.0, cost=0.2), Z1, Z2)
    rtg, m_rtg = variance(lambda y: per_token(Z1, Z2, y, True, beta=0.0, cost=0.2), Z1, Z2)
    assert np.allclose(m_full, m_rtg, atol=1e-12)
    assert (round(full, 3), round(rtg, 3)) == (0.278, 0.330)


@pytest.mark.parametrize("shift", [0.0, 1.0])
def test_the_surrogate_loss_differentiates_to_minus_reinforce(shift):
    num = fd(lambda a, b: surrogate_loss(a, b, SAMPLES, shift=shift))
    assert np.allclose(num, -flat(*reinforce(Z1, Z2, SAMPLES, shift=shift)), atol=1e-8)
    assert round(surrogate_loss(Z1, Z2, SAMPLES, shift=shift), 3) == {0.0: 1.004, 1.0: 2.885}[shift]


def test_torch_autograd_on_the_surrogate_loss_gives_the_same_gradient():
    z1 = torch.tensor(Z1, dtype=torch.float64, requires_grad=True)
    z2 = torch.tensor(Z2, dtype=torch.float64, requires_grad=True)
    logp = []
    for y in SAMPLES:
        i, j = "ABC".index(y[0]), "ABC".index(y[1])
        logp.append(torch.log_softmax(z1, -1)[i] + torch.log_softmax(z2[i], -1)[j])
    R = torch.tensor([reward(y) for y in SAMPLES], dtype=torch.float64)
    loss = -(R * torch.stack(logp)).mean()
    loss.backward()
    g1, g2 = reinforce(Z1, Z2, SAMPLES)
    assert np.allclose(z1.grad.numpy(), -g1, atol=1e-12)
    assert np.allclose(z2.grad.numpy(), -g2, atol=1e-12)
    assert loss.item() == pytest.approx(surrogate_loss(Z1, Z2, SAMPLES), abs=1e-12)


def test_sft_on_the_correct_samples_is_reinforce_over_the_pass_rate():
    g = flat(*sft_on_correct(Z1, Z2, SAMPLES))
    assert np.allclose(g, flat(*reinforce(Z1, Z2, SAMPLES)) / 0.5, atol=1e-12)
    assert r3(sft_on_correct(Z1, Z2, SAMPLES)[0]) == [-0.5, 0.2, 0.3]
    # 灰色的柱子：∇log J = ∇J / J
    assert r3(exact_gradient(Z1, Z2)[0] / objective(Z1, Z2)) == [-0.296, 0.129, 0.167]


def test_the_other_readouts_of_the_figure():
    assert round(objective(Z1, Z2, kl_return(Z1, Z2)), 3) == 0.388
    assert r3(exact_gradient(Z1, Z2, kl_return(Z1, Z2))[0]) == [-0.232, 0.099, 0.133]
    assert r3(reinforce(Z1, Z2, SAMPLES, R=kl_return(Z1, Z2))[0]) == [-0.282, 0.11, 0.172]
    assert [round(float(log_prob(Z1, Z2, y)), 3) for y in SAMPLES] == [-1.204, -1.897, -2.12, -2.303]
    assert np.allclose(log_softmax(Z1), np.log(P1), atol=1e-12)
```

读数和 Task 1 的单元测试是同一组数（0.490、0.755 / 0.732、1.004 / 2.885 等）；每个 token 扣 0.2 时 reward-to-go 反而让方差从 0.278 升到 0.330，是计划作者用这份代码按 $\pi$ 精确算的（Design decision 4），页面的 `Callout` 和 `pg-theorem` 的答案引用这两个数。`test_reinforce_approaches_the_exact_gradient_with_many_samples` 用 9a 的 `mulberry32` 固定种子 2026 采 20000 条，只做区间断言（误差小于 0.01，实际约 0.004），和平台的 libm 无关。`test_torch_autograd_on_the_surrogate_loss_gives_the_same_gradient` 只用 `torch.log_softmax`、`backward` 和 float64，两个版本的 torch 一样。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/rl-basics/test_policy_gradient.py -q`
Expected：`ModuleNotFoundError: No module named 'policy_gradient'`，`1 error during collection`。

- [ ] **Step 3: 解法**

新建 `solutions/rl-basics/policy_gradient.py`：

```python
"""策略梯度（NumPy）：词表 {A, B, C}、长度 2 的玩具策略上，枚举 9 条回答得到的精确梯度、score function、REINFORCE 的估计、reward-to-go、代理 loss 和只在对的回答上做 SFT。策略、reward 和 4 条样本都和 policy-gradient 页的图一样。"""

import numpy as np

VOCAB = "ABC"
P1 = np.array([0.5, 0.3, 0.2])  # 第 1 个 token 的分布
P2 = np.array([[0.6, 0.2, 0.2], [0.5, 0.3, 0.2], [0.3, 0.1, 0.6]])  # 第 2 个 token 的分布，第 i 行接在第 i 个 token 后面
CORRECT = ("AB", "BA", "BC", "CA", "CC")  # verifier 判对的 5 条回答，reward 1，其余 0
SAMPLES = ("AA", "BA", "CC", "AC")  # 图里固定的 4 条样本
BETA = 0.5  # 第 ④ 步每个 token 的 KL 惩罚的系数，参考策略是均匀分布


def init_logits():
    """图里的策略：logits 取概率的对数，softmax 以后正好是 P1、P2。"""
    return np.log(P1), np.log(P2)


def log_softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def answers():
    """9 条回答，按 AA、AB、……、CC 的顺序。"""
    return [a + b for a in VOCAB for b in VOCAB]


def reward(y):
    return 1.0 if y in CORRECT else 0.0


def index(y):
    return VOCAB.index(y[0]), VOCAB.index(y[1])


def log_prob(z1, z2, y):
    """log π(y) = log π(y₁) + log π(y₂ | y₁)。"""
    i, j = index(y)
    return log_softmax(z1)[i] + log_softmax(z2[i])[j]


def objective(z1, z2, R=reward):
    """J = Σ_y π(y) R(y)，枚举 9 条回答。"""
    return sum(np.exp(log_prob(z1, z2, y)) * R(y) for y in answers())


def token_rewards(z1, z2, y, beta=BETA, cost=0.0):
    """每个 token 的 reward：KL 惩罚 −β log(π / π_ref)（π_ref 是均匀分布）减去每个 token 的固定代价 cost，结果奖励加在最后一个 token 上。惩罚当成数，不对它求导。"""
    i, j = index(y)
    r1 = -beta * (log_softmax(z1)[i] + np.log(3.0)) - cost
    r2 = -beta * (log_softmax(z2[i])[j] + np.log(3.0)) - cost + reward(y)
    return r1, r2


def pick(p, u):
    """逆 CDF：累积概率第一次超过 u 的下标。"""
    return int(min(np.searchsorted(np.cumsum(p), u, side="right"), len(p) - 1))


def sample(z1, z2, rng):
    """按策略采一条回答：先采第 1 个 token，再按它那一行采第 2 个；rng 是 mulberry32。"""
    i = pick(np.exp(log_softmax(z1)), rng())
    j = pick(np.exp(log_softmax(z2[i])), rng())
    return VOCAB[i] + VOCAB[j]


def flat(g1, g2):
    return np.concatenate([g1, g2.ravel()])


# @region:main
def score(z1, z2, y):
    # @step:1 score function：log softmax 对 logits 的梯度是 one-hot 减概率；第 2 个 token 只动 z2 的第 y₁ 行
    i, j = index(y)
    p1, p2 = np.exp(log_softmax(z1)), np.exp(log_softmax(z2))
    g1 = np.eye(3)[i] - p1  # @hl:score
    g2 = np.zeros((3, 3))
    g2[i] = np.eye(3)[j] - p2[i]
    return g1, g2  # 两个 token 的 ∇log π，加起来就是整条回答的


def exact_gradient(z1, z2, R=reward):
    # @step:2 精确的梯度：枚举全部回答，∇J = Σ_y π(y) R(y) ∇log π(y)，这就是策略梯度定理
    g1, g2 = np.zeros(3), np.zeros((3, 3))
    for y in answers():
        w = np.exp(log_prob(z1, z2, y)) * R(y)  # @hl:exact
        s1, s2 = score(z1, z2, y)
        g1, g2 = g1 + w * s1, g2 + w * s2
    return g1, g2


def reinforce(z1, z2, samples, R=reward, shift=0.0):
    # @step:3 REINFORCE：采样代替枚举，样本上 R ∇log π 的平均是 ∇J 的无偏估计；shift 给每条的 reward 加一个常数
    g1, g2 = np.zeros(3), np.zeros((3, 3))
    for y in samples:
        s1, s2 = score(z1, z2, y)
        c = R(y) + shift  # @hl:est
        g1, g2 = g1 + c * s1, g2 + c * s2
    # 💡 加常数不改变期望（E[∇log π] = 0），但会改变每一次的估计和它的方差
    return g1 / len(samples), g2 / len(samples)


def per_token(z1, z2, y, to_go=True, beta=BETA, cost=0.0):
    # @step:4 每个 token 都有 reward（KL 惩罚）时，第 t 个 token 的 score 乘从第 t 步起的回报 R_t（reward-to-go）
    r1, r2 = token_rewards(z1, z2, y, beta, cost)
    s1, s2 = score(z1, z2, y)
    # ⚠️ 不能反过来去掉后面的 reward：第 1 个 token 会影响 r₂，去掉就有偏
    c2 = r2 if to_go else r1 + r2  # @hl:rtg
    return (r1 + r2) * s1, c2 * s2


def surrogate_loss(z1, z2, samples, R=reward, shift=0.0):
    # @step:5 代理 loss：−mean((R + shift) · log π)，把 R 当成常数求导，梯度就是 −REINFORCE 的估计；它的值不说明策略好坏
    return -np.mean([(R(y) + shift) * log_prob(z1, z2, y) for y in samples])  # @hl:loss


def sft_on_correct(z1, z2, samples, R=reward):
    # @step:6 只在 reward 为 1 的样本上做 SFT：方向是 REINFORCE 的估计除以对的比例 p̂，在估 ∇log J
    keep = [y for y in samples if R(y) == 1.0]
    g1, g2 = np.zeros(3), np.zeros((3, 3))
    for y in keep:
        s1, s2 = score(z1, z2, y)
        g1, g2 = g1 + s1, g2 + s2  # @hl:sft
    return g1 / len(keep), g2 / len(keep)
# @endregion


def variance(estimator, z1, z2):
    """单条样本的估计在 12 个 logit 上的方差之和（协方差矩阵的迹），按 π 精确平均。estimator(y) 返回 (g1, g2)。"""
    ys = answers()
    p = np.array([np.exp(log_prob(z1, z2, y)) for y in ys])
    g = np.array([flat(*estimator(y)) for y in ys])
    mean = p @ g
    return float(p @ ((g - mean) ** 2).sum(axis=1)), mean
```

`# @region:main` 里是页面上展示的六个函数；策略、reward、按策略采样和算方差的函数在区域外面。`# @hl:` 的六个 key 和 Task 1 的图一样。

- [ ] **Step 4: 跑测试，确认通过（两种 Python）**

Run: `npm run test:py -- solutions/rl-basics/test_policy_gradient.py -q`
Expected：`15 passed`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest solutions/rl-basics/test_policy_gradient.py -q`（在仓库根目录跑，torch 2.15 的 venv；没有这个 venv 就跳过，在报告里说）
Expected：`15 passed`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/rl-basics/test_policy_gradient.py -q -o addopts=`，看到失败后恢复（先 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`，再 `cp solutions/rl-basics/policy_gradient.py .superpowers/sdd/9b-logs/policy_gradient.py.bak`，看完 `cp` 回来，再 `cmp` 确认一样）：
1. score 不减概率：`g1 = np.eye(3)[i] - p1  # @hl:score` 改成 `g1 = np.eye(3)[i]  # @hl:score`：`12 failed`。
2. reward-to-go 和整条回报对调：`c2 = r2 if to_go else r1 + r2  # @hl:rtg` 改成 `c2 = r1 + r2 if to_go else r2  # @hl:rtg`：`2 failed`。
3. 反过来去掉后面的 reward：`return (r1 + r2) * s1, c2 * s2` 改成 `return r1 * s1, c2 * s2`：`2 failed`。
4. REINFORCE 除以对的样本数：`return g1 / len(samples), g2 / len(samples)` 改成 `return g1 / sum(R(y) > 0 for y in samples), g2 / sum(R(y) > 0 for y in samples)`：`10 failed`。
5. SFT 除以全部样本数：`return g1 / len(keep), g2 / len(keep)` 改成 `return g1 / len(samples), g2 / len(samples)`：`1 failed`。
6. 代理 loss 忘了加常数：`return -np.mean([(R(y) + shift) * log_prob(z1, z2, y) for y in samples])  # @hl:loss` 改成 `return -np.mean([R(y) * log_prob(z1, z2, y) for y in samples])  # @hl:loss`：`1 failed`。
7. 精确梯度不按 π 加权：`w = np.exp(log_prob(z1, z2, y)) * R(y)  # @hl:exact` 改成 `w = R(y)  # @hl:exact`：`8 failed`。
8. KL 惩罚的符号反了：`r1 = -beta * (log_softmax(z1)[i] + np.log(3.0)) - cost` 改成 `r1 = beta * (log_softmax(z1)[i] + np.log(3.0)) - cost`：`2 failed`。
9. 第 2 个 token 的 score 写错行：`g2[i] = np.eye(3)[j] - p2[i]` 改成 `g2[j] = np.eye(3)[j] - p2[i]`：`9 failed`。
10. 采第 1 个 token 时概率读反：`i = pick(np.exp(log_softmax(z1)), rng())` 改成 `i = pick(np.exp(log_softmax(z1))[::-1], rng())`：`1 failed`。
11. SFT 不挑对的回答：`keep = [y for y in samples if R(y) == 1.0]` 改成 `keep = list(samples)`：`1 failed`。

第 1 到 8 条和 Task 1 的第 1 到 8 条是同一类错误，两边的测试都抓得住；第 4 条会带出除以 0 的警告，不影响判断。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/policy-gradient.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'rl-basics/policy-gradient/';
const TITLE = '「策略梯度定理与 REINFORCE」那一页';
const FIG = 'figure.viz-stepper';
const CODE = 'figure.ac';
const LINES = {
  score: 'g1 = np.eye(3)[i] - p1',
  exact: 'w = np.exp(log_prob(z1, z2, y)) * R(y)',
  est: 'c = R(y) + shift',
  rtg: 'c2 = r2 if to_go else r1 + r2',
  loss: 'return -np.mean([(R(y) + shift) * log_prob(z1, z2, y) for y in samples])',
  sft: 'g1, g2 = g1 + s1, g2 + s2',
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
  await expect(fig.locator('.viz-stepper__count')).toHaveText(`${n + 1} / 6`);
  return fig;
}

const readouts = async (fig: Locator, want: Record<string, string>) => {
  for (const [key, text] of Object.entries(want)) await expect(fig.locator(`[data-v="${key}"]`), key).toHaveText(text);
};

/**
 * D43：按实际渲染的字宽量（viewBox 宽 320）。表头和每一行的字不碰到下一列，第 4 列不超出行底（6 + 196），
 * 柱子下面的刻度不超过两组的间距 32，标题和图例不超出 viewBox。
 */
async function expectLabelsFit(fig: Locator) {
  const m = await fig.evaluate((root) => {
    const box = (t: Element) => (t as SVGGraphicsElement).getBBox();
    const out: { label: string | null; end: number; room: number }[] = [];
    const add = (sel: string, room: (t: Element) => number) =>
      root.querySelectorAll(sel).forEach((t) => out.push({ label: t.textContent, end: box(t).x + box(t).width, room: room(t) }));
    add('.pgs__y', () => 42 - 2);
    add('.pgs__p', () => 76 - 2);
    add('.pgs__c', () => 6 + 196 - 1);
    add('.pgs__head', (t) => ((t as SVGTextElement).x.baseVal[0].value < 200 ? 214 : 320));
    add('.pgs__tick', (t) => (t as SVGTextElement).x.baseVal[0].value + 16);
    add('.pgs__legend text', () => 320);
    return out;
  });
  expect(m.length).toBeGreaterThan(20);
  for (const x of m) expect(x.end, `"${x.label}" fits`).toBeLessThanOrEqual(x.room);
}

test('the stepper walks from the exact gradient to REINFORCE, reward-to-go, the surrogate loss and SFT on the correct answers', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  const next = fig.getByRole('button', { name: '下一步 →' });

  await expect(fig.locator('.viz-stepper__count')).toHaveText('1 / 6');
  await expect(fig.locator('.pgs__row')).toHaveCount(9);
  await expect(fig.locator('.pgs__row--ok .pgs__y')).toHaveText(['AB', 'BA', 'BC', 'CA', 'CC']);
  await expect(fig.locator('.pgs__row .pgs__p')).toHaveText(['0.30', '0.10', '0.10', '0.15', '0.09', '0.06', '0.06', '0.02', '0.12']);
  await expect(fig.locator('.pgs__bar--est')).toHaveCount(0);
  await readouts(fig, { J: '0.490', exact: '(−0.145, 0.063, 0.082)' });

  await next.click();
  await expect(fig.locator('.pgs__row[data-y="BA"] .pgs__c')).toHaveText('(−0.5, 0.7, −0.2)');
  await readouts(fig, { mean0: '(0, 0, 0)', exact: '(−0.145, 0.063, 0.082)' });

  await next.click();
  await expect(fig.locator('.pgs__row--sample .pgs__y')).toHaveText(['AA', 'AC', 'BA', 'CC']);
  await expect(fig.locator('.pgs__bar--est')).toHaveCount(3);
  await readouts(fig, { est: '(−0.250, 0.100, 0.150)', exact: '(−0.145, 0.063, 0.082)' });

  await next.click();
  await expect(fig.locator('.pgs__row[data-y="AA"] .pgs__c')).toHaveText('−0.20');
  await expect(fig.locator('.pgs__row[data-y="CB"] .pgs__c')).toHaveText('0.26');
  await readouts(fig, { Jb: '0.388', exact: '(−0.232, 0.099, 0.133)', full: '0.755', rtg: '0.732' });

  await next.click();
  await expect(fig.locator('.pgs__row[data-y="AC"] .pgs__c')).toHaveText('−2.303');
  await expect(fig.locator('.pgs__row[data-y="AB"] .pgs__c')).toHaveText('');
  await readouts(fig, { L: '1.004', L1: '2.885', est1: '(−0.250, 0.050, 0.200)' });

  await next.click();
  await expect(fig.locator('.pgs__row[data-hl="sft"] .pgs__y')).toHaveText(['BA', 'CC']);
  await readouts(fig, { sft: '(−0.500, 0.200, 0.300)', phat: '0.5', glog: '(−0.296, 0.129, 0.167)' });
  await expect(next).toHaveAttribute('aria-disabled', 'true');
  expect(errors).toEqual([]);
});

test('each linked line of the code lights its part of the figure and its readout', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const code = page.locator(CODE);
  for (const [step, key, n] of [
    // 灰色的柱子 + 精确值那一行读数 + 代码一行
    [0, 'exact', 3],
    // 第 ① 步没有 score 的列：只有代码一行
    [0, 'score', 1],
    // 9 行 + 读数一行 + 代码一行
    [1, 'score', 11],
    // 4 行样本 + 主色的柱子 + 读数一行 + 代码一行
    [2, 'est', 7],
    // 9 行 + 主色的柱子 + 方差那一行 + 代码一行
    [3, 'rtg', 12],
    // 4 行样本 + loss 那一行 + 代码一行
    [4, 'loss', 6],
    // 主色的柱子 + 读数一行 + 代码一行
    [4, 'est', 3],
    // 留下的 2 行 + 主色的柱子 + 读数一行 + 代码一行
    [5, 'sft', 5],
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

test('pointing at a row, a bar or a readout lights the same key and its line of code', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  for (const [step, target, key, n] of [
    [1, '.pgs__row[data-y="CA"] rect', 'score', 11],
    [2, '.pgs__bar--exact[data-k="0"]', 'exact', 3],
    [2, '.pgs__row[data-y="BA"] rect', 'est', 7],
    [3, '.pgs__line[data-hl="rtg"]', 'rtg', 12],
    [5, '.pgs__bar--est[data-k="2"]', 'sft', 5],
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
  await expect(code.locator('.ac__file')).toHaveText('solutions/rl-basics/policy_gradient.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def score(z1, z2, y):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 6 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(6);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「MDP、回报与 Bellman 方程」那一页');
});

test('the correct answers and the estimate keep the accent colour, the exact bars stay grey, in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const accent = await tokenColor(page, '--accent');
  const fig = await stepTo(page, 2);
  expect(await style(fig.locator('.pgs__bar--est').first(), 'fill')).toBe(accent);
  expect(await style(fig.locator('.pgs__bar--exact').first(), 'fill')).not.toBe(accent);
  expect(await style(fig.locator('.pgs__row--sample rect').first(), 'stroke')).toBe(accent);
  expect(await style(fig.locator('.pgs__row--ok .pgs__r').first(), 'fill')).toBe(accent);
  expect(await style(fig.locator('.pgs__row:not(.pgs__row--ok) .pgs__r').first(), 'fill')).toBe(await tokenColor(page, '--text'));
  expect(await style(fig.locator('[data-v="est"]'), 'color')).toBe(accent);
});

test('the figure fits, and every label fits its column or the board at every step', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  await expectFiguresFit(page);
  const fig = await hydrate(page, FIG);
  const next = fig.getByRole('button', { name: '下一步 →' });
  for (let i = 0; i < 6; i++) {
    await expect(fig.locator('.viz-stepper__count')).toHaveText(`${i + 1} / 6`);
    await expectLabelsFit(fig);
    if (i < 5) await press(next, mobile);
  }
  await expectFiguresFit(page);
});

test('the glossary sends REINFORCE here; ppo-dpo-grpo, loss-aggregation and latent-reasoning point here, and mdp-bellman and loss-aggregation are related both ways', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('#gl-reinforce')).toHaveCount(1);
  await expect(page.locator('#gl-reinforce .gl-pop__link')).toHaveCount(0); // 当前页就是详解
  const others = ['rl-basics/mdp-bellman', 'alignment-rl/loss-aggregation'];
  await expect(page.locator('#related a')).toHaveCount(others.length);
  for (const other of others) await expect(page.locator(`#related a[href$="${other}/"]`), other).toHaveCount(1);
  for (const other of others) {
    await page.goto(`${other}/`);
    await expect(page.locator('#related a[href$="rl-basics/policy-gradient/"]'), other).toHaveCount(1);
  }
  for (const other of ['alignment-rl/ppo-dpo-grpo', 'alignment-rl/loss-aggregation', 'reasoning/latent-reasoning']) {
    await page.goto(`${other}/`);
    await expect(page.locator('.article'), other).toContainText(TITLE);
  }
});

test('the rl-basics module lists policy-gradient fourth, with code', async ({ page }) => {
  await page.goto('rl-basics/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 4)).toEqual(['mdp-bellman', 'td-q-learning', 'exploration-bandits', 'policy-gradient']);
  await expect(page.locator('article[data-topic="policy-gradient"]')).toContainText('6 道面试题 · 含手撕');
});
```

`[data-hl-on]` 的个数按 Task 1 的结构数：表的每一行是一个 `g`，主色和灰色的三根柱子各装在一个 `g` 里（一个元素），读数里带 key 的行各算一个，代码行一个。

- [ ] **Step 7: 跑 E2E，确认失败**

这一步在写页面、改词表和改别的页面之前跑（`related` 和词表的 `topic` 指向还不存在的页面时，构建会失败）。

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/policy-gradient.spec.ts`
Expected：`80 page(s) built`；`16 failed`（页面还不存在）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/rl-basics/policy-gradient.mdx`：

```mdx
---
title: 策略梯度定理与 REINFORCE
module: rl-basics
order: 4
summary: '策略梯度直接对策略的参数求期望回报的梯度。对数导数技巧把梯度写成回报乘对数概率的梯度、再对采样取期望，环境的转移概率不含参数，从梯度里消失，所以只能采样、不知道环境的模型也能估计。策略梯度定理把它写成状态的访问权重、Q 值和策略的梯度，状态分布对参数的导数不出现。REINFORCE 用采到的回报代替 Q 值，每一步只乘它之后的 reward 也不改变期望。实现时写一个把回报当常数的代理 loss，它的值不说明策略的好坏。只在对的回答上做 SFT，同一道题上方向和策略梯度一样，长短按通过率的倒数放大'
keyPoints:
  - '目标是 $J(\theta) = \mathbb E_{\tau \sim \pi_\theta}[R(\tau)]$。对数导数技巧 $\nabla_\theta p_\theta = p_\theta \nabla_\theta \log p_\theta$ 给出 $\nabla J = \mathbb E[R(\tau)\, \nabla \log p_\theta(\tau)]$；$\log p_\theta(\tau)$ 里转移概率那几项不含 $\theta$，求导以后只剩 $\sum_t \nabla \log \pi_\theta(a_t \mid s_t)$，所以只要能采样就能估计'
  - '策略梯度定理（Sutton 等 1999 的定理 1）：$\nabla J = \sum_s d^\pi(s) \sum_a Q^\pi(s, a)\, \nabla \pi(a \mid s)$，没有 $\partial d^\pi / \partial \theta$ 这一项。从固定的起点出发时，$d^\pi(s) = \sum_t \gamma^t \Pr(s_t = s)$ 是折扣的访问权重，不归一化；Sutton & Barto 第 2 版式 13.5 用归一化的分布，写成「正比于」'
  - 'REINFORCE（Williams 1992）用采到的回报代替 $Q^\pi$，对 $\nabla J$ 无偏。第 $t$ 步的动作影响不了之前的 reward，所以 score 只乘它之后的回报 $R_t$（reward-to-go），期望不变；只有结果奖励、$\gamma = 1$ 时它就是整条回答的 reward。它通常降低方差，但不一定（本页「推导」一节有反例）'
  - 'softmax 的 score 是 one-hot 减概率，$\partial \log \pi_a / \partial z_b = \mathbb 1[a = b] - \pi_b$。实现时写代理 loss $-\frac1N \sum_i \mathrm{sg}(R_i) \log \pi_\theta(y_i)$（$\mathrm{sg}$ 表示不求导），自动求导给出的就是 REINFORCE 的估计取负号；它的值不衡量策略的好坏，给 reward 加一个常数它就变，期望的梯度却不变'
  - '只在对的回答上做 SFT，同一道题上的方向是 $\nabla \log J = \nabla J / J$，和策略梯度同向、长短是它的 $1/J$ 倍，按题看就是给通过率低的题更大的权重；MaxRL（2602.02710）从这里出发。两者还差在数据是谁采的、错的回答用不用'
stats:
  - { value: "1992", label: "Williams 在 Machine Learning 第 8 卷提出 REINFORCE，名字是 REward Increment = Nonnegative Factor × Offset Reinforcement × Characteristic Eligibility 的缩写" }
  - { value: "0.755 → 0.732", label: "本页的玩具策略上每个 token 加 KL 惩罚以后，reward-to-go 让单条样本的估计在 12 个参数上的方差之和从 0.755 降到 0.732（示意）" }
  - { value: "最多 20 倍", label: "MaxRL（2602.02710，v3）的摘要说它测试时扩展的效率比 GRPO 最多高 20 倍，在所有测过的模型和任务上 Pareto 占优" }
questions:
  - id: pg-log-derivative
    type: 概念
    q: 从 $J(\theta) = \mathbb E_{\tau \sim \pi_\theta}[R(\tau)]$ 推出 $\nabla J = \mathbb E[R(\tau) \sum_t \nabla \log \pi_\theta(a_t \mid s_t)]$。为什么环境的转移概率不出现？对 LLM，按 token 写和把整条回答当成一个动作写，有什么区别？
    a: |
      **对数导数技巧。** 轨迹 $\tau = (s_0, a_0, s_1, a_1, \dots)$ 的概率是

      $$
      p_\theta(\tau) = p(s_0) \textstyle\prod_t \pi_\theta(a_t \mid s_t) P(s_{t+1} \mid s_t, a_t)
      $$

      $J = \sum_\tau p_\theta(\tau) R(\tau)$，$R(\tau)$ 是这条轨迹的回报，不含 $\theta$。求导时把 $\nabla p_\theta$ 换成 $p_\theta \nabla \log p_\theta$，对 $\tau$ 的求和就又是一个期望：

      $$
      \nabla J = \mathbb E_\tau\big[R(\tau)\, \nabla \log p_\theta(\tau)\big]
      $$

      **转移概率为什么消失。** 取对数以后连乘变成相加，$\log p(s_0)$ 和每一项 $\log P(s_{t+1} \mid s_t, a_t)$ 都不含 $\theta$，导数是 0，只剩 $\nabla \log p_\theta(\tau) = \sum_t \nabla \log \pi_\theta(a_t \mid s_t)$。所以估计梯度只要能按策略采样、能算采到的动作的对数概率，不需要知道 $P$，也不需要 $R$ 对动作可导（reward 可以是 0/1 的判对）。代价是方差大：只用回报的大小给整条轨迹打分。

      **期望要对当前的策略取。** 式子里的期望是 $\tau \sim \pi_\theta$，用别的策略采的数据就要乘重要性权重；PPO、GRPO 在同一批数据上多更新几步时用概率比 $\rho_t$ 修正，见「PPO 细节：clip、GAE 与 value model」那一页。

      **LLM 的两种写法。** 状态是 $(x, y_{<t})$，动作是 $y_t$，转移把 $y_t$ 接在后面，所以 $\log \pi_\theta(y \mid x) = \sum_t \log \pi_\theta(y_t \mid x, y_{<t})$。只有结果奖励、没有逐 token 的 reward 和 baseline 时，「每个 token 乘 $R$ 再加起来」和「整条回答的 $\nabla \log \pi_\theta(y \mid x)$ 乘 $R$」是同一个式子。Back to Basics（2402.14740）§2.2 说 reward 只在整条回答写完时给，把整条回答当成一个动作（bandit 的写法）可能更合适。两种写法分开的地方：每个 token 都有 KL 惩罚（reward-to-go 才起作用）、baseline 随前缀变（value model）、token 级的概率比和 clip，以及 loss 怎么在 token 之间汇总（见「token 级与序列级 loss 聚合」那一页）。

      **追问：GRPO 能从策略梯度定理推出来吗？** 2026 年的 2606.29238（3 位作者，只看了摘要）说给出了从策略梯度定理出发对 GRPO 的严格推导，并指出只有结果奖励时同一条回答的每个 token 拿到一样的优势，token 级的信用分配塌成一个数；它证明这会带来随训练加剧的梯度稀疏，在 `Nemotron-4B` 和 GSM8K 上用奇异值分解看到梯度矩阵的有效秩约为 2（组大小 2、4、8 都一样，只有这一个模型和数据集），把它形式化为组内优势加起来是 0 带来的秩 2 结构，还推出了 GRPO 的 baseline 最优的条件（摘要没写是哪些条件）。
  - id: pg-theorem
    type: 概念
    q: 策略梯度定理 $\nabla J = \sum_s d^\pi(s) \sum_a Q^\pi(s, a)\, \nabla \pi(a \mid s)$ 里的 $d^\pi$ 和 $Q^\pi$ 各是什么？为什么没有 $\partial d^\pi / \partial \theta$？reward-to-go 为什么不改变期望，它一定降低方差吗？
    a: |
      **$Q^\pi$ 和 $d^\pi$。** $Q^\pi(s, a)$ 是在 $s$ 先做 $a$、之后按 $\pi$ 走的期望回报。Sutton 等 1999 给了两种写法：平均 reward 的写法里 $d^\pi$ 是平稳分布；从固定的起点 $s_0$ 出发时，$d^\pi(s) = \sum_{t \ge 0} \gamma^t \Pr(s_t = s \mid s_0, \pi)$，论文叫它折扣的访问权重，不归一化（不会终止、$\gamma < 1$ 时加起来是 $1/(1 - \gamma)$）。定理 1 对两种写法都成立。Sutton & Barto 第 2 版式 13.5 换成归一化的 on-policy 分布 $\mu$，写成 $\nabla J \propto \sum_s \mu(s) \sum_a q_\pi(s, a)\, \nabla \pi(a \mid s)$，回合制时比例常数是平均回合长度。

      **为什么没有 $\partial d^\pi / \partial \theta$。** 对 $V^\pi(s) = \sum_a \pi(a \mid s) Q^\pi(s, a)$ 求导，一项是 $\sum_a \nabla \pi(a \mid s)\, Q^\pi(s, a)$，另一项是 $\sum_a \pi(a \mid s)\, \nabla Q^\pi(s, a)$，而 $\nabla Q^\pi(s, a) = \gamma \sum_{s'} P(s' \mid s, a)\, \nabla V^\pi(s')$。把后一项一直展开，每一步都乘上转移到下一个状态的概率，加起来就是「从 $s_0$ 出发第 $t$ 步在 $s$ 的概率乘 $\gamma^t$」，也就是 $d^\pi(s)$。状态分布的变化已经被这样展开吸收掉了。论文说这正方便采样：按 $\pi$ 走到的状态上，$\sum_a \nabla \pi(a \mid s)\, Q^\pi(s, a)$ 就是无偏的估计。

      **reward-to-go。** 写成期望，$\nabla J = \mathbb E\big[\sum_t \gamma^t Q^\pi(s_t, a_t)\, \nabla \log \pi(a_t \mid s_t)\big]$；用采到的回报代替 $Q^\pi$ 就是 REINFORCE。直接用对数导数技巧时，每个 $\nabla \log \pi(a_t \mid s_t)$ 乘的是整条的回报，里面也有 $t$ 之前的 reward。对 $k < t$，$r_k$ 在选 $a_t$ 之前已经定了，给定到 $s_t$ 为止的历史，$\mathbb E[\nabla \log \pi(a_t \mid s_t)] = \sum_a \nabla \pi(a \mid s_t) = \nabla 1 = 0$，所以 $\mathbb E[r_k\, \nabla \log \pi(a_t \mid s_t)] = 0$。去掉这些项期望不变，只剩 $t$ 之后的回报 $R_t$。

      **不一定降低方差。** 去掉的是期望为 0 的项，但它们和留下的项可能相关。本页「推导」一节的反例里，每个 token 固定扣 0.2，reward-to-go 反而让方差从 0.278 升到 0.330；去掉的那一份代价恰好起了 baseline 的作用。加 KL 惩罚时（「图示」第 ④ 步）它从 0.755 降到 0.732。一般说它常常降方差，并不总是。

      **收敛。** Agarwal 等（1908.00261）证明表格型的 softmax 参数化下，用精确梯度、步长不超过 $(1 - \gamma)^3 / 8$、起始分布处处为正时，策略梯度得到的价值收敛到 $V^*$，但只证了渐近的收敛，没有给速度。他们还指出，最优策略是确定的，softmax 要把参数推到无穷远才达到它，而接近确定的策略梯度接近 0。
  - id: pg-softmax-calc
    type: 计算
    q: 一个位置上的 softmax 有 3 个 token，logits 取 $z = \log(0.5, 0.3, 0.2)$。采到第 2 个 token，reward 是 $R = 1$。算 $\nabla_z \log \pi$ 和这一个样本的 REINFORCE 估计；步长 $\eta = 1$ 更新一次以后三个概率各是多少？$R$ 总是正数时，每次都把采到的 token 推高，为什么期望上还是对的？
    a: |
      **score。** $\log \pi_a = z_a - \log \sum_b e^{z_b}$，对 $z_b$ 求导是 $\mathbb 1[a = b] - \pi_b$。采到第 2 个 token，one-hot $(0, 1, 0)$ 减去 $(0.5, 0.3, 0.2)$：

      $$
      \nabla_z \log \pi_2 = (-0.5,\ 0.7,\ -0.2)
      $$

      乘 $R = 1$，这一个样本的估计就是 $(-0.5, 0.7, -0.2)$。三个分量加起来是 0：logits 整体加一个常数，softmax 不变。

      **更新一次。** $z \leftarrow z + \eta \cdot (-0.5, 0.7, -0.2)$，新的概率正比于 $0.5 e^{-0.5}$、$0.3 e^{0.7}$、$0.2 e^{-0.2}$，也就是 $0.303$、$0.604$、$0.164$，加起来是 $1.071$，归一化以后是 $(0.283, 0.564, 0.153)$。采到的 token 从 0.3 升到 0.564，另外两个按原来的概率往下压，相对的比例 $\pi_1 : \pi_3$ 从 $2.5$ 变成 $1.85$：第 1 个 token 的 logit 降得多，因为它原来的概率大。

      **为什么期望上是对的。** $R$ 恒为 1 时，按 $\pi$ 平均，$\mathbb E[\nabla_z \log \pi_a] = \sum_a \pi_a (e_a - \pi) = \pi - \pi = 0$：概率大的 token 采到得多，但每次推高的幅度 $1 - \pi_a$ 小，采到别的 token 时它又被压下去 $\pi_a$，正好抵消。所以 $R$ 是常数时期望的梯度是 0，一次一次的更新只是在随机游走。$R$ 依赖于采到哪个 token 时，期望才不是 0；减去一个不依赖于这个动作的 baseline，只有「比平均好」的才被推高，期望不变、方差可以小得多，见「baseline、优势与方差缩减」那一页。
  - id: pg-surrogate
    type: 概念
    q: 实现 REINFORCE 时为什么要写 `loss = -(logp * R.detach()).mean()`？$R$ 不 detach 会怎样？这个 loss 的数值能不能说明训练在变好？
    a: |
      **代理 loss。** 自动求导只会对一个标量求梯度，所以写一个求导以后正好是 REINFORCE 估计的函数：

      $$
      L(\theta) = -\frac1N \sum_{i=1}^N \mathrm{sg}(R_i)\, \log \pi_\theta(y_i \mid x)
      $$

      $\mathrm{sg}$ 表示不求导（`detach`）。$\nabla L = -\frac1N \sum_i R_i \nabla \log \pi_\theta(y_i \mid x)$，正好是估计取负号，最小化 $L$ 就是沿估计的方向上升。本页「手撕」一节的测试用 PyTorch 对这个 loss 求导，和手写的结果差不到 $10^{-12}$。

      **为什么 $R$ 要当常数。** $R_i$ 是采样的结果：采到哪条回答、verifier 判对没有，不是 $\theta$ 的可微函数。推导里 $\nabla J = \mathbb E[R\, \nabla \log p_\theta]$ 的 $R$ 就是一个数。$R$ 要是带着计算图（例如用一个可微的打分直接算出来），不 detach 的话自动求导也会对它求导，多出一项，结果就不是这个目标的梯度了。同理，baseline 和优势也要 detach。

      **loss 的值不说明好坏。** 它的值依赖于这一批采到了什么，换一批样本、或者给每个 $R$ 加一个常数，值就变了，期望的梯度却不变（$\mathbb E[\nabla \log \pi] = 0$）。本页「图示」第 ⑤ 步里，$R$ 都加 1，$L$ 从 1.004 变成 2.885。策略变好时，对的回答的 $\log \pi$ 变大，$L$ 可能变小，也可能因为对的回答变多、更多的项进了求和而变大。看训练要看 reward 的曲线和验证集上的准确率，不看这个 loss。

      **汇总的方式也会改梯度。** $N$ 条回答、每条很多 token 时，$\log \pi_\theta(y_i \mid x)$ 是 token 的对数概率之和；按回答平均、按 token 平均还是除以常数，会改变每个 token 的分量，见「token 级与序列级 loss 聚合」那一页。

      **追问：每个 token 都要反传吗？** 2026 年的 `PS-PPO`（2606.29758，2 位作者，ICML 2026，只看了摘要）说中间的前缀常常已经大体决定了最后的结果。它按题目给出一个截断位置的分布，每条轨迹抽一个截断的时间步，更新时只对抽到的前缀反传，再用重要性权重修正，使截断以后的梯度估计对整条轨迹的目标仍然无偏；摘要说训练的计算量和显存峰值大幅下降，准确率和强的无 critic 基线相当，没给数字。
  - id: pg-vs-sft
    type: 对比
    q: 对照本页「图示」一节，REINFORCE（第 ③ 步）和只在对的回答上做 SFT（第 ⑥ 步）用的是同样 4 条样本，两者的方向、长短和用到的数据有什么不同？拒绝采样微调和策略梯度是什么关系？
    a: |
      - **方向。** 一道题、reward 只有 0 和 1 时，记通过率 $p = J$。$\nabla p = \sum_y \pi(y) R(y)\, \nabla \log \pi(y) = p \cdot \mathbb E[\nabla \log \pi(y) \mid R = 1]$，所以对的回答上 score 的平均是 $\nabla p / p = \nabla \log p$，和 $\nabla p$ 同向。图里第 ⑥ 步主色的柱子 $(-0.5, 0.2, 0.3)$ 是第 ③ 步的 $(-0.25, 0.1, 0.15)$ 除以对的比例 $\hat p = 0.5$；灰色换成 $\nabla \log J = \nabla J / 0.49$。
      - **长短和按题的权重。** SFT 估的是 $\nabla \log p$，长短是策略梯度的 $1/p$ 倍。一道题上这只是步长，多道题一起训时就是权重：最大似然把每道题的梯度乘 $1/p(x)$，通过率 0.1 的题的系数是通过率 0.9 的 9 倍；期望 reward 的策略梯度对每道题一样。MaxRL（2602.02710，v3 正文 §3.1）把 $\log p$ 按 $1 - p$ 展开，说期望 reward 只保留了一阶项，并提出一族随采样的预算在两者之间插值的目标。
      - **错的回答。** 第 ③ 步里 `AA`、`AC` 的 $R = 0$，对估计没有贡献；第 ⑥ 步直接丢掉。两者在这里都不用错的回答。加了 baseline 以后（「baseline、优势与方差缩减」那一页），错的回答的优势是负的，策略梯度会把它们往下压，SFT 做不到。
      - **全错和全对的题。** 4 条全错时 $\hat p = 0$，SFT 没有可训的数据，REINFORCE 的估计是 0；4 条全对时 SFT 照样把它们的概率往上推，加了组内 baseline 的策略梯度这时是 0。
      - **数据是谁采的。** 拒绝采样微调（从当前模型采、留下判对的、做 SFT）在同一道题上就是第 ⑥ 步；数据要是来自别的模型（蒸馏）或人写的答案，就不是策略梯度了，期望不是对当前的 $\pi_\theta$ 取的。
      - **追问：只用正优势的回答更新会怎样？** 2026 年的 2606.16154（9 位作者，只看了摘要）从 token 级的梯度出发，给出一套预测每次更新怎样改变下一个 token 的概率和熵的分类，说训练稳不稳同时取决于优势的符号和当前策略下 token 的分布；据此提出 `WAPO`，一个只在正优势的回答上更新的在线 clip 策略梯度目标，摘要说在数学推理和多跳问答的 benchmark 上提升了训练的稳定性，在多个模型族上和基线持平或更好，没给数字。熵怎么随这样的更新变，见「熵塌缩与 clip-higher」那一页。
  - id: pg-code
    type: 手撕
    q: 用 NumPy 写词表 3、长度 2 的玩具策略上的 score function、穷举的精确梯度、REINFORCE 的估计、reward-to-go 和代理 loss。怎么测它们写对了？
    a: |
      实现见本页「手撕」一节的 `policy_gradient.py`，要点：

      - **score**：两层 softmax 分开算，第 1 个 token 的 score 是 one-hot 减 $\pi_1$，第 2 个 token 只动第 $y_1$ 行的 logits；用 log-softmax 算，不先算概率再取对数。
      - **精确梯度**：枚举 9 条回答，按 $\pi(y) R(y)$ 加权 score。
      - **REINFORCE**：样本上 $(R + \text{shift}) \nabla \log \pi$ 的平均，`shift` 是给每条 reward 加的常数。
      - **reward-to-go**：每个 token 的 reward 当成数，第 2 个 token 的 score 只乘 $r_2$，第 1 个乘 $r_1 + r_2$。
      - **代理 loss 和 SFT**：$-\mathrm{mean}((R + \text{shift}) \log \pi)$；SFT 只平均 reward 为 1 的样本的 score。

      **测试要查的。** 精确梯度等于对 $J$ 做中心差分（12 个参数都查）；score 按 $\pi$ 的期望是 0；单条样本的估计按 $\pi$ 平均等于精确梯度，加不加常数都一样；用 `mulberry32` 固定种子采 20000 条，估计离精确梯度不到 0.01；reward-to-go 和整条回报的期望都等于带 KL 惩罚的目标的差分，方差 0.755 和 0.732，每个 token 扣 0.2 时反过来是 0.278 和 0.330；代理 loss 的差分（$R$ 不变）等于估计取负号，PyTorch 的自动求导也一样；SFT 等于估计除以 $\hat p = 0.5$；图里的读数。
related: [mdp-bellman, loss-aggregation]
papers:
  - { title: "Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning", url: "https://doi.org/10.1007/BF00992696", year: 1992 }
  - { title: "Policy Gradient Methods for Reinforcement Learning with Function Approximation", url: "https://proceedings.neurips.cc/paper_files/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html", year: 1999 }
  - { title: "Reinforcement Learning: An Introduction (2nd edition)", url: "http://incompleteideas.net/book/the-book-2nd.html", year: 2018 }
  - { title: "On the Theory of Policy Gradient Methods: Optimality, Approximation, and Distribution Shift", arxiv: "1908.00261", year: 2019 }
  - { title: "Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs", arxiv: "2402.14740", year: 2024 }
  - { title: "Maximum Likelihood Reinforcement Learning", arxiv: "2602.02710", year: 2026 }
  - { title: "A Gradient Perspective on RLVR Stability and Winner Advantage Policy Optimization", arxiv: "2606.16154", year: 2026 }
  - { title: "On the Policy Gradient Foundations of Group Relative Policy Optimization: Credit Assignment, Gradient Sparsity, and Rank Collapse", arxiv: "2606.29238", year: 2026 }
  - { title: "PS-PPO: Prefix-Sampling PPO for Critic-Free RLHF", arxiv: "2606.29758", year: 2026 }
reviewed: false
updated: 2026-12-17
---
import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import PolicyGradientStepper from '@/components/viz/PolicyGradientStepper';

## 直觉

「MDP、回报与 Bellman 方程」那一页先求价值、再对价值贪心。策略梯度换一条路：把策略写成带参数 $\theta$ 的分布 $\pi_\theta(a \mid s)$，直接对期望回报 $J(\theta)$ 求梯度、做梯度上升。LLM 本来就是这样一个分布，每一步输出下一个 token 的 softmax，所以 LLM 的 RL 大多从策略梯度出发。

难处在于 $J$ 是对策略自己采的轨迹取的期望，采样这一步没法直接求导。对数导数技巧把梯度也写成一个期望：采一批轨迹，每条的回报乘上它的对数概率的梯度，平均起来就是 $\nabla J$ 的无偏估计。这就是 REINFORCE（Williams 1992，名字是 REward Increment = Nonnegative Factor × Offset Reinforcement × Characteristic Eligibility 的缩写）。它只要求能采样、能算采到的动作的对数概率，reward 可以是 0/1 的判对，环境的模型也不用知道；代价是方差大。

<mark>策略梯度把「回报的梯度」变成「回报乘对数概率的梯度」的期望，采样就能估计。环境的转移概率从梯度里消失，每一步只需要乘它之后的回报。实现时写一个把回报当常数的代理 loss，它的值本身不说明好坏。</mark>

## 图示

<PolicyGradientStepper client:visible />

词表只有 A、B、C，回答长 2 个 token，9 条回答里 verifier 判对 5 条，所以每一步的梯度都能枚举出精确值，和样本上的估计放在一起比。右边只画对第 1 个 token 的 logits $z_1$ 的 3 个分量：灰色是精确值，主色是固定的 4 条样本上的估计。第 ① 到 ③ 步从精确梯度走到 score function 和 REINFORCE；第 ④ 步给每个 token 加 KL 惩罚，看 reward-to-go 改了什么；第 ⑤ 步是代理 loss，第 ⑥ 步是只在对的回答上做 SFT。策略、reward 和样本都是编的，图里的数按公式精确算出，示意。电脑上把鼠标移到表的行、柱子或读数上（手机上点一下），「手撕」里对应的一行一起高亮。

## 推导

**目标和对数导数技巧。** 从起始状态出发、按 $\pi_\theta$ 走，回报 $R(\tau) = \sum_t \gamma^t r_t$，目标 $J(\theta) = \mathbb E_{\tau \sim \pi_\theta}[R(\tau)]$。$\nabla_\theta p_\theta(\tau) = p_\theta(\tau) \nabla_\theta \log p_\theta(\tau)$，而 $\log p_\theta(\tau)$ 里只有策略那几项含 $\theta$：

$$
\nabla J = \mathbb E_\tau\Big[R(\tau) \sum_t \nabla \log \pi_\theta(a_t \mid s_t)\Big]
$$

$\nabla \log \pi_\theta(a \mid s)$ 叫 score function。按 $\pi$ 平均它是 0，$\sum_a \pi(a \mid s)\, \nabla \log \pi(a \mid s) = \nabla \sum_a \pi(a \mid s) = 0$，这一条后面要反复用。图里第 ② 步的第一行读数就是它。

**策略梯度定理。** Sutton 等 1999 的定理 1 把梯度写成 $\nabla J = \sum_s d^\pi(s) \sum_a Q^\pi(s, a)\, \nabla \pi(a \mid s)$，里面没有状态分布对 $\theta$ 的导数；从固定的起点出发时 $d^\pi(s) = \sum_t \gamma^t \Pr(s_t = s)$ 是不归一化的折扣权重。写成对轨迹的期望：

$$
\nabla J = \mathbb E\big[\textstyle\sum_t \gamma^t Q^\pi(s_t, a_t) \nabla \log \pi_\theta(a_t \mid s_t)\big]
$$

**REINFORCE 和 reward-to-go。** 用采到的回报代替 $Q^\pi(s_t, a_t)$，就得到 REINFORCE 的估计。第 $t$ 步的动作影响不了它之前的 reward：给定到 $s_t$ 为止的历史，score 的条件期望是 0，所以 $t$ 之前的 reward 乘上 $\nabla \log \pi(a_t \mid s_t)$ 期望为 0，可以去掉，只留 $t$ 之后的回报 $R_t = \sum_{k \ge t} \gamma^{k - t} r_k$。$N$ 条轨迹上：

$$
\hat g = \frac1N \sum_{i=1}^N \sum_t \gamma^t R_{i,t}\, \nabla \log \pi_\theta(a_{i,t} \mid s_{i,t})
$$

它对 $\nabla J$ 无偏。Williams 1992 的定理 1（定理 2 是回合制的版本）说，学习率对所有参数相同时，更新的期望正好是学习率乘期望 reward 的梯度；学习率因参数而异时，只保证两者的内积不为负。LLM 上 $\gamma = 1$，只有结果奖励时每个 token 的 $R_t$ 都是整条回答的 reward，reward-to-go 什么也不改；每个 token 都扣 KL 惩罚（PPO 的 RLHF 做法，见「PPO、DPO 与 GRPO」那一页）时，它让后面的 token 不再承担前面的惩罚，图里第 ④ 步就是这样。

<Callout type="warn">
reward-to-go 去掉的是期望为 0 的项，不保证方差变小。本页的玩具策略上，每个 token 固定扣 0.2、不加 KL 时，单条样本的估计在 12 个参数上的方差之和，整条回报是 0.278，reward-to-go 反而是 0.330：第 2 个 token 的系数从 $R - 0.4$ 变成 $R - 0.2$，被去掉的那一份代价在这里起了 baseline 的作用（这两个数是本页「手撕」一节的代码按 $\pi$ 精确算的）。
</Callout>

**softmax 的 score。** $\pi = \mathrm{softmax}(z)$ 时，$\log \pi_a = z_a - \log \sum_b e^{z_b}$，对 $z_b$ 求导：

$$
\frac{\partial \log \pi_a}{\partial z_b} = \mathbb 1[a = b] - \pi_b
$$

采到的 token 的 logit 往上推 $1 - \pi_a$，其余的按自己的概率往下压。图里第 1 个 token 是 A 的回答，$z_1$ 那一部分是 $(0.5, -0.3, -0.2)$。乘上 $R$ 以后，reward 为 0 的回答对梯度没有贡献；reward 都是正数时，每个采到的 token 都被推高，靠「采到得多的推得少」在期望上抵消。

**代理 loss。** 实现时写 $L(\theta) = -\frac1N \sum_i \mathrm{sg}(R_i) \log \pi_\theta(y_i \mid x)$，自动求导给出 $-\hat g$。$R$ 要当常数，它是采样的结果，不是 $\theta$ 的可微函数。$L$ 的值和回报的高低没有固定的关系：图里第 ⑤ 步给 $R$ 都加 1，$L$ 从 1.004 变成 2.885，期望的梯度不变。

**和 SFT 的关系。** 一道题的 reward 只有 0 和 1 时，通过率 $p$ 的梯度是 $\nabla p = p\, \mathbb E[\nabla \log \pi(y) \mid R = 1]$，所以只在对的回答上做 SFT，估计的是 $\nabla \log p = \nabla p / p$：同一道题上和策略梯度同向，长短是它的 $1/p$ 倍。图里第 ⑥ 步的 SFT 方向是第 ③ 步的估计除以对的比例 0.5。多道题一起训时，$1/p(x)$ 就成了每道题的权重，难题的分量更大；这就是拒绝采样微调和期望 reward 的 RL 的差别。

## 手撕

NumPy：`score` 算两层 softmax 的 score function，`exact_gradient` 枚举 9 条回答得到精确梯度，`reinforce` 是样本上的估计（可以给 reward 加常数），`per_token` 是逐 token 的 reward 下整条回报和 reward-to-go 两种做法，`surrogate_loss` 是代理 loss，`sft_on_correct` 只在对的回答上平均 score。策略和样本都和本页的图一样。测试检查精确梯度等于数值差分、score 的期望是 0、估计无偏、固定种子采 20000 条时接近精确梯度、reward-to-go 不改变期望（以及方差反而变大的例子）、PyTorch 对代理 loss 的自动求导和手写的一样，以及图里的读数。

<AnnotatedCode src="rl-basics/policy_gradient.py" region="main" />
```

`summary`、`keyPoints`、`stats` 是纯文本或只有公式（D49），`stats` 第二条是本页的玩具策略算出来的，标「示意」。回答（`AA`、`BA` 等两个大写字母）在正文和答案里都放进反引号，否则构建会把它们当成没登记的缩写；图注、README 和代码里不受限制。2026 年 6 月以后的 2606.29238、2606.29758、2606.16154 只出现在 `pg-log-derivative`、`pg-surrogate`、`pg-vs-sft` 的「**追问…**」里，都写了「只看了摘要」。`Nemotron-4B`、`PS-PPO`、`WAPO` 只在反引号里。

- [ ] **Step 9: 词表**

`src/data/glossary.ts`，列表的最后：

原文：

```ts
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

改成：

```ts
    {
      term: 'REINFORCE',
      full: 'REward Increment = Nonnegative Factor × Offset Reinforcement × Characteristic Eligibility',
      zh: '用采样回报的策略梯度',
      desc: '用采到的回报乘上动作的对数概率的梯度来估计期望回报的梯度，这个估计是无偏的；再减去一个不依赖于这个动作的 baseline，期望不变。Williams 1992 提出，名字是他起的缩写。',
      topic: 'policy-gradient',
    },
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

`full` 是 Williams 1992 第 234 页的原话（「The name is an acronym for "REward Increment = Nonnegative Factor × Offset Reinforcement × Characteristic Eligibility"」）。`zh`、`desc` 是纯文字，过了禁用词。

- [ ] **Step 10: 已有页面的指向和 `related`**

`src/content/topics/alignment-rl/ppo-dpo-grpo.mdx`，「推导」里「**PPO（RLHF 版）。**」那一段的最后一句：

原文：

```markdown
梯度为 0，防止在同一批数据上更新过头。
```

改成：

```markdown
梯度为 0，防止在同一批数据上更新过头。$\rho_t = 1$ 时 clip 目标的梯度就是以 $\hat A_t$ 为权重的策略梯度；对数导数技巧、reward-to-go 和把回报当常数的代理 loss 见「策略梯度定理与 REINFORCE」那一页（那一页把 LLM 的动作写成 $y_t$，本页写 $o_t$）。
```

`src/content/topics/alignment-rl/loss-aggregation.mdx`，「直觉」的第一句：

原文：

```markdown
GRPO 这一族方法的 loss，是很多 token 的 loss 汇总成的一个数。
```

改成：

```markdown
GRPO 这一族方法的 loss，是很多 token 的 loss 汇总成的一个数（每个 token 的那一项是策略梯度的代理 loss，见「策略梯度定理与 REINFORCE」那一页）。
```

`src/content/topics/alignment-rl/loss-aggregation.mdx`：

原文：

```yaml
related: [grpo-variants, rl-scaling, overthinking]
```

改成：

```yaml
related: [grpo-variants, rl-scaling, overthinking, policy-gradient]
```

`src/content/topics/reasoning/latent-reasoning.mdx`，`latent-rl` 的答案里「**为什么难做 RL。**」那一段的第一句：

原文：

```markdown
策略梯度要从策略里采样，还要算采到的东西的对数概率。
```

改成：

```markdown
策略梯度要从策略里采样，还要算采到的东西的对数概率（对数导数技巧把梯度写成对采样的期望，见「策略梯度定理与 REINFORCE」那一页）。
```

`src/content/topics/rl-basics/mdp-bellman.mdx`，`related` 的最后一项（9a 页面，执行前要复核）：

原文：

```yaml
  - exploration-bandits
```

改成：

```yaml
  - exploration-bandits
  - policy-gradient
```

四个页面都不改 `reviewed`、`updated`（都是 `reviewed: false`）。ppo-dpo-grpo 的 `related` 已经有 8 个（上限），不加；latent-reasoning 的 `related` 不加（前沿文件 D 节）。

- [ ] **Step 11: README**

`README.md`，联动 key 的清单：

原文：

```markdown
；mlp-backprop 的计算图节点
```

改成：

```markdown
；policy-gradient 的 `score`（第 ② 步的 9 行、那一步的第一行读数和 `policy_gradient.py` 里 `score` 算第 1 个 token 的一行）、`exact`（灰色的柱子、精确值那一行读数和 `exact_gradient` 里算权重的一行）、`est`（第 ③ 步的 4 行样本、第 ③ 和 ⑤ 步主色的柱子和读数，以及 `reinforce` 里每条的系数那一行）、`rtg`（第 ④ 步的 9 行、主色的柱子、方差那一行读数和 `per_token` 里第 2 个 token 的系数那一行）、`loss`（第 ⑤ 步的 4 行样本、loss 那一行读数和 `surrogate_loss` 的 return）、`sft`（第 ⑥ 步留下的 2 行、主色的柱子、读数和 `sft_on_correct` 里累加的一行）；mlp-backprop 的计算图节点
```

`README.md`，现有的解法：

原文：

```markdown
、`coding/mlp_backprop.py`（NumPy
```

改成：

```markdown
、`rl-basics/policy_gradient.py`（词表 {A, B, C}、长度 2 的玩具策略上的 score function、穷举的精确梯度、REINFORCE 的估计、逐 token 的 reward 下整条回报和 reward-to-go 两种做法、代理 loss 和只在对的回答上做 SFT，NumPy；测试检查精确梯度等于中心差分、score 的期望是 0、估计无偏（给 reward 加不加常数都一样）、用 `mulberry32` 固定种子采 20000 条时离精确梯度不到 0.01、reward-to-go 不改变期望（加 KL 惩罚时方差 0.755 → 0.732，每个 token 扣 0.2 时反而 0.278 → 0.330）、代理 loss 的差分和 PyTorch 的自动求导都等于估计取负号、SFT 是估计除以对的比例，以及 policy-gradient 的图的读数）、`coding/mlp_backprop.py`（NumPy
```

- [ ] **Step 12: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/policy-gradient.spec.ts`
Expected：`81 page(s) built`（`rl-basics/` 模块页 9a 已经有了，只多本页）；`16 passed`。

- [ ] **Step 13: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  103 passed (103)`、`Tests  839 passed (839)`；pytest `605 passed`；`81 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（在仓库根目录跑；没有这个 venv 就跳过）
Expected：`605 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1109 passed`、`11 skipped`（本页的 spec 8 × 2 个，`samples.spec.ts` 按页面数多 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 110、对比 66、计算 61、开放 68、手撕 55，共 360 题。首页「RL 基础」的卡片是「4 个知识点 · 23 题」，「手撕代码」是「61 个知识点 · 60 题」。

Run: `command grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文" src/content/topics/rl-basics solutions/rl-basics`
Expected：没有输出。

Run: `command grep -nwE "PG|VPG|IS|MC|ESS|NPG|TRPO|LOO|SC|CV|SNR|PI|VI|A2C|A3C" src/content/topics/rl-basics/policy-gradient.mdx | command grep -v "{ title:"`
Expected：没有输出（`PI` 在词表里是 Position Interpolation；本页的回答 `AC`、`BC` 在反引号里，不在这份清单里）。

Run: `command grep -n "#" solutions/rl-basics/policy_gradient.py | sed 's/^\([0-9]*:\)[^#]*#/\1#/' | command grep -wE "PG|VPG|IS|MC|ESS|NPG|TRPO|LOO|SC|CV|SNR|PI|VI|A2C|A3C|AC|BC"`
Expected：没有输出（只查注释；`CORRECT` 那一行的字符串 `"BC"` 是回答，不算）。

本页按 id 引用的论文都在 `papers` 里、`papers` 按 id 排好序，2026 年 6 月以后的 id 只出现在答案里：

```bash
f=src/content/topics/rl-basics/policy-gradient.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
```

Expected：`policy-gradient.mdx [] [] True` 和 `[]`。`papers` 里的三条 `url`（Williams 1992、Sutton et al. 1999、Sutton & Barto 第 2 版 2018）和 arXiv 的条目一起按年份排（三条都在 1908.00261 前面），不参与 id 的排序检查。

每句话最多一个全角冒号：

```bash
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"\$\$[\s\S]*?\$\$"," ",s); s=re.sub(r"\$[^$\n]*\$","X",s); s=re.sub(r"`[^`\n]*`","C",s); [print(t.strip()[:120]) for l in s.split("\n") for t in re.split(r"(?<=[。！？])",l) if t.count("：")>1]' src/content/topics/rl-basics/policy-gradient.mdx
```

Expected：没有输出。

- [ ] **Step 14: 量表格、公式和代码块**

起预览：`npx astro preview --port 4399 --host 127.0.0.1`（后台跑，记下 PID）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s node .superpowers/sdd/tools/measure.mjs rl-basics/policy-gradient/; done`
Expected：两种配色都是 `[1280 …] tables=[] displays=8 cut=0 minDisplaySlack=410 pageOverflow=0` 和 `[390 …] pageOverflow=0 scrollingDisplays=0`（本页没有表格）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs rl-basics/policy-gradient/`
Expected：`[1280] … scrollingPre=[] scrollingAc=[]`；390 下 `scrollingAc=[{"i":0,"over":229}]`（手撕代码在自己的框里横向滚动，和别的页面一样）。

改过的四个页面也量一遍（只加了正文里的一句话或 `related`，和改之前一样）：

Run: `for p in alignment-rl/ppo-dpo-grpo/ alignment-rl/loss-aggregation/ reasoning/latent-reasoning/ rl-basics/mdp-bellman/; do ORIGIN=http://127.0.0.1:4399/ SCHEME=light node .superpowers/sdd/tools/measure.mjs $p; done`
Expected：ppo-dpo-grpo `tables=[{"cw":760,"nat":662,"slack":98}] displays=4 cut=0 minDisplaySlack=64`，390 下 `scrollingDisplays=3`（三个目标函数的公式，改之前就在自己的框里滚动）；loss-aggregation `tables=[] displays=3 cut=0 minDisplaySlack=506`，390 下 0；latent-reasoning `tables=[{"cw":760,"nat":706,"slack":54}] displays=2 cut=0 minDisplaySlack=515`，390 下 0；mdp-bellman `tables=[] displays=7 cut=0 minDisplaySlack=426`，390 下 0。四个页面都是 `pageOverflow=0`。

量完按 PID 停掉预览，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 15: 人工看一遍**

1280 和 390、浅色和深色各看一遍：第 ① 步表里 9 行、5 个对的回答 R 是主色，读数 J = 0.490；第 ② 步 9 行的 score 不压线；第 ③ 步 4 行样本描边，`BA`、`CC` 的 R 是 1；第 ④ 步多一行方差 0.755 → 0.732；第 ⑤ 步 loss 1.004 和加 1 以后的 2.885、估计 (−0.25, 0.05, 0.20)；第 ⑥ 步只留 `BA`、`CC` 两行。柱子的刻度是 A、B、C，不和相邻的组挤在一起。390 下读数会折行，图里的字最小 7.5px（按 viewBox 缩放）。正文的 8 个公式在 390 下都不横向滚动；`Callout` 里每个 token 扣 0.2 的反例是 0.278 → 0.330。ppo-dpo-grpo、loss-aggregation、latent-reasoning 加的那句话读起来通顺、指向的链接能点。

- [ ] **Step 16: 提交**

```bash
git add solutions/rl-basics/policy_gradient.py solutions/rl-basics/test_policy_gradient.py src/content/topics/rl-basics/policy-gradient.mdx tests/e2e/policy-gradient.spec.ts src/data/glossary.ts src/content/topics/alignment-rl/ppo-dpo-grpo.mdx src/content/topics/alignment-rl/loss-aggregation.mdx src/content/topics/reasoning/latent-reasoning.mdx src/content/topics/rl-basics/mdp-bellman.mdx README.md
git commit -m "feat: policy-gradient topic, the fourth page of the rl-basics module, with the log-derivative trick and why the score has mean zero, the policy gradient theorem with the unnormalized discounted state visitation, REINFORCE and the name Williams gave it, reward-to-go and why it keeps the expectation (the variance of one sample from 0.755 to 0.732 on the figure, and a per-token cost under which it goes from 0.278 up to 0.330), the softmax score, the surrogate loss with the return held constant and what adding a constant to the reward changes, and SFT on the correct samples as the estimate over the pass rate, and the score, the exact gradient, REINFORCE, the per-token estimates, the surrogate loss and SFT on the correct samples in NumPy with the mulberry32 twin, tests and E2E; register REINFORCE; ppo-dpo-grpo, loss-aggregation and latent-reasoning point here; related mdp-bellman and loss-aggregation both ways"
```

---

### Task 3: baseline-advantage 的可拖动图（`BaselineExplorer`）

**推荐模型：** standard（数都按公式精确算；和 Task 4 的 NumPy 是同一个策略、同一套枚举）

**Files:**
- Create: `src/lib/baseline-advantage.ts`、`src/components/viz/BaselineExplorer.tsx`、`tests/unit/baseline-advantage.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `blx__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`Explorable`（`label`、`params: ParamDef[]`、`children(values)`）、`Board`。
- Produces：
  - `src/lib/baseline-advantage.ts`：`BL_PI`（`[0.4, 0.3, 0.2, 0.1]`）、`BL_R`（`[0, 0, 1, 1]`）、`BL_NAMES`（y₁ 到 y₄）、`BL_B`（`MIN` −0.2、`MAX` 1、`STEP` 0.02、`INIT` 0）、`BL_G`（`MIN` 2、`MAX` 8、`INIT` 4）；`blScore(a, pi?)`（`e_a − π`）、`blGradient(pi?, R?)`（∇J）、`blMoments(b, pi?, R?)`（`{ mean, variance }`，单条回答减去常数 b）、`blOptimal(pi?, R?)`（b*）、`blLoo(r)`、`blMean(r)`、`blCounts(G, K)`（G 分给 K 个回答的次数组合）、`blGroup(G, adv, pi?, R?)`（`{ mean, variance }`，G 条回答、优势由 `adv` 算）；几何 `BLX`（`W` 320、`H` 206、`Y_MAX` 0.4、`Y0` 150、`Y1` 28、左边 `LX0` 34 到 `LX1` 146、右边 `RX0` 194 到 `RX1` 306、图例 `LEGEND_Y1` 176、`LEGEND_Y2` 192、`LEGEND_X1` 34、`LEGEND_X2` 194）、`blY(v)`、`blBX(b)`、`blGX(G)`、`blVarPath()`、`blGroupPath(values)`、`blGroupCurves()`（`{ loo, mean }`，G = 2 到 8 的方差乘上 G）；格式 `blFmt(v, digits?)`（真正的负号）、`blVec(v, digits?)`。方差都指协方差矩阵的迹。
  - `src/components/viz/BaselineExplorer.tsx`：默认导出 `BaselineExplorer()`（页面里 `client:visible`），具名导出 `BaselinePlot({ b, G })`。`div.blx[data-b][data-g]`；左边的曲线 `g.blx__var[data-hl="var"]`（一条 `path.blx__hit`、一条 `path.blx__curve`）、灰点 `circle.blx__pt--er`、`g.blx__star[data-hl="bstar"]`、当前的点 `circle.blx__dot`；右边两条平的灰线 `line.blx__ref--none`、`line.blx__ref--er`，竖线 `line.blx__now`，`g.blx__grp--loo[data-hl="loo"]` 和 `g.blx__grp--mean[data-hl="mean"]`（各一条 `path.blx__hit`、一条 `path.blx__curve`、一个 `circle.blx__gdot`）；图例 `g.blx__legend`；读数 `div.blx__read` 里的 `p.blx__row`，`b[data-v]` 是 `var`、`mean`（第 1 行）、`bstar`、`vstar`、`ver`、`vnone`（第 2 行）、`loomean`、`loo`（第 3 行）、`f`、`meanv`（第 4 行）。
  - 联动 key：`var`（曲线和第 1 行读数）、`bstar`（b* 的点和第 2 行）、`loo`（留一的折线和第 3 行）、`mean`（减组均值的折线和第 4 行）。Task 4 的 `baseline_advantage.py` 用同样的四个 key（`moments` 里算方差的一行、`optimal_baseline` 的 return、`loo_advantages` 和 `mean_advantages` 的 return）。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/baseline-advantage.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { BaselinePlot } from '../../src/components/viz/BaselineExplorer';
import {
  BL_G,
  BL_PI,
  BL_R,
  BLX,
  blBX,
  blCounts,
  blFmt,
  blGradient,
  blGroup,
  blGroupCurves,
  blGX,
  blLoo,
  blMean,
  blMoments,
  blOptimal,
  blScore,
  blY,
} from '../../src/lib/baseline-advantage';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const read = (html: string, key: string) => html.match(new RegExp(`data-v="${key}">([^<]*)<`))?.[1];
const close = (u: number[], v: number[]) => u.forEach((x, k) => expect(x).toBeCloseTo(v[k], 12));
const GRAD = [-0.12, -0.09, 0.14, 0.07];

describe('one answer and a constant baseline', () => {
  it('the softmax score is e_a − π, and its squared norm is 1 − 2π_a + Σπ²', () => {
    close(blScore(2), [-0.4, -0.3, 0.8, -0.1]);
    const n2 = [0, 1, 2, 3].map((a) => blScore(a).reduce((s, x) => s + x * x, 0));
    close(n2, [0.5, 0.7, 0.9, 1.1]);
    close(blGradient(), GRAD);
  });

  it('a constant baseline keeps the expectation at ∇J for every b', () => {
    for (const b of [-0.2, 0, 0.3, 0.5, 1]) close(blMoments(b).mean, GRAD);
  });

  it('the variance is a parabola in b with its minimum at b* = E[‖∇log π‖² R] / E[‖∇log π‖²], not at E[R]', () => {
    const bs = blOptimal();
    expect(bs).toBeCloseTo(0.29 / 0.7, 12);
    expect(blMoments(0).variance).toBeCloseTo(0.243, 12);
    expect(blMoments(0.3).variance).toBeCloseTo(0.132, 12);
    expect(blMoments(bs).variance.toFixed(4)).toBe('0.1229');
    for (const b of [-0.2, 0, 0.3, 0.7, 1]) expect(blMoments(b).variance - blMoments(bs).variance).toBeCloseTo(0.7 * (b - bs) ** 2, 12);
  });

  it('with two actions b* puts each probability on the other reward, and b = E[R] can be worse than no baseline', () => {
    const pi = [0.8, 0.2];
    const R = [1, 0];
    expect(blOptimal(pi, R)).toBeCloseTo(0.2, 12);
    expect(blMoments(0.2, pi, R).variance).toBeCloseTo(0, 12);
    expect(blMoments(0, pi, R).variance).toBeCloseTo(0.0128, 12);
    expect(blMoments(0.8, pi, R).variance).toBeCloseTo(0.1152, 12);
  });

  it('a baseline that depends on the answer changes the expectation', () => {
    // b(y₃) = 0.5，其余 0：期望少了 0.5 × π(y₃) × ∇log π(y₃)
    const items = BL_PI.map((p, a) => blScore(a).map((s) => p * (BL_R[a] - (a === 2 ? 0.5 : 0)) * s));
    const m = [0, 1, 2, 3].map((k) => items.reduce((s, e) => s + e[k], 0));
    close(m, GRAD.map((g, k) => g - 0.5 * 0.2 * blScore(2)[k]));
  });
});

describe('a group of G answers', () => {
  it('leave-one-out and the group mean differ by exactly (G − 1)/G on every answer', () => {
    close(blLoo([1, 0, 0, 0]), [1, -1 / 3, -1 / 3, -1 / 3]);
    close(blMean([1, 0, 0, 0]), [0.75, -0.25, -0.25, -0.25]);
    for (const r of [[1, 0], [1, 1, 0], [0.2, 0.5, 0.8, 1.5, 0]]) {
      const f = (r.length - 1) / r.length;
      close(blMean(r), blLoo(r).map((x) => f * x));
    }
  });

  it('enumerates the counts with multinomial weights that sum to 1', () => {
    expect(blCounts(8, 4)).toHaveLength(165);
    expect(blCounts(2, 4)[0]).toEqual([2, 0, 0, 0]);
    for (const G of [2, 5, 8]) expect(blGroup(G, (r) => r).mean.length).toBe(4);
    // 不减 baseline：期望是 ∇J，方差是单条的 1/G
    for (const G of [2, 3, 8]) {
      const g = blGroup(G, (r) => r);
      close(g.mean, GRAD);
      expect(g.variance).toBeCloseTo(0.243 / G, 12);
    }
  });

  it('leave-one-out is unbiased for every G, and the group mean gives (G − 1)/G of ∇J with (G − 1)²/G² of the variance', () => {
    for (let G = BL_G.MIN; G <= BL_G.MAX; G++) {
      const loo = blGroup(G, blLoo);
      const mean = blGroup(G, blMean);
      const f = (G - 1) / G;
      close(loo.mean, GRAD);
      close(mean.mean, GRAD.map((g) => f * g));
      expect(mean.variance).toBeCloseTo(f * f * loo.variance, 12);
    }
  });

  it('leave-one-out pays for its noisy baseline: G times its variance is Var at b = E[R] plus (Var(R)·E‖∇log π‖² + ‖∇J‖²)/(G − 1)', () => {
    // Var(R) = 0.21，E‖∇log π‖² = 0.7，‖∇J‖² = 0.047，合起来 0.194
    for (let G = BL_G.MIN; G <= BL_G.MAX; G++) expect(G * blGroup(G, blLoo).variance).toBeCloseTo(0.132 + (0.21 * 0.7 + 0.047) / (G - 1), 12);
  });

  it('the curves of the figure: G times the variance, with leave-one-out above no baseline at G = 2', () => {
    const c = blGroupCurves();
    expect(c.loo.map((v) => v.toFixed(4))).toEqual(['0.3260', '0.2290', '0.1967', '0.1805', '0.1708', '0.1643', '0.1597']);
    expect(c.mean.map((v) => v.toFixed(4))).toEqual(['0.0815', '0.1018', '0.1106', '0.1155', '0.1186', '0.1207', '0.1223']);
    expect(c.loo[0]).toBeGreaterThan(0.243);
    expect(c.loo[1]).toBeLessThan(0.243);
    for (let i = 1; i < c.loo.length; i++) {
      expect(c.loo[i]).toBeLessThan(c.loo[i - 1]);
      expect(c.mean[i]).toBeGreaterThan(c.mean[i - 1]);
      expect(c.loo[i]).toBeGreaterThan(0.132);
      expect(c.mean[i]).toBeLessThan(0.132);
    }
  });
});

describe('the figure', () => {
  it('draws the curves inside their panels', () => {
    expect(blBX(-0.2)).toBe(BLX.LX0);
    expect(blBX(1)).toBe(BLX.LX1);
    expect(blGX(2)).toBe(BLX.RX0);
    expect(blGX(8)).toBe(BLX.RX1);
    expect(blY(0)).toBe(BLX.Y0);
    expect(blY(0.4)).toBe(BLX.Y1);
    for (const b of [-0.2, 1]) expect(blMoments(b).variance).toBeLessThan(BLX.Y_MAX);
    expect(Math.max(...blGroupCurves().loo)).toBeLessThan(BLX.Y_MAX);
    expect(BLX.LX1).toBeLessThan(BLX.RX0 - 30);
  });

  it('reads out the variances at b = 0 and G = 4', () => {
    const html = renderToStaticMarkup(<BaselinePlot b={0} G={4} />);
    expect(read(html, 'var')).toBe('0.2430');
    expect(read(html, 'mean')).toBe('(−0.12, −0.09, 0.14, 0.07)');
    expect(read(html, 'bstar')).toBe('0.4143');
    expect(read(html, 'vstar')).toBe('0.1229');
    expect(read(html, 'ver')).toBe('0.1320');
    expect(read(html, 'vnone')).toBe('0.2430');
    expect(read(html, 'loomean')).toBe('(−0.12, −0.09, 0.14, 0.07)');
    expect(read(html, 'loo')).toBe('0.1967');
    expect(read(html, 'f')).toBe('3/4');
    expect(read(html, 'meanv')).toBe('0.1106');
  });

  it('moves the dot with b and the readouts with G', () => {
    const html = renderToStaticMarkup(<BaselinePlot b={0.3} G={2} />);
    expect(read(html, 'var')).toBe('0.1320');
    expect(read(html, 'loo')).toBe('0.3260');
    expect(read(html, 'f')).toBe('1/2');
    expect(read(html, 'meanv')).toBe('0.0815');
    expect(html).toContain(`<circle class="blx__dot" cx="${blBX(0.3)}" cy="${blY(blMoments(0.3).variance)}"`);
    const c = blGroupCurves();
    expect(html).toContain(`<circle class="blx__gdot" cx="${blGX(2)}" cy="${blY(c.loo[0])}"`);
    expect(html).toContain(`<circle class="blx__gdot" cx="${blGX(2)}" cy="${blY(c.mean[0])}"`);
    expect(renderToStaticMarkup(<BaselinePlot b={-0.2} G={8} />)).toContain('data-b="−0.20"');
  });

  it('links the curves and the readouts by key, with transparent hit paths on the thin lines', () => {
    const html = renderToStaticMarkup(<BaselinePlot b={0} G={4} />);
    expect(count(html, /data-hl="var"/g)).toBe(2);
    expect(count(html, /data-hl="bstar"/g)).toBe(2);
    expect(count(html, /data-hl="loo"/g)).toBe(2);
    expect(count(html, /data-hl="mean"/g)).toBe(2);
    expect(count(html, /class="blx__hit"/g)).toBe(3);
    expect(count(html, /class="blx__gdot"/g)).toBe(2);
    expect(blFmt(-0.0004)).toBe('0.000');
    expect(blFmt(-0.12, 2)).toBe('−0.12');
  });
});
```

读数都是计划作者按公式算的（Design decision 4），Task 4 的 pytest 锁同样的数。几个能手算：softmax 的 score 是 $e_a - \pi$，平方范数是 $1 - 2\pi_a + \sum \pi^2 = 1.3 - 2\pi_a$，四个回答是 0.5、0.7、0.9、1.1；$\nabla J = \pi \odot (R - 0.3) = (-0.12, -0.09, 0.14, 0.07)$；单条回答的方差是 $0.7 b^2 - 0.58 b + 0.243$，最小在 $b^* = 0.29 / 0.7 = 0.4143$。两个动作、$\pi = (0.8, 0.2)$、$R = (1, 0)$ 时 $b^* = \pi_2 R_1 + \pi_1 R_2 = 0.2$（Greensmith et al. 2004 的 Example 1），方差是 0；$b = E[R] = 0.8$ 时 0.1152，比不减（0.0128）还大。留一的方差乘上 G 正好是 $0.132 + 0.194 / (G - 1)$（推导见 Task 4 的页面），所以读数在 4 位小数上不会碰到恰好进位的情况（3 位小数时 G = 5 的 0.1805、G = 2 的减组均值 0.0815 会碰到，所以读数都写 4 位）。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/baseline-advantage.test.tsx`
Expected：`Test Files  1 failed (1)`，`Error: Cannot find module '../../src/components/viz/BaselineExplorer'`（或 `../../src/lib/baseline-advantage`）。

- [ ] **Step 3: 策略、估计的期望和方差、几何**

新建 `src/lib/baseline-advantage.ts`：

```ts
/**
 * baseline-advantage 页的玩具问题：一道题、4 个候选回答（一步生成完），softmax 策略 π = (0.4, 0.3, 0.2, 0.1)，
 * 后两个回答对（reward 1）、前两个错（reward 0）。一条回答的估计是 (R(y) − b)∇log π(y)，梯度对 4 个 logit 求。
 * 4 个回答可以全部枚举，G 条回答按每个回答被采到的次数枚举，所以期望和方差（协方差矩阵的迹）都按公式精确算出；
 * 和 solutions/rl-basics/baseline_advantage.py 是同一套算法。
 */

/** 4 个回答的概率 */
export const BL_PI = [0.4, 0.3, 0.2, 0.1];
/** 4 个回答的 reward：后两个对 */
export const BL_R = [0, 0, 1, 1];
/** 图里 4 个回答的名字 */
export const BL_NAMES = ['y₁', 'y₂', 'y₃', 'y₄'];
/** 滑块：常数 baseline b 的范围（步长 0.02）和组的大小 G 的范围 */
export const BL_B = { MIN: -0.2, MAX: 1, STEP: 0.02, INIT: 0 };
export const BL_G = { MIN: 2, MAX: 8, INIT: 4 };

/** softmax 策略的 score：∇log π(a) = e_a − π */
export function blScore(a: number, pi: number[] = BL_PI): number[] {
  return pi.map((p, k) => (k === a ? 1 : 0) - p);
}

const dot = (u: number[], v: number[]) => u.reduce((s, x, k) => s + x * v[k], 0);

/** 估计的期望和方差：每个可能的估计 est 和它的概率 w，方差是 Σ w‖est − 期望‖²（先算期望，再算方差） */
function moments(items: { w: number; est: number[] }[]): { mean: number[]; variance: number } {
  const K = items[0].est.length;
  const mean = Array.from({ length: K }, (_, k) => items.reduce((s, it) => s + it.w * it.est[k], 0));
  const variance = items.reduce((s, it) => {
    const d = it.est.map((x, k) => x - mean[k]);
    return s + it.w * dot(d, d);
  }, 0);
  return { mean, variance };
}

/** 精确的梯度 ∇J = Σ π(a) R(a) ∇log π(a) */
export function blGradient(pi: number[] = BL_PI, R: number[] = BL_R): number[] {
  return pi.map((_, k) => pi.reduce((s, p, a) => s + p * R[a] * blScore(a, pi)[k], 0));
}

/** 采一条回答、减去常数 b：估计 (R(y) − b)∇log π(y) 的期望和方差 */
export function blMoments(b: number, pi: number[] = BL_PI, R: number[] = BL_R) {
  return moments(pi.map((p, a) => ({ w: p, est: blScore(a, pi).map((s) => (R[a] - b) * s) })));
}

/** 方差最小的常数 baseline：b* = E[‖∇log π‖² R] / E[‖∇log π‖²]（方差指协方差矩阵的迹） */
export function blOptimal(pi: number[] = BL_PI, R: number[] = BL_R): number {
  const n2 = pi.map((_, a) => dot(blScore(a, pi), blScore(a, pi)));
  return pi.reduce((s, p, a) => s + p * n2[a] * R[a], 0) / pi.reduce((s, p, a) => s + p * n2[a], 0);
}

/** 留一（RLOO）：A_i = r_i − 其余 G − 1 条的平均 */
export function blLoo(r: number[]): number[] {
  const G = r.length;
  const S = r.reduce((s, x) => s + x, 0);
  return r.map((x) => x - (S - x) / (G - 1));
}

/** 减组均值（GRPO 不除以 std、Dr. GRPO）：A_i = r_i − 组里 G 条的平均 */
export function blMean(r: number[]): number[] {
  const S = r.reduce((s, x) => s + x, 0);
  return r.map((x) => x - S / r.length);
}

/** 把 G 分给 K 个回答的所有次数组合，按字典序 */
export function blCounts(G: number, K: number): number[][] {
  if (K === 1) return [[G]];
  const out: number[][] = [];
  for (let c = G; c >= 0; c--) for (const rest of blCounts(G - c, K - 1)) out.push([c, ...rest]);
  return out;
}

const fact = (n: number): number => (n <= 1 ? 1 : n * fact(n - 1));

/**
 * 一道题采 G 条回答（独立同分布），估计 (1/G) Σ A_i ∇log π(y_i) 的精确期望和方差：
 * 按每个回答被采到的次数枚举，概率是多项分布，优势 A 由 adv 从 G 条回答的 reward 算出。
 */
export function blGroup(G: number, adv: (r: number[]) => number[], pi: number[] = BL_PI, R: number[] = BL_R) {
  const K = pi.length;
  const items = blCounts(G, K).map((c) => {
    const ys = c.flatMap((n, a) => Array.from({ length: n }, () => a));
    const A = adv(ys.map((a) => R[a]));
    const est = Array.from({ length: K }, (_, k) => ys.reduce((s, a, i) => s + A[i] * blScore(a, pi)[k], 0) / G);
    const w = c.reduce((s, n, a) => s * pi[a] ** n / fact(n), fact(G));
    return { w, est };
  });
  return moments(items);
}

/** 图的几何：左边是单条回答的方差随 b 变化，右边是 G 条回答的方差乘上 G，两边共用纵轴 0 到 Y_MAX */
export const BLX = {
  W: 320,
  H: 206,
  Y_MAX: 0.4,
  /** 纵轴：0 在 Y0，Y_MAX 在 Y1 */
  Y0: 150,
  Y1: 28,
  /** 左边的横轴：b 从 BL_B.MIN 到 BL_B.MAX */
  LX0: 34,
  LX1: 146,
  /** 右边的横轴：G 从 2 到 8 */
  RX0: 194,
  RX1: 306,
  LEGEND_Y1: 176,
  LEGEND_Y2: 192,
  LEGEND_X1: 34,
  LEGEND_X2: 194,
};

export function blY(v: number): number {
  return BLX.Y0 - (Math.min(v, BLX.Y_MAX) / BLX.Y_MAX) * (BLX.Y0 - BLX.Y1);
}

export function blBX(b: number): number {
  return BLX.LX0 + ((b - BL_B.MIN) / (BL_B.MAX - BL_B.MIN)) * (BLX.LX1 - BLX.LX0);
}

export function blGX(G: number): number {
  return BLX.RX0 + ((G - BL_G.MIN) / (BL_G.MAX - BL_G.MIN)) * (BLX.RX1 - BLX.RX0);
}

/** 单条回答的方差随 b 的曲线，b 每 0.02 取一个点，超出纵轴的部分压在顶上 */
export function blVarPath(): string {
  const n = Math.round((BL_B.MAX - BL_B.MIN) / BL_B.STEP);
  return Array.from({ length: n + 1 }, (_, i) => {
    const b = BL_B.MIN + i * BL_B.STEP;
    return `${i === 0 ? 'M' : 'L'}${blBX(b).toFixed(1)} ${blY(blMoments(b).variance).toFixed(1)}`;
  }).join(' ');
}

/** 右边一条折线：G 从 2 到 8，每个 G 一个点 */
export function blGroupPath(values: number[]): string {
  return values.map((v, i) => `${i === 0 ? 'M' : 'L'}${blGX(BL_G.MIN + i).toFixed(1)} ${blY(v).toFixed(1)}`).join(' ');
}

/** 每个 G 上留一和组均值的「方差乘上 G」 */
export function blGroupCurves(): { loo: number[]; mean: number[] } {
  const Gs = Array.from({ length: BL_G.MAX - BL_G.MIN + 1 }, (_, i) => BL_G.MIN + i);
  return {
    loo: Gs.map((G) => G * blGroup(G, blLoo).variance),
    mean: Gs.map((G) => G * blGroup(G, blMean).variance),
  };
}

/** 数字的写法：真正的负号；绝对值不到末位的一半时写 0 */
export function blFmt(v: number, digits = 3): string {
  if (Math.abs(v) < 0.5 * 10 ** -digits) return (0).toFixed(digits);
  return v.toFixed(digits).replace('-', '−');
}

export function blVec(v: number[], digits = 2): string {
  return `(${v.map((x) => blFmt(x, digits)).join(', ')})`;
}
```

- [ ] **Step 4: 组件**

新建 `src/components/viz/BaselineExplorer.tsx`：

```tsx
import {
  BL_B,
  BL_G,
  BL_NAMES,
  BL_PI,
  BL_R,
  BLX,
  blBX,
  blFmt,
  blGradient,
  blGroup,
  blGroupCurves,
  blGroupPath,
  blGX,
  blLoo,
  blMean,
  blMoments,
  blOptimal,
  blVarPath,
  blVec,
  blY,
} from '../../lib/baseline-advantage';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  b: number;
  G: number;
}

const ER = BL_PI.reduce((s, p, a) => s + p * BL_R[a], 0);
const B_STAR = blOptimal();
const V_NONE = blMoments(0).variance;
const V_ER = blMoments(ER).variance;
const V_STAR = blMoments(B_STAR).variance;

/**
 * 左边是只采一条回答、减去常数 b 时估计的方差（协方差矩阵的迹）随 b 的曲线：灰点是 b = E[R]，主色的点是方差最小的 b*，实心的大点是当前的 b。
 * 右边是采 G 条回答时的方差乘上 G：灰色的虚线是不减 baseline，灰色的实线是减去 E[R]（假设知道），主色的实线是留一，主色的虚线是减组均值；竖线是当前的 G。
 * 联动 key：var（曲线和当前 b 那一行读数 ↔ baseline_advantage.py 里算方差的一行）、bstar（b* 的点和读数 ↔ optimal_baseline 的 return）、
 * loo（留一的折线和读数 ↔ loo_advantages 的 return）、mean（组均值的折线和读数 ↔ mean_advantages 的 return）。
 */
export function BaselinePlot({ b, G }: Props) {
  const cur = blMoments(b);
  const curves = blGroupCurves();
  const loo = blGroup(G, blLoo);
  const mean = blGroup(G, blMean);
  const i = G - BL_G.MIN;
  return (
    <div className="blx" data-b={blFmt(b, 2)} data-g={G}>
      <Board width={BLX.W} height={BLX.H} label={`4 个候选回答、两个对：b = ${blFmt(b, 2)} 时单条回答的方差 ${blFmt(cur.variance, 4)}；G = ${G} 时留一的方差乘上 G 是 ${blFmt(G * loo.variance, 4)}`}>
        <text className="blx__title" x={BLX.LX0 - 26} y={12}>
          单条回答，减去常数 b
        </text>
        <text className="blx__title" x={BLX.RX0 - 26} y={12}>
          G 条回答（方差乘上 G）
        </text>
        {[BLX.LX0, BLX.RX0].map((x0) =>
          [0, 0.2, 0.4].map((t) => (
            <g key={`${x0}-${t}`}>
              <line className="blx__grid" x1={x0} y1={blY(t)} x2={x0 === BLX.LX0 ? BLX.LX1 : BLX.RX1} y2={blY(t)} />
              <text className="blx__tick" x={x0 - 4} y={blY(t) + 3} textAnchor="end">
                {String(t)}
              </text>
            </g>
          )),
        )}
        <line className="blx__axis" x1={BLX.LX0} y1={BLX.Y0} x2={BLX.LX1} y2={BLX.Y0} />
        <line className="blx__axis" x1={BLX.RX0} y1={BLX.Y0} x2={BLX.RX1} y2={BLX.Y0} />
        {[0, 0.5, 1].map((t) => (
          <text key={`b${t}`} className="blx__tick" x={blBX(t)} y={BLX.Y0 + 11} textAnchor="middle">
            {String(t)}
          </text>
        ))}
        <text className="blx__tick" x={BLX.LX1} y={BLX.Y0 + 21} textAnchor="end">
          b
        </text>
        {[2, 4, 6, 8].map((t) => (
          <text key={`g${t}`} className="blx__tick" x={blGX(t)} y={BLX.Y0 + 11} textAnchor="middle">
            {String(t)}
          </text>
        ))}
        <text className="blx__tick" x={BLX.RX1} y={BLX.Y0 + 21} textAnchor="end">
          G
        </text>
        <g className="blx__var" data-hl="var">
          <path className="blx__hit" d={blVarPath()} />
          <path className="blx__curve" d={blVarPath()} />
        </g>
        <circle className="blx__pt blx__pt--er" cx={blBX(ER)} cy={blY(V_ER)} r={2.5} />
        <text className="blx__tick" x={blBX(ER)} y={blY(V_ER) + 12} textAnchor="middle">
          E[R]
        </text>
        <g className="blx__star" data-hl="bstar">
          <circle className="blx__pt blx__pt--star" cx={blBX(B_STAR)} cy={blY(V_STAR)} r={3.5} />
          <text className="blx__lab" x={blBX(B_STAR) + 5} y={blY(V_STAR) - 6}>
            b*
          </text>
        </g>
        <circle className="blx__dot" cx={blBX(b)} cy={blY(cur.variance)} r={3.5} />
        <line className="blx__ref blx__ref--none" x1={BLX.RX0} y1={blY(V_NONE)} x2={BLX.RX1} y2={blY(V_NONE)} />
        <line className="blx__ref blx__ref--er" x1={BLX.RX0} y1={blY(V_ER)} x2={BLX.RX1} y2={blY(V_ER)} />
        <line className="blx__now" x1={blGX(G)} y1={BLX.Y1} x2={blGX(G)} y2={BLX.Y0} />
        <g className="blx__grp blx__grp--loo" data-hl="loo">
          <path className="blx__hit" d={blGroupPath(curves.loo)} />
          <path className="blx__curve" d={blGroupPath(curves.loo)} />
          <circle className="blx__gdot" cx={blGX(G)} cy={blY(curves.loo[i])} r={3} />
        </g>
        <g className="blx__grp blx__grp--mean" data-hl="mean">
          <path className="blx__hit" d={blGroupPath(curves.mean)} />
          <path className="blx__curve" d={blGroupPath(curves.mean)} />
          <circle className="blx__gdot" cx={blGX(G)} cy={blY(curves.mean[i])} r={3} />
        </g>
        <g className="blx__legend">
          <line className="blx__key blx__key--none" x1={BLX.LEGEND_X1} y1={BLX.LEGEND_Y1} x2={BLX.LEGEND_X1 + 14} y2={BLX.LEGEND_Y1} />
          <text x={BLX.LEGEND_X1 + 18} y={BLX.LEGEND_Y1 + 3}>
            不减 baseline
          </text>
          <line className="blx__key blx__key--er" x1={BLX.LEGEND_X1} y1={BLX.LEGEND_Y2} x2={BLX.LEGEND_X1 + 14} y2={BLX.LEGEND_Y2} />
          <text x={BLX.LEGEND_X1 + 18} y={BLX.LEGEND_Y2 + 3}>
            减去 E[R]（假设知道）
          </text>
          <line className="blx__key blx__key--loo" x1={BLX.LEGEND_X2} y1={BLX.LEGEND_Y1} x2={BLX.LEGEND_X2 + 14} y2={BLX.LEGEND_Y1} />
          <text x={BLX.LEGEND_X2 + 18} y={BLX.LEGEND_Y1 + 3}>
            留一（RLOO）
          </text>
          <line className="blx__key blx__key--mean" x1={BLX.LEGEND_X2} y1={BLX.LEGEND_Y2} x2={BLX.LEGEND_X2 + 14} y2={BLX.LEGEND_Y2} />
          <text x={BLX.LEGEND_X2 + 18} y={BLX.LEGEND_Y2 + 3}>
            减组均值
          </text>
        </g>
      </Board>
      <div className="blx__read mono">
        <p className="blx__row" data-hl="var">
          {`b = ${blFmt(b, 2)} 时单条回答的方差：`}
          <b data-v="var">{blFmt(cur.variance, 4)}</b>
          {'，期望 '}
          <b data-v="mean">{blVec(cur.mean)}</b>
          {'，和 b 无关'}
        </p>
        <p className="blx__row" data-hl="bstar">
          {`方差最小的 b* = `}
          <b data-v="bstar">{blFmt(B_STAR, 4)}</b>
          {`（E[R] = ${blFmt(ER, 1)}）：方差 `}
          <b data-v="vstar">{blFmt(V_STAR, 4)}</b>
          {`；b = E[R] 时 `}
          <b data-v="ver">{blFmt(V_ER, 4)}</b>
          {`，不减时 `}
          <b data-v="vnone">{blFmt(V_NONE, 4)}</b>
        </p>
        <p className="blx__row" data-hl="loo">
          {`G = ${G}，留一：期望 `}
          <b data-v="loomean">{blVec(loo.mean)}</b>
          {'，方差乘上 G 是 '}
          <b data-v="loo">{blFmt(G * loo.variance, 4)}</b>
        </p>
        <p className="blx__row" data-hl="mean">
          {`减组均值：期望是 ∇J 的 `}
          <b data-v="f">{`${G - 1}/${G}`}</b>
          {' 倍，方差乘上 G 是 '}
          <b data-v="meanv">{blFmt(G * mean.variance, 4)}</b>
          {`（留一的 (${G - 1}/${G})² 倍）`}
        </p>
      </div>
    </div>
  );
}

/** 拖动常数 baseline b 和组的大小 G，看单条回答的方差、方差最小的 b*、留一和减组均值（baseline-advantage 页「图示」） */
export default function BaselineExplorer() {
  const n = Math.round((BL_B.MAX - BL_B.MIN) / BL_B.STEP);
  return (
    <Explorable
      label="baseline 和方差：拖动常数 baseline b，看单条回答的估计的方差；拖动组的大小 G，看留一和减组均值的方差"
      params={[
        { key: 'b', label: '常数 baseline b', min: 0, max: n, initial: Math.round((BL_B.INIT - BL_B.MIN) / BL_B.STEP), format: (v) => blFmt(BL_B.MIN + v * BL_B.STEP, 2) },
        { key: 'G', label: '组的大小 G', min: BL_G.MIN, max: BL_G.MAX, initial: BL_G.INIT },
      ]}
    >
      {({ b, G }) => (
        <>
          <BaselinePlot b={+(BL_B.MIN + b * BL_B.STEP).toFixed(2)} G={G} />
          <p className="blx__note">
            {`一道题、4 个候选回答 ${BL_NAMES.join('、')}（一步生成完），softmax 策略的概率是 ${BL_PI.join('、')}，后两个回答对（reward 1）、前两个错（reward 0），E[R] = ${blFmt(ER, 1)}。估计是 (R(y) − b)∇log π(y)，梯度对 4 个 logit 求，∇J = ${blVec(blGradient())}；方差指协方差矩阵的迹（4 个分量的方差之和）。G 条回答独立同分布地采，估计是 (1/G) Σ Aᵢ∇log π(yᵢ)；G 条平均以后方差大约是单条的 1/G，乘上 G 才能和左边放在一起比。读数按每个回答被采到的次数枚举，精确算出。示意。`}
          </p>
        </>
      )}
    </Explorable>
  );
}
```

b 的滑块取 0 到 60 的整数，显示 $-0.2 + 0.02v$（`format`），传给 `BaselinePlot` 前用 `toFixed(2)` 去掉浮点的尾巴；G 的滑块就是 G。

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/baseline-advantage.test.tsx`
Expected：`Tests  14 passed (14)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- BaselineExplorer（baseline-advantage 的「图示」：单条回答减去常数 b 时的方差、方差最小的 b*，G 条回答时的留一和减组均值） ---------- */
.blx .viz-svg { max-width: 560px; margin-inline: auto; }
.blx__grid { stroke: var(--border); stroke-width: 1; }
.blx__axis { stroke: var(--viz-muted); stroke-width: 1; }
.viz-svg .blx__tick { font-size: 8px; fill: var(--text-2); }
.viz-svg .blx__title { font-size: 8.5px; fill: var(--text); }
.viz-svg .blx__lab { font-size: 8.5px; fill: var(--accent); font-weight: 700; }
.blx__curve { fill: none; stroke-width: 2; }
.blx__var .blx__curve, .blx__grp--loo .blx__curve { stroke: var(--accent); }
.blx__grp--mean .blx__curve { stroke: var(--accent); stroke-dasharray: 5 3; }
/* 细线外面套一条透明的粗线，接得到指针 */
.viz-svg .blx__hit, .viz-svg [data-hl-on] .blx__hit { fill: none; stroke: transparent; stroke-width: 10px; }
.blx__pt--er { fill: var(--text-2); }
.blx__pt--star { fill: var(--surface); stroke: var(--accent); stroke-width: 1.5; }
.blx__dot { fill: var(--accent); stroke: var(--surface); stroke-width: 1.2; }
.blx__gdot { fill: var(--accent); stroke: var(--surface); stroke-width: 1.2; }
.blx__grp--mean .blx__gdot { fill: var(--surface); stroke: var(--accent); stroke-width: 1.5; }
.blx__ref { stroke: var(--text-2); stroke-width: 1.2; }
.blx__ref--none { stroke-dasharray: 4 3; }
.blx__now { stroke: var(--viz-muted); stroke-width: 1; stroke-dasharray: 2 2; }
.viz-svg .blx__legend text { font-size: 8.5px; fill: var(--text-2); }
.blx__key { stroke-width: 2; }
.blx__key--loo, .blx__key--mean { stroke: var(--accent); }
.blx__key--mean { stroke-dasharray: 5 3; }
.blx__key--none, .blx__key--er { stroke: var(--text-2); stroke-width: 1.2; }
.blx__key--none { stroke-dasharray: 4 3; }
.blx__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.blx__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.blx__read b { color: var(--accent); }
.blx__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
.blx__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

留一和减组均值都用主色，减组均值是虚线、空心的点；两条参照线是 `--text-2` 的灰色，不减 baseline 是虚线。细线外面套一条透明的粗线接指针（和 `bdx__hit` 一样）。没有新的文字和背景组合，`contrast.test.ts` 不用改；滑块右边的数字（最长 `−0.20`）放得进默认的宽度。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/baseline-advantage.test.tsx`，看到失败后恢复（先 `cp src/lib/baseline-advantage.ts .superpowers/sdd/9b-logs/baseline-advantage.ts.bak`，看完 `cp` 回来，再 `cmp` 确认一样；第 10、11 条改的是 `BaselineExplorer.tsx`，同样备份）：
1. baseline 依赖这条回答（留一时把自己也算进去）：`return r.map((x) => x - (S - x) / (G - 1));` 改成 `return r.map((x) => x - S / (G - 1));`：`6 failed`。
2. 留一和减组均值对调（图里留一的折线用了组均值）：`loo: Gs.map((G) => G * blGroup(G, blLoo).variance),` 改成 `loo: Gs.map((G) => G * blGroup(G, blMean).variance),`：`1 failed`。
3. 组均值除以 G − 1：`return r.map((x) => x - S / r.length);` 改成 `return r.map((x) => x - S / (r.length - 1));`：`5 failed`。
4. b* 不按 ‖∇log π‖² 加权（就成了 E[R]）：`return pi.reduce((s, p, a) => s + p * n2[a] * R[a], 0) / pi.reduce((s, p, a) => s + p * n2[a], 0);` 改成 `return pi.reduce((s, p, a) => s + p * R[a], 0);`：`3 failed`。
5. score 不减概率：`return pi.map((p, k) => (k === a ? 1 : 0) - p);` 改成 `return pi.map((_, k) => (k === a ? 1 : 0));`：`9 failed`。
6. 方差不减期望（算成了二阶矩）：`const d = it.est.map((x, k) => x - mean[k]);` 改成 `const d = it.est;`：`8 failed`。
7. 多项分布少了系数：`const w = c.reduce((s, n, a) => s * pi[a] ** n / fact(n), fact(G));` 改成 `const w = c.reduce((s, n, a) => s * pi[a] ** n, 1);`：`6 failed`。
8. G 条的估计忘了除以 G：`ys.reduce((s, a, i) => s + A[i] * blScore(a, pi)[k], 0) / G);` 改成 `ys.reduce((s, a, i) => s + A[i] * blScore(a, pi)[k], 0));`：`7 failed`。
9. baseline 加上去而不是减掉：`est: blScore(a, pi).map((s) => (R[a] - b) * s)` 改成 `est: blScore(a, pi).map((s) => (R[a] + b) * s)`：`5 failed`。
10. 右边的点画在错的 G 上：`const i = G - BL_G.MIN;` 改成 `const i = G - 1;`：`1 failed`。
11. 左边的点不跟着 b：`<circle className="blx__dot" cx={blBX(b)} cy={blY(cur.variance)} r={3.5} />` 改成 `<circle className="blx__dot" cx={blBX(b)} cy={blY(V_NONE)} r={3.5} />`：`1 failed`。

第 1 到 6 条在 Task 4 的 Python 一侧有对应的错误，那边的测试也抓得住。

- [ ] **Step 8: README**

`README.md`，图组件清单，在 `MlpBackpropStepper` 那一条前面（Task 1 加的 `PolicyGradientStepper` 后面）：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `BaselineExplorer`（baseline-advantage，`client:visible`）：Explorable，两个滑块：常数 baseline b（−0.2 到 1，每档 0.02）、组的大小 G（2 到 8）。一道题、4 个候选回答 y₁ 到 y₄（一步生成完），softmax 策略的概率 0.4、0.3、0.2、0.1，后两个对（R = 1）、前两个错（R = 0），E[R] = 0.3，梯度对 4 个 logit 求，∇J = (−0.12, −0.09, 0.14, 0.07)；方差指协方差矩阵的迹。左边是只采一条回答、减去常数 b 时的方差随 b 的曲线（不减 0.2430，b = E[R] 时 0.1320，方差最小的 b* = 0.4143 时 0.1229），期望和 b 无关；右边是采 G 条回答时的方差乘上 G：不减 baseline 和减去 E[R]（假设知道）是两条平的灰线，留一从上面往 0.1320 走（G = 2 时 0.3260，比不减还大），减组均值从下面往 0.1320 走，它的期望是 ∇J 的 (G − 1)/G 倍、方差正好是留一的 ((G − 1)/G)² 倍。联动 key：`var`、`bstar`、`loo`、`mean`。读数按每个回答被采到的次数枚举，精确算出；数据和几何在 `src/lib/baseline-advantage.ts`，和 `solutions/rl-basics/baseline_advantage.py` 是同一套算法；`[data-hl-on]` 的样式在 `viz.css` 的 `blx__` 一节。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  104 passed (104)`、`Tests  853 passed (853)`；pytest `605 passed`；`81 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1109 passed`、`11 skipped`（这个任务只加单元测试，图还没有页面用）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -nE '^\s*(//|/\*|\*)' src/lib/baseline-advantage.ts src/components/viz/BaselineExplorer.tsx | command grep -wE "PG|VPG|IS|MC|ESS|NPG|TRPO|LOO|SC|CV|SNR|PI|VI|A2C|A3C|AC|BC"`
Expected：没有输出（注释里的 `RLOO`、`GRPO` 是登记过的词）。

- [ ] **Step 10: 提交**

```bash
git add src/lib/baseline-advantage.ts src/components/viz/BaselineExplorer.tsx tests/unit/baseline-advantage.test.tsx src/styles/viz.css README.md
git commit -m "feat: BaselineExplorer for baseline-advantage (one prompt with four one-step answers at probabilities 0.4, 0.3, 0.2 and 0.1 and the last two correct, the variance of one sample as a parabola in a constant baseline b with the expectation fixed at ∇J, the optimal constant baseline b* = 0.4143 against E[R] = 0.3 (0.1229 against 0.1320, and 0.2430 with no baseline), and G times the variance for G answers with the leave-one-out baseline (0.3260 at G = 2, above no baseline) and the group mean, whose expectation is (G − 1)/G of ∇J and whose variance is exactly ((G − 1)/G)² of leave-one-out's, all computed exactly by enumerating the counts)"
```

---

### Task 4: baseline-advantage 知识点（NumPy 解法 + 页面 + E2E）；grpo-variants、rlhf-rlaif 指过来

**推荐模型：** standard（内容照抄；两处已有页面的指向、两处 `related` 和 policy-gradient 的 spec 按原文替换）

**Files:**
- Create: `solutions/rl-basics/baseline_advantage.py`、`solutions/rl-basics/test_baseline_advantage.py`、`src/content/topics/rl-basics/baseline-advantage.mdx`、`tests/e2e/baseline-advantage.spec.ts`
- Modify: `src/content/topics/alignment-rl/grpo-variants.mdx`（一句）、`src/content/topics/alignment-rl/rlhf-rlaif.mdx`（一句、`related`）、`src/content/topics/rl-basics/policy-gradient.mdx`（`related`）、`tests/e2e/policy-gradient.spec.ts`（`related` 的清单）、`README.md`（联动 key、现有的解法）

**Interfaces:**
- Consumes：Task 3 的 `BaselineExplorer`（默认导出）、四个联动 key 和 Task 3 Interfaces 里列的类名、`data-v`、滑块的名字（`常数 baseline b`、`组的大小 G`）；`solutions/rl-basics/mulberry32.py`（9a）。
- Produces：
  - 页面 `rl-basics/baseline-advantage`：标题「baseline、优势与方差缩减」，`order: 5`，5 道题 `baseline-unbiased`（概念）、`baseline-optimal`（计算）、`baseline-compare`（对比）、`baseline-std`（开放）、`baseline-code`（手撕）；`related: [policy-gradient, rlhf-rlaif]`（Task 6 加 actor-critic）。
  - `baseline_advantage.py`：常量 `PI`、`R`；`counts(G, K)`；`score(pi, a)`；`moments(pi, R, b)` 和 `group_moments(pi, R, G, advantages)` 都返回 `(期望, 方差)`；`optimal_baseline(pi, R)`；`loo_advantages(r)`、`mean_advantages(r)`、`std_advantages(r)`（`r` 是 NumPy 数组）；`gradient(pi=PI, R=R)`。
  - policy-gradient 的 `related` 变成 `[mdp-bellman, baseline-advantage, loss-aggregation]`。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/rl-basics/test_baseline_advantage.py`：

```python
import numpy as np
import pytest

from baseline_advantage import (
    PI,
    R,
    counts,
    gradient,
    group_moments,
    loo_advantages,
    mean_advantages,
    moments,
    optimal_baseline,
    score,
    std_advantages,
)
from mulberry32 import mulberry32

GRAD = np.array([-0.12, -0.09, 0.14, 0.07])


def test_the_figure_policy_its_score_and_the_exact_gradient():
    np.testing.assert_allclose(score(PI, 2), [-0.4, -0.3, 0.8, -0.1])
    n2 = [score(PI, a) @ score(PI, a) for a in range(4)]
    np.testing.assert_allclose(n2, [0.5, 0.7, 0.9, 1.1])  # 1 − 2π_a + Σπ²
    np.testing.assert_allclose(gradient(), GRAD, atol=1e-15)
    np.testing.assert_allclose(gradient(), PI * (R - PI @ R), atol=1e-15)


@pytest.mark.parametrize("b", [-0.2, 0.0, 0.3, 0.5, 1.0])
def test_a_constant_baseline_keeps_the_expectation(b):
    mean, _ = moments(PI, R, b)
    np.testing.assert_allclose(mean, GRAD, atol=1e-12)


def test_the_variance_is_a_parabola_with_its_minimum_at_b_star_not_at_the_mean_reward():
    bs = optimal_baseline(PI, R)
    assert bs == pytest.approx(0.29 / 0.7, abs=1e-12)
    assert moments(PI, R, 0.0)[1] == pytest.approx(0.243, abs=1e-12)
    assert moments(PI, R, 0.3)[1] == pytest.approx(0.132, abs=1e-12)
    assert round(moments(PI, R, bs)[1], 4) == 0.1229
    for b in (-0.2, 0.0, 0.3, 0.7, 1.0):
        # 多出来的方差是 E‖∇log π‖² (b − b*)²，E‖∇log π‖² = 0.7
        assert moments(PI, R, b)[1] - moments(PI, R, bs)[1] == pytest.approx(0.7 * (b - bs) ** 2, abs=1e-12)
    grid = np.linspace(-0.2, 1.0, 601)
    assert min(moments(PI, R, b)[1] for b in grid) >= moments(PI, R, bs)[1] - 1e-12


def test_with_two_actions_b_star_swaps_the_probabilities_and_the_mean_reward_can_be_worse_than_nothing():
    pi, r = np.array([0.8, 0.2]), np.array([1.0, 0.0])
    assert optimal_baseline(pi, r) == pytest.approx(0.2, abs=1e-12)
    assert moments(pi, r, 0.2)[1] == pytest.approx(0.0, abs=1e-12)
    assert moments(pi, r, 0.0)[1] == pytest.approx(0.0128, abs=1e-12)
    assert moments(pi, r, 0.8)[1] == pytest.approx(0.1152, abs=1e-12)
    for p1, r1, r2 in [(0.3, 0.5, 2.0), (0.6, -1.0, 1.0), (0.9, 0.2, 0.7)]:
        pi, r = np.array([p1, 1 - p1]), np.array([r1, r2])
        assert optimal_baseline(pi, r) == pytest.approx((1 - p1) * r1 + p1 * r2, abs=1e-12)


def test_a_baseline_that_depends_on_the_answer_changes_the_expectation():
    # b(y₃) = 0.5，其余 0：期望少了 0.5 × π(y₃) × ∇log π(y₃)
    mean = sum(p * (R[a] - (0.5 if a == 2 else 0.0)) * score(PI, a) for a, p in enumerate(PI))
    np.testing.assert_allclose(mean, GRAD - 0.5 * 0.2 * score(PI, 2), atol=1e-12)
    assert not np.allclose(mean, GRAD)


def test_leave_one_out_and_the_group_mean_differ_by_exactly_g_minus_1_over_g():
    np.testing.assert_allclose(loo_advantages(np.array([1.0, 0, 0, 0])), [1, -1 / 3, -1 / 3, -1 / 3])
    np.testing.assert_allclose(mean_advantages(np.array([1.0, 0, 0, 0])), [0.75, -0.25, -0.25, -0.25])
    for r in ([1.0, 0.0], [1.0, 1.0, 0.0], [0.2, 0.5, 0.8, 1.5, 0.0]):
        r = np.array(r)
        G = len(r)
        np.testing.assert_allclose(mean_advantages(r), (G - 1) / G * loo_advantages(r), atol=1e-15)


def test_the_counts_and_their_multinomial_weights():
    assert len(counts(8, 4)) == 165
    assert counts(2, 4)[0] == (2, 0, 0, 0)
    assert all(sum(c) == 5 for c in counts(5, 4))
    for G in (2, 3, 8):
        # 不减 baseline：期望是 ∇J，方差是单条的 1/G
        mean, var = group_moments(PI, R, G, lambda r: r)
        np.testing.assert_allclose(mean, GRAD, atol=1e-12)
        assert var == pytest.approx(0.243 / G, abs=1e-12)


@pytest.mark.parametrize("G", range(2, 9))
def test_leave_one_out_is_unbiased_and_the_group_mean_is_a_rescaled_copy(G):
    loo_mean, loo_var = group_moments(PI, R, G, loo_advantages)
    mean_mean, mean_var = group_moments(PI, R, G, mean_advantages)
    f = (G - 1) / G
    np.testing.assert_allclose(loo_mean, GRAD, atol=1e-12)
    np.testing.assert_allclose(mean_mean, f * GRAD, atol=1e-12)
    assert mean_var == pytest.approx(f * f * loo_var, abs=1e-12)
    # 留一的 baseline 本身有噪声：G × 方差 = b = E[R] 时的方差 + (Var(R)·E‖∇log π‖² + ‖∇J‖²)/(G − 1)
    assert G * loo_var == pytest.approx(0.132 + (0.21 * 0.7 + GRAD @ GRAD) / (G - 1), abs=1e-12)


def test_the_curves_of_the_figure():
    loo = [round(G * group_moments(PI, R, G, loo_advantages)[1], 4) for G in range(2, 9)]
    mean = [round(G * group_moments(PI, R, G, mean_advantages)[1], 4) for G in range(2, 9)]
    assert loo == [0.326, 0.229, 0.1967, 0.1805, 0.1708, 0.1643, 0.1597]
    assert mean == [0.0815, 0.1018, 0.1106, 0.1155, 0.1186, 0.1207, 0.1223]
    assert loo[0] > 0.243 > loo[1]  # G = 2 时留一比不减 baseline 还差，G = 3 起更好


def test_dividing_by_the_std_rescales_with_binary_rewards_and_turns_the_direction_otherwise():
    for G, c in ((2, 0.7071), (4, 1.4156), (8, 1.836)):
        mean, _ = group_moments(PI, R, G, std_advantages)
        k = mean @ GRAD / (GRAD @ GRAD)
        assert round(k, 4) == c
        np.testing.assert_allclose(mean, k * GRAD, atol=1e-12)  # reward 只有 0 和 1：方向不变，只改长短
    R2 = np.array([0.2, 0.5, 0.8, 1.5])
    g2 = gradient(PI, R2)
    mean, _ = group_moments(PI, R2, 2, std_advantages)
    assert round(mean @ g2 / np.linalg.norm(mean) / np.linalg.norm(g2), 3) == 0.948
    np.testing.assert_allclose(std_advantages(np.array([0.2, 0.2, 0.2])), 0.0)


def test_sampled_groups_agree_with_the_enumeration():
    # 用 mulberry32 固定种子 2026 采 20000 组、每组 4 条，样本平均离精确的期望不到 0.01
    rng = mulberry32(2026)
    cdf = np.cumsum(PI)
    loo, mean = np.zeros(4), np.zeros(4)
    n = 20000
    for _ in range(n):
        ys = [int(min(np.searchsorted(cdf, rng(), side="right"), 3)) for _ in range(4)]
        for adv, acc in ((loo_advantages, loo), (mean_advantages, mean)):
            A = adv(R[ys])
            acc += sum(A[i] * score(PI, a) for i, a in enumerate(ys)) / 4
    assert np.abs(loo / n - GRAD).max() < 0.01
    assert np.abs(mean / n - 0.75 * GRAD).max() < 0.01
```

读数和 Task 3 的单元测试是同一组数。留一的闭式 $G \cdot \mathrm{Var} = 0.132 + (0.21 \times 0.7 + 0.047)/(G - 1)$ 是计划作者推的（Design decision 4）：把留一的估计拆成「减去真的 $\mathbb E[R]$」和「其余 $G - 1$ 条的平均离 $\mathbb E[R]$ 的偏差」两部分，两部分不相关，后一部分按独立性逐项求期望，只有 $(i, j) = (k, l)$ 和 $(i, j) = (l, k)$ 两种配对留下。除以 std 的两个例子（0.7071、1.4156、1.836 倍，余弦 0.948）也是按枚举精确算的。`test_sampled_groups_agree_with_the_enumeration` 用 9a 的 `mulberry32` 固定种子 2026 采 20000 组、每组 4 条，只做区间断言（误差小于 0.01，实际约 0.0015）。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/rl-basics/test_baseline_advantage.py -q`
Expected：`ModuleNotFoundError: No module named 'baseline_advantage'`，`1 error during collection`。

- [ ] **Step 3: 解法**

新建 `solutions/rl-basics/baseline_advantage.py`：

```python
"""baseline 和方差缩减（NumPy）：一道题、4 个一步生成完的候选回答，softmax 策略。只采一条回答、减去常数 baseline 时估计的期望和方差，方差最小的常数 baseline，留一和减组均值的优势，以及 G 条回答时按每个回答被采到的次数枚举的精确期望和方差。策略和 reward 都和 baseline-advantage 页的图一样；方差都指协方差矩阵的迹（各分量的方差之和）。"""

from math import factorial

import numpy as np

PI = np.array([0.4, 0.3, 0.2, 0.1])  # 4 个回答的概率
R = np.array([0.0, 0.0, 1.0, 1.0])  # 后两个回答对（reward 1），前两个错（reward 0）


def counts(G, K):
    """把 G 分给 K 个回答的所有次数组合，按字典序（第一个回答的次数从大到小）。"""
    if K == 1:
        return [(G,)]
    return [(c,) + rest for c in range(G, -1, -1) for rest in counts(G - c, K - 1)]


# @region:main
def score(pi, a):
    # @step:1 softmax 策略的 score：log π(a) 对 logits 的梯度是 one-hot 减概率
    return np.eye(len(pi))[a] - pi


def moments(pi, R, b):
    # @step:2 只采一条回答、减去常数 b：估计是 (R(a) − b)∇log π(a)，按 π 精确地求期望和方差
    est = [(R[a] - b) * score(pi, a) for a in range(len(pi))]
    mean = sum(p * e for p, e in zip(pi, est))
    var = sum(p * (e - mean) @ (e - mean) for p, e in zip(pi, est))  # @hl:var
    # 💡 期望和 b 无关：Σ π(a)∇log π(a) = ∇Σ π(a) = 0，b 只改变方差
    return mean, var


def optimal_baseline(pi, R):
    # @step:3 方差最小的常数 baseline：按 ‖∇log π‖² 加权的平均 reward，一般不等于 E[R]
    n2 = np.array([score(pi, a) @ score(pi, a) for a in range(len(pi))])
    return (pi * n2) @ R / (pi @ n2)  # @hl:bstar


def loo_advantages(r):
    # @step:4 留一：减去其余 G − 1 条的平均，baseline 和这条回答无关，估计无偏
    G = len(r)
    return r - (r.sum() - r) / (G - 1)  # @hl:loo


def mean_advantages(r):
    # @step:5 减组均值：均值里有这条回答自己，baseline 依赖这条回答
    # ⚠️ 每条的优势正好是留一的 (G − 1)/G 倍，所以期望是 ∇J 的 (G − 1)/G 倍
    return r - r.mean()  # @hl:mean


def group_moments(pi, R, G, advantages):
    # @step:6 G 条回答独立同分布：按每个回答被采到的次数枚举，概率是多项分布，优势由 advantages 从 G 个 reward 算出
    items = []
    for c in counts(G, len(pi)):
        ys = [a for a, n in enumerate(c) for _ in range(n)]
        A = advantages(R[ys])
        est = sum(A[i] * score(pi, a) for i, a in enumerate(ys)) / G
        w = factorial(G) * np.prod([p**n / factorial(n) for p, n in zip(pi, c)])
        items.append((w, est))
    mean = sum(w * e for w, e in items)
    return mean, sum(w * (e - mean) @ (e - mean) for w, e in items)
# @endregion


def gradient(pi=PI, R=R):
    """精确的梯度 ∇J = Σ π(a) R(a) ∇log π(a)，对 softmax 就是 π ⊙ (R − E[R])。"""
    return sum(p * r * score(pi, a) for a, (p, r) in enumerate(zip(pi, R)))


def std_advantages(r):
    """GRPO 的优势：减组均值，再除以组内 reward 的无偏 std；std 几乎是 0（不到 1e−12）时整组的优势都是 0。"""
    s = r.std(ddof=1)
    return (r - r.mean()) / s if s > 1e-12 else np.zeros_like(r)
```

`# @region:main` 里是页面上展示的六个函数；次数组合、精确梯度和除以 std 的优势在区域外面。`# @hl:` 的四个 key 和 Task 3 的图一样。

- [ ] **Step 4: 跑测试，确认通过（两种 Python）**

Run: `npm run test:py -- solutions/rl-basics/test_baseline_advantage.py -q`
Expected：`21 passed`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest solutions/rl-basics/test_baseline_advantage.py -q`（在仓库根目录跑；没有这个 venv 就跳过，在报告里说）
Expected：`21 passed`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/rl-basics/test_baseline_advantage.py -q -o addopts=`，看到失败后恢复（先 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`，再 `cp solutions/rl-basics/baseline_advantage.py .superpowers/sdd/9b-logs/baseline_advantage.py.bak`，看完 `cp` 回来，再 `cmp` 确认一样）：
1. baseline 依赖这条回答（留一时把自己也算进去）：`return r - (r.sum() - r) / (G - 1)  # @hl:loo` 改成 `return r - r.sum() / (G - 1)  # @hl:loo`：`10 failed`。
2. 留一写成了减组均值：`return r - (r.sum() - r) / (G - 1)  # @hl:loo` 改成 `return r - r.mean()  # @hl:loo`：`10 failed`。
3. 组均值除以 G − 1：`return r - r.mean()  # @hl:mean` 改成 `return r - r.sum() / (len(r) - 1)  # @hl:mean`：`10 failed`。
4. b* 不按 ‖∇log π‖² 加权（就成了 E[R]）：`return (pi * n2) @ R / (pi @ n2)  # @hl:bstar` 改成 `return pi @ R  # @hl:bstar`：`2 failed`。
5. score 不减概率：`return np.eye(len(pi))[a] - pi` 改成 `return np.eye(len(pi))[a]`：`10 failed`。
6. 方差不减期望（算成了二阶矩）：`var = sum(p * (e - mean) @ (e - mean) for p, e in zip(pi, est))  # @hl:var` 改成 `var = sum(p * e @ e for p, e in zip(pi, est))  # @hl:var`：`2 failed`。
7. 多项分布少了系数：`w = factorial(G) * np.prod([p**n / factorial(n) for p, n in zip(pi, c)])` 改成 `w = np.prod([p**n for p, n in zip(pi, c)])`：`10 failed`。
8. G 条的估计忘了除以 G：`est = sum(A[i] * score(pi, a) for i, a in enumerate(ys)) / G` 改成 `est = sum(A[i] * score(pi, a) for i, a in enumerate(ys))`：`10 failed`。
9. baseline 加上去而不是减掉：`est = [(R[a] - b) * score(pi, a) for a in range(len(pi))]` 改成 `est = [(R[a] + b) * score(pi, a) for a in range(len(pi))]`：`2 failed`。
10. 次数组合漏了 0 次：`return [(c,) + rest for c in range(G, -1, -1) for rest in counts(G - c, K - 1)]` 改成 `return [(c,) + rest for c in range(G, 0, -1) for rest in counts(G - c, K - 1)]`：`10 failed`。
11. 除以 std 时用有偏的 std：`s = r.std(ddof=1)` 改成 `s = r.std()`：`1 failed`。

第 1 到 9 条和 Task 3 的第 1 到 9 条是同一类错误（第 2 条在 Task 3 是图里留一的折线用了组均值），两边的测试都抓得住。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/baseline-advantage.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'rl-basics/baseline-advantage/';
const TITLE = '「baseline、优势与方差缩减」那一页';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const LINES = {
  var: 'var = sum(p * (e - mean) @ (e - mean) for p, e in zip(pi, est))',
  bstar: 'return (pi * n2) @ R / (pi @ n2)',
  loo: 'return r - (r.sum() - r) / (G - 1)',
  mean: 'return r - r.mean()',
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
 * D43：按实际渲染的字宽量（viewBox 宽 320）。标题、刻度、b* 的标签和图例不超出 viewBox；两个标题不相碰；
 * 图例每行第一项的字和第二项的短线之间至少留 4。
 */
async function expectLabelsFit(fig: Locator) {
  const m = await fig.evaluate((root) => {
    const box = (t: Element) => (t as SVGGraphicsElement).getBBox();
    return [...root.querySelectorAll('.blx__legend text, .blx__title, .blx__tick, .blx__lab')].map((t) => ({ label: t.textContent ?? '', x0: box(t).x, x1: box(t).x + box(t).width }));
  });
  expect(m.length).toBeGreaterThan(20);
  for (const x of m) {
    expect(x.x0, `"${x.label}" starts inside`).toBeGreaterThanOrEqual(1);
    expect(x.x1, `"${x.label}" ends inside`).toBeLessThanOrEqual(319);
  }
  const titles = m.filter((x) => x.label.startsWith('单条回答') || x.label.startsWith('G 条回答'));
  expect(titles).toHaveLength(2);
  expect(titles[0].x1, 'the two titles do not touch').toBeLessThan(titles[1].x0 - 4);
  const keys = await fig.locator('.blx__legend line').evaluateAll((ls) => ls.map((l) => Number(l.getAttribute('x1'))));
  expect(keys).toHaveLength(4);
  for (const label of ['不减 baseline', '减去 E[R]（假设知道）']) {
    const x = m.find((t) => t.label === label)!;
    expect(x.x1 + 4, label).toBeLessThanOrEqual(keys[2]);
  }
}

test('the explorer: a constant baseline keeps the expectation, b* is not E[R], and the group mean is (G − 1)/G of leave-one-out', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  // 初始：b = 0、G = 4
  await expect(fig.locator('.blx')).toHaveAttribute('data-b', '0.00');
  await expect(fig.locator('.blx')).toHaveAttribute('data-g', '4');
  await expect(v('var')).toHaveText('0.2430');
  await expect(v('mean')).toHaveText('(−0.12, −0.09, 0.14, 0.07)');
  await expect(v('bstar')).toHaveText('0.4143');
  await expect(v('vstar')).toHaveText('0.1229');
  await expect(v('ver')).toHaveText('0.1320');
  await expect(v('vnone')).toHaveText('0.2430');
  await expect(v('loomean')).toHaveText('(−0.12, −0.09, 0.14, 0.07)');
  await expect(v('loo')).toHaveText('0.1967');
  await expect(v('f')).toHaveText('3/4');
  await expect(v('meanv')).toHaveText('0.1106');

  const b = await setSlider(fig, '常数 baseline b', 0);
  await expect(b).toHaveAttribute('aria-valuetext', '−0.20');
  await expect(fig.locator('.blx')).toHaveAttribute('data-b', '−0.20');
  await expect(v('var')).toHaveText('0.3870');
  await expect(v('mean')).toHaveText('(−0.12, −0.09, 0.14, 0.07)');
  await setSlider(fig, '常数 baseline b', 25);
  await expect(b).toHaveAttribute('aria-valuetext', '0.30');
  await expect(v('var')).toHaveText('0.1320');
  await b.press('End');
  await expect(b).toHaveAttribute('aria-valuetext', '1.00');
  await expect(v('var')).toHaveText('0.3630');

  const G = await setSlider(fig, '组的大小 G', 0);
  await expect(G).toHaveAttribute('aria-valuetext', '2');
  await expect(v('loo')).toHaveText('0.3260');
  await expect(v('f')).toHaveText('1/2');
  await expect(v('meanv')).toHaveText('0.0815');
  await G.press('ArrowRight');
  await expect(v('loo')).toHaveText('0.2290');
  await G.press('End');
  await expect(G).toHaveAttribute('aria-valuetext', '8');
  await expect(v('loo')).toHaveText('0.1597');
  await expect(v('f')).toHaveText('7/8');
  await expect(v('meanv')).toHaveText('0.1223');
  await expect(v('loomean')).toHaveText('(−0.12, −0.09, 0.14, 0.07)');
  expect(errors).toEqual([]);
});

test('each linked line of the code lights its curve or point and its readout', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  const code = page.locator(CODE);
  for (const key of ['var', 'bstar', 'loo', 'mean'] as const) {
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

test('pointing at a point or a readout row lights the same key and its line of code', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  for (const [target, key] of [
    ['.blx__star circle', 'bstar'],
    ['.blx__grp--loo .blx__gdot', 'loo'],
    ['.blx__row[data-hl="mean"]', 'mean'],
    ['.blx__row[data-hl="var"]', 'var'],
  ] as const) {
    const fig = await open(page);
    await point(fig.locator(target).first(), mobile);
    await expect(lit, key).toContainText(LINES[key]);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(3);
  }
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/rl-basics/baseline_advantage.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def score(pi, a):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 6 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(4);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「策略梯度定理与 REINFORCE」那一页');
});

test('leave-one-out and the group mean keep the accent colour and the references stay grey, in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  const fig = await open(page);
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const accent = await tokenColor(page, '--accent');
  expect(await style(fig.locator('.blx__grp--loo .blx__curve'), 'stroke')).toBe(accent);
  expect(await style(fig.locator('.blx__grp--mean .blx__curve'), 'stroke')).toBe(accent);
  expect(await style(fig.locator('.blx__var .blx__curve'), 'stroke')).toBe(accent);
  expect(await style(fig.locator('.blx__ref--er'), 'stroke')).toBe(await tokenColor(page, '--text-2'));
  expect(await style(fig.locator('.blx__ref--none'), 'stroke')).not.toBe(accent);
  expect(await style(fig.locator('[data-v="loo"]'), 'color')).toBe(accent);
});

test('the figure fits, and every label fits the board, at both ends of both sliders', async ({ page }) => {
  const fig = await open(page);
  await expectFiguresFit(page);
  await expectLabelsFit(fig);
  await setSlider(fig, '常数 baseline b', 0);
  await setSlider(fig, '组的大小 G', 0);
  await expectLabelsFit(fig);
  await fig.getByRole('slider', { name: '常数 baseline b', exact: true }).press('End');
  await fig.getByRole('slider', { name: '组的大小 G', exact: true }).press('End');
  await expectLabelsFit(fig);
  await expectFiguresFit(page);
});

test('grpo-variants, rlhf-rlaif and policy-gradient point here, and policy-gradient and rlhf-rlaif are related both ways', async ({ page }) => {
  await page.goto(URL);
  const others = ['rl-basics/policy-gradient', 'alignment-rl/rlhf-rlaif'];
  await expect(page.locator('#related a')).toHaveCount(others.length);
  for (const other of others) await expect(page.locator(`#related a[href$="${other}/"]`), other).toHaveCount(1);
  for (const other of others) {
    await page.goto(`${other}/`);
    await expect(page.locator('#related a[href$="rl-basics/baseline-advantage/"]'), other).toHaveCount(1);
  }
  for (const other of ['alignment-rl/grpo-variants', 'alignment-rl/rlhf-rlaif', 'rl-basics/policy-gradient']) {
    await page.goto(`${other}/`);
    await expect(page.locator('.article'), other).toContainText(TITLE);
  }
});

test('the rl-basics module lists baseline-advantage fifth, with code', async ({ page }) => {
  await page.goto('rl-basics/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 5)).toEqual(['mdp-bellman', 'td-q-learning', 'exploration-bandits', 'policy-gradient', 'baseline-advantage']);
  await expect(page.locator('article[data-topic="baseline-advantage"]')).toContainText('5 道面试题 · 含手撕');
});
```

`[data-hl-on]` 的个数：图里带 key 的一组（曲线、b* 的点或折线）、读数一行、代码一行，每个 key 都是 3。

- [ ] **Step 7: 跑 E2E，确认失败**

这一步在写页面、改别的页面之前跑（`related` 指向还不存在的页面时，构建会失败）。

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/baseline-advantage.spec.ts`
Expected：`81 page(s) built`；`16 failed`（页面还不存在）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/rl-basics/baseline-advantage.mdx`：

```mdx
---
title: baseline、优势与方差缩减
module: rl-basics
order: 5
summary: '策略梯度的估计减去一个 baseline，期望不变，因为 score 按策略的期望是 0；只要 baseline 不随这一步采到的动作变，它可以依赖状态、题目、同组的其余回答，甚至 actor 看不到的信息。方差是 baseline 的二次函数，方差最小的常数 baseline 按 score 的平方范数加权，一般不是平均 reward。用状态价值当 baseline 就得到优势。一道题采一组回答时，留一的 baseline 不改变期望，减组均值的优势正好是它的 (G − 1)/G 倍；再除以组内 std 是缩放，不是 baseline'
keyPoints:
  - 'score 按策略的期望是 0，$\mathbb E_{y \sim \pi}[\nabla \log \pi(y)] = \nabla \sum_y \pi(y) = 0$，所以对任何不随这一步动作变的 $b$，$\mathbb E[(R - b)\nabla \log \pi] = \nabla J$：对当前策略下期望回报的梯度无偏，按每个状态成立'
  - 'baseline 依赖这一步的动作时期望一般会变，对 softmax 多出 $-\pi \odot (b - \mathbb E_\pi b)$。组均值里有这条回答自己的 reward，减组均值的估计的期望是 $\nabla J$ 的 $(G - 1)/G$ 倍；留一（Kool 等 2019）减其余 $G - 1$ 条的平均，不改变期望'
  - '方差（协方差矩阵的迹）是 $b$ 的二次函数，最小在 $b^* = \mathbb E[\|\nabla \log \pi\|^2 R] / \mathbb E[\|\nabla \log \pi\|^2]$（Greensmith 等 2004），只有 $\|\nabla \log \pi\|^2$ 和 $R$ 不相关时才等于 $\mathbb E[R]$。两个动作时 $b^* = \pi_2 R_1 + \pi_1 R_2$，平均 reward 可能比不减还差'
  - '用状态价值 $V^\pi(s)$ 当 baseline，权重就是优势 $A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s)$，按 $\pi$ 的期望是 0；它不是方差最小的那个，但不用算 score 的范数。Mei 等（2301.06276）对随机的自然策略梯度证明，baseline 主要的作用是让更新没那么激进，不是降方差'
  - '留一的 baseline 自己有噪声：$G$ 条回答的方差乘上 $G$，比减去真的 $\mathbb E[R]$ 多 $(\mathrm{Var}(R)\, \mathbb E\|\nabla \log \pi\|^2 + \|\nabla J\|^2)/(G - 1)$，本页的例子里 $G = 2$ 时比不减还大。除以组内 std 是乘一个随机的倍数，改的是每道题的分量，不是 baseline'
stats:
  - { value: "0.4143 ≠ 0.3", label: "本页的例子里方差最小的常数 baseline 是 0.4143，平均 reward 是 0.3；两者的方差 0.1229 和 0.1320 差得不多，不减是 0.2430（示意）" }
  - { value: "(G − 1)/G", label: "一组 G 条回答里减组均值的优势正好是留一的这么多倍，所以期望是真实梯度的 (G − 1)/G 倍（Kool 等 2019 的附录 B 用这个关系证明无偏）" }
  - { value: "4 和 32", label: "The Optimal Token Baseline（2602.07078）的摘要说组大小 4 就达到组大小 32 的表现和训练稳定性，token 消耗降低 65% 以上" }
questions:
  - id: baseline-unbiased
    type: 概念
    q: 为什么减去一个 baseline 不改变策略梯度的期望？这里的「无偏」是对什么无偏？baseline 可以依赖哪些信息，不能依赖哪些？
    a: |
      **为什么期望不变。** 一个状态（LLM 里是题目 $x$ 加已经生成的前缀）下，score 按策略的期望是 0：

      $$
      \mathbb E_{y \sim \pi}\big[\nabla \log \pi(y)\big] = \textstyle\sum_y \nabla \pi(y) = \nabla 1 = 0
      $$

      所以只要 $b$ 不随这次采到的 $y$ 变，$\mathbb E[b\, \nabla \log \pi(y)] = 0$，减去 baseline 以后 $\mathbb E[(R - b)\nabla \log \pi(y)] = \nabla J$。

      **对什么无偏。** 对当前策略 $\pi_\theta$ 下期望回报 $J(\theta)$ 的梯度无偏。它按状态成立：每个状态上减去的那一项期望都是 0，所以每道题、每个前缀上都一样，不用对所有状态取平均才抵消。前提是 $y$ 真的从 $\pi_\theta$ 采，数据来自别的分布时见下面的追问。

      **可以依赖的。** 不随这一步动作变的东西都可以：状态、题目、生成到第几步；同一道题的其余回答（它们和这条回答独立）；actor 看不到的信息，比如参考答案。Williams 1992 写的条件是，给定参数和输入时 baseline 和这一步的输出条件独立。value model $V(s_t)$ 依赖前缀 $y_{<t}$，对第 $t$ 个 token 也可以当 baseline。

      **不能依赖的。** 这一步的动作本身，以及受它影响的东西（之后的 token、这条回答自己的 reward）。$b(y)$ 依赖 $y$ 时多出一项 $-\sum_y b(y)\nabla \pi(y)$，对 softmax 是 $-\pi \odot (b - \mathbb E_\pi b)$，一般不是 0。最常见的例子是组均值：均值里有这条回答自己的 reward，期望变成 $\nabla J$ 的 $(G - 1)/G$ 倍（本页「推导」一节）。动作有几个独立的分量时，Wu 等（1803.07246）让第 $i$ 个分量的 baseline 依赖其余的分量，因为给定状态时各分量条件独立，期望仍然不变；Tucker 等（1802.10031）在常用的 benchmark 上数值地比较，发现学到的依赖动作的 baseline 并没有比只依赖状态的降低方差，之前报告的收益来自代码实现和论文写法的出入。

      **追问：数据不是当前策略采的时候呢？** 训练引擎和推理引擎算出的概率不一样（量化、异步训练时策略已经更新了几步），回答实际上从采样分布 $\mu$ 来，$\mathbb E_\mu[\nabla \log \pi] = \sum_y \mu(y)\nabla \log \pi(y)$ 一般不是 0，减常数就不再无害。2026 年的 2609.20807（2 位作者，只看了摘要）说这种不一致下 RL 不稳定主要来自漂移，也就是训练和推理引擎之间每一步都在累积的持续偏差；它推出一个加性的「score centering」修正项来抵消漂移，在 0.6B 到 30B 的模型上、量化的设置下，单用它就和基于重要性采样的方法持平或更好，不一致越严重差距越大，而且能和重要性采样叠加（摘要没写修正项的具体形式）。同年的 2610.22263（2 位作者，自称一篇 note，只看了摘要）指出，重要性权重被截断、mask 或 clip 以后，加权的策略梯度对 reward 的常数平移不再不变，把估计的目标换成 reward 和加权 score 的协方差可以恢复这一点；组均值 baseline 和 score centering 都是在估协方差时做中心化，一个减样本均值、一个减总体均值，方差不同。它说序列级的重要性权重下用了组均值就不必再做 score centering，token 级的权重被截断时只用组均值一般会带来偏差。
  - id: baseline-optimal
    type: 计算
    q: 两个动作的 softmax 策略，$\pi = (0.8, 0.2)$，reward 是 $R = (1, 0)$。只采一个动作，估计 $(R - b)\nabla_z \log \pi$。分别算 $b = 0$、$b = \mathbb E[R]$ 和方差最小的常数 $b^*$ 时的方差（协方差矩阵的迹）。为什么 $b^*$ 不是 $\mathbb E[R]$？
    a: |
      **score。** $\nabla_z \log \pi_1 = (1, 0) - (0.8, 0.2) = (0.2, -0.2)$，$\nabla_z \log \pi_2 = (-0.8, 0.8)$，平方范数是 0.08 和 1.28。精确的梯度 $\nabla J = 0.8 \times 1 \times (0.2, -0.2) = (0.16, -0.16)$，$\|\nabla J\|^2 = 0.0512$。方差是 $\mathbb E\|\hat g\|^2 - \|\nabla J\|^2$，$\hat g$ 是这一个样本的估计。

      - $b = 0$：$0.8 \times 0.08 \times 1^2 - 0.0512 = 0.0128$（第 2 个动作的 $R - b = 0$）。
      - $b = \mathbb E[R] = 0.8$：$0.8 \times 0.08 \times 0.2^2 + 0.2 \times 1.28 \times 0.8^2 - 0.0512 = 0.1152$，是不减的 9 倍。
      - $b^*$：方差是 $b$ 的二次函数，求导令它为 0，得到下式。这时两个动作的估计都是 $(0.16, -0.16)$，方差是 0。

      $$
      b^* = \frac{\mathbb E[\|\nabla \log \pi\|^2 R]}{\mathbb E[\|\nabla \log \pi\|^2]} = \frac{0.064}{0.32} = 0.2
      $$

      **为什么不是 $\mathbb E[R]$。** 方差里每个动作的 $(R - b)^2$ 要乘它的 $\|\nabla \log \pi\|^2$，所以 $b^*$ 是按 $\pi(a)\|\nabla \log \pi(a)\|^2$ 加权的平均 reward，概率小的动作 score 大、权重大。两个动作时这个权重正好把概率对调，$b^* = \pi_2 R_1 + \pi_1 R_2$，这是 Greensmith 等 2004 的 Example 1（他们说和 Dayan 1990 的结果一致）。只有 $\|\nabla \log \pi\|^2$ 和 $R$ 不相关时 $b^* = \mathbb E[R]$。这个例子里 $b = 0.8$ 把常见、本来就对的动作的系数压到 0.2，却给少见的动作 $-0.8$ 的系数，而它的 score 最大。

      **方差指什么。** 梯度是向量，这里的方差是协方差矩阵的迹（各分量的方差之和），Greensmith 等就这样定义。按单个分量最小化时，权重换成那一个分量的平方，最优的 $b$ 一般又不一样。两个动作时 score 都在一条直线上，选对 $b$ 能让方差变成 0；动作多了一般做不到，本页的图里 $b^*$ 处的方差是 0.1229。

      **值不值得算。** $b$ 偏离 $b^*$ 多出来的方差是 $\mathbb E\|\nabla \log \pi\|^2 (b - b^*)^2$（Greensmith 等的定理 11）。本页的图里 $b = \mathbb E[R]$ 只比 $b^*$ 多 0.0091。神经网络里 $\|\nabla_\theta \log \pi\|^2$ 要每个样本单独算梯度，2602.07078 的摘要也说经典的最优 baseline 要用梯度来算、代价太高；实践里大多用平均 reward 或学到的价值。
  - id: baseline-compare
    type: 对比
    q: 对照本页「图示」一节，不减 baseline、减去 $\mathbb E[R]$、留一和减组均值四种做法，估计的期望和方差各是多少？组的大小 $G = 2$ 时留一为什么比不减还差？
    a: |
      图里一道题、4 个候选回答，$\mathbb E[R] = 0.3$，$\nabla J = (-0.12, -0.09, 0.14, 0.07)$。右边的纵轴是 $G$ 条回答的方差乘上 $G$，和单条回答放在同一个尺度上比。

      - **不减 baseline。** 期望是 $\nabla J$，方差乘上 $G$ 是 0.2430，和 $G$ 无关。
      - **减去 $\mathbb E[R]$。** 一道题只有一个状态，$\mathbb E[R]$ 就是状态价值 $V^\pi$，减去它得到优势 $A^\pi(y) = R(y) - V^\pi$。期望不变，方差 0.1320。它假设事先知道 $V^\pi$，实际要么学一个 critic，要么用组里的回答去估。
      - **留一。** 每条减去其余 $G - 1$ 条的平均，baseline 和这条回答独立，期望仍是 $\nabla J$。方差乘上 $G$ 正好是 $0.1320 + 0.194/(G - 1)$，$G = 4$ 时 0.1967，$G$ 越大越接近减去 $\mathbb E[R]$；多出来的一项是 baseline 自己的噪声。
      - **减组均值。** 每条的优势正好是留一的 $(G - 1)/G$ 倍，所以期望是 $\nabla J$ 的 $(G - 1)/G$ 倍，方差是留一的 $((G - 1)/G)^2$ 倍。$G = 4$ 时是 0.1106，比留一小，只是因为整个估计乘了 3/4，标准差和期望的长度之比和留一一样。$G$ 固定时这个倍数可以并进学习率，方向不变。
      - **$G = 2$ 时。** 留一的 baseline 就是另一条回答的 reward，它离 $\mathbb E[R]$ 的偏差全部进了估计。多出来的 0.194 比减去 $\mathbb E[R]$ 省下的 0.111 还多，所以 0.3260 比不减的 0.2430 还大；$G = 3$ 起留一才更好（0.2290）。这是这个例子的数，换一个策略和 reward 未必如此。
      - **0.194 怎么来的。** 记 $\kappa = \mathbb E\|\nabla \log \pi\|^2 = 0.7$、$\sigma^2 = \mathrm{Var}(R) = 0.21$，多出来的是 $(\sigma^2 \kappa + \|\nabla J\|^2)/(G - 1) = (0.147 + 0.047)/(G - 1)$，推导见本页「推导」一节。
  - id: baseline-std
    type: 开放
    q: GRPO 把组内的优势再除以组内 reward 的 std。这算不算 baseline？它改变了什么，什么时候可能有用？
    a: |
      **不是 baseline。** baseline 是减一个数，除以 std 是乘一个数：同一组回答的优势都乘上 $1/\mathrm{std}$，符号和相对大小不变，改的是这道题这一次更新的长短。std 是从这一组 reward 算出来的，所以这个倍数是随机的，而且和这一组采到了什么有关。

      **一道题上。** reward 只有 0 和 1 时，std 只取决于组里对了几条；给定对了几条，减组均值的估计的条件期望和 $\nabla J$ 同向，所以除以 std 以后期望仍和 $\nabla J$ 同向，只是长短变了。本页的例子里（除以无偏的 std）$G = 2$ 时期望是 $\nabla J$ 的 0.7071 倍，$G = 4$ 时是 1.4156 倍。reward 有更多种取值时连方向也不保证：把例子的 reward 换成 $(0.2, 0.5, 0.8, 1.5)$，$G = 2$ 时期望和 $\nabla J$ 的夹角余弦是 0.948。这几个数是本页「手撕」一节的代码精确算的。

      **多道题一起训时。** 每道题乘上自己的 $1/\mathrm{std}$，std 小的题（几乎全对或几乎全错）权重大。Dr. GRPO（2503.20783）把这叫作题目难度上的偏差，把除以 std 去掉了，具体的数见「GRPO 变体：RLOO / Dr. GRPO / DAPO / GSPO / CISPO」那一页。这是用偏差换方差，期望已经不是每道题等权的 $\nabla J$。

      **可能有用的时候。** 2601.23135（4 位作者，v2）把 std 归一化看成按局部曲率的自适应梯度，证明在温和的条件下 GRPO 比不归一化的 REINFORCE 收敛得快，增益由各题组内 reward 的标准差刻画。v2 的摘要说 1.5B 上按题归一化比不归一化和全局归一化都好，7B 上几种做法在统计上分不出差别，和它的理论说增益需要各题的方差参差不齐一致。另一条路是按梯度的大小重新加权：`OTB`（2602.07078，13 位作者）从第一性原理推出更新应按累计梯度范数的倒数加权，用只需前向概率的代理去近似，摘要说组大小 4 就达到组大小 32 的表现和训练稳定性，token 消耗降低 65% 以上（单轮和用工具的推理任务）。

      **怎么组织回答。** 分开三件事：减什么（baseline，决定期望变不变）、乘什么（std、长度归一化，决定每道题、每个 token 的分量）、怎么汇总（见「token 级与序列级 loss 聚合」那一页）。ReMax（2310.10505）属于第一件，它减的是贪心解码那条回答的 reward，命题 1 证明对期望 reward 的梯度无偏；降方差只在两个动作的老虎机上、最优动作的概率不超过一个界时证明了（命题 3），论文也承认最坏情况下可能增大方差。
  - id: baseline-code
    type: 手撕
    q: 用 NumPy 写单条回答减去常数 baseline 时估计的精确期望和方差、方差最小的常数 baseline、留一和减组均值的优势，以及 G 条回答时按次数枚举的精确期望和方差。怎么测它们写对了？
    a: |
      实现见本页「手撕」一节的 `baseline_advantage.py`，要点：

      - **score 和单条的矩**：softmax 的 score 是 one-hot 减 $\pi$；估计 $(R(a) - b)\nabla \log \pi(a)$ 按 $\pi$ 加权求期望，再按 $\pi$ 加权求它到期望的距离的平方。
      - **最优 baseline**：按 $\pi(a)\|\nabla \log \pi(a)\|^2$ 加权的平均 reward。
      - **留一和减组均值**：$r_i - (\sum_j r_j - r_i)/(G - 1)$ 和 $r_i - \bar r$。
      - **$G$ 条的枚举**：估计对组里回答的顺序是对称的，所以不枚举 $4^G$ 个有序的组，只枚举每个回答被采到的次数（$G = 8$ 时 165 种），概率是多项分布 $G! \prod_a \pi_a^{n_a} / n_a!$。

      **测试要查的。** 任何常数 $b$ 下期望都是 $\nabla J$；方差减去 $b^*$ 处的方差等于 $0.7(b - b^*)^2$，网格上没有比 $b^*$ 更小的；两个动作时 $b^* = \pi_2 R_1 + \pi_1 R_2$，$\pi = (0.8, 0.2)$ 时那里的方差是 0；依赖回答的 baseline 改变期望；减组均值正好是留一的 $(G - 1)/G$ 倍；不减 baseline 时 $G$ 条的方差是单条的 $1/G$；留一对每个 $G$ 都无偏，方差乘上 $G$ 等于闭式；用 `mulberry32` 固定种子采 20000 组、每组 4 条，样本平均离精确的期望不到 0.01；图里的读数；除以 std 的两个例子。
related: [policy-gradient, rlhf-rlaif]
papers:
  - { title: "Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning", url: "https://doi.org/10.1007/BF00992696", year: 1992 }
  - { title: "Variance Reduction Techniques for Gradient Estimates in Reinforcement Learning", url: "https://www.jmlr.org/papers/v5/greensmith04a.html", year: 2004 }
  - { title: "The Mirage of Action-Dependent Baselines in Reinforcement Learning", arxiv: "1802.10031", year: 2018 }
  - { title: "Variance Reduction for Policy Gradient with Action-Dependent Factorized Baselines", arxiv: "1803.07246", year: 2018 }
  - { title: "Buy 4 REINFORCE Samples, Get a Baseline for Free!", url: "https://openreview.net/forum?id=r1lgTGL5DE", year: 2019 }
  - { title: "The Role of Baselines in Policy Gradient Optimization", arxiv: "2301.06276", year: 2023 }
  - { title: "ReMax: A Simple, Effective, and Efficient Reinforcement Learning Method for Aligning Large Language Models", arxiv: "2310.10505", year: 2023 }
  - { title: "Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs", arxiv: "2402.14740", year: 2024 }
  - { title: "Understanding R1-Zero-Like Training: A Critical Perspective", arxiv: "2503.20783", year: 2025 }
  - { title: "Why GRPO Needs Normalization: A Local-Curvature Perspective on Adaptive Gradients", arxiv: "2601.23135", year: 2026 }
  - { title: "The Optimal Token Baseline: Variance Reduction for Long-Horizon LLM-RL", arxiv: "2602.07078", year: 2026 }
  - { title: "Score Centering Stabilizes Off-policy Reinforcement Learning", arxiv: "2609.20807", year: 2026 }
  - { title: "Baselines and Score Centering in Policy Gradient Estimation", arxiv: "2610.22263", year: 2026 }
reviewed: false
updated: 2026-12-17
---
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import BaselineExplorer from '@/components/viz/BaselineExplorer';

## 直觉

「策略梯度定理与 REINFORCE」那一页的估计是 reward 乘上对数概率的梯度。reward 都是正数时，每条采到的回答都被往上推，好坏只体现在推多推少，靠「采到得多的推得少」在期望上抵消，单次的估计噪声很大。

减去一个 baseline $b$，权重变成 $R - b$：比 $b$ 好的回答往上推，比 $b$ 差的往下压。score 按策略的期望是 0，所以只要 $b$ 不随这次采到的动作变，减了它期望不变，方差却可以小很多。$b$ 取「这个状态下平均能拿多少」，$R - b$ 就是优势：这个动作比平均好多少。

LLM 的 RL 里，baseline 有三种来源：学一个 value model（PPO），同一道题采一组回答、用组里别的回答估（RLOO、GRPO），或者用一条特别的回答的 reward（ReMax 用贪心解码的那条）。

<mark>baseline 不随这一步的动作变，就不改变策略梯度的期望，只改变方差。方差最小的常数 baseline 一般不是平均 reward。组里减均值的优势是留一的 (G − 1)/G 倍，除以 std 是缩放，不是 baseline。</mark>

## 图示

<BaselineExplorer client:visible />

一道题、4 个候选回答，一步就生成完，所以期望和方差都能枚举出精确值。左边只采一条回答，拖动常数 baseline $b$：期望一直是 $\nabla J$，方差是一条抛物线，最低点 $b^*$ 在平均 reward 的右边。右边一道题采 $G$ 条回答，看留一和减组均值两种组内 baseline：纵轴是方差乘上 $G$，两条灰线是不减和减去真的 $\mathbb E[R]$（假设知道）。策略和 reward 是编的，读数按公式精确算出，示意。电脑上把鼠标移到曲线或读数上（手机上点一下），「手撕」里对应的一行一起高亮。

## 推导

**减去 baseline 不改变期望。** 一个状态下（LLM 里是题目加前缀），score 按策略的期望是 0：

$$
\mathbb E_{y \sim \pi}\big[\nabla \log \pi(y)\big] = \textstyle\sum_y \nabla \pi(y) = 0
$$

所以对不随 $y$ 变的 $b$，$\mathbb E[(R - b)\nabla \log \pi] = \nabla J$，对当前策略下期望回报的梯度无偏，按每个状态成立。$b$ 可以依赖状态、题目、同组的其余回答，也可以依赖 actor 看不到的信息；不能依赖这一步的动作和它之后的东西。$b(y)$ 随 $y$ 变时多出 $-\sum_y b(y) \nabla \pi(y)$，一般不是 0。

**方差和最优的常数 baseline。** 一条回答的估计是 $\hat g = (R(y) - b)\nabla \log \pi(y)$，方差取协方差矩阵的迹（各分量的方差之和，Greensmith 等 2004 的定义）。期望不随 $b$ 变，所以方差就是 $\mathbb E[\|\nabla \log \pi\|^2 (R - b)^2]$ 减去一个常数，是 $b$ 的二次函数，最小在

$$
b^* = \frac{\mathbb E[\|\nabla \log \pi\|^2 R]}{\mathbb E[\|\nabla \log \pi\|^2]}
$$

偏离它多出来的方差是 $\mathbb E\|\nabla \log \pi\|^2 (b - b^*)^2$。$b^*$ 是按 $\pi \cdot \|\nabla \log \pi\|^2$ 加权的平均 reward，只有 $\|\nabla \log \pi\|^2$ 和 $R$ 不相关时才等于 $\mathbb E[R]$。图里 softmax 的 $\|\nabla \log \pi(y)\|^2 = 1 - 2\pi(y) + \sum \pi^2$，概率小的回答更大，它们正好是对的，所以 $b^* = 0.4143$ 在 $\mathbb E[R] = 0.3$ 右边；两者的方差 0.1229 和 0.1320 差得不多，都远小于不减时的 0.2430。

**优势。** 多个状态时，baseline 取状态价值 $V^\pi(s)$，权重就是优势：

$$
A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s)
$$

$\mathbb E_{a \sim \pi}[A^\pi(s, a)] = 0$，好于平均的动作得正的权重。$V^\pi$ 也不是方差最小的状态 baseline，Greensmith 等给出的最优状态 baseline 同样要按 $\|\nabla \log \pi\|^2$ 加权；用 $V^\pi$ 是因为它可以学出来。学 $V$ 的那个模型叫 critic，见「PPO 细节：clip、GAE 与 value model」那一页。Mei 等（2301.06276）对随机的自然策略梯度证明，用状态价值当 baseline 时以 $O(1/t)$ 的速度收敛到全局最优，而有没有 baseline，自然策略梯度的估计的方差都无界，所以他们认为 baseline 的主要作用是让更新没那么激进，不是降方差。

**一组回答里的 baseline。** 同一道题采 $G$ 条回答、reward 是 $r_1, \dots, r_G$。留一（Kool 等 2019；2402.14740 把它用到 LLM 的 RLHF 上，叫 RLOO）给第 $i$ 条减去其余 $G - 1$ 条的平均 $\bar r_{-i}$，它和第 $i$ 条独立，所以无偏。减组均值 $\bar r$ 时均值里有 $r_i$ 自己，而

$$
r_i - \bar r = \tfrac{G - 1}{G}\big(r_i - \bar r_{-i}\big)
$$

所以 GRPO 不除以 std 时的估计正好是留一的 $(G - 1)/G$ 倍，期望是 $\nabla J$ 的 $(G - 1)/G$ 倍，方向不变。Kool 等的附录 B 就是用这个关系证明减均值、再除以 $G - 1$ 而不是 $G$ 的估计无偏。

**留一的代价。** 记 $\kappa = \mathbb E\|\nabla \log \pi\|^2$、$\sigma^2 = \mathrm{Var}(R)$，$V_b$ 是单条回答减去常数 $b$ 时的方差。把留一的估计拆成「减去真的 $\mathbb E[R]$」和「$\bar r_{-i}$ 离 $\mathbb E[R]$ 的偏差」两部分，两部分不相关，后一部分按独立性逐项求期望，只有配对的项留下：

$$
G \cdot \mathrm{Var}_\text{留一} = V_{\mathbb E[R]} + \frac{\sigma^2 \kappa + \|\nabla J\|^2}{G - 1}
$$

图里 $\kappa = 0.7$、$\sigma^2 = 0.21$、$\|\nabla J\|^2 = 0.047$，所以 $G = 2$ 时多出的 0.194 比减去 $\mathbb E[R]$ 省下的 0.111 还多，留一比不减还差；$G$ 变大时它趋于 $V_{\mathbb E[R]} = 0.1320$。

**除以 std 不是 baseline。** GRPO 把 $r_i - \bar r$ 再除以组内 std，是给整组的优势乘同一个随机的倍数。reward 只有 0 和 1 时，一道题上期望仍和 $\nabla J$ 同向，只是长短变了；reward 有更多种取值时方向也会变，本页的例子里把 reward 换成 $(0.2, 0.5, 0.8, 1.5)$、$G = 2$ 时，期望和 $\nabla J$ 的夹角余弦是 0.948。多道题一起训时它改变每道题的权重，见「GRPO 变体：RLOO / Dr. GRPO / DAPO / GSPO / CISPO」那一页。

## 手撕

NumPy：`score` 是 softmax 的 score，`moments` 按策略精确地算单条回答减去常数 $b$ 时估计的期望和方差，`optimal_baseline` 是方差最小的常数 baseline，`loo_advantages` 和 `mean_advantages` 是两种组内 baseline，`group_moments` 按每个回答被采到的次数枚举 $G$ 条回答，算精确的期望和方差。策略和 reward 都和本页的图一样。测试检查常数 baseline 不改变期望、方差的最小点、两个动作的例子、依赖回答的 baseline 改变期望、留一无偏而减组均值是它的 $(G - 1)/G$ 倍、留一方差的闭式、固定种子采样和枚举一致、除以 std 的两个例子，以及图里的读数。

<AnnotatedCode src="rl-basics/baseline_advantage.py" region="main" />
```

`summary`、`stats` 是纯文本（D49）。`stats` 第一条是本页的例子算出来的，标「示意」。2026 年 6 月以后的 2609.20807、2610.22263 只出现在 `baseline-unbiased` 的「**追问…**」里，写了「只看了摘要」和作者自己的限定；2609.20807 的摘要没写修正项的具体形式，正文也不替它写。`OTB` 放进反引号（frontier E5）。「无偏」都说了是对什么无偏，除以 std 写成「用偏差换方差」（frontier D 节的写作口径）。

- [ ] **Step 9: 已有页面的指向和 `related`**

`src/content/topics/alignment-rl/grpo-variants.mdx`，「推导」里「**RLOO 和只减均值。**」那一段公式下面的一句：

原文：

```markdown
Dr. GRPO 的附录也指出：只减均值的优势和 RLOO 只差一个常数倍。
```

改成：

```markdown
Dr. GRPO 的附录也指出：只减均值的优势和 RLOO 只差一个常数倍。不依赖动作的 baseline 为什么不改变梯度的期望、只减均值时期望为什么是 RLOO 的 $(G-1)/G$ 倍，见「baseline、优势与方差缩减」那一页。
```

`src/content/topics/alignment-rl/rlhf-rlaif.mdx`，`rlhf-compare` 的答案里「采两个回答、训练偏好模型、带 KL 惩罚的 RL 这三步」那一句：

原文：

```markdown
（InstructGPT 和 CAI 用 PPO，RLAIF 论文用的是带基线的策略梯度）。
```

改成：

```markdown
（InstructGPT 和 CAI 用 PPO，RLAIF 论文用的是带基线的策略梯度，baseline 为什么不改变梯度的期望见「baseline、优势与方差缩减」那一页）。
```

`src/content/topics/alignment-rl/rlhf-rlaif.mdx`：

原文：

```yaml
related: [ppo-dpo-grpo, reward-models, rlvr, reward-hacking]
```

改成：

```yaml
related: [ppo-dpo-grpo, reward-models, rlvr, reward-hacking, baseline-advantage]
```

`src/content/topics/rl-basics/policy-gradient.mdx`，Task 2 的页面；它的 `pg-softmax-calc`、`pg-vs-sft` 已经写了「baseline、优势与方差缩减」那一页：

原文：

```yaml
related: [mdp-bellman, loss-aggregation]
```

改成：

```yaml
related: [mdp-bellman, baseline-advantage, loss-aggregation]
```

`tests/e2e/policy-gradient.spec.ts`，Task 2 的 spec 数 `#related a` 的个数：

原文：

```ts
  const others = ['rl-basics/mdp-bellman', 'alignment-rl/loss-aggregation'];
```

改成：

```ts
  const others = ['rl-basics/mdp-bellman', 'rl-basics/baseline-advantage', 'alignment-rl/loss-aggregation'];
```

grpo-variants 和 rlhf-rlaif 都不改 `reviewed`、`updated`（都是 `reviewed: false`）。grpo-variants 的 `related` 已经有 6 个，不加（frontier D 节）。

- [ ] **Step 10: README**

`README.md`，联动 key 的清单（接在 Task 2 加的 policy-gradient 后面）：

原文：

```markdown
；mlp-backprop 的计算图节点
```

改成：

```markdown
；baseline-advantage 的 `var`（左边的抛物线、第 1 行读数和 `baseline_advantage.py` 里 `moments` 算方差的一行）、`bstar`（b* 的点、第 2 行读数和 `optimal_baseline` 的 return）、`loo`（留一的折线、第 3 行读数和 `loo_advantages` 的 return）、`mean`（减组均值的折线、第 4 行读数和 `mean_advantages` 的 return）；mlp-backprop 的计算图节点
```

`README.md`，现有的解法（接在 Task 2 加的 `policy_gradient.py` 后面）：

原文：

```markdown
、`coding/mlp_backprop.py`（NumPy
```

改成：

```markdown
、`rl-basics/baseline_advantage.py`（一道题、4 个一步生成完的候选回答上，单条回答减去常数 baseline 时估计的精确期望和方差、方差最小的常数 baseline、留一和减组均值的优势，以及 G 条回答按每个回答被采到的次数枚举的精确期望和方差，NumPy；测试检查常数 baseline 不改变期望、方差减去 b* 处的方差等于 0.7(b − b*)²、两个动作时 b* = π₂R₁ + π₁R₂ 且那里的方差是 0、依赖回答的 baseline 改变期望、减组均值正好是留一的 (G − 1)/G 倍、留一对 G = 2 到 8 都无偏且方差乘上 G 等于 0.132 + 0.194/(G − 1)、用 `mulberry32` 固定种子采 20000 组时样本平均和枚举一致、除以 std 时 reward 只有 0 和 1 方向不变而换成别的 reward 方向会变，以及 baseline-advantage 的图的读数）、`coding/mlp_backprop.py`（NumPy
```

- [ ] **Step 11: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/baseline-advantage.spec.ts tests/e2e/policy-gradient.spec.ts`
Expected：`82 page(s) built`；`32 passed`。

- [ ] **Step 12: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  104 passed (104)`、`Tests  853 passed (853)`；pytest `626 passed`；`82 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（在仓库根目录跑；没有这个 venv 就跳过）
Expected：`626 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1127 passed`、`11 skipped`（本页的 spec 8 × 2 个，`samples.spec.ts` 按页面数多 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 111、对比 67、计算 62、开放 69、手撕 56，共 365 题。首页「RL 基础」的卡片是「5 个知识点 · 28 题」，「手撕代码」是「62 个知识点 · 61 题」。

Run: `command grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文" src/content/topics/rl-basics solutions/rl-basics`
Expected：没有输出。

Run: `command grep -nwE "PG|VPG|IS|MC|ESS|NPG|TRPO|LOO|SC|CV|SNR|PI|VI|A2C|A3C|AC|BC" src/content/topics/rl-basics/baseline-advantage.mdx | command grep -v "{ title:"`
Expected：没有输出。

Run: `command grep -n "#" solutions/rl-basics/baseline_advantage.py | sed 's/^\([0-9]*:\)[^#]*#/\1#/' | command grep -wE "PG|VPG|IS|MC|ESS|NPG|TRPO|LOO|SC|CV|SNR|PI|VI|A2C|A3C|AC|BC"`
Expected：没有输出。

本页按 id 引用的论文都在 `papers` 里、`papers` 按 id 排好序，2026 年 6 月以后的 id 只出现在答案里：

```bash
f=src/content/topics/rl-basics/baseline-advantage.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"\$\$[\s\S]*?\$\$"," ",s); s=re.sub(r"\$[^$\n]*\$","X",s); s=re.sub(r"`[^`\n]*`","C",s); [print(t.strip()[:120]) for l in s.split("\n") for t in re.split(r"(?<=[。！？])",l) if t.count("：")>1]' "$f"
```

Expected：`baseline-advantage.mdx [] [] True`、`[]`，第三条（每句话最多一个全角冒号）没有输出。`papers` 里的三条 `url`（Williams 1992、Greensmith 等 2004 的 JMLR 页面、Kool 等 2019 的 OpenReview 页面）和 arXiv 的条目一起按年份排（前两条在最前，Kool 等 2019 在 1803.07246 和 2301.06276 之间），不参与 id 的排序检查。

- [ ] **Step 13: 量表格、公式和代码块**

起预览：`npx astro preview --port 4399 --host 127.0.0.1`（后台跑，记下 PID）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s node .superpowers/sdd/tools/measure.mjs rl-basics/baseline-advantage/; done`
Expected：两种配色都是 `[1280 …] tables=[] displays=7 cut=0 minDisplaySlack=412 pageOverflow=0` 和 `[390 …] pageOverflow=0 scrollingDisplays=0`（本页没有表格）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs rl-basics/baseline-advantage/`
Expected：`[1280] … scrollingPre=[] scrollingAc=[]`；390 下 `scrollingAc=[{"i":0,"over":258}]`（手撕代码在自己的框里横向滚动）。

改过的页面也量一遍（只加了正文里的一句话或 `related`，和改之前一样）：

Run: `for p in alignment-rl/grpo-variants/ alignment-rl/rlhf-rlaif/ rl-basics/policy-gradient/; do ORIGIN=http://127.0.0.1:4399/ SCHEME=light node .superpowers/sdd/tools/measure.mjs $p; done`
Expected：grpo-variants `tables=[{"cw":760,"nat":666,"slack":94}] displays=6 cut=0 minDisplaySlack=125`，390 下 `scrollingDisplays=5`（改之前就在自己的框里滚动）；rlhf-rlaif `tables=[{"cw":760,"nat":567,"slack":193}] displays=4 cut=0 minDisplaySlack=92`，390 下 `scrollingDisplays=4`（同上）；policy-gradient 和 Task 2 一样（`displays=8`、`minDisplaySlack=410`，390 下 0）。都是 `pageOverflow=0`。

量完按 PID 停掉预览，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 14: 人工看一遍**

1280 和 390、浅色和深色各看一遍：左边的抛物线从 0.387 降到 b* 附近的 0.123 再升到 0.363，灰点 E[R] 在主色空心点 b* 的左边、`b*` 的标签不压线；右边留一的折线从 0.326 往下、减组均值的虚线从 0.0815 往上，都往 0.132 的灰线走，0.243 的灰色虚线在留一的第一个点下面；竖线跟着 G 走。拖 b 时实心点沿抛物线走、读数里的期望不变；拖 G 时读数里的倍数是 1/2 到 7/8。390 下读数会折行，图按 viewBox 缩放。正文的 7 个公式在 390 下都不横向滚动。grpo-variants、rlhf-rlaif 加的那句话读起来通顺。

- [ ] **Step 15: 提交**

```bash
git add solutions/rl-basics/baseline_advantage.py solutions/rl-basics/test_baseline_advantage.py src/content/topics/rl-basics/baseline-advantage.mdx tests/e2e/baseline-advantage.spec.ts src/content/topics/alignment-rl/grpo-variants.mdx src/content/topics/alignment-rl/rlhf-rlaif.mdx src/content/topics/rl-basics/policy-gradient.mdx tests/e2e/policy-gradient.spec.ts README.md
git commit -m "feat: baseline-advantage topic, the fifth page of the rl-basics module, with why a baseline that does not depend on the action keeps the policy gradient unbiased for the gradient of the expected return at every state and what it may depend on, how an action-dependent baseline changes the expectation (the group mean by (G − 1)/G), the variance as a parabola in the baseline and the optimal constant baseline weighted by the squared norm of the score (0.4143 against a mean reward of 0.3 on the figure, and b* = π₂R₁ + π₁R₂ with two actions, where subtracting the mean reward gives nine times the variance of no baseline), the state value as a baseline and the advantage, leave-one-out against the group mean on the figure and the closed form for the cost of the noisy leave-one-out baseline (worse than none at G = 2), and dividing by the group std as a rescale that keeps the direction only for 0/1 rewards, and the moments of one sample, the optimal baseline, the two group advantages and the exact moments of a group by enumerating counts in NumPy with the mulberry32 twin, tests and E2E; grpo-variants and rlhf-rlaif point here; related policy-gradient and rlhf-rlaif both ways"
```

---

### Task 5: actor-critic 的可拖动图（`ActorCriticExplorer`）

**推荐模型：** standard（数都按公式精确算；和 Task 6 的 `chain_error` 是同一条链、同一套枚举）

**Files:**
- Create: `src/lib/actor-critic.ts`、`src/components/viz/ActorCriticExplorer.tsx`、`tests/unit/actor-critic.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `acx__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`Explorable`（`label`、`params: ParamDef[]`、`children(values)`）、`Board`。
- Produces：
  - `src/lib/actor-critic.ts`：`AC_T`（8）、`AC_OFFSET`（critic 的系统偏差 Δ，`MIN` 0、`MAX` 2、`STEP` 0.1、`INIT` 1）、`AC_SIGMA`（同上）、`AC_N`（`MIN` 1、`MAX` 8、`INIT` 4）；`acValue(t, T?)`（$(T - t)/2$）、`acCritic(t, offset, sigma, eps, T?)`（$V(s_t) + \frac{T-t}{T}(\Delta + \sigma\varepsilon)$）、`acError(n, offset, sigma, T?)`（`{ mean, bias, variance, mse }`，从 $s_0$ 出发的 n 步回报估 $V(s_0)$）、`acCurves(offset, sigma, T?)`（`{ bias2, variance, mse }`，n = 1 到 8）、`acBest(offset, sigma, T?)`（MSE 最小的 n，相差不到 1e-12 时取小的）、`acYMax(offset, sigma, T?)`（2、4、8 里第一个放得下的）；几何 `ACX`（`W` 320、`H` 236、链 `CX0` 24、`CSTEP` 34、`CY` 26、`R` 9，曲线 `X0` 44、`X1` 296、`Y0` 190、`Y1` 70，图例 `LEGEND_Y` 224、`LEGEND_X` [44, 112, 156]）、`acCX(t)`、`acX(n)`、`acY(v, yMax)`、`acPath(values, yMax)`、`acSub(k)`（数字下标）、`acReturnText(n)`、`acFmt(v, digits?)`。
  - `src/components/viz/ActorCriticExplorer.tsx`：默认导出 `ActorCriticExplorer()`（页面里 `client:visible`），具名导出 `ActorCriticPlot({ offset, sigma, n })`。`div.acx[data-offset][data-sigma][data-n][data-ymax]`；链上 9 个 `circle.acx__node`（终点加 `acx__node--end`）、8 条 `line.acx__edge`，`g.acx__used[data-hl="nstep"]` 里一个透明的 `rect.acx__hitbox`、n 条 `line.acx__edge.acx__edge--on` 和 critic 的框 `rect.acx__critic`、`text.acx__clab`（`V̂(s₄)`，n = 8 时写「终点」）；曲线 `g.acx__bias[data-hl="bias"]`、`g.acx__var[data-hl="var"]`（各一条 `path.acx__hit`、一条 `path.acx__curve`）、`path.acx__curve.acx__mse`；`g.acx__td[data-hl="td"]`（n = 1 处的 `circle.acx__ring` 和横轴下的「TD 目标」）；`circle.acx__best` 和 `text.acx__lab`（「最小」）、当前的 n 的 `line.acx__now` 和 `circle.acx__dot`；图例 `g.acx__legend`；读数 `div.acx__read` 里 5 行 `p.acx__row`，`b[data-v]` 是 `mean`、`mse`（第 1 行，`nstep`）、`bias`、`bias2`（第 2 行，`bias`）、`var`（第 3 行，`var`）、`mse1`、`mse8`（第 4 行，`td`）、`best`、`bestmse`（第 5 行，不联动）。
  - 联动 key：`td`、`nstep`、`bias`、`var`。Task 6 的 `actor_critic.py` 用同样的四个 key（`td_errors` 的 return、`n_step_advantages` 里算 n 步回报的一行、`chain_error` 里算偏差和方差的两行）。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/actor-critic.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { ActorCriticPlot } from '../../src/components/viz/ActorCriticExplorer';
import {
  AC_T,
  ACX,
  acBest,
  acCritic,
  acCurves,
  acCX,
  acError,
  acFmt,
  acReturnText,
  acValue,
  acX,
  acY,
  acYMax,
} from '../../src/lib/actor-critic';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const read = (html: string, key: string) => html.match(new RegExp(`data-v="${key}">([^<]*)<`))?.[1];

describe('the n-step return on the chain', () => {
  it('the true values are (8 − t)/2, and the critic error grows with the steps left', () => {
    expect([0, 1, 4, 8].map((t) => acValue(t))).toEqual([4, 3.5, 2, 0]);
    expect(acCritic(0, 1, 0.5, 1)).toBeCloseTo(5.5, 12);
    expect(acCritic(4, 1, 0.5, -1)).toBeCloseTo(2.25, 12);
    expect(acCritic(AC_T, 2, 2, 1)).toBe(0);
  });

  it('the bias is (8 − n)/8 · Δ and the variance n/4 + ((8 − n)/8)²σ², for every n', () => {
    for (const [d, s] of [
      [0, 0],
      [1, 1],
      [0.3, 1.7],
      [2, 0.4],
    ]) {
      for (let n = 1; n <= AC_T; n++) {
        const e = acError(n, d, s);
        const w = (AC_T - n) / AC_T;
        expect(e.bias).toBeCloseTo(w * d, 12);
        expect(e.variance).toBeCloseTo(n / 4 + w * w * s * s, 12);
        expect(e.mse).toBeCloseTo(e.bias ** 2 + e.variance, 12);
      }
    }
  });

  it('an exact critic gives the same expectation for every n, and n = 8 is the Monte Carlo return whatever the critic', () => {
    for (let n = 1; n <= AC_T; n++) expect(acError(n, 0, 0).mean).toBeCloseTo(4, 12);
    for (const [d, s] of [
      [0, 0],
      [2, 2],
      [0.7, 1.1],
    ]) {
      const mc = acError(AC_T, d, s);
      expect(mc.bias).toBeCloseTo(0, 12);
      expect(mc.variance).toBeCloseTo(2, 12);
    }
  });

  it('the best n is 1 for an exact critic and moves towards 8 as the critic gets worse', () => {
    expect(acCurves(1, 1).mse.map((m) => m.toFixed(5))).toEqual(['1.78125', '1.62500', '1.53125', '1.50000', '1.53125', '1.62500', '1.78125', '2.00000']);
    expect(acCurves(0, 0).mse.map((m) => m.toFixed(2))).toEqual(['0.25', '0.50', '0.75', '1.00', '1.25', '1.50', '1.75', '2.00']);
    expect(acBest(0, 0)).toBe(1);
    expect(acBest(0, 1)).toBe(1);
    expect(acBest(1, 1)).toBe(4);
    expect(acBest(2, 2)).toBe(7);
    // critic 差时 TD 目标比蒙特卡洛回报还差：Δ = σ = 2 时 6.375 对 2
    expect(acError(1, 2, 2).mse).toBeCloseTo(6.375, 12);
    // Δ² + σ² = c 时 MSE 最小在 n = 8(1 − 1/c) 附近；c = 3.2 时 n = 5 和 6 一样（1.7），取小的
    expect(acError(5, 0.8, 1.6).mse).toBeCloseTo(1.7, 12);
    expect(acError(6, 0.8, 1.6).mse).toBeCloseTo(1.7, 12);
    expect(acBest(0.8, 1.6)).toBe(5);
    expect(acBest(1.6, 0.8)).toBe(5);
  });
});

describe('the figure', () => {
  it('keeps the chain and the curves inside the board', () => {
    expect(acCX(0) - ACX.R).toBeGreaterThan(0);
    expect(acCX(AC_T) + ACX.R).toBeLessThan(ACX.W);
    expect(acX(1)).toBe(ACX.X0);
    expect(acX(AC_T)).toBe(ACX.X1);
    expect(acY(0, 2)).toBe(ACX.Y0);
    expect(acY(2, 2)).toBe(ACX.Y1);
    expect(acYMax(0, 0)).toBe(2);
    expect(acYMax(1, 1)).toBe(2);
    expect(acYMax(2, 0)).toBe(4);
    expect(acYMax(2, 2)).toBe(8);
    expect(Math.max(...acCurves(2, 2).mse)).toBeLessThanOrEqual(8);
  });

  it('reads out the n-step return at Δ = 1, σ = 1, n = 4', () => {
    const html = renderToStaticMarkup(<ActorCriticPlot offset={1} sigma={1} n={4} />);
    expect(read(html, 'mean')).toBe('4.500');
    expect(read(html, 'mse')).toBe('1.500');
    expect(read(html, 'bias')).toBe('0.500');
    expect(read(html, 'bias2')).toBe('0.250');
    expect(read(html, 'var')).toBe('1.250');
    expect(read(html, 'mse1')).toBe('1.781');
    expect(read(html, 'mse8')).toBe('2.000');
    expect(read(html, 'best')).toBe('4');
    expect(read(html, 'bestmse')).toBe('1.500');
    expect(html).toContain('r₀ + … + r₃ + V̂(s₄) 的期望');
    expect(html).toContain('data-ymax="2"');
  });

  it('moves the critic box with n, and the best n with the critic', () => {
    const bad = renderToStaticMarkup(<ActorCriticPlot offset={2} sigma={2} n={8} />);
    expect(read(bad, 'mean')).toBe('4.000');
    expect(read(bad, 'mse')).toBe('2.000');
    expect(read(bad, 'mse1')).toBe('6.375');
    expect(read(bad, 'best')).toBe('7');
    expect(read(bad, 'bestmse')).toBe('1.875');
    expect(bad).toContain('data-ymax="8"');
    expect(bad).toContain('>终点<');
    const good = renderToStaticMarkup(<ActorCriticPlot offset={0} sigma={0} n={1} />);
    expect(read(good, 'mse')).toBe('0.250');
    expect(read(good, 'best')).toBe('1');
    expect(good).toContain('>V̂(s₁)<');
    expect(acReturnText(1)).toBe('r₀ + V̂(s₁)');
    expect(acReturnText(2)).toBe('r₀ + r₁ + V̂(s₂)');
    expect(acReturnText(8)).toBe('r₀ + … + r₇');
    // 主色的边正好 n 条
    expect(count(good, /acx__edge acx__edge--on/g)).toBe(1);
    expect(count(bad, /acx__edge acx__edge--on/g)).toBe(8);
    expect(bad).toContain(`<circle class="acx__best" cx="${acX(7)}" cy="${acY(1.875, 8)}"`);
  });

  it('links the curves, the chain and the readouts by key, with transparent hit paths on the thin lines', () => {
    const html = renderToStaticMarkup(<ActorCriticPlot offset={1} sigma={1} n={4} />);
    for (const key of ['td', 'nstep', 'bias', 'var']) expect(count(html, new RegExp(`data-hl="${key}"`, 'g')), key).toBe(2);
    expect(count(html, /class="acx__hit"/g)).toBe(2);
    expect(count(html, /class="acx__hitbox"/g)).toBe(1);
    expect(acFmt(-0.0004)).toBe('0.000');
    expect(acFmt(1.5, 1)).toBe('1.5');
  });
});
```

读数都是计划作者按公式算的（Design decision 4），Task 6 的 pytest 锁同样的数。critic 的系统偏差记作 $\Delta$（代码里是 `offset`），不用 $b$：9b 的三页里 $b$ 只表示 baseline。链上每步的 reward 独立、方差 1/4，所以前 n 步的和方差是 $n/4$；$\hat V(s_n)$ 的误差是 $\frac{8-n}{8}(\Delta + \sigma\varepsilon)$，偏差 $\frac{8-n}{8}\Delta$、方差 $\left(\frac{8-n}{8}\right)^2\sigma^2$。MSE 是 $\frac{n}{4} + \left(\frac{8-n}{8}\right)^2(\Delta^2+\sigma^2)$，把 n 当成连续的，最小在 $n = 8\left(1 - \frac{1}{\Delta^2+\sigma^2}\right)$：$\Delta = \sigma = 1$ 时正好是 4（1.5），$\Delta = \sigma = 2$ 时是 7（1.875）。$\Delta^2 + \sigma^2 = 3.2$（$\Delta = 0.8$、$\sigma = 1.6$ 或者反过来）时 n = 5 和 6 的 MSE 都是 1.7，取小的 5；滑块的 441 种组合里只有这两种打平。值多是 1/16、1/64 的倍数，3 位小数常常碰到恰好进位，所以测试和 E2E 只锁上面这些不会碰到的读数。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/actor-critic.test.tsx`
Expected：`Test Files  1 failed (1)`，`Error: Cannot find module '../../src/components/viz/ActorCriticExplorer'`（或 `../../src/lib/actor-critic`）。

- [ ] **Step 3: 链、n 步回报的偏差和方差、几何**

新建 `src/lib/actor-critic.ts`：

```ts
/**
 * actor-critic 页的玩具问题：一条 8 步的链 s₀ → s₁ → … → s₈（终点），每一步的 reward 以 1/2 的概率是 1、否则是 0，γ = 1，
 * 所以 V(sₜ) = (8 − t)/2。critic 在 sₜ 的估计是 V̂(sₜ) = V(sₜ) + (8 − t)/8 · (Δ + σε)：Δ 是系统偏差，ε 以 1/2 的概率取 +1 或 −1，
 * 离终点越远误差越大，终点的 V̂ 是 0。从 s₀ 出发的 n 步回报 r₀ + … + r_{n−1} + V̂(s_n) 估 V(s₀) = 4，
 * 它的偏差和方差按前 n 步 reward 之和（二项分布）和 ε 枚举，精确算出；和 solutions/rl-basics/actor_critic.py 是同一套算法。
 */

/** 链的长度 */
export const AC_T = 8;
/** 滑块：critic 的系统偏差 Δ、噪声 σ（都是 0 到 2，每档 0.1），n 步回报的 n（1 到 8） */
export const AC_OFFSET = { MIN: 0, MAX: 2, STEP: 0.1, INIT: 1 };
export const AC_SIGMA = { MIN: 0, MAX: 2, STEP: 0.1, INIT: 1 };
export const AC_N = { MIN: 1, MAX: AC_T, INIT: 4 };

/** 真值 V(sₜ) = (T − t)/2：还剩 T − t 步，每步的 reward 期望是 1/2 */
export function acValue(t: number, T = AC_T): number {
  return 0.5 * (T - t);
}

/** critic 的估计：V(sₜ) 加上 (T − t)/T · (Δ + σε) */
export function acCritic(t: number, offset: number, sigma: number, eps: number, T = AC_T): number {
  return acValue(t, T) + ((T - t) / T) * (offset + sigma * eps);
}

const binom = (n: number, k: number): number => (k === 0 ? 1 : (binom(n, k - 1) * (n - k + 1)) / k);

/**
 * 从 s₀ 出发的 n 步回报 Σ_{k<n} r_k + V̂(s_n) 作为 V(s₀) 的估计：期望、偏差、方差和均方误差。
 * 枚举前 n 步 reward 之和 j（概率 C(n, j)/2ⁿ）和 ε = ±1（各 1/2），先算期望，再算方差。
 */
export function acError(n: number, offset: number, sigma: number, T = AC_T) {
  const items: { w: number; v: number }[] = [];
  for (let j = 0; j <= n; j++) for (const eps of [-1, 1]) items.push({ w: binom(n, j) / 2 ** n / 2, v: j + acCritic(n, offset, sigma, eps, T) });
  const mean = items.reduce((s, it) => s + it.w * it.v, 0);
  const variance = items.reduce((s, it) => s + it.w * (it.v - mean) ** 2, 0);
  const bias = mean - acValue(0, T);
  return { mean, bias, variance, mse: bias * bias + variance };
}

/** n = 1 到 T 的偏差平方、方差和均方误差 */
export function acCurves(offset: number, sigma: number, T = AC_T): { bias2: number[]; variance: number[]; mse: number[] } {
  const rows = Array.from({ length: T }, (_, i) => acError(i + 1, offset, sigma, T));
  return { bias2: rows.map((r) => r.bias * r.bias), variance: rows.map((r) => r.variance), mse: rows.map((r) => r.mse) };
}

/** 均方误差最小的 n；几个 n 的均方误差相差不到 1e-12 时取最小的那个 */
export function acBest(offset: number, sigma: number, T = AC_T): number {
  const { mse } = acCurves(offset, sigma, T);
  const lo = Math.min(...mse);
  return mse.findIndex((m) => m <= lo + 1e-12) + 1;
}

/** 纵轴的上限：2、4、8 里第一个放得下三条曲线的 */
export function acYMax(offset: number, sigma: number, T = AC_T): number {
  const c = acCurves(offset, sigma, T);
  const top = Math.max(...c.bias2, ...c.variance, ...c.mse);
  return [2, 4, 8].find((y) => top <= y + 1e-12) ?? 8;
}

/** 图的几何：上面是链，下面是偏差平方、方差和均方误差随 n 的曲线 */
export const ACX = {
  W: 320,
  H: 236,
  /** 链：s₀ 到 s₈ 的圆心在 CX0 + CSTEP · t，纵坐标 CY，半径 R */
  CX0: 24,
  CSTEP: 34,
  CY: 26,
  R: 9,
  /** 曲线：n = 1 在 X0，n = T 在 X1；0 在 Y0，纵轴上限在 Y1 */
  X0: 44,
  X1: 296,
  Y0: 190,
  Y1: 70,
  LEGEND_Y: 224,
  LEGEND_X: [44, 112, 156],
};

export function acCX(t: number): number {
  return ACX.CX0 + ACX.CSTEP * t;
}

export function acX(n: number, T = AC_T): number {
  return ACX.X0 + ((n - 1) / (T - 1)) * (ACX.X1 - ACX.X0);
}

export function acY(v: number, yMax: number): number {
  return ACX.Y0 - (Math.min(v, yMax) / yMax) * (ACX.Y0 - ACX.Y1);
}

/** 一条曲线：n = 1 到 T 每个 n 一个点 */
export function acPath(values: number[], yMax: number): string {
  return values.map((v, i) => `${i === 0 ? 'M' : 'L'}${acX(i + 1).toFixed(1)} ${acY(v, yMax).toFixed(1)}`).join(' ');
}

const SUB = '₀₁₂₃₄₅₆₇₈₉';
/** 下标：3 → ₃ */
export function acSub(k: number): string {
  return String(k)
    .split('')
    .map((d) => SUB[Number(d)])
    .join('');
}

/** n 步回报的写法：n = 1 是 r₀ + V̂(s₁)，n = T 是 r₀ + … + r₇ */
export function acReturnText(n: number, T = AC_T): string {
  const rs = n === 1 ? 'r₀' : n === 2 ? 'r₀ + r₁' : `r₀ + … + r${acSub(n - 1)}`;
  return n === T ? rs : `${rs} + V̂(s${acSub(n)})`;
}

/** 数字的写法：真正的负号；绝对值不到末位的一半时写 0 */
export function acFmt(v: number, digits = 3): string {
  if (Math.abs(v) < 0.5 * 10 ** -digits) return (0).toFixed(digits);
  return v.toFixed(digits).replace('-', '−');
}
```

- [ ] **Step 4: 组件**

新建 `src/components/viz/ActorCriticExplorer.tsx`：

```tsx
import {
  AC_OFFSET,
  AC_N,
  AC_SIGMA,
  AC_T,
  ACX,
  acBest,
  acCurves,
  acCX,
  acError,
  acFmt,
  acPath,
  acReturnText,
  acSub,
  acValue,
  acX,
  acY,
  acYMax,
} from '../../lib/actor-critic';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  offset: number;
  sigma: number;
  n: number;
}

/**
 * 上面是 8 步的链，主色的是 n 步回报用到的前 n 步 reward 和 V̂(sₙ)；下面是从 s₀ 出发的 n 步回报的偏差平方（灰色实线）、
 * 方差（灰色虚线）和均方误差（主色）随 n 的曲线，标着「最小」的空心圈是均方误差最小的 n，灰色的小圈是 n = 1（TD 目标），竖线和实心点是当前的 n。
 * 联动 key：td（n = 1 的点、它的读数 ↔ actor_critic.py 里算 TD 误差的一行）、nstep（链上主色的部分和当前 n 那一行 ↔ n_step_advantages 里算 n 步回报的一行）、
 * bias（偏差平方的曲线和读数 ↔ chain_error 里算偏差的一行）、var（方差的曲线和读数 ↔ chain_error 里算方差的一行）。
 */
export function ActorCriticPlot({ offset, sigma, n }: Props) {
  const cur = acError(n, offset, sigma);
  const curves = acCurves(offset, sigma);
  const best = acBest(offset, sigma);
  const yMax = acYMax(offset, sigma);
  const td = acError(1, offset, sigma);
  const mc = acError(AC_T, offset, sigma);
  const nodes = Array.from({ length: AC_T + 1 }, (_, t) => t);
  return (
    <div className="acx" data-offset={acFmt(offset, 1)} data-sigma={acFmt(sigma, 1)} data-n={n} data-ymax={yMax}>
      <Board width={ACX.W} height={ACX.H} label={`8 步的链，critic 的系统偏差 Δ = ${acFmt(offset, 1)}、噪声 σ = ${acFmt(sigma, 1)}：n = ${n} 步回报的均方误差 ${acFmt(cur.mse)}，均方误差最小的 n 是 ${best}`}>
        {nodes.slice(0, -1).map((t) => (
          <line key={`e${t}`} className="acx__edge" x1={acCX(t) + ACX.R} y1={ACX.CY} x2={acCX(t + 1) - ACX.R} y2={ACX.CY} />
        ))}
        <g className="acx__used" data-hl="nstep">
          <rect className="acx__hitbox" x={acCX(0) - ACX.R} y={ACX.CY - ACX.R - 2} width={acCX(n) - acCX(0) + 2 * ACX.R} height={2 * ACX.R + 24} />
          {nodes.slice(0, n).map((t) => (
            <line key={`u${t}`} className="acx__edge acx__edge--on" x1={acCX(t) + ACX.R} y1={ACX.CY} x2={acCX(t + 1) - ACX.R} y2={ACX.CY} />
          ))}
          <rect className="acx__critic" x={acCX(n) - 17} y={ACX.CY + ACX.R + 4} width={34} height={14} rx={3} />
          <text className="acx__clab" x={acCX(n)} y={ACX.CY + ACX.R + 14} textAnchor="middle">
            {n === AC_T ? '终点' : `V̂(s${acSub(n)})`}
          </text>
        </g>
        {nodes.map((t) => (
          <g key={`s${t}`}>
            <circle className={`acx__node${t === AC_T ? ' acx__node--end' : ''}`} cx={acCX(t)} cy={ACX.CY} r={ACX.R} />
            <text className="acx__slab" x={acCX(t)} y={ACX.CY + 3} textAnchor="middle">
              {`s${acSub(t)}`}
            </text>
          </g>
        ))}
        {[0, 0.5, 1].map((f) => (
          <g key={`y${f}`}>
            <line className="acx__grid" x1={ACX.X0} y1={acY(f * yMax, yMax)} x2={ACX.X1} y2={acY(f * yMax, yMax)} />
            <text className="acx__tick" x={ACX.X0 - 5} y={acY(f * yMax, yMax) + 3} textAnchor="end">
              {String(f * yMax)}
            </text>
          </g>
        ))}
        <line className="acx__axis" x1={ACX.X0} y1={ACX.Y0} x2={ACX.X1} y2={ACX.Y0} />
        {nodes.slice(1).map((k) => (
          <text key={`n${k}`} className="acx__tick" x={acX(k)} y={ACX.Y0 + 11} textAnchor="middle">
            {String(k)}
          </text>
        ))}
        <text className="acx__tick" x={ACX.X1 + 12} y={ACX.Y0 + 11} textAnchor="middle">
          n
        </text>
        <text className="acx__tick" x={acX(AC_T)} y={ACX.Y0 + 22} textAnchor="end">
          蒙特卡洛
        </text>
        <line className="acx__now" x1={acX(n)} y1={ACX.Y1} x2={acX(n)} y2={ACX.Y0} />
        <g className="acx__bias" data-hl="bias">
          <path className="acx__hit" d={acPath(curves.bias2, yMax)} />
          <path className="acx__curve" d={acPath(curves.bias2, yMax)} />
        </g>
        <g className="acx__var" data-hl="var">
          <path className="acx__hit" d={acPath(curves.variance, yMax)} />
          <path className="acx__curve" d={acPath(curves.variance, yMax)} />
        </g>
        <path className="acx__curve acx__mse" d={acPath(curves.mse, yMax)} />
        <g className="acx__td" data-hl="td">
          <circle className="acx__ring" cx={acX(1)} cy={acY(td.mse, yMax)} r={4.5} />
          <text className="acx__tick" x={acX(1)} y={ACX.Y0 + 22} textAnchor="start">
            TD 目标
          </text>
        </g>
        <circle className="acx__best" cx={acX(best)} cy={acY(curves.mse[best - 1], yMax)} r={6} />
        <text className="acx__lab" x={acX(best)} y={acY(curves.mse[best - 1], yMax) - 9} textAnchor="middle">
          最小
        </text>
        <circle className="acx__dot" cx={acX(n)} cy={acY(cur.mse, yMax)} r={3.5} />
        <g className="acx__legend">
          <line className="acx__key acx__key--bias" x1={ACX.LEGEND_X[0]} y1={ACX.LEGEND_Y} x2={ACX.LEGEND_X[0] + 14} y2={ACX.LEGEND_Y} />
          <text x={ACX.LEGEND_X[0] + 18} y={ACX.LEGEND_Y + 3}>
            偏差平方
          </text>
          <line className="acx__key acx__key--var" x1={ACX.LEGEND_X[1]} y1={ACX.LEGEND_Y} x2={ACX.LEGEND_X[1] + 14} y2={ACX.LEGEND_Y} />
          <text x={ACX.LEGEND_X[1] + 18} y={ACX.LEGEND_Y + 3}>
            方差
          </text>
          <line className="acx__key acx__key--mse" x1={ACX.LEGEND_X[2]} y1={ACX.LEGEND_Y} x2={ACX.LEGEND_X[2] + 14} y2={ACX.LEGEND_Y} />
          <text x={ACX.LEGEND_X[2] + 18} y={ACX.LEGEND_Y + 3}>
            均方误差 = 偏差平方 + 方差
          </text>
        </g>
      </Board>
      <div className="acx__read mono">
        <p className="acx__row" data-hl="nstep">
          {`n = ${n}：${acReturnText(n)} 的期望 `}
          <b data-v="mean">{acFmt(cur.mean)}</b>
          {`（V(s₀) = ${acValue(0)}），均方误差 `}
          <b data-v="mse">{acFmt(cur.mse)}</b>
        </p>
        <p className="acx__row" data-hl="bias">
          {'偏差 (8 − n)/8 · Δ = '}
          <b data-v="bias">{acFmt(cur.bias)}</b>
          {'，偏差平方 '}
          <b data-v="bias2">{acFmt(cur.bias * cur.bias)}</b>
        </p>
        <p className="acx__row" data-hl="var">
          {'方差 n/4 + ((8 − n)/8)²σ² = '}
          <b data-v="var">{acFmt(cur.variance)}</b>
        </p>
        <p className="acx__row" data-hl="td">
          {'TD 目标（n = 1）的均方误差 '}
          <b data-v="mse1">{acFmt(td.mse)}</b>
          {'，蒙特卡洛回报（n = 8，不用 critic）的 '}
          <b data-v="mse8">{acFmt(mc.mse)}</b>
        </p>
        <p className="acx__row">
          {'均方误差最小的 n：'}
          <b data-v="best">{best}</b>
          {'（均方误差 '}
          <b data-v="bestmse">{acFmt(curves.mse[best - 1])}</b>
          {'）'}
        </p>
      </div>
    </div>
  );
}

/** 拖动 critic 的系统偏差 Δ、噪声 σ 和 n，看 n 步回报的偏差平方、方差和均方误差随 n 怎么变（actor-critic 页「图示」） */
export default function ActorCriticExplorer() {
  const steps = (r: { MIN: number; MAX: number; STEP: number }) => Math.round((r.MAX - r.MIN) / r.STEP);
  return (
    <Explorable
      label="n 步回报的偏差和方差：拖动 critic 的系统偏差 Δ、噪声 σ 和步数 n，看从 s₀ 出发的 n 步回报的偏差平方、方差和均方误差"
      params={[
        { key: 'offset', label: 'critic 的系统偏差 Δ', min: 0, max: steps(AC_OFFSET), initial: Math.round(AC_OFFSET.INIT / AC_OFFSET.STEP), format: (v) => acFmt(AC_OFFSET.MIN + v * AC_OFFSET.STEP, 1) },
        { key: 'sigma', label: 'critic 的噪声 σ', min: 0, max: steps(AC_SIGMA), initial: Math.round(AC_SIGMA.INIT / AC_SIGMA.STEP), format: (v) => acFmt(AC_SIGMA.MIN + v * AC_SIGMA.STEP, 1) },
        { key: 'n', label: '步数 n', min: AC_N.MIN, max: AC_N.MAX, initial: AC_N.INIT },
      ]}
    >
      {({ offset, sigma, n }) => (
        <>
          <ActorCriticPlot offset={+(AC_OFFSET.MIN + offset * AC_OFFSET.STEP).toFixed(1)} sigma={+(AC_SIGMA.MIN + sigma * AC_SIGMA.STEP).toFixed(1)} n={n} />
          <p className="acx__note">
            {'一条 8 步的链 s₀ → s₁ → … → s₈（终点），每一步的 reward 以 1/2 的概率是 1、否则是 0，γ = 1，所以 V(sₜ) = (8 − t)/2，V(s₀) = 4。critic 在 sₜ 的估计是 V̂(sₜ) = V(sₜ) + (8 − t)/8 · (Δ + σε)：Δ 是系统偏差，ε 以 1/2 的概率取 +1 或 −1，离终点越远误差越大，终点的 V̂ 是 0。从 s₀ 出发的 n 步回报是前 n 步的 reward 加上 V̂(sₙ)，拿它估 V(s₀)；n = 1 就是 TD 目标，n = 8 是蒙特卡洛回报。均方误差是它和 V(s₀) 之差的平方的期望。读数按前 n 步 reward 之和与 ε 枚举，精确算出；纵轴的上限随 Δ 和 σ 在 2、4、8 里换。示意。'}
          </p>
        </>
      )}
    </Explorable>
  );
}
```

Δ 和 σ 的滑块取 0 到 20 的整数，显示 $0.1v$（`format`），传给 `ActorCriticPlot` 前用 `toFixed(1)` 去掉浮点的尾巴；n 的滑块就是 n。

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/actor-critic.test.tsx`
Expected：`Tests  8 passed (8)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- ActorCriticExplorer（actor-critic 的「图示」：8 步的链，n 步回报的偏差平方、方差和 MSE 随 n 的曲线） ---------- */
.acx .viz-svg { max-width: 560px; margin-inline: auto; }
.acx__edge { stroke: var(--viz-muted); stroke-width: 1.2; }
.acx__edge--on { stroke: var(--accent); stroke-width: 2.5; }
.acx__node { fill: var(--surface); stroke: var(--viz-muted); stroke-width: 1.2; }
.acx__node--end { stroke-dasharray: 2 2; }
.viz-svg .acx__slab { font-size: 7.5px; fill: var(--text); }
.acx__critic { fill: var(--accent-soft); stroke: var(--accent); stroke-width: 1.2; }
.viz-svg .acx__clab { font-size: 7.5px; fill: var(--accent); font-weight: 700; }
/* 链上的一组和两条细线外面都套一层透明的，接得到指针 */
.viz-svg .acx__hitbox, .viz-svg [data-hl-on] .acx__hitbox { fill: transparent; stroke: none; }
.viz-svg .acx__hit, .viz-svg [data-hl-on] .acx__hit { fill: none; stroke: transparent; stroke-width: 10px; }
.acx__grid { stroke: var(--border); stroke-width: 1; }
.acx__axis { stroke: var(--viz-muted); stroke-width: 1; }
.viz-svg .acx__tick { font-size: 8px; fill: var(--text-2); }
.acx__curve { fill: none; stroke-width: 1.5; }
.acx__bias .acx__curve, .acx__var .acx__curve { stroke: var(--text-2); }
.acx__var .acx__curve { stroke-dasharray: 4 3; }
.acx__mse { stroke: var(--accent); stroke-width: 2.2; }
.acx__now { stroke: var(--viz-muted); stroke-width: 1; stroke-dasharray: 2 2; }
.acx__ring { fill: var(--surface); stroke: var(--text-2); stroke-width: 1.5; }
.viz-svg .acx__lab { font-size: 8px; fill: var(--accent); font-weight: 700; }
.acx__best { fill: none; stroke: var(--accent); stroke-width: 1.5; }
.acx__dot { fill: var(--accent); stroke: var(--surface); stroke-width: 1.2; }
.viz-svg .acx__legend text { font-size: 8.5px; fill: var(--text-2); }
.acx__key { stroke-width: 1.5; }
.acx__key--bias, .acx__key--var { stroke: var(--text-2); }
.acx__key--var { stroke-dasharray: 4 3; }
.acx__key--mse { stroke: var(--accent); stroke-width: 2.2; }
.acx__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.acx__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.acx__read b { color: var(--accent); }
.acx__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
.acx__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

MSE 是主色的粗线；偏差平方是 `--text-2` 的实线，方差是同色的虚线；n = 1 的小圈是灰的，MSE 最小的空心圈和「最小」是主色。critic 的框是 `--accent-soft` 底、主色字，和 `.chip` 是同一对颜色（`contrast.test.ts` 已经有 `['--accent', '--accent-soft']`），不用改测试。链上主色的一段和两条细线外面都套一层透明的，接得到指针（和 `blx__hit` 一样）。滑块右边的数字最长 `2.0`，放得进默认的宽度。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/actor-critic.test.tsx`，看到失败后恢复（先 `cp src/lib/actor-critic.ts .superpowers/sdd/9b-logs/actor-critic.ts.bak`，看完 `cp` 回来，再 `cmp` 确认一样；第 8、9 条改的是 `ActorCriticExplorer.tsx`，同样备份）：
1. n 步回报差一步（自举用了 s_{n−1} 的 V̂）：`v: j + acCritic(n, offset, sigma, eps, T)` 改成 `v: j + acCritic(n - 1, offset, sigma, eps, T)`：`6 failed`。
2. 偏差对着 V(s_n) 算，而不是 V(s₀)：`const bias = mean - acValue(0, T);` 改成 `const bias = mean - acValue(n, T);`：`6 failed`。
3. critic 的误差不随剩下的步数变小（终点也有误差，蒙特卡洛回报跟着有偏）：`return acValue(t, T) + ((T - t) / T) * (offset + sigma * eps);` 改成 `return acValue(t, T) + (offset + sigma * eps);`：`7 failed`。
4. 方差不减期望（算成了二阶矩）：`const variance = items.reduce((s, it) => s + it.w * (it.v - mean) ** 2, 0);` 改成 `const variance = items.reduce((s, it) => s + it.w * it.v ** 2, 0);`：`6 failed`。
5. MSE 里偏差没有平方：`return { mean, bias, variance, mse: bias * bias + variance };` 改成 `return { mean, bias, variance, mse: bias + variance };`：`4 failed`。
6. MSE 一样时取大的 n：`return mse.findIndex((m) => m <= lo + 1e-12) + 1;` 改成 `return T - [...mse].reverse().findIndex((m) => m <= lo + 1e-12);`：`1 failed`。
7. 二项分布的系数错了一位：`const binom = (n: number, k: number): number => (k === 0 ? 1 : (binom(n, k - 1) * (n - k + 1)) / k);` 改成 `const binom = (n: number, k: number): number => (k === 0 ? 1 : (binom(n, k - 1) * (n - k)) / k);`：`6 failed`。
8. n = 1 的读数用了 n = 2：`const td = acError(1, offset, sigma);` 改成 `const td = acError(2, offset, sigma);`：`2 failed`。
9. 链上主色的边少画一条：`{nodes.slice(0, n).map((t) => (` 改成 `{nodes.slice(0, n - 1).map((t) => (`：`1 failed`。

第 1 到 4 条在 Task 6 的 Python 一侧有对应的错误（n 步回报差一步、方差不减期望等），那边的测试也抓得住；critic 更新的符号只在 Python 一侧（这里没有更新）。

- [ ] **Step 8: README**

`README.md`，图组件清单，在 `MlpBackpropStepper` 那一条前面（Task 3 加的 `BaselineExplorer` 后面）：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `ActorCriticExplorer`（actor-critic，`client:visible`）：Explorable，三个滑块：critic 的系统偏差 Δ（0 到 2，每档 0.1）、critic 的噪声 σ（0 到 2，每档 0.1）、步数 n（1 到 8）。一条 8 步的链 s₀ 到 s₈，每步的 reward 以 1/2 的概率是 1、否则是 0，γ = 1，V(sₜ) = (8 − t)/2；critic 在 sₜ 的估计是 V(sₜ) + (8 − t)/8 · (Δ + σε)，ε 取 ±1。上面是链，主色的是 n 步回报用到的前 n 步和 V̂(sₙ)；下面是从 s₀ 出发的 n 步回报的偏差平方、方差和均方误差随 n 的曲线（偏差 (8 − n)/8 · Δ，方差 n/4 + ((8 − n)/8)²σ²），标出均方误差最小的 n：critic 准（Δ = σ = 0）时 n = 1 最好，Δ = σ = 1 时 n = 4（均方误差 1.500），Δ = σ = 2 时 n = 7；纵轴的上限在 2、4、8 里换。联动 key：`td`、`nstep`、`bias`、`var`。读数按前 n 步 reward 之和与 ε 枚举，精确算出；数据和几何在 `src/lib/actor-critic.ts`。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  105 passed (105)`、`Tests  861 passed (861)`；pytest `626 passed`；`82 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1127 passed`、`11 skipped`（这个任务只加单元测试，图还没有页面用）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -nE '^\s*(//|/\*|\*)' src/lib/actor-critic.ts src/components/viz/ActorCriticExplorer.tsx | command grep -wE "PG|VPG|IS|MC|ESS|NPG|TRPO|LOO|SC|CV|SNR|PI|VI|A2C|A3C|AC|BC"`
Expected：没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/actor-critic.ts src/components/viz/ActorCriticExplorer.tsx tests/unit/actor-critic.test.tsx src/styles/viz.css README.md
git commit -m "feat: ActorCriticExplorer for actor-critic (an eight-step chain whose rewards are 1 or 0 with probability 1/2 each, so V(s_t) = (8 − t)/2, a critic off by (8 − t)/8 times a systematic offset Δ plus a ±σ noise, sliders for Δ, σ and n, and the squared bias ((8 − n)/8 · Δ)², the variance n/4 + ((8 − n)/8)²σ² and the MSE of the n-step return from s₀ against n, with the best n at 1 for an exact critic, 4 at Δ = σ = 1 (1.5, against 1.781 for the TD target and 2 for the Monte Carlo return) and 7 at Δ = σ = 2, all computed exactly by enumerating the reward sum and the noise)"
```

---

### Task 6: actor-critic 知识点（NumPy 解法 + 页面 + E2E）；ppo-clip-gae、mdp-bellman、td-q-learning、baseline-advantage 指过来

**推荐模型：** standard（内容照抄；四处已有页面的指向、四处 `related` 和三个 spec 按原文替换）

**Files:**
- Create: `solutions/rl-basics/actor_critic.py`、`solutions/rl-basics/test_actor_critic.py`、`src/content/topics/rl-basics/actor-critic.mdx`、`tests/e2e/actor-critic.spec.ts`
- Modify: `src/content/topics/alignment-rl/ppo-clip-gae.mdx`（一句、`related`）、`src/content/topics/rl-basics/mdp-bellman.mdx`（一句）、`src/content/topics/rl-basics/td-q-learning.mdx`（一句、`related`）、`tests/e2e/td-q-learning.spec.ts`（`related` 的个数和测试名）、`src/content/topics/rl-basics/policy-gradient.mdx`（`related`）、`tests/e2e/policy-gradient.spec.ts`（`related` 的清单和测试名）、`src/content/topics/rl-basics/baseline-advantage.mdx`（一句、`related`）、`tests/e2e/baseline-advantage.spec.ts`（`related` 的清单和测试名）、`README.md`（联动 key、现有的解法）

**Interfaces:**
- Consumes：Task 5 的 `ActorCriticExplorer`（默认导出）、四个联动 key 和 Task 5 Interfaces 里列的类名、`data-v`、滑块的名字（`critic 的系统偏差 Δ`、`critic 的噪声 σ`、`步数 n`）；`solutions/rl-basics/mdp_bellman.py` 的 `gridworld`、`policy_evaluation`、`value_iteration`、`token_tree`、`uniform_value` 和常数 `GAMMA`、`GOAL`、`TRAP`、`STEP`（9a）；`solutions/rl-basics/mulberry32.py`（9a）；`solutions/alignment-rl/ppo_clip_gae.py` 的 `gae(rewards, values, mask, gamma=1.0, lam=0.95)`（torch，第 2 批，`pytest.ini` 的 `pythonpath` 已有 `solutions/alignment-rl`）。
- Produces：
  - 页面 `rl-basics/actor-critic`：标题「Actor-critic：critic、TD 误差与 n 步回报」，`order: 6`，5 道题 `ac-td-advantage`（概念）、`ac-compare`（对比）、`ac-a3c`（概念）、`ac-llm-critic`（开放）、`ac-code`（手撕）；`related: [policy-gradient, baseline-advantage, td-q-learning, ppo-clip-gae]`。
  - `actor_critic.py`：常数 `T`（8）、`START`（12）、`TERMINAL`；`chain_value(t, T=T)`、`chain_critic(t, offset, sigma, eps, T=T)`、`softmax(z)`、`pick(p, u)`、`enter_reward()`；`td_errors(rewards, values, gamma)`、`n_step_advantages(rewards, values, n, gamma)`（`values` 比 `rewards` 多一个，最后一个是回合结束以后的 0）、`chain_error(n, offset, sigma, T=T)`（返回 `(偏差, 方差)`）、`critic_step(V, s, r, s2, done, gamma, eta)`（原地改 `V`，返回 TD 误差）、`actor_critic(episodes, rng, eta_actor=0.5, eta_critic=0.2, max_steps=1000)`（返回 `(theta, V)`）；`td0_critic(pi, episodes, rng, eta)`、`chain_curves(offset, sigma, T=T)`、`best_n(offset, sigma, T=T)`。
  - `related` 变成：policy-gradient `[mdp-bellman, baseline-advantage, actor-critic, loss-aggregation]`、baseline-advantage `[policy-gradient, actor-critic, rlhf-rlaif]`、td-q-learning `[mdp-bellman, actor-critic]`、ppo-clip-gae `[ppo-dpo-grpo, rlvr, kl-estimators, entropy-collapse, actor-critic]`。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/rl-basics/test_actor_critic.py`：

```python
from itertools import product

import numpy as np
import pytest
import torch

from actor_critic import (
    START,
    T,
    TERMINAL,
    actor_critic,
    best_n,
    chain_curves,
    chain_error,
    critic_step,
    n_step_advantages,
    softmax,
    td0_critic,
    td_errors,
)
from mdp_bellman import GAMMA, gridworld, policy_evaluation, token_tree, uniform_value, value_iteration
from mulberry32 import mulberry32
from ppo_clip_gae import gae

REWARDS = np.array([0.3, -0.2, 0.0, 1.0, 0.5])
VALUES = np.array([0.4, 0.1, -0.3, 0.6, 0.2, 0.0])  # 最后一个是回合结束以后的 V = 0


def torch_gae(rewards, values, gamma, lam):
    """ppo_clip_gae.gae 要 (B, T) 的张量、只含回合里的 V，最后一步之后的 V 取 0。"""
    r = torch.tensor(rewards, dtype=torch.float64)[None]
    v = torch.tensor(values[:-1], dtype=torch.float64)[None]
    adv, _ = gae(r, v, torch.ones_like(r), gamma=gamma, lam=lam)
    return adv[0].numpy()


def test_td_errors_are_gae_with_lambda_0_and_one_step_advantages():
    delta = td_errors(REWARDS, VALUES, 0.9)
    np.testing.assert_allclose(delta[0], 0.3 + 0.9 * 0.1 - 0.4)
    np.testing.assert_allclose(delta, torch_gae(REWARDS, VALUES, 0.9, 0.0), atol=1e-12)
    np.testing.assert_allclose(n_step_advantages(REWARDS, VALUES, 1, 0.9), delta, atol=1e-12)


@pytest.mark.parametrize("n", [5, 6, 100])
def test_n_steps_to_the_end_is_the_monte_carlo_return_minus_v_and_gae_with_lambda_1(n):
    g = 0.9
    mc = np.array([sum(g**i * REWARDS[t + i] for i in range(5 - t)) for t in range(5)])
    adv = n_step_advantages(REWARDS, VALUES, n, g)
    np.testing.assert_allclose(adv, mc - VALUES[:-1], atol=1e-12)
    np.testing.assert_allclose(adv, torch_gae(REWARDS, VALUES, g, 1.0), atol=1e-12)


@pytest.mark.parametrize("lam", [0.0, 0.5, 0.95])
def test_gae_is_the_lambda_weighted_average_of_the_n_step_advantages(lam):
    # 有限长时，权重 (1 − λ)λ^{n−1} 给 n = 1 到 L − t − 1，剩下的 λ^{L−t−1} 都给到结尾为止的那一个
    g, L = 0.9, len(REWARDS)
    A = {n: n_step_advantages(REWARDS, VALUES, n, g) for n in range(1, L + 1)}
    mix = np.array([sum((1 - lam) * lam ** (n - 1) * A[n][t] for n in range(1, L - t)) + lam ** (L - t - 1) * A[L - t][t] for t in range(L)])
    np.testing.assert_allclose(mix, torch_gae(REWARDS, VALUES, g, lam), atol=1e-12)


def test_the_three_step_example_of_the_comparison_question():
    # 本页对比题：reward (0, 0, 1)、γ = 1、critic 给 0.6、0.3、0.9，回合结束以后是 0
    r, v = np.array([0.0, 0.0, 1.0]), np.array([0.6, 0.3, 0.9, 0.0])
    np.testing.assert_allclose(td_errors(r, v, 1.0), [-0.3, 0.6, 0.1], atol=1e-12)
    assert [n_step_advantages(r, v, n, 1.0)[0] for n in (1, 2, 3)] == pytest.approx([-0.3, 0.3, 0.4])
    assert torch_gae(r, v, 1.0, 0.5)[0] == pytest.approx(0.025)
    assert 0.5 * -0.3 + 0.25 * 0.3 + 0.25 * 0.4 == pytest.approx(0.025)


def test_with_the_true_values_every_n_gives_the_advantage_in_expectation():
    # mdp-bellman 页那棵词表 {a, b}、长度 3 的树，均匀策略：第一个 token 选 a，后面两个 token 按策略枚举
    tree = token_tree()
    V = lambda node: uniform_value(node)  # noqa: E731
    adv = V(tree["a"]) - V(tree)  # A(根, a) = 0.45 − 0.4625
    assert adv == pytest.approx(-0.0125)
    for n in (1, 2, 3):
        est = []
        for x, y in product("ab", repeat=2):
            values = np.array([V(tree), V(tree["a"]), V(tree["a"][x]), 0.0])
            rewards = np.array([0.0, 0.0, tree["a"][x][y]])
            est.append(n_step_advantages(rewards, values, n, 1.0)[0])
        assert np.mean(est) == pytest.approx(adv, abs=1e-12)
    # critic 在第 2 层高估 0.1：n = 2 的期望跟着偏 0.1，n = 1 和 n = 3 不受影响
    est = {n: [] for n in (1, 2, 3)}
    for x, y in product("ab", repeat=2):
        values = np.array([V(tree), V(tree["a"]), V(tree["a"][x]) + 0.1, 0.0])
        rewards = np.array([0.0, 0.0, tree["a"][x][y]])
        for n in est:
            est[n].append(n_step_advantages(rewards, values, n, 1.0)[0])
    assert np.mean(est[1]) == pytest.approx(adv)
    assert np.mean(est[2]) == pytest.approx(adv + 0.1)
    assert np.mean(est[3]) == pytest.approx(adv)


@pytest.mark.parametrize("offset, sigma", [(0.0, 0.0), (1.0, 1.0), (0.3, 1.7), (2.0, 0.4)])
def test_the_chain_bias_and_variance_have_the_closed_forms(offset, sigma):
    for n in range(1, T + 1):
        bias, var = chain_error(n, offset, sigma)
        w = (T - n) / T
        assert bias == pytest.approx(w * offset, abs=1e-12)
        assert var == pytest.approx(n / 4 + w * w * sigma * sigma, abs=1e-12)
    # n = 8 是蒙特卡洛回报：不用 critic，无偏，方差 8/4
    assert chain_error(T, offset, sigma) == pytest.approx((0.0, 2.0), abs=1e-12)


def test_the_figure_numbers_and_the_best_n():
    mse = chain_curves(1.0, 1.0)[2]
    np.testing.assert_allclose(mse, [1.78125, 1.625, 1.53125, 1.5, 1.53125, 1.625, 1.78125, 2.0], atol=1e-12)
    np.testing.assert_allclose(chain_curves(0.0, 0.0)[2], 0.25 * np.arange(1, 9), atol=1e-12)
    assert [best_n(0, 0), best_n(0, 1), best_n(1, 1), best_n(2, 2)] == [1, 1, 4, 7]
    assert chain_curves(2.0, 2.0)[2][6] == pytest.approx(1.875)
    # critic 差时 TD 目标比蒙特卡洛回报还差
    assert chain_curves(2.0, 2.0)[2][0] == pytest.approx(6.375)
    # Δ² + σ² = 3.2 时 n = 5 和 6 的 MSE 都是 1.7，取小的
    assert chain_curves(0.8, 1.6)[2][4:6] == pytest.approx([1.7, 1.7])
    assert best_n(0.8, 1.6) == 5
    assert best_n(1.6, 0.8) == 5


def test_critic_step_moves_v_towards_the_td_target():
    V = np.array([0.5, 2.0, 0.0])
    delta = critic_step(V, 0, 1.0, 1, False, 0.9, 0.1)
    assert delta == pytest.approx(1.0 + 0.9 * 2.0 - 0.5)
    assert V[0] == pytest.approx(0.5 + 0.1 * 2.3)
    # 回合结束时不用 V(s′) 自举
    V = np.array([0.5, 2.0, 0.0])
    assert critic_step(V, 0, 1.0, 1, True, 0.9, 0.1) == pytest.approx(0.5)


def test_td0_with_a_fixed_policy_converges_to_policy_evaluation():
    P, r = gridworld()
    uniform = np.full((16, 4), 0.25)
    exact = policy_evaluation(P, r, uniform, GAMMA)
    V = td0_critic(uniform, 5000, mulberry32(2026), 0.02)
    live = [s for s in range(16) if s not in TERMINAL]
    assert np.abs(V - exact)[live].max() < 0.1
    assert V[START] == pytest.approx(exact[START], abs=0.05)


def test_actor_critic_learns_a_policy_close_to_optimal():
    P, r = gridworld()
    best, _ = value_iteration(P, r, GAMMA)
    uniform = policy_evaluation(P, r, np.full((16, 4), 0.25), GAMMA)
    theta, V = actor_critic(2000, mulberry32(2026))
    learned = policy_evaluation(P, r, np.array([softmax(z) for z in theta]), GAMMA)
    assert uniform[START] == pytest.approx(-0.4136, abs=1e-4)
    assert best[START] == pytest.approx(0.2975, abs=1e-4)
    assert 0.28 < learned[START] <= best[START] + 1e-9
    # critic 跟着 actor 走，评估的是当前的策略
    assert V[START] == pytest.approx(learned[START], abs=0.05)
```

链上的数和 Task 5 的单元测试是同一组（Design decision 4）。和 `ppo_clip_gae.gae` 对照时，`gae` 要 (B, T) 的张量、只含回合里的 $V$，最后一步之后的 $V$ 取 0，所以 `torch_gae` 去掉 `values` 的最后一个。有限长时 GAE 的权重是 $(1-\lambda)\lambda^{n-1}$ 给 $n = 1$ 到 $L - t - 1$，剩下的 $\lambda^{L-t-1}$ 都给到结尾为止的那一个，计划作者在 $\lambda = 0$、0.5、0.95 上对过。token 树上 $A(\text{根}, a) = 0.45 - 0.4625 = -0.0125$（9a 的 mdp-bellman 页的数）。TD(0) 和 actor-critic 的两条只做区间断言：TD(0) 只有加减乘除，种子 2026、5000 个回合、$\eta = 0.02$ 时最大误差是 0.0881，起点差 0.05 以内；actor-critic 用到 `np.exp`，种子 2026、2000 个回合时学到的策略在起点的价值是 0.2907（最优 0.2975、均匀策略 −0.4136），critic 在起点是 0.3108。整个文件在本机约 2 秒。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/rl-basics/test_actor_critic.py -q`
Expected：`ModuleNotFoundError: No module named 'actor_critic'`，`1 error during collection`。

- [ ] **Step 3: 解法**

新建 `solutions/rl-basics/actor_critic.py`：

```python
"""Actor-critic（NumPy）：TD 误差、n 步优势，actor-critic 页那条 8 步的链上 n 步回报的偏差和方差（精确枚举），表格型的 TD(0) critic 和 one-step actor-critic。链和 actor-critic 页的图一样，网格是 mdp_bellman.py 的，随机数是 mulberry32.py。"""

from math import comb

import numpy as np

from mdp_bellman import GAMMA, GOAL, STEP, TRAP, gridworld

T = 8  # 图里的链：s_0 到 s_8（终点），每一步的 reward 以 1/2 的概率是 1、否则是 0，γ = 1
START = 12  # 网格的起点：左下角
TERMINAL = (GOAL, TRAP)


def chain_value(t, T=T):
    """链的真值 V(s_t) = (T − t)/2：还剩 T − t 步，每步 reward 的期望是 1/2。"""
    return 0.5 * (T - t)


def chain_critic(t, offset, sigma, eps, T=T):
    """critic 在 s_t 的估计：V(s_t) + (T − t)/T · (Δ + σε)，Δ 是系统偏差（参数名 offset），离终点越远误差越大，终点是 0。"""
    return chain_value(t, T) + (T - t) / T * (offset + sigma * eps)


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


def pick(p, u):
    """按概率 p 取一个下标，u 是 [0, 1) 里的随机数。"""
    return int(min(np.searchsorted(np.cumsum(p), u, side="right"), len(p) - 1))


def enter_reward():
    """走进每个格子的 reward：终点 +1、陷阱 −1、别的格子 STEP（和 mdp_bellman.gridworld 一样）。"""
    r = np.full(16, STEP)
    r[GOAL], r[TRAP] = 1.0, -1.0
    return r


# @region:main
def td_errors(rewards, values, gamma):
    # rewards: (T,)；values: (T + 1,)，values[T] 是最后一个状态之后的 V，回合结束时是 0
    # @step:1 TD 误差 δ_t = r_t + γV(s_{t+1}) − V(s_t)：V 是真值时，它对 (s_t, a_t) 的条件期望就是优势
    return rewards + gamma * values[1:] - values[:-1]  # @hl:td


def n_step_advantages(rewards, values, n, gamma):
    # @step:2 n 步优势：n 步的 reward 加上 γⁿV(s_{t+n})，再减去 V(s_t)；离结尾不到 n 步时用到结尾为止的回报
    L = len(rewards)
    adv = np.zeros(L)
    for t in range(L):
        k = min(n, L - t)
        ret = sum(gamma**i * rewards[t + i] for i in range(k)) + gamma**k * values[t + k]  # @hl:nstep
        adv[t] = ret - values[t]
    # 💡 n = 1 就是 TD 误差，n ≥ L 是蒙特卡洛回报减 V；GAE 是各个 n 按 (1 − λ)λ^{n−1} 加权的平均
    return adv


def chain_error(n, offset, sigma, T=T):
    # @step:3 链上从 s_0 出发的 n 步回报估 V(s_0)：枚举 n 步 reward 之和 j（二项分布）和 ε = ±1，精确算偏差和方差
    vals, probs = [], []
    for j in range(n + 1):
        for eps in (-1, 1):
            vals.append(j + chain_critic(n, offset, sigma, eps, T))
            probs.append(comb(n, j) / 2**n / 2)
    vals, probs = np.array(vals), np.array(probs)
    mean = probs @ vals
    bias = mean - chain_value(0, T)  # @hl:bias
    var = probs @ (vals - mean) ** 2  # @hl:var
    return bias, var


def critic_step(V, s, r, s2, done, gamma, eta):
    # @step:4 TD(0) 的 critic：朝 TD 目标 r + γV(s′) 走一步；回合结束时 V(s′) 取 0
    delta = r + (0.0 if done else gamma * V[s2]) - V[s]
    V[s] += eta * delta
    return delta


def actor_critic(episodes, rng, eta_actor=0.5, eta_critic=0.2, max_steps=1000):
    # @step:5 表格型的 one-step actor-critic：每走一步，critic 用 TD 误差更新 V，actor 沿 δ∇log π 更新这一格的 logits
    P, _ = gridworld()
    enter = enter_reward()
    theta, V = np.zeros((16, 4)), np.zeros(16)
    for _ in range(episodes):
        s = START
        for _ in range(max_steps):
            if s in TERMINAL:
                break
            p = softmax(theta[s])
            a = pick(p, rng())
            s2 = pick(P[s, a], rng())
            delta = critic_step(V, s, enter[s2], s2, s2 in TERMINAL, GAMMA, eta_critic)
            # ⚠️ 这里没乘 γ^t：严格按折扣目标求梯度时第 t 步要乘 γ^t（Sutton & Barto 13.5 节伪代码里的 I），常见的实现都不乘
            theta[s] += eta_actor * delta * (np.eye(4)[a] - p)
            s = s2
    return theta, V


# @endregion


def td0_critic(pi, episodes, rng, eta):
    """固定策略 pi（16 × 4 的概率）下，从起点跑 episodes 个回合的 TD(0)，返回 V。"""
    P, _ = gridworld()
    enter = enter_reward()
    V = np.zeros(16)
    for _ in range(episodes):
        s = START
        while s not in TERMINAL:
            a = pick(pi[s], rng())
            s2 = pick(P[s, a], rng())
            critic_step(V, s, enter[s2], s2, s2 in TERMINAL, GAMMA, eta)
            s = s2
    return V


def chain_curves(offset, sigma, T=T):
    """n = 1 到 T 的偏差平方、方差和 MSE（图里的三条曲线）。"""
    rows = [chain_error(n, offset, sigma, T) for n in range(1, T + 1)]
    bias2 = np.array([bias**2 for bias, _ in rows])
    var = np.array([v for _, v in rows])
    return bias2, var, bias2 + var


def best_n(offset, sigma, T=T):
    """MSE 最小的 n；几个 n 的 MSE 相差不到 1e-12 时取最小的那个（和 src/lib/actor-critic.ts 的 acBest 一样）。"""
    mse = chain_curves(offset, sigma, T)[2]
    return int(np.flatnonzero(mse <= mse.min() + 1e-12)[0]) + 1
```

`# @region:main` 里是页面上展示的五个函数；链的真值和 critic、softmax、取样、网格的 reward、只跑 critic 的 `td0_critic`、图里的曲线和 `best_n` 在区域外面。`# @hl:` 的四个 key 和 Task 5 的图一样。critic 的系统偏差叫 `offset`（页面上写 $\Delta$），不叫 `b`：9b 的三页里 $b$ 只表示 baseline。

- [ ] **Step 4: 跑测试，确认通过（两种 Python）**

Run: `npm run test:py -- solutions/rl-basics/test_actor_critic.py -q`
Expected：`17 passed`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest solutions/rl-basics/test_actor_critic.py -q`（在仓库根目录跑；没有这个 venv 就跳过，在报告里说）
Expected：`17 passed`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/rl-basics/test_actor_critic.py -q -o addopts=`，看到失败后恢复（先 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`，再 `cp solutions/rl-basics/actor_critic.py .superpowers/sdd/9b-logs/actor_critic.py.bak`，看完 `cp` 回来，再 `cmp` 确认一样）：
1. TD 误差的两个 V 对调：`return rewards + gamma * values[1:] - values[:-1]  # @hl:td` 改成 `return rewards + gamma * values[:-1] - values[1:]  # @hl:td`：`2 failed`。
2. n 步优势少走一步：`k = min(n, L - t)` 改成 `k = min(n - 1, L - t)`：`7 failed`。
3. n 步优势自举时用错了状态（差一位）：`ret = sum(gamma**i * rewards[t + i] for i in range(k)) + gamma**k * values[t + k]  # @hl:nstep` 改成 `ret = sum(gamma**i * rewards[t + i] for i in range(k)) + gamma**k * values[t + k - 1]  # @hl:nstep`：`9 failed`。
4. 偏差对着 V(s_n) 算，而不是 V(s_0)：`bias = mean - chain_value(0, T)  # @hl:bias` 改成 `bias = mean - chain_value(n, T)  # @hl:bias`：`5 failed`。
5. 方差不减期望（算成了二阶矩）：`var = probs @ (vals - mean) ** 2  # @hl:var` 改成 `var = probs @ vals**2  # @hl:var`：`5 failed`。
6. critic 的误差不随剩下的步数变小：`return chain_value(t, T) + (T - t) / T * (offset + sigma * eps)` 改成 `return chain_value(t, T) + (offset + sigma * eps)`：`4 failed`。
7. critic 往反方向更新：`V[s] += eta * delta` 改成 `V[s] -= eta * delta`：`3 failed`。
8. TD 目标忘了折扣：`delta = r + (0.0 if done else gamma * V[s2]) - V[s]` 改成 `delta = r + (0.0 if done else V[s2]) - V[s]`：`3 failed`。
9. 回合结束时还拿 V(s′) 自举：`delta = r + (0.0 if done else gamma * V[s2]) - V[s]` 改成 `delta = r + gamma * V[s2] - V[s]`：`1 failed`。
10. actor 往反方向更新：`theta[s] += eta_actor * delta * (np.eye(4)[a] - p)` 改成 `theta[s] -= eta_actor * delta * (np.eye(4)[a] - p)`：`1 failed`。
11. MSE 一样时取大的 n：`return int(np.flatnonzero(mse <= mse.min() + 1e-12)[0]) + 1` 改成 `return int(np.flatnonzero(mse <= mse.min() + 1e-12)[-1]) + 1`：`1 failed`。

第 2、3 条是 $n$ 步回报差一步，第 4 到 6 条和 Task 5 的第 2、4、3 条是同一类错误，两边的测试都抓得住；第 7 条是 critic 更新的符号写反（Task 5 的图里没有更新）。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/actor-critic.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'rl-basics/actor-critic/';
const TITLE = '「Actor-critic：critic、TD 误差与 n 步回报」那一页';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const LINES = {
  td: 'return rewards + gamma * values[1:] - values[:-1]',
  nstep: 'ret = sum(gamma**i * rewards[t + i] for i in range(k)) + gamma**k * values[t + k]',
  bias: 'bias = mean - chain_value(0, T)',
  var: 'var = probs @ (vals - mean) ** 2',
} as const;
const OFFSET = 'critic 的系统偏差 Δ';
const SIGMA = 'critic 的噪声 σ';
const N = '步数 n';

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

/**
 * D43：按实际渲染的字宽量（viewBox 宽 320）。链上的字、critic 的框、刻度、「最小」和图例不超出 viewBox；
 * 图例每一项的字和下一项的短线之间至少留 4；横轴下的「TD 目标」和「蒙特卡洛」不相碰。
 */
async function expectLabelsFit(fig: Locator) {
  const m = await fig.evaluate((root) => {
    const box = (t: Element) => (t as SVGGraphicsElement).getBBox();
    return [...root.querySelectorAll('.acx__legend text, .acx__tick, .acx__lab, .acx__clab, .acx__slab')].map((t) => ({ label: t.textContent ?? '', x0: box(t).x, x1: box(t).x + box(t).width }));
  });
  expect(m.length).toBeGreaterThan(25);
  for (const x of m) {
    expect(x.x0, `"${x.label}" starts inside`).toBeGreaterThanOrEqual(1);
    expect(x.x1, `"${x.label}" ends inside`).toBeLessThanOrEqual(319);
  }
  const keys = await fig.locator('.acx__legend line').evaluateAll((ls) => ls.map((l) => Number(l.getAttribute('x1'))));
  expect(keys).toHaveLength(3);
  for (const [i, label] of ['偏差平方', '方差'].entries()) {
    const x = m.find((t) => t.label === label)!;
    expect(x.x1 + 4, label).toBeLessThanOrEqual(keys[i + 1]);
  }
  const td = m.find((t) => t.label === 'TD 目标')!;
  const mc = m.find((t) => t.label === '蒙特卡洛')!;
  expect(td.x1, 'the two axis notes do not touch').toBeLessThan(mc.x0 - 4);
}

test('the explorer: the best n is 4 for a critic off by 1, moves to 7 for a bad critic and to 1 for an exact one', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  const box = fig.locator('.acx');
  // 初始：Δ = 1、σ = 1、n = 4
  await expect(box).toHaveAttribute('data-offset', '1.0');
  await expect(box).toHaveAttribute('data-sigma', '1.0');
  await expect(box).toHaveAttribute('data-n', '4');
  await expect(v('mean')).toHaveText('4.500');
  await expect(v('mse')).toHaveText('1.500');
  await expect(v('bias')).toHaveText('0.500');
  await expect(v('bias2')).toHaveText('0.250');
  await expect(v('var')).toHaveText('1.250');
  await expect(v('mse1')).toHaveText('1.781');
  await expect(v('mse8')).toHaveText('2.000');
  await expect(v('best')).toHaveText('4');
  await expect(v('bestmse')).toHaveText('1.500');
  await expect(fig.locator('.acx__clab')).toHaveText('V̂(s₄)');
  await expect(fig.locator('.acx__edge--on')).toHaveCount(4);

  const n = fig.getByRole('slider', { name: N, exact: true });
  await n.focus();
  await n.press('End');
  await expect(n).toHaveAttribute('aria-valuetext', '8');
  await expect(v('mse')).toHaveText('2.000');
  await expect(v('bias')).toHaveText('0.000');
  await expect(fig.locator('.acx__clab')).toHaveText('终点');
  await expect(fig.locator('.acx__edge--on')).toHaveCount(8);
  await n.press('Home');
  await expect(v('mse')).toHaveText('1.781');
  await expect(v('mean')).toHaveText('4.875');

  for (const name of [OFFSET, SIGMA]) {
    const s = fig.getByRole('slider', { name, exact: true });
    await s.focus();
    await s.press('End');
    await expect(s).toHaveAttribute('aria-valuetext', '2.0');
  }
  await expect(box).toHaveAttribute('data-ymax', '8');
  await expect(v('best')).toHaveText('7');
  await expect(v('bestmse')).toHaveText('1.875');
  await expect(v('mse1')).toHaveText('6.375');
  await expect(v('mse8')).toHaveText('2.000');

  for (const name of [OFFSET, SIGMA]) await fig.getByRole('slider', { name, exact: true }).press('Home');
  await expect(box).toHaveAttribute('data-ymax', '2');
  await expect(v('best')).toHaveText('1');
  await expect(v('bestmse')).toHaveText('0.250');
  await expect(v('bias')).toHaveText('0.000');
  expect(errors).toEqual([]);
});

test('each linked line of the code lights its part of the figure and its readout', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  const code = page.locator(CODE);
  for (const key of ['td', 'nstep', 'bias', 'var'] as const) {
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

test('pointing at the chain, a point or a readout row lights the same key and its line of code', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  for (const [target, key] of [
    ['.acx__clab', 'nstep'],
    ['.acx__td circle', 'td'],
    ['.acx__row[data-hl="bias"]', 'bias'],
    ['.acx__row[data-hl="var"]', 'var'],
  ] as const) {
    const fig = await open(page);
    await point(fig.locator(target).first(), mobile);
    await expect(lit, key).toContainText(LINES[key]);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(3);
  }
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/rl-basics/actor_critic.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def td_errors(rewards, values, gamma):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前的 def 和注释
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(4);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「baseline、优势与方差缩减」那一页');
  await expect(page.locator('.article')).toContainText('「PPO 细节：clip、GAE 与 value model」那一页');
});

test('the mean squared error keeps the accent colour and the bias and variance stay grey, in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  const fig = await open(page);
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const accent = await tokenColor(page, '--accent');
  const grey = await tokenColor(page, '--text-2');
  expect(await style(fig.locator('.acx__mse'), 'stroke')).toBe(accent);
  expect(await style(fig.locator('.acx__edge--on').first(), 'stroke')).toBe(accent);
  expect(await style(fig.locator('.acx__critic'), 'stroke')).toBe(accent);
  expect(await style(fig.locator('.acx__bias .acx__curve'), 'stroke')).toBe(grey);
  expect(await style(fig.locator('.acx__var .acx__curve'), 'stroke')).toBe(grey);
  expect(await style(fig.locator('[data-v="mse"]'), 'color')).toBe(accent);
});

test('the figure fits, and every label fits the board, at both ends of the sliders', async ({ page }) => {
  const fig = await open(page);
  await expectFiguresFit(page);
  await expectLabelsFit(fig);
  for (const key of ['Home', 'End']) {
    for (const name of [OFFSET, SIGMA, N]) {
      const s = fig.getByRole('slider', { name, exact: true });
      await s.focus();
      await s.press(key);
    }
    await expectLabelsFit(fig);
  }
  await expectFiguresFit(page);
});

test('ppo-clip-gae, mdp-bellman, td-q-learning and baseline-advantage point here, and four pages are related both ways', async ({ page }) => {
  test.slow();
  await page.goto(URL);
  const others = ['rl-basics/policy-gradient', 'rl-basics/baseline-advantage', 'rl-basics/td-q-learning', 'alignment-rl/ppo-clip-gae'];
  await expect(page.locator('#related a')).toHaveCount(others.length);
  for (const other of others) await expect(page.locator(`#related a[href$="${other}/"]`), other).toHaveCount(1);
  for (const other of others) {
    await page.goto(`${other}/`);
    await expect(page.locator('#related a[href$="rl-basics/actor-critic/"]'), other).toHaveCount(1);
  }
  for (const other of ['alignment-rl/ppo-clip-gae', 'rl-basics/mdp-bellman', 'rl-basics/td-q-learning', 'rl-basics/baseline-advantage']) {
    await page.goto(`${other}/`);
    await expect(page.locator('.article'), other).toContainText(TITLE);
  }
});

test('the rl-basics module lists actor-critic sixth, with code', async ({ page }) => {
  await page.goto('rl-basics/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids).toEqual(['mdp-bellman', 'td-q-learning', 'exploration-bandits', 'policy-gradient', 'baseline-advantage', 'actor-critic']);
  await expect(page.locator('article[data-topic="actor-critic"]')).toContainText('5 道面试题 · 含手撕');
});
```

`[data-hl-on]` 的个数：图里带 key 的一组（链上的一段和 critic 的框、两条曲线之一、n = 1 的小圈）、读数一行、代码一行，每个 key 都是 3。指 `nstep` 时指的是 critic 框里的字 `.acx__clab`：字压在框上，Playwright 指框本身会被字挡住。最后一条测试要开 9 个页面，加了 `test.slow()`（9a 审核后确认的事实）。

- [ ] **Step 7: 跑 E2E，确认失败**

这一步在写页面、改别的页面之前跑（`related` 指向还不存在的页面时，构建会失败）。

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/actor-critic.spec.ts`
Expected：`82 page(s) built`；`16 failed`（页面还不存在）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/rl-basics/actor-critic.mdx`：

```mdx
---
title: Actor-critic：critic、TD 误差与 n 步回报
module: rl-basics
order: 6
summary: 'actor 是策略，critic 是学出来的状态价值。critic 只当 baseline、权重仍用整条回报时是带 baseline 的 REINFORCE；把一步的 reward 加上下一个状态的价值、减去当前状态的价值（TD 误差）当优势，就是 actor-critic。critic 是真值时 TD 误差对这一步的条件期望正好是优势，critic 有误差时只有下一个状态的那部分误差让梯度有偏。n 步回报在 TD 目标和蒙特卡洛回报之间折中，n 越大，critic 的误差进来得越少，reward 的噪声累加得越多，GAE 是各个 n 的加权平均。异步的 actor-critic 让多个并行的 actor 各自采样、异步地更新共享的参数，也有同步的版本。LLM 里 critic 难训，GRPO、RLOO 用组内 baseline，VinePPO 从中间前缀再采样估值'
keyPoints:
  - 'actor 是策略 $\pi_\theta$，critic 是学出来的状态价值 $\hat V$。$\hat V(s_t)$ 只当 baseline、权重仍用整条回报 $R_t$ 时是带 baseline 的 REINFORCE，对策略梯度无偏；拿 $\hat V(s_{t+1})$ 自举、用它评估这一步的动作，才是 actor-critic（Sutton & Barto 第 2 版 §13.5）'
  - 'TD 误差 $\delta_t = r_t + \gamma \hat V(s_{t+1}) - \hat V(s_t)$。$\hat V = V^\pi$ 时 $\mathbb E[\delta_t \mid s_t, a_t] = A^\pi(s_t, a_t)$，是优势的无偏估计。critic 有误差 $e(s) = \hat V(s) - V^\pi(s)$ 时偏差是 $\gamma\,\mathbb E[e(s_{t+1}) \mid s_t, a_t] - e(s_t)$；后一项不随动作变，在梯度里期望是 0，让梯度有偏的只有前一项'
  - 'n 步回报 $\sum_{k<n}\gamma^k r_{t+k} + \gamma^n \hat V(s_{t+n})$：critic 的误差只从 $s_{t+n}$ 进来、乘上 $\gamma^n$，reward 的噪声却累加 $n$ 步。所以 $n$ 越大，critic 带来的偏差和噪声一般越少，reward 带来的方差越多；$n = 1$ 是 TD 目标，走到回合结束是蒙特卡洛回报。GAE 是 $n$ 步优势按 $(1-\lambda)\lambda^{n-1}$ 加权的平均，$\lambda = 0$ 是 TD 误差，$\lambda = 1$ 是 $R_t - \hat V(s_t)$'
  - '`A3C`（1602.01783）在一台机器上开 16 个 CPU 线程，各自和自己的环境交互，每 5 步或回合结束时用 $n$ 步回报算梯度，异步地更新共享的参数；不同的线程同一时刻在不同的状态里，承担了经验回放在 DQN 里稳定训练的作用。`A2C` 是 OpenAI 2017 年博客里的同步版本，等所有 actor 跑完一段再平均更新一次，更能用好 GPU'
  - 'LLM 里 critic 难：reward 多在回答末尾才给，早期的前缀要预测最后能不能做对；value model 和策略一样大，显存和计算翻倍。VinePPO（2410.01679）发现 PPO 的 value network 给同一个状态的几个候选的下一步排序时几乎和随机一样，改成从中间前缀再采样的蒙特卡洛估值；GRPO、RLOO 干脆不要 critic，用组内的回答当 baseline'
stats:
  - { value: "n = 4", label: "本页的图里 critic 的系统偏差和噪声都是 1 时，均方误差最小的 n 步回报（1.5）；一步的 TD 目标是 1.781，蒙特卡洛回报是 2（示意）" }
  - { value: "16 和 5", label: "异步的 actor-critic（1602.01783）在一台机器上用 16 个 actor-learner 线程、不用 GPU，每 5 个动作更新一次（补充材料第 8 节）" }
  - { value: "接近随机", label: "VinePPO（2410.01679）从同一个中间状态采 5 个候选的下一步，PPO 的 value network 挑出真值最高的那一步，大部分训练时间里准确率接近随机水平" }
questions:
  - id: ac-td-advantage
    type: 概念
    q: 为什么 TD 误差可以当优势用？它对什么无偏？critic 不准时偏差是多少，哪一部分会让策略梯度有偏？
    a: |
      **critic 是真值时。** 对环境的 reward 和转移取期望，Bellman 方程给出 $\mathbb E[r_t + \gamma V^\pi(s_{t+1}) \mid s_t, a_t] = Q^\pi(s_t, a_t)$，减去 $V^\pi(s_t)$：

      $$
      \mathbb E[\delta_t \mid s_t, a_t] = A^\pi(s_t, a_t)
      $$

      所以 TD 误差是这一步的优势 $A^\pi(s_t, a_t)$ 的无偏估计，拿它当权重的策略梯度对当前策略下期望回报的梯度 $\nabla J$ 无偏。这是 GAE 论文（1506.02438）的式 10，论文紧接着说，$V$ 不是真值时梯度一般有偏。

      **critic 有误差时。** 记 $e(s) = \hat V(s) - V^\pi(s)$，用 $\hat V$ 算的 TD 误差的条件期望比优势多出

      $$
      \gamma\,\mathbb E[e(s_{t+1}) \mid s_t, a_t] - e(s_t)
      $$

      - $-e(s_t)$ 只和状态有关，不随这一步的动作变。乘上 score 以后期望是 0，等于换了一个 baseline：不带来偏差，只影响方差。
      - $\gamma\,\mathbb E[e(s_{t+1}) \mid s_t, a_t]$ 一般随动作变：critic 高估了某个动作通向的状态，这个动作就被多推一把。偏差来自这一项。
      - 误差在每个状态都是同一个常数 $c$ 时，多出来的是 $(\gamma - 1)c$，和动作无关，梯度不受影响。

      **n 步。** $n$ 步优势里 critic 的误差只剩 $\gamma^n\,\mathbb E[e(s_{t+n}) \mid s_t, a_t] - e(s_t)$，后一项同样不带偏差；走到回合结束时没有前一项，就回到带 baseline 的 REINFORCE，对 $\nabla J$ 无偏。本页的图在一条链上把这件事画了出来。

      **追问：critic 用蒙特卡洛回报训出来，用它的 actor 还有偏吗？** 有。Sutton & Barto 第 2 版 §13.5（作者网站 2020 年修订的版本）说，梯度估计的偏差不是自举本身带来的：只要拿 $\hat V(s_{t+1})$ 构造一步的回报来评估动作，即使 critic 是用蒙特卡洛方法学的，actor 也有偏。2018 年的印刷版这一段写的是「只有通过自举才引入偏差」，并把只当 baseline 用的不算 actor-critic。答题时分开说：critic 只当 baseline 时无偏；拿它评估动作时有偏，偏差多大看 critic 在下一个状态上准不准。
  - id: ac-compare
    type: 对比
    q: 对照本页「图示」一节，比较蒙特卡洛回报减 $\hat V$、TD 误差、$n$ 步优势和 GAE 四种优势估计的偏差和方差。再算一条 3 步的轨迹：reward 是 $(0, 0, 1)$，$\gamma = 1$，critic 给的 $\hat V(s_0), \hat V(s_1), \hat V(s_2)$ 是 0.6、0.3、0.9，第 3 步以后回合结束。求 $t = 0$ 时的 TD 误差、2 步优势、蒙特卡洛回报减 $\hat V$，以及 $\lambda = 0.5$ 的 GAE。
    a: |
      **四种估计。** 图里的链上 critic 的误差随离终点的步数变大，纵轴是从 $s_0$ 出发的回报估 $V(s_0)$ 的均方误差。

      - **蒙特卡洛回报减 $\hat V$**（图里 $n = 8$）：整条回报不用 critic，对 $A^\pi$ 无偏（$\hat V(s_t)$ 只当 baseline）；reward 的噪声全部进来，critic 自己的噪声不大时方差最大。
      - **TD 误差**（$n = 1$）：只用一步的 reward，reward 带来的方差最小，critic 的误差和噪声却全部进来，偏差全看 $\hat V(s_{t+1})$ 准不准。图里 critic 准（$\Delta = \sigma = 0$）时它最好；$\Delta = \sigma = 1$ 时它的均方误差 1.781 还比蒙特卡洛回报的 2 小，$\Delta = \sigma = 2$ 时是 6.375，比蒙特卡洛回报还大。
      - **$n$ 步优势**：在两者之间，critic 的误差乘上 $\gamma^n$，方差累加 $n$ 步。图里 $\Delta = \sigma = 1$ 时 $n = 4$ 最好（1.5），critic 越差，最好的 $n$ 越大。
      - **GAE**：各个 $n$ 步优势按 $(1-\lambda)\lambda^{n-1}$ 加权的平均，用一个连续的 $\lambda$ 代替整数的 $n$，图里没有画。$\lambda = 0$ 是 TD 误差，$\lambda = 1$ 是蒙特卡洛回报减 $\hat V$。

      **3 步的轨迹。** 先算每一步的 TD 误差，$\hat V(s_3) = 0$：

      $$
      \delta_0 = -0.3,\quad \delta_1 = 0.6,\quad \delta_2 = 0.1
      $$

      - TD 误差：$\hat A_0 = \delta_0 = 0 + 0.3 - 0.6 = -0.3$。
      - 2 步优势：$0 + 0 + 0.9 - 0.6 = 0.3$，正好是 $\delta_0 + \delta_1$。
      - 蒙特卡洛回报减 $\hat V$：$1 - 0.6 = 0.4$，是三个 TD 误差之和。
      - GAE（$\lambda = 0.5$）：$\delta_0 + 0.5\,\delta_1 + 0.25\,\delta_2 = 0.025$，也等于 $0.5 \times (-0.3) + 0.25 \times 0.3 + 0.25 \times 0.4$，即三个估计按 $(1-\lambda)$、$(1-\lambda)\lambda$ 和剩下的 $\lambda^2$ 加权。

      这一条回答最后做对了，蒙特卡洛的估计说第一步好；critic 却觉得 $s_1$ 比 $s_0$ 差，TD 误差说第一步不好。哪个更可信取决于 critic：如果 $\hat V(s_1) = 0.3$ 低估了，TD 误差就把一个好的动作当成了坏的。这几个数是本页「手撕」一节的代码算的，测试里也和 `ppo_clip_gae.gae` 对过。
  - id: ac-a3c
    type: 概念
    q: '`A3C` 和 `A2C` 是怎样的结构？并行的 actor 解决了什么问题，为什么 `A3C` 不用经验回放？'
    a: |
      **`A3C`（1602.01783）。** 全称是 asynchronous advantage actor-critic。一个策略 $\pi(a_t \mid s_t; \theta)$ 和一个价值 $V(s_t; \theta_v)$，实际上除输出层以外都共享（策略是一个 softmax 输出，价值是一个线性输出）。在一台机器上开 16 个 CPU 线程，每个线程拷一份参数、和自己的环境交互，走满 5 步或回合结束就算一次梯度：从最后一个状态的 $V$ 自举，倒数第一个状态用一步回报、倒数第二个用两步，依此类推，优势是 $n$ 步回报减 $V(s_t)$。梯度异步地加到共享的参数上，不加锁（论文说是 Hogwild! 式的更新）。目标里还加了策略的熵（系数 0.01），防止过早收敛到确定性的策略。

      **并行解决了什么。** on-policy 采的数据一条接一条，前后高度相关，直接拿来训神经网络不稳定。DQN 用经验回放打乱，但回放的数据是旧参数采的，只能 off-policy 地学（见「TD 学习、Q-learning 与 DQN」那一页）。`A3C` 让多个 actor 同时在不同的状态里探索（不同线程还用不同的探索策略），一次更新的数据来自多个独立的环境，相关性小了，就能稳定地训 on-policy 的方法（SARSA、$n$ 步方法、actor-critic）。论文说训练时间随线程数大致线性地下降，`A3C` 在 Atari 上只用 16 个 CPU 核、一半的训练时间，平均分超过了当时最好的方法。

      **`A2C`。** OpenAI 2017 年的博客：同步、确定性的版本，等每个 actor 跑完自己那一段，再按所有 actor 平均更新一次。博客说大 batch 更能用好 GPU，他们的同步实现比自己的异步实现表现更好，没看到异步带来的噪声有什么好处。这是博客，不是同行评审的论文。

      **到 LLM。** 采样和训练分开、采样并行的结构还在：rollout 在推理引擎上并行地采，训练在另一组卡上做。异步时训练用的数据来自落后几步的策略，又回到了 off-policy 的问题，要用重要性采样修正。
  - id: ac-llm-critic
    type: 开放
    q: LLM 的 RL 里为什么常常不用 critic？GRPO、VinePPO 各用什么代替它？要让 value model 回来，可以怎么做？
    a: |
      **critic 难在哪。** reward 多半只在回答结束时给一次，早期前缀的价值要预测「这道题最后能不能做对」，是一个难的回归问题；value model 通常和策略一样大，从 reward model 或策略初始化，显存和计算都翻倍，初始化本身也带来偏差（`VC-PPO`、`VAPO` 的处理见「PPO 细节：clip、GAE 与 value model」那一页）。本页的图说明 critic 差时 TD 目标的误差比蒙特卡洛回报还大，这时自举反而有害。

      **critic 有多差。** VinePPO（2410.01679，ICML 2025）在数学推理上量过 PPO 的 value network：对期望回报的估计常常很差；从同一个中间状态采 5 个候选的下一步，它挑出真值最高的那一步的准确率在大部分训练时间里接近随机。论文第 7 节在 `DeepSeekMath 7B` 和 MATH 上，把 256 次蒙特卡洛采样的平均当真值，PPO 的 value network 估得准（误差不到 0.05）的比例从很低慢慢升到 65%，VinePPO 一直在 70% 到 90%。

      **代替一：组内 baseline。** GRPO、RLOO 每道题采一组回答，用组里其余回答的 reward 当 baseline，优势是整条回答的 reward 减去它，回答里每个 token 都一样，不需要 critic（见「baseline、优势与方差缩减」那一页）。代价是只有序列级的信用，每道题要采多条。

      **代替二：从中间前缀再采样。** 语言环境可以从任意前缀重新开始：VinePPO 把中间状态对应的前缀重新喂给当前的策略，采 $K$ 条续写，回报的平均当这个前缀的价值，是无偏的蒙特卡洛估值，再用这些估值代替 value network 算每一步的优势。摘要说在 MATH 和 GSM8K 上一直好于 PPO 和其他基线，墙钟时间也更短（摘要写的是 up to 3.0x）。代价是每个中间状态都要多采 $K$ 条。

      **让 value model 回来。** GenAC（2604.10701，4 位作者，v2）认为判别式的 critic 一次性输出一个标量，表达能力有限，规模变大也不稳定地变好；它换成先做链式思考、再给出价值的生成式 critic，并用 In-Context Conditioning 让 critic 跟上当前的 actor。摘要说价值的近似、排序的可靠性和分布外的泛化都更好，下游的 RL 表现好于用价值和不用价值的两类基线（摘要没写模型和数字）。

      **追问：2026 年让 critic 回来的思路还有哪些？** 下面三篇都只看了摘要。2608.16739（3 位作者）提出特权 value function，在不让策略目标有偏的前提下给 critic 注入额外的 token 级信号（摘要没说是什么信息），又提出 `TETHER`，按 value function 的准确度在组相对 baseline 和价值 baseline 之间插值；两者都稳定地好于标准的价值 baseline，和只减均值的 GRPO 相当或更好。这正是「baseline 可以用 actor 看不到的信息」的用法。2610.16794（`TPPO`，9 位作者）发现相邻前缀的价值在 log-odds 上是加性更新，把价值写成各位置标量输出的累加、只用最终结果监督，数学推理的综合分比 PPO 高 7.0 分（`Qwen3-4B-Base`）和 8.4 分（`Qwen3-8B-Base`）。2609.37825（`πPPO`，8 位作者）把同一道题已验证的成功和失败回答当作对比证据交给 critic 判断中间步骤，策略优化和部署接口不变，换成小得多的 critic 也有效。

      **追问：VinePPO 的蒙特卡洛估值太贵，怎么省？** ProbePO（2610.24515，5 位作者，NeurIPS 2026 的 workshop 论文，只看了摘要）只在少数中间状态上估值：用不依赖 reward 的不确定性分数挑出部分解，在有上限的续写预算下估期望的 verifier reward。它重新分配、不替换 GRPO 的轨迹级优势，保持每条轨迹的平均 token 级优势不变，续写只用来测量、不进训练数据。在 1.5B 到 7B 的三个 `DeepSeekMath` 和 `Qwen` 系列模型上，18 组「模型 × benchmark」里有 16 组准确率最高；在 `DeepSeekMath-7B` 上和密集探针的 VinePPO 比，六个 benchmark 都更高，端到端的训练时间省了 76%。
  - id: ac-code
    type: 手撕
    q: 用 NumPy 写 TD 误差、$n$ 步优势、本页那条链上 $n$ 步回报的精确偏差和方差、TD(0) 的 critic 更新和表格型的 one-step actor-critic。怎么测它们写对了？
    a: |
      实现见本页「手撕」一节的 `actor_critic.py`，要点：

      - **TD 误差**：values 比 rewards 多一个，最后一个是回合结束以后的 $V = 0$，一行向量运算。
      - **$n$ 步优势**：每个 $t$ 走 $\min(n, L - t)$ 步（$L$ 是轨迹长度），把这几步折扣的 reward 加上折扣后的最后一个状态的 $V$，再减 $V(s_t)$；离结尾不到 $n$ 步时自动变成蒙特卡洛回报减 $V$。
      - **链上的偏差和方差**：前 $n$ 步 reward 之和是二项分布，critic 的噪声取 $\pm 1$，一共 $2(n + 1)$ 种情况，按概率加权求期望和方差。
      - **critic 和 actor**：critic 朝 TD 目标走一步，回合结束时不自举；actor 在这一格的 logits 上加 $\eta\,\delta$ 乘上 one-hot 减 $\pi$，$\delta$ 用 critic 更新前的 $V$ 算。

      **测试要查的。** $\lambda = 0$ 的 `ppo_clip_gae.gae` 等于 TD 误差，也等于 1 步优势；$n$ 走到结尾（以及更大）等于蒙特卡洛回报减 $V$，也等于 $\lambda = 1$ 的 GAE；GAE 等于 $n$ 步优势按 $(1-\lambda)\lambda^{n-1}$ 加权、剩下的权重给到结尾为止的那一项；在「MDP、回报与 Bellman 方程」那一页的 token 树上，$V$ 是真值时 1、2、3 步优势的期望都等于优势（穷举），critic 在第 2 层高估 0.1 时只有 2 步的跟着偏 0.1；链上偏差和方差的闭式、图里的数和均方误差最小的 $n$（打平时取小的）；本页对比题的 3 步轨迹；critic 的一步更新；均匀策略下 TD(0) 收敛到 `mdp_bellman.policy_evaluation` 的解（固定种子、5000 个回合，误差小于 0.1）；actor-critic 用同一个种子跑 2000 个回合后，学到的策略在起点的价值超过 0.28（最优是 0.2975，均匀策略是 −0.4136）。
related: [policy-gradient, baseline-advantage, td-q-learning, ppo-clip-gae]
papers:
  - { title: "Actor-Critic Algorithms", url: "https://proceedings.neurips.cc/paper_files/paper/1999/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html", year: 1999 }
  - { title: "Policy Gradient Methods for Reinforcement Learning with Function Approximation", url: "https://proceedings.neurips.cc/paper_files/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html", year: 1999 }
  - { title: "High-Dimensional Continuous Control Using Generalized Advantage Estimation", arxiv: "1506.02438", year: 2015 }
  - { title: "Continuous control with deep reinforcement learning", arxiv: "1509.02971", year: 2015 }
  - { title: "Asynchronous Methods for Deep Reinforcement Learning", arxiv: "1602.01783", year: 2016 }
  - { title: "OpenAI Baselines: ACKTR & A2C", url: "https://openai.com/index/openai-baselines-acktr-a2c/", year: 2017 }
  - { title: "Reinforcement Learning: An Introduction (2nd edition)", url: "http://incompleteideas.net/book/the-book-2nd.html", year: 2018 }
  - { title: "VinePPO: Refining Credit Assignment in RL Training of LLMs", arxiv: "2410.01679", year: 2024 }
  - { title: "Bringing Value Models Back: Generative Critics for Value Modeling in LLM Reinforcement Learning", arxiv: "2604.10701", year: 2026 }
  - { title: "Le Critique: Privileged Value Functions for LLM Reinforcement Learning", arxiv: "2608.16739", year: 2026 }
  - { title: "Privy to the Foil: Recasting Value Estimation with a Self-Privileged Critic for RLVR", arxiv: "2609.37825", year: 2026 }
  - { title: "TPPO: Tracking-Value PPO For Language Model Reasoning", arxiv: "2610.16794", year: 2026 }
  - { title: "ProbePO: Sparse Probes, Redistributed Credit for Critic-Free LLM Reinforcement Learning", arxiv: "2610.24515", year: 2026 }
reviewed: false
updated: 2026-12-17
---
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import ActorCriticExplorer from '@/components/viz/ActorCriticExplorer';

## 直觉

「baseline、优势与方差缩减」那一页拿状态价值当 baseline，权重是 $R_t - V(s_t)$。$R_t$ 仍是从这一步到回合结束的整条回报，要等回合结束才知道，而且后面每一步的随机性都在里面，噪声大。

actor-critic 更进一步：critic 不只当 baseline，还替 actor 评估这一步的动作。走了一步、拿到 reward $r_t$、到了 $s_{t+1}$，就用 $r_t + \gamma \hat V(s_{t+1})$ 代替 $R_t$，权重变成 TD 误差。后面的随机性交给 critic 的估计，方差小了；代价是 critic 不准时估计有偏。在一步和整条之间，还可以走 $n$ 步再自举。

LLM 里 PPO 的 value model 就是 critic，GAE 是把各个 $n$ 混在一起的优势估计；GRPO、RLOO 不要 critic，回到了带 baseline 的 REINFORCE。

<mark>actor-critic 用 critic 的 TD 误差当优势：critic 准时它是优势的无偏估计、方差小，critic 不准时有偏。n 步回报在偏差和方差之间折中，critic 越差，越该多走几步再自举。</mark>

## 图示

<ActorCriticExplorer client:visible />

一条 8 步的链，每一步的 reward 以 1/2 的概率是 1，所以 $V(s_t) = (8 - t)/2$。critic 的误差离终点越远越大，是 $\frac{8-t}{8}(\Delta + \sigma\varepsilon)$：$\Delta$ 是系统偏差，$\varepsilon$ 以 1/2 的概率取 $\pm 1$。从 $s_0$ 出发，走 $n$ 步再用 $\hat V(s_n)$ 自举，看这个回报估 $V(s_0)$ 的偏差平方、方差和均方误差随 $n$ 怎么变。拖 $\Delta$ 和 $\sigma$：critic 准时 $n = 1$ 最好，critic 越差，均方误差最小的 $n$ 越往右。链和 critic 是编的，读数按公式精确算出，示意。电脑上把鼠标移到曲线、链或读数上（手机上点一下），「手撕」里对应的一行一起高亮。

## 推导

**TD 误差和优势。** $\gamma$ 是折扣，$r_t$ 是第 $t$ 步的 reward。用 critic 的估计 $\hat V$ 算的 TD 误差是

$$
\delta_t = r_t + \gamma \hat V(s_{t+1}) - \hat V(s_t)
$$

$\hat V = V^\pi$ 时，按 Bellman 方程 $\mathbb E[r_t + \gamma V^\pi(s_{t+1}) \mid s_t, a_t] = Q^\pi(s_t, a_t)$，所以 $\mathbb E[\delta_t \mid s_t, a_t] = A^\pi(s_t, a_t)$：TD 误差是这一步优势的无偏估计，拿它代替 $R_t - V(s_t)$，策略梯度对 $\nabla J$ 仍然无偏。$\hat V$ 有误差 $e(s) = \hat V(s) - V^\pi(s)$ 时，条件期望多出 $\gamma\,\mathbb E[e(s_{t+1}) \mid s_t, a_t] - e(s_t)$。后一项不随动作变，在梯度里期望是 0；前一项随动作变，是偏差的来源。

**n 步回报。** 记从第 $t$ 步起的 $n$ 步回报为

$$
R_t^{(n)} = \textstyle\sum_{k<n} \gamma^k r_{t+k} + \gamma^n \hat V(s_{t+n})
$$

离结尾不到 $n$ 步时只加到结尾（$\hat V$ 在回合结束以后是 0），$R_t^{(n)}$ 就是蒙特卡洛回报 $R_t$。它的期望里 critic 的误差只剩 $\gamma^n\,\mathbb E[e(s_{t+n})]$，Sutton & Barto 第 2 版式 7.3 把这叫作误差缩减性质：$n$ 步回报的期望离 $V^\pi$ 的最大误差不超过 $\hat V$ 的最大误差乘 $\gamma^n$。方差则相反，reward 的随机性累加了 $n$ 步。

图里的链上 $\gamma = 1$，每步 reward 的方差是 1/4，误差 $\frac{8-n}{8}(\Delta + \sigma\varepsilon)$ 和 reward 独立，所以从 $s_0$ 出发的偏差是 $\frac{8-n}{8}\Delta$，均方误差是

$$
\frac{n}{4} + \left(\frac{8-n}{8}\right)^2 (\Delta^2 + \sigma^2)
$$

把 $n$ 当成连续的，它最小在 $n = 8\left(1 - \frac{1}{\Delta^2 + \sigma^2}\right)$：$\Delta^2 + \sigma^2 \le 1$ 时 $n = 1$ 最好，$\Delta = \sigma = 1$ 时是 4，$\Delta = \sigma = 2$ 时是 7。critic 越差，越该多走几步。

**GAE。** 与其挑一个 $n$，不如把各个 $n$ 步优势 $\hat A_t^{(n)} = R_t^{(n)} - \hat V(s_t)$ 按 $(1-\lambda)\lambda^{n-1}$ 加权平均，这就是 GAE（1506.02438），它正好等于 TD 误差按 $(\gamma\lambda)^l$ 加权求和：

$$
\hat A_t^{\text{GAE}} = \textstyle\sum_{l \ge 0} (\gamma\lambda)^l \delta_{t+l}
$$

$\lambda = 0$ 是 TD 误差，$\lambda = 1$ 是蒙特卡洛回报减 $\hat V$。递推的写法和 LLM 里的取值见「PPO 细节：clip、GAE 与 value model」那一页，TD(λ) 的来历见「TD 学习、Q-learning 与 DQN」那一页。

**critic 怎么训。** 最常见的是朝 TD 目标回归：$\hat V(s_t) \leftarrow \hat V(s_t) + \eta\,\delta_t$（表格型），或者对 $(\hat V(s_t) - \text{目标})^2$ 求梯度、目标当常数，目标也可以换成 $n$ 步回报或 λ-回报（`A3C` 用 $n$ 步回报，PPO 用 λ-回报）。Konda & Tsitsiklis（1999）分析的 actor-critic 用两个时间尺度：critic 是线性的 TD 学习、步长更大，actor 更新得更慢，他们指出 critic 的特征应当张成由 actor 的参数化决定的那个子空间。Sutton 等（1999）同时证明了，用满足这类条件的近似价值函数，仍然能从经验得到梯度的无偏估计。

**actor 怎么更新。** 每走一步，$\theta \leftarrow \theta + \eta\,\delta_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)$，$\delta_t$ 当常数，不对 critic 求导。严格按折扣的目标求梯度，第 $t$ 步还要乘 $\gamma^t$（Sutton & Barto 第 2 版 §13.5 伪代码里的 $I$），常见的实现都不乘。确定性的 actor-critic（`DDPG`，1509.02971）用于连续动作：actor 直接输出动作，critic 学 $Q$，靠经验回放和目标网络 off-policy 地训练，和 LLM 关系不大。

## 手撕

NumPy：`td_errors` 和 `n_step_advantages` 是两种优势估计，`chain_error` 按 reward 之和与 critic 的噪声枚举，精确算本页那条链上 $n$ 步回报的偏差和方差，`critic_step` 是 TD(0) 的一步更新，`actor_critic` 在「MDP、回报与 Bellman 方程」那一页的 4 × 4 网格上跑表格型的 one-step actor-critic，随机数用 `mulberry32`。只跑 critic 的 `td0_critic`、图里的三条曲线 `chain_curves` 和均方误差最小的 `best_n` 也在 `actor_critic.py` 里，本页「手撕」一节没有列出。测试拿 `ppo_clip_gae.gae` 对照 $\lambda = 0$、$\lambda = 1$ 和一般的 $\lambda$，在 token 树上穷举 $n$ 步优势的期望，检查链上的闭式和图里的数，TD(0) 收敛到 `mdp_bellman.policy_evaluation` 的解，actor-critic 学到接近最优的策略。

<AnnotatedCode src="rl-basics/actor_critic.py" region="main" />
```

`summary`、`stats` 是纯文本（D49），里面不写 `A2C`、`A3C`（没登记的缩写只能放进反引号，纯文本里放不了），写成「异步的 actor-critic」；其余地方的 `A2C`、`A3C`、`DDPG`、`VC-PPO`、`VAPO`、`TETHER`、`TPPO`、`πPPO` 和模型名都在反引号里，`ac-a3c` 的题干以反引号开头，所以整行加了单引号（YAML 的普通标量不能以反引号开头）。`stats` 第一条是本页的图算出来的，标「示意」。均方误差在正文里写中文（`MSE` 没登记），图里也写「均方误差」。2026 年 6 月以后的 2608.16739、2609.37825、2610.16794、2610.24515 只出现在 `ac-llm-critic` 的两段「**追问…**」里，写了「只看了摘要」、作者数和摘要的限定（2608.16739 的摘要没说特权信息是什么；2610.24515 是 workshop 论文）。2604.10701（GenAC）在窗口前，进正文。critic 的系统偏差写 $\Delta$，噪声 $\sigma$、$\varepsilon$；$\delta_t$ 只表示 TD 误差，回报 $R_t$、$n$ 步回报 $R_t^{(n)}$，优势的估计 $\hat A_t$，步长 $\eta$（9b 的记号，见「9b 决定」）。

- [ ] **Step 9: 已有页面的指向和 `related`**

`src/content/topics/alignment-rl/ppo-clip-gae.mdx`，「直觉」第二段的末尾：

原文：

```markdown
再用 GAE 把每一步的估计误差加权求和成优势。
```

改成：

```markdown
再用 GAE 把每一步的估计误差加权求和成优势。这就是 actor-critic，见「Actor-critic：critic、TD 误差与 n 步回报」那一页。
```

`src/content/topics/alignment-rl/ppo-clip-gae.mdx`：

原文：

```yaml
related: [ppo-dpo-grpo, rlvr, kl-estimators, entropy-collapse]
```

改成：

```yaml
related: [ppo-dpo-grpo, rlvr, kl-estimators, entropy-collapse, actor-critic]
```

`src/content/topics/rl-basics/mdp-bellman.mdx`，`mdp-pi-vi` 的答案里「**LLM 里。**」那一条的最后一句（9a 页面，执行前要复核）：

原文：

```markdown
PPO 的 value model 就是在做近似的评估，见「PPO 细节：clip、GAE 与 value model」那一页。
```

改成：

```markdown
PPO 的 value model 就是在做近似的评估，见「PPO 细节：clip、GAE 与 value model」那一页。critic 怎么用 TD 误差给 actor 估优势，见「Actor-critic：critic、TD 误差与 n 步回报」那一页。
```

`src/content/topics/rl-basics/td-q-learning.mdx`，`tdq-dqn-llm` 的答案里「**LLM 里为什么以策略梯度为主。**」下面的第三条的最后一句（9a 页面，执行前要复核）：

原文：

```markdown
value-based 的方法要先学出一个准的 Q，才有好的策略。
```

改成：

```markdown
value-based 的方法要先学出一个准的 Q，才有好的策略。PPO 也学一个价值函数，但只拿它当 critic 给策略梯度估优势，见「Actor-critic：critic、TD 误差与 n 步回报」那一页。
```

`src/content/topics/rl-basics/td-q-learning.mdx`，`related` 的块（9a 页面，执行前要复核）：

原文：

```yaml
  - mdp-bellman
```

改成：

```yaml
  - mdp-bellman
  - actor-critic
```

`tests/e2e/td-q-learning.spec.ts`，数 `#related a` 的一行（9a 的 spec，执行前要复核）：

原文：

```ts
  await expect(page.locator('#related a')).toHaveCount(1);
```

改成：

```ts
  await expect(page.locator('#related a')).toHaveCount(2);
  await expect(page.locator('#related a[href$="rl-basics/actor-critic/"]')).toHaveCount(1);
```

`tests/e2e/td-q-learning.spec.ts`，同一条测试的名字（9a 的 spec，执行前要复核）：

原文：

```ts
test('the glossary sends TD, DQN and SARSA here; ppo-clip-gae and mdp-bellman point here, and mdp-bellman is related both ways', async ({ page }) => {
```

改成：

```ts
test('the glossary sends TD, DQN and SARSA here; ppo-clip-gae and mdp-bellman point here, mdp-bellman is related both ways, and actor-critic is related', async ({ page }) => {
```

`src/content/topics/rl-basics/policy-gradient.mdx`，Task 2 的页面：

原文：

```yaml
related: [mdp-bellman, baseline-advantage, loss-aggregation]
```

改成：

```yaml
related: [mdp-bellman, baseline-advantage, actor-critic, loss-aggregation]
```

`tests/e2e/policy-gradient.spec.ts`，Task 2 的 spec 数 `#related a` 的清单：

原文：

```ts
  const others = ['rl-basics/mdp-bellman', 'rl-basics/baseline-advantage', 'alignment-rl/loss-aggregation'];
```

改成：

```ts
  const others = ['rl-basics/mdp-bellman', 'rl-basics/baseline-advantage', 'rl-basics/actor-critic', 'alignment-rl/loss-aggregation'];
```

`tests/e2e/policy-gradient.spec.ts`，同一条测试的名字（Task 4 加 baseline-advantage 时没改名字，这里一起补上）：

原文：

```ts
test('the glossary sends REINFORCE here; ppo-dpo-grpo, loss-aggregation and latent-reasoning point here, and mdp-bellman and loss-aggregation are related both ways', async ({ page }) => {
```

改成：

```ts
test('the glossary sends REINFORCE here; ppo-dpo-grpo, loss-aggregation and latent-reasoning point here, and mdp-bellman, baseline-advantage, actor-critic and loss-aggregation are related both ways', async ({ page }) => {
```

`src/content/topics/rl-basics/baseline-advantage.mdx`，Task 4 的页面，「推导」里「**优势。**」那一段：

原文：

```markdown
学 $V$ 的那个模型叫 critic，见「PPO 细节：clip、GAE 与 value model」那一页。
```

改成：

```markdown
学 $V$ 的那个模型叫 critic，再拿它自举就是 actor-critic，见「Actor-critic：critic、TD 误差与 n 步回报」那一页。PPO 的 value model 见「PPO 细节：clip、GAE 与 value model」那一页。
```

`src/content/topics/rl-basics/baseline-advantage.mdx`：

原文：

```yaml
related: [policy-gradient, rlhf-rlaif]
```

改成：

```yaml
related: [policy-gradient, actor-critic, rlhf-rlaif]
```

`tests/e2e/baseline-advantage.spec.ts`，Task 4 的 spec 数 `#related a` 的清单：

原文：

```ts
  const others = ['rl-basics/policy-gradient', 'alignment-rl/rlhf-rlaif'];
```

改成：

```ts
  const others = ['rl-basics/policy-gradient', 'rl-basics/actor-critic', 'alignment-rl/rlhf-rlaif'];
```

`tests/e2e/baseline-advantage.spec.ts`，同一条测试的名字：

原文：

```ts
test('grpo-variants, rlhf-rlaif and policy-gradient point here, and policy-gradient and rlhf-rlaif are related both ways', async ({ page }) => {
```

改成：

```ts
test('grpo-variants, rlhf-rlaif and policy-gradient point here, and policy-gradient, actor-critic and rlhf-rlaif are related both ways', async ({ page }) => {
```

ppo-clip-gae、mdp-bellman、td-q-learning 都不改 `reviewed`、`updated`（都是 `reviewed: false`）。mdp-bellman 的 `related` 不加 actor-critic（Task 2 已经加了 policy-gradient，frontier D 节没列）。ppo-clip-gae 的 `related` 从 4 个到 5 个，9a 留给这里的位置。

- [ ] **Step 10: README**

`README.md`，联动 key 的清单（接在 Task 4 加的 baseline-advantage 后面）：

原文：

```markdown
；mlp-backprop 的计算图节点
```

改成：

```markdown
；actor-critic 的 `td`（n = 1 处的小圈、TD 目标那一行读数和 `actor_critic.py` 里 `td_errors` 的 return）、`nstep`（链上主色的一段和 critic 的框、当前 n 那一行读数和 `n_step_advantages` 里算 n 步回报的一行）、`bias`（偏差平方的曲线、第 2 行读数和 `chain_error` 里算偏差的一行）、`var`（方差的曲线、第 3 行读数和 `chain_error` 里算方差的一行）；mlp-backprop 的计算图节点
```

`README.md`，现有的解法（接在 Task 4 加的 `baseline_advantage.py` 后面）：

原文：

```markdown
、`coding/mlp_backprop.py`（NumPy
```

改成：

```markdown
、`rl-basics/actor_critic.py`（TD 误差、n 步优势、actor-critic 页那条 8 步的链上 n 步回报的精确偏差和方差、TD(0) 的 critic 更新和 4 × 4 网格上表格型的 one-step actor-critic，NumPy，从 `mdp_bellman` 导入网格；测试拿 `ppo_clip_gae.gae`（torch）对照 λ = 0 等于 TD 误差和 1 步优势、λ = 1 等于蒙特卡洛回报减 V、一般的 λ 等于 n 步优势按 (1 − λ)λ^(n−1) 加权，在 mdp-bellman 的 token 树上穷举 V 是真值时 1、2、3 步优势的期望都等于优势、critic 高估第 2 层时只有 2 步的跟着偏，检查链上偏差 (8 − n)/8 · Δ 和方差 n/4 + ((8 − n)/8)²σ² 的闭式、图里的数和均方误差最小的 n（打平时取小的）、对比题的 3 步轨迹、critic 的一步更新，均匀策略下 TD(0) 用 `mulberry32` 固定种子跑 5000 个回合收敛到 `policy_evaluation` 的解，actor-critic 用同一个种子跑 2000 个回合后起点的价值超过 0.28）、`coding/mlp_backprop.py`（NumPy
```

- [ ] **Step 11: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/actor-critic.spec.ts tests/e2e/td-q-learning.spec.ts tests/e2e/policy-gradient.spec.ts tests/e2e/baseline-advantage.spec.ts tests/e2e/mdp-bellman.spec.ts tests/e2e/ppo-clip-gae.spec.ts`
Expected：`83 page(s) built`；`92 passed`。

- [ ] **Step 12: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  105 passed (105)`、`Tests  861 passed (861)`；pytest `643 passed`；`83 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（在仓库根目录跑；没有这个 venv 就跳过）
Expected：`643 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1145 passed`、`11 skipped`（本页的 spec 8 × 2 个，`samples.spec.ts` 按页面数多 2 个；改过的三个 spec 只改了断言，个数不变）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 113、对比 68、计算 62、开放 70、手撕 57，共 370 题。首页「RL 基础」的卡片是「6 个知识点 · 33 题」，「手撕代码」是「63 个知识点 · 62 题」。

Run: `command grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文" src/content/topics/rl-basics solutions/rl-basics`
Expected：没有输出。

Run: `command grep -nwE "PG|VPG|IS|MC|ESS|NPG|TRPO|LOO|SC|CV|SNR|PI|VI|AC|BC" src/content/topics/rl-basics/actor-critic.mdx | command grep -v "{ title:"`
Expected：没有输出。

`A2C`、`A3C` 只出现在反引号里（去掉反引号里的内容和 `papers` 的行以后一处都没有）：

```bash
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^  - \{ title:.*$","",s); s=re.sub(r"`[^`\n]*`","C",s); [print(i+1,l[:100]) for i,l in enumerate(s.split("\n")) if re.search(r"(?<![A-Za-z0-9])A[23]C(?![A-Za-z0-9])",l)]' src/content/topics/rl-basics/actor-critic.mdx
```

Expected：没有输出。

Run: `command grep -n "#" solutions/rl-basics/actor_critic.py | sed 's/^\([0-9]*:\)[^#]*#/\1#/' | command grep -wE "PG|VPG|IS|MC|ESS|NPG|TRPO|LOO|SC|CV|SNR|PI|VI|A2C|A3C|AC|BC"`
Expected：没有输出。

本页按 id 引用的论文都在 `papers` 里、`papers` 按 id 排好序，2026 年 6 月以后的 id 只出现在答案里，每句话最多一个全角冒号；改过的四个页面也过一遍冒号检查（加的句子里有页面标题，标题自带一个冒号）：

```bash
f=src/content/topics/rl-basics/actor-critic.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
for g in "$f" src/content/topics/alignment-rl/ppo-clip-gae.mdx src/content/topics/rl-basics/mdp-bellman.mdx src/content/topics/rl-basics/td-q-learning.mdx src/content/topics/rl-basics/baseline-advantage.mdx; do python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"\$\$[\s\S]*?\$\$"," ",s); s=re.sub(r"\$[^$\n]*\$","X",s); s=re.sub(r"`[^`\n]*`","C",s); [print(sys.argv[1], t.strip()[:120]) for l in s.split("\n") for t in re.split(r"(?<=[。！？])",l) if t.count("：")>1]' "$g"; done
```

Expected：`actor-critic.mdx [] [] True`、`[]`，冒号检查没有输出。`papers` 里的四条 `url`（Konda 和 Tsitsiklis 1999、Sutton 等 1999 的 NeurIPS 页面，OpenAI 2017 的 `A2C` 博客，Sutton 和 Barto 2018 的书）和 arXiv 的条目一起按年份排（1999 年的两条在最前，2017、2018 年的两条在 1602.01783 和 2410.01679 之间），不参与 id 的排序检查。

- [ ] **Step 13: 量表格、公式和代码块**

起预览：`npx astro preview --port 4399 --host 127.0.0.1`（后台跑，记下 PID）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s node .superpowers/sdd/tools/measure.mjs rl-basics/actor-critic/; done`
Expected：两种配色都是 `[1280 …] tables=[] displays=7 cut=0 minDisplaySlack=475 pageOverflow=0` 和 `[390 …] pageOverflow=0 scrollingDisplays=0`（本页没有表格）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs rl-basics/actor-critic/`
Expected：`[1280] … scrollingPre=[] scrollingAc=[]`；390 下 `scrollingAc=[{"i":0,"over":323}]`（手撕代码在自己的框里横向滚动）。

改过的页面也量一遍（只加了一句话或 `related`，和改之前一样）：

Run: `for p in alignment-rl/ppo-clip-gae/ rl-basics/mdp-bellman/ rl-basics/td-q-learning/ rl-basics/baseline-advantage/ rl-basics/policy-gradient/; do ORIGIN=http://127.0.0.1:4399/ SCHEME=light node .superpowers/sdd/tools/measure.mjs $p; ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs $p; done`
Expected：都是 `tables=[]`、`cut=0`、`pageOverflow=0`。ppo-clip-gae `displays=4 minDisplaySlack=358`，390 下 `scrollingDisplays=2`（`J^{CLIP}` 那行超出 52、两种情况那行超出 19，改之前就在自己的框里滚动），`pre-scroll` 1280 下 `scrollingAc=[{"i":0,"over":136}]`（改之前就有，9a 量过）；mdp-bellman `displays=7 minDisplaySlack=426`；td-q-learning `displays=6 minDisplaySlack=416`；baseline-advantage `displays=7 minDisplaySlack=412`；policy-gradient `displays=8 minDisplaySlack=410`。后四页 390 下都是 `scrollingDisplays=0`，1280 下 `scrollingAc=[]`。

量完按 PID 停掉预览，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 14: 人工看一遍**

1280 和 390、浅色和深色各看一遍：链上前 n 段是主色，critic 的框跟着 n 走，n = 8 时写「终点」；下面三条曲线里均方误差是主色的粗线，偏差平方从左往右降到 0，方差从左往右升到 2；标着「最小」的空心圈在 Δ = σ = 1 时落在 n = 4，拖到 Δ = σ = 2 时移到 n = 7、纵轴换成 0 到 8，拖到 0、0 时移到 n = 1、纵轴回到 0 到 2；n = 1 的灰色小圈和横轴下的「TD 目标」、右边的「蒙特卡洛」不相碰。390 下读数会折行，图按 viewBox 缩放。正文和答案的公式在 390 下都不横向滚动。ppo-clip-gae、mdp-bellman、td-q-learning、baseline-advantage 加的那句话读起来通顺。

- [ ] **Step 15: 提交**

```bash
git add solutions/rl-basics/actor_critic.py solutions/rl-basics/test_actor_critic.py src/content/topics/rl-basics/actor-critic.mdx tests/e2e/actor-critic.spec.ts src/content/topics/alignment-rl/ppo-clip-gae.mdx src/content/topics/rl-basics/mdp-bellman.mdx src/content/topics/rl-basics/td-q-learning.mdx tests/e2e/td-q-learning.spec.ts src/content/topics/rl-basics/policy-gradient.mdx tests/e2e/policy-gradient.spec.ts src/content/topics/rl-basics/baseline-advantage.mdx tests/e2e/baseline-advantage.spec.ts README.md
git commit -m "feat: actor-critic topic, the sixth page of the rl-basics module, with the TD error as an estimate of the advantage that is unbiased when the critic is the true value and the part of a critic error that biases the policy gradient (only the next state's, since the current state's acts as a baseline), the n-step return between the TD target and the Monte Carlo return with its bias and variance (the best n on the figure at 1 for an exact critic, 4 at a critic off by 1 and 7 at a critic off by 2), GAE as the λ-weighted average of the n-step advantages, how the critic is trained and the two time scales, the asynchronous and synchronous parallel actors, why LLM RL often drops the critic and what replaces it (group baselines, Monte Carlo values from re-sampled prefixes, generative critics), and the TD error, the n-step advantage, the exact bias and variance on the chain, the TD(0) critic and a tabular one-step actor-critic on the gridworld in NumPy with the mulberry32 twin, tested against ppo_clip_gae.gae and mdp_bellman.policy_evaluation, tests and E2E; ppo-clip-gae, mdp-bellman, td-q-learning and baseline-advantage point here; related policy-gradient, baseline-advantage, td-q-learning and ppo-clip-gae both ways"
```

---

## 依赖已有页面的原文

下面 19 条原文在 9b 开始以前就在仓库里，一共用了 25 次：
- 3 条是前几批的计划写的 README 共享位置，各用 3 次：图组件清单（Task 1、3、5）、联动 key 清单、现有的解法（Task 2、4、6）。
- 1 条是 `src/data/glossary.ts` 词条列表的末尾（`],` 和下一行的 `ignore`，两行合起来才唯一），用 1 次（Task 2）。
- 8 条在第 2 批、第 3 批的页面上，各用 1 次：ppo-dpo-grpo 的一句、loss-aggregation 的一句和 `related`、latent-reasoning 的一句（Task 2），grpo-variants 的一句、rlhf-rlaif 的一句和 `related`（Task 4），ppo-clip-gae 的一句和 `related`（Task 6）。
- 7 条在 9a 的页面和 spec 上，各用 1 次（**9a 页面，执行前要复核**）：mdp-bellman 的 `related` 最后一项（Task 2）和「**LLM 里。**」那一条的最后一句，td-q-learning 的一句和 `related`，`td-q-learning.spec.ts` 的 `#related a` 计数和测试名（Task 6）。9a 的页面上只锚 `related` 的一行、spec 的一行和短句。
- 9a 改过的 README 清单只当插入的位置用（清单里最后一条的前面），不锚 9a 写的条目。

计划作者在 `d7edfd7`（9a 合进 `main` 以后）上逐条确认过，每条都恰好出现一次。同一条原文用了几次的（README 的三条），每次插入以后原文还是恰好一次、位置不变，后面的任务照样对得上。

分支在 9b 开始前还可能有只改措辞的提交。开始前在本分支上跑一遍，每行都应该打印 `1`：

```bash
command grep -cF '  - `MlpBackpropStepper`（' README.md
command grep -cF '；mlp-backprop 的计算图节点' README.md
command grep -cF '、`coding/mlp_backprop.py`（NumPy' README.md
python3 -c 'print(open("src/data/glossary.ts", encoding="utf-8").read().count("  ],\n  ignore: [\x27KB\x27, \x27MB\x27, \x27GB\x27, \x27TB\x27],"))'
command grep -cF '梯度为 0，防止在同一批数据上更新过头。' src/content/topics/alignment-rl/ppo-dpo-grpo.mdx
command grep -cF 'GRPO 这一族方法的 loss，是很多 token 的 loss 汇总成的一个数。' src/content/topics/alignment-rl/loss-aggregation.mdx
command grep -cxF 'related: [grpo-variants, rl-scaling, overthinking]' src/content/topics/alignment-rl/loss-aggregation.mdx
command grep -cF '策略梯度要从策略里采样，还要算采到的东西的对数概率。' src/content/topics/reasoning/latent-reasoning.mdx
command grep -cxF '  - exploration-bandits' src/content/topics/rl-basics/mdp-bellman.mdx
command grep -cF 'Dr. GRPO 的附录也指出：只减均值的优势和 RLOO 只差一个常数倍。' src/content/topics/alignment-rl/grpo-variants.mdx
command grep -cF '（InstructGPT 和 CAI 用 PPO，RLAIF 论文用的是带基线的策略梯度）。' src/content/topics/alignment-rl/rlhf-rlaif.mdx
command grep -cxF 'related: [ppo-dpo-grpo, reward-models, rlvr, reward-hacking]' src/content/topics/alignment-rl/rlhf-rlaif.mdx
command grep -cF '再用 GAE 把每一步的估计误差加权求和成优势。' src/content/topics/alignment-rl/ppo-clip-gae.mdx
command grep -cxF 'related: [ppo-dpo-grpo, rlvr, kl-estimators, entropy-collapse]' src/content/topics/alignment-rl/ppo-clip-gae.mdx
command grep -cF 'PPO 的 value model 就是在做近似的评估，见「PPO 细节：clip、GAE 与 value model」那一页。' src/content/topics/rl-basics/mdp-bellman.mdx
command grep -cF 'value-based 的方法要先学出一个准的 Q，才有好的策略。' src/content/topics/rl-basics/td-q-learning.mdx
command grep -cxF '  - mdp-bellman' src/content/topics/rl-basics/td-q-learning.mdx
command grep -cxF "  await expect(page.locator('#related a')).toHaveCount(1);" tests/e2e/td-q-learning.spec.ts
command grep -cF "test('the glossary sends TD, DQN and SARSA here; ppo-clip-gae and mdp-bellman point here, and mdp-bellman is related both ways'" tests/e2e/td-q-learning.spec.ts
```

有一条打印 `0`（或大于 `1`）时，按下面对应的一条处理：意思不变、位置不变，只把原文换成文件里现在的写法；改了什么记进「9b 决定」。

1. **README 图组件清单**（Task 1、3、5）：三条新的组件说明都加在 `MlpBackpropStepper` 那一条前面（清单里最后一个图组件，9a 加的 `BanditExplorer` 那一条后面），按 Task 1、3、5 的顺序。对不上时，加在清单最后一条图组件的前面。
2. **README 联动 key 清单**（Task 2、4、6）：都加在「；mlp-backprop 的计算图节点」前面（清单里最后一个页面，9a 加的 exploration-bandits 一段后面），按 Task 2、4、6 的顺序。对不上时，加在清单最后一个页面的前面，句号不动。
3. **README「现有的解法」**（Task 2、4、6）：都加在 `、`coding/mlp_backprop.py`（NumPy` 前面（9a 加的 `rl-basics/exploration_bandits.py` 后面）。对不上时，加在最后一个 `rl-basics/` 解法的后面。
4. **`src/data/glossary.ts` 词条列表的末尾**（Task 2）：`REINFORCE` 加在词条数组的最后一条（9a 加的 `UCB`）后面、`],` 之前。`ignore` 那一行变了时，同样加在数组的 `],` 前面；`REINFORCE` 已经登记时不重复加，只确认它的 `topic` 是 policy-gradient（开始前的检查已经确认没登记）。
5. **ppo-dpo-grpo 的「梯度为 0，防止在同一批数据上更新过头。」**（Task 2，第 2 批）：「推导」里「**PPO（RLHF 版）。**」那一段的最后一句。这一段被改写时，加在这一段讲完 clip 的作用之后。新加的一句里要保留「那一页把 LLM 的动作写成 $y_t$，本页写 $o_t$」；本页改用别的符号时跟着改。`related`、`reviewed`、`updated` 都不动。
6. **loss-aggregation 的「GRPO 这一族方法的 loss，是很多 token 的 loss 汇总成的一个数。」**（Task 2，第 2 批）：「直觉」的第一句，括号加在句号前面。这一句被改写时，加在「直觉」里第一次说 loss 由每个 token 的 loss 汇总的那一句；不要加在以冒号引出列表的那一句（Design decision 14）。
7. **loss-aggregation 的 `related`**（Task 2）：在现有的列表最后加 `policy-gradient`（加完是 4 个）。
8. **latent-reasoning 的「策略梯度要从策略里采样，还要算采到的东西的对数概率。」**（Task 2，第 3 批）：`latent-rl` 的答案里「**为什么难做 RL。**」那一段的第一句，括号加在句号前面。这一句被改写时，加在这一段第一次说策略梯度要采样、要算对数概率的那一句。`related`、`reviewed`、`updated` 都不动。
9. **mdp-bellman 的 `related` 最后一项 `  - exploration-bandits`**（Task 2，9a 页面，执行前要复核）：`related` 是多行写法，在最后一项后面加一行 `  - policy-gradient`（加完是 3 个）。9a 的修正改成了单行写法时，在方括号里的最后加 `policy-gradient`。
10. **grpo-variants 的「Dr. GRPO 的附录也指出：只减均值的优势和 RLOO 只差一个常数倍。」**（Task 4，第 2 批）：「推导」里「**RLOO 和只减均值。**」那一段公式下面的一句，新的一句接在它后面。这一句被改写时，加在这一段讲只减均值和 RLOO 差一个常数倍的那一句后面；新加的一句里不要再有全角冒号。`related`（6 个）不动。
11. **rlhf-rlaif 的「（InstructGPT 和 CAI 用 PPO，RLAIF 论文用的是带基线的策略梯度）。」**（Task 4，第 2 批）：`rlhf-compare` 的答案里讲三种做法一样的那一句，指向加在括号里。这一句被改写时，加在说 RLAIF 用带基线的策略梯度的地方；那一句后面紧跟着「不同的只有两处：」，新加的话里不要有全角冒号。
12. **rlhf-rlaif 的 `related`**（Task 4）：在现有的列表最后加 `baseline-advantage`（加完是 5 个）。
13. **ppo-clip-gae 的「再用 GAE 把每一步的估计误差加权求和成优势。」**（Task 6，第 2 批，等用户审）：「直觉」第二段（「PPO 训练一个 value model $V(s_t)$ …」那一句）的末尾，新的一句接在后面。这一段被改写时，加在「直觉」里说 PPO 训练 value model、用 GAE 算优势的那一句后面。新加的一句引用的标题自带一个冒号，句子里不要再有别的全角冒号。
14. **ppo-clip-gae 的 `related`**（Task 6）：在现有的列表最后加 `actor-critic`（加完是 5 个，9a 留下的位置）。
15. **mdp-bellman 的「PPO 的 value model 就是在做近似的评估，见「PPO 细节：clip、GAE 与 value model」那一页。」**（Task 6，9a 页面，执行前要复核）：`mdp-pi-vi` 的答案里「**LLM 里。**」那一条的最后一句，新的一句接在后面。这一条被改写时，加在这一条讲 actor-critic 是近似的策略迭代的那一句后面；新的一句和前面的标题分成两句。
16. **td-q-learning 的「value-based 的方法要先学出一个准的 Q，才有好的策略。」**（Task 6，9a 页面，执行前要复核）：`tdq-dqn-llm` 的答案里「**LLM 里为什么以策略梯度为主。**」下面的第三条（预训练模型本身就是一个好策略……）的最后一句，新的一句接在后面。这一条被改写时，加在这几条里讲策略梯度直接从预训练模型出发的那一条末尾。
17. **td-q-learning 的 `related` 的 `  - mdp-bellman`**（Task 6，9a 页面，执行前要复核）：多行写法，后面加一行 `  - actor-critic`（加完是 2 个）。改成了单行写法时，在方括号里的最后加 `actor-critic`。
18. **`td-q-learning.spec.ts` 的 `#related a` 计数**（Task 6，9a 的 spec，执行前要复核）：数 td-q-learning 页面 `#related a` 的那一行，1 改成 2，并在下面加一行查指向 actor-critic 的链接。9a 的修正改了这条测试时，找这条测试里数 `#related a` 的断言，个数加 1。
19. **`td-q-learning.spec.ts` 的测试名**（Task 6，9a 的 spec，执行前要复核）：同一条测试的名字，在最后加上「, and actor-critic is related」的意思。名字被改写时，保留新名字，只在末尾加上 actor-critic。

另外 9 处原文是本计划写的，照抄前面的任务就一定对得上：Task 4 改 Task 2 写的 policy-gradient 的 `related` 和 `policy-gradient.spec.ts` 的 `others` 清单；Task 6 改 policy-gradient 的 `related`、`policy-gradient.spec.ts` 的 `others` 清单和测试名，baseline-advantage 的一句、`related`，`baseline-advantage.spec.ts` 的 `others` 清单和测试名。

## 已知的取舍

- **对比题（Design decision 1，E13）。** 三页都是 Stepper 或 Explorable 页，也各写了一道对比题（`pg-vs-sft`、`baseline-compare`、`ac-compare`），照 6a–9a 的做法。`ac-compare` 比的四种估计里 GAE 图上没有画。用户不同意时，把它们的 `type` 改成「概念」、题干去掉「对照本页「图示」一节，」，对应 spec 里 `.qi__fig` 和 `data-type="对比"` 的计数改成 0；三道都改时题库变成概念 116、对比 65。
- **actor-critic 的链和前沿文件不同（Design decision 3）。** 前沿文件 A6 的链是「以概率 $q$ 继续、走到底奖励 1」；本计划换成每步独立的伯努利 reward，偏差和方差都是闭式，critic 的误差按离终点的距离线性缩小。图上方差随 $n$ 的走向取决于 critic 的噪声：$\sigma$ 小时从左往右升，$\sigma = 2$ 时反而降（critic 的噪声算在方差里），页面的说法按这个写（「reward 带来的方差」和「critic 带来的偏差和噪声」分开说）。记进「9b 决定」。
- **函数名和控件和前沿文件不同。**
  - A4 写的是 `softmax_score(z, a)`、`sequence_logprob_grad`、`reinforce_estimate(samples, rewards, reward_to_go)`、`exact_gradient(enumerate)`；本计划叫 `score(z1, z2, y)`（返回两个 token 对 $z_1$ 和 $z_2$ 的 $\nabla \log \pi$）、`exact_gradient(z1, z2, R)`、`reinforce(z1, z2, samples, R)`，reward-to-go 拆成 `token_rewards` 和 `per_token(…, to_go=True)`，另有图的第 ⑤、⑥ 步用的 `surrogate_loss`、`sft_on_correct`。
  - A5 写的是 `grad_variance(logits, rewards, b)`、`mean_baseline_advantages(r)`、`leave_one_out_advantages(r)`；本计划叫 `moments(pi, R, b)`（期望和方差一起返回）、`mean_advantages(r)`、`loo_advantages(r)`，另有 `group_moments`、`std_advantages`。A5 的控件是 $b$ 从 −1 到 2 和一个「一组 $G$ 个样本」的开关；本计划是 $b$ 从 −0.2 到 1（每档 0.02）和 $G$ 从 2 到 8 的两个滑块，右边的折线一直画着。
  - A6 写的是 `n_step_advantage`、`actor_critic_tabular(env, steps, eta_actor, eta_critic)`；本计划叫 `n_step_advantages`（一次算整条轨迹）、`actor_critic(episodes, rng, eta_actor, eta_critic)`（网格固定用 9a 的 4 × 4，按回合数跑）。
- **随机的检查只做区间断言（Design decision 4、12）。** policy-gradient 的 20000 条样本、baseline-advantage 的 20000 组、TD(0) 的 5000 个回合、actor-critic 的 2000 个回合都用 `mulberry32` 种子 2026；actor-critic 用到 `np.exp`，学到的 0.2907 在别的平台上可能在最后几位不同，测试只要求大于 0.28、不超过最优的 0.2975。
- **Sutton & Barto §13.5 的两个版本。** 2018 年的印刷版说只当 baseline 用的不算 actor-critic、偏差只来自自举；2020 年修订的版本改成偏差不是自举本身带来的。页面以 2020 年版为准，追问里写出两种说法和版本。
- **只读了摘要的论文（Design decision 16）。** 2026 年 6 月以后的 9 篇都只在面试追问里，措辞照摘要；2604.10701、2602.07078 也只读了摘要。VinePPO「再用这些估值代替 value network 算每一步的优势」来自正文 §4，计划作者没有逐字核对式 6。
- **Kool 等 2019 只读了存档。** OpenReview 的线上页面挡了自动访问，读的是 Wayback 的存档（PDF 和论坛页），`papers` 写论坛页的地址。
- **旧页的 AnnotatedCode 在 1280 上滚动。** ppo-dpo-grpo 65px、loss-aggregation 48px、ppo-clip-gae 136px，都是改动之前就有的（D62 的全站清单，D89），本计划只改这几页的文字和 `related`，不碰代码。ppo-dpo-grpo、grpo-variants、rlhf-rlaif、ppo-clip-gae 在 390 上原来就有横向滚动的公式。
- **9c 和别的模块还不存在。** 三页里讲重要性采样、on-policy 与 off-policy、信任域、自然梯度、最大熵 RL 的地方只写纯文字，不加链接（Design decision 10）；9c 写好以后再换成链接。policy-gradient 的 `related` 留一个位置给 9c 的 trust-region。
- **演练的日志和本计划的备份在同一个目录。** `.superpowers/sdd/9b-logs/` 里已经有计划作者的日志和快照；执行时的备份文件名（`*.py.bak`、`*.ts.bak`、`*.tsx.bak`）和它们不冲突。

## Self-review

- **覆盖：** 前沿文件 D 表第 4–6 行的知识点、order、图、手撕、题数都有对应的任务（Task 1–6）；D 节之后「9b」一条的反向链接（ppo-clip-gae、ppo-dpo-grpo、grpo-variants、rlhf-rlaif、loss-aggregation、可选的 latent-reasoning）在 Task 2、4、6；9a 页面的两处指向（mdp-bellman、td-q-learning）在 Task 6；建议的 `related`（三页互指，policy-gradient 和 mdp-bellman、loss-aggregation，baseline-advantage 和 rlhf-rlaif，actor-critic 和 td-q-learning、ppo-clip-gae）在 Task 2、4、6；缩写（登记 `REINFORCE`，不写 E5 列的那些）在 Task 2 和每个任务的缩写检查里；记号（E6）在 Design decision 6 和三页的内容里；baseline 的写法在 Design decision 7；[记忆] 的条目都在「核对过的数字」里；E4、E5、E6、E7、E8、E11、E13、E14、E16 都在 Design decisions 里有对应的一条；「6a」到「9a 审核后确认的事实」在 Global Constraints 和各任务里；brief 列的五种变异（依赖动作的 baseline、留一和组均值对调、reward-to-go 和整条回报对调、$n$ 步回报差一步、critic 更新的符号反了）都在 Task 1–6 的变异清单里，TS 和 Python 两边都抓得住。
- **占位：** 计划里没有「TBD」「待补」；每个新文件都给了完整内容，每处修改都有原文和改成。
- **一致性：** 联动 key 在图（`src/lib/`、组件）、单元测试、解法的 `@hl`、MDX 的图注、E2E、README 里写法一致（`score`、`exact`、`est`、`rtg`、`loss`、`sft`；`var`、`bstar`、`loo`、`mean`；`td`、`nstep`、`bias`、`var`）。TS 和 Python 是同一组规则，测试锁定同样的数：玩具策略的精确梯度、估计、方差和 SFT；baseline 的 $b^*$、方差和 $G = 2$ 到 8 的两条折线；链上的偏差、方差、均方误差最小的 $n$ 和打平的规则。
- **数字：** 每个任务的 Vitest、pytest、页面、E2E、题库数字和「预期的数字」一节一致，增量逐个任务对过（14 + 14 + 8 个单元测试，15 + 21 + 17 个 pytest，三页的 spec 各 8 个 × 2 个项目加 samples 2 个，6 + 5 + 5 道题）。
- **重放：** 计划的文字在 `d7edfd7` 的一份新副本上从 Task 1 重放到 Task 6，每个任务的提交信息和演练树一样，最后的 tree 和演练树逐字节相同（见「9b 决定」）。
