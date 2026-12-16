# Plan 5b：对齐与 RL 模块的 PPO、KL 与 DPO 细节一组（ppo-clip-gae、kl-estimators、dpo-variants）Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 第二阶段第 2 批的第二份计划（D21：对齐与 RL 共 13 个新知识点，分 5a–5d 四份）。5b 写 PPO、KL、DPO 三处细节，各一个知识点，并按前沿文件 A5 处理已有的 ppo-dpo-grpo 页：`align-k3-kl` 的完整证明移到 kl-estimators，原题（id 不变）留短版和指向（E3、A5.2）；`align-ppo-gae` 末尾指向 ppo-clip-gae（A5.4）；`align-choose-method` 加一句指向 dpo-variants（A5.3 的后半）；补上三条反向链接（A5.6）。缩写新登记 `TD`、`AIME`、`KTO`、`ORPO`，`GAE`、`KL`、`IPO` 的 topic 改到新页。做完以后对齐与 RL 模块有 8 个知识点、44 道题。约定见 `.superpowers/sdd/batch1-conventions.md`；本计划的决定追加在那里的「5b 决定」一节（计划作者已经先写好了一版，执行时按实际情况更新）。

| 知识点 | order | 图 | 手撕 | 题数 |
|---|---|---|---|---|
| `ppo-clip-gae`（PPO 细节：clip、GAE 与 value model） | 4 | 可调图（`PpoClipExplorer`）：上面是一个 token 的 clip 目标随概率比 ρ 的折线和梯度为 0 的区间，A < 0 时加上 dual-clip 的下界；下面是 GAE 前 16 步的权重 λ^l | PyTorch：带 mask 的 GAE、优势白化、clip loss（可选 dual-clip）、带 clip 的 value loss | 6 |
| `kl-estimators`（KL 估计器（k1/k2/k3）与 KL 放在哪里） | 5 | 可调图（`KlEstimatorExplorer`）：k1、k2、k3 三条曲线，4 个 token 的玩具分布，一个滑块 s；读数是按 π_θ 精确算出的均值、偏差和标准差 | PyTorch：三个估计量、小词表上的精确统计、KL 当 loss 和放进 reward 两种写法 | 5 |
| `dpo-variants`（DPO 变体：IPO / KTO / SimPO） | 6 | `<Compare>` 四个面板（`DpoLossPanel`）：DPO、IPO、KTO、SimPO 的 loss 随 margin 的变化，加上要不要 reference、是否按长度平均两个标签 | PyTorch：IPO、KTO（含参考点 $z_0$）、SimPO 的 loss；复用 `ppo_dpo_grpo.py` 的 `sequence_logprob` | 6 |

**Architecture:**
- **Task 1、3、5 是三张图，各排在用它的知识点之前。**
  - 数据和几何放在 `src/lib/`，是纯函数，用 Vitest 测；组件用 `renderToStaticMarkup` 测。
  - `PpoClipExplorer`、`KlEstimatorExplorer` 是 Explorable（页面上 `client:visible` 水合）。真正画图的部分是命名导出的纯组件 `PpoClipPlots`、`KlCurves`，单元测试直接渲染它们，不经过滑块。
  - `DpoLossPanel` 是静态组件，放在 Compare 面板里，不水合。
- **Task 2、4、6 各写一个知识点：** PyTorch 解法和 pytest（`solutions/alignment-rl/`）、内容（MDX）、E2E。代码里带 `@hl` 的行和图联动。
- **ppo-dpo-grpo 的修改分在三个任务里：** 每个任务只加指向「已经存在的页面」的句子和 `related`。Task 2 加 `align-ppo-gae` 的指向；Task 4 把 `align-k3-kl` 改短、改正文里的一句；Task 6 给 `align-choose-method` 加一句。
- **缩写和 `related` 在用到的那个任务里登记、补齐。** 构建检查 `related` 必须双向，所以每个任务把两边一起改。

**Tech Stack:**
- Astro 7.5（static）+ MDX、React 19（`@astrojs/react`）
- Vitest 4（`react-dom/server` 的 `renderToStaticMarkup`）、Playwright
- Python 3.12+ / pytest 9、PyTorch CPU。三个新解法都用 PyTorch；`dpo_variants.py` 从同目录的 `ppo_dpo_grpo` 导入 `sequence_logprob`，`test_ppo_clip_gae.py` 从 `ppo_dpo_grpo` 导入 `grpo_loss` 做对照。本地用 torch 2.12 验证过；CI 是 Python 3.13 + torch 2.15.0。
- 不新增依赖

**相关文档：**
- Spec：`docs/superpowers/specs/2026-12-14-llm-interview-review-site-design.md`。主要看 §5.2 头部字段、§5.3 手撕代码、§7.2 可调图、§7.3 对比规则、§7.4 联动、§9 准确性、§10 质量检查。
- 前沿检索：`.superpowers/sdd/phase2-batch2-frontier.md`。相关的条目：
  - A 节：A6 ppo-clip-gae、A7 kl-estimators、A8 dpo-variants；A5 ppo-dpo-grpo 的修改里 5b 做 A5.2（`align-k3-kl`）、A5.3 的后半（`align-choose-method` 指向 dpo-variants）、A5.4（`align-ppo-gae` 的指向）和 A5.6 里 ppo-clip-gae、kl-estimators、dpo-variants 三条反向链接；A5.1、A5.5 和 grpo-variants 那条链接留给 5c；
  - B 节：B11（2608.02181）、B12（2610.18738）、B17（2607.16240）、B18（2610.08963），都只用摘要；
  - D 节：题数、图、手撕的分配和 order；E 节的 E3（k3 的证明放在哪里）。
- 第 1 批约定和 5a 的决定：`.superpowers/sdd/batch1-conventions.md`（4a 终审、4b、4c、5a 决定，尤其是「5a 审核后确认的事实」和「5a 的教训」）。
- 上一份计划：`docs/superpowers/plans/2026-12-15-plan-5a-alignment-reward-signals.md`，格式和检查顺序与本计划一样。
- 内容范例：`src/content/topics/alignment-rl/ppo-dpo-grpo.mdx`（Compare、手撕）、`src/content/topics/transformer/qk-norm.mdx`、`src/content/topics/transformer/rmsnorm-dyt.mdx`（Explorable 的写法）、`src/components/viz/Explorable.tsx`（`params` 和 render 函数）。

**前置条件和分支：** 5a 和随后的修正（a1e5bdf）已经在 `main` 上；本计划提交在 `plan-5b-ppo-kl-dpo` 分支上，执行也在这个分支上。开始前确认：

```bash
git switch plan-5b-ppo-kl-dpo
git merge-base --is-ancestor a1e5bdf HEAD && test -f docs/superpowers/plans/2026-12-15-plan-5b-ppo-kl-dpo.md && grep -q "related: \[zero-fsdp, rlhf-rlaif, reward-models, rlvr\]" src/content/topics/alignment-rl/ppo-dpo-grpo.mdx && echo "ready for plan 5b"
```

Expected：打印 `ready for plan 5b`。没有打印就停下，找控制方确认分支。

## Design decisions

1. **任务顺序和 order。** `PpoClipExplorer`（Task 1）→ ppo-clip-gae（2）→ `KlEstimatorExplorer`（3）→ kl-estimators（4）→ `DpoLossPanel`（5）→ dpo-variants（6）。order 按前沿文件 D 节：ppo-clip-gae 4、kl-estimators 5、dpo-variants 6，紧跟在 ppo-dpo-grpo（3）后面。Task 4 的页面要指向 ppo-clip-gae，Task 6 的手撕要复用 ppo-dpo-grpo 的函数，所以顺序不能换。
2. **每个知识点至少一张图，对比题只比图里画的东西。** 三页各一道对比题：`ppo-gae-compare`（拖 λ）、`kl-compare`（拖 s）、`dpo-compare`（四个面板），题干都以「对照本页「图示」一节，…」开头。
   - ppo-clip-gae 和 kl-estimators 要看的是「拖动一个量，曲线和读数怎么变」，用 Explorable，没有维度表。dpo-variants 是四种 loss 并排比较，用 Compare，维度表四列，演练时 1280 宽下比放满少 274px（不会横向滚动，见下面「核对过的数字」）。
3. **ppo-clip-gae 的图（Task 1，`PpoClipExplorer`）。**
   - 四个滑块：「优势的符号」（A = +1 或 −1）、「clip 范围 ε」（0.1–0.4）、「概率比 ρ」（0.1–3.5）、「GAE 的 λ」（0–1，步长 0.05）。初始 A > 0、ε = 0.2、ρ = 1.5、λ = 0.95。
   - 上图：实线是 clip 目标 $\min(\rho A, \text{clip}(\rho)A)$（分段线性，在端点和拐点上取值连成折线，是精确的），虚线是不 clip 的 $\rho A$，两条竖虚线是 $1 \pm \varepsilon$，阴影是梯度为 0 的区间（`data-hl="clip"`）。A < 0 时多一条 dual-clip 的下界 $cA$（$c = 3$ 固定，警示色虚线和文字）和 $\rho > 3$ 的第二块阴影（`data-hl="dual"`）。A > 0 时不画 dual-clip：那一边已经被 $1 + \varepsilon$ 截住了。
   - 下图：前 16 步的权重柱 $\lambda^l$（$\gamma = 1$，`data-hl="lam"`）。
   - 读数两行（HTML）：「A > 0 · ρ = 1.50 · 目标 = 1.20 · 对 ρ 的梯度 0.00（被 clip，梯度为 0）」和「λ = 0.95 · 第 10 步的权重 0.60 · 权重之和 1/(1 − λ) = 20.0」。λ = 1 时权重之和写 ∞。
4. **kl-estimators 的图（Task 3，`KlEstimatorExplorer`）。**
   - 玩具分布：$\pi_\theta = (0.4, 0.3, 0.2, 0.1)$，$\pi_\text{ref}(i) \propto \pi_\theta(i)\,e^{s d_i}$，$d = (-1, -0.5, 0.5, 1)$。$s = 0$ 时两个分布相同。一个滑块 s，−1.5 到 2，步长 0.1，初始 1。
   - 三条曲线 $k_1 = -x$、$k_2 = x^2/2$、$k_3 = e^x - x - 1$，横轴 $x = \log(\pi_\text{ref}/\pi_\theta) \in [-2.5, 2]$；每条曲线上 4 个点是 4 个 token（半径随 $\pi_\theta$ 变大），水平虚线是真实的 KL。图例放在图的最上面一行（演练时把名字标在曲线末端会互相压住）。
   - 读数（HTML）：第一行是两个方向的 KL，下面三行是每个估计量的均值、偏差、标准差，都按 $\pi_\theta$ 精确求期望（不抽样），标准差是单个样本的。
   - 联动 key `k1`、`k2`、`k3`：曲线、它上面的 4 个点、图例、读数的那一行和代码里对应的一行。
5. **dpo-variants 的图（Task 5，`DpoLossPanel`）。**
   - 四个面板的横轴是 margin $m \in [-3, 4]$，纵轴是 loss $\in [0, 4.5]$，超出上界的部分不画（IPO 从曲线穿过上界的地方开始画）。DPO 是 $-\log\sigma(m)$；IPO 是 $(m - 2)^2$（$\tau = 0.25$，目标 $1/(2\tau) = 2$）；KTO 实线是好的回答 $1 - \sigma(m)$、点线是坏的回答 $\sigma(m)$（$\lambda = 1$）；SimPO 是 $-\log\sigma(m - 1)$（$\gamma = 1$）。DPO 以外的三个面板用灰色虚线画上 DPO 作对照，圆点是 $m = 0$（policy 等于 reference）。
   - 数值不写在 SVG 里（演练时面板只有 140 单位宽，数字会压住曲线），写在下面一行 HTML 读数里：「m = 0 时 0.69 / 4.00 / 0.50 / 1.31」。再下面两个标签：「要 π_ref / 不要 π_ref」（`data-hl="ref"`）和「序列求和 / 按长度平均」（`data-hl="len"`），和 DPO 不同的标签（SimPO 的两个）用警示色边框和文字。
   - 曲线、竖虚线和它的文字放在同一个 `<g class="dlp__loss" data-hl="margin">` 里；维度表的「margin 越大时」列也是 `margin`。手机上 `mobile="grid"`（2 × 2）。
   - 面板的说明（`note`）：DPO「−log σ(m)」、IPO「(h − 1/(2τ))²，τ = 0.25」、KTO「实线好的，点线坏的」、SimPO「−log σ(m − γ)，γ = 1」；箭头文字「改成平方」「不要成对」「去掉 π_ref」（每个 6 个字以内）。KTO 的说明演练时写成「实线好回答，点线坏回答」在 1280 宽下折成两行，改短了。
6. **解法（`# @step` 分步，⚠️ / 💡 单独一行、说明它下面的那行代码，一行只写一个 `@hl`）。**
   - `ppo_clip_gae.py`：`gae`（递推一行 `@hl:lam`；⚠️ 最后一个有效 token 之后的 $V$ 取 0）、`whiten`、`ppo_clip_loss`（取 min 一行 `@hl:clip`；dual-clip 一行 `@hl:dual`）、`value_loss`（取 max）。4 步，3 个 ⚠️、2 个 💡。测试锁定页面上那道计算题的三组优势和 $\lambda = 0.5$ 的回归目标、$\lambda = 1$ 是蒙特卡洛回报减 $V$、任意 $\gamma, \lambda$ 等于 TD 误差的加权和、padding 不泄漏、四种 $(\rho, A)$ 里只有两种有梯度、dual-clip 只管 $A < 0$、等长不带 KL 时等于 `grpo_loss`、value clip 取大的误差。
   - `kl_estimators.py`：`token_logps`（step 0，总是显示）、`kl_estimators`（`k1`、`k2`、`k3` 三行各一个 `@hl`；k3 用 `torch.expm1`）、`exact_stats`、`kl_as_loss`、`kl_in_reward`。4 步，2 个 ⚠️、2 个 💡。测试在 5 个 token 的词表上对每个 token 求梯度、按 $\pi_\theta$ 加权，得到精确的期望梯度（采样分布不求导，和训练时一样），再和自动求导算出的两个方向的 KL 的梯度比较：$k_1$ 当 loss 是 0，$k_2$ 当 loss 和 $k_1$ 放进 reward 是 reverse KL，$k_3$ 当 loss 是 forward KL；靠近 reference 时 $k_3$ 和 reverse KL 的梯度只差一阶小量（距离缩小到十分之一，相对误差 0.0326 → 0.00338，比值 9.6，测试要求 5 到 20 之间）。
   - `dpo_variants.py`：`ipo_loss`（`h` 一行 `@hl:ref`、return 一行 `@hl:margin`）、`kto_reference_point`（截到不小于 0、detach）、`kto_loss`（`r` 一行 `@hl:ref`）、`average_logprob`（`@hl:len`）、`simpo_loss`（return 一行 `@hl:margin`）。4 步，2 个 ⚠️、1 个 💡。
   - 三个文件只有 `@region:main` 里面的部分显示在页面上；每页的 `@hl` 名字不重复。
7. **E3 和 A5 的处理（ppo-dpo-grpo）。**
   - `align-k3-kl`（Task 4）：id、类型（计算）、题干不变。答案改成非负和无偏各一行的短证明，加一段「两点追问」（值无偏不等于梯度对；PPO 和 GRPO 放 KL 的位置不同），最后一句指向「KL 估计器（k1/k2/k3）与 KL 放在哪里」那一页。原来的「值无偏，梯度未必是你想要的」一条、和 $k_1$ 的比较、两种放法的段落都挪到新页展开。E2E 检查短版里有新页的标题、没有旧的那一句。
   - 正文「推导」一节里「KL 用 $k_3$ 估计（推导见面试追问）」改成指向新页（Task 4）。rlhf-rlaif 里「KL 怎么估计见「PPO、DPO 与 GRPO」那一页」改成指向新页（Task 4）。
   - `align-ppo-gae`（Task 2）：末尾加一段指向「PPO 细节：clip、GAE 与 value model」那一页。
   - `align-choose-method`（Task 6）：在讲 DPO 过拟合的那一句后面加「只有单条回答的好坏标注时用 KTO，想省掉 reference 时用 SimPO，见「DPO 变体：IPO / KTO / SimPO」那一页。」
8. **联动 key**（见下表）。ppo-clip-gae 的 `clip`、`dual`、`lam`，kl-estimators 的 `k1`、`k2`、`k3`，dpo-variants 的 `margin`、`ref`、`len`；HTML 元素（读数、标签）的 `[data-hl-on]` 样式在各自的 CSS 一节里（`color-mix(in srgb, var(--link-hl) 22%, transparent)` 的底色），SVG 元素用全站的通用规则。
9. **缩写。**
   - Task 2 登记 `TD`（无 topic，以后 rl-basics 有了可以改过去）、`AIME`（数据集，无 topic），`GAE` 的 topic 从 ppo-dpo-grpo 改成 ppo-clip-gae。
   - Task 4 给 `KL` 加 topic kl-estimators。
   - Task 6 登记 `KTO`、`ORPO`（topic dpo-variants），`IPO` 的 topic 从 ppo-dpo-grpo 改成 dpo-variants。
   - 正文里不要写的（都没登记）：`EOS`（写「结束符」）、`HL`、`MT`、`RSO`、`PG`、`DPPO`、`TV`（写「全变差」）、`IS`（写「重要性权重」）、`MC`（写「蒙特卡洛」）、`MSE`、`CE`、`OOD`、`HALO`。方法名和模型名放进反引号：`VC-PPO`、`VAPO`、`CISPO`、`KLPO`、`Qwen2.5-32B`、`DeepSeek-R1-Zero-Qwen-32B`、`Qwen2.5-7B`、`Llama-3.1-8B-Instruct`、`Qwen3-4B-Instruct-2507`、`Qwen3-1.7B`、`Qwen3-4B`。`SimPO`、`AlpacaEval`、`Arena-Hard`、`DeepSeekMath` 不是全大写缩写，可以直接写。
   - 论文标题（`papers` 的 `title`）不检查：`VAPO`、`MOBA`、`TL;DR` 出现在标题里没关系。
10. **`related`（每个任务两边一起改）。**
    - Task 2：ppo-clip-gae `[ppo-dpo-grpo, rlvr]`；ppo-dpo-grpo 和 rlvr 各加 ppo-clip-gae（rlvr 页讲 GRPO 和 PPO 在 RLVR 上的用法，长思维链上 PPO 的问题在本页）。
    - Task 4：kl-estimators `[ppo-dpo-grpo, ppo-clip-gae]`；ppo-dpo-grpo、ppo-clip-gae 各加 kl-estimators。
    - Task 6：dpo-variants `[ppo-dpo-grpo, reward-models]`；ppo-dpo-grpo、reward-models 各加 dpo-variants。
    - 做完以后 ppo-dpo-grpo 是 `[zero-fsdp, rlhf-rlaif, reward-models, rlvr, ppo-clip-gae, kl-estimators, dpo-variants]`（7 个），5c 加 grpo-variants 后是 8 个，RelatedGraph 的星形布局放得下。
    - 5a 建议的 entropy-collapse（5c）、train-inference-mismatch、reward-hacking（5d）还不存在，不写；那几份计划两边一起补（见「5b 决定」）。
11. **范围。** policy gradient、TD、重要性采样的基础留给 rl-basics；熵塌缩和 Clip-Higher 留给 5c 的 entropy-collapse（本计划只在 `VAPO` 的描述里提到 Clip-Higher 这个名字）；GRPO 的各种变体留给 5c 的 grpo-variants（`CISPO` 只在 2610.18738 的结果里出现）；训推不一致留给 5d（kl-estimators 的 off-policy 一段只讲「KL 锚在哪个策略上」）；reward hacking 留给 5d。DPO 的推导不重复，dpo-variants 指向 ppo-dpo-grpo。
12. **数字的来源和口径**（详见下面「核对过的数字」）。
    - 读了全文的：Schulman 的博客、1912.09729（dual-clip，PDF）、2006.05990 §3.4、2503.01491（`VC-PPO`，arXiv HTML）、2504.05118（`VAPO`，arXiv HTML）。2203.02155 沿用 5a 读全文时核对过的事实。
    - 其余论文只用 arXiv 摘要和前沿文件。2026 年 6 月以后的论文（2607.16240、2608.02181、2610.08963、2610.18738）只用摘要。
    - 只在一篇论文、一个设置里看到的结论，正文写明设置，限定词照搬原文：例如 2006.05990「在它的 5 个连续控制环境上」、2610.18738「在 7 组匹配的 off-policy 对比里（`Qwen3-1.7B` 和 `Qwen3-4B`）」「周期性刷新的设置下」、`VAPO`「摘要说在相同设置下比此前报告的…结果高出 10 分以上」、2607.16240「在 `Llama-3.1-8B-Instruct` 上」。
    - keyPoint 写单篇论文的结论时带上 arXiv 号。
    - 所有计算出来的数字都由测试锁定，并用第二种方法（手算、另一段 Python）核对过。
13. **E2E 端口：** 一律用 4399（README 和 `playwright.config.ts` 的默认值），绝不碰 4321。新的 spec 不写只在一个项目里跑的 `test.skip`：布局在 desktop 和 mobile 上不同时，在同一个测试里按 `info.project.name` 分支，所以 skipped 一直是 11。

**联动 key（同一页里一个 key 只表示一种东西）：**

| 页面 | key | 图里 | 维度表 | 代码里 |
|---|---|---|---|---|
| ppo-clip-gae | `clip` | ε 截断的阴影 | — | `obj = torch.min(ratio * adv, ratio.clamp(1 - clip_eps, 1 + clip_eps) * adv)` |
| ppo-clip-gae | `dual` | dual-clip 的下界线、文字和 $\rho > c$ 的阴影（只在 A < 0 时画出） | — | `obj = torch.where(adv < 0, torch.max(obj, dual_clip * adv), obj)` |
| ppo-clip-gae | `lam` | GAE 的 16 根权重柱 | — | `adv_t = (delta + gamma * lam * next_adv) * m` |
| kl-estimators | `k1`、`k2`、`k3` | 一条曲线、它上面的 4 个点和图例，读数的那一行 | — | `k1 = -x`、`k2 = 0.5 * x**2`、`k3 = torch.expm1(x) - x` |
| dpo-variants | `margin` | 四个面板的 loss 曲线（含 KTO 的点线、IPO 和 SimPO 的竖虚线） | 「margin 越大时」列（`key: true`） | `ipo_loss`、`simpo_loss` 的 return 一行 |
| dpo-variants | `ref` | 四个面板的「要 π_ref / 不要 π_ref」标签 | 「reference」列 | `ipo_loss` 的 `h = …`、`kto_loss` 的 `r = …` |
| dpo-variants | `len` | 四个面板的「序列求和 / 按长度平均」标签 | 「长度归一化」列 | `average_logprob` 的 return 一行 |

**核对过的数字：**

图的读数（单元测试和 E2E 锁定）：
- ppo-clip-gae（Task 1）：初始 A > 0、ε = 0.2、ρ = 1.5：目标 $\min(1.5, 1.2) = 1.20$，梯度 0，被 clip；λ = 0.95：第 10 步的权重 $0.95^{10} = 0.599$（显示 0.60），权重之和 20.0。E2E：ε 调到 0.3 → 目标 1.30；切到 A < 0 → 目标 −1.50、梯度 −1.00、没被 clip；ρ 调到 3.5 → −3.00（被 dual-clip）；ρ 调到 0.1 → $(1 - 0.3) \times (-1) = -0.70$（被 clip）；λ = 0 → 第 10 步 0.00、和 1.0；λ = 1 → 1.00、∞。
- kl-estimators（Task 3，单元测试的 `matches the numbers on the page`，并用另一段 Python 重算过）：
  - $s = 1$：$\pi_\text{ref} \approx (0.158, 0.196, 0.354, 0.292)$，$x \approx (-0.928, -0.428, 0.572, 1.072)$；KL 0.278，反方向 0.285；标准差 $k_1$ 0.709、$k_2$ 0.176、$k_3$ 0.215；$k_2$ 的偏差 +0.012（均值 0.290）。
  - $s = 2$：KL 1.070；$k_2$ 均值 1.577（偏差 +0.507，+47%），标准差 1.056；$k_3$ 0.674；$k_1$ 1.418。
  - $s = -1.5$：KL 0.409；$k_2$ 均值 0.649；$k_3$ 标准差 0.480。$s = 0.2$：KL 0.010；标准差 $k_1$ 0.142、$k_2$ 0.009、$k_3$ 0.010；$k_2$ 偏差 −0.0003。
  - $k_3$ 的标准差比 $k_2$ 大的区间是 $0 < s \le 1.36$（滑块步长 0.1，页面写「0 到 1.3 之间」）；$s < 0$ 时总是更小。
- dpo-variants（Task 5）：$m = 0$ 时 DPO $\log 2 = 0.693$、IPO $(1/(2\tau))^2 = 4$、KTO 0.5（好、坏都是）、SimPO $\log(1 + e) = 1.313$。

解法和计算题（pytest 锁定）：
- GAE（Task 2）：$V = (0.5, 0.6, 0.8)$、最后一个 token 的 reward 1、$\gamma = 1$：$\delta = (0.1, 0.2, 0.2)$；$\lambda = 0$：$(0.1, 0.2, 0.2)$；$\lambda = 0.5$：$(0.25, 0.3, 0.2)$，回归目标 $(0.75, 0.9, 1.0)$；$\lambda = 1$：$(0.5, 0.4, 0.2)$。$\rho = 1.3$、$A = 0.25$、$\varepsilon = 0.2$：$\min(0.325, 0.3) = 0.3$。$0.95^{100} = 0.0059$（页面写 0.006）。
- clip loss（Task 2）：$(\rho, A) = (1.5, 1), (0.5, 1), (1.5, -1), (0.5, -1)$，loss $-(1.2 + 0.5 - 1.5 - 0.8)/4 = 0.15$，对 logp 的梯度 $(0, -0.125, 0.375, 0)$；$\rho = 5$、$A = -1$：不加 dual-clip 时 loss 5、梯度 5，$c = 3$ 时 loss 3、梯度 0。value clip（$V_\text{old} = 0$、$R = 1$、$\varepsilon = 0.2$）：$V = 0.1$ 时 0.405、梯度 −0.9；$V = 0.5$ 时 0.32、梯度 0；$V = -0.5$ 时 1.125、梯度 −1.5。
- dpo-variants（Task 6）：SimPO 的例子 $\log(1 + e^{0.2}) = 0.798$；不按长度平均、不用 reference、$\beta = 0.1$：$\log(1 + e^4) = 4.018$；IPO $h = 3$：loss 1、梯度 2；DPO（$\beta = 0.1$）$h = 3$：$-\log\sigma(0.3) = 0.554$。KTO：policy 等于 reference、$z_0 = 0$ 时 0.5，$\lambda_D$ 加倍时好的回答的梯度也加倍。

论文里的数字（全文 = 读了原文；摘要 = 只读了 arXiv 摘要）：
- Schulman, Approximating KL Divergence（博客，2020-03-07，全文）：$k_1$ 有一半样本是负的；$k_2$ 是 f-散度、偏差小；$k_3 = (r - 1) - \log r$；两个高斯分布的实验（表里是偏差和标准差各除以真实 KL）：真实 KL 0.005 时 $k_1$ 的标准差约是真实值的 20 倍，$k_2$ 偏差 0.2%、标准差 1.42，$k_3$ 标准差 1.42；真实 KL 0.5 时 $k_1$ 的标准差是 2，$k_2$ 偏差 0.25（偏大 25%）、标准差 1.73，$k_3$ 无偏、标准差 1.7，原文说 $k_3$ 看起来「strictly better」。
- PPO（1707.06347）：连续控制任务上比较了几种 $\varepsilon$，0.2 最好（这是记忆，见 Self-review 的已知取舍）。
- dual-clip（1912.09729，全文）：王者荣耀上的大规模分布式训练；$A < 0$ 且 $\rho$ 很大时带来「很大、没有上界的方差」；$\varepsilon = 0.2$、$c = 3$；$\lambda = 0.95$。
- 2006.05990（§3.4，全文）：value clipping 在原版 PPO 的实现里、没写进论文；在它的 5 个连续控制环境上，无论阈值取多少都有害（论文建议的 $\lambda = 0.9$ 页面上没写）。
- InstructGPT（2203.02155）：value function 从 RM 初始化（5a 读全文时核对过）。
- 2307.04964（摘要）：对策略的约束是 PPO 能有效实现的关键因素。
- 2403.17031（摘要和前沿文件 A6）：RM 的分数取在结束符那个 token 上；没有结束符的回答给常数 −1；KL 系数 0.05；RL 前给 RM 加偏置，让数据集里参考摘要的平均分是 0；value model 从 RM 初始化。具体数值是记忆，见 Self-review 的已知取舍。
- `VC-PPO`（2503.01491，全文）：原版 PPO 在 AIME 上 5.6 的 pass@1，回答长度塌下去；两个原因是 value 的初始化偏差和奖励沿长序列衰减；value 预训练是在固定的 SFT 策略生成的回答上、用 $\lambda = 1$ 的蒙特卡洛回报离线训练；critic 用 $\lambda = 1$、actor 用 0.95（decoupled GAE）。
- `VAPO`（2504.05118，全文）：policy 的 $\lambda = 1 - 1/(\alpha l)$，$\alpha = 0.05$；Clip-Higher、token 级 loss、对答对的回答加一项似然 loss、每道题采多个回答；从 `Qwen2.5-32B` 的预训练模型出发、不用 SFT 数据；AIME 2024 得到 60.4；摘要：比此前报告的 `DeepSeek-R1-Zero-Qwen-32B` 和 DAPO 高 10 分以上，5000 步以内达到最好成绩，几次独立运行都没有崩。
- 2602.04879（摘要）：ratio clip 是策略差异的单样本估计，对低概率 token 罚得过重、对高概率 token 约束不足；改为直接约束分布之间的差异（全变差或 KL），给出 Binary 和 Top-K 两种省显存的近似。
- 2608.02181（摘要）：critic 在离散化的取值范围上做分类、用交叉熵拟合平滑后的目标，期望值放进 GAE；数学推理、带工具的数学、搜索三类任务，Qwen2.5 和 Qwen3，都超过 PPO 和 DAPO 基线。
- DeepSeekMath（2402.03300）：GRPO 的 KL 用 $k_3$ 直接加进 loss，$\beta = 0.04$；每轮采样后只更新一次（$\pi_\theta = \pi_\text{old}$）。和 ppo-dpo-grpo 页原有的说法一致。
- 2510.01555（摘要）：on-policy 时 $k_1$ 放进 reward 是 reverse KL 有原则的做法，$k_2$ 当 loss 与它梯度等价，$k_3$ 当 loss 是有偏的一阶近似；off-policy 时常见实现漏了重要性权重。2505.17508（摘要）：off-policy 时 KL 项的重要性权重和修正。2506.09477（摘要）：把估计值直接当 loss 求导一般是错的；序列级 KL 的梯度要考虑序列结构。
- 2512.21852（摘要）：`Qwen2.5-7B`、`Llama-3.1-8B-Instruct`、`Qwen3-4B-Instruct-2507`；on-policy 时梯度有偏的配置训练不稳定，无偏的配置在分布内外都更好；off-policy 时 KL 正则帮助稳住训练。
- 2510.20817（摘要）：KL 的类型决定最优目标分布属于哪一族，$\beta$ 在族里选一个；正则弱、正确答案奖励相同时目标本身是单峰的；修正是改变奖励的大小。
- DAPO（2503.14476）：去掉 KL 的理由是长链推理时模型本来就要离初始模型很远。Tülu 3 的 RLVR 保留 KL（5a 核对过）。
- 2610.18738（摘要）：proximal 参考策略和采样策略分开，有界的「未来 KL」功劳代替 clip；7 组匹配的 off-policy 对比（`Qwen3-1.7B`、`Qwen3-4B`）都超过 GRPO，八个数学 benchmark 的微平均最多高 2.58%；周期性刷新时普通策略梯度和 `CISPO` 会崩。2610.08963（摘要）：KL 锚在采样策略上，改进步有闭式的 Gibbs 解，用采样策略自己的轨迹做最小二乘拟合，不需要重要性权重；每个 prompt 一条回答，不需要 critic，也不需要一组回答。
- IPO（2310.12036，摘要和前沿文件 A8）：$\Psi$ 统一 RLHF 和 DPO；偏好确定时 DPO 的最优解让 $\pi^*(y') = 0$，与 $\tau$ 无关；每一对只标注一次时经验偏好是 0 或 1。
- KTO（2402.01306）：$z_0$ 用同一个 microbatch 里错开配对的回答估计（第 $i$ 个 prompt 配第 $i + 1$ 个回答），截到不小于 0、不反传梯度；建议 $\lambda_D n_D / (\lambda_U n_U) \in [1, 3/2]$；$\beta$ 默认 0.1；摘要：1B 到 30B 上追平或超过基于偏好对的方法；human-aware losses，没有哪一种在所有设置下都最好。
- SimPO（2405.14734）：建议 $\beta$ 取 2.0 到 2.5、$\gamma$ 取 0.5 到 1.5；消融里去掉长度归一化影响最大，回答更长、质量更差；摘要：AlpacaEval 2 上最多比 DPO 高 6.4 分。
- 2403.19159（摘要）：DPO 明显偏向更长的回答，和分布外的自举有关；长度正则在摘要和对话上让控制长度的胜率最多提高 20%。
- 2607.16240（摘要）：直接对齐方法过度优化隐式 reward、降低 chosen 回答的似然；似然的变化很大一部分来自少数离群 token；保持长度归一化总概率的正则，DPO 和 SimPO 都能用；`Llama-3.1-8B-Instruct` 上 AlpacaEval2 相对提高超过 20%，通用 benchmark 相对提高超过 9%。
- 2312.11456（摘要）：带 reverse KL 正则的上下文赌博机，离线、在线、混合三种设置；在线的迭代 DPO 超过 DPO 等强基线。2505.19770（摘要）：显式和隐式两种表示差距；取决于模型类怎样设定错误；reward 和 policy 的模型类同构且都设定错误时在线 DPO 胜过 RLHF 和标准 DPO；真实 reward 稀疏的例子里两阶段 RLHF 需要的样本少得多。
- ORPO（2403.07691，摘要）：在 SFT 的 loss 上加 odds ratio 的惩罚，不要 reference，也不需要单独的偏好对齐阶段。

**维度表的余量（1280 宽，演练时用 Chromium 量的「放满需要的宽度」和框的宽度之差）：** dpo-variants 274px。已有的页面里 glu-ffn 和 hyper-connections-attnres 只有 29px（本计划不改它们），ppo-dpo-grpo 98px（本计划只改它的题目，不改表格）。smoke 测试的检查是「不横向滚动」，余量只作参考。

## Global Constraints

- **端口：** 绝不使用、也不探测 4321 端口（本机另有一个无关的服务）。
  - E2E 只用这一种方式运行：`env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`。只跑某个文件时在后面加路径，例如 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/ppo-clip-gae.spec.ts`。
  - E2E 测的是 `dist/`，改了代码或内容要先 `npm run build`。
  - 跑完用 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 确认没有输出，也就是没有残留进程。
  - 不加 `--host`，不绑定 `0.0.0.0`：所有本地服务只监听本机。
- **每个任务的检查顺序：** `npm run typecheck` → `npx vitest run` → `npm run test:py` → `npm run build` → E2E 全量。每一步的预期输出写在任务里。每个任务结束时都跑 E2E 全量，只加单元测试的任务也一样：它的数字应该不变。本地 E2E 全量大约 50 秒，CI 大约慢一倍。
- **依赖：** 不新增任何 npm 或 Python 依赖。万一要改 npm 依赖，用 `npx -y npm@11.21.3 install …`（CI 的 Node 24 自带 npm 11.21.3）。
- **Python：** 用 `npm run test:py`，有 `.venv/` 就用里面的 Python。不要往全局 Python 里 `pip install`。
  - 做「确认测试抓得住典型的错误」那几步时，如果结果和预期对不上，先执行 `find solutions -name __pycache__ -prune -exec rm -rf {} +` 再跑：同一秒内改了文件、文件大小又没变时，Python 会用旧的 `.pyc`。
- **import 路径：**
  - `src/lib/**` 和 `src/components/viz/**` 用相对路径（`../../lib/ppo-clip`），因为 Vitest 没有 `@/` 别名；
  - MDX 和 `.astro` 用 `@/`；
  - 解法的测试按文件名 import 同目录的解法（`from ppo_clip_gae import gae`）；解法之间也一样（`from ppo_dpo_grpo import sequence_logprob`）。
- **内容规则：**
  - 界面和正文用中文，技术术语保留英文。只用公开资料，网站对整个互联网公开。使用包容性用语。
  - 头部：`reviewed: false`、`updated: 2026-12-15`；不用 YAML 锚点和 `<<:` 合并键。
  - `related` 只能指向已经存在的知识点，而且必须双向：A 列了 B，B 也要列 A。构建检查，`samples.spec.ts` 也查。每个任务结束时都要双向成立。
  - 正文的二级标题只有 `## 直觉`、`## 图示`、`## 推导`、`## 手撕`，按这个顺序。「面试追问」和「论文」由页面自动生成。
  - 题目 `id` 用 kebab-case、全站唯一，前缀：`ppo-`、`kl-`、`dpo-`。
  - 题目 `type` ∈ 概念 / 对比 / 计算 / 开放 / 手撕。答案是 Markdown + KaTeX。正文和答案都**不用表格**，用列表。
  - 每个知识点至少一张图（spec §1）。「对比」题只写本页图示里真的画出来的对比：每道对比题都会出现「↑ 回看图示对比」。
  - 论文的 `year` 用 arXiv 编号的年份（`2610.18738` 是 2026）；没有 arXiv 编号的博客用 `url` 和发表的年份。
  - 2026 年 6 月以后的论文，事实只能来自 `.superpowers/sdd/phase2-batch2-frontier.md` 或 arXiv 摘要。只在一个设置里测过的结论，写明设置（「在 X 上」），限定词照搬原文。本计划里的内容已经按这个要求写好，照抄即可，不要自行增补数字。
  - keyPoint 写单篇论文的结论时带上 arXiv 号。
  - 全大写缩写（至少两个大写字母）必须已经登记在 `src/data/glossary.ts`，否则构建失败。
    - 代码、公式、链接地址、MDX 组件的属性、论文标题里的不算；头部的 `title`、`summary`、`keyPoints`、`stats` 的 label 和题目都要算。glossary 自己的 `desc` 构建不查，按正文的规则写。
    - 本计划新登记的只有 `TD`、`AIME`、`KTO`、`ORPO`。
    - 正文里不要写 Design decision 9 列出的那些没登记的词。
  - 措辞（4a 终审）：
    - 乘一个小于 1 的数写「乘上 x」，不写「缩小 x 倍」；
    - 引用别的页面写「〈页面标题〉那一页」，引用本页写「本页「〈节名〉」一节」，不写「下一题」，也不用「一节」指别的页面；
    - 正文里的数学符号放进 `$…$`，代码标识符放进反引号（`grpo_loss`、`sequence_logprob`）。
  - 引用的页面标题要和页面头部的 `title` 完全一致：「PPO、DPO 与 GRPO」「PPO 细节：clip、GAE 与 value model」「KL 估计器（k1/k2/k3）与 KL 放在哪里」「DPO 变体：IPO / KTO / SimPO」「RLVR：可验证奖励的 RL」。
  - 手机上的行内代码：正文里不要写很长的行内代码。`smoke.spec.ts` 在 390 宽下检查每一页有没有横向溢出，在 1280 宽下检查维度表。
  - MDX 里组件属性不能出现 `>`（例如 `=>`、`->`）。Compare 的单元格不要以 `+ ` 开头，每格大约 14 个汉字以内。正文里公式以外不要写 `{`、`}`。
  - 任何题目和答案都不能包含 `repeat_interleave`。
- **图：**
  - 颜色只用 `src/styles/tokens.css` 的变量。文字只用 `--text`、`--text-2`、`--accent`、`--warn-text`、`--on-accent`（主色方块上的字，通用规则已经处理）。本计划没有新的文字和背景组合，`tests/unit/contrast.test.ts` 不用改。
  - CSS 只追加到 `src/styles/viz.css` 末尾，不改已有规则。类名前缀：`pcx__`（Task 1）、`klx__`（Task 3）、`dlp__`（Task 5）。
  - HTML 元素（读数、标签）要能高亮，就在自己那一节里写 `[data-hl-on]` 的规则；SVG 元素用全站的通用规则（`--link-hl` 的描边）。
  - React 组件里相邻的文字节点之间，`renderToStaticMarkup` 会插入 `<!-- -->`：一段文字里有变量时，用一个模板字符串写成一个文字节点（任务里给出的组件已经这样写了，单元测试的字符串按它写）。
  - 组件单元测试用 `renderToStaticMarkup`。E2E 只用 `toHaveText` / `toContainText` / 计数 / 属性 / 计算样式断言，不比较 HTML。
  - 每张图都要在 1280×800 和 390×844 下、亮色和暗色主题下各看一遍（Task 2、4、6 的「人工看一遍」）。
  - Compare 箭头上的 `from` 文字只有 58px 宽，写 6 个汉字以内（或两短行）。
- **修改已有文件：** 每处修改都写成「原文 / 改成」两个代码块。
  - 原文在文件里恰好出现一次，可能只是一行里的一段（例如 README 的长段落）。
  - 代码块末尾的换行只是排版，不算在原文里。
  - 用编辑工具做精确替换，不要凭印象重写整段。
  - 「末尾追加（前面空一行）」是在文件末尾先加一个空行，再加代码块的内容和一个换行。
- **网址：** 线上地址是 `/llm-knowledge/<module>/<id>/`，本地 preview 的 base 是 `/`。E2E 里写相对路径（`alignment-rl/ppo-clip-gae/`）。
- **分支与提交：** 在 `plan-5b-ppo-kl-dpo` 分支上工作，每个任务一个提交，提交信息逐字使用任务里给的。git 的用户名和 noreply 邮箱已经配好，不要改 git config。不要 push、不要合并，由控制方合并和部署。

---

## File Structure

| 文件 | 职责 | 任务 |
|---|---|---|
| `src/lib/ppo-clip.ts`、`src/components/viz/PpoClipExplorer.tsx`、`tests/unit/ppo-clip.test.tsx`（新） | ppo-clip-gae 的可调图 | 1 |
| `src/styles/viz.css`（末尾追加） | `pcx__`、`klx__`、`dlp__` 各一节 | 1、3、5 |
| `solutions/alignment-rl/ppo_clip_gae.py` + `test_ppo_clip_gae.py`（新） | GAE、白化、clip loss、value loss | 2 |
| `src/content/topics/alignment-rl/ppo-clip-gae.mdx`（新，Task 4 改） | 知识点内容 | 2、4 |
| `src/lib/kl-estimators.ts`、`src/components/viz/KlEstimatorExplorer.tsx`、`tests/unit/kl-estimators.test.tsx`（新） | kl-estimators 的可调图 | 3 |
| `solutions/alignment-rl/kl_estimators.py` + `test_kl_estimators.py`（新） | 三个估计量、精确统计、两种放法的梯度 | 4 |
| `src/content/topics/alignment-rl/kl-estimators.mdx`（新） | 知识点内容 | 4 |
| `src/lib/dpo-loss.ts`、`src/components/viz/DpoLossPanel.tsx`、`tests/unit/dpo-loss.test.tsx`（新） | dpo-variants 的 Compare 面板 | 5 |
| `solutions/alignment-rl/dpo_variants.py` + `test_dpo_variants.py`（新） | IPO、KTO、SimPO 的 loss | 6 |
| `src/content/topics/alignment-rl/dpo-variants.mdx`（新） | 知识点内容 | 6 |
| `src/content/topics/alignment-rl/ppo-dpo-grpo.mdx`（改） | 指向新页的句子、`align-k3-kl` 改短、`related` | 2、4、6 |
| `src/content/topics/alignment-rl/rlvr.mdx`、`rlhf-rlaif.mdx`、`reward-models.mdx`（改） | `related` 或一句指向 | 2、4、6 |
| `src/data/glossary.ts`（改） | 新缩写和 topic | 2、4、6 |
| `tests/e2e/ppo-clip-gae.spec.ts`、`kl-estimators.spec.ts`、`dpo-variants.spec.ts`（新） | 每个新知识点的 E2E | 2、4、6 |
| `README.md`（改） | 图组件、联动 key、现有的解法 | 1–6 |


## 预期的数字

每个任务结束时（在 a1e5bdf 的副本上按本计划逐个任务演练过，Task 6 后的全量 E2E 是 `383 passed`、`11 skipped`，约 50 秒）：

| 任务结束后 | Vitest | pytest | 页面 | E2E passed / skipped | 增量从哪来 |
|---|---|---|---|---|---|
| 开始前（a1e5bdf） | 353 | 134 | 28 | 339 / 11 | — |
| Task 1 | 363 | 134 | 28 | 339 / 11 | `ppo-clip.test.tsx` 10 个 |
| Task 2 | 363 | 152 | 29 | 353 / 11 | `test_ppo_clip_gae.py` 18 个；`ppo-clip-gae.spec.ts` 6 个 × 2 个项目 + samples 2 个 |
| Task 3 | 374 | 152 | 29 | 353 / 11 | `kl-estimators.test.tsx` 11 个 |
| Task 4 | 374 | 164 | 30 | 367 / 11 | `test_kl_estimators.py` 12 个；`kl-estimators.spec.ts` 6 个 × 2 + 2 |
| Task 5 | 382 | 164 | 30 | 367 / 11 | `dpo-loss.test.tsx` 8 个 |
| Task 6 | 382 | 173 | 31 | 383 / 11 | `test_dpo_variants.py` 9 个；`dpo-variants.spec.ts` 7 个 × 2 + 2 |

skipped 一直是 11：新的 spec 不写只在一个项目里跑的 `test.skip`（Design decision 13）。

**站点级的数字：**
- 题库：Task 2 后 108 道（概念 40、对比 19、计算 20、开放 15、手撕 14），Task 4 后 113 道（41、20、21、16、15），Task 6 后 119 道（概念 43、对比 21、计算 22、开放 17、手撕 16）。5b 加了 17 道：ppo-clip-gae 6、kl-estimators 5、dpo-variants 6，每页一道手撕题。
- 首页卡片：对齐与 RL 从「5 个知识点 · 27 题」到 Task 2 后「6 · 33」、Task 4 后「7 · 38」、Task 6 后「8 个知识点 · 44 题」；手撕代码从「15 个知识点 · 18 题」到「16 · 19」「17 · 20」「18 个知识点 · 21 题」（三页都有「手撕」一节和一道手撕题）；Transformer 不变，「11 个知识点 · 56 题」。
- E2E 里的这些数字由 `tests/e2e/content.ts` 在测试时读 `src/content` 算出，不用手改测试；Task 2、4、6 的完整检查用 `grep` 核对一次题数，Task 6 的「人工看一遍」看一次首页。


---

### Task 1: ppo-clip-gae 的图（`PpoClipExplorer`）

**推荐模型：** cheap（数据、组件、测试都给全了，照抄）

**Files:**
- Create: `src/lib/ppo-clip.ts`、`src/components/viz/PpoClipExplorer.tsx`、`tests/unit/ppo-clip.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加）、`README.md`

**Interfaces:**
- Consumes：`Explorable`（`src/components/viz/Explorable.tsx`：`label`、`params: { key, label, min, max, step?, initial, format }[]`，children 是拿到各参数当前值的 render 函数）；图元 `Board`（`width`、`height`、`label`）。
- Produces：
  - `src/lib/ppo-clip.ts`：`DUAL_C = 3`；`clipRatio(rho, eps)`；`clipObjective(rho, adv, eps, dual?)`；`clipSlope(rho, adv, eps, dual?)`；`flatZones(adv, eps, dual?)` 返回 `{ from, to, kind: 'clip' | 'dual' }[]`；`gaeWeights(lam, n, gamma = 1)`；`pcFmt(v)`（两位小数，负号用 −）；几何 `PC`、`PC_H`、`pcX`、`pcY(v, adv)`、`objectivePath(adv, eps, dual?)`、`rawPath(adv)`。
  - 组件：默认导出 `PpoClipExplorer`（四个滑块，名字是「优势的符号」「clip 范围 ε」「概率比 ρ」「GAE 的 λ」）；命名导出 `PpoClipPlots({ sign, eps, rho, lam })`，外层 `div.pcx[data-sign][data-eps][data-rho][data-lam]`。
  - 类名和 key：阴影 `rect.pcx__zone.pcx__zone--clip[data-hl="clip"]`、`rect.pcx__zone.pcx__zone--dual[data-hl="dual"]`；dual-clip 的下界 `g.pcx__dual[data-hl="dual"]`（只在 A < 0 时有）；16 根权重柱 `rect.pcx__w[data-hl="lam"][data-l][data-w]`。
  - 读数：`p[data-pcx="clip"]` 里的 `b[data-v="rho"]`、`b[data-v="obj"]`、`b[data-v="slope"]`、`span[data-v="state"]`；`p[data-pcx="gae"]` 里的 `b[data-v="lam"]`、`b[data-v="w10"]`、`b[data-v="sum"]`。图下的说明是 `p.pcx__note`。
  - Task 2 的页面和 E2E 用到这些类名、读数和滑块的名字。

- [ ] **Step 1: 写失败的单元测试**

`tests/unit/ppo-clip.test.tsx`（新建）：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import PpoClipExplorer, { PpoClipPlots } from '../../src/components/viz/PpoClipExplorer';
import { clipObjective, clipSlope, DUAL_C, flatZones, gaeWeights, objectivePath, PC, pcY } from '../../src/lib/ppo-clip';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('clipObjective', () => {
  it('A > 0: follows ρA up to 1 + ε, then stays flat at (1 + ε)A; below 1 − ε it is not clipped', () => {
    expect(clipObjective(0.5, 1, 0.2)).toBeCloseTo(0.5, 12);
    expect(clipObjective(1.1, 1, 0.2)).toBeCloseTo(1.1, 12);
    expect(clipObjective(1.5, 1, 0.2)).toBeCloseTo(1.2, 12);
    expect(clipObjective(3, 2, 0.2)).toBeCloseTo(2.4, 12);
  });
  it('A < 0: flat at (1 − ε)A below 1 − ε, follows ρA above 1 + ε without a bound, and dual-clip stops it at c·A', () => {
    expect(clipObjective(0.5, -1, 0.2)).toBeCloseTo(-0.8, 12);
    expect(clipObjective(1.5, -1, 0.2)).toBeCloseTo(-1.5, 12);
    expect(clipObjective(3.5, -1, 0.2)).toBeCloseTo(-3.5, 12);
    expect(clipObjective(3.5, -1, 0.2, DUAL_C)).toBeCloseTo(-3, 12);
    expect(clipObjective(1.5, -1, 0.2, DUAL_C)).toBeCloseTo(-1.5, 12);
    // dual-clip 只在 A < 0 时起作用
    expect(clipObjective(3.5, 1, 0.2, DUAL_C)).toBeCloseTo(1.2, 12);
  });
  it('the slope is A where the objective moves and 0 where it is flat, matching a central difference', () => {
    const h = 1e-6;
    for (const adv of [1, -1])
      for (const eps of [0.1, 0.2, 0.3, 0.4])
        for (const dual of [undefined, DUAL_C])
          for (let i = 0; i < 35; i++) {
            const r = 0.05 + i / 10; // 0.05, 0.15, …：不落在拐点上
            const fd = (clipObjective(r + h, adv, eps, dual) - clipObjective(r - h, adv, eps, dual)) / (2 * h);
            expect(clipSlope(r, adv, eps, dual)).toBeCloseTo(fd, 6);
          }
  });
});

describe('flatZones and gaeWeights', () => {
  it('the zero-gradient zones sit right of 1 + ε when A > 0, left of 1 − ε (and right of c) when A < 0', () => {
    expect(flatZones(1, 0.2)).toEqual([{ from: 1.2, to: PC.X_MAX, kind: 'clip' }]);
    expect(flatZones(-1, 0.2, DUAL_C)).toEqual([
      { from: PC.X_MIN, to: 0.8, kind: 'clip' },
      { from: 3, to: PC.X_MAX, kind: 'dual' },
    ]);
  });
  it('λ = 0 keeps only δ_t, λ = 1 weights every step equally, and the weights sum to 1/(1 − λ)', () => {
    expect(gaeWeights(0, 4)).toEqual([1, 0, 0, 0]);
    expect(gaeWeights(1, 4)).toEqual([1, 1, 1, 1]);
    expect(gaeWeights(0.95, 16)[10]).toBeCloseTo(0.5987, 4);
    expect(gaeWeights(0.95, 2000).reduce((s, w) => s + w, 0)).toBeCloseTo(20, 6);
    expect(gaeWeights(0.5, 3, 0.9)).toEqual([1, 0.45, 0.45 ** 2]);
  });
});

describe('geometry', () => {
  it('puts 0 at the bottom when A > 0 and at the top when A < 0, and refuses values off the plot', () => {
    expect(pcY(0, 1)).toBe(PC.TOP + PC.PLOT_H);
    expect(pcY(0, -1)).toBe(PC.TOP);
    expect(pcY(PC.Y_SPAN, 1)).toBe(PC.TOP);
    expect(() => pcY(-0.5, 1)).toThrow(/outside/);
    expect(() => pcY(0.5, -1)).toThrow(/outside/);
    expect(objectivePath(1, 0.2)).toBe('M30,128 L93.09,102.4 L124.63,89.6 L306,89.6');
    expect(objectivePath(-1, 0.2, DUAL_C)).toBe('M30,41.6 L93.09,41.6 L124.63,54.4 L266.57,112 L306,112');
  });
});

describe('PpoClipPlots', () => {
  it('A > 0, ρ = 1.5: one shaded clip zone right of 1 + ε, the objective is capped at 1.2 and has no gradient', () => {
    const out = renderToStaticMarkup(<PpoClipPlots sign={1} eps={0.2} rho={1.5} lam={0.95} />);
    expect(out).toContain('<div class="pcx" data-sign="1" data-eps="0.2" data-rho="1.5" data-lam="0.95">');
    expect(out).toContain('<rect class="pcx__zone pcx__zone--clip" data-hl="clip" x="124.63" y="16" width="181.37" height="112">');
    expect(out).not.toContain('pcx__zone--dual');
    expect(out).not.toContain('data-hl="dual"');
    expect(out).toContain('目标 = <b data-v="obj">1.20</b> · 对 ρ 的梯度 <b data-v="slope">0.00</b>（<span data-v="state">被 clip，梯度为 0</span>）');
    expect(count(out, /<rect class="pcx__w" data-hl="lam"/g)).toBe(16);
    expect(out).toContain('data-l="10" data-w="0.599"');
    expect(out).toContain('第 10 步的权重 <b data-v="w10">0.60</b> · 权重之和 1/(1 − λ) = <b data-v="sum">20.0</b>');
  });
  it('A < 0, ρ = 1.5: min picks the lower ρA, so the update is not clipped (the pessimistic bound)', () => {
    const out = renderToStaticMarkup(<PpoClipPlots sign={-1} eps={0.2} rho={1.5} lam={0.95} />);
    expect(out).toContain('<rect class="pcx__zone pcx__zone--clip" data-hl="clip" x="30" y="16" width="63.09" height="112">');
    expect(out).toContain('<g class="pcx__dual" data-hl="dual">');
    expect(out).toContain('>c·A，c = 3</text>');
    expect(out).toContain('目标 = <b data-v="obj">−1.50</b> · 对 ρ 的梯度 <b data-v="slope">−1.00</b>（<span data-v="state">没被 clip</span>）');
  });
  it('A < 0, ρ = 3.5: dual-clip holds the objective at c·A = −3; λ = 0 leaves only the first bar', () => {
    const out = renderToStaticMarkup(<PpoClipPlots sign={-1} eps={0.2} rho={3.5} lam={0} />);
    expect(out).toContain('<rect class="pcx__zone pcx__zone--dual" data-hl="dual" x="266.57" y="16" width="39.43" height="112">');
    expect(out).toContain('目标 = <b data-v="obj">−3.00</b> · 对 ρ 的梯度 <b data-v="slope">0.00</b>（<span data-v="state">被 dual-clip，梯度为 0</span>）');
    expect(count(out, /height="52"/g)).toBe(1);
    expect(out).toContain('第 10 步的权重 <b data-v="w10">0.00</b> · 权重之和 1/(1 − λ) = <b data-v="sum">1.0</b>');
  });
});

describe('PpoClipExplorer', () => {
  it('starts with A > 0, ε = 0.2, ρ = 1.5 and λ = 0.95', () => {
    const out = renderToStaticMarkup(<PpoClipExplorer />);
    expect(out).toContain('<div class="pcx" data-sign="1" data-eps="0.2" data-rho="1.5" data-lam="0.95">');
    for (const v of ['A &gt; 0', '0.2', '1.5', '0.95']) expect(out).toContain(`aria-valuetext="${v}"`);
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/ppo-clip.test.tsx`
Expected：失败，`Failed to resolve import`（组件和数据文件还不存在）。

- [ ] **Step 3: 实现数据和几何**

`src/lib/ppo-clip.ts`（新建）：

```ts
/**
 * ppo-clip-gae「图示」：上图是 PPO 的 clip 目标随概率比 ρ 的变化（优势 A = ±1），
 * 下图是 GAE 里往后第 l 步的 TD 误差 δ_{t+l} 的权重 (γλ)^l（LLM 里常取 γ = 1）。
 */

/** dual-clip 的下界系数 c（A < 0 时目标不低于 c·A）；Ye et al. 2020 用 c = 3 */
export const DUAL_C = 3;

/** clip(ρ, 1 − ε, 1 + ε) */
export const clipRatio = (rho: number, eps: number): number => Math.min(Math.max(rho, 1 - eps), 1 + eps);

/** PPO 的 clip 目标 min(ρA, clip(ρ)·A)；dual 给出时，A < 0 再和 dual·A 取 max（dual-clip） */
export function clipObjective(rho: number, adv: number, eps: number, dual?: number): number {
  const obj = Math.min(rho * adv, clipRatio(rho, eps) * adv);
  return dual !== undefined && adv < 0 ? Math.max(obj, dual * adv) : obj;
}

/** 目标对 ρ 的导数：没被截断时是 A；被截断（这一段是常数）时是 0。正好落在 1 ± ε 上时按没截断算 */
export function clipSlope(rho: number, adv: number, eps: number, dual?: number): number {
  if (adv > 0) return rho > 1 + eps ? 0 : adv;
  if (adv < 0) {
    if (rho < 1 - eps) return 0;
    if (dual !== undefined && rho > dual) return 0;
    return adv;
  }
  return 0;
}

/** 梯度为 0 的 ρ 区间：A > 0 时在 1 + ε 右边；A < 0 时在 1 − ε 左边，dual-clip 再加上 c 右边 */
export function flatZones(adv: number, eps: number, dual?: number): { from: number; to: number; kind: 'clip' | 'dual' }[] {
  if (adv > 0) return [{ from: 1 + eps, to: PC.X_MAX, kind: 'clip' }];
  const zones: { from: number; to: number; kind: 'clip' | 'dual' }[] = [{ from: PC.X_MIN, to: 1 - eps, kind: 'clip' }];
  if (dual !== undefined) zones.push({ from: dual, to: PC.X_MAX, kind: 'dual' });
  return zones;
}

/** GAE 的权重：往后第 l 步的 δ 乘上 (γλ)^l，l = 0 … n − 1 */
export function gaeWeights(lam: number, n: number, gamma = 1): number[] {
  return Array.from({ length: n }, (_, l) => (gamma * lam) ** l);
}

/** 两位小数，负号用 −；四舍五入成 0 的不带负号 */
export function pcFmt(v: number): string {
  const s = v.toFixed(2);
  return Number(s) === 0 ? '0.00' : s.replace('-', '−');
}

/**
 * 图的几何（SVG 坐标，y 向下）。上图横轴 ρ ∈ [X_MIN, X_MAX]，纵轴 A > 0 时是 [0, Y_SPAN]、A < 0 时是 [−Y_SPAN, 0]；
 * 下图是 BARS 根权重柱，高度 1 = BAR_H 像素。
 */
export const PC = {
  W: 320,
  X0: 30,
  X1: 306,
  X_MIN: 0,
  X_MAX: 3.5,
  Y_SPAN: 3.5,
  TOP: 16,
  PLOT_H: 112,
  GAE_TOP: 166,
  BAR_H: 52,
  BARS: 16,
  BAR_STEP: 17,
  BAR_W: 11,
} as const;
export const PC_H = PC.GAE_TOP + PC.BAR_H + 18;

export const pcX = (rho: number): number => Number((PC.X0 + ((rho - PC.X_MIN) / (PC.X_MAX - PC.X_MIN)) * (PC.X1 - PC.X0)).toFixed(2));

/** 上图的纵坐标：A > 0 时 0 在底边，A < 0 时 0 在顶边 */
export function pcY(v: number, adv: number): number {
  const lo = adv > 0 ? 0 : -PC.Y_SPAN;
  if (v < lo - 1e-9 || v > lo + PC.Y_SPAN + 1e-9) throw new Error(`pcY: ${v} is outside [${lo}, ${lo + PC.Y_SPAN}]`);
  return Number((PC.TOP + PC.PLOT_H - ((v - lo) / PC.Y_SPAN) * PC.PLOT_H).toFixed(2));
}

/** clip 目标是分段线性的：在端点和拐点（1 ± ε，dual-clip 的 c）上取值连起来就是精确的折线 */
export function objectivePath(adv: number, eps: number, dual?: number): string {
  const xs = [PC.X_MIN, 1 - eps, 1 + eps, ...(dual !== undefined && adv < 0 ? [dual] : []), PC.X_MAX];
  return xs.map((x, i) => `${i === 0 ? 'M' : 'L'}${pcX(x)},${pcY(clipObjective(x, adv, eps, dual), adv)}`).join(' ');
}

/** 不 clip 的 ρA（虚线），画到纵轴的边为止 */
export function rawPath(adv: number): string {
  return `M${pcX(PC.X_MIN)},${pcY(0, adv)} L${pcX(PC.X_MAX)},${pcY(PC.X_MAX * adv, adv)}`;
}
```

- [ ] **Step 4: 实现组件**

`src/components/viz/PpoClipExplorer.tsx`（新建）：

```tsx
import { clipObjective, clipSlope, DUAL_C, flatZones, gaeWeights, objectivePath, PC, PC_H, pcFmt, pcX, pcY, rawPath } from '../../lib/ppo-clip';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

const TICKS = [0, 1, 2, 3];
const BAR_TICKS = [0, 5, 10, 15];
const STATE = { clip: '被 clip，梯度为 0', dual: '被 dual-clip，梯度为 0', free: '没被 clip' } as const;

interface Props {
  /** 优势 A 的符号：1 或 −1 */
  sign: number;
  /** clip 范围 ε */
  eps: number;
  /** 新旧策略的概率比 ρ */
  rho: number;
  /** GAE 的 λ（γ = 1） */
  lam: number;
}

/**
 * 上图：PPO 的 clip 目标随 ρ 的变化，虚线是不 clip 的 ρA，阴影是梯度为 0 的区间；A < 0 时加上 dual-clip 的下界 c·A。
 * 下图：GAE 里往后第 l 步的 δ 的权重 λ^l。
 * 联动 key：clip（ε 截断的阴影）、dual（dual-clip 的阴影和下界线）、lam（GAE 的权重柱）。
 */
export function PpoClipPlots({ sign, eps, rho, lam }: Props) {
  const adv = sign > 0 ? 1 : -1;
  const dual = adv < 0 ? DUAL_C : undefined;
  const obj = clipObjective(rho, adv, eps, dual);
  const slope = clipSlope(rho, adv, eps, dual);
  const state = slope !== 0 ? STATE.free : dual !== undefined && rho > dual ? STATE.dual : STATE.clip;
  const weights = gaeWeights(lam, PC.BARS);
  const zero = pcY(0, adv);
  const tickY = PC.TOP + PC.PLOT_H + 11;
  const barBase = PC.GAE_TOP + PC.BAR_H;
  const name = adv > 0 ? 'A > 0' : 'A < 0';
  return (
    <div className="pcx" data-sign={adv} data-eps={eps.toFixed(1)} data-rho={rho.toFixed(1)} data-lam={lam.toFixed(2)}>
      <Board width={PC.W} height={PC_H} label={`${name}、ε = ${eps.toFixed(1)}、ρ = ${rho.toFixed(1)} 时 PPO 的 clip 目标，以及 λ = ${lam.toFixed(2)} 时 GAE 各步的权重`}>
        {flatZones(adv, eps, dual).map((z) => (
          <rect
            key={z.kind}
            className={`pcx__zone pcx__zone--${z.kind}`}
            data-hl={z.kind}
            x={pcX(z.from)}
            y={PC.TOP}
            width={Number((pcX(z.to) - pcX(z.from)).toFixed(2))}
            height={PC.PLOT_H}
          />
        ))}
        <line className="pcx__axis" x1={PC.X0} y1={zero} x2={PC.X1} y2={zero} />
        {[1 - eps, 1 + eps].map((x) => (
          <line key={x} className="pcx__eps" x1={pcX(x)} y1={PC.TOP} x2={pcX(x)} y2={PC.TOP + PC.PLOT_H} />
        ))}
        {dual !== undefined && (
          <g className="pcx__dual" data-hl="dual">
            <line x1={PC.X0} y1={pcY(dual * adv, adv)} x2={PC.X1} y2={pcY(dual * adv, adv)} />
            <text x={PC.X0 + 4} y={pcY(dual * adv, adv) - 4}>
              {`c·A，c = ${dual}`}
            </text>
          </g>
        )}
        <path className="pcx__raw" d={rawPath(adv)} />
        <path className="pcx__obj" d={objectivePath(adv, eps, dual)} />
        <circle className="pcx__dot" cx={pcX(rho)} cy={pcY(obj, adv)} r={4} />
        {TICKS.map((t) => (
          <text key={t} className="pcx__tick" x={pcX(t)} y={tickY} textAnchor="middle">
            {t}
          </text>
        ))}
        <text className="pcx__tick" x={PC.X1} y={tickY} textAnchor="end">
          ρ
        </text>
        <text className="pcx__title" x={PC.X0} y={PC.TOP - 5}>
          {`clip 目标（${name}）`}
        </text>
        <text className="pcx__title" x={PC.X0} y={PC.GAE_TOP - 6}>
          GAE：往后第 l 步的 δ 乘上 λ^l
        </text>
        {weights.map((w, l) => {
          const h = Number((w * PC.BAR_H).toFixed(2));
          return (
            <rect
              key={l}
              className="pcx__w"
              data-hl="lam"
              data-l={l}
              data-w={Number(w.toFixed(3))}
              x={PC.X0 + l * PC.BAR_STEP}
              y={Number((barBase - h).toFixed(2))}
              width={PC.BAR_W}
              height={h}
            />
          );
        })}
        <line className="pcx__axis" x1={PC.X0 - 2} y1={barBase} x2={PC.X0 + (PC.BARS - 1) * PC.BAR_STEP + PC.BAR_W + 2} y2={barBase} />
        {BAR_TICKS.map((l) => (
          <text key={l} className="pcx__tick" x={PC.X0 + l * PC.BAR_STEP + PC.BAR_W / 2} y={barBase + 11} textAnchor="middle">
            {l}
          </text>
        ))}
      </Board>
      <div className="pcx__read mono">
        <p data-pcx="clip">
          {`${name} · ρ = `}<b data-v="rho">{pcFmt(rho)}</b> · 目标 = <b data-v="obj">{pcFmt(obj)}</b> · 对 ρ 的梯度 <b data-v="slope">{pcFmt(slope)}</b>（<span data-v="state">{state}</span>）
        </p>
        <p data-pcx="gae">
          λ = <b data-v="lam">{lam.toFixed(2)}</b> · 第 10 步的权重 <b data-v="w10">{pcFmt(weights[10])}</b> · 权重之和 1/(1 − λ) = <b data-v="sum">{lam < 1 ? (1 / (1 - lam)).toFixed(1) : '∞'}</b>
        </p>
      </div>
    </div>
  );
}

/** 拖动 ρ、ε，切换优势的符号，看 clip 在哪一侧截断梯度；拖动 λ，看 GAE 的权重怎么衰减（ppo-clip-gae 页「图示」） */
export default function PpoClipExplorer() {
  return (
    <Explorable
      label="PPO 的 clip 目标和 GAE 的权重：切换优势的符号，拖动 ε、概率比 ρ 和 λ"
      params={[
        { key: 'a', label: '优势的符号', min: -1, max: 1, step: 2, initial: 1, format: (v) => (v > 0 ? 'A > 0' : 'A < 0') },
        { key: 'e', label: 'clip 范围 ε', min: 1, max: 4, initial: 2, format: (v) => (v / 10).toFixed(1) },
        { key: 'r', label: '概率比 ρ', min: 1, max: 35, initial: 15, format: (v) => (v / 10).toFixed(1) },
        { key: 'l', label: 'GAE 的 λ', min: 0, max: 20, initial: 19, format: (v) => (v / 20).toFixed(2) },
      ]}
    >
      {({ a, e, r, l }) => (
        <>
          <PpoClipPlots sign={a} eps={e / 10} rho={r / 10} lam={l / 20} />
          <p className="pcx__note">
            上图：横轴是新旧策略在这个 token 上的概率比 ρ，实线是 clip 目标 min(ρA, clip(ρ, 1 − ε, 1 + ε)·A)，A 取 +1 或 −1；虚线是不 clip 的 ρA，两条竖虚线是 1 − ε 和 1 + ε，阴影是梯度为 0 的区间。A &lt; 0 时多一条 dual-clip 的下界 c·A（c = 3）。下图：GAE 把往后第 l 步的 δ 乘上 (γλ)^l 再相加，这里 γ = 1，只画前 16 步。
          </p>
        </>
      )}
    </Explorable>
  );
}
```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/ppo-clip.test.tsx`
Expected：`Tests  10 passed (10)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- PpoClipExplorer（ppo-clip-gae 的「图示」：clip 目标和 GAE 的权重） ---------- */
.pcx .viz-svg { max-width: 460px; margin-inline: auto; }
.pcx__zone--clip { fill: var(--accent-soft); }
.pcx__zone--dual { fill: var(--warn-bg); }
.pcx__axis { stroke: var(--viz-muted); stroke-width: 1; }
.pcx__eps { stroke: var(--text-2); stroke-width: 1; stroke-dasharray: 3 2; }
.pcx__dual line { stroke: var(--warn-text); stroke-width: 1.2; stroke-dasharray: 4 3; }
.viz-svg .pcx__dual text { font-size: 9.5px; fill: var(--warn-text); }
.pcx__raw { fill: none; stroke: var(--viz-muted); stroke-width: 1; stroke-dasharray: 4 3; }
.pcx__obj { fill: none; stroke: var(--accent); stroke-width: 2; }
.pcx__dot { fill: var(--accent); stroke: var(--surface); stroke-width: 1.5; }
.pcx__w { fill: var(--accent); }
.viz-svg .pcx__tick { font-size: 9px; fill: var(--text-2); }
.viz-svg .pcx__title { font-size: 10px; font-weight: 600; }
.pcx__read { margin: 10px 0 0; font-size: 0.82rem; line-height: 1.7; }
.pcx__read p { margin: 0; }
.pcx__read b { color: var(--accent); }
.pcx__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处改动（原文在文件里恰好出现一次，都在 `src/lib/ppo-clip.ts`），跑 `npx vitest run tests/unit/ppo-clip.test.tsx`，看完改回去（文件还没提交，不能用 `git checkout` 恢复）：

1. 忘了取 min，只剩截断的一支：把 `const obj = Math.min(rho * adv, clipRatio(rho, eps) * adv);` 改成 `const obj = clipRatio(rho, eps) * adv;`。Expected：`Tests  6 failed | 4 passed (10)`（「A > 0: follows ρA up to 1 + ε, then stays flat …」、「A < 0: flat at (1 − ε)A below 1 − ε, follows ρA…」、「the slope is A where the objective moves and 0 …」、「puts 0 at the bottom when A > 0 and at the top …」、「A < 0, ρ = 1.5: min picks the lower ρA, so the …」、「A < 0, ρ = 3.5: dual-clip holds the objective a…」）。
2. dual-clip 也用在 A > 0 上：把 `return dual !== undefined && adv < 0 ? Math.max(obj, dual * adv) : obj;` 改成 `return dual !== undefined ? Math.max(obj, dual * adv) : obj;`。Expected：`Tests  2 failed | 8 passed (10)`（「A < 0: flat at (1 − ε)A below 1 − ε, follows ρA…」、「the slope is A where the objective moves and 0 …」）。
3. GAE 的权重只乘 γ，漏了 λ：把 `(gamma * lam) ** l` 改成 `gamma ** l`。Expected：`Tests  3 failed | 7 passed (10)`（「λ = 0 keeps only δ_t, λ = 1 weights every step …」、「A > 0, ρ = 1.5: one shaded clip zone right of 1…」、「A < 0, ρ = 3.5: dual-clip holds the objective a…」）。
4. A > 0 的阴影画到了 1 − ε 左边：把 `if (adv > 0) return [{ from: 1 + eps, to: PC.X_MAX, kind: 'clip' }];` 改成 `if (adv > 0) return [{ from: PC.X_MIN, to: 1 - eps, kind: 'clip' }];`。Expected：`Tests  2 failed | 8 passed (10)`（「the zero-gradient zones sit right of 1 + ε when…」、「A > 0, ρ = 1.5: one shaded clip zone right of 1…」）。

恢复后再跑一次，`Tests  10 passed (10)`。

- [ ] **Step 8: README**

`README.md`，「各知识点的图」那一组，在 `StepScores` 之后加一条：

原文：

```markdown
  - `StepScores`（prm-orm 的 Compare 面板，静态）：`<StepScores kind="orm|prm" />`，同一条 5 步、第 3 步算错的解答：ORM 给整条一个分；PRM 给每一步一个分并取 min 聚合，右边两列是 8 次续写的成功次数和由此得到的硬标签。数据和聚合函数在 `src/lib/step-scores.ts`。
```

改成：

```markdown
  - `StepScores`（prm-orm 的 Compare 面板，静态）：`<StepScores kind="orm|prm" />`，同一条 5 步、第 3 步算错的解答：ORM 给整条一个分；PRM 给每一步一个分并取 min 聚合，右边两列是 8 次续写的成功次数和由此得到的硬标签。数据和聚合函数在 `src/lib/step-scores.ts`。
  - `PpoClipExplorer`（ppo-clip-gae）：Explorable，切换优势的符号，拖动 clip 范围 ε、概率比 ρ 和 GAE 的 λ；画图的是 `PpoClipPlots`（`sign`、`eps`、`rho`、`lam`），上面是 clip 目标随 ρ 的折线和梯度为 0 的区间（A < 0 时加上 dual-clip 的下界），下面是 GAE 前 16 步的权重 λ^l。数据和几何在 `src/lib/ppo-clip.ts`。
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  363 passed (363)`；pytest `134 passed`；`28 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`339 passed`、`11 skipped`（还没有页面用这张图）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/ppo-clip.ts src/components/viz/PpoClipExplorer.tsx tests/unit/ppo-clip.test.tsx src/styles/viz.css README.md
git commit -m "feat: PpoClipExplorer for the PPO clip objective and the GAE weights"
```


---

### Task 2: ppo-clip-gae 知识点（GAE、clip loss、value loss 的 PyTorch 解法 + 页面 + E2E）

**推荐模型：** standard（内容完整，照抄；有解法、pytest、缩写和两边的 `related`）

**Files:**
- Create: `solutions/alignment-rl/ppo_clip_gae.py`、`solutions/alignment-rl/test_ppo_clip_gae.py`、`tests/e2e/ppo-clip-gae.spec.ts`、`src/content/topics/alignment-rl/ppo-clip-gae.mdx`
- Modify: `src/data/glossary.ts`（`GAE` 的 topic、`TD`、`AIME`）、`src/content/topics/alignment-rl/ppo-dpo-grpo.mdx`（`related` 和 `align-ppo-gae` 的一句指向）、`src/content/topics/alignment-rl/rlvr.mdx`（`related`）、`README.md`

**Interfaces:**
- Consumes：Task 1 的 `PpoClipExplorer`（`@/components/viz/PpoClipExplorer`，页面上 `client:visible`）；`AnnotatedCode`（`src="alignment-rl/ppo_clip_gae.py" region="main"`）；`ppo_dpo_grpo.py` 已有的 `grpo_loss(logp, old_logp, ref_logp, adv, mask, beta=…)`（测试里做对照）。
- Produces：
  - `ppo_clip_gae.py`：`gae(rewards, values, mask, gamma=1.0, lam=0.95)` 返回 `(adv, returns)`；`whiten(x, mask, eps=1e-8)`；`ppo_clip_loss(logp, old_logp, adv, mask, clip_eps=0.2, dual_clip=None)`；`value_loss(values, old_values, returns, mask, clip_eps=0.2)`。行尾 `@hl:lam`、`@hl:clip`、`@hl:dual` 各一行。
  - 页面 `/alignment-rl/ppo-clip-gae/`，标题「PPO 细节：clip、GAE 与 value model」，章节是 直觉 / 图示 / 推导 / 手撕。
  - 6 道题：`ppo-clip-cases`（概念）、`ppo-gae-compare`（对比）、`ppo-gae-calc`（计算）、`ppo-value-side`（概念）、`ppo-long-cot`（开放）、`ppo-impl`（手撕）。
  - 论文 11 篇。`related: [ppo-dpo-grpo, rlvr]`，Task 4 加 kl-estimators。
  - ppo-dpo-grpo 变成 `[zero-fsdp, rlhf-rlaif, reward-models, rlvr, ppo-clip-gae]`，rlvr 变成 `[rlhf-rlaif, reward-models, prm-orm, ppo-dpo-grpo, ppo-clip-gae]`。
  - glossary：`GAE` 的 topic 是 ppo-clip-gae；新的 `TD`、`AIME` 没有 topic。

- [ ] **Step 1: 写失败的 pytest**

`solutions/alignment-rl/test_ppo_clip_gae.py`（新建）：

```python
import pytest
import torch

from ppo_clip_gae import gae, ppo_clip_loss, value_loss, whiten
from ppo_dpo_grpo import grpo_loss


def rand(*shape, seed=0):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def t(*rows):
    return torch.tensor(rows, dtype=torch.float32)


# 本页「推导」一节的例子：3 个 token，只有最后一个拿到 reward 1
R, V, M = t([0.0, 0.0, 1.0]), t([0.5, 0.6, 0.8]), t([1.0, 1.0, 1.0])


@pytest.mark.parametrize(
    "lam, adv",
    [
        (0.0, [0.1, 0.2, 0.2]),  # 只看一步：A_t = δ_t
        (0.5, [0.25, 0.3, 0.2]),
        (1.0, [0.5, 0.4, 0.2]),  # 蒙特卡洛回报 1 减去 V(s_t)
    ],
)
def test_gae_on_the_page_example(lam, adv):
    a, ret = gae(R, V, M, gamma=1.0, lam=lam)
    torch.testing.assert_close(a, t(adv))
    torch.testing.assert_close(ret, t(adv) + V)


def test_lambda_half_returns_on_the_page_example():
    _, ret = gae(R, V, M, gamma=1.0, lam=0.5)
    torch.testing.assert_close(ret, t([0.75, 0.9, 1.0]))


@pytest.mark.parametrize("gamma, lam", [(1.0, 0.95), (0.9, 0.7), (0.99, 0.0), (0.8, 1.0)])
def test_gae_matches_the_weighted_sum_of_td_errors(gamma, lam):
    T = 6
    r, v = rand(1, T, seed=1), rand(1, T, seed=2)
    a, _ = gae(r, v, torch.ones(1, T), gamma=gamma, lam=lam)
    v_next = torch.cat([v[0, 1:], torch.zeros(1)])
    delta = r[0] + gamma * v_next - v[0]
    expected = torch.stack([sum((gamma * lam) ** l * delta[s + l] for l in range(T - s)) for s in range(T)])
    torch.testing.assert_close(a[0], expected)


def test_lambda_one_is_the_discounted_return_minus_the_value():
    T, gamma = 5, 0.9
    r, v = rand(1, T, seed=3), rand(1, T, seed=4)
    a, _ = gae(r, v, torch.ones(1, T), gamma=gamma, lam=1.0)
    mc = torch.stack([sum(gamma ** l * r[0, s + l] for l in range(T - s)) for s in range(T)])
    torch.testing.assert_close(a[0], mc - v[0])


def test_padding_does_not_leak_into_the_advantages():
    # 两条回答，长度 3 和 5；padding 位置填上乱七八糟的 reward 和 value
    r, v = rand(2, 5, seed=5), rand(2, 5, seed=6)
    mask = t([1, 1, 1, 0, 0], [1, 1, 1, 1, 1])
    r2, v2 = r.clone(), v.clone()
    r2[0, 3:] = 100.0
    v2[0, 3:] = -50.0
    a, ret = gae(r2, v2, mask, gamma=1.0, lam=0.95)
    alone, alone_ret = gae(r[:1, :3], v[:1, :3], torch.ones(1, 3), gamma=1.0, lam=0.95)
    torch.testing.assert_close(a[0, :3], alone[0])
    torch.testing.assert_close(ret[0, :3], alone_ret[0])
    torch.testing.assert_close(a[0, 3:], torch.zeros(2))
    torch.testing.assert_close(ret[0, 3:], torch.zeros(2))


def test_whiten_uses_only_the_valid_tokens():
    x = rand(2, 4, seed=7)
    mask = t([1, 1, 1, 0], [1, 1, 0, 0])
    x2 = x.clone()
    x2[0, 3] = 1000.0
    w = whiten(x2, mask)
    valid = w[mask > 0]
    assert abs(valid.mean().item()) < 1e-6
    assert abs(valid.pow(2).mean().item() - 1.0) < 1e-4
    torch.testing.assert_close(w[mask == 0], torch.zeros(3))
    torch.testing.assert_close(w, whiten(x, mask))


def ratio_grad(rhos, advs, **kw):
    # 每个 token 一个概率比 ρ 和优势 A；返回 loss 和 loss 对 log π 的梯度
    old = torch.zeros(1, len(rhos))
    logp = torch.tensor([rhos]).log().requires_grad_()
    loss = ppo_clip_loss(logp, old, torch.tensor([advs]), torch.ones(1, len(rhos)), **kw)
    loss.backward()
    return loss.item(), logp.grad[0].tolist()


def test_clip_zeroes_the_gradient_only_in_the_favourable_direction():
    # A > 0：ρ = 1.5 越过 1 + ε，被 clip；ρ = 0.5 没被 clip
    # A < 0：ρ = 0.5 越过 1 − ε，被 clip；ρ = 1.5 没被 clip（越变越差的方向不截断）
    loss, g = ratio_grad([1.5, 0.5, 1.5, 0.5], [1.0, 1.0, -1.0, -1.0])
    assert loss == pytest.approx(-(1.2 + 0.5 - 1.5 - 0.8) / 4)
    assert g == pytest.approx([0.0, -0.5 / 4, 1.5 / 4, 0.0])


def test_dual_clip_bounds_the_objective_for_negative_advantages():
    # ρ = 5、A = −1：不加 dual-clip 时目标是 −5，梯度不为 0
    loss, g = ratio_grad([5.0], [-1.0])
    assert loss == pytest.approx(5.0) and g == pytest.approx([5.0])
    # c = 3：目标变成 −3，梯度为 0；A > 0 不受影响
    loss, g = ratio_grad([5.0], [-1.0], dual_clip=3.0)
    assert loss == pytest.approx(3.0) and g == pytest.approx([0.0])
    assert ratio_grad([5.0], [1.0], dual_clip=3.0) == ratio_grad([5.0], [1.0])
    # ρ 在 c 以内时和不加一样
    assert ratio_grad([2.0], [-1.0], dual_clip=3.0) == ratio_grad([2.0], [-1.0])


def test_clip_loss_ignores_padding():
    logp, old, adv = rand(2, 4, seed=8) * 0.3, rand(2, 4, seed=9) * 0.3, rand(2, 4, seed=10)
    mask = t([1, 1, 1, 0], [1, 1, 0, 0])
    logp2 = logp.clone()
    logp2[mask == 0] = 9.0
    torch.testing.assert_close(ppo_clip_loss(logp2, old, adv, mask), ppo_clip_loss(logp, old, adv, mask))
    kept = mask > 0
    torch.testing.assert_close(ppo_clip_loss(logp, old, adv, mask), ppo_clip_loss(logp[kept][None], old[kept][None], adv[kept][None], torch.ones(1, 5)))


def test_equal_lengths_and_no_kl_give_the_grpo_loss():
    logp, old = rand(3, 4, seed=11) * 0.3, rand(3, 4, seed=12) * 0.3
    adv = rand(3, seed=13)
    mask = torch.ones(3, 4)
    expected = grpo_loss(logp, old, logp, adv, mask, beta=0.0)
    torch.testing.assert_close(ppo_clip_loss(logp, old, adv[:, None].expand(3, 4), mask), expected)


@pytest.mark.parametrize(
    "v, loss, grad",
    [
        (0.1, 0.5 * 0.81, -0.9),  # 离旧值不到 ε：两支相等，正常回归
        (0.5, 0.5 * 0.64, 0.0),  # 朝回报走过了 ε：取到截断的一支 (0.2 − 1)²，梯度为 0
        (-0.5, 0.5 * 2.25, -1.5),  # 背离回报：不截断的一支更大，梯度把它拉回来
    ],
)
def test_value_clip_keeps_the_larger_error(v, loss, grad):
    values = torch.tensor([[v]], requires_grad=True)
    out = value_loss(values, torch.zeros(1, 1), torch.ones(1, 1), torch.ones(1, 1), clip_eps=0.2)
    out.backward()
    assert out.item() == pytest.approx(loss)
    assert values.grad.item() == pytest.approx(grad)
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py`
Expected：`test_ppo_clip_gae.py` 收集失败，`ModuleNotFoundError: No module named 'ppo_clip_gae'`。

- [ ] **Step 3: 实现**

`solutions/alignment-rl/ppo_clip_gae.py`（新建）：

```python
"""PPO 的细节（PyTorch）：带 mask 的 GAE、优势白化、clip 目标（可选 dual-clip）和带 clip 的 value loss。"""

import torch


# @region:main
def gae(rewards, values, mask, gamma=1.0, lam=0.95):
    # rewards / values / mask: (B, T)，只含回答部分；values[:, t] = V(s_t)；mask 有效 token 为 1，右侧 padding 为 0
    # 💡 RLHF 里每个 token 的 reward 是 −β 乘上 KL 的估计，最后一个有效 token 再加上 reward model 的分数
    # @step:1 从后往前递推：δ_t = r_t + γ V(s_{t+1}) − V(s_t)，A_t = δ_t + γλ A_{t+1}
    B, T = rewards.shape
    adv = torch.zeros_like(rewards)
    next_value = rewards.new_zeros(B)
    next_adv = rewards.new_zeros(B)
    for t in reversed(range(T)):
        m = mask[:, t]
        delta = rewards[:, t] + gamma * next_value - values[:, t]
        adv_t = (delta + gamma * lam * next_adv) * m  # @hl:lam
        adv[:, t] = adv_t
        # ⚠️ 乘上 mask：最后一个有效 token 的 V(s_{t+1}) 取 0，不能拿 padding 位置的 value 来自举
        next_value = values[:, t] * m
        next_adv = adv_t
    returns = (adv + values) * mask  # value model 的回归目标（λ-return）
    return adv, returns


def whiten(x, mask, eps=1e-8):
    # @step:2 优势白化：只用有效 token 算均值和方差，padding 位置输出 0
    n = mask.sum()
    mean = (x * mask).sum() / n
    var = (((x - mean) * mask) ** 2).sum() / n
    return (x - mean) * torch.rsqrt(var + eps) * mask


def ppo_clip_loss(logp, old_logp, adv, mask, clip_eps=0.2, dual_clip=None):
    # logp / old_logp / adv / mask: (B, T)；old_logp 是采样时的策略给的 log-prob，不带梯度
    # @step:3 clip 目标：min(ρA, clip(ρ, 1 − ε, 1 + ε)A)，ρ 越过边界且还在朝有利方向走时，梯度为 0
    ratio = torch.exp(logp - old_logp)
    obj = torch.min(ratio * adv, ratio.clamp(1 - clip_eps, 1 + clip_eps) * adv)  # @hl:clip
    if dual_clip is not None:
        # 💡 dual-clip（1912.09729）：A < 0 时 min 取到 ρA，ρ 很大时没有下界；再和 c 乘上 A 取 max，论文里 c = 3
        obj = torch.where(adv < 0, torch.max(obj, dual_clip * adv), obj)  # @hl:dual
    # ⚠️ 对有效 token 求平均：padding 不进分子，也不进分母
    return -(obj * mask).sum() / mask.sum()


def value_loss(values, old_values, returns, mask, clip_eps=0.2):
    # @step:4 value clip：新的 V 离采样时的 V 超过 ε 时，用截断后的值算误差，和不截断的取大的那个
    v_clipped = old_values + (values - old_values).clamp(-clip_eps, clip_eps)
    loss = torch.max((values - returns) ** 2, (v_clipped - returns) ** 2)
    # ⚠️ 取 max 是悲观的：V 朝回报走得太远时取到截断的一支，梯度为 0；2006.05990 在它的 5 个连续控制环境上发现 value clip 无论阈值取多少都有害
    return 0.5 * (loss * mask).sum() / mask.sum()
# @endregion
```

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm run test:py`
Expected：`152 passed`（新的 18 个：参数化的测试按每组参数各算一个）。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处改动（原文在文件里恰好出现一次，都在 `solutions/alignment-rl/ppo_clip_gae.py`），跑 `npm run test:py`，看完改回去（文件还没提交，不能用 `git checkout` 恢复）：

1. 最后一个有效 token 拿 padding 位置的 value 自举：把 `next_value = values[:, t] * m` 改成 `next_value = values[:, t]`。Expected：`1 failed, 151 passed`（`test_padding_does_not_leak_into_the_advantages`）。
2. 递推漏了 λ：把 `adv_t = (delta + gamma * lam * next_adv) * m` 改成 `adv_t = (delta + gamma * next_adv) * m`。Expected：`6 failed, 146 passed`（`test_gae_on_the_page_example[0.0-adv0]`、`test_gae_on_the_page_example[0.5-adv1]`、`test_lambda_half_returns_on_the_page_example`、`test_gae_matches_the_weighted_sum_of_td_errors[1.0-0.95]`、`test_gae_matches_the_weighted_sum_of_td_errors[0.9-0.7]`、`test_gae_matches_the_weighted_sum_of_td_errors[0.99-0.0]`）。
3. 忘了取 min：把 `obj = torch.min(ratio * adv, ratio.clamp(1 - clip_eps, 1 + clip_eps) * adv)` 改成 `obj = ratio.clamp(1 - clip_eps, 1 + clip_eps) * adv`。Expected：`3 failed, 149 passed`（`test_clip_zeroes_the_gradient_only_in_the_favourable_direction`、`test_dual_clip_bounds_the_objective_for_negative_advantages`、`test_equal_lengths_and_no_kl_give_the_grpo_loss`）。
4. value clip 取 min：把 `loss = torch.max((values - returns) ** 2, (v_clipped - returns) ** 2)` 改成 `loss = torch.min((values - returns) ** 2, (v_clipped - returns) ** 2)`。Expected：`2 failed, 150 passed`（`test_value_clip_keeps_the_larger_error[0.5-0.32-0.0]`、`test_value_clip_keeps_the_larger_error[-0.5-1.125--1.5]`）。
5. 白化的均值把 padding 也算进去：把 `mean = (x * mask).sum() / n` 改成 `mean = x.mean()`。Expected：`1 failed, 151 passed`（`test_whiten_uses_only_the_valid_tokens`）。
6. dual-clip 不分 A 的符号：把 `obj = torch.where(adv < 0, torch.max(obj, dual_clip * adv), obj)` 改成 `obj = torch.max(obj, dual_clip * adv)`。Expected：`1 failed, 151 passed`（`test_dual_clip_bounds_the_objective_for_negative_advantages`）。

恢复后再跑一次，`152 passed`。

- [ ] **Step 6: 写失败的 E2E**

`tests/e2e/ppo-clip-gae.spec.ts`（新建）：

```ts
import { expect, test } from '@playwright/test';
import { expectFiguresFit, hydrate, point } from './viz-helpers';

const URL = 'alignment-rl/ppo-clip-gae/';
const CODE = 'figure.ac';

test('the implementation shows GAE, whitening, the clip loss and the value loss in four steps', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/alignment-rl/ppo_clip_gae.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def gae(rewards, values, mask, gamma=1.0, lam=0.95):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(5);
  await expect(code.locator('.ac__mark--warn')).toHaveCount(3);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(2);
  // GAE 递推、clip、dual-clip 三行和图示联动；对比题链回图示
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
});

test('the clip explorer: the flat side follows the sign of A, dual-clip bounds A < 0, λ sets the GAE weights', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  // 初始：A > 0、ε = 0.2、ρ = 1.5、λ = 0.95
  await expect(fig.locator('.pcx')).toHaveAttribute('data-sign', '1');
  await expect(fig.locator('.pcx__zone')).toHaveCount(1);
  await expect(fig.locator('.pcx__dual')).toHaveCount(0);
  await expect(fig.locator('.pcx__w')).toHaveCount(16);
  await expect(v('obj')).toHaveText('1.20');
  await expect(v('slope')).toHaveText('0.00');
  await expect(v('state')).toHaveText('被 clip，梯度为 0');
  await expect(v('w10')).toHaveText('0.60');
  await expect(v('sum')).toHaveText('20.0');

  const eps = fig.getByRole('slider', { name: 'clip 范围 ε' });
  await eps.focus();
  await eps.press('ArrowRight'); // 0.3
  await expect(eps).toHaveAttribute('aria-valuetext', '0.3');
  await expect(v('obj')).toHaveText('1.30');

  const sign = fig.getByRole('slider', { name: '优势的符号' });
  await sign.focus();
  await sign.press('Home'); // A < 0：ρ = 1.5 在变差的一侧，不截断
  await expect(sign).toHaveAttribute('aria-valuetext', 'A < 0');
  await expect(fig.locator('.pcx__zone')).toHaveCount(2);
  await expect(fig.locator('.pcx__dual')).toHaveCount(1);
  await expect(v('obj')).toHaveText('−1.50');
  await expect(v('slope')).toHaveText('−1.00');
  await expect(v('state')).toHaveText('没被 clip');

  const rho = fig.getByRole('slider', { name: '概率比 ρ' });
  await rho.focus();
  await rho.press('End'); // 3.5：被 dual-clip 的下界 c·A 截住
  await expect(v('obj')).toHaveText('−3.00');
  await expect(v('state')).toHaveText('被 dual-clip，梯度为 0');
  await rho.press('Home'); // 0.1：越过 1 − ε
  await expect(v('obj')).toHaveText('−0.70');
  await expect(v('state')).toHaveText('被 clip，梯度为 0');

  const lam = fig.getByRole('slider', { name: 'GAE 的 λ' });
  await lam.focus();
  await lam.press('Home'); // λ = 0：只剩一步的 TD 误差
  await expect(v('w10')).toHaveText('0.00');
  await expect(v('sum')).toHaveText('1.0');
  await lam.press('End'); // λ = 1：蒙特卡洛回报
  await expect(v('w10')).toHaveText('1.00');
  await expect(v('sum')).toHaveText('∞');
  expect(errors).toEqual([]);
});

test('the clip, dual-clip and GAE lines of the code light up their parts of the figure', async ({ page }, info) => {
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  // dual-clip 的下界只在 A < 0 时画出来
  const sign = fig.getByRole('slider', { name: '优势的符号' });
  await sign.focus();
  await sign.press('Home');
  const code = page.locator(CODE);
  const cases = [
    { key: 'clip', parts: '.pcx__zone--clip', n: 1 },
    { key: 'dual', parts: '.pcx__zone--dual, .pcx__dual', n: 2 },
    { key: 'lam', parts: '.pcx__w', n: 16 },
  ];
  for (const c of cases) {
    const line = code.locator(`.ac__ln[data-hl="${c.key}"]`);
    await expect(line, c.key).toHaveCount(1);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), info.project.name === 'mobile');
    await expect(fig.locator(`:is(${c.parts})[data-hl-on]`), c.key).toHaveCount(c.n);
    // 图里的部分 + 代码行
    await expect(page.locator('[data-hl-on]'), c.key).toHaveCount(c.n + 1);
  }
});

test('test mode hides the clip step until revealed', async ({ page }) => {
  await page.goto(URL);
  const step3 = page.locator(`${CODE} .ac__seg[data-step="3"]`);
  const reveal3 = page.locator(`${CODE} [data-ac-reveal][aria-controls$="-s3"]`);
  await page.getByRole('button', { name: '自测' }).click();
  await expect(step3).toBeHidden();
  await expect(reveal3).toHaveText('第 3 步：clip 目标：min(ρA, clip(ρ, 1 − ε, 1 + ε)A)，ρ 越过边界且还在朝有利方向走时，梯度为 0 · 点击显示');
  await reveal3.click();
  await expect(step3).toBeVisible();
  await expect(step3).toContainText('torch.where(adv < 0, torch.max(obj, dual_clip * adv), obj)');
});

test('the glossary sends GAE to this page and explains TD and AIME here', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('#gl-gae .gl-pop__link')).toHaveCount(0); // 当前页就是详解
  await expect(page.locator('#gl-td')).toHaveCount(1);
  await expect(page.locator('#gl-aime')).toHaveCount(1);
  await page.goto('alignment-rl/ppo-dpo-grpo/');
  await expect(page.locator('#gl-gae .gl-pop__link')).toHaveAttribute('href', /\/alignment-rl\/ppo-clip-gae\/$/);
});

test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});
```

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/ppo-clip-gae.spec.ts`
Expected：`28 page(s) built`；页面还不存在，`12 failed`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 7: 写页面**

`src/content/topics/alignment-rl/ppo-clip-gae.mdx`（新建）：

````mdx
---
title: PPO 细节：clip、GAE 与 value model
module: alignment-rl
order: 4
summary: PPO 的 clip 目标在概率比越过 1 ± ε、且还在朝有利方向走时把梯度截成 0；GAE 用 λ 在偏差和方差之间折中；value model 的初始化、loss 和 clip 决定了 PPO 在长回答上能不能训稳
keyPoints:
  - clip 目标 $\min\big(\rho A,\ \text{clip}(\rho, 1-\varepsilon, 1+\varepsilon)A\big)$ 只截一边：$A > 0$ 时截 $\rho > 1+\varepsilon$，$A < 0$ 时截 $\rho < 1-\varepsilon$；往变差的方向走，梯度一直都在
  - $A < 0$ 而 $\rho$ 很大时，目标 $\rho A$ 没有下界；dual-clip（1912.09729）再和 $cA$ 取 max，论文里 $c = 3$
  - GAE 的 $\hat A_t = \sum_l (\gamma\lambda)^l \delta_{t+l}$，从后往前递推：$\lambda = 0$ 只用一步的 TD 误差，$\lambda = 1$ 是蒙特卡洛回报减去 $V(s_t)$
  - RLHF 里每个 token 的 reward 是 KL 惩罚，reward model 的分数只加在最后一个 token 上；InstructGPT 的 value model 从 reward model 初始化
  - 2503.01491 把长思维链上 PPO 的失败归到 value model 的初始化偏差和奖励沿长序列的衰减，用 value 预训练和「policy、value 用不同的 λ」来修
stats:
  - { value: "ε = 0.2", label: "PPO 论文的对比里 clip 范围最好的取值；dual-clip 的论文用 ε = 0.2、c = 3" }
  - { value: "1/(1 − λ)", label: "γ = 1 时 GAE 各步权重之和，λ = 0.95 时是 20" }
  - { value: "0.25 / 0.3 / 0.2", label: "本页例子里 λ = 0.5 时三个 token 的优势" }
questions:
  - id: ppo-clip-cases
    type: 概念
    q: PPO 的 clip 目标在什么情况下梯度为 0？$A > 0$ 和 $A < 0$ 各截哪一边？dual-clip 又是为了什么？
    a: |
      记 $\rho = \pi_\theta(a|s)/\pi_{\theta_\text{old}}(a|s)$，目标是 $\min\big(\rho A,\ \text{clip}(\rho, 1-\varepsilon, 1+\varepsilon)A\big)$。对 $\rho$ 求导，没被截断时是 $A$，被截断时是 0：

      - **$A > 0$**（这个 token 比平均好，要提高它的概率）：$\rho > 1+\varepsilon$ 时取到常数 $(1+\varepsilon)A$，梯度为 0，不再继续提高；$\rho < 1-\varepsilon$ 时 min 取的是 $\rho A$，梯度还在，概率掉下去了可以拉回来。
      - **$A < 0$**（要压低它的概率）：$\rho < 1-\varepsilon$ 时取到常数 $(1-\varepsilon)A$，梯度为 0；$\rho > 1+\varepsilon$ 时 min 取的是 $\rho A$，梯度还在。

      所以 clip 只截「已经朝有利方向走够了」的那一边；往变差的方向走（好的 token 概率下降、坏的 token 概率上升），梯度一直都在。取 min 让目标总是不超过不截断的 $\rho A$，是一个悲观的下界：不让在同一批数据上反复更新的 policy 因为高估了收益而走得太远。

      **dual-clip**（1912.09729）：$A < 0$ 时，$\rho$ 越大，$\rho A$ 越负，没有下界。这篇论文在王者荣耀上做大规模分布式训练，数据来自各种旧版本的策略，$\rho$ 可能非常大，作者说这会带来很大、没有上界的方差。做法是 $A < 0$ 时再和 $cA$ 取 max：

      $$\max\Big(\min\big(\rho A,\ \text{clip}(\rho, 1-\varepsilon, 1+\varepsilon)A\big),\ cA\Big),\qquad c > 1$$

      $\rho > c$ 时目标是常数 $cA$，梯度为 0。论文里 $\varepsilon = 0.2$、$c = 3$。$A > 0$ 时不需要：$\rho$ 大的那一边已经被 $1 + \varepsilon$ 截住了。

      追问：clip 只看被采样到的那个 token 的概率比，不是真正的信任域。2602.04879 认为它是策略差异的单样本估计，对低概率的 token 罚得过重、对高概率的 token 约束不足，提出直接约束两个分布之间的差异（全变差或 KL），并给出 Binary 和 Top-K 两种省显存的近似。训练时可以监控被 clip 的 token 比例。
  - id: ppo-gae-compare
    type: 对比
    q: 对照本页「图示」一节，把 GAE 的 λ 从 0 拉到 1，往后各步的 TD 误差的权重怎么变？λ = 0、0.95、1 各意味着什么？
    a: |
      $\gamma = 1$ 时，$\hat A_t = \sum_{l \ge 0} \lambda^l \delta_{t+l}$，图下半部分的第 $l$ 根柱子就是 $\lambda^l$：

      - **$\lambda = 0$**：只剩第 0 根，$\hat A_t = \delta_t = r_t + V(s_{t+1}) - V(s_t)$。方差最小，但优势准不准全看 $V$：$V$ 估错多少，优势就偏多少。
      - **$\lambda = 0.95$**：权重按 $0.95^l$ 衰减，第 10 步还有 0.60，权重之和 $1/(1-\lambda) = 20$。偏差和方差的折中，PPO 的常用取值。
      - **$\lambda = 1$**：所有柱子都是 1，中间的 $V$ 全部抵消，$\hat A_t = \sum_l r_{t+l} - V(s_t)$，就是蒙特卡洛回报减去 baseline。对 $V$ 的误差没有偏差，但把后面所有 reward 的噪声都加了进来，方差最大。

      LLM 的 RLHF 里 reward model 的分数只在最后一个 token 上。它对前面第 $l$ 个 token 的优势的直接贡献是 $\lambda^l$：$\lambda = 0.95$ 时，离结尾 100 个 token 只剩 $0.95^{100} \approx 0.006$，其余要靠 $V$ 传回来。这就是长回答上 $\lambda < 1$ 的问题（见本页「面试追问」一节）：`VC-PPO`（2503.01491）让 value model 的回归目标用 $\lambda = 1$，policy 的优势仍用 0.95；`VAPO`（2504.05118）让 policy 的 $\lambda$ 随回答长度 $l$ 变化，$\lambda = 1 - 1/(\alpha l)$，$\alpha = 0.05$。
  - id: ppo-gae-calc
    type: 计算
    q: 一条 3 个 token 的回答，$\gamma = 1$，只有最后一个 token 拿到 reward 1（不计 KL），value model 给出 $V = 0.5, 0.6, 0.8$。分别用 $\lambda = 0$、0.5、1 算每个 token 的优势和 value model 的回归目标。
    a: |
      先算 TD 误差，最后一个 token 之后没有状态，$V(s_3) = 0$：

      $$\delta_0 = 0 + 0.6 - 0.5 = 0.1,\qquad \delta_1 = 0 + 0.8 - 0.6 = 0.2,\qquad \delta_2 = 1 + 0 - 0.8 = 0.2$$

      从后往前递推 $\hat A_t = \delta_t + \lambda\hat A_{t+1}$：

      - **$\lambda = 0$**：$\hat A = \delta = (0.1,\ 0.2,\ 0.2)$。
      - **$\lambda = 0.5$**：$\hat A_2 = 0.2$，$\hat A_1 = 0.2 + 0.5 \times 0.2 = 0.3$，$\hat A_0 = 0.1 + 0.5 \times 0.3 = 0.25$。
      - **$\lambda = 1$**：$\hat A = (0.5,\ 0.4,\ 0.2)$，正好是回报 1 减去 $V$。

      value model 的回归目标是 $\hat A_t + V(s_t)$：$\lambda = 0$ 时是一步的 TD 目标 $(0.6,\ 0.8,\ 1.0)$，$\lambda = 0.5$ 时是 $(0.75,\ 0.9,\ 1.0)$，$\lambda = 1$ 时都是 1。

      再算一步 clip：$\varepsilon = 0.2$，第一个 token 的优势取 $\lambda = 0.5$ 的 0.25。更新几步以后 $\rho = 1.3$，$\min(1.3 \times 0.25,\ 1.2 \times 0.25) = 0.3$，取到截断的一支，这个 token 不再有梯度。

      本页「手撕」一节的测试锁定了这三组优势和 $\lambda = 0.5$ 的回归目标。
  - id: ppo-value-side
    type: 概念
    q: 用 PPO 做 RLHF 时，每个 token 的 reward 怎么给？value model 怎么初始化、怎么训练？value loss 为什么有时也要 clip？
    a: |
      **reward。** 最后一个 token 拿到 reward model 的分数，每个 token 都扣掉 KL 惩罚：

      $$r_t = \mathbb{1}[t = T]\; r_\phi(x, y) - \beta\log\frac{\pi_{\theta_\text{old}}(y_t \mid s_t)}{\pi_\text{ref}(y_t \mid s_t)}$$

      KL 用采样时的策略算，不带梯度，进入 GAE 之后才影响优势。2403.17031 在摘要任务上复现 RLHF 时整理了这类细节：reward model 的分数取在结束符那个 token 上；没有生成结束符的回答直接给一个常数 −1 的分数；KL 系数 $\beta = 0.05$；在 RL 之前给 reward model 加一个偏置，让数据集里参考摘要的平均分是 0。

      **value model。** InstructGPT 从 reward model 初始化 value model（2403.17031 也这样做），因为 reward model 已经会给整条回答打分；但它只在最后一个 token 上训练过，前面的前缀该打多少分，要 value model 在 RL 里自己学。回归目标是 $\hat A_t + V_\text{old}(s_t)$（λ-return），优势在一个 batch 的有效 token 上做白化（减均值、除以标准差）。

      **value clip。** 新的 $V$ 离采样时的 $V_\text{old}$ 超过 $\varepsilon$ 时，用截断后的值算误差，两个误差取大的：

      $$\mathcal L_V = \tfrac12\max\Big(\big(V - R\big)^2,\ \big(V_\text{old} + \text{clip}(V - V_\text{old}, -\varepsilon, \varepsilon) - R\big)^2\Big)$$

      和 policy 的 clip 一样是悲观的：$V$ 朝回报 $R$ 走得超过 $\varepsilon$ 时取到截断的一支，梯度为 0；背离 $R$ 时不截断。例如 $V_\text{old} = 0$、$R = 1$、$\varepsilon = 0.2$：$V = 0.5$ 时 loss 是 $\tfrac12(0.2 - 1)^2 = 0.32$，梯度为 0；$V = -0.5$ 时 loss 是 $\tfrac12 \times 2.25$，梯度正常。

      要不要 clip 没有定论：2006.05990（§3.4）指出 value clip 在原版 PPO 的代码里、但没写进 PPO 论文，并且在它的 5 个连续控制环境上发现它无论阈值取多少都有害。2307.04964 在 LLM 的 RLHF 上逐个拆了 PPO 的组件，认为对策略的约束是 PPO 能有效实现的关键因素。
  - id: ppo-long-cot
    type: 开放
    q: 长思维链的 RL 里，为什么很多人不用 PPO 而用 GRPO？想让 PPO 在长回答上训稳，可以改哪些地方？
    a: |
      PPO 的难处在 value model。2503.01491（`VC-PPO`）发现，直接用 PPO 做长思维链会失败：它的消融里，原版 PPO 在 AIME 上只有 5.6 的 pass@1，回答长度塌了下去。作者给出两个原因：

      - **value 的初始化有偏**：value model 从 reward model 初始化，而 reward model 只在最后一个 token 上训练过，对中间的前缀打分不准，训练初期的优势是有偏的。
      - **奖励沿长序列衰减**：$\lambda = 0.95$ 时，结尾的奖励传到前面第 $l$ 个 token 只剩 $0.95^l$，长回答前半部分几乎收不到信号。

      GRPO 去掉 value model，用同一道题 $G$ 个回答的组内平均当 baseline，绕开了这两个问题，代价是每道题要采很多个回答，也没有逐 token 的功劳分配。

      想保留 value model 时的改法：

      1. **value 预训练**（2503.01491）：RL 之前，用固定的 SFT 策略生成回答，以 $\lambda = 1$ 的蒙特卡洛回报离线训练 value model，到 value loss 收敛再开始 RL。
      2. **policy 和 value 用不同的 λ**（同一篇）：value 的回归目标用 $\lambda = 1$，不衰减；policy 的优势仍用 0.95，方差小一些。
      3. **随长度变化的 λ**：`VAPO`（2504.05118）让 policy 的 $\lambda = 1 - 1/(\alpha l)$，$l$ 是回答长度，$\alpha = 0.05$；再加上 DAPO 的 Clip-Higher 和 token 级 loss、对答对的回答加一项似然 loss、每道题采多个回答。从 `Qwen2.5-32B` 的预训练模型出发、不用 SFT 数据，AIME 2024 得到 60.4，摘要说在相同设置下比此前报告的 `DeepSeek-R1-Zero-Qwen-32B` 和 DAPO 的结果高出 10 分以上，5000 步以内达到最好成绩，几次独立运行都没有崩。
      4. **换掉 value 的回归 loss**：2608.02181 把 critic 改成在离散化的取值范围上做分类，用交叉熵拟合平滑后的目标，再把期望值放进 GAE，policy 一侧不变。在数学推理、带工具的数学和搜索任务上，用 Qwen2.5 和 Qwen3 都超过了 PPO 和 DAPO 的基线。

      回答时讲清：问题出在 value model 而不是 clip 本身；GRPO 是用采样次数换掉 value model；想保留逐 token 的功劳分配，就要单独把 value model 训好。
  - id: ppo-impl
    type: 手撕
    q: 实现带 mask 的 GAE、优势白化、PPO 的 clip loss（可选 dual-clip）和带 clip 的 value loss。哪些地方容易写错？
    a: |
      完整代码和测试见本页「手撕」一节。GAE 的核心是从后往前的一行递推：

      ```python
      for t in reversed(range(T)):
          m = mask[:, t]
          delta = rewards[:, t] + gamma * next_value - values[:, t]
          adv_t = (delta + gamma * lam * next_adv) * m
          adv[:, t] = adv_t
          next_value = values[:, t] * m
          next_adv = adv_t
      ```

      容易写错的地方：

      1. **最后一个有效 token 的 $V(s_{t+1})$ 要取 0**：右侧 padding 位置的 value 是乱的，不能拿来自举。上面乘上 mask，padding 位置的 `next_value` 和 `next_adv` 都是 0。
      2. **方向**：从后往前算，$\hat A_t$ 依赖 $\hat A_{t+1}$。
      3. **不带梯度**：`old_logp`、优势、回归目标都在采样后算好、detach；概率比用 `exp(logp - old_logp)`，不要两个概率直接相除。
      4. **白化只用有效 token**：均值和方差不能把 padding 算进去。
      5. **loss 对有效 token 平均**：padding 不进分子也不进分母；按 token 平均还是先按回答平均，会改变长短回答的权重（GRPO 和 DAPO 在这一点上不同）。
      6. **dual-clip 只管 $A < 0$**：对 $A > 0$ 用 $\max(\cdot, cA)$ 会把目标整个抬高。
      7. **value clip 取 max**：取 min 就成了「哪个误差小用哪个」，失去了 clip 的意义。

      测试：$\lambda = 1$ 时等于蒙特卡洛回报减 $V$，$\lambda = 0$ 时等于 TD 误差；padding 里填上乱七八糟的值，结果不变；四种 $(\rho, A)$ 组合里只有两种有梯度；等长、不带 KL 时和「PPO、DPO 与 GRPO」那一页的 `grpo_loss` 相等。
related: [ppo-dpo-grpo, rlvr]
papers:
  - { title: "High-Dimensional Continuous Control Using Generalized Advantage Estimation", arxiv: "1506.02438", year: 2015 }
  - { title: "Proximal Policy Optimization Algorithms", arxiv: "1707.06347", year: 2017 }
  - { title: "Mastering Complex Control in MOBA Games with Deep Reinforcement Learning", arxiv: "1912.09729", year: 2019 }
  - { title: "What Matters In On-Policy Reinforcement Learning? A Large-Scale Empirical Study", arxiv: "2006.05990", year: 2020 }
  - { title: "Training language models to follow instructions with human feedback", arxiv: "2203.02155", year: 2022 }
  - { title: "Secrets of RLHF in Large Language Models Part I: PPO", arxiv: "2307.04964", year: 2023 }
  - { title: "The N+ Implementation Details of RLHF with PPO: A Case Study on TL;DR Summarization", arxiv: "2403.17031", year: 2024 }
  - { title: "What's Behind PPO's Collapse in Long-CoT? Value Optimization Holds the Secret", arxiv: "2503.01491", year: 2025 }
  - { title: "VAPO: Efficient and Reliable Reinforcement Learning for Advanced Reasoning Tasks", arxiv: "2504.05118", year: 2025 }
  - { title: "Rethinking the Trust Region in LLM Reinforcement Learning", arxiv: "2602.04879", year: 2026 }
  - { title: "Start Classifying: Categorical Critics for LLM Reinforcement Learning", arxiv: "2608.02181", year: 2026 }
reviewed: false
updated: 2026-12-15
---
import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import PpoClipExplorer from '@/components/viz/PpoClipExplorer';

## 直觉

PPO 每轮先用当前策略采一批回答，再在这批数据上做好几步梯度更新。更新几步以后，策略已经不是采样时的那个了：同一个 token，新旧策略给的概率之比 $\rho$ 会偏离 1。clip 的作用是在 $\rho$ 偏离太远、而且还在朝有利方向走时停下来，不在同一批数据上更新过头。

更新的方向由优势 $A$ 决定：这个 token 比「平均」好多少。RLHF 里奖励只在回答结尾给出一次，要把它分摊到每个 token 上，PPO 训练一个 value model $V(s_t)$ 估计每个前缀往后的期望回报，再用 GAE 把每一步的估计误差加权求和成优势。

所以 PPO 的细节集中在三处：clip 截哪一边、GAE 的 $\lambda$ 怎么取、value model 怎么初始化和训练。三种方法放在一起的比较，见「PPO、DPO 与 GRPO」那一页。

<mark>clip 只截「已经走够了」的那一边；GAE 的 λ 决定优势有多依赖 value model。</mark>

## 图示

<PpoClipExplorer client:visible />

上图是一个 token 的 clip 目标随概率比 $\rho$ 的变化：实线是目标，虚线是不截断的 $\rho A$，阴影是梯度为 0 的区间。

- 「优势的符号」切到 A > 0：阴影在 $\rho > 1+\varepsilon$ 一侧，目标在那里变平。
- 切到 A < 0：阴影换到 $\rho < 1-\varepsilon$ 一侧；$\rho$ 很大时实线会一直往下走，图里画上了 dual-clip 的下界 $cA$（$c = 3$），$\rho > 3$ 的部分是第二块阴影。
- 拖动「clip 范围 ε」，两条竖虚线 $1 \pm \varepsilon$ 跟着移动；下面一行读数给出当前 $\rho$ 处的目标和梯度。

下图是 GAE 里往后第 $l$ 步的 TD 误差的权重 $\lambda^l$（$\gamma = 1$，画前 16 步）。拖动「GAE 的 λ」：$\lambda = 0$ 时只剩第一根，$\lambda = 1$ 时每根都是 1。

电脑上把鼠标移到「手撕」里带琥珀色竖线的代码行上（手机上点一下），图里对应的部分会一起高亮：clip 那一行对应 $\varepsilon$ 截断的阴影，dual-clip 那一行对应 $cA$ 的下界和它的阴影（切到 A < 0 才有），GAE 递推那一行对应下面的权重柱。

## 推导

**clip 目标。** 记 $\rho_t = \pi_\theta(y_t \mid s_t) / \pi_{\theta_\text{old}}(y_t \mid s_t)$：

$$
\mathcal J_\text{CLIP} = \mathbb E_t\Big[\min\big(\rho_t \hat A_t,\ \text{clip}(\rho_t, 1-\varepsilon, 1+\varepsilon)\,\hat A_t\big)\Big]
$$

对 $\rho_t$ 的导数是 $\hat A_t$ 或 0，为 0 的区间是：

$$
\hat A_t > 0:\ \rho_t > 1 + \varepsilon, \qquad \hat A_t < 0:\ \rho_t < 1 - \varepsilon
$$

PPO 论文在连续控制任务上比较过几种 $\varepsilon$，0.2 最好。$\hat A_t < 0$ 时 dual-clip 再加一个下界：目标是 $\max(\cdot,\ c\hat A_t)$，$\rho_t > c$ 时梯度也为 0。

**GAE。** 一步的 TD 误差 $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$，回答的最后一个 token 之后 $V = 0$。优势是 TD 误差的加权和，从后往前递推：

$$
\hat A_t = \sum_{l \ge 0} (\gamma\lambda)^l\,\delta_{t+l} = \delta_t + \gamma\lambda\,\hat A_{t+1}
$$

$\lambda = 1$ 时中间的 $V$ 逐项抵消，$\hat A_t = \sum_l \gamma^l r_{t+l} - V(s_t)$；$\lambda = 0$ 时 $\hat A_t = \delta_t$。权重之和是 $1/(1-\gamma\lambda)$。value model 的回归目标是 $R_t = \hat A_t + V(s_t)$。LLM 的 RLHF 里常取 $\gamma = 1$。

**RLHF 里的 reward。** 每个 token 扣掉 KL 惩罚，最后一个 token 再加上 reward model 的分数：

$$
r_t = \mathbb{1}[t = T]\; r_\phi(x, y) - \beta\log\frac{\pi_{\theta_\text{old}}(y_t \mid s_t)}{\pi_\text{ref}(y_t \mid s_t)}
$$

所以 KL 是通过 GAE 进入优势的，和 GRPO 把 KL 直接加进 loss 不同。

<Callout type="warn">
clip 只限制被采样到的 token 的概率比，不是真正的信任域：概率比越过边界以后只是没有梯度，并没有力量把它拉回来；更新的步数多、学习率大时，$\rho$ 照样可以走得很远。训练时要同时看被 clip 的 token 比例和新旧策略之间的 KL。
</Callout>

## 手撕

下面实现 PPO 一轮更新要用的四个函数：带 mask 的 GAE、优势白化、clip loss（可选 dual-clip）和带 clip 的 value loss。测试检查：本页「面试追问」里那道计算题的三组优势；$\lambda = 1$ 时等于蒙特卡洛回报减去 $V$，任意 $\gamma, \lambda$ 时等于 TD 误差的加权和；padding 不影响结果；clip 只在有利的方向截断梯度；dual-clip 只管 $A < 0$；value clip 取大的误差。带琥珀色竖线的三行和上面的图联动。

<AnnotatedCode src="alignment-rl/ppo_clip_gae.py" region="main" />
````

- [ ] **Step 8: 登记缩写**

`src/data/glossary.ts`，`GAE` 那一条改 topic，后面加 `TD`：

原文：

```ts
      desc: '把 value model 每一步的估计误差按 (γλ) 的幂次加权求和得到优势，λ 在偏差和方差之间折中。',
      topic: 'ppo-dpo-grpo',
    },
```

改成：

```ts
      desc: '把 value model 每一步的估计误差按 (γλ) 的幂次加权求和得到优势，λ 在偏差和方差之间折中。',
      topic: 'ppo-clip-gae',
    },
    { term: 'TD', full: 'Temporal Difference', zh: '时序差分', desc: '用下一步的估计来更新这一步的估计。TD 误差 δ_t = r_t + γV(s_{t+1}) − V(s_t)，GAE 把它按 (γλ) 的幂次加权求和得到优势。' },
```

同一个文件，`MATH` 后面加 `AIME`：

原文：

```ts
    { term: 'MATH', full: 'Mathematics Aptitude Test of Heuristics', zh: 'MATH 数学竞赛题', desc: '12500 道高中数学竞赛题，答案写在 \\boxed{} 里；常用其中 500 道（MATH-500）做评测。' },
```

改成：

```ts
    { term: 'MATH', full: 'Mathematics Aptitude Test of Heuristics', zh: 'MATH 数学竞赛题', desc: '12500 道高中数学竞赛题，答案写在 \\boxed{} 里；常用其中 500 道（MATH-500）做评测。' },
    { term: 'AIME', full: 'American Invitational Mathematics Examination', zh: '美国数学邀请赛', desc: '美国的高中数学竞赛，答案都是 0 到 999 的整数；常用某一年的 30 道题（如 AIME 2024）评测数学推理。' },
```

- [ ] **Step 9: 两条反向链接和一句指向**

`src/content/topics/alignment-rl/ppo-dpo-grpo.mdx`：

原文：

```mdx
related: [zero-fsdp, rlhf-rlaif, reward-models, rlvr]
```

改成：

```mdx
related: [zero-fsdp, rlhf-rlaif, reward-models, rlvr, ppo-clip-gae]
```

同一个文件，`align-ppo-gae` 答案的最后一句（在 RLOO 那一条里），后面空一行加一段：

原文：

```mdx
两者真正的差别是 std 归一化，这正是 Dr. GRPO 批评的地方。
```

改成：

```mdx
两者真正的差别是 std 归一化，这正是 Dr. GRPO 批评的地方。

      GAE 的递推和带 mask 的实现、clip 分情况的分析、value model 的初始化和 loss，见「PPO 细节：clip、GAE 与 value model」那一页。
```

`src/content/topics/alignment-rl/rlvr.mdx`：

原文：

```mdx
related: [rlhf-rlaif, reward-models, prm-orm, ppo-dpo-grpo]
```

改成：

```mdx
related: [rlhf-rlaif, reward-models, prm-orm, ppo-dpo-grpo, ppo-clip-gae]
```

- [ ] **Step 10: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/ppo-clip-gae.spec.ts tests/e2e/ppo-dpo-grpo.spec.ts tests/e2e/rlvr.spec.ts`
Expected：`29 page(s) built`；`31 passed`、`1 skipped`（ppo-dpo-grpo 原有的「on mobile the three panels stack」在 desktop 上跳过）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 11: README**

`README.md`，联动 key 清单（rlvr 那一段的最后）：

原文：

```markdown
rlvr 的 `policy`、`reference`、`reward`、`value`（和 ppo-dpo-grpo 一样是四个模型；`reward` 还连着表格的「奖励来源」一列和 `verify` 的 return 一行）；
```

改成：

```markdown
rlvr 的 `policy`、`reference`、`reward`、`value`（和 ppo-dpo-grpo 一样是四个模型；`reward` 还连着表格的「奖励来源」一列和 `verify` 的 return 一行）；ppo-clip-gae 的 `clip`（ε 截断的阴影和 `ppo_clip_loss` 里取 min 的一行）、`dual`（dual-clip 的下界、它的阴影和 `torch.where` 那一行，A < 0 时才画出来）、`lam`（GAE 的 16 根权重柱和 `gae` 里递推的一行）；
```

同一个文件，「手撕代码」一节现有解法的清单：

原文：

```markdown
`alignment-rl/ppo_dpo_grpo.py`（DPO loss 和 GRPO，PyTorch）、
```

改成：

```markdown
`alignment-rl/ppo_dpo_grpo.py`（DPO loss 和 GRPO，PyTorch）、`alignment-rl/ppo_clip_gae.py`（带 mask 的 GAE、优势白化、PPO 的 clip loss 和 dual-clip、带 clip 的 value loss，PyTorch；测试从 `ppo_dpo_grpo` 导入 `grpo_loss` 做对照）、
```

- [ ] **Step 12: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  363 passed (363)`（本任务不加单元测试）；pytest `152 passed`；`29 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`353 passed`、`11 skipped`（本页的 spec 12 个，samples 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 40、对比 19、计算 20、开放 15、手撕 14，共 108 题。

- [ ] **Step 13: 人工看一遍**

`npm run preview`，打开 `http://localhost:4399/alignment-rl/ppo-clip-gae/`：
- 1280 宽：上图是 clip 目标，标题「clip 目标（A > 0）」；阴影在 $1 + \varepsilon$ 右边，实线在那里变平，虚线 $\rho A$ 继续往上；两条竖虚线在 0.8 和 1.2。下图 16 根柱子从 1 开始衰减。两行读数在图下面，`被 clip，梯度为 0` 不折到第三行。
- 「优势的符号」切到 A < 0：阴影换到 $1 - \varepsilon$ 左边，多一条警示色的虚线和「c·A，c = 3」，$\rho > 3$ 是第二块阴影（颜色和第一块不同）。把 ρ 拖到 3.5：读数变成「被 dual-clip，梯度为 0」。
- 「GAE 的 λ」拖到 0：只剩第一根柱子，「权重之和」是 1.0；拖到 1：16 根一样高，「权重之和」是 ∞。
- 鼠标移到「手撕」里带琥珀色竖线的三行：clip 那一行让 ε 的阴影高亮；dual-clip 那一行在 A > 0 时图里没有东西亮（切到 A < 0 后，下界线和第二块阴影亮）；GAE 递推那一行让 16 根柱子高亮。
- 推导一节的公式正常渲染，`Callout` 是警示样式。
- 390 宽：图缩到屏幕宽度内，四个滑块都能拖；读数折行但不横向溢出；「手撕」的代码块在自己的框里横向滚动。
- 暗色主题：两种阴影、警示色的下界线和文字都看得清。
- `GAE`、`TD`、`AIME` 第一次出现时有虚下划线；`GAE` 的弹框里没有「详解」链接（就是本页），`TD`、`AIME` 也没有；在 ppo-dpo-grpo 页上点 `GAE` 能跳到本页。页面底部「相关知识点」有 ppo-dpo-grpo 和 rlvr，两页底部都链回本页；ppo-dpo-grpo 的 `align-ppo-gae` 最后一段指向本页。coding 模块页（`/coding/`）里列出了本页。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 14: 提交**

```bash
git add solutions/alignment-rl/ppo_clip_gae.py solutions/alignment-rl/test_ppo_clip_gae.py tests/e2e/ppo-clip-gae.spec.ts src/content/topics/alignment-rl/ppo-clip-gae.mdx src/data/glossary.ts src/content/topics/alignment-rl/ppo-dpo-grpo.mdx src/content/topics/alignment-rl/rlvr.mdx README.md
git commit -m "feat: ppo-clip-gae topic with a GAE, clip and value-loss solution, tests and E2E; link it from ppo-dpo-grpo and rlvr"
```


---

### Task 3: kl-estimators 的图（`KlEstimatorExplorer`）

**推荐模型：** cheap（数据、组件、测试都给全了，照抄）

**Files:**
- Create: `src/lib/kl-estimators.ts`、`src/components/viz/KlEstimatorExplorer.tsx`、`tests/unit/kl-estimators.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加）、`README.md`

**Interfaces:**
- Consumes：`Explorable`、图元 `Board`（同 Task 1）。
- Produces：
  - `src/lib/kl-estimators.ts`：`KlKey = 'k1' | 'k2' | 'k3'`、`KL_KEYS`、`KL_FN`；玩具分布 `KL_P = [0.4, 0.3, 0.2, 0.1]`、`KL_D = [-1, -0.5, 0.5, 1]`；`refDist(s)`、`logRatios(s)`；`klStats(s)` 返回 `{ kl, fkl, est: Record<KlKey, { mean, bias, std }> }`（按 $\pi_\theta$ 精确求期望）；`klFmt(v, digits = 3, sign = false)`（负号用 −，不出现 −0.000，`sign` 为 true 时正数带 +）；几何 `KC`、`KC_H`、`kcX`、`kcY`、`curvePath(key)`、`dotRadius(p)`。
  - 组件：默认导出 `KlEstimatorExplorer`（一个滑块「π_ref 偏离的程度 s」，−15 到 20，初始 10，显示为 s/10）；命名导出 `KlCurves({ s })`，外层 `div.klx[data-s]`。
  - 类名和 key：每个估计量一个 `g.klx__est.klx__est--k1[data-hl="k1"]`（`k2`、`k3` 同理），里面是曲线 `path.klx__curve`、4 个 `circle.klx__dot[data-i]` 和图例；真实 KL 的水平虚线 `line.klx__kl`。
  - 读数：`p[data-klx="kl"]` 里的 `b[data-v="kl"]`、`b[data-v="fkl"]`；三行 `p.klx__row[data-klx="k1"][data-hl="k1"]`（`k2`、`k3` 同理），里面是 `b[data-v="k1-mean"]`、`b[data-v="k1-bias"]`、`b[data-v="k1-std"]`。图下的说明是 `p.klx__note`。
  - Task 4 的页面和 E2E 用到这些类名、读数和滑块的名字。

- [ ] **Step 1: 写失败的单元测试**

`tests/unit/kl-estimators.test.tsx`（新建）：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import KlEstimatorExplorer, { KlCurves } from '../../src/components/viz/KlEstimatorExplorer';
import { curvePath, kcX, kcY, KL_FN, KL_KEYS, KL_P, klFmt, klStats, logRatios, refDist } from '../../src/lib/kl-estimators';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const read = (html: string, key: string) => html.match(new RegExp(`data-v="${key}">([^<]*)<`))?.[1];
const S_GRID = Array.from({ length: 36 }, (_, i) => -1.5 + i / 10);

describe('the three estimators', () => {
  it('k2 and k3 are never negative, k1 is negative whenever π_ref > π_θ, and k3 − k2 ≈ x³/6 near 0', () => {
    for (let i = 0; i <= 45; i++) {
      const x = -2.5 + i / 10;
      expect(KL_FN.k2(x)).toBeGreaterThanOrEqual(0);
      expect(KL_FN.k3(x)).toBeGreaterThanOrEqual(0);
      if (x > 1e-9) expect(KL_FN.k1(x)).toBeLessThan(0);
    }
    for (const x of [-0.1, 0.1]) expect(KL_FN.k3(x) - KL_FN.k2(x)).toBeCloseTo(x ** 3 / 6, 5);
  });
  it('the reference distribution sums to 1 and E_π_θ[π_ref/π_θ] = 1', () => {
    for (const s of S_GRID) {
      expect(refDist(s).reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
      expect(logRatios(s).reduce((a, x, i) => a + KL_P[i] * Math.exp(x), 0)).toBeCloseTo(1, 12);
    }
  });
});

describe('klStats', () => {
  it('k1 and k3 are unbiased for KL[π_θ‖π_ref] at every s; k2 is not', () => {
    for (const s of S_GRID) {
      const st = klStats(s);
      expect(st.est.k1.mean).toBeCloseTo(st.kl, 12);
      expect(st.est.k3.mean).toBeCloseTo(st.kl, 12);
    }
    expect(klStats(2).est.k2.bias).toBeCloseTo(0.507417, 5);
    expect(klStats(0.2).est.k2.bias).toBeCloseTo(-0.000271, 6); // 也可能偏小
  });
  it('matches the numbers on the page at s = 1, 2 and −1.5', () => {
    const one = klStats(1);
    expect(one.kl).toBeCloseTo(0.278164, 5);
    expect(one.fkl).toBeCloseTo(0.285194, 5);
    expect(one.est.k1.std).toBeCloseTo(0.708872, 5);
    expect(one.est.k2.mean).toBeCloseTo(0.289938, 5);
    expect(one.est.k2.std).toBeCloseTo(0.17611, 5);
    expect(one.est.k3.std).toBeCloseTo(0.215459, 5);
    const two = klStats(2);
    expect(two.kl).toBeCloseTo(1.069534, 5);
    expect(two.fkl).toBeCloseTo(0.876327, 5);
    expect(two.est.k2.std).toBeCloseTo(1.055522, 5);
    expect(two.est.k3.std).toBeCloseTo(0.674011, 5);
    const neg = klStats(-1.5);
    expect(neg.est.k2.mean).toBeCloseTo(0.648936, 5);
    expect(neg.est.k3.std).toBeCloseTo(0.480476, 5);
  });
  it('the spread of k1 grows linearly with |s|; at s = 0 everything is 0', () => {
    expect(klStats(2).est.k1.std).toBeCloseTo(2 * klStats(1).est.k1.std, 10);
    expect(klStats(-1).est.k1.std).toBeCloseTo(klStats(1).est.k1.std, 10);
    const zero = klStats(0);
    expect(zero.kl).toBeCloseTo(0, 12);
    for (const k of KL_KEYS) expect(zero.est[k].std).toBeCloseTo(0, 12);
  });
  it('klFmt keeps three decimals, uses − and never prints −0.000', () => {
    expect(klFmt(0.2899)).toBe('0.290');
    expect(klFmt(-0.0002)).toBe('0.000');
    expect(klFmt(-1.5, 1)).toBe('−1.5');
    expect(klFmt(0.0117, 3, true)).toBe('+0.012');
    expect(klFmt(0, 3, true)).toBe('0.000');
  });
});

describe('geometry', () => {
  it('maps x ∈ [−2.5, 2] and y ∈ [−2, 4.5] onto the plot, and draws each curve from end to end', () => {
    expect([kcX(-2.5), kcX(0), kcX(2)]).toEqual([34, 185.11, 306]);
    expect([kcY(4.5), kcY(0), kcY(-2)]).toEqual([26, 129.85, 176]);
    expect(() => kcY(4.6)).toThrow('outside');
    expect(curvePath('k1')).toMatch(/^M34,72\.15 L/);
    expect(curvePath('k1').endsWith('L306,176')).toBe(true);
    expect(curvePath('k2')).toMatch(/^M34,57\.73 L/);
    expect(curvePath('k3')).toMatch(/^M34,93\.34 L/);
    expect(curvePath('k3').endsWith('L306,28.56')).toBe(true);
    expect(count(curvePath('k2'), /L/g)).toBe(90);
  });
});

describe('KlCurves', () => {
  it('s = 1: three curves with four token dots each, the true KL line and the readouts', () => {
    const html = renderToStaticMarkup(<KlCurves s={1} />);
    expect(html).toContain('data-s="1.0"');
    expect(count(html, /class="klx__est klx__est--k\d" data-hl="k\d"/g)).toBe(3);
    expect(count(html, /class="klx__dot"/g)).toBe(12);
    expect(count(html, /<path class="klx__curve"/g)).toBe(3);
    expect(html).toContain(`y1="${kcY(klStats(1).kl)}"`);
    expect(count(html, /class="klx__row" data-klx="k\d" data-hl="k\d"/g)).toBe(3);
    expect([read(html, 'kl'), read(html, 'fkl')]).toEqual(['0.278', '0.285']);
    expect([read(html, 'k1-mean'), read(html, 'k1-bias'), read(html, 'k1-std')]).toEqual(['0.278', '0.000', '0.709']);
    expect([read(html, 'k2-mean'), read(html, 'k2-bias'), read(html, 'k2-std')]).toEqual(['0.290', '+0.012', '0.176']);
    expect([read(html, 'k3-mean'), read(html, 'k3-bias'), read(html, 'k3-std')]).toEqual(['0.278', '0.000', '0.215']);
    // 第 4 个 token（x 最大）在 k1 上落到 0 以下
    const x3 = logRatios(1)[3];
    expect(html).toContain(`cx="${kcX(x3)}" cy="${kcY(-x3)}"`);
    expect(kcY(-x3)).toBeGreaterThan(kcY(0));
  });
  it('s = 2: k2 overshoots the true KL, k3 has the smallest spread', () => {
    const html = renderToStaticMarkup(<KlCurves s={2} />);
    expect([read(html, 'kl'), read(html, 'fkl')]).toEqual(['1.070', '0.876']);
    expect([read(html, 'k2-mean'), read(html, 'k2-bias'), read(html, 'k2-std')]).toEqual(['1.577', '+0.507', '1.056']);
    expect([read(html, 'k1-std'), read(html, 'k3-std')]).toEqual(['1.418', '0.674']);
  });
  it('s = 0: the two distributions are equal, every dot sits at the origin', () => {
    const html = renderToStaticMarkup(<KlCurves s={0} />);
    expect(read(html, 'kl')).toBe('0.000');
    expect(count(html, new RegExp(`cx="${kcX(0)}" cy="${kcY(0)}"`, 'g'))).toBe(12);
  });
});

describe('KlEstimatorExplorer', () => {
  it('starts at s = 1.0 with one slider', () => {
    const html = renderToStaticMarkup(<KlEstimatorExplorer />);
    expect(html).toContain('data-s="1.0"');
    expect(count(html, /type="range"/g)).toBe(1);
    expect(html).toContain('aria-valuetext="1.0"');
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/kl-estimators.test.tsx`
Expected：失败，`Failed to resolve import`（组件和数据文件还不存在）。

- [ ] **Step 3: 实现数据和几何**

`src/lib/kl-estimators.ts`（新建）：

```ts
/**
 * kl-estimators 页「图示」的数据和几何：三个 KL 估计量 k1、k2、k3 的曲线，
 * 以及一个 4 个 token 的玩具分布上，它们按 π_θ 精确求出的均值、偏差和标准差。
 * 记 x = log(π_ref / π_θ)，token 从 π_θ 采样。
 */

export type KlKey = 'k1' | 'k2' | 'k3';
export const KL_KEYS: readonly KlKey[] = ['k1', 'k2', 'k3'];

export const KL_FN: Record<KlKey, (x: number) => number> = {
  k1: (x) => -x,
  k2: (x) => (x * x) / 2,
  k3: (x) => Math.exp(x) - x - 1,
};

/** 玩具分布：π_θ 的 4 个 token，以及 π_ref 偏离的方向 d */
export const KL_P: readonly number[] = [0.4, 0.3, 0.2, 0.1];
export const KL_D: readonly number[] = [-1, -0.5, 0.5, 1];

/** π_ref(i) ∝ π_θ(i)·exp(s·d_i)；s = 0 时两个分布相同 */
export function refDist(s: number): number[] {
  const w = KL_P.map((p, i) => p * Math.exp(s * KL_D[i]));
  const z = w.reduce((a, b) => a + b, 0);
  return w.map((v) => v / z);
}

/** 每个 token 的 x_i = log(π_ref(i) / π_θ(i)) */
export function logRatios(s: number): number[] {
  const q = refDist(s);
  return q.map((v, i) => Math.log(v / KL_P[i]));
}

export interface KlStats {
  /** 真实的 KL[π_θ‖π_ref]（reverse KL，RLHF 要惩罚的那个） */
  kl: number;
  /** 反方向的 KL[π_ref‖π_θ]（forward KL） */
  fkl: number;
  /** 每个估计量在 π_θ 下的均值、偏差（均值 − kl）和标准差 */
  est: Record<KlKey, { mean: number; bias: number; std: number }>;
}

/** 按 π_θ 精确求期望（不抽样） */
export function klStats(s: number): KlStats {
  const xs = logRatios(s);
  const q = refDist(s);
  const ev = (f: (x: number) => number) => xs.reduce((a, x, i) => a + KL_P[i] * f(x), 0);
  const kl = -ev((x) => x);
  const fkl = xs.reduce((a, x, i) => a + q[i] * x, 0);
  const est = {} as KlStats['est'];
  for (const k of KL_KEYS) {
    const f = KL_FN[k];
    const mean = ev(f);
    const std = Math.sqrt(ev((x) => (f(x) - mean) ** 2));
    est[k] = { mean, bias: mean - kl, std };
  }
  return { kl, fkl, est };
}

/** 读数：默认 3 位小数，负号用 −，不出现 −0.000；sign 为 true 时正数带 + */
export function klFmt(v: number, digits = 3, sign = false): string {
  const t = Math.abs(v).toFixed(digits);
  if (Number(t) === 0) return t;
  return (v < 0 ? '−' : sign ? '+' : '') + t;
}

/** 几何：x ∈ [−2.5, 2]，y ∈ [−2, 4.5]；图例在 TOP 上面一行 */
export const KC = {
  W: 320,
  X0: 34,
  X1: 306,
  TOP: 26,
  PLOT_H: 150,
  X_MIN: -2.5,
  X_MAX: 2,
  Y_MIN: -2,
  Y_MAX: 4.5,
  STEP: 0.05,
} as const;
export const KC_H = KC.TOP + KC.PLOT_H + 26;

const r2 = (v: number) => Number(v.toFixed(2));

export function kcX(x: number): number {
  if (x < KC.X_MIN - 1e-9 || x > KC.X_MAX + 1e-9) throw new Error(`x = ${x} is outside the plot`);
  return r2(KC.X0 + ((x - KC.X_MIN) / (KC.X_MAX - KC.X_MIN)) * (KC.X1 - KC.X0));
}

export function kcY(y: number): number {
  if (y < KC.Y_MIN - 1e-9 || y > KC.Y_MAX + 1e-9) throw new Error(`y = ${y} is outside the plot`);
  return r2(KC.TOP + ((KC.Y_MAX - y) / (KC.Y_MAX - KC.Y_MIN)) * KC.PLOT_H);
}

/** 估计量的曲线，每 0.05 取一个点 */
export function curvePath(key: KlKey): string {
  const n = Math.round((KC.X_MAX - KC.X_MIN) / KC.STEP);
  const pts: string[] = [];
  for (let i = 0; i <= n; i++) {
    const x = KC.X_MIN + i * KC.STEP;
    pts.push(`${i === 0 ? 'M' : 'L'}${kcX(x)},${kcY(KL_FN[key](x))}`);
  }
  return pts.join(' ');
}

/** token 的点：半径随 π_θ 的概率变大 */
export function dotRadius(p: number): number {
  return r2(3 + 6 * p);
}
```

- [ ] **Step 4: 实现组件**

`src/components/viz/KlEstimatorExplorer.tsx`（新建）：

```tsx
import { curvePath, dotRadius, KC, KC_H, kcX, kcY, KL_FN, KL_KEYS, KL_P, klFmt, klStats, logRatios } from '../../lib/kl-estimators';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

const X_TICKS = [-2, -1, 0, 1, 2];
const Y_TICKS = [-2, 0, 2, 4];
const NAME = { k1: 'k1 = −x', k2: 'k2 = x²/2', k3: 'k3 = eˣ − x − 1' } as const;
const LEGEND_X = [KC.X0, KC.X0 + 74, KC.X0 + 152];
const LEGEND_Y = 13;

interface Props {
  /** π_ref 偏离 π_θ 的程度：π_ref(i) ∝ π_θ(i)·exp(s·d_i) */
  s: number;
}

/**
 * 三条曲线是 k1、k2、k3 随 x = log(π_ref/π_θ) 的变化；每条曲线上 4 个点是玩具分布的 4 个 token（点越大，π_θ 的概率越高），
 * 水平虚线是真实的 KL[π_θ‖π_ref]，最上面一行是图例。下面的读数按 π_θ 精确求期望。
 * 联动 key：k1、k2、k3（曲线、曲线上的点、读数的一行 ↔ kl_estimators.py 里对应的一行）。
 */
export function KlCurves({ s }: Props) {
  const xs = logRatios(s);
  const st = klStats(s);
  const zeroY = kcY(0);
  const zeroX = kcX(0);
  const base = KC.TOP + KC.PLOT_H;
  return (
    <div className="klx" data-s={s.toFixed(1)}>
      <Board width={KC.W} height={KC_H} label={`s = ${s.toFixed(1)} 时 k1、k2、k3 三个 KL 估计量在 4 个 token 上的取值，真实的 KL 是 ${klFmt(st.kl)}`}>
        <line className="klx__axis" x1={KC.X0} y1={zeroY} x2={KC.X1} y2={zeroY} />
        <line className="klx__axis" x1={zeroX} y1={KC.TOP} x2={zeroX} y2={base} />
        <line className="klx__kl" x1={KC.X0} y1={kcY(st.kl)} x2={KC.X1} y2={kcY(st.kl)} />
        {KL_KEYS.map((k, j) => (
          <g key={k} className={`klx__est klx__est--${k}`} data-hl={k}>
            <path className="klx__curve" d={curvePath(k)} />
            {xs.map((x, i) => (
              <circle key={i} className="klx__dot" data-i={i} cx={kcX(x)} cy={kcY(KL_FN[k](x))} r={dotRadius(KL_P[i])} />
            ))}
            <line className="klx__curve" x1={LEGEND_X[j]} y1={LEGEND_Y - 3} x2={LEGEND_X[j] + 14} y2={LEGEND_Y - 3} />
            <text className="klx__name" x={LEGEND_X[j] + 18} y={LEGEND_Y}>
              {NAME[k]}
            </text>
          </g>
        ))}
        {X_TICKS.map((t) => (
          <text key={t} className="klx__tick" x={kcX(t)} y={base + 12} textAnchor="middle">
            {klFmt(t, 0)}
          </text>
        ))}
        {Y_TICKS.filter((t) => t !== 0).map((t) => (
          <text key={t} className="klx__tick" x={KC.X0 - 4} y={kcY(t) + 3} textAnchor="end">
            {klFmt(t, 0)}
          </text>
        ))}
        <text className="klx__tick" x={KC.X1} y={base + 23} textAnchor="end">
          x = log(π_ref / π_θ)
        </text>
      </Board>
      <div className="klx__read mono">
        <p data-klx="kl">
          {`s = ${klFmt(s, 1)} · KL[π_θ‖π_ref] = `}<b data-v="kl">{klFmt(st.kl)}</b>{' · 反方向 KL[π_ref‖π_θ] = '}<b data-v="fkl">{klFmt(st.fkl)}</b>
        </p>
        {KL_KEYS.map((k) => (
          <p key={k} className="klx__row" data-klx={k} data-hl={k}>
            {`${k}：均值 `}<b data-v={`${k}-mean`}>{klFmt(st.est[k].mean)}</b>{' · 偏差 '}<b data-v={`${k}-bias`}>{klFmt(st.est[k].bias, 3, true)}</b>{' · 标准差 '}<b data-v={`${k}-std`}>{klFmt(st.est[k].std)}</b>
          </p>
        ))}
      </div>
    </div>
  );
}

/** 拖动 s，看三个估计量的偏差和方差怎么变（kl-estimators 页「图示」） */
export default function KlEstimatorExplorer() {
  return (
    <Explorable
      label="三个 KL 估计量：拖动 π_ref 偏离 π_θ 的程度 s，看均值、偏差和标准差"
      params={[{ key: 's', label: 'π_ref 偏离的程度 s', min: -15, max: 20, initial: 10, format: (v) => klFmt(v / 10, 1) }]}
    >
      {({ s }) => (
        <>
          <KlCurves s={s / 10} />
          <p className="klx__note">
            玩具分布：π_θ 有 4 个 token，概率是 0.4、0.3、0.2、0.1；π_ref(i) ∝ π_θ(i)·exp(s·d_i)，d = (−1, −0.5, 0.5, 1)，s = 0 时两个分布相同。token 从 π_θ 采样，x = log(π_ref/π_θ)；水平虚线是真实的 KL[π_θ‖π_ref]，点越大，π_θ 给这个 token 的概率越高。均值和标准差按 π_θ 精确求期望，标准差是单个样本的。
          </p>
        </>
      )}
    </Explorable>
  );
}
```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/kl-estimators.test.tsx`
Expected：`Tests  11 passed (11)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- KlEstimatorExplorer（kl-estimators 的「图示」：k1、k2、k3 三个估计量） ---------- */
.klx .viz-svg { max-width: 460px; margin-inline: auto; }
.klx__axis { stroke: var(--viz-muted); stroke-width: 1; }
.klx__kl { stroke: var(--text-2); stroke-width: 1; stroke-dasharray: 3 2; }
.klx__curve { fill: none; stroke-width: 1.8; }
.klx__est--k1 .klx__curve { stroke: var(--viz-muted); stroke-dasharray: 4 3; }
.klx__est--k2 .klx__curve { stroke: var(--viz-latent); }
.klx__est--k3 .klx__curve { stroke: var(--accent); }
.klx__dot { stroke: var(--surface); stroke-width: 1.2; }
.klx__est--k1 .klx__dot { fill: var(--viz-muted); }
.klx__est--k2 .klx__dot { fill: var(--viz-latent); }
.klx__est--k3 .klx__dot { fill: var(--accent); }
.viz-svg .klx__name { font-size: 9.5px; fill: var(--text); }
.viz-svg .klx__tick { font-size: 9px; fill: var(--text-2); }
.klx__read { margin: 10px 0 0; font-size: 0.82rem; line-height: 1.7; }
.klx__read p { margin: 0; border-radius: 4px; }
.klx__read b { color: var(--accent); }
.klx__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
.klx__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处改动（原文在文件里恰好出现一次，都在 `src/lib/kl-estimators.ts`），跑 `npx vitest run tests/unit/kl-estimators.test.tsx`，看完改回去（文件还没提交，不能用 `git checkout` 恢复）：

1. k3 漏了 −1：把 `k3: (x) => Math.exp(x) - x - 1,` 改成 `k3: (x) => Math.exp(x) - x,`。Expected：`Tests  7 failed | 4 passed (11)`（「k2 and k3 are never negative, k1 is negative wh…」、「k1 and k3 are unbiased for KL[π_θ‖π_ref] at eve…」、「maps x ∈ [−2.5, 2] and y ∈ [−2, 4.5] onto the p…」、「s = 1: three curves with four token dots each, …」、「s = 2: k2 overshoots the true KL, k3 has the sm…」、「s = 0: the two distributions are equal, every d…」、「starts at s = 1.0 with one slider」）。
2. k2 漏了除以 2：把 `k2: (x) => (x * x) / 2,` 改成 `k2: (x) => x * x,`。Expected：`Tests  8 failed | 3 passed (11)`（「k2 and k3 are never negative, k1 is negative wh…」、「k1 and k3 are unbiased for KL[π_θ‖π_ref] at eve…」、「matches the numbers on the page at s = 1, 2 and…」、「maps x ∈ [−2.5, 2] and y ∈ [−2, 4.5] onto the p…」、「s = 1: three curves with four token dots each, …」、「s = 2: k2 overshoots the true KL, k3 has the sm…」、「s = 0: the two distributions are equal, every d…」、「starts at s = 1.0 with one slider」）。
3. 标准差忘了减均值：把 `const std = Math.sqrt(ev((x) => (f(x) - mean) ** 2));` 改成 `const std = Math.sqrt(ev((x) => f(x) ** 2));`。Expected：`Tests  4 failed | 7 passed (11)`（「matches the numbers on the page at s = 1, 2 and…」、「the spread of k1 grows linearly with |s|; at s …」、「s = 1: three curves with four token dots each, …」、「s = 2: k2 overshoots the true KL, k3 has the sm…」）。
4. π_ref 没有归一化：把 `return w.map((v) => v / z);` 改成 `return [...w];`。Expected：`Tests  5 failed | 6 passed (11)`（「the reference distribution sums to 1 and E_π_θ[…」、「k1 and k3 are unbiased for KL[π_θ‖π_ref] at eve…」、「matches the numbers on the page at s = 1, 2 and…」、「s = 1: three curves with four token dots each, …」、「s = 2: k2 overshoots the true KL, k3 has the sm…」）。
5. 反方向的 KL 按 π_θ 加权，算成了 reverse KL：把 `const fkl = xs.reduce((a, x, i) => a + q[i] * x, 0);` 改成 `const fkl = xs.reduce((a, x, i) => a - KL_P[i] * x, 0);`。Expected：`Tests  3 failed | 8 passed (11)`（「matches the numbers on the page at s = 1, 2 and…」、「s = 1: three curves with four token dots each, …」、「s = 2: k2 overshoots the true KL, k3 has the sm…」）。

恢复后再跑一次，`Tests  11 passed (11)`。

- [ ] **Step 8: README**

`README.md`，「各知识点的图」那一组，在 Task 1 加的 `PpoClipExplorer` 之后加一条：

原文：

```markdown
数据和几何在 `src/lib/ppo-clip.ts`。
```

改成：

```markdown
数据和几何在 `src/lib/ppo-clip.ts`。
  - `KlEstimatorExplorer`（kl-estimators）：Explorable，拖动 π_ref 偏离 π_θ 的程度 s；画图的是 `KlCurves`（`s`），三条曲线是 k1、k2、k3 随 x = log(π_ref/π_θ) 的变化，每条曲线上 4 个点是玩具分布的 4 个 token，水平虚线是真实的 KL；下面的读数按 π_θ 精确算出每个估计量的均值、偏差和标准差。数据和几何在 `src/lib/kl-estimators.ts`。读数的三行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `klx__` 一节。
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  374 passed (374)`；pytest `152 passed`；`29 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`353 passed`、`11 skipped`（还没有页面用这张图）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/kl-estimators.ts src/components/viz/KlEstimatorExplorer.tsx tests/unit/kl-estimators.test.tsx src/styles/viz.css README.md
git commit -m "feat: KlEstimatorExplorer for the k1, k2 and k3 KL estimators"
```


---

### Task 4: kl-estimators 知识点（估计量和梯度的 PyTorch 解法 + 页面 + E2E），`align-k3-kl` 改短

**推荐模型：** standard（内容完整，照抄；ppo-dpo-grpo 那道题的原文很长，要逐字替换）

**Files:**
- Create: `solutions/alignment-rl/kl_estimators.py`、`solutions/alignment-rl/test_kl_estimators.py`、`tests/e2e/kl-estimators.spec.ts`、`src/content/topics/alignment-rl/kl-estimators.mdx`
- Modify: `src/data/glossary.ts`（`KL` 的 topic）、`src/content/topics/alignment-rl/ppo-dpo-grpo.mdx`（`align-k3-kl` 改短、推导一节的一句、`related`）、`src/content/topics/alignment-rl/rlhf-rlaif.mdx`（一句指向）、`src/content/topics/alignment-rl/ppo-clip-gae.mdx`（一句指向和 `related`）、`README.md`

**Interfaces:**
- Consumes：Task 3 的 `KlEstimatorExplorer`（`@/components/viz/KlEstimatorExplorer`，页面上 `client:visible`）；`AnnotatedCode`（`src="alignment-rl/kl_estimators.py" region="main"`）；Task 2 的页面 ppo-clip-gae（加一句指向和 `related`）。
- Produces：
  - `kl_estimators.py`：`token_logps(logits, ref_logits, tokens)` 返回 `(logp, ref_logp)`（reference 已 detach）；`kl_estimators(logp, ref_logp)` 返回 `(k1, k2, k3)`；`exact_stats(p, q)` 返回 `(kl, fkl, {name: (mean, std)})`；`kl_as_loss(logits, ref_logits, tokens, which="k3")`；`kl_in_reward(logits, ref_logits, tokens)`。行尾 `@hl:k1`、`@hl:k2`、`@hl:k3` 各一行。
  - 页面 `/alignment-rl/kl-estimators/`，标题「KL 估计器（k1/k2/k3）与 KL 放在哪里」，章节是 直觉 / 图示 / 推导 / 手撕。
  - 5 道题：`kl-unbiased`（计算）、`kl-compare`（对比）、`kl-gradient`（概念）、`kl-placement`（开放）、`kl-impl`（手撕）。
  - 论文 11 项（Schulman 的博客用 `url`，其余 10 篇用 arXiv 号）。`related: [ppo-dpo-grpo, ppo-clip-gae]`。
  - ppo-dpo-grpo 变成 `[zero-fsdp, rlhf-rlaif, reward-models, rlvr, ppo-clip-gae, kl-estimators]`，ppo-clip-gae 变成 `[ppo-dpo-grpo, rlvr, kl-estimators]`。
  - `align-k3-kl` 的 id、类型和题干不变，答案变短，最后指向本页。glossary 的 `KL` 有了 topic kl-estimators。

- [ ] **Step 1: 写失败的 pytest**

`solutions/alignment-rl/test_kl_estimators.py`（新建）：

```python
import math

import pytest
import torch

from kl_estimators import exact_stats, kl_as_loss, kl_estimators, kl_in_reward

# 本页「图示」的玩具分布：π_θ 有 4 个 token，π_ref(i) ∝ π_θ(i)·exp(s·d_i)
P = torch.tensor([0.4, 0.3, 0.2, 0.1], dtype=torch.float64)
D = torch.tensor([-1.0, -0.5, 0.5, 1.0], dtype=torch.float64)


def ref_dist(s):
    w = P * torch.exp(s * D)
    return w / w.sum()


def reverse_kl(logits, ref_logits):
    p, q = torch.softmax(logits, -1), torch.softmax(ref_logits, -1)
    return (p * (p.log() - q.log())).sum()


def forward_kl(logits, ref_logits):
    p, q = torch.softmax(logits, -1), torch.softmax(ref_logits, -1)
    return (q * (q.log() - p.log())).sum()


def expected_grad(fn, logits, ref_logits):
    # 对 π_θ 下的每个 token 求梯度，再按 π_θ 的概率加权：采样分布本身不求导，和训练时一样
    p = torch.softmax(logits, -1).detach()
    total = torch.zeros_like(logits)
    for y in range(logits.shape[-1]):
        theta = logits.clone().requires_grad_()
        fn(theta[None], ref_logits[None], torch.tensor([y])).backward()  # 一个 batch 里只有一个 token
        total += p[y] * theta.grad
    return total


def test_the_three_estimators():
    logp = torch.log(torch.tensor([0.5, 0.2, 0.1]))
    ref = torch.log(torch.tensor([0.25, 0.4, 0.1]))
    k1, k2, k3 = kl_estimators(logp, ref)
    x = ref - logp
    torch.testing.assert_close(k1, -x)
    torch.testing.assert_close(k2, x**2 / 2)
    torch.testing.assert_close(k3, torch.exp(x) - x - 1)
    assert (k3 >= 0).all() and k1[1] < 0  # π_ref > π_θ 的 token 上 k1 是负数
    torch.testing.assert_close(k3[2], torch.tensor(0.0))  # 概率相同的 token 上为 0


def test_exact_stats_match_the_figure_at_s_equal_1():
    kl, fkl, st = exact_stats(P, ref_dist(1.0))
    assert kl.item() == pytest.approx(0.278164, abs=1e-6)
    assert fkl.item() == pytest.approx(0.285194, abs=1e-6)
    assert [round(v.item(), 6) for v in st["k1"]] == [0.278164, 0.708872]
    assert [round(v.item(), 6) for v in st["k2"]] == [0.289938, 0.17611]
    assert [round(v.item(), 6) for v in st["k3"]] == [0.278164, 0.215459]


@pytest.mark.parametrize("s", [-1.5, -0.5, 0.2, 1.0, 2.0])
def test_k1_and_k3_are_unbiased_k2_is_not(s):
    kl, _, st = exact_stats(P, ref_dist(s))
    assert st["k1"][0].item() == pytest.approx(kl.item(), abs=1e-12)
    assert st["k3"][0].item() == pytest.approx(kl.item(), abs=1e-12)
    assert abs(st["k2"][0].item() - kl.item()) > 1e-4


def test_monte_carlo_mean_of_k3_lands_on_the_true_kl():
    q = ref_dist(1.0)
    n = 200_000
    y = torch.multinomial(P, n, replacement=True, generator=torch.Generator().manual_seed(0))
    _, _, k3 = kl_estimators(P.log()[y], q.log()[y])
    kl, _, st = exact_stats(P, q)
    assert abs(k3.mean().item() - kl.item()) < 4 * st["k3"][1].item() / math.sqrt(n)


def rand_logits(seed, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(5, generator=g) * scale).double(), torch.randn(5, generator=g).double()


def test_k1_as_a_loss_has_zero_expected_gradient():
    logits, ref = rand_logits(1)
    g = expected_grad(lambda t, r, y: kl_as_loss(t, r, y, "k1"), logits, ref)
    torch.testing.assert_close(g, torch.zeros(5, dtype=torch.float64))


def test_k2_as_a_loss_and_k1_in_the_reward_give_the_reverse_kl_gradient():
    logits, ref = rand_logits(2)
    theta = logits.clone().requires_grad_()
    reverse_kl(theta, ref).backward()
    torch.testing.assert_close(expected_grad(lambda t, r, y: kl_as_loss(t, r, y, "k2"), logits, ref), theta.grad)
    torch.testing.assert_close(expected_grad(kl_in_reward, logits, ref), theta.grad)


def test_k3_as_a_loss_gives_the_forward_kl_gradient():
    logits, ref = rand_logits(3)
    g = expected_grad(lambda t, r, y: kl_as_loss(t, r, y, "k3"), logits, ref)
    fwd = logits.clone().requires_grad_()
    forward_kl(fwd, ref).backward()
    rev = logits.clone().requires_grad_()
    reverse_kl(rev, ref).backward()
    torch.testing.assert_close(g, fwd.grad)
    assert (g - rev.grad).norm() > 0.1 * rev.grad.norm()  # 离 reference 远时和 reverse KL 的梯度差得多


def test_near_the_reference_k3_is_only_a_first_order_approximation():
    ref = torch.randn(5, generator=torch.Generator().manual_seed(4)).double()
    u = torch.randn(5, generator=torch.Generator().manual_seed(5)).double()
    errs = []
    for eps in (0.1, 0.01):
        logits = ref + eps * u
        g = expected_grad(lambda t, r, y: kl_as_loss(t, r, y, "k3"), logits, ref)
        rev = logits.clone().requires_grad_()
        reverse_kl(rev, ref).backward()
        errs.append(((g - rev.grad).norm() / rev.grad.norm()).item())
    # 相对误差随距离线性变小：靠近 reference 时差不多，走远了就不是同一个梯度
    assert errs[1] < 0.05
    assert 5 < errs[0] / errs[1] < 20
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py`
Expected：`test_kl_estimators.py` 收集失败，`ModuleNotFoundError: No module named 'kl_estimators'`。

- [ ] **Step 3: 实现**

`solutions/alignment-rl/kl_estimators.py`（新建）：

```python
"""KL 估计器（PyTorch）：k1、k2、k3，小词表上的精确统计，以及 KL 放进 loss 或 reward 时的梯度。"""

import torch


# @region:main
def token_logps(logits, ref_logits, tokens):
    # logits / ref_logits: (..., V)；tokens: (...)，取出采样到的 token 在 π_θ 和 π_ref 下的 log-prob
    logp = torch.log_softmax(logits, -1).gather(-1, tokens[..., None]).squeeze(-1)
    ref = torch.log_softmax(ref_logits, -1).gather(-1, tokens[..., None]).squeeze(-1)
    return logp, ref.detach()  # reference 冻结，不带梯度


def kl_estimators(logp, ref_logp):
    # logp / ref_logp: 采样到的 token 在 π_θ 和 π_ref 下的 log-prob，形状相同；token 从 π_θ 采样
    # @step:1 记 x = log(π_ref/π_θ)：k1 = −x，k2 = x²/2，k3 = eˣ − x − 1
    x = ref_logp - logp
    # 💡 k1 就是 log(π_θ/π_ref)：期望正好是 KL[π_θ‖π_ref]，但单个样本可正可负，方差大
    k1 = -x  # @hl:k1
    k2 = 0.5 * x**2  # @hl:k2
    # ⚠️ k3 = k1 + (eˣ − 1)，后一项在 π_θ 下期望为 0；π_ref 远大于 π_θ 的 token 上 eˣ 很大，一个 token 就能主导整批的 loss
    k3 = torch.expm1(x) - x  # @hl:k3
    return k1, k2, k3


def exact_stats(p, q):
    # @step:2 小词表上按 π_θ 精确求期望：p = π_θ、q = π_ref，都是 (V,) 的概率
    kl = (p * (p.log() - q.log())).sum()  # KL[π_θ‖π_ref]，RLHF 要惩罚的 reverse KL
    fkl = (q * (q.log() - p.log())).sum()  # KL[π_ref‖π_θ]，forward KL
    stats = {}
    for name, k in zip(("k1", "k2", "k3"), kl_estimators(p.log(), q.log())):
        mean = (p * k).sum()
        stats[name] = (mean, (p * (k - mean) ** 2).sum().sqrt())  # 均值、单个样本的标准差
    return kl, fkl, stats


def kl_as_loss(logits, ref_logits, tokens, which="k3"):
    # @step:3 KL 当 loss（GRPO 的做法）：在采样到的 token 上算估计量，平均后直接反传
    # ⚠️ 值的期望对，梯度不一定对（采样策略就是 π_θ 时）：k1 的期望梯度是 0，k2 给出 ∇KL[π_θ‖π_ref]，k3 给出的是 forward KL 的梯度
    k = dict(zip(("k1", "k2", "k3"), kl_estimators(*token_logps(logits, ref_logits, tokens))))[which]
    return k.mean()


def kl_in_reward(logits, ref_logits, tokens):
    # @step:4 KL 放进 reward（PPO 的做法）：k1 当成不带梯度的惩罚，乘上 log π 走策略梯度
    logp, ref = token_logps(logits, ref_logits, tokens)
    penalty = (logp - ref).detach()
    # 💡 期望梯度 E[(log π_θ − log π_ref)·∇log π_θ] 正好是 ∇KL[π_θ‖π_ref]；序列上还要把后面 token 的惩罚也算进回报
    return (penalty * logp).mean()
# @endregion
```

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm run test:py`
Expected：`164 passed`（新的 12 个）。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处改动（原文在文件里恰好出现一次，都在 `solutions/alignment-rl/kl_estimators.py`），跑 `npm run test:py`，看完改回去（文件还没提交，不能用 `git checkout` 恢复）：

1. x 的方向写反：把 `x = ref_logp - logp` 改成 `x = logp - ref_logp`。Expected：`9 failed, 155 passed`（`test_the_three_estimators`、`test_exact_stats_match_the_figure_at_s_equal_1`、`test_k1_and_k3_are_unbiased_k2_is_not[-1.5]`、`test_k1_and_k3_are_unbiased_k2_is_not[-0.5]`、`test_k1_and_k3_are_unbiased_k2_is_not[0.2]`、`test_k1_and_k3_are_unbiased_k2_is_not[1.0]`、`test_k1_and_k3_are_unbiased_k2_is_not[2.0]`、`test_monte_carlo_mean_of_k3_lands_on_the_true_kl`、`test_k3_as_a_loss_gives_the_forward_kl_gradient`）。
2. 放进 reward 时惩罚没有 detach：把 `penalty = (logp - ref).detach()` 改成 `penalty = logp - ref`。Expected：`1 failed, 163 passed`（`test_k2_as_a_loss_and_k1_in_the_reward_give_the_reverse_kl_gradient`）。
3. k3 用 exp 写、漏了 −1（常数项没有梯度，梯度测试照样通过，靠值的测试抓住）：把 `k3 = torch.expm1(x) - x` 改成 `k3 = torch.exp(x) - x`。Expected：`8 failed, 156 passed`（`test_the_three_estimators`、`test_exact_stats_match_the_figure_at_s_equal_1`、`test_k1_and_k3_are_unbiased_k2_is_not[-1.5]`、`test_k1_and_k3_are_unbiased_k2_is_not[-0.5]`、`test_k1_and_k3_are_unbiased_k2_is_not[0.2]`、`test_k1_and_k3_are_unbiased_k2_is_not[1.0]`、`test_k1_and_k3_are_unbiased_k2_is_not[2.0]`、`test_monte_carlo_mean_of_k3_lands_on_the_true_kl`）。
4. 标准差忘了减均值：把 `(p * (k - mean) ** 2).sum().sqrt()` 改成 `(p * k**2).sum().sqrt()`。Expected：`1 failed, 163 passed`（`test_exact_stats_match_the_figure_at_s_equal_1`）。

恢复后再跑一次，`164 passed`。

- [ ] **Step 6: 写失败的 E2E**

`tests/e2e/kl-estimators.spec.ts`（新建）：

```ts
import { expect, test } from '@playwright/test';
import { expectFiguresFit, hydrate, point } from './viz-helpers';

const URL = 'alignment-rl/kl-estimators/';
const CODE = 'figure.ac';
const TITLE = '「KL 估计器（k1/k2/k3）与 KL 放在哪里」那一页';

test('the implementation shows the three estimators, exact statistics and the two placements in four steps', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/alignment-rl/kl_estimators.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def token_logps(logits, ref_logits, tokens):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(5);
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(2);
  // k1、k2、k3 三行和图示联动；对比题链回图示
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  // Schulman 的博客用 url，其余是 arXiv
  await expect(page.locator('#references a[href="http://joschu.net/blog/kl-approx.html"]')).toHaveCount(1);
});

test('the estimator explorer: k1 and k3 stay unbiased, k2 overshoots as the two distributions move apart', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  // 初始：s = 1
  await expect(fig.locator('.klx')).toHaveAttribute('data-s', '1.0');
  await expect(fig.locator('.klx__dot')).toHaveCount(12);
  await expect(v('kl')).toHaveText('0.278');
  await expect(v('fkl')).toHaveText('0.285');
  await expect(v('k1-std')).toHaveText('0.709');
  await expect(v('k2-bias')).toHaveText('+0.012');
  await expect(v('k3-bias')).toHaveText('0.000');
  await expect(v('k3-std')).toHaveText('0.215');

  const s = fig.getByRole('slider', { name: 'π_ref 偏离的程度 s' });
  await s.focus();
  await s.press('End'); // s = 2
  await expect(s).toHaveAttribute('aria-valuetext', '2.0');
  await expect(v('kl')).toHaveText('1.070');
  await expect(v('k2-mean')).toHaveText('1.577');
  await expect(v('k2-bias')).toHaveText('+0.507');
  await expect(v('k1-bias')).toHaveText('0.000');
  await expect(v('k3-std')).toHaveText('0.674');
  await s.press('Home'); // s = −1.5
  await expect(s).toHaveAttribute('aria-valuetext', '−1.5');
  await expect(v('k2-mean')).toHaveText('0.649');
  await expect(v('k3-std')).toHaveText('0.480');
  for (let i = 0; i < 15; i++) await s.press('ArrowRight'); // s = 0：两个分布相同
  await expect(s).toHaveAttribute('aria-valuetext', '0.0');
  await expect(v('kl')).toHaveText('0.000');
  await expect(v('k1-std')).toHaveText('0.000');
  expect(errors).toEqual([]);
});

test('the k1, k2 and k3 lines of the code light up their curve and their row of readouts', async ({ page }, info) => {
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const code = page.locator(CODE);
  for (const k of ['k1', 'k2', 'k3']) {
    const line = code.locator(`.ac__ln[data-hl="${k}"]`);
    await expect(line, k).toHaveCount(1);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), info.project.name === 'mobile');
    await expect(fig.locator(`.klx__est--${k}[data-hl-on]`), k).toHaveCount(1);
    await expect(fig.locator(`.klx__row[data-klx="${k}"][data-hl-on]`), k).toHaveCount(1);
    // 曲线和它的点（一个 <g>）+ 读数的一行 + 代码行
    await expect(page.locator('[data-hl-on]'), k).toHaveCount(3);
  }
});

test('test mode hides the KL-as-loss step until revealed', async ({ page }) => {
  await page.goto(URL);
  const step3 = page.locator(`${CODE} .ac__seg[data-step="3"]`);
  const reveal3 = page.locator(`${CODE} [data-ac-reveal][aria-controls$="-s3"]`);
  await page.getByRole('button', { name: '自测' }).click();
  await expect(step3).toBeHidden();
  await expect(reveal3).toHaveText('第 3 步：KL 当 loss（GRPO 的做法）：在采样到的 token 上算估计量，平均后直接反传 · 点击显示');
  await reveal3.click();
  await expect(step3).toBeVisible();
  await expect(step3).toContainText('return k.mean()');
});

test('the k3 question on the PPO, DPO and GRPO page is the short version and points here; the glossary sends KL here', async ({ page }) => {
  await page.goto('alignment-rl/ppo-dpo-grpo/');
  const k3 = page.locator('#interview .qi[data-qid="align-k3-kl"]');
  await expect(k3).toContainText(TITLE);
  await expect(k3).not.toContainText('梯度未必是你想要的');
  await expect(page.locator('#gl-kl .gl-pop__link')).toHaveAttribute('href', /\/alignment-rl\/kl-estimators\/$/);
  await page.goto(URL);
  await expect(page.locator('#gl-kl .gl-pop__link')).toHaveCount(0); // 当前页就是详解
});

test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});
```

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/kl-estimators.spec.ts`
Expected：`29 page(s) built`；页面还不存在，`12 failed`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 7: 写页面**

`src/content/topics/alignment-rl/kl-estimators.mdx`（新建）：

````mdx
---
title: KL 估计器（k1/k2/k3）与 KL 放在哪里
module: alignment-rl
order: 5
summary: 只拿到采样 token 的 log-prob 时，KL 散度要靠估计量：k1 无偏但方差大，k2 方差小但有偏，k3 无偏、非负、方差小。值无偏不等于梯度对，KL 放进 reward 还是直接当 loss，得到的梯度并不一样
keyPoints:
  - 记 $x = \log\frac{\pi_\text{ref}}{\pi_\theta}$，token 从 $\pi_\theta$ 采样：$k_1 = -x$ 和 $k_3 = e^x - x - 1$ 是 $\mathbb{D}_\text{KL}[\pi_\theta\|\pi_\text{ref}]$ 的无偏估计，$k_2 = x^2/2$ 有偏；$k_3$ 的每个样本都 $\ge 0$
  - $k_3 = k_1 + (e^x - 1)$，后一项的期望为 0，是一个控制变量；两个分布接近时 $k_2$、$k_3$ 的方差都远小于 $k_1$，离得远时 $k_2$ 明显偏大
  - 值无偏不等于梯度对：采样策略就是 $\pi_\theta$ 时，2510.01555 指出 $k_1$ 放进 reward 给出 reverse KL 的正确梯度，$k_2$ 当 loss 与它等价，$k_3$ 当 loss（GRPO 的做法）只是有偏的一阶近似
  - 放进 reward 时，KL 经过 GAE 进入优势，后面 token 的惩罚也算进回报；直接当 loss 时，2506.09477 指出不考虑序列结构只得到部分梯度
  - 数据来自旧策略时还要考虑重要性权重：2505.17508 和 2510.01555 都指出 off-policy 时常见的 KL 项实现漏了这个权重，并给出修正
stats:
  - { value: "0.278", label: "本页玩具分布 s = 1 时的真实 KL；k1、k2、k3 的标准差是 0.709、0.176、0.215" }
  - { value: "+47%", label: "s = 2 时 k2 的偏差：均值 1.577，真实 KL 是 1.070" }
  - { value: "β = 0.04", label: "DeepSeekMath 里 GRPO 的 KL 系数（k3，直接加进 loss）" }
questions:
  - id: kl-unbiased
    type: 计算
    q: 记 $x = \log\frac{\pi_\text{ref}}{\pi_\theta}$，token 从 $\pi_\theta$ 采样。$k_1 = -x$、$k_2 = x^2/2$、$k_3 = e^x - x - 1$ 里哪些是 $\mathbb{D}_\text{KL}[\pi_\theta\|\pi_\text{ref}]$ 的无偏估计？证明 $k_3$ 非负且无偏，并在本页「图示」的玩具分布上（$s = 1$）算一遍。
    a: |
      - **$k_1$ 无偏**：$\mathbb{E}_{\pi_\theta}[-x] = \mathbb{E}_{\pi_\theta}\big[\log\frac{\pi_\theta}{\pi_\text{ref}}\big] = \mathbb{D}_\text{KL}[\pi_\theta\|\pi_\text{ref}]$，这就是定义。
      - **$k_3$ 非负**：$f(x) = e^x - x - 1$ 的导数 $e^x - 1$ 在 $x < 0$ 时为负、$x > 0$ 时为正，最小值 $f(0) = 0$；只有两个分布在这个 token 上概率相同时才等于 0。
      - **$k_3$ 无偏**：$\mathbb{E}_{\pi_\theta}[e^x] = \sum_o \pi_\theta(o)\frac{\pi_\text{ref}(o)}{\pi_\theta(o)} = \sum_o \pi_\text{ref}(o) = 1$，所以

      $$\mathbb{E}_{\pi_\theta}[k_3] = 1 - \mathbb{E}_{\pi_\theta}[x] - 1 = \mathbb{D}_\text{KL}[\pi_\theta\|\pi_\text{ref}]$$

      - **$k_2$ 有偏**：$\mathbb{E}[x^2/2]$ 是另一种 f-散度（$f(r) = \frac12(\log r)^2$）。它和 KL 的 $f''(1)$ 都是 1，两个分布接近时二阶以内一样，离得远就不一样了。

      $k_3 = k_1 + (e^x - 1)$：加上的一项期望为 0，所以不改变均值。因为 $\log r \le r - 1$，系数取 1 时每个样本都非负，这就是 Schulman 的博客里的推法。

      玩具分布：$\pi_\theta = (0.4, 0.3, 0.2, 0.1)$，$s = 1$ 时 $\pi_\text{ref} \approx (0.158, 0.196, 0.354, 0.292)$，四个 token 的 $x \approx (-0.928, -0.428, 0.572, 1.072)$。

      - $k_1 = (0.928, 0.428, -0.572, -1.072)$，按 $\pi_\theta$ 加权平均是 0.278，正好等于真实的 KL；后两个 token 上是负数。
      - $k_3 \approx (0.323, 0.080, 0.200, 0.849)$，加权平均也是 0.278，每个都是正数。
      - $k_2 \approx (0.431, 0.092, 0.163, 0.574)$，加权平均 0.290，比真实值大 0.012。

      顺带可以验证 $\mathbb{E}[e^x] = 0.4 \times 0.395 + 0.3 \times 0.652 + 0.2 \times 1.772 + 0.1 \times 2.921 = 1$。
  - id: kl-compare
    type: 对比
    q: 对照本页「图示」一节，把 $s$ 从 0 往两边拉，$k_1$、$k_2$、$k_3$ 的偏差和标准差各怎么变？哪个估计量更好？
    a: |
      标准差都是单个样本的，按 $\pi_\theta$ 精确算：

      - **$s = 0.2$**（两个分布很近，真实 KL 0.010）：$k_1$ 的标准差 0.142，是 KL 本身的 14 倍左右；$k_2$、$k_3$ 只有 0.009 和 0.010。$k_2$ 的偏差只有 −0.0003，几乎看不出来。
      - **$s = 1$**（KL 0.278）：$k_1$ 0.709；$k_2$ 0.176，但均值偏大 0.012；$k_3$ 0.215，没有偏差。
      - **$s = 2$**（KL 1.070）：$k_2$ 的均值是 1.577，偏大 47%，标准差 1.056；$k_3$ 无偏，标准差 0.674，三个里最小；$k_1$ 是 1.418。
      - **往负方向拉到 $s = -1.5$**（KL 0.409）：$k_2$ 的均值 0.649，偏大将近 60%；$k_3$ 的标准差 0.480，仍是最小。

      规律：$k_1$ 的标准差随 $|s|$ 线性变大，因为它的样本有正有负，要靠正负抵消才得到 KL；$k_2$ 在两个分布接近时又准又稳，离得远就偏大；$k_3$ 始终无偏、每个样本非负；在这个例子里，$s$ 在 0 到 1.3 之间时它的标准差比 $k_2$ 稍大，往负方向或 $s$ 更大时都更小。Schulman 的博客用两个高斯分布做了类似的实验：真实 KL 是 0.005 时，$k_2$ 的偏差只有 0.2%；真实 KL 是 0.5 时 $k_2$ 偏大 25%，而 $k_3$ 无偏、标准差还比 $k_2$ 略小，他的结论是 $k_3$ 看起来严格更好。

      所以只为了监控 KL 的值，$k_3$ 是更稳妥的选择。要拿它求梯度，还要看本页「推导」一节：值好不等于梯度对。
  - id: kl-gradient
    type: 概念
    q: KL 的估计值无偏，为什么梯度还可能不对？$k_1$ 放进 reward，以及 $k_1$、$k_2$、$k_3$ 直接当 loss，各得到什么梯度？
    a: |
      关键在于采样分布本身也依赖 $\theta$。真正的梯度是

      $$\nabla_\theta\,\mathbb{D}_\text{KL}[\pi_\theta\|\pi_\text{ref}] = \mathbb{E}_{y\sim\pi_\theta}\Big[\log\frac{\pi_\theta(y)}{\pi_\text{ref}(y)}\,\nabla_\theta\log\pi_\theta(y)\Big]$$

      （另一项 $\mathbb{E}[\nabla\log\pi_\theta] = 0$）。把估计量直接当 loss 时，样本是固定的，求导只对估计量本身，算出来的是 $\mathbb{E}_y[\nabla k(y)]$，不是 $\nabla\mathbb{E}_y[k(y)]$。采样策略就是 $\pi_\theta$ 时：

      - **$k_1$ 放进 reward**（PPO 的做法）：惩罚 $\log\frac{\pi_\theta}{\pi_\text{ref}}$ 不带梯度，乘上 $\nabla\log\pi_\theta$，正好是上面的式子。
      - **$k_1$ 当 loss**：$\nabla k_1 = \nabla\log\pi_\theta$，期望是 0，这一项什么也没做。
      - **$k_2$ 当 loss**：$\nabla k_2 = x\nabla x = \log\frac{\pi_\theta}{\pi_\text{ref}}\nabla\log\pi_\theta$，和上面一样，是 reverse KL 的梯度。
      - **$k_3$ 当 loss**（GRPO 的做法）：$\nabla k_3 = (1 - \frac{\pi_\text{ref}}{\pi_\theta})\nabla\log\pi_\theta$，期望是 $-\sum_y \pi_\text{ref}(y)\nabla\log\pi_\theta(y) = \nabla\,\mathbb{D}_\text{KL}[\pi_\text{ref}\|\pi_\theta]$，是 forward KL 的梯度。两个方向的 KL 在 $\pi_\theta$ 靠近 $\pi_\text{ref}$ 时二阶以内相同，所以梯度一阶近似相同，离得远就不一样了。

      2510.01555 把这几种组合整理成：on-policy 时 $k_1$ 放进 reward 是 reverse KL 有原则的做法，$k_2$ 当 loss 与它梯度等价，$k_3$ 当 loss 是有偏的一阶近似。2506.09477 也指出，把 KL 的估计值直接当 loss 求导一般是错的。

      再往下一层是 off-policy：token 是从 $\pi_\text{old}$ 采的，只有 $\pi_\theta = \pi_\text{old}$ 时上面的结论才成立，否则要乘上重要性权重 $\pi_\theta/\pi_\text{old}$。DeepSeekMath 每轮采样后只更新一次，比值恒为 1；多步更新、复用数据时，2510.01555 和 2505.17508 都指出常见的实现漏了这个权重，并给出修正。
  - id: kl-placement
    type: 开放
    q: KL 放在 reward 里还是直接加进 loss？惩罚 reverse KL 还是 forward KL？为什么很多 RLVR 的配方干脆不要 KL？数据变成 off-policy 以后，KL 应该锚在哪个策略上？
    a: |
      **放在哪里。** PPO（InstructGPT 的做法）把 $-\beta\log\frac{\pi_\theta}{\pi_\text{ref}}$ 加进每个 token 的 reward，经过 GAE 进入优势：后面 token 的 KL 惩罚也算进了前面 token 的回报，对应的是整条序列的 KL。GRPO 把 $\beta k_3$ 直接加进 loss，每个 token 只管自己那一项。2506.09477 指出，序列级 KL 的梯度要算上当前 token 对后面 token 的影响，不考虑序列结构只得到部分梯度。2512.21852 在 `Qwen2.5-7B`、`Llama-3.1-8B-Instruct`、`Qwen3-4B-Instruct-2507` 上比较了各种组合：on-policy 时梯度有偏的配置会让训练不稳定，梯度无偏的配置在分布内外的任务上都更好；off-policy（异步）时，KL 正则能帮助稳住训练。

      **reverse 还是 forward。** 常见的直觉是 reverse KL 偏向「找一个峰」，forward KL 偏向「覆盖所有峰」。2510.20817 认为这个直觉搬不到 RL 的 KL 正则上：KL 的类型决定了最优目标分布属于哪一族，系数 $\beta$ 只是在族里选一个；正则很弱、几个正确答案的奖励又相同时，最优目标本身就是单峰的，模式坍缩是这个目标设计出来的结果。它给出的修正是改变奖励的大小。

      **RLVR 为什么常去掉 KL。** DAPO 的理由是：训练长链推理时，模型本来就要离初始模型很远，不需要 KL 把它拉住。也不是都去掉：Tülu 3 的 RLVR 保留了 KL 惩罚（见「RLVR：可验证奖励的 RL」那一页）。去掉 KL 以后，验证器的漏洞更没有东西拦着，要更仔细地监控回答长度和留出集上的成绩。

      **off-policy 时锚在哪里。** 异步生成、训练和推理的数值不一致、复用旧数据，都会让采样策略和正在训练的策略分开。两篇 2026 年的工作都把 KL 锚在采样策略上：

      - 2610.18738 把 proximal 参考策略和采样策略分开，用有界的「未来 KL」功劳代替 PPO 的 clip。在 7 组匹配的 off-policy 对比里（`Qwen3-1.7B` 和 `Qwen3-4B`），它都超过 GRPO，在八个数学 benchmark 的微平均上最多高 2.58%；周期性刷新的设置下，普通的策略梯度和 `CISPO` 会崩，它不会。
      - 2610.08963（`KLPO`）把 KL 正则锚在采样策略上，改进步有闭式的 Gibbs 解，可以用采样策略自己的轨迹做最小二乘去拟合，不需要重要性权重；每个 prompt 只要一条回答，不需要 critic，也不需要一组回答。

      回答时讲清：估计值和梯度是两回事；放进 reward 管的是整条序列，放进 loss 要自己保证梯度对；去不去 KL 取决于奖励有多可靠、要走多远。
  - id: kl-impl
    type: 手撕
    q: 实现 $k_1$、$k_2$、$k_3$，以及 KL 当 loss、KL 放进 reward 两种写法。怎么用测试说明「值无偏不等于梯度对」？
    a: |
      完整代码和测试见本页「手撕」一节。估计量只有三行：

      ```python
      x = ref_logp - logp
      k1 = -x
      k2 = 0.5 * x**2
      k3 = torch.expm1(x) - x
      ```

      要点：

      1. **方向**：$x = \log\pi_\text{ref} - \log\pi_\theta$，写反了 $k_1$ 的均值就成了负的 KL。
      2. **reference 不带梯度**；放进 reward 时惩罚本身也要 detach，只乘上 $\log\pi_\theta$ 求导。
      3. **数值**：$k_3$ 用 `expm1` 在 $x$ 接近 0 时更准；$\pi_\text{ref}$ 远大于 $\pi_\theta$ 的 token 上 $e^x$ 很大，一个 token 能主导整批的 loss。

      测试的做法：在一个 5 个 token 的词表上，对每个 token 分别求梯度，再按 $\pi_\theta$ 的概率加权，得到精确的期望梯度（采样分布本身不求导，和训练时一样），然后和自动求导算出的两个方向的 KL 的梯度比较：

      - $k_1$ 当 loss：期望梯度是 0。
      - $k_2$ 当 loss、$k_1$ 放进 reward：等于 reverse KL 的梯度。
      - $k_3$ 当 loss：等于 forward KL 的梯度；离 reference 近时和 reverse KL 的梯度只差一阶小量，测试里距离缩小到十分之一，相对误差也缩小到十分之一左右。

      另外两个测试锁定本页「图示」在 $s = 1$ 时的数字，并用 20 万个样本的蒙特卡洛均值验证 $k_3$ 无偏。
related: [ppo-dpo-grpo, ppo-clip-gae]
papers:
  - { title: "Approximating KL Divergence (John Schulman's blog)", url: "http://joschu.net/blog/kl-approx.html", year: 2020 }
  - { title: "Training language models to follow instructions with human feedback", arxiv: "2203.02155", year: 2022 }
  - { title: "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models", arxiv: "2402.03300", year: 2024 }
  - { title: "DAPO: An Open-Source LLM Reinforcement Learning System at Scale", arxiv: "2503.14476", year: 2025 }
  - { title: "On the Design of KL-Regularized Policy Gradient Algorithms for LLM Reasoning", arxiv: "2505.17508", year: 2025 }
  - { title: "On a few pitfalls in KL divergence gradient estimation for RL", arxiv: "2506.09477", year: 2025 }
  - { title: "Rethinking KL Regularization in RLHF: From Value Estimation to Gradient Optimization", arxiv: "2510.01555", year: 2025 }
  - { title: "KL-Regularized Reinforcement Learning is Designed to Mode Collapse", arxiv: "2510.20817", year: 2025 }
  - { title: "A Comedy of Estimators: On KL Regularization in RL Training of LLMs", arxiv: "2512.21852", year: 2025 }
  - { title: "On KL-Regularized Policy Optimization", arxiv: "2610.08963", year: 2026 }
  - { title: "Enabling Token-wise Importance Sampling in Off-Policy RLVR with Proximal KL Regularization", arxiv: "2610.18738", year: 2026 }
reviewed: false
updated: 2026-12-15
---
import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import KlEstimatorExplorer from '@/components/viz/KlEstimatorExplorer';

## 直觉

RLHF 和 GRPO 都要用 $\mathbb{D}_\text{KL}[\pi_\theta\|\pi_\text{ref}]$ 拉住 policy，不让它离 reference 太远。整条回答的 KL 要对所有可能的回答求和，算不出来；每个位置上两个分布的 KL 倒是能对整个词表求和，但要同时留着两份完整的 logits。实际的做法是只留采样到的 token 在两个模型下的 log-prob，用样本来估计。

记 $x = \log\frac{\pi_\text{ref}}{\pi_\theta}$（采样到的那个 token 上），常用的估计量有三个，名字来自 Schulman 2020 年的博客：

- $k_1 = -x$：直接用定义，无偏，但单个样本可正可负，方差大。
- $k_2 = x^2/2$：每个样本都非负、方差小，但有偏。
- $k_3 = e^x - x - 1$：无偏、每个样本都非负，方差也小。GRPO 用的就是它。

估计「值」只是一半。KL 最终要拿来求梯度：放进每个 token 的 reward（PPO），还是直接加进 loss（GRPO），得到的梯度并不相同。

<mark>估计量的期望对，不等于拿它求导得到的梯度对。</mark>

## 图示

<KlEstimatorExplorer client:visible />

三条曲线是三个估计量随 $x$ 的变化，每条曲线上的 4 个点是玩具分布的 4 个 token（点越大，$\pi_\theta$ 的概率越高），水平虚线是真实的 KL。拖动「π_ref 偏离的程度 s」：

- $s$ 接近 0 时，4 个点都挤在原点附近，$k_2$ 和 $k_3$ 的曲线几乎重合（$e^x - x - 1 = x^2/2 + x^3/6 + \cdots$），两者的标准差都比 $k_1$ 小一个数量级；
- $s$ 变大，$x$ 散开：$k_1$ 有两个点落到 0 以下，要靠正负抵消才得到 KL；$k_2$ 的点整体偏高，均值超过真实的 KL；$k_3$ 的点都在 0 以上，均值仍然等于真实的 KL。

读数里「反方向 KL」是 $\mathbb{D}_\text{KL}[\pi_\text{ref}\|\pi_\theta]$，本页「推导」一节会用到：把 $k_3$ 直接当 loss 求导，得到的是它的梯度。

电脑上把鼠标移到「手撕」里带琥珀色竖线的三行代码上（手机上点一下），图里对应的曲线、它上面的 4 个点和读数的那一行会一起高亮。

## 推导

**三个估计量。** token $y \sim \pi_\theta$，$x = \log\frac{\pi_\text{ref}(y)}{\pi_\theta(y)}$，$r = e^x$。因为 $\mathbb{E}_{\pi_\theta}[r] = \sum_y \pi_\text{ref}(y) = 1$，$r - 1$ 是一个期望为 0 的量，可以拿来当控制变量：

$$
k_1 = -x, \qquad k_3 = k_1 + (r - 1) = e^x - x - 1, \qquad \mathbb{E}[k_1] = \mathbb{E}[k_3] = \mathbb{D}_\text{KL}[\pi_\theta\|\pi_\text{ref}]
$$

$\log r \le r - 1$ 保证 $k_3 \ge 0$。$k_2 = \frac12 x^2$ 的期望是另一种 f-散度，和 KL 在两个分布接近时二阶以内相同，所以偏差在 $s$ 小时很小。

**梯度。** 真正要的梯度是 $\nabla\mathbb{D}_\text{KL}[\pi_\theta\|\pi_\text{ref}] = \mathbb{E}\big[\log\frac{\pi_\theta}{\pi_\text{ref}}\,\nabla\log\pi_\theta\big]$。把估计量当 loss 时，采样分布不求导，得到的是 $\mathbb{E}[\nabla k]$：

$$
\mathbb{E}[\nabla k_1] = 0, \qquad \mathbb{E}[\nabla k_2] = \nabla\,\mathbb{D}_\text{KL}[\pi_\theta\|\pi_\text{ref}], \qquad \mathbb{E}[\nabla k_3] = \nabla\,\mathbb{D}_\text{KL}[\pi_\text{ref}\|\pi_\theta]
$$

$k_1$ 放进 reward、不带梯度地乘上 $\nabla\log\pi_\theta$，得到的也是 reverse KL 的梯度。以上都假设采样策略就是 $\pi_\theta$。

**放进 reward。** PPO 的每个 token 的 reward 是

$$
r_t = \mathbb{1}[t = T]\; r_\phi(x, y) - \beta\log\frac{\pi_{\theta_\text{old}}(y_t \mid s_t)}{\pi_\text{ref}(y_t \mid s_t)}
$$

KL 惩罚经过 GAE 进入优势，后面 token 的惩罚也算进前面 token 的回报，管的是整条序列的 KL。这一步的细节见「PPO 细节：clip、GAE 与 value model」那一页。

<Callout type="warn">
上面的梯度都假设采样策略就是 $\pi_\theta$。多步更新、复用数据、异步生成时，token 来自旧的策略，KL 项也要乘上重要性权重，或者干脆把 KL 锚在采样策略上（见本页「面试追问」一节）。
</Callout>

## 手撕

下面实现三个估计量、小词表上的精确统计，以及 KL 当 loss 和放进 reward 两种写法。测试检查：本页「图示」在 $s = 1$ 时的数字；$k_1$、$k_3$ 在任何 $s$ 下都无偏，$k_2$ 不是；蒙特卡洛均值落在真实的 KL 上；四种写法的期望梯度分别是 0、reverse KL、reverse KL 和 forward KL 的梯度；靠近 reference 时 $k_3$ 的梯度只差一阶小量。带琥珀色竖线的三行和上面的图联动。

<AnnotatedCode src="alignment-rl/kl_estimators.py" region="main" />
````

- [ ] **Step 8: `KL` 的 topic**

`src/data/glossary.ts`，`KL` 那一条：

原文：

```ts
      desc: '衡量两个分布差多少，不对称。对齐训练里用它限制 policy 离 reference 的距离。',
    },
```

改成：

```ts
      desc: '衡量两个分布差多少，不对称。对齐训练里用它限制 policy 离 reference 的距离。',
      topic: 'kl-estimators',
    },
```

- [ ] **Step 9: ppo-dpo-grpo：`align-k3-kl` 改短（E3），推导一节的一句，`related`**

`src/content/topics/alignment-rl/ppo-dpo-grpo.mdx`，整道 `align-k3-kl`（从 `  - id: align-k3-kl` 到 GRPO 和 PPO 放 KL 的那一段为止，下一行 `  - id: align-dpo-loss-impl` 不动）：

原文：

```mdx
  - id: align-k3-kl
    type: 计算
    q: GRPO 用 $\frac{\pi_\text{ref}}{\pi_\theta} - \log\frac{\pi_\text{ref}}{\pi_\theta} - 1$ 估计 KL 散度。证明它非负，并且是 $\mathbb{D}_\text{KL}[\pi_\theta\|\pi_\text{ref}]$ 的无偏估计。
    a: |
      记 $x = \log\frac{\pi_\text{ref}(o_t)}{\pi_\theta(o_t)}$，这个估计量是 $k_3 = e^x - x - 1$。

      - **非负**：$f(x) = e^x - x - 1$ 的导数 $f'(x) = e^x - 1$ 在 $x < 0$ 时为负、$x > 0$ 时为正，最小值是 $f(0) = 0$。所以 $k_3 \ge 0$，只有两个分布在这个 token 上概率相同时才等于 0。
      - **无偏**：token 是从 $\pi_\theta$ 采样的，$\mathbb{E}_{\pi_\theta}\big[\frac{\pi_\text{ref}}{\pi_\theta}\big] = \sum_o \pi_\text{ref}(o) = 1$，所以

      $$\mathbb{E}_{\pi_\theta}[k_3] = 1 - \mathbb{E}_{\pi_\theta}\Big[\log\frac{\pi_\text{ref}}{\pi_\theta}\Big] - 1 = \mathbb{E}_{\pi_\theta}\Big[\log\frac{\pi_\theta}{\pi_\text{ref}}\Big] = \mathbb{D}_\text{KL}[\pi_\theta\|\pi_\text{ref}]$$

      - **值无偏，梯度未必是你想要的**：把 $k_3$ 直接放进 loss，期望梯度是 $\nabla \mathrm{KL}[\pi_\text{ref} \| \pi_\theta]$（这是 forward KL 的梯度；RLHF 里要估计、要惩罚的 $\mathbb{D}_\text{KL}[\pi_\theta\|\pi_\text{ref}]$ 是 reverse KL）；而且 token 是从 $\pi_\text{old}$ 采的，只有 $\pi_\theta = \pi_\text{old}$ 时值才无偏。DeepSeekMath 每轮采样后只更新一次，比值恒为 1，clip 实际不起作用。

      对比最直接的估计 $k_1 = -x = \log\frac{\pi_\theta}{\pi_\text{ref}}$：它也无偏，但单个样本可以是负数。$k_3$ 等于 $k_1$ 加上一个期望为 0 的项 $e^x - 1$，每个样本都非负；两个分布接近时方差通常也更小。

      GRPO 和 PPO 放 KL 的位置也不一样：PPO（InstructGPT 的做法）把 $-\beta\log\frac{\pi_\theta}{\pi_\text{ref}}$ 加进每个 token 的 reward，经过 GAE 进入优势；GRPO 把 $\beta k_3$ 直接加进 loss，不参与优势的计算。
```

改成：

```mdx
  - id: align-k3-kl
    type: 计算
    q: GRPO 用 $\frac{\pi_\text{ref}}{\pi_\theta} - \log\frac{\pi_\text{ref}}{\pi_\theta} - 1$ 估计 KL 散度。证明它非负，并且是 $\mathbb{D}_\text{KL}[\pi_\theta\|\pi_\text{ref}]$ 的无偏估计。
    a: |
      记 $x = \log\frac{\pi_\text{ref}(o_t)}{\pi_\theta(o_t)}$，这个估计量是 $k_3 = e^x - x - 1$。

      - **非负**：$e^x \ge 1 + x$，只有 $x = 0$（两个分布在这个 token 上概率相同）时取等号。
      - **无偏**：token 从 $\pi_\theta$ 采样，$\mathbb{E}_{\pi_\theta}[e^x] = \sum_o \pi_\text{ref}(o) = 1$，所以 $\mathbb{E}_{\pi_\theta}[k_3] = -\mathbb{E}_{\pi_\theta}[x] = \mathbb{D}_\text{KL}[\pi_\theta\|\pi_\text{ref}]$。

      两点追问：值无偏不等于梯度对，采样策略就是 $\pi_\theta$ 时，把 $k_3$ 直接当 loss 求导，期望梯度是 forward KL $\mathbb{D}_\text{KL}[\pi_\text{ref}\|\pi_\theta]$ 的梯度；PPO 把 KL 加进每个 token 的 reward、经过 GAE 进入优势，GRPO 把 $\beta k_3$ 直接加进 loss。和 $k_1$、$k_2$ 的比较、几种放法的梯度，见「KL 估计器（k1/k2/k3）与 KL 放在哪里」那一页。
```

同一个文件，推导一节「GRPO」那一段里的一句：

原文：

```mdx
KL 用 $k_3$ 估计（推导见面试追问），直接放进 loss，不进 reward。
```

改成：

```mdx
KL 用 $k_3$ 估计，直接放进 loss，不进 reward。为什么非负、无偏，以及这样求导得到的是哪个 KL 的梯度，见「KL 估计器（k1/k2/k3）与 KL 放在哪里」那一页。
```

同一个文件：

原文：

```mdx
related: [zero-fsdp, rlhf-rlaif, reward-models, rlvr, ppo-clip-gae]
```

改成：

```mdx
related: [zero-fsdp, rlhf-rlaif, reward-models, rlvr, ppo-clip-gae, kl-estimators]
```

- [ ] **Step 10: rlhf-rlaif 和 ppo-clip-gae 的指向**

`src/content/topics/alignment-rl/rlhf-rlaif.mdx`，`rlhf-kl-ptx` 答案的最后一句：

原文：

```mdx
KL 怎么估计见「PPO、DPO 与 GRPO」那一页。
```

改成：

```mdx
KL 怎么估计见「KL 估计器（k1/k2/k3）与 KL 放在哪里」那一页。
```

`src/content/topics/alignment-rl/ppo-clip-gae.mdx`，推导一节「RLHF 里的 reward」那一段的最后一句：

原文：

```mdx
所以 KL 是通过 GAE 进入优势的，和 GRPO 把 KL 直接加进 loss 不同。
```

改成：

```mdx
所以 KL 是通过 GAE 进入优势的，和 GRPO 把 KL 直接加进 loss 不同。两种放法得到的梯度有什么区别，见「KL 估计器（k1/k2/k3）与 KL 放在哪里」那一页。
```

同一个文件：

原文：

```mdx
related: [ppo-dpo-grpo, rlvr]
```

改成：

```mdx
related: [ppo-dpo-grpo, rlvr, kl-estimators]
```

- [ ] **Step 11: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/kl-estimators.spec.ts tests/e2e/ppo-dpo-grpo.spec.ts tests/e2e/rlhf-rlaif.spec.ts tests/e2e/ppo-clip-gae.spec.ts`
Expected：`30 page(s) built`；`43 passed`、`1 skipped`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 12: README**

`README.md`，联动 key 清单（Task 2 加的 ppo-clip-gae 那一段的最后）：

原文：

```markdown
`lam`（GAE 的 16 根权重柱和 `gae` 里递推的一行）；
```

改成：

```markdown
`lam`（GAE 的 16 根权重柱和 `gae` 里递推的一行）；kl-estimators 的 `k1`、`k2`、`k3`（可调图里的一条曲线和它上面的 4 个点、读数的一行，以及 `kl_estimators` 里对应的一行）；
```

同一个文件，「手撕代码」一节现有解法的清单（Task 2 加的 `ppo_clip_gae.py` 那一条的最后）：

原文：

```markdown
测试从 `ppo_dpo_grpo` 导入 `grpo_loss` 做对照）、
```

改成：

```markdown
测试从 `ppo_dpo_grpo` 导入 `grpo_loss` 做对照）、`alignment-rl/kl_estimators.py`（k1、k2、k3，小词表上的精确统计，KL 当 loss 和放进 reward 两种写法，PyTorch；测试在 5 个 token 的词表上精确求期望梯度，和两个方向的 KL 的梯度比较）、
```

- [ ] **Step 13: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  374 passed (374)`（本任务不加单元测试）；pytest `164 passed`；`30 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`367 passed`、`11 skipped`（本页的 spec 12 个，samples 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 41、对比 20、计算 21、开放 16、手撕 15，共 113 题。

- [ ] **Step 14: 人工看一遍**

`npm run preview`，打开 `http://localhost:4399/alignment-rl/kl-estimators/`：
- 1280 宽：图例一行在最上面（三个名字不互相压住），三条曲线样式不同（k1 灰色虚线、k2 紫色、k3 主色），每条曲线上 4 个点，点越大 $\pi_\theta$ 的概率越高；水平虚线是真实的 KL。读数四行：第一行两个方向的 KL，下面三行是 k1、k2、k3 的均值、偏差、标准差（$s = 1$ 时 0.278、0.285；k2 的偏差 +0.012）。
- 把 s 拖到 0：4 个点都在原点，所有读数是 0.000，没有「−0.000」。拖到 2：k2 的点整体偏高，偏差 +0.507。拖到 −1.5：滑块旁边显示「−1.5」（负号是 −）。
- 鼠标移到「手撕」里带琥珀色竖线的三行：对应的曲线、它的 4 个点、图例和读数的那一行一起高亮。
- 推导一节的三个公式块正常渲染；`Callout` 是警示样式。
- 390 宽：图缩到屏幕宽度内，图例还在一行；读数折行但不横向溢出；「手撕」的代码块在自己的框里横向滚动。
- 暗色主题：三条曲线、虚线和读数都看得清，高亮的读数行底色看得出来。
- `KL` 的弹框里没有「详解」链接（就是本页）；在 ppo-dpo-grpo、rlhf-rlaif、ppo-clip-gae 页上点 `KL` 能跳到本页。论文列表第一项是 Schulman 的博客，链接到 joschu.net。
- ppo-dpo-grpo 页：`align-k3-kl` 只剩两行证明和一段「两点追问」，最后指向本页；推导一节 GRPO 那一段的指向也在；底部「相关知识点」有本页，本页底部也链回 ppo-dpo-grpo 和 ppo-clip-gae。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 15: 提交**

```bash
git add solutions/alignment-rl/kl_estimators.py solutions/alignment-rl/test_kl_estimators.py tests/e2e/kl-estimators.spec.ts src/content/topics/alignment-rl/kl-estimators.mdx src/data/glossary.ts src/content/topics/alignment-rl/ppo-dpo-grpo.mdx src/content/topics/alignment-rl/rlhf-rlaif.mdx src/content/topics/alignment-rl/ppo-clip-gae.mdx README.md
git commit -m "feat: kl-estimators topic with estimator and gradient tests and E2E; move the k3 proof out of ppo-dpo-grpo"
```


---

### Task 5: dpo-variants 的图（`DpoLossPanel`）

**推荐模型：** cheap（数据、组件、测试都给全了，照抄）

**Files:**
- Create: `src/lib/dpo-loss.ts`、`src/components/viz/DpoLossPanel.tsx`、`tests/unit/dpo-loss.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加）、`README.md`

**Interfaces:**
- Consumes：图元 `Board`（`framed={false}`）。
- Produces：
  - `src/lib/dpo-loss.ts`：`DlpKind = 'dpo' | 'ipo' | 'kto' | 'simpo'`、`DLP_KINDS`、`DLP_TAU = 0.25`、`DLP_GAMMA = 1`；`dlpLoss(kind, m, bad = false)`（KTO 的 `bad` 是坏的回答那条）；`DLP_SPEC: Record<DlpKind, { ref, len, target?: { m, label }, pair }>`；几何 `DL`、`DL_H`、`dlX`、`dlY`、`dlpPath(kind, bad = false)`。
  - 组件 `<DpoLossPanel kind="dpo|ipo|kto|simpo" />`（默认导出，静态），外层 `div.dlp[data-dlp]`。
  - 类名和 key：DPO 对照虚线 `path.dlp__base`（DPO 自己的面板没有）；`g.dlp__loss[data-hl="margin"]` 里是 `path.dlp__curve`（KTO 多一条 `dlp__curve--bad`）、IPO 和 SimPO 的 `line.dlp__target` 和它的文字（「目标 2」「γ = 1」）；圆点 `circle.dlp__dot`。
  - 读数 `div.dlp__read` 里的 `b[data-v="zero"]`（m = 0 时的 loss，两位小数）；两个标签 `span.dlp__tag[data-hl="ref"]`（「要 π_ref」或「不要 π_ref」）和 `span.dlp__tag[data-hl="len"]`（「序列求和」或「按长度平均」），和 DPO 不同的加 `dlp__tag--diff`。
  - Task 6 的页面和 E2E 用到这些类名和文字。

- [ ] **Step 1: 写失败的单元测试**

`tests/unit/dpo-loss.test.tsx`（新建）：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import DpoLossPanel from '../../src/components/viz/DpoLossPanel';
import { DLP_KINDS, DLP_SPEC, dlpLoss, dlpPath, dlX, dlY } from '../../src/lib/dpo-loss';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('dlpLoss', () => {
  it('at m = 0 (policy equals reference): DPO log 2, IPO 1/(2τ)² = 4, KTO 0.5 for both, SimPO log(1 + e^γ)', () => {
    expect(dlpLoss('dpo', 0)).toBeCloseTo(Math.log(2), 12);
    expect(dlpLoss('ipo', 0)).toBeCloseTo(4, 12);
    expect(dlpLoss('kto', 0)).toBeCloseTo(0.5, 12);
    expect(dlpLoss('kto', 0, true)).toBeCloseTo(0.5, 12);
    expect(dlpLoss('simpo', 0)).toBeCloseTo(Math.log(1 + Math.E), 12);
  });
  it('DPO keeps falling as the margin grows, IPO turns back up past its target, SimPO is DPO shifted by γ', () => {
    for (let m = -3; m < 4; m += 0.5) expect(dlpLoss('dpo', m + 0.5)).toBeLessThan(dlpLoss('dpo', m));
    expect(dlpLoss('ipo', 2)).toBeCloseTo(0, 12);
    expect(dlpLoss('ipo', 3)).toBeGreaterThan(dlpLoss('ipo', 2.5));
    for (const m of [-2, 0, 1.5, 3]) expect(dlpLoss('simpo', m)).toBeCloseTo(dlpLoss('dpo', m - 1), 12);
    // KTO 的两条线关于 m = 0 对称，加起来是 1：有上界，m 越大越饱和
    for (const m of [-2, 0.5, 3]) expect(dlpLoss('kto', m) + dlpLoss('kto', m, true)).toBeCloseTo(1, 12);
    expect(dlpLoss('dpo', -1000)).toBeCloseTo(1000, 6); // 不溢出：直接写 log(1 + eˣ) 会得到 Infinity
  });
  it('only SimPO drops the reference and averages over length; IPO and SimPO have a target line', () => {
    expect(DLP_KINDS.filter((k) => !DLP_SPEC[k].ref)).toEqual(['simpo']);
    expect(DLP_KINDS.filter((k) => DLP_SPEC[k].len)).toEqual(['simpo']);
    expect(DLP_SPEC.ipo.target).toEqual({ m: 2, label: '目标 2' });
    expect(DLP_SPEC.simpo.target).toEqual({ m: 1, label: 'γ = 1' });
  });
});

describe('geometry', () => {
  it('maps m ∈ [−3, 4] and loss ∈ [0, 4.5] onto the panel; IPO starts where it crosses the top', () => {
    expect([dlX(-3), dlX(0), dlX(2), dlX(4)]).toEqual([18, 67.71, 100.86, 134]);
    expect([dlY(4.5), dlY(0)]).toEqual([12, 96]);
    expect(() => dlY(4.6)).toThrow('outside');
    expect(dlpPath('dpo')).toMatch(/^M18,39\.09 L/);
    expect(dlpPath('dpo').endsWith('L134,95.66')).toBe(true);
    expect(dlpPath('ipo')).toMatch(/^M65\.7,12 L66\.06,13\.68 L67\.71,21\.33 L/); // 第二个点是 m = −0.1
    expect(dlpPath('ipo').endsWith('L134,21.33')).toBe(true);
    expect(dlpPath('simpo')).toMatch(/^M18,20\.99 L/);
  });
});

describe('DpoLossPanel', () => {
  it('DPO: one curve, no DPO baseline, no target, starts at log 2, keeps the reference and sums', () => {
    const html = renderToStaticMarkup(<DpoLossPanel kind="dpo" />);
    expect(html).toContain('data-dlp="dpo"');
    expect(count(html, /class="dlp__curve/g)).toBe(1);
    expect(count(html, /class="dlp__base"/g)).toBe(0);
    expect(count(html, /class="dlp__target"/g)).toBe(0);
    expect(html).toContain(`cx="${dlX(0)}" cy="${dlY(Math.log(2))}"`);
    expect(html).toContain('data-v="zero">0.69<');
    expect(html).toContain('<span class="dlp__tag" data-hl="ref">要 π_ref</span>');
    expect(html).toContain('<span class="dlp__tag" data-hl="len">序列求和</span>');
  });
  it('IPO: the DPO baseline, a target line at 2 and a loss of 4 at m = 0', () => {
    const html = renderToStaticMarkup(<DpoLossPanel kind="ipo" />);
    expect(count(html, /class="dlp__base"/g)).toBe(1);
    expect(html).toContain(`<line class="dlp__target" x1="${dlX(2)}"`);
    expect(html).toContain('>目标 2<');
    expect(html).toContain('data-v="zero">4.00<');
  });
  it('KTO: two curves (good and bad answers) in the margin group, 0.50 at m = 0', () => {
    const html = renderToStaticMarkup(<DpoLossPanel kind="kto" />);
    expect(count(html, /class="dlp__curve( dlp__curve--bad)?"/g)).toBe(2);
    expect(count(html, /class="dlp__curve dlp__curve--bad"/g)).toBe(1);
    expect(html).toContain('<g class="dlp__loss" data-hl="margin">');
    expect(html).toContain('data-v="zero">0.50<');
  });
  it('SimPO: no reference, length-averaged, γ line at 1 and 1.31 at m = 0; the two differences are marked', () => {
    const html = renderToStaticMarkup(<DpoLossPanel kind="simpo" />);
    expect(html).toContain('<span class="dlp__tag dlp__tag--diff" data-hl="ref">不要 π_ref</span>');
    expect(html).toContain('<span class="dlp__tag dlp__tag--diff" data-hl="len">按长度平均</span>');
    expect(html).toContain(`<line class="dlp__target" x1="${dlX(1)}"`);
    expect(html).toContain('data-v="zero">1.31<');
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/dpo-loss.test.tsx`
Expected：失败，`Failed to resolve import`（组件和数据文件还不存在）。

- [ ] **Step 3: 实现数据和几何**

`src/lib/dpo-loss.ts`（新建）：

```ts
/**
 * dpo-variants 页「图示」的数据和几何：DPO、IPO、KTO、SimPO 的 loss 随 margin m 的变化。
 * 各面板的 m：DPO 是 β 乘上两个 log-ratio 之差，IPO 是不乘 β 的 log-ratio 之差 h，
 * KTO 是 β(r − z0)（单条回答的隐式 reward 减参考点），SimPO 是 β 乘上两个平均 log-prob 之差。
 */

export type DlpKind = 'dpo' | 'ipo' | 'kto' | 'simpo';
export const DLP_KINDS: readonly DlpKind[] = ['dpo', 'ipo', 'kto', 'simpo'];

/** IPO 的 τ（目标 1/(2τ) = 2）和 SimPO 的 γ */
export const DLP_TAU = 0.25;
export const DLP_GAMMA = 1;

const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));
/** log(1 + eˣ)，两边都不溢出 */
const softplus = (x: number) => (x > 0 ? x + Math.log1p(Math.exp(-x)) : Math.log1p(Math.exp(x)));

/** loss 随 m 的变化；KTO 的 bad = true 是坏的回答那条 */
export function dlpLoss(kind: DlpKind, m: number, bad = false): number {
  switch (kind) {
    case 'dpo':
      return softplus(-m); // −log σ(m)
    case 'ipo':
      return (m - 1 / (2 * DLP_TAU)) ** 2;
    case 'kto':
      return bad ? sigmoid(m) : 1 - sigmoid(m);
    case 'simpo':
      return softplus(-(m - DLP_GAMMA)); // −log σ(m − γ)
  }
}

export interface DlpSpec {
  /** 要不要 reference model */
  ref: boolean;
  /** 隐式 reward 用按长度平均的 log-prob（否则是整条回答求和） */
  len: boolean;
  /** 竖虚线：IPO 的目标 1/(2τ)、SimPO 的 γ */
  target?: { m: number; label: string };
  /** KTO 有好、坏两条曲线 */
  pair: boolean;
}

export const DLP_SPEC: Record<DlpKind, DlpSpec> = {
  dpo: { ref: true, len: false, pair: false },
  ipo: { ref: true, len: false, target: { m: 1 / (2 * DLP_TAU), label: '目标 2' }, pair: false },
  kto: { ref: true, len: false, pair: true },
  simpo: { ref: false, len: true, target: { m: DLP_GAMMA, label: 'γ = 1' }, pair: false },
};

/** 几何：m ∈ [−3, 4]，loss ∈ [0, 4.5]，超出上界的部分不画 */
export const DL = { W: 140, X0: 18, X1: 134, TOP: 12, PLOT_H: 84, X_MIN: -3, X_MAX: 4, Y_MAX: 4.5, STEP: 0.1 } as const;
export const DL_H = DL.TOP + DL.PLOT_H + 16;

const r2 = (v: number) => Number(v.toFixed(2));

export function dlX(m: number): number {
  if (m < DL.X_MIN - 1e-9 || m > DL.X_MAX + 1e-9) throw new Error(`m = ${m} is outside the plot`);
  return r2(DL.X0 + ((m - DL.X_MIN) / (DL.X_MAX - DL.X_MIN)) * (DL.X1 - DL.X0));
}

export function dlY(v: number): number {
  if (v < -1e-9 || v > DL.Y_MAX + 1e-9) throw new Error(`loss = ${v} is outside the plot`);
  return r2(DL.TOP + (1 - v / DL.Y_MAX) * DL.PLOT_H);
}

/** 曲线：每 0.1 取一个点；IPO 从曲线穿过上界的地方开始画 */
export function dlpPath(kind: DlpKind, bad = false): string {
  const start = kind === 'ipo' ? Math.max(DL.X_MIN, 1 / (2 * DLP_TAU) - Math.sqrt(DL.Y_MAX)) : DL.X_MIN;
  const xs = [start];
  const n = Math.round((DL.X_MAX - DL.X_MIN) / DL.STEP);
  for (let i = 0; i <= n; i++) {
    const m = DL.X_MIN + i * DL.STEP;
    if (m > start + 1e-9) xs.push(m);
  }
  return xs.map((m, i) => `${i === 0 ? 'M' : 'L'}${dlX(m)},${dlY(dlpLoss(kind, m, bad))}`).join(' ');
}
```

- [ ] **Step 4: 实现组件**

`src/components/viz/DpoLossPanel.tsx`（新建）：

```tsx
import { DL, DL_H, DLP_SPEC, dlpLoss, dlpPath, dlX, dlY, type DlpKind } from '../../lib/dpo-loss';
import { Board } from './primitives/Board';

const TICKS = [-2, 0, 2, 4];
const NAME: Record<DlpKind, string> = { dpo: 'DPO', ipo: 'IPO', kto: 'KTO', simpo: 'SimPO' };

interface Props {
  kind: DlpKind;
}

/**
 * 一种 DPO 变体的 loss 随 margin m 的变化（Compare 面板，静态）：实线是这种方法，虚线是 DPO 作对照；
 * KTO 的实线是好的回答、点线是坏的回答；竖虚线是 IPO 的目标和 SimPO 的 γ；圆点是 m = 0（policy 等于 reference）的位置。
 * 下面两个标签：要不要 reference，序列 log-prob 是求和还是按长度平均。
 * 联动 key：margin（曲线和竖虚线 ↔ 维度表「margin 越大时」）、ref、len（两个标签 ↔ 维度表的同名列 ↔ dpo_variants.py 里对应的行）。
 */
export default function DpoLossPanel({ kind }: Props) {
  const spec = DLP_SPEC[kind];
  const zero = dlpLoss(kind, 0);
  const base = DL.TOP + DL.PLOT_H;
  return (
    <div className="dlp" data-dlp={kind}>
      <Board width={DL.W} height={DL_H} label={`${NAME[kind]} 的 loss 随 margin 的变化，margin 为 0 时是 ${zero.toFixed(2)}`} framed={false}>
        <line className="dlp__axis" x1={DL.X0} y1={base} x2={DL.X1} y2={base} />
        <line className="dlp__axis" x1={dlX(0)} y1={DL.TOP} x2={dlX(0)} y2={base} />
        {kind !== 'dpo' && <path className="dlp__base" d={dlpPath('dpo')} />}
        <g className="dlp__loss" data-hl="margin">
          <path className="dlp__curve" d={dlpPath(kind)} />
          {spec.pair && <path className="dlp__curve dlp__curve--bad" d={dlpPath(kind, true)} />}
          {spec.target && (
            <>
              <line className="dlp__target" x1={dlX(spec.target.m)} y1={DL.TOP} x2={dlX(spec.target.m)} y2={base} />
              <text className="dlp__tick" x={dlX(spec.target.m) + 3} y={DL.TOP + 8}>
                {spec.target.label}
              </text>
            </>
          )}
        </g>
        <circle className="dlp__dot" cx={dlX(0)} cy={dlY(zero)} r={3} />
        {TICKS.map((t) => (
          <text key={t} className="dlp__tick" x={dlX(t)} y={base + 10} textAnchor="middle">
            {t < 0 ? `−${-t}` : t}
          </text>
        ))}
      </Board>
      <div className="dlp__read mono">
        {'m = 0 时 '}<b data-v="zero">{zero.toFixed(2)}</b>
      </div>
      <div className="dlp__tags">
        <span className={spec.ref ? 'dlp__tag' : 'dlp__tag dlp__tag--diff'} data-hl="ref">
          {spec.ref ? '要 π_ref' : '不要 π_ref'}
        </span>
        <span className={spec.len ? 'dlp__tag dlp__tag--diff' : 'dlp__tag'} data-hl="len">
          {spec.len ? '按长度平均' : '序列求和'}
        </span>
      </div>
    </div>
  );
}
```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/dpo-loss.test.tsx`
Expected：`Tests  8 passed (8)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- DpoLossPanel（dpo-variants 的 Compare 面板：loss 随 margin 的变化） ---------- */
.dlp .viz-svg { max-width: 220px; margin-inline: auto; }
.dlp__axis { stroke: var(--viz-muted); stroke-width: 1; }
.dlp__base { fill: none; stroke: var(--viz-muted); stroke-width: 1; stroke-dasharray: 4 3; }
.dlp__curve { fill: none; stroke: var(--accent); stroke-width: 2; }
.dlp__curve--bad { stroke-dasharray: 2 2; }
.dlp__target { stroke: var(--text-2); stroke-width: 1; stroke-dasharray: 3 2; }
.dlp__dot { fill: var(--accent); stroke: var(--surface); stroke-width: 1.2; }
.viz-svg .dlp__tick { font-size: 9px; fill: var(--text-2); }
.dlp__read { margin-top: 4px; font-size: 0.72rem; text-align: center; color: var(--text-2); }
.dlp__read b { color: var(--accent); }
.dlp__tags { display: flex; flex-wrap: wrap; justify-content: center; gap: 4px; margin-top: 4px; }
.dlp__tag { padding: 0 5px; border: 1px solid var(--border); border-radius: 4px; font-size: 0.7rem; line-height: 1.5; color: var(--text-2); }
.dlp__tag--diff { border-color: var(--warn); color: var(--warn-text); }
.dlp__tag[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
```

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处改动（原文在文件里恰好出现一次，都在 `src/lib/dpo-loss.ts`），跑 `npx vitest run tests/unit/dpo-loss.test.tsx`，看完改回去（文件还没提交，不能用 `git checkout` 恢复）：

1. DPO 的符号写反：把 `return softplus(-m); // −log σ(m)` 改成 `return softplus(m); // −log σ(m)`。Expected：`Tests  2 failed | 6 passed (8)`（「DPO keeps falling as the margin grows, IPO turn…」、「maps m ∈ [−3, 4] and loss ∈ [0, 4.5] onto the p…」）。
2. IPO 的目标写成 1/τ：把 `return (m - 1 / (2 * DLP_TAU)) ** 2;` 改成 `return (m - 1 / DLP_TAU) ** 2;`。Expected：`Tests  4 failed | 4 passed (8)`（「at m = 0 (policy equals reference): DPO log 2, …」、「DPO keeps falling as the margin grows, IPO turn…」、「maps m ∈ [−3, 4] and loss ∈ [0, 4.5] onto the p…」、「IPO: the DPO baseline, a target line at 2 and a…」）。
3. SimPO 的 γ 加反了：把 `return softplus(-(m - DLP_GAMMA)); // −log σ(m − γ)` 改成 `return softplus(-(m + DLP_GAMMA)); // −log σ(m − γ)`。Expected：`Tests  4 failed | 4 passed (8)`（「at m = 0 (policy equals reference): DPO log 2, …」、「DPO keeps falling as the margin grows, IPO turn…」、「maps m ∈ [−3, 4] and loss ∈ [0, 4.5] onto the p…」、「SimPO: no reference, length-averaged, γ line at…」）。
4. IPO 不截掉超出上界的部分（`dlY` 会抛出异常）：把 `const start = kind === 'ipo' ? Math.max(DL.X_MIN, 1 / (2 * DLP_TAU) - Math.sqrt(DL.Y_MAX)) : DL.X_MIN;` 改成 `const start = DL.X_MIN;`。Expected：`Tests  2 failed | 6 passed (8)`（「maps m ∈ [−3, 4] and loss ∈ [0, 4.5] onto the p…」、「IPO: the DPO baseline, a target line at 2 and a…」）。
5. softplus 直接写成 log1p(exp(x))，margin 很负时溢出：把 `const softplus = (x: number) => (x > 0 ? x + Math.log1p(Math.exp(-x)) : Math.log1p(Math.exp(x)));` 改成 `const softplus = (x: number) => Math.log1p(Math.exp(x));`。Expected：`Tests  1 failed | 7 passed (8)`（「DPO keeps falling as the margin grows, IPO turn…」）。

恢复后再跑一次，`Tests  8 passed (8)`。

- [ ] **Step 8: README**

`README.md`，「各知识点的图」那一组，在 Task 3 加的 `KlEstimatorExplorer` 之后加一条：

原文：

```markdown
数据和几何在 `src/lib/kl-estimators.ts`。读数的三行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `klx__` 一节。
```

改成：

```markdown
数据和几何在 `src/lib/kl-estimators.ts`。读数的三行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `klx__` 一节。
  - `DpoLossPanel`（dpo-variants 的 Compare 面板，静态）：`<DpoLossPanel kind="dpo|ipo|kto|simpo" />`，loss 随 margin 的曲线（DPO 以外的面板用虚线画上 DPO 作对照，KTO 有好、坏两条，IPO 的目标和 SimPO 的 γ 是竖虚线，圆点是 policy 等于 reference 的位置），下面是 m = 0 时的 loss 和两个标签（要不要 π_ref、序列 log-prob 求和还是按长度平均，和 DPO 不同的标签用警示色）。数据和几何在 `src/lib/dpo-loss.ts`；标签是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `dlp__` 一节。
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  382 passed (382)`；pytest `164 passed`；`30 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`367 passed`、`11 skipped`（还没有页面用这张图）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/dpo-loss.ts src/components/viz/DpoLossPanel.tsx tests/unit/dpo-loss.test.tsx src/styles/viz.css README.md
git commit -m "feat: DpoLossPanel for the DPO, IPO, KTO and SimPO losses"
```


---

### Task 6: dpo-variants 知识点（IPO、KTO、SimPO 的 PyTorch 解法 + 页面 + E2E），`align-choose-method` 指向本页

**推荐模型：** standard（内容完整，照抄；有解法、pytest、缩写和两边的 `related`）

**Files:**
- Create: `solutions/alignment-rl/dpo_variants.py`、`solutions/alignment-rl/test_dpo_variants.py`、`tests/e2e/dpo-variants.spec.ts`、`src/content/topics/alignment-rl/dpo-variants.mdx`
- Modify: `src/data/glossary.ts`（`IPO` 的 topic、`KTO`、`ORPO`）、`src/content/topics/alignment-rl/ppo-dpo-grpo.mdx`（`related` 和 `align-choose-method` 的一句）、`src/content/topics/alignment-rl/reward-models.mdx`（`related`）、`README.md`

**Interfaces:**
- Consumes：Task 5 的 `DpoLossPanel`（`@/components/viz/DpoLossPanel`，放在 `ComparePanel` 里，不水合）；`Compare`、`ComparePanel`；`AnnotatedCode`（`src="alignment-rl/dpo_variants.py" region="main"`）；`ppo_dpo_grpo.py` 已有的 `sequence_logprob(logits, labels, mask)`（解法里复用）和 `dpo_loss`（测试里做对照）。
- Produces：
  - `dpo_variants.py`：`ipo_loss(pi_chosen, pi_rejected, ref_chosen, ref_rejected, tau=0.25)`；`kto_reference_point(pi_mismatch, ref_mismatch)`；`kto_loss(pi_logp, ref_logp, desirable, z0, beta=0.1, lam_d=1.0, lam_u=1.0)`；`average_logprob(logits, labels, mask)`；`simpo_loss(avg_chosen, avg_rejected, beta=2.0, gamma=1.0)`。行尾 `@hl:ref` 两行、`@hl:margin` 两行、`@hl:len` 一行。
  - 页面 `/alignment-rl/dpo-variants/`，标题「DPO 变体：IPO / KTO / SimPO」，章节是 直觉 / 图示 / 推导 / 手撕。
  - 6 道题：`dpo-ipo`（概念）、`dpo-kto`（概念）、`dpo-length-calc`（计算）、`dpo-compare`（对比）、`dpo-chosen-down`（开放）、`dpo-variants-impl`（手撕）。
  - 论文 9 篇。`related: [ppo-dpo-grpo, reward-models]`。
  - ppo-dpo-grpo 变成 `[zero-fsdp, rlhf-rlaif, reward-models, rlvr, ppo-clip-gae, kl-estimators, dpo-variants]`，reward-models 变成 `[rlhf-rlaif, ppo-dpo-grpo, prm-orm, rlvr, dpo-variants]`。
  - glossary：`IPO` 的 topic 是 dpo-variants；新的 `KTO`、`ORPO`，topic dpo-variants。

- [ ] **Step 1: 写失败的 pytest**

`solutions/alignment-rl/test_dpo_variants.py`（新建）：

```python
import math

import pytest
import torch

from dpo_variants import average_logprob, ipo_loss, kto_loss, kto_reference_point, simpo_loss
from ppo_dpo_grpo import dpo_loss, sequence_logprob


def rand(*shape, seed=0):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def grad_of(fn, *xs):
    xs = [x.clone().requires_grad_() for x in xs]
    fn(*xs).backward()
    return [x.grad for x in xs]


def test_ipo_starts_at_one_over_two_tau_squared_and_has_its_minimum_at_the_target():
    lp = rand(4)
    assert ipo_loss(lp, lp + 1.0, lp, lp + 1.0, tau=0.25).item() == pytest.approx(4.0)  # (0 − 2)²
    assert ipo_loss(lp, lp + 1.0, lp, lp + 1.0, tau=0.1).item() == pytest.approx(25.0)  # (0 − 5)²
    # h 正好等于 1/(2τ) = 2 时 loss 和梯度都是 0
    zero = torch.zeros(4)
    assert ipo_loss(zero + 2.0, zero, zero, zero).item() == pytest.approx(0.0)
    g = grad_of(lambda c: ipo_loss(c, zero, zero, zero), zero + 2.0)[0]
    torch.testing.assert_close(g, torch.zeros(4))


def test_past_the_target_ipo_pulls_back_while_dpo_keeps_pushing():
    zero = torch.zeros(1)
    # h = 3：IPO 的梯度要把 chosen 的 log-prob 往下拉；DPO（β = 1，margin 3）仍然往上推
    g_ipo = grad_of(lambda c: ipo_loss(c, zero, zero, zero), zero + 3.0)[0]
    g_dpo = grad_of(lambda c: dpo_loss(c, zero, zero, zero, beta=1.0)[0], zero + 3.0)[0]
    assert g_ipo.item() == pytest.approx(2.0)  # d/dh (h − 2)² = 2，loss 下降的方向是减小 h
    assert g_dpo.item() < 0  # loss 下降的方向是继续增大 margin
    # 再大的 margin，DPO 的 loss 也只是趋近 0
    assert dpo_loss(zero + 50.0, zero, zero, zero, beta=1.0)[0].item() < 1e-20


def test_kto_reference_point_is_clamped_and_detached():
    pi = torch.tensor([-3.0, -2.0, -4.0], requires_grad=True)
    ref = torch.tensor([-2.5, -2.5, -3.5])
    z0 = kto_reference_point(pi, ref)
    assert z0.item() == 0.0  # 平均 −0.167，截到 0
    assert not z0.requires_grad
    z1 = kto_reference_point(pi + 1.0, ref)
    assert z1.item() == pytest.approx(2.5 / 3)


def test_kto_is_one_half_when_policy_equals_reference_and_moves_each_answer_its_own_way():
    lp = rand(4, seed=1)
    desirable = torch.tensor([True, False, True, False])
    zero = torch.tensor(0.0)
    assert kto_loss(lp, lp, desirable, zero).item() == pytest.approx(0.5)
    g = grad_of(lambda p: kto_loss(p, lp, desirable, zero), lp)[0]
    assert (g[desirable] < 0).all()  # 好的回答：loss 下降的方向是提高 log-prob
    assert (g[~desirable] > 0).all()  # 坏的回答：降低 log-prob
    # 权重：λ_D 加倍，好的回答的梯度也加倍
    g2 = grad_of(lambda p: kto_loss(p, lp, desirable, zero, lam_d=2.0), lp)[0]
    torch.testing.assert_close(g2[desirable], 2 * g[desirable])
    torch.testing.assert_close(g2[~desirable], g[~desirable])


def test_kto_matches_the_formula():
    pi, ref = rand(6, seed=2), rand(6, seed=3)
    desirable = torch.tensor([True, True, False, True, False, False])
    z0, beta = torch.tensor(0.3), 0.1
    r = pi - ref
    v = torch.where(desirable, torch.sigmoid(beta * (r - z0)), torch.sigmoid(beta * (z0 - r)))
    torch.testing.assert_close(kto_loss(pi, ref, desirable, z0, beta=beta), (1 - v).mean())


def test_average_logprob_is_the_sum_divided_by_the_length():
    B, T, V = 2, 6, 5
    logits = rand(B, T, V, seed=4)
    labels = torch.randint(0, V, (B, T), generator=torch.Generator().manual_seed(5))
    mask = torch.tensor([[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.float32)
    torch.testing.assert_close(average_logprob(logits, labels, mask), sequence_logprob(logits, labels, mask) / torch.tensor([3.0, 6.0]))


def test_repeating_an_answer_doubles_its_sum_but_keeps_its_average():
    logits = rand(1, 3, 5, seed=6)
    labels = torch.tensor([[1, 4, 2]])
    mask = torch.ones(1, 3)
    twice_logits, twice_labels, twice_mask = logits.repeat(1, 2, 1), labels.repeat(1, 2), torch.ones(1, 6)
    s1, s2 = sequence_logprob(logits, labels, mask), sequence_logprob(twice_logits, twice_labels, twice_mask)
    torch.testing.assert_close(s2, 2 * s1)
    torch.testing.assert_close(average_logprob(twice_logits, twice_labels, twice_mask), average_logprob(logits, labels, mask))


def test_simpo_needs_a_margin_of_gamma():
    zero = torch.zeros(3)
    assert simpo_loss(zero, zero, gamma=1.0).item() == pytest.approx(math.log(1 + math.e))  # 1.313
    assert simpo_loss(zero, zero, gamma=0.0).item() == pytest.approx(math.log(2))
    # β(平均 log-prob 之差) 正好等于 γ 时，loss 回到 log 2
    assert simpo_loss(zero + 0.5, zero, beta=2.0, gamma=1.0).item() == pytest.approx(math.log(2))
    g_c, g_r = grad_of(lambda c, r: simpo_loss(c, r), zero - 0.6, zero - 1.0)
    assert (g_c < 0).all() and (g_r > 0).all()


def test_the_page_example():
    # 本页「面试追问」的计算题：chosen 100 个 token、平均 −0.6；rejected 20 个 token、平均 −1.0
    avg_c, avg_r = torch.tensor([-0.6]), torch.tensor([-1.0])
    assert simpo_loss(avg_c, avg_r, beta=2.0, gamma=1.0).item() == pytest.approx(math.log(1 + math.exp(0.2)), abs=1e-6)  # 0.798
    # 不做长度归一化、也没有 reference 时（β = 0.1）：margin = 0.1 × (−60 + 20) = −4
    sum_c, sum_r = avg_c * 100, avg_r * 20
    assert -torch.nn.functional.logsigmoid(0.1 * (sum_c - sum_r)).item() == pytest.approx(math.log(1 + math.exp(4)), abs=1e-6)  # 4.018
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py`
Expected：`test_dpo_variants.py` 收集失败，`ModuleNotFoundError: No module named 'dpo_variants'`。

- [ ] **Step 3: 实现**

`solutions/alignment-rl/dpo_variants.py`（新建）：

```python
"""DPO 的三个变体（PyTorch）：IPO、KTO、SimPO 的 loss。序列 log-prob 复用 ppo_dpo_grpo.py 的 sequence_logprob。"""

import torch
import torch.nn.functional as F

from ppo_dpo_grpo import sequence_logprob


# @region:main
def ipo_loss(pi_chosen, pi_rejected, ref_chosen, ref_rejected, tau=0.25):
    # 四个输入都是 (B,) 的序列 log-prob，和 DPO 一样；ref_* 来自冻结的 reference
    # @step:1 IPO：两个 log-ratio 之差 h 平方回归到 1/(2τ)，不经过 sigmoid
    h = (pi_chosen - ref_chosen) - (pi_rejected - ref_rejected)  # @hl:ref
    # ⚠️ 没有 β，τ 起正则的作用：τ 越小目标越远；偏好总是同一边赢时，DPO 会把 h 推向无穷，IPO 停在 1/(2τ)
    return ((h - 1 / (2 * tau)) ** 2).mean()  # @hl:margin


def kto_reference_point(pi_mismatch, ref_mismatch):
    # @step:2 KTO 的参考点 z0：把 batch 里的 prompt 和别的样本的回答错开配对，估计 KL[π_θ‖π_ref]
    # 💡 论文里第 i 个 prompt 配第 i + 1 个回答；估计值截到不小于 0，并且不反传梯度
    return (pi_mismatch - ref_mismatch).mean().clamp(min=0).detach()


def kto_loss(pi_logp, ref_logp, desirable, z0, beta=0.1, lam_d=1.0, lam_u=1.0):
    # pi_logp / ref_logp: (B,) 单条回答的序列 log-prob；desirable: (B,) 的 bool，这条回答是好是坏
    # @step:3 KTO：好的回答要让隐式 reward 高过 z0，坏的要低于 z0，sigmoid 当价值函数
    r = pi_logp - ref_logp  # @hl:ref
    value = torch.where(desirable, lam_d * torch.sigmoid(beta * (r - z0)), lam_u * torch.sigmoid(beta * (z0 - r)))
    lam = torch.where(desirable, torch.full_like(r, lam_d), torch.full_like(r, lam_u))
    return (lam - value).mean()


def average_logprob(logits, labels, mask):
    # @step:4 SimPO：不要 reference，隐式 reward 用按长度平均的 log-prob
    return sequence_logprob(logits, labels, mask) / mask.sum(-1)  # @hl:len


def simpo_loss(avg_chosen, avg_rejected, beta=2.0, gamma=1.0):
    # ⚠️ 不按长度平均，长回答的 log-prob 之和天然更低，隐式 reward 就和长度绑在一起；γ 要求 chosen 至少高出这么多
    margin = beta * (avg_chosen - avg_rejected)
    return -F.logsigmoid(margin - gamma).mean()  # @hl:margin
# @endregion
```

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm run test:py`
Expected：`173 passed`（新的 9 个）。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处改动（原文在文件里恰好出现一次，都在 `solutions/alignment-rl/dpo_variants.py`），跑 `npm run test:py`，看完改回去（文件还没提交，不能用 `git checkout` 恢复）：

1. IPO 的目标写成 1/τ：把 `return ((h - 1 / (2 * tau)) ** 2).mean()` 改成 `return ((h - 1 / tau) ** 2).mean()`。Expected：`2 failed, 171 passed`（`test_ipo_starts_at_one_over_two_tau_squared_and_has_its_minimum_at_the_target`、`test_past_the_target_ipo_pulls_back_while_dpo_keeps_pushing`）。
2. $z_0$ 没有截到不小于 0：把 `.mean().clamp(min=0).detach()` 改成 `.mean().detach()`。Expected：`1 failed, 172 passed`（`test_kto_reference_point_is_clamped_and_detached`）。
3. $z_0$ 没有 detach：把 `.mean().clamp(min=0).detach()` 改成 `.mean().clamp(min=0)`。Expected：`1 failed, 172 passed`（`test_kto_reference_point_is_clamped_and_detached`）。
4. 坏的回答和好的回答用同一个符号：把 `lam_u * torch.sigmoid(beta * (z0 - r))` 改成 `lam_u * torch.sigmoid(beta * (r - z0))`。Expected：`2 failed, 171 passed`（`test_kto_is_one_half_when_policy_equals_reference_and_moves_each_answer_its_own_way`、`test_kto_matches_the_formula`）。
5. 没有按长度平均：把 `return sequence_logprob(logits, labels, mask) / mask.sum(-1)` 改成 `return sequence_logprob(logits, labels, mask)`。Expected：`2 failed, 171 passed`（`test_average_logprob_is_the_sum_divided_by_the_length`、`test_repeating_an_answer_doubles_its_sum_but_keeps_its_average`）。
6. SimPO 的 γ 加反了：把 `return -F.logsigmoid(margin - gamma).mean()` 改成 `return -F.logsigmoid(margin + gamma).mean()`。Expected：`2 failed, 171 passed`（`test_simpo_needs_a_margin_of_gamma`、`test_the_page_example`）。

恢复后再跑一次，`173 passed`。

- [ ] **Step 6: 写失败的 E2E**

`tests/e2e/dpo-variants.spec.ts`（新建）：

```ts
import { expect, test, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'alignment-rl/dpo-variants/';
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

test('four panels: DPO, IPO, KTO and SimPO with their losses at a margin of 0', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(['DPO', 'IPO', 'KTO', 'SimPO']);
  await expect(page.locator('.cmp__panels [data-v="zero"]')).toHaveText(['0.69', '4.00', '0.50', '1.31']);
  // DPO 以外的面板都画上 DPO 作对照；KTO 有好、坏两条曲线；IPO 和 SimPO 有竖虚线
  await expect(page.locator('.cmp__panels .dlp__base')).toHaveCount(3);
  await expect(panel(page, 'KTO').locator('.dlp__curve')).toHaveCount(2);
  await expect(page.locator('.cmp__panels .dlp__target')).toHaveCount(2);
  await expect(panel(page, 'SimPO').locator('.dlp__tag--diff')).toHaveText(['不要 π_ref', '按长度平均']);
  await expect(page.locator('.cmp__panels .dlp__tag--diff')).toHaveCount(2);
  await expect(panel(page, 'IPO').locator('.cmp__from')).toHaveText('改成平方');
});

test('pointing at a curve links the four panels, the margin column and the two return lines', async ({ page }, info) => {
  await page.goto(URL);
  await point(panel(page, 'IPO').locator('.dlp__loss text'), info.project.name === 'mobile');
  await expect(page.locator('.cmp__panels .dlp__loss[data-hl-on]')).toHaveCount(4);
  await expect(page.locator('figure.cmp th[data-hl-on]')).toHaveText('margin 越大时');
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveText(['越大越好，没有上限', '过了目标反而受罚', '越过参考点后饱和', '至少要拉开 γ']);
  const lines = page.locator('figure.ac .ac__ln[data-hl-on]');
  await expect(lines).toHaveCount(2);
  await expect(lines.nth(0)).toContainText('return ((h - 1 / (2 * tau)) ** 2).mean()');
  await expect(lines.nth(1)).toContainText('return -F.logsigmoid(margin - gamma).mean()');
});

test('the reference and length tags link their table columns and the lines of code', async ({ page }, info) => {
  await page.goto(URL);
  const mobile = info.project.name === 'mobile';
  await point(panel(page, 'SimPO').locator('.dlp__tag[data-hl="ref"]'), mobile);
  await expect(page.locator('.cmp__panels .dlp__tag[data-hl-on]')).toHaveText(['要 π_ref', '要 π_ref', '要 π_ref', '不要 π_ref']);
  await expect(page.locator('figure.cmp th[data-hl-on]')).toHaveText('reference');
  await expect(page.locator('figure.ac .ac__ln[data-hl-on]')).toHaveCount(2);
  await point(panel(page, 'DPO').locator('.dlp__tag[data-hl="len"]'), mobile);
  await expect(page.locator('.cmp__panels .dlp__tag[data-hl-on]')).toHaveText(['序列求和', '序列求和', '序列求和', '按长度平均']);
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveText(['否（求和）', '否', '否', '是']);
  const line = page.locator('figure.ac .ac__ln[data-hl-on]');
  await expect(line).toHaveCount(1);
  await expect(line).toContainText('return sequence_logprob(logits, labels, mask) / mask.sum(-1)');
});

test('the tags that differ from DPO stay readable in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const tag = panel(page, 'SimPO').locator('.dlp__tag--diff').first();
  expect(await tag.evaluate((el) => getComputedStyle(el).color)).toBe(await tokenColor(page, '--warn-text'));
});

test('the code is the hand-written solution of the page and reuses sequence_logprob', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator('figure.ac');
  await expect(code).toHaveCount(1);
  await expect(code.locator('.ac__file')).toHaveText('solutions/alignment-rl/dpo_variants.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def ipo_loss(pi_chosen, pi_rejected, ref_chosen, ref_rejected, tau=0.25):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(5);
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(5);
  await expect(code).toContainText('return sequence_logprob(logits, labels, mask) / mask.sum(-1)');
});

test('the glossary sends IPO, KTO and ORPO here, and the PPO, DPO and GRPO page points to this one', async ({ page }) => {
  await page.goto('alignment-rl/ppo-dpo-grpo/');
  await expect(page.locator('#gl-ipo .gl-pop__link')).toHaveAttribute('href', /\/alignment-rl\/dpo-variants\/$/);
  await expect(page.locator('#interview .qi[data-qid="align-choose-method"]')).toContainText('「DPO 变体：IPO / KTO / SimPO」那一页');
  await page.goto(URL);
  for (const id of ['ipo', 'kto', 'orpo']) await expect(page.locator(`#gl-${id} .gl-pop__link`), id).toHaveCount(0);
});

test('the panels sit in a row on desktop and in a 2 × 2 grid on mobile, and the figures fit', async ({ page }, info) => {
  await page.goto(URL);
  const box = async (name: string) => (await panel(page, name).locator('.cmp__panel').boundingBox())!;
  const [dpo, ipo, kto, simpo] = [await box('DPO'), await box('IPO'), await box('KTO'), await box('SimPO')];
  if (info.project.name === 'mobile') {
    expect(Math.abs(ipo.y - dpo.y)).toBeLessThan(1);
    expect(kto.y).toBeGreaterThan(dpo.y + dpo.height - 1);
    expect(Math.abs(simpo.y - kto.y)).toBeLessThan(1);
  } else {
    for (const b of [ipo, kto, simpo]) expect(Math.abs(b.y - dpo.y)).toBeLessThan(1);
  }
  await expectFiguresFit(page);
});
```

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/dpo-variants.spec.ts`
Expected：`30 page(s) built`；页面还不存在，`14 failed`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 7: 写页面**

`src/content/topics/alignment-rl/dpo-variants.mdx`（新建）：

````mdx
---
title: DPO 变体：IPO / KTO / SimPO
module: alignment-rl
order: 6
summary: DPO 依赖几个前提：偏好服从 Bradley-Terry、数据是成对的、隐式 reward 用 reference 和整条回答的 log-prob 算。IPO 换掉 loss 防止偏好确定时过拟合，KTO 只要单条回答的好坏，SimPO 去掉 reference、按长度平均 log-prob 并要求一个 margin
keyPoints:
  - IPO（2310.12036）指出偏好确定时，DPO 的最优解把 rejected 回答的概率推到 0，KL 正则拦不住；IPO 把 log-ratio 之差平方回归到 $1/(2\tau)$
  - KTO（2402.01306）不要成对数据，只要每条回答是好是坏；参考点 $z_0$ 用 batch 里错开配对的回答估计 KL，截到不小于 0，不反传梯度
  - SimPO（2405.14734）用按长度平均的 log-prob 当隐式 reward，不要 reference，再要求 chosen 至少高出 $\gamma$；摘要报告它在 AlpacaEval 2 上最多比 DPO 高 6.4 分
  - DPO 会利用长度：2403.19159 发现 DPO 明显偏向更长的回答，加上长度正则后，在控制长度的比较里胜率最多提高 20%
  - DPO 训练时 chosen 的概率也常常下降：2607.16240 发现似然的变化很大一部分来自少数离群 token，并用一个保持长度归一化概率的正则来缓解
stats:
  - { value: "0.69 / 4 / 0.5", label: "policy 等于 reference 时 DPO、IPO（τ = 0.25）、KTO 的 loss" }
  - { value: "1.31", label: "margin 为 0 时 SimPO 的 loss（γ = 1），比 DPO 的 log 2 高" }
  - { value: "[1, 3/2]", label: "KTO 建议的 λ_D·n_D / (λ_U·n_U)：好、坏两类的权重乘上各自的样本数之比" }
questions:
  - id: dpo-ipo
    type: 概念
    q: IPO 解决了 DPO 的什么问题？它的 loss 和 DPO 有什么不同？
    a: |
      IPO 的论文（2310.12036）把 RLHF 和 DPO 放进同一个目标：最大化 $\mathbb E[\Psi(p^*(y \succ y'))] - \tau\,\mathbb{D}_\text{KL}[\pi\|\pi_\text{ref}]$。$\Psi$ 取 logit（$\log\frac{p}{1-p}$）、偏好服从 Bradley-Terry 时就是 RLHF 和 DPO 的目标；$\Psi$ 取恒等函数就是 IPO。

      **问题出在偏好确定的时候。** 同一对总是 $y$ 赢（$p^* = 1$）时，logit 是无穷大。论文指出，这时 DPO 的最优解让 $\pi^*(y') = 0$，不管 $\tau$ 取多少；偏好越确定，KL 正则的作用越弱。实际数据里每一对通常只标注一次，经验偏好就是 0 或 1，正好落在这个情形，所以有限数据上 DPO 容易过拟合。

      **IPO 的 loss** 是平方回归：

      $$\mathcal L_\text{IPO} = \mathbb E\Big[\Big(h_\theta - \frac{1}{2\tau}\Big)^2\Big], \qquad h_\theta = \log\frac{\pi_\theta(y_w|x)\,\pi_\text{ref}(y_l|x)}{\pi_\theta(y_l|x)\,\pi_\text{ref}(y_w|x)}$$

      $h_\theta$ 就是 DPO 里两个 log-ratio 之差（不乘 $\beta$）。区别在 margin 变大以后：DPO 的 $-\log\sigma(\beta h)$ 一直下降，梯度一直把 $h$ 往上推；IPO 在 $h = 1/(2\tau)$ 时 loss 和梯度都是 0，超过以后反而往回拉。$\tau$ 越小，目标越远，约束越松。

      追问：IPO 仍然要成对数据和 reference，解决的是过拟合，不是离线数据和当前 policy 的分布差异。
  - id: dpo-kto
    type: 概念
    q: KTO 和 DPO 有什么不同？参考点 $z_0$ 是什么，怎么算？
    a: |
      **数据。** 每条样本是（prompt，回答，好或坏），不需要同一个 prompt 下的一对回答。点赞点踩、只知道哪些回答可用的数据都能直接用。

      **loss。** 隐式 reward 和 DPO 一样是 $r_\theta = \log\frac{\pi_\theta(y|x)}{\pi_\text{ref}(y|x)}$。KTO 借用 Kahneman 和 Tversky 的前景理论，把它和参考点 $z_0$ 比较，过一个 sigmoid 当「价值」：

      $$v = \begin{cases}\lambda_D\,\sigma\big(\beta(r_\theta - z_0)\big) & \text{好的回答}\\ \lambda_U\,\sigma\big(\beta(z_0 - r_\theta)\big) & \text{坏的回答}\end{cases}, \qquad \mathcal L_\text{KTO} = \mathbb E[\lambda_y - v]$$

      好的回答要让 $r_\theta$ 高过 $z_0$，坏的要低于 $z_0$。sigmoid 有上界：已经远远越过参考点的样本，梯度很小。

      **参考点 $z_0$** 是 $\mathbb{D}_\text{KL}[\pi_\theta(y'|x)\,\|\,\pi_\text{ref}(y'|x)]$，可以理解成「policy 在这个 prompt 上的平均水平」。直接算不出来，论文在同一个 microbatch 里把 prompt 和别的样本的回答错开配对（第 $i$ 个 prompt 配第 $i+1$ 个回答），求这些配对的 log-ratio 的平均，截到不小于 0，并且不对它反传梯度。

      **权重。** $\lambda_D$、$\lambda_U$ 平衡两类样本。论文建议让 $\lambda_D n_D / (\lambda_U n_U)$ 落在 1 到 3/2 之间，$n_D$、$n_U$ 是好、坏样本的个数。

      结果：摘要说在 1B 到 30B 的规模上，KTO 只用「好或坏」这样的二值信号，就追平或超过了基于偏好对的方法。论文把 DPO 这类 loss 统称为 human-aware losses，并认为没有哪一种在所有设置下都最好。
  - id: dpo-length-calc
    type: 计算
    q: SimPO 取 $\beta = 2$、$\gamma = 1$。chosen 有 100 个 token、平均 log-prob 是 −0.6，rejected 有 20 个 token、平均 −1.0。算 SimPO 的 margin 和 loss；如果不按长度平均、也不用 reference，直接拿 $\beta = 0.1$ 乘上 log-prob 之和当隐式 reward，结果怎样？再算 IPO（$\tau = 0.25$）在 $h = 3$ 时的 loss 和梯度方向。
    a: |
      **SimPO。** 隐式 reward 是 $\beta$ 乘上平均 log-prob：chosen $2 \times (-0.6) = -1.2$，rejected $2 \times (-1.0) = -2.0$，margin 是 0.8。

      $$\mathcal L = -\log\sigma(0.8 - \gamma) = \log(1 + e^{0.2}) \approx 0.798$$

      margin 还没到 $\gamma = 1$，loss 比 $\log 2 \approx 0.693$ 还高，梯度继续把 chosen 的平均 log-prob 往上推。

      **用 log-prob 之和、没有 reference。** chosen 的和是 $-60$，rejected 是 $-20$，$0.1 \times (-60 + 20) = -4$，loss 是 $\log(1 + e^{4}) \approx 4.018$。chosen 看起来差得多，只是因为它长：每多一个 token，log-prob 之和就少一截。隐式 reward 和长度绑在了一起，梯度会大幅推高这条长回答的总概率。DPO 减去了 reference 在同一批 token 上的 log-prob，抵消了一部分长度的影响，但抵消不干净：2403.19159 发现 DPO 仍然明显偏向更长的回答。

      **IPO，$h = 3$。** 目标是 $1/(2\tau) = 2$，loss $(3 - 2)^2 = 1$，对 $h$ 的导数 $2(h - 2) = 2 > 0$：梯度下降会把 $h$ 往回拉。同样的 $h$ 放进 DPO（$\beta = 0.1$）：$-\log\sigma(0.3) \approx 0.554$，梯度仍然要把 $h$ 往上推。

      本页「手撕」一节的测试锁定了 0.798、4.018 和 IPO 在 $h = 3$ 时的梯度。
  - id: dpo-compare
    type: 对比
    q: 对照本页「图示」一节，DPO、IPO、KTO、SimPO 的 loss 随 margin 怎么变？各要什么数据、要不要 reference？
    a: |
      四个面板的横轴都是「chosen 比 rejected 好多少」，圆点是 policy 等于 reference、margin 为 0 的位置：

      - **DPO**：$-\log\sigma(m)$，起点 $\log 2 \approx 0.69$，margin 越大 loss 越小，一直降到 0 也不停，梯度始终把 margin 往上推。
      - **IPO**：$(h - 2)^2$（$\tau = 0.25$），起点 4，在目标 2 处为 0，过了目标反而变大。
      - **KTO**：横轴是 $\beta(r_\theta - z_0)$。实线是好的回答，越过参考点后饱和；点线是坏的回答，方向相反。两条都从 0.5 出发，loss 不超过 1。
      - **SimPO**：$-\log\sigma(m - \gamma)$，就是 DPO 的曲线往右平移 $\gamma = 1$，起点 1.31：margin 至少要拉开 $\gamma$，loss 才降到 $\log 2$ 以下。

      数据和 reference（表格的前三列）：DPO、IPO、SimPO 用成对偏好，KTO 只要单条回答和好坏标签；只有 SimPO 不要 reference，也只有它按长度平均 log-prob。不要 reference 省掉一次前向和一份显存，代价是没有 KL 那样的项把 policy 拴在初始模型附近。
  - id: dpo-chosen-down
    type: 开放
    q: DPO 训练时 chosen 回答的 log-prob 往往也在下降，这正常吗？离线 DPO 和在线 RL 的差距从哪来，怎么补？
    a: |
      **chosen 的概率为什么会降。** DPO 的 loss 只看两个 log-ratio 之差：rejected 降得比 chosen 快，loss 就在下降，两者一起降也可以。2607.16240 把这类直接对齐方法的问题描述为过度优化隐式 reward、降低 chosen 回答的似然，数据集里回答的总似然随之下降。它发现似然的变化很大一部分来自少数离群 token，这解释了为什么 chosen 的似然下降了，生成质量还能提高。它加一个正则，保持 chosen 和 rejected 回答的长度归一化总概率，DPO 和 SimPO 都能用；在 `Llama-3.1-8B-Instruct` 上，AlpacaEval2 相对提高超过 20%，通用 benchmark 相对提高超过 9%。

      常见的应对：

      - 监控 chosen 和 rejected 的 log-prob、回答长度，不只看 loss 和隐式 reward 的准确率。
      - 在 chosen 上加一项 SFT 的负对数似然。ORPO（2403.07691）把这一步做成主体：在 SFT 的 loss 上加一项 odds ratio 的惩罚，不要 reference，也不需要单独的偏好对齐阶段。
      - 控制长度：2403.19159 发现 DPO 会利用长度，并把它和分布外的自举联系起来；加一个长度正则后，在摘要和对话上、控制长度的胜率最多提高 20%。

      **离线和在线的差距。** DPO 只在固定的数据上训练，数据往往由别的模型生成，和当前 policy 的分布不一致，模型也无法在自己的回答上得到反馈。

      - 2312.11456 把 RLHF 写成带 reverse KL 正则的上下文赌博机，分析离线、在线和混合三种设置，提出在线的迭代 DPO：每一轮用当前 policy 生成回答、重新标注偏好、再训练，实验里超过了 DPO 等强基线。
      - 2505.19770 把 RLHF 和 DPO 的差距拆成两部分：精确优化下的显式表示差距和有限样本下的隐式表示差距。哪种方法更好取决于模型类怎样设定错误；reward 和 policy 的模型类同构、又都设定错误时，在线 DPO 能同时胜过 RLHF 和标准 DPO；在论文构造的一个真实 reward 稀疏的例子里，两阶段的 RLHF 恢复出有效 reward model 所需的样本比 DPO 少得多。

      回答时讲清：chosen 的概率下降本身不一定是坏事，要看下降集中在哪些 token、生成质量和长度怎么变；离线方法的上限受数据分布限制，迭代式、在线的做法能补一部分。
  - id: dpo-variants-impl
    type: 手撕
    q: 实现 IPO、KTO 和 SimPO 的 loss。policy 等于 reference 时各是多少？哪些地方容易写错？
    a: |
      完整代码和测试见本页「手撕」一节。三个 loss 的核心：

      ```python
      h = (pi_chosen - ref_chosen) - (pi_rejected - ref_rejected)
      ipo = ((h - 1 / (2 * tau)) ** 2).mean()

      r = pi_logp - ref_logp
      value = torch.where(desirable, lam_d * torch.sigmoid(beta * (r - z0)), lam_u * torch.sigmoid(beta * (z0 - r)))

      margin = beta * (avg_chosen - avg_rejected)
      simpo = -F.logsigmoid(margin - gamma).mean()
      ```

      policy 等于 reference 时：IPO 是 $(1/(2\tau))^2$，$\tau = 0.25$ 时是 4；KTO（$z_0 = 0$、$\lambda = 1$）是 0.5；SimPO 不看 reference，两个平均 log-prob 相等时是 $\log(1 + e^{\gamma})$，$\gamma = 1$ 时是 1.313。

      容易写错的地方：

      1. **IPO 的目标是 $1/(2\tau)$**，不是 $1/\tau$；$h$ 不乘 $\beta$，也不过 sigmoid。
      2. **KTO 的 $z_0$**：用错开配对的回答估计，截到不小于 0，detach；坏的回答是 $\sigma(\beta(z_0 - r))$，符号和好的相反。
      3. **SimPO 的平均只算回答部分**：用回答的 mask 求和再除以回答长度，prompt 和 padding 不能算进去；序列 log-prob 复用「PPO、DPO 与 GRPO」那一页的 `sequence_logprob`。
      4. **$\gamma$ 减在 sigmoid 里面**；SimPO 的 $\beta$ 比 DPO 大得多（论文建议 $\beta$ 取 2.0 到 2.5、$\gamma$ 取 0.5 到 1.5），因为平均 log-prob 之差本身很小。
      5. 和 DPO 一样用 `logsigmoid`，不要写 `log(sigmoid(·))`。
related: [ppo-dpo-grpo, reward-models]
papers:
  - { title: "Direct Preference Optimization: Your Language Model is Secretly a Reward Model", arxiv: "2305.18290", year: 2023 }
  - { title: "A General Theoretical Paradigm to Understand Learning from Human Preferences", arxiv: "2310.12036", year: 2023 }
  - { title: "Iterative Preference Learning from Human Feedback: Bridging Theory and Practice for RLHF under KL-Constraint", arxiv: "2312.11456", year: 2023 }
  - { title: "KTO: Model Alignment as Prospect Theoretic Optimization", arxiv: "2402.01306", year: 2024 }
  - { title: "ORPO: Monolithic Preference Optimization without Reference Model", arxiv: "2403.07691", year: 2024 }
  - { title: "Disentangling Length from Quality in Direct Preference Optimization", arxiv: "2403.19159", year: 2024 }
  - { title: "SimPO: Simple Preference Optimization with a Reference-Free Reward", arxiv: "2405.14734", year: 2024 }
  - { title: "Understanding the Performance Gap in Preference Learning: A Dichotomy of RLHF and DPO", arxiv: "2505.19770", year: 2025 }
  - { title: "Normalized Rewards for Preference Optimization", arxiv: "2607.16240", year: 2026 }
reviewed: false
updated: 2026-12-15
---
import Callout from '@/components/content/Callout.astro';
import Compare from '@/components/compare/Compare.astro';
import ComparePanel from '@/components/compare/ComparePanel.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import DpoLossPanel from '@/components/viz/DpoLossPanel';

## 直觉

DPO 把 RLHF 的目标改写成偏好对上的分类 loss（推导见「PPO、DPO 与 GRPO」那一页）。这一步依赖几个前提，每个变体换掉其中一个：

- **偏好服从 Bradley-Terry，而且不是绝对的**：每一对只标注一次时，经验偏好就是 0 或 1，DPO 会把 margin 一直往上推。IPO 把 loss 换成平方回归，margin 到了目标就停。
- **数据是成对的**：KTO 只要单条回答和「好或坏」的标签，参考点用 KL 的估计。
- **隐式 reward 用 reference 和整条回答的 log-prob 算**：SimPO 去掉 reference，改用按长度平均的 log-prob，和生成时的打分方式一致，再要求 chosen 至少高出一个 margin $\gamma$。

ORPO 走得更远：不要 reference，也不要单独的偏好对齐阶段，在 SFT 的 loss 上加一项 odds ratio 的惩罚。

<mark>这些变体都还是离线的：它们改的是 loss 的形状和隐式 reward 的写法，不改「在固定数据上训练」这件事。</mark>

## 图示

<Compare
  label="DPO、IPO、KTO、SimPO：loss 随 margin 的变化"
  legend={[
    { tone: 'accent', label: '这种方法的 loss' },
    { tone: 'muted', label: 'DPO 作对照（虚线）' },
  ]}
  legendNote="横轴是 chosen 比 rejected 好多少（margin），纵轴是 loss；圆点是 policy 等于 reference 的位置"
  corner="方法"
  mobile="grid"
  columns={[
    { label: 'reference', hl: 'ref' },
    { label: '数据' },
    { label: '长度归一化', hl: 'len' },
    { label: 'margin 越大时', key: true, hl: 'margin' },
  ]}
  rows={[
    { name: 'DPO', cells: ['要', '成对偏好', '否（求和）', '越大越好，没有上限'] },
    { name: 'IPO', cells: ['要', '成对偏好', '否', '过了目标反而受罚'] },
    { name: 'KTO', cells: ['要', '单条 + 好坏标签', '否', '越过参考点后饱和'] },
    { name: 'SimPO', cells: ['不要', '成对偏好', '是', '至少要拉开 γ'] },
  ]}
>
  <ComparePanel name="DPO" note="−log σ(m)">
    <DpoLossPanel kind="dpo" />
  </ComparePanel>
  <ComparePanel name="IPO" note="(h − 1/(2τ))²，τ = 0.25" from="改成平方">
    <DpoLossPanel kind="ipo" />
  </ComparePanel>
  <ComparePanel name="KTO" note="实线好的，点线坏的" from="不要成对">
    <DpoLossPanel kind="kto" />
  </ComparePanel>
  <ComparePanel name="SimPO" note="−log σ(m − γ)，γ = 1" from="去掉 π_ref">
    <DpoLossPanel kind="simpo" />
  </ComparePanel>
  <Fragment slot="caption">

电脑上把鼠标移到某条曲线上（手机上点一下），四个面板的曲线、表格的「margin 越大时」一列和下面代码里两个 loss 的 return 一行会一起高亮；面板下面的两个标签对应表格的「reference」和「长度归一化」两列，以及代码里用到 reference、按长度平均的那几行。

四个面板的横轴含义略有不同：DPO 是 $\beta$ 乘上两个 log-ratio 之差，IPO 是不乘 $\beta$ 的 log-ratio 之差 $h$，KTO 是单条回答的 $\beta(r_\theta - z_0)$，SimPO 是 $\beta$ 乘上两个平均 log-prob 之差。margin 为 0 时的 loss：DPO 0.69，IPO 4.00，KTO 0.50，SimPO 1.31。

  </Fragment>
</Compare>

## 推导

**IPO。** 把 DPO 目标里的 logit 换成恒等函数，loss 变成 $\big(h_\theta - \frac{1}{2\tau}\big)^2$：把 $h$ 回归到一个有限的目标，而偏好确定（$p^* = 1$）时 DPO 的最优解要求 $h \to \infty$。对 $h$ 的梯度 $2\big(h_\theta - \frac{1}{2\tau}\big)$ 在目标两侧符号相反。

**KTO。** 好、坏两类样本分别优化：

$$
\mathcal L_\text{KTO} = \mathbb E_{(x, y)}\big[\lambda_y - v(x, y)\big], \qquad v = \lambda_D\,\sigma\big(\beta(r_\theta - z_0)\big)\ \text{或}\ \lambda_U\,\sigma\big(\beta(z_0 - r_\theta)\big)
$$

$z_0$ 不反传梯度，只当一个随训练移动的基线：policy 整体离 reference 越远，$z_0$ 越大，好的回答要求的 $r_\theta$ 也越高。

**SimPO。**

$$
\mathcal L_\text{SimPO} = -\log\sigma\Big(\frac{\beta}{|y_w|}\log\pi_\theta(y_w|x) - \frac{\beta}{|y_l|}\log\pi_\theta(y_l|x) - \gamma\Big)
$$

没有 $\pi_\text{ref}$：隐式 reward 就是按长度平均的 log-prob，和生成、打分时看的似然是同一个量。论文的消融里，去掉长度归一化的影响最大，模型会生成更长、质量更差的回答。

<Callout type="warn">
这几个 loss 的超参数不能互相照搬：DPO 的 $\beta$ 常取 0.1 左右，SimPO 的 $\beta$ 在 2 左右（平均 log-prob 之差小得多），IPO 用 $\tau$、没有 $\beta$。KTO 的 $\beta$ 默认 0.1，另外还有 $\lambda_D$、$\lambda_U$ 两个权重。
</Callout>

## 手撕

下面实现 IPO、KTO（含参考点 $z_0$）和 SimPO 的 loss，序列 log-prob 复用「PPO、DPO 与 GRPO」那一页的 `sequence_logprob`。测试检查：policy 等于 reference 时 IPO 是 $1/(2\tau)^2$、KTO 是 0.5；IPO 过了目标往回拉，DPO 继续往上推；$z_0$ 截到不小于 0 且不带梯度；KTO 的好、坏回答朝相反方向走，$\lambda_D$ 加倍时好的回答的梯度也加倍；一条回答重复两遍，log-prob 之和翻倍、平均不变；SimPO 要拉开 $\gamma$ 才回到 $\log 2$；另外锁定本页「面试追问」里那道计算题的数字。带琥珀色竖线的行和上面的图联动。

<AnnotatedCode src="alignment-rl/dpo_variants.py" region="main" />
````

- [ ] **Step 8: 登记缩写**

`src/data/glossary.ts`，`IPO` 那一条改 topic，后面加 `KTO`、`ORPO`：

原文：

```ts
      desc: '把 DPO 的 logistic loss 换成平方 loss，让隐式 reward 的差值回归到一个固定目标，偏好确定时也不会过拟合。',
      topic: 'ppo-dpo-grpo',
    },
```

改成：

```ts
      desc: '把 DPO 的 logistic loss 换成平方 loss，让隐式 reward 的差值回归到一个固定目标，偏好确定时也不会过拟合。',
      topic: 'dpo-variants',
    },
    {
      term: 'KTO',
      full: 'Kahneman-Tversky Optimization',
      zh: 'KTO 偏好优化',
      desc: '不要成对数据，只要每条回答是好是坏：借用前景理论，让好的回答的隐式 reward 高过参考点、坏的低于参考点，参考点用 KL 的估计。',
      topic: 'dpo-variants',
    },
    {
      term: 'ORPO',
      full: 'Odds Ratio Preference Optimization',
      zh: 'ORPO 偏好优化',
      desc: '在 SFT 的 loss 上加一项 odds ratio 的惩罚，把 SFT 和偏好对齐合成一步，不要 reference model。',
      topic: 'dpo-variants',
    },
```

- [ ] **Step 9: 两条反向链接和 `align-choose-method` 的一句（A5.3 的后半）**

`src/content/topics/alignment-rl/ppo-dpo-grpo.mdx`：

原文：

```mdx
related: [zero-fsdp, rlhf-rlaif, reward-models, rlvr, ppo-clip-gae, kl-estimators]
```

改成：

```mdx
related: [zero-fsdp, rlhf-rlaif, reward-models, rlvr, ppo-clip-gae, kl-estimators, dpo-variants]
```

同一个文件，`align-choose-method` 里「只有一批人工标注的偏好对」那一条的最后一句：

原文：

```mdx
二是偏好几乎确定时会过拟合，可以换 IPO 这类加了正则的 loss，或者早停。
```

改成：

```mdx
二是偏好几乎确定时会过拟合，可以换 IPO 这类加了正则的 loss，或者早停。只有单条回答的好坏标注时用 KTO，想省掉 reference 时用 SimPO，见「DPO 变体：IPO / KTO / SimPO」那一页。
```

`src/content/topics/alignment-rl/reward-models.mdx`：

原文：

```mdx
related: [rlhf-rlaif, ppo-dpo-grpo, prm-orm, rlvr]
```

改成：

```mdx
related: [rlhf-rlaif, ppo-dpo-grpo, prm-orm, rlvr, dpo-variants]
```

- [ ] **Step 10: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/dpo-variants.spec.ts tests/e2e/ppo-dpo-grpo.spec.ts tests/e2e/reward-models.spec.ts`
Expected：`31 page(s) built`；`33 passed`、`1 skipped`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 11: README**

`README.md`，联动 key 清单（Task 4 加的 kl-estimators 那一段的最后）：

原文：

```markdown
kl-estimators 的 `k1`、`k2`、`k3`（可调图里的一条曲线和它上面的 4 个点、读数的一行，以及 `kl_estimators` 里对应的一行）；
```

改成：

```markdown
kl-estimators 的 `k1`、`k2`、`k3`（可调图里的一条曲线和它上面的 4 个点、读数的一行，以及 `kl_estimators` 里对应的一行）；dpo-variants 的 `margin`（四个面板的 loss 曲线、表格的「margin 越大时」一列和 `ipo_loss`、`simpo_loss` 的 return 一行）、`ref`（面板下的「要 π_ref」标签、表格的「reference」一列和 `ipo_loss`、`kto_loss` 里用到 reference 的一行）、`len`（「序列求和 / 按长度平均」标签、表格的「长度归一化」一列和 `average_logprob` 的一行）；
```

同一个文件，「手撕代码」一节现有解法的清单（Task 4 加的 `kl_estimators.py` 那一条的最后）：

原文：

```markdown
测试在 5 个 token 的词表上精确求期望梯度，和两个方向的 KL 的梯度比较）、
```

改成：

```markdown
测试在 5 个 token 的词表上精确求期望梯度，和两个方向的 KL 的梯度比较）、`alignment-rl/dpo_variants.py`（IPO、KTO 和它的参考点、SimPO 的 loss，PyTorch；从 `ppo_dpo_grpo` 导入 `sequence_logprob`）、
```

- [ ] **Step 12: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  382 passed (382)`（本任务不加单元测试）；pytest `173 passed`；`31 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`383 passed`、`11 skipped`（本页的 spec 14 个，samples 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 43、对比 21、计算 22、开放 17、手撕 16，共 119 题。

- [ ] **Step 13: 人工看一遍**

`npm run preview`，打开 `http://localhost:4399/alignment-rl/dpo-variants/`：
- 1280 宽：四个面板一行。每个面板的说明一行写得下（KTO 是「实线好的，点线坏的」）；IPO、KTO、SimPO 有灰色虚线的 DPO 对照；IPO 的曲线从图的上沿开始，在「目标 2」的竖虚线处碰到 0；KTO 的实线往下、点线往上，两条在 $m = 0$ 交于 0.5；SimPO 有「γ = 1」的竖虚线。下面的读数是 0.69、4.00、0.50、1.31；SimPO 的「不要 π_ref」「按长度平均」两个标签是警示色。箭头文字「改成平方」「不要成对」「去掉 π_ref」不压住箭头。
- 鼠标移到 IPO 的「目标 2」或任何一条曲线：四个面板的曲线一起高亮，表格「margin 越大时」一列高亮，代码里 `ipo_loss`、`simpo_loss` 的 return 两行高亮。移到任何一个「要 π_ref」标签：四个面板的 reference 标签、表格「reference」一列和代码里的两行高亮；移到「序列求和」：长度标签、「长度归一化」一列和 `average_logprob` 那一行高亮。
- 维度表没有横向滚动条；图注两段，公式正常渲染。
- 390 宽：面板排成 2 × 2；维度表在自己的框里横向滚动；「手撕」的代码块在自己的框里横向滚动。
- 暗色主题：警示色的标签、灰色的对照虚线、高亮的标签底色都看得清。
- `IPO`、`KTO`、`ORPO` 第一次出现时有虚下划线，弹框里没有「详解」链接（就是本页）；在 ppo-dpo-grpo 页上点 `IPO` 能跳到本页。ppo-dpo-grpo 的「怎么选方法」那道题里有指向本页的一句。页面底部「相关知识点」有 ppo-dpo-grpo 和 reward-models，两页底部都链回本页；coding 模块页（`/coding/`）里列出了本页。
- 首页：对齐与 RL 的卡片是「8 个知识点 · 44 题」，手撕代码是「18 个知识点 · 21 题」，Transformer 不变（「11 个知识点 · 56 题」）。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 14: 提交**

```bash
git add solutions/alignment-rl/dpo_variants.py solutions/alignment-rl/test_dpo_variants.py tests/e2e/dpo-variants.spec.ts src/content/topics/alignment-rl/dpo-variants.mdx src/data/glossary.ts src/content/topics/alignment-rl/ppo-dpo-grpo.mdx src/content/topics/alignment-rl/reward-models.mdx README.md
git commit -m "feat: dpo-variants topic with an IPO, KTO and SimPO solution, tests and E2E; point align-choose-method to it"
```


---

## Self-review

**需求覆盖：**

| 需求 | 在哪里 |
|---|---|
| D21：13 个新知识点分 4 份，5b 写 ppo-clip-gae、kl-estimators、dpo-variants | Task 2、4、6；order 见 Design decision 1 |
| A6：clip 分情况、dual-clip、GAE 递推、value loss 和 value clip、critic 初始化、长思维链上 PPO 为什么崩、实现细节、DPPO 和 categorical critic | `ppo-clip-cases`、`ppo-gae-calc`、`ppo-value-side`、`ppo-long-cot`、`ppo-impl`；图示一节；手撕的四个函数 |
| A7：三个估计量的偏差和方差、值无偏不等于梯度对、放 reward 还是 loss、reverse 和 forward、RLVR 去掉 KL、off-policy 的锚点 | `kl-unbiased`、`kl-compare`、`kl-gradient`、`kl-placement`、`kl-impl`；手撕的期望梯度测试 |
| A8：IPO、KTO、SimPO，加上 ORPO 一句、长度问题、chosen 概率下降、离线和在线的差距 | `dpo-ipo`、`dpo-kto`、`dpo-length-calc`、`dpo-chosen-down`；直觉一节的 ORPO；手撕的三个 loss |
| E3：k3 的完整证明移到 kl-estimators，`align-k3-kl`（id 不变）留短版和指向 | Task 4 Step 9；kl-estimators 的 E2E 检查短版里有新页的标题、没有旧的那一句 |
| A5.2、A5.4：`align-k3-kl` 改短，`align-ppo-gae` 指向 ppo-clip-gae | Task 4 Step 9；Task 2 Step 9 |
| A5.3 的后半：`align-choose-method` 指向 dpo-variants | Task 6 Step 9；dpo-variants 的 E2E 检查这一句 |
| A5.6：ppo-clip-gae、kl-estimators、dpo-variants 三条反向链接 | Task 2、4、6 的 `related` 两边一起改；ppo-dpo-grpo 最后 7 个 |
| 每页至少一张图，对比题只比图里的东西，题干以「对照本页「图示」一节，…」开头 | Design decision 2–5；`ppo-gae-compare`、`kl-compare`、`dpo-compare` |
| 维度表在 1280 宽下有余量 | 只有 dpo-variants 有维度表，余量 274px；smoke 测试兜底 |
| 390 宽不横向溢出 | 三个 spec 的最后一个测试都调用 `expectFiguresFit`；smoke 测试逐页检查 |
| 缩写全部登记 | Design decision 9；构建检查兜底 |
| `related` 双向，只指向已经存在的页面 | Design decision 10；每个任务两边一起改，构建和 `samples.spec.ts` 都查 |
| 措辞规则（乘上、「〈页面标题〉那一页」、本页「…」一节、不写「下一题」、公式放进 `$…$`） | Global Constraints；页面内容按这些规则写好 |
| 文字颜色只用五个变量 | 三节 CSS 里的文字只用 `--text`、`--text-2`、`--accent`、`--warn-text` |
| 论文年份用 arXiv 年份；2026 年 6 月以后的只用摘要；限定词照搬；keyPoint 带 arXiv 号 | Design decision 12；「核对过的数字」 |
| 每页的 `data-hl` key 不重复，代码标注规则（`@step`、`@hl`、⚠️ / 💡 单独一行） | Design decision 6、8；三个 spec 的结构测试数段、数 ⚠️ / 💡、数 `@hl` 行 |
| 计算出来的数字有测试 | 「核对过的数字」逐条列出由哪个测试锁定 |
| E2E 端口 4399，不碰 4321 | Global Constraints；每个 E2E 步骤后都有 `lsof` 检查 |
| 不新增依赖 | Global Constraints |

**占位符扫描：** 计划里没有留给执行者补的空（没有「类似 Task N」「自行补充」「之后再定」这类写法）；每个新文件给出完整内容，每处修改给出原文和改成。生成计划时用到的内部标记已经全部展开。

**名字和类型一致性：**
- 组件和属性：`PpoClipExplorer` / `PpoClipPlots({ sign, eps, rho, lam })`、`KlEstimatorExplorer` / `KlCurves({ s })`、`DpoLossPanel kind="dpo|ipo|kto|simpo"`，在组件、单元测试、MDX、E2E 和 README 里写法一致。
- 滑块的名字（「优势的符号」「clip 范围 ε」「概率比 ρ」「GAE 的 λ」「π_ref 偏离的程度 s」）在组件和 E2E 的 `getByRole('slider', { name })` 里一致。
- 联动 key 见「联动 key」表；每个 `@hl` 行在 E2E 里都有对应的 `toContainText`，代码行的原文和解法文件逐字一致（演练时 E2E 通过）。
- 「确认测试抓得住典型的错误」里的失败个数和测试名是在演练副本上逐条改、逐条跑得到的；pytest 的个数按当时的总数写（Task 2：152，Task 4：164，Task 6：173）。
- 页面标题在别的页面里引用时和头部的 `title` 逐字一致（Global Constraints 列出了五个）。
- 演练方式：在 a1e5bdf 的副本上按本计划的「原文 / 改成」逐条替换、按给出的内容新建文件，逐个任务跑完整检查；最后的目录和逐任务实现的副本逐字相同（每处原文都恰好出现一次）。Task 2、4、6 的「写失败的 E2E」和「跑 E2E」两步的个数也是在对应的中间状态上跑出来的。

**已知的取舍：**
1. 几处数字是记忆，没有在演练时读原文核对，事实核对时要对一下：PPO（1707.06347）的 $\varepsilon$ 比较里 0.2 最好（§6.1 的表）；2403.17031 的细节（RM 分数取在结束符上、没有结束符给 −1、KL 系数 0.05、参考摘要平均分为 0）；KTO（2402.01306）的 $\beta$ 默认 0.1、$z_0$ 的错开配对和 $[1, 3/2]$ 的建议；SimPO（2405.14734）建议的 $\beta$、$\gamma$ 范围和消融结论；IPO（2310.12036）「偏好确定时 $\pi^*(y') = 0$、与 $\tau$ 无关」；DeepSeekMath（2402.03300）的 $\beta = 0.04$ 和「每轮采样后只更新一次」；DAPO 去掉 KL 的理由。
2. 「LLM 的 RLHF 里常取 $\gamma = 1$」是通行做法，没有单独的出处；页面上只作为图的设定和推导里的一句，不当作某篇论文的结论。
3. `test_ppo_clip_gae.py` 从 `ppo_dpo_grpo` 导入 `grpo_loss`，`dpo_variants.py` 从 `ppo_dpo_grpo` 导入 `sequence_logprob`。改 `ppo_dpo_grpo.py` 的这两个函数时，要一起跑这两个文件的测试。
4. `kl_estimators.py` 的梯度测试用「对每个 token 求梯度、按概率加权」得到精确的期望梯度，不抽样，所以测试是确定的。k3 漏了 −1（常数项）时梯度测试照样通过，是靠值的测试抓住的（Task 4 Step 5 的第 3 条）。
5. dpo-variants 的四个面板在 1280 宽下每个只有 140 单位宽，数字放在面板下的 HTML 读数里；手机上是 2 × 2。演练时看过截图，曲线、竖虚线、标签都不重叠。
6. 已有的 glu-ffn 和 hyper-connections-attnres 两页的维度表在 1280 宽下只有 29px 余量（本机 Chromium 量的；CI 的 Linux 字体更宽，hyper-connections-attnres 在 CI 上量出过 9px 溢出，a1e5bdf 刚把它改短），本计划不碰它们；以后改这两页的表格要先量一次。dpo-variants 的 274px 余量足够吸收字体差异。
7. 5c、5d 的 `related`（entropy-collapse、train-inference-mismatch、reward-hacking、grpo-variants）只是建议（见 `.superpowers/sdd/batch1-conventions.md` 的「5b 决定」），以那几份计划为准。
