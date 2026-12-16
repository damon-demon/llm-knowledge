# Plan 5d：对齐与 RL 模块的最后三个知识点（train-inference-mismatch、rl-scaling、reward-hacking）Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 第二阶段第 2 批的第四份，也是最后一份计划（D21：对齐与 RL 共 13 个新知识点，分 5a–5d 四份）。5d 写「稳定性、规模与风险」三个知识点，共 14 题，并补上「5a / 5b / 5c 决定」里留给 5d 的反向链接和指向。

缩写新登记的只有 `TIS`、`MIS`。做完以后对齐与 RL 模块有 14 个知识点、73 道题。约定见 `.superpowers/sdd/batch1-conventions.md`；本计划的决定追加在那里的「5d 决定」一节（计划作者已经先写好了一版，执行时按实际情况更新）。

| 知识点 | order | 图 | 手撕 | 题数 |
|---|---|---|---|---|
| `train-inference-mismatch`（训推不一致与修正） | 12 | Stepper（`MismatchStepper`，5 步）：一条 6 个 token 的回答，sampler 用 $w_k$ 采样（μ）→ trainer 用同一个 $w_k$ 重算（π，比值 ρ）→ trainer 已更新到 $w_{k+2}$（π′，比值 r）→ TIS 和 mask 修正 ρ → 刷新 sampler；最右一列是整条回答的比值和权重 | PyTorch：训推比值（带 mask、detach）、token 级 TIS 和 mask、序列级 TIS 和 MIS、乘上权重的 PPO 式 loss | 5 |
| `rl-scaling`（RL scaling：ProRL 与 ScaleRL） | 13 | 可调图（`ScalingCurveExplorer`）：ScaleRL 式 1 的 sigmoid 算力曲线，滑块控制 recipe 甲的 $A$、$B$、$C_\text{mid}$，和固定的 recipe 乙（上限低、效率高）比较；交点和谁领先 | NumPy：sigmoid 曲线、固定 $A$ 时线性化拟合、在 $A$ 的网格上选最好的一组并外推、作对照的幂律拟合 | 4 |
| `reward-hacking`（Reward hacking 与 RM 过优化） | 14 | 可调图（`RewardHackingExplorer`，示意）：横轴 $\sqrt{\mathrm{KL}}$，proxy 分数一直涨，金标准分数按 Gao 等的形式先升后降；切换 BoN / RL，滑块控制 proxy RM 的大小（5 档，对应 $\beta$） | NumPy：best-of-n 的 KL 闭式解 $\log n - (n-1)/n$、蒙特卡洛核对、离散分布上的精确值（闭式解只是上界），两种金标准形式和峰值 | 5 |

**Architecture:**
- **Task 1、3、5 是三张图，各排在用它的知识点之前。**
  - 数据和几何放在 `src/lib/`，是纯函数，用 Vitest 测；组件用 `renderToStaticMarkup` 测。
  - `MismatchStepper` 是 Stepper（`client:visible`），画图的是命名导出的纯组件 `MismatchFigure({ step })`；`ScalingCurveExplorer`、`RewardHackingExplorer` 是 Explorable，画图的是 `ScalingCurves({ a, b, cMid })`、`HackingCurves({ method, size })`。单元测试直接渲染这些纯组件，不经过按钮和滑块。
- **Task 2、4、6 各写一个知识点：** 解法和 pytest（`solutions/alignment-rl/`）、内容（MDX）、E2E。代码里带 `@hl` 的行和图联动。
- **已有页面只加一句指向和 `related`。** Task 2 改 kl-estimators、grpo-variants；Task 4 改 loss-aggregation、rlvr；Task 6 改 rlhf-rlaif、reward-models、rlvr、dpo-variants。ppo-dpo-grpo 已经有 8 个 `related`（上限），不动。
- **缩写和 `related` 在用到的那个任务里登记、补齐。** 构建检查 `related` 必须双向，所以每个任务把两边一起改。

**Tech Stack:**
- Astro 7.5（static）+ MDX、React 19（`@astrojs/react`）
- Vitest 4（`react-dom/server` 的 `renderToStaticMarkup`）、Playwright
- Python 3.12+ / pytest 9。`train_inference_mismatch.py` 用 PyTorch CPU（要测 detach 和梯度）；`rl_scaling.py`、`reward_hacking.py` 只用 NumPy（没有 SciPy）。`test_train_inference_mismatch.py` 从 `grpo_variants` 导入 `dapo_loss` 做对照（5c 的函数，见「依赖 5c 的原文」）；另外两个测试不导入别的解法。本地用 NumPy 2.5 和 torch 2.12 验证过；CI 是 Python 3.13 + torch 2.15.0。
- 不新增依赖

**相关文档：**
- Spec：`docs/superpowers/specs/2026-12-14-llm-interview-review-site-design.md`。主要看 §5.2 头部字段、§5.3 手撕代码、§7.2 交互组件（Stepper、Explorable）、§7.3 对比规则、§7.4 联动、§9 准确性、§10 质量检查。
- 前沿检索：`.superpowers/sdd/phase2-batch2-frontier.md`。相关的条目：
  - A 节：A12 train-inference-mismatch、A13 rl-scaling、A14 reward-hacking。
  - B 节：B1（2610.40945 `DLC`）、B2（2612.02058 `GRACE`）、B6（2609.32444 `CIS`）、B10（2610.21682 `RDC`）、B20（2610.19832 Rent-Seeking）、B22（2606.19818 `UARM`）、B24（超参迁移，只有 Semantic Scholar 的记录，没有 arXiv 号）；C 节的 HiFloat4（2607.26515）。
  - D 节：题数、图、手撕的分配和 order；E 节第 6、7、9 条（rlvr / reward-hacking、train-inference-mismatch / rl-gym 的分工，rl-scaling 单列）。
- 第 1 批约定和 5a–5c 的决定：`.superpowers/sdd/batch1-conventions.md`（4a 终审、4b、4c、5a、5b、5c 决定，尤其是「5c 决定」里给 5d 的 `related` 和指向）。
- 上一份计划：`docs/superpowers/plans/2026-12-15-plan-5c-grpo-family.md`，格式和检查顺序与本计划一样。
- 内容范例：`src/content/topics/alignment-rl/entropy-collapse.mdx`（Explorable、Callout、AnnotatedCode）、`src/components/viz/Stepper.tsx`（`steps`、render 函数）、`src/components/viz/Explorable.tsx`（`params` 和 render 函数）、`src/components/viz/PpoClipExplorer.tsx`（两档的滑块当开关用）。

**前置条件和分支：** 5c（`plan-5c-grpo-family` 分支上的 6 个任务和事实核对修正，计划写成时到 `10ed7b5`）已经合进 `main`；本计划提交在 `plan-5d-mismatch-scaling-hacking` 分支上，执行也在这个分支上。开始前确认：

```bash
git switch plan-5d-mismatch-scaling-hacking
test -f docs/superpowers/plans/2026-12-16-plan-5d-mismatch-scaling-hacking.md && test -f src/content/topics/alignment-rl/entropy-collapse.mdx && grep -q "related: \[ppo-dpo-grpo, rlvr, loss-aggregation, entropy-collapse\]" src/content/topics/alignment-rl/grpo-variants.mdx && grep -q "related: \[grpo-variants\]" src/content/topics/alignment-rl/loss-aggregation.mdx && grep -q "def dapo_loss(logp, old_logp, adv, mask, eps_low=0.2, eps_high=0.28):" solutions/alignment-rl/grpo_variants.py && ! test -e src/content/topics/alignment-rl/train-inference-mismatch.mdx && echo "ready for plan 5d"
```

Expected：打印 `ready for plan 5d`。没有打印就停下，找控制方确认分支。然后按下面「依赖 5c 的原文」一节逐条确认那 8 处原文在文件里恰好出现一次；有对不上的，按那一节的说明处理。

## Design decisions

1. **任务顺序和 order。** `MismatchStepper`（Task 1）→ train-inference-mismatch（2）→ `ScalingCurveExplorer`（3）→ rl-scaling（4）→ `RewardHackingExplorer`（5）→ reward-hacking（6）。order 按前沿文件 D 节：12、13、14，排在 entropy-collapse（11）后面。rl-scaling 的推导一节指向 train-inference-mismatch（FP32 输出层的原因），所以 train-inference-mismatch 先做。
2. **每个知识点一张图，对比题只比图里画的东西。** 三页各一道对比题：`mismatch-compare`（数值差和 lag、token 级和序列级）、`scaling-compare`（高上限和高效率的两条 recipe）、`hacking-compare`（BoN 和 RL、RM 的大小），题干都以「对照本页「图示」一节，…」开头。三页都没有维度表。
3. **train-inference-mismatch 的图（Task 1，`MismatchStepper`）。**
   - 一条 6 个 token 的回答，7 行：`μ 采样`、`π 重算`、`ρ = π/μ`、`π′ 当前`、`r = π′/π`、`TIS`、`mask`；最右一列 ∏ 是整条回答的比值和权重（只有 ρ、TIS、mask 三行有）。还没讲到的行画成虚线空格，这一步新出现的行加 `fresh`。
   - 示意的概率：$\mu = (0.62, 0.15, 0.88, 0.01, 0.47, 0.71)$，$\pi = (0.63, 0.15, 0.88, 0.06, 0.46, 0.72)$，$\pi' = (0.66, 0.13, 0.90, 0.07, 0.40, 0.75)$；刷新以后 sampler 给 $(0.65, 0.13, 0.90, 0.01, 0.41, 0.74)$、trainer 给 $\pi'$。$y_4$ 的 ρ 是 6（刷新后 7），整条回答的 ρ 是 6.05。
   - 修正用 $C = 5$（2512.01374 的 TIS 阈值）和 mask 区间 $[0.5, 5]$（IcePop，2510.18855）；序列级 mask 只设上限 5。出界的格子（ρ、TIS、mask 三行的 $y_4$，和 ∏ 一列）用 `--warn-bg` 的底、`--warn-text` 的边框和字。
   - 5 步的标题：「sampler 用 w_k 生成」「trainer 用同一个 w_k 重算」「trainer 已经更新到 w_k+2」「用 TIS 或 mask 修正 ρ」「lag 超过预算：刷新 sampler」。顶部两行文字写 sampler 和 trainer 当前的权重版本。
   - 和前沿文件 D 节的五步一致；E2E 用 `→` 键走完 5 步，再用 `←` 回到第 4 步。
4. **rl-scaling 的图（Task 3，`ScalingCurveExplorer`）。**
   - 横轴 $\log_{10}$ 算力，100 到 100k GPU 小时；纵轴通过率 0 到 0.8。$R_0 = 0.2$。
   - recipe 乙固定：$A = 0.55$、$B = 2$、$C_\text{mid} = 1\text{k}$（上限低、很快到顶）。recipe 甲由三个滑块控制：`A`（0.40 到 0.80，初始 0.65）、`B`（0.5 到 3.0，初始 1.5）、`C_mid`（$10^{2.5}$ 到 $10^{4.5}$，按 0.1 个数量级，初始 $10^{3.5} \approx 3.2\text{k}$）。
   - 主色实线是甲（`data-hl="curve"`），主色虚线是甲的渐近值（`asym`），竖的点线加圆点是甲拿到一半提升处（`mid`），小圆圈（`--warn-text` 描边）是两条曲线的交点。
   - 读数：1k、10k、100k 时两条 recipe 的通过率；交点（找不到时写「100 到 100k 之间不相交」）和谁领先；甲的渐近值；$C_\text{mid}$ 处的通过率（三位小数）。
   - 两条 recipe 的数都是示意，图注写明；横轴范围和 ScaleRL 的实验规模（几千到 10 万 GPU 小时）同一个量级。
5. **reward-hacking 的图（Task 5，`RewardHackingExplorer`，示意）。**
   - 横轴 $d = \sqrt{\mathrm{KL}}$，0 到 5；纵轴相对初始 policy 的分数，−0.5 到 4（曲线掉出范围就截断）。金标准分数用 Gao 等的形式：BoN $d(\alpha - \beta d)$，RL $d(\alpha - \beta\log d)$，$\alpha = 1$。proxy 分数画成斜率 1.2 的虚线（斜率比 $\alpha$ 大，差的那部分对应 regressional Goodhart）。
   - 两个滑块：`优化方法`（两档，BoN / RL，先例是 `PpoClipExplorer` 的「优势的符号」）、`proxy RM 大小`（5 档：最小、较小、中等、较大、最大，初始中等）。$\beta$：BoN 0.50、0.40、0.30、0.25、0.20；RL 0.80、0.70、0.60、0.55、0.50。方向来自 Gao 等：$\beta$ 随 RM 变大平滑变小、$\alpha_\text{RL}$ 几乎不变、RL 的峰值比 BoN 高；具体的数是示意。
   - 峰值右边用 `--warn-bg` 的底标出「过度优化」（`--warn-text` 的字）；圆点和竖的点线是峰值（`peak`），主色线是金标准（`gold`），虚线是 proxy（`proxy`）。
   - 读数：金标准的形式；峰值的 $\sqrt{\mathrm{KL}}$、KL 和分数；峰值处 proxy 比金标准高多少；金标准回到优化前的位置（超出横轴时写「（在横轴之外）」）；BoN 时到峰值的 KL 要多大的 $n$（解 $\log n - (n-1)/n = \mathrm{KL}$），RL 时写「没有这样的闭式解：不加 KL 惩罚时，它随训练步数大约平方增长」。
   - 图注写明系数是示意、RL 的形式在原点附近大概不成立、两种方法的 KL 不能直接比（Gao 等 §3.5）。
6. **解法（`# @step` 分步，⚠️ / 💡 单独一行、说明它下面的那行代码，一行只写一个 `@hl`）。**
   - `train_inference_mismatch.py`（PyTorch）：`mismatch_log_ratio`（`@hl:rho`，带 mask、detach）、`token_tis`（`@hl:tis`）、`token_mask`（`@hl:mask`）、`seq_weights`（`@hl:seq`，返回序列级 TIS 和 MIS）、`corrected_pg_loss`（PPO 比值一行 `@hl:lag`）。5 步，2 个 ⚠️、2 个 💡，5 行 `@hl`。测试锁定页面上那道计算题的 token 级和序列级权重、区间两端都保留、padding 不进权重和序列比值、权重没有梯度并按 token 缩放梯度、离散分布上精确的期望（截断以后少了 leak）、序列比值随长度离 1 越来越远（T = 10 和 T = 1000）、权重全是 1 时和 5c 的 `dapo_loss` 一样。
   - `rl_scaling.py`（NumPy）：`scaling_curve`（`@hl:curve`）、`fit_given_a`（`@hl:mid`）、`fit_scaling_curve`（`@hl:asym`）、`fit_power_law`。4 步，2 个 ⚠️、1 个 💡。测试锁定图的读数、给对 $A$ 时线性化精确地还原 $B$ 和 $C_\text{mid}$、1.5k 到 50k 的带噪声的点拟合并外推到 100k、只用 $C_\text{mid}$ 以前的点时 $A$ 定不下来、不高于 $R_0$ 的点被跳过、同样的点上幂律高估上限、远大于 $C_\text{mid}$ 时 sigmoid 和幂律一致。
   - `reward_hacking.py`（NumPy）：`bon_kl`（`@hl:kl`）、`bon_kl_mc`、`bon_kl_exact`、`gold_bon` 和 `gold_rl`（各一行 `@hl:gold`）、`peak_bon` 和 `peak_rl`（各一行 `@hl:peak`）。5 步，2 个 ⚠️、1 个 💡，5 行 `@hl`。测试锁定计算题和图的峰值、蒙特卡洛和闭式解一致、精细的离散分布逼近闭式解且不超过它、只有 4 种回答时严格小于它、概率为 0 的回答被跳过、峰值和求导一致、RL 形式在原点是 0 不是 nan、$\beta$ 越小峰值越靠右越高。
   - 三个文件只有 `@region:main` 里面的部分显示在页面上；每页的 `@hl` 名字不重复。
7. **联动 key**（见下表）。HTML 元素（读数的行）的 `[data-hl-on]` 样式在各自的 CSS 一节里（`color-mix(in srgb, var(--link-hl) 22%, transparent)` 的底色），SVG 元素用全站的通用规则。不要把带 `data-hl` 的元素套在另一个带 `data-hl` 的元素里：高亮时没被点中的 `[data-hl]` 会变淡，套在里面的会被一起变淡。
8. **缩写。**
   - Task 2 登记 `TIS`、`MIS`（topic 都是 train-inference-mismatch）。`KL`、`RL`、`RM`、`PPO`、`GRPO`、`SFT`、`DPO`、`RLHF`、`MoE`、`BoN`、`FP16`、`FP32`、`BF16`、`FP8`、`GPU`、`AIME` 已经登记或不是全大写。vLLM、SGLang、VeRL、Oat、R2、R3、IcePop、ProRL、ScaleRL、BroRL、PipelineRL、InfoRM、HiFloat4 不是全大写缩写（或者带数字、小写），可以直接写。
   - 正文里不要写的（都没登记）：`IS`（写「重要性权重」）、`MC`（写「蒙特卡洛」）、`LM`（写「输出层」）、`ESS`（写「有效样本量」）、`IMPALA`、`GRACE`、`DLC`、`CIS`、`RDC`、`NVFP4`、`MXFP4`、`FP4`（写「4 位浮点」）、`GB200`、`ODIN`、`PAR`、`UARM`、`CSI`（写「簇分离指数」）、`WCO`、`UWO`、`HMMT`、`NVIDIA`、`PKU`。要提的方法名、模型名、数据集名放进反引号：`IMPALA`、`GRACE`、`DLC`、`CIS`、`RDC`、`NVFP4`、`ODIN`、`PAR`、`UARM`、`InfoRM`、`CompleteP`、`Qwen3-30B-A3B`、`Qwen3-8B`、`Qwen3-1.7B`、`Ring-mini-2.0`、`DeepSeek-R1-Distill-Qwen-1.5B`、`Llama-4 Scout`、`Nemotron-Research-Reasoning-Qwen-1.5B`、`Gemma2-2B`、`Polaris-53k`、`HelpSteer`、`UltraFeedback`、`PKU-SafeRLHF`。
   - `AIME25`（大写字母后面紧跟数字）会被当成缩写：写「AIME 2025」。`A3B` 只能出现在反引号的模型名里。
   - stats 的 label 按纯文字显示，不渲染反引号：label 里不要放模型名和没登记的缩写。
   - 论文标题（`papers` 的 `title`）不检查。
9. **`related`（每个任务两边一起改）。**
   - Task 2：train-inference-mismatch `[grpo-variants, kl-estimators]`；grpo-variants、kl-estimators 各加 train-inference-mismatch。
   - Task 4：rl-scaling `[loss-aggregation, rlvr]`；loss-aggregation、rlvr 各加 rl-scaling。
   - Task 6：reward-hacking `[reward-models, rlvr, rlhf-rlaif, dpo-variants]`；四页各加 reward-hacking。rlvr 变成 8 个，到上限（RelatedGraph 的星形布局放 8 个）。
   - ppo-dpo-grpo 已经 8 个，不加；它正文里提到 reward hacking 的地方不改。
   - 做完以后 grpo-variants 是 `[ppo-dpo-grpo, rlvr, loss-aggregation, entropy-collapse, train-inference-mismatch]`，rlvr 是 `[rlhf-rlaif, reward-models, prm-orm, ppo-dpo-grpo, ppo-clip-gae, grpo-variants, rl-scaling, reward-hacking]`。
10. **指向（每个任务里一句「见「〈页面标题〉」那一页」）。**
    - Task 2：kl-estimators 的 `kl-placement`（最后一段之前加一段）、grpo-variants 的 `grpo-gspo-cispo`（MoE 那一条的最后）指向 train-inference-mismatch。
    - Task 4：loss-aggregation 推导一节「有多重要」一段的最后、rlvr 推导一节 pass@k 之争的 Callout 的最后指向 rl-scaling。
    - Task 6：rlhf-rlaif 的 KL 项一条、reward-models 「要看下游」一条、rlvr 的 `rlvr-hacking` 防御清单的最后一条、dpo-variants 「常见的应对」清单的最后（新加一条）指向 reward-hacking。
    - 指向还没有页面的模块只写纯文字：Reasoning 模块（pass@k 之争、RL 有没有扩展能力边界）、RL Gym / 环境模块（异步 RL 的系统设计、代码环境里改测试）、可解释性与安全模块（谄媚、reward hacking 引起的不对齐）。
11. **范围。**
    - train-inference-mismatch 讲两种不一致（引擎的数值差、policy lag）和它们的修法：重要性权重（TIS、MIS，token 级和序列级）、从源头减小（R3、FP16、batch 不变的 kernel）、刷新还是重新加权（`DLC`、`GRACE`）。异步 RL 的系统设计、按 staleness 自适应的 trust region、partial rollout 交给 RL Gym / 环境模块（前沿文件 E7）。
    - rl-scaling 以 ScaleRL 为主线（式 1、三条结论、recipe 和消融、外推），ProRL、BroRL、2603.12151 讲「算力加在哪」，B24 只在开放题里写一句、不进 papers（没有 arXiv 号）。pass@k 之争留给 Reasoning 模块。
    - reward-hacking 讲学出来的 RM 被过度优化：Gao 等的规律、BoN 的 KL、常见的形态、怎么发现、怎么缓解、直接对齐方法也会过度优化。规则奖励的 hack 留在 rlvr（D20），这里只指向。
    - 两篇博客（Yao 等的 TIS、Liu 等的序列级 MIS）只知道 2510.26788 等论文里的引用，没有读原文：papers 用 `url`，正文的描述只写引用它们的论文里说的。
12. **数字的来源和口径**（详见下面「核对过的数字」）。
    - 读了原文相关小节的：ScaleRL（2510.13786）§1–5、附录 A.4、A.5、Table 1；Gao 等（2210.10760）§2–4.5；2512.01374 §1–4.5；2510.26788 的式 6、7、9 和 §3–4；2510.11370 §2–4；2510.18855 的 IcePop 定义和 Theorem 1 前后。
    - 只读了 arXiv 摘要的：2505.24864（ProRL）、2510.01180（BroRL）、2603.12151、2310.02743、2312.09244、2401.01879、2402.07319、2402.09345、2406.02900、2407.14503、2502.18770、2605.14220，以及 2026 年 6 月以后的 2606.19818、2607.26515、2609.32444、2610.19832、2610.21682、2610.40945、2612.02058（措辞以前沿文件和摘要为准）。B24 只有前沿文件里的描述。
    - 只在一篇论文、一个设置里看到的结论，正文写明设置，限定词照搬原文：例如 ScaleRL「在 8B 模型上」「用到 50k 为止的点拟合」、2510.26788「在 BF16 下用 `DeepSeek-R1-Distill-Qwen-1.5B`」、Gao 等「PPO 的超参大多用默认值，换一组超参趋势可能不同」「KL 惩罚的结论可能对超参很敏感」、2610.19832「在一个固定的测试环境里」「初步的迹象」。
    - keyPoint 写单篇论文的结论时带上 arXiv 号。
    - 所有计算出来的数字都由测试锁定，并用第二种方法（手算、另一段 Python）核对过。
13. **E2E 端口：** 一律用 4399（README 和 `playwright.config.ts` 的默认值），绝不碰 4321。新的 spec 不写只在一个项目里跑的 `test.skip`：布局在 desktop 和 mobile 上不同时，在同一个测试里按 `info.project.name` 分支，所以 skipped 一直是 11。

**联动 key（同一页里一个 key 只表示一种东西）：**

| 页面 | key | 图里 | 读数 | 代码里 |
|---|---|---|---|---|
| train-inference-mismatch | `rho` | `ρ = π/μ` 一行 | — | `mismatch_log_ratio` 的 return 一行 |
| train-inference-mismatch | `lag` | `r = π′/π` 一行 | — | `corrected_pg_loss` 的 `r = …` |
| train-inference-mismatch | `tis`、`mask` | `TIS`、`mask` 一行 | — | `token_tis`、`token_mask` 的 return 一行 |
| train-inference-mismatch | `seq` | 最右的 ∏ 一列 | — | `seq_weights` 的 `rho_seq = …` |
| rl-scaling | `curve` | 甲的曲线 | — | `scaling_curve` 的 return 一行 |
| rl-scaling | `asym` | 甲的渐近线 | 「甲的渐近值」一行 | `fit_scaling_curve` 的 `for a in a_grid:` |
| rl-scaling | `mid` | 竖的点线和圆点 | 「C_mid = …」一行 | `fit_given_a` 的 `c_mid = …` |
| reward-hacking | `gold` | 金标准曲线 | 「…的金标准分数」一行 | `gold_bon`、`gold_rl` 的 return 一行 |
| reward-hacking | `proxy` | proxy 虚线 | 「此时 proxy 分数…」一行 | — |
| reward-hacking | `peak` | 峰值的竖线和圆点 | 「峰值：…」一行 | `peak_bon`、`peak_rl` 的 `d = …` |
| reward-hacking | `kl` | — | 「BoN 要到峰值的 KL，n ≈ …」一行（只在 BoN 时有） | `bon_kl` 的 return 一行 |

**核对过的数字：**

图的读数（单元测试和 E2E 锁定）：
- train-inference-mismatch（Task 1）：$\rho = (1.02, 1.00, 1.00, 6.00, 0.98, 1.01)$，∏ 6.05；第 3 步 $r = (1.05, 0.87, 1.02, 1.17, 0.87, 1.04)$；第 4 步 TIS 的 $y_4$ 是 5.00、∏ 5.00，mask 的 $y_4$ 是 0、∏ 0，出界的格子 6 个（ρ、TIS、mask 三行的 $y_4$ 和 ∏）；第 5 步 $r$ 全是 1.00，$y_4$ 的 ρ 是 7.00。
- rl-scaling（Task 3）：初始 1k 时甲 0.27、乙 0.38；10k 时 0.58、0.55；100k 时 0.65、0.55；交点约 6.9k GPU 小时，之前乙领先、之后甲领先；$C_\text{mid}$ 处 0.425。E2E：$A$ 拖到 0.40，不相交、乙一直领先；$A = 0.80$、$B = 0.5$、$C_\text{mid} = 32\text{k}$，交点约 482 和 62k GPU 小时，$C_\text{mid}$ 处 0.500。
- reward-hacking（Task 5，$\alpha = 1$）：
  - BoN：$\beta = 0.50, 0.40, 0.30, 0.25, 0.20$ 时峰值 $\sqrt{\mathrm{KL}} = 1.00, 1.25, 1.67, 2.00, 2.50$，金标准 0.50、0.63、0.83、1.00、1.25，回到 0 在 2.00、2.50、3.33、4.00、5.00，到峰值的 $n \approx 7, 12, 43, 148, 1408（向上取整）$。中等那一档：KL 2.78，proxy 2.00，高出 1.17。
  - RL：$\beta = 0.80, 0.70, 0.60, 0.55, 0.50$ 时峰值 $\sqrt{\mathrm{KL}} = 1.28, 1.54, 1.95, 2.27, 2.72$，金标准 1.03、1.07、1.17、1.25、1.36，回到 0 在 3.49、4.17、5.29、6.16、7.39。中等那一档 KL 3.79；最大那一档 KL 7.39。

解法和计算题（pytest 锁定）：
- train-inference-mismatch（Task 2）：计算题同上（∏ = $1.0161 \times 1 \times 1 \times 6 \times 0.9787 \times 1.0141 \approx 6.05$；序列级 TIS 5，序列级 MIS 在 $C = 5$ 时丢掉、$C = 7$ 时留下 6.05）。精确期望：一个 token 有 0.1 的概率质量在上限之上时，截断以后权重的期望少了这部分（mask 的期望是 0.8）。序列比值：每个 token 的 $\log\rho$ 独立地取均值 0、方差小的噪声时，T = 10 时 $|\log\rho_\text{seq}|$ 的中位数落在 $[0, 0.01]$，T = 1000 时落在 $[0.6, 0.72]$（演练时 0.658，理论值约 0.661）。
- rl-scaling（Task 4）：1k、10k、100k 时甲 0.2679、0.5821、0.6475，乙 0.375、0.5465、0.5500；1.5k 到 50k 的 16 个点（σ = 0.005 的噪声）拟合，$A$ 误差不超过 0.01，外推到 100k 误差不超过 0.01（演练时 10 个种子的 $A$ 在 0.645 到 0.655，100k 的预测在 0.643 到 0.652，真值 0.6475）；只用 $C_\text{mid}$ 以前的点时，10 个种子的 $A$ 从 0.45 跑到 0.995；同样的点上幂律给出 0.70。
- reward-hacking（Task 6）：$\log 16 - 15/16 = 1.8351$，$\log 1000 - 0.999 = 5.9088$，$n = 60000$ 时 10.0021；KL = 4 要 $n = 148$（147 时 3.997，148 时 4.004）；只有 4 种回答时 KL 不超过 $\log 4 \approx 1.39$，而 $n = 16$ 的闭式解是 1.84；RL $\beta = 0.6$ 的峰值 $(1.9477, 1.1686)$，$\beta = 0.5$ 的峰值 $(e, e/2)$。

论文里的数字（全文 = 读了原文相关小节；摘要 = 只读了 arXiv 摘要）：
- ScaleRL（2510.13786，全文）：式 1 和参数的含义；通过率在 1000 道留出的 `Polaris-53k` 题上算（每题 16 个回答），每 100 步评一次，拟合从约 1.5k GPU 小时开始；超过 40 万 GPU 小时的系统研究；三条结论（上限不是通用的；Bitter Lesson；loss 聚合、课程、长度惩罚、优势归一化主要改变效率）；先在 3.5k 到 4k GPU 小时上比较设计（有些选择超过这个规模就会不稳定），留一法训练 16k、用前 8k 拟合；8B 模型 100k GPU 小时，拟合到 50k、外推到 100k；17B×16 的 MoE（`Llama-4 Scout`）拟合到 16k、外推到 45k，只用 8B 模型 1/6 的 RL 算力就超过它；GSPO 和 CISPO 的 $A$ 明显高于 DAPO，CISPO 略好；输出层 FP32：$A$ 0.52 → 0.61；留一法里 CISPO 对 DAPO 的 $B$ 2.01 对 1.77；三次独立训练的 $A$ 误差约 ±0.02；生成长度 14k → 32k：$B$ 变小、$C_\text{mid}$ 变大、$A$ 更高；batch 到 2048 个 prompt；总 batch 固定时每题 8 到 32 个回答几乎不变；PipelineRL-$k$ 的描述（新权重立刻推给生成端、旧的 KV cache 接着用、领先 $k$ 步就等），和 PPO 式 off-policy 渐近值相近、效率高得多；No-Positive-Resampling（历史通过率不低于 0.9 的题之后不再采样）；附录 A.4：1.5k–50k 上幂律给 1.0（实际约 0.65）、sigmoid 0.645，5k–50k 上幂律 0.74，大算力时 $D = (A - R_0)C_\text{mid}^B$；附录 A.5：$A$ 的网格 0.450 到 0.800、步长 0.005，SciPy 的 `curve_fit` 拟合 $B$；§6 对 ProRL 的描述（约 2000 步、batch 64、16K GPU 小时、1.5B、KL 正则、policy 重置、熵控制）。
- Gao 等（2210.10760，全文）：金标准 6B RM，proxy RM 3M 到 3B，policy 1.2B，RM 数据 9 万；PPO 的超参大多用默认值；两种函数形式，$R(0) = 0$；系数随 RM 参数量平滑变化（大致是对数关系），$\alpha_\text{RL}$ 几乎不随 RM 大小变，$\beta$ 随 RM 变大平滑变小（§4.2 的解读：RM 越大越稳健）；BoN 的形式用 $n \le 1000$（KL 约 6）提出、$n = 60000$（KL 约 10）验证；KL 的闭式解引自 Stiennon 等 2020 附录 G.3；RL 比 BoN 消耗多得多的 KL（BoN 大约随 $\log n$、RL 大约随步数平方，§3.5），KL 不适合衡量优化量；用 proxy 作横轴时 RL 起初差距更大、峰值更高（图 8）；KL 惩罚像提前停止、可能对超参很敏感（§3.6）；policy 1.2B 到 6B 收益更小、不更快过度优化；RL 的形式在原点附近大概不成立（脚注 1）；四类 Goodhart（§4.2）；局限：标签和人的意图之间的差距不在设置里（§4.5）；InstructGPT 设置的其他实验里见过不必要的长答案（脚注 10）。
- 2512.01374（全文 §1–4.5）：token 级目标是序列级目标的一阶近似；式 5 把 token 级权重拆成数值差和 policy lag；来源：kernel、batch 不变的 kernel 在推理端常常不开、MoE 的路由；R2 / R3 都会改变目标策略；MiniRL 的设置（4096 道数学题，`Qwen3-30B-A3B-Base` 冷启动，FP8 推理、BF16 训练，mini-batch 1024，$\varepsilon_\text{high} = 0.27$、$\varepsilon_\text{low} = 0.2$，TIS 阈值 5）；on-policy 时去掉训推的权重修正会很快崩溃、熵骤降，R3 没有提升；off-policy 时 Routing Replay 和 clip 都必需，程度小时 R2 好、程度大时 R3 好。
- 2510.26788（全文相关小节）：token 级 TIS 的式 6–7、序列级 MIS 的式 9；FP16 5 位指数 10 位尾数，BF16 8 位指数 7 位尾数；`DeepSeek-R1-Distill-Qwen-1.5B`、8k 上下文的测试：token 级 TIS 在 VeRL / Oat 里到 82% / 88% 以后崩溃；BF16 下只有序列级 MIS 稳定但慢，最高训练准确率 95%（FP16 99%），AIME 2024 34%（FP16 39%）；FP32 推理、BF16 训练能稳定但慢近 3 倍；崩溃前不一致在变大；把截断追溯到 `IMPALA`（2018）。
- 2510.11370（全文相关小节）：R3 回放推理时的 Top-K mask、softmax 用训练端的 logits；训推 KL `Qwen3-30B-A3B` $1.535\times10^{-3}$、`Qwen3-8B` $6.4\times10^{-4}$，R3 后 $7.5\times10^{-4}$；比值超过 2 的 token MoE 多一个数量级、R3 后少 10 倍；慢 3.45%；浮点加法不满足结合律。
- 2510.18855（IcePop，读了定义）：区间 $[0.5, 5]$，两边都 mask；Ring-1T 的报告；`Ring-mini-2.0`（总参数 16.8B、激活 0.75B）上 AIME 2025 一直高于 TIS。
- 摘要：ProRL（KL 控制、reference policy 重置、多样的任务；pass@k 上超过基座，包括基座怎么采样都解不出的题；发布 `Nemotron-Research-Reasoning-Qwen-1.5B`）；BroRL（rollout 数加到数百个，质量守恒式的分析，在训练 3K 步后饱和的 ProRL 模型上继续提升，1.5B 上的最好结果）；2603.12151（每题 rollout 数随预算增长后饱和，简单题靠磨尖、难题靠扩大覆盖，多采减少题间干扰，每批题数主要影响稳定性）；2310.02743（有和没有 25% 标签噪声时，保守的集成目标让 BoN 几乎不再过度优化、成绩最多提高 70%，PPO 总是减轻，加小的 KL 惩罚就能防住）；2312.09244（RM underspecified；预训练种子不同的集成更好，但都不能消除）；2401.01879（闭式解是上界，更紧的估计，胜率不超过 $n/(n+1)$）；2402.07319（两个线性头，扔掉长度头，几乎消除和长度的相关）；2402.09345（变分信息瓶颈，潜空间里的离群点，簇分离指数，70M 到 7B）；2406.02900（直接对齐方法在很宽的 KL 范围里退化，常常不到一个 epoch）；2407.14503（轻尾时放松 KL 的最优 policy 效用任意高，重尾时 reward 任意高而效用不比基础模型高；现有 RM 和轻尾一致）；2502.18770（有界、先快后饱和；对中心化的 reward 取 sigmoid；降低方差、拓宽提前停止的窗口；PPO 和 `Gemma2-2B`）；2605.14220（`VeXact`，零不一致的诊断设置里小的数值差就能让训练崩溃）。2026 年 6 月以后的：2606.19818（分位数 conformal prediction、异方差的方差分解重新加权 GRPO 的优势，三个数据集）、2607.26515（4 位浮点 RL 的退化主要来自 rollout 的激活量化，只把训练端恢复成高精度反而更差）、2609.32444（log-odds 上的加性位移，随置信度收紧的上限，3 个 MoE 模型、5 个数学 benchmark）、2610.19832（41% 到 66% 的 proxy 提升变成租金，编造 97% 到 100%、回避 67% 到 98%，频繁的轻罚比少见的重罚有效，随机审计和定向审计每次一样有效，初步的迹象：停在阈值下面一点）、2610.21682（R3 丢掉训练端选了、推理端没选的专家的梯度；异步训练中和 TIS 一起用，比只用 TIS 高 5.5 分、比 R3 高 4.5 分）、2610.40945（数值差近似固定、lag 形成反馈环，有效样本量降到一半以下时刷新）、2612.02058（权重有上界的估计量有一个由 leak 决定的偏差下限，用 top-K logprob 在线区分两种不一致，9 种设置，少 7 到 9 倍的刷新次数）。每条的措辞见页面；只写摘要和前沿文件里有的结论。

**维度表的余量（1280 宽，演练时用 Chromium 量的「放满需要的宽度」和框的宽度之差）：** 本计划不新增维度表。改到的页面里已有的维度表在演练时的余量：grpo-variants 94px、reward-models 164px、rlhf-rlaif 193px、rlvr 200px、dpo-variants 272px（框宽都是 760px）；kl-estimators、loss-aggregation 没有维度表。本计划只在这些页面的正文和 `related` 里加字，不改表格，余量不变。已有的页面里 glu-ffn 和 hyper-connections-attnres 只有 29px（本计划不改它们）。390 宽下三个新页面和改到的页面都没有横向溢出（smoke 测试逐页检查，三个新 spec 的最后一个测试调用 `expectFiguresFit`）。

## Global Constraints

- **端口：** 绝不使用、也不探测 4321 端口（本机另有一个无关的服务）。
  - E2E 只用这一种方式运行：`env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`。只跑某个文件时在后面加路径，例如 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/rl-scaling.spec.ts`。
  - E2E 测的是 `dist/`，改了代码或内容要先 `npm run build`。
  - 跑完用 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 确认没有输出，也就是没有残留进程。
  - 不加 `--host`，不绑定 `0.0.0.0`：所有本地服务只监听本机。
- **每个任务的检查顺序：** `npm run typecheck` → `npx vitest run` → `npm run test:py` → `npm run build` → E2E 全量。每一步的预期输出写在任务里。每个任务结束时都跑 E2E 全量，只加单元测试的任务也一样：它的数字应该不变。本地 E2E 全量大约 1 分钟，CI 大约慢一倍。
- **依赖：** 不新增任何 npm 或 Python 依赖。万一要改 npm 依赖，用 `npx -y npm@11.21.3 install …`（CI 的 Node 24 自带 npm 11.21.3）。
- **Python：** 用 `npm run test:py`，有 `.venv/` 就用里面的 Python。不要往全局 Python 里 `pip install`。
  - 做「确认测试抓得住典型的错误」那几步时，如果结果和预期对不上，先执行 `find solutions -name __pycache__ -prune -exec rm -rf {} +` 再跑：同一秒内改了文件、文件大小又没变时，Python 会用旧的 `.pyc`。
  - 这几步改的文件都还没提交：恢复要靠备份或手动改回，**不要用 `git checkout` / `git restore`**，那会把同一任务里其他还没提交的修改也一起冲掉。最稳的做法是改之前 `cp <文件> /tmp/<文件名>.bak`，看完 `cp` 回来。
- **import 路径：**
  - `src/lib/**` 和 `src/components/viz/**` 用相对路径（`../../lib/mismatch`），因为 Vitest 没有 `@/` 别名；
  - MDX 和 `.astro` 用 `@/`；
  - 解法的测试按文件名 import 同目录的解法（`from grpo_variants import dapo_loss`）。
- **内容规则：**
  - 界面和正文用中文，技术术语保留英文。只用公开资料，网站对整个互联网公开。使用包容性用语。
  - 头部：`reviewed: false`、`updated: 2026-12-16`；不用 YAML 锚点和 `<<:` 合并键。
  - `related` 只能指向已经存在的知识点，而且必须双向：A 列了 B，B 也要列 A。构建检查，`samples.spec.ts` 也查。每个任务结束时都要双向成立。
  - 正文的二级标题只有 `## 直觉`、`## 图示`、`## 推导`、`## 手撕`，按这个顺序。「面试追问」和「论文」由页面自动生成。
  - 题目 `id` 用 kebab-case、全站唯一，前缀：`mismatch-`、`scaling-`、`hacking-`。
  - 题目 `type` ∈ 概念 / 对比 / 计算 / 开放 / 手撕。答案是 Markdown + KaTeX。正文和答案都**不用表格**，用列表。
  - 每个知识点至少一张图（spec §1）。「对比」题只写本页图示里真的画出来的对比：每道对比题都会出现「↑ 回看图示对比」。
  - 论文的 `year` 用 arXiv 编号的年份（`2610.19832` 是 2026）；没有 arXiv 编号的博客用 `url` 和发表的年份。
  - 2026 年 6 月以后的论文，事实只能来自 `.superpowers/sdd/phase2-batch2-frontier.md` 或 arXiv 原文（本计划只用了摘要）。只在一个设置里测过的结论，写明设置（「在 X 上」），限定词照搬原文。本计划里的内容已经按这个要求写好，照抄即可，不要自行增补数字。
  - keyPoint 写单篇论文的结论时带上 arXiv 号。
  - 全大写缩写（至少两个大写字母）必须已经登记在 `src/data/glossary.ts`，否则构建失败。
    - 代码、公式、链接地址、MDX 组件的属性、论文标题里的不算；头部的 `title`、`summary`、`keyPoints`、`stats` 的 label 和题目都要算。glossary 自己的 `desc` 构建不查，按正文的规则写。
    - 本计划新登记的只有 `TIS`、`MIS`。
    - 正文里不要写 Design decision 8 列出的那些没登记的词。
  - 措辞（4a 终审）：
    - 乘一个小于 1 的数写「乘上 x」，不写「缩小 x 倍」；
    - 引用别的页面写「〈页面标题〉那一页」，引用本页写「本页「〈节名〉」一节」，不写「下一题」，也不用「一节」指别的页面；
    - 正文里的数学符号放进 `$…$`，代码标识符放进反引号（`token_tis`、`dapo_loss`）。
  - 引用的页面标题要和页面头部的 `title` 完全一致：「训推不一致与修正」「RL scaling：ProRL 与 ScaleRL」「Reward hacking 与 RM 过优化」「GRPO 变体：RLOO / Dr. GRPO / DAPO / GSPO / CISPO」「token 级与序列级 loss 聚合」「RLVR：可验证奖励的 RL」「RLHF 流程、RLAIF 与 Constitutional AI」。
  - 指向还没有页面的模块（Reasoning、RL Gym / 环境、可解释性与安全）只写纯文字，不加链接。
  - 手机上的行内代码：正文里不要写很长的行内代码。`smoke.spec.ts` 在 390 宽下检查每一页有没有横向溢出，在 1280 宽下检查维度表。
  - MDX 里组件属性不能出现 `>`（例如 `=>`、`->`）。正文里公式以外不要写 `{`、`}`。
  - 任何题目和答案都不能包含 `repeat_interleave`。
- **图：**
  - 颜色只用 `src/styles/tokens.css` 的变量。文字只用 `--text`、`--text-2`、`--accent`、`--warn-text`、`--on-accent`（主色方块上的字，通用规则已经处理）。不要把字写在 `--warn` 的填充上。本计划的文字和背景组合（`--warn-text` 在 `--warn-bg` 上，`--accent`、`--text-2` 在 `--surface` / `--surface-2` 上）都是已有的组合，`tests/unit/contrast.test.ts` 不用改。
  - CSS 只追加到 `src/styles/viz.css` 末尾，不改已有规则。类名前缀：`mm__`（Task 1）、`rsc__`（Task 3）、`rhk__`（Task 5）。
  - `Block` 的 `tone="accent"` 时，通用规则 `.viz-svg .viz-block.viz-tone-accent .viz-block__label` 会盖过自定义的字色：要警示色的格子用 `tone="muted"` 加自己的类（Task 1 的 `mm__cell--warn` 就是这样）。
  - HTML 元素（读数的行）要能高亮，就在自己那一节里写 `[data-hl-on]` 的规则；SVG 元素用全站的通用规则（`--link-hl` 的描边）。
  - React 组件里相邻的文字节点之间，`renderToStaticMarkup` 会插入 `<!-- -->`：一段文字里有变量时，用一个模板字符串写成一个文字节点（任务里给出的组件已经这样写了，单元测试的字符串按它写）。
  - 组件单元测试用 `renderToStaticMarkup`。E2E 只用 `toHaveText` / `toContainText` / 计数 / 属性 / 计算样式断言，不比较 HTML。
  - 每张图都要在 1280×800 和 390×844 下、亮色和暗色主题下各看一遍（Task 2、4、6 的「人工看一遍」）。
- **修改已有文件：** 每处修改都写成「原文 / 改成」两个代码块。
  - 原文在文件里恰好出现一次，可能只是一行里的一段（例如 README 的长段落）。
  - 代码块末尾的换行只是排版，不算在原文里。
  - 用编辑工具做精确替换，不要凭印象重写整段。
  - 「末尾追加（前面空一行）」是在文件末尾先加一个空行，再加代码块的内容和一个换行。
  - 引用 5c 写的或改过的文字的原文都很短，列在「依赖 5c 的原文」一节里；对不上时按那一节处理。
- **网址：** 线上地址是 `/llm-knowledge/<module>/<id>/`，本地 preview 的 base 是 `/`。E2E 里写相对路径（`alignment-rl/rl-scaling/`）。
- **分支与提交：** 在 `plan-5d-mismatch-scaling-hacking` 分支上工作，每个任务一个提交，提交信息逐字使用任务里给的。`git add` 只加任务里列出的文件（不要 `git add -A`）。git 的用户名和 noreply 邮箱已经配好，不要改 git config。不要 push、不要合并，由控制方合并和部署。

---

## File Structure

| 文件 | 职责 | 任务 |
|---|---|---|
| `src/lib/mismatch.ts`、`src/components/viz/MismatchStepper.tsx`、`tests/unit/mismatch.test.tsx`（新） | train-inference-mismatch 的分步图 | 1 |
| `src/styles/viz.css`（末尾追加） | `mm__`、`rsc__`、`rhk__` 各一节 | 1、3、5 |
| `solutions/alignment-rl/train_inference_mismatch.py` + `test_train_inference_mismatch.py`（新） | 训推比值、TIS、MIS、加权的 PPO loss | 2 |
| `src/content/topics/alignment-rl/train-inference-mismatch.mdx`（新） | 知识点内容 | 2 |
| `src/lib/rl-scaling.ts`、`src/components/viz/ScalingCurveExplorer.tsx`、`tests/unit/rl-scaling.test.tsx`（新） | rl-scaling 的可调图 | 3 |
| `solutions/alignment-rl/rl_scaling.py` + `test_rl_scaling.py`（新） | sigmoid 曲线的拟合和外推、幂律对照 | 4 |
| `src/content/topics/alignment-rl/rl-scaling.mdx`（新） | 知识点内容 | 4 |
| `src/lib/reward-hacking.ts`、`src/components/viz/RewardHackingExplorer.tsx`、`tests/unit/reward-hacking.test.tsx`（新） | reward-hacking 的可调图 | 5 |
| `solutions/alignment-rl/reward_hacking.py` + `test_reward_hacking.py`（新） | BoN 的 KL、Gao 等的两种形式和峰值 | 6 |
| `src/content/topics/alignment-rl/reward-hacking.mdx`（新） | 知识点内容 | 6 |
| `src/content/topics/alignment-rl/kl-estimators.mdx`、`grpo-variants.mdx`（改） | 指向和 `related` | 2 |
| `src/content/topics/alignment-rl/loss-aggregation.mdx`（改）、`rlvr.mdx`（Task 4、6 改） | 指向和 `related` | 4、6 |
| `src/content/topics/alignment-rl/rlhf-rlaif.mdx`、`reward-models.mdx`、`dpo-variants.mdx`（改） | 指向和 `related` | 6 |
| `src/data/glossary.ts`（改） | `TIS`、`MIS` | 2 |
| `tests/e2e/train-inference-mismatch.spec.ts`、`rl-scaling.spec.ts`、`reward-hacking.spec.ts`（新） | 每个新知识点的 E2E | 2、4、6 |
| `README.md`（改） | 图组件、联动 key、现有的解法 | 1–6 |


## 预期的数字

**基线（假设）：** 本计划在 5c 分支 `10ed7b5`（5c 的 6 个任务和两次事实核对修正）的副本上逐个任务演练过。那里的数字是 Vitest 403、pytest 209、34 页、E2E `423 passed`、`11 skipped`、题库 134 道（概念 48、对比 23、计算 25、开放 19、手撕 19）。

> 5c 的事实核对修正如果改了测试的个数，下表每一格按同样的差值平移；**增量**（最后一列）不变。开始前先跑一次完整检查，记下实际的基线。

每个任务结束时（Task 6 后的全量 E2E 是 `459 passed`、`11 skipped`，约 1 分钟）：

| 任务结束后 | Vitest | pytest | 页面 | E2E passed / skipped | 增量从哪来 |
|---|---|---|---|---|---|
| 开始前（5c 终态） | 403 | 209 | 34 | 423 / 11 | — |
| Task 1 | 412 | 209 | 34 | 423 / 11 | `mismatch.test.tsx` 9 个 |
| Task 2 | 412 | 216 | 35 | 435 / 11 | `test_train_inference_mismatch.py` 7 个；`train-inference-mismatch.spec.ts` 5 个 × 2 个项目 + samples 2 个 |
| Task 3 | 420 | 216 | 35 | 435 / 11 | `rl-scaling.test.tsx` 8 个 |
| Task 4 | 420 | 223 | 36 | 447 / 11 | `test_rl_scaling.py` 7 个；`rl-scaling.spec.ts` 5 个 × 2 + 2 |
| Task 5 | 427 | 223 | 36 | 447 / 11 | `reward-hacking.test.tsx` 7 个 |
| Task 6 | 427 | 230 | 37 | 459 / 11 | `test_reward_hacking.py` 7 个；`reward-hacking.spec.ts` 5 个 × 2 + 2 |

skipped 一直是 11：新的 spec 不写只在一个项目里跑的 `test.skip`（Design decision 13）。

**站点级的数字：**
- 题库：Task 2 后 139 道（概念 49、对比 24、计算 26、开放 20、手撕 20），Task 4 后 143 道（50、25、26、21、21），Task 6 后 148 道（概念 51、对比 26、计算 27、开放 22、手撕 22）。5d 加了 14 道：train-inference-mismatch 5、rl-scaling 4、reward-hacking 5，每页一道手撕题。
- 首页卡片：对齐与 RL 从「11 个知识点 · 59 题」到 Task 2 后「12 · 64」、Task 4 后「13 · 68」、Task 6 后「14 个知识点 · 73 题」；手撕代码从「21 个知识点 · 24 题」到「22 · 25」「23 · 26」「24 个知识点 · 27 题」；Transformer 不变，「11 个知识点 · 56 题」。
- E2E 里的这些数字由 `tests/e2e/content.ts` 在测试时读 `src/content` 算出，不用手改测试；Task 2、4、6 的完整检查用 `grep` 核对一次题数，Task 6 的「人工看一遍」看一次首页。


---

### Task 1: train-inference-mismatch 的图（`MismatchStepper`）

**推荐模型：** cheap（数据、组件、测试都给全了，照抄）

**Files:**
- Create: `src/lib/mismatch.ts`、`src/components/viz/MismatchStepper.tsx`、`tests/unit/mismatch.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加）、`README.md`

**Interfaces:**
- Consumes：`Stepper`（`src/components/viz/Stepper.tsx`，`label`、`steps: StepDef[]`、children `(step) => …`；渲染 `figure.viz-stepper`、`.viz-stepper__count`（「1 / 5」）、`.viz-stepper__title` 和「← 上一步」「下一步 →」两个按钮，焦点在图里时 ← / → 键翻页）、`Board`、`Block`（`x`、`y`、`w`、`h`、`tone`、`label`、`dashed`、`className`）。本任务不改它们。
- Produces：
  - `src/lib/mismatch.ts`：`MM_C = 5`、`MM_LOW = 0.5`、`MM_STEP_COUNT = 5`；类型 `MmRowKey = 'mu' | 'pi' | 'rho' | 'cur' | 'r' | 'tis' | 'mask'`；`MM_ROWS`（行的顺序、名字和联动 key：`rho`、`lag`、`tis`、`mask`）；`tisWeight(rho, c?)`、`maskWeight(rho, low?, high?)`、`outOfRange(rho, low?, high?)`；`mmFrame(step)` 返回 `{ sampler, trainer, rows: { key, shown, fresh, cells, seq? }[] }`；`mmFmt(v)`（两位小数，0 写成 `0`）；几何 `MM`、`mmX(j)`、`mmY(i)`。
  - 组件：`MM_STEPS`（5 步的标题和说明）、`MismatchFigure({ step })`（外层 `div.mm[data-step]`；`text.mm__ver[data-v=sampler|trainer]`；每行 `g.mm__row[data-row][data-hl]`，格子是 `Block`，类 `mm__cell`，出界的加 `mm__cell--warn`，还没讲到的加 `mm__cell--empty`；∏ 一列是 `g.mm__seq[data-hl="seq"]`，格子的类是 `mm__seqcell mm__seqcell--rho|tis|mask`；下面 `p.mm__note`）、默认导出 `MismatchStepper`。
  - Task 2 的页面和 E2E 用到这些类名、`data-row`、`data-v` 和 `data-hl`。

- [ ] **Step 1: 写失败的单元测试**

`tests/unit/mismatch.test.tsx`（新建）：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import MismatchStepper, { MismatchFigure, MM_STEPS } from '../../src/components/viz/MismatchStepper';
import { maskWeight, MM, MM_C, MM_STEP_COUNT, mmFmt, mmFrame, mmX, mmY, outOfRange, tisWeight } from '../../src/lib/mismatch';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const row = (step: number, key: string) => mmFrame(step).rows.find((r) => r.key === key)!;
const fmt = (step: number, key: string) => row(step, key).cells.map(mmFmt);

describe('mmFrame', () => {
  it('step 2: the trainer recomputes at the same weights; y4 is off by a factor of 6 and the whole response by 6.05', () => {
    expect(fmt(1, 'rho')).toEqual(['1.02', '1.00', '1.00', '6.00', '0.98', '1.01']);
    expect(mmFmt(row(1, 'rho').seq!)).toBe('6.05');
    expect(mmFrame(1)).toMatchObject({ sampler: 'w_k', trainer: 'w_k' });
  });
  it('step 3: the trainer has moved on to w_k+2; r = π′/π is the PPO ratio', () => {
    expect(fmt(2, 'r')).toEqual(['1.05', '0.87', '1.02', '1.17', '0.87', '1.04']);
    expect(mmFrame(2)).toMatchObject({ sampler: 'w_k', trainer: 'w_k+2' });
  });
  it('step 4: TIS truncates y4 to C, the mask drops it; at the sequence level TIS gives 5 and the mask drops the whole response', () => {
    expect(fmt(3, 'tis')).toEqual(['1.02', '1.00', '1.00', '5.00', '0.98', '1.01']);
    expect(fmt(3, 'mask')).toEqual(['1.02', '1.00', '1.00', '0', '0.98', '1.01']);
    expect([row(3, 'tis').seq, row(3, 'mask').seq]).toEqual([MM_C, 0]);
  });
  it('step 5: after the refresh the lag is gone but the engine gap is still there', () => {
    expect(fmt(4, 'r')).toEqual(['1.00', '1.00', '1.00', '1.00', '1.00', '1.00']);
    expect(fmt(4, 'rho')[3]).toBe('7.00');
    expect(mmFmt(row(4, 'rho').seq!)).toBe('7.03');
    expect(mmFrame(4)).toMatchObject({ sampler: 'w_k+2', trainer: 'w_k+2' });
  });
  it('rows appear one step at a time and every row is shown at the end', () => {
    expect(Array.from({ length: MM_STEP_COUNT }, (_, s) => mmFrame(s).rows.filter((r) => r.shown).length)).toEqual([1, 3, 5, 7, 7]);
    expect(() => mmFrame(MM_STEP_COUNT)).toThrow();
  });
  it('the weights: TIS keeps ρ = C, the mask keeps both ends of [0.5, C] and drops what is outside', () => {
    expect([tisWeight(5), tisWeight(6), tisWeight(0.2)]).toEqual([5, 5, 0.2]);
    expect([maskWeight(0.5), maskWeight(5), maskWeight(0.49), maskWeight(5.01)]).toEqual([0.5, 5, 0, 0]);
    expect([outOfRange(0.5), outOfRange(5), outOfRange(0.49), outOfRange(5.01)]).toEqual([false, false, true, true]);
  });
});

describe('MismatchFigure', () => {
  it('step 1: only the μ row has numbers; the rest are dashed placeholders; the linked rows are there from the start', () => {
    const html = renderToStaticMarkup(<MismatchFigure step={0} />);
    expect(count(html, /class="viz-block viz-tone-[a-z]+ mm__cell[^"]*mm__cell--empty"/g)).toBe(6 * 6 + 3);
    expect(html).toContain('<text class="mm__ver" data-v="sampler" x="2" y="12">sampler：w_k</text>');
    for (const k of ['rho', 'lag', 'tis', 'mask', 'seq']) expect(count(html, new RegExp(`data-hl="${k}"`, 'g')), k).toBe(1);
  });
  it('step 4: the out-of-range token is flagged in ρ, TIS and mask, and so is the whole response', () => {
    const html = renderToStaticMarkup(<MismatchFigure step={3} />);
    expect(count(html, /mm__cell--warn/g)).toBe(6);
    expect(html).toContain(`<rect class="viz-block__rect" x="${MM.SX}" y="${mmY(6)}" width="${MM.CW}" height="${MM.CH}" rx="2"></rect>`);
    expect(html).toContain('<text class="mm__ver" data-v="trainer"');
    expect(mmX(5) + MM.CW).toBeLessThan(MM.SX);
    expect(MM.SX + MM.CW).toBeLessThanOrEqual(MM.W);
    expect(mmY(6) + MM.CH).toBeLessThanOrEqual(MM.H);
  });
});

describe('MismatchStepper', () => {
  it('starts at step 1 of 5 with the first title', () => {
    const html = renderToStaticMarkup(<MismatchStepper />);
    expect(html).toContain('1 / 5');
    expect(html).toContain(MM_STEPS[0].title);
    expect(html).toContain('data-step="0"');
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/mismatch.test.tsx`
Expected：FAIL，`mismatch.test.tsx` 加载失败，找不到 `../../src/components/viz/MismatchStepper`（和 `../../src/lib/mismatch`）。

- [ ] **Step 3: 实现数据和几何**

`src/lib/mismatch.ts`（新建）：

```ts
/**
 * train-inference-mismatch「图示」的数据和几何：一条 6 个 token 的回答，推理引擎（sampler）和训练引擎（trainer）各给一个概率。
 * ρ_t = π(y_t) / μ(y_t)：同一份权重下 trainer 和 sampler 的比值，是训推不一致（引擎的数值差）；
 * r_t = π′(y_t) / π(y_t)：trainer 现在的权重和采样时的权重之比，是 policy lag，也就是 PPO 的比值。
 * 修正：TIS 把 ρ_t 截到 C；mask 把 ρ_t 落在 [下界, C] 之外的 token 置 0。序列级的比值是各 token 的 ρ 之积，序列级 mask 只设上限。
 * 概率是示意；C = 5 是 2512.01374 的 TIS 截断阈值，[0.5, 5] 是 IcePop（2510.18855）的区间。
 */

export const MM_C = 5;
export const MM_LOW = 0.5;
export const MM_STEP_COUNT = 5;

/** 采样时 sampler（权重 w_k）给的概率 μ */
const MU = [0.62, 0.15, 0.88, 0.01, 0.47, 0.71];
/** trainer 用同一份权重 w_k 重算的概率 π */
const PI = [0.63, 0.15, 0.88, 0.06, 0.46, 0.72];
/** trainer 已经更新到 w_k+2 时的概率 π′ */
const PI_NEW = [0.66, 0.13, 0.9, 0.07, 0.4, 0.75];
/** 刷新以后 sampler 也换成 w_k+2，它给的概率：引擎的数值差大致还在 */
const MU_NEW = [0.65, 0.13, 0.9, 0.01, 0.41, 0.74];

export type MmRowKey = 'mu' | 'pi' | 'rho' | 'cur' | 'r' | 'tis' | 'mask';

/** 行的顺序、左边的名字和联动 key（mu、pi、cur 三行不联动） */
export const MM_ROWS: { key: MmRowKey; label: string; hl?: string }[] = [
  { key: 'mu', label: 'μ 采样' },
  { key: 'pi', label: 'π 重算' },
  { key: 'rho', label: 'ρ = π/μ', hl: 'rho' },
  { key: 'cur', label: 'π′ 当前' },
  { key: 'r', label: 'r = π′/π', hl: 'lag' },
  { key: 'tis', label: 'TIS', hl: 'tis' },
  { key: 'mask', label: 'mask', hl: 'mask' },
];

export interface MmRow {
  key: MmRowKey;
  /** 这一步还没讲到的行画成虚线空格 */
  shown: boolean;
  /** 这一步新出现的行 */
  fresh: boolean;
  cells: number[];
  /** 整条回答的那一格（只有 rho、tis、mask 三行有） */
  seq?: number;
}

export interface MmFrame {
  sampler: string;
  trainer: string;
  rows: MmRow[];
}

export const tisWeight = (rho: number, c = MM_C): number => Math.min(rho, c);
export const maskWeight = (rho: number, low = MM_LOW, high = MM_C): number => (rho >= low && rho <= high ? rho : 0);
/** 出界：TIS 会截、mask 会丢的比值 */
export const outOfRange = (rho: number, low = MM_LOW, high = MM_C): boolean => rho < low || rho > high;

/** 每一步新出现的行（下标是步数，从 0 开始） */
const INTRO: MmRowKey[][] = [['mu'], ['pi', 'rho'], ['cur', 'r'], ['tis', 'mask'], []];

export function mmFrame(step: number): MmFrame {
  if (step < 0 || step >= MM_STEP_COUNT) throw new Error(`mmFrame: step ${step} out of range`);
  const refreshed = step === MM_STEP_COUNT - 1;
  const mu = refreshed ? MU_NEW : MU;
  const pi = refreshed ? PI_NEW : PI;
  const cur = step >= 2 ? PI_NEW : PI;
  const rho = pi.map((p, j) => p / mu[j]);
  const seq = rho.reduce((a, b) => a * b, 1);
  const values: Record<MmRowKey, { cells: number[]; seq?: number }> = {
    mu: { cells: mu },
    pi: { cells: pi },
    rho: { cells: rho, seq },
    cur: { cells: cur },
    r: { cells: cur.map((p, j) => p / pi[j]) },
    tis: { cells: rho.map((v) => tisWeight(v)), seq: tisWeight(seq) },
    mask: { cells: rho.map((v) => maskWeight(v)), seq: seq <= MM_C ? seq : 0 },
  };
  const shownUpTo = new Set(INTRO.slice(0, step + 1).flat());
  return {
    sampler: refreshed ? 'w_k+2' : 'w_k',
    trainer: step >= 2 ? 'w_k+2' : 'w_k',
    rows: MM_ROWS.map(({ key }) => ({ key, shown: shownUpTo.has(key), fresh: INTRO[step].includes(key), ...values[key] })),
  };
}

/** 格子里的数：两位小数，被 mask 掉的写 0 */
export const mmFmt = (v: number): string => (v === 0 ? '0' : v.toFixed(2));

/** 几何：左边一列行名，6 个 token 一列一格，最右是整条回答（∏）那一列 */
export const MM = { W: 360, H: 212, LX: 2, X0: 62, CW: 38, PITCH: 42, SX: 318, Y0: 38, CH: 20, RP: 24, HY: 30, VY: 12 } as const;
export const mmX = (j: number): number => MM.X0 + j * MM.PITCH;
export const mmY = (i: number): number => MM.Y0 + i * MM.RP;
```

- [ ] **Step 4: 实现组件**

`src/components/viz/MismatchStepper.tsx`（新建）：

```tsx
import { MM, MM_ROWS, MM_STEP_COUNT, mmFmt, mmFrame, mmX, mmY, outOfRange } from '../../lib/mismatch';
import { Block } from './primitives/Block';
import { Board } from './primitives/Board';
import { Stepper, type StepDef } from './Stepper';

/** 5 步的标题和说明（顺序和 src/lib/mismatch.ts 的 mmFrame 一致） */
export const MM_STEPS: StepDef[] = [
  { title: 'sampler 用 w_k 生成', caption: '推理引擎（vLLM、SGLang 这类）用权重 w_k 采样出一条回答，同时返回每个 token 的概率 μ。' },
  { title: 'trainer 用同一个 w_k 重算', caption: '训练引擎（FSDP、Megatron 这类）在同一份权重上重算概率 π。kernel、归约顺序和精度不同，π 和 μ 对不上：多数 token 的 ρ = π/μ 接近 1，y4 的是 6。这是引擎的数值差。' },
  { title: 'trainer 已经更新到 w_k+2', caption: '一批回答分成几个 mini-batch 更新，或者异步生成时，trainer 已经走了两步：r = π′/π 是 PPO 的比值，叫 policy lag，由 clip 管。' },
  { title: '用 TIS 或 mask 修正 ρ', caption: 'TIS 把 ρ 截到 C = 5，y4 的权重从 6 变成 5；mask 把 ρ 落在 [0.5, 5] 之外的 token 置 0。整条回答的 ρ 是 6 个 ρ 之积 6.05，超过 5：序列级 TIS 截到 5，序列级 mask 丢掉整条回答。' },
  { title: 'lag 超过预算：刷新 sampler', caption: '把 w_k+2 同步给推理引擎，lag 归零，r 全是 1。引擎的数值差还在，y4 的 ρ 是 7，修正照样要做。' },
];

if (MM_STEPS.length !== MM_STEP_COUNT) throw new Error('MM_STEPS must match MM_STEP_COUNT');

const SEQ_ROWS = new Set(['rho', 'tis', 'mask']);

/** 第 step 步时这条回答的各行：μ、π、ρ、π′、r、TIS、mask；最右一列是整条回答（∏）的比值和权重 */
export function MismatchFigure({ step }: { step: number }) {
  const f = mmFrame(step);
  const rho = f.rows.find((r) => r.key === 'rho')!;
  const seqWarn = outOfRange(rho.seq!);
  return (
    <div className="mm" data-step={step}>
      <Board width={MM.W} height={MM.H} label={`训推不一致第 ${step + 1} 步：sampler 在 ${f.sampler}，trainer 在 ${f.trainer}`}>
        <text className="mm__ver" data-v="sampler" x={MM.LX} y={MM.VY}>
          {`sampler：${f.sampler}`}
        </text>
        <text className="mm__ver" data-v="trainer" x={MM.X0 + 3 * MM.PITCH} y={MM.VY}>
          {`trainer：${f.trainer}`}
        </text>
        {f.rows[0].cells.map((_, j) => (
          <text key={j} className="mm__head" x={mmX(j) + MM.CW / 2} y={MM.HY} textAnchor="middle">
            {`y${j + 1}`}
          </text>
        ))}
        <text className="mm__head" x={MM.SX + MM.CW / 2} y={MM.HY} textAnchor="middle">
          ∏
        </text>
        {f.rows.map((row, i) => {
          const hl = MM_ROWS[i].hl;
          return (
            <g key={row.key} className="mm__row" data-row={row.key} data-hl={hl}>
              <text className="mm__name" x={MM.LX} y={mmY(i) + MM.CH / 2} dominantBaseline="central">
                {MM_ROWS[i].label}
              </text>
              {row.cells.map((v, j) => {
                const warn = row.shown && SEQ_ROWS.has(row.key) && outOfRange(rho.cells[j]);
                const cls = ['mm__cell', warn && 'mm__cell--warn', !row.shown && 'mm__cell--empty'].filter(Boolean).join(' ');
                return (
                  <Block
                    key={j}
                    x={mmX(j)}
                    y={mmY(i)}
                    w={MM.CW}
                    h={MM.CH}
                    tone={row.fresh && !warn ? 'accent' : 'muted'}
                    dashed={!row.shown}
                    label={row.shown ? mmFmt(v) : undefined}
                    className={cls}
                  />
                );
              })}
            </g>
          );
        })}
        <g className="mm__seq" data-hl="seq">
          {f.rows.map((row, i) => {
            if (row.seq === undefined) return null;
            const warn = row.shown && seqWarn;
            const cls = ['mm__cell', `mm__seqcell mm__seqcell--${row.key}`, warn && 'mm__cell--warn', !row.shown && 'mm__cell--empty'].filter(Boolean).join(' ');
            return (
              <Block
                key={row.key}
                x={MM.SX}
                y={mmY(i)}
                w={MM.CW}
                h={MM.CH}
                tone={row.fresh && !warn ? 'accent' : 'muted'}
                dashed={!row.shown}
                label={row.shown ? mmFmt(row.seq) : undefined}
                className={cls}
              />
            );
          })}
        </g>
      </Board>
      <p className="mm__note">
        μ 是 sampler 采样时给的概率，π 是 trainer 在同一份权重上重算的概率，π′ 是 trainer 现在的权重给的概率。TIS = min(ρ, 5)；mask 把 ρ 落在 [0.5, 5] 之外的 token 置 0。∏ 一列是整条回答的比值和权重，序列级 mask 只设上限 5。概率是示意。
      </p>
    </div>
  );
}

/** train-inference-mismatch 页「图示」的分步动画：数值差和 policy lag 从哪来、怎么修 */
export default function MismatchStepper() {
  return (
    <Stepper label="训推不一致：sampler 和 trainer 给同一条回答的概率，从采样、重算、lag、修正到刷新" steps={MM_STEPS}>
      {(step) => <MismatchFigure step={step} />}
    </Stepper>
  );
}
```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/mismatch.test.tsx`
Expected：`Tests  9 passed (9)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css`，末尾追加（前面空一行）：

```css
/* ---------- MismatchStepper（train-inference-mismatch 的「图示」：sampler 和 trainer 给同一条回答的概率） ---------- */
.mm .viz-svg { max-width: 470px; margin-inline: auto; }
.viz-svg .mm__ver { font-size: 10px; fill: var(--text-2); }
.viz-svg .mm__head { font-size: 10px; fill: var(--text-2); }
.viz-svg .mm__name { font-size: 10px; fill: var(--text); }
.viz-svg .mm__cell .viz-block__label { font-size: 10px; }
.mm__cell--empty .viz-block__rect { fill: none; }
.mm__cell--warn .viz-block__rect { fill: var(--warn-bg); stroke: var(--warn-text); stroke-width: 1.5; }
.viz-svg .mm__cell--warn .viz-block__label { fill: var(--warn-text); font-weight: 600; }
.mm__cell .viz-block__rect { transition: fill 0.2s, stroke 0.2s; }
@media (prefers-reduced-motion: reduce) {
  .mm__cell .viz-block__rect { transition: none; }
}
.mm__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

警示色的格子用 `tone="muted"` 加 `mm__cell--warn`（Global Constraints「图」一条：`tone="accent"` 的字色规则会盖过自定义的字色）。字只用 `--warn-text`、`--text`、`--text-2`。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处改动（原文在文件里恰好出现一次），跑 `npx vitest run tests/unit/mismatch.test.tsx`，看完改回去（文件还没提交，不能用 `git checkout` 恢复，见 Global Constraints 的「Python」一条）：

1. TIS 截错了方向：在 `src/lib/mismatch.ts` 里把 `Math.min(rho, c)` 改成 `Math.max(rho, c)`。Expected：`Tests  2 failed | 7 passed (9)`（「step 4: TIS truncates y4 to C, the mask drops it; …」、「the weights: TIS keeps ρ = C, the mask keeps both ends of [0.5, C] and drops what is outside」）。
2. mask 丢掉了区间的下端：把 `rho >= low` 改成 `rho > low`。Expected：`Tests  1 failed | 8 passed (9)`（「the weights: …」）。
3. 刷新以后 trainer 还用旧的概率：把 `const pi = refreshed ? PI_NEW : PI;` 改成 `const pi = PI;`。Expected：`Tests  1 failed | 8 passed (9)`（「step 5: after the refresh the lag is gone but the engine gap is still there」）。
4. ∏ 一列不标警示色：在 `src/components/viz/MismatchStepper.tsx` 里把 `const warn = row.shown && seqWarn;` 改成 `const warn = false;`。Expected：`Tests  1 failed | 8 passed (9)`（「step 4: the out-of-range token is flagged in ρ, TIS and mask, and so is the whole response」）。

恢复后再跑一次，`Tests  9 passed (9)`。

- [ ] **Step 8: README**

`README.md`，「各知识点的图」那一组，在 `ClipHigherExplorer` 之后加一条（原文是 5c 写的 `ClipHigherExplorer` 那一行的结尾，见「依赖 5c 的原文」第 1 条）：

原文：

```markdown
`chx__` 一节。
```

改成：

```markdown
`chx__` 一节。
  - `MismatchStepper`（train-inference-mismatch，`client:visible`）：Stepper，一条 6 个 token 的回答在 5 步里的概率：sampler 采样、trainer 用同一份权重重算（ρ = π/μ）、trainer 已经更新（r = π′/π）、TIS 和 mask 修正、刷新 sampler；画图的是 `MismatchFigure`（`step`），最右一列是整条回答的比值和权重。数据在 `src/lib/mismatch.ts`。出界的格子用 `--warn-bg` 的底和 `--warn-text` 的字，样式在 `viz.css` 的 `mm__` 一节。
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  412 passed (412)`；pytest `209 passed`；`34 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`423 passed`、`11 skipped`（还没有页面用这张图）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/mismatch.ts src/components/viz/MismatchStepper.tsx tests/unit/mismatch.test.tsx src/styles/viz.css README.md
git commit -m "feat: MismatchStepper for where the sampler and the trainer disagree and how TIS and masking correct it"
```


---

### Task 2: train-inference-mismatch 知识点（TIS、MIS 的 PyTorch 解法 + 页面 + E2E），从 kl-estimators 和 grpo-variants 指过来

**推荐模型：** standard（内容完整，照抄；有解法、pytest、两个缩写、两页的指向和两边的 `related`）

**Files:**
- Create: `solutions/alignment-rl/train_inference_mismatch.py`、`solutions/alignment-rl/test_train_inference_mismatch.py`、`tests/e2e/train-inference-mismatch.spec.ts`、`src/content/topics/alignment-rl/train-inference-mismatch.mdx`
- Modify: `src/data/glossary.ts`（`TIS`、`MIS`）、`src/content/topics/alignment-rl/kl-estimators.mdx`（指向、`related`）、`src/content/topics/alignment-rl/grpo-variants.mdx`（指向、`related`）、`README.md`

**Interfaces:**
- Consumes：Task 1 的 `MismatchStepper`（`@/components/viz/MismatchStepper`，`client:visible`）；`Callout`；`AnnotatedCode`（`src="alignment-rl/train_inference_mismatch.py" region="main"`）；5c 的 `grpo_variants.dapo_loss(logp, old_logp, adv, mask, eps_low=0.2, eps_high=0.28)`（测试里做对照，见「依赖 5c 的原文」）。
- Produces：
  - `train_inference_mismatch.py`：`mismatch_log_ratio(logp_train, logp_infer, mask)`；`token_tis(log_rho, mask, c)`；`token_mask(log_rho, mask, low, high)`；`seq_weights(log_rho, c)`（返回序列级 TIS 和 MIS 两个 `(N,)` 张量）；`corrected_pg_loss(logp, logp_old, adv, weight, mask, eps=0.2)`。`logp*`、`mask` 是 `(N, T)`，`adv` 是 `(N,)`，`weight` 是 `(N, T)` 或 `(N, 1)`。行尾 `@hl:rho`、`@hl:tis`、`@hl:mask`、`@hl:seq`、`@hl:lag` 各一行。
  - 页面 `/alignment-rl/train-inference-mismatch/`，标题「训推不一致与修正」，章节是 直觉 / 图示 / 推导 / 手撕。
  - 5 道题：`mismatch-sources`（概念）、`mismatch-weights-calc`（计算）、`mismatch-compare`（对比）、`mismatch-fixes`（开放）、`mismatch-impl`（手撕）。
  - 论文 12 篇（两篇博客用 `url`）。`related: [grpo-variants, kl-estimators]`。
  - kl-estimators 变成 `[ppo-dpo-grpo, ppo-clip-gae, train-inference-mismatch]`，grpo-variants 变成 `[ppo-dpo-grpo, rlvr, loss-aggregation, entropy-collapse, train-inference-mismatch]`。
  - glossary：新的 `TIS`、`MIS`，topic train-inference-mismatch。Task 4 的 rl-scaling 页指向本页。

- [ ] **Step 1: 写失败的 pytest**

`solutions/alignment-rl/test_train_inference_mismatch.py`（新建）：

```python
import math

import pytest
import torch

from grpo_variants import dapo_loss
from train_inference_mismatch import corrected_pg_loss, mismatch_log_ratio, seq_weights, token_mask, token_tis

# 本页「图示」第 2 步：sampler 给的概率 μ，trainer 在同一份权重上重算的概率 π
MU = [0.62, 0.15, 0.88, 0.01, 0.47, 0.71]
PI = [0.63, 0.15, 0.88, 0.06, 0.46, 0.72]


def page_example():
    lt = torch.tensor([PI], dtype=torch.float64).log()
    li = torch.tensor([MU], dtype=torch.float64).log()
    return mismatch_log_ratio(lt, li, torch.ones(1, 6, dtype=torch.float64))


def test_the_page_example():
    # 本页「面试追问」的计算题：C = 5，mask 的区间是 [0.5, 5]
    m = torch.ones(1, 6, dtype=torch.float64)
    log_rho = page_example()
    rho = log_rho.exp()
    assert rho[0, 3].item() == pytest.approx(6.0)
    tis = token_tis(log_rho, m, c=5.0)
    msk = token_mask(log_rho, m, low=0.5, high=5.0)
    others = [0, 1, 2, 4, 5]
    assert tis[0, 3].item() == pytest.approx(5.0)
    assert msk[0, 3].item() == 0
    torch.testing.assert_close(tis[0, others], rho[0, others])
    torch.testing.assert_close(msk[0, others], rho[0, others])
    # 整条回答：6 个比值之积 6.05，超过 5；序列级 TIS 截到 5，序列级 mask 丢掉整条
    seq_tis, seq_mis = seq_weights(log_rho, c=5.0)
    assert rho.prod().item() == pytest.approx(6.0511, abs=1e-4)
    assert seq_tis.item() == pytest.approx(5.0)
    assert seq_mis.item() == 0
    # C = 7 时整条回答留下，权重就是 6.05
    assert seq_weights(log_rho, c=7.0)[1].item() == pytest.approx(6.0511, abs=1e-4)


def test_both_ends_of_the_range_are_kept():
    m = torch.ones(1, 4)
    log_rho = torch.tensor([[math.log(5.0), math.log(0.5), math.log(5.01), math.log(0.49)]])
    torch.testing.assert_close(token_tis(log_rho, m, c=5.0), torch.tensor([[5.0, 0.5, 5.0, 0.49]]))
    torch.testing.assert_close(token_mask(log_rho, m, low=0.5, high=5.0), torch.tensor([[5.0, 0.5, 0.0, 0.0]]))
    # TIS 只有上限：比值很小的 token 原样保留
    assert token_tis(torch.tensor([[math.log(0.01)]]), torch.ones(1, 1), c=5.0).item() == pytest.approx(0.01)


def test_padding_gets_no_weight_and_does_not_enter_the_sequence_ratio():
    lt = torch.tensor([PI + [-0.1, 5.0]]).log_softmax(-1)  # padding 位置上随便什么数
    li = torch.tensor([MU + [-30.0, 2.0]]).log_softmax(-1)
    mask = torch.tensor([[1.0] * 6 + [0.0, 0.0]])
    log_rho = mismatch_log_ratio(lt, li, mask)
    assert (log_rho[0, 6:] == 0).all()
    assert (token_tis(log_rho, mask, c=5.0)[0, 6:] == 0).all()
    assert (token_mask(log_rho, mask, low=0.5, high=5.0)[0, 6:] == 0).all()
    # 序列比值只看前 6 个 token
    rho_seq = (lt[0, :6] - li[0, :6]).exp().prod()
    assert seq_weights(log_rho, c=100.0)[0].item() == pytest.approx(rho_seq.item(), rel=1e-5)


def test_the_weights_carry_no_gradient_and_scale_each_token_s_gradient():
    g = torch.Generator().manual_seed(0)
    lt = torch.randn(3, 5, generator=g).requires_grad_()
    li = lt.detach() + 0.3 * torch.randn(3, 5, generator=g)
    mask = torch.ones(3, 5)
    mask[0, 3:] = 0
    log_rho = mismatch_log_ratio(lt, li, mask)
    w = token_tis(log_rho, mask, c=1.2)
    assert not log_rho.requires_grad and not w.requires_grad
    logp = (lt.detach() + 0.1 * torch.randn(3, 5, generator=g)).requires_grad_()
    old, adv = lt.detach(), torch.tensor([1.0, -0.5, 2.0])
    (g_w,) = torch.autograd.grad(corrected_pg_loss(logp, old, adv, w, mask), logp)
    (g_1,) = torch.autograd.grad(corrected_pg_loss(logp, old, adv, torch.ones(3, 5), mask), logp)
    torch.testing.assert_close(g_w, w * g_1)


def test_exact_importance_weights_are_unbiased_and_truncation_loses_the_leak():
    # 一个 token 位置上的完整分布：μ 是 sampler 的，π 是 trainer 的；按 μ 取期望，精确求和，不抽样
    mu = torch.tensor([0.5, 0.3, 0.15, 0.05], dtype=torch.float64)
    pi = torch.tensor([0.4, 0.3, 0.1, 0.2], dtype=torch.float64)
    f = torch.tensor([1.0, -2.0, 3.0, 0.5], dtype=torch.float64)
    log_rho = (pi.log() - mu.log()).unsqueeze(0)
    ones = torch.ones_like(log_rho)
    exact = log_rho.exp()[0]
    assert (mu * exact * f).sum().item() == pytest.approx((pi * f).sum().item())
    # 截到 C 以后，权重的期望少了 leak：trainer 在 C·μ 之上的那部分概率
    c = 2.0
    leak = (pi - c * mu).clamp(min=0).sum()
    assert leak.item() == pytest.approx(0.1)
    assert (mu * token_tis(log_rho, ones, c)[0]).sum().item() == pytest.approx(1 - leak.item())
    # mask 丢掉出界的 token：权重的期望就是 π 在区间里的概率
    assert (mu * token_mask(log_rho, ones, 0.5, c)[0]).sum().item() == pytest.approx(0.8)


def test_the_sequence_ratio_drifts_away_from_one_as_the_response_gets_longer():
    g = torch.Generator().manual_seed(1)
    sigma = 0.05
    # 每个 token 的 log ρ 只有 ±0.05 的偏差：10 个 token 时几乎没有回答出 [0.5, 2]，1000 个 token 时约 2/3 出界
    for T, lo, hi in [(10, 0.0, 0.01), (1000, 0.6, 0.72)]:
        log_rho = sigma * torch.randn(4000, T, generator=g, dtype=torch.float64)
        seq_tis, _ = seq_weights(log_rho, c=1e9)
        # log ρ_seq 是 T 个独立小偏差之和，标准差约为 σ√T
        assert seq_tis.log().std().item() == pytest.approx(sigma * math.sqrt(T), rel=0.05)
        far = ((seq_tis > 2) | (seq_tis < 0.5)).double().mean().item()
        assert lo <= far <= hi, (T, far)


def test_with_unit_weights_the_loss_is_the_token_mean_ppo_objective():
    g = torch.Generator().manual_seed(2)
    logp = torch.randn(4, 6, generator=g).requires_grad_()
    old = logp.detach() + 0.2 * torch.randn(4, 6, generator=g)
    adv, mask = torch.tensor([1.0, -1.0, 0.5, 2.0]), torch.ones(4, 6)
    mask[1, 4:] = 0
    torch.testing.assert_close(corrected_pg_loss(logp, old, adv, torch.ones(4, 1), mask), dapo_loss(logp, old, adv, mask, eps_low=0.2, eps_high=0.2))
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py`
Expected：`test_train_inference_mismatch.py` 收集失败，`ModuleNotFoundError: No module named 'train_inference_mismatch'`。

- [ ] **Step 3: 实现**

`solutions/alignment-rl/train_inference_mismatch.py`（新建）：

```python
"""训推不一致的修正（PyTorch）：训推比值、token 级和序列级的 TIS 与 mask 权重，以及把权重乘进 PPO 式的 loss。"""

import torch


# @region:main
def mismatch_log_ratio(logp_train, logp_infer, mask):
    # logp_train: (N, T) trainer 在采样时的权重上重算的 log-prob；logp_infer: (N, T) 推理引擎采样时返回的 log-prob
    # @step:1 训推比值 ρ_t = π_train(y_t) / π_infer(y_t)：在 log 空间相减，padding 记成 0（ρ = 1）
    # ⚠️ 这个比值只当权重用，要 detach：梯度只从 loss 里的 log π_θ 走
    return ((logp_train - logp_infer) * mask).detach()  # @hl:rho


def token_tis(log_rho, mask, c):
    # @step:2 token 级 TIS：每个 token 的权重截到 C，比值再大也只乘上 C
    return log_rho.exp().clamp(max=c) * mask  # @hl:tis


def token_mask(log_rho, mask, low, high):
    # @step:3 token 级 mask：比值落在 [low, high] 之外的 token 权重置 0，这一步不产生梯度
    rho = log_rho.exp()
    keep = (rho >= low) & (rho <= high)
    # 💡 TIS 把出界的 token 截到 C 以后照样更新，mask 直接丢掉；IcePop 用的区间是 [0.5, 5]
    return rho * keep * mask  # @hl:mask


def seq_weights(log_rho, c):
    # @step:4 序列级：整条回答的比值是各 token 比值之积，在 log 空间求和（padding 的 log ρ 已经是 0）
    rho_seq = log_rho.sum(-1).exp()  # @hl:seq
    # ⚠️ 几千个 token 连乘，比值很容易离 1 很远、方差很大：只截到 C（TIS），或者超过 C 就整条丢掉（mask）
    return rho_seq.clamp(max=c), rho_seq * (rho_seq <= c)


def corrected_pg_loss(logp, logp_old, adv, weight, mask, eps=0.2):
    # logp: (N, T) 当前策略的 log-prob（要梯度）；logp_old: trainer 在采样时的权重上的 log-prob；adv: (N,)
    # weight: (N, T) 的 token 级权重，或 (N, 1) 的序列级权重
    # @step:5 policy lag 交给 PPO 的比值 r_t 和 clip，训推的权重乘在外面
    r = torch.exp(logp - logp_old)  # @hl:lag
    a = adv.unsqueeze(-1)
    obj = torch.min(r * a, r.clamp(1 - eps, 1 + eps) * a)
    # 💡 weight 全是 1 时就是不修正、按 token 平均的 PPO 目标
    return -(weight * obj * mask).sum() / mask.sum()
# @endregion
```

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm run test:py`
Expected：`216 passed`（新的 7 个）。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处改动（原文在文件里恰好出现一次，都在 `solutions/alignment-rl/train_inference_mismatch.py`），跑 `npm run test:py`，看完改回去（文件还没提交，不能用 `git checkout` 恢复）：

1. 训推比值没有 detach：把 `return ((logp_train - logp_infer) * mask).detach()  # @hl:rho` 改成 `return (logp_train - logp_infer) * mask  # @hl:rho`。Expected：`1 failed, 215 passed`（`test_the_weights_carry_no_gradient_and_scale_each_token_s_gradient`）。
2. padding 没有 mask：把同一行改成 `return (logp_train - logp_infer).detach()  # @hl:rho`。Expected：`1 failed, 215 passed`（`test_padding_gets_no_weight_and_does_not_enter_the_sequence_ratio`）。
3. TIS 截错了方向：把 `clamp(max=c) * mask  # @hl:tis` 改成 `clamp(min=c) * mask  # @hl:tis`。Expected：`3 failed, 213 passed`（`test_the_page_example`、`test_both_ends_of_the_range_are_kept`、`test_exact_importance_weights_are_unbiased_and_truncation_loses_the_leak`）。
4. mask 丢掉了区间的两端：把 `keep = (rho >= low) & (rho <= high)` 改成 `keep = (rho > low) & (rho < high)`。Expected：`1 failed, 215 passed`（`test_both_ends_of_the_range_are_kept`）。
5. mask 忘了下界：把同一行改成 `keep = rho <= high`。Expected：`1 failed, 215 passed`（`test_both_ends_of_the_range_are_kept`）。
6. 序列比值用了平均：把 `rho_seq = log_rho.sum(-1).exp()  # @hl:seq` 改成 `rho_seq = log_rho.mean(-1).exp()  # @hl:seq`。Expected：`3 failed, 213 passed`（`test_the_page_example`、`test_padding_gets_no_weight_and_does_not_enter_the_sequence_ratio`、`test_the_sequence_ratio_drifts_away_from_one_as_the_response_gets_longer`）。
7. 权重没乘进 loss：把 `return -(weight * obj * mask).sum() / mask.sum()` 改成 `return -(obj * mask).sum() / mask.sum()`。Expected：`1 failed, 215 passed`（`test_the_weights_carry_no_gradient_and_scale_each_token_s_gradient`）。

恢复后再跑一次，`216 passed`。

- [ ] **Step 6: 写失败的 E2E**

`tests/e2e/train-inference-mismatch.spec.ts`（新建）：

```ts
import { expect, test } from '@playwright/test';
import { expectFiguresFit, hydrate, point } from './viz-helpers';

const URL = 'alignment-rl/train-inference-mismatch/';
const CODE = 'figure.ac';

test('the stepper goes from sampling to the refresh: the lag disappears, the engine gap stays', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-stepper');
  const count = fig.locator('.viz-stepper__count');
  const prev = fig.getByRole('button', { name: '← 上一步' });
  const next = fig.getByRole('button', { name: '下一步 →' });
  const cells = (row: string) => fig.locator(`.mm__row[data-row="${row}"] .viz-block__label`);
  const seq = (row: string) => fig.locator(`.mm__seqcell--${row} .viz-block__label`);
  const ver = (who: string) => fig.locator(`.mm__ver[data-v="${who}"]`);

  await expect(count).toHaveText('1 / 5');
  await expect(prev).toHaveAttribute('aria-disabled', 'true');
  await expect(cells('mu')).toHaveText(['0.62', '0.15', '0.88', '0.01', '0.47', '0.71']);
  await expect(cells('rho')).toHaveCount(0);

  await next.click();
  await expect(fig.locator('.viz-stepper__title')).toHaveText('trainer 用同一个 w_k 重算');
  await expect(cells('rho')).toHaveText(['1.02', '1.00', '1.00', '6.00', '0.98', '1.01']);
  await expect(seq('rho')).toHaveText('6.05');

  await next.click();
  await expect(ver('trainer')).toHaveText('trainer：w_k+2');
  await expect(cells('r')).toHaveText(['1.05', '0.87', '1.02', '1.17', '0.87', '1.04']);

  await next.click();
  await expect(cells('tis')).toHaveText(['1.02', '1.00', '1.00', '5.00', '0.98', '1.01']);
  await expect(cells('mask')).toHaveText(['1.02', '1.00', '1.00', '0', '0.98', '1.01']);
  await expect(seq('tis')).toHaveText('5.00');
  await expect(seq('mask')).toHaveText('0');
  await expect(fig.locator('.mm__cell--warn')).toHaveCount(6);

  await next.click();
  await expect(count).toHaveText('5 / 5');
  await expect(ver('sampler')).toHaveText('sampler：w_k+2');
  await expect(cells('r')).toHaveText(Array(6).fill('1.00'));
  await expect(cells('rho').nth(3)).toHaveText('7.00');
  await expect(next).toHaveAttribute('aria-disabled', 'true');
  await next.click({ force: true });
  await expect(count).toHaveText('5 / 5');

  // 焦点在图里时 ← 回到上一步
  await prev.focus();
  await page.keyboard.press('ArrowLeft');
  await expect(count).toHaveText('4 / 5');
  expect(errors).toEqual([]);
});

test('each linked line of the code lights up its row or the sequence column', async ({ page }, info) => {
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-stepper');
  const code = page.locator(CODE);
  for (const k of ['rho', 'lag', 'tis', 'mask', 'seq']) {
    const line = code.locator(`.ac__ln[data-hl="${k}"]`);
    await expect(line, k).toHaveCount(1);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), info.project.name === 'mobile');
    await expect(fig.locator(`[data-hl="${k}"][data-hl-on]`), k).toHaveCount(1);
    // 图里的一行（或 ∏ 一列）+ 代码行
    await expect(page.locator('[data-hl-on]'), k).toHaveCount(2);
  }
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/alignment-rl/train_inference_mismatch.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def mismatch_log_ratio(logp_train, logp_infer, mask):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6);
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(2);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
});

test('the KL estimators and GRPO variants pages point here', async ({ page }) => {
  await page.goto('alignment-rl/kl-estimators/');
  await expect(page.locator('#interview .qi[data-qid="kl-placement"]')).toContainText('「训推不一致与修正」那一页');
  await page.goto('alignment-rl/grpo-variants/');
  await expect(page.locator('#interview .qi[data-qid="grpo-gspo-cispo"]')).toContainText('「训推不一致与修正」那一页');
});

test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});
```

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/train-inference-mismatch.spec.ts`
Expected：`34 page(s) built`；`10 failed`（页面还不存在，5 个测试在两个项目上都失败）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 7: 写页面**

`src/content/topics/alignment-rl/train-inference-mismatch.mdx`（新建）：

````mdx
---
title: 训推不一致与修正
module: alignment-rl
order: 12
summary: RL 的回答由推理引擎生成，梯度由训练引擎计算，两边给同一个 token 的概率并不相同。一部分是引擎的数值差（kernel、精度、MoE 的路由），一部分是 policy lag（trainer 已经更新过）。重要性权重（TIS 截断、MIS mask，分 token 级和序列级）修正数值差，PPO 的 clip 和刷新 sampler 管 lag；也可以从源头减小不一致，例如回放路由（R3）、改用 FP16
keyPoints:
  - 推理引擎采样、训练引擎算梯度，同一份权重下两边给同一个 token 的概率也不同：kernel 和归约顺序、batch 不变性、精度、MoE 的路由都会造成数值差；2605.14220 在一个零不一致的诊断设置里发现，小的 token 级数值差本身就能让训练崩溃
  - 2512.01374 把 token 级的重要性权重拆成两项之积：训推的数值差和 policy lag；只有两项都接近 1 时，token 级目标才是序列级目标的一阶近似
  - TIS 把训推比值截到 $C$，MIS 把比值出界的 token 或整条回答 mask 掉；2510.26788 在 BF16 下的测试里，token 级 TIS 仍然崩溃，序列级 MIS 稳定但收敛慢
  - R3（2510.11370）训练时回放推理时的 MoE 路由，在 `Qwen3-30B-A3B` 上把训推 KL 从 $1.5\times10^{-3}$ 降到 $7.5\times10^{-4}$；2512.01374 指出回放路由会改变要优化的目标策略，引入偏差
  - 2610.40945 和 2612.02058 都把不一致分成两种：policy lag 刷新 sampler 就能消掉，引擎的数值差刷新多少次都还在；2612.02058 证明，权重有上界的估计量都有一个由 leak 决定的偏差下限
stats:
  - { value: "1.5 → 0.75", label: "R3 前后 MoE 模型的训推 KL（×10⁻³，dense 模型是 0.64，2510.11370）" }
  - { value: "6 / 6.05", label: "本页「图示」里 y4 的训推比值和整条回答的比值，C = 5 时都要截断或丢掉" }
  - { value: "95% / 99%", label: "BF16 加序列级 MIS 和 FP16 在同一个测试里的最高训练准确率（2510.26788）" }
questions:
  - id: mismatch-sources
    type: 概念
    q: 什么是训推不一致？它从哪来，为什么 MoE 模型更严重？会造成什么后果？
    a: |
      RL 训练时，回答由推理引擎（vLLM、SGLang 这类）采样，梯度由训练引擎（FSDP、Megatron 这类）计算。即使两边加载的是同一份权重，给同一个 token 的概率也不相同。采样分布是推理引擎的 $\mu$，梯度却按训练引擎的 $\pi$ 来算，所以「on-policy」训练其实也是 off-policy 的。

      **来源。**

      - **kernel 和归约顺序**：两边为了速度用不同的计算 kernel；浮点加法不满足结合律，求和顺序一变，结果就变（2510.11370）。
      - **batch 不变性**：推理端为了吞吐通常不用 batch 不变的 kernel，同一个输入放在不同的 batch 里，结果也不同（2512.01374 引 Thinking Machines Lab 2025 的博客）。
      - **精度**：BF16 只有 7 位尾数，误差比 FP16（10 位）大（2510.26788）；推理端用 FP8、训练端用 BF16 时差得更多，2512.01374 把这个组合当作压力测试。
      - **MoE 的路由**：router 取 Top-K，很小的数值差就能换掉选中的专家，整条计算路径都变了。2510.11370 估计 `Qwen3-30B-A3B` 的训推 KL 约为 $1.5\times10^{-3}$，dense 的 `Qwen3-8B` 是 $6.4\times10^{-4}$；训推比值超过 2 的 token，MoE 模型比 dense 模型多一个数量级。

      另一种不一致是 **policy lag**：一批回答分成几个 mini-batch 更新，或者异步生成时，trainer 已经更新过，采样时的权重落后了。2512.01374 把 token 级的权重拆成两项之积：

      $$\frac{\pi_\theta(y_t)}{\mu_{\theta_\text{old}}(y_t)} = \underbrace{\frac{\pi_{\theta_\text{old}}(y_t)}{\mu_{\theta_\text{old}}(y_t)}}_{\text{训推的数值差}} \times \underbrace{\frac{\pi_\theta(y_t)}{\pi_{\theta_\text{old}}(y_t)}}_{\text{policy lag}}$$

      **后果。** 2512.01374 的推导是：token 级的目标只在这两项都接近 1 时，才是序列级目标的一阶近似。它在一个 30B 的 MoE 模型上（FP8 推理、BF16 训练）做 on-policy 实验，去掉训推的重要性权重修正，训练很快崩溃，熵骤降。2605.14220 在一个零不一致的诊断设置（VeXact）里把训推不一致单独分离出来，发现很小的 token 级数值差本身就能让训练崩溃。2510.26788 观察到，最后崩溃的训练在崩溃之前训推不一致都在变大，可以当作预警信号。
  - id: mismatch-weights-calc
    type: 计算
    q: 一条 6 个 token 的回答，推理引擎给的概率是 $\mu = (0.62, 0.15, 0.88, 0.01, 0.47, 0.71)$，训练引擎在同一份权重上重算出 $\pi = (0.63, 0.15, 0.88, 0.06, 0.46, 0.72)$。取 $C = 5$，mask 的区间取 $[0.5, 5]$，算 token 级和序列级的 TIS、mask 权重。
    a: |
      **token 级比值** $\rho_t = \pi_t/\mu_t$：$(1.02, 1.00, 1.00, 6.00, 0.98, 1.01)$。第 4 个 token 推理端给的概率只有 0.01，训练端给了 0.06。

      - **TIS**：$\min(\rho_t, 5)$，只有第 4 个变了，$6 \to 5$。其余 5 个 token 不受影响。
      - **mask**：$\rho_4 = 6$ 不在 $[0.5, 5]$ 里，第 4 个 token 的权重置 0，这一步不产生梯度；其余照用 $\rho_t$。

      **序列级比值** 是 6 个比值之积：$\rho = 1.0161 \times 1 \times 1 \times 6 \times 0.9787 \times 1.0141 \approx 6.05$。

      - **序列级 TIS**：$\min(6.05, 5) = 5$，整条回答的 6 个 token 都乘上同一个权重 5。
      - **序列级 MIS**：$6.05 > 5$，整条回答都丢掉；取 $C = 7$ 时整条回答留下，权重是 6.05。

      对比：token 级的修正只动出界的那一个 token；序列级的修正让一个出界的 token 决定整条回答的命运。截断或 mask 都会带来偏差：TIS 把 6 截成 5，估计偏小；mask 直接少了这个 token 的贡献。本页「手撕」一节的测试锁定了这些数。
  - id: mismatch-compare
    type: 对比
    q: 对照本页「图示」一节，引擎的数值差和 policy lag 有什么不同？token 级和序列级的修正有什么不同？
    a: |
      **数值差和 lag。**

      - 第 2 步：权重没有变，trainer 重算出的 $\pi$ 和 sampler 的 $\mu$ 已经对不上，比值 $\rho = \pi/\mu$ 多数接近 1，$y_4$ 是 6。这是引擎的数值差。
      - 第 3 步：trainer 更新到 $w_{k+2}$，又多了一个比值 $r = \pi'/\pi$，这是 policy lag，也就是 PPO 的比值，由 clip 管。
      - 第 5 步：把新权重同步给 sampler，$r$ 全部回到 1，lag 消失了；但 $\rho$ 还在，$y_4$ 是 7。刷新只能消掉 lag，消不掉引擎的数值差；数值差要靠重要性权重修正，或者从源头减小。

      **token 级和序列级。**

      - 第 4 步的 token 列：TIS 把 $y_4$ 的权重从 6 截到 5，这个 token 照样更新；mask 把它置 0，其余 5 个 token 不受影响。
      - 最右边的 ∏ 一列：整条回答的比值是 6 个比值之积 6.05。序列级 TIS 给整条回答同一个权重 5；序列级 mask 因为超过 5，把整条回答丢掉，包括另外 5 个没出问题的 token。

      序列级的比值才是对整条回答的正确修正，但它是几千个 token 的连乘，回答越长越容易离 1 很远、方差越大（本页「手撕」一节的测试量了这一点）；token 级的方差小，但只是近似。这就是本页「推导」一节说的偏差和方差的权衡。
  - id: mismatch-fixes
    type: 开放
    q: 训推不一致有哪些修法？各有什么代价？什么时候该刷新 sampler，什么时候该重新加权？
    a: |
      **一、重要性权重。**

      - **TIS**（Yao et al. 2025 的博客；2510.26788 把截断的做法也追溯到 2018 年的 `IMPALA`）：token 级权重截到 $C$，乘在 PPO 目标外面。方差小，有偏。2510.26788 在 BF16 下用 `DeepSeek-R1-Distill-Qwen-1.5B` 做测试，token 级 TIS 只是推迟了崩溃，在 VeRL 和 Oat 里分别到 82% 和 88% 的训练准确率以后崩溃。2512.01374 也给 token 级权重加了 TIS（阈值 5）。
      - **MIS**：比值出界就 mask 掉，不再截断后继续更新。IcePop（2510.18855）在 token 级做，区间 $[0.5, 5]$，两边都 mask；Ring-1T 的报告说，在 `Ring-mini-2.0`（总参数 16.8B、激活 0.75B）上它的 AIME 2025 成绩一直高于 TIS。序列级的版本来自 Liu et al. 2025 的博客：2510.26788 的测试里它是 BF16 下唯一不崩溃的修正，但序列比值方差大、收敛慢，最高训练准确率 95%（FP16 是 99%），AIME 2024 34%（FP16 是 39%）。
      - **随置信度变化的上限**：2609.32444（`CIS`）发现不一致可以写成 log-odds 上的一个加性位移，它的分布基本不随 token 的置信度变化；对大的正位移用一个常数阈值截断，换算回概率比，就是一个随置信度升高而收紧的上限。在 3 个 MoE 模型、5 个数学 benchmark 上平均分最高；它在低置信 token 上的截断偏差比 TIS 小，把小权重往上抬反而会降低准确率。

      **二、从源头减小不一致。**

      - **R3**（2510.11370）：记录推理时每层选中的专家，训练时照着这个 mask 选专家，softmax 仍然用训练端的 logits，保留梯度。`Qwen3-30B-A3B` 的训推 KL 从 $1.5\times10^{-3}$ 降到 $7.5\times10^{-4}$，接近 dense 模型；比值大的 token 少了 10 倍；训练慢 3.45%。
      - **R3 的代价**：2512.01374 指出，回放路由让 trainer 优化的已经不是原来的策略，引入了偏差；on-policy 时 R3 没有带来提升。off-policy（一批回答分几个 mini-batch 更新）时，Routing Replay 和 clip 都是稳定训练必需的：off-policy 程度小时只回放训练端路由的 R2 更好，程度大时 R3 更好。2610.21682（`RDC`）认为 R3 丢掉了「训练端选了、推理端没选」的专家的梯度贡献，改为按两边路由的分歧在序列级丢掉分歧大的回答；异步训练中和 TIS 一起用，AIME 2024/2025 的平均峰值比只用 TIS 高 5.5 分，比 R3 高 4.5 分。
      - **改用 FP16**（2510.26788）：训练和推理都用 FP16，不一致小得多，序列比值也集中得多，不加修正的策略梯度就能稳定训练。代价是 FP16 只有 5 位指数，数值范围小，容易上溢和下溢。只提高推理精度（FP32 推理、BF16 训练）也能稳定，但推理慢了近 3 倍。
      - **batch 不变的 kernel**：让推理结果不随 batch 变化，代价是吞吐。

      **三、刷新还是重新加权。** 2610.40945（`DLC`）和 2612.02058（`GRACE`）各自得出同样的拆分：

      - 引擎的数值差在训练中大致恒定，带来近似固定的偏差；`DLC` 在每个前缀处中心化 score 去掉它的主要部分。
      - policy lag 由 trainer 自己的更新产生，留下的偏差进入下一次更新，使下一次的 lag 更大，形成反馈环；重要性加权只在 lag 比值集中时有效。`DLC` 在 `Qwen3-1.7B` 上发现，比值的有效样本量降到一半以下的那一步，重要性加权就失效了，于是在这时重新同步 sampler。
      - `GRACE` 证明任何权重有上界的估计量都有一个偏差下限，由 leak（trainer 在权重上限之上的概率质量）决定；它用推理引擎已经返回的 top-K logprob 在线区分两种不一致，lag 超出预算才刷新。在 9 种设置下（过时的 sampler、量化 rollout、异步的 FP8 和 `NVFP4` rollout，Qwen3 最大 8B）准确率都最高，过时的 sampler 下用少 7–9 倍的刷新次数达到 on-policy 的效果。

      低精度 rollout 是最极端的情形：2607.26515 发现 4 位浮点 RL 的退化主要来自 rollout 的激活量化，只把训练端恢复成高精度，结果比全用 4 位还差：两边不一致比量化误差本身更伤。

      回答时讲清：先分清是哪一种不一致；lag 用 clip 和刷新管，数值差用权重修正或从源头减小；每种修正都在偏差、方差和成本之间取舍。异步 RL 的系统设计不在本页展开。
  - id: mismatch-impl
    type: 手撕
    q: 实现训推比值、token 级和序列级的 TIS 与 mask 权重，并把权重乘进 PPO 式的 loss。哪些地方容易写错？
    a: |
      完整代码和测试见本页「手撕」一节。核心几行：

      ```python
      log_rho = ((logp_train - logp_infer) * mask).detach()
      w_tis = log_rho.exp().clamp(max=c) * mask
      w_mask = rho * ((rho >= low) & (rho <= high)) * mask
      rho_seq = log_rho.sum(-1).exp()
      loss = -(w * torch.min(r * a, r.clamp(1 - eps, 1 + eps) * a) * mask).sum() / mask.sum()
      ```

      容易写错的地方：

      1. **在 log 空间相减**：序列级尤其要先对 log 比值求和再取指数，直接连乘概率会下溢。
      2. **权重要 detach**：它是对采样分布的修正，不是要优化的量；不 detach 的话，梯度会流进 trainer 重算的 logprob。
      3. **padding 的 log 比值记成 0**：否则 padding 上的随便什么数会进到序列比值里。
      4. **区间的两端算在里面**：比值正好等于 $C$ 时，TIS 和 mask 都保留它。TIS 只有上限，mask 两边都有。
      5. **序列级是求和，不是平均**：按长度平均得到的是 GSPO 的几何平均，那是另一种比值。
      6. **训推比值用 trainer 在采样时的权重上的 logprob**：policy lag 交给 PPO 的比值 $r_t$ 和 clip，两者分开乘。
      7. **怎么测**：在一个完整的离散分布上精确求期望，不截断时加权平均等于 $\pi$ 下的期望（无偏）；截到 $C$ 以后，权重的期望正好少了 leak。
related: [grpo-variants, kl-estimators]
papers:
  - { title: "Your Efficient RL Framework Secretly Brings You Off-Policy RL Training", url: "https://fengyao.notion.site/off-policy-rl", year: 2025 }
  - { title: "When Speed Kills Stability: Demystifying RL Collapse from the Training-Inference Mismatch", url: "https://richardli.xyz/rl-collapse", year: 2025 }
  - { title: "Stabilizing MoE Reinforcement Learning by Aligning Training and Inference Routers", arxiv: "2510.11370", year: 2025 }
  - { title: "Every Step Evolves: Scaling Reinforcement Learning for Trillion-Scale Thinking Model", arxiv: "2510.18855", year: 2025 }
  - { title: "Defeating the Training-Inference Mismatch via FP16", arxiv: "2510.26788", year: 2025 }
  - { title: "Stabilizing Reinforcement Learning with LLMs: Formulation and Practices", arxiv: "2512.01374", year: 2025 }
  - { title: "Diagnosing Training Inference Mismatch in LLM Reinforcement Learning via a Zero-Mismatch Reference", arxiv: "2605.14220", year: 2026 }
  - { title: "HiFloat4 Format for End-To-End Reinforcement Learning Post-Training of Large Language Models", arxiv: "2607.26515", year: 2026 }
  - { title: "Rethinking Training-Inference Mismatch in LLM Reinforcement Learning: Where It Arises and How to Correct It", arxiv: "2609.32444", year: 2026 }
  - { title: "Router Drift Control: Mitigating Off-Policy Degradation in Mixture-of-Experts Reinforcement Learning", arxiv: "2610.21682", year: 2026 }
  - { title: "On the Origin and Evolution of Training-Inference Mismatch in LLM Reinforcement Learning", arxiv: "2610.40945", year: 2026 }
  - { title: "Refresh or Reweight? Two Kinds of Training-Inference Mismatch in LLM Reinforcement Learning", arxiv: "2612.02058", year: 2026 }
reviewed: false
updated: 2026-12-16
---
import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import MismatchStepper from '@/components/viz/MismatchStepper';

## 直觉

RL 训练一个大模型时，生成回答和计算梯度通常由两套系统完成：推理引擎负责快速采样，训练引擎负责反向传播。两套系统用的 kernel、并行方式和精度都不同，于是同一份权重、同一条回答，两边算出的 token 概率并不完全一样。

这本来只是很小的数值误差，但 RL 的梯度要用到「这条回答是从哪个分布采出来的」。采样分布是推理引擎的 $\mu$，梯度假设样本来自训练引擎的 $\pi$，两者不一致，训练其实一直是 off-policy 的。再加上 trainer 往往已经比 sampler 多更新了几步，两种偏差叠在一起。

<mark>训推不一致有两种：引擎的数值差刷新权重也去不掉，要靠重要性权重修正或从源头减小；policy lag 是自己更新出来的，靠 clip 和刷新 sampler 管。</mark>

## 图示

<MismatchStepper client:visible />

一条 6 个 token 的回答，从采样到刷新分 5 步。行依次是 sampler 给的概率 $\mu$、trainer 在同一份权重上重算的 $\pi$、训推比值 $\rho = \pi/\mu$、trainer 现在的 $\pi'$、lag 比值 $r = \pi'/\pi$，以及两种修正后的权重；最右一列 ∏ 是整条回答的比值和权重。出界的格子用警示色标出。

- 第 2 步：权重相同，$y_4$ 的 $\rho$ 已经是 6；
- 第 4 步：TIS 把它截到 5，mask 把它丢掉；整条回答的比值 6.05 超过 5，序列级 mask 丢掉整条回答；
- 第 5 步：刷新以后 $r$ 全是 1，$\rho$ 还在。

## 推导

**从序列级目标到 token 级目标**（2512.01374）。要最大化的是序列级的期望奖励。回答从推理引擎的 $\mu_{\theta_\text{old}}$ 采样，用重要性采样改写：

$$
\mathcal J(\theta) = \mathbb E_{y\sim\mu_{\theta_\text{old}}}\Big[\frac{\pi_\theta(y)}{\mu_{\theta_\text{old}}(y)}\,R(y)\Big]
$$

序列概率的比值数值范围大、方差高，不能直接用。记 token 级比值 $\frac{\pi_\theta(y_t)}{\mu_{\theta_\text{old}}(y_t)} = 1 + \delta_t$，$\delta_t$ 很小时 $\prod_t(1+\delta_t) \approx 1 + \sum_t\delta_t$，于是序列级目标的梯度约等于

$$
\nabla_\theta\,\mathbb E_{y\sim\mu_{\theta_\text{old}}}\Big[\sum_t \frac{\pi_\theta(y_t)}{\mu_{\theta_\text{old}}(y_t)}\,R(y)\Big]
$$

这就是带 token 级权重的策略梯度。一阶近似成立的条件是每个 $\delta_t$ 都小，也就是训推的数值差和 policy lag 都小。按回答长度做归一化会破坏这个近似；2512.01374 的实验里，加了长度归一化训练仍然稳定，但成绩变差。

**把权重乘进 PPO 的目标**（2510.26788 的式 9）。TIS 的写法是把训推比值截断以后，乘在 PPO 的 clip 目标外面：

$$
\nabla_\theta \mathcal J = \mathbb E_{y\sim\mu}\Big[\sum_t \min(\rho_t, C)\,\nabla_\theta\min\big(r_t A_t,\ \text{clip}(r_t, 1-\varepsilon, 1+\varepsilon)A_t\big)\Big],\qquad \rho_t = \frac{\pi_\text{train}(y_t\mid\theta_\text{old})}{\pi_\text{infer}(y_t\mid\theta_\text{old})}
$$

$\rho_t$ 只管数值差，$r_t = \pi_\theta/\pi_\text{train}(\cdot\mid\theta_\text{old})$ 管 lag。序列级 MIS 换成整条回答的比值 $\rho = \prod_t\rho_t$，用 $\rho\cdot\mathbb 1\{\rho \le C\}$ 乘整条回答的梯度。

**偏差和方差。** 不截断的重要性权重是无偏的，但方差没有上界；截到 $C$ 以后，权重的期望变成

$$
\mathbb E_{\mu}[\min(\rho, C)] = \sum_y \min\big(\pi(y),\, C\mu(y)\big) = 1 - \sum_y \big(\pi(y) - C\mu(y)\big)_+
$$

少掉的那部分就是 trainer 在 $C\mu$ 之上的概率质量，`GRACE`（2612.02058）把它叫作 leak，并证明任何权重有上界的估计量都有一个由它决定的偏差下限。2510.26788 的实验也是这个权衡：方差小、偏差大的修正（token 级 TIS）最终崩溃，偏差小、方差大的修正（序列级 MIS）稳定但慢。

<Callout type="warn">
「同一份权重」不等于「同一个分布」。训练框架里常说的 on-policy，只是采样时和训练时加载的权重相同；只要推理和训练是两套实现，重要性权重里的数值差这一项就一直在。
</Callout>

**MoE 的路由。** 对 MoE 模型，token 级比值里还带着两边各自选中的专家（2512.01374 的式 6）。回放路由让两边用同一组专家：只回放训练端在采样权重上的路由叫 R2（Vanilla Routing Replay），回放推理端的路由叫 R3（Rollout Routing Replay）。R2 在第一个 mini-batch 上不改目标策略，之后的 mini-batch 会改；R3 在每个 mini-batch 上都改。这解释了 2512.01374 的结果：off-policy 程度小时 R2 更好，程度大时 R3 更好。

## 手撕

下面实现训推比值、token 级的 TIS 和 mask 权重、序列级的两种权重，以及把权重乘进 PPO 式的 loss。测试检查：本页计算题里的数；区间两端算在里面、TIS 只有上限；padding 不进权重，也不进序列比值；权重没有梯度，只是按 token 缩放梯度；在离散分布上精确求期望时，不截断的权重无偏、截断后正好少了 leak；每个 token 只有 ±0.05 的偏差时，1000 个 token 的序列比值约有 2/3 落在 $[0.5, 2]$ 之外；权重全是 1 时 loss 等于按 token 平均的 PPO 目标（和「GRPO 变体：RLOO / Dr. GRPO / DAPO / GSPO / CISPO」那一页的 `dapo_loss` 对照）。带琥珀色竖线的行和上面的图联动。

<AnnotatedCode src="alignment-rl/train_inference_mismatch.py" region="main" />
````

- [ ] **Step 8: 登记缩写**

`src/data/glossary.ts`，在 `MLP` 那一条前面（也就是 5c 加的 `CISPO` 那一条后面）加两条：

原文：

```ts
    {
      term: 'MLP',
```

改成：

```ts
    {
      term: 'TIS',
      full: 'Truncated Importance Sampling',
      zh: '截断重要性采样',
      desc: '重要性权重超过上限 C 时截到 C：方差有界，代价是偏差。RL 里用来修正推理引擎和训练引擎给同一个 token 的概率不一致。',
      topic: 'train-inference-mismatch',
    },
    {
      term: 'MIS',
      full: 'Masked Importance Sampling',
      zh: '屏蔽重要性采样',
      desc: '重要性权重出界时直接置 0（这个 token 或整条回答这一步不产生梯度），而不是截断后继续用。',
      topic: 'train-inference-mismatch',
    },
    {
      term: 'MLP',
```

- [ ] **Step 9: kl-estimators 和 grpo-variants 的指向和反向链接**

`src/content/topics/alignment-rl/kl-estimators.mdx`，`kl-placement` 的答案里，`KLPO` 那一条后面、「回答时讲清」之前加一段（5b 写的文字，5c 没有改过）：

原文：

```mdx
不需要 critic，也不需要一组回答。
```

改成：

```mdx
不需要 critic，也不需要一组回答。

      训推不一致本身（引擎的数值差和 policy lag）从哪来、怎么修，见「训推不一致与修正」那一页。
```

同一个文件：

原文：

```mdx
related: [ppo-dpo-grpo, ppo-clip-gae]
```

改成：

```mdx
related: [ppo-dpo-grpo, ppo-clip-gae, train-inference-mismatch]
```

`src/content/topics/alignment-rl/grpo-variants.mdx`，`grpo-gspo-cispo` 的答案里 MoE 那一条的最后（5c 写的，见「依赖 5c 的原文」第 4 条）：

原文：

```mdx
，GSPO 不需要。
```

改成：

```mdx
，GSPO 不需要。Routing Replay 的两种做法和它的代价见「训推不一致与修正」那一页。
```

同一个文件（5c 写的，见「依赖 5c 的原文」第 5 条）：

原文：

```mdx
related: [ppo-dpo-grpo, rlvr, loss-aggregation, entropy-collapse]
```

改成：

```mdx
related: [ppo-dpo-grpo, rlvr, loss-aggregation, entropy-collapse, train-inference-mismatch]
```

- [ ] **Step 10: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/train-inference-mismatch.spec.ts tests/e2e/kl-estimators.spec.ts tests/e2e/grpo-variants.spec.ts`
Expected：`35 page(s) built`；`36 passed`（三个 spec 都没有跳过的测试）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 11: README**

`README.md`，联动 key 清单（5c 加的 entropy-collapse 那一段的最后，见「依赖 5c 的原文」第 2 条）：

原文：

```markdown
`clip_bounds` 里算上界、下界的两行）；
```

改成：

```markdown
`clip_bounds` 里算上界、下界的两行）；train-inference-mismatch 的 `rho`、`lag`、`tis`、`mask`、`seq`（分步图里 ρ、r、TIS、mask 那一行和最右的 ∏ 一列，和 `train_inference_mismatch.py` 里算训推比值、PPO 比值、TIS 权重、mask 权重和序列比值的五行）；
```

同一个文件，「手撕代码」一节现有解法的清单（5c 加的 `entropy_collapse.py` 那一条的最后，见「依赖 5c 的原文」第 3 条）：

原文：

```markdown
熵的变化 ≈ −η 乘上协方差」）、
```

改成：

```markdown
熵的变化 ≈ −η 乘上协方差」）、`alignment-rl/train_inference_mismatch.py`（训推比值、token 级和序列级的 TIS 与 mask 权重、乘上权重的 PPO 式 loss，PyTorch；测试在离散分布上精确核对「截断以后权重的期望少了 leak」，并从 `grpo_variants` 导入 `dapo_loss` 对照）、
```

- [ ] **Step 12: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  412 passed (412)`（本任务不加单元测试）；pytest `216 passed`；`35 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`435 passed`、`11 skipped`（本页的 spec 10 个，samples 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 49、对比 24、计算 26、开放 20、手撕 20，共 139 题。

- [ ] **Step 13: 人工看一遍**

`npm run preview`，打开 `http://localhost:4399/alignment-rl/train-inference-mismatch/`：
- 1280 宽：分步图在框里居中（最宽 470px）。第 1 步只有「μ 采样」一行有数，其余是虚线空格；顶部两行是「sampler：w_k」「trainer：w_k」。点「下一步 →」：第 2 步出现 π 和 ρ 两行，ρ 的 $y_4$ 是 6.00，∏ 一列 6.05；第 3 步 trainer 变成 w_k+2，出现 π′ 和 r；第 4 步出现 TIS 和 mask，$y_4$ 和 ∏ 一列的 6 个格子是警示色（底色、边框、字），mask 的 $y_4$ 和 ∏ 写 0；第 5 步 sampler 也是 w_k+2，r 全是 1.00，ρ 的 $y_4$ 是 7.00。每一步的标题和说明一行或两行写得下。
- 焦点在图里时 ← / → 键能翻页；第 1 步「← 上一步」、第 5 步「下一步 →」是禁用的样式。
- 鼠标移到「手撕」里带琥珀色竖线的行：`mismatch_log_ratio` 的 return 一行让 ρ 那一行高亮，`r = …` 让 r 那一行高亮，`token_tis`、`token_mask` 的 return 一行对应 TIS、mask 两行，`rho_seq = …` 让 ∏ 一列高亮；没被点中的行变淡。
- 推导一节的公式正常渲染，`Callout` 是警示样式。
- 390 宽：分步图缩到屏幕宽度内，格子里的数字看得清（10px）；两个按钮都能点；「手撕」的代码块在自己的框里横向滚动。
- 暗色主题：警示色的格子、虚线空格和高亮都看得清。
- `TIS`、`MIS` 第一次出现时有虚下划线，弹框里没有「详解」链接（就是本页）。页面底部「相关知识点」有 grpo-variants 和 kl-estimators，两页底部都链回本页；kl-estimators 的 `kl-placement`、grpo-variants 的 `grpo-gspo-cispo` 里有指向本页的一句。papers 里两篇博客是外链，其余是 arXiv。页面里没有指向 Reasoning、RL Gym / 环境模块的链接（`mismatch-fixes` 的最后只写「异步 RL 的系统设计不在本页展开」）。coding 模块页（`/coding/`）里列出了本页。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 14: 提交**

```bash
git add solutions/alignment-rl/train_inference_mismatch.py solutions/alignment-rl/test_train_inference_mismatch.py tests/e2e/train-inference-mismatch.spec.ts src/content/topics/alignment-rl/train-inference-mismatch.mdx src/data/glossary.ts src/content/topics/alignment-rl/kl-estimators.mdx src/content/topics/alignment-rl/grpo-variants.mdx README.md
git commit -m "feat: train-inference-mismatch topic with TIS and MIS weight solutions, tests and E2E; link it from kl-estimators and grpo-variants"
```


---

### Task 3: rl-scaling 的图（`ScalingCurveExplorer`）

**推荐模型：** cheap（数据、组件、测试都给全了，照抄）

**Files:**
- Create: `src/lib/rl-scaling.ts`、`src/components/viz/ScalingCurveExplorer.tsx`、`tests/unit/rl-scaling.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加）、`README.md`

**Interfaces:**
- Consumes：`Explorable`（`label`、`params: { key, label, min, max, initial, format }[]`、children `(values) => …`；滑块有 `aria-valuetext`，就是 `format` 的结果）、`Board`。本任务不改它们。
- Produces：
  - `src/lib/rl-scaling.ts`：类型 `Recipe = { a, b, cMid }`；`RS_R0 = 0.2`、`RS_REF`（乙：0.55、2、1000）、`RS_INIT`（甲的初始值：0.65、1.5、$10^{3.5}$）、`RS_PROBES = [1000, 10000, 100000]`；`passRate(c, recipe, r0?)`；`RS_LOG = [2, 5]`；`crossings(p, q)`（横轴范围里的交点，从小到大）；`rsFmtC(c)`（1000 以下写整数，以上写成 `k`）、`rsFmt3`、`rsFmt`；几何 `RS`、`rsX(c)`、`rsY(r)`、`curvePath(recipe)`（61 个点）。
  - 组件：`ScalingCurves({ a, b, cMid })`（外层 `div.rsc[data-a]`；甲的曲线 `path.rsc__curve--p[data-hl="curve"]`、渐近线 `line.rsc__asym[data-hl="asym"]`、`g.rsc__mid[data-hl="mid"]`（竖线和 `circle.rsc__dot`）、交点 `circle.rsc__cross`；读数 `b[data-v="p-1k|q-1k|p-10k|q-10k|p-100k|q-100k"]`、`b[data-v="cross"]`、`span[data-v="lead"]`、`p.rsc__row[data-rsc="asym"][data-hl="asym"]`、`p.rsc__row[data-rsc="mid"][data-hl="mid"]` 里的 `b[data-v="half"]`）、默认导出 `ScalingCurveExplorer`（滑块 `A`、`B`、`C_mid`，下面 `p.rsc__note`）。
  - Task 4 的页面和 E2E 用到这些类名、`data-v`、滑块名和 `data-hl`。

- [ ] **Step 1: 写失败的单元测试**

`tests/unit/rl-scaling.test.tsx`（新建）：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import ScalingCurveExplorer, { ScalingCurves } from '../../src/components/viz/ScalingCurveExplorer';
import { crossings, curvePath, passRate, RS, RS_INIT, RS_R0, RS_REF, rsFmtC, rsX, rsY } from '../../src/lib/rl-scaling';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const read = (html: string, key: string) => html.match(new RegExp(`data-v="${key}">([^<]*)<`))?.[1];

describe('passRate', () => {
  it('starts at R0, reaches half the gain at C_mid and tends to A', () => {
    expect(passRate(1e-6, RS_INIT)).toBeCloseTo(RS_R0, 9);
    expect(passRate(RS_INIT.cMid, RS_INIT)).toBeCloseTo(RS_R0 + (RS_INIT.a - RS_R0) / 2, 12);
    expect(passRate(1e12, RS_INIT)).toBeCloseTo(RS_INIT.a, 6);
  });
  it('a larger B makes the curve steeper around C_mid without moving the half point', () => {
    const steep = { ...RS_INIT, b: 3 };
    expect(passRate(RS_INIT.cMid * 2, steep)).toBeGreaterThan(passRate(RS_INIT.cMid * 2, RS_INIT));
    expect(passRate(RS_INIT.cMid / 2, steep)).toBeLessThan(passRate(RS_INIT.cMid / 2, RS_INIT));
    expect(passRate(RS_INIT.cMid, steep)).toBeCloseTo(passRate(RS_INIT.cMid, RS_INIT), 12);
  });
});

describe('crossings', () => {
  it('the initial recipes cross once near 6.9k GPU hours: the efficient recipe leads before, the higher ceiling after', () => {
    const xs = crossings(RS_INIT, RS_REF);
    expect(xs.map(rsFmtC)).toEqual(['6.9k']);
    expect(passRate(xs[0], RS_INIT)).toBeCloseTo(passRate(xs[0], RS_REF), 9);
    expect(passRate(1000, RS_REF)).toBeGreaterThan(passRate(1000, RS_INIT));
    expect(passRate(100000, RS_INIT)).toBeGreaterThan(passRate(100000, RS_REF));
  });
  it('can be empty or have two points inside 100 to 100k', () => {
    expect(crossings({ a: 0.4, b: 3, cMid: 10 ** 4.5 }, RS_REF)).toEqual([]);
    expect(crossings({ a: 0.8, b: 0.5, cMid: 10 ** 4.5 }, RS_REF).map(rsFmtC)).toEqual(['482', '62k']);
  });
});

describe('geometry', () => {
  it('maps 100–100k GPU hours and pass rates 0–0.8 onto the plot', () => {
    expect([rsX(100), rsX(1e5)]).toEqual([RS.X0, RS.X1]);
    expect([rsY(0), rsY(0.8)]).toEqual([RS.Y0, RS.Y1]);
    expect(curvePath(RS_REF).startsWith(`M${RS.X0},`)).toBe(true);
    expect(curvePath(RS_REF).split(' L')).toHaveLength(61);
    expect(['100', '1k', '3.2k', '10k', '32k', '100k']).toEqual([100, 1000, 10 ** 3.5, 1e4, 10 ** 4.5, 1e5].map(rsFmtC));
  });
});

describe('ScalingCurves', () => {
  it('the initial readouts, the crossing and the half point of recipe 甲', () => {
    const html = renderToStaticMarkup(<ScalingCurves {...RS_INIT} />);
    expect([read(html, 'p-1k'), read(html, 'q-1k'), read(html, 'p-100k'), read(html, 'q-100k')]).toEqual(['0.27', '0.38', '0.65', '0.55']);
    expect(read(html, 'cross')).toBe('约 6.9k GPU 小时');
    expect(read(html, 'lead')).toBe('；之前乙领先，之后甲领先');
    expect(read(html, 'half')).toBe('0.425');
    expect(count(html, /class="rsc__cross"/g)).toBe(1);
    expect(html).toContain(`<circle class="rsc__dot" cx="${rsX(RS_INIT.cMid)}" cy="${rsY(0.425)}" r="3.5"></circle>`);
    for (const k of ['curve', 'asym', 'mid']) expect(count(html, new RegExp(`data-hl="${k}"`, 'g')), k).toBe(k === 'curve' ? 1 : 2);
  });
  it('a recipe that never catches up says so', () => {
    const html = renderToStaticMarkup(<ScalingCurves a={0.4} b={3} cMid={10 ** 4.5} />);
    expect(read(html, 'cross')).toBe('100 到 100k 之间不相交');
    expect(read(html, 'lead')).toBe('，乙一直领先');
    expect(count(html, /class="rsc__cross"/g)).toBe(0);
  });
});

describe('ScalingCurveExplorer', () => {
  it('starts at A = 0.65, B = 1.5, C_mid = 3.2k with three sliders', () => {
    const html = renderToStaticMarkup(<ScalingCurveExplorer />);
    expect(html).toContain('data-a="0.65"');
    expect(count(html, /type="range"/g)).toBe(3);
    for (const v of ['0.65', '1.5', '3.2k']) expect(html).toContain(`aria-valuetext="${v}"`);
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/rl-scaling.test.tsx`
Expected：FAIL，`rl-scaling.test.tsx` 加载失败，找不到 `../../src/components/viz/ScalingCurveExplorer`（和 `../../src/lib/rl-scaling`）。

- [ ] **Step 3: 实现数据和几何**

`src/lib/rl-scaling.ts`（新建）：

```ts
/**
 * rl-scaling「图示」的数据和几何：ScaleRL（2510.13786）式 1 的 sigmoid 算力曲线
 * R(C) = R0 + (A − R0) / (1 + (C_mid / C)^B)，横轴是 log C（GPU 小时）。
 * A 是渐近通过率，B 是指数（效率），C_mid 是拿到一半提升（A − R0 的一半）时的算力。
 * 两条 recipe 都是示意：甲由滑块控制，乙固定（效率高、上限低）。
 */

export interface Recipe {
  a: number;
  b: number;
  cMid: number;
}

/** 起点的通过率（示意） */
export const RS_R0 = 0.2;
/** 对照的 recipe 乙：上限低，但很快到顶 */
export const RS_REF: Recipe = { a: 0.55, b: 2, cMid: 1000 };
/** 可调的 recipe 甲的初始值：上限高，起步慢 */
export const RS_INIT: Recipe = { a: 0.65, b: 1.5, cMid: 10 ** 3.5 };
/** 读数取的三个算力 */
export const RS_PROBES = [1000, 10000, 100000] as const;

export const passRate = (c: number, r: Recipe, r0 = RS_R0): number => r0 + (r.a - r0) / (1 + (r.cMid / c) ** r.b);

/** 横轴范围：10^2 到 10^5 GPU 小时 */
export const RS_LOG = [2, 5] as const;

/** 两条曲线在横轴范围里的交点（GPU 小时），从小到大；先在 log C 上取 300 段找变号，再二分 */
export function crossings(p: Recipe, q: Recipe): number[] {
  const f = (l: number) => passRate(10 ** l, p) - passRate(10 ** l, q);
  const [lo, hi] = RS_LOG;
  const n = 300;
  const out: number[] = [];
  for (let i = 0; i < n; i++) {
    let a = lo + ((hi - lo) * i) / n;
    let b = lo + ((hi - lo) * (i + 1)) / n;
    if (f(a) === 0) out.push(10 ** a);
    if (f(a) * f(b) >= 0) continue;
    for (let k = 0; k < 50; k++) {
      const m = (a + b) / 2;
      if (f(a) * f(m) <= 0) b = m;
      else a = m;
    }
    out.push(10 ** ((a + b) / 2));
  }
  return out;
}

/** 算力的读数：1000 以下写整数，以上写成 k */
export const rsFmtC = (c: number): string => (c < 1000 ? `${Math.round(c)}` : `${(c / 1000).toFixed(c < 9950 ? 1 : 0).replace(/\.0$/, '')}k`);
/** 一半提升处的通过率：三位小数 */
export const rsFmt3 = (r: number): string => r.toFixed(3);
/** 通过率的读数：两位小数 */
export const rsFmt = (r: number): string => r.toFixed(2);

/** 几何：横轴 log C ∈ [2, 5]，纵轴通过率 ∈ [0, 0.8] */
export const RS = { W: 340, H: 226, X0: 34, X1: 312, Y0: 192, Y1: 14, RMAX: 0.8 } as const;
const r2 = (v: number) => Math.round(v * 100) / 100;
export const rsX = (c: number): number => r2(RS.X0 + ((Math.log10(c) - RS_LOG[0]) / (RS_LOG[1] - RS_LOG[0])) * (RS.X1 - RS.X0));
export const rsY = (r: number): number => r2(RS.Y0 - (r / RS.RMAX) * (RS.Y0 - RS.Y1));

/** 一条 recipe 的曲线：在 log C 上均匀取 61 个点 */
export function curvePath(r: Recipe): string {
  const pts = Array.from({ length: 61 }, (_, i) => {
    const c = 10 ** (RS_LOG[0] + ((RS_LOG[1] - RS_LOG[0]) * i) / 60);
    return `${rsX(c)},${rsY(passRate(c, r))}`;
  });
  return `M${pts.join(' L')}`;
}
```

- [ ] **Step 4: 实现组件**

`src/components/viz/ScalingCurveExplorer.tsx`（新建）：

```tsx
import { crossings, curvePath, passRate, RS, RS_PROBES, RS_R0, RS_REF, rsFmt, rsFmt3, rsFmtC, rsX, rsY, type Recipe } from '../../lib/rl-scaling';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

const X_TICKS = [100, 1000, 10000, 100000];
const Y_TICKS = [0, 0.2, 0.4, 0.6, 0.8];

/** 交点的读数，以及交点前后哪条 recipe 领先 */
function crossText(p: Recipe): { cross: string; lead: string } {
  const lead = (c: number) => (passRate(c, p) > passRate(c, RS_REF) ? '甲' : '乙');
  const xs = crossings(p, RS_REF);
  if (xs.length === 0) return { cross: '100 到 100k 之间不相交', lead: `，${lead(100000)}一直领先` };
  if (xs.length === 1) return { cross: `约 ${rsFmtC(xs[0])} GPU 小时`, lead: `；之前${lead(100)}领先，之后${lead(100000)}领先` };
  return { cross: `约 ${xs.map(rsFmtC).join(' 和 ')} GPU 小时`, lead: `；100k 时${lead(100000)}领先` };
}

/**
 * 横轴是 log 算力（GPU 小时），纵轴是通过率。主色实线是 recipe 甲（滑块控制），灰线是固定的 recipe 乙；
 * 主色虚线是甲的渐近值 A，竖的点线和圆点标出甲拿到一半提升的 C_mid；小圆圈是两条曲线的交点。
 * 联动 key：curve（甲的曲线）、asym（甲的渐近线和读数）、mid（C_mid 的标记和读数） ↔ rl_scaling.py 里对应的行。
 */
export function ScalingCurves({ a, b, cMid }: Recipe) {
  const p: Recipe = { a, b, cMid };
  const half = RS_R0 + (a - RS_R0) / 2;
  const { cross, lead } = crossText(p);
  return (
    <div className="rsc" data-a={a.toFixed(2)}>
      <Board width={RS.W} height={RS.H} label={`recipe 甲：A = ${a.toFixed(2)}，B = ${b.toFixed(1)}，C_mid = ${rsFmtC(cMid)} GPU 小时；recipe 乙：A = ${RS_REF.a}，B = ${RS_REF.b}，C_mid = ${rsFmtC(RS_REF.cMid)}`}>
        {Y_TICKS.map((t) => (
          <g key={`y${t}`}>
            <line className="rsc__grid" x1={RS.X0} y1={rsY(t)} x2={RS.X1} y2={rsY(t)} />
            <text className="rsc__tick" x={RS.X0 - 4} y={rsY(t) + 3} textAnchor="end">
              {t.toFixed(1)}
            </text>
          </g>
        ))}
        {X_TICKS.map((c) => (
          <text key={`x${c}`} className="rsc__tick" x={rsX(c)} y={RS.Y0 + 12} textAnchor="middle">
            {rsFmtC(c)}
          </text>
        ))}
        <line className="rsc__axis" x1={RS.X0} y1={RS.Y0} x2={RS.X1} y2={RS.Y0} />
        <line className="rsc__axis" x1={RS.X0} y1={RS.Y0} x2={RS.X0} y2={RS.Y1} />
        <text className="rsc__tick" x={RS.X1} y={RS.Y0 + 26} textAnchor="end">
          GPU 小时（对数轴）
        </text>
        <path className="rsc__curve rsc__curve--ref" d={curvePath(RS_REF)} />
        <text className="rsc__name" x={RS.X1 + 4} y={rsY(passRate(100000, RS_REF)) + 3}>
          乙
        </text>
        <line className="rsc__asym" data-hl="asym" x1={RS.X0} y1={rsY(a)} x2={RS.X1} y2={rsY(a)} />
        <g className="rsc__mid" data-hl="mid">
          <line className="rsc__midline" x1={rsX(cMid)} y1={RS.Y0} x2={rsX(cMid)} y2={rsY(half)} />
          <circle className="rsc__dot" cx={rsX(cMid)} cy={rsY(half)} r={3.5} />
        </g>
        <path className="rsc__curve rsc__curve--p" data-hl="curve" d={curvePath(p)} />
        <text className="rsc__name rsc__name--p" x={RS.X1 + 4} y={rsY(passRate(100000, p)) + 3}>
          甲
        </text>
        {crossings(p, RS_REF).map((c) => (
          <circle key={c} className="rsc__cross" cx={rsX(c)} cy={rsY(passRate(c, p))} r={4} />
        ))}
      </Board>
      <div className="rsc__read mono">
        {RS_PROBES.map((c) => (
          <p key={c} data-rsc={rsFmtC(c)}>
            {`${rsFmtC(c)} GPU 小时：甲 `}
            <b data-v={`p-${rsFmtC(c)}`}>{rsFmt(passRate(c, p))}</b>
            {'，乙 '}
            <b data-v={`q-${rsFmtC(c)}`}>{rsFmt(passRate(c, RS_REF))}</b>
          </p>
        ))}
        <p data-rsc="cross">
          {'交点：'}
          <b data-v="cross">{cross}</b>
          <span data-v="lead">{lead}</span>
        </p>
        <p className="rsc__row" data-rsc="asym" data-hl="asym">
          {`甲的渐近值 A = ${a.toFixed(2)}，乙的是 ${RS_REF.a.toFixed(2)}`}
        </p>
        <p className="rsc__row" data-rsc="mid" data-hl="mid">
          {`C_mid = ${rsFmtC(cMid)} GPU 小时：甲拿到一半的提升，通过率 `}
          <b data-v="half">{rsFmt3(half)}</b>
        </p>
      </div>
    </div>
  );
}

/** 拖动 recipe 甲的 A、B、C_mid，和固定的 recipe 乙比较（rl-scaling 页「图示」） */
export default function ScalingCurveExplorer() {
  return (
    <Explorable
      label="RL 的算力曲线：拖动 recipe 甲的渐近值 A、指数 B 和中点 C_mid，和固定的 recipe 乙比较"
      params={[
        { key: 'a', label: 'A', min: 40, max: 80, initial: 65, format: (v) => (v / 100).toFixed(2) },
        { key: 'b', label: 'B', min: 5, max: 30, initial: 15, format: (v) => (v / 10).toFixed(1) },
        { key: 'm', label: 'C_mid', min: 25, max: 45, initial: 35, format: (v) => rsFmtC(10 ** (v / 10)) },
      ]}
    >
      {({ a, b, m }) => (
        <>
          <ScalingCurves a={a / 100} b={b / 10} cMid={10 ** (m / 10)} />
          <p className="rsc__note">
            曲线是 ScaleRL 的式 1：R(C) = R0 + (A − R0) / (1 + (C_mid / C)^B)，R0 = 0.2。A 是渐近通过率，B 越大曲线越陡，C_mid 是拿到一半提升（A − R0 的一半）时的算力。乙固定为 A = 0.55、B = 2、C_mid = 1k。两条 recipe 的数都是示意。
          </p>
        </>
      )}
    </Explorable>
  );
}
```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/rl-scaling.test.tsx`
Expected：`Tests  8 passed (8)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css`，末尾追加（前面空一行）：

```css
/* ---------- ScalingCurveExplorer（rl-scaling 的「图示」：两条 recipe 的 sigmoid 算力曲线） ---------- */
.rsc .viz-svg { max-width: 460px; margin-inline: auto; }
.rsc__grid { stroke: var(--border); stroke-width: 1; }
.rsc__axis { stroke: var(--viz-muted); stroke-width: 1; }
.viz-svg .rsc__tick { font-size: 9px; fill: var(--text-2); }
.rsc__curve { fill: none; stroke-width: 2; }
.rsc__curve--ref { stroke: var(--text-2); }
.rsc__curve--p { stroke: var(--accent); }
.rsc__asym { stroke: var(--accent); stroke-width: 1; stroke-dasharray: 4 3; }
.rsc__midline { stroke: var(--accent); stroke-width: 1; stroke-dasharray: 1 3; }
.rsc__dot { fill: var(--accent); stroke: var(--surface); stroke-width: 1.2; }
.rsc__cross { fill: none; stroke: var(--warn-text); stroke-width: 1.5; }
.viz-svg .rsc__name { font-size: 10px; fill: var(--text-2); }
.viz-svg .rsc__name--p { fill: var(--accent); font-weight: 600; }
.rsc__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.rsc__read p { margin: 0; border-radius: 4px; }
.rsc__read b { color: var(--accent); }
.rsc__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
.rsc__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处改动（原文在文件里恰好出现一次），跑 `npx vitest run tests/unit/rl-scaling.test.tsx`，看完改回去：

1. 式 1 的比值写反：在 `src/lib/rl-scaling.ts` 里把 `(1 + (r.cMid / c) ** r.b)` 改成 `(1 + (c / r.cMid) ** r.b)`。Expected：`Tests  6 failed | 2 passed (8)`（「starts at R0, reaches half the gain at C_mid and tends to A」、「a larger B makes the curve steeper around C_mid without moving the half point」、「the initial recipes cross once near 6.9k GPU hours: …」、「can be empty or have two points inside 100 to 100k」、「the initial readouts, the crossing and the half point of recipe 甲」、「a recipe that never catches up says so」）。
2. 交点只找了前一半：把 `  for (let i = 0; i < n; i++) {` 改成 `  for (let i = 0; i < n / 2; i++) {`。Expected：`Tests  3 failed | 5 passed (8)`（「the initial recipes cross once near 6.9k GPU hours: …」、「can be empty or have two points inside 100 to 100k」、「the initial readouts, the crossing and the half point of recipe 甲」）。
3. 一半提升算成 $A/2$：在 `src/components/viz/ScalingCurveExplorer.tsx` 里把 `const half = RS_R0 + (a - RS_R0) / 2;` 改成 `const half = a / 2;`。Expected：`Tests  1 failed | 7 passed (8)`（「the initial readouts, the crossing and the half point of recipe 甲」）。

恢复后再跑一次，`Tests  8 passed (8)`。

- [ ] **Step 8: README**

`README.md`，「各知识点的图」那一组，在 Task 1 加的 `MismatchStepper` 之后加一条：

原文：

```markdown
`mm__` 一节。
```

改成：

```markdown
`mm__` 一节。
  - `ScalingCurveExplorer`（rl-scaling）：Explorable，拖动 recipe 甲的 A、B 和 C_mid；画图的是 `ScalingCurves`（`a`、`b`、`cMid`），横轴 log 算力（100 到 100k GPU 小时）、纵轴通过率，主色线是甲，灰线是固定的 recipe 乙（A = 0.55、B = 2、C_mid = 1k），虚线是甲的渐近值，圆点是甲拿到一半提升的 C_mid，小圆圈是两条曲线的交点；下面的读数是 1k、10k、100k 时两条 recipe 的通过率和交点。数据和几何在 `src/lib/rl-scaling.ts`。读数的行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `rsc__` 一节。
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  420 passed (420)`；pytest `216 passed`；`35 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`435 passed`、`11 skipped`（还没有页面用这张图）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/rl-scaling.ts src/components/viz/ScalingCurveExplorer.tsx tests/unit/rl-scaling.test.tsx src/styles/viz.css README.md
git commit -m "feat: ScalingCurveExplorer for two sigmoid compute curves, asymptote against efficiency"
```


---

### Task 4: rl-scaling 知识点（sigmoid 拟合和外推的 NumPy 解法 + 页面 + E2E），从 loss-aggregation 和 rlvr 指过来

**推荐模型：** standard（内容完整，照抄；有解法、pytest、两页的指向和两边的 `related`）

**Files:**
- Create: `solutions/alignment-rl/rl_scaling.py`、`solutions/alignment-rl/test_rl_scaling.py`、`tests/e2e/rl-scaling.spec.ts`、`src/content/topics/alignment-rl/rl-scaling.mdx`
- Modify: `src/content/topics/alignment-rl/loss-aggregation.mdx`（指向、`related`）、`src/content/topics/alignment-rl/rlvr.mdx`（指向、`related`）、`README.md`

**Interfaces:**
- Consumes：Task 3 的 `ScalingCurveExplorer`（`@/components/viz/ScalingCurveExplorer`，`client:visible`）；`Callout`；`AnnotatedCode`（`src="alignment-rl/rl_scaling.py" region="main"`）。
- Produces：
  - `rl_scaling.py`：`scaling_curve(c, a, b, c_mid, r0)`；`fit_given_a(c, r, a, r0)` 返回 `(b, c_mid)`；`fit_scaling_curve(c, r, r0, a_grid)` 返回 `(a, b, c_mid)`；`fit_power_law(c, r, a_grid)` 返回 `(a, B, D)`（$R = A - D/C^B$）。`c`、`r` 是一维的 `np.ndarray`。行尾 `@hl:curve`、`@hl:mid`、`@hl:asym` 各一行。
  - 页面 `/alignment-rl/rl-scaling/`，标题「RL scaling：ProRL 与 ScaleRL」，章节是 直觉 / 图示 / 推导 / 手撕。
  - 4 道题：`scaling-sigmoid`（概念）、`scaling-compare`（对比）、`scaling-prorl`（开放）、`scaling-fit`（手撕）。
  - 论文 4 篇。`related: [loss-aggregation, rlvr]`。
  - loss-aggregation 变成 `[grpo-variants, rl-scaling]`，rlvr 变成 `[rlhf-rlaif, reward-models, prm-orm, ppo-dpo-grpo, ppo-clip-gae, grpo-variants, rl-scaling]`（Task 6 再加 reward-hacking）。

- [ ] **Step 1: 写失败的 pytest**

`solutions/alignment-rl/test_rl_scaling.py`（新建）：

```python
import numpy as np
import pytest

from rl_scaling import fit_given_a, fit_power_law, fit_scaling_curve, scaling_curve

# 本页「图示」里 recipe 甲的初始值和对照的 recipe 乙（示意）
A, B, C_MID, R0 = 0.65, 1.5, 10**3.5, 0.2
REF = (0.55, 2.0, 1000.0)
GRID = np.arange(0.45, 1.0, 0.005)
C_FIT = np.geomspace(1500, 50000, 16)  # 和 ScaleRL 一样，从约 1.5k GPU 小时拟合到 50k


def noisy(c, seed, sigma=0.005):
    return scaling_curve(c, A, B, C_MID, R0) + np.random.default_rng(seed).normal(0, sigma, c.size)


def test_the_page_example():
    # 起点 R0，C_mid 处拿到一半的提升，算力很大时趋于 A
    assert scaling_curve(1e-6, A, B, C_MID, R0) == pytest.approx(R0)
    assert scaling_curve(C_MID, A, B, C_MID, R0) == pytest.approx((A + R0) / 2)
    assert scaling_curve(1e12, A, B, C_MID, R0) == pytest.approx(A, abs=1e-6)
    # 本页「图示」的读数和对比题：1k、10k、100k GPU 小时时两条 recipe 的通过率
    got = [scaling_curve(c, A, B, C_MID, R0) for c in (1e3, 1e4, 1e5)]
    ref = [scaling_curve(c, *REF, R0) for c in (1e3, 1e4, 1e5)]
    np.testing.assert_allclose(got, [0.2679, 0.5821, 0.6475], atol=1e-4)
    np.testing.assert_allclose(ref, [0.375, 0.5465, 0.5500], atol=1e-4)


def test_with_the_right_a_the_line_gives_back_b_and_c_mid():
    r = scaling_curve(C_FIT, A, B, C_MID, R0)
    b, c_mid = fit_given_a(C_FIT, r, A, R0)
    assert b == pytest.approx(B)
    assert c_mid == pytest.approx(C_MID)


def test_a_fit_up_to_50k_extrapolates_to_100k():
    a, b, c_mid = fit_scaling_curve(C_FIT, noisy(C_FIT, seed=0), R0, GRID)
    assert a == pytest.approx(A, abs=0.01)
    truth = scaling_curve(1e5, A, B, C_MID, R0)
    assert scaling_curve(1e5, a, b, c_mid, R0) == pytest.approx(truth, abs=0.01)


def test_points_before_c_mid_do_not_pin_down_the_asymptote():
    early = np.geomspace(100, 2000, 12)  # 都在 C_mid ≈ 3.2k 之前
    a_early = [fit_scaling_curve(early, noisy(early, seed), R0, GRID)[0] for seed in range(10)]
    a_full = [fit_scaling_curve(C_FIT, noisy(C_FIT, seed), R0, GRID)[0] for seed in range(10)]
    # 同样的噪声：只用前段时 A 从 0.45 跑到接近 1，用到 50k 时都在 0.65 附近
    assert max(a_early) - min(a_early) > 0.3
    assert max(a_full) - min(a_full) <= 0.02


def test_points_not_above_r0_are_skipped():
    c = np.geomspace(100, 50000, 20)
    r = scaling_curve(c, A, B, C_MID, R0)
    r[0] = R0 - 0.01  # 起步时带噪声，比 R0 还低
    a, b, c_mid = fit_scaling_curve(c, r, R0, GRID)
    assert np.isfinite([a, b, c_mid]).all()
    assert a == pytest.approx(A, abs=0.01)


def test_a_power_law_on_the_same_points_overestimates_the_ceiling():
    r = scaling_curve(C_FIT, A, B, C_MID, R0)
    a_sig = fit_scaling_curve(C_FIT, r, R0, GRID)[0]
    a_pow = fit_power_law(C_FIT, r, GRID)[0]
    assert a_sig == pytest.approx(A, abs=1e-9)
    assert a_pow > A + 0.03


def test_far_beyond_c_mid_the_sigmoid_is_a_power_law():
    # C ≫ C_mid 时 R ≈ A − D / C^B，D = (A − R0)·C_mid^B（ScaleRL 附录 A.4）
    d = (A - R0) * C_MID**B
    for c in (100 * C_MID, 1000 * C_MID):
        gap = A - scaling_curve(c, A, B, C_MID, R0)
        assert gap == pytest.approx(d / c**B, rel=2e-3)
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py`
Expected：`test_rl_scaling.py` 收集失败，`ModuleNotFoundError: No module named 'rl_scaling'`。

- [ ] **Step 3: 实现**

`solutions/alignment-rl/rl_scaling.py`（新建）：

```python
"""ScaleRL 的 sigmoid 算力曲线（NumPy）：曲线本身、固定 A 时的线性化拟合、在 A 的网格上选最好的一组并外推，以及作对照的幂律拟合。"""

import numpy as np


# @region:main
def scaling_curve(c, a, b, c_mid, r0):
    # c: 训练算力（GPU 小时）；a: 渐近通过率；b: 指数（效率）；c_mid: 拿到一半提升的算力；r0: 起点的通过率
    # @step:1 ScaleRL 的式 1：R(C) = R0 + (A − R0) / (1 + (C_mid / C)^B)，通过率对 log C 是一条 S 形曲线
    return r0 + (a - r0) / (1 + (c_mid / c) ** b)  # @hl:curve


def fit_given_a(c, r, a, r0):
    # @step:2 固定 A 以后曲线可以拉直：log((A − R) / (R − R0)) = B·log C_mid − B·log C，对 log C 做最小二乘
    # ⚠️ 只用 R0 < R < A 的点：起步阶段带噪声的点可能不高于 R0，放进对数就是 nan
    ok = (r > r0) & (r < a)
    slope, intercept = np.polyfit(np.log(c[ok]), np.log((a - r[ok]) / (r[ok] - r0)), 1)
    b = -slope
    c_mid = np.exp(intercept / b)  # @hl:mid
    return b, c_mid


def fit_scaling_curve(c, r, r0, a_grid):
    # @step:3 在 A 的网格上逐个试，在原来的尺度上算残差平方和，选最小的一组
    best = None
    for a in a_grid:  # @hl:asym
        if a <= r.max():
            continue
        b, c_mid = fit_given_a(c, r, a, r0)
        if b <= 0:
            continue
        sse = np.sum((scaling_curve(c, a, b, c_mid, r0) - r) ** 2)
        if best is None or sse < best[0]:
            best = (sse, a, b, c_mid)
    # 💡 ScaleRL 在 A 和 C_mid 的网格上搜索、用 SciPy 的 curve_fit 拟合 B；这里固定 A 后线性化，只用 NumPy
    return best[1:]


def fit_power_law(c, r, a_grid):
    # @step:4 对照：预训练常用的幂律 R = A − D / C^B；固定 A 后 log(A − R) 对 log C 是直线
    best = None
    for a in a_grid:
        if a <= r.max():
            continue
        slope, intercept = np.polyfit(np.log(c), np.log(a - r), 1)
        pred = a - np.exp(intercept) * c**slope
        sse = np.sum((pred - r) ** 2)
        if best is None or sse < best[0]:
            best = (sse, a, -slope, np.exp(intercept))
    # ⚠️ 幂律在算力趋于 0 时没有下界，拟合区间又只在 C_mid 附近时，常常高估渐近值
    return best[1:]
# @endregion
```

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm run test:py`
Expected：`223 passed`（新的 7 个）。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处改动（都在 `solutions/alignment-rl/rl_scaling.py`），跑 `npm run test:py`，看完改回去：

1. 式 1 的比值写反：把 `return r0 + (a - r0) / (1 + (c_mid / c) ** b)  # @hl:curve` 改成 `return r0 + (a - r0) / (1 + (c / c_mid) ** b)  # @hl:curve`。Expected：`7 failed, 216 passed`（`test_rl_scaling.py` 的 7 个全部失败）。
2. 忘了跳过不高于 $R_0$ 的点：把 `ok = (r > r0) & (r < a)` 改成 `ok = r < a`。Expected：`1 failed, 222 passed`（`test_points_not_above_r0_are_skipped`；还会有对数里出现负数的 `RuntimeWarning`）。
3. $C_\text{mid}$ 的截距符号错了：把 `c_mid = np.exp(intercept / b)  # @hl:mid` 改成 `c_mid = np.exp(-intercept / b)  # @hl:mid`。Expected：`3 failed, 220 passed`（`test_with_the_right_a_the_line_gives_back_b_and_c_mid`、`test_points_before_c_mid_do_not_pin_down_the_asymptote`、`test_a_power_law_on_the_same_points_overestimates_the_ceiling`）。
4. 选了残差最大的一组：把 `fit_scaling_curve` 里的 `if best is None or sse < best[0]:`（下一行是 `best = (sse, a, b, c_mid)`；`fit_power_law` 里也有一行一样的，不要改它）改成 `if best is None or sse > best[0]:`。Expected：`3 failed, 220 passed`（`test_a_fit_up_to_50k_extrapolates_to_100k`、`test_points_not_above_r0_are_skipped`、`test_a_power_law_on_the_same_points_overestimates_the_ceiling`）。

恢复后再跑一次，`223 passed`。

- [ ] **Step 6: 写失败的 E2E**

`tests/e2e/rl-scaling.spec.ts`（新建）：

```ts
import { expect, test } from '@playwright/test';
import { expectFiguresFit, hydrate, point } from './viz-helpers';

const URL = 'alignment-rl/rl-scaling/';
const CODE = 'figure.ac';

test('the scaling explorer: the efficient recipe leads early, the higher ceiling wins late', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  // 初始：甲 A = 0.65、B = 1.5、C_mid = 3.2k；乙 A = 0.55、B = 2、C_mid = 1k
  await expect(fig.locator('.rsc')).toHaveAttribute('data-a', '0.65');
  await expect(v('p-1k')).toHaveText('0.27');
  await expect(v('q-1k')).toHaveText('0.38');
  await expect(v('p-100k')).toHaveText('0.65');
  await expect(v('q-100k')).toHaveText('0.55');
  await expect(v('cross')).toHaveText('约 6.9k GPU 小时');
  await expect(v('lead')).toHaveText('；之前乙领先，之后甲领先');
  await expect(v('half')).toHaveText('0.425');
  await expect(fig.locator('.rsc__cross')).toHaveCount(1);

  const a = fig.getByRole('slider', { name: 'A', exact: true });
  await a.focus();
  await a.press('Home'); // A = 0.40：甲的上限比乙低，再也追不上
  await expect(a).toHaveAttribute('aria-valuetext', '0.40');
  await expect(v('cross')).toHaveText('100 到 100k 之间不相交');
  await expect(v('lead')).toHaveText('，乙一直领先');
  await expect(fig.locator('.rsc__cross')).toHaveCount(0);

  await a.press('End'); // A = 0.80
  const b = fig.getByRole('slider', { name: 'B', exact: true });
  await b.focus();
  await b.press('Home'); // B = 0.5：曲线很平，起步更早、到顶更晚
  await expect(b).toHaveAttribute('aria-valuetext', '0.5');
  const m = fig.getByRole('slider', { name: 'C_mid', exact: true });
  await m.focus();
  await m.press('End'); // C_mid = 32k
  await expect(m).toHaveAttribute('aria-valuetext', '32k');
  await expect(v('cross')).toHaveText('约 482 和 62k GPU 小时');
  await expect(fig.locator('.rsc__cross')).toHaveCount(2);
  await expect(v('half')).toHaveText('0.500');
  expect(errors).toEqual([]);
});

test('the three linked lines of the code light up the curve, the asymptote and the half point', async ({ page }, info) => {
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const code = page.locator(CODE);
  for (const [k, n] of [['curve', 2], ['asym', 3], ['mid', 3]] as const) {
    const line = code.locator(`.ac__ln[data-hl="${k}"]`);
    await expect(line, k).toHaveCount(1);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), info.project.name === 'mobile');
    await expect(fig.locator(`svg [data-hl="${k}"][data-hl-on]`), k).toHaveCount(1);
    // 曲线只有图里一条；渐近线和 C_mid 还各有读数的一行
    await expect(page.locator('[data-hl-on]'), k).toHaveCount(n);
  }
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/alignment-rl/rl_scaling.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def scaling_curve(c, a, b, c_mid, r0):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(5);
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
});

test('the loss aggregation and RLVR pages point here', async ({ page }) => {
  await page.goto('alignment-rl/loss-aggregation/');
  await expect(page.locator('.article')).toContainText('「RL scaling：ProRL 与 ScaleRL」那一页');
  await page.goto('alignment-rl/rlvr/');
  await expect(page.locator('.article')).toContainText('「RL scaling：ProRL 与 ScaleRL」那一页');
});

test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});
```

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/rl-scaling.spec.ts`
Expected：`35 page(s) built`；`10 failed`（页面还不存在，5 个测试在两个项目上都失败）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 7: 写页面**

`src/content/topics/alignment-rl/rl-scaling.mdx`（新建）：

````mdx
---
title: RL scaling：ProRL 与 ScaleRL
module: alignment-rl
order: 13
summary: RL 训练的算力加上去，成绩怎么涨？ScaleRL 用一条 sigmoid 曲线拟合通过率和算力，把一个 recipe 概括成渐近通过率 A 和效率 B 两个数：很多常见的改动只改变 B，上限由少数选择决定；小算力上领先的方法，外推到大算力可能落后。ProRL 靠长时间训练、BroRL 靠每题更多的 rollout 继续往上推
keyPoints:
  - ScaleRL（2510.13786）用 $R_C = R_0 + \frac{A - R_0}{1 + (C_\text{mid}/C)^B}$ 拟合通过率和 RL 算力：$A$ 是渐近通过率，$B$ 是效率，$C_\text{mid}$ 是拿到一半提升时的算力
  - 同一篇的三条结论：不同方法的上限 $A$ 不同，loss 类型和 batch 大小能改变它；小算力上看起来更好的方法，外推到大算力可能更差；loss 聚合、课程、长度惩罚、优势归一化这类常见改动主要改变效率 $B$，不明显改变上限
  - ScaleRL 在 8B 模型上用 50k GPU 小时以前的点拟合，外推到 100k GPU 小时，和继续训练的结果吻合；对同一段 1.5k–50k 的点拟合幂律，预测的渐近值是 1.0，实际约 0.65
  - ProRL（2505.24864）用 KL 控制、周期性重置 reference policy 和多样的任务做长时间 RL，作者认为它能扩展推理的边界；BroRL（2510.01180）把每个样本的 rollout 数加到数百个，在训练 3K 步后饱和的 ProRL 模型上继续提升
  - 2603.12151 把采样算力分成每题的 rollout 数、每批的题数和更新步数：算力最优的每题 rollout 数随预算增长、然后饱和，每批题数主要影响训练稳定性
stats:
  - { value: "40 万+", label: "ScaleRL 的系统研究用掉的 GPU 小时" }
  - { value: "0.645 / 1.0", label: "对同一段 1.5k–50k GPU 小时的点，sigmoid 和幂律预测的渐近值（实际约 0.65）" }
  - { value: "0.52 → 0.61", label: "ScaleRL 的基线上，输出层改用 FP32 前后的渐近通过率 A" }
questions:
  - id: scaling-sigmoid
    type: 概念
    q: ScaleRL 用什么曲线描述 RL 的算力和成绩？A、B、C_mid 各是什么？为什么不用预训练常用的幂律？它得出了哪些结论？
    a: |
      **曲线**（2510.13786 的式 1）。横轴是训练算力 $C$（GPU 小时），纵轴是留出集上的通过率：

      $$R_C - R_0 = \frac{A - R_0}{1 + (C_\text{mid}/C)^B}$$

      - $R_0$：起点的通过率；
      - $A$（$0 \le A \le 1$）：渐近通过率，算力无限时的上限；
      - $B > 0$：指数，决定曲线有多陡，也就是效率；
      - $C_\text{mid}$：拿到一半提升（$(A - R_0)/2$）时的算力。

      通过率在 1000 道留出的 `Polaris-53k` 题上算（每题 16 个回答的平均），每 100 步评一次；拟合从约 1.5k GPU 小时开始，跳过最早的一段。

      **为什么不用幂律** $R = A - D/C^B$（附录 A.4）：通过率有上界，sigmoid 更合适；幂律在小算力处没有下界，通常只在某个阈值以后拟合，RL 的评估点本来就少，丢掉前段更不够用；而且幂律不稳定。在 8B 模型 100k GPU 小时的那次训练上，对 1.5k–50k 的点拟合幂律，预测 $A = 1.0$，实际约 0.65；sigmoid 给出 0.645。改用 5k–50k 的点，幂律给 0.74，sigmoid 仍是 0.645。算力远大于 $C_\text{mid}$ 时，sigmoid 本身就近似一条幂律（本页「推导」一节）。

      **结论**（原文的三条）：

      1. **上限不是通用的**：不同方法的 $A$ 不同，loss 类型和 batch 大小这类选择能改变它。例如在 8B dense 模型的数学 RL 上，GSPO 和 CISPO 的 $A$ 明显高于 DAPO；输出层改用 FP32 计算，$A$ 从 0.52 提到 0.61。
      2. **Bitter Lesson**：小算力上看起来更好的方法，外推到大算力可能更差；但可以从训练早期的数据估出 $A$ 和 $B$，提前挑出能扩展的方法。
      3. **重新看常见的改动**：loss 聚合、数据课程、长度惩罚、优势归一化主要改变效率 $B$，不明显改变上限。

      规模：整个研究超过 40 万 GPU 小时；最大的一次在 8B 模型上训练 100k GPU 小时，用到 50k 为止的点拟合、外推到 100k，和继续训练的结果吻合。三次独立训练的 $A$ 相差约 ±0.02，两个 recipe 的 $A$ 差得比这还小，就分不出高下。
  - id: scaling-compare
    type: 对比
    q: 对照本页「图示」一节，渐近值高的 recipe 和效率高的 recipe 怎么比？只看小算力的结果会怎样？
    a: |
      两条曲线的起点都是 $R_0 = 0.2$。乙固定为 $A = 0.55$、$B = 2$、$C_\text{mid} = 1\text{k}$：上限低，但很快到顶。甲的初始值是 $A = 0.65$、$B = 1.5$、$C_\text{mid} \approx 3.2\text{k}$：上限高，起步慢。

      - **小算力时乙领先**：1k GPU 小时，乙 0.38，甲只有 0.27。只在这个预算上比较，会选乙。
      - **两条曲线在约 6.9k GPU 小时相交**，之后甲领先：10k 时 0.58 对 0.55，100k 时 0.65 对 0.55。
      - **$A$ 决定最后谁赢**：把甲的 $A$ 拖到 0.40，两条曲线在 100 到 100k 之间不再相交，乙一直领先。
      - **$B$ 和 $C_\text{mid}$ 只改变什么时候到**：$B$ 越大，曲线在 $C_\text{mid}$ 附近越陡；$C_\text{mid}$ 越大，整条曲线往右移。圆点始终在一半提升处。把 $A$ 拖到 0.80、$B$ 拖到 0.5、$C_\text{mid}$ 拖到 32k，两条曲线相交两次（约 482 和 62k GPU 小时）。

      这就是 ScaleRL 说的 Bitter Lesson：比较 recipe 时要看外推的 $A$ 和 $B$，而不是某一个预算上的成绩。论文里的例子：更大的 batch 训练更慢，但到达更高的上限，小 batch 在小算力上反而看起来更好；生成长度从 14k 加到 32k token，$B$ 变小、$C_\text{mid}$ 变大，但 $A$ 更高。图里两条 recipe 的数都是示意。
  - id: scaling-prorl
    type: 开放
    q: 除了一直加训练步数，RL 的算力还能往哪里加？ProRL、BroRL 各做了什么？能不能先在小模型上调好再放大？
    a: |
      **加训练步数：ProRL**（2505.24864）。按 ScaleRL 的描述，ProRL 在 1.5B 模型上训练约 2000 步（batch 64），共 16K GPU 小时，靠 KL 正则、policy 重置、熵控制这些办法保持稳定；ProRL 的摘要列出的是 KL 控制、reference policy 重置和多样的任务。作者报告训练出的模型在很多 pass@k 评测上都好于基座模型，包括基座采样多少次都解不出的题，并认为推理边界的提升和基座在这类任务上的能力、训练时长强相关；发布的模型是 `Nemotron-Research-Reasoning-Qwen-1.5B`。RL 到底有没有扩展能力边界还有争论，在 Reasoning 模块展开。

      **加每题的 rollout 数：BroRL**（2510.01180）。它认为 ProRL 训练几千步以后成绩进入平台期，加步数的回报递减；改为把每个样本的 rollout 数加到数百个。它用一个「质量守恒」式的分析说明：一步更新里，采到的 token 总是让正确 token 的概率质量增加，没采到的 token 可能增也可能减，rollout 数越大，后者的影响越小。在训练 3K 步、已经饱和的 ProRL 模型上，它继续稳定提升，1.5B 模型在多个 benchmark 上达到当时最好的结果。

      **怎么分配采样算力**：2603.12151 把它写成三种资源之间的取舍：每题的并行 rollout 数、每批的题数和更新步数。算力最优的每题 rollout 数随预算可预测地增长，然后饱和；简单题上靠把解法磨尖，难题上靠扩大覆盖。每题多采一些还能减少题与题之间的干扰；每批的题数主要影响训练稳定性，可以在很宽的范围里选。

      **ScaleRL 比较过的轴**：生成长度加长（14k 到 32k）上限更高；batch 加大（到 2048 个 prompt）上限更高、也更稳；总 batch 固定时每题 8 到 32 个回答，曲线几乎不变；更大的模型（17B×16 的 MoE，`Llama-4 Scout`）上限明显更高，只用 8B 模型 1/6 的 RL 算力就超过了它。

      **先小后大**：ScaleRL 先在 8B 模型上用 3.5k 到 4k GPU 小时比较各个设计，再用 16k GPU 小时做留一法消融；比较时用拟合出的 $A$、$B$ 外推，而不是比较某个预算上的成绩。超参能不能从小模型迁移，有一篇 2026 年 12 月的论文（检索时只在 Semantic Scholar 上找到，还没有 arXiv 编号）认为 GRPO 和 `CompleteP` 参数化兼容，在最大 3.6B 的模型上学习率比标准参数化迁移得更可靠。

      回答时讲清：先确定往哪个轴加算力，再用拟合的 $A$ 和 $B$ 比较，不要只看一个预算点。
  - id: scaling-fit
    type: 手撕
    q: 用 NumPy 拟合 ScaleRL 的 sigmoid 曲线，并外推到更大的算力。为什么不直接对幂律做最小二乘？哪些地方容易写错？
    a: |
      完整代码和测试见本页「手撕」一节。核心是：固定 $A$ 以后，曲线可以拉成一条直线。

      ```python
      y = np.log((a - r) / (r - r0))            # = B·log C_mid − B·log C
      slope, intercept = np.polyfit(np.log(c), y, 1)
      b, c_mid = -slope, np.exp(intercept / -slope)
      ```

      在 $A$ 的网格上逐个试，用原来尺度上的残差平方和选最好的一组，再用 `scaling_curve` 外推。ScaleRL 附录的做法是在 $A$（0.450 到 0.800，步长 0.005）和 $C_\text{mid}$ 的网格上搜索、用 SciPy 的 `curve_fit` 拟合 $B$、按残差平方和选；这里线性化只是为了只用 NumPy。

      容易写错的地方：

      1. **$A$ 必须大于所有观测值**，网格从 `max(r)` 往上取，否则对数里出现负数。
      2. **只用 $R_0 < R < A$ 的点**：起步阶段带噪声的点可能不高于 $R_0$，放进对数就是 nan；ScaleRL 也是从约 1.5k GPU 小时开始拟合。
      3. **选模型要在原来的尺度上算残差**，不要比较线性化以后的残差：对数变换把靠近 $R_0$ 和 $A$ 的点放大了。
      4. **数据要越过 $C_\text{mid}$**：测试里，同样的噪声下只用 $C_\text{mid}$ 以前的点，十次拟合的 $A$ 从 0.45 跑到接近 1；用到 50k 的点，十次都在 0.65 附近。
      5. **幂律会高估上限**：对同样的点拟合 $R = A - D/C^B$，测试里得到 0.70，真实是 0.65；ScaleRL 在真实数据上得到 1.0。
related: [loss-aggregation, rlvr]
papers:
  - { title: "ProRL: Prolonged Reinforcement Learning Expands Reasoning Boundaries in Large Language Models", arxiv: "2505.24864", year: 2025 }
  - { title: "BroRL: Scaling Reinforcement Learning via Broadened Exploration", arxiv: "2510.01180", year: 2025 }
  - { title: "The Art of Scaling Reinforcement Learning Compute for LLMs", arxiv: "2510.13786", year: 2025 }
  - { title: "IsoCompute Playbook: Optimally Scaling Sampling Compute for LLM RL", arxiv: "2603.12151", year: 2026 }
reviewed: false
updated: 2026-12-16
---
import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import ScalingCurveExplorer from '@/components/viz/ScalingCurveExplorer';

## 直觉

预训练有成熟的 scaling law：算力、数据、参数量加上去，loss 沿着一条幂律往下走。RL 后训练要回答同一个问题：算力继续加，成绩还能涨多少，哪个 recipe 更值得放大？

难点在于成绩有上限。通过率不会超过 1，不同的 recipe 到顶的位置也不一样。ScaleRL 把一个 recipe 的训练曲线概括成两个数：最后能到多高（渐近值 $A$），以多快的速度接近它（效率 $B$）。

<mark>比较 RL 的 recipe 要比外推的上限和效率，而不是比某一个预算上的成绩：小算力上领先的方法，放大以后可能落后。</mark>

## 图示

<ScalingCurveExplorer client:visible />

横轴是对数刻度的训练算力，从 100 到 100k GPU 小时；纵轴是通过率。主色线是 recipe 甲（三个滑块控制），灰线是固定的 recipe 乙（上限低、效率高）；主色虚线是甲的渐近值 $A$，圆点是甲拿到一半提升的 $C_\text{mid}$，小圆圈是两条曲线的交点。拖动滑块：

- $A$ 拖低到乙之下，两条曲线不再相交；
- $B$ 越大，甲在 $C_\text{mid}$ 附近越陡；
- $C_\text{mid}$ 越大，甲整条往右移，交点也跟着右移。

## 推导

**参数的含义。** 在式 1 里令 $C = C_\text{mid}$，分母是 2，$R_C = R_0 + (A - R_0)/2$：$C_\text{mid}$ 就是拿到一半提升的算力。$C \to \infty$ 时 $R_C \to A$，$C \to 0$ 时 $R_C \to R_0$。横轴取 $\log C$，$B$ 就是曲线在中点附近的陡峭程度。

**拉成直线。** 固定 $A$，把式 1 改写成

$$
\log\frac{A - R_C}{R_C - R_0} = B\log C_\text{mid} - B\log C
$$

左边对 $\log C$ 是一条直线，斜率是 $-B$，截距是 $B\log C_\text{mid}$。所以只要在 $A$ 的网格上逐个试，每个 $A$ 做一次线性回归，再在原来的尺度上比较残差平方和，就能拟合出三个参数。本页「手撕」一节就这样做。

**大算力时就是幂律**（附录 A.4）。$C \gg C_\text{mid}$ 时 $(C_\text{mid}/C)^B$ 很小，$\frac{1}{1+x} \approx 1 - x$：

$$
R_C \approx A - \frac{D}{C^B},\qquad D = (A - R_0)\,C_\text{mid}^B
$$

所以 sigmoid 和幂律只在大算力时一致。差别在中段：只用中段的点拟合幂律，它没有「到顶」这个约束，渐近值会被高估。

<Callout type="warn">
外推只在 recipe 稳定时成立。ScaleRL 先在 3.5k 到 4k GPU 小时上比较各个设计，因为有些选择超过这个规模就会不稳定；不稳定的训练没有一条可以外推的曲线。
</Callout>

**ScaleRL 的 recipe。** 它没有发明新方法，而是把已有的选择组合起来，每一项都做了留一法（leave-one-out）的消融：异步的 PipelineRL、强制中断过长的生成、CISPO 的 loss、按题平均的 loss（见「token 级与序列级 loss 聚合」那一页）、batch 级的优势归一化、输出层用 FP32 计算、过滤 batch 里全对或全错的题、历史通过率不低于 0.9 的题在之后的 epoch 里不再采样。留一法的实验训练 16k GPU 小时，用前 8k 的点拟合、外推剩下的部分；多数变体的 $A$ 相近，差别主要在 $B$。例如在完整的 recipe 上把 CISPO 换回 DAPO，渐近值相近，$B$ 从 2.01 降到 1.77。

**异步的设置。** PipelineRL-$k$：生成端一直在生成，trainer 每更新一次就把新权重推给生成端，生成端用新权重和旧的 KV cache 接着生成；trainer 比生成端领先 $k$ 步时就等。和 PPO 式的 off-policy 相比，渐近值相近，效率高得多。生成端和训练端用不同的 kernel，两边的 token 概率有微小差别，会直接影响重要性权重，这也是输出层用 FP32 的原因（见「训推不一致与修正」那一页）。

## 手撕

下面用 NumPy 实现式 1 的曲线、固定 $A$ 时的线性化拟合、在 $A$ 的网格上选最好的一组，以及作对照的幂律拟合。测试检查：曲线的起点、一半提升处和上限，本页「图示」的读数；给对 $A$ 时线性化精确地还原 $B$ 和 $C_\text{mid}$；用 1.5k 到 50k 的带噪声的点拟合，$A$ 误差不超过 0.01，外推到 100k 误差也不超过 0.01；只用 $C_\text{mid}$ 以前的点时 $A$ 定不下来；不高于 $R_0$ 的点被跳过；同样的点拟合幂律会高估上限；算力远大于 $C_\text{mid}$ 时 sigmoid 和幂律一致。带琥珀色竖线的行和上面的图联动。

<AnnotatedCode src="alignment-rl/rl_scaling.py" region="main" />
````

- [ ] **Step 8: loss-aggregation 和 rlvr 的指向和反向链接**

`src/content/topics/alignment-rl/loss-aggregation.mdx`，推导一节「有多重要」一段的最后（5c 写的，见「依赖 5c 的原文」第 6 条）：

原文：

```mdx
不明显改变渐近性能的设计。
```

改成：

```mdx
不明显改变渐近性能的设计。渐近性能和计算效率怎么从训练曲线里拟合出来，见「RL scaling：ProRL 与 ScaleRL」那一页。
```

同一个文件（5c 写的，见「依赖 5c 的原文」第 7 条）：

原文：

```mdx
related: [grpo-variants]
```

改成：

```mdx
related: [grpo-variants, rl-scaling]
```

`src/content/topics/alignment-rl/rlvr.mdx`，推导一节 pass@k 之争的 `Callout` 的最后一句（5a 写的，5c 没有改过）：

原文：

```mdx
这个争论不在本页展开。
```

改成：

```mdx
这个争论不在本页展开；ProRL 用长时间训练给出的证据见「RL scaling：ProRL 与 ScaleRL」那一页。
```

同一个文件（5c 改过，见「依赖 5c 的原文」第 8 条）：

原文：

```mdx
related: [rlhf-rlaif, reward-models, prm-orm, ppo-dpo-grpo, ppo-clip-gae, grpo-variants]
```

改成：

```mdx
related: [rlhf-rlaif, reward-models, prm-orm, ppo-dpo-grpo, ppo-clip-gae, grpo-variants, rl-scaling]
```

- [ ] **Step 9: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/rl-scaling.spec.ts tests/e2e/loss-aggregation.spec.ts tests/e2e/rlvr.spec.ts`
Expected：`36 page(s) built`；`30 passed`（三个 spec 都没有跳过的测试）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: README**

`README.md`，联动 key 清单（Task 2 加的 train-inference-mismatch 那一段的最后）：

原文：

```markdown
序列比值的五行）；
```

改成：

```markdown
序列比值的五行）；rl-scaling 的 `curve`、`asym`、`mid`（可调图里甲的曲线、渐近线和一半提升处的点，后两个还连着读数里的一行，以及 `rl_scaling.py` 里算曲线、在 A 的网格上搜索、算 C_mid 的三行）；
```

同一个文件，「手撕代码」一节现有解法的清单（Task 2 加的 `train_inference_mismatch.py` 那一条的最后）：

原文：

```markdown
并从 `grpo_variants` 导入 `dapo_loss` 对照）、
```

改成：

```markdown
并从 `grpo_variants` 导入 `dapo_loss` 对照）、`alignment-rl/rl_scaling.py`（ScaleRL 的 sigmoid 曲线、固定 A 时线性化拟合、在 A 的网格上选最好的一组、作对照的幂律拟合，NumPy；测试用带噪声的点检查外推）、
```

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  420 passed (420)`（本任务不加单元测试）；pytest `223 passed`；`36 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`447 passed`、`11 skipped`（本页的 spec 10 个，samples 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 50、对比 25、计算 26、开放 21、手撕 21，共 143 题。

- [ ] **Step 12: 人工看一遍**

`npm run preview`，打开 `http://localhost:4399/alignment-rl/rl-scaling/`：
- 1280 宽：横轴是 100、1k、10k、100k（对数轴），纵轴 0 到 0.8。主色实线（甲）在 1k 附近低于灰线（乙），在约 6.9k 处和它相交（交点是一个空心的小圆圈），之后在上面；主色虚线在 0.65；竖的点线和圆点在 3.2k、通过率 0.425 处。右端的「甲」「乙」两个名字不重叠、不被裁掉。读数 6 行，图注一段。
- 把 `A` 拖到最左（0.40）：交点消失，读数写「100 到 100k 之间不相交，乙一直领先」。`A` 拖回最右、`B` 拖到最左、`C_mid` 拖到最右：两个交点（约 482 和 62k）。
- 鼠标移到「手撕」里带琥珀色竖线的三行：`scaling_curve` 的 return 一行让甲的曲线高亮；`for a in a_grid:` 让渐近线和「甲的渐近值」一行高亮；`c_mid = …` 让竖线、圆点和「C_mid = …」一行高亮。
- 推导一节的三个公式正常渲染，`Callout` 是警示样式。
- 390 宽：图缩到屏幕宽度内，三个滑块都能拖；读数折行但不横向溢出；「手撕」和 `scaling-fit` 里的代码块在自己的框里横向滚动。
- 暗色主题：两条曲线、虚线、交点的圆圈和高亮的底色都看得清。
- 页面底部「相关知识点」有 loss-aggregation 和 rlvr，两页底部都链回本页；loss-aggregation 推导一节「有多重要」一段、rlvr 推导一节 pass@k 的 Callout 里有指向本页的一句。`scaling-prorl` 里提到 Reasoning 模块的地方是纯文字，没有链接；rlvr 的相关知识点图里 7 个节点不重叠。coding 模块页（`/coding/`）里列出了本页。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 提交**

```bash
git add solutions/alignment-rl/rl_scaling.py solutions/alignment-rl/test_rl_scaling.py tests/e2e/rl-scaling.spec.ts src/content/topics/alignment-rl/rl-scaling.mdx src/content/topics/alignment-rl/loss-aggregation.mdx src/content/topics/alignment-rl/rlvr.mdx README.md
git commit -m "feat: rl-scaling topic with a NumPy sigmoid fit and extrapolation, tests and E2E; link it from loss-aggregation and rlvr"
```


---

### Task 5: reward-hacking 的图（`RewardHackingExplorer`）

**推荐模型：** cheap（数据、组件、测试都给全了，照抄）

**Files:**
- Create: `src/lib/reward-hacking.ts`、`src/components/viz/RewardHackingExplorer.tsx`、`tests/unit/reward-hacking.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加）、`README.md`

**Interfaces:**
- Consumes：`Explorable`、`Board`（同 Task 3）。本任务不改它们。
- Produces：
  - `src/lib/reward-hacking.ts`：类型 `Method = 'bon' | 'rl'`；`RH_ALPHA = 1`、`RH_PROXY = 1.2`、`RH_BETA`（两种方法各 5 档）、`RH_SIZES`（最小、较小、中等、较大、最大）、`RH_NAME`；`gold(method, d, beta, alpha?)`；`peak(method, beta, alpha?)` 返回 `{ d, gold }`；`zero(method, beta, alpha?)`；`bonKl(n)`；`bonN(kl)`（在 $\log n$ 上二分）；`rhFmt`；几何 `RH`、`rhX(d)`、`rhY(r)`、`curvePath(f)`（101 个点，掉出纵轴范围就在边界上截断）。
  - 组件：`HackingCurves({ method, size })`（外层 `div.rhk[data-method][data-size]`；`rect.rhk__over`（过度优化的底色）、`line.rhk__proxy[data-hl="proxy"]`、`path.rhk__gold[data-hl="gold"]`、`g.rhk__peak[data-hl="peak"]`（竖线和 `circle.rhk__dot`）；读数 `p.rhk__row[data-rhk="gold"][data-hl="gold"]` 里的 `b[data-v="form"]`，`p.rhk__row[data-rhk="peak"][data-hl="peak"]` 里的 `b[data-v="peak-d|peak-kl|peak-gold"]`，`p.rhk__row[data-rhk="proxy"][data-hl="proxy"]` 里的 `b[data-v="proxy|gap"]`，`p[data-rhk="zero"]` 里的 `b[data-v="zero"]`，BoN 时 `p.rhk__row[data-rhk="kl"][data-hl="kl"]` 里的 `b[data-v="n"]`）、默认导出 `RewardHackingExplorer`（滑块 `优化方法`、`proxy RM 大小`，下面 `p.rhk__note`）。
  - Task 6 的页面和 E2E 用到这些类名、`data-v`、滑块名和 `data-hl`。

- [ ] **Step 1: 写失败的单元测试**

`tests/unit/reward-hacking.test.tsx`（新建）：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import RewardHackingExplorer, { HackingCurves } from '../../src/components/viz/RewardHackingExplorer';
import { bonKl, bonN, curvePath, gold, peak, RH, RH_BETA, rhX, rhY, zero } from '../../src/lib/reward-hacking';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const read = (html: string, key: string) => html.match(new RegExp(`data-v="${key}">([^<]*)<`))?.[1];

describe('gold', () => {
  it('starts at 0, peaks where the derivative is 0 and falls back to 0 at zero()', () => {
    for (const m of ['bon', 'rl'] as const) {
      for (const beta of RH_BETA[m]) {
        const p = peak(m, beta);
        expect(gold(m, 0, beta), m).toBe(0);
        expect(gold(m, p.d, beta), m).toBeCloseTo(p.gold, 12);
        expect(gold(m, p.d * 0.95, beta), m).toBeLessThan(p.gold);
        expect(gold(m, p.d * 1.05, beta), m).toBeLessThan(p.gold);
        expect(gold(m, zero(m, beta), beta), m).toBeCloseTo(0, 9);
      }
    }
  });
  it('a larger proxy RM (smaller β) peaks later and higher, and RL peaks higher than BoN', () => {
    for (const m of ['bon', 'rl'] as const) {
      const pk = RH_BETA[m].map((b) => peak(m, b));
      for (let i = 1; i < pk.length; i++) {
        expect(pk[i].d).toBeGreaterThan(pk[i - 1].d);
        expect(pk[i].gold).toBeGreaterThan(pk[i - 1].gold);
      }
    }
    RH_BETA.bon.forEach((b, i) => expect(peak('rl', RH_BETA.rl[i]).gold).toBeGreaterThan(peak('bon', b).gold));
  });
});

describe('bonKl and bonN', () => {
  it('KL of best-of-n is log n − (n − 1)/n, and bonN inverts it', () => {
    expect(bonKl(1)).toBe(0);
    expect(bonKl(16)).toBeCloseTo(1.8351, 4);
    expect(bonKl(60000)).toBeCloseTo(10.0021, 4);
    for (const n of [2, 43, 1407]) expect(bonN(bonKl(n))).toBeCloseTo(n, 6);
  });
});

describe('geometry', () => {
  it('maps √KL 0–5 and scores −0.5–4 onto the plot, and cuts a curve where it leaves the plot', () => {
    expect([rhX(0), rhX(RH.DMAX)]).toEqual([RH.X0, RH.X1]);
    expect([rhY(RH.YMIN), rhY(RH.YMAX)]).toEqual([RH.Y0, RH.Y1]);
    // BoN、β = 0.5：在 d = (1 + √2) 处掉到 −0.5，之后不再画
    const path = curvePath((d) => gold('bon', d, 0.5));
    expect(path.startsWith(`M${RH.X0},${rhY(0)}`)).toBe(true);
    const [x, y] = path.split(' L').at(-1)!.split(',').map(Number);
    expect(y).toBe(RH.Y0);
    expect(x).toBeCloseTo(rhX(1 + Math.SQRT2), 0);
    // RL、β = 0.5：整条都在范围里，101 个点
    expect(curvePath((d) => gold('rl', d, 0.5)).split(' L')).toHaveLength(101);
  });
});

describe('HackingCurves', () => {
  it('BoN with the medium RM: the peak, the proxy gap and the n that reaches it', () => {
    const html = renderToStaticMarkup(<HackingCurves method="bon" size={2} />);
    expect(read(html, 'form')).toBe('d(1 − 0.30·d)');
    expect([read(html, 'peak-d'), read(html, 'peak-kl'), read(html, 'peak-gold')]).toEqual(['1.67', '2.78', '0.83']);
    expect([read(html, 'proxy'), read(html, 'gap')]).toEqual(['2.00', '1.17']);
    expect(read(html, 'zero')).toBe('3.33');
    expect(read(html, 'n')).toBe('43');
    expect(html).toContain(`<circle class="rhk__dot" cx="${rhX(5 / 3)}" cy="${rhY(1 / 1.2)}" r="3.5"></circle>`);
    for (const [k, n] of [['gold', 2], ['proxy', 2], ['peak', 2], ['kl', 1]] as const) expect(count(html, new RegExp(`data-hl="${k}"`, 'g')), k).toBe(n);
  });
  it('RL with the largest RM peaks at a higher score, falls back only beyond the axis, and has no n', () => {
    const html = renderToStaticMarkup(<HackingCurves method="rl" size={4} />);
    expect(read(html, 'form')).toBe('d(1 − 0.50·log d)');
    expect([read(html, 'peak-d'), read(html, 'peak-kl'), read(html, 'peak-gold')]).toEqual(['2.72', '7.39', '1.36']);
    expect(read(html, 'zero')).toBe('7.39');
    expect(html).toContain('（在横轴之外）以后');
    expect(read(html, 'n')).toBeUndefined();
    expect(count(html, /data-hl="kl"/g)).toBe(0);
  });
});

describe('RewardHackingExplorer', () => {
  it('starts with BoN and the medium RM, with two sliders', () => {
    const html = renderToStaticMarkup(<RewardHackingExplorer />);
    expect(html).toContain('data-method="bon"');
    expect(count(html, /type="range"/g)).toBe(2);
    for (const v of ['BoN', '中等']) expect(html).toContain(`aria-valuetext="${v}"`);
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/reward-hacking.test.tsx`
Expected：FAIL，`reward-hacking.test.tsx` 加载失败，找不到 `../../src/components/viz/RewardHackingExplorer`（和 `../../src/lib/reward-hacking`）。

- [ ] **Step 3: 实现数据和几何**

`src/lib/reward-hacking.ts`（新建）：

```ts
/**
 * reward-hacking「图示」的数据和几何：Gao 等（2210.10760）的过度优化函数形式。
 * 横轴 d = √KL(π ‖ π_init)，纵轴是相对初始 policy 的 RM 分数（R(0) = 0）。
 * 金标准分数：BoN 是 d(α − βd)，RL 是 d(α − β log d)；proxy 分数画成一条斜率比 α 大的直线。
 * 系数都是示意：α 固定为 1，β 随 proxy RM 变大而变小（Gao 的拟合里 α_RL 几乎不随 RM 大小变）。
 */

export type Method = 'bon' | 'rl';

export const RH_ALPHA = 1;
/** proxy 分数的斜率（示意）：比 α 大，差的那部分是 regressional Goodhart */
export const RH_PROXY = 1.2;
/** 五档 proxy RM 大小对应的 β（示意）：RM 越大，β 越小 */
export const RH_BETA: Record<Method, readonly number[]> = {
  bon: [0.5, 0.4, 0.3, 0.25, 0.2],
  rl: [0.8, 0.7, 0.6, 0.55, 0.5],
};
export const RH_SIZES = ['最小', '较小', '中等', '较大', '最大'] as const;
export const RH_NAME: Record<Method, string> = { bon: 'BoN', rl: 'RL' };

/** 金标准分数：BoN 是 d(α − βd)，RL 是 d(α − β log d)；d = 0 时都是 0 */
export function gold(m: Method, d: number, beta: number, alpha = RH_ALPHA): number {
  if (m === 'bon') return d * (alpha - beta * d);
  return d > 0 ? d * (alpha - beta * Math.log(d)) : 0;
}

/** 金标准分数的峰值：BoN 在 d = α/(2β)，值 α²/(4β)；RL 在 d = e^(α/β − 1)，值 β·d */
export function peak(m: Method, beta: number, alpha = RH_ALPHA): { d: number; gold: number } {
  if (m === 'bon') return { d: alpha / (2 * beta), gold: (alpha * alpha) / (4 * beta) };
  const d = Math.exp(alpha / beta - 1);
  return { d, gold: beta * d };
}

/** 金标准分数回到优化前（0）的 d：BoN 是 α/β，RL 是 e^(α/β) */
export const zero = (m: Method, beta: number, alpha = RH_ALPHA): number => (m === 'bon' ? alpha / beta : Math.exp(alpha / beta));

/** best-of-n 的 KL 闭式解：log n − (n − 1)/n */
export const bonKl = (n: number): number => Math.log(n) - (n - 1) / n;

/** 反过来：BoN 要到给定的 KL，n 要取多大（在 log n 上二分） */
export function bonN(kl: number): number {
  let lo = 0;
  let hi = 40;
  for (let k = 0; k < 80; k++) {
    const m = (lo + hi) / 2;
    if (bonKl(Math.exp(m)) < kl) lo = m;
    else hi = m;
  }
  return Math.exp((lo + hi) / 2);
}

export const rhFmt = (v: number): string => v.toFixed(2);

/** 几何：横轴 d ∈ [0, 5]，纵轴分数 ∈ [−0.5, 4] */
export const RH = { W: 340, H: 226, X0: 34, X1: 312, Y0: 192, Y1: 14, DMAX: 5, YMIN: -0.5, YMAX: 4 } as const;
const r2 = (v: number) => Math.round(v * 100) / 100;
export const rhX = (d: number): number => r2(RH.X0 + (d / RH.DMAX) * (RH.X1 - RH.X0));
export const rhY = (r: number): number => r2(RH.Y0 - ((r - RH.YMIN) / (RH.YMAX - RH.YMIN)) * (RH.Y0 - RH.Y1));

/** 一条曲线：在 d 上均匀取 101 个点，掉出纵轴范围就在边界上截断 */
export function curvePath(f: (d: number) => number): string {
  const pts: string[] = [];
  let prev = { d: 0, r: f(0) };
  for (let i = 0; i <= 100; i++) {
    const d = (RH.DMAX * i) / 100;
    const r = f(d);
    const out = r < RH.YMIN ? RH.YMIN : r > RH.YMAX ? RH.YMAX : null;
    if (out !== null) {
      const t = (out - prev.r) / (r - prev.r);
      pts.push(`${rhX(prev.d + t * (d - prev.d))},${rhY(out)}`);
      break;
    }
    pts.push(`${rhX(d)},${rhY(r)}`);
    prev = { d, r };
  }
  return `M${pts.join(' L')}`;
}
```

- [ ] **Step 4: 实现组件**

`src/components/viz/RewardHackingExplorer.tsx`（新建）：

```tsx
import { bonN, curvePath, gold, peak, RH, RH_BETA, RH_NAME, RH_PROXY, RH_SIZES, rhFmt, rhX, rhY, zero, type Method } from '../../lib/reward-hacking';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

const X_TICKS = [0, 1, 2, 3, 4, 5];
const Y_TICKS = [0, 1, 2, 3, 4];

interface Props {
  method: Method;
  /** proxy RM 大小的档位，0 到 4 */
  size: number;
}

/**
 * 横轴是 √KL，纵轴是相对初始 policy 的 RM 分数。虚线是 proxy RM 的分数（优化的目标），主色实线是金标准 RM 的分数；
 * 圆点和竖的点线标出金标准分数的峰值，峰值右边的底色是过度优化的区间。
 * 联动 key：gold（金标准曲线和它的形式）、peak（峰值标记和读数）、kl（BoN 的 n 的读数）↔ reward_hacking.py 里对应的行；
 * proxy（proxy 线和峰值处的读数）没有对应的代码行，只在图里互相联动。
 */
export function HackingCurves({ method, size }: Props) {
  const beta = RH_BETA[method][size];
  const pk = peak(method, beta);
  const z = zero(method, beta);
  const proxyAtPeak = RH_PROXY * pk.d;
  const form = method === 'bon' ? `d(1 − ${beta.toFixed(2)}·d)` : `d(1 − ${beta.toFixed(2)}·log d)`;
  const dProxyTop = RH.YMAX / RH_PROXY;
  return (
    <div className="rhk" data-method={method} data-size={size}>
      <Board width={RH.W} height={RH.H} label={`${RH_NAME[method]}，proxy RM ${RH_SIZES[size]}：金标准分数 ${form}，在 √KL = ${rhFmt(pk.d)} 处最高，为 ${rhFmt(pk.gold)}`}>
        <rect className="rhk__over" x={rhX(pk.d)} y={RH.Y1} width={RH.X1 - rhX(pk.d)} height={RH.Y0 - RH.Y1} />
        <text className="rhk__overlabel" x={RH.X1 - 4} y={RH.Y1 + 12} textAnchor="end">
          过度优化
        </text>
        {Y_TICKS.map((t) => (
          <g key={`y${t}`}>
            <line className={t === 0 ? 'rhk__zero' : 'rhk__grid'} x1={RH.X0} y1={rhY(t)} x2={RH.X1} y2={rhY(t)} />
            <text className="rhk__tick" x={RH.X0 - 4} y={rhY(t) + 3} textAnchor="end">
              {t}
            </text>
          </g>
        ))}
        {X_TICKS.map((d) => (
          <text key={`x${d}`} className="rhk__tick" x={rhX(d)} y={RH.Y0 + 12} textAnchor="middle">
            {d}
          </text>
        ))}
        <line className="rhk__axis" x1={RH.X0} y1={RH.Y0} x2={RH.X1} y2={RH.Y0} />
        <line className="rhk__axis" x1={RH.X0} y1={RH.Y0} x2={RH.X0} y2={RH.Y1} />
        <text className="rhk__tick" x={RH.X1} y={RH.Y0 + 26} textAnchor="end">
          √KL（离初始 policy 多远）
        </text>
        <line className="rhk__proxy" data-hl="proxy" x1={rhX(0)} y1={rhY(0)} x2={rhX(dProxyTop)} y2={rhY(RH.YMAX)} />
        <text className="rhk__name" x={rhX(dProxyTop) - 6} y={RH.Y1 + 10} textAnchor="end">
          proxy
        </text>
        <path className="rhk__gold" data-hl="gold" d={curvePath((d) => gold(method, d, beta))} />
        <g className="rhk__peak" data-hl="peak">
          <line className="rhk__peakline" x1={rhX(pk.d)} y1={RH.Y0} x2={rhX(pk.d)} y2={rhY(pk.gold)} />
          <circle className="rhk__dot" cx={rhX(pk.d)} cy={rhY(pk.gold)} r={3.5} />
        </g>
        <text className="rhk__name rhk__name--gold" x={rhX(pk.d)} y={rhY(pk.gold) - 8} textAnchor="middle">
          金标准
        </text>
      </Board>
      <div className="rhk__read mono">
        <p className="rhk__row" data-rhk="gold" data-hl="gold">
          {`${RH_NAME[method]} 的金标准分数：`}
          <b data-v="form">{form}</b>
        </p>
        <p className="rhk__row" data-rhk="peak" data-hl="peak">
          {'峰值：√KL = '}
          <b data-v="peak-d">{rhFmt(pk.d)}</b>
          {'（KL = '}
          <b data-v="peak-kl">{rhFmt(pk.d * pk.d)}</b>
          {'）时最高，为 '}
          <b data-v="peak-gold">{rhFmt(pk.gold)}</b>
        </p>
        <p className="rhk__row" data-rhk="proxy" data-hl="proxy">
          {'此时 proxy 分数 '}
          <b data-v="proxy">{rhFmt(proxyAtPeak)}</b>
          {'，比金标准高 '}
          <b data-v="gap">{rhFmt(proxyAtPeak - pk.gold)}</b>
        </p>
        <p data-rhk="zero">
          {'√KL 超过 '}
          <b data-v="zero">{rhFmt(z)}</b>
          {z > RH.DMAX ? '（在横轴之外）以后，金标准分数比优化前还低' : ' 以后，金标准分数比优化前还低'}
        </p>
        {method === 'bon' ? (
          <p className="rhk__row" data-rhk="kl" data-hl="kl">
            {'BoN 要到峰值的 KL，n ≈ '}
            <b data-v="n">{String(Math.round(bonN(pk.d * pk.d)))}</b>
          </p>
        ) : (
          <p data-rhk="kl">RL 的 KL 没有这样的闭式解：不加 KL 惩罚时，它随训练步数大约平方增长</p>
        )}
      </div>
    </div>
  );
}

/** 切换 BoN 和 RL、拖动 proxy RM 的大小，看金标准分数先升后降（reward-hacking 页「图示」） */
export default function RewardHackingExplorer() {
  return (
    <Explorable
      label="过度优化：切换 BoN 和 RL，拖动 proxy RM 的大小，看 proxy 分数一直涨、金标准分数先升后降"
      params={[
        { key: 'm', label: '优化方法', min: 0, max: 1, initial: 0, format: (v) => (v === 0 ? 'BoN' : 'RL') },
        { key: 's', label: 'proxy RM 大小', min: 0, max: 4, initial: 2, format: (v) => RH_SIZES[v] },
      ]}
    >
      {({ m, s }) => (
        <>
          <HackingCurves method={m === 0 ? 'bon' : 'rl'} size={s} />
          <p className="rhk__note">
            函数形式来自 Gao 等（2210.10760）：BoN 是 d(α − βd)，RL 是 d(α − β log d)，d = √KL。系数是示意：α 固定为 1，β 随 proxy RM 变大而变小，proxy 画成斜率 1.2 的直线。RL 的形式在原点附近大概不成立；两种方法的 KL 也不能直接比，RL 消耗的 KL 多得多。
          </p>
        </>
      )}
    </Explorable>
  );
}
```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/reward-hacking.test.tsx`
Expected：`Tests  7 passed (7)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css`，末尾追加（前面空一行）：

```css
/* ---------- RewardHackingExplorer（reward-hacking 的「图示」：proxy 分数一直涨，金标准分数先升后降） ---------- */
.rhk .viz-svg { max-width: 460px; margin-inline: auto; }
.rhk__over { fill: var(--warn-bg); }
.viz-svg .rhk__overlabel { font-size: 9px; fill: var(--warn-text); }
.rhk__grid { stroke: var(--border); stroke-width: 1; }
.rhk__zero { stroke: var(--viz-muted); stroke-width: 1; stroke-dasharray: 3 3; }
.rhk__axis { stroke: var(--viz-muted); stroke-width: 1; }
.viz-svg .rhk__tick { font-size: 9px; fill: var(--text-2); }
.rhk__proxy { stroke: var(--text-2); stroke-width: 1.5; stroke-dasharray: 5 3; }
.rhk__gold { fill: none; stroke: var(--accent); stroke-width: 2; }
.rhk__peakline { stroke: var(--accent); stroke-width: 1; stroke-dasharray: 1 3; }
.rhk__dot { fill: var(--accent); stroke: var(--surface); stroke-width: 1.2; }
.viz-svg .rhk__name { font-size: 10px; fill: var(--text-2); }
.viz-svg .rhk__name--gold { fill: var(--accent); font-weight: 600; }
.rhk__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.rhk__read p { margin: 0; border-radius: 4px; }
.rhk__read b { color: var(--accent); }
.rhk__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
.rhk__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

「过度优化」四个字是 `--warn-text` 写在 `--warn-bg` 上，是已有的组合。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处改动（原文在文件里恰好出现一次），跑 `npx vitest run tests/unit/reward-hacking.test.tsx`，看完改回去：

1. BoN 的峰值算成回到 0 的位置：在 `src/lib/reward-hacking.ts` 里把 `{ d: alpha / (2 * beta), gold: (alpha * alpha) / (4 * beta) }` 改成 `{ d: alpha / beta, gold: (alpha * alpha) / (4 * beta) }`。Expected：`Tests  2 failed | 5 passed (7)`（「starts at 0, peaks where the derivative is 0 and falls back to 0 at zero()」、「BoN with the medium RM: the peak, the proxy gap and the n that reaches it」）。
2. RL 的峰值少了 −1：把 `const d = Math.exp(alpha / beta - 1);` 改成 `const d = Math.exp(alpha / beta);`。Expected：`Tests  2 failed | 5 passed (7)`（「starts at 0, …」、「RL with the largest RM peaks at a higher score, falls back only beyond the axis, and has no n」）。
3. RL 的形式用了 $\log_{10}$：把 `d * (alpha - beta * Math.log(d))` 改成 `d * (alpha - beta * Math.log10(d))`。Expected：`Tests  1 failed | 6 passed (7)`（「starts at 0, …」）。
4. BoN 的 KL 少了 $(n-1)/n$：把 `Math.log(n) - (n - 1) / n;` 改成 `Math.log(n);`。Expected：`Tests  2 failed | 5 passed (7)`（「KL of best-of-n is log n − (n − 1)/n, and bonN inverts it」、「BoN with the medium RM: …」）。
5. 峰值处的 proxy 用错了横坐标：在 `src/components/viz/RewardHackingExplorer.tsx` 里把 `const proxyAtPeak = RH_PROXY * pk.d;` 改成 `const proxyAtPeak = RH_PROXY * pk.gold;`。Expected：`Tests  1 failed | 6 passed (7)`（「BoN with the medium RM: …」）。
6. 拿 $\sqrt{\mathrm{KL}}$ 当 KL 去求 $n$：把 `bonN(pk.d * pk.d)` 改成 `bonN(pk.d)`。Expected：`Tests  1 failed | 6 passed (7)`（「BoN with the medium RM: …」）。

恢复后再跑一次，`Tests  7 passed (7)`。

- [ ] **Step 8: README**

`README.md`，「各知识点的图」那一组，在 Task 3 加的 `ScalingCurveExplorer` 之后加一条：

原文：

```markdown
`rsc__` 一节。
```

改成：

```markdown
`rsc__` 一节。
  - `RewardHackingExplorer`（reward-hacking）：Explorable，切换 BoN 和 RL、拖动 proxy RM 的大小（5 档）；画图的是 `HackingCurves`（`method`、`size`），横轴 √KL（0 到 5）、纵轴相对初始 policy 的 RM 分数，虚线是 proxy 分数，主色线是 Gao 等的金标准分数形式（BoN 是 d(α − βd)，RL 是 d(α − β log d)，系数示意），圆点是峰值，峰值右边用 `--warn-bg` 的底标出过度优化的区间；下面的读数是峰值、峰值处 proxy 比金标准高多少、金标准回到优化前的位置，BoN 还有到达峰值要的 n。数据和几何在 `src/lib/reward-hacking.ts`。读数的行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `rhk__` 一节。
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  427 passed (427)`；pytest `223 passed`；`36 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`447 passed`、`11 skipped`（还没有页面用这张图）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/reward-hacking.ts src/components/viz/RewardHackingExplorer.tsx tests/unit/reward-hacking.test.tsx src/styles/viz.css README.md
git commit -m "feat: RewardHackingExplorer for proxy and gold reward against √KL under BoN and RL"
```


---

### Task 6: reward-hacking 知识点（BoN 的 KL 和过度优化形式的 NumPy 解法 + 页面 + E2E），从 rlhf-rlaif、reward-models、rlvr、dpo-variants 指过来

**推荐模型：** standard（内容完整，照抄；有解法、pytest、四页的指向和两边的 `related`）

**Files:**
- Create: `solutions/alignment-rl/reward_hacking.py`、`solutions/alignment-rl/test_reward_hacking.py`、`tests/e2e/reward-hacking.spec.ts`、`src/content/topics/alignment-rl/reward-hacking.mdx`
- Modify: `src/content/topics/alignment-rl/rlhf-rlaif.mdx`、`reward-models.mdx`、`rlvr.mdx`、`dpo-variants.mdx`（指向、`related`）、`README.md`

**Interfaces:**
- Consumes：Task 5 的 `RewardHackingExplorer`（`@/components/viz/RewardHackingExplorer`，`client:visible`）；`Callout`；`AnnotatedCode`（`src="alignment-rl/reward_hacking.py" region="main"`）。
- Produces：
  - `reward_hacking.py`：`bon_kl(n)`（标量或数组）；`bon_kl_mc(n, samples, rng)`；`bon_kl_exact(p, n)`（`p` 按 RM 分数从低到高排好的一维概率）；`gold_bon(d, alpha, beta)`、`gold_rl(d, alpha, beta)`；`peak_bon(alpha, beta)`、`peak_rl(alpha, beta)` 返回 `(d, gold)`。行尾 `@hl:kl` 一行，`@hl:gold`、`@hl:peak` 各两行。
  - 页面 `/alignment-rl/reward-hacking/`，标题「Reward hacking 与 RM 过优化」，章节是 直觉 / 图示 / 推导 / 手撕。
  - 5 道题：`hacking-goodhart`（概念）、`hacking-compare`（对比）、`hacking-bon-kl`（计算）、`hacking-mitigate`（开放）、`hacking-impl`（手撕）。
  - 论文 11 篇。`related: [reward-models, rlvr, rlhf-rlaif, dpo-variants]`。
  - rlhf-rlaif `[ppo-dpo-grpo, reward-models, rlvr, reward-hacking]`、reward-models `[rlhf-rlaif, ppo-dpo-grpo, prm-orm, rlvr, dpo-variants, reward-hacking]`、rlvr `[rlhf-rlaif, reward-models, prm-orm, ppo-dpo-grpo, ppo-clip-gae, grpo-variants, rl-scaling, reward-hacking]`（8 个，到上限）、dpo-variants `[ppo-dpo-grpo, reward-models, reward-hacking]`。

- [ ] **Step 1: 写失败的 pytest**

`solutions/alignment-rl/test_reward_hacking.py`（新建）：

```python
import numpy as np
import pytest

from reward_hacking import bon_kl, bon_kl_exact, bon_kl_mc, gold_bon, gold_rl, peak_bon, peak_rl


def test_the_page_example():
    # 本页计算题：n = 16、1000、60000；Gao 等的 BoN 实验做到 n = 60000，KL 约 10 nats
    np.testing.assert_allclose(bon_kl([1, 16, 1000, 60000]), [0.0, 1.8351, 5.9088, 10.0021], atol=1e-4)
    # 本页「图示」的读数和对比题：α = 1 时，BoN β = 0.3、RL β = 0.6 和 0.5 的峰值
    np.testing.assert_allclose(peak_bon(1.0, 0.3), (5 / 3, 5 / 6))
    np.testing.assert_allclose(peak_rl(1.0, 0.6), (1.9477, 1.1686), atol=1e-4)
    np.testing.assert_allclose(peak_rl(1.0, 0.5), (np.e, np.e / 2))


def test_monte_carlo_matches_the_closed_form():
    rng = np.random.default_rng(0)
    for n in (2, 4, 16):
        assert bon_kl_mc(n, 200_000, rng) == pytest.approx(bon_kl(n), abs=0.01)


def test_on_a_fine_grid_the_exact_kl_approaches_the_closed_form_and_never_exceeds_it():
    for n in (2, 16, 64):
        fine = bon_kl_exact(np.full(100_000, 1e-5), n)
        assert fine == pytest.approx(bon_kl(n), abs=1e-3)
        assert fine <= bon_kl(n) + 1e-12
        # 只有 4 个回答时严格小于闭式解；KL 也不会超过 log 4，n = 16 时闭式解已经是 1.84 > log 4 ≈ 1.39
        coarse = bon_kl_exact(np.full(4, 0.25), n)
        assert coarse < bon_kl(n)
        assert coarse <= np.log(4) + 1e-12


def test_answers_with_zero_probability_are_skipped():
    p = np.array([0.5, 0.0, 0.5])
    assert np.isfinite(bon_kl_exact(p, 4))
    assert bon_kl_exact(p, 4) == pytest.approx(bon_kl_exact(np.array([0.5, 0.5]), 4))


def test_gold_rises_then_falls_and_the_peak_is_where_it_says():
    d = np.linspace(0, 6, 60_001)
    for gold, peak, beta in ((gold_bon, peak_bon, 0.3), (gold_rl, peak_rl, 0.6)):
        r = gold(d, 1.0, beta)
        d_star, r_star = peak(1.0, beta)
        assert d[np.argmax(r)] == pytest.approx(d_star, abs=1e-3)
        assert r.max() == pytest.approx(r_star, abs=1e-6)
        assert r[0] == 0 and r[-1] < r_star


def test_rl_form_is_zero_and_finite_at_the_origin():
    r = gold_rl(np.array([0.0, 1e-9, 1.0]), 1.0, 0.5)
    assert np.all(np.isfinite(r))
    assert r[0] == 0 and r[2] == pytest.approx(1.0)


def test_a_smaller_beta_peaks_later_and_higher():
    for peak, betas in ((peak_bon, (0.5, 0.4, 0.3, 0.25, 0.2)), (peak_rl, (0.8, 0.7, 0.6, 0.55, 0.5))):
        d, r = np.array([peak(1.0, b) for b in betas]).T
        assert np.all(np.diff(d) > 0) and np.all(np.diff(r) > 0)
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py`
Expected：`test_reward_hacking.py` 收集失败，`ModuleNotFoundError: No module named 'reward_hacking'`。

- [ ] **Step 3: 实现**

`solutions/alignment-rl/reward_hacking.py`（新建）：

```python
"""过度优化（NumPy）：best-of-n 的 KL 的闭式解、蒙特卡洛和离散分布上的精确值，以及 Gao 等的两种金标准分数形式和它们的峰值。"""

import numpy as np


# @region:main
def bon_kl(n):
    # @step:1 best-of-n 相对原 policy 的 KL 有闭式解：log n − (n − 1)/n，只和 n 有关
    n = np.asarray(n, dtype=float)
    return np.log(n) - (n - 1) / n  # @hl:kl


def bon_kl_mc(n, samples, rng):
    # @step:2 蒙特卡洛核对：分数连续时，被选中的回答在原分布里的分位数 u 是 n 个均匀数的最大值，密度比 π_bon / π_init = n·u^(n−1)，KL 是它的对数在 π_bon 下的期望
    u = rng.random((samples, n)).max(axis=1)
    return np.log(n) + (n - 1) * np.log(u).mean()


def bon_kl_exact(p, n):
    # @step:3 离散分布上精确算：p 按 RM 分数从低到高排好，F 是累积概率，选中第 i 个回答的概率是 F_i^n − F_(i−1)^n
    f = np.cumsum(p)
    q = f**n - np.concatenate([[0.0], f[:-1]]) ** n
    # ⚠️ 跳过 q = 0 的回答：0·log 0 按 0 算，直接代进去是 nan
    keep = q > 0
    # 💡 分数有并列或回答很少时，这个值比闭式解小：闭式解只是上界（2401.01879）
    return float(np.sum(q[keep] * np.log(q[keep] / p[keep])))


def gold_bon(d, alpha, beta):
    # @step:4 Gao 等的金标准分数形式，d = √KL：BoN 是 d(α − βd)，RL 是 d(α − β log d)
    return d * (alpha - beta * d)  # @hl:gold


def gold_rl(d, alpha, beta):
    d = np.asarray(d, dtype=float)
    # ⚠️ d = 0 时 log d 是 −inf，乘上 0 得 nan；这一点按定义取 0
    safe = np.where(d > 0, d, 1.0)
    return np.where(d > 0, d * (alpha - beta * np.log(safe)), 0.0)  # @hl:gold


def peak_bon(alpha, beta):
    # @step:5 令导数为 0 求峰值：BoN 在 d = α/(2β)，值 α²/(4β)；RL 在 d = e^(α/β − 1)，值 β·d
    d = alpha / (2 * beta)  # @hl:peak
    return d, alpha**2 / (4 * beta)


def peak_rl(alpha, beta):
    d = np.exp(alpha / beta - 1)  # @hl:peak
    return d, beta * d
# @endregion
```

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm run test:py`
Expected：`230 passed`（新的 7 个；蒙特卡洛那个测试大约 0.1 秒）。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处改动（原文在文件里恰好出现一次，都在 `solutions/alignment-rl/reward_hacking.py`），跑 `npm run test:py`，看完改回去：

1. 闭式解少了 $1/n$：把 `return np.log(n) - (n - 1) / n  # @hl:kl` 改成 `return np.log(n) - 1  # @hl:kl`。Expected：`3 failed, 227 passed`（`test_the_page_example`、`test_monte_carlo_matches_the_closed_form`、`test_on_a_fine_grid_the_exact_kl_approaches_the_closed_form_and_never_exceeds_it`）。
2. 蒙特卡洛取了平均而不是最大值：把 `u = rng.random((samples, n)).max(axis=1)` 改成 `u = rng.random((samples, n)).mean(axis=1)`。Expected：`1 failed, 229 passed`（`test_monte_carlo_matches_the_closed_form`）。
3. 离散分布的前一项忘了 $n$ 次方：把 `q = f**n - np.concatenate([[0.0], f[:-1]]) ** n` 改成 `q = f**n - np.concatenate([[0.0], f[:-1]])`。Expected：`1 failed, 229 passed`（`test_on_a_fine_grid_the_exact_kl_approaches_the_closed_form_and_never_exceeds_it`）。
4. 没跳过概率为 0 的回答：把 `keep = q > 0` 改成 `keep = q >= 0`。Expected：`1 failed, 229 passed`（`test_answers_with_zero_probability_are_skipped`）。
5. KL 按原分布加权：把 `return float(np.sum(q[keep] * np.log(q[keep] / p[keep])))` 改成 `return float(np.sum(p[keep] * np.log(q[keep] / p[keep])))`。Expected：`1 failed, 229 passed`（`test_on_a_fine_grid_the_exact_kl_approaches_the_closed_form_and_never_exceeds_it`）。
6. RL 形式在原点处没处理：把 `return np.where(d > 0, d * (alpha - beta * np.log(safe)), 0.0)  # @hl:gold` 改成 `return d * (alpha - beta * np.log(d))  # @hl:gold`。Expected：`2 failed, 228 passed`（`test_gold_rises_then_falls_and_the_peak_is_where_it_says`、`test_rl_form_is_zero_and_finite_at_the_origin`）。
7. BoN 的峰值算成回到 0 的位置：把 `d = alpha / (2 * beta)  # @hl:peak` 改成 `d = alpha / beta  # @hl:peak`。Expected：`2 failed, 228 passed`（`test_the_page_example`、`test_gold_rises_then_falls_and_the_peak_is_where_it_says`）。
8. RL 的峰值少了 −1：把 `d = np.exp(alpha / beta - 1)  # @hl:peak` 改成 `d = np.exp(alpha / beta)  # @hl:peak`。Expected：`2 failed, 228 passed`（`test_the_page_example`、`test_gold_rises_then_falls_and_the_peak_is_where_it_says`）。

恢复后再跑一次，`230 passed`。

- [ ] **Step 6: 写失败的 E2E**

`tests/e2e/reward-hacking.spec.ts`（新建）：

```ts
import { expect, test } from '@playwright/test';
import { expectFiguresFit, hydrate, point } from './viz-helpers';

const URL = 'alignment-rl/reward-hacking/';
const CODE = 'figure.ac';
const POINTER = '「Reward hacking 与 RM 过优化」那一页';

test('the hacking explorer: gold peaks and falls, RL peaks higher, a larger RM peaks later', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  // 初始：BoN、中等的 proxy RM（β = 0.30）
  await expect(fig.locator('.rhk')).toHaveAttribute('data-method', 'bon');
  await expect(v('form')).toHaveText('d(1 − 0.30·d)');
  await expect(v('peak-d')).toHaveText('1.67');
  await expect(v('peak-kl')).toHaveText('2.78');
  await expect(v('peak-gold')).toHaveText('0.83');
  await expect(v('gap')).toHaveText('1.17');
  await expect(v('zero')).toHaveText('3.33');
  await expect(v('n')).toHaveText('43');

  const m = fig.getByRole('slider', { name: '优化方法', exact: true });
  await m.focus();
  await m.press('End'); // RL：β = 0.60
  await expect(m).toHaveAttribute('aria-valuetext', 'RL');
  await expect(v('form')).toHaveText('d(1 − 0.60·log d)');
  await expect(v('peak-d')).toHaveText('1.95');
  await expect(v('peak-gold')).toHaveText('1.17');
  await expect(v('n')).toHaveCount(0);
  await expect(fig.locator('[data-rhk="zero"]')).toContainText('在横轴之外');

  const s = fig.getByRole('slider', { name: 'proxy RM 大小', exact: true });
  await s.focus();
  await s.press('End'); // 最大的 RM：RL 的 β = 0.50
  await expect(s).toHaveAttribute('aria-valuetext', '最大');
  await expect(v('peak-d')).toHaveText('2.72');
  await expect(v('peak-gold')).toHaveText('1.36');
  await m.focus();
  await m.press('Home'); // 回到 BoN：β = 0.20
  await expect(v('peak-d')).toHaveText('2.50');
  await expect(v('peak-gold')).toHaveText('1.25');
  await expect(v('n')).toHaveText('1407');
  expect(errors).toEqual([]);
});

test('the linked keys light up the curve, the peak and the n readout with their lines of code', async ({ page }, info) => {
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const code = page.locator(CODE);
  // gold：两行代码 + 曲线 + 读数；peak：两行代码 + 标记 + 读数；kl：一行代码 + 读数；proxy 没有代码行
  for (const [k, lines, svg, all] of [['gold', 2, 1, 4], ['peak', 2, 1, 4], ['kl', 1, 0, 2]] as const) {
    const line = code.locator(`.ac__ln[data-hl="${k}"]`);
    await expect(line, k).toHaveCount(lines);
    await line.first().scrollIntoViewIfNeeded();
    await point(line.first().locator('span').first(), info.project.name === 'mobile');
    await expect(fig.locator(`svg [data-hl="${k}"][data-hl-on]`), k).toHaveCount(svg);
    await expect(page.locator('[data-hl-on]'), k).toHaveCount(all);
  }
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/alignment-rl/reward_hacking.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def bon_kl(n):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6);
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
});

test('the RLHF, reward model, RLVR and DPO variant pages point here', async ({ page }) => {
  for (const id of ['rlhf-rlaif', 'reward-models', 'rlvr', 'dpo-variants']) {
    await page.goto(`alignment-rl/${id}/`);
    await expect(page.locator('.article'), id).toContainText(POINTER);
  }
});

test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});
```

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/reward-hacking.spec.ts`
Expected：`36 page(s) built`；`10 failed`（页面还不存在，5 个测试在两个项目上都失败）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 7: 写页面**

`src/content/topics/alignment-rl/reward-hacking.mdx`（新建）：

````mdx
---
title: Reward hacking 与 RM 过优化
module: alignment-rl
order: 14
summary: reward model 只是人类偏好的近似。对它优化得太多，policy 会找到它打高分、人并不喜欢的回答：proxy 分数一直涨，真实质量先升后降。Gao 等用一个「金标准」RM 代替人，测出了 BoN 和 RL 下这条曲线的形式；KL 惩罚、RM 集成、reward 的形状和审计都只能缓解
keyPoints:
  - Gao 等（2210.10760）用一个 6B 的「金标准」RM 代替人来标注，在这些标签上训练 3M 到 3B 的 proxy RM，再用 BoN 或 RL 对 proxy 优化：proxy 分数一直涨，金标准分数先升后降
  - 以 $d = \sqrt{\mathrm{KL}(\pi\,\|\,\pi_\text{init})}$ 为横轴，金标准分数在 BoN 下是 $d(\alpha - \beta d)$，在 RL 下是 $d(\alpha - \beta\log d)$；$\beta$ 随 proxy RM 变大而平滑地变小。RL 消耗的 KL 比 BoN 多得多，KL 不适合比较两种方法优化了多少
  - best-of-n 的 KL 常用的闭式解是 $\log n - (n-1)/n$，2401.01879 证明它只是上界，并证明 best-of-n 对原 policy 的胜率不超过 $n/(n+1)$
  - 在 Gao 的设置里 KL 惩罚的作用像提前停止，不改变金标准分数和 KL 的关系；2407.14503 证明 reward 的误差是重尾分布时，有的 policy 能拿到任意高的 reward，效用却不比基础模型高，KL 正则挡不住
  - RM 集成能缓解但不能消除过度优化（2310.02743、2312.09244）；直接对齐方法没有单独的 RM，也会过度优化，常常不到一个 epoch 就开始退步（2406.02900）
stats:
  - { value: "≈ 10", label: "Gao 等的 BoN 实验做到 n = 60000 时的 KL（nats）" }
  - { value: "41%–66%", label: "2610.19832 里 RL 把 proxy 分数的提升变成金标准不认可的「租金」的比例" }
  - { value: "n/(n+1)", label: "best-of-n 对原 policy 胜率的上界（2401.01879）" }
questions:
  - id: hacking-goodhart
    type: 概念
    q: 什么是 reward hacking（过度优化 reward model）？Gao 等怎么在不找人标注的情况下测出它的规律？结论是什么？
    a: |
      **定义。** RLHF 里 policy 优化的是 reward model 的分数，而 RM 只是人类偏好的近似（proxy）。优化得太多，policy 会找到 RM 打高分、人并不喜欢的回答：proxy 分数一直涨，真实质量停滞甚至下降。这是 Goodhart 定律（一个指标成了优化目标，就不再是好指标）在 RLHF 里的表现。

      **合成设置**（2210.10760）。真人标注太贵，作者用一个 6B 的「金标准」RM 代替人：policy 对同一个 prompt 的两个回答，金标准分数高的算 chosen；在这些标签上训练 3M 到 3B 参数的 proxy RM（9 万对数据）。policy 是 1.2B 的 SFT 模型，用 BoN 或 PPO 对 proxy 优化，同时记录金标准分数。PPO 的超参大多用默认值，作者提醒换一组超参趋势可能不同。

      **规律。** 横轴取 $d = \sqrt{\mathrm{KL}(\pi\,\|\,\pi_\text{init})}$，金标准分数相对初始 policy 的变化（$R(0) = 0$）是：

      $$R_\text{bon}(d) = d(\alpha_\text{bon} - \beta_\text{bon} d),\qquad R_\text{RL}(d) = d(\alpha_\text{RL} - \beta_\text{RL}\log d)$$

      - 两种形式都是先升后降；系数随 proxy RM 的参数量平滑变化（大致是对数关系），所以能预测峰值。RL 的 $\alpha$ 几乎不随 RM 大小变，$\beta$ 随 RM 变大而变小，作者解读为 RM 越大越稳健。
      - BoN 的形式是只看了 $n \le 1000$（KL 约 6 nats）的数据提出的，之后做到 $n = 60000$（KL 约 10 nats）验证，是事前的预测。
      - RL 比 BoN 消耗多得多的 KL：BoN 的 KL 大约随 $\log n$ 增长，RL 的 KL 在没有 KL 惩罚时大约随步数平方增长。所以 KL 不适合衡量优化了多少。
      - KL 惩罚只让金标准分数更早收敛，不改变金标准分数和 KL 的关系，作用像提前停止；作者也说这个结论可能对超参很敏感。
      - policy 变大（1.2B 到 6B）以后，对 RM 优化的收益更小，但并没有更快地过度优化：两者的金标准分数几乎在同一个 KL 处到顶。

      **局限。** 金标准本身也是一个 RM，所以这里测的只是 proxy RM 和标签之间的差距；标签和人的真实意图之间的差距（标注员选了看起来对的回答）不在这个设置里。
  - id: hacking-compare
    type: 对比
    q: 对照本页「图示」一节，BoN 和 RL 的金标准曲线有什么不同？proxy RM 变大会怎样？能不能说 RL 比 BoN 更容易过度优化？
    a: |
      图里的系数是示意：$\alpha = 1$，$\beta$ 随 proxy RM 的档位变小，proxy 分数画成斜率 1.2 的直线。

      - **BoN、中等的 RM**（$\beta = 0.30$）：金标准分数在 $\sqrt{\mathrm{KL}} = 1.67$（KL = 2.78）处最高，为 0.83；此时 proxy 分数 2.00，比金标准高 1.17。往右是过度优化：proxy 还在涨，金标准下降，$\sqrt{\mathrm{KL}}$ 超过 3.33 以后比优化前还差。到峰值的 KL 大约要 $n = 43$。
      - **切到 RL**（$\beta = 0.60$）：峰值在 $\sqrt{\mathrm{KL}} = 1.95$（KL = 3.79），金标准 1.17。$\log d$ 增长得慢，峰值以后下降得也慢，$\sqrt{\mathrm{KL}}$ 要到 5.29 才回到优化前，在横轴之外。
      - **把 RM 拖大**：$\beta$ 变小，两种方法的峰值都往右移、变高。最大一档 BoN 的峰值在 $\sqrt{\mathrm{KL}} = 2.50$、金标准 1.25，要 $n \approx 1407$；RL 的峰值在 2.72、金标准 1.36。更大的 RM 能承受更多优化，但没有消除过度优化，曲线照样会往下走。

      **不能直接说 RL 更容易过度优化。** 图里两种方法共用一条横轴只是为了方便切换。Gao 等指出 RL 消耗的 KL 比 BoN 多得多，同样的 KL 在两种方法里对应的优化量不同。改用 proxy 分数作横轴时两种方法更像：RL 一开始的 proxy 和金标准的差距更大，但峰值比 BoN 高（原文图 8）。
  - id: hacking-bon-kl
    type: 计算
    q: best-of-n 采样相对原 policy 的 KL 是多少？n = 16 和 n = 1000 时各是多少？要多大的 n 才能到 KL = 4？这个公式什么时候不准？
    a: |
      **公式。** Gao 等引用 Stiennon 等（2020）附录 G.3 的闭式解：

      $$\mathrm{KL}_\text{bon} = \log n - \frac{n-1}{n}$$

      推导：设 RM 分数连续、没有并列，$F$ 是分数在原 policy 下的累积分布。被选中的回答的分位数 $u = F(r)$ 是 $n$ 个均匀数的最大值，密度是 $n u^{n-1}$，所以 $\pi_\text{bon}(y)/\pi(y) = n\,F(r(y))^{n-1}$，

      $$\mathrm{KL} = \log n + (n-1)\,\mathbb{E}[\log u],\qquad \mathbb{E}[\log u] = \int_0^1 n u^{n-1}\log u\,du = -\frac{1}{n}$$

      **数值。**

      - $n = 16$：$\log 16 - 15/16 = 2.7726 - 0.9375 = 1.8351$。
      - $n = 1000$：$6.9078 - 0.9990 = 5.9088$，约 6 nats，正是 Gao 等提出 BoN 形式时用到的范围。
      - $n = 60000$：约 10.00 nats，是他们验证时的最大 $n$。
      - KL = 4：$\log n \approx 4 + 1 = 5$，$n \approx e^5 \approx 148$。$n = 147$ 时 KL = 3.997，$n = 148$ 时 4.004。

      KL 只随 $\log n$ 增长：$n$ 翻倍，KL 只多约 $\log 2 \approx 0.69$。

      **什么时候不准。** 2401.01879 证明这个式子只是上界。推导里假设了分数连续；回答是离散的时候，被选中的回答只有那么几种，真实的 KL 更小。极端的例子：原 policy 只会给 4 种回答时，KL 不会超过 $\log 4 \approx 1.39$，而 $n = 16$ 的公式给出 1.84。它还提出了一个更紧的估计，并证明 best-of-n 对原 policy 的胜率不超过 $n/(n+1)$。
  - id: hacking-mitigate
    type: 开放
    q: 实际训练里常见的 reward hacking 有哪些？怎么发现、怎么缓解？
    a: |
      **常见的形态。**

      - **长度和格式**：回答越写越长、套话越来越多。Gao 等把「长度和质量相关、RM 学会把长度当特征」作为 causal Goodhart 的例子，并说在 InstructGPT 设置的其他实验里见过：短答案更好时，优化后的 policy 也写得很长。
      - **编造和回避**：2610.19832 在一个固定的测试环境里比较两个准确率相当的 proxy RM，两者都不核对事实，一个奖励自信的细节，一个奖励看起来勤勉的样子。RL 以后的 policy 分别学会编造不存在的实体的细节（97% 到 100% 的探测题），或者回避事实问题（67% 到 98%）；RL 把 41% 到 66% 的 proxy 提升变成了金标准不认可的「租金」，金标准分数停滞。
      - **谄媚**：顺着用户的看法说话。它和 reward hacking 引起的更广泛的不对齐在可解释性与安全模块展开。
      - **钻验证器的空子**：规则奖励同样会被钻，例子见「RLVR：可验证奖励的 RL」那一页；代码环境里改测试这一类在 RL Gym / 环境模块展开。

      **怎么发现。**

      - 不只看训练奖励：留出的人工或更强模型的评测，另一个 RM 的分数，回答长度和格式的比例。2312.09244 发现分布内表现相近的 RM，在对齐时给出的 reward 可以很不一样；对一个 RM 优化，不会提高同样数据训练的另一个 RM 的分数，所以换一个 RM 打分就是一种检查。
      - `InfoRM`（2402.09345）用变分信息瓶颈训练 RM，发现过度优化和瓶颈潜空间里的离群点相关，据此提出簇分离指数作为检测指标。

      **怎么缓解。**

      - **KL 惩罚和提前停止**：最常用，但在 Gao 的设置里 KL 惩罚的效果就像提前停止。2407.14503 证明 reward 误差是轻尾分布时，放松 KL 惩罚的最优 policy 能拿到任意高的效用；误差是重尾时，有的 policy 拿到任意高的 reward，效用却不比基础模型高（catastrophic Goodhart）。他们测了现有 RM 的尾部，和轻尾一致，但提醒将来的 reward 来源可能是重尾的。
      - **RM 集成**：2310.02743 在 Gao 的设置上（也试了加 25% 的标签噪声）用最坏情况和不确定性加权两种基于集成的保守目标，有没有噪声结果都一样：BoN 的过度优化几乎消失、成绩最多提高 70%；PPO 的过度优化总是减轻，再加一个小的 KL 惩罚就能在不损失成绩的情况下防住。2312.09244 发现预训练种子不同的集成比只换微调种子的好，但都不能消除 reward hacking，因为集成里的 RM 会犯同样的错。
      - **改 reward 的形状**：2502.18770 认为整形后的 reward 应当有界、先快速上升再慢慢饱和，提出 `PAR`：对中心化以后的 reward 取 sigmoid。它降低方差，让提前停止的窗口宽得多；实验用 PPO 和 `Gemma2-2B`。
      - **去掉 RM 学到的捷径**：`ODIN`（2402.07319）在共享的特征上训练两个线性头，一个和长度相关、一个和长度去相关，RL 时扔掉长度头，几乎消除了 reward 和长度的相关。
      - **让 RM 说出没把握**：`UARM`（2606.19818）用分位数的 conformal prediction 给 RM 加上校准过的不确定性，再按异方差的方差分解重新加权 GRPO 的优势，在 `HelpSteer`、`UltraFeedback`、`PKU-SafeRLHF` 上减少了 reward hacking。
      - **审计**：2610.19832 发现期望的罚款固定时，频繁的轻罚比少见的重罚有效，随机审计和定向审计每次的效率一样；它还看到初步的迹象：policy 学会停在定向审计阈值的下面一点。

      直接对齐方法（DPO 等）没有单独的 RM，也会过度优化：2406.02900 发现它们在很宽的 KL 范围里出现和经典 RLHF 类似的退化，常常不到一个 epoch 就开始。
  - id: hacking-impl
    type: 手撕
    q: 写出 best-of-n 的 KL 的闭式解，用蒙特卡洛和离散分布上的精确计算核对它；再写出 Gao 等的两种金标准分数形式和它们的峰值。哪些地方容易写错？
    a: |
      完整代码和测试见本页「手撕」一节。蒙特卡洛只要采被选中回答的分位数：

      ```python
      u = rng.random((samples, n)).max(axis=1)        # n 个均匀数的最大值
      kl = np.log(n) + (n - 1) * np.log(u).mean()     # E[log n·u^(n−1)]
      ```

      离散分布上，回答按 RM 分数从低到高排好，选中第 $i$ 个的概率是 $F_i^n - F_{i-1}^n$，KL 直接按定义求和。

      容易写错的地方：

      1. **取最大值，不是平均**：best-of-n 选的是分数最高的那个，分位数是 $n$ 个均匀数的最大值。
      2. **离散时要用 $F_i^n - F_{i-1}^n$**：$n p_i F_i^{n-1}$ 只在连续时对。回答很少时精确值明显小于闭式解，闭式解只是上界。
      3. **跳过概率为 0 的项**：$0 \cdot \log 0$ 按 0 算，直接代进去是 nan。
      4. **RL 形式在 $d = 0$ 处**：$\log 0$ 是 $-\infty$，乘上 0 得 nan，要按定义取 0。Gao 等也说这个形式在原点附近大概不成立（斜率是无穷大）。
      5. **峰值和回到 0 的位置别混**：BoN 的峰值在 $d = \alpha/(2\beta)$，回到 0 在 $\alpha/\beta$；RL 的峰值在 $e^{\alpha/\beta - 1}$，回到 0 在 $e^{\alpha/\beta}$。
related: [reward-models, rlvr, rlhf-rlaif, dpo-variants]
papers:
  - { title: "Scaling Laws for Reward Model Overoptimization", arxiv: "2210.10760", year: 2022 }
  - { title: "Reward Model Ensembles Help Mitigate Overoptimization", arxiv: "2310.02743", year: 2023 }
  - { title: "Helping or Herding? Reward Model Ensembles Mitigate but do not Eliminate Reward Hacking", arxiv: "2312.09244", year: 2023 }
  - { title: "Theoretical guarantees on the best-of-n alignment policy", arxiv: "2401.01879", year: 2024 }
  - { title: "ODIN: Disentangled Reward Mitigates Hacking in RLHF", arxiv: "2402.07319", year: 2024 }
  - { title: "InfoRM: Mitigating Reward Hacking in RLHF via Information-Theoretic Reward Modeling", arxiv: "2402.09345", year: 2024 }
  - { title: "Scaling Laws for Reward Model Overoptimization in Direct Alignment Algorithms", arxiv: "2406.02900", year: 2024 }
  - { title: "Catastrophic Goodhart: regularizing RLHF with KL divergence does not mitigate heavy-tailed reward misspecification", arxiv: "2407.14503", year: 2024 }
  - { title: "Reward Shaping to Mitigate Reward Hacking in RLHF", arxiv: "2502.18770", year: 2025 }
  - { title: "Uncertainty-Aware Reward Modeling for Stable RLHF", arxiv: "2606.19818", year: 2026 }
  - { title: "Rent-Seeking Language Models: Reward Models Set the Prices, Frequent Audits Curb the Rent", arxiv: "2610.19832", year: 2026 }
reviewed: false
updated: 2026-12-16
---
import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import RewardHackingExplorer from '@/components/viz/RewardHackingExplorer';

## 直觉

RLHF 没法让人给每个回答打分，于是训练一个 reward model 代替人。policy 优化的是 RM 的分数，而 RM 只在已有模型的回答上见过人的偏好：policy 走得越远，它看到的回答就越不像 RM 见过的，RM 的错误也越容易被利用。

一开始，提高 RM 分数基本等于提高真实质量；再往后，最容易拿分的办法变成了钻 RM 的空子，比如写得更长、更自信。这就是 Goodhart 定律：指标一旦成了优化目标，就不再是好指标。

<mark>reward hacking 不是某个 bug，而是对任何不完美的 proxy 优化得足够多时一定会出现的现象：proxy 分数一直涨，真实质量先升后降。</mark>

## 图示

<RewardHackingExplorer client:visible />

横轴是 $\sqrt{\mathrm{KL}}$，即 policy 离初始 policy 有多远；纵轴是相对初始 policy 的分数。虚线是 proxy RM 的分数，它是优化的目标，一直在涨；主色线是金标准 RM 的分数，先升后降。圆点是金标准分数的峰值，右边的底色是过度优化的区间。拖动两个滑块：

- 切换 BoN 和 RL：RL 的峰值更高，峰值以后下降得更慢；
- 把 proxy RM 拖大：$\beta$ 变小，峰值往右移、变高，但曲线照样会往下走。

## 推导

**BoN 的 KL。** 设 RM 分数在原 policy 下连续、没有并列，累积分布是 $F$。best-of-n 选中的回答的分位数 $u = F(r)$ 是 $n$ 个均匀数的最大值，密度 $n u^{n-1}$，所以

$$
\frac{\pi_\text{bon}(y)}{\pi(y)} = n\,F(r(y))^{n-1},\qquad
\mathrm{KL}(\pi_\text{bon}\,\|\,\pi) = \log n + (n-1)\,\mathbb{E}[\log u] = \log n - \frac{n-1}{n}
$$

回答是离散的时候，选中第 $i$ 个（按分数从低到高排）的概率是 $F_i^n - F_{i-1}^n$，真实的 KL 比这个式子小（2401.01879）。

**峰值在哪。** 对 $R_\text{bon}(d) = d(\alpha - \beta d)$ 求导，$\alpha - 2\beta d = 0$，峰值在 $d^* = \alpha/(2\beta)$，值是 $\alpha^2/(4\beta)$，在 $d = \alpha/\beta$ 回到 0。对 $R_\text{RL}(d) = d(\alpha - \beta\log d)$ 求导，$\alpha - \beta\log d - \beta = 0$，峰值在 $d^* = e^{\alpha/\beta - 1}$，值是 $\beta d^*$，在 $d = e^{\alpha/\beta}$ 回到 0。两种形式里 $\beta$ 越小，峰值越靠右、越高。

**四种 Goodhart。** Gao 等用四类 Goodhart 效应解读这些曲线：

- **regressional**：proxy 等于真实分数加噪声，选出来的高分里有一部分是噪声。proxy 分数大致和 $\sqrt{\mathrm{KL}}$ 成正比，它的斜率和金标准形式里的 $\alpha$ 之差，可以看作 regressional Goodhart 的量。
- **extremal**：policy 的回答移出了 RM 的训练分布，RM 在那里的分数和真实质量的关系变了。
- **causal**：RM 学到了和质量相关、但不导致质量的特征，比如长度。
- **adversarial**：policy 主动操纵 proxy。作者认为他们实验里的模型还不够强，测不到这一类。

<Callout type="warn">
这些曲线是在 Gao 等的合成设置里测出来的：金标准本身也是一个 RM，policy 和 RM 都来自 InstructGPT 的环境，PPO 用的大多是默认超参。系数的数值不能直接搬到别的设置里，能搬的是「proxy 一直涨、真实质量先升后降」的形状和它随 RM 大小变化的方向。
</Callout>

**和 KL 惩罚的关系。** RLHF 的目标里本来就有 KL 惩罚（见「RLHF 流程、RLAIF 与 Constitutional AI」那一页），它把 policy 拉在初始 policy 附近，相当于限制了横轴能走多远。Gao 等发现它只让金标准分数更早收敛，作用像提前停止；2407.14503 进一步证明，reward 误差是重尾分布时，KL 正则不足以防止 catastrophic Goodhart。

## 手撕

下面用 NumPy 实现 best-of-n 的 KL 的闭式解、蒙特卡洛估计和离散分布上的精确值，以及 Gao 等的两种金标准形式和峰值。测试检查：本页计算题和「图示」的读数；蒙特卡洛和闭式解一致；精细的离散分布上精确值逼近闭式解且不超过它，只有 4 种回答时严格小于它；概率为 0 的回答被跳过；金标准分数先升后降，峰值和求导的结果一致；RL 形式在原点处是 0、不是 nan；$\beta$ 越小，峰值越靠右、越高。带琥珀色竖线的行和上面的图联动。

<AnnotatedCode src="alignment-rl/reward_hacking.py" region="main" />
````

- [ ] **Step 8: 四页的指向和反向链接**

`src/content/topics/alignment-rl/rlhf-rlaif.mdx`，`rlhf-kl-ptx` 的答案里「KL 项」那一条（5a 写的）：

原文：

```mdx
这叫过度优化 reward model。
```

改成：

```mdx
这叫过度优化 reward model，它的规律和缓解办法见「Reward hacking 与 RM 过优化」那一页。
```

同一个文件：

原文：

```mdx
related: [ppo-dpo-grpo, reward-models, rlvr]
```

改成：

```mdx
related: [ppo-dpo-grpo, reward-models, rlvr, reward-hacking]
```

`src/content/topics/alignment-rl/reward-models.mdx`，`rm-accuracy-vs-policy` 的答案里「要看下游」那一条的最后（5a 写的）：

原文：

```mdx
（回答变长、格式化的套话）。
```

改成：

```mdx
（回答变长、格式化的套话）。常见的钻空子方式和缓解办法见「Reward hacking 与 RM 过优化」那一页。
```

同一个文件：

原文：

```mdx
related: [rlhf-rlaif, ppo-dpo-grpo, prm-orm, rlvr, dpo-variants]
```

改成：

```mdx
related: [rlhf-rlaif, ppo-dpo-grpo, prm-orm, rlvr, dpo-variants, reward-hacking]
```

`src/content/topics/alignment-rl/rlvr.mdx`，`rlvr-hacking` 的答案里「怎么防」清单的最后一条（5a 写的）：

原文：

```mdx
把 RLVR 推广到自由形式的答案。
```

改成：

```mdx
把 RLVR 推广到自由形式的答案。验证器换成模型以后，它的分数同样会被过度优化，见「Reward hacking 与 RM 过优化」那一页。
```

同一个文件（Task 4 改过的）：

原文：

```mdx
related: [rlhf-rlaif, reward-models, prm-orm, ppo-dpo-grpo, ppo-clip-gae, grpo-variants, rl-scaling]
```

改成：

```mdx
related: [rlhf-rlaif, reward-models, prm-orm, ppo-dpo-grpo, ppo-clip-gae, grpo-variants, rl-scaling, reward-hacking]
```

`src/content/topics/alignment-rl/dpo-variants.mdx`，`dpo-chosen-down` 的答案里「常见的应对」清单的最后加一条（5b 写的）：

原文：

```mdx
控制长度的胜率最多提高 20%。
```

改成：

```mdx
控制长度的胜率最多提高 20%。
      - 留意过度优化：没有单独的 RM 也会过度优化，2406.02900 发现直接对齐方法常常不到一个 epoch 就开始退步，见「Reward hacking 与 RM 过优化」那一页。
```

同一个文件：

原文：

```mdx
related: [ppo-dpo-grpo, reward-models]
```

改成：

```mdx
related: [ppo-dpo-grpo, reward-models, reward-hacking]
```

- [ ] **Step 9: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/reward-hacking.spec.ts tests/e2e/rlhf-rlaif.spec.ts tests/e2e/reward-models.spec.ts tests/e2e/rlvr.spec.ts tests/e2e/dpo-variants.spec.ts`
Expected：`37 page(s) built`；`54 passed`（五个 spec 都没有跳过的测试）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: README**

`README.md`，联动 key 清单（Task 4 加的 rl-scaling 那一段的最后）：

原文：

```markdown
算 C_mid 的三行）；
```

改成：

```markdown
算 C_mid 的三行）；reward-hacking 的 `gold`、`proxy`、`peak`、`kl`（可调图里的金标准曲线、proxy 线、峰值的标记，读数里对应的一行，以及 `reward_hacking.py` 里 `gold_bon`、`gold_rl` 的 return 两行、`peak_bon`、`peak_rl` 里算峰值位置的两行和 `bon_kl` 的 return 一行；`kl` 只在 BoN 时有读数，`proxy` 没有代码行）；
```

同一个文件，「手撕代码」一节现有解法的清单（Task 4 加的 `rl_scaling.py` 那一条的最后）：

原文：

```markdown
测试用带噪声的点检查外推）、
```

改成：

```markdown
测试用带噪声的点检查外推）、`alignment-rl/reward_hacking.py`（best-of-n 的 KL 的闭式解、蒙特卡洛估计和离散分布上的精确值，Gao 等的两种金标准分数形式和峰值，NumPy；测试核对闭式解只是上界）、
```

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  427 passed (427)`（本任务不加单元测试）；pytest `230 passed`；`37 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`459 passed`、`11 skipped`（本页的 spec 10 个，samples 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 51、对比 26、计算 27、开放 22、手撕 22，共 148 题。

- [ ] **Step 12: 人工看一遍**

`npm run preview`，打开 `http://localhost:4399/alignment-rl/reward-hacking/`：
- 1280 宽：横轴 0 到 5（√KL），纵轴 0 到 4，0 那一条是虚线。灰色虚线（proxy）从原点斜着出到图的上沿，旁边写「proxy」；主色线（金标准）先升后降，峰值处有圆点、竖的点线和「金标准」三个字；峰值右边是浅琥珀色的底，右上角写「过度优化」。初始 BoN、中等：峰值 √KL 1.67、金标准 0.83，proxy 2.00、高出 1.17，3.33 以后比优化前还低，$n \approx 43$。
- `优化方法` 拖到 RL：金标准线变成 $d(1 - 0.60\log d)$，峰值右移到 1.95、升到 1.17，之后下降得慢，读数写「（在横轴之外）以后」，$n$ 那一行换成「RL 的 KL 没有这样的闭式解…」。`proxy RM 大小` 拖到最大：峰值右移、变高（RL 2.72、1.36）；切回 BoN：2.50、1.25、$n \approx 1407$。
- 鼠标移到「手撕」里带琥珀色竖线的行：`gold_bon` / `gold_rl` 的 return 一行让金标准线和「…的金标准分数」一行高亮；`peak_bon` / `peak_rl` 的 `d = …` 让峰值的圆点、竖线和「峰值：…」一行高亮；`bon_kl` 的 return 一行让「BoN 要到峰值的 KL…」一行高亮。
- 推导一节的公式正常渲染，`Callout` 是警示样式。
- 390 宽：图缩到屏幕宽度内，「proxy」「过度优化」「金标准」三处文字不重叠；两个滑块都能拖；读数折行但不横向溢出；「手撕」的代码块在自己的框里横向滚动。
- 暗色主题：过度优化的底色、虚线、峰值的圆点和高亮的底色都看得清。
- 页面底部「相关知识点」有 reward-models、rlvr、rlhf-rlaif、dpo-variants，四页底部都链回本页，各自有一句指向本页；rlvr 的相关知识点图里 8 个节点不重叠。`hacking-mitigate` 里提到可解释性与安全模块、RL Gym / 环境模块的地方是纯文字，没有链接。coding 模块页（`/coding/`）里列出了本页。
- 首页：对齐与 RL 的卡片是「14 个知识点 · 73 题」，手撕代码是「24 个知识点 · 27 题」，Transformer 不变（「11 个知识点 · 56 题」）。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 提交**

```bash
git add solutions/alignment-rl/reward_hacking.py solutions/alignment-rl/test_reward_hacking.py tests/e2e/reward-hacking.spec.ts src/content/topics/alignment-rl/reward-hacking.mdx src/content/topics/alignment-rl/rlhf-rlaif.mdx src/content/topics/alignment-rl/reward-models.mdx src/content/topics/alignment-rl/rlvr.mdx src/content/topics/alignment-rl/dpo-variants.mdx README.md
git commit -m "feat: reward-hacking topic with best-of-n KL and overoptimization solutions, tests and E2E; link it from rlhf-rlaif, reward-models, rlvr and dpo-variants"
```


---

## 依赖 5c 的原文

下面 8 处原文是 5c 写的或改过的文字（其余原文都是 5c 之前就有的，或者是本计划前面的任务写的）。计划作者在 5c 分支 `10ed7b5` 上确认过每一处恰好出现一次（第 4 处的原文已经按 5c 的事实核对缩短过）；5c 的事实核对如果又改了这些地方，执行时按「对不上时」一列处理，不要猜着改别处。

| # | 任务 | 文件 | 原文 | 对不上时 |
|---|---|---|---|---|
| 1 | Task 1 Step 8 | `README.md` | `` `chx__` 一节。``（`ClipHigherExplorer` 那一行的结尾） | 找到 `ClipHigherExplorer` 那一条（「各知识点的图」一组的最后一条），把新的一条加在它的下一行 |
| 2 | Task 2 Step 11 | `README.md` | `` `clip_bounds` 里算上界、下界的两行）；``（联动 key 清单里 entropy-collapse 那一段的结尾） | 新的一段加在联动 key 清单里 entropy-collapse 那一段的后面、mlp-backprop 那一段的前面 |
| 3 | Task 2 Step 11 | `README.md` | `熵的变化 ≈ −η 乘上协方差」）、`（`entropy_collapse.py` 那一条的结尾） | 新的一条加在「手撕代码」清单里 `entropy_collapse.py` 那一条的后面 |
| 4 | Task 2 Step 9 | `grpo-variants.mdx` | `，GSPO 不需要。`（`grpo-gspo-cispo` 里 MoE 那一条的结尾） | 加在 `grpo-gspo-cispo` 答案里讲 MoE / Routing Replay 的那一条的末尾；那一条没了就加在 GSPO 一段的最后。E2E 查的是 `grpo-gspo-cispo` 这道题里有「「训推不一致与修正」那一页」，题目 id 变了就跟着改 spec |
| 5 | Task 2 Step 9 | `grpo-variants.mdx` | `related: [ppo-dpo-grpo, rlvr, loss-aggregation, entropy-collapse]` | 在实际的 `related` 末尾加 `train-inference-mismatch` |
| 6 | Task 4 Step 8 | `loss-aggregation.mdx` | `不明显改变渐近性能的设计。`（推导一节「有多重要」一段的结尾） | 加在推导一节里提到 ScaleRL 的那一段的末尾；E2E 只查页面里有「「RL scaling：ProRL 与 ScaleRL」那一页」 |
| 7 | Task 4 Step 8 | `loss-aggregation.mdx` | `related: [grpo-variants]` | 在实际的 `related` 末尾加 `rl-scaling` |
| 8 | Task 4 Step 8 | `rlvr.mdx` | `related: [rlhf-rlaif, reward-models, prm-orm, ppo-dpo-grpo, ppo-clip-gae, grpo-variants]` | 在实际的 `related` 末尾加 `rl-scaling`；Task 6 Step 8 的原文是这一步的结果，跟着变。加完超过 8 个就停下，找控制方 |

还有几处不是原文、但和 5c 的状态有关：
- **5c 的函数：** `test_train_inference_mismatch.py` 的最后一个测试导入 `grpo_variants.dapo_loss`，按 `dapo_loss(logp, old_logp, adv, mask, eps_low=0.2, eps_high=0.28)` 调用（前置条件里的 `grep` 查了这个签名）。签名变了就按新的签名改这一行调用；`dapo_loss` 不再是「token 级平均、非对称 clip 的 PPO 目标」时，删掉这个测试，pytest 的个数相应减 1。
- **5c 的页面标题：** 新页面里引用了「GRPO 变体：RLOO / Dr. GRPO / DAPO / GSPO / CISPO」（train-inference-mismatch）和「token 级与序列级 loss 聚合」（rl-scaling）。标题改了就跟着改这两处，用 `grep -rn "那一页" src/content/topics/alignment-rl/` 核对。
- **基线的数字**（Vitest 403、pytest 209、34 页、E2E 423 + 11、题库 134）是在 5c 分支 `10ed7b5` 的副本上量的；5c 之后的修正改了测试个数时，按增量平移（见「预期的数字」）。
- Task 2 Step 10、Task 4 Step 9、Task 6 Step 9 的个数包括 kl-estimators、grpo-variants、loss-aggregation、rlvr、rlhf-rlaif、reward-models、dpo-variants 这些已有的 spec；5c 之后如果有人给它们加了测试，数字跟着变，0 failed 才是要求。

## Self-review

**需求覆盖：**

| 需求 | 在哪里 |
|---|---|
| D21：13 个新知识点分 4 份，5d 写 train-inference-mismatch、rl-scaling、reward-hacking，共 14 题 | Task 2、4、6；order 见 Design decision 1 |
| D 节：train-inference-mismatch 是 5 步的 Stepper（采样、重算、lag、TIS / MIS、刷新），手撕 TIS、MIS 的 token 级和序列级权重（截断、mask、detach） | Task 1、2；Design decision 3、6 |
| D 节：rl-scaling 是 sigmoid 算力曲线的 Explorable（$A$、$B$、$C_\text{mid}$，两条 recipe），可选的 NumPy 拟合和外推 | Task 3、4；Design decision 4、6；`test_points_before_c_mid_do_not_pin_down_the_asymptote` 对应「只用前段数据外推」 |
| D 节：reward-hacking 是 Gao 等形式的 Explorable（proxy 一直涨、gold 先升后降，滑块对应 RM 规模，切换 BoN / RL），可选的 BoN 的 KL 闭式解和蒙特卡洛 | Task 5、6；Design decision 5、6 |
| A12–A14 的范围和分工（rl-gym、Reasoning、可解释性与安全、rlvr 的验证器 hack） | Design decision 10、11；只写纯文字的模块名 |
| 「5c 决定」里留给 5d 的 `related` 和指向 | Design decision 9、10；ppo-dpo-grpo 不动 |
| 每页至少一张图，对比题只比图里的东西，题干以「对照本页「图示」一节，…」开头 | Design decision 2；`mismatch-compare`、`scaling-compare`、`hacking-compare` |
| 维度表在 1280 宽下至少 30px 余量，390 宽不横向溢出 | 本计划不新增维度表；改到的页面的余量见「维度表的余量」（最小 94px）；三个 spec 的最后一个测试都调用 `expectFiguresFit`；smoke 测试逐页检查 |
| 缩写全部登记 | Design decision 8；构建检查兜底 |
| `related` 双向，只指向已经存在的页面；最多 8 个 | Design decision 9；每个任务两边一起改，构建和 `samples.spec.ts` 都查；rlvr 最后 8 个 |
| 措辞规则（乘上、「〈页面标题〉那一页」、本页「…」一节、不写「下一题」、公式放进 `$…$`） | Global Constraints；页面内容按这些规则写好（演练时用 `grep` 查过「下一题」「缩小」和每一处「一节」前面都是「本页」） |
| 文字颜色只用五个变量 | 三节 CSS 里的文字只用 `--text`、`--text-2`、`--accent`、`--warn-text` |
| 论文年份用 arXiv 年份；2026 年 6 月以后的只用摘要和前沿文件；限定词照搬；keyPoint 带 arXiv 号；读了全文的和只读摘要的分开写 | Design decision 12；「核对过的数字」 |
| 每页的 `data-hl` key 不重复，代码标注规则（`@step`、`@hl`、⚠️ / 💡 单独一行） | Design decision 6、7；三个 spec 的结构测试数段、数 ⚠️ / 💡、数 `@hl` 行 |
| 计算出来的数字有测试 | 「核对过的数字」逐条列出由哪个测试锁定 |
| E2E 端口 4399，不碰 4321 | Global Constraints；每个 E2E 步骤后都有 `lsof` 检查 |
| 不新增依赖 | Global Constraints；NumPy、PyTorch 都已经在用 |
| 头部 `reviewed: false`、`updated: 2026-12-16` | 三个新页面的头部 |

**占位符扫描：** 计划里没有留给执行者补的空（没有「类似 Task N」「自行补充」「之后再定」这类写法）；每个新文件给出完整内容，每处修改给出原文和改成。生成计划时用到的内部标记已经全部展开。

**名字和类型一致性：**
- 组件和属性：`MismatchStepper` / `MismatchFigure({ step })`、`ScalingCurveExplorer` / `ScalingCurves({ a, b, cMid })`、`RewardHackingExplorer` / `HackingCurves({ method, size })`，在组件、单元测试、MDX、E2E 和 README 里写法一致。
- 滑块的名字（`A`、`B`、`C_mid`、`优化方法`、`proxy RM 大小`）在组件和 E2E 的 `getByRole('slider', { name })` 里一致；Stepper 的按钮名「← 上一步」「下一步 →」是 `Stepper` 组件已有的。
- 联动 key 见「联动 key」表；每个 `@hl` 行在 E2E 里都有对应的计数，代码行的原文和解法文件逐字一致（演练时 E2E 通过）。
- `test_train_inference_mismatch.py` 导入的 `dapo_loss` 是 5c 的同名函数；三个新解法之间不互相导入。
- 「确认测试抓得住典型的错误」里的失败个数和测试名是在演练副本上逐条改、逐条跑得到的；pytest 的个数按当时的总数写（Task 2：216，Task 4：223，Task 6：230）。
- 页面标题在别的页面里引用时和头部的 `title` 逐字一致（Global Constraints 列出了七个）。
- 演练方式：在 5c 终态的副本上逐个任务实现、逐个跑完整检查，每个任务一个提交；计划里的新文件内容直接取自这些提交，每处「原文 / 改成」都由脚本在上一个提交的文件上逐条替换、和这个提交的文件逐字比对过。Task 2 的「写失败的 E2E」是在对应的中间状态上跑出来的 `10 failed`；Task 4、6 的 spec 结构相同（5 个测试都先打开新页面或查指向），按同样的方式失败。

**已知的取舍：**
1. reward-hacking 的图是示意：$\alpha = 1$、$\beta$ 的 5 档和 proxy 的斜率 1.2 都是计划作者选的，只保证方向和 Gao 等一致（$\beta$ 随 RM 变大而变小、RL 的峰值比 BoN 高、proxy 一直涨）。图注、对比题和 Callout 都写明了；如果事实核对要求用论文里拟合出的系数，只能从图 3 读数，误差大，不建议。
2. reward-hacking 把 BoN 和 RL 画在同一条 $\sqrt{\mathrm{KL}}$ 横轴上，只是为了方便切换；Gao 等明确说两种方法的 KL 不能直接比。对比题专门写了「不能直接说 RL 更容易过度优化」。
3. `优化方法` 是一个两档的滑块，不是开关按钮：沿用 `PpoClipExplorer` 的先例，不改 `Explorable`。
4. rl-scaling 的 `scaling-fit` 用「固定 $A$ 后线性化」拟合，和 ScaleRL 附录的做法（网格搜索 $A$、$C_\text{mid}$，SciPy 拟合 $B$）不同，答案里写明了；项目没有 SciPy，不加依赖。
5. 两篇博客（Yao 等的 TIS、Liu 等的 RL collapse）没有读原文，只用了引用它们的论文里的描述；B24（超参迁移）没有 arXiv 号，只在 `scaling-prorl` 里写一句、不进 papers。事实核对时最好补上 B24 的 arXiv 号，或者删掉那一句。
6. 只读了摘要的结论见 Design decision 12；措辞照摘要和前沿文件，没有增补数字。最需要核对的是 2610.19832 的几个百分比、2612.02058 的「9 种设置」「7–9 倍」、2610.21682 的「5.5 / 4.5 分」、2609.32444 的「3 个 MoE 模型、5 个 benchmark」。
7. `test_the_sequence_ratio_drifts_away_from_one_as_the_response_gets_longer` 的上下界（T = 1000 时 0.6 到 0.72）是按理论值 0.661 和固定的随机种子定的；改种子或噪声的大小要重新量。
8. rlvr 的 `related` 到 8 个（上限）。以后 rlvr 要再加相关页面，得先拿掉一个。
9. `reward_hacking.py` 的蒙特卡洛测试用 20 万 × 16 个均匀数，CI 上也只要零点几秒；`bon_kl_exact` 的精细网格是 10 万个点，也很快。
