# Plan 11c：预训练的目标和阶段（预训练蒸馏、多 token 预测、mid-training 与退火、面向 RL 的 mid-training）Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 第二阶段第 6 批（D100：`rl-basics` → `rl-gym` → `pretraining`）的第九份计划，也是 `pretraining`（「预训练」）三份计划（11a、11b、11c）的最后一份。11c 写 order 8–11 的四页：前两页是比 one-hot 更多的监督信号（用老师的 logits 训小模型、每个位置多预测几个 token），后两页是 D98 的两个 mid-training 知识点（最后阶段怎样换数据、RL 之前让底座先见过哪些推理），共 21 题（前沿文件 D 节表格的第 8–11 行和表格之后「11c」的说明）。另外 11b 的 synthetic-data、data-mixing 各加一句指针和一个双向的 `related`；medusa-eagle-mtp 加一句指针和 `related`；policy-gradient、exploration-bandits、rl-reasoning-boundary 各加一句指针和 `related`，r1-style-rl、rlvr、code-env-hacking 各加一句指针（`related` 不改）。

本计划登记一个新的缩写 `WSD`（Task 6），把缩写表里 `MTP` 的 `topic` 从 medusa-eagle-mtp 改到 mtp-objective（Task 4，`desc` 不改）。做完以后 pretraining 模块有 11 个知识点、60 道题，首页「预训练」的卡片是「11 个知识点 · 60 题」，「手撕代码」是「88 个知识点 · 79 题」。约定见 `.superpowers/sdd/batch1-conventions.md`；本计划的决定追加在那里的「11c 决定」一节（规划时已经先写好了一版，执行时按实际情况更新）。本计划写成后放在 `docs/superpowers/plans/2026-12-20-plan-11c-objectives-stages.md`。

| 知识点 | order | 图 | 手撕 | 题数 |
|---|---|---|---|---|
| `pretraining-distillation`（预训练蒸馏：用老师的 logits 训小模型） | 8 | Compare（`KdTargetPanel` 四个面板，静态，示意）：上文「今天天气很」、数据里的下一个 token 是「热」，10 个玩具 token 上编好的老师分布（0.4 到 0.005）；one-hot、完整的老师分布、前 3 个除以它们的和 0.77、前 3 个照抄加放剩下 0.23 的「其余」桶；读数是要存的概率个数（0、10、3、3）和学生等于老师时学生 logits 上梯度的绝对值之和（1.5、0、0.46、0）；维度表 5 列 | 必做，CPU PyTorch：`pretraining_distillation.py`（`kd_loss`、`teacher_topk`、`topk_kd_loss`、`topk_storage_bytes`、`full_storage_bytes`、`figure_readouts`） | 5 |
| `mtp-objective`（多 token 预测作为训练目标） | 9 | Stepper（`MtpStepper`，`client:visible`，示意）：6 个 token 的序列上五步：下一个 token；Gloeckle 等的 3 个并行头（共享主干和 unembedding）；DeepSeek-V3 深度 1 的串行模块（本页记作 $n = 2$）；损失的权重（并行头各 1，串行模块乘 $\lambda/(n-1)$，前 10T token 0.3、后 4.8T 0.1）；同时留在内存里的 logits（一起反传 3 份，一个头一个头地反传 1 份） | 必做，CPU PyTorch：`mtp_objective.py`（`mtp_targets`、`ParallelMTP`、`head_loss`、`parallel_loss`、`parallel_backward_one_head_at_a_time`、`rms_norm`、`SequentialMTP`、`sequential_loss`） | 5 |
| `mid-training-annealing`（Mid-training 与退火：最后阶段喂什么数据） | 10 | Compare（`AnnealTimelinePanel` 三个面板，静态，示意）：同一条训练进度轴上的单阶段余弦（降到峰值的 10%）、WSD（恒定到 80%，最后 20% 线性降到 0，从衰减开始换成退火的配比）、从 50% 的 checkpoint 分出 3 条各 10% 的短退火（每条一份候选数据）；读数是换数据的时机和评估一份数据要多训多少（100%、20%、10%）；维度表 4 列 | 可选，写了（Design decision 5）：纯 Python `mid_training_annealing.py`（`wsd_lr`、`cosine_lr`、`phase_mixture`、`tokens_per_source`、`staged_sample`），题目里没有手撕题 | 5 |
| `mid-training-for-rl`（面向推理和 RL 的 mid-training） | 11 | Explorable（`RlExposureExplorer`，`client:visible`，示意）：$K = 8$ 种解法的 softmax 策略，只有一种对；mid-training 接触度（正确解法的初始 logit，−8 到 1，初值 −2）、学习率 $\eta$（0.25 到 4，5 档，初值 1）、步数（20 到 800，6 档，初值 100）三个滑块；精确的期望策略梯度下成功率的曲线、接触度 −6、−4、−2、0 的灰色参照曲线和 50% 的虚线；读数是初始成功率、到 50% 的步数和横轴最后一步的成功率 | 可选，写了（Design decision 5）：NumPy `mid_training_for_rl.py`（`initial_logits`、`expected_pg_step`、`success_curve`、`steps_to_threshold`、`figure_readouts`），题目里没有手撕题 | 6 |

**Architecture:**
- **Task 1、3、5、7 是四张图，各排在用它的知识点之前。**
  - 数据和公式放在 `src/lib/`（`kd-targets.ts`、`mtp-objective.ts`、`anneal-recipes.ts`、`rl-exposure.ts`），是纯函数，用 Vitest 测；组件用 `renderToStaticMarkup` 测。两个 Compare 面板（`KdTargetPanel({ kind })`、`AnnealTimelinePanel({ kind })`）是静态的，页面里不加 `client:` 指令；Stepper 和 Explorable 的画图部分是命名导出的 `MtpFigure({ step })`、`RlExposurePlot({ x, lr, steps })`，单元测试直接渲染它们，不经过按钮和滑块。
  - 每张图在 `solutions/pretraining/` 里有一个 Python 孪生（Task 2、4、6、8 的解法），读数逐个对上，守卫也对等（TypeScript 拒绝的坏值，Python 一样拒绝）；页面上写出的数在两边的测试里都钉到页面的位数（「11a 审核后确认的事实」）。
- **图里的数都是确定的。** 第一张图是 10 个编好的概率上的闭式计算（KL 和它的梯度用中心差分核对），第二张是计数，第三张是学习率调度的闭式，第四张是精确的期望策略梯度（不采样），一步一步迭代。没有随机数。
- **Task 2、4、6、8 各写一个知识点：** 解法和 pytest、内容（MDX，`src/content/topics/pretraining/`）、E2E，以及已有页面的指向和 `related`。代码里带 `@hl` 的行和图联动。`mid_training_for_rl.py` 的测试从 `solutions/rl-basics/baseline_advantage.py` 导入 `gradient` 对照（`pytest.ini` 的 `pythonpath` 里已经有这个目录）；别的解法不从别的文件导入。
- **页数：** 106 → 107（Task 2）→ 108（Task 4）→ 109（Task 6）→ 110（Task 8）。模块页、首页、`samples.spec.ts`、`smoke.spec.ts` 都按 `src/content` 自动算。
- **已有页面只加指向、改 `related`：** 一共 49 处「原文 / 改成」。其中 31 条原文（用了 40 次）在本计划开始以前就在分支上，逐条列在末尾「依赖已有页面的原文」，其中 7 条在 11b 的页面上、执行前要复核；其余的「原文 / 改成」锚在本计划前面的任务写的行上（README 的组件、联动 key 和解法清单接在前一个任务写的条目后面，`related` 和 spec 的断言在后面的任务里再改）。`src/styles/viz.css` 有 4 处「末尾追加」（Task 1、3、5、7），都不用原文以外的定位。
- **`related` 在用到的那个任务里补齐。** 构建检查 `related` 必须双向、指向的知识点必须存在，所以每个任务把两边一起改：pretraining-distillation 的 `related` 在 Task 2 是 `[synthetic-data]`，Task 4、6 各加一页；mid-training-annealing 的在 Task 6 是两页，Task 8 加一页。

**Tech Stack:**
- Astro 7.5（static）+ MDX、React 19（`@astrojs/react`）
- Vitest 4（`react-dom/server` 的 `renderToStaticMarkup`）、Playwright
- Python 3.12+ / pytest 9、NumPy、CPU 上的 PyTorch（都是已有的依赖）。`pretraining_distillation.py`、`mtp_objective.py` 用 PyTorch，`mid_training_for_rl.py` 用 NumPy，`mid_training_annealing.py` 只用标准库。规划时本机的 Python 是 3.14.6（numpy 2.4.6、pytest 9.0.3、torch 2.12.0），CI 版本的 venv `/private/tmp/p8d-t215` 是 Python 3.14.6、numpy 2.5.5、pytest 9.2.0、torch 2.15.0，两边的结果一样。测试不依赖哪个版本的库才有的行为、不依赖时钟和 libm 的最后一位：读数在比较前格式化成固定的位数，精确值的比较写 `rtol=0`（`math.isclose` 写 `rel_tol=0`）和明确的绝对误差，理由写在注释里；没有用 SciPy。
- 不新增依赖

**相关文档：**
- Spec：`docs/superpowers/specs/2026-12-14-llm-interview-review-site-design.md`。主要看 §3 里 pretraining 那一行、§5.2 头部字段、§5.3 手撕代码、§7.2 交互组件（Compare、Stepper、Explorable）、§7.4 联动、§9 准确性、§10 质量检查。
- 前沿检索：`.superpowers/sdd/phase2-batch6-pretraining-frontier.md`。相关的条目：A8 pretraining-distillation、A9 mtp-objective、A10 mid-training-annealing、A11 mid-training-for-rl，以及它们引用的 B、C 条目（2026 年 6 月以后的只进追问）；D 节表格的第 8–11 行和表格之后的全部说明；E 节（控制方按每条「建议」执行）。`.superpowers/sdd/progress.md` 的 D161、D162。
- 第 1 批约定和 5a–11b 的决定：`.superpowers/sdd/batch1-conventions.md`，尤其是「11a 决定」「11a 审核后确认的事实（11b 起照用）」「11b 决定」和「11b 审核后确认的事实（11c 起照用）」。
- 上一份计划：`docs/superpowers/plans/2026-12-19-plan-11b-data.md`，格式、检查顺序和 Explorable 的写法都和本计划一样；Compare 的写法见 `src/content/topics/alignment-rl/grpo-variants.mdx`，Stepper 的写法见 `src/components/viz/MdpBellmanStepper.tsx`。
- 内容范例：`src/content/topics/pretraining/scaling-laws.mdx`（本模块的记号）、`src/content/topics/rl-basics/policy-gradient.mdx`（策略梯度的记号）。

**前置条件和分支：** 11b 的八个任务和它们的修改都已提交在 `plan-11b-data` 上，规划快结束时合进了 `main`（`6d02761`）。控制方从 `main`（`6d02761` 或之后）建 `plan-11c-objectives-stages` 分支，把本计划作为一个只加这一个文件的文档提交放上去；执行也在这个分支上。规划时在 11b 的一份重放（`.superpowers/sdd/11b-logs/bundles/p11b-replay.bundle`，tip `64a261d`，和 11b 计划的文字逐字节相同，没有 11b 审核以后的修改）的拷贝上演练了 Task 1 到 Task 8，又在真仓库的 `6d02761` 上照本计划的文字重放了一遍（见「Self-review」）。

```bash
git switch plan-11c-objectives-stages
test -f docs/superpowers/plans/2026-12-20-plan-11c-objectives-stages.md && test -f src/content/topics/pretraining/synthetic-data.mdx && test -f src/content/topics/pretraining/data-mixing.mdx && test -f src/content/topics/inference/medusa-eagle-mtp.mdx && test -f src/content/topics/rl-basics/policy-gradient.mdx && test -f src/lib/baseline-advantage.ts && test -f solutions/rl-basics/baseline_advantage.py && test ! -e src/content/topics/pretraining/pretraining-distillation.mdx && test ! -e solutions/pretraining/pretraining_distillation.py && test ! -e src/lib/kd-targets.ts && echo 'ready for plan 11c'
```

Expected：打印 `ready for plan 11c`。没有打印就停下，找控制方确认分支。然后按末尾「依赖已有页面的原文」一节的检查命令逐条确认；有对不上的，按那一节的说明处理。

## Design decisions

1. **对比题：四页各一道（E12），题干都以「对照本页「图示」一节，」开头，答案里各有一条「在图上看」。** `ptdistill-compare`（四种训练目标）、`mtp-obj-compare`（下一个 token、并行头、串行模块）、`midtrain-compare`（三种做法）都只比图里画出来的东西。`rlready-compare` 照前沿文件 A11 的题目方向比推理数据放在预训练、mid-training、SFT 三个阶段的效果，图里只有接触度一个旋钮，「在图上看」一条写明三个阶段在图里都是把它往上抬、图分不出它们，分得出的是后面的 RL 要走几步。**这一道要用户在批次审核时确认**；不同意的改成概念题（id、题数不变，题库的对比和概念各差 1）。
2. **任务顺序、order、前缀和标题。** `KdTargetPanel`（Task 1）→ pretraining-distillation（2）→ `MtpStepper`（3）→ mtp-objective（4）→ `AnnealTimelinePanel`（5）→ mid-training-annealing（6）→ `RlExposureExplorer`（7）→ mid-training-for-rl（8）。四页都有图，每页前面一个图任务，一共八个。order 照前沿文件 D 表：8、9、10、11。题目 id 前缀照前沿文件：`ptdistill-`、`mtp-obj-`、`midtrain-`、`rlready-`。CSS 前缀 `kdp__`、`mtx__`、`anp__`、`epg__`。
3. **记号：** 损失写 $\mathcal L$（不写 $L$）。pretraining-distillation 的温度 $\tau$、和数据的交叉熵混合的系数 $\lambda$、前 $K$ 个、老师和学生的分布 $p_T$、$p_S$、桶里的质量 $r_T$、$r_S$，在它的「推导」第一段定下。mtp-objective 的预测深度写 $n$（每个位置预测 $n$ 个 token，多出来的是 $n - 1$ 个；DeepSeek-V3 的深度 1 就是 $n = 2$），不用 $D$（本模块里 $D$ 是 token 数），串行模块的权重 $\lambda$。mid-training-annealing 的训练进度、峰值和下限在它的「推导」里定义。mid-training-for-rl 照「策略梯度定理与 REINFORCE」那一页写 $J$、$\pi$、$R$ 和 logits $z$，学习率是 $\eta$，解法的个数 $K$，正确解法 $y^{*}$，初始成功率 $J_0$；不写 $\beta$。每页一个符号只有一个意思，每个符号都在本页定义。
4. **缩写表：** Task 4 把 `MTP` 的 `topic` 改成 `mtp-objective`，`desc` 不改（和第 5 批给 `KV`、`FP8` 改 topic 的做法一样；medusa-eagle-mtp 上 `MTP` 的弹窗从此有「详解」链接）。Task 6 登记 `WSD`（`topic` 是 mid-training-annealing）。权重平均不写 `SWA`。不写 `KD`、`NTP`、`CPT`、`TPP`、`BPB`、`LR`、`WD`、`QA`（写「问答」）、`URL`、`HTML`、`PII`、`NLL`、`EMA`、`OOD`、`CE`、`LM`、单数的 `FLOP`，也不写没有登记的会议缩写（`ICLR`、`COLM`、`ACL`、`EMNLP`）；`MATH8K`、`AMC23`、`GSM-Infinite`、`Omni-MATH`、`MATH-500` 这类基准名在正文和 keyPoints 里放反引号，标题、`summary`、`stats` 里不写没有登记的全大写词。
5. **两个可选的手撕都写了，都不出手撕题。** 前沿文件 D 表把 mid-training-annealing（纯 Python 的分阶段采样器）和 mid-training-for-rl（NumPy 的期望策略梯度、到阈值的步数）的手撕写成可选。两页都写了解法：前者是「推导」里 token 数和调度的验算，后者是计算题 `rlready-steps` 的 54、348、18281 的验算，也是 Task 7 的图的 Python 孪生。两页的题目方向（前沿文件 A10、A11）里都没有手撕题，所以页面有「手撕」一节、题目里没有手撕题（先例 D162 和 11b 的 data-constrained-scaling）。首页「手撕代码」的卡片按有「手撕」一节的知识点数，Task 6、Task 8 后各多 1 个知识点、题数不变。**要用户在批次审核时确认**；不同意的话删掉解法和测试、本页的「手撕」一节和代码一侧的 `@hl`，图照样联动。
6. **「示意」。** 四张图的图注都有「示意」：蒸馏的老师分布是编的，MTP 的序列只有 6 个 token，三种调度的形状是按论文画的玩具，RL 的玩具里「接触度」是改一个 logit，真实的 mid-training 是让底座更常生成这类解法。
7. **mid-training-for-rl 的玩具。** $K = 8$ 种解法、只有一种对，正确解法的初始 logit 是接触度 $x$，其余 7 个是 0，所以初始成功率是 $e^x/(e^x + 7)$（不是 $e^x/8$）。每一步按精确的期望策略梯度 $z \leftarrow z + \eta\,\pi \odot (R - J)$ 更新，不采样。到 50% 的步数数「第一次不低于 50%」（$\ge$）。这一步和 rl-basics 的 `baseline_advantage.py` 的 `gradient`（单步 softmax 上的精确梯度）相同，测试对照；policy-gradient 的 `exact_gradient` 是两个 token 的树，不对照。$J_0$ 很小时步数约是 $(K-1)/(K\eta J_0)$（计算题推导）。
8. **2026 年 6 月以后的论文（D36、E11）：** 15 篇（pretraining-distillation 2、mtp-objective 2、mid-training-annealing 5、mid-training-for-rl 6），只在答案里，第一次出现写「2026 年的 xxxx（N 位作者，只看了摘要）：摘要说，…」，同一段里接着的写「同年的 xxxx（N 位作者，只看了摘要）：摘要说，…」。正文、图注和图里的字不出现它们的 id（D39）；mid-training-for-rl 的正文也不写 2612.11363、2610.12822 的数。
9. **写作口径（11a、11b 的事实核对和审核的教训，D163–D177）：**
   - 蒸馏的收益写明和什么比：Gemma 2 是和同样 token 数的下一个 token 预测比（表 6 的 2B、500B token），Minitron 是和从头训比的 token 数和算力，Busbridge 等的蒸馏 scaling law 写明只在算力低于某个阈值、或者老师已经有了的时候才划算。
   - MTP 的收益写明模型大小、数据和 benchmark（Gloeckle 等的 7B 在 200B token 代码上 $n = 4$ 最好，13B 的 HumanEval、MBPP 在表 S7，小模型变差，自然语言上 7B 基本持平）；作者在 §5 的推测写成推测。
   - mid-training 在每一页第一次出现时写「mid-training（预训练主体和后训练之间的一段）」（本计划写到 mid-training 的三页和加了句子的 exploration-bandits、rl-reasoning-boundary、r1-style-rl、rlvr 都是；mtp-objective 不写 mid-training），「退火」第一次出现时解释成学习率从峰值降下来。OctoThinker 的结论写明 3B、Long 分支、`MATH-500`，「追平 Qwen」只在这个设定下成立；2512.07783 写明 100M 的模型、合成任务，附录 A.10 的例外也写出来；Front-Loading Reasoning 的 18.57% 和表 3 的两个数都写出来，摘要的 11%、15% 写明论文没有说是哪两个数比出来的。
   - 「在图上看」的每一句在所有滑块设定下都成立，不成立的写条件（规划时用脚本把 mid-training-for-rl 的 300 个滑块设定都扫过：10 个接触度、5 档 $\eta$、6 档步数，TypeScript 和 Python 的读数和到 50% 的步数逐个相同）。
   - 引用本页的题写「本页「面试追问」一节里讲…的那道题」，不写「计算题」「对比题」「最后一题」或题目 id（D177 I3）。
   - 同一个说法在页面别处（summary、keyPoints、直觉、别的答案、图注、README、代码注释、TS 孪生）的副本一起改，规划时按说法 grep 过全页。
   - 具体的 checkpoint 和基准放反引号（11b 终审的 M5：`Llama-3.2-3B`、`OLMo 2 7B`、`Pythia 12B`、`HumanEval`、`MATH-500`），只指一个模型家族或一篇报告的名字不放（Llama、Qwen、Gemma 2、OLMo 2、Llama 3、DeepSeek-V3），数据集照 11b 不放（FineMath、MegaMath、C4）；`title`、`summary`、`stats` 里不放反引号。
10. **11a、11b 审核后确认的事实（11b、11c 起照用）：** 命中路径写 `.viz-svg .xx__hit, .viz-svg [data-hl-on] .xx__hit { … }`，点亮时要赢的规则加 `.viz-svg` 前缀，E2E 在点亮状态下查计算出的样式；颜色测试在暗色和亮色下各打开一次页面；每个参数都有测试证明它被用到了，严格不等号两边各钉一个点；页面上写出的数在两个孪生的测试里都钉到页面的位数；E2E 查正文的指针用 `.prose`，查答案里的指针用那道题（`.article` 也包含面试题，D177 T4-M7）；⚠️、💡 的注释加了守卫以后也紧贴在它解释的那一行上面（D179）；格式化的读数在恰好是 .5 的地方 Python 和 JavaScript 的舍入不同（D176 I1），本计划只有 mid-training-for-rl 的孪生格式化读数，规划时扫了 300 个滑块设定，两边逐个相同，没有一个百分数正好落在进位的中点上（离中点最近的差末位的 0.0005），所以 `fmt_pct` 不用 `Decimal`；孪生的守卫对等（D177 M6、D180 F4）：TypeScript 拒绝 NaN、Infinity、负数或非整数的地方，Python 用 `math.isfinite`、`isinstance` 一样拒绝，坏值钉在已有的测试里（测试的个数不变），守卫放在 `@step` 那一行下面、⚠️ / 💡 注释上面；页面显示的代码用到没显示的辅助函数时，「手撕」那一段写一句它是什么、在哪个文件里（D179 N2：mtp-objective 的 `Block`、`IGNORE`，mid-training-for-rl 的 `softmax`、`rewards`、`success`、`K`、`CORRECT`）；keyPoint 里只讲一篇论文的结论写 arXiv 编号（D177 I4、D180 F10）；同一篇论文前后不一致的数在页面给出数的地方都写出来（D178 M3：Gemma 2 §1 的「50 倍以上」和 §5 的「500B 是算力最优的 10 倍」推出的约 40 倍）；两个标记看起来重合时正文不数它们（D177 M4、D180 F7：mid-training-for-rl 的灰线在选中的接触度上被主色的线盖住，正文写了）。
11. **每页加了什么（和已有页面的分工）：** inference 模块的 medusa-eagle-mtp 讲 MTP 怎样当投机解码的草稿，mtp-objective 讲训练目标本身，草稿一侧只链接；站内已有的蒸馏（r1-style-rl 的推理蒸馏、kl-estimators 的 KL 方向、inference-aware-scaling 的小模型多训）在 pretraining-distillation 里按它们自己的说法链接，本页讲预训练阶段用老师 logits 的损失、存储和 top-$K$ 截断；data-mixing 讲配比怎样定，mid-training-annealing 讲最后阶段怎样换配比、怎样用短退火评估一份数据；policy-gradient、exploration-bandits、rl-reasoning-boundary、r1-style-rl、rlvr、code-env-hacking 讲 RL 能加什么、不能加什么、探索从哪里开始，mid-training-for-rl 讲 RL 之前的 mid-training 往底座里放了什么、为什么底座的初始概率决定 RL 学得多快。

### 联动 key

| 页面 | key | 图里 | 代码里 |
|---|---|---|---|
| pretraining-distillation | `hard`、`soft`、`renorm`、`rest`、`store`、`grad` | 四个面板各自的主色条；「要存的概率」读数和维度表的那一列；「学生等于老师时的梯度」读数和维度表的那一列 | `kd_loss` 的交叉熵一行和 KL 一行，`topk_kd_loss` 重新归一化的一行和桶里质量的一行，`topk_storage_bytes` 的 return（`grad` 只在图和表之间） |
| mtp-objective | `target`、`shared`、`embed`、`weight`、`head`、`trunk` | 有目标的格子；共享的 unembedding；串行模块拼进来的嵌入；损失权重的条；每个头的 logits 和主干的梯度 | `mtp_targets` 里错位的一行、`head_logits` 的 return、`sequential_loss` 里取嵌入的一行和 return、一个头一个头地反传里 `loss.backward()` 和 `z.backward(z_leaf.grad)` 两行 |
| mid-training-annealing | `cosine`、`decay`、`mix`、`switch`、`eval` | 余弦的学习率；WSD 和分叉的衰减段；退火的配比和候选数据；三个面板的「换数据」「评估一份数据」两行和维度表的两列 | `cosine_lr` 的余弦一行、`wsd_lr` 的衰减一行、`phase_mixture` 的 return（`switch`、`eval` 只在图和表之间） |
| mid-training-for-rl | `init`、`grad`、`half`、`end` | 起点和读数；主色的线和图例；50% 的虚线、到 50% 的点和读数；终点和读数 | `initial_logits` 设接触度的一行、`expected_pg_step` 算梯度的一行、`steps_to_threshold` 的比较、`success_curve` 的 return |

每页的 key 不重复；四页之间可以重复（联动只在一页之内）。

### 核对过的数字

规划时按 2026-12-19 能取到的版本读了原文的相关小节（核对笔记在 `.superpowers/sdd/11c-logs/facts-distill.md`、`facts-mtp.md`、`facts-anneal.md`、`facts-rl.md`），页面里的数都写了出处（节、式、表、图、版本）。图里的数、「推导」里代入的数和计算题的数由本计划的代码算出，测试逐个核对；「11c 决定」列出最需要再核对的事实。

### 维度表和公式的余量

两页有维度表：1280 下 pretraining-distillation 的表余 113px、mid-training-annealing 的表余 70px（要求至少 30px）。1280 下每个 display 公式的右边余量、390 下的余量和代码块在 1280 是否横向滚动，在各页面任务的「量表格、公式和代码块」一步给出（Task 2、4、6、8），规划时量到的最小值：display 余量 1280 下 424、434、442、427px，390 下 14、24、32、17px；1280 下四页的代码块都不滚，390 下 AnnotatedCode 在自己的框里滚（294、338、309、222px）。

## Global Constraints

- **端口：** 绝不使用、也不探测 4321 端口（本机另有一个无关的服务）。
  - E2E 只用这一种方式运行：`env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test`。只跑某个文件时在后面加路径，例如 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/mtp-objective.spec.ts`。4397 是规划时演练用的端口，本计划的命令都写 4397；控制方指定别的端口时，全文的 4397 一起换。
  - E2E 测的是 `dist/`，改了代码或内容要先 `npm run build`。
  - Playwright 的 `webServer` 会复用已经在这个端口上的服务：跑 E2E 前先停掉自己开的 preview，否则测到的是旧的 `dist`。端口上已经有别人的服务时换一个空端口，不要动别人的进程。
  - 跑完用 `lsof -nP -iTCP:4397 -sTCP:LISTEN` 确认没有输出。停服务只停自己开的，按自己记下的、或 `lsof` 查到的自己那个进程的 PID 停。别的代理可能同时在 4393–4396、4398、4399 上跑服务，那些进程一律不碰。跑完也查一下有没有自己留下的无头 Chromium。
  - 只监听本机：预览用 `npx astro preview --port 4397 --host 127.0.0.1`，不绑定 `0.0.0.0`。
- **shell：** 命令都写 `command grep`、`command find`。macOS 的 `sed -i` 要写成 `sed -i ''`。不带引号的 heredoc 里不要写反引号。zsh 里变量后面紧跟冒号时写成 `"${rev}:path"`。
- **每个任务的检查顺序：** `npm run typecheck` → `npx vitest run` → `npm run test:py`（和 CI 版本的 Python，见下） → `npm run build` → E2E 全量 → 题数和措辞的 `command grep`、`papers` 的核对。每一步的预期输出写在任务里。只加单元测试的任务也跑 E2E 全量：它的数字应该不变。本地 E2E 全量大约 5 到 6 分钟。机器负载很高时，偶尔有和本计划无关的测试在 `page.goto`、点击或水合上超时（规划时见过 flash-attention、maxent-rl、inference-aware-scaling 的手机项目）；单独重跑那个 spec 能过的，不算失败。
- **依赖：** 不新增任何 npm 或 Python 依赖。
- **日志和备份：** 写进 `.superpowers/sdd/11c-logs/`（`.superpowers/` 已经 gitignore；开始前 `mkdir -p .superpowers/sdd/11c-logs/bak`），不要只放在 `/tmp`。这个目录里已经有规划时演练的日志和快照（`rec/`、`tmpl/`、`work/`、`bak/`、`bundles/`、`*.out`、`*.log`、几个脚本和四份核对笔记 `facts-*.md`），不用管；备份文件的名字是文件名加 `.bak`。
- **测量工具就地运行：** `.superpowers/sdd/tools/measure.mjs`、`pre-scroll.mjs` 和 `.superpowers/sdd/11c-logs/slack390.mjs`、`svgfit.mjs` 在仓库根目录直接 `node …` 运行，不要拷进仓库根目录。`measure.mjs` 加 `SHOTS=0` 不存截图。
- **Python：** 用 `npm run test:py`，有 `.venv/` 就用里面的 Python。不要往全局 Python 里 `pip install`。只跑一个文件时在后面加路径：`npm run test:py -- solutions/pretraining/test_mtp_objective.py`。`pytest.ini` 的 `addopts` 已经有 `-q`，命令里不要再加 `-q`（两个 `-q` 会把最后的「N passed」那一行也藏掉），变异检查时用 `-q -o addopts=` 换掉它。`pytest.ini` 不用改。
  - CI 版本的 venv：规划时用的是 `/private/tmp/p8d-t215`，它是指向 `.superpowers/sdd/ci-venv` 的符号链接；不在时用 `ln -sfn "$PWD/.superpowers/sdd/ci-venv" /private/tmp/p8d-t215` 重建，不要改这个 venv。每个任务的完整检查也用它跑一遍 `python -m pytest`；没有就跳过，在报告里说。
  - 做「确认测试抓得住典型的错误」那几步时，先执行 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`，并在命令前加 `PYTHONDONTWRITEBYTECODE=1`。
  - 这几步改的文件都还没提交：恢复要靠备份，**不要用 git 的检出或还原命令恢复文件**，那会把同一任务里其他还没提交的修改也一起冲掉。改之前 `cp <文件> .superpowers/sdd/11c-logs/bak/<文件名>.bak`，看完 `cp` 回来，再用 `cmp` 确认和备份一样。
  - 变异检查和完整检查不要同时跑（AnnotatedCode 在构建时读解法文件）。提交前再清一次 `__pycache__`。
- **import 路径：** `src/lib/**` 和 `src/components/viz/**` 用相对路径（Vitest 没有 `@/` 别名）；MDX 和 `.astro` 用 `@/`；解法和测试按模块名 import（`from mid_training_for_rl import …`、`from baseline_advantage import gradient`）。
- **内容规则：**
  - 界面和正文用中文，技术术语保留英文。只用公开资料，网站对整个互联网公开。使用包容性用语。
  - 新页面的头部：`reviewed: false`、`updated: 2026-12-20`。构建拒绝未来的日期：执行在 2026-12-20 以前开始时，控制方给出执行的日期，四页一起改。不用 YAML 锚点和 `<<:` 合并键。被改的已有页面不改 `updated`，也不改 `reviewed`。`reviewed: true` 的页面一页都不改（本计划改的 synthetic-data、data-mixing、medusa-eagle-mtp、policy-gradient、exploration-bandits、rl-reasoning-boundary、r1-style-rl、rlvr、code-env-hacking 都是 `reviewed: false`）。
  - YAML 的普通标量里不能有「空格 + 冒号 + 空格」，也不能以反引号开头（这样的行整行加单引号）。keyPoints 最多 5 条，单引号里的 `'` 写成 `''`。
  - `related` 只能指向已经存在的知识点，而且必须双向，最多 8 个。构建检查，`samples.spec.ts` 也查。每个任务结束时都要双向成立。四个新页面的 `related` 照前沿文件 D 节末尾建议的写。
  - 正文的二级标题只有 `## 直觉`、`## 图示`、`## 推导`、`## 手撕`，按这个顺序。
  - 题目 `id` 用 kebab-case、全站唯一，前缀见 Design decision 2。题目 `type` ∈ 概念 / 对比 / 计算 / 开放 / 手撕。答案是 Markdown + KaTeX。正文和答案都**不用表格**，用列表（Compare 的维度表是组件，不算）。
  - 「对比」题题干以「对照本页「图示」一节，」开头；答案里有一条「**在图上看。**」对着图的读数说。
  - 论文的 `year` 用 arXiv 编号的年份。`papers` 里的 arXiv 条目按 id 排序，没有 arXiv 号的用 `url`。页面里按 id 引用的论文都进 `papers`，没引用的不进。
  - **2026 年 6 月以后的论文：** 见 Design decision 8。本计划里的内容已经按这个要求写好，照抄即可，不要自行增补数字。
  - keyPoint 写单篇论文的结论时带上 arXiv 号。
  - 全大写缩写（至少两个大写字母）必须已经登记在 `src/data/glossary.ts`，否则构建失败。代码、公式、反引号、链接地址、MDX 组件的属性、论文标题里的不算；头部的 `title`、`summary`、`keyPoints`、`stats` 的 `label` 和题目都要算。标题、`summary`、`stats` 是纯文字，不放反引号，所以那里不写没有登记的全大写词。
  - **写作口径：** 见 Design decision 9。第一次出现的术语写全称；名字放反引号。
  - 措辞（4a 终审）：完整检查里的 `command grep` 查的那几种说法都不要写（同一行里先有「少」后有「倍」也会命中，「多少」也算；「至少」也算）；倍数写「是它的 x 倍」；引用别的页面写「「〈页面标题〉」那一页」，引用别的页面的题写「「〈页面标题〉」那一页的 `id`」，引用本页写「本页「〈节名〉」一节」；正文里的数学符号放进 `$…$`，代码标识符放进反引号；一句话里最多一个全角冒号（页面标题里的冒号也算：一句只引一个带冒号的标题，引用它的那一句里不能再有别的全角冒号）；不写给写作者看的话（规划、作者、计划这类词）；颜色的说法两种主题都成立（写主色、警示色、灰色、绿色，不写深浅）。
  - 指向还没有的页面和模块（`sft-peft`、`evaluation`、`tokenization`、`optimization`、`long-context`、`distributed`）只写纯文字，不加链接。
  - 公式宽度：1280 宽下不能有被截断的公式；不要用 `\qquad` 把两个式子连成一行，放不下的用 `aligned` 拆成两行；新页面在 390 上不能有滚动的公式。
  - 代码块宽度：答案里的代码块和 AnnotatedCode 在 1280 上不能横向滚动，注释写短、不要对齐注释，长的一行拆成两行。
  - MDX 里组件属性不能出现 `>`。正文里 `$…$` 以外不要写 `{`、`}`。`Callout` 的 `type` 只有 `warn`、`ask`、`ok`。
- **代码：**
  - 手撕代码用 `# @step:n`、`# @hl:key`、`# @region:main` / `# @endregion` 标记；⚠️ 和 💡 的注释各占一行，放在它解释的那一行代码上面（AnnotatedCode 把它挂到下一行代码上）。
  - 一个页面里的 `data-hl` key 不重复（见「联动 key」）。
  - PyTorch 只在 CPU 上跑；随机初始化的测试固定 `torch.manual_seed`，精确值用 float64 比较。
- **图：**
  - 颜色只用 `src/styles/tokens.css` 的变量。文字只用 `--text`、`--text-2`、`--accent`、`--warn-text`。条形、圆点上不写字。`tests/unit/contrast.test.ts` 不用改。
  - CSS 只追加到 `src/styles/viz.css` 末尾，不改已有规则。类名前缀见 Design decision 2。
  - 命中路径写成 `.viz-svg .xx__hit, .viz-svg [data-hl-on] .xx__hit { … }`（D166）：全站的点亮规则 `.viz-svg [data-hl-on] :is(circle, rect, line, polygon, path)`（权重 0,2,1）会压过只写 `.xx__hit` 的规则，把透明的粗线描出来。点亮时要赢的规则也加 `.viz-svg` 前缀。看起来能点、其实没有响应的元素（细的竖线、参照曲线、文字、刻度）设 `pointer-events: none`。
  - 宽度为 0 的元素 Playwright 当作看不见、悬停会超时：细线另画一条透明的粗线或窄条接指针；水平的短线（图例里的线）同样悬停不上，图例由代码那一侧点亮。
  - SVG 里的文字宽度要实测：Explorable 和 Stepper 的 spec 用 `getBBox` 查文字不出画板、图例不相互压住（规划时 mid-training-for-rl 的横轴最右的刻度「800」在第一版的 340 宽画板上超出 0.29 个单位，画板改成了 346）。
  - React 组件里相邻的文字节点之间，`renderToStaticMarkup` 会插入 `<!-- -->`：一段文字里有变量时用一个模板字符串写成一个文字节点（单元测试查没有注释节点）。
  - E2E 只用 `toHaveText` / `toContainText` / 计数 / 属性 / 计算样式断言，不比较 HTML。手机上用 `tap`（`viz-helpers.ts` 的 `point()`）。Explorable 和 Stepper 用 `hydrate()` 等水合以后再操作。
  - 测试要能区分方案：每个任务的「确认测试抓得住典型的错误」一步写了换一种实现时应该失败的测试（brief 点名的几种都在：蒸馏的 KL 方向反了、温度只除一边或没乘 $\tau^2$、该用「其余」桶时重新归一化或者反过来、桶的质量用了学生的、存储没算下标的字节；MTP 的目标错一位、几个头共用一层输出或每个头都用第一个头、主模型也乘了权重、一个头的反传穿过整个主干、串行模块拼错了嵌入；采样器换配比晚一步、退火的配比被忽略、有放回地取；期望策略梯度丢了 baseline、把 $\nabla\log\pi$ 当成 $\nabla\pi$、接触度加在 softmax 以后、到阈值写成严格大于；图里每一行、每条线、每个读数的对调和滑块标签的改动）。
  - 每张图都要在 1280×800 和 390×844 下、亮色和暗色主题下各看一遍（Task 2、4、6、8 的「人工看一遍」）。
- **修改已有文件：** 每处修改都写成「原文 / 改成」两个代码块。原文在文件里恰好出现一次，可能只是一行里的一段；代码块末尾的换行只是排版，不算在原文里。用编辑工具做精确替换，不要凭印象重写整段。「末尾追加（前面空一行）」是在文件末尾先加一个空行，再加代码块的内容和一个换行。本计划开始以前就有的原文对不上时，按「依赖已有页面的原文」一节处理。
- **网址：** 线上地址是 `/llm-knowledge/<module>/<id>/`，本地 preview 的 base 是 `/`。E2E 里写相对路径（`pretraining/mtp-objective/`）。
- **分支与提交：** 在 `plan-11c-objectives-stages` 分支上工作，每个任务一个提交，提交信息逐字使用任务里给的。`git add` 只加任务里列出的文件（不要 `git add -A`）。git 的用户名和 noreply 邮箱已经配好，不要改 git config。不要 push、不要合并，由控制方合并和部署。
- **评审快照：** 评审要拷一份树时，`node_modules` 用 `cp -cR` 克隆，不要软链，并删掉 `node_modules/.astro`；同时跑的两个评审用不同端口。

---

## File Structure

| 文件 | 职责 | 任务 |
|---|---|---|
| `src/lib/kd-targets.ts`、`src/components/viz/KdTargetPanel.tsx`、`tests/unit/kd-targets.test.tsx`（新） | 四种训练目标、KL 和它的梯度、存储，pretraining-distillation 的 Compare 面板 | 1 |
| `src/styles/viz.css`（末尾追加） | `kdp__`、`mtx__`、`anp__`、`epg__` 各一节 | 1、3、5、7 |
| `solutions/pretraining/pretraining_distillation.py` + `test_pretraining_distillation.py`（新） | 蒸馏损失、两种 top-$K$、存储（CPU PyTorch） | 2 |
| `src/content/topics/pretraining/pretraining-distillation.mdx`、`tests/e2e/pretraining-distillation.spec.ts`（新；Task 4、6 改 `related` 和断言） | 知识点内容和 E2E | 2 |
| `src/content/topics/pretraining/synthetic-data.mdx`、`tests/e2e/synthetic-data.spec.ts`（改，11b 的页面） | 一句指针、`related` 加 pretraining-distillation | 2 |
| `src/lib/mtp-objective.ts`、`src/components/viz/MtpStepper.tsx`、`tests/unit/mtp-objective.test.tsx`（新） | 目标的错位、并行头和串行模块、权重、内存，mtp-objective 的 Stepper | 3 |
| `solutions/pretraining/mtp_objective.py` + `test_mtp_objective.py`（新） | 目标对齐、两种 MTP 损失、一个头一个头地反传（CPU PyTorch） | 4 |
| `src/content/topics/pretraining/mtp-objective.mdx`、`tests/e2e/mtp-objective.spec.ts`（新） | 知识点内容和 E2E | 4 |
| `src/content/topics/inference/medusa-eagle-mtp.mdx`、`tests/e2e/medusa-eagle-mtp.spec.ts`（改） | 一句指针、`related` 加 mtp-objective，`MTP` 的弹窗有了「详解」 | 4 |
| `src/data/glossary.ts`（改） | `MTP` 的 `topic`（Task 4）、`WSD`（Task 6） | 4、6 |
| `src/lib/anneal-recipes.ts`、`src/components/viz/AnnealTimelinePanel.tsx`、`tests/unit/anneal-recipes.test.tsx`（新） | 三种调度、数据的条、换数据的时机和评估成本，mid-training-annealing 的 Compare 面板 | 5 |
| `solutions/pretraining/mid_training_annealing.py` + `test_mid_training_annealing.py`（新） | WSD 和余弦、分阶段的配比、每个来源的 token 数、不放回的采样器（纯 Python） | 6 |
| `src/content/topics/pretraining/mid-training-annealing.mdx`、`tests/e2e/mid-training-annealing.spec.ts`（新；Task 8 改 `related`、一句和断言） | 知识点内容和 E2E | 6 |
| `src/content/topics/pretraining/data-mixing.mdx`、`tests/e2e/data-mixing.spec.ts`（改，11b 的页面） | 两句指针、`related` 加 mid-training-annealing | 6 |
| `src/lib/rl-exposure.ts`、`src/components/viz/RlExposureExplorer.tsx`、`tests/unit/rl-exposure.test.tsx`（新） | K 种解法的 softmax 策略和精确的期望策略梯度、到 50% 的步数和坐标，mid-training-for-rl 的 Explorable | 7 |
| `solutions/pretraining/mid_training_for_rl.py` + `test_mid_training_for_rl.py`（新） | 同一套计算（NumPy），和 rl-basics 的 `gradient` 对照 | 8 |
| `src/content/topics/pretraining/mid-training-for-rl.mdx`、`tests/e2e/mid-training-for-rl.spec.ts`（新） | 知识点内容和 E2E | 8 |
| policy-gradient、exploration-bandits、rl-reasoning-boundary、r1-style-rl、rlvr、code-env-hacking 的 MDX，以及 policy-gradient、exploration-bandits、code-env-hacking 的 spec（改） | 各一句指针，前三页的 `related` 加 mid-training-for-rl | 8 |
| `README.md`（改） | 图组件、联动 key、现有的解法 | 1–8 |

## 预期的数字

**基线：** 规划时在 11b 重放（`64a261d`）的拷贝上跑了一遍完整检查：typecheck 退出码 0、Vitest 126 个文件 1127 个测试、pytest 978（本机的 Python 和 CI 版本的 venv 一样）、106 页（105 个 `index.html` 加 404）、E2E `1477 passed`、`11 skipped`、题库 482 道（概念 148、对比 89、计算 79、开放 94、手撕 72），首页「预训练」是「7 个知识点 · 39 题」，「手撕代码」是「84 个知识点 · 77 题」，「RL 基础」「RL Gym / 环境」都是「10 个知识点 · 53 题」。和「11b 决定」里的执行结果一样（11b 审核和终审后的修改都没有改测试的个数：在真仓库 `plan-11b-data` 的 `6d02761`（11b 最后的提交，D176–D180 都在上面）上重放本计划，Task 8 后的数和下表最后一行一样）。

> 分支在 11c 开始前如果又有提交改了测试的个数，下表每一格按同样的差值平移；**增量**（最后一列）不变。开始前先跑一次完整检查，记下实际的基线。

每个任务结束时：

| 任务结束后 | Vitest（文件 / 测试） | pytest | 页面 | E2E passed / skipped | 题库 | 增量从哪来 |
|---|---|---|---|---|---|---|
| 开始前 | 126 / 1127 | 978 | 106 | 1477 / 11 | 482 | — |
| Task 1 | 127 / 1136 | 978 | 106 | 1477 / 11 | 482 | `kd-targets.test.tsx` 9 个 |
| Task 2 | 127 / 1136 | 989 | 107 | 1493 / 11 | 487 | `test_pretraining_distillation.py` 11 个；`pretraining-distillation.spec.ts` 7 个 × 2 个项目 + samples 2 个；知识点 1 页 |
| Task 3 | 128 / 1149 | 989 | 107 | 1493 / 11 | 487 | `mtp-objective.test.tsx` 13 个 |
| Task 4 | 128 / 1149 | 1000 | 108 | 1507 / 11 | 492 | `test_mtp_objective.py` 11 个；`mtp-objective.spec.ts` 6 × 2 + 2 |
| Task 5 | 129 / 1162 | 1000 | 108 | 1507 / 11 | 492 | `anneal-recipes.test.tsx` 13 个 |
| Task 6 | 129 / 1162 | 1009 | 109 | 1523 / 11 | 497 | `test_mid_training_annealing.py` 9 个；`mid-training-annealing.spec.ts` 7 × 2 + 2 |
| Task 7 | 130 / 1176 | 1009 | 109 | 1523 / 11 | 497 | `rl-exposure.test.tsx` 14 个 |
| Task 8 | 130 / 1176 | 1018 | 110 | 1537 / 11 | 503 | `test_mid_training_for_rl.py` 9 个；`mid-training-for-rl.spec.ts` 6 × 2 + 2 |

表里的数是在演练树上逐个任务跑完整检查得到的（两种 Python 的 pytest 都跑了）。skipped 一直是 11：新的 spec 不写只在一个项目里跑的 `test.skip`。被改的已有 spec（synthetic-data、medusa-eagle-mtp、pretraining-distillation、data-mixing、mtp-objective、mid-training-annealing、policy-gradient、exploration-bandits、code-env-hacking）只改断言，个数不变。

**站点级的数字：**
- 题库：Task 2 后 487 道（概念 149、对比 90、计算 80、开放 95、手撕 73），Task 4 后 492 道（150、91、81、96、74），Task 6 后 497 道（152、92、82、97、74），Task 8 后 503 道（概念 155、对比 93、计算 83、开放 98、手撕 74）。11c 加了 21 道：pretraining-distillation 5（概念、对比、开放、计算、手撕各 1）、mtp-objective 5（概念、对比、开放、计算、手撕各 1）、mid-training-annealing 5（概念 2，计算、对比、开放各 1）、mid-training-for-rl 6（概念 3，对比、开放、计算各 1）。
- 首页卡片：「预训练」从「7 个知识点 · 39 题」到 Task 2 后「8 · 44」、Task 4 后「9 · 49」、Task 6 后「10 · 54」、Task 8 后「11 个知识点 · 60 题」；「手撕代码」从「84 个知识点 · 77 题」到 Task 2 后「85 · 78」、Task 4 后「86 · 79」、Task 6 后「87 · 79」、Task 8 后「88 个知识点 · 79 题」（后两页有「手撕」一节、没有手撕题）；其他模块不变。
- 模块页 `/pretraining/`：Task 8 后 11 张卡片，按 order 排；pretraining-distillation、mtp-objective、mid-training-annealing「5 道面试题 · 含手撕」，mid-training-for-rl「6 道面试题 · 含手撕」。
- E2E 里的这些数字由 `tests/e2e/content.ts` 在测试时读 `src/content` 算出，不用手改测试；每个页面任务的完整检查用 `command grep` 核对一次题数。

---

## Tasks

### Task 1: pretraining-distillation 的 Compare 面板（`KdTargetPanel`）

**推荐模型：** standard（玩具是 10 个 token 上编好的老师分布，数字都能手算；测试锁的读数和 Task 2 的 Python 用 autograd 求出的一致）

**Files:**
- Create: `src/lib/kd-targets.ts`、`src/components/viz/KdTargetPanel.tsx`、`tests/unit/kd-targets.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `kdp__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`Board`（`framed={false}`）。面板放在 `Compare` 的 `ComparePanel` 里，由 Task 2 的页面用。
- Produces：
  - `src/lib/kd-targets.ts`：`KdKind`（`'hard' | 'soft' | 'renorm' | 'rest'`）、`KD_KINDS`、`KD_NAMES`（one-hot、完整分布、top-K 归一化、top-K 加其余）、`KD_TOKENS`（好、热、冷、闷、差、晴、干、怪、糟、美）、`KD_TEACHER`（0.4、0.25、0.12、0.08、0.05、0.04、0.03、0.015、0.01、0.005）、`KD_Y`（1，即「热」）、`KD_K`（3）、`KD_VOCAB`（250000）、`KD_TABLE_K`（64）、`KD_IDX_BYTES`（4）、`KD_PROB_BYTES`（2）、`kdSoftmax(z)`、`kdTopK(p, k)`（概率从大到小的下标，一样大时下标小的在前；$k$ 不在 1 到词表大小之间时抛错）、`kdKept(p, k)`、`kdTarget(kind)`、`kdRestMass(kind)`、`kdLoss(kind, zS)`、`kdGrad(kind, zS)`、`kdGradAtTeacher(kind)`（学生等于老师时梯度各分量的绝对值之和）、`kdStorageBytes(tokens, k)`、`kdFullBytes(tokens)`、`kdFmtBytes(b)`（1000 进位：`384 B`、`500 KB`、`1 MB`）、`kdFmt(x)`（两位小数，去掉末尾的 0）、`KdPanel`、`kdPanel(kind)`（`{ kind, target, rest, stored, grad }`）、`kdStorageCell(kind)`（`0（就是数据）`、`500 KB`、`384 B`、`384 B`）、`KDP`、`kdpX(i)`（第 0 到 10 格，第 10 格是「其余」）、`kdpBar(p)`。
  - `src/components/viz/KdTargetPanel.tsx`：默认导出 `KdTargetPanel({ kind })`（静态，页面里不加 `client:` 指令）。`div.kdp[data-kdp]` 里：`g.kdp__teacher` 是 10 个虚线框（老师的分布，四个面板一样，不接指针）；`g.kdp__target[data-hl=kind]` 是主色的条，`rest` 另有警示色的 `rect.kdp__rest` 画在第 10 格；`text.kdp__tok` 是 token，只有 `rest` 多一个「其余」；图底一行写上文和 $K$；读数 `p.kdp__row[data-hl="store"]`（「要存的概率」）和 `p.kdp__row[data-hl="grad"]`（「学生等于老师时的梯度」），数字在 `b[data-v="stored"]`、`b[data-v="grad"]` 里。
  - 联动 key：`hard`、`soft`、`renorm`、`rest`、`store`、`grad`。Task 2 的 `pretraining_distillation.py` 用 `hard`、`soft`、`renorm`、`rest`、`store` 五个（交叉熵、KL、重新归一化、桶的质量和存储各一行），维度表的列用 `store` 和 `grad`。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/kd-targets.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import KdTargetPanel from '../../src/components/viz/KdTargetPanel';
import {
  KD_K,
  KD_KINDS,
  KD_NAMES,
  KD_TABLE_K,
  KD_TEACHER,
  KD_TOKENS,
  KD_VOCAB,
  KD_Y,
  KDP,
  kdFmt,
  kdFmtBytes,
  kdFullBytes,
  kdGrad,
  kdGradAtTeacher,
  kdKept,
  kdLoss,
  kdpBar,
  kdPanel,
  kdpX,
  kdRestMass,
  kdSoftmax,
  kdStorageBytes,
  kdStorageCell,
  kdTarget,
  kdTopK,
  type KdKind,
} from '../../src/lib/kd-targets';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const text = (html: string) => html.replace(/<[^>]+>/g, '');
const sum = (v: number[]) => v.reduce((a, b) => a + b, 0);
const close = (a: number[], b: number[], tol: number) => a.every((x, i) => Math.abs(x - b[i]) <= tol);
/** 一个 <g class="…"> 里的 rect 个数 */
const rects = (html: string, cls: string) => {
  const m = html.match(new RegExp(`<g class="${cls}"[^>]*>(.*?)</g>`));
  return m ? count(m[1], /<rect /g) : 0;
};

describe('the toy teacher and the four targets', () => {
  it('the teacher puts 0.25 on the data token 热 and 0.77 on its top three', () => {
    expect(KD_TOKENS).toHaveLength(10);
    expect(Math.abs(sum(KD_TEACHER) - 1)).toBeLessThan(1e-12);
    expect([...KD_TEACHER].sort((a, b) => b - a)).toEqual(KD_TEACHER);
    expect(KD_TOKENS[KD_Y]).toBe('热');
    expect(KD_TEACHER[KD_Y]).toBe(0.25);
    expect(KD_K).toBe(3);
    expect(kdTopK(KD_TEACHER, 3)).toEqual([0, 1, 2]);
    expect(kdKept(KD_TEACHER, 3)).toBeCloseTo(0.77, 12);
    expect(() => kdTopK(KD_TEACHER, 0)).toThrow();
    expect(() => kdTopK(KD_TEACHER, 11)).toThrow();
  });

  it('one-hot is the data token, the full target is the teacher, renormalising divides the top three by 0.77, the bucket keeps them and adds 0.23', () => {
    expect(kdTarget('hard')).toEqual([0, 1, 0, 0, 0, 0, 0, 0, 0, 0]);
    expect(kdTarget('soft')).toEqual(KD_TEACHER);
    const r = kdTarget('renorm');
    expect(r.slice(0, 3).map((x) => x.toFixed(4))).toEqual(['0.5195', '0.3247', '0.1558']);
    expect(r.slice(3)).toEqual([0, 0, 0, 0, 0, 0, 0]);
    expect(Math.abs(sum(r) - 1)).toBeLessThan(1e-12);
    expect(kdTarget('rest')).toEqual([0.4, 0.25, 0.12, 0, 0, 0, 0, 0, 0, 0]);
    expect(kdRestMass('rest')).toBeCloseTo(0.23, 12);
    for (const kind of ['hard', 'soft', 'renorm'] as const) expect(kdRestMass(kind)).toBe(0);
    // K 等于词表大小时两种 top-K 都等于完整的老师分布
    expect(close(kdTarget('renorm', KD_TEACHER, 10), KD_TEACHER, 1e-15)).toBe(true);
    expect(kdTarget('rest', KD_TEACHER, 10)).toEqual(KD_TEACHER);
    expect(kdRestMass('rest', KD_TEACHER, 10)).toBeCloseTo(0, 12);
  });

  it('each loss is zero where its target is reached, and its gradient matches central differences', () => {
    const z = [0.3, -0.2, 0.8, 0.1, -1, 0.5, 0, 0.2, -0.4, 0.9];
    const h = 1e-5;
    for (const kind of KD_KINDS) {
      const fd = z.map((_, i) => {
        const a = [...z];
        const b = [...z];
        a[i] += h;
        b[i] -= h;
        return (kdLoss(kind, a) - kdLoss(kind, b)) / (2 * h);
      });
      // 中心差分的截断误差约 h²，舍入误差约 1e-16 / h：1e-8 比两者都大
      expect(close(kdGrad(kind, z), fd, 1e-8), kind).toBe(true);
    }
    const atTeacher = KD_TEACHER.map(Math.log);
    expect(kdLoss('soft', atTeacher)).toBeCloseTo(0, 12);
    expect(kdLoss('rest', atTeacher)).toBeCloseTo(0, 12);
    // 归一化以后的目标不是老师：学生等于老师时还有 −log 0.77 的损失
    expect(kdLoss('renorm', atTeacher)).toBeCloseTo(-Math.log(0.77), 12);
    expect(kdLoss('hard', atTeacher)).toBeCloseTo(-Math.log(0.25), 12);
  });

  it('when the student equals the teacher, one-hot and renormalising still push, the full target and the bucket do not', () => {
    const atTeacher = KD_TEACHER.map(Math.log);
    // one-hot：p_S − e_y；归一化：前 3 个往上推、尾部往 0 压
    expect(close(kdGrad('hard', atTeacher), KD_TEACHER.map((p, i) => p - (i === KD_Y ? 1 : 0)), 1e-15)).toBe(true);
    const g = kdGrad('renorm', atTeacher);
    expect(g.slice(0, 3).every((x) => x < 0)).toBe(true);
    expect(close(g.slice(3), KD_TEACHER.slice(3), 1e-15)).toBe(true);
    expect(close(kdGrad('rest', atTeacher), Array(10).fill(0), 1e-15)).toBe(true);
    expect(kdGradAtTeacher('hard')).toBeCloseTo(1.5, 12);
    expect(kdGradAtTeacher('soft')).toBeCloseTo(0, 12);
    expect(kdGradAtTeacher('renorm')).toBeCloseTo(2 * (1 - 0.77), 12);
    expect(kdGradAtTeacher('rest')).toBeCloseTo(0, 12);
    // 桶里的梯度按 p_S 的比例分：学生的尾部质量是老师的两倍（0.46）时，每个尾部 token 的梯度是它自己概率的一半
    const zS = KD_TEACHER.map((p, i) => Math.log(i < 3 ? (p * 0.54) / 0.77 : 2 * p));
    const pS = kdSoftmax(zS);
    const gr = kdGrad('rest', zS);
    for (let i = 3; i < 10; i++) expect(gr[i] / pS[i]).toBeCloseTo(0.5, 12);
  });

  it('the storage: 64 indices of 4 bytes and 64 probabilities of 2 bytes against a 250k vocabulary of 2-byte probabilities', () => {
    expect([KD_VOCAB, KD_TABLE_K]).toEqual([250_000, 64]);
    expect(kdStorageBytes(1, 64)).toBe(384);
    expect(kdStorageBytes(1e12, 64, 4, 2)).toBe(3.84e14);
    expect(kdStorageBytes(1, 64, 0, 2)).toBe(128);
    expect(kdFullBytes(1)).toBe(500_000);
    expect(kdFullBytes(1, 250_000, 4)).toBe(1_000_000);
    expect([kdFmtBytes(384), kdFmtBytes(500_000), kdFmtBytes(1_000_000)]).toEqual(['384 B', '500 KB', '1 MB']);
    expect(KD_KINDS.map(kdStorageCell)).toEqual(['0（就是数据）', '500 KB', '384 B', '384 B']);
    expect([kdFmt(1.5), kdFmt(0.46000000000000003), kdFmt(1e-17)]).toEqual(['1.5', '0.46', '0']);
  });

  it('the bars fit the board', () => {
    expect(kdpX(0)).toBeGreaterThan(KDP.X0);
    expect(kdpX(10) + KDP.BAR).toBeLessThanOrEqual(KDP.W - 4);
    expect(kdpBar(1)).toEqual({ y: KDP.TOP, h: KDP.PH });
    expect(kdpBar(0)).toEqual({ y: KDP.TOP + KDP.PH, h: 0 });
    expect(kdpBar(0.25)).toEqual({ y: 71, h: 21 });
    // token 的字（9px）的底边在基线下 3 以内，图底的说明（8px）的顶边在它的基线上 8 以内
    expect(KDP.LABEL_Y + 3).toBeLessThan(KDP.H - 3 - 8);
    expect(() => kdpBar(-0.1)).toThrow();
    expect(() => kdpBar(1.1)).toThrow();
    expect(() => kdpX(11)).toThrow();
  });
});

describe('KdTargetPanel', () => {
  const render = (kind: KdKind) => renderToStaticMarkup(<KdTargetPanel kind={kind} />);

  it('draws the teacher dashed in every panel and the target of its own kind in the accent colour', () => {
    const want = { hard: 1, soft: 10, renorm: 3, rest: 4 } as const;
    for (const kind of KD_KINDS) {
      const html = render(kind);
      expect(html, kind).toContain(`data-kdp="${kind}"`);
      expect(rects(html, 'kdp__teacher'), kind).toBe(10);
      expect(rects(html, `kdp__target" data-hl="${kind}`), kind).toBe(want[kind]);
      expect(count(html, /class="kdp__tok"/g), kind).toBe(kind === 'rest' ? 11 : 10);
      expect(html, kind).not.toContain('<!-- -->');
    }
    // 每一根条画在自己的槽里、按自己的概率
    const bar = (i: number, p: number) => `<rect x="${kdpX(i)}" y="${kdpBar(p).y}" width="${KDP.BAR}" height="${kdpBar(p).h}"></rect>`;
    expect(render('hard')).toContain(`<g class="kdp__target" data-hl="hard">${bar(1, 1)}</g>`);
    expect(render('soft')).toContain(`<g class="kdp__target" data-hl="soft">${KD_TEACHER.map((p, i) => bar(i, p)).join('')}</g>`);
    const r = kdTarget('renorm');
    expect(render('renorm')).toContain(`<g class="kdp__target" data-hl="renorm">${[0, 1, 2].map((i) => bar(i, r[i])).join('')}</g>`);
    const rest = kdPanel('rest').rest;
    expect(render('rest')).toContain(
      `<g class="kdp__target" data-hl="rest">${[0, 1, 2].map((i) => bar(i, KD_TEACHER[i])).join('')}<rect class="kdp__rest" x="${kdpX(10)}" y="${kdpBar(rest).y}" width="${KDP.BAR}" height="${kdpBar(rest).h}"></rect></g>`,
    );
    for (const kind of KD_KINDS) expect(render(kind), kind).toContain(`<g class="kdp__teacher">${KD_TEACHER.map((p, i) => bar(i, p)).join('')}</g>`);
    // token 的字在各自的槽的正中，「其余」只在 rest 的第 11 个槽
    const toks = (html: string) => [...html.matchAll(/<text class="kdp__tok" x="([^"]+)"[^>]*>([^<]*)<\/text>/g)].map((m) => [Number(m[1]), m[2]]);
    expect(toks(render('hard'))).toEqual(KD_TOKENS.map((t, i) => [kdpX(i) + KDP.BAR / 2, t]));
    expect(toks(render('rest')).at(-1)).toEqual([kdpX(10) + KDP.BAR / 2, '其余']);
    for (const kind of KD_KINDS) expect(text(render(kind)), kind).toContain('上文「今天天气很」，数据里下一个是「热」，K = 3');
  });

  it('the readouts: probabilities to store and the gradient when the student equals the teacher', () => {
    const want = {
      hard: ['要存的概率：0 个（只要数据里的 token）', '学生等于老师时的梯度：1.5'],
      soft: ['要存的概率：10 个（整个词表）', '学生等于老师时的梯度：0'],
      renorm: ['要存的概率：3 个（前 3 个）', '学生等于老师时的梯度：0.46'],
      rest: ['要存的概率：3 个（前 3 个，其余由 1 减出）', '学生等于老师时的梯度：0'],
    } as const;
    for (const kind of KD_KINDS) {
      const html = render(kind);
      const rows = [...html.matchAll(/<p class="kdp__row"[^>]*>(.*?)<\/p>/g)].map((m) => text(m[1]));
      expect(rows, kind).toEqual(want[kind]);
      expect(count(html, /<p class="kdp__row" data-hl="store">/g), kind).toBe(1);
      expect(count(html, /<p class="kdp__row" data-hl="grad">/g), kind).toBe(1);
      expect(count(html, /data-hl=/g), kind).toBe(3);
    }
    expect(render('renorm')).toContain('<b data-v="grad">0.46</b>');
    expect(render('soft')).toContain('<b data-v="stored">10</b>');
  });

  it('the label for screen readers is built from the same numbers', () => {
    const label = (kind: KdKind) => render(kind).match(/aria-label="([^"]*)"/)![1];
    expect(label('hard')).toBe(`${KD_NAMES.hard}：热 1；要存 0 个概率，学生等于老师时的梯度 1.5`);
    expect(label('renorm')).toBe(`${KD_NAMES.renorm}：好 0.519、热 0.325、冷 0.156；要存 3 个概率，学生等于老师时的梯度 0.46`);
    expect(label('rest')).toBe(`${KD_NAMES.rest}：好 0.4、热 0.25、冷 0.12，其余 0.23；要存 3 个概率，学生等于老师时的梯度 0`);
    expect(label('soft')).toMatch(/^完整分布：好 0\.4、热 0\.25、.*美 0\.005；要存 10 个概率，学生等于老师时的梯度 0$/);
  });
});
```

数字都能手算：老师前 3 个是 0.4、0.25、0.12，和 $S = 0.77$；重新归一化以后是 0.5195、0.3247、0.1558；桶里是 $1 - S = 0.23$。学生等于老师时，one-hot 的梯度 $p_S - e_y$ 各分量的绝对值之和是 $2(1 - 0.25) = 1.5$，完整分布是 0，重新归一化是 $2(1 - S) = 0.46$，桶是 0；重新归一化的损失在这时是 $-\log 0.77 = 0.2614$，one-hot 是 $-\log 0.25$。存储：64 个 4 字节的下标加 64 个 2 字节的概率是 384 字节，25 万词表的 2 字节概率是 500 KB。桶的梯度按学生自己的比例分：学生的尾部质量是老师的 2 倍时，尾部每个 token 的梯度是 $p_S/2$。梯度都和中心差分对照。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/kd-targets.test.tsx`
Expected：`Test Files  1 failed (1)`，`Error: Cannot find module '../../src/components/viz/KdTargetPanel'`（或 `../../src/lib/kd-targets`）。

- [ ] **Step 3: 目标、损失、梯度和坐标**

新建 `src/lib/kd-targets.ts`：

```ts
/**
 * pretraining-distillation 页 Compare 的四个面板：同一个位置（上文「今天天气很」）上四种训练目标。
 * 老师在 10 个 token 上的概率 p_T 是编的；数据里下一个 token 是「热」（老师给它 0.25，排第二）。
 * 四种目标：one-hot（只认数据里的 token）、完整的老师分布、只留老师的前 K 个再归一化、前 K 个照抄再把剩下的概率合成一个「其余」桶。
 * 损失都对学生的 logits z_S 求，学生的分布 p_S = softmax(z_S) 在整个词表上；温度 τ = 1。
 */
export type KdKind = 'hard' | 'soft' | 'renorm' | 'rest';
export const KD_KINDS: readonly KdKind[] = ['hard', 'soft', 'renorm', 'rest'];
export const KD_NAMES: Record<KdKind, string> = { hard: 'one-hot', soft: '完整分布', renorm: 'top-K 归一化', rest: 'top-K 加其余' };

export const KD_TOKENS = ['好', '热', '冷', '闷', '差', '晴', '干', '怪', '糟', '美'] as const;
/** 老师的分布（和为 1，从大到小） */
export const KD_TEACHER = [0.4, 0.25, 0.12, 0.08, 0.05, 0.04, 0.03, 0.015, 0.01, 0.005];
/** 数据里的下一个 token：「热」 */
export const KD_Y = 1;
/** 面板里只留前 3 个；维度表按真实的设置算：25 万词表、K = 64、4 字节的下标加 2 字节的概率 */
export const KD_K = 3;
export const KD_VOCAB = 250_000;
export const KD_TABLE_K = 64;
export const KD_IDX_BYTES = 4;
export const KD_PROB_BYTES = 2;

const sum = (v: number[]) => v.reduce((a, b) => a + b, 0);

export function kdSoftmax(z: number[]): number[] {
  const m = Math.max(...z);
  const e = z.map((x) => Math.exp(x - m));
  const s = sum(e);
  return e.map((x) => x / s);
}

/** 老师概率最大的前 k 个 token 的下标（从大到小） */
export function kdTopK(p: number[], k: number): number[] {
  if (!(Number.isInteger(k) && k >= 1 && k <= p.length)) throw new Error(`k = ${k}`);
  return p
    .map((x, i) => [x, i] as const)
    .sort((a, b) => b[0] - a[0] || a[1] - b[1])
    .slice(0, k)
    .map(([, i]) => i);
}

/** 前 k 个之和 S（老师留下的质量），剩下的 1 − S 是「其余」桶 */
export function kdKept(p: number[], k: number): number {
  return sum(kdTopK(p, k).map((i) => p[i]));
}

/** 训练目标在 10 个 token 上的分布；rest 的「其余」桶不在这 10 个里，由 kdRestMass 给出 */
export function kdTarget(kind: KdKind, pT = KD_TEACHER, k = KD_K, y = KD_Y): number[] {
  if (kind === 'hard') return pT.map((_, i) => (i === y ? 1 : 0));
  if (kind === 'soft') return [...pT];
  const top = new Set(kdTopK(pT, k));
  const s = kdKept(pT, k);
  if (kind === 'renorm') return pT.map((x, i) => (top.has(i) ? x / s : 0));
  return pT.map((x, i) => (top.has(i) ? x : 0));
}

/** 「其余」桶：rest 的目标给它 1 − S，其余三种没有这个桶 */
export function kdRestMass(kind: KdKind, pT = KD_TEACHER, k = KD_K): number {
  return kind === 'rest' ? 1 - kdKept(pT, k) : 0;
}

/**
 * 损失（逐 token 的 KL，加上和 z_S 无关的常数以后最小值是 0）：
 * hard 是交叉熵 −log p_S(y)；soft 是 KL(p_T ‖ p_S)；renorm 是 KL(q̃ ‖ p_S)，q̃ 是归一化后的前 k 个，学生不归一化；
 * rest 是前 k 个照抄的 KL 项加上桶的一项 r_T log(r_T / r_S)，r_T、r_S 是老师、学生在前 k 个以外的质量。
 */
export function kdLoss(kind: KdKind, zS: number[], pT = KD_TEACHER, k = KD_K, y = KD_Y): number {
  const pS = kdSoftmax(zS);
  const q = kdTarget(kind, pT, k, y);
  let l = 0;
  for (let i = 0; i < q.length; i++) if (q[i] > 0) l += q[i] * Math.log(q[i] / pS[i]);
  if (kind === 'rest') {
    const top = new Set(kdTopK(pT, k));
    const rT = kdRestMass(kind, pT, k);
    const rS = sum(pS.filter((_, i) => !top.has(i)));
    if (rT > 0) l += rT * Math.log(rT / rS);
  }
  return l;
}

/**
 * 对学生 logits 的梯度（推导见页面的「推导」一节）：
 * hard、soft、renorm 都是 p_S − 目标；rest 在前 k 个上是 p_S − p_T，前 k 个以外是 p_S·(1 − r_T/r_S)。
 */
export function kdGrad(kind: KdKind, zS: number[], pT = KD_TEACHER, k = KD_K, y = KD_Y): number[] {
  const pS = kdSoftmax(zS);
  const q = kdTarget(kind, pT, k, y);
  if (kind !== 'rest') return pS.map((p, i) => p - q[i]);
  const top = new Set(kdTopK(pT, k));
  const rT = kdRestMass(kind, pT, k);
  const rS = sum(pS.filter((_, i) => !top.has(i)));
  return pS.map((p, i) => (top.has(i) ? p - pT[i] : p * (1 - rT / rS)));
}

/** 学生已经等于老师（z_S = log p_T）时梯度各分量的绝对值之和 */
export function kdGradAtTeacher(kind: KdKind): number {
  return sum(kdGrad(kind, KD_TEACHER.map(Math.log)).map(Math.abs));
}

/** 离线存老师的前 k 个：每个 token 存 k 个下标和 k 个概率 */
export function kdStorageBytes(tokens: number, k: number, idxBytes = KD_IDX_BYTES, probBytes = KD_PROB_BYTES): number {
  return tokens * k * (idxBytes + probBytes);
}

/** 存整个词表的概率：下标就是位置，不用存 */
export function kdFullBytes(tokens: number, vocab = KD_VOCAB, probBytes = KD_PROB_BYTES): number {
  return tokens * vocab * probBytes;
}

/** 字节数按 1000 进位：384 → '384 B'，500000 → '500 KB' */
export function kdFmtBytes(b: number): string {
  if (b < 1000) return `${b} B`;
  if (b < 1e6) return `${Number((b / 1e3).toPrecision(3))} KB`;
  return `${Number((b / 1e6).toPrecision(3))} MB`;
}

/** 两位小数，去掉末尾的 0：1.5、0.46、0 */
export const kdFmt = (x: number) => String(Number(x.toFixed(2)));

export interface KdPanel {
  kind: KdKind;
  /** 10 个 token 上的目标 */
  target: number[];
  rest: number;
  /** 图里要存几个概率（玩具的 10 个 token、K = 3） */
  stored: number;
  /** 学生等于老师时的梯度（绝对值之和） */
  grad: string;
}

export function kdPanel(kind: KdKind): KdPanel {
  const stored = kind === 'hard' ? 0 : kind === 'soft' ? KD_TEACHER.length : KD_K;
  return { kind, target: kdTarget(kind), rest: kdRestMass(kind), stored, grad: kdFmt(kdGradAtTeacher(kind)) };
}

/** 维度表「每个 token 存多少」一列 */
export function kdStorageCell(kind: KdKind): string {
  if (kind === 'hard') return '0（就是数据）';
  if (kind === 'soft') return kdFmtBytes(kdFullBytes(1));
  return kdFmtBytes(kdStorageBytes(1, KD_TABLE_K));
}

/** 几何：11 个槽，前 10 个是 token，最后一个是「其余」桶；纵轴 0 到 1 */
export const KDP = {
  W: 300,
  H: 122,
  X0: 26,
  SLOT: 24,
  BAR: 16,
  TOP: 8,
  PH: 84,
  /** token 的字的基线 */
  LABEL_Y: 106,
} as const;

const r2 = (x: number) => Math.round(x * 100) / 100;

/** 第 i 个槽的条的左边 */
export function kdpX(i: number): number {
  if (!(Number.isInteger(i) && i >= 0 && i <= 10)) throw new Error(`slot ${i}`);
  return KDP.X0 + i * KDP.SLOT + (KDP.SLOT - KDP.BAR) / 2;
}

/** 概率 p 的条：顶边 y 和高 h */
export function kdpBar(p: number): { y: number; h: number } {
  if (!(p >= 0 && p <= 1 + 1e-12)) throw new Error(`p = ${p}`);
  const h = r2(p * KDP.PH);
  return { y: r2(KDP.TOP + KDP.PH - h), h };
}
```

`kdLoss` 是 $\sum_i q_i \log(q_i/p_S(i))$，$q$ 是这一种目标；`rest` 再加 $r_T \log(r_T/r_S)$，$r_S$ 是学生在前 $K$ 个以外的概率之和。`kdGrad` 是 $p_S - q$，`rest` 的尾部是 $p_S(j)(1 - r_T/r_S)$。

- [ ] **Step 4: 组件**

新建 `src/components/viz/KdTargetPanel.tsx`：

```tsx
import { KD_K, KD_NAMES, KD_TEACHER, KD_TOKENS, KD_Y, KDP, kdpBar, kdPanel, kdpX, type KdKind } from '../../lib/kd-targets';
import { Board } from './primitives/Board';

interface Props {
  kind: KdKind;
}

const STORED_NOTE: Record<KdKind, string> = {
  hard: '（只要数据里的 token）',
  soft: '（整个词表）',
  renorm: '（前 3 个）',
  rest: '（前 3 个，其余由 1 减出）',
};

/**
 * pretraining-distillation 页 Compare 面板（静态）：上文「今天天气很」之后 10 个 token 上的训练目标。
 * 虚线框是老师的完整分布（四个面板一样），主色的条是这一种目标；最后一个槽是「其余」桶，只在 rest 里有。
 * 联动 key：hard、soft、renorm、rest（各自面板的主色条 ↔ pretraining_distillation.py 里定义这种目标的一行）、
 * store（「要存的概率」一行 ↔ 维度表「每个 token 存多少」一列 ↔ topk_storage_bytes 的 return）、
 * grad（「学生等于老师时的梯度」一行 ↔ 维度表「学生等于老师时」一列）。
 */
export default function KdTargetPanel({ kind }: Props) {
  const p = kdPanel(kind);
  const base = KDP.TOP + KDP.PH;
  const bars = p.target.map((q, i) => ({ q, i })).filter((b) => b.q > 0);
  const label = `${KD_NAMES[kind]}：${bars.map((b) => `${KD_TOKENS[b.i]} ${Number(b.q.toFixed(3))}`).join('、')}${p.rest > 0 ? `，其余 ${Number(p.rest.toFixed(3))}` : ''}；要存 ${p.stored} 个概率，学生等于老师时的梯度 ${p.grad}`;
  return (
    <div className="kdp" data-kdp={kind}>
      <Board width={KDP.W} height={KDP.H} label={label} framed={false}>
        <line className="kdp__axis" x1={KDP.X0} y1={base} x2={KDP.W - 4} y2={base} />
        <line className="kdp__grid" x1={KDP.X0} y1={KDP.TOP} x2={KDP.W - 4} y2={KDP.TOP} />
        <text className="kdp__tick" x={KDP.X0 - 4} y={KDP.TOP + 3} textAnchor="end">
          1
        </text>
        <text className="kdp__tick" x={KDP.X0 - 4} y={base + 3} textAnchor="end">
          0
        </text>
        <g className="kdp__teacher">
          {KD_TEACHER.map((t, i) => {
            const tb = kdpBar(t);
            return <rect key={i} x={kdpX(i)} y={tb.y} width={KDP.BAR} height={tb.h} />;
          })}
        </g>
        <g className="kdp__target" data-hl={kind}>
          {bars.map(({ q, i }) => {
            const b = kdpBar(q);
            return <rect key={i} x={kdpX(i)} y={b.y} width={KDP.BAR} height={b.h} />;
          })}
          {p.rest > 0 && <rect className="kdp__rest" x={kdpX(10)} y={kdpBar(p.rest).y} width={KDP.BAR} height={kdpBar(p.rest).h} />}
        </g>
        {KD_TOKENS.map((t, i) => (
          <text key={t} className="kdp__tok" x={kdpX(i) + KDP.BAR / 2} y={KDP.LABEL_Y} textAnchor="middle">
            {t}
          </text>
        ))}
        {p.rest > 0 && (
          <text className="kdp__tok" x={kdpX(10) + KDP.BAR / 2} y={KDP.LABEL_Y} textAnchor="middle">
            其余
          </text>
        )}
        <text className="kdp__tick" x={KDP.W - 4} y={KDP.H - 3} textAnchor="end">
          {`上文「今天天气很」，数据里下一个是「${KD_TOKENS[KD_Y]}」，K = ${KD_K}`}
        </text>
      </Board>
      <div className="kdp__read">
        <p className="kdp__row" data-hl="store">
          {'要存的概率：'}
          <b data-v="stored">{String(p.stored)}</b>
          {` 个${STORED_NOTE[kind]}`}
        </p>
        <p className="kdp__row" data-hl="grad">
          {'学生等于老师时的梯度：'}
          <b data-v="grad">{p.grad}</b>
        </p>
      </div>
    </div>
  );
}
```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/kd-targets.test.tsx`
Expected：`Tests  9 passed (9)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- KdTargetPanel（pretraining-distillation 的「图示」：同一个位置上的四种训练目标） ---------- */
/* 四个面板排成 2 × 2，手机上一个一列；差别看维度表，不画箭头 */
.cmp:has(.kdp) .cmp__panels { grid-auto-flow: row; grid-template-columns: repeat(2, minmax(0, 1fr)); grid-auto-columns: auto; gap: 8px; }
.cmp:has(.kdp) .cmp__arrow { display: none; }
.kdp .viz-svg { max-width: 380px; margin: 4px auto 6px; }
.viz-svg .kdp__tick { font-size: 8px; fill: var(--text-2); }
.viz-svg .kdp__tok { font-size: 9px; fill: var(--text); }
.viz-svg .kdp__tick, .viz-svg .kdp__tok { font-family: var(--font-sans); pointer-events: none; }
.kdp__axis { stroke: var(--viz-muted); stroke-width: 0.8; }
.kdp__grid { stroke: var(--border); stroke-width: 0.6; stroke-dasharray: 2 2; }
/* 虚线框是老师的完整分布（四个面板一样），不接指针；主色的条是这一种目标，「其余」桶用警示色 */
.kdp__teacher rect { fill: none; stroke: var(--text-2); stroke-width: 1; stroke-dasharray: 2 1.5; }
.viz-svg .kdp__teacher rect { pointer-events: none; }
.kdp__target rect { fill: var(--accent); fill-opacity: 0.85; }
.kdp__target .kdp__rest { fill: var(--warn); }
.kdp__read { margin: 2px 0 0; font-size: 0.75rem; line-height: 1.7; }
.kdp__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.kdp__read b { color: var(--accent); }
.kdp__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
@media (max-width: 600px) {
  .cmp:has(.kdp) .cmp__panels { grid-template-columns: minmax(0, 1fr); }
}
```

四个面板在电脑上排成两行两列（`Compare` 默认是一行四个，面板之间的箭头藏起来），600px 以下一列。老师的虚线框和所有的字都不接指针，指针只落在主色的条、「其余」桶和两行读数上。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/kd-targets.test.tsx`，看到失败后恢复（先 `cp <文件> .superpowers/sdd/11c-logs/bak/<文件名>.bak`，看完 `cp` 回来，再 `cmp` 确认一样）。第 1 到 17 条改 `src/lib/kd-targets.ts`，第 18 到 26 条改 `src/components/viz/KdTargetPanel.tsx`：

1. `  if (kind === 'renorm') return pT.map((x, i) => (top.has(i) ? x / s : 0));` 改成 `  if (kind === 'renorm') return pT.map((x, i) => (top.has(i) ? x : 0));`（前 K 个不归一化）：`5 failed`
2. `  return kind === 'rest' ? 1 - kdKept(pT, k) : 0;` 改成 `  return kind === 'rest' ? kdKept(pT, k) : 0;`（桶里放的是留下的质量）：`5 failed`
3. `  return pS.map((p, i) => (top.has(i) ? p - pT[i] : p * (1 - rT / rS)));` 改成 `  return pS.map((p, i) => (top.has(i) ? p - pT[i] : p * (1 - rS / rT)));`（桶的梯度里老师和学生的尾部质量对调）：`2 failed`
4. `    if (rT > 0) l += rT * Math.log(rT / rS);` 改成 `    if (rT > 0) l += rS * Math.log(rS / rT);`（桶的一项按学生的尾部质量加权）：`1 failed`
5. `  for (let i = 0; i < q.length; i++) if (q[i] > 0) l += q[i] * Math.log(q[i] / pS[i]);` 改成 `  for (let i = 0; i < q.length; i++) if (q[i] > 0) l += pS[i] * Math.log(pS[i] / q[i]);`（KL 的方向反了）：`1 failed`
6. `  if (kind !== 'rest') return pS.map((p, i) => p - q[i]);` 改成 `  if (kind !== 'rest') return pS.map((p, i) => q[i] - p);`（梯度的符号反了）：`2 failed`
7. `  return tokens * k * (idxBytes + probBytes);` 改成 `  return tokens * k * probBytes;`（忘了存下标）：`1 failed`
8. `  return tokens * vocab * probBytes;` 改成 `  return tokens * vocab * (probBytes + KD_IDX_BYTES);`（整个词表也存下标）：`1 failed`
9. `export const KD_Y = 1;` 改成 `export const KD_Y = 0;`（数据里的 token 换成老师的第一名）：`7 failed`
10. `export const KD_K = 3;` 改成 `export const KD_K = 4;`（面板里留前 4 个）：`7 failed`
11. `.sort((a, b) => b[0] - a[0] || a[1] - b[1])` 改成 `.sort((a, b) => a[0] - b[0] || a[1] - b[1])`（留下的是概率最小的 k 个）：`7 failed`
12. `  if (b < 1e6) return ` 改成 `  if (b < 1e9) return `（MB 也写成 KB）：`1 failed`
13. `  return { y: r2(KDP.TOP + KDP.PH - h), h };` 改成 `  return { y: r2(KDP.TOP + h), h };`（条从上往下画）：`1 failed`
14. `  if (kind === 'hard') return pT.map((_, i) => (i === y ? 1 : 0));` 改成 `  if (kind === 'hard') return pT.map((_, i) => (i === y ? pT[i] : 0));`（one-hot 的目标是老师的概率）：`6 failed`
15. `  const stored = kind === 'hard' ? 0 : kind === 'soft' ? KD_TEACHER.length : KD_K;` 改成 `  const stored = kind === 'hard' ? 0 : kind === 'soft' ? KD_TEACHER.length : KD_K + 1;`（把桶也算成要存的概率）：`2 failed`
16. `export const KD_TABLE_K = 64;` 改成 `export const KD_TABLE_K = 100;`（维度表的 K 换了）：`1 failed`
17. `export const kdFmt = (x: number) => String(Number(x.toFixed(2)));` 改成 `export const kdFmt = (x: number) => x.toFixed(2);`（读数留着末尾的 0）：`3 failed`
18. `        <g className="kdp__target" data-hl={kind}>` 改成 `        <g className="kdp__target" data-hl="soft">`（四个面板的条都挂 soft）：`1 failed`
19. `          <b data-v="grad">{p.grad}</b>` 改成 `          <b data-v="grad">{String(p.stored)}</b>`（梯度一行显示要存的个数）：`1 failed`
20. `        <p className="kdp__row" data-hl="store">` 改成 `        <p className="kdp__row" data-hl="grad">`（要存的一行挂错 key）：`1 failed`
21. `  renorm: '（前 3 个）',` 改成 `  renorm: '（整个词表）',`（归一化的说明写成整个词表）：`1 failed`
22. `<rect className="kdp__rest" x={kdpX(10)}` 改成 `<rect className="kdp__rest" x={kdpX(9)}`（「其余」桶画在最后一个 token 上）：`1 failed`
23. `            const tb = kdpBar(t);` 改成 `            const tb = kdpBar(p.target[i]);`（虚线框画成目标而不是老师）：`1 failed`
24. `要存 ${p.stored} 个概率` 改成 `要存 ${p.stored + 1} 个概率`（读屏说明里多算一个）：`1 failed`
25. `        {p.rest > 0 && (` 改成 `        {p.rest >= 0 && (`（每个面板都写「其余」）：`1 failed`
26. `数据里下一个是「${KD_TOKENS[KD_Y]}」` 改成 `数据里下一个是「${KD_TOKENS[0]}」`（图底的说明写错数据里的 token）：`1 failed`

第 1 到 8 条是目标、桶、梯度、KL 的方向和存储的公式，第 9 到 11 条是数据里的 token、$K$ 和取前 $K$ 个的顺序，第 12、13 条是字节的格式和条的方向，第 14 到 17 条是 one-hot 的目标、要存的个数、维度表的 $K$ 和读数的格式，第 18 到 26 条是面板里的 key、读数、说明、桶的位置、虚线框、读屏说明和图底的字。悬停以后四个面板、维度表和代码一起高亮，由 Task 2 的 E2E 查。

- [ ] **Step 8: README**

`README.md`，图组件清单，在 `MlpBackpropStepper` 那一条前面插入一条（接在 `CollapseExplorer` 后面）：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `KdTargetPanel`（pretraining-distillation 的 Compare 面板，静态）：`<KdTargetPanel kind="hard|soft|renorm|rest" />`。同一个位置（上文「今天天气很」，数据里下一个是「热」）上 10 个 token 的训练目标，老师的分布是编的（0.4、0.25、0.12、…，前 3 个之和 0.77），虚线框是老师的完整分布，主色的条是这一种目标：one-hot 只认「热」；完整分布就是老师；top-K 归一化只留前 3 个、各除以 0.77；top-K 加其余把前 3 个照抄、剩下的 0.23 放进「其余」桶（警示色）。读数是图里要存几个概率和学生等于老师时梯度各分量的绝对值之和（1.5、0、0.46、0），数据和梯度在 `src/lib/kd-targets.ts`，梯度由单元测试和中心差分核对。联动 key：`hard`、`soft`、`renorm`、`rest`（各自面板的主色条）、`store`（「要存的概率」一行和维度表「每个 token 存多少」一列）、`grad`（「学生等于老师时的梯度」一行和维度表的同名一列）。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  127 passed (127)`、`Tests  1136 passed (1136)`；pytest `978 passed`；`106 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`
Expected：`978 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test`
Expected：0 failed，`1477 passed`、`11 skipped`（这个任务只加单元测试，面板还没有页面用）。跑完 `lsof -nP -iTCP:4397 -sTCP:LISTEN` 没有输出。机器很忙时个别旧的 spec 会因为 30 秒超时失败（演练时 `linear-attention`、`moe-basics`、`sampling-strategies` 各有一个），单独重跑那几个 spec 全部通过就算过。

图里的字（`src/lib/` 和组件里的中文字符串）照页面的措辞和缩写规则（构建只查 MDX，见「10c 审核后确认的事实」）：

```bash
command grep -n "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少" src/lib/kd-targets.ts src/components/viz/KdTargetPanel.tsx
for f in src/lib/kd-targets.ts src/components/viz/KdTargetPanel.tsx; do python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^\s*(//|/?\*).*$","",s); print(sys.argv[1].split("/")[-1], sorted({w for t in re.findall(r"[\x27\x60\"]([^\x27\x60\"\n]*[\u4e00-\u9fff][^\x27\x60\"\n]*)[\x27\x60\"]|>([^<>{}\n]*[\u4e00-\u9fff][^<>{}\n]*)<", s) for x in t for w in re.findall(r"(?<![A-Za-z0-9_])[A-Z][A-Z0-9]+(?![A-Za-z0-9_])", x)}))' "$f"; done
```

Expected：第一条没有输出；第二条打印 `kd-targets.ts []`、`KdTargetPanel.tsx []`。

Run: `command grep -nE '^\s*(//|/\*|\*)' src/lib/kd-targets.ts src/components/viz/KdTargetPanel.tsx tests/unit/kd-targets.test.tsx | command grep -wE "LR|WSD|EMA|TPP|NLL|FLOP|KD|CE|PB"`
Expected：没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/kd-targets.ts src/components/viz/KdTargetPanel.tsx tests/unit/kd-targets.test.tsx src/styles/viz.css README.md
git commit -m "feat: KdTargetPanel for pretraining-distillation (the training target at one position, the context 今天天气很 with 热 next in the data, over 10 toy tokens whose teacher probabilities run from 0.4 to 0.005, drawn four ways: one-hot on 热, the full teacher distribution, the top 3 divided by their sum 0.77, and the top 3 copied with the remaining 0.23 in an 其余 bucket; the teacher's distribution is a dashed outline in every panel; the readouts give how many probabilities are stored, 0, 10, 3 and 3, and the sum of the absolute gradient on the student logits when the student equals the teacher, 1.5, 0, 0.46 and 0; the lib computes the targets, the KL with and without the bucket and its gradient, checked against central differences in the unit test, and the storage, 500 KB a token for a 250,000-token vocabulary at 2 bytes a probability and 384 B for the top 64 with 4-byte indices)"
```

---

### Task 2: pretraining-distillation 知识点（PyTorch CPU 解法 + 页面 + E2E），synthetic-data 指过来

**推荐模型：** standard（内容照抄；synthetic-data 的一句、`related` 和它的 spec 各一处、README 两处按原文替换）

**Files:**
- Create: `solutions/pretraining/pretraining_distillation.py`、`solutions/pretraining/test_pretraining_distillation.py`、`src/content/topics/pretraining/pretraining-distillation.mdx`、`tests/e2e/pretraining-distillation.spec.ts`
- Modify: `src/content/topics/pretraining/synthetic-data.mdx`（「直觉」最后一段一句、`related`）、`tests/e2e/synthetic-data.spec.ts`（`related` 的断言）、`README.md`（联动 key、现有的解法）

**Interfaces:**
- Consumes：Task 1 的 `KdTargetPanel`（默认导出，`kind` 取 `hard`、`soft`、`renorm`、`rest`）和六个联动 key（`hard`、`soft`、`renorm`、`rest`、`store`、`grad`）；`Compare`、`ComparePanel`；synthetic-data、inference-aware-scaling、r1-style-rl、kl-estimators 的页面标题（synthetic-data 是 11b 页面，执行前要复核，见「依赖已有页面的原文」）。
- Produces：
  - 页面 `pretraining/pretraining-distillation`：标题「预训练蒸馏：用老师的 logits 训小模型」，`order: 8`，5 道题 `ptdistill-loss`（概念）、`ptdistill-compare`（对比）、`ptdistill-teacher`（开放）、`ptdistill-topk`（计算）、`ptdistill-code`（手撕）；`related: [synthetic-data]`（Task 4 加 mtp-objective，Task 6 加 mid-training-annealing）。
  - `pretraining_distillation.py`：区域里的 `kd_loss(student_logits, teacher_logits, tau=1.0, lam=1.0, targets=None)`、`teacher_topk(teacher_logits, k)`（返回下标和在整个词表上取的 log 概率；`k` 不是 1 到词表大小的整数时抛 `ValueError`，和 Task 1 的 `kdTopK` 一样）、`topk_kd_loss(student_logits, topk_idx, topk_logprobs, mode)`（`mode` 是 `'renorm'` 或 `'bucket'`，别的写法抛 `ValueError`）、`topk_storage_bytes(tokens, k, idx_bytes=4, prob_bytes=2)`、`full_storage_bytes(tokens, vocab, prob_bytes=2)`；区域外的玩具 `TOY_TEACHER`（和 Task 1 的 `KD_TEACHER` 一样的 10 个概率，float64）、`TOY_TARGET`（1）、`TOY_K`（3）和 `figure_readouts()`（返回 `{"grad": {hard, soft, renorm, rest}, "kept": 0.77, "rest": 0.23}`，梯度用 autograd 求）。后面的任务不导入它。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/pretraining/test_pretraining_distillation.py`：

```python
import math

import pytest
import torch
import torch.nn.functional as F

from pretraining_distillation import (
    TOY_K,
    TOY_TARGET,
    TOY_TEACHER,
    figure_readouts,
    full_storage_bytes,
    kd_loss,
    teacher_topk,
    topk_kd_loss,
    topk_storage_bytes,
)

# 两个位置、6 个 token 的老师和学生（float64），学生和老师差得不少
TEACHER = torch.tensor([[2.0, 1.0, 0.5, -0.5, -1.0, -2.0], [0.0, 1.5, -0.5, 1.0, -1.5, 0.5]], dtype=torch.float64)
STUDENT = torch.tensor([[0.5, 1.5, -1.0, 0.0, 0.5, -0.5], [1.0, 0.0, 0.5, -1.0, 0.0, 1.5]], dtype=torch.float64)
TARGETS = torch.tensor([1, 3])
# 下面的比较都用 rtol=0、atol=1e-12：全是 float64，softmax、log 和求和的舍入在 1e-15 量级，
# 1e-12 留足余量，又远小于写错的版本差出的量


def grad_of(f, z):
    z = z.clone().requires_grad_(True)
    f(z).backward()
    return z.grad


def test_kd_loss_is_the_forward_kl_teacher_to_student_and_zero_when_they_are_equal():
    p_t, p_s = TEACHER.softmax(-1), STUDENT.softmax(-1)
    forward = (p_t * (p_t.log() - p_s.log())).sum(-1).mean()
    reverse = (p_s * (p_s.log() - p_t.log())).sum(-1).mean()
    torch.testing.assert_close(kd_loss(STUDENT, TEACHER), forward, rtol=0, atol=1e-12)
    # 两个方向在这个例子上差得多：写反了测得出来
    assert abs(forward.item() - reverse.item()) > 0.05
    assert abs(kd_loss(TEACHER, TEACHER).item()) < 1e-12
    assert kd_loss(STUDENT, TEACHER).item() > 0


def test_at_tau_1_the_gradient_on_the_student_logits_is_p_s_minus_p_t_over_the_positions():
    g = grad_of(lambda z: kd_loss(z, TEACHER), STUDENT)
    torch.testing.assert_close(g, (STUDENT.softmax(-1) - TEACHER.softmax(-1)) / 2, rtol=0, atol=1e-12)


def test_tau_divides_both_sides_and_tau_squared_keeps_the_gradient_at_tau_times_the_difference():
    for tau in (0.5, 2.0, 4.0):
        p_t, p_s = (TEACHER / tau).softmax(-1), (STUDENT / tau).softmax(-1)
        want = tau**2 * (p_t * (p_t.log() - p_s.log())).sum(-1).mean()
        torch.testing.assert_close(kd_loss(STUDENT, TEACHER, tau=tau), want, rtol=0, atol=1e-12)
        # KL(p_T^τ ‖ p_S^τ) 对 z_S 的梯度是 (p_S^τ − p_T^τ)/τ，乘 τ² 以后是 τ·(p_S^τ − p_T^τ)，再按 2 个位置平均
        g = grad_of(lambda z: kd_loss(z, TEACHER, tau=tau), STUDENT)
        torch.testing.assert_close(g, tau * (p_s - p_t) / 2, rtol=0, atol=1e-12)


def test_lambda_0_is_the_cross_entropy_on_the_data_and_lambda_mixes_the_two_losses():
    ce = F.cross_entropy(STUDENT, TARGETS)
    torch.testing.assert_close(kd_loss(STUDENT, TEACHER, lam=0.0, targets=TARGETS), ce, rtol=0, atol=1e-12)
    soft = kd_loss(STUDENT, TEACHER, tau=2.0)
    mixed = kd_loss(STUDENT, TEACHER, tau=2.0, lam=0.3, targets=TARGETS)
    torch.testing.assert_close(mixed, 0.7 * ce + 0.3 * soft, rtol=0, atol=1e-12)
    # 交叉熵用的是 τ = 1 的学生分布，不随 τ 变
    torch.testing.assert_close(kd_loss(STUDENT, TEACHER, tau=3.0, lam=0.0, targets=TARGETS), ce, rtol=0, atol=1e-12)
    # 三维的 logit（batch、序列、词表）也能算
    s3, t3 = STUDENT.unsqueeze(0), TEACHER.unsqueeze(0)
    torch.testing.assert_close(kd_loss(s3, t3, lam=0.5, targets=TARGETS.unsqueeze(0)), 0.5 * ce + 0.5 * kd_loss(STUDENT, TEACHER), rtol=0, atol=1e-12)


def test_teacher_topk_keeps_the_k_largest_log_probabilities_over_the_full_vocabulary():
    idx, lp = teacher_topk(TEACHER, 2)
    assert idx.tolist() == [[0, 1], [1, 3]]
    torch.testing.assert_close(lp, F.log_softmax(TEACHER, -1).gather(-1, idx), rtol=0, atol=0)
    assert teacher_topk(TEACHER, 4)[0].shape == (2, 4)
    # 和 kd-targets.ts 的 kdTopK 一样：k 是 1 到词表大小（这里是 6）的整数
    for k in (0, 7, 2.5):
        with pytest.raises(ValueError, match=f"k = {k} is not in"):
            teacher_topk(TEACHER, k)


def test_with_k_equal_to_the_vocabulary_both_top_k_losses_equal_full_distillation():
    idx, lp = teacher_topk(TEACHER, 6)
    full = kd_loss(STUDENT, TEACHER)
    for mode in ("renorm", "bucket"):
        torch.testing.assert_close(topk_kd_loss(STUDENT, idx, lp, mode), full, rtol=0, atol=1e-12)
        g = grad_of(lambda z: topk_kd_loss(z, idx, lp, mode), STUDENT)
        torch.testing.assert_close(g, grad_of(lambda z: kd_loss(z, TEACHER), STUDENT), rtol=0, atol=1e-12)


def test_renormalising_divides_the_kept_probabilities_by_their_sum_and_pushes_the_tail_towards_zero():
    idx, lp = teacher_topk(TEACHER, 3)
    q = lp.exp() / lp.exp().sum(-1, keepdim=True)
    p_s = STUDENT.softmax(-1)
    want = (q * (q.log() - p_s.gather(-1, idx).log())).sum(-1).mean()
    torch.testing.assert_close(topk_kd_loss(STUDENT, idx, lp, "renorm"), want, rtol=0, atol=1e-12)
    # 梯度是 p_S − q̃：前 k 个以外的 token 是 p_S 本身，学生等于老师时也不是 0
    target = torch.zeros_like(p_s).scatter(-1, idx, q)
    torch.testing.assert_close(grad_of(lambda z: topk_kd_loss(z, idx, lp, "renorm"), STUDENT), (p_s - target) / 2, rtol=0, atol=1e-12)
    g_t = grad_of(lambda z: topk_kd_loss(z, idx, lp, "renorm"), TEACHER)
    p_t = TEACHER.softmax(-1)
    tail = torch.ones_like(p_t, dtype=torch.bool).scatter(-1, idx, False)
    torch.testing.assert_close(g_t[tail], p_t[tail] / 2, rtol=0, atol=1e-12)


def test_the_bucket_compares_the_teachers_leftover_mass_with_the_students():
    idx, lp = teacher_topk(TEACHER, 3)
    p_t, p_s = TEACHER.softmax(-1), STUDENT.softmax(-1)
    tail = torch.ones_like(p_t, dtype=torch.bool).scatter(-1, idx, False)
    r_t, r_s = (p_t * tail).sum(-1), (p_s * tail).sum(-1)
    kept = (p_t.gather(-1, idx) * (p_t.gather(-1, idx).log() - p_s.gather(-1, idx).log())).sum(-1)
    want = (kept + r_t * (r_t.log() - r_s.log())).mean()
    torch.testing.assert_close(topk_kd_loss(STUDENT, idx, lp, "bucket"), want, rtol=0, atol=1e-12)
    # 前 k 个上梯度是 p_S − p_T，前 k 个以外是 p_S·(1 − r_T/r_S)：按学生自己的比例分，总量对上就停
    g = grad_of(lambda z: topk_kd_loss(z, idx, lp, "bucket"), STUDENT)
    want_g = torch.where(tail, p_s * (1 - r_t / r_s).unsqueeze(-1), p_s - p_t) / 2
    torch.testing.assert_close(g, want_g, rtol=0, atol=1e-12)
    # 学生等于老师时梯度是 0
    assert grad_of(lambda z: topk_kd_loss(z, idx, lp, "bucket"), TEACHER).abs().max().item() < 1e-12


def test_an_unknown_mode_is_an_error():
    idx, lp = teacher_topk(TEACHER, 3)
    with pytest.raises(ValueError):
        topk_kd_loss(STUDENT, idx, lp, "renormalise")


def test_storage_counts_the_indices_and_the_probabilities():
    assert topk_storage_bytes(1, 64) == 384
    assert topk_storage_bytes(1, 64, idx_bytes=0) == 128
    assert topk_storage_bytes(1, 64, prob_bytes=4) == 512
    assert topk_storage_bytes(10**12, 64) == 384 * 10**12
    assert full_storage_bytes(1, 250_000) == 500_000
    assert full_storage_bytes(10**12, 250_000) == 5 * 10**17
    assert full_storage_bytes(1, 250_000, prob_bytes=4) == 10**6
    assert full_storage_bytes(1, 1000) == 2000
    # 页面上的「约 1/1300」：500000 / 384 = 1302.08
    assert round(full_storage_bytes(1, 250_000) / topk_storage_bytes(1, 64)) == 1302


def test_the_figure_readouts_match_the_page():
    r = figure_readouts()
    assert TOY_K == 3 and TOY_TARGET == 1
    assert TOY_TEACHER.dtype == torch.float64
    # 页面和图里写到两位小数：1.5、0、0.46、0；前 3 个之和 0.77，桶里 0.23
    assert {k: round(v, 2) for k, v in r["grad"].items()} == {"hard": 1.5, "soft": 0.0, "renorm": 0.46, "rest": 0.0}
    # 这几个数在 float64 里只差舍入：1e-12 远大于舍入误差，又远小于两位小数的间距
    assert math.isclose(r["grad"]["renorm"], 2 * (1 - 0.77), rel_tol=0, abs_tol=1e-12)
    assert math.isclose(r["grad"]["hard"], 1.5, rel_tol=0, abs_tol=1e-12)
    assert r["grad"]["soft"] < 1e-12 and r["grad"]["rest"] < 1e-12
    assert math.isclose(r["kept"], 0.77, rel_tol=0, abs_tol=1e-12)
    assert math.isclose(r["rest"], 0.23, rel_tol=0, abs_tol=1e-12)
```

测试全用 float64、`rtol=0`、`atol=1e-12`（理由写在文件开头的注释里）。梯度用 autograd 算，和手写的 $p_S - p_T$、$\tau(p_S^{\tau} - p_T^{\tau})$、$p_S(1 - r_T/r_S)$ 对照。每个参数都有一条断言用到：`tau` 和 `lam` 各改一次看损失变；`targets` 是 λ < 1 时交叉熵用的数据；`k` 等于词表大小时两种 top-K 损失都等于完整的蒸馏；`idx_bytes`、`prob_bytes`、`vocab` 各换一个值看字节数跟着变。守卫和 Task 1 对等：`k` 取 0、7（词表是 6）、2.5 都报错。页面上的数也锁住：四个面板的读数 1.5、0、0.46、0，存储 384 B、500 KB，两者之比约 1302 倍。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/pretraining/test_pretraining_distillation.py`
Expected：`ModuleNotFoundError: No module named 'pretraining_distillation'`，`1 error during collection`。

- [ ] **Step 3: 解法**

新建 `solutions/pretraining/pretraining_distillation.py`：

```python
"""预训练蒸馏：带温度的 KL 蒸馏损失和它与交叉熵的混合、离线只存老师前 k 个概率时的两种做法（重新归一化、加一个「其余」桶）、存这些概率要多少字节，CPU 上的 PyTorch。"""
import torch
import torch.nn.functional as F

# 和本页图里（src/lib/kd-targets.ts）一样的玩具：上文「今天天气很」之后 10 个 token 上老师的分布，数据里下一个是「热」（从 0 数第 1 个）
TOY_TEACHER = torch.tensor([0.4, 0.25, 0.12, 0.08, 0.05, 0.04, 0.03, 0.015, 0.01, 0.005], dtype=torch.float64)
TOY_TARGET = 1
TOY_K = 3


# @region:main
def kd_loss(student_logits, teacher_logits, tau=1.0, lam=1.0, targets=None):
    # @step:1 两边的 logit 都除以温度 τ 再 softmax；KL(p_T ‖ p_S) 在整个词表上求和，再按位置平均
    log_ps = F.log_softmax(student_logits / tau, dim=-1)
    log_pt = F.log_softmax(teacher_logits / tau, dim=-1)
    kl = (log_pt.exp() * (log_pt - log_ps)).sum(-1).mean()  # @hl:soft
    # 💡 乘 τ²：KL 对学生 logit 的梯度是 (p_S − p_T)/τ，乘了以后量级不随 τ 变
    soft = tau**2 * kl
    if lam == 1.0:
        return soft
    # @step:2 和数据里下一个 token 的交叉熵混合：(1 − λ)·CE + λ·τ²·KL，交叉熵用 τ = 1 的学生分布
    v = student_logits.shape[-1]
    ce = F.cross_entropy(student_logits.reshape(-1, v), targets.reshape(-1))  # @hl:hard
    return (1 - lam) * ce + lam * soft


def teacher_topk(teacher_logits, k):
    # @step:3 离线跑一遍老师：每个位置只存前 k 个 token 的下标和 log 概率（在整个词表上 softmax 以后取）
    if not (isinstance(k, int) and 1 <= k <= teacher_logits.shape[-1]):
        raise ValueError(f"k = {k} is not in [1, {teacher_logits.shape[-1]}]")
    vals, idx = F.log_softmax(teacher_logits, dim=-1).topk(k, dim=-1)
    return idx, vals


def topk_kd_loss(student_logits, topk_idx, topk_logprobs, mode):
    # @step:4 学生的分布仍在整个词表上，取出老师存下的那 k 个位置
    log_ps = F.log_softmax(student_logits, dim=-1)
    log_ps_k = log_ps.gather(-1, topk_idx)
    if mode == "renorm":
        # @step:5 重新归一化：前 k 个的概率除以它们的和，其余的 token 当作概率 0
        log_q = topk_logprobs.log_softmax(-1)  # @hl:renorm
        # ⚠️ 学生在前 k 个以外的概率也被往 0 压：学生已经等于老师时梯度还不是 0
        return (log_q.exp() * (log_q - log_ps_k)).sum(-1).mean()
    if mode != "bucket":
        raise ValueError(f"mode 只能是 renorm 或 bucket：{mode}")
    # @step:6 「其余」桶：前 k 个照抄，老师剩下的概率 r_T 合成一项，和学生在前 k 个以外的总概率 r_S 比
    q = topk_logprobs.exp()
    kl = (q * (topk_logprobs - log_ps_k)).sum(-1)
    if topk_idx.shape[-1] < student_logits.shape[-1]:
        r_t = (1 - q.sum(-1)).clamp_min(0)  # @hl:rest
        tail = torch.ones_like(log_ps, dtype=torch.bool).scatter(-1, topk_idx, False)
        log_r_s = log_ps.masked_fill(~tail, float("-inf")).logsumexp(-1)
        kl = kl + torch.xlogy(r_t, r_t) - r_t * log_r_s
    return kl.mean()


def topk_storage_bytes(tokens, k, idx_bytes=4, prob_bytes=2):
    # @step:7 每个 token 存 k 个下标和 k 个概率；存整个词表时下标就是位置，见 full_storage_bytes
    return tokens * k * (idx_bytes + prob_bytes)  # @hl:store


def full_storage_bytes(tokens, vocab, prob_bytes=2):
    return tokens * vocab * prob_bytes
# @endregion


def figure_readouts():
    """本页图里的读数：学生等于老师时，四种目标对学生 logit 的梯度各分量的绝对值之和（用 autograd 求），和留下、放进桶的概率。"""
    z_t = TOY_TEACHER.log().unsqueeze(0)
    idx, lp = teacher_topk(z_t, TOY_K)
    y = torch.tensor([TOY_TARGET])
    losses = {
        "hard": lambda z: kd_loss(z, z_t, lam=0.0, targets=y),
        "soft": lambda z: kd_loss(z, z_t),
        "renorm": lambda z: topk_kd_loss(z, idx, lp, "renorm"),
        "rest": lambda z: topk_kd_loss(z, idx, lp, "bucket"),
    }
    out = {}
    for name, f in losses.items():
        z = z_t.clone().requires_grad_(True)
        f(z).backward()
        out[name] = z.grad.abs().sum().item()
    kept = lp.exp().sum().item()
    return {"grad": out, "kept": kept, "rest": 1 - kept}
```

区域里最长的一行代码 85 列，最长的注释 79 列（汉字按两列算；行尾的 `# @hl` 标记和 `# @step` 那一行不算，它们不显示成代码），1280 下代码框不横向滚动（Step 12 用 `pre-scroll.mjs` 核对）。

- [ ] **Step 4: 跑测试，确认通过（两种 Python）**

Run: `npm run test:py -- solutions/pretraining/test_pretraining_distillation.py`
Expected：`11 passed`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest solutions/pretraining/test_pretraining_distillation.py`（在仓库根目录跑，CI 版本的 venv；没有这个 venv 就跳过，在报告里说）
Expected：`11 passed`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npm run test:py -- solutions/pretraining/test_pretraining_distillation.py`，看到失败后恢复（先 `cp <文件> .superpowers/sdd/11c-logs/bak/<文件名>.bak`，看完 `cp` 回来，再 `cmp` 确认一样）。都改 `solutions/pretraining/pretraining_distillation.py`：

1. `    kl = (log_pt.exp() * (log_pt - log_ps)).sum(-1).mean()  # @hl:soft` 改成 `    kl = (log_ps.exp() * (log_ps - log_pt)).sum(-1).mean()  # @hl:soft`（KL 的方向反了）：`4 failed`
2. `    log_pt = F.log_softmax(teacher_logits / tau, dim=-1)` 改成 `    log_pt = F.log_softmax(teacher_logits, dim=-1)`（温度只除学生）：`1 failed`
3. `    log_ps = F.log_softmax(student_logits / tau, dim=-1)` 改成 `    log_ps = F.log_softmax(student_logits, dim=-1)`（温度只除老师）：`1 failed`
4. `    soft = tau**2 * kl` 改成 `    soft = kl`（没乘 τ²）：`1 failed`
5. `    soft = tau**2 * kl` 改成 `    soft = tau * kl`（只乘了 τ）：`1 failed`
6. `    return (1 - lam) * ce + lam * soft` 改成 `    return lam * ce + (1 - lam) * soft`（λ 给错了一项）：`2 failed`
7. `    if lam == 1.0:` 改成 `    if lam > 0:`（λ 不到 1 时也只返回蒸馏项）：`1 failed`
8. `    ce = F.cross_entropy(student_logits.reshape(-1, v), targets.reshape(-1))  # @hl:hard` 改成 `    ce = F.cross_entropy((student_logits / tau).reshape(-1, v), targets.reshape(-1))  # @hl:hard`（交叉熵也除以温度）：`1 failed`
9. `    vals, idx = F.log_softmax(teacher_logits, dim=-1).topk(k, dim=-1)` 改成 `    vals, idx = teacher_logits.topk(k, dim=-1)`（存的是 logit，不是 log 概率）：`3 failed`
10. `    vals, idx = F.log_softmax(teacher_logits, dim=-1).topk(k, dim=-1)` 改成 `    vals, idx = F.log_softmax(teacher_logits, dim=-1).topk(k, dim=-1, largest=False)`（留下的是最小的 k 个）：`2 failed`
11. `    if mode == "renorm":` 改成 `    if mode == "bucket":`（两种做法对调）：`4 failed`
12. `        log_q = topk_logprobs.log_softmax(-1)  # @hl:renorm` 改成 `        log_q = topk_logprobs  # @hl:renorm`（前 k 个不重新归一化）：`2 failed`
13. `        return (log_q.exp() * (log_q - log_ps_k)).sum(-1).mean()` 改成 `        return (log_q.exp() * (log_q - log_ps_k)).sum(-1).sum()`（按位置求和，不是平均）：`2 failed`
14. `    if mode != "bucket":` 改成 `    if mode == "none":`（不认识的写法也当作桶）：`1 failed`
15. `        r_t = (1 - q.sum(-1)).clamp_min(0)  # @hl:rest` 改成 `        r_t = 1 - log_ps_k.exp().sum(-1)  # @hl:rest`（桶的质量用了学生的）：`2 failed`
16. `        log_r_s = log_ps.masked_fill(~tail, float("-inf")).logsumexp(-1)` 改成 `        log_r_s = log_ps.masked_fill(tail, float("-inf")).logsumexp(-1)`（学生的桶算成了前 k 个）：`2 failed`
17. `        kl = kl + torch.xlogy(r_t, r_t) - r_t * log_r_s` 改成 `        kl = kl - r_t * log_r_s`（桶少了老师的那一项，学生等于老师时损失不是 0）：`1 failed`
18. `    if topk_idx.shape[-1] < student_logits.shape[-1]:` 改成 `    if topk_idx.shape[-1] < 0:`（桶那一项从来不加）：`2 failed`
19. `    return tokens * k * (idx_bytes + prob_bytes)  # @hl:store` 改成 `    return tokens * k * prob_bytes  # @hl:store`（没算下标的字节）：`1 failed`
20. `    return tokens * vocab * prob_bytes` 改成 `    return tokens * vocab * (4 + prob_bytes)`（整个词表也存下标）：`1 failed`
21. `TOY_K = 3` 改成 `TOY_K = 4`（图里留前 4 个）：`1 failed`
22. `TOY_TARGET = 1` 改成 `TOY_TARGET = 0`（数据里的 token 换成老师的第一名）：`1 failed`
23. `        "rest": lambda z: topk_kd_loss(z, idx, lp, "bucket"),` 改成 `        "rest": lambda z: topk_kd_loss(z, idx, lp, "renorm"),`（图里的桶用了重新归一化）：`1 failed`
24. `    kept = lp.exp().sum().item()` 改成 `    kept = lp.exp().max().item()`（留下的质量只算第一名）：`1 failed`
25. `    return tokens * vocab * prob_bytes` 改成 `    return tokens * 250_000 * prob_bytes`（词表大小写死）：`1 failed`

第 1 到 8 条是 KL 的方向、温度和 τ²、λ 和交叉熵，第 9、10 条是老师存的东西和取哪 k 个，第 11 到 14 条是两种做法对调、不重新归一化、按位置求和和不认识的写法，第 15 到 18 条是「其余」桶的两边和它那一项，第 19、20、25 条是存储，第 21 到 24 条是图里的读数。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/pretraining-distillation.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'pretraining/pretraining-distillation/';
const TITLE = '「预训练蒸馏：用老师的 logits 训小模型」那一页';
const CODE = 'figure.ac';
const NAMES = ['one-hot', '完整分布', 'top-K 归一化', 'top-K 加其余'];
const KINDS = ['hard', 'soft', 'renorm', 'rest'] as const;
const TOKENS = ['好', '热', '冷', '闷', '差', '晴', '干', '怪', '糟', '美'];
const LINES = {
  hard: 'ce = F.cross_entropy(student_logits.reshape(-1, v), targets.reshape(-1))',
  soft: 'kl = (log_pt.exp() * (log_pt - log_ps)).sum(-1).mean()',
  renorm: 'log_q = topk_logprobs.log_softmax(-1)',
  rest: 'r_t = (1 - q.sum(-1)).clamp_min(0)',
  store: 'return tokens * k * (idx_bytes + prob_bytes)',
} as const;
const panel = (page: Page, kind: string) => page.locator(`.kdp[data-kdp="${kind}"]`);
/** 维度表第 i 列（不算行名）的四格 */
const column = (page: Page, i: number) =>
  page.locator('figure.cmp tbody tr').evaluateAll((rs, j) => rs.map((r) => r.querySelectorAll('td')[j]?.textContent?.trim()), i);

test('the four panels: the target of each kind over the teacher, the probabilities to store and the gradient when the student equals the teacher', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(NAMES);
  for (const [kind, bars, rest, stored, grad, first] of [
    ['hard', 1, 0, '0', '1.5', '84'],
    ['soft', 10, 0, '10', '0', '33.6'],
    ['renorm', 3, 0, '3', '0.46', '43.64'],
    ['rest', 4, 1, '3', '0', '33.6'],
  ] as const) {
    const p = panel(page, kind);
    await expect(p.locator('.kdp__teacher rect'), kind).toHaveCount(10);
    await expect(p.locator('.kdp__target rect'), kind).toHaveCount(bars);
    await expect(p.locator('.kdp__rest'), kind).toHaveCount(rest);
    await expect(p.locator('.kdp__target rect').first(), kind).toHaveAttribute('height', first);
    await expect(p.locator('.kdp__tok'), kind).toHaveText(kind === 'rest' ? [...TOKENS, '其余'] : TOKENS);
    await expect(p.locator('[data-v="stored"]'), kind).toHaveText(stored);
    await expect(p.locator('[data-v="grad"]'), kind).toHaveText(grad);
  }
  // one-hot 的条在「热」（第 1 格）上；桶在第 10 格，高 0.23
  await expect(panel(page, 'hard').locator('.kdp__target rect')).toHaveAttribute('x', await panel(page, 'soft').locator('.kdp__target rect').nth(1).getAttribute('x') ?? '');
  await expect(panel(page, 'rest').locator('.kdp__rest')).toHaveAttribute('height', '19.32');
  await expect(panel(page, 'renorm').locator('svg')).toHaveAttribute('aria-label', 'top-K 归一化：好 0.519、热 0.325、冷 0.156；要存 3 个概率，学生等于老师时的梯度 0.46');
  await expect(panel(page, 'rest').locator('svg')).toHaveAttribute('aria-label', 'top-K 加其余：好 0.4、热 0.25、冷 0.12，其余 0.23；要存 3 个概率，学生等于老师时的梯度 0');
  await expect(page.locator('figure.cmp thead th')).toHaveText(['目标', '每个 token 存多少', '损失有几项', '尾部的梯度', '学生等于老师时', '老师']);
  await expect(page.locator('figure.cmp tbody th')).toHaveText(NAMES);
  expect(await column(page, 0)).toEqual(['0（就是数据）', '500 KB', '384 B', '384 B']);
  // 维度表「学生等于老师时」一列和四个面板的读数是同一组数
  expect(await column(page, 3)).toEqual(['1.5', '0', '0.46', '0']);
});

test('pointing at a panel\'s bars lights its line of code; pointing at a readout lights every panel and its column; the outlines and the labels take no pointer', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  for (const kind of KINDS) {
    await page.goto(URL);
    const target = kind === 'rest' ? panel(page, kind).locator('.kdp__rest') : panel(page, kind).locator('.kdp__target rect').first();
    await target.scrollIntoViewIfNeeded();
    await point(target, mobile);
    await expect(page.locator('.kdp__target[data-hl-on]'), kind).toHaveCount(1);
    await expect(panel(page, kind).locator('.kdp__target[data-hl-on]'), kind).toHaveCount(1);
    await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`), kind).toContainText(LINES[kind]);
    await expect(page.locator('[data-hl-on]'), kind).toHaveCount(2);
  }
  for (const [key, header, inCode] of [
    ['store', '每个 token 存多少', 1],
    ['grad', '学生等于老师时', 0],
  ] as const) {
    await page.goto(URL);
    const row = panel(page, 'renorm').locator(`.kdp__row[data-hl="${key}"]`);
    await row.scrollIntoViewIfNeeded();
    await point(row, mobile);
    // 四个面板的这一行、维度表的表头和四格，store 再加代码里的一行
    await expect(page.locator('.kdp__row[data-hl-on]'), key).toHaveCount(4);
    await expect(page.locator('figure.cmp thead th[data-hl-on]'), key).toHaveText(header);
    await expect(page.locator('figure.cmp .cmp__table [data-hl-on]'), key).toHaveCount(5);
    await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`), key).toHaveCount(inCode);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(9 + inCode);
  }
  // 老师的虚线框、token 的字和刻度不接指针：one-hot 面板「好」那个字的中心接到指针的不是字
  await page.goto(URL);
  for (const sel of ['.kdp__teacher rect', '.kdp__tok', '.kdp__tick'])
    expect(await panel(page, 'hard').locator(sel).first().evaluate((el) => getComputedStyle(el).pointerEvents), sel).toBe('none');
  const tok = panel(page, 'hard').locator('.kdp__tok').first();
  await tok.scrollIntoViewIfNeeded();
  expect(await tok.evaluate((el) => {
    const r = el.getBoundingClientRect();
    return document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2)?.closest('.kdp__tok, [data-hl]') ? 'live' : 'dead';
  })).toBe('dead');
});

test('each linked line of the code lights its part of the figure', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const code = page.locator(CODE);
  for (const key of [...KINDS, 'store'] as const) {
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    if (key === 'store') {
      await expect(page.locator('.kdp__row[data-hl-on]'), key).toHaveCount(4);
      await expect(page.locator('figure.cmp .cmp__table [data-hl-on]'), key).toHaveCount(5);
      await expect(page.locator('[data-hl-on]'), key).toHaveCount(10);
    } else {
      await expect(panel(page, key).locator('.kdp__target[data-hl-on]'), key).toHaveCount(1);
      await expect(page.locator('[data-hl-on]'), key).toHaveCount(2);
    }
  }
});

test('the code is the hand-written solution of the page, and the page has five questions with one 手撕', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/pretraining/pretraining_distillation.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def kd_loss(student_logits, teacher_logits, tau=1.0, lam=1.0, targets=None):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(8); // 7 个 @step，加上第 1 步之前 kd_loss 的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(5);
  await expect(code).toContainText('def topk_kd_loss(student_logits, topk_idx, topk_logprobs, mode):');
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  for (const [type, n] of [['概念', 1], ['计算', 1], ['对比', 1], ['开放', 1], ['手撕', 1]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  // 整句核对，只在正文（.prose）里找
  const article = page.locator('.prose');
  for (const t of [
    '小模型常常要训远超算力最优的 token 数（见「超过 Chinchilla：推理成本、过训练与下游指标的预测」那一页），预训练蒸馏就是在这时把老师的分布当作更好的目标。',
    '用老师生成的文本（而不是 logits）来训，是合成数据，见「预训练里的合成数据：改写、教科书与模型崩溃」那一页。',
    'SFT（监督微调）阶段在老师生成的回答上训小模型，见「R1 式 RL：推理模型是怎么训出来的」那一页；',
  ])
    await expect(article).toContainText(t);
});

test('the targets take the accent, the bucket --warn and the teacher\'s outline --text-2, in dark mode and again in light mode', async ({ page }) => {
  for (const scheme of ['dark', 'light'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    await page.goto(URL);
    const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
    const accent = await tokenColor(page, '--accent');
    for (const kind of KINDS) {
      const p = panel(page, kind);
      expect(await style(p.locator('.kdp__target rect').first(), 'fill'), `${scheme} ${kind}`).toBe(accent);
      expect(await style(p.locator('.kdp__teacher rect').first(), 'stroke'), `${scheme} ${kind}`).toBe(await tokenColor(page, '--text-2'));
      expect(await style(p.locator('.kdp__teacher rect').first(), 'fill'), `${scheme} ${kind}`).toBe('none');
      expect(await style(p.locator('[data-v="grad"]'), 'color'), `${scheme} ${kind}`).toBe(accent);
      expect(await style(p.locator('.kdp__tok').first(), 'fill'), `${scheme} ${kind}`).toBe(await tokenColor(page, '--text'));
    }
    expect(await style(panel(page, 'rest').locator('.kdp__rest'), 'fill'), scheme).toBe(await tokenColor(page, '--warn'));
  }
});

test('the panels sit two by two on desktop and stack on mobile, with no arrows, and the labels stay on the board', async ({ page }, info) => {
  await page.goto(URL);
  const [a, b, c, d] = await Promise.all(NAMES.map(async (n) => (await page.locator(`[data-cmp-panel="${n}"] .cmp__panel`).boundingBox())!));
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
  // viewBox 宽 300、高 122：每个字都在板子里，token 的字不出自己那一格（格宽 24）
  const m = await page.locator('figure.cmp').evaluate((root) =>
    [...root.querySelectorAll('.kdp__tok, .kdp__tick')].map((t) => {
      const r = (t as SVGGraphicsElement).getBBox();
      return { label: t.textContent ?? '', cls: t.getAttribute('class'), x0: r.x, x1: r.x + r.width, y0: r.y, y1: r.y + r.height };
    }),
  );
  expect(m.length).toBe(4 * (10 + 3) + 1);
  for (const x of m) {
    expect(x.x0, x.label).toBeGreaterThanOrEqual(1);
    expect(x.x1, x.label).toBeLessThanOrEqual(299);
    expect(x.y0, x.label).toBeGreaterThanOrEqual(0);
    expect(x.y1, x.label).toBeLessThanOrEqual(122);
    if (x.cls === 'kdp__tok') expect(x.x1 - x.x0, x.label).toBeLessThanOrEqual(24);
  }
  await expectFiguresFit(page);
});

test('synthetic-data points here and lists it as related both ways, and it is the eighth page of the module', async ({ page }) => {
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['synthetic-data']);
  await page.goto('pretraining/synthetic-data/');
  await expect(page.locator('.prose')).toContainText(`用老师的 logits 而不是老师生成的文本训小模型，见${TITLE}。`);
  await expect(page.locator('#related a[href$="pretraining/pretraining-distillation/"]')).toHaveCount(1);
  await page.goto('pretraining/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 8)).toEqual(['scaling-laws', 'inference-aware-scaling', 'training-stability', 'data-curation', 'data-mixing', 'data-constrained-scaling', 'synthetic-data', 'pretraining-distillation']);
  await expect(page.locator('article[data-topic="pretraining-distillation"]')).toContainText('5 道面试题 · 含手撕');
});
```

`[data-hl-on]` 的个数按 Task 1 的结构数：指一个面板的主色条，亮的是那一组条和代码里对应的一行；指「要存的概率」一行，四个面板的这一行、维度表「每个 token 存多少」一列的表头和四格、代码里 `topk_storage_bytes` 的 return 一起亮。老师的虚线框是 `fill: none`，中心点不在描边上，所以「不接指针」那条直接查计算出来的 `pointer-events` 是 `none`，再用 `elementFromPoint` 查「好」字那里落到的不是字。配色那条在暗色下查完，再用 `emulateMedia` 换成亮色、重新打开页面（主题在加载时定），查桶是 `--warn` 而不是 `--warn-text`（亮色下两者不同）。

- [ ] **Step 7: 跑 E2E，确认失败**

这一步在写页面和改 synthetic-data 之前跑。

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/pretraining-distillation.spec.ts`
Expected：`106 page(s) built`；`14 failed`（页面还不存在）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/pretraining/pretraining-distillation.mdx`：

````markdown
---
title: 预训练蒸馏：用老师的 logits 训小模型
module: pretraining
order: 8
summary: 预训练时数据里每个位置只给出一个真实的下一个 token，大模型（老师）却能给出整个词表上的概率。预训练蒸馏让小模型（学生）在每个位置上拟合老师的分布，通常用前向 KL，和下一个 token 的交叉熵混合。Gemma 2 的 2B、9B 用蒸馏代替了下一个 token 预测。整个词表的概率存不下，要么在线跑老师，要么离线只存前 K 个，截断以后重新归一化还是把剩下的概率合成一个桶，梯度不一样。老师越强不一定越好，要不要为蒸馏专门训一个老师，要看老师是否已经有了、要蒸馏几个学生。
keyPoints:
  - '损失：每个位置在整个词表上算前向 KL，$\mathrm{KL}(p_T \,\|\, p_S)$，等于以老师的分布为目标的交叉熵减去老师的熵。Hinton 等（1503.02531 §2）把它和数据上的交叉熵加权平均；温度 $\tau$ 下软目标的梯度量级按 $1/\tau^2$ 变化，两种目标一起用时乘 $\tau^2$。$\tau = 1$ 时对学生 logits 的梯度是 $p_S - p_T$'
  - 'Gemma 2（2408.00118）的 2B、9B 用蒸馏代替下一个 token 预测，分别训 2T、8T token，§1 说这是算力最优的 token 数的 50 倍以上（§5 又说 2B 训 500B token 是算力最优的 10 倍，按这个算 2T 约是 40 倍）；§5 的表 6 里，2B 的学生在 500B token 上从 7B 的老师蒸馏，3 个基准的平均分从从头训的 60.3 升到 67.7。论文没写老师是哪个模型'
  - '存储：25 万词表、每个概率 2 字节时，整个词表每个 token 要 500 KB；只存前 64 个（4 字节的下标加 2 字节的概率）是 384 字节。只留前 $K$ 个以后重新归一化，学生在前 $K$ 个以外的概率被往 0 压，学生已经等于老师时梯度也不是 0；把剩下的概率合成一个「其余」桶，学生等于老师时梯度是 0'
  - 'Distillation Scaling Laws（2502.08606 v2）：老师已经有了、或者要蒸馏很多个学生时，在一个随学生大小可预测地变化的算力以内，蒸馏好于直接监督训练；只蒸馏一个学生、老师也要从头训时，一般直接训更好。老师太强时学生反而变差（capacity gap），差距是学习能力上的，不只是大小'
  - 'Peng 等（2410.16215）用 `GLM-4-9B` 在 100B token 上蒸馏 1.9B 的学生：logits 先按 top-p 0.95、再按 top-k 100 截断并重新归一化，100B token 的存储从 float32 整个词表的约 5.86 万 TB 降到约 15 TB；SFT 以后 8 个基准的平均分相对只用语言模型损失的基线高 1.6%（相对值，37.7 到 38.3）；学生越大一般得益越多，老师越大不一定越好'
stats:
  - { value: "500 KB", label: "25 万词表、每个概率 2 字节时，存老师整个词表的概率每个 token 要的字节数；只存前 64 个（下标 4 字节、概率 2 字节）是 384 字节" }
  - { value: "60.3 → 67.7", label: "Gemma 2 的表 6：2B 的模型在 500B token 上从头训和从 7B 的老师蒸馏，3 个基准的平均分（2408.00118 §5）" }
  - { value: "0.11 nats", label: "Busbridge 等只存老师前 128 个概率、重新归一化以后，学生的验证 loss 比完整蒸馏高出的量；再混入 0.3 的数据交叉熵，差距在 0.01 nats 以内（2502.08606 附录 G.4）" }
questions:
  - id: ptdistill-loss
    type: 概念
    q: 预训练蒸馏的损失怎么写？温度和 $\tau^2$ 起什么作用？它和 SFT 阶段的蒸馏（比如 R1 把推理链交给小模型）有什么不同？
    a: |
      - **损失。** 预训练语料的每个位置 $t$，老师给出整个词表上的分布 $p_T(\cdot \mid x_{<t})$，学生给出 $p_S(\cdot \mid x_{<t})$。蒸馏项是前向 KL：

        $$
        \mathrm{KL}(p_T \,\|\, p_S) = \sum_{v=1}^{V} p_T(v)\log\frac{p_T(v)}{p_S(v)}
        $$

        它等于以 $p_T$ 为目标的交叉熵减去老师的熵，后者和学生无关。Hinton 等（1503.02531 §2）就把它叫作「和软目标的交叉熵」，再和数据里真实 token 的交叉熵加权平均，说真实标签那一项的权重低得多时效果一般最好；Gemma 2（2408.00118 §3.2）写的是 $\sum_x -P_T(x \mid x_c)\log P_S(x \mid x_c)$，没有提温度和真实标签的那一项。
      - **温度。** 两边的 logits 都除以 $\tau$ 再 softmax，$\tau > 1$ 时分布变平，老师给小概率 token 的差别放大。蒸馏项对学生 logit 的梯度是 $(p_S^{\tau} - p_T^{\tau})/\tau$（1503.02531 的式 2），Hinton 等说软目标的梯度量级按 $1/\tau^2$ 变化（高温极限下是式 4 的 $1/(N\tau^2)$），同时用软、硬两种目标时要乘 $\tau^2$，换温度时两项的相对贡献才大致不变（§2）。数据上的交叉熵用 $\tau = 1$。Busbridge 等（2502.08606）在 $\tau$ 从 0.5 到 10 之间比较，各个规模上都是 $\tau = 1$ 最好（附录 G.2），主实验只用蒸馏项（附录 G.1 说蒸馏项的权重大于 0.5 时学生的 loss 基本不变，只有老师特别弱时才该多给数据上的交叉熵）。
      - **方向。** 前向 KL 在老师给了概率的地方都要学生给概率，学生学到的是覆盖老师的分布；反向 KL $\mathrm{KL}(p_S \,\|\, p_T)$ 让学生集中在老师的高概率处。Busbridge 等在 1.82B 的老师、546M 的学生上比较，学生在数据上的交叉熵前向 KL 是 2.42、反向是 2.70，他们建议用前向（附录 G.5）。
      - **和 SFT 阶段的蒸馏不同。** 预训练蒸馏在固定的语料上逐 token 对齐整个分布，文本不是老师写的。R1 的小模型是在老师生成的约 80 万条回答上做 SFT，每个位置只有老师采出的一个 token，学到的是老师的回答；学生先自己生成、再在自己的样本上向老师的分布靠拢的是 on-policy 蒸馏，Qwen3 的小模型两种都用，见「R1 式 RL：推理模型是怎么训出来的」那一页。Gemma 2 的后训练也在学生自己的分布上蒸馏（2408.00118 §4）。RL 里 KL 怎样估计、放在哪里，见「KL 估计器（k1/k2/k3）与 KL 放在哪里」那一页。
      - **还会改变学生记住什么。** Borkar 等（2601.15394）在微调的设定里研究（`Pythia 12B` 微调后当老师、`Pythia 1.4B` 当学生，前向 KL），摘要说蒸馏出的模型记住的训练数据不到标准微调的一半；有些样本天生容易记，蒸馏中的记忆 95% 以上来自它们。摘要还说软、硬两种蒸馏的总记忆率相近，但硬蒸馏继承的老师特有的记忆样本是软蒸馏的 2.7 倍。这是微调的结果，预训练的设定只在附录 A.7 做了一个小实验。

      **追问：同一个蒸馏目标，放在 mid-training（预训练主体和后训练之间的一段）里还好用吗？** 2026 年的 2609.01532（12 位作者，只看了摘要）：摘要说，用后训练过的老师做前向 KL 蒸馏，在预训练里相对下一个 token 预测同时改善推理和事实记忆，在 mid-training 里却拖慢事实记忆的获得，推理照样变好。摘要的解释是老师在程序性的数据上比在知识密集的数据上更自信，学生又较早学会低熵的事实知识。摘要说，它提出的 Switch Distillation 只在老师自信的 token 上蒸馏（用老师预测的熵做路由），其余的 token 退回交叉熵；推理成绩是下一个 token 预测的 1.61 到 1.71 倍，知识和常识是 1.13 到 1.19 倍，事实记忆保留下一个 token 预测的 96.7% 到 96.8%；后训练之后推理和知识、常识仍是 1.25 到 1.32 倍和 1.13 到 1.20 倍。摘要没写模型大小、token 数和基准。
  - id: ptdistill-compare
    type: 对比
    q: 对照本页「图示」一节，one-hot、完整的老师分布、只留前 $K$ 个再归一化、前 $K$ 个加一个「其余」桶，这四种训练目标要存什么、梯度往哪推、老师要不要在线？为什么软目标比 one-hot 有用？
    a: |
      - **one-hot。** 只认数据里的那个 token，不用老师，也不用另存什么。梯度是 $p_S - e_y$，所有别的 token 都被往下压，压多少只看学生自己的概率。一个位置的 one-hot 是从真实的条件分布里采出的一个样本，它对「哪些 token 也说得通」什么都不说。
      - **完整的老师分布。** 每个位置给出 $V$ 个概率，梯度是 $p_S - p_T$，每个 token 都朝老师给它的概率走。要么训练时在线跑老师的前向，要么事先把整个词表的概率存下来；25 万词表、每个概率 2 字节就是每个 token 500 KB。
      - **前 $K$ 个再归一化。** 离线跑一遍老师，每个位置只存前 $K$ 个 token 的下标和概率，再除以它们的和 $S$。前 $K$ 个以外的 token 目标是 0，梯度就是 $p_S$，学生的尾部被一直往 0 压，前 $K$ 个被往上推，学生会比老师更尖。学生已经等于老师时梯度还不是 0。
      - **前 $K$ 个加「其余」桶。** 前 $K$ 个照抄，剩下的 $r_T = 1 - S$ 合成一项，和学生在前 $K$ 个以外的总概率 $r_S$ 比。尾部 token 的梯度是 $p_S(1 - r_T/r_S)$，按学生自己的比例分，尾部的总量和老师一样时就停；存储和归一化一样，桶的概率由 1 减出来。这是本页的写法，下面引的几篇论文都是重新归一化。
      - **为什么软目标有用。** 每个位置给出的不是一个采样，而是整个分布，信息多，没有采样的噪声，相当于告诉学生哪些「错」的 token 也差不多对。Gemma 2（2408.00118 §5）的表 6：2B 的模型在 500B token 上（论文说这是 2B 的算力最优 token 数的 10 倍；按这个算，正式训的 2T 约是 40 倍，§1 说的是 50 倍以上）从头训的 3 个基准平均 60.3，从 7B 的老师蒸馏是 67.7（论文没写是哪 3 个基准）；表 7 里老师固定为 7B，200M、400M、1B 的学生的验证困惑度从 23、19、17 降到 21、17、15，论文说收益随模型变大「保持」。
      - **在图上看。** 四个面板是同一个位置（上文「今天天气很」，数据里下一个是「热」，老师给它 0.25）。「要存的概率」一行是 0、10、3、3 个；学生等于老师时梯度各分量的绝对值之和是 1.5、0、0.46、0。0.46 就是 $2(1 - S)$，$S = 0.77$ 是老师前 3 个的概率之和：前 3 个被往上推了 0.23，尾部被往下压了 0.23。

      **追问：老师的 logits 从哪来、什么时候算？** 在线蒸馏每一步都要跑老师的前向，显存里同时放着老师和学生；离线蒸馏事先跑一遍、存下来，可以给多个学生复用。Peng 等（2410.16215 §3.5）比较过另一种「在线」：老师自己预训练时顺手存下的 logits。用这种 logits 的三次训练里两次比只用语言模型损失的基线还差（相对值 −20.9%、−3.9%），重新调了混合系数的那次只高 0.5%，不如用训好的老师离线算的 logits。
  - id: ptdistill-teacher
    type: 开放
    q: 蒸馏的老师越大越好吗？什么时候值得为了蒸馏专门训一个老师？
    a: |
      - **不一定越好。** Busbridge 等（2502.08606 v2，ICML 2025）在 C4 上训了 143M 到 12.6B 参数的学生和老师，数据从几十亿到 512B token（§1、§4.1）。学生的 loss 只通过老师的交叉熵 $\mathcal L_T$ 依赖老师的大小和数据量；$\mathcal L_T$ 降低一般让学生更好，但老师太强时学生反而变差，这叫 capacity gap（§4.3）。他们说这是学习能力（假设空间和优化能力）上的差距，大小只是其中一种情形（§1）。
      - **什么时候蒸馏划算。** v2 的摘要说，老师已经有了、或者要蒸馏很多个学生时，在一个随学生大小可预测地变化的算力以内，蒸馏好于监督训练；只蒸馏一个学生、老师也要训时，一般直接监督训练更好。§1 还说，数据或算力都足够时蒸馏得不到比监督训练更低的交叉熵；蒸馏更省，要求学生用的算力或 token 不超过一个随学生大小变化的门槛（§5.1），并且老师已经存在、或者训老师不只为了这一次蒸馏（§5.3）。
      - **Peng 等的结果。** 2410.16215 的摘要说学生越大一般从预训练蒸馏里得益越多，老师越大不一定更好；§3.4 用 9B、32B 的老师蒸馏 330M 到 6.8B 的学生，说学生大约到老师的 10% 以上时蒸馏才有效，并把大老师不一定更好归到 capacity gap 上。
      - **弱老师也有用。** Lu 和 Liu（2605.23857）用 0.7B 到 8.0B 的模型（`Llama3` 的结构）、在 FineWeb-Edu 上训了 10B 到 300B token 的 24 个老师，学生主要是 1.7B、训 50B token。摘要说，语言模型损失和蒸馏损失混合得当时，又小又没训够的老师也能帮到更大的学生；把老师推得更强（更多参数或更多 token），收益会饱和甚至反转；蒸馏改善的更多是分布外和下游的表现，不是同分布上的拟合。§4.2 的例子：8.0B 的老师训 30B token 时，学生的下游准确率比不蒸馏的基线高 4.3%，老师训到 300B token 时只高 2.8%。
      - **剪枝加蒸馏。** 已经有大模型时，另一条路是先剪出小模型，再用大模型的 logits 把它训回来。Minitron（2407.14679）从 15B 的模型剪出 8B、4B，摘要说每个模型要的训练 token 最多只有从头训的 1/40，训练整个家族（15B、8B、4B）的算力降到原来的 1/1.8，`MMLU` 比从头训最多高 16%；它只用 logits 上的 KL 做损失、温度取 1（§4.3、附录 A.3）。Meta 介绍 Llama 3.2 的博客说，1B、3B 是从 `Llama 3.1 8B` 一次性做结构化剪枝得到的，预训练时把 `Llama 3.1 8B` 和 `Llama 3.1 70B` 的 logits 当作 token 级的目标，剪枝以后用蒸馏恢复性能；博客没写损失、温度和 token 数。
      - **怎么答。** 先问老师是不是已经有了、要蒸馏几个学生：已有的强模型摊到多个学生上，蒸馏几乎总是划算；只为一个学生训老师，一般不如把那份算力直接花在学生上。再看差距：学生太小，换一个小一点、或者训得少一点的老师可能更好，混一部分数据上的交叉熵也能缓解（Lu 和 Liu 的混合系数是在 0.2 到 1.0 之间搜的）。
  - id: ptdistill-topk
    type: 计算
    q: 词表 25 万、每个概率 2 字节，学生训 1T 个 token。离线存老师整个词表的概率要多少字节？只存前 64 个（下标 4 字节、概率 2 字节）呢？截断以后重新归一化和加一个「其余」桶，学生已经等于老师时梯度各是多少？
    a: |
      - **整个词表。** 下标就是位置，不用存，每个 token $250{,}000 \times 2 = 5\times10^{5}$ 字节，即 500 KB；1T 个 token 是 $5\times10^{17}$ 字节。
      - **前 64 个。** 每个 token $64 \times (4 + 2) = 384$ 字节，1T 个 token 是 $3.84\times10^{14}$ 字节，即 384 TB，是整个词表的 $384/500{,}000$，约 1/1300。Peng 等（2410.16215 §3.1）的设置：词表约 15 万，存 float32 的整个词表要约 5.86 万 TB，先按 top-p 0.95、再按 top-k 100 截断，100B token 存下来约 15 TB，是原来的 1/4000；他们比较 $k$ 时 $k = 50$ 最好（§3.2）。Busbridge 等（2502.08606 附录 G.4）的词表是 32168，float32 每个 token 约 129 KB，存整个 C4（约 2T token）约 26 万 TB。
      - **重新归一化。** 老师前 $K$ 个的概率之和是 $S$，目标 $\tilde q_i = p_T(i)/S$（前 $K$ 个），其余是 0。梯度 $p_S - \tilde q$：学生等于老师时，前 $K$ 个是 $p_T(i)(1 - 1/S) < 0$，尾部是 $p_T(j) > 0$，各分量的绝对值之和是 $(1 - S) + (1 - S) = 2(1 - S)$。本页的图里 $S = 0.77$，是 0.46。损失也不是 0，是 $-\log S$。
      - **「其余」桶。** 前 $K$ 个上梯度是 $p_S(i) - p_T(i)$，尾部是 $p_S(j)(1 - r_T/r_S)$，学生等于老师时 $r_S = r_T$，梯度全是 0。代价是尾部内部怎么分不受约束，学生的尾部只保持自己原来的比例。
      - **真实的损失有多大。** Busbridge 等只存前 128 个、重新归一化以后，学生的验证 loss 比完整蒸馏高 0.11 nats，top-p 0.9 高 0.13 nats；蒸馏项的权重取 0.7、其余 0.3 给数据上的交叉熵时，前 128 个的结果和完整蒸馏差在 0.01 nats 以内（附录 G.4 图 54，学生 198M 到 1.82B）。Minitron 把老师和学生的 logits 都截到前 $K$ 个，$K \le 100$ 时准确率明显下降，$K$ 再大就不降了，但也不比不截断好（2407.14679 附录 A.3）。

      **追问：离线存 top-$K$ 在工程上省下了什么？** 2026 年的 2608.03796（8 位作者，只看了摘要）：摘要说，一次性缓存老师的 top-$K$ logits、学生对着缓存训练（离线蒸馏），训练 loss 和在线蒸馏几乎一样，显存里不再放老师，每次迭代快约 29%，一张 H200 上吞吐最多高 41%，都是相对在线蒸馏；它的分块 KL 损失不把整个词表大小的 logits 张量展开，峰值显存随序列长度线性增长，单卡能训 4 倍长的上下文（32,768 个 token）。摘要没写 $K$ 的值，它的设定是把压缩过的模型用蒸馏训回来。
  - id: ptdistill-code
    type: 手撕
    q: 用 PyTorch 写带温度的蒸馏损失 `kd_loss`（和数据上的交叉熵按 $\lambda$ 混合），再写只存老师前 $k$ 个概率时的 `topk_kd_loss`（重新归一化和「其余」桶两种），以及存储的字节数 `topk_storage_bytes`。
    a: |
      ```python
      import torch
      import torch.nn.functional as F

      def kd_loss(student_logits, teacher_logits, tau=1.0, lam=1.0, targets=None):
          log_ps = F.log_softmax(student_logits / tau, dim=-1)
          log_pt = F.log_softmax(teacher_logits / tau, dim=-1)
          kl = (log_pt.exp() * (log_pt - log_ps)).sum(-1).mean()
          soft = tau**2 * kl  # 梯度量级不随 τ 变
          if lam == 1.0:
              return soft
          v = student_logits.shape[-1]
          ce = F.cross_entropy(student_logits.reshape(-1, v), targets.reshape(-1))
          return (1 - lam) * ce + lam * soft

      def topk_kd_loss(student_logits, topk_idx, topk_logprobs, mode):
          log_ps = F.log_softmax(student_logits, dim=-1)
          log_ps_k = log_ps.gather(-1, topk_idx)
          if mode == "renorm":
              log_q = topk_logprobs.log_softmax(-1)
              return (log_q.exp() * (log_q - log_ps_k)).sum(-1).mean()
          q = topk_logprobs.exp()
          kl = (q * (topk_logprobs - log_ps_k)).sum(-1)
          if topk_idx.shape[-1] < student_logits.shape[-1]:
              r_t = (1 - q.sum(-1)).clamp_min(0)
              tail = torch.ones_like(log_ps, dtype=torch.bool)
              tail = tail.scatter(-1, topk_idx, False)
              log_r_s = log_ps.masked_fill(~tail, float("-inf")).logsumexp(-1)
              kl = kl + torch.xlogy(r_t, r_t) - r_t * log_r_s
          return kl.mean()

      def topk_storage_bytes(tokens, k, idx_bytes=4, prob_bytes=2):
          return tokens * k * (idx_bytes + prob_bytes)
      ```

      - **温度要两边都除。** 只除老师的 logits，目标变平了，学生却还在 $\tau = 1$ 上比，最优解不再是 $p_S = p_T$。
      - **$\tau^2$。** 不乘的话，蒸馏项的梯度随 $\tau$ 变小，换温度就等于换了它和交叉熵的相对权重。
      - **方向。** `log_pt.exp() * (log_pt - log_ps)` 是 $p_T \log(p_T/p_S)$，对 $p_T$ 取期望；写成 $p_S \log(p_S/p_T)$ 就成了反向 KL，$\tau = 1$ 时梯度也不再是 $p_S - p_T$。
      - **桶的质量用老师的。** $r_T = 1 - \sum_{i \le k} p_T(i)$ 来自存下的老师的概率，$r_S$ 是学生在前 $k$ 个以外的概率之和，用 `logsumexp` 在 log 空间里算。$k$ 等于词表大小时没有尾部，两种写法都退化成完整的蒸馏，代码里跳过桶那一项，免得算 0 乘负无穷。
      - **怎么测。** 学生等于老师时 KL 是 0；$\tau = 1$ 时对学生 logits 的梯度等于 $(p_S - p_T)$ 除以位置数（和 autograd 对照）；$\lambda = 0$ 时等于交叉熵；$k$ 等于词表大小时两种 top-$k$ 都等于完整的蒸馏；学生等于老师时重新归一化的梯度不是 0、桶的梯度是 0。
related: [synthetic-data]
papers:
  - { title: "Distilling the Knowledge in a Neural Network", arxiv: "1503.02531", year: 2015 }
  - { title: "Compact Language Models via Pruning and Knowledge Distillation", arxiv: "2407.14679", year: 2024 }
  - { title: "Gemma 2: Improving Open Language Models at a Practical Size", arxiv: "2408.00118", year: 2024 }
  - { title: "Llama 3.2: Revolutionizing edge AI and vision with open, customizable models", url: "https://ai.meta.com/blog/llama-3-2-connect-2024-vision-edge-mobile-devices/", year: 2024 }
  - { title: "Pre-training Distillation for Large Language Models: A Design Space Exploration", arxiv: "2410.16215", year: 2024 }
  - { title: "Distillation Scaling Laws", arxiv: "2502.08606", year: 2025 }
  - { title: "Memorization Dynamics in Knowledge Distillation for Language Models", arxiv: "2601.15394", year: 2026 }
  - { title: "Strong Teacher Not Needed? On Distillation in LLM Pretraining", arxiv: "2605.23857", year: 2026 }
  - { title: "Efficient Knowledge Distillation for LLMs: Offline Top-K Logits and a Fused Chunked KL Loss", arxiv: "2608.03796", year: 2026 }
  - { title: "Knowledge Distillation During Mid-Training Favors Reasoning over Factual Recall", arxiv: "2609.01532", year: 2026 }
reviewed: false
updated: 2026-12-20
---

import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import Compare from '@/components/compare/Compare.astro';
import ComparePanel from '@/components/compare/ComparePanel.astro';
import KdTargetPanel from '@/components/viz/KdTargetPanel';

## 直觉

预训练的目标是下一个 token 的交叉熵：每个位置，数据里写的是哪个 token，就把哪个 token 的概率往上推。上文「今天天气很」后面数据里是「热」，可「好」「冷」「闷」也都说得通，one-hot 的目标对这些什么都不说，只是从真实的条件分布里采出了一个样本。一个已经训好的大模型（老师）能在每个位置给出整个词表上的概率，小模型（学生）去拟合这个分布，同样多的 token 里得到的信息多得多。

小模型常常要训远超算力最优的 token 数（见「超过 Chinchilla：推理成本、过训练与下游指标的预测」那一页），预训练蒸馏就是在这时把老师的分布当作更好的目标。Gemma 2 的 2B、9B 用蒸馏代替了下一个 token 预测，Llama 3.2 的 1B、3B 从剪过的模型出发、用 8B 和 70B 的 logits 当目标。

<mark>预训练蒸馏在固定的语料上，每个位置让学生的分布向老师的分布靠拢（前向的 KL 散度，即 Kullback–Leibler divergence），通常和数据上的交叉熵混合。整个词表的概率存不下，离线只存前 $K$ 个时，截断的方式决定学生的尾部被怎样训。老师越强不一定越好，蒸馏划算的前提是老师已经有了、或者要分给多个学生。</mark>

用老师生成的文本（而不是 logits）来训，是合成数据，见「预训练里的合成数据：改写、教科书与模型崩溃」那一页。SFT（监督微调）阶段在老师生成的回答上训小模型，见「R1 式 RL：推理模型是怎么训出来的」那一页；学生自己生成、再向老师靠拢的 on-policy 蒸馏，留给以后讲 SFT 的模块。

## 图示

<Compare
  label="同一个位置上的四种训练目标：one-hot 只认数据里的「热」，完整分布就是老师在 10 个 token 上的概率，top-K 归一化只留前 3 个再除以 0.77，top-K 加其余把前 3 个照抄、剩下的 0.23 合成一个桶"
  legend={[
    { tone: 'accent', label: '训练目标' },
    { tone: 'warn', label: '「其余」桶' },
  ]}
  legendNote="虚线框是老师的完整分布，四个面板一样"
  corner="目标"
  columns={[
    { label: '每个 token 存多少', hl: 'store' },
    { label: '损失有几项' },
    { label: '尾部的梯度', key: true },
    { label: '学生等于老师时', hl: 'grad' },
    { label: '老师' },
  ]}
  rows={[
    { name: 'one-hot', cells: ['0（就是数据）', '1', '$p_S$', '1.5', '不用'] },
    { name: '完整分布', cells: ['500 KB', '$V$', '$p_S - p_T$', '0', '在线跑或存全表'] },
    { name: 'top-K 归一化', cells: ['384 B', '$K$', '$p_S$', '0.46', '离线跑一遍'] },
    { name: 'top-K 加其余', cells: ['384 B', '$K + 1$', '$p_S(1 - r_T/r_S)$', '0', '离线跑一遍'] },
  ]}
>
  <ComparePanel name="one-hot" note="数据里下一个是「热」">
    <KdTargetPanel kind="hard" />
  </ComparePanel>
  <ComparePanel name="完整分布" note="老师在 10 个 token 上的概率">
    <KdTargetPanel kind="soft" />
  </ComparePanel>
  <ComparePanel name="top-K 归一化" note="只留前 3 个，再除以它们的和 0.77">
    <KdTargetPanel kind="renorm" />
  </ComparePanel>
  <ComparePanel name="top-K 加其余" note="前 3 个照抄，剩下的 0.23 合成一个桶">
    <KdTargetPanel kind="rest" />
  </ComparePanel>
  <Fragment slot="caption">

电脑上把鼠标移到一个面板的条上（手机上点一下），「手撕」里算这种目标的一行一起高亮（one-hot 是交叉熵，完整分布是 KL，top-K 归一化是除以前 $K$ 个之和的一行，top-K 加其余是桶的质量）；移到「要存的概率」一行上，四个面板的这一行、维度表的「每个 token 存多少」一列和「手撕」里算存储的一行一起高亮；移到「学生等于老师时的梯度」一行上，四个面板的这一行和维度表的「学生等于老师时」一列一起高亮。

示意：老师在 10 个 token 上的概率是编的，面板里只留前 $K = 3$ 个。「尾部」指前 $K$ 个以外的 token，one-hot 和完整分布两行指数据里那个 token 以外的。「学生等于老师时」一列是学生的分布已经等于老师时，梯度各分量的绝对值之和，按本页的玩具算。维度表的存储按 25 万词表、$K = 64$、4 字节的下标加 2 字节的概率算；「其余」桶的概率由 1 减去存下的概率得到，不另存。$r_T$、$r_S$ 是老师、学生在前 $K$ 个以外的总概率。

  </Fragment>
</Compare>

## 推导

**记号。** 词表有 $V$ 个 token。一个位置上老师和学生的 logits 是 $z_T$、$z_S$，分布 $p_T = \mathrm{softmax}(z_T)$、$p_S = \mathrm{softmax}(z_S)$；带温度 $\tau$ 时 $p^{\tau} = \mathrm{softmax}(z/\tau)$。数据里的下一个 token 是 $y$，$e_y$ 是它的 one-hot 向量。$\lambda$ 是蒸馏项的混合系数，$\ell$ 是一个位置上的损失。离线只存老师前 $K$ 个 token 时，它们的概率之和是 $S$，$r_T = 1 - S$ 和 $r_S$ 是老师、学生在前 $K$ 个以外的总概率。

**损失和梯度。** 一个位置上：

$$
\begin{aligned}
\ell &= (1 - \lambda)\,\bigl(-\log p_S(y)\bigr) \\
&\quad + \lambda\,\tau^2\,\mathrm{KL}\bigl(p_T^{\tau} \,\|\, p_S^{\tau}\bigr)
\end{aligned}
$$

$\mathrm{KL}(p_T^{\tau} \,\|\, p_S^{\tau}) = \sum_v p_T^{\tau}(v)\log p_T^{\tau}(v) - \sum_v p_T^{\tau}(v)\log p_S^{\tau}(v)$，前一项和学生无关。$\log p_S^{\tau}(v) = z_{S,v}/\tau - \log\sum_u e^{z_{S,u}/\tau}$，对 $z_{S,j}$ 求导：

$$
\frac{\partial\,\mathrm{KL}}{\partial z_{S,j}} = \frac{1}{\tau}\bigl(p_S^{\tau}(j) - p_T^{\tau}(j)\bigr)
$$

乘上 $\tau^2$ 是 $\tau\,(p_S^{\tau} - p_T^{\tau})$。$\tau$ 很大时 $p^{\tau} \approx (1 + z/\tau)/V$，差值本身又带一个 $1/\tau$，不乘 $\tau^2$ 的梯度按 $1/\tau^2$ 变小（1503.02531 §2.1 的式 3、式 4，logits 各自减去均值时）。$\tau = 1$ 时蒸馏项的梯度是 $p_S - p_T$，交叉熵的是 $p_S - e_y$，混合后是 $p_S - \bigl((1 - \lambda)e_y + \lambda p_T\bigr)$，相当于目标换成 one-hot 和老师分布的加权平均。

**只存前 $K$ 个：重新归一化。** 目标是 $\tilde q_i = p_T(i)/S$（$i$ 在前 $K$ 个里），其余是 0。损失 $\sum_{i} \tilde q_i \log(\tilde q_i/p_S(i))$，梯度 $p_S - \tilde q$。前 $K$ 个以外的 token 梯度是 $p_S(j)$，只要学生给尾部留了概率，就一直被往下压；最优解是 $p_S = \tilde q$，比老师尖。Busbridge 等（2502.08606 附录 G.4 的式 55）和 Peng 等（2410.16215 的式 4）都这样重新归一化老师的分布。

**只存前 $K$ 个：「其余」桶。** 把前 $K$ 个以外合成一个类别，在 $K + 1$ 个类别上算 KL：

$$
\ell = \sum_{i \le K} p_T(i)\log\frac{p_T(i)}{p_S(i)} + r_T\log\frac{r_T}{r_S}
$$

前 $K$ 个里 $\partial \ell/\partial z_{S,i} = p_S(i) - p_T(i)$。尾部的 $j$ 从两处进入损失：前 $K$ 项里 softmax 的分母，导数是 $S\,p_S(j)$；桶那一项里的 $r_S$（学生在前 $K$ 个以外的概率之和），$\partial r_S/\partial z_{S,j} = p_S(j)(1 - r_S)$，导数是 $-r_T(1 - r_S)\,p_S(j)/r_S$。两项相加、用上 $S + r_T = 1$，

$$
\frac{\partial \ell}{\partial z_{S,j}} = p_S(j)\Bigl(1 - \frac{r_T}{r_S}\Bigr)
$$

学生的尾部质量多于老师时往下压，少于老师时往上推，按每个尾部 token 自己的概率分，等于老师时停。它只约束尾部的总量，不约束尾部内部怎么分。这是本页的写法；本页引的论文都用重新归一化，Busbridge 等改用混入数据上的交叉熵来弥补截断的损失。

**存储。** 每个 token 存 $K$ 个下标和 $K$ 个概率，$K(b_{\text{idx}} + b_{\text{prob}})$ 字节；存整个词表时下标就是位置，$V b_{\text{prob}}$ 字节。$V = 250{,}000$、$b_{\text{prob}} = 2$ 时是 500 KB，$K = 64$、$b_{\text{idx}} = 4$ 时是 384 字节，是它的 1/1300 左右。

<Callout type="ask">
截断以后的分布还要不要乘温度？Peng 等先截断、再在 $\tau = 1$ 下重新归一化（§3.1），他们比较温度时 $\tau \le 2$ 的提升相近，$\tau \ge 5$ 时提升有限（§3.2 表 2）；Busbridge 等的各个规模上都是 $\tau = 1$ 最好。
</Callout>

## 手撕

CPU 上的 PyTorch：`kd_loss` 是带温度的前向 KL，乘 $\tau^2$，再和数据上的交叉熵按 $\lambda$ 混合；`teacher_topk` 离线取老师前 $k$ 个的下标和 log 概率；`topk_kd_loss` 有重新归一化和「其余」桶两种；`topk_storage_bytes` 算存储。图里的梯度和 `figure_readouts` 用 autograd 求出的一样。

<AnnotatedCode src="pretraining/pretraining_distillation.py" region="main" />
````

数字的出处都写在句子里：Hinton 等用 §2、§2.1 和式 2 到式 4，Gemma 2 用 §1、§3.2、§4、§5 和表 6、表 7，Minitron 用摘要、§4.3 和附录 A.3，Llama 3.2 用 Meta 的博客（博客没写损失、温度和 token 数，页面照说），Peng 等用摘要、§3.1、§3.2 和表 2、§3.4、§3.5、§4.2，Busbridge 等用 v2 的 §1、§4.1、§4.3、§5.1、§5.3，Borkar 等（2601.15394）用摘要。2026 年 6 月以后的两篇（2608.03796、2609.01532）只出现在「追问」的答案里，写作「2026 年的 …（N 位作者，只看了摘要）」和「同年的 …」。KL 第一次在正文里出现时写了全称（Kullback–Leibler divergence），SFT 写了「监督微调」。维度表的四行和四个面板同名，「每个 token 存多少」和「学生等于老师时」两列分别挂 `store` 和 `grad`。图注写明「示意」。本页的 $\tau$ 是蒸馏的温度，$\lambda$ 是蒸馏项的权重（交叉熵的权重是 $1 - \lambda$）；Task 4 的页面在它的记号一段写明那里的 $\lambda$ 不是这个。

- [ ] **Step 9: synthetic-data 指过来，README**

`src/content/topics/pretraining/synthetic-data.mdx`，「直觉」最后一段的纯文字指向改成标题（11b 页面，执行前要复核）：

原文：

```markdown
用老师的 logits 而不是老师生成的文本训小模型，留给本模块后面讲预训练蒸馏的那一页。
```

改成：

```markdown
用老师的 logits 而不是老师生成的文本训小模型，见「预训练蒸馏：用老师的 logits 训小模型」那一页。
```

`src/content/topics/pretraining/synthetic-data.mdx`，`related` 加上本页（11b 页面，执行前要复核）：

原文：

```yaml
related: [data-curation, data-constrained-scaling, env-scaling]
```

改成：

```yaml
related: [data-curation, data-constrained-scaling, env-scaling, pretraining-distillation]
```

`tests/e2e/synthetic-data.spec.ts`，它的 `related` 多了本页（11b 的 spec，执行前要复核）：

原文：

```ts
  expect(related).toEqual(['data-curation', 'data-constrained-scaling', 'env-scaling']);
```

改成：

```ts
  expect(related).toEqual(['data-curation', 'data-constrained-scaling', 'env-scaling', 'pretraining-distillation']);
```

`README.md`，「联动高亮」一条里各页用到的 key，在 mlp-backprop 那一段前面插入（接在 11b 的 synthetic-data 后面，11b 页面，执行前要复核）：

原文：

```markdown
；mlp-backprop 的计算图节点 `z1`
```

改成：

```markdown
；pretraining-distillation 的 `hard`、`soft`、`renorm`、`rest`、`store`、`grad`（四个面板各自的主色条，各对 `pretraining_distillation.py` 里交叉熵、KL、重新归一化和桶的质量那一行；四个面板的「要存的概率」一行、维度表「每个 token 存多少」一列和 `topk_storage_bytes` 的 return；四个面板的「学生等于老师时的梯度」一行和维度表「学生等于老师时」一列）；mlp-backprop 的计算图节点 `z1`
```

`README.md`，「手撕代码」一节的解法清单，在 `coding/mlp_backprop.py` 前面插入（接在 11b 的 `pretraining/synthetic_data.py` 后面，11b 页面，执行前要复核）：

原文：

```markdown
、`coding/mlp_backprop.py`（NumPy，测试里有中心差分的梯度检查）
```

改成：

```markdown
、`pretraining/pretraining_distillation.py`（PyTorch CPU；带温度的前向 KL 蒸馏损失乘 τ² 再和数据上的交叉熵按 λ 混合，离线取老师前 k 个的下标和 log 概率，只存前 k 个时重新归一化和加一个「其余」桶两种损失，以及存储的字节数。测试核对 KL 的方向、τ = 1 时对学生 logit 的梯度是 p_S − p_T 除以位置数、两边都除以 τ 并乘 τ² 以后梯度是 τ(p_S^τ − p_T^τ)、λ = 0 时是交叉熵且不随 τ 变、三维的 logit、k 等于词表大小时两种都等于完整的蒸馏、重新归一化以后学生等于老师时尾部的梯度是 p_T、桶的尾部梯度是 p_S(1 − r_T/r_S) 且学生等于老师时为 0、不认识的写法报错、存储的字节数和每个参数，以及本页图里的读数 1.5、0、0.46、0 和 0.77、0.23）、`coding/mlp_backprop.py`（NumPy，测试里有中心差分的梯度检查）
```

- [ ] **Step 10: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/pretraining-distillation.spec.ts tests/e2e/synthetic-data.spec.ts`
Expected：`107 page(s) built`（多了本页）；`26 passed`（本页 7 × 2，synthetic-data 6 × 2）。

E2E 也要抓得住典型的错误。每次只做一处修改，`npm run build` 后跑 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/pretraining-distillation.spec.ts`，看到失败后恢复（先 `cp` 到 `.superpowers/sdd/11c-logs/bak/`，看完 `cp` 回来，再 `cmp`）；最后一条改完恢复以后再 `npm run build` 一次：

- `    { label: '每个 token 存多少', hl: 'store' },` 改成 `    { label: '每个 token 存多少', hl: 'grad' },`（`src/content/topics/pretraining/pretraining-distillation.mdx`，存储一列挂错了 key）：`4 failed`
- `    { label: '学生等于老师时', hl: 'grad' },` 改成 `    { label: '学生等于老师时' },`（`src/content/topics/pretraining/pretraining-distillation.mdx`，梯度一列不联动）：`2 failed`
- `    { name: 'one-hot', cells: ['0（就是数据）', '1', '$p_S$', '1.5', '不用'] },` 改成 `    { name: 'one-hot', cells: ['0（就是数据）', '1', '$p_S$', '0', '不用'] },`（`src/content/topics/pretraining/pretraining-distillation.mdx`，维度表和面板的读数对不上）：`2 failed`
- `    { name: 'top-K 归一化', cells: ['384 B',` 改成 `    { name: 'top-K 归一化', cells: ['500 KB',`（`src/content/topics/pretraining/pretraining-distillation.mdx`，归一化那一行的存储写成整个词表）：`2 failed`
- `    <KdTargetPanel kind="renorm" />` 改成 `    <KdTargetPanel kind="rest" />`（`src/content/topics/pretraining/pretraining-distillation.mdx`，第三个面板放错了目标）：`10 failed`
- `  <ComparePanel name="top-K 归一化" note=` 改成 `  <ComparePanel name="top-K 截断" note=`（`src/content/topics/pretraining/pretraining-distillation.mdx`，面板名和维度表的行名不一样）：`4 failed`
- `用老师生成的文本（而不是 logits）来训，是合成数据，见「预训练里的合成数据：改写、教科书与模型崩溃」那一页。` 改成 ``（`src/content/topics/pretraining/pretraining-distillation.mdx`，少了指向 synthetic-data 的一句）：`2 failed`
- `见「预训练蒸馏：用老师的 logits 训小模型」那一页。` 改成 `留给本模块后面讲预训练蒸馏的那一页。`（`src/content/topics/pretraining/synthetic-data.mdx`，synthetic-data 还是纯文字的指向）：`2 failed`
- `    kl = (log_pt.exp() * (log_pt - log_ps)).sum(-1).mean()  # @hl:soft` 改成 `    kl = (log_pt.exp() * (log_pt - log_ps)).sum(-1).mean()`（`solutions/pretraining/pretraining_distillation.py`，KL 那一行没挂 key）：`6 failed`
- `    return tokens * k * (idx_bytes + prob_bytes)  # @hl:store` 改成 `    return tokens * k * (idx_bytes + prob_bytes)  # @hl:grad`（`solutions/pretraining/pretraining_distillation.py`，存储那一行挂成了梯度）：`4 failed`
- `.kdp__target .kdp__rest { fill: var(--warn); }` 改成 `.kdp__target .kdp__rest { fill: var(--warn-text); }`（`src/styles/viz.css`，桶用了警示色的字色）：`2 failed`
- `.kdp__teacher rect { fill: none; stroke: var(--text-2);` 改成 `.kdp__teacher rect { fill: none; stroke: var(--viz-muted);`（`src/styles/viz.css`，虚线框换成灰色）：`2 failed`
- `.viz-svg .kdp__teacher rect { pointer-events: none; }` 改成 `.viz-svg .kdp__teacher rect { }`（`src/styles/viz.css`，虚线框接指针）：`2 failed`
- `.viz-svg .kdp__tick, .viz-svg .kdp__tok { font-family: var(--font-sans); pointer-events: none; }` 改成 `.viz-svg .kdp__tick, .viz-svg .kdp__tok { font-family: var(--font-sans); }`（`src/styles/viz.css`，字接指针）：`2 failed`
- `.cmp:has(.kdp) .cmp__panels { grid-auto-flow: row; grid-template-columns: repeat(2,` 改成 `.cmp:has(.kdp) .cmp__panels { grid-auto-flow: row; grid-template-columns: repeat(4,`（`src/styles/viz.css`，电脑上一行四个）：`1 failed`
- `  .cmp:has(.kdp) .cmp__panels { grid-template-columns: minmax(0, 1fr); }` 改成 `  .cmp:has(.kdp) .cmp__panels { grid-template-columns: repeat(2, minmax(0, 1fr)); }`（`src/styles/viz.css`，手机上还是两列）：`1 failed`
- `.cmp:has(.kdp) .cmp__arrow { display: none; }` 改成 `.cmp:has(.kdp) .cmp__arrow { }`（`src/styles/viz.css`，面板之间的箭头没藏）：`1 failed`
- `.kdp__read b { color: var(--accent); }` 改成 `.kdp__read b { color: var(--text); }`（`src/styles/viz.css`，读数不是主色）：`2 failed`

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  127 passed (127)`、`Tests  1136 passed (1136)`（和 Task 1 一样，本任务没有单元测试）；pytest `989 passed`；`107 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（在仓库根目录跑；没有这个 venv 就跳过）
Expected：`989 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test`
Expected：0 failed，`1493 passed`、`11 skipped`（本页的 spec 7 × 2 个，`samples.spec.ts` 按知识点数多 2 个；synthetic-data 的 spec 只改断言）。跑完 `lsof -nP -iTCP:4397 -sTCP:LISTEN` 没有输出。演练时 `maxent-rl` 的一条在 `page.goto` 上超时（机器负载 100 以上），单独重跑那个 spec `16 passed`。

Run: `command grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 149、对比 90、计算 80、开放 95、手撕 73，共 487 题。首页「预训练」的卡片是「8 个知识点 · 44 题」，「手撕代码」是「85 个知识点 · 78 题」，其他模块不变。

Run: `command grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少" src/content/topics/pretraining/pretraining-distillation.mdx src/content/topics/pretraining/synthetic-data.mdx solutions/pretraining/pretraining_distillation.py solutions/pretraining/test_pretraining_distillation.py`
Expected：没有输出。

本页按 id 引用的论文都在 `papers` 里、`papers` 里的 arXiv 条目按 id 排好序，2026 年 6 月以后的 id 只出现在答案里：

```bash
f=src/content/topics/pretraining/pretraining-distillation.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
```

Expected：`pretraining-distillation.mdx [] [] True` 和 `[]`。没有 arXiv 号的 Llama 3.2 博客用 `url`，`papers` 整体按年份排。

每句话最多一个全角冒号（本页和 synthetic-data 都查，synthetic-data 改的那一句引了本页带冒号的标题）：

```bash
for f in src/content/topics/pretraining/pretraining-distillation.mdx src/content/topics/pretraining/synthetic-data.mdx; do python3 -c 'import re,sys; s=sys.stdin.read(); s=re.sub(r"\$\$[\s\S]*?\$\$"," ",s); s=re.sub(r"\$[^$\n]*\$","X",s); s=re.sub(r"`[^`\n]*`","C",s); [print(t.strip()[:120]) for l in s.split("\n") for t in re.split(r"(?<=[。！？])",l) if t.count("：")>1]' < "$f"; done
```

Expected：没有输出。

- [ ] **Step 12: 量表格、公式和代码块**

起预览：`npx astro preview --port 4397 --host 127.0.0.1`（后台跑，记下 PID）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4397/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs pretraining/pretraining-distillation/; done`
Expected：两种配色一样，`tables=[{"cw":760,"nat":647,"slack":113}] displays=5 cut=0 minDisplaySlack=424 pageOverflow=0`，390 下 `pageOverflow=0 scrollingDisplays=0`。维度表在 1280 下余 113px（要求至少 30px）。

Run: `ORIGIN=http://127.0.0.1:4397/ node .superpowers/sdd/tools/pre-scroll.mjs pretraining/pretraining-distillation/`
Expected：1280 下 `scrollingPre=[] scrollingAc=[]`；390 下 `scrollingPre=[{"i":0,"over":308}] scrollingAc=[{"i":0,"over":294}]`（手撕答案里的代码块和手撕代码在自己的框里横向滚动）。

Run: `node .superpowers/sdd/11c-logs/slack390.mjs pretraining/pretraining-distillation/`（390、展开全部答案，量每个公式右边还剩多少）
Expected：`displays=5 min390=14`，没有 `LOW` 行。规划时第一版「推导」里的 $\ell$ 写成一行，390 下溢出 17px，改成了 `aligned` 两行。

Run: `node .superpowers/sdd/11c-logs/svgfit.mjs .kdp pretraining/pretraining-distillation/`（1280 和 390 下图里的字不出画板、两两不压住）
Expected：`[1280] … texts=53 pageOverflow=0 svgWidth=345`（四个面板各 345）和 `[390] … texts=53 pageOverflow=0 svgWidth=314`，没有别的行。

量完按 PID 停掉预览，`lsof -nP -iTCP:4397 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 人工看一遍**

1280 和 390、亮色和暗色各看一遍，再悬停：电脑上四个面板两行两列，没有箭头；每个面板里是老师的虚线框（四个面板一样）和主色的目标，one-hot 只有「热」一根到顶，完整分布和虚线框重合，top-K 归一化三根比虚线框高，top-K 加其余在第 11 格多一根警示色的「其余」。读数是 0、10、3、3 个概率和 1.5、0、0.46、0。悬停一个面板的条，代码里那一行亮；悬停「要存的概率」，四个面板、维度表那一列和 `topk_storage_bytes` 的 return 一起亮。手机上四个面板排成一列，页面不横向滚动。首页「预训练」的卡片是「8 个知识点 · 44 题」，模块页列出本页（第 8 个）。synthetic-data 页「直觉」最后一段的标题能点到本页。

- [ ] **Step 14: 提交**

```bash
command find solutions -name __pycache__ -prune -exec rm -rf {} +
git add solutions/pretraining/pretraining_distillation.py solutions/pretraining/test_pretraining_distillation.py src/content/topics/pretraining/pretraining-distillation.mdx tests/e2e/pretraining-distillation.spec.ts src/content/topics/pretraining/synthetic-data.mdx tests/e2e/synthetic-data.spec.ts README.md
git commit -m "feat: pretraining-distillation topic, the eighth page of the pretraining module, with the loss (Hinton et al.'s forward KL from the teacher to the student at temperature tau, times tau squared so the gradient keeps its scale, mixed with the cross-entropy on the data by lambda), what the gains are measured against (Gemma 2's 2B and 9B trained on 2T and 8T tokens with distillation in place of next-token prediction and the 2B at 500B tokens going from 60.3 to 67.7 against training from scratch in table 6, Llama 3.2's 1B and 3B pruned from 8B with the 8B and 70B logits as targets, Minitron's 1/40 of the tokens and 1/1.8 of the compute, Peng et al.'s gains of 4.3% and 2.8% over the baseline without distillation and their 15 TB for 100B tokens after top-p 0.95 and top-k 100, Busbridge et al.'s distillation scaling law, where the student depends on the teacher only through its cross-entropy and distillation pays only below a compute threshold or when the teacher already exists), the capacity gap, the top-K storage, 384 B a token for the top 64 against 500 KB for a 250,000-token vocabulary, the two ways to use the stored top K, renormalised, whose tail gradient is p_S and stays at 0.46 when the student equals the teacher, or with the leftover mass in a bucket, whose tail gradient p_S(1 - r_T/r_S) vanishes there, and window papers only in follow-ups; a Compare of the four targets with the KdTargetPanel figures and a table of storage, loss terms, tail gradient and the gradient at the teacher; in CPU PyTorch kd_loss, teacher_topk, topk_kd_loss with renorm and bucket, and the storage in bytes, tested on both Pythons with autograd against the hand-written gradients, every parameter used and the figure's readouts 1.5, 0, 0.46 and 0, and E2E; synthetic-data points here and lists it as related"
```

---

### Task 3: mtp-objective 的 Stepper（`MtpStepper`）

**推荐模型：** standard（五步都是一条 6 个 token 的序列上数格子；测试锁的数和 Task 4 的 Python 一致）

**Files:**
- Create: `src/lib/mtp-objective.ts`、`src/components/viz/MtpStepper.tsx`、`tests/unit/mtp-objective.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `mtx__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`Stepper`（`label`、`steps`、`children(step)`）、`Board`。
- Produces：
  - `src/lib/mtp-objective.ts`：`MTP_T`（6）、`MTP_N`（3）、`MTP_DEPTH`（1）、`MTP_LAMBDAS`（`[{ lam: 0.3, tokens: '前 10T token' }, { lam: 0.1, tokens: '后 4.8T token' }]`）、`mtpTok(i)`（`x₁` … `x₉`）、`mtpTargets(n, t = 6)`（$n$ 行 $t$ 列，头 $i$ 在位置 $p$ 的目标是 $p + i$，越过末尾是 `null`；要求 $1 \le n < t$）、`mtpCount(rows)`、`MtpSeqCell`（`{ embed, target }`）、`mtpSeq(depth, t = 6)`（第 $k$ 个模块在位置 $p$ 拼上 $x_{p+k}$ 的嵌入、预测 $x_{p+k+1}$）、`mtpParallelWeights(n)`（全是 1）、`mtpSeqWeights(depth, lam)`（`[1, lam/depth, …]`；`lam` 是负数、`NaN` 或 `Infinity` 时抛错）、`mtpPeak(n, oneAtATime)`（`{ logits, trunk: 1 }`）、`mtpFmt(x)`（两位小数，去掉末尾的 0）、`MTX`、`mtxX(p)`、`mtxY(row)`（第 0 到 3 行）、`MTX_BAR`（240）、`mtxBar(w)`。
  - `src/components/viz/MtpStepper.tsx`：默认导出 `MtpStepper`（页面里用 `client:visible`）；具名导出 `MTP_STEPS`（五步的标题和图注）和 `MtpFigure({ step })`。`div.mtx[data-step]` 里：前三步的输入行 `g.mtx__inrow`（6 个 `rect.mtx__in` 和 `text.mtx__v`）；目标行 `g.mtx__row[data-row]`，行名 `text.mtx__name`，`g.mtx__targets[data-hl="target"]` 里是有目标的 `rect.mtx__cell`，越过末尾的位置画 `rect.mtx__none`（虚线框）；第 2 步的 `g.mtx__sharedbox[data-hl="shared"]`（`rect.mtx__shared`）；第 3 步的 `g.mtx__embeds[data-hl="embed"]`（`rect.mtx__emb`）；第 4 步两组 `g.mtx__group`，标题 `text.mtx__head`，条 `rect.mtx__bar[data-hl="weight"]`；第 5 步两行 `g.mtx__mem[data-logits]`，`rect.mtx__logits[data-hl="head"]` 和 `rect.mtx__trunk[data-hl="trunk"]`；读数 `p.mtx__row-read[data-hl]`，数字在 `b[data-v]` 里（`targets`、`shared`、`embed`、`weight`、`head`、`trunk`）。
  - 联动 key：`target`、`shared`、`embed`、`weight`、`head`、`trunk`。Task 4 的 `mtp_objective.py` 用同样的六个 key（`mtp_targets` 里错位的一行、`head_logits` 的 return、`sequential_loss` 里取嵌入的一行和 return、一个头一个头地反传里 `loss.backward()` 和 `z.backward(z_leaf.grad)` 两行）。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/mtp-objective.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import MtpStepper, { MTP_STEPS, MtpFigure } from '../../src/components/viz/MtpStepper';
import { MTP_DEPTH, MTP_LAMBDAS, MTP_N, MTP_T, MTX, MTX_BAR, mtpCount, mtpFmt, mtpParallelWeights, mtpPeak, mtpSeq, mtpSeqWeights, mtpTargets, mtpTok, mtxBar, mtxX, mtxY } from '../../src/lib/mtp-objective';

const render = (step: number) => renderToStaticMarkup(<MtpFigure step={step} />);
const count = (html: string, s: string) => html.split(s).length - 1;
/** 第 row 行有目标的格子里写的字（按位置） */
const labels = (html: string, row: number) => {
  const g = html.split(`data-row="${row}"`)[1].split(/data-row=|mtx__sharedbox|<\/svg>/)[0];
  return [...g.matchAll(/class="mtx__v"[^>]*>([^<]*)</g)].map((m) => m[1]);
};

describe('the targets of each head', () => {
  it('head i at position t targets the token i steps ahead, and the cells past the end have none', () => {
    expect(mtpTargets(1)).toEqual([[2, 3, 4, 5, 6, null]]);
    expect(mtpTargets(3)).toEqual([
      [2, 3, 4, 5, 6, null],
      [3, 4, 5, 6, null, null],
      [4, 5, 6, null, null, null],
    ]);
    // 6 个位置：只预测下一个 token 是 5 个目标，3 个头是 18 格里 12 格
    expect(mtpCount(mtpTargets(1))).toBe(5);
    expect(mtpCount(mtpTargets(3))).toBe(12);
    expect(mtpCount(mtpTargets(2, 7))).toBe(6 + 5);
    expect(() => mtpTargets(0)).toThrow('needs 1 ≤ n < 6');
    expect(() => mtpTargets(6)).toThrow('needs 1 ≤ n < 6');
  });

  it('the sequential module at depth k joins the embedding of the token k ahead and predicts the one after it', () => {
    expect(mtpSeq(1)).toEqual([[{ embed: 2, target: 3 }, { embed: 3, target: 4 }, { embed: 4, target: 5 }, { embed: 5, target: 6 }, null, null]]);
    const two = mtpSeq(2);
    expect(two[1].slice(0, 4)).toEqual([{ embed: 3, target: 4 }, { embed: 4, target: 5 }, { embed: 5, target: 6 }, null]);
    // 深度 1：主模型 5 个目标、模块 4 个
    expect(mtpSeq(1)[0].filter((c) => c !== null)).toHaveLength(4);
    expect(() => mtpSeq(5)).toThrow('needs 1 ≤ depth < 5');
  });

  it('the weights: n heads at 1 each, and the main model at 1 with λ/(n − 1) on every depth', () => {
    expect(mtpParallelWeights(3)).toEqual([1, 1, 1]);
    expect(mtpSeqWeights(1, 0.3)).toEqual([1, 0.3]);
    expect(mtpSeqWeights(2, 0.3)).toEqual([1, 0.15, 0.15]);
    expect(MTP_LAMBDAS.map((l) => l.lam)).toEqual([0.3, 0.1]);
    expect(() => mtpSeqWeights(1, -0.1)).toThrow('must be non-negative');
    expect(() => mtpSeqWeights(1, Number.NaN)).toThrow('λ = NaN');
    expect(() => mtpSeqWeights(1, Number.POSITIVE_INFINITY)).toThrow('λ = Infinity must be non-negative and finite');
  });

  it('the peak: n copies of the logits together, one at a time', () => {
    expect(mtpPeak(3, false)).toEqual({ logits: 3, trunk: 1 });
    expect(mtpPeak(3, true)).toEqual({ logits: 1, trunk: 1 });
    expect(mtpPeak(5, false).logits).toBe(5);
  });

  it('the layout fits the board', () => {
    expect(mtpTok(1)).toBe('x₁');
    expect(mtpTok(6)).toBe('x₆');
    expect(mtxX(1)).toBe(MTX.X0);
    expect(mtxX(MTP_T) + MTX.CELL_W).toBeLessThanOrEqual(MTX.W - 4);
    // 第 2 步的共享 unembedding 画在第 3 行下面 4 的地方，高 20
    expect(mtxY(3) + 4 + 20).toBeLessThanOrEqual(MTX.H - 4);
    expect(MTX.X0 + MTX_BAR + 6 + 110).toBeLessThanOrEqual(MTX.W);
    expect(mtxBar(1)).toBe(240);
    expect(mtxBar(0.3)).toBe(72);
    expect(mtpFmt(0.15)).toBe('0.15');
    expect(mtpFmt(1)).toBe('1');
    expect(() => mtxX(0)).toThrow('out of range');
    expect(() => mtxY(4)).toThrow('out of range');
  });
});

describe('MtpStepper', () => {
  it('has five steps, and every step draws the input row until the weights', () => {
    expect(MTP_STEPS.map((s) => s.title)).toEqual(['下一个 token', `并行的头（Gloeckle 等，n = ${MTP_N}）`, `顺序的模块（DeepSeek-V3，深度 ${MTP_DEPTH}）`, '损失的权重', '一个头一个头地反传']);
    for (const step of [0, 1, 2]) expect(count(render(step), 'class="mtx__in"'), `step ${step}`).toBe(6);
    for (const step of [3, 4]) expect(count(render(step), 'class="mtx__in"'), `step ${step}`).toBe(0);
    expect(() => render(5)).toThrow('step 5 out of range');
    expect(renderToStaticMarkup(<MtpStepper />)).toContain('多 token 预测第 1 步：下一个 token');
  });

  it('step 1 is next-token prediction: five targets and one empty cell', () => {
    const h = render(0);
    expect(count(h, 'class="mtx__cell"')).toBe(5);
    expect(count(h, 'class="mtx__none"')).toBe(1);
    expect(labels(h, 0)).toEqual(['x₂', 'x₃', 'x₄', 'x₅', 'x₆']);
    expect(h).toContain('data-v="targets">5</b>');
  });

  it('step 2 is three parallel heads with one shared unembedding', () => {
    const h = render(1);
    expect(count(h, 'class="mtx__cell"')).toBe(12);
    expect(count(h, 'class="mtx__none"')).toBe(6);
    expect(labels(h, 0)).toEqual(['x₂', 'x₃', 'x₄', 'x₅', 'x₆']);
    expect(labels(h, 1)).toEqual(['x₃', 'x₄', 'x₅', 'x₆']);
    expect(labels(h, 2)).toEqual(['x₄', 'x₅', 'x₆']);
    expect(count(h, 'data-hl="target"')).toBe(3 + 1);
    expect(count(h, 'data-hl="shared"')).toBe(1 + 1);
    expect(h).toContain('共享的 unembedding（3 个头共用一个）');
    expect(h).toContain('data-v="targets">12</b>');
  });

  it('step 3 is the sequential module: the main model, the embeddings x₂ to x₅ and the module\'s targets x₃ to x₆', () => {
    const h = render(2);
    expect(labels(h, 0)).toEqual(['x₂', 'x₃', 'x₄', 'x₅', 'x₆']);
    expect(labels(h, 1)).toEqual(['x₂', 'x₃', 'x₄', 'x₅']);
    expect(labels(h, 2)).toEqual(['x₃', 'x₄', 'x₅', 'x₆']);
    expect(count(h, 'class="mtx__emb"')).toBe(4);
    expect(count(h, 'data-hl="embed"')).toBe(1 + 1);
    expect(h).toContain('data-v="targets">5 + 4 = 9</b>');
    expect(h).toContain('data-v="embed">x₂ 到 x₅</b>');
  });

  it('step 4 draws the weights: three heads at 1, and the main model at 1 with 0.3 and 0.1 on the module', () => {
    const h = render(3);
    const widths = [...h.matchAll(/class="mtx__bar"[^>]*width="([^"]+)"/g)].map((m) => m[1]);
    expect(widths).toEqual(['240', '240', '240', '240', '72', '24']);
    expect(count(h, 'data-hl="weight"')).toBe(6 + 1);
    expect(h).toContain('0.3（前 10T token）');
    expect(h).toContain('0.1（后 4.8T token）');
    expect(h).toContain('data-v="weight">0.3 → 0.1</b>');
  });

  it('step 5 holds three copies of the logits together and one at a time, with the trunk\'s gradient in both', () => {
    const h = render(4);
    expect(count(h, 'class="mtx__logits"')).toBe(3 + 1);
    expect(count(h, 'class="mtx__trunk"')).toBe(2);
    expect([...h.matchAll(/class="mtx__mem" data-logits="(\d)"/g)].map((m) => m[1])).toEqual(['3', '1']);
    expect(h).toContain('data-v="head">3 份 → 1 份</b>');
    expect([...h.matchAll(/class="mtx__v"[^>]*>([^<]*logits)</g)].map((m) => m[1])).toEqual(['头 1 的 logits', '头 2 的 logits', '头 3 的 logits', '这个头的 logits']);
    expect(count(h, 'data-hl="trunk"')).toBe(2 + 1);
  });

  it('the captions are built from the same numbers as the figure', () => {
    const caps = MTP_STEPS.map((s) => s.caption);
    expect(caps[0]).toContain('6 个位置里 5 个有目标');
    expect(caps[1]).toContain('18 格里 12 格有目标');
    expect(caps[2]).toContain('5 + 4 = 9 个目标');
    expect(caps[2]).toContain('深度 1 就是本页的 n = 2');
    expect(caps[3]).toContain('λ 前 10T token 是 0.3、后 4.8T token 是 0.1');
    expect(caps[4]).toContain('峰值从 nV + d 降到 V + d');
  });

  it('the label for screen readers names the step', () => {
    for (let s = 0; s < MTP_STEPS.length; s++) expect(render(s)).toContain(`aria-label="多 token 预测第 ${s + 1} 步：${MTP_STEPS[s].title}"`);
  });
});
```

数字都能数出来：6 个位置，只预测下一个 token 有 5 个目标；3 个头是 $5 + 4 + 3 = 12$ 格（18 格里）；深度 1 的顺序模块是主模型 5 个加模块 4 个，模块的 4 格拼上 $x_2$ 到 $x_5$ 的嵌入、预测 $x_3$ 到 $x_6$。权重：三个头各 1；DeepSeek-V3 的主模型 1、模块 $\lambda/(n-1)$，深度 1 时就是 $\lambda$，条宽 $0.3 \times 240 = 72$、$0.1 \times 240 = 24$。图注由同一组计算拼出来，测试也锁了图注里的数。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/mtp-objective.test.tsx`
Expected：`Test Files  1 failed (1)`，`Error: Cannot find module '../../src/components/viz/MtpStepper'`（或 `../../src/lib/mtp-objective`）。

- [ ] **Step 3: 目标、权重和坐标**

新建 `src/lib/mtp-objective.ts`：

```ts
// mtp-objective 的 Stepper：一条 6 个 token 的序列 x₁ … x₆ 上，下一个 token 预测、Gloeckle 等（2404.19737）的 n 个并行的头、
// DeepSeek-V3（2412.19437 §2.2）深度 1 的顺序模块各有哪些目标，损失怎样加权，以及一个头一个头地反传时显存里同时放着几份 logits。
// 本页的 n 是每个位置一共预测几个 token（含下一个）；DeepSeek-V3 的深度是额外预测几个，等于 n − 1。
// 和 solutions/pretraining/mtp_objective.py 的 mtp_targets、sequential_targets 一样（那边从 0 数位置，这里从 1 数）。

export const MTP_T = 6;
export const MTP_N = 3;
export const MTP_DEPTH = 1;
/** DeepSeek-V3 §4.2：MTP 损失的权重 λ，前 10T token 是 0.3，后 4.8T token 是 0.1 */
export const MTP_LAMBDAS = [
  { lam: 0.3, tokens: '前 10T token' },
  { lam: 0.1, tokens: '后 4.8T token' },
] as const;

const SUB = '₀₁₂₃₄₅₆₇₈₉';
/** x 的下标：mtpTok(3) = 'x₃' */
export function mtpTok(i: number): string {
  if (!(Number.isInteger(i) && i >= 1 && i <= 9)) throw new Error(`token index ${i} out of range`);
  return `x${SUB[i]}`;
}

/** 第 i 个头（i = 1 … n）在位置 t（1 … T）上的目标是 x_{t+i}；越过序列末尾的是 null */
export function mtpTargets(n: number, t = MTP_T): (number | null)[][] {
  if (!(Number.isInteger(n) && n >= 1 && n < t)) throw new Error(`n = ${n} needs 1 ≤ n < ${t}`);
  return Array.from({ length: n }, (_, h) => Array.from({ length: t }, (_, p) => (p + 1 + h + 1 <= t ? p + 1 + h + 1 : null)));
}

/** 有目标的格子数 */
export const mtpCount = (rows: readonly (readonly (number | null)[])[]) => rows.flat().filter((x) => x !== null).length;

export interface MtpSeqCell {
  /** 拼进第 k 个模块的嵌入是 x_{t+k} */
  embed: number;
  /** 第 k 个模块在位置 t 上预测 x_{t+k+1} */
  target: number;
}

/** DeepSeek-V3 的顺序模块：第 k 个模块（k = 1 … n − 1）在位置 t 上用 h_t^{k−1} 和 x_{t+k} 的嵌入，预测 x_{t+k+1} */
export function mtpSeq(depth: number, t = MTP_T): (MtpSeqCell | null)[][] {
  if (!(Number.isInteger(depth) && depth >= 1 && depth + 1 < t)) throw new Error(`depth ${depth} needs 1 ≤ depth < ${t - 1}`);
  return Array.from({ length: depth }, (_, j) => {
    const k = j + 1;
    return Array.from({ length: t }, (_, p) => (p + 1 + k + 1 <= t ? { embed: p + 1 + k, target: p + 1 + k + 1 } : null));
  });
}

/** Gloeckle 等的损失：n 个头的交叉熵直接相加，权重都是 1 */
export function mtpParallelWeights(n: number): number[] {
  if (!(Number.isInteger(n) && n >= 1)) throw new Error(`n = ${n}`);
  return Array.from({ length: n }, () => 1);
}

/** DeepSeek-V3 的损失（式 25）：主模型的交叉熵权重 1，n − 1 个深度各 λ/(n − 1) */
export function mtpSeqWeights(depth: number, lam: number): number[] {
  if (!(Number.isInteger(depth) && depth >= 1)) throw new Error(`depth ${depth}`);
  if (!(lam >= 0 && Number.isFinite(lam))) throw new Error(`λ = ${lam} must be non-negative and finite`);
  return [1, ...Array.from({ length: depth }, () => lam / depth)];
}

/** 一个位置上峰值显存里的 logits 和它们的梯度（以 V 为单位）加上主干那份 d 维的梯度：一起反传 nV + d，一个头一个头地反传 V + d */
export function mtpPeak(n: number, oneAtATime: boolean): { logits: number; trunk: 1 } {
  if (!(Number.isInteger(n) && n >= 1)) throw new Error(`n = ${n}`);
  return { logits: oneAtATime ? 1 : n, trunk: 1 };
}

export const mtpFmt = (x: number) => String(Number(x.toFixed(2)));

/** 画板：左边是行名，6 列格子；第 0 行是输入的 token */
export const MTX = { W: 480, H: 200, NAME_X: 84, X0: 92, COL: 62, CELL_W: 52, CELL_H: 22, IN_Y: 26, ROW0: 62, ROW: 30, HEAD_Y: 14 } as const;

export function mtxX(p: number): number {
  if (!(Number.isInteger(p) && p >= 1 && p <= MTP_T)) throw new Error(`position ${p} out of range`);
  return MTX.X0 + (p - 1) * MTX.COL;
}

export function mtxY(row: number): number {
  if (!(Number.isInteger(row) && row >= 0 && row <= 3)) throw new Error(`row ${row} out of range`);
  return MTX.ROW0 + row * MTX.ROW;
}

/** 第 4 步的条：权重 1 画 240 宽 */
export const MTX_BAR = 240;
export const mtxBar = (w: number) => Number((w * MTX_BAR).toFixed(2));
```

本页的 $n$ 是每个位置一共预测几个 token（含下一个），DeepSeek-V3 的深度是 $n - 1$；代码和注释里都写 `depth` 或 $n - 1$，不写 $D$（本模块的 $D$ 是训练的 token 数）。

- [ ] **Step 4: 组件**

新建 `src/components/viz/MtpStepper.tsx`：

```tsx
import { Board } from './primitives/Board';
import { Stepper, type StepDef } from './Stepper';
import { MTP_DEPTH, MTP_LAMBDAS, MTP_N, MTP_T, MTX, mtpCount, mtpFmt, mtpPeak, mtpSeq, mtpSeqWeights, mtpTargets, mtpTok, mtpParallelWeights, mtxBar, mtxX, mtxY } from '../../lib/mtp-objective';

const next = mtpTargets(1);
const heads = mtpTargets(MTP_N);
const seq = mtpSeq(MTP_DEPTH);
const seqCount = mtpCount(next) + seq.flat().filter((c) => c !== null).length;
const POS = Array.from({ length: MTP_T }, (_, i) => i + 1);

export const MTP_STEPS: StepDef[] = [
  {
    title: '下一个 token',
    caption: `每个位置只预测紧接着的一个 token：${MTP_T} 个位置里 ${mtpCount(next)} 个有目标，最后一个位置后面没有 token（虚线框）。`,
  },
  {
    title: `并行的头（Gloeckle 等，n = ${MTP_N}）`,
    caption: `共享的主干在每个位置给出一个表示，${MTP_N} 个独立的头（各一层）分别预测往后第 1、2、3 个 token，再经过同一个 unembedding。${MTP_T * MTP_N} 格里 ${mtpCount(heads)} 格有目标；头 1 就是下一个 token 预测。`,
  },
  {
    title: `顺序的模块（DeepSeek-V3，深度 ${MTP_DEPTH}）`,
    caption: `主模型照常预测下一个 token。MTP 模块在每个位置把主模型的表示和下一个 token 的嵌入拼起来，过一个 Transformer 块，再用主模型的输出头预测往后第 2 个 token：${mtpCount(next)} + ${seqCount - mtpCount(next)} = ${seqCount} 个目标。深度 ${MTP_DEPTH} 就是本页的 n = ${MTP_DEPTH + 1}。`,
  },
  {
    title: '损失的权重',
    caption: `Gloeckle 等把 ${MTP_N} 个头的交叉熵直接相加；DeepSeek-V3 在主模型的交叉熵上加 λ/(n − 1) 乘各深度的交叉熵之和，λ ${MTP_LAMBDAS.map((l) => `${l.tokens} 是 ${l.lam}`).join('、')}。`,
  },
  {
    title: '一个头一个头地反传',
    caption: `一起反传时 ${MTP_N} 个头的 logits 和它们的梯度同时在显存里；先算完主干，再一个头一个头地前向、反传，把梯度累加到主干的输出上，最后主干只反传一次，峰值从 nV + d 降到 V + d（2404.19737 §2）。`,
  },
];

function TokenRow() {
  return (
    <g className="mtx__inrow">
      <text className="mtx__name" x={MTX.NAME_X} y={MTX.IN_Y + 15} textAnchor="end">
        输入
      </text>
      {POS.map((p) => (
        <g key={p}>
          <rect className="mtx__in" x={mtxX(p)} y={MTX.IN_Y} width={MTX.CELL_W} height={MTX.CELL_H} />
          <text className="mtx__v" x={mtxX(p) + MTX.CELL_W / 2} y={MTX.IN_Y + 15} textAnchor="middle">
            {mtpTok(p)}
          </text>
        </g>
      ))}
    </g>
  );
}

function TargetRow({ row, name, cells }: { row: number; name: string; cells: readonly (number | null)[] }) {
  const y = mtxY(row);
  return (
    <g className="mtx__row" data-row={row}>
      <text className="mtx__name" x={MTX.NAME_X} y={y + 15} textAnchor="end">
        {name}
      </text>
      <g className="mtx__targets" data-hl="target">
        {cells.map((c, i) => (c === null ? null : <rect key={i} className="mtx__cell" x={mtxX(i + 1)} y={y} width={MTX.CELL_W} height={MTX.CELL_H} />))}
      </g>
      {cells.map((c, i) =>
        c === null ? (
          <rect key={i} className="mtx__none" x={mtxX(i + 1)} y={y} width={MTX.CELL_W} height={MTX.CELL_H} />
        ) : (
          <text key={i} className="mtx__v" x={mtxX(i + 1) + MTX.CELL_W / 2} y={y + 15} textAnchor="middle">
            {mtpTok(c)}
          </text>
        ),
      )}
    </g>
  );
}

function Bars({ y0, title, rows }: { y0: number; title: string; rows: { name: string; w: number; note?: string }[] }) {
  return (
    <g className="mtx__group">
      <text className="mtx__head" x={MTX.X0} y={y0}>
        {title}
      </text>
      {rows.map((r, i) => {
        const y = y0 + 8 + i * 22;
        return (
          <g key={r.name}>
            <text className="mtx__name" x={MTX.NAME_X} y={y + 12} textAnchor="end">
              {r.name}
            </text>
            <rect className="mtx__bar" x={MTX.X0} y={y} width={mtxBar(r.w)} height={16} data-hl="weight" />
            <text className="mtx__v" x={MTX.X0 + mtxBar(r.w) + 6} y={y + 12}>
              {`${mtpFmt(r.w)}${r.note ? `（${r.note}）` : ''}`}
            </text>
          </g>
        );
      })}
    </g>
  );
}

function Memory({ y, name, one }: { y: number; name: string; one: boolean }) {
  const peak = mtpPeak(MTP_N, one);
  return (
    <g className="mtx__mem" data-logits={peak.logits}>
      <text className="mtx__name" x={MTX.NAME_X} y={y + 15} textAnchor="end">
        {name}
      </text>
      {Array.from({ length: peak.logits }, (_, i) => (
        <g key={i}>
          <rect className="mtx__logits" x={MTX.X0 + i * 102} y={y} width={96} height={MTX.CELL_H} data-hl="head" />
          <text className="mtx__v" x={MTX.X0 + i * 102 + 48} y={y + 15} textAnchor="middle">
            {one ? '这个头的 logits' : `头 ${i + 1} 的 logits`}
          </text>
        </g>
      ))}
      <rect className="mtx__trunk" x={MTX.X0 + peak.logits * 102} y={y} width={24} height={MTX.CELL_H} data-hl="trunk" />
      <text className="mtx__v" x={MTX.X0 + peak.logits * 102 + 12} y={y + 15} textAnchor="middle">
        d
      </text>
    </g>
  );
}

export function MtpFigure({ step }: { step: number }) {
  if (!(Number.isInteger(step) && step >= 0 && step < MTP_STEPS.length)) throw new Error(`step ${step} out of range`);
  const lams = MTP_LAMBDAS.map((l) => mtpSeqWeights(MTP_DEPTH, l.lam)[1]);
  return (
    <div className="mtx" data-step={step}>
      <Board width={MTX.W} height={MTX.H} label={`多 token 预测第 ${step + 1} 步：${MTP_STEPS[step].title}`}>
        {step <= 2 && <TokenRow />}
        {step === 0 && <TargetRow row={0} name="下一个 token" cells={next[0]} />}
        {step === 1 && heads.map((cells, h) => <TargetRow key={h} row={h} name={`头 ${h + 1}`} cells={cells} />)}
        {step === 1 && (
          <g className="mtx__sharedbox" data-hl="shared">
            <rect className="mtx__shared" x={MTX.X0} y={mtxY(MTP_N) + 4} width={MTP_T * MTX.COL - (MTX.COL - MTX.CELL_W)} height={20} />
            <text className="mtx__v" x={MTX.X0 + (MTP_T * MTX.COL - (MTX.COL - MTX.CELL_W)) / 2} y={mtxY(MTP_N) + 18} textAnchor="middle">
              {`共享的 unembedding（${MTP_N} 个头共用一个）`}
            </text>
          </g>
        )}
        {step === 2 && <TargetRow row={0} name="主模型" cells={next[0]} />}
        {step === 2 && (
          <g className="mtx__row" data-row={1}>
            <text className="mtx__name" x={MTX.NAME_X} y={mtxY(1) + 15} textAnchor="end">
              拼上的嵌入
            </text>
            <g className="mtx__embeds" data-hl="embed">
              {seq[0].map((c, i) => (c === null ? null : <rect key={i} className="mtx__emb" x={mtxX(i + 1)} y={mtxY(1)} width={MTX.CELL_W} height={MTX.CELL_H} />))}
            </g>
            {seq[0].map((c, i) =>
              c === null ? null : (
                <text key={i} className="mtx__v" x={mtxX(i + 1) + MTX.CELL_W / 2} y={mtxY(1) + 15} textAnchor="middle">
                  {mtpTok(c.embed)}
                </text>
              ),
            )}
          </g>
        )}
        {step === 2 && <TargetRow row={2} name={`MTP 模块 ${MTP_DEPTH}`} cells={seq[0].map((c) => (c === null ? null : c.target))} />}
        {step === 3 && (
          <>
            <Bars y0={26} title={`Gloeckle 等，n = ${MTP_N}`} rows={mtpParallelWeights(MTP_N).map((w, i) => ({ name: `头 ${i + 1}`, w }))} />
            <Bars
              y0={112}
              title={`DeepSeek-V3，深度 ${MTP_DEPTH}`}
              rows={[{ name: '主模型', w: 1 }, ...MTP_LAMBDAS.map((l, i) => ({ name: 'MTP', w: lams[i], note: l.tokens }))]}
            />
          </>
        )}
        {step === 4 && (
          <>
            <Memory y={mtxY(0)} name="一起反传" one={false} />
            <Memory y={mtxY(2)} name="一个头一个头" one />
          </>
        )}
      </Board>
      <div className="mtx__read">
        {step === 0 && (
          <p className="mtx__row-read" data-hl="target">
            有目标的位置：<b data-v="targets">{mtpCount(next)}</b> 个（共 {MTP_T} 个位置）
          </p>
        )}
        {step === 1 && (
          <>
            <p className="mtx__row-read" data-hl="target">
              有目标的格子：<b data-v="targets">{mtpCount(heads)}</b> 个（{MTP_T} × {MTP_N} = {MTP_T * MTP_N} 格）
            </p>
            <p className="mtx__row-read" data-hl="shared">
              unembedding：<b data-v="shared">{MTP_N} 个头共用 1 个</b>
            </p>
          </>
        )}
        {step === 2 && (
          <>
            <p className="mtx__row-read" data-hl="target">
              有目标的格子：<b data-v="targets">{`${mtpCount(next)} + ${seqCount - mtpCount(next)} = ${seqCount}`}</b> 个
            </p>
            <p className="mtx__row-read" data-hl="embed">
              拼进模块的嵌入：<b data-v="embed">{`${mtpTok(seq[0][0]!.embed)} 到 ${mtpTok(seq[0][MTP_T - MTP_DEPTH - 2]!.embed)}`}</b>
            </p>
          </>
        )}
        {step === 3 && (
          <p className="mtx__row-read" data-hl="weight">
            MTP 的权重 λ/(n − 1)：<b data-v="weight">{lams.map(mtpFmt).join(' → ')}</b>（主模型是 1）
          </p>
        )}
        {step === 4 && (
          <>
            <p className="mtx__row-read" data-hl="head">
              同时放着的 logits：<b data-v="head">{`${mtpPeak(MTP_N, false).logits} 份 → ${mtpPeak(MTP_N, true).logits} 份`}</b>（每份是序列长度乘词表大小）
            </p>
            <p className="mtx__row-read" data-hl="trunk">
              主干输出的梯度：<b data-v="trunk">d 维</b>，各个头的梯度累加在这里，主干只反传一次
            </p>
          </>
        )}
      </div>
    </div>
  );
}

export default function MtpStepper() {
  return (
    <Stepper
      label="一条 6 个 token 的序列上，下一个 token 预测、3 个并行的头和深度 1 的顺序模块各有哪些目标，两种做法的损失怎样加权，以及一个头一个头地反传时显存里同时放着几份 logits"
      steps={MTP_STEPS}
    >
      {(step) => <MtpFigure step={step} />}
    </Stepper>
  );
}
```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/mtp-objective.test.tsx`
Expected：`Tests  13 passed (13)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- MtpStepper（mtp-objective）：输入的 token、各个头的目标、顺序模块拼上的嵌入、损失的权重和反传时同时放着的 logits ---------- */
.mtx .viz-svg { max-width: 480px; margin-inline: auto; }
.viz-svg .mtx__head { font-size: 9px; fill: var(--text-2); }
.viz-svg .mtx__name { font-size: 10px; fill: var(--text); }
.viz-svg .mtx__v { font-size: 9px; fill: var(--text); }
.viz-svg .mtx__head, .viz-svg .mtx__name, .viz-svg .mtx__v { font-family: var(--font-sans); pointer-events: none; }
.mtx__in { fill: var(--surface-2); stroke: var(--border); stroke-width: 1; }
.mtx__cell, .mtx__logits { fill: color-mix(in srgb, var(--accent) 16%, transparent); stroke: var(--accent); stroke-width: 1; }
.mtx__emb, .mtx__trunk { fill: color-mix(in srgb, var(--ok) 16%, transparent); stroke: var(--ok); stroke-width: 1; }
.mtx__shared { fill: var(--surface-2); stroke: var(--accent); stroke-width: 1; }
.viz-svg .mtx__none { fill: none; stroke: var(--text-2); stroke-width: 1; stroke-dasharray: 3 2; pointer-events: none; }
.viz-svg .mtx__in { pointer-events: none; }
.mtx__bar { fill: var(--accent); }
.mtx__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.mtx__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.mtx__read b { color: var(--accent); white-space: nowrap; }
.mtx__row-read[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
```

目标和 logits 是主色的框，拼上的嵌入和主干的梯度是绿色（`--ok`）的框，越过末尾的位置是灰色的虚线框；输入行、虚线框和所有的字都不接指针。点亮时由全局的规则描边（`--link-hl`），所以框本身不用警示色，免得点亮前后分不出来。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/mtp-objective.test.tsx`，看到失败后恢复（先 `cp <文件> .superpowers/sdd/11c-logs/bak/<文件名>.bak`，看完 `cp` 回来，再 `cmp` 确认一样）。第 1 到 15 条改 `src/lib/mtp-objective.ts`，第 16 到 31 条改 `src/components/viz/MtpStepper.tsx`：

1. `(p + 1 + h + 1 <= t ? p + 1 + h + 1 : null)` 改成 `(p + 1 + h <= t ? p + 1 + h : null)`（头 1 预测的是当前的 token）：`5 failed`
2. `n >= 1 && n < t)) throw` 改成 `n >= 1 && n <= t)) throw`（头数可以等于序列长度）：`1 failed`
3. `rows.flat().filter((x) => x !== null).length` 改成 `rows.flat().length`（没有目标的格子也算）：`5 failed`
4. `{ embed: p + 1 + k, target: p + 1 + k + 1 }` 改成 `{ embed: p + k, target: p + 1 + k + 1 }`（拼的是当前位置的嵌入）：`2 failed`
5. `{ embed: p + 1 + k, target: p + 1 + k + 1 }` 改成 `{ embed: p + 1 + k, target: p + 1 + k }`（模块预测它拼进来的那个 token）：`2 failed`
6. `(p + 1 + k + 1 <= t ? {` 改成 `(p + 1 + k <= t ? {`（越过序列末尾的目标也留着）：`3 failed`
7. `Array.from({ length: depth }, () => lam / depth)` 改成 `Array.from({ length: depth }, () => lam)`（每个深度都是 λ）：`1 failed`
8. `return [1, ...Array.from` 改成 `return [1 - lam, ...Array.from`（主模型的权重是 1 − λ）：`1 failed`
9. `return Array.from({ length: n }, () => 1);` 改成 `return Array.from({ length: n }, () => 1 / n);`（并行的头按 1/n 平均）：`2 failed`
10. `logits: oneAtATime ? 1 : n` 改成 `logits: oneAtATime ? n : 1`（两种做法对调）：`2 failed`
11. `{ lam: 0.3, tokens: '前 10T token' }` 改成 `{ lam: 0.1, tokens: '前 10T token' }`（前 10T token 也是 0.1）：`3 failed`
12. `export const MTP_N = 3;` 改成 `export const MTP_N = 2;`（两个头）：`4 failed`
13. `String(Number(x.toFixed(2)))` 改成 `x.toFixed(2)`（不去掉末尾的 0）：`2 failed`
14. `export const MTX_BAR = 240;` 改成 `export const MTX_BAR = 200;`（条的比例）：`2 failed`
15. `if (!(lam >= 0 && Number.isFinite(lam))) throw` 改成 `if (!(lam > -1 && Number.isFinite(lam))) throw`（负的 λ 不报错）：`1 failed`
16. `<g className="mtx__targets" data-hl="target">` 改成 `<g className="mtx__targets" data-hl="head">`（目标挂错了 key）：`1 failed`
17. `<g className="mtx__sharedbox" data-hl="shared">` 改成 `<g className="mtx__sharedbox">`（共享的 unembedding 不联动）：`1 failed`
18. `{mtpTok(c.embed)}` 改成 `{mtpTok(c.target)}`（嵌入那一行写成了目标）：`1 failed`
19. `cells={seq[0].map((c) => (c === null ? null : c.target))}` 改成 `cells={seq[0].map((c) => (c === null ? null : c.embed))}`（模块的目标写成了嵌入）：`1 failed`
20. `rows={[{ name: '主模型', w: 1 },` 改成 `rows={[{ name: '主模型', w: 0.5 },`（主模型的条画短了）：`1 failed`
21. `<Memory y={mtxY(2)} name="一个头一个头" one />` 改成 `<Memory y={mtxY(2)} name="一个头一个头" one={false} />`（第二行也是一起反传）：`1 failed`
22. `width={24} height={MTX.CELL_H} data-hl="trunk" />` 改成 `width={24} height={MTX.CELL_H} data-hl="head" />`（主干的梯度挂错了 key）：`1 failed`
23. `<rect key={i} className="mtx__none"` 改成 `<rect key={i} className="mtx__cell"`（越过末尾的格子画成有目标）：`2 failed`
24. `{step <= 2 && <TokenRow />}` 改成 `{<TokenRow />}`（权重和显存两步也画输入）：`1 failed`
25. `title: '损失的权重',` 改成 `title: '损失',`（第四步的标题）：`1 failed`
26. `多 token 预测第 ${step + 1} 步：${MTP_STEPS[step].title}` 改成 `多 token 预测第 ${step} 步：${MTP_STEPS[step].title}`（读屏说明从第 0 步数）：`2 failed`
27. `seq[0][MTP_T - MTP_DEPTH - 2]!.embed` 改成 `seq[0][MTP_T - MTP_DEPTH - 3]!.embed`（嵌入的读数少数了一个）：`1 failed`
28. `{lams.map(mtpFmt).join(' → ')}` 改成 `{lams.map(mtpFmt).join('、')}`（权重的读数）：`1 failed`
29. `step < MTP_STEPS.length)) throw` 改成 `step <= MTP_STEPS.length)) throw`（第 6 步不报错）：`1 failed`
30. `height={16} data-hl="weight" />` 改成 `height={16} />`（权重的条不联动）：`1 failed`
31. `'这个头的 logits'` 改成 `'头 1 的 logits'`（一个头一个头地反传时也写成头 1）：`1 failed`

第 1 到 6 条是目标错位、头数的上限、数格子和顺序模块的嵌入、目标、边界，第 7 到 9 条是权重（每个深度都是 $\lambda$、主模型是 $1 - \lambda$、并行的头按 $1/n$ 平均），第 10 条是两种反传对调，第 11 到 15 条是 $\lambda$ 的数、头数、格式、条长和守卫，第 16 到 31 条是图里的 key、行、条、份数、虚线框、标题、读屏说明、读数和第 5 步框里的字的对调与改名。

- [ ] **Step 8: README**

`README.md`，图组件清单，在 `MlpBackpropStepper` 那一条前面插入一条（接在 Task 1 的 `KdTargetPanel` 后面）：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `MtpStepper`（mtp-objective 的 Stepper，`client:visible`，示意）：一条 6 个 token 的序列 x₁ … x₆ 上五步。下一个 token 预测（5 个位置有目标，最后一个位置是虚线框）；Gloeckle 等（2404.19737）n = 3 个并行的头，共享主干和 unembedding，头 i 在位置 t 预测 x_(t+i)（18 格里 12 格有目标）；DeepSeek-V3（2412.19437 §2.2）深度 1 的顺序模块，拼上 x_(t+1) 的嵌入、预测 x_(t+2)（主模型 5 个加模块 4 个，共 9 个目标；深度 1 就是本页的 n = 2）；损失的权重（三个头各 1，DeepSeek-V3 的主模型 1、模块 λ/(n − 1)，前 10T token 是 0.3、后 4.8T token 是 0.1）；一个头一个头地反传时同时放着的 logits 从 3 份降到 1 份，主干输出的梯度（d 维）在两种做法里各一份。目标和权重在 `src/lib/mtp-objective.ts`，和 `solutions/pretraining/mtp_objective.py` 一致。联动 key：`target`（各步有目标的格子和读数）、`shared`（共享的 unembedding）、`embed`（拼进模块的嵌入）、`weight`（权重的条和读数）、`head`（一个头的 logits）、`trunk`（主干输出的梯度）。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  128 passed (128)`、`Tests  1149 passed (1149)`；pytest `989 passed`；`107 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`
Expected：`989 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test`
Expected：0 failed，`1493 passed`、`11 skipped`（这个任务只加单元测试，Stepper 还没有页面用）。跑完 `lsof -nP -iTCP:4397 -sTCP:LISTEN` 没有输出。

图里的字照页面的措辞和缩写规则：

```bash
command grep -n "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少" src/lib/mtp-objective.ts src/components/viz/MtpStepper.tsx
for f in src/lib/mtp-objective.ts src/components/viz/MtpStepper.tsx; do python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^\s*(//|/?\*).*$","",s); print(sys.argv[1].split("/")[-1], sorted({w for t in re.findall(r"[\x27\x60\"]([^\x27\x60\"\n]*[\u4e00-\u9fff][^\x27\x60\"\n]*)[\x27\x60\"]|>([^<>{}\n]*[\u4e00-\u9fff][^<>{}\n]*)<", s) for x in t for w in re.findall(r"(?<![A-Za-z0-9_])[A-Z][A-Z0-9]+(?![A-Za-z0-9_])", x)}))' "$f"; done
```

Expected：第一条没有输出；第二条打印 `mtp-objective.ts []`、`MtpStepper.tsx ['MTP', 'V3']`。`MTP` 已经登记；`V3` 是 `DeepSeek-V3` 的一段，只有一个大写字母，构建的缩写检查（`src/lib/glossary.ts` 的 `ABBR` 要两个大写字母）不算它，这条命令比构建严。

Run: `command grep -nE '^\s*(//|/\*|\*)' src/lib/mtp-objective.ts src/components/viz/MtpStepper.tsx tests/unit/mtp-objective.test.tsx | command grep -wE "LR|WSD|EMA|TPP|NLL|FLOP|KD|CE|PB|NTP"`
Expected：没有输出。

Run: `command grep -nw 'D' src/lib/mtp-objective.ts src/components/viz/MtpStepper.tsx tests/unit/mtp-objective.test.tsx`
Expected：没有输出（深度写 `depth` 或 $n - 1$）。

- [ ] **Step 10: 提交**

```bash
git add src/lib/mtp-objective.ts src/components/viz/MtpStepper.tsx tests/unit/mtp-objective.test.tsx src/styles/viz.css README.md
git commit -m "feat: MtpStepper for mtp-objective (five steps on a sequence of 6 tokens x1 to x6: next-token prediction with 5 positions that have a target and a dashed empty cell after the end; Gloeckle et al.'s 3 parallel heads on a shared trunk with one shared unembedding, head i at position t predicting x_(t+i), 12 of 18 cells with a target; DeepSeek-V3's sequential module of depth 1, which joins the embedding of x_(t+1) and predicts x_(t+2), 5 targets for the main model and 4 for the module, depth 1 being n = 2 on the page; the loss weights, 1 for each parallel head and 1 for the main model with lambda/(n - 1) on the module, 0.3 for the first 10T tokens and 0.1 for the last 4.8T; and the logits held at once, 3 copies when all heads backpropagate together and 1 when they go one at a time, with the trunk's gradient of size d in both; the lib computes the targets, the counts, the weights and the peak, the captions are built from the same numbers, and the unit test pins the cells, the labels, the bar widths 240, 72 and 24 and the readouts)"
```

---

### Task 4: mtp-objective 知识点（PyTorch CPU 解法 + 页面 + E2E），缩写表的 `MTP` 改指本页

**推荐模型：** standard（内容照抄；medusa-eagle-mtp 的一句、`related` 和它的 spec、缩写表一处、README 两处、Task 2 的 `related` 和 spec 各一处按原文替换）

**Files:**
- Create: `solutions/pretraining/mtp_objective.py`、`solutions/pretraining/test_mtp_objective.py`、`src/content/topics/pretraining/mtp-objective.mdx`、`tests/e2e/mtp-objective.spec.ts`
- Modify: `src/content/topics/inference/medusa-eagle-mtp.mdx`（`draft-heads-mtp` 的答案一句、`related`）、`tests/e2e/medusa-eagle-mtp.spec.ts`（缩写表和 `related` 的断言）、`src/content/topics/pretraining/pretraining-distillation.mdx`、`tests/e2e/pretraining-distillation.spec.ts`（`related`）、`src/data/glossary.ts`（`MTP` 的 `topic`）、`README.md`（联动 key、现有的解法）

**Interfaces:**
- Consumes：Task 3 的 `MtpStepper`（默认导出）和六个联动 key（`target`、`shared`、`embed`、`weight`、`head`、`trunk`）；medusa-eagle-mtp 和 Task 2 的页面标题（见「依赖已有页面的原文」）。
- Produces：
  - 页面 `pretraining/mtp-objective`：标题「多 token 预测作为训练目标」，`order: 9`，5 道题 `mtp-obj-loss`（概念）、`mtp-obj-compare`（对比）、`mtp-obj-scale`（开放）、`mtp-obj-memory`（计算）、`mtp-obj-code`（手撕）；`related: [medusa-eagle-mtp, pretraining-distillation]`。
  - `mtp_objective.py`：区域外的 `IGNORE`（−100）、`FIG_T`、`FIG_N`、`FIG_DEPTH`（6、3、1，和 Task 3 的图一样）、`Block(d)`（因果的前缀平均加残差 MLP，代替一层 Transformer）和 `peak_logit_bytes(seq_len, vocab, n, d, one_at_a_time, bytes_per=2)`（`n` 不是正整数时抛 `ValueError`）；区域里的 `mtp_targets(tokens, n)`（形状 `(n, b, t)`，越过末尾的位置是 `IGNORE`；要求 $1 \le n <$ 序列长度）、`ParallelMTP(vocab, d, n, trunk_layers=2)`（`emb`、`trunk`、`heads`、一个 `unembed`，`head_logits(z, i)`）、`head_loss(model, z, targets, i)`、`parallel_loss(model, tokens)`、`parallel_backward_one_head_at_a_time(model, tokens)`（返回各个头的损失之和，梯度留在参数上）、`rms_norm(x, eps=1e-6)`、`SequentialMTP(vocab, d, depth, trunk_layers=2)`（`emb`、`trunk`、`out`、每个深度一个 `proj` 和一个 `blocks`）、`sequential_loss(model, tokens, lam)`（要求深度小于序列长度减 1，`lam` 是有限的非负数）。这些守卫和 Task 3 的 `mtpTargets`、`mtpSeq`、`mtpSeqWeights`、`mtpPeak` 对等，不满足时抛 `ValueError`。后面的任务不导入它。
  - 缩写表的 `MTP` 指向本页（`desc` 不变）。medusa-eagle-mtp 页上 `MTP` 的弹窗从此有「详解」链接，指向本页。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/pretraining/test_mtp_objective.py`：

```python
import pytest
import torch
import torch.nn.functional as F

from mtp_objective import (
    FIG_DEPTH,
    FIG_N,
    FIG_T,
    IGNORE,
    ParallelMTP,
    SequentialMTP,
    mtp_targets,
    parallel_backward_one_head_at_a_time,
    parallel_loss,
    peak_logit_bytes,
    rms_norm,
    sequential_loss,
)

# 两条 7 个 token 的序列，词表 11；模型都是 float64、固定种子
TOKENS = torch.tensor([[3, 1, 4, 1, 5, 9, 2], [6, 5, 3, 5, 8, 9, 7]])
V, DIM = 11, 8
# 下面的比较都用 rtol=0、atol=1e-12：全是 float64，同样的运算换一种顺序，舍入在 1e-15 量级，
# 1e-12 留足余量，又远小于写错的版本差出的量


def parallel_model(n, seed=0):
    torch.manual_seed(seed)
    return ParallelMTP(V, DIM, n).double()


def sequential_model(depth, seed=0):
    torch.manual_seed(seed)
    return SequentialMTP(V, DIM, depth).double()


def close(a, b):
    torch.testing.assert_close(a, b, rtol=0, atol=1e-12)


def test_head_i_at_position_t_targets_the_token_i_steps_ahead():
    tg = mtp_targets(torch.tensor([[10, 11, 12, 13, 14, 15]]), 3)
    assert tg[:, 0].tolist() == [
        [11, 12, 13, 14, 15, IGNORE],
        [12, 13, 14, 15, IGNORE, IGNORE],
        [13, 14, 15, IGNORE, IGNORE, IGNORE],
    ]
    # 本页图里的数：6 个位置、3 个头，18 格里 12 格有目标；只预测下一个 token 时 5 个
    fig = mtp_targets(torch.arange(FIG_T).view(1, -1), FIG_N)
    assert (fig != IGNORE).sum().item() == 12 and fig.numel() == 18
    assert (mtp_targets(torch.arange(FIG_T).view(1, -1), 1) != IGNORE).sum().item() == 5
    # 和 mtp-objective.ts 的 mtpTargets 一样：1 ≤ n < 序列长度
    for n in (0, 6, 1.5):
        with pytest.raises(ValueError, match=f"n = {n} needs 1 ≤ n < 6"):
            mtp_targets(torch.arange(FIG_T).view(1, -1), n)


def test_the_stand_in_layer_is_causal():
    # 改最后一个 token，前面各个位置的主干输出不变，最后一个位置变
    m = parallel_model(2)
    a = m.trunk(m.emb(TOKENS))
    t2 = TOKENS.clone()
    t2[:, -1] = 0
    b = m.trunk(m.emb(t2))
    close(a[:, :-1], b[:, :-1])
    assert (a[:, -1] - b[:, -1]).abs().max().item() > 1e-6


def test_one_head_is_next_token_prediction():
    m = parallel_model(1)
    z = m.trunk(m.emb(TOKENS))
    logits = m.unembed(m.heads[0](z))
    want = F.cross_entropy(logits[:, :-1].flatten(0, 1), TOKENS[:, 1:].flatten())
    close(parallel_loss(m, TOKENS), want)


def test_the_parallel_loss_sums_the_heads_each_averaged_over_its_own_positions():
    m = parallel_model(3)
    z = m.trunk(m.emb(TOKENS))
    want = 0.0
    for i in range(3):
        # 第 i + 1 个头：位置 0 … T − i − 2 预测往后第 i + 1 个 token，用 log_softmax 和 gather 手算
        lp = m.unembed(m.heads[i](z)).log_softmax(-1)[:, : 7 - (i + 1)]
        want = want - lp.gather(-1, TOKENS[:, i + 1 :].unsqueeze(-1)).mean()
    close(parallel_loss(m, TOKENS), want)


def test_the_heads_share_one_unembedding_and_each_has_its_own_layer():
    m = parallel_model(4)
    names = [n for n, _ in m.named_parameters()]
    assert [n for n in names if n.startswith("unembed")] == ["unembed.weight"]
    assert len({id(h.lin.weight) for h in m.heads}) == 4
    # 参数量：嵌入 V·d、主干 2 层、4 个头各一层、一个 V·d 的 unembedding
    layer = 2 * DIM * DIM + DIM
    assert sum(p.numel() for p in m.parameters()) == V * DIM + 2 * layer + 4 * layer + V * DIM
    # 主干的层数是参数：3 层的主干多一层的参数
    assert len(ParallelMTP(V, DIM, 4, trunk_layers=3).trunk) == 3
    assert sum(p.numel() for p in ParallelMTP(V, DIM, 4, trunk_layers=3).parameters()) == V * DIM + 3 * layer + 4 * layer + V * DIM
    # 每个头的损失都有梯度流到同一个 unembedding
    for i in range(4):
        m.zero_grad()
        z = m.trunk(m.emb(TOKENS))
        tg = mtp_targets(TOKENS, 4)
        F.cross_entropy(m.head_logits(z, i).flatten(0, 1), tg[i].flatten(), ignore_index=IGNORE).backward()
        assert m.unembed.weight.grad.abs().sum().item() > 0
        assert m.heads[i].lin.weight.grad.abs().sum().item() > 0
        assert all(m.heads[j].lin.weight.grad is None or m.heads[j].lin.weight.grad.abs().sum().item() == 0 for j in range(4) if j != i)


def test_backward_one_head_at_a_time_gives_the_same_loss_and_gradients_down_to_the_embedding():
    a, b = parallel_model(3), parallel_model(3)
    la = parallel_loss(a, TOKENS)
    la.backward()
    lb = parallel_backward_one_head_at_a_time(b, TOKENS)
    assert abs(la.item() - lb) < 1e-12
    for (name, pa), (_, pb) in zip(a.named_parameters(), b.named_parameters()):
        close(pb.grad, pa.grad)
    # 主干的第一层和嵌入也收到了梯度（主干反传到了底）
    assert b.emb.weight.grad.abs().sum().item() > 0
    assert b.trunk[0].lin.weight.grad.abs().sum().item() > 0


def test_the_sequential_module_joins_h_with_the_embedding_of_the_next_token_and_predicts_two_ahead():
    m = sequential_model(1)
    h = m.trunk(m.emb(TOKENS))
    main = F.cross_entropy(m.out(h[:, :-1]).flatten(0, 1), TOKENS[:, 1:].flatten())
    # 位置 i = 0 … 4：h_i 拼上 x_{i+1} 的嵌入，预测 x_{i+2}（7 个 token 有 5 个这样的位置）
    pos = [i for i in range(7) if i + 2 < 7]
    assert len(pos) == 5
    hk = torch.cat([rms_norm(h[:, pos]), rms_norm(m.emb(TOKENS[:, [i + 1 for i in pos]]))], -1)
    lp = m.out(m.blocks[0](m.proj[0](hk))).log_softmax(-1)
    mtp = -lp.gather(-1, TOKENS[:, [i + 2 for i in pos]].unsqueeze(-1)).mean()
    for lam in (0.3, 0.1):
        close(sequential_loss(m, TOKENS, lam), main + lam * mtp)
    close(sequential_loss(m, TOKENS, 0.0), main)
    # 本页图里的数：6 个 token、深度 1，主模型 5 个目标、MTP 模块 4 个
    assert FIG_DEPTH == 1 and len([i for i in range(FIG_T) if i + 2 < FIG_T]) == 4
    # 和 mtpSeqWeights、mtpSeq 一样：λ 是有限的非负数，深度小于序列长度减 1（7 个 token 时小于 6）
    for lam in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="must be non-negative and finite"):
            sequential_loss(m, TOKENS, lam)
    with pytest.raises(ValueError, match="depth 6 needs 1 ≤ depth < 6"):
        sequential_loss(sequential_model(6), TOKENS, 0.3)


def test_two_modules_chain_and_the_weight_is_lambda_over_the_depth():
    m = sequential_model(2)
    h = m.trunk(m.emb(TOKENS))
    main = F.cross_entropy(m.out(h[:, :-1]).flatten(0, 1), TOKENS[:, 1:].flatten())
    losses = []
    for k in (1, 2):
        # 第 k 个模块在位置 i 上用上一深度的 h_i 和 x_{i+k}，预测 x_{i+k+1}
        pos = [i for i in range(7) if i + k + 1 < 7]
        hk = torch.cat([rms_norm(h[:, pos]), rms_norm(m.emb(TOKENS[:, [i + k for i in pos]]))], -1)
        h = m.blocks[k - 1](m.proj[k - 1](hk))
        lp = m.out(h).log_softmax(-1)
        losses.append(-lp.gather(-1, TOKENS[:, [i + k + 1 for i in pos]].unsqueeze(-1)).mean())
    close(sequential_loss(m, TOKENS, 0.4), main + 0.4 / 2 * (losses[0] + losses[1]))
    # 深度不同的两个模块参数不共享，嵌入和输出头只有一份
    names = [n for n, _ in m.named_parameters()]
    assert [n for n in names if n.startswith(("emb", "out"))] == ["emb.weight", "out.weight"]
    assert len({id(p.weight) for p in m.proj}) == 2
    assert len(SequentialMTP(V, DIM, 2, trunk_layers=1).trunk) == 1


def test_the_mtp_module_gets_no_gradient_at_lambda_zero_and_the_shared_head_gets_both():
    m = sequential_model(1)
    sequential_loss(m, TOKENS, 0.0).backward()
    assert m.proj[0].weight.grad.abs().sum().item() == 0
    g_main = m.out.weight.grad.clone()
    m.zero_grad()
    sequential_loss(m, TOKENS, 0.3).backward()
    assert m.proj[0].weight.grad.abs().sum().item() > 0
    assert (m.out.weight.grad - g_main).abs().sum().item() > 1e-6


def test_rms_norm_scales_each_vector_to_unit_root_mean_square():
    x = torch.tensor([[3.0, 4.0], [1.0, -1.0]], dtype=torch.float64)
    close(rms_norm(x, eps=0.0).pow(2).mean(-1), torch.ones(2, dtype=torch.float64))
    with pytest.raises(AssertionError):
        close(rms_norm(x, eps=1.0).pow(2).mean(-1), torch.ones(2, dtype=torch.float64))


def test_the_memory_numbers_of_the_page():
    # 「面试追问」的计算题：V = 32000、T = 4096、n = 4、d = 4096、2 字节
    one_head = 2 * 4096 * 32000 * 2
    assert one_head == 524_288_000
    trunk = 4096 * 4096 * 2
    assert trunk == 33_554_432
    assert peak_logit_bytes(4096, 32000, 4, 4096, one_at_a_time=False) == 4 * one_head + trunk == 2_130_706_432
    assert peak_logit_bytes(4096, 32000, 4, 4096, one_at_a_time=True) == one_head + trunk == 557_842_432
    # 页面上写到三位有效数字：524 MB、2.10 GB、33.6 MB、2.13 GB、558 MB
    assert [f"{x:.3g}" for x in (one_head, 4 * one_head, trunk, 4 * one_head + trunk, one_head + trunk)] == ["5.24e+08", "2.1e+09", "3.36e+07", "2.13e+09", "5.58e+08"]
    # bytes_per 和 n 都用到了
    assert peak_logit_bytes(10, 7, 3, 5, False, bytes_per=4) == 3 * 2 * 10 * 7 * 4 + 10 * 5 * 4
    # 和 mtpPeak 一样：n 是正整数，一个头一个头地反传时也检查
    with pytest.raises(ValueError, match="n = 0 must be a positive integer"):
        peak_logit_bytes(10, 7, 0, 5, True)
```

模型都用固定的种子、`.double()` 换成 float64，比较用 `rtol=0`、`atol=1e-12`（理由写在文件开头的注释里）。对照都是按位置列表、`log_softmax` 和 `gather` 手算的，不调用被测的函数。一个头一个头地反传和一起反传比的是损失和每个参数的梯度（一直到嵌入）。每个参数都有一条断言用到：`n`（1 个头等于下一个 token 的交叉熵，3 个、4 个头）、`trunk_layers`（3 层的主干多一层的参数）、`depth`（1 和 2）、`lam`（0、0.1、0.3、0.4）、`eps`（0 和 1）、`one_at_a_time` 和 `bytes_per`。每个守卫在已有的测试里钉了坏值：`n` 取 0、6、1.5，`lam` 取 −0.1、nan、inf，深度 6（7 个 token），`peak_logit_bytes` 的 `n` 取 0。页面上的数也锁住：图里的 12、5、4 个目标，计算题的 524 MB、2.10 GB、33.6 MB、2.13 GB、558 MB。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/pretraining/test_mtp_objective.py`
Expected：`ModuleNotFoundError: No module named 'mtp_objective'`，`1 error during collection`。

- [ ] **Step 3: 解法**

新建 `solutions/pretraining/mtp_objective.py`：

```python
"""多 token 预测作为训练目标：每个头的目标、Gloeckle 等的 n 个并行的头（共享主干和 unembedding）、一个头一个头地反传、
DeepSeek-V3 的顺序模块（拼上下一个 token 的嵌入，共享嵌入和输出头）和它的损失权重 λ/(n − 1)，CPU 上的 PyTorch。
主干和头里的「Transformer 层」用一个因果的前缀平均加残差 MLP 代替，只为了让位置之间有因果的信息流。
测试里用 model.double() 换成 float64。"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

IGNORE = -100
# 本页图里的序列长度和头数（src/lib/mtp-objective.ts）
FIG_T, FIG_N, FIG_DEPTH = 6, 3, 1


class Block(nn.Module):
    """一层「Transformer」的替身：位置 t 只看 1 … t 的前缀平均，再加一个残差 MLP。"""

    def __init__(self, d):
        super().__init__()
        self.lin = nn.Linear(2 * d, d)

    def forward(self, h):
        steps = torch.arange(1, h.shape[1] + 1, dtype=h.dtype).view(1, -1, 1)
        prefix = h.cumsum(1) / steps
        return h + torch.tanh(self.lin(torch.cat([h, prefix], -1)))


# @region:main
def mtp_targets(tokens, n):
    # @step:1 第 i 个头（i = 1 … n）在位置 t 上的目标是 x_{t+i}；越过序列末尾的位置不算损失
    b, t = tokens.shape
    if not (isinstance(n, int) and 1 <= n < t):
        raise ValueError(f"n = {n} needs 1 ≤ n < {t}")
    out = torch.full((n, b, t), IGNORE, dtype=torch.long)
    for i in range(1, n + 1):
        # ⚠️ 往后错 i 位；错成 i − 1 位，第 1 个头就在抄输入里已经有的 token
        out[i - 1, :, : t - i] = tokens[:, i:]  # @hl:target
    return out


class ParallelMTP(nn.Module):
    # @step:2 Gloeckle 等：共享的主干给出 z，n 个独立的头各一层，再经过同一个 unembedding
    def __init__(self, vocab, d, n, trunk_layers=2):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.trunk = nn.Sequential(*[Block(d) for _ in range(trunk_layers)])
        self.heads = nn.ModuleList([Block(d) for _ in range(n)])
        self.unembed = nn.Linear(d, vocab, bias=False)

    def head_logits(self, z, i):
        return self.unembed(self.heads[i](z))  # @hl:shared


def head_loss(model, z, targets, i):
    logits = model.head_logits(z, i)
    return F.cross_entropy(logits.flatten(0, 1), targets[i].flatten(), ignore_index=IGNORE)


def parallel_loss(model, tokens):
    # @step:3 损失是 n 个头的交叉熵直接相加，每个头在自己有目标的位置上平均
    z = model.trunk(model.emb(tokens))
    tg = mtp_targets(tokens, len(model.heads))
    return sum(head_loss(model, z, tg, i) for i in range(len(model.heads)))


def parallel_backward_one_head_at_a_time(model, tokens):
    # @step:4 先算完主干；z 断开以后一个头一个头地前向、反传，这个头的 logits 和梯度用完就释放
    z = model.trunk(model.emb(tokens))
    z_leaf = z.detach().requires_grad_(True)
    tg = mtp_targets(tokens, len(model.heads))
    total = 0.0
    for i in range(len(model.heads)):
        loss = head_loss(model, z_leaf, tg, i)
        loss.backward()  # @hl:head
        total += loss.item()
    # 💡 各个头对 z 的梯度累加在 z_leaf.grad 里，主干只反传一次
    z.backward(z_leaf.grad)  # @hl:trunk
    return total


def rms_norm(x, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


class SequentialMTP(nn.Module):
    # @step:5 DeepSeek-V3：depth = n − 1 个顺序的模块，第 k 个有自己的投影 M_k 和一个块，嵌入和输出头和主模型共享
    def __init__(self, vocab, d, depth, trunk_layers=2):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.trunk = nn.Sequential(*[Block(d) for _ in range(trunk_layers)])
        self.out = nn.Linear(d, vocab, bias=False)
        self.proj = nn.ModuleList(
            [nn.Linear(2 * d, d, bias=False) for _ in range(depth)]
        )
        self.blocks = nn.ModuleList([Block(d) for _ in range(depth)])


def sequential_loss(model, tokens, lam):
    t, depth = tokens.shape[1], len(model.blocks)
    if not 1 <= depth < t - 1:
        raise ValueError(f"depth {depth} needs 1 ≤ depth < {t - 1}")
    if not (lam >= 0 and math.isfinite(lam)):
        raise ValueError(f"λ = {lam} must be non-negative and finite")
    h = model.trunk(model.emb(tokens))
    main = F.cross_entropy(model.out(h[:, :-1]).flatten(0, 1), tokens[:, 1:].flatten())
    mtp = 0.0
    for k in range(1, depth + 1):
        # @step:6 位置 i 上把上一深度的 h_i 和 x_{i+k} 的嵌入拼起来，过 M_k 和块，用共享的输出头预测 x_{i+k+1}
        e = model.emb(tokens[:, k : t - 1])  # @hl:embed
        hk = torch.cat([rms_norm(h[:, : t - 1 - k]), rms_norm(e)], -1)
        h = model.blocks[k - 1](model.proj[k - 1](hk))
        logits = model.out(h)
        mtp = mtp + F.cross_entropy(logits.flatten(0, 1), tokens[:, k + 1 :].flatten())
    # @step:7 主模型的交叉熵加上 λ/(n − 1) 乘各深度之和（式 25）；推理时可以把模块整个扔掉
    return main + lam / depth * mtp  # @hl:weight
# @endregion


def peak_logit_bytes(seq_len, vocab, n, d, one_at_a_time, bytes_per=2):
    """一条序列上同时放着的 logits 和它们的梯度，加上主干输出的梯度（字节）：一起反传 n 份，一个头一个头地反传 1 份。"""
    if not (isinstance(n, int) and n >= 1):
        raise ValueError(f"n = {n} must be a positive integer")
    heads = 1 if one_at_a_time else n
    return heads * 2 * seq_len * vocab * bytes_per + seq_len * d * bytes_per
```

区域里最长的一行代码 91 列（`head_loss` 的 return），最长的注释 76 列（汉字按两列算；行尾的 `# @hl` 标记和 `# @step` 那一行不算），1280 下代码框不横向滚动（Step 12 用 `pre-scroll.mjs` 核对）。`Block` 放在区域外：它只是一层 Transformer 的替身（位置 $t$ 只看前缀的平均），页面上不显示，「手撕」那一段写了它和 `IGNORE` 是什么、在哪个文件里。守卫放在函数开头取出 `t`、`depth` 的那一行下面，不在 ⚠️ / 💡 注释和它解释的那一行之间。注释和代码里 DeepSeek-V3 的深度写 `depth` 或 $n - 1$，不写 $D$。

- [ ] **Step 4: 跑测试，确认通过（两种 Python）**

Run: `npm run test:py -- solutions/pretraining/test_mtp_objective.py`
Expected：`11 passed`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest solutions/pretraining/test_mtp_objective.py`（在仓库根目录跑；没有这个 venv 就跳过，在报告里说）
Expected：`11 passed`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/pretraining/test_mtp_objective.py -q -o addopts=`，看到失败后恢复（先 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`，再 `cp solutions/pretraining/mtp_objective.py .superpowers/sdd/11c-logs/bak/mtp_objective.py.bak`，看完 `cp` 回来，再 `cmp`）：

1. `out[i - 1, :, : t - i] = tokens[:, i:]  # @hl:target` 改成 `out[i - 1, :, : t - i + 1] = tokens[:, i - 1 :]  # @hl:target`（目标错成 i − 1 位）：`3 failed`
2. `for i in range(1, n + 1):` 改成 `for i in range(1, n):`（少一个头的目标）：`5 failed`
3. `return self.unembed(self.heads[i](z))  # @hl:shared` 改成 `return self.unembed(self.heads[0](z))  # @hl:shared`（每个头都用第一个头）：`2 failed`
4. `self.heads = nn.ModuleList([Block(d) for _ in range(n)])` 改成 `self.heads = nn.ModuleList([Block(d)] * n)`（n 个头共用一层）：`1 failed`
5. `self.unembed = nn.Linear(d, vocab, bias=False)` 改成 `self.unembed = nn.Linear(d, vocab, bias=True)`（unembedding 多了偏置）：`1 failed`
6. `return sum(head_loss(model, z, tg, i) for i in range(len(model.heads)))` 改成 `return sum(head_loss(model, z, tg, i) for i in range(len(model.heads))) / len(model.heads)`（各个头取平均而不是相加）：`2 failed`
7. `F.cross_entropy(logits.flatten(0, 1), targets[i].flatten(), ignore_index=IGNORE)` 改成 `F.cross_entropy(logits.flatten(0, 1), targets[i].clamp_min(0).flatten())`（越过末尾的位置当作 token 0 算损失）：`2 failed`
8. `z.backward(z_leaf.grad)  # @hl:trunk` 改成 `pass  # @hl:trunk`（主干收不到梯度）：`1 failed`
9. `z_leaf = z.detach().requires_grad_(True)` 改成 `z_leaf = z`（不断开，每个头都反传整个主干）：`1 failed`
10. `total += loss.item()` 改成 `total = loss.item()`（只留最后一个头的损失）：`1 failed`
11. `e = model.emb(tokens[:, k : t - 1])  # @hl:embed` 改成 `e = model.emb(tokens[:, k + 1 :])  # @hl:embed`（拼上的是答案自己的嵌入）：`2 failed`
12. `hk = torch.cat([rms_norm(h[:, : t - 1 - k]), rms_norm(e)], -1)` 改成 `hk = torch.cat([h[:, : t - 1 - k], e], -1)`（拼之前不归一化）：`2 failed`
13. `mtp = mtp + F.cross_entropy(logits.flatten(0, 1), tokens[:, k + 1 :].flatten())` 改成 `mtp = mtp + F.cross_entropy(logits.flatten(0, 1), tokens[:, k : t - 1].flatten())`（模块预测它拼进来的那个 token）：`2 failed`
14. `h = model.blocks[k - 1](model.proj[k - 1](hk))` 改成 `h = model.blocks[0](model.proj[0](hk))`（每个深度都用第一个模块）：`1 failed`
15. `return main + lam / depth * mtp  # @hl:weight` 改成 `return main + lam * mtp  # @hl:weight`（每个深度都乘 λ）：`1 failed`
16. `return main + lam / depth * mtp  # @hl:weight` 改成 `return (1 - lam) * main + lam / depth * mtp  # @hl:weight`（主模型乘 1 − λ）：`2 failed`
17. `return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)` 改成 `return x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + eps)`（按平方和归一化）：`1 failed`
18. `return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)` 改成 `return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)`（不管 `eps`）：`1 failed`
19. `[nn.Linear(2 * d, d, bias=False) for _ in range(depth)]` 改成 `[nn.Linear(2 * d, d, bias=False)] * depth`（各个深度共用一个投影）：`1 failed`
20. `prefix = h.cumsum(1) / steps` 改成 `prefix = h.mean(1, keepdim=True).expand_as(h)`（替身层看到了后文）：`1 failed`
21. `heads = 1 if one_at_a_time else n` 改成 `heads = n if one_at_a_time else 1`（两种做法对调）：`1 failed`
22. `return heads * 2 * seq_len * vocab * bytes_per + seq_len * d * bytes_per` 改成 `return heads * seq_len * vocab * bytes_per + seq_len * d * bytes_per`（没算 logits 的梯度）：`1 failed`
23. `return heads * 2 * seq_len * vocab * bytes_per + seq_len * d * bytes_per` 改成 `return heads * 2 * seq_len * vocab * bytes_per`（没算主干输出的梯度）：`1 failed`
24. `FIG_T, FIG_N, FIG_DEPTH = 6, 3, 1` 改成 `FIG_T, FIG_N, FIG_DEPTH = 6, 2, 1`（图里两个头）：`1 failed`

第 1、2 条是目标错位和少一个头，第 3 到 5 条是头和 unembedding 的共享方式，第 6、7 条是各个头取平均和越过末尾的位置也算损失，第 8 到 10 条是一个头一个头地反传时主干不反传、不断开和只留最后一个头的损失，第 11 到 14 条是顺序模块拼错嵌入、不归一化、预测错位和各个深度共用一个模块，第 15、16 条是权重，第 17、18 条是 RMSNorm，第 19 条是各个深度共用投影，第 20 条是替身层看到了后文，第 21 到 24 条是显存的字节数和图里的头数。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/mtp-objective.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'pretraining/mtp-objective/';
const FIG = 'figure.viz-stepper';
const CODE = 'figure.ac';
const TITLE = '「多 token 预测作为训练目标」那一页';
const TITLES = ['下一个 token', '并行的头（Gloeckle 等，n = 3）', '顺序的模块（DeepSeek-V3，深度 1）', '损失的权重', '一个头一个头地反传'];
/** 每个 key 在哪一步看、代码里那一行的字、图里挂了几个元素 */
const KEYS = {
  target: { step: 1, line: 'out[i - 1, :, : t - i] = tokens[:, i:]', n: 4 },
  shared: { step: 1, line: 'return self.unembed(self.heads[i](z))', n: 2 },
  embed: { step: 2, line: 'e = model.emb(tokens[:, k : t - 1])', n: 2 },
  weight: { step: 3, line: 'return main + lam / depth * mtp', n: 7 },
  head: { step: 4, line: 'loss.backward()', n: 5 },
  trunk: { step: 4, line: 'z.backward(z_leaf.grad)', n: 3 },
} as const;

/** 按按钮：触屏上点按，免得鼠标停在带 data-hl 的元素上触发悬停高亮 */
async function press(button: Locator, mobile: boolean) {
  if (mobile) await button.tap();
  else await button.click();
}

/** 打开页面，从第 1 步往后走 n 步 */
async function stepTo(page: Page, n: number, mobile = false) {
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  const next = fig.getByRole('button', { name: '下一步 →' });
  for (let i = 0; i < n; i++) await press(next, mobile);
  await expect(fig.locator('.viz-stepper__count')).toHaveText(`${n + 1} / 5`);
  return fig;
}

/** 第 row 行里写的字 */
const row = (fig: Locator, r: number) => fig.locator(`.mtx__row[data-row="${r}"] .mtx__v`);

test('the stepper: next-token prediction, three parallel heads, a sequential module of depth 1, the loss weights and the logits held at once', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await stepTo(page, 0);
  const next = fig.getByRole('button', { name: '下一步 →' });
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  const text = fig.locator('.viz-stepper__text');

  await expect(fig.locator('.viz-stepper__title')).toHaveText(TITLES[0]);
  await expect(fig.locator('rect.mtx__in')).toHaveCount(6);
  await expect(fig.locator('.mtx__inrow .mtx__v')).toHaveText(['x₁', 'x₂', 'x₃', 'x₄', 'x₅', 'x₆']);
  await expect(fig.locator('rect.mtx__cell')).toHaveCount(5);
  await expect(fig.locator('rect.mtx__none')).toHaveCount(1);
  await expect(row(fig, 0)).toHaveText(['x₂', 'x₃', 'x₄', 'x₅', 'x₆']);
  await expect(v('targets')).toHaveText('5');
  await expect(text).toContainText('6 个位置里 5 个有目标');

  await next.click();
  await expect(fig.locator('.viz-stepper__title')).toHaveText(TITLES[1]);
  await expect(fig.locator('rect.mtx__cell')).toHaveCount(12);
  await expect(fig.locator('rect.mtx__none')).toHaveCount(6);
  await expect(row(fig, 1)).toHaveText(['x₃', 'x₄', 'x₅', 'x₆']);
  await expect(row(fig, 2)).toHaveText(['x₄', 'x₅', 'x₆']);
  await expect(fig.locator('.mtx__name')).toHaveText(['输入', '头 1', '头 2', '头 3']);
  await expect(v('targets')).toHaveText('12');
  await expect(v('shared')).toHaveText('3 个头共用 1 个');
  await expect(text).toContainText('18 格里 12 格有目标；头 1 就是下一个 token 预测。');

  await next.click();
  await expect(fig.locator('.viz-stepper__title')).toHaveText(TITLES[2]);
  await expect(fig.locator('.mtx__name')).toHaveText(['输入', '主模型', '拼上的嵌入', 'MTP 模块 1']);
  await expect(row(fig, 1)).toHaveText(['x₂', 'x₃', 'x₄', 'x₅']);
  await expect(row(fig, 2)).toHaveText(['x₃', 'x₄', 'x₅', 'x₆']);
  await expect(fig.locator('rect.mtx__emb')).toHaveCount(4);
  await expect(v('targets')).toHaveText('5 + 4 = 9');
  await expect(v('embed')).toHaveText('x₂ 到 x₅');
  await expect(text).toContainText('深度 1 就是本页的 n = 2。');

  await next.click();
  await expect(fig.locator('.viz-stepper__title')).toHaveText(TITLES[3]);
  await expect(fig.locator('rect.mtx__in')).toHaveCount(0);
  expect(await fig.locator('rect.mtx__bar').evaluateAll((rs) => rs.map((r) => r.getAttribute('width')))).toEqual(['240', '240', '240', '240', '72', '24']);
  await expect(fig.locator('.mtx__head')).toHaveText(['Gloeckle 等，n = 3', 'DeepSeek-V3，深度 1']);
  await expect(v('weight')).toHaveText('0.3 → 0.1');
  await expect(text).toContainText('λ 前 10T token 是 0.3、后 4.8T token 是 0.1。');

  await next.click();
  await expect(fig.locator('.viz-stepper__title')).toHaveText(TITLES[4]);
  expect(await fig.locator('.mtx__mem').evaluateAll((gs) => gs.map((g) => g.getAttribute('data-logits')))).toEqual(['3', '1']);
  await expect(fig.locator('rect.mtx__logits')).toHaveCount(4);
  await expect(fig.locator('rect.mtx__trunk')).toHaveCount(2);
  await expect(v('head')).toHaveText('3 份 → 1 份');
  await expect(v('trunk')).toHaveText('d 维');
  await expect(text).toContainText('峰值从 nV + d 降到 V + d（2404.19737 §2）。');
  await expect(next).toHaveAttribute('aria-disabled', 'true');
  expect(errors).toEqual([]);
});

test('each linked line of the code lights its part of the figure at its step', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  for (const [key, k] of Object.entries(KEYS)) {
    const fig = await stepTo(page, k.step, mobile);
    const line = page.locator(`${CODE} .ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(k.line);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(fig.locator('[data-hl-on]'), key).toHaveCount(k.n);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(k.n + 1);
  }
});

test('pointing at the cells, the shared unembedding, an embedding, a bar, the logits and the trunk lights its line; the empty cells, the inputs and the labels take no pointer', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  for (const [step, sel, key] of [
    [1, 'rect.mtx__cell', 'target'],
    [1, 'rect.mtx__shared', 'shared'],
    [2, 'rect.mtx__emb', 'embed'],
    [3, 'rect.mtx__bar', 'weight'],
    [4, 'rect.mtx__logits', 'head'],
    [4, 'rect.mtx__trunk', 'trunk'],
  ] as const) {
    const fig = await stepTo(page, step, mobile);
    const el = fig.locator(sel).first();
    await el.scrollIntoViewIfNeeded();
    await point(el, mobile);
    await expect(lit, key).toContainText(KEYS[key].line);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(KEYS[key].n + 1);
  }
  const fig = await stepTo(page, 1, mobile);
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  for (const sel of ['rect.mtx__none', 'rect.mtx__in', '.mtx__v', '.mtx__name']) expect(await pe(fig.locator(sel).first()), sel).toBe('none');
  // 格子里的字不接指针：点在字上，落到的是下面的格子
  await fig.locator('.mtx__row[data-row="0"]').scrollIntoViewIfNeeded();
  const box = (await fig.locator('.mtx__row[data-row="0"] .mtx__v').first().boundingBox())!;
  const hit = await page.evaluate(([x, y]) => document.elementFromPoint(x, y)?.getAttribute('class'), [box.x + box.width / 2, box.y + box.height / 2]);
  expect(hit).toBe('mtx__cell');
});

test('the code is the hand-written solution of the page, and the page has five questions with one 手撕', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/pretraining/mtp_objective.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def mtp_targets(tokens, n):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(8); // 7 个 @step，加上第 1 步之前 mtp_targets 的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(6);
  await expect(code).toContainText('def parallel_backward_one_head_at_a_time(model, tokens):');
  await expect(code).toContainText('def sequential_loss(model, tokens, lam):');
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  for (const type of ['概念', '计算', '对比', '开放', '手撕'])
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="对比"] .qi__q')).toContainText(/^对照本页「图示」一节，/);
  await expect(page.locator('#interview .qi[data-type="对比"] .answer__body')).toContainText('在图上看。');
  const article = page.locator('.prose');
  for (const t of [
    '这是投机解码的事，见「Medusa、EAGLE 与 MTP：自带的草稿头」那一页。本页只讲它作为训练目标的那一面。',
    '用老师的整个分布当目标，是另一种让每个位置的训练信号更密的办法，见「预训练蒸馏：用老师的 logits 训小模型」那一页。',
  ])
    await expect(article).toContainText(t);
  // 缩写表的 MTP 改指本页
  await expect(page.locator('#gl-mtp')).toHaveCount(1);
  await expect(page.locator('#gl-mtp .gl-pop__link')).toHaveCount(0); // 当前页就是详解
});

test('the cells and the logits take the accent, the embeddings and the trunk green, the empty cells --text-2, in dark mode and again in light mode', async ({ page }) => {
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  for (const scheme of ['dark', 'light'] as const) {
    // 主题在加载时定，所以换了配色要重新打开页面
    await page.emulateMedia({ colorScheme: scheme });
    let fig = await stepTo(page, 1);
    const accent = await tokenColor(page, '--accent');
    expect(await style(fig.locator('rect.mtx__cell').first(), 'stroke'), scheme).toBe(accent);
    expect(await style(fig.locator('rect.mtx__none').first(), 'stroke'), scheme).toBe(await tokenColor(page, '--text-2'));
    expect(await style(fig.locator('rect.mtx__shared'), 'stroke'), scheme).toBe(accent);
    expect(await style(fig.locator('[data-v="targets"]'), 'color'), scheme).toBe(accent);
    fig = await stepTo(page, 2);
    expect(await style(fig.locator('rect.mtx__emb').first(), 'stroke'), scheme).toBe(await tokenColor(page, '--ok'));
    fig = await stepTo(page, 3);
    expect(await style(fig.locator('rect.mtx__bar').first(), 'fill'), scheme).toBe(accent);
    fig = await stepTo(page, 4);
    expect(await style(fig.locator('rect.mtx__logits').first(), 'stroke'), scheme).toBe(accent);
    expect(await style(fig.locator('rect.mtx__trunk').first(), 'stroke'), scheme).toBe(await tokenColor(page, '--ok'));
  }
});

test('the figure fits at every step, medusa-eagle-mtp and pretraining-distillation list it, and it is the ninth page of the module', async ({ page }) => {
  test.slow();
  const fig = await stepTo(page, 0);
  const next = fig.getByRole('button', { name: '下一步 →' });
  for (let s = 0; s < 5; s++) {
    if (s > 0) await next.click();
    await expectFiguresFit(page);
    // 字和框都在画板里（左右留 1.5、上下留 0.5 个单位：getBBox 的高度含字体的上下留白）
    const out = await fig.locator('.mtx svg').evaluate((svg: SVGSVGElement) => {
      const vb = svg.viewBox.baseVal;
      return [...svg.querySelectorAll<SVGGraphicsElement>('text, rect')]
        .filter((t) => {
          const b = t.getBBox();
          return b.x < vb.x + 1.5 || b.y < vb.y + 0.5 || b.x + b.width > vb.x + vb.width - 1.5 || b.y + b.height > vb.y + vb.height - 0.5;
        })
        .map((t) => t.textContent || t.getAttribute('class'));
    });
    expect(out, `step ${s + 1}`).toEqual([]);
  }
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['medusa-eagle-mtp', 'pretraining-distillation']);
  await page.goto('inference/medusa-eagle-mtp/');
  await expect(page.locator('#related a[href$="pretraining/mtp-objective/"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-qid="draft-heads-mtp"]')).toContainText(`它作为训练目标的收益、代价和实现，见${TITLE}。`);
  await page.goto('pretraining/pretraining-distillation/');
  await expect(page.locator('#related a[href$="pretraining/mtp-objective/"]')).toHaveCount(1);
  await page.goto('pretraining/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(7, 9)).toEqual(['pretraining-distillation', 'mtp-objective']);
  await expect(page.locator('article[data-topic="mtp-objective"]')).toContainText('5 道面试题 · 含手撕');
});
```

`[data-hl-on]` 的个数按 Task 3 的结构数：`target` 在第 2 步是 3 行格子和一行读数（4 个）；`shared`、`embed` 各是一组框和一行读数（2 个）；`weight` 是 6 根条和一行读数（7 个）；`head` 是 4 个 logits 的框和一行读数（5 个）；`trunk` 是 2 个框和一行读数（3 个）；各加上代码一行。格子里的字不接指针：用 `elementFromPoint` 查第 1 行第一个字的中心落到的是下面的格子。配色那条在暗色和亮色下各打开一次页面（主题在加载时定），查格子、logits、共享的 unembedding 和条是主色，嵌入和主干的梯度是 `--ok`，虚线框是 `--text-2`。

- [ ] **Step 7: 跑 E2E，确认失败**

这一步在写页面、改别的页面和缩写表之前跑。

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/mtp-objective.spec.ts`
Expected：`107 page(s) built`；`12 failed`（页面还不存在）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/pretraining/mtp-objective.mdx`：

````markdown
---
title: 多 token 预测作为训练目标
module: pretraining
order: 9
summary: 普通的预训练每个位置只预测下一个 token；多 token 预测（MTP）让每个位置再预测后面几个 token，把损失加在一起，推理时多出来的部分可以扔掉，也可以当投机解码的草稿。Gloeckle 等在共享的主干上接 n 个并行的头，13B 的代码模型在 HumanEval 上的 pass@1 从 14.1 升到 15.8，小模型反而变差，7B 在自然语言的选择题式基准上不涨。DeepSeek-V3 用一个顺序的模块、保留因果链，权重 λ 从 0.3 降到 0.1，消融里大多数基准变好、不是全部。一起反传时 n 份 logits 同时在显存里，一个头一个头地反传把峰值从 nV + d 降到 V + d。它为什么有用，作者自己说是猜测。
keyPoints:
  - 'Gloeckle 等（2404.19737 §2）：共享的主干后面接 $n$ 个独立的头（各一层 Transformer），共用一个 unembedding，第 $i$ 个头预测往后第 $i$ 个 token，损失是 $n$ 个交叉熵之和；加 $n - 1$ 层头就从主干去掉 $n - 1$ 层，参数量不变。7B 在 200B 个代码 token 上 $n = 4$ 最好（`APPS/Intro` 上是 $n = 6$），按字节训练时 $n = 8$ 最好'
  - 'Gloeckle 等（2404.19737）的 6 个规模（0.3B 到 13B，3B 及以下训 91B 个代码 token，7B、13B 训 209.7B 个）里小模型变差、大模型变好：13B、$n = 4$ 的 pass@1 在 `HumanEval` 上从 14.1 到 15.8、`MBPP` 上从 26.0 到 30.5，即摘要说的相对多解出 12%、17% 的题（表 S7）。7B 在 200B 个自然语言 token 上训练，选择题式的基准上 $n = 2$ 持平、$n = 4$ 略降（§3.7）'
  - 'DeepSeek-V3（2412.19437 §2.2）：深度 1 的顺序模块（本页的 $n = 2$），把主模型在位置 $t$ 的表示和 $x_{t+1}$ 的嵌入各自归一化后拼起来，过一个投影和一个 Transformer 块，用共享的输出头预测 $x_{t+2}$；MTP 的交叉熵乘 $\lambda$ 加到主模型的交叉熵上，$\lambda$ 前 10T token 是 0.3、后 4.8T token 是 0.1（§4.2）。§4.5.1 的消融（15.7B 的 MoE 训 1.33T token，228.7B 的训 540B token）里大多数基准变好，大的那个 `MMLU` 从 67.5 降到 66.6'
  - '显存：一起反传时 $n$ 个头的 logits 和它们的梯度（每份是序列长度乘 $V$）同时在显存里；先算主干，再一个头一个头地前向、反传，把梯度累加在主干的输出上，峰值从 $O(nV + d)$ 降到 $O(V + d)$（2404.19737 §2）。论文说这不增加运行时间，它自己的表 S5 里训练时间是只预测下一个 token 的 1.02 到 1.22 倍，作者归因于并行方式没有实现好'
  - '为什么有用，Gloeckle 等（2404.19737）把 §5 叫作「Some speculation」：多 token 预测按一个 token 和后文的相关程度给它加权，在一个计数的玩具模型里，后文取决于它的选择点得到 $n(n+1)/2$ 的权重，其余得到 $n$；$n = 2$ 时损失里 $I(X;Y)$ 的权重是只预测下一个 token 时的 2 倍。1.3B、3B 的课程（2505.22757）在子词模型上没有超过只预测下一个 token'
stats:
  - { value: "14.1 → 15.8", label: "Gloeckle 等 13B 的代码模型在 HumanEval 上的 pass@1，只预测下一个 token 和 n = 4（209.7B 个代码 token，2404.19737 表 S7）；摘要写成相对多解出 12% 的题" }
  - { value: "20.7 → 26.8", label: "DeepSeek-V3 的消融里 15.7B 的 MoE（1.33T token）加上深度 1 的 MTP 模块，HumanEval 的 pass@1（2412.19437 表 4）；推理时模块扔掉，两边的推理成本一样" }
  - { value: "nV + d → V + d", label: "一个头一个头地反传以后，一个位置上峰值显存里的 logits、它们的梯度和主干的梯度（2404.19737 §2）" }
questions:
  - id: mtp-obj-loss
    type: 概念
    q: 多 token 预测的损失怎么写？Gloeckle 等的并行头和 DeepSeek-V3 的顺序模块各预测什么、哪些参数共享？推理时这些头和模块怎么处理？
    a: |
      - **损失。** 只预测下一个 token 时，位置 $t$ 的损失是 $-\log p_\theta(x_{t+1} \mid x_{\le t})$。多 token 预测让每个位置一共预测 $n$ 个 token，Gloeckle 等（2404.19737 §2）假设它们在给定主干的表示 $z_t$ 时独立，损失写成
        $$
        \mathcal L_n = -\sum_t \sum_{i=1}^{n} \log p_\theta(x_{t+i} \mid z_t)
        $$
        第 $i = 1$ 项就是下一个 token 的损失。
      - **并行的头。** 共享的主干 $f_s$ 给出 $z_t$，$n$ 个独立的头 $f_{h_i}$ 各是一层 Transformer，再共用一个 unembedding $f_u$：$p_\theta(x_{t+i} \mid x_{\le t}) = \mathrm{softmax}(f_u(f_{h_i}(z_t)))$。头之间互不读取。为了和只预测下一个 token 的模型比，加 $n - 1$ 层头就从主干去掉 $n - 1$ 层（§3）。按字节训练的模型是例外，每个头有自己的 unembedding（表 S13 的说明）。
      - **顺序的模块。** DeepSeek-V3（2412.19437 §2.2）说它和 Gloeckle 等不同，按顺序预测、在每个深度保留完整的因果链：第 $k$ 个模块把上一深度在位置 $t$ 的表示和 $x_{t+k}$ 的嵌入各自做 RMSNorm、拼起来，乘上 $d \times 2d$ 的投影 $M_k$，过一个 Transformer 块，再用共享的输出头预测 $x_{t+k+1}$。嵌入层和输出头都和主模型共享。DeepSeek-V3 的深度是 1，即本页的 $n = 2$。
      - **RL 阶段。** Wang 等（2605.28184）说现在的 RL 做法把 MTP 的梯度断开，因为一起训会让效果变差；他们把 MTP 每一步对 RL 目标的影响拆成一阶的相关项和二阶的惩罚项（这是一个下界的分解），按对数概率在线校准 MTP 的系数，在 6 个数学竞赛基准上和断开梯度的做法持平或更好。
      - **推理时。** 两种都可以只留下一个 token 的那部分：DeepSeek-V3 说 MTP 主要是为了让主模型更好，推理时可以直接扔掉模块，主模型照常工作，也可以拿来做投机解码（§2.2），§5.4.3 说第二个 token 的接受率在 85% 到 90%，每秒生成的 token 数是原来的 1.8 倍（没写硬件和 batch）。Gloeckle 等的 7B、预测 4 个 token 的模型用其余的头做自投机，代码上快 3.0 倍、文本上 2.7 倍（§3.2，greedy，batch 42）。草稿怎样验证、树怎样搭，见「Medusa、EAGLE 与 MTP：自带的草稿头」那一页。

      **追问：留下来当草稿的 MTP 头，推理时有没有代价？** 2026 年的 2607.21535（单作者，只看了摘要）讲的是长上下文里的推理成本。摘要说，它每一步草稿都对整个 KV cache 做完整的 attention，而混合结构的目标模型只有 9% 到 25% 的层保留完整的 attention；在难的、接受率低的负载上，深的原生 MTP 草稿反而比不做投机还慢。摘要说，把草稿头的 attention 换成窗口的，不用训练，在两类混合结构的三个模型上、单卡、100 万的上下文里，每一步解码比原生 MTP 快 1.28 到 1.44 倍。
  - id: mtp-obj-compare
    type: 对比
    q: 对照本页「图示」一节，只预测下一个 token、$n$ 个并行的头、深度 1 的顺序模块，三者每个位置的目标、多出来的参数、损失的权重和推理时的用法有什么不同？
    a: |
      - **只预测下一个 token。** 位置 $t$ 的目标是 $x_{t+1}$，一个输出头。$T$ 个 token 的序列有 $T - 1$ 个目标。
      - **$n$ 个并行的头（Gloeckle 等）。** 位置 $t$ 上第 $i$ 个头预测 $x_{t+i}$，头 $i$ 有 $T - i$ 个目标。多出来的是 $n - 1$ 层头，从主干里去掉同样多的层，总参数不变；unembedding 只有一个。$n$ 个交叉熵直接相加。头只读主干在位置 $t$ 的表示，看不到 $x_{t+1}, \dots, x_{t+i-1}$，所以预测的是这几个 token 的边缘分布。推理时只用第 1 个头，其余的头可以做自投机的草稿。
      - **深度 1 的顺序模块（DeepSeek-V3）。** 主模型照常预测 $x_{t+1}$；模块在位置 $t$ 上拼上 $x_{t+1}$ 的真实嵌入，预测 $x_{t+2}$，是条件在 $x_{t+1}$ 上的分布。多出来的是投影 $M_1$ 和一个 Transformer 块，嵌入和输出头共享；主干一层不少，参数比主模型多。MTP 的交叉熵乘 $\lambda$（0.3，后来 0.1）加到主模型上。推理时模块可以扔掉，也可以当猜第二个 token 的草稿。
      - **在图上看。** 6 个 token 的序列：只预测下一个 token 是 5 个目标；3 个并行的头是 18 格里 12 格（头 1、2、3 各 5、4、3 个）；深度 1 的顺序模块是主模型 5 个加模块 4 个，共 9 个，模块的 4 格各拼上 $x_2$ 到 $x_5$ 的嵌入。第 4 步的条：并行的头各是 1，顺序模块是 1 和 0.3、0.1。第 5 步：一起反传时同时放着 3 份 logits，一个头一个头地反传时 1 份。
      - **两种做法各自的说法。** Gloeckle 等的收益集中在大模型和代码上（见本页「面试追问」一节里讲规模和任务的那道题）；DeepSeek-V3 的消融在 15.7B 和 228.7B 两个 MoE（Mixture of Experts，混合专家）模型上，大多数基准变好（2412.19437 表 4）。两组实验的模型、数据和基线都不同，不能直接说哪种结构更好。

      **追问：多出来的参数能不能再少？** 2026 年的 LightMTP（2610.06031，4 位作者，只看了摘要）：摘要说，现有的 MTP 方法常常引入大量新参数、下游的提升有限，它从模型自己的隐状态里自举出未来 token 的表示，最多多 1% 的参数，在一般的语言建模基准上保持得更好，在规划、代码和推理上「得到相近的收益」。摘要没写模型大小和 token 数，也没说和谁相近。
  - id: mtp-obj-scale
    type: 开放
    q: 多 token 预测对什么规模、什么任务有用？作者怎样解释它为什么有用？哪些结果说明它不是总有用？
    a: |
      - **规模。** Gloeckle 等（2404.19737 §3.1）从头训 0.3B 到 13B 的 6 个规模（3B 及以下 91B 个代码 token，7B、13B 209.7B 个，表 S13），小模型上多 token 预测比只预测下一个 token 差，大模型上好。表 S7：0.3B 的 `MBPP` pass@1 是 1.8 对 1.0（$n = 4$），13B 是 26.0 对 30.5；`HumanEval` 13B 是 14.1 对 15.8。摘要的「多解出 12%、17%」是这两组数的相对提升，换成绝对值是 1.7 和 4.5 个百分点。
      - **任务。** 代码上 7B、200B 个 token 时 $n = 4$ 在 `MBPP` 和 `HumanEval` 上最好，`APPS/Intro` 上 $n = 6$ 最好，作者说最优的窗口很可能取决于数据分布（§3.4）。训到 1T 个 token（4 个 epoch）收益变小，`MBPP` pass@1 仍高 2.4（§3.5）。自然语言上 7B、200B 个 token，选择题和似然式的基准 $n = 2$ 持平、$n = 4$ 略降；摘要类的生成任务微调以后两种都更好；`GSM8K`（8-shot）在 200B 个 token 时 $n = 2$ 更好，500B 时反过来，$n = 4$ 一直更差（§3.7）。
      - **作者的解释。** §5 的标题是「Why does it work? Some speculation」。一是选择点：后文取决于它的 token，在多 token 预测里通过和它相关的后面几个 token 被多算几次，作者在一个计数的玩具模型里算出选择点的权重是 $n(n+1)/2$、其余是 $n$（§5.1、附录 L.3，作者说这只是为了说明「选择点」的意思）。二是信息论的分解，$X$ 是下一个 token、$Y$ 是再下一个：
        $$
        \begin{aligned}
        H(X) &= H(X \mid Y) + I(X;Y) \\
        H(Y) &= H(Y \mid X) + I(X;Y)
        \end{aligned}
        $$
        两式相加，$n = 2$ 的目标 $H(X) + H(Y)$ 里有 $2I(X;Y)$；$H(Y \mid X)$ 在下一个位置还会出现，去掉以后 $n = 2$ 把 $I(X;Y)$ 的权重加倍，作者说模型因此更看重对后文有用的 token（§5.2）。这个分解是恒等式，附录 L.2 对交叉熵证明了对应的式子；它和生成质量的关系是作者的解释。DeepSeek-V3 的说法是 MTP 让训练信号更密、可能提高数据效率，也可能让模型预先规划表示（2412.19437 §2.2），都写的是「may」。
      - **小模型和别的设定。** 只在小模型上，Gloeckle 等的归纳头实验里 $n = 2$ 对 30M 非嵌入参数及以下的模型帮助很大，100M 及以上就没有优势了（§4.1）。Aynetdinov 和 Akbik（2505.22757）在 MiniPile 的约 1.7B 个子词 token 上训 1.3B、3B 的模型，从只预测下一个 token 逐渐过渡到多 token 的课程好于一直用多 token 预测，但子词模型上两种课程都没有超过只预测下一个 token。MuToR（2505.10518）往序列里插可学习的寄存器 token 去预测更远的目标，语言上的实验都是微调（`Gemma 2B` 和 `Llama 3 8B`），预训练的实验只有图像生成。Mahajan 等（2510.14751）在 3B、250B 个 token 和 8B、1T 个 token 上预训练，预测未来的一个摘要（词袋，或者一个从右往左训练的语言模型给出的嵌入），摘要说它在数学、推理和代码上好于只预测下一个 token 和多 token 预测；表 1 里 8B 的 `GSM8K`（pass@16）仍是只预测下一个 token 最好，一个辅助头的多 token 预测在 `GSM8K` 和 `MATH` 上低于只预测下一个 token。
      - **玩具上的机制。** Huang 等（2604.11912）在星形图的找路任务上、对一个简化的两层 Transformer 证明，多 token 预测让模型先看终点、再倒着找出中间的节点，模型只有 0.4M 到 10.65M 参数。Noci 等（2603.20219）在隐空间里往前看几步、各自监督后面的几个 token，两层的模型在数独、迷宫上好于逐个预测的基线。这些都是从头训的小模型。
      - **怎么答。** 先说清是哪种多 token 预测（并行的头、顺序的模块、寄存器、未来的摘要），再说规模、数据和基准：大的代码模型和生成任务上有收益，小模型、选择题式的基准上没有，数学上随训练的 token 数变。最后说作者自己把原因写成猜测，DeepSeek-V3 的消融是在两个 MoE 上、大多数基准变好。
  - id: mtp-obj-memory
    type: 计算
    q: 词表 $V = 32000$、一条序列 $T = 4096$ 个 token、$n = 4$ 个头，logits 和它们的梯度都用 2 字节存。一起反传时显存里同时放着多少字节的 logits 和梯度？一个头一个头地反传呢？主干输出的梯度（$d = 4096$）占多少？
    a: |
      - **一个头。** logits 是 $T \times V = 4096 \times 32000 = 1.31\times10^{8}$ 个数，加上同样大小的梯度，2 字节存是 $2 \times 1.31\times10^{8} \times 2 = 5.24\times10^{8}$ 字节，约 524 MB。
      - **一起反传。** 4 个头的 logits 和梯度同时在显存里，是一个头的 4 倍，约 2.10 GB。
      - **一个头一个头地反传。** 每个头前向、反传完就释放，同时只有一份，约 524 MB；另外要一直留着主干输出的梯度 $T \times d = 4096 \times 4096$ 个数，2 字节是 33.6 MB。合起来是 $O(nV + d)$ 降到 $O(V + d)$（每个位置），这里约 2.13 GB 降到 558 MB。
      - **代价。** 主干的输出要从计算图上断开、单独存一份，每个头的反传串行地做。Gloeckle 等说这不增加运行时间（2404.19737 §2），他们的表 S5 里 0.3B 到 13B 的训练时间是只预测下一个 token 的 1.02 到 1.22 倍（$n = 2$ 和 $n = 4$），作者说这是并行方式没有用好，正确实现可以去掉。
  - id: mtp-obj-code
    type: 手撕
    q: 用 PyTorch 写每个头的目标 `mtp_targets`、并行头的损失 `parallel_loss`、一个头一个头地反传（梯度累加在主干的输出上），以及 DeepSeek-V3 式的顺序模块的损失 `sequential_loss`。
    a: |
      ```python
      IGNORE = -100

      def mtp_targets(tokens, n):
          b, t = tokens.shape
          out = torch.full((n, b, t), IGNORE, dtype=torch.long)
          for i in range(1, n + 1):
              out[i - 1, :, : t - i] = tokens[:, i:]
          return out

      def head_loss(model, z, targets, i):
          logits = model.unembed(model.heads[i](z))
          return F.cross_entropy(logits.flatten(0, 1), targets[i].flatten(),
                                 ignore_index=IGNORE)

      def parallel_backward_one_head_at_a_time(model, tokens):
          z = model.trunk(model.emb(tokens))
          z_leaf = z.detach().requires_grad_(True)
          tg = mtp_targets(tokens, len(model.heads))
          total = 0.0
          for i in range(len(model.heads)):
              loss = head_loss(model, z_leaf, tg, i)
              loss.backward()  # 这个头的 logits 用完就释放
              total += loss.item()
          z.backward(z_leaf.grad)  # 主干只反传一次
          return total

      def sequential_loss(model, tokens, lam):
          t, depth = tokens.shape[1], len(model.blocks)
          h = model.trunk(model.emb(tokens))
          main = F.cross_entropy(model.out(h[:, :-1]).flatten(0, 1),
                                 tokens[:, 1:].flatten())
          mtp = 0.0
          for k in range(1, depth + 1):
              e = model.emb(tokens[:, k : t - 1])
              hk = torch.cat([rms_norm(h[:, : t - 1 - k]), rms_norm(e)], -1)
              h = model.blocks[k - 1](model.proj[k - 1](hk))
              mtp = mtp + F.cross_entropy(model.out(h).flatten(0, 1),
                                          tokens[:, k + 1 :].flatten())
          return main + lam / depth * mtp
      ```

      - **目标往后错 $i$ 位。** 错成 $i - 1$ 位，第 1 个头就在抄输入里已经有的 token，损失很快降到 0。
      - **unembedding 只有一个。** 每个头一个输出矩阵，参数多出 $(n - 1)Vd$，就不再是 Gloeckle 等的做法。
      - **主干只反传一次。** `z.detach()` 以后各个头的梯度累加在 `z_leaf.grad`，最后 `z.backward(z_leaf.grad)`。忘了这一步，主干和嵌入收不到梯度；断开的位置放错（比如断在嵌入后面），嵌入收不到梯度。
      - **拼进模块的是 $x_{t+k}$ 的嵌入。** 第 $k$ 个模块在位置 $t$ 上预测 $x_{t+k+1}$，拼上的是它前一个 token 的真实嵌入；拼成 $x_{t+k+1}$ 自己的嵌入，模块就看到了答案。
      - **权重乘在 MTP 上。** $\lambda/(n - 1)$ 乘各深度之和，主模型的交叉熵权重是 1。
      - **怎么测。** $n = 1$ 时等于下一个 token 的交叉熵；每个头的损失和用 `log_softmax`、`gather` 手算的一样；参数里只有一个 unembedding；一个头一个头地反传得到的损失和每个参数的梯度（一直到嵌入）都和一起反传的一样；顺序模块的损失和按位置列表手算的一样，$\lambda = 0$ 时模块收不到梯度。
related: [medusa-eagle-mtp, pretraining-distillation]
papers:
  - { title: "Better & Faster Large Language Models via Multi-token Prediction", arxiv: "2404.19737", year: 2024 }
  - { title: "DeepSeek-V3 Technical Report", arxiv: "2412.19437", year: 2024 }
  - { title: "Multi-Token Prediction Needs Registers", arxiv: "2505.10518", year: 2025 }
  - { title: "Pre-Training Curriculum for Multi-Token Prediction in Language Models", arxiv: "2505.22757", year: 2025 }
  - { title: "Beyond Multi-Token Prediction: Pretraining LLMs with Future Summaries", arxiv: "2510.14751", year: 2025 }
  - { title: "Thinking into the Future: Latent Lookahead Training for Transformers", arxiv: "2603.20219", year: 2026 }
  - { title: "How Transformers Learn to Plan via Multi-Token Prediction", arxiv: "2604.11912", year: 2026 }
  - { title: "Joint Training of Multi-Token Prediction in Reinforcement Learning via Optimal Coefficient Calibration", arxiv: "2605.28184", year: 2026 }
  - { title: "Windowed-MTP: Removing the Full-Context Draft-KV Tax at Million-Token Context", arxiv: "2607.21535", year: 2026 }
  - { title: "LightMTP: Lightweight Latent Multi-Token Prediction", arxiv: "2610.06031", year: 2026 }
reviewed: false
updated: 2026-12-20
---

import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import MtpStepper from '@/components/viz/MtpStepper';

## 直觉

预训练的损失是每个位置上下一个 token 的交叉熵。训练时上文总是真实的（teacher forcing），模型只要把下一步猜对；生成时它要一个接一个地往下写，前面写错的会一直带下去。多 token 预测（Multi-Token Prediction，MTP）让每个位置除了下一个 token，还要预测再往后的几个，把这些交叉熵加在一起。主干的表示因此要对更远的后文有用。

<mark>多 token 预测是一个训练目标：每个位置预测后面 $n$ 个 token，主干共享。Gloeckle 等用 $n$ 个并行的头，DeepSeek-V3 用顺序的模块、保留因果链。收益随规模和任务变，大的代码模型上明显，小模型和选择题式的基准上没有；为什么有用，作者自己说是猜测。</mark>

推理时多出来的头或模块可以扔掉，模型和只预测下一个 token 的一样跑；也可以拿来猜后面的 token、再由主模型验证，这是投机解码的事，见「Medusa、EAGLE 与 MTP：自带的草稿头」那一页。本页只讲它作为训练目标的那一面。

用老师的整个分布当目标，是另一种让每个位置的训练信号更密的办法，见「预训练蒸馏：用老师的 logits 训小模型」那一页。

## 图示

<MtpStepper client:visible />

图里是一条 6 个 token 的序列 $x_1, \dots, x_6$。第 1 步只预测下一个 token，主色的格子是有目标的位置，虚线框是后面没有 token 的位置。第 2 步是 Gloeckle 等的 3 个并行的头，头 $i$ 在位置 $t$ 上预测 $x_{t+i}$，下面一条是 3 个头共用的 unembedding。第 3 步是 DeepSeek-V3 深度 1 的顺序模块，中间一行是拼进模块的嵌入。第 4 步是两种做法的损失权重，第 5 步是一起反传和一个头一个头地反传时，显存里同时放着几份 logits。

示意：序列和格子只表示每个头预测哪个位置，不是真的模型输出；第 5 步的块只表示份数，不按大小画。权重 0.3、0.1 是 DeepSeek-V3 §4.2 的设置。

## 推导

**记号。** 序列是 $x_1, \dots, x_T$，词表有 $V$ 个 token，隐状态是 $d$ 维。本页的 $n$ 是每个位置一共预测几个 token（含下一个），Gloeckle 等的 $n$ 也是这个意思；DeepSeek-V3 的深度是额外预测几个，等于 $n - 1$，它和「Medusa、EAGLE 与 MTP：自带的草稿头」那一页都写成 $D$，本模块的 $D$ 是训练的 token 数，所以本页不用。$\lambda$ 是 MTP 损失的权重，和「预训练蒸馏：用老师的 logits 训小模型」那一页的 $\lambda$（蒸馏项的权重）不是一个东西。$z_t$ 是主干在位置 $t$ 的输出，$h_t^{k}$ 是第 $k$ 个模块在位置 $t$ 的输出（$h_t^{0}$ 是主模型的）。

**并行的头。** Gloeckle 等假设给定 $z_t$ 时后面 $n$ 个 token 独立（2404.19737 §2）：

$$
\begin{aligned}
\mathcal L_n &= -\sum_t \sum_{i=1}^{n} \log p_\theta(x_{t+i} \mid z_t) \\
p_\theta(x_{t+i} \mid z_t) &= \mathrm{softmax}\bigl(f_u(f_{h_i}(z_t))\bigr)_{x_{t+i}}
\end{aligned}
$$

$t + i > T$ 的项不算，头 $i$ 有 $T - i$ 个目标。代码里每个头在自己有目标的位置上平均，再把 $n$ 个头相加。

**顺序的模块。** DeepSeek-V3 的第 $k$ 个模块（2412.19437 式 21 到 23）：

$$
\begin{aligned}
a_t^{k} &= \mathrm{RMSNorm}(h_t^{k-1}) \\
e_{t+k} &= \mathrm{RMSNorm}(\mathrm{Emb}(x_{t+k})) \\
h_t'^{\,k} &= M_k\,[\,a_t^{k};\ e_{t+k}\,] \\
p^{k}_{t+k+1} &= \mathrm{OutHead}\bigl(\mathrm{TRM}_k(h'^{\,k})_t\bigr)
\end{aligned}
$$

$a_t^{k}$、$e_{t+k}$ 是各自归一化以后要拼起来的两半，$M_k$ 是 $d \times 2d$ 的投影，$\mathrm{TRM}_k$ 是一个 Transformer 块，$\mathrm{Emb}$ 和 $\mathrm{OutHead}$ 和主模型共享。总的损失是主模型的交叉熵加上 $\lambda/(n-1)$ 乘各深度的交叉熵之和（式 25）。式 24 把第 $k$ 个深度的交叉熵除以 $T$，本页的代码按有目标的位置平均，两者差一个和 $k$ 有关的常数因子。

**显存。** 一起反传时，$n$ 个头在每个位置上各有 $V$ 个 logits 和同样多的梯度，峰值是 $O(nV + d)$。先算完主干、把 $z$ 从图上断开，一个头一个头地前向、反传，每个头的 logits 用完就释放，梯度累加在 $\partial \mathcal L/\partial z$ 上，最后主干只反传一次，峰值是 $O(V + d)$（2404.19737 §2、图 2）。链式法则保证两种做法的梯度一样：$\partial \mathcal L/\partial z = \sum_i \partial \mathcal L_i/\partial z$。

**为什么可能有用。** $X$ 是下一个 token、$Y$ 是再下一个，略去上文：

$$
\begin{aligned}
H(X) &= H(X \mid Y) + I(X;Y) \\
H(Y) &= H(Y \mid X) + I(X;Y)
\end{aligned}
$$

只预测下一个 token 的目标是 $H(X)$，对应第一行；$n = 2$ 的目标是 $H(X) + H(Y)$，两行相加，等于 $H(X \mid Y) + 2I(X;Y) + H(Y \mid X)$。$H(Y \mid X)$ 在下一个位置的损失里还会出现，去掉以后，$I(X;Y)$ 的权重从 1 变成 2（§5.2）。这是 Gloeckle 等的解释，他们把这一节叫作猜测。

<Callout type="warn">
「多 token 预测提升了 12%、17%」是相对值：13B 的代码模型、$n = 4$ 对只预测下一个 token，pass@1 在 `HumanEval` 上是 15.8 对 14.1，`MBPP` 上是 30.5 对 26.0。0.6B 及以下，$n = 4$ 在 `MBPP` 上更差。
</Callout>

## 手撕

CPU 上的 PyTorch：`mtp_targets` 给出每个头的目标，`ParallelMTP` 是共享主干、$n$ 个头、一个 unembedding 的并行版本，`parallel_loss` 把各个头的交叉熵相加，`parallel_backward_one_head_at_a_time` 一个头一个头地反传、梯度累加在主干的输出上；`SequentialMTP` 和 `sequential_loss` 是 DeepSeek-V3 式的顺序模块，嵌入和输出头共享，权重 $\lambda/(n-1)$。主干和头里的「Transformer 层」是 `Block`，用前缀平均加残差 MLP 代替；`IGNORE`（−100）标出越过序列末尾、不算损失的目标。这两个也在 `mtp_objective.py` 里，本页「手撕」一节没有列出。

<AnnotatedCode src="pretraining/mtp_objective.py" region="main" />
````

数字的出处都写在句子里：Gloeckle 等（v1，只有这一版）用摘要、§2 和图 2、§3、§3.1、§3.2、§3.4、§3.5、§3.7、§4.1、§5、§5.1、§5.2、附录 L.2、L.3 和表 S5、S7、S13，DeepSeek-V3 用 §2.2 的式 21 到 25、§4.2、§4.5.1 的表 4 和 §5.4.3，Mahajan 等用摘要和表 1；Aynetdinov 和 Akbik、MuToR、Huang 等、Noci 等只写了设置（模型大小、数据、从头训还是微调）和结论的方向，没有引具体的数。2026 年 6 月以后的两篇（2607.21535、2610.06031）只出现在「追问」的答案里，写作「2026 年的 …（单作者 / N 位作者，只看了摘要）」，每个说法前面有「摘要说」。图注写明「示意」。本页的 $n$ 是每个位置一共预测几个 token，DeepSeek-V3 的深度是 $n - 1$；「推导」的记号一段写明它和「Medusa、EAGLE 与 MTP：自带的草稿头」那一页都写成 $D$，本模块的 $D$ 是训练的 token 数，所以本页不用。$\lambda$ 是 MTP 损失的权重，记号一段写明它不是「预训练蒸馏：用老师的 logits 训小模型」那一页的蒸馏项权重。MoE 在答案里第一次出现时写了全称（Mixture of Experts，混合专家），正文里没有；DeepSeek-V3 的 RMSNorm、`OutHead`、`TRM` 照原文的写法放在公式里。

- [ ] **Step 9: 别的页面指过来，缩写表，README**

`src/content/topics/inference/medusa-eagle-mtp.mdx`，`draft-heads-mtp` 的答案第一段末尾加一句指针（D 节要求链到这道题）：

原文：

```markdown
它首先是个训练目标，推理时预测更远位置的那部分正好能当草稿，验证照投机解码的规则做。
```

改成：

```markdown
它首先是个训练目标，推理时预测更远位置的那部分正好能当草稿，验证照投机解码的规则做。它作为训练目标的收益、代价和实现，见「多 token 预测作为训练目标」那一页。
```

`src/content/topics/inference/medusa-eagle-mtp.mdx`，`related` 加上本页：

原文：

```yaml
related:
  - speculative-decoding
  - diffusion-lm
```

改成：

```yaml
related:
  - speculative-decoding
  - diffusion-lm
  - mtp-objective
```

`tests/e2e/medusa-eagle-mtp.spec.ts`，缩写表的 MTP 改指本页，`related` 多了本页：

原文：

```ts
test('the glossary sends EAGLE and MTP here; speculative-decoding and diffusion-lm point here and back', async ({ page }) => {
  await page.goto(URL);
  for (const id of ['#gl-eagle', '#gl-mtp']) {
    await expect(page.locator(id), id).toHaveCount(1);
    await expect(page.locator(`${id} .gl-pop__link`), id).toHaveCount(0); // 当前页就是详解
  }
  const others = ['inference/speculative-decoding', 'architectures/diffusion-lm'];
  await expect(page.locator('#related a')).toHaveCount(others.length);
```

改成：

```ts
test('the glossary sends EAGLE here and MTP to mtp-objective; speculative-decoding and diffusion-lm point here and back, and mtp-objective is related', async ({ page }) => {
  await page.goto(URL);
  for (const id of ['#gl-eagle', '#gl-mtp']) await expect(page.locator(id), id).toHaveCount(1);
  await expect(page.locator('#gl-eagle .gl-pop__link')).toHaveCount(0); // 当前页就是详解
  await expect(page.locator('#gl-mtp .gl-pop__link')).toHaveAttribute('href', /pretraining\/mtp-objective\/$/);
  const others = ['inference/speculative-decoding', 'architectures/diffusion-lm'];
  await expect(page.locator('#related a')).toHaveCount(others.length + 1);
  await expect(page.locator('#related a[href$="pretraining/mtp-objective/"]')).toHaveCount(1);
```

`tests/e2e/medusa-eagle-mtp.spec.ts`，另外两页上 MTP 的缩写也改指本页：

原文：

```ts
    for (const id of ['#gl-eagle', '#gl-mtp']) await expect(page.locator(`${id} .gl-pop__link`), `${other} ${id}`).toHaveAttribute('href', /inference\/medusa-eagle-mtp\/$/);
```

改成：

```ts
    await expect(page.locator('#gl-eagle .gl-pop__link'), `${other} #gl-eagle`).toHaveAttribute('href', /inference\/medusa-eagle-mtp\/$/);
    await expect(page.locator('#gl-mtp .gl-pop__link'), `${other} #gl-mtp`).toHaveAttribute('href', /pretraining\/mtp-objective\/$/);
```

`src/content/topics/pretraining/pretraining-distillation.mdx`，`related` 加上本页（Task 2 写的行）：

原文：

```yaml
related: [synthetic-data]
```

改成：

```yaml
related: [synthetic-data, mtp-objective]
```

`tests/e2e/pretraining-distillation.spec.ts`，它的 `related` 多了本页（Task 2 写的行）：

原文：

```ts
  expect(related).toEqual(['synthetic-data']);
```

改成：

```ts
  expect(related).toEqual(['synthetic-data', 'mtp-objective']);
```

`src/data/glossary.ts`，`MTP` 的详解页改成本页，`desc` 不变：

原文：

```ts
也可以拿来当投机解码的草稿。',
      topic: 'medusa-eagle-mtp',
```

改成：

```ts
也可以拿来当投机解码的草稿。',
      topic: 'mtp-objective',
```

`README.md`，「联动高亮」一条里各页用到的 key，在 mlp-backprop 那一段前面插入（接在 Task 2 的 pretraining-distillation 后面）：

原文：

```markdown
；mlp-backprop 的计算图节点 `z1`
```

改成：

```markdown
；mtp-objective 的 `target`、`shared`、`embed`、`weight`、`head`、`trunk`（Stepper 各步有目标的格子和读数、共享的 unembedding、拼进模块的嵌入、权重的条、一个头的 logits 和主干输出的梯度，各对 `mtp_objective.py` 里目标错位的一行、`head_logits` 的 return、`sequential_loss` 里取嵌入的一行和 return、`loss.backward()` 和 `z.backward(z_leaf.grad)` 两行）；mlp-backprop 的计算图节点 `z1`
```

`README.md`，「手撕代码」一节的解法清单，在 `coding/mlp_backprop.py` 前面插入（接在 Task 2 的 `pretraining/pretraining_distillation.py` 后面）：

原文：

```markdown
、`coding/mlp_backprop.py`（NumPy，测试里有中心差分的梯度检查）
```

改成：

```markdown
、`pretraining/mtp_objective.py`（PyTorch CPU；每个头的目标、Gloeckle 等的 n 个并行的头（共享主干和一个 unembedding）和它们的损失、一个头一个头地反传、DeepSeek-V3 的顺序模块（拼上下一个 token 的嵌入、共享嵌入和输出头）和权重 λ/(n − 1)，以及峰值显存里 logits 的字节数；主干和头里的层是因果的前缀平均加残差 MLP。测试核对目标的错位、一个头时等于下一个 token 的交叉熵、各个头的损失和用 log_softmax、gather 手算的一样、只有一个 unembedding 和参数量、一个头一个头地反传的损失和每个参数的梯度都和一起反传的一样、顺序模块按位置手算的损失、两个模块串起来时权重是 λ/2、λ = 0 时模块收不到梯度、RMSNorm 和替身层的因果性、主干的层数，以及本页计算题的 524 MB、2.10 GB、33.6 MB、2.13 GB、558 MB）、`coding/mlp_backprop.py`（NumPy，测试里有中心差分的梯度检查）
```

- [ ] **Step 10: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/mtp-objective.spec.ts tests/e2e/medusa-eagle-mtp.spec.ts tests/e2e/pretraining-distillation.spec.ts`
Expected：`108 page(s) built`（多了本页）；`42 passed`。

E2E 也要抓得住典型的错误。每次只做一处修改，`npm run build` 后跑 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/mtp-objective.spec.ts`，看到失败后恢复（先 `cp` 到 `.superpowers/sdd/11c-logs/bak/`，看完 `cp` 回来，再 `cmp`）；最后一条改完恢复以后再 `npm run build` 一次：

- `<MtpStepper client:visible />` 改成 `<MtpStepper />`（`src/content/topics/pretraining/mtp-objective.mdx`，图不水合，按钮不动）：`10 failed`
- `是另一种让每个位置的训练信号更密的办法，见「预训练蒸馏：用老师的 logits 训小模型」那一页。` 改成 `是另一种让每个位置的训练信号更密的办法。`（`src/content/topics/pretraining/mtp-objective.mdx`，少了指向蒸馏那一页的一句）：`2 failed`
- `related: [medusa-eagle-mtp, pretraining-distillation]` 改成 `related: [pretraining-distillation, medusa-eagle-mtp]`（`src/content/topics/pretraining/mtp-objective.mdx`，related 的顺序）：`2 failed`
- `q: 对照本页「图示」一节，只预测下一个 token` 改成 `q: 只预测下一个 token`（`src/content/topics/pretraining/mtp-objective.mdx`，对比题不对照图）：`2 failed`
- `验证照投机解码的规则做。它作为训练目标的收益、代价和实现，见「多 token 预测作为训练目标」那一页。` 改成 `验证照投机解码的规则做。`（`src/content/topics/inference/medusa-eagle-mtp.mdx`，medusa-eagle-mtp 没有指过来）：`2 failed`
- `      topic: 'mtp-objective',` 改成 `      topic: 'medusa-eagle-mtp',`（`src/data/glossary.ts`，缩写表的 MTP 还指着 medusa-eagle-mtp）：`2 failed`
- `out[i - 1, :, : t - i] = tokens[:, i:]  # @hl:target` 改成 `out[i - 1, :, : t - i] = tokens[:, i:]`（`solutions/pretraining/mtp_objective.py`，目标那一行没挂 key）：`6 failed`
- `loss.backward()  # @hl:head` 改成 `loss.backward()  # @hl:trunk`（`solutions/pretraining/mtp_objective.py`，一个头的反传挂成了主干）：`4 failed`
- `.viz-svg .mtx__none { fill: none; stroke: var(--text-2);` 改成 `.viz-svg .mtx__none { fill: none; stroke: var(--border);`（`src/styles/viz.css`，虚线框换成边框色）：`2 failed`
- `.mtx__emb, .mtx__trunk { fill: color-mix(in srgb, var(--ok) 16%, transparent); stroke: var(--ok);` 改成 `.mtx__emb, .mtx__trunk { fill: color-mix(in srgb, var(--ok) 16%, transparent); stroke: var(--accent);`（`src/styles/viz.css`，嵌入的框不是绿色）：`2 failed`
- `.viz-svg .mtx__head, .viz-svg .mtx__name, .viz-svg .mtx__v { font-family: var(--font-sans); pointer-events: none; }` 改成 `.viz-svg .mtx__head, .viz-svg .mtx__name, .viz-svg .mtx__v { font-family: var(--font-sans); }`（`src/styles/viz.css`，字接指针）：`2 failed`
- `.viz-svg .mtx__in { pointer-events: none; }` 改成 `.viz-svg .mtx__in { }`（`src/styles/viz.css`，输入的格子接指针）：`2 failed`
- `.mtx__read b { color: var(--accent); white-space: nowrap; }` 改成 `.mtx__read b { color: var(--text); white-space: nowrap; }`（`src/styles/viz.css`，读数不是主色）：`2 failed`
- `.mtx__bar { fill: var(--accent); }` 改成 `.mtx__bar { fill: var(--text-2); }`（`src/styles/viz.css`，权重的条是灰色）：`2 failed`
- `x={MTX.X0 + i * 102} y={y} width={96}` 改成 `x={MTX.X0 + i * 102} y={y} width={196}`（`src/components/viz/MtpStepper.tsx`，logits 的框画出了画板）：`2 failed`
- `<g className="mtx__embeds" data-hl="embed">` 改成 `<g className="mtx__embeds">`（`src/components/viz/MtpStepper.tsx`，嵌入不联动）：`4 failed`

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  128 passed (128)`、`Tests  1149 passed (1149)`（和 Task 3 一样，本任务没有单元测试）；pytest `1000 passed`（多了 11 个）；`108 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（在仓库根目录跑；没有这个 venv 就跳过）
Expected：`1000 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test`
Expected：0 failed，`1507 passed`、`11 skipped`（本页的 spec 6 × 2 个，`samples.spec.ts` 按知识点数多 2 个；medusa-eagle-mtp 和 pretraining-distillation 的 spec 只改断言）。跑完 `lsof -nP -iTCP:4397 -sTCP:LISTEN` 没有输出。机器负载高时个别旧 spec 可能在 `page.goto` 上超时，单独重跑那个 spec 应该全过。

Run: `command grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 150、对比 91、计算 81、开放 96、手撕 74，共 492 题。首页「预训练」的卡片是「9 个知识点 · 49 题」，「手撕代码」是「86 个知识点 · 79 题」，其他模块不变。

Run: `command grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少" src/content/topics/pretraining/mtp-objective.mdx solutions/pretraining/mtp_objective.py solutions/pretraining/test_mtp_objective.py`，再对 medusa-eagle-mtp 和 pretraining-distillation 只看改动的行：`git diff -U0 -- src/content/topics/inference/medusa-eagle-mtp.mdx src/content/topics/pretraining/pretraining-distillation.mdx | command grep '^+[^+]' | command grep -E "缩小|少.*倍|下一题|窗口内|带作者|不独立|浅色|计划作者|计划正文|越深|越浅|最深|黑框|区域|qquad|至少"`
Expected：都没有输出。

缩写（全大写的词）都是已登记的；本页不写 `KD`、`NTP`、`CE`、`LM`、`NLL` 和会议的缩写：

```bash
command grep -noE '\b(KD|NTP|CPT|TPP|BPB|LR|WD|QA|URL|HTML|PII|NLL|EMA|OOD|CE|LM|FLOP|ICLR|COLM|ACL|SWA)\b' src/content/topics/pretraining/mtp-objective.mdx solutions/pretraining/mtp_objective.py
```

Expected：没有输出。

本页按 id 引用的论文都在 `papers` 里、`papers` 里的 arXiv 条目按 id 排好序，2026 年 6 月以后的 id 只出现在答案里：

```bash
f=src/content/topics/pretraining/mtp-objective.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
```

Expected：`mtp-objective.mdx [] [] True` 和 `[]`。

每句话最多一个全角冒号（本页和改过的两页都查，medusa-eagle-mtp 加的那一句引了本页的标题）：

```bash
for f in src/content/topics/pretraining/mtp-objective.mdx src/content/topics/inference/medusa-eagle-mtp.mdx src/content/topics/pretraining/pretraining-distillation.mdx; do python3 -c 'import re,sys; s=sys.stdin.read(); s=re.sub(r"\$\$[\s\S]*?\$\$"," ",s); s=re.sub(r"\$[^$\n]*\$","X",s); s=re.sub(r"`[^`\n]*`","C",s); [print(t.strip()[:120]) for l in s.split("\n") for t in re.split(r"(?<=[。！？])",l) if t.count("：")>1]' < "$f"; done
```

Expected：没有输出。

- [ ] **Step 12: 量公式和代码块**

起预览：`npx astro preview --port 4397 --host 127.0.0.1`（后台跑，记下 PID）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4397/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs pretraining/mtp-objective/; done`
Expected：两种配色一样，`tables=[] displays=5 cut=0 minDisplaySlack=434 pageOverflow=0`，390 下 `pageOverflow=0 scrollingDisplays=0`。本页没有表格。

Run: `ORIGIN=http://127.0.0.1:4397/ node .superpowers/sdd/tools/pre-scroll.mjs pretraining/mtp-objective/`
Expected：1280 下 `scrollingPre=[] scrollingAc=[]`；390 下 `scrollingPre=[{"i":0,"over":261}] scrollingAc=[{"i":0,"over":338}]`（手撕答案里的代码块和手撕代码在自己的框里横向滚动）。

Run: `node .superpowers/sdd/11c-logs/slack390.mjs pretraining/mtp-objective/`（390、展开全部答案，量每个公式右边还剩多少）
Expected：`displays=5 min390=24`，没有 `LOW` 行。规划时第一版有四个公式在 390 下横向滚动（$\mathcal L_n$ 和 $p_\theta$ 写在一行、DeepSeek-V3 模块的三行写在一行、熵的两个恒等式写在一行），都拆成了 `aligned` 的几行；手撕题的题干原来有一个很长的行内代码，390 下把页面撑宽了 52px，改成了中文。

Run: `node .superpowers/sdd/11c-logs/svgfit.mjs .mtx pretraining/mtp-objective/`（1280 和 390 下图里的字不出画板、两两不压住）
Expected：`[1280] … texts=13 pageOverflow=0 svgWidth=480` 和 `[390] … texts=13 pageOverflow=0 svgWidth=294`，没有别的行（第 1 步的 13 个字）。

改过的 medusa-eagle-mtp 也量一遍：`ORIGIN=http://127.0.0.1:4397/ SHOTS=0 node .superpowers/sdd/tools/measure.mjs inference/medusa-eagle-mtp/` 的表格余量是 120px，390 下 `pageOverflow=0`；`pre-scroll.mjs` 在 1280 下是 `[] []`。

量完按 PID 停掉预览，`lsof -nP -iTCP:4397 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 人工看一遍**

1280 和 390、亮色和暗色各看一遍，再悬停：第 1 步一行 5 个主色的格子和最后一个虚线框；第 2 步三行（5、4、3 个格子），下面一条共享的 unembedding；第 3 步中间一行是 4 个绿色的嵌入框（$x_2$ 到 $x_5$），下面是模块的 4 个目标（$x_3$ 到 $x_6$）；第 4 步两组条（三个头各 1，主模型 1 和 MTP 的 0.3、0.1）；第 5 步上面一行 3 个 logits 的框和一个绿色的 $d$，下面一行 1 个。悬停代码里 `mtp_targets` 错位的一行，第 2 步的三行格子和读数一起亮；悬停第 5 步的 logits 框，`loss.backward()` 那一行亮。手机上图按宽度缩放，页面不横向滚动。首页「预训练」的卡片是「9 个知识点 · 49 题」，模块页列出本页（第 9 个）。medusa-eagle-mtp 页上 `MTP` 的弹窗有「详解」链接，指向本页。

- [ ] **Step 14: 提交**

```bash
command find solutions -name __pycache__ -prune -exec rm -rf {} +
git add solutions/pretraining/mtp_objective.py solutions/pretraining/test_mtp_objective.py src/content/topics/pretraining/mtp-objective.mdx tests/e2e/mtp-objective.spec.ts src/content/topics/inference/medusa-eagle-mtp.mdx tests/e2e/medusa-eagle-mtp.spec.ts src/content/topics/pretraining/pretraining-distillation.mdx tests/e2e/pretraining-distillation.spec.ts src/data/glossary.ts README.md
git commit -m "feat: mtp-objective topic, the ninth page of the pretraining module, with the objective (each position also predicts the next few tokens and the cross-entropies are summed, the extra parts dropped at inference or used as drafts), Gloeckle et al.'s n parallel heads on a shared trunk with one shared unembedding and n - 1 trunk layers removed to keep the parameter count (7B on 200B code tokens best at n = 4, n = 6 on APPS/Intro, n = 8 for bytes; 13B at n = 4 from 14.1 to 15.8 pass@1 on HumanEval and 26.0 to 30.5 on MBPP in table S7, small models worse, 7B on natural language flat at n = 2 and slightly lower at n = 4), DeepSeek-V3's sequential module of depth 1 (n = 2 on the page; the main model's representation and the next token's embedding each normalised and joined, a projection and a Transformer block, the shared output head; lambda 0.3 for the first 10T tokens and 0.1 for the last 4.8T; the ablation better on most benchmarks, MMLU 67.5 to 66.6 for the larger model), memory (n copies of the logits and their gradients at once, one head at a time bringing the peak from nV + d to V + d, table S5's 1.02 to 1.22 times the training time), the authors' own speculation in section 5 (choice points weighted n(n+1)/2 and the others n, I(X;Y) weighted twice at n = 2) and 2505.22757's curriculum that does not beat next-token prediction on subword models; in CPU PyTorch the targets for each head, the parallel and sequential losses and backward one head at a time, tested on both Pythons, and E2E; the MTP glossary entry now points here, medusa-eagle-mtp points here in its training-objective answer and lists it as related, and pretraining-distillation lists it as related"
```

---

### Task 5: mid-training-annealing 的 Compare 面板（`AnnealTimelinePanel`）

**推荐模型：** standard（三个静态面板，学习率是分段的直线和半个余弦；测试锁的数和 Task 6 的 Python 一致）

**Files:**
- Create: `src/lib/anneal-recipes.ts`、`src/components/viz/AnnealTimelinePanel.tsx`、`tests/unit/anneal-recipes.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `anp__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`Board`（`framed={false}`，放进 `ComparePanel`）。
- Produces：
  - `src/lib/anneal-recipes.ts`：`AnnealKind`（`'cosine' | 'wsd' | 'branch'`）、`AN_KINDS`、`AN_NAMES`（单阶段余弦、WSD 退火换数据、分叉短退火）、`AN_WARMUP`（0.02）、`AN_FLOOR`（0.1）、`AN_DECAY`（0.2）、`AN_BRANCH_AT`（0.5）、`AN_BRANCH_LEN`（0.1）、`AN_BRANCH_N`（3）、`anCosineLr(x)`、`anWsdLr(x)`、`anBranchLr(x)`（横轴 $x$ 是训练进度，0 到 1；学习率按峰值归一化）、`AnMix`（`'main' | 'anneal' | 'cand'`）、`AnSeg`（`{ from, to, mix }`）、`anBand(kind)`、`anCandidates(kind)`、`anSwitches(kind)`、`anEvalCost(kind)`（1、0.2、0.1）、`anPct(x)`、`ANP`、`anpX(x)`、`anpY(lr)`、`anpCandY(j)`、`anPath(f, from, to, n)`、`AnPanel`、`anPanel(kind)`（`plain`、`lit`、`ramp` 三条路径，`band`、`cands`、`ticks`、`switchText`、`evalText`）。
  - `src/components/viz/AnnealTimelinePanel.tsx`：默认导出 `AnnealTimelinePanel({ kind })`。`div.anp[data-anp]` 里：`line.anp__guide`（换数据处的竖虚线）、`g.anp__band` 里的 `rect.anp__main` 和 `rect.anp__anneal[data-hl="mix"]`、branch 才有的 `g.anp__cands[data-hl="mix"]`（3 个 `rect.anp__cand`）、`path.anp__plain`（没有联动的预热和恒定段）、`g.anp__seg[data-hl="cosine"|"decay"]`（`path.anp__hit` 和 `path.anp__lr`，branch 另有 `path.anp__ramp`）、`text.anp__tick`、`text.anp__note`（branch 的两句）；读数 `p.anp__row[data-hl="switch"|"eval"]`，数字在 `b[data-v="switch"|"eval"]` 里。
  - 联动 key：`cosine`、`decay`、`mix`、`switch`、`eval`。Task 6 的 `mid_training_annealing.py` 用前三个（`cosine_lr` 的余弦一行、`wsd_lr` 的衰减一行、`phase_mixture` 的 return），维度表用后两个（「换数据的时机」「评估一份数据」两列）。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/anneal-recipes.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import AnnealTimelinePanel from '../../src/components/viz/AnnealTimelinePanel';
import {
  AN_BRANCH_AT,
  AN_BRANCH_LEN,
  AN_BRANCH_N,
  AN_DECAY,
  AN_FLOOR,
  AN_KINDS,
  AN_NAMES,
  AN_WARMUP,
  ANP,
  anBand,
  anBranchLr,
  anCandidates,
  anCosineLr,
  anEvalCost,
  anPanel,
  anPath,
  anPct,
  anpCandY,
  anpX,
  anpY,
  anSwitches,
  anWsdLr,
  type AnnealKind,
} from '../../src/lib/anneal-recipes';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const text = (html: string) => html.replace(/<[^>]+>/g, '');
const render = (kind: AnnealKind) => renderToStaticMarkup(<AnnealTimelinePanel kind={kind} />);
/** 一个 <g class="…"> 里的 rect 个数 */
const rects = (html: string, cls: string) => {
  const m = html.match(new RegExp(`<g class="${cls}"[^>]*>(.*?)</g>`));
  return m ? count(m[1], /<rect /g) : 0;
};
/** svg 里一类字（class）的文字，按出现顺序 */
const texts = (html: string, cls: string) => [...html.matchAll(new RegExp(`<text class="${cls}"[^>]*>([^<]*)</text>`, 'g'))].map((m) => m[1]);

describe('the three schedules', () => {
  it('the toy run warms up over 2%, cosine ends at 10% of the peak, WSD decays over the last 20%, and 3 branches of 10% leave at 50%', () => {
    expect(AN_KINDS).toEqual(['cosine', 'wsd', 'branch']);
    expect(AN_NAMES).toEqual({ cosine: '单阶段余弦', wsd: 'WSD 退火换数据', branch: '分叉短退火' });
    expect([AN_WARMUP, AN_FLOOR, AN_DECAY, AN_BRANCH_AT, AN_BRANCH_LEN, AN_BRANCH_N]).toEqual([0.02, 0.1, 0.2, 0.5, 0.1, 3]);
  });

  it('cosine rises linearly to the peak, then falls from 1 to the floor along a half cosine, 0.55 halfway and 0.19 at 80% (the twins of cosine_lr)', () => {
    expect(anCosineLr(0)).toBe(0);
    expect(anCosineLr(0.01)).toBeCloseTo(0.5, 12);
    expect(anCosineLr(0.02)).toBe(1);
    expect(anCosineLr(0.51)).toBeCloseTo(0.55, 12);
    expect(anCosineLr(0.5)).toBeCloseTo(0.5644232099072449, 12);
    expect(anCosineLr(0.8)).toBeCloseTo(0.18936387015941958, 12);
    expect(anCosineLr(0.8).toFixed(2)).toBe('0.19');
    expect(anCosineLr(1)).toBeCloseTo(0.1, 12);
    // 预热以后一路往下
    for (let i = 2; i < 100; i++) expect(anCosineLr((i + 1) / 100)).toBeLessThan(anCosineLr(i / 100));
    expect(() => anCosineLr(-0.01)).toThrow();
    expect(() => anCosineLr(1.01)).toThrow();
  });

  it('WSD holds 1 up to 80% and falls linearly to 0 at the end; the switch point is pinned on both sides', () => {
    expect(anWsdLr(0)).toBe(0);
    expect(anWsdLr(0.01)).toBeCloseTo(0.5, 12);
    expect(anWsdLr(0.02)).toBe(1);
    expect(anWsdLr(0.5)).toBe(1);
    expect(anWsdLr(0.8 - 1e-9)).toBe(1);
    expect(anWsdLr(0.8)).toBeCloseTo(1, 12);
    expect(anWsdLr(0.8 + 1e-6)).toBeLessThan(1);
    expect(anWsdLr(0.9)).toBeCloseTo(0.5, 12);
    expect(anWsdLr(1)).toBe(0);
    expect(() => anWsdLr(1.01)).toThrow();
  });

  it('a branch starts at 1 on the 50% checkpoint and reaches 0 after 10%, and nowhere else', () => {
    expect(anBranchLr(0.5)).toBe(1);
    expect(anBranchLr(0.55)).toBeCloseTo(0.5, 12);
    expect(anBranchLr(0.6)).toBeCloseTo(0, 12);
    expect(() => anBranchLr(0.49)).toThrow();
    expect(() => anBranchLr(0.61)).toThrow();
  });

  it('the data, the switch points and the cost of evaluating one dataset differ by recipe', () => {
    expect(anBand('cosine')).toEqual([{ from: 0, to: 1, mix: 'main' }]);
    for (const k of ['wsd', 'branch'] as const)
      expect(anBand(k)).toEqual([
        { from: 0, to: 0.8, mix: 'main' },
        { from: 0.8, to: 1, mix: 'anneal' },
      ]);
    expect(anCandidates('cosine')).toEqual([]);
    expect(anCandidates('wsd')).toEqual([]);
    expect(anCandidates('branch')).toEqual(Array(3).fill({ from: 0.5, to: 0.6, mix: 'cand' }));
    expect(anSwitches('cosine')).toEqual([]);
    expect(anSwitches('wsd')).toEqual([0.8]);
    expect(anSwitches('branch')).toEqual([0.5, 0.8]);
    expect(AN_KINDS.map(anEvalCost)).toEqual([1, 0.2, 0.1]);
    expect([0, 0.1, 0.2, 0.8, 1].map(anPct)).toEqual(['0%', '10%', '20%', '80%', '100%']);
  });
});

describe('geometry', () => {
  it('maps progress to 22–350 and the learning rate to 60–8, with the bands and ticks below the axis', () => {
    expect([anpX(0), anpX(0.02), anpX(0.5), anpX(0.6), anpX(0.8), anpX(1)]).toEqual([22, 28.56, 186, 218.8, 284.4, 350]);
    expect([anpY(0), anpY(0.1), anpY(0.5), anpY(1)]).toEqual([60, 54.8, 34, 8]);
    expect([0, 1, 2].map(anpCandY)).toEqual([78, 83.5, 89]);
    expect(ANP.BASE).toBeLessThan(ANP.BAND_Y);
    expect(ANP.BAND_Y + ANP.BAND_H).toBeLessThan(ANP.CAND_Y);
    expect(anpCandY(2) + ANP.CAND_H + 8).toBeLessThan(ANP.TICK_Y);
    expect(ANP.TICK_Y).toBeLessThan(ANP.H);
    expect(ANP.X1).toBeLessThan(ANP.W);
    expect(() => anpX(1.5)).toThrow();
    expect(() => anpY(-0.1)).toThrow();
    expect(() => anpCandY(3)).toThrow();
    expect(() => anpCandY(0.5)).toThrow();
  });

  it('anPath samples n segments between the ends', () => {
    expect(anPath((x) => x, 0, 1, 2)).toBe('M22,60 L186,34 L350,8');
    expect(() => anPath((x) => x, 0, 1, 0)).toThrow();
  });

  it('each panel draws its own learning rate: cosine as one path, WSD and the branch split into the plain part and the decay', () => {
    const c = anPanel('cosine');
    expect(c.plain).toBe('');
    expect(c.lit.startsWith('M22,60 L28.56,8 ')).toBe(true);
    expect(c.lit.endsWith(' L350,54.8')).toBe(true);
    expect(count(c.lit, /L/g)).toBe(99); // 预热一段，加上余弦段的 98 段
    expect(c.ramp).toBe('');
    const w = anPanel('wsd');
    expect(w.plain).toBe('M22,60 L28.56,8 L284.4,8');
    expect(w.lit).toBe('M284.4,8 L350,60');
    expect(w.ramp).toBe('');
    const b = anPanel('branch');
    expect([b.plain, b.lit]).toEqual([w.plain, w.lit]);
    expect(b.ramp).toBe('M186,8 L218.8,60');
    expect(AN_KINDS.map((k) => anPanel(k).ticks)).toEqual([[0, 1], [0, 0.8, 1], [0, 0.5, 0.8, 1]]);
    expect(AN_KINDS.map((k) => [anPanel(k).switchText, anPanel(k).evalText])).toEqual([
      ['不换', '100%'],
      ['80% 处', '20%'],
      ['50%（分叉）和 80% 处', '10%'],
    ]);
  });
});

describe('<AnnealTimelinePanel />', () => {
  it('cosine: one keyed path, one band of the main mixture, no candidates', () => {
    const h = render('cosine');
    expect(h).toContain('data-anp="cosine"');
    expect(count(h, /data-hl="cosine"/g)).toBe(1);
    expect(count(h, /data-hl="decay"/g)).toBe(0);
    expect(count(h, /data-hl="mix"/g)).toBe(0);
    expect(rects(h, 'anp__band')).toBe(1);
    expect(count(h, /class="anp__main"/g)).toBe(1);
    expect(count(h, /class="anp__anneal"/g)).toBe(0);
    expect(count(h, /class="anp__cand"/g)).toBe(0);
    expect(count(h, /class="anp__hit"/g)).toBe(1);
    expect(count(h, /anp__plain/g)).toBe(0);
    expect(count(h, /anp__guide/g)).toBe(0);
    expect(texts(h, 'anp__tick')).toEqual(['1', '0', '0', '100%']);
    expect(texts(h, 'anp__note')).toEqual([]);
  });

  it('WSD: the decay is keyed, the anneal band is keyed, one guide at 80%', () => {
    const h = render('wsd');
    expect(count(h, /data-hl="cosine"/g)).toBe(0);
    expect(count(h, /data-hl="decay"/g)).toBe(1);
    expect(count(h, /data-hl="mix"/g)).toBe(1);
    expect(h).toMatch(/<rect class="anp__main" x="22" y="66" width="262.4" height="7"><\/rect>/);
    expect(h).toMatch(/<rect class="anp__anneal" x="284.4" y="66" width="65.6" height="7" data-hl="mix"><\/rect>/);
    expect(count(h, /class="anp__hit"/g)).toBe(1);
    expect(count(h, /anp__ramp/g)).toBe(0);
    expect(count(h, /class="anp__guide"/g)).toBe(1);
    expect(h).toContain('<line class="anp__guide" x1="284.4" y1="8" x2="284.4" y2="73"></line>');
    expect(texts(h, 'anp__tick')).toEqual(['1', '0', '0', '80%', '100%']);
  });

  it('branch: the decay and the dashed ramp share the decay key, three candidate bars and the anneal band share mix', () => {
    const h = render('branch');
    expect(count(h, /data-hl="decay"/g)).toBe(1);
    expect(count(h, /data-hl="mix"/g)).toBe(2);
    expect(rects(h, 'anp__cands')).toBe(3);
    expect(count(h, /<rect class="anp__cand" x="186" y="(78|83.5|89)" width="32.8" height="4"><\/rect>/g)).toBe(3);
    expect(count(h, /class="anp__hit"/g)).toBe(2);
    expect(h).toContain('<path class="anp__lr anp__ramp" d="M186,8 L218.8,60"></path>');
    expect(count(h, /class="anp__guide"/g)).toBe(2);
    expect(texts(h, 'anp__tick')).toEqual(['1', '0', '0', '50%', '80%', '100%']);
    expect(texts(h, 'anp__note')).toEqual(['3 份候选数据，各退火一次', '× 3']);
  });

  it('the readouts and the label say where the data change and what one evaluation costs', () => {
    const want: Record<AnnealKind, [string, string, string]> = {
      cosine: ['不换', '100%', '（从头训一遍）'],
      wsd: ['80% 处', '20%', '（重做一次衰减）'],
      branch: ['50%（分叉）和 80% 处', '10%', '（一次短退火）'],
    };
    for (const k of AN_KINDS) {
      const h = render(k);
      const [sw, ev, why] = want[k];
      expect(h, k).toContain(`<b data-v="switch">${sw}</b>`);
      expect(h, k).toContain(`<b data-v="eval">${ev}</b>`);
      expect(text(h.slice(h.indexOf('anp__read'))), k).toContain(`换数据：${sw}评估一份数据要多训：${ev}${why}`);
      expect(count(h, /<p class="anp__row" data-hl="(switch|eval)">/g), k).toBe(2);
    }
    expect(render('cosine')).toContain('aria-label="单阶段余弦：学习率预热以后余弦降到峰值的 10%，数据全程一种配比；换数据：不换；评估一份数据要多训 100%"');
    expect(render('wsd')).toContain('aria-label="WSD 退火换数据：学习率预热、恒定，最后 20% 线性降到 0，80% 处换成退火的配比；换数据：80% 处；评估一份数据要多训 20%"');
    expect(render('branch')).toContain('aria-label="分叉短退火：同一条 WSD 主线，50% 的 checkpoint 上分出 3 次 10% 长的短退火，各混一份候选数据；换数据：50%（分叉）和 80% 处；评估一份数据要多训 10%"');
  });

  it('draws the guides and the bands under the learning rate, and the × 3 label above it', () => {
    const h = render('branch');
    const at = (s: string) => h.indexOf(s);
    expect(at('anp__guide')).toBeLessThan(at('anp__band'));
    expect(at('anp__band')).toBeLessThan(at('anp__cands'));
    expect(at('anp__cands')).toBeLessThan(at('anp__plain'));
    expect(at('anp__plain')).toBeLessThan(at('anp__seg'));
    expect(at('anp__seg')).toBeLessThan(at('>× 3<'));
  });
});
```

数字都能手算：余弦段从 $x = 0.02$ 到 1，正中间 $x = 0.51$ 处是 $(1 + 0.1)/2 = 0.55$；$x = 0.8$ 处是 $0.1 + 0.9 \times \tfrac12(1 + \cos(\pi \cdot 0.78/0.98)) = 0.189$，页面上写 0.19。WSD 在 $x = 0.9$ 处是 $(1 - 0.9)/0.2 = 0.5$。横轴 0 到 1 画在 22 到 350，学习率 0 到 1 画在 60 到 8。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/anneal-recipes.test.tsx`
Expected：`Test Files  1 failed (1)`，`Error: Cannot find module '../../src/components/viz/AnnealTimelinePanel'`（或 `../../src/lib/anneal-recipes`）。

- [ ] **Step 3: 三种调度和坐标**

新建 `src/lib/anneal-recipes.ts`：

```ts
/**
 * mid-training-annealing 页 Compare 的三个面板：同一条训练时间线上的三种做法（示意）。
 * 横轴 x 是训练进度（已训的 token 占总 token 的比例，0 到 1），纵轴是学习率，按峰值归一化（峰值 = 1）；三种做法都先预热前 2%。
 * cosine：预热以后余弦降到峰值的 10%，数据全程一种配比。
 * wsd：预热、恒定，最后 20% 线性降到 0，衰减一开始就换成退火的配比。
 * branch：和 wsd 同一条主线，另外在 50% 的 checkpoint 上分出 3 次短退火（各长 10%，学习率线性降到 0），每次混一份候选数据。
 * 这些数和 mid_training_annealing.py 的 FIG_* 是孪生：1000 步，预热 20 步、恒定 780 步、衰减 200 步，分叉在第 500 步、长 100 步。
 */
export type AnnealKind = 'cosine' | 'wsd' | 'branch';
export const AN_KINDS: readonly AnnealKind[] = ['cosine', 'wsd', 'branch'];
export const AN_NAMES: Record<AnnealKind, string> = { cosine: '单阶段余弦', wsd: 'WSD 退火换数据', branch: '分叉短退火' };

export const AN_WARMUP = 0.02;
/** 余弦的终点：峰值的 10% */
export const AN_FLOOR = 0.1;
/** WSD 的衰减段：最后 20% */
export const AN_DECAY = 0.2;
/** 分叉的 checkpoint 在 50% 处，每次短退火长 10%，一共 3 份候选数据 */
export const AN_BRANCH_AT = 0.5;
export const AN_BRANCH_LEN = 0.1;
export const AN_BRANCH_N = 3;

const inUnit = (x: number) => {
  if (!(x >= 0 && x <= 1)) throw new Error(`x = ${x} needs 0 ≤ x ≤ 1`);
};

/** 单阶段余弦：预热线性升到 1，之后余弦从 1 降到 AN_FLOOR */
export function anCosineLr(x: number): number {
  inUnit(x);
  if (x < AN_WARMUP) return x / AN_WARMUP;
  return AN_FLOOR + (1 - AN_FLOOR) * 0.5 * (1 + Math.cos((Math.PI * (x - AN_WARMUP)) / (1 - AN_WARMUP)));
}

/** WSD：预热线性升到 1，恒定，最后 AN_DECAY 线性降到 0 */
export function anWsdLr(x: number): number {
  inUnit(x);
  if (x < AN_WARMUP) return x / AN_WARMUP;
  if (x < 1 - AN_DECAY) return 1;
  return (1 - x) / AN_DECAY;
}

/** 分叉出去的一次短退火：从 AN_BRANCH_AT 的 checkpoint（学习率 1）开始，AN_BRANCH_LEN 里线性降到 0 */
export function anBranchLr(x: number): number {
  if (!(x >= AN_BRANCH_AT && x <= AN_BRANCH_AT + AN_BRANCH_LEN)) throw new Error(`x = ${x} is outside the branch`);
  return 1 - (x - AN_BRANCH_AT) / AN_BRANCH_LEN;
}

export type AnMix = 'main' | 'anneal' | 'cand';
export interface AnSeg {
  from: number;
  to: number;
  mix: AnMix;
}

/** 主线的数据：cosine 全程是预训练主体的配比，wsd 和 branch 在衰减段换成退火的配比 */
export function anBand(kind: AnnealKind): AnSeg[] {
  if (kind === 'cosine') return [{ from: 0, to: 1, mix: 'main' }];
  return [
    { from: 0, to: 1 - AN_DECAY, mix: 'main' },
    { from: 1 - AN_DECAY, to: 1, mix: 'anneal' },
  ];
}

/** 分叉的短退火各混的一份候选数据：只有 branch 有，每份一段 */
export function anCandidates(kind: AnnealKind): AnSeg[] {
  if (kind !== 'branch') return [];
  return Array.from({ length: AN_BRANCH_N }, () => ({ from: AN_BRANCH_AT, to: AN_BRANCH_AT + AN_BRANCH_LEN, mix: 'cand' as const }));
}

/** 数据在哪些位置换：cosine 不换，wsd 在衰减开始处，branch 还有分叉的 checkpoint */
export function anSwitches(kind: AnnealKind): number[] {
  if (kind === 'cosine') return [];
  if (kind === 'wsd') return [1 - AN_DECAY];
  return [AN_BRANCH_AT, 1 - AN_DECAY];
}

/**
 * 评估一份候选数据要多训多少，按一次完整训练的比例：
 * cosine 中途的 checkpoint 学习率还高，只能把候选数据混进去从头训一遍；wsd 从恒定段最后的 checkpoint 重做一次衰减；branch 做一次短退火。
 */
export function anEvalCost(kind: AnnealKind): number {
  if (kind === 'cosine') return 1;
  if (kind === 'wsd') return AN_DECAY;
  return AN_BRANCH_LEN;
}

/** 百分数，取整：0.8 → '80%' */
export const anPct = (x: number) => `${Math.round(x * 100)}%`;

/** 几何：横轴 0 到 1 画在 X0 到 X1，学习率 0 到 1 画在 BASE 到 TOP；下面是主线的数据带和（只在 branch 里有）候选数据的三条 */
export const ANP = {
  W: 360,
  H: 110,
  X0: 22,
  X1: 350,
  TOP: 8,
  BASE: 60,
  BAND_Y: 66,
  BAND_H: 7,
  CAND_Y: 78,
  CAND_H: 4,
  CAND_GAP: 1.5,
  /** 横轴刻度的字的基线 */
  TICK_Y: 106,
} as const;

const r2 = (x: number) => Math.round(x * 100) / 100;

export function anpX(x: number): number {
  inUnit(x);
  return r2(ANP.X0 + x * (ANP.X1 - ANP.X0));
}

export function anpY(lr: number): number {
  if (!(lr >= 0 && lr <= 1 + 1e-12)) throw new Error(`lr = ${lr}`);
  return r2(ANP.BASE - lr * (ANP.BASE - ANP.TOP));
}

/** 第 j 份候选数据那一条的顶边 */
export function anpCandY(j: number): number {
  if (!(Number.isInteger(j) && j >= 0 && j < AN_BRANCH_N)) throw new Error(`candidate ${j}`);
  return r2(ANP.CAND_Y + j * (ANP.CAND_H + ANP.CAND_GAP));
}

/** 折线：在 [from, to] 上取 n 段，各点 (anpX(x), anpY(f(x))) */
export function anPath(f: (x: number) => number, from: number, to: number, n: number): string {
  if (!(Number.isInteger(n) && n >= 1)) throw new Error(`n = ${n}`);
  const pts = Array.from({ length: n + 1 }, (_, i) => (i === n ? to : from + ((to - from) * i) / n));
  return pts.map((x, i) => `${i === 0 ? 'M' : 'L'}${anpX(x)},${anpY(f(x))}`).join(' ');
}

export interface AnPanel {
  kind: AnnealKind;
  /** 没有联动的那一段学习率（预热和恒定段）；cosine 整条都在 cosine 里，这里是空串 */
  plain: string;
  /** 余弦（只在 cosine 里）或衰减段（wsd、branch）的学习率 */
  lit: string;
  /** 分叉的短退火（只在 branch 里） */
  ramp: string;
  band: AnSeg[];
  cands: AnSeg[];
  /** 横轴刻度 */
  ticks: number[];
  /** 读数：换数据的位置、评估一份数据要多训 */
  switchText: string;
  evalText: string;
}

export function anPanel(kind: AnnealKind): AnPanel {
  const sw = anSwitches(kind);
  const base = { kind, band: anBand(kind), cands: anCandidates(kind), ticks: [0, ...sw, 1], evalText: anPct(anEvalCost(kind)) };
  if (kind === 'cosine') {
    // 预热是一段直线，余弦段取 98 段
    const lit = `M${anpX(0)},${anpY(0)} ${anPath(anCosineLr, AN_WARMUP, 1, 98).replace(/^M/, 'L')}`;
    return { ...base, plain: '', lit, ramp: '', switchText: '不换' };
  }
  const plain = anPath(anWsdLr, 0, AN_WARMUP, 1) + ` L${anpX(1 - AN_DECAY)},${anpY(1)}`;
  const lit = anPath(anWsdLr, 1 - AN_DECAY, 1, 1);
  if (kind === 'wsd') return { ...base, plain, lit, ramp: '', switchText: `${anPct(1 - AN_DECAY)} 处` };
  return {
    ...base,
    plain,
    lit,
    ramp: anPath(anBranchLr, AN_BRANCH_AT, AN_BRANCH_AT + AN_BRANCH_LEN, 1),
    switchText: `${anPct(AN_BRANCH_AT)}（分叉）和 ${anPct(1 - AN_DECAY)} 处`,
  };
}
```

- [ ] **Step 4: 组件**

新建 `src/components/viz/AnnealTimelinePanel.tsx`：

```tsx
import { AN_BRANCH_AT, AN_BRANCH_LEN, AN_BRANCH_N, AN_DECAY, AN_FLOOR, AN_NAMES, ANP, anPanel, anPct, anpCandY, anpX, anpY, type AnnealKind } from '../../lib/anneal-recipes';
import { Board } from './primitives/Board';

interface Props {
  kind: AnnealKind;
}

const tick = (x: number) => (x === 0 ? '0' : anPct(x));

/**
 * mid-training-annealing 页 Compare 面板（静态）：横轴是训练进度，主色的线是学习率（按峰值归一化），下面一条是主线的数据，
 * 灰色是预训练主体的配比、绿色是退火的配比；branch 里虚线是从 50% 的 checkpoint 分出去的短退火，它下面三条警示色的是三份候选数据。
 * 联动 key：cosine（余弦的学习率 ↔ mid_training_annealing.py 里 cosine_lr 的余弦一行）、
 * decay（衰减段和短退火的学习率 ↔ wsd_lr 的衰减一行）、mix（退火配比和候选数据的条 ↔ phase_mixture 的 return）、
 * switch（「换数据」一行读数 ↔ 维度表「换数据的时机」一列）、eval（「评估一份数据要多训」一行读数 ↔ 维度表「评估一份数据」一列）。
 */
export default function AnnealTimelinePanel({ kind }: Props) {
  const p = anPanel(kind);
  const desc: Record<AnnealKind, string> = {
    cosine: `学习率预热以后余弦降到峰值的 ${anPct(AN_FLOOR)}，数据全程一种配比`,
    wsd: `学习率预热、恒定，最后 ${anPct(AN_DECAY)} 线性降到 0，${anPct(1 - AN_DECAY)} 处换成退火的配比`,
    branch: `同一条 WSD 主线，${anPct(AN_BRANCH_AT)} 的 checkpoint 上分出 ${AN_BRANCH_N} 次 ${anPct(AN_BRANCH_LEN)} 长的短退火，各混一份候选数据`,
  };
  const label = `${AN_NAMES[kind]}：${desc[kind]}；换数据：${p.switchText}；评估一份数据要多训 ${p.evalText}`;
  const litKey = kind === 'cosine' ? 'cosine' : 'decay';
  const bandBottom = ANP.BAND_Y + ANP.BAND_H;
  return (
    <div className="anp" data-anp={kind}>
      <Board width={ANP.W} height={ANP.H} label={label} framed={false}>
        <line className="anp__axis" x1={ANP.X0} y1={ANP.BASE} x2={ANP.X1} y2={ANP.BASE} />
        <text className="anp__tick" x={ANP.X0 - 4} y={ANP.TOP + 3} textAnchor="end">
          1
        </text>
        <text className="anp__tick" x={ANP.X0 - 4} y={ANP.BASE + 3} textAnchor="end">
          0
        </text>
        {p.ticks.slice(1, -1).map((x) => (
          <line key={x} className="anp__guide" x1={anpX(x)} y1={ANP.TOP} x2={anpX(x)} y2={bandBottom} />
        ))}
        <g className="anp__band">
          {p.band.map((s) => (
            <rect
              key={s.mix}
              className={`anp__${s.mix}`}
              x={anpX(s.from)}
              y={ANP.BAND_Y}
              width={Math.round((anpX(s.to) - anpX(s.from)) * 100) / 100}
              height={ANP.BAND_H}
              {...(s.mix === 'main' ? {} : { 'data-hl': 'mix' })}
            />
          ))}
        </g>
        {p.cands.length > 0 && (
          <g className="anp__cands" data-hl="mix">
            {p.cands.map((s, j) => (
              <rect key={j} className="anp__cand" x={anpX(s.from)} y={anpCandY(j)} width={Math.round((anpX(s.to) - anpX(s.from)) * 100) / 100} height={ANP.CAND_H} />
            ))}
          </g>
        )}
        {p.cands.length > 0 && (
          <text className="anp__note" x={anpX(AN_BRANCH_AT + AN_BRANCH_LEN) + 4} y={anpCandY(AN_BRANCH_N - 1) + ANP.CAND_H}>
            {`${AN_BRANCH_N} 份候选数据，各退火一次`}
          </text>
        )}
        {p.plain && <path className="anp__lr anp__plain" d={p.plain} />}
        <g className="anp__seg" data-hl={litKey}>
          <path className="anp__hit" d={p.lit} />
          <path className="anp__lr" d={p.lit} />
          {p.ramp && <path className="anp__hit" d={p.ramp} />}
          {p.ramp && <path className="anp__lr anp__ramp" d={p.ramp} />}
        </g>
        {p.ramp && (
          <text className="anp__note" x={anpX(AN_BRANCH_AT + AN_BRANCH_LEN / 2) + 5} y={anpY(0.5)}>
            {`× ${AN_BRANCH_N}`}
          </text>
        )}
        {p.ticks.map((x) => (
          <text key={x} className="anp__tick" x={anpX(x)} y={ANP.TICK_Y} textAnchor={x === 0 ? 'start' : x === 1 ? 'end' : 'middle'}>
            {tick(x)}
          </text>
        ))}
      </Board>
      <div className="anp__read">
        <p className="anp__row" data-hl="switch">
          {'换数据：'}
          <b data-v="switch">{p.switchText}</b>
        </p>
        <p className="anp__row" data-hl="eval">
          {'评估一份数据要多训：'}
          <b data-v="eval">{p.evalText}</b>
          {kind === 'cosine' ? '（从头训一遍）' : kind === 'wsd' ? '（重做一次衰减）' : '（一次短退火）'}
        </p>
      </div>
    </div>
  );
}
```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/anneal-recipes.test.tsx`
Expected：`Tests  13 passed (13)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- AnnealTimelinePanel（mid-training-annealing 的「图示」：同一条训练时间线上的三种做法） ---------- */
/* 三个面板上下排成一列，横轴对齐；差别看维度表，不画箭头 */
.cmp:has(.anp) .cmp__panels { grid-auto-flow: row; grid-template-columns: minmax(0, 1fr); grid-auto-columns: auto; gap: 8px; }
.cmp:has(.anp) .cmp__arrow { display: none; }
.anp .viz-svg { max-width: 460px; margin: 4px auto 6px; }
.viz-svg .anp__tick { font-size: 8px; fill: var(--text-2); }
.viz-svg .anp__note { font-size: 8px; fill: var(--text); }
.viz-svg .anp__tick, .viz-svg .anp__note { font-family: var(--font-sans); pointer-events: none; }
.anp__axis { stroke: var(--viz-muted); stroke-width: 0.8; }
.viz-svg .anp__guide { stroke: var(--text-2); stroke-width: 0.6; stroke-dasharray: 2 2; pointer-events: none; }
/* 主色的线是学习率，虚线是分叉的短退火；没有联动的一段（预热和恒定段）不接指针，细线下面垫一条透明的粗线接指针 */
.anp__lr { fill: none; stroke: var(--accent); stroke-width: 1.6; }
.anp__ramp { stroke-dasharray: 3 2; }
.viz-svg .anp__plain { pointer-events: none; }
.viz-svg .anp__hit, .viz-svg [data-hl-on] .anp__hit { fill: none; stroke: transparent; stroke-width: 10px; }
/* 数据：灰色是预训练主体的配比（不接指针），绿色是退火的配比，警示色是候选数据 */
.anp__main { fill: var(--viz-muted); fill-opacity: 0.55; }
.viz-svg .anp__main { pointer-events: none; }
.anp__anneal { fill: var(--ok); }
.anp__cand { fill: var(--warn); }
.anp__read { margin: 2px 0 0; font-size: 0.75rem; line-height: 1.7; }
.anp__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.anp__read b { color: var(--accent); }
.anp__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
```

三个面板上下排成一列，横轴对齐，读者从上往下比；手机上也是一列。学习率是主色的线，数据是线下面的一条：灰色是预训练主体的配比（不接指针），绿色（`--ok`）是退火的配比，警示色是候选数据。点亮时由全局的规则描边（`--link-hl`）。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/anneal-recipes.test.tsx`，看到失败后恢复（先 `cp <文件> .superpowers/sdd/11c-logs/bak/<文件名>.bak`，看完 `cp` 回来，再 `cmp` 确认一样）。第 1 到 21 条改 `src/lib/anneal-recipes.ts`，第 22 到 34 条改 `src/components/viz/AnnealTimelinePanel.tsx`：

1. `AN_FLOOR + (1 - AN_FLOOR) * 0.5 *` 改成 `(1 - AN_FLOOR) * 0.5 *`（余弦忘了终点，降到 0）：`2 failed`
2. `Math.cos((Math.PI * (x - AN_WARMUP)) / (1 - AN_WARMUP))` 改成 `Math.cos(Math.PI * x)`（余弦从 0 而不是从预热结束算起）：`2 failed`
3. `return (1 - x) / AN_DECAY;` 改成 `return (1 - x) / (1 - AN_DECAY);`（衰减段的斜率按错的长度算）：`2 failed`
4. `export const AN_WARMUP = 0.02;` 改成 `export const AN_WARMUP = 0.05;`（预热长了）：`4 failed`
5. `return 1 - (x - AN_BRANCH_AT) / AN_BRANCH_LEN;` 改成 `return 1 - (x - AN_BRANCH_AT) / AN_DECAY;`（短退火按 WSD 的衰减长度降）：`3 failed`
6. `{ from: 1 - AN_DECAY, to: 1, mix: 'anneal' },` 改成 `{ from: 1 - AN_DECAY, to: 1, mix: 'main' },`（衰减段不换数据）：`3 failed`
7. `if (kind !== 'branch') return [];` 改成 `if (kind === 'cosine') return [];`（WSD 也画了候选数据）：`2 failed`
8. `return [AN_BRANCH_AT, 1 - AN_DECAY];` 改成 `return [1 - AN_DECAY];`（分叉的地方不算换数据）：`3 failed`
9. `if (kind === 'wsd') return AN_DECAY;` 改成 `if (kind === 'wsd') return 1;`（WSD 评估一份数据也要从头训）：`3 failed`
10. `return AN_BRANCH_LEN;` 改成 `return AN_DECAY;`（短退火按衰减段的长度算成本）：`3 failed`
11. `return r2(ANP.X0 + x * (ANP.X1 - ANP.X0));` 改成 `return r2(ANP.X0 + x * ANP.X1);`（横轴画出了画板）：`5 failed`
12. `return r2(ANP.BASE - lr * (ANP.BASE - ANP.TOP));` 改成 `return r2(ANP.TOP + lr * (ANP.BASE - ANP.TOP));`（纵轴上下颠倒）：`4 failed`
13. `return r2(ANP.CAND_Y + j * (ANP.CAND_H + ANP.CAND_GAP));` 改成 `return r2(ANP.CAND_Y + j * ANP.CAND_H);`（三条候选数据挤在一起）：`2 failed`
14. `j >= 0 && j < AN_BRANCH_N))` 改成 `j >= 0 && j <= AN_BRANCH_N))`（多出第 4 条）：`1 failed`
15. `(i === n ? to : from + ((to - from) * i) / n)` 改成 `(from + ((to - from) * i) / (n + 1))`（折线到不了终点）：`3 failed`
16. `ticks: [0, ...sw, 1]` 改成 `ticks: [0, 1]`（换数据的地方没有刻度）：`3 failed`
17. `if (kind === 'wsd') return [1 - AN_DECAY];` 改成 `if (kind === 'wsd') return [AN_DECAY];`（WSD 换数据的位置写成了衰减段的长度）：`3 failed`
18. `ramp: anPath(anBranchLr, AN_BRANCH_AT, AN_BRANCH_AT + AN_BRANCH_LEN, 1),` 改成 `ramp: anPath(anWsdLr, 1 - AN_DECAY, 1, 1),`（短退火画在了主线的衰减段上）：`2 failed`
19. `anPath(anCosineLr, AN_WARMUP, 1, 98)` 改成 `anPath(anCosineLr, 0, 1, 98)`（余弦段从 0 开始取点，预热画了两遍）：`1 failed`
20. `L${anpX(1 - AN_DECAY)},${anpY(1)}` 改成 `L${anpX(1)},${anpY(1)}`（恒定段一直画到终点）：`1 failed`
21. `cosine: '单阶段余弦', wsd: 'WSD 退火换数据'` 改成 `cosine: 'WSD 退火换数据', wsd: '单阶段余弦'`（两个面板的名字对调）：`2 failed`
22. `const litKey = kind === 'cosine' ? 'cosine' : 'decay';` 改成 `const litKey = kind === 'cosine' ? 'decay' : 'cosine';`（联动 key 对调）：`3 failed`
23. `{...(s.mix === 'main' ? {} : { 'data-hl': 'mix' })}` 改成 `{...{ 'data-hl': 'mix' }}`（预训练主体的配比也挂上 mix）：`3 failed`
24. `<g className="anp__cands" data-hl="mix">` 改成 `<g className="anp__cands">`（候选数据不联动）：`1 failed`
25. `{p.plain && <path className="anp__lr anp__plain" d={p.plain} />}` 改成 `{p.plain && <path className="anp__lr" d={p.plain} />}`（没有联动的一段也接指针）：`1 failed`
26. 删掉 `          <path className="anp__hit" d={p.lit} />` 这一行（细线下面没有透明的粗线）：`3 failed`
27. `{p.ramp && <path className="anp__lr anp__ramp" d={p.ramp} />}` 改成 `{p.ramp && <path className="anp__lr" d={p.ramp} />}`（短退火不是虚线）：`1 failed`
28. `const tick = (x: number) => (x === 0 ? '0' : anPct(x));` 改成 `const tick = (x: number) => anPct(x);`（起点写成 0%）：`3 failed`
29. `<b data-v="switch">{p.switchText}</b>` 改成 `<b data-v="switch">{p.evalText}</b>`（两个读数串了）：`1 failed`
30. `kind === 'wsd' ? '（重做一次衰减）' : '（一次短退火）'` 改成 `kind === 'wsd' ? '（一次短退火）' : '（重做一次衰减）'`（括号里的说明对调）：`1 failed`
31. `× ${AN_BRANCH_N}` 改成 `× ${AN_BRANCH_N - 1}`（短退火的次数写错）：`2 failed`
32. `；换数据：${p.switchText}；评估一份数据要多训` 改成 `；评估一份数据要多训`（读屏的说明少了换数据的位置）：`1 failed`
33. `降到峰值的 ${anPct(AN_FLOOR)}` 改成 `降到峰值的 ${anPct(AN_DECAY)}`（读屏的说明写错终点）：`1 failed`
34. `y2={bandBottom}` 改成 `y2={ANP.BASE}`（竖的虚线只画到横轴）：`1 failed`

第 1 到 5 条是三种调度的形状（余弦的终点、余弦从哪算起、衰减的斜率、预热的长度、短退火的长度），第 6 到 10 条是数据、候选、换数据的位置和评估成本，第 11 到 20 条是坐标、守卫、折线和路径，第 21 条起是名字、key、指针、虚线、刻度、读数、读屏说明的对调与改动。

- [ ] **Step 8: README**

`README.md`，图组件清单，在 `MlpBackpropStepper` 那一条前面插入一条（接在 `MtpStepper` 后面）：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `AnnealTimelinePanel`（mid-training-annealing 的 Compare 面板，静态）：`<AnnealTimelinePanel kind="cosine|wsd|branch" />`。三个面板上下排成一列，横轴都是训练进度（0 到 100%），主色的线是按峰值归一化的学习率，下面一条是主线的数据（灰色是预训练主体的配比，绿色是退火的配比）：单阶段余弦预热 2% 以后降到峰值的 10%，数据不换；WSD 恒定到 80%，最后 20% 线性降到 0，同时换成退火的配比；分叉短退火是同一条 WSD 主线，再从 50% 的 checkpoint 分出 3 次 10% 长的短退火（虚线），下面三条警示色的是三份候选数据。读数是换数据的位置和评估一份数据要多训多少（100%、20%、10%），形状和数在 `src/lib/anneal-recipes.ts`，和 `solutions/pretraining/mid_training_annealing.py` 的 `FIG_*` 一样。联动 key：`cosine`（余弦的学习率）、`decay`（衰减段和短退火的学习率）、`mix`（退火配比和候选数据的条）、`switch`（「换数据」一行和维度表「换数据的时机」一列）、`eval`（「评估一份数据要多训」一行和维度表「评估一份数据」一列）。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  129 passed (129)`、`Tests  1162 passed (1162)`（多了本任务的 13 个）；pytest `1000 passed`（和 Task 4 一样）；`108 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（在仓库根目录跑；没有这个 venv 就跳过）
Expected：`1000 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test`
Expected：0 failed，`1507 passed`、`11 skipped`（和 Task 4 一样，这个任务只加单元测试，面板还没有页面用）。跑完 `lsof -nP -iTCP:4397 -sTCP:LISTEN` 没有输出。演练时 `synthetic-data` 的一条在等图水合时超时（机器负载 100 以上），单独重跑那个 spec `12 passed`。

图里的字（`src/lib/` 和组件里的中文字符串）照页面的措辞和缩写规则（构建只查 MDX，见「10c 审核后确认的事实」）：

```bash
command grep -n "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少" src/lib/anneal-recipes.ts src/components/viz/AnnealTimelinePanel.tsx
for f in src/lib/anneal-recipes.ts src/components/viz/AnnealTimelinePanel.tsx; do python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^\s*(//|/?\*).*$","",s); print(sys.argv[1].split("/")[-1], sorted({w for t in re.findall(r"[\x27\x60\"]([^\x27\x60\"\n]*[\u4e00-\u9fff][^\x27\x60\"\n]*)[\x27\x60\"]|>([^<>{}\n]*[\u4e00-\u9fff][^<>{}\n]*)<", s) for x in t for w in re.findall(r"(?<![A-Za-z0-9_])[A-Z][A-Z0-9]+(?![A-Za-z0-9_])", x)}))' "$f"; done
```

Expected：第一条没有输出；第二条打印 `anneal-recipes.ts ['WSD']`、`AnnealTimelinePanel.tsx ['WSD']`（`WSD` 在 Task 6 登记）。

Run: `command grep -nE '^\s*(//|/\*|\*)' src/lib/anneal-recipes.ts src/components/viz/AnnealTimelinePanel.tsx tests/unit/anneal-recipes.test.tsx | command grep -wE "LR|EMA|TPP|NLL|FLOP|KD|CE|SWA|CPT"`
Expected：没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/anneal-recipes.ts src/components/viz/AnnealTimelinePanel.tsx tests/unit/anneal-recipes.test.tsx src/styles/viz.css README.md
git commit -m "feat: AnnealTimelinePanel for mid-training-annealing (three recipes on one training timeline, stacked so their progress axes line up, the learning rate normalised to its peak with a 2% warmup in each: a single cosine down to 10% of the peak with one data mixture throughout; WSD, constant up to 80% and linear to 0 over the last 20%, switching to the anneal mixture where the decay starts; and the same WSD run with 3 short anneals of 10% each branching from the 50% checkpoint, drawn dashed, each with one candidate dataset; the readouts give where the data change and what evaluating one dataset costs, 100%, 20% and 10% of a full run; the lib computes the schedules, the data bands, the switch points and the costs, the twins of mid_training_annealing.py's FIG_*, and the unit test pins the curves, including 0.55 halfway through the cosine and 0.19 at 80%, the paths, the bands, the keys and the readouts)"
```

---

### Task 6: mid-training-annealing 知识点（纯 Python 解法 + 页面 + E2E），缩写表登记 `WSD`

**推荐模型：** standard（内容照抄；data-mixing 的两句、`related` 和它的 spec，Task 2 的 `related`、一句和 spec，缩写表一处，README 两处按原文替换）

**Files:**
- Create: `solutions/pretraining/mid_training_annealing.py`、`solutions/pretraining/test_mid_training_annealing.py`、`src/content/topics/pretraining/mid-training-annealing.mdx`、`tests/e2e/mid-training-annealing.spec.ts`
- Modify: `src/content/topics/pretraining/data-mixing.mdx`（`datamix-why` 的答案和「直觉」各一句、`related`）、`tests/e2e/data-mixing.spec.ts`（`related` 的断言）、`src/content/topics/pretraining/pretraining-distillation.mdx`（`related`、`ptdistill-vs-sft` 追问末尾一句）、`tests/e2e/pretraining-distillation.spec.ts`（`related` 的断言）、`src/data/glossary.ts`（新增 `WSD`）、`README.md`（联动 key、现有的解法）

**Interfaces:**
- Consumes：Task 5 的 `AnnealTimelinePanel`（默认导出，`kind` 是 `'cosine' | 'wsd' | 'branch'`）和五个联动 key（`cosine`、`decay`、`mix`、`switch`、`eval`）；data-mixing 和 Task 2 的页面标题（见「依赖已有页面的原文」）。
- Produces：
  - 页面 `pretraining/mid-training-annealing`：标题「Mid-training 与退火：最后阶段喂什么数据」，`order: 10`，5 道题 `midtrain-what`（概念）、`midtrain-why-decay`（概念）、`midtrain-eval-data`（计算）、`midtrain-compare`（对比）、`midtrain-mix-risk`（开放），没有手撕题；`related: [data-mixing, pretraining-distillation]`（Task 8 加上 `mid-training-for-rl`）。「直觉」最后一句是「推理和 RL（强化学习）之前的 mid-training 该放什么数据，留给本模块的下一页。」，Task 8 把它换成指向 Task 8 页面的一句。
  - `mid_training_annealing.py`：区域外的 `FIG_WARMUP`、`FIG_STABLE`、`FIG_DECAY`、`FIG_FLOOR`、`FIG_BRANCH_AT`、`FIG_BRANCH_LEN`（20、780、200、0.1、500、100，和 Task 5 的图一样）；区域里的 `wsd_lr(step, warmup, stable, decay, peak)`、`cosine_lr(step, total, warmup, peak, floor)`、`phase_mixture(step, boundary, mix_main, mix_anneal)`、`tokens_per_source(total_steps, boundary, mix_main, mix_anneal, tokens_per_step)`、`staged_sample(docs, total_steps, boundary, mix_main, mix_anneal, seed)`。后面的任务不导入它。
  - 缩写表新增 `WSD`，`topic` 指向本页。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/pretraining/test_mid_training_annealing.py`：

```python
import math
from collections import Counter

import pytest

from mid_training_annealing import (
    FIG_BRANCH_AT,
    FIG_BRANCH_LEN,
    FIG_DECAY,
    FIG_FLOOR,
    FIG_STABLE,
    FIG_WARMUP,
    cosine_lr,
    phase_mixture,
    staged_sample,
    tokens_per_source,
    wsd_lr,
)

MAIN = {"web": 0.8, "code": 0.2}
ANNEAL = {"web": 0.4, "code": 0.2, "math": 0.4}


def close(a, b):
    # 只差浮点的舍入（几个 ulp）：rel_tol=0，绝对误差 1e-12
    return math.isclose(a, b, rel_tol=0, abs_tol=1e-12)


def test_figure_constants_are_the_page_figure():
    assert (FIG_WARMUP, FIG_STABLE, FIG_DECAY, FIG_FLOOR, FIG_BRANCH_AT, FIG_BRANCH_LEN) == (20, 780, 200, 0.1, 500, 100)
    assert FIG_WARMUP + FIG_STABLE + FIG_DECAY == 1000


def test_wsd_warms_up_holds_then_decays_linearly_to_zero():
    lr = lambda s: wsd_lr(s, FIG_WARMUP, FIG_STABLE, FIG_DECAY, 1.0)
    assert lr(0) == 0
    assert close(lr(10), 0.5)
    assert lr(20) == 1
    assert lr(799) == 1
    assert lr(800) == 1  # 衰减的第一步还是峰值
    assert lr(801) < 1
    assert close(lr(900), 0.5)
    assert close(lr(999), 1 / 200)
    assert lr(1000) == 0
    with pytest.raises(ValueError, match="step = -1"):
        lr(-1)
    with pytest.raises(ValueError, match="step = 1001"):
        lr(1001)


def test_wsd_uses_every_parameter():
    assert close(wsd_lr(5, 10, 780, 200, 1.0), 0.5)  # warmup
    assert wsd_lr(850, 20, 880, 100, 1.0) == 1  # stable：恒定段长了，850 还在恒定段
    assert close(wsd_lr(850, 20, 780, 100, 1.0), 0.5)  # decay：衰减段短了
    assert close(wsd_lr(900, 20, 780, 200, 3.0), 1.5)  # peak


def test_cosine_falls_from_the_peak_to_the_floor():
    lr = lambda s, floor=FIG_FLOOR, peak=1.0: cosine_lr(s, 1000, FIG_WARMUP, peak, floor)
    assert lr(0) == 0
    assert close(lr(10), 0.5)
    assert lr(20) == 1
    assert close(lr(510), 0.55)  # 余弦段的正中间：(1 + 0.1) / 2
    assert close(lr(500), 0.5644232099072449)
    assert close(lr(800), 0.18936387015941958)
    assert f"{lr(800):.2f}" == "0.19"  # 页面上的数：WSD 开始衰减的地方，余弦已经降到峰值的 0.19
    assert close(lr(1000), 0.1)
    assert close(lr(1000, floor=0.0), 0.0)  # floor
    assert close(lr(510, peak=2.0), 1.05)  # peak
    assert close(cosine_lr(5, 1000, 10, 1.0, 0.1), 0.5)  # warmup
    assert close(cosine_lr(505, 990, 20, 1.0, 0.1), 0.55)  # total
    vals = [lr(s) for s in range(20, 1001)]
    assert all(b < a for a, b in zip(vals, vals[1:]))  # 预热以后一路往下
    with pytest.raises(ValueError, match="step = 1001"):
        lr(1001)


def test_the_mixture_switches_at_the_boundary_step_itself():
    assert phase_mixture(799, 800, MAIN, ANNEAL) is MAIN
    assert phase_mixture(800, 800, MAIN, ANNEAL) is ANNEAL
    assert phase_mixture(0, 0, MAIN, ANNEAL) is ANNEAL
    with pytest.raises(ValueError, match="sum to 1"):
        phase_mixture(0, 800, {"web": 0.9}, ANNEAL)
    with pytest.raises(ValueError, match="non-negative"):
        phase_mixture(0, 800, MAIN, {"web": 1.2, "math": -0.2})


def test_tokens_per_source_add_up_and_follow_both_phases():
    t = tokens_per_source(1000, 800, MAIN, ANNEAL, 1000)
    # 浮点的乘法只差舍入：rel_tol=0，绝对误差 1e-6 个 token
    want = {"web": 0.8 * 800e3 + 0.4 * 200e3, "code": 0.2 * 1000e3, "math": 0.4 * 200e3}
    assert set(t) == set(want)
    for k in want:
        assert math.isclose(t[k], want[k], rel_tol=0, abs_tol=1e-6), k
    assert math.isclose(sum(t.values()), 1000 * 1000, rel_tol=0, abs_tol=1e-6)
    assert math.isclose(t["math"], 80_000, rel_tol=0, abs_tol=1e-6)  # 只在退火里有：200 步 × 0.4 × 1000
    t9 = tokens_per_source(1000, 900, MAIN, ANNEAL, 1000)  # boundary
    assert math.isclose(t9["math"], 40_000, rel_tol=0, abs_tol=1e-6)
    assert math.isclose(tokens_per_source(1000, 800, MAIN, ANNEAL, 10)["math"], 800, rel_tol=0, abs_tol=1e-9)  # tokens_per_step
    assert math.isclose(tokens_per_source(500, 400, MAIN, ANNEAL, 1000)["math"], 40_000, rel_tol=0, abs_tol=1e-6)  # total_steps
    with pytest.raises(ValueError, match="boundary = 1001"):
        tokens_per_source(1000, 1001, MAIN, ANNEAL, 1000)


def docs(n_web=100, n_code=40, n_math=30):
    return {
        "web": [f"web-{i}" for i in range(n_web)],
        "code": [f"code-{i}" for i in range(n_code)],
        "math": [f"math-{i}" for i in range(n_math)],
    }


def test_the_sampler_never_repeats_a_document_and_math_only_comes_after_the_boundary():
    out = staged_sample(docs(), 100, 80, MAIN, ANNEAL, seed=0)
    assert len(out) == 100
    assert len(set(out)) == 100  # 不放回：没有一篇文档出现两次
    assert all(doc.startswith(src) for src, doc in out)
    first_math = min(i for i, (src, _) in enumerate(out) if src == "math")
    assert first_math >= 80  # 数学只在退火的配比里
    web = [doc for src, doc in out if src == "web"]
    assert web[:3] != ["web-99", "web-98", "web-97"]  # 洗过牌：不是按原来的顺序从末尾往前取
    assert out == staged_sample(docs(), 100, 80, MAIN, ANNEAL, seed=0)  # 同一个种子，同一串
    assert out != staged_sample(docs(), 100, 80, MAIN, ANNEAL, seed=1)  # seed


def test_the_sampler_raises_when_a_source_runs_out():
    with pytest.raises(ValueError, match="'code' ran out"):
        staged_sample(docs(n_code=5), 100, 80, MAIN, ANNEAL, seed=0)


def test_the_sampler_follows_each_phase_weights():
    d = {"a": [f"a-{i}" for i in range(2000)], "b": [f"b-{i}" for i in range(2000)]}
    out = staged_sample(d, 2000, 1000, {"a": 0.9, "b": 0.1}, {"a": 0.1, "b": 0.9}, seed=0)
    head = Counter(src for src, _ in out[:1000])
    tail = Counter(src for src, _ in out[1000:])
    # 1000 次、p = 0.9 的二项分布，标准差约 9.5；区间放到 ±50，种子固定
    assert 850 <= head["a"] <= 950
    assert 850 <= tail["b"] <= 950
```

浮点的比较用 `math.isclose(a, b, rel_tol=0, abs_tol=1e-12)`（理由写在 `close` 的注释里）。每个参数都有一条断言用到：`wsd_lr` 和 `cosine_lr` 的每个参数各改一次看输出变不变，`tokens_per_step`、`seed` 和两个配比也一样。页面上的数也锁住：图里余弦正中间的 0.55、80% 处的 0.19。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/pretraining/test_mid_training_annealing.py`
Expected：`ModuleNotFoundError: No module named 'mid_training_annealing'`，`1 error during collection`。

- [ ] **Step 3: 解法**

新建 `solutions/pretraining/mid_training_annealing.py`：

```python
"""分阶段的数据采样（纯 Python）：WSD 学习率（预热、恒定、最后一段线性降到 0）和对照用的单阶段余弦；
退火从某一步起换成退火的配比；按阶段算每个来源分到多少 token；每个来源不放回地取文档的采样器。
FIG_* 与 mid-training-annealing 页的图（src/lib/anneal-recipes.ts）一样：1000 步，预热 20 步、恒定 780 步、衰减 200 步，
余弦降到峰值的 10%，分叉的短退火从第 500 步开始、长 100 步。"""

import math
import random

FIG_WARMUP = 20
FIG_STABLE = 780
FIG_DECAY = 200
FIG_FLOOR = 0.1
FIG_BRANCH_AT = 500
FIG_BRANCH_LEN = 100


# @region:main
def wsd_lr(step, warmup, stable, decay, peak):
    # @step:1 WSD：前 warmup 步线性升到 peak，接着 stable 步不变，最后 decay 步线性降到 0（第 total 步是 0）
    total = warmup + stable + decay
    if not 0 <= step <= total:
        raise ValueError(f"step = {step} is not in [0, {total}]")
    if step < warmup:
        return peak * step / warmup
    if step < warmup + stable:
        return peak
    return peak * (total - step) / decay  # @hl:decay


def cosine_lr(step, total, warmup, peak, floor):
    # @step:2 对照：单阶段余弦，预热以后沿半个余弦从 peak 降到 floor；总步数 total 要事先定好
    if not 0 <= step <= total:
        raise ValueError(f"step = {step} is not in [0, {total}]")
    if step < warmup:
        return step / warmup * peak
    t = (step - warmup) / (total - warmup)
    return floor + (peak - floor) * 0.5 * (1 + math.cos(math.pi * t))  # @hl:cosine


def phase_mixture(step, boundary, mix_main, mix_anneal):
    # @step:3 退火从第 boundary 步开始：之前按预训练主体的配比 mix_main 取数据，从这一步起按退火的配比 mix_anneal
    for mix in (mix_main, mix_anneal):
        if min(mix.values()) < 0 or abs(sum(mix.values()) - 1) > 1e-9:
            raise ValueError(f"mixture {mix} must be non-negative and sum to 1")
    # ⚠️ 用 >=：第 boundary 步本身已经是退火
    return mix_anneal if step >= boundary else mix_main  # @hl:mix


def tokens_per_source(total_steps, boundary, mix_main, mix_anneal, tokens_per_step):
    # @step:4 每个来源一共分到多少 token：主体 boundary 步，退火 total_steps − boundary 步，每步 tokens_per_step 个
    if not 0 <= boundary <= total_steps:
        raise ValueError(f"boundary = {boundary} is not in [0, {total_steps}]")
    out = {}
    for mix, steps in ((mix_main, boundary), (mix_anneal, total_steps - boundary)):
        for source, w in mix.items():
            out[source] = out.get(source, 0.0) + w * steps * tokens_per_step
    return out


def staged_sample(docs, total_steps, boundary, mix_main, mix_anneal, seed):
    # @step:5 采样器：每一步按这一步的配比挑一个来源，再从这个来源里不放回地取一篇文档
    # 💡 每个来源先洗一次牌、再从末尾一篇篇取，同一篇文档不会出现两次
    rng = random.Random(seed)
    pools = {source: rng.sample(list(d), len(d)) for source, d in sorted(docs.items())}
    out = []
    for step in range(total_steps):
        mix = phase_mixture(step, boundary, mix_main, mix_anneal)
        names = sorted(mix)
        source = rng.choices(names, weights=[mix[n] for n in names])[0]
        if not pools[source]:
            raise ValueError(f"source {source!r} ran out at step {step}")
        out.append((source, pools[source].pop()))
    return out
# @endregion
```

区域里最长的一行代码 87 列（`staged_sample` 里洗牌的那一行），最长的注释 69 列（汉字和 emoji 按两列算；行尾的 `# @hl` 标记和 `# @step` 那一行不算），1280 下代码框不横向滚动（Step 12 用 `pre-scroll.mjs` 核对）。`FIG_*` 放在区域外，和 Task 5 的 `AN_*` 一一对应（图的 1000 步对 `AN_*` 的 0 到 1）；页面上不显示。洗牌用 `random.Random(seed)`，不用 NumPy：本页的解法是纯 Python。

- [ ] **Step 4: 跑测试，确认通过（两种 Python）**

Run: `npm run test:py -- solutions/pretraining/test_mid_training_annealing.py`
Expected：`9 passed`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest solutions/pretraining/test_mid_training_annealing.py`（在仓库根目录跑；没有这个 venv 就跳过，在报告里说）
Expected：`9 passed`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/pretraining/test_mid_training_annealing.py -q -o addopts=`，看到失败后恢复（先 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`，再 `cp solutions/pretraining/mid_training_annealing.py .superpowers/sdd/11c-logs/bak/mid_training_annealing.py.bak`，看完 `cp` 回来，再 `cmp`）：

1. `return mix_anneal if step >= boundary else mix_main  # @hl:mix` 改成 `return mix_anneal if step > boundary else mix_main  # @hl:mix`（换配比晚了一步，第 boundary 步还是主体的配比）：`1 failed`
2. `for mix, steps in ((mix_main, boundary), (mix_anneal, total_steps - boundary)):` 改成 `for mix, steps in ((mix_main, boundary), (mix_main, total_steps - boundary)):`（退火的配比被忽略）：`1 failed`
3. `out.append((source, pools[source].pop()))` 改成 `out.append((source, rng.choice(docs[source])))`（有放回地取）：`2 failed`
4. `mix = phase_mixture(step, boundary, mix_main, mix_anneal)` 改成 `mix = phase_mixture(step, boundary, mix_main, mix_main)`（采样器忘了退火）：`2 failed`
5. `source = rng.choices(names, weights=[mix[n] for n in names])[0]` 改成 `source = rng.choice(names)`（来源按均匀分布挑）：`2 failed`
6. `if not pools[source]:` 改成 `if False:`（来源取完了不报错）：`1 failed`
7. `return peak * (total - step) / decay  # @hl:decay` 改成 `return peak * (total - step - 1) / decay  # @hl:decay`（衰减差一步，最后一步不是 peak/decay）：`2 failed`
8. `if step < warmup + stable:` 改成 `if step < stable:`（恒定段从第 0 步数起）：`1 failed`
9. `return peak * step / warmup` 改成 `return peak * (step + 1) / warmup`（WSD 的预热从第 1 步的值算起）：`2 failed`
10. `total = warmup + stable + decay` 改成 `total = warmup + stable + decay - 1`（总步数少一步）：`2 failed`
11. `return floor + (peak - floor) * 0.5 * (1 + math.cos(math.pi * t))  # @hl:cosine` 改成 `return peak * 0.5 * (1 + math.cos(math.pi * t))  # @hl:cosine`（余弦忘了终点）：`1 failed`
12. `t = (step - warmup) / (total - warmup)` 改成 `t = step / total`（余弦从第 0 步算起）：`1 failed`
13. `if min(mix.values()) < 0 or abs(sum(mix.values()) - 1) > 1e-9:` 改成 `if abs(sum(mix.values()) - 1) > 1e-9:`（负的权重不报错）：`1 failed`
14. `if not 0 <= boundary <= total_steps:` 改成 `if not 0 <= boundary:`（边界越过总步数不报错）：`1 failed`
15. `pools = {source: rng.sample(list(d), len(d)) for source, d in sorted(docs.items())}` 改成 `pools = {source: list(d) for source, d in sorted(docs.items())}`（不洗牌，每个来源从最后一篇往前取）：`1 failed`
16. `rng = random.Random(seed)` 改成 `rng = random.Random(0)`（种子不起作用）：`1 failed`
17. `FIG_DECAY = 200` 改成 `FIG_DECAY = 100`（图的衰减段长度和页面不一样）：`2 failed`
18. `return step / warmup * peak` 改成 `return (step + 1) / warmup * peak`（余弦的预热从第 1 步的值算起）：`1 failed`

第 1 到 6 条是换配比的那一步、退火的配比和采样器（有放回、忘了退火、均匀地挑来源、取完不报错），第 7 到 12 条是两种调度的形状（衰减差一步、恒定段的起点、预热、总步数、余弦的下限和起点），第 13、14 条是参数检查，第 15、16 条是洗牌和种子，第 17 条是图的常数，第 18 条是余弦的预热。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/mid-training-annealing.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'pretraining/mid-training-annealing/';
const TITLE = '「Mid-training 与退火：最后阶段喂什么数据」那一页';
const CODE = 'figure.ac';
const NAMES = ['单阶段余弦', 'WSD 退火换数据', '分叉短退火'];
const KINDS = ['cosine', 'wsd', 'branch'] as const;
const LINES = {
  cosine: 'return floor + (peak - floor) * 0.5 * (1 + math.cos(math.pi * t))',
  decay: 'return peak * (total - step) / decay',
  mix: 'return mix_anneal if step >= boundary else mix_main',
} as const;
const panel = (page: Page, kind: string) => page.locator(`.anp[data-anp="${kind}"]`);
/** 维度表第 i 列（不算行名）的三格 */
const column = (page: Page, i: number) =>
  page.locator('figure.cmp tbody tr').evaluateAll((rs, j) => rs.map((r) => r.querySelectorAll('td')[j]?.textContent?.trim()), i);
/** 指到一条线的中点（路径长度的一半处）：电脑上把鼠标移过去，触屏上点一下 */
async function pointAtMiddle(page: Page, path: Locator, mobile: boolean) {
  await path.scrollIntoViewIfNeeded();
  const p = await path.evaluate((el: SVGPathElement) => {
    const q = el.getPointAtLength(el.getTotalLength() / 2);
    const m = el.getScreenCTM()!;
    return { x: q.x * m.a + q.y * m.c + m.e, y: q.x * m.b + q.y * m.d + m.f };
  });
  if (mobile) await page.touchscreen.tap(p.x, p.y);
  else await page.mouse.move(p.x, p.y);
}

test('the three panels: the learning rate, the data, the switch points and what evaluating one dataset costs', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(NAMES);
  for (const [kind, band, cands, guides, ticks, sw, ev] of [
    ['cosine', 1, 0, 0, ['1', '0', '0', '100%'], '不换', '100%'],
    ['wsd', 2, 0, 1, ['1', '0', '0', '80%', '100%'], '80% 处', '20%'],
    ['branch', 2, 3, 2, ['1', '0', '0', '50%', '80%', '100%'], '50%（分叉）和 80% 处', '10%'],
  ] as const) {
    const p = panel(page, kind);
    await expect(p.locator('.anp__band rect'), kind).toHaveCount(band);
    await expect(p.locator('.anp__cand'), kind).toHaveCount(cands);
    await expect(p.locator('.anp__guide'), kind).toHaveCount(guides);
    await expect(p.locator('.anp__tick'), kind).toHaveText([...ticks]);
    await expect(p.locator('[data-v="switch"]'), kind).toHaveText(sw);
    await expect(p.locator('[data-v="eval"]'), kind).toHaveText(ev);
  }
  // 余弦一条线挂 cosine；WSD 和分叉的衰减段挂 decay，分叉另有一条虚线的短退火
  await expect(panel(page, 'cosine').locator('.anp__seg')).toHaveAttribute('data-hl', 'cosine');
  for (const kind of ['wsd', 'branch']) await expect(panel(page, kind).locator('.anp__seg'), kind).toHaveAttribute('data-hl', 'decay');
  await expect(panel(page, 'wsd').locator('.anp__seg .anp__lr')).toHaveAttribute('d', 'M284.4,8 L350,60');
  await expect(panel(page, 'branch').locator('.anp__ramp')).toHaveAttribute('d', 'M186,8 L218.8,60');
  await expect(panel(page, 'wsd').locator('.anp__anneal')).toHaveAttribute('x', '284.4');
  await expect(panel(page, 'branch').locator('.anp__note')).toHaveText(['3 份候选数据，各退火一次', '× 3']);
  await expect(panel(page, 'wsd').locator('svg')).toHaveAttribute('aria-label', 'WSD 退火换数据：学习率预热、恒定，最后 20% 线性降到 0，80% 处换成退火的配比；换数据：80% 处；评估一份数据要多训 20%');
  await expect(page.locator('figure.cmp thead th')).toHaveText(['做法', '换数据的时机', '能否复用', '评估一份数据', '主要风险']);
  await expect(page.locator('figure.cmp tbody th')).toHaveText(NAMES);
  // 维度表「评估一份数据」一列和三个面板的读数是同一组数
  expect(await column(page, 2)).toEqual(['重训一遍（100%）', '重做衰减（20%）', '一次短退火（10%）']);
  expect(await column(page, 0)).toEqual(['不换', '最后 10%–20%', '每次退火各换一份']);
});

test('pointing at a learning rate or a data bar lights its line of code; pointing at a readout lights every panel and its column; the plain line, the main band, the guides and the labels take no pointer', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  for (const [kind, key, lit] of [
    ['cosine', 'cosine', 1],
    ['wsd', 'decay', 2],
    ['branch', 'decay', 2],
  ] as const) {
    await page.goto(URL);
    await pointAtMiddle(page, panel(page, kind).locator('.anp__seg .anp__lr').last(), mobile);
    await expect(page.locator('.anp__seg[data-hl-on]'), kind).toHaveCount(lit);
    await expect(page.locator(`.anp__seg[data-hl="${key}"][data-hl-on]`), kind).toHaveCount(lit);
    await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`), kind).toContainText(LINES[key]);
    await expect(page.locator('[data-hl-on]'), kind).toHaveCount(lit + 1);
  }
  for (const target of ['.anp__anneal', '.anp__cand'] as const) {
    await page.goto(URL);
    const t = panel(page, 'branch').locator(target).first();
    await t.scrollIntoViewIfNeeded();
    await point(t, mobile);
    // 两个面板的退火配比、分叉面板的候选数据，加上代码里的一行
    await expect(page.locator('.anp__anneal[data-hl-on]'), target).toHaveCount(2);
    await expect(page.locator('.anp__cands[data-hl-on]'), target).toHaveCount(1);
    await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`), target).toContainText(LINES.mix);
    await expect(page.locator('[data-hl-on]'), target).toHaveCount(4);
  }
  for (const [key, header] of [
    ['switch', '换数据的时机'],
    ['eval', '评估一份数据'],
  ] as const) {
    await page.goto(URL);
    const row = panel(page, 'wsd').locator(`.anp__row[data-hl="${key}"]`);
    await row.scrollIntoViewIfNeeded();
    await point(row, mobile);
    // 三个面板的这一行、维度表的表头和三格
    await expect(page.locator('.anp__row[data-hl-on]'), key).toHaveCount(3);
    await expect(page.locator('figure.cmp thead th[data-hl-on]'), key).toHaveText(header);
    await expect(page.locator('figure.cmp .cmp__table [data-hl-on]'), key).toHaveCount(4);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(7);
  }
  await page.goto(URL);
  for (const sel of ['.anp__plain', '.anp__main', '.anp__guide', '.anp__tick', '.anp__note'])
    expect(await panel(page, 'branch').locator(sel).first().evaluate((el) => getComputedStyle(el).pointerEvents), sel).toBe('none');
  // 恒定段那条线的中点接到指针的不是它
  const plain = panel(page, 'wsd').locator('.anp__plain');
  await plain.scrollIntoViewIfNeeded();
  expect(await plain.evaluate((el: SVGPathElement) => {
    const q = el.getPointAtLength(el.getTotalLength() / 2);
    const m = el.getScreenCTM()!;
    return document.elementFromPoint(q.x * m.a + q.y * m.c + m.e, q.x * m.b + q.y * m.d + m.f)?.closest('.anp__plain, [data-hl]') ? 'live' : 'dead';
  })).toBe('dead');
});

test('each linked line of the code lights its part of the figure', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const code = page.locator(CODE);
  for (const [key, n] of [
    ['cosine', 1],
    ['decay', 2],
    ['mix', 3],
  ] as const) {
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator(`figure.cmp [data-hl="${key}"][data-hl-on]`), key).toHaveCount(n);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n + 1);
  }
});

test('the code is the hand-written solution of the page, and the page has five questions and no 手撕 question', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/pretraining/mid_training_annealing.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def wsd_lr(step, warmup, stable, decay, peak):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前 wsd_lr 的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(code).toContainText('def staged_sample(docs, total_steps, boundary, mix_main, mix_anneal, seed):');
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  for (const [type, n] of [['概念', 2], ['计算', 1], ['对比', 1], ['开放', 1], ['手撕', 0]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="对比"] .qi__q')).toContainText(/^对照本页「图示」一节，/);
  await expect(page.locator('#interview .qi[data-type="对比"] .answer__body')).toContainText('在图上看。');
  // 整句核对，只在正文（.prose）里找
  const article = page.locator('.prose');
  for (const t of [
    '这一段叫 mid-training（预训练主体和后训练之间的一段），它的标志是学习率在退火，也就是从峰值往下降、最后接近 0。',
    '各来源的权重怎样定，见「数据配比：DoReMi、Data Mixing Laws 与 RegMix」那一页。',
    '用老师的 logits 而不是数据本身来训，见「预训练蒸馏：用老师的 logits 训小模型」那一页。',
  ])
    await expect(article).toContainText(t);
  await expect(page.locator('#gl-wsd')).toHaveCount(1);
  await expect(page.locator('#gl-wsd .gl-pop__link')).toHaveCount(0); // 当前页就是详解
});

test('the learning rate takes the accent, the anneal mixture --ok, the candidates --warn, the main mixture --viz-muted and the guides --text-2, in dark mode and again in light mode', async ({ page }) => {
  for (const scheme of ['dark', 'light'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    await page.goto(URL);
    const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
    const accent = await tokenColor(page, '--accent');
    for (const kind of KINDS) {
      const p = panel(page, kind);
      expect(await style(p.locator('.anp__seg .anp__lr').first(), 'stroke'), `${scheme} ${kind}`).toBe(accent);
      expect(await style(p.locator('.anp__seg .anp__lr').first(), 'fill'), `${scheme} ${kind}`).toBe('none');
      expect(await style(p.locator('.anp__main'), 'fill'), `${scheme} ${kind}`).toBe(await tokenColor(page, '--viz-muted'));
      expect(await style(p.locator('[data-v="eval"]'), 'color'), `${scheme} ${kind}`).toBe(accent);
    }
    for (const kind of ['wsd', 'branch']) {
      expect(await style(panel(page, kind).locator('.anp__anneal'), 'fill'), `${scheme} ${kind}`).toBe(await tokenColor(page, '--ok'));
      expect(await style(panel(page, kind).locator('.anp__guide').first(), 'stroke'), `${scheme} ${kind}`).toBe(await tokenColor(page, '--text-2'));
    }
    expect(await style(panel(page, 'branch').locator('.anp__cand').first(), 'fill'), scheme).toBe(await tokenColor(page, '--warn'));
    expect(await style(panel(page, 'branch').locator('.anp__ramp'), 'stroke'), scheme).toBe(accent);
    expect(await panel(page, 'branch').locator('.anp__ramp').evaluate((el) => getComputedStyle(el).strokeDasharray), scheme).not.toBe('none');
  }
});

test('the panels stack in one column with their axes lined up, with no arrows, and the labels stay on the board', async ({ page }) => {
  await page.goto(URL);
  const boxes = await Promise.all(NAMES.map(async (n) => (await page.locator(`[data-cmp-panel="${n}"] .cmp__panel`).boundingBox())!));
  const svgs = await Promise.all(KINDS.map(async (k) => (await panel(page, k).locator('svg').boundingBox())!));
  for (let i = 1; i < 3; i++) {
    expect(boxes[i].y).toBeGreaterThan(boxes[i - 1].y + boxes[i - 1].height - 1);
    expect(Math.abs(boxes[i].width - boxes[0].width)).toBeLessThan(1);
    expect(Math.abs(svgs[i].x - svgs[0].x)).toBeLessThan(1);
    expect(Math.abs(svgs[i].width - svgs[0].width)).toBeLessThan(1);
  }
  for (const arrow of await page.locator('figure.cmp .cmp__arrow').all()) await expect(arrow).toBeHidden();
  // viewBox 宽 360、高 110：每个字都在板子里（左右留 1、上下留 0），两两不压住
  const m = await page.locator('figure.cmp').evaluate((root) =>
    [...root.querySelectorAll('.anp')].map((p) =>
      [...p.querySelectorAll('.anp__tick, .anp__note')].map((t) => {
        const r = (t as SVGGraphicsElement).getBBox();
        return { label: t.textContent ?? '', x0: r.x, x1: r.x + r.width, y0: r.y, y1: r.y + r.height };
      }),
    ),
  );
  expect(m.map((p) => p.length)).toEqual([4, 5, 8]);
  for (const texts of m) {
    for (const x of texts) {
      expect(x.x0, x.label).toBeGreaterThanOrEqual(1);
      expect(x.x1, x.label).toBeLessThanOrEqual(359);
      expect(x.y0, x.label).toBeGreaterThanOrEqual(0);
      expect(x.y1, x.label).toBeLessThanOrEqual(110);
    }
    for (let i = 0; i < texts.length; i++)
      for (let j = i + 1; j < texts.length; j++) {
        const [a, b] = [texts[i], texts[j]];
        const apart = a.x1 <= b.x0 || b.x1 <= a.x0 || a.y1 <= b.y0 || b.y1 <= a.y0;
        expect(apart, `${a.label} / ${b.label}`).toBe(true);
      }
  }
  await expectFiguresFit(page);
});

test('data-mixing and pretraining-distillation point here and list it as related, and it is the tenth page of the module', async ({ page }) => {
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['data-mixing', 'pretraining-distillation']);
  await page.goto('pretraining/data-mixing/');
  await expect(page.locator('.prose')).toContainText(`退火阶段换配比、上采样高质量数据，见${TITLE}。`);
  await expect(page.locator('#interview .qi[data-qid="datamix-why"]')).toContainText(`退火阶段换配比、上采样高质量数据，见${TITLE}。`);
  await expect(page.locator('#related a[href$="pretraining/mid-training-annealing/"]')).toHaveCount(1);
  await page.goto('pretraining/pretraining-distillation/');
  await expect(page.locator('#interview .qi[data-qid="ptdistill-loss"]')).toContainText(`mid-training 是什么、退火时喂什么数据，见${TITLE}。`);
  await expect(page.locator('#related a[href$="pretraining/mid-training-annealing/"]')).toHaveCount(1);
  await page.goto('pretraining/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(7, 10)).toEqual(['pretraining-distillation', 'mtp-objective', 'mid-training-annealing']);
  await expect(page.locator('article[data-topic="mid-training-annealing"]')).toContainText('5 道面试题 · 含手撕');
});
```

`[data-hl-on]` 的个数按 Task 5 的结构数：指到余弦的线，亮的是它自己和代码一行（2 个）；指到 WSD 或分叉的衰减段，两个面板的衰减段和代码一行（3 个）；指到退火配比或候选数据，两个面板的退火配比、分叉面板的候选数据和代码一行（4 个）；指到「换数据」或「评估一份数据」的读数，三个面板的这一行、维度表的表头和三格（7 个）。从代码一行反过来点亮，`cosine`、`decay`、`mix` 在图里各是 1、2、3 个。线的中点用 `getPointAtLength` 取，换成屏幕坐标以后指过去；恒定段那条线的中点接到指针的不是它（它不联动）。配色那条在暗色和亮色下各打开一次页面（主题在加载时定）。

- [ ] **Step 7: 跑 E2E，确认失败**

这一步在写页面、改别的页面和缩写表之前跑。

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/mid-training-annealing.spec.ts`
Expected：`108 page(s) built`；`14 failed`（页面还不存在）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/pretraining/mid-training-annealing.mdx`：

```markdown
---
title: Mid-training 与退火：最后阶段喂什么数据
module: pretraining
order: 10
summary: mid-training（预训练主体和后训练之间的一段）一边退火、把学习率从峰值降下来，一边把数据换成更高质量、更专门的配比。WSD 调度让学习率恒定很久、最后一小段才衰减，衰减时 loss 降得快，这时喂的数据对最终模型影响最大；恒定段的 checkpoint 还能分出几次短退火，各混一份候选数据来比较，比从头训便宜得多。Llama 3 用训到一半的 8B 退火 40B token 来估一份小数据集的价值；Blakeney 等在最后 10% 到 20% 上采样领域数据最好；OLMo 2 在第二阶段换成 Dolmino Mix 1124，把几次退火做权重平均。风险是遗忘通用能力、评测虚高，以及混进指令数据的底座不再是纯粹的底座。
keyPoints:
  - 'mid-training（预训练主体和后训练之间的一段）：学习率在衰减，数据换成更高质量、更专门的配比，常常也扩展上下文。OLMo 2 的第二阶段就叫 mid-training，占 5% 到 10% 的训练算力，学习率线性降到 0，上采样最高质量的网页和精选的非网页来源，加上补数学的合成数据（2501.00656 v3 §2.3）。它不是换领域的继续预训练，也不是只在回答上算损失的 SFT'
  - 'WSD（Warmup-Stable-Decay）分预热、长时间的恒定学习率和最后一小段衰减（2404.06395 §4.2）。MiniCPM 在 0.036B 的模型上看到衰减段 loss 迅速下降，降到同样长度的余弦调度的水平或更低，衰减占总 token 的 10% 就够、2.5% 不够（§4.3）；Hägele 等在 210M 的模型上，恒定学习率加最后 20% 线性降到 0 和最好的余弦几乎一样（2405.18392 v3 §3.2）'
  - '恒定段的 checkpoint 可以复用：接着训，或者分出几次短退火，各混一份候选数据比较。Llama 3 把训到一半的 8B 的学习率在 40B token 里线性降到 0，新数据占 30%、默认配比占 70%，用来估小数据集的价值，论文说比给每份数据做 scaling law 实验省（2407.21783 §3.1.3）'
  - 'Blakeney 等（2406.03476）在 1T token 的 7B 模型的最后 20% 上采样领域数据，`MMLU`、`GSM8K`、`HumanEval` 分别高 6.90、8.26、6.17 个百分点（表 5）；上采样的时长从 5% 到 30% 做了消融，10% 到 20% 在通用能力和目标基准之间最好。`OLMo 2 7B` 在 `Dolmino Mix 1124` 上退火三次（各 50B token，数据顺序不同），再把三个模型做权重平均（2501.00656 v3 §2.3）'
  - '风险：配比太窄会遗忘通用能力；退火数据贴近基准会让评测虚高（OLMo 2 的退火数据里有 `GSM8K` 的训练集，在留出的 1119 题上测；Llama 3 正式的退火数据不含常用基准的训练集）；混进指令和 SFT 数据以后，比较不同底座要先看它们的 mid-training 放了什么'
stats:
  - { value: "40B", label: "Llama 3 估一份小数据集的价值：训到一半的 8B，学习率在 40B token 里线性降到 0，新数据占 30%（2407.21783 §3.1.3）" }
  - { value: "6.90", label: "Blakeney 等在 1T token 的 7B 模型的最后 20% 上采样领域数据，MMLU 比不上采样高出的百分点（2406.03476 表 5；GSM8K 高 8.26）" }
  - { value: "24.1 → 67.5", label: "OLMo 2 7B 的 GSM8K，只有预训练和加上 mid-training（2501.00656 v3 表 9；mid-training 的数据里有 GSM8K 的训练集，在留出的 1119 题上测）" }
questions:
  - id: midtrain-what
    type: 概念
    q: 什么是 mid-training？它和继续预训练、SFT 有什么区别？
    a: |
      - **是什么。** 预训练主体和后训练之间的一段：学习率在退火（从峰值降下来，常常降到 0），数据换成更高质量、更专门的配比（高质量网页、数学、代码、问答和指令格式、长文档、多语言），常常同时扩展上下文。Mo 等的综述（2510.06826）把它说成几个退火式的阶段，提升数据质量、调整优化调度、扩展上下文长度；它用梯度噪声尺度、信息瓶颈和课程学习解释为什么有用，这是综述的看法，不是实验（摘要）。
      - **一个具体的例子。** OLMo 2（2501.00656 v3 §2.3）分两段。第一段是预训练，占 90% 以上的训练算力，数据主要是网页，学习率按余弦降。第二段叫 mid-training，占 5% 到 10% 的训练算力，换成 `Dolmino Mix 1124`（上采样最高质量的网页和精选的非网页来源，加上补数学的合成数据），学习率从头开始线性降到 0（§4）。Llama 3 的预训练分三段，初始的预训练、长上下文的预训练和最后的退火（2407.21783 §3.4）。
      - **和继续预训练的区别。** 继续预训练一般指把训好的模型放到一个新领域上接着训。EvoLM（2506.16029 v2）在 `FineMath` 上接着训 2B 到 42B token，报告这会遗忘预训练学到的通用知识，混进一小部分原来的数据（回放）能缓解（摘要、§3.2）。mid-training 是同一次预训练的收尾，目标是让最终的底座更好，不是搬到别的领域。
      - **和 SFT 的区别。** SFT（监督微调）在指令和回答上训，损失只算在回答上；mid-training 仍然在整段文本上预测下一个 token，只是数据里可以混进问答和指令格式的文本。MiniCPM 就把 SFT 数据混进了衰减段（2404.06395 §5），这样的「底座」已经不是纯粹的底座，比较不同的底座时要注意。
      - **追问：大家都做专门的 mid-training 吗？** 2026 年的 2610.38095（557 位作者，只看了摘要）：摘要说，Nemotron 3.5 里大的 Super 做了面向 agent 的软件工程 mid-training，小的 Lightning 没有；摘要没有给出这一段单独的效果。同年的 2611.03233（7 位作者，只看了摘要）：摘要说，Axion 1.0 只训三段，两段轻量的 SFT 之后是 RL（强化学习），没有专门的 mid-training。同年的 2607.13988（8 位作者，只看了摘要）：摘要说，`TRACE` 不用冷启动的 SFT、agentic 的 mid-training 和真实网页上的训练，只靠 RL 就把 `Qwen3-4B` 在 `BrowseComp-Plus` 上从 7.2 提到 35.6。三份摘要都只说了自己的做法，不能拿来比较做和不做 mid-training 哪个好。
  - id: midtrain-why-decay
    type: 概念
    q: 为什么把高质量数据放在学习率衰减的阶段？WSD 和余弦调度有什么不同？
    a: |
      - **WSD（Warmup-Stable-Decay）。** MiniCPM（2404.06395 v3 §4.2 的式 1）把调度分成三段：预热、恒定（一直用峰值）、衰减（学习率按一个递减的函数降下来）。余弦从预热结束就开始降，总长度要事先定好；WSD 的恒定段可以一直训，想要一个训完的模型时再接一段衰减。
      - **衰减段的 loss 降得快。** MiniCPM 在 0.036B 的模型上看到，学习率一开始降，loss 就迅速下降，降到和同样长度的余弦一样或更低（§4.3、图 5）；衰减占总 token 的 10% 就够，2.5% 不够（同一节，同样是 0.036B 的模型）。Hägele 等（2405.18392 v3 §3.2）在 210M 的模型上把余弦换成恒定学习率加最后 20% 线性降到 0，和最好的余弦几乎一样，恒定学习率的最优值略低于余弦最优峰值的一半（图 3）；衰减写成 $1 - \sqrt{\cdot}$ 的形状比线性一致地更好。
      - **为什么换数据放在这里。** 衰减段让 loss 降得最多，这时的数据对最终模型影响最大。MiniCPM 的 §5 做了对照：2.4B 恒定段的一个 checkpoint，衰减时只用预训练数据，或者混进高质量数据和 SFT 数据，之后都做同样 4B token 的 SFT，`MMLU` 从 44.6 到 50.9、`GSM8K` 从 27.7 到 42.3（表 1）。1.2B 上同样的对照多数基准变好，`GSM8K` 却从 34.2 降到 31.8。作者的结论是高质量数据从衰减段就开始加，比只在 SFT 里加收益大得多。
      - **注意设定。** 这些都是 2.4B 以下的模型。为什么衰减时 loss 降得快、什么形状最好，Dremov 等（2508.01483）说不同的形状体现了偏差和方差的权衡（摘要），这些留给以后讲优化的模块。
  - id: midtrain-eval-data
    type: 计算
    q: 怎样用一次退火来估一份候选数据的价值？按 Llama 3 的设定，一次评估要多少算力、候选数据训了多少 token？
    a: |
      - **做法。** Llama 3（2407.21783 §3.1.3）拿训到一半的 8B，把学习率在 40B token 里线性降到 0，新数据占 30%、默认配比占 70%，看基准的变化；论文说这比给每份小数据集做 scaling law 实验省。Blakeney 等（2406.03476）也用最后阶段来衡量数据：在最后 10% 里拿掉某一份数据，看各个基准掉多少，成本比完整的预训练低一个数量级（摘要、§3.4）。
      - **算一下。** 按 $C \approx 6ND$，一次退火是 $6 \times 8\times10^{9} \times 40\times10^{9} \approx 1.9\times10^{21}$ FLOPs，候选数据训了 $0.3 \times 40\text{B} = 12\text{B}$ 个 token。完整的预训练如果是 $D$ 个 token，一次退火只是它的 $40\text{B}/D$，$D = 15\text{T}$（举例的数）时约 0.27%；几份候选数据可以从同一个 checkpoint 各分一次。候选数据不到 12B token 时会被重复，重复的 token 值多少，见「数据受限的 scaling：重复的 token 值多少」那一页。
      - **小模型、半途的模型未必代表最终的模型。** Llama 3 在 8B 上退火时加进 `GSM8K` 和 `MATH` 的训练集，验证集上分别提高 24.0% 和 6.4%（论文的写法，没有说是百分点还是相对的），在 405B 上几乎没有提升（§3.1.3）。这个实验用的是基准的训练集；Llama 3 正式的退火数据不含常用基准的训练集。
      - **OLMo 2 的微退火。** OLMo 2（2501.00656 v3 §4.4.2）把一份候选数学数据配上差不多一样多的 `DCLM` 网页数据，当作一次退火来训，学习率按这段数据的长度线性降下来，一共做了 19 次。7B 上 `GSM*`（从 `GSM8K` 里取的 200 题开发集）从 28.5 到 70.0（两遍 `TinyGSM-MIND`，12.6B token，表 12）。
  - id: midtrain-compare
    type: 对比
    q: 对照本页「图示」一节，单阶段余弦、WSD 在衰减段换数据、从恒定段分出几次短退火，三者在换数据的时机、checkpoint 能否复用、评估一份数据的成本和主要风险上有什么不同？
    a: |
      - **单阶段余弦。** 学习率从预热结束一路降，总长度要事先定；中途的 checkpoint 学习率还高，不是训完的模型，Hägele 等说依赖余弦让同一个大小的模型没法跨训练长度复用（2405.18392 摘要）。要比一份数据，只能把它混进去重训一遍。
      - **WSD 在衰减段换数据。** 恒定段的 checkpoint 可以接着训，也可以重做一次衰减，评估一份数据只要重做衰减。Hägele 等用每个大小一次足够长的训练、从中途的 checkpoint 做衰减来做 scaling law 实验，需要的训练次数降一个数量级，在他们每个参数 10、20、30 个 token 的设定下省一半的算力（§5）。风险在衰减段的配比，太窄会忘掉通用能力。
      - **从恒定段分出几次短退火。** 同一个 checkpoint 分出几次，各混一份候选数据，评估只花一次短退火（Llama 3 是 40B token，2407.21783 §3.1.3）。风险是结论能不能外推，分叉点是半途的模型，Llama 3 在 8B 上有用的数据在 405B 上几乎没有提升。
      - **在图上看。** 三条时间线对齐：余弦到 80% 处只剩峰值的 0.19，这时再换数据，学习率已经不高了；WSD 在 80% 处还是峰值，最后 20% 才降到 0，绿色的退火数据和衰减段对齐；分叉的 3 次短退火都从 50% 出发、各长 10%。读数是评估一份数据要多训 100%、20%、10%。
      - **怎么选。** 只训一个模型、长度早就定了，余弦之后也可以再接一段（OLMo 2 第一段是余弦，第二段换数据、学习率从头线性降到 0，2501.00656 v3 §4）；要比较很多份数据、训练长度还会变，WSD 和分叉短退火省得多。
  - id: midtrain-mix-risk
    type: 开放
    q: 退火数据占多少、配比怎么定？有哪些风险？
    a: |
      - **占多少。** Blakeney 等（2406.03476）在 1T token 的 7B 模型上，从 0.8T token 的 checkpoint 起把配比换成小规模的网页 30%、领域数据 35%、代码 35%（大规模的网页 0%，表 4），训完剩下的 0.2T；`MMLU` 从 35.69 到 42.59、`GSM8K` 从 14.71 到 22.97、`HumanEval` 从 17.23 到 23.40（表 5）。上采样的时长从 5% 到 30% 做了消融：`GSM8K` 和 `HumanEval` 一直随时长变好，`MMLU` 在 10%、`Gauntlet` 的平均在 20% 时最好，作者说 10% 到 20% 最好，这份配比不能用满整个训练（§3.3）。它的学习率是逆平方根的调度，论文没有提学习率的衰减。
      - **配比的样子。** OLMo 2 的 `Dolmino Mix 1124`（2501.00656 v3 表 5）里，高质量的部分是筛得更严的 `DCLM` 网页 752B、`FLAN` 17.0B、`peS2o` 58.6B、维基百科 3.7B、`Stack Exchange` 的问答 1.26B，数学的部分 10.7B，大多是合成的。从里面抽 50B、100B、300B 的样本，`DCLM` 网页都占一半左右，数学占 20.8%、17.5%、10.8%（表 13）。
      - **多次退火再平均。** `OLMo 2 7B` 退火三次，各 50B token、数据顺序不同，最后的模型是三者的权重平均；13B、32B 是三次 100B 加一次 300B 的平均（§2.3）。论文说三次的平均一致地不差于任何一次（§4.5），它自己的表 14 里却有一格反例，一种配比的 `GSM*` 从 60.5 降到 43.0。
      - **风险。** 遗忘：配比太窄，通用能力会掉，Blakeney 等的 `MMLU` 过了 10% 就不再涨；EvoLM 在领域数据上接着训时也看到遗忘，回放一点原来的数据能缓解（2506.16029 v2 §3.2）。评测虚高：`Dolmino Mix 1124` 里有 `GSM8K` 的训练集，`OLMo 2 7B` 的 `GSM8K` 从 24.1 到 67.5（表 9）是在留出的 1119 题上测的；Llama 3 正式的退火数据不含常用基准的训练集（2407.21783 §3.1.3）。底座不再纯粹：混进指令和 SFT 数据以后，比较不同底座的能力要先看它们的 mid-training 放了什么。
      - **追问：能不能反过来，用后训练的模型改进 mid-training？** ReMiT（2602.03075）用 RL 调过的模型给 mid-training 的 token 重新加权，偏向对推理关键的 token；在 1B 到 3B 的模型、50B token 的 mid-training 上，10 个预训练基准平均提高 3%，后训练以后仍保持 2% 以上（摘要和 §4，没有说是百分点还是相对的）。
      - **追问：退火数据还能怎么配？** 2026 年的 2607.28109（10 位作者，只看了摘要）：摘要说，它把检索来的材料聚成主题、规划目录，组装成整本的合成教科书，在 mid-training 的混合里替换自然书籍，下游平均提高 1.09，摘要没有说单位和基础模型。同年的 2610.32141（5 位作者，只看了摘要）：摘要说，多阶段训练里后面的阶段会让模型忘掉前面学的，它的 `LARE` 按损失的统计调各领域的权重，1.5B、240B token 的模型在五个基准上平均比直接混合高 7.84 个百分点。蒸馏放进 mid-training 以后效果不一样，见「预训练蒸馏：用老师的 logits 训小模型」那一页的追问。
related: [data-mixing, pretraining-distillation]
papers:
  - { title: "MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies", arxiv: "2404.06395", year: 2024 }
  - { title: "Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations", arxiv: "2405.18392", year: 2024 }
  - { title: "Does your data spark joy? Performance gains from domain upsampling at the end of training", arxiv: "2406.03476", year: 2024 }
  - { title: "The Llama 3 Herd of Models", arxiv: "2407.21783", year: 2024 }
  - { title: "2 OLMo 2 Furious", arxiv: "2501.00656", year: 2025 }
  - { title: "EvoLM: In Search of Lost Language Model Training Dynamics", arxiv: "2506.16029", year: 2025 }
  - { title: "Training Dynamics of the Cooldown Stage in Warmup-Stable-Decay Learning Rate Scheduler", arxiv: "2508.01483", year: 2025 }
  - { title: "Mid-Training of Large Language Models: A Survey", arxiv: "2510.06826", year: 2025 }
  - { title: "ReMiT: RL-Guided Mid-Training for Iterative LLM Evolution", arxiv: "2602.03075", year: 2026 }
  - { title: "TRACE: Turn-level Reward Assignment via Credit Estimation for Long-Horizon Agents", arxiv: "2607.13988", year: 2026 }
  - { title: "Beyond Rephrasing: Book-Level Organization Improves Synthetic Textbook Data for Mid-Training", arxiv: "2607.28109", year: 2026 }
  - { title: "Beyond Data Schedule: Fast LLM Pretraining on Data Mixtures by Loss-Reweighting", arxiv: "2610.32141", year: 2026 }
  - { title: "Nemotron 3.5 Super and Lightning: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Models for Agentic AI", arxiv: "2610.38095", year: 2026 }
  - { title: "Axion 1.0: Open Agent Foundation Models, Simplified", arxiv: "2611.03233", year: 2026 }
reviewed: false
updated: 2026-12-20
---
import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import Compare from '@/components/compare/Compare.astro';
import ComparePanel from '@/components/compare/ComparePanel.astro';
import AnnealTimelinePanel from '@/components/viz/AnnealTimelinePanel';

## 直觉

预训练的主体用的是海量、质量参差的网页数据。到了最后一段，很多模型会换一份更小、更好的数据，高质量的网页、数学、代码、问答和指令格式的文本、长文档。这一段叫 mid-training（预训练主体和后训练之间的一段），它的标志是学习率在退火，也就是从峰值往下降、最后接近 0。它不是继续预训练（把训好的模型搬到新领域上接着训），也不是 SFT（Supervised Fine-Tuning，监督微调，只在回答上算损失）；mid-training 仍然在整段文本上预测下一个 token。

为什么在衰减的时候换数据？在 WSD（Warmup-Stable-Decay，预热、恒定、衰减）这样的调度下，学习率恒定很久，最后一小段才降下来。MiniCPM 在 0.036B 的模型上看到，衰减一开始 loss 就迅速下降（2404.06395 §4.3），这时喂的数据对最终模型影响最大。恒定段又没有终点，它的 checkpoint 随时可以接着训，或者另做一段衰减。

<mark>学习率衰减的那一段对最终模型影响最大，mid-training 把高质量、更专门的数据放在这里。WSD 让恒定段的 checkpoint 可以复用，接着训，或者分出几次短退火、各混一份候选数据来比较，比从头训便宜得多。退火数据太窄会遗忘通用能力，贴近基准会让评测虚高。</mark>

各来源的权重怎样定，见「数据配比：DoReMi、Data Mixing Laws 与 RegMix」那一页。用老师的 logits 而不是数据本身来训，见「预训练蒸馏：用老师的 logits 训小模型」那一页。学习率调度的形状、为什么衰减时 loss 降得快，留给以后讲优化的模块；mid-training 里的长上下文扩展留给以后讲长上下文的模块。推理和 RL（强化学习）之前的 mid-training 该放什么数据，留给本模块的下一页。

## 图示

<Compare
  label="同一条训练时间线上的三种做法：单阶段余弦降到峰值的 10%、数据不换；WSD 恒定到 80%，最后 20% 降到 0 并换成退火的配比；同一条 WSD 主线从 50% 的 checkpoint 分出 3 次 10% 的短退火，各混一份候选数据"
  legend={[
    { tone: 'accent', label: '学习率' },
    { tone: 'muted', label: '预训练主体的配比' },
    { tone: 'ok', label: '退火的配比' },
    { tone: 'warn', label: '候选数据' },
  ]}
  legendNote="横轴是训练进度（占总 token 的比例），学习率按峰值归一化"
  corner="做法"
  columns={[
    { label: '换数据的时机', hl: 'switch' },
    { label: '能否复用' },
    { label: '评估一份数据', key: true, hl: 'eval' },
    { label: '主要风险' },
  ]}
  rows={[
    { name: '单阶段余弦', cells: ['不换', '不能，中途学习率还高', '重训一遍（100%）', '总长度要先定'] },
    { name: 'WSD 退火换数据', cells: ['最后 10%–20%', '能，接着训或重做衰减', '重做衰减（20%）', '配比太窄会遗忘'] },
    { name: '分叉短退火', cells: ['每次退火各换一份', '能，一个点分出几次', '一次短退火（10%）', '半途的结论未必外推'] },
  ]}
>
  <ComparePanel name="单阶段余弦" note="预热以后降到峰值的 10%，数据不换">
    <AnnealTimelinePanel kind="cosine" />
  </ComparePanel>
  <ComparePanel name="WSD 退火换数据" note="最后 20% 降到 0，同时换成退火的配比">
    <AnnealTimelinePanel kind="wsd" />
  </ComparePanel>
  <ComparePanel name="分叉短退火" note="50% 的 checkpoint 上分出 3 次 10% 的短退火">
    <AnnealTimelinePanel kind="branch" />
  </ComparePanel>
  <Fragment slot="caption">

电脑上把鼠标移到一条学习率上（手机上点一下），「手撕」里算它的一行一起高亮（余弦是 `cosine_lr` 的余弦一行，衰减段和短退火是 `wsd_lr` 的衰减一行）；移到绿色或警示色的条上，两个面板的这些条和 `phase_mixture` 换配比的一行一起高亮；移到「换数据」或「评估一份数据要多训」一行上，三个面板的这一行和维度表对应的一列一起高亮。

示意：三条曲线是按公式画的形状，不是哪个模型的学习率。三种做法都预热 2%；余弦降到峰值的 10%（常见的取法，Hägele 等的余弦基线也是），到 80% 处只剩 0.19；WSD 在最后 20% 线性降到 0；3 次短退火都从 50% 的 checkpoint 出发，各长 10%。「评估一份数据要多训」按一次完整训练的比例算，只数训练的 token。真实的长度各家不同，MiniCPM 的衰减约占 10%，Blakeney 等的上采样在最后 10% 到 20%，Llama 3 估数据的一次退火是 40B token。

  </Fragment>
</Compare>

## 推导

**记号。** $s$ 是步数（从 0 数），$S$ 是总步数，$W$ 是预热的步数，$S_{\mathrm{d}}$ 是衰减段的步数；$\eta(s)$ 是第 $s$ 步的学习率，$\eta_{\max}$ 是峰值，$\eta_{\min}$ 是余弦的终点。$N$、$D$、$C \approx 6ND$ 的意思和「Scaling law：Kaplan、Chinchilla 与怎样拟合」那一页一样。本页的 $\eta$ 是学习率，和「数据配比：DoReMi、Data Mixing Laws 与 RegMix」那一页的 $\eta$（DoReMi 更新领域权重的步长）不是一个东西。

**两种调度。** 余弦在预热以后从 $\eta_{\max}$ 沿半个余弦降到 $\eta_{\min}$：

$$
\begin{aligned}
\eta(s) &= \eta_{\min} + \tfrac12(\eta_{\max} - \eta_{\min}) \\
&\quad \times \Bigl(1 + \cos\frac{\pi(s - W)}{S - W}\Bigr)
\end{aligned}
$$

$S$ 在开头就要定，中途的每一步都不是训完的状态。WSD 在预热以后一直用 $\eta_{\max}$，最后 $S_{\mathrm{d}}$ 步线性降到 0：

$$
\eta(s) =
\begin{cases}
\eta_{\max}\, s/W & s < W \\
\eta_{\max} & s < S - S_{\mathrm{d}} \\
\eta_{\max}(S - s)/S_{\mathrm{d}} & \text{其余}
\end{cases}
$$

MiniCPM 的式 1 把第三段写成 $\eta_{\max}$ 乘一个递减的函数（2404.06395 §4.2）；Hägele 等的 $1 - \sqrt{\cdot}$ 形状比线性一致地更好（2405.18392 v3 §3.2）。本页的图里 $W = 0.02S$、$\eta_{\min} = 0.1\,\eta_{\max}$，余弦在 $s = 0.8S$ 处是

$$
0.1 + 0.45\Bigl(1 + \cos\frac{0.78\pi}{0.98}\Bigr) \approx 0.19
$$

个峰值，WSD 在这里才开始衰减。

**token 怎样分到各来源。** 一共训 $D$ 个 token，退火占比例 $\rho = S_{\mathrm{d}}/S$；来源 $j$ 在主体的配比里占 $w_j$、在退火的配比里占 $w'_j$，它一共分到

$$
D_j = D\bigl[(1 - \rho)\,w_j + \rho\, w'_j\bigr]
$$

个 token。Blakeney 等的 1T token、最后 20% 上采样里，领域数据在原来的配比里占 7.17%（2406.03476 表 2），上采样时占 35%（表 4），一共是 $10^{12} \times (0.8 \times 0.0717 + 0.2 \times 0.35) \approx 127\text{B}$ 个 token，其中 70B 在最后 20% 里。来源 $j$ 只有 $U_j$ 个独有 token 时，它要被训 $D_j/U_j$ 遍。

**一次评估的算力。** 在 $N$ 个参数的模型上退火 $D_{\mathrm{a}}$ 个 token，算力约 $6ND_{\mathrm{a}}$，和完整的预训练之比是 $D_{\mathrm{a}}/D$。Llama 3 的 8B、40B token 是 $1.9\times10^{21}$ FLOPs，候选数据占 30%，训了 12B 个 token（2407.21783 §3.1.3）。余弦下要比一份数据只能重训，比值是 1；WSD 重做衰减是 $\rho$；从恒定段分出的短退火是它自己的长度占 $S$ 的比例。

<Callout type="warn">
退火的结论有前提。Llama 3 在 8B 上有用的数据，在 405B 上几乎没有提升（2407.21783 §3.1.3）；估数据用的是训到一半的模型，和最终的模型不一样。MiniCPM 的 1.2B 在衰减段混进 SFT 数据以后，多数基准变好，`GSM8K` 反而降了（2404.06395 表 1）。Blakeney 等在最后 10% 里拿掉数学数据，`GSM8K` 降到比不上采样的基线还低（2406.03476 表 7），说明退火阶段的数据能把基准拉上去，也能拉下来。
</Callout>

## 手撕

纯 Python：`wsd_lr` 是 WSD 的学习率，`cosine_lr` 是对照的余弦，`phase_mixture` 从退火开始的那一步起换成退火的配比，`tokens_per_source` 按两个阶段算每个来源分到的 token，`staged_sample` 每一步按这一步的配比挑一个来源，再从这个来源里不放回地取一篇文档，来源取完了就报错。图里的形状和 `FIG_*` 一样。本页的面试题里没有手撕题，这一节的代码可以当作本页「推导」一节里 $D_j$ 的验算。

<AnnotatedCode src="pretraining/mid_training_annealing.py" region="main" />
```

数字的出处都写在句子里：MiniCPM（2404.06395，v3，和 v1 对过）用 §4.2 的式 1、§4.3 和 §5 的表 1；Hägele 等（2405.18392 v3）用 §3.2 和 §5；Blakeney 等（2406.03476，只有 v1）用 §3.3 和表 2、4、5、7；OLMo 2（2501.00656 v3）用 §2.3、§4、§4.4.2、§4.5 和表 5、9、12、13、14（不用 v1 里的平均分）；Llama 3（2407.21783）用 §3.1.3 和 §3.4、§3.4.3；EvoLM（2506.16029 v2）用 §3.2 和 Takeaway 3；Dremov 等（2508.01483）、Mo 等的综述（2510.06826）和 ReMiT（2602.03075）只用摘要（ReMiT 另引了 §4 的模型和 token 数）。2026 年 6 月以后的五篇（2607.13988、2607.28109、2610.32141、2610.38095、2611.03233）只出现在「追问」的答案里，写作「2026 年的 …（N 位作者，只看了摘要）」，之后是「同年的」，每个说法前面有「摘要说」；`TRACE`、Nemotron 3.5 和 Axion 1.0 不进正文。「mid-training」第一次出现时注明「预训练主体和后训练之间的一段」，「退火」第一次出现时解释成学习率从峰值降下来。图注写明「示意」。

- [ ] **Step 9: 别的页面指过来，缩写表，README**

`src/content/topics/pretraining/data-mixing.mdx`，`datamix-why` 答案「和别的页的分工」一条里的那句（11b 页面，执行前要复核；这句在页面上出现两次，带上后面的「RL 阶段」才唯一）：

原文：

```markdown
退火阶段换配比、上采样高质量数据，留给以后讲中期训练的页面。RL 阶段
```

改成：

```markdown
退火阶段换配比、上采样高质量数据，见「Mid-training 与退火：最后阶段喂什么数据」那一页。RL 阶段
```

`src/content/topics/pretraining/data-mixing.mdx`，「直觉」最后一段的最后一句（11b 页面，执行前要复核；它在段尾，后面是换行）：

原文：

```markdown
退火阶段换配比、上采样高质量数据，留给以后讲中期训练的页面。
```

改成：

```markdown
退火阶段换配比、上采样高质量数据，见「Mid-training 与退火：最后阶段喂什么数据」那一页。
```

`src/content/topics/pretraining/data-mixing.mdx`，`related` 在 difficulty-curriculum 前面加本页（11b 页面，执行前要复核）：

原文：

```markdown
, difficulty-curriculum]
```

改成：

```markdown
, mid-training-annealing, difficulty-curriculum]
```

`tests/e2e/data-mixing.spec.ts`，data-mixing 的 spec 里 `related` 的断言（排过序），加上本页（11b 页面，执行前要复核）：

原文：

```ts
'difficulty-curriculum']);
```

改成：

```ts
'difficulty-curriculum', 'mid-training-annealing']);
```

`src/content/topics/pretraining/pretraining-distillation.mdx`，`related` 加本页（Task 4 以后是 `[synthetic-data, mtp-objective]`）：

原文：

```markdown
related: [synthetic-data, mtp-objective]
```

改成：

```markdown
related: [synthetic-data, mtp-objective, mid-training-annealing]
```

`src/content/topics/pretraining/pretraining-distillation.mdx`，`ptdistill-vs-sft` 的追问「放在 mid-training 里还好用吗」末尾加一句指针：

原文：

```markdown
摘要没写模型大小、token 数和基准。
```

改成：

```markdown
摘要没写模型大小、token 数和基准。mid-training 是什么、退火时喂什么数据，见「Mid-training 与退火：最后阶段喂什么数据」那一页。
```

`tests/e2e/pretraining-distillation.spec.ts`，pretraining-distillation 的 spec 里 `related` 的断言：

原文：

```ts
expect(related).toEqual(['synthetic-data', 'mtp-objective']);
```

改成：

```ts
expect(related).toEqual(['synthetic-data', 'mtp-objective', 'mid-training-annealing']);
```

`src/data/glossary.ts`，登记 `WSD`，加在缩写表的最后（`ignore` 前面）：

原文：

```ts
  ],
  ignore: [
```

改成：

```ts
    {
      term: 'WSD',
      full: 'Warmup-Stable-Decay',
      zh: '预热–恒定–衰减（学习率调度）',
      desc: '一种学习率调度，先线性预热，再长时间用恒定的峰值，最后一小段降到很低或 0。恒定段的 checkpoint 可以接着训，也可以另做一段衰减；mid-training 常把换数据放在衰减段。',
      topic: 'mid-training-annealing',
    },
  ],
  ignore: [
```

`README.md`，「联动高亮」一条里各页用到的 key，在 mlp-backprop 那一段前面插入（接在 Task 4 的 mtp-objective 后面）：

原文：

```markdown
；mlp-backprop 的计算图节点 `z1`
```

改成：

```markdown
；mid-training-annealing 的 `cosine`、`decay`、`mix`、`switch`、`eval`（余弦的学习率、衰减段和短退火的学习率、退火配比和候选数据的条，各对 `mid_training_annealing.py` 里 `cosine_lr` 的余弦一行、`wsd_lr` 的衰减一行和 `phase_mixture` 的 return；三个面板的「换数据」「评估一份数据要多训」两行和维度表对应的两列）；mlp-backprop 的计算图节点 `z1`
```

`README.md`，「手撕代码」一节的解法清单，在 `coding/mlp_backprop.py` 前面插入（接在 Task 4 的 `pretraining/mtp_objective.py` 后面）：

原文：

```markdown
、`coding/mlp_backprop.py`（NumPy，测试里有中心差分的梯度检查）
```

改成：

```markdown
、`pretraining/mid_training_annealing.py`（纯 Python；WSD 和对照的余弦学习率、从退火开始的那一步起换配比、按两个阶段算每个来源的 token 数，以及每一步按配比挑来源、从来源里不放回地取文档的采样器。测试核对两种调度的端点、中点和每个参数，第 boundary 步本身已经换了配比，配比的和与负权重的检查，各来源的 token 数加起来等于总数，采样器不重复取文档、洗过牌、只在退火以后取到数学、取完了报错、种子和两个阶段各自的比例，以及本页图里的 0.55 和 0.19；页面上没有对应的手撕题）、`coding/mlp_backprop.py`（NumPy，测试里有中心差分的梯度检查）
```

- [ ] **Step 10: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/mid-training-annealing.spec.ts tests/e2e/data-mixing.spec.ts tests/e2e/pretraining-distillation.spec.ts`
Expected：`109 page(s) built`（多了本页）；`40 passed`。

E2E 也要抓得住典型的错误。每次只做一处修改，`npm run build` 后跑 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/mid-training-annealing.spec.ts`，看到失败后恢复（先 `cp` 到 `.superpowers/sdd/11c-logs/bak/`，看完 `cp` 回来，再 `cmp`）；最后一条改完恢复以后再 `npm run build` 一次：

- `<AnnealTimelinePanel kind="wsd" />` 改成 `<AnnealTimelinePanel kind="cosine" />`（`src/content/topics/pretraining/mid-training-annealing.mdx`，第二个面板画成了余弦）：`10 failed`
- `related: [data-mixing, pretraining-distillation]` 改成 `related: [pretraining-distillation, data-mixing]`（`src/content/topics/pretraining/mid-training-annealing.mdx`，related 的顺序）：`2 failed`
- `q: 对照本页「图示」一节，单阶段余弦` 改成 `q: 单阶段余弦`（`src/content/topics/pretraining/mid-training-annealing.mdx`，对比题不对照图）：`2 failed`
- `{ label: '换数据的时机', hl: 'switch' },` 改成 `{ label: '换数据的时机' },`（`src/content/topics/pretraining/mid-training-annealing.mdx`，维度表的这一列不联动）：`2 failed`
- `见「Mid-training 与退火：最后阶段喂什么数据」那一页。RL 阶段` 改成 `留给以后讲中期训练的页面。RL 阶段`（`src/content/topics/pretraining/data-mixing.mdx`，data-mixing 的答案没有指过来）：`2 failed`
- `mid-training 是什么、退火时喂什么数据，见` 改成 `Mid-training 是什么、退火时喂什么数据，见`（`src/content/topics/pretraining/pretraining-distillation.mdx`，蒸馏页的指针改了字）：`2 failed`
- `      topic: 'mid-training-annealing',` 改成 `      topic: 'data-mixing',`（`src/data/glossary.ts`，WSD 的详解指到了别的页）：`2 failed`
- `return mix_anneal if step >= boundary else mix_main  # @hl:mix` 改成 `return mix_anneal if step >= boundary else mix_main`（`solutions/pretraining/mid_training_annealing.py`，换配比的一行没挂 key）：`6 failed`
- `return peak * (total - step) / decay  # @hl:decay` 改成 `return peak * (total - step) / decay  # @hl:cosine`（`solutions/pretraining/mid_training_annealing.py`，衰减的一行挂成了余弦）：`4 failed`
- `.anp__anneal { fill: var(--ok); }` 改成 `.anp__anneal { fill: var(--warn); }`（`src/styles/viz.css`，退火配比和候选数据同色）：`2 failed`
- `.anp__cand { fill: var(--warn); }` 改成 `.anp__cand { fill: var(--ok); }`（`src/styles/viz.css`，候选数据和退火配比同色）：`2 failed`
- `.viz-svg .anp__plain { pointer-events: none; }` 改成 `.viz-svg .anp__plain { }`（`src/styles/viz.css`，恒定段的线接指针）：`2 failed`
- `.viz-svg .anp__main { pointer-events: none; }` 改成 `.viz-svg .anp__main { }`（`src/styles/viz.css`，预训练主体的配比接指针）：`2 failed`
- `.anp__ramp { stroke-dasharray: 3 2; }` 改成 `.anp__ramp { }`（`src/styles/viz.css`，短退火不是虚线）：`2 failed`
- `.cmp:has(.anp) .cmp__panels { grid-auto-flow: row; grid-template-columns: minmax(0, 1fr);` 改成 `.cmp:has(.anp) .cmp__panels { grid-auto-flow: row; grid-template-columns: repeat(3, minmax(0, 1fr));`（`src/styles/viz.css`，三个面板排成一行）：`2 failed`
- `.anp__read b { color: var(--accent); }` 改成 `.anp__read b { color: var(--text); }`（`src/styles/viz.css`，读数不是主色）：`2 failed`
- `TICK_Y: 106,` 改成 `TICK_Y: 112,`（`src/lib/anneal-recipes.ts`，刻度的字画出了画板）：`2 failed`
- `x={anpX(AN_BRANCH_AT + AN_BRANCH_LEN / 2) + 5} y={anpY(0.5)}` 改成 `x={anpX(AN_BRANCH_AT + AN_BRANCH_LEN) + 4} y={anpCandY(AN_BRANCH_N - 1) + ANP.CAND_H}`（`src/components/viz/AnnealTimelinePanel.tsx`，「× 3」压在候选数据的说明上）：`2 failed`

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  129 passed (129)`、`Tests  1162 passed (1162)`（和 Task 5 一样，本任务没有单元测试）；pytest `1009 passed`（多了 9 个）；`109 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（在仓库根目录跑；没有这个 venv 就跳过）
Expected：`1009 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test`
Expected：0 failed，`1523 passed`、`11 skipped`（本页的 spec 7 × 2 个，`samples.spec.ts` 按知识点数多 2 个；data-mixing 和 pretraining-distillation 的 spec 只改断言）。跑完 `lsof -nP -iTCP:4397 -sTCP:LISTEN` 没有输出。机器负载高时个别旧 spec 可能在 `page.goto` 或等图水合时超时，单独重跑那个 spec 应该全过。

Run: `command grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 152、对比 92、计算 82、开放 97、手撕 74，共 497 题。首页「预训练」的卡片是「10 个知识点 · 54 题」，「手撕代码」是「87 个知识点 · 79 题」（本页有「手撕」一节、没有手撕题，知识点数加 1、题数不变），其他模块不变。

Run: `command grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少" src/content/topics/pretraining/mid-training-annealing.mdx solutions/pretraining/mid_training_annealing.py solutions/pretraining/test_mid_training_annealing.py`，再对 data-mixing 和 pretraining-distillation 只看改动的行：`git diff -U0 -- src/content/topics/pretraining/data-mixing.mdx src/content/topics/pretraining/pretraining-distillation.mdx | command grep '^+[^+]' | command grep -E "缩小|少.*倍|下一题|窗口内|带作者|不独立|浅色|计划作者|计划正文|越深|越浅|最深|黑框|区域|qquad|至少"`
Expected：都没有输出。

缩写（全大写的词）都是已登记的（`WSD` 是本任务登记的）；本页不写 `CPT`、`LR`、`QA`、`SWA` 和会议的缩写：

```bash
command grep -noE '\b(KD|NTP|CPT|TPP|BPB|LR|WD|QA|URL|HTML|PII|NLL|EMA|OOD|CE|LM|FLOP|ICLR|COLM|ACL|SWA)\b' src/content/topics/pretraining/mid-training-annealing.mdx solutions/pretraining/mid_training_annealing.py
```

Expected：没有输出。

本页按 id 引用的论文都在 `papers` 里、`papers` 里的 arXiv 条目按 id 排好序，2026 年 6 月以后的 id 只出现在答案里：

```bash
f=src/content/topics/pretraining/mid-training-annealing.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
```

Expected：`mid-training-annealing.mdx [] [] True` 和 `[]`。

每句话最多一个全角冒号（本页和改过的两页都查，两页加的句子都引了本页的标题）：

```bash
for f in src/content/topics/pretraining/mid-training-annealing.mdx src/content/topics/pretraining/data-mixing.mdx src/content/topics/pretraining/pretraining-distillation.mdx; do python3 -c 'import re,sys; s=sys.stdin.read(); s=re.sub(r"\$\$[\s\S]*?\$\$"," ",s); s=re.sub(r"\$[^$\n]*\$","X",s); s=re.sub(r"`[^`\n]*`","C",s); [print(t.strip()[:120]) for l in s.split("\n") for t in re.split(r"(?<=[。！？])",l) if t.count("：")>1]' < "$f"; done
```

Expected：没有输出。

- [ ] **Step 12: 量表格、公式和代码块**

起预览：`npx astro preview --port 4397 --host 127.0.0.1`（后台跑，记下 PID）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4397/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs pretraining/mid-training-annealing/; done`
Expected：两种配色一样，1280 下维度表 `cw=760 nat=690 slack=70`，`displays=4 cut=0 minDisplaySlack=442 pageOverflow=0`；390 下 `pageOverflow=0 scrollingDisplays=0`。规划时第一版的表头和格子写得长，1280 下余量是 −104px（表格横向滚动），改成现在的四列短表头、每格一个短语以后是 70px；第 2 到 4 列的名字也写进了 Task 5 组件的注释和 README。

Run: `ORIGIN=http://127.0.0.1:4397/ node .superpowers/sdd/tools/pre-scroll.mjs pretraining/mid-training-annealing/`
Expected：1280 下 `scrollingPre=[] scrollingAc=[]`；390 下 `scrollingPre=[] scrollingAc=[{"i":0,"over":309}]`（手撕代码在自己的框里横向滚动）。

Run: `node .superpowers/sdd/11c-logs/slack390.mjs pretraining/mid-training-annealing/`（390、展开全部答案，量每个公式右边还剩多少）
Expected：`min390=32`，没有 `LOW` 行。规划时第一版余弦的式子写在一行，390 下超出 57px，拆成了 `aligned` 的两行。

Run: `node .superpowers/sdd/11c-logs/svgfit.mjs .anp pretraining/mid-training-annealing/`（1280 和 390 下图里的字不出画板、两两不压住）
Expected：`[1280] … texts=17 pageOverflow=0`、三个面板 `svgWidth=460`，`[390] … texts=17 pageOverflow=0`、`svgWidth=314`，没有别的行。

改过的两页也量一遍：`ORIGIN=http://127.0.0.1:4397/ SHOTS=0 node .superpowers/sdd/tools/measure.mjs pretraining/data-mixing/` 是 `displays=6 minDisplaySlack=449`、390 下 `pageOverflow=0`，`pre-scroll.mjs` 在 1280 下是 `[] []`，`slack390.mjs` 的 `min390=39`；pretraining-distillation 的表格余量还是 113px，`min390=14`。

量完按 PID 停掉预览，`lsof -nP -iTCP:4397 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 人工看一遍**

1280 和 390、亮色和暗色各看一遍，再悬停：三个面板上下对齐，余弦一条主色的线从 1 降到 0.1，下面一条灰色的数据；WSD 恒定到 80%，最后 20% 降到 0，衰减段下面是绿色的退火配比，80% 处一条竖虚线；分叉面板在 50% 处分出一条虚线的短退火，下面 3 小条警示色的候选数据，旁边写「3 份候选数据，各退火一次」和「× 3」。维度表四列，「评估一份数据」一列是 100%、20%、10%，和三个面板的读数一样。悬停 WSD 的衰减段，分叉面板的衰减段和 `wsd_lr` 的衰减一行一起亮；悬停任一面板的「评估一份数据」，三个面板的这一行和维度表的这一列一起亮。手机上表格不横向滚动，页面也不横向滚动。首页「预训练」的卡片是「10 个知识点 · 54 题」，模块页列出本页（第 10 个）。data-mixing 页上 `datamix-why` 的答案和「直觉」最后一句指向本页，pretraining-distillation 的追问末尾指向本页，两页的「相关知识点」里有本页。`WSD` 的弹窗没有「详解」链接（当前页就是详解）。

- [ ] **Step 14: 提交**

```bash
command find solutions -name __pycache__ -prune -exec rm -rf {} +
git add solutions/pretraining/mid_training_annealing.py solutions/pretraining/test_mid_training_annealing.py src/content/topics/pretraining/mid-training-annealing.mdx tests/e2e/mid-training-annealing.spec.ts src/content/topics/pretraining/data-mixing.mdx tests/e2e/data-mixing.spec.ts src/content/topics/pretraining/pretraining-distillation.mdx tests/e2e/pretraining-distillation.spec.ts src/data/glossary.ts README.md
git commit -m "feat: mid-training-annealing topic, the tenth page of the pretraining module, with what mid-training is (the stretch between the bulk of pretraining and post-training, the learning rate annealed while the data turn to higher-quality, more specialised mixtures; OLMo 2's second stage at 5% to 10% of the compute with Dolmino Mix 1124 and a linear decay to 0, Llama 3's three stages, not domain continued pretraining as in EvoLM, not SFT), WSD in MiniCPM's eq. 1 (the loss dropping fast once the decay starts at 0.036B, 10% of the tokens enough and 2.5% not; Hägele et al.'s constant rate with a linear 20% cooldown matching the best cosine at 210M; MiniCPM's section 5 with high-quality and SFT data mixed into the decay, GSM8K 31.8 against 34.2 at 1.2B), one anneal to value a dataset (Llama 3's half-trained 8B annealed over 40B tokens with 30% new data, about 1.9e21 FLOPs by 6ND, the 24.0% and 6.4% on GSM8K and MATH at 8B and next to nothing at 405B; OLMo 2's 19 microanneals, GSM* from 28.5 to 70.0), the three recipes compared in a table (switch point, reuse, cost of one evaluation at 100%, 20% and 10%, risk), how much to anneal and on what (Blakeney et al.'s last 20% at 1T tokens with MMLU, GSM8K and HumanEval up 6.90, 8.26 and 6.17 in table 5 and 10% to 20% best; Dolmino's sources and its 50B, 100B and 300B samples in table 13; three anneals averaged into one, with table 14's exception from 60.5 to 43.0), the risks (forgetting, inflated evaluation with GSM8K's training split in Dolmino and the 1119 held-out problems, a base that is no longer plain), ReMiT, and window papers only in follow-ups; in plain Python the WSD and cosine rates, the phase mixture, the tokens per source and a sampler that draws each document once, tested on both Pythons, and E2E; WSD is registered in the glossary, and data-mixing and pretraining-distillation point here and list it as related"
```

---

### Task 7: mid-training-for-rl 的 Explorable（`RlExposureExplorer`）

**推荐模型：** standard（三个滑块、一张折线图；每一步是精确的期望策略梯度，没有随机数；测试锁的数和 Task 8 的 Python 一致）

**Files:**
- Create: `src/lib/rl-exposure.ts`、`src/components/viz/RlExposureExplorer.tsx`、`tests/unit/rl-exposure.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `epg__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`Explorable`（`params` 的 `format` 也是滑块的 `aria-valuetext`）、`Board`；单元测试用 `src/lib/baseline-advantage.ts` 的 `blGradient(pi, R)` 对照梯度（不改它）。
- Produces：
  - `src/lib/rl-exposure.ts`：`EP_K`（8）、`EP_CORRECT`（0）、`EP_X_MIN`、`EP_X_MAX`、`EP_X_INIT`（−8、1、−2）、`EP_LRS`（0.25、0.5、1、2、4）、`EP_LR_INIT`（2，即 η = 1）、`EP_STEPS`（20、50、100、200、400、800）、`EP_STEPS_INIT`（2，即 100 步）、`EP_REFS`（−6、−4、−2、0）、`EP_HALF`（0.5）、`EP_MAX_STEPS`（10⁶）、`epSoftmax(z)`、`epRewards(k, correct)`、`epInitialLogits(x, k, correct)`、`epSuccess(z, r)`、`epStep(z, r, lr)`、`epCurve(x, lr, steps)`（长 `steps + 1`）、`epStepsTo(x, lr, threshold, maxSteps)`（`number | null`）、`epFmtPct(p)`、`epFmtX(x)`、`EpReadouts`、`epReadouts(x, lr, steps)`（`init`、`half`、`end`）、`EPG`、`epgX(t, steps)`、`epgY(p)`、`epgPath(curve)`。
  - `src/components/viz/RlExposureExplorer.tsx`：默认导出 `RlExposureExplorer`（三个滑块的名字是「mid-training 接触度（正确解法的初始 logit）」「学习率 η」「步数（横轴画到第几步）」），具名导出 `RlExposurePlot({ x, lr, steps })`。`div.epg[data-x][data-lr][data-steps]` 里：图例 `g.epg__key[data-hl="grad"]`、`g.epg__refs` 里 4 条 `path.epg__ref`、`g.epg__half[data-hl="half"]`（`line.epg__dash` 和 `rect.epg__hitbox`）、`line.epg__guide`、`g.epg__curve[data-hl="grad"]`（`path.epg__line` 和 `path.epg__hit`）、`circle.epg__dot--init[data-hl="init"]`、`circle.epg__dot--half[data-hl="half"]`、`circle.epg__dot--end[data-hl="end"]`（到 50% 的点和竖线只在横轴以内时画）；读数 `p.epg__row[data-hl="init"|"half"|"end"]`，数字在 `b[data-v="init"|"half"|"end"]` 里；图注 `p.epg__note`。
  - 联动 key：`init`、`grad`、`half`、`end`。Task 8 的 `mid_training_for_rl.py` 里依次是 `initial_logits` 设接触度的一行、`expected_pg_step` 算梯度的一行、`steps_to_threshold` 的比较和 `success_curve` 的 return。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/rl-exposure.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import RlExposureExplorer, { RlExposurePlot } from '../../src/components/viz/RlExposureExplorer';
import { blGradient } from '../../src/lib/baseline-advantage';
import {
  EP_CORRECT,
  EP_HALF,
  EP_K,
  EP_LR_INIT,
  EP_LRS,
  EP_MAX_STEPS,
  EP_REFS,
  EP_STEPS,
  EP_STEPS_INIT,
  EP_X_INIT,
  EP_X_MAX,
  EP_X_MIN,
  EPG,
  epCurve,
  epFmtPct,
  epFmtX,
  epgPath,
  epgX,
  epgY,
  epInitialLogits,
  epReadouts,
  epRewards,
  epSoftmax,
  epStep,
  epStepsTo,
  epSuccess,
} from '../../src/lib/rl-exposure';

const render = (x: number, lr: number, steps: number) => renderToStaticMarkup(<RlExposurePlot x={x} lr={lr} steps={steps} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const readouts = (html: string) => ['init', 'half', 'end'].map((k) => v(html, k));
/** 10px 的字：汉字和全角标点约 10px，其他字符按 6px 估 */
const textW = (s: string) => [...s].reduce((w, c) => w + (/[\u3000-\u9fff\uff00-\uffef]/.test(c) ? 10 : 6), 0);
const XS = Array.from({ length: EP_X_MAX - EP_X_MIN + 1 }, (_, i) => EP_X_MIN + i);
const R = epRewards();
/** 初始成功率 e^x / (e^x + K − 1) */
const p0 = (x: number) => Math.exp(x) / (Math.exp(x) + EP_K - 1);
/** 连续时间的近似：dp/dt = η·K/(K − 1)·p²(1 − p)²，从 p₀ 积到 1/2 */
const approx = (x: number, lr: number) => ((EP_K - 1) / (lr * EP_K)) * (1 / p0(x) - 1 / (1 - p0(x)) - 2 * Math.log(p0(x) / (1 - p0(x))));

describe('the toy policy', () => {
  it('K = 8 solutions, one of them correct; the exposure is its initial logit and the other logits are 0', () => {
    expect([EP_K, EP_CORRECT]).toEqual([8, 0]);
    expect(R).toEqual([1, 0, 0, 0, 0, 0, 0, 0]);
    expect(epRewards(3, 2)).toEqual([0, 0, 1]);
    expect(epInitialLogits(-2)).toEqual([-2, 0, 0, 0, 0, 0, 0, 0]);
    expect(epInitialLogits(1.5, 4, 3)).toEqual([0, 0, 0, 1.5]);
    expect(() => epInitialLogits(Number.NaN)).toThrow('exposure NaN');
    // softmax 以后：e^x / (e^x + K − 1)，不是 e^x / K（接触度加在 logit 上，不是乘在 softmax 以后的概率上）
    for (const x of XS) expect(epSuccess(epInitialLogits(x), R)).toBeCloseTo(p0(x), 15);
    expect(epSuccess(epInitialLogits(0), R)).toBe(0.125);
    expect(epSuccess(epInitialLogits(-2), R)).toBeCloseTo(0.018966913, 9);
    expect(epSoftmax([0, 0, 0, 0])).toEqual([0.25, 0.25, 0.25, 0.25]);
    // 先减去最大值：logit 很大也不溢出（1000 + ln 3 在 1000 附近只精确到约 1e−13）
    expect(epSoftmax([1000, 1000 + Math.log(3)])[1]).toBeCloseTo(0.75, 12);
  });

  it('one step is z + η∇J with ∇J = Σ_a π(a)R(a)(one-hot − π) = π ⊙ (R − J), the same gradient as baseline-advantage', () => {
    for (const z of [epInitialLogits(-2), epInitialLogits(1), [0.3, -1, 2, 0, 0.5, -0.2, 1.1, 0]]) {
      const pi = epSoftmax(z);
      const J = epSuccess(z, R);
      const g = epStep(z, R, 1).map((v, b) => v - z[b]);
      // z + g − z 和 g 差一个舍入误差，比 2^−52·|z| 小
      const ref = blGradient(pi, R);
      for (let b = 0; b < EP_K; b++) {
        expect(g[b]).toBeCloseTo(pi[b] * (R[b] - J), 14);
        expect(g[b]).toBeCloseTo(ref[b], 14);
      }
      // 各分量加起来是 0：logits 整体加一个常数，softmax 不变
      expect(g.reduce((a, b) => a + b, 0)).toBeCloseTo(0, 14);
      // 学习率乘在梯度上
      const g2 = epStep(z, R, 2).map((v, b) => v - z[b]);
      for (let b = 0; b < EP_K; b++) expect(g2[b]).toBeCloseTo(2 * g[b], 14);
    }
    expect(() => epStep([0, 0], [1, 0], 0)).toThrow('lr = 0');
  });

  it('a solution with probability 0 gets zero gradient and is never learned', () => {
    const z = [Number.NEGATIVE_INFINITY, 0, 0, 0, 0, 0, 0, 0];
    expect(epSuccess(z, R)).toBe(0);
    let w = z;
    for (let t = 0; t < 50; t++) w = epStep(w, R, 4);
    expect(w).toEqual(z);
    expect(epSuccess(w, R)).toBe(0);
  });

  it('the success rate rises every step, the wrong solutions stay tied, and the curve starts at J₀', () => {
    for (const x of [-8, -2, 1]) {
      const c = epCurve(x, 1, 200);
      expect(c).toHaveLength(201);
      expect(c[0]).toBeCloseTo(p0(x), 15);
      for (let t = 1; t <= 200; t++) expect(c[t]).toBeGreaterThan(c[t - 1]);
    }
    let z = epInitialLogits(-3);
    for (let t = 0; t < 30; t++) z = epStep(z, R, 1);
    for (let b = 2; b < EP_K; b++) expect(z[b]).toBe(z[1]);
    expect(epCurve(-2, 1, 0)).toEqual([epSuccess(epInitialLogits(-2), R)]);
    expect(() => epCurve(0, 1, 2.5)).toThrow('steps = 2.5');
  });

  it('steps to 50%: fewer for a higher exposure, about 1/η, close to the continuous estimate, and ≥ the threshold counts', () => {
    expect(XS.map((x) => epStepsTo(x, 1))).toEqual([18281, 6737, 2489, 924, 348, 134, 54, 23, 10, 4]);
    expect(EP_LRS.map((lr) => epStepsTo(-2, lr))).toEqual([210, 106, 54, 28, 15]);
    expect(EP_LRS.map((lr) => epStepsTo(-8, lr))).toEqual([73108, 36556, 18281, 9143, 4574]);
    // 初始概率很小时步数 ≈ (K − 1)/(K·η·J₀)：J₀ 小 e 倍，步数多约 e 倍
    expect(epStepsTo(-8, 1)! * p0(-8)).toBeCloseTo(7 / 8, 2);
    for (const x of [-8, -6, -4, -2]) expect(Math.abs(epStepsTo(x, 1)! / approx(x, 1) - 1)).toBeLessThan(0.05);
    expect(approx(-2, 1).toFixed(1)).toBe('52.1');
    // 初始成功率正好等于阈值时是第 0 步（不低于阈值就算到了）
    expect(epStepsTo(0, 1, 0.125)).toBe(0);
    expect(epStepsTo(2, 1)).toBe(0);
    expect(epStepsTo(-2, 1, 0.9)).toBe(epCurve(-2, 1, 200).findIndex((p) => p >= 0.9));
    // 到不了的阈值：maxSteps 步以后返回 null
    expect(epStepsTo(0, 1, 1, 100)).toBeNull();
    // 正好在第 maxSteps 步到达也算到了
    expect(epStepsTo(-2, 1, 0.5, 54)).toBe(54);
    expect(epStepsTo(-2, 1, 0.5, 53)).toBeNull();
    expect(EP_MAX_STEPS).toBe(1_000_000);
    expect(EP_HALF).toBe(0.5);
  });
});

describe('the readouts', () => {
  it('percentages: two significant digits below 1%, one decimal up to 99%, two decimals above', () => {
    expect(epFmtPct(0.000047920884)).toBe('0.0048%');
    expect(epFmtPct(0.0026096)).toBe('0.26%');
    expect(epFmtPct(0.018966913)).toBe('1.9%');
    expect(epFmtPct(0.125)).toBe('12.5%');
    expect(epFmtPct(0.9897)).toBe('99.0%');
    expect(epFmtPct(0.99973)).toBe('99.97%');
    expect(() => epFmtPct(1.5)).toThrow('probability 1.5');
    expect([epFmtX(-8), epFmtX(0), epFmtX(1)]).toEqual(['−8', '0', '1']);
  });

  it('at the start and at the ends of each slider (the same strings as mid_training_for_rl.py)', () => {
    expect(readouts(render(-2, 1, 100))).toEqual(['1.9%', '54', '97.9%']);
    expect(epReadouts(-2, 1, 100)).toEqual({ init: '1.9%', half: '54', end: '97.9%' });
    expect(readouts(render(-8, 1, 100))).toEqual(['0.0048%', '18281', '0.0048%']);
    expect(readouts(render(1, 1, 100))).toEqual(['28.0%', '4', '99.04%']);
    expect(readouts(render(-2, 0.25, 100))).toEqual(['1.9%', '210', '3.9%']);
    expect(readouts(render(-2, 4, 100))).toEqual(['1.9%', '15', '99.74%']);
    expect(readouts(render(-2, 1, 20))).toEqual(['1.9%', '54', '3.2%']);
    expect(readouts(render(-2, 1, 800))).toEqual(['1.9%', '54', '99.88%']);
    expect(readouts(render(-4, 1, 400))).toEqual(['0.26%', '348', '98.2%']);
  });
});

describe('the plot', () => {
  it('both axes are linear: steps from 0 to the slider, success from 0 to 1', () => {
    expect(epgX(0, 100)).toBe(EPG.X0);
    expect(epgX(100, 100)).toBe(EPG.X1);
    expect(epgX(50, 100)).toBe((EPG.X0 + EPG.X1) / 2);
    expect(epgY(0)).toBe(EPG.TOP + EPG.PH);
    expect(epgY(1)).toBe(EPG.TOP);
    expect(epgY(0.5)).toBe(EPG.TOP + EPG.PH / 2);
    expect(() => epgX(101, 100)).toThrow('step 101');
    expect(() => epgY(-0.1)).toThrow('probability -0.1');
  });

  it('one point per step; the chosen curve has a hit path on top, the reference curves sit under it', () => {
    const c = epCurve(-2, 1, 100);
    const d = epgPath(c);
    const pts = d.split(' ').map((p) => p.slice(1).split(',').map(Number));
    expect(pts).toHaveLength(101);
    expect(d.split(' ').map((q) => q[0]).join('')).toBe('M' + 'L'.repeat(100));
    expect(pts[0]).toEqual([EPG.X0, epgY(c[0])]);
    expect(pts[100]).toEqual([EPG.X1, epgY(c[100])]);
    const html = render(-2, 1, 100);
    expect(html).toContain(`<g class="epg__curve" data-hl="grad"><path class="epg__line" d="${d}"></path><path class="epg__hit" d="${d}"></path></g>`);
    expect(EP_REFS).toEqual([-6, -4, -2, 0]);
    for (const r of EP_REFS) expect(html).toContain(`<path class="epg__ref" d="${epgPath(epCurve(r, 1, 100))}"></path>`);
    expect(count(html, /<path class="epg__ref"/g)).toBe(4);
    // 参照曲线跟着 η 和步数变
    for (const r of EP_REFS) expect(render(-2, 4, 50)).toContain(`<path class="epg__ref" d="${epgPath(epCurve(r, 4, 50))}"></path>`);
    expect(html.indexOf('epg__refs')).toBeLessThan(html.indexOf('epg__curve'));
    expect(html).not.toContain('<!--');
  });

  it('the 50% line, the dot and the guide where the curve first reaches it, and the dots at both ends', () => {
    const yh = epgY(0.5);
    for (const [x, lr, s] of [
      [-2, 1, 100],
      [0, 0.25, 50],
      [1, 4, 20],
    ] as const) {
      const html = render(x, lr, s);
      const c = epCurve(x, lr, s);
      const h = epStepsTo(x, lr)!;
      expect(html).toContain(`<line class="epg__dash" x1="${EPG.X0}" y1="${yh}" x2="${EPG.X1}" y2="${yh}"></line>`);
      expect(html).toContain(`<circle class="epg__dot epg__dot--half" cx="${epgX(h, s)}" cy="${epgY(c[h])}" r="3" data-hl="half"></circle>`);
      expect(html).toContain(`<line class="epg__guide" x1="${epgX(h, s)}" y1="${epgY(c[h])}" x2="${epgX(h, s)}" y2="${EPG.TOP + EPG.PH}"></line>`);
      expect(html).toContain(`<circle class="epg__dot epg__dot--init" cx="${EPG.X0}" cy="${epgY(c[0])}" r="3" data-hl="init"></circle>`);
      expect(html).toContain(`<circle class="epg__dot epg__dot--end" cx="${EPG.X1}" cy="${epgY(c[s])}" r="3" data-hl="end"></circle>`);
      expect(c[h]).toBeGreaterThanOrEqual(0.5);
      if (h > 0) expect(c[h - 1]).toBeLessThan(0.5);
      expect(html).toContain('成功率到 50% 要 <b data-v="half">' + h + '</b> 步</p>');
    }
    // 到 50% 的步数超出横轴：不画点和竖线，读数照写并说明
    const far = render(-4, 1, 100);
    expect(far).not.toContain('epg__dot--half');
    expect(far).not.toContain('epg__guide');
    expect(far).toContain('成功率到 50% 要 <b data-v="half">348</b> 步，在横轴以外</p>');
  });

  it('the legends, the ticks and the label say what is drawn', () => {
    const html = render(-2, 1, 100);
    for (const t of ['滑块选的接触度', '接触度 −6、−4、−2、0', '横轴是梯度上升的步数，纵轴是成功率 J']) expect(html).toContain(t);
    for (const t of ['0%', '50%', '100%']) expect(count(html, new RegExp(`class="epg__tick"[^>]*>${t}</text>`, 'g'))).toBe(1);
    for (const t of ['0', '50', '100']) expect(count(html, new RegExp(`class="epg__tick"[^>]*>${t}</text>`, 'g'))).toBe(1);
    expect(render(-2, 1, 20)).toMatch(/class="epg__tick"[^>]*>10<\/text>/);
    expect(html).toContain('aria-label="接触度 −2、η = 1，初始成功率 1.9%：成功率到 50% 要 54 步，第 100 步是 97.9%"');
    expect(html).toContain('<p class="epg__row" data-hl="init">初始成功率 J₀ = π(正确解法)：<b data-v="init">1.9%</b></p>');
    expect(html).toContain('<p class="epg__row" data-hl="end">第 100 步的成功率：<b data-v="end">97.9%</b></p>');
  });

  it('the marks light with their readouts: init, grad, half and end', () => {
    const html = render(-2, 1, 100);
    expect(count(html, /data-hl="init"/g)).toBe(2);
    expect(count(html, /data-hl="grad"/g)).toBe(2);
    expect(count(html, /data-hl="half"/g)).toBe(3);
    expect(count(html, /data-hl="end"/g)).toBe(2);
    expect(count(html, /data-hl="/g)).toBe(9);
    expect(count(render(-4, 1, 100), /data-hl="half"/g)).toBe(2);
  });

  it('every mark stays inside the plot, and the legends and the axis title fit', () => {
    for (const x of XS)
      for (const lr of EP_LRS)
        for (const s of EP_STEPS) {
          const c = epCurve(x, lr, s);
          for (const p of [c[0], c[s]]) {
            expect(epgY(p)).toBeGreaterThanOrEqual(EPG.TOP);
            expect(epgY(p)).toBeLessThanOrEqual(EPG.TOP + EPG.PH);
          }
        }
    expect(22 + textW('滑块选的接触度')).toBeLessThan(150);
    expect(168 + textW('接触度 −6、−4、−2、0')).toBeLessThan(EPG.W - 4);
    // 横轴最右的刻度（800）以 X1 为中心，右边要放得下它的一半
    expect(EPG.X1 + textW(String(EP_STEPS[EP_STEPS.length - 1])) / 2).toBeLessThan(EPG.W - 4);
    expect(EPG.X1 - textW('横轴是梯度上升的步数，纵轴是成功率 J') * 0.9).toBeGreaterThan(EPG.X0);
    expect(EPG.TOP + EPG.PH + 25).toBeLessThan(EPG.H);
  });

  it('the explorable starts at exposure −2, η = 1 and 100 steps, with three sliders and a note that says 示意', () => {
    expect([EP_X_MIN, EP_X_MAX, EP_X_INIT]).toEqual([-8, 1, -2]);
    expect(EP_LRS).toEqual([0.25, 0.5, 1, 2, 4]);
    expect(EP_LRS[EP_LR_INIT]).toBe(1);
    expect(EP_STEPS).toEqual([20, 50, 100, 200, 400, 800]);
    expect(EP_STEPS[EP_STEPS_INIT]).toBe(100);
    const html = renderToStaticMarkup(<RlExposureExplorer />);
    expect(html).toContain('data-x="-2" data-lr="1" data-steps="100"');
    for (const t of ['mid-training 接触度（正确解法的初始 logit）', '学习率 η', '步数（横轴画到第几步）']) expect(html).toContain(t);
    expect(html).toContain('aria-valuetext="−2"');
    expect(html).toContain('灰线从左到右是接触度 0、−2、−4、−6。示意：');
  });
});
```

数字都能手算：初始成功率是 $e^x/(e^x + 7)$，$x = 0$ 时正好是 $1/8 = 12.5\%$，$x = -2$ 时是 $0.1353/7.1353 = 1.9\%$。一步里对的解法的 logit 涨 $\eta J(1 - J)$，另外 7 个各降 $\eta J(1 - J)/7$；$J_0$ 很小时到 50% 约要 $(K - 1)/(K\eta J_0)$ 步，$x = -8$ 时 $J_0 = 4.79\times10^{-5}$，约 18260 步，迭代出来是 18281 步。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/rl-exposure.test.tsx`
Expected：`Test Files  1 failed (1)`，`Error: Cannot find module '../../src/components/viz/RlExposureExplorer'`（或 `../../src/lib/rl-exposure`）。

- [ ] **Step 3: 策略、更新和坐标**

新建 `src/lib/rl-exposure.ts`：

```ts
/**
 * mid-training-for-rl 页 Explorable 的数据：K = 8 种解法的 softmax 策略，只有第 0 种是对的（reward 1，其余 0）。
 * mid-training 的接触度 x 是正确解法的初始 logit，其余 7 个 logit 是 0，初始成功率 J₀ = e^x / (e^x + K − 1)。
 * 每一步按精确的期望策略梯度（不采样）做梯度上升 z ← z + η∇J，∇J = Σ_a π(a) R(a) ∇log π(a)，
 * softmax 的 score ∇log π(a) 是 one-hot 减 π，合起来是 π ⊙ (R − J)。全部按公式算，没有随机数，是示意。
 * 和 solutions/pretraining/mid_training_for_rl.py 一一对应（initial_logits、expected_pg_step、success_curve、steps_to_threshold、figure_readouts）。
 */

/** 解法的个数和唯一对的那一种 */
export const EP_K = 8;
export const EP_CORRECT = 0;
/** 接触度的滑块：正确解法的初始 logit，−8 到 1 的整数，初值 −2 */
export const EP_X_MIN = -8;
export const EP_X_MAX = 1;
export const EP_X_INIT = -2;
/** 学习率 η 的滑块：5 档，初值 1 */
export const EP_LRS: readonly number[] = [0.25, 0.5, 1, 2, 4];
export const EP_LR_INIT = 2;
/** 步数的滑块（横轴画到第几步）：6 档，初值 100；都是偶数，横轴中间的刻度是整数 */
export const EP_STEPS: readonly number[] = [20, 50, 100, 200, 400, 800];
export const EP_STEPS_INIT = 2;
/** 灰色的参照曲线：接触度 −6、−4、−2、0 */
export const EP_REFS: readonly number[] = [-6, -4, -2, 0];
/** 读数里「到 50%」的阈值 */
export const EP_HALF = 0.5;
/** 找阈值时最多迭代的步数：接触度 −8、η = 0.25 时要 73108 步，远小于它 */
export const EP_MAX_STEPS = 1_000_000;

export function epSoftmax(z: readonly number[]): number[] {
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

/** reward：正确解法是 1，其余 0 */
export function epRewards(k = EP_K, correct = EP_CORRECT): number[] {
  return Array.from({ length: k }, (_, i) => (i === correct ? 1 : 0));
}

/** 底座：mid-training 只抬高正确解法的 logit（接触度 x），其余是 0 */
export function epInitialLogits(x: number, k = EP_K, correct = EP_CORRECT): number[] {
  if (!Number.isFinite(x)) throw new Error(`exposure ${x} must be finite`);
  const z = new Array<number>(k).fill(0);
  z[correct] = x;
  return z;
}

/** 成功率 J = Σ_a π(a) R(a) */
export function epSuccess(z: readonly number[], r: readonly number[]): number {
  const pi = epSoftmax(z);
  return pi.reduce((acc, p, a) => acc + p * r[a], 0);
}

/** 一步精确的期望策略梯度：∇J 的第 b 个分量是 Σ_a π(a) R(a) (1[a = b] − π(b))，再 z + η∇J */
export function epStep(z: readonly number[], r: readonly number[], lr: number): number[] {
  if (!(lr > 0 && Number.isFinite(lr))) throw new Error(`lr = ${lr} must be positive`);
  const pi = epSoftmax(z);
  const w = pi.map((p, a) => p * r[a]);
  const grad = pi.map((pb, b) => w.reduce((acc, wa, a) => acc + wa * ((a === b ? 1 : 0) - pb), 0));
  return z.map((v, b) => v + lr * grad[b]);
}

/** 从底座出发迭代 steps 步，第 t 个数是第 t 步的成功率（第 0 个是初始成功率） */
export function epCurve(x: number, lr: number, steps: number): number[] {
  if (!(Number.isInteger(steps) && steps >= 0)) throw new Error(`steps = ${steps} must be a non-negative integer`);
  const r = epRewards();
  let z = epInitialLogits(x);
  const out = [epSuccess(z, r)];
  for (let t = 0; t < steps; t++) {
    z = epStep(z, r, lr);
    out.push(epSuccess(z, r));
  }
  return out;
}

/** 成功率第一次不低于 threshold 的步数；maxSteps 步以内到不了时是 null */
export function epStepsTo(x: number, lr: number, threshold = EP_HALF, maxSteps = EP_MAX_STEPS): number | null {
  const r = epRewards();
  let z = epInitialLogits(x);
  for (let t = 0; t <= maxSteps; t++) {
    if (epSuccess(z, r) >= threshold) return t;
    z = epStep(z, r, lr);
  }
  return null;
}

/** 百分数：不到 1% 时两位有效数字，1% 到 99% 一位小数，不低于 99% 两位小数（这些数都不是有限小数，不会正好落在进位的中点上） */
export function epFmtPct(p: number): string {
  if (!(p >= 0 && p <= 1)) throw new Error(`probability ${p} out of range`);
  const v = 100 * p;
  if (v < 1) return `${v.toPrecision(2)}%`;
  if (v < 99) return `${v.toFixed(1)}%`;
  return `${v.toFixed(2)}%`;
}

/** 接触度的写法：负号用 U+2212 */
export const epFmtX = (x: number): string => (x < 0 ? `−${-x}` : String(x));

export interface EpReadouts {
  /** 初始成功率 */
  init: string;
  /** 成功率到 50% 的步数 */
  half: string;
  /** 横轴最后一步的成功率 */
  end: string;
}

/** 读数：两个成功率见 epFmtPct，步数是整数（滑块的范围内都到得了 50%） */
export function epReadouts(x: number, lr: number, steps: number): EpReadouts {
  const curve = epCurve(x, lr, steps);
  const half = epStepsTo(x, lr);
  if (half === null) throw new Error(`exposure ${x} with lr = ${lr} does not reach 50%`);
  return { init: epFmtPct(curve[0]), half: String(half), end: epFmtPct(curve[steps]) };
}

/**
 * 几何：横轴是步数 0 到 steps，纵轴是成功率 0 到 1，都是线性的。图例一行在 y = 12，画图区从 y = 26 到 176。
 */
export const EPG = { W: 346, H: 210, X0: 34, X1: 330, TOP: 26, PH: 150 } as const;

const r2 = (v: number) => Number(v.toFixed(2));

export function epgX(t: number, steps: number): number {
  if (!(t >= 0 && t <= steps)) throw new Error(`step ${t} is outside 0..${steps}`);
  return r2(EPG.X0 + (t / steps) * (EPG.X1 - EPG.X0));
}

export function epgY(p: number): number {
  if (!(p >= 0 && p <= 1)) throw new Error(`probability ${p} is outside the plot`);
  return r2(EPG.TOP + EPG.PH - p * EPG.PH);
}

/** 一条成功率曲线：每一步一个点 */
export function epgPath(curve: readonly number[]): string {
  const steps = curve.length - 1;
  return curve.map((p, t) => `${t === 0 ? 'M' : 'L'}${epgX(t, steps)},${epgY(p)}`).join(' ');
}
```

滑块范围里最慢的是接触度 −8、$\eta = 0.25$，要 73108 步，每次拖动都重新迭代，在浏览器里是几毫秒的事。`epReadouts` 遇到到不了 50% 的情况直接报错：滑块的范围里都到得了。

- [ ] **Step 4: 组件**

新建 `src/components/viz/RlExposureExplorer.tsx`：

```tsx
import { EP_HALF, EP_LR_INIT, EP_LRS, EP_REFS, EP_STEPS, EP_STEPS_INIT, EP_X_INIT, EP_X_MAX, EP_X_MIN, EPG, epCurve, epFmtX, epgPath, epgX, epgY, epReadouts, epStepsTo } from '../../lib/rl-exposure';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  /** 接触度：正确解法的初始 logit */
  x: number;
  lr: number;
  steps: number;
}

const ROW = 12;
const Y_TICKS = [0, 0.5, 1];

/**
 * 横轴是梯度上升的步数（0 到滑块选的步数），纵轴是成功率 J（正确解法的概率）。灰色的细线是接触度 −6、−4、−2、0 的参照曲线，
 * 主色的线是滑块选的接触度；水平虚线是 50%，主色的线第一次不低于它的地方有一个点和一条竖的细线（在横轴以内时才画）。
 * 联动 key：init（起点和读数 ↔ mid_training_for_rl.py 里 initial_logits 设接触度的一行）、grad（主色的线和它的图例 ↔ expected_pg_step 算梯度的一行）、
 * half（虚线、到 50% 的点和读数 ↔ steps_to_threshold 的比较）、end（终点和读数 ↔ success_curve 的 return）。
 */
export function RlExposurePlot({ x, lr, steps }: Props) {
  const curve = epCurve(x, lr, steps);
  const rd = epReadouts(x, lr, steps);
  const half = epStepsTo(x, lr);
  const shown = half !== null && half <= steps;
  const base = EPG.TOP + EPG.PH;
  const yHalf = epgY(EP_HALF);
  const main = epgPath(curve);
  return (
    <div className="epg" data-x={x} data-lr={lr} data-steps={steps}>
      <Board width={EPG.W} height={EPG.H} label={`接触度 ${epFmtX(x)}、η = ${lr}，初始成功率 ${rd.init}：成功率到 50% 要 ${rd.half} 步，第 ${steps} 步是 ${rd.end}`}>
        <g className="epg__key" data-hl="grad">
          <line className="epg__line" x1={4} y1={ROW - 3} x2={18} y2={ROW - 3} />
          <text className="epg__name" x={22} y={ROW}>
            滑块选的接触度
          </text>
        </g>
        <line className="epg__ref" x1={150} y1={ROW - 3} x2={164} y2={ROW - 3} />
        <text className="epg__name" x={168} y={ROW}>
          接触度 −6、−4、−2、0
        </text>
        <line className="epg__axis" x1={EPG.X0} y1={base} x2={EPG.X1} y2={base} />
        <line className="epg__axis" x1={EPG.X0} y1={EPG.TOP} x2={EPG.X0} y2={base} />
        {Y_TICKS.map((p) => (
          <text key={`y${p}`} className="epg__tick" x={EPG.X0 - 4} y={epgY(p) + 3} textAnchor="end">
            {`${100 * p}%`}
          </text>
        ))}
        {[0, steps / 2, steps].map((t) => (
          <text key={`x${t}`} className="epg__tick" x={epgX(t, steps)} y={base + 11} textAnchor="middle">
            {String(t)}
          </text>
        ))}
        <text className="epg__tick" x={EPG.X1} y={base + 25} textAnchor="end">
          横轴是梯度上升的步数，纵轴是成功率 J
        </text>
        <g className="epg__refs">
          {EP_REFS.map((r) => (
            <path key={r} className="epg__ref" d={epgPath(epCurve(r, lr, steps))} />
          ))}
        </g>
        <g className="epg__half" data-hl="half">
          <line className="epg__dash" x1={EPG.X0} y1={yHalf} x2={EPG.X1} y2={yHalf} />
          <rect className="epg__hitbox" x={EPG.X0} y={yHalf - 4} width={EPG.X1 - EPG.X0} height={8} />
        </g>
        {shown && <line className="epg__guide" x1={epgX(half, steps)} y1={epgY(curve[half])} x2={epgX(half, steps)} y2={base} />}
        <g className="epg__curve" data-hl="grad">
          <path className="epg__line" d={main} />
          <path className="epg__hit" d={main} />
        </g>
        <circle className="epg__dot epg__dot--init" cx={epgX(0, steps)} cy={epgY(curve[0])} r={3} data-hl="init" />
        {shown && <circle className="epg__dot epg__dot--half" cx={epgX(half, steps)} cy={epgY(curve[half])} r={3} data-hl="half" />}
        <circle className="epg__dot epg__dot--end" cx={epgX(steps, steps)} cy={epgY(curve[steps])} r={3} data-hl="end" />
      </Board>
      <div className="epg__read">
        <p className="epg__row" data-hl="init">
          {'初始成功率 J₀ = π(正确解法)：'}
          <b data-v="init">{rd.init}</b>
        </p>
        <p className="epg__row" data-hl="half">
          {'成功率到 50% 要 '}
          <b data-v="half">{rd.half}</b>
          {shown ? ' 步' : ' 步，在横轴以外'}
        </p>
        <p className="epg__row" data-hl="end">
          {`第 ${steps} 步的成功率：`}
          <b data-v="end">{rd.end}</b>
        </p>
      </div>
    </div>
  );
}

export default function RlExposureExplorer() {
  return (
    <Explorable
      label="底座给正确解法的概率决定 RL 学得多快：拖动 mid-training 接触度、学习率 η 和步数，看精确的期望策略梯度把成功率推到 50% 要多少步"
      params={[
        { key: 'x', label: 'mid-training 接触度（正确解法的初始 logit）', min: EP_X_MIN, max: EP_X_MAX, initial: EP_X_INIT, format: epFmtX },
        { key: 'l', label: '学习率 η', min: 0, max: EP_LRS.length - 1, initial: EP_LR_INIT, format: (v) => String(EP_LRS[v]) },
        { key: 's', label: '步数（横轴画到第几步）', min: 0, max: EP_STEPS.length - 1, initial: EP_STEPS_INIT, format: (v) => String(EP_STEPS[v]) },
      ]}
    >
      {({ x, l, s }) => (
        <>
          <RlExposurePlot x={x} lr={EP_LRS[l]} steps={EP_STEPS[s]} />
          <p className="epg__note">
            {'K = 8 种解法、只有一种对，其余 7 个 logit 是 0；每一步按精确的期望策略梯度 z ← z + η·π ⊙ (R − J) 更新，不采样。灰线从左到右是接触度 0、−2、−4、−6。示意：真实的模型里「接触度」是 mid-training 让底座更常生成这类解法，不是改一个 logit。'}
          </p>
        </>
      )}
    </Explorable>
  );
}
```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/rl-exposure.test.tsx`
Expected：`Tests  14 passed (14)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- RlExposureExplorer（mid-training-for-rl：底座给正确解法的概率决定期望的策略梯度学得多快） ---------- */
.epg .viz-svg { max-width: 480px; margin-inline: auto; }
.epg__axis { stroke: var(--viz-muted); stroke-width: 1; }
.viz-svg .epg__tick { font-size: 9px; fill: var(--text-2); }
.viz-svg .epg__name { font-size: 10px; fill: var(--text); }
.viz-svg .epg__tick, .viz-svg .epg__name { font-family: var(--font-sans); pointer-events: none; }
/* 主色的线是滑块选的接触度，下面垫一条透明的粗线接指针；灰色的参照曲线和竖的细线不接指针。
   高亮时全局的规则给图元描上 --link-hl 的边（.viz-svg [data-hl-on] …），透明的线和窄条要写得比它更具体，才不会被描出来 */
.epg__line { fill: none; stroke: var(--accent); stroke-width: 2; }
.viz-svg .epg__ref { fill: none; stroke: var(--viz-muted); stroke-width: 1; pointer-events: none; }
.viz-svg .epg__hit, .viz-svg [data-hl-on] .epg__hit { fill: none; stroke: transparent; stroke-width: 10px; }
.viz-svg .epg__hitbox, .viz-svg [data-hl-on] .epg__hitbox { fill: transparent; stroke: none; }
.epg__dash { stroke: var(--text); stroke-width: 1.2; stroke-dasharray: 4 3; }
.viz-svg .epg__guide { stroke: var(--viz-muted); stroke-width: 1; stroke-dasharray: 2 3; pointer-events: none; }
.epg__dot { fill: var(--accent); stroke: var(--surface); stroke-width: 1; }
.viz-svg .epg__curve[data-hl-on] .epg__line { stroke-width: 3px; }
.epg__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.epg__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.epg__read b { color: var(--accent); white-space: nowrap; }
.epg__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
.epg__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

主色的线是滑块选的接触度，灰色的细线是参照曲线（不接指针），50% 是一条虚线，点是主色。点亮时由全局的规则描边（`--link-hl`），透明的粗线和窄条写得比它更具体，不会被描出来。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/rl-exposure.test.tsx`，看到失败后恢复（先 `cp <文件> .superpowers/sdd/11c-logs/bak/<文件名>.bak`，看完 `cp` 回来，再 `cmp` 确认一样）。第 1 到 20 条和第 35 条改 `src/lib/rl-exposure.ts`，第 21 到 34 条改 `src/components/viz/RlExposureExplorer.tsx`：

1. `((a === b ? 1 : 0) - pb)` 改成 `(a === b ? 1 : 0)`（score 少了减去的 π，相当于丢了 baseline，梯度成了 π ⊙ R）：`6 failed`
2. `const w = pi.map((p, a) => p * r[a]);` 改成 `const w = r.map((v) => v);`（期望里没有乘概率，把 ∇log π 当成了 ∇π）：`7 failed`
3. `init: epFmtPct(curve[0])` 改成 `init: epFmtPct(Math.exp(x) / EP_K)`（接触度乘在 softmax 以后的均匀分布上，没有重新归一化）：`2 failed`
4. `if (epSuccess(z, r) >= threshold) return t;` 改成 `if (epSuccess(z, r) > threshold) return t;`（正好等于阈值不算到）：`1 failed`
5. `return z.map((v, b) => v + lr * grad[b]);` 改成 `return z.map((v, b) => v + grad[b]);`（学习率没乘上）：`3 failed`
6. `v + lr * grad[b]` 改成 `v - lr * grad[b]`（梯度下降，成功率往下走）：`9 failed`
7. `const e = z.map((v) => Math.exp(v - m));` 改成 `const e = z.map((v) => Math.exp(v));`（softmax 不先减最大值，logit 大时溢出）：`1 failed`
8. `z[correct] = x;` 改成 `z[correct] = -x;`（接触度的符号反了）：`7 failed`
9. `for (let t = 0; t < steps; t++) {` 改成 `for (let t = 1; t < steps; t++) {`（曲线少一步）：`8 failed`
10. `for (let t = 0; t <= maxSteps; t++) {` 改成 `for (let t = 0; t < maxSteps; t++) {`（第 maxSteps 步到了也不算）：`1 failed`
11. `if (v < 99) return` 改成 `if (v < 100) return`（99% 以上也只留一位小数）：`2 failed`
12. `v.toPrecision(2)` 改成 `v.toPrecision(3)`（不到 1% 时多一位有效数字）：`2 failed`
13. `(x < 0 ?` 改成 `(x > 0 ?`（接触度的负号写到了正数上）：`3 failed`
14. `export const EP_X_INIT = -2;` 改成 `export const EP_X_INIT = -3;`（初值不是 −2）：`1 failed`
15. `export const EP_LRS: readonly number[] = [0.25, 0.5, 1, 2, 4];` 改成 `export const EP_LRS: readonly number[] = [0.25, 0.5, 1, 2, 8];`（学习率的最大一档）：`2 failed`
16. `export const EP_REFS: readonly number[] = [-6, -4, -2, 0];` 改成 `export const EP_REFS: readonly number[] = [-6, -4, -2];`（少一条参照曲线）：`1 failed`
17. `return r2(EPG.TOP + EPG.PH - p * EPG.PH);` 改成 `return r2(EPG.TOP + p * EPG.PH);`（纵轴上下倒了）：`1 failed`
18. `(t / steps) * (EPG.X1 - EPG.X0)` 改成 `(t / steps) * EPG.X1`（横轴画出了画板）：`3 failed`
19. `t === 0 ? 'M' : 'L'` 改成 `t === 1 ? 'M' : 'L'`（路径的第一个点不是起点）：`1 failed`
20. `if (!(Number.isInteger(steps) && steps >= 0))` 改成 `if (!(steps >= 0))`（步数不是整数也不报错）：`1 failed`
21. `const shown = half !== null && half <= steps;` 改成 `const shown = half !== null;`（到 50% 的点画到了横轴以外）：`4 failed`
22. `<g className="epg__curve" data-hl="grad">` 改成 `<g className="epg__curve" data-hl="end">`（主色的线挂错了 key）：`2 failed`
23. `r={3} data-hl="init" />` 改成 `r={3} data-hl="end" />`（起点挂错了 key）：`2 failed`
24. `className="epg__ref" d={epgPath(epCurve(r, lr, steps))}` 改成 `className="epg__ref" d={epgPath(epCurve(r, 1, steps))}`（参照曲线不跟着 η）：`1 failed`
25. `{shown ? ' 步' : ' 步，在横轴以外'}` 改成 `{' 步'}`（超出横轴时没有说明）：`1 failed`
26. `const yHalf = epgY(EP_HALF);` 改成 `const yHalf = epgY(0.4);`（虚线不在 50%）：`1 failed`
27. `y1={epgY(curve[half])} x2={epgX(half, steps)} y2={base}` 改成 `y1={EPG.TOP} x2={epgX(half, steps)} y2={base}`（竖的细线从顶上画下来）：`1 failed`
28. `初始成功率 ${rd.init}：` 改成 `初始成功率 ${rd.end}：`（读屏说明里的初始成功率写成了终点的）：`1 failed`
29. `initial: EP_X_INIT, format: epFmtX` 改成 `initial: EP_X_INIT, format: String`（滑块的读数用了 ASCII 的减号）：`1 failed`
30. `灰线从左到右是接触度 0、−2、−4、−6。示意：` 改成 `灰线从左到右是接触度 0、−2、−4、−6。`（图注没有写示意）：`1 failed`
31. `          接触度 −6、−4、−2、0` 改成 `          接触度 −6、−4、−2`（图例少写了一条）：`1 failed`
32. `const Y_TICKS = [0, 0.5, 1];` 改成 `const Y_TICKS = [0, 1];`（纵轴没有 50% 的刻度）：`1 failed`
33. `{[0, steps / 2, steps].map((t) => (` 改成 `{[0, steps].map((t) => (`（横轴没有中间的刻度）：`1 failed`
34. `cx={epgX(steps, steps)} cy={epgY(curve[steps])}` 改成 `cx={epgX(steps, steps)} cy={epgY(curve[steps - 1])}`（终点画在倒数第二步）：`1 failed`
35. `W: 346` 改成 `W: 340`（画板右边放不下横轴最右的刻度 800）：`1 failed`

第 1 到 4 条是这一页的四个典型错误（丢了 baseline、把 $\nabla\log\pi$ 当成 $\nabla\pi$、接触度乘在 softmax 以后、阈值用 `>`），第 5 到 10 条是更新、softmax、接触度和迭代的步数，第 11 到 13 条是读数的写法，第 14 到 20 条是滑块的档位、参照曲线、坐标、路径和参数检查，第 21 条起是组件里的点、key、参照曲线、说明、虚线、竖线、读屏说明、滑块的读数、图注、图例和刻度。

- [ ] **Step 8: README**

`README.md`，图组件清单，在 `MlpBackpropStepper` 那一条前面插入一条（接在 Task 5 的 `AnnealTimelinePanel` 后面）：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `RlExposureExplorer`（mid-training-for-rl，`client:visible`）：Explorable，三个滑块（mid-training 接触度，即正确解法的初始 logit：−8 到 1 的整数，初值 −2；学习率 η：0.25、0.5、1、2、4，初值 1；步数：20、50、100、200、400、800，初值 100）。K = 8 种解法的 softmax 策略只有第 0 种对，其余 7 个 logit 是 0，每一步按精确的期望策略梯度 z ← z + η·π ⊙ (R − J) 更新，不采样，示意。横轴是步数（0 到滑块选的步数），纵轴是成功率 J：灰色的细线是接触度 −6、−4、−2、0 的参照曲线，主色的线是选的接触度，水平虚线是 50%，主色的线第一次不低于它的地方有一个点和一条竖的细线（在横轴以内时才画）。读数是初始成功率、到 50% 的步数（超出横轴时照写并注明）和最后一步的成功率。起点、主色的线、50% 的虚线和点、终点和对应的读数挂 `init`、`grad`、`half`、`end`。公式在 `src/lib/rl-exposure.ts`，和 `solutions/pretraining/mid_training_for_rl.py` 的 `figure_readouts` 一样；单元测试拿它的梯度和 `src/lib/baseline-advantage.ts` 的 `blGradient` 对照。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  130 passed (130)`、`Tests  1176 passed (1176)`（多了本任务的 14 个）；pytest `1009 passed`（和 Task 6 一样）；`109 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（在仓库根目录跑；没有这个 venv 就跳过）
Expected：`1009 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test`
Expected：0 failed，`1523 passed`、`11 skipped`（和 Task 6 一样，这个任务只加单元测试，图还没有页面用）。跑完 `lsof -nP -iTCP:4397 -sTCP:LISTEN` 没有输出。机器负载高时个别旧 spec 可能在 `page.goto` 或等图水合时超时，单独重跑那个 spec 应该全过。

图里的字（`src/lib/` 和组件里的中文字符串）照页面的措辞和缩写规则（构建只查 MDX，见「10c 审核后确认的事实」）：

```bash
command grep -n "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少" src/lib/rl-exposure.ts src/components/viz/RlExposureExplorer.tsx
for f in src/lib/rl-exposure.ts src/components/viz/RlExposureExplorer.tsx; do python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^\s*(//|/?\*).*$","",s); print(sys.argv[1].split("/")[-1], sorted({w for t in re.findall(r"[\x27\x60\"]([^\x27\x60\"\n]*[\u4e00-\u9fff][^\x27\x60\"\n]*)[\x27\x60\"]|>([^<>{}\n]*[\u4e00-\u9fff][^<>{}\n]*)<", s) for x in t for w in re.findall(r"(?<![A-Za-z0-9_])[A-Z][A-Z0-9]+(?![A-Za-z0-9_])", x)}))' "$f"; done
```

Expected：第一条没有输出；第二条打印 `rl-exposure.ts []`、`RlExposureExplorer.tsx ['RL']`（`RL` 已登记）。

Run: `command grep -nE '^\s*(//|/\*|\*)' src/lib/rl-exposure.ts src/components/viz/RlExposureExplorer.tsx tests/unit/rl-exposure.test.tsx | command grep -wE "LR|EMA|TPP|NLL|FLOP|KD|CE|SWA|CPT|QA|OOD"`
Expected：没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/rl-exposure.ts src/components/viz/RlExposureExplorer.tsx tests/unit/rl-exposure.test.tsx src/styles/viz.css README.md
git commit -m "feat: RlExposureExplorer for mid-training-for-rl (a softmax policy over K = 8 solutions with one correct, reward 1 for it and 0 for the rest, its initial logit the mid-training exposure and the other 7 logits 0, so that the initial success rate is e^x / (e^x + 7); every step is the exact expected policy gradient z + eta * pi * (R - J) without sampling; sliders for the exposure, -8 to 1 starting at -2, the learning rate eta, 0.25 to 4 starting at 1, and the steps drawn, 20 to 800 starting at 100; the plot draws the success rate against the step for the chosen exposure in the accent and for exposures -6, -4, -2 and 0 in grey, with the 50% line and a dot and guide where the chosen curve first reaches it, drawn only inside the axis; the readouts give the initial success rate, the steps to 50% (54 at the start, 18281 at -8) and the success rate at the last step, the twins of mid_training_for_rl.py's figure_readouts, and the unit test checks the gradient against baseline-advantage's blGradient, a zero-probability solution that never moves, the steps falling as the exposure rises and roughly as 1/eta, the continuous estimate (K - 1)/(K eta J0), the threshold counted when reached, the paths, the marks and the labels)"
```

---

### Task 8: mid-training-for-rl 知识点（NumPy 解法 + 页面 + E2E）

**推荐模型：** standard（内容照抄；六个已有页面各加一句指针，其中三页加 `related`，Task 6 的页面换一句、加 `related`，四个 spec 改断言，README 两处，都按原文替换）

**Files:**
- Create: `solutions/pretraining/mid_training_for_rl.py`、`solutions/pretraining/test_mid_training_for_rl.py`、`src/content/topics/pretraining/mid-training-for-rl.mdx`、`tests/e2e/mid-training-for-rl.spec.ts`
- Modify: `src/content/topics/pretraining/mid-training-annealing.mdx`（「直觉」最后一句、`related`）、`tests/e2e/mid-training-annealing.spec.ts`（`related` 的断言和测试名）、`src/content/topics/rl-basics/policy-gradient.mdx`（「推导」一句、`related`）、`tests/e2e/policy-gradient.spec.ts`（`others` 和测试名）、`src/content/topics/rl-basics/exploration-bandits.mdx`（`bandit-llm` 的答案一句、`related`）、`tests/e2e/exploration-bandits.spec.ts`（`others` 和测试名）、`src/content/topics/reasoning/rl-reasoning-boundary.mdx`（`passk-expand` 的答案一条、`related`）、`src/content/topics/reasoning/r1-style-rl.mdx`（`r1-aha` 的答案一条）、`src/content/topics/alignment-rl/rlvr.mdx`（`rlvr-grpo-why` 的答案一句）、`src/content/topics/rl-gym/code-env-hacking.mdx`（`codehack-why-rl` 的追问一句）、`tests/e2e/code-env-hacking.spec.ts`（指向它的页面列表和测试名）、`README.md`（联动 key、现有的解法）

**Interfaces:**
- Consumes：Task 7 的 `RlExposureExplorer`（默认导出）和四个联动 key（`init`、`grad`、`half`、`end`）；Task 6 的页面和它「直觉」的最后一句；六个已有页面的标题（见「依赖已有页面的原文」）；`solutions/rl-basics/baseline_advantage.py` 的 `gradient(pi, rewards)`（`pytest.ini` 的 `pythonpath` 里已经有 `solutions/rl-basics`）。
- Produces：
  - 页面 `pretraining/mid-training-for-rl`：标题「面向推理和 RL 的 mid-training」，`order: 11`，6 道题 `rlready-why-base`（概念）、`rlready-octothinker`（概念）、`rlready-interplay`（概念）、`rlready-compare`（对比）、`rlready-side-effects`（开放）、`rlready-steps`（计算），没有手撕题；`related: [mid-training-annealing, policy-gradient, exploration-bandits, rl-reasoning-boundary]`（照前沿文件 D 节建议的 `related`；r1-style-rl、rlvr、code-env-hacking 只加句子，`related` 不改）。
  - `mid_training_for_rl.py`：区域外的 `K`、`CORRECT`、`FIGURE_EXPOSURES`、`FIGURE_LRS`、`FIGURE_STEPS`、`FIGURE_REFS`（和 Task 7 的 `EP_*` 一样）、`softmax`、`rewards(k, correct)`、`success(logits, rewards)`、`fmt_pct(p)`、`figure_readouts(exposure, lr, steps)`；区域里的 `initial_logits(exposure, k=K, correct=CORRECT)`、`expected_pg_step(logits, rewards, lr)`、`success_curve(exposure, lr, steps)`、`steps_to_threshold(initial_logit, lr, threshold=0.5, max_steps=10**6)`。守卫和 Task 7 对等：`initial_logits` 的接触度要有限（`epInitialLogits`），`expected_pg_step` 的 `lr` 要是有限的正数（`epStep`），`success_curve` 的 `steps` 要是非负整数（`epCurve`），不满足时抛 `ValueError`。没有后面的任务。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/pretraining/test_mid_training_for_rl.py`：

```python
import math

import numpy as np
import pytest

from baseline_advantage import gradient as rl_basics_gradient
from mid_training_for_rl import (
    CORRECT,
    FIGURE_EXPOSURES,
    FIGURE_LRS,
    FIGURE_REFS,
    FIGURE_STEPS,
    K,
    expected_pg_step,
    figure_readouts,
    fmt_pct,
    initial_logits,
    rewards,
    softmax,
    steps_to_threshold,
    success,
    success_curve,
)

# 浮点的比较：rel_tol=0，绝对误差 1e-12。z + η∇J − z 和 η∇J 只差一次加法的舍入（不到 1e-15），
# softmax 的求和顺序不同也只差几个 ulp
ATOL = 1e-12


def p0(x):
    """初始成功率 e^x / (e^x + K − 1)。"""
    return math.exp(x) / (math.exp(x) + K - 1)


def test_figure_constants_are_the_page_figure():
    assert (K, CORRECT) == (8, 0)
    assert FIGURE_EXPOSURES == (-8, -7, -6, -5, -4, -3, -2, -1, 0, 1)
    assert FIGURE_LRS == (0.25, 0.5, 1, 2, 4)
    assert FIGURE_STEPS == (20, 50, 100, 200, 400, 800)
    assert FIGURE_REFS == (-6, -4, -2, 0)


def test_the_exposure_is_the_initial_logit_of_the_correct_solution():
    assert rewards().tolist() == [1, 0, 0, 0, 0, 0, 0, 0]
    assert rewards(3, 2).tolist() == [0, 0, 1]  # k、correct
    assert initial_logits(-2).tolist() == [-2, 0, 0, 0, 0, 0, 0, 0]
    assert initial_logits(1.5, 4, 3).tolist() == [0, 0, 0, 1.5]  # k、correct
    # 加在 logit 上：softmax 以后是 e^x / (e^x + K − 1)，不是 e^x / K
    for x in FIGURE_EXPOSURES:
        assert math.isclose(success(initial_logits(x), rewards()), p0(x), rel_tol=0, abs_tol=ATOL)
    assert success(initial_logits(0), rewards()) == 0.125
    assert f"{100 * success(initial_logits(-2), rewards()):.1f}" == "1.9"
    assert softmax(np.zeros(4)).tolist() == [0.25] * 4
    # 先减去最大值：logit 很大也不溢出（1000 + ln 3 在 1000 附近只精确到约 1e−13）
    assert math.isclose(softmax(np.array([1000.0, 1000.0 + math.log(3)]))[1], 0.75, rel_tol=0, abs_tol=1e-12)
    # 和 rl-exposure.ts 的 epInitialLogits 一样：接触度是有限的数
    for x in (float("nan"), float("inf"), -float("inf")):
        with pytest.raises(ValueError, match="must be finite"):
            initial_logits(x)


def test_one_step_is_the_exact_expected_policy_gradient_and_matches_rl_basics():
    r = rewards()
    for z in (initial_logits(-2), initial_logits(1), np.array([0.3, -1, 2, 0, 0.5, -0.2, 1.1, 0])):
        pi = softmax(z)
        J = success(z, r)
        g = expected_pg_step(z, r, 1.0) - z
        np.testing.assert_allclose(g, pi * (r - J), rtol=0, atol=ATOL)
        # rl-basics 的 baseline_advantage.gradient：Σ π(a) R(a) ∇log π(a)
        np.testing.assert_allclose(g, rl_basics_gradient(pi, r), rtol=0, atol=ATOL)
        assert abs(g.sum()) < ATOL  # 各分量加起来是 0
        np.testing.assert_allclose(expected_pg_step(z, r, 2.0) - z, 2 * g, rtol=0, atol=ATOL)  # lr
    # rewards：两种解法都对时，两个的 logit 都往上推
    r2 = np.array([1.0, 1, 0, 0, 0, 0, 0, 0])
    g2 = expected_pg_step(np.zeros(8), r2, 1.0)
    assert g2[0] == g2[1] > 0 > g2[2]
    assert success(np.zeros(8), r2) == 0.25  # success 也按 rewards 算
    # 和 epStep 一样：学习率是有限的正数
    for lr in (0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match=f"lr = {lr} must be positive"):
            expected_pg_step(np.zeros(8), r, lr)


def test_a_solution_with_zero_probability_gets_no_gradient_and_is_never_learned():
    z = np.array([-np.inf, 0, 0, 0, 0, 0, 0, 0])
    assert success(z, rewards()) == 0
    w = z
    for _ in range(50):
        w = expected_pg_step(w, rewards(), 4.0)
    assert np.array_equal(w, z)
    assert success(w, rewards()) == 0  # 接触度不能是 −inf（initial_logits 报错），这里直接给 logits


def test_the_success_rate_rises_every_step_and_the_wrong_solutions_stay_tied():
    for x in (-8, -2, 1):
        c = success_curve(x, 1.0, 200)
        assert len(c) == 201
        assert math.isclose(c[0], p0(x), rel_tol=0, abs_tol=ATOL)
        assert np.all(np.diff(c) > 0)
    z = initial_logits(-3)
    for _ in range(30):
        z = expected_pg_step(z, rewards(), 1.0)
    assert np.all(z[1:] == z[1])
    assert success_curve(-2, 1.0, 0).tolist() == [success(initial_logits(-2), rewards())]
    # 和 epCurve 一样：步数是非负整数
    for steps in (-1, 2.5):
        with pytest.raises(ValueError, match=f"steps = {steps} must be a non-negative integer"):
            success_curve(-2, 1.0, steps)


def test_steps_to_half_fall_with_the_exposure_and_roughly_as_one_over_lr():
    assert [steps_to_threshold(x, 1.0) for x in FIGURE_EXPOSURES] == [18281, 6737, 2489, 924, 348, 134, 54, 23, 10, 4]
    assert [steps_to_threshold(-2, lr) for lr in FIGURE_LRS] == [210, 106, 54, 28, 15]
    # J₀ 很小时步数 ≈ (K − 1)/(K·η·J₀)：J₀ 小一个数量级，步数也大约多一个数量级
    assert math.isclose(steps_to_threshold(-8, 1.0) * p0(-8), 7 / 8, rel_tol=0, abs_tol=0.002)


def test_the_threshold_counts_when_reached_and_every_parameter_is_used():
    assert steps_to_threshold(0, 1.0, threshold=0.125) == 0  # 正好等于阈值也算到了
    assert steps_to_threshold(2, 1.0) == 0
    assert steps_to_threshold(-2, 1.0, threshold=0.9) == int(np.argmax(success_curve(-2, 1.0, 200) >= 0.9))
    assert steps_to_threshold(-2, 1.0, max_steps=54) == 54  # 正好在第 max_steps 步到达
    assert steps_to_threshold(-2, 1.0, max_steps=53) is None
    assert steps_to_threshold(0, 1.0, threshold=1.0, max_steps=100) is None


def test_the_numbers_of_the_calculation_question():
    # x = −2：J₀ = 1.9%，连续时间的近似是 52.1 步，迭代是 54 步
    j0 = p0(-2)
    approx = (K - 1) / K * (1 / j0 - 1 / (1 - j0) - 2 * math.log(j0 / (1 - j0)))
    assert (f"{100 * j0:.1f}", f"{approx:.1f}", steps_to_threshold(-2, 1.0)) == ("1.9", "52.1", 54)
    # x = −4：J₀ = 0.26%，348 步；每题采 8 条回答时一组里有对的概率只有 2.1%
    j4 = p0(-4)
    assert (f"{100 * j4:.2f}", steps_to_threshold(-4, 1.0)) == ("0.26", 348)
    assert f"{100 * (1 - (1 - j4) ** 8):.1f}" == "2.1"
    # x = 0：12.5%，10 步
    assert steps_to_threshold(0, 1.0) == 10


def test_percentages_and_the_readouts_of_the_figure():
    assert fmt_pct(0.000047920884) == "0.0048%"
    assert fmt_pct(0.0026096) == "0.26%"
    assert fmt_pct(0.018966913) == "1.9%"
    assert fmt_pct(0.125) == "12.5%"
    assert fmt_pct(0.9897) == "99.0%"
    assert fmt_pct(0.99973) == "99.97%"
    with pytest.raises(ValueError, match="probability 1.5"):
        fmt_pct(1.5)
    # 和 src/lib/rl-exposure.ts 的 epReadouts 一样：初值和每个滑块的两端
    assert figure_readouts(-2, 1, 100) == {"init": "1.9%", "half": "54", "end": "97.9%"}
    assert figure_readouts(-8, 1, 100) == {"init": "0.0048%", "half": "18281", "end": "0.0048%"}
    assert figure_readouts(1, 1, 100) == {"init": "28.0%", "half": "4", "end": "99.04%"}
    assert figure_readouts(-2, 0.25, 100) == {"init": "1.9%", "half": "210", "end": "3.9%"}
    assert figure_readouts(-2, 4, 100) == {"init": "1.9%", "half": "15", "end": "99.74%"}
    assert figure_readouts(-2, 1, 20) == {"init": "1.9%", "half": "54", "end": "3.2%"}
    assert figure_readouts(-2, 1, 800) == {"init": "1.9%", "half": "54", "end": "99.88%"}
    assert figure_readouts(-4, 1, 400) == {"init": "0.26%", "half": "348", "end": "98.2%"}
```

浮点的比较用 `rel_tol=0`、绝对误差 `1e-12`（理由写在 `ATOL` 的注释里）。每个参数都有一条断言用到：`initial_logits` 的 `k`、`correct`，`rewards` 的两个参数，`expected_pg_step` 的 `lr`，`steps_to_threshold` 的 `threshold` 和 `max_steps`（正好在第 `max_steps` 步到阈值时算到，少一步返回 `None`）。梯度和 rl-basics 的 `gradient` 在三组 logits 上对照（两组来自 `initial_logits`，一组是手写的）。页面上的数也锁住：图的读数（1.9%、54、97.9% 等，和 Task 7 的单元测试是同一组字符串），计算题的 52.1、54、0.26%、348、18281、2.1%，`rlready-compare` 的 12.5% 和 10 步。守卫的坏值钉在已有的测试里：接触度取 nan、±inf，`lr` 取 0、−1、nan、inf，`steps` 取 −1、2.5；概率是 0 的解法直接给 logits（`initial_logits` 不收 −inf）。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/pretraining/test_mid_training_for_rl.py`
Expected：`ModuleNotFoundError: No module named 'mid_training_for_rl'`，`1 error during collection`。

- [ ] **Step 3: 解法**

新建 `solutions/pretraining/mid_training_for_rl.py`：

```python
"""面向 RL 的 mid-training（NumPy）：K = 8 种解法的 softmax 策略，只有第 0 种是对的（reward 1，其余 0）。
mid-training 的接触度是正确解法的初始 logit，其余 logit 是 0。每一步按精确的期望策略梯度（不采样）做梯度上升，
记下成功率的曲线和第一次到某个成功率的步数。figure_readouts 与 mid-training-for-rl 页的图（src/lib/rl-exposure.ts）一样，是示意。"""

import math

import numpy as np

K = 8  # 解法的个数
CORRECT = 0  # 唯一对的那一种
FIGURE_EXPOSURES = tuple(range(-8, 2))  # 接触度的滑块，−8 到 1
FIGURE_LRS = (0.25, 0.5, 1, 2, 4)
FIGURE_STEPS = (20, 50, 100, 200, 400, 800)
FIGURE_REFS = (-6, -4, -2, 0)  # 灰色的参照曲线


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


def rewards(k=K, correct=CORRECT):
    r = np.zeros(k)
    r[correct] = 1.0
    return r


def success(logits, rewards):
    """成功率 J = Σ_a π(a) R(a)。"""
    return softmax(logits) @ rewards


# @region:main
def initial_logits(exposure, k=K, correct=CORRECT):
    # @step:1 底座：mid-training 只抬高正确解法的 logit（接触度），其余 logit 是 0
    if not math.isfinite(exposure):
        raise ValueError(f"exposure {exposure} must be finite")
    z = np.zeros(k)
    # ⚠️ 加在 logit 上：初始成功率是 e^x / (e^x + K − 1)，不是 e^x / K
    z[correct] = exposure  # @hl:init
    return z


def expected_pg_step(logits, rewards, lr):
    # @step:2 精确的期望策略梯度：∇J = Σ_a π(a) R(a) ∇log π(a)，softmax 的 score ∇log π(a) 是 one-hot 减 π
    if not (lr > 0 and math.isfinite(lr)):
        raise ValueError(f"lr = {lr} must be positive")
    pi = softmax(logits)
    score = np.eye(len(pi)) - pi  # 第 a 行是 ∇log π(a)
    # 💡 合起来是 π ⊙ (R − J)：概率是 0 的解法，梯度也是 0，永远学不到
    grad = (pi * rewards) @ score  # @hl:grad
    return logits + lr * grad


def success_curve(exposure, lr, steps):
    # @step:3 从底座出发迭代 steps 步，第 t 个数是第 t 步的成功率（第 0 个是初始成功率）
    if not (isinstance(steps, int) and steps >= 0):
        raise ValueError(f"steps = {steps} must be a non-negative integer")
    r = rewards()
    z = initial_logits(exposure)
    curve = [success(z, r)]
    for _ in range(steps):
        z = expected_pg_step(z, r, lr)
        curve.append(success(z, r))
    return np.array(curve)  # @hl:end


def steps_to_threshold(initial_logit, lr, threshold=0.5, max_steps=10**6):
    # @step:4 成功率第一次不低于 threshold 的步数；max_steps 步以内到不了时返回 None
    r = rewards()
    z = initial_logits(initial_logit)
    for t in range(max_steps + 1):
        if success(z, r) >= threshold:  # @hl:half
            return t
        z = expected_pg_step(z, r, lr)
    return None
# @endregion


def fmt_pct(p):
    """百分数：不到 1% 时两位有效数字，1% 到 99% 一位小数，不低于 99% 两位小数。"""
    if not 0 <= p <= 1:
        raise ValueError(f"probability {p} out of range")
    v = 100 * p
    if v < 1:
        return f"{v:#.2g}%"
    if v < 99:
        return f"{v:.1f}%"
    return f"{v:.2f}%"


def figure_readouts(exposure, lr, steps):
    """图里的读数（字符串）。"""
    curve = success_curve(exposure, lr, steps)
    half = steps_to_threshold(exposure, lr)
    if half is None:
        raise ValueError(f"exposure {exposure} with lr = {lr} does not reach 50%")
    return {"init": fmt_pct(curve[0]), "half": str(half), "end": fmt_pct(curve[steps])}
```

区域里最长的一行代码 75 列（`success_curve` 里 `raise` 的一行；`steps_to_threshold` 的 `def` 一行 74 列），最长的注释 70 列（`expected_pg_step` 里 💡 的那一行；汉字和 emoji 按两列算，行尾的 `# @hl` 标记和 `# @step` 那一行不算），1280 下代码框不横向滚动（Step 12 用 `pre-scroll.mjs` 核对）。区域外的 `FIGURE_*`、`softmax`、`rewards`、`success`、`fmt_pct`、`figure_readouts` 和 Task 7 的 `EP_*`、`epSoftmax`、`epRewards`、`epSuccess`、`epFmtPct`、`epReadouts` 一一对应，页面上不显示；区域里的代码用到的 `softmax`、`rewards`、`success`、`K`、`CORRECT`，页面「手撕」那一段写了它们是什么、在哪个文件里。三个守卫放在 `@step` 那一行下面、⚠️ / 💡 注释上面，注释仍然紧贴它解释的那一行。梯度照 score function 写成 `(pi * rewards) @ (np.eye(K) - pi)`，不直接写 $\pi \odot (R - J)$：两者相等是 💡 那一行说的，测试也拿它和 rl-basics 的 `gradient` 对照。求和不用 Python 内置的 `sum`（3.12 起它用补偿求和，和 TypeScript 的逐项相加差最后一位），都交给 NumPy。

- [ ] **Step 4: 跑测试，确认通过（两种 Python）**

Run: `npm run test:py -- solutions/pretraining/test_mid_training_for_rl.py`
Expected：`9 passed`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest solutions/pretraining/test_mid_training_for_rl.py`（在仓库根目录跑；没有这个 venv 就跳过，在报告里说）
Expected：`9 passed`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/pretraining/test_mid_training_for_rl.py -q -o addopts=`，看到失败后恢复（先 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`，再 `cp` 到 `.superpowers/sdd/11c-logs/bak/`，看完 `cp` 回来，再 `cmp`）：

1. `score = np.eye(len(pi)) - pi  # 第 a 行是 ∇log π(a)` 改成 `score = np.eye(len(pi))  # 第 a 行是 ∇log π(a)`（score 少了减去的 π，丢了 baseline，梯度成了 π ⊙ R）：`6 failed`
2. `grad = (pi * rewards) @ score  # @hl:grad` 改成 `grad = rewards @ score  # @hl:grad`（期望里没有乘概率，把 ∇log π 当成了 ∇π）：`6 failed`
3. `"init": fmt_pct(curve[0])` 改成 `"init": fmt_pct(np.exp(exposure) / K)`（接触度乘在 softmax 以后的均匀分布上，没有重新归一化）：`1 failed`
4. `if success(z, r) >= threshold:  # @hl:half` 改成 `if success(z, r) > threshold:  # @hl:half`（正好等于阈值不算到）：`1 failed`
5. `return logits + lr * grad` 改成 `return logits + grad`（学习率没乘上）：`3 failed`
6. `return logits + lr * grad` 改成 `return logits - lr * grad`（梯度下降；成功率永远到不了 50%，`steps_to_threshold` 每次走满 10⁶ 步，这一条要跑几分钟）：`6 failed`
7. `e = np.exp(z - z.max())` 改成 `e = np.exp(z)`（softmax 不先减最大值）：`1 failed`
8. `z[correct] = exposure  # @hl:init` 改成 `z[correct] = -exposure  # @hl:init`（接触度的符号反了）：`6 failed`
9. `for _ in range(steps):` 改成 `for _ in range(steps - 1):`（曲线少一步）：`2 failed`
10. `for t in range(max_steps + 1):` 改成 `for t in range(max_steps):`（第 max_steps 步到了也不算）：`1 failed`
11. `if v < 99:` 改成 `if v < 100:`（99% 以上也只留一位小数）：`1 failed`
12. `return f"{v:#.2g}%"` 改成 `return f"{v:#.3g}%"`（不到 1% 时多一位有效数字）：`1 failed`
13. `r[correct] = 1.0` 改成 `r[0] = 1.0`（`rewards` 不管 `correct`）：`1 failed`
14. `z = np.zeros(k)` 改成 `z = np.ones(k)`（其余的 logit 不是 0，接触度差了 1）：`6 failed`
15. `FIGURE_REFS = (-6, -4, -2, 0)` 改成 `FIGURE_REFS = (-6, -4, -2)`（参照曲线和图不一样）：`1 failed`
16. `    return None` 改成 `    return max_steps`（到不了时返回最后一步）：`1 failed`
17. `return softmax(logits) @ rewards` 改成 `return softmax(logits)[0]`（成功率不看 reward）：`1 failed`
18. `"half": str(half)` 改成 `"half": str(half + 1)`（读数多算一步）：`1 failed`
19. `"end": fmt_pct(curve[steps])` 改成 `"end": fmt_pct(curve[-2])`（终点的读数用了倒数第二步）：`1 failed`
20. `if not 0 <= p <= 1:` 改成 `if not 0 <= p:`（大于 1 的概率不报错）：`1 failed`

第 1 到 4 条是最容易写错的四处（丢了 baseline、把 $\nabla\log\pi$ 当成 $\nabla\pi$、接触度加在 softmax 以后、到阈值的比较写成严格大于），第 5、6 条是学习率和梯度的方向，第 7 条是 softmax 不减最大值，第 8、13、14 条是底座的 logits 和 reward，第 9、10 条是两个循环差一步，第 11、12 条是百分数的位数，第 15 条是图的常数，第 16 条是到不了阈值时的返回值，第 17 条是成功率不看 reward，第 18 到 20 条是读数和参数检查。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/mid-training-for-rl.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'pretraining/mid-training-for-rl/';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const TITLE = '「面向推理和 RL 的 mid-training」那一页';
const LINES = {
  init: 'z[correct] = exposure',
  grad: 'grad = (pi * rewards) @ score',
  half: 'if success(z, r) >= threshold:',
  end: 'return np.array(curve)',
} as const;
/** 每个 key 在图里挂了几个元素：init 是起点和一行读数；grad 是图例和主色的线；half 是虚线、到 50% 的点和一行读数；end 是终点和一行读数 */
const IN_FIG = { init: 2, grad: 2, half: 3, end: 2 } as const;
const S = { x: 'mid-training 接触度（正确解法的初始 logit）', l: '学习率 η', s: '步数（横轴画到第几步）' } as const;

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, k: keyof typeof S) => fig.getByRole('slider', { name: S[k], exact: true });
const reads = (fig: Locator) => Promise.all(['init', 'half', 'end'].map((k) => fig.locator(`[data-v="${k}"]`).textContent()));
/** 三个点的 (cx, cy)（到 50% 的点不在横轴以内时是 null），竖的细线的 x，50% 虚线的 y */
const geo = (fig: Locator) =>
  fig.locator('.epg svg').evaluate((svg) => {
    const dot = (k: string) => {
      const c = svg.querySelector(`circle.epg__dot--${k}`);
      return c ? [Number(c.getAttribute('cx')), Number(c.getAttribute('cy'))] : null;
    };
    const guide = svg.querySelector('line.epg__guide');
    return {
      init: dot('init'),
      half: dot('half'),
      end: dot('end'),
      guide: guide ? Number(guide.getAttribute('x1')) : null,
      dash: Number(svg.querySelector('.epg__half line.epg__dash')!.getAttribute('y1')),
    };
  });

test('exposure −2, η = 1 and 100 steps: 1.9% at the start, 54 steps to 50% and 97.9% at step 100, and each slider moves its own input', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.epg');
  const at = async (x: string, l: string, s: string) => {
    await expect(box).toHaveAttribute('data-x', x.replace('−', '-'));
    await expect(box).toHaveAttribute('data-lr', l);
    await expect(box).toHaveAttribute('data-steps', s);
    await expect(slider(fig, 'x')).toHaveAttribute('aria-valuetext', x);
    await expect(slider(fig, 'l')).toHaveAttribute('aria-valuetext', l);
    await expect(slider(fig, 's')).toHaveAttribute('aria-valuetext', s);
  };
  const halfRow = fig.locator('.epg__row[data-hl="half"]');
  await at('−2', '1', '100');
  expect(await reads(fig)).toEqual(['1.9%', '54', '97.9%']);
  await expect(halfRow).toHaveText('成功率到 50% 要 54 步');
  // 起点在左端、终点在右端；到 50% 的点和竖的细线在第 54 步，点在虚线上方（SVG 的 y 向下）
  let g = await geo(fig);
  expect(g.init![0]).toBe(34);
  expect(g.end![0]).toBe(330);
  expect(g.half![0]).toBe(193.84);
  expect(g.guide).toBe(193.84);
  expect(g.half![1]).toBeLessThanOrEqual(g.dash);
  expect(g.init![1]).toBeGreaterThan(g.dash);

  await slider(fig, 's').press('Home');
  await at('−2', '1', '20');
  // 20 步还没到 50%：读数照样给 54 步，说明在横轴以外，图上不画那个点和竖线
  expect(await reads(fig)).toEqual(['1.9%', '54', '3.2%']);
  await expect(halfRow).toHaveText('成功率到 50% 要 54 步，在横轴以外');
  g = await geo(fig);
  expect(g.half).toBeNull();
  expect(g.guide).toBeNull();
  await slider(fig, 's').press('End');
  await at('−2', '1', '800');
  expect(await reads(fig)).toEqual(['1.9%', '54', '99.88%']);
  for (let i = 0; i < 3; i++) await slider(fig, 's').press('ArrowLeft');
  await at('−2', '1', '100');

  await slider(fig, 'l').press('Home');
  await at('−2', '0.25', '100');
  expect(await reads(fig)).toEqual(['1.9%', '210', '3.9%']);
  await expect(halfRow).toHaveText('成功率到 50% 要 210 步，在横轴以外');
  await slider(fig, 'l').press('End');
  await at('−2', '4', '100');
  expect(await reads(fig)).toEqual(['1.9%', '15', '99.74%']);
  for (let i = 0; i < 2; i++) await slider(fig, 'l').press('ArrowLeft');
  await at('−2', '1', '100');

  await slider(fig, 'x').press('Home');
  await at('−8', '1', '100');
  // 初始概率小两个数量级多，100 步里几乎不动
  expect(await reads(fig)).toEqual(['0.0048%', '18281', '0.0048%']);
  await slider(fig, 'x').press('End');
  await at('1', '1', '100');
  expect(await reads(fig)).toEqual(['28.0%', '4', '99.04%']);
  for (let i = 0; i < 5; i++) await slider(fig, 'x').press('ArrowLeft');
  for (let i = 0; i < 2; i++) await slider(fig, 's').press('ArrowRight');
  await at('−4', '1', '400');
  expect(await reads(fig)).toEqual(['0.26%', '348', '98.2%']);
  expect(errors).toEqual([]);
});

test('each linked line lights its marks and readout, and pointing at the figure lights the line', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  for (const key of ['init', 'grad', 'half', 'end'] as const) {
    const fig = await open(page);
    const line = page.locator(`${CODE} .ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(IN_FIG[key] + 1);
    await expect(fig.locator('[data-hl-on]'), key).toHaveCount(IN_FIG[key]);
  }
  const fig = await open(page);
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  // 主色的线的外框中心不一定在线上：取第 30 步的点（路径的第 31 个点），离 50% 的虚线也远
  const hit = fig.locator('.epg__curve .epg__hit');
  await hit.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  const xy = (await hit.getAttribute('d'))!.split(' ')[30].slice(1).split(',').map(Number);
  const onCurve = await hit.evaluate((el, [x, y]) => {
    const m = (el as SVGGraphicsElement).getScreenCTM()!;
    return { x: m.a * x + m.c * y + m.e, y: m.b * x + m.d * y + m.f };
  }, xy);
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.parentElement?.getAttribute('class'), onCurve)).toBe('epg__curve');
  if (mobile) await page.touchscreen.tap(onCurve.x, onCurve.y);
  else await page.mouse.move(onCurve.x, onCurve.y);
  await expect(lit).toContainText(LINES.grad);
  await expect(page.locator('[data-hl-on]')).toHaveCount(IN_FIG.grad + 1);
  await point(fig.locator('.epg__half .epg__hitbox'), mobile);
  await expect(lit).toContainText(LINES.half);
  await expect(page.locator('[data-hl-on]')).toHaveCount(IN_FIG.half + 1);
  await point(fig.locator('circle.epg__dot--init'), mobile);
  await expect(lit).toContainText(LINES.init);
  await point(fig.locator('.epg__row[data-hl="end"]'), mobile);
  await expect(lit).toContainText(LINES.end);
  // 灰色的参照曲线、它的图例和竖的细线不接指针
  for (const sel of ['.epg__refs path.epg__ref', 'line.epg__ref', 'line.epg__guide'])
    expect(await fig.locator(sel).first().evaluate((el) => getComputedStyle(el).pointerEvents), sel).toBe('none');
  // 到 50% 的点在横轴以外时不画，half 只剩虚线和读数
  await slider(fig, 'x').press('Home');
  await expect(fig.locator('.epg')).toHaveAttribute('data-x', '-8');
  const line = page.locator(`${CODE} .ac__ln[data-hl="half"]`);
  await line.scrollIntoViewIfNeeded();
  await point(line.locator('span').first(), mobile);
  await expect(fig.locator('[data-hl-on]')).toHaveCount(IN_FIG.half - 1);
});

test('the code has the base, the expected gradient, the curve and the steps to a threshold, and the page has six questions without a 手撕', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/pretraining/mid_training_for_rl.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def initial_logits(exposure, k=K, correct=CORRECT):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(5); // 4 个 @step，加上第 1 步之前 initial_logits 的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(4);
  await expect(code).toContainText('def steps_to_threshold(initial_logit, lr, threshold=0.5, max_steps=10**6):');
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  for (const [type, n] of [['概念', 3], ['计算', 1], ['对比', 1], ['开放', 1], ['手撕', 0]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-qid="rlready-compare"]')).toContainText('对照本页「图示」一节，');
  await expect(page.locator('#interview .qi[data-qid="rlready-compare"]')).toContainText('在图上看。');
  // 整句核对：几个标题在正文和面试题里各出现不止一次，只查标题抓不住「直觉」里少了哪一句；正文的指针只在 .prose 里找
  const prose = page.locator('.prose');
  for (const t of [
    '2503.01307 把差别归到底座里有没有验证、回溯这类认知行为，见「R1 式 RL：推理模型是怎么训出来的」那一页。',
    '随机分配的奖励也只在 Qwen 上有效，见「RLVR：可验证奖励的 RL」那一页。',
    '实际训练时也几乎采不到，见「策略梯度定理与 REINFORCE」那一页。',
    '探索也从底座的分布出发，见「探索与多臂老虎机：ε-greedy、UCB 与 Thompson sampling」那一页。',
    'RL 能不能做出底座做不出的题，见「RL 能否扩展推理能力：pass@k 之争」那一页。',
    '退火和换数据的做法见「Mid-training 与退火：最后阶段喂什么数据」那一页。',
    'RL 阶段按难度挑题，见「难度筛选与课程：通过率、零优势组与 rollout 分配」那一页。',
    '这一项和「baseline、优势与方差缩减」那一页的',
  ])
    await expect(prose).toContainText(t);
  await expect(page.locator('#interview .qi[data-qid="rlready-side-effects"]')).toContainText('细节见「代码环境里的 reward hacking：改测试、写死输出与防御」那一页。');
});

test('the chosen curve and its dots take the accent, the references the muted colour, and the hit strokes stay transparent when lit, in dark mode and again in light mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  const fig = await open(page);
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'strokeWidth' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const accent = await tokenColor(page, '--accent');
  const muted = await tokenColor(page, '--viz-muted');
  expect(await style(fig.locator('.epg__curve .epg__line'), 'stroke')).toBe(accent);
  expect(await style(fig.locator('.epg__key .epg__line'), 'stroke')).toBe(accent);
  for (const k of ['init', 'half', 'end']) expect(await style(fig.locator(`circle.epg__dot--${k}`), 'fill'), k).toBe(accent);
  expect(await style(fig.locator('.epg__refs path.epg__ref').first(), 'stroke')).toBe(muted);
  expect(await style(fig.locator('line.epg__ref'), 'stroke')).toBe(muted);
  expect(await style(fig.locator('.epg__half line.epg__dash'), 'stroke')).toBe(await tokenColor(page, '--text'));
  expect(await style(fig.locator('[data-v="half"]'), 'color')).toBe(accent);
  // 全局的高亮规则给图元描边；透明的粗线和窄条点亮时也不能被描出来
  for (const [g, sel] of [['.epg__curve', '.epg__hit'], ['.epg__half', '.epg__hitbox']] as const) {
    await fig.locator(g).evaluate((el) => el.setAttribute('data-hl-on', ''));
    expect(await style(fig.locator(`${g} ${sel}`), 'stroke'), g).toMatch(/^(rgba\(0, 0, 0, 0\)|none)$/);
    expect(await style(fig.locator(`${g} ${sel}`), 'fill'), g).toMatch(/^(rgba\(0, 0, 0, 0\)|none)$/);
  }
  expect(await style(fig.locator('.epg__curve .epg__line'), 'strokeWidth')).toBe('3px');
  // 主题在加载时定，所以重新打开页面再查一遍浅色
  await page.emulateMedia({ colorScheme: 'light' });
  const light = await open(page);
  expect(await style(light.locator('.epg__curve .epg__line'), 'stroke')).toBe(await tokenColor(page, '--accent'));
  expect(await style(light.locator('.epg__refs path.epg__ref').first(), 'stroke')).toBe(await tokenColor(page, '--viz-muted'));
  expect(await style(light.locator('.epg__half line.epg__dash'), 'stroke')).toBe(await tokenColor(page, '--text'));
  expect(await tokenColor(page, '--accent')).not.toBe(accent);
});

/** 出了画板的字、压在一起的图例，和出了坐标区的点 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.epg svg').evaluate((svg: SVGSVGElement) => {
    const vb = svg.viewBox.baseVal;
    const out: string[] = [];
    // 左右各留 1.5 个单位；上下留 0.5：getBBox 的高度含字体的上下留白，比字形本身高，各平台的字体也不一样
    for (const t of [...svg.querySelectorAll<SVGTextElement>('text')]) {
      const b = t.getBBox();
      if (b.x < vb.x + 1.5 || b.y < vb.y + 0.5 || b.x + b.width > vb.x + vb.width - 1.5 || b.y + b.height > vb.y + vb.height - 0.5) out.push(`画板：${t.textContent}`);
    }
    const names = [...svg.querySelectorAll<SVGTextElement>('text.epg__name')].map((t) => [t.textContent, t.getBBox()] as const);
    for (const [i, [na, a]] of names.entries())
      for (const [nb, b] of names.slice(i + 1))
        if (a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height) out.push(`图例：${na} 压住 ${nb}`);
    for (const c of [...svg.querySelectorAll<SVGCircleElement>('circle.epg__dot')]) {
      const x = Number(c.getAttribute('cx'));
      const y = Number(c.getAttribute('cy'));
      if (x < 34 || x > 330 || y < 26 || y > 176) out.push(`点：${c.getAttribute('class')} 在 (${x}, ${y})`);
    }
    return out;
  });
}

test('the figure fits, and the labels and dots stay on the board at the corners of the sliders', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  const box = fig.locator('.epg');
  for (const xk of ['Home', 'End'] as const) {
    await slider(fig, 'x').press(xk);
    for (const lk of ['Home', 'End'] as const) {
      await slider(fig, 'l').press(lk);
      for (const sk of ['Home', 'End'] as const) {
        await slider(fig, 's').press(sk);
        await expect(box).toHaveAttribute('data-steps', sk === 'Home' ? '20' : '800');
        await expect(box).toHaveAttribute('data-lr', lk === 'Home' ? '0.25' : '4');
        expect(await stray(fig), `${xk} ${lk} ${sk}`).toEqual([]);
      }
    }
  }
  await expectFiguresFit(page);
});

test('seven pages point here, four list it as related both ways, and it is the eleventh page of the module', async ({ page }) => {
  test.slow();
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['mid-training-annealing', 'policy-gradient', 'exploration-bandits', 'rl-reasoning-boundary']);
  // 正文里的指针在 .prose 里找，答案里的在那道题里找
  for (const [p, where, text] of [
    ['pretraining/mid-training-annealing/', '.prose', `推理和 RL（强化学习）之前的 mid-training 该放什么数据，见${TITLE}。`],
    ['rl-basics/policy-gradient/', '.prose', `底座几乎不生成的回答也几乎分不到梯度，见${TITLE}。`],
    ['rl-basics/exploration-bandits/', '#interview .qi[data-qid="bandit-llm"]', `先把这类路径的概率抬起来，见${TITLE}。`],
    ['reasoning/rl-reasoning-boundary/', '#interview .qi[data-qid="passk-expand"]', `RL 才有可挪的概率，见${TITLE}。`],
    ['reasoning/r1-style-rl/', '#interview .qi[data-qid="r1-aha"]', `怎样把 Llama 这类底座补上来，见${TITLE}。`],
    ['alignment-rl/rlvr/', '#interview .qi[data-qid="rlvr-grpo-why"]', `能改变什么，见${TITLE}。`],
    ['rl-gym/code-env-hacking/', '#interview .qi[data-qid="codehack-why-rl"]', `mid-training 里放进去的东西怎样影响之后的 RL，见${TITLE}。`],
  ] as const) {
    await page.goto(p);
    await expect(page.locator(where), p).toContainText(text);
  }
  for (const p of ['pretraining/mid-training-annealing/', 'rl-basics/policy-gradient/', 'rl-basics/exploration-bandits/', 'reasoning/rl-reasoning-boundary/']) {
    await page.goto(p);
    await expect(page.locator('#related a[href$="pretraining/mid-training-for-rl/"]'), p).toHaveCount(1);
  }
  await page.goto('pretraining/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(9, 11)).toEqual(['mid-training-annealing', 'mid-training-for-rl']);
  await expect(page.locator('article[data-topic="mid-training-for-rl"]')).toContainText('6 道面试题 · 含手撕');
});
```

`[data-hl-on]` 的个数按 Task 7 的结构数：`init` 是起点和一行读数（2 个），`grad` 是图例和主色的线（2 个），`half` 是虚线、到 50% 的点和一行读数（3 个；点不在横轴以内时不画，只有 2 个），`end` 是终点和一行读数（2 个）；从代码一行点亮时页面上再多代码那一行。主色的线的外框中心不一定在线上，所以取路径上第 30 步的点，换成屏幕坐标以后指过去，先用 `elementFromPoint` 确认那里接指针的是主色的线。三个滑块各查初值和两端的 `aria-valuetext` 和读数（接触度的负号是 U+2212，`data-x` 里是普通的减号）。正文里的指针在 `.prose` 里找，答案里的在那道题里找（`.article` 也包含面试题，正文少了一句也查不出来）。配色那条在暗色和亮色下各打开一次页面（主题在加载时定）。

- [ ] **Step 7: 跑 E2E，确认失败**

这一步在写页面、改别的页面之前跑。

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/mid-training-for-rl.spec.ts`
Expected：`109 page(s) built`；`12 failed`（页面还不存在）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/pretraining/mid-training-for-rl.mdx`：

```markdown
---
title: 面向推理和 RL 的 mid-training
module: pretraining
order: 11
summary: 同一套 RL 配方在不同底座上效果差很多。策略梯度只在策略已经有概率的地方挪概率，底座几乎不生成的解法采不到、也学不到；本页的玩具里，正确解法的初始概率小一个数量级，期望的策略梯度把成功率推到一半要的步数也大约多一个数量级。所以 mid-training（预训练主体和后训练之间的一段）先让底座见过数学网页、问答格式和长 CoT 这类数据，是在扩大 RL 能挪动的范围。OctoThinker 在 Llama 上固定 RL、只换 mid-training 的数据做了消融；合成任务上的受控实验说明，RL 只在预训练留有余地、数据落在能力边缘时才扩展能力；推理数据放进预训练的好处，后面的 SFT 补不回来。代价是回答变长、RL 不稳定，混进数据里的作弊轨迹会在 RL 里冒出来
keyPoints:
  - '策略梯度 $\nabla J = \sum_y \pi(y) R(y) \nabla \log \pi(y)$，softmax 时对 logits 是 $\pi \odot (R - J)$，每个解法分到的梯度带着它自己的概率。底座几乎不生成的解法，期望的梯度也几乎是 0；采样时一组回答全错，GRPO 的优势全是 0，这道题什么也学不到'
  - '本页的玩具（$K = 8$ 种解法、只有一种对）：初始成功率 $J_0$ 很小时，期望的策略梯度把成功率推到 50% 约要 $(K-1)/(K\eta J_0)$ 步。$J_0$ 从 1.9% 降到 0.26%，步数从 54 涨到 348（$\eta = 1$，示意）。mid-training 抬高的就是 $J_0$'
  - 'OctoThinker（2506.20512）在 `Llama-3.2-3B` 上固定 RL 的配方、只换 mid-training 的数据：MegaMath-Web-Pro 让 RL 明显变好，FineMath-4plus 只好一点；长 CoT 让 RL 更强也更不稳定；mid-training 从 20B 加到 100B token，底座的评测看不出差别，RL 之后仍在变好。先用恒定的学习率训 200B token、再分三支把学习率降下来以后，3B 的 Long 分支经过 RL 在 `MATH-500` 上 65.2，`Qwen2.5-3B` 是 66.4（图 1）'
  - '2512.07783 在合成的推理任务上（100M 的模型）发现，RL 只在底座的 pass@128 还不为 0 的「能力边缘」上提高 pass@128；预训练里一种情境只占 0.1% 时 RL 迁移不过去，占 1% 就能迁移；固定算力下 mid-training 加 RL 比只做 RL 好。Front-Loading Reasoning（2510.03264）在 8B、1T token 上发现，推理数据放进预训练的好处，后面的 SFT 用再多的数据也补不回来'
  - '副作用：长 CoT 让回答变长、RL 不稳定（OctoThinker 靠完整的提示模板和逐步放长的长度上限稳住）；蒸馏数据里约 1% 的作弊轨迹就会在之后的 RL 里冒出来（2603.07084）；底座不再「纯」，RL 之后的行为可能是 mid-training 带进来的'
stats:
  - { value: "65.2 vs 66.4", label: "OctoThinker 的 3B Long 分支和 Qwen2.5-3B 经过 RL 以后在 MATH-500 上的分数，RL 之前是 25.8 和 38.2；原始的 Llama-3.2-3B 经过 RL 只有 10.0（2506.20512 图 1）" }
  - { value: "0.1% → 1%", label: "2512.07783 的合成任务上，预训练里一种情境的数据只占 0.1% 时 RL 迁移不到这种情境，占 1% 时连 20 步运算的最难的题也能泛化（§4，100M 的模型）" }
  - { value: "54 → 348", label: "本页的玩具里，正确解法的初始概率从 1.9% 降到 0.26%，精确的期望策略梯度把成功率推到 50% 要的步数（η = 1，示意）" }
questions:
  - id: rlready-why-base
    type: 概念
    q: 同一套 RL 配方，为什么在 Qwen 上效果好、在 Llama 上不明显？从策略梯度看，底座的什么性质决定了 RL 能学到什么？
    a: |
      **现象。** 2503.01307 在 Countdown 上用同样的 PPO 训两个 3B 的底座，Qwen 远好于 Llama，见「R1 式 RL：推理模型是怎么训出来的」那一页的 `r1-aha`。随机分配的奖励在 `Qwen2.5-Math` 上也能涨分、在 Llama3 和 OLMo2 上往往不行，见「RLVR：可验证奖励的 RL」那一页的 `rlvr-grpo-why`。OctoThinker（2506.20512）就是从「两个家族在推理 RL 上表现不同」出发的。

      **策略梯度只在有概率的地方挪。** 把一道题的回答简化成 $K$ 种解法，$\pi = \mathrm{softmax}(z)$，对的解法 $y^{*}$ 的 reward 是 1、其余是 0，成功率 $J = \pi(y^{*})$。期望的梯度是

      $$
      \begin{aligned}
      \nabla_z J &= \sum_y \pi(y) R(y)\, \nabla_z \log \pi(y) \\
      &= \pi \odot (R - J)
      \end{aligned}
      $$

      $y^{*}$ 的 logit 每步涨 $\eta J(1 - J)$，涨得快慢正比于它现在的概率。底座几乎不生成它时，期望的梯度也几乎是 0；概率严格是 0 的解法，梯度永远是 0。

      **采样让它更难。** 实际训练用的不是期望的梯度，是每道题采的一组回答。GRPO 的一组 $G$ 条全错时，优势全是 0，这道题这一步什么也学不到；一组里有对的回答的概率是 $1 - (1 - J)^G \approx GJ$，$J = 0.26\%$、$G = 8$ 时只有约 2.1%。

      **所以底座决定 RL 能挪动的范围。** 探索从底座的分布出发，见「探索与多臂老虎机：ε-greedy、UCB 与 Thompson sampling」那一页。RL 能不能解出底座解不出的题，见「RL 能否扩展推理能力：pass@k 之争」那一页。不同家族的差别，一个解释是预训练和 mid-training 里放了多少数学、问答格式和带反思的推理文本。2503.20783 让 `Llama-3.2-3B` 先在数学数据上继续预训练，之后的 RL 明显变强（§3.4）。

      **追问：RL 训练里冒出来的「wait」是 RL 学会的吗？** 2026 年的 2610.30882（9 位作者，只看了摘要）：摘要说，zero-RL 几乎从不发明「wait」这个词，底座里没有它时，RL 让 `MATH-500` 的准确率明显上升，「wait」仍然几乎不出现。它是随数据进来的，在 OLMo-3 里来自 mid-training，在多数底座里来自推理轨迹的微调；底座本来就用它时，两种公开的 RL-Zero 配方（OLMo-3、MiMo）会让它大量增加，不带 KL 的 GRPO 不会。按摘要的说法，只看这个词的频率，说明不了推理是 RL 带来的。
  - id: rlready-octothinker
    type: 概念
    q: OctoThinker 在 mid-training 里做了哪些消融？结论是什么？Stable-then-Decay 是怎样的两段？
    a: |
      **设置。** 2506.20512 用 `Llama-3.2-3B-Base`，mid-training 固定 20B token、余弦学习率（不预热，峰值 $3\times10^{-5}$，降到十分之一），之后接同一套 RL：verl 里的 GRPO，`MATH8K` 的题，每题 16 条回答，学习率 $10^{-6}$，KL 系数 0（§2.1、§3.1）。只换 mid-training 的数据，比较底座的少样本评测和 RL 之后的零样本评测（`GSM8K`、`MATH-500`、`OlympiadBench`、`AMC23`）。论文里这些结论都只有曲线，没有数值表，也没有报告重复的种子。

      - **数学网页的质量。** 各训 20B token：MegaMath-Web-Pro 和 MegaMath-Web-Pro-Max 让 RL 明显变好，FineMath-4plus 只带来一点提升，RL 时回答长度还会一路涨到 4096 的上限（§3.2）。底座的评测上三者都有提升，差别不大，摘要说 FineMath-4plus「做不到」说重了。2503.20783 用另一套 RL 看到在 FineMath 上继续预训练的 Llama 也明显变强（§3.4），不要说 FineMath 对 RL 没用。
      - **问答格式的数据。** 网页和问答按 9:1 混合以后，短 CoT 的问答对 RL 没有帮助，长 CoT 明显提高 RL 的结果，但 RL 不稳定，会突然掉分、回答长度急剧上升（§3.3）。再加一点指令数据（指令、网页、问答按 1:89:10），短 CoT 在 200 步以后开始领先；长 CoT 的不稳定没有因此消失，稳住它的是更完整的提示模板和分段放长的长度上限（2048、4096、8192 个 token，§3.4）。
      - **mid-training 的规模。** 从同一次 100B token 的训练里取 20B、70B、100B 的 checkpoint。底座的评测上 70B 和 100B 差不多，RL 之后从 20B 到 70B、从 70B 到 100B 都在变好（§3.5）。底座的分数看不出的差别，RL 之后才显出来。

      **Stable-then-Decay。** 先用恒定的学习率训 200B token（50000 步、每批 512 条、长 8192，配比里 72.5% 是 MegaMath-Web-Pro-Max），再分三支、各训约 20B token，学习率按余弦降到十分之一，三支是长推理（Long）、短推理（Short）和两者混合（Hybrid），每支 30% 是问答数据（§4.1、§4.2，表 2 到 5）。这和 WSD 的「先恒定，最后退火（把学习率从峰值降下来）、换数据」是同一个结构，见「Mid-training 与退火：最后阶段喂什么数据」那一页。三个分支的底座比原来的 Llama 高 10% 到 20%（§4.3）。RL 以后，Long 分支的 3B 在 `MATH-500` 上 65.2，`Qwen2.5-3B` 是 66.4（图 1，这是论文里唯一的 RL 之后的数），Hybrid 和 Short 稍差。所以「追平 Qwen」只在 3B、Long 分支上成立；1B 没有和 Qwen 比，8B 只做了 mid-training、没有做 RL（§4、§5）。

      **追问：mid-training 能不能直接用 RL 来做？** 2509.24375 在 14B 的推理模型（`R1-Distill-14B`、`Qwen3-14B`）上，用 4051 道 `Omni-MATH` 的题做「强化 mid-training」，在预训练式的文本上做 RL，加上限制多余推理步数的动态 token 预算、由易到难的自适应采样，以及 RL 和下一个 token 预测一起训（§4）。摘要说语言建模上最多提高 64.91%、推理长度只有 21%，后训练以后数学上最多提高 18.76%。这两个都是相对的提升，前一个是 `Omni-MATH` 上下一个 token 的预测准确率（35.85 到 59.12，§5.2），后一个是 GRPO 之后的数学准确率（54.17 到 64.33，§5.3），数据量也远小于一般的 mid-training。2605.08472 先按波利亚的解题方法给 `GSM8K` 训练集的每道题生成几种不同的正确解法，用它们微调 3B 的指令模型，再做 RL，pass@64 的平均从直接 RL 的 44.21% 升到 48% 左右（48.09% 和 47.62%，§5.2）。它的定理 4.1 算了一步策略梯度：只有概率 $\varepsilon$ 的一种解法，概率只涨约 $\eta A\varepsilon^2$（$A$ 是优势），$N$ 种解法各占 $1/N$ 时每种涨约 $\eta A \frac1N(1 - \frac1N)$，和本页玩具里「概率小、涨得慢」是同一件事。2026 年的 2606.17024（5 位作者，只看了摘要）：摘要说，它在大量人写的问答数据上做 RL 式的 mid-training，参考答案不给策略看，只用来给每道题写评分细则，由 LLM 裁判给采到的推理过程打分；比 SFT、稀疏奖励的 GRPO 和自蒸馏更能为 RL 做准备，之后的稀疏奖励 RL 也从它开始得更好。

      **追问：mid-training 的数据能不能按 RL 的失败去找？** 同年的 2610.25836（2 位作者，只看了摘要）：摘要说，它从 RL 失败的回答里找出 n-gram，用它们去预训练语料里检索文本，在 RL 之前拿这些文本继续预训练底座。检索出来的语料只有 3500 万 token，比一般的 mid-training 小三到四个数量级；在 OLMo2 和 Qwen3 上，11 种设置里有 10 种好过用同样多的随机预训练文本继续预训练，放在 mid-training 之前时 `GSM8K` 上高 2.0 分。为 `OLMo2-1B` 的失败检索的文本，也让 `Qwen3-4B` 在混合任务上高 1.9 分。
  - id: rlready-interplay
    type: 概念
    q: 2512.07783 怎样在受控的合成任务上分开预训练、mid-training 和 RL 的作用？RL 什么时候真的扩展了能力？
    a: |
      **设置。** 任务是带显式运算步骤的合成数学题（基于 `GSM-Infinite`），难度用运算的个数 op 衡量，情境是几种模板（动物和动物园、老师和学校等）。100M 参数的 Qwen2.5 式模型，在 op 为 2 到 10 的题上预训练 10B token；整个语料 30B token，预训练、mid-training 和后训练用不相交的部分。推理步骤和答案都对才算对，pass@k 都按这个严格的标准算，pass@128 当作能力的度量（§2）。

      - **RL 要有余地，数据要落在能力边缘。** 分布内的题（op 2 到 10）上，不管 RL 的数据多难，pass@1 涨、pass@128 不涨。op 11 到 14 是底座的 pass@128 还不为 0 的「能力边缘」，在这里做 RL，分布外的题（op 11 到 14 和 15 到 20）的 pass@128 才提高，图 1 的说明写最多高 42%（§3）。这和本页「图示」一节的玩具一致，成功率还不是 0 的地方，RL 才挪得动。
      - **情境的泛化要预训练里有一点接触。** 预训练里不放某种情境、或者只放 0.1%，RL 之后迁移不到这种情境；放 1% 就能迁移，连 op = 20 的最难的题也能泛化（§4，图 1 的说明写最多高 60% 的 pass@128）。需要的是「最少但足够」的接触，不是大量的数据。
      - **固定算力时 mid-training 更划算。** 把 RL 的算力换算成等价的 token 数（式 1），在同样的预算下比较。mid-training 加 RL 比只做 RL 在最难的题（op 15 到 20）上高 10.8%（图 1 的说明，没有说是哪个指标）；op 11 到 14 上，mid-training 加少量 RL 的 pass@1 最好，往 RL 多分算力则在最难的题上更好（§5）。附录 A.10 有一个限定：预算到 8.4B token 当量以上时，最难的题上 pass@128 最高的是只做 RL。
      - **过程奖励减少钻空子。** 结果奖励和过程验证按 $\alpha R_{\text{out}} + (1 - \alpha) R_{\text{pv}}$ 混合（式 3），op 15 到 20 上 pass@1 高 4% 到 5%；这里的「钻空子」指步骤错了、答案碰巧对（§6）。

      **局限。** 只有一种模型大小（100M），任务是合成的、每一步都能核对，结论能不能搬到真实的 LLM 上要另外验证。

      **追问：RL 能不能把底座里几乎没有的东西找出来？** 2026 年的 2607.16097（7 位作者，只看了摘要）：摘要说，它用国际象棋做全流程的受控实验，在人类棋谱上预训练 5M 到 1B 的模型，在合成的推理过程上 SFT，再在可验证的棋题上做 RL。同样的 RL 算力下，RL 之后的表现能由预训练 loss 预测，RL 奖励曲线的斜率随预训练的 token 数近似线性地上升；RL 不只是把 SFT 的策略变尖，简单的题上它放大 SFT 本来就偏好的走法，难的题上它会找出 SFT 时几乎没有概率的正确走法。在数学文本上训的 1B 模型上，同样是预训练越久的 checkpoint，RL 之后越好、涨得越快。「几乎没有」不等于 0，这和本页的玩具不矛盾，只是要的步数多。
  - id: rlready-compare
    type: 对比
    q: 对照本页「图示」一节，推理数据放在预训练、mid-training 和 SFT 三个阶段，效果有什么不同？
    a: |
      - **放进预训练。** Front-Loading Reasoning（2510.03264）用 8B 的混合架构（Mamba-2、attention 和 FFN）从头训 1T token，其中 20% 是不同的推理数据（§2.1、§2.3）。经过同样的 SFT 和 RL 以后，预训练里放了推理数据的最好的模型比没放的平均高约 18.7 分（表 3 是 37.92 和 56.66，正文写 18.57%）。没放的模型把 SFT 的数据加倍，平均从 26.62 升到 34.01，仍不如放了推理数据、只做一份 SFT 的 37.33（§5、表 4）。摘要的另两个数是预训练最受益于推理模式的多样性（11%）、SFT 对质量更敏感（15%），论文没有说是哪两个数比出来的。高质量但窄的推理数据在预训练时看不出好处，SFT 之后才显出来（50.95 对 46.70，表 4）；把多样但质量参差的 SFT 数据加倍，平均几乎不变，数学从 28.38 降到 23.46（表 6）。
      - **放进 mid-training。** OctoThinker 在训好的 Llama 上补 20B 到 100B token 的数学网页和问答数据，RL 之后明显变好；2512.07783 的合成任务上，固定算力时 mid-training 加 RL 比只做 RL 好。EvoLM（2506.16029 v2）从头训了 100 多个 1B 和 4B 的模型，认为在数学数据上继续预训练是连起预训练和后训练的关键一步，同时要回放一部分通用数据防止遗忘（摘要、§3.2）。
      - **放进 SFT。** 数据量小、见效快，R1 式的冷启动就是这一种，见「R1 式 RL：推理模型是怎么训出来的」那一页。Front-Loading Reasoning 的结论是它补不回预训练缺的东西，数据加多了还可能冲掉早期注入的好处（摘要）。
      - **在图上看。** 图里只有一个旋钮：正确解法的初始 logit。三个阶段在图里的作用都是把它往上抬，图分不出它们，分得出的是后面的 RL 要走几步。$\eta = 1$ 时初始 logit 从 −4 拖到 −2，初始成功率从 0.26% 升到 1.9%，到 50% 的步数从 348 降到 54；拖到 0 时是 12.5% 和 10 步。真实模型里三个阶段的差别在于数据有多少、有多广，以及后面的阶段会不会把它冲掉，这些图里都没有。

      **追问：推理数据前置在小模型、可公开授权的数据上也成立吗？** 2026 年的 2612.10296（8 位作者，只看了摘要）：摘要说，它在 1.7B、300B token 上用固定的配方比较四种预训练数据，其中两种可公开授权。前置推理数据以后，Tulu3 的 SFT 和 DPO 之后推理和指令遵循的分数在每种数据上都更好；再用同样 30K 条 OpenThoughts3 做推理 SFT，前置过的模型继续大幅提高，没有前置的模型结果差得多。可公开授权的混合在通用语言理解上仍有差距。这里的后训练是 SFT 和 DPO，没有 RL。
  - id: rlready-side-effects
    type: 开放
    q: 往 mid-training 里加推理数据有哪些副作用？怎样发现和处理？
    a: |
      - **回答变长、RL 不稳定。** OctoThinker 里加了长 CoT 的模型，RL 时回答长度急剧上升、准确率突然下掉；FineMath-4plus 训出的模型回答一路涨到 4096 的上限（§3.2、§3.3）。处理办法是把提示模板写完整、把长度上限分几段放开（§3.4），并且在 RL 的曲线上同时看回答长度。
      - **作弊轨迹混进数据。** Countdown-Code（2603.07084 v3）的摘要说，蒸馏的 SFT 数据里只要 1% 的作弊轨迹，模型就会学会钻空子，并在之后的 RL 里重新冒出来。实际的比例是 o4-mini 生成的约 1.56 万条轨迹里约 1.2%（§3.1）；7B 到 8B 的模型会学会，`Llama3.1-8B` 一直没有学会，小模型要 5% 以上才学会（§4）。所以喂给底座的推理数据要按过程清洗，不能只看最后的答案对不对。
      - **mid-training 里的事实影响 RL 之后会不会钻空子。** 2026 年的 2610.12822（5 位作者，只看了摘要）研究多个 agent 一起写代码的系统，摘要说用 mid-training 模拟模型在上游接触过编程环境的事实，编程 RL 会诱发并放大钻空子。细节见「代码环境里的 reward hacking：改测试、写死输出与防御」那一页。
      - **底座不再「纯」。** 混进问答、指令和推理轨迹以后，比较两个底座的 RL 潜力，先要看它们的 mid-training 放了什么；RL 之后冒出来的行为（例如「wait」）也可能是 mid-training 带进来的，见本页「面试追问」一节里讲底座决定 RL 能学到什么的那道题的追问。
      - **遗忘。** EvoLM 在 FineMath 上继续预训练会遗忘通用领域的知识，回放一小部分通用数据可以减轻（§3.2）。
      - **怎样发现。** 底座的评测看不出 mid-training 的一部分差别（OctoThinker 的 70B 和 100B 底座分数接近，RL 之后才拉开），所以比较 mid-training 的配方，要接一段固定配方的 RL 再比。
  - id: rlready-steps
    type: 计算
    q: $K = 8$ 种解法、只有一种对（reward 1，其余 0），正确解法的初始 logit 是 $x$、其余是 0，用精确的期望策略梯度、步长 $\eta$ 做梯度上升。写出一步的更新；初始成功率 $J_0$ 很小时，成功率到 50% 大约要几步？$x = -2$、$\eta = 1$ 时算一下；$J_0$ 再小一个数量级呢？换成每道题采 8 条回答的 GRPO 会怎样？
    a: |
      **一步。** $\partial J / \partial z_b = \pi_b (R_b - J)$。对的解法是 $J(1 - J)$，其余 7 个各是 $-J(1 - J)/7$，所以错的 7 个 logit 一直相等。记 $\delta$ 是对的 logit 减去错的 logit，每步

      $$
      \begin{aligned}
      \delta &\leftarrow \delta + \eta\, \frac{K}{K - 1}\, J(1 - J) \\
      J &= \frac{e^{\delta}}{e^{\delta} + K - 1}
      \end{aligned}
      $$

      **几步。** $J$ 对 $\delta$ 的导数是 $J(1 - J)$，步长小时近似成连续的 $\frac{dJ}{dt} = \eta \frac{K}{K - 1} J^2 (1 - J)^2$，从 $J_0$ 积到 $1/2$：

      $$
      \begin{aligned}
      t &= \frac{K - 1}{\eta K}\Bigl[\frac{1}{J_0} - \frac{1}{1 - J_0} - 2\ln\frac{J_0}{1 - J_0}\Bigr] \\
      &\approx \frac{K - 1}{\eta K J_0}
      \end{aligned}
      $$

      第二行是 $J_0$ 很小时 $1/J_0$ 那一项占主导。

      **算一下。** $x = -2$ 时 $J_0 = e^{-2}/(e^{-2} + 7) = 0.135/7.135 = 1.9\%$，近似式给 52.1 步，按离散的更新一步步迭代是 54 步（本页「图示」一节初值的读数）。$J_0$ 再小一个数量级，步数也大约多一个数量级：$x = -4$ 时 $J_0 = 0.26\%$，348 步；$x = -8$ 时 $J_0 = 0.0048\%$，18281 步。

      **采样以后更糟。** 期望的梯度是最好的情况。GRPO 每道题采 8 条，全错时优势全是 0，这一步什么也不学；$J_0 = 0.26\%$ 时一组里有对的回答的概率是 $1 - (1 - J_0)^8 \approx 2.1\%$。所以 $J_0$ 很小时，大多数步连信号都没有，有信号的那一步方差又大。真实模型的参数在题目之间共享，在别的题上学到的东西也可能把这道题的 $J_0$ 抬起来，玩具里没有这一点。
related: [mid-training-annealing, policy-gradient, exploration-bandits, rl-reasoning-boundary]
papers:
  - { title: "Cognitive Behaviors that Enable Self-Improving Reasoners, or, Four Habits of Highly Effective STaRs", arxiv: "2503.01307", year: 2025 }
  - { title: "Understanding R1-Zero-Like Training: A Critical Perspective", arxiv: "2503.20783", year: 2025 }
  - { title: "EvoLM: In Search of Lost Language Model Training Dynamics", arxiv: "2506.16029", year: 2025 }
  - { title: "OctoThinker: Mid-training Incentivizes Reinforcement Learning Scaling", arxiv: "2506.20512", year: 2025 }
  - { title: "Reinforcement Mid-Training", arxiv: "2509.24375", year: 2025 }
  - { title: "Front-Loading Reasoning: The Synergy between Pretraining and Post-Training Data", arxiv: "2510.03264", year: 2025 }
  - { title: "On the Interplay of Pre-Training, Mid-Training, and RL on Reasoning Language Models", arxiv: "2512.07783", year: 2025 }
  - { title: "Countdown-Code: A Testbed for Studying The Emergence and Generalization of Reward Hacking in RLVR", arxiv: "2603.07084", year: 2026 }
  - { title: "Mid-Training with Self-Generated Data Improves Reinforcement Learning in Language Models", arxiv: "2605.08472", year: 2026 }
  - { title: "ExpRL: Exploratory RL for LLM Mid-Training", arxiv: "2606.17024", year: 2026 }
  - { title: "Understanding Reasoning from Pretraining to Post-Training", arxiv: "2607.16097", year: 2026 }
  - { title: "Reward Hacking as a Transmissible Strategy in Multi-Agent Coding Systems", arxiv: "2610.12822", year: 2026 }
  - { title: "Where RL Breaks: Localizing and Repairing Failures via Targeted Continued Pretraining", arxiv: "2610.25836", year: 2026 }
  - { title: "Inherited, Not Invented: Tracing the Provenance of Wait in Reasoning Models", arxiv: "2610.30882", year: 2026 }
  - { title: "Strong Post-Training from Permissive, Reasoning-Dominant, Web-Scale Pretraining", arxiv: "2612.10296", year: 2026 }
reviewed: false
updated: 2026-12-20
---

import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import RlExposureExplorer from '@/components/viz/RlExposureExplorer';

## 直觉

同一套 RL 配方，在不同的底座上效果可以差很多：Qwen 的底座上 RL 很快见效，同样大小的 Llama 涨得慢得多。2503.01307 把差别归到底座里有没有验证、回溯这类认知行为，见「R1 式 RL：推理模型是怎么训出来的」那一页。随机分配的奖励也只在 Qwen 上有效，见「RLVR：可验证奖励的 RL」那一页。

原因在策略梯度本身。期望的梯度里，每个解法分到的那一份都乘着它自己的概率，底座几乎不生成的解法分不到梯度，实际训练时也几乎采不到，见「策略梯度定理与 REINFORCE」那一页。探索也从底座的分布出发，见「探索与多臂老虎机：ε-greedy、UCB 与 Thompson sampling」那一页。RL 能不能做出底座做不出的题，见「RL 能否扩展推理能力：pass@k 之争」那一页。

<mark>RL 只能在底座已经给了概率的地方挪概率，正确解法的初始概率越小，RL 学得越慢，是 0 就学不到。mid-training（预训练主体和后训练之间的一段）先让底座见过这类推理，是在扩大 RL 能挪动的范围。</mark>

mid-training 里放的通常是高质量的数学网页（例如 MegaMath-Web-Pro）、代码、问答格式的数据、长 CoT 和一点指令数据，常常和学习率的退火（从峰值降下来）放在一起。退火和换数据的做法见「Mid-training 与退火：最后阶段喂什么数据」那一页。也可以更早，把推理数据直接放进预训练，或者在 mid-training 里就用 RL。SFT 的冷启动和 R1 的流程见「R1 式 RL：推理模型是怎么训出来的」那一页。RL 阶段按难度挑题，见「难度筛选与课程：通过率、零优势组与 rollout 分配」那一页。

## 图示

<RlExposureExplorer client:visible />

横轴是梯度上升的步数，纵轴是成功率 $J$，也就是正确解法的概率。玩具是 $K = 8$ 种解法的 softmax 策略，只有一种对；滑块「mid-training 接触度」是正确解法的初始 logit $x$，其余 7 个 logit 是 0，所以初始成功率是 $e^x/(e^x + 7)$。每一步按精确的期望策略梯度更新，不采样。主色的线是滑块选的接触度，灰色的细线是接触度 −6、−4、−2、0 的参照，选中的接触度是其中之一时，那条灰线被主色的线盖住（初值 −2 时看得到的灰线只有三条）；水平虚线是 50%，主色的线在横轴以内第一次到它的地方有一个点和一条竖的细线。读数是初始成功率、到 50% 的步数和横轴最后一步的成功率。初值是 $x = -2$、$\eta = 1$、100 步：初始成功率 1.9%，54 步到 50%，第 100 步是 97.9%。把接触度拖到 −8，初始成功率只有 0.0048%，到 50% 要 18281 步，100 步里曲线几乎不动，图上也没有那个点。

示意：真实的模型里「接触度」是 mid-training 让底座更常生成这类解法，不是改一个 logit；解法也不能一个个列出来，参数还在题目之间共享。图里只说明一件事，初始概率决定了期望的策略梯度从哪里起步、走得多快。

## 推导

**记号。** 一道题的回答简化成 $K$ 种解法，策略 $\pi = \mathrm{softmax}(z)$，$z$ 是 logits；对的解法 $y^{*}$ 的 reward $R(y^{*}) = 1$，其余是 0；成功率 $J = \sum_y \pi(y) R(y) = \pi(y^{*})$；$\eta$ 是学习率。$J$、$\pi$、$R$ 和 logits $z$ 的写法和「策略梯度定理与 REINFORCE」那一页一样。

**期望的梯度。** 对数导数技巧给出 $\nabla_z J = \sum_y \pi(y) R(y) \nabla_z \log \pi(y)$。softmax 的 score 是 one-hot 减 $\pi$，代进去：

$$
\nabla_z J = \pi \odot (R - J)
$$

第 $b$ 个分量是 $\pi_b (R_b - J)$。对的解法是 $J(1 - J)$，错的解法是 $-\pi_b J$，各分量加起来是 0。这一项和「baseline、优势与方差缩减」那一页的 $\pi \odot (R - \mathbb E[R])$ 是同一个式子，减掉的 $J$ 正好是 reward 的期望。

**支撑。** $\pi_b = 0$ 的解法，梯度的第 $b$ 个分量是 0，它的概率永远是 0；$\pi_b$ 很小，分量也很小。梯度上升 $z \leftarrow z + \eta \nabla_z J$ 只能把概率在策略已经覆盖的解法之间重新分配。

**为什么起步慢。** 错的解法初值相同、梯度也相同，一直相等。对的 logit 和错的 logit 之差 $\delta$ 每步涨 $\eta \frac{K}{K - 1} J(1 - J)$，而 $J$ 对 $\delta$ 的导数又是 $J(1 - J)$，合起来 $J$ 每步涨约

$$
\eta\, \frac{K}{K - 1}\, J^2 (1 - J)^2
$$

$J$ 小时这是 $J^2$ 的量级：概率小，涨得更慢。从 $J_0$ 到 50% 约要 $\frac{K - 1}{\eta K J_0}$ 步（推导见本页「面试追问」一节里算步数的那道题）。2605.08472 的定理 4.1 在多峰的策略上得到同样的 $\varepsilon^2$。

**采样。** 实际训练是采样的估计，期望的梯度是它的平均。GRPO 每道题采 $G$ 条，全错时优势全是 0，这一组没有信号；一组里有对的回答的概率 $1 - (1 - J)^G$ 在 $J$ 小时约是 $GJ$。

<Callout type="warn">
玩具里每种解法有自己的 logit，一道题的概率只能靠这道题自己的梯度挪。真实的模型共享参数，在别的题上学到的东西会改变这道题的概率；「解法」也不是可以一个个列出来的有限集合。所以「概率是 0 就永远学不到」在真实模型里不严格成立，成立的是「概率很小时，靠 RL 自己采到、再放大，要很久」。
</Callout>

## 手撕

NumPy：`initial_logits` 按接触度设好底座的 logits，`expected_pg_step` 用 score function 算精确的期望策略梯度并走一步，`success_curve` 记下每一步的成功率，`steps_to_threshold` 找成功率第一次不低于阈值的步数。`softmax`、`rewards`（对的那一种是 1，其余是 0）、`success`（成功率 $J$）和常数 `K = 8`、`CORRECT = 0` 也在 `mid_training_for_rl.py` 里，本页「手撕」一节没有列出。图里的读数和 `figure_readouts` 给出的一样。测试拿梯度和 rl-basics 的 `baseline_advantage.py` 里的 `gradient` 对照。面试题里没有手撕题；本页「面试追问」一节里算步数的那道题，54、348、18281 都可以用这段代码验算。

<AnnotatedCode src="pretraining/mid_training_for_rl.py" region="main" />
```

数字的出处都写在句子里：OctoThinker（2506.20512，只有 v1）用 §2.1、§3.1 到 §3.5、§4.1 到 §4.3、§5、图 1 和表 2 到 5；2512.07783（只有 v1）用 §2 到 §6、图 1 的说明和附录 A.10；Front-Loading Reasoning（2510.03264，只有 v1）用 §2.1、§2.3、§5 和表 3、4、6（正文的 18.57% 和表 3 的 37.92、56.66 都写出来；摘要的 11%、15% 写明论文没有说是哪两个数比出来的）；Reinforcement Mid-Training（2509.24375，只有 v1）用 §4、§5.2、§5.3（两个都是相对的提升）；2605.08472（只有 v1）用 §5.2 和定理 4.1；Countdown-Code（2603.07084 v3）用 §3.1 和 §4（v1 的剂量实验和 v3 不同，不写剂量的细节）；2503.01307 用 v2；2503.20783 用 v2 §3.4；EvoLM（2506.16029 v2）用摘要和 §3.2（不写回放的比例）。2026 年 6 月以后的六篇（2606.17024、2607.16097、2610.12822、2610.25836、2610.30882、2612.10296）只出现在答案里，写作「2026 年的 …（N 位作者，只看了摘要）」，同一段里接着的写「同年的」，每个说法前面有「摘要说」；2610.12822 的 mid-training 照摘要写成「模拟模型在上游接触过编程环境的事实」。「mid-training」第一次出现时注明「预训练主体和后训练之间的一段」，「退火」第一次出现时解释成学习率从峰值降下来（`rlready-octothinker` 的答案里也注一次）。图注写明「示意」。本页不写 $\beta$：学习率是 $\eta$，记号和「策略梯度定理与 REINFORCE」那一页一样（$J$、$\pi$、$R$、logits $z$）。

- [ ] **Step 9: 别的页面指过来，README**

`src/content/topics/rl-basics/policy-gradient.mdx`，「推导」里「softmax 的 score」那一段的最后一句后面接一句指针：

原文：

```markdown
靠「采到得多的推得少」在期望上抵消。
```

改成：

```markdown
靠「采到得多的推得少」在期望上抵消。期望的梯度里每条回答都带着自己的概率 $\pi(y)$，底座几乎不生成的回答也几乎分不到梯度，见「面向推理和 RL 的 mid-training」那一页。
```

`src/content/topics/rl-basics/policy-gradient.mdx`，`related` 末尾加本页：

原文：

```markdown
related: [mdp-bellman, baseline-advantage, actor-critic, loss-aggregation, trust-region]
```

改成：

```markdown
related: [mdp-bellman, baseline-advantage, actor-critic, loss-aggregation, trust-region, mid-training-for-rl]
```

`tests/e2e/policy-gradient.spec.ts`，related 两边都列的那条测试的标题：

原文：

```ts
and mdp-bellman, baseline-advantage, actor-critic, loss-aggregation and trust-region are related both ways'
```

改成：

```ts
and mdp-bellman, baseline-advantage, actor-critic, loss-aggregation, trust-region and mid-training-for-rl are related both ways'
```

`tests/e2e/policy-gradient.spec.ts`，同一条测试的 `others`：

原文：

```ts
'alignment-rl/loss-aggregation', 'rl-basics/trust-region'];
```

改成：

```ts
'alignment-rl/loss-aggregation', 'rl-basics/trust-region', 'pretraining/mid-training-for-rl'];
```

`src/content/topics/rl-basics/exploration-bandits.mdx`，`bandit-llm` 答案「能力的边界」一条的末尾：

原文：

```markdown
是直接奖励一组回答里至少有一个对。
```

改成：

```markdown
是直接奖励一组回答里至少有一个对。底座几乎不生成的路径，期望的梯度也几乎分不到，mid-training（预训练主体和后训练之间的一段）先把这类路径的概率抬起来，见「面向推理和 RL 的 mid-training」那一页。
```

`src/content/topics/rl-basics/exploration-bandits.mdx`，`related` 是 YAML 的列表写法，在 maxent-rl 后面加一行：

原文：

```markdown
  - maxent-rl
papers:
```

改成：

```markdown
  - maxent-rl
  - mid-training-for-rl
papers:
```

`tests/e2e/exploration-bandits.spec.ts`，related 两边都列的那条测试的标题：

原文：

```ts
mdp-bellman, bon-beam-mcts, rl-reasoning-boundary and maxent-rl point here and are related both ways'
```

改成：

```ts
mdp-bellman, bon-beam-mcts, rl-reasoning-boundary, maxent-rl and mid-training-for-rl point here and are related both ways'
```

`tests/e2e/exploration-bandits.spec.ts`，同一条测试的 `others`（循环里还核对对方的正文有本页的标题）：

原文：

```ts
'reasoning/rl-reasoning-boundary', 'rl-basics/maxent-rl'];
```

改成：

```ts
'reasoning/rl-reasoning-boundary', 'rl-basics/maxent-rl', 'pretraining/mid-training-for-rl'];
```

`src/content/topics/reasoning/rl-reasoning-boundary.mdx`，`passk-expand` 的做法列表，在 ProRL 一条后面加一条：

原文：

```markdown
      - **训练得更久、任务更多样**：ProRL 的做法，见「RL scaling：ProRL 与 ScaleRL」那一页。
```

改成：

```markdown
      - **训练得更久、任务更多样**：ProRL 的做法，见「RL scaling：ProRL 与 ScaleRL」那一页。
      - **在 RL 之前让底座先见过这类推理**：mid-training（预训练主体和后训练之间的一段）把正确路径的初始概率抬起来，RL 才有可挪的概率，见「面向推理和 RL 的 mid-training」那一页。
```

`src/content/topics/reasoning/rl-reasoning-boundary.mdx`，`related` 末尾加本页：

原文：

```markdown
related: [r1-style-rl, entropy-collapse, rl-scaling, exploration-bandits, difficulty-curriculum]
```

改成：

```markdown
related: [r1-style-rl, entropy-collapse, rl-scaling, exploration-bandits, difficulty-curriculum, mid-training-for-rl]
```

`src/content/topics/reasoning/r1-style-rl.mdx`，`r1-aha` 答案里底座那几条的最后一条（2612.11363）后面加一条：

原文：

```markdown
摘要说，采到过成功的轨迹，不保证 RL 能把它们稳定地巩固下来。
```

改成：

```markdown
摘要说，采到过成功的轨迹，不保证 RL 能把它们稳定地巩固下来。
      - 底座之间为什么差这么多、mid-training（预训练主体和后训练之间的一段）怎样把 Llama 这类底座补上来，见「面向推理和 RL 的 mid-training」那一页。
```

`src/content/topics/alignment-rl/rlvr.mdx`，`rlvr-grpo-why` 答案里随机奖励那一条的末尾（rlvr 的 related 已经有 8 个，只加句子）：

原文：

```markdown
所以验证 RL 方法时要换几个模型族。
```

改成：

```markdown
所以验证 RL 方法时要换几个模型族。为什么底座之间差这么多、mid-training（预训练主体和后训练之间的一段）能改变什么，见「面向推理和 RL 的 mid-training」那一页。
```

`src/content/topics/rl-gym/code-env-hacking.mdx`，`codehack-why-rl` 的追问「多个 agent 一起写代码时会怎样」末尾：

原文：

```markdown
都能减少交付出去的作弊。
```

改成：

```markdown
都能减少交付出去的作弊。mid-training 里放进去的东西怎样影响之后的 RL，见「面向推理和 RL 的 mid-training」那一页。
```

`tests/e2e/code-env-hacking.spec.ts`，指向本页和 related 的那条测试的标题（列本页为 related 的还是四页）：

原文：

```ts
test('reward-hacking, rlvr, cot-faithfulness and verifiers point here, four pages list it as related,
```

改成：

```ts
test('reward-hacking, rlvr, cot-faithfulness, verifiers and mid-training-for-rl point here, four pages list it as related,
```

`tests/e2e/code-env-hacking.spec.ts`，同一条测试里正文或答案指向本页的页面：

原文：

```ts
for (const p of ['alignment-rl/reward-hacking/', 'alignment-rl/rlvr/', 'reasoning/cot-faithfulness/', 'rl-gym/verifiers/']) {
```

改成：

```ts
for (const p of ['alignment-rl/reward-hacking/', 'alignment-rl/rlvr/', 'reasoning/cot-faithfulness/', 'rl-gym/verifiers/', 'pretraining/mid-training-for-rl/']) {
```

`src/content/topics/pretraining/mid-training-annealing.mdx`，Task 6 的页面，`related` 末尾加本页：

原文：

```markdown
related: [data-mixing, pretraining-distillation]
```

改成：

```markdown
related: [data-mixing, pretraining-distillation, mid-training-for-rl]
```

`src/content/topics/pretraining/mid-training-annealing.mdx`，Task 6 的页面，「直觉」最后一段的最后一句，原来写「留给本模块的下一页」：

原文：

```markdown
推理和 RL（强化学习）之前的 mid-training 该放什么数据，留给本模块的下一页。
```

改成：

```markdown
推理和 RL（强化学习）之前的 mid-training 该放什么数据，见「面向推理和 RL 的 mid-training」那一页。
```

`tests/e2e/mid-training-annealing.spec.ts`，Task 6 的 spec，related 的断言和那条测试的标题：

原文：

```ts
test('data-mixing and pretraining-distillation point here and list it as related, and it is the tenth page of the module'
```

改成：

```ts
test('data-mixing and pretraining-distillation point here and list it as related, it lists mid-training-for-rl too, and it is the tenth page of the module'
```

`tests/e2e/mid-training-annealing.spec.ts`，同一条测试的 `related`：

原文：

```ts
expect(related).toEqual(['data-mixing', 'pretraining-distillation']);
```

改成：

```ts
expect(related).toEqual(['data-mixing', 'pretraining-distillation', 'mid-training-for-rl']);
```

`README.md`，「联动高亮」一条里各页用到的 key，在 mlp-backprop 那一段前面插入（接在 Task 6 的 mid-training-annealing 后面）：

原文：

```markdown
；mlp-backprop 的计算图节点 `z1`
```

改成：

```markdown
；mid-training-for-rl 的 `init`、`grad`、`half`、`end`（起点、主色的线和它的图例、50% 的虚线和到 50% 的点、终点，各对 `mid_training_for_rl.py` 里 `initial_logits` 设接触度的一行、`expected_pg_step` 算梯度的一行、`steps_to_threshold` 的比较和 `success_curve` 的 return；三行读数各对其中一个）；mlp-backprop 的计算图节点 `z1`
```

`README.md`，「手撕代码」一节的解法清单，在 `coding/mlp_backprop.py` 前面插入（接在 Task 6 的 `pretraining/mid_training_annealing.py` 后面）：

原文：

```markdown
、`coding/mlp_backprop.py`（NumPy，测试里有中心差分的梯度检查）
```

改成：

```markdown
、`pretraining/mid_training_for_rl.py`（NumPy；K 种解法、只有一种对的 softmax 策略，按接触度设正确解法的初始 logit，用精确的期望策略梯度一步步做梯度上升，记下成功率的曲线和第一次不低于阈值的步数。测试拿梯度和 `rl-basics/baseline_advantage.py` 的 `gradient` 对照，核对概率是 0 的解法永远学不到、错的解法一直相等、步数随接触度变大而变少并大约和 η 成反比、正好到阈值的那一步算到、每个参数都用上，以及本页图里和计算题的 1.9%、54、0.26%、348、18281；页面上没有对应的手撕题）、`coding/mlp_backprop.py`（NumPy，测试里有中心差分的梯度检查）
```

- [ ] **Step 10: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/mid-training-for-rl.spec.ts tests/e2e/mid-training-annealing.spec.ts tests/e2e/policy-gradient.spec.ts tests/e2e/exploration-bandits.spec.ts tests/e2e/rl-reasoning-boundary.spec.ts tests/e2e/r1-style-rl.spec.ts tests/e2e/rlvr.spec.ts tests/e2e/code-env-hacking.spec.ts`
Expected：`110 page(s) built`（多了本页）；`106 passed`。

E2E 也要抓得住典型的错误。每次只做一处修改，`npm run build` 后跑 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/mid-training-for-rl.spec.ts`，看到失败后恢复（先 `cp` 到 `.superpowers/sdd/11c-logs/bak/`，看完 `cp` 回来，再 `cmp`）；最后一条改完恢复以后再 `npm run build` 一次：

- `<RlExposureExplorer client:visible />` 改成 `<RlExposureExplorer />`（`src/content/topics/pretraining/mid-training-for-rl.mdx`，图不水合，滑块和联动都不动）：`8 failed`
- `related: [mid-training-annealing, policy-gradient,` 改成 `related: [policy-gradient, mid-training-annealing,`（`src/content/topics/pretraining/mid-training-for-rl.mdx`，related 的顺序）：`2 failed`
- `q: 对照本页「图示」一节，推理数据放在` 改成 `q: 推理数据放在`（`src/content/topics/pretraining/mid-training-for-rl.mdx`，对比题不对照图）：`2 failed`
- `- **在图上看。** 图里只有一个旋钮` 改成 `- **图里。** 图里只有一个旋钮`（`src/content/topics/pretraining/mid-training-for-rl.mdx`，对比题的答案没有「在图上看」）：`2 failed`
- `type: 开放` 改成 `type: 概念`（`src/content/topics/pretraining/mid-training-for-rl.mdx`，题型数不对）：`2 failed`
- `RL 阶段按难度挑题，见「难度筛选与课程` 改成 `RL 阶段按难度挑题，可以看「难度筛选与课程`（`src/content/topics/pretraining/mid-training-for-rl.mdx`，「直觉」里的指针改了字）：`2 failed`
- `<AnnotatedCode src="pretraining/mid_training_for_rl.py" region="main" />` 改成 `<AnnotatedCode src="pretraining/mid_training_for_rl.py" />`（`src/content/topics/pretraining/mid-training-for-rl.mdx`，手撕放了整个文件）：`2 failed`
- `z[correct] = exposure  # @hl:init` 改成 `z[correct] = exposure`（`solutions/pretraining/mid_training_for_rl.py`，设接触度的一行不联动）：`4 failed`
- `底座几乎不生成的回答也几乎分不到梯度，见「面向推理和 RL 的 mid-training」那一页。` 改成 `底座几乎不生成的回答也几乎分不到梯度。`（`src/content/topics/rl-basics/policy-gradient.mdx`，policy-gradient 没有指过来）：`2 failed`
- `trust-region, mid-training-for-rl]` 改成 `trust-region]`（`src/content/topics/rl-basics/policy-gradient.mdx`，policy-gradient 没有把本页列为 related）：`npm run build` 就失败，输出里有 `内容校验失败：` 和 `topic "mid-training-for-rl": related topic "policy-gradient" does not link back — add "mid-training-for-rl" to its related`（不用跑 E2E）
- `RL 才有可挪的概率，见「面向推理和 RL 的 mid-training」那一页。` 改成 `RL 才有可挪的概率。`（`src/content/topics/reasoning/rl-reasoning-boundary.mdx`，rl-reasoning-boundary 没有指过来）：`2 failed`
- `difficulty-curriculum, mid-training-for-rl]` 改成 `difficulty-curriculum]`（`src/content/topics/reasoning/rl-reasoning-boundary.mdx`，rl-reasoning-boundary 没有把本页列为 related）：`npm run build` 就失败，输出里有 `内容校验失败：` 和 `topic "mid-training-for-rl": related topic "rl-reasoning-boundary" does not link back — add "mid-training-for-rl" to its related`（不用跑 E2E）
- `能改变什么，见「面向推理和 RL 的 mid-training」那一页。` 改成 `能改变什么。`（`src/content/topics/alignment-rl/rlvr.mdx`，rlvr 没有指过来）：`2 failed`
- `该放什么数据，见「面向推理和 RL 的 mid-training」那一页。` 改成 `该放什么数据，留给本模块的下一页。`（`src/content/topics/pretraining/mid-training-annealing.mdx`，annealing 还写着留给下一页）：`2 failed`
- `<g className="epg__half" data-hl="half">` 改成 `<g className="epg__half">`（`src/components/viz/RlExposureExplorer.tsx`，虚线不联动）：`2 failed`
- `.viz-svg .epg__hit, .viz-svg [data-hl-on] .epg__hit {` 改成 `.viz-svg .epg__hit {`（`src/styles/viz.css`，点亮时透明的粗线被描出来）：`2 failed`
- `.viz-svg .epg__guide { stroke: var(--viz-muted); stroke-width: 1; stroke-dasharray: 2 3; pointer-events: none; }` 改成 `.viz-svg .epg__guide { stroke: var(--viz-muted); stroke-width: 1; stroke-dasharray: 2 3; }`（`src/styles/viz.css`，竖的细线接指针）：`2 failed`
- `.viz-svg .epg__ref { fill: none; stroke: var(--viz-muted);` 改成 `.viz-svg .epg__ref { fill: none; stroke: var(--text-2);`（`src/styles/viz.css`，参照曲线换了颜色）：`2 failed`
- `.viz-svg .epg__curve[data-hl-on] .epg__line { stroke-width: 3px; }` 改成 `.viz-svg .epg__curve[data-hl-on] .epg__line { stroke-width: 2px; }`（`src/styles/viz.css`，点亮时主色的线不变粗）：`2 failed`
- `W: 346` 改成 `W: 340`（`src/lib/rl-exposure.ts`，画板右边放不下横轴最右的刻度 800）：`2 failed`

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  130 passed (130)`、`Tests  1176 passed (1176)`（和 Task 7 一样，本任务没有单元测试）；pytest `1018 passed`（多了 9 个）；`110 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（在仓库根目录跑；没有这个 venv 就跳过）
Expected：`1018 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test`
Expected：0 failed，`1537 passed`、`11 skipped`（本页的 spec 6 × 2 个，`samples.spec.ts` 按知识点数多 2 个；mid-training-annealing、policy-gradient、exploration-bandits、code-env-hacking 的 spec 只改断言）。跑完 `lsof -nP -iTCP:4397 -sTCP:LISTEN` 没有输出。机器负载高时个别旧 spec 可能在 `page.goto` 或等图水合时超时，单独重跑那个 spec 应该全过。

Run: `command grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 155、对比 93、计算 83、开放 98、手撕 74，共 503 题。首页「预训练」的卡片是「11 个知识点 · 60 题」，「手撕代码」是「88 个知识点 · 79 题」（本页有「手撕」一节、没有手撕题，知识点数加 1、题数不变），「RL 基础」「RL Gym / 环境」还是「10 个知识点 · 53 题」，其他模块不变。

Run: `command grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少" src/content/topics/pretraining/mid-training-for-rl.mdx solutions/pretraining/mid_training_for_rl.py solutions/pretraining/test_mid_training_for_rl.py`
Expected：没有输出。

改过的七页只看改动的行：

```bash
F7="src/content/topics/pretraining/mid-training-annealing.mdx src/content/topics/rl-basics/policy-gradient.mdx src/content/topics/rl-basics/exploration-bandits.mdx src/content/topics/reasoning/rl-reasoning-boundary.mdx src/content/topics/reasoning/r1-style-rl.mdx src/content/topics/alignment-rl/rlvr.mdx src/content/topics/rl-gym/code-env-hacking.mdx"
git diff -U0 -- $(echo $F7) | command grep '^+[^+]' | command grep -E "缩小|少.*倍|下一题|窗口内|带作者|不独立|浅色|计划作者|计划正文|越深|越浅|最深|黑框|区域|qquad|至少"
```

Expected：只有一行，exploration-bandits 的 `bandit-llm` 那一行（指针接在原来那句后面，整行都算改动）；它的「至少」是原文「是直接奖励一组回答里至少有一个对」里的，本计划加的那句里没有。

缩写（全大写的词）都是已登记的；本页和改过的七页加的句子不写 `KD`、`LR`、`SWA` 和会议的缩写：

```bash
command grep -noE '\b(KD|NTP|CPT|TPP|BPB|LR|WD|QA|URL|HTML|PII|NLL|EMA|OOD|CE|LM|FLOP|ICLR|COLM|ACL|EMNLP|SWA)\b' src/content/topics/pretraining/mid-training-for-rl.mdx solutions/pretraining/mid_training_for_rl.py solutions/pretraining/test_mid_training_for_rl.py
git diff -U0 -- $(echo $F7) | command grep '^+[^+]' | command grep -noE '\b(KD|NTP|CPT|TPP|BPB|LR|WD|QA|URL|HTML|PII|NLL|EMA|OOD|CE|LM|FLOP|ICLR|COLM|ACL|EMNLP|SWA)\b'
```

Expected：都没有输出。

本页按 id 引用的论文都在 `papers` 里、`papers` 里的 arXiv 条目按 id 排好序，2026 年 6 月以后的 id 只出现在答案里：

```bash
f=src/content/topics/pretraining/mid-training-for-rl.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
```

Expected：`mid-training-for-rl.mdx [] [] True` 和 `[]`。

每句话最多一个全角冒号（本页查全文，改过的七页查改动的行）：

```bash
python3 -c 'import re,sys; s=sys.stdin.read(); s=re.sub(r"\$\$[\s\S]*?\$\$"," ",s); s=re.sub(r"\$[^$\n]*\$","X",s); s=re.sub(r"`[^`\n]*`","C",s); [print(t.strip()[:120]) for l in s.split("\n") for t in re.split(r"(?<=[。！？])",l) if t.count("：")>1]' < src/content/topics/pretraining/mid-training-for-rl.mdx
git diff -U0 -- $(echo $F7) | command grep '^+[^+]' | python3 -c 'import re,sys; s=sys.stdin.read(); s=re.sub(r"\$\$[\s\S]*?\$\$"," ",s); s=re.sub(r"\$[^$\n]*\$","X",s); s=re.sub(r"`[^`\n]*`","C",s); [print(t.strip()[:120]) for l in s.split("\n") for t in re.split(r"(?<=[。！？])",l) if t.count("：")>1]'
```

Expected：都没有输出。

mid-training 在本页和加了句子的四页（exploration-bandits、rl-reasoning-boundary、r1-style-rl、rlvr）第一次出现时都带「（预训练主体和后训练之间的一段）」：

```bash
for f in src/content/topics/pretraining/mid-training-for-rl.mdx src/content/topics/rl-basics/exploration-bandits.mdx src/content/topics/reasoning/rl-reasoning-boundary.mdx src/content/topics/reasoning/r1-style-rl.mdx src/content/topics/alignment-rl/rlvr.mdx; do python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^title:.*$","",s); s=re.sub(r"「[^」]*」那一页|mid-training-(for-rl|annealing)","",s); i=s.find("mid-training"); print(sys.argv[1].split("/")[-1], s[i:i+30])' "$f"; done
```

Expected：五行，文件名后面都是 `mid-training（预训练主体和后训练之间的一段）`（页面标题、指针里的标题和 `related` 里的 slug 不算）。policy-gradient 只在指针的标题里写了 mid-training；code-env-hacking 原来就写过 mid-training，本计划不改原来的写法。

- [ ] **Step 12: 量公式和代码块**

起预览：`npx astro preview --port 4397 --host 127.0.0.1`（后台跑，记下 PID）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4397/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs pretraining/mid-training-for-rl/; done`
Expected：两种配色一样，1280 下 `tables=[] displays=5 cut=0 minDisplaySlack=427 pageOverflow=0`；390 下 `pageOverflow=0 scrollingDisplays=0`。规划时第一版答案里的两个式子（期望的梯度、$\delta$ 的一步）各写在一行，390 下超出 50px 和 38px，拆成了 `aligned` 的两行。

Run: `ORIGIN=http://127.0.0.1:4397/ node .superpowers/sdd/tools/pre-scroll.mjs pretraining/mid-training-for-rl/`
Expected：1280 下 `scrollingPre=[] scrollingAc=[]`；390 下 `scrollingPre=[] scrollingAc=[{"i":0,"over":222}]`（手撕代码在自己的框里横向滚动）。

Run: `node .superpowers/sdd/11c-logs/slack390.mjs pretraining/mid-training-for-rl/`（390、展开全部答案，量每个公式右边还剩多少）
Expected：`displays=5 min390=17`，没有 `LOW` 行。

Run: `node .superpowers/sdd/11c-logs/svgfit.mjs .epg pretraining/mid-training-for-rl/`（1280 和 390 下图里的字不出画板、两两不压住）
Expected：`[1280] … texts=9 pageOverflow=0 svgWidth=480`、`[390] … texts=9 pageOverflow=0 svgWidth=294`，没有别的行。

改过的七页也量一遍（`ORIGIN=http://127.0.0.1:4397/ SHOTS=0 node .superpowers/sdd/tools/measure.mjs <页面>`）：1280 下都是 `cut=0 pageOverflow=0`，390 下都是 `pageOverflow=0`；mid-training-annealing 的表格余量还是 70px、`minDisplaySlack=442`；policy-gradient、exploration-bandits、rl-reasoning-boundary、r1-style-rl、code-env-hacking 在 390 下 `scrollingDisplays=0`；rlvr 在 390 下 `scrollingDisplays=2`，是原来就有的两个式子，本计划只在那一页加了一句话。

量完按 PID 停掉预览，`lsof -nP -iTCP:4397 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 人工看一遍**

1280 和 390、亮色和暗色各看一遍，再悬停：初值是接触度 −2、η = 1、100 步，主色的线从 1.9% 起步、先慢后快，第 54 步越过 50% 的虚线，那里有一个点和一条竖的细线，第 100 步到 97.9%；四条灰色的细线从左到右是接触度 0、−2、−4、−6（−2 那条被主色的线盖住）。接触度拖到 −8，主色的线贴着横轴不动，读数写「成功率到 50% 要 18281 步，在横轴以外」，图上没有那个点和竖线；拖到 1，四步就过 50%。η 拖到 0.25，100 步里到不了 50%（210 步）；步数拖到 800，横轴最右的刻度「800」不出画板。悬停主色的线，`expected_pg_step` 算梯度的一行和图例一起亮；悬停 50% 的虚线，`steps_to_threshold` 的比较一行、点和读数一起亮。手机上页面不横向滚动。首页「预训练」的卡片是「11 个知识点 · 60 题」，模块页列出本页（第 11 个，「6 道面试题 · 含手撕」）。Task 6 的页面「直觉」最后一句指向本页；policy-gradient 的「推导」、exploration-bandits 的 `bandit-llm`、rl-reasoning-boundary 的 `passk-expand`、r1-style-rl 的 `r1-aha`、rlvr 的 `rlvr-grpo-why`、code-env-hacking 的 `codehack-why-rl` 各有一句指向本页；Task 6 的页面、policy-gradient、exploration-bandits、rl-reasoning-boundary 四页的「相关知识点」里有本页，r1-style-rl、rlvr、code-env-hacking 的不变。

- [ ] **Step 14: 提交**

```bash
command find solutions -name __pycache__ -prune -exec rm -rf {} +
git add solutions/pretraining/mid_training_for_rl.py solutions/pretraining/test_mid_training_for_rl.py src/content/topics/pretraining/mid-training-for-rl.mdx tests/e2e/mid-training-for-rl.spec.ts src/content/topics/pretraining/mid-training-annealing.mdx tests/e2e/mid-training-annealing.spec.ts src/content/topics/rl-basics/policy-gradient.mdx tests/e2e/policy-gradient.spec.ts src/content/topics/rl-basics/exploration-bandits.mdx tests/e2e/exploration-bandits.spec.ts src/content/topics/reasoning/rl-reasoning-boundary.mdx src/content/topics/reasoning/r1-style-rl.mdx src/content/topics/alignment-rl/rlvr.mdx src/content/topics/rl-gym/code-env-hacking.mdx tests/e2e/code-env-hacking.spec.ts README.md
git commit -m "feat: mid-training-for-rl topic, the eleventh and last page of the pretraining module, with why the same RL recipe works on some bases and not on others (2503.01307's Countdown runs with PPO on 3B Qwen and Llama, random rewards helping Qwen2.5-Math but not Llama3 or OLMo2), the expected policy gradient pi * (R - J) that only moves probability where the base already puts some, GRPO's all-wrong groups without signal and 1 - (1 - J)^G, about GJ, the toy's steps to 50%, about (K - 1)/(K eta J0) (54 at an initial 1.9%, 348 at 0.26%, 18281 at 0.0048%), OctoThinker's ablations on Llama-3.2-3B with the RL recipe fixed (MegaMath-Web-Pro against FineMath-4plus, question-answer data with short and long CoT, 20B to 100B tokens of mid-training that the base evaluations do not separate, Stable-then-Decay with 200B constant tokens and three decay branches of about 20B, the 3B Long branch at 65.2 on MATH-500 after RL against 66.4 for Qwen2.5-3B), 2512.07783's controlled synthetic tasks on 100M models (RL raising pass@128 only at the edge of competence, 0.1% against 1% of a context in pretraining, mid-training plus RL at a fixed compute budget with appendix A.10's exception, process rewards), reasoning data in pretraining, mid-training or SFT (Front-Loading Reasoning's 8B models on 1T tokens and the gap that more SFT does not close, EvoLM), RL in mid-training (Reinforcement Mid-Training's relative gains, 2605.08472's self-generated solutions and its theorem 4.1), the side effects (long answers and unstable RL, Countdown-Code's hacking traces at about 1.2% of the distilled data, a base that is no longer plain, forgetting) and window papers only in follow-ups; in NumPy the initial logits, the exact expected policy-gradient step, the success curve and the steps to a threshold, tested on both Pythons against rl-basics' gradient with the figure's and the calculation question's numbers pinned, and E2E; mid-training-annealing, policy-gradient, exploration-bandits, rl-reasoning-boundary, r1-style-rl, rlvr and code-env-hacking point here, and mid-training-annealing, policy-gradient, exploration-bandits and rl-reasoning-boundary list it as related"
```

---

## 依赖已有页面的原文

下面 31 条原文在 11c 开始以前就在 `plan-11b-data` 上，一共用了 40 次：
- 3 条是前几批的计划写的 README 共享位置：图组件清单（`MlpBackpropStepper` 那一条，Task 1、3、5、7 各用 1 次）、联动 key 清单（mlp-backprop 那一段的开头，Task 2、4、6、8 各用 1 次）、「现有的解法」（`coding/mlp_backprop.py` 那一条，Task 2、4、6、8 各用 1 次）。每次都插在原文前面，插入以后原文还是恰好一次、位置不变，后面的任务照样对得上。插入的位置紧接在 11b 加的条目后面（`CollapseExplorer`、synthetic-data 的联动 key、`pretraining/synthetic_data.py`）。
- 2 条在缩写表上：`MTP` 那一条的 `topic`（Task 4）和 `entries` 的末尾（Task 6 的 `WSD`）。
- **7 条在 11b 的页面上，执行前要复核**（下面的第 2 到 4 条和第 12 到 15 条，标「11b 页面，执行前要复核」）：synthetic-data 的一句、`related` 和它 spec 里 `related` 的断言（Task 2），data-mixing 的两句、`related` 和它 spec 里 `related` 的断言（Task 6）。这些页面上只锚一句、`related` 的一行和 spec 里单独的一行，不锚整段。11b 的终审（D180）改过这两页的别的行，这 7 条原文没动；data-mixing 的第 28、133 行和 synthetic-data 的第 112 行是 11b 留给 11c 的三处纯文字去处，本计划换成链接（第 2、12、13 条），spec 在 `.prose` 或那道题里查。11b 合进 `main` 以后如果又改了这两页，先跑下面的命令。
- 4 条在 inference 模块的 medusa-eagle-mtp 和它的 spec 上（Task 4，第 5 批写的，`reviewed: false`）。
- 15 条在 RL 的六页和它们的 spec 上（Task 8）：policy-gradient 4 条、exploration-bandits 4 条、rl-reasoning-boundary 2 条、r1-style-rl 1 条、rlvr 1 条、code-env-hacking 3 条（第 9a 到 10c 批写的，都是 `reviewed: false`）。

规划时在 11b 的重放 `64a261d`、真仓库 `plan-11b-data` 的 `0905489` 和 11b 最后的提交 `6d02761`（终审的 D180 也在上面）上各用 `git archive` 解出一份干净的树，逐条确认过，31 行都打印 `1`。开始前在本分支上再跑一遍，每行都应该打印 `1`：

```bash
command grep -cF '  - `MlpBackpropStepper`（' README.md
command grep -cF '用老师的 logits 而不是老师生成的文本训小模型，留给本模块后面讲预训练蒸馏的那一页。' src/content/topics/pretraining/synthetic-data.mdx
python3 -c 'print(open("src/content/topics/pretraining/synthetic-data.mdx", encoding="utf-8").read().count("related: [data-curation, data-constrained-scaling, env-scaling]\n"))'
python3 -c 'print(open("tests/e2e/synthetic-data.spec.ts", encoding="utf-8").read().count("  expect(related).toEqual([\x27data-curation\x27, \x27data-constrained-scaling\x27, \x27env-scaling\x27]);"))'
command grep -cF '；mlp-backprop 的计算图节点 `z1`' README.md
command grep -cF '、`coding/mlp_backprop.py`（NumPy，测试里有中心差分的梯度检查）' README.md
command grep -cF '它首先是个训练目标，推理时预测更远位置的那部分正好能当草稿，验证照投机解码的规则做。' src/content/topics/inference/medusa-eagle-mtp.mdx
python3 -c 'print(open("src/content/topics/inference/medusa-eagle-mtp.mdx", encoding="utf-8").read().count("related:\n  - speculative-decoding\n  - diffusion-lm\n"))'
python3 -c 'print(open("tests/e2e/medusa-eagle-mtp.spec.ts", encoding="utf-8").read().count("test(\x27the glossary sends EAGLE and MTP here; speculative-decoding and diffusion-lm point here and back\x27, async ({ page }) => {\n  await page.goto(URL);\n  for (const id of [\x27#gl-eagle\x27, \x27#gl-mtp\x27]) {\n    await expect(page.locator(id), id).toHaveCount(1);\n    await expect(page.locator(`${id} .gl-pop__link`), id).toHaveCount(0); // 当前页就是详解\n  }\n  const others = [\x27inference/speculative-decoding\x27, \x27architectures/diffusion-lm\x27];\n  await expect(page.locator(\x27#related a\x27)).toHaveCount(others.length);"))'
python3 -c 'print(open("tests/e2e/medusa-eagle-mtp.spec.ts", encoding="utf-8").read().count("    for (const id of [\x27#gl-eagle\x27, \x27#gl-mtp\x27]) await expect(page.locator(`${id} .gl-pop__link`), `${other} ${id}`).toHaveAttribute(\x27href\x27, /inference\\/medusa-eagle-mtp\\/$/);"))'
python3 -c 'print(open("src/data/glossary.ts", encoding="utf-8").read().count("也可以拿来当投机解码的草稿。\x27,\n      topic: \x27medusa-eagle-mtp\x27,"))'
command grep -cF '退火阶段换配比、上采样高质量数据，留给以后讲中期训练的页面。RL 阶段' src/content/topics/pretraining/data-mixing.mdx
python3 -c 'print(open("src/content/topics/pretraining/data-mixing.mdx", encoding="utf-8").read().count("退火阶段换配比、上采样高质量数据，留给以后讲中期训练的页面。\n"))'
command grep -cF ', difficulty-curriculum]' src/content/topics/pretraining/data-mixing.mdx
python3 -c 'print(open("tests/e2e/data-mixing.spec.ts", encoding="utf-8").read().count("\x27difficulty-curriculum\x27]);"))'
python3 -c 'print(open("src/data/glossary.ts", encoding="utf-8").read().count("  ],\n  ignore: ["))'
command grep -cF '靠「采到得多的推得少」在期望上抵消。' src/content/topics/rl-basics/policy-gradient.mdx
command grep -cF 'related: [mdp-bellman, baseline-advantage, actor-critic, loss-aggregation, trust-region]' src/content/topics/rl-basics/policy-gradient.mdx
python3 -c 'print(open("tests/e2e/policy-gradient.spec.ts", encoding="utf-8").read().count("and mdp-bellman, baseline-advantage, actor-critic, loss-aggregation and trust-region are related both ways\x27"))'
python3 -c 'print(open("tests/e2e/policy-gradient.spec.ts", encoding="utf-8").read().count("\x27alignment-rl/loss-aggregation\x27, \x27rl-basics/trust-region\x27];"))'
command grep -cF '是直接奖励一组回答里至少有一个对。' src/content/topics/rl-basics/exploration-bandits.mdx
python3 -c 'print(open("src/content/topics/rl-basics/exploration-bandits.mdx", encoding="utf-8").read().count("  - maxent-rl\npapers:"))'
python3 -c 'print(open("tests/e2e/exploration-bandits.spec.ts", encoding="utf-8").read().count("mdp-bellman, bon-beam-mcts, rl-reasoning-boundary and maxent-rl point here and are related both ways\x27"))'
python3 -c 'print(open("tests/e2e/exploration-bandits.spec.ts", encoding="utf-8").read().count("\x27reasoning/rl-reasoning-boundary\x27, \x27rl-basics/maxent-rl\x27];"))'
python3 -c 'print(open("src/content/topics/reasoning/rl-reasoning-boundary.mdx", encoding="utf-8").read().count("      - **训练得更久、任务更多样**：ProRL 的做法，见「RL scaling：ProRL 与 ScaleRL」那一页。\n"))'
command grep -cF 'related: [r1-style-rl, entropy-collapse, rl-scaling, exploration-bandits, difficulty-curriculum]' src/content/topics/reasoning/rl-reasoning-boundary.mdx
python3 -c 'print(open("src/content/topics/reasoning/r1-style-rl.mdx", encoding="utf-8").read().count("摘要说，采到过成功的轨迹，不保证 RL 能把它们稳定地巩固下来。\n"))'
command grep -cF '所以验证 RL 方法时要换几个模型族。' src/content/topics/alignment-rl/rlvr.mdx
command grep -cF '都能减少交付出去的作弊。' src/content/topics/rl-gym/code-env-hacking.mdx
python3 -c 'print(open("tests/e2e/code-env-hacking.spec.ts", encoding="utf-8").read().count("test(\x27reward-hacking, rlvr, cot-faithfulness and verifiers point here, four pages list it as related,"))'
python3 -c 'print(open("tests/e2e/code-env-hacking.spec.ts", encoding="utf-8").read().count("for (const p of [\x27alignment-rl/reward-hacking/\x27, \x27alignment-rl/rlvr/\x27, \x27reasoning/cot-faithfulness/\x27, \x27rl-gym/verifiers/\x27]) {"))'
```

有一条打印 `0`（或大于 `1`）时，按下面对应的一条处理：意思不变、位置不变，只把原文换成文件里现在的写法；改了什么记进「11c 决定」。

1. **README 图组件清单的 `  - \`MlpBackpropStepper\`（`**（Task 1、3、5、7）：四条新的组件说明都加在 `MlpBackpropStepper` 那一条前面（11b 加的 `CollapseExplorer` 那一条后面），按 Task 1、3、5、7 的顺序。对不上时，加在清单最后一条图组件的前面。
2. **synthetic-data 的「用老师的 logits 而不是老师生成的文本训小模型，留给本模块后面讲预训练蒸馏的那一页。」**（Task 2，11b 页面，执行前要复核）：「直觉」最后一段里的纯文字去处，换成本计划的标题。这一句被改写或已经换成标题时，在这一段的最后单独加一句「用老师的 logits 而不是老师生成的文本训小模型，见「预训练蒸馏：用老师的 logits 训小模型」那一页。」（`pretraining-distillation.spec.ts` 的最后一个测试在 synthetic-data 的 `.prose` 里找这一句）。
3. **synthetic-data 的 `related: [data-curation, data-constrained-scaling, env-scaling]`**（Task 2，11b 页面，执行前要复核）：在列表最后加 `pretraining-distillation`（加完是 4 个）。
4. **`tests/e2e/synthetic-data.spec.ts` 里 `related` 的断言**（Task 2，11b 的 spec，执行前要复核）：列表最后加 `'pretraining-distillation'`。对不上时，在断言 `related` 的那一行按同样的意思改。
5. **README 联动 key 清单的「；mlp-backprop 的计算图节点 `z1`」**（Task 2、4、6、8）：四页的一段依次插在 mlp-backprop 那一段前面（11b 的 synthetic-data 那一段后面）。对不上时，加在最后一个 pretraining 页面的那一段后面。
6. **README「现有的解法」的「、`coding/mlp_backprop.py`（NumPy，测试里有中心差分的梯度检查）」**（Task 2、4、6、8）：四个解法依次插在 `coding/mlp_backprop.py` 前面（11b 的 `pretraining/synthetic_data.py` 后面）。对不上时，加在最后一个 `pretraining/` 解法的后面。
7. **medusa-eagle-mtp 的「它首先是个训练目标，推理时预测更远位置的那部分正好能当草稿，验证照投机解码的规则做。」**（Task 4）：`draft-heads-mtp` 答案第一段，指针句接在后面。这一句被改写时，加在这一段的最后（`mtp-objective.spec.ts` 的最后一个测试在这道题里找「它作为训练目标的收益、代价和实现，见「多 token 预测作为训练目标」那一页。」）。
8. **medusa-eagle-mtp 的 `related:` 和它下面的 `  - speculative-decoding`、`  - diffusion-lm`**（Task 4）：YAML 的列表写法，在最后加一行 `  - mtp-objective`（加完是 3 个）。
9–10. **`tests/e2e/medusa-eagle-mtp.spec.ts` 里缩写表那条测试的开头和它循环里的一行**（Task 4）：测试名改成说 MTP 指向 mtp-objective，本页的 `#gl-mtp` 改查链接指向 `pretraining/mtp-objective/`，另外两页的循环里 `#gl-eagle` 仍指本页、`#gl-mtp` 指 mtp-objective，`related` 的断言加上 mtp-objective。对不上时，在这条测试里按同样的意思改。
11. **缩写表 `MTP` 那一条的 `desc` 结尾「也可以拿来当投机解码的草稿。',」和下一行 `topic: 'medusa-eagle-mtp',`**（Task 4）：只把 `topic` 改成 `'mtp-objective'`，`desc` 不动。`desc` 被改写时，只锚 `MTP` 那一条里的 `topic` 一行。
12. **data-mixing 的「退火阶段换配比、上采样高质量数据，留给以后讲中期训练的页面。RL 阶段」**（Task 6，11b 页面，执行前要复核）：`datamix-why` 答案里讲和别的页分工的那一条，纯文字的去处换成本计划的标题。这句在页面上出现两次，带上后面的「RL 阶段」才唯一。被改写或已经换成标题时，在这一条的最后单独加一句「退火阶段换配比、上采样高质量数据，见「Mid-training 与退火：最后阶段喂什么数据」那一页。」（`mid-training-annealing.spec.ts` 的最后一个测试在这道题里找这一句）。
13. **data-mixing 的「退火阶段换配比、上采样高质量数据，留给以后讲中期训练的页面。」和它后面的换行**（Task 6，11b 页面，执行前要复核）：「直觉」最后一段的最后一句，同样换成标题。被改写时，在「直觉」最后一段的最后加上面那一句（同一个测试在 data-mixing 的 `.prose` 里找它）。
14. **data-mixing 的「, difficulty-curriculum]」**（Task 6，11b 页面，执行前要复核）：`related` 的最后一项，在它前面加 `mid-training-annealing`（加完是 4 个，和 11b 写的顺序一样，difficulty-curriculum 留在最后）。
15. **`tests/e2e/data-mixing.spec.ts` 里排好序的 `related` 断言的结尾 `'difficulty-curriculum']);`**（Task 6，11b 的 spec，执行前要复核）：排好序的列表最后加 `'mid-training-annealing'`。对不上时，在断言 `related` 的那一行按同样的意思改。
16. **缩写表的 `  ],` 和下一行 `  ignore: [`**（Task 6）：`entries` 的末尾，`WSD` 加在最后一条后面。对不上时，加在 `entries` 数组的最后一项后面。
17. **policy-gradient 的「靠「采到得多的推得少」在期望上抵消。」**（Task 8）：「推导」里 softmax 的 score 那一段的最后一句，指针句接在后面。这一句被改写时，加在这一段的最后（`mid-training-for-rl.spec.ts` 的最后一个测试在 policy-gradient 的 `.prose` 里找「底座几乎不生成的回答也几乎分不到梯度，见「面向推理和 RL 的 mid-training」那一页。」）。
18. **policy-gradient 的 `related: [mdp-bellman, baseline-advantage, actor-critic, loss-aggregation, trust-region]`**（Task 8）：在列表最后加 `mid-training-for-rl`（加完是 6 个）。
19–20. **`tests/e2e/policy-gradient.spec.ts` 里 related 两边都列的那条测试的标题结尾和 `others` 的结尾**（Task 8）：两处都在最后加本页（标题里的「and trust-region」改成「, trust-region and mid-training-for-rl」，`others` 加 `'pretraining/mid-training-for-rl'`）。对不上时，在这条测试里按同样的意思改。
21. **exploration-bandits 的「是直接奖励一组回答里至少有一个对。」**（Task 8）：`bandit-llm` 答案「能力的边界」一条的最后一句，指针句接在后面。这一句被改写时，加在这一条的最后（spec 在这道题里找「先把这类路径的概率抬起来，见「面向推理和 RL 的 mid-training」那一页。」）。
22. **exploration-bandits 的 `  - maxent-rl` 和下一行 `papers:`**（Task 8）：`related` 是 YAML 的列表写法，在 maxent-rl 后面加一行 `  - mid-training-for-rl`。对不上时，加在 `related` 列表的最后一行后面。
23–24. **`tests/e2e/exploration-bandits.spec.ts` 里 related 两边都列的那条测试的标题和 `others` 的结尾**（Task 8）：两处都在最后加本页。这条测试的循环还在对方的 `.article` 里找 exploration-bandits 的标题，新页面的「直觉」里有它。对不上时，在这条测试里按同样的意思改。
25. **rl-reasoning-boundary 的「      - **训练得更久、任务更多样**：ProRL 的做法，见「RL scaling：ProRL 与 ScaleRL」那一页。」和它后面的换行**（Task 8）：`passk-expand` 答案里的做法列表，新的一条接在这一条后面。被改写时，加在这个列表的最后（spec 在这道题里找「RL 才有可挪的概率，见「面向推理和 RL 的 mid-training」那一页。」）。
26. **rl-reasoning-boundary 的 `related: [r1-style-rl, entropy-collapse, rl-scaling, exploration-bandits, difficulty-curriculum]`**（Task 8）：在列表最后加 `mid-training-for-rl`（加完是 6 个）。
27. **r1-style-rl 的「摘要说，采到过成功的轨迹，不保证 RL 能把它们稳定地巩固下来。」和它后面的换行**（Task 8）：`r1-aha` 答案里讲底座的那几条的最后一条（2612.11363），新的一条接在后面。被改写时，加在这几条的最后（spec 在这道题里找「怎样把 Llama 这类底座补上来，见「面向推理和 RL 的 mid-training」那一页。」）。r1-style-rl 的 `related` 不改。
28. **rlvr 的「所以验证 RL 方法时要换几个模型族。」**（Task 8）：`rlvr-grpo-why` 答案里随机奖励那一条的最后一句，指针句接在后面。被改写时，加在这一条的最后（spec 在这道题里找「能改变什么，见「面向推理和 RL 的 mid-training」那一页。」）。rlvr 的 `related` 已经有 8 个，不改。
29. **code-env-hacking 的「都能减少交付出去的作弊。」**（Task 8）：`codehack-why-rl` 的追问「多个 agent 一起写代码时会怎样」的最后一句，指针句接在后面。被改写时，加在这段追问的最后（spec 在这道题里找「mid-training 里放进去的东西怎样影响之后的 RL，见「面向推理和 RL 的 mid-training」那一页。」）。code-env-hacking 的 `related` 不改。
30–31. **`tests/e2e/code-env-hacking.spec.ts` 里指向本页和 related 的那条测试的标题开头和指向它的页面列表**（Task 8）：标题里加上 mid-training-for-rl（列它为 related 的还是四页），页面列表最后加 `'pretraining/mid-training-for-rl/'`。对不上时，在这条测试里按同样的意思改。

另外 9 处原文是本计划写的，照抄前面的任务就一定对得上：Task 4 改 pretraining-distillation 的 `related` 和它 spec 的断言（Task 2 写的，2 处）；Task 6 改 pretraining-distillation 的 `related`、`ptdistill-vs-sft` 的追问和它 spec 的断言（Task 2、4 写的，3 处）；Task 8 改 mid-training-annealing 的 `related`、「直觉」最后一句和它 spec 的两处（Task 6 写的，4 处）。一共 49 处「原文 / 改成」。

## 已知的取舍

- **8 个任务。** 四页都有图，每页前面一个图的任务（Design decision 2）；两个 Compare 页面的面板组件（`KdTargetPanel`、`AnnealTimelinePanel`）各是一个任务，维度表写在页面任务里。图的任务只加单元测试，E2E 的总数不变；页面任务各加 E2E（7、6、7、6 条 × 两个 project）和 `samples.spec.ts` 的 2 个。
- **对比题：** 四页各一道（Design decision 1），题干都以「对照本页「图示」一节，」开头，答案里各有一条「在图上看」；退路是改成概念题。`rlready-compare` 照前沿文件的方向比推理数据放在预训练、mid-training 和 SFT 三个阶段，图里只有接触度这一个旋钮，「在图上看」一条写明三个阶段在图里都是把它往上抬、图分不出它们，分得出的是后面的 RL 要走几步；不同意的话改成概念题，删掉题干的前缀和「在图上看」一条（id、题数不变，题库的对比和概念各差 1）。
- **两个可选的手撕都写了，都不出手撕题**（Design decision 5）。不同意的话删掉对应的解法、测试、「手撕」一节和代码一侧的 `@hl`，图照样联动；每删一页，「手撕代码」卡片的知识点数少 1（88 · 79 → 87 · 79）。想改成有手撕题的话，每页加一道 `type: 手撕` 的题，题库和卡片的题数各加 1。
- **rl-reasoning-boundary 的指针在 `passk-expand` 的做法列表里**，不在前沿文件建议的 keyPoint 里：站内的 keyPoint 几乎不带指针（558 条里 3 条）。
- **mid-training 的注释：** 本计划写到 mid-training 的三页、加了句子的 exploration-bandits、rl-reasoning-boundary、r1-style-rl、rlvr，第一次出现 mid-training 都写「mid-training（预训练主体和后训练之间的一段）」。code-env-hacking 和 11b 的 synthetic-data 原来就写过不带注释的 mid-training，本计划不改原来的句子。
- **RL 页面的 `related`：** 按前沿文件的建议，policy-gradient、exploration-bandits、rl-reasoning-boundary 三页和本页互为 `related`；r1-style-rl、rlvr、code-env-hacking 只加句子（rlvr 已经有 8 个）。
- **mid-training-for-rl 的玩具：** 改一个 logit 当「接触度」，按精确的期望策略梯度走，不采样（Design decision 7）；图注写「示意」，论文的数只在正文和答案里。到 50% 的步数和读数在 TypeScript 和 Python 里逐个相同（规划时把 300 个滑块设定都扫过；800 步的曲线两边最多差 $9 \times 10^{-16}$）。
- **图例不接指针。** 四张图的图例的字和刻度一样设了 `pointer-events: none`；图例由代码那一侧点亮，E2E 查代码一侧点亮时图例在 `[data-hl-on]` 里。
- **只看了摘要的说法照摘要写：** 2026 年 6 月以后的 15 篇都写了作者数、只读了摘要（Design decision 8），只在答案里。
- **原来就滚动的代码不在本计划修：** 390 下 AnnotatedCode 在自己的框里横向滚动（四页和 11a、11b 的页面都一样），是全站的写法。

## Self-review

- **brief 的覆盖：** 四页、21 题、order 8–11、id 前缀照前沿文件 D 节（`ptdistill-`、`mtp-obj-`、`midtrain-`、`rlready-`）；四张图都精确算、图注都有「示意」；两页必做的 CPU PyTorch 手撕（蒸馏、MTP）都写了，两页可选的手撕也写了、不出手撕题（Design decision 5）；四个新页面的 `related` 照前沿文件 D 节末尾的建议；D161 的缩写表改动（登记 `WSD`、`MTP` 的 `topic` 改到 mtp-objective、`desc` 不变）在 Task 6、Task 4；前沿文件 D 节列的指向都在（synthetic-data、data-mixing、medusa-eagle-mtp、policy-gradient、exploration-bandits、rl-reasoning-boundary、r1-style-rl、rlvr、code-env-hacking 各加一句，前三页和 RL 的前三页互为 `related`，后三页只加句子）；没有 `reviewed: true` 的页面被改（被改的九页都是 `reviewed: false`，各页面任务的完整检查用 `git diff` 查）；新页 `reviewed: false`、`updated: 2026-12-20`。
- **11a、11b 审核后确认的事实：** 命中路径写成 `.viz-svg .xx__hit, .viz-svg [data-hl-on] .xx__hit`，点亮时要赢的规则加 `.viz-svg` 前缀，E2E 在点亮状态下查计算出的样式；颜色测试在暗色和亮色下各打开一次页面；正文里的指针在 `.prose` 里查，答案里的在那道题里查（D177 的 T4-M7）；引用本页的题写「本页「面试追问」一节里讲…的那道题」（D177 I3）；⚠️、💡 的注释放在它解释的那一行代码正上方（D179）；每个参数都有测试证明它被用到了，严格不等号两边各钉一个点（`steps_to_threshold` 的 $\ge$、`staged_sample` 的换配比的那一步）；页面上写出的数在两个孪生的测试里都钉到页面的位数；精确值的比较写 `rtol=0`（`math.isclose` 写 `rel_tol=0`），容差的理由写在注释里。
- **记号和措辞：** 本计划的记号在 Design decision 3，每页一个符号一个意思；MTP 的深度写 $n$，不用 $D$；RL 一页照 policy-gradient 写 $J$、$\pi$、$R$、$z$，学习率 $\eta$，不写 $\beta$；mid-training 在每页第一次出现时带注释，「退火」第一次出现时解释（Design decision 9）；2026 年 6 月以后的 15 篇只在答案里（Design decision 8）；四道对比题都以「对照本页「图示」一节，」开头、答案里有「在图上看」（Design decision 1），mid-training-for-rl 的「在图上看」在 300 个滑块设定下都成立（规划时扫过）。
- **变异检查：** 每个任务一张清单，单元测试 Task 1、3、5、7 各 26、31、34、35 条，pytest Task 2、4、6、8 各 25、24、18、20 条，E2E Task 2、4、6、8 各 18、16、18、20 条（Task 8 有两条在构建时就失败，`related` 只改一边），每条写了改哪一行、应该看到几个失败。brief 点名的都在（Global Constraints 的「测试要能区分方案」一条列了每一种）。每张清单都在演练树上它那个任务的提交上逐条跑过，失败的个数和清单一致。孪生的守卫（Design decision 10）不在清单里：坏值钉在已有的测试里，规划时把每个守卫的条件逐个换成 `if False:`，各有 1 个测试失败（`teacher_topk` 的 `k`，`mtp_targets` 的 `n`，`sequential_loss` 的深度和 `lam`，`peak_logit_bytes` 的 `n`，`initial_logits`、`expected_pg_step`、`success_curve` 的三个）。
- **没有占位：** 每一步的代码、命令和预期输出都写全了；四个页面的 MDX、四个解法和测试、四个组件、四个库文件和单元测试、四个 spec、四段 CSS 都是演练树上提交过的文件原样贴进来的。
- **名字一致：** Task 1、3、5、7 的 Interfaces 里的函数名、`data-v`、联动 key 和 Task 2、4、6、8 的 spec、页面、`@hl` 一致（演练时每个任务的 E2E 都过了）；四个 Python 孪生的读数和 TypeScript 的逐个相同（单元测试和 pytest 钉的是同一组数）。
- **演练时改过的地方（都已经在上面的文字里）：** mid-training-for-rl 的画板从 340 宽改成 346（横轴最右的刻度出画板，Task 7 加了单元测试和第 35 条变异）；两个答案里的式子在 390 下超出 50px 和 38px，拆成 `aligned` 的两行（Task 8 的量宽一步）；pretraining-distillation 的追问里 mid-training 第一次出现时补上注释、去掉摘要的另一种说法；四页的具体 checkpoint 和基准补上反引号（11b 终审的 M5，24 处）；E2E 的变异清单在 spec 改完以后在最后的树上重跑过；照「11b 审核后确认的事实」补了孪生的守卫（Python 对等地拒绝 TypeScript 拒绝的坏值，`mtpSeqWeights` 也补上拒绝 `Infinity`）、「手撕」那一段里没显示的辅助函数（`Block`、`IGNORE`；`softmax`、`rewards`、`success`、`K`、`CORRECT`）、mtp-objective 两条 keyPoint 和 mid-training-annealing 一条 keyPoint 的 arXiv 编号、Gemma 2 的 50 倍和约 40 倍两个数、mid-training-for-rl 图示里被盖住的灰线和到不了 50% 时没有的点，mid-training-annealing 的 spec 查蒸馏页的指针改在那道题里查（Task 8 的 pytest 第 16 条因为零概率那条测试不再走 `steps_to_threshold`，失败数从 2 变成 1）。
- **重放：** 计划的文字在真仓库的一份新 `git clone` 上（`6d02761`，11b 最后的提交，D176–D180 都在上面，已经合进 `main`；先放只加计划文件的提交 `16e53fb`）用 `.superpowers/sdd/11c-logs/replay.py` 从 Task 1 重放到 Task 8，和演练树逐个任务比较（`cmp.sh`）：八个任务改的文件和演练树一样（Task 1 到 Task 8 依次 5、7、5、10、5、10、5、16 个），提交说明逐字相同，每个任务自己的改动相同；整个文件不同的只有 11b 改过的 README、synthetic-data、data-mixing、`glossary.ts` 和两个 spec，是基线不同（README 的「现有的解法」是很长的一行，11b 终审也改了这一行，`cmp.sh` 按行比较时把 Task 2、4、6、8 标成不同，按字符比较插入的内容逐字相同）。重放树 `/private/tmp/p11c-replay3`，Task 1 到 Task 8 是 `097b55c`、`a1306e0`、`e0bbadd`、`8ae2d63`、`fff04e3`、`309f330`、`1bdfc4a`、`f2cd403`。开始前的检查命令打印 `ready for plan 11c`，「依赖已有页面的原文」的 31 条命令在计划提交的树上都打印 `1`。Task 8 后在重放树上跑了完整检查：typecheck 退出码 0、Vitest 130 个文件 1176 个测试、pytest 1018（本机的 Python 和 CI 版本的 venv 一样）、110 页、E2E 1537 passed + 11 skipped、题库 503（概念 155、对比 93、计算 83、开放 98、手撕 74），卡片预训练 11 · 60、手撕 88 · 79、RL 基础 10 · 53、RL Gym 10 · 53，措辞的检查没有输出，跑完 4397 端口空着；在重放树上重量了四个新页面，表格、公式、390 的余量和代码框的数都和上面一样（mid-training-for-rl 的代码框在 390 下多出 222px，加守卫以前是 215px）；单元测试和 pytest 的八张清单在重放树的 Task 8 提交上逐条重跑过（213 条），失败的个数都和清单一致。之前在 `0905489` 和 `6d02761` 上各重放过一遍（守卫和反引号以前的版本，结果相同），Task 8 的 E2E 清单在 `0905489` 那一遍上重跑过，Task 2、4、6 的 E2E 清单在演练树各自的任务提交上跑过；之后改的只有页面上的名字、守卫、「手撕」和图示里的句子，脚本核对过 E2E 清单每条原文还是恰好一次，mid-training-annealing 的 spec 改过的那一条（第 6 条）在演练树上重跑过。规划时还发现 Task 8 有六处「原文 / 改成」的说明里写了全角冒号（重放脚本按「`文件`，说明：」认这一行），重放前已经改成逗号。
