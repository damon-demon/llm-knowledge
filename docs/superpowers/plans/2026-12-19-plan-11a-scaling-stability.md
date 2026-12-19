# Plan 11a：Scaling law、推理成本与训练稳定性 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 第二阶段第 6 批（D100：`rl-basics` → `rl-gym` → `pretraining`）的第七份计划，也是新模块 `pretraining`（「预训练」）三份计划（11a、11b、11c）的第一份。11a 写 order 1–3 的三页：scaling law、算上推理成本以后的 scaling、训练稳定性，共 17 题（前沿文件 D 节表格的第 1–3 行和表格之后「11a」的说明）。三页沿着同一条线：算力该怎样分给参数和数据，部署以后推理也要算力时怎样改，训得更大、更久以后怎样不在中途发散。另外按前沿文件 D 节的「11a」一条，params-flops 和 qk-norm（两页都是 `reviewed: true`，D161）各加一处指针、各加一个双向的 `related`，moe-load-balancing、moe-fine-grained-shared 加一句指针并互为 `related`，rl-scaling 只加一句纯文字的指针（`related` 已有 6 个，不改）。

本计划不登记新的缩写。做完以后 pretraining 模块有 3 个知识点、17 道题，首页「预训练」的卡片从灰色的「待补充」变成链接「3 个知识点 · 17 题」，「手撕代码」是「80 个知识点 · 74 题」。约定见 `.superpowers/sdd/batch1-conventions.md`；本计划的决定追加在那里的「11a 决定」一节（规划时已经先写好了一版，执行时按实际情况更新）。本计划写成后放在 `docs/superpowers/plans/2026-12-19-plan-11a-scaling-stability.md`。

| 知识点 | order | 图 | 手撕 | 题数 |
|---|---|---|---|---|
| `scaling-laws`（Scaling law：Kaplan、Chinchilla 与怎样拟合） | 1 | Explorable（`ScalingLawExplorer`，`client:visible`，示意）：$\alpha$、$\beta$ 两个滑块（0.15 到 0.50，初值都是 0.30）；玩具的 $\mathcal L = E + A/N^\alpha + B/D^\beta$，上图是 $6\times10^{18}$ 到 $6\times10^{21}$ 四个预算的 `IsoFLOP` 曲线（$D = C/(6N)$），每个预算取 7 个模型、对 $\log N$ 拟合抛物线、顶点当作最优 $N$；下图是四个顶点的 $\log N_{\text{opt}}$ 对 $\log C$ 和最小二乘的直线；读数是拟合的斜率、闭式解的指数 $a = \beta/(\alpha+\beta)$ 和四个预算的每参数 token 数 | 必做，NumPy：`scaling_laws.py`（`chinchilla_loss`、`compute_optimal`、`isoflop_points`、`isoflop_minimum`、`fit_power_law`、`figure_readouts`） | 6 |
| `inference-aware-scaling`（超过 Chinchilla：推理成本、过训练与下游指标的预测） | 2 | Explorable（`InferenceCostExplorer`，`client:visible`，示意）：目标 loss $\ell$（2.5 到 3.0）和部署期间推理的 token 总数 $D_{\text{inf}}$（0、$10^{10}$ 到 $10^{13}$）两个滑块；loss 固定为 $\ell$ 时训练的算力 $6N\,D(N)$、推理的算力 $2N D_{\text{inf}}$ 和合计对 $N$ 的三条曲线，只算训练最省的点（Chinchilla 的配比）和算上推理最省的点；读数是两个点的 $N$、每参数 token 数、总算力和省下的比例 | 选做，写了，纯 Python：`inference_aware_scaling.py`（`tokens_for_loss`、`total_flops`、`chinchilla_at_loss`、`optimal_with_inference`、`figure_readouts`），题目里不放手撕题 | 5 |
| `training-stability`（训练稳定性：loss spike、z-loss 与输出 logit 发散） | 3 | Explorable（`ZLossExplorer`，`client:visible`，示意）：16 个固定的玩具 logit $z$，画 $z' = s z + c$；$c$（−32 到 8）、$s$（0.5 到 3）、$c_z$（0 到 $10^{-3}$）三个滑块；数轴上 16 个 $z'$ 和 $\log Z$，两行条形是交叉熵和 z-loss 对每个 logit 的梯度；读数是 $\log Z$、交叉熵、z-loss、z-loss 梯度各分量之和、最大的 $\lvert z'\rvert$、它所在的 $[2^e, 2^{e+1})$ 和 BF16 在那里的间距 | 必做，CPU 上的 PyTorch：`training_stability.py`（`log_z`、`cross_entropy`、`z_loss`、`z_loss_grad`、`bf16_spacing`、`SpikeGuard`、`train_with_rollback`、`figure_readouts`） | 6 |

**Architecture:**
- **Task 1、3、5 是三张图，各排在用它的知识点之前。**
  - 数据和公式放在 `src/lib/`，是纯函数，用 Vitest 测；组件用 `renderToStaticMarkup` 测。
  - 三张图都是 Explorable（`client:visible`），画图的是命名导出的 `ScalingLawPlot({ alpha, beta })`、`InferenceCostPlot({ l, dinf })`、`ZLossPlot({ c, s, cz })`，单元测试直接渲染它们，不经过滑块。
  - scaling-laws 和 inference-aware-scaling 共用 `src/lib/scaling-law.ts`（前沿文件 D 节）：Task 1 新建它（`SL_`、`sl`、`SLX`、`slx` 开头的导出），Task 3 只在文件末尾追加（`IA_`、`ia`、`ICX`、`icx` 开头的导出），不改 Task 1 写的任何一行，所以 Task 1 的单元测试不用改、照样通过；Task 3 的单元测试两部分都导入。
  - training-stability 的 softmax 用 `src/lib/load-balance.ts` 已有的 `softmax`，不另写。
- **图里的数都是精确算的，没有随机数。** scaling-laws 是闭式解加上按固定网格取点、拟合抛物线和直线（TS 和 Python 两边各锁一张读数表）；inference-aware-scaling 是同一个玩具在 $N$ 的下限和 Chinchilla 的 $N$ 之间对 $\ln N$ 二分总算力的导数；training-stability 是 16 个固定的 logit 上的闭式（log-sum-exp、softmax、两种梯度、BF16 的指数），单元测试用 `Float32Array` 把数存成 BF16 来核对间距。
- **Task 2、4、6 各写一个知识点：** 解法和 pytest（`solutions/pretraining/`）、内容（MDX，`src/content/topics/pretraining/`）、E2E，以及已有页面的指向和 `related`。代码里带 `@hl` 的行和图联动。`inference_aware_scaling.py` 从同目录的 `scaling_laws.py` 导入玩具的系数（pytest 默认把测试文件所在的目录放进 `sys.path`，同目录的导入不用改 `pytest.ini`，规划时两种 Python 都跑过）；另外两个解法不从别的文件导入。
- **新模块：** Task 2 建 `src/content/topics/pretraining/` 和 `solutions/pretraining/`。`src/content/modules.yaml` 里已经有 `pretraining`（order 7，「预训练」），不用改。第一个页面出现以后模块页 `pretraining/` 也出现（Task 2 后多 2 页），首页的卡片从「待补充」变成链接（`scaling-laws.spec.ts` 查）。`tests/e2e/home.spec.ts` 拿来当空卡片例子的是 `papers`，11a 以后还是空的，不用改。
- **页数：** 98 → 100 → 101 → 102。模块页、首页、`samples.spec.ts`、`smoke.spec.ts` 都按 `src/content` 自动算。要跟着改的已有 spec 只有本计划自己写的 `scaling-laws.spec.ts`（Task 4、6 各改一次 `related` 的断言）。
- **已有页面只加指向、改 `related`：** 一共 23 处「原文 / 改成」。
  - 14 处的原文在 11a 开始以前就在仓库里（`09c4035`），锚在 12 个位置上：README 图组件清单的一个固定位置用 3 次（Task 1、3、5），README 的联动 key 和现有的解法各 1 次（Task 2，接在 10c 的 rl-frameworks 后面）；params-flops、moe-fine-grained-shared、rl-scaling（Task 2）和 qk-norm、moe-load-balancing（Task 6）上的一句或 `related` 共 9 次。
  - 另外 9 处的原文是本计划写的：Task 4 改 Task 2 写的 scaling-laws 的一句、`related` 和 spec 的断言，Task 6 再改 `related` 和 spec 的断言；Task 4、6 各改两处 README（接在前一个任务写的联动 key 和解法后面）。
  - 前一类在末尾「依赖已有页面的原文」一节逐条列出，每条都给了检查命令和对不上时怎么办。`src/styles/viz.css` 另有 3 处「末尾追加」（Task 1、3、5），`src/lib/scaling-law.ts` 有 1 处「末尾追加」（Task 3），都不用原文。
- **`related` 在用到的那个任务里补齐。** 构建检查 `related` 必须双向、指向的知识点必须存在，所以每个任务把两边一起改；scaling-laws 的 `related` 在 Task 2 只有 params-flops、moe-fine-grained-shared，Task 4、6 各加一页。

**Tech Stack:**
- Astro 7.5（static）+ MDX、React 19（`@astrojs/react`）
- Vitest 4（`react-dom/server` 的 `renderToStaticMarkup`）、Playwright
- Python 3.12+ / pytest 9、NumPy、PyTorch（都是已有的依赖）。`scaling_laws.py` 用 NumPy，`inference_aware_scaling.py` 只用 `math`（加上从 `scaling_laws.py` 导入的常数），`training_stability.py` 用 `math` 和 `torch`（CPU、float64 和 float32，不用 GPU）。规划时本机的 Python 是 3.14.6（numpy 2.4.6、pytest 9.0.3、torch 2.12.0），CI 版本的 venv `/private/tmp/p8d-t215` 是 Python 3.14.6、numpy 2.5.5、pytest 9.2.0、torch 2.15.0，两边的结果一样。测试不依赖哪个版本的库才有的行为、不依赖时钟和 libm 的最后一位：读数在比较前格式化成固定的位数，`torch.frexp` 和 `torch.ldexp` 是精确的，BF16 的舍入用 `torch.bfloat16` 核对的只有 2 的幂附近的整齐的数。
- 不新增依赖

**相关文档：**
- Spec：`docs/superpowers/specs/2026-12-14-llm-interview-review-site-design.md`。主要看 §3 里 pretraining 那一行、§5.2 头部字段、§5.3 手撕代码、§7.2 交互组件（Explorable）、§7.4 联动、§9 准确性、§10 质量检查。
- 前沿检索：`.superpowers/sdd/phase2-batch6-pretraining-frontier.md`。相关的条目：
  - 文件开头（窗口和方法）；A 节：A1 scaling-laws、A2 inference-aware-scaling、A3 training-stability，以及它们引用的 B、C 条目（2026 年 6 月以后的只进追问）。
  - D 节：表格的第 1–3 行和表格之后的全部说明（11a 的反向链接和指针句、建议的 `related`、题目 id 前缀、解法文件名、共用的 `src/lib/scaling-law.ts`、[记忆] 要核对的数）。
  - E 节（控制方按每条「建议」执行）和 `.superpowers/sdd/progress.md` 的 D161（已审页面、`related` 的上限、缩写、记号）。
- 第 1 批约定和 5a–10c 的决定：`.superpowers/sdd/batch1-conventions.md`（4a 终审的措辞、「5c 审核后确认的事实」里的公式宽度规则、「6a」到「10c 决定」，以及控制方追加的各节「审核后确认的事实」，尤其是「10c 审核后确认的事实（11a 起照用）」）。
- 上一份计划：`docs/superpowers/plans/2026-12-18-plan-10c-curriculum-async-frameworks.md`，格式、检查顺序和 Explorable 的写法都和本计划一样（曲线加读数见 10c 的 `CurriculumExplorer`）。开一个新模块的写法见 `docs/superpowers/plans/2026-12-18-plan-10a-env-verifier-shaping-hacking.md`。
- 内容范例：`src/content/topics/transformer/params-flops.mdx`（$C \approx 6ND$、每参数约 20 个 token，`params-flops-chinchilla` 一题）、`src/content/topics/transformer/qk-norm.mdx`（attention logit 增长、z-loss 一句）、`src/content/topics/architectures/moe-load-balancing.mdx`（router z-loss）、`src/content/topics/rl-gym/difficulty-curriculum.mdx`（Explorable 页的写法）。

**前置条件和分支：** 10c 已经合进 `main`（`09c4035`，含 10c 的终审修改）。控制方从 `main` 建 `plan-11a-scaling-stability` 分支，把本计划作为一个只加这一个文件的文档提交放上去；执行也在这个分支上。规划时在 `09c4035` 的一份拷贝上演练了 Task 1 到 Task 6，又在另一份新的拷贝上照本计划的文字重放了一遍，两边的提交逐字节相同（见「Self-review」）。

```bash
git switch plan-11a-scaling-stability
test -f docs/superpowers/plans/2026-12-19-plan-11a-scaling-stability.md && test -f src/content/topics/transformer/params-flops.mdx && test -f src/content/topics/transformer/qk-norm.mdx && test -f src/content/topics/architectures/moe-load-balancing.mdx && test -f src/content/topics/architectures/moe-fine-grained-shared.mdx && test -f src/content/topics/alignment-rl/rl-scaling.mdx && test -f src/lib/load-balance.ts && test ! -e src/content/topics/pretraining && test ! -e solutions/pretraining && test ! -e src/lib/scaling-law.ts && echo 'ready for plan 11a'
```

Expected：打印 `ready for plan 11a`。没有打印就停下，找控制方确认分支。然后按末尾「依赖已有页面的原文」一节的检查命令逐条确认；有对不上的，按那一节的说明处理。

## Design decisions

1. **对比题：三页各一道（E12），题干都以「对照本页「图示」一节，」开头。** 三页都是 Explorable，照 9a–10c 的做法写成文字对比题，答案里有一条「在图上看」对着图的读数说。`scalelaw-kaplan-chinchilla` 对着斜率和每参数 token 数比较 Kaplan 和 Chinchilla；`overtrain-loss-vs-task` 比较按 loss 外推和按任务指标外推，「在图上看」一条说图里按目标 loss 选 $N$、$D$，按指标定目标要先过两步法；`stability-compare` 比较 QK-norm、z-loss、soft-capping 和输出嵌入中心化，「在图上看」一条说拖 $c$、$s$ 时哪些读数变。**要用户在批次审核时确认这三道**：不同意的话改成「概念」题（id、题数不变，题库的对比和概念各差 3）。
2. **任务顺序、order、前缀和标题。** `ScalingLawExplorer`（Task 1）→ scaling-laws（2）→ `InferenceCostExplorer`（3）→ inference-aware-scaling（4）→ `ZLossExplorer`（5）→ training-stability（6）。三页都有 Explorable，所以每页前面一个图的任务，一共六个。scaling-laws 在最前，定下整个模块的记号（E6、E10），inference-aware-scaling 用它的玩具和式子；training-stability 不依赖前两页的数，排最后。order 照前沿文件 D 表：1、2、3。题目 id 前缀 `scalelaw-`、`overtrain-`、`stability-`（前沿文件 D 节，不用 `scaling-`、`chinchilla-`、`spike-`）。标题：「Scaling law：Kaplan、Chinchilla 与怎样拟合」「超过 Chinchilla：推理成本、过训练与下游指标的预测」「训练稳定性：loss spike、z-loss 与输出 logit 发散」，各带一个冒号。
3. **三个玩具（Task 1、3、5）。**
   - **scaling-laws。** $\mathcal L(N, D) = E + A/N^\alpha + B/D^\beta$，$E = 2$，$A = 0.5\cdot(10^9)^\alpha$、$B = 0.5\cdot(10^{10})^\beta$，即 $N = 10^9$、$D = 10^{10}$ 时两项各是 0.5。$\alpha$、$\beta$ 各有 8 档（0.15、0.20、…、0.50），初值都是 0.30（$\alpha = \beta$，不用哪篇论文的拟合值）。四个预算 $C = 6\times10^{18}$、$6\times10^{19}$、$6\times10^{20}$、$6\times10^{21}$，$D = C/(6N)$；每个预算在 $\log_{10} N$ 上每 1/4 个数量级取一个模型（6 到 12），取 loss 最低的和两边各 3 个，对 $\log_{10} N$ 拟合抛物线，顶点当作最优 $N$；斜率是四个顶点的 $\log N$ 对 $\log C$ 的最小二乘。闭式解 $N_{\text{opt}} = G\,(C/6)^{a}$，$a = \beta/(\alpha+\beta)$，$G = (\alpha A/(\beta B))^{1/(\alpha+\beta)}$。初值时斜率 0.500、每参数 10 个 token、不随预算变；64 种取值下拟合的斜率和 $a$ 最多差 0.00116。
   - **inference-aware-scaling。** 同一个玩具，$\alpha = \beta = 0.3$（只算训练时最省的点每参数 10 个 token）。目标 loss $\ell$ 有 6 档（2.5 到 3.0，初值 2.7），$D_{\text{inf}}$ 有 5 档（0、$10^{10}$、$10^{11}$、$10^{12}$、$10^{13}$，初值 $10^{12}$）。loss 固定为 $\ell$ 时 $D(N) = (B/(\ell - E - A/N^\alpha))^{1/\beta}$，总算力 $6N D(N) + 2N D_{\text{inf}}$。只算训练最省的点有闭式；算上推理最省的点在 $N$ 的下限 $(A/(\ell - E))^{1/\alpha}$ 和 Chinchilla 的 $N$ 之间对 $\ln N$ 二分总算力的导数 $6ND(1 - \alpha u/(\beta r)) + 2N D_{\text{inf}}$（$u = A/N^\alpha$，$r = \ell - E - u$），二分 100 次。初值时 Chinchilla 的点 $3.28\times10^9$、每参数 10.0 个 token，算上推理的点 $9.89\times10^8$、每参数 220 个，总算力从 $7.21\times10^{21}$ 降到 $3.27\times10^{21}$，省 54.6%。
   - **training-stability。** 16 个固定的 logit $z$（1.35、−0.6、2.4、…，正确的 token 是第 3 个，$z$ 最大的那个），$z' = s z + c$。$c$ 有 11 档（−32 到 8，步长 4，初值 0），$s$ 有 6 档（0.5 到 3.0，初值 1.0），$c_z$ 有 4 档（0、$10^{-5}$、$10^{-4}$、$10^{-3}$，初值 $10^{-4}$，PaLM 的取值）。$\log Z$ 先减最大值再算；交叉熵 $\log Z - z'_y$；z-loss $c_z\log^2 Z$；交叉熵的梯度 $p - y$，z-loss 的梯度 $2c_z\log Z\cdot p$；最大的 $\lvert z'\rvert$ 落在 $[2^e, 2^{e+1})$ 时 BF16 的间距是 $2^{e-7}$。初值时 $\log Z = 3.56$、交叉熵 1.158、z-loss $1.27\times10^{-3}$、梯度之和 $7.12\times10^{-4}$、最大的 $\lvert z'\rvert = 2.50$、$[2, 4)$、间距 0.015625；$c = -32$ 时交叉熵不变，$\log Z = -28.44$，间距 0.25。
4. **图和测试里的数是规划时按公式和代码算的。** 三张图的全部读数，scaling-laws「推导」里的 $a$、$G$ 和 Besiroglu 等的系数代进去的 0.4565，inference-aware-scaling「推导」里用 Sardana 等的系数复现的三个例子（7B 质量、推理 $10^{11}$ 个 token 时的 6.00B 和 1.18 倍，30B 质量、推理 $10^{13}$ 个 token 时的 13.6B、2.84 倍、省 28.0%，13B 质量、推理 2T 个 token 时的 6.97B、省 17.4%、$1.69\times10^{22}$），training-stability「推导」里 BF16 在 3 和 40 附近的间距（$2^{-6}$ 和 0.25）、「面试追问」里加 5 时 z-loss 从 $1.27\times10^{-3}$ 到 $1.34\times10^{-2}$，都是用本计划的代码算的，任务里写明，不靠手算。
5. **示意（E13）。** 三张图的图注都有「示意」二字：scaling-laws 和 inference-aware-scaling 写明 $\alpha$、$\beta$、$A$、$B$ 是编的、不是哪篇论文的拟合值；training-stability 写明 logit 是编的、$c_z$ 的初值是 PaLM 的取值。没有一个数冒充论文里的曲线或拟合值；论文的系数（Chinchilla 的 $E = 1.69$ 等、Besiroglu 等的重新拟合）只出现在正文和答案里，写明出处和版本。
6. **写作口径（前沿文件 A1–A3、E 节，「10c 审核后确认的事实」）。**
   - scaling law 的指数写明是哪个拟合、参数量怎么数、什么数据：Kaplan 的 $N$ 不含嵌入（§1.3、式 2.1），Chinchilla 的参数和 FLOPs 都含嵌入（附录 F），每次出现 $N$ 都说是总参数还是非嵌入参数。
   - Kaplan 和 Chinchilla 为什么不同，每种解释归给提出它的论文（Chinchilla 自己的 §2、Pearce 与 Song v3、Porian 等 v4），不说哪一种已有定论。
   - 「过训练」写明是相对哪个最优（只算训练时 loss 最低的配比）、在什么推理假设下（部署期间推理的 token 总数 $D_{\text{inf}}$ 事先知道、推理每 token $2N$）；Sardana 等的结论只在他们的系数和设定下成立。
   - 下游指标的预测写明从什么预测（loss、算力）、在哪里失效（Lourie 等的 46 个任务里 18 个平滑可预测）。
   - z-loss 写明作用在哪组 logit 上（输出 softmax，router 上的那一项在 moe-load-balancing），对梯度做了什么（加了沿所有 logit 一起平移方向的分量 $2c_z\log Z$）。
   - loss spike 的每个成因写明是哪篇论文、在什么设定下归因的；BF16 的间距写明对哪个指数范围。
   - 只来自摘要的说法写「摘要说」，每一句讲方法做什么的话都写（「10c 审核后确认的事实」）；arXiv 各版本不同的地方写 vN（Sardana 等 v1 和 v3、Gadre 等 v2、Besiroglu 等 v2、Pearce 与 Song v3、Porian 等 v4、PaLM v5、Wortsman 等 v2、OLMo 2 v3、Bai 等 v2、Stollenwerk 等 v2 和 v3、`ST-MoE` v2）。
7. **论文的数都核对过。** 见「核对过的数字」。前沿文件标 [记忆] 的条目都对着原文读过，结果写在「11a 决定」的「[记忆] 的数」一条里。Gemma 2 的 token 数本计划没有用到。
8. **缩写（E7、D161）。**
   - 不登记新词。`BF16`、`FP16`、`FP32`、`SGD`、`RMS`、`QK`、`MLP`、`LN`、`CPU`、`MFU`、`KV`、`RL`、`TTFT`、`TPOT`、`MoE` 等已经登记，不动。
   - 正文里不写：`EMA`（写「指数移动平均」）、`LR`（写「学习率」）、`WSD`（写 Warmup-Stable-Decay）、`ST`（写成反引号里的 `ST-MoE`）、`LSE`、`CE`、`TPU`、`NaN`、`TPP`、`NLL`、单数的 `FLOP`。
   - 只在反引号里写：`IsoFLOP`、`L-BFGS`、`OpenWebText2`、`RefinedWeb`、`BLEU`、`COMET`、`MMLU`、`PIQA`、`GSM8K`、`AIME`、`HLE`、`MPT`、`SMELT`、`ST-MoE`，以及代码标识符。
   - 方法名、模型名直接写：Chinchilla、Gopher、PaLM、OLMo 2、Chameleon、Gemma 2、MiniCPM、QK-norm、Adam、AdamW、Spike No More、AdaGC、MSign、Flash Attention、Mesh TensorFlow。
   - 标题、`summary`、`stats` 的 `label` 和 `value` 是纯文字（D49）：没有 `$` 公式和反引号，也不能有没登记的全大写词。图里的字（`src/lib/` 和组件里的中文字符串）规划时用同一个正则查过，只有 `BF16`。
9. **指向和 `related`（11a 做完以后）。** scaling-laws `[params-flops, inference-aware-scaling, training-stability, moe-fine-grained-shared]`；inference-aware-scaling `[scaling-laws]`；training-stability `[qk-norm, moe-load-balancing, scaling-laws]`。已有页面：params-flops 加 `scaling-laws`（4 → 5），qk-norm 加 `training-stability`（4 → 5），moe-load-balancing 加 `training-stability`（3 → 4），moe-fine-grained-shared 加 `scaling-laws`（2 → 3），rl-scaling 不变（6 个）。norm-placement、weight-tying（已审）只在 training-stability 的正文里以标题提到，不改。都不超过 8 个。
   - 指向 11b、11c 的页面（数据受限的 scaling、mid-training 等）和还没有的模块（`optimization`、`distributed`、`evaluation`）只写纯文字，不加链接：scaling-laws 写「在本模块后面讲数据受限 scaling 的那一页」。
10. **2026 年 6 月以后的论文（arXiv 编号 2606 起）严格只放进面试追问（D36、E11）。** 它们不出现在 keyPoints、stats、summary、正文的 `Callout`、「直觉」「推导」、图注和图里的文字里（D39）；只在题目答案里以「追问：」开头的段落里出现，第一次出现写成「2026 年的 xxxx（N 位作者，只看了摘要）」（同一段里接着的写「同年的」），方法写「摘要说，它……」，限定词照搬摘要。本计划用到的：scaling-laws 的 2609.08690、2609.40316、2609.01343（`SMELT`）；inference-aware-scaling 的 2608.30320（36 位作者）、2611.02270（9 位作者）、2612.18699（3 位作者）；training-stability 的 2609.16179（单作者）、2610.38277（7 位作者）、2606.28116（8 位作者）。
11. **解法的语言和手撕。** scaling-laws（NumPy）和 training-stability（CPU 上的 PyTorch）的手撕是必做，各有一道手撕题；inference-aware-scaling 的手撕前沿文件写的是可选，本计划写了：「推导」一节用 Sardana 等的系数复现的三个例子都由 `inference_aware_scaling.py` 算出、测试逐个核对，读者可以改系数自己算；按前沿文件 D 节「手撕可选的页按第 5 批的做法，题目里不放手撕题」，没有手撕题。所以首页「手撕代码」的知识点数加 3、题数加 2（77 · 72 → 80 · 74）。不同意的话删掉 `inference_aware_scaling.py` 和它的测试、本页的「手撕」一节和 `@hl`（四个联动 key 只留在图里），手撕代码是「79 个知识点 · 74 题」。
12. **已有页面的最小改动（E4、E10、D161）。** 被改的页面都不改 `reviewed`、`updated`；改了两页 `reviewed: true` 的页面，都只加一处指针和一个 `related`（D161 允许的），transformer 模块的另外 9 页一处都不碰。逐条见「11a 决定」和各任务的「原文 / 改成」：
    - Task 2：params-flops（已审；`params-flops-chinchilla` 答案的最后一句后加指针、`related`）、moe-fine-grained-shared（`moe-fg-sparsity` 答案第一段末尾加一句、`related`）、rl-scaling（「直觉」第一段末尾加一句，`related` 不改）。
    - Task 4：scaling-laws（「直觉」最后一段末尾加一句、`related`；Task 2 的页面）、`scaling-laws.spec.ts`。
    - Task 6：qk-norm（已审；`qk-norm-placement` 答案末尾的追问里加一句、`related`）、moe-load-balancing（router z-loss 那道题的追问末尾、`related`）、scaling-laws 的 `related`、`scaling-laws.spec.ts`。
    - README（图组件 3 条、联动 key 3 段、现有的解法 3 个文件）。
    - **params-flops 的指针写成两句。** 前沿文件 D 节给的是用「；」连起来指向 scaling-laws 和 inference-aware-scaling 的一句；两个标题各带一个冒号，连成一句就有两个全角冒号，违反「一句一个冒号」（「10c 决定」的冒号规则），所以拆成两句，在 Task 2 一起加上（inference-aware-scaling 那时还不存在，纯文字的标题不受影响）。**要用户在批次审核时确认**：这是 D161「一句指针」的一处变通。
13. **图里文字的宽度（D43、D48）。** 三张图的 SVG 文字由各自的 spec 用 `getBBox` 查过：不出画板（左右留 1.5、上下留 0.5），图例不相互压住。scaling-laws 在 $\alpha$、$\beta$ 的四个角，inference-aware-scaling 在 $\ell$、$D_{\text{inf}}$ 的四个角，training-stability 在 $c$、$s$ 的四个角（$\log Z$ 的字不压住标题和刻度）。读数的行是 HTML，自动换行。
14. **只读了摘要的论文和说法。** 2026 年 6 月以后的 9 篇都只用了 arXiv 摘要。2026 年 6 月以前的，Isik 等（2402.04177，v3 的摘要）、Brandfonbrener 等（2411.12925）、Wei 等（2206.07682）、Schaeffer 等（2304.15004）、MSign（2602.01734）只读了摘要，Clark 等（2202.01169）「沿着有效参数量按同一速率 scaling」、AdaGC（2502.11034）「spike 分数降到 0」两句也出自摘要，页面上这些话都写「摘要说」。其余读了原文的相关小节（见「核对过的数字」）。
15. **记号（scaling-laws 的「推导」第一段定下来，整个模块照用；E6、E10）。** $\mathcal L(N, D)$ 是预训练 loss；$N$ 是参数量（每次说清总参数还是非嵌入参数）、$D$ 是训练 token 数、$C \approx 6ND$ 是训练算力；参数化的 loss $E + A/N^\alpha + B/D^\beta$；$N_{\text{opt}} \propto C^a$、$D_{\text{opt}} \propto C^b$，$a = \beta/(\alpha+\beta)$、$b = \alpha/(\alpha+\beta)$，$G$ 是闭式解里的系数；`IsoFLOP` 是算力相同的一组运行；每参数 token 数 $D/N$（inference-aware-scaling 照 Gadre 等记作 $M$）。inference-aware-scaling 另有 $\ell$（目标 loss）、$D_{\text{tr}}$、$D_{\text{inf}}$、$u = A/N^\alpha$、$r = \ell - E - u$；Gadre 等设 $\alpha = \beta$，他们的指数写成 $\alpha/2$（原文记作 $\eta$，本模块的 $\eta$ 是学习率），系数写成 $A' = 6^{\alpha/2}A$、$B' = 6^{\alpha/2}B$。training-stability 的 $z_j$、$Z = \sum_j e^{z_j}$、$p = \mathrm{softmax}(z)$、$y$、$V$、$c_z$、$\eta$（学习率）、$\kappa$（soft-capping 的上限）、$v_t$、$g_t$、$\beta_2$、$\epsilon$。

### 联动 key

| 页面 | key | 图里 | 代码里（`@hl` 行） |
|---|---|---|---|
| scaling-laws | `loss` | 四条 `IsoFLOP` 曲线和第一行图例 | `chinchilla_loss` 的 return |
| | `iso` | 上下两图的四个顶点、第二行图例的圆点、四个每参数 token 数的读数 | `isoflop_minimum` 的 return |
| | `fit` | 下图拟合的直线、它的图例、斜率的读数 | `fit_power_law` 的 return |
| | `opt` | 闭式解 $a$ 的读数 | `compute_optimal` 里算指数的一行 |
| inference-aware-scaling | `train` | 训练的曲线和图例 | `tokens_for_loss` 的 return |
| | `total` | 推理和合计的曲线、它们的图例、总算力那一行读数 | `total_flops` 的 return |
| | `chin` | 空心圆点、它的图例、只算训练那一行读数 | `chinchilla_at_loss` 里分 $\ell - E$ 的一行 |
| | `opt` | 警示色的圆点、它的图例、算上推理那一行读数 | `optimal_with_inference` 里算导数的一行 |
| training-stability | `lse` | $\log Z$ 的竖线和它那一行读数 | `log_z` 的 return |
| | `ce` | 交叉熵那一行条形和读数 | `cross_entropy` 的 return |
| | `zloss` | z-loss 那一行读数 | `z_loss` 的 return |
| | `grad` | z-loss 那一行条形和各分量之和的读数 | `z_loss_grad` 的 return |
| | `bf16` | 最大的 $\lvert z'\rvert$、它的区间和 BF16 间距那一行读数 | `bf16_spacing` 的 return |

scaling-laws 和 inference-aware-scaling 都有 `opt`，是两页各自的 key（一页之内不重复）。坐标轴、刻度和 training-stability 数轴上的 16 条短竖线不挂 key。

### 核对过的数字

规划时读了原文（arXiv 的摘要页和 PDF 是 2026-12-19 能取到的版本，版本号写在每条后面；只有一个版本的写 v1）；标「摘要」的只读了 arXiv 摘要页。规划时的笔记在 `.superpowers/sdd/11a-logs/facts-scaling.md`、`facts-inference.md`、`facts-stability.md`，逐条引了原文。**事实核对时请重新读一遍这些小节**，尤其是「最需要核对的事实」（「11a 决定」里列出）。

**scaling-laws**
- 2001.08361（Kaplan 等，只有 v1）：§1.2 的式 1.1 到 1.3（$\alpha_N \approx 0.076$、$\alpha_D \approx 0.095$、$\alpha_C^{\min} \approx 0.050$）；§1.3 和式 2.1（$N$ 不含词表和位置嵌入，$N \approx 12\,n_{\text{layer}}\,d_{\text{model}}^2$）；§2.1（每 token 按非嵌入的 $6N$ 算）；图 6（算上嵌入时曲线不干净）；式 6.1 的 $N_{\text{opt}} \propto C_{\min}^{0.73}$、§1.1 的数据只按约 $C^{0.27}$ 长、图 14；摘要（训很大的模型、远在收敛之前停下）。
- 2203.15556（Chinchilla，只有 v1）：摘要（400 多个模型，70M 到 16B 以上、5B 到 500B token）；§3.1 到 §3.3 和表 2（$a$ 是 0.50、0.49、0.46；bootstrap 是 80% 的数据重采样 100 次、10% 到 90% 分位）；式 2、式 3 和附录 D.2（Huber 损失 $\delta = 10^{-3}$、`L-BFGS`、一组初值）；式 10（$E = 1.69$、$A = 406.4$、$B = 410.7$、$\alpha = 0.34$、$\beta = 0.28$）；式 4（闭式解和 $G$）；§2（对 Kaplan 的两条解释：同样的 token 数和学习率调度、cosine 到 130B token，模型偏小）；附录 B 和图 A1（cosine 的周期比目标步数长 25% 以上时变差）；附录 E（前沿有弯曲）；附录 F（参数和 FLOPs 都含嵌入）；表 1（Gopher 是 280B、300B token）。
- 2404.10102（Besiroglu 等，v2）：§3.1（TeX 源文件注释里的 $\beta \approx 0.2849$）、v2 的式 4（$\alpha = 0.3392$、$\beta = 0.2849$，算出 0.4565）；v2 的表 1（重新拟合 $E = 1.8172$、$A = 482.01$、$B = 2085.43$、$\alpha = 0.3478$、$\beta = 0.3658$，$a = 0.5126$）；v2 §3.3（按原文的参数每参数约 70 个 token，重新拟合约 20）；从图 4 重建、主拟合 240 个点。
- 2406.12907（Pearce 与 Song，v3）：式 11（总参数 $\approx$ 非嵌入参数加正比于它约 1/3 次方的一项，拟合出 0.34）；式 21、22（0.74、0.78）；§7（建议报告总参数）。v1 的式号不同（式 11 是 v1 的式 7）。
- 2406.19146（Porian 等，v4）：图 1（`RefinedWeb` 上 0.835 → 0.706 → 0.602 → 0.497）；§3.2（没算的输出层从大模型上约 10% 到小模型上约 90%）；§5.1（Pearce 与 Song 没发现 warmup 的问题）。
- 2112.11446（Gopher）：表 1。1712.00409（Hestness 等）：四个领域的幂律。2202.01169（Clark 等，摘要）、2402.07871（granularity）：只用了一句。
- 2026 年 6 月以后（摘要）：2609.01343、2609.08690、2609.40316。
- 自己算的：图的全部读数、$\alpha = \beta$ 时 $a = b = 1/2$ 和每参数 10 个 token、0.4565。

**inference-aware-scaling**
- 2401.00448（Sardana 等，v1 和 v3）：v1、v3 的式 3（固定 loss、最小化 $6N D_{\text{tr}} + 2N D_{\text{inf}}$）；v3 附录 A（解析解不可行，用 Newton 法）；v3 用的系数（$E = 1.69$、$A = 406.4$、$B = 410.7$、$\alpha = 0.336$、$\beta = 0.283$）；v3 §2 的例子（30B 质量、推理 $10^{13}$ 个 token，13.6B、2.84 倍、28%）和表 2（$\ell$ 写 1.96）；v3 §5 和表 1（47 个模型、每参数 10 到 10,000 个 token，v2 起才有，v1 没有）；v3 §6（各自的 MFU 和价格，70B 的例子多 1.3% 的 FLOPs、成本多 36%）。
- 2403.08540（Gadre 等，v2）：§2.1（$M = D/N$，过训练是 $M > M^*$）；式 4（$\mathcal L(C, M)$，原文把指数记作 $\eta$）；§4（1/300 的算力预测 1.4B、900B token 的 loss，相对误差 0.7%）；式 5（平均 top-1 错误率对 loss）；图 1。
- 2404.06395（MiniCPM，v3）：§4.5（Warmup-Stable-Decay，平均每参数 192 个 token；$O(m^2)C$ 到 $O(m)C$）。
- 2412.04403（Bhagia 等）：v2 §1（190M 到 1.3B 非嵌入参数、1 到 10 倍 Chinchilla 数据、两个目标模型合计 1% 的算力）；v1 的任务 loss 是每字节比特数。
- 2507.00885（Lourie 等，v2）：图 1、§4（46 个任务里 18 个平滑可预测，39%）。
- 摘要：2206.07682、2304.15004、2402.04177（v3）、2411.12925（20 倍）。
- 2026 年 6 月以后（摘要）：2608.30320、2611.02270、2612.18699。
- 自己算的：图的全部读数；用 Sardana 等 v3 的系数复现的三个例子（7B 质量、推理 $10^{11}$ 个 token 时 6.00B、1.18 倍；30B 质量、推理 $10^{13}$ 个时 13.6B、2.84 倍、省 28.0%；13B 质量、推理 2T 个时 6.97B、省 17.4%、$1.69\times10^{22}$）。

**training-stability**
- 2204.02311（PaLM，v5）：§5（z-loss $10^{-4}\cdot\log^2 Z$，让归一化项接近 0、训练更稳定；不在编号的小节里）；§5.1（约 20 次 spike、开着梯度裁剪、退回约 100 步、跳过约 200–500 个 batch，「特定 batch 和特定参数状态的组合」）。
- 2309.14322（Wortsman 等，v2）：§2.2（最终 loss 对学习率的敏感度）；§3.1.2（输出 logit 变得很负、出现在训练后期，z-loss $10^{-4}$）；§3.3（4.8B、学习率 $10^{-2}$ 的 attention logit 增长）；§3.4（梯度的 RMS 降到 AdamW 的 $\epsilon$ 附近）。
- 2304.09871（Molybog 等）：§6、§9（7B、30B、65B、546B 的训练，更新向量的范数大、方向和下降方向基本不相关，前面几层的梯度范数远低于 $\epsilon = 10^{-8}$）；§7.1（降学习率、减小 batch、重置优化器状态，跳 batch 只在训练早期比较管用）。
- 2506.04805（Bai 等，v2；「五个阶段」「预测」的说法只在 v2 的摘要里）：$v_t$ 和 $g_t^2$ 脱节、自顾自衰减，$\lambda_{\max}(\hat H) > 2/\eta$ 持续一段时间；187M 的模型上用梯度方向的曲率对上了全部 7 次 spike；§6.2（降低 $\beta_2$ 能缓解）。
- 2312.16903（Spike No More）：子层小、shortcut 大两个条件，Scaled Embed 和 Embed LN（页面只写成「嵌入太小、子层相对 shortcut 太大」）。
- 2601.02031（Stollenwerk 等，v3；v1 的摘要不同，soft-capping 和绑定嵌入的结果 v2 起才有）：$\mu$-centering、$\mu$-loss；§3（221M）。
- 2602.02400（Zhang 等）：480M 到 5.2B；§4.3（最大 attention logit 4000 对 1800）。
- 2501.00656（OLMo 2，v3）：§3（一组稳定性改动）；§3.2（spike 分数：偏离最近 1000 个值的滑动平均 7 个标准差以上）；§3.3.3（正文 z-loss $10^{-4}$、表 1 写 $10^{-5}$；Flash Attention 融合实现的反向不同）；§3.4.1（$\epsilon$ 从 $10^{-5}$ 到 $10^{-8}$）；初始化把梯度 L2 范数的 spike 分数从 0.40 降到 0.03。
- 2405.09818（Chameleon）：§2.3（QK-Norm、z-loss $10^{-5}$、norm 的位置；输出范数的增长和发散相关；超出 BF16 的有效表示范围）。
- 2408.00118（Gemma 2）：§2（attention 50、最后一层 30，没说是为了稳定）。
- 2202.08906（`ST-MoE`，v2）：§3.4（BF16 的舍入和 router z-loss）；§3（改自 Mesh TensorFlow 里最后一层的 z-loss）。
- 1905.12322（BF16）：表 1（BF16 是 1、8、7 位，FP16 是 1、5、10 位，BF16 的范围和 FP32 一样）。
- 摘要：2502.11034（AdaGC，按张量裁剪、spike 分数降到 0）、2602.01734（MSign，5M 到 3B，开销不到 7%）。
- 2026 年 6 月以后（摘要）：2606.28116、2609.16179、2610.38277。
- 自己算的：图的全部读数，BF16 在 3 和 40 附近的间距，加 5 时 z-loss 的变化，`SpikeGuard` 和回滚的玩具（第 41 到 43 个 batch 是坏数据，`skip = 5` 时回到第 40 步、跳过第 40 到 44 个 batch，和去掉这 5 个 batch 直接训练的参数完全一样）。

### 维度表和公式的余量

规划时在演练树（`09c4035` 加 Task 1–6 的提交）上用 `npx astro preview --port 4397 --host 127.0.0.1` 量过；公式余量是每个 `.katex-display` 的 `clientWidth` 减去 `.katex-html > .katex-base` 的总宽，答案全部展开；代码块是每个 `pre` 和 AnnotatedCode 的 `.ac__code` 的 `scrollWidth − clientWidth`：

| 页面 | 表格余量（1280） | display 公式 | 最小余量（1280） | 390 页面横向溢出 | 390 会滚动的公式 | 1280 会滚动的代码块 |
|---|---|---|---|---|---|---|
| scaling-laws | 没有表格 | 5 | 452px | 0 | 无（最小余量约 42px） | 无 |
| inference-aware-scaling | 没有表格 | 7 | 444px | 0 | 无（最小余量约 34px） | 无 |
| training-stability | 没有表格 | 3 | 534px | 0 | 无（最小余量约 124px） | 无 |

亮暗两种主题一样。三页都没有 `\qquad`，都没有截断的公式。390 上三页的 AnnotatedCode 在自己的框里横向滚动（77px、200px、330px），页面没有横向溢出。规划时第一版有三个公式在 390 上太紧：inference-aware-scaling「推导」里带 $\text{s.t.}$ 的目标（余量 −1px）、training-stability「推导」里交叉熵和 z-loss 的两个公式（最紧的余量 8px），都改成 `aligned` 两行。training-stability 的 AnnotatedCode 第一版在 1280 上横向滚动 43px，把长的一行拆成两行、注释写短以后是 0（1280 宽时 `.ac__code` 的可用宽度约 758px）。

被改的已有页面（只加了一句或 `related`，量出来和改之前一样，改之前在 `09c4035` 上量过）：params-flops 3 个公式最小 259px；moe-fine-grained-shared 表格余量 86px（760 − 674），2 个最小 441px；rl-scaling 2 个最小 432px；qk-norm 3 个最小 305px；moe-load-balancing 6 个最小 500px；都是 `cut=0 pageOverflow=0`。改之前就有的滚动（D62、D89，不在本计划的范围里）：params-flops 在 390 上 2 个公式滚动（150px、151px），1280 上答案里的一个 `pre` 滚动 127px、AnnotatedCode 滚动 100px；moe-fine-grained-shared 1280 上 AnnotatedCode 滚动 260px；moe-load-balancing 1280 上 AnnotatedCode 滚动 13px；qk-norm 在 390 上 1 个公式滚动 107px。

## Global Constraints

- **端口：** 绝不使用、也不探测 4321 端口（本机另有一个无关的服务）。
  - E2E 只用这一种方式运行：`env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test`。只跑某个文件时在后面加路径，例如 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/scaling-laws.spec.ts`。4397 是规划时演练用的端口，本计划的命令都写 4397；控制方指定别的端口时，全文的 4397 一起换。
  - E2E 测的是 `dist/`，改了代码或内容要先 `npm run build`。
  - Playwright 的 `webServer` 会复用已经在这个端口上的服务：跑 E2E 前先停掉自己开的 preview，否则测到的是旧的 `dist`。同一个检查出口只占一个端口；端口上已经有别人的服务时换一个空端口，不要动别人的进程。
  - 跑完用 `lsof -nP -iTCP:4397 -sTCP:LISTEN` 确认没有输出，也就是没有残留进程。停服务只停自己开的，按自己启动时记下的、或 `lsof` 查到的自己那个进程的 PID 停（进程名显示成 `node …/astro.mjs preview`）。别的代理可能同时在 4393–4396、4398、4399 上跑服务，那些进程一律不碰。跑完也查一下有没有自己留下的无头 Chromium。
  - 只监听本机：预览用 `npx astro preview --port 4397 --host 127.0.0.1`，不绑定 `0.0.0.0`。
- **shell：** 有的环境里 `grep`、`find` 被包了一层 shell 函数、在代理里会失败，所以本计划的命令都写 `command grep`、`command find`。macOS 的 `sed -i` 要写成 `sed -i ''`。不带引号的 heredoc 里不要写反引号。zsh 里变量后面紧跟冒号时写成 `${VAR}:…`（`$R:src` 会被当成 `:s` 修饰符）。
- **每个任务的检查顺序：** `npm run typecheck` → `npx vitest run` → `npm run test:py`（和 CI 版本的 Python，见下） → `npm run build` → E2E 全量 → 题数和措辞的 `command grep`、`papers` 的核对。每一步的预期输出写在任务里。只加单元测试的任务也跑 E2E 全量：它的数字应该不变。本地 E2E 全量大约 4 分钟（规划时 Task 6 后是 4.2 分钟）。机器负载很高时，偶尔有和本计划无关的测试在 `page.goto`、点击或水合上超时；单独重跑那个 spec 能过的，不算失败。
- **依赖：** 不新增任何 npm 或 Python 依赖。
- **日志和备份：** 写进 `.superpowers/sdd/11a-logs/`（`.superpowers/` 已经 gitignore；开始前 `mkdir -p .superpowers/sdd/11a-logs`），不要只放在 `/tmp`。这个目录里已经有规划时演练的日志和快照（`rec/`、`tmpl/`、`work/`、`bak/`、`shots/`、`dl-*`、`*.out`、`*.log`、`bundles/`、几个脚本和三份核对笔记 `facts-scaling.md`、`facts-inference.md`、`facts-stability.md`），不用管，备份文件的名字（`scaling-law.ts.bak`、`training_stability.py.bak` 这样，文件名加 `.bak`）和它们不冲突。
- **测量工具就地运行：** `.superpowers/sdd/tools/measure.mjs`、`pre-scroll.mjs` 在仓库根目录直接 `node .superpowers/sdd/tools/…` 运行，不要拷进仓库根目录。`measure.mjs` 加 `SHOTS=0` 不存截图。
- **Python：** 用 `npm run test:py`，有 `.venv/` 就用里面的 Python。不要往全局 Python 里 `pip install`。只跑一个文件时在后面加路径：`npm run test:py -- solutions/pretraining/test_scaling_laws.py`。`pytest.ini` 的 `addopts` 已经有 `-q`，命令里不要再加 `-q`（两个 `-q` 会把最后的「N passed」那一行也藏掉），变异检查时用 `-q -o addopts=` 换掉它。
  - CI 是 Python 3.13、numpy 2.5.5、pytest 9.2.0、torch 2.15.0。本机有 CI 版本的 venv 时（规划时用的是 `/private/tmp/p8d-t215`，它是指向 `.superpowers/sdd/ci-venv` 的符号链接；不在时用 `ln -sfn "$PWD/.superpowers/sdd/ci-venv" /private/tmp/p8d-t215` 重建，不要改这个 venv），每个任务的完整检查也用它跑一遍 `python -m pytest`；没有就跳过，在报告里说。
  - 做「确认测试抓得住典型的错误」那几步时，先执行 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`，并在命令前加 `PYTHONDONTWRITEBYTECODE=1`：同一秒内改了文件、文件大小又没变时，Python 会用旧的 `.pyc`。加 `-o addopts=` 能看到失败的测试名。
  - 这几步改的文件都还没提交：恢复要靠备份，**不要用 git 的检出或还原命令恢复文件**，那会把同一任务里其他还没提交的修改也一起冲掉。改之前 `cp <文件> .superpowers/sdd/11a-logs/<文件名>.bak`，看完 `cp` 回来，再用 `cmp` 确认和备份一样。
  - 变异检查和完整检查不要同时跑（AnnotatedCode 在构建时读解法文件）。提交前再清一次 `__pycache__`。
- **import 路径：**
  - `src/lib/**` 和 `src/components/viz/**` 用相对路径（`../../lib/scaling-law`、`./load-balance`），因为 Vitest 没有 `@/` 别名；
  - MDX 和 `.astro` 用 `@/`；
  - 解法和测试按模块名 import：`from scaling_laws import …`、`from inference_aware_scaling import …`、`from training_stability import …`。`inference_aware_scaling.py` 和它的测试从同目录的 `scaling_laws.py` 导入，`pytest.ini` 不用改。
- **内容规则：**
  - 界面和正文用中文，技术术语保留英文。只用公开资料，网站对整个互联网公开。使用包容性用语。
  - 新页面的头部：`reviewed: false`、`updated: 2026-12-19`（执行晚于这一天开始时，控制方给出执行的日期，三页一起改）；不用 YAML 锚点和 `<<:` 合并键。被改的已有页面不改 `updated`，也不改 `reviewed`（params-flops、qk-norm 是 `reviewed: true`，保持不变）。
  - YAML 的普通标量（不加引号的字符串）里不能有「空格 + 冒号 + 空格」，也不能以反引号开头（这样的行整行加单引号）。keyPoints 不能以反引号开头，最多 5 条（schema 的上限，规划时第一版写了 6 条，构建失败）；单引号里的 `'` 写成 `''`。
  - `related` 只能指向已经存在的知识点，而且必须双向，最多 8 个。构建检查，`samples.spec.ts` 也查。每个任务结束时都要双向成立。
  - 正文的二级标题只有 `## 直觉`、`## 图示`、`## 推导`、`## 手撕`，按这个顺序（`samples.spec.ts` 查）。「面试追问」和「论文」由页面自动生成。
  - 题目 `id` 用 kebab-case、全站唯一，前缀：`scalelaw-`、`overtrain-`、`stability-`。
  - 题目 `type` ∈ 概念 / 对比 / 计算 / 开放 / 手撕。答案是 Markdown + KaTeX。正文和答案都**不用表格**，用列表。
  - 「对比」题题干以「对照本页「图示」一节，」开头（用「，」不用「：」）：每道对比题都会出现「↑ 回看图示对比」。答案里有一条「在图上看」对着图的读数说。
  - 论文的 `year` 用 arXiv 编号的年份（`2401.00448` 是 2024，不是它发表的会议的年份）。`papers` 里的 arXiv 条目按 id 排序。页面里按 id 引用的论文都进 `papers`（每个页面任务的完整检查里有一条命令核对），没引用的不进。
  - **2026 年 6 月以后的论文（D36）：** 见 Design decision 10。本计划里的内容已经按这个要求写好，照抄即可，不要自行增补数字。
  - keyPoint 写单篇论文的结论时带上 arXiv 号。
  - 全大写缩写（至少两个大写字母）必须已经登记在 `src/data/glossary.ts`，否则构建失败。代码、公式、反引号、链接地址、MDX 组件的属性、论文标题里的不算；头部的 `title`、`summary`、`keyPoints`、`stats` 的 `label` 和题目都要算。本计划不登记新词，见 Design decision 8（规划时 `ST-MoE` 的 `ST` 被构建拒绝过，所以写进反引号）。不带别的字母的罗马数字也算全大写词，构建会拒绝。
  - **写作口径：** 见 Design decision 6。
  - 措辞（4a 终审）：
    - 乘一个小于 1 的数写「乘上 x」或「降到原来的 1/x」；完整检查里的 `command grep` 查的那几种说法都不要写（同一行里先有「少」后有「倍」也会命中，「至少」也算）；倍数写「是它的 x 倍」，不写「比它大 x 倍」；
    - 引用别的页面写「〈页面标题〉那一页」，引用本页写「本页「〈节名〉」一节」，并写清是哪一节、哪一题，不用相对位置指别的题，也不用「一节」指别的页面；
    - 正文里的数学符号放进 `$…$`，代码标识符放进反引号；
    - 一句话里不出现两个全角冒号（页面标题里的冒号也算：本计划的三页「Scaling law：Kaplan、Chinchilla 与怎样拟合」「超过 Chinchilla：推理成本、过训练与下游指标的预测」「训练稳定性：loss spike、z-loss 与输出 logit 发散」，以及引用到的「MoE 负载均衡：辅助损失、z-loss 与 aux-loss-free」「Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT」「RL scaling：ProRL 与 ScaleRL」「norm 的位置：Post-LN、Pre-LN、Sandwich、Peri-LN」各带一个冒号，引用它的那一句里不能再有别的全角冒号，一句只引一个带冒号的标题；params-flops 的指针因此拆成两句，见 Design decision 12）。每个页面任务的完整检查里有一条命令核对新页面整页和已有页面新加的行。
  - 「10c 审核后确认的事实（11a 起照用）」：引了节号、式号、表号、图号的论文，每篇都对照更早的 arXiv 版本（本计划按版本写的见 Design decision 6）；只看了摘要的方法每一句都写「摘要说」；关于图的说法要在所有滑块设置下都成立，不成立就写成立的条件；每个参数都有测试证明它被用到了，Python 里加的断言 TS 孪生里也加；测试的注释只说断言真查了的东西，⚠️ / 💡 放在它解释的那一行代码上；颜色的说法两种主题都成立（写「颜色浓 / 淡」、主色、警示色、灰色、紫色，不写「由浅到深」「越深 / 越浅」）；图里的字照页面的缩写规则；变异的失败数在最后的演练树上重跑过（本计划的数都是这样来的）；人工看一遍要截图看。
  - 「6a」到「10b 审核后确认的事实」照用：图的测试钉住哪一行、哪一条曲线、哪个读数是哪个，交换两行的样式或数据、改标签、滑块标签变了的变异各挂一条测试，E2E 钉住每个滑块的初值和两端的 `aria-valuetext`；阈值判断钉住两边各一个点，每个守卫分支都要跑到；屏幕上的字说代码做的事；有条件的说法保留条件；数要写明设定（模型、规模、token 数、基线、版本）；页面上每个符号都定义并写成 `$…$`，图注也一样；给写作者看的话不要漏进页面；限定词要同步；2026 年 6 月以后的论文 id 不进图注和图里的字（D39）；百分点和百分比分开写；标题、`summary`、`stats`、词条是纯文字（D49）；结论还是推测看论文自己怎么说；理由归给说这句话的论文；指向别页时目标页要真的讲到，而且用目标页自己的说法；答案里的代码块和 AnnotatedCode 在 1280 不横向滚；测试里每个 `max(...)`、`min(...)`、argmin、并列的分支两边都走到；`np.allclose` 和 `isclose` 写 `atol` 时同时写 `rtol=0`；组件测试每一步断言没有 `<!-- -->`；版本相关的库行为不进测试和正文；图的读数和画出来的一致；上界写「不超过」；说明文字里的因果写出来；测试改了，README 和页面跟着改。
  - 引用的页面标题要和页面头部的 `title` 完全一致：本计划的三页、上面列的带冒号的标题，以及「参数量与 FLOPs（6ND）」「QK-norm 与 attention logit 增长」「MoE 细粒度专家与共享专家（DeepSeekMoE）」「Weight Tying 与 Embedding 设计」（规划时用一条脚本核对过，三页引用的 10 个标题都对得上）。
  - 指向还没有的页面和模块（11b、11c 的页面，`optimization`、`distributed`、`evaluation`）只写纯文字，不加链接。
  - 手机上的行内代码：正文里不要写很长的行内代码。`smoke.spec.ts` 在 390 宽下检查每一页有没有横向溢出。
  - 公式宽度（5c 的教训）：1280 宽下不能有被截断的公式；不要用 `\qquad` 把两个式子连成一行；答案里的公式要短；公式里的中文 `\text{…}` 也算宽度；量每个 display 的余量是不是负的，不要只看能不能滚动。新页面在 390 上不能有滚动的公式，放不下的用 `aligned` 拆成两行，不要缩字号。
  - 代码块宽度（7c、8a 的教训）：答案里的代码块和 AnnotatedCode 在 1280 上不能横向滚动（`scrollWidth − clientWidth ≤ 0`），注释写短、不要对齐注释，长的一行拆成两行；每个页面任务的量宽度一步用 `pre-scroll.mjs` 核对。
  - MDX 里组件属性不能出现 `>`（例如 `=>`、`->`）。正文里 `$…$` 以外不要写 `{`、`}`：MDX 会把花括号当成 JS 表达式，构建报 `ReferenceError`。
  - `Callout` 的 `type` 只有 `warn`、`ask`、`ok` 三种。
- **代码：**
  - 手撕代码用 `# @step:n`、`# @hl:key`、`# @region:main` / `# @endregion` 标记（`@region` 没有 `@endregion` 时构建报「region "main" is never closed」）；⚠️ 和 💡 的注释各占一行。
  - 一个页面里的 `data-hl` key 不重复（三页的 key 见「联动 key」）。
- **图：**
  - 颜色只用 `src/styles/tokens.css` 的变量。文字只用 `--text`、`--text-2`、`--accent`、`--warn-text`。三张图的字都不压在主色、警示色的块上（条形、圆点不写字）。`tests/unit/contrast.test.ts` 不用改。
  - CSS 只追加到 `src/styles/viz.css` 末尾，不改已有规则。类名前缀：`slx__`（Task 1）、`icx__`（Task 3）、`zlx__`（Task 5）。
  - HTML 元素（读数的行）要能高亮，就在自己那一节里写 `[data-hl-on]` 的规则；SVG 元素用全站的通用规则（`--link-hl` 的描边），或在自己那一节里另写。
  - 要接鼠标的 SVG 元素不要 `fill: none` 又没有描边：细线另画一条透明的粗线接指针（`ScalingLawExplorer`、`InferenceCostExplorer` 的曲线）；宽度为 0 的元素 Playwright 当作看不见、悬停会超时，所以 `ZLossExplorer` 的 $\log Z$ 画成一个 2 宽的矩形，外面套一个 10 宽的透明矩形接指针（规划时第一版是 `<line>`，E2E 悬停超时）；看起来能点、其实没有响应的元素设 `pointer-events: none`（文字、刻度、16 条短竖线）。
  - SVG 里的文字宽度要实测（D43）：三张图的 spec 都用 `getBBox` 查文字不出画板、图例不相互压住。
  - React 组件里相邻的文字节点之间，`renderToStaticMarkup` 会插入 `<!-- -->`：一段文字里有变量时，用一个模板字符串写成一个文字节点，或者把变量放进自己的元素（组件已经这样写了）。
  - 组件单元测试用 `renderToStaticMarkup`。E2E 只用 `toHaveText` / `toContainText` / 计数 / 属性 / 计算样式断言，不比较 HTML。
  - 手机上的点击：E2E 在 390 的项目里用 `tap`，不用 `click`（`viz-helpers.ts` 的 `point()` 已经这样做）。手机上点同一个 key 第二次会取消高亮，所以两个目标之间重新打开页面；点的目标不能被别的字或固定的页头挡住。Explorable 用 `hydrate()` 等水合以后再操作。
  - 测试要能区分方案：每个任务的「确认测试抓得住典型的错误」一步写了换一种实现时应该失败的测试（brief 点名的几种都在：算力最优的指数写反或 $G$ 里 $\alpha$、$\beta$ 写反，$C = 6ND$ 写成 $2ND$ 或 $ND$，`IsoFLOP` 的最低点取网格上的点或抛物线拟合在 $N$ 上，幂律在线性空间里拟合或丢了 $E$；推理每 token 按 $6N$ 算或丢了训练那一项；z-loss 写成 $c_z\log Z$、梯度丢了 2、$\log Z$ 或 softmax，log-sum-exp 不减最大值、交叉熵用没减最大值的指数算，BF16 的间距用 FP16 的 10 位尾数或指数差 1；spike 检测拿上一步的 loss 比而不是指数移动平均，回到错的 checkpoint 或不跳过 batch；图里每一行、每条曲线、每个读数的对调和滑块标签的改动）。
  - 每张图都要在 1280×800 和 390×844 下、亮色和暗色主题下各看一遍（Task 2、4、6 的「人工看一遍」）。
- **修改已有文件：** 每处修改都写成「原文 / 改成」两个代码块。
  - 原文在文件里恰好出现一次，可能只是一行里的一段（例如 README 的长段落、答案里的一句）。
  - 代码块末尾的换行只是排版，不算在原文里；原文是一整句时，替换只换这一句。
  - 用编辑工具做精确替换，不要凭印象重写整段。
  - 「末尾追加（前面空一行）」是在文件末尾先加一个空行，再加代码块的内容和一个换行（代码块的第一行不是空行）。
  - 原文是 11a 之前就有的那些，对不上时按「依赖已有页面的原文」一节处理。
- **网址：** 线上地址是 `/llm-knowledge/<module>/<id>/`，本地 preview 的 base 是 `/`。E2E 里写相对路径（`pretraining/scaling-laws/`）。
- **分支与提交：** 在 `plan-11a-scaling-stability` 分支上工作，每个任务一个提交，提交信息逐字使用任务里给的。`git add` 只加任务里列出的文件（不要 `git add -A`；`node_modules` 可能是符号链接）。git 的用户名和 noreply 邮箱已经配好，不要改 git config。不要 push、不要合并，由控制方合并和部署。
- **评审快照：** 评审要拷一份树时，`node_modules` 用 `cp -cR` 克隆，不要软链（「7a 审核后确认的事实」）；同时跑的两个评审用不同端口。

---

## File Structure

| 文件 | 职责 | 任务 |
|---|---|---|
| `src/lib/scaling-law.ts`（新，Task 3 末尾追加）、`src/components/viz/ScalingLawExplorer.tsx`、`tests/unit/scaling-law.test.tsx`（新） | 玩具的参数化 loss、闭式最优解、`IsoFLOP` 取点和抛物线、斜率的最小二乘，scaling-laws 的 Explorable | 1 |
| `src/styles/viz.css`（末尾追加） | `slx__`、`icx__`、`zlx__` 各一节 | 1、3、5 |
| `solutions/pretraining/scaling_laws.py` + `test_scaling_laws.py`（新） | 同一套公式（NumPy），加上在对数空间里拟合带偏移的幂律 | 2 |
| `src/content/topics/pretraining/scaling-laws.mdx`、`tests/e2e/scaling-laws.spec.ts`（新；Task 4、6 改 `related`、加一句和断言） | 知识点内容和 E2E；本模块的记号 | 2 |
| `src/content/topics/transformer/params-flops.mdx`、`src/content/topics/architectures/moe-fine-grained-shared.mdx`、`src/content/topics/alignment-rl/rl-scaling.mdx`（改） | 指针，`related` 加 scaling-laws（rl-scaling 只加指针） | 2 |
| `src/lib/scaling-law.ts`（末尾追加）、`src/components/viz/InferenceCostExplorer.tsx`、`tests/unit/inference-cost.test.tsx`（新） | loss 固定时的 $D(N)$、总算力、Chinchilla 的点和二分求最省的 $N$，inference-aware-scaling 的 Explorable | 3 |
| `solutions/pretraining/inference_aware_scaling.py` + `test_inference_aware_scaling.py`（新） | 同一套求解（纯 Python），用 Sardana 等的系数复现他们的例子 | 4 |
| `src/content/topics/pretraining/inference-aware-scaling.mdx`、`tests/e2e/inference-aware-scaling.spec.ts`（新） | 知识点内容和 E2E | 4 |
| `src/lib/z-loss.ts`、`src/components/viz/ZLossExplorer.tsx`、`tests/unit/z-loss.test.tsx`（新） | 16 个 logit 的 log-sum-exp、交叉熵、z-loss、两种梯度、BF16 的指数和间距，training-stability 的 Explorable | 5 |
| `solutions/pretraining/training_stability.py` + `test_training_stability.py`（新） | 同一套公式（CPU 上的 PyTorch），加上 `SpikeGuard` 和回滚的训练循环 | 6 |
| `src/content/topics/pretraining/training-stability.mdx`、`tests/e2e/training-stability.spec.ts`（新） | 知识点内容和 E2E | 6 |
| `src/content/topics/transformer/qk-norm.mdx`、`src/content/topics/architectures/moe-load-balancing.mdx`（改） | 一句指针、`related` 加 training-stability | 6 |
| `README.md`（改） | 图组件、联动 key、现有的解法 | 1–6 |

## 预期的数字

**基线：** 规划时在 `09c4035` 的拷贝上跑了一遍完整检查：typecheck 退出码 0、Vitest 119 个文件 1032 个测试、pytest 899（本机的 Python 和 CI 版本的 venv 一样）、98 页（97 个 `index.html` 加 404）、E2E `1379 passed`、`11 skipped`、题库 443 道（概念 137、对比 82、计算 73、开放 84、手撕 67），首页「预训练」的卡片是灰色的「待补充」，「手撕代码」是「77 个知识点 · 72 题」，「RL 基础」「RL Gym / 环境」都是「10 个知识点 · 53 题」。和「10c 决定」里的终态一样。

> 分支在 11a 开始前如果又有提交改了测试的个数，下表每一格按同样的差值平移；**增量**（最后一列）不变。开始前先跑一次完整检查，记下实际的基线。

每个任务结束时：

| 任务结束后 | Vitest（文件 / 测试） | pytest | 页面 | E2E passed / skipped | 题库 | 增量从哪来 |
|---|---|---|---|---|---|---|
| 开始前（`09c4035`） | 119 / 1032 | 899 | 98 | 1379 / 11 | 443 | — |
| Task 1 | 120 / 1045 | 899 | 98 | 1379 / 11 | 443 | `scaling-law.test.tsx` 13 个 |
| Task 2 | 120 / 1045 | 910 | 100 | 1393 / 11 | 449 | `test_scaling_laws.py` 11 个；`scaling-laws.spec.ts` 6 个 × 2 个项目 + samples 2 个；模块页和知识点各 1 页 |
| Task 3 | 121 / 1060 | 910 | 100 | 1393 / 11 | 449 | `inference-cost.test.tsx` 15 个 |
| Task 4 | 121 / 1060 | 922 | 101 | 1407 / 11 | 454 | `test_inference_aware_scaling.py` 12 个；`inference-aware-scaling.spec.ts` 6 × 2 + 2 |
| Task 5 | 122 / 1077 | 922 | 101 | 1407 / 11 | 454 | `z-loss.test.tsx` 17 个 |
| Task 6 | 122 / 1077 | 932 | 102 | 1421 / 11 | 460 | `test_training_stability.py` 10 个；`training-stability.spec.ts` 6 × 2 + 2 |

表里的数是在演练树上逐个任务跑完整检查得到的（两种 Python 的 pytest 都跑了；Task 6 的完整检查里 E2E 是 4.2 分钟）。重放树的六个任务的树和演练树逐字节相同，Task 6 后在重放树上又跑了一遍完整检查，数和表一样（见「Self-review」）。

skipped 一直是 11：新的 spec 不写只在一个项目里跑的 `test.skip`。被改的 spec 只有 `scaling-laws.spec.ts`（Task 4、6 各改一个 `related` 的断言），个数不变。

**站点级的数字：**
- 题库：Task 2 后 449 道（概念 139、对比 83、计算 74、开放 85、手撕 68），Task 4 后 454 道（141、84、75、86、68），Task 6 后 460 道（概念 142、对比 85、计算 76、开放 88、手撕 69）。11a 加了 17 道：scaling-laws 6（概念 2，对比、计算、开放、手撕各 1）、inference-aware-scaling 5（概念 2，对比、计算、开放各 1）、training-stability 6（开放 2，概念、对比、计算、手撕各 1）。
- 首页卡片：「预训练」从灰色的「待补充」到 Task 2 后「1 个知识点 · 6 题」、Task 4 后「2 个知识点 · 11 题」、Task 6 后「3 个知识点 · 17 题」；「手撕代码」从「77 个知识点 · 72 题」到 Task 2 后「78 个知识点 · 73 题」、Task 4 后「79 个知识点 · 73 题」、Task 6 后「80 个知识点 · 74 题」；其他模块不变。
- 模块页 `/pretraining/`：Task 2 起出现，Task 6 后 3 张卡片，按 order 排；三页都写「含手撕」（scaling-laws、training-stability「6 道面试题 · 含手撕」，inference-aware-scaling「5 道面试题 · 含手撕」）。
- E2E 里的这些数字由 `tests/e2e/content.ts` 在测试时读 `src/content` 算出，不用手改测试；Task 2、4、6 的完整检查用 `command grep` 核对一次题数。

---

## Tasks

### Task 1: scaling-laws 的 Explorable（`ScalingLawExplorer`）

**推荐模型：** standard（公式都是闭式的，取点和拟合是固定网格上的最小二乘；测试锁的读数和 Task 2 的 Python 逐个一致）

**Files:**
- Create: `src/lib/scaling-law.ts`、`src/components/viz/ScalingLawExplorer.tsx`、`tests/unit/scaling-law.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `slx__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`Explorable`（`label`、`params`、`children(values)`）、`Board`。
- Produces：
  - `src/lib/scaling-law.ts`（本任务写的前半，Task 3 在末尾追加后半）：`SL_E`（2）、`SL_HALF`（0.5）、`SL_N0`（$10^9$）、`SL_D0`（$10^{10}$）、`SL_EXPS`（0.15 到 0.50 的 8 档）、`SL_EXP_INIT`（3，即 0.30）、`SL_BUDGETS`（$6\times10^{18}$ 到 $6\times10^{21}$）、`SL_BUDGET_LABEL`、`SL_GRID`（`K0` 24、`K1` 48、`STEP` 0.25、`HALF` 3）、`SlParams`、`slParams(alpha, beta)`、`slLoss(p, N, D)`、`slOptimal(p, C)`（`{ N, D, a, b, G }`）、`slIsoflopPoints(p, C)`（`{ logN, loss }`，7 个点）、`slParabolaVertex(xs, ys)`（开口向下或点数不够时抛错）、`slFitSlope(xs, ys)`、`SlVertex`、`SlStats`、`slStats(alpha, beta)`（`points`、`vertices`、`slope`、`a`、`fit`）、`slFmt(x, digits = 3)`、`slSig(x)`、`SLX`、`SLX_RANGE`、`slxX(logN)`、`slxY(loss)`、`slxCX(logC)`、`slxCY(logN)`（超出范围时抛错）、`slxCurve(p, C, x0, x1)`。
  - `src/components/viz/ScalingLawExplorer.tsx`：默认导出 `ScalingLawExplorer`（页面里用 `client:visible`），两个滑块依次是「α（参数量那一项的指数）」「β（数据量那一项的指数）」，`aria-valuetext` 是两位小数；具名导出 `ScalingLawPlot({ alpha, beta })`。`div.slx[data-alpha][data-beta]` 里：四个 `g.slx__curve.slx__c.slx__c--{i}[data-hl="loss"]`（`path.slx__line` 和透明的 `path.slx__hit`），每个预算 7 个小点 `circle.slx__pt`，上下两图各 4 个顶点 `circle.slx__vtx[data-hl="iso"][data-c]`，下图的 `g.slx__fit[data-hl="fit"]`；两行图例 `text.slx__name`；读数 `p.slx__row[data-hl]`（`fit`、`opt`、`iso`），`b[data-v="slope"|"a"|"tpp-0"…"tpp-3"]`；图下 `p.slx__note`。
  - 联动 key：`loss`、`iso`、`fit`、`opt`。Task 2 的 `scaling_laws.py` 用同样的四个 key（`chinchilla_loss`、`isoflop_minimum`、`fit_power_law` 的 return 和 `compute_optimal` 里算指数的一行）。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/scaling-law.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import ScalingLawExplorer, { ScalingLawPlot } from '../../src/components/viz/ScalingLawExplorer';
import {
  SL_BUDGET_LABEL,
  SL_BUDGETS,
  SL_E,
  SL_EXPS,
  SL_GRID,
  SLX,
  SLX_RANGE,
  slFitSlope,
  slFmt,
  slIsoflopPoints,
  slLoss,
  slOptimal,
  slParabolaVertex,
  slParams,
  slSig,
  slStats,
  slxCurve,
  slxCX,
  slxCY,
  slxX,
  slxY,
} from '../../src/lib/scaling-law';

const render = (alpha: number, beta: number) => renderToStaticMarkup(<ScalingLawPlot alpha={alpha} beta={beta} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const readouts = (html: string) => ['slope', 'a', 'tpp-0', 'tpp-1', 'tpp-2', 'tpp-3'].map((k) => v(html, k));
/** 10px 的字：汉字和全角标点约 10px，其他字符按 6px 估 */
const textW = (s: string) => [...s].reduce((w, c) => w + (/[\u3000-\u9fff\uff00-\uffef]/.test(c) ? 10 : 6), 0);
const ALL = SL_EXPS.flatMap((a) => SL_EXPS.map((b) => [a, b] as const));

/** 在 C = 6ND 上对 log₁₀ N 做细网格搜索，和闭式解对照 */
function bruteOptimal(alpha: number, beta: number, C: number): number {
  const p = slParams(alpha, beta);
  let best = { x: 0, y: Infinity };
  for (let x = 5; x <= 13; x += 1e-4) {
    const N = 10 ** x;
    const y = slLoss(p, N, C / (6 * N));
    if (y < best.y) best = { x, y };
  }
  return best.x;
}

describe('the toy loss and the closed-form optimum', () => {
  it('A and B make each term 0.5 at N = 10⁹ and D = 10¹⁰, above E = 2', () => {
    for (const [a, b] of [[0.3, 0.3], [0.15, 0.5], [0.5, 0.2]] as const) {
      const p = slParams(a, b);
      expect(slLoss(p, 1e9, 1e10)).toBeCloseTo(3, 12);
      expect(p.A).toBeCloseTo(0.5 * 1e9 ** a, 6);
      expect(p.B).toBeCloseTo(0.5 * 1e10 ** b, 6);
    }
    const p = slParams(0.3, 0.4);
    // 参数量大 10 倍，参数那一项乘上 10^(−0.3)；数据量大 10 倍，数据那一项乘上 10^(−0.4)
    expect(slLoss(p, 1e10, 1e10)).toBeCloseTo(2.5 + 0.5 * 10 ** -0.3, 12);
    expect(slLoss(p, 1e9, 1e11)).toBeCloseTo(2.5 + 0.5 * 10 ** -0.4, 12);
    expect(SL_E).toBe(2);
    // 指数、N、D、C 都要是正数，每个守卫各查一次
    expect(() => slParams(0, 0.3)).toThrow();
    expect(() => slParams(0.3, 0)).toThrow();
    expect(() => slLoss(p, 0, 1e10)).toThrow();
    expect(() => slLoss(p, 1e9, 0)).toThrow();
    expect(() => slOptimal(p, 0)).toThrow();
  });

  it('the closed form spends C = 6ND, meets the first-order condition αA/N^α = βB/D^β and matches a grid search', () => {
    for (const [a, b] of [[0.3, 0.3], [0.15, 0.5], [0.5, 0.15], [0.34, 0.28]] as const) {
      const p = slParams(a, b);
      for (const C of SL_BUDGETS) {
        const o = slOptimal(p, C);
        expect(6 * o.N * o.D).toBeCloseTo(C, -Math.log10(C) + 9);
        expect((a * p.A) / o.N ** a / ((b * p.B) / o.D ** b)).toBeCloseTo(1, 10);
        expect(Math.log10(o.N)).toBeCloseTo(bruteOptimal(a, b, C), 3);
        expect(o.a + o.b).toBeCloseTo(1, 14);
        expect(o.a).toBeCloseTo(b / (a + b), 14);
      }
    }
  });

  it('α = β gives a = b = 1/2 and ten tokens per parameter at every budget; the larger exponent wins', () => {
    const o = slOptimal(slParams(0.3, 0.3), 6e20);
    expect([o.a, o.b]).toEqual([0.5, 0.5]);
    // G = (A/B)^(1/(2α)) = (N₀/D₀)^(1/2)，N = (0.1 · 10²⁰)^(1/2)
    expect(o.G).toBeCloseTo(Math.sqrt(0.1), 12);
    expect(Math.log10(o.N)).toBeCloseTo(9.5, 12);
    expect(o.D / o.N).toBeCloseTo(10, 10);
    // β 大（数据那一项降得快）时多花在参数上：a = β/(α + β) > 1/2
    expect(slOptimal(slParams(0.15, 0.5), 6e20).a).toBeCloseTo(0.5 / 0.65, 14);
    expect(slOptimal(slParams(0.5, 0.15), 6e20).a).toBeCloseTo(0.15 / 0.65, 14);
    // G 里的 α、β 写反了，α ≠ β 时 N 就不对
    expect(Math.log10(slOptimal(slParams(0.15, 0.5), 6e20).N)).toBeCloseTo(bruteOptimal(0.15, 0.5, 6e20), 3);
    expect(Math.log10(slOptimal(slParams(0.15, 0.5), 6e20).N)).toBeCloseTo(8.9648, 3);
  });
});

describe('IsoFLOP and the fits', () => {
  it('each budget samples log N every quarter decade with D = C/(6N), and keeps the lowest point and three on each side', () => {
    expect([SL_GRID.K0 * SL_GRID.STEP, SL_GRID.K1 * SL_GRID.STEP, SL_GRID.HALF]).toEqual([6, 12, 3]);
    const p = slParams(0.3, 0.3);
    const pt = slIsoflopPoints(p, 6e20);
    expect(pt.logN).toEqual([8.75, 9, 9.25, 9.5, 9.75, 10, 10.25]);
    // 中间那个点：N = 10^9.5、D = 10^10.5，两项各是 0.5 · 10^(−0.15)
    expect(pt.loss[3]).toBeCloseTo(2 + 10 ** -0.15, 12);
    expect(pt.loss[0]).toBeCloseTo(2 + 0.5 * 10 ** (-0.3 * -0.25) + 0.5 * 10 ** (-0.3 * 1.25), 12);
    expect(Math.min(...pt.loss)).toBe(pt.loss[3]);
    for (const [a, b] of ALL)
      for (const C of SL_BUDGETS) {
        const q = slIsoflopPoints(slParams(a, b), C);
        expect(q.logN.length).toBe(7);
        expect(Math.min(...q.loss)).toBe(q.loss[3]);
      }
    // α = β 时顶点的 log N 是 log(C/6)/2 − 1/2：最低的格点离网格的两头正好 3 格时还能取，再近一格就抛错
    expect(slIsoflopPoints(p, 6 * 10 ** 14.5).logN[0]).toBe(6);
    expect(() => slIsoflopPoints(p, 6e14)).toThrow();
    expect(slIsoflopPoints(p, 6 * 10 ** 23.5).logN[6]).toBe(12);
    expect(() => slIsoflopPoints(p, 6e24)).toThrow();
  });

  it('the parabola vertex is exact on a parabola, in log N, wherever the points sit', () => {
    const xs = [7.1, 7.4, 7.6, 8.0, 8.3];
    expect(slParabolaVertex(xs, xs.map((x) => 3 * (x - 7.7) ** 2 + 2))).toBeCloseTo(7.7, 12);
    expect(slParabolaVertex([0, 1, 2], [4, 1, 0])).toBeCloseTo(2, 12);
    expect(() => slParabolaVertex([0, 1, 2], [0, 1, 0])).toThrow();
    expect(() => slParabolaVertex([0, 1], [1, 0])).toThrow();
    // 曲线不是抛物线、α ≠ β 时顶点不落在网格点上
    const st = slStats(0.15, 0.5);
    expect(st.vertices.map((x) => x.logN.toFixed(4))).toEqual(['7.3724', '8.1402', '8.9083', '9.6767']);
  });

  it('the slope is a least-squares fit of the four vertices, close to β/(α + β) for every slider setting', () => {
    expect(slFitSlope([1, 2, 3, 4], [3, 5, 7, 9])).toBeCloseTo(2, 14);
    // 不是两端连线的斜率（那是 4/3）
    expect(slFitSlope([0, 1, 2, 3], [0, 2, 1, 4])).toBeCloseTo(1.1, 14);
    expect(() => slFitSlope([1], [1])).toThrow();
    for (const [a, b] of ALL) {
      const st = slStats(a, b);
      expect(Math.abs(st.slope - b / (a + b)), `${a} ${b}`).toBeLessThan(0.0012);
      st.vertices.forEach((x, i) => expect(6 * x.N * x.D).toBeCloseTo(SL_BUDGETS[i], -Math.log10(SL_BUDGETS[i]) + 9));
    }
  });

  it('the readouts at the start, at both corners and in between', () => {
    expect(readouts(render(0.3, 0.3))).toEqual(['0.500', '0.500', '10.0', '10.0', '10.0', '10.0']);
    expect(readouts(render(0.15, 0.5))).toEqual(['0.768', '0.769', '1799', '524', '153', '44.3']);
    expect(readouts(render(0.5, 0.15))).toEqual(['0.232', '0.231', '0.0556', '0.191', '0.655', '2.26']);
    expect(readouts(render(0.3, 0.4))).toEqual(['0.571', '0.571', '34.1', '24.4', '17.7', '12.7']);
    expect(readouts(render(0.4, 0.3))).toEqual(['0.429', '0.429', '2.93', '4.10', '5.66', '7.85']);
    expect(readouts(render(0.15, 0.15))).toEqual(['0.500', '0.500', '10.0', '10.0', '10.0', '10.0']);
    expect([slSig(1799.4), slSig(44.29), slSig(0.05556), slSig(10)]).toEqual(['1799', '44.3', '0.0556', '10.0']);
  });
});

describe('the plot', () => {
  it('four IsoFLOP curves over the sampled range, shaded by budget, with seven models and a vertex each', () => {
    for (const [a, b] of ALL) expect(render(a, b)).not.toContain('<!--');
    const html = render(0.15, 0.5);
    const p = slParams(0.15, 0.5);
    const st = slStats(0.15, 0.5);
    const curves = [...html.matchAll(/<g class="slx__curve slx__c slx__c--(\d)" data-hl="loss" data-c="(\d)"><path class="slx__line" d="([^"]+)"><\/path><path class="slx__hit" d="([^"]+)"><\/path><\/g>/g)];
    expect(curves.map((m) => [m[1], m[2]])).toEqual([['0', '0'], ['1', '1'], ['2', '2'], ['3', '3']]);
    curves.forEach((m, i) => {
      expect(m[3]).toBe(m[4]);
      expect(m[3]).toBe(slxCurve(p, SL_BUDGETS[i], st.points[i].logN[0], st.points[i].logN[6]));
      expect(m[3].split(' ')[0]).toBe(`M${slxX(st.points[i].logN[0])},${slxY(st.points[i].loss[0])}`);
    });
    const dots = [...html.matchAll(/<g class="slx__pts" data-c="(\d)">((?:<circle class="slx__pt"[^>]*><\/circle>)+)<\/g>/g)];
    expect(dots.length).toBe(4);
    dots.forEach((m, i) => {
      const cs = [...m[2].matchAll(/cx="([\d.]+)" cy="([\d.]+)" r="1.6"/g)].map((c) => [Number(c[1]), Number(c[2])]);
      expect(cs).toEqual(st.points[i].logN.map((x, j) => [slxX(x), slxY(st.points[i].loss[j])]));
    });
    const top = [...html.matchAll(/<circle class="slx__vtx" cx="([\d.]+)" cy="([\d.]+)" r="3.5" data-hl="iso" data-c="(\d)"><\/circle>/g)].map((m) => m.slice(1).map(Number));
    expect(top.length).toBe(8);
    st.vertices.forEach((x, i) => {
      expect(top[i]).toEqual([slxX(x.logN), slxY(slLoss(p, x.N, x.D)), i]);
      expect(top[4 + i]).toEqual([slxCX(Math.log10(SL_BUDGETS[i])), slxCY(x.logN), i]);
    });
    // 小的预算在左上，大的在右下
    expect(top[0][0]).toBeLessThan(top[3][0]);
    expect(top[0][1]).toBeLessThan(top[3][1]);
  });

  it('the fitted line runs from the smallest budget to the largest with the fitted slope through the mean point', () => {
    const st = slStats(0.15, 0.5);
    const html = render(0.15, 0.5);
    const m = /<g class="slx__fit" data-hl="fit"><path class="slx__line" d="M([\d.]+),([\d.]+) L([\d.]+),([\d.]+)"><\/path><path class="slx__hit" d="([^"]+)"><\/path><\/g>/.exec(html)!;
    const [x0, y0, x1, y1] = m.slice(1, 5).map(Number);
    expect(x0).toBe(slxCX(Math.log10(6e18)));
    expect(x1).toBe(slxCX(Math.log10(6e21)));
    // 像素的斜率换回 log N 对 log C：横轴 3.5 个数量级 280px，纵轴 4 个数量级 80px
    const slope = ((y0 - y1) / 80) * 4 / (((x1 - x0) / 280) * 3.5);
    expect(slope).toBeCloseTo(st.slope, 2);
    expect(m[5]).toBe(`M${x0},${y0} L${x1},${y1}`);
    // α = β 时直线正好过四个顶点
    const h = render(0.3, 0.3);
    const f = /<g class="slx__fit" data-hl="fit"><path class="slx__line" d="M([\d.]+),([\d.]+) L([\d.]+),([\d.]+)"/.exec(h)!.slice(1).map(Number);
    expect([f[1], f[3]]).toEqual([slxCY(8.5), slxCY(10)]);
  });

  it('the legends, the ticks and the label say what is drawn', () => {
    const html = render(0.3, 0.3);
    expect([...html.matchAll(/<text class="slx__name"[^>]*>([^<]*)</g)].map((m) => m[1])).toEqual(['算力 C：', ...SL_BUDGET_LABEL, 'IsoFLOP 的最低点', '最小二乘拟合的直线']);
    expect(SL_BUDGET_LABEL).toEqual(['6×10¹⁸', '6×10¹⁹', '6×10²⁰', '6×10²¹']);
    expect([...SL_BUDGETS]).toEqual([6e18, 6e19, 6e20, 6e21]);
    // 图例的每一段短线和曲线是同一个 class，颜色浓淡一样
    expect([...html.matchAll(/<g class="slx__c slx__c--(\d)"><line class="slx__line"/g)].map((m) => m[1])).toEqual(['0', '1', '2', '3']);
    expect(html).toMatch(/<g class="slx__key" data-hl="loss"><text class="slx__name"[^>]*>算力 C：<\/text><g class="slx__c slx__c--0">/);
    expect(html).toMatch(/<g class="slx__key" data-hl="iso"><circle class="slx__vtx"[^>]*><\/circle><text class="slx__name"[^>]*>IsoFLOP 的最低点</);
    expect(html).toMatch(/<g class="slx__key slx__key--fit" data-hl="fit"><line class="slx__line"[^>]*><\/line><text class="slx__name"[^>]*>最小二乘拟合的直线</);
    expect([...html.matchAll(/<text class="slx__tick"[^>]*>([^<]*)</g)].map((m) => m[1])).toEqual([
      '2', '3', '4', 'loss', '10⁷', '10⁸', '10⁹', '10¹⁰', '10¹¹', '参数量 N',
      '10⁸', '10⁹', '10¹⁰', '10¹¹', '最低点的 N', '10¹⁹', '10²⁰', '10²¹', '10²²', '算力 C（FLOPs）',
    ]);
    expect(html).toContain('aria-label="α = 0.30、β = 0.30：IsoFLOP 最低点拟合的斜率 0.500，闭式解 β/(α + β) = 0.500"');
    expect(render(0.15, 0.5)).toContain('aria-label="α = 0.15、β = 0.50：IsoFLOP 最低点拟合的斜率 0.768，闭式解 β/(α + β) = 0.769"');
    expect(render(0.15, 0.5)).toContain('data-alpha="0.15" data-beta="0.50"');
  });

  it('the readouts light with their marks: loss, iso, fit and opt', () => {
    const html = render(0.3, 0.3);
    expect(count(html, /data-hl="loss"/g)).toBe(4 + 1);
    expect(count(html, /data-hl="iso"/g)).toBe(8 + 1 + 1);
    expect(count(html, /data-hl="fit"/g)).toBe(1 + 1 + 1);
    expect(count(html, /data-hl="opt"/g)).toBe(1);
    expect(count(html, /data-hl="/g)).toBe(19);
    expect([...html.matchAll(/<p class="slx__row" data-hl="(\w+)">/g)].map((m) => m[1])).toEqual(['fit', 'opt', 'iso']);
    expect(html).toContain('最低点的 log N 对 log C 拟合的斜率：<b data-v="slope">');
    expect(html).toContain('闭式解的指数 a = β/(α + β)：<b data-v="a">');
    expect(html).toContain('最低点的每参数 token 数（算力从小到大）：<span><b data-v="tpp-0">10.0</b></span><span>、<b data-v="tpp-1">');
  });

  it('every mark stays inside its plot for every slider setting, and the legends do not run into each other', () => {
    for (const [a, b] of ALL) {
      const st = slStats(a, b);
      for (const pt of st.points) {
        expect(pt.logN[0]).toBeGreaterThanOrEqual(SLX_RANGE.N[0]);
        expect(pt.logN[6]).toBeLessThanOrEqual(SLX_RANGE.N[1]);
        expect(Math.max(...pt.loss)).toBeLessThanOrEqual(SLX_RANGE.L[1]);
      }
      // 下图左上角写着「最低点的 N」，顶点和直线都在它下面
      for (const x of st.vertices) expect(slxCY(x.logN)).toBeGreaterThan(SLX.TOP2 + 12);
    }
    const key1 = 4 + 46 + 70 * 3 + 18 + textW('6×10²¹');
    expect(4 + textW('算力 C：')).toBeLessThanOrEqual(4 + 46);
    expect(18 + textW('6×10¹⁸')).toBeLessThan(70);
    expect(key1).toBeLessThanOrEqual(SLX.W);
    expect(SLX.X0 + 14 + textW('IsoFLOP 的最低点')).toBeLessThan(SLX.X0 + 134);
    expect(SLX.X0 + 152 + textW('最小二乘拟合的直线')).toBeLessThanOrEqual(SLX.W);
    expect(SLX.TOP + SLX.PH + 25).toBeLessThan(183 - 4);
    expect(SLX.TOP2 + SLX.PH2 + 25).toBeLessThanOrEqual(SLX.H - 4);
    expect(() => slxX(6.4)).toThrow();
    expect(() => slxY(4.6)).toThrow();
    expect(() => slxCX(22.1)).toThrow();
    expect(() => slxCY(6.9)).toThrow();
  });

  it('the explorable starts at α = β = 0.30', () => {
    const html = renderToStaticMarkup(<ScalingLawExplorer />);
    expect(html).not.toContain('<!--');
    expect(html).toContain('data-alpha="0.30" data-beta="0.30"');
    expect(SL_EXPS.map((x) => slFmt(x, 2))).toEqual(['0.15', '0.20', '0.25', '0.30', '0.35', '0.40', '0.45', '0.50']);
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((m) => m[1])).toEqual(['0.30', '0.30']);
    expect([...html.matchAll(/<span>([^<]*)<\/span><input type="range" min="(\d)" max="(\d)"/g)].map((m) => m.slice(1).join(' '))).toEqual(['α（参数量那一项的指数） 0 7', 'β（数据量那一项的指数） 0 7']);
    expect(html).toContain('A、B 取成 N = 10⁹、D = 10¹⁰ 时两项各是 0.5');
    expect(html).toContain('玩具 loss 的两个指数：拖动 α 和 β');
  });
});
```

数字都能手算。$\alpha = \beta$ 时 $a = b = 1/2$，$G = (A/B)^{1/(2\alpha)} = (10^{9\alpha}/10^{10\alpha})^{1/(2\alpha)} = 10^{-1/2}$，$N_{\text{opt}} = 10^{-1/2}\sqrt{C/6}$、$D_{\text{opt}} = 10^{1/2}\sqrt{C/6}$，所以每参数正好 10 个 token，和预算无关。网格在 $\log_{10} N$ 上每 1/4 取一点，顶点由抛物线拟合给出、不落在网格上；初值时四个预算的斜率是 0.500。$\alpha = 0.15$、$\beta = 0.50$ 时 $a = 0.769$，拟合的斜率 0.768。Task 2 的 pytest 用 NumPy 算出同样的数。每个守卫都有一个刚好抛错的点：指数、$N$、$D$、$C$ 是 0，抛物线开口向下或点数不够，图外的坐标。所有 $\alpha$、$\beta$ 的渲染结果和整个 Explorable 的渲染结果里都没有注释节点（`<!--`），测试都查。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/scaling-law.test.tsx`
Expected：`Test Files  1 failed (1)`，`Error: Cannot find module '../../src/components/viz/ScalingLawExplorer'`（或 `../../src/lib/scaling-law`）。

- [ ] **Step 3: 玩具和拟合**

新建 `src/lib/scaling-law.ts`：

```ts
/**
 * scaling-laws 页 Explorable 的数据：玩具的参数化 loss 𝓛(N, D) = E + A/N^α + B/D^β，四个算力预算的 IsoFLOP 曲线和最低点，
 * 最低点的 log N 对 log C 拟合的斜率，闭式解的指数 a = β/(α + β)。N 是总参数量，D 是训练 token 数，算力 C = 6ND。
 * E = 2；A、B 取成 N = 10⁹、D = 10¹⁰ 时两项各是 0.5，即 A = 0.5·(10⁹)^α、B = 0.5·(10¹⁰)^β。α、β 是示意值，不是哪篇论文的拟合值。
 * 和 solutions/pretraining/scaling_laws.py 一一对应：同样的玩具、同样的取点和拟合；Python 用 NumPy 的浮点数算，这里也用浮点数。
 */

export const SL_E = 2;
/** N = N₀、D = D₀ 时 A/N^α 和 B/D^β 各是 0.5 */
export const SL_HALF = 0.5;
export const SL_N0 = 1e9;
export const SL_D0 = 1e10;

/** α、β 的滑块：0.15、0.20、…、0.50，初值都是 0.30 */
export const SL_EXPS: number[] = Array.from({ length: 8 }, (_, i) => Number((0.15 + 0.05 * i).toFixed(2)));
export const SL_EXP_INIT = 3;

/** 四个算力预算（FLOPs）：6×10¹⁸ 到 6×10²¹，即 N·D = 10¹⁸ 到 10²¹ */
export const SL_BUDGETS = [6e18, 6e19, 6e20, 6e21] as const;
export const SL_BUDGET_LABEL = ['6×10¹⁸', '6×10¹⁹', '6×10²⁰', '6×10²¹'] as const;

/** IsoFLOP 的取点：log₁₀ N 从 6 到 12，每 1/4 个数量级一个点；取 loss 最低的点和两边各 3 个点 */
export const SL_GRID = { K0: 24, K1: 48, STEP: 0.25, HALF: 3 } as const;

export interface SlParams {
  E: number;
  A: number;
  B: number;
  alpha: number;
  beta: number;
}

function checkExp(x: number, name: string): void {
  if (!(x > 0)) throw new Error(`${name} = ${x} must be positive`);
}

export function slParams(alpha: number, beta: number): SlParams {
  checkExp(alpha, 'alpha');
  checkExp(beta, 'beta');
  return { E: SL_E, A: SL_HALF * SL_N0 ** alpha, B: SL_HALF * SL_D0 ** beta, alpha, beta };
}

/** 𝓛(N, D) = E + A/N^α + B/D^β */
export function slLoss(p: SlParams, N: number, D: number): number {
  if (!(N > 0 && D > 0)) throw new Error(`N = ${N}, D = ${D} must be positive`);
  return p.E + p.A / N ** p.alpha + p.B / D ** p.beta;
}

/** 闭式解：C = 6ND 下 𝓛 最小的 N、D。N = G (C/6)^a，D = G⁻¹ (C/6)^b，a = β/(α + β)，b = α/(α + β)，G = (αA/(βB))^(1/(α + β)) */
export function slOptimal(p: SlParams, C: number): { N: number; D: number; a: number; b: number; G: number } {
  if (!(C > 0)) throw new Error(`C = ${C} must be positive`);
  const s = p.alpha + p.beta;
  const a = p.beta / s;
  const b = p.alpha / s;
  const G = ((p.alpha * p.A) / (p.beta * p.B)) ** (1 / s);
  return { N: G * (C / 6) ** a, D: (C / 6) ** b / G, a, b, G };
}

/** 一个预算的 IsoFLOP 取点：D = C/(6N)，在网格上找 loss 最低的点，取它和两边各 3 个点 */
export function slIsoflopPoints(p: SlParams, C: number): { logN: number[]; loss: number[] } {
  const all: { x: number; y: number }[] = [];
  for (let k = SL_GRID.K0; k <= SL_GRID.K1; k++) {
    const x = k * SL_GRID.STEP;
    const N = 10 ** x;
    all.push({ x, y: slLoss(p, N, C / (6 * N)) });
  }
  let best = 0;
  all.forEach((pt, i) => {
    if (pt.y < all[best].y) best = i;
  });
  if (best < SL_GRID.HALF || best > all.length - 1 - SL_GRID.HALF) throw new Error(`C = ${C}: the lowest point is at the edge of the grid`);
  const win = all.slice(best - SL_GRID.HALF, best + SL_GRID.HALF + 1);
  return { logN: win.map((q) => q.x), loss: win.map((q) => q.y) };
}

/** 最小二乘拟合 y = c₀ + c₁u + c₂u²（u 是 x 减去 x 的平均），返回抛物线顶点的 x；开口向下时抛错 */
export function slParabolaVertex(xs: number[], ys: number[]): number {
  if (xs.length !== ys.length || xs.length < 3) throw new Error('need at least 3 points');
  const m = xs.reduce((s, x) => s + x, 0) / xs.length;
  const u = xs.map((x) => x - m);
  const S = [0, 1, 2, 3, 4].map((k) => u.reduce((s, v) => s + v ** k, 0));
  const T = [0, 1, 2].map((k) => u.reduce((s, v, i) => s + v ** k * ys[i], 0));
  const det3 = (q: number[][]) =>
    q[0][0] * (q[1][1] * q[2][2] - q[1][2] * q[2][1]) - q[0][1] * (q[1][0] * q[2][2] - q[1][2] * q[2][0]) + q[0][2] * (q[1][0] * q[2][1] - q[1][1] * q[2][0]);
  const M = [
    [S[0], S[1], S[2]],
    [S[1], S[2], S[3]],
    [S[2], S[3], S[4]],
  ];
  const d = det3(M);
  const col = (j: number) => M.map((row, i) => row.map((v, k) => (k === j ? T[i] : v)));
  const c1 = det3(col(1)) / d;
  const c2 = det3(col(2)) / d;
  if (!(c2 > 0)) throw new Error('the parabola opens downward');
  return m - c1 / (2 * c2);
}

/** 最小二乘直线 y = k + s·x 的斜率 s */
export function slFitSlope(xs: number[], ys: number[]): number {
  if (xs.length !== ys.length || xs.length < 2) throw new Error('need at least 2 points');
  const mx = xs.reduce((s, x) => s + x, 0) / xs.length;
  const my = ys.reduce((s, y) => s + y, 0) / ys.length;
  const sxy = xs.reduce((s, x, i) => s + (x - mx) * (ys[i] - my), 0);
  const sxx = xs.reduce((s, x) => s + (x - mx) ** 2, 0);
  return sxy / sxx;
}

export interface SlVertex {
  /** 抛物线顶点的 log₁₀ N */
  logN: number;
  N: number;
  /** D = C/(6N) */
  D: number;
  /** 每参数的 token 数 D/N */
  tpp: number;
}

export interface SlStats {
  points: { logN: number[]; loss: number[] }[];
  vertices: SlVertex[];
  /** 四个最低点的 log₁₀ N 对 log₁₀ C 拟合的斜率 */
  slope: number;
  /** 闭式解的 a = β/(α + β) */
  a: number;
}

export function slStats(alpha: number, beta: number): SlStats {
  const p = slParams(alpha, beta);
  const points = SL_BUDGETS.map((C) => slIsoflopPoints(p, C));
  const vertices = points.map((pt, i) => {
    const logN = slParabolaVertex(pt.logN, pt.loss);
    const N = 10 ** logN;
    const D = SL_BUDGETS[i] / (6 * N);
    return { logN, N, D, tpp: D / N };
  });
  const slope = slFitSlope(
    SL_BUDGETS.map((C) => Math.log10(C)),
    vertices.map((v) => v.logN),
  );
  return { points, vertices, slope, a: slOptimal(p, SL_BUDGETS[0]).a };
}

export function slFmt(x: number, digits = 3): string {
  return x.toFixed(digits);
}

/** 三位有效数字；1000 以上取整 */
export function slSig(x: number): string {
  return x >= 1000 ? String(Math.round(x)) : x.toPrecision(3);
}

/**
 * 几何：上面是 IsoFLOP 图（横轴 log₁₀ N 从 6.5 到 11.5，纵轴 loss 从 2 到 4.5），下面是最低点的 log₁₀ N 对 log₁₀ C（横轴 18.5 到 22，纵轴 7 到 11）。
 * 第一行图例在 y = 13，第二行在 y = 187。
 */
export const SLX = { W: 340, X0: 44, X1: 324, TOP: 24, PH: 120, TOP2: 198, PH2: 80, H: 310 } as const;
export const SLX_RANGE = { N: [6.5, 11.5], L: [2, 4.5], C: [18.5, 22], NOPT: [7, 11] } as const;

const r2 = (v: number) => Number(v.toFixed(2));

function lin(v: number, [lo, hi]: readonly number[], p0: number, p1: number, what: string): number {
  if (v < lo - 1e-9 || v > hi + 1e-9) throw new Error(`${what} = ${v} is outside the plot`);
  return r2(p0 + ((v - lo) / (hi - lo)) * (p1 - p0));
}

/** 上图：log₁₀ N 和 loss 对应的像素 */
export const slxX = (logN: number) => lin(logN, SLX_RANGE.N, SLX.X0, SLX.X1, 'log N');
export const slxY = (loss: number) => lin(loss, SLX_RANGE.L, SLX.TOP + SLX.PH, SLX.TOP, 'loss');
/** 下图：log₁₀ C 和最低点的 log₁₀ N 对应的像素 */
export const slxCX = (logC: number) => lin(logC, SLX_RANGE.C, SLX.X0, SLX.X1, 'log C');
export const slxCY = (logN: number) => lin(logN, SLX_RANGE.NOPT, SLX.TOP2 + SLX.PH2, SLX.TOP2, 'log N_opt');

/** 一个预算的 IsoFLOP 曲线：在取点的范围里每 0.05 个数量级取一个点 */
export function slxCurve(p: SlParams, C: number, x0: number, x1: number): string {
  const n = Math.round((x1 - x0) / 0.05);
  const pts: string[] = [];
  for (let i = 0; i <= n; i++) {
    const x = x0 + ((x1 - x0) * i) / n;
    const N = 10 ** x;
    pts.push(`${i === 0 ? 'M' : 'L'}${slxX(x)},${slxY(slLoss(p, N, C / (6 * N)))}`);
  }
  return pts.join(' ');
}
```

抛物线 $y = c_0 + c_1 u + c_2 u^2$ 在 $u = \log_{10} N - m$ 上用最小二乘拟合（$m$ 是 7 个点的平均，先减去它，正规方程的数量级才不会差太多，用克拉默法则解），顶点是 $m - c_1/(2c_2)$；开口向下或点数不够 3 个时抛错。斜率是四个顶点的普通最小二乘。`SL_GRID` 的 `K0`、`K1` 是 $\log_{10} N$ 乘 4 以后的整数范围（$\log_{10} N$ 从 6 到 12），取点时找 loss 最低的格点、两边各取 3 个，所以每个预算正好 7 个点；最低的格点离网格的两头不到 3 格时抛错（测试在两边各钉了一个刚好能取和刚好抛错的预算；滑块的 64 种取值、四个预算都不会碰到，测试也查了）。

- [ ] **Step 4: 组件**

新建 `src/components/viz/ScalingLawExplorer.tsx`：

```tsx
import {
  SL_BUDGET_LABEL,
  SL_BUDGETS,
  SL_EXP_INIT,
  SL_EXPS,
  SLX,
  slFmt,
  slLoss,
  slParams,
  slSig,
  slStats,
  slxCurve,
  slxCX,
  slxCY,
  slxX,
  slxY,
} from '../../lib/scaling-law';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  alpha: number;
  beta: number;
}

const N_TICKS = [7, 8, 9, 10, 11];
const L_TICKS = [2, 3, 4];
const C_TICKS = [19, 20, 21, 22];
const NOPT_TICKS = [8, 9, 10, 11];
const SUP: Record<string, string> = { '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹' };
/** 10 的 k 次方写成 10ᵏ */
const pow10 = (k: number) => `10${[...String(k)].map((d) => SUP[d]).join('')}`;
/** 第一行图例：「算力 C：」后面四段短线，颜色越浓预算越大 */
const KEY1 = { X: 4, LABEL_W: 46, STEP: 70 } as const;

/**
 * 上图是四个算力预算的 IsoFLOP 曲线：横轴 log₁₀ N，纵轴 loss，D = C/(6N)。主色，颜色越浓预算越大；小点是取的 7 个模型，警示色的圆点是抛物线的顶点。
 * 下图是四个顶点的 log₁₀ N 对 log₁₀ C 和拟合的直线（主色）。
 * 联动 key：loss（四条曲线和第一行图例 ↔ scaling_laws.py 里 chinchilla_loss 的 return）、iso（上下两图的顶点、第二行图例的圆点和每参数 token 数的读数 ↔ isoflop_minimum 的 return）、
 * fit（拟合的直线、它的图例和斜率的读数 ↔ fit_power_law 的 return）、opt（闭式解 a 的读数 ↔ compute_optimal 里算 a 的那一行）。
 */
export function ScalingLawPlot({ alpha, beta }: Props) {
  const p = slParams(alpha, beta);
  const st = slStats(alpha, beta);
  const base = SLX.TOP + SLX.PH;
  const base2 = SLX.TOP2 + SLX.PH2;
  const logC = SL_BUDGETS.map((C) => Math.log10(C));
  const mean = (xs: number[]) => xs.reduce((s, x) => s + x, 0) / xs.length;
  const mx = mean(logC);
  const my = mean(st.vertices.map((v) => v.logN));
  const fitAt = (x: number) => my + st.slope * (x - mx);
  const fitPath = `M${slxCX(logC[0])},${slxCY(fitAt(logC[0]))} L${slxCX(logC[3])},${slxCY(fitAt(logC[3]))}`;
  return (
    <div className="slx" data-alpha={slFmt(alpha, 2)} data-beta={slFmt(beta, 2)}>
      <Board width={SLX.W} height={SLX.H} label={`α = ${slFmt(alpha, 2)}、β = ${slFmt(beta, 2)}：IsoFLOP 最低点拟合的斜率 ${slFmt(st.slope)}，闭式解 β/(α + β) = ${slFmt(st.a)}`}>
        <g className="slx__key" data-hl="loss">
          <text className="slx__name" x={KEY1.X} y={13}>
            算力 C：
          </text>
          {SL_BUDGET_LABEL.map((lab, i) => (
            <g key={i} className={`slx__c slx__c--${i}`}>
              <line className="slx__line" x1={KEY1.X + KEY1.LABEL_W + KEY1.STEP * i} y1={10} x2={KEY1.X + KEY1.LABEL_W + KEY1.STEP * i + 14} y2={10} />
              <text className="slx__name" x={KEY1.X + KEY1.LABEL_W + KEY1.STEP * i + 18} y={13}>
                {lab}
              </text>
            </g>
          ))}
        </g>
        <line className="slx__axis" x1={SLX.X0} y1={base} x2={SLX.X1} y2={base} />
        <line className="slx__axis" x1={SLX.X0} y1={SLX.TOP} x2={SLX.X0} y2={base} />
        {L_TICKS.map((t) => (
          <text key={t} className="slx__tick" x={SLX.X0 - 4} y={slxY(t) + 3} textAnchor="end">
            {String(t)}
          </text>
        ))}
        <text className="slx__tick" x={SLX.X0 - 4} y={SLX.TOP + 3} textAnchor="end">
          loss
        </text>
        {st.points.map((pt, i) => {
          const d = slxCurve(p, SL_BUDGETS[i], pt.logN[0], pt.logN[pt.logN.length - 1]);
          return (
            <g key={i} className={`slx__curve slx__c slx__c--${i}`} data-hl="loss" data-c={i}>
              <path className="slx__line" d={d} />
              <path className="slx__hit" d={d} />
            </g>
          );
        })}
        {st.points.map((pt, i) => (
          <g key={i} className="slx__pts" data-c={i}>
            {pt.logN.map((x, j) => (
              <circle key={j} className="slx__pt" cx={slxX(x)} cy={slxY(pt.loss[j])} r={1.6} />
            ))}
          </g>
        ))}
        {st.vertices.map((v, i) => (
          <circle key={i} className="slx__vtx" cx={slxX(v.logN)} cy={slxY(slLoss(p, v.N, v.D))} r={3.5} data-hl="iso" data-c={i} />
        ))}
        {N_TICKS.map((t) => (
          <text key={t} className="slx__tick" x={slxX(t)} y={base + 12} textAnchor="middle">
            {pow10(t)}
          </text>
        ))}
        <text className="slx__tick" x={SLX.X1} y={base + 25} textAnchor="end">
          参数量 N
        </text>
        <g className="slx__key" data-hl="iso">
          <circle className="slx__vtx" cx={SLX.X0 + 5} cy={183} r={3.5} />
          <text className="slx__name" x={SLX.X0 + 14} y={187}>
            IsoFLOP 的最低点
          </text>
        </g>
        <g className="slx__key slx__key--fit" data-hl="fit">
          <line className="slx__line" x1={SLX.X0 + 134} y1={183} x2={SLX.X0 + 148} y2={183} />
          <text className="slx__name" x={SLX.X0 + 152} y={187}>
            最小二乘拟合的直线
          </text>
        </g>
        <line className="slx__axis" x1={SLX.X0} y1={base2} x2={SLX.X1} y2={base2} />
        <line className="slx__axis" x1={SLX.X0} y1={SLX.TOP2} x2={SLX.X0} y2={base2} />
        {NOPT_TICKS.map((t) => (
          <text key={t} className="slx__tick" x={SLX.X0 - 4} y={slxCY(t) + 3} textAnchor="end">
            {pow10(t)}
          </text>
        ))}
        <text className="slx__tick" x={SLX.X0 + 4} y={SLX.TOP2 + 9}>
          最低点的 N
        </text>
        <g className="slx__fit" data-hl="fit">
          <path className="slx__line" d={fitPath} />
          <path className="slx__hit" d={fitPath} />
        </g>
        {st.vertices.map((v, i) => (
          <circle key={i} className="slx__vtx" cx={slxCX(logC[i])} cy={slxCY(v.logN)} r={3.5} data-hl="iso" data-c={i} />
        ))}
        {C_TICKS.map((t) => (
          <text key={t} className="slx__tick" x={slxCX(t)} y={base2 + 12} textAnchor="middle">
            {pow10(t)}
          </text>
        ))}
        <text className="slx__tick" x={SLX.X1} y={base2 + 25} textAnchor="end">
          算力 C（FLOPs）
        </text>
      </Board>
      <div className="slx__read">
        <p className="slx__row" data-hl="fit">
          {'最低点的 log N 对 log C 拟合的斜率：'}
          <b data-v="slope">{slFmt(st.slope)}</b>
        </p>
        <p className="slx__row" data-hl="opt">
          {'闭式解的指数 a = β/(α + β)：'}
          <b data-v="a">{slFmt(st.a)}</b>
        </p>
        <p className="slx__row" data-hl="iso">
          {'最低点的每参数 token 数（算力从小到大）：'}
          {st.vertices.map((v, i) => (
            <span key={i}>
              {i > 0 ? '、' : ''}
              <b data-v={`tpp-${i}`}>{slSig(v.tpp)}</b>
            </span>
          ))}
        </p>
      </div>
    </div>
  );
}

export default function ScalingLawExplorer() {
  return (
    <Explorable
      label="玩具 loss 的两个指数：拖动 α 和 β，看四个算力预算的 IsoFLOP 曲线和最低点、最低点的参数量随算力变化的斜率和每参数的 token 数"
      params={[
        { key: 'alpha', label: 'α（参数量那一项的指数）', min: 0, max: SL_EXPS.length - 1, initial: SL_EXP_INIT, format: (v) => slFmt(SL_EXPS[v], 2) },
        { key: 'beta', label: 'β（数据量那一项的指数）', min: 0, max: SL_EXPS.length - 1, initial: SL_EXP_INIT, format: (v) => slFmt(SL_EXPS[v], 2) },
      ]}
    >
      {({ alpha, beta }) => (
        <>
          <ScalingLawPlot alpha={SL_EXPS[alpha]} beta={SL_EXPS[beta]} />
          <p className="slx__note">{`玩具的 loss 是 𝓛 = E + A/N^α + B/D^β，N 是总参数量，D 是训练 token 数，算力 C = 6ND。E = 2，A、B 取成 N = 10⁹、D = 10¹⁰ 时两项各是 0.5；α、β 是示意值，不是哪篇论文的拟合值。每个预算在 log N 上每 1/4 个数量级取一个模型，取 loss 最低的和两边各 3 个，对 log N 拟合抛物线，顶点当作这个预算的最优 N。示意。`}</p>
        </>
      )}
    </Explorable>
  );
}
```

四条曲线都是主色，预算越大颜色越浓（`slx__c--0` 到 `slx__c--3`）；顶点是警示色的圆点，画在曲线和透明的粗线上面。下图的横轴是 $\log C$、纵轴是 $\log N_{\text{opt}}$，拟合的直线是主色的实线。文字和小点不接指针。

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/scaling-law.test.tsx`
Expected：`Tests  13 passed (13)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- ScalingLawExplorer（scaling-laws：四个算力预算的 IsoFLOP 曲线和最低点，最低点的 N 对算力的斜率） ---------- */
.slx .viz-svg { max-width: 480px; margin-inline: auto; }
.slx__axis { stroke: var(--viz-muted); stroke-width: 1; }
.viz-svg .slx__tick { font-size: 9px; fill: var(--text-2); }
.viz-svg .slx__name { font-size: 10px; fill: var(--text); }
/* 10¹⁸ 这样的上标数字在等宽字体里留出整格的空，这张图的字用无衬线字体 */
.viz-svg .slx__tick, .viz-svg .slx__name { font-family: var(--font-sans); }
.slx__line { fill: none; stroke-width: 1.8; }
/* 四个预算都用主色，颜色越浓预算越大；图例的短线和曲线是同一个 class */
.slx__c .slx__line { stroke: var(--accent); }
.slx__c--0 .slx__line { stroke-opacity: 0.35; }
.slx__c--1 .slx__line { stroke-opacity: 0.55; }
.slx__c--2 .slx__line { stroke-opacity: 0.78; }
.slx__c--3 .slx__line { stroke-opacity: 1; }
.slx__fit .slx__line, .slx__key--fit .slx__line { stroke: var(--accent); }
/* 曲线和直线细，另画一条透明的粗线接指针；顶点画在它们上面 */
.slx__hit { fill: none; stroke: transparent; stroke-width: 10; }
.slx__pt { fill: var(--text-2); }
.slx__vtx { fill: var(--warn); stroke: var(--surface); stroke-width: 1; }
.slx__curve[data-hl-on] .slx__line, .slx__fit[data-hl-on] .slx__line { stroke-width: 3; }
.slx__vtx[data-hl-on], .slx__key[data-hl-on] .slx__vtx { stroke: var(--text); stroke-width: 1.5; }
.viz-svg .slx__tick, .viz-svg .slx__name, .slx__pt { pointer-events: none; }
.slx__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.slx__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.slx__read b { color: var(--accent); white-space: nowrap; }
.slx__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
.slx__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

图里的字用无衬线体（`10¹⁸` 这样的上标在等宽字体里很难看）；读数的行是 HTML，高亮的样式写在 `.slx__row[data-hl-on]` 上。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/scaling-law.test.tsx`，看到失败后恢复（先 `cp <文件> .superpowers/sdd/11a-logs/<文件名>.bak`，看完 `cp` 回来，再 `cmp` 确认一样）。第 1 到 14 条和第 25 到 27 条改 `src/lib/scaling-law.ts`，第 15 到 24 条改 `src/components/viz/ScalingLawExplorer.tsx`：

1. `  const a = p.beta / s;` 改成 `  const a = p.alpha / s;`（参数量的指数用了 α/(α + β)）：`4 failed`
2. `  const G = ((p.alpha * p.A) / (p.beta * p.B)) ** (1 / s);` 改成 `  const G = ((p.beta * p.A) / (p.alpha * p.B)) ** (1 / s);`（G 里的 α、β 写反）：`2 failed`
3. `    all.push({ x, y: slLoss(p, N, C / (6 * N)) });` 改成 `    all.push({ x, y: slLoss(p, N, C / (2 * N)) });`（算力写成 C = 2ND）：`8 failed`
4. `    all.push({ x, y: slLoss(p, N, C / (6 * N)) });` 改成 `    all.push({ x, y: slLoss(p, N, C / N) });`（算力写成 C = ND）：`9 failed`
5. `    const D = SL_BUDGETS[i] / (6 * N);` 改成 `    const D = SL_BUDGETS[i] / N;`（顶点的 D 按 C = ND 算）：`3 failed`
6. `    const logN = slParabolaVertex(pt.logN, pt.loss);` 改成 `    const logN = pt.logN[3];`（最低点取网格上 loss 最低的点，不拟合抛物线）：`4 failed`
7. `    const logN = slParabolaVertex(pt.logN, pt.loss);` 改成 `    const logN = Math.log10(slParabolaVertex(pt.logN.map((x) => 10 ** x), pt.loss));`（抛物线拟合在 N 上，不在 log N 上）：`7 failed`
8. `  return m - c1 / (2 * c2);` 改成 `  return m + c1 / (2 * c2);`（顶点的符号反了）：`4 failed`
9. `  return sxy / sxx;` 改成 `  return (ys[ys.length - 1] - ys[0]) / (xs[xs.length - 1] - xs[0]);`（斜率用两端连线，不做最小二乘）：`1 failed`
10. `  return p.E + p.A / N ** p.alpha + p.B / D ** p.beta;` 改成 `  return p.A / N ** p.alpha + p.B / D ** p.beta;`（丢了 E）：`8 failed`
11. `  return { E: SL_E, A: SL_HALF * SL_N0 ** alpha, B: SL_HALF * SL_D0 ** beta, alpha, beta };` 改成 `  return { E: SL_E, A: SL_HALF * SL_D0 ** alpha, B: SL_HALF * SL_N0 ** beta, alpha, beta };`（A、B 的基准对调）：`11 failed`
12. `  return x >= 1000 ? String(Math.round(x)) : x.toPrecision(3);` 改成 `  return x.toFixed(1);`（每参数 token 数都留一位小数）：`1 failed`
13. `export const SL_EXP_INIT = 3;` 改成 `export const SL_EXP_INIT = 4;`（初值是 0.35）：`1 failed`
14. `export const SL_BUDGET_LABEL = ['6×10¹⁸', '6×10¹⁹', '6×10²⁰', '6×10²¹'] as const;` 改成 `export const SL_BUDGET_LABEL = ['6×10²¹', '6×10²⁰', '6×10¹⁹', '6×10¹⁸'] as const;`（图例的预算倒过来）：`1 failed`
15. `slx__curve slx__c slx__c--${i}` 改成 `slx__curve slx__c slx__c--${3 - i}`（曲线的浓淡倒过来）：`1 failed`
16. `              <circle key={j} className="slx__pt" cx={slxX(x)} cy={slxY(pt.loss[j])} r={1.6} />` 改成 `              <circle key={j} className="slx__pt" cx={slxX(x)} cy={slxY(pt.loss[6 - j])} r={1.6} />`（小点的 loss 左右反了）：`1 failed`
17. `          <circle key={i} className="slx__vtx" cx={slxX(v.logN)} cy={slxY(slLoss(p, v.N, v.D))} r={3.5} data-hl="iso" data-c={i} />` 改成 `          <circle key={i} className="slx__vtx" cx={slxX(st.points[i].logN[3])} cy={slxY(st.points[i].loss[3])} r={3.5} data-hl="iso" data-c={i} />`（上图的顶点画在网格最低点）：`1 failed`
18. `          <circle key={i} className="slx__vtx" cx={slxCX(logC[i])} cy={slxCY(v.logN)} r={3.5} data-hl="iso" data-c={i} />` 改成 `          <circle key={i} className="slx__vtx" cx={slxCX(logC[3 - i])} cy={slxCY(v.logN)} r={3.5} data-hl="iso" data-c={i} />`（下图的顶点放错预算）：`1 failed`
19. `          <b data-v="slope">{slFmt(st.slope)}</b>` 改成 `          <b data-v="slope">{slFmt(st.a)}</b>`（斜率的读数显示的是闭式解）：`1 failed`
20. `        <p className="slx__row" data-hl="opt">` 改成 `        <p className="slx__row" data-hl="fit">`（闭式解的读数挂错 key）：`1 failed`
21. `{slSig(v.tpp)}` 改成 `{slSig(st.vertices[3 - i].tpp)}`（每参数 token 数的顺序倒过来）：`1 failed`
22. `            IsoFLOP 的最低点` 改成 `            最优点`（图例换了说法）：`1 failed`
23. `        { key: 'alpha', label: 'α（参数量那一项的指数）',` 改成 `        { key: 'alpha', label: 'α',`（滑块的名字只剩字母）：`1 failed`
24. `label: 'β（数据量那一项的指数）', min: 0, max: SL_EXPS.length - 1, initial: SL_EXP_INIT, format: (v) => slFmt(SL_EXPS[v], 2) }` 改成 `label: 'β（数据量那一项的指数）', min: 0, max: SL_EXPS.length - 1, initial: SL_EXP_INIT, format: (v) => String(v) }`（β 的滑块显示档位，不显示 β）：`1 failed`
25. 删掉 `  checkExp(beta, 'beta');` 这一行（β 不查是不是正数）：`1 failed`
26. `  if (!(N > 0 && D > 0)) throw` 改成 `  if (!(N > 0)) throw`（D 不查是不是正数）：`1 failed`
27. `  if (!(C > 0)) throw` 改成 `  if (!(C >= 0)) throw`（C = 0 也不报错）：`1 failed`

第 1、2 条是算力最优的指数和 $G$ 写反，第 3、4、5 条是 $C = 6ND$ 写成 $2ND$ 或 $ND$，第 6 条是最低点取网格上的点、第 7 条是抛物线拟合在 $N$ 上，第 9 条是斜率用两端连线，第 10 条是丢了 $E$，第 15 到 24 条是图里的行、曲线、读数和滑块的对调与改名，第 25 到 27 条是参数不查正负。拖动滑块以后图跟着变，由 Task 2 的 E2E 查。

- [ ] **Step 8: README**

`README.md`，图组件清单，在 `MlpBackpropStepper` 那一条前面插入一条（接在 `RlFwPanel` 后面）：

原文：

```yaml
  - `MlpBackpropStepper`（
```

改成：

```yaml
  - `ScalingLawExplorer`（scaling-laws，`client:visible`）：Explorable，两个滑块（α：参数量那一项的指数；β：数据量那一项的指数；都是 0.15、0.20、…、0.50，初值 0.30）。玩具的 loss 是 𝓛 = E + A/N^α + B/D^β，N 是总参数量，D 是训练 token 数，E = 2，A、B 取成 N = 10⁹、D = 10¹⁰ 时两项各是 0.5。上图是 6×10¹⁸ 到 6×10²¹ 四个算力预算的 IsoFLOP 曲线（D = C/(6N)，主色，颜色越浓预算越大）：每个预算在 log N 上每 1/4 个数量级取一个模型，取 loss 最低的和两边各 3 个（小点），对 log N 拟合抛物线，顶点（警示色的圆点）当作这个预算的最优 N；下图是四个顶点的 log N 对 log C 和最小二乘拟合的直线。读数是拟合的斜率、闭式解的指数 a = β/(α + β) 和四个顶点的每参数 token 数。玩具、取点和拟合在 `src/lib/scaling-law.ts`，和 `solutions/pretraining/scaling_laws.py` 同一套；`ScalingLawPlot`（`alpha`、`beta`）是不带滑块的那一部分（单元测试用）。联动 key：`loss`（四条曲线和第一行图例）、`iso`（上下两图的顶点、第二行图例的圆点、每参数 token 数的读数）、`fit`（拟合的直线、它的图例、斜率的读数）、`opt`（闭式解 a 的读数）。读数的行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `slx__` 一节。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  120 passed (120)`、`Tests  1045 passed (1045)`；pytest `899 passed`；`98 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`
Expected：`899 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test`
Expected：0 failed，`1379 passed`、`11 skipped`（这个任务只加单元测试，图还没有页面用）。跑完 `lsof -nP -iTCP:4397 -sTCP:LISTEN` 没有输出。

图里的字（`src/lib/` 和组件里的中文字符串）照页面的措辞和缩写规则（构建只查 MDX，见「10c 审核后确认的事实」）：

```bash
command grep -n "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少" src/lib/scaling-law.ts src/components/viz/ScalingLawExplorer.tsx
for f in src/lib/scaling-law.ts src/components/viz/ScalingLawExplorer.tsx; do python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^\s*(//|/?\*).*$","",s); print(sys.argv[1].split("/")[-1], sorted({w for t in re.findall(r"[\x27\x60\"]([^\x27\x60\"\n]*[\u4e00-\u9fff][^\x27\x60\"\n]*)[\x27\x60\"]|>([^<>{}\n]*[\u4e00-\u9fff][^<>{}\n]*)<", s) for x in t for w in re.findall(r"(?<![A-Za-z0-9_])[A-Z][A-Z0-9]+(?![A-Za-z0-9_])", x)}))' "$f"; done
```

Expected：第一条没有输出；第二条打印 `scaling-law.ts []`、`ScalingLawExplorer.tsx []`。

Run: `command grep -nE '^\s*(//|/\*|\*)' src/lib/scaling-law.ts src/components/viz/ScalingLawExplorer.tsx tests/unit/scaling-law.test.tsx | command grep -wE "LR|WSD|EMA|TPP|NLL|FLOP"`
Expected：没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/scaling-law.ts src/components/viz/ScalingLawExplorer.tsx tests/unit/scaling-law.test.tsx src/styles/viz.css README.md
git commit -m "feat: ScalingLawExplorer for scaling-laws (a toy loss 𝓛 = E + A/N^α + B/D^β with E = 2 and A, B set so that each term is 0.5 at N = 10⁹ and D = 10¹⁰, and sliders for α and β from 0.15 to 0.50; the upper plot draws the IsoFLOP curves of four budgets from 6×10¹⁸ to 6×10²¹ FLOPs with D = C/(6N), the seven models sampled per budget a quarter decade apart around the lowest one and the vertex of a parabola fitted in log N, and the lower plot draws the four vertices against log C with their least-squares line; the readouts give the fitted slope, the closed-form exponent β/(α + β) and the tokens per parameter at each vertex, the twins of scaling_laws.py)"
```

---

### Task 2: scaling-laws 知识点（NumPy 解法 + 页面 + E2E），pretraining 模块的第一页；params-flops、moe-fine-grained-shared 加指针并互为 related，rl-scaling 加一句指针

**推荐模型：** standard（内容照抄；三页各一处、README 两处按原文替换；params-flops 是已审页面，只加指针和 `related`）

**Files:**
- Create: `solutions/pretraining/scaling_laws.py`、`solutions/pretraining/test_scaling_laws.py`、`src/content/topics/pretraining/scaling-laws.mdx`、`tests/e2e/scaling-laws.spec.ts`
- Modify: `src/content/topics/transformer/params-flops.mdx`（已审；`params-flops-chinchilla` 答案的最后一句后面、`related`）、`src/content/topics/architectures/moe-fine-grained-shared.mdx`（`moe-fg-sparsity` 答案第一段末尾、`related`）、`src/content/topics/alignment-rl/rl-scaling.mdx`（「直觉」第一段末尾）、`README.md`（联动 key、现有的解法）

**Interfaces:**
- Consumes：Task 1 的 `ScalingLawExplorer`（默认导出）和四个联动 key（`loss`、`iso`、`fit`、`opt`）；params-flops、moe-fine-grained-shared、moe-basics、rl-scaling 的页面标题。
- Produces：
  - 页面 `pretraining/scaling-laws`：标题「Scaling law：Kaplan、Chinchilla 与怎样拟合」，`order: 1`，6 道题 `scalelaw-kaplan-chinchilla`（对比）、`scalelaw-derive`（计算）、`scalelaw-three-methods`（概念）、`scalelaw-fit-extrapolate`（开放）、`scalelaw-which-n`（概念）、`scalelaw-code`（手撕）；`related: [params-flops, moe-fine-grained-shared]`（Task 4、6 各加一页）。
  - `scaling_laws.py`：区域外的 `E_TOY`、`N0`、`D0`、`BUDGETS`、`GRID`、`toy_params(alpha, beta)`（返回 `(E, A, B)`）、`isoflop_points(c, e, a, b, alpha, beta)`、`figure_readouts(alpha, beta)`；区域里的 `chinchilla_loss(n, d, e, a, b, alpha, beta)`、`compute_optimal(c, a, b, alpha, beta)`（返回 `(N, D)`）、`isoflop_minimum(log_n, loss)`、`fit_power_law(x, y, offset=0.0)`（返回 `(k, p)`）。Task 4 的 `inference_aware_scaling.py` 导入 `toy_params`，它的测试导入 `chinchilla_loss`、`compute_optimal`、`toy_params`。
  - 本页「推导」第一段定下本模块的记号（Design decision 15）。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/pretraining/test_scaling_laws.py`：

```python
import numpy as np
import pytest

from scaling_laws import (
    BUDGETS,
    GRID,
    chinchilla_loss,
    compute_optimal,
    figure_readouts,
    fit_power_law,
    isoflop_minimum,
    isoflop_points,
    toy_params,
)

SLIDER = [round(0.15 + 0.05 * i, 2) for i in range(8)]


def grid_optimum(c, e, a, b, alpha, beta):
    """在 C = 6ND 上对 log10 N 做细网格搜索（步长 1e-4），返回 loss 最低的 log10 N。"""
    x = np.arange(5, 13, 1e-4)
    n = 10**x
    return x[np.argmin(chinchilla_loss(n, c / (6 * n), e, a, b, alpha, beta))]


def test_toy_terms_are_half_at_the_reference_point():
    for alpha, beta in [(0.3, 0.3), (0.15, 0.5), (0.5, 0.2)]:
        e, a, b = toy_params(alpha, beta)
        assert chinchilla_loss(1e9, 1e10, e, a, b, alpha, beta) == pytest.approx(3, abs=1e-12)
    e, a, b = toy_params(0.3, 0.4)
    # 参数量大 10 倍，参数那一项乘上 10^(−0.3)；数据量大 10 倍，数据那一项乘上 10^(−0.4)
    assert chinchilla_loss(1e10, 1e10, e, a, b, 0.3, 0.4) == pytest.approx(2.5 + 0.5 * 10**-0.3, abs=1e-12)
    assert chinchilla_loss(1e9, 1e11, e, a, b, 0.3, 0.4) == pytest.approx(2.5 + 0.5 * 10**-0.4, abs=1e-12)


@pytest.mark.parametrize("alpha,beta", [(0.3, 0.3), (0.15, 0.5), (0.5, 0.15), (0.34, 0.28)])
def test_closed_form_spends_the_budget_and_beats_a_grid_search(alpha, beta):
    e, a, b = toy_params(alpha, beta)
    for c in BUDGETS:
        n, d = compute_optimal(c, a, b, alpha, beta)
        assert 6 * n * d == pytest.approx(c, rel=1e-12)
        # 一阶条件：两项对 log N 的导数大小相等
        assert alpha * a / n**alpha == pytest.approx(beta * b / d**beta, rel=1e-10)
        assert np.log10(n) == pytest.approx(grid_optimum(c, e, a, b, alpha, beta), abs=2e-4)


def test_exponents_of_the_closed_form():
    e, a, b = toy_params(0.3, 0.3)
    n, d = compute_optimal(6e20, a, b, 0.3, 0.3)
    # α = β：N = (N0/D0)^(1/2) (C/6)^(1/2) = 10^9.5，每参数 10 个 token
    assert np.log10(n) == pytest.approx(9.5, abs=1e-12)
    assert d / n == pytest.approx(10, rel=1e-10)
    # 算力乘上 100，N 和 D 各乘上 100^a 和 100^b
    for alpha, beta in [(0.15, 0.5), (0.5, 0.15), (0.34, 0.28)]:
        e, a, b = toy_params(alpha, beta)
        n1, d1 = compute_optimal(6e19, a, b, alpha, beta)
        n2, d2 = compute_optimal(6e21, a, b, alpha, beta)
        assert np.log10(n2 / n1) / 2 == pytest.approx(beta / (alpha + beta), abs=1e-12)
        assert np.log10(d2 / d1) / 2 == pytest.approx(alpha / (alpha + beta), abs=1e-12)
    # Chinchilla 附录 D.2 的拟合值（α = 0.34、β = 0.28）代入，N 的指数是 0.28/0.62
    n1, _ = compute_optimal(1e21, 406.4, 410.7, 0.34, 0.28)
    n2, _ = compute_optimal(1e23, 406.4, 410.7, 0.34, 0.28)
    assert np.log10(n2 / n1) / 2 == pytest.approx(0.4516, abs=1e-4)


def test_parabola_vertex_in_log_n():
    x = np.array([7.1, 7.4, 7.6, 8.0, 8.3])
    assert isoflop_minimum(x, 3 * (x - 7.7) ** 2 + 2) == pytest.approx(7.7, abs=1e-10)
    with pytest.raises(ValueError):
        isoflop_minimum(np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 0.0]))
    # α = β 时 IsoFLOP 曲线在 log N 上左右对称，取点也对称，顶点正好是闭式解
    e, a, b = toy_params(0.3, 0.3)
    for c in BUDGETS:
        log_n, loss = isoflop_points(c, e, a, b, 0.3, 0.3)
        assert isoflop_minimum(log_n, loss) == pytest.approx(np.log10(compute_optimal(c, a, b, 0.3, 0.3)[0]), abs=1e-9)


def test_isoflop_points_sample_the_grid_around_the_lowest_model():
    assert GRID[0] == 6 and GRID[-1] == 12 and len(GRID) == 25
    e, a, b = toy_params(0.3, 0.3)
    log_n, loss = isoflop_points(6e20, e, a, b, 0.3, 0.3)
    assert list(log_n) == [8.75, 9, 9.25, 9.5, 9.75, 10, 10.25]
    # 中间那个模型：N = 10^9.5、D = C/(6N) = 10^10.5
    assert loss[3] == pytest.approx(2 + 10**-0.15, abs=1e-12)
    assert loss[3] == loss.min()
    # 顶点的 log N 是 log(C/6)/2 − 1/2：最低的格点离网格的两头正好 3 格时还能取，再近一格就报错
    assert isoflop_points(6 * 10**14.5, e, a, b, 0.3, 0.3)[0][0] == 6
    assert isoflop_points(6 * 10**23.5, e, a, b, 0.3, 0.3)[0][-1] == 12
    for c in [6e14, 6e24]:
        with pytest.raises(ValueError):
            isoflop_points(c, e, a, b, 0.3, 0.3)


def test_vertex_is_off_when_the_curve_is_lopsided_but_the_slope_is_not():
    e, a, b = toy_params(0.15, 0.5)
    r = figure_readouts(0.15, 0.5)
    closed = np.array([np.log10(compute_optimal(c, a, b, 0.15, 0.5)[0]) for c in BUDGETS])
    # 抛物线拟合不对称的曲线，四个顶点都偏小 0.054 到 0.057 个数量级，偏得差不多，斜率几乎不变
    assert np.allclose(r["log_n"] - closed, -0.0556, atol=0.002)
    assert r["slope"] == pytest.approx(0.7681, abs=1e-4)
    assert r["a"] == pytest.approx(0.7692, abs=1e-4)
    for alpha in SLIDER:
        for beta in SLIDER:
            assert abs(figure_readouts(alpha, beta)["slope"] - beta / (alpha + beta)) < 0.0012


def test_power_law_fit_in_log_space():
    x = np.logspace(18, 22, 9)
    k, p = fit_power_law(x, 3 * x**-0.25 + 1.7, offset=1.7)
    assert k == pytest.approx(3, rel=1e-9)
    assert p == pytest.approx(-0.25, abs=1e-12)
    # 不减掉 E，拟合出来的指数差得远
    assert abs(fit_power_law(x, 3 * x**-0.25 + 1.7)[1] + 0.25) > 0.1
    # 算力最优那条线上，loss − E 正比于 C^(−αβ/(α+β))
    c = np.logspace(19, 25, 7)
    loss = [chinchilla_loss(*compute_optimal(ci, 406.4, 410.7, 0.34, 0.28), 1.69, 406.4, 410.7, 0.34, 0.28) for ci in c]
    assert fit_power_law(c, loss, offset=1.69)[1] == pytest.approx(-0.34 * 0.28 / 0.62, abs=1e-10)


def test_the_page_readouts():
    r = figure_readouts(0.3, 0.3)
    assert r["slope"] == pytest.approx(0.5, abs=1e-12)
    assert np.allclose(r["tpp"], 10, rtol=1e-9)
    assert np.allclose(r["log_n"], [8.5, 9, 9.5, 10], atol=1e-10)
    r = figure_readouts(0.15, 0.5)
    assert [f"{t:.3g}" for t in r["tpp"]] == ["1.8e+03", "524", "153", "44.3"]
    assert round(r["tpp"][0]) == 1799
    assert f"{r['slope']:.3f} {r['a']:.3f}" == "0.768 0.769"
    r = figure_readouts(0.5, 0.15)
    assert [f"{t:.3g}" for t in r["tpp"]] == ["0.0556", "0.191", "0.655", "2.26"]
    assert f"{r['slope']:.3f} {r['a']:.3f}" == "0.232 0.231"
    r = figure_readouts(0.3, 0.4)
    assert [f"{t:.3g}" for t in r["tpp"]] == ["34.1", "24.4", "17.7", "12.7"]
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/pretraining/test_scaling_laws.py`
Expected：`ModuleNotFoundError: No module named 'scaling_laws'`，`1 error during collection`。

- [ ] **Step 3: 解法**

新建 `solutions/pretraining/scaling_laws.py`：

```python
"""scaling-laws 的手撕：参数化的 loss、C = 6ND 下的闭式最优解、IsoFLOP 抛物线的顶点、在对数空间里拟合幂律。

NumPy。N 是总参数量，D 是训练 token 数，算力 C = 6ND（FLOPs）。
玩具的参数和取点和 src/lib/scaling-law.ts 一样，本页「图示」一节的读数由它们算出：
E = 2，A、B 取成 N = 10⁹、D = 10¹⁰ 时两项各是 0.5；四个算力预算是 6×10¹⁸ 到 6×10²¹。
"""

import numpy as np

E_TOY = 2.0
N0, D0 = 1e9, 1e10
BUDGETS = [6e18, 6e19, 6e20, 6e21]
GRID = np.arange(24, 49) / 4  # log10 N 从 6 到 12，每 1/4 个数量级一个模型


def toy_params(alpha, beta):
    # 返回 (E, A, B)：A、B 取成 N = N0、D = D0 时两项各是 0.5
    return E_TOY, 0.5 * N0**alpha, 0.5 * D0**beta


# @region:main
def chinchilla_loss(n, d, e, a, b, alpha, beta):
    # @step:1 参数化的 loss：E 是不可约的部分，后两项是模型有限、数据有限多出来的 loss
    n = np.asarray(n, dtype=float)
    d = np.asarray(d, dtype=float)
    return e + a / n**alpha + b / d**beta  # @hl:loss


def compute_optimal(c, a, b, alpha, beta):
    # @step:2 在 C = 6ND 上求 loss 最小的 N、D：一阶条件是 αA/N^α = βB/D^β
    s = alpha + beta
    g = (alpha * a / (beta * b)) ** (1 / s)
    exp_n = beta / s  # @hl:opt
    n = g * (c / 6) ** exp_n
    # 💡 α = β 时 exp_n = 1/2：N 和 D 按同一个比例长，每参数的 token 数不随算力变
    return n, c / (6 * n)


def isoflop_minimum(log_n, loss):
    # @step:3 同一个算力预算下几个模型的 loss，对 log N 拟合抛物线，返回顶点的 log N
    # ⚠️ 在 log N 上拟合，不在 N 上：IsoFLOP 曲线在对数坐标里才接近抛物线
    k2, k1, _ = np.polyfit(log_n, loss, 2)
    if k2 <= 0:
        raise ValueError("the parabola opens downward")
    return -k1 / (2 * k2)  # @hl:iso


def fit_power_law(x, y, offset=0.0):
    # @step:4 拟合 y − offset = k·x^p：两边取对数以后是一条直线，用最小二乘
    # ⚠️ 拟合 loss 时 offset 要传 E：减掉不可约的部分以后才是幂律
    lx = np.log(np.asarray(x, dtype=float))
    ly = np.log(np.asarray(y, dtype=float) - offset)
    p, logk = np.polyfit(lx, ly, 1)
    return np.exp(logk), p  # @hl:fit
# @endregion


def isoflop_points(c, e, a, b, alpha, beta):
    # 一个预算在网格上取的模型：D = C/(6N)，loss 最低的那个和两边各 3 个
    n = 10**GRID
    loss = chinchilla_loss(n, c / (6 * n), e, a, b, alpha, beta)
    i = int(np.argmin(loss))
    if i < 3 or i > len(GRID) - 4:
        raise ValueError("the lowest point is at the edge of the grid")
    return GRID[i - 3 : i + 4], loss[i - 3 : i + 4]


def figure_readouts(alpha, beta):
    # 本页图里的读数：四个顶点的 log10 N、拟合的斜率、闭式解的指数、顶点的每参数 token 数
    e, a, b = toy_params(alpha, beta)
    log_v = np.array([isoflop_minimum(*isoflop_points(c, e, a, b, alpha, beta)) for c in BUDGETS])
    n = 10**log_v
    d = np.array(BUDGETS) / (6 * n)
    _, slope = fit_power_law(BUDGETS, n)
    return {"log_n": log_v, "slope": slope, "a": beta / (alpha + beta), "tpp": d / n}
```

区域里最长的一行 81 列（汉字按两列算；行尾的 `# @hl` 标记和 `# @step` 那一行不算，它们不显示成代码），1280 下代码框不横向滚动。

- [ ] **Step 4: 跑测试，确认通过（两种 Python）**

Run: `npm run test:py -- solutions/pretraining/test_scaling_laws.py`
Expected：`11 passed`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest solutions/pretraining/test_scaling_laws.py`（在仓库根目录跑，CI 版本的 venv；没有这个 venv 就跳过，在报告里说）
Expected：`11 passed`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/pretraining/test_scaling_laws.py -q -o addopts=`，看到失败后恢复（先 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`，再 `cp solutions/pretraining/scaling_laws.py .superpowers/sdd/11a-logs/scaling_laws.py.bak`，看完 `cp` 回来，再 `cmp`）：

1. `    exp_n = beta / s  # @hl:opt` 改成 `    exp_n = alpha / s  # @hl:opt`（N 的指数用了 α/(α + β)）：`6 failed`
2. `    g = (alpha * a / (beta * b)) ** (1 / s)` 改成 `    g = (beta * a / (alpha * b)) ** (1 / s)`（G 里的 α、β 写反）：`4 failed`
3. `    n = g * (c / 6) ** exp_n` 改成 `    n = g * (c / 2) ** exp_n`（闭式解按 C = 2ND 算）：`7 failed`
4. `    loss = chinchilla_loss(n, c / (6 * n), e, a, b, alpha, beta)` 改成 `    loss = chinchilla_loss(n, c / n, e, a, b, alpha, beta)`（IsoFLOP 取点按 C = ND 算 D）：`4 failed`
5. `    return -k1 / (2 * k2)  # @hl:iso` 改成 `    return log_n[np.argmin(loss)]  # @hl:iso`（最低点取 loss 最低的那个模型，不拟合抛物线）：`3 failed`
6. `    p, logk = np.polyfit(lx, ly, 1)` 改成 `    p, logk = np.polyfit(np.exp(lx), np.exp(ly), 1)`（在线性空间里拟合直线）：`3 failed`
7. `    ly = np.log(np.asarray(y, dtype=float) - offset)` 改成 `    ly = np.log(np.asarray(y, dtype=float))`（不减掉 offset）：`1 failed`
8. `    return e + a / n**alpha + b / d**beta  # @hl:loss` 改成 `    return a / n**alpha + b / d**beta  # @hl:loss`（loss 里丢了 E）：`3 failed`
9. `    return E_TOY, 0.5 * N0**alpha, 0.5 * D0**beta` 改成 `    return E_TOY, 0.5 * D0**alpha, 0.5 * N0**beta`（A、B 的基准对调）：`4 failed`
10. `    return GRID[i - 3 : i + 4], loss[i - 3 : i + 4]` 改成 `    return GRID[i - 2 : i + 3], loss[i - 2 : i + 3]`（每个预算只取 5 个模型）：`3 failed`
11. `    d = np.array(BUDGETS) / (6 * n)` 改成 `    d = np.array(BUDGETS) / n`（读数里的 D 按 C = ND 算）：`1 failed`
12. `    if k2 <= 0:` 改成 `    if k2 < -1e9:`（开口向下也不报错）：`1 failed`
13. `isoflop_minimum` 里抛物线拟合在 $N$ 上，两处一起改：`    k2, k1, _ = np.polyfit(log_n, loss, 2)` 改成 `    k2, k1, _ = np.polyfit(10 ** np.asarray(log_n), loss, 2)`，`    return -k1 / (2 * k2)  # @hl:iso` 改成 `    return np.log10(-k1 / (2 * k2))  # @hl:iso`：`3 failed`

第 1、2 条是算力最优的指数和 $G$ 写反，第 3、4、11 条是 $C = 6ND$ 写成 $2ND$ 或 $ND$，第 5 条是最低点取网格上的点、第 13 条是抛物线拟合在 $N$ 上，第 6、7、8 条是幂律在线性空间里拟合、不减偏移、丢了 $E$，第 12 条是开口向下的抛物线也不报错。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/scaling-laws.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'pretraining/scaling-laws/';
const TITLE = '「Scaling law：Kaplan、Chinchilla 与怎样拟合」那一页';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const LINES = {
  loss: ['return e + a / n**alpha + b / d**beta'],
  opt: ['exp_n = beta / s'],
  iso: ['return -k1 / (2 * k2)'],
  fit: ['return np.exp(logk), p'],
} as const;
/** 每个 key 在图里挂了几个元素：loss 是四条曲线和第一行图例；iso 是上下两图的 8 个顶点、图例的圆点和一行读数；fit 是直线、图例和一行读数 */
const IN_FIG = { loss: 5, opt: 1, iso: 10, fit: 3 } as const;
const S = { alpha: 'α（参数量那一项的指数）', beta: 'β（数据量那一项的指数）' } as const;

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, k: keyof typeof S) => fig.getByRole('slider', { name: S[k], exact: true });
const reads = (fig: Locator) => Promise.all(['slope', 'a', 'tpp-0', 'tpp-1', 'tpp-2', 'tpp-3'].map((k) => fig.locator(`[data-v="${k}"]`).textContent()));

test('α = β = 0.30 starts at slope 0.500 and ten tokens per parameter, and each slider moves its own exponent', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.slx');
  const at = async (alpha: string, beta: string) => {
    await expect(box).toHaveAttribute('data-alpha', alpha);
    await expect(box).toHaveAttribute('data-beta', beta);
    await expect(slider(fig, 'alpha')).toHaveAttribute('aria-valuetext', alpha);
    await expect(slider(fig, 'beta')).toHaveAttribute('aria-valuetext', beta);
  };
  await at('0.30', '0.30');
  await expect(fig.locator('.slx__curve')).toHaveCount(4);
  await expect(fig.locator('.slx__pt')).toHaveCount(28);
  expect(await reads(fig)).toEqual(['0.500', '0.500', '10.0', '10.0', '10.0', '10.0']);

  await slider(fig, 'alpha').press('End');
  await at('0.50', '0.30');
  expect(await reads(fig)).toEqual(['0.376', '0.375', '1.36', '2.39', '4.31', '7.56']);
  await slider(fig, 'beta').press('Home');
  await at('0.50', '0.15');
  expect(await reads(fig)).toEqual(['0.232', '0.231', '0.0556', '0.191', '0.655', '2.26']);
  await slider(fig, 'alpha').press('Home');
  await at('0.15', '0.15');
  expect(await reads(fig)).toEqual(['0.500', '0.500', '10.0', '10.0', '10.0', '10.0']);
  await slider(fig, 'beta').press('End');
  await at('0.15', '0.50');
  expect(await reads(fig)).toEqual(['0.768', '0.769', '1799', '524', '153', '44.3']);
  for (let i = 0; i < 3; i++) await slider(fig, 'alpha').press('ArrowRight');
  await at('0.30', '0.50');
  expect(await reads(fig)).toEqual(['0.624', '0.625', '73.4', '41.8', '23.2', '13.2']);
  expect(errors).toEqual([]);
});

test('each linked line lights its curves, vertices, line or readout, and pointing at the figure lights the line', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  for (const key of ['loss', 'opt', 'iso', 'fit'] as const) {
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
  const vtx = fig.locator('.slx__vtx[data-c="2"]').first();
  await vtx.scrollIntoViewIfNeeded();
  await point(vtx, mobile);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText(LINES.iso[0]);
  await expect(page.locator('[data-hl-on]')).toHaveCount(IN_FIG.iso + 1);
  const row = fig.locator('.slx__row[data-hl="fit"]');
  await point(row, mobile);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText(LINES.fit[0]);
  // 取的模型（小点）不挂 key
  await expect(fig.locator('.slx__pt[data-hl]')).toHaveCount(0);
});

test('the code is the loss, the closed form, the parabola vertex and the power-law fit, and the page has six questions with one 对比 and one 手撕', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/pretraining/scaling_laws.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def chinchilla_loss(n, d, e, a, b, alpha, beta):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(5); // 4 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(4);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="计算"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="概念"]')).toHaveCount(2);
  await expect(page.locator('#interview .qi[data-type="开放"]')).toHaveCount(1);
  const article = page.locator('.article');
  await expect(article).toContainText('「参数量与 FLOPs（6ND）」那一页');
  await expect(article).toContainText('「MoE 细粒度专家与共享专家（DeepSeekMoE）」那一页');
});

test('the four budgets share the accent colour and grow darker with the budget, the vertices take the warning colour, in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  const fig = await open(page);
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'strokeOpacity') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const accent = await tokenColor(page, '--accent');
  const opacity: number[] = [];
  for (let i = 0; i < 4; i++) {
    const line = fig.locator(`.slx__curve[data-c="${i}"] .slx__line`);
    expect(await style(line, 'stroke')).toBe(accent);
    opacity.push(Number(await style(line, 'strokeOpacity')));
    // 图例里同一个预算的短线和曲线一样浓
    expect(await style(fig.locator(`.slx__key .slx__c--${i} .slx__line`), 'strokeOpacity')).toBe(String(opacity[i]));
  }
  expect(opacity).toEqual([...opacity].sort((a, b) => a - b));
  expect(new Set(opacity).size).toBe(4);
  expect(await style(fig.locator('.slx__vtx').first(), 'fill')).toBe(await tokenColor(page, '--warn'));
  expect(await style(fig.locator('.slx__fit .slx__line'), 'stroke')).toBe(accent);
  // 透明的粗线接指针
  expect(await style(fig.locator('.slx__curve[data-c="0"] .slx__hit'), 'stroke')).toBe('rgba(0, 0, 0, 0)');
  expect(await style(fig.locator('.slx__fit .slx__hit'), 'stroke')).toBe('rgba(0, 0, 0, 0)');
});

/** 出了画板的字，和图例里相互压住的字 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.slx svg').evaluate((svg: SVGSVGElement) => {
    const vb = svg.viewBox.baseVal;
    const out: string[] = [];
    // 左右各留 1.5 个单位；上下留 0.5：getBBox 的高度含字体的上下留白，比字形本身高，各平台的字体也不一样
    for (const t of svg.querySelectorAll<SVGTextElement>('text')) {
      const b = t.getBBox();
      if (b.x < vb.x + 1.5 || b.y < vb.y + 0.5 || b.x + b.width > vb.x + vb.width - 1.5 || b.y + b.height > vb.y + vb.height - 0.5) out.push(`画板：${t.textContent}`);
    }
    // 第一行图例的「算力 C：」和四段（短线加预算），第二行的两段
    const keys = [...svg.querySelectorAll<SVGGraphicsElement>('.slx__key[data-hl="loss"] > .slx__name, .slx__key .slx__c, .slx__key[data-hl="iso"], .slx__key--fit')].map((g) => g.getBBox());
    if (keys.length !== 7) out.push(`图例有 ${keys.length} 段`);
    for (let i = 0; i < keys.length; i++)
      for (let j = i + 1; j < keys.length; j++) {
        const a = keys[i];
        const b = keys[j];
        if (a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height) out.push(`图例 ${i} 和 ${j}`);
      }
    return out;
  });
}

test('the figure fits, and the labels stay on the board at the four corners of the sliders', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  const box = fig.locator('.slx');
  for (const ak of ['Home', 'End'] as const) {
    await slider(fig, 'alpha').press(ak);
    for (const bk of ['Home', 'End'] as const) {
      await slider(fig, 'beta').press(bk);
      await expect(box).toHaveAttribute('data-beta', bk === 'Home' ? '0.15' : '0.50');
      expect(await stray(fig), `${ak} ${bk}`).toEqual([]);
    }
  }
  await expectFiguresFit(page);
});

test('params-flops, moe-fine-grained-shared and rl-scaling point here, the first two list it as related, and scaling-laws opens the pretraining module', async ({ page }) => {
  test.slow();
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related.sort()).toEqual(['moe-fine-grained-shared', 'params-flops']);
  for (const p of ['transformer/params-flops/', 'architectures/moe-fine-grained-shared/', 'alignment-rl/rl-scaling/']) {
    await page.goto(p);
    await expect(page.locator('.article'), p).toContainText(TITLE);
  }
  for (const p of ['transformer/params-flops/', 'architectures/moe-fine-grained-shared/']) {
    await page.goto(p);
    await expect(page.locator('#related a[href$="pretraining/scaling-laws/"]'), p).toHaveCount(1);
  }
  await page.goto('pretraining/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids[0]).toBe('scaling-laws');
  await expect(page.locator('article[data-topic="scaling-laws"]')).toContainText('6 道面试题 · 含手撕');
  await page.goto('./');
  await expect(page.locator('a[data-module="pretraining"]')).toHaveAttribute('href', /\/pretraining\/$/);
});
```

`[data-hl-on]` 的个数按 Task 1 的结构数：`loss` 是四条曲线和第一行图例（5 个）；`iso` 是上下两图的 8 个顶点、第二行图例里顶点的那一组和一行读数（10 个）；`fit` 是直线、它的图例和一行读数（3 个）；`opt` 是一行读数（1 个）；各加上代码一行。两个滑块在初值和两端都断言 `aria-valuetext`。「放得下」那条在 $\alpha$、$\beta$ 的四个角用 `getBBox` 查文字不出画板（左右留 1.5、上下留 0.5：字的高度含上下伸部，各平台不同），两行图例不相互压住。

- [ ] **Step 7: 跑 E2E，确认失败**

这一步在写页面和改三页之前跑。

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/scaling-laws.spec.ts`
Expected：`98 page(s) built`；`12 failed`（页面还不存在）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/pretraining/scaling-laws.mdx`：

```markdown
---
title: Scaling law：Kaplan、Chinchilla 与怎样拟合
module: pretraining
order: 1
summary: 预训练的 loss 随参数量 N、训练 token 数 D 和算力 C 按幂律下降，用小几个数量级的实验就能预测大模型的 loss，并决定算力怎么分给 N 和 D。Kaplan 等分别拟合了 loss 对 N（不含嵌入参数）、D 和算力的幂律；Chinchilla 用一个式子 𝓛(N, D) = E + A/N^α + B/D^β，在 C ≈ 6ND 下求最小，最优的 N 正比于 C 的 β/(α + β) 次方。这个指数 Kaplan 给的是 0.73，Chinchilla 三种方法给的是 0.50、0.49、0.46；后来的工作把差别归到数不数嵌入参数、模型偏小、最后一层的计算、warmup 和优化器的调参上，各篇的说法不同。拟合时对 log N 拟合 IsoFLOP 曲线的抛物线，或在对数空间里用 Huber 损失拟合参数化的 loss；外推之前看清拟合用的范围
keyPoints:
  - 'Kaplan 等（2001.08361）：$\mathcal L$ 对参数量 $N$（不含嵌入参数）、数据量 $D$、算力各是一条幂律，指数约 0.076、0.095、0.050（§1.2 的式 1.1 到 1.3，算力是按临界 batch 修正过的 $C_{\min}$）；宽度和深度在很大范围内影响很小；算力固定时应训很大的模型、远在收敛之前停下，最优的 $N \propto C_{\min}^{0.73}$（式 6.1）'
  - 'Chinchilla（2203.15556）用一个式子 $\hat{\mathcal L}(N,D) = E + A/N^\alpha + B/D^\beta$（式 2），$N$ 和 FLOPs 都含嵌入（附录 F）。在 $C \approx 6ND$ 下求最小得到 $N_{\text{opt}} = G\,(C/6)^a$、$D_{\text{opt}} = G^{-1}(C/6)^b$，$a = \beta/(\alpha+\beta)$、$b = \alpha/(\alpha+\beta)$（式 4）。三种方法的 $a$ 是 0.50、0.49、0.46（表 2），$N$ 和 $D$ 按同一个比例长'
  - '两套结论为什么不同，各篇的说法不一样：Chinchilla 的 §2 说 Kaplan 所有模型用同样的 token 数和学习率调度、中间的 loss 偏高，而且模型偏小；Pearce 与 Song（2406.12907）v3 说主要是数的是非嵌入参数、加上规模小；Porian 等（2406.19146）v4 说是最后一层的计算、warmup 太长和优化器没随规模调，修正以后和 Chinchilla 吻合，仔细的学习率衰减并不必要'
  - '拟合：`IsoFLOP` 的做法是对每个算力预算的一组模型、在 $\log N$ 上拟合抛物线取顶点；参数化的 loss 用 Huber 损失（$\delta = 10^{-3}$）拟合预测和观测的 $\log$ loss 之差，`L-BFGS`，在一组初值里取最好的（2203.15556 的式 3 和附录 D.2）。Besiroglu 等（2404.10102）v2 重做第三种方法，说原文的估计和前两种方法不一致、置信区间窄得不合理，重新拟合得到 $a = 0.5126$'
  - '$\alpha = \beta$ 时 $a = b = 1/2$，每参数的 token 数 $D/N$ 不随算力变；$\beta > \alpha$ 时多出来的算力更多给参数。MoE 把每个 token 的计算量、granularity 也当作变量放进 scaling law（2202.01169、2402.07871），最优的稀疏度见「MoE 细粒度专家与共享专家（DeepSeekMoE）」那一页'
stats:
  - { value: "0.73 → 0.50", label: "最优参数量对算力的指数：Kaplan 等的式 6.1（非嵌入参数）对 Chinchilla 方法一（表 2）" }
  - { value: "0.46", label: "Chinchilla 方法三（拟合参数化的 loss，表 2）的指数 a；附录 D.2 的 α = 0.34、β = 0.28 代入 β/(α + β) 是 0.45" }
  - { value: "0.5126", label: "Besiroglu 等 v2 的表 1：从 Chinchilla 的图里重建数据、重新拟合第三种方法得到的 a" }
questions:
  - id: scalelaw-kaplan-chinchilla
    type: 对比
    q: 对照本页「图示」一节，Kaplan 和 Chinchilla 的 scaling law 各得出什么结论？为什么差这么多？
    a: |
      - **Kaplan 等（2001.08361）。** loss 对 $N$、$D$、算力分别是幂律：$\mathcal L(N) = (N_c/N)^{\alpha_N}$，$\alpha_N \approx 0.076$；数据量的 $\alpha_D \approx 0.095$；按临界 batch 修正过的算力 $C_{\min}$ 的指数约 0.050（§1.2 的式 1.1 到 1.3）。这里的 $N$ 不含词表和位置嵌入（§1.3，式 2.1 的 $N \approx 12\,n_{\text{layer}}\,d_{\text{model}}^2$），他们说这样拟合出的曲线干净得多（§2.1、图 6）。算力固定时最优的 $N \propto C_{\min}^{0.73}$（式 6.1），数据只按约 $C^{0.27}$ 长（§1.1）：多出来的算力主要给参数，训很大的模型、远在收敛之前停下（摘要）。
      - **Chinchilla（2203.15556）。** 400 多个模型，70M 到 16B 以上的参数、5B 到 500B 的 token（摘要），三种方法都得出 $N$ 和 $D$ 按同一个比例长，$a$ 是 0.50、0.49、0.46（表 2）。按这个结论，Gopher（2112.11446）的算力应该训 70B 参数、1.4T token 的模型，而 Gopher 是 280B 参数、300B token（表 1）。
      - **在图上看。** 图里最低点的斜率接近 $\beta/(\alpha+\beta)$：参数那一项降得慢（$\alpha$ 小）、数据那一项降得快（$\beta$ 大）时，多出来的算力该给参数。$\alpha = 0.15$、$\beta = 0.50$ 时斜率是 0.768，四个预算的每参数 token 数从 1799 降到 44.3；$\alpha = \beta$ 时斜率是 0.500，每参数 10 个 token，不随算力变（都是玩具的数）。Kaplan 的 0.73 是直接拟合出来的（图 14），读法一样：指数大于 1/2，算力加上去以后每参数的 token 数越来越少。
      - **为什么不同，各篇的说法。** Chinchilla 的 §2 给了两条。一是 Kaplan 所有模型用同样的训练 token 数和学习率调度（cosine 到 130B token），用中间的 loss 当作训练更短的模型的 loss，会高估这些模型的 loss、低估少数据训练的效果；二是 Kaplan 的运行多数小得多，不少不到 100M 参数，而算力和 loss 的前沿有弯曲（附录 E）。Pearce 与 Song（2406.12907）v3 说主要是 Kaplan 数的是非嵌入参数、实验又在小规模：在这两个条件下模拟 Chinchilla 的研究，得到 0.74 到 0.78（式 21、22），接近 0.73。Porian 等（2406.19146）v4 在 `OpenWebText2` 和 `RefinedWeb` 上复现 Kaplan，找出三个因素：最后一层的计算没算、warmup 太长、优化器没随规模调。`RefinedWeb` 上一步步修正，指数从 0.835 降到 0.706（算上最后一层）、0.602（改 warmup），调好优化器以后是 0.497（图 1），这一步用的是常数学习率，所以他们说仔细的学习率衰减并不必要，和 Chinchilla 的猜测相反。Porian 等还指出 Pearce 与 Song 没发现 warmup 的问题（§5.1）。
  - id: scalelaw-derive
    type: 计算
    q: 从 $\hat{\mathcal L}(N,D)=E+A/N^\alpha+B/D^\beta$ 和 $C = 6ND$ 推出算力最优的 $N_{\text{opt}}$、$D_{\text{opt}}$。$\alpha = \beta$ 时每参数的 token 数怎样随算力变？代入 Chinchilla 的拟合值，$a$ 是多少？
    a: |
      - **代入约束。** $D = C/(6N)$，只剩一个变量：

        $$
        f(N) = E + \frac{A}{N^{\alpha}} + B\left(\frac{6N}{C}\right)^{\beta}
        $$

      - **一阶条件。** 对 $\log N$ 求导、令它为 0，得到 $\alpha A/N^{\alpha} = \beta B/D^{\beta}$：最优点上参数那一项和数据那一项之比是 $\beta : \alpha$。$f$ 在 $\log N$ 上是两个指数函数之和，是凸的，这个点就是最小值。
      - **解出来。** 由 $N^{\alpha+\beta} = (\alpha A/\beta B)(C/6)^{\beta}$：

        $$
        \begin{aligned}
        N_{\text{opt}} &= G\,(C/6)^{a} \\
        G &= (\alpha A/\beta B)^{1/(\alpha+\beta)}
        \end{aligned}
        $$

        $a = \beta/(\alpha+\beta)$；$D_{\text{opt}} = G^{-1}(C/6)^{b}$，$b = \alpha/(\alpha+\beta)$，$a + b = 1$。这就是 Chinchilla 的式 4。
      - **$\alpha = \beta$。** $a = b = 1/2$，$D_{\text{opt}}/N_{\text{opt}} = G^{-2}$ 是常数：算力乘上 100，$N$ 和 $D$ 各乘上 10。本页「图示」一节 $\alpha = \beta$ 时 $G^{-2} = 10$，四个预算都是每参数 10 个 token。一般地 $D_{\text{opt}}/N_{\text{opt}} \propto C^{(\alpha-\beta)/(\alpha+\beta)}$，$\beta > \alpha$ 时随算力变小。
      - **Chinchilla 的数。** 附录 D.2 的式 10 是 $E = 1.69$、$A = 406.4$、$B = 410.7$、$\alpha = 0.34$、$\beta = 0.28$，代入 $a = 0.28/0.62 \approx 0.45$，表 2 写的方法三是 0.46。Besiroglu 等（2404.10102）v2 说 TeX 源文件的注释里 $\beta$ 约是 0.2849（§3.1），用 $\alpha = 0.3392$、$\beta = 0.2849$（v2 的式 4）算是 0.4565，和 0.46 对得上（这一步是按式子推的）。
      - **loss 本身。** 最优点上两项都正比于 $C^{-\alpha\beta/(\alpha+\beta)}$，所以 $\mathcal L_{\text{opt}}(C) - E \propto C^{-\alpha\beta/(\alpha+\beta)}$；代入 0.34、0.28 是 0.154（这一步是按式子推的）。拟合这条幂律时要先减掉 $E$。
  - id: scalelaw-three-methods
    type: 概念
    q: Chinchilla 用哪三种方法估 $N_{\text{opt}} \propto C^a$？各自怎么做、依赖什么假设？
    a: |
      - **方法一，训练曲线的包络（§3.1）。** 70M 到 10B 以上的一组模型，每个大小训 4 个长度（cosine 衰减 10 倍，训练长度相差 16 倍），把训练曲线平滑、插值，得到每次运行从 FLOPs 到 loss 的曲线；在 1500 个对数等距的 FLOPs 上取 loss 最低的运行，再拟合 $N_{\text{opt}} \propto C^a$，$a = 0.50$。它依赖学习率调度和训练长度匹配：脚注 4 说选出的点都在训练的最后 15%。
      - **方法二，`IsoFLOP`（§3.2）。** 9 个算力预算（$6\times10^{18}$ 到 $3\times10^{21}$ FLOPs），每个预算扫模型大小，cosine 的长度和 token 数匹配，看最终的 loss；对每条曲线拟合抛物线取最低点，$a = 0.49$。论文没写抛物线用了几个点、在多宽的范围里拟合，图 3 的横轴是对数坐标的参数量。
      - **方法三，参数化的 loss（§3.3）。** 用方法一、二的所有最终 loss 拟合 $\hat{\mathcal L}(N,D)$，目标是预测和观测的 $\log$ loss 之差的 Huber 损失（$\delta = 10^{-3}$，式 3），`L-BFGS`，在一组初值里取最好的（附录 D.2），再用式 4 得 $a = 0.46$。§3.4 说小算力（$C \le 10^{21}$）的点残差大，Huber 损失把它们当成离群点，加上前沿的弯曲，方法三给出的 $N_{\text{opt}}$ 比另两种小。
      - **在图上看方法二的假设。** 本页的图就是方法二：每个预算在 $\log N$ 上每 1/4 个数量级取一个模型，取 loss 最低的和两边各 3 个拟合抛物线。$\alpha = \beta$ 时曲线在 $\log N$ 上左右对称，顶点正好是闭式解；$\alpha = 0.15$、$\beta = 0.50$ 时曲线左边缓、右边陡，四个顶点都比闭式解偏小 0.054 到 0.057 个数量级。偏得差不多，所以斜率 0.768 和闭式解的 0.769 几乎一样；每参数 token 数却偏大约三成，$6\times10^{20}$ FLOPs 时是 153 对 118（玩具的数，按式子算的）。指数比系数稳，按 `IsoFLOP` 的顶点定每参数多少 token 时，要看取点的范围。
      - **共同的前提。** 三种方法用的都是同一份数据、同一种训练配方下的 loss，换了数据或配方，系数要重新拟合。数据不够、要重复多轮时怎样算，在本模块后面讲数据受限 scaling 的那一页。
  - id: scalelaw-fit-extrapolate
    type: 开放
    q: 给你一组小模型的训练结果，怎样拟合 scaling law、外推到大十倍、百倍的算力？Besiroglu 等的复现说明了什么？
    a: |
      - **先把实验设计对。** 每个预算扫一组模型，要看得到最低点；学习率调度按每次运行的训练长度设，Chinchilla 的图 A1 里 cosine 的周期比目标步数长 25% 以上时 loss 明显变差（附录 B）。参数量和 FLOPs 的口径从头定好，Pearce 与 Song（2406.12907）v3 建议报告总参数（§7）。
      - **拟合。** `IsoFLOP` 的做法：每个预算在 $\log N$ 上拟合抛物线取顶点，再对 $(\log C, \log N_{\text{opt}})$ 做最小二乘得 $a$。拟合 loss 随算力的幂律时先减掉 $E$：$\mathcal L - E = k\,C^{p}$ 两边取对数才是直线，Pearce 与 Song v3 的 §7 也建议拟合 loss 和算力的关系时带上这个偏移。参数化的 loss 用 Huber 损失、对 $\log$ loss 拟合，初值扫一组网格，因为目标有多个局部最优。
      - **报区间、留出最大的点。** Chinchilla 的表 2 用 bootstrap（80% 的数据重采样 100 次）报 10% 到 90% 分位的区间。拟合时留出最大的几次运行，看外推得准不准。外推越远，拟合范围里的小偏差放得越大：Chinchilla 附录 E 说算力和 loss 的前沿有弯曲，从很小的模型外推和从大一点的模型外推，结论不同。
      - **Besiroglu 等（2404.10102）。** 他们把 Chinchilla 图 4 的矢量图解析出来重建数据，主拟合用了 240 个点，重做方法三。摘要说原文的估计和前两种方法不一致、拟合不好这些数据，置信区间窄到要 60 万次以上的实验才可能，而原文大概不到 500 次。v2 论文里的摘要（摘要页没有改）给了两个原因：优化器因为 loss 的尺度没选好、在收敛之前就停了；正文里的参数四舍五入得太粗，预测有明显的偏差。重新拟合得到 $E = 1.8172$、$A = 482.01$、$B = 2085.43$、$\alpha = 0.3478$、$\beta = 0.3658$、$a = 0.5126$（v2 的式 3、表 1），和方法一、二相容。v2 的 §3.3 说，按原文的参数算是每参数约 70 个 token，和 Chinchilla 实际用的约 20 不符，重新拟合的结果约是 20。
      - **教训。** 同一份数据，拟合的细节（损失是加和还是平均、优化器停在哪、参数留几位）就能改变结论。外推之前，把拟合的残差、区间和留出的点都看一遍。
  - id: scalelaw-which-n
    type: 概念
    q: 参数量 $N$ 算不算嵌入参数？为什么这会改变拟合出来的指数？MoE 的参数量又怎么算？
    a: |
      - **两篇的口径。** Kaplan 的 $N$ 不含词表和位置嵌入（§1.3、式 2.1），算力也按非嵌入的每 token $6N$ 算（§2.1）；Chinchilla 的参数和 FLOPs 都含嵌入（附录 F）。
      - **为什么指数会变。** 嵌入参数正比于词表大小乘上宽度，非嵌入参数约是 $12\,n_{\text{layer}}\,d_{\text{model}}^2$：模型小时嵌入占的比例大，模型大时可以忽略。Pearce 与 Song（2406.12907）v3 用 Chinchilla 的模型配置拟合出，总参数约是非嵌入参数加上一项正比于非嵌入参数约 1/3 次方的嵌入（式 11，拟合出的指数是 0.34）。按非嵌入参数看，小模型上的局部指数接近 $\beta/(\alpha/3+\beta)$，大模型上才回到 $\beta/(\alpha+\beta)$，转折约在 $10^7$ 个非嵌入参数（§3）。在 Kaplan 的规模上（0.79k 到 1.58B 非嵌入参数）模拟 Chinchilla 的研究，得到 0.74 和 0.78（式 21、22，分别用 Chinchilla 和 Besiroglu 等的系数），接近 Kaplan 的 0.73。
      - **最后一层也要算。** Porian 等（2406.19146）v4 的 §3.2 说，Kaplan 的 FLOPs 没算输出层，少算的部分随模型变小平滑变大，从大模型上约 10% 到小模型上约 90%；`RefinedWeb` 上算上它，指数从 0.835 降到 0.706（图 1）。他们的 $N$ 是所有线性层的参数，不含嵌入层、含输出层（§2.1）。
      - **MoE。** 每个 token 只用一部分专家，总参数和每个 token 的计算量不再成正比。Clark 等（2202.01169）把参数量和每个输入的计算量当成两个独立的轴，推出推广的 scaling law，再导出一个有效参数量，摘要说所有模型沿着它按同一速率 scaling；2402.07871 把 granularity（专家切多细）和 token 数、模型大小一起放进 scaling law。所以 MoE 要同时报总参数和激活参数，以及专家数和激活专家数。最优的稀疏度和 granularity 的结论见「MoE 细粒度专家与共享专家（DeepSeekMoE）」那一页。

      **追问：MoE 的学习率和 batch 随稀疏度怎么变？** 2026 年的 2609.08690（6 位作者，只看了摘要）说，极稀疏的 MoE 上，最优学习率和 batch 随激活比例变，单看总参数或激活参数都解释不了。它做了 1,800 次预训练，6 个激活参数的规模，总非嵌入参数最大 6B。摘要说，稀疏度固定时最优 batch 是训练 token 数的幂律，最优学习率随训练算力变、对模型和数据怎么分不敏感，激活比例在两者里都是一个额外的幂律因子；在一个留出的、总参数 12B、激活 1/64 专家的 MoE 上，预测的超参数接近实测的最优。

      **追问：循环和稀疏能一起放进 scaling law 吗？** 2026 年的 2609.40316（3 位作者，只看了摘要）提出 Loop Scaling Laws，同时建模循环（recurrence）、稀疏、模型大小和数据；摘要说它对循环模型留出的 loss 预测得比已有的做法准，稠密和 MoE 的 scaling law 是它的特例，下游评测里稀疏带来约 3 倍的激活参数效率，循环在推理题上带来约 2 倍的总参数效率。同年的 `SMELT`（2609.01343，9 位作者，只看了摘要）把 MoE 中间一半的层循环两遍，同时对齐每个 token 的 FLOPs、总非嵌入参数和 KV cache，四个规模、最大 54B 非嵌入参数，每种架构各拟合一条 Chinchilla 式的 scaling law；摘要说它的 loss 随算力降得更快，在算力最优的前沿上省下 6.8% 到 18.0% 的训练 FLOPs。
  - id: scalelaw-code
    type: 手撕
    q: 手撕：实现参数化的 loss、$C = 6ND$ 下的闭式最优解、`IsoFLOP` 抛物线的顶点，以及在对数空间里拟合幂律；用合成的 `IsoFLOP` 数据核对拟合出的指数和闭式解。
    a: |
      见本页「手撕」一节。要点：

      - `chinchilla_loss` 是 $E + A/N^\alpha + B/D^\beta$；`compute_optimal` 按式 4 返回 $N_{\text{opt}}$ 和 $D = C/(6N)$。测试核对 $6ND = C$、一阶条件 $\alpha A/N^\alpha = \beta B/D^\beta$，并和 $\log_{10} N$ 上步长 $10^{-4}$ 的网格搜索对到 $2\times10^{-4}$ 以内；算力乘上 100，$N$ 乘上 $100^a$。
      - `isoflop_minimum` 在 $\log N$ 上拟合二次多项式 $k_2 x^2 + k_1 x + k_0$，返回 $-k_1/(2k_2)$，开口向下时报错。测试在不等距的点上核对它对真正的抛物线是精确的；$\alpha = \beta$ 时图里的顶点等于闭式解。
      - `fit_power_law(x, y, offset)` 对 $\log x$ 和 $\log(y - \text{offset})$ 做最小二乘。在算力最优的那条线上 $\mathcal L - E \propto C^{-\alpha\beta/(\alpha+\beta)}$，测试用 Chinchilla 的拟合值核对拟合出的指数；不减掉偏移时，拟合 $3x^{-0.25} + 1.7$ 得到的指数差 0.1 以上。
      - 图里的取点是 `isoflop_points`：$\log_{10} N$ 从 6 到 12，每 1/4 个数量级一个模型，取 loss 最低的和两边各 3 个。滑块的 64 种取值下，拟合的斜率和 $\beta/(\alpha+\beta)$ 都差不到 0.0012；$\alpha = 0.15$、$\beta = 0.50$ 时顶点比闭式解偏小 0.054 到 0.057 个数量级。
      - 这里只用 NumPy 的多项式拟合。方法三的 Huber 拟合要用迭代的优化器（Chinchilla 用 `L-BFGS`），本页没有实现。
related: [params-flops, moe-fine-grained-shared]
papers:
  - { title: "Deep Learning Scaling is Predictable, Empirically", arxiv: "1712.00409", year: 2017 }
  - { title: "Scaling Laws for Neural Language Models", arxiv: "2001.08361", year: 2020 }
  - { title: "Scaling Language Models: Methods, Analysis & Insights from Training Gopher", arxiv: "2112.11446", year: 2021 }
  - { title: "Unified Scaling Laws for Routed Language Models", arxiv: "2202.01169", year: 2022 }
  - { title: "Training Compute-Optimal Large Language Models", arxiv: "2203.15556", year: 2022 }
  - { title: "Scaling Laws for Fine-Grained Mixture of Experts", arxiv: "2402.07871", year: 2024 }
  - { title: "Chinchilla Scaling: A replication attempt", arxiv: "2404.10102", year: 2024 }
  - { title: "Reconciling Kaplan and Chinchilla Scaling Laws", arxiv: "2406.12907", year: 2024 }
  - { title: "Resolving Discrepancies in Compute-Optimal Scaling of Language Models", arxiv: "2406.19146", year: 2024 }
  - { title: "SMELT: Scaling Laws for Compute-Matched MoE Looped Transformers", arxiv: "2609.01343", year: 2026 }
  - { title: "Hyperparameter Scaling Laws Across MoE Sparsity", arxiv: "2609.08690", year: 2026 }
  - { title: "Scaling Laws for Looped Mixture of Experts", arxiv: "2609.40316", year: 2026 }
reviewed: false
updated: 2026-12-19
---

import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import ScalingLawExplorer from '@/components/viz/ScalingLawExplorer';

## 直觉

训一个大模型之前要先定两件事：模型多大、训多少 token。直接拿大模型试太贵，scaling law 的做法是在小几个数量级的算力上训一批模型，拟合 loss 随规模变化的规律，再外推。Hestness 等（1712.00409）在机器翻译、语言模型、图像和语音四个领域里看到泛化误差随训练数据量按幂律下降；Kaplan 等（2001.08361）把语言模型的 loss 对参数量、数据量和算力分别拟合成幂律，跨了好几个数量级。

算力给定时，$C \approx 6ND$（见「参数量与 FLOPs（6ND）」那一页），参数多了 token 就少。两套有名的答案不一样：Kaplan 等主张多出来的算力主要给参数，Chinchilla 主张参数和 token 按同一个比例长。

<mark>算力最优的分配看 loss 里参数那一项和数据那一项各降得多快：Chinchilla 的式子下 $N_{\text{opt}} \propto C^{\beta/(\alpha+\beta)}$。后来的几篇工作把两套结论的差别归到实验设置上（参数怎么数、模型多大、学习率调度和 warmup），说法各不相同；拟合的方法本身也会改变数字。</mark>

每参数约 20 个 token 的来历和 Llama 的例子在「参数量与 FLOPs（6ND）」那一页；学习率和 batch 随规模怎么变，不在本页讲。

## 图示

<ScalingLawExplorer client:visible />

玩具的 loss 是 $\mathcal L(N, D) = E + A/N^\alpha + B/D^\beta$，$N$ 是总参数量，$D$ 是训练 token 数，$C = 6ND$；$E = 2$，$A$、$B$ 取成 $N = 10^9$、$D = 10^{10}$ 时两项各是 0.5。上图是 $6\times10^{18}$ 到 $6\times10^{21}$ FLOPs 四个预算的 `IsoFLOP` 曲线（主色，颜色越浓预算越大）：每个预算在 $\log N$ 上每 1/4 个数量级取一个模型，取 loss 最低的和两边各 3 个（小点），在 $\log N$ 上拟合抛物线，顶点（警示色的圆点）当作这个预算的最优 $N$。下图是四个顶点的 $\log N$ 对 $\log C$，直线是最小二乘拟合的。读数是拟合的斜率、闭式解的指数 $a = \beta/(\alpha+\beta)$ 和四个顶点的每参数 token 数 $D/N$。电脑上把鼠标移到曲线、圆点、直线或某一行读数上（手机上点一下），对应的曲线、圆点、直线、读数和「手撕」里算它的那一行一起高亮。

示意：$\alpha$、$\beta$、$A$、$B$ 都是编的，不是哪篇论文的拟合值。

## 推导

**记号。** $N$ 是总参数量（含嵌入；Kaplan 等的 $N$ 不含嵌入，用到时会说明），$D$ 是训练 token 数，$C \approx 6ND$ 是训练算力（FLOPs）。$\mathcal L$ 是 loss；$E$ 是不可约的部分，$A$、$\alpha$ 和 $B$、$\beta$ 是参数那一项和数据那一项的系数和指数；$a$、$b$ 是 $N_{\text{opt}}$、$D_{\text{opt}}$ 对算力的指数，$G$ 是下面式子里的系数。`IsoFLOP` 曲线是算力固定时 loss 对 $N$ 的曲线；每参数 token 数是 $D/N$。

**参数化的 loss。** Chinchilla 的式 2：

$$
\hat{\mathcal L}(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}}
$$

§3.3 的解释：$E$ 是理想的生成过程在这份数据上的 loss，应当对应自然文本的熵；第二项是只有 $N$ 个参数的模型比理想过程差出的部分；第三项是训练没有收敛（只走了有限的步数、见了有限的样本）多出的部分。

**算力最优。** 代入 $D = C/(6N)$，对 $\log N$ 求导、令它为 0，得到 $\alpha A/N^{\alpha} = \beta B/D^{\beta}$（推导见本页「面试追问」一节里推 $N_{\text{opt}}$ 的那道题）：

$$
\begin{aligned}
N_{\text{opt}} &= G\,(C/6)^{a}, \quad a = \beta/(\alpha+\beta) \\
D_{\text{opt}} &= G^{-1}(C/6)^{b}, \quad b = \alpha/(\alpha+\beta)
\end{aligned}
$$

$G = (\alpha A/\beta B)^{1/(\alpha+\beta)}$。每参数 token 数

$$
\frac{D_{\text{opt}}}{N_{\text{opt}}} = G^{-2}\left(\frac{C}{6}\right)^{\frac{\alpha-\beta}{\alpha+\beta}}
$$

$\alpha = \beta$ 时不随算力变；$\beta > \alpha$ 时随算力变小，多出来的算力更多给参数。

**`IsoFLOP` 的顶点。** 固定 $C$，令 $x = \log N$，loss 是 $E$ 加上 $x$ 的两个指数函数 $A e^{-\alpha x}$ 和 $B\,(6/C)^{\beta} e^{\beta x}$，最低点附近近似一条抛物线 $k_2 x^2 + k_1 x + k_0$，顶点在 $x^* = -k_1/(2k_2)$。$\alpha = \beta$ 时曲线在 $x$ 上左右对称，左右对称地取点，顶点就是闭式解；$\alpha \ne \beta$ 时一边缓一边陡，拟合的顶点偏向缓的那一边。

**在对数空间里拟合幂律。** $y - E = k\,x^{p}$ 两边取对数是直线 $\log(y - E) = \log k + p\log x$，用最小二乘拟合 $\log k$ 和 $p$。$N_{\text{opt}} \propto C^{a}$ 不用减偏移；loss 要先减掉 $E$。

<Callout type="warn">
这些式子的前提是 loss 能写成这样可加的形式，所有运行用同一份数据、同一种配方，学习率调度按训练长度调好。$C \approx 6ND$ 没算 attention 里随序列长度变的那部分（见「参数量与 FLOPs（6ND）」那一页）。外推几个数量级时，拟合范围里的小偏差会被放大；Chinchilla 的附录 E 说算力和 loss 的前沿有弯曲。
</Callout>

## 手撕

NumPy：`chinchilla_loss` 是参数化的 loss，`compute_optimal` 是 $C = 6ND$ 下的闭式最优解，`isoflop_minimum` 在 $\log N$ 上拟合抛物线取顶点，`fit_power_law` 在对数空间里拟合幂律。图里的取点 `isoflop_points` 和读数 `figure_readouts` 也在 `scaling_laws.py` 里，下面的代码没有列出。测试核对闭式解和网格搜索一致、抛物线的顶点精确、减掉偏移以后能恢复给定的指数，以及本页图里的读数。

<AnnotatedCode src="pretraining/scaling_laws.py" region="main" />
```

数字的出处都写在句子里：Kaplan 等用 §1.2 的式 1.1 到 1.3、式 2.1、式 6.1、图 6、图 14，Chinchilla 用表 1、表 2、式 2、式 3、式 4、式 10、§2、附录 B、D.2、E、F，Besiroglu 等用 v2 的式 4、表 1、§3.1、§3.3，Pearce 与 Song 用 v3 的式 11、21、22 和 §7，Porian 等用 v4 的图 1、§3.2、§5.1。2026 年 6 月以后的三篇（2609.08690、2609.40316、`SMELT` 2609.01343）只出现在「追问」的答案里，写作「2026 年的 …（N 位作者，只看了摘要）」。图注写明「示意」。

- [ ] **Step 9: 三页的指针和 README**

params-flops 是已审页面（`reviewed: true`），只加这两句和一个 `related`，`reviewed`、`updated` 不改；两句话各引一个带冒号的标题，所以写成两句（Design decision 12）。moe-fine-grained-shared 的 `related` 加本页；rl-scaling 的 `related` 已经有 6 个，只加一句纯文字的指针。三页都不改 `reviewed`、`updated`。

`src/content/topics/transformer/params-flops.mdx`，`params-flops-chinchilla` 答案的最后一句后面（已审页面，只加这两句；`reviewed`、`updated` 不改）：

原文：

```markdown
和论文写的 $3.8\times10^{25}$ FLOPs 对得上。
```

改成：

```markdown
和论文写的 $3.8\times10^{25}$ FLOPs 对得上。scaling law 怎么拟合、Kaplan 与 Chinchilla 差在哪，见「Scaling law：Kaplan、Chinchilla 与怎样拟合」那一页。把推理成本算进来，见「超过 Chinchilla：推理成本、过训练与下游指标的预测」那一页。
```

`src/content/topics/transformer/params-flops.mdx`，frontmatter（已审页面）：

原文：

```yaml
related: [glu-ffn, weight-tying, attention-variants, attention-basics]
```

改成：

```yaml
related: [glu-ffn, weight-tying, attention-variants, attention-basics, scaling-laws]
```

`src/content/topics/architectures/moe-fine-grained-shared.mdx`，`moe-fg-sparsity` 答案的第一段末尾：

原文：

```markdown
（2402.07871 用总参数和激活参数之比，2501.12370 用不激活的参数占的比例）。
```

改成：

```markdown
（2402.07871 用总参数和激活参数之比，2501.12370 用不激活的参数占的比例）。scaling law 本身怎么拟合，见「Scaling law：Kaplan、Chinchilla 与怎样拟合」那一页。
```

`src/content/topics/architectures/moe-fine-grained-shared.mdx`，frontmatter：

原文：

```yaml
related: [moe-basics, moe-load-balancing]
```

改成：

```yaml
related: [moe-basics, moe-load-balancing, scaling-laws]
```

`src/content/topics/alignment-rl/rl-scaling.mdx`，「直觉」第一段的末尾（`related` 已有 6 个，不改）：

原文：

```markdown
算力继续加，成绩还能涨多少，哪个 recipe 更值得放大？
```

改成：

```markdown
算力继续加，成绩还能涨多少，哪个 recipe 更值得放大？预训练的幂律怎么拟合、怎么外推，见「Scaling law：Kaplan、Chinchilla 与怎样拟合」那一页。
```

`README.md`，「联动高亮」一条里各页用到的 key，接在 rl-frameworks 后面：

原文：

```markdown
各对 `rl_frameworks.py` 里共置一步的时间、分离时取两边较慢的一行和同步字节数的 return）；
```

改成：

```markdown
各对 `rl_frameworks.py` 里共置一步的时间、分离时取两边较慢的一行和同步字节数的 return）；scaling-laws 的 `loss`、`iso`、`fit`、`opt`（四条 IsoFLOP 曲线和第一行图例，上下两图的顶点、第二行图例的圆点和每参数 token 数的读数，拟合的直线、它的图例和斜率的读数，闭式解 a 的读数，各对 `scaling_laws.py` 里 `chinchilla_loss`、`isoflop_minimum`、`fit_power_law` 的 return 和 `compute_optimal` 里算指数的一行）；
```

`README.md`，「手撕代码」一节的解法清单，接在 `rl-gym/rl_frameworks.py` 后面：

原文：

```markdown
以及临界比例两侧谁大）、
```

改成：

```markdown
以及临界比例两侧谁大）、`pretraining/scaling_laws.py`（NumPy；参数化的 loss E + A/N^α + B/D^β、C = 6ND 下的闭式最优解、在 log N 上拟合抛物线取 IsoFLOP 的顶点、在对数空间里拟合带偏移的幂律。测试核对闭式解和网格搜索一致、满足一阶条件，抛物线的顶点精确，减掉偏移以后能恢复给定的指数，滑块的 64 种取值下拟合的斜率和 β/(α + β) 差不到 0.0012，以及本页图里的读数）、
```

- [ ] **Step 10: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/scaling-laws.spec.ts`
Expected：`100 page(s) built`（多了模块页和本页）；`12 passed`。

E2E 也要抓得住典型的错误。每次只做一处修改，`npm run build` 后跑 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/scaling-laws.spec.ts`，看到失败后恢复（先 `cp` 到 `.superpowers/sdd/11a-logs/`，看完 `cp` 回来，再 `cmp`）；最后一条改完恢复以后再 `npm run build` 一次：

- `<ScalingLawPlot alpha={SL_EXPS[alpha]} beta={SL_EXPS[beta]} />` 改成 `<ScalingLawPlot alpha={SL_EXPS[beta]} beta={SL_EXPS[alpha]} />`（`src/components/viz/ScalingLawExplorer.tsx`，两个滑块接反了）：`4 failed`
- `    return -k1 / (2 * k2)  # @hl:iso` 改成 `    return -k1 / (2 * k2)`（`solutions/pretraining/scaling_laws.py`，顶点那一行没挂 key）：`4 failed`
- `.slx__c--3 .slx__line { stroke-opacity: 1; }` 改成 `.slx__c--3 .slx__line { stroke-opacity: 0.5; }`（`src/styles/viz.css`，最大的预算颜色不是最浓）：`2 failed`
- `.slx__vtx { fill: var(--warn);` 改成 `.slx__vtx { fill: var(--accent);`（`src/styles/viz.css`，顶点用了主色）：`2 failed`
- `const KEY1 = { X: 4, LABEL_W: 46, STEP: 70 } as const;` 改成 `const KEY1 = { X: 4, LABEL_W: 46, STEP: 40 } as const;`（`src/components/viz/ScalingLawExplorer.tsx`，第一行图例挤在一起）：`2 failed`
- `预训练的幂律怎么拟合、怎么外推，见「Scaling law：Kaplan、Chinchilla 与怎样拟合」那一页。` 改成 ``（`src/content/topics/alignment-rl/rl-scaling.mdx`，rl-scaling 没有指过来）：`2 failed`

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  120 passed (120)`、`Tests  1045 passed (1045)`（和 Task 1 一样，本任务没有单元测试）；pytest `910 passed`；`100 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（在仓库根目录跑；没有这个 venv 就跳过）
Expected：`910 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test`
Expected：0 failed，`1393 passed`、`11 skipped`（本页的 spec 6 × 2 个，`samples.spec.ts` 按知识点数多 2 个）。跑完 `lsof -nP -iTCP:4397 -sTCP:LISTEN` 没有输出。

Run: `command grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 139、对比 83、计算 74、开放 85、手撕 68，共 449 题。首页「预训练」的卡片是链接「1 个知识点 · 6 题」，「手撕代码」是「78 个知识点 · 73 题」，其他模块不变。

Run: `command grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少" src/content/topics/pretraining solutions/pretraining`
Expected：没有输出。三页加的句子也查：`git diff -U0 -- src/content | command grep '^+' | command grep -E "缩小|少.*倍|下一题|窗口内|带作者|不独立|浅色|计划作者|计划正文|越深|越浅|最深|黑框|区域|qquad|至少"` 没有输出。

本页按 id 引用的论文都在 `papers` 里、`papers` 按 id 排好序，2026 年 6 月以后的 id 只出现在答案里：

```bash
f=src/content/topics/pretraining/scaling-laws.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
```

Expected：`scaling-laws.mdx [] [] True` 和 `[]`。

每句话最多一个全角冒号。新页面查整个文件；改过的已有页面只查这次加的行：

```bash
python3 -c 'import re,sys; s=sys.stdin.read(); s=re.sub(r"\$\$[\s\S]*?\$\$"," ",s); s=re.sub(r"\$[^$\n]*\$","X",s); s=re.sub(r"`[^`\n]*`","C",s); [print(t.strip()[:120]) for l in s.split("\n") for t in re.split(r"(?<=[。！？])",l) if t.count("：")>1]' < src/content/topics/pretraining/scaling-laws.mdx
git diff -U0 -- src/content | command grep '^+[^+]' | python3 -c 'import re,sys; s=sys.stdin.read(); s=re.sub(r"\$\$[\s\S]*?\$\$"," ",s); s=re.sub(r"\$[^$\n]*\$","X",s); s=re.sub(r"`[^`\n]*`","C",s); [print(t.strip()[:120]) for l in s.split("\n") for t in re.split(r"(?<=[。！？])",l) if t.count("：")>1]'
```

Expected：两条都没有输出。

已审页面只改了允许改的地方：

```bash
git diff -U0 -- src/content/topics/transformer | command grep -c '^[-+][^-+]'
git diff -- src/content/topics/transformer | command grep -E '^[-+](reviewed|updated):'
```

Expected：第一条打印 `4`（params-flops 的一行答案和 `related` 各删一行、加一行），第二条没有输出。

- [ ] **Step 12: 量表格、公式和代码块**

起预览：`npx astro preview --port 4397 --host 127.0.0.1`（后台跑，记下 PID）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4397/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs pretraining/scaling-laws/ transformer/params-flops/ architectures/moe-fine-grained-shared/ alignment-rl/rl-scaling/; done`
Expected：两种配色一样。新页 `tables=[] displays=5 cut=0 minDisplaySlack=452 pageOverflow=0`，390 下 `scrollingDisplays=0`（本页没有维度表）。改过的三页：params-flops `displays=3 minDisplaySlack=259`；moe-fine-grained-shared `tables=[{"cw":760,"nat":674,"slack":86}]`、`displays=2 minDisplaySlack=441`；rl-scaling `displays=2 minDisplaySlack=432`；都是 `cut=0 pageOverflow=0`。390 下 params-flops `scrollingDisplays=2`（改之前就是这样，本任务只加了两句文字），另外两页 `scrollingDisplays=0`。

Run: `ORIGIN=http://127.0.0.1:4397/ node .superpowers/sdd/tools/pre-scroll.mjs pretraining/scaling-laws/ transformer/params-flops/ architectures/moe-fine-grained-shared/ alignment-rl/rl-scaling/`
Expected：1280 下新页和 rl-scaling 都是 `scrollingPre=[] scrollingAc=[]`；params-flops `scrollingPre=[{"i":0,"over":127}] scrollingAc=[{"i":0,"over":100}]`、moe-fine-grained-shared `scrollingAc=[{"i":0,"over":260}]`（改之前就是这样，D62、D89）。390 下新页 `scrollingAc=[{"i":0,"over":77}]`（手撕代码在自己的框里横向滚动）。

Run: `node .superpowers/sdd/11a-logs/slack390.mjs pretraining/scaling-laws/ architectures/moe-fine-grained-shared/ alignment-rl/rl-scaling/`（390、展开全部答案，量每个公式右边还剩多少）
Expected：`displays=5 min390=42`、`displays=2 min390=31`、`displays=2 min390=22`，没有 `LOW` 行。params-flops 不在这里量（390 下两个公式改之前就横向滚动）。

量完按 PID 停掉预览，`lsof -nP -iTCP:4397 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 人工看一遍**

1280 和 390、亮色和暗色各看一遍，再悬停：上图四条主色的曲线，预算越大颜色越浓，每条上 7 个小点和一个警示色的顶点，第一行图例是四个预算；下图四个顶点和一条主色的直线。拖 $\alpha$ 或 $\beta$，曲线、顶点、直线和读数一起变；$\alpha = \beta$ 时斜率是 0.500、四个每参数 token 数都是 10.0。悬停代码里 `isoflop_minimum` 的 return，8 个顶点、图例的圆点和每参数 token 数那一行一起亮；悬停斜率那一行读数，直线和 `fit_power_law` 的 return 一起亮。手机上图按宽度缩放，页面不横向滚动。首页「预训练」的卡片变成链接「1 个知识点 · 6 题」，模块页列出本页；params-flops、moe-fine-grained-shared 的 `related` 里有本页，rl-scaling 的「直觉」第一段末尾指向本页。

- [ ] **Step 14: 提交**

```bash
git add solutions/pretraining/scaling_laws.py solutions/pretraining/test_scaling_laws.py src/content/topics/pretraining/scaling-laws.mdx tests/e2e/scaling-laws.spec.ts src/content/topics/transformer/params-flops.mdx src/content/topics/architectures/moe-fine-grained-shared.mdx src/content/topics/alignment-rl/rl-scaling.mdx README.md
git commit -m "feat: scaling-laws topic, the first page of the pretraining module, with Kaplan et al.'s three power laws in non-embedding N, D and compute and their N_opt ∝ C_min^0.73, Chinchilla's 𝓛 = E + A/N^α + B/D^β minimised under C ≈ 6ND (N_opt = G(C/6)^a with a = β/(α + β), 0.50, 0.49 and 0.46 by the three methods, 0.45 from the rounded appendix D.2 fit and 0.4565 from Besiroglu et al.'s v2 unrounded values), what Chinchilla, Pearce and Song v3 and Porian et al. v4 each say made the two differ, how the three methods fit (training-curve envelope, IsoFLOP parabolas in log N, Huber on log loss with L-BFGS) and Besiroglu et al.'s v2 refit to 0.5126, how to fit and extrapolate (subtract E, fit only where the recipe holds, check the range), the toy's IsoFLOP vertices sitting 0.054 to 0.057 decades below the closed form at α = 0.15, β = 0.5 while the slope stays at 0.768, and in plain Python the loss, the closed-form optimum, the IsoFLOP vertex and the power-law fit with an offset, tested on both Pythons, and E2E; params-flops, moe-fine-grained-shared and rl-scaling point here, and params-flops and moe-fine-grained-shared list it as related both ways"
```

---

### Task 3: inference-aware-scaling 的 Explorable（`InferenceCostExplorer`）

**推荐模型：** standard（闭式解加上一个固定次数的二分；只在 `src/lib/scaling-law.ts` 末尾追加，不改 Task 1 写的任何一行）

**Files:**
- Create: `src/components/viz/InferenceCostExplorer.tsx`、`tests/unit/inference-cost.test.tsx`
- Modify: `src/lib/scaling-law.ts`（末尾追加 `IA_`、`ia`、`ICX`、`icx` 开头的导出）、`src/styles/viz.css`（末尾追加 `icx__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：Task 1 的 `SlParams`、`slParams`、`slLoss`、`slOptimal` 和文件里的 `lin`（`src/lib/scaling-law.ts` 的前半，不改）；`Explorable`、`Board`。
- Produces：
  - `src/lib/scaling-law.ts` 的后半：`IA_EXP`（0.3）、`IA_LOSSES`（2.5 到 3.0 的 6 档）、`IA_LOSS_INIT`（2，即 2.7）、`IA_DINF`（0、$10^{10}$ 到 $10^{13}$）、`IA_DINF_LABEL`、`IA_DINF_INIT`（3，即 $10^{12}$）、`IA_BISECT`（100）、`iaMinN(p, l)`、`iaTokensForLoss(p, l, N)`（$N$ 不超过下限时抛错）、`iaTotalFlops(N, Dtr, Dinf)`、`iaChinchilla(p, l)`、`iaOptimal(p, l, Dinf)`（$D_{\text{inf}} = 0$ 时就是 `iaChinchilla`，负数时抛错）、`IaPoint`（`N`、`D`、`tpp`、`total`）、`IaStats`（`chin`、`opt`、`saving`）、`iaStats(l, Dinf)`、`iaPow10(k)`、`iaSci(x)`、`iaPct(s)`、`ICX`、`ICX_RANGE`、`icxX(logN)`、`icxY(logF)`（超出范围时抛错）、`icxCurveFn(which, l, Dinf)`、`icxPath(f)`。
  - `src/components/viz/InferenceCostExplorer.tsx`：默认导出 `InferenceCostExplorer`（页面里用 `client:visible`），两个滑块依次是「ℓ（目标 loss）」「D_inf（部署期间推理的 token 总数）」，`aria-valuetext` 是 `2.7`、`10¹²` 这样的写法；具名导出 `InferenceCostPlot({ l, dinf })`。`div.icx[data-l][data-dinf]` 里：`g.icx__curve.icx__train[data-hl="train"]`、`g.icx__curve.icx__infer[data-hl="total"]`（$D_{\text{inf}} = 0$ 时不画）、`g.icx__curve.icx__total[data-hl="total"]`（各有 `path.icx__line` 和透明的 `path.icx__hit`）；`circle.icx__chin[data-hl="chin"]`、`circle.icx__opt[data-hl="opt"]`；两行图例 `g.icx__key[data-hl]`；读数 `p.icx__row[data-hl]`（`chin`、`opt`、`total`），`b[data-v="chin-n"|"chin-tpp"|"opt-n"|"opt-tpp"|"chin-total"|"opt-total"|"saving"]`；图下 `p.icx__note`。
  - 联动 key：`train`、`total`、`chin`、`opt`。Task 4 的 `inference_aware_scaling.py` 用同样的四个 key。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/inference-cost.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import InferenceCostExplorer, { InferenceCostPlot } from '../../src/components/viz/InferenceCostExplorer';
import {
  IA_BISECT,
  IA_DINF,
  IA_DINF_LABEL,
  IA_EXP,
  IA_LOSSES,
  ICX,
  ICX_RANGE,
  iaChinchilla,
  iaMinN,
  iaOptimal,
  iaPct,
  iaPow10,
  iaSci,
  iaStats,
  iaTokensForLoss,
  iaTotalFlops,
  icxCurveFn,
  icxPath,
  icxX,
  icxY,
  slLoss,
  slOptimal,
  slParams,
} from '../../src/lib/scaling-law';

const render = (l: number, dinf: number) => renderToStaticMarkup(<InferenceCostPlot l={l} dinf={dinf} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const readouts = (html: string) => ['chin-n', 'chin-tpp', 'opt-n', 'opt-tpp', 'chin-total', 'opt-total', 'saving'].map((k) => v(html, k));
/** 10px 的字：汉字和全角标点约 10px，其他字符按 6px 估 */
const textW = (s: string) => [...s].reduce((w, c) => w + (/[\u3000-\u9fff\uff00-\uffef]/.test(c) ? 10 : 6), 0);
const ALL = IA_LOSSES.flatMap((l) => IA_DINF.map((d) => [l, d] as const));
const P = slParams(IA_EXP, IA_EXP);
/** 像素换回 log₁₀ N 和 log₁₀ FLOPs */
const backX = (px: number) => ICX_RANGE.N[0] + ((px - ICX.X0) / (ICX.X1 - ICX.X0)) * (ICX_RANGE.N[1] - ICX_RANGE.N[0]);
const backY = (py: number) => ICX_RANGE.F[0] + ((ICX.TOP + ICX.PH - py) / ICX.PH) * (ICX_RANGE.F[1] - ICX_RANGE.F[0]);
const pathPts = (d: string) => [...d.matchAll(/[ML]([\d.]+),([\d.]+)/g)].map((m) => [Number(m[1]), Number(m[2])]);

/** 在 N 的下限和 Chinchilla 的 N 之间对 log₁₀ N 做细网格搜索，和二分的结果对照 */
function bruteOptimal(l: number, dinf: number): number {
  const lo = Math.log10(iaMinN(P, l));
  const hi = Math.log10(iaChinchilla(P, l).N);
  let best = { x: hi, y: Infinity };
  for (let x = lo + 1e-5; x <= hi; x += 1e-5) {
    const N = 10 ** x;
    const y = iaTotalFlops(N, iaTokensForLoss(P, l, N), dinf);
    if (y < best.y) best = { x, y };
  }
  return best.x;
}

describe('training to a fixed loss and the total cost with inference', () => {
  it('the tokens needed for loss ℓ give back ℓ, and the smallest N cannot reach it', () => {
    for (const l of IA_LOSSES) {
      const nMin = iaMinN(P, l);
      // N 到下限时参数那一项正好是 ℓ − E
      expect(P.A / nMin ** P.alpha).toBeCloseTo(l - 2, 12);
      for (const k of [1.5, 3, 10, 100]) {
        const N = k * nMin;
        expect(slLoss(P, N, iaTokensForLoss(P, l, N))).toBeCloseTo(l, 12);
      }
      // N 越小要的 token 越多
      expect(iaTokensForLoss(P, l, 2 * nMin)).toBeGreaterThan(iaTokensForLoss(P, l, 4 * nMin));
      expect(() => iaTokensForLoss(P, l, nMin * 0.999)).toThrow();
    }
    // ℓ = 2.5 时下限正好是 10⁹：参数那一项在 N = 10⁹ 时是 0.5
    expect(iaMinN(P, 2.5)).toBeCloseTo(1e9, 0);
    expect(() => iaMinN(P, 2)).toThrow();
    expect(() => iaChinchilla(P, 2)).toThrow();
  });

  it('training costs 6N per token and inference 2N per token', () => {
    expect(iaTotalFlops(2, 3, 5)).toBe(6 * 2 * 3 + 2 * 2 * 5);
    expect(iaTotalFlops(1e9, 1e10, 0)).toBe(6e19);
    expect(iaTotalFlops(1e9, 0, 1e12)).toBe(2e21);
  });

  it('without inference the cheapest N is the closed-form optimum of the budget that reaches ℓ, 10 tokens per parameter at α = β', () => {
    for (const l of IA_LOSSES) {
      const c = iaChinchilla(P, l);
      expect(slLoss(P, c.N, c.D)).toBeCloseTo(l, 12);
      const o = slOptimal(P, 6 * c.N * c.D);
      expect(o.N / c.N).toBeCloseTo(1, 12);
      expect(c.D / c.N).toBeCloseTo(10, 10);
      expect(iaOptimal(P, l, 0)).toEqual(c);
    }
    expect(iaChinchilla(P, 3).N).toBeCloseTo(1e9, 0);
    // α ≠ β 时也是同一个点：参数那一项和数据那一项之比是 β : α
    for (const [a, b] of [[0.15, 0.5], [0.5, 0.2]] as const) {
      const q = slParams(a, b);
      const c = iaChinchilla(q, 2.8);
      expect(slLoss(q, c.N, c.D)).toBeCloseTo(2.8, 12);
      expect(slOptimal(q, 6 * c.N * c.D).N / c.N).toBeCloseTo(1, 10);
      expect((q.A / c.N ** a) / (q.B / c.D ** b)).toBeCloseTo(b / a, 10);
    }
  });

  it('with inference the bisection lands on the minimum of the total cost, below the Chinchilla N', () => {
    for (const [l, d] of ALL) {
      if (d === 0) continue;
      const o = iaOptimal(P, l, d);
      expect(Math.abs(Math.log10(o.N) - bruteOptimal(l, d))).toBeLessThan(2e-5);
      expect(o.N).toBeLessThan(iaChinchilla(P, l).N);
      expect(o.N).toBeGreaterThan(iaMinN(P, l));
      expect(slLoss(P, o.N, o.D)).toBeCloseTo(l, 12);
      const tot = (N: number) => iaTotalFlops(N, iaTokensForLoss(P, l, N), d);
      expect(tot(o.N)).toBeLessThan(tot(o.N * 1.01));
      expect(tot(o.N)).toBeLessThan(tot(o.N / 1.01));
    }
    expect(IA_BISECT).toBe(100);
    expect(() => iaOptimal(P, 2.7, -1)).toThrow();
  });

  it('more inference means a smaller N trained on more tokens per parameter, and a larger saving', () => {
    for (const l of IA_LOSSES) {
      const st = IA_DINF.map((d) => iaStats(l, d));
      for (let i = 1; i < st.length; i++) {
        expect(st[i].opt.N).toBeLessThan(st[i - 1].opt.N);
        expect(st[i].opt.tpp).toBeGreaterThan(st[i - 1].opt.tpp);
        expect(st[i].saving).toBeGreaterThan(st[i - 1].saving);
      }
      expect(st[0].saving).toBe(0);
    }
  });

  it("reproduces the worked examples of Sardana et al. with Chinchilla's coefficients", () => {
    // 2401.00448 v3 §2 用 E = 1.69、A = 406.4、B = 410.7、α = 0.336、β = 0.283
    const q = { E: 1.69, A: 406.4, B: 410.7, alpha: 0.336, beta: 0.283 };
    const run = (Nq: number, dinf: number) => {
      // 「Chinchilla 质量」：Nq 个参数在只算训练最省的配比下的 loss
      const D = ((q.beta * q.B) / ((q.alpha * q.A) / Nq ** q.alpha)) ** (1 / q.beta);
      const l = q.E + q.A / Nq ** q.alpha + q.B / D ** q.beta;
      const o = iaOptimal(q, l, dinf);
      const save = 1 - iaTotalFlops(o.N, o.D, dinf) / iaTotalFlops(Nq, D, dinf);
      return { l, N: o.N, ratio: o.D / D, save, cut: iaTotalFlops(Nq, D, dinf) - iaTotalFlops(o.N, o.D, dinf) };
    };
    // 7B 的质量、推理 10¹¹ token：训 6B，数据是 1.18 倍
    const a = run(7e9, 1e11);
    expect(a.N / 1e9).toBeCloseTo(6.0, 1);
    expect(a.ratio).toBeCloseTo(1.18, 2);
    // 30B 的质量、推理 10¹³ token：训 13.6B，数据 2.84 倍，总算力省 28%；loss 是表 2 的 1.96
    const b = run(30e9, 1e13);
    expect(b.N / 1e9).toBeCloseTo(13.6, 1);
    expect(b.ratio).toBeCloseTo(2.84, 2);
    expect(b.save).toBeCloseTo(0.28, 2);
    expect(b.l).toBeCloseTo(1.96, 2);
    // 13B、推理 2T token（v3 图 1）：训 7B，省 1.7×10²² FLOPs（17%）
    const c = run(13e9, 2e12);
    expect(c.N / 1e9).toBeCloseTo(7.0, 1);
    expect(c.save).toBeCloseTo(0.17, 2);
    expect(c.cut / 1e22).toBeCloseTo(1.7, 1);
  });

  it('formats numbers with three significant figures and superscript powers', () => {
    expect(iaSci(3283521517)).toBe('3.28×10⁹');
    expect(iaSci(9.996e9)).toBe('1.00×10¹⁰');
    expect(iaSci(1e9 * (1 + 2e-16))).toBe('1.00×10⁹');
    expect(iaPow10(24)).toBe('10²⁴');
    expect(iaPct(0.546)).toBe('54.6%');
    expect(iaPct(0)).toBe('0.0%');
    expect(() => iaSci(0)).toThrow();
  });
});

describe('InferenceCostPlot', () => {
  it('pins the readouts of several settings', () => {
    expect(readouts(render(2.7, 1e12))).toEqual(['3.28×10⁹', '10.0', '9.89×10⁸', '220', '7.21×10²¹', '3.27×10²¹', '54.6%']);
    expect(readouts(render(2.7, 0))).toEqual(['3.28×10⁹', '10.0', '3.28×10⁹', '10.0', '6.47×10²⁰', '6.47×10²⁰', '0.0%']);
    expect(readouts(render(2.5, 1e13))).toEqual(['1.01×10¹⁰', '10.0', '2.36×10⁹', '589', '2.08×10²³', '6.70×10²²', '67.7%']);
    expect(readouts(render(3.0, 1e10))).toEqual(['1.00×10⁹', '10.0', '7.20×10⁸', '20.0', '8.00×10¹⁹', '7.66×10¹⁹', '4.3%']);
    expect(readouts(render(2.9, 1e11))).toEqual(['1.42×10⁹', '10.0', '6.22×10⁸', '68.5', '4.05×10²⁰', '2.84×10²⁰', '30.0%']);
    expect(readouts(render(2.6, 1e13))).toEqual(['5.49×10⁹', '10.0', '1.15×10⁹', '977', '1.12×10²³', '3.09×10²²', '72.3%']);
    expect(readouts(render(3.0, 1e13))).toEqual(['1.00×10⁹', '10.0', '1.65×10⁸', '4003', '2.01×10²²', '3.96×10²¹', '80.2%']);
  });

  it('draws the three curves inside the plot, with the inference line only when there is inference', () => {
    for (const [l, d] of ALL) {
      const html = render(l, d);
      const curves = [...html.matchAll(/<g class="icx__curve icx__(\w+)" data-hl="(\w+)"><path class="icx__line" d="([^"]+)"><\/path><path class="icx__hit" d="([^"]+)"><\/path><\/g>/g)];
      expect(curves.map((m) => `${m[1]} ${m[2]}`)).toEqual(d > 0 ? ['train train', 'infer total', 'total total'] : ['train train', 'total total']);
      for (const m of curves) {
        expect(m[4]).toBe(m[3]);
        const pts = pathPts(m[3]);
        expect(pts.length).toBeGreaterThan(20);
        for (const [x, y] of pts) {
          expect(x).toBeGreaterThanOrEqual(ICX.X0);
          expect(x).toBeLessThanOrEqual(ICX.X1);
          expect(y).toBeGreaterThanOrEqual(ICX.TOP);
          expect(y).toBeLessThanOrEqual(ICX.TOP + ICX.PH);
        }
        // 横坐标从左到右
        for (let i = 1; i < pts.length; i++) expect(pts[i][0]).toBeGreaterThan(pts[i - 1][0]);
        // 陡的地方补了点：相邻两点的高差不超过 0.15 个数量级（纵轴 5.5 个数量级 150px），除非两点横向不到 0.002 个数量级（横轴 4 个数量级 280px）
        for (let i = 1; i < pts.length; i++) {
          const dy = Math.abs(pts[i][1] - pts[i - 1][1]);
          const dx = pts[i][0] - pts[i - 1][0];
          expect(dy <= (0.15 * 150) / 5.5 + 0.02 || dx < (0.002 * 280) / 4 + 0.02, `${m[1]} ${l} ${d} at ${pts[i]}`).toBe(true);
        }
        // 进出图的点落在边框上，就是曲线和边框的交点（靠近 N 的下限时曲线很陡，容差放到 0.05 个数量级）
        const f = icxCurveFn(m[1] as 'train' | 'infer' | 'total', l, d);
        for (const [x, y] of [pts[0], pts[pts.length - 1]]) {
          if (y === ICX.TOP) expect(f(backX(x))).toBeCloseTo(ICX_RANGE.F[1], 1);
          if (y === ICX.TOP + ICX.PH) expect(f(backX(x))).toBeCloseTo(ICX_RANGE.F[0], 1);
        }
      }
      // 训练那条曲线在 N 的下限附近从上边框进图
      const train = pathPts(curves[0][3]);
      expect(train[0][1]).toBe(ICX.TOP);
      expect(backX(train[0][0])).toBeGreaterThan(Math.log10(iaMinN(P, l)));
      expect(backX(train[0][0]) - Math.log10(iaMinN(P, l))).toBeLessThan(0.1);
    }
  });

  it('each curve is the cost it names: training 6N·D(N), inference 2N·D_inf and their sum', () => {
    const [l, d] = [2.7, 1e12];
    const html = render(l, d);
    const get = (w: string) => pathPts(new RegExp(`<g class="icx__curve icx__${w}" data-hl="\\w+"><path class="icx__line" d="([^"]+)"`).exec(html)![1]);
    for (const [x, y] of get('train').slice(1, -1)) {
      const N = 10 ** backX(x);
      expect(backY(y)).toBeCloseTo(Math.log10(6 * N * iaTokensForLoss(P, l, N)), 1);
    }
    for (const [x, y] of get('infer').slice(1, -1)) expect(backY(y)).toBeCloseTo(Math.log10(2 * 10 ** backX(x) * d), 1);
    for (const [x, y] of get('total').slice(1, -1)) {
      const N = 10 ** backX(x);
      expect(backY(y)).toBeCloseTo(Math.log10(iaTotalFlops(N, iaTokensForLoss(P, l, N), d)), 1);
    }
    // 推理是斜率为 1 的直线：横轴 4 个数量级 280px，纵轴 5.5 个数量级 150px
    const inf = get('infer');
    const [a, b] = [inf[1], inf[inf.length - 2]];
    expect(((a[1] - b[1]) / 150) * 5.5 / (((b[0] - a[0]) / 280) * 4)).toBeCloseTo(1, 1);
    expect(icxCurveFn('train', 2.5, 0)(9)).toBe(Infinity);
    expect(icxPath(() => 30)).toBe('');
    expect(() => icxPath((x) => (x < 9 || x > 10 ? 22 : 30))).toThrow('comes back');
    // 两个取样点都在图里、补点时中间那一点出了图：也抛错
    expect(() => icxPath((x) => (x < 9.02 ? 20 : x > 9.03 ? 21 : 30))).toThrow('leaves the plot');
  });

  it('puts the two dots on the total curve at the two values of N, and they meet without inference', () => {
    for (const [l, d] of ALL) {
      const html = render(l, d);
      const st = iaStats(l, d);
      const dots = [...html.matchAll(/<circle class="icx__(chin|opt)" cx="([\d.]+)" cy="([\d.]+)" r="3.5" data-hl="(\w+)"><\/circle>/g)].map((m) => [m[1], Number(m[2]), Number(m[3]), m[4]]);
      expect(dots).toEqual([
        ['chin', icxX(Math.log10(st.chin.N)), icxY(Math.log10(st.chin.total)), 'chin'],
        ['opt', icxX(Math.log10(st.opt.N)), icxY(Math.log10(st.opt.total)), 'opt'],
      ]);
      if (d === 0) expect(dots[0].slice(1, 3)).toEqual(dots[1].slice(1, 3));
      else {
        // 算上推理的点在左边、更低
        expect(dots[1][1]).toBeLessThan(dots[0][1] as number);
        expect(dots[1][2]).toBeGreaterThan(dots[0][2] as number);
      }
      expect(st.chin.total).toBe(iaTotalFlops(st.chin.N, st.chin.D, d));
      expect(st.opt.total).toBe(iaTotalFlops(st.opt.N, st.opt.D, d));
    }
  });

  it('the legends, the ticks and the label say what is drawn', () => {
    const html = render(2.7, 1e12);
    expect([...html.matchAll(/<text class="icx__name"[^>]*>([^<]*)</g)].map((m) => m[1])).toEqual(['训练', '推理', '合计（训练加推理）', '只算训练最省（Chinchilla）', '算上推理最省']);
    expect([...html.matchAll(/<g class="icx__key ?([\w_]*)" data-hl="(\w+)">/g)].map((m) => `${m[1]} ${m[2]}`)).toEqual(['icx__train train', 'icx__infer total', 'icx__total total', ' chin', ' opt']);
    expect(html).toMatch(/<g class="icx__key" data-hl="chin"><circle class="icx__chin"[^>]*><\/circle><text class="icx__name"[^>]*>只算训练最省/);
    expect(html).toMatch(/<g class="icx__key" data-hl="opt"><circle class="icx__opt"[^>]*><\/circle><text class="icx__name"[^>]*>算上推理最省/);
    expect([...html.matchAll(/<text class="icx__tick"[^>]*>([^<]*)</g)].map((m) => m[1])).toEqual(['10¹⁹', '10²⁰', '10²¹', '10²²', '10²³', '10²⁴', 'FLOPs', '10⁸', '10⁹', '10¹⁰', '10¹¹', '参数量 N']);
    expect(html).toContain('aria-label="ℓ = 2.7、D_inf = 10¹²：只算训练最省 N = 3.28×10⁹，算上推理最省 N = 9.89×10⁸，总算力省下 54.6%"');
    expect(render(3, 0)).toContain('aria-label="ℓ = 3.0、D_inf = 0：只算训练最省 N = 1.00×10⁹，算上推理最省 N = 1.00×10⁹，总算力省下 0.0%"');
    expect(html).toContain('data-l="2.7" data-dinf="1000000000000"');
  });

  it('the readouts light with their marks: train, total, chin and opt', () => {
    const html = render(2.7, 1e12);
    expect(count(html, /data-hl="train"/g)).toBe(1 + 1);
    expect(count(html, /data-hl="total"/g)).toBe(2 + 2 + 1);
    expect(count(html, /data-hl="chin"/g)).toBe(1 + 1 + 1);
    expect(count(html, /data-hl="opt"/g)).toBe(1 + 1 + 1);
    expect(count(html, /data-hl="/g)).toBe(13);
    expect(count(render(2.7, 0), /data-hl="total"/g)).toBe(4);
    expect([...html.matchAll(/<p class="icx__row" data-hl="(\w+)">/g)].map((m) => m[1])).toEqual(['chin', 'opt', 'total']);
    expect(html).toContain('只算训练最省（Chinchilla 的配比）：N = <b data-v="chin-n">3.28×10⁹</b>，每参数 <b data-v="chin-tpp">10.0</b> 个 token');
    expect(html).toContain('算上推理最省：N = <b data-v="opt-n">9.89×10⁸</b>，每参数 <b data-v="opt-tpp">220</b> 个 token');
    expect(html).toContain('总算力（训练加推理）：<b data-v="chin-total">7.21×10²¹</b> 对 <b data-v="opt-total">3.27×10²¹</b> FLOPs，省下 <b data-v="saving">54.6%</b>');
  });

  it('the dots stay inside the plot for every setting, and the legends do not run into each other', () => {
    for (const [l, d] of ALL) {
      const st = iaStats(l, d);
      for (const pt of [st.chin, st.opt]) {
        expect(Math.log10(pt.N)).toBeGreaterThan(ICX_RANGE.N[0] + 0.3);
        expect(Math.log10(pt.N)).toBeLessThan(ICX_RANGE.N[1] - 0.3);
        expect(Math.log10(pt.total)).toBeGreaterThan(ICX_RANGE.F[0] + 0.3);
        // 左上角写着 FLOPs，圆点都在它下面
        expect(Math.log10(pt.total)).toBeLessThan(ICX_RANGE.F[1] - 0.5);
      }
    }
    expect(4 + 18 + textW('训练')).toBeLessThan(58);
    expect(58 + 18 + textW('推理')).toBeLessThan(112);
    expect(112 + 18 + textW('合计（训练加推理）')).toBeLessThanOrEqual(ICX.W);
    expect(18 + textW('只算训练最省（Chinchilla）')).toBeLessThan(170 - 3.5);
    expect(179 + textW('算上推理最省')).toBeLessThanOrEqual(ICX.W);
    expect(29 + 4).toBeLessThan(ICX.TOP);
    expect(ICX.TOP + ICX.PH + 25).toBeLessThanOrEqual(ICX.H - 4);
    expect(() => icxX(7.4)).toThrow();
    expect(() => icxY(24.6)).toThrow();
  });

  it('the explorable starts at ℓ = 2.7 and D_inf = 10¹²', () => {
    const html = renderToStaticMarkup(<InferenceCostExplorer />);
    expect(html).not.toContain('<!--');
    expect(html).toContain('data-l="2.7" data-dinf="1000000000000"');
    expect([...IA_LOSSES]).toEqual([2.5, 2.6, 2.7, 2.8, 2.9, 3.0]);
    expect([...IA_DINF]).toEqual([0, 1e10, 1e11, 1e12, 1e13]);
    expect([...IA_DINF_LABEL]).toEqual(['0', '10¹⁰', '10¹¹', '10¹²', '10¹³']);
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((m) => m[1])).toEqual(['2.7', '10¹²']);
    expect([...html.matchAll(/<span>([^<]*)<\/span><input type="range" min="(\d)" max="(\d)"/g)].map((m) => m.slice(1).join(' '))).toEqual(['ℓ（目标 loss） 0 5', 'D_inf（部署期间推理的 token 总数） 0 4']);
    expect(html).toContain('训练每个 token 算 6N FLOPs，推理每个 token 算 2N');
    expect(html).toContain('目标 loss 和推理需求：拖动 ℓ 和 D_inf');
  });
});
```

数字的来历：$\alpha = \beta = 0.3$ 时只算训练最省的点每参数 10 个 token；$\ell = 2.5$ 时 $N$ 的下限正好是 $10^9$（参数那一项在 $N = 10^9$ 时是 0.5）。总算力对 $\ln N$ 的导数在下限处是负无穷、在 Chinchilla 的 $N$ 处是 $2N D_{\text{inf}} > 0$，中间单调，所以二分一定落在最小值上；测试拿细网格上的最小值核对。推理越多，最省的 $N$ 越小、每参数 token 数越多、省下的比例越大。所有设置的渲染结果和整个 Explorable 的渲染结果里都没有注释节点（`<!--`），测试都查。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/inference-cost.test.tsx`
Expected：`Test Files  1 failed (1)`，`Error: Cannot find module '../../src/components/viz/InferenceCostExplorer'`。Task 1 的测试照样通过：`npx vitest run tests/unit/scaling-law.test.tsx` 是 `Tests  13 passed (13)`。

- [ ] **Step 3: 求解和曲线**

`src/lib/scaling-law.ts` 末尾追加（前面空一行）：

```ts
/* ---------- inference-aware-scaling：把推理的算力算进总成本（InferenceCostExplorer 用） ---------- */
/*
 * 固定目标 loss ℓ，N 越小要训练的 token 越多。训练每个 token 算 6N FLOPs，推理每个 token 算 2N（输入和输出的 token 都算），
 * 总算力 = 6N·D_tr + 2N·D_inf，D_inf 是部署期间推理的 token 总数。和 solutions/pretraining/inference_aware_scaling.py 一一对应。
 */

/** 玩具取 α = β = 0.3：只算训练时最省的点每参数 10 个 token */
export const IA_EXP = 0.3;
/** 目标 loss ℓ 的滑块：2.5、2.6、…、3.0，初值 2.7 */
export const IA_LOSSES = [2.5, 2.6, 2.7, 2.8, 2.9, 3.0] as const;
export const IA_LOSS_INIT = 2;
/** D_inf 的滑块：0、10¹⁰、10¹¹、10¹²、10¹³，初值 10¹² */
export const IA_DINF = [0, 1e10, 1e11, 1e12, 1e13] as const;
export const IA_DINF_LABEL = ['0', '10¹⁰', '10¹¹', '10¹²', '10¹³'] as const;
export const IA_DINF_INIT = 3;
/** 二分的次数：区间每次减半，100 次以后比浮点数的精度还窄 */
export const IA_BISECT = 100;

/** 要到 loss ℓ，N 的下限：A/N^α = ℓ − E，再多的数据也只能让 B/D^β 趋于 0 */
export function iaMinN(p: SlParams, l: number): number {
  if (!(l > p.E)) throw new Error(`l = ${l} must be above E = ${p.E}`);
  return (p.A / (l - p.E)) ** (1 / p.alpha);
}

/** N 给定、loss 要到 ℓ 时要训练的 token 数：解 ℓ = E + A/N^α + B/D^β；N 不超过下限时到不了，抛错 */
export function iaTokensForLoss(p: SlParams, l: number, N: number): number {
  const rest = l - p.E - p.A / N ** p.alpha;
  if (!(rest > 0)) throw new Error(`N = ${N} cannot reach loss ${l}`);
  return (p.B / rest) ** (1 / p.beta);
}

/** 总算力：训练每个 token 6N，推理每个 token 2N */
export function iaTotalFlops(N: number, Dtr: number, Dinf: number): number {
  return 6 * N * Dtr + 2 * N * Dinf;
}

/** 只算训练时 loss 为 ℓ 最省的 N、D：最优点上 αA/N^α = βB/D^β，两项之和是 ℓ − E */
export function iaChinchilla(p: SlParams, l: number): { N: number; D: number } {
  if (!(l > p.E)) throw new Error(`l = ${l} must be above E = ${p.E}`);
  const s = p.alpha + p.beta;
  const u = (p.beta * (l - p.E)) / s;
  const v = (p.alpha * (l - p.E)) / s;
  return { N: (p.A / u) ** (1 / p.alpha), D: (p.B / v) ** (1 / p.beta) };
}

/**
 * 算上推理以后总算力最省的 N、D。记 u = A/N^α、r = ℓ − E − u，总算力对 ln N 的导数是 6N·D·(1 − αu/(βr)) + 2N·D_inf：
 * 在下限处是负无穷，在 Chinchilla 的 N 处是 2N·D_inf > 0，中间单调，在两者之间对 ln N 二分。D_inf = 0 时就是 Chinchilla 的点。
 */
export function iaOptimal(p: SlParams, l: number, Dinf: number): { N: number; D: number } {
  const chin = iaChinchilla(p, l);
  if (Dinf === 0) return chin;
  if (!(Dinf > 0)) throw new Error(`Dinf = ${Dinf} must be non-negative`);
  let lo = Math.log(iaMinN(p, l));
  let hi = Math.log(chin.N);
  for (let k = 0; k < IA_BISECT; k++) {
    const mid = (lo + hi) / 2;
    const N = Math.exp(mid);
    const u = p.A / N ** p.alpha;
    const r = l - p.E - u;
    const D = (p.B / r) ** (1 / p.beta);
    const slope = 6 * N * D * (1 - (p.alpha * u) / (p.beta * r)) + 2 * N * Dinf;
    if (slope > 0) hi = mid;
    else lo = mid;
  }
  const N = Math.exp((lo + hi) / 2);
  return { N, D: iaTokensForLoss(p, l, N) };
}

export interface IaPoint {
  N: number;
  D: number;
  /** 每参数的 token 数 D/N */
  tpp: number;
  /** 训练加推理的总算力 */
  total: number;
}

export interface IaStats {
  /** 只算训练最省的配比（Chinchilla），总算力也把推理算上 */
  chin: IaPoint;
  /** 算上推理以后最省的点 */
  opt: IaPoint;
  /** 总算力省下的比例 1 − opt.total/chin.total */
  saving: number;
}

export function iaStats(l: number, Dinf: number): IaStats {
  const p = slParams(IA_EXP, IA_EXP);
  const point = ({ N, D }: { N: number; D: number }): IaPoint => ({ N, D, tpp: D / N, total: iaTotalFlops(N, D, Dinf) });
  const chin = point(iaChinchilla(p, l));
  const opt = point(iaOptimal(p, l, Dinf));
  return { chin, opt, saving: 1 - opt.total / chin.total };
}

const IA_SUP: Record<string, string> = { '-': '⁻', '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹' };
/** 10 的 k 次方写成 10ᵏ */
export const iaPow10 = (k: number) => `10${[...String(k)].map((d) => IA_SUP[d]).join('')}`;

/** 三位有效数字的科学记数法，如 3.28×10⁹ */
export function iaSci(x: number): string {
  if (!(x > 0)) throw new Error(`x = ${x} must be positive`);
  let e = Math.floor(Math.log10(x));
  let m = (x / 10 ** e).toFixed(2);
  if (m === '10.00') {
    e += 1;
    m = '1.00';
  }
  return `${m}×${iaPow10(e)}`;
}

/** 省下的比例写成百分数，一位小数 */
export const iaPct = (s: number) => `${(100 * s).toFixed(1)}%`;

/**
 * 几何：横轴 log₁₀ N 从 7.5 到 11.5，纵轴 log₁₀ FLOPs 从 19 到 24.5；两行图例在 y = 13 和 y = 29。
 * 曲线每 0.05 个数量级取一个点，陡的地方再补点，只画落在图里的部分，出图的地方二分出和边框的交点。
 */
export const ICX = { W: 340, X0: 44, X1: 324, TOP: 40, PH: 150, H: 222 } as const;
export const ICX_RANGE = { N: [7.5, 11.5], F: [19, 24.5] } as const;

/** log₁₀ N 和 log₁₀ FLOPs 对应的像素 */
export const icxX = (logN: number) => lin(logN, ICX_RANGE.N, ICX.X0, ICX.X1, 'log N');
export const icxY = (logF: number) => lin(logF, ICX_RANGE.F, ICX.TOP + ICX.PH, ICX.TOP, 'log FLOPs');

/** 三条曲线的 log₁₀ FLOPs：训练 6N·D(N)，推理 2N·D_inf，合计；N 不超过下限时训练要无穷多的 token */
export function icxCurveFn(which: 'train' | 'infer' | 'total', l: number, Dinf: number): (logN: number) => number {
  const p = slParams(IA_EXP, IA_EXP);
  return (x) => {
    const N = 10 ** x;
    const train = l - p.E - p.A / N ** p.alpha > 0 ? 6 * N * iaTokensForLoss(p, l, N) : Infinity;
    const infer = 2 * N * Dinf;
    return Math.log10(which === 'train' ? train : which === 'infer' ? infer : train + infer);
  };
}

/** 只画 f 落在 [lo, hi] 里的部分：进出图的地方在相邻两个取样点之间二分 40 次找交点，陡的地方补点；整条都在图外时返回空串，出了图又回来时抛错 */
export function icxPath(f: (x: number) => number): string {
  const [x0, x1] = ICX_RANGE.N;
  const [lo, hi] = ICX_RANGE.F;
  const inside = (y: number) => y >= lo && y <= hi;
  /** a 在图里、b 在图外：交点的横坐标取二分以后图里的那一端，纵坐标取 b 那一侧的边框 */
  const cross = (a: number, b: number) => {
    let [p, q] = [a, b];
    for (let k = 0; k < 40; k++) {
      const m = (p + q) / 2;
      if (inside(f(m))) p = m;
      else q = m;
    }
    return { x: p, y: f(q) > hi ? hi : lo };
  };
  const n = Math.round((x1 - x0) / 0.05);
  const pts: { x: number; y: number }[] = [];
  let state: 'before' | 'in' | 'after' = 'before';
  let prev: number = x0;
  for (let i = 0; i <= n; i++) {
    const x = x0 + ((x1 - x0) * i) / n;
    const y = f(x);
    if (inside(y)) {
      if (state === 'after') throw new Error('the curve comes back into the plot');
      if (state === 'before' && i > 0) pts.push(cross(x, prev));
      state = 'in';
      pts.push({ x, y });
    } else if (state === 'in') {
      pts.push(cross(prev, x));
      state = 'after';
    }
    prev = x;
  }
  // 陡的地方（靠近 N 的下限）在相邻两点之间对半补点，直到每段的高差不超过 0.15 个数量级或宽不到 0.002 个数量级，曲线不出折角
  const fine: { x: number; y: number }[] = [];
  const fill = (a: { x: number; y: number }, b: { x: number; y: number }) => {
    if (Math.abs(b.y - a.y) <= 0.15 || b.x - a.x < 0.002) return;
    const x = (a.x + b.x) / 2;
    const mid = { x, y: f(x) };
    if (!inside(mid.y)) throw new Error('the curve leaves the plot between two points inside it');
    fill(a, mid);
    fine.push(mid);
    fill(mid, b);
  };
  pts.forEach((q, i) => {
    if (i > 0) fill(pts[i - 1], q);
    fine.push(q);
  });
  return fine.map((q, i) => `${i === 0 ? 'M' : 'L'}${icxX(q.x)},${icxY(q.y)}`).join(' ');
}
```

曲线每 0.05 个数量级取一个点；靠近 $N$ 的下限时训练的算力趋于无穷，相邻两点的高差超过 0.15 个数量级、而且宽还不小于 0.002 个数量级时对半补点，曲线不出折角；只画落在图里的部分，进出图的地方对交点二分 40 次；曲线出了图又回来时抛错（测试查了）。

- [ ] **Step 4: 组件**

新建 `src/components/viz/InferenceCostExplorer.tsx`：

```tsx
import {
  IA_DINF,
  IA_DINF_INIT,
  IA_DINF_LABEL,
  IA_LOSS_INIT,
  IA_LOSSES,
  ICX,
  iaPct,
  iaPow10,
  iaSci,
  iaStats,
  icxCurveFn,
  icxPath,
  icxX,
  icxY,
  slSig,
} from '../../lib/scaling-law';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  /** 目标 loss ℓ */
  l: number;
  /** 部署期间推理的 token 总数 */
  dinf: number;
}

const N_TICKS = [8, 9, 10, 11];
const F_TICKS = [19, 20, 21, 22, 23, 24];
/** 第一行图例：三段短线，每段后面是名字 */
const KEY1 = [
  { cls: 'icx__train', hl: 'train', name: '训练', x: 4 },
  { cls: 'icx__infer', hl: 'total', name: '推理', x: 58 },
  { cls: 'icx__total', hl: 'total', name: '合计（训练加推理）', x: 112 },
] as const;

/**
 * 横轴 log₁₀ N，纵轴 log₁₀ FLOPs，loss 固定为 ℓ。主色是训练的算力 6N·D(N)（N 越小要的 token 越多，靠近下限时趋于无穷），
 * 紫色虚线是推理的算力 2N·D_inf，粗线是两者之和；空心圆点是只算训练最省的 N（Chinchilla 的配比），警示色的圆点是算上推理最省的 N，都画在合计那条曲线上。
 * 联动 key：train（训练的曲线和图例 ↔ inference_aware_scaling.py 里 tokens_for_loss 的 return）、total（推理和合计的曲线、它们的图例和总算力的读数 ↔ total_flops 的 return）、
 * chin（空心圆点、它的图例和只算训练那一行读数 ↔ chinchilla_at_loss 里分 ℓ − E 的一行）、opt（警示色的圆点、它的图例和算上推理那一行读数 ↔ optimal_with_inference 里算导数的一行）。
 */
export function InferenceCostPlot({ l, dinf }: Props) {
  const st = iaStats(l, dinf);
  const base = ICX.TOP + ICX.PH;
  const k = (IA_DINF as readonly number[]).indexOf(dinf);
  const lab = k >= 0 ? IA_DINF_LABEL[k] : iaSci(dinf);
  const train = icxPath(icxCurveFn('train', l, dinf));
  const infer = dinf > 0 ? icxPath(icxCurveFn('infer', l, dinf)) : '';
  const total = icxPath(icxCurveFn('total', l, dinf));
  const at = (pt: { N: number; total: number }) => ({ cx: icxX(Math.log10(pt.N)), cy: icxY(Math.log10(pt.total)) });
  return (
    <div className="icx" data-l={l.toFixed(1)} data-dinf={String(dinf)}>
      <Board
        width={ICX.W}
        height={ICX.H}
        label={`ℓ = ${l.toFixed(1)}、D_inf = ${lab}：只算训练最省 N = ${iaSci(st.chin.N)}，算上推理最省 N = ${iaSci(st.opt.N)}，总算力省下 ${iaPct(st.saving)}`}
      >
        {KEY1.map((k) => (
          <g key={k.cls} className={`icx__key ${k.cls}`} data-hl={k.hl}>
            <line className="icx__line" x1={k.x} y1={10} x2={k.x + 14} y2={10} />
            <text className="icx__name" x={k.x + 18} y={13}>
              {k.name}
            </text>
          </g>
        ))}
        <g className="icx__key" data-hl="chin">
          <circle className="icx__chin" cx={9} cy={26} r={3.5} />
          <text className="icx__name" x={18} y={29}>
            只算训练最省（Chinchilla）
          </text>
        </g>
        <g className="icx__key" data-hl="opt">
          <circle className="icx__opt" cx={170} cy={26} r={3.5} />
          <text className="icx__name" x={179} y={29}>
            算上推理最省
          </text>
        </g>
        <line className="icx__axis" x1={ICX.X0} y1={base} x2={ICX.X1} y2={base} />
        <line className="icx__axis" x1={ICX.X0} y1={ICX.TOP} x2={ICX.X0} y2={base} />
        {F_TICKS.map((t) => (
          <text key={t} className="icx__tick" x={ICX.X0 - 4} y={icxY(t) + 3} textAnchor="end">
            {iaPow10(t)}
          </text>
        ))}
        <text className="icx__tick" x={ICX.X0 - 4} y={ICX.TOP + 3} textAnchor="end">
          FLOPs
        </text>
        <g className="icx__curve icx__train" data-hl="train">
          <path className="icx__line" d={train} />
          <path className="icx__hit" d={train} />
        </g>
        {infer ? (
          <g className="icx__curve icx__infer" data-hl="total">
            <path className="icx__line" d={infer} />
            <path className="icx__hit" d={infer} />
          </g>
        ) : null}
        <g className="icx__curve icx__total" data-hl="total">
          <path className="icx__line" d={total} />
          <path className="icx__hit" d={total} />
        </g>
        <circle className="icx__chin" {...at(st.chin)} r={3.5} data-hl="chin" />
        <circle className="icx__opt" {...at(st.opt)} r={3.5} data-hl="opt" />
        {N_TICKS.map((t) => (
          <text key={t} className="icx__tick" x={icxX(t)} y={base + 12} textAnchor="middle">
            {iaPow10(t)}
          </text>
        ))}
        <text className="icx__tick" x={ICX.X1} y={base + 25} textAnchor="end">
          参数量 N
        </text>
      </Board>
      <div className="icx__read">
        <p className="icx__row" data-hl="chin">
          {'只算训练最省（Chinchilla 的配比）：N = '}
          <b data-v="chin-n">{iaSci(st.chin.N)}</b>
          {'，每参数 '}
          <b data-v="chin-tpp">{slSig(st.chin.tpp)}</b>
          {' 个 token'}
        </p>
        <p className="icx__row" data-hl="opt">
          {'算上推理最省：N = '}
          <b data-v="opt-n">{iaSci(st.opt.N)}</b>
          {'，每参数 '}
          <b data-v="opt-tpp">{slSig(st.opt.tpp)}</b>
          {' 个 token'}
        </p>
        <p className="icx__row" data-hl="total">
          {'总算力（训练加推理）：'}
          <b data-v="chin-total">{iaSci(st.chin.total)}</b>
          {' 对 '}
          <b data-v="opt-total">{iaSci(st.opt.total)}</b>
          {' FLOPs，省下 '}
          <b data-v="saving">{iaPct(st.saving)}</b>
        </p>
      </div>
    </div>
  );
}

export default function InferenceCostExplorer() {
  return (
    <Explorable
      label="目标 loss 和推理需求：拖动 ℓ 和 D_inf，看训练、推理和合计的算力随参数量怎样变，以及算上推理以后最省的 N 比只算训练时小多少"
      params={[
        { key: 'l', label: 'ℓ（目标 loss）', min: 0, max: IA_LOSSES.length - 1, initial: IA_LOSS_INIT, format: (v) => IA_LOSSES[v].toFixed(1) },
        { key: 'dinf', label: 'D_inf（部署期间推理的 token 总数）', min: 0, max: IA_DINF.length - 1, initial: IA_DINF_INIT, format: (v) => IA_DINF_LABEL[v] },
      ]}
    >
      {({ l, dinf }) => (
        <>
          <InferenceCostPlot l={IA_LOSSES[l]} dinf={IA_DINF[dinf]} />
          <p className="icx__note">{`玩具的 loss 是 𝓛 = E + A/N^α + B/D^β，E = 2，α = β = 0.3，A、B 取成 N = 10⁹、D = 10¹⁰ 时两项各是 0.5，只算训练时最省的点每参数 10 个 token。loss 固定为 ℓ，N 越小要训练的 token 越多。训练每个 token 算 6N FLOPs，推理每个 token 算 2N（输入和输出的 token 都算）。两个圆点都画在合计那条曲线上。示意。`}</p>
        </>
      )}
    </Explorable>
  );
}
```

主色的细线是训练，紫色的虚线是推理，正文色的粗线是合计；两个圆点都画在合计那条线上，Chinchilla 的点是空心的。推理和合计两条线同属总算力，挂同一个 key `total`，一起亮。

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/inference-cost.test.tsx tests/unit/scaling-law.test.tsx`
Expected：`Tests  28 passed (28)`（本任务 15 个，Task 1 的 13 个不变）。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- InferenceCostExplorer（inference-aware-scaling：loss 固定时训练、推理和合计的算力随参数量怎样变） ---------- */
.icx .viz-svg { max-width: 480px; margin-inline: auto; }
.icx__axis { stroke: var(--viz-muted); stroke-width: 1; }
.viz-svg .icx__tick { font-size: 9px; fill: var(--text-2); }
.viz-svg .icx__name { font-size: 10px; fill: var(--text); }
/* 10²⁴ 这样的上标数字在等宽字体里留出整格的空，这张图的字用无衬线字体 */
.viz-svg .icx__tick, .viz-svg .icx__name { font-family: var(--font-sans); }
.icx__line { fill: none; stroke-width: 1.8; }
/* 训练用主色，推理用紫色虚线，合计用正文色的粗线；图例的短线和曲线是同一个 class */
.icx__train .icx__line { stroke: var(--accent); }
.icx__infer .icx__line { stroke: var(--viz-latent); stroke-dasharray: 4 3; }
.icx__total .icx__line { stroke: var(--text); stroke-width: 2.2; }
/* 曲线细，另画一条透明的粗线接指针；圆点画在它们上面 */
.icx__hit { fill: none; stroke: transparent; stroke-width: 10; }
.icx__chin { fill: var(--surface); stroke: var(--text); stroke-width: 1.5; }
.icx__opt { fill: var(--warn); stroke: var(--surface); stroke-width: 1; }
.icx__curve[data-hl-on] .icx__line { stroke-width: 3.2; }
.icx__opt[data-hl-on], .icx__key[data-hl-on] .icx__opt { stroke: var(--text); stroke-width: 1.5; }
.icx__chin[data-hl-on], .icx__key[data-hl-on] .icx__chin { stroke-width: 2.5; }
.viz-svg .icx__tick, .viz-svg .icx__name { pointer-events: none; }
.icx__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.icx__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.icx__read b { color: var(--accent); white-space: nowrap; }
.icx__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
.icx__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/inference-cost.test.tsx`，看到失败后恢复（先 `cp <文件> .superpowers/sdd/11a-logs/<文件名>.bak`，看完 `cp` 回来，再 `cmp` 确认一样）。第 1 到 17 条和第 30 到 32 条改 `src/lib/scaling-law.ts`（都在本任务追加的后半），第 18 到 29 条改 `src/components/viz/InferenceCostExplorer.tsx`：

1. `  return 6 * N * Dtr + 2 * N * Dinf;` 改成 `  return 6 * N * Dtr + 6 * N * Dinf;`（推理每个 token 也按 6N 算）：`7 failed`
2. `  return 6 * N * Dtr + 2 * N * Dinf;` 改成 `  return 2 * N * Dinf;`（总算力丢了训练那一项）：`11 failed`
3. `    const slope = 6 * N * D * (1 - (p.alpha * u) / (p.beta * r)) + 2 * N * Dinf;` 改成 `    const slope = 6 * N * D * (1 - (p.alpha * u) / (p.beta * r)) + 6 * N * Dinf;`（导数里推理也按 6N 算）：`7 failed`
4. `    const slope = 6 * N * D * (1 - (p.alpha * u) / (p.beta * r)) + 2 * N * Dinf;` 改成 `    const slope = 6 * N * D * (1 - (p.beta * u) / (p.alpha * r)) + 2 * N * Dinf;`（导数里 α、β 写反，玩具 α = β 看不出）：`1 failed`
5. `    const slope = 6 * N * D * (1 - (p.alpha * u) / (p.beta * r)) + 2 * N * Dinf;` 改成 `    const slope = 2 * N * Dinf - 6 * N * D;`（导数丢了 D 随 N 变的那一项）：`7 failed`
6. `  const u = (p.beta * (l - p.E)) / s;` 改成 `  const u = (p.alpha * (l - p.E)) / s;`（Chinchilla 的点上两项之比写反）：`2 failed`
7. `  return (p.B / rest) ** (1 / p.beta);` 改成 `  return (p.B / rest) ** p.beta;`（解 D 时指数写反）：`10 failed`
8. `  return (p.A / (l - p.E)) ** (1 / p.alpha);` 改成 `  return (p.A / (l - p.E)) ** (1 / p.beta);`（N 的下限用了 β）：`1 failed`
9. `  return { chin, opt, saving: 1 - opt.total / chin.total };` 改成 `  return { chin, opt, saving: 1 - opt.N / chin.N };`（省下的比例按参数量算）：`3 failed`
10. `  const point = ({ N, D }: { N: number; D: number }): IaPoint => ({ N, D, tpp: D / N, total: iaTotalFlops(N, D, Dinf) });` 改成 `  const point = ({ N, D }: { N: number; D: number }): IaPoint => ({ N, D, tpp: D / N, total: iaTotalFlops(N, D, 0) });`（读数的总算力没算推理）：`5 failed`
11. `    return Math.log10(which === 'train' ? train : which === 'infer' ? infer : train + infer);` 改成 `    return Math.log10(which === 'train' ? train : which === 'infer' ? infer : Math.max(train, infer));`（合计画成两者中较大的）：`1 failed`
12. `    for (let k = 0; k < 40; k++) {` 改成 `    for (let k = 0; k < 0; k++) {`（不二分，进出图的点取在取样点上）：`1 failed`
13. `    return { x: p, y: f(q) > hi ? hi : lo };` 改成 `    return { x: p, y: f(q) > hi ? lo : hi };`（交点落到另一条边框上）：`1 failed`
14. `  if (m === '10.00') {` 改成 `  if (m === '10.01') {`（尾数进位到 10 时不改指数）：`1 failed`
15. `export const IA_DINF_INIT = 3;` 改成 `export const IA_DINF_INIT = 2;`（D_inf 的初值是 10¹¹）：`1 failed`
16. `export const IA_LOSS_INIT = 2;` 改成 `export const IA_LOSS_INIT = 3;`（ℓ 的初值是 2.8）：`1 failed`
17. `export const IA_DINF_LABEL = ['0', '10¹⁰', '10¹¹', '10¹²', '10¹³'] as const;` 改成 `export const IA_DINF_LABEL = ['0', '10¹³', '10¹²', '10¹¹', '10¹⁰'] as const;`（D_inf 的名字倒过来）：`2 failed`
18. `  { cls: 'icx__infer', hl: 'total', name: '推理', x: 58 },` 改成 `  { cls: 'icx__infer', hl: 'train', name: '推理', x: 58 },`（推理的图例挂错 key）：`2 failed`
19. `        <circle className="icx__chin" {...at(st.chin)} r={3.5} data-hl="chin" />` 改成 `        <circle className="icx__chin" {...at(st.opt)} r={3.5} data-hl="chin" />`（空心圆点画在算上推理的点）：`1 failed`
20. `          <b data-v="opt-n">{iaSci(st.opt.N)}</b>` 改成 `          <b data-v="opt-n">{iaSci(st.chin.N)}</b>`（算上推理那一行显示 Chinchilla 的 N）：`2 failed`
21. `          <b data-v="opt-total">{iaSci(st.opt.total)}</b>` 改成 `          <b data-v="opt-total">{iaSci(st.chin.total)}</b>`（两个总算力显示同一个）：`2 failed`
22. `          <b data-v="saving">{iaPct(st.saving)}</b>` 改成 `          <b data-v="saving">{iaPct(1 - st.saving)}</b>`（显示的是剩下的比例）：`2 failed`
23. `        <p className="icx__row" data-hl="total">` 改成 `        <p className="icx__row" data-hl="opt">`（总算力的读数挂错 key）：`1 failed`
24. `  const train = icxPath(icxCurveFn('train', l, dinf));` 改成 `  const train = icxPath(icxCurveFn('total', l, dinf));`（训练那条曲线画成合计）：`2 failed`
25. `const N_TICKS = [8, 9, 10, 11];` 改成 `const N_TICKS = [8, 9, 10];`（横轴少了 10¹¹ 的刻度）：`1 failed`
26. `  { cls: 'icx__total', hl: 'total', name: '合计（训练加推理）', x: 112 },` 改成 `  { cls: 'icx__total', hl: 'total', name: '合计', x: 112 },`（图例换了说法）：`1 failed`
27. `        { key: 'l', label: 'ℓ（目标 loss）',` 改成 `        { key: 'l', label: 'ℓ',`（滑块的名字只剩字母）：`1 failed`
28. `format: (v) => IA_DINF_LABEL[v] }` 改成 `format: (v) => String(v) }`（D_inf 的滑块显示档位）：`1 failed`
29. `<InferenceCostPlot l={IA_LOSSES[l]} dinf={IA_DINF[dinf]} />` 改成 `<InferenceCostPlot l={IA_LOSSES[dinf]} dinf={IA_DINF[l]} />`（两个滑块接反）：`1 failed`
30. `    if (Math.abs(b.y - a.y) <= 0.15 || b.x - a.x < 0.002) return;` 改成 `    return;`（陡的地方不补点）：`2 failed`
31. `    if (!inside(mid.y)) throw new Error('the curve leaves the plot between two points inside it');` 改成 `    if (false) throw new Error('x');`（补点时中间那一点出了图也不报错）：`1 failed`
32. `      if (state === 'after') throw new Error('the curve comes back into the plot');` 改成 `      if (false) throw new Error('x');`（曲线出了图又回来也不报错）：`1 failed`

第 1、3 条是推理每个 token 按 $6N$ 算，第 2 条是丢了训练那一项，第 4、5 条是导数的正负号写反，第 7 条是解 $D$ 时指数写反，第 12、13、30 到 32 条是曲线进出图和补点的边界与守卫，第 18 到 29 条是图里的曲线、圆点、读数和滑块的对调与改名。

- [ ] **Step 8: README**

`README.md`，图组件清单，在 `MlpBackpropStepper` 那一条前面插入一条（接在 `ScalingLawExplorer` 后面）：

原文：

```yaml
  - `MlpBackpropStepper`（
```

改成：

```yaml
  - `InferenceCostExplorer`（inference-aware-scaling，`client:visible`）：Explorable，两个滑块（ℓ：目标 loss，2.5、2.6、…、3.0，初值 2.7；D_inf：部署期间推理的 token 总数，0、10¹⁰、10¹¹、10¹²、10¹³，初值 10¹²）。玩具的 loss 和 `ScalingLawExplorer` 同一个式子，α = β = 0.3，只算训练时最省的点每参数 10 个 token。横轴 log N，纵轴 log FLOPs，loss 固定为 ℓ：主色是训练的算力 6N·D(N)（N 越小要训练的 token 越多，靠近 N 的下限时趋于无穷），紫色虚线是推理的算力 2N·D_inf（D_inf = 0 时不画），正文色的粗线是两者之和；空心圆点是只算训练最省的 N（Chinchilla 的配比），警示色的圆点是算上推理最省的 N，都画在合计那条曲线上。曲线每 0.05 个数量级取一个点，靠近 N 的下限、曲线很陡的地方再补点，只画落在图里的部分，进出图的地方二分出和边框的交点。读数是两个点的 N 和每参数 token 数、两个总算力和省下的比例。玩具和求解在 `src/lib/scaling-law.ts` 的后半（`ia` 开头），和 `solutions/pretraining/inference_aware_scaling.py` 同一套：最省的 N 在 N 的下限和 Chinchilla 的 N 之间对 ln N 二分总算力的导数；`InferenceCostPlot`（`l`、`dinf`）是不带滑块的那一部分（单元测试用）。联动 key：`train`（训练的曲线和图例）、`total`（推理和合计的曲线、它们的图例、总算力的读数）、`chin`（空心圆点、它的图例、只算训练那一行读数）、`opt`（警示色的圆点、它的图例、算上推理那一行读数）。读数的行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `icx__` 一节。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  121 passed (121)`、`Tests  1060 passed (1060)`；pytest `910 passed`；`100 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`
Expected：`910 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test`
Expected：0 failed，`1393 passed`、`11 skipped`（这个任务只加单元测试）。跑完 `lsof -nP -iTCP:4397 -sTCP:LISTEN` 没有输出。

图里的字（`src/lib/` 和组件里的中文字符串）照页面的措辞和缩写规则（构建只查 MDX，见「10c 审核后确认的事实」）：

```bash
command grep -n "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少" src/lib/scaling-law.ts src/components/viz/InferenceCostExplorer.tsx
for f in src/lib/scaling-law.ts src/components/viz/InferenceCostExplorer.tsx; do python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^\s*(//|/?\*).*$","",s); print(sys.argv[1].split("/")[-1], sorted({w for t in re.findall(r"[\x27\x60\"]([^\x27\x60\"\n]*[\u4e00-\u9fff][^\x27\x60\"\n]*)[\x27\x60\"]|>([^<>{}\n]*[\u4e00-\u9fff][^<>{}\n]*)<", s) for x in t for w in re.findall(r"(?<![A-Za-z0-9_])[A-Z][A-Z0-9]+(?![A-Za-z0-9_])", x)}))' "$f"; done
```

Expected：第一条没有输出；第二条打印 `scaling-law.ts []`、`InferenceCostExplorer.tsx []`。

Run: `git diff -U0 -- src/lib/scaling-law.ts | command grep -c '^-[^-]'`
Expected：`0`（Task 1 写的行一行都没改）。

- [ ] **Step 10: 提交**

```bash
git add src/lib/scaling-law.ts src/components/viz/InferenceCostExplorer.tsx tests/unit/inference-cost.test.tsx src/styles/viz.css README.md
git commit -m "feat: InferenceCostExplorer for inference-aware-scaling (the scaling-laws toy at α = β = 0.3 with a target loss ℓ from 2.5 to 3.0 and lifetime inference tokens D_inf from 0 to 10¹³; at fixed ℓ the plot draws the training cost 6N·D(N), the inference cost 2N·D_inf and their sum against N on log axes, clipped where they leave the plot, with a hollow dot at the Chinchilla N and a filled dot at the cheapest N once inference counts, found by bisecting the derivative of the total in ln N between the smallest N that reaches ℓ and the Chinchilla N; the readouts give both N with their tokens per parameter, both totals and the saving, and the unit test also reproduces Sardana et al.'s worked examples with Chinchilla's coefficients, the twins of inference_aware_scaling.py)"
```

---

### Task 4: inference-aware-scaling 知识点（纯 Python 解法 + 页面 + E2E），pretraining 模块的第二页；scaling-laws 加指针并互为 related

**推荐模型：** standard（内容照抄；scaling-laws 一句和 `related`、它的 spec 一处、README 两处按原文替换）

**Files:**
- Create: `solutions/pretraining/inference_aware_scaling.py`、`solutions/pretraining/test_inference_aware_scaling.py`、`src/content/topics/pretraining/inference-aware-scaling.mdx`、`tests/e2e/inference-aware-scaling.spec.ts`
- Modify: `src/content/topics/pretraining/scaling-laws.mdx`（「直觉」最后一段末尾、`related`；Task 2 的页面）、`tests/e2e/scaling-laws.spec.ts`（`related` 的断言）、`README.md`（联动 key、现有的解法）

**Interfaces:**
- Consumes：Task 3 的 `InferenceCostExplorer`（默认导出）和四个联动 key（`train`、`total`、`chin`、`opt`）；Task 2 的 `scaling_laws.py`（`toy_params`、`chinchilla_loss`、`compute_optimal`）和 scaling-laws 的页面标题。
- Produces：
  - 页面 `pretraining/inference-aware-scaling`：标题「超过 Chinchilla：推理成本、过训练与下游指标的预测」，`order: 2`，5 道题 `overtrain-why`（概念）、`overtrain-derive`（计算）、`overtrain-fit`（概念）、`overtrain-downstream`（开放）、`overtrain-loss-vs-task`（对比）；没有手撕题（Design decision 11）；`related: [scaling-laws]`。
  - `inference_aware_scaling.py`：从同目录的 `scaling_laws.py` 导入 `toy_params`；区域外的 `TOY_EXP`（0.3）、`LOSSES`、`D_INF`、`figure_readouts(l, d_inf)`；区域里的 `tokens_for_loss(n, l, e, a, b, alpha, beta)`（$N$ 到不了 loss 时报 `ValueError`）、`total_flops(n, d_tr, d_inf)`、`chinchilla_at_loss(l, e, a, b, alpha, beta)`（返回 `(N, D)`）、`optimal_with_inference(l, d_inf, e, a, b, alpha, beta, iters=100)`（返回 `(N, D)`）。后面的任务不导入它。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/pretraining/test_inference_aware_scaling.py`：

```python
import math

import numpy as np
import pytest

from inference_aware_scaling import (
    D_INF,
    LOSSES,
    TOY_EXP,
    chinchilla_at_loss,
    figure_readouts,
    optimal_with_inference,
    tokens_for_loss,
    total_flops,
)
from scaling_laws import chinchilla_loss, compute_optimal, toy_params

TOY = (*toy_params(TOY_EXP, TOY_EXP), TOY_EXP, TOY_EXP)  # (E, A, B, α, β)
# 2401.00448 v3 §2 用的系数（Chinchilla 的拟合，α、β 取 De Vries 的 0.336、0.283）
SARDANA = (1.69, 406.4, 410.7, 0.336, 0.283)


def n_min(l, e, a, b, alpha, beta):
    return (a / (l - e)) ** (1 / alpha)


def grid_optimum(l, d_inf, e, a, b, alpha, beta):
    """在 N 的下限和 Chinchilla 的 N 之间对 log10 N 做细网格搜索（步长 1e-5），返回总算力最低的 log10 N。"""
    lo = math.log10(n_min(l, e, a, b, alpha, beta))
    hi = math.log10(chinchilla_at_loss(l, e, a, b, alpha, beta)[0])
    x = np.arange(lo + 1e-5, hi, 1e-5)
    n = 10**x
    d = (b / (l - e - a / n**alpha)) ** (1 / beta)
    return x[np.argmin(6 * n * d + 2 * n * d_inf)]


def test_tokens_for_loss_reach_the_loss_and_small_models_cannot():
    for l in LOSSES:
        lower = n_min(l, *TOY)
        for k in [1.5, 3, 10, 100]:
            d = tokens_for_loss(k * lower, l, *TOY)
            assert chinchilla_loss(k * lower, d, *TOY) == pytest.approx(l, abs=1e-12)
        # N 越小要的 token 越多
        assert tokens_for_loss(2 * lower, l, *TOY) > tokens_for_loss(4 * lower, l, *TOY)
        with pytest.raises(ValueError):
            tokens_for_loss(0.999 * lower, l, *TOY)
    # ℓ = 2.5 时下限正好是 10⁹
    assert n_min(2.5, *TOY) == pytest.approx(1e9, rel=1e-12)


def test_training_is_6n_and_inference_2n_per_token():
    assert total_flops(2, 3, 5) == 6 * 2 * 3 + 2 * 2 * 5
    assert total_flops(1e9, 1e10, 0) == 6e19
    assert total_flops(1e9, 0, 1e12) == 2e21


@pytest.mark.parametrize("alpha,beta", [(0.3, 0.3), (0.15, 0.5), (0.5, 0.2)])
def test_without_inference_it_is_the_closed_form_optimum(alpha, beta):
    e, a, b = toy_params(alpha, beta)
    for l in [2.5, 2.8, 3.0]:
        n, d = chinchilla_at_loss(l, e, a, b, alpha, beta)
        assert chinchilla_loss(n, d, e, a, b, alpha, beta) == pytest.approx(l, abs=1e-12)
        n2, _ = compute_optimal(6 * n * d, a, b, alpha, beta)
        assert n2 == pytest.approx(n, rel=1e-10)
        # 参数那一项和数据那一项之比是 β : α
        assert (a / n**alpha) / (b / d**beta) == pytest.approx(beta / alpha, rel=1e-10)
        assert optimal_with_inference(l, 0, e, a, b, alpha, beta) == (n, d)
    n, d = chinchilla_at_loss(2.7, *TOY)
    assert d / n == pytest.approx(10, rel=1e-10)


def test_bisection_finds_the_minimum_of_the_total_cost():
    for l in LOSSES:
        n_chin = chinchilla_at_loss(l, *TOY)[0]
        for d_inf in D_INF[1:]:
            n, d = optimal_with_inference(l, d_inf, *TOY)
            assert abs(math.log10(n) - grid_optimum(l, d_inf, *TOY)) < 2e-5
            assert n_min(l, *TOY) < n < n_chin
            assert chinchilla_loss(n, d, *TOY) == pytest.approx(l, abs=1e-12)
            cost = lambda m: total_flops(m, tokens_for_loss(m, l, *TOY), d_inf)
            assert cost(n) < cost(1.01 * n) and cost(n) < cost(n / 1.01)


def test_more_inference_means_smaller_and_longer():
    for l in LOSSES:
        r = [figure_readouts(l, d) for d in D_INF]
        for x, y in zip(r, r[1:]):
            assert y["opt"]["n"] < x["opt"]["n"]
            assert y["opt"]["tpp"] > x["opt"]["tpp"]
            assert y["saving"] > x["saving"]
        assert r[0]["saving"] == 0


def sardana(n_quality, d_inf):
    """「Chinchilla 质量」的 loss：n_quality 个参数在只算训练最省的配比下的 loss；返回算上推理以后的 N、数据的倍数、省下的比例和 FLOPs。"""
    e, a, b, alpha, beta = SARDANA
    d_q = (beta * b / (alpha * a / n_quality**alpha)) ** (1 / beta)
    l = chinchilla_loss(n_quality, d_q, *SARDANA)
    n, d = optimal_with_inference(float(l), d_inf, *SARDANA)
    before, after = total_flops(n_quality, d_q, d_inf), total_flops(n, d, d_inf)
    return float(l), n, d / d_q, 1 - after / before, before - after


def test_reproduces_the_worked_examples_of_sardana_et_al():
    # v3 §2：7B 的质量、推理 10¹¹ token，训 6B，数据是 1.18 倍
    _, n, ratio, _, _ = sardana(7e9, 1e11)
    assert n == pytest.approx(6.0e9, rel=0.01)
    assert ratio == pytest.approx(1.18, abs=0.005)
    # v3 §2：30B 的质量、推理 10¹³ token，训 13.6B，数据 2.84 倍，总 FLOPs 少 28%；loss 是表 2 的 1.96
    l, n, ratio, save, _ = sardana(30e9, 1e13)
    assert n == pytest.approx(13.6e9, rel=0.005)
    assert ratio == pytest.approx(2.84, abs=0.005)
    assert save == pytest.approx(0.28, abs=0.005)
    assert l == pytest.approx(1.96, abs=0.005)
    # v3 图 1：13B、推理 2T token，改训 7B，总算力少 1.7×10²² FLOPs（17%）
    _, n, _, save, cut = sardana(13e9, 2e12)
    assert n == pytest.approx(7e9, rel=0.01)
    assert save == pytest.approx(0.17, abs=0.005)
    assert cut == pytest.approx(1.7e22, rel=0.01)


@pytest.mark.parametrize(
    "l,d_inf,want",
    [
        (2.7, 1e12, (3.28e9, 9.89e8, 220, 7.21e21, 3.27e21, 0.546)),
        (2.5, 1e13, (1.01e10, 2.36e9, 589, 2.08e23, 6.70e22, 0.677)),
        (3.0, 1e10, (1.00e9, 7.20e8, 20.0, 8.00e19, 7.66e19, 0.043)),
        (2.6, 1e13, (5.49e9, 1.15e9, 977, 1.12e23, 3.09e22, 0.723)),
    ],
)
def test_figure_readouts(l, d_inf, want):
    # 本页「图示」一节的读数（三位有效数字）
    r = figure_readouts(l, d_inf)
    n_chin, n_opt, tpp, chin_total, opt_total, save = want
    assert r["chin"]["n"] == pytest.approx(n_chin, rel=0.005)
    assert r["chin"]["tpp"] == pytest.approx(10, rel=1e-10)
    assert r["opt"]["n"] == pytest.approx(n_opt, rel=0.005)
    assert r["opt"]["tpp"] == pytest.approx(tpp, rel=0.005)
    assert r["chin"]["total"] == pytest.approx(chin_total, rel=0.005)
    assert r["opt"]["total"] == pytest.approx(opt_total, rel=0.005)
    assert r["saving"] == pytest.approx(save, abs=0.0005)
```

倒数第二个测试用 Sardana 等（2401.00448）v3 的系数（$E = 1.69$、$A = 406.4$、$B = 410.7$、$\alpha = 0.336$、$\beta = 0.283$）复现他们的三个例子：v3 §2 的 7B（推理 $10^{11}$ 个 token，训 6B、数据 1.18 倍）和 30B（推理 $10^{13}$ 个 token，训 13.6B、数据 2.84 倍、总 FLOPs 少 28%，loss 是表 2 的 1.96），v3 图 1 的 13B（推理 2T token，训 7B、少 $1.7\times10^{22}$ FLOPs、17%）；本计划的代码算出的数和论文写的对得上（Design decision 4）。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/pretraining/test_inference_aware_scaling.py`
Expected：`ModuleNotFoundError: No module named 'inference_aware_scaling'`，`1 error during collection`。

- [ ] **Step 3: 解法**

新建 `solutions/pretraining/inference_aware_scaling.py`：

```python
"""inference-aware-scaling 的代码：loss 固定时要训练的 token 数、训练加推理的总算力、只算训练最省的点、算上推理以后最省的点。

纯 Python。N 是总参数量，D_tr 是训练 token 数，D_inf 是部署期间推理的 token 总数（输入和输出的 token 都算）。
训练每个 token 算 6N FLOPs，推理每个 token 算 2N（2401.00448 的式 3）。
玩具和 src/lib/scaling-law.ts 的后半一样，本页「图示」一节的读数由它算出：loss 是 scaling_laws.py 的玩具，α = β = 0.3。
"""

import math

from scaling_laws import toy_params

TOY_EXP = 0.3
LOSSES = [2.5, 2.6, 2.7, 2.8, 2.9, 3.0]
D_INF = [0, 1e10, 1e11, 1e12, 1e13]


# @region:main
def tokens_for_loss(n, l, e, a, b, alpha, beta):
    # @step:1 loss 固定为 ℓ：N 给定时解 ℓ = E + A/N^α + B/D^β，得到要训练的 token 数
    rest = l - e - a / n**alpha
    # ⚠️ A/N^α 不小于 ℓ − E 时，数据再多也到不了 ℓ：N 有下限
    if rest <= 0:
        raise ValueError("this N cannot reach the loss")
    return (b / rest) ** (1 / beta)  # @hl:train


def total_flops(n, d_tr, d_inf):
    # @step:2 训练每个 token 6N（前向加反向），推理每个 token 2N（只有前向）
    return 6 * n * d_tr + 2 * n * d_inf  # @hl:total


def chinchilla_at_loss(l, e, a, b, alpha, beta):
    # @step:3 只算训练时最省的点：αA/N^α = βB/D^β，两项加起来是 ℓ − E
    s = alpha + beta
    u, v = beta * (l - e) / s, alpha * (l - e) / s  # @hl:chin
    return (a / u) ** (1 / alpha), (b / v) ** (1 / beta)


def optimal_with_inference(l, d_inf, e, a, b, alpha, beta, iters=100):
    # @step:4 算上推理：总算力对 ln N 的导数在 N 的下限是负无穷，在 Chinchilla 的 N 是 2N·D_inf，中间单调，二分找它为 0 的点
    n_chin, d_chin = chinchilla_at_loss(l, e, a, b, alpha, beta)
    if d_inf == 0:
        return n_chin, d_chin
    lo, hi = math.log((a / (l - e)) ** (1 / alpha)), math.log(n_chin)
    for _ in range(iters):
        mid = (lo + hi) / 2
        n = math.exp(mid)
        u = a / n**alpha
        r = l - e - u
        d = (b / r) ** (1 / beta)
        slope = 6 * n * d * (1 - alpha * u / (beta * r)) + 2 * n * d_inf  # @hl:opt
        # 💡 导数为 0：N 再小一点，推理省下的算力正好等于为了同样的 loss 多花的训练算力
        if slope > 0:
            hi = mid
        else:
            lo = mid
    n = math.exp((lo + hi) / 2)
    return n, tokens_for_loss(n, l, e, a, b, alpha, beta)
# @endregion


def figure_readouts(l, d_inf):
    # 本页图里的读数：两个点的 N、每参数 token 数、总算力，以及总算力省下的比例
    e, a, b = toy_params(TOY_EXP, TOY_EXP)
    out = {}
    for key, (n, d) in (
        ("chin", chinchilla_at_loss(l, e, a, b, TOY_EXP, TOY_EXP)),
        ("opt", optimal_with_inference(l, d_inf, e, a, b, TOY_EXP, TOY_EXP)),
    ):
        out[key] = {"n": n, "tpp": d / n, "total": total_flops(n, d, d_inf)}
    out["saving"] = 1 - out["opt"]["total"] / out["chin"]["total"]
    return out
```

区域里最长的一行 87 列（汉字按两列算，`# @hl` 标记和 `# @step` 那一行不算），1280 下代码框不横向滚动。二分 100 次以后区间比浮点数的精度还窄，两种 Python 的结果一样。

- [ ] **Step 4: 跑测试，确认通过（两种 Python）**

Run: `npm run test:py -- solutions/pretraining/test_inference_aware_scaling.py solutions/pretraining/test_scaling_laws.py`
Expected：`23 passed`（本任务 12 个，Task 2 的 11 个不变）。

Run: `/private/tmp/p8d-t215/bin/python -m pytest solutions/pretraining`（在仓库根目录跑；没有这个 venv 就跳过，在报告里说）
Expected：`23 passed`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/pretraining/test_inference_aware_scaling.py -q -o addopts=`，看到失败后恢复（先 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`，再 `cp solutions/pretraining/inference_aware_scaling.py .superpowers/sdd/11a-logs/inference_aware_scaling.py.bak`，看完 `cp` 回来，再 `cmp`）：

1. `    return 6 * n * d_tr + 2 * n * d_inf  # @hl:total` 改成 `    return 6 * n * d_tr + 6 * n * d_inf  # @hl:total`（推理每个 token 也按 6N 算）：`7 failed`
2. `    return 6 * n * d_tr + 2 * n * d_inf  # @hl:total` 改成 `    return 2 * n * d_inf  # @hl:total`（总算力丢了训练那一项）：`8 failed`
3. `        slope = 6 * n * d * (1 - alpha * u / (beta * r)) + 2 * n * d_inf  # @hl:opt` 改成 `        slope = 6 * n * d * (1 - alpha * u / (beta * r)) + 6 * n * d_inf  # @hl:opt`（导数里推理也按 6N 算）：`7 failed`
4. `        slope = 6 * n * d * (1 - alpha * u / (beta * r)) + 2 * n * d_inf  # @hl:opt` 改成 `        slope = 6 * n * d * (1 - beta * u / (alpha * r)) + 2 * n * d_inf  # @hl:opt`（导数里 α、β 写反，玩具 α = β 看不出）：`1 failed`
5. `        slope = 6 * n * d * (1 - alpha * u / (beta * r)) + 2 * n * d_inf  # @hl:opt` 改成 `        slope = 2 * n * d_inf - 6 * n * d  # @hl:opt`（导数丢了 D 随 N 变的那一项）：`7 failed`
6. `    u, v = beta * (l - e) / s, alpha * (l - e) / s  # @hl:chin` 改成 `    u, v = alpha * (l - e) / s, beta * (l - e) / s  # @hl:chin`（Chinchilla 的点上两项之比写反）：`3 failed`
7. `    return (b / rest) ** (1 / beta)  # @hl:train` 改成 `    return (b / rest) ** beta  # @hl:train`（解 D 时指数写反）：`8 failed`
8. `    lo, hi = math.log((a / (l - e)) ** (1 / alpha)), math.log(n_chin)` 改成 `    lo, hi = math.log((a / (l - e)) ** (1 / beta)), math.log(n_chin)`（N 的下限用了 β）：`1 failed`
9. `    out["saving"] = 1 - out["opt"]["total"] / out["chin"]["total"]` 改成 `    out["saving"] = 1 - out["opt"]["n"] / out["chin"]["n"]`（省下的比例按参数量算）：`4 failed`
10. `        out[key] = {"n": n, "tpp": d / n, "total": total_flops(n, d, d_inf)}` 改成 `        out[key] = {"n": n, "tpp": d / n, "total": total_flops(n, d, 0)}`（读数的总算力没算推理）：`5 failed`
11. `    if d_inf == 0:` 改成 `    if d_inf <= 1e10:`（推理不多时直接用 Chinchilla 的点）：`3 failed`
12. `        if slope > 0:` 改成 `        if slope < 0:`（二分的方向反了）：`7 failed`
13. `    if rest <= 0:` 改成 `    if rest < -1:`（N 到不了 loss 时不报错）：`1 failed`

第 1、3 条是推理每个 token 按 $6N$ 算，第 2 条是总算力丢了训练那一项，第 11 条是推理不多时直接用 Chinchilla 的点，第 12 条是二分的方向反了，第 13 条是 $N$ 到不了 loss 时不报错。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/inference-aware-scaling.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'pretraining/inference-aware-scaling/';
const TITLE = '「超过 Chinchilla：推理成本、过训练与下游指标的预测」那一页';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const LINES = {
  train: ['return (b / rest) ** (1 / beta)'],
  total: ['return 6 * n * d_tr + 2 * n * d_inf'],
  chin: ['u, v = beta * (l - e) / s, alpha * (l - e) / s'],
  opt: ['slope = 6 * n * d * (1 - alpha * u / (beta * r)) + 2 * n * d_inf'],
} as const;
/** 每个 key 在图里挂了几个元素（D_inf > 0 时）：train 是训练的曲线和图例；total 是推理和合计的曲线、两个图例和一行读数；chin、opt 各是圆点、图例和一行读数 */
const IN_FIG = { train: 2, total: 5, chin: 3, opt: 3 } as const;
const S = { l: 'ℓ（目标 loss）', dinf: 'D_inf（部署期间推理的 token 总数）' } as const;

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, k: keyof typeof S) => fig.getByRole('slider', { name: S[k], exact: true });
const reads = (fig: Locator) => Promise.all(['chin-n', 'chin-tpp', 'opt-n', 'opt-tpp', 'chin-total', 'opt-total', 'saving'].map((k) => fig.locator(`[data-v="${k}"]`).textContent()));

test('ℓ = 2.7 and D_inf = 10¹² start at 3.28×10⁹ against 9.89×10⁸ and a 54.6% saving, and each slider moves its own input', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.icx');
  const at = async (l: string, dinf: string, label: string) => {
    await expect(box).toHaveAttribute('data-l', l);
    await expect(box).toHaveAttribute('data-dinf', dinf);
    await expect(slider(fig, 'l')).toHaveAttribute('aria-valuetext', l);
    await expect(slider(fig, 'dinf')).toHaveAttribute('aria-valuetext', label);
  };
  await at('2.7', '1000000000000', '10¹²');
  await expect(fig.locator('.icx__curve')).toHaveCount(3);
  expect(await reads(fig)).toEqual(['3.28×10⁹', '10.0', '9.89×10⁸', '220', '7.21×10²¹', '3.27×10²¹', '54.6%']);

  await slider(fig, 'dinf').press('Home');
  await at('2.7', '0', '0');
  expect(await reads(fig)).toEqual(['3.28×10⁹', '10.0', '3.28×10⁹', '10.0', '6.47×10²⁰', '6.47×10²⁰', '0.0%']);
  // 没有推理时没有推理那条线，两个圆点重合
  await expect(fig.locator('.icx__curve')).toHaveCount(2);
  await expect(fig.locator('.icx__curve.icx__infer')).toHaveCount(0);
  const dot = (cls: string) => fig.locator(`circle.${cls}[data-hl]`).evaluate((c) => [c.getAttribute('cx'), c.getAttribute('cy')]);
  expect(await dot('icx__opt')).toEqual(await dot('icx__chin'));
  await slider(fig, 'dinf').press('End');
  await at('2.7', '10000000000000', '10¹³');
  expect(await reads(fig)).toEqual(['3.28×10⁹', '10.0', '6.36×10⁸', '1499', '6.63×10²²', '1.64×10²²', '75.3%']);
  await slider(fig, 'l').press('Home');
  await at('2.5', '10000000000000', '10¹³');
  expect(await reads(fig)).toEqual(['1.01×10¹⁰', '10.0', '2.36×10⁹', '589', '2.08×10²³', '6.70×10²²', '67.7%']);
  await slider(fig, 'l').press('End');
  await at('3.0', '10000000000000', '10¹³');
  expect(await reads(fig)).toEqual(['1.00×10⁹', '10.0', '1.65×10⁸', '4003', '2.01×10²²', '3.96×10²¹', '80.2%']);
  for (let i = 0; i < 2; i++) await slider(fig, 'dinf').press('ArrowLeft');
  await at('3.0', '100000000000', '10¹¹');
  expect(await reads(fig)).toEqual(['1.00×10⁹', '10.0', '3.99×10⁸', '89.8', '2.60×10²⁰', '1.65×10²⁰', '36.4%']);
  await slider(fig, 'l').press('ArrowLeft');
  await at('2.9', '100000000000', '10¹¹');
  expect(await reads(fig)).toEqual(['1.42×10⁹', '10.0', '6.22×10⁸', '68.5', '4.05×10²⁰', '2.84×10²⁰', '30.0%']);
  expect(errors).toEqual([]);
});

test('each linked line lights its curves, dot or readout, and pointing at the figure lights the line', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  for (const key of ['train', 'total', 'chin', 'opt'] as const) {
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
  const opt = fig.locator('circle.icx__opt[data-hl="opt"]');
  await opt.scrollIntoViewIfNeeded();
  await point(opt, mobile);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText(LINES.opt[0]);
  await expect(page.locator('[data-hl-on]')).toHaveCount(IN_FIG.opt + 1);
  const chin = fig.locator('circle.icx__chin[data-hl="chin"]');
  await point(chin, mobile);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText(LINES.chin[0]);
  const row = fig.locator('.icx__row[data-hl="total"]');
  await point(row, mobile);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText(LINES.total[0]);
  await expect(fig.locator('.icx__curve[data-hl-on]')).toHaveCount(2);
});

test('the code solves for the tokens, adds the two costs and bisects the derivative, and the page has five questions with one 对比 and no 手撕', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/pretraining/inference_aware_scaling.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def tokens_for_loss(n, l, e, a, b, alpha, beta):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(5); // 4 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(4);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(0);
  await expect(page.locator('#interview .qi[data-type="计算"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="概念"]')).toHaveCount(2);
  await expect(page.locator('#interview .qi[data-type="开放"]')).toHaveCount(1);
  const article = page.locator('.article');
  await expect(article).toContainText('「参数量与 FLOPs（6ND）」那一页');
  await expect(article).toContainText('「Scaling law：Kaplan、Chinchilla 与怎样拟合」那一页');
  await expect(article).toContainText('「Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT」那一页');
  await expect(article).toContainText('「RL scaling：ProRL 与 ScaleRL」那一页');
});

test('training takes the accent colour, inference a dashed purple, the total the text colour, and the two dots stand apart, in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  const fig = await open(page);
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'strokeDasharray' | 'strokeWidth') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const want = { train: await tokenColor(page, '--accent'), infer: await tokenColor(page, '--viz-latent'), total: await tokenColor(page, '--text') };
  for (const [k, colour] of Object.entries(want)) {
    expect(await style(fig.locator(`.icx__curve.icx__${k} .icx__line`), 'stroke'), k).toBe(colour);
    // 图例的短线和曲线一样
    expect(await style(fig.locator(`.icx__key.icx__${k} .icx__line`), 'stroke'), k).toBe(colour);
    expect(await style(fig.locator(`.icx__curve.icx__${k} .icx__hit`), 'stroke'), k).toBe('rgba(0, 0, 0, 0)');
  }
  expect(await style(fig.locator('.icx__curve.icx__infer .icx__line'), 'strokeDasharray')).toBe('4px, 3px');
  expect(await style(fig.locator('.icx__curve.icx__train .icx__line'), 'strokeDasharray')).toBe('none');
  expect(await style(fig.locator('.icx__curve.icx__total .icx__line'), 'strokeWidth')).toBe('2.2px');
  expect(await style(fig.locator('circle.icx__opt[data-hl]'), 'fill')).toBe(await tokenColor(page, '--warn'));
  expect(await style(fig.locator('circle.icx__chin[data-hl]'), 'fill')).toBe(await tokenColor(page, '--surface'));
  expect(await style(fig.locator('circle.icx__chin[data-hl]'), 'stroke')).toBe(want.total);
});

/** 出了画板的字，和图例里相互压住的段 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.icx svg').evaluate((svg: SVGSVGElement) => {
    const vb = svg.viewBox.baseVal;
    const out: string[] = [];
    // 左右各留 1.5 个单位；上下留 0.5：getBBox 的高度含字体的上下留白，比字形本身高，各平台的字体也不一样
    for (const t of svg.querySelectorAll<SVGTextElement>('text')) {
      const b = t.getBBox();
      if (b.x < vb.x + 1.5 || b.y < vb.y + 0.5 || b.x + b.width > vb.x + vb.width - 1.5 || b.y + b.height > vb.y + vb.height - 0.5) out.push(`画板：${t.textContent}`);
    }
    // 第一行图例的三段（短线加名字），第二行的两段（圆点加名字）
    const keys = [...svg.querySelectorAll<SVGGraphicsElement>('.icx__key')].map((g) => g.getBBox());
    if (keys.length !== 5) out.push(`图例有 ${keys.length} 段`);
    for (let i = 0; i < keys.length; i++)
      for (let j = i + 1; j < keys.length; j++) {
        const a = keys[i];
        const b = keys[j];
        if (a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height) out.push(`图例 ${i} 和 ${j}`);
      }
    return out;
  });
}

test('the figure fits, and the labels stay on the board at the four corners of the sliders', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  const box = fig.locator('.icx');
  for (const lk of ['Home', 'End'] as const) {
    await slider(fig, 'l').press(lk);
    for (const dk of ['Home', 'End'] as const) {
      await slider(fig, 'dinf').press(dk);
      await expect(box).toHaveAttribute('data-dinf', dk === 'Home' ? '0' : '10000000000000');
      expect(await stray(fig), `${lk} ${dk}`).toEqual([]);
    }
  }
  await expectFiguresFit(page);
});

test('scaling-laws and params-flops point here, scaling-laws lists it as related both ways, and it is the second page of the module', async ({ page }) => {
  test.slow();
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['scaling-laws']);
  for (const p of ['pretraining/scaling-laws/', 'transformer/params-flops/']) {
    await page.goto(p);
    await expect(page.locator('.article'), p).toContainText(TITLE);
  }
  await page.goto('pretraining/scaling-laws/');
  await expect(page.locator('#related a[href$="pretraining/inference-aware-scaling/"]')).toHaveCount(1);
  await page.goto('pretraining/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 2)).toEqual(['scaling-laws', 'inference-aware-scaling']);
  await expect(page.locator('article[data-topic="inference-aware-scaling"]')).toContainText('5 道面试题 · 含手撕');
});
```

`[data-hl-on]` 的个数按 Task 3 的结构数：`train` 是训练的曲线和它的图例（2 个）；`total` 是推理和合计两条曲线、它们的两个图例和总算力那一行读数（5 个）；`chin`、`opt` 各是一个圆点、它的图例和一行读数（3 个）；各加上代码一行。两个滑块在初值和两端都断言 `aria-valuetext`。「放得下」那条在 $\ell$、$D_{\text{inf}}$ 的四个角用 `getBBox` 查文字不出画板、两行图例的五段不相互压住；两个圆点在所有设置下都在图里，由 Task 3 的单元测试查。

- [ ] **Step 7: 跑 E2E，确认失败**

这一步在写页面和改 scaling-laws 之前跑。

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/inference-aware-scaling.spec.ts`
Expected：`100 page(s) built`；`12 failed`（页面还不存在）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/pretraining/inference-aware-scaling.mdx`：

```markdown
---
title: 超过 Chinchilla：推理成本、过训练与下游指标的预测
module: pretraining
order: 2
summary: Chinchilla 的配比只让训练算力最省。模型要部署、推理很多 token 时，每个推理 token 约 2N FLOPs，Sardana 等把目标改成固定 loss 下最小化训练加推理的总算力 6N·D_tr + 2N·D_inf：推理越多，最省的模型越小、训得越久。这样训出来的模型远在常规配比之外，要能在过训练的区间里外推 loss（Gadre 等按每参数 token 数 M = D/N 写的 𝓛(C, M)），还要从 loss 预测下游指标；下游指标的外推常常不可靠，Lourie 等重看 Gadre 等的 46 个下游任务，平滑可预测的只有 18 个
keyPoints:
  - 'Sardana 等（2401.00448）：固定预训练 loss $\ell$，最小化训练加推理的总 FLOPs $6N D_{\text{tr}} + 2N D_{\text{inf}}$（v1、v3 的式 3），$D_{\text{inf}}$ 是部署期间所有请求的输入加输出 token 数。不算推理时有闭式解；算上推理以后，他们说解析地求出最优的 $N$、$D_{\text{tr}}$ 不可行（v3 附录 A），改用 Newton 法数值求解。摘要的结论：预期推理需求较大（约 10 亿次请求）时，应训比 Chinchilla 最优更小、更久的模型'
  - '最省的点满足 $6ND\,(\alpha u/\beta r - 1) = 2N D_{\text{inf}}$，$u = A/N^\alpha$、$r = \ell - E - u$：$N$ 再小一点，推理省下的算力正好抵掉为了同样的 loss 多花的训练算力。用 Sardana 等的系数，30B 的 Chinchilla 质量、推理 $10^{13}$ 个 token 时改训 13.6B 参数、数据是原来的 2.84 倍，总 FLOPs 降低 28%（v3 §2），本页的代码复现了这几个数'
  - '过训练：Gadre 等（2403.08540）把每参数 token 数记作 $M = D/N$，$M$ 大于算力最优的值就是过训练。设 $\alpha = \beta$，$\mathcal L(C, M) = E + (A'' M^{\alpha/2} + B'' M^{-\alpha/2})\,C^{-\alpha/2}$（v2 的式 4）：$M$ 固定时 loss 对算力是同一个指数的幂律。构造预测的算力是目标运行的 1/300，预测 1.4B 参数、900B token 那次运行的 loss，相对误差 0.7%（v2 §4）'
  - 'Sardana 等 v2 起训了 47 个模型，每参数 10 到 10,000 个 token（训到 10,000 的只有 150M 的模型），loss 没有饱和；只用常规配比的数据拟合系数，会高估极端配比下多出来的 token 的作用（v3 §5、表 1）。MiniCPM（2404.06395）用 Warmup-Stable-Decay 调度做实验，得到平均每参数 192 个 token 的算力最优配比（v3 §4.5）'
  - '下游指标用两步法：先预测一个中间的 loss，再映射到准确率（Gadre 等 v2 的式 5，Bhagia 等的 2412.04403）。可靠性要看任务：Lourie 等（2507.00885）重看 Gadre 等的 46 个任务，平滑可预测的只有 18 个（39%）；「涌现」（2206.07682）和「涌现来自度量的选择」（2304.15004）是同一现象的两种解释'
stats:
  - { value: "28%", label: "Sardana 等 v3 §2：30B 的 Chinchilla 质量、推理 10¹³ 个 token，改训 13.6B、数据是原来的 2.84 倍，总 FLOPs 降低的比例" }
  - { value: "0.7%", label: "Gadre 等 v2 §4：预测 1.4B 参数、900B token 那次运行的 loss 的相对误差，构造预测的算力是它的 1/300" }
  - { value: "18 / 46", label: "Lourie 等 v2：Gadre 等的 46 个下游任务里平滑可预测的个数（39%）" }
questions:
  - id: overtrain-why
    type: 概念
    q: 为什么现在的小模型训得远比 Chinchilla 的配比久？把推理成本加进目标以后，最省的 $N$ 和 $D$ 往哪边移？
    a: |
      - **Chinchilla 只算训练。** Chinchilla（2203.15556）在训练算力固定时找 loss 最低的 $N$、$D$。模型训完要部署，每个推理 token 前向约 $2N$ FLOPs（见「参数量与 FLOPs（6ND）」那一页），推理的总量可能远超训练。Sardana 等（2401.00448）的摘要说，包括 Chinchilla 在内的这些公式都没有算推理的成本。
      - **换一个问题。** 用预训练 loss $\ell$ 代表质量，固定 $\ell$，找总算力最低的 $N$、$D_{\text{tr}}$：最小化 $6N D_{\text{tr}} + 2N D_{\text{inf}}$，约束是 $\mathcal L(N, D_{\text{tr}}) = \ell$（v3 的式 3）。$D_{\text{inf}}$ 是部署期间所有请求的输入加输出 token 数。他们假设，给定 loss，推理需求和模型大小、训练 token 数无关。Chinchilla 是固定算力求 loss 最低，这里反过来，固定 loss 求算力最低。
      - **往哪边移。** 沿着 $\mathcal L = \ell$ 这条曲线，$N$ 越小要训练的 token 越多；训练算力在 Chinchilla 的点最低，往两边都变大。推理算力 $2N D_{\text{inf}}$ 随 $N$ 变小而变小。在 Chinchilla 的点上，训练算力对 $N$ 的导数是 0，推理那一项的导数是正的，往小的 $N$ 挪一点，总算力就降下来：最省的 $N$ 更小，$D_{\text{tr}}$ 更大。摘要说，预期推理需求较大（约 10 亿次请求）时，应训比 Chinchilla 最优更小、更久的模型。
      - **在图上看。** 本页「图示」一节 $\ell = 2.7$、$D_{\text{inf}} = 10^{12}$ 时，只算训练最省的是 $3.28\times10^9$ 个参数、每参数 10 个 token，算上推理最省的是 $9.89\times10^8$ 个参数、每参数 220 个 token，总算力省下 54.6%；$D_{\text{inf}} = 10^{13}$ 时每参数 1499 个 token（都是玩具的数）。
      - **实际的模型。** 很多发布的模型训得远比 Chinchilla 的配比久，Llama 2、Llama 3 的例子见「参数量与 FLOPs（6ND）」那一页。配方也会改变最优点本身：MiniCPM（2404.06395）用 Warmup-Stable-Decay 学习率调度做数据和模型大小的 scaling 实验，得到的算力最优配比平均是每参数 192 个 token（v3 §4.5），他们说数据对模型的比例大，对推理和部署更高效。
      - **按钱算。** Sardana 等 v3 §6 再按真实成本算：训练、推理的输入、推理的生成各有自己的 MFU，训练和推理的单位算力各有自己的价格。他们的设置是训练 50% MFU、输入 50%、生成 1%，每个请求 70 个输入 token、215 个输出 token。推理需求是 2T token 时，Chinchilla 的 70B 只比同质量、总 FLOPs 最省的模型多花 1.3% 的 FLOPs，却比成本最省的模型贵 36%，他们归因于生成 token 的 MFU 只有训练的 1/50。
  - id: overtrain-derive
    type: 计算
    q: 写出算上推理以后的目标，推导最省的点满足的条件。为什么没有闭式解？用 Chinchilla 的系数算 30B 质量、推理 $10^{13}$ 个 token 的例子。
    a: |
      - **把 $D$ 写成 $N$ 的函数。** 由 $\ell = E + A/N^{\alpha} + B/D^{\beta}$ 解出

        $$
        D(N) = \left(\frac{B}{\ell - E - A/N^{\alpha}}\right)^{1/\beta}
        $$

        要 $A/N^{\alpha} < \ell - E$，所以 $N$ 有下限：$N$ 小到参数那一项已经不低于 $\ell - E$ 时，数据再多也到不了 $\ell$。
      - **求导。** 记 $u = A/N^{\alpha}$、$r = \ell - E - u$，有 $d\ln D/d\ln N = -\alpha u/(\beta r)$。总算力 $f(N) = 6N D(N) + 2N D_{\text{inf}}$ 对 $\ln N$ 求导：

        $$
        \begin{aligned}
        \frac{df}{d\ln N} &= 6ND\left(1 - \frac{\alpha u}{\beta r}\right) \\
        &\quad + 2N D_{\text{inf}}
        \end{aligned}
        $$

      - **条件。** 令它为 0，得到 $3D\,(\alpha u/\beta r - 1) = D_{\text{inf}}$。$D_{\text{inf}} = 0$ 时 $\alpha u = \beta r$，就是 Chinchilla 的 $\alpha A/N^\alpha = \beta B/D^\beta$；$D_{\text{inf}} > 0$ 时要 $\alpha u > \beta r$，参数那一项占得更多，$N$ 更小。$N$ 从下限增大到 Chinchilla 的 $N$ 时，左边从正无穷单调降到 0，所以正好有一个解。
      - **为什么没有闭式解。** $D$ 里是 $\ell - E - A/N^{\alpha}$ 的 $-1/\beta$ 次方，条件是 $N^{\alpha}$ 的超越方程。Sardana 等 v3 说，算上推理以后把 $N^*$、$D_{\text{tr}}^*$ 解析地写成 $\ell$ 和 $D_{\text{inf}}$ 的函数不可行（intractable），证明在附录 A，他们改用 Newton 法数值求解。本页的代码在 $N$ 的下限和 Chinchilla 的 $N$ 之间对 $\ln N$ 二分这个导数。
      - **代入 Chinchilla 的系数。** Sardana 等 v3 用 $E = 1.69$、$A = 406.4$、$B = 410.7$、$\alpha = 0.336$、$\beta = 0.283$（$\alpha$、$\beta$ 没用 Chinchilla 论文里四舍五入的 0.34、0.28）。「30B 的 Chinchilla 质量」是 30B 参数按只算训练最省的配比训出来的 loss：这时 $D = 1.56$T，$\ell \approx 1.958$（v3 表 2 写 1.96）。$D_{\text{inf}} = 10^{13}$ 时解出 $N \approx 13.6$B、$D_{\text{tr}} \approx 4.43$T，数据是原来的 2.84 倍，总 FLOPs 降低 28.0%，和 v3 §2 的「13.6B、2.84 倍的数据、28%」一致。同样算，7B 的质量、推理 $10^{11}$ 个 token 时是 6.0B、数据是原来的 1.18 倍；13B 的质量、推理 2T token 时是 6.97B，总算力省下 $1.69\times10^{22}$ FLOPs（17.4%），v3 图 1 写的是改训 7B、省下 $1.7\times10^{22}$ FLOPs（17%）。这几个数是本页的 Python 按他们的系数算出来的，测试里核对了。
  - id: overtrain-fit
    type: 概念
    q: 每参数的 token 数远超常规配比（过训练）时，Chinchilla 式的 scaling law 还准吗？Gadre 等和 Sardana 等各发现了什么，拟合时要注意什么？
    a: |
      - **定义。** Gadre 等（2403.08540）v2 的 §2.1 把每参数 token 数记作 token multiplier $M = D/N$，$M$ 大于算力最优的 $M^*$ 就是过训练：同样的训练算力 loss 更高，但参数少，推理便宜。在他们的设置里 $M = 20$ 大致在算力最优的前沿上，但 10、40、80 也大致在前沿上，所以他们说最优的 $M$ 可能是一个范围（§4）。
      - **Gadre 等的式子。** 从 $\mathcal L = E + A/N^{\alpha} + B/D^{\beta}$ 出发，设 $\alpha = \beta$，代入 $N = \sqrt{C/6M}$、$D = \sqrt{CM/6}$：

        $$
        \begin{aligned}
        \mathcal L(C, M) = E &+ A' M^{\alpha/2} C^{-\alpha/2} \\
        &+ B' M^{-\alpha/2} C^{-\alpha/2}
        \end{aligned}
        $$

        $A' = 6^{\alpha/2}A$、$B' = 6^{\alpha/2}B$。这是把 v2 的式 4 展开写，原文把两项合在一起，并把 $\alpha/2$ 记作 $\eta$。$M$ 固定时 loss 对算力是同一个指数的幂律，过训练只改变前面的系数，所以可以在小算力上按 $M$ 分别拟合，再往大算力外推。
      - **Gadre 等的结果。** 104 个模型，0.011B 到 6.9B 参数，三种数据，$M$ 从 5 到 640（v2 摘要、§3.2）。构造预测的算力是目标运行的 1/300，预测 1.4B 参数、900B token（论文说 32× over-trained，$1.4\text{B}\times640 \approx 900\text{B}$，$M = 640$ 是 $M = 20$ 的 32 倍）和 6.9B 参数、138B token 两次运行的 loss，相对误差都是 0.7%（§4）。$M = 5$ 时 scaling 变得不可靠。
      - **Sardana 等的实验（v2 起，v1 没有）。** 47 个 `MPT` 架构的模型，150M 到 6B 参数，每参数 10 到 10,000 个 token；训到 10,000 的只有 150M 的模型，更大的最多 1,000（v3 §3、§4）。loss 和下游的平均分都没有看到饱和。但拟合用的数据配比越极端，拟合出的曲线越平：只用常规配比的数据拟合系数，会高估极端配比下多出来的 token 的作用（§5、表 1），他们说模型在极长的训练里还在学，只是比 scaling law 预测的慢。
      - **拟合时要注意。** 两篇不矛盾：Gadre 等在 $M \le 640$ 里按 $M$ 拟合，外推得准；Sardana 等说用常规配比拟合的系数外推到上千的配比会偏乐观。打算训多少 token，就在相近的配比上取点拟合，并留出最极端的几次运行核对。学习率调度按每次运行的长度设，Warmup-Stable-Decay 调度可以从稳定阶段的检查点分出去衰减，MiniCPM（2404.06395）v3 §4.5 说这样测 scaling law 的代价从 $O(m^2)C$ 降到 $O(m)C$（$m$ 个模型大小、$m$ 个数据量，$C$ 是训一次的代价）。数据不够、要重复多轮时怎样算，在本模块后面讲数据受限 scaling 的那一页。
  - id: overtrain-downstream
    type: 开放
    q: 怎样从小模型预测大模型在下游任务上的准确率？为什么这类预测常常不准？
    a: |
      - **为什么不直接拟合准确率。** 准确率对 loss 是非线性的，小模型常在随机水平附近，没有趋势可外推。常见的做法是两步：先从 $N$、$D$ 或算力预测一个中间的 loss，再把它映射到准确率。
      - **Gadre 等（2403.08540）。** v2 的式 5 是 $\text{Err}(\mathcal L) = \epsilon - k\,e^{-\gamma\mathcal L}$，$\mathcal L$ 是验证集的 loss，Err 是 17 个下游任务的平均 top-1 错误率。构造预测的算力是目标的 1/20，预测 6.9B、138B token 的模型的相对误差是 0.05%，1.4B、900B token 的是 3.6%（§4）；他们说平均的准确率可以预测，单个任务的预测噪声大得多。
      - **Bhagia 等（2412.04403）的模型阶梯。** 一组 190M 到 1.3B 非嵌入参数的小模型，训练 1 到 10 倍的 Chinchilla 最优数据量，算力是两个目标模型合计的 1%（v2 §1）。第一步预测任务上的 loss（v1 定义为正确答案的每字节比特数），第二步预测准确率。目标是 7B 训 4T token、13B 训 5T token 的模型，在 `MMLU`、HellaSwag、`PIQA`、Social IQa 四个任务上绝对误差在 2 个百分点以内（v2 §4）；另外几个任务误差更大，v2 的摘要说预测误差大的任务，检查点之间指标的方差也大。
      - **为什么常常不准。** Lourie 等（2507.00885）v2 重看 Gadre 等研究的 46 个任务，平滑可预测的只有 18 个（39%），其余是反向、非单调、噪声大、没有趋势或突变（图 1、§4）；验证集换一份、实验设置换一个，同样的任务趋势可能完全不同（§3、§5）。这个 39% 是一个测试台上的比例，不是所有已发表结果的比例。
      - **涌现和度量。** Wei 等（2206.07682）的摘要把小模型没有、大模型有的能力叫涌现，说它不能简单地从小模型外推。Schaeffer 等（2304.15004）的摘要说，涌现来自研究者选的度量：非线性或不连续的度量产生看起来的涌现，换成线性、连续的度量，变化是平滑可预测的。
      - **做的时候。** 预测平均指标而不是单个任务；用连续的中间量（任务上的 loss）；留出大一点的模型核对；外推的结论写明是哪个测试台、哪组任务。

      **追问：小模型在难题上得 0 分，还能外推吗？** 2026 年的 2611.02270（9 位作者，只看了摘要）提出 hinted scaling laws，用额外的提示把一个 benchmark 变成一串由易到难的版本，让小模型也能得分。摘要说，在 Delphi 预训练阶梯上，用最多 $10^{20}$ FLOPs 的模型拟合，预测 $10^{23}$ FLOPs 的模型在 `GSM8K` 上的准确率（25.9%）误差在 3 个百分点以内，普通的 scaling law 低估 13 个百分点；在这个阶梯和几组后训练的模型上，`GSM8K`、`AIME`、`HLE` 的中位预测误差从 21 个百分点降到 4.3。

      **追问：后训练、量化以后，预训练 loss 还能预测下游吗？** 2026 年的 2612.18699（3 位作者，只看了摘要）说，后训练和量化让参数漂移，下游表现变化很大，和漂移后的预训练 loss 不相关；摘要说 loss 的值本身解释不了下游表现，局部的 loss landscape 在同一个模型家族里能解释很大一部分。同年的 2608.30320（36 位作者，只看了摘要）的摘要说，加大 n-gram 词表让 loss 单调下降，下游准确率却饱和了。
  - id: overtrain-loss-vs-task
    type: 对比
    q: 对照本页「图示」一节，按 loss 外推和按任务指标外推，各自有多可靠、各用来做什么？
    a: |
      - **按 loss 外推。** 同一份数据、同一种配方下，loss 随 $N$、$D$、算力平滑下降，幂律能外推几个数量级：Gadre 等（2403.08540）用目标运行 1/300 的算力预测 1.4B 参数、900B token 那次运行的 loss，相对误差 0.7%（v2 §4）。不同数据上的 loss 之间也有规律：Brandfonbrener 等（2411.12925）的摘要说，两个数据集上训的模型的 loss、同一个模型在训练集和下游数据上的 loss 之间都是平移过的幂律，外推到拟合用的最大算力的 20 倍还准。用途：定模型大小和 token 数、比较数据和配方、在大训练开跑前预报 loss。
      - **按任务指标外推。** 准确率在随机水平和上限之间，对 loss 是非线性的，题少时噪声大，度量不连续时会看起来突然出现（2304.15004）。两步法在平均指标上能做到几个点以内（Gadre 等的式 5，Bhagia 等的 2412.04403），单个任务常常不行，Lourie 等（2507.00885）的测试台上只有 39% 的任务平滑可预测。用途：预报产品关心的能力、决定要不要投更大的训练，但结论要带上测试台和任务。
      - **在图上看。** 本页「图示」一节的图按目标 loss $\ell$ 选 $N$ 和 $D$，用的是按 loss 外推的式子。要按任务指标定目标，先要用两步法把指标换成 loss，再像图里那样选，两步法的误差会带进选出来的 $N$ 和 $D$。
      - **两者可能不一致。** Isik 等（2402.04177）v3 的摘要说，他们在预训练后再微调做机器翻译：预训练数据和下游足够对齐时，下游的交叉熵和翻译分数（`BLEU`、`COMET`）都随预训练数据单调变好，翻译分数可以用一个对数律预测；中等程度不对齐时，下游的交叉熵仍单调变好，翻译分数却可能波动、甚至变差。loss 降了不等于指标一定涨。
      - **怎么配合用。** loss 当作主要的外推对象，任务指标通过两步法挂在 loss 上，再用留出的大模型核对映射。指标和 loss 走向不一致时，先查数据对齐和度量本身。
related: [scaling-laws]
papers:
  - { title: "Training Compute-Optimal Large Language Models", arxiv: "2203.15556", year: 2022 }
  - { title: "Emergent Abilities of Large Language Models", arxiv: "2206.07682", year: 2022 }
  - { title: "Are Emergent Abilities of Large Language Models a Mirage?", arxiv: "2304.15004", year: 2023 }
  - { title: "Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws", arxiv: "2401.00448", year: 2024 }
  - { title: "Scaling Laws for Downstream Task Performance of Large Language Models", arxiv: "2402.04177", year: 2024 }
  - { title: "Language models scale reliably with over-training and on downstream tasks", arxiv: "2403.08540", year: 2024 }
  - { title: "MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies", arxiv: "2404.06395", year: 2024 }
  - { title: "Loss-to-Loss Prediction: Scaling Laws for All Datasets", arxiv: "2411.12925", year: 2024 }
  - { title: "Establishing Task Scaling Laws via Compute-Efficient Model Ladders", arxiv: "2412.04403", year: 2024 }
  - { title: "Scaling Laws Are Unreliable for Downstream Tasks: A Reality Check", arxiv: "2507.00885", year: 2025 }
  - { title: "On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability", arxiv: "2608.30320", year: 2026 }
  - { title: "Hinted Scaling Laws", arxiv: "2611.02270", year: 2026 }
  - { title: "Pretraining Loss Landscape Predicts Downstream Task Performance of Instruction-tuned and Quantized Large Language Models", arxiv: "2612.18699", year: 2026 }
reviewed: false
updated: 2026-12-19
---

import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import InferenceCostExplorer from '@/components/viz/InferenceCostExplorer';

## 直觉

「Scaling law：Kaplan、Chinchilla 与怎样拟合」那一页的配比回答的是，训练算力给定时 loss 最低的 $N$ 和 $D$ 是多少。模型训完还要部署，每个推理 token 前向约 $2N$ FLOPs（见「参数量与 FLOPs（6ND）」那一页）。用的人多、用得久，推理的算力会超过训练。

这时问题换成：要一个 loss 为 $\ell$ 的模型、预计推理 $D_{\text{inf}}$ 个 token，训练加推理一共最少花多少。小模型推理便宜，但要同样的 loss 得训更多 token。

<mark>推理越多，越值得多花训练算力换一个小模型：总算力最省的 $N$ 比 Chinchilla 的小，每参数的 token 数更多。这样训出来的模型远在常规配比之外，scaling law 要能在过训练的区间里外推；产品关心的是下游指标，从 loss 到指标的那一步常常最不可靠。</mark>

推理系统的真实成本（带宽、batch）在「Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT」那一页。RL 阶段的 scaling 曲线在「RL scaling：ProRL 与 ScaleRL」那一页。

## 图示

<InferenceCostExplorer client:visible />

玩具的 loss 和「Scaling law：Kaplan、Chinchilla 与怎样拟合」那一页的图同一个式子，取 $\alpha = \beta = 0.3$，只算训练时最省的点每参数 10 个 token。loss 固定为 $\ell$，横轴是参数量 $N$，纵轴是 FLOPs，都是对数坐标。主色的曲线是训练的算力 $6N\,D(N)$：$N$ 越小要训练的 token 越多，靠近 $N$ 的下限时趋于无穷。紫色虚线是推理的算力 $2N D_{\text{inf}}$（$D_{\text{inf}} = 0$ 时没有），粗线是两者之和。空心圆点是只算训练最省的 $N$（Chinchilla 的配比），警示色的圆点是算上推理最省的 $N$，两个点都画在合计那条曲线上。读数是两个点的 $N$ 和每参数 token 数、两个总算力和省下的比例。电脑上把鼠标移到曲线、圆点或某一行读数上（手机上点一下），对应的曲线、圆点、读数和「手撕」里算它的那一行一起高亮；推理和合计两条曲线同属总算力，一起亮。

示意：$\alpha$、$\beta$、$A$、$B$ 都是编的，不是哪篇论文的拟合值。

## 推导

**记号。** $N$ 是总参数量，$D_{\text{tr}}$ 是训练 token 数（不会混淆时写 $D$），$D_{\text{inf}}$ 是部署期间推理的 token 总数，输入和输出的 token 都算。$\ell$ 是目标的预训练 loss，$\mathcal L(N, D) = E + A/N^\alpha + B/D^\beta$ 和「Scaling law：Kaplan、Chinchilla 与怎样拟合」那一页同一个式子。$u = A/N^\alpha$ 是参数那一项，$r = \ell - E - u$ 是留给数据那一项的部分。$M = D/N$ 是每参数 token 数。

**目标。** Sardana 等（2401.00448）v3 的式 3：

$$
\begin{aligned}
\min_{N,\,D_{\text{tr}}}\ & 6N D_{\text{tr}} + 2N D_{\text{inf}} \\
\text{s.t.}\ & \mathcal L(N, D_{\text{tr}}) = \ell
\end{aligned}
$$

训练每个 token 算 $6N$（前向加反向），推理每个 token 算 $2N$（只有前向）。

**最省的点。** 约束把 $D$ 定成 $N$ 的函数，$D = (B/r)^{1/\beta}$，$d\ln D/d\ln N = -\alpha u/(\beta r)$。总算力对 $\ln N$ 的导数是

$$
6ND\left(1 - \frac{\alpha u}{\beta r}\right) + 2N D_{\text{inf}}
$$

在 $N$ 的下限（$r \to 0$）是负无穷，在 Chinchilla 的点（$\alpha u = \beta r$）是 $2N D_{\text{inf}} \ge 0$，中间单调，所以最省的 $N$ 在两者之间，可以二分。导数为 0 的意思是：$N$ 再小一点，推理省下的算力正好抵掉为了同样的 loss 多花的训练算力。

**过训练区间的 scaling law。** Gadre 等（2403.08540）设 $\alpha = \beta$，按每参数 token 数 $M$ 和算力 $C = 6ND$ 改写（v2 的式 4）：

$$
\begin{aligned}
\mathcal L(C, M) = E &+ A' M^{\alpha/2} C^{-\alpha/2} \\
&+ B' M^{-\alpha/2} C^{-\alpha/2}
\end{aligned}
$$

$A' = 6^{\alpha/2}A$、$B' = 6^{\alpha/2}B$，原文的式 4 把两项合在一起写。$M$ 固定时 loss 对算力的指数不变，过训练只改变系数。

**从 loss 到下游指标。** Gadre 等 v2 的式 5 把平均 top-1 错误率写成验证集 loss 的函数：

$$
\text{Err}(\mathcal L) = \epsilon - k\,e^{-\gamma\mathcal L}
$$

$\epsilon$ 是上限，$\epsilon - k\,e^{-\gamma E}$ 是下限（v2 §2.3）。先从算力和 $M$ 预测 $\mathcal L$，再代入这个式子。

<Callout type="warn">
这些结论都建立在几个假设上：给定 loss，推理需求和模型大小无关（Sardana 等的假设）；FLOPs 代表成本，而推理生成的 MFU 比训练低得多，按钱算的最优点更偏小模型（v3 §6）；过训练区间的拟合要用相近配比的数据，否则外推偏乐观（v3 §5）；从 loss 到指标的映射只在平均指标上比较稳。
</Callout>

## 手撕

纯 Python：`tokens_for_loss` 解出 loss 为 $\ell$ 时要训练的 token 数，`total_flops` 是训练加推理的总算力，`chinchilla_at_loss` 是只算训练最省的点，`optimal_with_inference` 在 $N$ 的下限和 Chinchilla 的 $N$ 之间对 $\ln N$ 二分总算力的导数。玩具的系数从同目录的 `scaling_laws.py` 导入；图里的读数 `figure_readouts` 也在 `inference_aware_scaling.py` 里，下面的代码没有列出。测试核对解出的点 loss 等于目标、和细网格搜索一致、$D_{\text{inf}} = 0$ 时等于闭式解、推理越多最省的 $N$ 越小，并用 Sardana 等的系数复现他们的三个例子。

<AnnotatedCode src="pretraining/inference_aware_scaling.py" region="main" />
```

数字的出处都写在句子里：Sardana 等用 v1、v3 的式 3，v3 的 §2、§5、§6、表 1、表 2 和附录 A（47 个模型是 v2 起才有的实验，写明）；Gadre 等用 v2 的 §1、§2.1、§4、式 4、式 5 和图 1；MiniCPM 用 v3 的 §4.5；Bhagia 等用 v2 §1（任务 loss 的定义是 v1 的）；Lourie 等用 v2 的图 1、§4。只读了摘要的几篇（Isik 等、Brandfonbrener 等、Wei 等、Schaeffer 等）每句都写「摘要说」。2026 年 6 月以后的三篇（2608.30320、2611.02270、2612.18699）只出现在「追问」的答案里。图注写明「示意」。

- [ ] **Step 9: scaling-laws 的一句、它的 E2E 和 README**

scaling-laws 是 Task 2 写的页面，「直觉」最后一段末尾加一句指向本页，`related` 加本页（Task 6 再加 training-stability），它的 spec 跟着改。

`src/content/topics/pretraining/scaling-laws.mdx`，「直觉」一节最后一段末尾加一句（11a 第 2 个任务的页面，执行前要复核）：

原文：

```markdown
学习率和 batch 随规模怎么变，不在本页讲。
```

改成：

```markdown
学习率和 batch 随规模怎么变，不在本页讲。把推理成本算进来、训得比算力最优更久时怎样选 $N$ 和 $D$，以及过训练以后 scaling law 还准不准，见「超过 Chinchilla：推理成本、过训练与下游指标的预测」那一页。
```

`src/content/topics/pretraining/scaling-laws.mdx`，`related` 加 `inference-aware-scaling`：

原文：

```yaml
related: [params-flops, moe-fine-grained-shared]
```

改成：

```yaml
related: [params-flops, inference-aware-scaling, moe-fine-grained-shared]
```

`tests/e2e/scaling-laws.spec.ts`，本页 `related` 多了一项：

原文：

```ts
  expect(related.sort()).toEqual(['moe-fine-grained-shared', 'params-flops']);
```

改成：

```ts
  expect(related.sort()).toEqual(['inference-aware-scaling', 'moe-fine-grained-shared', 'params-flops']);
```

`README.md`，「联动高亮」一条里各页用到的 key，接在 scaling-laws 后面：

原文：

```markdown
`fit_power_law` 的 return 和 `compute_optimal` 里算指数的一行）；
```

改成：

```markdown
`fit_power_law` 的 return 和 `compute_optimal` 里算指数的一行）；inference-aware-scaling 的 `train`、`total`、`chin`、`opt`（训练的曲线和图例，推理和合计的曲线、它们的图例和总算力的读数，空心圆点、它的图例和只算训练那一行读数，警示色的圆点、它的图例和算上推理那一行读数，各对 `inference_aware_scaling.py` 里 `tokens_for_loss`、`total_flops` 的 return、`chinchilla_at_loss` 里分 ℓ − E 的一行和 `optimal_with_inference` 里算导数的一行）；
```

`README.md`，「手撕代码」一节的解法清单，接在 `pretraining/scaling_laws.py` 后面：

原文：

```markdown
滑块的 64 种取值下拟合的斜率和 β/(α + β) 差不到 0.0012，以及本页图里的读数）、
```

改成：

```markdown
滑块的 64 种取值下拟合的斜率和 β/(α + β) 差不到 0.0012，以及本页图里的读数）、`pretraining/inference_aware_scaling.py`（纯 Python，从同目录的 `scaling_laws.py` 导入玩具的系数；loss 固定时要训练的 token 数、训练加推理的总算力 6N·D_tr + 2N·D_inf、只算训练最省的点、在 N 的下限和 Chinchilla 的 N 之间对 ln N 二分总算力的导数。测试核对解出的点 loss 等于目标、和细网格搜索一致、D_inf = 0 时等于闭式解、推理越多最省的 N 越小、每参数 token 数越多，用 Sardana 等的系数复现他们的三个例子，以及本页图里的读数）、
```

- [ ] **Step 10: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/inference-aware-scaling.spec.ts tests/e2e/scaling-laws.spec.ts`
Expected：`101 page(s) built`；`24 passed`。

E2E 也要抓得住典型的错误。每次只做一处修改，`npm run build` 后跑 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/inference-aware-scaling.spec.ts`，看到失败后恢复（先 `cp` 到 `.superpowers/sdd/11a-logs/`，看完 `cp` 回来，再 `cmp`）；最后一条改完恢复以后再 `npm run build` 一次：

- `<InferenceCostPlot l={IA_LOSSES[l]} dinf={IA_DINF[dinf]} />` 改成 `<InferenceCostPlot l={IA_LOSSES[dinf]} dinf={IA_DINF[Math.min(l, 4)]} />`（`src/components/viz/InferenceCostExplorer.tsx`，两个滑块接反了）：`4 failed`
- `label: 'D_inf（部署期间推理的 token 总数）'` 改成 `label: 'D_inf（推理的 token 总数）'`（`src/components/viz/InferenceCostExplorer.tsx`，滑块的名字变了）：`4 failed`
- `    return 6 * n * d_tr + 2 * n * d_inf  # @hl:total` 改成 `    return 6 * n * d_tr + 2 * n * d_inf`（`solutions/pretraining/inference_aware_scaling.py`，合计那一行没挂 key）：`4 failed`
- `.icx__infer .icx__line { stroke: var(--viz-latent); stroke-dasharray: 4 3; }` 改成 `.icx__infer .icx__line { stroke: var(--viz-latent); }`（`src/styles/viz.css`，推理的线不是虚线）：`2 failed`
- `{ cls: 'icx__infer', hl: 'total', name: '推理', x: 58 }` 改成 `{ cls: 'icx__infer', hl: 'total', name: '推理', x: 30 }`（`src/components/viz/InferenceCostExplorer.tsx`，图例压在一起）：`2 failed`
- `<p className="icx__row" data-hl="chin">` 改成 `<p className="icx__row" data-hl="opt">`（`src/components/viz/InferenceCostExplorer.tsx`，只算训练那一行读数挂错了 key）：`2 failed`
- `把推理成本算进来、训得比算力最优更久时怎样选 $N$ 和 $D$，以及过训练以后 scaling law 还准不准，见「超过 Chinchilla：推理成本、过训练与下游指标的预测」那一页。` 改成 ``（`src/content/topics/pretraining/scaling-laws.mdx`，scaling-laws 没有指过来）：`2 failed`

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  121 passed (121)`、`Tests  1060 passed (1060)`（和 Task 3 一样）；pytest `922 passed`；`101 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（在仓库根目录跑；没有这个 venv 就跳过）
Expected：`922 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test`
Expected：0 failed，`1407 passed`、`11 skipped`（本页的 spec 6 × 2 个，`samples.spec.ts` 多 2 个）。跑完 `lsof -nP -iTCP:4397 -sTCP:LISTEN` 没有输出。

Run: `command grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 141、对比 84、计算 75、开放 86、手撕 68，共 454 题。首页「预训练」的卡片是「2 个知识点 · 11 题」，「手撕代码」是「79 个知识点 · 73 题」（本页有手撕代码、没有手撕题）。

Run: `command grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少" src/content/topics/pretraining solutions/pretraining`
Expected：没有输出。

`papers` 和冒号（和 Task 2 的命令一样，换成本页；冒号的第二条查 scaling-laws 加的一句）：

```bash
f=src/content/topics/pretraining/inference-aware-scaling.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
python3 -c 'import re,sys; s=sys.stdin.read(); s=re.sub(r"\$\$[\s\S]*?\$\$"," ",s); s=re.sub(r"\$[^$\n]*\$","X",s); s=re.sub(r"`[^`\n]*`","C",s); [print(t.strip()[:120]) for l in s.split("\n") for t in re.split(r"(?<=[。！？])",l) if t.count("：")>1]' < "$f"
git diff -U0 -- src/content | command grep '^+[^+]' | python3 -c 'import re,sys; s=sys.stdin.read(); s=re.sub(r"\$\$[\s\S]*?\$\$"," ",s); s=re.sub(r"\$[^$\n]*\$","X",s); s=re.sub(r"`[^`\n]*`","C",s); [print(t.strip()[:120]) for l in s.split("\n") for t in re.split(r"(?<=[。！？])",l) if t.count("：")>1]'
```

Expected：`inference-aware-scaling.mdx [] [] True`、`[]`，后两条没有输出。

- [ ] **Step 12: 量表格、公式和代码块**

起预览：`npx astro preview --port 4397 --host 127.0.0.1`（后台跑，记下 PID）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4397/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs pretraining/inference-aware-scaling/ pretraining/scaling-laws/; done`
Expected：两种配色一样。新页 `tables=[] displays=7 cut=0 minDisplaySlack=444 pageOverflow=0`，390 下 `scrollingDisplays=0`；scaling-laws 和 Task 2 一样（`displays=5 minDisplaySlack=452`）。

Run: `ORIGIN=http://127.0.0.1:4397/ node .superpowers/sdd/tools/pre-scroll.mjs pretraining/inference-aware-scaling/ pretraining/scaling-laws/`
Expected：1280 下两页都是 `scrollingPre=[] scrollingAc=[]`。390 下新页 `scrollingAc=[{"i":0,"over":200}]`、scaling-laws `scrollingAc=[{"i":0,"over":77}]`（手撕代码在自己的框里横向滚动）。

Run: `node .superpowers/sdd/11a-logs/slack390.mjs pretraining/inference-aware-scaling/`（390、展开全部答案，量每个公式右边还剩多少）
Expected：`displays=7 min390=34`，没有 `LOW` 行（带 $\text{s.t.}$ 的目标写成一行时只剩 −1px，所以写成 `aligned` 两行）。

量完按 PID 停掉预览，`lsof -nP -iTCP:4397 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 人工看一遍**

1280 和 390、亮色和暗色各看一遍，再悬停：主色的细线是训练，靠近 $N$ 的下限时往上翘；紫色的虚线是推理；正文色的粗线是合计；空心圆点和警示色的圆点都在合计那条线上，$D_{\text{inf}} = 0$ 时两点重合、推理的线不画。把 $D_{\text{inf}}$ 往大拖，警示色的圆点往左移、省下的比例变大；拖 $\ell$，训练和合计两条线跟着变，$N$ 的下限（训练的线往上翘的地方）跟着左右移。悬停代码里 `total_flops` 的 return，推理和合计两条线、它们的图例和总算力那一行一起亮；悬停「算上推理」那一行读数，警示色的圆点和 `optimal_with_inference` 里算导数的一行一起亮。手机上图按宽度缩放，页面不横向滚动。首页「预训练」的卡片是「2 个知识点 · 11 题」，模块页按 order 列出两页；scaling-laws 的「直觉」最后一段指向本页，`related` 里有本页。

- [ ] **Step 14: 提交**

```bash
git add solutions/pretraining/inference_aware_scaling.py solutions/pretraining/test_inference_aware_scaling.py src/content/topics/pretraining/inference-aware-scaling.mdx tests/e2e/inference-aware-scaling.spec.ts src/content/topics/pretraining/scaling-laws.mdx tests/e2e/scaling-laws.spec.ts README.md
git commit -m "feat: inference-aware-scaling topic, the second page of the pretraining module, with Sardana et al.'s fixed-loss objective 6N·D_tr + 2N·D_inf (v1 and v3 eq. 3, solved numerically, v3 appendix A), the condition 6ND(αu/βr − 1) = 2N·D_inf at the cheapest N, their 30B example reproduced with Chinchilla's coefficients (13.6B, 2.84 times the data, 28% fewer FLOPs, v3 §2) and the cost version with separate MFUs (1.3% more FLOPs but 36% more cost for the 70B, v3 §6), their 47 models up to 10,000 tokens per parameter (v3 §5, table 1), MiniCPM's 192 tokens per parameter under Warmup-Stable-Decay (v3 §4.5), Gadre et al.'s 𝓛(C, M) in tokens per parameter M (v2 eq. 4, 0.7% relative error at 1/300 of the compute, v2 §4) and their two-step downstream prediction (v2 eq. 5), Bhagia et al.'s two steps, Lourie et al.'s 18 of 46 tasks predictable, emergence and the metric explanation, and in plain Python the tokens for a loss, the total cost, the Chinchilla point at a loss and the cheapest N by bisection, tested on both Pythons, and E2E; scaling-laws points here and lists it as related both ways"
```

---

### Task 5: training-stability 的 Explorable（`ZLossExplorer`）

**推荐模型：** standard（公式都是闭式的；新建 `src/lib/z-loss.ts`，softmax 用 `src/lib/load-balance.ts` 已有的，不改那个文件）

**Files:**
- Create: `src/lib/z-loss.ts`、`src/components/viz/ZLossExplorer.tsx`、`tests/unit/z-loss.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `zlx__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`src/lib/load-balance.ts` 的 `softmax(v)`（已有，不改）；`Explorable`、`Board`。
- Produces：
  - `src/lib/z-loss.ts`：`ZL_LOGITS`（16 个固定的 logit）、`ZL_TARGET`（2，$z$ 最大的那个）、`ZL_SHIFTS`（−32、−28、…、8 共 11 档）、`ZL_SHIFT_INIT`（8，即 $c = 0$）、`ZL_SCALES`（0.5、1.0、…、3.0 共 6 档）、`ZL_SCALE_INIT`（1，即 1.0）、`ZL_CZ`（0、$10^{-5}$、$10^{-4}$、$10^{-3}$）、`ZL_CZ_LABEL`、`ZL_CZ_INIT`（2，即 $10^{-4}$）、`zlLogits(s, c)`（$z' = s z + c$）、`zlLogZ(v)`（先减最大值）、`bf16Exponent(x)`（$|x|$ 在 $[2^e, 2^{e+1})$ 里的 $e$，0 和无穷大抛错）、`bf16Spacing(x)`（$2^{e-7}$）、`ZlStats`（`z`、`logZ`、`ce`、`zloss`、`p`、`ceGrad`、`zGrad`、`zGradSum`、`maxAbs`、`e`、`spacing`）、`zlStats(s, c, cz)`、`zlFix(v, d)`、`zlSci(v)`、`zlShift(c)`、`zlRange(e)`、`ZLX`、`ZLX_RANGE`（−40 到 16）、`ZLX_TICKS`、`zlxX(v)`（超出数轴时抛错）、`zlxSlot(j)`、`zlxBar(v, scale, base)`。
  - `src/components/viz/ZLossExplorer.tsx`：默认导出 `ZLossExplorer`（页面里用 `client:visible`），三个滑块依次是「c（每个 logit 加的数）」「s（每个 logit 乘的数）」「c_z（z-loss 的系数）」，`aria-valuetext` 是 `0`、`−32`、`+8`，`1.0`、`3.0`，`0`、`10⁻⁴`、`10⁻³` 这样的写法；具名导出 `ZLossPlot({ c, s, cz })`。`div.zlx[data-c][data-s][data-cz]` 里：16 条 `line.zlx__tok`（正确的 token 是 `zlx__tok--y`，画在最后）；`g.zlx__logz[data-hl="lse"]`（透明的 `rect.zlx__hit` 和警示色的窄条 `rect.zlx__lz`，加上字「log Z」）；`g.zlx__bars.zlx__bars--ce[data-hl="ce"]` 和 `g.zlx__bars.zlx__bars--z[data-hl="grad"]`，各 16 个 `rect.zlx__bar`；读数 `p.zlx__row[data-hl]`（`lse`、`ce`、`zloss`、`grad`、`bf16`），`b[data-v="logz"|"ce"|"zloss"|"gsum"|"maxabs"|"range"|"spacing"]`；图下 `p.zlx__note`。
  - 联动 key：`lse`、`ce`、`zloss`、`grad`、`bf16`。Task 6 的 `training_stability.py` 用同样的五个 key，logit 和公式一样。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/z-loss.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import ZLossExplorer, { ZLossPlot } from '../../src/components/viz/ZLossExplorer';
import {
  bf16Exponent,
  bf16Spacing,
  ZL_CZ,
  ZL_CZ_LABEL,
  ZL_LOGITS,
  ZL_SCALES,
  ZL_SHIFTS,
  ZL_TARGET,
  ZLX,
  ZLX_RANGE,
  zlFix,
  zlLogits,
  zlLogZ,
  zlRange,
  zlSci,
  zlShift,
  zlStats,
  zlxBar,
  zlxSlot,
  zlxX,
} from '../../src/lib/z-loss';

const render = (c: number, s: number, cz: number) => renderToStaticMarkup(<ZLossPlot c={c} s={s} cz={cz} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const readouts = (html: string) => ['logz', 'ce', 'zloss', 'gsum', 'maxabs', 'range', 'spacing'].map((k) => v(html, k));
/** 10px 的字：汉字和全角标点约 10px，其他字符按 6px 估 */
const textW = (s: string) => [...s].reduce((w, c) => w + (/[\u3000-\u9fff\uff00-\uffef]/.test(c) ? 10 : 6), 0);
const ALL = ZL_SHIFTS.flatMap((c) => ZL_SCALES.map((s) => [c, s] as const));
const sum = (a: readonly number[]) => a.reduce((x, y) => x + y, 0);
/** 把一个数存成 BF16：取 float32 的高 16 位，按「就近、一样近取偶数」舍入 */
function toBf16(x: number): number {
  const f = new Float32Array([x]);
  const u = new Uint32Array(f.buffer);
  const lsb = (u[0] >>> 16) & 1;
  u[0] = ((u[0] + 0x7fff + lsb) >>> 16) << 16;
  return f[0];
}
/** 中心差分：f 对第 j 个 logit 的导数 */
const diff = (f: (z: number[]) => number, z: readonly number[], j: number, h = 1e-5) => {
  const up = [...z];
  const dn = [...z];
  up[j] += h;
  dn[j] -= h;
  return (f(up) - f(dn)) / (2 * h);
};

describe('the toy logits, log Z and the two losses', () => {
  it('log Z subtracts the largest logit first, so logits near a thousand still give a finite answer', () => {
    expect(zlLogZ([1000, 999])).toBeCloseTo(1000 + Math.log(1 + Math.exp(-1)), 12);
    expect(zlLogZ([-1000, -1001])).toBeCloseTo(-1000 + Math.log(1 + Math.exp(-1)), 12);
    expect(zlLogZ([...ZL_LOGITS])).toBeCloseTo(Math.log(sum(ZL_LOGITS.map(Math.exp))), 12);
    expect(zlLogZ([0, 0, 0, 0])).toBeCloseTo(Math.log(4), 12);
  });

  it('the target is the largest of the 16 logits', () => {
    expect(ZL_LOGITS).toHaveLength(16);
    expect(Math.max(...ZL_LOGITS)).toBe(ZL_LOGITS[ZL_TARGET]);
    expect(ZL_TARGET).toBe(2);
  });

  it('adding c moves log Z by exactly c and leaves the softmax and the cross-entropy alone', () => {
    for (const [c, s] of ALL) {
      const a = zlStats(s, c, 1e-4);
      const b = zlStats(s, 0, 1e-4);
      expect(a.logZ).toBeCloseTo(b.logZ + c, 10);
      expect(a.ce).toBeCloseTo(b.ce, 10);
      for (let j = 0; j < 16; j++) expect(a.p[j]).toBeCloseTo(b.p[j], 12);
      expect(a.ce).toBeCloseTo(a.logZ - a.z[ZL_TARGET], 12);
    }
  });

  it('scaling up makes the softmax sharper, so the cross-entropy falls with s and log Z − c grows', () => {
    const ce = ZL_SCALES.map((s) => zlStats(s, 0, 1e-4).ce);
    const lz = ZL_SCALES.map((s) => zlStats(s, 0, 1e-4).logZ);
    for (let i = 1; i < ce.length; i++) {
      expect(ce[i]).toBeLessThan(ce[i - 1]);
      expect(lz[i]).toBeGreaterThan(lz[i - 1]);
    }
  });

  it('z-loss is c_z (log Z)²: at s = 1 adding 8 takes it from c_z·3.56² to c_z·11.56², and c = −4 puts log Z near 0', () => {
    for (const [c, s] of ALL) for (const cz of ZL_CZ) expect(zlStats(s, c, cz).zloss).toBeCloseTo(cz * zlStats(s, c, cz).logZ ** 2, 15);
    const at0 = zlStats(1, 0, 1e-4);
    expect(zlStats(1, 8, 1e-4).zloss).toBeCloseTo(1e-4 * (at0.logZ + 8) ** 2, 12);
    expect(zlStats(1, 8, 1e-4).zloss).toBeGreaterThan(at0.zloss);
    expect(Math.abs(zlStats(1, -4, 1e-4).logZ)).toBeLessThan(0.5);
    expect(zlStats(1, -4, 1e-4).zloss).toBeLessThan(at0.zloss / 50);
  });

  it('the cross-entropy gradient sums to 0, the z-loss gradient sums to 2 c_z log Z, and every z-loss component has the sign of log Z', () => {
    for (const [c, s] of ALL)
      for (const cz of ZL_CZ) {
        const st = zlStats(s, c, cz);
        expect(sum(st.ceGrad)).toBeCloseTo(0, 12);
        expect(sum(st.zGrad)).toBeCloseTo(2 * cz * st.logZ, 12);
        expect(st.zGradSum).toBe(2 * cz * st.logZ);
        expect(st.ceGrad[ZL_TARGET]).toBeCloseTo(st.p[ZL_TARGET] - 1, 15);
        for (let j = 0; j < 16; j++) {
          if (j !== ZL_TARGET) expect(st.ceGrad[j]).toBeGreaterThan(0);
          if (cz > 0) expect(Math.sign(st.zGrad[j])).toBe(Math.sign(st.logZ));
        }
      }
  });

  it('both gradients match a central difference of their losses', () => {
    for (const [c, s, cz] of [[0, 1, 1e-4], [-32, 1, 1e-3], [8, 3, 1e-3], [-16, 0.5, 1e-5]] as const) {
      const st = zlStats(s, c, cz);
      const z = zlLogits(s, c);
      for (let j = 0; j < 16; j++) {
        expect(diff((w) => cz * zlLogZ(w) ** 2, z, j) / (cz * 1e-3)).toBeCloseTo(st.zGrad[j] / (cz * 1e-3), 4);
        expect(diff((w) => zlLogZ(w) - w[ZL_TARGET], z, j)).toBeCloseTo(st.ceGrad[j], 6);
      }
    }
  });
});

describe('the spacing of BF16', () => {
  it('is 2^(e − 7) for |x| in [2^e, 2^(e+1))', () => {
    expect(bf16Spacing(1)).toBe(2 ** -7);
    expect(bf16Spacing(1.99)).toBe(2 ** -7);
    expect(bf16Spacing(2)).toBe(2 ** -6);
    expect(bf16Spacing(-3)).toBe(2 ** -6);
    expect(bf16Spacing(0.75)).toBe(2 ** -8);
    expect(bf16Spacing(300)).toBe(2);
    expect(bf16Spacing(32)).toBe(0.25);
    expect(bf16Spacing(31.999)).toBe(0.125);
    for (let e = -10; e <= 40; e++) {
      expect(bf16Exponent(2 ** e)).toBe(e);
      expect(bf16Exponent(2 ** (e + 1) * (1 - 2 ** -52))).toBe(e);
    }
    expect(() => bf16Exponent(0)).toThrow();
    expect(() => bf16Exponent(Infinity)).toThrow();
  });

  it('matches what storing in BF16 does: less than half a gap rounds back, more than half rounds up a gap', () => {
    for (const x of [1, 3, 40, 300, -24.5, 0.375]) {
      const sp = bf16Spacing(x);
      expect(toBf16(x)).toBe(x);
      expect(toBf16(x + 0.49 * sp * Math.sign(x))).toBe(x);
      expect(toBf16(x + 0.51 * sp * Math.sign(x))).toBe(x + sp * Math.sign(x));
    }
  });
});

describe('formatting and geometry', () => {
  it('formats signed numbers with a minus sign and three significant figures', () => {
    expect(zlSci(0)).toBe('0');
    expect(zlSci(-0.0056883)).toBe('−5.69×10⁻³');
    expect(zlSci(0.0009999999)).toBe('1.00×10⁻³');
    expect(zlSci(0.239)).toBe('2.39×10⁻¹');
    expect(zlSci(12.5)).toBe('1.25×10¹');
    expect(zlFix(-0.001, 2)).toBe('0.00');
    expect(zlFix(-28.442, 2)).toBe('−28.44');
    expect([-32, 0, 8].map(zlShift)).toEqual(['−32', '0', '+8']);
    expect(zlRange(4)).toBe('[16, 32)');
    expect(zlRange(0)).toBe('[1, 2)');
  });

  it('every z′ and log Z over the 66 settings of c and s stays on the number line, and the bars stay in their rows', () => {
    for (const [c, s] of ALL) {
      for (const cz of ZL_CZ) {
        const st = zlStats(s, c, cz);
        for (const z of [...st.z, st.logZ]) {
          expect(z).toBeGreaterThanOrEqual(ZLX_RANGE[0]);
          expect(z).toBeLessThanOrEqual(ZLX_RANGE[1]);
        }
        const zMax = Math.max(...st.zGrad.map(Math.abs));
        for (let j = 0; j < 16; j++) {
          const a = zlxBar(st.ceGrad[j], 1, ZLX.ROW1);
          expect(a.y).toBeGreaterThanOrEqual(ZLX.ROW1 - ZLX.BAR);
          expect(a.y + a.h).toBeLessThanOrEqual(ZLX.ROW1 + ZLX.BAR);
          const b = zlxBar(st.zGrad[j], zMax, ZLX.ROW2);
          expect(b.h).toBeLessThanOrEqual(ZLX.BAR);
          expect(b.y + b.h).toBeLessThanOrEqual(ZLX.H);
        }
        if (cz > 0) expect(Math.max(...st.zGrad.map((g) => zlxBar(g, zMax, ZLX.ROW2).h))).toBe(ZLX.BAR);
      }
    }
    expect(zlxX(ZLX_RANGE[0])).toBe(ZLX.X0);
    expect(zlxX(ZLX_RANGE[1])).toBe(ZLX.X1);
    expect(zlxX(0)).toBe(233.43);
    expect(() => zlxX(-40.01)).toThrow();
    expect(() => zlxX(16.01)).toThrow();
    expect(zlxSlot(0)).toBe(31.25);
    expect(zlxSlot(15)).toBe(308.75);
    expect(zlxBar(0.5, 1, 100)).toEqual({ y: 88, h: 12 });
    expect(zlxBar(-0.5, 1, 100)).toEqual({ y: 100, h: 12 });
    expect(zlxBar(0.5, 0, 100)).toEqual({ y: 100, h: 0 });
  });

  it('the titles fit on the board and above their rows', () => {
    for (const t of ['16 个 z′ = s·z + c（主色是正确的 token）和 log Z', '交叉熵的梯度 softmax − y（各分量之和是 0）', 'z-loss 的梯度 2c_z·log Z·softmax（按本行最大的条形缩放）'])
      expect(ZLX.X0 + textW(t), t).toBeLessThanOrEqual(ZLX.W - 2);
    expect(ZLX.AXIS - 18 - 10).toBeGreaterThan(12);
    expect(ZLX.AXIS + 16).toBeLessThan(ZLX.ROW1 - ZLX.BAR - 6 - 10);
    expect(ZLX.ROW1 + ZLX.BAR).toBeLessThan(ZLX.ROW2 - ZLX.BAR - 6 - 10);
    expect(ZLX.ROW2 + ZLX.BAR).toBeLessThanOrEqual(ZLX.H - 4);
  });
});

describe('the plot', () => {
  it('pins the readouts at a few settings', () => {
    const cases = [
      [0, 1, 1e-4, ['3.56', '1.158', '1.27×10⁻³', '7.12×10⁻⁴', '2.50', '[2, 4)', '0.015625']],
      [-32, 1, 1e-4, ['−28.44', '1.158', '8.09×10⁻²', '−5.69×10⁻³', '34.50', '[32, 64)', '0.25']],
      [8, 3, 1e-3, ['15.47', '0.268', '2.39×10⁻¹', '3.09×10⁻²', '15.20', '[8, 16)', '0.0625']],
      [-16, 0.5, 1e-5, ['−13.01', '1.787', '1.69×10⁻³', '−2.60×10⁻⁴', '17.25', '[16, 32)', '0.125']],
      [0, 3, 0, ['7.47', '0.268', '0', '0', '7.50', '[4, 8)', '0.03125']],
      [-4, 1, 1e-4, ['−0.44', '1.158', '1.96×10⁻⁵', '−8.85×10⁻⁵', '6.50', '[4, 8)', '0.03125']],
    ] as const;
    for (const [c, s, cz, want] of cases) expect(readouts(render(c, s, cz)), `${c} ${s} ${cz}`).toEqual(want);
  });

  it('draws 16 ticks with the target last, 16 bars in each row, and the z-loss bars flat at c_z = 0', () => {
    const html = render(0, 1, 1e-4);
    expect(count(html, /<line class="zlx__tok"/g)).toBe(15);
    expect(count(html, /<line class="zlx__tok zlx__tok--y"/g)).toBe(1);
    expect(html.lastIndexOf('zlx__tok"')).toBeLessThan(html.indexOf('zlx__tok zlx__tok--y'));
    const rows = [...html.matchAll(/<g class="zlx__bars zlx__bars--(ce|z)" data-hl="(\w+)">(.*?)<\/g>/g)];
    expect(rows.map((m) => `${m[1]} ${m[2]}`)).toEqual(['ce ce', 'z grad']);
    for (const m of rows) {
      expect(count(m[3], /<rect /g)).toBe(16);
      expect(count(m[3], /zlx__bar--y/g)).toBe(1);
    }
    // z-loss 那一行按本行最大的条形缩放：最高的正好是 BAR
    expect(Math.max(...[...rows[1][3].matchAll(/height="([\d.]+)"/g)].map((m) => Number(m[1])))).toBe(ZLX.BAR);
    // 交叉熵那一行：正确的 token 朝下，别的都朝上
    const ce = [...rows[0][3].matchAll(/<rect class="([^"]*)" x="[\d.]+" y="([\d.]+)" width="11" height="([\d.]+)"/g)];
    for (const m of ce) expect(Number(m[2]) === ZLX.ROW1, m[1]).toBe(m[1].includes('--y'));
    const flat = [...render(0, 1, 0).matchAll(/<g class="zlx__bars zlx__bars--z" data-hl="grad">(.*?)<\/g>/g)][0][1];
    expect(count(flat, /height="0"/g)).toBe(16);
    // log Z 是负的时 z-loss 的条形都朝下
    const neg = [...render(-32, 1, 1e-4).matchAll(/<g class="zlx__bars zlx__bars--z" data-hl="grad">(.*?)<\/g>/g)][0][1];
    expect(count(neg, new RegExp(`y="${ZLX.ROW2}"`, 'g'))).toBe(16);
  });

  it('the marks and readouts light with lse, ce, zloss, grad and bf16', () => {
    const html = render(0, 1, 1e-4);
    expect(count(html, /data-hl="lse"/g)).toBe(2);
    expect(count(html, /data-hl="ce"/g)).toBe(2);
    expect(count(html, /data-hl="zloss"/g)).toBe(1);
    expect(count(html, /data-hl="grad"/g)).toBe(2);
    expect(count(html, /data-hl="bf16"/g)).toBe(1);
    expect(count(html, /data-hl="/g)).toBe(8);
    expect([...html.matchAll(/<p class="zlx__row" data-hl="(\w+)">/g)].map((m) => m[1])).toEqual(['lse', 'ce', 'zloss', 'grad', 'bf16']);
    expect(html).toContain('<g class="zlx__logz" data-hl="lse"><rect class="zlx__hit" x="247.23" y="32" width="10" height="21"></rect><rect class="zlx__lz" x="251.23" y="32" width="2" height="21"></rect>');
    expect(html).toContain('最大的 |z′| 是 <b data-v="maxabs">2.50</b>，在 <b data-v="range">[2, 4)</b> 里，BF16 相邻两个数差 <b data-v="spacing">0.015625</b>');
    expect(html).toContain('aria-label="c = 0、s = 1.0、c_z = 10⁻⁴：log Z = 3.56，交叉熵 1.158，z-loss 1.27×10⁻³，BF16 在最大的 |z′| 处的间距 0.015625"');
    expect(html).toContain('data-c="0" data-s="1.0" data-cz="0.0001"');
  });

  it('keeps the log Z label on the board at both ends', () => {
    for (const [c, s] of [[-32, 3], [8, 3], [-32, 0.5]] as const) {
      const m = /<text class="zlx__name" x="([\d.]+)" y="28" text-anchor="middle">log Z<\/text>/.exec(render(c, s, 1e-4));
      expect(m, `${c} ${s}`).not.toBeNull();
      expect(Number(m![1])).toBeGreaterThanOrEqual(ZLX.X0 + 14);
      expect(Number(m![1])).toBeLessThanOrEqual(ZLX.X1 - 14);
    }
  });

  it('the explorable starts at c = 0, s = 1.0 and c_z = 10⁻⁴', () => {
    const html = renderToStaticMarkup(<ZLossExplorer />);
    expect(html).not.toContain('<!--');
    expect(html).toContain('data-c="0" data-s="1.0" data-cz="0.0001"');
    expect(ZL_SHIFTS).toEqual([-32, -28, -24, -20, -16, -12, -8, -4, 0, 4, 8]);
    expect(ZL_SCALES).toEqual([0.5, 1, 1.5, 2, 2.5, 3]);
    expect([...ZL_CZ]).toEqual([0, 1e-5, 1e-4, 1e-3]);
    expect([...ZL_CZ_LABEL]).toEqual(['0', '10⁻⁵', '10⁻⁴', '10⁻³']);
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((m) => m[1])).toEqual(['0', '1.0', '10⁻⁴']);
    expect([...html.matchAll(/<span>([^<]*)<\/span><input type="range" min="(\d+)" max="(\d+)"/g)].map((m) => m.slice(1).join(' '))).toEqual([
      'c（每个 logit 加的数） 0 10',
      's（每个 logit 乘的数） 0 5',
      'c_z（z-loss 的系数） 0 3',
    ]);
    expect(html).toContain('每个 logit 加同一个数时 softmax 和交叉熵都不变');
    expect(html).toContain('logit 的平移、缩放和 z-loss 的系数：拖动 c、s 和 c_z');
  });
});
```

数字的来历：每个 logit 加 $c$ 时 $\log Z$ 正好加 $c$，softmax 和交叉熵不变；$s = 1$、$c = 0$ 时 $\log Z \approx 3.56$，$c = -4$ 时 $\log Z$ 接近 0，z-loss 也接近 0。两个梯度都拿中心差分核对。BF16 的间距拿「存成 BF16」核对：取 float32 的高 16 位、就近舍入，差不到半个间距的回到原数，超过半个间距的进一格。66 组 $(c, s)$ 和 4 个 $c_z$ 下所有的 $z'$ 和 $\log Z$ 都在数轴上，条形不出自己那一行；`zlxX` 在 −40 和 16 上取得到，再往外 0.01 抛错，`bf16Exponent` 在 0 和无穷大上抛错。整个 Explorable 的渲染结果里没有注释节点（`<!--`）。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/z-loss.test.tsx`
Expected：`Test Files  1 failed (1)`，`Error: Cannot find module '../../src/components/viz/ZLossExplorer'`。

- [ ] **Step 3: 玩具、公式和几何**

新建 `src/lib/z-loss.ts`：

```ts
/**
 * training-stability 页 Explorable 的数据：16 个 token 的玩具词表和一组固定的 logit z，整体乘 s、加 c 以后是 z′ = s·z + c；正确的 token 是 z 最大的那个（第 2 个，从 0 数）。
 * 读数都按公式算：log Z = log Σ exp z′_j（先减最大值）、交叉熵 log Z − z′_y、z-loss c_z·(log Z)²、两者对每个 logit 的梯度 softmax(z′) − y 和 2c_z·log Z·softmax(z′)，
 * 以及最大的 |z′| 处 BF16 相邻两个数的间距：|x| 在 [2^e, 2^(e+1)) 里时是 2^(e−7)（BF16 的尾数有 7 位）。
 * 和 solutions/pretraining/training_stability.py 一一对应：同样的 logit、同样的公式；Python 用 float64 的 torch 张量算。
 */
import { softmax } from './load-balance';

export const ZL_LOGITS = [1.35, -0.6, 2.4, 0.15, -1.8, 0.9, -0.25, 1.1, -2.5, 0.4, -1.15, 1.9, -0.9, 0.65, -0.05, -1.45] as const;
export const ZL_TARGET = 2;

/** 平移 c：−32 到 8，每格 4，初值 0 */
export const ZL_SHIFTS: number[] = Array.from({ length: 11 }, (_, i) => -32 + 4 * i);
export const ZL_SHIFT_INIT = 8;
/** 缩放 s：0.5 到 3，每格 0.5，初值 1 */
export const ZL_SCALES: number[] = Array.from({ length: 6 }, (_, i) => 0.5 * (i + 1));
export const ZL_SCALE_INIT = 1;
/** z-loss 的系数 c_z，初值 10⁻⁴（PaLM 用的值） */
export const ZL_CZ = [0, 1e-5, 1e-4, 1e-3] as const;
export const ZL_CZ_LABEL = ['0', '10⁻⁵', '10⁻⁴', '10⁻³'] as const;
export const ZL_CZ_INIT = 2;

/** z′ = s·z + c */
export const zlLogits = (s: number, c: number): number[] => ZL_LOGITS.map((z) => s * z + c);

/** log Σ exp v_j，先减掉最大值再取 exp，logit 很大时也不溢出 */
export function zlLogZ(v: readonly number[]): number {
  const m = Math.max(...v);
  return m + Math.log(v.reduce((a, x) => a + Math.exp(x - m), 0));
}

/** |x| 在 [2^e, 2^(e+1)) 里的 e；log2 的结果在 2 的幂附近可能差一点，按 2 的幂再校正一次 */
export function bf16Exponent(x: number): number {
  const a = Math.abs(x);
  if (!(a > 0 && Number.isFinite(a))) throw new Error(`x = ${x} must be finite and non-zero`);
  let e = Math.floor(Math.log2(a));
  if (2 ** e > a) e -= 1;
  else if (2 ** (e + 1) <= a) e += 1;
  return e;
}

/** BF16 在 x 处相邻两个数的间距：2^(e−7) */
export const bf16Spacing = (x: number): number => 2 ** (bf16Exponent(x) - 7);

export interface ZlStats {
  z: number[];
  logZ: number;
  ce: number;
  zloss: number;
  p: number[];
  ceGrad: number[];
  zGrad: number[];
  zGradSum: number;
  maxAbs: number;
  e: number;
  spacing: number;
}

export function zlStats(s: number, c: number, cz: number): ZlStats {
  const z = zlLogits(s, c);
  const logZ = zlLogZ(z);
  const p = softmax(z);
  const maxAbs = Math.max(...z.map(Math.abs));
  const e = bf16Exponent(maxAbs);
  return {
    z,
    logZ,
    ce: logZ - z[ZL_TARGET],
    zloss: cz * logZ ** 2,
    p,
    ceGrad: p.map((q, j) => q - (j === ZL_TARGET ? 1 : 0)),
    zGrad: p.map((q) => 2 * cz * logZ * q),
    zGradSum: 2 * cz * logZ,
    maxAbs,
    e,
    spacing: 2 ** (e - 7),
  };
}

const MINUS = '−';
/** d 位小数，负数用减号 */
export function zlFix(v: number, d: number): string {
  const t = Math.abs(v).toFixed(d);
  return v < 0 && Number(t) !== 0 ? `${MINUS}${t}` : t;
}

const SUP: Record<string, string> = { '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹', '-': '⁻' };
const pow10 = (k: number) => `10${[...String(k)].map((d) => SUP[d]).join('')}`;

/** 三位有效数字的科学记数法，如 −2.49×10⁻³；0 写成 0 */
export function zlSci(v: number): string {
  if (v === 0) return '0';
  const a = Math.abs(v);
  let e = Math.floor(Math.log10(a));
  let m = (e < 0 ? a * 10 ** -e : a / 10 ** e).toFixed(2);
  if (m === '10.00') {
    e += 1;
    m = '1.00';
  }
  return `${v < 0 ? MINUS : ''}${m}×${pow10(e)}`;
}

/** 平移的读法：−32、0、+8 */
export const zlShift = (c: number): string => (c > 0 ? `+${c}` : zlFix(c, 0));

/** [2^e, 2^(e+1)) 写成 [16, 32) */
export const zlRange = (e: number): string => `[${2 ** e}, ${2 ** (e + 1)})`;

/**
 * 几何：上面是数轴（−40 到 16），16 个 z′ 画成短竖线，log Z 画成一条警示色的竖线；下面两行条形是交叉熵和 z-loss 对每个 logit 的梯度。
 * 交叉熵那一行的刻度固定（梯度是 1 时 24 个单位），z-loss 那一行按本行最大的条形缩放。
 */
export const ZLX = { W: 340, X0: 22, X1: 318, AXIS: 46, ROW1: 118, ROW2: 194, BAR: 24, H: 222 } as const;
export const ZLX_RANGE = [-40, 16] as const;
export const ZLX_TICKS = [-40, -32, -24, -16, -8, 0, 8, 16] as const;

const r2 = (v: number) => Number(v.toFixed(2));

export function zlxX(v: number): number {
  const [lo, hi] = ZLX_RANGE;
  if (!(v >= lo && v <= hi)) throw new Error(`z = ${v} outside [${lo}, ${hi}]`);
  return r2(ZLX.X0 + ((v - lo) / (hi - lo)) * (ZLX.X1 - ZLX.X0));
}

/** 第 j 个条形的中心 */
export const zlxSlot = (j: number): number => r2(ZLX.X0 + ((j + 0.5) * (ZLX.X1 - ZLX.X0)) / ZL_LOGITS.length);

/** 一个条形：值 v 按 v/scale·BAR 画，正的朝上；scale 是 0 时高度是 0 */
export function zlxBar(v: number, scale: number, base: number): { y: number; h: number } {
  const h = scale > 0 ? r2((Math.abs(v) / scale) * ZLX.BAR) : 0;
  return { y: v > 0 ? r2(base - h) : base, h };
}
```

`Math.log2` 在 2 的幂附近可能差最后一位，`bf16Exponent` 按 2 的幂再校正一次（测试在 $2^{-10}$ 到 $2^{40}$ 的每个 2 的幂和它下面一点都查）。

- [ ] **Step 4: 组件**

新建 `src/components/viz/ZLossExplorer.tsx`：

```tsx
import {
  ZL_CZ,
  ZL_CZ_INIT,
  ZL_CZ_LABEL,
  ZL_LOGITS,
  ZL_SCALE_INIT,
  ZL_SCALES,
  ZL_SHIFT_INIT,
  ZL_SHIFTS,
  ZL_TARGET,
  ZLX,
  ZLX_TICKS,
  zlFix,
  zlRange,
  zlSci,
  zlShift,
  zlStats,
  zlxBar,
  zlxSlot,
  zlxX,
} from '../../lib/z-loss';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  /** 每个 logit 加的数 */
  c: number;
  /** 每个 logit 乘的数 */
  s: number;
  /** z-loss 的系数 */
  cz: number;
}

const BAR_W = 11;
/** log Z 的字离两边留这么远，免得出画板 */
const LABEL_PAD = 14;

/**
 * 上面是数轴：16 个 z′ = s·z + c 画成短竖线（主色是正确的 token），log Z 是一条警示色的窄条，外面套一个透明的宽条接指针（竖直的 line 宽度是 0，指针和 Playwright 的悬停都落不上）。
 * 下面两行条形是对每个 logit 的梯度：交叉熵的 softmax(z′) − y（刻度固定，各分量之和是 0）和 z-loss 的 2c_z·log Z·softmax(z′)（按本行最大的条形缩放）。
 * 联动 key：lse（log Z 的竖线和读数 ↔ training_stability.py 里 log_z 的 return）、ce（交叉熵那一行条形和读数 ↔ cross_entropy 的 return）、
 * zloss（z-loss 的读数 ↔ z_loss 的 return）、grad（z-loss 那一行条形和各分量之和的读数 ↔ z_loss_grad 的 return）、bf16（BF16 间距的读数 ↔ bf16_spacing 的 return）。
 */
export function ZLossPlot({ c, s, cz }: Props) {
  const st = zlStats(s, c, cz);
  const k = (ZL_CZ as readonly number[]).indexOf(cz);
  const lab = k >= 0 ? ZL_CZ_LABEL[k] : zlSci(cz);
  const zMax = Math.max(...st.zGrad.map(Math.abs));
  const xz = zlxX(st.logZ);
  const lx = Math.min(Math.max(xz, ZLX.X0 + LABEL_PAD), ZLX.X1 - LABEL_PAD);
  const order = ZL_LOGITS.map((_, j) => j).filter((j) => j !== ZL_TARGET).concat(ZL_TARGET);
  const bars = (vals: number[], scale: number, base: number) =>
    vals.map((v, j) => {
      const b = zlxBar(v, scale, base);
      return <rect key={j} className={j === ZL_TARGET ? 'zlx__bar zlx__bar--y' : 'zlx__bar'} x={zlxSlot(j) - BAR_W / 2} y={b.y} width={BAR_W} height={b.h} />;
    });
  return (
    <div className="zlx" data-c={String(c)} data-s={s.toFixed(1)} data-cz={String(cz)}>
      <Board
        width={ZLX.W}
        height={ZLX.H}
        label={`c = ${zlShift(c)}、s = ${s.toFixed(1)}、c_z = ${lab}：log Z = ${zlFix(st.logZ, 2)}，交叉熵 ${zlFix(st.ce, 3)}，z-loss ${zlSci(st.zloss)}，BF16 在最大的 |z′| 处的间距 ${st.spacing}`}
      >
        <text className="zlx__name" x={ZLX.X0} y={12}>
          16 个 z′ = s·z + c（主色是正确的 token）和 log Z
        </text>
        <line className="zlx__axis" x1={ZLX.X0} y1={ZLX.AXIS} x2={ZLX.X1} y2={ZLX.AXIS} />
        {ZLX_TICKS.map((t) => (
          <g key={t}>
            <line className="zlx__axis" x1={zlxX(t)} y1={ZLX.AXIS} x2={zlxX(t)} y2={ZLX.AXIS + 3} />
            <text className="zlx__tick" x={zlxX(t)} y={ZLX.AXIS + 16} textAnchor="middle">
              {zlFix(t, 0)}
            </text>
          </g>
        ))}
        {order.map((j) => (
          <line
            key={j}
            className={j === ZL_TARGET ? 'zlx__tok zlx__tok--y' : 'zlx__tok'}
            x1={zlxX(st.z[j])}
            y1={ZLX.AXIS - 7}
            x2={zlxX(st.z[j])}
            y2={ZLX.AXIS + 7}
          />
        ))}
        <g className="zlx__logz" data-hl="lse">
          <rect className="zlx__hit" x={xz - 5} y={ZLX.AXIS - 14} width={10} height={21} />
          <rect className="zlx__lz" x={xz - 1} y={ZLX.AXIS - 14} width={2} height={21} />
          <text className="zlx__name" x={lx} y={ZLX.AXIS - 18} textAnchor="middle">
            log Z
          </text>
        </g>
        <text className="zlx__name" x={ZLX.X0} y={ZLX.ROW1 - ZLX.BAR - 6}>
          交叉熵的梯度 softmax − y（各分量之和是 0）
        </text>
        <g className="zlx__bars zlx__bars--ce" data-hl="ce">
          {bars(st.ceGrad, 1, ZLX.ROW1)}
        </g>
        <line className="zlx__axis" x1={ZLX.X0} y1={ZLX.ROW1} x2={ZLX.X1} y2={ZLX.ROW1} />
        <text className="zlx__name" x={ZLX.X0} y={ZLX.ROW2 - ZLX.BAR - 6}>
          z-loss 的梯度 2c_z·log Z·softmax（按本行最大的条形缩放）
        </text>
        <g className="zlx__bars zlx__bars--z" data-hl="grad">
          {bars(st.zGrad, zMax, ZLX.ROW2)}
        </g>
        <line className="zlx__axis" x1={ZLX.X0} y1={ZLX.ROW2} x2={ZLX.X1} y2={ZLX.ROW2} />
      </Board>
      <div className="zlx__read">
        <p className="zlx__row" data-hl="lse">
          {'log Z = '}
          <b data-v="logz">{zlFix(st.logZ, 2)}</b>
        </p>
        <p className="zlx__row" data-hl="ce">
          {'交叉熵 log Z − z′_y = '}
          <b data-v="ce">{zlFix(st.ce, 3)}</b>
        </p>
        <p className="zlx__row" data-hl="zloss">
          {'z-loss c_z·(log Z)² = '}
          <b data-v="zloss">{zlSci(st.zloss)}</b>
        </p>
        <p className="zlx__row" data-hl="grad">
          {'z-loss 的梯度各分量之和 2c_z·log Z = '}
          <b data-v="gsum">{zlSci(st.zGradSum)}</b>
        </p>
        <p className="zlx__row" data-hl="bf16">
          {'最大的 |z′| 是 '}
          <b data-v="maxabs">{zlFix(st.maxAbs, 2)}</b>
          {'，在 '}
          <b data-v="range">{zlRange(st.e)}</b>
          {' 里，BF16 相邻两个数差 '}
          <b data-v="spacing">{String(st.spacing)}</b>
        </p>
      </div>
    </div>
  );
}

export default function ZLossExplorer() {
  return (
    <Explorable
      label="logit 的平移、缩放和 z-loss 的系数：拖动 c、s 和 c_z，看 log Z、交叉熵、z-loss 和两者的梯度怎样变，以及 BF16 在最大的 logit 处能分辨多细"
      params={[
        { key: 'c', label: 'c（每个 logit 加的数）', min: 0, max: ZL_SHIFTS.length - 1, initial: ZL_SHIFT_INIT, format: (v) => zlShift(ZL_SHIFTS[v]) },
        { key: 's', label: 's（每个 logit 乘的数）', min: 0, max: ZL_SCALES.length - 1, initial: ZL_SCALE_INIT, format: (v) => ZL_SCALES[v].toFixed(1) },
        { key: 'cz', label: 'c_z（z-loss 的系数）', min: 0, max: ZL_CZ.length - 1, initial: ZL_CZ_INIT, format: (v) => ZL_CZ_LABEL[v] },
      ]}
    >
      {({ c, s, cz }) => (
        <>
          <ZLossPlot c={ZL_SHIFTS[c]} s={ZL_SCALES[s]} cz={ZL_CZ[cz]} />
          <p className="zlx__note">{`玩具词表有 16 个 token，z 是一组固定的 logit，图里是 z′ = s·z + c，正确的 token 是 z 最大的那个。每个 logit 加同一个数时 softmax 和交叉熵都不变，只有 log Z 跟着移；乘一个数会让 softmax 变尖或变平。条形朝上表示梯度下降会把那个 logit 往下压。|x| 在 [2^e, 2^(e+1)) 里时 BF16 相邻两个数差 2^(e−7)。示意。`}</p>
        </>
      )}
    </Explorable>
  );
}
```

$\log Z$ 画成 2 个单位宽的警示色窄条，外面套一个 10 个单位宽的透明条接指针（宽度为 0 的竖线，指针和 Playwright 的悬停都落不上）。z-loss 那一行按本行最大的条形缩放，$c_z = 0$ 时高度都是 0。

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/z-loss.test.tsx`
Expected：`Tests  17 passed (17)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- ZLossExplorer（training-stability：logit 整体平移、缩放时的 log Z、交叉熵、z-loss、梯度和 BF16 的间距） ---------- */
.zlx .viz-svg { max-width: 480px; margin-inline: auto; }
.zlx__axis { stroke: var(--viz-muted); stroke-width: 1; }
.viz-svg .zlx__tick { font-size: 9px; fill: var(--text-2); }
.viz-svg .zlx__name { font-size: 10px; fill: var(--text); }
.viz-svg .zlx__tick, .viz-svg .zlx__name { font-family: var(--font-sans); pointer-events: none; }
/* 16 个 z′ 是灰色短竖线，正确的 token 用主色、更粗，画在最后；log Z 是警示色的竖线 */
.zlx__tok { stroke: var(--text-2); stroke-width: 1.2; }
.zlx__tok--y { stroke: var(--accent); stroke-width: 2.5; }
.zlx__lz { fill: var(--warn); }
.zlx__hit { fill: transparent; }
/* 交叉熵的梯度是灰色条形，正确的 token 用主色；z-loss 的梯度用警示色 */
.zlx__bars--ce .zlx__bar { fill: var(--text-2); }
.zlx__bars--ce .zlx__bar--y { fill: var(--accent); }
.zlx__bars--z .zlx__bar { fill: var(--warn); }
.zlx__bars[data-hl-on] .zlx__bar { stroke: var(--text); stroke-width: 1; }
.zlx__logz[data-hl-on] .zlx__lz { stroke: var(--text); stroke-width: 1; }
.zlx__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.zlx__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.zlx__read b { color: var(--accent); white-space: nowrap; }
.zlx__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
.zlx__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/z-loss.test.tsx`，看到失败后恢复（先 `cp <文件> .superpowers/sdd/11a-logs/<文件名>.bak`，看完 `cp` 回来，再 `cmp` 确认一样）。第 1 到 18 条改 `src/lib/z-loss.ts`，第 19 到 24 条改 `src/components/viz/ZLossExplorer.tsx`：

1. `  return m + Math.log(v.reduce((a, x) => a + Math.exp(x - m), 0));` 改成 `  return Math.log(v.reduce((a, x) => a + Math.exp(x), 0));`（log Z 不先减最大值，logit 到 1000 时溢出）：`1 failed`
2. `    zloss: cz * logZ ** 2,` 改成 `    zloss: cz * logZ,`（z-loss 写成 c_z·log Z，没有平方）：`3 failed`
3. `    zGrad: p.map((q) => 2 * cz * logZ * q),` 改成 `    zGrad: p.map((q) => cz * logZ * q),`（梯度丢了 2）：`2 failed`
4. `    zGrad: p.map((q) => 2 * cz * logZ * q),` 改成 `    zGrad: p.map(() => 2 * cz * logZ),`（梯度丢了 softmax）：`2 failed`
5. `    ceGrad: p.map((q, j) => q - (j === ZL_TARGET ? 1 : 0)),` 改成 `    ceGrad: p.map((q, j) => (j === ZL_TARGET ? 1 : 0) - q),`（交叉熵的梯度符号反了）：`3 failed`
6. `export const bf16Spacing = (x: number): number => 2 ** (bf16Exponent(x) - 7);` 改成 `export const bf16Spacing = (x: number): number => 2 ** (bf16Exponent(x) - 10);`（用了 FP16 的 10 位尾数）：`2 failed`
7. `    spacing: 2 ** (e - 7),` 改成 `    spacing: 2 ** (e - 6),`（读数的间距指数差 1）：`2 failed`
8. 删掉 `  if (2 ** e > a) e -= 1;` 和下一行 `  else if (2 ** (e + 1) <= a) e += 1;`（不校正 log2 的误差）：`1 failed`
9. `  return e;` 改成 `  return e + 1;`（指数差 1）：`4 failed`
10. `export const ZL_TARGET = 2;` 改成 `export const ZL_TARGET = 11;`（正确的 token 不是 logit 最大的那个）：`4 failed`
11. `export const zlLogits = (s: number, c: number): number[] => ZL_LOGITS.map((z) => s * z + c);` 改成 `export const zlLogits = (s: number, c: number): number[] => ZL_LOGITS.map((z) => s * (z + c));`（先加再乘）：`4 failed`
12. `export const ZL_SCALES: number[] = Array.from({ length: 6 }, (_, i) => 0.5 * (i + 1));` 改成 `export const ZL_SCALES: number[] = Array.from({ length: 6 }, (_, i) => 0.5 * i + 1);`（缩放的取值错了）：`2 failed`
13. `export const ZLX_RANGE = [-40, 16] as const;` 改成 `export const ZLX_RANGE = [-36, 16] as const;`（数轴装不下 c = −32、s = 3）：`6 failed`
14. `  return { y: v > 0 ? r2(base - h) : base, h };` 改成 `  return { y: v > 0 ? base : r2(base - h), h };`（条形的方向反了）：`2 failed`
15. `export const ZL_SHIFT_INIT = 8;` 改成 `export const ZL_SHIFT_INIT = 7;`（初值不是 c = 0）：`1 failed`
16. `: zlFix(c, 0));` 改成 `: String(c));`（负数用了连字符）：`1 failed`
17. `    e += 1;` 改成 `    e += 0;`（9.995 进位成 10.00 时指数没加 1）：`1 failed`
18. `${2 ** (e + 1)})` 改成 `${2 ** e + 1})`（区间的上端错了）：`3 failed`
19. `          {bars(st.zGrad, zMax, ZLX.ROW2)}` 改成 `          {bars(st.zGrad, 1, ZLX.ROW2)}`（z-loss 的条形按交叉熵的刻度画，几乎看不见）：`1 failed`
20. `        <g className="zlx__bars zlx__bars--ce" data-hl="ce">` 改成 `        <g className="zlx__bars zlx__bars--ce" data-hl="grad">`（交叉熵那一行挂了 z-loss 的 key）：`2 failed`
21. `  const order = ZL_LOGITS.map((_, j) => j).filter((j) => j !== ZL_TARGET).concat(ZL_TARGET);` 改成 `  const order = ZL_LOGITS.map((_, j) => j);`（正确的 token 不是最后画，会被别的竖线压住）：`1 failed`
22. `  const lx = Math.min(Math.max(xz, ZLX.X0 + LABEL_PAD), ZLX.X1 - LABEL_PAD);` 改成 `  const lx = xz;`（log Z 的字在两头出画板）：`1 failed`
23. `        <p className="zlx__row" data-hl="zloss">` 改成 `        <p className="zlx__row" data-hl="grad">`（z-loss 的读数挂错 key）：`1 failed`
24. `        { key: 'c', label: 'c（每个 logit 加的数）',` 改成 `        { key: 'c', label: 'c（logit 加的数）',`（滑块的名字变了）：`1 failed`

第 1 条是 $\log Z$ 不先减最大值，第 2 到 4 条是 z-loss 不平方、梯度丢了 2 或丢了 softmax，第 5 条是交叉熵的梯度符号反了，第 6 条是用了 FP16 的 10 位尾数，第 7、9 条是指数差 1，第 19 到 24 条是图里的条形、key、绘制顺序和滑块名字。

- [ ] **Step 8: README**

`README.md`，图组件清单，在 `MlpBackpropStepper` 那一条前面插入一条（接在 `InferenceCostExplorer` 后面）：

原文：

```yaml
  - `MlpBackpropStepper`（
```

改成：

```yaml
  - `ZLossExplorer`（training-stability，`client:visible`）：Explorable，三个滑块（c：每个 logit 加的数，−32、−28、…、8，初值 0；s：每个 logit 乘的数，0.5、1.0、…、3.0，初值 1.0；c_z：z-loss 的系数，0、10⁻⁵、10⁻⁴、10⁻³，初值 10⁻⁴）。玩具词表 16 个 token，一组固定的 logit z，图里是 z′ = s·z + c，正确的 token 是 z 最大的那个。上面是数轴（−40 到 16）：16 个 z′ 画成短竖线（主色是正确的 token），log Z 是警示色的竖线；下面两行条形是对每个 logit 的梯度，交叉熵的 softmax(z′) − y（刻度固定）和 z-loss 的 2c_z·log Z·softmax(z′)（警示色，按本行最大的条形缩放，c_z = 0 时高度都是 0），条形朝上表示梯度下降会把那个 logit 往下压。读数是 log Z、交叉熵、z-loss、z-loss 梯度各分量之和，以及最大的 |z′|、它落在哪个 [2^e, 2^(e+1)) 和 BF16 在那里相邻两个数的间距 2^(e−7)。玩具在 `src/lib/z-loss.ts`（softmax 用 `src/lib/load-balance.ts` 的），和 `solutions/pretraining/training_stability.py` 同一套；`ZLossPlot`（`c`、`s`、`cz`）是不带滑块的那一部分（单元测试用）。联动 key：`lse`（log Z 的竖线和读数）、`ce`（交叉熵那一行条形和读数）、`zloss`（z-loss 的读数）、`grad`（z-loss 那一行条形和各分量之和的读数）、`bf16`（BF16 间距的读数）。读数的行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `zlx__` 一节。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  122 passed (122)`、`Tests  1077 passed (1077)`；pytest `922 passed`；`101 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`
Expected：`922 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test`
Expected：0 failed，`1407 passed`、`11 skipped`（这个任务只加单元测试）。跑完 `lsof -nP -iTCP:4397 -sTCP:LISTEN` 没有输出。

图里的字（`src/lib/` 和组件里的中文字符串）照页面的措辞和缩写规则（构建只查 MDX，见「10c 审核后确认的事实」）：

```bash
command grep -n "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少" src/lib/z-loss.ts src/components/viz/ZLossExplorer.tsx
for f in src/lib/z-loss.ts src/components/viz/ZLossExplorer.tsx; do python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^\s*(//|/?\*).*$","",s); print(sys.argv[1].split("/")[-1], sorted({w for t in re.findall(r"[\x27\x60\"]([^\x27\x60\"\n]*[\u4e00-\u9fff][^\x27\x60\"\n]*)[\x27\x60\"]|>([^<>{}\n]*[\u4e00-\u9fff][^<>{}\n]*)<", s) for x in t for w in re.findall(r"(?<![A-Za-z0-9_])[A-Z][A-Z0-9]+(?![A-Za-z0-9_])", x)}))' "$f"; done
```

Expected：第一条没有输出；第二条打印 `z-loss.ts []`、`ZLossExplorer.tsx ['BF16']`（`BF16` 已经登记）。

- [ ] **Step 10: 提交**

```bash
git add src/lib/z-loss.ts src/components/viz/ZLossExplorer.tsx tests/unit/z-loss.test.tsx src/styles/viz.css README.md
git commit -m "feat: ZLossExplorer for training-stability (16 fixed toy logits z, the target being the largest, drawn as z′ = s·z + c with sliders for the shift c from −32 to 8, the scale s from 0.5 to 3 and the z-loss coefficient c_z from 0 to 10⁻³; a number line shows the 16 logits and log Z, computed after subtracting the largest logit, and two rows of bars show the gradients of the cross-entropy, softmax − y, which sum to 0, and of the z-loss, 2c_z·log Z·softmax, which sum to 2c_z·log Z and share its sign; the readouts give log Z, the cross-entropy, unchanged by the shift, the z-loss, the gradient sum and the BF16 spacing 2^(e−7) at the largest |z′|, checked in the unit test against storing in BF16, the twins of training_stability.py)"
```

---

### Task 6: training-stability 知识点（PyTorch 解法 + 页面 + E2E），pretraining 模块的第三页；qk-norm、moe-load-balancing 加指针并互为 related，scaling-laws 的 related 加本页

**推荐模型：** standard（内容照抄；qk-norm 是已审页面，只加一句和 `related`；moe-load-balancing 一句和 `related`、scaling-laws 的 `related` 和它的 spec 一处、README 两处按原文替换）

**Files:**
- Create: `solutions/pretraining/training_stability.py`、`solutions/pretraining/test_training_stability.py`、`src/content/topics/pretraining/training-stability.mdx`、`tests/e2e/training-stability.spec.ts`
- Modify: `src/content/topics/transformer/qk-norm.mdx`（已审；`qk-norm-placement` 答案末尾的追问、`related`）、`src/content/topics/architectures/moe-load-balancing.mdx`（router z-loss 那道题的追问末尾、`related`）、`src/content/topics/pretraining/scaling-laws.mdx`（`related`；Task 2 的页面）、`tests/e2e/scaling-laws.spec.ts`（`related` 的断言）、`README.md`（联动 key、现有的解法）

**Interfaces:**
- Consumes：Task 5 的 `ZLossExplorer`（默认导出）和五个联动 key（`lse`、`ce`、`zloss`、`grad`、`bf16`），`ZL_LOGITS` 和本任务的 `TOY_LOGITS` 是同一组数；qk-norm、moe-load-balancing、scaling-laws、norm-placement、weight-tying 的页面标题。
- Produces：
  - 页面 `pretraining/training-stability`：标题「训练稳定性：loss spike、z-loss 与输出 logit 发散」，`order: 3`，6 道题 `stability-sources`（概念）、`stability-zloss`（计算）、`stability-compare`（对比）、`stability-adam`（开放）、`stability-handle`（开放）、`stability-code`（手撕）；`related: [qk-norm, moe-load-balancing, scaling-laws]`。
  - `training_stability.py`：区域外的 `TOY_LOGITS`（float64 的 16 个 logit）、`TOY_TARGET`（2）、`figure_readouts(c, s, c_z)`（返回 7 个字符串，格式和图里的读数一样）；区域里的 `log_z(logits)`、`cross_entropy(logits, target)`、`z_loss(logits, c_z)`、`z_loss_grad(logits, c_z)`、`bf16_spacing(x)`、`SpikeGuard(beta=0.9, ratio=3.0)`（`is_spike(loss)` 返回 bool，属性 `avg`）、`train_with_rollback(targets, n_updates, lr, guard, ckpt_every, skip, max_rollbacks=3)`（返回 `(w, used, events)`，回滚次数到了上限还要回滚时报 `RuntimeError`）。没有别的文件导入它。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/pretraining/test_training_stability.py`：

```python
import math

import pytest
import torch

from training_stability import (
    TOY_LOGITS,
    TOY_TARGET,
    SpikeGuard,
    bf16_spacing,
    cross_entropy,
    figure_readouts,
    log_z,
    train_with_rollback,
    z_loss,
    z_loss_grad,
)

# 三行 logit（batch 是 3）：第一行是本页图里的 16 个 logit
LOGITS = torch.stack([TOY_LOGITS, 2.5 * TOY_LOGITS - 7, 0.5 * TOY_LOGITS.flip(0) + 3])
TARGET = torch.tensor([TOY_TARGET, 5, 11])


def test_log_z_matches_logsumexp_and_survives_float32_logits_above_88():
    torch.testing.assert_close(log_z(LOGITS), torch.logsumexp(LOGITS, dim=-1), rtol=0, atol=1e-12)
    big = torch.tensor([[100.0, 99.0, 0.0]], dtype=torch.float32)
    # 不减最大值的话 exp(100) 在 float32 里是 inf
    assert torch.isinf(big.exp().sum())
    assert math.isclose(log_z(big).item(), 100 + math.log(1 + math.exp(-1) + math.exp(-100)), rel_tol=1e-6)


def test_cross_entropy_matches_torch_and_does_not_move_when_every_logit_moves_by_the_same_amount():
    ce = cross_entropy(LOGITS, TARGET)
    torch.testing.assert_close(ce, torch.nn.functional.cross_entropy(LOGITS, TARGET), rtol=0, atol=1e-12)
    for c in (-32.0, -4.0, 5.0, 8.0):
        torch.testing.assert_close(cross_entropy(LOGITS + c, TARGET), ce, rtol=0, atol=1e-12)
    # float32 的 logit 到 100 也算得出来
    big = torch.tensor([[100.0, 99.0, 0.0]], dtype=torch.float32)
    assert math.isclose(cross_entropy(big, torch.tensor([1])).item(), 1 + math.log(1 + math.exp(-1)), rel_tol=1e-5)


def test_z_loss_is_c_z_times_log_z_squared_and_adding_c_turns_log_z_into_log_z_plus_c():
    lz = torch.logsumexp(LOGITS, dim=-1)
    assert math.isclose(z_loss(LOGITS, 1e-4).item(), 1e-4 * lz.pow(2).mean().item(), rel_tol=1e-12)
    for c in (-8.0, 5.0):
        assert math.isclose(z_loss(LOGITS + c, 1e-4).item(), 1e-4 * (lz + c).pow(2).mean().item(), rel_tol=1e-12)
    # 本页图里的 16 个 logit：log Z 是正的（3.56），每个 logit 加 5，z-loss 变大
    one = TOY_LOGITS.unsqueeze(0)
    assert log_z(one).item() > 0
    assert z_loss(one + 5, 1e-4) > z_loss(one, 1e-4)
    # 减掉各自的 log Z 以后 log Z 是 0，z-loss 也是 0
    assert z_loss(LOGITS - lz.unsqueeze(-1), 1e-4).item() == pytest.approx(0, abs=1e-24)


def test_the_analytic_gradient_matches_autograd():
    for c_z in (1e-5, 1e-4, 1e-3):
        z = LOGITS.clone().requires_grad_(True)
        z_loss(z, c_z).backward()
        torch.testing.assert_close(z_loss_grad(LOGITS, c_z), z.grad, rtol=1e-12, atol=1e-18)


def test_each_row_of_the_z_loss_gradient_sums_to_2_c_z_log_z_and_the_cross_entropy_gradient_to_0():
    g = z_loss_grad(LOGITS, 1e-4)
    torch.testing.assert_close(g.sum(dim=-1), 2e-4 * torch.logsumexp(LOGITS, dim=-1) / 3, rtol=1e-12, atol=0)
    z = LOGITS.clone().requires_grad_(True)
    cross_entropy(z, TARGET).backward()
    torch.testing.assert_close(z.grad.sum(dim=-1), torch.zeros(3, dtype=torch.float64), rtol=0, atol=1e-15)
    # z-loss 的梯度每一行都和那一行的 log Z 同号：log Z 是负的那一行，梯度下降把所有 logit 一起往上推
    lz = torch.logsumexp(LOGITS, dim=-1)
    assert (lz < 0).any() and (lz > 0).any()
    assert (torch.sign(g) == torch.sign(lz).unsqueeze(-1)).all()


def test_bf16_spacing_is_2_to_the_e_minus_7_and_matches_what_storing_in_bf16_does():
    for x, want in ((1.0, 2**-7), (1.99, 2**-7), (2.0, 2**-6), (-3.0, 2**-6), (0.75, 2**-8), (300.0, 2.0), (32.0, 0.25), (31.999, 0.125)):
        assert bf16_spacing(x).item() == want, x
    for x in (1.0, 3.0, 40.0, 300.0, -24.5, 0.375):
        sp = bf16_spacing(x).item() * math.copysign(1, x)
        assert torch.tensor(x).bfloat16().item() == x
        # 不到半个间距舍回 x，超过半个间距进到下一个数
        assert torch.tensor(x + 0.49 * sp).bfloat16().item() == x
        assert torch.tensor(x + 0.51 * sp).bfloat16().item() == x + sp


def test_the_figure_readouts():
    assert figure_readouts(0, 1.0, 1e-4) == ["3.56", "1.158", "1.27×10⁻³", "7.12×10⁻⁴", "2.50", "[2, 4)", "0.015625"]
    assert figure_readouts(-32, 1.0, 1e-4) == ["−28.44", "1.158", "8.09×10⁻²", "−5.69×10⁻³", "34.50", "[32, 64)", "0.25"]
    assert figure_readouts(8, 3.0, 1e-3) == ["15.47", "0.268", "2.39×10⁻¹", "3.09×10⁻²", "15.20", "[8, 16)", "0.0625"]
    assert figure_readouts(-16, 0.5, 1e-5) == ["−13.01", "1.787", "1.69×10⁻³", "−2.60×10⁻⁴", "17.25", "[16, 32)", "0.125"]
    assert figure_readouts(0, 3.0, 0.0) == ["7.47", "0.268", "0", "0", "7.50", "[4, 8)", "0.03125"]
    assert figure_readouts(-4, 1.0, 1e-4) == ["−0.44", "1.158", "1.96×10⁻⁵", "−8.85×10⁻⁵", "6.50", "[4, 8)", "0.03125"]


def test_spike_guard_compares_with_the_running_average_not_with_the_previous_step():
    guard = SpikeGuard(beta=0.9, ratio=2.0)
    # 第 3 步碰巧很低，第 4 步回到正常：和上一步比是 3.3 倍，和平均比不到 2 倍
    assert [guard.is_spike(x) for x in (2.0, 2.0, 0.6, 2.0)] == [False, False, False, False]
    avg = guard.avg
    assert math.isclose(avg, 0.9 * (0.9 * 2.0 + 0.1 * 0.6) + 0.1 * 2.0)
    assert guard.is_spike(5.0)
    # spike 那一步不进平均
    assert guard.avg == avg
    assert not guard.is_spike(2.1)


# 正常的 batch 目标在 0.9 和 1.1 之间交替，第 41 到 43 个是坏数据
TARGETS = [0.9 if i % 2 == 0 else 1.1 for i in range(80)]
for i in (41, 42, 43):
    TARGETS[i] = 4.0


def test_a_spike_rolls_back_to_the_latest_checkpoint_and_skips_the_batches_after_it():
    w, used, events = train_with_rollback(TARGETS, n_updates=60, lr=0.1, guard=SpikeGuard(), ckpt_every=10, skip=5)
    # 第 41 次更新前看到坏数据：回到第 40 次更新时存的 checkpoint，跳过第 40 到 44 个 batch
    assert events == [(41, 40, [40, 41, 42, 43, 44])]
    assert used == list(range(40)) + list(range(45, 65))
    # 恢复以后和直接在去掉这 5 个 batch 的数据上训练完全一样
    clean = TARGETS[:40] + TARGETS[45:]
    w_ref, used_ref, events_ref = train_with_rollback(clean, n_updates=60, lr=0.1, guard=SpikeGuard(), ckpt_every=10, skip=5)
    assert events_ref == []
    assert torch.equal(w, w_ref)
    assert abs(w.item() - 1) < 0.01


def test_skipping_too_few_batches_runs_into_the_bad_data_again():
    with pytest.raises(RuntimeError):
        train_with_rollback(TARGETS, n_updates=60, lr=0.1, guard=SpikeGuard(), ckpt_every=10, skip=2)
    # 跳 4 个刚好盖到第 43 个
    _, used, events = train_with_rollback(TARGETS, n_updates=60, lr=0.1, guard=SpikeGuard(), ckpt_every=10, skip=4)
    assert events == [(41, 40, [40, 41, 42, 43])]
    assert used[40] == 44
```

数字的来历：三行 logit 的第一行是图里的 16 个，`log_z`、`cross_entropy` 拿 `torch.logsumexp` 和 `torch.nn.functional.cross_entropy` 核对；float32 的 logit 到 100 时 `exp` 溢出成 inf，先减最大值就算得出来。解析梯度拿 autograd 核对。BF16 的间距拿 `torch.bfloat16` 核对，差不到半个间距的舍回原数，超过半个间距的进一格。`SpikeGuard(beta=0.9, ratio=2.0)` 读 2.0、2.0、0.6、2.0 以后平均是 1.874，界线是 3.748：第 4 步和上一步比是 3.3 倍，和平均比不到 2 倍，不算 spike；5.0 在界线上面，算 spike，而且不进平均；2.1 在界线下面。回滚的测试里第 41 到 43 个 batch 是坏数据：`skip=5` 以后的参数和直接在去掉第 40 到 44 个 batch 的数据上训练完全一样（`torch.equal`）；`skip=4` 刚好盖到第 43 个，只回滚一次；`skip=2` 每次都回到同一个 checkpoint、又碰上坏数据，第 4 次要回滚时报错。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/pretraining/test_training_stability.py`
Expected：`ModuleNotFoundError: No module named 'training_stability'`，`1 error during collection`。

- [ ] **Step 3: 解法**

新建 `solutions/pretraining/training_stability.py`：

```python
"""训练稳定性：输出层的 z-loss 和它的梯度、BF16 相邻两个数的间距，以及发现 loss spike 以后回到 checkpoint、跳过一段 batch 的训练循环，CPU 上的 PyTorch。"""
import math

import torch

# 和本页图里（src/lib/z-loss.ts 的 ZL_LOGITS）一样的 16 个 logit，正确的 token 是 logit 最大的第 2 个（从 0 数）
TOY_LOGITS = torch.tensor(
    [1.35, -0.6, 2.4, 0.15, -1.8, 0.9, -0.25, 1.1, -2.5, 0.4, -1.15, 1.9, -0.9, 0.65, -0.05, -1.45], dtype=torch.float64
)
TOY_TARGET = 2


# @region:main
def log_z(logits):
    # @step:1 log Z = log Σ_j exp(z_j)，沿最后一维算
    m = logits.max(dim=-1, keepdim=True).values
    # ⚠️ 先减掉最大值再取 exp：float32 的 exp 在 z 大于 88.7 左右时就溢出成 inf
    return m.squeeze(-1) + (logits - m).exp().sum(dim=-1).log()  # @hl:lse


def cross_entropy(logits, target):
    # @step:2 交叉熵 = log Z − z_y，按 batch 平均；每个 logit 加同一个数时不变
    z_y = logits.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    return (log_z(logits) - z_y).mean()  # @hl:ce


def z_loss(logits, c_z):
    # @step:3 z-loss = c_z · (log Z)²，按 batch 平均，把 log Z 往 0 拉
    return c_z * log_z(logits).pow(2).mean()  # @hl:zloss


def z_loss_grad(logits, c_z):
    # @step:4 对 logit 的解析梯度：2 c_z · log Z · softmax(z)，再除以 batch 大小；每一行各分量之和是 2 c_z · log Z / batch 大小
    # 💡 交叉熵的梯度 softmax(z) − y 每行加起来是 0：一起平移的方向上只有 z-loss 有梯度
    n = logits.shape[0]
    return 2 * c_z * log_z(logits).unsqueeze(-1) * logits.softmax(dim=-1) / n  # @hl:grad


def bf16_spacing(x):
    # @step:5 |x| 在 [2^e, 2^(e+1)) 里时 BF16 相邻两个数差 2^(e−7)：尾数只有 7 位
    # frexp 把 x 写成 m · 2^k，0.5 ≤ |m| < 1，所以 e = k − 1
    _, k = torch.frexp(torch.as_tensor(x, dtype=torch.float64))
    return torch.ldexp(torch.ones((), dtype=torch.float64), k - 8)  # @hl:bf16


class SpikeGuard:
    # @step:6 loss 超过它的指数移动平均的 ratio 倍就算 spike；spike 那一步的 loss 不进平均
    def __init__(self, beta=0.9, ratio=3.0):
        self.beta, self.ratio, self.avg = beta, ratio, None

    def is_spike(self, loss):
        # ⚠️ 和平均比，不和上一步比：上一步碰巧很低时，正常的一步也会被当成 spike
        if self.avg is not None and loss > self.ratio * self.avg:
            return True
        b = self.beta
        self.avg = loss if self.avg is None else b * self.avg + (1 - b) * loss
        return False


def train_with_rollback(targets, n_updates, lr, guard, ckpt_every, skip, max_rollbacks=3):
    # @step:7 玩具模型只有一个参数 w，第 i 个 batch 的 loss 是 (w − t_i)² / 2，用 autograd 求梯度、SGD 更新；真实的训练里 checkpoint 还要存优化器的状态
    w = torch.ones((), dtype=torch.float64, requires_grad=True)
    step, pos, ckpts, used, events = 0, 0, {}, [], []
    while step < n_updates:
        if step % ckpt_every == 0 and step not in ckpts:
            # 每 ckpt_every 次更新存一个 checkpoint：参数和读到了第几个 batch
            ckpts[step] = (w.detach().clone(), pos)
        loss = 0.5 * (w - targets[pos]) ** 2
        if guard.is_spike(loss.item()):
            # @step:8 回到最近的 checkpoint，从它读到的位置起跳过 skip 个 batch：盖住 spike 之前和 spike 时读到的 batch
            if len(events) == max_rollbacks:
                raise RuntimeError("回滚太多次：skip 太小，又碰上了同一段坏数据")
            back = max(ckpts)
            w0, p0 = ckpts[back]
            with torch.no_grad():
                w.copy_(w0)
            events.append((step, back, list(range(p0, p0 + skip))))
            step, pos = back, p0 + skip
            del used[back:]
            continue
        loss.backward()
        with torch.no_grad():
            w -= lr * w.grad
        w.grad = None
        used.append(pos)
        step, pos = step + 1, pos + 1
    return w.detach(), used, events
# @endregion


def figure_readouts(c, s, c_z):
    """本页图里的读数：log Z、交叉熵、z-loss、z-loss 梯度各分量之和、最大的 |z′|、它所在的区间和那里的 BF16 间距（和 src/lib/z-loss.ts 同样的格式）。"""
    z = (s * TOY_LOGITS + c).unsqueeze(0)
    lz = log_z(z).item()
    ce = cross_entropy(z, torch.tensor([TOY_TARGET])).item()
    big = z.abs().max().item()
    sp = bf16_spacing(big).item()
    e = round(math.log2(sp)) + 7
    return [_fix(lz, 2), _fix(ce, 3), _sci(z_loss(z, c_z).item()), _sci(2 * c_z * lz), _fix(big, 2), f"[{2 ** e}, {2 ** (e + 1)})", repr(sp)]


_SUP = dict(zip("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻"))


def _fix(v, d):
    t = f"{abs(v):.{d}f}"
    return "−" + t if v < 0 and float(t) != 0 else t


def _sci(v):
    if v == 0:
        return "0"
    a = abs(v)
    e = math.floor(math.log10(a))
    m = f"{a * 10 ** -e if e < 0 else a / 10 ** e:.2f}"
    if m == "10.00":
        e, m = e + 1, "1.00"
    return ("−" if v < 0 else "") + m + "×10" + "".join(_SUP[ch] for ch in str(e))
```

区域里最长的一行 90 列（汉字按两列算，`# @hl` 标记和 `# @step` 那一行不算），1280 下代码框不横向滚动。数都用 float64 的张量算，`torch.frexp`、`torch.ldexp` 是精确的，两种 Python 的结果一样。

- [ ] **Step 4: 跑测试，确认通过（两种 Python）**

Run: `npm run test:py -- solutions/pretraining/test_training_stability.py`
Expected：`10 passed`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest solutions/pretraining`（在仓库根目录跑；没有这个 venv 就跳过，在报告里说）
Expected：`33 passed`（本任务 10 个，Task 2、4 的 23 个不变）。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改（第 9、10 条是一组改动），跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/pretraining/test_training_stability.py -q -o addopts=`，看到失败后恢复（先 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`，再 `cp solutions/pretraining/training_stability.py .superpowers/sdd/11a-logs/training_stability.py.bak`，看完 `cp` 回来，再 `cmp`）：

1. `    return c_z * log_z(logits).pow(2).mean()  # @hl:zloss` 改成 `    return c_z * log_z(logits).mean()  # @hl:zloss`（z-loss 写成 c_z · log Z，没有平方）：`3 failed`
2. `    return 2 * c_z * log_z(logits).unsqueeze(-1) * logits.softmax(dim=-1) / n  # @hl:grad` 改成 `    return c_z * log_z(logits).unsqueeze(-1) * logits.softmax(dim=-1) / n  # @hl:grad`（梯度丢了 2）：`2 failed`
3. `    return 2 * c_z * log_z(logits).unsqueeze(-1) * logits.softmax(dim=-1) / n  # @hl:grad` 改成 `    return 2 * c_z * log_z(logits).unsqueeze(-1) * torch.ones_like(logits) / n  # @hl:grad`（梯度丢了 softmax）：`2 failed`
4. `    return 2 * c_z * log_z(logits).unsqueeze(-1) * logits.softmax(dim=-1) / n  # @hl:grad` 改成 `    return 2 * c_z * log_z(logits).unsqueeze(-1) * logits.softmax(dim=-1)  # @hl:grad`（忘了按 batch 平均）：`2 failed`
5. `    return m.squeeze(-1) + (logits - m).exp().sum(dim=-1).log()  # @hl:lse` 改成 `    return logits.exp().sum(dim=-1).log()  # @hl:lse`（log Z 不先减最大值，float32 的 logit 到 100 时溢出）：`2 failed`
6. `    return (log_z(logits) - z_y).mean()  # @hl:ce` 改成 `    return -(z_y.exp() / logits.exp().sum(dim=-1)).log().mean()  # @hl:ce`（交叉熵用没减最大值的 exp 算）：`1 failed`
7. `    return torch.ldexp(torch.ones((), dtype=torch.float64), k - 8)  # @hl:bf16` 改成 `    return torch.ldexp(torch.ones((), dtype=torch.float64), k - 11)  # @hl:bf16`（用了 FP16 的 10 位尾数）：`2 failed`
8. `    return torch.ldexp(torch.ones((), dtype=torch.float64), k - 8)  # @hl:bf16` 改成 `    return torch.ldexp(torch.ones((), dtype=torch.float64), k - 7)  # @hl:bf16`（指数差 1）：`2 failed`
9. `__init__` 里的 `        self.beta, self.ratio, self.avg = beta, ratio, None` 改成 `        self.beta, self.ratio, self.avg, self.prev = beta, ratio, None, None`，`is_spike` 的比较改成 `        if self.prev is not None and loss > self.ratio * self.prev:`，并在 `        b = self.beta` 前面加一行 `        self.prev = loss`（和上一步的 loss 比，三处一起改）：`1 failed`
10. `is_spike` 里注释下面的五行（从 `        if self.avg is not None and loss > self.ratio * self.avg:` 到 `        return False`）换成四行 `        old = self.avg`、`        b = self.beta`、`        self.avg = loss if old is None else b * old + (1 - b) * loss`、`        return old is not None and loss > self.ratio * old`（先更新平均再比较，spike 那一步的 loss 进了平均）：`1 failed`
11. `            back = max(ckpts)` 改成 `            back = min(ckpts)`（回到最早的 checkpoint）：`2 failed`
12. `            step, pos = back, p0 + skip` 改成 `            step, pos = back, p0`（回滚以后没有跳过 batch）：`2 failed`
13. `            step, pos = back, p0 + skip` 改成 `            step, pos = back, pos + skip`（从 spike 那一步起跳，checkpoint 和 spike 之间的 batch 又读一遍）：`2 failed`
14. `            del used[back:]` 改成 `            pass`（回滚以后没有丢掉 checkpoint 之后的更新记录）：`2 failed`
15. `                w.copy_(w0)` 改成 `                pass`（只挪了数据的位置，参数没有回滚）：`1 failed`

第 1 到 3 条是 z-loss 不平方、梯度丢了 2 或丢了 softmax，第 5、6 条是 log Z 不先减最大值、交叉熵用没减最大值的 exp 算，第 7 条是用了 FP16 的 10 位尾数，第 8 条是指数差 1，第 9 条是和上一步的 loss 比，第 10 条是 spike 进了平均，第 11 条是回到最早的 checkpoint，第 12、13 条是没有跳过或从 spike 那一步起跳。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/training-stability.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'pretraining/training-stability/';
const TITLE = '「训练稳定性：loss spike、z-loss 与输出 logit 发散」那一页';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const LINES = {
  lse: ['return m.squeeze(-1) + (logits - m).exp().sum(dim=-1).log()'],
  ce: ['return (log_z(logits) - z_y).mean()'],
  zloss: ['return c_z * log_z(logits).pow(2).mean()'],
  grad: ['return 2 * c_z * log_z(logits).unsqueeze(-1) * logits.softmax(dim=-1) / n'],
  bf16: ['return torch.ldexp(torch.ones((), dtype=torch.float64), k - 8)'],
} as const;
/** 每个 key 在图里挂了几个元素：lse 是 log Z 的竖线和读数，ce 是交叉熵那一行条形和读数，grad 是 z-loss 那一行条形和各分量之和的读数，zloss、bf16 各是一行读数 */
const IN_FIG = { lse: 2, ce: 2, zloss: 1, grad: 2, bf16: 1 } as const;
const S = { c: 'c（每个 logit 加的数）', s: 's（每个 logit 乘的数）', cz: 'c_z（z-loss 的系数）' } as const;

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, k: keyof typeof S) => fig.getByRole('slider', { name: S[k], exact: true });
const reads = (fig: Locator) => Promise.all(['logz', 'ce', 'zloss', 'gsum', 'maxabs', 'range', 'spacing'].map((k) => fig.locator(`[data-v="${k}"]`).textContent()));

test('c = 0, s = 1.0 and c_z = 10⁻⁴ start at log Z = 3.56 and a cross-entropy of 1.158, the shift moves log Z but not the cross-entropy, and each slider moves its own input', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.zlx');
  const at = async (c: string, s: string, cz: string, label: string, text: string) => {
    await expect(box).toHaveAttribute('data-c', c);
    await expect(box).toHaveAttribute('data-s', s);
    await expect(box).toHaveAttribute('data-cz', cz);
    await expect(slider(fig, 'c')).toHaveAttribute('aria-valuetext', text);
    await expect(slider(fig, 's')).toHaveAttribute('aria-valuetext', s);
    await expect(slider(fig, 'cz')).toHaveAttribute('aria-valuetext', label);
  };
  await at('0', '1.0', '0.0001', '10⁻⁴', '0');
  expect(await reads(fig)).toEqual(['3.56', '1.158', '1.27×10⁻³', '7.12×10⁻⁴', '2.50', '[2, 4)', '0.015625']);
  await expect(fig.locator('.zlx__tok')).toHaveCount(16);
  await expect(fig.locator('.zlx__bar')).toHaveCount(32);

  await slider(fig, 'c').press('Home');
  await at('-32', '1.0', '0.0001', '10⁻⁴', '−32');
  // 交叉熵不变，log Z 跟着减了 32
  expect(await reads(fig)).toEqual(['−28.44', '1.158', '8.09×10⁻²', '−5.69×10⁻³', '34.50', '[32, 64)', '0.25']);
  await slider(fig, 's').press('End');
  await at('-32', '3.0', '0.0001', '10⁻⁴', '−32');
  expect(await reads(fig)).toEqual(['−24.53', '0.268', '6.02×10⁻²', '−4.91×10⁻³', '39.50', '[32, 64)', '0.25']);
  await slider(fig, 'cz').press('End');
  await at('-32', '3.0', '0.001', '10⁻³', '−32');
  expect(await reads(fig)).toEqual(['−24.53', '0.268', '6.02×10⁻¹', '−4.91×10⁻²', '39.50', '[32, 64)', '0.25']);
  await slider(fig, 'c').press('End');
  await at('8', '3.0', '0.001', '10⁻³', '+8');
  expect(await reads(fig)).toEqual(['15.47', '0.268', '2.39×10⁻¹', '3.09×10⁻²', '15.20', '[8, 16)', '0.0625']);
  await slider(fig, 'cz').press('Home');
  await at('8', '3.0', '0', '0', '+8');
  expect(await reads(fig)).toEqual(['15.47', '0.268', '0', '0', '15.20', '[8, 16)', '0.0625']);
  // c_z = 0 时 z-loss 那一行的条形高度都是 0
  const heights = await fig.locator('.zlx__bars--z .zlx__bar').evaluateAll((rs) => rs.map((r) => r.getAttribute('height')));
  expect(new Set(heights)).toEqual(new Set(['0']));
  await slider(fig, 's').press('Home');
  await at('8', '0.5', '0', '0', '+8');
  expect(await reads(fig)).toEqual(['10.99', '1.787', '0', '0', '9.20', '[8, 16)', '0.0625']);
  for (let i = 0; i < 2; i++) await slider(fig, 'c').press('ArrowLeft');
  await at('0', '0.5', '0', '0', '0');
  expect(await reads(fig)).toEqual(['2.99', '1.787', '0', '0', '1.25', '[1, 2)', '0.0078125']);
  expect(errors).toEqual([]);
});

test('each linked line lights its marks or readout, and pointing at the figure lights the line', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  for (const key of ['lse', 'ce', 'zloss', 'grad', 'bf16'] as const) {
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
  const lz = fig.locator('.zlx__logz .zlx__lz');
  await lz.scrollIntoViewIfNeeded();
  await point(lz, mobile);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText(LINES.lse[0]);
  await expect(page.locator('[data-hl-on]')).toHaveCount(IN_FIG.lse + 1);
  const bar = fig.locator('.zlx__bars--ce .zlx__bar--y');
  await point(bar, mobile);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText(LINES.ce[0]);
  await expect(fig.locator('.zlx__bars[data-hl-on]')).toHaveCount(1);
  const zbar = fig.locator('.zlx__bars--z .zlx__bar--y');
  await point(zbar, mobile);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText(LINES.grad[0]);
  const row = fig.locator('.zlx__row[data-hl="bf16"]');
  await point(row, mobile);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText(LINES.bf16[0]);
});

test('the code has log Z, the two losses, the gradient, the BF16 spacing, the guard and the rollback, and the page has six questions with one 手撕', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/pretraining/training_stability.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def log_z(logits):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(9); // 8 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(5);
  await expect(code).toContainText('class SpikeGuard:');
  await expect(code).toContainText('def train_with_rollback(targets, n_updates, lr, guard, ckpt_every, skip, max_rollbacks=3):');
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  for (const [type, n] of [['概念', 1], ['计算', 1], ['对比', 1], ['开放', 2], ['手撕', 1]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  const article = page.locator('.article');
  for (const t of [
    '「QK-norm 与 attention logit 增长」那一页',
    '「MoE 负载均衡：辅助损失、z-loss 与 aux-loss-free」那一页',
    '「Scaling law：Kaplan、Chinchilla 与怎样拟合」那一页',
    '「norm 的位置：Post-LN、Pre-LN、Sandwich、Peri-LN」那一页',
    '「Weight Tying 与 Embedding 设计」那一页',
  ])
    await expect(article).toContainText(t);
});

test('the target takes the accent colour, log Z and the z-loss bars the warning colour, the other logits and cross-entropy bars a muted grey, in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  const fig = await open(page);
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'strokeWidth') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const accent = await tokenColor(page, '--accent');
  const warn = await tokenColor(page, '--warn');
  const grey = await tokenColor(page, '--text-2');
  expect(await style(fig.locator('.zlx__tok--y'), 'stroke')).toBe(accent);
  expect(await style(fig.locator('.zlx__tok--y'), 'strokeWidth')).toBe('2.5px');
  expect(await style(fig.locator('.zlx__tok:not(.zlx__tok--y)').first(), 'stroke')).toBe(grey);
  expect(await style(fig.locator('.zlx__lz'), 'fill')).toBe(warn);
  expect(await style(fig.locator('.zlx__hit'), 'fill')).toBe('rgba(0, 0, 0, 0)');
  expect(await style(fig.locator('.zlx__bars--ce .zlx__bar--y'), 'fill')).toBe(accent);
  expect(await style(fig.locator('.zlx__bars--ce .zlx__bar:not(.zlx__bar--y)').first(), 'fill')).toBe(grey);
  expect(await style(fig.locator('.zlx__bars--z .zlx__bar').first(), 'fill')).toBe(warn);
  expect(await style(fig.locator('.zlx__bars--z .zlx__bar--y'), 'fill')).toBe(warn);
});

/** 出了画板的字，和压在一起的字 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.zlx svg').evaluate((svg: SVGSVGElement) => {
    const vb = svg.viewBox.baseVal;
    const out: string[] = [];
    // 左右各留 1.5 个单位；上下留 0.5：getBBox 的高度含字体的上下留白，比字形本身高，各平台的字体也不一样
    const texts = [...svg.querySelectorAll<SVGTextElement>('text')];
    for (const t of texts) {
      const b = t.getBBox();
      if (b.x < vb.x + 1.5 || b.y < vb.y + 0.5 || b.x + b.width > vb.x + vb.width - 1.5 || b.y + b.height > vb.y + vb.height - 0.5) out.push(`画板：${t.textContent}`);
    }
    // log Z 的字不压住标题和刻度
    const lz = texts.find((t) => t.textContent === 'log Z')!.getBBox();
    for (const t of texts) {
      if (t.textContent === 'log Z') continue;
      const b = t.getBBox();
      if (lz.x < b.x + b.width && b.x < lz.x + lz.width && lz.y < b.y + b.height && b.y < lz.y + lz.height) out.push(`log Z 压住：${t.textContent}`);
    }
    return out;
  });
}

test('the figure fits, and the labels stay on the board at the four corners of c and s', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  const box = fig.locator('.zlx');
  for (const ck of ['Home', 'End'] as const) {
    await slider(fig, 'c').press(ck);
    for (const sk of ['Home', 'End'] as const) {
      await slider(fig, 's').press(sk);
      await expect(box).toHaveAttribute('data-s', sk === 'Home' ? '0.5' : '3.0');
      expect(await stray(fig), `${ck} ${sk}`).toEqual([]);
    }
  }
  await expectFiguresFit(page);
});

test('qk-norm and moe-load-balancing point here, they and scaling-laws list it as related both ways, and it is the third page of the module', async ({ page }) => {
  test.slow();
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['qk-norm', 'moe-load-balancing', 'scaling-laws']);
  for (const p of ['transformer/qk-norm/', 'architectures/moe-load-balancing/']) {
    await page.goto(p);
    await expect(page.locator('.article'), p).toContainText(TITLE);
  }
  for (const p of ['transformer/qk-norm/', 'architectures/moe-load-balancing/', 'pretraining/scaling-laws/']) {
    await page.goto(p);
    await expect(page.locator('#related a[href$="pretraining/training-stability/"]'), p).toHaveCount(1);
  }
  await page.goto('pretraining/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 3)).toEqual(['scaling-laws', 'inference-aware-scaling', 'training-stability']);
  await expect(page.locator('article[data-topic="training-stability"]')).toContainText('6 道面试题 · 含手撕');
});
```

`[data-hl-on]` 的个数按 Task 5 的结构数：`lse` 是 log Z 的竖线和它的读数（2 个），`ce` 是交叉熵那一行条形和读数（2 个），`grad` 是 z-loss 那一行条形和各分量之和的读数（2 个），`zloss`、`bf16` 各是一行读数（1 个）；各加上代码一行。三个滑块在初值和两端都断言 `aria-valuetext`。「放得下」那条在 $c$、$s$ 的四个角用 `getBBox` 查文字不出画板、「log Z」的字不压住标题和刻度。最后一条查 qk-norm 和 moe-load-balancing 指向本页，三页的 `related` 里有本页，本页是模块的第三页。

- [ ] **Step 7: 跑 E2E，确认失败**

这一步在写页面和改三页之前跑。

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/training-stability.spec.ts`
Expected：`101 page(s) built`；`12 failed`（页面还不存在）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/pretraining/training-stability.mdx`：

```markdown
---
title: 训练稳定性：loss spike、z-loss 与输出 logit 发散
module: pretraining
order: 3
summary: 大模型预训练里 loss 会突然跳高（spike），有时自己回落，有时一路发散，模型越大越常见、代价越高。成因大致有几类：attention logit 增长、输出 logit 发散、Adam 的二阶矩估计跟不上梯度、坏数据、嵌入和子层的尺度。交叉熵对所有 logit 加同一个数不变，这个方向上没有回复力，log Z 可以漂得很远；z-loss 加一项 c_z·(log Z)² 把它拉回 0，PaLM 取 c_z = 10⁻⁴。工程上监控梯度范数和最大 logit，出了 spike 就回到更早的 checkpoint、跳过一段数据，并用小模型加大学习率复现不稳定
keyPoints:
  - 'loss spike 的几类来源：attention logit 增长（见「QK-norm 与 attention logit 增长」那一页），输出 logit 发散，Adam 的二阶矩 $v_t$ 跟不上梯度的变化，噪声数据和坏 batch，嵌入和子层的尺度。Wortsman 等（2309.14322）在小模型上加大学习率复现了前两类，以前在大模型上用的 QK-norm 和 z-loss 在小模型上同样有效'
  - 'z-loss 是 $\mathcal L_z = c_z \log^2 Z$，$Z = \sum_j e^{z_j}$。对 logit 的梯度是 $2c_z \log Z\cdot p_j$，$p = \mathrm{softmax}(z)$，各分量之和是 $2c_z\log Z$；交叉熵的梯度 $p - y$ 各分量之和是 0。所有 logit 一起平移的方向上只有 z-loss 有梯度，它把 $\log Z$ 拉向 0。PaLM（2204.02311）用 $c_z = 10^{-4}$（v5 §5），Chameleon（2405.09818）用 $10^{-5}$（§2.3）'
  - 'BF16 有 8 位指数、7 位尾数，范围和 FP32 一样（1905.12322）。$|x|$ 在 $[2^e, 2^{e+1})$ 里时相邻两个数差 $2^{e-7}$，logit 在 40 附近时间距是 0.25。logit 整体离 0 越远，舍入误差越大'
  - 'Adam：Molybog 等（2304.09871）在 7B 到 546B 的训练里看到更新向量的范数较大、方向却和下降方向基本不相关；Bai 等（2506.04805）v2 说 $v_t$ 和 $g_t^2$ 脱节、自顾自衰减，预条件后 Hessian 的最大特征值长时间超过 $2/\eta$，表现为 spike，降低 $\beta_2$ 能缓解'
  - '工程上：PaLM 最大的模型训练中 spike 约 20 次，开着梯度裁剪也有，做法是从 spike 开始前约 100 步的 checkpoint 重启、跳过约 200–500 个 batch（v5 §5.1）。OLMo 2（2501.00656）的稳定性改动包括过滤重复 n-gram、改初始化、调整 norm 的位置并加 QK-norm、z-loss、把 AdamW 的 $\epsilon$ 从 $10^{-5}$ 降到 $10^{-8}$、嵌入不加 weight decay（v3 §3）'
stats:
  - { value: "10⁻⁴", label: "PaLM v5 §5 的 z-loss 系数，加在 log² Z 前面，鼓励 softmax 的归一化项接近 0" }
  - { value: "约 20 次", label: "PaLM v5 §5.1：最大的模型训练中 loss spike 的次数，做法是退回 spike 前约 100 步、跳过约 200–500 个 batch" }
  - { value: "0.25", label: "BF16 在 [32, 64) 里相邻两个数的间距（7 位尾数）；在 [1, 2) 里是 1/128" }
questions:
  - id: stability-sources
    type: 概念
    q: 大模型预训练里的 loss spike 有哪几类成因？分别看哪些指标来诊断？
    a: |
      - **现象。** loss 在几步之内突然跳高，有时自己回落，有时收不回来、一路发散；也有不跳、慢慢变坏的发散。PaLM（2204.02311）最大的模型在训练中 spike 了约 20 次，开着梯度裁剪也有，小模型上没有出现（v5 §5.1）。OLMo 2（2501.00656）v3 §3 说，模型越大 spike 越频繁，梯度范数的大 spike 常常出现在 loss spike 之前。
      - **attention logit 增长。** $\|q\|\,\|k\|$ 跟着权重变大，attention 的 softmax 趋于 one-hot。看每层的最大 attention logit。QK-norm 一类的办法见「QK-norm 与 attention logit 增长」那一页。
      - **输出 logit 发散。** 交叉熵对所有 logit 加同一个数不变，$\log Z$ 没有约束，可以漂得很远。Wortsman 等（2309.14322）v2 §3.1.2 看到输出 logit 变得很负，而且出现在训练后期；没有 weight decay 时各个规模都会出现，z-loss 能解决。看 $\log Z$ 和输出 logit 的范数，Chameleon（2405.09818）§2.3 说，输出范数不受控的增长和之后的 loss 发散高度相关。
      - **优化器。** Adam 的二阶矩估计跟不上梯度的突变，或者梯度小到和 $\epsilon$ 同一量级。看更新的 RMS、各层的梯度范数。
      - **数据。** 重复的 n-gram、乱码一类的噪声数据。Zhang 等（2602.02400）往干净数据里注入均匀随机噪声，480M 到 5.2B 的模型都会因此发散，概率取决于噪声类型、噪声量和模型规模，更深的模型更容易发散。看出 spike 的那几个 batch 的内容。
      - **结构和初始化。** 嵌入太小、子层相对 shortcut 太大时，梯度范数容易突然变大（Spike No More，2312.16903）。norm 放在哪里见「norm 的位置：Post-LN、Pre-LN、Sandwich、Peri-LN」那一页。
      - **怎样定位。** 先看 spike 前后梯度范数、最大 attention logit、$\log Z$、更新的 RMS 哪个先变，再从更早的 checkpoint 喂同一段数据，看会不会复现。PaLM 这样做过，同一段数据从更早的 checkpoint 开始训没有 spike，他们的结论是 spike 来自特定数据和特定参数状态的组合（v5 §5.1）。
  - id: stability-zloss
    type: 计算
    q: z-loss 是什么？推导它对 logit 的梯度，说明它为什么能防输出 logit 发散。每个 logit 加 5 时 z-loss 怎么变？
    a: |
      - **定义。** 输出层的 logit 是 $z_1, \dots, z_V$，$Z = \sum_j e^{z_j}$，$p = \mathrm{softmax}(z)$。z-loss 是 $\mathcal L_z = c_z\log^2 Z$，和交叉熵一起按 token 平均。PaLM（2204.02311）v5 §5 用 $c_z = 10^{-4}$，用意是让 softmax 的归一化项 $\log Z$ 接近 0，他们发现这样训练更稳定。
      - **梯度。** $\partial\log Z/\partial z_j = p_j$，所以

        $$
        \frac{\partial \mathcal L_z}{\partial z_j} = 2c_z\log Z\cdot p_j
        $$

        各分量之和是 $2c_z\log Z$。交叉熵 $\log Z - z_y$ 的梯度是 $p_j - [j = y]$，各分量之和是 $1 - 1 = 0$。
      - **为什么管用。** 所有 logit 加同一个数时 $p$ 和交叉熵都不变。沿 $(1, \dots, 1)$ 方向的导数等于各分量之和，交叉熵的是 0，这个方向上没有回复力，$\log Z$ 可以随着训练漂走。z-loss 的是 $2c_z\log Z$：$\log Z > 0$ 时梯度下降把所有 logit 一起往下推，$\log Z < 0$ 时往上推，把 $\log Z$ 拉回 0。$\log Z = 0$ 时 $p_j = e^{z_j}$，logit 本身就是对数概率。
      - **加 5。** 加 $c$ 以后 $\log Z$ 变成 $\log Z + c$，z-loss 变成 $c_z(\log Z + c)^2$。加 5 时，$\log Z > -2.5$ 的 z-loss 变大，$\log Z < -2.5$ 的变小，所以要说清楚加的数和 $\log Z$ 的符号。本页「图示」一节 $s = 1$、$c = 0$ 时 $\log Z = 3.56$，$c$ 加到 8 时 z-loss 从 $1.27\times10^{-3}$ 变成 $1.34\times10^{-2}$（$c_z = 10^{-4}$）。
      - **和 BF16 的关系。** `ST-MoE`（2202.08906）v2 §3.4 这样解释 router z-loss 的作用：BF16 只有 7 位尾数，相邻两个 2 的幂之间的数用同样多的尾数表示，数越大舍入误差越大，z-loss 让 logit 保持较小，表示得更准。§3 说 router z-loss 是从 Mesh TensorFlow 里用在最后一层 softmax logit 上的 z-loss 改来的。router 上的那一项见「MoE 负载均衡：辅助损失、z-loss 与 aux-loss-free」那一页。

      追问：z-loss 的梯度在反向传播里还要经过哪些地方？2026 年的 2609.16179（单作者，只看了摘要）把 logit 空间的梯度看成在 z-loss 分支注入的「源」，效果取决于它怎样被传回去。传输的因素包括共同平移的坐标、绑定嵌入的通路、输出到隐状态的增益、融合 loss 里源的一致性、优化器面对的更新、top-$k$ router 的归约尺度。摘要说，前向的 z-loss 几乎一样时，logit 空间的梯度和最后的参数更新可以不同。
  - id: stability-compare
    type: 对比
    q: 对照本页「图示」一节，QK-norm、z-loss、logit soft-capping、输出嵌入中心化各管哪一处？各有什么代价？
    a: |
      - **QK-norm。** 管 attention 里面的 logit：对每个 head 的 $q$、$k$ 做 RMSNorm，logit 只由夹角和可学习的 scale 决定。它不管输出层。Chameleon（2405.09818）§2.3 说 QK-Norm 帮了 Transformer 里面的 softmax，却解决不了最后一层 softmax 的 logit 平移，所以还要加 z-loss。细节见「QK-norm 与 attention logit 增长」那一页。
      - **z-loss。** 管输出层的 $\log Z$：给所有 logit 一起平移的方向加上回复力，梯度和 $p$ 成正比。代价是多一个超参 $c_z$，各家的取值不同，PaLM 是 $10^{-4}$，Chameleon 是 $10^{-5}$，OLMo 2 v3 的正文（§3.3.3）写 $10^{-4}$、表 1 写 $10^{-5}$。OLMo 2 还发现 Flash Attention 融合实现的 z-loss 和普通的 PyTorch 实现前向一样、反向不同，他们怀疑是精度的差别（§3.3.3）。
      - **logit soft-capping。** 把 logit 换成 $\kappa\tanh(z/\kappa)$，直接限定在 $(-\kappa, \kappa)$ 里。Gemma 2（2408.00118）§2 对 attention 取 $\kappa = 50$、对最后一层取 30，论文没有说是为了稳定。tanh 在大 logit 处饱和，梯度跟着变小；它只限幅，不管 logit 为什么变大。attention 上和 QK-norm 的比较见「QK-norm 与 attention logit 增长」那一页。
      - **输出嵌入中心化。** Stollenwerk 等（2601.02031）v3 认为 z-loss 和 soft-capping 只治症状，把输出 logit 发散归因于输出嵌入的各向异性。$\mu$-centering 在每步优化之后把每个输出嵌入减去它们的均值 $\mu$，$\mu$-loss 加一项 $\lambda\,\mu\cdot\mu$。两者训练的稳定性都好于 z-loss、和 soft-capping 相当，绑不绑定嵌入都成立（v2 起的实验），$\mu$-loss 对正则系数远不如 z-loss 敏感。代价是要改输出层的实现，实验只做到 221M 的模型（§3）。
      - **在图上看。** 本页「图示」一节的图只画输出层的 16 个 logit。拖动 $c$ 时所有 logit 加同一个数，交叉熵不变，$c_z$ 不是 0 时 z-loss 的读数跟着变，这是 z-loss 管的方向。拖动 $s$ 或把 $c$ 拖到两端时 logit 的绝对值变大，最大的 $|z'|$ 和它那里的 BF16 间距跟着变，soft-capping 限制的正是每个 logit 的绝对值。QK-norm 管的 attention logit 不在图里。
      - **共同点。** 四种办法都在限制 logit 的大小或漂移，只是地方不同。QK-norm 在 attention 里面，z-loss 和中心化在输出层，soft-capping 直接截断。

      追问：这些办法为什么都管用？2026 年的 2610.38277（7 位作者，只看了摘要）研究训练很久以后才出现、以发散告终的 spike，他们叫 time-bomb spike。摘要说，这种 spike 之前最后输出层的量化误差迅速增长，降低数值精度让它来得更早；他们在输出层上把 AdamW 换成带动量的 SGD，还发现文献里已有的缓解办法都减小了量化误差。
  - id: stability-adam
    type: 开放
    q: Adam 为什么会引发 loss spike？和 $v_t$、$\epsilon$ 有什么关系，能怎样改？
    a: |
      - **Adam 的更新。** $m_t$、$v_t$ 是梯度和梯度平方的指数移动平均，更新是 $\eta\,\hat m_t/(\sqrt{\hat v_t} + \epsilon)$。$v_t$ 大约记得最近 $1/(1-\beta_2)$ 步，$\beta_2 = 0.95$ 时约 20 步，$0.999$ 时约 1000 步。
      - **$v_t$ 跟不上。** Bai 等（2506.04805）v2 的解释：某些层的梯度变小以后 $v_t$ 跟着衰减，预条件后 Hessian $\hat H_t$ 的最大特征值慢慢变大。超过 $2/\eta$ 以后梯度开始变大，$v_t$ 却还在按 $\beta_2$ 自顾自衰减（和 $g_t^2$ 脱节），这段时间里 loss 跳高；等梯度大到能推高 $v_t$，最大特征值回到 $2/\eta$ 以下，loss 才回落。他们把这分成五个阶段，用梯度方向上的曲率预测 spike，在 187M 参数的 LLaMA 结构模型上对上了全部 7 次 spike，并发现降低 $\beta_2$ 能缓解（§6.2）。
      - **更新和下降方向不相关。** Molybog 等（2304.09871）在 7B、30B、65B、546B 的训练里看到，Adam 会进入一种状态，更新向量的范数较大，方向却和损失下降的方向基本不相关，于是发散；深模型、大 batch 时更容易出现。他们归因于前面几层的梯度估计在时间上相关，这些层的梯度范数远低于 $\epsilon = 10^{-8}$（§6、§9）。
      - **$\epsilon$ 太大也有问题。** Wortsman 等（2309.14322）v2 §3.4 看到，模型越大、学习率越大，梯度的 RMS 越小，默认的 $\epsilon = 10^{-8}$ 显得太大，更新变得太小。4.8B 的模型在学习率 0.3 时把 $\epsilon$ 降到 $10^{-15}$，loss 变好，升到 $10^{-6}$ 则发散。OLMo 2（2501.00656）v3 §3.4.1 把 AdamW 的 $\epsilon$ 从 $10^{-5}$ 降到 $10^{-8}$，梯度范数更快稳定、之后一直更低。
      - **能怎样改。** 降低 $\beta_2$，让 $v_t$ 跟得上（Bai 等）。调小 $\epsilon$，Molybog 等说这和低精度训练不太合得来；他们还列了降学习率、减小 batch、更新的分布变成双峰时重置优化器状态（§7.1）。
      - **自适应裁剪和新优化器。** AdaGC（2502.11034）按张量裁剪梯度，上限相对于这个张量历史上裁剪后梯度范数的指数移动平均，摘要说它在三个模型上都把 spike 分数降到 0。MSign（2602.01734）的摘要说，它周期性地做矩阵符号运算恢复权重的稳定秩，在 5M 到 3B 的模型上防住了训练失败，额外开销不到 7%。$\beta_2$、$\epsilon$ 怎样取是优化器本身的话题，本页只把 Adam 当成 spike 的一个来源。
  - id: stability-handle
    type: 开放
    q: 训练中出现 loss spike 时工程上怎么处理？怎样用小规模的代理实验找原因？
    a: |
      - **先监控。** 每步记 loss、全局和各层的梯度范数、更新的 RMS、最大 attention logit、输出层的 $\log Z$。OLMo 2（2501.00656）v3 §3.2 的 spike 分数是时间序列里偏离最近 1000 个值的滑动平均 7 个标准差以上的值所占的比例。
      - **回滚、跳数据。** PaLM（2204.02311）v5 §5.1 从 spike 开始前约 100 步的 checkpoint 重启，跳过约 200–500 个 batch，盖住 spike 之前和 spike 时看到的数据，同一处没有再 spike。他们拿 spike 附近的 batch 从更早的 checkpoint 开始训，并没有 spike，所以认为原因不是单纯的坏数据，而是特定数据和特定参数状态的组合。Molybog 等（2304.09871）§7.1 说，跳 batch 只在训练早期比较管用。
      - **降学习率、换配方。** spike 反复出现时降学习率，或者换上结构上的改动再从 checkpoint 接着训。OLMo 2 v3 §3 的一组改动都为了稳定，包括过滤含 32 个以上连续重复 n-gram 的文档并在训练时屏蔽重复的部分，把初始化改成均值 0、标准差 0.02（梯度 L2 范数的 spike 分数从 0.40 降到 0.03），把 norm 移到 attention 和 MLP 的输出上并加 QK-norm，加 z-loss，把 AdamW 的 $\epsilon$ 降到 $10^{-8}$，嵌入不加 weight decay。
      - **小规模代理实验。** Wortsman 等（2309.14322）用小模型加大学习率复现大模型上的两类不稳定，用「最终 loss 对学习率的敏感度」衡量一个改动：学习率扫三个数量级，看最终 loss 离最好的值平均差多少（v2 §2.2）。更长的 warmup、把学习率和 weight decay 分开调都降低敏感度，加深比加宽让敏感度涨得更快（§1）。
      - **从趋势里提前看。** Wortsman 等还从小模型的 scaling 趋势里预测不稳定。attention logit 超过 $10^4$ 的点都发散了，二次拟合预测 4.8B 的模型在学习率 $10^{-2}$、不加 qk-layernorm 时也会越过这个值，实际训了一次，果然发散（§3.3）。
      - **区分成因。** 噪声数据引起的发散和大学习率引起的不一样。Zhang 等（2602.02400）§4.3 看到，大学习率的发散在最大 attention logit 超过 4000 时出现，噪声数据的在 1800 左右，而且参数范数更小。

      追问：能不能在 loss 变坏之前发现？2026 年的 2606.28116（8 位作者，只看了摘要）提出按机制设计监控，找到故障持续写入的内部状态，在和那个模块的计算对齐的表示上做监控。摘要说，FlashAttention 有偏的反向误差会在权重更新里累积成持续的低维结构（谱集中），MoE router 则用逐 token 的路由行为刻画；两个监控都在全局指标变差之前、只对各自的模块有反应。
  - id: stability-code
    type: 手撕
    q: 用 PyTorch 写 z-loss 和它的解析梯度、BF16 在 $x$ 处相邻两个数的间距，以及一个发现 loss spike 就回到最近的 checkpoint、跳过一段 batch 的训练循环。
    a: |
      - **log Z。** 先减掉每行的最大值再取 exp，否则 float32 的 exp 在 logit 大于 88.7 左右时溢出成 inf。交叉熵也从这个 $\log Z$ 算，不要先算 softmax 再取对数。
      - **梯度。** `z_loss_grad` 返回 $2c_z\log Z\cdot\mathrm{softmax}(z)$ 除以 batch 大小。测试和 autograd 对照，并检查每行各分量之和是 $2c_z\log Z$ 除以 batch 大小、交叉熵的梯度每行加起来是 0。
      - **BF16 的间距。** `torch.frexp` 把 $x$ 写成 $m\cdot 2^k$，$0.5 \le |m| < 1$，所以 $e = k - 1$，间距是 $2^{e-7} = 2^{k-8}$。测试拿 `torch.bfloat16` 核对，比 $x$ 大不到半个间距的数存成 BF16 以后舍回 $x$，超过半个间距的进到下一个数。
      - **SpikeGuard。** loss 超过它的指数移动平均的 ratio 倍就算 spike，spike 那一步不进平均。和上一步的 loss 比会误报，上一步碰巧很低时，正常的一步也像 spike。
      - **回滚。** 每 `ckpt_every` 次更新存一个 checkpoint（参数和读到第几个 batch）。发现 spike 时回到最近的 checkpoint，从它读到的位置起跳过 `skip` 个 batch，盖住 checkpoint 和 spike 之间读过的 batch。测试里第 41 到 43 个 batch 是坏数据，第 41 次更新前发现 spike，回到第 40 次更新时的 checkpoint，跳过第 40 到 44 个 batch；之后的参数和直接在去掉这 5 个 batch 的数据上训练完全一样。skip 太小会再碰上坏数据，回滚次数超过上限就报错。
related: [qk-norm, moe-load-balancing, scaling-laws]
papers:
  - { title: "A Study of BFLOAT16 for Deep Learning Training", arxiv: "1905.12322", year: 2019 }
  - { title: "ST-MoE: Designing Stable and Transferable Sparse Expert Models", arxiv: "2202.08906", year: 2022 }
  - { title: "PaLM: Scaling Language Modeling with Pathways", arxiv: "2204.02311", year: 2022 }
  - { title: "A Theory on Adam Instability in Large-Scale Machine Learning", arxiv: "2304.09871", year: 2023 }
  - { title: "Small-scale proxies for large-scale Transformer training instabilities", arxiv: "2309.14322", year: 2023 }
  - { title: "Spike No More: Stabilizing the Pre-training of Large Language Models", arxiv: "2312.16903", year: 2023 }
  - { title: "Chameleon: Mixed-Modal Early-Fusion Foundation Models", arxiv: "2405.09818", year: 2024 }
  - { title: "Gemma 2: Improving Open Language Models at a Practical Size", arxiv: "2408.00118", year: 2024 }
  - { title: "2 OLMo 2 Furious", arxiv: "2501.00656", year: 2025 }
  - { title: "AdaGC: Enhancing LLM Pretraining Stability via Adaptive Gradient Clipping", arxiv: "2502.11034", year: 2025 }
  - { title: "Adaptive Preconditioners Trigger Loss Spikes in Adam", arxiv: "2506.04805", year: 2025 }
  - { title: "Output Embedding Centering for Stable LLM Pretraining", arxiv: "2601.02031", year: 2026 }
  - { title: "MSign: An Optimizer Preventing Training Instability in Large Language Models via Stable Rank Restoration", arxiv: "2602.01734", year: 2026 }
  - { title: "An Empirical Study on Noisy Data and LLM Pretraining Loss Divergence", arxiv: "2602.02400", year: 2026 }
  - { title: "Mechanism-Aligned Observability for Training Instability of Large Language Models", arxiv: "2606.28116", year: 2026 }
  - { title: "Z-Loss Backward Geometry in Dense Output Heads and Sparse Routers", arxiv: "2609.16179", year: 2026 }
  - { title: "The Role of Quantization in Loss Spikes", arxiv: "2610.38277", year: 2026 }
reviewed: false
updated: 2026-12-19
---

import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import ZLossExplorer from '@/components/viz/ZLossExplorer';

## 直觉

预训练动辄跑几周、用几千张卡，loss 突然跳高（spike）一次，就可能要回滚、重跑一段。成因不止一种：attention 里的 logit 越来越大（见「QK-norm 与 attention logit 增长」那一页），输出层的 logit 整体漂走，Adam 的二阶矩估计跟不上梯度，数据里有噪声，嵌入和子层的尺度不合适。和「Scaling law：Kaplan、Chinchilla 与怎样拟合」那一页一样，这些都是一次大训练开跑前要想好的事。

输出层最容易讲清楚。交叉熵只看 logit 之间的差，所有 logit 加同一个数时它不变，这个方向上没有任何力把 logit 拉回来。

<mark>z-loss 加一项 $c_z\log^2 Z$，在所有 logit 一起平移的方向上补上回复力，把 $\log Z$ 拉回 0。logit 离 0 越远，BF16 能分辨的间距越大，舍入误差也越大。</mark>

router 上的 z-loss 见「MoE 负载均衡：辅助损失、z-loss 与 aux-loss-free」那一页。norm 放在哪里见「norm 的位置：Post-LN、Pre-LN、Sandwich、Peri-LN」那一页，嵌入的设计见「Weight Tying 与 Embedding 设计」那一页。

## 图示

<ZLossExplorer client:visible />

玩具词表有 16 个 token，$z$ 是一组固定的 logit，图里画的是 $z' = s z + c$，正确的 token 是 $z$ 最大的那个。上面的数轴上，16 条短竖线是 16 个 $z'$（主色是正确的 token），警示色的竖线是 $\log Z$。拖动 $c$，竖线和 $\log Z$ 一起平移，交叉熵不变；拖动 $s$，softmax 变尖或变平，交叉熵和 $\log Z$ 都跟着变。下面两行条形是对每个 logit 的梯度：上一行是交叉熵的 $p - y$，加起来是 0；下一行是 z-loss 的 $2c_z\log Z\cdot p$，每个分量都和 $\log Z$ 同号，按本行最大的条形缩放。条形朝上表示梯度下降会把那个 logit 往下压。最后一行读数是最大的 $|z'|$ 和 BF16 在那里相邻两个数的间距。电脑上把鼠标移到 $\log Z$ 的竖线、一行条形或一行读数上（手机上点一下），对应的元素和「手撕」里算它的那一行一起高亮。

示意：logit 是编的，$c_z$ 的初值 $10^{-4}$ 是 PaLM 的取值。

## 推导

**记号。** 输出层的 logit 是 $z_1, \dots, z_V$，$V$ 是词表大小，$y$ 是正确的 token。$Z = \sum_j e^{z_j}$，$p = \mathrm{softmax}(z)$，$p_j = e^{z_j}/Z$。$c_z$ 是 z-loss 的系数，$\eta$ 是学习率。

**交叉熵只看差。**

$$
\begin{aligned}
\mathcal L_{\text{CE}} &= \log Z - z_y \\
\frac{\partial\mathcal L_{\text{CE}}}{\partial z_j} &= p_j - [j = y]
\end{aligned}
$$

各分量之和是 0。所有 logit 加 $c$ 时 $\log Z$ 变成 $\log Z + c$，$z_y$ 也加 $c$，交叉熵不变。

**z-loss。**

$$
\begin{aligned}
\mathcal L_z &= c_z\log^2 Z \\
\frac{\partial\mathcal L_z}{\partial z_j} &= 2c_z\log Z\cdot p_j
\end{aligned}
$$

各分量之和是 $2c_z\log Z$。沿 $(1, \dots, 1)$ 方向的导数等于各分量之和，所以平移方向上只有 z-loss 的梯度，它让梯度下降把 $\log Z$ 往 0 推。

**数值。** BF16 有 1 位符号、8 位指数、7 位尾数，范围和 FP32 一样；FP16 是 1、5、10 位（1905.12322 的表 1）。$|x|$ 在 $[2^e, 2^{e+1})$ 里时，BF16 相邻两个数差 $2^{e-7}$，FP16 差 $2^{e-10}$，FP32 差 $2^{e-23}$。logit 是 3 时 BF16 的间距是 $2^{-6} \approx 0.016$，是 40 时是 0.25。交叉熵是 $\log Z$ 和 $z_y$ 两个数的差，两者都在 40 附近、又都存成 BF16 时，各自的舍入误差就到了 0.1 的量级，比训练中每一步交叉熵的变化大得多。Chameleon（2405.09818）§2.3 说，他们的发散出现在超出 BF16 的有效表示范围以后。

**Adam 与 $2/\eta$。** 在一个二次的 loss 上用学习率 $\eta$ 做梯度下降，曲率大于 $2/\eta$ 的方向每一步都会越过最低点、越走越远。Adam 相当于用 $1/(\sqrt{\hat v_t} + \epsilon)$ 给每个坐标换了学习率，Bai 等（2506.04805）看的是预条件以后的 Hessian，$v_t$ 衰减时它的最大特征值变大，超过 $2/\eta$ 就可能 spike。

<Callout type="warn">
PaLM 的 z-loss 系数 $10^{-4}$、OLMo 2 和 Chameleon 用的值，都是各自配方里的取值，不能直接搬：OLMo 2 v3 的正文写 $10^{-4}$、表 1 写 $10^{-5}$，前后不一致。z-loss 只管输出层，attention 里的 logit 增长要靠 QK-norm 一类的办法。
</Callout>

## 手撕

CPU 上的 PyTorch：`log_z` 先减最大值再求 $\log\sum_j e^{z_j}$，`cross_entropy` 和 `z_loss` 都从它算，`z_loss_grad` 是解析梯度，`bf16_spacing` 用 `torch.frexp` 求 BF16 的间距，`SpikeGuard` 拿 loss 和它的指数移动平均比，`train_with_rollback` 在一个只有一个参数的玩具模型上演示回到 checkpoint、跳过 batch。图里的读数 `figure_readouts` 也在 `training_stability.py` 里，下面的代码没有列出。测试核对解析梯度和 autograd 一致、平移时交叉熵不变、z-loss 的变化和 $(\log Z + c)^2$ 一致、BF16 的间距和 `torch.bfloat16` 的舍入一致，以及在一串人为放进坏数据的 batch 上，回滚在正确的一步触发、跳过正确的 batch、恢复后和去掉这些 batch 直接训练完全一样。

<AnnotatedCode src="pretraining/training_stability.py" region="main" />
```

数字的出处都写在句子里：PaLM 用 v5 的 §5 和 §5.1；Chameleon 用 §2.3；Wortsman 等用 v2 的 §1、§2.2、§3.1.2、§3.3、§3.4；OLMo 2 用 v3 的 §3、§3.2、§3.3.3、§3.4.1 和表 1（z-loss 的系数正文和表 1 不一样，两个都写）；Molybog 等用 §6、§7.1、§9；Bai 等用 v2 的 §6.2；Gemma 2 用 §2；Stollenwerk 等用 v3（$\mu$-loss 的实验 v2 起才有，写明）；Zhang 等（2602.02400）用 §4.3。只读了摘要的 AdaGC、MSign 每句都写「摘要说」。2026 年 6 月以后的三篇（2606.28116、2609.16179、2610.38277）只出现在「追问」的答案里。图注写明「示意」。正文写「指数移动平均」「学习率」，不用缩写。

- [ ] **Step 9: 三页的指针和 README**

qk-norm 是已审页面（`reviewed: true`），只加这一句和一个 `related`，`reviewed`、`updated` 不改。moe-load-balancing 加一句和一个 `related`；scaling-laws 的 `related` 加本页，它的 spec 跟着改。

`src/content/topics/transformer/qk-norm.mdx`，`qk-norm-placement` 答案末尾的追问（已审的页面，只加这一句，不改 `reviewed` 和 `updated`）：

原文：

```markdown
z-loss 惩罚输出层 softmax 的 $\log Z$，防止输出 logit 漂移。
```

改成：

```markdown
z-loss 惩罚输出层 softmax 的 $\log Z$，防止输出 logit 漂移。推导和其他来源的 loss spike 见「训练稳定性：loss spike、z-loss 与输出 logit 发散」那一页。
```

`src/content/topics/transformer/qk-norm.mdx`，`related` 加 `training-stability`（4 → 5）：

原文：

```yaml
related: [attention-basics, gated-attention, attention-variants, norm-placement]
```

改成：

```yaml
related: [attention-basics, gated-attention, attention-variants, norm-placement, training-stability]
```

`src/content/topics/architectures/moe-load-balancing.mdx`，router z-loss 那道题的追问末尾：

原文：

```markdown
输出层上的那一项管的是预训练里输出 softmax 的数值稳定。
```

改成：

```markdown
输出层上的那一项管的是预训练里输出 softmax 的数值稳定，见「训练稳定性：loss spike、z-loss 与输出 logit 发散」那一页。
```

`src/content/topics/architectures/moe-load-balancing.mdx`，`related` 加 `training-stability`（3 → 4）：

原文：

```yaml
related: [moe-basics, moe-fine-grained-shared, moe-inference]
```

改成：

```yaml
related: [moe-basics, moe-fine-grained-shared, moe-inference, training-stability]
```

`src/content/topics/pretraining/scaling-laws.mdx`，`related` 加 `training-stability`：

原文：

```yaml
related: [params-flops, inference-aware-scaling, moe-fine-grained-shared]
```

改成：

```yaml
related: [params-flops, inference-aware-scaling, training-stability, moe-fine-grained-shared]
```

`tests/e2e/scaling-laws.spec.ts`，本页 `related` 多了一项：

原文：

```ts
  expect(related.sort()).toEqual(['inference-aware-scaling', 'moe-fine-grained-shared', 'params-flops']);
```

改成：

```ts
  expect(related.sort()).toEqual(['inference-aware-scaling', 'moe-fine-grained-shared', 'params-flops', 'training-stability']);
```

`README.md`，「联动高亮」一条里各页用到的 key，接在 inference-aware-scaling 后面：

原文：

```markdown
`optimal_with_inference` 里算导数的一行）；
```

改成：

```markdown
`optimal_with_inference` 里算导数的一行）；training-stability 的 `lse`、`ce`、`zloss`、`grad`、`bf16`（log Z 的竖线和读数，交叉熵那一行条形和读数，z-loss 的读数，z-loss 那一行条形和各分量之和的读数，BF16 间距的读数，各对 `training_stability.py` 里 `log_z`、`cross_entropy`、`z_loss`、`z_loss_grad`、`bf16_spacing` 的 return）；
```

`README.md`，「手撕代码」一节的解法清单，接在 `pretraining/inference_aware_scaling.py` 后面：

原文：

```markdown
用 Sardana 等的系数复现他们的三个例子，以及本页图里的读数）、
```

改成：

```markdown
用 Sardana 等的系数复现他们的三个例子，以及本页图里的读数）、`pretraining/training_stability.py`（CPU 上的 PyTorch：先减最大值的 log Z、交叉熵、z-loss c_z·(log Z)² 和它的解析梯度、用 `torch.frexp` 求 BF16 相邻两个数的间距、拿 loss 和它的指数移动平均比的 `SpikeGuard`，以及在一个参数的玩具模型上发现 spike 就回到最近的 checkpoint、跳过一段 batch 的训练循环。测试核对 float32 的 logit 到 100 时不溢出、解析梯度和 autograd 一致、每行梯度之和、平移时交叉熵不变、BF16 的间距和 `torch.bfloat16` 的舍入一致、`SpikeGuard` 不因为上一步碰巧很低而误报、回滚以后和去掉跳过的 batch 直接训练完全一样，以及本页图里的读数）、
```

- [ ] **Step 10: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/training-stability.spec.ts tests/e2e/scaling-laws.spec.ts`
Expected：`102 page(s) built`；`24 passed`。

E2E 也要抓得住典型的错误。每次只做一处修改，`npm run build` 后跑 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/training-stability.spec.ts`，看到失败后恢复（先 `cp` 到 `.superpowers/sdd/11a-logs/`，看完 `cp` 回来，再 `cmp`）；最后一条改完恢复以后再 `npm run build` 一次：

- `<ZLossPlot c={ZL_SHIFTS[c]} s={ZL_SCALES[s]} cz={ZL_CZ[cz]} />` 改成 `<ZLossPlot c={ZL_SHIFTS[Math.min(s, 10)]} s={ZL_SCALES[Math.min(c, 5)]} cz={ZL_CZ[cz]} />`（`src/components/viz/ZLossExplorer.tsx`，c 和 s 两个滑块接反了）：`4 failed`
- `label: 'c_z（z-loss 的系数）'` 改成 `label: 'c_z（系数）'`（`src/components/viz/ZLossExplorer.tsx`，滑块的名字变了）：`2 failed`
- ` / n  # @hl:grad` 改成 ` / n`（`solutions/pretraining/training_stability.py`，z-loss 的梯度那一行没挂 key）：`4 failed`
- `.zlx__lz { fill: var(--warn); }` 改成 `.zlx__lz { fill: var(--accent); }`（`src/styles/viz.css`，log Z 的竖线和正确的 token 同色）：`2 failed`
- `<p className="zlx__row" data-hl="zloss">` 改成 `<p className="zlx__row" data-hl="grad">`（`src/components/viz/ZLossExplorer.tsx`，z-loss 的读数挂错了 key）：`2 failed`
- `推导和其他来源的 loss spike 见「训练稳定性：loss spike、z-loss 与输出 logit 发散」那一页。` 改成 ``（`src/content/topics/transformer/qk-norm.mdx`，qk-norm 没有指过来）：`2 failed`
- `数值稳定，见「训练稳定性：loss spike、z-loss 与输出 logit 发散」那一页。` 改成 `数值稳定。`（`src/content/topics/architectures/moe-load-balancing.mdx`，moe-load-balancing 没有指过来）：`2 failed`

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  122 passed (122)`、`Tests  1077 passed (1077)`（和 Task 5 一样）；pytest `932 passed`；`102 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（在仓库根目录跑；没有这个 venv 就跳过）
Expected：`932 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test`
Expected：0 failed，`1421 passed`、`11 skipped`（本页的 spec 6 × 2 个，`samples.spec.ts` 多 2 个）。跑完 `lsof -nP -iTCP:4397 -sTCP:LISTEN` 没有输出。

Run: `command grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 142、对比 85、计算 76、开放 88、手撕 69，共 460 题。首页「预训练」的卡片是「3 个知识点 · 17 题」，「手撕代码」是「80 个知识点 · 74 题」。

Run: `command grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少" src/content/topics/pretraining solutions/pretraining`
Expected：没有输出。两页加的句子也查：`git diff -U0 -- src/content | command grep '^+' | command grep -E "缩小|少.*倍|下一题|窗口内|带作者|不独立|浅色|计划作者|计划正文|越深|越浅|最深|黑框|区域|qquad|至少"` 没有输出。

本页按 id 引用的论文都在 `papers` 里、`papers` 按 id 排好序，2026 年 6 月以后的 id 只出现在答案里；每句话最多一个全角冒号（新页面查整个文件，改过的已有页面只查这次加的行）：

```bash
f=src/content/topics/pretraining/training-stability.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
python3 -c 'import re,sys; s=sys.stdin.read(); s=re.sub(r"\$\$[\s\S]*?\$\$"," ",s); s=re.sub(r"\$[^$\n]*\$","X",s); s=re.sub(r"`[^`\n]*`","C",s); [print(t.strip()[:120]) for l in s.split("\n") for t in re.split(r"(?<=[。！？])",l) if t.count("：")>1]' < "$f"
git diff -U0 -- src/content | command grep '^+[^+]' | python3 -c 'import re,sys; s=sys.stdin.read(); s=re.sub(r"\$\$[\s\S]*?\$\$"," ",s); s=re.sub(r"\$[^$\n]*\$","X",s); s=re.sub(r"`[^`\n]*`","C",s); [print(t.strip()[:120]) for l in s.split("\n") for t in re.split(r"(?<=[。！？])",l) if t.count("：")>1]'
```

Expected：`training-stability.mdx [] [] True`、`[]`，后两条没有输出。

已审页面只改了允许改的地方（`main` 是本计划开始前的提交，所以这里也算上 Task 2 对 params-flops 的改动）：

```bash
git diff -U0 main -- src/content/topics/transformer | command grep -c '^[-+][^-+]'
git diff main -- src/content/topics/transformer | command grep -E '^[-+](reviewed|updated):'
git diff --stat main -- src/content/topics/transformer
```

Expected：第一条打印 `8`（params-flops 和 qk-norm 各是一行答案和 `related` 各删一行、加一行），第二条没有输出，第三条只列 `params-flops.mdx` 和 `qk-norm.mdx` 两个文件。

- [ ] **Step 12: 量表格、公式和代码块**

起预览：`npx astro preview --port 4397 --host 127.0.0.1`（后台跑，记下 PID）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4397/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs pretraining/training-stability/ transformer/qk-norm/ architectures/moe-load-balancing/ pretraining/scaling-laws/; done`
Expected：两种配色一样。新页 `tables=[] displays=3 cut=0 minDisplaySlack=534 pageOverflow=0`，390 下 `scrollingDisplays=0`。改过的三页：qk-norm `displays=3 minDisplaySlack=305`，moe-load-balancing `displays=6 minDisplaySlack=500`，scaling-laws `displays=5 minDisplaySlack=452`，都是 `cut=0 pageOverflow=0`。390 下 qk-norm `scrollingDisplays=1`（改之前就是这样，本任务只加了一句文字），另外两页 `scrollingDisplays=0`。

Run: `ORIGIN=http://127.0.0.1:4397/ node .superpowers/sdd/tools/pre-scroll.mjs pretraining/training-stability/ transformer/qk-norm/ architectures/moe-load-balancing/ pretraining/scaling-laws/`
Expected：1280 下新页、qk-norm、scaling-laws 都是 `scrollingPre=[] scrollingAc=[]`；moe-load-balancing `scrollingAc=[{"i":0,"over":13}]`（改之前就是这样）。390 下新页 `scrollingAc=[{"i":0,"over":330}]`（手撕代码在自己的框里横向滚动）。

Run: `node .superpowers/sdd/11a-logs/slack390.mjs pretraining/training-stability/ architectures/moe-load-balancing/`（390、展开全部答案，量每个公式右边还剩多少）
Expected：`displays=3 min390=124`、`displays=6 min390=90`，没有 `LOW` 行（「推导」里交叉熵和 z-loss 的公式各写成 `aligned` 两行，损失一行、梯度一行；写成一行时最紧的只剩 8px）。qk-norm 不在这里量（390 下一个公式改之前就横向滚动）。

量完按 PID 停掉预览，`lsof -nP -iTCP:4397 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 人工看一遍**

1280 和 390、亮色和暗色各看一遍，再悬停：数轴上 16 条灰色短竖线，正确的 token 是主色、更粗；log Z 是警示色的窄条。下面两行条形，交叉熵那一行正确的 token 朝下、别的朝上，z-loss 那一行是警示色。拖 $c$，竖线和 log Z 一起平移，交叉熵的读数不变，z-loss 的读数跟着变；把 $c_z$ 拖到 0，z-loss 那一行变平；拖 $s$，竖线散开或收拢，最大的 $|z'|$ 和 BF16 的间距跟着变。悬停 log Z 的窄条，它的读数和 `log_z` 的 return 一起亮；悬停代码里 `z_loss_grad` 的 return，z-loss 那一行条形和各分量之和那一行一起亮。手机上图按宽度缩放，页面不横向滚动。首页「预训练」的卡片是「3 个知识点 · 17 题」，模块页按 order 列出三页；qk-norm、moe-load-balancing 各有一句指向本页，三页的 `related` 里有本页。

- [ ] **Step 14: 提交**

```bash
git add solutions/pretraining/training_stability.py solutions/pretraining/test_training_stability.py src/content/topics/pretraining/training-stability.mdx tests/e2e/training-stability.spec.ts src/content/topics/transformer/qk-norm.mdx src/content/topics/architectures/moe-load-balancing.mdx src/content/topics/pretraining/scaling-laws.mdx tests/e2e/scaling-laws.spec.ts README.md
git commit -m "feat: training-stability topic, the third page of the pretraining module, with the sources of loss spikes (attention logit growth, output logit divergence, Adam's second moment, data, the scale of embeddings and sublayers), z-loss c_z·log²Z (PaLM v5 §5 at 10⁻⁴, Chameleon §2.3 at 10⁻⁵) and its gradient 2c_z·log Z·softmax, whose components sum to 2c_z·log Z while the cross-entropy's sum to 0, so only z-loss pulls a common shift of the logits back, BF16's 8 exponent and 7 mantissa bits with the spacing 2^(e−7), soft-capping and the output norm, Adam (Molybog et al., Bai et al. v2), and handling spikes as PaLM did (about 20 spikes, a restart about 100 steps earlier, skipping about 200–500 batches, v5 §5.1) and OLMo 2's changes (v3 §3), and in CPU PyTorch log Z after subtracting the largest logit, the cross-entropy, the z-loss and its gradient, checked against autograd, the BF16 spacing, checked against rounding to BF16, and SpikeGuard, a running average of the loss that excludes a spike from the average, with rollback to the latest checkpoint and skipping a given number of batches from the position saved with it, tested on both Pythons, and E2E; qk-norm and moe-load-balancing point here and list it as related both ways, and scaling-laws lists it as related"
```

---

## 依赖已有页面的原文

下面 12 条原文在 11a 开始以前就在仓库里（`09c4035`），一共用了 14 次：
- 1 条是前几批的计划写的 README 共享位置：图组件清单（`MlpBackpropStepper` 那一条，Task 1、3、5 各用 1 次）。
- 2 条是 10c 写的 README 条目的末尾：联动 key 清单里 rl-frameworks 那一段的末尾、「现有的解法」里 `rl-gym/rl_frameworks.py` 那一条的末尾（Task 2 各用 1 次；Task 4、6 接在本计划前一个任务写的条目后面，那是本计划写的原文）。
- 9 条在 5 个已有页面上：params-flops 的一句和 `related`（Task 2，第 1 批，已审）、moe-fine-grained-shared 的一句和 `related`（Task 2，第 4 批）、rl-scaling 的一句（Task 2，第 2 批）、qk-norm 的一句和 `related`（Task 6，第 1 批，已审）、moe-load-balancing 的一句和 `related`（Task 6，第 4 批）。这些页面上只锚 `related` 的一行和短句，不锚整段。已有的 spec 一个都不改。

**其中 2 条是 10c 写的**（10c 以前的 `5977577` 上没有）：README 的两条。10c 的条目在批次审核里还可能再改，**执行前要复核这 2 条**（下面的第 7、8 条）。

规划时在 `09c4035` 上逐条确认过，每条都恰好出现一次（`git archive 09c4035` 解出来的一份干净的树上跑下面的命令，12 行都打印 `1`）。同一条原文用了几次的（README 的图组件清单），每次都插在原文前面，插入以后原文还是恰好一次、位置不变，后面的任务照样对得上。

分支在 11a 开始前还可能有只改措辞的提交。开始前在本分支上跑一遍，每行都应该打印 `1`：

```bash
command grep -cF '  - `MlpBackpropStepper`（' README.md
command grep -cF '和论文写的 $3.8\times10^{25}$ FLOPs 对得上。' src/content/topics/transformer/params-flops.mdx
python3 -c 'print(open("src/content/topics/transformer/params-flops.mdx", encoding="utf-8").read().count("related: [glu-ffn, weight-tying, attention-variants, attention-basics]\n"))'
command grep -cF '（2402.07871 用总参数和激活参数之比，2501.12370 用不激活的参数占的比例）。' src/content/topics/architectures/moe-fine-grained-shared.mdx
python3 -c 'print(open("src/content/topics/architectures/moe-fine-grained-shared.mdx", encoding="utf-8").read().count("related: [moe-basics, moe-load-balancing]\n"))'
command grep -cF '算力继续加，成绩还能涨多少，哪个 recipe 更值得放大？' src/content/topics/alignment-rl/rl-scaling.mdx
command grep -cF '各对 `rl_frameworks.py` 里共置一步的时间、分离时取两边较慢的一行和同步字节数的 return）；' README.md
command grep -cF '以及临界比例两侧谁大）、' README.md
command grep -cF 'z-loss 惩罚输出层 softmax 的 $\log Z$，防止输出 logit 漂移。' src/content/topics/transformer/qk-norm.mdx
command grep -cxF 'related: [attention-basics, gated-attention, attention-variants, norm-placement]' src/content/topics/transformer/qk-norm.mdx
command grep -cF '输出层上的那一项管的是预训练里输出 softmax 的数值稳定。' src/content/topics/architectures/moe-load-balancing.mdx
command grep -cxF 'related: [moe-basics, moe-fine-grained-shared, moe-inference]' src/content/topics/architectures/moe-load-balancing.mdx
```

有一条打印 `0`（或大于 `1`）时，按下面对应的一条处理：意思不变、位置不变，只把原文换成文件里现在的写法；改了什么记进「11a 决定」。

1. **README 图组件清单的 `  - \`MlpBackpropStepper\`（`**（Task 1、3、5）：三条新的组件说明都加在 `MlpBackpropStepper` 那一条前面（清单里最后一个图组件，10c 加的 `RlFwPanel` 那一条后面），按 Task 1、3、5 的顺序。对不上时，加在清单最后一条图组件的前面。
2. **params-flops 的「和论文写的 $3.8\times10^{25}$ FLOPs 对得上。」**（Task 2，第 1 批，已审）：`params-flops-chinchilla` 答案「现在的模型为什么远超 20」一段的最后一句，两句指针接在后面。这一句被改写时，加在这道题的答案的最后。
3. **params-flops 的 `related: [glu-ffn, weight-tying, attention-variants, attention-basics]` 和它后面的换行**（Task 2）：在列表最后加 `scaling-laws`（加完是 5 个）。改成了多行写法时，在最后一项后面加。
4. **moe-fine-grained-shared 的「（2402.07871 用总参数和激活参数之比，2501.12370 用不激活的参数占的比例）。」**（Task 2，第 4 批）：`moe-fg-sparsity` 答案第一段（先分清两个旋钮）的最后一句，新的一句接在后面。这一段被改写时，加在这一段的最后。
5. **moe-fine-grained-shared 的 `related: [moe-basics, moe-load-balancing]` 和它后面的换行**（Task 2）：在列表最后加 `scaling-laws`（加完是 3 个）。
6. **rl-scaling 的「算力继续加，成绩还能涨多少，哪个 recipe 更值得放大？」**（Task 2，第 2 批）：「直觉」第一段的最后一句，新的一句接在后面。这一句被改写时，加在「直觉」第一段的最后。`related` 不改（已经 6 个）。
7. **README 联动 key 清单的「各对 `rl_frameworks.py` 里共置一步的时间、分离时取两边较慢的一行和同步字节数的 return）；」**（Task 2，10c 写的）：rl-frameworks 那一段的末尾，scaling-laws 的一段接在后面（Task 4、6 再依次接在前一段后面）。对不上时，加在清单里最后一个 rl-gym 页面的那一段后面、mlp-backprop 那一段前面。
8. **README「现有的解法」的「以及临界比例两侧谁大）、」**（Task 2，10c 写的）：`rl-gym/rl_frameworks.py` 那一条的末尾，`pretraining/scaling_laws.py` 接在后面（Task 4、6 再依次接）。对不上时，加在最后一个 `rl-gym/` 解法的后面、`coding/mlp_backprop.py` 前面。
9. **qk-norm 的「z-loss 惩罚输出层 softmax 的 $\log Z$，防止输出 logit 漂移。」**（Task 6，第 1 批，已审）：`qk-norm-placement` 答案末尾那段追问的最后一句，新的一句接在后面。这一句被改写时，加在这段追问的最后；一句只引一个带冒号的标题。
10. **qk-norm 的 `related: [attention-basics, gated-attention, attention-variants, norm-placement]`**（Task 6）：在列表最后加 `training-stability`（加完是 5 个）。
11. **moe-load-balancing 的「输出层上的那一项管的是预训练里输出 softmax 的数值稳定。」**（Task 6，第 4 批）：router z-loss 那道题末尾那段追问的最后一句，句号换成逗号，接上指向本页的半句。这一句被改写时，在这段追问的最后单独加一句「输出层上的 z-loss 见「训练稳定性：loss spike、z-loss 与输出 logit 发散」那一页。」（`training-stability.spec.ts` 最后一条测试只查页面里有这个标题，不用改）。
12. **moe-load-balancing 的 `related: [moe-basics, moe-fine-grained-shared, moe-inference]`**（Task 6）：在列表最后加 `training-stability`（加完是 4 个）。

另外 9 处原文是本计划写的，照抄前面的任务就一定对得上：Task 4 改 scaling-laws「直觉」最后一段的一句和 `related`、`scaling-laws.spec.ts` 的 `related` 断言（都是 Task 2 写的）、README 联动 key 和现有的解法各一处（Task 2 写的 scaling-laws 条目的末尾）；Task 6 改 scaling-laws 的 `related` 和 `scaling-laws.spec.ts` 的断言（Task 4 改过的两行）、README 两处（Task 4 写的 inference-aware-scaling 条目的末尾）。

## 已知的取舍

- **6 个任务。** 三页都有 Explorable，每页前面一个图的任务（Design decision 2）。图的任务只加单元测试，E2E 的总数不变；页面任务各加 12 个 E2E（6 条 × 两个 project）和 `samples.spec.ts` 的 2 个。
- **params-flops 的指针是两句**（Design decision 12）。D161 说已审页面只加一句指针；两个标题各带一个冒号，连成一句就违反一句一个冒号，所以拆成两句、放在同一处。不同意的话删掉第二句（指向 inference-aware-scaling 的那句），同时把 `tests/e2e/inference-aware-scaling.spec.ts` 最后一条测试里的 `'transformer/params-flops/'` 从页面列表里删掉，Task 2 的数字不变、Task 4 的 E2E 个数不变。
- **inference-aware-scaling 的可选手撕写了，没有手撕题**（Design decision 11）。首页「手撕代码」因此是 80 个知识点、74 题；不同意的话删掉 `inference_aware_scaling.py` 和它的测试、本页的「手撕」一节和代码一侧的 `@hl`，图照样联动。
- **对比题：** `scalelaw-kaplan-chinchilla`、`overtrain-loss-vs-task`、`stability-compare` 是 Explorable 页的文字对比题（Design decision 1），题干都以「对照本页「图示」一节，」开头，答案里各有一条「在图上看」；退路是改成概念题。
- **`related` 没加的：** rl-scaling（已经 6 个，只加一句纯文字的指针）；inference-aware-scaling 只和 scaling-laws 互为 `related`（params-flops 的第二句指向它，但 D161 只允许已审页面加一个 `related`）；norm-placement、weight-tying 是已审页面，只在 training-stability 的正文里以标题提到。
- **数字有两个说法的都写了出处：** OLMo 2 v3 的 z-loss 系数正文写 $10^{-4}$、表 1 写 $10^{-5}$，页面两个都写；Chinchilla 三种方法的指数 0.50、0.49、0.46 和附录 D.2 取整后的系数算出的 0.45、Besiroglu 等 v2 不取整的 0.4565 分开写。
- **Gadre 等的记号改了名**（Design decision 15）：原文的 $\eta$ 在本模块是学习率，所以他们的指数写成 $\alpha/2$，系数写成 $A'$、$B'$，页面上说明了和原文的对应。
- **只看了摘要的说法照摘要写：** 2026 年 6 月以后的 9 篇都写了作者数、只读了摘要（Design decision 10、14）；2026 年 6 月以前只读了摘要的几篇每句写「摘要说」。
- **图里的数是示意。** 三个玩具的系数和 logit 都是编的（Design decision 5），读数是精确算的；论文的系数只在正文和答案里。
- **原来就滚动的公式和代码不在本计划修：** 390 上 params-flops 的 2 个公式、qk-norm 的 1 个公式；1280 上 params-flops 的答案代码块（127px）和 AnnotatedCode（100px）、moe-fine-grained-shared 的 AnnotatedCode（260px）、moe-load-balancing 的 AnnotatedCode（13px）。旧页的这类滚动在 D62 的全站清单里，D89 定了被改的页面上原来就有的滚动不算新计划的问题。本计划只改这几页的文字和 `related`，改之前和改之后量出来一样。

## Self-review

- **brief 的覆盖：** 三页、17 题、order 1–3、id 前缀和解法文件名照前沿文件 D 节；三张图都精确算、标「示意」；scaling-laws（NumPy）、training-stability（CPU 上的 PyTorch）的手撕必做都写了，inference-aware-scaling 的可选手撕写了、没有手撕题；E7 的缩写清单在 Design decision 8，每个页面任务的完整检查里有核对的命令；前沿文件 D 节列的指向都在（params-flops 两句、moe-fine-grained-shared、rl-scaling、qk-norm、moe-load-balancing 各一句，除 rl-scaling 以外都互为 `related`）；已审的 params-flops、qk-norm 只加一处指针和一个 `related`，`reviewed`、`updated` 不改，transformer 的另外 9 页不碰（Task 2、Task 6 的完整检查用 `git diff` 查）；新页 `reviewed: false`、`updated: 2026-12-19`；模块页和首页卡片在 Task 2、4、6 查。
- **记号和措辞：** 本模块的记号在 scaling-laws 的「推导」第一段定下，另两页照用（Design decision 15）；$N$ 每次说清是总参数还是非嵌入参数，Kaplan 和 Chinchilla 的差别归给各自的论文，过训练写明相对哪个最优、在什么推理假设下，z-loss 写明作用在哪组 logit 上（Design decision 6）；2026 年 6 月以后的论文只在追问里（Design decision 10）；三道对比题都以「对照本页「图示」一节，」开头、答案里有「在图上看」（Design decision 1）。
- **变异检查：** Task 1–6 各有一张清单（单元测试或 pytest 27、13、32、13、24、15 条，Task 2、4、6 另有 E2E 的 6、7、7 条），每条写了改哪一行、应该看到几个失败；brief 点名的都在：指数或 $G$ 写反、$6ND$ 写成 $2ND$ 或 $ND$、取网格上的最低点、抛物线拟合在 $N$ 上、在线性空间里拟合或丢了 $E$；推理按 $6N$ 算、丢了训练那一项；z-loss 不平方、梯度丢了 2 或 softmax，log-sum-exp 不减最大值、交叉熵用没减最大值的指数算，FP16 的 10 位尾数、指数差 1；spike 检测和上一步比、回到错的 checkpoint、不跳过 batch；图里每一行、每条曲线、每个读数的对调和滑块标签的改动。每个守卫都有测试跑到，阈值两边各一个点。所有清单都在重放树的六个提交上逐条重跑过（单元测试和 pytest 在各自任务的提交上，E2E 在 Task 2、4、6 的提交上构建以后跑），失败的个数和清单一致。
- **没有占位：** 每一步的代码、命令和预期输出都写全了；三个页面的 MDX、三个解法和测试、三个组件、两个库文件和单元测试、三个 spec 都是演练树上提交过的文件原样贴进来的。
- **名字一致：** Task 1、3、5 的 Interfaces 里的函数名、类名、`data-v`、联动 key 和 Task 2、4、6 的 spec、页面、`@hl` 一致（演练时每个任务的 E2E 都过了）；Task 4 的 `inference_aware_scaling.py` 导入的 `toy_params` 和它的测试导入的 `chinchilla_loss`、`compute_optimal` 都是 Task 2 定义的。
- **重放：** 计划的文字在 `09c4035` 的另一份新副本上（`git archive`，base 提交 `b440eb3`，先放只加计划文件的提交 `0d9a391`）从 Task 1 重放到 Task 6，和演练树逐个任务比较：六个任务改的文件和演练树一样（Task 1 到 Task 6 依次 5、8、5、7、5、9 个），提交说明逐字相同，除计划文件以外每个任务的树和演练树的对应提交逐字节相同（重放树 `/private/tmp/p11a-replay`，Task 1 到 Task 6 是 `1ef6a3f`、`fbb7074`、`f676b44`、`8bb878b`、`acbdca6`、`a886fde`）。第一次重放时 Task 1 的提交失败了（提交块漏了 `git add`），补上以后从 base 重放；之后图任务的完整检查加了图里文字的措辞和缩写检查，`ZLossExplorer.tsx` 一句注释里的「至少」改了说法，又从 base 重放了一遍，上面是最后一遍的结果。Task 6 后在重放树上跑了完整检查：typecheck 退出码 0、Vitest 122 个文件 1077 个测试、两种 Python 的 pytest 都是 932、102 页、E2E `1421 passed`、`11 skipped`，题库 460 道（概念 142、对比 85、计算 76、开放 88、手撕 69），首页卡片「预训练」3 · 17、「手撕代码」80 · 74、「RL 基础」「RL Gym / 环境」都是 10 · 53；`papers`、冒号、措辞的检查都没有输出，transformer 的改动是 params-flops、qk-norm 两个文件 8 行，没有 `reviewed`、`updated`；开始前「依赖已有页面的原文」的 12 条命令都打印 `1`。4397 用完是空的。重放用的计划文字和这一份只差本节。
