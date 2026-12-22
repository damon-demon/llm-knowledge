# Plan 14c：优化器与训练动态（三）学习率调度、batch 大小与梯度噪声尺度、超参迁移 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 第二阶段第 9 批 `optimization`（「优化器与训练动态」，D249）三份计划（14a、14b、14c，D251）的第三份，也是这个模块的最后一份。14c 写这个模块的 order 7–9：order 7 的学习率调度（预热为什么有用、余弦、线性降到 0、WSD 和衰减段的形状、为什么一衰减 loss 就降得快、schedule-free SGD 的三个序列），order 8 的 batch 大小与梯度噪声尺度（1812.06162 的 $B_{\text{noise}}$、$B_{\text{simple}}$ 和步数–样本数的取舍、两种 batch 的估计、临界 batch 在训练中变大、换 batch 时学习率的线性和平方根规则、$\beta_2$ 按 token 数固定半衰期、AdamW 的 weight decay 和 batch 成正比），order 9 的超参迁移（标准参数化、μP、CompleteP 的规则，2203.03466 的两个迁移的例子，深度上的 $1/L$，weight decay 和每个参数的 token 数）。新题 17 道（前沿文件 `.superpowers/sdd/phase2-batch9-optimization-frontier.md` 的 A7–A9 和 D 节表格的第 7–9 行）。已有页面只加指向和 `related`，缩写表只改 `WSD` 一条的 `topic`。

本计划不登记新缩写。做完以后 optimization 模块有 9 个知识点、49 道题，首页「优化器与训练动态」的卡片从「6 个知识点 · 32 题」变成「9 个知识点 · 49 题」，「手撕代码」从「109 个知识点 · 92 题」变成「112 个知识点 · 94 题」（三页都有「手撕」一节，lr-schedules 和 batch-size-noise-scale 有手撕题，hyperparameter-transfer 没有）。约定见 `.superpowers/sdd/batch1-conventions.md`；本计划的决定追加在那里的「14c 决定」一节（规划时已经先写好了一版，执行时按实际情况更新）。本计划写成后放在 `docs/superpowers/plans/2026-12-22-plan-14c-optimizers.md`。

| 知识点 | order | 图 | 手撕 | 题数 |
|---|---|---|---|---|
| `lr-schedules`（学习率调度：warmup、余弦、WSD 与 schedule-free） | 7 | Explorable（`LrScheduleExplorer`）：常数、余弦（降到峰值的 10%）、WSD（最后 $D$ 步线性降到 0）、线性降到 0 四种调度走 1000 步，都先线性预热 20 步（左，学习率按峰值归一化），同一个带噪声的二次函数上 loss 的期望（右，对数轴，示意）；滑块「WSD 的衰减段」（100、200、300、500 步）和「梯度噪声 σ²」（0、0.004、0.02、0.1） | 必做，纯 Python 和 NumPy，测试用 CPU 上的 `torch`：`schedules.py`（`warmup_cosine`、`wsd`、`linear_to_zero`、`schedule_free_sgd`；三种调度逐步对 `torch` 2.12.0、2.15.0 的 `LambdaLR`、`LinearLR`、`SequentialLR`、`CosineAnnealingLR`，schedule-free 对 2405.15682 v4 §2 的式 (3)–(5)；region 外是图的孪生） | 6 |
| `batch-size-noise-scale`（Batch 大小与梯度噪声尺度：临界 batch 与换 batch 的规则） | 8 | Explorable（`NoiseScaleExplorer`）：到同一个 loss 时步数和样本数各是最少的几倍（左，$S/S_{\min} = 1 + B_{\text{noise}}/B$、$E/E_{\min} = 1 + B/B_{\text{noise}}$，临界 batch 取成噪声尺度，示意），线性和平方根两条换 batch 的规则给的学习率是 SGD 最优步长的几倍（右，都从 $B = 64$ 起）；滑块「batch B」（64 到 16384，9 档）和「噪声尺度」（256、1024、4096） | 必做，NumPy：`noise_scale.py`（`noise_scale_two_batches`、`ema_noise_scale`、`b_simple`、`steps_examples`、`scale_lr`、`beta2_for_batch`；region 外是图的孪生） | 6 |
| `hyperparameter-transfer`（超参怎样随规模迁移：μP、深度与 token 数） | 9 | Compare：标准参数化、μP、CompleteP 三行，「隐藏层的 Adam 学习率」「输出层的初始化方差」「输出层的乘子」「残差分支的乘子」「隐藏层的 weight decay」五列（2203.03466 v2 表 8、2505.01618 v4 表 1） | 可选，NumPy，没有手撕题：`mup_lr.py`（`depth_scaling`、`rules`、`weight_decay_for`、`coord_check`；坐标检查对 float64 的 `torch.optim.Adam`，`torch` 2.12.0、2.15.0） | 5 |

**Architecture:**
- **一共 5 个任务：Task 1、3 是两张图，Task 2、4、5 是三页。** lr-schedules 的图在 Task 1、页面在 Task 2；batch-size-noise-scale 的图在 Task 3、页面在 Task 4；hyperparameter-transfer 的图是页面里的 `Compare` 表，没有单独的图任务（Task 5）。图的任务写库、组件、单元测试和 CSS，页面任务写解法、pytest、页面、spec 和指针。三页按 order 建，任何时候都没有指向还没建的页面的句子：指向一页的句子在那一页建好的任务里加（Task 2 加 mid-training-annealing 的两句和 sgd-momentum-adam、adamw-weight-decay 指向 lr-schedules 的两句，Task 4 加 lr-schedules、adamw-weight-decay 指向 batch-size-noise-scale 的句子，Task 5 加 adamw-weight-decay、muon、scaling-laws、instruction-tuning 指向 hyperparameter-transfer 的句子，scaling-laws 那一处也指向 batch-size-noise-scale，rl-scaling 的一句可选；每一句的原文和改成见各任务）。
- 图的数和几何放在 `src/lib/`（`lr-schedule.ts`、`noise-scale.ts`），是纯函数，用 Vitest 测；`lr-schedule.ts` 只读 `src/lib/anneal-recipes.ts` 的 `AN_WARMUP`、`AN_FLOOR`、`AN_DECAY`（不改它的导出，`tests/unit/anneal-recipes.test.tsx` 照旧过），单元测试用 `vi.doMock` 换掉这三个数，图跟着变，证明真的在读。组件用 `renderToStaticMarkup` 测：画图部分是命名导出的 `LrSchedulePlot`、`NoiseScalePlot`，滑块的参数导出成 `LS_PARAMS`、`BN_PARAMS`。
  - 每张图在 `solutions/optimization/` 里有一个 Python 孪生（`schedules.py`、`noise_scale.py` 里的 `figure_readouts`），图里的读数逐个对上，守卫也对等（TypeScript 拒绝的坏值，Python 一样拒绝，报一样的话，数字照 TypeScript 的 `String(x)` 打印）。三个解法各自独立，不互相导入，`_num`、`_js` 各抄一份；测试按 pytest 默认的 prepend 导入，`pytest.ini` 不用改。三个文件名在两个 Python 上都不和标准库或已装的模块重名（规划时用 `importlib.util.find_spec` 查过）。
- **图里的数都是确定的。** 调度的图是四种调度的闭式，二次函数上 loss 的期望由每个方向的均值和方差逐步精确递推（没有采样的噪声）；噪声尺度的图是步数–样本数的双曲线和 SGD 在二次近似下的一步，都是闭式。两张图的玩具设定在图下的说明和提示框里写「示意」，不冒充测出来的结果。读数在每个滑块设定上都离进位的中点远（单元测试和 pytest 各查一次）。
- **页数：** 134 → 135（Task 2）→ 136（Task 4）→ 137（Task 5），Task 1、3 不加页。模块页、首页、`samples.spec.ts`、`smoke.spec.ts` 都按 `src/content` 自动算；首页卡片的数由最新的一页的 spec 钉（Task 2 从 optimizer-memory 的 spec 拿过来，Task 4、5 依次交给 batch-size-noise-scale、hyperparameter-transfer 的 spec）。
- **已有页面只加指向、改 `related`：** 见各任务的「原文 / 改成」和末尾「依赖已有页面的原文」。`src/styles/viz.css` 有 2 处「末尾追加」（Task 1、3），不用原文定位；`src/data/glossary.ts` 只改 `WSD` 一条的 `topic`（Task 2）。
- **`related` 在用到的那个任务里补齐。** 构建检查 `related` 必须双向、指向的知识点必须存在，所以每个任务把两边一起改：Task 2 后 lr-schedules 是 `[adamw-weight-decay, sgd-momentum-adam]`，sgd-momentum-adam 的末尾加 lr-schedules（共 5 个），adamw-weight-decay 的末尾加 lr-schedules（共 4 个）。Task 4 后 batch-size-noise-scale 是 `[lr-schedules, adamw-weight-decay]`，lr-schedules 在两页之间加 batch-size-noise-scale（`[adamw-weight-decay, batch-size-noise-scale, sgd-momentum-adam]`），adamw-weight-decay 的末尾加 batch-size-noise-scale（共 5 个；前沿文件 D 节只要求 adamw-weight-decay 单向指过去，本计划改成双向：两页讲的是同一个比例 $B/(\eta\lambda D)$，batch-size-noise-scale 的「直觉」也指回 adamw-weight-decay 讲时间尺度的那一页）。Task 5 后 hyperparameter-transfer 是 `[adamw-weight-decay, muon, lr-schedules, batch-size-noise-scale]`，lr-schedules 变成 `[adamw-weight-decay, batch-size-noise-scale, hyperparameter-transfer, sgd-momentum-adam]`，batch-size-noise-scale 变成 `[lr-schedules, adamw-weight-decay, hyperparameter-transfer]`，adamw-weight-decay 的末尾加 hyperparameter-transfer（共 6 个），muon 的末尾加 hyperparameter-transfer（共 4 个）。mid-training-annealing（6 个）、scaling-laws（5 个）、instruction-tuning（5 个）、rl-scaling（6 个）只在正文加句子，`related` 不动。norm-placement、qk-norm 是 `reviewed: true`，不改，新页面也不指过去。

**Tech Stack:**
- Astro 7.5（static）+ MDX、React 19（`@astrojs/react`）
- Vitest 4（`react-dom/server` 的 `renderToStaticMarkup`）、Playwright
- Python 3.12+ / pytest 9、NumPy 和 CPU 上的 PyTorch（都是已有的依赖；14a、14b 的测试已经在 CI 里用 `torch.optim`）。规划时本机的 Python 是 3.14.6（numpy 2.4.6、pytest 9.0.3、torch 2.12.0），CI 版本的 venv `/private/tmp/p8d-t215` 是 numpy 2.5.5、pytest 9.2.0、torch 2.15.0，两边的结果一样。测试不依赖哪个版本的库才有的行为、不依赖时钟和 libm 的最后一位：和 `torch` 比较时用 float64、CPU，写 `rtol=0` 和明确的绝对误差，理由和实测的误差写在注释里；schedule-free 不在 `torch` 里，它的包也不是依赖，测试对着 2405.15682 v4 的式子逐行照抄的一份和它的性质；没有用 SciPy。
- 不新增依赖

**相关文档：**
- Spec：`docs/superpowers/specs/2026-12-14-llm-interview-review-site-design.md`。主要看 §3 里 optimization 那一行、§5.2 头部字段、§5.3 手撕代码、§7.2 交互组件（Explorable）、§7.3 Compare、§7.4 联动、§9 准确性、§10 质量检查。
- 前沿检索：`.superpowers/sdd/phase2-batch9-optimization-frontier.md`。相关的条目：A7 lr-schedules、A8 batch-size-noise-scale、A9 hyperparameter-transfer，以及它们引用的 B、C 条目（2026 年 6 月以后的只进追问）；D 节表格的第 7–9 行和表格之后的说明（14c 的指针和 `related`、题目 id 的前缀、解法的文件名、可以复用的库、`mid-training-annealing.spec.ts` 和 `anneal-recipes.test.tsx` 的说明、要核对的 [记忆]）；E 节。`.superpowers/sdd/progress.md` 的 D249、D251 和 14b 的 D267–D281。
- 第 1 批约定和 5a–14b 的决定：`.superpowers/sdd/batch1-conventions.md`，尤其是「14a 审核后确认的事实（14b 起照用）」「14b 决定」「14b 审核后确认的事实（14c 起照用）」（本计划的 Design decision 8 逐条落实了；执行前再读一遍，控制方以后又加了的照它改）。
- 上一份计划：`docs/superpowers/plans/2026-12-22-plan-14b-optimizers.md`，格式、检查顺序和 Explorable 的写法都和本计划一样。
- 内容范例：14b 的 `src/content/topics/optimization/muon.mdx`（Explorable 加必做的解法，测试对两个版本的 `torch`）和 `src/content/topics/optimization/shampoo-soap.mdx`（Compare 表加可选的解法、没有手撕题）；14a 的 `adamw-weight-decay.mdx`（时间尺度 $1/(\eta\lambda)$ 和比例 $B/(\eta\lambda D)$ 的写法）。
- 规划时的核对笔记：`.superpowers/sdd/14c-logs/facts/facts-lr.md`、`facts-bsz.md`、`facts-hp.md`。

**前置条件和分支：** `main` 在 `10472e3`（14b 在 `524d527` 写完，D272、D273、D274、D276、D277 的 `db0d5f6` 和 D281 的 `10472e3` 修了审核的意见）。本计划在 `10472e3` 的副本上演练（`/private/tmp/p14c-scratch`），写完以后只按本计划的文字在 `10472e3` 的一份新克隆（`/private/tmp/p14c-replay`）上逐个任务重放过，5 个任务的树和提交说明都和演练的一样（见 Self-review 的「重放」一条）。控制方从 `main` 建 `plan-14c-optimizers`。开始前按末尾的检查命令逐条复核。开始前的数（在 `10472e3` 上）：typecheck 退出码 0，Vitest 147 个文件、1458 个测试，pytest 1288（两个 Python 一样），134 页，E2E `1820 passed`、`12 skipped`；题目 623 道（概念 199、对比 115、计算 106、开放 116、手撕 87），首页「优化器与训练动态」是「6 个知识点 · 32 题」，「位置编码」是「7 个知识点 · 40 题」，「手撕代码」是「109 个知识点 · 92 题」。

```bash
git switch plan-14c-optimizers
test -f docs/superpowers/plans/2026-12-22-plan-14b-optimizers.md && test -f src/content/topics/optimization/optimizer-memory.mdx && test -f src/content/topics/optimization/muon.mdx && test -f src/content/topics/optimization/adamw-weight-decay.mdx && test -f src/content/topics/optimization/sgd-momentum-adam.mdx && test -f src/content/topics/pretraining/mid-training-annealing.mdx && test -f src/content/topics/pretraining/scaling-laws.mdx && test -f src/content/topics/sft-peft/instruction-tuning.mdx && test -f src/content/topics/alignment-rl/rl-scaling.mdx && test -f solutions/optimization/muon.py && test -f tests/unit/anneal-recipes.test.tsx && test ! -e src/content/topics/optimization/lr-schedules.mdx && test ! -e src/content/topics/optimization/batch-size-noise-scale.mdx && test ! -e src/content/topics/optimization/hyperparameter-transfer.mdx && test ! -e solutions/optimization/schedules.py && test ! -e solutions/optimization/noise_scale.py && test ! -e solutions/optimization/mup_lr.py && test ! -e src/lib/lr-schedule.ts && test ! -e src/lib/noise-scale.ts && test "$(command grep -rc 'lsx__\|bnx__' src tests | command grep -v ':0$' | wc -l | tr -d ' ')" = 0 && test "$(command grep -rc 'id: lrsched-\|id: bsz-\|id: hpxfer-' src | command grep -v ':0$' | wc -l | tr -d ' ')" = 0 && command grep -qx 'export const AN_WARMUP = 0.02;' src/lib/anneal-recipes.ts && command grep -qx 'export const AN_FLOOR = 0.1;' src/lib/anneal-recipes.ts && command grep -qx 'export const AN_DECAY = 0.2;' src/lib/anneal-recipes.ts && echo 'ready for plan 14c'
```

Expected：打印 `ready for plan 14c`（倒数第五、第四项确认 CSS 前缀 `lsx__`、`bnx__` 和题目 id 的前缀 `lrsched-`、`bsz-`、`hpxfer-` 还没有人用过，最后三项确认 `anneal-recipes.ts` 的预热 2%、余弦终点 10%、WSD 衰减 20% 还是 Task 1 读的那三行）。没有打印就停下，找控制方确认分支。然后按末尾「依赖已有页面的原文」一节的检查命令逐条确认；有对不上的，按那一节的说明处理。

## Design decisions

1. **对比题：三页各一道（E12），题干都以「对照本页「图示」一节，」开头。** 两张 Explorable 的页上，答案里各有一条「**在图上看。**」，按它点名的设定核对过，读到的每个数由 E2E 钉住（KaTeX 里的也钉）：`lrsched-compare` 比四种调度 1000 步以后的 loss 和它的偏差、噪声（LrScheduleExplorer 的默认 $\sigma^2 = 0.02$、衰减段 200 步，把噪声拖到 0、0.004、0.1，把衰减段拖到 100、500 步），`bsz-compare` 比步数、样本数和两条学习率规则（NoiseScaleExplorer 的默认 batch 和噪声尺度都是 1024，把 batch 拖到两头，把噪声尺度切到 256、4096）。hyperparameter-transfer 的 `hpxfer-compare` 对着 `Compare` 表比三种参数化在宽度、深度变大时改了什么和 weight decay，表里每一格都是在 2203.03466 v2 表 8 和 2505.01618 v4 表 1 里读过的规则（图注点名了表），[记忆] 的不进表。三道都是对着图或表的对比题（12a–14b 的先例，D253、D269），**要用户在批次审核时确认**，不同意的改成概念题（id、题数不变）。
2. **任务顺序、order、前缀和标题。** `LrScheduleExplorer`（Task 1）→ lr-schedules（2）→ `NoiseScaleExplorer`（3）→ batch-size-noise-scale（4）→ hyperparameter-transfer（5），理由见 Architecture。order 照前沿文件 D 表：7、8、9。题目 id 前缀 `lrsched-`、`bsz-`、`hpxfer-`。CSS 前缀 `lsx__`、`bnx__`（规划时在 `src`、`tests` 里查过没人用；hyperparameter-transfer 的表用全站的 `Compare`，不加 CSS）。库文件 `src/lib/lr-schedule.ts`（导出以 `ls`、`LS_`、`lsx` 开头）、`src/lib/noise-scale.ts`（导出以 `bn`、`BN_`、`bnx` 开头：`ns` 已经是 `newton-schulz.ts` 的）。解法 `schedules.py`、`noise_scale.py`、`mup_lr.py`。标题：「学习率调度：warmup、余弦、WSD 与 schedule-free」「Batch 大小与梯度噪声尺度：临界 batch 与换 batch 的规则」「超参怎样随规模迁移：μP、深度与 token 数」。
3. **记号（前沿文件 E10）：** 三页共用：学习率 $\eta$（$\eta_t$ 是第 $t$ 步的，$\eta_{\max}$ 是峰值）、weight decay $\lambda$、Adam 的 $\beta_1$、$\beta_2$、$\epsilon$ 照 sgd-momentum-adam，AdamW 的时间尺度 $1/(\eta\lambda)$（步）和它占训练的比例 $B/(\eta\lambda D)$ 照 adamw-weight-decay（那一页把 $\tau = 1/(\eta\lambda)$ 记作时间尺度，2505.13738 把比例记作 $\tau$；三页都照 adamw-weight-decay，比例写全）。
   - lr-schedules：$t = 0, \dots, T-1$ 是训练的步（第 $T$ 步只是终点），$W$ 是预热的步数，$D$ 是 WSD 衰减段的步数（衰减的比例是 $D/T$），$\eta_{\min}$ 是余弦的终点，$u$ 是预热结束以后走过的比例；二次函数的 $\theta_i$、曲率 $h_i$、噪声的方差 $\sigma^2h_i$、均值 $\mu_t$ 和方差 $s_t$；schedule-free 的 $z_t$、$x_t$、$y_t$，插值的 $\beta$（不是 Adam 的 $\beta_1$），平均的权重 $c_{t+1}$；$R$ 是起点到最小点的距离，$G$ 是梯度的上界。
   - batch-size-noise-scale：$\theta$、$L$（loss）、真实的梯度 $G$、Hessian $H$、逐样本梯度的协方差 $\Sigma$，batch $B$，SGD 的步长 $\varepsilon$（1812.06162 的写法，不是 Adam 的 $\epsilon$）、$\varepsilon_{\max}$、$\varepsilon_{\text{opt}}(B)$，学习率是最优步长的倍数 $c$，$B_{\text{noise}}$、$B_{\text{simple}}$，步数 $S$、样本数 $E$、$S_{\min}$、$E_{\min}$、$B_{\text{crit}} = E_{\min}/S_{\min}$，两种 batch 的 $B_{\text{small}} < B_{\text{big}}$，换 batch 的 $\kappa = B'/B$，图里两条规则的起点 $B_0 = 64$，训练的总 token 数 $D$。
   - hyperparameter-transfer：宽度 $d$、基准模型的宽度 $d_0$、宽度倍数 $m_w = d/d_0$（2505.01618 记作 $m_N$，2203.03466 记作 $\tilde n$），层数 $L$（本页不用 $L$ 表示 loss）、$L_0$、深度倍数 $m_L = L/L_0$，fan-in，基准模型上一层的 $\eta_0$、$\sigma_0^2$、$\lambda_0$，深度指数 $\alpha$，输出层前向乘的 $c$，batch $B$、总 token 数 $D$、参数量 $N$，算力 $C$ 和 2401.02954 拟合的 $\eta_{\text{opt}}$、$B_{\text{opt}}$，矩阵的形状 $d_{\text{out}}\times d_{\text{in}}$ 照 muon。
   - 和已有页面、三页之间的冲突：lr-schedules 的 $h_i$ 是曲率，muon 的 $h$ 是最速下降里二次项的系数，lr-schedules 的「记号」点名了；lr-schedules 的 $c_{t+1}$ 是平均的权重，adamw-weight-decay 的 $c_t$ 是调度的系数，batch-size-noise-scale 的 $c$ 是最优步长的倍数，hyperparameter-transfer 的 $c$ 是输出层的乘子；$D$ 在 lr-schedules 是衰减段的步数，在另外两页是总 token 数；$G$ 在 lr-schedules 是梯度的上界，在 batch-size-noise-scale 是真实的梯度；$L$ 在 batch-size-noise-scale 是 loss，在 hyperparameter-transfer 是层数。每页一个符号只有一个意思，「记号」一段定义正文、keyPoints、「推导」、答案和图注用到的每个符号。各页完整的记号见「14c 决定」。
4. **缩写表（E6）：** 不登记新缩写。`WSD` 一条的 `topic` 从 `mid-training-annealing` 改到 `lr-schedules`，`desc` 不动（D249）；`tests/e2e/mid-training-annealing.spec.ts` 原来钉着「当前页就是详解」，Task 2 改成钉详解的链接指向 lr-schedules。三页的散文里全大写的词都已经登记（`WSD`、`SGD`、`MLP` 这些），没登记的名字放反引号（batch-size-noise-scale 的 `SVHN`，hyperparameter-transfer 的 `BERT`、`CIFAR-10`、`MLP-Mixer`），论文标题里的不算；`title`、`summary`、`stats` 里不能放反引号，这几个名字不出现在那里。规划时 `14c-logs/scripts/abbrmdx.py` 查三页都是 `[]`，`figabbr.py` 查两张图的源文件都是 `[]`（LrScheduleExplorer 的字里只有已经登记的 `WSD`）。
5. **示意和精确。** 见 Architecture。lr-schedules 的提示框写明图是一个 5 维的二次函数、不是语言模型，loss 是由均值和方差的递推精确算出的期望，四种调度的先后只在这个设定里成立；batch-size-noise-scale 的提示框写明临界 batch 取成噪声尺度只在噪声尺度不变时成立（实际训练里它随 loss 下降而变大），右边是 SGD 在二次近似下的一步、Adam 没有画，起点 $B = 64$ 是随手取的；hyperparameter-transfer 的表注写明每一格是相对基准模型的取值、照哪张表，和表里没有列出的部分。
6. **2026 年 6 月以后的论文（D36、E11 的严格读法）：** 只在「**追问」开头的段落里，第一次出现写「2026 年的 xxxx（N 位作者，只看了摘要）」，同一段里后面的写「同年的 xxxx（…）」，转述摘要的每一句都带「摘要说」；图注、图里的字、表里、速览里不出现（E2E 查 `#overview`、`.prose`、图和表注）。lr-schedules 有 4 篇：2607.10959（2 位作者）、2607.12360（3 位作者）、2608.24814（7 位作者）、2609.33041（2 位作者）；batch-size-noise-scale 有 7 篇：2612.03183（1 位作者）、2609.39767（7 位作者）、2608.30320（36 位作者）、2612.07110（5 位作者）、2608.29296（6 位作者）、2610.08975（3 位作者）、2611.24331（4 位作者）；hyperparameter-transfer 有 5 篇：2606.16899（5 位作者）、2609.08690（6 位作者）、2608.20061（5 位作者）、2611.15291（4 位作者）、2611.31166（3 位作者，optimizer-memory 已经引过）。作者数都写在页面上，规划时按 arXiv 的摘要页核对（`14c-logs/facts/` 的三份笔记）。
7. **写作口径（前沿文件 E 节、brief 和 11a–14b 的教训）：**
   - 每一句结论都写明设定：模型和大小、token 数、batch、比的是谁、是不是训练结束时比的（例如 2502.15938 v2 里 610M 的模型线性降到 0、每个参数 80 个 token，loss 比降到峰值的 10%、每个参数 200 个 token 的还低）。
   - 论文的结果写在它真正出现的实验上（1706.02677 v2 表 1 是 ResNet-50 的 top-1 错误率；2505.01618 v4 的 11.8% 和 34.4% 是 1.5B 不算嵌入的参数、每个参数 20 个 token 时按拟合的幂律算的），论文的记号和本页不同的照本页的写，「记号」里注明论文的写法。
   - 业界的做法写「公开配置写的是」并点名配置，或写「`torch` 的文档这样建议」并带版本；[记忆] 的不写成事实。
   - 代码的行为带版本：`torch` 2.12.0 和 2.15.0 的 `torch.optim.lr_scheduler`（`LambdaLR`、`LinearLR`、`SequentialLR`、`CosineAnnealingLR`）和 `torch.optim.Adam`（规划时读了两个版本的源码，差别见 Design decision 11）；论文写版本 vN 和节、式、表。
   - 「本页算的」「本页的读法」「本页的取法」标出不是论文原话的数和推理，每个「本页算的」数都有测试。
   - 引用本页的题写「见本页「面试追问」一节里讲…的那道题」，别的页的题写「那一页「面试追问」一节里讲…的那道题」，别的页写「「〈标题〉」那一页」，读者看到的文字里不写题目 id。
8. **13a、13b、14a、14b 审核后确认的事实，本计划这样落实：**
   - **钉住哪个是哪个，读数行的次序也钉。** 图的单元测试钉每条线的点（用 lib 的 `lsx*`、`bnx*` 算）、每个刻度、标题、WSD 开始衰减的虚线、每一组和画的次序、图例的每一对（色块和名字）、每个读数的 key 在它自己那一行、读数行按出现次序的 key 数组、每个滑块的名字、范围、初值和每一档的写法（`LS_PARAMS`、`BN_PARAMS`）。E2E 在初值和两端查每个滑块的 `aria-valuetext`。
   - **每个参数都变一次，每个常数都在非默认值上测一次，守卫两边都钉，两个孪生都钉。** 预热的长度、余弦的终点、衰减段的长度和形状（线性、(1-sqrt)）、峰值，schedule-free 的 $\beta$、学习率和步数，二次函数的曲率、噪声和学习率，两种 batch 的大小，换 batch 的规则，μP 的 $m_w$、$m_L$、$\alpha$ 都在测试里换过值；图读 `anneal-recipes.ts` 的三个数，单元测试用 `vi.doMock` 换掉以后图跟着变。每个守卫拒绝的一侧钉报错的整句，接受的一侧钉每个边界上的值能过（0、1、最小的步数和形状）；inf、NaN 在 `int()` 之前就拒绝，空数组、小数的步数也拒绝，守卫拒绝 `bool` 时也拒绝 `np.True_`、`np.False_`；Python 和 TS 的同一个守卫报同样的话（`_js` 按 ECMAScript 的 `Number::toString` 打印）。页面说不改输入的函数，测试查原地修改。
   - **页面自己说的数都钉。** 散文、推导、答案、图注、提示框、「测试」一段和 README 里写的每个数都有 pytest 断言或 E2E 钉住；同一个数在页面出现两次时，E2E 两处都查。区间、门槛写精确值还是约数，和测试一致。
   - **注释说查了的，后面就有断言；在每个设定上核对「一直」「都」「最低」这种句子。** 图下的说明和图注里每一句关于图的话，在所有滑块设定上用 lib 核对过（例如「噪声拖到 0，只剩偏差，常数最低」在四档衰减段上都成立；每一档噪声下谁最低由单元测试的顺序表钉住）。
   - **画的次序让该看见的看得见；标签、图注、读数在 1280 和 390 下都放得下**（两个 spec 在每个设定下查字没有出框、没有互相压住）。
   - **滑块的值那一栏放得下最长的值。** LrScheduleExplorer 的「200 步（20%）」比默认的 4.5em 宽，Task 1 给 `.lsx` 所在的 Explorable 把值那一栏放到 7.5em，600px 以下照全站的规则让值单独占一行；E2E 在两端查每个滑块的值都只占一行、不出栏。
   - **读数里数和单位、计数词之间用 `\u00a0`，页面正文不用。** 「200\u00a0步」、科学记数法的 `\u00a0×\u00a010` 在组件和 lib 里，单元测试和 pytest 按 `\u00a0` 比对；E2E 的 `toContainText` 会把不断行空格折成普通空格，要钉它就用正则。页面正文照旧用普通空格。
   - **答案、图注和提示框里引的图上的数，E2E 都钉，KaTeX 里的也钉**（`annotation[encoding="application/x-tex"]` 按 TeX 源码查）。
   - 命中路径写 `.viz-svg .xx__hitline, .viz-svg [data-hl-on] .xx__hitline { … }`，感应线是 12px 的透明粗线、`stroke-linecap: round`（两端也指得中）；点亮时要赢的规则加 `.viz-svg` 前缀，点亮的描边是 `--link-hl`（线 2.5px），点亮的颜色和不点亮时的颜色在两种主题下都不一样（D188；两张图的线都不用 `--link-hl` 和 `--warn`）；没有 key 的图例按对变淡，每一对只在它讲的那一组点亮时不变淡（「WSD 开始衰减」一对不在任何一组里，点亮哪一组都变淡）；看起来能点、其实没有响应的元素设 `pointer-events: none`。
   - **点亮时的 CSS 在 E2E 里真的用指针点亮、两种主题都查**；先用 `elementFromPoint` 确认最上面的是要指的那条线再指；手机上再点一次同一组会熄掉，相邻两次指的 key 都不一样。
   - **容差的理由写实测的误差；版本每一份都带**（图注、测试的名字、代码的注释里写 `torch` 2.12.0、2.15.0）。固定种子算出来的数，答案和「测试」一段都写「固定种子」。
   - **说清是谁的实现，说法和代码的范围一样宽。** 页面的预热从 $\eta_{\max}/W$ 起，是因为 `torch` 2.12.0、2.15.0 的 `LinearLR` 不收 0 的起点（1706.02677 v2 从 0.1 起每步加一个常数，两种写法页面都点名）；「手撕」一段照实写解法 import 的 `numpy`、`math`、`numbers`、`decimal`。
   - **README 的图条目照抄图注的限定**（「示意」、二次函数不是语言模型、临界 batch 取成噪声尺度）。
   - `@step` 的说明里不写全角冒号；⚠️、💡 的注释紧贴在它解释的那一行上面（不放在 `return` 上，除非解释的就是那一行），守卫放在 `@step` 那一行下面；页面显示的代码用到没显示的辅助函数或常量时，「手撕」那一段写一句它是什么、在哪个文件里。
   - 锚在前面任务写的行上的「原文」，写的是那个任务改完以后的样子（12b 的 D204-1 / C26）；执行时前面的任务被审核改过，先按改过的复核。计划里的预期失败数和对图形状的描述在最后一次重放上重新量过。
9. **每页加了什么（和已有页面的分工，前沿文件 A7–A9 的「分工」、E3、E4）：** mid-training-annealing 讲 WSD 的衰减段喂什么数据、衰减多长（它的 keyPoint 2 和图），lr-schedules 指过去、不重抄，只讲为什么一衰减 loss 就降得快；norm-placement（`reviewed: true`）讲 Post-LN 和预热，training-stability 讲锐度和 loss 的尖峰，lr-schedules 只讲预热本身的几种解释；scaling-laws 讲 Kaplan 的 $C_{\min}$ 和 Porian 等人的预热、调参，batch-size-noise-scale 讲临界 batch 是什么、怎样测；分布式那个模块讲数据并行和梯度同步，batch-size-noise-scale 只讲 batch 多大；lora 讲 LoRA 的学习率缩放，rl-scaling 讲 RL 上的迁移，catastrophic-forgetting 讲学习率和遗忘，hyperparameter-transfer 讲预训练的超参怎样随宽度、深度、batch 和 token 数迁移；参数化和初始化本来属于 ml-basics（还没建），hyperparameter-transfer 用自己的话写、不链还不存在的页面。14a 的三页讲 Adam、AdamW（时间尺度）、weight decay 和 Lion，14b 的三页讲 Muon（0.2 的均方根对齐和 `torch` 的 `adjust_lr_fn`）、Shampoo、Adafactor、`SOAP` 和优化器的显存，本计划在它们上面接着讲、指过去，不重复。
10. **`related` 和指针（前沿文件 D 节、E4、D251）：** 见 Architecture 和「14c 决定」的指针一条。改到的已有页面（mid-training-annealing、sgd-momentum-adam、adamw-weight-decay、muon、scaling-laws、instruction-tuning、rl-scaling）都是 `reviewed: false`，`reviewed`、`updated` 都不动；`reviewed: true` 的页面不改。每一句指针照目标页的标题写成「「〈标题〉」那一页」，用目标页自己的说法；引的标题里有冒号的那一句不再有别的全角冒号（`colons.py` 查）。
11. **`torch` 2.12.0 和 2.15.0 的 `lr_scheduler`。** 两个版本的 `LinearLR` 都不收 `start_factor = 0`，所以预热拼成 `LinearLR(1/W, 1, W − 1)`，第 0 步是峰值的 $1/W$；`SequentialLR` 的 `__init__` 只在有一个里程碑是 0 时做法不同（2.15.0 从 `bisect_right` 找到的那一个调度开始），测试在不预热（$W = 0$）时不套 `SequentialLR`，直接用那一个调度；每一步先记下学习率，再 `optimizer.step()`、`scheduler.step()`（顺序反了 `torch` 会警告）。测试只用两个版本都有的东西，三种调度逐步比，差不到峰值的 $10^{-13}$。hyperparameter-transfer 的坐标检查和两个版本的 float64 `torch.optim.Adam` 逐步对上（规划时实测差不到 $4.4\times10^{-16}$）。`torch.optim.Muon` 的 `adjust_lr_fn='spectral_unclamped'` 只有 2.15.0 有，hyperparameter-transfer 只点名、不测。

### 联动 key

| 页面 | key | 图里 | 代码里 |
|---|---|---|---|
| lr-schedules | `const`、`cos`、`wsd`、`lin` | 每种调度左边的学习率曲线、右边的 loss 曲线和它的一行读数 | `warmup_cosine` 的余弦那一行（`cos`）、`wsd` 的线性衰减那一行（`wsd`）、`linear_to_zero` 的 `return`（`lin`）；`const` 不挂 |
| batch-size-noise-scale | `steps`、`samples`、`crit`、`lin`、`sqrt` | 左边的步数、样本数两条曲线（各带当前 batch 上的圆点），右边的线性、平方根两条曲线（同上），左边临界点的圆圈和右边临界 batch 的竖线（`crit`），各一行读数 | `steps_examples` 的步数、样本数两行（`steps`、`samples`），`scale_lr` 的线性、平方根两行（`lin`、`sqrt`）；`crit` 不挂 |

hyperparameter-transfer 的表没有联动。每页的 key 不重复；两页之间可以重复（联动只在一页之内）。

### 核对过的数字

规划时按 2026-12-21 能取到的版本读了原文的相关小节（核对笔记在 `.superpowers/sdd/14c-logs/facts/facts-lr.md`、`facts-bsz.md`、`facts-hp.md`），页面里的数都写了出处（节、式、表、图、版本）。图里的数、「推导」里代入的数和计算题的数由本计划的代码算出，测试逐个核对；「14c 决定」列出最需要再核对的事实。

### 维度表和公式的余量

维度表（Compare）只有 hyperparameter-transfer 的一张。规划时在 4397 上量（命令写 4399），两种配色一样：
- lr-schedules：1280 下 5 个显示公式最小余量 468px，没有被截断的；390 下展开全部答案最小余量 58px（四种调度的三行，余弦一行写成 $\tfrac{1 + \cos\pi u}{2}$ 以前只余 5px），没有滚动的公式；1280 下 AnnotatedCode 和答案里的代码块都不滚动（`"cw": 758`、`"sw": 758`；余弦终点和衰减段的守卫放进 region 外的 `_check_floor`、`_check_decay` 以前多出 44px）。图里 21 个字在 1280 和 390 下都在画板里、互不重叠；两条滑块轨道十种宽度下最窄 133px（1024 下的「WSD 的衰减段」），名字都是一行（23px）；取值「100 步（10%）」「500 步（50%）」98.1px，比默认的 4.5em 宽，`.lsx` 的取值列放到 7.5em（102px），「0」8.2px、「0.1」24.6px。
- batch-size-noise-scale：1280 下 12 个显示公式最小余量 467px，没有被截断的；390 下展开全部答案最小余量 57px（两种 batch 解出 $\lvert G\rvert^2$ 的一行），没有滚动的公式（一步的期望、$\varepsilon_{\text{opt}}$ 那一组、$S$ 和 $E$ 那一组写成一行时各多出 132、53、77px，拆成多行）；1280 下 AnnotatedCode 和答案里的代码块都不滚动（`b_simple` 的守卫放进 region 外的 `_check_rows` 以前多出 107px）。图里 32 个字在 1280 和 390 下都在画板里、互不重叠；两条滑块轨道十种宽度下最窄 208px（1024 下的「噪声尺度」），名字都是一行；取值「64」16.4px、「16384」41px、「256」24.6px、「4096」32.8px，在默认的 4.5em（61px）里。
- hyperparameter-transfer：表在 1280 下 `cw` 760px、`nat` 711px，余量 49px（要求 30px 以上）；390 下表在自己的框里横向滚动（框 350px、表 711px），页面不滚动。1280 下 4 个显示公式最小余量 450px，没有被截断的；390 下展开全部答案最小余量 40px，没有滚动的公式；AnnotatedCode 1280 下不滚动（最宽的带 ⚠️ 的一行 735px，框 758px）。
- 改到的已有页面：sgd-momentum-adam 1280 下最小余量 488px、adamw-weight-decay 473px、mid-training-annealing 442px（表的余量 70px）、muon 438px、scaling-laws 452px、instruction-tuning 427px（表的余量 55px）、rl-scaling 432px，390 下都不滚动，都和改以前一样。加的句子里只有行内的式子或没有式子；三页新页和这七页在 390 下展开全部答案，`inlinew` 都是 `overflowing=0`。

## Global Constraints

- **端口：** 绝不使用、也不探测 4321 端口（本机另有一个无关的服务）。
  - E2E 只用这一种方式运行：`env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`。只跑某个文件时在后面加路径，例如 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/lr-schedules.spec.ts`。4399 是控制方分配给实施者的端口（规划时演练用的是 4397，审核用 4393–4396，控制方用 4398）；控制方指定别的端口时，全文的 4399 一起换。量宽度时起的预览也用 4399，见下面的「测量工具」。
  - E2E 测的是 `dist/`，改了代码或内容要先 `npm run build`。
  - Playwright 的 `webServer` 会复用已经在这个端口上的服务：跑 E2E 前先停掉自己开的 preview，否则测到的是旧的 `dist`。端口上已经有别人的服务时换一个空端口，不要动别人的进程。
  - 跑完用 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 确认没有输出。停服务只停自己开的，按自己记下的、或 `lsof` 查到的自己那个进程的 PID 停（`astro preview` 会自己转到后台，PID 在它打印的那一行里）。别的代理可能同时在 4393–4398 上跑服务，那些进程一律不碰。跑完也查一下有没有自己留下的无头 Chromium。
  - 只监听本机：预览用 `npx astro preview --port 4399 --host 127.0.0.1`，不绑定 `0.0.0.0`。
- **shell：** 命令都写 `command grep`、`command find`。macOS 的 `sed -i` 要写成 `sed -i ''`。不带引号的 heredoc 里不要写反引号。zsh 里变量后面紧跟冒号时写成 `"${rev}:path"`，zsh 也不会按空格拆开 `$G` 这样的变量（要拆时写成数组 `"${G[@]}"`，或写成脚本用 bash 跑）。不要用 `git stash`。
- **每个任务的检查顺序：** `npm run typecheck` → `npx vitest run` → `npm run test:py`（和 CI 版本的 Python，见下） → `npm run build` → E2E 全量 → 题数和措辞的 `command grep`、图的源文件里的缩写、`papers` 的核对、`@step` 里的全角冒号、全角冒号的检查。每一步的预期输出写在任务里。只加单元测试的任务也跑 E2E 全量：它的数字应该不变。本地 E2E 全量大约 6 到 8 分钟。机器负载很高时，偶尔有和本计划无关的测试在 `page.goto`、点击或水合上超时；单独重跑那个 spec 能过的，不算失败。CI 的构建任务限时 60 分钟：新 spec 只写必要的测试，图的重测试写 `test.slow()`。
- **日期：** 新页面的 `updated` 写实施当天的日期（控制方给出，或者 `date +%F`，本地时间）。下面三个新页面的文件里写的 `updated: 2026-12-21` 只是占位，建页面时就换成实施当天。构建拒绝晚于本地当天的日期（D183），不要用 `TZ` 之类的办法绕过。被改的已有页面的 `updated`、`reviewed` 都不动（本计划不整页改写已有页面）。
- **依赖：** 不新增任何 npm 或 Python 依赖。
- **日志和备份：** 写进 `.superpowers/sdd/14c-logs/`（`.superpowers/` 已经 gitignore；开始前 `mkdir -p .superpowers/sdd/14c-logs/bak`），不要只放在 `/tmp`。这个目录里已经有规划时演练的日志和快照（`rec/`、`tmpl/`、`bak/`、`bundles/`、`facts/`、`briefs/`、`scripts/`、`proto/`、`stage-bsz/`、`stage-hp/`、`dl-lr/`、`dl-bsz/`、`dl-hp/`、`*.out`、`*.log`），不用管；备份文件的名字是文件名加 `.bak`。
- **测量工具就地运行：** `.superpowers/sdd/tools/measure.mjs`、`pre-scroll.mjs` 和 `.superpowers/sdd/14c-logs/scripts/` 里的 `slack390.mjs`、`slack390all.mjs`、`svgfit.mjs`、`sliderw.mjs`、`acwide.mjs`、`inlinew.mjs`、`valw.mjs`、`tbl390.mjs` 在仓库根目录直接 `node …` 运行，不要拷进仓库根目录。`measure.mjs` 加 `SHOTS=0` 不存截图。量的时候开一个 preview：`npx astro preview --port 4399 --host 127.0.0.1`，每条命令都写 `ORIGIN=http://127.0.0.1:4399/`（`14c-logs/scripts` 里的几个脚本不写时默认是规划时演练用的 4397，`measure.mjs` 默认 4398，所以一定要写）。量完按 PID 停掉；4399 被别人占着时换一个空端口。
- **Python：** 用 `npm run test:py`，有 `.venv/` 就用里面的 Python。不要往全局 Python 里 `pip install`。只跑一个文件时在后面加路径：`npm run test:py -- solutions/optimization/test_schedules.py`。`pytest.ini` 的 `addopts` 已经有 `-q`，命令里不要再加 `-q`，变异检查时用 `-q -o addopts=` 换掉它。`pytest.ini` 不用改（见 Architecture）。和 `torch` 比较的测试用 CPU，两个版本的 `torch`（2.12.0 和 2.15.0）都要过。
  - CI 版本的 venv：`/private/tmp/p8d-t215`，它是指向 `.superpowers/sdd/ci-venv` 的符号链接；不在时用 `ln -sfn "$PWD/.superpowers/sdd/ci-venv" /private/tmp/p8d-t215` 重建，不要改这个 venv。每个任务的完整检查也用它跑一遍 `python -m pytest`（它的 `torch` 是 CI 的 2.15.0）；没有就跳过，在报告里说。
  - 做「确认测试抓得住典型的错误」那几步时，先执行 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`，并在命令前加 `PYTHONDONTWRITEBYTECODE=1`。
  - 这几步改的文件都还没提交：恢复要靠备份，**不要用 git 的检出或还原命令恢复文件**，那会把同一任务里其他还没提交的修改也一起冲掉。改之前 `cp <文件> .superpowers/sdd/14c-logs/bak/<文件名>.bak`，看完 `cp` 回来，再用 `cmp` 确认和备份一样。
  - 变异检查和完整检查不要同时跑（AnnotatedCode 在构建时读解法文件），两个变异检查也不要同时跑（它们共用备份）。提交前再清一次 `__pycache__`。
  - 一个变异跑了 5 分钟还没结束就按 PID 停掉，算「抓得住」以外的问题记下来，不要让它一直跑（本计划的库和解法里的循环都有固定的步数，调度的图是 1000 步）。
- **import 路径：** `src/lib/**` 和 `src/components/viz/**` 用相对路径（Vitest 没有 `@/` 别名）；MDX 和 `.astro` 用 `@/`；解法和测试按模块名 import（`from schedules import …`）。
- **内容规则：**
  - 界面和正文用中文，技术术语保留英文。只用公开资料，网站对整个互联网公开。使用包容性用语。
  - 新页面的头部：`reviewed: false`，`updated` 写实施当天（见上面的「日期」）。不用 YAML 锚点和 `<<:` 合并键。被改的已有页面不改 `updated`，也不改 `reviewed`。`reviewed: true` 的页面一页都不改（本计划改的已有页面 mid-training-annealing、sgd-momentum-adam、adamw-weight-decay、muon、scaling-laws、instruction-tuning、rl-scaling 都是 `reviewed: false`；norm-placement、qk-norm 是 `reviewed: true`，不动，新页面也不指过去）。
  - YAML 的普通标量里不能有「空格 + 冒号 + 空格」，也不能以反引号开头（这样的行整行加单引号）。keyPoints 最多 5 条，单引号里的 `'` 写成 `''`；单引号的标量里不能有英文的单引号。
  - `related` 只能指向已经存在的知识点，而且必须双向，最多 8 个。构建检查，`samples.spec.ts` 也查。每个任务结束时都要双向成立。
  - 正文的二级标题只有 `## 直觉`、`## 图示`、`## 推导`、`## 手撕`，按这个顺序。
  - 题目 `id` 用 kebab-case、全站唯一，前缀见 Design decision 2。题目 `type` ∈ 概念 / 对比 / 计算 / 开放 / 手撕。答案是 Markdown + KaTeX。正文和答案都**不用表格**，用列表。
  - 「对比」题题干以「对照本页「图示」一节，」开头；答案里有一条「**在图上看。**」对着图说。
  - 论文的 `year` 用 arXiv 编号的年份，没有 arXiv 号的用 `url` 和发表的年份（博客、代码和文档写读到的那一版的 tag 或日期）。`papers` 按年份排，同一年里 arXiv 条目按 id 排在前面。页面里按 id 引用的论文都进 `papers`，没引用的不进。
  - **2026 年 6 月以后的论文：** 见 Design decision 6。本计划里的内容已经按这个要求写好，照抄即可，不要自行增补数字。
  - keyPoint 写单篇论文的结论时带上 arXiv 号。
  - 全大写缩写（至少两个大写字母）必须已经登记在 `src/data/glossary.ts`，否则构建失败。代码、公式、反引号、链接地址、MDX 组件的属性、论文标题里的不算；头部的 `title`、`summary`、`keyPoints`、`stats` 的 `label` 和题目都要算。连字符连着的名字（`Transformer-XL` 的 `XL`、`SWAN-GPT`）也会被拦下。罗马数字单独写也会被拦下。
  - **写作口径：** 见 Design decision 7。第一次出现的术语写全称；名字放反引号。
  - 措辞（4a 终审）：完整检查里的 `command grep` 查的那几种说法都不要写（Task 1、2 的 grep 里同一行先有「少」后有「倍」也会命中，「多少」也算，同一行里「省」或「慢」后面有「倍」也算；Task 3–5 的 batch-size-noise-scale 有正当的「最少的 2 倍」，那三个任务只查紧跟数和「倍」的「少 N 倍」「省 N 倍」「慢 N 倍」；「至少」「缩小」「乘以」「单作者」都算）；倍数写「是它的 x 倍」；乘法写「乘上 x」；「最多」表示 up to；引用别的页面写「「〈页面标题〉」那一页」，引用本页写「本页「〈节名〉」一节」；不写题目 id；不写「下一题」；正文里的数学符号放进 `$…$`，代码标识符放进反引号；一句话里最多一个全角冒号（页面标题里的冒号也算：一句只引一个带冒号的标题，引用它的那一句里不能再有别的全角冒号；`python3 .superpowers/sdd/10c-logs/colons.py <文件>` 检查）；不写给写作者看的话（规划、作者、计划这类词）；颜色的说法两种主题都成立（写主色、警示色、灰色，不写深浅）；百分数和百分点分清。
  - 公式宽度：1280 宽下不能有被截断的公式；不要用 `\qquad` 把两个式子连成一行，放不下的拆成两个 `$$` 或用 `aligned`；新页面在 390 上不能有滚动的公式，答案里的显示公式要短。
  - 代码块宽度：答案里的代码块和 AnnotatedCode 在 1280 上不能横向滚动（`pre-scroll.mjs` 报 0），注释写短、不要对齐注释，长的一行拆成两行（一行超过约 90 个字符时 AnnotatedCode 在 1280 下就会滚动，`scripts/acwide.mjs` 列出是哪一行）。
  - 维度表（Compare）只有 hyperparameter-transfer 的一张：1280 下余量至少 30px（CI 的字体宽约 1.2%；实测 `cw` 760px、`nat` 711px，余量 49px），390 下表在自己的框里横向滚动、页面不滚动（和 shampoo-soap 的表一样）。
  - MDX 里组件属性不能出现 `>`。正文里 `$…$` 以外不要写 `{`、`}`。`Callout` 的 `type` 只有 `warn`、`ask`、`ok`。
- **代码：**
  - 手撕代码用 `# @step:n 说明`（单独一行，说明里不写全角冒号）、`# @hl:key`、`# @region:main` / `# @endregion` 标记；⚠️ 和 💡 的注释各占一行，放在它解释的那一行代码正上方，守卫放在注释上面。
  - 一个页面里的 `data-hl` key 不重复（见「联动 key」）。
  - 三个解法都只用 NumPy、`math` 和标准库的 `numbers`、`decimal`（守卫判断数和打印数时用）。测试另用 CPU 上的 `torch`：schedules 对 `torch.optim.lr_scheduler` 的 `LambdaLR`、`LinearLR`、`SequentialLR`、`CosineAnnealingLR`，mup_lr 的坐标检查对 float64 的 `torch.optim.Adam`；noise_scale 的测试不用 `torch`。schedule-free 不在 `torch` 里，测试对着 2405.15682 v4 的式 (3)–(5) 逐行照抄的一份和它的性质。三角函数、`exp`、`log`、`sqrt` 的结果在不同的 libm 上最后几位可能不同，测试里和它们比较时写 `rtol=0` 和明确的 `atol`，理由和实测的误差写在注释里；逐个相等只用在整数、2 的幂和按同一个式子算出来的两边。
  - 每个守卫两侧都钉：拒绝的一侧钉报错的整句（`match` 写全），接受的一侧钉边界上的值能过；有 TypeScript 孪生的，两边报同样的话（逐字一样）。
- **图：**
  - 颜色只用 `src/styles/tokens.css` 的变量。文字只用 `--text`、`--text-2`、`--accent`、`--warn-text`。条形上不写字。`tests/unit/contrast.test.ts` 不用改。
  - CSS 只追加到 `src/styles/viz.css` 末尾，不改已有规则。类名前缀见 Design decision 2。
  - 命中路径写成 `.viz-svg .xx__hitline, .viz-svg [data-hl-on] .xx__hitline { … }`（D166），感应线加 `stroke-linecap: round`。点亮时要赢的规则也加 `.viz-svg` 前缀。细的柱子和小格子垫一块透明的矩形、细的线垫一条 12px 的透明粗线、小的圆垫一个透明的大圆接指针；看起来能点、其实没有响应的元素设 `pointer-events: none`。点亮时的描边或填充在两种主题下都和不点亮时不一样（D188）。
  - 带 `data-hl` 的 `g` 不要嵌套。SVG 里的文字宽度要实测（`svgfit.mjs`、spec 里的 `expectFiguresFit`）。
  - React 组件里一段文字有变量时用一个模板字符串写成一个文字节点（单元测试查没有注释节点）。
  - 单元测试钉「哪一个是哪一个」（Design decision 8 的第一条）：每条线、每个刻度、每条虚线、每个圆点和圆圈、每个图例对、每个读数的 key 和每个滑块的参数（组件导出的 `XX_PARAMS`）；图下的说明里关于形状的每一句在所有设定上用 lib 核对。读别的库的常数的，用 `vi.doMock` 证明真的在读。
  - E2E 只用 `toHaveText` / `toContainText` / 计数 / 属性 / 计算样式断言，不比较 HTML。手机上用 `tap`。Explorable 用 `hydrate()` 等水合以后再操作。点亮时的样式用真的指针（`hover`，手机上 `tap`）点亮以后查，两种主题各查一遍（Design decision 8）。
  - 测试要能区分方案：每个任务的「确认测试抓得住典型的错误」一步写了换一种实现时应该失败的测试（brief 点名的几种都在：预热差一步（第一步是 0 而不是 $\eta_{\max}/W$，或晚一步到峰值）；余弦不加终点或加了两次、半个周期写错、从第 0 步而不是从预热结束量起；WSD 的衰减比例或形状换了（线性、$1-\sqrt{\cdot}$、余弦）、衰减早一步或晚一步开始；线性降到 0 的终点不是 0；每种调度逐步对 `torch` 2.12.0、2.15.0 的 `LambdaLR`、`SequentialLR`、`CosineAnnealingLR` 拼出来的调度；schedule-free 的 $\beta$ 和 $1-\beta$ 对调、梯度在 $x$ 或 $z$ 上算、$c_{t+1}$ 写成 $1/t$ 或常数、评估用 $y$、原地改输入；二次函数的 $(1-\eta h)^2$ 写成 $(1-\eta h)$、噪声项少乘 $\eta^2$、不动点的 $2h - \eta h^2$ 被随手化简、最平的方向的进展不跟 $\sum\eta_t$ 成正比；噪声尺度的 $B_{\text{small}}$ 和 $B_{\text{big}}$ 对调、无偏估计的分母写错、$\operatorname{tr}\Sigma$ 和 $\lvert G\rvert^2$ 对调、$S = S_{\min}(1 + B_{\text{noise}}/B)$ 和 $E = E_{\min}(1 + B/B_{\text{noise}})$ 对调、$B = B_{\text{crit}}$ 时的 2 倍、线性和平方根规则对调；μP 的隐藏层的 Adam 学习率按 $1/m_w$ 缩和嵌入的对调、Adam 用了 SGD 的规则、输出层的乘子丢掉、CompleteP 的 $1/L$ 写成 $1/\sqrt L$、比例 $B/(\eta\lambda D)$ 的 $B$ 和 $D$ 对调、坐标检查换了种子或宽度以后单调性不再成立（固定种子，断言写死）；图里每一条线、每一段、开关的每一档、图例对、读数的 key、读数行的次序、滑块的名字、范围、初值和写法的对调，守卫两侧的放宽和收紧，点亮时的线宽、颜色和填充一样、变淡，少一个 `\u00a0`）。
  - 每张图和表都要在 1280×800 和 390×844 下、亮色和暗色主题下各看一遍（Task 2、4、5 第 13 步的「人工看一遍」）。
- **修改已有文件：** 每处修改都写成「原文 / 改成」两个代码块。原文在文件里恰好出现一次，可能只是一行里的一段；代码块末尾的换行只是排版，不算在原文里。用编辑工具做精确替换，不要凭印象重写整段。「末尾追加（前面空一行）」是在文件末尾先加一个空行，再加代码块的内容和一个换行。本计划开始以前就有的原文对不上时，按「依赖已有页面的原文」一节处理。
- **网址：** 线上地址是 `/llm-knowledge/<module>/<id>/`，本地 preview 的 base 是 `/`。E2E 里写相对路径（`optimization/lr-schedules/`）。
- **分支与提交：** 在 `plan-14c-optimizers` 分支上工作（控制方从 `main` 建），每个任务一个提交，提交信息逐字使用任务里给的。`git add` 只加任务里列出的文件（不要 `git add -A`）。git 的用户名和 noreply 邮箱已经配好，不要改 git config。不要 push、不要合并，由控制方合并和部署。
- **评审快照：** 评审要拷一份树时，`node_modules` 用 `cp -cR` 克隆，不要软链，并删掉 `node_modules/.astro`；同时跑的两个评审用不同端口。

---

---

## File Structure

| 文件 | 职责 | 任务 |
|---|---|---|
| `src/lib/lr-schedule.ts`、`src/components/viz/LrScheduleExplorer.tsx`、`tests/unit/lr-schedule.test.tsx`（新） | 四种调度、带噪声的二次函数上 loss 的期望（均值和方差的精确递推）、读数和几何，lr-schedules 的 Explorable（读 `src/lib/anneal-recipes.ts` 的 `AN_WARMUP`、`AN_FLOOR`、`AN_DECAY`） | 1 |
| `src/styles/viz.css`（末尾追加） | `lsx__`、`bnx__` 各一节 | 1、3 |
| `solutions/optimization/schedules.py` + `test_schedules.py`（新） | 三种调度、schedule-free SGD、二次函数的递推、图的孪生（纯 Python 和 NumPy，必做；测试对 `torch` 2.12.0、2.15.0 的 `LambdaLR`、`LinearLR`、`SequentialLR`、`CosineAnnealingLR`） | 2 |
| `src/content/topics/optimization/lr-schedules.mdx`、`tests/e2e/lr-schedules.spec.ts`（新） | 知识点内容和 E2E；模块的第七页 | 2 |
| mid-training-annealing 的 MDX 和 spec（Task 2） | 两句「留给以后讲优化的模块」改成指向 lr-schedules；spec 的 `WSD` 详解断言改成指向 lr-schedules（`related` 不变） | 2 |
| sgd-momentum-adam、adamw-weight-decay 的 MDX 和 spec（Task 2） | 「直觉」里指向 lr-schedules 的一句和 `related` | 2 |
| `src/data/glossary.ts`（Task 2） | `WSD` 的 `topic` 改到 lr-schedules，`desc` 不动 | 2 |
| `tests/e2e/optimizer-memory.spec.ts`（Task 2） | 不再钉首页卡片 | 2 |
| `src/lib/noise-scale.ts`、`src/components/viz/NoiseScaleExplorer.tsx`、`tests/unit/noise-scale.test.tsx`（新） | 步数–样本数的双曲线、两条换 batch 的规则、读数和几何，batch-size-noise-scale 的 Explorable | 3 |
| `solutions/optimization/noise_scale.py` + `test_noise_scale.py`（新） | 两种 batch 的噪声尺度估计、指数移动平均的比值、$B_{\text{simple}}$、步数和样本数、换 batch 的学习率和 $\beta_2$、图的孪生（NumPy，必做） | 4 |
| `src/content/topics/optimization/batch-size-noise-scale.mdx`、`tests/e2e/batch-size-noise-scale.spec.ts`（新） | 知识点内容和 E2E；模块的第八页 | 4 |
| lr-schedules、adamw-weight-decay 的 MDX 和 spec（Task 4） | 指向 batch-size-noise-scale 的句子和两页的 `related`；lr-schedules 的 spec 不再钉首页卡片 | 4 |
| `solutions/optimization/mup_lr.py` + `test_mup_lr.py`（新） | 深度的规则、三种参数化的规则、按比例 $B/(\eta\lambda D)$ 定 weight decay、固定种子的坐标检查（NumPy，可选；坐标检查对 float64 的 `torch.optim.Adam`） | 5 |
| `src/content/topics/optimization/hyperparameter-transfer.mdx`、`tests/e2e/hyperparameter-transfer.spec.ts`（新） | 知识点内容（`Compare` 表）和 E2E；模块的第九页 | 5 |
| adamw-weight-decay、muon、lr-schedules、batch-size-noise-scale 的 MDX 和 spec，scaling-laws、instruction-tuning、rl-scaling 的 MDX（Task 5） | 指向 hyperparameter-transfer 的句子（scaling-laws 那一处也指向 batch-size-noise-scale，instruction-tuning 那一处也指向 lr-schedules）和前四页的 `related`（后三页的 `related` 不动）；batch-size-noise-scale 的 spec 不再钉首页卡片 | 5 |
| `README.md` | 图组件清单（Task 1、3）、联动 key（Task 2、4）、手撕代码清单（Task 2、4、5） | 1–5 |

## Tasks

### Task 1: lr-schedules 的 Explorable（`LrScheduleExplorer`）

**推荐模型：** standard（三个新文件照抄；CSS 末尾追加；README 一处按原文替换）

**Files:**
- Create: `src/lib/lr-schedule.ts`、`src/components/viz/LrScheduleExplorer.tsx`、`tests/unit/lr-schedule.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `lsx__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`Explorable`、`Board`、全站的联动高亮（和 14b 的 `NewtonSchulzExplorer` 一样的用法）；`src/lib/anneal-recipes.ts` 的 `AN_WARMUP`（0.02）、`AN_FLOOR`（0.1）、`AN_DECAY`（0.2），只读，不改它的导出（mid-training-annealing 的图用的是同一组数）。
- Produces：
  - `src/lib/lr-schedule.ts`：调度 `LsKind`、`LS_KINDS`（`const`、`cos`、`wsd`、`lin`）、`LS_NAMES`（常数、余弦、WSD、线性降到 0）；设定 `LS_T`（1000）、`LS_WARMUP`（`Math.round(AN_WARMUP * LS_T)`，20 步）、`LS_FLOOR`（`AN_FLOOR`，余弦降到峰值的 10%）、`LS_DECAYS`（`[100, 200, 300, 500]`）、`LS_NOISES`（`[0, 0.004, 0.02, 0.1]`）、`LS_CURV`（5 个方向的曲率 $2^{-1}, 2^{-3}, \dots, 2^{-9}$）、`LS_INIT`（`{ d: LS_DECAYS.indexOf(Math.round(AN_DECAY * LS_T)), s: 2 }`：衰减段 200 步、$\sigma^2 = 0.02$）；`lsLr(kind, t, d)`（第 $t$ 步的学习率，按峰值归一化：预热 $(t+1)/W$，常数 1，余弦从预热结束量起降到 `LS_FLOOR`，WSD 在最后 $d$ 步线性降到 0，线性降到 0 是 $(T - t)/(T - W)$）、`lsNqm(lrs, s2)`（任意一串学习率在二次函数上的 loss 的期望：每个方向的均值 $m \leftarrow (1-\eta h)m$、方差 $v \leftarrow (1-\eta h)^2v + \eta^2\sigma^2h$，返回逐步的 `loss`、最后的 `bias`、`noise` 和面积 `area`，都除以起点的 loss）、`lsRun(kind, d, s2)`、`lsFmt`（三位有效数字，`\u00a0×\u00a010` 加上标的指数，0 写成 0）、`lsAreaFmt`（最多两位小数，去掉末尾的 0）、`lsDecayLabel`（「200\u00a0步（20%）」）、`lsReadouts(di, si)`（每种调度一行：`loss`、`bias`、`noise`、`area`）；几何 `LSX`、`lsxL`、`lsxR`、`lsxY`、`lsxE`、`lsCurveL(kind, d)`（199 个点）、`lsCurveR(kind, d, s2)`（201 个点，返回 `[步数, 以 10 为底的对数]`）。坏的参数抛整句（调度不是四种之一，步数不是 0 到 1000 的整数，衰减段、噪声不是四档之一，学习率不在 $[0, 1]$，噪声不是非负的有限数，空的学习率序列，读数和面积出了范围，滑块的档不是 0 到 3 的整数，坐标出了画板的范围）。
  - `src/components/viz/LrScheduleExplorer.tsx`：命名导出 `LrSchedulePlot({ di, si })`、默认导出 `LrScheduleExplorer`（页面里用 `client:visible`），两个滑块的参数导出成 `LS_PARAMS`（单元测试逐个核对名字、范围、初值和每一档的写法）。滑块的 key 是 `d`、`s`，名字是「WSD 的衰减段」「梯度噪声 σ²」。
  - 联动 key：`const`、`cos`、`wsd`、`lin`（每种调度左边的学习率曲线、右边的 loss 曲线和它的一行读数）。读数行按 `LS_KINDS` 的次序（常数、余弦、WSD、线性降到 0），画的次序是常数、余弦、线性降到 0、WSD。Task 2 的解法给 `cos`、`wsd`、`lin` 各挂一行代码，`const` 不挂。
  - 类名（Task 2 的 E2E 用）：`lsx`（`data-d`、`data-s`）、`lsx__title`、`lsx__frame`、`lsx__grid`、`lsx__ytick`、`lsx__tick`、`lsx__guide`、`lsx__sched`（`--const`、`--cos`、`--wsd`、`--lin`）、`lsx__hitline`、`lsx__curve`（同上）、`lsx__key`、`lsx__pair`（四种调度和 `--guide`）、`lsx__swatch`、`lsx__name`、`lsx__read`、`lsx__row-read`、`lsx__note`，读数的 `b[data-v]`（每种调度的 `-loss`、`-bias`、`-noise`、`-area`）。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/lr-schedule.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it, vi } from 'vitest';
import LrScheduleExplorer, { LS_PARAMS, LrSchedulePlot } from '../../src/components/viz/LrScheduleExplorer';
import { AN_DECAY, AN_FLOOR, AN_WARMUP } from '../../src/lib/anneal-recipes';
import { LS_CURV, LS_DECAYS, LS_FLOOR, LS_INIT, LS_KINDS, LS_NAMES, LS_NOISES, LS_T, LS_WARMUP, LSX, lsAreaFmt, lsCurveL, lsCurveR, lsDecayLabel, lsFmt, lsLr, lsNqm, lsReadouts, lsRun, lsxE, lsxL, lsxR, lsxY, type LsKind } from '../../src/lib/lr-schedule';

const render = (di: number, si: number) => renderToStaticMarkup(<LrSchedulePlot di={di} si={si} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const S = '\u00a0×\u00a010';
// 每一档噪声、四档衰减段的读数：每种调度写成 loss/偏差/噪声/面积，按常数、余弦、WSD、线性降到 0 排
const TABLE = [
  [
    `6.10${S}⁻⁵/6.10${S}⁻⁵/0/990.5 3.44${S}⁻⁴/3.44${S}⁻⁴/0/549.95 7.40${S}⁻⁵/7.40${S}⁻⁵/0/941 4.18${S}⁻⁴/4.18${S}⁻⁴/0/501`,
    `6.10${S}⁻⁵/6.10${S}⁻⁵/0/990.5 3.44${S}⁻⁴/3.44${S}⁻⁴/0/549.95 9.00${S}⁻⁵/9.00${S}⁻⁵/0/891 4.18${S}⁻⁴/4.18${S}⁻⁴/0/501`,
    `6.10${S}⁻⁵/6.10${S}⁻⁵/0/990.5 3.44${S}⁻⁴/3.44${S}⁻⁴/0/549.95 1.09${S}⁻⁴/1.09${S}⁻⁴/0/841 4.18${S}⁻⁴/4.18${S}⁻⁴/0/501`,
    `6.10${S}⁻⁵/6.10${S}⁻⁵/0/990.5 3.44${S}⁻⁴/3.44${S}⁻⁴/0/549.95 1.62${S}⁻⁴/1.62${S}⁻⁴/0/741 4.18${S}⁻⁴/4.18${S}⁻⁴/0/501`,
  ],
  [
    `2.59${S}⁻³/6.10${S}⁻⁵/2.53${S}⁻³/990.5 5.63${S}⁻⁴/3.44${S}⁻⁴/2.19${S}⁻⁴/549.95 4.34${S}⁻⁴/7.40${S}⁻⁵/3.60${S}⁻⁴/941 5.34${S}⁻⁴/4.18${S}⁻⁴/1.16${S}⁻⁴/501`,
    `2.59${S}⁻³/6.10${S}⁻⁵/2.53${S}⁻³/990.5 5.63${S}⁻⁴/3.44${S}⁻⁴/2.19${S}⁻⁴/549.95 3.47${S}⁻⁴/9.00${S}⁻⁵/2.57${S}⁻⁴/891 5.34${S}⁻⁴/4.18${S}⁻⁴/1.16${S}⁻⁴/501`,
    `2.59${S}⁻³/6.10${S}⁻⁵/2.53${S}⁻³/990.5 5.63${S}⁻⁴/3.44${S}⁻⁴/2.19${S}⁻⁴/549.95 3.20${S}⁻⁴/1.09${S}⁻⁴/2.10${S}⁻⁴/841 5.34${S}⁻⁴/4.18${S}⁻⁴/1.16${S}⁻⁴/501`,
    `2.59${S}⁻³/6.10${S}⁻⁵/2.53${S}⁻³/990.5 5.63${S}⁻⁴/3.44${S}⁻⁴/2.19${S}⁻⁴/549.95 3.25${S}⁻⁴/1.62${S}⁻⁴/1.63${S}⁻⁴/741 5.34${S}⁻⁴/4.18${S}⁻⁴/1.16${S}⁻⁴/501`,
  ],
  [
    `1.27${S}⁻²/6.10${S}⁻⁵/1.26${S}⁻²/990.5 1.44${S}⁻³/3.44${S}⁻⁴/1.10${S}⁻³/549.95 1.87${S}⁻³/7.40${S}⁻⁵/1.80${S}⁻³/941 9.99${S}⁻⁴/4.18${S}⁻⁴/5.81${S}⁻⁴/501`,
    `1.27${S}⁻²/6.10${S}⁻⁵/1.26${S}⁻²/990.5 1.44${S}⁻³/3.44${S}⁻⁴/1.10${S}⁻³/549.95 1.37${S}⁻³/9.00${S}⁻⁵/1.28${S}⁻³/891 9.99${S}⁻⁴/4.18${S}⁻⁴/5.81${S}⁻⁴/501`,
    `1.27${S}⁻²/6.10${S}⁻⁵/1.26${S}⁻²/990.5 1.44${S}⁻³/3.44${S}⁻⁴/1.10${S}⁻³/549.95 1.16${S}⁻³/1.09${S}⁻⁴/1.05${S}⁻³/841 9.99${S}⁻⁴/4.18${S}⁻⁴/5.81${S}⁻⁴/501`,
    `1.27${S}⁻²/6.10${S}⁻⁵/1.26${S}⁻²/990.5 1.44${S}⁻³/3.44${S}⁻⁴/1.10${S}⁻³/549.95 9.78${S}⁻⁴/1.62${S}⁻⁴/8.16${S}⁻⁴/741 9.99${S}⁻⁴/4.18${S}⁻⁴/5.81${S}⁻⁴/501`,
  ],
  [
    `6.32${S}⁻²/6.10${S}⁻⁵/6.32${S}⁻²/990.5 5.83${S}⁻³/3.44${S}⁻⁴/5.48${S}⁻³/549.95 9.07${S}⁻³/7.40${S}⁻⁵/8.99${S}⁻³/941 3.32${S}⁻³/4.18${S}⁻⁴/2.90${S}⁻³/501`,
    `6.32${S}⁻²/6.10${S}⁻⁵/6.32${S}⁻²/990.5 5.83${S}⁻³/3.44${S}⁻⁴/5.48${S}⁻³/549.95 6.51${S}⁻³/9.00${S}⁻⁵/6.42${S}⁻³/891 3.32${S}⁻³/4.18${S}⁻⁴/2.90${S}⁻³/501`,
    `6.32${S}⁻²/6.10${S}⁻⁵/6.32${S}⁻²/990.5 5.83${S}⁻³/3.44${S}⁻⁴/5.48${S}⁻³/549.95 5.37${S}⁻³/1.09${S}⁻⁴/5.26${S}⁻³/841 3.32${S}⁻³/4.18${S}⁻⁴/2.90${S}⁻³/501`,
    `6.32${S}⁻²/6.10${S}⁻⁵/6.32${S}⁻²/990.5 5.83${S}⁻³/3.44${S}⁻⁴/5.48${S}⁻³/549.95 4.24${S}⁻³/1.62${S}⁻⁴/4.08${S}⁻³/741 3.32${S}⁻³/4.18${S}⁻⁴/2.90${S}⁻³/501`,
  ],
];
const line = (di: number, si: number) => {
  const r = lsReadouts(di, si);
  return LS_KINDS.map((k) => `${r.rows[k].loss}/${r.rows[k].bias}/${r.rows[k].noise}/${r.rows[k].area}`).join(' ');
};
const final = (k: LsKind, d: number, s2: number) => {
  const r = lsRun(k, d, s2);
  return r.bias + r.noise;
};
const order = (d: number, s2: number) => [...LS_KINDS].sort((a, b) => final(a, d, s2) - final(b, d, s2));

describe('four learning-rate schedules on a noisy quadratic', () => {
  it('the settings, the sliders’ start, and the warmup, floor and decay read from anneal-recipes.ts', () => {
    expect(LS_KINDS).toEqual(['const', 'cos', 'wsd', 'lin']);
    expect(LS_NAMES).toEqual({ const: '常数', cos: '余弦', wsd: 'WSD', lin: '线性降到 0' });
    expect([LS_T, LS_WARMUP, LS_FLOOR]).toEqual([1000, 20, 0.1]);
    expect(LS_DECAYS).toEqual([100, 200, 300, 500]);
    expect(LS_NOISES).toEqual([0, 0.004, 0.02, 0.1]);
    expect(LS_CURV).toEqual([2 ** -1, 2 ** -3, 2 ** -5, 2 ** -7, 2 ** -9]);
    expect(LS_INIT).toEqual({ d: 1, s: 2 });
    // mid-training-annealing 的图：预热 2%、余弦降到 10%、WSD 最后 20%；本图的 20 步、0.1、200 步就是它们乘上 1000 步
    expect([AN_WARMUP, AN_FLOOR, AN_DECAY]).toEqual([0.02, 0.1, 0.2]);
    expect(LS_WARMUP).toBe(AN_WARMUP * LS_T);
    expect(LS_FLOOR).toBe(AN_FLOOR);
    expect(LS_DECAYS[LS_INIT.d]).toBe(AN_DECAY * LS_T);
  });

  it('a different anneal-recipes.ts moves the warmup, the cosine floor and the decay the slider starts at', async () => {
    vi.resetModules();
    vi.doMock('../../src/lib/anneal-recipes', () => ({ AN_WARMUP: 0.05, AN_FLOOR: 0.25, AN_DECAY: 0.3 }));
    const m = await import('../../src/lib/lr-schedule');
    expect([m.LS_WARMUP, m.LS_FLOOR, m.LS_INIT.d]).toEqual([50, 0.25, 2]);
    expect([m.lsLr('cos', 0, 300), m.lsLr('cos', 49, 300), m.lsLr('cos', 1000, 300), m.lsLr('lin', 525, 300)]).toEqual([0.02, 1, 0.25, 0.5]);
    vi.doUnmock('../../src/lib/anneal-recipes');
    vi.resetModules();
  });

  it('every schedule warms up linearly over 20 steps, then each takes its own shape', () => {
    for (const k of LS_KINDS) {
      expect(lsLr(k, 0, 200)).toBe(0.05);
      expect(lsLr(k, 9, 200)).toBe(0.5);
      expect(lsLr(k, 19, 200)).toBe(1);
      expect(lsLr(k, 20, 200)).toBe(1);
    }
    expect([0, 500, 999, 1000].map((t) => lsLr('const', t, 200))).toEqual([0.05, 1, 1, 1]);
    // 余弦：正中间（第 510 步）是 (1 + 0.1)/2，终点是 0.1，最后一步是 0.1 + 0.9 sin²(π/1960)；cos 在 π/2 处差 6 × 10⁻¹⁷，14 位够，实测三个分别差 0、0、1.4 × 10⁻¹⁷
    expect(lsLr('cos', 510, 200)).toBeCloseTo(0.55, 14);
    expect(lsLr('cos', 1000, 200)).toBeCloseTo(0.1, 15);
    expect(lsLr('cos', 999, 200)).toBeCloseTo(0.1 + 0.9 * Math.sin(Math.PI / 1960) ** 2, 15);
    // WSD：第 T − D 步还是 1，以后每步少 1/D，最后一步是 1/D；只有它跟着 d 变
    for (const d of LS_DECAYS) {
      expect(lsLr('wsd', 999 - d, d)).toBe(1);
      expect(lsLr('wsd', 1000 - d, d)).toBe(1);
      expect(lsLr('wsd', 1001 - d, d)).toBe((d - 1) / d);
      expect(lsLr('wsd', 999, d)).toBe(1 / d);
      expect(lsLr('wsd', 1000, d)).toBe(0);
      expect(lsLr('cos', 700, d)).toBe(lsLr('cos', 700, 200));
      expect(lsLr('lin', 700, d)).toBe(lsLr('lin', 700, 200));
    }
    // 线性降到 0：预热结束时是 1，正中间（第 510 步）是 0.5，最后一步是 1/980
    expect([lsLr('lin', 510, 200), lsLr('lin', 999, 200), lsLr('lin', 1000, 200)]).toEqual([0.5, 1 / 980, 0]);
  });

  it('the guards of the schedule, on both sides', () => {
    for (const bad of ['', 'cosine', 'WSD']) expect(() => lsLr(bad as LsKind, 0, 200)).toThrow(`the schedule is one of const, cos, wsd, lin, got ${bad}`);
    for (const bad of [-1, 1001, 2.5, NaN]) expect(() => lsLr('cos', bad, 200)).toThrow(`the step is an integer in [0, 1000], got ${bad}`);
    for (const bad of [0, 150, 1000, NaN]) expect(() => lsLr('wsd', 500, bad)).toThrow(`the decay length is one of 100, 200, 300, 500, got ${bad}`);
    expect(lsLr('lin', 0, 100)).toBe(0.05);
    expect(lsLr('lin', 1000, 500)).toBe(0);
  });

  it('the recursion: a constant learning rate gives m = qⁿ and v = ησ²(1 − q²ⁿ)/(2 − ηh) in every direction', () => {
    const n = 300;
    const e = 0.75;
    const s2 = 0.04;
    const r = lsNqm(Array(n).fill(e), s2);
    const L0 = LS_CURV.reduce((s, h) => s + h, 0) / 2;
    const bias = LS_CURV.reduce((s, h) => s + (h * (1 - e * h) ** (2 * n)) / 2, 0) / L0;
    const noise = LS_CURV.reduce((s, h) => s + (h * ((e * s2) / (2 - e * h)) * (1 - (1 - e * h) ** (2 * n))) / 2, 0) / L0;
    // 逐步递推和闭式差几个 ulp 的累积：300 步以后相对误差在 10⁻¹³ 以内，实测偏差差 1.1 × 10⁻¹⁶、噪声差 2.2 × 10⁻¹⁶
    expect(Math.abs(r.bias / bias - 1)).toBeLessThan(1e-13);
    expect(Math.abs(r.noise / noise - 1)).toBeLessThan(1e-13);
    expect(r.loss).toHaveLength(n + 1);
    expect(r.loss[0]).toBe(1);
    expect(r.loss[n]).toBe(r.bias + r.noise);
    expect(r.area).toBe(225);
    // 一步：每个方向的均值乘上 1 − ηh，方差是 η²σ²h
    const one = lsNqm([0.5], 0.1);
    expect(one.bias).toBeCloseTo(LS_CURV.reduce((s, h) => s + (h * (1 - 0.5 * h) ** 2) / 2, 0) / L0, 15);
    expect(one.noise).toBeCloseTo(LS_CURV.reduce((s, h) => s + (h * 0.025 * h) / 2, 0) / L0, 15);
    // 没有噪声时没有方差；学习率是 0 时什么都不动
    expect(lsNqm(Array(50).fill(1), 0).noise).toBe(0);
    expect(lsNqm(Array(50).fill(0), 0.1)).toEqual({ loss: Array(51).fill(1), bias: 1, noise: 0, area: 0 });
    expect(() => lsNqm([], 0.1)).toThrow('at least one step');
    for (const bad of [-0.01, 1.01, NaN, Infinity]) expect(() => lsNqm([0.5, bad], 0.1)).toThrow(`a learning rate in [0, 1], got ${bad}`);
    for (const bad of [-1e-9, NaN, Infinity]) expect(() => lsNqm([0.5], bad)).toThrow(`the noise must be a non-negative finite number, got ${bad}`);
    expect(lsNqm([1, 0], 0).loss).toHaveLength(3);
  });

  it('the areas: 990.5, 549.95, 1000 − D/2 + 0.5 − 10 + 0.5 for WSD, and 501', () => {
    // 预热 20 步的面积是 (1 + 2 + … + 20)/20 = 10.5；余弦再加 0.1 · 980 + 0.45 · 981（cos 在 0 到 π 上 980 个等分点的和是 1）
    // 1000 个分数相加有舍入：9 位（5 × 10⁻¹⁰）够，实测最多差 2.3 × 10⁻¹³（余弦）
    expect(lsRun('const', 200, 0).area).toBeCloseTo(990.5, 9);
    expect(lsRun('cos', 200, 0).area).toBeCloseTo(549.95, 9);
    expect(lsRun('lin', 200, 0).area).toBeCloseTo(501, 9);
    for (const d of LS_DECAYS) expect(lsRun('wsd', d, 0).area).toBeCloseTo(10.5 + 980 - d + (d + 1) / 2, 9);
    expect(['const', 'cos', 'wsd', 'lin'].map((k) => lsAreaFmt(lsRun(k as LsKind, 200, 0.02).area))).toEqual(['990.5', '549.95', '891', '501']);
  });

  it('the readouts at every setting, none near a rounding midpoint', () => {
    for (let si = 0; si < 4; si++) expect([0, 1, 2, 3].map((di) => line(di, si))).toEqual(TABLE[si]);
    expect(lsReadouts(1, 2).decay).toBe('200\u00a0步（20%）');
    expect([0, 1, 2, 3].map(lsDecayLabel)).toEqual(['100\u00a0步（10%）', '200\u00a0步（20%）', '300\u00a0步（30%）', '500\u00a0步（50%）']);
    expect([0, 1, 2, 3].map((si) => lsReadouts(1, si).noise)).toEqual(['0', '0.004', '0.02', '0.1']);
    for (const bad of [-1, 4, 0.5, NaN]) {
      expect(() => lsReadouts(bad, 2)).toThrow(`the decay switch is an integer in [0, 3], got ${bad}`);
      expect(() => lsDecayLabel(bad)).toThrow(`the decay switch is an integer in [0, 3], got ${bad}`);
      expect(() => lsReadouts(1, bad)).toThrow(`the noise switch is an integer in [0, 3], got ${bad}`);
    }
    for (const bad of [0.01, -0.02, NaN]) expect(() => lsRun('cos', 200, bad)).toThrow(`the noise is one of 0, 0.004, 0.02, 0.1, got ${bad}`);
    // 三位有效数字：每个非零的读数离进位的中点都在末位的 0.02 以外（最近的是噪声 0.004、衰减 100 步时线性降到 0 的 5.3447 × 10⁻⁴，差末位的 0.026）
    for (const d of LS_DECAYS)
      for (const s2 of LS_NOISES)
        for (const k of LS_KINDS) {
          const r = lsRun(k, d, s2);
          for (const x of [r.bias, r.noise, r.bias + r.noise]) {
            if (x === 0) continue;
            const f = ((x / 10 ** Math.floor(Math.log10(x))) * 100) % 1;
            expect(Math.abs(f - 0.5)).toBeGreaterThan(0.02);
          }
          expect(r.bias + r.noise).toBeLessThan(0.1);
        }
  });

  it('which schedule ends lowest at each noise level (the orders the page quotes)', () => {
    // 没有噪声时面积最大的常数最好；噪声 0.004 时 WSD 最好；0.02 时线性降到 0 最好，WSD 第二，衰减段到 500 步时 WSD 比它还低；0.1 时依次是线性降到 0、余弦、WSD
    expect(order(200, 0)).toEqual(['const', 'wsd', 'cos', 'lin']);
    expect(order(200, 0.004)).toEqual(['wsd', 'lin', 'cos', 'const']);
    expect(order(200, 0.02)).toEqual(['lin', 'wsd', 'cos', 'const']);
    expect(order(100, 0.02)).toEqual(['lin', 'cos', 'wsd', 'const']);
    expect(order(500, 0.02)).toEqual(['wsd', 'lin', 'cos', 'const']);
    expect(order(200, 0.1)).toEqual(['lin', 'cos', 'wsd', 'const']);
    expect(order(500, 0.1)).toEqual(['lin', 'wsd', 'cos', 'const']);
    // 有噪声时常数总是最差，偏差总是最小（面积最大）；线性降到 0 的偏差总是最大、噪声总是最小
    for (const d of LS_DECAYS)
      for (const s2 of LS_NOISES.slice(1)) {
        expect(order(d, s2)[3]).toBe('const');
        const b = LS_KINDS.map((k) => lsRun(k, d, s2).bias);
        const n = LS_KINDS.map((k) => lsRun(k, d, s2).noise);
        expect(Math.min(...b)).toBe(b[0]);
        expect(Math.max(...b)).toBe(b[3]);
        expect(Math.min(...n)).toBe(n[3]);
      }
    // 默认（衰减 200 步、噪声 0.02）：常数是线性降到 0 的 12.7 倍
    expect(final('const', 200, 0.02) / final('lin', 200, 0.02)).toBeCloseTo(12.7, 1);
  });

  it('the readout format: three significant digits with no-break spaces, 0 as 0; areas with at most two decimals', () => {
    expect([0.0126, 9.99e-4, 6.099e-5, 0.0999, 1e-3, 0].map(lsFmt)).toEqual([`1.26${S}⁻²`, `9.99${S}⁻⁴`, `6.10${S}⁻⁵`, `9.99${S}⁻²`, `1.00${S}⁻³`, '0']);
    expect(lsFmt(0.09999)).toBe(`1.00${S}⁻¹`);
    for (const bad of [-1e-9, 0.1, 1, NaN, Infinity]) expect(() => lsFmt(bad)).toThrow(`a value in [0, 0.1), got ${bad}`);
    expect([990.5, 549.9500000000003, 740.9999999999999, 501.00000000000006, 0, 1000].map(lsAreaFmt)).toEqual(['990.5', '549.95', '741', '501', '0', '1000']);
    for (const bad of [-0.01, 1000.01, NaN]) expect(() => lsAreaFmt(bad)).toThrow(`an area in [0, 1000], got ${bad}`);
  });

  it('the two curves: 199 points of the learning rate and 201 points of the loss', () => {
    const l = lsCurveL('wsd', 200);
    expect(l).toHaveLength(199);
    expect(l.slice(0, 3)).toEqual([
      [0, 0.05],
      [19, 1],
      [20, 1],
    ]);
    expect(l.find(([t]) => t === 800)).toEqual([800, 1]);
    expect(l.find(([t]) => t === 900)).toEqual([900, 0.5]);
    expect(l[198]).toEqual([1000, 0]);
    const r = lsCurveR('lin', 200, 0.02);
    expect(r).toHaveLength(201);
    expect(r[0]).toEqual([0, 0]);
    expect(r[200]).toEqual([1000, Math.log10(final('lin', 200, 0.02))]);
    expect(r[100]).toEqual([500, Math.log10(lsRun('lin', 200, 0.02).loss[500])]);
    // 每条 loss 的曲线都在纵轴的 10⁻⁵ 到 1 里：最低的是没有噪声时的常数，6.1 × 10⁻⁵
    for (const k of LS_KINDS)
      for (const d of LS_DECAYS)
        for (const s2 of LS_NOISES) {
          const ys = lsCurveR(k, d, s2).map(([, e]) => e);
          expect(Math.max(...ys)).toBe(0);
          expect(Math.min(...ys)).toBeGreaterThan(-4.3);
        }
  });
});

describe('LrSchedulePlot', () => {
  it('the geometry helpers, with their guards and the layout', () => {
    expect([0, 500, 800, 1000].map(lsxL)).toEqual([30, 105, 150, 180]);
    expect([0, 500, 800, 1000].map(lsxR)).toEqual([230, 308, 354.8, 386]);
    expect([0, 0.5, 1].map(lsxY)).toEqual([146, 84, 22]);
    expect([0, -2, -4, -5].map(lsxE)).toEqual([22, 71.6, 121.2, 146]);
    for (const bad of [-1, 1001, NaN]) {
      expect(() => lsxL(bad)).toThrow(`a step in [0, 1000], got ${bad}`);
      expect(() => lsxR(bad)).toThrow(`a step in [0, 1000], got ${bad}`);
    }
    for (const bad of [-0.01, 1.01, NaN]) expect(() => lsxY(bad)).toThrow(`a learning rate in [0, 1], got ${bad}`);
    for (const bad of [-5.01, 0.01, NaN]) expect(() => lsxE(bad)).toThrow(`an exponent in [-5, 0], got ${bad}`);
    // 左边横轴的「1000」（9px，约宽 20）的右端离右边纵轴的「10⁻⁴」（约宽 15）的左端还有 10 以上；右边的「1000」离画板的右边还有 4
    expect(LSX.LX + LSX.LW + 10 + 10 + 15 + 3).toBeLessThanOrEqual(LSX.RX);
    expect(LSX.RX + LSX.RW + 10 + 4).toBeLessThanOrEqual(LSX.W);
    // 刻度的字框（9px，约高 10.8）在框的下面；横轴的名字比刻度低 12；图例和横轴的名字隔 16 以上，图例的字框离画板的下边还要 2
    expect(LSX.TICK_Y - 9).toBeGreaterThan(LSX.PY + LSX.PH);
    expect(LSX.NAME_Y - LSX.TICK_Y).toBeGreaterThanOrEqual(12);
    expect(LSX.LEGEND_Y - LSX.NAME_Y).toBeGreaterThanOrEqual(16);
    expect(LSX.LEGEND_Y + 2.7 + 2).toBeLessThanOrEqual(LSX.H);
  });

  it('the frames, the grid, the ticks, the titles and the guide at T − D', () => {
    const h = render(1, 2);
    expect(h).toContain('<text class="lsx__title" x="30" y="16">学习率（峰值是 1）</text><text class="lsx__title" x="230" y="16">loss 的期望（对数刻度）</text>');
    expect(h).toContain('<rect class="lsx__frame" x="30" y="22" width="150" height="124"></rect><line class="lsx__grid" x1="30" y1="84" x2="180" y2="84"></line>');
    expect(h).toContain('<rect class="lsx__frame" x="230" y="22" width="156" height="124"></rect><line class="lsx__grid" x1="230" y1="71.6" x2="386" y2="71.6"></line><line class="lsx__grid" x1="230" y1="121.2" x2="386" y2="121.2"></line>');
    expect([...h.matchAll(/class="lsx__ytick" x="([^"]+)" y="([^"]+)" text-anchor="end">([^<]*)</g)].map((m) => `${m[3]}@${m[1]},${m[2]}`)).toEqual(['0@27,149', '0.5@27,87', '1@27,25', '1@227,25', '10⁻²@227,74.6', '10⁻⁴@227,124.2']);
    expect([...h.matchAll(/class="lsx__tick" x="([^"]+)" y="([^"]+)" text-anchor="middle">([^<]*)</g)].map((m) => `${m[3]}@${m[1]},${m[2]}`)).toEqual([
      '0@30,157',
      '500@105,157',
      '1000@180,157',
      '0@230,157',
      '500@308,157',
      '1000@386,157',
      '步数 t@105,169',
      '步数 t@308,169',
    ]);
    // 虚线在第 T − D 步：衰减 200 步时在第 800 步，500 步时在第 500 步
    expect(h).toContain('<line class="lsx__guide" x1="150" y1="22" x2="150" y2="146"></line><line class="lsx__guide" x1="354.8" y1="22" x2="354.8" y2="146"></line>');
    expect(render(3, 2)).toContain('<line class="lsx__guide" x1="105" y1="22" x2="105" y2="146"></line><line class="lsx__guide" x1="308" y1="22" x2="308" y2="146"></line>');
    expect(render(0, 0)).toContain('<line class="lsx__guide" x1="165" y1="22" x2="165" y2="146"></line><line class="lsx__guide" x1="370.4" y1="22" x2="370.4" y2="146"></line>');
  });

  it('each schedule is one group with its two curves, drawn as const, cos, lin, wsd', () => {
    const L = (k: LsKind, d: number) => lsCurveL(k, d).map(([t, y]) => `${lsxL(t)},${lsxY(y)}`).join(' ');
    const R = (k: LsKind, d: number, s2: number) => lsCurveR(k, d, s2).map(([t, e]) => `${lsxR(t)},${lsxE(e)}`).join(' ');
    for (const [di, si] of [[1, 2], [0, 0], [3, 3], [2, 1]]) {
      const d = LS_DECAYS[di];
      const s2 = LS_NOISES[si];
      const groups = (['const', 'cos', 'lin', 'wsd'] as const)
        .map((k) => `<g class="lsx__sched lsx__sched--${k}" data-hl="${k}"><polyline class="lsx__hitline" points="${L(k, d)}"></polyline><polyline class="lsx__curve lsx__curve--${k}" points="${L(k, d)}"></polyline><polyline class="lsx__hitline" points="${R(k, d, s2)}"></polyline><polyline class="lsx__curve lsx__curve--${k}" points="${R(k, d, s2)}"></polyline></g>`)
        .join('');
      expect(render(di, si)).toContain(`></line>${groups}<g class="lsx__key">`);
    }
    // 几个点：WSD 的第 900 步是 0.5，余弦的终点是 0.1；loss 从 1 出发，线性降到 0 在默认设定下终点是 9.99 × 10⁻⁴
    expect(L('wsd', 200).split(' ')).toContain('165,84');
    expect(L('cos', 200).split(' ').at(-1)).toBe('180,133.6');
    expect(R('lin', 200, 0.02).split(' ')[0]).toBe('230,22');
    expect(R('lin', 200, 0.02).split(' ').at(-1)).toBe(`386,${lsxE(Math.log10(final('lin', 200, 0.02)))}`);
    expect(lsxE(Math.log10(final('lin', 200, 0.02)))).toBe(96.41);
  });

  it('the legend pairs, and each key on one figure group and one readout row', () => {
    const h = render(1, 2);
    expect(h).toContain(
      '<g class="lsx__key"><g class="lsx__pair lsx__pair--const"><line class="lsx__swatch lsx__curve lsx__curve--const" x1="4" y1="186" x2="16" y2="186"></line><text class="lsx__name" x="20" y="189">常数</text></g><g class="lsx__pair lsx__pair--cos"><line class="lsx__swatch lsx__curve lsx__curve--cos" x1="56" y1="186" x2="68" y2="186"></line><text class="lsx__name" x="72" y="189">余弦</text></g><g class="lsx__pair lsx__pair--wsd"><line class="lsx__swatch lsx__curve lsx__curve--wsd" x1="108" y1="186" x2="120" y2="186"></line><text class="lsx__name" x="124" y="189">WSD</text></g><g class="lsx__pair lsx__pair--lin"><line class="lsx__swatch lsx__curve lsx__curve--lin" x1="160" y1="186" x2="172" y2="186"></line><text class="lsx__name" x="176" y="189">线性降到 0</text></g><g class="lsx__pair lsx__pair--guide"><line class="lsx__swatch lsx__guide" x1="250" y1="182" x2="250" y2="190"></line><text class="lsx__name" x="256" y="189">WSD 开始衰减</text></g></g>',
    );
    for (const [di, si] of [[1, 2], [0, 0], [3, 3]]) {
      const r = render(di, si);
      for (const key of LS_KINDS) expect(count(r, new RegExp(`data-hl="${key}"`, 'g'))).toBe(2);
      expect(count(r, /data-hl=/g)).toBe(8);
      expect(count(r, /class="lsx__hitline"/g)).toBe(8);
      expect(count(r, /class="lsx__guide"/g)).toBe(2);
      expect(r).not.toContain('<!--');
    }
  });

  it('the readout rows carry their keys and the numbers, and the aria-label says the same', () => {
    const h = render(1, 2);
    expect(['const-loss', 'cos-loss', 'wsd-loss', 'lin-loss'].map((k) => v(h, k))).toEqual([`1.27${S}⁻²`, `1.44${S}⁻³`, `1.37${S}⁻³`, `9.99${S}⁻⁴`]);
    expect(h).toContain(`<p class="lsx__row-read" data-hl="const">常数：loss <b data-v="const-loss">1.27${S}⁻²</b>（偏差 <b data-v="const-bias">6.10${S}⁻⁵</b>，噪声 <b data-v="const-noise">1.26${S}⁻²</b>），面积 <b data-v="const-area">990.5</b></p>`);
    expect(h).toContain(`<p class="lsx__row-read" data-hl="cos">余弦：loss <b data-v="cos-loss">1.44${S}⁻³</b>（偏差 <b data-v="cos-bias">3.44${S}⁻⁴</b>，噪声 <b data-v="cos-noise">1.10${S}⁻³</b>），面积 <b data-v="cos-area">549.95</b></p>`);
    expect(h).toContain(`<p class="lsx__row-read" data-hl="wsd">WSD：loss <b data-v="wsd-loss">1.37${S}⁻³</b>（偏差 <b data-v="wsd-bias">9.00${S}⁻⁵</b>，噪声 <b data-v="wsd-noise">1.28${S}⁻³</b>），面积 <b data-v="wsd-area">891</b></p>`);
    expect(h).toContain(`<p class="lsx__row-read" data-hl="lin">线性降到 0：loss <b data-v="lin-loss">9.99${S}⁻⁴</b>（偏差 <b data-v="lin-bias">4.18${S}⁻⁴</b>，噪声 <b data-v="lin-noise">5.81${S}⁻⁴</b>），面积 <b data-v="lin-area">501</b></p>`);
    expect([...h.matchAll(/<p class="lsx__row-read" data-hl="(\w+)"/g)].map((m) => m[1])).toEqual(['const', 'cos', 'wsd', 'lin']);
    expect(h).toContain(`aria-label="WSD 最后 200 步衰减、噪声 σ² = 0.02：1000 步以后 loss 的期望，常数是 1.27${S}⁻²、余弦是 1.44${S}⁻³、WSD 是 1.37${S}⁻³、线性降到 0 是 9.99${S}⁻⁴"`);
    expect(h).toContain('<div class="lsx" data-d="200" data-s="0.02">');
    const z = render(0, 0);
    expect(['wsd-loss', 'wsd-noise', 'wsd-area', 'cos-noise'].map((k) => v(z, k))).toEqual([`7.40${S}⁻⁵`, '0', '941', '0']);
    expect(z).toContain('<div class="lsx" data-d="100" data-s="0">');
    expect(render(3, 3)).toContain('<div class="lsx" data-d="500" data-s="0.1">');
    expect(v(render(3, 3), 'wsd-loss')).toBe(`4.24${S}⁻³`);
  });

  it('the explorer starts at a 200-step decay and noise 0.02, with the two slider labels and the note', () => {
    const html = renderToStaticMarkup(<LrScheduleExplorer />);
    expect(html).toContain('<figure class="viz-explorable" aria-label="学习率调度：拖动 WSD 的衰减段和梯度噪声，看四种调度的 loss 怎样变">');
    expect(html).toContain(
      '<p class="lsx__note">示意：一个 5 维的二次函数，曲率从 1/2 到 1/512（每个方向是上一个的 1/4，峰值学习率取 1），起点每个方向都是 1；每一步的梯度带零均值的噪声，方差是 σ² 乘上这个方向的曲率。右边是 loss 的期望除以起点的 loss，由均值和方差的递推精确算出，不是随机跑出来的；偏差是均值离最低点的那一部分，噪声是方差的那一部分，面积是学习率曲线下的面积（相当于用峰值学习率走了多少步）。四种调度都先线性预热 20 步（2%），余弦降到峰值的 10%，WSD 在最后 D 步线性降到 0，「线性降到 0」从预热结束起一直线性地降，一共 1000 步。</p>',
    );
    expect([...html.matchAll(/<span>([^<]*)<\/span>/g)].map((m) => m[1])).toEqual(['WSD 的衰减段', '梯度噪声 σ²']);
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((m) => m[1])).toEqual(['200\u00a0步（20%）', '0.02']);
    expect(html).toContain('<div class="lsx" data-d="200" data-s="0.02">');
    expect(html).not.toContain('<!--');
  });

  it('LS_PARAMS: the decay and noise sliders, with every step’s format', () => {
    expect(LS_PARAMS.some((q) => 'step' in q)).toBe(false);
    expect(LS_PARAMS.map((q) => [q.key, q.label, q.min, q.max, q.initial])).toEqual([
      ['d', 'WSD 的衰减段', 0, 3, 1],
      ['s', '梯度噪声 σ²', 0, 3, 2],
    ]);
    expect([0, 1, 2, 3].map((i) => LS_PARAMS[0].format(i))).toEqual(['100\u00a0步（10%）', '200\u00a0步（20%）', '300\u00a0步（30%）', '500\u00a0步（50%）']);
    expect([0, 1, 2, 3].map((i) => LS_PARAMS[1].format(i))).toEqual(['0', '0.004', '0.02', '0.1']);
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/lr-schedule.test.tsx`
Expected：失败，报找不到 `../../src/components/viz/LrScheduleExplorer`（文件还不存在）。

- [ ] **Step 3: 四种调度、二次函数的递推、读数和几何**

新建 `src/lib/lr-schedule.ts`：

```ts
import { AN_DECAY, AN_FLOOR, AN_WARMUP } from './anneal-recipes';

/**
 * lr-schedules 的图（示意）：四种学习率调度，和它们在一个带噪声的二次函数上的 loss 的期望。
 * 总共 LS_T = 1000 步，第 t 步（t = 0, 1, …, 999）用学习率 η_t，η_T 只是画图的终点。学习率按峰值归一化（峰值 η_max = 1）。
 * 四种调度都先线性预热 LS_WARMUP 步：t < W 时 η_t = (t + 1)/W，第 W − 1 步到峰值。
 * 预热、余弦的终点、WSD 的衰减段的初值读 src/lib/anneal-recipes.ts 的 AN_WARMUP（2%）、AN_FLOOR（10%）、AN_DECAY（20%），和 mid-training-annealing 的图一样，不另写一份。
 * const：预热以后一直是 1。cos：余弦从 1 降到 LS_FLOOR，η_t = floor + (1 − floor)·(1 + cos(π(t − W)/(T − W)))/2。
 * wsd：1 一直到第 T − D 步，最后 D 步线性降到 0，η_t = (T − t)/D。lin：预热结束就线性降到 0，η_t = (T − t)/(T − W)。
 * 二次函数（本页自己设的玩具）：5 个方向，曲率 h_i = 2^−1, 2^−3, …, 2^−9（每个是上一个的 1/4），起点每个方向都是 1，最低点在 0。
 * 每一步的随机梯度是 h_i x_i 加上零均值的噪声，方差是 σ² h_i（和曲率成正比）。
 * x_i 的均值 m 和方差 v 按 m ← (1 − η h) m、v ← (1 − η h)² v + η² σ² h 精确递推；loss 的期望 = Σ h (m² + v)/2，
 * 前一半 Σ h m²/2 叫偏差（离最低点还有多远），后一半 Σ h v/2 叫噪声；都除以起点的 loss Σ h/2，所以起点是 1。
 */
export type LsKind = 'const' | 'cos' | 'wsd' | 'lin';
export const LS_KINDS: readonly LsKind[] = ['const', 'cos', 'wsd', 'lin'];
export const LS_NAMES: Record<LsKind, string> = { const: '常数', cos: '余弦', wsd: 'WSD', lin: '线性降到 0' };
export const LS_T = 1000;
/** 预热的步数：AN_WARMUP 乘上总步数，20 步 */
export const LS_WARMUP = Math.round(AN_WARMUP * LS_T);
/** 余弦的终点：峰值的 AN_FLOOR（10%） */
export const LS_FLOOR = AN_FLOOR;
/** WSD 衰减段的四档步数（10% 到 50%） */
export const LS_DECAYS: readonly number[] = [100, 200, 300, 500];
/** 梯度噪声 σ² 的四档 */
export const LS_NOISES: readonly number[] = [0, 0.004, 0.02, 0.1];
/** 五个方向的曲率：2^−1, 2^−3, 2^−5, 2^−7, 2^−9 */
export const LS_CURV: readonly number[] = [0.5, 0.125, 0.03125, 0.0078125, 0.001953125];
/** 两个滑块的初值（都是档的序号，0 起）：衰减段取 AN_DECAY 乘上总步数（200 步，第 1 档），噪声 σ² = 0.02（第 2 档） */
export const LS_INIT = { d: LS_DECAYS.indexOf(Math.round(AN_DECAY * LS_T)), s: 2 } as const;

function checkKind(kind: string) {
  if (!(LS_KINDS as readonly string[]).includes(kind)) throw new Error(`the schedule is one of const, cos, wsd, lin, got ${kind}`);
}
function checkStep(t: number) {
  if (!(Number.isInteger(t) && t >= 0 && t <= LS_T)) throw new Error(`the step is an integer in [0, 1000], got ${t}`);
}
function checkDecay(d: number) {
  if (!LS_DECAYS.includes(d)) throw new Error(`the decay length is one of 100, 200, 300, 500, got ${d}`);
}
function checkNoise(s2: number) {
  if (!LS_NOISES.includes(s2)) throw new Error(`the noise is one of 0, 0.004, 0.02, 0.1, got ${s2}`);
}

/** 第 t 步的学习率（按峰值归一化），d 是 WSD 的衰减步数（别的调度用不到，也要是四档之一） */
export function lsLr(kind: LsKind, t: number, d: number): number {
  checkKind(kind);
  checkStep(t);
  checkDecay(d);
  const W = LS_WARMUP;
  if (t < W) return (t + 1) / W;
  if (kind === 'const') return 1;
  if (kind === 'cos') return LS_FLOOR + ((1 - LS_FLOOR) * (1 + Math.cos((Math.PI * (t - W)) / (LS_T - W)))) / 2;
  if (kind === 'wsd') return t < LS_T - d ? 1 : (LS_T - t) / d;
  return (LS_T - t) / (LS_T - W);
}

export interface LsRun {
  /** 走了 t 步以后的 loss 的期望（t = 0, 1, …, 长度），除以起点的 loss */
  loss: number[];
  bias: number;
  noise: number;
  /** 学习率曲线下的面积 Σ η_t（按峰值归一化，相当于用峰值走了多少步） */
  area: number;
}

/** 任意一串学习率在这个二次函数上的 loss 的期望：均值和方差逐步精确递推 */
export function lsNqm(lrs: readonly number[], s2: number): LsRun {
  if (lrs.length === 0) throw new Error('at least one step');
  for (const e of lrs) if (!(Number.isFinite(e) && e >= 0 && e <= 1)) throw new Error(`a learning rate in [0, 1], got ${e}`);
  if (!(Number.isFinite(s2) && s2 >= 0)) throw new Error(`the noise must be a non-negative finite number, got ${s2}`);
  const L0 = LS_CURV.reduce((s, h) => s + h, 0) / 2;
  const m = LS_CURV.map(() => 1);
  const v = LS_CURV.map(() => 0);
  const half = (xs: number[]) => LS_CURV.reduce((s, h, i) => s + h * xs[i], 0) / 2;
  const loss = [1];
  let area = 0;
  for (const e of lrs) {
    area += e;
    LS_CURV.forEach((h, i) => {
      const q = 1 - e * h;
      m[i] *= q;
      v[i] = q * q * v[i] + e * e * s2 * h;
    });
    loss.push((half(m.map((x) => x * x)) + half(v)) / L0);
  }
  return { loss, bias: half(m.map((x) => x * x)) / L0, noise: half(v) / L0, area };
}

/** 一种调度走完 1000 步 */
export function lsRun(kind: LsKind, d: number, s2: number): LsRun {
  checkKind(kind);
  checkDecay(d);
  checkNoise(s2);
  return lsNqm(
    Array.from({ length: LS_T }, (_, t) => lsLr(kind, t, d)),
    s2,
  );
}

const SUP: Record<string, string> = { '-': '⁻', '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹' };
/** loss 的读数：0 写 0，别的写三位有效数字 a × 10⁻ᵏ，数和乘号之间是不换行的空格 */
export function lsFmt(x: number): string {
  if (!(x >= 0 && x < 0.1)) throw new Error(`a value in [0, 0.1), got ${x}`);
  if (x === 0) return '0';
  const [a, e] = x.toExponential(2).split('e');
  return `${a}\u00a0×\u00a010${[...String(Number(e))].map((c) => SUP[c]).join('')}`;
}
/** 面积的读数：最多两位小数，去掉末尾的 0（990.5、549.95、891） */
export function lsAreaFmt(x: number): string {
  if (!(x >= 0 && x <= LS_T)) throw new Error(`an area in [0, 1000], got ${x}`);
  return String(Number(x.toFixed(2)));
}

/** 衰减段那一档的写法：步数和占总步数的百分比，数和单位之间是不换行的空格 */
export function lsDecayLabel(di: number): string {
  const d = LS_DECAYS[di];
  if (d === undefined) throw new Error(`the decay switch is an integer in [0, 3], got ${di}`);
  return `${d}\u00a0步（${(100 * d) / LS_T}%）`;
}

export interface LsRow {
  area: string;
  loss: string;
  bias: string;
  noise: string;
}
/** 读数：滑块的两档写成文字，每种调度一行（面积、loss、偏差、噪声） */
export function lsReadouts(di: number, si: number): { decay: string; noise: string; rows: Record<LsKind, LsRow> } {
  const d = LS_DECAYS[di];
  const s2 = LS_NOISES[si];
  if (d === undefined) throw new Error(`the decay switch is an integer in [0, 3], got ${di}`);
  if (s2 === undefined) throw new Error(`the noise switch is an integer in [0, 3], got ${si}`);
  const rows = {} as Record<LsKind, LsRow>;
  for (const k of LS_KINDS) {
    const r = lsRun(k, d, s2);
    rows[k] = { area: lsAreaFmt(r.area), loss: lsFmt(r.bias + r.noise), bias: lsFmt(r.bias), noise: lsFmt(r.noise) };
  }
  return { decay: lsDecayLabel(di), noise: String(s2), rows };
}

export const LSX = {
  W: 400,
  H: 196,
  LX: 30,
  LW: 150,
  RX: 230,
  RW: 156,
  LOGMIN: -5,
  PY: 22,
  PH: 124,
  TICK_Y: 157,
  NAME_Y: 169,
  LEGEND_Y: 189,
} as const;

/** 左边：第 t 步的横坐标 */
export function lsxL(t: number): number {
  if (!(t >= 0 && t <= LS_T)) throw new Error(`a step in [0, 1000], got ${t}`);
  return Number((LSX.LX + (t * LSX.LW) / LS_T).toFixed(2));
}
/** 右边：第 t 步的横坐标 */
export function lsxR(t: number): number {
  if (!(t >= 0 && t <= LS_T)) throw new Error(`a step in [0, 1000], got ${t}`);
  return Number((LSX.RX + (t * LSX.RW) / LS_T).toFixed(2));
}
/** 左边：学习率（0 到 1）的纵坐标 */
export function lsxY(y: number): number {
  if (!(y >= 0 && y <= 1)) throw new Error(`a learning rate in [0, 1], got ${y}`);
  return Number((LSX.PY + (1 - y) * LSX.PH).toFixed(2));
}
/** 右边：以 10 为底的指数 e（−5 到 0）的纵坐标 */
export function lsxE(e: number): number {
  if (!(e >= LSX.LOGMIN && e <= 0)) throw new Error(`an exponent in [-5, 0], got ${e}`);
  return Number((LSX.PY + (e * LSX.PH) / LSX.LOGMIN).toFixed(2));
}
/** 左边的折线：第 0 步、预热的最后一步 W − 1，以后每 5 步一个点，到第 1000 步 */
export function lsCurveL(kind: LsKind, d: number): [number, number][] {
  const ts = [0, LS_WARMUP - 1, ...Array.from({ length: (LS_T - LS_WARMUP) / 5 + 1 }, (_, i) => LS_WARMUP + 5 * i)];
  return ts.map((t) => [t, lsLr(kind, t, d)]);
}
/** 右边的折线：每 5 步的 loss 的期望，返回 [t, 以 10 为底的对数] */
export function lsCurveR(kind: LsKind, d: number, s2: number): [number, number][] {
  const { loss } = lsRun(kind, d, s2);
  return Array.from({ length: LS_T / 5 + 1 }, (_, i) => [5 * i, Math.log10(loss[5 * i])]);
}
```

图里的数都是精确的：四种调度是闭式，二次函数上每个方向的均值和方差按上面的两个式子逐步递推（没有采样的噪声），loss 的期望是 $\tfrac12\sum_i h_i(m_i^2 + v_i)$ 除以起点的 $\tfrac12\sum_i h_i$。学习率不变时这两个递推有闭式（$m = q^n$，$v = \eta\sigma^2(1 - q^{2n})/(2 - \eta h)$，$q = 1 - \eta h$），单元测试拿它核对递推；Task 2 的 pytest 拿 40 万条固定种子的随机轨迹的平均核对同一个递推，Python 孪生的读数又和本文件逐个对上。预热的长度、余弦的终点和衰减段的初值读 `anneal-recipes.ts`，单元测试用 `vi.doMock` 换掉那三个数，图跟着变。

- [ ] **Step 4: 组件**

新建 `src/components/viz/LrScheduleExplorer.tsx`：

```tsx
import { LS_DECAYS, LS_INIT, LS_KINDS, LS_NAMES, LS_NOISES, LS_T, LSX, lsCurveL, lsCurveR, lsDecayLabel, lsReadouts, lsxE, lsxL, lsxR, lsxY, type LsKind } from '../../lib/lr-schedule';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

const X_TICKS: readonly number[] = [0, 500, 1000];
const L_TICKS: readonly (readonly [number, string])[] = [
  [0, '0'],
  [0.5, '0.5'],
  [1, '1'],
];
/** 右边纵轴只标 1、10⁻²、10⁻⁴，网格线画在 10⁻² 和 10⁻⁴ */
const R_TICKS: readonly (readonly [number, string])[] = [
  [0, '1'],
  [-2, '10⁻²'],
  [-4, '10⁻⁴'],
];
/** 先画的在下面：WSD 最后画，恒定段和常数重合时指针落在 WSD 上 */
const ORDER: readonly LsKind[] = ['const', 'cos', 'lin', 'wsd'];
/** 图例每一对的左端 */
const KEY_X: Record<LsKind, number> = { const: 4, cos: 56, wsd: 108, lin: 160 };
const left = (kind: LsKind, d: number) => lsCurveL(kind, d).map(([t, y]) => `${lsxL(t)},${lsxY(y)}`).join(' ');
const right = (kind: LsKind, d: number, s2: number) => lsCurveR(kind, d, s2).map(([t, e]) => `${lsxR(t)},${lsxE(e)}`).join(' ');

/**
 * 左边是四种调度的学习率（按峰值归一化），右边是同一个二次函数上 loss 的期望（对数刻度，起点是 1）。两边的虚线是 WSD 开始衰减的那一步。
 * 联动 key：const、cos、wsd、lin，每个 key 是一种调度两边的两条线和它的一行读数（schedules.py 里各自的那一行也挂同一个 key，常数没有代码）。
 * 图例没有 key：每一对讲它那种调度，点亮别的调度时变淡；「WSD 开始衰减」不在任何一组里，点亮哪一组都变淡。
 */
export function LrSchedulePlot({ di, si }: { di: number; si: number }) {
  const rd = lsReadouts(di, si);
  const d = LS_DECAYS[di];
  const s2 = LS_NOISES[si];
  const bottom = LSX.PY + LSX.PH;
  const cut = LS_T - d;
  const names = LS_KINDS.map((k) => `${LS_NAMES[k]}${/[A-Za-z0-9]$/.test(LS_NAMES[k]) ? ' ' : ''}是 ${rd.rows[k].loss}`).join('、');
  return (
    <div className="lsx" data-d={d} data-s={s2}>
      <Board width={LSX.W} height={LSX.H} label={`WSD 最后 ${d} 步衰减、噪声 σ² = ${s2}：1000 步以后 loss 的期望，${names}`}>
        <text className="lsx__title" x={LSX.LX} y={LSX.PY - 6}>
          学习率（峰值是 1）
        </text>
        <text className="lsx__title" x={LSX.RX} y={LSX.PY - 6}>
          loss 的期望（对数刻度）
        </text>
        <rect className="lsx__frame" x={LSX.LX} y={LSX.PY} width={LSX.LW} height={LSX.PH} />
        <line className="lsx__grid" x1={LSX.LX} y1={lsxY(0.5)} x2={LSX.LX + LSX.LW} y2={lsxY(0.5)} />
        <rect className="lsx__frame" x={LSX.RX} y={LSX.PY} width={LSX.RW} height={LSX.PH} />
        {[-2, -4].map((e) => (
          <line key={e} className="lsx__grid" x1={LSX.RX} y1={lsxE(e)} x2={LSX.RX + LSX.RW} y2={lsxE(e)} />
        ))}
        {L_TICKS.map(([v, s]) => (
          <text key={`l${s}`} className="lsx__ytick" x={LSX.LX - 3} y={lsxY(v) + 3} textAnchor="end">
            {s}
          </text>
        ))}
        {R_TICKS.map(([e, s]) => (
          <text key={`r${s}`} className="lsx__ytick" x={LSX.RX - 3} y={lsxE(e) + 3} textAnchor="end">
            {s}
          </text>
        ))}
        {X_TICKS.map((t) => (
          <text key={`xl${t}`} className="lsx__tick" x={lsxL(t)} y={LSX.TICK_Y} textAnchor="middle">
            {`${t}`}
          </text>
        ))}
        {X_TICKS.map((t) => (
          <text key={`xr${t}`} className="lsx__tick" x={lsxR(t)} y={LSX.TICK_Y} textAnchor="middle">
            {`${t}`}
          </text>
        ))}
        <text className="lsx__tick" x={LSX.LX + LSX.LW / 2} y={LSX.NAME_Y} textAnchor="middle">
          步数 t
        </text>
        <text className="lsx__tick" x={LSX.RX + LSX.RW / 2} y={LSX.NAME_Y} textAnchor="middle">
          步数 t
        </text>
        <line className="lsx__guide" x1={lsxL(cut)} y1={LSX.PY} x2={lsxL(cut)} y2={bottom} />
        <line className="lsx__guide" x1={lsxR(cut)} y1={LSX.PY} x2={lsxR(cut)} y2={bottom} />
        {ORDER.map((k) => (
          <g key={k} className={`lsx__sched lsx__sched--${k}`} data-hl={k}>
            <polyline className="lsx__hitline" points={left(k, d)} />
            <polyline className={`lsx__curve lsx__curve--${k}`} points={left(k, d)} />
            <polyline className="lsx__hitline" points={right(k, d, s2)} />
            <polyline className={`lsx__curve lsx__curve--${k}`} points={right(k, d, s2)} />
          </g>
        ))}
        <g className="lsx__key">
          {LS_KINDS.map((k) => (
            <g key={k} className={`lsx__pair lsx__pair--${k}`}>
              <line className={`lsx__swatch lsx__curve lsx__curve--${k}`} x1={KEY_X[k]} y1={LSX.LEGEND_Y - 3} x2={KEY_X[k] + 12} y2={LSX.LEGEND_Y - 3} />
              <text className="lsx__name" x={KEY_X[k] + 16} y={LSX.LEGEND_Y}>
                {LS_NAMES[k]}
              </text>
            </g>
          ))}
          <g className="lsx__pair lsx__pair--guide">
            <line className="lsx__swatch lsx__guide" x1={250} y1={LSX.LEGEND_Y - 7} x2={250} y2={LSX.LEGEND_Y + 1} />
            <text className="lsx__name" x={256} y={LSX.LEGEND_Y}>
              WSD 开始衰减
            </text>
          </g>
        </g>
      </Board>
      <div className="lsx__read">
        {LS_KINDS.map((k) => (
          <p key={k} className="lsx__row-read" data-hl={k}>
            {`${LS_NAMES[k]}：loss `}
            <b data-v={`${k}-loss`}>{rd.rows[k].loss}</b>
            {'（偏差 '}
            <b data-v={`${k}-bias`}>{rd.rows[k].bias}</b>
            {'，噪声 '}
            <b data-v={`${k}-noise`}>{rd.rows[k].noise}</b>
            {'），面积 '}
            <b data-v={`${k}-area`}>{rd.rows[k].area}</b>
          </p>
        ))}
      </div>
    </div>
  );
}

/** 两个滑块：WSD 的衰减段、梯度噪声，都按档的序号；导出给单元测试核对 */
export const LS_PARAMS = [
  { key: 'd', label: 'WSD 的衰减段', min: 0, max: LS_DECAYS.length - 1, initial: LS_INIT.d, format: lsDecayLabel },
  { key: 's', label: '梯度噪声 σ²', min: 0, max: LS_NOISES.length - 1, initial: LS_INIT.s, format: (v: number) => String(LS_NOISES[v]) },
];

export default function LrScheduleExplorer() {
  return (
    <Explorable label="学习率调度：拖动 WSD 的衰减段和梯度噪声，看四种调度的 loss 怎样变" params={LS_PARAMS}>
      {({ d, s }) => (
        <>
          <LrSchedulePlot di={d} si={s} />
          <p className="lsx__note">
            示意：一个 5 维的二次函数，曲率从 1/2 到 1/512（每个方向是上一个的 1/4，峰值学习率取 1），起点每个方向都是 1；每一步的梯度带零均值的噪声，方差是 σ² 乘上这个方向的曲率。右边是 loss 的期望除以起点的 loss，由均值和方差的递推精确算出，不是随机跑出来的；偏差是均值离最低点的那一部分，噪声是方差的那一部分，面积是学习率曲线下的面积（相当于用峰值学习率走了多少步）。四种调度都先线性预热 20 步（2%），余弦降到峰值的 10%，WSD 在最后 D 步线性降到 0，「线性降到 0」从预热结束起一直线性地降，一共 1000 步。
          </p>
        </>
      )}
    </Explorable>
  );
}
```

两边的曲线都细，各垫一条 12px 的透明粗线接指针；看得见的线、刻度和图例自己不接指针。画的次序是常数、余弦、线性降到 0、WSD，读数行的次序是常数、余弦、WSD、线性降到 0。图例按对变淡：每种调度的一对只在它那一组点亮时不变淡；「WSD 开始衰减」一对不在任何一组里，点亮哪一组都变淡。

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/lr-schedule.test.tsx`
Expected：`Tests  17 passed (17)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- LrScheduleExplorer（lr-schedules 的 Explorable；数据和几何在 src/lib/lr-schedule.ts） ---------- */
/* 每种调度一个颜色和线型：常数灰色虚线、余弦主色、WSD 紫、线性降到 0 绿色点线；两边的线都细，各垫一条透明的粗线接指针，看得见的线和刻度自己不接 */
/* 图例没有 key：每一对讲它那种调度，点亮别的调度时变淡；「WSD 开始衰减」不在任何一组里，点亮哪一组都变淡 */
.viz-svg .lsx__name, .viz-svg .lsx__title { font-family: var(--font-sans); font-size: 10px; fill: var(--text); }
.viz-svg .lsx__ytick, .viz-svg .lsx__tick { font-size: 9px; fill: var(--text-2); }
.viz-svg .lsx__name, .viz-svg .lsx__title, .viz-svg .lsx__ytick, .viz-svg .lsx__tick { pointer-events: none; }
.lsx__frame { fill: none; stroke: var(--border); stroke-width: 1; }
.lsx__grid { stroke: var(--border); stroke-width: 1; }
.lsx__guide { stroke: var(--text-2); stroke-width: 1; stroke-dasharray: 2 2; }
.lsx__curve { fill: none; stroke-width: 1.5; stroke-linejoin: round; }
.lsx__curve--const { stroke: var(--viz-muted); stroke-dasharray: 4 3; }
.lsx__curve--cos { stroke: var(--accent); }
.lsx__curve--wsd { stroke: var(--viz-latent); }
.lsx__curve--lin { stroke: var(--ok); stroke-dasharray: 1.5 2; }
.viz-svg .lsx__frame, .viz-svg .lsx__grid, .viz-svg .lsx__guide, .viz-svg .lsx__curve, .viz-svg .lsx__swatch { pointer-events: none; }
.viz-svg .lsx__hitline, .viz-svg [data-hl-on] .lsx__hitline { fill: none; stroke: transparent; stroke-width: 12px; stroke-linecap: round; pointer-events: stroke; }
.viz-svg [data-hl-on] .lsx__curve { stroke: var(--link-hl); stroke-width: 2.5px; }
.lsx__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.lsx__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.lsx__read b { color: var(--accent); white-space: nowrap; }
.lsx__row-read[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
html[data-hl-active] .viz-svg .lsx__pair--guide { opacity: 0.25; }
html[data-hl-active]:not(:has(.lsx__sched--const[data-hl-on])) .viz-svg .lsx__pair--const { opacity: 0.25; }
html[data-hl-active]:not(:has(.lsx__sched--cos[data-hl-on])) .viz-svg .lsx__pair--cos { opacity: 0.25; }
html[data-hl-active]:not(:has(.lsx__sched--wsd[data-hl-on])) .viz-svg .lsx__pair--wsd { opacity: 0.25; }
html[data-hl-active]:not(:has(.lsx__sched--lin[data-hl-on])) .viz-svg .lsx__pair--lin { opacity: 0.25; }
.lsx__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
/* 「WSD 的衰减段」的取值写成「200 步（20%）」，比默认的 4.5em 宽 */
.viz-explorable:has(.lsx) .viz-slider { grid-template-columns: auto minmax(100px, 1fr) 7.5em; }
@media (max-width: 600px) {
  .viz-explorable:has(.lsx) .viz-slider { grid-template-columns: minmax(0, 1fr) auto; }
}
```

最后两条规则只对 `.lsx` 所在的 Explorable 起作用：「WSD 的衰减段」的取值「200\u00a0步（20%）」比全站默认的 4.5em 宽，桌面上把值那一栏放到 7.5em；600px 以下照全站的规则让值单独占一行。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/lr-schedule.test.tsx`，看到失败后恢复（先 `cp <文件> .superpowers/sdd/14c-logs/bak/<文件名>.bak`，看完 `cp` 回来，再 `cmp` 确认一样）。第 1 到 30 条改 `src/lib/lr-schedule.ts`，第 31 到 47 条改 `src/components/viz/LrScheduleExplorer.tsx`：

`src/lib/lr-schedule.ts`：

1. `if (t < W) return (t + 1) / W;` 改成 `if (t < W) return t / W;`（预热的第一步是 0）：`8 failed`
2. `if (t < W) return (t + 1) / W;` 改成 `if (t < W) return (t + 1) / (W + 1);`（晚一步到峰值）：`8 failed`
3. `return LS_FLOOR + ((1 - LS_FLOOR) * (1 + Math.cos(` 改成 `return ((1 + Math.cos(`（余弦不加终点）：`7 failed`
4. `return LS_FLOOR + ((1 - LS_FLOOR) *` 改成 `return 2 * LS_FLOOR + ((1 - 2 * LS_FLOOR) *`（终点加了两次）：`7 failed`
5. `(Math.PI * (t - W)) / (LS_T - W)` 改成 `(Math.PI * (t - W)) / (2 * (LS_T - W))`（余弦只走四分之一个周期）：`7 failed`
6. `(Math.PI * (t - W)) / (LS_T - W)` 改成 `(Math.PI * t) / LS_T`（余弦从第 0 步量起）：`4 failed`
7. `t < LS_T - d ? 1 : (LS_T - t) / d` 改成 `t < LS_T - d ? 1 : (LS_T - t - 1) / d`（衰减早一步到 0）：`9 failed`
8. `t < LS_T - d ? 1 : (LS_T - t) / d` 改成 `t < LS_T - d ? 1 : (1 + Math.cos((Math.PI * (t - LS_T + d)) / d)) / 2`（衰减段换成余弦）：`3 failed`
9. `t < LS_T - d ? 1 : (LS_T - t) / d` 改成 `t < LS_T - d ? 1 : 1 - Math.sqrt((t - LS_T + d) / d)`（衰减段换成 1-sqrt）：`7 failed`
10. `t < LS_T - d ? 1 : (LS_T - t) / d` 改成 `t < LS_T - 200 ? 1 : (LS_T - t) / 200`（衰减段不随 d 变）：`5 failed`
11. `return (LS_T - t) / (LS_T - W);` 改成 `return (LS_T + 1 - t) / (LS_T + 1 - W);`（线性的终点不是 0）：`7 failed`
12. `v[i] = q * q * v[i] + e * e * s2 * h;` 改成 `v[i] = q * v[i] + e * e * s2 * h;`（方差乘的是 1 − ηh）：`6 failed`
13. `v[i] = q * q * v[i] + e * e * s2 * h;` 改成 `v[i] = q * q * v[i] + e * s2 * h;`（噪声项少乘一个 η）：`5 failed`
14. `v[i] = q * q * v[i] + e * e * s2 * h;` 改成 `v[i] = q * q * v[i] + e * e * s2;`（噪声不和曲率成正比）：`7 failed`
15. `area += e;` 改成 `area += 1;`（面积数的是步数）：`4 failed`
16. `loss.push((half(m.map((x) => x * x)) + half(v)) / L0);` 改成 `loss.push(half(m.map((x) => x * x)) + half(v));`（曲线不除以起点的 loss）：`3 failed`
17. `bias: half(m.map((x) => x * x)) / L0, noise: half(v) / L0,` 改成 `bias: half(v) / L0, noise: half(m.map((x) => x * x)) / L0,`（偏差、噪声对调）：`4 failed`
18. `export const LS_WARMUP = Math.round(AN_WARMUP * LS_T);` 改成 `export const LS_WARMUP = 20;`（预热不读 anneal-recipes.ts）：`1 failed`
19. `export const LS_FLOOR = AN_FLOOR;` 改成 `export const LS_FLOOR = 0.1;`（终点不读 anneal-recipes.ts）：`1 failed`
20. `d: LS_DECAYS.indexOf(Math.round(AN_DECAY * LS_T)), s: 2` 改成 `d: 1, s: 2`（衰减段的初值不读 anneal-recipes.ts）：`1 failed`
21. `export const LS_CURV: readonly number[] = [0.5, 0.125, 0.03125, 0.0078125, 0.001953125];` 改成 `export const LS_CURV: readonly number[] = [0.5, 0.125, 0.03125, 0.0078125];`（少一个方向）：`8 failed`
22. `x.toExponential(2)` 改成 `x.toExponential(1)`（两位有效数字）：`3 failed`
23. `return `${a}\u00a0×\u00a010$` 改成 `return `${a} × 10$`（不换行的空格换成普通空格）：`3 failed`
24. `return String(Number(x.toFixed(2)));` 改成 `return String(Number(x.toFixed(1)));`（面积一位小数）：`4 failed`
25. `  checkStep(t);\n  checkDecay(d);\n  const W` 改成 `  checkStep(t);\n  const W`（lsLr 不查 d）：`1 failed`
26. `  checkDecay(d);\n  checkNoise(s2);\n  return lsNqm(` 改成 `  checkDecay(d);\n  return lsNqm(`（lsRun 不查噪声）：`1 failed`
27. `t >= 0 && t <= LS_T)) throw new Error(`the step` 改成 `t >= 0 && t < LS_T)) throw new Error(`the step`（第 1000 步不收）：`9 failed`
28. `if (!(Number.isFinite(s2) && s2 >= 0))` 改成 `if (!(Number.isFinite(s2) && s2 > 0))`（噪声 0 不收）：`9 failed`
29. `if (!(x >= 0 && x < 0.1)) throw new Error(`a value` 改成 `if (!(x >= 0 && x <= 0.1)) throw new Error(`a value`（收 0.1）：`1 failed`
30. `return `${d}\u00a0步（${(100 * d) / LS_T}%）`;` 改成 `return `${d}\u00a0步（${d / 100}%）`;`（百分比算错）：`3 failed`
`src/components/viz/LrScheduleExplorer.tsx`：

31. `const ORDER: readonly LsKind[] = ['const', 'cos', 'lin', 'wsd'];` 改成 `const ORDER: readonly LsKind[] = ['const', 'cos', 'wsd', 'lin'];`（画的次序换了）：`1 failed`
32. `const KEY_X: Record<LsKind, number> = { const: 4, cos: 56, wsd: 108, lin: 160 };` 改成 `const KEY_X: Record<LsKind, number> = { const: 4, cos: 108, wsd: 56, lin: 160 };`（两个图例对换位置）：`1 failed`
33. `<polyline className="lsx__hitline" points={right(k, d, s2)} />` 改成 `<polyline className="lsx__hitline" points={left(k, d)} />`（右边的接指针线画在左边）：`1 failed`
34. `<polyline className={`lsx__curve lsx__curve--${k}`} points={right(k, d, s2)} />` 改成 `<polyline className={`lsx__curve lsx__curve--${k}`} points={right(k, 200, s2)} />`（右边的曲线不随 d 变）：`1 failed`
35. `<b data-v={`${k}-bias`}>{rd.rows[k].bias}</b>` 改成 `<b data-v={`${k}-bias`}>{rd.rows[k].noise}</b>`（偏差的读数写成噪声）：`1 failed`
36. `<b data-v={`${k}-noise`}>` 改成 `<b data-v={`${k}-bias`}>`（读数的 key 重了）：`1 failed`
37. `        {LS_KINDS.map((k) => (\n          <p key={k}` 改成 `        {ORDER.map((k) => (\n          <p key={k}`（读数行的次序换成画的次序）：`1 failed`
38. `const cut = LS_T - d;` 改成 `const cut = d;`（虚线画在第 D 步）：`1 failed`
39. `label: 'WSD 的衰减段'` 改成 `label: 'WSD 衰减段'`（滑块的名字）：`2 failed`
40. `label: '梯度噪声 σ²'` 改成 `label: '噪声 σ²'`（滑块的名字）：`2 failed`
41. `initial: LS_INIT.d, format` 改成 `initial: LS_INIT.s, format`（初值对调）：`2 failed`
42. `format: (v: number) => String(LS_NOISES[v]) }` 改成 `format: (v: number) => String(LS_NOISES[v] * 10) }`（噪声的写法）：`2 failed`
43. `x={256} y={LSX.LEGEND_Y}>\n              WSD 开始衰减` 改成 `x={256} y={LSX.LEGEND_Y}>\n              衰减开始`（图例的字）：`1 failed`
44. `<g key={k} className={`lsx__sched lsx__sched--${k}`} data-hl={k}>` 改成 `<g key={k} className={`lsx__sched lsx__sched--${k}`} data-hl={k === 'cos' ? 'lin' : k === 'lin' ? 'cos' : k}>`（图里两组的 key 对调）：`1 failed`
45. `<p key={k} className="lsx__row-read" data-hl={k}>` 改成 `<p key={k} className="lsx__row-read" data-hl={k === 'wsd' ? 'const' : k === 'const' ? 'wsd' : k}>`（读数行的 key 对调）：`1 failed`
46. `data-d={d} data-s={s2}` 改成 `data-d={d} data-s={si}`（属性写成档的序号）：`2 failed`
47. `{[-2, -4].map((e) => (` 改成 `{[-1, -3].map((e) => (`（网格线画在别的十的幂）：`1 failed`

lib 的几条是 brief 点名的几种错（预热的第一步是 0 或晚一步到峰值，余弦不加终点或加了两次、只走四分之一个周期、从第 0 步量起，WSD 的衰减早一步到 0、换成余弦或 1-sqrt、不随 $d$ 变，线性的终点不是 0，方差的递推乘 $(1-\eta h)$ 而不是它的平方、噪声项少乘 $\eta$、噪声不和曲率成正比），面积、loss 不除以起点、偏差和噪声对调，三个常数不读 `anneal-recipes.ts`，少一个方向，读数的写法（有效数字、不换行的空格、面积的小数、衰减段的百分比）和守卫（去掉一处检查，或把边界放宽、收紧一格，测试在两侧都钉了值）；组件的几条是画的次序、图例的位置、右边的粗线和曲线、读数的 key 和取值、读数行的次序、虚线的位置、图例的字、两个滑块的名字、初值和写法、图里两组和读数行的 key 对调、`data-s` 写成档的序号、网格线的位置。

- [ ] **Step 8: README**

`README.md`，图组件清单里 `AbsPosExplorer` 那一条的开头（13b 写的）：在它前面插本任务的图（14b 的 `OptMemoryExplorer` 那一条在它前面）：

原文：

```yaml
  - `AbsPosExplorer`（absolute-position 的 Explorable，
```

改成：

```yaml
  - `LrScheduleExplorer`（lr-schedules 的 Explorable，`client:visible`）：示意，四种学习率调度（常数、余弦、WSD、线性降到 0）在一个带噪声的二次函数上走 1000 步。左边是学习率（按峰值归一化），四种都先线性预热 20 步，余弦降到峰值的 10%，WSD 在最后 D 步线性降到 0，线性降到 0 从预热结束起一直降；预热、余弦的终点、衰减段的初值读 `src/lib/anneal-recipes.ts` 的 `AN_WARMUP`、`AN_FLOOR`、`AN_DECAY`（和 mid-training-annealing 的图一样）。右边是 loss 的期望（对数刻度，除以起点的 loss）：5 个方向的曲率 2⁻¹ 到 2⁻⁹，起点都是 1，梯度噪声的方差是 σ² 乘上曲率，均值和方差逐步精确递推（不是随机跑出来的）。两个滑块是「WSD 的衰减段」（100、200、300、500 步，初值 200）和「梯度噪声 σ²」（0、0.004、0.02、0.1，初值 0.02）。每种调度一行读数：1000 步以后的 loss 和它的偏差、噪声两部分，学习率曲线下的面积。数据和几何在 `src/lib/lr-schedule.ts`（`lsLr`、`lsNqm`、`lsRun`、`lsFmt`、`lsAreaFmt`、`lsDecayLabel`、`lsReadouts`），滑块的参数导出成 `LS_PARAMS` 给单元测试核对。联动 key：`const`、`cos`、`wsd`、`lin`（每种调度两边的线和它的一行读数）。
  - `AbsPosExplorer`（absolute-position 的 Explorable，
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  148 passed (148)`、`Tests  1475 passed (1475)`（多了 `lr-schedule.test.tsx` 的 17 个）；pytest `1288 passed`（和开始前一样）；`134 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（没有这个 venv 就跳过）
Expected：`1288 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1820 passed`、`12 skipped`（和开始前一样，本任务没有页面）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -c "lsx__" src/styles/viz.css`
Expected：`24`（新加的一节里写了 `lsx__` 的行；开始前是 0）。

- [ ] **Step 10: 图的源文件里的措辞和缩写**

Run: `command grep -n "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少\|乘以\|单作者\|省.*倍\|慢.*倍" src/lib/lr-schedule.ts src/components/viz/LrScheduleExplorer.tsx tests/unit/lr-schedule.test.tsx`
Expected：没有输出。

Run: `python3 -I .superpowers/sdd/14c-logs/scripts/figabbr.py src/components/viz/LrScheduleExplorer.tsx src/lib/lr-schedule.ts`
Expected：`LrScheduleExplorer.tsx []` 和 `lr-schedule.ts []`（图里全大写的词只有已经登记的 `WSD`）。

- [ ] **Step 11: 提交**

```bash
git add src/lib/lr-schedule.ts src/components/viz/LrScheduleExplorer.tsx tests/unit/lr-schedule.test.tsx src/styles/viz.css README.md
git commit -m "feat: LrScheduleExplorer, lr-schedules' Explorable (a sketch): four learning-rate schedules over 1000 steps, each warming up linearly for 20 steps ((t + 1)/20, read with the cosine floor and the WSD decay's start from src/lib/anneal-recipes.ts's AN_WARMUP, AN_FLOOR and AN_DECAY, as mid-training-annealing's figure draws them): constant, cosine to 10% of the peak, WSD falling linearly to 0 over the last D steps, and linear to 0 from the end of warmup; on the right the expected loss (log scale, divided by the starting loss) on a 5-direction quadratic with curvatures 2^-1 to 2^-9 (peak learning rate 1), starting at 1 in every direction, with gradient noise of variance sigma^2 times the curvature, the mean and variance of each direction recursed exactly (m <- (1 - eta h) m, v <- (1 - eta h)^2 v + eta^2 sigma^2 h), split into the bias (the mean's part) and the noise (the variance's part); sliders for WSD's decay length (100, 200, 300, 500 steps, starting at 200) and the noise (0, 0.004, 0.02, 0.1, starting at 0.02); one readout row per schedule with the final loss, its bias and noise and the area under the learning rate (990.5, 549.95, 891 and 501 peak-steps at the default; 1.27e-2, 1.44e-3, 1.37e-3 and 9.99e-4, linear to 0 lowest and constant 12.7 times it; constant lowest without noise, WSD lowest at 0.004, WSD below linear with a 500-step decay at 0.02, cosine second at 0.1), three significant digits, none near a rounding midpoint, a no-break space between each number and its unit; data and geometry in src/lib/lr-schedule.ts with guards on both sides, LS_PARAMS exported, the keys const, cos, wsd and lin, a unit test pinning every readout at every setting, the schedules step by step, the recursion against its closed form for a constant rate, the areas, the orders, the curves, the guide at T - D, the frames, ticks and titles, the groups and their drawing order, the legend pairs and readout rows, and a vi.doMock test that a different anneal-recipes.ts moves the warmup, the floor and the slider's start (47 mutations killed), the lsx__ CSS section and README's figure list (Vitest 148 files / 1475 tests, pytest 1288, 134 pages)"
```

---

### Task 2: lr-schedules 知识点（Explorable 在 Task 1），优化器模块的第七页；mid-training-annealing、sgd-momentum-adam、adamw-weight-decay 指过来，`WSD` 的详解改到本页

**推荐模型：** standard（解法、测试、页面、spec 照抄；mid-training-annealing 两处、sgd-momentum-adam 两处、adamw-weight-decay 两处、`glossary.ts` 一处、四个已有 spec 各一处、README 两处各按原文替换）

**Files:**
- Create: `solutions/optimization/schedules.py`、`solutions/optimization/test_schedules.py`、`src/content/topics/optimization/lr-schedules.mdx`、`tests/e2e/lr-schedules.spec.ts`
- Modify: `src/content/topics/pretraining/mid-training-annealing.mdx`（「直觉」最后一段里的一句、讲高质量数据为什么放在衰减阶段的那道题里的一句）、`src/content/topics/optimization/sgd-momentum-adam.mdx`（「直觉」最后一段的末尾、`related`）、`src/content/topics/optimization/adamw-weight-decay.mdx`（「直觉」最后一段的末尾、`related`）、`src/data/glossary.ts`（`WSD` 的 `topic`）、`tests/e2e/sgd-momentum-adam.spec.ts`、`tests/e2e/adamw-weight-decay.spec.ts`（`related` 的断言）、`tests/e2e/optimizer-memory.spec.ts`（去掉首页卡片的断言）、`tests/e2e/mid-training-annealing.spec.ts`（`WSD` 的详解链接）、`README.md`（联动 key、解法清单）

**Interfaces:**
- Consumes：Task 1 的 `LrScheduleExplorer`（默认导出，`client:visible`；滑块名「WSD 的衰减段」「梯度噪声 σ²」；联动 key `const`、`cos`、`wsd`、`lin`；类名和读数的 `b[data-v]` 见 Task 1 的 Produces）和 `src/lib/lr-schedule.ts` 的 `lsLr`、`lsRun`、`lsFmt`、`lsAreaFmt`、`lsReadouts`（本任务的 `figure_lr`、`figure_run`、`figure_fmt`、`figure_area_fmt`、`figure_readouts` 和它们逐个对上，单元测试里的读数表原样抄进 pytest，守卫的话一字不差）；`src/lib/anneal-recipes.ts` 的 `AN_WARMUP`、`AN_FLOOR`、`AN_DECAY`（pytest 读这个文件，确认图的设定没有抄错）；14a、14b 的解法里的 `_num`、`_js`（本任务的文件里照着各写一份，不 import）；mid-training-annealing、sgd-momentum-adam、adamw-weight-decay 的原文和 `related`，`glossary.ts` 的 `WSD` 一条，四个已有 spec 的断言（见「依赖已有页面的原文」）。
- Produces：
  - `solutions/optimization/schedules.py`（纯 Python 和 NumPy，必做；测试用 CPU 上的 `torch`）：region 里的 `warmup_cosine(t, total, warmup, peak, lr_min)`、`wsd(t, total, warmup, decay, peak, shape='linear')`（`shape` 是 `'linear'` 或 `'sqrt'`）、`linear_to_zero(t, total, warmup, peak)`（三个都返回第 `t` 步的学习率）、`schedule_free_sgd(grad, x1, lr, beta, steps)`（返回评估用的 `x` 和基础序列 `z`，不改调用者的数组）；region 外的 `_num`、`_js`、`_int`、守卫 `_check_run`、`_check_sf`，二次函数的 `nqm(lrs, h, s2, x0)`、`stationary_variance(lr, h, s2)`，图的常数 `FIG_T`、`FIG_WARMUP`、`FIG_FLOOR`、`FIG_KINDS`、`FIG_DECAYS`、`FIG_NOISES`、`FIG_CURV` 和图的孪生 `figure_lr`、`figure_run`、`figure_fmt`、`figure_area_fmt`、`figure_readouts`。代码里挂的 key：`cos`、`wsd`、`lin`，各一行（`const` 不挂）。
  - 页面 `optimization/lr-schedules`：标题「学习率调度：warmup、余弦、WSD 与 schedule-free」，`order: 7`，6 道题 `lrsched-warmup`（概念）、`lrsched-shapes`（概念）、`lrsched-calc`（计算）、`lrsched-compare`（对比）、`lrsched-free`（概念）、`lrsched-code`（手撕）；`related: [adamw-weight-decay, sgd-momentum-adam]`（Task 4 在两页之间加 batch-size-noise-scale，Task 5 再加 hyperparameter-transfer）。
  - sgd-momentum-adam 的 `related` 末尾加本页（共 5 个），adamw-weight-decay 的 `related` 末尾加本页（共 4 个，Task 4 再加 batch-size-noise-scale，Task 5 再加 hyperparameter-transfer），两页的「直觉」最后一段各接一句指向本页；mid-training-annealing 的两句「留给以后讲优化的模块」改成指向本页，`related` 不动（已有 6 个）。`glossary.ts` 的 `WSD` 一条的详解改到本页，`desc` 不动；`mid-training-annealing.spec.ts` 原来钉着「当前页就是详解」，改成钉详解的链接指向本页。`optimizer-memory.spec.ts` 不再钉首页卡片，首页卡片的数交给本页的 spec。`sgd-momentum-adam.spec.ts`、`adamw-weight-decay.spec.ts` 的 `related` 跟着改。README 的联动 key 清单在 muon 的 key 后面多了本页的一段，解法清单在 `optimization/optimizer_memory.py` 那一条后面多了 `optimization/schedules.py` 一条。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/optimization/test_schedules.py`：

```python
"""schedules.py 的测试：三种调度逐步和 `torch` 2.12.0、2.15.0 的 `torch.optim.lr_scheduler` 拼出来的调度核对，
schedule-free SGD 和 2405.15682 v4 的式 (3)–(5) 逐行照抄的版本、它的性质和定理 1 的界核对，带噪声的二次函数的递推和随机模拟、不动点核对，
图的孪生和 src/lib/lr-schedule.ts 的读数（预热、余弦的终点、衰减段的初值从 src/lib/anneal-recipes.ts 读出来）逐个对上，计算题里的数。"""
import math
import os
import re

import numpy as np
import pytest
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR, LinearLR, SequentialLR

from schedules import (
    FIG_CURV,
    FIG_DECAYS,
    FIG_FLOOR,
    FIG_KINDS,
    FIG_NOISES,
    FIG_T,
    FIG_WARMUP,
    _js,
    figure_area_fmt,
    figure_fmt,
    figure_lr,
    figure_readouts,
    figure_run,
    linear_to_zero,
    nqm,
    schedule_free_sgd,
    stationary_variance,
    warmup_cosine,
    wsd,
)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _torch_lrs(make, total, peak):
    """在 `torch` 2.12.0、2.15.0 上跑一个调度：每一步先记下学习率，再 optimizer.step()、scheduler.step()（顺序反了 torch 会警告）"""
    p = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.SGD([p], lr=peak)
    sched = make(opt)
    out = []
    for _ in range(total + 1):
        out.append(opt.param_groups[0]['lr'])
        opt.step()
        sched.step()
    return out


def _warm(opt, warmup):
    # 第 k 步的因子 1/W + (1 − 1/W)·k/(W − 1) = (k + 1)/W，第 W − 1 步到 1
    return LinearLR(opt, start_factor=1 / warmup, end_factor=1.0, total_iters=warmup - 1)


def _seq(opt, parts, milestones):
    # 不预热时不套 SequentialLR：2.12.0 和 2.15.0 只在有一个里程碑是 0 时做法不同（2.15.0 从 bisect_right 找到的那一个调度开始）
    return parts[0] if not milestones else SequentialLR(opt, parts, milestones=milestones)


# torch 的 LinearLR、CosineAnnealingLR 按上一步的学习率乘一个比值递推，舍入一步步累积：容差取峰值的 10⁻¹³，实测两个版本最多差峰值的 5.1 × 10⁻¹⁵
ATOL = 1e-13


@pytest.mark.parametrize('total,warmup,peak,lr_min', [(100, 10, 0.3, 0.03), (1000, 20, 1e-3, 1e-4), (57, 0, 2.0, 0.0), (500, 50, 6e-4, 6e-5), (64, 4, 1.0, 1.0)])
def test_warmup_cosine_is_torch_linear_then_cosine_annealing(total, warmup, peak, lr_min):
    def make(opt):
        if warmup == 0:
            return CosineAnnealingLR(opt, T_max=total, eta_min=lr_min)
        return _seq(opt, [_warm(opt, warmup), CosineAnnealingLR(opt, T_max=total - warmup, eta_min=lr_min)], [warmup])

    got = _torch_lrs(make, total, peak)
    want = [warmup_cosine(t, total, warmup, peak, lr_min) for t in range(total + 1)]
    np.testing.assert_allclose(want, got, rtol=0, atol=ATOL * peak)


@pytest.mark.parametrize('total,warmup,decay,peak', [(100, 10, 20, 0.3), (1000, 20, 200, 1e-3), (57, 0, 7, 2.0), (500, 50, 449, 6e-4)])
def test_wsd_is_torch_warmup_constant_then_linear_or_sqrt(total, warmup, decay, peak):
    for shape, tail in (('linear', lambda opt: LinearLR(opt, start_factor=1.0, end_factor=0.0, total_iters=decay)), ('sqrt', lambda opt: LambdaLR(opt, lambda k: 1 - math.sqrt(k / decay)))):

        def make(opt):
            parts, ms = ([_warm(opt, warmup)], [warmup]) if warmup else ([], [])
            parts.append(LambdaLR(opt, lambda e: 1.0))
            parts.append(tail(opt))
            return SequentialLR(opt, parts, milestones=ms + [total - decay])

        got = _torch_lrs(make, total, peak)
        want = [wsd(t, total, warmup, decay, peak, shape) for t in range(total + 1)]
        np.testing.assert_allclose(want, got, rtol=0, atol=ATOL * peak)


@pytest.mark.parametrize('total,warmup,peak', [(100, 10, 0.3), (1000, 20, 1e-3), (57, 0, 2.0)])
def test_linear_to_zero_is_torch_linear_lr_to_zero(total, warmup, peak):
    def make(opt):
        if warmup == 0:
            return LinearLR(opt, start_factor=1.0, end_factor=0.0, total_iters=total)
        return _seq(opt, [_warm(opt, warmup), LinearLR(opt, start_factor=1.0, end_factor=0.0, total_iters=total - warmup)], [warmup])

    got = _torch_lrs(make, total, peak)
    want = [linear_to_zero(t, total, warmup, peak) for t in range(total + 1)]
    np.testing.assert_allclose(want, got, rtol=0, atol=ATOL * peak)
    assert got[-1] == 0 and want[-1] == 0


def test_torch_linear_lr_rejects_a_zero_start_so_the_warmup_starts_at_peak_over_w():
    # `torch` 2.12.0、2.15.0 的 LinearLR 不收 start_factor = 0：从 0 开始的预热要用 LambdaLR；本文件的第一步是 peak/W
    p = torch.zeros(1, requires_grad=True)
    with pytest.raises(ValueError, match='Starting multiplicative factor expected to be greater than 0 and less or equal to 1.'):
        LinearLR(torch.optim.SGD([p], lr=1.0), start_factor=0.0)
    assert warmup_cosine(0, 100, 10, 0.3, 0.0) == pytest.approx(0.03, abs=1e-17)


def test_the_shapes_step_by_step():
    T, W, D, peak = 1000, 20, 200, 3.0
    # 预热：第 0 步是 peak/W（不是 0），第 W − 1 步到峰值，三种调度一样
    for f in (lambda t: warmup_cosine(t, T, W, peak, 0.3), lambda t: wsd(t, T, W, D, peak), lambda t: linear_to_zero(t, T, W, peak)):
        assert [f(0), f(9), f(19), f(20)] == [0.15, 1.5, 3.0, 3.0]
    # 余弦从预热结束量起：第 W 步是峰值，正中间（第 510 步）是 (peak + lr_min)/2，终点是 lr_min；cos 在 π/2 处差 6 × 10⁻¹⁷，容差 10⁻¹⁵，实测最多差 2.2 × 10⁻¹⁶
    assert warmup_cosine(510, T, W, peak, 0.3) == pytest.approx(1.65, abs=1e-15)
    assert warmup_cosine(1000, T, W, peak, 0.3) == pytest.approx(0.3, abs=1e-15)
    assert warmup_cosine(999, T, W, peak, 0.3) == pytest.approx(0.3 + 2.7 * math.sin(math.pi / 1960) ** 2, abs=1e-15)
    # WSD：第 T − D 步还是峰值，下一步少 peak/D，终点是 0；(1-sqrt) 在衰减段的四分之一处已经降了一半
    assert [wsd(t, T, W, D, peak) for t in (799, 800, 801, 900, 999, 1000)] == [3.0, 3.0, 2.985, 1.5, 0.015, 0.0]
    assert [wsd(t, T, W, D, peak, 'sqrt') for t in (800, 850, 1000)] == [3.0, 1.5, 0.0]
    # 线性降到 0：终点正好是 0，最后一步是 peak/(T − W)
    assert [linear_to_zero(t, T, W, peak) for t in (510, 999, 1000)] == [1.5, 3 / 980, 0.0]
    # 不预热时第 0 步就是峰值
    assert warmup_cosine(0, T, 0, peak, 0.3) == wsd(0, T, 0, D, peak) == linear_to_zero(0, T, 0, peak) == 3.0


def test_the_areas_under_the_three_schedules():
    # 面积 Σ_{t<T} η_t / η_max：预热 (W + 1)/2，余弦再加 floor·(T − W) + (1 − floor)(T − W + 1)/2，WSD 加 T − W − D 和 (D + 1)/2，线性加 (T − W + 1)/2
    # 1000 个数相加有舍入：容差 10⁻⁹，实测差 0（src/lib/lr-schedule.ts 的余弦那一项写法不同，在 Node 上差 2.3 × 10⁻¹³）
    T, W, D = 1000, 20, 200
    area = lambda f: sum(f(t) for t in range(T))  # noqa: E731
    assert area(lambda t: warmup_cosine(t, T, W, 1.0, 0.1)) == pytest.approx(549.95, abs=1e-9)
    assert area(lambda t: wsd(t, T, W, D, 1.0)) == pytest.approx(891, abs=1e-9)
    assert area(lambda t: linear_to_zero(t, T, W, 1.0)) == pytest.approx(501, abs=1e-9)
    # (1-sqrt) 的衰减段面积约 D/3 + 1/2 ≈ 67.18，比线性的 (D + 1)/2 = 100.5 小：同样从 T − D 开始，它降得更早
    sq = area(lambda t: wsd(t, T, W, D, 1.0, 'sqrt')) - 10.5 - 780
    assert sq == pytest.approx(67.18, abs=0.01)
    assert area(lambda t: wsd(t, T, W, D, 1.0)) - 10.5 - 780 == pytest.approx(100.5, abs=1e-9)


def test_schedule_guards_on_both_sides():
    for bad in (0, -1, 2.5, float('nan'), float('inf'), True, np.True_):
        with pytest.raises(ValueError, match=rf'^the total number of steps must be a positive integer, got {re.escape(_js(bad))}$'):
            linear_to_zero(0, bad, 0, 1.0)
    for bad in (-1, 100, 2.5, float('nan'), True):
        with pytest.raises(ValueError, match=rf'^the warmup must be an integer in \[0, total\), got {re.escape(_js(bad))}$'):
            warmup_cosine(0, 100, bad, 1.0, 0.0)
    for bad in (-1, 101, 0.5, float('nan'), np.False_):
        with pytest.raises(ValueError, match=rf'^the step must be an integer in \[0, total\], got {re.escape(_js(bad))}$'):
            wsd(bad, 100, 10, 20, 1.0)
    for bad in (0, -1e-3, float('inf'), float('nan'), True):
        with pytest.raises(ValueError, match=rf'^the peak learning rate must be a positive finite number, got {re.escape(_js(bad))}$'):
            linear_to_zero(5, 100, 10, bad)
    for bad in (-1e-9, 1.0001, float('nan'), True):
        with pytest.raises(ValueError, match=rf'^the final learning rate must be in \[0, peak\], got {re.escape(_js(bad))}$'):
            warmup_cosine(5, 100, 10, 1.0, bad)
    for bad in (0, 91, 2.5, float('nan'), True):
        with pytest.raises(ValueError, match=rf'^the decay must be an integer in \[1, total − warmup\], got {re.escape(_js(bad))}$'):
            wsd(5, 100, 10, bad, 1.0)
    with pytest.raises(ValueError, match=r"^the decay shape is 'linear' or 'sqrt', got 'cosine'$"):
        wsd(5, 100, 10, 20, 1.0, 'cosine')
    # 接受的一侧：边界上的值
    assert linear_to_zero(0, 1, 0, 1.0) == 1.0 and linear_to_zero(1, 1, 0, 1.0) == 0.0
    assert warmup_cosine(100, 100, 99, 1.0, 1.0) == 1.0 and warmup_cosine(5, 100, 0, 1.0, 0.0) > 0
    assert wsd(100, 100, 10, 90, 1.0) == 0.0 and wsd(99, 100, 10, 1, 1.0) == 1.0 and wsd(100, 100.0, 10.0, 1, 1.0) == 0.0


def _sf_by_the_paper(grad, x1, gamma, beta, steps):
    """2405.15682 v4 第 2 节的式 (3)–(5) 逐行照抄：x_1 = z_1，t = 1, 2, …，c_{t+1} = 1/(t + 1)；记下每一步的 y、z、x"""
    x = {1: np.array(x1, dtype=np.float64)}
    z = {1: x[1].copy()}
    y = {}
    for t in range(1, steps + 1):
        y[t] = (1 - beta) * z[t] + beta * x[t]  # (3)
        z[t + 1] = z[t] - gamma * grad(y[t], t)  # (4)
        c = 1 / (t + 1)
        x[t + 1] = (1 - c) * x[t] + c * z[t + 1]  # (5)
    return x, y, z


def _noisy_grad(seed, a):
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((200, a.size))
    return lambda y, t: a * y + 0.3 * noise[t - 1]


def test_schedule_free_sgd_is_equations_3_to_5_line_by_line():
    a = np.array([2.0, 0.5, 0.1])
    x1 = np.array([1.0, -2.0, 3.0])
    for beta in (0.0, 0.3, 0.9, 1.0):
        for steps in (1, 2, 7, 50):
            g = _noisy_grad(0, a)
            x, _, z = _sf_by_the_paper(g, x1, 0.1, beta, steps)
            gx, gz = schedule_free_sgd(g, x1, 0.1, beta, steps)
            # 同一串运算，逐个相等
            assert np.array_equal(gx, x[steps + 1]) and np.array_equal(gz, z[steps + 1])


def test_the_gradient_is_taken_at_y_and_x_is_the_running_mean_of_z():
    a = np.array([2.0, 0.5, 0.1])
    x1 = np.array([1.0, -2.0, 3.0])
    for beta in (0.0, 0.5, 0.9, 1.0):
        seen = []
        g = _noisy_grad(1, a)
        schedule_free_sgd(lambda y, t: (seen.append(y.copy()), g(y, t))[1], x1, 0.05, beta, 30)
        x, y, z = _sf_by_the_paper(g, x1, 0.05, beta, 30)
        assert all(np.array_equal(seen[t - 1], y[t]) for t in range(1, 31))
        # 每一个 β 下 x_{t+1} 都是 z_1 到 z_{t+1} 的等权平均（β 只改变梯度在哪里算）；逐步递推的平均和一次求和差几个 ulp，容差 10⁻¹⁴，实测最多 1.3 × 10⁻¹⁵
        for t in range(1, 31):
            np.testing.assert_allclose(x[t + 1], np.mean([z[i] for i in range(1, t + 2)], axis=0), rtol=0, atol=1e-14)
    # β = 0 时 y = z，z 就是普通的 SGD，x 是它的 Polyak–Ruppert 平均；β = 1 时 y = x，梯度在平均点上算（primal averaging，式 (6)–(7)）
    g = _noisy_grad(2, a)
    sgd = [x1.copy()]
    for t in range(1, 21):
        sgd.append(sgd[-1] - 0.05 * g(sgd[-1], t))
    x0, z0 = schedule_free_sgd(g, x1, 0.05, 0.0, 20)
    assert np.array_equal(z0, sgd[-1])
    # 容差 10⁻¹⁴，实测差 5.6 × 10⁻¹⁷
    np.testing.assert_allclose(x0, np.mean(sgd, axis=0), rtol=0, atol=1e-14)
    xp, zp = x1.copy(), x1.copy()
    for t in range(1, 21):
        zp = zp - 0.05 * g(xp, t)
        xp = (1 - 1 / (t + 1)) * xp + zp / (t + 1)
    x1b, _ = schedule_free_sgd(g, x1, 0.05, 1.0, 20)
    # 同一串运算只是写法不同：容差 10⁻¹⁵，实测差 0
    np.testing.assert_allclose(x1b, xp, rtol=0, atol=1e-15)


def test_theorem_1_the_bound_dg_over_sqrt_t_for_every_beta():
    # 定理 1：凸、G-Lipschitz 的 F，γ = D/(G√T) 时，任何 β ∈ [0, 1] 都有 F(x_T) − F(x*) ≤ DG/√T。
    # 这里 F(x) = G|x − x*|（一维、没有噪声），x_T 是 x_1 走 T − 1 步以后的点
    G, xs, x1 = 2.0, 0.7, np.array([3.2])
    D = abs(x1[0] - xs)
    for T in (10, 100, 1000):
        gamma = D / (G * math.sqrt(T))
        for beta in (0.0, 0.25, 0.5, 0.9, 1.0):
            x, _ = schedule_free_sgd(lambda y, t: G * np.sign(y - xs), x1, gamma, beta, T - 1)
            assert G * abs(x[0] - xs) <= D * G / math.sqrt(T)


def test_schedule_free_sgd_does_not_change_its_inputs_and_guards():
    x1 = np.array([1.0, 2.0])
    keep = x1.copy()
    schedule_free_sgd(lambda y, t: y, x1, 0.1, 0.9, 5)
    assert np.array_equal(x1, keep)
    for bad in ([], [1.0, float('nan')], [float('inf')]):
        with pytest.raises(ValueError, match=r'^the starting point must be a non-empty array of finite numbers$'):
            schedule_free_sgd(lambda y, t: y, bad, 0.1, 0.9, 5)
    for bad in (0, -0.1, float('inf'), float('nan'), True):
        with pytest.raises(ValueError, match=rf'^the learning rate must be a positive finite number, got {re.escape(_js(bad))}$'):
            schedule_free_sgd(lambda y, t: y, x1, bad, 0.9, 5)
    for bad in (-1e-9, 1.0001, float('nan'), np.True_):
        with pytest.raises(ValueError, match=rf'^beta must be in \[0, 1\], got {re.escape(_js(bad))}$'):
            schedule_free_sgd(lambda y, t: y, x1, 0.1, bad, 5)
    for bad in (0, -1, 2.5, float('nan'), True):
        with pytest.raises(ValueError, match=rf'^the number of steps must be a positive integer, got {re.escape(_js(bad))}$'):
            schedule_free_sgd(lambda y, t: y, x1, 0.1, 0.9, bad)
    for ok in (0.0, 1.0):
        schedule_free_sgd(lambda y, t: y, x1, 0.1, ok, 1)


def test_nqm_matches_a_seeded_simulation():
    # 固定种子：40 万条独立的轨迹，x ← x − η(h x + ξ)，ξ 的方差是 s2；均值和 x² 的均值与递推的差在 6 个标准误以内（各算各的标准误）
    h = np.array([0.5, 0.125, 0.03125])
    s2 = np.array([0.08, 0.02, 0.005])
    x0 = np.array([1.0, -1.0, 2.0])
    lrs = [warmup_cosine(t, 60, 6, 1.0, 0.1) for t in range(60)]
    rng = np.random.default_rng(14)
    x = np.tile(x0, (400_000, 1))
    for e in lrs:
        x = x - e * (h * x + np.sqrt(s2) * rng.standard_normal(x.shape))
    bias, noise = nqm(lrs, h, s2, x0)
    sim = (h * x**2).sum(axis=1) / 2
    se = sim.std() / math.sqrt(sim.size)
    assert abs(sim.mean() - (bias[-1] + noise[-1])) < 6 * se
    # 偏差那一半是均值的平方：m = Π(1 − η_t h) x0
    m = x0 * np.prod([1 - e * h for e in lrs], axis=0)
    assert bias[-1] == pytest.approx(float(h @ m**2 / 2), rel=1e-13)
    assert bias[0] == float(h @ x0**2 / 2) and noise[0] == 0
    assert len(bias) == len(noise) == 61


def test_the_stationary_variance_and_the_flat_direction():
    # 学习率不变，走得足够久：方差停在 η s2/(2h − ηh²)，不是 η s2/(2h)（ηh 不小时差得多）
    for lr, h, s2 in ((1.0, 0.5, 0.02), (0.3, 2.0, 1.0), (1.5, 1.0, 0.1)):
        _, noise = nqm([lr] * 4000, np.array([h]), np.array([s2]), np.array([0.0]))
        v = 2 * noise[-1] / h
        assert v == pytest.approx(stationary_variance(lr, h, s2), rel=1e-12)
        assert v != pytest.approx(lr * s2 / (2 * h), rel=0.05)
    # 图里的噪声和曲率成正比（s2 = σ²h）：loss 的期望里这一个方向的噪声是 ησ²h/(2(2 − ηh))
    assert 0.5 * 0.5 * stationary_variance(1.0, 0.5, 0.02 * 0.5) == pytest.approx(1.0 * 0.02 * 0.5 / (2 * (2 - 0.5)), rel=1e-15)
    # 最平的方向（h = 2⁻⁹）：−ln(m_T/m_0) 夹在 h Σ η 和 h Σ η/(1 − h) 之间，进度跟着面积走
    h = 2.0**-9
    for f in (lambda t: 1.0 if t >= 20 else (t + 1) / 20, lambda t: warmup_cosine(t, 1000, 20, 1.0, 0.1), lambda t: wsd(t, 1000, 20, 200, 1.0), lambda t: linear_to_zero(t, 1000, 20, 1.0)):
        lrs = [f(t) for t in range(1000)]
        bias, _ = nqm(lrs, np.array([h]), np.array([0.0]), np.array([1.0]))
        drop = -math.log(math.sqrt(bias[-1] / bias[0]))
        assert h * sum(lrs) <= drop <= h * sum(lrs) / (1 - h)
    for bad in ((1.0, 0.5, -1), (1.0, 4.0, 0.1), (1.0, 2.0, 0.1), (0, 1.0, 0.1), (1.0, 0, 0.1), (1.0, 0.5, float('inf'))):
        with pytest.raises(ValueError, match=rf'^needs lr > 0, h > 0, s2 ≥ 0 and lr·h < 2, got lr = {re.escape(_js(bad[0]))}, h = {re.escape(_js(bad[1]))}, s2 = {re.escape(_js(bad[2]))}$'):
            stationary_variance(*bad)
    # 边界的另一侧：ηh 刚好小于 2、s2 = 0 都收
    assert stationary_variance(1.0, 1.999, 0.1) > 0 and stationary_variance(1.0, 0.5, 0) == 0


def test_nqm_guards():
    h = np.array([0.5])
    with pytest.raises(ValueError, match=r'^the learning rates must be a non-empty list of non-negative finite numbers$'):
        nqm([], h, h, h)
    for bad in ([-0.1], [float('nan')], [[0.1]]):
        with pytest.raises(ValueError, match=r'^the learning rates must be a non-empty list of non-negative finite numbers$'):
            nqm(bad, h, h, h)
    with pytest.raises(ValueError, match=r'^h, s2 and x0 must be 1-D arrays of the same length$'):
        nqm([0.1], h, np.array([0.1, 0.2]), h)
    for bad_h, bad_s in ((np.array([0.0]), h), (h, np.array([-0.1])), (np.array([float('inf')]), h)):
        with pytest.raises(ValueError, match=r'^h must be positive, s2 non-negative, and all of them finite$'):
            nqm([0.1], bad_h, bad_s, h)
    x0 = np.array([1.0])
    nqm([0.0], h, np.array([0.0]), x0)
    assert x0[0] == 1.0


def _ts(name):
    src = open(os.path.join(ROOT, 'src', 'lib', 'anneal-recipes.ts'), encoding='utf-8').read()
    return float(re.search(rf'export const {name} = ([0-9.]+);', src).group(1))


S = '\u00a0×\u00a010'
TABLE = {
    0: [
        f'6.10{S}⁻⁵/6.10{S}⁻⁵/0/990.5 3.44{S}⁻⁴/3.44{S}⁻⁴/0/549.95 7.40{S}⁻⁵/7.40{S}⁻⁵/0/941 4.18{S}⁻⁴/4.18{S}⁻⁴/0/501',
        f'6.10{S}⁻⁵/6.10{S}⁻⁵/0/990.5 3.44{S}⁻⁴/3.44{S}⁻⁴/0/549.95 9.00{S}⁻⁵/9.00{S}⁻⁵/0/891 4.18{S}⁻⁴/4.18{S}⁻⁴/0/501',
        f'6.10{S}⁻⁵/6.10{S}⁻⁵/0/990.5 3.44{S}⁻⁴/3.44{S}⁻⁴/0/549.95 1.09{S}⁻⁴/1.09{S}⁻⁴/0/841 4.18{S}⁻⁴/4.18{S}⁻⁴/0/501',
        f'6.10{S}⁻⁵/6.10{S}⁻⁵/0/990.5 3.44{S}⁻⁴/3.44{S}⁻⁴/0/549.95 1.62{S}⁻⁴/1.62{S}⁻⁴/0/741 4.18{S}⁻⁴/4.18{S}⁻⁴/0/501',
    ],
    2: [
        f'1.27{S}⁻²/6.10{S}⁻⁵/1.26{S}⁻²/990.5 1.44{S}⁻³/3.44{S}⁻⁴/1.10{S}⁻³/549.95 1.87{S}⁻³/7.40{S}⁻⁵/1.80{S}⁻³/941 9.99{S}⁻⁴/4.18{S}⁻⁴/5.81{S}⁻⁴/501',
        f'1.27{S}⁻²/6.10{S}⁻⁵/1.26{S}⁻²/990.5 1.44{S}⁻³/3.44{S}⁻⁴/1.10{S}⁻³/549.95 1.37{S}⁻³/9.00{S}⁻⁵/1.28{S}⁻³/891 9.99{S}⁻⁴/4.18{S}⁻⁴/5.81{S}⁻⁴/501',
        f'1.27{S}⁻²/6.10{S}⁻⁵/1.26{S}⁻²/990.5 1.44{S}⁻³/3.44{S}⁻⁴/1.10{S}⁻³/549.95 1.16{S}⁻³/1.09{S}⁻⁴/1.05{S}⁻³/841 9.99{S}⁻⁴/4.18{S}⁻⁴/5.81{S}⁻⁴/501',
        f'1.27{S}⁻²/6.10{S}⁻⁵/1.26{S}⁻²/990.5 1.44{S}⁻³/3.44{S}⁻⁴/1.10{S}⁻³/549.95 9.78{S}⁻⁴/1.62{S}⁻⁴/8.16{S}⁻⁴/741 9.99{S}⁻⁴/4.18{S}⁻⁴/5.81{S}⁻⁴/501',
    ],
}


def test_figure_settings_are_read_from_anneal_recipes_ts():
    # mid-training-annealing 的图：预热 2%、余弦降到 10%、WSD 最后 20%，本图乘上 1000 步
    assert (_ts('AN_WARMUP'), _ts('AN_FLOOR'), _ts('AN_DECAY')) == (0.02, 0.1, 0.2)
    assert FIG_WARMUP == round(_ts('AN_WARMUP') * FIG_T) and FIG_FLOOR == _ts('AN_FLOOR')
    assert round(_ts('AN_DECAY') * FIG_T) == FIG_DECAYS[1]
    assert FIG_CURV == (0.5, 0.125, 0.03125, 0.0078125, 0.001953125)
    assert FIG_KINDS == ('const', 'cos', 'wsd', 'lin') and FIG_NOISES == (0, 0.004, 0.02, 0.1)
    # 图的三种有衰减的调度就是本文件的三种，峰值 1、预热 20 步
    for t in range(0, 1001, 7):
        # 余弦那一项的乘除次序不同：容差 10⁻¹⁵，实测最多差 2.2 × 10⁻¹⁶
        assert figure_lr('cos', t, 200) == pytest.approx(warmup_cosine(t, 1000, 20, 1.0, 0.1), abs=1e-15)
        assert figure_lr('wsd', t, 300) == wsd(t, 1000, 20, 300, 1.0)
        assert figure_lr('lin', t, 100) == linear_to_zero(t, 1000, 20, 1.0)


def test_figure_twins_match_the_typescript_readouts_with_the_same_guards():
    line = lambda di, si: ' '.join(  # noqa: E731
        '/'.join(figure_readouts(di, si)['rows'][k][c] for c in ('loss', 'bias', 'noise', 'area')) for k in FIG_KINDS
    )
    for si, rows in TABLE.items():
        assert [line(di, si) for di in range(4)] == rows
    r = figure_readouts(1, 2)
    assert (r['decay'], r['noise']) == ('200\u00a0步（20%）', '0.02')
    assert [figure_readouts(di, 0)['decay'] for di in range(4)] == ['100\u00a0步（10%）', '200\u00a0步（20%）', '300\u00a0步（30%）', '500\u00a0步（50%）']
    assert [figure_readouts(1, si)['noise'] for si in range(4)] == ['0', '0.004', '0.02', '0.1']
    # 噪声 0.004 和 0.1 的两档：默认的衰减段
    assert line(1, 1) == f'2.59{S}⁻³/6.10{S}⁻⁵/2.53{S}⁻³/990.5 5.63{S}⁻⁴/3.44{S}⁻⁴/2.19{S}⁻⁴/549.95 3.47{S}⁻⁴/9.00{S}⁻⁵/2.57{S}⁻⁴/891 5.34{S}⁻⁴/4.18{S}⁻⁴/1.16{S}⁻⁴/501'
    assert line(1, 3) == f'6.32{S}⁻²/6.10{S}⁻⁵/6.32{S}⁻²/990.5 5.83{S}⁻³/3.44{S}⁻⁴/5.48{S}⁻³/549.95 6.51{S}⁻³/9.00{S}⁻⁵/6.42{S}⁻³/891 3.32{S}⁻³/4.18{S}⁻⁴/2.90{S}⁻³/501'
    # 每个非零的读数离进位的中点在末位的 0.02 以外（和 TypeScript 的 toExponential 只在正好的中点上可能不同）
    for d in FIG_DECAYS:
        for s2 in FIG_NOISES:
            for k in FIG_KINDS:
                b, n, _ = figure_run(k, d, s2)
                for x in (b, n, b + n):
                    if x:
                        f = (x / 10 ** math.floor(math.log10(x)) * 100) % 1
                        assert abs(f - 0.5) > 0.02, (k, d, s2, x)
    assert [figure_fmt(x) for x in (0.0126, 9.99e-4, 6.099e-5, 0.09999, 0)] == [f'1.26{S}⁻²', f'9.99{S}⁻⁴', f'6.10{S}⁻⁵', f'1.00{S}⁻¹', '0']
    assert [figure_area_fmt(x) for x in (990.5, 549.9500000000003, 740.9999999999999, 0, 1000)] == ['990.5', '549.95', '741', '0', '1000']
    # 守卫和 src/lib/lr-schedule.ts 一样，数照 TypeScript 的 String 打印
    for bad in ('', 'cosine', 'WSD'):
        with pytest.raises(ValueError, match=rf'^the schedule is one of const, cos, wsd, lin, got {re.escape(bad)}$'):
            figure_lr(bad, 0, 200)
    for bad in (-1, 1001, 2.5, float('nan'), True):
        with pytest.raises(ValueError, match=rf'^the step is an integer in \[0, 1000\], got {re.escape(_js(bad))}$'):
            figure_lr('cos', bad, 200)
    for bad in (0, 150, 1000, float('nan'), np.True_):
        with pytest.raises(ValueError, match=rf'^the decay length is one of 100, 200, 300, 500, got {re.escape(_js(bad))}$'):
            figure_lr('wsd', 500, bad)
    for bad in (0.01, -0.02, float('nan'), True):
        with pytest.raises(ValueError, match=rf'^the noise is one of 0, 0.004, 0.02, 0.1, got {re.escape(_js(bad))}$'):
            figure_run('cos', 200, bad)
    for bad in (-1, 4, 0.5, float('nan'), True):
        with pytest.raises(ValueError, match=rf'^the decay switch is an integer in \[0, 3\], got {re.escape(_js(bad))}$'):
            figure_readouts(bad, 2)
        with pytest.raises(ValueError, match=rf'^the noise switch is an integer in \[0, 3\], got {re.escape(_js(bad))}$'):
            figure_readouts(1, bad)
    for bad in (-1e-9, 0.1, 1, float('nan'), float('inf')):
        with pytest.raises(ValueError, match=rf'^a value in \[0, 0.1\), got {re.escape(_js(bad))}$'):
            figure_fmt(bad)
    for bad in (-0.01, 1000.01, float('nan')):
        with pytest.raises(ValueError, match=rf'^an area in \[0, 1000\], got {re.escape(_js(bad))}$'):
            figure_area_fmt(bad)
    assert figure_readouts(1.0, 2.0) == figure_readouts(1, 2)
    assert figure_lr('lin', 0, 100) == 0.05 and figure_lr('lin', 1000, 500) == 0


def test_the_calc_answer_numbers():
    # T = 10000、W = 200、峰值 3 × 10⁻⁴、余弦降到 10%：第 5100 步余弦是 1.65 × 10⁻⁴，WSD（最后 20%）还是峰值，线性降到 0 是 1.5 × 10⁻⁴
    T, W, peak = 10_000, 200, 3e-4
    assert warmup_cosine(5100, T, W, peak, 0.1 * peak) == pytest.approx(1.65e-4, abs=1e-18)
    assert wsd(5100, T, W, 2000, peak) == peak
    assert linear_to_zero(5100, T, W, peak) == pytest.approx(1.5e-4, abs=1e-18)
    # WSD 从第 8000 步开始衰减；第 9000 步是 1.5 × 10⁻⁴，(1-sqrt) 是 (1 − √0.5)·峰值 ≈ 8.79 × 10⁻⁵
    assert wsd(7999, T, W, 2000, peak) == wsd(8000, T, W, 2000, peak) == peak > wsd(8001, T, W, 2000, peak)
    assert wsd(9000, T, W, 2000, peak) == pytest.approx(1.5e-4, abs=1e-18)
    assert wsd(9000, T, W, 2000, peak, 'sqrt') == pytest.approx(8.79e-5, abs=1e-7)
    # 衰减段每步少 1.5 × 10⁻⁷（两个相近的数相减，容差 10⁻¹⁸，实测差 3.1 × 10⁻²⁰）；第 9000 步余弦的 u = 8800/9800 ≈ 0.898，学习率约 3.69 × 10⁻⁵，线性降到 0 约 3.06 × 10⁻⁵，比余弦低
    assert wsd(8000, T, W, 2000, peak) - wsd(8001, T, W, 2000, peak) == pytest.approx(1.5e-7, abs=1e-18)
    assert round(8800 / 9800, 3) == 0.898
    assert f'{warmup_cosine(9000, T, W, peak, 0.1 * peak):.2e}' == '3.69e-05'
    assert f'{linear_to_zero(9000, T, W, peak):.2e}' == '3.06e-05'
    assert linear_to_zero(9000, T, W, peak) < warmup_cosine(9000, T, W, peak, 0.1 * peak)
    # 面积（按峰值的步数）：余弦 5490.95，WSD 8901，线性降到 0 是 5001；1 万个数相加，容差 10⁻⁸，实测差 0
    area = lambda f: sum(f(t) for t in range(T)) / peak  # noqa: E731
    assert area(lambda t: warmup_cosine(t, T, W, peak, 0.1 * peak)) == pytest.approx(5490.95, abs=1e-8)
    assert area(lambda t: wsd(t, T, W, 2000, peak)) == pytest.approx(8901, abs=1e-8)
    assert area(lambda t: linear_to_zero(t, T, W, peak)) == pytest.approx(5001, abs=1e-8)
```

- [ ] **Step 2: 跑 pytest，确认失败**

Run: `npm run test:py -- solutions/optimization/test_schedules.py`
Expected：收集时报 `ModuleNotFoundError: No module named 'schedules'`（`1 error`）。

- [ ] **Step 3: 解法**

新建 `solutions/optimization/schedules.py`：

```python
"""学习率调度（lr-schedules 的解法）：预热加余弦、WSD、线性降到 0 三种调度，schedule-free SGD，带噪声的二次函数，纯 Python 和 NumPy。

三种调度都返回第 t 步的学习率（t = 0, 1, …, total − 1 是训练的步，t = total 只是终点）。预热都是 t < warmup 时 peak·(t + 1)/warmup，
第 warmup − 1 步到峰值，warmup = 0 时不预热；测试拿 `torch` 2.12.0、2.15.0 的 `LinearLR`、`CosineAnnealingLR`、`LambdaLR`、
`SequentialLR` 拼出同样的调度逐步核对。WSD 的衰减段可以是线性的，也可以是 2405.18392 v3 第 3.2 节的 (1-sqrt)。
schedule_free_sgd 照 2405.15682 v4 第 2 节的式 (3)–(5) 写，`torch` 里没有它，测试拿逐行照抄的式子和它的性质核对。
nqm 是带噪声的二次函数上每个方向的均值和方差的逐步递推（本页自己推的）；figure_* 是图的孪生，和 src/lib/lr-schedule.ts 的读数逐个对上。
"""
import decimal
import math
import numbers

import numpy as np


def _num(x):
    """和 TypeScript 的 number 对应：int、float 和 NumPy 的数都算，bool 不算"""
    return isinstance(x, numbers.Real) and not isinstance(x, (bool, np.bool_))


def _js(x):
    """标量按 TypeScript 的 String(x) 打印（NaN、Infinity、2 而不是 2.0），错误信息和 src/lib/lr-schedule.ts 的一样"""
    if not _num(x):
        return repr(x)
    x = float(x)
    if math.isnan(x):
        return 'NaN'
    if math.isinf(x):
        return 'Infinity' if x > 0 else '-Infinity'
    # repr 给出最短的能还原的数字，和 JavaScript 的一样；小数点和指数照 ECMAScript 的 Number::toString 放
    t = decimal.Decimal(repr(abs(x))).normalize().as_tuple()
    d = ''.join(map(str, t.digits))
    k, n = len(d), len(d) + t.exponent
    if k <= n <= 21:
        out = d + '0' * (n - k)
    elif 0 < n <= 21:
        out = f'{d[:n]}.{d[n:]}'
    elif -6 < n <= 0:
        out = '0.' + '0' * -n + d
    else:
        out = d[0] + (f'.{d[1:]}' if k > 1 else '') + f'e{"+" if n > 0 else "-"}{abs(n - 1)}'
    return ('-' if x < 0 else '') + out


def _int(x):
    return _num(x) and math.isfinite(x) and x == int(x)


def _check_run(t, total, warmup, peak):
    if not (_int(total) and total >= 1):
        raise ValueError(f'the total number of steps must be a positive integer, got {_js(total)}')
    if not (_int(warmup) and 0 <= warmup < total):
        raise ValueError(f'the warmup must be an integer in [0, total), got {_js(warmup)}')
    if not (_int(t) and 0 <= t <= total):
        raise ValueError(f'the step must be an integer in [0, total], got {_js(t)}')
    if not (_num(peak) and math.isfinite(peak) and peak > 0):
        raise ValueError(f'the peak learning rate must be a positive finite number, got {_js(peak)}')


def _check_floor(lr_min, peak):
    if not (_num(lr_min) and 0 <= lr_min <= peak):
        raise ValueError(f'the final learning rate must be in [0, peak], got {_js(lr_min)}')


def _check_decay(decay, total, warmup, shape):
    if not (_int(decay) and 1 <= decay <= total - warmup):
        raise ValueError(f'the decay must be an integer in [1, total − warmup], got {_js(decay)}')
    if shape not in ('linear', 'sqrt'):
        raise ValueError(f"the decay shape is 'linear' or 'sqrt', got {shape!r}")


# @region:main
def warmup_cosine(t, total, warmup, peak, lr_min):
    # @step:1 预热，前 warmup 步线性升，第 warmup − 1 步到峰值
    _check_run(t, total, warmup, peak)
    _check_floor(lr_min, peak)
    if t < warmup:
        return peak * (t + 1) / warmup
    # @step:2 余弦从预热结束量起，半个周期走到终点，从峰值降到 lr_min
    x = (t - warmup) / (total - warmup)
    return lr_min + (peak - lr_min) * (1 + math.cos(math.pi * x)) / 2  # @hl:cos


def wsd(t, total, warmup, decay, peak, shape='linear'):
    # @step:3 WSD 先预热、再恒定，最后 decay 步降到 0
    _check_run(t, total, warmup, peak)
    _check_decay(decay, total, warmup, shape)
    if t < warmup:
        return peak * (t + 1) / warmup
    if t < total - decay:
        return peak
    if shape == 'linear':
        return peak * (total - t) / decay  # @hl:wsd
    # 💡 (1-sqrt) 一开始降得快，后面慢：同样的步数里面积比线性的小
    drop = math.sqrt((t - (total - decay)) / decay)
    return peak * (1 - drop)


def linear_to_zero(t, total, warmup, peak):
    # @step:4 线性降到 0，从预热结束一直降，终点正好是 0
    _check_run(t, total, warmup, peak)
    if t < warmup:
        return peak * (t + 1) / warmup
    return peak * (total - t) / (total - warmup)  # @hl:lin


def schedule_free_sgd(grad, x1, lr, beta, steps):
    # @step:5 z 是 SGD 走的序列，x 是 z 的平均，梯度在两者之间的 y 上算
    x1 = np.asarray(x1, dtype=np.float64)
    _check_sf(x1, lr, beta, steps)
    x, z = x1.copy(), x1.copy()
    for t in range(1, int(steps) + 1):
        # ⚠️ y 只用来算梯度，评估、保存用的是 x
        y = (1 - beta) * z + beta * x
        z = z - lr * np.asarray(grad(y, t), dtype=np.float64)
        # @step:6 c = 1/(t + 1)，x 是 z_1 到 z_{t+1} 的等权平均
        c = 1 / (t + 1)
        x = (1 - c) * x + c * z
    return x, z
# @endregion


def _check_sf(x1, lr, beta, steps):
    if x1.size == 0 or not np.all(np.isfinite(x1)):
        raise ValueError('the starting point must be a non-empty array of finite numbers')
    if not (_num(lr) and math.isfinite(lr) and lr > 0):
        raise ValueError(f'the learning rate must be a positive finite number, got {_js(lr)}')
    if not (_num(beta) and 0 <= beta <= 1):
        raise ValueError(f'beta must be in [0, 1], got {_js(beta)}')
    if not (_int(steps) and steps >= 1):
        raise ValueError(f'the number of steps must be a positive integer, got {_js(steps)}')


def nqm(lrs, h, s2, x0):
    """带噪声的二次函数 Σ h_i x_i²/2：每一步的随机梯度是 h_i x_i 加上零均值、方差 s2_i 的噪声。
    返回每一步以后（含第 0 步）loss 的期望的两部分：偏差 Σ h m²/2 和噪声 Σ h v/2，m、v 是 x 的均值和方差。"""
    lrs = np.asarray(lrs, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64)
    s2 = np.asarray(s2, dtype=np.float64)
    m = np.array(x0, dtype=np.float64)
    if lrs.ndim != 1 or lrs.size == 0 or not np.all(np.isfinite(lrs)) or np.any(lrs < 0):
        raise ValueError('the learning rates must be a non-empty list of non-negative finite numbers')
    if not (h.shape == s2.shape == m.shape and h.ndim == 1 and h.size >= 1):
        raise ValueError('h, s2 and x0 must be 1-D arrays of the same length')
    if not (np.all(np.isfinite(h)) and np.all(h > 0) and np.all(np.isfinite(s2)) and np.all(s2 >= 0) and np.all(np.isfinite(m))):
        raise ValueError('h must be positive, s2 non-negative, and all of them finite')
    v = np.zeros_like(m)
    bias, noise = [float(h @ m**2 / 2)], [0.0]
    for e in lrs:
        q = 1 - e * h
        m = q * m
        v = q * q * v + e * e * s2
        bias.append(float(h @ m**2 / 2))
        noise.append(float(h @ v / 2))
    return np.array(bias), np.array(noise)


def stationary_variance(lr, h, s2):
    """学习率不变时方差的不动点：v = (1 − ηh)² v + η² s2 的解 η s2/(2h − ηh²)，要 0 < ηh < 2"""
    if not (_num(lr) and _num(h) and _num(s2) and lr > 0 and h > 0 and s2 >= 0 and math.isfinite(s2) and lr * h < 2):
        raise ValueError(f'needs lr > 0, h > 0, s2 ≥ 0 and lr·h < 2, got lr = {_js(lr)}, h = {_js(h)}, s2 = {_js(s2)}')
    return lr * s2 / (2 * h - lr * h * h)


# 图的设定：和 src/lib/lr-schedule.ts 一样（预热、余弦的终点、衰减段的初值读 src/lib/anneal-recipes.ts，测试从那个文件里读出来核对）
FIG_T = 1000
FIG_WARMUP = 20
FIG_FLOOR = 0.1
FIG_KINDS = ('const', 'cos', 'wsd', 'lin')
FIG_DECAYS = (100, 200, 300, 500)
FIG_NOISES = (0, 0.004, 0.02, 0.1)
FIG_CURV = tuple(2.0 ** -(1 + 2 * i) for i in range(5))
_SUP = str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹')


def figure_lr(kind, t, d):
    """lsLr 的孪生：第 t 步的学习率（峰值是 1）"""
    if kind not in FIG_KINDS:
        raise ValueError(f'the schedule is one of const, cos, wsd, lin, got {kind}')
    if not (_int(t) and 0 <= t <= FIG_T):
        raise ValueError(f'the step is an integer in [0, 1000], got {_js(t)}')
    if not (_num(d) and d in FIG_DECAYS):
        raise ValueError(f'the decay length is one of 100, 200, 300, 500, got {_js(d)}')
    W = FIG_WARMUP
    if t < W:
        return (t + 1) / W
    if kind == 'const':
        return 1.0
    if kind == 'cos':
        return FIG_FLOOR + (1 - FIG_FLOOR) * (1 + math.cos(math.pi * (t - W) / (FIG_T - W))) / 2
    if kind == 'wsd':
        return 1.0 if t < FIG_T - d else (FIG_T - t) / d
    return (FIG_T - t) / (FIG_T - W)


def figure_run(kind, d, s2):
    """lsRun 的孪生：1000 步以后的偏差、噪声和面积，都除以起点的 loss"""
    if not (_num(s2) and s2 in FIG_NOISES):
        raise ValueError(f'the noise is one of 0, 0.004, 0.02, 0.1, got {_js(s2)}')
    lrs = [figure_lr(kind, t, d) for t in range(FIG_T)]
    h = np.array(FIG_CURV)
    bias, noise = nqm(lrs, h, s2 * h, np.ones(5))
    L0 = bias[0]
    area = 0.0
    for e in lrs:
        area += e  # 和 TypeScript 一样逐个相加
    return bias[-1] / L0, noise[-1] / L0, area


def figure_fmt(x):
    """lsFmt 的孪生：0 写 0，别的写三位有效数字 a × 10⁻ᵏ，数和乘号之间是不换行的空格"""
    if not (_num(x) and 0 <= x < 0.1):
        raise ValueError(f'a value in [0, 0.1), got {_js(x)}')
    if x == 0:
        return '0'
    a, e = f'{x:.2e}'.split('e')
    return f'{a}\u00a0×\u00a010{str(int(e)).translate(_SUP)}'


def figure_area_fmt(x):
    """lsAreaFmt 的孪生：最多两位小数，去掉末尾的 0"""
    if not (_num(x) and 0 <= x <= FIG_T):
        raise ValueError(f'an area in [0, 1000], got {_js(x)}')
    return _js(float(f'{x:.2f}'))


def figure_readouts(di, si):
    """lsReadouts 的孪生：每种调度一行 loss/偏差/噪声/面积"""
    if not (_int(di) and 0 <= di <= 3):
        raise ValueError(f'the decay switch is an integer in [0, 3], got {_js(di)}')
    if not (_int(si) and 0 <= si <= 3):
        raise ValueError(f'the noise switch is an integer in [0, 3], got {_js(si)}')
    d, s2 = FIG_DECAYS[int(di)], FIG_NOISES[int(si)]
    rows = {}
    for k in FIG_KINDS:
        b, n, a = figure_run(k, d, s2)
        rows[k] = {'area': figure_area_fmt(a), 'loss': figure_fmt(b + n), 'bias': figure_fmt(b), 'noise': figure_fmt(n)}
    return {'decay': f'{d}\u00a0步（{_js(100 * d / FIG_T)}%）', 'noise': _js(s2), 'rows': rows}
```

region 里是三种调度和 schedule-free SGD，页面的「手撕」一节只显示这一段；`nqm`、`stationary_variance` 和图的孪生在 region 外面，测试用它们核对推导和图。三种调度和 `torch` 2.12.0、2.15.0 的 `torch.optim.lr_scheduler` 逐步对：预热是 `LinearLR(start_factor=1/W, total_iters=W - 1)`（`LinearLR` 不收 `start_factor=0`，所以预热从 $\eta_{\max}/W$ 起步，第 $W - 1$ 步到峰值），余弦是从预热结束量起的 `CosineAnnealingLR(T_max=T - W, eta_min)`，WSD 的恒定段是 `LambdaLR(lambda e: 1.0)`，线性衰减是 `LinearLR(1, 0, D)`、1-sqrt 是 `LambdaLR`，线性降到 0 是 `LinearLR(1, 0, T - W)`，拼起来用 `SequentialLR`。两个版本的 `SequentialLR` 只在有一个里程碑是 0 时做法不同（2.15.0 用 `bisect_right` 找起点），测试在不预热时不套它，所以只钉两个版本一样的行为。`torch` 按上一步的学习率乘一个比值递推，舍入一步步累积，容差取峰值的 $10^{-13}$（`rtol=0`），实测最多差峰值的 $5.1\times10^{-15}$。schedule-free SGD 和 2405.15682 v4 的式 (3)–(5) 逐行照抄的版本做同一串运算，逐个相等；$x$ 是 $z$ 的等权平均，和 $\beta$ 无关。带噪声的二次函数用 40 万条固定种子的轨迹的平均核对递推（6 个标准误以内），不依赖墙钟或 libm 的最后一位。

- [ ] **Step 4: 跑 pytest，确认通过**

Run: `npm run test:py -- solutions/optimization/test_schedules.py`，再用 `/private/tmp/p8d-t215/bin/python -m pytest solutions/optimization/test_schedules.py` 跑一次（没有这个 venv 就跳过）
Expected：两次都是 `26 passed`（`torch` 2.12.0 和 2.15.0）。跑完 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/optimization/test_schedules.py -o addopts= -q`，看到失败后恢复（先 `cp solutions/optimization/schedules.py .superpowers/sdd/14c-logs/bak/schedules.py.bak`，看完 `cp` 回来，再 `cmp`；每次跑之前清掉 `__pycache__`）。都改 `solutions/optimization/schedules.py`：

`solutions/optimization/schedules.py`：

1. `    if t < warmup:\n        return peak * (t + 1) / warmup\n    # @step:2` 改成 `    if t < warmup:\n        return peak * t / warmup\n    # @step:2`（余弦的预热从 0 起步（少一步））：`9 failed`
2. `    if t < warmup:\n        return peak * (t + 1) / warmup\n    # @step:2` 改成 `    if t <= warmup:\n        return peak * (t + 1) / warmup\n    # @step:2`（余弦的预热多一步）：`8 failed`
3. `        return peak * (t + 1) / warmup\n    if t < total - decay:` 改成 `        return peak * t / warmup\n    if t < total - decay:`（WSD 的预热从 0 起步）：`7 failed`
4. `        return peak * (t + 1) / warmup\n    return peak * (total - t) / (total - warmup)` 改成 `        return peak * (t + 2) / warmup\n    return peak * (total - t) / (total - warmup)`（线性降到 0 的预热早一步到峰值）：`6 failed`
5. `    return lr_min + (peak - lr_min) * (1 + math.cos(math.pi * x)) / 2  # @hl:cos` 改成 `    return peak * (1 + math.cos(math.pi * x)) / 2  # @hl:cos`（余弦丢了终点 lr_min）：`9 failed`
6. `    return lr_min + (peak - lr_min) * (1 + math.cos(math.pi * x)) / 2  # @hl:cos` 改成 `    return 2 * lr_min + (peak - 2 * lr_min) * (1 + math.cos(math.pi * x)) / 2  # @hl:cos`（余弦的终点翻倍）：`9 failed`
7. `    x = (t - warmup) / (total - warmup)\n` 改成 `    x = (t - warmup) / total\n`（余弦的半个周期写成 T）：`7 failed`
8. `    x = (t - warmup) / (total - warmup)\n` 改成 `    x = t / total\n`（余弦从第 0 步量起）：`7 failed`
9. `    x = (t - warmup) / (total - warmup)\n` 改成 `    x = (t - warmup) / (total - warmup - 1)\n`（余弦早一步到终点）：`9 failed`
10. `    if t < total - decay:\n` 改成 `    if t < total - decay + 2:\n`（WSD 晚一步开始衰减（第 T − D + 1 步还是峰值））：`8 failed`
11. `    if t < total - decay:\n` 改成 `    if t < total - decay // 2:\n`（WSD 的衰减段只用了一半）：`8 failed`
12. `        return peak * (total - t) / decay  # @hl:wsd` 改成 `        return peak * (total - t - 1) / decay  # @hl:wsd`（WSD 早一步降到 0）：`9 failed`
13. `    if shape == 'linear':\n` 改成 `    if shape != 'linear':\n`（线性和 (1-sqrt) 对调）：`8 failed`
14. `    return peak * (1 - drop)\n` 改成 `    return peak * (1 + math.cos(math.pi * drop ** 2)) / 2\n`（(1-sqrt) 换成余弦形的衰减）：`7 failed`
15. `    drop = math.sqrt((t - (total - decay)) / decay)\n` 改成 `    drop = (t - (total - decay)) / decay\n`（(1-sqrt) 不开方，成了线性）：`7 failed`
16. `    return peak * (total - t) / (total - warmup)  # @hl:lin` 改成 `    return peak * (total - t + 1) / (total - warmup + 1)  # @hl:lin`（线性降到 0 的终点停在 0 上面）：`8 failed`
17. `    return peak * (total - t) / (total - warmup)  # @hl:lin` 改成 `    return peak * (total - t) / total  # @hl:lin`（线性降到 0 从第 0 步量起）：`6 failed`
18. `    if not (_int(warmup) and 0 <= warmup < total):` 改成 `    if not (_int(warmup) and 0 <= warmup <= total):`（预热可以等于总步数）：`1 failed`
19. `    if not (_int(decay) and 1 <= decay <= total - warmup):` 改成 `    if not (_int(decay) and 1 <= decay <= total):`（衰减段可以压进预热）：`1 failed`
20. `    if not (_num(lr_min) and 0 <= lr_min <= peak):` 改成 `    if not (_num(lr_min) and 0 <= lr_min < peak):`（终点不能等于峰值）：`2 failed`
21. `    if not (_num(peak) and math.isfinite(peak) and peak > 0):` 改成 `    if not (_num(peak) and peak > 0):`（峰值收无穷大）：`1 failed`
22. `    return isinstance(x, numbers.Real) and not isinstance(x, (bool, np.bool_))` 改成 `    return isinstance(x, numbers.Real)`（守卫收 bool）：`3 failed`
23. `        y = (1 - beta) * z + beta * x\n` 改成 `        y = beta * z + (1 - beta) * x\n`（β 和 1 − β 对调）：`2 failed`
24. `        z = z - lr * np.asarray(grad(y, t), dtype=np.float64)\n` 改成 `        z = z - lr * np.asarray(grad(x, t), dtype=np.float64)\n`（梯度在 x 上算）：`2 failed`
25. `        z = z - lr * np.asarray(grad(y, t), dtype=np.float64)\n` 改成 `        z = z - lr * np.asarray(grad(z, t), dtype=np.float64)\n`（梯度在 z 上算）：`2 failed`
26. `        c = 1 / (t + 1)\n` 改成 `        c = 1 / t\n`（c 写成 1/t）：`2 failed`
27. `        c = 1 / (t + 1)\n` 改成 `        c = 0.1\n`（c 写成常数）：`3 failed`
28. `    return x, z\n# @endregion` 改成 `    return (1 - beta) * z + beta * x, z\n# @endregion`（返回 y 而不是 x）：`2 failed`
29. `    x, z = x1.copy(), x1.copy()\n    for t in range(1, int(steps) + 1):\n        # ⚠️ y 只用来算梯度，评估、保存用的是 x\n        y = (1 - beta) * z + beta * x\n        z = z - lr * np.asarray(grad(y, t), dtype=np.float64)\n        # @step:6 c = 1/(t + 1)，x 是 z_1 到 z_{t+1} 的等权平均\n        c = 1 / (t + 1)\n        x = (1 - c) * x + c * z\n` 改成 `    x, z = x1, x1.copy()\n    for t in range(1, int(steps) + 1):\n        # ⚠️ y 只用来算梯度，评估、保存用的是 x\n        y = (1 - beta) * z + beta * x\n        z = z - lr * np.asarray(grad(y, t), dtype=np.float64)\n        # @step:6 c = 1/(t + 1)，x 是 z_1 到 z_{t+1} 的等权平均\n        c = 1 / (t + 1)\n        x *= 1 - c\n        x += c * z\n`（x 不拷贝，原地更新，改了调用者的数组）：`2 failed`
30. `    for t in range(1, int(steps) + 1):\n` 改成 `    for t in range(1, int(steps)):\n`（少走一步）：`2 failed`
31. `    if not (_num(beta) and 0 <= beta <= 1):` 改成 `    if not (_num(beta) and 0 <= beta < 1):`（β 不收 1）：`4 failed`
32. `        v = q * q * v + e * e * s2\n` 改成 `        v = q * v + e * e * s2\n`（方差乘 (1 − ηh) 而不是它的平方）：`3 failed`
33. `        v = q * q * v + e * e * s2\n` 改成 `        v = q * q * v + e * s2\n`（噪声项不乘 η²）：`3 failed`
34. `    return lr * s2 / (2 * h - lr * h * h)\n` 改成 `    return lr * s2 / (2 * h)\n`（不动点的分母省掉 ηh²）：`1 failed`
35. `lr > 0 and h > 0 and s2 >= 0 and math.isfinite(s2) and lr * h < 2):` 改成 `lr > 0 and h > 0 and s2 >= 0 and math.isfinite(s2) and lr * h <= 2):`（不动点收 ηh = 2）：`1 failed`
36. `        q = 1 - e * h\n` 改成 `        q = 1 - h\n`（均值的收缩不乘学习率）：`3 failed`
37. `        bias.append(float(h @ m**2 / 2))\n` 改成 `        bias.append(float(h @ m**2))\n`（偏差少除以 2）：`3 failed`
38. `        noise.append(float(h @ v / 2))\n` 改成 `        noise.append(float(h @ v))\n`（噪声少除以 2）：`3 failed`
39. `FIG_WARMUP = 20\n` 改成 `FIG_WARMUP = 25\n`（图的预热改成 25 步）：`2 failed`
40. `FIG_FLOOR = 0.1\n` 改成 `FIG_FLOOR = 0.05\n`（图的余弦降到 5%）：`2 failed`
41. `FIG_CURV = tuple(2.0 ** -(1 + 2 * i) for i in range(5))` 改成 `FIG_CURV = tuple(2.0 ** -(1 + i) for i in range(5))`（曲率每个方向减半而不是 1/4）：`2 failed`
42. `    bias, noise = nqm(lrs, h, s2 * h, np.ones(5))\n` 改成 `    bias, noise = nqm(lrs, h, s2 * np.ones(5), np.ones(5))\n`（噪声不随曲率变）：`1 failed`
43. `    a, e = f'{x:.2e}'.split('e')\n` 改成 `    a, e = f'{x:.1e}'.split('e')\n`（两位有效数字）：`1 failed`
44. `    return f'{a}\u00a0×\u00a010{str(int(e)).translate(_SUP)}'\n` 改成 `    return f'{a} × 10{str(int(e)).translate(_SUP)}'\n`（数和乘号之间用普通的空格）：`1 failed`
45. `    return {'decay': f'{d}\u00a0步（` 改成 `    return {'decay': f'{d} 步（`（衰减段的「步」前面用普通的空格）：`1 failed`
46. `    return _js(float(f'{x:.2f}'))\n` 改成 `    return _js(float(f'{x:.1f}'))\n`（面积只留一位小数）：`1 failed`
47. `        return 1.0 if t < FIG_T - d else (FIG_T - t) / d\n` 改成 `        return 1.0 if t < FIG_T - d else (FIG_T - t) / (d + 1)\n`（图的 WSD 衰减段多一步）：`2 failed`
48. `        return FIG_FLOOR + (1 - FIG_FLOOR) * (1 + math.cos(math.pi * (t - W) / (FIG_T - W))) / 2\n` 改成 `        return FIG_FLOOR + (1 - FIG_FLOOR) * (1 + math.cos(math.pi * (t - W) / FIG_T)) / 2\n`（图的余弦半周期写成 T）：`2 failed`
49. `'bias': figure_fmt(b), 'noise': figure_fmt(n)}` 改成 `'bias': figure_fmt(n), 'noise': figure_fmt(b)}`（偏差和噪声对调）：`1 failed`
50. `FIG_DECAYS = (100, 200, 300, 500)\n` 改成 `FIG_DECAYS = (100, 200, 400, 500)\n`（衰减段的第三档改成 400）：`2 failed`
51. `FIG_NOISES = (0, 0.004, 0.02, 0.1)\n` 改成 `FIG_NOISES = (0, 0.005, 0.02, 0.1)\n`（噪声的第二档改成 0.005）：`2 failed`

这些是 brief 点名的几种错：预热早一步或晚一步到峰值，余弦不加终点或加了两次、只走四分之一个周期、从第 0 步量起，WSD 的衰减段长度或形状不对、早一步或晚一步开始，线性降到 0 的终点不是 0；schedule-free 的 $\beta$ 用反、梯度在 $x$ 或 $z$ 上算、$c$ 取 $1/t$ 或常数、评估用 $y$、原地改调用者的数组；二次函数的方差递推乘 $(1 - \eta h)$ 而不是平方、噪声项少乘 $\eta^2$、不动点的分母不是 $2 - \eta h$、平坦方向的进展；守卫去掉一处或把边界放宽、收紧一格（测试在两侧都钉了值，`np.True_` 也拒绝），图的孪生和 TypeScript 不一样。两种 Python（`torch` 2.12.0 和 2.15.0）上失败的数一样。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/lr-schedules.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'optimization/lr-schedules/';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const SLIDERS = ['WSD 的衰减段', '梯度噪声 σ²'] as const;
const TITLE = '「学习率调度：warmup、余弦、WSD 与 schedule-free」那一页';
const KINDS = ['const', 'cos', 'wsd', 'lin'] as const;

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, name: string) => fig.getByRole('slider', { name, exact: true });
/** 读数：每种调度 loss、偏差、噪声、面积 */
const reads = (fig: Locator) => Promise.all(KINDS.flatMap((k) => ['loss', 'bias', 'noise', 'area'].map((p) => fig.locator(`[data-v="${k}-${p}"]`).textContent())));
const SUP: Record<string, string> = { '-': '⁻', '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹' };
/** 读数的写法：a × 10⁻ᵏ，数和乘号之间是不换行的空格 */
const E = (a: string, k: number) => `${a}\u00a0×\u00a010${[...String(k)].map((c) => SUP[c]).join('')}`;
/** KaTeX 的公式：按源码找（渲染出来的字和 MathML 混在一起，不好按文字比） */
const tex = (loc: Locator, s: string) => expect(loc.locator('annotation[encoding="application/x-tex"]', { hasText: s }), s).not.toHaveCount(0);

/** 滑块先到最左边，再往右走 n 档 */
async function to(fig: Locator, name: string, n: number) {
  await slider(fig, name).press('Home');
  for (let i = 0; i < n; i++) await slider(fig, name).press('ArrowRight');
}

/** 两个取值都在自己的格子里、只占一行 */
async function inside(fig: Locator, at: string) {
  const vals = fig.locator('.viz-slider__value');
  const over = await vals.evaluateAll((els) => els.map((el) => el.scrollWidth - el.clientWidth));
  expect(over, at).toHaveLength(2);
  for (const o of over) expect(o, `${at}: value inside its column`).toBeLessThanOrEqual(0);
  const lines = await vals.evaluateAll((els) => els.map((el) => el.getBoundingClientRect().height / parseFloat(getComputedStyle(el).fontSize)));
  for (const h of lines) expect(h, `${at}: one line`).toBeLessThan(2);
}

const DEFAULT = [E('1.27', -2), E('6.10', -5), E('1.26', -2), '990.5', E('1.44', -3), E('3.44', -4), E('1.10', -3), '549.95', E('1.37', -3), E('9.00', -5), E('1.28', -3), '891', E('9.99', -4), E('4.18', -4), E('5.81', -4), '501'];

test('every slider track is wider than 100px, every name and value fits, and both sliders move the readouts', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.lsx');
  for (const name of SLIDERS) {
    expect((await slider(fig, name).boundingBox())!.width, name).toBeGreaterThan(100);
    expect((await fig.locator('.viz-slider__label span', { hasText: new RegExp(`^${name}$`) }).boundingBox())!.height, name).toBeLessThan(30);
  }
  // 初值：WSD 最后 200 步衰减（20%，读 anneal-recipes.ts 的 AN_DECAY），σ² = 0.02
  await expect(slider(fig, 'WSD 的衰减段')).toHaveAttribute('aria-valuetext', '200\u00a0步（20%）');
  await expect(slider(fig, '梯度噪声 σ²')).toHaveAttribute('aria-valuetext', '0.02');
  for (const [a, v] of [['data-d', '200'], ['data-s', '0.02']] as const) await expect(box, a).toHaveAttribute(a, v);
  expect(await reads(fig)).toEqual(DEFAULT);
  await expect(box.locator('svg')).toHaveAttribute('aria-label', `WSD 最后 200 步衰减、噪声 σ² = 0.02：1000 步以后 loss 的期望，常数是 ${E('1.27', -2)}、余弦是 ${E('1.44', -3)}、WSD 是 ${E('1.37', -3)}、线性降到 0 是 ${E('9.99', -4)}`);
  await inside(fig, '200 步、0.02');
  // 衰减段的两端：100 步时 WSD 排到余弦后面，500 步时比线性降到 0 还低；别的三行不变
  await slider(fig, 'WSD 的衰减段').press('Home');
  await expect(slider(fig, 'WSD 的衰减段')).toHaveAttribute('aria-valuetext', '100\u00a0步（10%）');
  await expect(box).toHaveAttribute('data-d', '100');
  expect(await reads(fig)).toEqual([...DEFAULT.slice(0, 8), E('1.87', -3), E('7.40', -5), E('1.80', -3), '941', ...DEFAULT.slice(12)]);
  await inside(fig, '100 步、0.02');
  await slider(fig, 'WSD 的衰减段').press('End');
  await expect(slider(fig, 'WSD 的衰减段')).toHaveAttribute('aria-valuetext', '500\u00a0步（50%）');
  await expect(box).toHaveAttribute('data-d', '500');
  expect(await reads(fig)).toEqual([...DEFAULT.slice(0, 8), E('9.78', -4), E('1.62', -4), E('8.16', -4), '741', ...DEFAULT.slice(12)]);
  await inside(fig, '500 步、0.02');
  // 噪声的两端：0 时只剩偏差，常数最低；0.1 时线性降到 0 最低
  await to(fig, 'WSD 的衰减段', 1);
  await slider(fig, '梯度噪声 σ²').press('Home');
  await expect(slider(fig, '梯度噪声 σ²')).toHaveAttribute('aria-valuetext', '0');
  await expect(box).toHaveAttribute('data-s', '0');
  expect(await reads(fig)).toEqual([E('6.10', -5), E('6.10', -5), '0', '990.5', E('3.44', -4), E('3.44', -4), '0', '549.95', E('9.00', -5), E('9.00', -5), '0', '891', E('4.18', -4), E('4.18', -4), '0', '501']);
  await inside(fig, '200 步、0');
  await to(fig, '梯度噪声 σ²', 1);
  expect((await reads(fig)).filter((_, i) => i % 4 === 0)).toEqual([E('2.59', -3), E('5.63', -4), E('3.47', -4), E('5.34', -4)]);
  await slider(fig, '梯度噪声 σ²').press('End');
  await expect(slider(fig, '梯度噪声 σ²')).toHaveAttribute('aria-valuetext', '0.1');
  expect(await reads(fig)).toEqual([E('6.32', -2), E('6.10', -5), E('6.32', -2), '990.5', E('5.83', -3), E('3.44', -4), E('5.48', -3), '549.95', E('6.51', -3), E('9.00', -5), E('6.42', -3), '891', E('3.32', -3), E('4.18', -4), E('2.90', -3), '501']);
  await inside(fig, '200 步、0.1');
  await slider(fig, 'WSD 的衰减段').press('End');
  expect((await reads(fig)).slice(8, 12)).toEqual([E('4.24', -3), E('1.62', -4), E('4.08', -3), '741']);
  await inside(fig, '500 步、0.1');
  // 两边的虚线在 WSD 开始衰减的那一步
  const guides = fig.locator('line.lsx__guide:not(.lsx__swatch)');
  await expect(guides).toHaveCount(2);
  expect(await guides.evaluateAll((els) => els.map((el) => el.getAttribute('x1')))).toEqual(['105', '308']);
  await to(fig, 'WSD 的衰减段', 1);
  expect(await guides.evaluateAll((els) => els.map((el) => el.getAttribute('x1')))).toEqual(['150', '354.8']);
  expect(errors).toEqual([]);
});

/** 指着一条线：折线按坐标点在第 n 个点上 */
async function pointAtLine(page: Page, hit: Locator, n: number, mobile: boolean) {
  await hit.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  const xy = await hit.evaluate((el, i) => {
    const m = (el as SVGGraphicsElement).getScreenCTM()!;
    const p = (el as SVGPolylineElement).points.getItem(i);
    return { x: m.a * p.x + m.c * p.y + m.e, y: m.b * p.x + m.d * p.y + m.f };
  }, n);
  const want = await hit.evaluate((el) => el.parentElement!.getAttribute('data-hl'));
  expect(await page.evaluate(({ x, y }) => { const el = document.elementFromPoint(x, y); return `${el?.getAttribute('class')} ${el?.parentElement?.getAttribute('data-hl')}`; }, xy)).toBe(`lsx__hitline ${want}`);
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}

/** 左边（第 0 条）、右边（第 1 条）的热区 */
const hit = (fig: Locator, k: string, side: 0 | 1) => fig.locator(`.lsx__sched--${k} polyline.lsx__hitline`).nth(side);
const PAIRS = ['const', 'cos', 'wsd', 'lin', 'guide'] as const;
const LINES = { cos: 'return lr_min + (peak - lr_min) * (1 + math.cos(math.pi * x)) / 2', wsd: 'return peak * (total - t) / decay', lin: 'return peak * (total - t) / (total - warmup)' } as const;

test('each linked code line and readout row lights its schedule, and pointing at a curve lights its row and code', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  // 每个 key 在图里挂一组（两边各一条线）、一行读数，余弦、WSD、线性降到 0 在代码里各挂一行；图例没有 key，点亮别的调度时变淡，「WSD 开始衰减」点亮哪组都变淡
  for (const key of ['cos', 'wsd', 'lin'] as const) {
    const fig = await open(page);
    const line = page.locator(`${CODE} .ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(fig.locator(`.lsx__sched--${key}`), key).toHaveAttribute('data-hl-on', '');
    await expect(fig.locator(`.lsx__row-read[data-hl="${key}"]`), key).toHaveAttribute('data-hl-on', '');
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(3);
    for (const p of PAIRS) await expect(fig.locator(`.lsx__pair--${p}`), `${key} ${p}`).toHaveCSS('opacity', p === key ? '1' : '0.25');
  }
  // 常数在代码里没有对应的行：点亮它的读数，图里那一组亮，一共两处
  let fig = await open(page);
  await point(fig.locator('.lsx__row-read[data-hl="const"]'), mobile);
  await expect(fig.locator('.lsx__sched--const')).toHaveAttribute('data-hl-on', '');
  await expect(page.locator('[data-hl-on]')).toHaveCount(2);
  for (const p of PAIRS) await expect(fig.locator(`.lsx__pair--${p}`), `const ${p}`).toHaveCSS('opacity', p === 'const' ? '1' : '0.25');
  fig = await open(page);
  const row = fig.locator('.lsx__row-read[data-hl-on]');
  const code = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  // 指着左边的余弦（第 300 步）、线性降到 0（第 300 步）、WSD（第 900 步）、常数（第 900 步）和右边的 WSD（第 900 步）；触屏上再点一次同一个 key 会取消，所以相邻两次指的 key 都不一样
  await pointAtLine(page, hit(fig, 'cos', 0), 58, mobile);
  await expect(row).toHaveAttribute('data-hl', 'cos');
  await expect(code).toContainText(LINES.cos);
  await pointAtLine(page, hit(fig, 'lin', 0), 58, mobile);
  await expect(row).toHaveAttribute('data-hl', 'lin');
  await expect(code).toContainText(LINES.lin);
  await pointAtLine(page, hit(fig, 'wsd', 0), 178, mobile);
  await expect(row).toHaveAttribute('data-hl', 'wsd');
  await pointAtLine(page, hit(fig, 'const', 0), 178, mobile);
  await expect(row).toHaveAttribute('data-hl', 'const');
  await expect(code).toHaveCount(0);
  await pointAtLine(page, hit(fig, 'wsd', 1), 180, mobile);
  await expect(row).toHaveAttribute('data-hl', 'wsd');
  await expect(code).toContainText(LINES.wsd);
  await expect(row).toHaveCount(1);
  // 框、网格、虚线、看得见的线、图例和字都不接指针
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  for (const sel of ['rect.lsx__frame', 'line.lsx__grid', 'line.lsx__guide', 'polyline.lsx__curve', 'line.lsx__swatch', 'text.lsx__name', 'text.lsx__title', 'text.lsx__tick', 'text.lsx__ytick'])
    expect(await pe(fig.locator(sel).first()), sel).toBe('none');
});

test('the curves take their colours and dashes, and pointing at a schedule lights both of its curves in --link-hl, shades its row and dims the other legend pairs, in both themes', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const CLEAR = 'rgba(0, 0, 0, 0)';
  const DASH = { const: '4px, 3px', cos: 'none', wsd: 'none', lin: '1.5px, 2px' } as const;
  for (const scheme of ['dark', 'light'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    const fig = await open(page);
    const tok = (t: string) => tokenColor(page, t);
    const COLOR = { const: await tok('--viz-muted'), cos: await tok('--accent'), wsd: await tok('--viz-latent'), lin: await tok('--ok') } as const;
    const hl = await tok('--link-hl');
    expect(new Set([hl, ...Object.values(COLOR)]).size, `${scheme}: the lit colour is none of the four`).toBe(5);
    for (const k of KINDS) {
      const curves = fig.locator(`.lsx__sched--${k} polyline.lsx__curve`);
      await expect(curves, `${scheme} ${k}`).toHaveCount(2);
      for (const c of await curves.all()) {
        await expect(c, `${scheme} ${k}`).toHaveCSS('stroke', COLOR[k]);
        await expect(c, `${scheme} ${k}`).toHaveCSS('stroke-width', '1.5px');
        await expect(c, `${scheme} ${k}`).toHaveCSS('stroke-dasharray', DASH[k]);
      }
      // 图例的线和图里的一样
      await expect(fig.locator(`.lsx__pair--${k} line.lsx__swatch`), `${scheme} ${k}`).toHaveCSS('stroke', COLOR[k]);
      await expect(fig.locator(`.lsx__pair--${k} line.lsx__swatch`), `${scheme} ${k}`).toHaveCSS('stroke-dasharray', DASH[k]);
      for (const h of await fig.locator(`.lsx__sched--${k} polyline.lsx__hitline`).all()) {
        await expect(h, `${scheme} ${k}`).toHaveCSS('stroke-linecap', 'round');
        await expect(h, `${scheme} ${k}`).toHaveCSS('stroke', CLEAR);
      }
      await expect(fig.locator(`.lsx__row-read[data-hl="${k}"]`), scheme).toHaveCSS('background-color', CLEAR);
    }
    await expect(fig.locator('.lsx__key text')).toHaveText(['常数', '余弦', 'WSD', '线性降到 0', 'WSD 开始衰减']);
    expect(await fig.locator('[data-v="cos-loss"]').evaluate((el) => getComputedStyle(el).color), scheme).toBe(COLOR.cos);
    // 真的用指针指着左边的余弦：两条余弦描 2.5px 的 --link-hl，别的线不变，第二行读数有底色
    await pointAtLine(page, hit(fig, 'cos', 0), 58, mobile);
    for (const c of await fig.locator('.lsx__sched--cos polyline.lsx__curve').all()) {
      await expect(c, scheme).toHaveCSS('stroke', hl);
      await expect(c, scheme).toHaveCSS('stroke-width', '2.5px');
    }
    for (const k of ['const', 'wsd', 'lin'] as const) await expect(fig.locator(`.lsx__sched--${k} polyline.lsx__curve`).first(), `${scheme} ${k}`).toHaveCSS('stroke', COLOR[k]);
    await expect(fig.locator('.lsx__pair--cos line.lsx__swatch'), scheme).toHaveCSS('stroke', COLOR.cos);
    await expect(fig.locator('.lsx__row-read[data-hl="cos"]'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(fig.locator('.lsx__row-read[data-hl="lin"]'), scheme).toHaveCSS('background-color', CLEAR);
    for (const p of PAIRS) await expect(fig.locator(`.lsx__pair--${p}`), `${scheme} ${p}`).toHaveCSS('opacity', p === 'cos' ? '1' : '0.25');
    // 指着右边的 WSD
    await pointAtLine(page, hit(fig, 'wsd', 1), 180, mobile);
    await expect(fig.locator('.lsx__sched--wsd polyline.lsx__curve').last(), scheme).toHaveCSS('stroke', hl);
    await expect(fig.locator('.lsx__sched--cos polyline.lsx__curve').first(), scheme).toHaveCSS('stroke', COLOR.cos);
    for (const p of PAIRS) await expect(fig.locator(`.lsx__pair--${p}`), `${scheme} ${p}`).toHaveCSS('opacity', p === 'wsd' ? '1' : '0.25');
  }
});

/** 出了画板的字、压在一起的字 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.lsx svg').evaluate((svg: SVGSVGElement) => {
    const vb = svg.viewBox.baseVal;
    const out: string[] = [];
    const texts = [...svg.querySelectorAll<SVGTextElement>('text')];
    for (const t of texts) {
      const b = t.getBBox();
      if (b.x < vb.x + 1.5 || b.y < vb.y + 0.5 || b.x + b.width > vb.x + vb.width - 1.5 || b.y + b.height > vb.y + vb.height - 0.5) out.push(`画板：${t.textContent}`);
    }
    const boxes = texts.map((t) => [t.textContent, t.getBBox()] as const);
    for (const [i, [na, a]] of boxes.entries())
      for (const [nb, b] of boxes.slice(i + 1))
        if (a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height) out.push(`${na} 压住 ${nb}`);
    return out;
  });
}

test('the figure fits, the frames carry their titles and ticks, and no label leaves the board or covers another at any setting', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  await expect(fig.locator('text.lsx__title')).toHaveText(['学习率（峰值是 1）', 'loss 的期望（对数刻度）']);
  await expect(fig.locator('text.lsx__ytick')).toHaveText(['0', '0.5', '1', '1', '10⁻²', '10⁻⁴']);
  await expect(fig.locator('text.lsx__tick')).toHaveText(['0', '500', '1000', '0', '500', '1000', '步数 t', '步数 t']);
  for (let d = 0; d <= 3; d++) {
    await to(fig, 'WSD 的衰减段', d);
    for (let s = 0; s <= 3; s++) {
      await to(fig, '梯度噪声 σ²', s);
      expect(await stray(fig), `decay ${d} noise ${s}`).toEqual([]);
    }
  }
  await expectFiguresFit(page);
});

test('the code is the 手撕 of the page, the page has six questions, and the answers carry their numbers', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/optimization/schedules.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def warmup_cosine(t, total, warmup, peak, lr_min):');
  for (const t of ["def wsd(t, total, warmup, decay, peak, shape='linear'):", 'def linear_to_zero(t, total, warmup, peak):', 'def schedule_free_sgd(grad, x1, lr, beta, steps):', 'y = (1 - beta) * z + beta * x', 'c = 1 / (t + 1)', 'drop = math.sqrt((t - (total - decay)) / decay)'])
    await expect(code, t).toContainText(t);
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 6 个 @step，加上第 1 步之前 warmup_cosine 的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  for (const t of ['def nqm', 'def figure_readouts', 'def _js', 'def _check_run', 'def _check_floor', 'def _check_decay', 'def _check_sf', 'def stationary_variance']) await expect(code, t).not.toContainText(t);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  for (const [type, n] of [['概念', 3], ['计算', 1], ['对比', 1], ['开放', 0], ['手撕', 1]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  const qa = (id: string) => page.locator(`#interview .qi[data-qid="lrsched-${id}"]`);
  const cmp = qa('compare');
  await expect(cmp.locator('.qi__fig')).toHaveCount(1);
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  for (const s of ['在图上看。', '是线性降到 0 的 12.7 倍', '常数 990.5、WSD 891、余弦 549.95、线性降到 0 是 501（按峰值的步数）', '偏差的顺序正好和面积的顺序相反', '衰减段 100 步的 WSD', '排到余弦后面；500 步时是', '这是一个玩具，顺序只在这个设定里成立', '冷却 20% 的 WSD 能追上余弦'])
    await expect(cmp, s).toContainText(s);
  for (const s of ['\\sigma^2 = 0.02', '9.99\\times10^{-4}', '1.37\\times10^{-3}', '1.44\\times10^{-3}', '1.27\\times10^{-2}', '6.10\\times10^{-5}', '1.26\\times10^{-2}', '4.18\\times10^{-4}', '5.81\\times10^{-4}', '\\sigma^2 = 0', '9.00\\times10^{-5}', '3.44\\times10^{-4}', '\\sigma^2 = 0.004', '3.47\\times10^{-4}', '5.34\\times10^{-4}', '5.63\\times10^{-4}', '2.59\\times10^{-3}', '\\sigma^2 = 0.1', '3.32\\times10^{-3}', '5.83\\times10^{-3}', '6.51\\times10^{-3}', '6.32\\times10^{-2}', '1.87\\times10^{-3}', '9.78\\times10^{-4}', '7.40\\times10^{-5}', '1.62\\times10^{-4}', '1.80\\times10^{-3}', '8.16\\times10^{-4}'])
    await tex(cmp, s);
  const calc = qa('calc');
  for (const s of ['前 200 步预热', '最后 2000 步衰减：第 8000 步还是峰值', '合计 5490.95', '合计 8901', '合计 5001', '1.6 倍多', '（余弦有 10% 的底）']) await expect(calc, s).toContainText(s);
  for (const s of ['T = 10000', '3\\times10^{-4}', 'u = (t - 200)/9800', '3\\times10^{-5} + 2.7\\times10^{-4}', 'u = 1/2', '1.65\\times10^{-4}', 'u = 0.898', '3.69\\times10^{-5}', '1.5\\times10^{-7}', '1000/2000 = 1.5\\times10^{-4}', '(1 - \\sqrt{0.5})', '8.79\\times10^{-5}', '(10000 - t)/9800', '3.06\\times10^{-5}', '201/2 = 100.5', '0.1\\cdot9800 + 0.9\\cdot9801/2 = 5390.45', '7800 + 2001/2', '9801/2'])
    await tex(calc, s);
  const warm = qa('warmup');
  for (const s of ['5 个 epoch 升到 3.2（8k 的 batch）', '256 的 batch 是 23.60%，8k 的不预热 24.84%，先用一段低的常数学习率 25.88%，逐步升 23.74%', '从 0.1 开始', '第 5 步开始（本页算的）', '都预热总步数的 10%（附录 A），本页的图预热 2%', '2609.33041（2 位作者，只看了摘要）'])
    await expect(warm, s).toContainText(s);
  for (const s of ['2/\\eta', '\\rho_\\infty = 2/(1-\\beta_2) - 1', '\\rho_t > 4', '\\beta_2 = 0.999', '\\eta_t = \\eta\\sqrt{1-\\beta_2^t}']) await tex(warm, s);
  const shapes = qa('shapes');
  for (const s of ['常降到峰值的 10%', '表 3 的 10 个问题里，除了 ViT，线性都和余弦持平或更好（论文的说法）', '117M 到 3.5B 的语言模型（C4，1 万步）', '衰减占总 token 的 10% 就够，2.5% 不够', '半衰期 5000 步（20B token）', '模型大小的 192 倍（Chinchilla 是 20 倍）', '冷却到总步数的 20% 左右收益不再增加', '短的冷却（不到 20%）', '在 0.1B 到 1.2B 上', '0.99 到 0.999 的衰减因子', '在 1B 和 8B 上', '锐度高 2 到 3 倍', '2607.12360（3 位作者，只看了摘要）', '同年的 2608.24814（7 位作者，只看了摘要）'])
    await expect(shapes, s).toContainText(s);
  for (const s of ['T_{\\text{cur}}/T_i', 'RG/\\sqrt T', '\\eta_t \\propto 1 - t/T', 'T - t', '1/(\\eta\\lambda)', 'S_1 = \\sum_i\\eta_i', 'L = L_0 + A\\,S_1^{-\\alpha} - C\\,S_2', '\\eta^2']) await tex(shapes, s);
  const free = qa('free');
  for (const s of ['论文把学习率记作', 'Polyak–Ruppert 平均', 'primal averaging（式 (6)–(7)）', '（论文把', '210M 上', '每批 2M token', '（AdamW 在 4M）', '120M 的模型、每个参数 1000 个 token 时', '所需的训练时间比线性衰减短 31%（线性衰减要多训 45%）', '每个参数 20 到 100 个 token', '150M 训到 32 倍 Chinchilla、300M 训到 16 倍', 'MLCommons 2024 AlgoPerf', '2607.10959（2 位作者，只看了摘要）'])
    await expect(free, s).toContainText(s);
  for (const s of ['y_t = (1-\\beta)z_t + \\beta x_t', 'c_{t+1} = 1/(t+1)', '\\beta = 0', '\\beta = 1', '\\beta \\approx 0.9', 'R = \\lVert x_1 - x^\\star\\rVert', '\\eta = R/(G\\sqrt T)', '\\mathbb E[F(x_T) - F(x^\\star)] \\le RG/\\sqrt T', 't/T', '\\sqrt{1-\\beta_2^t}', '(\\beta_1, \\beta_2) = (0.9, 0.95)', '(0.95, 0.99)', '1/\\sqrt t', 'O(1/\\sqrt T)'])
    await tex(free, s);
  const hand = qa('code');
  for (const s of ['LinearLR(1/W, 1, W − 1)', 'CosineAnnealingLR(T_max = T − W, eta_min)', 'LinearLR(1, 0, T − W)', 'LinearLR(1, 0, D)', 'torch 2.12.0、2.15.0 的 LinearLR 不收 0 作为起点的倍数', 'c = 1 / (t + 1)']) await expect(hand, s).toContainText(s);
  for (const s of ['1/W', 'W - 1', 'T - D', '1/(t+1)', '10^{-13}']) await tex(hand, s);
  const article = page.locator('.prose');
  for (const s of [
    '预热、衰减时 mid-training 换成什么数据，见「Mid-training 与退火：最后阶段喂什么数据」那一页。',
    'AdamW 的 weight decay 怎样跟着学习率调度变，见「AdamW 与 weight decay：解耦、时间尺度与平衡范数」那一页。',
    'Adam 的偏差修正和二次函数上的梯度下降，见「SGD、动量与 Adam：偏差修正、ε 与 β₂」那一页。',
    'WSD 最后 200 步衰减',
    '常数是线性降到 0 的 12.7 倍',
    '把 WSD 的衰减段拖到 500 步，它比线性降到 0 还低',
    '一个 5 维的二次函数，不是语言模型',
    '衰减段的面积约 67.18，线性的是 100.5（本页算的）',
    '和 40 万条随机轨迹的平均一致',
  ])
    await expect(article, s).toContainText(s);
  for (const s of ['\\sigma^2 = 0.02', '9.99\\times10^{-4}', 'D = 200', 's^\\ast = \\frac{\\eta\\sigma^2h}{2h - \\eta h^2} = \\frac{\\eta\\sigma^2}{2 - \\eta h}', '\\eta_t \\le 1', 'c_{t+1} = 1/(t+1)', '\\eta\\sigma^2/(2 - \\eta h)', '[0, T)', '[0, T]', '[0, 1]']) await tex(article, s);
  // 速览：三个数和要点里的数
  await expect(page.locator('#overview .stat__v')).toHaveText(['60%', '20%', '5 个 epoch']);
  for (const s of ['从 0.1 线性升到 3.2，top-1 错误率 23.74%，和 256 的 batch 的 23.60% 接近，不预热是 24.84%', '常降到峰值的 10%', '610M 的模型线性降到 0、每个参数 80 个 token', '每个参数 200 个 token', '衰减占总 token 的 10% 就够', '冷却到 20% 左右收益不再增加', '算力只要后者的 40%'])
    await expect(page.locator('#overview'), s).toContainText(s);
  // 2026 年 6 月以后的论文只在答案里，速览、正文和图里都没有
  for (const id of ['2607.10959', '2607.12360', '2608.24814', '2609.33041']) {
    await expect(article, id).not.toContainText(id);
    await expect(page.locator('#overview'), id).not.toContainText(id);
    await expect(page.locator(FIG), id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
});

test('sgd-momentum-adam and adamw-weight-decay list it as related both ways and point here, mid-training-annealing points here twice, the glossary sends WSD here, and it is the seventh page of the module', async ({ page }) => {
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['adamw-weight-decay', 'sgd-momentum-adam']);
  await expect(page.locator('#gl-wsd')).toHaveCount(1);
  await expect(page.locator('#gl-wsd .gl-pop__link')).toHaveCount(0); // 当前页就是详解
  const CASES = [
    ['optimization/sgd-momentum-adam/', '.prose', `学习率怎样预热、怎样降下来，见${TITLE}。`, true],
    ['optimization/adamw-weight-decay/', '.prose', `预热、余弦、WSD 这些调度本身，以及线性降到 0 为什么好，见${TITLE}。`, true],
    ['pretraining/mid-training-annealing/', '.prose', `学习率调度的形状、为什么衰减时 loss 降得快，见${TITLE}。`, false],
    ['pretraining/mid-training-annealing/', '#interview', `不同的形状体现了偏差和方差的权衡，这些见${TITLE}。`, false],
  ] as const;
  for (const [p, where, text, rel] of CASES) {
    await page.goto(p);
    await expect(page.locator('#related a[href$="optimization/lr-schedules/"]'), p).toHaveCount(rel ? 1 : 0);
    await expect(page.locator(where).filter({ hasText: text }), p).toHaveCount(1);
    await expect(page.locator(where), p).not.toContainText('留给以后讲优化的模块');
  }
  // 还在 mid-training-annealing：缩写表里 WSD 的「详解」链接到本页
  await expect(page.locator('#gl-wsd .gl-pop__link')).toHaveAttribute('href', /\/optimization\/lr-schedules\/$/);
  await page.goto('optimization/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 7)).toEqual(['sgd-momentum-adam', 'adamw-weight-decay', 'lion-sign-descent', 'muon', 'shampoo-soap', 'optimizer-memory', 'lr-schedules']);
  await expect(page.locator('article[data-topic="lr-schedules"]')).toContainText('6 道面试题 · 含手撕');
  // 首页的「优化器与训练动态」卡片：7 个知识点、38 道题
  await page.goto('');
  await expect(page.locator('a[data-module="optimization"]')).toContainText('7 个知识点 · 38 题');
});
```

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/lr-schedules.spec.ts`
Expected：`134 page(s) built`；`12 failed`（页面还不存在；用到图的测试要等到 `test.slow()` 的超时）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/optimization/lr-schedules.mdx`（`updated` 换成实施当天）：

````markdown
---
title: 学习率调度：warmup、余弦、WSD 与 schedule-free
module: optimization
order: 7
summary: 大模型的学习率通常先线性预热，再按一个调度降下来。降学习率压掉的是梯度噪声带来的那一部分 loss，代价是平的方向走得慢，调度就是在两者之间取舍。余弦降到峰值的 10% 是常见的默认做法；线性降到 0 在算力最优的数据量上更好；WSD 一直用峰值、最后一段才降，中途的检查点可以接着训；schedule-free 不降学习率，用迭代点的平均代替衰减，不用事先知道总步数。
keyPoints:
  - '预热：1706.02677 v2 用 8k 的 batch 训 ResNet-50 时，5 个 epoch 里学习率从 0.1 线性升到 3.2，top-1 错误率 23.74%，和 256 的 batch 的 23.60% 接近，不预热是 24.84%。2406.09405 v2 的实验说，预热的主要好处是把网络带到条件更好的地方，让它承受得住更大的目标学习率；RAdam（1908.03265 v4）把它解释成减小自适应学习率在早期的方差。'
  - '余弦（1608.03983 v5 式 (5)）按半个余弦周期从峰值降到 $\eta_{\min}$，大模型常降到峰值的 10%。2310.07831 v2 在凸、Lipschitz 的设定下证明，线性降到 0 的最后一个迭代点达到最优的 $RG/\sqrt T$；2502.15938 v2 里 610M 的模型线性降到 0、每个参数 80 个 token，loss 比降到峰值的 10%、每个参数 200 个 token 的还低。'
  - 'WSD（2404.06395 v3）：预热、恒定、最后一段衰减，衰减占总 token 的 10% 就够。恒定段的检查点可以接着训，也可以在任何一点衰减出一个训完的模型。2405.18392 v3 的 (1-sqrt) 冷却比线性的好，冷却到 20% 左右收益不再增加；2410.05192 v3 用河谷地形解释为什么衰减时 loss 降得快。'
  - 'schedule-free SGD（2405.15682 v4 §2）：$z$ 走 SGD，$x$ 是 $z$ 的等权平均，梯度在两者之间的 $y = (1-\beta)z + \beta x$ 上算，学习率不衰减，不用事先知道总步数；凸的设定下任何 $\beta\in[0, 1]$ 都有 $RG/\sqrt T$ 的界。评估、保存用的是 $x$。'
  - '本页的图（一个带噪声的二次函数，示意）：学习率不变时噪声停在和 $\eta$ 成正比的水平上，降学习率才压得下去；最平的方向的进展跟着学习率曲线下的面积走。没有噪声时常数最好，噪声越大，降得越早、越到底的调度越占便宜。'
stats:
  - { value: "60%", label: "2502.15938 v2：610M 的模型线性降到 0、每个参数 80 个 token，loss 比降到峰值 10%、每个参数 200 个 token 的还低，算力只要后者的 40%" }
  - { value: "20%", label: "2405.18392 v3：WSD 的冷却段占总步数的比例，到 20% 左右收益不再增加" }
  - { value: "5 个 epoch", label: "1706.02677 v2 用 8k 的 batch 训 ResNet-50 时的预热：学习率从 0.1 线性升到 3.2" }
questions:
  - id: lrsched-warmup
    type: 概念
    q: 为什么要预热学习率？不预热会怎样？Adam 的预热和 SGD 的是一回事吗？
    a: |
      - **大 batch 的老做法。** 1706.02677 v2 §2.1 的线性缩放规则：batch 乘 $k$ 时学习率也乘 $k$。§2.2 说训练刚开始网络变化得快，这条规则不成立；它从 0.1 开始每一步加一个常数，5 个 epoch 升到 3.2（8k 的 batch），说结果对预热的长度不敏感。表 1 是 ResNet-50 的 top-1 错误率：256 的 batch 是 23.60%，8k 的不预热 24.84%，先用一段低的常数学习率 25.88%，逐步升 23.74%。用低的常数预热时，切回高学习率的那一下训练误差会冲上去。
      - **为什么有用。** 2406.09405 v2 用 SGD 和 Adam 的系统实验说，预热的主要好处是让网络承受得住更大的目标学习率：它把网络推到条件更好（锐度更低）的地方。梯度下降在二次函数上，曲率超过 $2/\eta$ 的方向会发散；2103.00065 v3 发现全批量梯度下降的锐度会一直涨到 $2/\eta$ 附近，然后停在那里，叫作稳定性的边缘（edge of stability）。
      - **Adam 的另一种解释。** RAdam（1908.03265 v4）说，训练早期二阶矩只平均了很少几步，自适应学习率的方差太大，预热起的是减小方差的作用。它的算法 2 用 $\rho_\infty = 2/(1-\beta_2) - 1$ 和逐步算的 $\rho_t$，$\rho_t > 4$ 以后才乘自适应的步长，之前是不带自适应的动量；$\beta_2 = 0.999$ 时第 5 步开始（本页算的）。2406.09405 v2 不同意：关键不在样本太少，而是预条件以后的锐度一开始就很高，大 batch 也一样；它提出的一种 Adam 用第一个梯度的平方初始化二阶矩，相当于自带 $\eta_t = \eta\sqrt{1-\beta_2^t}$ 的预热。
      - **多长。** 2502.15938 v2 的实验都预热总步数的 10%（附录 A），本页的图预热 2%。2406.09405 v2 先用 loss 的突然上冲（catapult）找出合适的初始学习率，有时可以完全不要预热。
      - **追问：预热的长度该随训练长度变吗？** 2026 年的 2609.33041（2 位作者，只看了摘要）：摘要说，常见的做法是固定的步数或者总步数的固定比例，训练变长时这两种的伸缩完全不同。摘要说，预热拖慢在峰值学习率下本来就收缩得好的方向，但能去掉靠近稳定边缘的方向上持续的误差，峰值越高越偏向长的预热；由此得到一个随训练长度伸缩的规律，用短的运行拟合，就能预测长得多的训练该预热多久。
  - id: lrsched-shapes
    type: 概念
    q: 余弦、线性降到 0、WSD 各是什么形状？为什么现在很多人用线性降到 0 或者 WSD？为什么 WSD 一衰减 loss 就降得快？
    a: |
      - **余弦。** 1608.03983 v5 式 (5) 是 $\eta_t = \eta_{\min} + \tfrac12(\eta_{\max} - \eta_{\min})(1 + \cos(\pi T_{\text{cur}}/T_i))$，$T_{\text{cur}}$ 是上次重启以后过了多少个 epoch（可以是小数），一个周期从 $\eta_{\max}$ 降到 $\eta_{\min}$，然后重启。大模型只用一个周期，从预热结束量到训练结束，常降到峰值的 10%（2502.15938 v2 的摘要说这是常见的做法）。
      - **线性降到 0。** 2310.07831 v2 的推论 2：凸、$G$-Lipschitz 的目标，$\eta_t \propto 1 - t/T$ 时最后一个迭代点达到 $RG/\sqrt T$，和迭代平均的最优速率一样；它的直觉是线性衰减模拟了迭代平均，第 $t$ 步的梯度出现在 $T - t$ 个平均点里。表 3 的 10 个问题里，除了 ViT，线性都和余弦持平或更好（论文的说法）；117M 到 3.5B 的语言模型（C4，1 万步）上线性都比余弦好。2502.15938 v2 说，峰值学习率调到最优时，在算力最优的数据量上线性降到 0 一直比别的调度好，数据越多好处越大；它把 AdamW 看成更新的指数移动平均，时间尺度是 $1/(\eta\lambda)$，降到 0 既能在前期离开初始点，又能在后期平均更多的更新、压住噪声。
      - **WSD。** 2404.06395 v3 的式 (1)：先预热，再恒定地用峰值，最后用一个递减的函数衰减；§4.3 说衰减占总 token 的 10% 就够，2.5% 不够；MiniCPM 实际用的是指数衰减，半衰期 5000 步（20B token）。恒定段的检查点可以接着训，也可以在任何一点衰减出一个训完的模型，所以一次训练就能得到很多个数据量的结果：它用这个办法拟合数据和模型大小的 scaling law，得到数据量平均应是模型大小的 192 倍（Chinchilla 是 20 倍）。2405.18392 v3 §3.2 把衰减换成 (1-sqrt)，训练越长它比线性的越好；冷却到总步数的 20% 左右收益不再增加，短的冷却（不到 20%）就能达到余弦的最终 loss。
      - **为什么衰减时 loss 降得快。** 2410.05192 v3 的河谷地形：loss 像一条深谷，谷底有一条河。恒定的高学习率让迭代点在两边的山坡上来回振荡，但沿着河走得快；衰减时振荡被压下去，迭代点靠近河，真正的进展才显出来。所以恒定段负责沿河走，衰减段负责下到河边，两段都要。它的 WSD-S 从衰减以后的检查点接着训，在 0.1B 到 1.2B 上一次训练得到多个预算的检查点时比 WSD 和循环的余弦都好。2408.11029 v2 把 loss 写成学习率之和 $S_1 = \sum_i\eta_i$ 和退火面积 $S_2$ 的函数 $L = L_0 + A\,S_1^{-\alpha} - C\,S_2$，$S_2$ 累积学习率每一步降下来的量，带一个 0.99 到 0.999 的衰减因子。
      - **衰减的代价。** 2603.16127 v1 在 1B 和 8B 上发现，只预热、不衰减的模型预训练以后的 loss 更高，做完 SFT 以后反而更好；它测到衰减的模型落在锐度高 2 到 3 倍的地方。
      - **追问：冷却一定有用吗？** 2026 年的 2607.12360（3 位作者，只看了摘要）：摘要说，强凸的目标、噪声和梯度成正比时，SGD 在常数学习率下就几何地收敛，冷却没有可改进的；同样的目标和噪声下，符号类和归一化的方法停在 $\eta^2$ 量级的噪声底上，学习率降到 0 才到最小点，任何加性的噪声都会给每一种方法重新带来噪声底。同年的 2608.24814（7 位作者，只看了摘要）：摘要说，学习率和参数的范数主要通过它们的比值（有效学习率）决定 loss 的走向，有效学习率对上时，学习率和范数都很不一样的运行 loss 曲线也重合。
  - id: lrsched-calc
    type: 计算
    q: 训练 $T = 10000$ 步，前 200 步预热（第 $t$ 步是峰值的 $(t+1)/200$），峰值 $3\times10^{-4}$。余弦降到峰值的 10%、WSD 最后 20% 线性降到 0、线性降到 0 三种调度，第 5100 步和第 9000 步的学习率各是多少？三条曲线下的面积各相当于用峰值走多少步？
    a: |
      - **余弦。** 从预热结束量起，$u = (t - 200)/9800$，$\eta_t = 3\times10^{-5} + 2.7\times10^{-4}\cdot(1 + \cos\pi u)/2$。第 5100 步 $u = 1/2$，余弦是 0，学习率是峰值和终点的中点 $1.65\times10^{-4}$；第 9000 步 $u = 0.898$，约 $3.69\times10^{-5}$。
      - **WSD。** 最后 2000 步衰减：第 8000 步还是峰值，之后每步少 $1.5\times10^{-7}$。第 5100 步是峰值 $3\times10^{-4}$，第 9000 步是 $3\times10^{-4}\cdot1000/2000 = 1.5\times10^{-4}$；换成 (1-sqrt) 是 $(1 - \sqrt{0.5})\cdot3\times10^{-4}\approx8.79\times10^{-5}$。
      - **线性降到 0。** $\eta_t = 3\times10^{-4}\cdot(10000 - t)/9800$：第 5100 步是 $1.5\times10^{-4}$，第 9000 步约 $3.06\times10^{-5}$，比余弦还低一点（余弦有 10% 的底）。
      - **面积。** 按峰值的步数算 $\sum_{t<T}\eta_t/\eta_{\max}$。预热是 $201/2 = 100.5$；余弦后面是 $0.1\cdot9800 + 0.9\cdot9801/2 = 5390.45$，合计 5490.95；WSD 是 $7800 + 2001/2$，合计 8901；线性是 $9801/2$，合计 5001。WSD 的面积是另外两种的 1.6 倍多，在本页的图里，这就是平的方向上它走得远的原因。
  - id: lrsched-compare
    type: 对比
    q: 对照本页「图示」一节，默认设定下四种调度 1000 步以后的 loss 谁低，偏差和噪声各占多少？把噪声拖到两端、把 WSD 的衰减段拖到 100 和 500 步时，顺序怎样变？
    a: |
      - **在图上看。** 默认 $\sigma^2 = 0.02$、WSD 最后 200 步衰减：线性降到 0 的 loss 最低，$9.99\times10^{-4}$；WSD 是 $1.37\times10^{-3}$，余弦 $1.44\times10^{-3}$，常数 $1.27\times10^{-2}$，是线性降到 0 的 12.7 倍。常数的偏差最小（$6.10\times10^{-5}$），但噪声 $1.26\times10^{-2}$ 几乎就是全部；线性降到 0 的偏差最大（$4.18\times10^{-4}$），噪声最小（$5.81\times10^{-4}$）。
      - **面积。** 常数 990.5、WSD 891、余弦 549.95、线性降到 0 是 501（按峰值的步数）。偏差的顺序正好和面积的顺序相反：面积越大，最平的方向走得越远。
      - **拖噪声。** $\sigma^2 = 0$ 时只剩偏差，顺序和面积的一样，常数 $6.10\times10^{-5}$ 最低，WSD $9.00\times10^{-5}$，余弦 $3.44\times10^{-4}$，线性降到 0 是 $4.18\times10^{-4}$。$\sigma^2 = 0.004$ 时 WSD 最低（$3.47\times10^{-4}$），线性降到 0 是 $5.34\times10^{-4}$，余弦 $5.63\times10^{-4}$，常数 $2.59\times10^{-3}$。$\sigma^2 = 0.1$ 时线性降到 0 最低（$3.32\times10^{-3}$），余弦 $5.83\times10^{-3}$，WSD $6.51\times10^{-3}$，常数 $6.32\times10^{-2}$。
      - **拖 WSD 的衰减段。** $\sigma^2 = 0.02$ 时，衰减段 100 步的 WSD 是 $1.87\times10^{-3}$，排到余弦后面；500 步时是 $9.78\times10^{-4}$，比线性降到 0 还低。衰减段越长，偏差越大（$7.40\times10^{-5}$ 到 $1.62\times10^{-4}$），噪声越小（$1.80\times10^{-3}$ 到 $8.16\times10^{-4}$）。
      - **怎样读。** 降学习率压的是噪声，代价是平的方向走得慢：噪声小时多走路的调度赢，噪声大时早降、降到底的赢。这是一个玩具，顺序只在这个设定里成立；真实的训练里，2502.15938 v2 发现线性降到 0 在算力最优的数据量上最好，2405.18392 v3 发现冷却 20% 的 WSD 能追上余弦。
  - id: lrsched-free
    type: 概念
    q: schedule-free SGD 怎样不用调度？$x$、$y$、$z$ 各是什么，$\beta$ 起什么作用？它和线性衰减是什么关系，在大模型上效果怎样？
    a: |
      - **三个序列。** 2405.15682 v4 §2 的式 (3)–(5)：$y_t = (1-\beta)z_t + \beta x_t$，$z_{t+1} = z_t - \eta\nabla f(y_t)$，$x_{t+1} = (1 - c_{t+1})x_t + c_{t+1}z_{t+1}$，$c_{t+1} = 1/(t+1)$，$z_1 = x_1$（论文把学习率记作 $\gamma$）。$z$ 是基础序列，SGD 在它上面走；$x$ 是评估序列，正好是 $z_1$ 到 $z_{t+1}$ 的等权平均；$y$ 是算梯度的点。$\beta$ 只改变梯度在哪里算：$\beta = 0$ 时 $y = z$，是 Polyak–Ruppert 平均；$\beta = 1$ 时 $y = x$，是 primal averaging（式 (6)–(7)）。论文说 $\beta \approx 0.9$（和普通的动量差不多）效果好。
      - **为什么不用调度。** 学习率是常数，不衰减，所以不用事先知道总步数，随时停下来，$x$ 都是可以用的模型。定理 1：凸、$G$-Lipschitz 的目标，$R = \lVert x_1 - x^\star\rVert$、$\eta = R/(G\sqrt T)$ 时，任何 $\beta\in[0, 1]$ 都有 $\mathbb E[F(x_T) - F(x^\star)] \le RG/\sqrt T$（论文把 $R$ 记作 $D$）；定理里的学习率还是用到了 $T$，但它是常数，不随步数变。
      - **和衰减的关系。** 2310.07831 v2 说线性衰减模拟了迭代平均；schedule-free 反过来，用平均代替衰减。§2.1 的定理 2 把它们统一起来：每一步的 $\beta_t$ 都取 0 是 Polyak 平均，都取 1 是 primal averaging，取 $t/T$ 就是线性衰减。
      - **AdamW 版。** 算法 1（Schedule-Free AdamW）没有一阶矩的缓冲（$\beta_1$ 就是插值的权重），偏差修正只剩 $\sqrt{1-\beta_2^t}$，并进学习率里；预热还是要的，预热时平均的权重按学习率的平方加权；weight decay 在 $y$ 上算。它只存 $x$ 和 $z$，$y$ 现算，不比带动量的 SGD 多占内存。论文说它是 MLCommons 2024 AlgoPerf 的自调参赛道获胜方案的核心。
      - **大模型上。** 2405.18392 v3 §4.2 在 210M 上试过：$(\beta_1, \beta_2) = (0.9, 0.95)$ 时 schedule-free 差得多，$(0.95, 0.99)$ 时很好，但都被冷却的调度追平或超过。2605.19095 v1 说每批 2M token 时普通的 schedule-free 训练会崩（AdamW 在 4M），加回内层的动量就好了；120M 的模型、每个参数 1000 个 token 时，它达到同样的 loss 所需的训练时间比线性衰减短 31%（线性衰减要多训 45%），每个参数 20 到 100 个 token 的短训练里最终 loss 没有优势。2602.03702 v2 用常数或按 $1/\sqrt t$ 降的学习率，再对权重做指数移动平均，150M 训到 32 倍 Chinchilla、300M 训到 16 倍，最终 loss 都和调好的余弦差不多。
      - **追问：不知道总步数，还能保留最后的冷却吗？** 2026 年的 2607.10959（2 位作者，只看了摘要）：摘要说，WSD 的峰值学习率还是按原来的训练长度调的，训练延长时可能不再最优。摘要说，它的 WSqD 把 WSD 恒定的那一段换成一条平移过的平方根倒数，保留最后的线性冷却；在随机凸的设定下最后一个迭代点达到极小极大最优的 $O(1/\sqrt T)$，基础的调度和训练长度无关，训练长度只用来决定什么时候开始冷却。摘要说，在 SlimPajama 上预训练语言模型时，它在几个训练长度上用同一个峰值学习率，追平或超过调好的 WSD。
  - id: lrsched-code
    type: 手撕
    q: 手撕：预热加余弦、WSD、线性降到 0 三种调度（第 $t$ 步的学习率）和 schedule-free SGD；怎样和 `torch` 的 `lr_scheduler` 对上？
    a: |
      - **代码。**

        ```python
        import math

        def warmup_cosine(t, total, warmup, peak, lr_min):
            if t < warmup:
                return peak * (t + 1) / warmup
            u = (t - warmup) / (total - warmup)
            return lr_min + (peak - lr_min) * (1 + math.cos(math.pi * u)) / 2

        def wsd(t, total, warmup, decay, peak):
            if t < warmup:
                return peak * (t + 1) / warmup
            if t < total - decay:
                return peak
            return peak * (total - t) / decay

        def linear_to_zero(t, total, warmup, peak):
            if t < warmup:
                return peak * (t + 1) / warmup
            return peak * (total - t) / (total - warmup)

        def schedule_free_sgd(grad, x1, lr, beta, steps):
            x, z = x1.copy(), x1.copy()
            for t in range(1, steps + 1):
                y = (1 - beta) * z + beta * x
                z = z - lr * grad(y, t)
                c = 1 / (t + 1)
                x = (1 - c) * x + c * z
            return x, z
        ```

      - **要点。** 预热的第 0 步是峰值的 $1/W$，第 $W - 1$ 步到峰值；余弦和线性降到 0 都从预热结束量起，终点是第 $T$ 步（不再训练）；WSD 第 $T - D$ 步还是峰值，终点正好是 0。schedule-free 的梯度在 $y$ 上算，$c$ 是 $1/(t+1)$，不是常数，返回的 $x$ 才是评估用的模型；常见的错误是把 $\beta$ 和 $1-\beta$ 写反，或者在 $x$、$z$ 上算梯度。
      - **怎样验证。** `torch` 2.12.0、2.15.0 的 `LinearLR` 不收 0 作为起点的倍数，所以预热拼成 `LinearLR(1/W, 1, W − 1)`，再用 `SequentialLR` 在第 $W$ 步接上 `CosineAnnealingLR(T_max = T − W, eta_min)`、`LinearLR(1, 0, T − W)`，WSD 是恒定的 `LambdaLR` 再接 `LinearLR(1, 0, D)`；测试逐步比，差不到峰值的 $10^{-13}$。schedule-free 在 `torch` 里没有，测试和逐行照抄的式 (3)–(5) 逐个相等，再核对 $x$ 是 $z$ 的等权平均、$\beta = 0$ 时 $z$ 就是普通的 SGD。
papers:
  - { title: "SGDR: Stochastic Gradient Descent with Warm Restarts", arxiv: "1608.03983", year: 2016 }
  - { title: "Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour", arxiv: "1706.02677", year: 2017 }
  - { title: "On the Variance of the Adaptive Learning Rate and Beyond", arxiv: "1908.03265", year: 2019 }
  - { title: "Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability", arxiv: "2103.00065", year: 2021 }
  - { title: "Optimal Linear Decay Learning Rate Schedules and Further Refinements", arxiv: "2310.07831", year: 2023 }
  - { title: "MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies", arxiv: "2404.06395", year: 2024 }
  - { title: "The Road Less Scheduled", arxiv: "2405.15682", year: 2024 }
  - { title: "Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations", arxiv: "2405.18392", year: 2024 }
  - { title: "Why Warmup the Learning Rate? Underlying Mechanisms and Improvements", arxiv: "2406.09405", year: 2024 }
  - { title: "Scaling Law with Learning Rate Annealing", arxiv: "2408.11029", year: 2024 }
  - { title: "Understanding Warmup-Stable-Decay Learning Rates: A River Valley Loss Landscape Perspective", arxiv: "2410.05192", year: 2024 }
  - { title: "Straight to Zero: Why Linearly Decaying the Learning Rate to Zero Works Best for LLMs", arxiv: "2502.15938", year: 2025 }
  - { title: "Anytime Pretraining: Horizon-Free Learning-Rate Schedules with Weight Averaging", arxiv: "2602.03702", year: 2026 }
  - { title: "Pre-training LLM without Learning Rate Decay Enhances Supervised Fine-Tuning", arxiv: "2603.16127", year: 2026 }
  - { title: "ScheduleFree+: Scaling Learning-Rate-Free & Schedule-Free Learning to Large Language Models", arxiv: "2605.19095", year: 2026 }
  - { title: "WSqD: A Horizon-Free Learning Rate Schedule for Large Model Training", arxiv: "2607.10959", year: 2026 }
  - { title: "Same Loss, Same Noise, Opposite Schedules: Noise Structure and Optimizer Normalization Jointly Determine Whether Learning-Rate Cooldown Helps", arxiv: "2607.12360", year: 2026 }
  - { title: "Effective Learning Rate Governs Loss Dynamics in Language Model Pretraining", arxiv: "2608.24814", year: 2026 }
  - { title: "Balancing Early Performance Sacrifices with Long-Term Gains: Scaling Learning-Rate Warmup Duration Across Training Horizons", arxiv: "2609.33041", year: 2026 }
related: [adamw-weight-decay, sgd-momentum-adam]
reviewed: false
updated: 2026-12-21
---

import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import LrScheduleExplorer from '@/components/viz/LrScheduleExplorer';

## 直觉

学习率大，每一步走得远，但梯度里的噪声也跟着放大：在一个固定的学习率下，参数最后停在最低点附近一团随机的晃动里，晃动的大小和学习率成正比。学习率小，晃动小，可平的方向上每一步几乎不动。<mark>调度就是在这两者之间取舍：先用大的学习率在平的方向上走远，最后把学习率降下来，压掉噪声带来的那一部分 loss；降得越早，走的路越少，降得越晚，噪声压得越不彻底。</mark>开头的预热是另一回事：刚初始化的网络经不起大的学习率，先用小的学习率把它带到平缓一些的地方。

几种调度的差别在怎样降。余弦从预热结束就开始慢慢降，要事先定好总步数；线性降到 0 一路降到底，在凸的理论里最后一个迭代点最好；WSD 一直用峰值，最后一小段才降，恒定段的检查点可以接着训，也可以随时衰减出一个模型；schedule-free 干脆不降，用迭代点的平均来压噪声。

预热、衰减时 mid-training 换成什么数据，见「Mid-training 与退火：最后阶段喂什么数据」那一页。AdamW 的 weight decay 怎样跟着学习率调度变，见「AdamW 与 weight decay：解耦、时间尺度与平衡范数」那一页。Adam 的偏差修正和二次函数上的梯度下降，见「SGD、动量与 Adam：偏差修正、ε 与 β₂」那一页。

## 图示

<LrScheduleExplorer client:visible />

左边是四种调度的学习率，右边是同一个带噪声的二次函数上 loss 的期望（对数刻度，起点是 1），两边的虚线是 WSD 开始衰减的那一步。默认 $\sigma^2 = 0.02$、WSD 最后 200 步衰减：1000 步以后线性降到 0 最低（$9.99\times10^{-4}$），WSD 和余弦差不多，常数是线性降到 0 的 12.7 倍。噪声拖到 0，只剩偏差，常数最低；把 WSD 的衰减段拖到 500 步，它比线性降到 0 还低。

<Callout type="warn">

图是示意：一个 5 维的二次函数，不是语言模型；loss 是期望，由均值和方差的递推精确算出。四种调度谁先谁后只在这个设定里成立，换一组曲率、噪声或者峰值学习率，顺序就会变。

</Callout>

## 推导

**记号。** $t$ 是步数（$t = 0, 1, \dots, T-1$ 是训练的步，第 $T$ 步只是终点），$T$ 是总步数，$W$ 是预热的步数，$D$ 是 WSD 衰减段的步数（衰减的比例是 $D/T$）。$\eta_t$ 是第 $t$ 步的学习率，$\eta_{\max}$ 是峰值，$\eta_{\min}$ 是余弦的终点，$u$ 是预热结束以后走过的比例。二次函数里 $\theta_i$ 是第 $i$ 个方向的参数，$h_i$ 是这个方向的曲率（「Muon 与 MuonClip：Newton–Schulz 正交化」那一页的 $h$ 是最速下降里二次项的系数，不是曲率），梯度噪声的方差是 $\sigma^2h_i$，$\mu_t$、$s_t$ 是第 $t$ 步以后 $\theta_i$ 的均值和方差（不标 $i$）。schedule-free 的 $z_t$、$x_t$、$y_t$ 是三个序列，$\beta$ 是插值的系数（不是 Adam 的 $\beta_1$），$c_{t+1}$ 是平均的权重（「AdamW 与 weight decay：解耦、时间尺度与平衡范数」那一页的 $c_t$ 是调度的系数，不是一回事）。$R$ 是起点到最小点的距离，$G$ 是梯度的上界。

**四种调度。** 预热都是 $\eta_t = \eta_{\max}(t+1)/W$（$t < W$），之后 $u = (t - W)/(T - W)$：

$$
\begin{aligned}
\eta^{\cos}_t &= \eta_{\min} + \tfrac{1 + \cos\pi u}{2}(\eta_{\max} - \eta_{\min}) \\
\eta^{\text{WSD}}_t &= \eta_{\max}\min\bigl(1,\ (T - t)/D\bigr) \\
\eta^{\text{lin}}_t &= \eta_{\max}(1 - u)
\end{aligned}
$$

常数就是一直取 $\eta_{\max}$。2405.18392 v3 的 (1-sqrt) 把 WSD 的衰减段换成 $\eta_{\max}\bigl(1 - \sqrt{(t - T + D)/D}\bigr)$，一开始降得快，$D = 200$ 时衰减段的面积约 67.18，线性的是 100.5（本页算的）。

**带噪声的二次函数。** loss 是 $f(\theta) = \tfrac12\sum_ih_i\theta_i^2$，每一步的梯度是 $h_i\theta_i$ 加上零均值、方差 $\sigma^2h_i$ 的噪声，$\theta_i \leftarrow \theta_i - \eta_t(h_i\theta_i + \xi)$。每个方向的均值和方差各自递推：

$$
\begin{aligned}
\mu_{t+1} &= (1 - \eta_th)\,\mu_t \\
s_{t+1} &= (1 - \eta_th)^2\,s_t + \eta_t^2\sigma^2h \\
\mathbb Ef &= \tfrac12\textstyle\sum_ih_i(\mu_i^2 + s_i)
\end{aligned}
$$

偏差是 $\mu$ 的那一部分，噪声是 $s$ 的那一部分。学习率不变时方差停在不动点上：

$$
s^\ast = \frac{\eta\sigma^2h}{2h - \eta h^2} = \frac{\eta\sigma^2}{2 - \eta h}
$$

它和 $\eta$ 差不多成正比，学习率不降，噪声就一直在；分母里的 $\eta h^2$ 不能省，$\eta h$ 不小时差得多。均值一路乘 $1 - \eta_th$，最平的方向（$h$ 很小）上：

$$
h\textstyle\sum_t\eta_t \le -\ln\dfrac{\mu_T}{\mu_0} \le \dfrac{h\sum_t\eta_t}{1 - h}
$$

（要 $\eta_t \le 1$）。所以平的方向走了多远跟着学习率曲线下的面积 $\sum_t\eta_t$ 走，面积大的调度偏差小。

**schedule-free SGD。** 2405.15682 v4 §2 的式 (3)–(5)，$z_1 = x_1$：

$$
\begin{aligned}
y_t &= (1 - \beta)\,z_t + \beta\,x_t \\
z_{t+1} &= z_t - \eta\,\nabla f(y_t) \\
x_{t+1} &= (1 - c_{t+1})\,x_t + c_{t+1}\,z_{t+1}
\end{aligned}
$$

$c_{t+1} = 1/(t+1)$ 时 $x_{t+1} = (z_1 + \dots + z_{t+1})/(t+1)$，对每一个 $\beta$ 都成立，$\beta$ 只决定梯度在哪里算。

## 手撕

纯 Python 和 NumPy，本页的手撕题。`warmup_cosine`、`wsd`、`linear_to_zero` 返回第 `t` 步的学习率（`wsd` 的 `shape` 是 `'linear'` 或 `'sqrt'`），`schedule_free_sgd` 走 `steps` 步，返回评估用的 `x` 和基础序列 `z`。守卫用到文件开头的 `_check_run`、`_check_floor`、`_check_decay` 和文件后面的 `_check_sf`（总步数是正整数，预热是 $[0, T)$ 里的整数，步数是 $[0, T]$ 里的整数，峰值、学习率是正的有限数，余弦的终点在 $[0, \eta_{\max}]$ 里，衰减段是 $[1, T - W]$ 里的整数，衰减的形状是 `'linear'` 或 `'sqrt'`，$\beta$ 在 $[0, 1]$ 里，起点是非空、有限的数组），只用 `numpy`、`math` 和标准库的 `numbers`、`decimal`（守卫判断数和打印数时用）。

<AnnotatedCode src="optimization/schedules.py" region="main" />

测试（`solutions/optimization/test_schedules.py`，随机的输入都用固定种子）核对：三种调度和 `torch` 2.12.0、2.15.0 的 `LinearLR`、`CosineAnnealingLR`、`LambdaLR`、`SequentialLR` 拼出来的调度逐步一样（几种总步数、预热和衰减的长度），`LinearLR` 不收 0 的起点；预热、余弦的中点和终点、WSD 衰减的那一步和终点、(1-sqrt) 的形状和三种调度的面积；`schedule_free_sgd` 和逐行照抄的式 (3)–(5) 逐个相等，梯度在 $y$ 上算，每一个 $\beta$ 下 $x$ 都是 $z$ 的等权平均，$\beta = 0$ 是普通的 SGD 加 Polyak–Ruppert 平均，$\beta = 1$ 是 primal averaging，定理 1 的界，不改调用者的数组；二次函数的递推和 40 万条随机轨迹的平均一致，方差的不动点 $\eta\sigma^2/(2 - \eta h)$，最平的方向的进展夹在面积的两个界之间；图的设定从 `src/lib/anneal-recipes.ts` 读出来，图的读数和 `src/lib/lr-schedule.ts` 的逐个对上，守卫和错误信息一样；计算题里的数。
````

对比题 `lrsched-compare` 是看图的题（`fig: true`，答案以「**在图上看。**」开头），读数和 Task 1 的单元测试一样。2026 年 6 月以后的四篇（2607.10959、2607.12360、2608.24814、2609.33041）只在答案的追问里，都写了只看了摘要和作者数。「推导」的「**记号。**」说明了两处和别的页面撞车的记号：adamw-weight-decay 用 $c_t$ 记调度的系数，本页的 $c_{t+1}$ 是 schedule-free 的平均权重；muon 的 $h$ 是最速下降里二次项的系数，本页的 $h$ 是二次函数一个方向的曲率。二次函数的均值和方差记作 $\mu_t$、$s_t$，不用 $m$、$v$（那是 Adam 的两个矩）。

- [ ] **Step 9: mid-training-annealing、sgd-momentum-adam、adamw-weight-decay、`glossary.ts`、四个 spec、README**

先建页面再改两页的 `related` 和 `WSD` 的 `topic`：`related` 要指向已有的页面，而且必须双向，缩写表的 `topic` 也要指向已有的页面，构建才过。

`src/content/topics/pretraining/mid-training-annealing.mdx`，「为什么把高质量数据放在学习率衰减的阶段？」那道题「注意设定。」一条的最后半句（11c 写的），改成指向本页：

原文：

```markdown
这些留给以后讲优化的模块。
```

改成：

```markdown
这些见「学习率调度：warmup、余弦、WSD 与 schedule-free」那一页。
```

`src/content/topics/pretraining/mid-training-annealing.mdx`，「直觉」最后一段里的一句（11c 写的），改成指向本页：

原文：

```markdown
降得快，留给以后讲优化的模块。
```

改成：

```markdown
降得快，见「学习率调度：warmup、余弦、WSD 与 schedule-free」那一页。
```

`src/content/topics/optimization/sgd-momentum-adam.mdx`，「直觉」最后一段的最后一句（14a 写的），后面接一句指向本页：

原文：

```markdown
按坐标取符号更新的 signSGD 和 Lion，见「Lion 与符号更新：signSGD、Lion 与最速下降的范数视角」那一页。
```

改成：

```markdown
按坐标取符号更新的 signSGD 和 Lion，见「Lion 与符号更新：signSGD、Lion 与最速下降的范数视角」那一页。学习率怎样预热、怎样降下来，见「学习率调度：warmup、余弦、WSD 与 schedule-free」那一页。
```

`src/content/topics/optimization/sgd-momentum-adam.mdx`，`related`（14a 写的），末尾加本页：

原文：

```yaml
related: [training-stability, mlp-backprop, adamw-weight-decay, lion-sign-descent]
```

改成：

```yaml
related: [training-stability, mlp-backprop, adamw-weight-decay, lion-sign-descent, lr-schedules]
```

`src/content/topics/optimization/adamw-weight-decay.mdx`，「直觉」最后一段的最后一句（14b 写的），后面接一句指向本页：

原文：

```markdown
直接用 AdamW 调好的学习率和 weight decay，见「Muon 与 MuonClip：Newton–Schulz 正交化」那一页。
```

改成：

```markdown
直接用 AdamW 调好的学习率和 weight decay，见「Muon 与 MuonClip：Newton–Schulz 正交化」那一页。预热、余弦、WSD 这些调度本身，以及线性降到 0 为什么好，见「学习率调度：warmup、余弦、WSD 与 schedule-free」那一页。
```

`src/content/topics/optimization/adamw-weight-decay.mdx`，`related`（14b 写的），末尾加本页：

原文：

```yaml
related: [sgd-momentum-adam, lion-sign-descent, muon]
```

改成：

```yaml
related: [sgd-momentum-adam, lion-sign-descent, muon, lr-schedules]
```

`src/data/glossary.ts`，WSD 一条的 `topic`（11c 写的），详解改到本页：

原文：

```ts
mid-training 常把换数据放在衰减段。',
      topic: 'mid-training-annealing',
```

改成：

```ts
mid-training 常把换数据放在衰减段。',
      topic: 'lr-schedules',
```

`tests/e2e/sgd-momentum-adam.spec.ts`，最后一个测试的 `related` 断言（14a 写的）：

原文：

```ts
  expect(related).toEqual(['training-stability', 'mlp-backprop', 'adamw-weight-decay', 'lion-sign-descent']);
```

改成：

```ts
  expect(related).toEqual(['training-stability', 'mlp-backprop', 'adamw-weight-decay', 'lion-sign-descent', 'lr-schedules']);
```

`tests/e2e/adamw-weight-decay.spec.ts`，最后一个测试的 `related` 断言（14b 写的）：

原文：

```ts
  expect(related).toEqual(['sgd-momentum-adam', 'lion-sign-descent', 'muon']);
```

改成：

```ts
  expect(related).toEqual(['sgd-momentum-adam', 'lion-sign-descent', 'muon', 'lr-schedules']);
```

`tests/e2e/optimizer-memory.spec.ts`，最后一个测试的最后两行（14b 写的）：首页卡片的数交给本页的 spec：

原文：

```ts
  // 首页的「优化器与训练动态」卡片：6 个知识点、32 道题
  await page.goto('');
  await expect(page.locator('a[data-module="optimization"]')).toContainText('6 个知识点 · 32 题');
```

改成：

```ts

```

`tests/e2e/mid-training-annealing.spec.ts`，讲缩写表的那个测试里 WSD 的「详解」（11c 写的）：详解改到本页：

原文：

```ts
  await expect(page.locator('#gl-wsd .gl-pop__link')).toHaveCount(0); // 当前页就是详解
```

改成：

```ts
  await expect(page.locator('#gl-wsd .gl-pop__link')).toHaveAttribute('href', /\/optimization\/lr-schedules\/$/); // 详解在学习率调度那一页
```

`README.md`，「联动高亮」一条里 muon 的 key 后面（14b 写的），加本页的 key：

原文：

```markdown
对循环 k 步的那一行）；
```

改成：

```markdown
对循环 k 步的那一行）；lr-schedules 的 `cos`、`wsd`、`lin`（各是那种调度的两条线和一行读数，各对 `schedules.py` 里 `warmup_cosine` 的余弦那一行、`wsd` 的线性衰减那一行、`linear_to_zero` 的 return）、`const`（常数的两条线和第一行读数，代码里没有对应的行）；
```

`README.md`，解法清单里 `optimization/optimizer_memory.py` 那一条的后面（14b 写的），加本页的解法：

原文：

```markdown
、`position-encoding/absolute_position.py`（NumPy
```

改成：

```markdown
、`optimization/schedules.py`（NumPy，lr-schedules 的手撕题；预热加余弦、WSD（线性或 2405.18392 v3 第 3.2 节的 (1-sqrt)）、线性降到 0 三种调度，2405.15682 v4 第 2 节式 (3)–(5) 的 schedule-free SGD，带噪声的二次函数上均值和方差的递推，以及图的读数。测试核对三种调度和 `torch` 2.12.0、2.15.0 的 `LinearLR`、`CosineAnnealingLR`、`LambdaLR`、`SequentialLR` 拼出来的调度逐步一样（差不到峰值的 10⁻¹³；`LinearLR` 不收 0 的起点，所以预热的第 0 步是峰值的 1/W），预热、余弦、WSD、(1-sqrt) 的形状和面积，守卫（两侧各一个值，报错写全），schedule-free 和逐行照抄的式子逐个相等、梯度在 y 上算、每个 β 下 x 都是 z 的等权平均、β = 0 和 1 的两种平均、定理 1 的界、不改调用者的数组，递推和固定种子的 40 万条随机轨迹一致、方差的不动点、最平的方向的进展夹在面积的两个界之间，图的设定从 `src/lib/anneal-recipes.ts` 读出、读数和 `src/lib/lr-schedule.ts` 逐个对上、写法和守卫与 TypeScript 一样，以及计算题里的数）、`position-encoding/absolute_position.py`（NumPy
```

- [ ] **Step 10: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/lr-schedules.spec.ts tests/e2e/sgd-momentum-adam.spec.ts tests/e2e/adamw-weight-decay.spec.ts tests/e2e/mid-training-annealing.spec.ts tests/e2e/optimizer-memory.spec.ts`
Expected：`135 page(s) built`；`62 passed`，0 failed（本页的 spec 是 `12 passed`）。

E2E 也要抓得住典型的错误。每次只做一处修改，`npm run build` 后跑 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/lr-schedules.spec.ts`，看到失败后恢复（先 `cp` 到 `.superpowers/sdd/14c-logs/bak/`，看完 `cp` 回来，再 `cmp`）；最后一条改完恢复以后再 `npm run build` 一次：

1. `<LrSchedulePlot di={d} si={s} />` 改成 `<LrSchedulePlot di={s} si={d} />`（`src/components/viz/LrScheduleExplorer.tsx`，图读反了两个滑块）：`2 failed`
2. `initial: LS_INIT.d, format` 改成 `initial: LS_INIT.d + 1, format`（`src/components/viz/LrScheduleExplorer.tsx`，衰减段从 300 步起）：`2 failed`
3. `label: 'WSD 的衰减段', min` 改成 `label: 'WSD 衰减段', min`（`src/components/viz/LrScheduleExplorer.tsx`，滑块的名字改了）：`4 failed`
4. `format: (v: number) => String(LS_NOISES[v]) }` 改成 `format: (v: number) => String(LS_NOISES[3 - v]) }`（`src/components/viz/LrScheduleExplorer.tsx`，噪声滑块的取值写反）：`2 failed`
5. `x1={lsxL(cut)} y1={LSX.PY}` 改成 `x1={lsxL(cut + 100)} y1={LSX.PY}`（`src/components/viz/LrScheduleExplorer.tsx`，左边的虚线晚了 100 步）：`2 failed`
6. ``${a}\u00a0×\u00a010` 改成 ``${a} × 10`（`src/lib/lr-schedule.ts`，读数里用普通的空格）：`2 failed`
7. ``${d}\u00a0步（` 改成 ``${d} 步（`（`src/lib/lr-schedule.ts`，衰减段的取值用普通的空格）：`2 failed`
8. `  LEGEND_Y: 189,` 改成 `  LEGEND_Y: 172,`（`src/lib/lr-schedule.ts`，图例压住横轴的名字）：`2 failed`
9. `.viz-svg [data-hl-on] .lsx__curve { stroke: var(--link-hl); stroke-width: 2.5px; }` 改成 `.viz-svg [data-hl-on] .lsx__curve { stroke-width: 2.5px; }`（`src/styles/viz.css`，点亮时线不换色，和平时的颜色一样）：`2 failed`
10. `.viz-svg .lsx__hitline, .viz-svg [data-hl-on] .lsx__hitline { fill: none; stroke: transparent; stroke-width: 12px; stroke-linecap: round; pointer-events: stroke; }` 改成 `.viz-svg .lsx__hitline, .viz-svg [data-hl-on] .lsx__hitline { fill: none; stroke: transparent; stroke-width: 12px; pointer-events: stroke; }`（`src/styles/viz.css`，热区没有圆头）：`2 failed`
11. `.viz-svg .lsx__hitline, .viz-svg [data-hl-on] .lsx__hitline { fill: none; stroke: transparent; stroke-width: 12px; stroke-linecap: round; pointer-events: stroke; }` 改成 `.viz-svg .lsx__hitline, .viz-svg [data-hl-on] .lsx__hitline { fill: none; stroke: transparent; stroke-width: 12px; stroke-linecap: round; pointer-events: none; }`（`src/styles/viz.css`，透明的粗线不接指针）：`4 failed`
12. `.lsx__row-read[data-hl-on] { background:` 改成 `.lsx__row-read[data-hl-off] { background:`（`src/styles/viz.css`，读数行点亮时没有底色）：`2 failed`
13. `html[data-hl-active]:not(:has(.lsx__sched--cos[data-hl-on])) .viz-svg .lsx__pair--cos { opacity: 0.25; }` 改成 ``（`src/styles/viz.css`，余弦一对不变淡）：`4 failed`
14. `html[data-hl-active] .viz-svg .lsx__pair--guide { opacity: 0.25; }` 改成 ``（`src/styles/viz.css`，「WSD 开始衰减」一对不变淡）：`4 failed`
15. `.lsx__curve--cos { stroke: var(--accent); }` 改成 `.lsx__curve--cos { stroke: var(--viz-latent); }`（`src/styles/viz.css`，余弦和 WSD 一样的颜色）：`2 failed`
16. `.lsx__curve--const { stroke: var(--viz-muted); stroke-dasharray: 4 3; }` 改成 `.lsx__curve--const { stroke: var(--viz-muted); }`（`src/styles/viz.css`，常数画成实线）：`2 failed`
17. `grid-template-columns: auto minmax(100px, 1fr) 7.5em; }` 改成 `grid-template-columns: auto minmax(100px, 1fr) 4.5em; }`（`src/styles/viz.css`，取值列用默认的 4.5em，「200 步（20%）」折行）：`1 failed`
18. `WSD 是 $1.37\times10^{-3}$，余弦` 改成 `WSD 是 $1.36\times10^{-3}$，余弦`（`src/content/topics/optimization/lr-schedules.mdx`，对比题的读数写错）：`2 failed`
19. `合计 5490.95` 改成 `合计 5490.9`（`src/content/topics/optimization/lr-schedules.mdx`，计算题的面积写错）：`2 failed`
20. `常数是线性降到 0 的 12.7 倍。` 改成 `常数是线性降到 0 的 12.7 倍（2607.10959）。`（`src/content/topics/optimization/lr-schedules.mdx`，正文里出现窗口内的论文）：`2 failed`
21. `      topic: 'lr-schedules',` 改成 `      topic: 'mid-training-annealing',`（`src/data/glossary.ts`，WSD 的详解还在 mid-training-annealing）：`2 failed`
22. `学习率怎样预热、怎样降下来，见「学习率调度：warmup、余弦、WSD 与 schedule-free」那一页。` 改成 ``（`src/content/topics/optimization/sgd-momentum-adam.mdx`，sgd-momentum-adam 没有指过来）：`2 failed`
23. `  # @hl:wsd` 改成 ``（`solutions/optimization/schedules.py`，WSD 的衰减那一行没有 key）：`4 failed`
24. `  # @hl:cos` 改成 `  # @hl:lin`（`solutions/optimization/schedules.py`，余弦那一行挂了线性降到 0 的 key）：`2 failed`

这些是 brief 点名的图的错（两个滑块读反、滑块的名字和初值、取值和读数里少了不换行的空格、点亮时的线和平时的颜色一样、热区没有圆头或不接指针、读数行没有底色、图例不按组变淡、颜色和虚线、桌面上取值那一栏的宽度），以及答案和正文里的数、缩写表的详解、指过来的那句话、代码里挂的 key。桌面上取值那一栏的宽度（第 17 条）只在 desktop 一个项目里失败，390 下照全站的规则另占一行。每条恢复以后 `cmp` 都一样。

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  148 passed (148)`、`Tests  1475 passed (1475)`（和 Task 1 一样）；pytest `1314 passed`（多了 `test_schedules.py` 的 26 个）；`135 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（没有这个 venv 就跳过）
Expected：`1314 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1834 passed`、`12 skipped`（比开始前多 14 个：本页 spec 的 12 个和 `samples.spec.ts` 按页面生成的 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 202、对比 116、计算 107、开放 116、手撕 88，共 629 题（多了本页的 6 道）。

Run: `python3 -c 'import re;s=open("dist/index.html",encoding="utf-8").read();t=re.sub(r"<[^>]+>"," ",s);t=re.sub(r"\s+"," ",t);[print(m) for m in re.findall(r"(优化器与训练动态|位置编码|手撕代码) (\d+ 个知识点 · \d+ 题|待补充)",t)]'`
Expected：`('优化器与训练动态', '7 个知识点 · 38 题')`、`('位置编码', '7 个知识点 · 40 题')`、`('手撕代码', '110 个知识点 · 93 题')`。

Run: `command grep -c "topic: 'lr-schedules'" src/data/glossary.ts && command grep -c "topic: 'mid-training-annealing'" src/data/glossary.ts`
Expected：`1`、`0`（`WSD` 是缩写表里唯一一条详解在 mid-training-annealing 的；第二条命令打印 `0` 时退出码是 1，不算失败）。

Run: `command grep -n "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少\|乘以\|单作者\|省.*倍\|慢.*倍" src/content/topics/optimization/lr-schedules.mdx solutions/optimization/schedules.py solutions/optimization/test_schedules.py tests/e2e/lr-schedules.spec.ts`
Expected：没有输出。

Run: `command grep -n '@step:[0-9]* .*：' solutions/optimization/schedules.py`
Expected：没有输出。

本页按 id 引用的论文都在 `papers` 里，`papers` 里的每一篇正文都引到了，2026 年 6 月以后的 id 只出现在答案里：

```bash
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))))' src/content/topics/optimization/lr-schedules.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' src/content/topics/optimization/lr-schedules.mdx
```

Expected：`lr-schedules.mdx [] []`，第二行 `[]`。

每句话最多一个全角冒号：

Run: `python3 .superpowers/sdd/10c-logs/colons.py src/content/topics/optimization/lr-schedules.mdx src/content/topics/pretraining/mid-training-annealing.mdx src/content/topics/optimization/sgd-momentum-adam.mdx src/content/topics/optimization/adamw-weight-decay.mdx`
Expected：没有输出（加和改的五句各引了一个带冒号的标题，句子里没有别的全角冒号）。

- [ ] **Step 12: 量公式、代码块和图**

起预览：`npx astro preview --port 4399 --host 127.0.0.1`（用 `lsof -nP -t -iTCP:4399 -sTCP:LISTEN` 找到监听的 PID，`ps -o command= -p <PID>` 确认是本仓库的 `astro preview`）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs optimization/lr-schedules/ optimization/sgd-momentum-adam/ optimization/adamw-weight-decay/ pretraining/mid-training-annealing/; done`
Expected：两种配色一样。本页 `tables=[] displays=5 cut=0 minDisplaySlack=468 pageOverflow=0`，390 下 `pageOverflow=0 scrollingDisplays=0`；sgd-momentum-adam（`displays=5 cut=0 minDisplaySlack=488`）、adamw-weight-decay（`displays=4 cut=0 minDisplaySlack=473`）、mid-training-annealing（`tables=[{"cw":760,"nat":690,"slack":70}] displays=4 cut=0 minDisplaySlack=442`）和开始前一样，390 下都是 `pageOverflow=0 scrollingDisplays=0`（加的句子里没有式子）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs optimization/lr-schedules/ optimization/sgd-momentum-adam/ optimization/adamw-weight-decay/ pretraining/mid-training-annealing/ optimization/`
Expected：1280 下五页都是 `scrollingPre=[] scrollingAc=[]`。390 下本页的 AnnotatedCode 在自己的框里多出 179px、手撕题答案里的代码块多出 293px，sgd-momentum-adam（309、287px）、adamw-weight-decay（309、193px）、mid-training-annealing（AnnotatedCode 343px）也和以前一样，不算问题（D62）；模块页是 `scrollingPre=[] scrollingAc=[]`。

Run: `ORIGIN=http://127.0.0.1:4399/ ALL=1 node .superpowers/sdd/14c-logs/scripts/slack390all.mjs optimization/lr-schedules/`
Expected：`displays=5 min390=58`，五个式子的余量是 58、116、144、110、99px（最窄的是四种调度的三行，余弦一行的 $\tfrac{1 + \cos\pi u}{2}$ 写成分数才放下；写成 $\tfrac12(\dots)(1 + \cos\pi u)$ 时只剩 5px），没有 `LOW` 行。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/14c-logs/scripts/svgfit.mjs figure.viz-explorable optimization/lr-schedules/`
Expected：`[1280] optimization/lr-schedules/ texts=21 pageOverflow=0 svgWidth=704` 和 `[390] optimization/lr-schedules/ texts=21 pageOverflow=0 svgWidth=294`，下面没有别的行（别的设定下有没有字出框、压住，由 spec 的第四个测试查）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/14c-logs/scripts/sliderw.mjs optimization/lr-schedules/`
Expected：「WSD 的衰减段」「梯度噪声 σ²」390 下都是 320px、480 下 410px、600 下 256px；601 下 320、337px，700 下 419、436px；800、900、1280、1600 下 145、162px；1024 下 133、150px。两条的名字高度都是 23px（一行）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/14c-logs/scripts/valw.mjs optimization/lr-schedules/`
Expected：两个滑块在两端的取值都在格子里、只占一行，「100 步（10%）」「500 步（50%）」98.1px，「0」8.2px，「0.1」24.6px；601 和 1280 下取值列 102px（Task 1 的 7.5em），390 下取值列跟着字走（98、98、8、25px），每一项都是 `over=0 lines=1.7`。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/14c-logs/scripts/acwide.mjs optimization/lr-schedules/`
Expected：一个代码框，`"cw": 758`、`"sw": 758`（不滚动），`"wide": []`。余弦终点和衰减段的守卫放在 region 外的 `_check_floor`、`_check_decay` 里，就是为了这一条（报错的整句写在 region 里时有两行超过 90 个字符，1280 下多出 44px）。

量完按 PID 停掉预览，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 人工看一遍**

1280 和 390、亮色和暗色各看一遍：左边是四种调度的学习率，都先预热 20 步，常数是灰色的虚线、余弦是主色的实线、WSD 是紫色的实线、线性降到 0 是绿色的点线，两边都有一条 WSD 开始衰减的竖的虚线（默认在第 800 步）；右边是对数轴上 loss 的期望。默认设定下四行读数是：常数 $1.27\times10^{-2}$、余弦 $1.44\times10^{-3}$、WSD $1.37\times10^{-3}$、线性降到 0 $9.99\times10^{-4}$，面积 990.5、549.95、891、501。把噪声拖到 0，常数的 loss 最低；拖到 0.004，WSD 最低；拖到 0.1，线性降到 0 最低、余弦第二。把衰减段拖到 100 和 500 步，竖的虚线跟着移，WSD 的读数在 $\sigma^2 = 0.02$ 下从 $1.87\times10^{-3}$ 变到 $9.78\times10^{-4}$。指着代码里挂了 key 的三行，图里对应的两条曲线和它的读数行亮起来；指着一条曲线，它那一组的两条线变成 2.5px 的高亮色、读数行有底色，别的三对图例和「WSD 开始衰减」一对变淡。桌面上「WSD 的衰减段」的取值「200 步（20%）」只占一行；390 下两个滑块各占一行，名字和取值都只占一行，图例不压住横轴的名字，读数不出框。「推导」一节的式子在 390 下不滚动。

- [ ] **Step 14: 提交**

```bash
git add solutions/optimization/schedules.py solutions/optimization/test_schedules.py src/content/topics/optimization/lr-schedules.mdx tests/e2e/lr-schedules.spec.ts src/content/topics/pretraining/mid-training-annealing.mdx src/content/topics/optimization/sgd-momentum-adam.mdx src/content/topics/optimization/adamw-weight-decay.mdx src/data/glossary.ts tests/e2e/sgd-momentum-adam.spec.ts tests/e2e/adamw-weight-decay.spec.ts tests/e2e/optimizer-memory.spec.ts tests/e2e/mid-training-annealing.spec.ts README.md
git commit -m "feat: lr-schedules topic, the seventh page of the optimization module, with warmup as 1706.02677 v2 runs it (8k batch, 0.1 to 3.2 over 5 epochs, table 1's 23.60%, 24.84%, 25.88% and 23.74%), 2406.09405 v2's reading (the target learning rate the network can take, edge of stability at 2/eta from 2103.00065 v3) against RAdam's variance (1908.03265 v4 algorithm 2, rho_t > 4 from step 5 at beta2 = 0.999, the page's count) and the implicit warmup sqrt(1 - beta2^t); cosine as 1608.03983 v5 eq. (5), linear to zero as 2310.07831 v2 corollary 2 (RG/sqrt T for the last iterate, all but ViT in its table 3, 117M to 3.5B on C4) and 2502.15938 v2 (610M at 80 against 200 tokens per parameter, the AdamW average over 1/(eta lambda)); WSD as 2404.06395 v3 eq. (1) (10% of the tokens enough, 2.5% not, a 5000-step half-life, 192 against 20 tokens per parameter), 2405.18392 v3's (1-sqrt) and its 20% plateau, 2410.05192 v3's river valley and WSD-S at 0.1B to 1.2B, 2408.11029 v2's S_1 and S_2 and 2603.16127 v1's undecayed models that fine-tune better; schedule-free SGD as 2405.15682 v4 section 2 eqs. (3) to (5) (x the equal-weighted mean of z for every beta, Polyak-Ruppert at 0, primal averaging at 1, theorem 1's RG/sqrt T, Schedule-Free AdamW without a first-moment buffer), 2405.18392 v3 section 4.2 at 210M, 2605.19095 v1's 31% shorter time to the same loss at 120M and 1000 tokens per parameter and 2602.03702 v2's 150M to 32 and 300M to 16 times Chinchilla; four 2026 papers only in answers (2607.10959, 2607.12360, 2608.24814, 2609.33041); LrScheduleExplorer in the figure section with a warning that it is a 5-direction quadratic, the figure-anchored compare question (9.99e-4, 1.37e-3, 1.44e-3 and 1.27e-2 at the default, constant 12.7 times linear to zero, the orders at noise 0, 0.004 and 0.1 and at a 100- and 500-step WSD decay), the calc question at T = 10000 (1.65e-4, 3.69e-5, 1.5e-4, 8.79e-5, 3.06e-5 and the areas 5490.95, 8901 and 5001), and a required solution schedules.py (warmup_cosine, wsd with a linear or (1-sqrt) decay, linear_to_zero, schedule_free_sgd, the noisy quadratic's recursion and the figure's twins) tested step by step against torch 2.12.0 and 2.15.0's LinearLR, CosineAnnealingLR, LambdaLR and SequentialLR (within 1e-13 of the peak, LinearLR rejecting a zero start), the shapes and areas, schedule-free line by line against eqs. (3) to (5) with the gradient at y, the running mean for every beta, both averages, theorem 1's bound and unchanged inputs, the recursion against 400,000 seeded trajectories, the fixed point eta sigma^2/(2 - eta h) and the flattest direction's progress between its two area bounds, the figure's settings read from src/lib/anneal-recipes.ts and its readouts equal to src/lib/lr-schedule.ts with the same guards, and the calc answer's numbers (51 mutations killed on both Pythons), and E2E checking both ends of both sliders with the values inside their columns, every readout, the guides, the code lines, readout rows and curves lighting each other with the legend pairs dimming, the colours, dashes and lit strokes in both themes, no stray labels at any setting, the answers' numbers (through the KaTeX annotation where they are formulas) and the window papers only in answers (24 E2E mutations killed); mid-training-annealing's two sentences that left schedules to a later module point here, sgd-momentum-adam's and adamw-weight-decay's intuitions point here and list it as related, the glossary's WSD sends its details here, the module page lists seven pages and the home tile reads 7 topics and 38 questions, README lists the keys and the solution (Vitest 148 files / 1475, pytest 1314 on torch 2.12.0 and 2.15.0, 135 pages)"
```

---

### Task 3: batch-size-noise-scale 的 Explorable（`NoiseScaleExplorer`）

**推荐模型：** standard（三个新文件照抄；CSS 末尾追加；README 一处按原文替换）

**Files:**
- Create: `src/lib/noise-scale.ts`、`src/components/viz/NoiseScaleExplorer.tsx`、`tests/unit/noise-scale.test.tsx`
- Modify: `src/styles/viz.css`（末尾、Task 1 的 `lsx__` 一节后面追加 `bnx__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`Explorable`、`Board`、全站的联动高亮（和 Task 1 一样的用法）。不读别的 lib：图是 1812.06162 的闭式，没有要和别的页面共用的数。
- Produces：
  - `src/lib/noise-scale.ts`：设定 `BN_BATCHES`（`[64, 128, …, 16384]` 九档）、`BN_NOISES`（`[256, 1024, 4096]`）、`BN_REF`（两条规则的起点 64）、`BN_INIT`（`{ b: 4, n: 1 }`：$B = 1024$、噪声尺度 1024）；`bnSteps(b, bn)`（$S/S_{\min} = 1 + B_{\text{noise}}/B$）、`bnSamples(b, bn)`（$E/E_{\min} = 1 + B/B_{\text{noise}}$）、`bnOpt(b, bn)`（SGD 的最优步长除以 batch 无穷大时的，$1/(1 + B_{\text{noise}}/B)$）、`bnLin(b, bn)`（线性规则的学习率是最优步长的几倍，$(B + B_{\text{noise}})/(64 + B_{\text{noise}})$）、`bnSqrt(b, bn)`（平方根规则的，再乘 $\sqrt{64/B}$）、`bnCross(bn)`（线性规则过 2 倍的 batch，$B_{\text{noise}} + 128$）、`bnFmt(x)`（三位有效数字，只收 $[0.1, 100)$）、`bnReadouts(bi, ni)`（`BnReadouts`：`b`、`noise`、`steps`、`samples`、`crit`、`lin`、`cross`、`sqrt` 八个字符串）、`BnCurve`（`'steps' | 'samples' | 'lin' | 'sqrt'`）、`bnCurve(kind, bn)`（一条线上的点）、几何 `BNX`（`W` 400、`H` 212、左右两块各 150 宽，`LEGEND_Y` 189、`LEGEND_Y2` 205）和 `bnxL`、`bnxR`、`bnxYL`、`bnxYR`（四个坐标，越界就抛错）。
  - `src/components/viz/NoiseScaleExplorer.tsx`：命名导出 `NoiseScalePlot({ bi, ni })`、默认导出 `NoiseScaleExplorer`（页面里用 `client:visible`），两个滑块的参数导出成 `BN_PARAMS`。滑块的 key 是 `b`、`n`，名字是「batch B」「噪声尺度」，取值写成那一档的数（`1024`），不写序号。
  - 联动 key：`steps`、`samples`（左边的两条线和线上当前 $B$ 的点、第一、二行读数）、`crit`（左边两条线交点上的圈、右边 $B = B_{\text{noise}}$ 的竖线、第三行读数）、`lin`、`sqrt`（右边的两条线和它们的点、第四、五行读数）。当前 $B$ 的点线、右边 1 倍的实线和 2 倍的虚线不在任何一组里。Task 4 的解法给 `steps`、`samples`、`lin`、`sqrt` 各挂一行代码，`crit` 不挂。
  - 类名（Task 4 的 E2E 用）：`bnx`（`data-b`、`data-n`，是那一档的数）、`bnx__title`、`bnx__frame`、`bnx__grid`、`bnx__opt`、`bnx__twice`、`bnx__ytick`、`bnx__tick`、`bnx__now`、`bnx__set`（`--steps`、`--samples`、`--lin`、`--sqrt`、`--crit`）、`bnx__hitline`、`bnx__curve`（`--steps` 等四个）、`bnx__dot`（同上）、`bnx__critline`、`bnx__hitring`、`bnx__ring`、`bnx__key`、`bnx__pair`（四条线和 `--crit`、`--now`、`--opt`、`--twice`）、`bnx__swatch`、`bnx__name`、`bnx__read`、`bnx__row-read`、`bnx__note`，读数的 `b[data-v]`（`steps`、`samples`、`crit`、`lin`、`cross`、`sqrt`）。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/noise-scale.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import NoiseScaleExplorer, { BN_PARAMS, NoiseScalePlot } from '../../src/components/viz/NoiseScaleExplorer';
import { BN_BATCHES, BN_INIT, BN_NOISES, BN_REF, BNX, bnCross, bnCurve, bnFmt, bnLin, bnOpt, bnReadouts, bnSamples, bnSqrt, bnSteps, bnxL, bnxR, bnxYL, bnxYR, type BnCurve } from '../../src/lib/noise-scale';

const render = (bi: number, ni: number) => renderToStaticMarkup(<NoiseScalePlot bi={bi} ni={ni} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
// 每一档噪声尺度（256、1024、4096）、九档 batch 的读数：步数/样本数/线性规则/平方根规则
const TABLE = [
  '5/1.25/1.00/1.00 3/1.5/1.20/0.849 2/2/1.60/0.800 1.5/3/2.40/0.849 1.25/5/4.00/1.00 1.125/9/7.20/1.27 1.0625/17/13.6/1.70 1.03125/33/26.4/2.33 1.015625/65/52.0/3.25',
  '17/1.0625/1.00/1.00 9/1.125/1.06/0.749 5/1.25/1.18/0.588 3/1.5/1.41/0.499 2/2/1.88/0.471 1.5/3/2.82/0.499 1.25/5/4.71/0.588 1.125/9/8.47/0.749 1.0625/17/16.0/1.00',
  '65/1.015625/1.00/1.00 33/1.03125/1.02/0.718 17/1.0625/1.05/0.523 9/1.125/1.11/0.392 5/1.25/1.23/0.308 3/1.5/1.48/0.261 2/2/1.97/0.246 1.5/3/2.95/0.261 1.25/5/4.92/0.308',
];
const line = (ni: number) =>
  BN_BATCHES.map((_, bi) => {
    const r = bnReadouts(bi, ni);
    return `${r.steps}/${r.samples}/${r.lin}/${r.sqrt}`;
  }).join(' ');
const LEFT: readonly BnCurve[] = ['steps', 'samples'];
const pts = (k: BnCurve, bn: number) =>
  bnCurve(k, bn)
    .map(([b, y]) => (LEFT.includes(k) ? `${bnxL(b)},${bnxYL(y)}` : `${bnxR(b)},${bnxYR(y)}`))
    .join(' ');
const VAL: Record<BnCurve, (b: number, bn: number) => number> = { steps: bnSteps, samples: bnSamples, lin: bnLin, sqrt: bnSqrt };

describe('the steps–examples trade-off and two learning-rate rules (1812.06162)', () => {
  it('the settings and the sliders’ start: B = 1024 on a noise scale of 1024, the critical point', () => {
    expect(BN_BATCHES).toEqual([64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]);
    expect(BN_NOISES).toEqual([256, 1024, 4096]);
    expect(BN_REF).toBe(64);
    expect(BN_INIT).toEqual({ b: 4, n: 1 });
    expect(BN_BATCHES[BN_INIT.b]).toBe(BN_NOISES[BN_INIT.n]);
  });

  it('S/S_min = 1 + B_noise/B and E/E_min = 1 + B/B_noise satisfy eq. 2.11, with E = B·S and B_crit = E_min/S_min = B_noise', () => {
    for (const bn of [...BN_NOISES, 100, 3000])
      for (const b of [...BN_BATCHES, 1, 50, 777, 1e6]) {
        const s = bnSteps(b, bn);
        const e = bnSamples(b, bn);
        // (S/S_min − 1)(E/E_min − 1) = 1；二的幂上是精确的，别的数有舍入：10⁻¹² 够，实测最多差 1.3 × 10⁻¹³（B = 10⁶、噪声尺度 100，1 + 10⁻⁴ 再减 1 丢掉了十几位）
        expect(Math.abs((s - 1) * (e - 1) - 1)).toBeLessThan(1e-12);
        // 样本数 E = B·S，最少的样本数 E_min = B_noise·S_min：E/E_min = (B/B_noise)·S/S_min
        expect(e).toBeCloseTo((b / bn) * s, 10);
        expect(bnOpt(b, bn)).toBe(1 / s);
        expect(s).toBeGreaterThan(1);
        expect(e).toBeGreaterThan(1);
      }
    for (const bn of BN_NOISES) {
      expect(bnSteps(bn, bn)).toBe(2);
      expect(bnSamples(bn, bn)).toBe(2);
      // 噪声尺度就是论文图 3 的「转折点」：训练速度降到最大的 50%
      expect(bnOpt(bn, bn)).toBe(0.5);
      for (const b of BN_BATCHES) {
        expect((bnSteps(b, bn) - 1) * (bnSamples(b, bn) - 1)).toBe(1);
        expect(bnSamples(b, bn)).toBe((b / bn) * bnSteps(b, bn));
      }
    }
    // 计算题的数：噪声尺度 10⁶，B = 2.5 × 10⁵、10⁶、4 × 10⁶
    expect([2.5e5, 1e6, 4e6].map((b) => [bnSteps(b, 1e6), bnSamples(b, 1e6)])).toEqual([
      [5, 1.25],
      [2, 2],
      [1.25, 5],
    ]);
    // 步数随 B 减少、样本数随 B 增加
    for (const bn of BN_NOISES)
      for (let i = 1; i < BN_BATCHES.length; i++) {
        expect(bnSteps(BN_BATCHES[i], bn)).toBeLessThan(bnSteps(BN_BATCHES[i - 1], bn));
        expect(bnSamples(BN_BATCHES[i], bn)).toBeGreaterThan(bnSamples(BN_BATCHES[i - 1], bn));
      }
  });

  it('the two rules from B = 64: ε_opt(64)·(B/64) and ε_opt(64)·√(B/64), each divided by ε_opt(B)', () => {
    for (const bn of [...BN_NOISES, 100])
      for (const b of [...BN_BATCHES, 100, 5000]) {
        // 规则的学习率除以这个 B 上的最优步长，按定义算一遍；13 位（5 × 10⁻¹⁴）够，实测最多差 3.6 × 10⁻¹⁵
        expect(bnLin(b, bn)).toBeCloseTo((bnOpt(64, bn) * (b / 64)) / bnOpt(b, bn), 13);
        expect(bnSqrt(b, bn)).toBeCloseTo((bnOpt(64, bn) * Math.sqrt(b / 64)) / bnOpt(b, bn), 13);
        expect(bnLin(b, bn) / bnSqrt(b, bn)).toBeCloseTo(Math.sqrt(b / 64), 13);
      }
    for (const bn of BN_NOISES) {
      expect(bnLin(64, bn)).toBe(1);
      expect(bnSqrt(64, bn)).toBe(1);
      // 线性规则在 B = B_noise + 128 时正好是 2 倍，之前不到、之后超过
      expect(bnCross(bn)).toBe(bn + 128);
      expect(bnLin(bnCross(bn), bn)).toBe(2);
      expect(bnLin(bnCross(bn) - 1, bn)).toBeLessThan(2);
      expect(bnLin(bnCross(bn) + 1, bn)).toBeGreaterThan(2);
      // 平方根规则在对数轴上以 B_noise 为中心对称，最低点在 B_noise，值是 2√(64·B_noise)/(64 + B_noise)，回到 1 是在 B = B_noise²/64
      expect(bnSqrt(bn, bn)).toBeCloseTo((2 * Math.sqrt(64 * bn)) / (64 + bn), 15);
      for (const b of [100, 300, 2000]) {
        expect(bnSqrt(b, bn)).toBeGreaterThan(bnSqrt(bn, bn));
        expect(bnSqrt((bn * bn) / b, bn)).toBeCloseTo(bnSqrt(b, bn), 13);
      }
      expect(bnSqrt((bn * bn) / 64, bn)).toBeCloseTo(1, 14);
    }
    expect(bnSqrt(1024, 1024)).toBe(8 / 17);
    expect(bnSqrt(16384, 1024)).toBe(1);
    expect(bnSqrt(1024, 256)).toBe(1);
    // 默认（B = B_noise = 1024）：线性 2048/1088 = 32/17，平方根 8/17
    expect(bnLin(1024, 1024)).toBe(32 / 17);
  });

  it('the guards of the model and the format, on both sides', () => {
    for (const bad of [0, -1, NaN, Infinity, true as unknown as number]) {
      for (const f of [bnSteps, bnSamples, bnOpt, bnLin, bnSqrt]) {
        expect(() => f(bad, 1024)).toThrow(`a batch size must be a positive finite number, got ${bad}`);
        expect(() => f(1024, bad)).toThrow(`the noise scale must be a positive finite number, got ${bad}`);
      }
      expect(() => bnCross(bad)).toThrow(`the noise scale must be a positive finite number, got ${bad}`);
    }
    expect(bnSteps(1e-9, 1e-9)).toBe(2);
    expect(bnCross(1e-9)).toBe(128.000000001);
    expect([1, 1.6, 52, 8 / 17, 0.1, 99.94, 0.12345].map(bnFmt)).toEqual(['1.00', '1.60', '52.0', '0.471', '0.100', '99.9', '0.123']);
    for (const bad of [0.0999, 100, -1, NaN, Infinity]) expect(() => bnFmt(bad)).toThrow(`a ratio in [0.1, 100), got ${bad}`);
  });

  it('the readouts at every setting, none near a rounding midpoint', () => {
    for (let ni = 0; ni < 3; ni++) expect(line(ni)).toBe(TABLE[ni]);
    expect(bnReadouts(4, 1)).toEqual({ b: '1024', noise: '1024', steps: '2', samples: '2', crit: '1024', lin: '1.88', cross: '1152', sqrt: '0.471' });
    expect([0, 1, 2].map((ni) => [bnReadouts(0, ni).crit, bnReadouts(8, ni).cross, bnReadouts(3, ni).noise])).toEqual([
      ['256', '384', '256'],
      ['1024', '1152', '1024'],
      ['4096', '4224', '4096'],
    ]);
    expect(BN_BATCHES.map((_, bi) => bnReadouts(bi, 2).b)).toEqual(['64', '128', '256', '512', '1024', '2048', '4096', '8192', '16384']);
    for (const bad of [-1, 9, 0.5, NaN]) expect(() => bnReadouts(bad, 1)).toThrow(`the batch switch is an integer in [0, 8], got ${bad}`);
    for (const bad of [-1, 3, 0.5, NaN]) expect(() => bnReadouts(4, bad)).toThrow(`the noise switch is an integer in [0, 2], got ${bad}`);
    // 三位有效数字：每个读数离进位的中点都在末位的 0.02 以外（最近的是噪声尺度 256、B = 128 和 512 时平方根规则的 0.84853，差末位的 0.0281）
    let worst = 1;
    for (const bn of BN_NOISES)
      for (const b of BN_BATCHES)
        for (const x of [bnLin(b, bn), bnSqrt(b, bn)]) {
          const f = ((x / 10 ** Math.floor(Math.log10(x))) * 100) % 1;
          worst = Math.min(worst, Math.abs(f - 0.5));
        }
    expect(worst).toBeGreaterThan(0.02);
    expect(worst).toBeCloseTo(0.0281, 4);
  });

  it('the curves: 161 points from B = 64 to 16384, each inside its panel at every noise scale', () => {
    for (const k of ['steps', 'samples', 'lin', 'sqrt'] as const)
      for (const bn of BN_NOISES) {
        const c = bnCurve(k, bn);
        expect(c).toHaveLength(161);
        expect(c[0]).toEqual([64, VAL[k](64, bn)]);
        expect(c[80]).toEqual([1024, VAL[k](1024, bn)]);
        expect(c[160]).toEqual([16384, VAL[k](16384, bn)]);
        expect(c[1][0]).toBeCloseTo(2 ** 6.05, 12);
        const ys = c.map(([, y]) => y);
        if (LEFT.includes(k)) {
          expect(Math.min(...ys)).toBeGreaterThanOrEqual(1);
          expect(Math.max(...ys)).toBeLessThanOrEqual(128);
        } else {
          expect(Math.min(...ys)).toBeGreaterThanOrEqual(0.125);
          expect(Math.max(...ys)).toBeLessThanOrEqual(64);
        }
      }
    // 最高的是样本数和步数的 65（4096 和 256 两头），右边最高 52、最低 0.246
    expect(bnSamples(16384, 256)).toBe(65);
    expect(bnSteps(64, 4096)).toBe(65);
    expect(Math.min(...bnCurve('sqrt', 4096).map(([, y]) => y))).toBeCloseTo(0.2462, 4);
    expect(() => bnCurve('loss' as BnCurve, 1024)).toThrow('the curve is one of steps, samples, lin, sqrt, got loss');
  });
});

describe('NoiseScalePlot', () => {
  it('the geometry helpers, with their guards and the layout', () => {
    expect(BN_BATCHES.map(bnxL)).toEqual([30, 48.75, 67.5, 86.25, 105, 123.75, 142.5, 161.25, 180]);
    expect(BN_BATCHES.map(bnxR)).toEqual([230, 248.75, 267.5, 286.25, 305, 323.75, 342.5, 361.25, 380]);
    expect([1, 2, 4, 8, 16, 64, 128].map(bnxYL)).toEqual([146, 128.29, 110.57, 92.86, 75.14, 39.71, 22]);
    expect([0.125, 0.25, 1, 2, 8, 64].map(bnxYR)).toEqual([146, 132.22, 104.67, 90.89, 63.33, 22]);
    for (const bad of [63.9, 16385, NaN]) {
      expect(() => bnxL(bad)).toThrow(`a batch size in [64, 16384], got ${bad}`);
      expect(() => bnxR(bad)).toThrow(`a batch size in [64, 16384], got ${bad}`);
    }
    for (const bad of [0.99, 128.1, NaN]) expect(() => bnxYL(bad)).toThrow(`a ratio in [1, 128], got ${bad}`);
    for (const bad of [0.124, 64.1, NaN]) expect(() => bnxYR(bad)).toThrow(`a ratio in [0.125, 64], got ${bad}`);
    expect(BNX).toEqual({ W: 400, H: 212, LX: 30, LW: 150, RX: 230, RW: 150, XMIN: 6, XMAX: 14, LYMAX: 7, RYMIN: -3, RYMAX: 6, PY: 22, PH: 124, TICK_Y: 157, NAME_Y: 169, LEGEND_Y: 189, LEGEND_Y2: 205 });
    // 左边横轴的「16384」（9px，约宽 25）的右端离右边纵轴的「1/8」（约宽 13）的左端还有 10 以上；右边的「16384」离画板的右边还有 4
    expect(BNX.LX + BNX.LW + 12.5 + 10 + 13 + 3).toBeLessThanOrEqual(BNX.RX);
    expect(BNX.RX + BNX.RW + 12.5 + 4).toBeLessThanOrEqual(BNX.W);
    // 两个标题（10px，各 11、12 个字）都在自己那一格里
    expect(BNX.LX + 12 * 10).toBeLessThanOrEqual(BNX.RX - 10);
    expect(BNX.RX + 11 * 10).toBeLessThanOrEqual(BNX.W);
    // 刻度的字框（9px，约高 10.8）在框的下面；横轴的名字比刻度低 12；两行图例和横轴的名字、彼此都隔 14 以上，第二行的字框离画板的下边还要 2
    expect(BNX.TICK_Y - 9).toBeGreaterThan(BNX.PY + BNX.PH);
    expect(BNX.NAME_Y - BNX.TICK_Y).toBeGreaterThanOrEqual(12);
    expect(BNX.LEGEND_Y - BNX.NAME_Y).toBeGreaterThanOrEqual(16);
    expect(BNX.LEGEND_Y2 - BNX.LEGEND_Y).toBeGreaterThanOrEqual(14);
    expect(BNX.LEGEND_Y2 + 2.7 + 2).toBeLessThanOrEqual(BNX.H);
    // 左边相邻两个纵轴刻度（1 和 2）隔 17.7，右边（1 和 2）隔 13.8，都比 9px 的字高
    expect(bnxYL(1) - bnxYL(2)).toBeGreaterThan(11);
    expect(bnxYR(1) - bnxYR(2)).toBeGreaterThan(11);
  });

  it('the frames, the grid, the reference lines, the ticks and the titles', () => {
    const h = render(4, 1);
    expect(h).toContain('<text class="bnx__title" x="30" y="16">步数、样本数是最少的几倍</text><text class="bnx__title" x="230" y="16">学习率是最优步长的几倍</text>');
    expect(h).toContain(
      '<rect class="bnx__frame" x="30" y="22" width="150" height="124"></rect><line class="bnx__grid" x1="30" y1="128.29" x2="180" y2="128.29"></line><line class="bnx__grid" x1="30" y1="110.57" x2="180" y2="110.57"></line><line class="bnx__grid" x1="30" y1="75.14" x2="180" y2="75.14"></line><line class="bnx__grid" x1="30" y1="39.71" x2="180" y2="39.71"></line>',
    );
    expect(h).toContain(
      '<rect class="bnx__frame" x="230" y="22" width="150" height="124"></rect><line class="bnx__grid" x1="230" y1="63.33" x2="380" y2="63.33"></line><line class="bnx__opt" x1="230" y1="104.67" x2="380" y2="104.67"></line><line class="bnx__twice" x1="230" y1="90.89" x2="380" y2="90.89"></line>',
    );
    expect([...h.matchAll(/class="bnx__ytick" x="([^"]+)" y="([^"]+)" text-anchor="end">([^<]*)</g)].map((m) => `${m[3]}@${m[1]},${m[2]}`)).toEqual([
      '1@27,149',
      '2@27,131.29',
      '4@27,113.57',
      '16@27,78.14',
      '64@27,42.71',
      '1/8@227,149',
      '1@227,107.67',
      '2@227,93.89',
      '8@227,66.33',
      '64@227,25',
    ]);
    // 横轴第一个刻度从框的左边往右写（start），别的居中：「64」（约宽 11）不压住纵轴最下面右对齐在 27、227 的「1」「1/8」
    expect([...h.matchAll(/class="bnx__tick" x="([^"]+)" y="([^"]+)" text-anchor="(\w+)">([^<]*)</g)].map((m) => `${m[4]}@${m[1]},${m[2]} ${m[3]}`)).toEqual([
      '64@30,157 start',
      '256@67.5,157 middle',
      '1024@105,157 middle',
      '4096@142.5,157 middle',
      '16384@180,157 middle',
      '64@230,157 start',
      '256@267.5,157 middle',
      '1024@305,157 middle',
      '4096@342.5,157 middle',
      '16384@380,157 middle',
      'batch B（对数刻度）@105,169 middle',
      'batch B（对数刻度）@305,169 middle',
    ]);
  });

  it('the current B is a dotted line in both panels, outside every group', () => {
    const now = (x: number, y: number) => `<line class="bnx__now" x1="${x}" y1="22" x2="${x}" y2="146"></line><line class="bnx__now" x1="${y}" y1="22" x2="${y}" y2="146"></line><g class="bnx__set bnx__set--steps"`;
    expect(render(4, 1)).toContain(now(105, 305));
    expect(render(0, 0)).toContain(now(30, 230));
    expect(render(8, 2)).toContain(now(180, 380));
    expect(render(2, 1)).toContain(now(67.5, 267.5));
  });

  it('each curve is one group with its dot at the current B, drawn as steps, samples, lin, sqrt, and crit last', () => {
    for (const [bi, ni] of [[4, 1], [0, 0], [8, 2], [2, 1], [6, 0]]) {
      const b = BN_BATCHES[bi];
      const bn = BN_NOISES[ni];
      const dot = (k: BnCurve) =>
        LEFT.includes(k) ? `<circle class="bnx__dot bnx__dot--${k}" cx="${bnxL(b)}" cy="${bnxYL(VAL[k](b, bn))}" r="2.5"></circle>` : `<circle class="bnx__dot bnx__dot--${k}" cx="${bnxR(b)}" cy="${bnxYR(VAL[k](b, bn))}" r="2.5"></circle>`;
      const groups = (['steps', 'samples', 'lin', 'sqrt'] as const).map((k) => `<g class="bnx__set bnx__set--${k}" data-hl="${k}"><polyline class="bnx__hitline" points="${pts(k, bn)}"></polyline><polyline class="bnx__curve bnx__curve--${k}" points="${pts(k, bn)}"></polyline>${dot(k)}</g>`).join('');
      const crit = `<g class="bnx__set bnx__set--crit" data-hl="crit"><line class="bnx__critline" x1="${bnxR(bn)}" y1="22" x2="${bnxR(bn)}" y2="146"></line><circle class="bnx__hitring" cx="${bnxL(bn)}" cy="128.29" r="7"></circle><circle class="bnx__ring" cx="${bnxL(bn)}" cy="128.29" r="4"></circle></g>`;
      expect(render(bi, ni)).toContain(`></line>${groups}${crit}<g class="bnx__key">`);
    }
    // 几个点：默认设定下两条左边的线在 (1024, 2) 相交，点也在那里；线性规则的点在 1.88，平方根在 0.471；左边两头是 17（纵坐标 73.59）
    const h = render(4, 1);
    expect(h).toContain('<circle class="bnx__dot bnx__dot--steps" cx="105" cy="128.29" r="2.5"></circle>');
    expect(h).toContain('<circle class="bnx__dot bnx__dot--samples" cx="105" cy="128.29" r="2.5"></circle>');
    expect(h).toContain(`<circle class="bnx__dot bnx__dot--lin" cx="305" cy="${bnxYR(32 / 17)}" r="2.5"></circle>`);
    expect(h).toContain(`<circle class="bnx__dot bnx__dot--sqrt" cx="305" cy="${bnxYR(8 / 17)}" r="2.5"></circle>`);
    expect([bnxYR(32 / 17), bnxYR(8 / 17)]).toEqual([92.09, 119.65]);
    expect(pts('steps', 1024).split(' ')[0]).toBe('30,73.59');
    expect(pts('steps', 1024).split(' ')[80]).toBe('105,128.29');
    expect(pts('samples', 1024).split(' ')[160]).toBe('180,73.59');
    expect(pts('lin', 256).split(' ')[160]).toBe(`380,${bnxYR(52)}`);
    expect(pts('sqrt', 1024).split(' ')[160]).toBe('380,104.67');
    // 临界点：噪声尺度 256、1024、4096 时圈在左边的 67.5、105、142.5，右边的竖线在 267.5、305、342.5
    expect([0, 1, 2].map((ni) => /<circle class="bnx__ring" cx="([^"]+)"/.exec(render(4, ni))?.[1])).toEqual(['67.5', '105', '142.5']);
    expect([0, 1, 2].map((ni) => /<line class="bnx__critline" x1="([^"]+)"/.exec(render(0, ni))?.[1])).toEqual(['267.5', '305', '342.5']);
  });

  it('the legend pairs in two rows, and each key on one figure group and one readout row', () => {
    const h = render(4, 1);
    expect(h).toContain(
      '<g class="bnx__key"><g class="bnx__pair bnx__pair--steps"><line class="bnx__swatch bnx__curve bnx__curve--steps" x1="4" y1="186" x2="16" y2="186"></line><text class="bnx__name" x="20" y="189">步数</text></g><g class="bnx__pair bnx__pair--samples"><line class="bnx__swatch bnx__curve bnx__curve--samples" x1="54" y1="186" x2="66" y2="186"></line><text class="bnx__name" x="70" y="189">样本数</text></g><g class="bnx__pair bnx__pair--crit"><circle class="bnx__swatch bnx__ring" cx="120" cy="186" r="3"></circle><text class="bnx__name" x="130" y="189">临界 batch</text></g><g class="bnx__pair bnx__pair--now"><line class="bnx__swatch bnx__now" x1="200" y1="182" x2="200" y2="190"></line><text class="bnx__name" x="210" y="189">当前 B</text></g><g class="bnx__pair bnx__pair--lin"><line class="bnx__swatch bnx__curve bnx__curve--lin" x1="4" y1="202" x2="16" y2="202"></line><text class="bnx__name" x="20" y="205">线性规则</text></g><g class="bnx__pair bnx__pair--sqrt"><line class="bnx__swatch bnx__curve bnx__curve--sqrt" x1="74" y1="202" x2="86" y2="202"></line><text class="bnx__name" x="90" y="205">平方根规则</text></g><g class="bnx__pair bnx__pair--opt"><line class="bnx__swatch bnx__opt" x1="154" y1="202" x2="166" y2="202"></line><text class="bnx__name" x="170" y="205">最优步长</text></g><g class="bnx__pair bnx__pair--twice"><line class="bnx__swatch bnx__twice" x1="224" y1="202" x2="236" y2="202"></line><text class="bnx__name" x="240" y="205">2 倍：loss 的期望不再下降</text></g></g>',
    );
    for (const [bi, ni] of [[4, 1], [0, 0], [8, 2]]) {
      const r = render(bi, ni);
      for (const key of ['steps', 'samples', 'crit', 'lin', 'sqrt']) expect(count(r, new RegExp(`data-hl="${key}"`, 'g'))).toBe(2);
      expect(count(r, /data-hl=/g)).toBe(10);
      expect(count(r, /class="bnx__hitline"/g)).toBe(4);
      expect(count(r, /class="bnx__hitring"/g)).toBe(1);
      expect(count(r, /class="bnx__dot /g)).toBe(4);
      expect(count(r, /class="bnx__now"/g)).toBe(2);
      expect(count(r, /<text /g)).toBe(2 + 10 + 12 + 8);
      expect(r).not.toContain('<!--');
    }
  });

  it('the readout rows carry their keys and the numbers, and the aria-label says the same', () => {
    const h = render(4, 1);
    expect(['steps', 'samples', 'crit', 'lin', 'cross', 'sqrt'].map((k) => v(h, k))).toEqual(['2', '2', '1024', '1.88', '1152', '0.471']);
    expect(h).toContain('<p class="bnx__row-read" data-hl="steps">步数是最少步数的 <b data-v="steps">2</b>\u00a0倍</p>');
    expect(h).toContain('<p class="bnx__row-read" data-hl="samples">样本数是最少样本数的 <b data-v="samples">2</b>\u00a0倍</p>');
    expect(h).toContain('<p class="bnx__row-read" data-hl="crit">临界 batch：<b data-v="crit">1024</b>（这里取成等于噪声尺度），B 等于它时步数、样本数都是最少的 2\u00a0倍</p>');
    expect(h).toContain('<p class="bnx__row-read" data-hl="lin">线性规则（从 B = 64 起，学习率乘上 B/64）：最优步长的 <b data-v="lin">1.88</b>\u00a0倍；B 超过 <b data-v="cross">1152</b> 就过了 2\u00a0倍</p>');
    expect(h).toContain('<p class="bnx__row-read" data-hl="sqrt">平方根规则（学习率乘上 √(B/64)）：最优步长的 <b data-v="sqrt">0.471</b>\u00a0倍，B 等于噪声尺度时最低</p>');
    expect([...h.matchAll(/<p class="bnx__row-read" data-hl="(\w+)"/g)].map((m) => m[1])).toEqual(['steps', 'samples', 'crit', 'lin', 'sqrt']);
    expect(h).toContain('aria-label="batch 1024、噪声尺度 1024：步数是最少的 2 倍，样本数是最少的 2 倍；线性规则的学习率是最优步长的 1.88 倍，平方根规则是 0.471 倍"');
    expect(h).toContain('<div class="bnx" data-b="1024" data-n="1024">');
    const lo = render(0, 2);
    expect(['steps', 'samples', 'crit', 'lin', 'cross', 'sqrt'].map((k) => v(lo, k))).toEqual(['65', '1.015625', '4096', '1.00', '4224', '1.00']);
    expect(lo).toContain('<div class="bnx" data-b="64" data-n="4096">');
    const hi = render(8, 0);
    expect(['steps', 'samples', 'crit', 'lin', 'cross', 'sqrt'].map((k) => v(hi, k))).toEqual(['1.015625', '65', '256', '52.0', '384', '3.25']);
    expect(hi).toContain('aria-label="batch 16384、噪声尺度 256：步数是最少的 1.015625 倍，样本数是最少的 65 倍；线性规则的学习率是最优步长的 52.0 倍，平方根规则是 3.25 倍"');
    expect(v(render(5, 1), 'lin')).toBe('2.82');
  });

  it('the explorer starts at B = 1024 on a noise scale of 1024, with the two slider labels and the note', () => {
    const html = renderToStaticMarkup(<NoiseScaleExplorer />);
    expect(html).toContain('<figure class="viz-explorable" aria-label="batch 和噪声尺度：拖动 batch、切换噪声尺度，看步数、样本数和两条学习率规则怎样变">');
    expect(html).toContain(
      '<p class="bnx__note">示意：1812.06162 的模型。到同一个 loss，batch 为 B 时的步数是最少步数的 1 + 噪声尺度/B 倍，样本数是最少样本数的 1 + B/噪声尺度 倍；论文的临界 batch 是最少样本数除以最少步数，噪声尺度在训练中不变时它正好等于噪声尺度，这里就取成相等（真实训练里噪声尺度随 loss 下降而变大）。右边是 SGD 在二次近似下的一步：最优步长是 batch 无穷大时的 1/(1 + 噪声尺度/B)，两条规则都从 B = 64、学习率取那里的最优步长起放大 batch；学习率是最优步长的 c 倍时，这一步 loss 期望的下降是最优的 c(2 − c)，过了 2 倍就不降反升。Adam 的最优学习率随 batch 涨得更慢，平方根规则是给 Adam 的（2205.10287），这张图只画 SGD。</p>',
    );
    expect([...html.matchAll(/<span>([^<]*)<\/span>/g)].map((m) => m[1])).toEqual(['batch B', '噪声尺度']);
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((m) => m[1])).toEqual(['1024', '1024']);
    expect(html).toContain('<div class="bnx" data-b="1024" data-n="1024">');
    expect(html).not.toContain('<!--');
  });

  it('BN_PARAMS: the batch and noise-scale sliders, with every step’s format', () => {
    expect(BN_PARAMS.some((q) => 'step' in q)).toBe(false);
    expect(BN_PARAMS.map((q) => [q.key, q.label, q.min, q.max, q.initial])).toEqual([
      ['b', 'batch B', 0, 8, 4],
      ['n', '噪声尺度', 0, 2, 1],
    ]);
    expect(BN_BATCHES.map((_, i) => BN_PARAMS[0].format(i))).toEqual(['64', '128', '256', '512', '1024', '2048', '4096', '8192', '16384']);
    expect([0, 1, 2].map((i) => BN_PARAMS[1].format(i))).toEqual(['256', '1024', '4096']);
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/noise-scale.test.tsx`
Expected：失败，报找不到 `../../src/components/viz/NoiseScaleExplorer`（文件还不存在）。

- [ ] **Step 3: 步数、样本数、两条规则和几何**

新建 `src/lib/noise-scale.ts`：

```ts
/**
 * batch-size-noise-scale 的图（示意）：1812.06162 的步数–样本数权衡，和换 batch 时两条学习率规则离 SGD 的最优步长有多远。
 * 到同一个 loss，batch 为 B 时要走的步数 S、用的样本数 E 满足 (S/S_min − 1)(E/E_min − 1) = 1（式 2.11），B_crit = E_min/S_min（式 2.12）。
 * 噪声尺度在训练中不变时 B_crit 就等于噪声尺度 B_noise（附录 D.1 每步的代价 1 + B_noise/B），这里取成相等：
 * S/S_min = 1 + B_noise/B，E/E_min = 1 + B/B_noise，B = B_noise 时两个都是 2。
 * 学习率：SGD 在二次近似下的最优步长 ε_opt(B) = ε_max/(1 + B_noise/B)（式 2.6）。两条规则都从 B_0 = 64、学习率取 ε_opt(64) 起放大 batch：
 * 线性规则乘上 B/64，平方根规则乘上 √(B/64)。读数是规则给的学习率除以 ε_opt(B)：线性的是 (B + B_noise)/(64 + B_noise)，平方根的再乘上 √(64/B)。
 * batch 按样本数（序列数）算；九档 batch、三档噪声尺度都是 2 的幂，步数、样本数的倍数都是精确的二进制小数。
 */
export const BN_BATCHES: readonly number[] = [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384];
export const BN_NOISES: readonly number[] = [256, 1024, 4096];
/** 两条规则的起点：B_0 = 64 */
export const BN_REF = 64;
/** 两个滑块的初值（档的序号，0 起）：B = 1024（第 4 档），噪声尺度 1024（第 1 档），正好在临界点上 */
export const BN_INIT = { b: 4, n: 1 } as const;

function checkB(b: number) {
  if (!(Number.isFinite(b) && b > 0)) throw new Error(`a batch size must be a positive finite number, got ${b}`);
}
function checkNoise(bn: number) {
  if (!(Number.isFinite(bn) && bn > 0)) throw new Error(`the noise scale must be a positive finite number, got ${bn}`);
}

/** 步数是最少的几倍：S/S_min = 1 + B_noise/B */
export function bnSteps(b: number, bn: number): number {
  checkB(b);
  checkNoise(bn);
  return 1 + bn / b;
}
/** 样本数是最少的几倍：E/E_min = 1 + B/B_noise */
export function bnSamples(b: number, bn: number): number {
  checkB(b);
  checkNoise(bn);
  return 1 + b / bn;
}
/** SGD 的最优步长占 ε_max 的比例：ε_opt(B)/ε_max = 1/(1 + B_noise/B) */
export function bnOpt(b: number, bn: number): number {
  return 1 / bnSteps(b, bn);
}
/** 线性规则的学习率是最优步长的几倍：ε_opt(64)·(B/64) / ε_opt(B) = (B + B_noise)/(64 + B_noise) */
export function bnLin(b: number, bn: number): number {
  checkB(b);
  checkNoise(bn);
  return (b + bn) / (BN_REF + bn);
}
/** 平方根规则的学习率是最优步长的几倍：ε_opt(64)·√(B/64) / ε_opt(B) = √(64/B)·(B + B_noise)/(64 + B_noise) */
export function bnSqrt(b: number, bn: number): number {
  return Math.sqrt(BN_REF / b) * bnLin(b, bn);
}

/** 线性规则正好是最优步长 2 倍的 batch：(B + B_noise)/(64 + B_noise) = 2，即 B = B_noise + 2·64；B 再大，这一步 loss 的期望就不降反升 */
export function bnCross(bn: number): number {
  checkNoise(bn);
  return bn + 2 * BN_REF;
}

/** 倍数的读数：三位有效数字（toPrecision(3)）；图里最大的是 52，到 100 以上 toPrecision 会写成指数，所以只收 [0.1, 100) */
export function bnFmt(x: number): string {
  if (!(x >= 0.1 && x < 100)) throw new Error(`a ratio in [0.1, 100), got ${x}`);
  return x.toPrecision(3);
}

export interface BnReadouts {
  b: string;
  noise: string;
  steps: string;
  samples: string;
  crit: string;
  lin: string;
  cross: string;
  sqrt: string;
}
/** 读数：两个滑块的档写成数，步数、样本数的倍数照原样写（都是精确的二进制小数），临界 batch 取成噪声尺度，两条规则写三位有效数字，线性规则过 2 倍的 batch 是整数 */
export function bnReadouts(bi: number, ni: number): BnReadouts {
  const b = BN_BATCHES[bi];
  const bn = BN_NOISES[ni];
  if (b === undefined) throw new Error(`the batch switch is an integer in [0, 8], got ${bi}`);
  if (bn === undefined) throw new Error(`the noise switch is an integer in [0, 2], got ${ni}`);
  return { b: String(b), noise: String(bn), steps: String(bnSteps(b, bn)), samples: String(bnSamples(b, bn)), crit: String(bn), lin: bnFmt(bnLin(b, bn)), cross: String(bnCross(bn)), sqrt: bnFmt(bnSqrt(b, bn)) };
}

export type BnCurve = 'steps' | 'samples' | 'lin' | 'sqrt';
const CURVE: Record<BnCurve, (b: number, bn: number) => number> = { steps: bnSteps, samples: bnSamples, lin: bnLin, sqrt: bnSqrt };

export const BNX = {
  W: 400,
  H: 212,
  LX: 30,
  LW: 150,
  RX: 230,
  RW: 150,
  /** 横轴：log₂B 从 6 到 14（64 到 16384） */
  XMIN: 6,
  XMAX: 14,
  /** 左边纵轴的 log₂ 从 0 到 7（1 到 128），右边的从 −3 到 6（1/8 到 64） */
  LYMAX: 7,
  RYMIN: -3,
  RYMAX: 6,
  PY: 22,
  PH: 124,
  TICK_Y: 157,
  NAME_Y: 169,
  LEGEND_Y: 189,
  LEGEND_Y2: 205,
} as const;

const fix = (x: number) => Number(x.toFixed(2));
/** 左边：batch B 的横坐标（log₂） */
export function bnxL(b: number): number {
  if (!(b >= 64 && b <= 16384)) throw new Error(`a batch size in [64, 16384], got ${b}`);
  return fix(BNX.LX + ((Math.log2(b) - BNX.XMIN) * BNX.LW) / (BNX.XMAX - BNX.XMIN));
}
/** 右边：batch B 的横坐标（log₂） */
export function bnxR(b: number): number {
  if (!(b >= 64 && b <= 16384)) throw new Error(`a batch size in [64, 16384], got ${b}`);
  return fix(BNX.RX + ((Math.log2(b) - BNX.XMIN) * BNX.RW) / (BNX.XMAX - BNX.XMIN));
}
/** 左边：倍数（1 到 128，log₂）的纵坐标 */
export function bnxYL(v: number): number {
  if (!(v >= 1 && v <= 128)) throw new Error(`a ratio in [1, 128], got ${v}`);
  return fix(BNX.PY + ((BNX.LYMAX - Math.log2(v)) * BNX.PH) / BNX.LYMAX);
}
/** 右边：倍数（1/8 到 64，log₂）的纵坐标 */
export function bnxYR(v: number): number {
  if (!(v >= 0.125 && v <= 64)) throw new Error(`a ratio in [0.125, 64], got ${v}`);
  return fix(BNX.PY + ((BNX.RYMAX - Math.log2(v)) * BNX.PH) / (BNX.RYMAX - BNX.RYMIN));
}
/** 一条曲线：log₂B = 6, 6.05, …, 14（161 个点）处的值，返回 [B, 值] */
export function bnCurve(kind: BnCurve, bn: number): [number, number][] {
  const f = CURVE[kind];
  if (!f) throw new Error(`the curve is one of steps, samples, lin, sqrt, got ${kind}`);
  return Array.from({ length: 161 }, (_, i) => {
    const b = 2 ** (BNX.XMIN + i / 20);
    return [b, f(b, bn)];
  });
}
```

图是示意：临界 batch 取成和噪声尺度相等（1812.06162 附录 D.1，噪声尺度在训练中不变时正是这样），右边是 SGD 在二次近似下的一步（式 2.6）。九档 batch 和三档噪声尺度都是 2 的幂，步数、样本数的倍数是精确的二进制小数，照原样写；两条规则写三位有效数字，单元测试逐档核对过，没有挨着四舍五入中点的读数。Task 4 的 pytest 用 Python 孪生把 27 种设定的读数和本文件逐个对上。

- [ ] **Step 4: 组件**

新建 `src/components/viz/NoiseScaleExplorer.tsx`：

```tsx
import { BN_BATCHES, BN_INIT, BN_NOISES, BNX, bnCurve, bnLin, bnReadouts, bnSamples, bnSqrt, bnSteps, bnxL, bnxR, bnxYL, bnxYR, type BnCurve } from '../../lib/noise-scale';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

/** 横轴的第一个刻度（64）从框的左边往右写，不和纵轴最下面的「1」「1/8」压在一起 */
const X_TICKS: readonly number[] = [64, 256, 1024, 4096, 16384];
/** 左边纵轴标 1、2、4、16、64，网格线画在 2、4、16、64（2 是两条线在临界点相交的高度） */
const L_TICKS: readonly number[] = [1, 2, 4, 16, 64];
/** 右边纵轴标 1/8、1、2、8、64；1 是最优步长（实线），2 是它的两倍（虚线），网格线只画在 8 */
const R_TICKS: readonly (readonly [number, string])[] = [
  [0.125, '1/8'],
  [1, '1'],
  [2, '2'],
  [8, '8'],
  [64, '64'],
];
const LEFT: readonly BnCurve[] = ['steps', 'samples'];
const RIGHT: readonly BnCurve[] = ['lin', 'sqrt'];
const NAMES: Record<BnCurve, string> = { steps: '步数', samples: '样本数', lin: '线性规则', sqrt: '平方根规则' };
/** 图例：第一行讲左边（和两边都有的临界点、当前 B），第二行讲右边；每一对的左端 */
const KEY_X: Record<BnCurve | 'crit' | 'now' | 'opt' | 'twice', number> = { steps: 4, samples: 54, crit: 114, now: 194, lin: 4, sqrt: 74, opt: 154, twice: 224 };
const VAL: Record<BnCurve, (b: number, bn: number) => number> = { steps: bnSteps, samples: bnSamples, lin: bnLin, sqrt: bnSqrt };
const pts = (kind: BnCurve, bn: number) => {
  const left = LEFT.includes(kind);
  return bnCurve(kind, bn)
    .map(([b, v]) => (left ? `${bnxL(b)},${bnxYL(v)}` : `${bnxR(b)},${bnxYR(v)}`))
    .join(' ');
};

/**
 * 左边是到同一个 loss 时步数和样本数各是最少的几倍（1812.06162 的式 2.11，临界 batch 取成噪声尺度），右边是两条换 batch 的学习率规则给的学习率是 SGD 最优步长的几倍。
 * 联动 key：steps、samples、lin、sqrt 各是一条曲线和它上面当前 B 的点，crit 是左边两条线的交点（一个圈）和右边同一个 B 上的竖线；每个 key 还有一行读数。
 * 当前 B 的竖线、右边 1 倍和 2 倍的两条横线不在任何一组里。图例没有 key：每一对讲它那一组，点亮别的组时变淡；不在组里的三对点亮哪一组都变淡。
 * crit 最后画、只有左边的圈接指针：两条线的交点上指针落在 crit 上，右边的竖线不挡两条规则的曲线。
 */
export function NoiseScalePlot({ bi, ni }: { bi: number; ni: number }) {
  const rd = bnReadouts(bi, ni);
  const b = BN_BATCHES[bi];
  const bn = BN_NOISES[ni];
  const bottom = BNX.PY + BNX.PH;
  const dot = (kind: BnCurve) => {
    const v = VAL[kind](b, bn);
    return LEFT.includes(kind) ? <circle className={`bnx__dot bnx__dot--${kind}`} cx={bnxL(b)} cy={bnxYL(v)} r={2.5} /> : <circle className={`bnx__dot bnx__dot--${kind}`} cx={bnxR(b)} cy={bnxYR(v)} r={2.5} />;
  };
  return (
    <div className="bnx" data-b={b} data-n={bn}>
      <Board
        width={BNX.W}
        height={BNX.H}
        label={`batch ${b}、噪声尺度 ${bn}：步数是最少的 ${rd.steps} 倍，样本数是最少的 ${rd.samples} 倍；线性规则的学习率是最优步长的 ${rd.lin} 倍，平方根规则是 ${rd.sqrt} 倍`}
      >
        <text className="bnx__title" x={BNX.LX} y={BNX.PY - 6}>
          步数、样本数是最少的几倍
        </text>
        <text className="bnx__title" x={BNX.RX} y={BNX.PY - 6}>
          学习率是最优步长的几倍
        </text>
        <rect className="bnx__frame" x={BNX.LX} y={BNX.PY} width={BNX.LW} height={BNX.PH} />
        {L_TICKS.slice(1).map((t) => (
          <line key={`gl${t}`} className="bnx__grid" x1={BNX.LX} y1={bnxYL(t)} x2={BNX.LX + BNX.LW} y2={bnxYL(t)} />
        ))}
        <rect className="bnx__frame" x={BNX.RX} y={BNX.PY} width={BNX.RW} height={BNX.PH} />
        <line className="bnx__grid" x1={BNX.RX} y1={bnxYR(8)} x2={BNX.RX + BNX.RW} y2={bnxYR(8)} />
        <line className="bnx__opt" x1={BNX.RX} y1={bnxYR(1)} x2={BNX.RX + BNX.RW} y2={bnxYR(1)} />
        <line className="bnx__twice" x1={BNX.RX} y1={bnxYR(2)} x2={BNX.RX + BNX.RW} y2={bnxYR(2)} />
        {L_TICKS.map((t) => (
          <text key={`l${t}`} className="bnx__ytick" x={BNX.LX - 3} y={bnxYL(t) + 3} textAnchor="end">
            {`${t}`}
          </text>
        ))}
        {R_TICKS.map(([t, s]) => (
          <text key={`r${s}`} className="bnx__ytick" x={BNX.RX - 3} y={bnxYR(t) + 3} textAnchor="end">
            {s}
          </text>
        ))}
        {X_TICKS.map((t, i) => (
          <text key={`xl${t}`} className="bnx__tick" x={bnxL(t)} y={BNX.TICK_Y} textAnchor={i === 0 ? 'start' : 'middle'}>
            {`${t}`}
          </text>
        ))}
        {X_TICKS.map((t, i) => (
          <text key={`xr${t}`} className="bnx__tick" x={bnxR(t)} y={BNX.TICK_Y} textAnchor={i === 0 ? 'start' : 'middle'}>
            {`${t}`}
          </text>
        ))}
        <text className="bnx__tick" x={BNX.LX + BNX.LW / 2} y={BNX.NAME_Y} textAnchor="middle">
          batch B（对数刻度）
        </text>
        <text className="bnx__tick" x={BNX.RX + BNX.RW / 2} y={BNX.NAME_Y} textAnchor="middle">
          batch B（对数刻度）
        </text>
        <line className="bnx__now" x1={bnxL(b)} y1={BNX.PY} x2={bnxL(b)} y2={bottom} />
        <line className="bnx__now" x1={bnxR(b)} y1={BNX.PY} x2={bnxR(b)} y2={bottom} />
        {[...LEFT, ...RIGHT].map((k) => (
          <g key={k} className={`bnx__set bnx__set--${k}`} data-hl={k}>
            <polyline className="bnx__hitline" points={pts(k, bn)} />
            <polyline className={`bnx__curve bnx__curve--${k}`} points={pts(k, bn)} />
            {dot(k)}
          </g>
        ))}
        <g className="bnx__set bnx__set--crit" data-hl="crit">
          <line className="bnx__critline" x1={bnxR(bn)} y1={BNX.PY} x2={bnxR(bn)} y2={bottom} />
          <circle className="bnx__hitring" cx={bnxL(bn)} cy={bnxYL(2)} r={7} />
          <circle className="bnx__ring" cx={bnxL(bn)} cy={bnxYL(2)} r={4} />
        </g>
        <g className="bnx__key">
          {LEFT.map((k) => (
            <g key={k} className={`bnx__pair bnx__pair--${k}`}>
              <line className={`bnx__swatch bnx__curve bnx__curve--${k}`} x1={KEY_X[k]} y1={BNX.LEGEND_Y - 3} x2={KEY_X[k] + 12} y2={BNX.LEGEND_Y - 3} />
              <text className="bnx__name" x={KEY_X[k] + 16} y={BNX.LEGEND_Y}>
                {NAMES[k]}
              </text>
            </g>
          ))}
          <g className="bnx__pair bnx__pair--crit">
            <circle className="bnx__swatch bnx__ring" cx={KEY_X.crit + 6} cy={BNX.LEGEND_Y - 3} r={3} />
            <text className="bnx__name" x={KEY_X.crit + 16} y={BNX.LEGEND_Y}>
              临界 batch
            </text>
          </g>
          <g className="bnx__pair bnx__pair--now">
            <line className="bnx__swatch bnx__now" x1={KEY_X.now + 6} y1={BNX.LEGEND_Y - 7} x2={KEY_X.now + 6} y2={BNX.LEGEND_Y + 1} />
            <text className="bnx__name" x={KEY_X.now + 16} y={BNX.LEGEND_Y}>
              当前 B
            </text>
          </g>
          {RIGHT.map((k) => (
            <g key={k} className={`bnx__pair bnx__pair--${k}`}>
              <line className={`bnx__swatch bnx__curve bnx__curve--${k}`} x1={KEY_X[k]} y1={BNX.LEGEND_Y2 - 3} x2={KEY_X[k] + 12} y2={BNX.LEGEND_Y2 - 3} />
              <text className="bnx__name" x={KEY_X[k] + 16} y={BNX.LEGEND_Y2}>
                {NAMES[k]}
              </text>
            </g>
          ))}
          <g className="bnx__pair bnx__pair--opt">
            <line className="bnx__swatch bnx__opt" x1={KEY_X.opt} y1={BNX.LEGEND_Y2 - 3} x2={KEY_X.opt + 12} y2={BNX.LEGEND_Y2 - 3} />
            <text className="bnx__name" x={KEY_X.opt + 16} y={BNX.LEGEND_Y2}>
              最优步长
            </text>
          </g>
          <g className="bnx__pair bnx__pair--twice">
            <line className="bnx__swatch bnx__twice" x1={KEY_X.twice} y1={BNX.LEGEND_Y2 - 3} x2={KEY_X.twice + 12} y2={BNX.LEGEND_Y2 - 3} />
            <text className="bnx__name" x={KEY_X.twice + 16} y={BNX.LEGEND_Y2}>
              2 倍：loss 的期望不再下降
            </text>
          </g>
        </g>
      </Board>
      <div className="bnx__read">
        <p className="bnx__row-read" data-hl="steps">
          {'步数是最少步数的 '}
          <b data-v="steps">{rd.steps}</b>
          {'\u00a0倍'}
        </p>
        <p className="bnx__row-read" data-hl="samples">
          {'样本数是最少样本数的 '}
          <b data-v="samples">{rd.samples}</b>
          {'\u00a0倍'}
        </p>
        <p className="bnx__row-read" data-hl="crit">
          {'临界 batch：'}
          <b data-v="crit">{rd.crit}</b>
          {'（这里取成等于噪声尺度），B 等于它时步数、样本数都是最少的 2\u00a0倍'}
        </p>
        <p className="bnx__row-read" data-hl="lin">
          {'线性规则（从 B = 64 起，学习率乘上 B/64）：最优步长的 '}
          <b data-v="lin">{rd.lin}</b>
          {'\u00a0倍；B 超过 '}
          <b data-v="cross">{rd.cross}</b>
          {' 就过了 2\u00a0倍'}
        </p>
        <p className="bnx__row-read" data-hl="sqrt">
          {'平方根规则（学习率乘上 √(B/64)）：最优步长的 '}
          <b data-v="sqrt">{rd.sqrt}</b>
          {'\u00a0倍，B 等于噪声尺度时最低'}
        </p>
      </div>
    </div>
  );
}

/** 两个滑块：batch B 和噪声尺度，都按档的序号；导出给单元测试核对 */
export const BN_PARAMS = [
  { key: 'b', label: 'batch B', min: 0, max: BN_BATCHES.length - 1, initial: BN_INIT.b, format: (v: number) => String(BN_BATCHES[v]) },
  { key: 'n', label: '噪声尺度', min: 0, max: BN_NOISES.length - 1, initial: BN_INIT.n, format: (v: number) => String(BN_NOISES[v]) },
];

export default function NoiseScaleExplorer() {
  return (
    <Explorable label="batch 和噪声尺度：拖动 batch、切换噪声尺度，看步数、样本数和两条学习率规则怎样变" params={BN_PARAMS}>
      {({ b, n }) => (
        <>
          <NoiseScalePlot bi={b} ni={n} />
          <p className="bnx__note">
            示意：1812.06162 的模型。到同一个 loss，batch 为 B 时的步数是最少步数的 1 + 噪声尺度/B 倍，样本数是最少样本数的 1 + B/噪声尺度 倍；论文的临界 batch 是最少样本数除以最少步数，噪声尺度在训练中不变时它正好等于噪声尺度，这里就取成相等（真实训练里噪声尺度随 loss 下降而变大）。右边是 SGD 在二次近似下的一步：最优步长是 batch 无穷大时的 1/(1 + 噪声尺度/B)，两条规则都从 B = 64、学习率取那里的最优步长起放大 batch；学习率是最优步长的 c 倍时，这一步 loss 期望的下降是最优的 c(2 − c)，过了 2 倍就不降反升。Adam 的最优学习率随 batch 涨得更慢，平方根规则是给 Adam 的（2205.10287），这张图只画 SGD。
          </p>
        </>
      )}
    </Explorable>
  );
}
```

四条线都细，各垫一条 12px 的透明粗线接指针；`crit` 最后画，只有左边交点上半径 7 的透明圆接指针，右边的竖线不接，免得挡住两条规则的线。图例分两行，按对变淡：四条线和 `crit` 的一对只在它那一组点亮时不变淡；当前 $B$、1 倍、2 倍三对不在任何一组里，点亮哪一组都变淡。

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/noise-scale.test.tsx`
Expected：`Tests  14 passed (14)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾（Task 1 的 `lsx__` 一节后面）追加（前面空一行）：

```css
/* ---------- NoiseScaleExplorer（batch-size-noise-scale 的 Explorable；数据和几何在 src/lib/noise-scale.ts） ---------- */
/* 左边步数主色、样本数紫，右边线性规则绿、平方根规则紫色虚线；曲线都细，各垫一条透明的粗线接指针，点、刻度、参考线自己不接 */
/* 临界点是一个圈（垫一个透明的大圆接指针）和右边同一个 B 上的竖线；当前 B 的竖线、1 倍和 2 倍两条横线不在组里，都是灰的 */
/* 图例没有 key：每一对讲它那一组，点亮别的组时变淡；「当前 B」「最优步长」「2 倍」不在任何一组里，点亮哪一组都变淡 */
.viz-svg .bnx__name, .viz-svg .bnx__title { font-family: var(--font-sans); font-size: 10px; fill: var(--text); }
.viz-svg .bnx__ytick, .viz-svg .bnx__tick { font-size: 9px; fill: var(--text-2); }
.viz-svg .bnx__name, .viz-svg .bnx__title, .viz-svg .bnx__ytick, .viz-svg .bnx__tick { pointer-events: none; }
.bnx__frame { fill: none; stroke: var(--border); stroke-width: 1; }
.bnx__grid { stroke: var(--border); stroke-width: 1; }
.bnx__opt { stroke: var(--text-2); stroke-width: 1; }
.bnx__twice { stroke: var(--text-2); stroke-width: 1; stroke-dasharray: 4 3; }
.bnx__now { stroke: var(--text-2); stroke-width: 1; stroke-dasharray: 1 2; }
.bnx__critline { stroke: var(--text); stroke-width: 1; stroke-dasharray: 2 2; }
.bnx__ring { fill: none; stroke: var(--text); stroke-width: 1.25; }
.bnx__curve { fill: none; stroke-width: 1.5; stroke-linejoin: round; }
.bnx__curve--steps { stroke: var(--accent); }
.bnx__curve--samples { stroke: var(--viz-latent); }
.bnx__curve--lin { stroke: var(--ok); }
.bnx__curve--sqrt { stroke: var(--viz-latent); stroke-dasharray: 4 3; }
.bnx__dot { stroke: var(--surface); stroke-width: 1; }
.bnx__dot--steps { fill: var(--accent); }
.bnx__dot--samples, .bnx__dot--sqrt { fill: var(--viz-latent); }
.bnx__dot--lin { fill: var(--ok); }
.viz-svg .bnx__frame, .viz-svg .bnx__grid, .viz-svg .bnx__opt, .viz-svg .bnx__twice, .viz-svg .bnx__now, .viz-svg .bnx__critline, .viz-svg .bnx__ring, .viz-svg .bnx__curve, .viz-svg .bnx__dot, .viz-svg .bnx__swatch { pointer-events: none; }
.viz-svg .bnx__hitline, .viz-svg [data-hl-on] .bnx__hitline { fill: none; stroke: transparent; stroke-width: 12px; stroke-linecap: round; pointer-events: stroke; }
.viz-svg .bnx__hitring, .viz-svg [data-hl-on] .bnx__hitring { fill: transparent; stroke: none; pointer-events: all; }
.viz-svg [data-hl-on] .bnx__curve, .viz-svg [data-hl-on] .bnx__ring, .viz-svg [data-hl-on] .bnx__critline { stroke: var(--link-hl); stroke-width: 2.5px; }
.viz-svg [data-hl-on] .bnx__dot { fill: var(--link-hl); stroke: var(--text); stroke-width: 1px; }
.bnx__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.bnx__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.bnx__read b { color: var(--accent); white-space: nowrap; }
.bnx__row-read[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
html[data-hl-active] .viz-svg .bnx__pair--now, html[data-hl-active] .viz-svg .bnx__pair--opt, html[data-hl-active] .viz-svg .bnx__pair--twice { opacity: 0.25; }
html[data-hl-active]:not(:has(.bnx__set--steps[data-hl-on])) .viz-svg .bnx__pair--steps { opacity: 0.25; }
html[data-hl-active]:not(:has(.bnx__set--samples[data-hl-on])) .viz-svg .bnx__pair--samples { opacity: 0.25; }
html[data-hl-active]:not(:has(.bnx__set--crit[data-hl-on])) .viz-svg .bnx__pair--crit { opacity: 0.25; }
html[data-hl-active]:not(:has(.bnx__set--lin[data-hl-on])) .viz-svg .bnx__pair--lin { opacity: 0.25; }
html[data-hl-active]:not(:has(.bnx__set--sqrt[data-hl-on])) .viz-svg .bnx__pair--sqrt { opacity: 0.25; }
.bnx__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

颜色：步数 `--accent`，样本数 `--viz-latent`，线性规则 `--ok`，平方根规则 `--viz-latent` 的虚线，圈和竖线 `--text`，当前 $B$、1 倍、2 倍 `--text-2`；都不用 `--warn`，所以点亮时的 `--link-hl`（就是 `--warn`）和每一种平时的颜色都不一样。点亮的线 2.5px，点亮的点填 `--link-hl`、描边 `--text`。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/noise-scale.test.tsx`，看到失败后恢复（先 `cp <文件> .superpowers/sdd/14c-logs/bak/<文件名>.bak`，看完 `cp` 回来，再 `cmp` 确认一样）。第 1 到 19 条改 `src/lib/noise-scale.ts`，第 20 到 38 条改 `src/components/viz/NoiseScaleExplorer.tsx`：

`src/lib/noise-scale.ts`：

1. `  return 1 + bn / b;\n}\n/** 样本数` 改成 `  return 1 + b / bn;\n}\n/** 样本数`（步数换成样本数的式子）：`6 failed`
2. `  return 1 + b / bn;\n}` 改成 `  return 1 + bn / b;\n}`（样本数换成步数的式子）：`5 failed`
3. `return (b + bn) / (BN_REF + bn);` 改成 `return (b + bn) / (2 * BN_REF + bn);`（线性规则的分母）：`5 failed`
4. `return Math.sqrt(BN_REF / b) * bnLin(b, bn);` 改成 `return Math.sqrt(b / BN_REF) * bnLin(b, bn);`（平方根规则倒过来）：`9 failed`
5. `return Math.sqrt(BN_REF / b) * bnLin(b, bn);` 改成 `return bnLin(b, bn);`（平方根规则等于线性规则）：`5 failed`
6. `return bn + 2 * BN_REF;` 改成 `return bn + BN_REF;`（过 2 倍的 batch）：`4 failed`
7. `crit: String(bn),` 改成 `crit: String(2 * bn),`（临界 batch 的读数乘 2）：`2 failed`
8. `return x.toPrecision(3);` 改成 `return x.toPrecision(2);`（两位有效数字）：`3 failed`
9. `x >= 0.1 && x < 100` 改成 `x >= 0.1 && x <= 100`（格式的上界）：`1 failed`
10. `Number.isFinite(b) && b > 0` 改成 `Number.isFinite(b) && b >= 0`（batch 的守卫收 0）：`1 failed`
11. `lin: bnFmt(bnLin(b, bn))` 改成 `lin: bnFmt(bnSqrt(b, bn))`（两条规则的读数换了）：`2 failed`
12. `((BNX.LYMAX - Math.log2(v)) * BNX.PH) / BNX.LYMAX` 改成 `((BNX.LYMAX + 1 - Math.log2(v)) * BNX.PH) / BNX.LYMAX`（左边纵坐标）：`3 failed`
13. `((BNX.RYMAX - Math.log2(v)) * BNX.PH) / (BNX.RYMAX - BNX.RYMIN)` 改成 `((BNX.RYMAX - Math.log2(v)) * BNX.PH) / (BNX.RYMAX - BNX.RYMIN + 1)`（右边纵坐标）：`3 failed`
14. `{ length: 161 }` 改成 `{ length: 160 }`（曲线少一个点）：`2 failed`
15. `BNX.XMIN + i / 20` 改成 `BNX.XMIN + i / 21`（曲线的步长）：`2 failed`
16. `{ b: 4, n: 1 }` 改成 `{ b: 3, n: 1 }`（滑块的初值）：`3 failed`
17. `the noise switch is an integer in [0, 2]` 改成 `the noise switch is an integer in [0, 3]`（守卫的错误信息）：`1 failed`
18. `if (!(b >= 64 && b <= 16384)) throw new Error(`a batch size in [64, 16384], got ${b}`);\n  return fix(BNX.LX` 改成 `if (!(b >= 32 && b <= 16384)) throw new Error(`a batch size in [64, 16384], got ${b}`);\n  return fix(BNX.LX`（左边横坐标的守卫）：`1 failed`
19. `  LEGEND_Y2: 205,` 改成 `  LEGEND_Y2: 203,`（第二行图例）：`2 failed`
`src/components/viz/NoiseScaleExplorer.tsx`：

20. `steps: '步数', samples: '样本数'` 改成 `steps: '样本数', samples: '步数'`（图例的名字换了）：`1 failed`
21. `<p className="bnx__row-read" data-hl="samples">` 改成 `<p className="bnx__row-read" data-hl="steps">`（读数行的 key）：`2 failed`
22. `<polyline className={`bnx__curve bnx__curve--${k}`} points={pts(k, bn)} />` 改成 `<polyline className="bnx__curve" points={pts(k, bn)} />`（曲线没有颜色的类）：`1 failed`
23. `{'\u00a0倍'}\n        </p>\n        <p className="bnx__row-read" data-hl="samples">` 改成 `{' 倍'}\n        </p>\n        <p className="bnx__row-read" data-hl="samples">`（步数那行没有不换行的空格）：`1 failed`
24. `label: 'batch B'` 改成 `label: 'batch'`（滑块的名字）：`2 failed`
25. `[...LEFT, ...RIGHT].map((k) =>` 改成 `[...RIGHT, ...LEFT].map((k) =>`（画的顺序）：`2 failed`
26. `<line className="bnx__critline" x1={bnxR(bn)}` 改成 `<line className="bnx__critline" x1={bnxR(b)}`（右边的竖线跟着 B）：`1 failed`
27. `cy={bnxYL(2)} r={7}` 改成 `cy={bnxYL(2)} r={4}`（接指针的圆变小）：`1 failed`
28. `now: 194,` 改成 `now: 190,`（图例的位置）：`1 failed`
29. `c(2 − c)，过了 2 倍` 改成 `c(1 − c)，过了 2 倍`（说明里的式子）：`1 failed`
30. `平方根规则是 ${rd.sqrt} 倍` 改成 `平方根规则 ${rd.sqrt} 倍`（读屏的说明）：`1 failed`
31. `key={`xl${t}`} className="bnx__tick" x={bnxL(t)} y={BNX.TICK_Y} textAnchor={i === 0 ? 'start' : 'middle'}` 改成 `key={`xl${t}`} className="bnx__tick" x={bnxL(t)} y={BNX.TICK_Y} textAnchor="middle"`（第一个刻度居中）：`1 failed`
32. `[0.125, '1/8'],` 改成 `[0.125, '0.125'],`（刻度的字）：`1 failed`
33. `{L_TICKS.slice(1).map((t) => (` 改成 `{L_TICKS.map((t) => (`（网格线多一条）：`1 failed`
34. `<line className="bnx__twice" x1={BNX.RX} y1={bnxYR(2)} x2={BNX.RX + BNX.RW} y2={bnxYR(2)} />` 改成 `<line className="bnx__twice" x1={BNX.RX} y1={bnxYR(4)} x2={BNX.RX + BNX.RW} y2={bnxYR(4)} />`（2 倍的线画在 4）：`1 failed`
35. `initial: BN_INIT.n,` 改成 `initial: 0,`（噪声尺度的初值）：`2 failed`
36. `format: (v: number) => String(BN_BATCHES[v])` 改成 `format: (v: number) => String(v)`（batch 滑块显示序号）：`2 failed`
37. `<circle className={`bnx__dot bnx__dot--${kind}`} cx={bnxL(b)} cy={bnxYL(v)} r={2.5} />` 改成 `<circle className={`bnx__dot bnx__dot--${kind}`} cx={bnxL(b)} cy={bnxYL(v)} r={3} />`（点的大小）：`1 failed`
38. `            <text className="bnx__name" x={KEY_X.twice + 16} y={BNX.LEGEND_Y2}>` 改成 `            <text className="bnx__name" x={KEY_X.twice + 16} y={BNX.LEGEND_Y}>`（图例的行）：`1 failed`

lib 的几条是 brief 点名的几种错（步数和样本数的式子对调、线性规则的分母、平方根规则倒过来或等于线性规则、过 2 倍的 batch、临界 batch 的读数多乘 2），读数的写法（有效数字、格式的范围）和守卫（去掉一处检查或改了错误信息，测试在两侧都钉了值），两条规则的读数对调，两边的纵坐标、曲线的点数和步长，滑块的初值；组件的几条是两行图例的位置和名字、读数行的 key、颜色的类、不换行的空格、滑块的名字、初值和写法（显示序号）、画的次序、竖线跟着 $B$ 走、接指针的圆、说明和读屏说明里的字、刻度和网格、2 倍的线的位置、点的大小。

- [ ] **Step 8: README**

`README.md`，组件清单里 `AbsPosExplorer` 那一条的前面（14b 之前写的；Task 1 在它前面加了 `LrScheduleExplorer`），加本任务的图：

原文：

```yaml
  - `AbsPosExplorer`（absolute-position 的 Explorable，
```

改成：

```yaml
  - `NoiseScaleExplorer`（batch-size-noise-scale 的 Explorable，`client:visible`）：示意，1812.06162 的模型，临界 batch 取成和噪声尺度相等（噪声尺度在训练中不变时正是这样）。左边是到同一个 loss 时步数和样本数各是最少的几倍，S/S_min = 1 + B_noise/B、E/E_min = 1 + B/B_noise（对数轴，1 到 128），两条线在 (B_noise, 2) 相交，那里画一个圈；右边是两条换 batch 的规则从 B = 64、学习率取那里的 SGD 最优步长起放大 batch 时，学习率是最优步长 ε_opt(B) = ε_max/(1 + B_noise/B) 的几倍（对数轴，1/8 到 64）：线性规则 (B + B_noise)/(64 + B_noise)，平方根规则再乘 √(64/B)；实线是 1 倍，虚线是 2 倍（这一步 loss 的期望不再下降），竖线在噪声尺度上。两边的点线是当前的 B，每条线上的点是它在当前 B 的值。两个滑块是「batch B」（64 到 16384 的九档，初值 1024）和「噪声尺度」（256、1024、4096，初值 1024）。五行读数：步数、样本数各是最少的几倍（精确的二进制小数），临界 batch，线性规则的倍数和它过 2 倍的 batch（B_noise + 128），平方根规则的倍数（两条规则都是三位有效数字，没有读数挨着四舍五入的中点）。数据和几何在 `src/lib/noise-scale.ts`（`bnSteps`、`bnSamples`、`bnOpt`、`bnLin`、`bnSqrt`、`bnCross`、`bnFmt`、`bnReadouts`、`bnCurve`），滑块的参数导出成 `BN_PARAMS` 给单元测试核对。联动 key：`steps`、`samples`、`lin`、`sqrt`（各是一条线和它上面的点、一行读数）、`crit`（左边的圈、右边的竖线和第三行读数）。
  - `AbsPosExplorer`（absolute-position 的 Explorable，
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  149 passed (149)`、`Tests  1489 passed (1489)`（多了 `noise-scale.test.tsx` 的 14 个）；pytest `1314 passed`（和 Task 2 以后一样）；`135 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（没有这个 venv 就跳过）
Expected：`1314 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1834 passed`、`12 skipped`（和 Task 2 以后一样，本任务没有页面）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -c "bnx__" src/styles/viz.css`
Expected：`35`（新加的一节里写了 `bnx__` 的行；开始前是 0）。

- [ ] **Step 10: 图的源文件里的措辞和缩写**

Run: `command grep -n "缩小\|少了*[ 0-9.]*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少\|乘以\|单作者\|省了*[ 0-9.]*倍\|慢了*[ 0-9.]*倍" src/lib/noise-scale.ts src/components/viz/NoiseScaleExplorer.tsx tests/unit/noise-scale.test.tsx`
Expected：没有输出。（「少」「省」「慢」后面只查紧跟着数和「倍」的写法：图里的「最少的 2 倍」是「最少步数的两倍」，不是要查的「少 N 倍」。）

Run: `python3 -I .superpowers/sdd/14c-logs/scripts/figabbr.py src/components/viz/NoiseScaleExplorer.tsx src/lib/noise-scale.ts`
Expected：`NoiseScaleExplorer.tsx []` 和 `noise-scale.ts []`（图里没有全大写的词；`SGD`、`Adam` 只在说明里，`SGD` 已经登记）。

Run: `python3 .superpowers/sdd/10c-logs/colons.py src/lib/noise-scale.ts src/components/viz/NoiseScaleExplorer.tsx tests/unit/noise-scale.test.tsx`
Expected：没有输出（没有一句话里有两个全角冒号）。

- [ ] **Step 11: 提交**

```bash
git add src/lib/noise-scale.ts src/components/viz/NoiseScaleExplorer.tsx tests/unit/noise-scale.test.tsx src/styles/viz.css README.md
git commit -m "feat: NoiseScaleExplorer, batch-size-noise-scale's Explorable (a sketch of 1812.06162's model with the critical batch taken equal to the noise scale, exact when the noise scale stays constant, appendix D.1): on the left the steps and examples to the same loss as multiples of their minimums, S/S_min = 1 + B_noise/B and E/E_min = 1 + B/B_noise (log scale, 1 to 128), crossing at (B_noise, 2) where a ring marks the critical batch; on the right two batch-scaling rules started at B = 64 with SGD's optimal step there (eq. 2.6, eps_opt = eps_max/(1 + B_noise/B)), each learning rate as a multiple of eps_opt(B) (log scale, 1/8 to 64): the linear rule (B + B_noise)/(64 + B_noise), crossing 2 (no expected decrease) at exactly B_noise + 128, and the square-root rule, times sqrt(64/B), lowest at B_noise and symmetric about it on the log axis, with solid 1x and dashed 2x lines and a vertical line at the noise scale; sliders for B (nine powers of 2 from 64 to 16384, starting at 1024) and the noise scale (256, 1024, 4096, starting at 1024); five readout rows (steps and examples as exact binary fractions, the critical batch, the linear rule with its 2x batch, the square-root rule, three significant digits, none near a rounding midpoint, 1.88 and 0.471 at the default, 52.0 and 3.25 at 16384 and 256), a no-break space before each unit; data and geometry in src/lib/noise-scale.ts with guards on both sides, BN_PARAMS exported, the keys steps, samples, crit, lin and sqrt (crit drawn last with only its ring taking the pointer), a unit test pinning every readout at all 27 settings, the closed forms, the curves, the ring and line, the frames, ticks, titles and grid, the groups and their drawing order, the two legend rows and the readout rows (38 mutations killed), the bnx__ CSS section and README's figure list (Vitest 149 files / 1489, pytest 1314, 135 pages)"
```

---

### Task 4: batch-size-noise-scale 知识点（Explorable 在 Task 3），优化器模块的第八页；lr-schedules、adamw-weight-decay 指过来

**推荐模型：** standard（解法、测试、页面、spec 照抄；lr-schedules 两处、adamw-weight-decay 两处、两个已有 spec 三处、README 两处各按原文替换）

**Files:**
- Create: `solutions/optimization/noise_scale.py`、`solutions/optimization/test_noise_scale.py`、`src/content/topics/optimization/batch-size-noise-scale.mdx`、`tests/e2e/batch-size-noise-scale.spec.ts`
- Modify: `src/content/topics/optimization/lr-schedules.mdx`（`related`、「直觉」最后一段的末尾）、`src/content/topics/optimization/adamw-weight-decay.mdx`（`related`、讲指数移动平均的那道题「时间尺度。」一条的末尾）、`tests/e2e/lr-schedules.spec.ts`（`related` 的断言，去掉首页卡片的断言）、`tests/e2e/adamw-weight-decay.spec.ts`（`related` 的断言）、`README.md`（联动 key、解法清单）

**Interfaces:**
- Consumes：Task 3 的 `NoiseScaleExplorer`（默认导出，`client:visible`；滑块名「batch B」「噪声尺度」；联动 key `steps`、`samples`、`crit`、`lin`、`sqrt`；类名和读数的 `b[data-v]` 见 Task 3 的 Produces）和 `src/lib/noise-scale.ts` 的 `BN_BATCHES`、`BN_NOISES`、`BN_REF`、守卫的错误信息，`tests/unit/noise-scale.test.tsx` 的 `TABLE`（本任务的 `figure_steps`、`figure_samples`、`figure_lin`、`figure_sqrt`、`figure_cross`、`figure_fmt`、`figure_readouts` 和它们逐个对上，pytest 读这两个文件）；Task 2 的 lr-schedules 页面和它的 spec（`related` 和「直觉」最后一句是 Task 2 写的，首页卡片的断言在 Task 2 的 spec 里）；adamw-weight-decay 的 `related`（Task 2 改过）、「时间尺度。」一条和它的 spec；14a、14b 的解法里的 `_num`、`_js`（本任务的文件里照着各写一份，不 import）。
- Produces：
  - `solutions/optimization/noise_scale.py`（NumPy，必做）：region 里的 `noise_scale_two_batches(g_small, g_big, b_small, b_big)`（返回 $\lvert G\rvert^2$ 和 $\operatorname{tr}\Sigma$ 的无偏估计 `(g2, tr)`）、`ema_noise_scale(g2s, trs, beta)`（两个估计各做指数移动平均再取比值，返回每一步的比值）、`b_simple(per_example_grads)`、`steps_examples(b, b_noise)`（返回 `(steps, examples)`，各是最少的几倍）、`scale_lr(lr, b_old, b_new, rule)`（`rule` 是 `'linear'` 或 `'sqrt'`）、`beta2_for_batch(beta2, b_old, b_new)`；region 外的 `_num`、`_js`、`_int`、守卫 `_check_pos`、`_check_two`、`_check_ema`，`b_noise(g, sigma, h)`（式 2.8）、`sgd_progress(c)`（$c(2 - c)$），图的常数 `FIG_BATCHES`、`FIG_NOISES`、`FIG_REF` 和图的孪生。代码里挂的 key：`steps`、`samples`（`steps_examples` 的两行）、`lin`、`sqrt`（`scale_lr` 的两个 return），`crit` 不挂。
  - 页面 `optimization/batch-size-noise-scale`：标题「Batch 大小与梯度噪声尺度：临界 batch 与换 batch 的规则」，`order: 8`，6 道题 `bsz-noise`（概念）、`bsz-calc`（计算）、`bsz-grow`（概念）、`bsz-compare`（对比）、`bsz-change`（开放）、`bsz-twobatch`（手撕）；`related: [lr-schedules, adamw-weight-decay]`（Task 5 再加 hyperparameter-transfer）。
  - lr-schedules 的 `related` 在 adamw-weight-decay 和 sgd-momentum-adam 之间加本页（共 3 个，Task 5 再加 hyperparameter-transfer），「直觉」最后一段接一句指向本页；adamw-weight-decay 的 `related` 末尾加本页（共 5 个，Task 5 再加 hyperparameter-transfer），「时间尺度。」一条接一句指向本页。首页卡片的数从 lr-schedules 的 spec 移到本页的 spec。README 的联动 key 清单在 lr-schedules 的 key 后面多了本页的一段，解法清单在 `optimization/schedules.py` 那一条后面多了 `optimization/noise_scale.py` 一条。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/optimization/test_noise_scale.py`：

```python
"""noise_scale.py 的测试：两种 batch 的估计在精确的期望上正好解出 |G|² 和 tr Σ，在一个三个样本的总体上逐个枚举所有 batch 时期望正好无偏，
固定种子的模拟（已知 G、Σ 的高斯梯度，线性回归上 8 张卡的数据并行）里均值落在标准误差以内，指数移动平均的比值收敛到 B_simple；
二次的逐样本 loss 上枚举出的期望 loss 就是式 (2.5)，最优步长是式 (2.6)，H ∝ I 时 B_noise 就是 B_simple；步数–样本数的权衡、两条规则、β₂ 的半衰期；
守卫的两侧；图的孪生和 src/lib/noise-scale.ts、tests/unit/noise-scale.test.tsx 的读数逐个对上，守卫和错误信息一样；计算题里的数。"""
import itertools
import math
import os
import re

import numpy as np
import pytest

from noise_scale import (
    FIG_BATCHES,
    FIG_NOISES,
    FIG_REF,
    _js,
    b_noise,
    b_simple,
    beta2_for_batch,
    ema_noise_scale,
    figure_cross,
    figure_fmt,
    figure_lin,
    figure_readouts,
    figure_samples,
    figure_sqrt,
    figure_steps,
    noise_scale_two_batches,
    scale_lr,
    sgd_progress,
    steps_examples,
)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# 三个样本的总体（每个是一个二维的逐样本梯度），按有放回的抽样组 batch：G 是均值，Σ 是除以 3 的总体协方差
POP = np.array([[3.0, 1.0], [1.0, -2.0], [-1.0, 4.0]])
G = POP.mean(axis=0)
SIGMA = (POP - G).T @ (POP - G) / len(POP)


def _expected_norm2(b):
    """有放回地抽 b 个样本时平均梯度的范数平方的期望：|G|² + tr Σ / b（附录 A.1 的式 (A.1)）"""
    return float(G @ G) + float(np.trace(SIGMA)) / b


def test_the_population_has_the_g_and_sigma_the_tests_use():
    # G = (1, 1)，|G|² = 2；三个样本离 G 的距离平方是 4、9、13，Σ 的迹是 26/3，B_simple = 13/3
    assert G.tolist() == [1.0, 1.0]
    assert float(np.trace(SIGMA)) == pytest.approx(26 / 3, rel=0, abs=1e-15)
    assert np.trace(SIGMA) / (G @ G) == pytest.approx(13 / 3, rel=0, abs=1e-15)


@pytest.mark.parametrize('b_small,b_big', [(1, 2), (1, 8), (4, 32), (16, 512), (3, 5)])
def test_exact_expectations_give_back_g2_and_trace_exactly(b_small, b_big):
    # 把两个范数平方的期望当成「测到的」值（长度 1 的向量，平方以后差 1 ulp）：式 (A.2) 正好解出 |G|² = 2 和 tr Σ = 26/3
    g2, tr = noise_scale_two_batches([math.sqrt(_expected_norm2(b_small))], [math.sqrt(_expected_norm2(b_big))], b_small, b_big)
    # 舍入只有开方再平方和几次加减：容差 10⁻¹²，实测最多差 1.2 × 10⁻¹⁴（tr Σ 的分母 1/b_small − 1/b_big 放大了舍入）
    np.testing.assert_allclose(g2, 2, rtol=0, atol=1e-12)
    np.testing.assert_allclose(tr, 26 / 3, rtol=0, atol=1e-12)


@pytest.mark.parametrize('b_small,k', [(1, 2), (1, 3), (2, 2)])
def test_unbiased_by_enumerating_every_batch(b_small, k):
    # 数据并行：k 张卡各抽 b_small 个，大的 batch 是全部 k·b_small 个的平均，小的是第一张卡的；枚举全部 3^(k·b_small) 种抽法，每种的概率一样
    b_big = k * b_small
    g2s, trs = [], []
    for idx in itertools.product(range(len(POP)), repeat=b_big):
        batch = POP[list(idx)]
        g2, tr = noise_scale_two_batches(batch[:b_small].mean(axis=0), batch.mean(axis=0), b_small, b_big)
        g2s.append(g2)
        trs.append(tr)
    # 期望正好是 |G|² = 2 和 tr Σ = 26/3：最多 81 个数的平均，容差 10⁻¹²，实测差 0
    np.testing.assert_allclose(np.mean(g2s), 2, rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.mean(trs), 26 / 3, rtol=0, atol=1e-12)
    # 单次的 |G|² 估计可以是负的（最小是 −15），单次的比值没有意义；先各自平均、再取比值才是 B_simple = 13/3
    assert min(g2s) < -8
    assert np.mean(trs) / np.mean(g2s) == pytest.approx(13 / 3, rel=0, abs=1e-12)


def test_unbiased_in_a_seeded_gaussian_simulation_and_the_ema_ratio():
    # 已知 G、Σ 的高斯逐样本梯度：d = 50，G 的每一维是 0.1（|G|² = 0.5），Σ 是对角的、迹是 50（B_simple = 100）
    rng = np.random.default_rng(0)
    d, b_small, k, n = 50, 8, 8, 20000
    g = np.full(d, 0.1)
    sd = np.sqrt(np.linspace(0.5, 1.5, d))
    assert float(g @ g) == pytest.approx(0.5, rel=0, abs=1e-15)
    assert float(np.sum(sd**2)) == pytest.approx(50, rel=0, abs=1e-12)
    g2s, trs = np.empty(n), np.empty(n)
    for i in range(n):
        x = g + sd * rng.standard_normal((k * b_small, d))
        g2s[i], trs[i] = noise_scale_two_batches(x[:b_small].mean(axis=0), x.mean(axis=0), b_small, k * b_small)
    # 无偏：两万次的平均离真值不到 4 个标准误差（标准误差按这两万次的标准差算，|G|² 是 0.0022、tr Σ 是 0.089），实测差 0.0025 和 0.12
    se_g, se_t = g2s.std() / math.sqrt(n), trs.std() / math.sqrt(n)
    assert 0.0018 < se_g < 0.0026 and 0.075 < se_t < 0.1
    np.testing.assert_allclose(g2s.mean(), 0.5, rtol=0, atol=4 * 0.0022)
    np.testing.assert_allclose(trs.mean(), 50, rtol=0, atol=4 * 0.089)
    # 单次的 |G|² 估计有约 5% 是负的：噪声尺度 100 比小的 batch（8）大得多，一对 batch 测不准
    assert 0.03 < np.mean(g2s < 0) < 0.07
    # 两个指数移动平均（β = 0.999）的比值收敛到 100：最后一步容差 10，实测是 101.4；两万次平均的比值是 99.3；单次的比值不能直接平均
    r = ema_noise_scale(g2s, trs, 0.999)
    np.testing.assert_allclose(r[-1], 100, rtol=0, atol=10)
    np.testing.assert_allclose(np.mean(trs) / np.mean(g2s), 100, rtol=0, atol=10)


def test_a_linear_regression_on_eight_devices():
    # 逐样本的 loss 是 (xᵀθ − y)²/2，梯度是 (xᵀθ − y)x；数据集是固定种子的 4096 个样本，在固定的 θ 上 G、Σ 按这个总体精确算出
    rng = np.random.default_rng(1)
    N, d = 4096, 20
    X = rng.standard_normal((N, d))
    y = X @ rng.standard_normal(d) + 0.5 * rng.standard_normal(N)
    theta = np.zeros(d)
    per = (X @ theta - y)[:, None] * X
    g = per.mean(axis=0)
    tr = float(np.sum((per - g) ** 2)) / N
    truth = tr / float(g @ g)
    # 八张卡各 16 个样本（有放回），小的 batch 是一张卡上的 16 个，大的是 128 个；三千步
    n, b_small, k = 3000, 16, 8
    g2s, trs = np.empty(n), np.empty(n)
    for i in range(n):
        idx = rng.integers(0, N, size=b_small * k)
        local = per[idx].reshape(k, b_small, d).mean(axis=1)
        g2s[i], trs[i] = noise_scale_two_batches(local[0], local.mean(axis=0), b_small, b_small * k)
    # 这个 θ 上 |G|² 约 28.1、tr Σ 约 589，B_simple 约 20.9
    assert 28 < float(g @ g) < 28.3 and 588 < tr < 589 and 20.8 < truth < 21
    # 平均离真值不到 4 个标准误差（|G|² 的标准误差是 0.16、tr Σ 是 12.0），实测差 0.12 和 19.3；
    # 比值的标准误差按两者的相对误差合起来约 0.44，容差取 4 倍，实测是 21.51、差 0.59
    np.testing.assert_allclose(g2s.mean(), float(g @ g), rtol=0, atol=4 * 0.16)
    np.testing.assert_allclose(trs.mean(), tr, rtol=0, atol=4 * 12.0)
    np.testing.assert_allclose(trs.mean() / g2s.mean(), truth, rtol=0, atol=4 * 0.44)
    # 逐样本的梯度在手时 b_simple 直接算（除以 n − 1），在整个数据集上和总体的值只差 N/(N − 1)；10⁻¹²，实测差 3.6 × 10⁻¹⁵
    np.testing.assert_allclose(b_simple(per), truth * N / (N - 1), rtol=0, atol=1e-12)


def test_b_simple_against_numpy_cov_and_bessel():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((37, 6)) + np.arange(6)
    m = X.mean(axis=0)
    # 和 np.cov 的迹（ddof = 1）除以均值的范数平方一样；10⁻¹²，实测差 0
    np.testing.assert_allclose(b_simple(X), np.trace(np.cov(X.T, ddof=1)) / (m @ m), rtol=0, atol=1e-12)
    # 三个样本的样本协方差除以 n − 1 = 2：B_simple 是总体的 13/3 的 3/2 倍
    np.testing.assert_allclose(b_simple(POP), 13 / 3 * 3 / 2, rtol=0, atol=1e-14)
    # 附录 A.1 的脚注 11：b_small = 1、b_big = n 时 tr Σ 的估计是 (|x_i|² − |x̄|²)/(1 − 1/n)，对 i 平均就是除以 n − 1 的样本方差（Bessel 修正）
    trs = [noise_scale_two_batches(POP[i], G, 1, 3)[1] for i in range(len(POP))]
    np.testing.assert_allclose(trs, [12, 4.5, 22.5], rtol=0, atol=1e-13)
    np.testing.assert_allclose(np.mean(trs), np.trace(np.cov(POP.T, ddof=1)), rtol=0, atol=1e-13)
    assert np.trace(np.cov(POP.T, ddof=1)) == pytest.approx(13, rel=0, abs=1e-13)


def _quadratic_expected_loss(H, A, theta, eps, b):
    """逐样本的 loss 是 θᵀHθ/2 − a_xᵀθ（H 对每个样本都一样，a_x 是 A 的一行）：枚举全部有放回的 b 个样本，返回 E[L(θ − ε G_est)]"""
    L = lambda t: 0.5 * t @ H @ t - A.mean(axis=0) @ t
    tot = 0.0
    for idx in itertools.product(range(len(A)), repeat=b):
        g_est = H @ theta - A[list(idx)].mean(axis=0)
        tot += L(theta - eps * g_est)
    return tot / len(A) ** b, L(theta)


def test_equations_2_5_and_2_6_on_an_exact_quadratic():
    H = np.array([[2.0, 0.5], [0.5, 1.0]])
    A = np.array([[1.0, 0.0], [0.0, 2.0], [-1.0, 1.0]])
    theta = np.array([1.0, -1.0])
    g = H @ theta - A.mean(axis=0)
    Sig = (A - A.mean(axis=0)).T @ (A - A.mean(axis=0)) / len(A)
    for b in (1, 2, 3):
        # 枚举的期望 loss 就是式 (2.5)：L − ε|G|² + ε²(GᵀHG + tr(HΣ)/B)/2；最多 27 项，10⁻¹²，实测最多差 3.9 × 10⁻¹⁶（下降之比差 8.9 × 10⁻¹⁶）
        for eps in (0.05, 0.2, 0.7):
            got, L0 = _quadratic_expected_loss(H, A, theta, eps, b)
            want = L0 - eps * (g @ g) + 0.5 * eps**2 * (g @ H @ g + np.trace(H @ Sig) / b)
            np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)
        # 最优步长是 ε_max/(1 + B_noise/B)（式 (2.6)），取它的 c 倍时下降是最优的 c(2 − c)：c = 2 时不降，c = 3 时升
        e_max = (g @ g) / (g @ H @ g)
        bn = b_noise(g, Sig, H)
        e_opt = e_max / (1 + bn / b)
        best = L0 - _quadratic_expected_loss(H, A, theta, e_opt, b)[0]
        np.testing.assert_allclose(best, 0.5 * (g @ g) ** 2 / (g @ H @ g) / (1 + bn / b), rtol=0, atol=1e-12)
        for c in (0.5, 0.8, 1.6, 2.0, 3.0):
            drop = L0 - _quadratic_expected_loss(H, A, theta, c * e_opt, b)[0]
            np.testing.assert_allclose(drop / best, sgd_progress(c), rtol=0, atol=1e-12)
        for de in (-1e-3, 1e-3):
            assert _quadratic_expected_loss(H, A, theta, e_opt + de, b)[0] > _quadratic_expected_loss(H, A, theta, e_opt, b)[0]
    assert [sgd_progress(c) for c in (0, 0.5, 1, 1.6, 2, 3)] == [0, 0.75, 1, pytest.approx(0.64, abs=1e-15), 0, -3]


def test_b_noise_reduces_to_b_simple_when_h_is_a_multiple_of_the_identity():
    rng = np.random.default_rng(3)
    g = rng.standard_normal(5)
    M = rng.standard_normal((5, 5))
    Sig = M @ M.T
    bs = np.trace(Sig) / (g @ g)
    for c in (0.1, 1.0, 7.0):
        np.testing.assert_allclose(b_noise(g, Sig, c * np.eye(5)), bs, rtol=0, atol=1e-12)
    # H 不是单位阵的倍数时两者不同：这里的 H 给的 B_noise 是 3.42，B_simple 是 2.40
    H = np.diag([10.0, 1.0, 1.0, 1.0, 0.1])
    assert round(b_noise(g, Sig, H), 2) == 3.42 and round(bs, 2) == 2.40
    for bad in (np.zeros(5), np.ones(4)):
        with pytest.raises(ValueError, match=r'^needs a non-zero G, a square Σ and H of the same size, and GᵀHG > 0$'):
            b_noise(bad, Sig, np.eye(5))
    with pytest.raises(ValueError, match=r'^needs a non-zero G, a square Σ and H of the same size, and GᵀHG > 0$'):
        b_noise(g, Sig, -np.eye(5))


def test_steps_and_examples_from_equation_2_11():
    for bn in (256, 1024, 1e6, 3.5):
        for b in (1, 64, 1000, 1e6, 4e6, 0.5):
            s, e = steps_examples(b, bn)
            assert s == 1 + bn / b and e == 1 + b / bn
            # 1 + 10⁻⁶ 左右再减 1 丢掉六七位：容差 10⁻⁹，实测最多差 1.4 × 10⁻¹⁰
            assert (s - 1) * (e - 1) == pytest.approx(1, rel=0, abs=1e-9)
            # E = B·S，E_min = B_noise·S_min，所以 B_crit = E_min/S_min 就是噪声尺度
            assert e == pytest.approx(b / bn * s, rel=0, abs=1e-9)
        # B = 临界 batch 时两个都是 2（论文 §2.3：两倍的数据、两倍的步数）
        assert steps_examples(bn, bn) == (2, 2)
    # 计算题：噪声尺度 10⁶ token，S_min = 10⁴ 步，E_min = 10¹⁰ token
    rows = [steps_examples(b, 1e6) for b in (2.5e5, 1e6, 4e6)]
    assert rows == [(5, 1.25), (2, 2), (1.25, 5)]
    assert [s * 1e4 for s, _ in rows] == [5e4, 2e4, 1.25e4]
    assert [e * 1e10 for _, e in rows] == [1.25e10, 2e10, 5e10]


def test_the_two_rules_and_the_calc_answer():
    # 1706.02677：参考学习率 0.1·B/256，B = 8192 时是 3.2；平方根规则是 0.1·√32
    assert scale_lr(0.1, 256, 8192, 'linear') == pytest.approx(3.2, rel=0, abs=1e-15)
    assert scale_lr(0.1, 256, 8192, 'sqrt') == pytest.approx(0.1 * math.sqrt(32), rel=0, abs=1e-15)
    assert scale_lr(1, 1, 1024, 'sqrt') == 32
    assert scale_lr(1, 1, 1024, 'linear') == 1024
    assert scale_lr(3e-4, 512, 64, 'linear') == pytest.approx(3.75e-5, rel=0, abs=1e-18)
    # 计算题：从 B = 2.5 × 10⁵ 的最优步长出发，SGD 的最优步长占 ε_max 的 0.2、0.5、0.8
    opt = [1 / steps_examples(b, 1e6)[0] for b in (2.5e5, 1e6, 4e6)]
    assert opt == [0.2, 0.5, 0.8]
    lin = [scale_lr(opt[0], 2.5e5, b, 'linear') / o for b, o in zip((1e6, 4e6), opt[1:])]
    sq = [scale_lr(opt[0], 2.5e5, b, 'sqrt') / o for b, o in zip((1e6, 4e6), opt[1:])]
    assert lin == [pytest.approx(1.6, abs=1e-15), pytest.approx(4, abs=1e-15)]
    assert sq == [pytest.approx(0.8, abs=1e-15), pytest.approx(1, abs=1e-15)]
    assert [round(sgd_progress(c), 12) for c in lin + sq] == [0.64, -8, 0.96, 1]


def test_beta2_keeps_the_half_life_in_examples():
    # 2507.07101 v4：GPT-3 的 B = 512、β₂ = 0.95，到 B = 1 是 0.9999，到 64 是 0.99361
    assert round(beta2_for_batch(0.95, 512, 1), 5) == 0.9999
    assert round(beta2_for_batch(0.95, 512, 64), 5) == 0.99361
    assert beta2_for_batch(0.95, 512, 512) == 0.95
    # 半衰期按样本数算：B·ln(1/2)/ln β₂ 不变
    for b_new in (1, 64, 4096):
        t_old = 512 * math.log(0.5) / math.log(0.95)
        t_new = b_new * math.log(0.5) / math.log(beta2_for_batch(0.95, 512, b_new))
        assert t_new == pytest.approx(t_old, rel=1e-12)
    # 2205.10287 的 1 − κ(1 − β₂) 和它一阶相同：κ = 1/8 时 0.99375 对 0.99361；κ ≥ 20 时 1 − κ(1 − 0.95) 不再是正的，β₂^κ 一直在 (0, 1) 里
    assert 1 - (1 - 0.95) / 8 == 0.99375
    assert 1 - 20 * (1 - 0.95) < 1e-15
    assert 0 < beta2_for_batch(0.95, 512, 512 * 20) < 1


def test_ema_noise_scale_is_the_ratio_of_two_averages():
    g2s = np.array([2.0, -1.0, 3.0, 0.5])
    trs = np.array([10.0, 30.0, 5.0, 20.0])
    r = ema_noise_scale(g2s, trs, 0.5)
    # 手算：|G|² 的平均 1、0、1.5、1，tr Σ 的平均 5、17.5、11.25、15.625；第二步 |G|² 的平均是 0，比值记成 ∞
    assert r[0] == 5 and r[1] == math.inf and r[2] == 7.5 and r[3] == 15.625
    # |G|² 的平均是负的时也记成 ∞（不是负的比值）：β = 0.5 时第一步的平均是 −0.5，第二步 1.75、tr Σ 的是 3.75
    assert ema_noise_scale([-1.0, 4.0], [5.0, 5.0], 0.5).tolist() == [math.inf, 3.75 / 1.75]
    # 偏差修正在比值里约掉：除以 1 − βᵗ 以后比值不变；β = 0 时就是每一步自己的比值
    assert ema_noise_scale([4.0], [8.0], 0.9)[0] == pytest.approx(2, rel=0, abs=1e-15)
    assert ema_noise_scale(g2s[[0, 2, 3]], trs[[0, 2, 3]], 0).tolist() == [5, 5 / 3, 40]
    assert ema_noise_scale(np.full(50, 0.25), np.full(50, 4.0), 0.99).tolist() == pytest.approx([16] * 50, rel=0, abs=1e-12)


def test_guards_on_both_sides():
    for bad in (0, -1, float('nan'), float('inf'), True, np.True_):
        with pytest.raises(ValueError, match=rf'^the batch size must be a positive finite number, got {re.escape(_js(bad))}$'):
            steps_examples(bad, 1024)
        with pytest.raises(ValueError, match=rf'^the noise scale must be a positive finite number, got {re.escape(_js(bad))}$'):
            steps_examples(1024, bad)
        with pytest.raises(ValueError, match=rf'^the learning rate must be a positive finite number, got {re.escape(_js(bad))}$'):
            scale_lr(bad, 1, 2, 'linear')
        with pytest.raises(ValueError, match=rf'^the old batch size must be a positive finite number, got {re.escape(_js(bad))}$'):
            scale_lr(0.1, bad, 2, 'sqrt')
        with pytest.raises(ValueError, match=rf'^the new batch size must be a positive finite number, got {re.escape(_js(bad))}$'):
            beta2_for_batch(0.95, 2, bad)
    for bad in (0, 1, -0.1, float('nan'), True, np.True_):
        with pytest.raises(ValueError, match=rf'^beta2 must be in \(0, 1\), got {re.escape(_js(bad))}$'):
            beta2_for_batch(bad, 1, 2)
    with pytest.raises(ValueError, match=r"^the rule is 'linear' or 'sqrt', got 'square-root'$"):
        scale_lr(0.1, 1, 2, 'square-root')
    for bs, bb in ((2, 2), (0, 4), (4, 2), (1.5, 4), (1, float('inf')), (True, 4), (1, np.True_)):
        with pytest.raises(ValueError, match=rf'^needs integer batch sizes 1 ≤ b_small < b_big, got b_small = {re.escape(_js(bs))}, b_big = {re.escape(_js(bb))}$'):
            noise_scale_two_batches([1.0], [1.0], bs, bb)
    for gs, gb in (([1.0], [1.0, 2.0]), ([], []), ([np.nan], [1.0]), ([1.0], [np.inf])):
        with pytest.raises(ValueError, match=r'^the two gradients must be non-empty arrays of finite numbers with the same shape$'):
            noise_scale_two_batches(gs, gb, 1, 2)
    for X in ([[1.0, 2.0]], [1.0, 2.0], np.zeros((3, 0)), [[1.0], [np.nan]]):
        with pytest.raises(ValueError, match=r'^per_example_grads must be a 2-D array of finite numbers with at least two rows$'):
            b_simple(X)
    with pytest.raises(ValueError, match=r'^the mean gradient is zero, so B_simple is infinite$'):
        b_simple([[1.0, -2.0], [-1.0, 2.0]])
    for bad in (1, -0.01, float('nan'), True, np.True_):
        with pytest.raises(ValueError, match=rf'^beta must be in \[0, 1\), got {re.escape(_js(bad))}$'):
            ema_noise_scale([1.0], [1.0], bad)
    for a, b in (([1.0], [1.0, 2.0]), ([], []), ([[1.0]], [[1.0]]), ([np.nan], [1.0])):
        with pytest.raises(ValueError, match=r'^g2s and trs must be non-empty 1-D arrays of finite numbers with the same length$'):
            ema_noise_scale(a, b, 0.5)
    for bad in (-0.1, float('nan'), float('inf'), True):
        with pytest.raises(ValueError, match=rf'^c must be a non-negative finite number, got {re.escape(_js(bad))}$'):
            sgd_progress(bad)
    # 边上能过：b_small = 1，β = 0，c = 0，β₂ 很接近 0 或 1
    assert noise_scale_two_batches([1.0], [1.0], 1, 2) == (1.0, 0.0)
    assert sgd_progress(0) == 0
    assert 0 < beta2_for_batch(1e-9, 1, 2) < beta2_for_batch(0.999999, 1, 2) < 1


def test_the_inputs_are_not_changed():
    gs, gb = np.array([1.0, 2.0]), np.array([0.5, 1.0])
    X = POP.copy()
    noise_scale_two_batches(gs, gb, 1, 4)
    b_simple(X)
    assert gs.tolist() == [1.0, 2.0] and gb.tolist() == [0.5, 1.0] and np.array_equal(X, POP)


# tests/unit/noise-scale.test.tsx 的 TABLE：每一档噪声尺度一行，九档 batch 的步数/样本数/线性规则/平方根规则
TABLE = [
    '5/1.25/1.00/1.00 3/1.5/1.20/0.849 2/2/1.60/0.800 1.5/3/2.40/0.849 1.25/5/4.00/1.00 1.125/9/7.20/1.27 1.0625/17/13.6/1.70 1.03125/33/26.4/2.33 1.015625/65/52.0/3.25',
    '17/1.0625/1.00/1.00 9/1.125/1.06/0.749 5/1.25/1.18/0.588 3/1.5/1.41/0.499 2/2/1.88/0.471 1.5/3/2.82/0.499 1.25/5/4.71/0.588 1.125/9/8.47/0.749 1.0625/17/16.0/1.00',
    '65/1.015625/1.00/1.00 33/1.03125/1.02/0.718 17/1.0625/1.05/0.523 9/1.125/1.11/0.392 5/1.25/1.23/0.308 3/1.5/1.48/0.261 2/2/1.97/0.246 1.5/3/2.95/0.261 1.25/5/4.92/0.308',
]


def _read(rel):
    with open(os.path.join(ROOT, rel), encoding='utf-8') as f:
        return f.read()


def test_figure_settings_and_table_match_the_typescript():
    ts = _read('src/lib/noise-scale.ts')
    nums = lambda name: [int(x) for x in re.search(rf'export const {name}: readonly number\[\] = \[([^\]]*)\]', ts).group(1).split(',')]
    assert tuple(nums('BN_BATCHES')) == FIG_BATCHES
    assert tuple(nums('BN_NOISES')) == FIG_NOISES
    assert int(re.search(r'export const BN_REF = (\d+);', ts).group(1)) == FIG_REF
    unit = _read('tests/unit/noise-scale.test.tsx')
    block = re.search(r'const TABLE = \[\n(.*?)\n\];', unit, re.S).group(1)
    assert re.findall(r"'([^']*)'", block) == TABLE
    # 守卫的错误信息：Python 的每一条都原样出现在 TypeScript 里（${…} 换成 Python 的 {…}）
    for msg in (
        'a batch size must be a positive finite number, got ',
        'the noise scale must be a positive finite number, got ',
        'a ratio in [0.1, 100), got ',
        'the batch switch is an integer in [0, 8], got ',
        'the noise switch is an integer in [0, 2], got ',
    ):
        assert msg in ts


def test_figure_twins_match_the_typescript_readouts_with_the_same_guards():
    for ni, row in enumerate(TABLE):
        got = ' '.join('/'.join(figure_readouts(bi, ni)[k] for k in ('steps', 'samples', 'lin', 'sqrt')) for bi in range(9))
        assert got == row
    assert figure_readouts(4, 1) == {'b': '1024', 'noise': '1024', 'steps': '2', 'samples': '2', 'crit': '1024', 'lin': '1.88', 'cross': '1152', 'sqrt': '0.471'}
    assert [figure_readouts(8, ni)['cross'] for ni in range(3)] == ['384', '1152', '4224']
    # 孪生和解法一致：步数、样本数就是 steps_examples；线性规则在 B_noise + 128 时正好 2 倍；平方根规则在 B_noise 最低
    for bn in FIG_NOISES:
        for b in FIG_BATCHES:
            assert (figure_steps(b, bn), figure_samples(b, bn)) == steps_examples(b, bn)
            assert figure_lin(b, bn) == pytest.approx(scale_lr(1, 64, b, 'linear') * (1 + bn / b) / (1 + bn / 64), rel=1e-15)
            assert figure_sqrt(b, bn) == pytest.approx(scale_lr(1, 64, b, 'sqrt') * (1 + bn / b) / (1 + bn / 64), rel=1e-15)
            assert figure_sqrt(b, bn) >= figure_sqrt(bn, bn)
        assert figure_lin(figure_cross(bn), bn) == 2
    assert figure_sqrt(1024, 1024) == 8 / 17 and figure_lin(1024, 1024) == 32 / 17
    # 对比题：默认设定下线性规则一步的下降只剩最优的 64/289（约 22%），平方根规则还有 208/289（约 72%）
    assert sgd_progress(32 / 17) == pytest.approx(64 / 289, rel=0, abs=1e-15) and round(64 / 289, 2) == 0.22
    assert sgd_progress(8 / 17) == pytest.approx(208 / 289, rel=0, abs=1e-15) and round(208 / 289, 2) == 0.72
    # 三位有效数字和 toPrecision(3) 一样：末尾的 0 留着，正好在中点时取大的，进位到 10 的幂时少一位小数
    assert [figure_fmt(x) for x in (1, 1.6, 52, 8 / 17, 0.1, 99.94, 0.12345, 1.125, 0.9996, 9.996, 99.96)] == ['1.00', '1.60', '52.0', '0.471', '0.100', '99.9', '0.123', '1.13', '1.00', '10.0', '100']
    for bad in (0, -1, float('nan'), float('inf'), True, np.True_):
        for f in (figure_steps, figure_samples, figure_lin, figure_sqrt):
            with pytest.raises(ValueError, match=rf'^a batch size must be a positive finite number, got {re.escape(_js(bad))}$'):
                f(bad, 1024)
            with pytest.raises(ValueError, match=rf'^the noise scale must be a positive finite number, got {re.escape(_js(bad))}$'):
                f(1024, bad)
        with pytest.raises(ValueError, match=rf'^the noise scale must be a positive finite number, got {re.escape(_js(bad))}$'):
            figure_cross(bad)
    for bad in (0.0999, 100, -1, float('nan'), float('inf'), True, np.True_):
        with pytest.raises(ValueError, match=rf'^a ratio in \[0.1, 100\), got {re.escape(_js(bad))}$'):
            figure_fmt(bad)
    for bad in (-1, 9, 0.5, float('nan'), True, np.True_):
        with pytest.raises(ValueError, match=rf'^the batch switch is an integer in \[0, 8\], got {re.escape(_js(bad))}$'):
            figure_readouts(bad, 1)
    for bad in (-1, 3, 0.5, float('nan'), True, np.True_):
        with pytest.raises(ValueError, match=rf'^the noise switch is an integer in \[0, 2\], got {re.escape(_js(bad))}$'):
            figure_readouts(4, bad)
    assert _js(1.015625) == '1.015625' and _js(65.0) == '65' and _js(4224) == '4224'
```

- [ ] **Step 2: 跑 pytest，确认失败**

Run: `npm run test:py -- solutions/optimization/test_noise_scale.py`
Expected：收集时报 `ModuleNotFoundError: No module named 'noise_scale'`（`1 error`）。

- [ ] **Step 3: 解法**

新建 `solutions/optimization/noise_scale.py`：

```python
"""batch 和噪声尺度（batch-size-noise-scale 的解法）：用两种 batch 的平均梯度估计梯度噪声尺度（1812.06162 v1 附录 A.1 的式 (A.2)），
逐样本梯度上的 B_simple，步数–样本数的权衡（式 (2.11)，临界 batch 取成噪声尺度），换 batch 时的线性规则、平方根规则，
和 2507.07101 v4 式 (2) 按样本数固定半衰期的 β₂，NumPy。

noise_scale_two_batches 只要两种 batch 上的平均梯度：数据并行时小的是一张卡上的、大的是所有卡平均以后的，几乎不用多算。
它返回的 |G|² 和 tr Σ 的估计各自无偏，比值不是（正的 x、y 有 E[x/y] ≥ E[x]/E[y]），论文的做法是两个量各做一个指数移动平均、再取比值，
见 ema_noise_scale。figure_* 是图的孪生，和 src/lib/noise-scale.ts 的读数逐个对上，守卫和错误信息一样。
"""
import decimal
import math
import numbers

import numpy as np


def _num(x):
    """和 TypeScript 的 number 对应：int、float 和 NumPy 的数都算，bool 不算"""
    return isinstance(x, numbers.Real) and not isinstance(x, (bool, np.bool_))


def _js(x):
    """标量按 TypeScript 的 String(x) 打印（NaN、Infinity、2 而不是 2.0），错误信息和 src/lib/noise-scale.ts 的一样"""
    if not _num(x):
        return repr(x)
    x = float(x)
    if math.isnan(x):
        return 'NaN'
    if math.isinf(x):
        return 'Infinity' if x > 0 else '-Infinity'
    # repr 给出最短的能还原的数字，和 JavaScript 的一样；小数点和指数照 ECMAScript 的 Number::toString 放
    t = decimal.Decimal(repr(abs(x))).normalize().as_tuple()
    d = ''.join(map(str, t.digits))
    k, n = len(d), len(d) + t.exponent
    if k <= n <= 21:
        out = d + '0' * (n - k)
    elif 0 < n <= 21:
        out = f'{d[:n]}.{d[n:]}'
    elif -6 < n <= 0:
        out = '0.' + '0' * -n + d
    else:
        out = d[0] + (f'.{d[1:]}' if k > 1 else '') + f'e{"+" if n > 0 else "-"}{abs(n - 1)}'
    return ('-' if x < 0 else '') + out


def _int(x):
    return _num(x) and math.isfinite(x) and x == int(x)


def _check_pos(name, x):
    if not (_num(x) and math.isfinite(x) and x > 0):
        raise ValueError(f'{name} must be a positive finite number, got {_js(x)}')


def _check_two(g_small, g_big, b_small, b_big):
    if g_small.shape != g_big.shape or g_small.size == 0 or not (np.all(np.isfinite(g_small)) and np.all(np.isfinite(g_big))):
        raise ValueError('the two gradients must be non-empty arrays of finite numbers with the same shape')
    if not (_int(b_small) and _int(b_big) and 1 <= b_small < b_big):
        raise ValueError(f'needs integer batch sizes 1 ≤ b_small < b_big, got b_small = {_js(b_small)}, b_big = {_js(b_big)}')


def _check_rows(X):
    if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] == 0 or not np.all(np.isfinite(X)):
        raise ValueError('per_example_grads must be a 2-D array of finite numbers with at least two rows')


# @region:main
def noise_scale_two_batches(g_small, g_big, b_small, b_big):
    # @step:1 两种 batch 的平均梯度各算一次范数的平方；E|G_B|² = |G|² + tr Σ / B，两个方程、两个未知数
    g_small = np.asarray(g_small, dtype=np.float64)
    g_big = np.asarray(g_big, dtype=np.float64)
    _check_two(g_small, g_big, b_small, b_big)
    n_small = float(np.sum(g_small**2))
    n_big = float(np.sum(g_big**2))
    # @step:2 解出来就是附录 A.1 的式 (A.2)，两个估计各自无偏
    # ⚠️ 只有一对 batch 时 g2 可以是负的；比值 tr / g2 也不是无偏的，要先各自平均很多步
    g2 = (b_big * n_big - b_small * n_small) / (b_big - b_small)
    tr = (n_small - n_big) / (1 / b_small - 1 / b_big)
    return g2, tr


def ema_noise_scale(g2s, trs, beta):
    # @step:3 论文的做法是 |G|² 和 tr Σ 的估计各做一个指数移动平均，再取比值
    g2s = np.asarray(g2s, dtype=np.float64)
    trs = np.asarray(trs, dtype=np.float64)
    _check_ema(g2s, trs, beta)
    m_g, m_t, out = 0.0, 0.0, []
    for g2, tr in zip(g2s, trs):
        m_g = beta * m_g + (1 - beta) * g2
        m_t = beta * m_t + (1 - beta) * tr
        # 💡 两个平均用同一个 β，偏差修正的 1 − βᵗ 在比值里约掉了，不用修正
        out.append(m_t / m_g if m_g > 0 else math.inf)  # |G|² 的平均还不是正的
    return np.array(out)


def b_simple(per_example_grads):
    # @step:4 手里有逐样本的梯度时直接算，均值是 G，按行的样本协方差（除以 n − 1）的迹是 tr Σ
    X = np.asarray(per_example_grads, dtype=np.float64)
    _check_rows(X)
    g = X.mean(axis=0)
    tr = float(np.sum((X - g) ** 2)) / (X.shape[0] - 1)
    g2 = float(g @ g)
    if g2 == 0:
        raise ValueError('the mean gradient is zero, so B_simple is infinite')
    return tr / g2


def steps_examples(b, b_noise):
    # @step:5 式 (2.11)，临界 batch 取成噪声尺度，到同一个 loss 时步数、样本数各是最少的几倍
    _check_pos('the batch size', b)
    _check_pos('the noise scale', b_noise)
    steps = 1 + b_noise / b  # @hl:steps
    examples = 1 + b / b_noise  # @hl:samples
    return steps, examples


def scale_lr(lr, b_old, b_new, rule):
    # @step:6 换 batch 时线性规则乘 B_new/B_old（SGD，1706.02677），平方根规则乘 √(B_new/B_old)（Adam，2205.10287）
    _check_pos('the learning rate', lr)
    _check_pos('the old batch size', b_old)
    _check_pos('the new batch size', b_new)
    if rule == 'linear':
        return lr * b_new / b_old  # @hl:lin
    if rule == 'sqrt':
        return lr * math.sqrt(b_new / b_old)  # @hl:sqrt
    raise ValueError(f"the rule is 'linear' or 'sqrt', got {rule!r}")


def beta2_for_batch(beta2, b_old, b_new):
    # @step:7 β₂ 按样本数固定半衰期，batch 变成 κ 倍时一步看到 κ 倍的样本，衰减也乘 κ 次（2507.07101 v4 式 (2)）
    if not (_num(beta2) and 0 < beta2 < 1):
        raise ValueError(f'beta2 must be in (0, 1), got {_js(beta2)}')
    _check_pos('the old batch size', b_old)
    _check_pos('the new batch size', b_new)
    return beta2 ** (b_new / b_old)
# @endregion


def _check_ema(g2s, trs, beta):
    if g2s.ndim != 1 or g2s.shape != trs.shape or g2s.size == 0 or not (np.all(np.isfinite(g2s)) and np.all(np.isfinite(trs))):
        raise ValueError('g2s and trs must be non-empty 1-D arrays of finite numbers with the same length')
    if not (_num(beta) and 0 <= beta < 1):
        raise ValueError(f'beta must be in [0, 1), got {_js(beta)}')


def b_noise(g, sigma, h):
    """式 (2.8)：B_noise = tr(HΣ)/(GᵀHG)；H 是单位阵的倍数时就是 B_simple = tr Σ/|G|²（式 (2.9)）"""
    g = np.asarray(g, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64)
    d = g.size
    ok = g.ndim == 1 and d > 0 and np.any(g != 0) and sigma.shape == h.shape == (d, d)
    ghg = float(g @ h @ g) if ok else 0.0
    if not (ok and ghg > 0):
        raise ValueError('needs a non-zero G, a square Σ and H of the same size, and GᵀHG > 0')
    return float(np.trace(h @ sigma)) / ghg


def sgd_progress(c):
    """二次近似下学习率取最优步长的 c 倍时，一步 loss 期望的下降占最优的几分之几：c(2 − c)（本页由式 (2.5)、(2.6) 推的）"""
    if not (_num(c) and math.isfinite(c) and c >= 0):
        raise ValueError(f'c must be a non-negative finite number, got {_js(c)}')
    return c * (2 - c)


# 图的设定：和 src/lib/noise-scale.ts 一样
FIG_BATCHES = (64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384)
FIG_NOISES = (256, 1024, 4096)
FIG_REF = 64


def _check_fig(b, bn):
    if not (_num(b) and math.isfinite(b) and b > 0):
        raise ValueError(f'a batch size must be a positive finite number, got {_js(b)}')
    if not (_num(bn) and math.isfinite(bn) and bn > 0):
        raise ValueError(f'the noise scale must be a positive finite number, got {_js(bn)}')


def figure_steps(b, bn):
    """bnSteps 的孪生：S/S_min = 1 + B_noise/B"""
    _check_fig(b, bn)
    return 1 + bn / b


def figure_samples(b, bn):
    """bnSamples 的孪生：E/E_min = 1 + B/B_noise"""
    _check_fig(b, bn)
    return 1 + b / bn


def figure_lin(b, bn):
    """bnLin 的孪生：从 B = 64 起的线性规则给的学习率除以 ε_opt(B)"""
    _check_fig(b, bn)
    return (b + bn) / (FIG_REF + bn)


def figure_sqrt(b, bn):
    """bnSqrt 的孪生：平方根规则，再乘 √(64/B)（和 TypeScript 一样先开方、再检查）"""
    s = math.sqrt(FIG_REF / b) if _num(b) and b > 0 else math.nan
    return s * figure_lin(b, bn)


def figure_cross(bn):
    """bnCross 的孪生：线性规则正好 2 倍的 batch"""
    if not (_num(bn) and math.isfinite(bn) and bn > 0):
        raise ValueError(f'the noise scale must be a positive finite number, got {_js(bn)}')
    return bn + 2 * FIG_REF


def figure_fmt(x):
    """bnFmt 的孪生：三位有效数字，和 toPrecision(3) 一样保留末尾的 0"""
    if not (_num(x) and 0.1 <= x < 100):
        raise ValueError(f'a ratio in [0.1, 100), got {_js(x)}')
    # 按 x 的精确值取三位有效数字，正好在中点时取大的（ECMAScript 的 toPrecision）；进位到 10 的下一个幂时少留一位小数
    d = decimal.Decimal(float(x))
    e = d.adjusted()
    q = d.quantize(decimal.Decimal(1).scaleb(e - 2), rounding=decimal.ROUND_HALF_UP)
    if q.adjusted() > e:
        q = d.quantize(decimal.Decimal(1).scaleb(e - 1), rounding=decimal.ROUND_HALF_UP)
    return f'{q:f}'


def figure_readouts(bi, ni):
    """bnReadouts 的孪生"""
    if not (_int(bi) and 0 <= bi <= 8):
        raise ValueError(f'the batch switch is an integer in [0, 8], got {_js(bi)}')
    if not (_int(ni) and 0 <= ni <= 2):
        raise ValueError(f'the noise switch is an integer in [0, 2], got {_js(ni)}')
    b, bn = FIG_BATCHES[int(bi)], FIG_NOISES[int(ni)]
    return {
        'b': _js(b),
        'noise': _js(bn),
        'steps': _js(figure_steps(b, bn)),
        'samples': _js(figure_samples(b, bn)),
        'crit': _js(bn),
        'lin': figure_fmt(figure_lin(b, bn)),
        'cross': _js(figure_cross(bn)),
        'sqrt': figure_fmt(figure_sqrt(b, bn)),
    }
```

region 里是两种 batch 的估计、指数移动平均的比值、$B_{\text{simple}}$、步数和样本数、两条换 batch 的规则和 $\beta_2$，页面的「手撕」一节只显示这一段；`b_noise`、`sgd_progress` 和图的孪生在 region 外面，测试用它们核对推导和图。精确的部分（三个样本的总体上把范数平方换成期望、枚举全部抽法、二次的逐样本 loss 上枚举出的期望 loss）容差取 $10^{-12}$ 到 $10^{-14}$（`rtol=0`），注释写了实测的误差（最多 $1.2\times10^{-14}$）；固定种子的模拟（`np.random.default_rng` 的种子 0、1、2）按样本的标准误差取 4 倍的容差，注释写了标准误差和实测的差。不依赖墙钟或 libm 的最后一位。

- [ ] **Step 4: 跑 pytest，确认通过**

Run: `npm run test:py -- solutions/optimization/test_noise_scale.py`，再用 `/private/tmp/p8d-t215/bin/python -m pytest solutions/optimization/test_noise_scale.py` 跑一次（没有这个 venv 就跳过）
Expected：两次都是 `22 passed`（numpy 2.4.6 和 2.5.5）。跑完 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/optimization/test_noise_scale.py -o addopts= -q`，看到失败后恢复（先 `cp solutions/optimization/noise_scale.py .superpowers/sdd/14c-logs/bak/noise_scale.py.bak`，看完 `cp` 回来，再 `cmp`；每次跑之前清掉 `__pycache__`）。都改 `solutions/optimization/noise_scale.py`：

`solutions/optimization/noise_scale.py`：

1. `g2 = (b_big * n_big - b_small * n_small) / (b_big - b_small)` 改成 `g2 = (b_small * n_big - b_big * n_small) / (b_big - b_small)`（两种 batch 换了）：`11 failed`
2. `g2 = (b_big * n_big - b_small * n_small) / (b_big - b_small)` 改成 `g2 = (b_big * n_big - b_small * n_small) / (b_big + b_small)`（|G|² 的分母）：`11 failed`
3. `tr = (n_small - n_big) / (1 / b_small - 1 / b_big)` 改成 `tr = (n_small - n_big) / (b_big - b_small)`（tr Σ 的分母）：`11 failed`
4. `tr = (n_small - n_big) / (1 / b_small - 1 / b_big)` 改成 `tr = (n_big - n_small) / (1 / b_small - 1 / b_big)`（tr Σ 的分子反号）：`11 failed`
5. `    return g2, tr\n` 改成 `    return tr, g2\n`（tr Σ 和 |G|² 换了）：`12 failed`
6. `steps = 1 + b_noise / b  # @hl:steps` 改成 `steps = 1 + b / b_noise  # @hl:steps`（步数用了样本数的式子）：`3 failed`
7. `examples = 1 + b / b_noise  # @hl:samples` 改成 `examples = 1 + b_noise / b  # @hl:samples`（样本数用了步数的式子）：`2 failed`
8. `steps = 1 + b_noise / b  # @hl:steps` 改成 `steps = 1 + b_noise / (2 * b)  # @hl:steps`（临界 batch 上不是 2 倍）：`3 failed`
9. `return lr * b_new / b_old  # @hl:lin` 改成 `return lr * math.sqrt(b_new / b_old)  # @hl:lin`（线性规则用了平方根）：`2 failed`
10. `    if rule == 'linear':` 改成 `    if rule == 'sqrt':`（两条规则换了）：`2 failed`
11. `return beta2 ** (b_new / b_old)` 改成 `return beta2 ** (b_old / b_new)`（β₂ 的指数倒过来）：`1 failed`
12. `return beta2 ** (b_new / b_old)` 改成 `return 1 - (b_new / b_old) * (1 - beta2)`（β₂ 用 2205.10287 的一阶式子）：`2 failed`
13. `tr = float(np.sum((X - g) ** 2)) / (X.shape[0] - 1)` 改成 `tr = float(np.sum((X - g) ** 2)) / X.shape[0]`（B_simple 不做 Bessel 修正）：`2 failed`
14. `m_t = beta * m_t + (1 - beta) * tr` 改成 `m_t = beta * m_t + tr`（tr Σ 的平均不乘 1 − β）：`2 failed`
15. `out.append(m_t / m_g if m_g > 0 else math.inf)` 改成 `out.append(m_t / m_g if m_g != 0 else math.inf)`（负的 |G|² 平均也取比值）：`1 failed`
16. `1 <= b_small < b_big` 改成 `1 <= b_small <= b_big`（守卫收相等的 batch）：`1 failed`
17. `if not (_num(beta) and 0 <= beta < 1):` 改成 `if not (_num(beta) and 0 <= beta <= 1):`（β 的守卫收 1）：`1 failed`
18. `if not (_num(beta2) and 0 < beta2 < 1):` 改成 `if not (_num(beta2) and 0 <= beta2 < 1):`（β₂ 的守卫收 0）：`1 failed`
19. `return (b + bn) / (FIG_REF + bn)` 改成 `return (b + bn) / (FIG_REF + bn + 1)`（孪生的线性规则）：`1 failed`
20. `s = math.sqrt(FIG_REF / b) if _num(b) and b > 0 else math.nan` 改成 `s = math.sqrt(b / FIG_REF) if _num(b) and b > 0 else math.nan`（孪生的平方根规则）：`1 failed`
21. `scaleb(e - 2), rounding=decimal.ROUND_HALF_UP` 改成 `scaleb(e - 2), rounding=decimal.ROUND_HALF_EVEN`（中点舍入到偶数）：`1 failed`
22. `    if q.adjusted() > e:` 改成 `    if False:`（进位到 10 的幂时不少留一位）：`1 failed`
23. `return bn + 2 * FIG_REF` 改成 `return bn + FIG_REF`（孪生的过 2 倍的 batch）：`1 failed`
24. `if not (_int(bi) and 0 <= bi <= 8):` 改成 `if not (_int(bi) and 0 <= bi <= 9):`（孪生的守卫）：`1 failed`
25. `return float(np.trace(h @ sigma)) / ghg` 改成 `return float(np.trace(sigma)) / ghg`（B_noise 不乘 H）：`2 failed`
26. `return c * (2 - c)` 改成 `return c * (1 - c / 2)`（下降的比例）：`3 failed`
27. `return isinstance(x, numbers.Real) and not isinstance(x, (bool, np.bool_))` 改成 `return isinstance(x, numbers.Real)`（True 也当成数）：`2 failed`
28. `raise ValueError(f'a ratio in [0.1, 100), got {_js(x)}')` 改成 `raise ValueError(f'a ratio in [0.1, 100], got {_js(x)}')`（错误信息和 TypeScript 不一样）：`1 failed`
29. `'crit': _js(bn),` 改成 `'crit': _js(2 * bn),`（孪生的临界 batch）：`1 failed`
30. `n_small = float(np.sum(g_small**2))` 改成 `n_small = float(np.sum(np.abs(g_small)))`（范数平方写成一范数）：`11 failed`

这些是 brief 点名的几种错：两种 batch 对调、两个估计的分母写错、$\operatorname{tr}\Sigma$ 和 $\lvert G\rvert^2$ 对调、步数和样本数的式子对调、临界 batch 上不是 2 倍、线性规则和平方根规则对调；以及 $\beta_2$ 的指数倒过来或用一阶的近似、$B_{\text{simple}}$ 不做 Bessel 修正、指数移动平均少乘 $1 - \beta$、负的 $\lvert G\rvert^2$ 平均也取比值、$B_{\text{noise}}$ 不乘 $H$、一步下降的比例，守卫放宽一格（`True` 也当成数、相等的 batch、$\beta = 1$、$\beta_2 = 0$），图的孪生和 TypeScript 不一样（规则、过 2 倍的 batch、舍入、守卫、报错的话）。两种 Python（numpy 2.4.6 和 2.5.5）上失败的数一样。`_num` 只去掉 `np.bool_` 那一半是等价的变异（`np.bool_` 在两个 numpy 上都不是 `numbers.Real`），第 27 条换成连 `bool` 也收下。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/batch-size-noise-scale.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'optimization/batch-size-noise-scale/';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const TITLE = '「Batch 大小与梯度噪声尺度：临界 batch 与换 batch 的规则」那一页';
const SLIDERS = ['batch B', '噪声尺度'] as const;
const WINDOW = ['2608.29296', '2608.30320', '2609.39767', '2610.08975', '2611.24331', '2612.03183', '2612.07110'] as const;
const LINES = { steps: 'steps = 1 + b_noise / b', samples: 'examples = 1 + b / b_noise', lin: 'return lr * b_new / b_old', sqrt: 'return lr * math.sqrt(b_new / b_old)' } as const;
const KEYS = ['steps', 'samples', 'crit', 'lin', 'sqrt'] as const;
const PAIRS = ['steps', 'samples', 'crit', 'now', 'lin', 'sqrt', 'opt', 'twice'] as const;

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, name: string) => fig.getByRole('slider', { name, exact: true });
const READS = ['steps', 'samples', 'crit', 'lin', 'cross', 'sqrt'] as const;
const reads = (fig: Locator) => Promise.all(READS.map((k) => fig.locator(`[data-v="${k}"]`).textContent()));
/** KaTeX 的公式：按源码找（渲染出来的字和 MathML 混在一起，不好按文字比） */
const tex = (loc: Locator, s: string) => expect(loc.locator('annotation[encoding="application/x-tex"]', { hasText: s }), s).not.toHaveCount(0);

/** 滑块先到最左边，再往右走 n 档 */
async function to(fig: Locator, name: string, n: number) {
  await slider(fig, name).press('Home');
  for (let i = 0; i < n; i++) await slider(fig, name).press('ArrowRight');
}

/** 两个取值都在自己的格子里、只占一行（「16384」最宽） */
async function inside(fig: Locator, at: string) {
  const vals = fig.locator('.viz-slider__value');
  const over = await vals.evaluateAll((els) => els.map((el) => el.scrollWidth - el.clientWidth));
  expect(over, at).toHaveLength(2);
  for (const o of over) expect(o, `${at}: value inside its column`).toBeLessThanOrEqual(0);
  const lines = await vals.evaluateAll((els) => els.map((el) => el.getBoundingClientRect().height / parseFloat(getComputedStyle(el).fontSize)));
  for (const h of lines) expect(h, `${at}: one line`).toBeLessThan(2);
}

test('every slider track is wider than 100px, every name and value fits, and both ends of both sliders give the readouts', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.bnx');
  for (const name of SLIDERS) {
    expect((await slider(fig, name).boundingBox())!.width, name).toBeGreaterThan(100);
    expect((await fig.locator('.viz-slider__label span', { hasText: new RegExp(`^${name}$`) }).boundingBox())!.height, name).toBeLessThan(30);
  }
  // 初值：B = 1024，噪声尺度 1024，正好在临界点上
  const at = async (b: string, n: string, want: string[]) => {
    await expect(slider(fig, 'batch B'), `${b} ${n}`).toHaveAttribute('aria-valuetext', b);
    await expect(slider(fig, '噪声尺度'), `${b} ${n}`).toHaveAttribute('aria-valuetext', n);
    await expect(box, `${b} ${n}`).toHaveAttribute('data-b', b);
    await expect(box, `${b} ${n}`).toHaveAttribute('data-n', n);
    expect(await reads(fig), `${b} ${n}`).toEqual(want);
    await inside(fig, `B = ${b}、噪声尺度 ${n}`);
  };
  await at('1024', '1024', ['2', '2', '1024', '1.88', '1152', '0.471']);
  // toHaveText 会把不断行的空格折成普通的空格，读数里的 \u00a0 用 textContent 逐字核对
  expect(await fig.locator('.bnx__row-read').evaluateAll((els) => els.map((e) => e.textContent))).toEqual([
    '步数是最少步数的 2\u00a0倍',
    '样本数是最少样本数的 2\u00a0倍',
    '临界 batch：1024（这里取成等于噪声尺度），B 等于它时步数、样本数都是最少的 2\u00a0倍',
    '线性规则（从 B = 64 起，学习率乘上 B/64）：最优步长的 1.88\u00a0倍；B 超过 1152 就过了 2\u00a0倍',
    '平方根规则（学习率乘上 √(B/64)）：最优步长的 0.471\u00a0倍，B 等于噪声尺度时最低',
  ]);
  await slider(fig, 'batch B').press('Home');
  await at('64', '1024', ['17', '1.0625', '1024', '1.00', '1152', '1.00']);
  await slider(fig, 'batch B').press('End');
  await at('16384', '1024', ['1.0625', '17', '1024', '16.0', '1152', '1.00']);
  await slider(fig, '噪声尺度').press('Home');
  await at('16384', '256', ['1.015625', '65', '256', '52.0', '384', '3.25']);
  await slider(fig, 'batch B').press('Home');
  await at('64', '256', ['5', '1.25', '256', '1.00', '384', '1.00']);
  await slider(fig, '噪声尺度').press('End');
  await at('64', '4096', ['65', '1.015625', '4096', '1.00', '4224', '1.00']);
  await slider(fig, 'batch B').press('End');
  await at('16384', '4096', ['1.25', '5', '4096', '4.92', '4224', '0.308']);
  // 正文和对比题里说到的另外几个设定
  await to(fig, 'batch B', 4);
  await at('1024', '4096', ['5', '1.25', '4096', '1.23', '4224', '0.308']);
  await to(fig, 'batch B', 6);
  await at('4096', '4096', ['2', '2', '4096', '1.97', '4224', '0.246']);
  await to(fig, '噪声尺度', 1);
  await to(fig, 'batch B', 5);
  await at('2048', '1024', ['1.5', '3', '1024', '2.82', '1152', '0.499']);
  expect(errors).toEqual([]);
});

/** 指着一条线或临界点的圈：折线按坐标点在第 n 个点上，圈点在圆心 */
async function pointAt(page: Page, hit: Locator, n: number, mobile: boolean) {
  await hit.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  const xy = await hit.evaluate((el, i) => {
    const m = (el as SVGGraphicsElement).getScreenCTM()!;
    const p = el instanceof SVGPolylineElement ? el.points.getItem(i) : { x: (el as SVGCircleElement).cx.baseVal.value, y: (el as SVGCircleElement).cy.baseVal.value };
    return { x: m.a * p.x + m.c * p.y + m.e, y: m.b * p.x + m.d * p.y + m.f };
  }, n);
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy)).toBe(await hit.getAttribute('class'));
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}
const hitOf = (fig: Locator, key: string) => (key === 'crit' ? fig.locator('.bnx__set--crit circle.bnx__hitring') : fig.locator(`.bnx__set--${key} polyline.bnx__hitline`));
/** 默认设定下指的点：步数在 B = 128（第 20 个点），样本数在 8192（第 140 个），线性规则在 8192，平方根规则在 256（第 40 个），彼此和临界点的圈都隔得开 */
const AT = { steps: 20, samples: 140, crit: 0, lin: 140, sqrt: 40 } as const;

test('each readout row lights its group and its code line, and pointing at a curve or the ring lights the row', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  // 每个 key 在图里挂一组、一行读数；steps、samples、lin、sqrt 在解法里各挂一行，crit 没有代码。图例的八对没有 key：每一对讲它那一组，当前 B、最优步长、2 倍点亮哪一组都变淡
  for (const key of KEYS) {
    const fig = await open(page);
    const row = fig.locator(`.bnx__row-read[data-hl="${key}"]`);
    await row.scrollIntoViewIfNeeded();
    await point(row, mobile);
    await expect(fig.locator(`.bnx__set--${key}`), key).toHaveAttribute('data-hl-on', '');
    await expect(fig.locator('[data-hl-on]'), key).toHaveCount(2);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(key === 'crit' ? 2 : 3);
    if (key !== 'crit') await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`), key).toContainText(LINES[key]);
    for (const p of PAIRS) await expect(fig.locator(`.bnx__pair--${p}`), `${key} ${p}`).toHaveCSS('opacity', p === key ? '1' : '0.25');
  }
  const fig = await open(page);
  const lit = fig.locator('.bnx__row-read[data-hl-on]');
  // 指着步数、临界点的圈、线性规则、样本数、平方根规则，再回到步数；触屏上再点一次同一个 key 会取消，所以相邻两次指的 key 都不一样
  for (const key of ['steps', 'crit', 'lin', 'samples', 'sqrt', 'steps'] as const) {
    await pointAt(page, hitOf(fig, key), AT[key], mobile);
    await expect(lit, key).toHaveAttribute('data-hl', key);
    await expect(lit, key).toHaveCount(1);
  }
  // 代码的一行也点亮图里的那一组
  await point(page.locator(`${CODE} .ac__ln[data-hl="lin"] span`).first(), mobile);
  await expect(fig.locator('.bnx__set--lin')).toHaveAttribute('data-hl-on', '');
  // 框、网格、参考线、当前 B、看得见的线、点、圈、右边的竖线、图例和字都不接指针
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  for (const sel of ['rect.bnx__frame', 'line.bnx__grid', 'line.bnx__opt', 'line.bnx__twice', 'line.bnx__now', 'line.bnx__critline', 'circle.bnx__ring', 'polyline.bnx__curve', 'circle.bnx__dot', 'line.bnx__swatch', 'circle.bnx__swatch', 'text.bnx__name', 'text.bnx__title', 'text.bnx__tick', 'text.bnx__ytick'])
    expect(await pe(fig.locator(sel).first()), sel).toBe('none');
  await expect(fig.locator('circle.bnx__hitring'), 'hitring').toHaveCSS('pointer-events', 'all');
});

test('the code is the 手撕 of the page, the page has six questions, and every number in the answers, the prose and the callout is there', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/optimization/noise_scale.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def noise_scale_two_batches(g_small, g_big, b_small, b_big):');
  for (const t of ['g2 = (b_big * n_big - b_small * n_small) / (b_big - b_small)', 'tr = (n_small - n_big) / (1 / b_small - 1 / b_big)', 'def ema_noise_scale(g2s, trs, beta):', 'def b_simple(per_example_grads):', 'return beta2 ** (b_new / b_old)'])
    await expect(code, t).toContainText(t);
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(8); // 7 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  expect(await code.locator('.ac__ln[data-hl]').evaluateAll((els) => els.map((el) => el.getAttribute('data-hl')))).toEqual(['steps', 'samples', 'lin', 'sqrt']);
  for (const t of ['def figure_readouts', 'def _js', 'def _check_two', 'def _check_rows', 'def b_noise', 'def sgd_progress']) await expect(code, t).not.toContainText(t);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  for (const [type, n] of [['概念', 2], ['计算', 1], ['对比', 1], ['开放', 1], ['手撕', 1]] as const) await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  const q = (id: string) => page.locator(`#interview .qi[data-qid="bsz-${id}"]`);
  const has = async (loc: Locator, texts: readonly string[], maths: readonly string[]) => {
    for (const s of texts) await expect(loc, s).toContainText(s);
    for (const s of maths) await tex(loc, s);
  };
  const cmp = q('compare');
  await expect(cmp.locator('.qi__fig')).toHaveCount(1);
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  await has(
    cmp.locator('.answer__body'),
    [
      '在图上看。',
      '线性规则是最优步长的 1.88 倍，平方根规则是 0.471 倍；读数说 B 超过 1152 时线性规则就过了 2 倍',
      '线性规则只剩最优的约 22%，平方根规则还有约 72%（本页算的）',
      '2048 时 2.82、16384 时 16.0',
      '降到 1024 时的 0.471，再回到 16384 时的 1.00',
      '过 2 倍的 batch 是 384',
      '样本数是 65 倍，线性规则 52.0 倍，平方根规则也到了 3.25 倍',
      '线性规则只有 1.23 倍，平方根规则 0.308 倍',
      '时线性规则 1.97 倍，平方根规则最低，0.246 倍，线性规则要到 4224 才过 2 倍',
      '128 和 256 是 1.06 和 1.18',
      '学习率只需要约 3 倍，平方根规则说是 32 倍',
    ],
    ['c(2 - c)', 'B = 64', 'B = 16384', '1024^2/64 = 16384', 'B = 1024', 'B = 4096'],
  );
  await has(
    q('noise'),
    ['脚注 6 说', '那里训练速度是最大的 50%（图 3 的说明）', '时还有 96%', '时只剩 64%', '（本页推的）', '§2.4 列了六条', '结果好坏参半（脚注 7）'],
    ['\\varepsilon_{\\text{opt}} = \\varepsilon_{\\max}/(1 + B_{\\text{noise}}/B)', 'B_{\\text{noise}} = \\operatorname{tr}(H\\Sigma)/(G^\\top HG)', 'B_{\\text{simple}} = \\operatorname{tr}\\Sigma/\\lvert G\\rvert^2', 'c = 0.8', 'c = 1.6', 'c = 2'],
  );
  await has(
    q('calc'),
    ['是 5、2、1.25', '是 1.25、2、5', '步数少了 60%，token 多用 60%', '步数只再少 37.5%，token 却多用 1.5 倍', '三种 batch 是 0.2、0.5、0.8', '只涨 2.5、4 倍', '一步的下降剩 64%', '是 0.8 倍（下降 96%）', '正好是最优（本页算的', '（1 位作者，只看了摘要）', '125M 到 1B'],
    ['E_{\\min} = B_{\\text{crit}}S_{\\min} = 10^{10}', '5\\times10^4', '1.25\\times10^4', '1.25\\times10^{10}', '5\\times10^{10}', 'D = D_{\\min}(1 + B/B_{\\text{crit}})'],
  );
  await has(
    q('grow'),
    ['通常涨一个数量级以上', '从 20（SVHN 上的自编码器）到超过一千万', 'loss 每降 13% 约翻一倍', '85M 到 1.2B', '指数只有 0.087', '多 20% 开销', '（指数 0.383 和 0.462', '只省约 4%', '前 40 亿到 120 亿个 token', '从 3.2 万个 token', '320 万个 token', '（7 位作者，只看了摘要）', '（36 位作者，只看了摘要）', '125B 参数', '激活 6B', '（5 位作者，只看了摘要）', '（6 位作者，只看了摘要）', '最多缩短 29%'],
    ['B_*\\approx2\\times10^8', '\\alpha_B\\approx0.21', '\\gamma = 24/25', 'B_{\\text{crit}}/5', 'B_{\\text{crit}}\\approx10\\sqrt s'],
  );
  await has(
    q('change'),
    ['从 0.1 线性加到 3.2', '23.74% ±0.09', '23.60% ±0.12', '超过 64k 时按线性规则训会发散', '学习率只要约 3 倍', '降到 1 是 0.9999，降到 64 是 0.99361（本页算的）', '是 0.99361 对 0.99375', '约 0.21，batch 从 63 到 2016', '应该调', '（3 位作者，只看了摘要）', '0.001% 的方向', '最多 59.5%', '8% 的训练', '放大 16 倍'],
    ['\\beta_2^* = \\beta_2^{B^*/B}', '\\kappa\\ge20', '0.1\\cdot\\sqrt{32}', '\\epsilon\' = \\epsilon/\\sqrt\\kappa', 'B/(\\eta\\lambda D)'],
  );
  await has(
    q('twobatch'),
    ['（脚注 11）', '约 5% 是负的', '最后是 101.4', '比值是 21.51，按整个数据集算是 20.92', '（4 位作者，只看了摘要）', '400 多条', '11M 到 1B'],
    ['B_{\\text{simple}} = 100', '\\beta = 0.999', 'n/(n - 1)'],
  );
  const article = page.locator('.prose');
  await has(
    article,
    [
      '学习率的预热和衰减见「学习率调度：warmup、余弦、WSD 与 schedule-free」那一页。',
      'weight decay 的时间尺度见「AdamW 与 weight decay：解耦、时间尺度与平衡范数」那一页。',
      '见「SGD、动量与 Adam：偏差修正、ε 与 β₂」那一页。',
      'Kaplan 等按临界 batch 修正的算力见「Scaling law：Kaplan、Chinchilla 与怎样拟合」那一页。',
      '见「ZeRO-1/2/3 与 FSDP」那一页。',
      '线性规则是最优步长的 1.88 倍，平方根规则是 0.471 倍',
      '步数只剩 1.0625 倍、样本数是 17 倍，线性规则到了 16.0 倍，平方根规则回到 1.00',
      '步数是 5 倍、样本数 1.25 倍，线性规则只有 1.23 倍',
      '线性规则在 batch 超过噪声尺度加 128 以后',
      '只有噪声尺度在训练中不变时才是这样',
      '（这几条都是本页推的）',
    ],
    ['B = 64', 'c(2 - c)\\,\\Delta L_{\\text{opt}}', 'B = B_{\\text{noise}} + 2B_0', 'B_{\\text{noise}}^2/B_0', '2\\sqrt{B_0B_{\\text{noise}}}/(B_0 + B_{\\text{noise}})', '\\tau', 'E_{\\min} = B_{\\text{noise}}S_{\\min}'],
  );
  // 速览的三个数
  await expect(page.locator('#overview .stat__v')).toHaveText(['2 倍', '13%', '0.9999']);
  // 2026 年 6 月以后的论文只在答案里，速览、正文（含说明框）和图里都没有
  for (const id of WINDOW) {
    await expect(article, id).not.toContainText(id);
    await expect(page.locator('#overview'), id).not.toContainText(id);
    await expect(page.locator(FIG), id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
});

test('the curves, the ring and the reference lines take their colours, and pointing lights them in --link-hl in both themes', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color' | 'strokeDasharray') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const CLEAR = 'rgba(0, 0, 0, 0)';
  for (const scheme of ['dark', 'light'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    const fig = await open(page);
    const tok = (t: string) => tokenColor(page, t);
    const [accent, latent, ok, text, text2, surface, hl] = await Promise.all(['--accent', '--viz-latent', '--ok', '--text', '--text-2', '--surface', '--link-hl'].map(tok));
    for (const c of [accent, latent, ok]) expect(hl, scheme).not.toBe(c);
    const COLOR = { steps: accent, samples: latent, lin: ok, sqrt: latent } as const;
    const DASH = { steps: 'none', samples: 'none', lin: 'none', sqrt: '4px, 3px' } as const;
    const curve = (k: keyof typeof COLOR) => fig.locator(`.bnx__set--${k} polyline.bnx__curve`);
    const dot = (k: keyof typeof COLOR) => fig.locator(`.bnx__set--${k} circle.bnx__dot`);
    for (const k of ['steps', 'samples', 'lin', 'sqrt'] as const) {
      expect(await style(curve(k), 'stroke'), `${scheme} ${k}`).toBe(COLOR[k]);
      expect(await style(curve(k), 'strokeDasharray'), `${scheme} ${k}`).toBe(DASH[k]);
      expect(await style(dot(k), 'fill'), `${scheme} ${k}`).toBe(COLOR[k]);
      expect(await style(dot(k), 'stroke'), `${scheme} ${k}`).toBe(surface);
    }
    const ring = fig.locator('.bnx__set--crit circle.bnx__ring');
    const critline = fig.locator('line.bnx__critline');
    expect(await style(ring, 'stroke'), scheme).toBe(text);
    expect(await style(critline, 'stroke'), scheme).toBe(text);
    expect(await style(critline, 'strokeDasharray'), scheme).toBe('2px, 2px');
    const now = fig.locator('line.bnx__now:not(.bnx__swatch)');
    await expect(now).toHaveCount(2);
    for (const l of await now.all()) {
      expect(await style(l, 'stroke'), scheme).toBe(text2);
      expect(await style(l, 'strokeDasharray'), scheme).toBe('1px, 2px');
    }
    const opt = fig.locator('line.bnx__opt:not(.bnx__swatch)');
    const twice = fig.locator('line.bnx__twice:not(.bnx__swatch)');
    expect([await style(opt, 'stroke'), await style(opt, 'strokeDasharray')], scheme).toEqual([text2, 'none']);
    expect([await style(twice, 'stroke'), await style(twice, 'strokeDasharray')], scheme).toEqual([text2, '4px, 3px']);
    // 图例的线和圈和图里的一样
    const sw = fig.locator('.bnx__key line.bnx__swatch');
    expect(await sw.evaluateAll((els) => els.map((el) => `${getComputedStyle(el).stroke} ${getComputedStyle(el).strokeDasharray}`)), scheme).toEqual([
      `${accent} none`,
      `${latent} none`,
      `${text2} 1px, 2px`,
      `${ok} none`,
      `${latent} 4px, 3px`,
      `${text2} none`,
      `${text2} 4px, 3px`,
    ]);
    expect(await style(fig.locator('.bnx__key circle.bnx__swatch'), 'stroke'), scheme).toBe(text);
    await expect(fig.locator('.bnx__key text')).toHaveText(['步数', '样本数', '临界 batch', '当前 B', '线性规则', '平方根规则', '最优步长', '2 倍：loss 的期望不再下降']);
    expect(await style(fig.locator('[data-v="lin"]'), 'color'), scheme).toBe(accent);
    const row = (key: string) => fig.locator(`.bnx__row-read[data-hl="${key}"]`);
    for (const k of KEYS) await expect(row(k), scheme).toHaveCSS('background-color', CLEAR);
    const pairs = (on: string | null) => Promise.all(PAIRS.map((p) => expect(fig.locator(`.bnx__pair--${p}`), `${scheme} ${on} ${p}`).toHaveCSS('opacity', on === null || p === on ? '1' : '0.25')));
    await pairs(null);
    // 真的用指针指着步数的线：它和它的点变成 --link-hl（线 2.5px，点描 1px 的 --text），透明的粗线 12px、圆头、只在描边上接指针
    const hit = hitOf(fig, 'steps');
    await pointAt(page, hit, AT.steps, mobile);
    await expect(curve('steps'), scheme).toHaveCSS('stroke', hl);
    await expect(curve('steps'), scheme).toHaveCSS('stroke-width', '2.5px');
    await expect(dot('steps'), scheme).toHaveCSS('fill', hl);
    await expect(dot('steps'), scheme).toHaveCSS('stroke', text);
    expect(await style(curve('samples'), 'stroke'), scheme).toBe(latent);
    expect(await style(ring, 'stroke'), scheme).toBe(text);
    await expect(hit, scheme).toHaveCSS('stroke', CLEAR);
    await expect(hit, scheme).toHaveCSS('stroke-width', '12px');
    await expect(hit, scheme).toHaveCSS('pointer-events', 'stroke');
    await expect(hit, scheme).toHaveCSS('stroke-linecap', 'round');
    await expect(row('steps'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(row('samples'), scheme).toHaveCSS('background-color', CLEAR);
    await pairs('steps');
    // 指着临界点的圈：圈和右边的竖线都变成 2.5px 的 --link-hl，两条左边的线不变
    await pointAt(page, hitOf(fig, 'crit'), 0, mobile);
    await expect(ring, scheme).toHaveCSS('stroke', hl);
    await expect(ring, scheme).toHaveCSS('stroke-width', '2.5px');
    await expect(critline, scheme).toHaveCSS('stroke', hl);
    expect(await style(curve('steps'), 'stroke'), scheme).toBe(accent);
    expect(await style(curve('samples'), 'stroke'), scheme).toBe(latent);
    await expect(row('crit'), scheme).not.toHaveCSS('background-color', CLEAR);
    await pairs('crit');
    // 指着平方根规则的线
    await pointAt(page, hitOf(fig, 'sqrt'), AT.sqrt, mobile);
    await expect(curve('sqrt'), scheme).toHaveCSS('stroke', hl);
    await expect(dot('sqrt'), scheme).toHaveCSS('fill', hl);
    expect(await style(curve('lin'), 'stroke'), scheme).toBe(ok);
    expect(await style(critline, 'stroke'), scheme).toBe(text);
    await expect(row('sqrt'), scheme).not.toHaveCSS('background-color', CLEAR);
    await pairs('sqrt');
  }
});

/** 出了画板的字、压在一起的字 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.bnx svg').evaluate((svg: SVGSVGElement) => {
    const vb = svg.viewBox.baseVal;
    const out: string[] = [];
    const texts = [...svg.querySelectorAll<SVGTextElement>('text')];
    for (const t of texts) {
      const b = t.getBBox();
      if (b.x < vb.x + 1.5 || b.y < vb.y + 0.5 || b.x + b.width > vb.x + vb.width - 1.5 || b.y + b.height > vb.y + vb.height - 0.5) out.push(`画板：${t.textContent}`);
    }
    const boxes = texts.map((t) => [t.textContent, t.getBBox()] as const);
    for (const [i, [na, a]] of boxes.entries())
      for (const [nb, b] of boxes.slice(i + 1))
        if (a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height) out.push(`${na} 压住 ${nb}`);
    return out;
  });
}

test('the figure fits, the axes carry their labels, and no label leaves the board or covers another', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  await expect(fig.locator('text.bnx__title')).toHaveText(['步数、样本数是最少的几倍', '学习率是最优步长的几倍']);
  await expect(fig.locator('text.bnx__ytick')).toHaveText(['1', '2', '4', '16', '64', '1/8', '1', '2', '8', '64']);
  await expect(fig.locator('text.bnx__tick')).toHaveText(['64', '256', '1024', '4096', '16384', '64', '256', '1024', '4096', '16384', 'batch B（对数刻度）', 'batch B（对数刻度）']);
  // 字都不随滑块动，四个角和默认各查一次
  for (const [b, n] of [[4, 1], [0, 0], [8, 0], [0, 2], [8, 2]] as const) {
    await to(fig, 'batch B', b);
    await to(fig, '噪声尺度', n);
    expect(await stray(fig), `B ${b} n ${n}`).toEqual([]);
  }
  await expectFiguresFit(page);
});

test('lr-schedules and adamw-weight-decay list it as related both ways and point here, and it is the eighth page of the module', async ({ page }) => {
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['lr-schedules', 'adamw-weight-decay']);
  const CASES = [
    ['optimization/lr-schedules/', '.prose', `换 batch 时学习率、β₂ 和 weight decay 怎样跟着变、临界 batch 是什么，见${TITLE}。`],
    ['optimization/adamw-weight-decay/', '#interview', `batch 变时怎样让这个比例不变、weight decay 为什么跟 batch 成正比，见${TITLE}。`],
  ] as const;
  for (const [p, where, text] of CASES) {
    await page.goto(p);
    await expect(page.locator('#related a[href$="optimization/batch-size-noise-scale/"]'), p).toHaveCount(1);
    await expect(page.locator(where).filter({ hasText: text }), p).toHaveCount(1);
  }
  await page.goto('optimization/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 8)).toEqual(['sgd-momentum-adam', 'adamw-weight-decay', 'lion-sign-descent', 'muon', 'shampoo-soap', 'optimizer-memory', 'lr-schedules', 'batch-size-noise-scale']);
  await expect(page.locator('article[data-topic="batch-size-noise-scale"]')).toContainText('6 道面试题 · 含手撕');
  // 首页的「优化器与训练动态」卡片：8 个知识点、44 道题
  await page.goto('');
  await expect(page.locator('a[data-module="optimization"]')).toContainText('8 个知识点 · 44 题');
});
```

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/batch-size-noise-scale.spec.ts`
Expected：`135 page(s) built`；`12 failed`（页面还不存在；用到图的测试要等到 `test.slow()` 的超时）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/optimization/batch-size-noise-scale.mdx`（`updated` 换成实施当天）：

````markdown
---
title: Batch 大小与梯度噪声尺度：临界 batch 与换 batch 的规则
module: optimization
order: 8
summary: 一个 batch 的梯度是 B 个样本的梯度的平均，噪声随 B 变小。梯度噪声尺度是噪声和信号相当时的 batch：比它小时加倍 batch 差不多能把步数减半、样本几乎不多用，比它大以后步数减得越来越少，样本数跟着 batch 涨。1812.06162 用两种 batch 的梯度范数几乎免费地估出它，并说临界 batch 约等于它、在训练中会变大。换 batch 时别的超参也要跟着换：SGD 的学习率按线性规则，Adam 的涨得更慢，β₂ 按 token 数固定半衰期，AdamW 的 weight decay 和 batch 成正比。
keyPoints:
  - '梯度噪声尺度（1812.06162 v1 式 2.8）：$B_{\text{noise}} = \operatorname{tr}(H\Sigma)/(G^\top HG)$。一步 SGD 的最优步长和下降都是 batch 无穷大时的 $1/(1 + B_{\text{noise}}/B)$，步长超过最优的 2 倍时 loss 可能上升。$H$ 是单位阵的倍数时化成 $B_{\text{simple}} = \operatorname{tr}\Sigma/\lvert G\rvert^2$，实践中测的是它。'
  - '步数和样本数的权衡（式 2.11）：$(S/S_{\min} - 1)(E/E_{\min} - 1) = 1$，临界 batch $B_{\text{crit}} = E_{\min}/S_{\min}\approx B_{\text{noise}}$。$B = B_{\text{crit}}$ 时到同一个 loss 要的步数和样本数各是最少的 2 倍；比它小时样本数接近最少，比它大时步数接近最少。'
  - '估计（附录 A.1）：$\mathbb E\lvert G_{\text{est}}\rvert^2 = \lvert G\rvert^2 + \operatorname{tr}\Sigma/B$，两种 batch 的范数平方解出两个无偏估计；数据并行时卡上的梯度是小 batch、平均以后是大 batch，几乎不用多算。两个估计各做指数移动平均再取比值，要在调好学习率的运行上测。'
  - '规律：只要噪声大致不变，梯度变小时噪声尺度就变大，临界 batch 在训练中常涨一个数量级以上；在同样的 loss 上和模型大小关系不大。Kaplan 等：loss 每降 13% 临界 batch 约翻一倍。2410.21676 v4 和 2505.13738 v2：临界 batch 主要随数据量变，后者建议在 $B_{\text{opt}}\le B\le B_{\text{crit}}$ 里训。'
  - '换 batch：SGD 用线性规则（1706.02677，到 8k 都稳定），只在 $B$ 远小于噪声尺度时近似最优；Adam 的平方根规则（2205.10287 v3）同时改 $\beta_1$、$\beta_2$、$\epsilon$，实际的最优学习率有时涨得更慢；$\beta_2$ 按 token 数固定半衰期，$\beta_2^* = \beta_2^{B^*/B}$（2507.07101 v4）；AdamW 的 $B/(\eta\lambda D)$ 不变，$\lambda$ 和 $B$ 成正比（2505.13738 v2）。'
stats:
  - { value: "2 倍", label: "batch 等于临界 batch 时，到同一个 loss 要的步数和样本数各是最少的 2 倍（1812.06162 §2.3）" }
  - { value: "13%", label: "Kaplan 等：loss 每降 13%，临界 batch 约翻一倍（2001.08361 图 10）" }
  - { value: "0.9999", label: "2507.07101 v4 按 token 数固定 β₂ 的半衰期：batch 从 512 降到 1 时 β₂ 从 0.95 变成 0.9999" }
questions:
  - id: bsz-noise
    type: 概念
    q: 梯度噪声尺度是什么？从一步 SGD 的二阶展开推出最优步长和 $B_{\text{noise}}$；它什么时候化成 $\operatorname{tr}\Sigma/\lvert G\rvert^2$，实践中测的是哪一个？
    a: |
      - **一步的期望。** 1812.06162 §2.2：batch 的梯度 $G_{\text{est}}$ 是 $B$ 个逐样本梯度的平均，独立同分布地抽样时期望是 $G$、协方差是 $\Sigma/B$（脚注 6 说，从 $D$ 个样本里无放回地抽时是 $1/B - 1/D$）。所以 $\mathbb E[G_{\text{est}}^\top HG_{\text{est}}] = G^\top HG + \operatorname{tr}(H\Sigma)/B$，二阶展开以后走一步 $-\varepsilon G_{\text{est}}$ 的期望 loss 是 $L - \varepsilon\lvert G\rvert^2 + \tfrac12\varepsilon^2(G^\top HG + \operatorname{tr}(H\Sigma)/B)$（式 2.5）。
      - **最优步长。** 对 $\varepsilon$ 求导、令它为 0，得 $\varepsilon_{\text{opt}} = \varepsilon_{\max}/(1 + B_{\text{noise}}/B)$，$\varepsilon_{\max} = \lvert G\rvert^2/(G^\top HG)$ 是没有噪声时的最优步长；一步的下降也是 $\Delta L_{\max}/(1 + B_{\text{noise}}/B)$，$\Delta L_{\max} = \lvert G\rvert^4/(2G^\top HG)$（式 2.6、2.7）。其中 $B_{\text{noise}} = \operatorname{tr}(H\Sigma)/(G^\top HG)$（式 2.8），分子是噪声在曲率上的分量，分母是信号的。$B\ll B_{\text{noise}}$ 时每一步的下降和 $B$ 成正比，$B\gg B_{\text{noise}}$ 时几乎不随 $B$ 变，转折在 $B\approx B_{\text{noise}}$，那里训练速度是最大的 50%（图 3 的说明）。
      - **步长偏了多少。** 取 $\varepsilon = c\,\varepsilon_{\text{opt}}$ 代回去，下降是最优的 $c(2 - c)$（本页推的）：$c = 0.8$ 时还有 96%，$c = 1.6$ 时只剩 64%，$c = 2$ 时这一步的期望不降。论文说，步长超过 $\varepsilon_{\text{opt}}$ 的两倍时 loss 可能上升、甚至发散。
      - **$B_{\text{simple}}$。** 假设训练的条件数完美、$H$ 是单位阵的倍数（论文说这不现实），式 2.8 化成 $B_{\text{simple}} = \operatorname{tr}\Sigma/\lvert G\rvert^2$（式 2.9）。它也是梯度的相对噪声：$\mathbb E\lvert G_{\text{est}} - G\rvert^2/\lvert G\rvert^2 = B_{\text{simple}}/B$（式 2.10），batch 等于它时噪声和信号一样大。$H$ 不知道、也算不起，实践中测的是 $B_{\text{simple}}$；论文说两者通常只差一个不大的常数倍，用了改善条件数的常见训练方法时更是如此。它也试过用 Adam 的二阶矩做预条件的梯度，结果好坏参半（脚注 7）。
      - **假设。** §2.4 列了六条：只看一步（短视）、条件数差、简化的噪声尺度、学习率已经调好、二次近似、泛化。噪声尺度和学习率强相关：附录 C 把 $\varepsilon/\varepsilon_{\max}(B)$ 叫作训练的「温度」，纯 SGD 小 batch 时约是 $\varepsilon/B$，噪声尺度和温度成反比，学习率降一个倍数时噪声尺度常常大约涨同样的倍数。所以附录 A.1 说要在学习率调好的运行上测。
  - id: bsz-calc
    type: 计算
    q: 某次预训练在当前的 loss 附近测得噪声尺度约 $10^6$ 个 token，取临界 batch 也是 $10^6$；到下一个目标 loss 最少要 $S_{\min} = 10^4$ 步。batch 取 $2.5\times10^5$、$10^6$、$4\times10^6$ 个 token 时各要多少步、多少 token？用 SGD 从 $2.5\times10^5$ 的最优步长出发，按线性规则和平方根规则放大 batch，离最优步长各差多少？
    a: |
      - **步数和 token 数。** 式 2.11 加上 $E = BS$ 给出 $S/S_{\min} = 1 + B_{\text{crit}}/B$、$E/E_{\min} = 1 + B/B_{\text{crit}}$，$E_{\min} = B_{\text{crit}}S_{\min} = 10^{10}$ 个 token。三种 batch 的 $S/S_{\min}$ 是 5、2、1.25，$E/E_{\min}$ 是 1.25、2、5：分别要 $5\times10^4$、$2\times10^4$、$1.25\times10^4$ 步，$1.25\times10^{10}$、$2\times10^{10}$、$5\times10^{10}$ 个 token。2505.13738 v2 的式 (6) 写的就是后一半，$D = D_{\min}(1 + B/B_{\text{crit}})$。
      - **怎样读。** batch 从 $2.5\times10^5$ 加到 $10^6$，步数少了 60%，token 多用 60%；再加到 $4\times10^6$，步数只再少 37.5%，token 却多用 1.5 倍。等于临界 batch 时两个都是 2 倍，这是 1812.06162 §2.3 自己说的。算力按 token 数算时 $2.5\times10^5$ 最省，赶时间、卡又多时可以往 $10^6$ 以上走，但每多一张卡换来的步数越来越少。
      - **最优步长。** SGD 的 $\varepsilon_{\text{opt}}/\varepsilon_{\max} = 1/(1 + B_{\text{noise}}/B)$，三种 batch 是 0.2、0.5、0.8。线性规则把学习率乘 4、16，最优步长只涨 2.5、4 倍：$10^6$ 时是最优的 1.6 倍，一步的下降剩 64%（$c(2 - c)$，本页推的）；$4\times10^6$ 时是 4 倍，过了 2 倍，期望 loss 不降反升。平方根规则乘 2、4：$10^6$ 时是 0.8 倍（下降 96%），$4\times10^6$ 时正好是最优（本页算的；起点是 $B_{\text{noise}}/4$，终点是 $4B_{\text{noise}}$，平方根规则的倍数在对数轴上以 $B_{\text{noise}}$ 为中心对称）。
      - **局限。** 这是二次近似下的 SGD，噪声尺度在训练中会变。Adam 的最优学习率随 batch 涨得更慢（1812.06162 §3.1 测到指数在 0.5 和 1 之间，再往后大致不变），线性规则在 Adam 上更容易过头。
      - **追问：batch 按 token 数算时，序列长度能和 batch 互换吗？** 2026 年的 2612.03183（1 位作者，只看了摘要）：摘要说，通常假设梯度噪声按 batch 和序列长度的乘积的倒数缩放，序列长度加倍时 batch 就可以减半，而这条规则超过某个长度就不成立。摘要说，它把噪声分成按序列长度平均掉的逐 token 项和同一篇文档里 token 之间的相关造成的、不随长度下降的底，两者在一个临界序列长度相遇。摘要说，它在 125M 到 1B 的 GPT 模型上（短网页 `FineWeb-Edu` 和整本书 `Project Gutenberg`）检验了这个图景，把文档切成短段会让这个底减半，按 AdamW 实际施加的更新测到的临界长度在模型大小和训练时间之间大致稳定、只随训练长度增长。
  - id: bsz-grow
    type: 概念
    q: 为什么噪声尺度在训练中会变大、在同样的 loss 上和模型大小关系不大？batch 的预热（从小 batch 开始逐渐加大）有什么道理，收益有多大？
    a: |
      - **随训练变大。** 1812.06162 §2.5：只要噪声 $\operatorname{tr}\Sigma$ 大致不变，$\lvert G\rvert$ 变小时噪声尺度就变大，而接近一个光滑的 loss 的最小值时 $\lvert G\rvert$ 会变小。§3.1 测到临界 batch 在训练中通常涨一个数量级以上；不同任务之间，它从 20（`SVHN` 上的自编码器）到超过一千万（§3）。
      - **和模型大小。** §2.5：参数个数在噪声尺度里约掉了，在同样的 loss 上不该强烈依赖模型大小；大模型最后的噪声尺度更大，只是因为它们的 loss 更低（§3.2 在语言模型上测到同样的现象）。Kaplan 等（2001.08361）拟合了 $B_{\text{crit}}(L)\approx B_*/L^{1/\alpha_B}$，$B_*\approx2\times10^8$ 个 token，$\alpha_B\approx0.21$，不直接依赖模型大小，loss 每降 13% 约翻一倍。2410.21676 v4 在 `C4` 上训 85M 到 1.2B 的模型（上下文 512），说临界 batch 主要随数据量而不是模型大小变：数据量固定时对参数量的指数只有 0.087。它的临界 batch 定义成比线性缩放多 20% 开销的 batch（定义 1），2505.13738 v2 的附录 D.3 说这相当于 $B_{\text{crit}}/5$。2505.13738 v2 也说 $B_{\text{opt}}$ 和 $B_{\text{crit}}$ 都是数据量的幂律、和模型大小无关（指数 0.383 和 0.462，batch 按 2048 个 token 的序列数算），应该在 $B_{\text{opt}}\le B\le B_{\text{crit}}$ 里训。
      - **batch 预热。** 1812.06162 附录 D：噪声尺度在变时，最优的 batch 和噪声尺度的平方根成正比（式 D.3），不是等于它；收益由一个系数 $\gamma$ 决定，噪声尺度不变时 $\gamma = 1$、没有好处，论文说只有临界 batch 在训练中变化很大时收益才不小。`SVHN` 上拟合的 $B_{\text{crit}}\approx10\sqrt s$ 预测只省约 4%（$\gamma = 24/25$）；论文说图 16 里有些收益比这个分析能解释的大，可能因为自适应的 batch 同时相当于给学习率做了预热。GPT-3（2005.14165 附录 B）在前 40 亿到 120 亿个 token 里把 batch 从 3.2 万个 token 线性加到满（175B 的满 batch 是 320 万个 token），§2.3 说它在训练中测梯度噪声尺度、用来指导 batch 的选择。2505.13738 v2 的附录 B 说，1812.06162 在理论上算出的收益小，更近的工作在墙钟时间上测到了明显的加速。
      - **追问：batch 的预热还需要吗？** 2026 年的 2609.39767（7 位作者，只看了摘要）：摘要说，它描述的动态解释了学习率预热为什么必要，还意味着峰值学习率越大、预热要按比例越长。摘要说，第二阶段的局部几何由梯度噪声尺度主导，小 batch 的高噪声让 loss 的盆地变宽，大 batch 的低噪声让它变深；摘要说，由此提出一个先用小 batch、训练后期再加大的动态 batch 调度。同年的 2608.30320（36 位作者，只看了摘要）：摘要说，`Qwen3.8-Flash-Next`（125B 参数的稀疏混合专家模型，每个 token 激活 6B）的架构和 Muon 优化器一起把最优的学习率和 batch 往上推，让 batch 的预热变得不必要，还明显提高了压力测试下的稳定性。
      - **追问：强化学习里呢？** 2026 年的 2612.07110（5 位作者，只看了摘要）：摘要说，它在同策略的 GRPO 上把梯度噪声分成不同提示之间的和同一个提示内的，增加提示数两种噪声都减小，增加每个提示的生成数只减小后一种。摘要说，和预训练一样，低于临界 batch 时到目标性能的步数大致和 batch 成反比，加提示数能把这个关系维持到比加生成数大得多的 batch。同年的 2608.29296（6 位作者，只看了摘要）：摘要说，更大的 batch 只有在吞吐量的提升超过到达目标所需样本的增加时才缩短时间；摘要说，在 GRPO 里配上重新调过的学习率，时间最多缩短 29%，不调学习率只加大 batch 反而更慢，而 Adam 配平方根的学习率缩放在一定的 batch 范围内给出大致不随 batch 变的学习曲线。
  - id: bsz-compare
    type: 对比
    q: 对照本页「图示」一节，batch 等于噪声尺度时步数和样本数各是最少的几倍？把 batch 拖到两头、切换噪声尺度，两条学习率规则离最优步长各差多少？
    a: |
      - **在图上看。** 默认 batch 和噪声尺度都是 1024：步数和样本数都是最少的 2 倍，左边两条线在临界点相交；线性规则是最优步长的 1.88 倍，平方根规则是 0.471 倍；读数说 B 超过 1152 时线性规则就过了 2 倍。按 $c(2 - c)$ 算，这一步的下降线性规则只剩最优的约 22%，平方根规则还有约 72%（本页算的）。
      - **拖动 batch。** 噪声尺度 1024 时，$B = 64$ 的步数是 17 倍、样本数 1.0625 倍，$B = 16384$ 时反过来，是 1.0625 倍和 17 倍。线性规则从 1.00 一直涨，2048 时 2.82、16384 时 16.0；平方根规则从 1.00 降到 1024 时的 0.471，再回到 16384 时的 1.00（$1024^2/64 = 16384$）。
      - **切换噪声尺度。** 噪声尺度 256 时线性规则过 2 倍的 batch 是 384，$B = 16384$ 时样本数是 65 倍，线性规则 52.0 倍，平方根规则也到了 3.25 倍。噪声尺度 4096 时，$B = 1024$ 的步数是 5 倍、样本数 1.25 倍，线性规则只有 1.23 倍，平方根规则 0.308 倍；$B = 4096$ 时线性规则 1.97 倍，平方根规则最低，0.246 倍，线性规则要到 4224 才过 2 倍。
      - **读法。** batch 远小于噪声尺度时最优步长和 batch 成正比，线性规则几乎正好（噪声尺度 1024 时，128 和 256 是 1.06 和 1.18）；过了噪声尺度最优步长不再涨，线性规则就过头了，这也是 1706.02677 的线性规则到某个 batch 以后不再管用的一种解释（本页的读法）。在 SGD 上平方根规则在噪声尺度附近偏小，batch 远大于噪声尺度时又偏大。图里只有 SGD；Adam 的最优学习率随 batch 涨得更慢，2507.07101 v4 在 30M 的模型上把 batch 从 1 加到 1024，学习率只需要约 3 倍，平方根规则说是 32 倍。
  - id: bsz-change
    type: 开放
    q: batch 变成原来的 $\kappa$ 倍时，学习率、$\beta_2$、weight decay、预热各要怎样改？小 batch 加梯度累积和直接用小 batch 有什么不同？
    a: |
      - **SGD 的线性规则。** 1706.02677 v2：batch 乘 $k$，学习率乘 $k$，别的超参（weight decay 等）不变。它依赖 $k$ 步里梯度差不多不变的假设，训练刚开始网络变得快时不成立，所以用 5 个 epoch 的渐进预热，从 0.1 线性加到 3.2（batch 8192，参考学习率是 $0.1\cdot B/256$）。8k 时的验证误差 23.74% ±0.09，256 时 23.60% ±0.12；从 64 到 8k 都稳定，再大开始变差，超过 64k 时按线性规则训会发散，论文建议不要用接近断点的 batch。它也试了平方根规则（$0.1\cdot\sqrt{32}$）和学习率不变，都效果差。本页的模型里，batch 远小于噪声尺度时线性规则是对的，过了噪声尺度就过头。
      - **Adam 的平方根规则。** 2205.10287 v3 的定义 5.2：batch 变成 $\kappa B$ 时 $\eta' = \eta\sqrt\kappa$，$\beta_1' = 1 - \kappa(1 - \beta_1)$，$\beta_2' = 1 - \kappa(1 - \beta_2)$，$\epsilon' = \epsilon/\sqrt\kappa$。定理 5.3 在噪声分布有界矩、低偏度等条件下给出误差界，注 5.4 说理论上要一段热身，实践中没有也行；它只在梯度噪声盖过信号时成立（附录 F.2），不直接适用于随时间变的学习率或 batch（附录 J.1）。1812.06162 §3.1 测到 Adam 的最优学习率先按 $B^\alpha$ 涨、$\alpha$ 在 0.5 和 1 之间，再大致不变；附录 E.2 说 $\beta_2$ 很大时二阶矩跟不上噪声的变化，把 $\alpha$ 推回 1。2507.07101 v4 反过来测到涨得比平方根还慢（30M 的模型，batch 从 1 到 1024 学习率只要约 3 倍）。
      - **$\beta_2$。** 2507.07101 v4 式 (2)：$\beta_2^* = \beta_2^{B^*/B}$，按 token 数固定二阶矩的半衰期，$\beta_1$ 留在 0.9。从 GPT-3 的 batch 512、$\beta_2 = 0.95$ 降到 1 是 0.9999，降到 64 是 0.99361（本页算的）。它和 2205.10287 v3 的 $1 - \kappa(1 - \beta_2)$ 一阶相同：$\kappa = 1/8$ 时是 0.99361 对 0.99375；放大 batch 时后者会变成负数（$\beta_2 = 0.95$、$\kappa\ge20$），$\beta_2^\kappa$ 一直在 0 和 1 之间（本页算的）。
      - **weight decay。** 2505.13738 v2：AdamW 的时间尺度占训练的比例 $B/(\eta\lambda D)$ 在 batch 变时最优值稳定（610M、每个参数 20 个 token 时约 0.21，batch 从 63 到 2016），所以 $\lambda$ 的最优值和 $B$ 成正比，论文说换 batch 时应该调 $\lambda$、不调 $\eta$；超过临界 batch 以后这个最优值开始漂移。时间尺度本身见「AdamW 与 weight decay：解耦、时间尺度与平衡范数」那一页。学习率的预热和衰减见「学习率调度：warmup、余弦、WSD 与 schedule-free」那一页。
      - **梯度累积。** 累积 $k$ 个小 batch 再走一步，在数学上就是 $k$ 倍的 batch，步数和超参都按大 batch 算，还要多存一份累积的梯度。2507.07101 v4 §5 建议用能让吞吐量（或 MFU）最大的最小 batch，除非多卡上有多个模型副本、副本之间的带宽是瓶颈，否则不要用梯度累积。临界 batch 以下，大 batch 省的是步数、不省样本，单卡上累积出来的大 batch 不比小 batch 快（本页的读法）。
      - **追问：换优化器时规则还一样吗？** 2026 年的 2610.08975（3 位作者，只看了摘要）：摘要说，没有哪一条有原则的 Muon 缩放规则在各种训练设定里都一致地管用，即使充分调了超参，语言模型预训练最好的优化器也随 batch 变。摘要说，在一个带噪声的二次模型里，保持效果的 batch 缩放规则因方向而异，一个方向的曲率和噪声之比越大，规则越从平方根变成线性。摘要说，预训练中途把 batch 放大 16 倍时，只在最尖的 0.001% 的方向上保留小 batch 的更新，就能在接下来 8% 的训练里消除最多 59.5% 的 loss 差距，同样大小的随机子空间几乎没用。
  - id: bsz-twobatch
    type: 手撕
    q: 手撕：只用两种 batch 的平均梯度估计 $\lvert G\rvert^2$、$\operatorname{tr}\Sigma$ 和噪声尺度；数据并行时怎样几乎免费地拿到这两种 batch？
    a: |
      - **代码。**

        ```python
        import numpy as np

        def noise_scale_two_batches(g_small, g_big, b_small, b_big):
            n_small = float(np.sum(np.square(g_small)))
            n_big = float(np.sum(np.square(g_big)))
            g2 = (b_big * n_big - b_small * n_small) / (b_big - b_small)
            tr = (n_small - n_big) / (1 / b_small - 1 / b_big)
            return g2, tr

        def ema_noise_scale(g2s, trs, beta=0.999):
            m_g = m_t = 0.0
            out = []
            for g2, tr in zip(g2s, trs):
                m_g = beta * m_g + (1 - beta) * g2
                m_t = beta * m_t + (1 - beta) * tr
                out.append(m_t / m_g)
            return out
        ```

      - **要点。** 1812.06162 附录 A.1 的式 (A.1)：$\mathbb E\lvert G_{\text{est}}\rvert^2 = \lvert G\rvert^2 + \operatorname{tr}\Sigma/B$。两种 batch 各一个方程，解出式 (A.2) 的两个无偏估计；$B_{\text{small}} = 1$、$B_{\text{big}} = n$ 时就是样本方差的 Bessel 修正 $n/(n - 1)$（脚注 11）。数据并行时在梯度跨卡平均之前、之后各算一次范数，$B_{\text{small}}$ 是一张卡上的局部 batch，$B_{\text{big}}$ 是全局 batch，论文说这几乎是免费的。
      - **易错。** 一对 batch 算出的 $\lvert G\rvert^2$ 估计可以是负的；比值不是无偏的（正的 $x$、$y$ 有 $\mathbb E[x/y]\ge\mathbb E[x]/\mathbb E[y]$），论文先对两个量各做一个指数移动平均、调好衰减让它们稳定，再取比值。两个平均用同一个 $\beta$ 时，偏差修正的 $1 - \beta^t$ 在比值里约掉了。噪声尺度和学习率有关，要在调好学习率的运行上测。
      - **怎样验证。** 本页的测试先在一个三个样本的总体上把范数平方换成精确的期望，式 (A.2) 正好解出真值，再枚举全部抽法看期望无偏；然后在固定种子的高斯梯度（$\lvert G\rvert^2 = 0.5$、$\operatorname{tr}\Sigma = 50$、$B_{\text{simple}} = 100$，八张卡各 8 个样本，两万步）上，两个估计的平均离真值不到 4 个标准误差，单次的 $\lvert G\rvert^2$ 估计约 5% 是负的，两个指数移动平均（$\beta = 0.999$）的比值最后是 101.4；在八张卡上的线性回归（每张卡 16 个样本）上，比值是 21.51，按整个数据集算是 20.92。
      - **追问：测到的噪声尺度和临界 batch 对得上吗？** 2026 年的 2611.24331（4 位作者，只看了摘要）：摘要说，它发布了 400 多条梯度噪声尺度的测量轨迹，覆盖 `ResNet` 的图像分类、GPT 的自回归语言建模和 `DiT` 的图像生成，模型从 11M 到 1B，都在 µP 下做了密集的 batch 和学习率扫描。摘要说，梯度噪声尺度表现得像一个一致的「训练温度」，在 µP 下同样的 loss 上随模型大小稳定；摘要说，它和临界 batch 的关系有随任务变的偏差，分类任务上倾向于高估临界 batch，生成任务上倾向于低估，换几种常见的临界 batch 定义时方向一致。
papers:
  - { title: "Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour", arxiv: "1706.02677", year: 2017 }
  - { title: "An Empirical Model of Large-Batch Training", arxiv: "1812.06162", year: 2018 }
  - { title: "Scaling Laws for Neural Language Models", arxiv: "2001.08361", year: 2020 }
  - { title: "Language Models are Few-Shot Learners", arxiv: "2005.14165", year: 2020 }
  - { title: "On the SDEs and Scaling Rules for Adaptive Gradient Algorithms", arxiv: "2205.10287", year: 2022 }
  - { title: "How Does Critical Batch Size Scale in Pre-training?", arxiv: "2410.21676", year: 2024 }
  - { title: "Power Lines: Scaling Laws for Weight Decay and Batch Size in LLM Pre-training", arxiv: "2505.13738", year: 2025 }
  - { title: "Small Batch Size Training for Language Models: When Vanilla SGD Works, and Why Gradient Accumulation Is Wasteful", arxiv: "2507.07101", year: 2025 }
  - { title: "When Do Larger Batches Help Scale LLM Reinforcement Learning?", arxiv: "2608.29296", year: 2026 }
  - { title: "On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability", arxiv: "2608.30320", year: 2026 }
  - { title: "How Does Local Landscape Geometry Evolve in Language Model Pre-Training?", arxiv: "2609.39767", year: 2026 }
  - { title: "The Best Optimizer Depends on Batch Size", arxiv: "2610.08975", year: 2026 }
  - { title: "OpenGNS: An Open Dataset of the Gradient Noise Scale across Vision, Language, and Diffusion Models", arxiv: "2611.24331", year: 2026 }
  - { title: "Critical Sequence Length: A Note on How Document Structure Bounds Gradient-Noise Reduction", arxiv: "2612.03183", year: 2026 }
  - { title: "Critical Batch Size for LLM Policy Optimization", arxiv: "2612.07110", year: 2026 }
related: [lr-schedules, adamw-weight-decay]
reviewed: false
updated: 2026-12-21
---

import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import NoiseScaleExplorer from '@/components/viz/NoiseScaleExplorer';

## 直觉

一个 batch 的梯度是 $B$ 个样本的梯度的平均，期望是真实的梯度 $G$，噪声的方差随 $1/B$ 下降。<mark>梯度噪声尺度是噪声和信号相当时的 batch：batch 比它小时，加倍 batch 差不多能把步数减半、样本几乎不多用；比它大以后，步数减得越来越少，样本数却跟着 batch 涨。到同一个 loss，batch 等于临界 batch 时步数和样本数各是最少的 2 倍。</mark>

1812.06162 从一步 SGD 的二阶展开得到这个量，batch 为 $B$ 时最优步长和一步的下降都是 batch 无穷大时的 $1/(1 + B_{\text{noise}}/B)$。它的分子是噪声、分母是信号，梯度变小时它就变大，所以训练越往后、loss 越低，噪声尺度越大，临界 batch 在训练中常常涨一个数量级以上。它几乎可以免费地测：数据并行时一张卡上的梯度是小 batch，所有卡平均以后是大 batch，两个范数平方就够了。

换 batch 时别的超参也要跟着换。SGD 的最优步长在 batch 远小于噪声尺度时和 batch 成正比，这就是线性规则；Adam 的最优学习率涨得慢，常用平方根规则，实际有时更慢；Adam 的 $\beta_2$ 按 token 数固定半衰期，AdamW 的 weight decay 和 batch 成正比。学习率的预热和衰减见「学习率调度：warmup、余弦、WSD 与 schedule-free」那一页。weight decay 的时间尺度见「AdamW 与 weight decay：解耦、时间尺度与平衡范数」那一页。Adam 的 $\beta_2$ 和 $\epsilon$ 见「SGD、动量与 Adam：偏差修正、ε 与 β₂」那一页。Kaplan 等按临界 batch 修正的算力见「Scaling law：Kaplan、Chinchilla 与怎样拟合」那一页。数据并行时全局 batch 怎样分到各张卡上，见「ZeRO-1/2/3 与 FSDP」那一页。

## 图示

<NoiseScaleExplorer client:visible />

左边是到同一个 loss 时步数和样本数各是最少的几倍，右边是两条换 batch 的学习率规则给的学习率是 SGD 最优步长的几倍，两边都是对数轴；两条规则都从 $B = 64$、学习率取那里的最优步长起放大 batch。默认 batch 和噪声尺度都是 1024，正好在临界点上，步数和样本数都是 2 倍，线性规则是最优步长的 1.88 倍，平方根规则是 0.471 倍。把 batch 拖到 16384，步数只剩 1.0625 倍、样本数是 17 倍，线性规则到了 16.0 倍，平方根规则回到 1.00。噪声尺度切到 4096、batch 放回 1024，步数是 5 倍、样本数 1.25 倍，线性规则只有 1.23 倍。线性规则在 batch 超过噪声尺度加 128 以后就在右边的虚线以上，这一步 loss 的期望不降反升。

<Callout type="warn">

图是示意：临界 batch 取成和噪声尺度相等，只有噪声尺度在训练中不变时才是这样，实际训练里它随 loss 下降而变大；右边是 SGD 在二次近似下的一步，Adam 的最优学习率随 batch 涨得更慢，图里没有画；起点 $B = 64$ 是随手取的，换一个起点，两条规则过 2 倍、回到 1 的位置都会变。

</Callout>

## 推导

**记号。** $\theta$ 是参数，$L(\theta)$ 是 loss（所有样本上的期望），$L_x$ 是一个样本 $x$ 的 loss，$\mathbb E$ 是对抽样的期望。$G = \nabla L(\theta)$ 是真实的梯度，$H$ 是真实的 Hessian，$\Sigma$ 是逐样本梯度 $\nabla L_x$ 的协方差，$\operatorname{tr}$ 是迹。$B$ 是 batch 大小（按样本数，语言模型里常按 token 数），$G_{\text{est}}$ 是一个 batch 的平均梯度。$\varepsilon$ 是 SGD 一步的步长（1812.06162 的写法，不是 Adam 分母里防止除以 0 的 $\epsilon$），$\varepsilon_{\max}$ 是没有噪声时的最优步长，$\varepsilon_{\text{opt}}(B)$ 是 batch 为 $B$ 时的最优步长，$\Delta L$ 是一步的 loss 下降，$c$ 是学习率是最优步长的几倍。$B_{\text{noise}}$ 是梯度噪声尺度，$B_{\text{simple}}$ 是假设 $H$ 是单位阵的倍数时的简化（论文把这两个和临界 batch 写成花体的 $\mathcal B$）。$S$、$E$ 是 batch 为 $B$ 时到同一个 loss 要走的步数和用的样本数（$E = BS$），$S_{\min}$ 是步数的下限（batch 很大时），$E_{\min}$ 是样本数的下限（batch 很小时），$B_{\text{crit}} = E_{\min}/S_{\min}$ 是临界 batch。两种 batch 的估计里 $B_{\text{small}} < B_{\text{big}}$，$G_{B_{\text{small}}}$、$G_{B_{\text{big}}}$ 是两种 batch 的平均梯度，$\lvert\mathcal G\rvert^2$、$\mathcal S$ 是 $\lvert G\rvert^2$、$\operatorname{tr}\Sigma$ 的估计。换 batch 时 $\kappa = B'/B$，$\eta$ 是学习率（SGD 里就是 $\varepsilon$），$B_0$ 是图里两条规则的起点（64）。$\beta_1$、$\beta_2$ 是 Adam 两个矩的衰减率，$\lambda$ 是 weight decay，$D$ 是训练的总 token 数，$1/(\eta\lambda)$ 是 AdamW 的时间尺度（步数），$B/(\eta\lambda D)$ 是它占训练的比例（2505.13738 v2 把这个比例记作 $\tau$，和「AdamW 与 weight decay：解耦、时间尺度与平衡范数」那一页一样）。

**一步的期望。** $\mathbb E[G_{\text{est}}] = G$，协方差是 $\Sigma/B$，所以 $\mathbb E[G_{\text{est}}^\top HG_{\text{est}}] = G^\top HG + \operatorname{tr}(H\Sigma)/B$。二阶展开，走一步 $-\varepsilon G_{\text{est}}$ 以后（1812.06162 式 2.5）：

$$
\begin{aligned}
&\mathbb E[L(\theta - \varepsilon G_{\text{est}})] = L(\theta) - \varepsilon\lvert G\rvert^2 \\
&\quad + \tfrac12\varepsilon^2\Big(G^\top HG + \frac{\operatorname{tr}(H\Sigma)}{B}\Big)
\end{aligned}
$$

对 $\varepsilon$ 求导、令它为 0（式 2.6 到 2.8）：

$$
\begin{aligned}
\varepsilon_{\text{opt}}(B) &= \frac{\varepsilon_{\max}}{1 + B_{\text{noise}}/B} \\
\varepsilon_{\max} &= \frac{\lvert G\rvert^2}{G^\top HG} \\
\Delta L_{\text{opt}}(B) &= \frac{\Delta L_{\max}}{1 + B_{\text{noise}}/B} \\
\Delta L_{\max} &= \frac{\lvert G\rvert^4}{2\,G^\top HG} \\
B_{\text{noise}} &= \frac{\operatorname{tr}(H\Sigma)}{G^\top HG}
\end{aligned}
$$

取 $\varepsilon = c\,\varepsilon_{\text{opt}}$ 代回去，下降是 $c(2 - c)\,\Delta L_{\text{opt}}$（本页推的）：$c = 2$ 时期望不降，再大就升。$H$ 是单位阵的倍数时，$B_{\text{noise}}$ 化成 $B_{\text{simple}}$，它也是梯度的相对噪声（式 2.9、2.10）：

$$
B_{\text{simple}} = \frac{\operatorname{tr}\Sigma}{\lvert G\rvert^2}
$$

$$
\frac{\mathbb E\lvert G_{\text{est}} - G\rvert^2}{\lvert G\rvert^2} = \frac{B_{\text{simple}}}{B}
$$

**步数和样本数。** 一步的下降是 batch 无穷大时的 $1/(1 + B_{\text{noise}}/B)$，所以要取得它一步的进展，要走 $1 + B_{\text{noise}}/B$ 步（附录 D.1）。噪声尺度不变时累加起来是

$$
\begin{aligned}
S &= S_{\min}(1 + B_{\text{noise}}/B) \\
E &= BS = E_{\min}(1 + B/B_{\text{noise}})
\end{aligned}
$$

$$
E_{\min} = B_{\text{noise}}S_{\min}
$$

消去 $B$ 就是式 2.11 和 2.12：

$$
\Big(\frac{S}{S_{\min}} - 1\Big)\Big(\frac{E}{E_{\min}} - 1\Big) = 1
$$

$$
B_{\text{crit}} = \frac{E_{\min}}{S_{\min}}
$$

这里 $B_{\text{crit}} = B_{\text{noise}}$。噪声尺度在训练中变时，论文说 $B_{\text{crit}}\approx B_{\text{noise}}$，后者要按训练过程适当平均。$B = B_{\text{crit}}$ 时两个括号都是 1，步数和样本数各是最少的 2 倍。

**两种 batch 的估计。** 附录 A.1 的式 (A.1) 是 $\mathbb E\lvert G_{\text{est}}\rvert^2 = \lvert G\rvert^2 + \operatorname{tr}\Sigma/B$。两种 batch 各一个方程，解出式 (A.2)：

$$
\begin{aligned}
\lvert\mathcal G\rvert^2 &= \frac{B_{\text{big}}\lvert G_{B_{\text{big}}}\rvert^2 - B_{\text{small}}\lvert G_{B_{\text{small}}}\rvert^2}{B_{\text{big}} - B_{\text{small}}} \\
\mathcal S &= \frac{\lvert G_{B_{\text{small}}}\rvert^2 - \lvert G_{B_{\text{big}}}\rvert^2}{1/B_{\text{small}} - 1/B_{\text{big}}}
\end{aligned}
$$

两个估计都是无偏的，比值 $\mathcal S/\lvert\mathcal G\rvert^2$ 不是，论文先各做一个指数移动平均再取比值。

**换 batch 时的学习率。** 从 $B_0$ 的最优步长出发，线性规则给 $\varepsilon_{\text{opt}}(B_0)\,B/B_0$，平方根规则给 $\varepsilon_{\text{opt}}(B_0)\sqrt{B/B_0}$。各除以 $\varepsilon_{\text{opt}}(B)$，就是图右边的两条线：

$$
c_{\text{lin}} = \frac{B + B_{\text{noise}}}{B_0 + B_{\text{noise}}}
$$

$$
c_{\text{sqrt}} = \sqrt{\frac{B_0}{B}}\cdot\frac{B + B_{\text{noise}}}{B_0 + B_{\text{noise}}}
$$

$c_{\text{lin}}$ 随 $B$ 一直涨，$B = B_{\text{noise}} + 2B_0$ 时正好是 2。$c_{\text{sqrt}}$ 在对数轴上以 $B_{\text{noise}}$ 为中心对称，在 $B_{\text{noise}}$ 处最小，是 $2\sqrt{B_0B_{\text{noise}}}/(B_0 + B_{\text{noise}})$，到 $B_{\text{noise}}^2/B_0$ 才回到 1（这几条都是本页推的）。Adam 的平方根规则（2205.10287 v3 的定义 5.2）和固定半衰期的 $\beta_2$（2507.07101 v4 式 2）是：

$$
\begin{aligned}
\eta' &= \eta\sqrt\kappa,\quad \epsilon' = \epsilon/\sqrt\kappa \\
\beta_i' &= 1 - \kappa(1 - \beta_i)\quad(i = 1, 2) \\
\beta_2^* &= \beta_2^{\kappa}
\end{aligned}
$$

两种 $\beta_2$ 在 $1 - \beta_2$ 很小时一阶相同。AdamW 的比例 $B/(\eta\lambda D)$ 保持不变时，$\eta$、$D$ 固定，$\lambda$ 就和 $B$ 成正比（2505.13738 v2）。

## 手撕

NumPy，本页的手撕题。`noise_scale_two_batches` 用两种 batch 的平均梯度解出 $\lvert G\rvert^2$ 和 $\operatorname{tr}\Sigma$ 的无偏估计，`ema_noise_scale` 对两个估计各做一个指数移动平均再取比值，`b_simple` 在手里有逐样本梯度时直接算，`steps_examples` 是式 2.11 的步数和样本数，`scale_lr` 是线性规则和平方根规则，`beta2_for_batch` 是 2507.07101 v4 式 2。守卫用到文件开头的 `_check_two`、`_check_pos`、`_check_rows` 和文件后面的 `_check_ema`（两个梯度形状一样、不能是空的、只收有限数，batch 是整数而且 $1\le B_{\text{small}} < B_{\text{big}}$，逐样本的梯度是行数大于 1 的二维数组，batch、噪声尺度、学习率是正的有限数，$\beta_2$ 在 0 和 1 之间，$\beta$ 在 $[0, 1)$ 里）。文件后面还有 `b_noise`（式 2.8）和 `sgd_progress`（$c(2 - c)$），测试用它们核对推导；只用 `numpy`、`math` 和标准库的 `numbers`、`decimal`（守卫判断数和打印数时用）。

<AnnotatedCode src="optimization/noise_scale.py" region="main" />

测试（`solutions/optimization/test_noise_scale.py`）核对：在一个三个样本的总体上把两种 batch 的范数平方换成精确的期望，式 (A.2) 正好解出 $\lvert G\rvert^2 = 2$ 和 $\operatorname{tr}\Sigma = 26/3$；数据并行时（小 batch 是第一张卡的）枚举全部抽法，两个估计的期望正好是真值，单次的 $\lvert G\rvert^2$ 估计可以是负的；固定种子的高斯梯度（八张卡各 8 个样本，两万步）和线性回归（八张卡各 16 个样本，三千步）上，平均离真值不到 4 个标准误差，两个指数移动平均的比值接近 $B_{\text{simple}}$；`b_simple` 和 `np.cov` 一样，$B_{\text{small}} = 1$、$B_{\text{big}} = n$ 时就是 Bessel 修正；一个二次的逐样本 loss 上枚举出的期望 loss 就是式 2.5，最优步长是式 2.6，取它的 $c$ 倍时下降是 $c(2 - c)$ 倍，$H$ 是单位阵的倍数时 $B_{\text{noise}} = B_{\text{simple}}$；步数和样本数满足式 2.11，临界 batch 上都是 2；两条规则（1706.02677 的 3.2）和 $\beta_2$ 的半衰期（0.9999、0.99361）；守卫的两侧，不改调用者的数组；图的孪生和 `src/lib/noise-scale.ts` 的读数逐个对上，守卫和错误信息一样；计算题里的数。
````

对比题 `bsz-compare` 是看图的题（答案以「**在图上看。**」开头），读数和 Task 3 的单元测试一样。2026 年 6 月以后的七篇（2608.29296、2608.30320、2609.39767、2610.08975、2611.24331、2612.03183、2612.07110）只在答案的追问里，都写了只看了摘要和作者数。「推导」的「**记号。**」写明 SGD 的步长 $\varepsilon$ 是 1812.06162 的写法、不是 Adam 分母里的 $\epsilon$，论文的花体 $\mathcal B$ 本页写成 $B_{\text{noise}}$、$B_{\text{simple}}$、$B_{\text{crit}}$；AdamW 的时间尺度照 adamw-weight-decay 写成 $1/(\eta\lambda)$，比例 $B/(\eta\lambda D)$ 写全（2505.13738 把比例记作 $\tau$）。本页的 $c$ 是学习率是最优步长的几倍，$D$ 是总 token 数，$L$ 是 loss，和 lr-schedules、hyperparameter-transfer 的同一个字母意思不同，各页的「记号」各自定义。「推导」里并排的两个式子拆成了两个 `$$`（不用 `\qquad`）。

- [ ] **Step 9: lr-schedules、adamw-weight-decay、两个 spec、README**

先建页面再改两页的 `related`：`related` 要指向已有的页面，而且必须双向，构建才过。

`src/content/topics/optimization/lr-schedules.mdx`，frontmatter 的 related（Task 2 写的），加上本页：

原文：

```yaml
related: [adamw-weight-decay, sgd-momentum-adam]
```

改成：

```yaml
related: [adamw-weight-decay, batch-size-noise-scale, sgd-momentum-adam]
```

`src/content/topics/optimization/lr-schedules.mdx`，「直觉」最后一段的最后一句（Task 2 写的），后面接一句指向本页：

原文：

```markdown
Adam 的偏差修正和二次函数上的梯度下降，见「SGD、动量与 Adam：偏差修正、ε 与 β₂」那一页。
```

改成：

```markdown
Adam 的偏差修正和二次函数上的梯度下降，见「SGD、动量与 Adam：偏差修正、ε 与 β₂」那一页。换 batch 时学习率、β₂ 和 weight decay 怎样跟着变、临界 batch 是什么，见「Batch 大小与梯度噪声尺度：临界 batch 与换 batch 的规则」那一页。
```

`src/content/topics/optimization/adamw-weight-decay.mdx`，frontmatter 的 related（Task 2 改过），加上本页：

原文：

```yaml
related: [sgd-momentum-adam, lion-sign-descent, muon, lr-schedules]
```

改成：

```yaml
related: [sgd-momentum-adam, lion-sign-descent, muon, lr-schedules, batch-size-noise-scale]
```

`src/content/topics/optimization/adamw-weight-decay.mdx`，「为什么说 AdamW 的权重是最近各步更新的指数移动平均？」那道题「时间尺度。」一条的最后一句（14a 写的），后面接一句指向本页：

原文：

```markdown
学习率衰减时它跟着变，论文按峰值学习率算，§2.2 脚注 1）。
```

改成：

```markdown
学习率衰减时它跟着变，论文按峰值学习率算，§2.2 脚注 1）。batch 变时怎样让这个比例不变、weight decay 为什么跟 batch 成正比，见「Batch 大小与梯度噪声尺度：临界 batch 与换 batch 的规则」那一页。
```

`tests/e2e/lr-schedules.spec.ts`，related 的钉（Task 2 写的）：

原文：

```ts
expect(related).toEqual(['adamw-weight-decay', 'sgd-momentum-adam']);
```

改成：

```ts
expect(related).toEqual(['adamw-weight-decay', 'batch-size-noise-scale', 'sgd-momentum-adam']);
```

`tests/e2e/lr-schedules.spec.ts`，首页卡片的钉移到 batch-size-noise-scale.spec.ts：

原文：

```ts
  // 首页的「优化器与训练动态」卡片：7 个知识点、38 道题
  await page.goto('');
  await expect(page.locator('a[data-module="optimization"]')).toContainText('7 个知识点 · 38 题');
```

改成：

```ts

```

`tests/e2e/adamw-weight-decay.spec.ts`，related 的钉（Task 2 改过）：

原文：

```ts
expect(related).toEqual(['sgd-momentum-adam', 'lion-sign-descent', 'muon', 'lr-schedules']);
```

改成：

```ts
expect(related).toEqual(['sgd-momentum-adam', 'lion-sign-descent', 'muon', 'lr-schedules', 'batch-size-noise-scale']);
```

`README.md`，高亮 key 的列表，接在 lr-schedules 那一条后面：

原文：

```markdown
常数的两条线和第一行读数，代码里没有对应的行）；
```

改成：

```markdown
常数的两条线和第一行读数，代码里没有对应的行）；batch-size-noise-scale 的 `steps`、`samples`（左边的两条线和它们的点、第一、二行读数，对 `noise_scale.py` 里 `steps_examples` 的两行）、`crit`（左边临界点的圈、右边的竖线和第三行读数，没有代码）、`lin`、`sqrt`（右边的两条线和它们的点、第四、五行读数，对 `scale_lr` 的两个 return）；
```

`README.md`，手撕解法的列表，接在 optimization/schedules.py 那一条后面：

原文：

```markdown
、`position-encoding/absolute_position.py`（NumPy
```

改成：

```markdown
、`optimization/noise_scale.py`（NumPy，batch-size-noise-scale 的手撕题；两种 batch 的平均梯度解出 |G|² 和 tr Σ 的无偏估计（1812.06162 v1 附录 A.1 的式 (A.2)），两个估计各做指数移动平均再取比值，逐样本梯度上的 B_simple（除以 n − 1），式 (2.11) 的步数和样本数，线性规则和平方根规则，2507.07101 v4 式 (2) 的 β₂，式 (2.8) 的 B_noise 和一步下降的比例 c(2 − c)，以及图的孪生。测试核对精确的期望正好解出真值，三个样本的总体上枚举全部抽法时两个估计无偏（单次的 |G|² 估计可以是负的），固定种子的高斯梯度和八张卡上的线性回归里平均落在 4 个标准误差以内、两个指数移动平均的比值接近 B_simple，`np.cov` 和 Bessel 修正，二次的逐样本 loss 上枚举出的期望 loss 就是式 (2.5)、最优步长是式 (2.6)、H 是单位阵的倍数时 B_noise = B_simple，两条规则（1706.02677 的 3.2）和 β₂ 的半衰期（0.9999、0.99361），守卫的两侧（`np.True_` 也拒绝），不改调用者的数组，图的孪生和 `src/lib/noise-scale.ts`、`tests/unit/noise-scale.test.tsx` 的表逐个对上，计算题和对比题里的数）、`position-encoding/absolute_position.py`（NumPy
```

- [ ] **Step 10: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/batch-size-noise-scale.spec.ts tests/e2e/lr-schedules.spec.ts tests/e2e/adamw-weight-decay.spec.ts`
Expected：`136 page(s) built`；`36 passed`，0 failed（本页的 spec 是 `12 passed`）。

E2E 也要抓得住典型的错误。每次只做一处修改，`npm run build` 后跑 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/batch-size-noise-scale.spec.ts`，看到失败后恢复（先 `cp` 到 `.superpowers/sdd/14c-logs/bak/`，看完 `cp` 回来，再 `cmp`）；最后一条改完恢复以后再 `npm run build` 一次：

1. `<NoiseScalePlot bi={b} ni={n} />` 改成 `<NoiseScalePlot bi={b} ni={BN_INIT.n} />`（`src/components/viz/NoiseScaleExplorer.tsx`，图不跟噪声尺度的滑块走；两个滑块读反时档的序号越界，构建就失败）：`2 failed`
2. `{ key: 'b', label: 'batch B', min` 改成 `{ key: 'b', label: 'batch', min`（`src/components/viz/NoiseScaleExplorer.tsx`，滑块的名字改了）：`4 failed`
3. `initial: BN_INIT.b, format` 改成 `initial: BN_INIT.b + 1, format`（`src/components/viz/NoiseScaleExplorer.tsx`，batch 从 2048 起）：`2 failed`
4. `format: (v: number) => String(BN_BATCHES[v]) }` 改成 `format: (v: number) => String(v) }`（`src/components/viz/NoiseScaleExplorer.tsx`，batch 的取值写成档的序号）：`2 failed`
5. `{'\u00a0倍；B 超过 '}` 改成 `{' 倍；B 超过 '}`（`src/components/viz/NoiseScaleExplorer.tsx`，读数里用普通的空格）：`2 failed`
6. `<p className="bnx__row-read" data-hl="lin">` 改成 `<p className="bnx__row-read" data-hl="sqrt">`（`src/components/viz/NoiseScaleExplorer.tsx`，线性规则的读数行挂了平方根规则的 key）：`4 failed`
7. `  LEGEND_Y2: 205,` 改成 `  LEGEND_Y2: 193,`（`src/lib/noise-scale.ts`，第二行图例压住第一行）：`2 failed`
8. `  NAME_Y: 169,` 改成 `  NAME_Y: 160,`（`src/lib/noise-scale.ts`，横轴的名字压住刻度）：`2 failed`
9. `.viz-svg [data-hl-on] .bnx__curve, .viz-svg [data-hl-on] .bnx__ring, .viz-svg [data-hl-on] .bnx__critline { stroke: var(--link-hl); stroke-width: 2.5px; }` 改成 `.viz-svg [data-hl-on] .bnx__curve, .viz-svg [data-hl-on] .bnx__ring, .viz-svg [data-hl-on] .bnx__critline { stroke-width: 2.5px; }`（`src/styles/viz.css`，点亮时线不换色，和平时的颜色一样）：`2 failed`
10. `.viz-svg [data-hl-on] .bnx__dot { fill: var(--link-hl); stroke: var(--text); stroke-width: 1px; }` 改成 `.viz-svg [data-hl-on] .bnx__dot { fill: var(--link-hl); stroke: var(--surface); stroke-width: 1px; }`（`src/styles/viz.css`，点亮的点描边不变）：`2 failed`
11. `.viz-svg .bnx__hitline, .viz-svg [data-hl-on] .bnx__hitline { fill: none; stroke: transparent; stroke-width: 12px; stroke-linecap: round; pointer-events: stroke; }` 改成 `.viz-svg .bnx__hitline, .viz-svg [data-hl-on] .bnx__hitline { fill: none; stroke: transparent; stroke-width: 12px; pointer-events: stroke; }`（`src/styles/viz.css`，热区没有圆头）：`2 failed`
12. `.viz-svg .bnx__hitline, .viz-svg [data-hl-on] .bnx__hitline { fill: none; stroke: transparent; stroke-width: 12px; stroke-linecap: round; pointer-events: stroke; }` 改成 `.viz-svg .bnx__hitline, .viz-svg [data-hl-on] .bnx__hitline { fill: none; stroke: transparent; stroke-width: 12px; stroke-linecap: round; pointer-events: none; }`（`src/styles/viz.css`，透明的粗线不接指针）：`4 failed`
13. `.viz-svg .bnx__hitring, .viz-svg [data-hl-on] .bnx__hitring { fill: transparent; stroke: none; pointer-events: all; }` 改成 `.viz-svg .bnx__hitring, .viz-svg [data-hl-on] .bnx__hitring { fill: transparent; stroke: none; pointer-events: none; }`（`src/styles/viz.css`，临界点的圈不接指针）：`4 failed`
14. `.bnx__row-read[data-hl-on] { background:` 改成 `.bnx__row-read[data-hl-off] { background:`（`src/styles/viz.css`，读数行点亮时没有底色）：`2 failed`
15. `.bnx__curve--sqrt { stroke: var(--viz-latent); stroke-dasharray: 4 3; }` 改成 `.bnx__curve--sqrt { stroke: var(--viz-latent); }`（`src/styles/viz.css`，平方根规则不是虚线，和样本数的线分不开）：`2 failed`
16. `.bnx__curve--lin { stroke: var(--ok); }` 改成 `.bnx__curve--lin { stroke: var(--accent); }`（`src/styles/viz.css`，线性规则和步数同色）：`2 failed`
17. `html[data-hl-active] .viz-svg .bnx__pair--now, html[data-hl-active] .viz-svg .bnx__pair--opt, html[data-hl-active] .viz-svg .bnx__pair--twice { opacity: 0.25; }` 改成 `html[data-hl-active] .viz-svg .bnx__pair--now, html[data-hl-active] .viz-svg .bnx__pair--opt { opacity: 0.25; }`（`src/styles/viz.css`，「2 倍」一对点亮时不变淡）：`4 failed`
18. `html[data-hl-active]:not(:has(.bnx__set--crit[data-hl-on])) .viz-svg .bnx__pair--crit { opacity: 0.25; }` 改成 `html[data-hl-active]:not(:has(.bnx__set--lin[data-hl-on])) .viz-svg .bnx__pair--crit { opacity: 0.25; }`（`src/styles/viz.css`，临界 batch 一对跟着线性规则变淡）：`4 failed`
19. `return lr * b_new / b_old  # @hl:lin` 改成 `return lr * b_new / b_old`（`solutions/optimization/noise_scale.py`，线性规则那一行没有挂 key）：`4 failed`
20. `    # ⚠️ 只有一对 batch 时 g2 可以是负的` 改成 `    # 只有一对 batch 时 g2 可以是负的`（`solutions/optimization/noise_scale.py`，易错点变成普通注释）：`2 failed`
21. `读数说 B 超过 1152 时线性规则就过了 2 倍` 改成 `读数说 B 超过 1153 时线性规则就过了 2 倍`（`src/content/topics/optimization/batch-size-noise-scale.mdx`，对比题里的数）：`2 failed`
22. `  - { value: "13%", label:` 改成 `  - { value: "12%", label:`（`src/content/topics/optimization/batch-size-noise-scale.mdx`，速览的数）：`2 failed`
23. `    type: 开放` 改成 `    type: 概念`（`src/content/topics/optimization/batch-size-noise-scale.mdx`，题型）：`2 failed`
24. `related: [lr-schedules, adamw-weight-decay]` 改成 `related: [adamw-weight-decay, lr-schedules]`（`src/content/topics/optimization/batch-size-noise-scale.mdx`，related 的次序）：`2 failed`
25. `数据并行时全局 batch 怎样分到各张卡上，见` 改成 `数据并行时全局 batch 怎样分到各张卡上（2610.08975），见`（`src/content/topics/optimization/batch-size-noise-scale.mdx`，2026 年 6 月以后的论文进了正文）：`2 failed`
26. `weight decay 为什么跟 batch 成正比，见` 改成 `weight decay 为什么和 batch 成正比，见`（`src/content/topics/optimization/adamw-weight-decay.mdx`，adamw-weight-decay 指过来的那句改了字）：`2 failed`

这些是 brief 点名的图的错（图不跟噪声尺度的滑块走、滑块的名字、初值和每一档的写法、读数里少了不断行的空格、读数行挂错 key、第二行图例压住第一行、横轴的名字压住刻度、点亮时的线和点和平时一样、感应线没有圆头或不接指针、圈不接指针、读数行没有底色、两条规则的颜色和虚线、图例不按组变淡），以及代码里挂的 key 和易错点、对比题和速览里的数、题型、`related` 的次序、2026 年 6 月以后的论文进了正文、adamw-weight-decay 指过来的那句。两个滑块读反时档的序号越界，组件的守卫报错、构建就失败，所以第 1 条改的是图不跟噪声尺度的滑块走。读数里的 `\u00a0` 由第一个测试用 `textContent` 逐字核对（`toHaveText` 用字符串比时会把它折成普通空格，只用 `toHaveText` 时第 5 条查不出来）。每条恢复以后 `cmp` 都一样。

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  149 passed (149)`、`Tests  1489 passed (1489)`（和 Task 3 一样）；pytest `1336 passed`（多了 `test_noise_scale.py` 的 22 个）；`136 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（没有这个 venv 就跳过）
Expected：`1336 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1848 passed`、`12 skipped`（比 Task 3 多 14 个：本页 spec 的 12 个和 `samples.spec.ts` 按页面生成的 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 204、对比 117、计算 108、开放 117、手撕 89，共 635 题（多了本页的 6 道）。

Run: `python3 -c 'import re;s=open("dist/index.html",encoding="utf-8").read();t=re.sub(r"<[^>]+>"," ",s);t=re.sub(r"\s+"," ",t);[print(m) for m in re.findall(r"(优化器与训练动态|位置编码|手撕代码) (\d+ 个知识点 · \d+ 题|待补充)",t)]'`
Expected：`('优化器与训练动态', '8 个知识点 · 44 题')`、`('位置编码', '7 个知识点 · 40 题')`、`('手撕代码', '111 个知识点 · 94 题')`。

Run: `command grep -n "缩小\|少了*[ 0-9.]*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少\|乘以\|单作者\|省了*[ 0-9.]*倍\|慢了*[ 0-9.]*倍" src/content/topics/optimization/batch-size-noise-scale.mdx solutions/optimization/noise_scale.py solutions/optimization/test_noise_scale.py tests/e2e/batch-size-noise-scale.spec.ts`
Expected：没有输出。（「少」「省」「慢」后面只查紧跟着数和「倍」的写法：本页的「最少的 2 倍」「步数少了 60%」「涨得更慢……过 2 倍」都不是要查的「少 N 倍」。）

Run: `command grep -n '@step:[0-9]* .*：' solutions/optimization/noise_scale.py`
Expected：没有输出。

本页按 id 引用的论文都在 `papers` 里，`papers` 里的每一篇正文都引到了，2026 年 6 月以后的 id 只出现在答案里：

```bash
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))))' src/content/topics/optimization/batch-size-noise-scale.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' src/content/topics/optimization/batch-size-noise-scale.mdx
```

Expected：`batch-size-noise-scale.mdx [] []`，第二行 `[]`。

每句话最多一个全角冒号：

Run: `python3 .superpowers/sdd/10c-logs/colons.py src/content/topics/optimization/batch-size-noise-scale.mdx src/content/topics/optimization/lr-schedules.mdx src/content/topics/optimization/adamw-weight-decay.mdx solutions/optimization/noise_scale.py solutions/optimization/test_noise_scale.py`
Expected：没有输出。

- [ ] **Step 12: 量公式、代码块和图**

起预览：`npx astro preview --port 4399 --host 127.0.0.1`（用 `lsof -nP -t -iTCP:4399 -sTCP:LISTEN` 找到监听的 PID，`ps -o command= -p <PID>` 确认是本仓库的 `astro preview`）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs optimization/batch-size-noise-scale/ optimization/lr-schedules/ optimization/adamw-weight-decay/; done`
Expected：两种配色一样。本页 `tables=[] displays=12 cut=0 minDisplaySlack=467 pageOverflow=0`，390 下 `pageOverflow=0 scrollingDisplays=0`；lr-schedules（`displays=5 cut=0 minDisplaySlack=468`）、adamw-weight-decay（`displays=4 cut=0 minDisplaySlack=473`）和 Task 2 以后一样，390 下都是 `pageOverflow=0 scrollingDisplays=0`（加的句子里没有式子）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs optimization/batch-size-noise-scale/ optimization/lr-schedules/ optimization/adamw-weight-decay/ optimization/`
Expected：1280 下四页都是 `scrollingPre=[] scrollingAc=[]`。390 下本页的 AnnotatedCode 在自己的框里多出 265px、手撕题答案里的代码块多出 254px，lr-schedules（179、293px）、adamw-weight-decay（193、309px）和以前一样，不算问题（D62）；模块页是 `scrollingPre=[] scrollingAc=[]`。

Run: `ORIGIN=http://127.0.0.1:4399/ ALL=1 node .superpowers/sdd/14c-logs/scripts/slack390all.mjs optimization/batch-size-noise-scale/`
Expected：`displays=12 min390=57`，十二个式子的余量依次是 93、135、232、158、98、206、119、246、57、204、136、100px，没有 `LOW` 行。最窄的是两种 batch 解出 $\lvert G\rvert^2$ 的一行。一步的期望（式 2.5）在 $\lvert G\rvert^2$ 后面断行、第二行缩进一个 `\quad`；$\varepsilon_{\text{opt}}$、$\varepsilon_{\max}$、$\Delta L_{\text{opt}}$、$\Delta L_{\max}$、$B_{\text{noise}}$ 各占一行；$E_{\min} = B_{\text{noise}}S_{\min}$ 另起一个 `$$`。三处写成一行时 390 下各多出 132、53、77px。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/14c-logs/scripts/svgfit.mjs figure.viz-explorable optimization/batch-size-noise-scale/`
Expected：`[1280] optimization/batch-size-noise-scale/ texts=32 pageOverflow=0 svgWidth=704` 和 `[390] optimization/batch-size-noise-scale/ texts=32 pageOverflow=0 svgWidth=294`，下面没有别的行（别的设定下有没有字出框、压住，由 spec 的第四个测试查）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/14c-logs/scripts/sliderw.mjs optimization/batch-size-noise-scale/`
Expected：「batch B」「噪声尺度」390 下都是 320px、480 下 410px、600 下 256px；601 下 402、395px，700 下 501、494px；800、900、1280、1600 下 227、220px；1024 下 215、208px。两条的名字高度都是 23px（一行）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/14c-logs/scripts/valw.mjs optimization/batch-size-noise-scale/`
Expected：两个滑块在两端的取值都在格子里、只占一行，「64」16.4px、「16384」41px、「256」24.6px、「4096」32.8px；601 和 1280 下取值列是默认的 4.5em（61px），390 下取值列跟着字走，每一项都是 `over=0 lines=1.7`。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/14c-logs/scripts/acwide.mjs optimization/batch-size-noise-scale/`
Expected：一个代码框，`"cw": 758`、`"sw": 758`（不滚动），`"wide": []`。`b_simple` 的守卫放在 region 外的 `_check_rows` 里，`ema_noise_scale` 那一行的注释写短，就是为了这一条（守卫的整句写在 region 里时 851px，带 💡 的那一行 756px，1280 下多出 107px）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/14c-logs/scripts/inlinew.mjs optimization/batch-size-noise-scale/ optimization/lr-schedules/ optimization/adamw-weight-decay/`
Expected：390 下展开全部答案，三页都是 `overflowing=0`（本页最宽的行内式子 303px，框 350px）。

量完按 PID 停掉预览，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 人工看一遍**

1280 和 390、亮色和暗色各看一遍：左边是步数（主色）和样本数（紫色）各是最少的几倍，两条线在 $B$ 等于噪声尺度、纵坐标 2 的地方相交，那里有一个圈；右边是线性规则（绿色）和平方根规则（紫色虚线）的学习率是最优步长的几倍，1 倍是灰的实线、2 倍是灰的虚线，噪声尺度上有一条和圈同色的竖的虚线；两边当前 $B$ 是灰的点线。默认（$B = 1024$、噪声尺度 1024）五行读数是 2、2、1024、1.88（过 2 倍的 batch 1152）、0.471。把 batch 拖到 16384、噪声尺度拖到 256，样本数是 65 倍、线性规则 52.0 倍、平方根规则 3.25 倍；噪声尺度拖到 4096，线性规则要到 4224 才过 2 倍。指着代码里挂了 key 的四行，图里对应的线、点和读数行亮起来；指着一条线，它和它的点变成 2.5px 的高亮色、读数行有底色，别的图例变淡；指着圈，圈和右边的竖线一起亮。390 下两个滑块各占一行，名字和取值都只占一行，两行图例不压住横轴的名字，读数不出框。「推导」一节的式子在 390 下不滚动。

- [ ] **Step 14: 提交**

```bash
git add solutions/optimization/noise_scale.py solutions/optimization/test_noise_scale.py src/content/topics/optimization/batch-size-noise-scale.mdx tests/e2e/batch-size-noise-scale.spec.ts src/content/topics/optimization/lr-schedules.mdx src/content/topics/optimization/adamw-weight-decay.mdx tests/e2e/lr-schedules.spec.ts tests/e2e/adamw-weight-decay.spec.ts README.md
git commit -m "feat: batch-size-noise-scale topic, the eighth page of the optimization module, with the gradient noise scale as 1812.06162 v1 writes it (eq. 2.8's B_noise = tr(H Sigma)/(G^T H G), the optimal SGD step and decrease both 1/(1 + B_noise/B) of the infinite-batch ones, c(2 - c) of the best decrease at c times the optimal step so no expected decrease at 2, B_simple = tr Sigma/|G|^2 when H is a multiple of the identity and the relative gradient noise B_simple/B), the step-example trade-off (eq. 2.11's (S/S_min - 1)(E/E_min - 1) = 1, B_crit = E_min/S_min, 2 times the minimum steps and examples at B_crit, B_crit = B_noise for a constant noise scale in appendix D.1), appendix A.1's two-batch estimator (E|G_est|^2 = |G|^2 + tr Sigma/B, eq. A.2's two unbiased estimates almost free under data parallelism, a single |G|^2 estimate possibly negative, the ratio biased so each is averaged first), the noise scale growing by an order of magnitude or more as the loss falls (from 20 on SVHN to over ten million), Kaplan et al.'s critical batch doubling for every 13% of loss (2001.08361 figure 10), 2410.21676 v4 and 2505.13738 v2 with the critical batch set mainly by the data, the batch-scaling rules (1706.02677 v2's linear rule with 5 epochs of warmup from 0.1 to 3.2 at 8k, 2205.10287 v3's square-root rule for Adam with beta_1, beta_2 and epsilon, 2507.07101 v4's fixed beta_2 half-life in tokens, 0.95 at 512 becoming 0.9999 at 1, and its advice against gradient accumulation, 2505.13738 v2's B/(eta lambda D) with lambda proportional to B), and seven 2026 papers only in answers (2608.29296, 2608.30320, 2609.39767, 2610.08975, 2611.24331, 2612.03183, 2612.07110); NoiseScaleExplorer in the figure section with a warning that it is SGD's model with B_crit taken as B_noise, the figure-anchored compare question (1.88 and 0.471 at the default, 1152 for the linear rule's 2x, 2.82 and 16.0 at 2048 and 16384, 52.0 and 3.25 at 16384 and 256, 1.97 and 0.246 at 4096 and 4096, 4224), and a NumPy solution noise_scale_two_batches, ema_noise_scale, b_simple, steps_examples, scale_lr and beta2_for_batch tested on exact expectations over a three-example population (|G|^2 = 2, tr Sigma = 26/3), every draw enumerated for unbiasedness, fixed-seed Gaussian gradients and linear regression on eight workers within 4 standard errors, np.cov and the Bessel correction, eq. 2.5's expected loss and eq. 2.6's optimal step enumerated on a quadratic per-example loss, B_noise = B_simple for H a multiple of the identity, the two rules and the beta_2 half-life (0.9999, 0.99361), the guards on both sides with np.True_, no in-place changes, the figure twins equal to src/lib/noise-scale.ts and its unit test's table at all 27 settings with the same guard messages, and the calc answer's numbers (30 mutations killed on both Pythons), and E2E checking both ends of both sliders with the values inside their columns, the readout rows, code lines, curves and the ring lighting each other with the legend pairs dimming by group, the colours, dashes, round-capped hit lines and lit strokes in both themes, no stray labels at the four corners and the default, and the answers' numbers (through the KaTeX annotation where they are formulas; 26 E2E mutations killed); lr-schedules' intuition and adamw-weight-decay's time-scale answer point here and list it as related, the module page lists eight pages and the home tile reads 8 topics and 44 questions, README lists the keys and the solution (Vitest 149 files / 1489, pytest 1336, 136 pages)"
```

---

### Task 5: hyperparameter-transfer 知识点（表格、可选的解法），优化器模块的第九页；lr-schedules、batch-size-noise-scale、adamw-weight-decay、muon、scaling-laws、instruction-tuning、rl-scaling 指过来

**推荐模型：** standard（解法、测试、页面、spec 照抄；四页的 `related` 和「直觉」各一句、三页正文各一句、四个已有 spec 五处、README 一处各按原文替换）

**Files:**
- Create: `solutions/optimization/mup_lr.py`、`solutions/optimization/test_mup_lr.py`、`src/content/topics/optimization/hyperparameter-transfer.mdx`、`tests/e2e/hyperparameter-transfer.spec.ts`
- Modify: `src/content/topics/pretraining/scaling-laws.mdx`（正文约 120 行的一句）、`src/content/topics/sft-peft/instruction-tuning.mdx`（正文约 100 行的一句）、`src/content/topics/alignment-rl/rl-scaling.mdx`（第 65 行，答案里的一句）、`src/content/topics/optimization/adamw-weight-decay.mdx`、`src/content/topics/optimization/muon.mdx`、`src/content/topics/optimization/lr-schedules.mdx`、`src/content/topics/optimization/batch-size-noise-scale.mdx`（这四页各是 `related` 和「直觉」里的一句）、`tests/e2e/adamw-weight-decay.spec.ts`、`tests/e2e/muon.spec.ts`、`tests/e2e/lr-schedules.spec.ts`（`related` 的断言）、`tests/e2e/batch-size-noise-scale.spec.ts`（`related` 的断言，去掉首页卡片的断言）、`README.md`（解法清单）

**Interfaces:**
- Consumes：`Compare`（和 zero-fsdp 一样五列，没有 board）；Task 2、Task 4 的两页、它们的 `related`、「直觉」最后一句和 spec；adamw-weight-decay 的 `related` 和「直觉」最后一句（Task 2、Task 4 改过），muon 的 `related` 和「直觉」第三段，scaling-laws、instruction-tuning、rl-scaling 的三句原文（见「依赖已有页面的原文」）；14a、14b 的解法里的 `_num`、`_js`（照着各写一份，不 import）。
- Produces：
  - `solutions/optimization/mup_lr.py`（NumPy，可选，本页没有手撕题；测试用 CPU 上的 `torch`）：region 里的 `depth_scaling(m_L, alpha)`（残差分支的乘子 $m_L^{-\alpha}$ 和隐藏层学习率的倍数 $m_L^{\alpha-1}$）、`rules(param, m_w, m_L=1.0)`（`param` 是 `'sp'`、`'mup'`、`'completep'`，返回各层的学习率、初始化方差、输出层的乘子和残差分支的乘子相对基准的倍数）、`weight_decay_for(ratio, B, eta, D)`（比例 $B/(\eta\lambda D)$ 定了时的 $\lambda$）、`coord_check(param, widths=WIDTHS, steps=3, lr=1e-2, seed=0, base=64)`（三层 MLP 上的坐标检查）；region 外的 `adam_lrs`、`timescale_ratio`、`power_lines_ratio`、`deepseek_optimum`、`deepseek_flops_per_token` 和守卫，测试用它们核对计算题和答案里的数。
  - 页面 `optimization/hyperparameter-transfer`：标题「超参怎样随规模迁移：μP、深度与 token 数」，`order: 9`，5 道题 `hpxfer-drift`（概念）、`hpxfer-derive`（概念）、`hpxfer-calc`（计算）、`hpxfer-compare`（对比）、`hpxfer-plan`（开放），没有手撕题，正文有「手撕」一节（卡片写「含手撕」）；`related: [adamw-weight-decay, muon, lr-schedules, batch-size-noise-scale]`。
  - 四页的 `related` 各加本页：adamw-weight-decay 末尾（共 6 个），muon 末尾（共 4 个），lr-schedules 在 batch-size-noise-scale 和 sgd-momentum-adam 之间（共 4 个），batch-size-noise-scale 末尾（共 3 个）；四页的「直觉」各接一句指向本页。scaling-laws、instruction-tuning 的两句「本页不展开」「留给以后讲优化的模块」改成指向本页（instruction-tuning 那句也指向 lr-schedules，scaling-laws 那句也指向 batch-size-noise-scale），rl-scaling 的答案里接一句指向本页；这三页的 `related` 不动。首页卡片的数从 batch-size-noise-scale 的 spec 移到本页的 spec。README 的解法清单在 `optimization/noise_scale.py` 那一条后面多了 `optimization/mup_lr.py` 一条。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/optimization/test_mup_lr.py`：

```python
"""mup_lr.py 的测试：μP 和 CompleteP 的倍数（和本页「图示」一节的表逐格对上）、深度的 α、AdamW 的比例 B/(ηλD)、2505.13738 和 2401.02954 的拟合、
坐标检查（固定种子；和 `torch` 2.12.0、2.15.0 的 float64 torch.optim.Adam 一步步对上）和计算题里的数。"""
import ast
import math
import os
import re

import numpy as np
import pytest
import torch

from mup_lr import (
    ADAM,
    D_IN,
    D_OUT,
    N_SAMPLES,
    PARAMS,
    WIDTHS,
    _js,
    adam_lrs,
    coord_check,
    deepseek_flops_per_token,
    deepseek_optimum,
    depth_scaling,
    power_lines_ratio,
    rules,
    timescale_ratio,
    weight_decay_for,
)

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
MDX = os.path.join(ROOT, 'src', 'content', 'topics', 'optimization', 'hyperparameter-transfer.mdx')
BAD_POS = (0, -1, -1e-300, float('nan'), float('inf'), -float('inf'), True, False, np.True_, np.False_, '2', None)


@pytest.fixture(autouse=True)
def _raise_on_float_errors():
    with np.errstate(all='raise'):
        yield


def test_rules_are_the_three_rows_of_the_table():
    # 宽是基准的 16 倍、深是 4 倍：标准参数化只有初始化方差按 1/fan-in 缩，μP 再缩隐藏层的学习率、给输出层乘 1/m_w，CompleteP 再缩残差分支
    same = {'hidden_init_var': 1 / 16, 'embedding_init_var': 1.0, 'embedding_lr': 1.0, 'output_lr': 1.0}
    assert rules('sp', 16, 4) == {**same, 'hidden_lr': 1.0, 'output_init_var': 1 / 16, 'output_mult': 1.0, 'residual': 1.0}
    assert rules('mup', 16, 4) == {**same, 'hidden_lr': 1 / 16, 'output_init_var': 1.0, 'output_mult': 1 / 16, 'residual': 1.0}
    assert rules('completep', 16, 4) == {**same, 'hidden_lr': 1 / 16, 'output_init_var': 1.0, 'output_mult': 1 / 16, 'residual': 0.25}
    # 基准模型上三种一样；深度只改 CompleteP 的残差分支，μP 和标准参数化不看深度
    assert rules('sp', 1) == rules('mup', 1) == rules('completep', 1, 1)
    assert rules('sp', 16, 4) == rules('sp', 16) and rules('mup', 16, 4) == rules('mup', 16)
    assert rules('completep', 16) == rules('mup', 16)
    # 比基准窄也可以：m_w = 1/2 时倍数反过来
    assert rules('mup', 0.5)['hidden_lr'] == 2.0 and rules('sp', 0.5)['output_init_var'] == 2.0
    # 每次返回新的 dict，改了不影响下一次
    r = rules('mup', 16)
    r['hidden_lr'] = 0
    assert rules('mup', 16)['hidden_lr'] == 1 / 16


def test_depth_scaling_is_table_1_for_any_alpha():
    # 2505.01618 v4 表 1：残差分支乘 m_L^(−α)，隐藏层的 Adam 学习率乘 m_L^(α−1)；CompleteP 是 α = 1，α = 0.5 是 1/√L
    assert depth_scaling(16, 1) == (1 / 16, 1.0)
    assert depth_scaling(16, 0.5) == (0.25, 0.25)
    assert depth_scaling(16, 0.75) == (0.125, 0.5)
    assert depth_scaling(1, 0.5) == (1.0, 1.0)
    assert depth_scaling(4, 1.0) == (rules('completep', 1, 4)['residual'], 1.0)
    for bad in (0.4999, 1.0001, 0, 2, float('nan'), float('inf'), True, np.True_, '1'):
        with pytest.raises(ValueError, match=rf'^alpha must be in \[0\.5, 1\], got {re.escape(_js(bad))}$'):
            depth_scaling(16, bad)


def _compare_rows():
    """读本页 mdx 里 <Compare> 的三行，cells 是 JS 的单引号字符串（\\\\ 是一个反斜杠），和 Python 的字面量写法一样"""
    rows = {}
    with open(MDX, encoding='utf-8') as f:
        for m in re.finditer(r"\{ name: '([^']+)', cells: (\[.*?\]) \}", f.read()):
            rows[m.group(1)] = ast.literal_eval(m.group(2))
    return rows


def test_the_compare_cells_are_the_rules():
    rows = _compare_rows()
    assert list(rows) == ['标准参数化', 'μP', 'CompleteP']
    # 每一列的写法换成倍数，m_w = 16、m_L = 4
    cols = [
        ('hidden_lr', {'$\\eta_0$': 1.0, '$\\eta_0/m_w$': 1 / 16}),
        ('output_init_var', {'$\\sigma_0^2/m_w$': 1 / 16, '$\\sigma_0^2$': 1.0}),
        ('output_mult', {'1': 1.0, '$1/m_w$': 1 / 16}),
        ('residual', {'1': 1.0, '$1/m_L$': 0.25}),
    ]
    for (name, cells), param in zip(rows.items(), PARAMS):
        r = rules(param, 16, 4)
        assert len(cells) == 5, name
        for (key, read), cell in zip(cols, cells):
            assert read[cell] == r[key], (name, key, cell)
    # weight decay 一列：比例 B/(ηλD) 不变时，学习率乘 1/m_w 就要 λ 乘 m_w（2405.13698 v3 式 (15)、2505.01618 v4 表 1）；
    # 2203.03466 v2 附录 B.3 说 λ 不随宽度变，所以 μP 一格写两种
    assert [c[4] for c in rows.values()] == ['$\\lambda_0$', '$\\lambda_0$ 或 $\\lambda_0 m_w$', '$\\lambda_0 m_w$']
    B, eta0, lam0, D = 2.0 ** 18, 1e-3, 0.1, 1.22e10
    lam = weight_decay_for(timescale_ratio(B, eta0, lam0, D), B, eta0 * adam_lrs(1, 'completep', 16, 4)['hidden'], D)
    # 1/16 和 16 都是 2 的幂，乘除只差末位；容差 10⁻¹⁵，实测 0
    assert abs(lam - lam0 * 16) <= 1e-15


def test_table_3_and_table_8_give_the_same_output_layer_under_adam():
    # 表 8 的输出层权重方差 σ²、乘 c、Adam 学习率 η；表 3 不乘，权重是 cW（方差 c²σ²），学习率 cη。
    # Adam 的一步不看梯度的尺度（不算 ε），所以两种写法的输出一步步一样
    rng = np.random.default_rng(3)
    a = np.abs(rng.standard_normal((N_SAMPLES, 256)))
    y = rng.standard_normal((N_SAMPLES, D_OUT))
    c, eta = 1 / 4, 1e-2
    W8 = rng.standard_normal((D_OUT, 256)) / math.sqrt(64)
    W3 = c * W8
    b1, b2, _ = ADAM
    st = {8: [np.zeros_like(W8), np.zeros_like(W8)], 3: [np.zeros_like(W8), np.zeros_like(W8)]}
    for t in range(1, 6):
        f8, f3 = c * a @ W8.T, a @ W3.T
        # 两种写法的输出只差舍入；容差 10⁻¹²，5 步实测 0（逐位一样，两个环境一样）
        np.testing.assert_allclose(f8, f3, rtol=0, atol=1e-12)
        for k, f, mult, lr in ((8, f8, c, eta), (3, f3, 1.0, c * eta)):
            g = mult * ((f - y) / y.size).T @ a
            m, v = st[k]
            m[:] = b1 * m + (1 - b1) * g
            v[:] = b2 * v + (1 - b2) * g * g
            step = lr * (m / (1 - b1 ** t)) / np.sqrt(v / (1 - b2 ** t))
            if k == 8:
                W8 = W8 - step
            else:
                W3 = W3 - step


def test_adam_lrs_and_the_calc_answer():
    # 代理宽 256、深 2，学习率 10⁻²；目标宽 4096、深 32：m_w = m_L = 16
    assert adam_lrs(1e-2, 'mup', 4096 / 256) == {'embedding': 1e-2, 'hidden': 6.25e-4, 'output': 1e-2}
    assert adam_lrs(1e-2, 'sp', 16) == {'embedding': 1e-2, 'hidden': 1e-2, 'output': 1e-2}
    assert adam_lrs(1e-2, 'completep', 16, 32 / 2) == {'embedding': 1e-2, 'hidden': 6.25e-4, 'output': 1e-2}
    assert rules('completep', 16, 16)['residual'] == 1 / 16
    # α = 0.5：残差分支乘 1/4，隐藏层的学习率再乘 1/4
    res, lr = depth_scaling(16, 0.5)
    assert (res, 6.25e-4 * lr) == (0.25, 1.5625e-4)
    # 表 3 的写法：输出层的 Adam 学习率也是 6.25e-4，初始化方差是基准的 1/256
    assert 1e-2 / 16 == 6.25e-4 and 1 / 16 ** 2 == 1 / 256
    with pytest.raises(ValueError, match=rf'^eta0 must be a positive finite number, got 0$'):
        adam_lrs(0, 'mup', 16)


def test_the_gpt3_example_numbers():
    # 2203.03466 v2 §7.4：目标 6.7B、代理 40M，是它的 168 倍（6.7e9 / 40e6 = 167.5）；
    # 附录 F.4 的式子 s(t₁N₁ + t₂N₂)/(ST)：4B token 试 350 次、16B token 试 117 次，预训练 300B token，算出 6.5%，论文写 7%
    assert 6.7e9 / 40e6 == 167.5 and round(6.7e9 / 40e6) == 168
    share = 40e6 * (4e9 * 350 + 16e9 * 117) / (6.7e9 * 300e9)
    assert f'{share:.1%}' == '6.5%' and round(share, 2) == 0.07


def test_the_timescale_ratio_and_weight_decay():
    # 610M、每个参数 20 个 token：D = 1.22e10；batch 128 个 2048 token 的序列；η = 10⁻³；比例取 2505.13738 v2 图 2 的 0.21
    B, D, eta = 128 * 2048, 20 * 610e6, 1e-3
    assert (B, D) == (262144, 1.22e10)
    lam = weight_decay_for(0.21, B, eta, D)
    assert f'{lam:.2f}' == '0.10' and abs(lam - 0.10232) < 5e-6
    # 来回换算只差末位；容差 10⁻¹⁵，实测 0
    assert abs(timescale_ratio(B, eta, lam, D) - 0.21) <= 1e-15
    assert f'{weight_decay_for(0.21, 2 * B, eta, D):.2f}' == '0.20'
    # B 翻倍 λ 翻倍，D 翻倍 λ 减半，η 翻倍 λ 减半；B 和 D 换了位置就不对
    assert weight_decay_for(0.21, 2 * B, eta, D) == 2 * lam
    assert weight_decay_for(0.21, B, eta, 2 * D) == lam / 2
    assert weight_decay_for(0.21, B, 2 * eta, D) == lam / 2
    assert weight_decay_for(0.42, B, eta, D) == lam / 2
    assert weight_decay_for(0.21, D, eta, B) != lam
    # 2505.13738 v2 图 1 的拟合 1.084 (D/N)^(−0.527)：1 个 token 时 1.084，20 个 0.224，1000 个 0.028
    assert power_lines_ratio(1) == 1.084
    assert f'{power_lines_ratio(20):.3f}' == '0.224' and f'{power_lines_ratio(1000):.3f}' == '0.028'
    # N 不变、D 翻倍：比例按拟合变小，λ 乘上 2^(−1) · 2^0.527 = 2^(−0.473) ≈ 0.720
    r20, r40 = power_lines_ratio(20), power_lines_ratio(40)
    k = weight_decay_for(r40, B, eta, 2 * D) / weight_decay_for(r20, B, eta, D)
    # N 不变时 λ_opt 和 D 的 −1 + 0.527 = −0.473 次幂成正比；容差 10⁻¹⁵，实测 1.1 × 10⁻¹⁶
    assert round(-1 + 0.527, 12) == -0.473
    assert abs(k - 2 ** -0.473) < 1e-15 and f'{k:.3f}' == '0.720'


def test_deepseek_power_laws():
    # 2401.02954 v1 式 (1)，拟合用的算力从 1e17 到 2e19，在 1e20 上验证
    eta, B = deepseek_optimum(1e17)
    assert (f'{eta:.3g}', f'{B:.3g}') == ('0.00234', '1.06e+05')
    eta, B = deepseek_optimum(1e20)
    assert (f'{eta:.3g}', f'{B:.3g}') == ('0.000986', '1.02e+06')
    # 7B（30 层、宽 4096、序列 4096、2.0T token）：式 (2) 的 M 乘 D 是 C，拟合给 4.2e-4 和约 9.2e6 token，表 2 是 4.2e-4 和 2304 × 4096
    M = deepseek_flops_per_token(30, 4096, 4096)
    assert M == 72 * 30 * 4096 ** 2 + 12 * 30 * 4096 * 4096 == 42278584320
    eta, B = deepseek_optimum(M * 2.0e12)
    assert (f'{M * 2.0e12:.3g}', f'{eta:.2g}', f'{B:.2g}') == ('8.46e+22', '0.00042', '9.2e+06')
    assert 2304 * 4096 == 9437184
    # 67B（95 层、宽 8192）：3.1e-4 和约 2.1e7 token，表 2 是 3.2e-4 和 4608 × 4096
    eta, B = deepseek_optimum(deepseek_flops_per_token(95, 8192, 4096) * 2.0e12)
    assert (f'{eta:.2g}', f'{B:.2g}', 4608 * 4096) == ('0.00031', '2.1e+07', 18874368)
    # 后训练：2411.15124 v5 的 8B 用 5e-6，是 7B 预训练的 4.2e-4 的 1/84
    assert 4.2e-4 / 5e-6 == 84


# 固定种子 0、走 3 步、学习率 10⁻²，五个宽度上中间那个 d × d 矩阵的输出（ReLU 之前）变化的均方根，和走 1 步时模型输出的变化。
# 两个 Python 环境（numpy 2.4.6 和 2.5.5）实测逐位一样；容差 10⁻¹²，给别的平台的矩阵乘留出末位的差别
HIDDEN_SP = [0.41004931507485803, 0.6276336614329298, 1.104142825229995, 2.2172752507147315, 4.383095153617324]
HIDDEN_MUP = [0.41004931507485803, 0.4439516478579463, 0.4231324415361843, 0.41633648376411353, 0.427558219277622]
OUTPUT_SP = [0.42727420506047004, 1.0855464812593547, 2.7350618885755162, 6.989749394799607, 19.32504653115445]
OUTPUT_MUP = [0.42727420506047004, 0.46541297746920823, 0.4740017556194734, 0.43612968647303507, 0.43992351723701656]


def test_coord_check_grows_with_width_under_sp_and_stays_flat_under_mup():
    sp, mup = coord_check('sp'), coord_check('mup')
    assert sp.shape == mup.shape == (5, 2)
    np.testing.assert_allclose(sp[:, 0], HIDDEN_SP, rtol=0, atol=1e-12)
    np.testing.assert_allclose(mup[:, 0], HIDDEN_MUP, rtol=0, atol=1e-12)
    # 标准参数化下每加宽一倍都变大，从 64 到 1024 是 10.7 倍；μP 下五个宽度都在 0.41 到 0.44 之间
    assert np.all(np.diff(sp[:, 0]) > 0) and f'{sp[-1, 0] / sp[0, 0]:.1f}' == '10.7'
    assert [f'{x:.2f}' for x in (sp[0, 0], sp[-1, 0])] == ['0.41', '4.38']
    assert {f'{x:.2f}' for x in mup[:, 0]} <= {'0.41', '0.42', '0.43', '0.44'}
    assert f'{mup[:, 0].min():.2f}' == '0.41' and f'{mup[:, 0].max():.2f}' == '0.44'
    # 走 1 步时的输出：标准参数化从 0.43 涨到 19.3，μP 在 0.43 到 0.47 之间
    sp1, mup1 = coord_check('sp', steps=1), coord_check('mup', steps=1)
    np.testing.assert_allclose(sp1[:, 1], OUTPUT_SP, rtol=0, atol=1e-12)
    np.testing.assert_allclose(mup1[:, 1], OUTPUT_MUP, rtol=0, atol=1e-12)
    assert np.all(np.diff(sp1[:, 1]) > 0)
    assert [f'{x:.2f}' for x in (sp1[0, 1], mup1[:, 1].min(), mup1[:, 1].max())] == ['0.43', '0.43', '0.47'] and f'{sp1[-1, 1]:.1f}' == '19.3'
    # 宽度等于基准（64）时三种参数化一模一样；深度为 1 倍时 CompleteP 就是 μP
    assert np.array_equal(sp[0], mup[0])
    assert np.array_equal(coord_check('completep'), mup)


@pytest.mark.parametrize('kw', [{'seed': 1}, {'seed': 2}, {'lr': 3e-3}, {'steps': 5}, {'widths': (32, 96, 512), 'base': 32}])
def test_coord_check_holds_for_other_seeds_rates_steps_and_widths(kw):
    sp, mup = coord_check('sp', **kw)[:, 0], coord_check('mup', **kw)[:, 0]
    # 标准参数化每次加宽都变大，到最宽时是最窄的 8 倍以上（宽 32 到 512 时 5 倍以上）；μP 的最大值不到最小值的 1.1 倍
    assert np.all(np.diff(sp) > 0)
    assert sp[-1] / sp[0] > (5 if 'widths' in kw else 8)
    assert mup.max() / mup.min() < 1.1
    assert np.array_equal(sp[0], mup[0])


def _torch_coord_check(param, d, steps, lr=1e-2, seed=0, base=64):
    """同一个初始化，用 float64 的 torch.optim.Adam（默认的 β、ε）和自动求导走同样几步"""
    r = rules(param, d / base)
    rng = np.random.default_rng(seed)
    X = torch.tensor(rng.standard_normal((N_SAMPLES, D_IN)))
    Y = torch.tensor(rng.standard_normal((N_SAMPLES, D_OUT)))
    W = [rng.standard_normal((d, D_IN)) * math.sqrt(r['embedding_init_var'] / D_IN),
         rng.standard_normal((d, d)) * math.sqrt(r['hidden_init_var'] / base),
         rng.standard_normal((D_OUT, d)) * math.sqrt(r['output_init_var'] / base)]
    P = [torch.nn.Parameter(torch.tensor(w)) for w in W]
    opt = torch.optim.Adam([{'params': [P[0]], 'lr': lr * r['embedding_lr']},
                            {'params': [P[1]], 'lr': lr * r['hidden_lr']},
                            {'params': [P[2]], 'lr': lr * r['output_lr']}])

    def fwd():
        h = torch.relu(X @ P[0].T) @ P[1].T
        return h, r['output_mult'] * (torch.relu(h) @ P[2].T)

    with torch.no_grad():
        h0, f0 = fwd()
    for _ in range(steps):
        opt.zero_grad()
        _, f = fwd()
        (0.5 * ((f - Y) ** 2).mean()).backward()
        opt.step()
    with torch.no_grad():
        h, f = fwd()
    rms = lambda t: math.sqrt(float((t * t).mean()))
    return rms(h - h0), rms(f - f0)


def test_coord_check_is_torch_adam_in_float64():
    # `torch` 2.12.0、2.15.0 的 torch.optim.Adam 默认 β = (0.9, 0.999)、ε = 1e-8，和本文件的 ADAM 一样
    d = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))]).defaults
    assert (d['betas'], d['eps'], d['weight_decay'], d['amsgrad']) == ((0.9, 0.999), 1e-8, 0, False)
    assert ADAM == (0.9, 0.999, 1e-8)
    for param in PARAMS:
        for steps in (1, 3):
            for kw in ({}, {'lr': 3e-3, 'seed': 5}):
                ours = coord_check(param, widths=(64, 256), steps=steps, **kw)
                theirs = np.array([_torch_coord_check(param, d, steps, **kw) for d in (64, 256)])
                # 求导和 Adam 的运算顺序不同，末位不同；容差 10⁻¹²，实测最大 4.4 × 10⁻¹⁶（两个版本一样）
                np.testing.assert_allclose(ours, theirs, rtol=0, atol=1e-12)


def test_guards():
    for bad in ('SP', 'muP', 'CompleteP', '', None, 1, ['sp'], ('sp',)):
        with pytest.raises(ValueError, match=rf"^the parameterization is 'sp', 'mup' or 'completep', got {re.escape(repr(bad))}$"):
            rules(bad, 2)
        with pytest.raises(ValueError, match=r"^the parameterization is 'sp', 'mup' or 'completep', got "):
            coord_check(bad)
    for bad in BAD_POS:
        shown = re.escape(_js(bad))
        for name, call in (
            ('m_w', lambda v: rules('mup', v)),
            ('m_L', lambda v: rules('completep', 2, v)),
            ('m_L', lambda v: rules('sp', 2, v)),
            ('m_L', lambda v: depth_scaling(v, 1)),
            ('eta0', lambda v: adam_lrs(v, 'mup', 2)),
            ('ratio', lambda v: weight_decay_for(v, 1, 1, 1)),
            ('B', lambda v: weight_decay_for(1, v, 1, 1)),
            ('eta', lambda v: weight_decay_for(1, 1, v, 1)),
            ('D', lambda v: weight_decay_for(1, 1, 1, v)),
            ('B', lambda v: timescale_ratio(v, 1, 1, 1)),
            ('eta', lambda v: timescale_ratio(1, v, 1, 1)),
            ('lam', lambda v: timescale_ratio(1, 1, v, 1)),
            ('D', lambda v: timescale_ratio(1, 1, 1, v)),
            ('tpp', power_lines_ratio),
            ('C', deepseek_optimum),
            ('lr', lambda v: coord_check('sp', widths=(4,), lr=v, base=4)),
        ):
            with pytest.raises(ValueError, match=rf'^{name} must be a positive finite number, got {shown}$'):
                call(bad)
    # 接受的一侧：很小、很大的正数，NumPy 的数
    assert rules('mup', 2.0 ** -1000)['hidden_lr'] == 2.0 ** 1000 and rules('mup', np.float64(4))['hidden_lr'] == 0.25
    assert weight_decay_for(np.float32(0.5), 1, 1, 1) == 2 and power_lines_ratio(np.int64(1)) == 1.084
    for bad in (0, -1, 2.5, float('nan'), float('inf'), True, np.True_, '3'):
        shown = re.escape(_js(bad))
        for name, low, call in (
            ('a width', 1, lambda v: coord_check('sp', widths=(8, v), base=8)),
            ('steps', 1, lambda v: coord_check('sp', widths=(8,), steps=v, base=8)),
            ('base', 1, lambda v: coord_check('sp', widths=(8,), base=v)),
            ('n_layer', 1, lambda v: deepseek_flops_per_token(v, 1, 1)),
            ('d_model', 1, lambda v: deepseek_flops_per_token(1, v, 1)),
            ('l_seq', 1, lambda v: deepseek_flops_per_token(1, 1, v)),
        ):
            with pytest.raises(ValueError, match=rf'^{name} must be an integer of at least {low}, got {shown}$'):
                call(bad)
    for bad in (-1, 0.5, float('nan'), float('inf'), True, np.True_):
        with pytest.raises(ValueError, match=rf'^seed must be an integer of at least 0, got {re.escape(_js(bad))}$'):
            coord_check('sp', widths=(8,), seed=bad, base=8)
    with pytest.raises(ValueError, match=r'^at least one width$'):
        coord_check('sp', widths=())
    # 接受的一侧：宽 1、1 步、种子 0、基准 1，NumPy 的整数和 2.0 这样的整数值
    assert coord_check('mup', widths=(1,), steps=1, seed=0, base=1).shape == (1, 2)
    assert np.array_equal(coord_check('sp', widths=np.array([8, 16]), steps=np.int64(2), seed=np.int64(4), base=8.0),
                          coord_check('sp', widths=(8, 16), steps=2, seed=4, base=8))
    assert deepseek_flops_per_token(1, 1, 1) == 84 and deepseek_flops_per_token(np.int64(2), 1.0, 1) == 168
```

- [ ] **Step 2: 跑 pytest，确认失败**

Run: `npm run test:py -- solutions/optimization/test_mup_lr.py`
Expected：收集时报 `ModuleNotFoundError: No module named 'mup_lr'`（`1 error`）。

- [ ] **Step 3: 解法**

新建 `solutions/optimization/mup_lr.py`：

```python
"""超参怎样随规模迁移（hyperparameter-transfer 的解法，本页可选，没有手撕题）：μP 和 CompleteP 的倍数、AdamW 的比例和坐标检查，NumPy。

rules 照本页「图示」一节的表：标准参数化和 μP 照 2203.03466 v2 的表 8（标准参数化是表里括号中的那一种），CompleteP 照 2505.01618 v4 表 1 里 α = 1 的一列；
每一项是相对基准模型（宽 d_0、深 L_0；m_w = m_L = 1 时三种参数化一样）的倍数。depth_scaling 是 2505.01618 v4 表 1 里一般的 α（0.5 到 1）。
timescale_ratio、weight_decay_for 是 2505.13738 v2 式 (2) 的比例 B/(ηλD)，power_lines_ratio 是它图 1 拟合的最优比例 1.084 (D/N)^−0.527，
deepseek_optimum 是 2401.02954 v1 式 (1) 的最优学习率和 batch（batch 按 token 数）。
coord_check 是坐标检查（示意，固定种子）：一个三层的 MLP 按 rules 初始化、按 rules 给每层的 Adam 学习率，走几步以后看中间那个 d × d 矩阵的输出（ReLU 之前）和模型的输出变了多少。
"""
import decimal
import math
import numbers

import numpy as np

PARAMS = ('sp', 'mup', 'completep')
WIDTHS = (64, 128, 256, 512, 1024)
D_IN, D_OUT, N_SAMPLES = 16, 4, 8  # 坐标检查的输入维数、输出维数、样本数（本页的取法）
ADAM = (0.9, 0.999, 1e-8)  # β₁、β₂、ε，和 `torch` 2.12.0、2.15.0 的 torch.optim.Adam 的默认值一样


def _num(x):
    """和 TypeScript 的 number 对应：int、float 和 NumPy 的数都算，bool 不算"""
    return isinstance(x, numbers.Real) and not isinstance(x, (bool, np.bool_))


def _js(x):
    """标量按 TypeScript 的 String(x) 打印（NaN、Infinity、2 而不是 2.0），和本站别的解法的错误信息一样"""
    if not _num(x):
        return repr(x)
    x = float(x)
    if math.isnan(x):
        return 'NaN'
    if math.isinf(x):
        return 'Infinity' if x > 0 else '-Infinity'
    # repr 给出最短的能还原的数字，和 JavaScript 的一样；小数点和指数照 ECMAScript 的 Number::toString 放
    t = decimal.Decimal(repr(abs(x))).normalize().as_tuple()
    d = ''.join(map(str, t.digits))
    k, n = len(d), len(d) + t.exponent
    if k <= n <= 21:
        out = d + '0' * (n - k)
    elif 0 < n <= 21:
        out = f'{d[:n]}.{d[n:]}'
    elif -6 < n <= 0:
        out = '0.' + '0' * -n + d
    else:
        out = d[0] + (f'.{d[1:]}' if k > 1 else '') + f'e{"+" if n > 0 else "-"}{abs(n - 1)}'
    return ('-' if x < 0 else '') + out


def _check_pos(name, v):
    if not (_num(v) and math.isfinite(v) and v > 0):
        raise ValueError(f'{name} must be a positive finite number, got {_js(v)}')


def _check_int(name, v, low):
    if not (_num(v) and math.isfinite(v) and v == int(v) and v >= low):
        raise ValueError(f'{name} must be an integer of at least {low}, got {_js(v)}')


def _check_param(param):
    if not (isinstance(param, str) and param in PARAMS):
        raise ValueError(f"the parameterization is 'sp', 'mup' or 'completep', got {param!r}")


def _check_alpha(alpha):
    if not (_num(alpha) and math.isfinite(alpha) and 0.5 <= alpha <= 1):
        raise ValueError(f'alpha must be in [0.5, 1], got {_js(alpha)}')


def _rms(X):
    return math.sqrt(float(np.mean(X * X)))


def _forward(X, W, mult):
    h1 = X @ W[0].T
    a1 = np.maximum(h1, 0)
    h2 = a1 @ W[1].T
    a2 = np.maximum(h2, 0)
    return h1, a1, h2, a2, mult * (a2 @ W[2].T)


def _grads(X, Y, W, mult):
    """loss = mean((f − Y)²)/2 对三个矩阵的梯度"""
    h1, a1, h2, a2, f = _forward(X, W, mult)
    df = (f - Y) / Y.size
    dh2 = mult * (df @ W[2]) * (h2 > 0)
    dh1 = (dh2 @ W[1]) * (h1 > 0)
    return [dh1.T @ X, dh2.T @ a1, mult * (df.T @ a2)]


# @region:main
def depth_scaling(m_L, alpha):
    # @step:1 2505.01618 表 1 的深度规则，残差分支乘 m_L^(−α)，隐藏层的 Adam 学习率乘 m_L^(α−1)
    _check_pos('m_L', m_L)
    _check_alpha(alpha)
    return m_L ** -alpha, m_L ** (alpha - 1)


def rules(param, m_w, m_L=1.0):
    # @step:2 三种参数化都一样的部分，隐藏层的初始化方差按 1/fan-in，嵌入和输出层的 Adam 学习率不变（表 8 的写法）
    _check_param(param)
    _check_pos('m_w', m_w)
    _check_pos('m_L', m_L)
    r = {'hidden_init_var': 1 / m_w, 'embedding_init_var': 1.0,
         'embedding_lr': 1.0, 'output_lr': 1.0}
    if param == 'sp':
        # @step:3 标准参数化的学习率都不变，输出层不乘，初始化方差也按 1/fan-in
        r.update(hidden_lr=1.0, output_init_var=1 / m_w, output_mult=1.0, residual=1.0)
        return r
    # @step:4 μP 给隐藏层的 Adam 学习率乘 1/m_w，输出层乘 1/m_w、初始化方差不变
    # ⚠️ 表 3 是等价的另一种写法，输出层不乘，初始化方差 1/m_w²，Adam 学习率 1/m_w
    r.update(hidden_lr=1 / m_w, output_init_var=1.0, output_mult=1 / m_w, residual=1.0)
    if param == 'completep':
        # @step:5 CompleteP 是 α = 1，残差分支乘 1/m_L，隐藏层的学习率不随深度变
        res, lr = depth_scaling(m_L, 1.0)
        r.update(residual=res, hidden_lr=r['hidden_lr'] * lr)
    return r


def weight_decay_for(ratio, B, eta, D):
    # @step:6 AdamW 的比例 B/(ηλD) 定了，λ 就定了，和 B 成正比，和 η、D 成反比
    for name, v in (('ratio', ratio), ('B', B), ('eta', eta), ('D', D)):
        _check_pos(name, v)
    # 💡 学习率按 μP 乘上 1/m_w 时，比例不变就要 λ 乘上 m_w
    lam = B / (eta * ratio * D)
    return lam


def coord_check(param, widths=WIDTHS, steps=3, lr=1e-2, seed=0, base=64):
    # @step:7 坐标检查，每个宽度用同一个种子，按 rules 初始化三层 MLP、给每层的 Adam 学习率
    _check_param(param)
    widths = list(widths)
    if not widths:
        raise ValueError('at least one width')
    for d in widths:
        _check_int('a width', d, 1)
    _check_int('steps', steps, 1)
    _check_pos('lr', lr)
    _check_int('seed', seed, 0)
    _check_int('base', base, 1)
    b1, b2, eps = ADAM
    out = []
    for d in widths:
        d = int(d)
        r = rules(param, d / base)
        rng = np.random.default_rng(int(seed))
        X = rng.standard_normal((N_SAMPLES, D_IN))
        Y = rng.standard_normal((N_SAMPLES, D_OUT))
        W = [rng.standard_normal((d, D_IN)) * math.sqrt(r['embedding_init_var'] / D_IN),
             rng.standard_normal((d, d)) * math.sqrt(r['hidden_init_var'] / base),
             rng.standard_normal((D_OUT, d)) * math.sqrt(r['output_init_var'] / base)]
        lrs = [lr * r['embedding_lr'], lr * r['hidden_lr'], lr * r['output_lr']]
        mult = r['output_mult']
        _, _, h0, _, f0 = _forward(X, W, mult)
        M = [np.zeros_like(w) for w in W]
        V = [np.zeros_like(w) for w in W]
        for t in range(1, int(steps) + 1):
            for i, g in enumerate(_grads(X, Y, W, mult)):
                M[i] = b1 * M[i] + (1 - b1) * g
                V[i] = b2 * V[i] + (1 - b2) * g * g
                step = (M[i] / (1 - b1 ** t)) / (np.sqrt(V[i] / (1 - b2 ** t)) + eps)
                W[i] = W[i] - lrs[i] * step
        # @step:8 中间那个 d × d 矩阵的输出（ReLU 之前）和模型的输出各变了多少（均方根）
        _, _, h, _, f = _forward(X, W, mult)
        out.append((_rms(h - h0), _rms(f - f0)))
    return np.array(out)
# @endregion


def adam_lrs(eta0, param, m_w, m_L=1.0):
    """基准模型的学习率 eta0 搬到宽 m_w 倍、深 m_L 倍时，嵌入、隐藏层、输出层各自的 Adam 学习率"""
    _check_pos('eta0', eta0)
    r = rules(param, m_w, m_L)
    return {k: eta0 * r[f'{k}_lr'] for k in ('embedding', 'hidden', 'output')}


def timescale_ratio(B, eta, lam, D):
    """AdamW 的时间尺度 1/(ηλ) 步占总步数 D/B 的比例（2505.13738 v2 式 (2) 记作 τ）"""
    for name, v in (('B', B), ('eta', eta), ('lam', lam), ('D', D)):
        _check_pos(name, v)
    return B / (eta * lam * D)


def power_lines_ratio(tpp):
    """2505.13738 v2 图 1 拟合的最优比例，tpp = D/N 是每个参数的 token 数"""
    _check_pos('tpp', tpp)
    return 1.084 * tpp ** -0.527


def deepseek_optimum(C):
    """2401.02954 v1 式 (1)：算力 C（FLOPs）下拟合的最优学习率和 batch（token 数）"""
    _check_pos('C', C)
    return 0.3118 * C ** -0.1250, 0.2920 * C ** 0.3271


def deepseek_flops_per_token(n_layer, d_model, l_seq):
    """2401.02954 v1 式 (2) 的不算嵌入的每 token 浮点运算 M = 72 n_layer d_model² + 12 n_layer d_model l_seq"""
    for name, v in (('n_layer', n_layer), ('d_model', d_model), ('l_seq', l_seq)):
        _check_int(name, v, 1)
    return 72 * n_layer * d_model ** 2 + 12 * n_layer * d_model * l_seq
```

region 里是深度的规则、三种参数化的规则、按比例 $B/(\eta\lambda D)$ 定 weight decay 和坐标检查，页面的「手撕」一节只显示这一段；`adam_lrs`、`timescale_ratio`、`power_lines_ratio`、`deepseek_optimum`、`deepseek_flops_per_token`、守卫和 MLP 的前向、反向在 region 外面，测试用它们核对计算题和答案里的数。坐标检查是三层 MLP（嵌入、中间一个 $d\times d$ 的隐藏层、输出层）上手写的 Adam（$\beta_1 = 0.9$、$\beta_2 = 0.999$、$\epsilon = 10^{-8}$，和 `torch` 2.12.0、2.15.0 的 `torch.optim.Adam` 的默认一样），固定种子；测试拿 float64 的 `torch.optim.Adam` 和自动求导一步步对（容差 $10^{-12}$，`rtol=0`，实测最多差 $4.4\times10^{-16}$），固定种子 0 下的二十个数在两个 numpy（2.4.6、2.5.5）上逐位一样，容差 $10^{-12}$ 给别的平台的矩阵乘留出末位的差别。

- [ ] **Step 4: 跑 pytest**

Run: `npm run test:py -- solutions/optimization/test_mup_lr.py`
Expected：`1 failed, 15 passed`，失败的是 `test_the_compare_cells_are_the_rules`（它读本页的表，页面在 Step 8 才建）。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/optimization/test_mup_lr.py -o addopts= -q`，看到失败后恢复（先 `cp solutions/optimization/mup_lr.py .superpowers/sdd/14c-logs/bak/mup_lr.py.bak`，看完 `cp` 回来，再 `cmp`；每次跑之前清掉 `__pycache__`）。这一步放到 Step 8 建好页面以后做（下面失败的数不含页面还不存在时的那一个）。都改 `solutions/optimization/mup_lr.py`：

`solutions/optimization/mup_lr.py`：

1. `r.update(hidden_lr=1 / m_w, output_init_var=1.0, output_mult=1 / m_w, residual=1.0)` 改成 `r.update(hidden_lr=1.0, output_init_var=1.0, output_mult=1 / m_w, residual=1.0)`（μP 的隐藏层用嵌入的规则，学习率不缩）：`10 failed`
2. `'embedding_lr': 1.0, 'output_lr': 1.0}` 改成 `'embedding_lr': 1 / m_w, 'output_lr': 1.0}`（嵌入用隐藏层的规则，也乘 1/m_w）：`8 failed`
3. `r.update(hidden_lr=1 / m_w, output_init_var=1.0, output_mult=1 / m_w, residual=1.0)` 改成 `r.update(hidden_lr=1.0, output_init_var=1.0, output_mult=1 / m_w, residual=1.0, output_lr=m_w, embedding_lr=m_w)`（μP 的 Adam 学习率换成表 8 的 SGD 规则）：`10 failed`
4. `output_mult=1 / m_w, residual=1.0)` 改成 `output_mult=1.0, residual=1.0)`（μP 去掉输出层的乘子）：`8 failed`
5. `output_init_var=1.0, output_mult=1 / m_w` 改成 `output_init_var=1 / m_w, output_mult=1 / m_w`（乘子和标准参数化的初始化方差混用）：`5 failed`
6. `r.update(hidden_lr=1.0, output_init_var=1 / m_w, output_mult=1.0, residual=1.0)` 改成 `r.update(hidden_lr=1.0, output_init_var=1.0, output_mult=1.0, residual=1.0)`（标准参数化的输出层初始化方差不缩）：`3 failed`
7. `r = {'hidden_init_var': 1 / m_w, 'embedding_init_var': 1.0,` 改成 `r = {'hidden_init_var': 1.0, 'embedding_init_var': 1.0,`（隐藏层的初始化方差不缩，即 2505.01618 的标准参数化）：`7 failed`
8. `res, lr = depth_scaling(m_L, 1.0)` 改成 `res, lr = depth_scaling(m_L, 0.5)`（CompleteP 用 α = 0.5，残差乘 1/√L）：`4 failed`
9. `res, lr = depth_scaling(m_L, 1.0)` 改成 `res, lr = depth_scaling(m_w, 1.0)`（残差分支按宽度倍数缩）：`3 failed`
10. `r.update(residual=res, hidden_lr=r['hidden_lr'] * lr)` 改成 `r.update(residual=res, hidden_lr=r['hidden_lr'] * res)`（CompleteP 的隐藏层学习率也乘 1/m_L）：`3 failed`
11. `return m_L ** -alpha, m_L ** (alpha - 1)` 改成 `return m_L ** -alpha, m_L ** (1 - alpha)`（学习率的深度指数取 2505.01618 第 9 页的 1 − α）：`2 failed`
12. `lam = B / (eta * ratio * D)` 改成 `lam = D / (eta * ratio * B)`（weight_decay_for 里 B 和 D 换了位置）：`2 failed`
13. `return B / (eta * lam * D)` 改成 `return D / (eta * lam * B)`（timescale_ratio 里 B 和 D 换了位置）：`2 failed`
14. `return 1.084 * tpp ** -0.527` 改成 `return 1.084 * tpp ** -0.520`（拟合的指数换成附录的 −0.520）：`1 failed`
15. `0.2920 * C ** 0.3271` 改成 `0.2920 * C ** 0.3217`（batch 的指数抄错）：`1 failed`
16. `72 * n_layer * d_model ** 2 + 12 * n_layer * d_model * l_seq` 改成 `72 * n_layer * d_model ** 2 + 6 * n_layer * d_model * l_seq`（式 (2) 的 attention 项抄错）：`2 failed`
17. `return {k: eta0 * r[f'{k}_lr'] for k in ('embedding', 'hidden', 'output')}` 改成 `return {k: eta0 * r['hidden_lr'] for k in ('embedding', 'hidden', 'output')}`（三层都用隐藏层的学习率）：`1 failed`
18. `rng = np.random.default_rng(int(seed))` 改成 `rng = np.random.default_rng(int(seed) + 1)`（换了种子）：`2 failed`
19. `WIDTHS = (64, 128, 256, 512, 1024)` 改成 `WIDTHS = (64, 128, 256, 512, 2048)`（换了宽度）：`1 failed`
20. `math.sqrt(r['output_init_var'] / base)]` 改成 `math.sqrt(r['output_init_var'] / d)]`（输出层的初始化方差按这个宽度而不是基准）：`4 failed`
21. `math.sqrt(r['hidden_init_var'] / base),` 改成 `math.sqrt(r['hidden_init_var'] / d),`（隐藏层的初始化方差缩了两次）：`5 failed`
22. `step = (M[i] / (1 - b1 ** t)) / (np.sqrt(V[i] / (1 - b2 ** t)) + eps)` 改成 `step = M[i] / (np.sqrt(V[i]) + eps)`（去掉偏差修正）：`4 failed`
23. `ADAM = (0.9, 0.999, 1e-8)` 改成 `ADAM = (0.9, 0.999, 1e-6)`（ε 换成 1e-6）：`2 failed`
24. `lrs = [lr * r['embedding_lr'], lr * r['hidden_lr'], lr * r['output_lr']]` 改成 `lrs = [1e-2 * r['embedding_lr'], 1e-2 * r['hidden_lr'], 1e-2 * r['output_lr']]`（学习率写死成默认值）：`1 failed`
25. `r = rules(param, d / base)` 改成 `r = rules(param, d / 64)`（基准宽度写死成默认值）：`1 failed`
26. `for t in range(1, int(steps) + 1):` 改成 `for t in range(1, 4):`（步数写死成默认值）：`2 failed`
27. `return [dh1.T @ X, dh2.T @ a1, mult * (df.T @ a2)]` 改成 `return [dh1.T @ X, dh2.T @ a1, df.T @ a2]`（输出层的梯度漏乘乘子）：`2 failed`
28. `dh2 = mult * (df @ W[2]) * (h2 > 0)` 改成 `dh2 = mult * (df @ W[2])`（反向传播漏了 ReLU 的导数）：`5 failed`
29. `    _check_alpha(alpha)\n` 改成 `    pass\n`（删掉 α 的守卫调用）：`1 failed`
30. `math.isfinite(v) and v > 0)` 改成 `math.isfinite(v) and v >= 0)`（正数的守卫收 0）：`2 failed`
31. `if not (_num(v) and math.isfinite(v) and v == int(v) and v >= low):` 改成 `if not (_num(v) and v == int(v) and v >= low):`（整数的守卫先 int 后查有限）：`1 failed`
32. `return isinstance(x, numbers.Real) and not isinstance(x, (bool, np.bool_))` 改成 `return isinstance(x, numbers.Real)`（守卫收 bool）：`2 failed`
33. `0.5 <= alpha <= 1)` 改成 `0.5 <= alpha < 1)`（α 的守卫不收 1）：`6 failed`
34. `    if not widths:\n` 改成 `    if False:\n`（空的宽度列表不报错）：`1 failed`

这些是 brief 点名的几种错：μP 的隐藏层 Adam 学习率不乘 $1/m_w$、用 SGD 的规则代替 Adam 的、去掉输出层的乘子、CompleteP 用 $1/\sqrt L$ 代替 $1/L$、比例 $B/(\eta\lambda D)$ 里 $B$ 和 $D$ 对调、坐标检查换了种子或宽度；以及嵌入也乘 $1/m_w$、初始化方差的几种混用、残差按宽度缩、深度指数抄错、拟合的指数抄错、三层都用隐藏层的学习率、去掉偏差修正、$\epsilon$ 换成 $10^{-6}$、参数写死成默认值、反向传播漏掉乘子或 ReLU 的导数，守卫去掉一处或放宽一格（收 0、收 `bool`、先 `int()` 再查有限）。两种 Python（`torch` 2.12.0 和 2.15.0）上失败的数一样。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/hyperparameter-transfer.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit } from './viz-helpers';

const URL = 'optimization/hyperparameter-transfer/';
const TITLE = '「超参怎样随规模迁移：μP、深度与 token 数」那一页';
/** 一格的文字，公式换回 $TeX$ */
const column = (page: Page, i: number) =>
  page.locator('figure.cmp tbody tr').evaluateAll(
    (rs, j) =>
      rs.map((r) => {
        const c = r.querySelectorAll('td')[j]?.cloneNode(true) as HTMLElement;
        c.querySelectorAll('.katex').forEach((k) => k.replaceWith(`$${k.querySelector('annotation')?.textContent ?? ''}$`));
        return c.textContent?.trim();
      }),
    i,
  );
/** 一个 KaTeX 公式的 TeX 原文里含有 s */
const tex = (loc: Locator, s: string) => expect(loc.locator('annotation[encoding="application/x-tex"]', { hasText: s }), s).not.toHaveCount(0);
const WINDOW = ['2606.16899', '2608.20061', '2609.08690', '2611.15291', '2611.31166'];

test('the table compares the standard parameterization, μP and CompleteP on what each scales, with no empty board', async ({ page }) => {
  await page.goto(URL);
  const fig = page.locator('figure.cmp');
  await expect(fig.locator('thead th')).toHaveText(['参数化', '隐藏层的 Adam 学习率', '输出层的初始化方差', '输出层的乘子', '残差分支的乘子', '隐藏层的 weight decay']);
  await expect(fig.locator('tbody th')).toHaveText(['标准参数化', 'μP', 'CompleteP']);
  await expect(fig.locator('thead th.cmp__key')).toHaveText('隐藏层的 Adam 学习率');
  await expect(fig.locator('tbody td.cmp__key')).toHaveCount(3);
  // 前四列和 solutions/optimization/mup_lr.py 的 rules 一样，weight decay 一列和 weight_decay_for 一样（test_the_compare_cells_are_the_rules 逐格核对）
  expect(await column(page, 0)).toEqual(['$\\eta_0$', '$\\eta_0/m_w$', '$\\eta_0/m_w$']);
  expect(await column(page, 1)).toEqual(['$\\sigma_0^2/m_w$', '$\\sigma_0^2$', '$\\sigma_0^2$']);
  expect(await column(page, 2)).toEqual(['1', '$1/m_w$', '$1/m_w$']);
  expect(await column(page, 3)).toEqual(['1', '1', '$1/m_L$']);
  expect(await column(page, 4)).toEqual(['$\\lambda_0$', '$\\lambda_0$ 或 $\\lambda_0 m_w$', '$\\lambda_0 m_w$']);
  await expect(fig.locator('.cmp__panel')).toHaveCount(0);
  await expect(fig.locator('.cmp__board')).toBeHidden();
  const cap = fig.locator('figcaption');
  for (const t of [
    '每一格是相对基准模型（宽',
    '是这一层在基准模型上的学习率、初始化方差和 weight decay',
    '底色突出的一列「隐藏层的 Adam 学习率」是标准参数化和 μP 的分别',
    '标准参数化和 μP 两行照 2203.03466 v2 的表 8，标准参数化是表里括号中的那一种',
    'CompleteP 一行照 2505.01618 v4 的表 1（pre-LN 的 Transformer、AdamW，',
    '学习率、初始化方差和乘子都和表 8 一样，它的标准参数化连初始化方差也不随宽度变。',
    '2203.03466 v2 的表 3 是 μP 等价的另一种写法，输出层不乘',
    '嵌入的初始化方差和学习率、输出层的学习率都不变。',
    '2505.01618 v4 表 1 还按宽度（CompleteP 在残差块里也按深度）缩 AdamW 的',
    '2203.03466 v2 的定义 4.1 把 attention 的 logit 换成',
    '「隐藏层的 weight decay」一列两篇论文不一致。',
    '2203.03466 v2 附录 B.3 说 AdamW 的 weight decay 不随宽度变',
    '和 2405.13698 v3 式 (15) 一样',
    '所以 μP 一格写了两种。',
    '从 40M 的代理迁到 6.7B 的 GPT-3，调参花了预训练的 7%。',
    '1.5B 不算嵌入的参数、每个参数 20 个 token 时，CompleteP 比 μP 的算力降低 11.8%（最优的宽深比）和 34.4%（179 层），这是按拟合的 loss 和算力的幂律算的。',
    '本页「手撕」一节的 rules 算前四列，测试核对了每一格。',
  ])
    await expect(cap, t).toContainText(t);
  for (const s of ['m_w = d/d_0', 'm_L = L/L_0', 'm_w = m_L = 1', '1/\\text{fan-in}^2', '\\alpha = 1', 'q^\\top k/d_k', '\\eta\\lambda']) await tex(cap, s);
  // 图注和表里不放 2026 年 6 月以后的论文
  await expect(fig).not.toContainText(/26(0[6-9]|1[0-2])\.\d{5}/);
  await expectFiguresFit(page);
});

test('the page has five questions without a 手撕 question, shows the optional solution, pins the numbers of its answers and keeps window papers in the answers', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  for (const [type, n] of [['概念', 2], ['计算', 1], ['对比', 1], ['开放', 1], ['手撕', 0]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('#overview .stat__v')).toHaveText(['7%', '1/L', '34.4%']);
  const overview = page.locator('#overview');
  for (const t of [
    '从 13M 的代理迁到 350M 的模型、从 40M 的代理迁到 6.7B 的 GPT-3，后者调参只花了预训练的 7%',
    '2505.01618 在 2 到 128 层之间迁移了超参',
    '从 40M 的代理（宽 256）迁到 6.7B 的 GPT-3（宽 4096、32 个残差块），调参只花了预训练的 7%',
    '论文说它同时看模型和数据的大小（§6）',
    '它比 μP 的算力降低 11.8%（最优的宽深比）和 34.4%（179 层）',
    '610M、每个参数 20 个 token 时看到最优的比例在 batch 63 到 2016 个序列之间都约是 0.21',
    '对齐到 AdamW 的 0.2，就能直接用 AdamW 调好的学习率和 weight decay（2502.16982 v1 §2.2、§3.2）',
    '2411.15124 v5 的 SFT 是 8B 用',
  ])
    await expect(overview, t).toContainText(t);
  for (const s of ['1.084\\,(D/N)^{-0.527}', '\\eta_{\\text{opt}} = 0.3118\\,C^{-0.1250}', 'B_{\\text{opt}} = 0.2920\\,C^{0.3271}', 'm_L^{-\\alpha}', 'm_L^{\\alpha-1}', '1/\\sqrt L', '5\\times10^{-6}', '2\\times10^{-6}'])
    await tex(overview, s);
  await expect(overview).not.toContainText(/26(0[6-9]|1[0-2])\.\d{5}/);

  const drift = page.locator('#interview .qi[data-qid="hpxfer-drift"]');
  for (const t of [
    '（本页的读法）',
    '（示意，固定种子 0）',
    '走 3 步 Adam',
    '宽从 64 到 1024',
    '矩阵的输出（ReLU 之前）变化的均方根从 0.41 涨到 4.38，是 10.7 倍，每加宽一倍都变大',
    '五个宽度都在 0.41 到 0.44 之间',
    '10 层、宽 256（8 个 head、每个 32 维）',
    '约 13M 参数',
    '随机试 256 组超参',
    '从 Megatron 默认超参的 1.731 降到 1.683',
    '目标是它的 168 倍',
    '调参花了预训练的 7%，按附录 F.4 的式子算是 6.5%（本页算的）',
    '验证 loss 是 1.98，重新训的 6.7B 是 2.03',
    '两倍大的 13B',
    '各不低于 256、4、32、128、5000',
    '1.2B 以内',
    '20% 到 30% 的等效 token 加速',
  ])
    await expect(drift, t).toContainText(t);
  for (const s of ['10^{-2}', '10^5', '10^6', '\\eta\\lVert x\\rVert_1', '1/\\text{fan-in}']) await tex(drift, s);

  const derive = page.locator('#interview .qi[data-qid="hpxfer-derive"]');
  for (const t of ['（本页的推导）', '（本页的读法）', '（本页的测试核对了，表 3 和表 8 的输出层走 5 步 Adam 逐位一样）', '引理 J.1', '（定义 4.1）', '附录 D.2', '同一张表把 Muon 的两种学习率规则称为有争议的，本页不引它给 Muon 的规则。'])
    await expect(derive, t).toContainText(t);
  for (const s of [
    '\\Delta W = -\\eta\\operatorname{sign}(gx^\\top)',
    '(\\Delta Wx)_i = -\\eta\\operatorname{sign}(g_i)\\lVert x\\rVert_1',
    'c = 1/m_w',
    'c^2\\sigma_0^2 = \\sigma_0^2/m_w^2',
    'c\\,\\eta_0 = \\eta_0/m_w',
    'q^\\top k/\\sqrt{d_k}',
    '1/d_{\\text{in}}',
  ])
    await tex(derive, s);

  const calc = page.locator('#interview .qi[data-qid="hpxfer-calc"]');
  for (const t of [
    '标准参数化下三层都用',
    '（本页算的，测试核对了）',
    '2505.01618 v4 的基准模型正是宽 256、2 层',
    '要乘上 16（2405.13698 v3 式 (15)',
    '就是代理的 16 倍',
    '从 63 到 2016 个序列，最优的比例都稳定在 0.21 左右',
    '262144 个 token',
    '比例 0.21 给出',
    '约 0.20（本页算的）',
    '每个参数 1 个 token 时是 1.084，20 个时 0.224，1000 个时 0.028（本页按拟合算的',
    '从约 1.0 降到 0.01',
    '不是比例固定时的 0.5（本页算的）',
    '1,800 次预训练',
    '总参数 12B、只激活 1/64 专家',
    '10T token',
    '总参数 155B、激活 17B',
  ])
    await expect(calc, t).toContainText(t);
  for (const s of [
    'm_w = 4096/256 = 16',
    '10^{-2}/16 = 6.25\\times10^{-4}',
    '1/256',
    'm_L = 32/2 = 16',
    '1.5625\\times10^{-4}',
    'D = 20\\times610\\text{M} = 1.22\\times10^{10}',
    '\\eta = 10^{-3}',
    '\\lambda \\approx 0.10',
    '2^{-0.527}',
    '2^{-1}\\cdot2^{0.527} = 2^{-0.473}\\approx 0.720',
    'R^2 = 0.95',
  ])
    await tex(calc, s);

  const cmp = page.locator('#interview .qi[data-qid="hpxfer-compare"]');
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  for (const t of [
    '在图上看。',
    '是基准的 1 倍',
    '隐藏层的 weight decay 是 1 倍、1 倍或 16 倍、16 倍（本页算的）',
    '只有残差分支一列看',
    '在 2 到 128 层之间迁移了超参（300M token、batch 128、',
    '发现 7',
    '附录 D.4',
    '两种说法在宽的模型上给的',
    '11.8%（最优的宽深比，宽 1984、32 层）和 34.4%（宽 832、179 层）',
    '表 2 写的是 −19.6% 和 −23.7%',
    '宽深比低到 11.8 时仍离算力最优不到 1%，μP 只能低到 38.7',
  ])
    await expect(cmp, t).toContainText(t);
  for (const s of ['1/16', '\\lambda_0 = 0', '\\alpha = 0.5', '\\eta\\lambda']) await tex(cmp, s);

  const plan = page.locator('#interview .qi[data-qid="hpxfer-plan"]');
  for (const t of [
    '宽 256、4 层、batch 32、序列 128、5000 步这样的量级',
    '7B（30 层、宽 4096、序列 4096、2.0T token）',
    '（本页算的）',
    'AdamW 通常的 0.2 到 0.4 对齐',
    "adjust_lr_fn='match_rms_adamw'",
    '2.15.0 还多了一种 spectral_unclamped，2.12.0 没有',
    '线性衰减，warmup 占 3%，2 个 epoch，batch 128（表 11、§4.3）',
    '的 1/84',
    'Kaplan 和 Chinchilla 的结论不一致的原因之一',
    '1B 到 7B 的模型上',
    '实验里通常是 1 个',
    '见「Batch 大小与梯度噪声尺度：临界 batch 与换 batch 的规则」那一页。',
    '见「Scaling law：Kaplan、Chinchilla 与怎样拟合」那一页。',
    '细节见「Muon 与 MuonClip：Newton–Schulz 正交化」那一页。',
    '见「LoRA：低秩更新、α/r 与合并回去」那一页。',
    '见「灾难性遗忘：怎样测、为什么 SFT 忘得多、怎样缓解」那一页。',
    '见「RL scaling：ProRL 与 ScaleRL」那一页。',
  ])
    await expect(plan, t).toContainText(t);
  for (const s of [
    '\\eta_{\\text{opt}} = 0.3118\\,C^{-0.1250}',
    'B_{\\text{opt}} = 0.2920\\,C^{0.3271}',
    '10^{17}',
    '2\\times10^{19}',
    '10^{20}',
    'C \\approx 8.46\\times10^{22}',
    '4.2\\times10^{-4}',
    '9.2\\times10^6',
    '2304\\times4096 = 9437184',
    '0.2\\sqrt{\\max(d_{\\text{out}}, d_{\\text{in}})}',
    '\\sqrt{\\max(1, d_{\\text{out}}/d_{\\text{in}})}',
    '5\\times10^{-6}',
    '2\\times10^{-6}',
    '1/L',
  ])
    await tex(plan, s);

  const code = page.locator('figure.ac');
  await expect(code.locator('.ac__file')).toHaveText('solutions/optimization/mup_lr.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def depth_scaling(m_L, alpha):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(9); // 8 个 @step，加上第 1 步之前 depth_scaling 的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(0);
  for (const t of ['return m_L ** -alpha, m_L ** (alpha - 1)', "r.update(residual=res, hidden_lr=r['hidden_lr'] * lr)", 'lam = B / (eta * ratio * D)', 'W[i] = W[i] - lrs[i] * step'])
    await expect(code).toContainText(t);
  for (const t of ['def adam_lrs', 'def timescale_ratio', 'def power_lines_ratio', 'def deepseek_optimum', 'def _check_pos', 'def _forward']) await expect(code).not.toContainText(t);

  const prose = page.locator('.prose');
  await expect(prose.locator('mark')).toHaveCount(1);
  for (const t of [
    'AdamW 的时间尺度和它占训练的比例，见「AdamW 与 weight decay：解耦、时间尺度与平衡范数」那一页。',
    'Muon 把更新的均方根对齐到 AdamW、沿用它的超参，见「Muon 与 MuonClip：Newton–Schulz 正交化」那一页。',
    '学习率在训练中怎样变（warmup、衰减），见「学习率调度：warmup、余弦、WSD 与 schedule-free」那一页。',
    'batch 多大合适、换 batch 时学习率怎样跟，见「Batch 大小与梯度噪声尺度：临界 batch 与换 batch 的规则」那一页。',
    '把误差不超过最小值 0.25% 的超参都算作接近最优',
    '（倍数、学习率、batch、数据量都是正的有限数',
    '固定种子 0 下的二十个数',
    '标准参数化每次加宽都变大、μP 下最大的不到最小的 1.1 倍',
    '宽 32 到 512 时也是这样',
    '和模型的输出变化的均方根。',
    '走 1 步、3 步一样',
    '只用 numpy、math 和标准库的 numbers、decimal。',
  ])
    await expect(prose, t).toContainText(t);
  for (const s of [
    'h_{\\ell+1} = h_\\ell + L^{-\\alpha}F_\\ell(h_\\ell)',
    '\\lambda_{\\text{opt}} = \\frac{B}{\\eta D\\cdot 1.084\\,(D/N)^{-0.527}}',
    'D^{-0.473}',
    'M = 72\\,n_{\\text{layer}}d_{\\text{model}}^2 + 12\\,n_{\\text{layer}}d_{\\text{model}}l_{\\text{seq}}',
    '\\alpha \\ge 0.5',
    '\\alpha \\le 1',
    '\\beta_1 = 0.9',
    '\\beta_2 = 0.999',
    '\\epsilon = 10^{-8}',
    '3\\times10^{-3}',
    'm_w = 16',
    'm_L = 4',
  ])
    await tex(prose, s);
  for (const id of WINDOW) {
    await expect(prose, id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
});

test('lr-schedules, batch-size-noise-scale, adamw-weight-decay and muon list it as related both ways and point here, scaling-laws, instruction-tuning and rl-scaling point here, and it is the ninth page of the module', async ({ page }) => {
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['adamw-weight-decay', 'muon', 'lr-schedules', 'batch-size-noise-scale']);
  const CASES = [
    ['optimization/adamw-weight-decay/', '.prose', true, `模型变宽、batch 或数据量变了时`, `μP 下 weight decay 该不该随宽度变，见${TITLE}。`],
    ['optimization/muon/', '.prose', true, '更新的均方根对齐 AdamW 以后，学习率和 weight decay 怎样从小模型迁到大模型', `，见${TITLE}。`],
    ['optimization/lr-schedules/', '.prose', true, '峰值学习率本身怎样随宽度、深度和 token 数迁移', `，见${TITLE}。`],
    ['optimization/batch-size-noise-scale/', '.prose', true, '模型变宽、变深时学习率怎样迁移', `，见${TITLE}。`],
    ['pretraining/scaling-laws/', '.prose', false, '最优学习率和 weight decay 怎样随规模迁移', `，见${TITLE}。`],
    ['sft-peft/instruction-tuning/', '.prose', false, 'SFT 的学习率为什么要另外搜、和预训练的差多少', `，见${TITLE}。`],
    ['alignment-rl/rl-scaling/', '#interview', false, '和超参迁移本身', `，见${TITLE}。`],
  ] as const;
  for (const [p, where, listed, head, tail] of CASES) {
    await page.goto(p);
    await expect(page.locator('#related a[href$="optimization/hyperparameter-transfer/"]'), p).toHaveCount(listed ? 1 : 0);
    await expect(page.locator(where).filter({ hasText: head }).filter({ hasText: tail }), p).toHaveCount(1);
  }
  await page.goto('optimization/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids).toEqual([
    'sgd-momentum-adam',
    'adamw-weight-decay',
    'lion-sign-descent',
    'muon',
    'shampoo-soap',
    'optimizer-memory',
    'lr-schedules',
    'batch-size-noise-scale',
    'hyperparameter-transfer',
  ]);
  // 没有手撕题，但正文有「手撕」一节，卡片也写「含手撕」
  await expect(page.locator('article[data-topic="hyperparameter-transfer"]')).toContainText('5 道面试题 · 含手撕');
  // 首页的「优化器与训练动态」卡片：9 个知识点、6 + 5 + 5 + 6 + 5 + 5 + 6 + 6 + 5 = 49 道题
  await page.goto('');
  await expect(page.locator('a[data-module="optimization"]')).toContainText('9 个知识点 · 49 题');
});
```

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/hyperparameter-transfer.spec.ts`
Expected：`136 page(s) built`；`6 failed`（页面还不存在）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/optimization/hyperparameter-transfer.mdx`（`updated` 换成实施当天）：

```markdown
---
title: 超参怎样随规模迁移：μP、深度与 token 数
module: optimization
order: 9
summary: 在小模型上调好超参、直接用到大模型上，要求最优的超参不随规模漂移。用 Adam 时，一步更新每个坐标约动一个学习率，隐藏层把 fan-in 个坐标的变化加在一起，标准参数化下宽度翻倍时激活的变化也约翻倍，最优学习率跟着往小漂。μP 给隐藏层的 Adam 学习率和输出层的前向各乘上宽度倍数的倒数，嵌入的学习率不变，2203.03466 由此从 13M 的代理迁到 350M 的模型、从 40M 的代理迁到 6.7B 的 GPT-3，后者调参只花了预训练的 7%。深度上 CompleteP 再给每个残差分支乘上 1/L，2505.01618 在 2 到 128 层之间迁移了超参。正则化不随模型大小迁移；按 AdamW 的时间尺度，batch 翻倍时 weight decay 跟着翻倍，每个参数的 token 越多，最优的时间尺度占训练的比例越小。
keyPoints:
  - 'μTransfer（2203.03466 v2 算法 1）：模型按 μP 参数化，调一个窄一些（或浅一些）的代理，把调好的超参照搬到目标模型。从 13M 的代理迁到 `BERT`-large（350M），调参的总算力约等于训一次 `BERT`-large；从 40M 的代理（宽 256）迁到 6.7B 的 GPT-3（宽 4096、32 个残差块），调参只花了预训练的 7%。能迁的是和优化有关的超参、初始化和乘子，正则化（dropout、weight decay）不能，论文说它同时看模型和数据的大小（§6）。'
  - 'μP 的宽度规则（2203.03466 v2 表 8 的写法，$m_w = d/d_0$ 是宽度倍数）：隐藏层的初始化方差和 Adam 学习率都按 $1/\text{fan-in}$，即乘上 $1/m_w$；输出层的前向乘上 $1/m_w$，初始化方差和学习率不变；嵌入的都不变。理由是 Adam 一步每个坐标约动 $\eta$，更新和输入对齐时隐藏层的 $\Delta Wx$ 按 fan-in 涨。表 3 是等价的另一种写法，输出层不乘，初始化方差 $1/\text{fan-in}^2$、Adam 学习率 $1/\text{fan-in}$。'
  - 'CompleteP（2505.01618 v4 表 1，pre-LN 的 Transformer、AdamW）：每个残差分支乘上 $m_L^{-\alpha}$，$\alpha = 1$ 是 CompleteP（$1/L$），$\alpha = 0.5$ 是 $1/\sqrt L$；隐藏层的 Adam 学习率再乘 $m_L^{\alpha-1}$，CompleteP 的不随深度变。只有 $\alpha = 1$ 在深度上可靠地迁移超参、每层都不在懒惰区。1.5B 不算嵌入的参数、每个参数 20 个 token 时，它比 μP 的算力降低 11.8%（最优的宽深比）和 34.4%（179 层），$\alpha = 0.5$ 反而比 μP 差。'
  - 'weight decay：AdamW 的时间尺度 $\tau = 1/(\eta\lambda)$ 步，占总步数 $D/B$ 的比例是 $B/(\eta\lambda D)$。2505.13738 v2 在 610M、每个参数 20 个 token 时看到最优的比例在 batch 63 到 2016 个序列之间都约是 0.21，最优的 $\lambda$ 和 $B$ 成正比；跨每个参数的 token 数拟合出最优比例 $1.084\,(D/N)^{-0.527}$。比例不变时，学习率按 μP 乘上 $1/m_w$，$\lambda$ 就要乘上 $m_w$（2405.13698 v3 式 (15)、2505.01618 v4 表 1）；2203.03466 v2 附录 B.3 却说 weight decay 不随宽度变，两边不一致。'
  - '按算力外推、换优化器和后训练：2401.02954 v1 式 (1) 拟合出 $\eta_{\text{opt}} = 0.3118\,C^{-0.1250}$、$B_{\text{opt}} = 0.2920\,C^{0.3271}$（$C$ 从 $10^{17}$ 到 $2\times10^{19}$ 拟合，在 $10^{20}$ 上验证）。Muon 把更新的均方根对齐到 AdamW 的 0.2，就能直接用 AdamW 调好的学习率和 weight decay（2502.16982 v1 §2.2、§3.2）。后训练的学习率要另外搜，2411.15124 v5 的 SFT 是 8B 用 $5\times10^{-6}$、70B 用 $2\times10^{-6}$。'
stats:
  - { value: "7%", label: "2203.03466 v2 从 40M 的代理迁到 6.7B 的 GPT-3 时，调参花的算力占预训练的比例" }
  - { value: "1/L", label: "CompleteP 给每个残差分支乘的数（2505.01618 v4 式 (1) 取 α = 1，L 是层数）" }
  - { value: "34.4%", label: "1.5B 不算嵌入的参数、每个参数 20 个 token、179 层时 CompleteP 比 μP 降低的算力（2505.01618 v4 表 2；最优的宽深比时是 11.8%）" }
questions:
  - id: hpxfer-drift
    type: 概念
    q: 标准参数化下用 Adam 训练，最优学习率为什么随宽度漂移？μTransfer 的流程是什么，它的两个例子各从多大迁到多大、花了多少？哪些超参能迁、哪些不能？
    a: |
      - **为什么漂移。** Adam 一步每个坐标的大小约是 $\eta$（第一步不算 $\epsilon$ 时正好是 $\eta$ 乘梯度的符号）。隐藏层的输出 $Wx$ 每个坐标是 $d$ 项的和，更新和输入对齐时 $\Delta Wx$ 的每个坐标约是 $\eta\lVert x\rVert_1$，随 fan-in 线性涨；2405.13698 v3 §1 用同一个论证说明 μP 为什么让 Adam 的学习率按 $1/\text{fan-in}$ 缩。所以学习率不变、宽度翻倍时，每一步隐藏激活的变化也约翻倍，最优的学习率只好跟着变小（本页的读法）。本页「手撕」一节的坐标检查（示意，固定种子 0）：三层的 MLP 走 3 步 Adam、学习率 $10^{-2}$，宽从 64 到 1024，标准参数化下中间那个 $d\times d$ 矩阵的输出（ReLU 之前）变化的均方根从 0.41 涨到 4.38，是 10.7 倍，每加宽一倍都变大；μP 下五个宽度都在 0.41 到 0.44 之间。
      - **流程。** 2203.03466 v2 的算法 1 只有三步：目标模型按 μP 参数化；调一个窄一些（或浅一些）的版本；把调好的超参照搬过去。附录 A 说，按它的论证和实验，μP 是 abc 参数化里唯一能这样零样本迁移的；表 3、表 8、表 9 是同一个 μP 的几种写法。
      - **两个例子。** `BERT` 的代理是 10 层、宽 256（8 个 head、每个 32 维）的 `BERT`-prototype，约 13M 参数；在它上面随机试 256 组超参、每组 $10^5$ 步，总算力约等于训一次 `BERT`-large 的 $10^6$ 步，一次给 `BERT`-base 和 `BERT`-large 都定了超参，这次宽度和深度都变了。`BERT`-large 的测试 loss 从 Megatron 默认超参的 1.731 降到 1.683，不用 μP 直接照搬时训练发散（表 6）。GPT-3 的目标是 32 个残差块、宽 4096 的 6.7B（用相对位置的 attention），代理只把宽度缩到 256、约 40M，目标是它的 168 倍；调参花了预训练的 7%，按附录 F.4 的式子算是 6.5%（本页算的）。验证 loss 是 1.98，重新训的 6.7B 是 2.03（表 7，分词是自定义的，和文献的数不能比），论文还说在它的评测上和两倍大的 13B 相当。论文自己指出的差别是，重新训的基线误用了绝对位置的 attention，μP 的模型用 FP32 训、原来的用 FP16，学习率的日程在代理上选了线性衰减、原来的是 cosine。
      - **能迁和不能迁。** 表 1 说能迁的是和优化有关的超参（学习率、动量、Adam 的 $\beta$、学习率的日程）、每层的初始化方差和参数的乘子，不能迁的是正则化（dropout、weight decay 等）；§6 说控制过拟合要多少正则同时看模型和数据的大小，只按模型大小定的参数化不该指望它迁移。能跨的维度是宽度、深度、batch、训练时长、序列长度，除宽度以外都只在 Transformer 上做过实验验证。§6.1 说，宽、深、batch、序列长度、步数各不低于 256、4、32、128、5000，目标规模也在实验覆盖的范围里时，超参一般能迁；最好的初始化标准差在深度上迁不好，深度上的迁移只对 pre-LN 的 Transformer 成立。
      - **追问：weight decay 能换成别的办法吗？** 2026 年的 2606.16899（5 位作者，只看了摘要）：摘要说，用常数、解耦的 weight decay 时，新优化器相对 AdamW 的优势随模型和数据变大而变小；Hyperball 给 Adam 或 Muon 这样的基础优化器，把权重矩阵和它的更新的 Frobenius 范数都固定成常数。摘要说，在 1.2B 以内的 `Qwen3` 风格的模型上，Muon 加 Hyperball 比用 weight decay 的基线有 20% 到 30% 的等效 token 加速，学习率在宽度和深度上也比用解耦的 weight decay 时迁移得好。
  - id: hpxfer-derive
    type: 概念
    q: 用 Adam 时，μP 为什么让隐藏层的学习率按 $1/\text{fan-in}$ 缩、嵌入的不缩？输出层为什么要乘 $1/m_w$，2203.03466 的表 3 和表 8 为什么是同一个参数化？为什么常把输出层和 query 初始化成 0？
    a: |
      - **隐藏层。** Adam 第一步不算 $\epsilon$ 时是 $\Delta W = -\eta\operatorname{sign}(gx^\top)$，它的第 $(i, j)$ 个元素是 $-\eta\operatorname{sign}(g_i)\operatorname{sign}(x_j)$，所以 $(\Delta Wx)_i = -\eta\operatorname{sign}(g_i)\lVert x\rVert_1$（本页的推导）。$x$ 的每个坐标是 $\Theta(1)$ 时 $\lVert x\rVert_1$ 和 fan-in 成正比，要每个坐标的变化不随宽度变，$\eta$ 就要乘上 $1/m_w$。2405.13698 v3 §1 的说法是 $\Delta y_i$ 约是 fan-in 乘 $\Delta W_{ij}$，Adam 下 $\Delta W_{ij}$ 约是 $\eta$，所以 $\eta$ 按 $1/\text{fan-in}$ 缩；它也说 2203.03466 只看最初的更新相对随机初始权重的大小，没有说 weight decay 该怎样随模型大小变。
      - **嵌入不缩。** 嵌入的输入是词表上的 one-hot，fan-in 是词表的大小，不随宽度变；一个 token 只取出一行，每个输出坐标只受一个参数的更新，变化约是 $\eta$，和宽度无关（本页的读法）。偏置也一样，2203.03466 v2 表 8 的说明把输入、输出的权重和偏置都算作向量类的参数，它们的初始化方差和学习率随宽度的缩放相同。附录 B 说，把无穷维映到有限维的权重要带一个 $1/\text{fan-in}$ 量级的乘子，输出层的 logit 和 attention 的 logit 都是这样，所以 attention 用 $q^\top k/d_k$ 而不是 $q^\top k/\sqrt{d_k}$（定义 4.1）。
      - **输出层乘 $1/m_w$。** $f = c\,Wa$，$a$ 是 $d$ 维的。更新带来的部分是 $c\,\Delta Wa$，按上面的推导约是 $c\,\eta\lVert a\rVert_1$，要它不随宽度变就要 $c = 1/m_w$，这是表 8：乘子 $1/\text{fan-in}$，初始化方差和学习率都不变。表 3 不乘，直接把 $cW$ 当作参数：它的初始化方差是 $c^2\sigma_0^2 = \sigma_0^2/m_w^2$；Adam 的一步不看梯度的尺度（不算 $\epsilon$），$cW$ 每步动的是 $W$ 动的 $c$ 倍，所以学习率是 $c\,\eta_0 = \eta_0/m_w$。两种写法的输出每一步都一样（本页的测试核对了，表 3 和表 8 的输出层走 5 步 Adam 逐位一样）。论文说表 8 由表 3 经引理 J.1 推出，好处是输入和输出的权重可以共享。
      - **初始化成 0。** 附录 D.2 说，μP 下初始化时的输出近似一个方差和宽度成反比的高斯过程，宽的模型上趋于 0，窄的代理上却不是，所以输出层的初始化方差取 0 时，大小模型的最优超参对得更齐。query 的矩阵初始化成 0，初始化时 $q = 0$，attention 的 logit 不管多宽都是 0。论文说实验里这样改没有坏处。
      - **算子范数的视角。** 2603.09952 v1 的摘要说，它把 AdamW、Muon 这些优化器看作某种矩阵算子范数下的最速下降，提出一族按均值归一化的算子范数，由此得到的随宽度调学习率的规则把 μP 当作特例（§2.4 的表里 Adam 对应 $1/d_{\text{in}}$）；摘要还说 Muon 的光滑常数在最坏情况下随宽度的平方根涨，它提出的按行归一化的优化器不随宽度涨。同一张表把 Muon 的两种学习率规则称为有争议的，本页不引它给 Muon 的规则。
  - id: hpxfer-calc
    type: 计算
    q: 代理模型宽 256、2 层，Adam 的学习率调到 $10^{-2}$；目标模型宽 4096、32 层。按 μP 和 CompleteP，隐藏层、嵌入、输出层的学习率和残差分支的乘子各是什么，$\alpha = 0.5$ 呢？AdamW 的比例 $B/(\eta\lambda D)$ 不变时，宽度、batch、数据量变了，$\lambda$ 各要怎样改？按 2505.13738 拟合的最优比例，数据量翻倍时 $\lambda$ 要乘上什么数？
    a: |
      - **宽度。** $m_w = 4096/256 = 16$。μP 按表 8 的写法，隐藏层的 Adam 学习率是 $10^{-2}/16 = 6.25\times10^{-4}$，嵌入和输出层的都还是 $10^{-2}$，输出层的前向乘上 $1/16$，隐藏层的初始化方差是代理的 $1/16$。按表 3 的写法，输出层不乘，学习率也是 $6.25\times10^{-4}$，初始化方差是代理的 $1/256$。标准参数化下三层都用 $10^{-2}$（本页算的，测试核对了）。
      - **深度。** $m_L = 32/2 = 16$，2505.01618 v4 的基准模型正是宽 256、2 层。CompleteP 给每个残差分支乘上 $1/16$，隐藏层的学习率不随深度变，仍是 $6.25\times10^{-4}$；$\alpha = 0.5$ 时分支乘上 $1/4$，隐藏层的学习率再乘 $1/4$，是 $1.5625\times10^{-4}$（本页算的）。μP 不改深度上的任何东西，2505.01618 v4 的发现 1 说，标准参数化、μP 和 $\alpha = 0.5$ 在层数变化时最优超参都不一样。
      - **宽度和 weight decay。** 比例 $B/(\eta\lambda D)$ 不变而 $\eta$ 乘上 $1/16$ 时，$\lambda$ 要乘上 16（2405.13698 v3 式 (15)，2505.01618 v4 表 1 也这样取）。2203.03466 v2 附录 B.3 说 weight decay 不随宽度变，照它做时 $\lambda$ 不变，时间尺度 $1/(\eta\lambda)$ 就是代理的 16 倍。
      - **batch 和数据量。** 比例定了，$\lambda$ 就是 $B/(\eta D)$ 再除以这个比例，$B$ 翻倍时 $\lambda$ 翻倍，$D$ 翻倍时减半。2505.13738 v2 的图 2 说，610M、每个参数 20 个 token 时，batch 从 63 到 2016 个序列，最优的比例都稳定在 0.21 左右。照这个例子取 $D = 20\times610\text{M} = 1.22\times10^{10}$ 个 token、batch 128 个 2048 token 的序列（262144 个 token）、$\eta = 10^{-3}$，比例 0.21 给出 $\lambda \approx 0.10$，batch 翻倍时约 0.20（本页算的）。
      - **按拟合的比例。** 2505.13738 v2 拟合出最优比例 $1.084\,(D/N)^{-0.527}$，每个参数 1 个 token 时是 1.084，20 个时 0.224，1000 个时 0.028（本页按拟合算的；论文正文写的是从约 1.0 降到 0.01，本页用拟合的数）。$N$ 不变、$D$ 翻倍时比例乘上 $2^{-0.527}$，$\lambda$ 乘上 $2^{-1}\cdot2^{0.527} = 2^{-0.473}\approx 0.720$，不是比例固定时的 0.5（本页算的）。
      - **追问：MoE 和更长的训练呢？** 2026 年的 2609.08690（6 位作者，只看了摘要）：摘要说，最优的学习率和 batch 随 MoE 的激活比例变，单看总参数或激活参数都解释不了；稀疏度固定时，最优 batch 是训练 token 数的幂律，最优学习率随算力变、对模型大小和数据量的分配不敏感，激活比例在两个关系里都是另乘的一个幂律因子。摘要说，它做了 1,800 次预训练，在一个留出的、总参数 12B、只激活 1/64 专家的极稀疏 MoE 上，预测的超参离实测的最优值很近。同年的 2608.20061（5 位作者，只看了摘要）：摘要说，它给带 MLA 和 Muon 的 MoE 写了 μP 的改编，最优学习率在宽度缩放的模型之间一致地迁移；再对小代理在有限预算上的最优值做线性回归，把理想的学习率外推到 10T token 这样的训练长度（$R^2 = 0.95$）。摘要说，它用这套方法从头预训练了总参数 155B、激活 17B 的模型。
  - id: hpxfer-compare
    type: 对比
    q: 对照本页「图示」一节，标准参数化、μP、CompleteP 在宽度、深度变大时各改了什么？weight decay 呢？什么时候需要 CompleteP？
    a: |
      - **宽度。** 三种都让隐藏层的初始化方差按 $1/\text{fan-in}$ 缩。标准参数化的学习率都不变、输出层不乘；μP 和 CompleteP 给隐藏层的 Adam 学习率和输出层的前向各乘 $1/m_w$，输出层的初始化方差不变，嵌入和输出层的学习率不变。
      - **在图上看。** $m_w$、$m_L$ 都是 16 时（宽从 256 到 4096、层数从 2 到 32），隐藏层的 Adam 学习率在标准参数化下是基准的 1 倍，μP 和 CompleteP 下是 $1/16$；输出层的初始化方差是 $1/16$、1 倍、1 倍；输出层的乘子是 1、$1/16$、$1/16$；残差分支的乘子是 1、1、$1/16$；隐藏层的 weight decay 是 1 倍、1 倍或 16 倍、16 倍（本页算的）。只有残差分支一列看 $m_L$。
      - **深度。** μP 不改深度上的东西。2505.01618 v4 的发现 1、2 说，标准参数化、μP 和 $\alpha = 0.5$ 在层数变化时最优超参都不一样，只有 CompleteP 在深度上可靠地迁移（每个参数 20 个 token），它在 2 到 128 层之间迁移了超参（300M token、batch 128、$\lambda_0 = 0$）。$\alpha = 0.5$ 也能让初始化稳定，但层数变多时残差块渐近地变成线性的（懒惰区）；发现 7 说，只有 $\alpha = 1$ 同时做到稳定的训练、最大的更新和完全的特征学习。
      - **weight decay。** 2203.03466 v2 附录 B.3 说 AdamW 的 weight decay 不随宽度变；2405.13698 v3 式 (15) 和 2505.01618 v4 表 1 乘上 $m_w$，让 $\eta\lambda$ 和时间尺度不变，后者的附录 D.4 说 CompleteP 不需要再按深度改 $\lambda$。两种说法在宽的模型上给的 $\lambda$ 差 $m_w$ 倍，用哪一种要在代理上比（本页的读法）。
      - **什么时候要 CompleteP。** 只在宽度上迁移时（像 2203.03466 的 GPT-3 例子，层数不变）μP 就够，层数也要从代理变到目标时用 CompleteP（本页的读法）。2505.01618 v4 在 1.5B 不算嵌入的参数、每个参数 20 个 token 时，CompleteP 比 μP 的算力降低 11.8%（最优的宽深比，宽 1984、32 层）和 34.4%（宽 832、179 层），$\alpha = 0.5$ 反而比 μP 差（表 2 写的是 −19.6% 和 −23.7%），这些都是按拟合的 loss 和算力的幂律算的。发现 6 说，CompleteP 让宽深比低到 11.8 时仍离算力最优不到 1%，μP 只能低到 38.7。
  - id: hpxfer-plan
    type: 开放
    q: 只能在 1B 以下做实验，要给一个 70B 的稠密模型定学习率、batch 和 weight decay，怎样做、各要注意什么？换成 Muon、或者做后训练时呢？
    a: |
      - **宽度和深度。** 模型先按 μP 参数化，深度也要外推时用 CompleteP（pre-LN），在更窄、更浅的代理上扫学习率、初始化和乘子（本页的读法）。2203.03466 v2 §6.1 的条件是代理不能太小（宽 256、4 层、batch 32、序列 128、5000 步这样的量级），目标也要在实验覆盖的范围里；最好的初始化标准差在深度上迁不好，深度上的迁移只对 pre-LN 成立。实现以后先做坐标检查，几个宽度上各走几步，每层激活的变化不该随宽度涨，本页「手撕」一节的 `coord_check` 是一个示意。
      - **token 数和 batch。** μP 只管宽度和深度，token 数和 batch 变了，学习率和 weight decay 还要再跟。2401.02954 v1 把最优学习率和 batch 拟合成算力的幂律 $\eta_{\text{opt}} = 0.3118\,C^{-0.1250}$、$B_{\text{opt}} = 0.2920\,C^{0.3271}$（$C$ 从 $10^{17}$ 到 $2\times10^{19}$ 拟合，在 $10^{20}$ 上验证），说很宽的一片 batch 和学习率上泛化误差都差不多，也说同样的算力下模型和数据的分配不同时最优值略有变化。按它式 (2) 的 $M$，7B（30 层、宽 4096、序列 4096、2.0T token）的 $C \approx 8.46\times10^{22}$，拟合给出学习率 $4.2\times10^{-4}$、batch 约 $9.2\times10^6$ 个 token（式 (1) 没写 batch 的单位，本页按表 2 的配置读成 token 数），它的表 2 用的是 $4.2\times10^{-4}$ 和 $2304\times4096 = 9437184$ 个 token（本页算的）。weight decay 按比例 $B/(\eta\lambda D)$ 定，$\lambda$ 和 $B$ 成正比，每个参数的 token 越多比例越小（2505.13738 v2）。batch 本身多大合适、换 batch 时学习率怎样跟，见「Batch 大小与梯度噪声尺度：临界 batch 与换 batch 的规则」那一页。2406.19146 说没有按规模调优化器是 Kaplan 和 Chinchilla 的结论不一致的原因之一，见「Scaling law：Kaplan、Chinchilla 与怎样拟合」那一页。
      - **Muon。** 2502.16982 v1 §2.2 把 Muon 的更新乘上 $0.2\sqrt{\max(d_{\text{out}}, d_{\text{in}})}$，让更新的均方根和 AdamW 通常的 0.2 到 0.4 对齐，说这样可以直接用 AdamW 调好的学习率和 weight decay，§3.2 的比较就直接用了 AdamW 的最优超参。`torch` 2.12.0、2.15.0 的 `torch.optim.Muon` 用 `adjust_lr_fn='match_rms_adamw'` 做这件事，默认的 `original` 乘的是 $\sqrt{\max(1, d_{\text{out}}/d_{\text{in}})}$；2.15.0 还多了一种 `spectral_unclamped`，2.12.0 没有。细节见「Muon 与 MuonClip：Newton–Schulz 正交化」那一页。
      - **后训练。** 2203.03466 v2 附录 F.3 微调 `BERT` 时没有迁移正则化一类的超参，说正则化是微调成功的关键。2411.15124 v5 的 SFT（`Llama 3.1` 的基座）搜过以后用 8B $5\times10^{-6}$、70B $2\times10^{-6}$，线性衰减，warmup 占 3%，2 个 epoch，batch 128（表 11、§4.3）；8B 的 $5\times10^{-6}$ 是上面 DeepSeek LLM 7B 预训练的 $4.2\times10^{-4}$ 的 1/84，但这是两个不同的模型族，只是一个例子（本页算的）。LoRA 的学习率怎样随秩变、比全量微调高多少，见「LoRA：低秩更新、α/r 与合并回去」那一页。学习率和遗忘，见「灾难性遗忘：怎样测、为什么 SFT 忘得多、怎样缓解」那一页。RL 后训练的超参能不能从小模型迁移，见「RL scaling：ProRL 与 ScaleRL」那一页。
      - **追问：深度上的迁移对别的优化器、对后训练成立吗？** 2026 年的 2611.15291（4 位作者，只看了摘要）：摘要说，CompleteP 为 Adam 一族给出 $1/L$ 的残差缩放，它对 Frank-Wolfe 和投影的非欧归一化最速下降（更新由线性极小化 oracle 决定）推出缩放规则，确认 $1/L$ 同样适用，但论证不同。摘要说，在 `nanoGPT`（`FineWeb`）、`DeiT`（`ImageNet`）和 `MLP-Mixer`（`CIFAR-10`）上，残差缩放取得合适时看到了学习率在深度上的迁移和特征学习。同年的 2611.31166（3 位作者，只看了摘要）：摘要说，它只训最后几个块（实验里通常是 1 个）来搜学习率，再按规则预测训任意多个块（包括全部）时的最优学习率；在 1B 到 7B 的模型上，有 FP32 主参数时最优学习率约和训的块数成反比，直接更新 BF16 的权重时约和它的平方根成反比。
papers:
  - { title: "Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer", arxiv: "2203.03466", year: 2022 }
  - { title: "DeepSeek LLM: Scaling Open-Source Language Models with Longtermism", arxiv: "2401.02954", year: 2024 }
  - { title: "How to set AdamW's weight decay as you scale model and dataset size", arxiv: "2405.13698", year: 2024 }
  - { title: "Resolving Discrepancies in Compute-Optimal Scaling of Language Models", arxiv: "2406.19146", year: 2024 }
  - { title: "Tulu 3: Pushing Frontiers in Open Language Model Post-Training", arxiv: "2411.15124", year: 2024 }
  - { title: "Muon is Scalable for LLM Training", arxiv: "2502.16982", year: 2025 }
  - { title: "Don't be lazy: CompleteP enables compute-efficient deep transformers", arxiv: "2505.01618", year: 2025 }
  - { title: "Power Lines: Scaling Laws for Weight Decay and Batch Size in LLM Pre-training", arxiv: "2505.13738", year: 2025 }
  - { title: "On the Width Scaling of Neural Optimizers Under Matrix Operator Norms I: Row/Column Normalization and Hyperparameter Transfer", arxiv: "2603.09952", year: 2026 }
  - { title: "Fantastic Pretraining Optimizers and Where to Find Them II: Hyperball Optimization", arxiv: "2606.16899", year: 2026 }
  - { title: "Let's Scale Step by Step: Compute-Efficient Hyperparameter Transfer for Large-Scale Mixture-of-Experts", arxiv: "2608.20061", year: 2026 }
  - { title: "Hyperparameter Scaling Laws Across MoE Sparsity", arxiv: "2609.08690", year: 2026 }
  - { title: "Learning Rate Transfer and Feature Learning Across Depth for Constrained Spectral Optimizers: Complete Scion", arxiv: "2611.15291", year: 2026 }
  - { title: "Precision-Aware Learning Rate Transfer Across Block Count in LLM Post-Training", arxiv: "2611.31166", year: 2026 }
related: [adamw-weight-decay, muon, lr-schedules, batch-size-noise-scale]
reviewed: false
updated: 2026-12-21
---

import Compare from '@/components/compare/Compare.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';

## 直觉

大模型上没法把每个超参都扫一遍，常用的办法是在小模型上调好，再搬到大模型上。这要求最优的超参不随模型变大而漂移。<mark>用 Adam 时，一步更新每个坐标约动一个学习率，隐藏层的矩阵把 fan-in 个坐标的变化加在一起，宽度翻倍时这一层输出的变化也约翻倍；标准参数化下最优学习率因此随宽度变小，μP 给隐藏层的 Adam 学习率和输出层的前向各乘上 $1/m_w$，让每层的变化不随宽度变。</mark>

层数变多时，每个残差分支的贡献加起来也会变大，CompleteP 再给每个分支乘上 $1/L$，让深度也能迁移。weight decay 是正则化，2203.03466 说它不能只按模型大小迁移；AdamW 的 weight decay 由时间尺度占训练的比例决定，batch、数据量和学习率变了，它也要跟着变。

AdamW 的时间尺度和它占训练的比例，见「AdamW 与 weight decay：解耦、时间尺度与平衡范数」那一页。Muon 把更新的均方根对齐到 AdamW、沿用它的超参，见「Muon 与 MuonClip：Newton–Schulz 正交化」那一页。学习率在训练中怎样变（warmup、衰减），见「学习率调度：warmup、余弦、WSD 与 schedule-free」那一页。batch 多大合适、换 batch 时学习率怎样跟，见「Batch 大小与梯度噪声尺度：临界 batch 与换 batch 的规则」那一页。

## 图示

<Compare
  label="标准参数化、μP、CompleteP 相对基准模型的取值：隐藏层的 Adam 学习率、输出层的初始化方差和乘子、残差分支的乘子、隐藏层的 weight decay"
  corner="参数化"
  columns={[
    { label: '隐藏层的 Adam 学习率', key: true },
    { label: '输出层的初始化方差' },
    { label: '输出层的乘子' },
    { label: '残差分支的乘子' },
    { label: '隐藏层的 weight decay' },
  ]}
  rows={[
    { name: '标准参数化', cells: ['$\\eta_0$', '$\\sigma_0^2/m_w$', '1', '1', '$\\lambda_0$'] },
    { name: 'μP', cells: ['$\\eta_0/m_w$', '$\\sigma_0^2$', '$1/m_w$', '1', '$\\lambda_0$ 或 $\\lambda_0 m_w$'] },
    { name: 'CompleteP', cells: ['$\\eta_0/m_w$', '$\\sigma_0^2$', '$1/m_w$', '$1/m_L$', '$\\lambda_0 m_w$'] },
  ]}
>
  <Fragment slot="caption">

每一格是相对基准模型（宽 $d_0$、$L_0$ 层）的取值，$m_w = d/d_0$、$m_L = L/L_0$，$\eta_0$、$\sigma_0^2$、$\lambda_0$ 是这一层在基准模型上的学习率、初始化方差和 weight decay；$m_w = m_L = 1$ 时三行一样。底色突出的一列「隐藏层的 Adam 学习率」是标准参数化和 μP 的分别，标准参数化下它不随宽度变，最优学习率就随宽度漂移。

标准参数化和 μP 两行照 2203.03466 v2 的表 8，标准参数化是表里括号中的那一种，隐藏层和输出层的初始化方差都按 $1/\text{fan-in}$；CompleteP 一行照 2505.01618 v4 的表 1（pre-LN 的 Transformer、AdamW，$\alpha = 1$）。2505.01618 v4 表 1 的 μP 一列，学习率、初始化方差和乘子都和表 8 一样，它的标准参数化连初始化方差也不随宽度变。2203.03466 v2 的表 3 是 μP 等价的另一种写法，输出层不乘，初始化方差 $1/\text{fan-in}^2$、Adam 学习率 $1/\text{fan-in}$。三行都一样、表里没有列出的是，隐藏层的初始化方差都乘上 $1/m_w$，嵌入的初始化方差和学习率、输出层的学习率都不变。2505.01618 v4 表 1 还按宽度（CompleteP 在残差块里也按深度）缩 AdamW 的 $\epsilon$，2203.03466 v2 的定义 4.1 把 attention 的 logit 换成 $q^\top k/d_k$。

「隐藏层的 weight decay」一列两篇论文不一致。2203.03466 v2 附录 B.3 说 AdamW 的 weight decay 不随宽度变；2505.01618 v4 表 1 的 μP 和 CompleteP 都乘上 $m_w$，和 2405.13698 v3 式 (15) 一样，理由是学习率乘了 $1/m_w$，要 $\eta\lambda$ 和时间尺度不变，$\lambda$ 就得乘上 $m_w$。所以 μP 一格写了两种。

代表结果是两篇论文各自报告的。2203.03466 v2 按 μP 从 40M 的代理迁到 6.7B 的 GPT-3，调参花了预训练的 7%。2505.01618 v4 在 1.5B 不算嵌入的参数、每个参数 20 个 token 时，CompleteP 比 μP 的算力降低 11.8%（最优的宽深比）和 34.4%（179 层），这是按拟合的 loss 和算力的幂律算的。本页「手撕」一节的 `rules` 算前四列，测试核对了每一格。

  </Fragment>
</Compare>

## 推导

**记号。** $d$ 是模型的宽度，$d_0$ 是调超参的基准模型（代理）的宽度，$m_w = d/d_0$ 是宽度倍数（2505.01618 记作 $m_N$，2203.03466 记作 $\tilde n$）。$L$ 是层数，$L_0$ 是基准模型的层数，$m_L = L/L_0$ 是深度倍数，本页不用 $L$ 表示 loss。fan-in 是一个矩阵的输入维数，隐藏层的矩阵是 $d$，嵌入的输入是词表上的 one-hot，fan-in 不随宽度变；$\Theta(1)$ 表示不随宽度变的量级。$\eta$ 是 Adam 的学习率，$\epsilon$ 是它分母里的小常数，$\beta_1$、$\beta_2$ 是两个矩的衰减率；$\eta_0$、$\sigma_0^2$、$\lambda_0$ 是一层在基准模型上的学习率、初始化方差和 weight decay。$W$ 是一个隐藏层的矩阵，$x$ 是它的输入，$g$ 是这一层输出上的梯度，$\Delta$ 表示一步的变化，$\operatorname{sign}$ 逐元素取符号，$\lVert x\rVert_1$ 是各元素绝对值之和，$i$、$j$ 是下标，$\Delta y_i$、$\Delta W_{ij}$ 是 2405.13698 的写法（一层输出的一个坐标和矩阵的一个元素）。$f$ 是模型的输出，$a$ 是最后一个隐藏层的激活（$d$ 维），$c$ 是输出层前向乘的数。$h_\ell$ 是第 $\ell$ 个残差块的输入，$F_\ell$ 是这个块的分支（attention 或 MLP），$\alpha$ 是 2505.01618 的深度指数（0.5 到 1）。$q$、$k$ 是一个 head 的 query 和 key，$d_k$ 是它们的维数（2203.03466 记作 $d$）。$\lambda$ 是 weight decay，$B$ 是 batch 大小，$D$ 是训练的总 token 数（$B$、$D$ 用同一个单位，$D/B$ 是总步数），$N$ 是参数量，$D/N$ 是每个参数的 token 数；$\tau = 1/(\eta\lambda)$ 是 AdamW 按步计的时间尺度，和「AdamW 与 weight decay：解耦、时间尺度与平衡范数」那一页一样，它占训练的比例 $B/(\eta\lambda D)$ 在 2505.13738 里也记作 $\tau$，本页写全；$\lambda_{\text{opt}}$ 是最优的 weight decay。$C$ 是训练的算力（浮点运算次数），$\eta_{\text{opt}}$、$B_{\text{opt}}$ 是 2401.02954 拟合的最优学习率和 batch（论文没写 batch 的单位，本页按它表 2 的配置读成 token 数），$M$ 是它的每个 token 不算嵌入的浮点运算，$n_{\text{layer}}$、$d_{\text{model}}$、$l_{\text{seq}}$ 是层数、宽度和序列长度；$R^2$ 是拟合的决定系数。$d_{\text{out}}\times d_{\text{in}}$ 是一个矩阵的形状，和「Muon 与 MuonClip：Newton–Schulz 正交化」那一页一样。

**宽度。** Adam 第一步不算 $\epsilon$ 时，每个坐标的更新是 $\eta$ 乘梯度的符号。一个样本上隐藏层的梯度是 $gx^\top$，它的符号的第 $(i, j)$ 个元素是 $\operatorname{sign}(g_i)\operatorname{sign}(x_j)$，所以

$$
\begin{aligned}
(\Delta Wx)_i &= -\eta\operatorname{sign}(g_i)\sum_j \operatorname{sign}(x_j)\,x_j \\
&= -\eta\operatorname{sign}(g_i)\,\lVert x\rVert_1
\end{aligned}
$$

$x$ 的每个坐标是 $\Theta(1)$ 时 $\lVert x\rVert_1$ 和 fan-in 成正比，$\eta$ 不变时一层输出的变化随宽度线性涨；$\eta = \eta_0/m_w$ 时它是 $\Theta(1)$。嵌入只取出一行，没有这个求和，学习率不缩。输出层 $f = c\,Wa$ 的更新带来 $c\,\Delta Wa$，同样的道理要 $c = 1/m_w$；把 $cW$ 当作参数时，初始化方差是 $\sigma_0^2/m_w^2$，学习率是 $\eta_0/m_w$，这是表 3 的写法。

**深度。** 2505.01618 v4 的式 (1)：

$$
h_{\ell+1} = h_\ell + L^{-\alpha}F_\ell(h_\ell)
$$

表 1 相对基准写成 $m_L^{-\alpha}$，和 $L^{-\alpha}$ 差一个常数，并进基准模型的超参（本页的读法）。初始化时 $L$ 个分支加在一起，要残差流的大小不随层数涨，需要 $\alpha \ge 0.5$；要每个残差块的更新给特征的变化贡献 $1/L$ 量级、加起来是 $\Theta(1)$，需要 $\alpha \le 1$，隐藏层的学习率乘 $m_L^{\alpha-1}$。$\alpha = 1$ 时学习率不随深度变；论文说 $\alpha = 0.5$ 时层数趋于无穷，残差块渐近地变成线性的，处在懒惰区（层只学到接近线性化的特征）。

**weight decay 和 token 数。** 总步数是 $D/B$，时间尺度占训练的比例是 $\tau B/D = B/(\eta\lambda D)$。2505.13738 v2 的式 (4) 用拟合的最优比例反过来定 $\lambda$：

$$
\lambda_{\text{opt}} = \frac{B}{\eta D\cdot 1.084\,(D/N)^{-0.527}}
$$

$\eta$ 取按 μP 调过的峰值学习率。比例不变时 $\lambda$ 和 $B$ 成正比；$\eta$ 乘上 $1/m_w$ 时 $\lambda$ 乘上 $m_w$，就是 2405.13698 v3 的式 (15)。$N$ 不变时 $\lambda_{\text{opt}}$ 和 $D^{-0.473}$ 成正比。

**按算力拟合。** 2401.02954 v1 的式 (1) 只看算力 $C$：

$$
\begin{aligned}
\eta_{\text{opt}} &= 0.3118\,C^{-0.1250} \\
B_{\text{opt}} &= 0.2920\,C^{0.3271}
\end{aligned}
$$

$C = MD$，式 (2) 的 $M = 72\,n_{\text{layer}}d_{\text{model}}^2 + 12\,n_{\text{layer}}d_{\text{model}}l_{\text{seq}}$。它把误差不超过最小值 0.25% 的超参都算作接近最优，用 $10^{17}$ 到 $2\times10^{19}$ 的算力拟合。

## 手撕

NumPy，本页可选的解法，没有手撕题。`rules` 是本页「图示」一节的表，给出标准参数化、μP、CompleteP 相对基准模型的倍数；`depth_scaling` 是 2505.01618 v4 表 1 里一般的 $\alpha$；`weight_decay_for` 按比例 $B/(\eta\lambda D)$ 求 $\lambda$；`coord_check` 是坐标检查（示意，固定种子 0），一个输入 16 维、两个宽 $d$ 的隐藏层、输出 4 维的 MLP，8 个样本，loss 是均方误差的一半，每个宽度按 `rules` 初始化、给每层的 Adam 学习率（$\beta_1 = 0.9$、$\beta_2 = 0.999$、$\epsilon = 10^{-8}$，本页的取法），走几步以后看中间那个 $d\times d$ 矩阵的输出（ReLU 之前）和模型的输出变化的均方根。守卫用到文件开头的 `_check_pos`、`_check_int`、`_check_param`、`_check_alpha`（倍数、学习率、batch、数据量都是正的有限数，宽度、步数、基准的宽度是正整数，种子是非负整数，$\alpha$ 在 0.5 到 1 之间）；`adam_lrs`、`timescale_ratio`、`power_lines_ratio`、`deepseek_optimum`、`deepseek_flops_per_token` 在下面显示的部分之外，只用 `numpy`、`math` 和标准库的 `numbers`、`decimal`。

<AnnotatedCode src="optimization/mup_lr.py" region="main" />

测试（`solutions/optimization/test_mup_lr.py`）核对：`rules` 在 $m_w = 16$、$m_L = 4$ 时的三行，基准模型上三行一样，表的前四列每一格和它对上，weight decay 一列和 `weight_decay_for` 对上；`depth_scaling` 在 $\alpha$ 取 1、0.5、0.75 时的倍数；表 3 和表 8 的输出层走 5 步 Adam 逐位一样；比例和 $\lambda$ 的换算（$B$、$D$、$\eta$ 翻倍），2505.13738 拟合的 1.084、0.224、0.028 和 0.720，2401.02954 的式 (1)、(2) 和表 2 的两个模型；坐标检查在固定种子 0 下的二十个数，标准参数化每次加宽都变大、μP 下最大的不到最小的 1.1 倍，换成种子 1、2，学习率 $3\times10^{-3}$，走 5 步，宽 32 到 512 时也是这样；`coord_check` 和 float64 的 `torch.optim.Adam`（`torch` 2.12.0、2.15.0，默认的 $\beta$、$\epsilon$）走 1 步、3 步一样；守卫的两侧；计算题里的数。
```

`hpxfer-compare` 是对着本页「图示」一节的表的文字对比题（题干以「对照本页「图示」一节，」开头，答案有一条「**在图上看。**」），和 shampoo-soap 的 `shampoo-compare` 一样，**要用户在批次审核时确认**。表照 2203.03466 v2 表 8 的写法（标准参数化是表里括号中的那一种），CompleteP 一行照 2505.01618 v4 表 1（$\alpha = 1$）；「隐藏层的 weight decay」一列两篇论文不一致，μP 一格写了两种，图注说明。2026 年 6 月以后的五篇（2606.16899、2608.20061、2609.08690、2611.15291、2611.31166）只在答案的追问里，都写了只看了摘要和作者数；2611.31166 也在 optimizer-memory 的答案里，两处的说法一致。「**记号。**」里 $L$ 是层数（本页不用 $L$ 表示 loss），宽度倍数 $m_w$（2505.01618 记作 $m_N$），AdamW 的时间尺度照 adamw-weight-decay 写成 $\tau = 1/(\eta\lambda)$，比例 $B/(\eta\lambda D)$ 写全。

Run: `npm run test:py -- solutions/optimization/test_mup_lr.py`，再用 `/private/tmp/p8d-t215/bin/python -m pytest solutions/optimization/test_mup_lr.py` 跑一次（没有这个 venv 就跳过）
Expected：两次都是 `16 passed`（`torch` 2.12.0 和 2.15.0）。跑完 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`。然后做 Step 5。

- [ ] **Step 9: 七页、四个 spec、README**

先建页面再改四页的 `related`：`related` 要指向已有的页面，而且必须双向，构建才过。

`src/content/topics/pretraining/scaling-laws.mdx`，正文约 120 行的一句（11a 写的），改成指向本页和 batch-size-noise-scale；related 不变：

原文：

```markdown
学习率和 batch 随规模怎么变，本页不展开（MoE 上的一个结果见本页「面试追问」一节里讲参数量算不算嵌入的那道题的追问）。
```

改成：

```markdown
最优学习率和 weight decay 怎样随规模迁移，见「超参怎样随规模迁移：μP、深度与 token 数」那一页。batch 多大合适、临界 batch 随数据量怎样变，见「Batch 大小与梯度噪声尺度：临界 batch 与换 batch 的规则」那一页。MoE 上学习率和 batch 的一个结果，见本页「面试追问」一节里讲参数量算不算嵌入的那道题的追问。
```

`src/content/topics/sft-peft/instruction-tuning.mdx`，正文约 100 行的一句（12a 写的），改成指向本页和 lr-schedules；related 不变：

原文：

```markdown
指令遵循的评测和数据污染留给以后讲评测的模块，SFT 的学习率和调度留给以后讲优化的模块。
```

改成：

```markdown
指令遵循的评测和数据污染留给以后讲评测的模块。SFT 的学习率为什么要另外搜、和预训练的差多少，见「超参怎样随规模迁移：μP、深度与 token 数」那一页。学习率的 warmup 和衰减怎样排，见「学习率调度：warmup、余弦、WSD 与 schedule-free」那一页。
```

`src/content/topics/alignment-rl/rl-scaling.mdx`，答案第 65 行「先小后大」那一段（5d 写的），后面接一句单向指向本页；related 不变：

原文：

```markdown
在最大 3.6B 的模型上学习率比标准参数化迁移得更可靠。
```

改成：

```markdown
在最大 3.6B 的模型上学习率比标准参数化迁移得更可靠。μP、`CompleteP` 和超参迁移本身，见「超参怎样随规模迁移：μP、深度与 token 数」那一页。
```

`src/content/topics/optimization/adamw-weight-decay.mdx`，frontmatter 的 related（Task 4 改过），加上本页：

原文：

```yaml
related: [sgd-momentum-adam, lion-sign-descent, muon, lr-schedules, batch-size-noise-scale]
```

改成：

```yaml
related: [sgd-momentum-adam, lion-sign-descent, muon, lr-schedules, batch-size-noise-scale, hyperparameter-transfer]
```

`src/content/topics/optimization/adamw-weight-decay.mdx`，「直觉」最后一段的最后一句（Task 2 写的），后面接一句指向本页：

原文：

```markdown
以及线性降到 0 为什么好，见「学习率调度：warmup、余弦、WSD 与 schedule-free」那一页。
```

改成：

```markdown
以及线性降到 0 为什么好，见「学习率调度：warmup、余弦、WSD 与 schedule-free」那一页。模型变宽、batch 或数据量变了时 $\lambda$ 怎样跟着改，μP 下 weight decay 该不该随宽度变，见「超参怎样随规模迁移：μP、深度与 token 数」那一页。
```

`src/content/topics/optimization/muon.mdx`，frontmatter 的 related（14b 写的），加上本页：

原文：

```yaml
related: [lion-sign-descent, shampoo-soap, adamw-weight-decay]
```

改成：

```yaml
related: [lion-sign-descent, shampoo-soap, adamw-weight-decay, hyperparameter-transfer]
```

`src/content/topics/optimization/muon.mdx`，「直觉」第三段的一句（14b 写的），后面接一句指向本页：

原文：

```markdown
每步的衰减和时间尺度见「AdamW 与 weight decay：解耦、时间尺度与平衡范数」那一页。
```

改成：

```markdown
每步的衰减和时间尺度见「AdamW 与 weight decay：解耦、时间尺度与平衡范数」那一页。更新的均方根对齐 AdamW 以后，学习率和 weight decay 怎样从小模型迁到大模型，见「超参怎样随规模迁移：μP、深度与 token 数」那一页。
```

`src/content/topics/optimization/lr-schedules.mdx`，frontmatter 的 related（Task 4 改过），加上本页：

原文：

```yaml
related: [adamw-weight-decay, batch-size-noise-scale, sgd-momentum-adam]
```

改成：

```yaml
related: [adamw-weight-decay, batch-size-noise-scale, hyperparameter-transfer, sgd-momentum-adam]
```

`src/content/topics/optimization/lr-schedules.mdx`，「直觉」最后一段的最后一句（Task 4 写的），后面接一句指向本页：

原文：

```markdown
临界 batch 是什么，见「Batch 大小与梯度噪声尺度：临界 batch 与换 batch 的规则」那一页。
```

改成：

```markdown
临界 batch 是什么，见「Batch 大小与梯度噪声尺度：临界 batch 与换 batch 的规则」那一页。峰值学习率本身怎样随宽度、深度和 token 数迁移，见「超参怎样随规模迁移：μP、深度与 token 数」那一页。
```

`src/content/topics/optimization/batch-size-noise-scale.mdx`，frontmatter 的 related（Task 4 写的），加上本页：

原文：

```yaml
related: [lr-schedules, adamw-weight-decay]
```

改成：

```yaml
related: [lr-schedules, adamw-weight-decay, hyperparameter-transfer]
```

`src/content/topics/optimization/batch-size-noise-scale.mdx`，「直觉」最后一段的最后一句（Task 4 写的），后面接一句指向本页：

原文：

```markdown
数据并行时全局 batch 怎样分到各张卡上，见「ZeRO-1/2/3 与 FSDP」那一页。
```

改成：

```markdown
数据并行时全局 batch 怎样分到各张卡上，见「ZeRO-1/2/3 与 FSDP」那一页。模型变宽、变深时学习率怎样迁移，见「超参怎样随规模迁移：μP、深度与 token 数」那一页。
```

`tests/e2e/adamw-weight-decay.spec.ts`，related 的钉（Task 4 改过）：

原文：

```ts
'muon', 'lr-schedules', 'batch-size-noise-scale']);
```

改成：

```ts
'muon', 'lr-schedules', 'batch-size-noise-scale', 'hyperparameter-transfer']);
```

`tests/e2e/muon.spec.ts`，related 的钉（14b 写的）：

原文：

```ts
expect(related).toEqual(['lion-sign-descent', 'shampoo-soap', 'adamw-weight-decay']);
```

改成：

```ts
expect(related).toEqual(['lion-sign-descent', 'shampoo-soap', 'adamw-weight-decay', 'hyperparameter-transfer']);
```

`tests/e2e/lr-schedules.spec.ts`，related 的钉（Task 4 改过）：

原文：

```ts
'batch-size-noise-scale', 'sgd-momentum-adam']);
```

改成：

```ts
'batch-size-noise-scale', 'hyperparameter-transfer', 'sgd-momentum-adam']);
```

`tests/e2e/batch-size-noise-scale.spec.ts`，related 的钉（Task 4 写的）：

原文：

```ts
expect(related).toEqual(['lr-schedules', 'adamw-weight-decay']);
```

改成：

```ts
expect(related).toEqual(['lr-schedules', 'adamw-weight-decay', 'hyperparameter-transfer']);
```

`tests/e2e/batch-size-noise-scale.spec.ts`，首页卡片的钉移到 hyperparameter-transfer.spec.ts：

原文：

```ts
  // 首页的「优化器与训练动态」卡片：8 个知识点、44 道题
  await page.goto('');
  await expect(page.locator('a[data-module="optimization"]')).toContainText('8 个知识点 · 44 题');
```

改成：

```ts

```

`README.md`，手撕解法的列表，接在 optimization/noise_scale.py 那一条后面：

原文：

```markdown
、`position-encoding/absolute_position.py`（NumPy
```

改成：

```markdown
、`optimization/mup_lr.py`（NumPy，可选，hyperparameter-transfer 没有手撕题；标准参数化、μP（2203.03466 v2 表 8 的写法）和 CompleteP（2505.01618 v4 表 1，α = 1）相对基准模型的倍数，一般的 α 的深度规则，AdamW 的比例 B/(ηλD) 和由它定的 weight decay，2505.13738 v2 拟合的最优比例，2401.02954 v1 的最优学习率、batch 和每个 token 的浮点运算，以及一个三层 MLP 的坐标检查（示意，固定种子 0）。测试核对三行的倍数、基准模型上三行一样、页面里表的前四列每一格和 `rules` 对上、weight decay 一列和 `weight_decay_for` 对上，α 取 1、0.5、0.75 时的倍数，表 3 和表 8 的输出层走 5 步 Adam 逐位一样，比例和 λ 的换算（B、D、η 翻倍）和拟合的 1.084、0.224、0.028、0.720，DeepSeek LLM 的两个模型，坐标检查在固定种子 0 下的二十个数（宽 64 到 1024，标准参数化下中间那个 d × d 矩阵的输出的变化每加宽一倍都变大、到 1024 时是 10.7 倍，μP 下在 0.41 到 0.44 之间），换种子、学习率、步数和宽度时标准参数化也每次加宽都变大、μP 下最大的不到最小的 1.1 倍，`coord_check` 和 float64 的 `torch.optim.Adam`（`torch` 2.12.0、2.15.0，默认的 β、ε）走 1 步、3 步一样，守卫的两侧（`np.True_` 也拒绝，报错写全），以及计算题里的数）、`position-encoding/absolute_position.py`（NumPy
```

- [ ] **Step 10: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/hyperparameter-transfer.spec.ts tests/e2e/lr-schedules.spec.ts tests/e2e/batch-size-noise-scale.spec.ts tests/e2e/adamw-weight-decay.spec.ts tests/e2e/muon.spec.ts tests/e2e/scaling-laws.spec.ts tests/e2e/instruction-tuning.spec.ts tests/e2e/rl-scaling.spec.ts`
Expected：`137 page(s) built`；`82 passed`，0 failed（本页的 spec 是 `6 passed`）。

E2E 也要抓得住典型的错误。每次只做一处修改，`npm run build` 后跑 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/hyperparameter-transfer.spec.ts`，看到失败后恢复（先 `cp` 到 `.superpowers/sdd/14c-logs/bak/`，看完 `cp` 回来，再 `cmp`）；最后一条改完恢复以后再 `npm run build` 一次：

1. `{ name: 'CompleteP', cells: ['$\\eta_0/m_w$', '$\\sigma_0^2$', '$1/m_w$', '$1/m_L$', '$\\lambda_0 m_w$'] },` 改成 `{ name: 'CompleteP', cells: ['$\\eta_0/m_w$', '$\\sigma_0^2$', '$1/m_w$', '$1/\\sqrt{m_L}$', '$\\lambda_0 m_w$'] },`（`src/content/topics/optimization/hyperparameter-transfer.mdx`，CompleteP 的残差乘子写成 1/√L）：`2 failed`
2. `{ name: 'μP', cells: ['$\\eta_0/m_w$', '$\\sigma_0^2$', '$1/m_w$', '1', '$\\lambda_0$ 或 $\\lambda_0 m_w$'] },` 改成 `{ name: 'μP', cells: ['$\\eta_0$', '$\\sigma_0^2$', '$1/m_w$', '1', '$\\lambda_0$ 或 $\\lambda_0 m_w$'] },`（`src/content/topics/optimization/hyperparameter-transfer.mdx`，μP 的隐藏层学习率不缩）：`2 failed`
3. `{ label: '隐藏层的 Adam 学习率', key: true },` 改成 `{ label: '隐藏层的 Adam 学习率' },`（`src/content/topics/optimization/hyperparameter-transfer.mdx`，没有突出的一列）：`2 failed`
4. `调参花了预训练的 7%。` 改成 `调参花了预训练的 8%。`（`src/content/topics/optimization/hyperparameter-transfer.mdx`，图注里的数）：`2 failed`
5. `和 34.4%（179 层），这是` 改成 `和 34.4%（179 层，2611.15291），这是`（`src/content/topics/optimization/hyperparameter-transfer.mdx`，2026 年 6 月以后的论文进了图注）：`4 failed`
6. `  - { value: "1/L", label:` 改成 `  - { value: "1/√L", label:`（`src/content/topics/optimization/hyperparameter-transfer.mdx`，速览的数）：`2 failed`
7. `    type: 开放` 改成 `    type: 概念`（`src/content/topics/optimization/hyperparameter-transfer.mdx`，题型）：`2 failed`
8. `从 0.41 涨到 4.38` 改成 `从 0.41 涨到 4.37`（`src/content/topics/optimization/hyperparameter-transfer.mdx`，坐标检查的数）：`2 failed`
9. `引理 J.1` 改成 `引理 J.2`（`src/content/topics/optimization/hyperparameter-transfer.mdx`，引的位置）：`2 failed`
10. `C \approx 8.46\times10^{22}` 改成 `C \approx 8.47\times10^{22}`（`src/content/topics/optimization/hyperparameter-transfer.mdx`，计划题里的算力）：`2 failed`
11. `固定种子 0 下的二十个数` 改成 `固定种子 1 下的二十个数`（`src/content/topics/optimization/hyperparameter-transfer.mdx`，「手撕」一节的种子）：`2 failed`
12. `学习率在训练中怎样变（warmup、衰减），见` 改成 `学习率在训练中怎样变（预热、衰减），见`（`src/content/topics/optimization/hyperparameter-transfer.mdx`，指向 lr-schedules 的一句改了字）：`2 failed`
13. `related: [adamw-weight-decay, muon, lr-schedules, batch-size-noise-scale]` 改成 `related: [muon, adamw-weight-decay, lr-schedules, batch-size-noise-scale]`（`src/content/topics/optimization/hyperparameter-transfer.mdx`，related 的次序）：`2 failed`
14. `    # ⚠️ 表 3 是等价的另一种写法` 改成 `    # 表 3 是等价的另一种写法`（`solutions/optimization/mup_lr.py`，易错点变成普通注释）：`2 failed`
15. `        # @step:8 ` 改成 `        # `（`solutions/optimization/mup_lr.py`，少了最后一步）：`2 failed`
16. `峰值学习率本身怎样随宽度、深度和 token 数迁移，见` 改成 `峰值学习率怎样随宽度、深度和 token 数迁移，见`（`src/content/topics/optimization/lr-schedules.mdx`，lr-schedules 指过来的那句改了字）：`2 failed`
17. `模型变宽、变深时学习率怎样迁移，见` 改成 `模型变宽时学习率怎样迁移，见`（`src/content/topics/optimization/batch-size-noise-scale.mdx`，batch-size-noise-scale 指过来的那句改了字）：`2 failed`
18. `μP 下 weight decay 该不该随宽度变，见` 改成 `μP 下 weight decay 要不要随宽度变，见`（`src/content/topics/optimization/adamw-weight-decay.mdx`，adamw-weight-decay 指过来的那句改了字）：`2 failed`
19. `更新的均方根对齐 AdamW 以后，学习率和 weight decay 怎样从小模型迁到大模型，见` 改成 `更新的均方根对齐 AdamW 以后，学习率怎样从小模型迁到大模型，见`（`src/content/topics/optimization/muon.mdx`，muon 指过来的那句改了字）：`2 failed`
20. `最优学习率和 weight decay 怎样随规模迁移，见` 改成 `最优学习率怎样随规模迁移，见`（`src/content/topics/pretraining/scaling-laws.mdx`，scaling-laws 指过来的那句改了字）：`2 failed`
21. `SFT 的学习率为什么要另外搜、和预训练的差多少，见` 改成 `SFT 的学习率为什么要另外搜，见`（`src/content/topics/sft-peft/instruction-tuning.mdx`，instruction-tuning 指过来的那句改了字）：`2 failed`
22. `和超参迁移本身，见` 改成 `和超参的迁移，见`（`src/content/topics/alignment-rl/rl-scaling.mdx`，rl-scaling 指过来的那句改了字）：`2 failed`

这些是表里的格子（CompleteP 的残差分支乘子写成 $1/\sqrt{m_L}$、μP 的学习率不除以 $m_w$）、突出的一列、图注里的数和 2026 年 6 月以后的论文进了图注、速览的数、题型、坐标检查和计划题里的数、引的位置、「手撕」一节的种子、指向 lr-schedules 的一句、`related` 的次序、代码里的易错点和最后一步，以及七页指过来的句子（lr-schedules、batch-size-noise-scale、adamw-weight-decay、muon、scaling-laws、instruction-tuning、rl-scaling 各一条）。每条恢复以后 `cmp` 都一样。

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  149 passed (149)`、`Tests  1489 passed (1489)`（和 Task 3 一样）；pytest `1352 passed`（多了 `test_mup_lr.py` 的 16 个）；`137 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（没有这个 venv 就跳过）
Expected：`1352 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1856 passed`、`12 skipped`（比 Task 4 多 8 个：本页 spec 的 6 个和 `samples.spec.ts` 按页面生成的 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 206、对比 118、计算 109、开放 118、手撕 89，共 640 题（多了本页的 5 道）。

Run: `python3 -c 'import re;s=open("dist/index.html",encoding="utf-8").read();t=re.sub(r"<[^>]+>"," ",s);t=re.sub(r"\s+"," ",t);[print(m) for m in re.findall(r"(优化器与训练动态|位置编码|手撕代码) (\d+ 个知识点 · \d+ 题|待补充)",t)]'`
Expected：`('优化器与训练动态', '9 个知识点 · 49 题')`、`('位置编码', '7 个知识点 · 40 题')`、`('手撕代码', '112 个知识点 · 94 题')`。

Run: `command grep -n "缩小\|少了*[ 0-9.]*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少\|乘以\|单作者\|省了*[ 0-9.]*倍\|慢了*[ 0-9.]*倍" src/content/topics/optimization/hyperparameter-transfer.mdx solutions/optimization/mup_lr.py solutions/optimization/test_mup_lr.py tests/e2e/hyperparameter-transfer.spec.ts`
Expected：没有输出。

Run: `command grep -n '@step:[0-9]* .*：' solutions/optimization/mup_lr.py`
Expected：没有输出。

本页按 id 引用的论文都在 `papers` 里，`papers` 里的每一篇正文都引到了，2026 年 6 月以后的 id 只出现在答案里：

```bash
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))))' src/content/topics/optimization/hyperparameter-transfer.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' src/content/topics/optimization/hyperparameter-transfer.mdx
```

Expected：`hyperparameter-transfer.mdx [] []`，第二行 `[]`。

每句话最多一个全角冒号：

Run: `python3 .superpowers/sdd/10c-logs/colons.py src/content/topics/optimization/hyperparameter-transfer.mdx solutions/optimization/mup_lr.py solutions/optimization/test_mup_lr.py`
Expected：没有输出。七页里新加的句子各只引了一个带冒号的标题、没有别的全角冒号；这七页里原有的两冒号句（rl-scaling 有两句）不在本任务改的地方，`colons.py` 会报出来，不用管。

- [ ] **Step 12: 量表格和公式**

起预览：`npx astro preview --port 4399 --host 127.0.0.1`（用 `lsof -nP -t -iTCP:4399 -sTCP:LISTEN` 找到监听的 PID，`ps -o command= -p <PID>` 确认是本仓库的 `astro preview`）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs optimization/hyperparameter-transfer/ optimization/lr-schedules/ optimization/batch-size-noise-scale/ optimization/adamw-weight-decay/ optimization/muon/ pretraining/scaling-laws/ sft-peft/instruction-tuning/ alignment-rl/rl-scaling/; done`
Expected：两种配色一样。本页 `tables=[{"cw":760,"nat":711,"slack":49}] displays=4 cut=0 minDisplaySlack=450 pageOverflow=0`（表的余量 49px，要求 30px 以上），390 下 `pageOverflow=0 scrollingDisplays=0`。改到的七页和改以前一样：lr-schedules（`minDisplaySlack=468`）、batch-size-noise-scale（467）、adamw-weight-decay（473）、muon（438）、scaling-laws（452）、instruction-tuning（表 `{"cw":760,"nat":705,"slack":55}`，427）、rl-scaling（432），都是 `cut=0`，390 下都是 `pageOverflow=0 scrollingDisplays=0`（加的句子里没有显示公式）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/14c-logs/scripts/tbl390.mjs optimization/hyperparameter-transfer/`
Expected：`{"tables":[{"cw":350,"sw":711,"ox":"auto"}],"page":0}`，390 下表在自己的框里横向滚动，页面不横向溢出（和 shampoo-soap 的表一样）。

Run: `ORIGIN=http://127.0.0.1:4399/ ALL=1 node .superpowers/sdd/14c-logs/scripts/slack390all.mjs optimization/hyperparameter-transfer/`
Expected：`displays=4 min390=40`，四个式子的余量依次是 40、162、98、168px，没有 `LOW` 行（最窄的是 $(\Delta Wx)_i$ 按坐标展开的一行）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs optimization/hyperparameter-transfer/ optimization/ && ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/14c-logs/scripts/acwide.mjs optimization/hyperparameter-transfer/`
Expected：1280 下 `scrollingPre=[] scrollingAc=[]`；390 下本页的 AnnotatedCode 在自己的框里多出 343px（没有手撕题，答案里没有代码块），不算问题（D62）。`acwide` 是一个代码框，`"cw": 758`、`"sw": 758`（不滚动），`wide` 里只有带 ⚠️ 的 `r.update(...)` 一行（735px，在框里）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/14c-logs/scripts/inlinew.mjs optimization/hyperparameter-transfer/ optimization/lr-schedules/ optimization/batch-size-noise-scale/ optimization/adamw-weight-decay/ optimization/muon/ pretraining/scaling-laws/ sft-peft/instruction-tuning/ alignment-rl/rl-scaling/`
Expected：390 下展开全部答案，八页都是 `overflowing=0`（本页最宽的行内式子 345px，框 350px）。

量完按 PID 停掉预览，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 人工看一遍**

1280 和 390、亮色和暗色各看一遍：表有三行（标准参数化、μP、CompleteP）、五列，「隐藏层的 Adam 学习率」一列有底色，没有空的 board；1280 下表不横向滚动，390 下表在自己的框里横向滚动、页面不横向溢出。指着表的一格不会点亮页面上别的东西（本页没有联动 key）。「手撕」一节显示 `mup_lr.py` 的 region，8 个步骤、一个 ⚠️、一个 💡。七页里新加的句子都在，链接指到本页（scaling-laws 那句也指到 batch-size-noise-scale，instruction-tuning 那句也指到 lr-schedules）。

- [ ] **Step 14: 提交**

```bash
git add solutions/optimization/mup_lr.py solutions/optimization/test_mup_lr.py src/content/topics/optimization/hyperparameter-transfer.mdx tests/e2e/hyperparameter-transfer.spec.ts src/content/topics/pretraining/scaling-laws.mdx src/content/topics/sft-peft/instruction-tuning.mdx src/content/topics/alignment-rl/rl-scaling.mdx src/content/topics/optimization/adamw-weight-decay.mdx src/content/topics/optimization/muon.mdx src/content/topics/optimization/lr-schedules.mdx src/content/topics/optimization/batch-size-noise-scale.mdx tests/e2e/adamw-weight-decay.spec.ts tests/e2e/muon.spec.ts tests/e2e/lr-schedules.spec.ts tests/e2e/batch-size-noise-scale.spec.ts README.md
git commit -m "feat: hyperparameter-transfer topic, the ninth page of the optimization module, with mu-transfer as 2203.03466 v2 runs it (algorithm 1, 13M to BERT-large at about one training run of tuning, 40M with width 256 to the 6.7B GPT-3 at 7% of pre-training, optimization hyperparameters, initialization and multipliers transferring but not regularization, section 6), why the optimal Adam learning rate drifts under the standard parameterization (each coordinate moves about eta per step and a hidden layer adds fan-in of them, so the activation change doubles with the width), muP's width rules in table 8's form (hidden initialization variance and Adam learning rate times 1/m_w with m_w = d/d_0, the output's forward times 1/m_w, the embedding unchanged; table 3's equivalent form with 1/fan-in^2), CompleteP as 2505.01618 v4 table 1 writes it for pre-LN Transformers with AdamW (each residual branch times m_L^-alpha, alpha = 1 giving 1/L and alpha = 0.5 giving 1/sqrt L, the hidden learning rate times m_L^(alpha - 1), only alpha = 1 transferring across 2 to 128 layers, 11.8% and 34.4% less compute than muP at 1.5B non-embedding parameters and 20 tokens per parameter at the best aspect ratio and at 179 layers, table 2), weight decay through AdamW's time scale tau = 1/(eta lambda) and the ratio B/(eta lambda D) (2505.13738 v2's 0.21 at 610M from batch 63 to 2016, lambda proportional to B, the fit 1.084 (D/N)^-0.527; lambda times m_w when the learning rate is times 1/m_w by 2405.13698 v3 eq. (15) and 2505.01618 v4 table 1 against 2203.03466 v2 appendix B.3's fixed weight decay), 2401.02954 v1 eq. (1)'s eta_opt = 0.3118 C^-0.1250 and B_opt = 0.2920 C^0.3271, Muon matching AdamW's update RMS of 0.2 (2502.16982 v1 sections 2.2 and 3.2), post-training learning rates searched again (2411.15124 v5's 5e-6 at 8B and 2e-6 at 70B), and five 2026 papers only in answers (2606.16899, 2608.20061, 2609.08690, 2611.15291, 2611.31166); a Compare table (the standard parameterization, muP and CompleteP by the hidden Adam learning rate as the key column, the output initialization variance and multiplier, the residual multiplier and the hidden weight decay, where the two papers disagree and muP's cell gives both) with a caption giving what each cell is relative to, the sources, table 3's form and what the table leaves out, and an optional NumPy solution depth_scaling, rules, weight_decay_for and coord_check tested for every cell of the table read from the page, a coordinate check on a three-layer MLP with fixed seeds (seed 0, 3 steps, widths 64 to 1024: the standard parameterization's hidden change 0.41 to 4.38 rising at every doubling, muP's 0.41 to 0.44 within a factor 1.1, and the same for other seeds, rates, steps and widths) against float64 torch.optim.Adam on torch 2.12.0 and 2.15.0 within 4.4e-16, table 3 against table 8 over 5 Adam steps with no difference, the calc answer's 6.25e-4, 1/4 and 1.5625e-4, Power Lines' lambda of about 0.10 and 0.20 and DeepSeek's 4.2e-4 and 9.2e6 at 7B, and the guards on both sides (34 mutations killed on both Pythons), and E2E pinning every cell, the key column, the caption's and the answers' numbers (through the KaTeX annotation where they are formulas) and the window papers' places (22 E2E mutations killed); lr-schedules', batch-size-noise-scale's, adamw-weight-decay's and muon's intuitions point here and list it as related, scaling-laws, instruction-tuning and rl-scaling point here, the module page lists nine pages and the home tile reads 9 topics and 49 questions, README lists the solution (Vitest 149 files / 1489, pytest 1352, 137 pages)"
```

---

## 依赖已有页面的原文

下面 21 条原文在本计划开始以前就在分支上（重放的基线 `10472e3`），一共用 24 次（第 1 条用两次，第 14 条用三次，见各条）；另外 17 处「原文」锚在本计划前面的任务写的行上（Task 4 的 7 处：lr-schedules 的 `related` 和「直觉」最后一句、adamw-weight-decay 的 `related`、lr-schedules 的 spec 的 `related` 断言和首页卡片、adamw-weight-decay 的 spec 的 `related` 断言、README 里 lr-schedules 的 key，都是 Task 2 写的；Task 5 的 10 处：adamw-weight-decay、lr-schedules、batch-size-noise-scale 的 `related`，lr-schedules、batch-size-noise-scale 的「直觉」最后一句，adamw-weight-decay、lr-schedules、batch-size-noise-scale 的 spec 的 `related` 断言和 batch-size-noise-scale 的 spec 的首页卡片，是 Task 4 写的，adamw-weight-decay 的「直觉」最后一句是 Task 2 写的），不在这里，执行时前面的任务被审核改过的话，按改过的样子复核。
- **在 14a 写的行上**：sgd-momentum-adam 的「直觉」一句和 `related`（第 4、5 条），sgd-momentum-adam 的 spec 的 `related` 断言（第 9 条）。
- **在 14b 写的行上**：adamw-weight-decay 的「直觉」一句和 `related`（第 6、7 条），adamw-weight-decay 的 spec 的 `related` 断言（第 10 条），optimizer-memory 的 spec 的首页卡片断言（第 11 条），README 联动 key 清单里 muon 的 key（第 13 条）。14b 已经在 `10472e3` 合并；14b 的批次审核可能还会改这几页，改过的话按下面的「找不到时」处理。
- **在 13b 写的行上**：README 的图组件清单（`AbsPosExplorer` 那一条，第 1 条）、手撕代码清单（`position-encoding/absolute_position.py` 那一条，第 14 条）。
- **在 11c 写的行上**：mid-training-annealing 的两句（第 2、3 条），`glossary.ts` 的 `WSD` 一条（第 8 条），mid-training-annealing 的 spec 的 `WSD` 详解断言（第 12 条）。这几页都是 `reviewed: false`。
- **Task 4、5 用到的**：adamw-weight-decay 讲指数移动平均的那道题「时间尺度。」一条的最后一句（第 15 条，14a 写的）；scaling-laws 正文的一句（第 16 条，11a 写、D167 的审核改过）、instruction-tuning 正文的一句（第 17 条，12a 写的）、rl-scaling 答案里的一句（第 18 条，5d 写的）；muon 的 `related`、「直觉」第三段的一句和 muon 的 spec 的 `related` 断言（第 19、20、21 条，14b 写的）。这几页都是 `reviewed: false`。

规划结束时用只读的 `git show 10472e3:<文件>` 在真仓库上逐条跑过，21 条都打印 `1`。开始前在本分支上再跑一遍，每行都应该打印 `1`；有不是 `1` 的，按那一条的「找不到时」处理，处理完在那个任务的提交说明里不用另写。

1. Task 1、3，`README.md`，图组件清单里 `AbsPosExplorer` 那一条的开头（`  - \`AbsPosExplorer\`（absolute-position 的 Explorable，`，13b 写的）：Task 1 在它前面插 `LrScheduleExplorer`（14b 的 `OptMemoryExplorer` 那一条在它前面），Task 3 在它前面（`LrScheduleExplorer` 后面）插 `NoiseScaleExplorer`。找不到时：这一条被别的计划改过：在同一个清单里找到 `AbsPosExplorer` 那一条，照「改成」把新条目插在它前面，别的条目不动；找不到 `AbsPosExplorer` 时停下来问控制方。
2. Task 2，`src/content/topics/pretraining/mid-training-annealing.mdx`，讲高质量数据为什么放在学习率衰减阶段的那道题里「注意设定。」一条的最后半句（「这些留给以后讲优化的模块。」），改成指向 lr-schedules。找不到时：这半句被改写了：在这一条里找「留给以后讲优化的模块」，把它换成「见「学习率调度：warmup、余弦、WSD 与 schedule-free」那一页」；找不到时停下来问控制方。规划时查过 `tests/` 里没有钉这两句的断言；Task 2 的 spec 钉着改过的两句。
3. Task 2，同一页「直觉」最后一段里的「降得快，留给以后讲优化的模块。」，改成指向 lr-schedules。找不到时：同第 2 条，在「直觉」最后一段里找。
4. Task 2，`src/content/topics/optimization/sgd-momentum-adam.mdx`，「直觉」最后一段的最后一句（指向 lion-sign-descent 的那句），后面接一句指向 lr-schedules。找不到时：这句被改写了：把「改成」里新加的一句接在「直觉」最后一段的末尾；找不到这一段时停下来问控制方。Task 2 的 spec 钉着新加的那一句。
5. Task 2，`src/content/topics/optimization/sgd-momentum-adam.mdx`，`related` 的末尾加 lr-schedules（共 5 个）。找不到时：这一行变了：在现有的列表末尾加上 `lr-schedules`，别的不动；加完超过 8 个时停下来问控制方。
6. Task 2，`src/content/topics/optimization/adamw-weight-decay.mdx`，「直觉」最后一段的最后一句（指向 muon 的那句），后面接一句指向 lr-schedules。找不到时：把「改成」里新加的一句接在「直觉」最后一段的末尾；找不到这一段时停下来问控制方。Task 2 的 spec 钉着新加的那一句，Task 5 的「原文」锚在新加的那一句上。
7. Task 2，`src/content/topics/optimization/adamw-weight-decay.mdx`，`related` 的末尾加 lr-schedules（共 4 个）。找不到时：同第 5 条。Task 4 的「原文」是加完以后的这一行，Task 5 的是 Task 4 改完的。
8. Task 2，`src/data/glossary.ts`，`WSD` 一条的 `desc` 的结尾和它的 `topic`：`topic` 改成 `lr-schedules`。找不到时：`desc` 被改写了：找到 `term: 'WSD'` 那一条，只把它的 `topic: 'mid-training-annealing'` 换成 `topic: 'lr-schedules'`，`desc` 不动；找不到这一条时停下来问控制方。
9. Task 2，`tests/e2e/sgd-momentum-adam.spec.ts`，最后一个测试里 `related` 的断言。找不到时：照 sgd-momentum-adam 的 MDX 现在的 `related` 写断言（顺序和 MDX 一样）。
10. Task 2，`tests/e2e/adamw-weight-decay.spec.ts`，最后一个测试里 `related` 的断言。找不到时：同第 9 条，照 adamw-weight-decay 的 MDX。Task 4 的「原文」是改完以后的这一行，Task 5 的是 Task 4 改完的。
11. Task 2，`tests/e2e/optimizer-memory.spec.ts`，最后一个测试的最后三行（首页卡片的注释、`page.goto('')` 和断言）：删掉，首页卡片的数交给 Task 2 的 spec（Task 4、5 再依次移到自己的 spec）。找不到时：在这个 spec 里找 `a[data-module="optimization"]` 的断言，连同它前面的 `page.goto('')` 和注释一起删掉；找不到首页卡片的断言就不改这个文件。
12. Task 2，`tests/e2e/mid-training-annealing.spec.ts`，讲缩写表的那个测试里 `#gl-wsd .gl-pop__link` 的断言（「当前页就是详解」）：改成钉详解的链接指向 lr-schedules。找不到时：在这个 spec 里找 `#gl-wsd` 的断言，把说详解就是当前页的那一条换成「改成」的那一行；找不到 `#gl-wsd` 时不改这个文件（Task 2 的 spec 也查 `WSD` 的详解）。
13. Task 2，`README.md`，「联动高亮」那一条里 muon 的 key 的最后一段（「对循环 k 步的那一行）；」）的后面：插 lr-schedules 的四个 key。找不到时：这一条被别的计划改过：在同一个清单里找到 muon 的 key，照「改成」把新的一段接在它后面，别的条目不动。Task 4 的「原文」锚在 Task 2 加的那一段上。
14. Task 2、4、5，`README.md`，手撕代码清单里 `position-encoding/absolute_position.py`（NumPy）那一条前面：Task 2 插 `optimization/schedules.py`（在 14b 的 `optimization/optimizer_memory.py` 后面），Task 4 插 `optimization/noise_scale.py`（接在 Task 2 那一条后面），Task 5 插 `optimization/mup_lr.py`（接在 Task 4 那一条后面）。找不到时：这一条被别的计划改过：在同一个清单里找到 `absolute_position.py` 那一条，照「改成」把新条目插在它前面，别的条目不动。
15. Task 4，`src/content/topics/optimization/adamw-weight-decay.mdx`，讲指数移动平均的那道题「**时间尺度。**」一条的最后一句（「学习率衰减时它跟着变，论文按峰值学习率算，§2.2 脚注 1）。」），后面接一句指向 batch-size-noise-scale。找不到时：这一条被改写了：把「改成」里新加的一句接在「时间尺度。」这一条的末尾；找不到这一条时停下来问控制方。Task 4 的 spec 钉着新加的那一句。
16. Task 5，`src/content/topics/pretraining/scaling-laws.mdx`，正文约 120 行的「学习率和 batch 随规模怎么变，本页不展开（…）。」整句换掉。找不到时：这句被改写了：在同一段里找「本页不展开」，把那一句换成「改成」的三句；找不到时停下来问控制方。Task 5 的 spec 钉着新的第一句。
17. Task 5，`src/content/topics/sft-peft/instruction-tuning.mdx`，正文约 100 行的「指令遵循的评测和数据污染留给以后讲评测的模块，SFT 的学习率和调度留给以后讲优化的模块。」整句换掉。找不到时：在同一段里找「留给以后讲优化的模块」，只把讲 SFT 学习率的那半句换成「改成」的后两句，讲评测的半句不动；找不到时停下来问控制方。
18. Task 5，`src/content/topics/alignment-rl/rl-scaling.mdx`，第 65 行「先小后大」那一段里的「在最大 3.6B 的模型上学习率比标准参数化迁移得更可靠。」，后面接一句指向 hyperparameter-transfer（单向，`related` 不动）。找不到时：这一句是可选的，找不到就不加，Task 5 的 spec 里 rl-scaling 那一行跟着删掉。
19. Task 5，`src/content/topics/optimization/muon.mdx`，`related` 的末尾加 hyperparameter-transfer（共 4 个）。找不到时：同第 5 条。
20. Task 5，同一页「直觉」第三段的「每步的衰减和时间尺度见「AdamW 与 weight decay：解耦、时间尺度与平衡范数」那一页。」，后面接一句指向 hyperparameter-transfer。找不到时：把「改成」里新加的一句接在「直觉」第三段的末尾；找不到这一段时停下来问控制方。Task 5 的 spec 钉着新加的那一句。
21. Task 5，`tests/e2e/muon.spec.ts`，最后一个测试里 `related` 的断言。找不到时：同第 9 条，照 muon 的 MDX。

检查命令（在仓库根目录跑，每行都应该打印 `1`，顺序和上面的编号一样）：

```bash
command grep -cF '  - `AbsPosExplorer`（absolute-position 的 Explorable，' README.md
command grep -cF '这些留给以后讲优化的模块。' src/content/topics/pretraining/mid-training-annealing.mdx
command grep -cF '降得快，留给以后讲优化的模块。' src/content/topics/pretraining/mid-training-annealing.mdx
command grep -cF '按坐标取符号更新的 signSGD 和 Lion，见「Lion 与符号更新：signSGD、Lion 与最速下降的范数视角」那一页。' src/content/topics/optimization/sgd-momentum-adam.mdx
command grep -cxF 'related: [training-stability, mlp-backprop, adamw-weight-decay, lion-sign-descent]' src/content/topics/optimization/sgd-momentum-adam.mdx
command grep -cF '直接用 AdamW 调好的学习率和 weight decay，见「Muon 与 MuonClip：Newton–Schulz 正交化」那一页。' src/content/topics/optimization/adamw-weight-decay.mdx
command grep -cxF 'related: [sgd-momentum-adam, lion-sign-descent, muon]' src/content/topics/optimization/adamw-weight-decay.mdx
python3 -c 'print(open("src/data/glossary.ts", encoding="utf-8").read().count("mid-training 常把换数据放在衰减段。\x27,\n      topic: \x27mid-training-annealing\x27,"))'
command grep -cF "  expect(related).toEqual(['training-stability', 'mlp-backprop', 'adamw-weight-decay', 'lion-sign-descent']);" tests/e2e/sgd-momentum-adam.spec.ts
command grep -cF "  expect(related).toEqual(['sgd-momentum-adam', 'lion-sign-descent', 'muon']);" tests/e2e/adamw-weight-decay.spec.ts
python3 -c 'print(open("tests/e2e/optimizer-memory.spec.ts", encoding="utf-8").read().count("  // 首页的「优化器与训练动态」卡片：6 个知识点、32 道题\n  await page.goto(\x27\x27);\n  await expect(page.locator(\x27a[data-module=\"optimization\"]\x27)).toContainText(\x276 个知识点 · 32 题\x27);\n"))'
command grep -cF "  await expect(page.locator('#gl-wsd .gl-pop__link')).toHaveCount(0); // 当前页就是详解" tests/e2e/mid-training-annealing.spec.ts
command grep -cF '对循环 k 步的那一行）；' README.md
command grep -cF '、`position-encoding/absolute_position.py`（NumPy' README.md
command grep -cF '学习率衰减时它跟着变，论文按峰值学习率算，§2.2 脚注 1）。' src/content/topics/optimization/adamw-weight-decay.mdx
command grep -cF '学习率和 batch 随规模怎么变，本页不展开（MoE 上的一个结果见本页「面试追问」一节里讲参数量算不算嵌入的那道题的追问）。' src/content/topics/pretraining/scaling-laws.mdx
command grep -cF '指令遵循的评测和数据污染留给以后讲评测的模块，SFT 的学习率和调度留给以后讲优化的模块。' src/content/topics/sft-peft/instruction-tuning.mdx
command grep -cF '在最大 3.6B 的模型上学习率比标准参数化迁移得更可靠。' src/content/topics/alignment-rl/rl-scaling.mdx
command grep -cxF 'related: [lion-sign-descent, shampoo-soap, adamw-weight-decay]' src/content/topics/optimization/muon.mdx
command grep -cF '每步的衰减和时间尺度见「AdamW 与 weight decay：解耦、时间尺度与平衡范数」那一页。' src/content/topics/optimization/muon.mdx
command grep -cF "  expect(related).toEqual(['lion-sign-descent', 'shampoo-soap', 'adamw-weight-decay']);" tests/e2e/muon.spec.ts
```

## Self-review

- **brief 的覆盖：** 三页新页（lr-schedules、batch-size-noise-scale、hyperparameter-transfer），order 7、8、9，新题 6 + 6 + 5 = 17 道，题目 id 前缀 `lrsched-`、`bsz-`、`hpxfer-`（规划时查过没人用）；每页一道对比题，对着本页的图或表；两张 Explorable（`LrScheduleExplorer`、`NoiseScaleExplorer`）的数都在 `src/lib/` 里精确算出，玩具的图注和提示框写「示意」；hyperparameter-transfer 的图是 `Compare` 表（三行五列，1280 下余量 49px）；`schedules.py` 必做、测试逐步对 `torch` 2.12.0、2.15.0 的 `torch.optim.lr_scheduler`，`noise_scale.py` 必做，`mup_lr.py` 可选、没有手撕题；三个文件名不和标准库或已装的模块重名。记号、`related`（都不超过 8 个、都是双向的）、指针、2026 年 6 月以后的 16 篇论文、[记忆] 的条目和最需要核对的事实见「14c 决定」。和前沿文件 D 节不同的一处：adamw-weight-decay 和 batch-size-noise-scale 互相列为 `related`（D 节只要求 adamw-weight-decay 单向指过去），理由见 Architecture。
- **14b 审核的教训：** 逐条对过（Design decision 8）：页面说的每个数都钉（散文、推导、答案、图注、提示框、「测试」一段、README）；每个常数在非默认值上测一次；守卫拒绝 inf、NaN、`np.True_`、`np.False_`，两侧都钉、报错按全文比；点亮的颜色和填充不一样、感应线是圆头（两个 spec 都查 `stroke-linecap`）；读数里的 `\u00a0` 在单元测试和 pytest 里逐字比，E2E 用 `aria-valuetext`、正则或 `textContent` 比（`toHaveText` 用字符串时会折掉它）；说清是谁的实现（`torch` 的 `LinearLR` 不收 0 的起点）；README 的图条目抄图注的「示意」；`#overview` 也查窗口内的论文；固定种子的数写「固定种子」；「手撕」一段照实写 import 的 `numpy`、`math`、`numbers`、`decimal`；⚠️、💡 不放在 `return` 上；预期的失败数都在最终的文件上量过。
- **变异检查：** 单元测试 Task 1、3 各 47、38 条，pytest Task 2、4、5 各 51、30、34 条（两种 Python 失败的个数一样），E2E Task 2、4、5 各 24、26、22 条，每条写了改哪一行、应该看到几个失败。每张清单都在最终的文件上逐条跑过：Task 2 的 pytest 在守卫挪出 region 以后重跑，E2E 在重放树的 Task 2 上重跑（`/private/tmp/p14c-r2`，24 条的失败数和演练树上的一样）；Task 3 的 38 条单独重跑过（两个 `mutrun.py` 同时跑时共用的备份文件会坏）；Task 4 的 pytest 在 `_check_rows` 挪出 region 以后重跑，E2E 第 1–6 条在加了 `textContent` 的核对以后重跑（第 6 条从 6 个失败变成 4 个），第 19–25 条在改了公式和守卫以后重跑，数都没变。等价的或跑不成的变异规划时换掉了：Task 4 的 `_num` 只去掉 `np.bool_` 那一半换成连 `bool` 也收下；Task 4 的 E2E 第 1 条（两个滑块读反）档的序号越界、构建就失败，换成图不跟噪声尺度的滑块走；rl-scaling 指过来的那句换了一个改法（原来的改法 spec 查不出来）。
- **没有占位：** 每一步的代码、命令和预期输出都写全了；三个新页面、三个解法和它们的测试、两个组件、两个库文件和单元测试、三个 spec、两段 CSS 都是演练树上的文件原样贴进来的。
- **名字一致：** Task 1、3 的 Interfaces 里的函数名、`data-v`、联动 key 和 Task 2、4 的 spec、页面、`@hl` 一致（演练时每个任务的 E2E 都过了）；两个 Python 孪生的读数和守卫和 TypeScript 的逐个相同（单元测试和 pytest 钉的是同一组数、同一句报错）。
- **演练时改过的地方（都已经在上面的文字里）：** `.lsx` 的取值列放到 7.5em（桌面上「200 步（20%）」折行）；lr-schedules 余弦的一行写成 $\tfrac{1 + \cos\pi u}{2}$（390 下 5px 变 58px）、守卫挪进 `_check_floor`、`_check_decay`（1280 下 AnnotatedCode 多出 44px）；batch-size-noise-scale 三处并排的式子拆成两个 `$$`（不用 `\qquad`），390 下还滚动的三个显示公式拆成多行（多出 132、53、77px），`b_simple` 的守卫挪进 `_check_rows`、`ema_noise_scale` 那一行的注释写短（1280 下多出 107px），「缩小」改写，「手撕」一段写全 import；`noise_scale.py`、`mup_lr.py` 的 ⚠️、💡 从 `return` 挪到它们解释的那一行，`@step` 的说明去掉全角冒号；`NoiseScaleExplorer` 的 README 条目补「示意」；batch-size-noise-scale 的 spec 查感应线的圆头，五行读数用 `textContent` 逐字核对；禁用词的 `少.*倍` 收窄成 `少了*[ 0-9.]*倍`（「最少的 2 倍」是正当的写法）；README 联动 key 的锚写长（短的在 sft 的 `pad` 那一条里也有）；几处注释一句里有两个全角冒号的改掉；batch-size-noise-scale 的「手撕」一段的「至少两行」改成「行数大于 1」。
- **重放：** 计划写完以后，在真仓库 `main`（`10472e3`）的一份新克隆（`/private/tmp/p14c-replay`，分支 `plan-14c-optimizers`，`node_modules` 从主仓库 `cp -cR`，没有 `.astro`）上只按本计划的文字逐个任务重放（`.superpowers/sdd/14c-logs/scripts/replay.py`）：开始前 21 条原文的检查命令都打印 `1`，开始前的检查和上面的数一样（typecheck 0、Vitest 147/1458、pytest 1288 两种 Python 一样、134 页、E2E 1820 passed + 12 skipped、题库 623、卡片 6 · 32、7 · 40、109 · 92）；5 个任务都干净地提交（Task 1 到 5 依次是 `5b04fa3`、`46be3eb`、`7d5fbfe`、`b5c3c0d`、`495766e`），每个任务的「原文」都正好用上、没有剩下的、没有认不出的文件块，5 个任务的树和提交说明都和演练树的提交（`9d17530`、`85a98bd`、`eacc513`、`7de09dd`、`819ad4a`）一样。第一次重放完以后，措辞的 `command grep` 在 batch-size-noise-scale 的「手撕」一段查出一个「至少」（演练树上漏查了），改成「行数大于 1」以后改了计划和演练树的 Task 4（Task 5 跟着重新提交），重放树退回 Task 3 的提交、按改过的计划重放 Task 4、5。每个任务的检查在演练树的同一棵树上跑过、和「预期的数字」一致：typecheck 都是 0；Vitest 148/1475、148/1475、149/1489、149/1489、149/1489；pytest 1288、1314、1314、1336、1352（两种 Python 一样）；134、135、135、136、137 页；E2E 1820、1834、1834、1848、1856 passed，skipped 都是 12；题库 623、629、629、635、640；卡片 优化器与训练动态 6 · 32、7 · 38、7 · 38、8 · 44、9 · 49，手撕代码 109 · 92、110 · 93、110 · 93、111 · 94、112 · 94。重放树上 Task 5 以后的完整检查是 typecheck 0、Vitest 149/1489、pytest 1352（两种 Python 一样）、137 页、E2E 1856 passed + 12 skipped、题库 640（概念 206、对比 118、计算 109、开放 118、手撕 89）、卡片 9 · 49 和 112 · 94，措辞的 `command grep`、`@step` 的全角冒号和 `colons.py` 都没有输出。重放的提交存成 `14c-logs/bundles/replay.bundle`（`10472e3..plan-14c-optimizers`），演练的存成 `14c-logs/bundles/rehearsal.bundle`。
