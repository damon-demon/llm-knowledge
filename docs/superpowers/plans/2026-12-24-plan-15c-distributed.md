# Plan 15c：分布式训练（三）FP8 训练、并行策略与容错 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 第二阶段第 10 批 `distributed`（「分布式训练 / Infra」，D287）三份计划（15a、15b、15c，D288）的第三份，也是最后一份。15c 写这个模块的 order 8–10：order 8 的 FP8 / FP4 训练（一个线性层的三次矩阵乘用什么格式、什么留在高精度，逐张量、1×128、128×128 和微缩放 1×32 四种缩放粒度在离群值变大时的误差，DeepSeek-V3 的配方，delayed scaling 和当步缩放，MXFP8、NVFP4 和 FP4 训练卡在哪里），order 9 的并行策略（每张卡的显存怎样估：模型状态按 ZeRO 级别和 $t\,p\,N_{\text{DP}}$ 切、激活按 1F1B 第一级存的层数算；bubble、每步的通信和 MFU 掉在哪里；TP、PP、CP、EP、DP 按什么顺序定），order 10 的容错（任务的平均无故障时间随卡数变短、checkpoint 间隔的一阶最优 $\sqrt{2\delta M}$ 和按指数分布的精确最优、同步保存 / 异步保存 / 内存副本、能逐位恢复的 checkpoint 要存什么、换切法加载、`torchrun` 的弹性、10 万卡时的容错单元和掉队者）。新题 16 道（前沿文件 `.superpowers/sdd/phase2-batch10-distributed-frontier.md` 的 A8–A10 和 D 节表格的第 8–10 行）。15a、15b 的页和别的模块的几页只加指向新页的句子、`related` 和「记号」里点名的冲突。

本计划登记 3 个新缩写（`MXFP8`、`MTBF`、`ETTR`），已有的条目不改。做完以后 distributed 模块有 10 个知识点、55 道题，首页「分布式训练 / Infra」的卡片从「7 个知识点 · 39 题」变成「10 个知识点 · 55 题」，「手撕代码」从「118 个知识点 · 100 题」变成「121 个知识点 · 101 题」（fp8-training 有手撕题；parallelism-planning、fault-tolerance 有「手撕」一节和解法、没有手撕题，只多知识点、不多题，和 optimizer-memory 一样）。约定见 `.superpowers/sdd/batch1-conventions.md`；本计划的决定追加在那里的「15c 决定」一节（规划时已经先写好了一版，执行时按实际情况更新）。本计划写成后放在 `docs/superpowers/plans/2026-12-24-plan-15c-distributed.md`。这一份写完，分布式模块的十页就齐了（「15c 决定」的最后一条列出批次审核要跨十页看的事）。

| 知识点 | order | 图 | 手撕 | 题数 |
|---|---|---|---|---|
| `fp8-training`（FP8 与 FP4 训练：缩放粒度、DeepSeek-V3 的配方与 MXFP8 / NVFP4） | 8 | Explorable（`Fp8ScaleExplorer`，示意）：一个 256 × 256 的合成激活矩阵（`mulberry32(1)` 只用加法生成），第 20 个通道乘上滑块的倍数（1 到 100,000 倍，六档），按逐张量、1×128、128×128、微缩放 1×32 四种粒度量化到 `E4M3` 再还原；对数纵轴上每档每种粒度一根条（离群通道以外的值的平均相对误差），读数是每种粒度的误差、变成 0 的个数和比例、scale 的个数和每个值摊到的 scale 位数 | 必做，NumPy（测试另用 CPU 上的 `torch`）：`fp8_training.py`（`e4m3`、`block_shape`、`scale_of`、`mx_scale`、`quant_fp8`、`dequant`、`fp8_matmul`、`delayed_scales`、`current_scales`；region 外是守卫和图的孪生）；有手撕题 | 5 |
| `parallelism-planning`（并行策略怎么定：显存估算、MFU 与 3D / 4D 并行的组合） | 9 | Explorable（`ParallelPlanExplorer`，示意）：GPT 式的 70B 示意模型（$h = 8192$、$a = 64$、$L = 80$，序列 4096、全局 batch 256 条）在 64 张卡上，滑块「配置 t × p × N_DP」（$1\times1\times64$、$8\times1\times8$、$4\times2\times8$、$1\times8\times8$、$8\times8\times1$）、「ZeRO」（DDP 到 ZeRO-3）和「重算」（不重算、选择性、整层）；上面一根每张卡的显存条（参数、梯度、优化器状态、激活和 80 GB 的线），下面一根一步的时间条（计算、重算、bubble），读数还有张量、数据、流水线并行每张卡每步的通信 | 必做（「手撕」一节，没有手撕题），纯 Python：`parallel_plan.py`（`feasible`、`model_state_bytes`、`layer_activation_bytes`、`first_stage_layers`、`bubble_share`、`hfu_over_mfu`、`step_shares`、`train_flops_per_token`、`mfu`、`comm_bytes`、`fitting_configs`；region 外是守卫和图的孪生） | 6 |
| `fault-tolerance`（大规模训练的容错：checkpoint 间隔、异步保存、弹性与掉队者） | 10 | Explorable（`CkptIntervalExplorer`，示意）：横轴 checkpoint 间隔（0.1 到 1000 分钟）、纵轴丢掉的墙钟时间（都是对数），同步保存、异步保存、内存副本三条线，各标出最低点和 Young 的 $\tau^*$，异步保存的 $\tau \ge$ 写一次的时间画成竖虚线；滑块「卡数 N」「单卡故障间隔 M₁」「保存时间 δ」「重启时间 R」（180 种设定）；读数是整个任务的 $M$ 和每种方式的 $\tau^*$、一阶估、最低点和它的损失 | 必做（「手撕」一节，没有手撕题），纯 Python 加 CPU 上的 `torch`：`fault_tolerance.py`（`job_mtbf`、`young_interval`、`waste_first_order`、`lost_share`、`best_interval`、`save_state`、`load_state`；region 外是守卫、训练的小例子和图的孪生） | 5 |

**Architecture:**
- **一共 6 个任务：Task 1、3、5 是三张图，Task 2、4、6 是三页新页。** fp8-training 的图在 Task 1、页面在 Task 2；parallelism-planning 的图在 Task 3、页面在 Task 4；fault-tolerance 的图在 Task 5、页面在 Task 6。图的任务写库、组件、单元测试、CSS 和 README 的图条目，页面任务写解法、pytest、页面、spec、缩写表、指针和 README 的 key 与解法条目。三页按 order 建，任何时候都没有指向还没建的页面的句子：指向一页的句子在那一页建好的任务里加（Task 2 加 activation-fp8-fp4、train-inference-mismatch、optimizer-memory、expert-parallel 指向 fp8-training 的句子，Task 4 加 zero-fsdp、activation-recompute、pipeline-parallel 指向 parallelism-planning 的句子，Task 6 加 training-stability、rl-frameworks 指向 fault-tolerance 的句子；新页之间也一样：fp8-training 在 Task 4 加一个 `related`，parallelism-planning 在 Task 6 加一个；每一句的原文和改成见各任务）。
- 图的数和几何放在 `src/lib/`（`fp8-scaling.ts`、`parallel-plan.ts`、`ckpt-interval.ts`），是纯函数，用 Vitest 测。fp8-scaling 只读 `src/lib/low-bit.ts` 的 `e4m3`、`E4M3_MAX` 和 `src/lib/mulberry32.ts` 的 `mulberry32`，parallel-plan 只读 `src/lib/zero.ts` 的 `BYTES_PER_PARAM`、`isSharded`，单元测试用 `vi.doMock` 换掉它们、证明图真的在读；读的库一个字都不改。ckpt-interval 不读别的库。组件用 `renderToStaticMarkup` 测：画图部分是命名导出的 `Fp8ScalePlot`、`ParallelPlanPlot`、`CkptPlot`，滑块参数导出成 `F8_PARAMS`、`PP_PARAMS`、`CK_PARAMS`。
  - 三张图在 `solutions/distributed/` 里各有一个 Python 孪生（`fp8_training.py`、`parallel_plan.py`、`fault_tolerance.py` 里的 `figure_readouts` 等），图里的读数逐个对上，守卫也对等（TypeScript 拒绝的坏值，Python 一样拒绝，报一样的话，数字照 TypeScript 的 `String(x)` 打印），pytest 从单元测试的文件里读出它钉的读数表来比。三个新解法各自独立，不互相导入，也不导入别的解法，`_num`、`_js` 各抄一份；测试按 pytest 默认的 prepend 导入，`pytest.ini` 不用改；fp8-training、parallelism-planning 的测试另外按文件路径读以前的解法来对照：fp8-training 读 `solutions/inference/activation_fp8_fp4.py` 的 `fake_quant_fp8` 和 `solutions/rl-basics/mulberry32.py` 的 `mulberry32`，parallelism-planning 读 `solutions/distributed/activation_recompute.py` 的 `activation_bytes`、`full_recompute_bytes`，`solutions/distributed/pipeline_schedules.py` 的 `closed_form`、`micro_batches`、`p2p_bytes`，`solutions/distributed/tensor_parallel.py` 的 `tp_comm_bytes` 和 `solutions/transformer/params_flops.py` 的 `count_params`（`importlib.util.spec_from_file_location`，私有的模块名，不改 `sys.path`），解法本身不导入它们。三个文件名在两个 Python 上都不和标准库或已装的模块重名（规划时用 `importlib.util.find_spec` 查过 `fp8_training`、`parallel_plan`、`fault_tolerance`）。
- **图里的数都是确定的。** fp8-training 的图是一个按 `mulberry32(1)` 只用加法生成的 256 × 256 矩阵（第 20 个通道乘上滑块的倍数）按四种粒度量化再还原，逐个数精确地算；parallelism-planning 的图是一个 GPT 式的 70B 示意模型在 64 张卡上的显存、一步的时间和通信，按 zero-fsdp、activation-recompute、pipeline-parallel、tensor-parallel 的式子精确地算，同样的设定下和那几页的数逐个对上；fault-tolerance 的图是三种保存方式的损失随 checkpoint 间隔的曲线，按本页写的式子算。矩阵、模型、故障间隔和保存、重启的时间都是示意，在图下的说明和提示框里写「示意」，引到它的数的地方也写，不冒充测出来的结果。读数在每个滑块设定上都离进位的中点远（单元测试和 pytest 各查一次）。
- **页数：** 143 → 144（Task 2）→ 145（Task 4）→ 146（Task 6），Task 1、3、5 不加页。模块页、首页、`samples.spec.ts`、`smoke.spec.ts` 都按 `src/content` 自动算。首页卡片「分布式训练 / Infra」在 `f0807dc` 上由 `expert-parallel.spec.ts` 钉着（「7 个知识点 · 39 题」）：Task 2 把这一处删掉、在 fp8-training 的 spec 钉「8 个知识点 · 44 题」，Task 4 把它移到 parallelism-planning 的 spec（「9 个知识点 · 50 题」），Task 6 移到 fault-tolerance 的 spec（「10 个知识点 · 55 题」）。「手撕代码」的卡片没有 spec 钉数（`home.spec.ts` 按 `src/content` 算；`src/lib/site-model.ts` 把有手撕题或有「手撕」一节的知识点都算进去，所以三步是 119 · 101、120 · 101、121 · 101）。
- **已有页面只加指向、改 `related` 和「记号」。** 见各任务的「原文 / 改成」和末尾「依赖已有页面的原文」。`src/styles/viz.css` 有 3 处「末尾追加」（Task 1、3、5），不用原文定位；`src/data/glossary.ts` 加 3 条（Task 2 的 `MXFP8`，Task 6 的 `MTBF`、`ETTR`），不改已有的条目（`MFU` 仍指 params-flops，`HFU` 仍指 activation-recompute，`FP8` 仍指 activation-fp8-fp4）。
- **`related` 在用到的那个任务里补齐。** 构建检查 `related` 必须双向、指向的知识点必须存在，所以每个任务把两边一起改：
  - Task 2 后 fp8-training 是 `[activation-fp8-fp4, expert-parallel, optimizer-memory, train-inference-mismatch]`，这四页的末尾各加 fp8-training（activation-fp8-fp4 共 4 个、expert-parallel 共 6 个、optimizer-memory 共 4 个、train-inference-mismatch 共 7 个）。
  - Task 4 后 parallelism-planning 是 `[zero-fsdp, tensor-parallel, pipeline-parallel, context-parallel, collectives-ddp, activation-recompute, fp8-training]`，zero-fsdp（共 8 个，到上限）、tensor-parallel（5）、pipeline-parallel（4）、context-parallel（5）、collectives-ddp（5）、activation-recompute（6）、fp8-training（5）的末尾各加 parallelism-planning。
  - Task 6 后 fault-tolerance 是 `[parallelism-planning, training-stability, collectives-ddp, rl-frameworks]`，training-stability（5）、rl-frameworks（6）、collectives-ddp（6）、parallelism-planning（8，到上限）的末尾各加 fault-tolerance。
  - `reviewed: true` 的页面（params-flops、glu-ffn、attention-variants 等）不改，新页面单向链过去。

**Tech Stack:**
- Astro 7.5（static）+ MDX、React 19（`@astrojs/react`）
- Vitest 4（`react-dom/server` 的 `renderToStaticMarkup`）、Playwright
- Python 3.12+ / pytest 9、NumPy 和 CPU 上的 PyTorch（都是已有的依赖）。规划时本机的 Python 是 3.14.6（numpy 2.4.6、pytest 9.0.3、torch 2.12.0），CI 版本的 venv `/private/tmp/p8d-t215` 是 numpy 2.5.5、pytest 9.2.0、torch 2.15.0，两边的结果一样（差别见 Design decision 11）。测试不建进程组、不开 socket、不写文件、不依赖时钟和 libm 的最后一位：FP8 的舍入在格点上精确地比，显存、bubble 和通信用 `fractions.Fraction` 精确地算，和浮点比较时写 `rtol=0` 和明确的绝对误差，理由和实测的误差写在注释里；没有用 SciPy。
- 不新增依赖

**相关文档：**
- Spec：`docs/superpowers/specs/2026-12-14-llm-interview-review-site-design.md`。主要看 §3 里 distributed 那一行、§5.2 头部字段、§5.3 手撕代码、§7.2 交互组件（Explorable）、§7.4 联动、§9 准确性、§10 质量检查。
- 前沿检索：`.superpowers/sdd/phase2-batch10-distributed-frontier.md`。相关的条目：A8 fp8-training、A9 parallelism-planning、A10 fault-tolerance，以及它们引用的 B、C 条目（2026 年 6 月以后的只进追问）；D 节表格的第 8–10 行和表格之后的说明（15c 的指针和 `related`、题目 id 的前缀、解法的文件名、写作口径、要核对的 [记忆]）；E 节。`.superpowers/sdd/progress.md` 的 D287、D288 和 15a、15b 的 D289–D315。
- 第 1 批约定和 5a–15b 的决定：`.superpowers/sdd/batch1-conventions.md`，尤其是「15a 决定」「15a 审核后确认的事实（15b 起照用）」「15b 决定」「15b 审核后确认的事实（15c 起照用）」（本计划的 Design decision 8 逐条落实了；执行前再读一遍，控制方以后又加了的照它改）。
- 上一份计划：`docs/superpowers/plans/2026-12-23-plan-15b-distributed.md`，格式、检查顺序和 Explorable 的写法都和本计划一样。Explorable 的先例是 15a 的 `ActMemExplorer`、`CollectivesExplorer` 和 15b 的 `PipelineExplorer`。
- 内容范例：15a 的 `activation-recompute.mdx`（Explorable 加必做的解法）、15b 的 `pipeline-parallel.mdx`；没有手撕题、有解法的知识点照 `optimization/optimizer-memory.mdx`。
- 规划时的核对笔记：`.superpowers/sdd/15c-logs/facts/facts-fp8.md`、`facts-plan.md`、`facts-ft.md`（每一份末尾有对前沿文件的更正和没能确认的条目）。

**前置条件和分支：** `main` 在 `f0807dc`（15b 在 `36df1c4` 写完，D312、D313 的 `bb4a5e4` 和 D315 的 `f0807dc` 修了审核的意见）。本计划在 `f0807dc` 的副本上演练，写完以后又在 `f0807dc` 的一份新克隆上只按本计划的文字重放了一遍（见 Self-review 的「重放」一条）。控制方从 `main` 建 `plan-15c-distributed`。开始前按末尾的检查命令逐条复核。开始前的数（在 `f0807dc` 上实测）：typecheck 退出码 0，Vitest 154 个文件、1573 个测试，pytest 1550（两个 Python 一样），143 页，E2E 1954 passed、12 skipped（本地 8.5 分钟）；题目 673 道（概念 217、对比 124、计算 115、开放 122、手撕 95），首页「分布式训练 / Infra」是「7 个知识点 · 39 题」，「手撕代码」是「118 个知识点 · 100 题」，「优化器与训练动态」是「9 个知识点 · 49 题」，「预训练」是「11 个知识点 · 60 题」，「推理优化」是「14 个知识点 · 74 题」，「对齐与 RL」是「14 个知识点 · 73 题」，「RL Gym / 环境」是「10 个知识点 · 53 题」（本计划改到这几个模块的页，只改句子、`related` 和「记号」，它们的卡片不变）。

```bash
git switch plan-15c-distributed
test -f docs/superpowers/plans/2026-12-23-plan-15b-distributed.md && test -f src/content/topics/distributed/pipeline-parallel.mdx && test -f src/content/topics/distributed/context-parallel.mdx && test -f src/content/topics/distributed/expert-parallel.mdx && test -f src/content/topics/inference/activation-fp8-fp4.mdx && test -f src/content/topics/alignment-rl/train-inference-mismatch.mdx && test -f src/content/topics/optimization/optimizer-memory.mdx && test -f src/content/topics/optimization/batch-size-noise-scale.mdx && test -f src/content/topics/pretraining/training-stability.mdx && test -f src/content/topics/rl-gym/rl-frameworks.mdx && test -f solutions/inference/activation_fp8_fp4.py && test -f solutions/rl-basics/mulberry32.py && test -f solutions/distributed/activation_recompute.py && test -f solutions/distributed/pipeline_schedules.py && test -f solutions/distributed/tensor_parallel.py && test -f solutions/transformer/params_flops.py && test ! -e src/content/topics/distributed/fp8-training.mdx && test ! -e src/content/topics/distributed/parallelism-planning.mdx && test ! -e src/content/topics/distributed/fault-tolerance.mdx && test ! -e solutions/distributed/fp8_training.py && test ! -e solutions/distributed/parallel_plan.py && test ! -e solutions/distributed/fault_tolerance.py && test ! -e src/lib/fp8-scaling.ts && test ! -e src/lib/parallel-plan.ts && test ! -e src/lib/ckpt-interval.ts && test "$(command grep -rc 'f8x__\|ppx__\|ckx__' src tests | command grep -v ':0$' | wc -l | tr -d ' ')" = 0 && test "$(command grep -rc 'id: fp8t-\|id: parplan-\|id: fault-' src | command grep -v ':0$' | wc -l | tr -d ' ')" = 0 && test "$(command grep -c "term: 'MXFP8'\|term: 'MTBF'\|term: 'ETTR'" src/data/glossary.ts)" = 0 && test "$(command grep -l '^reviewed: true' src/content/topics/distributed/*.mdx src/content/topics/inference/activation-fp8-fp4.mdx src/content/topics/alignment-rl/train-inference-mismatch.mdx src/content/topics/optimization/optimizer-memory.mdx src/content/topics/optimization/batch-size-noise-scale.mdx src/content/topics/pretraining/training-stability.mdx src/content/topics/rl-gym/rl-frameworks.mdx | wc -l | tr -d ' ')" = 0 && echo 'ready for plan 15c'
```

Expected：打印 `ready for plan 15c`（倒数第四项确认 CSS 前缀 `f8x__`、`ppx__`、`ckx__` 还没有人用过，倒数第三项确认题目 id 的前缀 `fp8t-`、`parplan-`、`fault-` 还没有人用过，倒数第二项确认三个新缩写还没登记，最后一项确认本计划改到的已有页面都还是 `reviewed: false`）。没有打印就停下，找控制方确认分支。然后按末尾「依赖已有页面的原文」一节的检查命令逐条确认；有对不上的，按那一节的说明处理。

## Design decisions

1. **对比题：三页各一道（E12），题干都以「对照本页「图示」一节，」开头，答案里各有一条「**在图上看。**」，按它点名的设定核对过，读到的每个数由 E2E 按条钉住（KaTeX 里的也钉）。** `fp8t-compare` 把离群通道从 1 倍拉到 100,000 倍，读四种粒度的平均误差、变成 0 的个数和 scale 的个数，再讲为什么是这个顺序、细粒度的代价和激活、权重、激活的梯度各用哪种；`parplan-compare` 在 ZeRO-1、选择性重算下读 $8\times1\times8$、$4\times2\times8$、$1\times8\times8$ 的显存、bubble、MFU 的上限和三种通信；`fault-compare` 读默认设定和 10 万张卡、保存 5 分钟时三种保存方式的最低点和损失，再讲异步保存什么时候顶在 $\tau = w$ 上。三道都是对着图的对比题（12a–15b 的先例，D253、D269、D282、D292、15b 的 Design decision 1），**要用户在批次审核时确认**；`fp8t-compare` 和 `parplan-compare` 的「在图上看」以外的条目最长，最需要用户看一眼，不同意的改成概念题（id、题数不变）。
2. **任务顺序、order、前缀和标题。** `Fp8ScaleExplorer`（Task 1）→ fp8-training（2）→ `ParallelPlanExplorer`（3）→ parallelism-planning（4）→ `CkptIntervalExplorer`（5）→ fault-tolerance（6），理由见 Architecture。order 照前沿文件 D 表：8、9、10。题目 id 前缀 `fp8t-`、`parplan-`、`fault-`（规划时在 `src` 里查过没人用）。CSS 前缀 `f8x__`、`ppx__`、`ckx__`（规划时在 `src`、`tests` 里查过没人用）。库文件 `src/lib/fp8-scaling.ts`（导出以 `f8`、`F8_`、`f8x`、`F8X`、类型 `F8` 开头）、`src/lib/parallel-plan.ts`（`pp`、`PP_`、`ppx`、`PPX`、`Pp`）、`src/lib/ckpt-interval.ts`（`ck`、`CK_`、`ckx`、`CKX`、`Ck`）。解法 `fp8_training.py`、`parallel_plan.py`、`fault_tolerance.py`。标题：「FP8 与 FP4 训练：缩放粒度、DeepSeek-V3 的配方与 MXFP8 / NVFP4」「并行策略怎么定：显存估算、MFU 与 3D / 4D 并行的组合」「大规模训练的容错：checkpoint 间隔、异步保存、弹性与掉队者」。
3. **记号（前沿文件 E10、D288）：** 三页和 15a、15b 的七页共用 Megatron 的 $s$、$b$、$h$、$a$、$L$、$t$，流水线的 $p$、$m$、$v$，别的并行度一起出现时数据并行的路数写 $N_{\text{DP}}$；上下文并行、专家并行的度和每张卡的峰值写成文字（不再占 $C$、$E$、$F$、$P$）。
   - fp8-training：$X$（线性层的输入，行是 token、列是通道）、$W$（行是输入通道、列是输出通道）、$Y = XW$、$\nabla Y$、$\nabla X$、$\nabla W$，内维写成文字；$x$、$\hat x$（一个值和它量化再还原的值）、$\mathrm{amax}$、$\gamma$（一块的 scale）、$\mathrm{e4m3}(\cdot)$、$N_C$（2412.19437 v2 §3.3.2 的提升间隔）；delayed scaling 的历史长度写成文字（Transformer Engine 的 `amax_history_len`）。不用 $s$（序列长度）作 scale。
   - parallelism-planning：$t$、$p$、$N_{\text{DP}}$（2104.04473 v5 记作 $t$、$p$、$d$）、$N = tpN_{\text{DP}}$（卡数）、$m$、$b$、$B = N_{\text{DP}}\,b\,m$（全局 batch，按序列条数）、$v$、$\Psi$（参数量）、$s$、$h$、$a$、$L$；计算题里照论文写的 $6LH(2QT)$、$4\times(24Bsh^2 + 4Bs^2h)$ 在「记号」里说明。
   - fault-tolerance：$N$（卡数，和 parallelism-planning 的 $N$ 一样是整个任务的卡数）、$M_1$、$M = M_1/N$、$\tau$、$\delta$、$w$、$R$、$u = \tau/M$、$\phi$、$\mathbb{E}_x$、$y$，时间按分钟；2410.18124 v1 的 $T_f$、$T_s$ 和 1302.3752 v2 的 $\mu$、$C$、$T$、$R$、$D$ 在「记号」里对照。
   - 和已有页面的冲突，每页的「记号」点名，**两边都写**（「15a 审核后确认的事实」第 17 条）。本计划改到的「记号」：collectives-ddp（Task 2 的 $\gamma$、$X$，Task 4 的 $N$、$m$、$A$、$p$、$a$、$s$，Task 6 的 $M$、$M_1$、$R$）、tensor-parallel（Task 2 的 $Y$，Task 4 的 $m$、$B$）、zero-fsdp（Task 2 的 $W$、$\nabla W$，Task 4 的 $N$、$m$、$s$）、pipeline-parallel（Task 2 的 $W$，Task 4 的 $B$、$N$，Task 6 的 $M$、$M_1$）、context-parallel（Task 2 的 $x$，Task 4 的 $N$、$B$）、activation-recompute（Task 4 的 $m$、$v$、$B$、$N$）、batch-size-noise-scale（Task 4 的 $B$：两页都是一步的 batch，那一页按样本数计，一条序列算一个样本时一样）。`reviewed: true` 的页（params-flops）只在新页这边写。另有四页只在新页这边写了，都是 `reviewed: false`，留给批次审核定（和 15b 清单第 10 节第 2 条一样）：activation-fp8-fp4 没有「记号」一段，fp8-training 说它的 $X$、$W$ 和本页一样、它的 $s$ 是平滑因子；optimizer-memory 的 $W$ 和 fp8-training 的差一个转置；zero-fsdp 的 $N$ 是数据并行的卡数，fault-tolerance 的 $N$ 是整个任务的卡数；rl-frameworks 正文里的 $N$ 是参数个数，它的「记号」一段没有 $N$。三页新页之间没有要点名的冲突：parallelism-planning 和 fault-tolerance 的 $N$ 意思一样，fp8-training 的字母另外两页都不用（fault-tolerance 的 $\mathbb{E}_x$ 里的 $x$ 是一段长度，只在下标里出现，没有点名 fp8-training、context-parallel 的 $x$，见「15c 决定」的待审一条）。每一处改动都锚在别的 15c 任务不改的那一个分句上，或者写成前面任务改完以后的样子；钉着这些「记号」的 spec 在同一个任务里改。各页完整的记号见「15c 决定」。
4. **缩写表（E6、D288）：** 登记 `MXFP8`（Microscaling FP8，微缩放 8 位浮点，`topic: 'fp8-training'`，Task 2，接在 `MXFP4` 后面）、`MTBF`（Mean Time Between Failures，平均无故障时间）和 `ETTR`（Effective Training Time Ratio；`fault-100k` 的答案用到），都是 `topic: 'fault-tolerance'`，Task 6，接在 `EP` 后面、`MDP` 前面。已有的条目不改：`MFU` 仍指 params-flops，`HFU` 仍指 activation-recompute，`FP8` 仍指 activation-fp8-fp4。规划时在 `tests/` 里查过，没有 spec 钉缩写表里条目的次序。散文里没登记的全大写名字放反引号（`E4M3`、`E5M2`、`E8M0`、`NVFP4` 的两级 scale、`HDFS`、`NVRx`、`SPARe`、`FT-HSDP` 这类），论文标题里的不算。规划时 `15c-logs/scripts/abbrmdx.py` 查三页和改到的十三页都是 `[]`，`figabbr.py` 查三张图的库和组件都是 `[]`。
5. **示意和精确。** 见 Architecture。fp8-training 的提示框和图下的说明写明矩阵是合成的（`mulberry32(1)` 只用加法生成、第 20 个通道乘上倍数），误差是离群通道以外的值的平均相对误差（变成 0 的算 100%），scale 用 64 位浮点算（实际的 FP32 scale 和 Tensor Core 段内约 14 位的累加都不模拟，本页的模型）；parallelism-planning 的写明 70B 是 GPT 式的示意形状（$h = 8192$、$a = 64$、$L = 80$，不是 Llama 2 70B 的 GQA 和 SwiGLU），MFU 是只扣 bubble 和重算的上限（「示意，没算通信和掉队」），1 GB 是 $10^9$ 字节；fault-tolerance 的写明卡数、故障间隔、保存和重启的时间都是随手取的，故障独立、按指数分布，曲线是 1302.3752 v2 §3 的精确式（不算修机器的停机），最低点用二分法解本页推的方程。三张图的读数都是 lib 算的、单元测试在每个设定上钉住，Python 孪生逐个对上。
6. **2026 年 6 月以后的论文（D36、E11 的严格读法）：** 只在「**追问」开头的段落里，第一次出现写「2026 年的 xxxx（N 位作者，只看了摘要）」（DOI 的写「2026 年 `<会议>` 的一篇（doi …，N 位作者，只看了摘要）」），同一段里后面的写「同年的 xxxx（…）」，转述摘要的每一句都带「摘要说」；图注、图里的字、速览里不出现（E2E 查 `#overview`、`.prose`、图）。fp8-training 有 8 篇：2609.37852（v2）、2611.03344、2609.33591（v3）、2611.12832、2610.24343、2607.04422（v2）、2609.22870、2607.26515（v2）；parallelism-planning 有 3 篇：2609.14306、2611.08660 和 ACM Queue 的 doi 10.1145/3839112；fault-tolerance 有 5 篇：2607.04749、2609.18178、2610.07593（v2 的摘要）、`SIGCOMM` 的 doi 10.1145/3789240.3829152 和 `ASE` 的 doi 10.1145/3832783.3834462。作者数都写在页面上，规划时按摘要页核对（`15c-logs/facts/` 的三份笔记）。
7. **写作口径（前沿文件 E 节、brief 和 11a–15b 的教训）：**
   - 每一句结论都写明设定：模型和大小、卡数、互联、比的是谁、版本 vN（例如 FP8-LM 的 39%、75%、37% 是 2310.18313 v2 的，v1 是 42%、64%、17%；DeepSeek-V3 的「相对误差在 0.25% 以内」是 2412.19437 v2 附录 B.1 在 16B / 1.33T 和 230B / 0.9T 上的消融）。
   - 论文的结果写在它真正出现的实验上：2506.08027 v2 的 15T token 是在 Hopper 上模拟的；2104.04473 v5 的 52% 是硬件 FLOPs 的利用率（本页按附录的式子算的 MFU 约 39.2%）；Llama 3 的 78% 是 419 次意外中断里的；FT-HSDP 的 44% → 80% 是 2602.00277 v1 的分析，不是跑出来的。
   - 数据并行的通信和计算重叠引 Llama 3 v3 §3.3.2、MegaScale v1 §3.2、2205.05198 v1 §6.3，不引 2104.04473；「数据并行越多、bubble 越大」只在 $p$、$B$、$b$ 都不变时成立，每一处都带条件。
   - 业界的做法写「公开配置写的是」并点名配置，或写「`torch` 的源码里是」并带版本；[记忆] 的不写成事实（Young 1974、Daly 2006 只看了元数据，式子按 2410.18124 v1 §1、1302.3752 v2 §1、§3 的写法引）。
   - 「本页算的」「本页推的」「本页的规则」「本页的模型」「本页的读法」标出不是论文原话的数和推理，每个「本页算的」数都有测试。
   - 引用本页的题写「见本页「面试追问」一节里讲…的那道题」，别的页的题写「那一页「面试追问」一节里讲…的那道题」，别的页写「「〈标题〉」那一页」，读者看到的文字里不写题目 id。
8. **15a、15b 审核后确认的事实，本计划这样落实：**
   - **钉住哪个是哪个，读数行的次序也钉；`aria-label` 和 `data-*` 在每个设定上都钉。** 单元测试在 6 个滑块设定上（fp8-training）、60 个上（parallelism-planning：5 种配置 × 4 级 ZeRO × 3 种重算）、180 个上（fault-tolerance：5 × 3 × 4 × 3）钉图的 `aria-label`、`data-*` 和每一行读数；E2E 在两头和点名的设定上再查。
   - **接指针的范围就是看得见的那一块（D297），透明形状加 `stroke-width: 0`（D298）。** fp8-training 的条和图例色块自己接指针；parallelism-planning 的每一段条、小格上面是和它一样大的透明矩形，不窄于 8；fault-tolerance 的三条线各有一条按相邻两线的中点和框顶裁开的热区，线上的圆和三角另成一组画在三块热区后面。E2E 在 1280 和 390、两种主题下先用 `elementFromPoint` 确认最上面的是要指的那个，再逐种指。
   - **每个参数都变一次，每个常数都在非默认值上测一次，守卫两边都钉，每个守卫分支都走到，两个孪生都钉。** 守卫拒绝的一侧钉报错的整句，接受的一侧钉每个边界上的值能过；inf、NaN 在 `int()` 之前就拒绝，拒绝 `bool` 时也拒绝 `np.True_`；Python 和 TS 的同一个守卫报同样的话（`_js` 按 ECMAScript 的 `Number::toString` 打印，测试按字面的字符串核对）。删掉任何一个守卫分支，两个 Python 上都至少失败 1 个。页面说不改输入的函数，测试查原地修改。
   - **页面自己说的数都钉。** 散文、推导、答案、图注、提示框、「测试」一段和 README 里写的每个数都有 pytest 断言或 E2E 钉住；对比题答案里的每一组数按条钉；同一个数在页面出现两次时，E2E 两处都查；「测试」一段和 README 说的不比测试查的多。
   - **等价的两种写法比完所有情况，不只比第一个**（四种粒度逐块的量化和测试里按下标另算的比，显存的式子和 zero-fsdp、activation-recompute、pipeline-parallel、tensor-parallel 的解法在同样的设定下逐个比，精确的最低点和每十倍 2000 个点的网格比）；**测试数据让每一项都起作用**（离群通道让四种粒度的误差都不一样，checkpoint 少存 RNG、数据位置、优化器、调度器任何一样都接不上）。
   - **注释说查了的，后面就有断言；在每个设定上核对「一直」「都」「最低」这种句子**（图下的说明和图注里每一句关于图的话，在所有设定上用 lib 核对过）。
   - **画的次序让该看见的看得见；标签、图注、读数在 1280 和 390 下都放得下**（三个 spec 查字没有出框、没有互相压住）。
   - **滑块的值那一栏放得下最长的值**（fault-tolerance 的「100,000 小时」约 93px，值栏是 7em；parallelism-planning 的第一个滑块叫「配置 t × p × N_DP」，1024 下不折行）。
   - **读数里数和单位之间用 `\u00a0`，页面正文不用。** 单元测试和 pytest 按 `\u00a0` 比对；E2E 要钉它就用 `textContent`。
   - **答案、图注和提示框里引的图上的数，E2E 都钉，KaTeX 里的也钉**（`annotation[encoding="application/x-tex"]` 按 TeX 源码查）；构建日志里没有 `unrecognized`、`strict mode`。
   - 命中路径写 `.viz-svg .xx__hit, .viz-svg [data-hl-on] .xx__hit`，E2E 在两种主题下查点亮时透明形状的 `stroke` 是 `none`、`stroke-width` 是 `0px`、填充透明；点亮的描边是 `--link-hl`，点亮的颜色和不点亮时的颜色在两种主题下都不一样（D188；三张图的填色和线色都不用 `--link-hl` 和 `--warn`；parallelism-planning 的单元测试查每根条里的颜色两两至少差 20 ΔE76、点亮的描边和每种填色也是；fault-tolerance 的内存副本画成正文色，不用和主色在亮色主题下只差 15.9 ΔE76 的 `--viz-latent`）。
   - **点亮时的 CSS 在 E2E 里真的用指针点亮、两种主题都查**；手机上再点一次同一组会熄掉。
   - **容差的理由写实测的误差；版本每一份都带**（图注、测试的名字、代码的注释、README 里写 `torch` 2.12.0、2.15.0 和论文的 vN）；一处加了条件，所有副本都加。
   - **单位换算写明**（1 GB 是 $10^9$ 字节；KiB 是 1024 字节；scale 的位数按 FP32 记，2412.19437 v2 没写 1×128、128×128 的 scale 用什么格式，本页按 FP32 记）。
   - **说清是谁的实现，说法和代码的范围一样宽。** 「手撕」一段照实写解法 import 的东西；页面显示的代码用到没显示的辅助函数或常量时，「手撕」那一段写一句它是什么、在哪个文件里。
   - **README 的图条目照抄图注的限定**（「示意」、合成的矩阵、示意的 70B、随手取的时间）。
   - `@step` 的说明里不写全角冒号；⚠️、💡 的注释紧贴在它解释的那一行上面，守卫放在 `@step` 那一行下面。
   - `title`、`summary` 里的名字不加反引号。
   - 锚在前面任务写的行上的「原文」，写的是那个任务改完以后的样子；执行时前面的任务被审核改过，先按改过的复核。计划里的预期失败数和对图形状的描述在最后一次重放上重新量过。
9. **每页加了什么（和已有页面的分工，前沿文件 A8–A10 的「分工」、E3、E4）：** activation-fp8-fp4 讲 FP8、FP4 的格式和推理时的激活量化，fp8-training 只讲训练（三次矩阵乘、缩放粒度、DeepSeek-V3 的配方、delayed scaling、MXFP8 和 NVFP4 的训练）；train-inference-mismatch 讲 RL 里训练和推理精度不一致，fp8-training 指过去；expert-parallel 讲 FP8 的 dispatch 字节数，fp8-training 讲那份 scale 从哪来；zero-fsdp、activation-recompute、pipeline-parallel、tensor-parallel 各讲一种显存或通信的账，parallelism-planning 把它们放进同一个配置里比、不重推；params-flops 讲 MFU 的定义，parallelism-planning 只讲 MFU 掉在哪里；training-stability 讲回滚和跳数据，rl-frameworks 讲 RL 框架的容错，fault-tolerance 讲预训练时 checkpoint 的间隔、要存什么、弹性和掉队者。hardware、system-design、long-context 还没建，只写成文字、不链。
10. **`related` 和指针（前沿文件 D 节、E4、E5、D288）：** 见 Architecture 和「15c 决定」的指针一条。改到的已有页面都是 `reviewed: false`；`reviewed: true` 的页面不改。每一句指针照目标页的标题写成「「〈标题〉」那一页」，用目标页自己的说法；引的标题里有冒号的那一句不再有别的全角冒号（`colons.py` 查）。钉着被改的句子的 spec 在同一个任务里改，新页之间的 `related` 和首页卡片的数在后面的任务里跟着改（Task 4 改 fp8-training 的页和 spec，Task 6 改 parallelism-planning 的页和 spec）。
11. **`torch` 2.12.0 和 2.15.0。** 规划时在两个版本上读了源码、用 `inspect` 和 CPU 上的小例子试过，不建进程组：
    - `float8_e4m3fn`：先截到 ±448 再转，两个版本和本页的 `e4m3` 逐个相同（输入先转成 float32：两个版本都把 float64 先舍入到 float32 再转，会舍入两次）。不同的是不截断就转：2.12.0 超过 464 和 inf 得 NaN，2.15.0 截到 ±448。测试只读出这一点、按版本记下，解法和页面都不依赖（页面只说先截断再转）。
    - `torch.distributed.checkpoint` 的 `save`、`async_save`、`load`、`get_state_dict`：签名和文档两个版本一样（`async_save` 是实验性的，默认在返回之前把状态拷到 CPU 内存，要 CPU 的后端；按新的切法加载）。`torchrun` 的 `--nnodes` 默认 `1:1`、`--max-restarts` 默认 0，出故障或成员变了就杀掉所有活着的 worker，两个版本一样；`init_process_group` 的文档写 NCCL 默认 10 分钟超时。不同的是 `torch.random.fork_rng` 的 `device_type` 默认值：2.12.0 是 `'cuda'`，2.15.0 是 `None`。页面写明两个版本各是什么；测试按版本取预期值，别的只读两个版本都有的源码片段和文档字符串，不调用、不比签名的全貌。
    - parallelism-planning 的解法和测试不用 `torch`。

### 联动 key

| 页面 | key | 图里 | 代码里 |
|---|---|---|---|
| fp8-training | `tensor`、`tile`、`block`、`mx` | 那种粒度的六根条、图例里它的色块和一行读数；最后一行读数（参与平均的个数和逐张量的 $\gamma$）和图例的名字没有 key | `block_shape` 里四种粒度各自的块形状那一行 |
| parallelism-planning | `param`、`grad`、`optim`、`act`、`compute`、`recomp`、`bubble`、`tp`、`dp`、`pp` | 显存条（`param` 到 `act`）和时间条（`compute` 到 `bubble`）里的那一段、条右边它的小格、盖住它们的透明矩形和一行读数，图例里它的一对（不带 key，点亮别的 key 时变淡）；`tp`、`dp`、`pp` 只有一行读数；合计那一行没有 key | `model_state_bytes` 里参数、梯度、优化器状态各一行，`layer_activation_bytes` 的最后一行（`act`），`bubble_share`、`hfu_over_mfu` 里选择性重算的一行、`step_shares` 算计算份额的一行，`comm_bytes` 里张量、数据、流水线并行各一行 |
| fault-tolerance | `sync`、`async`、`mem` | 一条线和它的热区、线上的圆和三角、一行读数（`async` 指着时竖虚线不变淡）；第一行读数（整个任务的 $M$）和图例没有 key | `lost_share` 里算 $e^{(\tau+\text{停顿})/M} - 1$ 的一行（`sync`）和算 $e^{R/M}$ 的一行（`mem`），查 $\tau$ 不比写一次短的一行和 `best_interval` 的最后一行（`async`） |

每页的 key 不重复；页与页之间可以重复（联动只在一页之内）。

### 核对过的数字

规划时按 2026-12-23 能取到的版本读了原文的相关小节（核对笔记在 `.superpowers/sdd/15c-logs/facts/`），页面里的数都写了出处（节、式、表、图、版本）。图里的数、「推导」里代入的数和计算题的数由本计划的代码算出，测试逐个核对；「15c 决定」列出最需要再核对的事实。

### 维度表和公式的余量

规划时在 Task 6 以后的树上用 `.superpowers/sdd/tools/measure.mjs`、`pre-scroll.mjs` 和 `.superpowers/sdd/15c-logs/scripts/` 里的 `slack390all.mjs`、`inlinew.mjs`、`acwide.mjs`、`sliderw.mjs`、`svgfit.mjs` 量过（亮色和暗色一样）；Task 2、4、6 的 Step 12 各有那一步的预期（Task 4、6 的是在演练的 Task 4、Task 6 以后的树上量的），下面是三页都写完以后的数：

- **表：** 本计划没有新的维度表。改到的页面里有四张表，本计划都不改：activation-fp8-fp4 的（1280 下 `cw` 760px、`nat` 671px，余量 89px）、tensor-parallel 的（余量 51px）、zero-fsdp 的（余量 117px）和 rl-frameworks 的（余量 50px）；390 下都在自己的框里横向滚动。
- **显示公式：** 1280 下都没有被截断的，最小余量 fp8-training 492px、parallelism-planning 425px、fault-tolerance 446px；改到的页面和以前一样（activation-fp8-fp4 419px、train-inference-mismatch 200px、optimizer-memory 426px、expert-parallel 594px、collectives-ddp 431px、tensor-parallel 452px、zero-fsdp 217px、pipeline-parallel 475px、context-parallel 461px、activation-recompute 422px、batch-size-noise-scale 467px、training-stability 534px、rl-frameworks 456px）。390 下展开全部答案，三页都不滚动，最小余量 fp8-training 82px（$\gamma$ 和 $\hat x$ 那一行）、parallelism-planning 15px（MFU 和 HFU 那一组）、fault-tolerance 36px（$\mathbb{E}_x$ 的积分那一组）；train-inference-mismatch 原有的两个式子各滚动 210px、zero-fsdp 原有的 `\underbrace` 一行滚动 195px，本计划不动。
- **行内公式：** 390 下展开全部答案，十六页都是 `overflowing=0`；最宽的 fp8-training 331px（框 350px）、parallelism-planning 348px（框 350px，$4\times(24Bsh^2 + 4Bs^2h)$，余量只有 2px）、fault-tolerance 346px（框 350px，$M = M_1/N$）。
- **代码：** 三个解法的 AnnotatedCode 1280 下都是 `cw` = `sw` = 758px（不滚动）；fp8-training 答案里的代码块 1280 下也不滚动。390 下 fp8-training 的代码块多出 388px、三页的 AnnotatedCode 多出 308、323、294px，都在自己的框里滚动（D62）。改到的已有页面里原来 1280 下就滚动的 AnnotatedCode（train-inference-mismatch 112px、zero-fsdp 114px）本计划不动。
- **滑块：** 十种宽度下每个滑块的名字都是一行（`h23`），轨道都宽于 100px。fp8-training 的一个滑块 390 下 320px、600 下 530px、601 下 355px、1024 下 530px、其余 554px；parallelism-planning 的三个最窄是 1024 下的「配置 t × p × N_DP」124px（800、900、1280、1600 下 136、212、220px）；fault-tolerance 的四个最窄是 1024 下的「单卡故障间隔 M₁」128px（800、900、1280、1600 下 200、140、175、174px）；390、480、600 下每页的滑块都一样宽（320、410px，600 下 fp8-training 530px、另两页 256px）。
- **图：** 三张图 1280 下画板 704px、390 下 294px，字都在画板里（`Fp8ScaleExplorer` 15 个字、`ParallelPlanExplorer` 20 个、`CkptIntervalExplorer` 16 个，每页在两头和点名的设定上都量过）。

## Global Constraints

- **端口：** 绝不使用、也不探测 4321 端口（本机另有一个无关的服务）。
  - E2E 只用这一种方式运行：`env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`。只跑某个文件时在后面加路径，例如 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/fp8-training.spec.ts`。4399 是控制方分配给实施者的端口（规划时演练用的是 4397，审核用 4393–4396，控制方用 4398）；控制方指定别的端口时，全文的 4399 一起换。量宽度时起的预览也用 4399，见下面的「测量工具」。
  - E2E 测的是 `dist/`，改了代码或内容要先 `npm run build`。
  - Playwright 的 `webServer` 会复用已经在这个端口上的服务：跑 E2E 前先停掉自己开的 preview，否则测到的是旧的 `dist`。端口上已经有别人的服务时换一个空端口，不要动别人的进程。
  - 跑完用 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 确认没有输出。停服务只停自己开的，按自己记下的、或 `lsof` 查到的自己那个进程的 PID 停（`astro preview` 会自己转到后台，PID 在它打印的那一行里）。别的代理可能同时在 4393–4398 上跑服务，那些进程一律不碰。跑完也查一下有没有自己留下的无头 Chromium。
  - 只监听本机：预览用 `npx astro preview --port 4399 --host 127.0.0.1`，不绑定 `0.0.0.0`。
- **shell：** 命令都写 `command grep`、`command find`。macOS 的 `sed -i` 要写成 `sed -i ''`。不带引号的 heredoc 里不要写反引号。zsh 里变量后面紧跟冒号时写成 `"${rev}:path"`，zsh 也不会按空格拆开 `$G` 这样的变量（要拆时写成数组 `"${G[@]}"`，或写成脚本用 bash 跑）。不要用 `git stash`。
- **每个任务的检查顺序：** `npm run typecheck` → `npx vitest run` → `npm run test:py`（和 CI 版本的 Python，见下） → `npm run build` → E2E 全量 → 题数和措辞的 `command grep`、图的源文件里的缩写、`papers` 的核对、`@step` 里的全角冒号、全角冒号的检查。每一步的预期输出写在任务里。只加单元测试的任务也跑 E2E 全量：它的数字应该不变。本地 E2E 全量大约 9 到 11 分钟（`f0807dc` 上 8.5 分钟，本计划加三个 spec）。机器负载很高时，偶尔有和本计划无关的测试在 `page.goto`、点击或水合上超时；单独重跑那个 spec 能过的，不算失败。CI 的构建任务限时 60 分钟，CI 上的 E2E 大约是本地的两倍：新 spec 只写必要的测试，图的重测试写 `test.slow()`。
- **日期：** 新页面的 `updated` 写实施当天的日期（控制方给出，或者 `date +%F`，本地时间）。下面文件里写的 `updated: 2026-12-23` 只是占位，建页面时就换成实施当天。构建拒绝晚于本地当天的日期（D183、D191），不要用 `TZ` 之类的办法绕过。只加句子、改 `related` 或「记号」的已有页面（activation-fp8-fp4、train-inference-mismatch、optimizer-memory、expert-parallel、collectives-ddp、tensor-parallel、zero-fsdp、pipeline-parallel、context-parallel、activation-recompute、batch-size-noise-scale、training-stability、rl-frameworks）的 `updated`、`reviewed` 都不动；本计划没有原地升级的页面。
- **依赖：** 不新增任何 npm 或 Python 依赖。
- **日志和备份：** 写进 `.superpowers/sdd/15c-logs/`（`.superpowers/` 已经 gitignore；每个任务开始前 `mkdir -p .superpowers/sdd/15c-logs/task-N`，N 是任务的编号），不要只放在 `/tmp`。这个目录里已经有规划时演练的日志和快照（`rec/`、`tmpl/`、`bak/`、`bundles/`、`facts/`、`scripts/`、`proto/`、`stage-*/`、`dl-*/`、`*.out`、`*.log`），不用管，也不往规划者的 `bak/` 里放东西；本任务的备份和日志放在 `task-N/` 里，备份文件的名字是文件名加 `.bak`。
- **测量工具就地运行：** `.superpowers/sdd/tools/measure.mjs`、`pre-scroll.mjs` 和 `.superpowers/sdd/15c-logs/scripts/` 里的 `slack390.mjs`、`slack390all.mjs`、`svgfit.mjs`、`sliderw.mjs`、`acwide.mjs`、`inlinew.mjs`、`valw.mjs`、`tbl390.mjs` 在仓库根目录直接 `node …` 运行，不要拷进仓库根目录。`measure.mjs` 加 `SHOTS=0` 不存截图。量的时候开一个 preview：`npx astro preview --port 4399 --host 127.0.0.1`，每条命令都写 `ORIGIN=http://127.0.0.1:4399/`（`15c-logs/scripts` 里的几个脚本不写时默认是规划时演练用的 4397，`measure.mjs` 默认 4398，所以一定要写）。量完按 PID 停掉；4399 被别人占着时换一个空端口。
- **Python：** 用 `npm run test:py`，有 `.venv/` 就用里面的 Python。不要往全局 Python 里 `pip install`。只跑一个文件时在后面加路径：`npm run test:py -- solutions/distributed/test_fp8_training.py`。`pytest.ini` 的 `addopts` 已经有 `-q`，命令里不要再加 `-q`，变异检查时用 `-q -o addopts=` 换掉它。`pytest.ini` 不用改（见 Architecture）。
  - CI 版本的 venv：`/private/tmp/p8d-t215`，它是指向 `.superpowers/sdd/ci-venv` 的符号链接；不在时用 `ln -sfn "$PWD/.superpowers/sdd/ci-venv" /private/tmp/p8d-t215` 重建，不要改这个 venv。每个任务的完整检查也用它跑一遍 `python -m pytest`（它的 `torch` 是 CI 的 2.15.0、numpy 2.5.5）；没有就跳过，在报告里说。
  - **没有进程组、没有网络。** 本计划不模拟集合通信：显存、bubble 和通信的字节数用 `fractions.Fraction` 精确地算，FP8 的舍入在 NumPy 的格点上算。不调 `torch.distributed.init_process_group`，不用 gloo、NCCL，不开 socket，不写文件（checkpoint 存进 `io.BytesIO`）。`torch` 只用 CPU 上的张量、`float8_e4m3fn` 的转换、`torch.save` / `torch.load` 和一个带 dropout 的小模型（fp8-training 的测试用 `torch` 的转换核对 `e4m3`，fault-tolerance 的解法和测试用它存、读 checkpoint 和训练）。页面点名的 `torch` 的 API（`torch.distributed.checkpoint` 的 `save`、`async_save`、`load`、`get_state_dict`，`torchrun` 的参数，`init_process_group` 的超时，`torch.random.fork_rng`，`DataLoader`、`RandomSampler`、`DistributedSampler`，学习率调度器的 `state_dict`）在两个版本的源码里读过，每一处都写「`torch` 2.12.0 和 2.15.0」；测试只用 `inspect` 读签名、源码和文档字符串，不调用，不建进程组（fault-tolerance 的测试查 `torch.distributed.is_initialized()` 是假）。
  - 做「确认测试抓得住典型的错误」那几步时，先执行 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`，并在命令前加 `PYTHONDONTWRITEBYTECODE=1`。
  - 这几步改的文件都还没提交：恢复要靠备份，**不要用 git 的检出或还原命令恢复文件**，那会把同一任务里其他还没提交的修改也一起冲掉。改之前 `cp <文件> .superpowers/sdd/15c-logs/task-N/<文件名>.bak`，看完 `cp` 回来，再用 `cmp` 确认和备份一样。
  - 变异检查和完整检查不要同时跑（AnnotatedCode 在构建时读解法文件），两个变异检查也不要同时跑（它们共用备份）。提交前再清一次 `__pycache__`。
  - 一个变异跑了 5 分钟还没结束就按 PID 停掉，算「抓得住」以外的问题记下来，不要让它一直跑（本计划的库和解法里的循环都有固定的步数）。
- **import 路径：** `src/lib/**` 和 `src/components/viz/**` 用相对路径（Vitest 没有 `@/` 别名）；MDX 和 `.astro` 用 `@/`；解法和测试按模块名 import（`from fp8_training import …`）。
- **内容规则：**
  - 界面和正文用中文，技术术语保留英文。只用公开资料，网站对整个互联网公开。使用包容性用语。
  - 新页面的头部：`reviewed: false`，`updated` 写实施当天（见上面的「日期」）。不用 YAML 锚点和 `<<:` 合并键。`reviewed: true` 的页面一页都不改（规划时查过：params-flops、attention-variants、glu-ffn、hyper-connections-attnres、attention-basics、gated-attention、norm-placement、qk-norm、residual-stream、rmsnorm-dyt、weight-tying 是 `reviewed: true`；本计划改的已有页面 activation-fp8-fp4、train-inference-mismatch、optimizer-memory、expert-parallel、collectives-ddp、tensor-parallel、zero-fsdp、pipeline-parallel、context-parallel、activation-recompute、batch-size-noise-scale、training-stability、rl-frameworks 都是 `reviewed: false`）。新页面可以单向链到 `reviewed: true` 的页面，不改它们。
  - 还没建的页面不链、不写「见……那一页」：hardware、system-design、long-context（以后的计划加指回来的句子，本计划只写成纯文字）；本计划的三页在建好以前也一样（Task 2 以前没有 fp8-training，Task 4 以前没有 parallelism-planning，Task 6 以前没有 fault-tolerance）。链路带宽、故障率只写论文、公开配置里写的数和本页标了「示意」的数。
  - YAML 的普通标量里不能有「空格 + 冒号 + 空格」，也不能以反引号开头（这样的行整行加单引号）。keyPoints 最多 5 条，单引号里的 `'` 写成 `''`；单引号的标量里不能有英文的单引号。
  - `related` 只能指向已经存在的知识点，而且必须双向，最多 8 个。构建检查，`samples.spec.ts` 也查。每个任务结束时都要双向成立。
  - 正文的二级标题只有 `## 直觉`、`## 图示`、`## 推导`、`## 手撕`，按这个顺序。
  - 题目 `id` 用 kebab-case、全站唯一，前缀见 Design decision 2。题目 `type` ∈ 概念 / 对比 / 计算 / 开放 / 手撕。答案是 Markdown + KaTeX。正文和答案都**不用表格**，用列表。
  - 「对比」题题干以「对照本页「图示」一节，」开头；答案里有一条「**在图上看。**」对着图或表说。
  - 论文的 `year` 用 arXiv 编号的年份，没有 arXiv 号的用 `url`（DOI 的写成 `https://doi.org/…`，先例是 2026-12 以前已有页面里的 DOI 条目）和发表的年份（博客、代码和文档写读到的那一版的 tag 或日期）。`papers` 按年份排，同一年里 arXiv 条目按 id 排在前面。页面里按 id 引用的论文都进 `papers`，没引用的不进。
  - **2026 年 6 月以后的论文：** 见 Design decision 6。本计划里的内容已经按这个要求写好，照抄即可，不要自行增补数字。
  - keyPoint 写单篇论文的结论时带上 arXiv 号。
  - 全大写缩写（至少两个大写字母）必须已经登记在 `src/data/glossary.ts`，否则构建失败。代码、公式、反引号、链接地址、MDX 组件的属性、论文标题里的不算；头部的 `title`、`summary`、`keyPoints`、`stats` 的 `label` 和题目都要算。连字符连着的名字也会被拦下。罗马数字单独写也会被拦下。`title`、`summary` 里的名字不加反引号（全站的写法），这两处不出现没登记的全大写名字。
  - **写作口径：** 见 Design decision 7。第一次出现的术语写全称；名字放反引号。
  - 措辞（4a 终审）：完整检查里的 `command grep` 查的那几种说法都不要写（同一行里「少」或「省」或「慢」后面紧跟数和「倍」，「至少」「缩小」「乘以」「单作者」都算）；倍数写「是它的 x 倍」；乘法写「乘上 x」；「最多」表示 up to；引用别的页面写「「〈页面标题〉」那一页」，引用本页写「本页「〈节名〉」一节」；不写题目 id；不写「下一题」；正文里的数学符号放进 `$…$`，代码标识符放进反引号；一句话里最多一个全角冒号（页面标题里的冒号也算：一句只引一个带冒号的标题，引用它的那一句里不能再有别的全角冒号；`python3 .superpowers/sdd/10c-logs/colons.py <文件>` 检查）；不写给写作者看的话（规划、作者、计划这类词）；颜色的说法两种主题都成立（写主色、警示色、灰色、正文色，不写深浅）；百分数和百分点分清。
  - 公式宽度：1280 宽下不能有被截断的公式；不要用 `\qquad` 把两个式子连成一行，放不下的拆成两个 `$$` 或用 `aligned`；新页面在 390 上不能有滚动的公式，答案里的显示公式要短。
  - 代码块宽度：答案里的代码块和 AnnotatedCode 在 1280 上不能横向滚动（`pre-scroll.mjs` 报 0），注释写短、不要对齐注释，长的一行拆成两行（一行超过约 90 个字符时 AnnotatedCode 在 1280 下就会滚动，`scripts/acwide.mjs` 列出是哪一行）。
  - 速览里的行内代码不会折行（`global.css` 的 `overflow-wrap: anywhere` 只管 `.prose` 和 `.answer`）：keyPoints 里一段不带空格的代码不要超过约 25 个字符，否则 390 下页面会横向溢出（15a 规划时 activation-recompute 的 `torch.utils.checkpoint.checkpoint(fn,` 把页面撑宽了 23px；`measure.mjs` 的 390 一行报 `pageOverflow`）。
  - 本计划没有新的维度表（Compare）；改到的页面里 activation-fp8-fp4、tensor-parallel 和 zero-fsdp 各有一张，本计划不改，1280 下余量照旧（实测 activation-fp8-fp4 `cw` 760px、`nat` 671px，余量 89px；tensor-parallel 余量 51px；zero-fsdp 余量 117px），390 下表在自己的框里横向滚动、页面不滚动。
  - MDX 里组件属性不能出现 `>`。正文里 `$…$` 以外不要写 `{`、`}`。`Callout` 的 `type` 只有 `warn`、`ask`、`ok`。
  - 删掉一段时，计划写明它前面的空行删不删（「原文」里带上要删的空行，或写明不带）。
- **代码：**
  - 手撕代码用 `# @step:n 说明`（单独一行，说明里不写全角冒号）、`# @hl:key`、`# @region:main` / `# @endregion` 标记；⚠️ 和 💡 的注释各占一行，放在它解释的那一行代码正上方，守卫放在注释上面。
  - 一个页面里的 `data-hl` key 不重复（见「联动 key」）。
  - 解法只用标准库（`math`、`numbers`、`decimal`、`fractions`、`io`，守卫判断数和打印数时用）、NumPy（fp8-training）和 CPU 上的 `torch`（fault-tolerance 的 `save_state`、`load_state`）；parallelism-planning 的解法只用标准库，fp8-training 的解法不 import `torch`。测试另用 `torch` 核对（见上面的「没有进程组」），fp8-training、parallelism-planning 的测试按文件路径读以前的解法来对照（见 Architecture），解法本身不导入它们。
  - 每个守卫两侧都钉：拒绝的一侧钉报错的整句（`match` 写全），接受的一侧钉边界上的值能过；有 TypeScript 孪生的，两边报同样的话（逐字一样）。每个守卫的每一个分支都有测试走到（删掉任何一个分支，两个 Python 上都至少失败 1 个）。
- **图：**
  - 颜色只用 `src/styles/tokens.css` 的变量。文字只用 `--text`、`--text-2`、`--accent`、`--warn-text`。条形上不写字。`tests/unit/contrast.test.ts` 不用改。图的填色和线色不用 `--warn`（它和点亮时的 `--link-hl` 是同一个颜色）。
  - CSS 只追加到 `src/styles/viz.css` 末尾，不改已有规则。类名前缀见 Design decision 2。
  - 透明的接指针形状写成 `.viz-svg .xx__hit, .viz-svg [data-hl-on] .xx__hit { … }`（D166，14c 审核：两半都要，点亮时也保持透明、没有描边），`pointer-events: all` 的透明形状加 `stroke-width: 0`（D298：不然描边的那一圈也接指针）；E2E 在两种主题下查 `stroke` 是 `none`、`stroke-width` 是 `0px`。接指针的范围就是它看得见的那一块（D297）：每一格、每一段的透明形状和它自己一样大，形状本身接指针（`pointer-events: fill`）的不再垫透明形状；窄到指不准的元素在图例里有一块不窄于 8 的色块可以指。点亮时要赢的规则也加 `.viz-svg` 前缀。看起来能点、其实没有响应的元素设 `pointer-events: none`。点亮时的描边或填充在两种主题下都和不点亮时不一样（D188）。
  - 带 `data-hl` 的 `g` 不要嵌套。SVG 里的文字宽度要实测（`svgfit.mjs`、spec 里的 `expectFiguresFit`）。
  - React 组件里一段文字有变量时用一个模板字符串写成一个文字节点（单元测试查没有注释节点）。
  - 单元测试钉「哪一个是哪一个」（Design decision 8 的第一条）：每条线、每一段、每个刻度、每条虚线、每个圆圈、每个图例对、每个读数的 key 和每个滑块的参数（组件导出的 `XX_PARAMS`）；图下的说明里关于形状的每一句在所有设定上用 lib 核对。读别的库的常数的，用 `vi.doMock` 证明真的在读。
  - E2E 只用 `toHaveText` / `toContainText` / 计数 / 属性 / 计算样式断言，不比较 HTML。手机上用 `tap`。Explorable 用 `hydrate()` 等水合以后再操作。点亮时的样式用真的指针（`hover`，手机上 `tap`）点亮以后查，两种主题各查一遍（Design decision 8）。
  - 测试要能区分方案：每个任务的「确认测试抓得住典型的错误」一步写了换一种实现时应该失败的测试。brief 点名的几种都在：
    - FP8 训练（NumPy，测试另用 CPU 上的 `torch`）：scale 写成 $448/\mathrm{amax}$，或该用 `E4M3` 的地方用了 `E5M2` 的 57344；1×128 沿 token 那一维切，128×128 在边上对不齐（块数向下取）；不截到 448 就转（2.12.0 上是 NaN）；微缩放的 scale 不向上取到 2 的幂；delayed scaling 用了这一步的 amax，或窗口差一步；矩阵乘反量化时只乘一边的 scale；固定的离群数据上四种粒度的误差次序反了；原地改输入。页面不模拟 Tensor Core 段内约 14 位的累加（本页的模型），「每 128 个提升一次」按本页的模型改成：解法沿内维每 128 个一段乘上两边的 scale、转成 FP32 再加进累加器，每段不转 FP32 或转成 FP16 时测试失败。
    - 并行策略（纯 Python）：ZeRO 各级的显存除错了数（$N_{\text{DP}}$ 和 $N_{\text{DP}}tp$ 弄混）；开序列并行时激活不除以 $t$，或每一级都除以 $p$ 而不是第一级存 $(L/p)\min(m, p)$ 层；交错时的 bubble 丢了 $v$；$B = N_{\text{DP}}\,b\,m$ 不成立；MFU 漏了 attention 那一项，或把 HFU 的 4/3 用到 MFU 上；不可行的配置（$t$ 不整除头数、$p$ 不整除层数、$tpN_{\text{DP}}$ 不等于卡数、$N_{\text{DP}}b$ 不整除全局 batch）被接受；和 zero-fsdp 的 112 / 38.5 / 26.25 / 14 GB、params-flops 的 39.1% 对不上。
    - 容错（纯 Python 加 CPU 上的 `torch`）：$\tau^* = \sqrt{2\delta M}$ 丢了 2，或 $\delta$、$M$ 对调；损失漏了重启的 $R/M$；$N$ 张卡的 MTBF 没除以 $N$；checkpoint 少存 RNG 的状态、数据位置、优化器或调度器还说能逐位接上；异步保存当成没有代价（不查 $\tau \ge w$）；精确的最低点和它的方程、暴力网格对不上。
    - 图：每一条曲线、每一根条、每一段、每一个标记的对调，图例对、读数的 key、读数行的对调和滑块名字的改动；某一个设定上 `aria-label` 或 `data-*` 没跟着变；点亮的描边和填色一样；点亮的接指针形状没有 `[data-hl-on]` 的一半；接指针的范围比元素大，或透明的接指针形状没有 `stroke-width: 0`；少一个 `\u00a0`。
  - 每张图和表都要在 1280×800 和 390×844 下、亮色和暗色主题下各看一遍（各任务「人工看一遍」那一步）。
- **修改已有文件：** 每处修改都写成「原文 / 改成」两个代码块。原文在文件里恰好出现一次，可能只是一行里的一段；代码块末尾的换行只是排版，不算在原文里。用编辑工具做精确替换，不要凭印象重写整段。「末尾追加（前面空一行）」是在文件末尾先加一个空行，再加代码块的内容和一个换行。本计划开始以前就有的原文对不上时，按「依赖已有页面的原文」一节处理。
- **网址：** 线上地址是 `/llm-knowledge/<module>/<id>/`，本地 preview 的 base 是 `/`。E2E 里写相对路径（`distributed/collectives-ddp/`）。
- **分支与提交：** 在 `plan-15c-distributed` 分支上工作（控制方从 `main` 建），每个任务一个提交，提交信息逐字使用任务里给的。`git add` 只加任务里列出的文件（不要 `git add -A`）。git 的用户名和 noreply 邮箱已经配好，不要改 git config。不要 push、不要合并，由控制方合并和部署。
- **评审快照：** 评审要拷一份树时，`node_modules` 用 `cp -cR` 克隆，不要软链，并删掉 `node_modules/.astro`；同时跑的两个评审用不同端口。

---

## File Structure

| 文件 | 职责 | 任务 |
|---|---|---|
| `src/lib/fp8-scaling.ts`、`src/components/viz/Fp8ScaleExplorer.tsx`、`tests/unit/fp8-scaling.test.tsx`（新） | 合成的 256 × 256 矩阵按四种粒度量化到 `E4M3` 再还原，六档倍数上的误差、变成 0 的个数、scale 的个数和位数，读数和几何，fp8-training 的 Explorable（只读 `low-bit.ts` 的 `e4m3`、`E4M3_MAX` 和 `mulberry32.ts`） | 1 |
| `src/styles/viz.css`（末尾追加） | `f8x__`、`ppx__`、`ckx__` 各一节 | 1、3、5 |
| `solutions/distributed/fp8_training.py` + `test_fp8_training.py`（新） | `E4M3` 的格点舍入、四种粒度的块形状和 scale、微缩放的 scale、逐块量化和反量化、块缩放的 FP8 矩阵乘、delayed scaling 和当步缩放，图的孪生（NumPy，必做；测试对 `torch` 2.12.0、2.15.0 的 `float8_e4m3fn`、`activation_fp8_fp4.py` 的 `fake_quant_fp8` 和 `mulberry32.py`） | 2 |
| `src/content/topics/distributed/fp8-training.mdx`、`tests/e2e/fp8-training.spec.ts`（新） | 知识点内容和 E2E；模块的第八页 | 2（Task 4 改 `related` 和 spec 的 `related`、首页卡片） |
| `src/data/glossary.ts` | 新登记 `MXFP8`（Task 2）、`MTBF` 和 `ETTR`（Task 6） | 2、6 |
| activation-fp8-fp4、train-inference-mismatch、optimizer-memory、expert-parallel 的 MDX，activation-fp8-fp4、optimizer-memory、expert-parallel 的 spec | 指向 fp8-training 的一句和 `related`；expert-parallel 的 spec 不再钉首页卡片 | 2 |
| collectives-ddp 的 MDX 和 spec | Task 2：「记号」（$\gamma$、$X$）；Task 4：「记号」、`related`；Task 6：「记号」（$M$、$M_1$、$R$）、`related`，spec 的 `related` | 2、4、6 |
| tensor-parallel、zero-fsdp、context-parallel 的 MDX 和 spec | Task 2：「记号」；Task 4：「记号」、`related`（zero-fsdp 还有指向 parallelism-planning 的一句），spec 的 `related` 和「记号」 | 2、4 |
| pipeline-parallel 的 MDX 和 spec | Task 2：「记号」；Task 4：指向 parallelism-planning 的一句、「记号」、`related`；Task 6：「记号」 | 2、4、6 |
| `src/lib/parallel-plan.ts`、`src/components/viz/ParallelPlanExplorer.tsx`、`tests/unit/parallel-plan.test.tsx`（新） | 64 张卡上 70B 示意模型的 5 种配置 × 4 级 ZeRO × 3 种重算：每张卡的显存、一步的时间份额和三种通信，读数和几何，parallelism-planning 的 Explorable（只读 `zero.ts` 的 `BYTES_PER_PARAM`、`isSharded`） | 3 |
| `solutions/distributed/parallel_plan.py` + `test_parallel_plan.py`（新） | 配置的可行性、模型状态和激活的显存、第一级存的层数、bubble、重算的倍数、MFU、通信、放得下的配置，图的孪生（纯 Python，必做；测试对 `activation_recompute.py`、`pipeline_schedules.py`、`tensor_parallel.py`、`params_flops.py` 和 zero-fsdp 的数） | 4 |
| `src/content/topics/distributed/parallelism-planning.mdx`、`tests/e2e/parallelism-planning.spec.ts`（新） | 知识点内容和 E2E；模块的第九页 | 4（Task 6 改 `related` 和 spec 的 `related`、首页卡片） |
| activation-recompute 的 MDX 和 spec，batch-size-noise-scale 的 MDX | activation-recompute：指向 parallelism-planning 的一句、「记号」、`related`；batch-size-noise-scale：「记号」 | 4 |
| fp8-training 的 MDX 和 spec（Task 4） | `related` 加上 parallelism-planning，spec 不再钉首页卡片 | 4 |
| `src/lib/ckpt-interval.ts`、`src/components/viz/CkptIntervalExplorer.tsx`、`tests/unit/ckpt-interval.test.tsx`（新） | 180 种设定下三种保存方式的损失曲线、最低点、Young 的 $\tau^*$ 和一阶估，读数和几何，fault-tolerance 的 Explorable | 5 |
| `solutions/distributed/fault_tolerance.py` + `test_fault_tolerance.py`（新） | 任务的 MTBF、Young 的间隔、一阶估、精确的损失和最低点、能逐位接上的 checkpoint（CPU 上的 `torch`，存进 `io.BytesIO`），图的孪生（必做；测试对指数分布的蒙特卡洛、`torch` 2.12.0、2.15.0 的 `torch.distributed.checkpoint`、`torchrun`、`fork_rng`，不建进程组） | 6 |
| `src/content/topics/distributed/fault-tolerance.mdx`、`tests/e2e/fault-tolerance.spec.ts`（新） | 知识点内容和 E2E；模块的第十页 | 6 |
| training-stability、rl-frameworks 的 MDX 和 spec，parallelism-planning 的 MDX 和 spec（Task 6） | 指向 fault-tolerance 的一句和 `related`；parallelism-planning 的 `related`，spec 不再钉首页卡片 | 6 |
| `README.md` | 图组件清单（Task 1、3、5，Task 6 补一句代码行的联动）、联动 key（Task 2、4、6）、手撕代码清单（Task 2、4、6） | 1–6 |

## Tasks

### Task 1: fp8-training 的 Explorable（`Fp8ScaleExplorer`）

**推荐模型：** standard（三个新文件照抄；CSS 末尾追加；README 一处按原文插入）

**Files:**
- Create: `src/lib/fp8-scaling.ts`、`src/components/viz/Fp8ScaleExplorer.tsx`、`tests/unit/fp8-scaling.test.tsx`
- Modify: `src/styles/viz.css`（末尾、15b 的 `eax__` 一节后面追加 `f8x__` 一节）、`README.md`（图组件清单，`AbsPosExplorer` 那一条的前面）

**Interfaces:**
- Consumes：`Explorable`（只收滑块；一个滑块按档的序号，取值用 `format` 显示成那一档的倍数）、`Board`、全站的联动高亮（`data-hl` 和点亮时的 `[data-hl-on]`，和 15b 的 `PipelineExplorer` 一样的用法）；`src/lib/low-bit.ts` 的 `e4m3`、`E4M3_MAX`（就近舍入、恰在中间取偶数、超过 448 截到 448）和 `src/lib/mulberry32.ts` 的 `mulberry32`，都只读（单元测试用 `vi.doMock` 换掉它们，图跟着变）。
- Produces：
  - `src/lib/fp8-scaling.ts`：设定 `F8Gran`（`'tensor' | 'tile' | 'block' | 'mx'`）、`F8_GRANS`（这个顺序）、`F8_NAMES`（`逐张量`、`1×128`、`128×128`、`微缩放 1×32`）、`F8_T`、`F8_C`（256、256）、`F8_SEED`（1）、`F8_OUT`（20，离群通道，从 0 数）、`F8_FS`（`[1, 10, 100, 1000, 10000, 100000]`）、`F8_INIT`（3：1,000 倍）、`F8_SHAPE`（`tile` `[1, 128]`、`block` `[128, 128]`、`mx` `[1, 32]`）、`F8_SCALE_BITS`（32、32、32、8）；`f8Scale(amax)`（$\mathrm{amax}/448$，全是 0 时 1）、`f8MxScale(amax)`（$\mathrm{amax}/448$ 向上取到 2 的幂，限在 $2^{-127}$ 到 $2^{127}$，全是 0 时 $2^{-127}$）、`f8Block(g, rows, cols)`、`f8Quant(x, rows, cols, g)`（按行展开的矩阵逐块量化再反量化，返回 `{ xh, scales }`，块按行、行内按列排，边上不够一块时块小一些）、`f8Base()`（没乘倍数的 X，存起来）、`f8Matrix(fi)`、`F8Stat`、`F8Stats`、`f8Stats(fi)`（`n`、`amax`、`gamma` 和每种粒度的 `err`、`zero`、`scales`，存起来）、`f8Pct(r)`（三位有效数字的百分数，只收 $[10^{-8}, 1]$）、`f8P3(x)`（三位有效数字，只收 $[10^{-6}, 999.5)$）、`f8Int(n)`（每三位一个逗号）、`f8Frac(num, den)`（约分后的分数）、`F8Row`、`F8Readouts` 和 `f8Readouts(fi)`（`f`、`n`、`gamma` 和每种粒度的 `err`、`zero`、`share`、`scales`、`bits`）、几何 `F8X`（`W` 400、`H` 200、`TITLE_Y` 14、`Y0` 26、`Y1` 146、`X0` 40、`GW` 59、`BAR_W` 10、`BAR_GAP` 2、`TICK_Y` 158、`NAME_Y` 172、`LEGEND_Y` 192、`CHIP_W` 10、`CHIP_H` 8）、`f8xBarX(i, j)`、`f8xLeft(i)`、`f8xMid(i)`、`f8xY(r)`（只收 $[0.01, 1]$）。越界都抛错，错误信息是英文（`the granularity is tensor, tile, block or mx, got …`、`the setting is an integer from 0 to 5, got …`、`amax must be a finite number >= 0, got …`、`the shape must be positive integers, got … × …`、`x must have rows × cols = … values, got …`、`a ratio in [1e-8, 1], got …` 这一类），Task 2 的 Python 孪生照抄。
  - `src/components/viz/Fp8ScaleExplorer.tsx`：命名导出 `Fp8ScalePlot({ fi })`、`F8_PARAMS`（一个滑块：key `f`，名字「离群通道的倍数」），默认导出 `Fp8ScaleExplorer`（页面里用 `client:visible`），Explorable 的 `label` 是「FP8 的四种缩放粒度：拖动离群通道的倍数，看离群通道以外的值误差多大、有多少变成 0」。
  - 联动 key：`tensor`、`tile`、`block`、`mx`，各是那种粒度的六根条、图例里它的色块和一行读数；最后一行读数（参与平均的个数和逐张量的 $\gamma$）和图例的名字没有 key。Task 2 的解法给四个 key 各挂一行代码。
  - 类名（Task 2 的 E2E 用）：`f8x`（`data-f` 是那一档的倍数）、`f8x__title`、`f8x__cur`（当前那一档的灰底）、`f8x__axis`、`f8x__grid`、`f8x__tick`（当前那一档的刻度再加 `f8x__tick--cur`）、`f8x__set`（`--tensor`、`--tile`、`--block`、`--mx`）、`f8x__bar`（同上四个）、`f8x__chip`、`f8x__key`、`f8x__name`、`f8x__pair`（`--tensor` 等四个）、`f8x__read`、`f8x__row-read`、`f8x__note`，读数的 `b[data-v]`（`tensor`、`tile`、`block`、`mx`，各加 `-zero`、`-share`，和 `n`、`gamma`）。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/fp8-scaling.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it, vi } from 'vitest';
import Fp8ScaleExplorer, { F8_PARAMS, Fp8ScalePlot } from '../../src/components/viz/Fp8ScaleExplorer';
import {
  F8_C,
  F8_FS,
  F8_GRANS,
  F8_INIT,
  F8_NAMES,
  F8_OUT,
  F8_SCALE_BITS,
  F8_SEED,
  F8_SHAPE,
  F8_T,
  F8X,
  f8Base,
  f8Block,
  f8Frac,
  f8Int,
  f8Matrix,
  f8MxScale,
  f8P3,
  f8Pct,
  f8Quant,
  f8Readouts,
  f8Scale,
  f8Stats,
  f8xBarX,
  f8xLeft,
  f8xMid,
  f8xY,
  type F8Gran,
} from '../../src/lib/fp8-scaling';
import { e4m3 } from '../../src/lib/low-bit';
import { mulberry32 } from '../../src/lib/mulberry32';

const render = (fi: number) => renderToStaticMarkup(<Fp8ScalePlot fi={fi} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
// 每档一行：倍数、参与平均的个数、X 的 amax（原样）、逐张量的 γ，后面每种粒度一段（tensor、tile、block、mx），依次是误差（原样）、误差、变成 0 的个数、比例、scale 的个数、每个值摊的 scale 位数。
// solutions/distributed/fp8_training.py 的 figure_* 按同样的次序算，test_fp8_training.py 读这张表逐个核对
const TABLE = `1 65,280 1.8573854572605342 0.00415 | 0.02260584931904644 2.26% 1 0.00153% 1 1/2048 | 0.022428603629312975 2.24% 1 0.00153% 512 1/4 | 0.02261436098963389 2.26% 1 0.00153% 4 1/512 | 0.022509398648421736 2.25% 1 0.00153% 2,048 1/4
10 65,280 16.304401480592787 0.0364 | 0.02263508545783686 2.26% 3 0.00460% 1 1/2048 | 0.022482223613668893 2.25% 1 0.00153% 512 1/4 | 0.02262200391262784 2.26% 2 0.00306% 4 1/512 | 0.022514750331075983 2.25% 1 0.00153% 2,048 1/4
100 65,280 163.04401480592787 0.364 | 0.023474625615242068 2.35% 28 0.0429% 1 1/2048 | 0.02273376072161983 2.27% 9 0.0138% 512 1/4 | 0.023059681304375263 2.31% 16 0.0245% 4 1/512 | 0.022579529828602007 2.26% 4 0.00613% 2,048 1/4
1,000 65,280 1630.4401480592787 3.64 | 0.03272458642773235 3.27% 325 0.498% 1 1/2048 | 0.02396993317301743 2.40% 51 0.0781% 512 1/4 | 0.02746066342948389 2.75% 162 0.248% 4 1/512 | 0.022982230357566306 2.30% 16 0.0245% 2,048 1/4
10,000 65,280 16304.401480592787 36.4 | 0.1194917257003218 11.9% 3,171 4.86% 1 1/2048 | 0.03648736570690251 3.65% 449 0.688% 512 1/4 | 0.0705048851065875 7.05% 1,553 2.38% 4 1/512 | 0.027215593815131677 2.72% 144 0.221% 2,048 1/4
100,000 65,280 163044.01480592787 364 | 0.6247221729745609 62.5% 29,280 44.9% 1 1/2048 | 0.13187075863587253 13.2% 4,316 6.61% 512 1/4 | 0.32008662067609833 32.0% 14,460 22.2% 4 1/512 | 0.056970344940794955 5.70% 1,462 2.24% 2,048 1/4`.split('\n');
const ROWS = TABLE.map((t) => {
  const [head, ...parts] = t.split(' | ');
  const [f, n, amax, gamma] = head.split(' ');
  return { f, n, amax, gamma, by: Object.fromEntries(F8_GRANS.map((g, j) => [g, parts[j].split(' ')])) as Record<F8Gran, string[]> };
});
const line = (fi: number) => {
  const s = f8Stats(fi);
  const r = f8Readouts(fi);
  return `${r.f} ${r.n} ${s.amax} ${r.gamma} | ${F8_GRANS.map((g) => `${s.by[g].err} ${r.by[g].err} ${r.by[g].zero} ${r.by[g].share} ${r.by[g].scales} ${r.by[g].bits}`).join(' | ')}`;
};
const SETTINGS = F8_FS.map((_, i) => i);
/** 测试里自己写的一遍：逐块求 amax、γ，再逐个量化；只看离群通道以外、不是 0 的值 */
function direct(fi: number, br: number, bc: number, mx: boolean) {
  const x = f8Matrix(fi);
  const xh = new Array<number>(x.length);
  for (let i0 = 0; i0 < F8_T; i0 += br)
    for (let j0 = 0; j0 < F8_C; j0 += bc) {
      const idx: number[] = [];
      for (let i = i0; i < i0 + br; i++) for (let j = j0; j < j0 + bc; j++) idx.push(i * F8_C + j);
      const amax = Math.max(...idx.map((k) => Math.abs(x[k])));
      const g = mx ? 2 ** Math.ceil(Math.log2(amax / 448)) : amax / 448;
      for (const k of idx) xh[k] = e4m3(x[k] / g) * g;
    }
  let sum = 0;
  let zero = 0;
  let n = 0;
  for (let k = 0; k < x.length; k++) {
    if (k % F8_C === 20 || x[k] === 0) continue;
    n += 1;
    sum += Math.abs(xh[k] - x[k]) / Math.abs(x[k]);
    if (xh[k] === 0) zero += 1;
  }
  return { err: sum / n, zero, n };
}

describe('the data: X is 256 × 256 from mulberry32 seed 1, the 20th channel times the slider’s factor', () => {
  it('the constants and the slider’s start: 1,000 times', () => {
    expect([F8_T, F8_C, F8_SEED, F8_OUT, F8_INIT]).toEqual([256, 256, 1, 20, 3]);
    expect(F8_FS).toEqual([1, 10, 100, 1000, 10000, 100000]);
    expect(F8_GRANS).toEqual(['tensor', 'tile', 'block', 'mx']);
    expect(F8_NAMES).toEqual({ tensor: '逐张量', tile: '1×128', block: '128×128', mx: '微缩放 1×32' });
    expect(F8_SHAPE).toEqual({ tile: [1, 128], block: [128, 128], mx: [1, 32] });
    expect(F8_SCALE_BITS).toEqual({ tensor: 32, tile: 32, block: 32, mx: 8 });
  });

  it('each value is four uniforms from mulberry32(1) summed, minus 2, row by row', () => {
    const b = f8Base();
    expect(b.length).toBe(65536);
    const r = mulberry32(1);
    const want = Array.from({ length: 65536 }, () => r() + r() + r() + r() - 2);
    expect(b).toEqual(want);
    expect(b.slice(0, 4)).toEqual([0.13830766920000315, 0.5830634029116482, 0.36467934236861765, -1.0553046201821417]);
    // 第 0 行、第 1 行的第 20 个通道；第 20 个通道最大的在第 99 行，整个矩阵最大的是第 55025 个（第 214 行第 241 列）
    expect([b[20], b[256 + 20]]).toEqual([-0.22572755021974444, 0.7209105144720525]);
    expect(Math.max(...Array.from({ length: 256 }, (_, i) => Math.abs(b[i * 256 + 20])))).toBe(Math.abs(b[99 * 256 + 20]));
    expect(Math.abs(b[99 * 256 + 20])).toBe(1.6304401480592787);
    expect(Math.max(...b.map(Math.abs))).toBe(Math.abs(b[55025]));
    expect(Math.abs(b[55025])).toBe(1.8573854572605342);
    // 没有恰好是 0 的值：65,280 个都参与平均
    expect(b.some((v) => v === 0)).toBe(false);
    // 算一次存起来：再取还是同一个数组
    expect(f8Base()).toBe(b);
  });

  it('f8Matrix multiplies only the 20th channel, and refuses settings outside 0 to 5', () => {
    const b = f8Base();
    for (const fi of SETTINGS) {
      const x = f8Matrix(fi);
      expect(x.length).toBe(65536);
      for (let k = 0; k < x.length; k++) if (x[k] !== (k % 256 === 20 ? b[k] * F8_FS[fi] : b[k])) throw new Error(`${fi} ${k}`);
    }
    expect(Math.abs(f8Matrix(3)[99 * 256 + 20])).toBe(1630.4401480592787);
    expect(f8Matrix(5).length).toBe(65536);
    for (const bad of [-1, 6, 0.5, Number.NaN]) expect(() => f8Matrix(bad)).toThrow(`the setting is an integer from 0 to 5, got ${bad}`);
  });

  it('reads e4m3 and E4M3_MAX from low-bit.ts and mulberry32 from mulberry32.ts', async () => {
    vi.resetModules();
    vi.doMock('../../src/lib/low-bit', () => ({ E4M3_MAX: 100, e4m3: (v: number) => Math.trunc(v) }));
    const lb = await import('../../src/lib/fp8-scaling');
    // γ = amax/100；3.5/2 截成 1，乘回 2
    expect(lb.f8Scale(200)).toBe(2);
    expect(lb.f8Quant([3.5, -200], 1, 2, 'tensor')).toEqual({ xh: [2, -200], scales: [2] });
    vi.doUnmock('../../src/lib/low-bit');
    vi.resetModules();
    vi.doMock('../../src/lib/mulberry32', () => ({ mulberry32: () => () => 0.75 }));
    const mb = await import('../../src/lib/fp8-scaling');
    expect(mb.f8Base().slice(0, 3)).toEqual([1, 1, 1]);
    expect(mb.f8Matrix(2)[20]).toBe(100);
    vi.doUnmock('../../src/lib/mulberry32');
    vi.resetModules();
  });
});

describe('scales: amax/448 in FP32, the micro-scaling one rounded up to a power of two', () => {
  it('f8Scale: amax/448, 1 for an all-zero block, and its guard', () => {
    expect([f8Scale(448), f8Scale(896), f8Scale(1), f8Scale(0)]).toEqual([1, 2, 1 / 448, 1]);
    expect(f8Scale(Number.MAX_VALUE)).toBe(Number.MAX_VALUE / 448);
    for (const bad of [-1e-300, Number.NaN, Number.POSITIVE_INFINITY]) expect(() => f8Scale(bad)).toThrow(`amax must be a finite number >= 0, got ${bad}`);
  });

  it('f8MxScale: the smallest power of two not below amax/448, between 2^-127 and 2^127 (2506.08027 v2 appendix A.1)', () => {
    const u = 2 ** -52;
    expect([f8MxScale(448), f8MxScale(448 * (1 + u)), f8MxScale(448 * (1 - u / 2)), f8MxScale(3 * 448), f8MxScale(1)]).toEqual([1, 2, 1, 4, 2 ** -8]);
    // 这时 Math.log2 估出来的是整数 100，要往上改一个
    expect(f8MxScale(448 * 2 ** 100 * (1 + u))).toBe(2 ** 101);
    // 下限：2^−127 本身，比它小的也取 2^−127；全是 0 也是 2^−127
    expect([f8MxScale(448 * 2 ** -127), f8MxScale(448 * 2 ** -128), f8MxScale(0), f8MxScale(448 * 2 ** -127 * (1 + u))]).toEqual([2 ** -127, 2 ** -127, 2 ** -127, 2 ** -126]);
    // 上限：2^127 本身，比它大的也取 2^127
    expect([f8MxScale(448 * 2 ** 127), f8MxScale(448 * 2 ** 127 * (1 + u)), f8MxScale(Number.MAX_VALUE), f8MxScale(448 * 2 ** 126 * (1 + u))]).toEqual([2 ** 127, 2 ** 127, 2 ** 127, 2 ** 127]);
    expect(f8MxScale(448 * 2 ** 126)).toBe(2 ** 126);
    for (const bad of [-1e-300, Number.NaN, Number.POSITIVE_INFINITY]) expect(() => f8MxScale(bad)).toThrow(`amax must be a finite number >= 0, got ${bad}`);
  });

  it('f8MxScale corrects a Math.log2 that is one too high or one too low', () => {
    // 估出来的比该取的指数多 1 或少 1（这里的 log2 用 log10 换算，减 1e-9 再向上取整，对 8、5、2^−20 给出 3、3、−20）
    const ceil2 = (v: number) => Math.ceil(Math.log10(v) / Math.log10(2) - 1e-9);
    expect([ceil2(8), ceil2(5), ceil2(2 ** -20)]).toEqual([3, 3, -20]);
    const spy = vi.spyOn(Math, 'log2');
    for (const [amax, want] of [
      [448 * 8, 8],
      [448 * 5, 8],
      [448 * 2 ** -20, 2 ** -20],
    ] as const) {
      spy.mockImplementation((v: number) => ceil2(v) + 1);
      expect(f8MxScale(amax), `${amax} high`).toBe(want);
      spy.mockImplementation((v: number) => ceil2(v) - 1);
      expect(f8MxScale(amax), `${amax} low`).toBe(want);
    }
    spy.mockRestore();
  });
});

describe('blocks: whole tensor, 1×128, 128×128 and 1×32, smaller at the edges', () => {
  it('f8Block and its guards', () => {
    expect(f8Block('tensor', 5, 300)).toEqual([5, 300]);
    expect(f8Block('tile', 1, 1)).toEqual([1, 128]);
    expect(f8Block('block', 256, 256)).toEqual([128, 128]);
    expect(f8Block('mx', 2, 64)).toEqual([1, 32]);
    expect(() => f8Block('row' as F8Gran, 1, 1)).toThrow('the granularity is tensor, tile, block or mx, got row');
    for (const [r, c] of [
      [0, 1],
      [1, 0],
      [1.5, 1],
      [1, 1.5],
      [1, Number.NaN],
    ])
      expect(() => f8Block('tile', r, c)).toThrow(`the shape must be positive integers, got ${r} × ${c}`);
  });

  it('f8Quant: one scale a block, blocks in row order, edge blocks smaller, the input unchanged', () => {
    // 2 × 130：1×128 时每行两块（128 个和 2 个）；128×128 时两块（2 行 × 128 列和 2 行 × 2 列）；1×32 时每行五块（最后一块 2 个）；每行最后一个是 896，别的是 ±1、±0.5、±0.25、0
    const V = [-1, -0.5, -0.25, 0, 0.25, 0.5, 1];
    const x = Object.freeze(Array.from({ length: 260 }, (_, k) => (k % 130 === 129 ? 896 : V[k % 7])));
    const t = f8Quant(x, 2, 130, 'tile');
    expect(t.scales).toEqual([1 / 448, 2, 1 / 448, 2]);
    const b = f8Quant(x, 2, 130, 'block');
    expect(b.scales).toEqual([1 / 448, 2]);
    // 1×32：amax 1 的块 1/448 向上取到 2^−8，最后一块（896 和一个小值）是 2
    const m = f8Quant(x, 2, 130, 'mx');
    expect(m.scales).toEqual([2 ** -8, 2 ** -8, 2 ** -8, 2 ** -8, 2, 2 ** -8, 2 ** -8, 2 ** -8, 2 ** -8, 2]);
    const w = f8Quant(x, 2, 130, 'tensor');
    expect(w.scales).toEqual([2]);
    // 这些值除以 scale 都落在网格上（448、224、112、256、128、64、0.5、0.25、0.125），量化得一点不差
    for (const q of [t, b, m, w]) expect(q.xh).toEqual([...x]);
    // 一个不在网格上的值：1/3 在 γ = 1/448 时是 149.33，[128, 256) 里的间隔是 16，舍到 144
    const o = f8Quant([1 / 3, 1], 1, 2, 'tensor');
    expect([o.xh[0] / o.scales[0], o.xh[1]]).toEqual([144, 1]);
    expect(() => f8Quant([1, 2, 3], 2, 2, 'tile')).toThrow('x must have rows × cols = 4 values, got 3');
    expect(() => f8Quant([1, 2, 3, 4, 5], 2, 2, 'tile')).toThrow('x must have rows × cols = 4 values, got 5');
    expect(() => f8Quant([1], 1, 1, 'col' as F8Gran)).toThrow('the granularity is tensor, tile, block or mx, got col');
  });

  it('the statistics against a second loop written here, at every setting and granularity', () => {
    const SH: Record<F8Gran, readonly [number, number]> = { tensor: [256, 256], tile: [1, 128], block: [128, 128], mx: [1, 32] };
    for (const fi of SETTINGS)
      for (const g of F8_GRANS) {
        const d = direct(fi, SH[g][0], SH[g][1], g === 'mx');
        const s = f8Stats(fi);
        expect([s.by[g].err, s.by[g].zero, s.n], `${fi} ${g}`).toEqual([d.err, d.zero, d.n]);
      }
  });
});

describe('the readouts at every setting', () => {
  it('every number of every setting, as the table (the Python twin reads the same table)', () => {
    expect(SETTINGS.map(line)).toEqual(TABLE);
    for (const fi of SETTINGS) {
      const s = f8Stats(fi);
      expect([s.n, s.gamma, s.by.tensor.scales, s.by.tile.scales, s.by.block.scales, s.by.mx.scales]).toEqual([65280, s.amax / 448, 1, 512, 4, 2048]);
      // 算一次存起来
      expect(f8Stats(fi)).toBe(s);
    }
    // 每个值摊的 scale 位数：32/65536、32/128、32/16384、8/32
    expect(F8_GRANS.map((g) => f8Readouts(0).by[g].bits)).toEqual(['1/2048', '1/4', '1/512', '1/4']);
    expect(() => f8Stats(6)).toThrow('the setting is an integer from 0 to 5, got 6');
  });

  it('from 100 times on the order is per-tensor, 128×128, 1×128, micro-scaling, in both the error and the zeros', () => {
    for (const fi of [2, 3, 4, 5]) {
      const s = f8Stats(fi).by;
      expect([s.tensor.err > s.block.err, s.block.err > s.tile.err, s.tile.err > s.mx.err], `${fi}`).toEqual([true, true, true]);
      expect([s.tensor.zero > s.block.zero, s.block.zero > s.tile.zero, s.tile.zero > s.mx.zero], `${fi}`).toEqual([true, true, true]);
    }
    // 1 倍时四种差不多：都在 2.24% 到 2.27% 之间，各有一个值变成 0
    for (const g of F8_GRANS) expect(f8Stats(0).by[g].err > 0.0224 && f8Stats(0).by[g].err < 0.0227 && f8Stats(0).by[g].zero === 1, g).toBe(true);
    // 每一档逐张量都不比别的好，误差随倍数只升不降
    for (const g of F8_GRANS) for (const fi of [1, 2, 3, 4, 5]) expect(f8Stats(fi).by[g].err >= f8Stats(fi - 1).by[g].err, `${g} ${fi}`).toBe(true);
  });

  it('the formatters and their ranges, both edges', () => {
    expect([f8Pct(1e-8), f8Pct(1), f8Pct(0.0245), f8Pct(0.000781)]).toEqual(['0.00000100%', '100%', '2.45%', '0.0781%']);
    for (const bad of [0, 9.99e-9, 1.0000001, Number.NaN]) expect(() => f8Pct(bad)).toThrow(`a ratio in [1e-8, 1], got ${bad}`);
    expect([f8P3(1e-6), f8P3(999.4999), f8P3(3.6393), f8P3(0.0041459)]).toEqual(['0.00000100', '999', '3.64', '0.00415']);
    // 999.5 起 toPrecision(3) 写成 1.00e+3
    expect((999.5).toPrecision(3)).toBe('1.00e+3');
    for (const bad of [0, 9.99e-7, 999.5, 1000, Number.NaN]) expect(() => f8P3(bad)).toThrow(`a number in [1e-6, 999.5), got ${bad}`);
    expect([f8Int(0), f8Int(999), f8Int(1000), f8Int(65280), f8Int(100000), f8Int(2 ** 53 - 1)]).toEqual(['0', '999', '1,000', '65,280', '100,000', '9,007,199,254,740,991']);
    for (const bad of [-1, 1.5, 2 ** 53, Number.NaN]) expect(() => f8Int(bad)).toThrow(`a non-negative safe integer, got ${bad}`);
    expect([f8Frac(32, 65536), f8Frac(8, 32), f8Frac(0, 7), f8Frac(6, 3)]).toEqual(['1/2048', '1/4', '0', '2']);
    expect(() => f8Frac(-1, 2)).toThrow('the numerator is a non-negative integer, got -1');
    expect(() => f8Frac(1.5, 2)).toThrow('the numerator is a non-negative integer, got 1.5');
    expect(() => f8Frac(1, 0)).toThrow('the denominator is a positive integer, got 0');
    expect(() => f8Frac(1, 2.5)).toThrow('the denominator is a positive integer, got 2.5');
  });
});

describe('the picture', () => {
  it('the geometry: six groups of four bars, the log axis from 1% to 100%, and their guards', () => {
    expect(F8X).toEqual({ W: 400, H: 200, TITLE_Y: 14, Y0: 26, Y1: 146, X0: 40, GW: 59, BAR_W: 10, BAR_GAP: 2, TICK_Y: 158, NAME_Y: 172, LEGEND_Y: 192, CHIP_W: 10, CHIP_H: 8 });
    // 一档 59 宽，四根条 10 宽、间隔 2，共 46，两边各空 6.5
    expect(SETTINGS.map((i) => F8_GRANS.map((_, j) => f8xBarX(i, j)).join(' '))).toEqual([
      '46.5 58.5 70.5 82.5',
      '105.5 117.5 129.5 141.5',
      '164.5 176.5 188.5 200.5',
      '223.5 235.5 247.5 259.5',
      '282.5 294.5 306.5 318.5',
      '341.5 353.5 365.5 377.5',
    ]);
    expect(SETTINGS.map(f8xLeft)).toEqual([40, 99, 158, 217, 276, 335]);
    expect(SETTINGS.map(f8xMid)).toEqual([69.5, 128.5, 187.5, 246.5, 305.5, 364.5]);
    expect([f8xY(0.01), f8xY(0.1), f8xY(1), f8xY(0.02), f8xY(0.5)]).toEqual([146, 86, 26, 127.94, 44.06]);
    for (const bad of [0.0099999, 1.0000001, Number.NaN]) expect(() => f8xY(bad)).toThrow(`an error in [0.01, 1], got ${bad}`);
    for (const bad of [-1, 6, 0.5]) {
      expect(() => f8xBarX(bad, 0)).toThrow(`the setting is an integer from 0 to 5, got ${bad}`);
      expect(() => f8xLeft(bad)).toThrow(`the setting is an integer from 0 to 5, got ${bad}`);
    }
    for (const bad of [-1, 4, 0.5]) expect(() => f8xBarX(0, bad)).toThrow(`the granularity index is an integer from 0 to 3, got ${bad}`);
    expect([f8xBarX(5, 3), f8xLeft(5)]).toEqual([377.5, 335]);
  });

  it('the whole board, the aria-label, data-f and every readout row at every setting', () => {
    const chipX = [40, 110, 180, 260];
    const gy = (r: number) => Number((146 - (Math.log10(100 * r) / 2) * 120).toFixed(2));
    for (const fi of SETTINGS) {
      const R = ROWS[fi];
      const groups = F8_GRANS.map((g, j) => {
        const bars = SETTINGS.map((i) => {
          const y = gy(+ROWS[i].by[g][0]);
          return `<rect class="f8x__bar f8x__bar--${g}" x="${40 + 59 * i + 6.5 + 12 * j}" y="${y}" width="10" height="${Number((146 - y).toFixed(2))}"></rect>`;
        }).join('');
        return `<g class="f8x__set f8x__set--${g}" data-hl="${g}">${bars}<rect class="f8x__chip f8x__bar--${g}" x="${chipX[j]}" y="184" width="10" height="8"></rect></g>`;
      }).join('');
      const ticks = ['1', '10', '100', '1,000', '10,000', '100,000']
        .map((t, i) => `<text class="f8x__tick${i === fi ? ' f8x__tick--cur' : ''}" x="${69.5 + 59 * i}" y="158" text-anchor="middle">${t}</text>`)
        .join('');
      const names = ['逐张量', '1×128', '128×128', '微缩放 1×32'].map((t, j) => `<text class="f8x__name f8x__pair--${F8_GRANS[j]}" x="${chipX[j] + 14}" y="192">${t}</text>`).join('');
      const scaleOf = { tensor: 'FP32', tile: 'FP32', block: 'FP32', mx: '8 位，2 的幂' } as const;
      const rows = F8_GRANS.map((g) => {
        const [, err, zero, share, scales, bits] = R.by[g];
        return `<p class="f8x__row-read" data-hl="${g}">${F8_NAMES[g]}：${scales}\u00a0个 scale（${scaleOf[g]}），每个值摊 ${bits}\u00a0bit；平均相对误差 <b data-v="${g}">${err}</b>，变成 0 的 <b data-v="${g}-zero">${zero}</b>\u00a0个，占 <b data-v="${g}-share">${share}</b></p>`;
      }).join('');
      const aria = `离群通道乘上 ${R.f}\u00a0倍时，平均相对误差是逐张量 ${R.by.tensor[1]}、1×128 ${R.by.tile[1]}、128×128 ${R.by.block[1]}、微缩放 1×32 ${R.by.mx[1]}；变成 0 的依次是 ${F8_GRANS.map((g) => R.by[g][2]).join('、')}\u00a0个（共 65,280\u00a0个值）；逐张量的 γ = ${R.gamma}`;
      const want =
        `<div class="f8x" data-f="${F8_FS[fi]}"><div class="viz-board"><svg class="viz-svg" viewBox="0 0 400 200" role="img" aria-label="${aria}">` +
        '<text class="f8x__title" x="4" y="14">离群通道以外的值的平均相对误差（纵轴取对数）</text>' +
        `<rect class="f8x__cur" x="${40 + 59 * fi}" y="26" width="59" height="120"></rect>` +
        '<g><line class="f8x__axis" x1="40" y1="146" x2="394" y2="146"></line><text class="f8x__tick" x="36" y="149" text-anchor="end">1%</text></g>' +
        '<g><line class="f8x__grid" x1="40" y1="86" x2="394" y2="86"></line><text class="f8x__tick" x="36" y="89" text-anchor="end">10%</text></g>' +
        '<g><line class="f8x__grid" x1="40" y1="26" x2="394" y2="26"></line><text class="f8x__tick" x="36" y="29" text-anchor="end">100%</text></g>' +
        `${groups}${ticks}<text class="f8x__tick" x="217" y="172" text-anchor="middle">离群通道乘上的倍数（示意）</text><g class="f8x__key">${names}</g></svg></div>` +
        `<div class="f8x__read">${rows}<p class="f8x__row-read">离群通道以外共 <b data-v="n">65,280</b>\u00a0个值；逐张量的 γ = amax/448 = <b data-v="gamma">${R.gamma}</b>，x/γ 的绝对值不超过 2⁻¹⁰（最小的次正规数 2⁻⁹ 的一半）就变成 0</p></div></div>`;
      expect(render(fi), `${fi}`).toBe(want);
    }
  });

  it('the pointer: bars and chips at least 8 wide and high, none overlapping, all inside the board; the band, ticks and names take none of it', () => {
    for (const fi of SETTINGS) {
      const html = render(fi);
      const drawn = [...html.matchAll(/<rect class="(f8x__(?:bar|chip)[^"]*)" x="([^"]+)" y="([^"]+)" width="([^"]+)" height="([^"]+)">/g)].map((g) => ({ cls: g[1], x: +g[2], y: +g[3], w: +g[4], h: +g[5] }));
      expect(drawn.length).toBe(28);
      for (const a of drawn) expect(a.w >= 8 && a.h >= 8 && a.x >= 0 && a.y >= 0 && a.x + a.w <= 400 && a.y + a.h <= 200, `${fi} ${a.cls} ${a.x}`).toBe(true);
      for (const [i, a] of drawn.entries())
        for (const b of drawn.slice(i + 1)) expect(a.x + a.w <= b.x || b.x + b.w <= a.x || a.y + a.h <= b.y || b.y + b.h <= a.y, `${fi} ${a.x} ${b.x}`).toBe(true);
      // 条都站在 1% 的轴线上；最矮的是 1 倍时的 1×128（2.24%），21.05 高
      for (const a of drawn.filter((d) => d.cls.startsWith('f8x__bar'))) expect(Number((a.y + a.h).toFixed(2))).toBe(146);
      expect(Math.min(...drawn.filter((d) => d.cls.startsWith('f8x__bar')).map((d) => d.h))).toBe(21.05);
      expect(count(html, /data-hl=/g)).toBe(8);
      expect(count(html, /<text /g)).toBe(1 + 3 + 6 + 1 + 4);
      expect(count(html, /f8x__tick--cur/g)).toBe(1);
      expect(html).not.toContain('<!--');
    }
  });

  it('the explorer starts at 1,000 times, with the slider’s label and the note', () => {
    const html = renderToStaticMarkup(<Fp8ScaleExplorer />);
    expect(html).toContain('<figure class="viz-explorable" aria-label="FP8 的四种缩放粒度：拖动离群通道的倍数，看离群通道以外的值误差多大、有多少变成 0">');
    expect(html).toContain(
      '<p class="f8x__note">示意：X 是 256 × 256 的激活（token × 通道），每个值是 mulberry32（种子 1）的四个均匀随机数之和减 2，第 20 个通道（从 0 数）乘上滑块的倍数，再按四种粒度各量化一遍。逐张量是整个 X 一个 scale；1×128 是每个 token 每 128 个通道一个（DeepSeek-V3 2412.19437 v2 §3.3.2 给激活的分组）；128×128 是每 128 个 token × 128 个通道一个（DeepSeek-V3 给权重的分组，这里用在同一个 X 上只为比较）；微缩放 1×32 是每个 token 每 32 个通道一个。前三种的 scale γ = amax/448，位数按 FP32 的 32 位记（图里用 64 位浮点算）；微缩放的 scale 照 2506.08027 v2 附录 A.1 把 amax/448 向上取到 2 的幂，存成 8 位的指数。每个值量化成 γ 乘上 x/γ 就近舍入到 FP8（4 位指数、3 位尾数，最大 448）的值。条高是离群通道以外 65,280 个值的相对误差的平均，变成 0 的算 100%，都按这些设定精确算出；离群通道自己的误差不在图里。当前的倍数那一档垫着灰底。图里只有量化，没有矩阵乘和累加。</p>',
    );
    expect([...html.matchAll(/<span>([^<]*)<\/span>/g)].map((g) => g[1])).toEqual(['离群通道的倍数']);
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((g) => g[1])).toEqual(['1,000']);
    expect(html).toContain('<div class="f8x" data-f="1000">');
    expect(html).not.toContain('<!--');
  });

  it('F8_PARAMS: one slider, with every step’s format', () => {
    expect(F8_PARAMS.some((q) => 'step' in q)).toBe(false);
    expect(F8_PARAMS.map((q) => [q.key, q.label, q.min, q.max, q.initial])).toEqual([['f', '离群通道的倍数', 0, 5, 3]]);
    expect(SETTINGS.map(F8_PARAMS[0].format)).toEqual(['1', '10', '100', '1,000', '10,000', '100,000']);
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/fp8-scaling.test.tsx`
Expected：失败，报找不到 `../../src/components/viz/Fp8ScaleExplorer`（文件还不存在）。

- [ ] **Step 3: 数据、量化、读数和几何**

新建 `src/lib/fp8-scaling.ts`：

```ts
/**
 * fp8-training 的图（示意）：同一个激活矩阵 X 用四种粒度的 scale 转成 FP8（4 位指数、3 位尾数，最大 448）再转回来，离群通道越大，正常的值丢得越多。
 * X 是 256 × 256（token × 通道），每个值是 mulberry32（种子 1）的四个均匀数之和减 2（只用加减，Python 版逐位相同），第 20 个通道（列）乘上滑块的倍数。
 * 四种粒度：逐张量（整个 X 一个 scale）、1×128（每个 token 每 128 个通道一个，DeepSeek-V3 2412.19437 v2 §3.3.2 给激活用的）、
 * 128×128（每 128 个 token × 128 个通道一个，DeepSeek-V3 给权重用的，这里放在同一个 X 上只为比较）、微缩放 1×32（每个 token 每 32 个通道一个）。
 * 前三种的 scale γ = amax/448（FP32）；微缩放的 scale 照 2506.08027 v2 附录 A.1：amax/448 向上取到 2 的幂，存成 8 位的指数，范围 2^−127 到 2^127。
 * 一个值量化成 γ·e4m3(x/γ)；e4m3 读 src/lib/low-bit.ts（就近舍入、恰在中间取偶数、超过 448 截到 448）。
 * 读数只看离群通道以外的 256 × 255 = 65,280 个值（X 里没有恰好是 0 的值）：每个值的相对误差 |x̂ − x|/|x| 的平均（变成 0 的算 100%），以及变成 0 的个数。
 * 平均按行（token）、行内按列的次序一个一个加，solutions/distributed/fp8_training.py 的 figure_* 按同样的次序加，读数逐个相同。
 */
import { E4M3_MAX, e4m3 } from './low-bit';
import { mulberry32 } from './mulberry32';

export type F8Gran = 'tensor' | 'tile' | 'block' | 'mx';
export const F8_GRANS: readonly F8Gran[] = ['tensor', 'tile', 'block', 'mx'];
export const F8_NAMES: Record<F8Gran, string> = { tensor: '逐张量', tile: '1×128', block: '128×128', mx: '微缩放 1×32' };
/** X 的行数（token）、列数（通道）、种子、离群通道（从 0 数） */
export const F8_T = 256;
export const F8_C = 256;
export const F8_SEED = 1;
export const F8_OUT = 20;
/** 滑块的六档：离群通道乘上的倍数 */
export const F8_FS: readonly number[] = [1, 10, 100, 1000, 10000, 100000];
/** 滑块的初值（档的序号）：1,000 倍 */
export const F8_INIT = 3;
/** 每种粒度一块的形状（行 × 列）；逐张量的一块是整个矩阵 */
export const F8_SHAPE: Record<Exclude<F8Gran, 'tensor'>, readonly [number, number]> = { tile: [1, 128], block: [128, 128], mx: [1, 32] };
/** 一个 scale 的位数：FP32 32 位，微缩放的 8 位指数 */
export const F8_SCALE_BITS: Record<F8Gran, number> = { tensor: 32, tile: 32, block: 32, mx: 8 };

const checkGran = (g: F8Gran) => {
  if (!F8_GRANS.includes(g)) throw new Error(`the granularity is tensor, tile, block or mx, got ${g}`);
};
/** 滑块的档：0 到 5 的整数 */
const checkI = (i: number) => {
  if (!(Number.isInteger(i) && i >= 0 && i < F8_FS.length)) throw new Error(`the setting is an integer from 0 to ${F8_FS.length - 1}, got ${i}`);
};

const checkAmax = (amax: number) => {
  if (!(Number.isFinite(amax) && amax >= 0)) throw new Error(`amax must be a finite number >= 0, got ${amax}`);
};

/** 前三种粒度的 scale：γ = amax/448；一块全是 0 时取 1（量化以后还是 0） */
export function f8Scale(amax: number): number {
  checkAmax(amax);
  return amax === 0 ? 1 : amax / E4M3_MAX;
}

/** 微缩放的 scale：amax/448 向上取到 2 的幂（2506.08027 v2 附录 A.1），最小 2^−127、最大 2^127（8 位指数的范围）；全是 0 时取 2^−127 */
export function f8MxScale(amax: number): number {
  checkAmax(amax);
  const d = amax / E4M3_MAX;
  if (d === 0) return 2 ** -127;
  // 先用 log2 估，再按 2 的幂（精确）改正：要的是满足 2^e ≥ d 的最小整数 e
  let e = Math.ceil(Math.log2(d));
  if (2 ** (e - 1) >= d) e -= 1;
  if (2 ** e < d) e += 1;
  return 2 ** Math.min(127, Math.max(-127, e));
}

/** 一种粒度下每块的形状：逐张量是整个矩阵；矩阵的边上不够一块的地方，块就小一些 */
export function f8Block(g: F8Gran, rows: number, cols: number): readonly [number, number] {
  checkGran(g);
  if (!(Number.isInteger(rows) && rows > 0 && Number.isInteger(cols) && cols > 0)) throw new Error(`the shape must be positive integers, got ${rows} × ${cols}`);
  return g === 'tensor' ? [rows, cols] : F8_SHAPE[g];
}

/** 按行展开的 rows × cols 矩阵逐块量化再反量化：每块一个 scale，x̂ = γ·e4m3(x/γ)；返回 x̂ 和每块的 scale（块按行、行内按列排） */
export function f8Quant(x: readonly number[], rows: number, cols: number, g: F8Gran): { xh: number[]; scales: number[] } {
  const [br, bc] = f8Block(g, rows, cols);
  if (x.length !== rows * cols) throw new Error(`x must have rows × cols = ${rows * cols} values, got ${x.length}`);
  const xh = new Array<number>(x.length);
  const scales: number[] = [];
  for (let i0 = 0; i0 < rows; i0 += br)
    for (let j0 = 0; j0 < cols; j0 += bc) {
      const i1 = Math.min(rows, i0 + br);
      const j1 = Math.min(cols, j0 + bc);
      let amax = 0;
      for (let i = i0; i < i1; i++) for (let j = j0; j < j1; j++) amax = Math.max(amax, Math.abs(x[i * cols + j]));
      const s = g === 'mx' ? f8MxScale(amax) : f8Scale(amax);
      scales.push(s);
      for (let i = i0; i < i1; i++) for (let j = j0; j < j1; j++) xh[i * cols + j] = e4m3(x[i * cols + j] / s) * s;
    }
  return { xh, scales };
}

let base: number[] | null = null;
/** 没乘倍数的 X（按行展开）：每个值是四个均匀数之和减 2，在 (−2, 2) 里 */
export function f8Base(): readonly number[] {
  if (!base) {
    const r = mulberry32(F8_SEED);
    base = Array.from({ length: F8_T * F8_C }, () => r() + r() + r() + r() - 2);
  }
  return base;
}

/** 第 fi 档的 X：离群通道乘上 F8_FS[fi] */
export function f8Matrix(fi: number): number[] {
  checkI(fi);
  const f = F8_FS[fi];
  return f8Base().map((v, k) => (k % F8_C === F8_OUT ? v * f : v));
}

export interface F8Stat {
  /** 离群通道以外的值的平均相对误差 */
  err: number;
  /** 其中变成 0 的个数 */
  zero: number;
  /** scale 的个数 */
  scales: number;
}
export interface F8Stats {
  /** 参与平均的值的个数（离群通道以外的；X 里没有恰好是 0 的值，单元测试核对） */
  n: number;
  /** 整个 X 的 amax 和逐张量的 γ */
  amax: number;
  gamma: number;
  by: Record<F8Gran, F8Stat>;
}

const cache = new Map<number, F8Stats>();
/** 第 fi 档四种粒度的读数（算一次存起来） */
export function f8Stats(fi: number): F8Stats {
  const hit = cache.get(fi);
  if (hit) return hit;
  const x = f8Matrix(fi);
  let amax = 0;
  for (const v of x) amax = Math.max(amax, Math.abs(v));
  const by = {} as Record<F8Gran, F8Stat>;
  let n = 0;
  for (const g of F8_GRANS) {
    const { xh, scales } = f8Quant(x, F8_T, F8_C, g);
    let sum = 0;
    let zero = 0;
    n = 0;
    for (let k = 0; k < x.length; k++) {
      if (k % F8_C === F8_OUT) continue;
      n += 1;
      sum += Math.abs(xh[k] - x[k]) / Math.abs(x[k]);
      if (xh[k] === 0) zero += 1;
    }
    by[g] = { err: sum / n, zero, scales: scales.length };
  }
  const out = { n, amax, gamma: f8Scale(amax), by };
  cache.set(fi, out);
  return out;
}

/** 比例的读数：三位有效数字的百分数；只收 [10⁻⁸, 1]（再小 toPrecision 就写成指数了） */
export function f8Pct(r: number): string {
  if (!(r >= 1e-8 && r <= 1)) throw new Error(`a ratio in [1e-8, 1], got ${r}`);
  return `${(100 * r).toPrecision(3)}%`;
}

/** 三位有效数字；只收 [10⁻⁶, 999.5)（再小 toPrecision 就写成指数了，999.5 起舍入成 1.00e+3） */
export function f8P3(x: number): string {
  if (!(x >= 1e-6 && x < 999.5)) throw new Error(`a number in [1e-6, 999.5), got ${x}`);
  return x.toPrecision(3);
}

/** 非负整数，每三位一个逗号 */
export function f8Int(n: number): string {
  if (!(Number.isSafeInteger(n) && n >= 0)) throw new Error(`a non-negative safe integer, got ${n}`);
  return String(n).replace(/\B(?=(\d{3})+$)/g, ',');
}

function gcd(a: number, b: number): number {
  return b === 0 ? a : gcd(b, a % b);
}
/** 约分后的分数 a/b（分母是 1 时只写分子）；只收非负整数的分子和正整数的分母 */
export function f8Frac(num: number, den: number): string {
  if (!(Number.isInteger(num) && num >= 0)) throw new Error(`the numerator is a non-negative integer, got ${num}`);
  if (!(Number.isInteger(den) && den > 0)) throw new Error(`the denominator is a positive integer, got ${den}`);
  const g = gcd(num, den);
  return den / g === 1 ? String(num / g) : `${num / g}/${den / g}`;
}

export interface F8Row {
  err: string;
  zero: string;
  share: string;
  scales: string;
  bits: string;
}
export interface F8Readouts {
  f: string;
  n: string;
  gamma: string;
  by: Record<F8Gran, F8Row>;
}
/** 第 fi 档的读数：倍数、参与平均的个数、逐张量的 γ，和每种粒度的误差、变成 0 的个数和比例、scale 的个数、每个值摊的 scale 位数 */
export function f8Readouts(fi: number): F8Readouts {
  const st = f8Stats(fi);
  const by = {} as Record<F8Gran, F8Row>;
  for (const g of F8_GRANS) {
    const s = st.by[g];
    by[g] = { err: f8Pct(s.err), zero: f8Int(s.zero), share: f8Pct(s.zero / st.n), scales: f8Int(s.scales), bits: f8Frac(s.scales * F8_SCALE_BITS[g], F8_T * F8_C) };
  }
  return { f: f8Int(F8_FS[fi]), n: f8Int(st.n), gamma: f8P3(st.gamma), by };
}

/** 画板的几何：横轴是六档倍数，每档四根条；纵轴是平均相对误差，取对数，1% 到 100% */
export const F8X = {
  W: 400,
  H: 200,
  TITLE_Y: 14,
  /** 纵轴：100% 在 Y0，1% 在 Y1 */
  Y0: 26,
  Y1: 146,
  /** 横轴：第 i 档占 [X0 + i·GW, X0 + (i + 1)·GW] */
  X0: 40,
  GW: 59,
  BAR_W: 10,
  BAR_GAP: 2,
  TICK_Y: 158,
  NAME_Y: 172,
  LEGEND_Y: 192,
  CHIP_W: 10,
  CHIP_H: 8,
} as const;

/** 第 i 档、第 j 种粒度的条的左端：一档里四根条居中 */
export function f8xBarX(i: number, j: number): number {
  checkI(i);
  if (!(Number.isInteger(j) && j >= 0 && j < F8_GRANS.length)) throw new Error(`the granularity index is an integer from 0 to ${F8_GRANS.length - 1}, got ${j}`);
  const inner = F8_GRANS.length * F8X.BAR_W + (F8_GRANS.length - 1) * F8X.BAR_GAP;
  return F8X.X0 + i * F8X.GW + (F8X.GW - inner) / 2 + j * (F8X.BAR_W + F8X.BAR_GAP);
}

/** 第 i 档的左端和中线（横轴的刻度放在中线上） */
export function f8xLeft(i: number): number {
  checkI(i);
  return F8X.X0 + i * F8X.GW;
}
export const f8xMid = (i: number): number => f8xLeft(i) + F8X.GW / 2;

/** 误差 r 在纵轴上的纵坐标（两位小数）：log10(100r) 从 0 到 2 对应 Y1 到 Y0；只收 [0.01, 1] */
export function f8xY(r: number): number {
  if (!(r >= 0.01 && r <= 1)) throw new Error(`an error in [0.01, 1], got ${r}`);
  return Number((F8X.Y1 - (Math.log10(100 * r) / 2) * (F8X.Y1 - F8X.Y0)).toFixed(2));
}
```

图是示意：X 是 256 × 256（token × 通道），每个值是 `mulberry32(1)` 的四个均匀数之和减 2（只用加减，Task 2 的 Python 版逐位相同；X 里没有恰好是 0 的值，单元测试核对），第 20 个通道乘上滑块的倍数。四种粒度：逐张量（整个 X 一个 scale）、1×128（每个 token 每 128 个通道一个，DeepSeek-V3 2412.19437 v2 §3.3.2 给激活的分组）、128×128（DeepSeek-V3 给权重的分组，这里用在同一个 X 上只为比较）、微缩放 1×32。前三种的 scale $\gamma = \mathrm{amax}/448$（位数按 FP32 的 32 位记，图里用 64 位浮点算）；微缩放的照 2506.08027 v2 附录 A.1 把 $\mathrm{amax}/448$ 向上取到 2 的幂，存成 8 位的指数，范围 $2^{-127}$ 到 $2^{127}$；指数先用 `Math.log2` 估、再按 2 的幂（精确）往上或往下改一个（单元测试用 `vi.spyOn(Math, 'log2')` 让它估多一个、估少一个，结果不变）。读数只看离群通道以外的 65,280 个值：相对误差 $|\hat x - x|/|x|$ 的平均（变成 0 的算 100%）和变成 0 的个数，按行、行内按列一个一个加（Task 2 的孪生按同样的次序加，读数逐位相同）。六档的读数都离四舍五入的中点很远（最近的是 100,000 倍时 128×128 变成 0 的比例 22.2%，差末位中点 0.0074 个末位；误差最近的是 10,000 倍时逐张量的 11.9%，0.0083 个末位）。

- [ ] **Step 4: 组件**

新建 `src/components/viz/Fp8ScaleExplorer.tsx`：

```tsx
import { F8_FS, F8_GRANS, F8_INIT, F8_NAMES, F8X, f8Int, f8Readouts, f8Stats, f8xBarX, f8xLeft, f8xMid, f8xY, type F8Gran } from '../../lib/fp8-scaling';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

/** 图例：每个 key 一对（色块和名字），色块的左端 */
const LEGEND: readonly (readonly [F8Gran, number])[] = [
  ['tensor', 40],
  ['tile', 110],
  ['block', 180],
  ['mx', 260],
];
/** 读数里 scale 的格式：前三种是 FP32，微缩放是 8 位的指数（只能是 2 的幂） */
const KIND: Record<F8Gran, string> = { tensor: 'FP32', tile: 'FP32', block: 'FP32', mx: '8 位，2 的幂' };
/** 纵轴的刻度：1%、10%、100% */
const TICKS: readonly (readonly [number, string])[] = [
  [0.01, '1%'],
  [0.1, '10%'],
  [1, '100%'],
];

/**
 * 横轴是滑块的六档倍数，每档四根条（四种粒度），条高是离群通道以外的值的平均相对误差，纵轴取对数；当前那一档垫着灰底。
 * 联动 key：tensor、tile、block、mx，各是那种粒度的六根条、图例里它的色块和一行读数；最后一行读数没有 key。
 * 条和图例的色块自己接指针，只接它的内部（pointer-events: fill），描边不算，所以接指针的地方就是看得见的那一块；图例的名字、灰底、刻度和轴线不接指针。
 */
export function Fp8ScalePlot({ fi }: { fi: number }) {
  const rd = f8Readouts(fi);
  const all = F8_FS.map((_, i) => f8Stats(i));
  const errs = F8_GRANS.map((g) => `${F8_NAMES[g]} ${rd.by[g].err}`).join('、');
  const zeros = F8_GRANS.map((g) => rd.by[g].zero).join('、');
  return (
    <div className="f8x" data-f={F8_FS[fi]}>
      <Board width={F8X.W} height={F8X.H} label={`离群通道乘上 ${rd.f}\u00a0倍时，平均相对误差是${errs}；变成 0 的依次是 ${zeros}\u00a0个（共 ${rd.n}\u00a0个值）；逐张量的 γ = ${rd.gamma}`}>
        <text className="f8x__title" x={4} y={F8X.TITLE_Y}>
          离群通道以外的值的平均相对误差（纵轴取对数）
        </text>
        <rect className="f8x__cur" x={f8xLeft(fi)} y={F8X.Y0} width={F8X.GW} height={F8X.Y1 - F8X.Y0} />
        {TICKS.map(([r, t]) => (
          <g key={t}>
            <line className={r === 0.01 ? 'f8x__axis' : 'f8x__grid'} x1={F8X.X0} y1={f8xY(r)} x2={f8xLeft(F8_FS.length - 1) + F8X.GW} y2={f8xY(r)} />
            <text className="f8x__tick" x={F8X.X0 - 4} y={f8xY(r) + 3} textAnchor="end">
              {t}
            </text>
          </g>
        ))}
        {LEGEND.map(([g, lx], j) => (
          <g key={g} className={`f8x__set f8x__set--${g}`} data-hl={g}>
            {all.map((st, i) => {
              const y = f8xY(st.by[g].err);
              return <rect key={i} className={`f8x__bar f8x__bar--${g}`} x={f8xBarX(i, j)} y={y} width={F8X.BAR_W} height={Number((F8X.Y1 - y).toFixed(2))} />;
            })}
            <rect className={`f8x__chip f8x__bar--${g}`} x={lx} y={F8X.LEGEND_Y - F8X.CHIP_H} width={F8X.CHIP_W} height={F8X.CHIP_H} />
          </g>
        ))}
        {F8_FS.map((f, i) => (
          <text key={f} className={i === fi ? 'f8x__tick f8x__tick--cur' : 'f8x__tick'} x={f8xMid(i)} y={F8X.TICK_Y} textAnchor="middle">
            {f8Int(f)}
          </text>
        ))}
        <text className="f8x__tick" x={F8X.X0 + (F8_FS.length * F8X.GW) / 2} y={F8X.NAME_Y} textAnchor="middle">
          离群通道乘上的倍数（示意）
        </text>
        <g className="f8x__key">
          {LEGEND.map(([g, lx]) => (
            <text key={g} className={`f8x__name f8x__pair--${g}`} x={lx + F8X.CHIP_W + 4} y={F8X.LEGEND_Y}>
              {F8_NAMES[g]}
            </text>
          ))}
        </g>
      </Board>
      <div className="f8x__read">
        {F8_GRANS.map((g) => {
          const r = rd.by[g];
          return (
            <p key={g} className="f8x__row-read" data-hl={g}>
              {`${F8_NAMES[g]}：${r.scales}\u00a0个 scale（${KIND[g]}），每个值摊 ${r.bits}\u00a0bit；平均相对误差 `}
              <b data-v={g}>{r.err}</b>
              {'，变成 0 的 '}
              <b data-v={`${g}-zero`}>{r.zero}</b>
              {'\u00a0个，占 '}
              <b data-v={`${g}-share`}>{r.share}</b>
            </p>
          );
        })}
        <p className="f8x__row-read">
          {'离群通道以外共 '}
          <b data-v="n">{rd.n}</b>
          {'\u00a0个值；逐张量的 γ = amax/448 = '}
          <b data-v="gamma">{rd.gamma}</b>
          {'，x/γ 的绝对值不超过 2⁻¹⁰（最小的次正规数 2⁻⁹ 的一半）就变成 0'}
        </p>
      </div>
    </div>
  );
}

/** 一个滑块：离群通道乘上的倍数，按档的序号；导出给单元测试核对 */
export const F8_PARAMS = [{ key: 'f', label: '离群通道的倍数', min: 0, max: F8_FS.length - 1, initial: F8_INIT, format: (v: number) => f8Int(F8_FS[v]) }];

export default function Fp8ScaleExplorer() {
  return (
    <Explorable label="FP8 的四种缩放粒度：拖动离群通道的倍数，看离群通道以外的值误差多大、有多少变成 0" params={F8_PARAMS}>
      {({ f }) => (
        <>
          <Fp8ScalePlot fi={f} />
          <p className="f8x__note">
            示意：X 是 256 × 256 的激活（token × 通道），每个值是 mulberry32（种子 1）的四个均匀随机数之和减 2，第 20 个通道（从 0 数）乘上滑块的倍数，再按四种粒度各量化一遍。逐张量是整个 X 一个 scale；1×128 是每个 token 每 128 个通道一个（DeepSeek-V3 2412.19437 v2 §3.3.2 给激活的分组）；128×128 是每 128 个 token × 128 个通道一个（DeepSeek-V3 给权重的分组，这里用在同一个 X 上只为比较）；微缩放 1×32 是每个 token 每 32 个通道一个。前三种的 scale γ = amax/448，位数按 FP32 的 32 位记（图里用 64 位浮点算）；微缩放的 scale 照 2506.08027 v2 附录 A.1 把 amax/448 向上取到 2 的幂，存成 8 位的指数。每个值量化成 γ 乘上 x/γ 就近舍入到 FP8（4 位指数、3 位尾数，最大 448）的值。条高是离群通道以外 65,280 个值的相对误差的平均，变成 0 的算 100%，都按这些设定精确算出；离群通道自己的误差不在图里。当前的倍数那一档垫着灰底。图里只有量化，没有矩阵乘和累加。
          </p>
        </>
      )}
    </Explorable>
  );
}
```

横轴是六档倍数，每档四根条（10 宽，间隔 2，一档 59 宽），条高是平均相对误差，纵轴取对数（1% 在 146，100% 在 26），当前那一档垫着灰底（不接指针）。条和图例的色块自己接指针，只接内部（`pointer-events: fill`），描边不算，所以指针下点亮的 key 总是看得见的那一块自己的；最矮的条是 1 倍时的 1×128（2.24%），21.05 高，单元测试在每档上核对接指针的矩形都不窄于 8、两两不重叠、都在画板里。不画曲线（decisions.md 写的是曲线）：六档是离散的，一条折线接指针的只有它的描边或一条更宽的带，和看得见的不一样大；条和色块接指针的地方就是它自己。

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/fp8-scaling.test.tsx`
Expected：`Tests  18 passed (18)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾（15b 的 `eax__` 一节后面）追加（前面空一行）：

```css
/* ---------- Fp8ScaleExplorer（fp8-training 的 Explorable；数据、量化和几何在 src/lib/fp8-scaling.ts） ---------- */
/* 六档倍数，每档四根条：逐张量灰、1×128 主色、128×128 紫、微缩放 1×32 绿；当前那一档垫着淡灰底 */
/* 条和图例的色块自己接指针，只接内部（pointer-events: fill），描边不算，所以接指针的地方就是看得见的那一块；点亮时描 1.5px 的 --link-hl */
/* 图例的名字、灰底、刻度和轴线不接指针；点亮别的 key 时图例的名字变淡 */
.viz-svg .f8x__title, .viz-svg .f8x__name { font-family: var(--font-sans); font-size: 10px; fill: var(--text); }
.viz-svg .f8x__tick { font-family: var(--font-sans); font-size: 9px; fill: var(--text-2); }
.viz-svg .f8x__tick--cur { fill: var(--text); font-weight: 600; }
.viz-svg .f8x__title, .viz-svg .f8x__name, .viz-svg .f8x__tick, .viz-svg .f8x__axis, .viz-svg .f8x__grid, .viz-svg .f8x__cur { pointer-events: none; }
.f8x__axis { stroke: var(--border); stroke-width: 1; }
.f8x__grid { stroke: var(--border); stroke-width: 0.5; stroke-dasharray: 2 2; }
.f8x__cur { fill: var(--viz-muted); fill-opacity: 0.15; }
.f8x__bar, .f8x__chip { stroke: var(--surface); stroke-width: 0.5; }
.f8x__bar--tensor { fill: var(--viz-muted); fill-opacity: 0.6; }
.f8x__bar--tile { fill: var(--accent); fill-opacity: 0.9; }
.f8x__bar--block { fill: var(--viz-latent); fill-opacity: 0.4; }
.f8x__bar--mx { fill: var(--ok); fill-opacity: 0.6; }
.viz-svg .f8x__bar, .viz-svg .f8x__chip { pointer-events: fill; }
.viz-svg [data-hl-on] .f8x__bar, .viz-svg [data-hl-on] .f8x__chip { stroke: var(--link-hl); stroke-width: 1.5px; }
.f8x__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.f8x__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.f8x__read b { color: var(--accent); white-space: nowrap; }
.f8x__row-read[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
html[data-hl-active]:not(:has(.f8x__set--tensor[data-hl-on])) .viz-svg .f8x__pair--tensor { opacity: 0.25; }
html[data-hl-active]:not(:has(.f8x__set--tile[data-hl-on])) .viz-svg .f8x__pair--tile { opacity: 0.25; }
html[data-hl-active]:not(:has(.f8x__set--block[data-hl-on])) .viz-svg .f8x__pair--block { opacity: 0.25; }
html[data-hl-active]:not(:has(.f8x__set--mx[data-hl-on])) .viz-svg .f8x__pair--mx { opacity: 0.25; }
.f8x__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

颜色：逐张量 `--viz-muted` 的 0.6，1×128 `--accent` 的 0.9，128×128 `--viz-latent` 的 0.4，微缩放 `--ok` 的 0.6。叠在 `--surface` 上两两的 ΔE76：浅色主题最小 29.1（逐张量和 128×128），深色主题最小 32.8（同一对），都在 20 以上；和点亮时的 `--link-hl` 最少差 73.7（浅色）、71.6（深色）。都不用 `--warn`。点亮的条和色块描 1.5px 的 `--link-hl`，这条规则带 `.viz-svg [data-hl-on]` 前缀，比全局的 `rect` 规则（2.5px）更具体。图例的名字不接指针，点亮别的 key 时变淡；名字的右端和下一块色块之间都留着空（Task 2 的 E2E 查）。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/fp8-scaling.test.tsx`，看到失败后恢复（先 `cp <文件> .superpowers/sdd/15c-logs/task-1/<文件名>.bak`，看完 `cp` 回来，再 `cmp` 确认一样）。第 1 到 85 条改 `src/lib/fp8-scaling.ts`，第 86 到 110 条改 `src/components/viz/Fp8ScaleExplorer.tsx`：

`src/lib/fp8-scaling.ts`：

1. `return amax === 0 ? 1 : amax / E4M3_MAX;` 改成 `return amax === 0 ? 1 : E4M3_MAX / amax;`（scale 写成 448/amax（倒数））：`8 failed`
2. `return amax === 0 ? 1 : amax / E4M3_MAX;` 改成 `return amax === 0 ? 1 : amax / 57344;`（按 E5M2 的最大值 57344 定 scale）：`9 failed`
3. `return amax === 0 ? 1 : amax / E4M3_MAX;` 改成 `return amax === 0 ? 0 : amax / E4M3_MAX;`（全是 0 的块 scale 取 0）：`1 failed`
4. `  const d = amax / E4M3_MAX;\n` 改成 `  const d = amax / 57344;\n`（微缩放按 E5M2 的最大值定 scale）：`9 failed`
5. `if (d === 0) return 2 ** -127;` 改成 `if (d === 0) return 1;`（全是 0 的块取 1 而不是 2^−127）：`1 failed`
6. `  if (2 ** (e - 1) >= d) e -= 1;\n` 改成 ``（log2 估多了不往下改）：`6 failed`
7. `  if (2 ** e < d) e += 1;\n` 改成 ``（log2 估少了不往上改）：`6 failed`
8. `return 2 ** Math.min(127, Math.max(-127, e));` 改成 `return 2 ** Math.min(127, Math.max(-127, Math.floor(Math.log2(amax)) - 8));`（用 2310.10537 算法 1 的向下取整（⌊log2 amax⌋ − 8），会截到 448）：`8 failed`
9. `return 2 ** Math.min(127, Math.max(-127, e));` 改成 `return 2 ** Math.max(-127, e);`（不限 2^127 的上限）：`1 failed`
10. `return 2 ** Math.min(127, Math.max(-127, e));` 改成 `return 2 ** Math.min(127, e);`（不限 2^−127 的下限）：`1 failed`
11. `return 2 ** Math.min(127, Math.max(-127, e));` 改成 `return 2 ** Math.min(127, Math.max(-126, e));`（下限差一个）：`1 failed`
12. `return 2 ** Math.min(127, Math.max(-127, e));` 改成 `return 2 ** Math.min(126, Math.max(-127, e));`（上限差一个）：`1 failed`
13. `if (!(Number.isFinite(amax) && amax >= 0)) throw` 改成 `if (!(Number.isFinite(amax) && amax > 0)) throw`（amax 守卫不收 0）：`2 failed`
14. `if (!(Number.isFinite(amax) && amax >= 0)) throw` 改成 `if (!(amax >= 0)) throw`（amax 守卫收无穷）：`2 failed`
15. `if (!(Number.isFinite(amax) && amax >= 0)) throw` 改成 `if (!(Number.isFinite(amax) && amax >= -1)) throw`（amax 守卫收负数）：`2 failed`
16. `if (!F8_GRANS.includes(g)) throw` 改成 `if (g === undefined) throw`（粒度守卫不查名字）：`2 failed`
17. `if (!(Number.isInteger(rows) && rows > 0 && Number.isInteger(cols) && cols > 0)) throw` 改成 `if (!(Number.isInteger(rows) && rows >= 0 && Number.isInteger(cols) && cols > 0)) throw`（形状守卫收 0 行）：`1 failed`
18. `if (!(Number.isInteger(rows) && rows > 0 && Number.isInteger(cols) && cols > 0)) throw` 改成 `if (!(Number.isInteger(rows) && rows > 0 && cols > 0)) throw`（形状守卫不查列数是不是整数）：`1 failed`
19. `if (!(Number.isInteger(rows) && rows > 0 && Number.isInteger(cols) && cols > 0)) throw` 改成 `if (!(rows > 0 && Number.isInteger(cols) && cols > 0)) throw`（形状守卫不查行数是不是整数）：`1 failed`
20. `return g === 'tensor' ? [rows, cols] : F8_SHAPE[g];` 改成 `return g === 'tensor' ? [rows, cols] : [F8_SHAPE[g][1], F8_SHAPE[g][0]];`（块的两个轴对调（1×128 变成 128×1））：`7 failed`
21. `{ tile: [1, 128], block: [128, 128], mx: [1, 32] }` 改成 `{ tile: [128, 1], block: [128, 128], mx: [1, 32] }`（1×128 沿 token 分组（轴错了））：`8 failed`
22. `{ tile: [1, 128], block: [128, 128], mx: [1, 32] }` 改成 `{ tile: [1, 128], block: [128, 128], mx: [1, 16] }`（微缩放每 16 个一组）：`6 failed`
23. `{ tile: [1, 128], block: [128, 128], mx: [1, 32] }` 改成 `{ tile: [1, 128], block: [64, 128], mx: [1, 32] }`（128×128 的块只有 64 行）：`5 failed`
24. `if (x.length !== rows * cols) throw` 改成 `if (x.length < rows * cols) throw`（长度守卫收多了的）：`1 failed`
25. `      const i1 = Math.min(rows, i0 + br);\n` 改成 `      const i1 = i0 + br;\n`（边上的块不截到矩阵里（行））：`1 failed`
26. `      const j1 = Math.min(cols, j0 + bc);\n` 改成 `      const j1 = j0 + bc;\n`（边上的块不截到矩阵里（列，读到下一行））：`1 failed`
27. `for (let i = i0; i < i1; i++) for (let j = j0; j < j1; j++) amax = Math.max(amax, Math.abs(x[i * cols + j]));` 改成 `for (let i = i0; i < i1; i++) for (let j = j0; j < j1; j++) amax = Math.max(amax, x[i * cols + j]);`（amax 没取绝对值）：`6 failed`
28. `for (let i = i0; i < i1; i++) for (let j = j0; j < j1; j++) amax = Math.max(amax, Math.abs(x[i * cols + j]));` 改成 `for (let j = j0; j < j1; j++) amax = Math.max(amax, Math.abs(x[i0 * cols + j]));`（amax 只看块的第一行）：`4 failed`
29. `const s = g === 'mx' ? f8MxScale(amax) : f8Scale(amax);` 改成 `const s = f8Scale(amax);`（微缩放的 scale 不取 2 的幂）：`6 failed`
30. `const s = g === 'mx' ? f8MxScale(amax) : f8Scale(amax);` 改成 `const s = g !== 'tensor' ? f8MxScale(amax) : f8Scale(amax);`（1×128 和 128×128 也取 2 的幂）：`5 failed`
31. `xh[i * cols + j] = e4m3(x[i * cols + j] / s) * s;` 改成 `xh[i * cols + j] = e4m3(x[i * cols + j] / s);`（忘了乘回 scale）：`8 failed`
32. `xh[i * cols + j] = e4m3(x[i * cols + j] / s) * s;` 改成 `xh[i * cols + j] = Math.min(e4m3(x[i * cols + j] / s), 447) * s;`（截到 447（不是 448））：`3 failed`
33. `base = Array.from({ length: F8_T * F8_C }, () => r() + r() + r() + r() - 2);` 改成 `base = Array.from({ length: F8_T * F8_C }, () => r() + r() + r() - 1.5);`（三个均匀数之和）：`7 failed`
34. `  if (!base) {\n` 改成 `  if (true) {\n`（不存起来）：`1 failed`
35. `export const F8_SEED = 1;` 改成 `export const F8_SEED = 2;`（种子换成 2）：`7 failed`
36. `export const F8_OUT = 20;` 改成 `export const F8_OUT = 21;`（离群通道换成第 21 个）：`6 failed`
37. `return f8Base().map((v, k) => (k % F8_C === F8_OUT ? v * f : v));` 改成 `return f8Base().map((v, k) => (Math.floor(k / F8_C) === F8_OUT ? v * f : v));`（放大的是第 20 个 token（行））：`5 failed`
38. `export const F8_FS: readonly number[] = [1, 10, 100, 1000, 10000, 100000];` 改成 `export const F8_FS: readonly number[] = [1, 10, 100, 1000, 10000, 30000];`（最后一档是 30,000）：`4 failed`
39. `export const F8_INIT = 3;` 改成 `export const F8_INIT = 4;`（滑块从 10,000 开始）：`3 failed`
40. `if (!(Number.isInteger(i) && i >= 0 && i < F8_FS.length)) throw` 改成 `if (!(Number.isInteger(i) && i >= 0 && i <= F8_FS.length)) throw`（档的守卫收 6）：`3 failed`
41. `if (!(Number.isInteger(i) && i >= 0 && i < F8_FS.length)) throw` 改成 `if (!(i >= 0 && i < F8_FS.length)) throw`（档的守卫收 0.5）：`2 failed`
42. `if (!(Number.isInteger(i) && i >= 0 && i < F8_FS.length)) throw` 改成 `if (!(Number.isInteger(i) && i >= -1 && i < F8_FS.length)) throw`（档的守卫收 −1）：`2 failed`
43. `  if (hit) return hit;\n` 改成 ``（不存读数）：`1 failed`
44. `      if (k % F8_C === F8_OUT) continue;` 改成 `      if (k % F8_C === F8_OUT + 1) continue;`（去掉的是第 21 个通道）：`5 failed`
45. `      if (k % F8_C === F8_OUT) continue;` 改成 `      if (k === -1) continue;`（离群通道也算进平均）：`5 failed`
46. `sum += Math.abs(xh[k] - x[k]) / Math.abs(x[k]);` 改成 `sum += Math.abs(xh[k] - x[k]);`（平均的是绝对误差）：`5 failed`
47. `sum += Math.abs(xh[k] - x[k]) / Math.abs(x[k]);` 改成 `sum += Math.abs(xh[k] - x[k]) / Math.abs(xh[k] || 1);`（除以量化后的值）：`5 failed`
48. `if (xh[k] === 0) zero += 1;` 改成 `if (xh[k] === 0 && x[k] > 0) zero += 1;`（只数正的变成 0 的）：`5 failed`
49. `    n = 0;\n` 改成 ``（每种粒度不清零个数）：`6 failed`
50. `by[g] = { err: sum / n, zero, scales: scales.length };` 改成 `by[g] = { err: sum / x.length, zero, scales: scales.length };`（按 65,536 个平均）：`5 failed`
51. `for (const v of x) amax = Math.max(amax, Math.abs(v));` 改成 `for (const v of x) amax = Math.max(amax, v);`（整个 X 的 amax 没取绝对值）：`2 failed`
52. `if (!(r >= 1e-8 && r <= 1)) throw` 改成 `if (!(r > 1e-8 && r <= 1)) throw`（比例的守卫不收 1e-8）：`1 failed`
53. `if (!(r >= 1e-8 && r <= 1)) throw` 改成 `if (!(r >= 1e-8 && r < 1)) throw`（比例的守卫不收 1）：`1 failed`
54. `if (!(r >= 1e-8 && r <= 1)) throw` 改成 `if (!(r >= 0 && r <= 1)) throw`（比例的守卫收 0）：`1 failed`
55. `return `${(100 * r).toPrecision(3)}%`;` 改成 `return `${(100 * r).toPrecision(2)}%`;`（两位有效数字）：`3 failed`
56. `if (!(x >= 1e-6 && x < 999.5)) throw` 改成 `if (!(x >= 1e-6 && x < 1000)) throw`（三位有效数字的守卫收 999.5（会写成 1.00e+3））：`1 failed`
57. `if (!(x >= 1e-6 && x < 999.5)) throw` 改成 `if (!(x > 1e-6 && x < 999.5)) throw`（三位有效数字的守卫不收 1e-6）：`1 failed`
58. `if (!(x >= 1e-6 && x < 999.5)) throw` 改成 `if (!(x >= 1e-7 && x < 999.5)) throw`（三位有效数字的守卫收 1e-7）：`1 failed`
59. `if (!(Number.isSafeInteger(n) && n >= 0)) throw` 改成 `if (!(Number.isInteger(n) && n >= 0)) throw`（整数的守卫收 2^53）：`1 failed`
60. `if (!(Number.isSafeInteger(n) && n >= 0)) throw` 改成 `if (!(Number.isSafeInteger(n) && n >= -1)) throw`（整数的守卫收 −1）：`1 failed`
61. `return String(n).replace(/\B(?=(\d{3})+$)/g, ',');` 改成 `return String(n);`（不加逗号）：`5 failed`
62. `return String(n).replace(/\B(?=(\d{3})+$)/g, ',');` 改成 `return String(n).replace(/\B(?=(\d{3})+$)/g, ' ');`（用空格分组）：`5 failed`
63. `return den / g === 1 ? String(num / g) : `${num / g}/${den / g}`;` 改成 `return `${num / g}/${den / g}`;`（分母是 1 也写成分数）：`1 failed`
64. `return den / g === 1 ? String(num / g) : `${num / g}/${den / g}`;` 改成 `return den / g === 1 ? String(num / g) : `${num}/${den}`;`（不约分）：`3 failed`
65. `if (!(Number.isInteger(num) && num >= 0)) throw` 改成 `if (!(Number.isInteger(num) && num > 0)) throw`（分子的守卫不收 0）：`1 failed`
66. `if (!(Number.isInteger(num) && num >= 0)) throw` 改成 `if (!(num >= 0)) throw`（分子的守卫收 1.5）：`1 failed`
67. `if (!(Number.isInteger(den) && den > 0)) throw` 改成 `if (!(Number.isInteger(den) && den >= 0)) throw`（分母的守卫收 0）：`1 failed`
68. `if (!(Number.isInteger(den) && den > 0)) throw` 改成 `if (!(den > 0)) throw`（分母的守卫收 2.5）：`1 failed`
69. `share: f8Pct(s.zero / st.n)` 改成 `share: f8Pct(s.zero / (F8_T * F8_C))`（比例按 65,536 个算）：`2 failed`
70. `bits: f8Frac(s.scales * F8_SCALE_BITS[g], F8_T * F8_C)` 改成 `bits: f8Frac(s.scales * 32, F8_T * F8_C)`（微缩放的 scale 也按 32 位算）：`2 failed`
71. `export const F8_SCALE_BITS: Record<F8Gran, number> = { tensor: 32, tile: 32, block: 32, mx: 8 };` 改成 `export const F8_SCALE_BITS: Record<F8Gran, number> = { tensor: 32, tile: 16, block: 32, mx: 8 };`（1×128 的 scale 按 16 位算）：`3 failed`
72. `return { f: f8Int(F8_FS[fi]), n: f8Int(st.n), gamma: f8P3(st.gamma), by };` 改成 `return { f: f8Int(F8_FS[fi]), n: f8Int(st.n), gamma: f8P3(st.gamma * 1.01), by };`（γ 的读数偏了 1%）：`2 failed`
73. `export const F8_NAMES: Record<F8Gran, string> = { tensor: '逐张量', tile: '1×128', block: '128×128', mx: '微缩放 1×32' };` 改成 `export const F8_NAMES: Record<F8Gran, string> = { tensor: '逐张量', tile: '128×128', block: '1×128', mx: '微缩放 1×32' };`（两个名字对调）：`2 failed`
74. `  GW: 59,\n` 改成 `  GW: 58,\n`（一档 58 宽）：`2 failed`
75. `  BAR_GAP: 2,\n` 改成 `  BAR_GAP: 1,\n`（条的间隔 1）：`2 failed`
76. `  LEGEND_Y: 192,\n` 改成 `  LEGEND_Y: 194,\n`（图例低 2）：`2 failed`
77. `return Number((F8X.Y1 - (Math.log10(100 * r) / 2) * (F8X.Y1 - F8X.Y0)).toFixed(2));` 改成 `return Number((F8X.Y1 - (Math.log10(100 * r) / 3) * (F8X.Y1 - F8X.Y0)).toFixed(2));`（纵轴按三个数量级画）：`3 failed`
78. `return Number((F8X.Y1 - (Math.log10(100 * r) / 2) * (F8X.Y1 - F8X.Y0)).toFixed(2));` 改成 `return Number((F8X.Y1 - (100 * r / 100) * (F8X.Y1 - F8X.Y0)).toFixed(2));`（纵轴不取对数）：`3 failed`
79. `if (!(r >= 0.01 && r <= 1)) throw new Error(`an error` 改成 `if (!(r > 0.01 && r <= 1)) throw new Error(`an error`（纵轴的守卫不收 1%）：`4 failed`
80. `if (!(r >= 0.01 && r <= 1)) throw new Error(`an error` 改成 `if (!(r >= 0.01 && r < 1)) throw new Error(`an error`（纵轴的守卫不收 100%）：`4 failed`
81. `if (!(r >= 0.01 && r <= 1)) throw new Error(`an error` 改成 `if (!(r >= 0.009 && r <= 1)) throw new Error(`an error`（纵轴的守卫收 0.9%）：`1 failed`
82. `if (!(Number.isInteger(j) && j >= 0 && j < F8_GRANS.length)) throw` 改成 `if (!(Number.isInteger(j) && j >= 0 && j <= F8_GRANS.length)) throw`（粒度序号的守卫收 4）：`1 failed`
83. `if (!(Number.isInteger(j) && j >= 0 && j < F8_GRANS.length)) throw` 改成 `if (!(j >= 0 && j < F8_GRANS.length)) throw`（粒度序号的守卫收 0.5）：`1 failed`
84. `if (!(Number.isInteger(j) && j >= 0 && j < F8_GRANS.length)) throw` 改成 `if (!(Number.isInteger(j) && j >= -1 && j < F8_GRANS.length)) throw`（粒度序号的守卫收 −1）：`1 failed`
85. `export const f8xMid = (i: number): number => f8xLeft(i) + F8X.GW / 2;` 改成 `export const f8xMid = (i: number): number => f8xLeft(i) + F8X.GW / 3;`（刻度不在一档的中线上）：`2 failed`
`src/components/viz/Fp8ScaleExplorer.tsx`：

86. `  ['tile', 110],\n` 改成 `  ['tile', 112],\n`（图例里 1×128 的色块挪了 2）：`1 failed`
87. `  ['tensor', 40],\n  ['tile', 110],` 改成 `  ['tile', 40],\n  ['tensor', 110],`（图例的两对对调）：`1 failed`
88. `mx: '8 位，2 的幂' };` 改成 `mx: 'FP32' };`（微缩放的 scale 写成 FP32）：`1 failed`
89. `  [0.1, '10%'],\n` 改成 `  [0.1, '20%'],\n`（刻度写错）：`1 failed`
90. `label={`离群通道乘上 ${rd.f}\u00a0倍时` 改成 `label={`离群通道乘上 ${f8Int(F8_FS[F8_INIT])}\u00a0倍时`（读屏说明的倍数不随滑块变）：`1 failed`
91. `逐张量的 γ = ${rd.gamma}`}>` 改成 `逐张量的 γ = ${f8Readouts(F8_INIT).gamma}`}>`（读屏说明的 γ 不随滑块变）：`1 failed`
92. `<div className="f8x" data-f={F8_FS[fi]}>` 改成 `<div className="f8x" data-f={F8_FS[F8_INIT]}>`（外框的 data-f 不随滑块变）：`1 failed`
93. `<rect className="f8x__cur" x={f8xLeft(fi)}` 改成 `<rect className="f8x__cur" x={f8xLeft(F8_INIT)}`（灰底不随滑块变）：`1 failed`
94. `className={i === fi ? 'f8x__tick f8x__tick--cur' : 'f8x__tick'}` 改成 `className={i === F8_INIT ? 'f8x__tick f8x__tick--cur' : 'f8x__tick'}`（加粗的刻度不随滑块变）：`1 failed`
95. `const y = f8xY(st.by[g].err);` 改成 `const y = f8xY(f8Stats(fi).by[g].err);`（六根条都画当前那一档的）：`2 failed`
96. `height={Number((F8X.Y1 - y).toFixed(2))}` 改成 `height={F8X.Y1 - y}`（条高不取两位小数）：`2 failed`
97. `<rect className={`f8x__chip f8x__bar--${g}`} x={lx} y={F8X.LEGEND_Y - F8X.CHIP_H}` 改成 `<rect className={`f8x__chip f8x__bar--${g}`} x={lx} y={F8X.LEGEND_Y - F8X.CHIP_H + 1}`（色块低 1）：`1 failed`
98. `<g key={g} className={`f8x__set f8x__set--${g}`} data-hl={g}>` 改成 `<g key={g} className={`f8x__set f8x__set--${g}`}>`（条的一组没有 key）：`2 failed`
99. `<text key={g} className={`f8x__name f8x__pair--${g}`}` 改成 `<text key={g} className="f8x__name"`（图例的名字没有 pair 类（点亮别的 key 时不变淡））：`1 failed`
100. `            {f8Int(f)}\n` 改成 `            {String(f)}\n`（横轴的刻度不加逗号）：`1 failed`
101. `<p key={g} className="f8x__row-read" data-hl={g}>` 改成 `<p key={g} className="f8x__row-read" data-hl={g === 'tile' ? 'block' : g}>`（1×128 那一行的 key 换成 block）：`1 failed`
102. `<b data-v={`${g}-zero`}>{r.zero}</b>` 改成 `<b data-v={`${g}-share`}>{r.zero}</b>`（变成 0 的个数挂错 data-v）：`1 failed`
103. `<b data-v={g}>{r.err}</b>` 改成 `<b data-v={g}>{r.share}</b>`（误差那一格写成比例）：`1 failed`
104. `{'\u00a0个，占 '}` 改成 `{' 个，占 '}`（个数和「个」之间是普通空格）：`1 failed`
105. `每个值摊 ${r.bits}\u00a0bit；` 改成 `每个值摊 ${r.bits} bit；`（位数和 bit 之间是普通空格）：`1 failed`
106. `<b data-v="gamma">{rd.gamma}</b>` 改成 `<b data-v="gamma">{f8Readouts(F8_INIT).gamma}</b>`（γ 的读数不随滑块变）：`1 failed`
107. `label: '离群通道的倍数'` 改成 `label: '离群值的倍数'`（滑块的名字）：`2 failed`
108. `format: (v: number) => f8Int(F8_FS[v])` 改成 `format: (v: number) => String(F8_FS[v])`（滑块的取值不加逗号）：`2 failed`
109. `条高是离群通道以外 65,280 个值的相对误差的平均` 改成 `条高是离群通道以外 65,536 个值的相对误差的平均`（说明里的个数）：`1 failed`
110. `<Explorable label="FP8 的四种缩放粒度：` 改成 `<Explorable label="FP8 的三种缩放粒度：`（Explorable 的说明）：`1 failed`

lib 的几条是 brief 点名的几种错：scale 写成 $448/\mathrm{amax}$、按 `E5M2` 的 57344 定 scale、块的轴错了（1×128 沿 token、整个形状对调）、边上的块不截到矩阵里（行、列）、截到 447、微缩放不取 2 的幂或用向下取整（2310.10537 算法 1 的规则，会截到 448）、离群通道放在行上或换了一个、平均的是绝对误差；还有每个读数的写法、守卫（两侧都钉了值，改了错误信息也要失败）、几何。组件的几条是图例的两对对调、名字、key 挂错、读数行和 `data-v`、读屏说明、`data-f`、灰底和加粗的刻度不跟着滑块变、滑块的名字和取值、不换行的空格、说明里的数。接指针和点亮的 CSS 规则由 Task 2 的 E2E 核对。

- [ ] **Step 8: README**

`README.md`，图的列表：在 AbsPosExplorer 那一项前面插入 Fp8ScaleExplorer 一项：

原文：

```yaml
  - `AbsPosExplorer`（absolute-position 的 Explorable
```

改成：

```yaml
  - `Fp8ScaleExplorer`（fp8-training 的 Explorable，`client:visible`）：示意，同一个激活矩阵 X 按四种粒度的 scale 转成 FP8（4 位指数、3 位尾数，最大 448，就近舍入、恰在中间取偶数、超出截到 448，读 `src/lib/low-bit.ts` 的 `e4m3`）再转回来。X 是 256 × 256（token × 通道），每个值是 `mulberry32(1)` 的四个均匀数之和减 2（只用加减，Python 版逐位相同），第 20 个通道（从 0 数）乘上滑块的倍数。四种粒度：逐张量（整个 X 一个 scale）、1×128（每个 token 每 128 个通道一个，DeepSeek-V3 2412.19437 v2 §3.3.2 给激活的分组）、128×128（DeepSeek-V3 给权重的分组，这里用在同一个 X 上只为比较）、微缩放 1×32（每个 token 每 32 个通道一个）；前三种的 scale γ = amax/448（位数按 FP32 的 32 位记，图里用 64 位浮点算；一块全是 0 时取 1），微缩放的照 2506.08027 v2 附录 A.1 把 amax/448 向上取到 2 的幂，限在 2⁻¹²⁷ 到 2¹²⁷（8 位的指数）。横轴是六档倍数（1、10、100、1,000、10,000、100,000，滑块「离群通道的倍数」，初值 1,000），每档四根条，条高是离群通道以外 65,280 个值的相对误差的平均（变成 0 的算 100%），纵轴取对数、1% 到 100%，当前那一档垫着灰底；图里只有量化，没有矩阵乘和累加。读数：每种粒度 scale 的个数和格式、每个值摊的 scale 位数（1/2048、1/4、1/512、1/4）、平均相对误差、变成 0 的个数和比例（三位有效数字），和逐张量的 γ。1 倍时四种都在 2.24% 到 2.26%；1,000 倍时逐张量 3.27%、1×128 2.40%、128×128 2.75%、微缩放 2.30%，变成 0 的 325、51、162、16 个；100,000 倍时 62.5%、13.2%、32.0%、5.70%，逐张量有 44.9% 的值变成 0。单元测试在六档上逐个钉住读数（误差的原值和打印出来的）、整张画板（每根条、刻度、图例、灰底）、读屏说明和外框的 `data-f`，用测试里另写的一遍循环核对每档每种粒度的误差和变成 0 的个数，核对 100 倍起误差和变成 0 的个数都是逐张量 > 128×128 > 1×128 > 微缩放、误差随倍数只升不降，scale 在两端（2⁻¹²⁷、2¹²⁷）和 `Math.log2` 估多估少一个时都对，边上不够一块时块小一些；`vi.doMock` 换掉 `low-bit.ts` 和 `mulberry32.ts` 时图跟着变。数据和几何在 `src/lib/fp8-scaling.ts`（`f8Base`、`f8Matrix`、`f8Scale`、`f8MxScale`、`f8Block`、`f8Quant`、`f8Stats`、`f8Readouts`、`f8Pct`、`f8P3`、`f8Int`、`f8Frac`、`f8xBarX`、`f8xLeft`、`f8xMid`、`f8xY`，守卫两侧都有测试）。联动 key：`tensor`、`tile`、`block`、`mx`（那种粒度的六根条、图例里它 10 × 8 的色块和一行读数；最后一行读数没有 key，图例的名字在点亮别的 key 时变淡）；条和色块自己接指针，只接它的内部（`pointer-events: fill`），最窄的条 10 宽、最矮 21.05 高，单元测试在每档上核对接指针的矩形两两不重叠、都在画板里。`solutions/distributed/fp8_training.py` 的 `figure_*` 孪生和本文件逐档对上。
  - `AbsPosExplorer`（absolute-position 的 Explorable
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  155 passed (155)`、`Tests  1591 passed (1591)`（多了 `fp8-scaling.test.tsx` 的 18 个）；pytest `1550 passed`（和开始前一样）；`143 page(s) built`（和开始前一样）。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（没有这个 venv 就跳过）
Expected：`1550 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1954 passed`、`12 skipped`（和开始前一样，本任务没有页面）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -c "f8x__" src/styles/viz.css`
Expected：`23`（新加的一节里写了 `f8x__` 的行；开始前是 0）。

- [ ] **Step 10: 图的源文件里的措辞和缩写**

Run: `command grep -n "缩小\|少了*[ 0-9.]*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少\|乘以\|单作者\|省了*[ 0-9.]*倍\|慢了*[ 0-9.]*倍" src/lib/fp8-scaling.ts src/components/viz/Fp8ScaleExplorer.tsx tests/unit/fp8-scaling.test.tsx`
Expected：没有输出。

Run: `python3 -I .superpowers/sdd/15c-logs/scripts/figabbr.py src/components/viz/Fp8ScaleExplorer.tsx src/lib/fp8-scaling.ts`
Expected：`Fp8ScaleExplorer.tsx []` 和 `fp8-scaling.ts []`（图里的格式写成「FP8（4 位指数、3 位尾数，最大 448）」「8 位的指数」「微缩放 1×32」，不写 `E4M3`、`E8M0`、`MXFP8`：前两个不进术语表，`MXFP8` 到 Task 2 才登记）。

Run: `python3 .superpowers/sdd/10c-logs/colons.py src/lib/fp8-scaling.ts src/components/viz/Fp8ScaleExplorer.tsx tests/unit/fp8-scaling.test.tsx`
Expected：没有输出（没有一句话里有两个全角冒号）。

- [ ] **Step 11: 提交**

```bash
git add src/lib/fp8-scaling.ts src/components/viz/Fp8ScaleExplorer.tsx tests/unit/fp8-scaling.test.tsx src/styles/viz.css README.md
git commit -m "feat: Fp8ScaleExplorer, fp8-training's Explorable (a sketch of one activation matrix X quantised to FP8 E4M3 and back at four scale granularities as one outlier channel grows): X is 256 × 256 (tokens × channels), each value the sum of four uniforms from mulberry32(1) minus 2 (additions only, so the Python twin is bitwise equal), channel 20 multiplied by the slider's factor 1, 10, 100, 1,000, 10,000 or 100,000 (start 1,000); per-tensor, 1×128 (each token, 128 channels, DeepSeek-V3 2412.19437 v2 §3.3.2's grouping for activations), 128×128 (DeepSeek-V3's grouping for weights, used here on the same X only to compare) with the scale amax/448 (its bits counted as FP32, computed in 64-bit floats; 1 for an all-zero block), and micro-scaling 1×32 with 2506.08027 v2 appendix A.1's rule (amax/448 rounded up to a power of two, between 2^-127 and 2^127); each value quantised as the scale times e4m3 of x over the scale, e4m3 and E4M3_MAX read from src/lib/low-bit.ts; six groups of four bars on a log axis from 1% to 100%, each bar the mean relative error of the 65,280 values outside the outlier channel (a value flushed to 0 counting 100%), the current group on a grey band, no matmul or accumulation drawn; readouts per granularity of the number and format of the scales, the scale bits per value (1/2048, 1/4, 1/512, 1/4), the mean relative error and the values flushed to zero with their share, and the per-tensor scale (at 1,000 times 3.27%, 2.40%, 2.75% and 2.30% with 325, 51, 162 and 16 values flushed; at 100,000 times 62.5%, 13.2%, 32.0% and 5.70%, 44.9% of the values flushed per-tensor); keys tensor, tile, block and mx, each the six bars of its granularity, its 10 × 8 legend chip and a readout row (and from Task 2 a code line), bars and chips taking the pointer on their fill only, none narrower than 10 or lower than 21.05; data and geometry in src/lib/fp8-scaling.ts with guards (f8Base, f8Matrix, f8Scale, f8MxScale, f8Block, f8Quant, f8Stats, f8Readouts, f8Pct, f8P3, f8Int, f8Frac, f8xBarX, f8xLeft, f8xMid, f8xY); a unit test pinning every readout of the six settings as a table the Python twin reads (raw errors and printed ones), the whole board, the aria-label, data-f and every readout row at every setting, the statistics against a second loop written in the test, the order per-tensor over 128×128 over 1×128 over micro-scaling in both the error and the zeros from 100 times on, the scales at both ends and with Math.log2 one too high or too low, edge blocks, every guard at both boundaries, the hit rects not overlapping and inside the board, and vi.doMock of low-bit.ts and mulberry32.ts showing both are read (110 mutations killed); the f8x__ CSS section after the previous section and README's figure list (Vitest 155 files / 1591, pytest 1550 on torch 2.12.0 and 2.15.0, 143 pages)"
```

---

### Task 2: fp8-training 知识点（Explorable 在 Task 1），分布式模块的第八页；activation-fp8-fp4、train-inference-mismatch、optimizer-memory、expert-parallel 指过来并列为相关

**推荐模型：** standard（解法、测试、页面、spec 照抄；glossary 一处、activation-fp8-fp4 两处和它的 spec 两处、train-inference-mismatch 两处、optimizer-memory 两处和它的 spec 三处、expert-parallel 两处和它的 spec 四处、collectives-ddp 两处、tensor-parallel 一处、zero-fsdp 一处和它的 spec 两处、pipeline-parallel 一处、context-parallel 一处和它的 spec 一处、README 两处，都按原文替换）

**Files:**
- Create: `solutions/distributed/fp8_training.py`、`solutions/distributed/test_fp8_training.py`、`src/content/topics/distributed/fp8-training.mdx`、`tests/e2e/fp8-training.spec.ts`
- Modify: `src/data/glossary.ts`（`MXFP4` 一条后面登记 `MXFP8`）、`src/content/topics/inference/activation-fp8-fp4.mdx`（`related`、`lowbit-kernel` 的「**FP4 训练。**」一条末尾）、`tests/e2e/activation-fp8-fp4.spec.ts`（指过来、列为相关的那个测试：测试名和 `others` 多一页）、`src/content/topics/alignment-rl/train-inference-mismatch.mdx`（`related`、`mismatch-sources` 的「**精度**」一条末尾）、`src/content/topics/optimization/optimizer-memory.mdx`（`related`、`optmem-master` 的「**补救。**」一条末尾）、`tests/e2e/optimizer-memory.spec.ts`（测试名、`related` 多一页、本页指向它）、`src/content/topics/distributed/expert-parallel.mdx`（`related`、`ep-a2a-heavy` 的「**少发。**」一条里 FP8 dispatch 那一句）、`tests/e2e/expert-parallel.spec.ts`（测试名、`related` 多一页、本页列它为相关、首页卡片的数移到本页的 spec）、`src/content/topics/distributed/collectives-ddp.mdx`（「记号」里 Thakur 的 $\gamma$ 那一句、Patarasuk 和 Yuan 的 $X$ 那一句）、`src/content/topics/distributed/tensor-parallel.mdx`（「记号」里 $Y$ 那一句）、`src/content/topics/distributed/zero-fsdp.mdx`（「记号」里分步图的 $W$、$\nabla W$ 那一句）、`tests/e2e/zero-fsdp.spec.ts`（「记号」的公式按次序多两个、定义多一句）、`src/content/topics/distributed/pipeline-parallel.mdx`（「记号」里 2412.19437 v2 表 2 的 $F$、$B$、$W$ 那一句）、`src/content/topics/distributed/context-parallel.mdx`（「记号」里 $x$ 那一句）、`tests/e2e/context-parallel.spec.ts`（钉 $x$ 那一句的字）、`README.md`（联动 key 清单、解法清单）

**Interfaces:**
- Consumes：Task 1 的 `Fp8ScaleExplorer`（默认导出，`client:visible`；滑块名「离群通道的倍数」，取值 `1`、`10`、`100`、`1,000`、`10,000`、`100,000`，初值 `1,000`；联动 key `tensor`、`tile`、`block`、`mx`；类名和读数的 `b[data-v]` 见 Task 1 的 Produces）、`src/lib/fp8-scaling.ts` 的常数、读数和守卫的错误信息、`tests/unit/fp8-scaling.test.tsx` 的 `TABLE`（本任务的 `figure_readouts` 和它逐个对上，pytest 读这个文件）；`src/lib/low-bit.ts` 的单元测试 `tests/unit/low-bit.test.tsx` 里 `e4m3` 的 15 条（pytest 读出来核对）；`solutions/inference/activation_fp8_fp4.py` 的 `fake_quant_fp8` 和 `solutions/rl-basics/mulberry32.py`（pytest 按文件路径载入，`sys.path` 不变）。
- Produces：
  - `solutions/distributed/fp8_training.py`（NumPy，必做；测试用 CPU 上的 PyTorch）：region 里的 `E4M3_MAX`、`e4m3(v)`（就近舍入到 `E4M3`，恰在中间取尾数偶的一边，超过 448 截到 448，float64 的输入只舍入一次）、`block_shape(g, rows, cols)`（`tensor` 整个矩阵、`tile` `(1, 128)`、`block` `(128, 128)`、`mx` `(1, 32)`，四行各挂 `@hl:tensor`、`@hl:tile`、`@hl:block`、`@hl:mx`）、`scale_of(amax)`（amax/448，全是 0 时 1）、`mx_scale(amax)`（amax/448 向上取到 2 的幂，在 $2^{-127}$ 到 $2^{127}$ 之间，0 时 $2^{-127}$）、`quant_fp8(x, g)`（返回网格上的值和每块的 scale）、`dequant(q, scales, g)`、`fp8_matmul(x, w)`（x 按 `tile`、w 按 `block`，沿内维每 128 个一段，乘上两边的 scale 以后加进 float32 的累加器）、`delayed_scales(amaxes, window)`、`current_scales(amaxes)`；region 外：守卫 `_check_gran`、`_check_amax`、`_check_matrix`、`_check_shape`、`_check_inner`、`_check_history`，`_num`、`_js`、`_int`、`GRANS`，图的孪生 `FIG_*`、`_mulberry32`、`figure_base()`、`figure_matrix(i)`、`figure_stats(i)`、`figure_pct`、`figure_p3`、`figure_int`、`figure_frac`、`figure_readouts(i)`。
  - 页面 `distributed/fp8-training`：标题「FP8 与 FP4 训练：缩放粒度、DeepSeek-V3 的配方与 MXFP8 / NVFP4」，`order: 8`，5 道题 `fp8t-gemms`（概念）、`fp8t-scale-calc`（计算）、`fp8t-compare`（对比）、`fp8t-fp4`（开放）、`fp8t-handwrite`（手撕）；`related: [activation-fp8-fp4, expert-parallel, optimizer-memory, train-inference-mismatch]`；`papers` 20 篇（2209.05433、2310.10537、2310.18313、OCP MX v1.0、2409.12517、2412.19437、2505.20524、2506.08027、2509.25149、2601.18150、2605.09825、Transformer Engine 2.21 的文档，和只在追问里的 2607.04422、2607.26515、2609.22870、2609.33591、2609.37852、2610.24343、2611.03344、2611.12832）；速览 448、1×128 / 128×128、< 0.25%。
  - glossary 多了 `MXFP8`（详解在本页）；activation-fp8-fp4、train-inference-mismatch、optimizer-memory、expert-parallel 各接一句指向本页，`related` 都加上本页；collectives-ddp（$\gamma$、$X$）、tensor-parallel（$Y$）、zero-fsdp（$W$、$\nabla W$）、pipeline-parallel（$W$）、context-parallel（$x$）的「记号」各多半句说本页的字母（本页的「记号」点名了这些页，两边都说）；README 的联动 key 清单在 expert-parallel 的 key 后面多了本页的一段，解法清单在 `distributed/expert_parallel.py` 那一条后面多了 `distributed/fp8_training.py` 一条。模块页列出八页，首页卡片是「分布式训练 / Infra 8 个知识点 · 44 题」（spec 从 expert-parallel 的移到本页的）。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/distributed/test_fp8_training.py`：

````python
"""fp8_training.py 的测试：e4m3 落在 E4M3 的 127 个非负有限值上（恰在中间取尾数偶的一边，超过 448 截到 448），和 torch 2.12.0、2.15.0 先截到 ±448
再转 float8_e4m3fn 的结果逐个相同（输入先转成 float32，因为两个版本把 float64 都先舍入到 float32 再转，会舍入两次）；不截断、float64 和 float8_e8m0fnu
在两个版本上的转换只读出来记下，不依赖；scale γ = amax/448，微缩放的 scale 是 amax/448 向上取的 2 的幂（2^−127 到 2^127）；
四种粒度逐块（边上的块小一些）和测试里按下标另算的一样；图的数据上从 100 倍起误差和变成 0 的个数都是逐张量 > 128×128 > 1×128 > 微缩放；
fp8_matmul 在网格上的整数数据（形状 5 × 300 乘 300 × 200 和 1 × 1 乘 1 × 1）上和 x @ w 一样，任意数据上和测试里逐元素写的一遍逐位相同；
delayed scaling 的历史窗口的两端，amax 突然变大时 delayed scaling 截掉、current scaling 不截；计算题、「手撕」答案里的代码；
solutions/inference/activation_fp8_fp4.py 的 fake_quant_fp8 和 solutions/rl-basics/mulberry32.py 按文件路径载入对照；守卫的两侧，不改调用者的输入；
图的孪生和 src/lib/fp8-scaling.ts、tests/unit/fp8-scaling.test.tsx 的读数逐个对上，守卫和错误信息一样。不建进程组，不开 socket，不写文件。"""
import ast
import importlib.util
import math
import operator
import os
import re
import textwrap

import numpy as np
import pytest
import torch

import fp8_training as f8
from fp8_training import (
    E4M3_MAX,
    FIG_FS,
    GRANS,
    _js,
    _prec3,
    block_shape,
    current_scales,
    delayed_scales,
    dequant,
    e4m3,
    figure_base,
    figure_frac,
    figure_int,
    figure_matrix,
    figure_p3,
    figure_pct,
    figure_readouts,
    figure_stats,
    fp8_matmul,
    mx_scale,
    quant_fp8,
    scale_of,
)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TORCH = torch.__version__.split('+')[0]
BAD_INTS = (0, -1, 1.5, float('nan'), float('inf'), True, np.True_, '2')
BAD_AMAX = (-1e-300, -1, float('nan'), float('inf'), float('-inf'), True, '1')


def _read(rel):
    with open(os.path.join(ROOT, rel), encoding='utf-8') as f:
        return f.read()


def _load(rel, name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def grid():
    """E4M3 的 127 个非负有限值，按编码排（编码 = 指数位 · 8 + 尾数位，127 是 NaN）"""
    out = []
    for code in range(127):
        e, m = divmod(code, 8)
        out.append(m * 2.0 ** -9 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7))
    return np.array(out)


def torch_e4m3(v):
    """torch 的转换：先转成 float32，截到 ±448，再转 float8_e4m3fn、转回来（两个版本一样）"""
    t = torch.tensor(np.asarray(v, dtype=np.float32))
    return t.clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).double().numpy()


def test_e4m3_rounds_to_the_grid_ties_to_even_and_saturates():
    g = grid()
    assert g[-1] == 448 and g[8] == 2 ** -6 and g[1] == 2 ** -9 and len(set(g)) == 127 and (np.diff(g) > 0).all()
    assert np.array_equal(e4m3(g), g) and np.array_equal(e4m3(-g), -g)
    mid = (g[:-1] + g[1:]) / 2
    # 恰在中间：取编码为偶数（尾数位为偶）的一边；稍大稍小各取近的一边
    even = np.where(np.arange(126) % 2 == 0, g[:-1], g[1:])
    assert np.array_equal(e4m3(mid), even) and np.array_equal(e4m3(-mid), -even)
    assert np.array_equal(e4m3(mid * (1 - 2 ** -40)), g[:-1]) and np.array_equal(e4m3(mid * (1 + 2 ** -40)), g[1:])
    assert e4m3(2 ** -10) == 0 and e4m3(1.5 * 2 ** -9) == 2 ** -8 and e4m3(3 * 2 ** -11) == 2 ** -9 and e4m3(0.3) == 0.3125
    # 超过 448 的截到 448，464 恰在 448 和（表示不了的）480 中间也取 448；无穷也截到 ±448
    assert e4m3([449, 464, 465, 480, 1e6, math.inf, -500, -math.inf]).tolist() == [448] * 6 + [-448] * 2
    assert math.copysign(1, e4m3(-2 ** -11)) == -1 and e4m3(0) == 0
    # src/lib/low-bit.ts 的单元测试里 e4m3 的每一条
    unit = _read('tests/unit/low-bit.test.tsx')
    cases = re.findall(r'expect\(e4m3\(([^()]*)\)\)\.toBe\(([^()]*)\);', unit)
    assert len(cases) == 15

    def ev(s):
        ops = {ast.Pow: operator.pow, ast.Mult: operator.mul, ast.Sub: operator.sub, ast.Add: operator.add}

        def go(n):
            if isinstance(n, ast.Constant):
                return n.value
            if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
                return -go(n.operand)
            return ops[type(n.op)](go(n.left), go(n.right))

        return go(ast.parse(s, mode='eval').body)

    for a, b in cases:
        assert e4m3(ev(a)) == ev(b), a


def test_e4m3_equals_the_clipped_torch_cast_on_both_versions():
    g = grid()
    mid = (g[:-1] + g[1:]) / 2
    rng = np.random.default_rng(0)
    rand = rng.standard_normal(20000) * 2.0 ** rng.integers(-14, 12, 20000)
    for v in (g, -g, mid, -mid, np.nextafter(mid, 0), np.nextafter(mid, 1e9), rand, [480, 1e30, -1e30, 0.0]):
        v32 = np.asarray(v, dtype=np.float32).astype(np.float64)
        got, want = e4m3(v32), torch_e4m3(v32)
        assert not np.isnan(want).any()
        assert np.array_equal(got, want)


def test_torch_unclipped_double_rounded_and_e8m0_casts_are_only_read():
    big = torch.tensor([465.0, 480.0, 1e4, math.inf, -500.0])
    raw = big.to(torch.float8_e4m3fn).float().tolist()
    if TORCH == '2.12.0':
        assert all(math.isnan(v) for v in raw)
    else:
        assert TORCH == '2.15.0' and raw == [448, 448, 448, 448, -448]
    # float64 先舍入到 float32：1.0625 + 2^−30 在 float32 里就是 1.0625，恰在 1 和 1.125 中间，取 1；精确舍入是 1.125
    v = 1.0625 + 2 ** -30
    assert torch.tensor([v], dtype=torch.float64).to(torch.float8_e4m3fn).double().item() == 1.0
    assert e4m3(v) == 1.125 and e4m3(np.float32(v)) == 1.0
    # E5M2 超过 57344 变成无穷，不截
    assert torch.tensor([61440.0]).to(torch.float8_e5m2).float().item() == math.inf
    # float8_e8m0fnu 就近取 2 的幂（1.5·2^e 起往上取）、丢掉符号、0 变成 2^−127；微缩放要的是向上取，所以自己算指数
    e8 = torch.tensor([3.0, 0.75, 1.4999, -3.0, 0.0, 300 / 448]).to(torch.float8_e8m0fnu).float().tolist()
    assert e8 == [4, 1, 1, 4, 2 ** -127, 0.5]
    assert mx_scale(300) == 1.0 and 300 / 0.5 > E4M3_MAX


def test_block_shapes_and_their_guards():
    assert [block_shape(g, 300, 290) for g in GRANS] == [(300, 290), (1, 128), (128, 128), (1, 32)]
    assert block_shape('tensor', 1, 1) == (1, 1)
    for g in ('row', 'TILE', None, 1, np.array('tile')):  # 0 维数组和 'tile' 相等，但不是字符串
        with pytest.raises(ValueError, match=re.escape(f'the granularity is tensor, tile, block or mx, got {_js(g)}')):
            block_shape(g, 2, 2)
    for bad in BAD_INTS:
        with pytest.raises(ValueError, match=re.escape(f'the shape must be positive integers, got {_js(bad)} × 1')):
            block_shape('tile', bad, 1)
        with pytest.raises(ValueError, match=re.escape(f'the shape must be positive integers, got 1 × {_js(bad)}')):
            block_shape('tile', 1, bad)


def test_scales_per_tensor_and_microscaling():
    rng = np.random.default_rng(1)
    for a in [*rng.random(200) * 10.0 ** rng.integers(-30, 30, 200), 448, 1e-300, 5e-324]:
        assert scale_of(a) == a / 448 and scale_of(np.float64(a)) == a / 448
        s = mx_scale(a)
        m, e = math.frexp(s)
        assert m == 0.5 and 2 ** -127 <= s <= 2 ** 127
        # 向上取的 2 的幂：a/s 不超过 448，但比 224 大（除非碰到 2^−127 的下限）
        assert a / s <= 448 and (a / s > 224 or s == 2 ** -127)
    assert scale_of(448) == 1 and scale_of(0) == 1 and scale_of(1) == 1 / 448
    # amax/448 恰好是 2 的幂时就是它自己，稍大一点就是下一个
    for k in range(-127, 128, 9):
        assert mx_scale(448 * 2.0 ** k) == 2.0 ** k
        assert mx_scale(448 * 2.0 ** k * (1 + 2 ** -52)) == 2.0 ** min(127, k + 1)
    assert mx_scale(448 * 2.0 ** 127) == 2.0 ** 127 and mx_scale(1e300) == 2.0 ** 127
    assert mx_scale(448 * 2.0 ** -127) == 2.0 ** -127 and mx_scale(448 * 2.0 ** -128) == 2.0 ** -127
    assert mx_scale(448 * 2.0 ** -126 * 0.75) == 2.0 ** -126 and mx_scale(0) == 2.0 ** -127 and mx_scale(5e-324) == 2.0 ** -127
    assert mx_scale(2000) == 8 and mx_scale(2) == 2 ** -7 and mx_scale(448) == 1 and mx_scale(449) == 2
    for fn in (scale_of, mx_scale):
        for bad in BAD_AMAX:
            with pytest.raises(ValueError, match=re.escape(f'amax must be a finite number >= 0, got {_js(bad)}')):
                fn(bad)


def _blocks(rows, cols, br, bc):
    """测试里按下标另算的块：第 (a, b) 块是 [a·br, min((a + 1)·br, rows)) × [b·bc, min((b + 1)·bc, cols))"""
    for a in range(math.ceil(rows / br)):
        for b in range(math.ceil(cols / bc)):
            yield a, b, slice(a * br, min((a + 1) * br, rows)), slice(b * bc, min((b + 1) * bc, cols))


def test_quant_fp8_block_by_block_with_smaller_blocks_at_the_edges():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((300, 290)) * rng.choice([1, 1, 1, 50], (300, 290))
    x[7, 140] = 0  # 有一个 0
    x0 = x.copy()
    shapes = {'tensor': (1, 1), 'tile': (300, 3), 'block': (3, 3), 'mx': (300, 10)}
    for g in GRANS:
        q, s = quant_fp8(x, g)
        assert s.shape == shapes[g] and q.shape == x.shape and q.dtype == np.float64
        br, bc = block_shape(g, 300, 290)
        for a, b, ri, ci in _blocks(300, 290, br, bc):
            amax = np.abs(x[ri, ci]).max()
            want = mx_scale(amax) if g == 'mx' else amax / 448
            assert s[a, b] == want
            assert np.array_equal(q[ri, ci], e4m3(x[ri, ci] / want))
            # 前三种粒度块里最大的值落到 ±448；微缩放的 amax/γ 在 (224, 448] 里，舍入后在 [224, 448] 里
            top = np.abs(q[ri, ci]).max()
            assert top == 448 if g != "mx" else 224 <= top <= 448
        full = np.empty_like(x)
        for a, b, ri, ci in _blocks(300, 290, br, bc):
            full[ri, ci] = s[a, b]
        assert np.array_equal(dequant(q, s, g), q * full)
    assert np.array_equal(x, x0)
    # 一块全是 0：scale 取 1（微缩放取 2^−127），量化完还是 0
    q, s = quant_fp8(np.zeros((2, 40)), 'mx')
    assert (s == 2 ** -127).all() and (q == 0).all()
    assert quant_fp8(np.zeros((1, 1)), 'tile')[1].tolist() == [[1.0]]
    # 整数的输入也收，结果是 float64
    q, s = quant_fp8(np.array([[448, -224]]), 'tensor')
    assert q.tolist() == [[448, -224]] and s.tolist() == [[1.0]]


def test_quant_fp8_guards():
    for bad in (np.zeros(3), np.zeros((0, 3)), np.zeros((3, 0)), np.zeros((2, 2, 2)), [['a']], np.array([[True]])):
        with pytest.raises(ValueError, match=re.escape(f'x must be a 2-D array of real numbers with at least one row and one column, got shape {np.asarray(bad).shape}')):
            quant_fp8(bad, 'tile')
    for bad in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match=re.escape(f'x must be finite, got {_js(bad)}')):
            quant_fp8([[1.0, bad]], 'tensor')
    with pytest.raises(ValueError, match='the granularity is tensor, tile, block or mx, got col'):
        quant_fp8([[1.0]], 'col')
    assert quant_fp8([[1.0]], 'tensor')[0].tolist() == [[448.0]]


def test_the_figure_data_orders_the_granularities():
    # 从 100 倍起：平均误差和变成 0 的个数都是逐张量 > 128×128 > 1×128 > 微缩放；倍数越大误差越大
    for i in range(2, 6):
        by = figure_stats(i)['by']
        for key in ('err', 'zero'):
            assert by['tensor'][key] > by['block'][key] > by['tile'][key] > by['mx'][key]
    for g in GRANS:
        errs = [figure_stats(i)['by'][g]['err'] for i in range(6)]
        assert errs == sorted(errs) and len(set(errs)) == 6
    # 1 倍时四种都在 2.24% 到 2.26%，就是 3 位尾数本身的舍入误差
    assert [figure_readouts(0)['by'][g]['err'] for g in GRANS] == ['2.26%', '2.24%', '2.26%', '2.25%']


def test_fp8_matmul_is_exact_on_grid_data():
    rng = np.random.default_rng(3)
    for m, k, n in ((5, 300, 200), (1, 1, 1), (3, 128, 128), (2, 129, 257)):
        # 每个 1×128 和 128×128 的块里都有一个 ±14，scale 是 14/448 = 2^−5；|x| ≤ 14 的整数乘 32 还在网格上，所以量化不丢东西
        x = rng.integers(-14, 15, (m, k)).astype(float)
        w = rng.integers(-14, 15, (k, n)).astype(float)
        x[:, ::128] = 14
        w[::128, ::128] = -14
        y = fp8_matmul(x, w)
        assert y.dtype == np.float32 and y.shape == (m, n)
        # 乘积的和不超过 14 · 14 · 300 < 2^24，float32 存得下，累加也精确
        assert np.array_equal(y, x @ w)
    assert quant_fp8(x, 'tile')[1].min() == 2 ** -5 and quant_fp8(w, 'block')[1].max() == 2 ** -5
    with pytest.raises(ValueError, match=re.escape('the inner dimensions must match, got 2 × 3 and 2 × 3')):
        fp8_matmul(np.ones((2, 3)), np.ones((2, 3)))
    with pytest.raises(ValueError, match=re.escape('w must be finite, got NaN')):
        fp8_matmul(np.ones((1, 1)), [[math.nan]])
    with pytest.raises(ValueError, match=re.escape('w must be a 2-D array of real numbers with at least one row and one column, got shape (3,)')):
        fp8_matmul(np.ones((1, 3)), np.ones(3))


def test_fp8_matmul_matches_an_elementwise_reference_bit_for_bit():
    rng = np.random.default_rng(4)
    for m, k, n in ((4, 300, 140), (3, 256, 128), (2, 77, 3)):
        x = rng.standard_normal((m, k)) * rng.choice([1, 1, 1, 300], (m, k))
        w = rng.standard_normal((k, n)) * 0.02
        x0, w0 = x.copy(), w.copy()
        y = fp8_matmul(x, w)
        assert np.array_equal(x, x0) and np.array_equal(w, w0)
        # 测试里另写一遍：X 每行每 128 列一个 scale，W 每 128 × 128 一个；段内的乘加精确（网格值），乘上两边的 scale，转 float32，按段的次序加
        ref = np.zeros((m, n), dtype=np.float32)
        for c in range(math.ceil(k / 128)):
            cols = slice(128 * c, min(128 * (c + 1), k))
            for i in range(m):
                sx = np.abs(x[i, cols]).max() / 448
                qx = e4m3(x[i, cols] / sx)
                for b in range(math.ceil(n / 128)):
                    outs = slice(128 * b, min(128 * (b + 1), n))
                    sw = np.abs(w[cols, outs]).max() / 448
                    qw = e4m3(w[cols, outs] / sw)
                    for jj, j in enumerate(range(outs.start, outs.stop)):
                        part = sum(qx[t] * qw[t, jj] for t in range(len(qx)))
                        ref[i, j] = np.float32(ref[i, j] + np.float32(part * (sx * sw)))
        assert np.array_equal(y, ref)
    # 和不量化的 X W 比：误差来自 FP8 的舍入，相对的 Frobenius 误差在 1% 到 10% 之间（这组数据上）
    rel = np.linalg.norm(y - x @ w) / np.linalg.norm(x @ w)
    assert 0.01 < rel < 0.1


def test_delayed_scaling_window_and_a_sudden_amax_jump():
    # amax 平常是 1.75（γ = 2^−8），第 2 步突然是 112（γ = 1/4）；窗口 3：第 3、4、5 步还记着 112，第 6 步就忘了
    am = [1.75, 1.75, 112.0, 1.75, 1.75, 1.75, 1.75, 1.75]
    assert delayed_scales(am, 3) == [2 ** -8, 2 ** -8, 2 ** -8, 0.25, 0.25, 0.25, 2 ** -8, 2 ** -8]
    assert delayed_scales(am, 1) == [2 ** -8, 2 ** -8, 2 ** -8, 0.25, 2 ** -8, 2 ** -8, 2 ** -8, 2 ** -8]
    assert delayed_scales(am, 1024) == [2 ** -8] * 3 + [0.25] * 5
    assert current_scales(am) == [2 ** -8, 2 ** -8, 0.25] + [2 ** -8] * 5
    # 第 2 步：delayed scaling 用 γ = 2^−8，112/γ 截到 448，112 变成 1.75；current scaling 不截
    g_d, g_c = delayed_scales(am, 3)[2], current_scales(am)[2]
    assert e4m3(112 / g_d) * g_d == 1.75 and e4m3(112 / g_c) * g_c == 112
    # 第 3 步起正常的值用着大 64 倍的 γ：|x| ≤ γ · 2^−10 的变成 0
    assert e4m3(2 ** -12 / 0.25) == 0 and e4m3(2 ** -12 / 2 ** -8) != 0
    # 第 0 步没有历史，用它自己的；不改调用者的列表
    assert delayed_scales([112.0, 1.75], 4) == [0.25, 0.25] and am[2] == 112.0 and len(am) == 8
    assert delayed_scales(np.array([0.0, 448.0]), 2) == [1.0, 1.0]
    for bad in BAD_INTS:
        with pytest.raises(ValueError, match=re.escape(f'the history length must be a positive integer, got {_js(bad)}')):
            delayed_scales(am, bad)
    with pytest.raises(ValueError, match='at least one step, got 0'):
        delayed_scales([], 1)
    for bad in BAD_AMAX:
        with pytest.raises(ValueError, match=re.escape(f'amax must be a finite number >= 0, got {_js(bad)}')):
            delayed_scales([1.0, bad], 1)


def test_the_calc_answer_numbers():
    # 计算题（示意）：256 × 256，每个 1×32 组的第一个通道是 2，其余是 0.01；token 0 的第 20 个通道是离群值 2,000
    x = np.full((256, 256), 0.01)
    x[:, ::32] = 2.0
    x[0, 20] = 2000.0
    got = {}
    for g in GRANS:
        q, s = quant_fp8(x, g)
        xh = dequant(q, s, g)
        got[g] = (s.size, s.flat[0], xh[0, 20], xh[0, 1], xh[200, 201], xh[0, 0], xh[200, 192])
        br, bc = block_shape(g, 256, 256)
        # 和离群值共用一个 scale 的值：65,536、128、16,384、32 个
        assert br * bc == {'tensor': 65536, 'tile': 128, 'block': 16384, 'mx': 32}[g]
    gam = 2000 / 448
    assert got['tensor'] == (1, gam, 2000.0, 2 ** -9 * gam, 2 ** -9 * gam, 0.4375 * gam, 0.4375 * gam)
    assert got['tile'] == (512, gam, 2000.0, 2 ** -9 * gam, 2.25 * (2 / 448), 0.4375 * gam, 2.0)
    assert got['block'] == (4, gam, 2000.0, 2 ** -9 * gam, 2.25 * (2 / 448), 0.4375 * gam, 2.0)
    assert got['mx'] == (2048, 8.0, 2048.0, 2 ** -9 * 8, 1.25 * 2 ** -7, 2.0, 2.0)
    # 页面上的数（三位有效数字）
    p3 = lambda v: _prec3(v)
    assert [p3(gam), p3(2 ** -9 * gam), p3(gam / 1024), p3(0.4375 * gam), p3(2.25 * (2 / 448)), p3(2 / 448)] == ['4.46', '0.00872', '0.00436', '1.95', '0.0100', '0.00446']
    rel = lambda a, b: _prec3(abs(a - b) / b * 100)
    assert [rel(2 ** -9 * gam, 0.01), rel(0.4375 * gam, 2), rel(2.25 * (2 / 448), 0.01), rel(2048, 2000), rel(1 / 64, 0.01), rel(1.25 * 2 ** -7, 0.01)] == ['12.8', '2.34', '0.446', '2.40', '56.3', '2.34']
    assert 2000 / 8 == 250 and e4m3(250) == 256 and e4m3(0.01 / 8) == 2 ** -9
    # 绝对值不超过 γ · 2^−10 ≈ 0.00436 的值变成 0（0.0043 变成 0，0.0044 不会）
    assert e4m3(0.0043 / gam) == 0 and e4m3(0.0044 / gam) == 2 ** -9
    # 每个值摊的 scale 位数是 32/65536、32/128、32/16384、8/32；DeepSeek-V3 一个 7,168 维的 token，56 个 FP32 是 224 字节，微缩放 224 个 8 位也是 224 字节
    assert [figure_frac(b, n) for b, n in ((32, 65536), (32, 128), (32, 16384), (8, 32))] == ['1/2048', '1/4', '1/512', '1/4']
    assert (7168 // 128, 7168 // 128 * 4, 7168 // 32, 8 + 8 / 32) == (56, 224, 224, 8.25)


def test_the_handwrite_answer_code_matches_the_solution():
    mdx = _read('src/content/topics/distributed/fp8-training.mdx')
    q = mdx[mdx.index('  - id: fp8t-handwrite'):mdx.index('\npapers:')]
    code = textwrap.dedent(re.search(r'```python\n(.*?)\n *```', q, re.S).group(1))
    ns = {}
    exec(compile(code, 'fp8t-handwrite', 'exec'), ns)
    rng = np.random.default_rng(5)
    for m, k, n in ((4, 300, 140), (1, 128, 128), (3, 1, 5)):
        x = rng.standard_normal((m, k)) * rng.choice([1, 1, 1, 300], (m, k))
        w = rng.standard_normal((k, n)) * 0.02
        assert np.array_equal(ns['fp8_matmul'](x, w), fp8_matmul(x, w))
    am = [1.75, 1.75, 112.0, 1.75, 1.75, 1.75, 1.75]
    for window in (1, 3, 16):
        assert ns['delayed_scales'](am, window) == delayed_scales(am, window)
    g = grid()
    assert np.array_equal(ns['e4m3'](np.concatenate([g, (g[:-1] + g[1:]) / 2, [500.0, -1e9]])), e4m3(np.concatenate([g, (g[:-1] + g[1:]) / 2, [500.0, -1e9]])))


def test_fake_quant_fp8_and_mulberry32_loaded_by_path():
    af = _load('solutions/inference/activation_fp8_fp4.py', '_activation_fp8_fp4_for_fp8t_test')
    rng = np.random.default_rng(6)
    for top in (448.0, 448.0 * 2 ** -3, 448.0 * 2 ** 5):
        # γ 是 2 的幂时 x/γ 在 float32 和 float64 里一样，torch 的结果和这里的逐个相同
        x = (rng.standard_normal((16, 64)) * top / 8).astype(np.float32)
        x[3, 5] = top
        mine = dequant(*quant_fp8(x, 'tensor'), 'tensor')
        theirs = af.fake_quant_fp8(torch.from_numpy(x)).double().numpy()
        assert np.array_equal(mine, theirs)
    mb = _load('solutions/rl-basics/mulberry32.py', '_mulberry32_for_fp8t_test')
    r1, r2 = mb.mulberry32(1), f8._mulberry32(1)
    assert [r1() for _ in range(1000)] == [r2() for _ in range(1000)]
    b = figure_base()
    r = mb.mulberry32(1)
    assert b[0, :4].tolist() == [r() + r() + r() + r() - 2 for _ in range(4)]


def test_the_figure_twins_match_the_typescript():
    ts = _read('src/lib/fp8-scaling.ts')
    consts = dict(re.findall(r'^export const (F8_[A-Z]+) = (\d+);$', ts, re.M))
    assert {k: int(v) for k, v in consts.items()} == {'F8_T': 256, 'F8_C': 256, 'F8_SEED': 1, 'F8_OUT': 20, 'F8_INIT': 3}
    assert (f8.FIG_T, f8.FIG_C, f8.FIG_SEED, f8.FIG_OUT, f8.FIG_INIT) == (256, 256, 1, 20, 3)
    fs = re.search(r'^export const F8_FS: readonly number\[\] = \[([^\]]*)\];$', ts, re.M).group(1)
    assert tuple(int(v) for v in fs.split(',')) == FIG_FS
    bits = re.search(r'^export const F8_SCALE_BITS: Record<F8Gran, number> = \{ (.*) \};$', ts, re.M).group(1)
    assert dict((k, int(v)) for k, v in re.findall(r'(\w+): (\d+)', bits)) == f8.FIG_SCALE_BITS
    grans = re.search(r"^export const F8_GRANS: readonly F8Gran\[\] = \[(.*)\];$", ts, re.M).group(1)
    assert tuple(re.findall(r"'(\w+)'", grans)) == GRANS
    unit = _read('tests/unit/fp8-scaling.test.tsx')
    table = re.search(r'^const TABLE = `(.*?)`\.split', unit, re.S | re.M).group(1).split('\n')
    assert len(table) == 6

    def line(i):
        s, r = figure_stats(i), figure_readouts(i)
        rows = ' | '.join(f"{_js(s['by'][g]['err'])} {r['by'][g]['err']} {r['by'][g]['zero']} {r['by'][g]['share']} {r['by'][g]['scales']} {r['by'][g]['bits']}" for g in GRANS)
        return f"{r['f']} {r['n']} {_js(s['amax'])} {r['gamma']} | {rows}"

    assert [line(i) for i in range(6)] == table
    # 读数离舍入的中点都远：每个百分数和 γ 离最近的两个三位有效数字的中点不少于 0.5% 个末位
    for i in range(6):
        s = figure_stats(i)
        vals = [100 * s['by'][g][k] for g in GRANS for k in ('err',)] + [100 * s['by'][g]['zero'] / s['n'] for g in GRANS] + [s['gamma']]
        for v in vals:
            u = 10.0 ** (math.floor(math.log10(v)) - 2)
            frac = (v / u) % 1
            assert abs(frac - 0.5) > 0.005, (i, v)
    # 基础矩阵：前四个数、第 20 个通道最大的在第 99 行、整个矩阵最大的是第 55025 个，和单元测试钉的一样
    b = figure_base().ravel()
    assert b[:4].tolist() == [0.13830766920000315, 0.5830634029116482, 0.36467934236861765, -1.0553046201821417]
    assert abs(b[99 * 256 + 20]) == 1.6304401480592787 == np.abs(b[20::256]).max()
    assert int(np.abs(b).argmax()) == 55025 and abs(b[55025]) == 1.8573854572605342 and (b != 0).all()
    assert figure_matrix(5)[99, 20] == b[99 * 256 + 20] * 100000 and figure_matrix(5)[99, 21] == b[99 * 256 + 21]
    # 守卫的错误信息：每一条都原样出现在 TypeScript 里
    for msg in (
        'the granularity is tensor, tile, block or mx, got ${g}',
        'the setting is an integer from 0 to ${F8_FS.length - 1}, got ${i}',
        'amax must be a finite number >= 0, got ${amax}',
        'the shape must be positive integers, got ${rows} × ${cols}',
        'a ratio in [1e-8, 1], got ${r}',
        'a number in [1e-6, 999.5), got ${x}',
        'a non-negative safe integer, got ${n}',
        'the numerator is a non-negative integer, got ${num}',
        'the denominator is a positive integer, got ${den}',
    ):
        assert msg in ts, msg


def test_figure_guards_and_formatters_at_both_boundaries():
    for i in (0, 5):
        figure_matrix(i)
    for bad in (-1, 6, 0.5, math.nan, True, '1'):
        with pytest.raises(ValueError, match=re.escape(f'the setting is an integer from 0 to 5, got {_js(bad)}')):
            figure_matrix(bad)
        with pytest.raises(ValueError, match=re.escape(f'the setting is an integer from 0 to 5, got {_js(bad)}')):
            figure_stats(bad)
    assert figure_pct(1e-8) == '0.00000100%' and figure_pct(1) == '100%' and figure_pct(0.0225) == '2.25%'
    for bad in (0, 9.99e-9, 1.0000001, math.nan, True):
        with pytest.raises(ValueError, match=re.escape(f'a ratio in [1e-8, 1], got {_js(bad)}')):
            figure_pct(bad)
    assert figure_p3(1e-6) == '0.00000100' and figure_p3(999.4999) == '999' and figure_p3(9.996) == '10.0'
    for bad in (0, 9.99e-7, 999.5, 1000, math.nan, True):
        with pytest.raises(ValueError, match=re.escape(f'a number in [1e-6, 999.5), got {_js(bad)}')):
            figure_p3(bad)
    # JavaScript 的 toPrecision 按精确的十进制值舍入，恰在中间取大的一边（Python 的 '%.3g' 取偶）
    assert [_prec3(v) for v in (1.125, 2.675, 9.995, 0.0001125, 99.96, 0.0099996, 100, 12.5)] == ['1.13', '2.67', '9.99', '0.000112', '100', '0.0100', '100', '12.5']
    assert figure_int(0) == '0' and figure_int(65280) == '65,280' and figure_int(2 ** 53 - 1) == '9,007,199,254,740,991'
    for bad in (-1, 1.5, 2 ** 53, math.nan, True):
        with pytest.raises(ValueError, match=re.escape(f'a non-negative safe integer, got {_js(bad)}')):
            figure_int(bad)
    assert [figure_frac(0, 1), figure_frac(2, 1), figure_frac(32, 65536), figure_frac(6, 4)] == ['0', '2', '1/2048', '3/2']
    for bad in (-1, 1.5, True):
        with pytest.raises(ValueError, match=re.escape(f'the numerator is a non-negative integer, got {_js(bad)}')):
            figure_frac(bad, 2)
    for bad in (0, -1, 2.5, True):
        with pytest.raises(ValueError, match=re.escape(f'the denominator is a positive integer, got {_js(bad)}')):
            figure_frac(1, bad)
    assert [_js(v) for v in (math.nan, math.inf, -math.inf, 1e21, 1e-7, True, False, 2.0, 0.1, -0.0, 'x')] == ['NaN', 'Infinity', '-Infinity', '1e+21', '1e-7', 'true', 'false', '2', '0.1', '0', 'x']
````

- [ ] **Step 2: 跑 pytest，确认失败**

Run: `npm run test:py -- solutions/distributed/test_fp8_training.py`
Expected：收集时报 `ModuleNotFoundError: No module named 'fp8_training'`（`1 error`）。

- [ ] **Step 3: 解法**

新建 `solutions/distributed/fp8_training.py`：

```python
"""FP8 训练（fp8-training 的解法）：块缩放的 FP8 E4M3 量化、矩阵乘和 delayed scaling，NumPy，CPU 上算。

e4m3 自己按网格就近舍入（恰在中间取尾数偶的一边，超过 448 截到 448），不经过 torch 的 float8 类型，float64 的输入也是精确的一次舍入。
quant_fp8 按四种粒度逐块量化：逐张量（整个矩阵一个 scale）、1×128（每个 token 每 128 个通道一个，DeepSeek-V3 2412.19437 v2 §3.3.2 给激活的）、
128×128（DeepSeek-V3 给权重的）和微缩放 1×32（MXFP8，scale 照 2506.08027 v2 附录 A.1 把 amax/448 向上取到 2 的幂，2^−127 到 2^127）；
前三种的 scale γ = amax/448，一块全是 0 时取 1；γ 用 64 位浮点算（实际的 FP32 scale 不在这里模拟）。矩阵的边上不够一块的地方块小一些。
fp8_matmul 是 Y = XW：X 按 1×128、W 按 128×128 量化，沿内维每 128 个一段，段内的乘加精确算，乘上两边的 scale 再加进 FP32 的累加器
（本页的模型：Tensor Core 段内只有约 14 位的累加没有模拟）。delayed_scales 是 delayed scaling：第 t 步用前 window 步的 amax 的最大值。
FIG_* 和 figure_* 是图的孪生，和 src/lib/fp8-scaling.ts、tests/unit/fp8-scaling.test.tsx 的读数逐个对上，守卫和错误信息一样。
"""
import decimal
import math
import numbers

import numpy as np


def _num(x):
    """和 TypeScript 的 number 对应：int、float 和 NumPy 的数都算，bool 不算（np.True_ 不是 numbers.Real，也不算）"""
    return isinstance(x, numbers.Real) and not isinstance(x, bool)


def _js(x):
    """按 TypeScript 的 String(x) 打印（NaN、Infinity、2 而不是 2.0、true、字符串原样），错误信息和 src/lib/fp8-scaling.ts 的一样"""
    if isinstance(x, bool):
        return 'true' if x else 'false'
    if isinstance(x, str):
        return x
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


GRANS = ('tensor', 'tile', 'block', 'mx')


def _check_gran(g):
    if not (isinstance(g, str) and g in GRANS):
        raise ValueError(f'the granularity is tensor, tile, block or mx, got {_js(g)}')


def _check_amax(amax):
    if not (_num(amax) and math.isfinite(amax) and amax >= 0):
        raise ValueError(f'amax must be a finite number >= 0, got {_js(amax)}')


def _check_matrix(name, x):
    """一个不小于 1 × 1 的二维数组，每个值都是有限的实数；返回 float64 的数组（不改调用者的）"""
    a = np.asarray(x)
    if not (a.ndim == 2 and a.shape[0] > 0 and a.shape[1] > 0) or a.dtype.kind not in 'iuf':
        raise ValueError(f'{name} must be a 2-D array of real numbers with at least one row and one column, got shape {a.shape}')
    a = a.astype(np.float64)
    if not np.isfinite(a).all():
        raise ValueError(f'{name} must be finite, got {_js(float(a[~np.isfinite(a)][0]))}')
    return a


def _check_shape(g, rows, cols):
    _check_gran(g)
    if not (_int(rows) and rows > 0 and _int(cols) and cols > 0):
        raise ValueError(f'the shape must be positive integers, got {_js(rows)} × {_js(cols)}')


def _check_inner(x, w):
    x, w = _check_matrix('x', x), _check_matrix('w', w)
    if x.shape[1] != w.shape[0]:
        raise ValueError(f'the inner dimensions must match, got {x.shape[0]} × {x.shape[1]} and {w.shape[0]} × {w.shape[1]}')
    return x, w


def _check_history(amaxes, window):
    if not (_int(window) and window > 0):
        raise ValueError(f'the history length must be a positive integer, got {_js(window)}')
    amaxes = list(amaxes)
    if not amaxes:
        raise ValueError('at least one step, got 0')
    for a in amaxes:
        _check_amax(a)
    return [float(a) for a in amaxes]


# @region:main
E4M3_MAX = 448.0  # E4M3 最大的有限值（E5M2 是 57344）


def e4m3(v):
    # @step:1 就近舍入到 FP8 E4M3 的网格，恰在中间取尾数偶的一边，超过 448 截到 448；[2^e, 2^(e+1)) 里间隔 2^(e−3)，比 2^−6 小的次正规数间隔 2^−9
    v = np.asarray(v, dtype=np.float64)
    a = np.abs(v)
    e = np.frexp(a)[1] - 1                     # a 在 [2^e, 2^(e+1)) 里
    step = np.ldexp(1.0, np.maximum(e, -6) - 3)
    return np.copysign(np.minimum(np.round(a / step) * step, E4M3_MAX), v)


def block_shape(g, rows, cols):
    # @step:2 每种粒度一块的形状（行是 token，列是通道），逐张量是整个矩阵，1×128 是一个 token 的 128 个通道，128×128 给权重，微缩放 1×32
    _check_shape(g, rows, cols)
    return {
        'tensor': (rows, cols),  # @hl:tensor
        'tile': (1, 128),  # @hl:tile
        'block': (128, 128),  # @hl:block
        'mx': (1, 32),  # @hl:mx
    }[g]


def scale_of(amax):
    # @step:3 前三种粒度的 scale γ = amax/448，让这块最大的值落到 448；微缩放把 amax/448 向上取到 2 的幂（2506.08027 v2 附录 A.1），存 8 位的指数
    _check_amax(amax)
    return amax / E4M3_MAX if amax != 0 else 1.0     # 全是 0 的块随便取，量化完还是 0


def mx_scale(amax):
    _check_amax(amax)
    d = amax / E4M3_MAX
    if d == 0:
        return 2.0 ** -127
    m, e = math.frexp(d)                       # d = m·2^e，m 在 [0.5, 1)
    if m == 0.5:                               # d 恰好是 2 的幂时就取它自己
        e -= 1
    # ⚠️ 向上取，这块最大的值除以 scale 以后不超过 448；向下取（2310.10537 v3 的算法 1）时可能超过 448，被截掉
    return 2.0 ** min(127, max(-127, e))


def quant_fp8(x, g):
    # @step:4 逐块求 amax、算 scale，x/γ 舍入到 E4M3；返回网格上的值 q 和每块的 scale，x̂ = γ·q。矩阵的边上不够一块的地方块小一些
    x = _check_matrix('x', x)
    rows, cols = x.shape
    br, bc = block_shape(g, rows, cols)
    q = np.empty_like(x)
    scales = np.empty((-(-rows // br), -(-cols // bc)))
    for bi, i in enumerate(range(0, rows, br)):
        for bj, j in enumerate(range(0, cols, bc)):
            blk = x[i:i + br, j:j + bc]
            amax = np.abs(blk).max()
            s = mx_scale(amax) if g == 'mx' else scale_of(amax)
            scales[bi, bj] = s
            q[i:i + br, j:j + bc] = e4m3(blk / s)
    return q, scales


def dequant(q, scales, g):
    br, bc = block_shape(g, *q.shape)
    return q * np.repeat(np.repeat(scales, br, 0), bc, 1)[:q.shape[0], :q.shape[1]]


def fp8_matmul(x, w):
    # @step:5 Y = XW，X 按 1×128、W 按 128×128 量化；沿内维每 128 个一段，段内是网格值的乘加，乘上 X 和 W 两边的 scale，再加进 FP32 的累加器
    x, w = _check_inner(x, w)
    qx, sx = quant_fp8(x, 'tile')
    qw, sw = quant_fp8(w, 'block')
    acc = np.zeros((x.shape[0], w.shape[1]), dtype=np.float32)
    for c in range(sx.shape[1]):  # 内维的第 c 段：X 的第 c 列、W 的第 c 行 scale
        # 💡 网格值是 2^−9 的整数倍、绝对值不超过 448，128 个乘积的和是 2^−18 的整数倍、小于 2^25，float64 存得下，怎么加都精确
        part = qx[:, 128 * c:128 * (c + 1)] @ qw[128 * c:128 * (c + 1)]
        scale = np.outer(sx[:, c], np.repeat(sw[c], 128)[:w.shape[1]])
        acc += (part * scale).astype(np.float32)
    return acc


def delayed_scales(amaxes, window):
    # @step:6 delayed scaling 第 t 步的 scale 用前 window 步（不含这一步）amax 的最大值，这一步的 amax 用完才记进历史；第 0 步没有历史，用它自己的
    amaxes = _check_history(amaxes, window)
    out = []
    for t, a in enumerate(amaxes):
        out.append(scale_of(max(amaxes[max(0, t - window):t] or [a])))
    return out


def current_scales(amaxes):
    # 每一步用这一步自己的 amax（DeepSeek-V3 的 online quantization，TE 的 current scaling）
    return [scale_of(a) for a in amaxes]
# @endregion


# ---- 图的孪生（src/lib/fp8-scaling.ts）----
FIG_T = 256
FIG_C = 256
FIG_SEED = 1
FIG_OUT = 20
FIG_FS = (1, 10, 100, 1000, 10000, 100000)
FIG_INIT = 3
FIG_SCALE_BITS = {'tensor': 32, 'tile': 32, 'block': 32, 'mx': 8}
_MASK = 0xFFFFFFFF


def _mulberry32(seed):
    """和 src/lib/mulberry32.ts 逐位相同（solutions/rl-basics/mulberry32.py 的同一个算法；测试按文件路径载入那份对照）"""
    state = seed & _MASK

    def next_float():
        nonlocal state
        state = (state + 0x6D2B79F5) & _MASK
        t = ((state ^ (state >> 15)) * (state | 1)) & _MASK
        t = ((t + (((t ^ (t >> 7)) * (t | 61)) & _MASK)) & _MASK) ^ t
        return ((t ^ (t >> 14)) & _MASK) / 4294967296

    return next_float


def _check_i(i):
    if not (_int(i) and 0 <= i < len(FIG_FS)):
        raise ValueError(f'the setting is an integer from 0 to {len(FIG_FS) - 1}, got {_js(i)}')


_BASE = []


def figure_base():
    """没乘倍数的 X（256 × 256）：每个值是 mulberry32（种子 1）的四个均匀数之和减 2，按行一个一个取（算一次存起来，返回副本）"""
    if not _BASE:
        r = _mulberry32(FIG_SEED)
        _BASE.append(np.array([r() + r() + r() + r() - 2 for _ in range(FIG_T * FIG_C)]).reshape(FIG_T, FIG_C))
    return _BASE[0].copy()


def figure_matrix(i):
    """第 i 档的 X：第 20 个通道（列）乘上 FIG_FS[i]"""
    _check_i(i)
    x = figure_base()
    x[:, FIG_OUT] *= FIG_FS[i]
    return x


_STATS = {}


def figure_stats(i):
    """第 i 档四种粒度的读数：离群通道以外 65,280 个值的平均相对误差（按行、行内按列一个一个加，和 TypeScript 的次序一样）、变成 0 的个数、scale 的个数"""
    x = figure_matrix(i)
    if i in _STATS:
        return _STATS[i]
    keep = np.ones(x.shape, dtype=bool)
    keep[:, FIG_OUT] = False
    amax = float(np.abs(x).max())
    by = {}
    for g in GRANS:
        q, scales = quant_fp8(x, g)
        xh = dequant(q, scales, g)
        total = 0.0
        for r in (np.abs(xh - x) / np.abs(x))[keep].tolist():
            total += r
        n = int(keep.sum())
        by[g] = {'err': total / n, 'zero': int((xh[keep] == 0).sum()), 'scales': int(scales.size)}
    _STATS[i] = {'n': n, 'amax': amax, 'gamma': scale_of(amax), 'by': by}
    return _STATS[i]


def _prec3(x):
    """JavaScript 的 x.toPrecision(3)（只用在不写成指数的范围里）：按 x 精确的十进制值舍入，恰在中间时取大的一边"""
    d = decimal.Decimal(float(x))
    e = d.adjusted()
    q = d.quantize(decimal.Decimal(1).scaleb(e - 2), rounding=decimal.ROUND_HALF_UP)
    if q.adjusted() > e:                       # 舍入进了一位，比如 9.995 → 10.0
        q = d.quantize(decimal.Decimal(1).scaleb(e - 1), rounding=decimal.ROUND_HALF_UP)
    return f'{q:f}'


def figure_pct(r):
    """三位有效数字的百分数；只收 [1e-8, 1]"""
    if not (_num(r) and 1e-8 <= r <= 1):
        raise ValueError(f'a ratio in [1e-8, 1], got {_js(r)}')
    return _prec3(100 * r) + '%'


def figure_p3(x):
    """三位有效数字；只收 [1e-6, 999.5)"""
    if not (_num(x) and 1e-6 <= x < 999.5):
        raise ValueError(f'a number in [1e-6, 999.5), got {_js(x)}')
    return _prec3(x)


def figure_int(n):
    """非负整数，每三位一个逗号；只收 2^53 − 1 以内的（JavaScript 的 safe integer）"""
    if not (_int(n) and 0 <= n <= 2 ** 53 - 1):
        raise ValueError(f'a non-negative safe integer, got {_js(n)}')
    return f'{int(n):,}'


def figure_frac(num, den):
    """约分后的分数（分母是 1 时只写分子）"""
    if not (_int(num) and num >= 0):
        raise ValueError(f'the numerator is a non-negative integer, got {_js(num)}')
    if not (_int(den) and den > 0):
        raise ValueError(f'the denominator is a positive integer, got {_js(den)}')
    g = math.gcd(int(num), int(den))
    return str(int(num) // g) if int(den) // g == 1 else f'{int(num) // g}/{int(den) // g}'


def figure_readouts(i):
    """第 i 档的读数，和 f8Readouts 的一样：倍数、参与平均的个数、逐张量的 γ，每种粒度的误差、变成 0 的个数和比例、scale 的个数、每个值摊的 scale 位数"""
    st = figure_stats(i)
    by = {}
    for g in GRANS:
        s = st['by'][g]
        by[g] = {
            'err': figure_pct(s['err']),
            'zero': figure_int(s['zero']),
            'share': figure_pct(s['zero'] / st['n']),
            'scales': figure_int(s['scales']),
            'bits': figure_frac(s['scales'] * FIG_SCALE_BITS[g], FIG_T * FIG_C),
        }
    return {'f': figure_int(FIG_FS[i]), 'n': figure_int(st['n']), 'gamma': figure_p3(st['gamma']), 'by': by}
```

`e4m3` 不经过 `torch` 的 float8 类型：`np.frexp` 取指数，正规数的间隔是所在的 2 的幂的 1/8，比 $2^{-6}$ 小的按次正规数的 $2^{-9}$，`np.round` 恰在中间时取偶数，超过 448 截到 448。`torch` 2.12.0 和 2.15.0 都把 float64 先舍入到 float32 再转 `float8_e4m3fn`（1.0625 加 $2^{-30}$ 得到 1，精确的舍入是 1.125），所以测试拿它比的时候输入先转成 float32；不截就转时两个版本不同（2.12.0 超过 464 的数和无穷变成 NaN，2.15.0 截到 ±448），测试只读出来记下，不依赖。微缩放的 scale 照 2506.08027 v2 附录 A.1 把 amax/448 向上取到 2 的幂（低于 $2^{-127}$ 时取 $2^{-127}$），用 `math.frexp` 从位上精确算，不用 `log2`。`fp8_matmul` 不模拟 Tensor Core 约 14 位的累加：一段 128 个网格值的乘积都是 $2^{-18}$ 的整数倍、和的绝对值小于 $2^{25}$，float64 存得下，怎么加都精确，再乘上两边的 scale、转成 float32 加进累加器（本页的模型）。delayed scaling 第 $t$ 步用前 `window` 步（不含这一步）amax 的最大值，第 0 步没有历史用它自己的；current scaling 每一步用这一步的。图的孪生自己带一份 `mulberry32`，误差按行、行内按列一个一个加（Python 3.12 起 `sum()` 对浮点数做补偿求和，和 TypeScript 的次序不一样，所以写成循环），`_prec3` 照 JavaScript 的 `toPrecision(3)` 按精确的十进制值舍入。

- [ ] **Step 4: 跑 pytest，确认通过**

Run: `npm run test:py -- solutions/distributed/test_fp8_training.py -k "not handwrite"`，再用 `/private/tmp/p8d-t215/bin/python -m pytest solutions/distributed/test_fp8_training.py -k "not handwrite"` 跑一次（没有这个 venv 就跳过）
Expected：两次都是 `15 passed, 1 deselected`（`torch` 2.12.0 和 2.15.0）。读页面的那一个测试（`test_the_handwrite_answer_code_matches_the_solution`）要等 Step 8 建了页面才过；Step 8 以后再跑全部。跑完 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/distributed/test_fp8_training.py -o addopts= -q`，再用 `/private/tmp/p8d-t215/bin/python -m pytest solutions/distributed/test_fp8_training.py -o addopts= -q` 跑一次，看到失败后恢复（先 `cp solutions/distributed/fp8_training.py .superpowers/sdd/15c-logs/task-2/fp8_training.py.bak`，看完 `cp` 回来，再 `cmp`；每次跑之前清掉 `__pycache__`）。这一步在 Step 8 之后做（有几条要读页面）：

`solutions/distributed/fp8_training.py`：

1. `E4M3_MAX = 448.0` 改成 `E4M3_MAX = 57344.0`（E5M2 的最大值）：`13 failed`
2. `return amax / E4M3_MAX if amax != 0 else 1.0` 改成 `return E4M3_MAX / amax if amax != 0 else 1.0`（scale 写成 448/amax）：`11 failed`
3. `return amax / E4M3_MAX if amax != 0 else 1.0` 改成 `return amax / E4M3_MAX if amax != 0 else 0.0`（全是 0 的块 scale 取 0）：`3 failed`
4. `np.minimum(np.round(a / step) * step, E4M3_MAX)` 改成 `np.minimum(np.floor(a / step) * step, E4M3_MAX)`（向下取）：`9 failed`
5. `np.minimum(np.round(a / step) * step, E4M3_MAX)` 改成 `np.minimum(np.floor(a / step + 0.5) * step, E4M3_MAX)`（恰在中间时向上取）：`5 failed`
6. `np.maximum(e, -6) - 3` 改成 `np.maximum(e, -7) - 3`（次正规数的间隔 2^-10）：`7 failed`
7. `np.maximum(e, -6) - 3` 改成 `np.maximum(e, -6) - 2`（2 位尾数）：`9 failed`
8. `np.minimum(np.round(a / step) * step, E4M3_MAX)` 改成 `np.round(a / step) * step`（不截到 448）：`4 failed`
9. `return np.copysign(np.minimum(np.round(a / step) * step, E4M3_MAX), v)` 改成 `return np.minimum(np.round(a / step) * step, E4M3_MAX)`（丢掉符号）：`9 failed`
10. `'tensor': (rows, cols),` 改成 `'tensor': (rows, 128),`（逐张量只切行）：`5 failed`
11. `'tile': (1, 128),` 改成 `'tile': (128, 1),`（1×128 沿 token 切）：`8 failed`
12. `'block': (128, 128),` 改成 `'block': (128, 64),`（128×64）：`7 failed`
13. `'mx': (1, 32),` 改成 `'mx': (1, 16),`（微缩放每 16 个）：`4 failed`
14. `        e -= 1\n` 改成 `        e -= 0\n`（2 的幂也再往上取一倍）：`1 failed`
15. `return 2.0 ** min(127, max(-127, e))` 改成 `return 2.0 ** min(127, max(-127, e - 1))`（向下取（算法 1 的方向））：`5 failed`
16. `max(-127, e)` 改成 `max(-126, e)`（下限 2^-126）：`1 failed`
17. `min(127, max` 改成 `min(126, max`（上限 2^126）：`1 failed`
18. `        return 2.0 ** -127\n` 改成 `        return 2.0 ** -126\n`（amax 是 0 时取 2^-126）：`2 failed`
19. `amax = np.abs(blk).max()` 改成 `amax = np.abs(x[i:i + br]).max()`（amax 取整几行）：`5 failed`
20. `scales = np.empty((-(-rows // br), -(-cols // bc)))` 改成 `scales = np.empty((max(1, rows // br), max(1, cols // bc)))`（块数向下取）：`4 failed`
21. `s = mx_scale(amax) if g == 'mx' else scale_of(amax)` 改成 `s = scale_of(amax)`（微缩放也用 amax/448）：`4 failed`
22. `q[i:i + br, j:j + bc] = e4m3(blk / s)` 改成 `q[i:i + br, j:j + bc] = e4m3(blk * s)`（乘 scale）：`9 failed`
23. `return q * np.repeat(np.repeat(scales, br, 0), bc, 1)[:q.shape[0], :q.shape[1]]` 改成 `return q * np.repeat(np.repeat(scales, bc, 0), br, 1)[:q.shape[0], :q.shape[1]]`（还原时行列的块长对调）：`5 failed`
24. `scale = np.outer(sx[:, c], np.repeat(sw[c], 128)[:w.shape[1]])` 改成 `scale = np.outer(np.ones_like(sx[:, c]), np.repeat(sw[c], 128)[:w.shape[1]])`（不乘 X 的 scale）：`3 failed`
25. `scale = np.outer(sx[:, c], np.repeat(sw[c], 128)[:w.shape[1]])` 改成 `scale = np.outer(sx[:, c], np.ones(w.shape[1]))`（不乘 W 的 scale）：`3 failed`
26. `qx, sx = quant_fp8(x, 'tile')` 改成 `qx, sx = quant_fp8(x, 'mx')`（X 按微缩放）：`3 failed`
27. `qw, sw = quant_fp8(w, 'block')` 改成 `qw, sw = quant_fp8(w, 'tensor')`（W 逐张量）：`3 failed`
28. `acc = np.zeros((x.shape[0], w.shape[1]), dtype=np.float32)` 改成 `acc = np.zeros((x.shape[0], w.shape[1]), dtype=np.float64)`（FP64 累加）：`3 failed`
29. `acc += (part * scale).astype(np.float32)` 改成 `acc += part * scale`（每段先不转 FP32）：`2 failed`
30. `acc += (part * scale).astype(np.float32)` 改成 `acc += (part * scale).astype(np.float16).astype(np.float32)`（每段转 FP16）：`3 failed`
31. `amaxes[max(0, t - window):t]` 改成 `amaxes[max(0, t - window - 1):t]`（窗口多一步）：`2 failed`
32. `amaxes[max(0, t - window):t]` 改成 `amaxes[max(0, t - window + 1):t + 1]`（窗口含这一步）：`2 failed`
33. `or [a])))` 改成 `or [1.0])))`（第 0 步用 1）：`2 failed`
34. `return [scale_of(a) for a in amaxes]` 改成 `return [scale_of(max(amaxes[:t + 1])) for t, a in enumerate(amaxes)]`（current scaling 用到这一步为止的最大值）：`1 failed`
35. `    a = a.astype(np.float64)\n    if not np.isfinite` 改成 `    a = a.astype(np.float64, copy=False)\n    np.abs(a, out=a)\n    if not np.isfinite`（改调用者的数组）：`5 failed`
36. `if not (isinstance(g, str) and g in GRANS):` 改成 `if not (g in GRANS):`（粒度不查类型）：`1 failed`
37. `and math.isfinite(amax) and amax >= 0):` 改成 `and amax >= 0):`（amax 不查有限）：`2 failed`
38. `and math.isfinite(amax) and amax >= 0):` 改成 `and math.isfinite(amax) and amax > 0):`（amax 不收 0）：`3 failed`
39. `a.ndim == 2 and a.shape[0] > 0 and a.shape[1] > 0` 改成 `a.ndim == 2 and a.shape[0] > 0`（收没有列的数组）：`1 failed`
40. `a.ndim == 2 and a.shape[0] > 0 and a.shape[1] > 0` 改成 `a.ndim >= 1 and a.shape[0] > 0 and a.shape[-1] > 0`（收一维数组）：`2 failed`
41. `or a.dtype.kind not in 'iuf':` 改成 `or a.dtype.kind not in 'iufb':`（收布尔数组）：`1 failed`
42. `    if not np.isfinite(a).all():\n` 改成 `    if not (~np.isnan(a)).all():\n`（收无穷）：`1 failed`
43. `if not (_int(rows) and rows > 0 and _int(cols) and cols > 0):` 改成 `if not (_int(rows) and rows >= 0 and _int(cols) and cols > 0):`（收 0 行）：`1 failed`
44. `if not (_int(rows) and rows > 0 and _int(cols) and cols > 0):` 改成 `if not (_num(rows) and rows > 0 and _int(cols) and cols > 0):`（收小数行数）：`1 failed`
45. `    if x.shape[1] != w.shape[0]:\n` 改成 `    if x.shape[1] < w.shape[0]:\n`（内维多的不报）：`1 failed`
46. `if not (_int(window) and window > 0):` 改成 `if not (_int(window) and window >= 0):`（收长度 0）：`1 failed`
47. `    if not amaxes:\n` 改成 `    if amaxes is None:\n`（收空的历史）：`1 failed`
48. `FIG_OUT = 20` 改成 `FIG_OUT = 21`（离群通道是第 21 个）：`2 failed`
49. `FIG_SEED = 1\n` 改成 `FIG_SEED = 2\n`（种子 2）：`3 failed`
50. `FIG_FS = (1, 10, 100, 1000, 10000, 100000)` 改成 `FIG_FS = (1, 10, 100, 1000, 10000, 99999)`（最后一档 99,999）：`1 failed`
51. `FIG_INIT = 3` 改成 `FIG_INIT = 2`（初值 100 倍）：`1 failed`
52. `FIG_SCALE_BITS = {'tensor': 32, 'tile': 32, 'block': 32, 'mx': 8}` 改成 `FIG_SCALE_BITS = {'tensor': 32, 'tile': 32, 'block': 32, 'mx': 32}`（微缩放的 scale 记 32 位）：`1 failed`
53. `[r() + r() + r() + r() - 2 for _ in range(FIG_T * FIG_C)]` 改成 `[r() + r() + r() - 1.5 for _ in range(FIG_T * FIG_C)]`（三个均匀数）：`3 failed`
54. `.reshape(FIG_T, FIG_C))` 改成 `.reshape(FIG_C, FIG_T).T)`（按列取）：`3 failed`
55. `        for r in (np.abs(xh - x) / np.abs(x))[keep].tolist():\n            total += r\n` 改成 `        total = float(np.sum((np.abs(xh - x) / np.abs(x))[keep]))\n`（成对求和）：`1 failed`
56. `        for r in (np.abs(xh - x) / np.abs(x))[keep].tolist():\n` 改成 `        for r in (np.abs(xh - x) / np.abs(x)).T[keep.T].tolist():\n`（按列的次序加）：`1 failed`
57. `keep[:, FIG_OUT] = False` 改成 `keep[FIG_OUT, :] = False`（去掉第 20 行）：`2 failed`
58. `'zero': int((xh[keep] == 0).sum())` 改成 `'zero': int((q[keep] == 0).sum()) + 1`（变成 0 的多数一个）：`1 failed`
59. `'share': figure_pct(s['zero'] / st['n']),` 改成 `'share': figure_pct(s['zero'] / (FIG_T * FIG_C)),`（比例按 65,536 算）：`1 failed`
60. `'gamma': figure_p3(st['gamma'])` 改成 `'gamma': figure_p3(st['amax'] / 448 * 1.01)`（γ 偏 1%（偏 0.1% 时三位有效数字看不出来））：`1 failed`
61. `rounding=decimal.ROUND_HALF_UP)\n    if q.adjusted()` 改成 `rounding=decimal.ROUND_HALF_EVEN)\n    if q.adjusted()`（恰在中间取偶数）：`2 failed`
62. `    if q.adjusted() > e:` 改成 `    if False:`（不处理进位）：`1 failed`
63. `1e-8 <= r <= 1):` 改成 `1e-8 <= r < 1):`（百分数不收 1）：`1 failed`
64. `1e-8 <= r <= 1):` 改成 `1e-8 < r <= 1):`（百分数不收 1e-8）：`1 failed`
65. `1e-6 <= x < 999.5):` 改成 `1e-6 <= x <= 999.5):`（收 999.5）：`1 failed`
66. `1e-6 <= x < 999.5):` 改成 `1e-6 < x < 999.5):`（不收 1e-6）：`1 failed`
67. `0 <= n <= 2 ** 53 - 1):` 改成 `0 <= n < 2 ** 53 - 1):`（不收 2^53 − 1）：`1 failed`
68. `0 <= n <= 2 ** 53 - 1):` 改成 `0 <= n <= 2 ** 53):`（收 2^53）：`1 failed`
69. `if not (_int(num) and num >= 0):` 改成 `if not (_int(num) and num > 0):`（分子不收 0）：`1 failed`
70. `if not (_int(den) and den > 0):` 改成 `if not (_int(den) and den >= 0):`（分母收 0）：`1 failed`
71. `return str(int(num) // g) if int(den) // g == 1 else` 改成 `return str(int(num) // g) if int(den) // g == 0 else`（分母是 1 时也写）：`1 failed`
72. `0 <= i < len(FIG_FS)):` 改成 `0 <= i <= len(FIG_FS)):`（收第 6 档）：`1 failed`
73. `if not (_int(i) and 0 <= i` 改成 `if not (_num(i) and 0 <= i`（收小数档）：`1 failed`
74. `GRANS = ('tensor', 'tile', 'block', 'mx')` 改成 `GRANS = ('tensor', 'block', 'tile', 'mx')`（粒度的次序）：`3 failed`
75. `    if math.isnan(x):\n        return 'NaN'\n` 改成 `    if math.isnan(x):\n        return 'nan'\n`（_js 打印 nan）：`2 failed`
76. `    elif -6 < n <= 0:` 改成 `    elif -7 < n <= 0:`（_js 在 1e-7 不写指数）：`1 failed`

以上 76 个在两个 Python 上（3.14.6 + torch 2.12.0，/private/tmp/p8d-t215 的 torch 2.15.0）各跑一遍，每个失败的个数两边相同，都被杀死。

前面是 `E4M3` 的舍入（最大值、舍入的方向、恰在中间、次正规数、尾数位数、截断、符号）、四种粒度的块形状、scale 和微缩放 scale 的方向与两端、逐块量化和还原、矩阵乘的两边 scale、粒度和累加器的精度、delayed scaling 的窗口和 current scaling，改调用者的数组；中间是每个守卫的拒绝一侧和接受一侧；后面是图的孪生（离群通道、种子、倍数、位数、底数的算法、求和的次序、变成 0 的个数和比例、$\gamma$）、格式化的两端、粒度的次序和 `_js`。两个 Python 上每一条失败的个数一样。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/fp8-training.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'distributed/fp8-training/';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const TITLE = '「FP8 与 FP4 训练：缩放粒度、DeepSeek-V3 的配方与 MXFP8 / NVFP4」那一页';
const SLIDER = '离群通道的倍数';
const WINDOW = ['2609.37852', '2611.03344', '2609.33591', '2611.12832', '2610.24343', '2607.04422', '2609.22870', '2607.26515'] as const;
const ANN = 'annotation[encoding="application/x-tex"]';
const KEYS = ['tensor', 'tile', 'block', 'mx'] as const;
type Key = (typeof KEYS)[number];
const NAMES: Record<Key, string> = { tensor: '逐张量', tile: '1×128', block: '128×128', mx: '微缩放 1×32' };
const KIND: Record<Key, string> = { tensor: 'FP32', tile: 'FP32', block: 'FP32', mx: '8 位，2 的幂' };
const SCALES: Record<Key, string> = { tensor: '1', tile: '512', block: '4', mx: '2,048' };
const BITS: Record<Key, string> = { tensor: '1/2048', tile: '1/4', block: '1/512', mx: '1/4' };
const LINES: Record<Key, string> = { tensor: "'tensor': (rows, cols),", tile: "'tile': (1, 128),", block: "'block': (128, 128),", mx: "'mx': (1, 32)," };
/** 六档：倍数、逐张量的 γ，每种粒度的平均误差、变成 0 的个数和占比（和 tests/unit/fp8-scaling.test.tsx 的表一样） */
const FS = ['1', '10', '100', '1,000', '10,000', '100,000'] as const;
const GAMMA = ['0.00415', '0.0364', '0.364', '3.64', '36.4', '364'] as const;
const READ: readonly Record<Key, readonly [string, string, string]>[] = [
  { tensor: ['2.26%', '1', '0.00153%'], tile: ['2.24%', '1', '0.00153%'], block: ['2.26%', '1', '0.00153%'], mx: ['2.25%', '1', '0.00153%'] },
  { tensor: ['2.26%', '3', '0.00460%'], tile: ['2.25%', '1', '0.00153%'], block: ['2.26%', '2', '0.00306%'], mx: ['2.25%', '1', '0.00153%'] },
  { tensor: ['2.35%', '28', '0.0429%'], tile: ['2.27%', '9', '0.0138%'], block: ['2.31%', '16', '0.0245%'], mx: ['2.26%', '4', '0.00613%'] },
  { tensor: ['3.27%', '325', '0.498%'], tile: ['2.40%', '51', '0.0781%'], block: ['2.75%', '162', '0.248%'], mx: ['2.30%', '16', '0.0245%'] },
  { tensor: ['11.9%', '3,171', '4.86%'], tile: ['3.65%', '449', '0.688%'], block: ['7.05%', '1,553', '2.38%'], mx: ['2.72%', '144', '0.221%'] },
  { tensor: ['62.5%', '29,280', '44.9%'], tile: ['13.2%', '4,316', '6.61%'], block: ['32.0%', '14,460', '22.2%'], mx: ['5.70%', '1,462', '2.24%'] },
];
const NB = '\u00a0';
const rowText = (i: number, k: Key) => {
  const [err, zero, share] = READ[i][k];
  return `${NAMES[k]}：${SCALES[k]}${NB}个 scale（${KIND[k]}），每个值摊 ${BITS[k]}${NB}bit；平均相对误差 ${err}，变成 0 的 ${zero}${NB}个，占 ${share}`;
};
const lastRow = (i: number) => `离群通道以外共 65,280${NB}个值；逐张量的 γ = amax/448 = ${GAMMA[i]}，x/γ 的绝对值不超过 2⁻¹⁰（最小的次正规数 2⁻⁹ 的一半）就变成 0`;
const aria = (i: number) =>
  `离群通道乘上 ${FS[i]}${NB}倍时，平均相对误差是${KEYS.map((k) => `${NAMES[k]} ${READ[i][k][0]}`).join('、')}；变成 0 的依次是 ${KEYS.map((k) => READ[i][k][1]).join('、')}${NB}个（共 65,280${NB}个值）；逐张量的 γ = ${GAMMA[i]}`;

/** KaTeX 的公式：按源码找 */
const tex = (loc: Locator, s: string) => expect(loc.locator(ANN, { hasText: s }), s).not.toHaveCount(0);

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}
const slider = (fig: Locator) => fig.getByRole('slider', { name: SLIDER, exact: true });
/** 滑块先到最左边，再往右走 n 档 */
async function to(fig: Locator, n: number) {
  await slider(fig).press('Home');
  for (let i = 0; i < n; i++) await slider(fig).press('ArrowRight');
}
const reads = (fig: Locator) =>
  fig.locator('.f8x__read').evaluate((el, keys) => keys.map((k) => el.querySelector(`[data-v="${k}"]`)?.textContent ?? null), [...KEYS.flatMap((k) => [k, `${k}-zero`, `${k}-share`]), 'n', 'gamma']);

test('the slider track is wider than 100px, its name and value fit, and every setting gives its readouts, its aria-label and its band', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  expect((await slider(fig).boundingBox())!.width).toBeGreaterThan(100);
  expect((await fig.locator('.viz-slider__label span', { hasText: new RegExp(`^${SLIDER}$`) }).boundingBox())!.height).toBeLessThan(30);
  const box = fig.locator('.f8x');
  const rows = () => fig.locator('.f8x__row-read').evaluateAll((els) => els.map((e) => e.textContent));
  const at = async (i: number) => {
    const tag = FS[i];
    await expect(slider(fig), tag).toHaveAttribute('aria-valuetext', FS[i]);
    await expect(fig.locator('.viz-slider__value'), tag).toHaveText(FS[i]);
    const over = await fig.locator('.viz-slider__value').evaluate((el) => el.scrollWidth - el.clientWidth);
    expect(over, `${tag}: value inside its column`).toBeLessThanOrEqual(0);
    await expect(box, tag).toHaveAttribute('data-f', FS[i].replaceAll(',', ''));
    expect(await reads(fig), tag).toEqual([...KEYS.flatMap((k) => READ[i][k]), '65,280', GAMMA[i]]);
    expect(await rows(), tag).toEqual([...KEYS.map((k) => rowText(i, k)), lastRow(i)]);
    await expect(box.locator('svg'), tag).toHaveAttribute('aria-label', aria(i));
    // 当前那一档：灰底在它那四根条后面，刻度加粗
    await expect(fig.locator('text.f8x__tick--cur'), tag).toHaveText(FS[i]);
    const band = (await fig.locator('rect.f8x__cur').boundingBox())!;
    const cur = (await fig.locator('text.f8x__tick--cur').boundingBox())!;
    expect(Math.abs(band.x + band.width / 2 - (cur.x + cur.width / 2)), tag).toBeLessThan(1);
    for (const k of KEYS) {
      const bar = (await fig.locator(`.f8x__set--${k} rect.f8x__bar`).nth(i).boundingBox())!;
      expect(bar.x >= band.x - 0.01 && bar.x + bar.width <= band.x + band.width + 0.01, `${tag} ${k} on the band`).toBe(true);
    }
  };
  // 初值 1,000 倍；再从 1 倍走到 100,000 倍
  await at(3);
  await to(fig, 0);
  for (let i = 0; i < FS.length; i++) {
    if (i > 0) await slider(fig).press('ArrowRight');
    await at(i);
  }
  // 条不随滑块变：六档的条一直都在，同一档里逐张量 > 128×128 > 1×128 > 微缩放从 100 倍起
  const heights = (k: Key) => fig.locator(`.f8x__set--${k} rect.f8x__bar`).evaluateAll((els) => els.map((e) => Number(e.getAttribute('height'))));
  const h = Object.fromEntries(await Promise.all(KEYS.map(async (k) => [k, await heights(k)] as const))) as Record<Key, number[]>;
  for (const k of KEYS) expect(h[k], k).toHaveLength(6);
  for (let i = 2; i < 6; i++) expect(h.tensor[i] > h.block[i] && h.block[i] > h.tile[i] && h.tile[i] > h.mx[i], FS[i]).toBe(true);
  for (const k of KEYS) for (let i = 0; i < 5; i++) expect(h[k][i + 1], `${k} ${FS[i]}`).toBeGreaterThanOrEqual(h[k][i]);
  expect(errors).toEqual([]);
});

/** 指着一根条或图例的色块的中心：那里最上面的就是它（只按内部接指针），属于同一个 key */
async function pointAt(page: Page, el: Locator, key: Key, mobile: boolean) {
  await el.evaluate((e) => e.scrollIntoView({ block: 'center' }));
  const b = (await el.boundingBox())!;
  const xy = { x: b.x + b.width / 2, y: b.y + b.height / 2 };
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy), key).toMatch(new RegExp(`^f8x__(bar|chip) f8x__bar--${key}$`));
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.closest('[data-hl]')?.getAttribute('data-hl'), xy), key).toBe(key);
  if (mobile && (b.width < 8 || b.height < 8)) {
    // 触屏上 Chromium 会把点在不到 8px 的目标上的一下挪到旁边：这里把上面命中测试给出的那个当作点到的，按触屏的顺序发 pointerdown 和 click
    await el.dispatchEvent('pointerdown', { pointerType: 'touch', isPrimary: true, bubbles: true });
    await el.dispatchEvent('click', { detail: 1, bubbles: true });
  } else if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}
const barOf = (fig: Locator, key: Key, n: number) => fig.locator(`.f8x__set--${key} rect.f8x__bar`).nth(n);
const chipOf = (fig: Locator, key: Key) => fig.locator(`.f8x__set--${key} rect.f8x__chip`);

test('each readout row lights its granularity and its code line, and pointing at a bar or a legend chip lights the row', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  for (const key of KEYS) {
    const fig = await open(page);
    const row = fig.locator(`.f8x__row-read[data-hl="${key}"]`);
    await row.scrollIntoViewIfNeeded();
    await point(row, mobile);
    await expect(fig.locator(`.f8x__set--${key}`), key).toHaveAttribute('data-hl-on', '');
    await expect(fig.locator('[data-hl-on]'), key).toHaveCount(2);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(3);
    await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`), key).toHaveText(LINES[key]);
    for (const p of KEYS) await expect(fig.locator(`.f8x__pair--${p}`), `${key} ${p}`).toHaveCSS('opacity', p === key ? '1' : '0.25');
  }
  const fig = await open(page);
  const lit = fig.locator('.f8x__row-read[data-hl-on]');
  const go = async (el: Locator, key: Key, tag: string) => {
    await pointAt(page, el, key, mobile);
    await expect(lit, tag).toHaveAttribute('data-hl', key);
    await expect(lit, tag).toHaveCount(1);
  };
  // 每种粒度最矮的（1 倍）、最高的（100,000 倍）条和图例的色块；触屏上再点一次同一个 key 会取消，所以相邻两次指的 key 都不一样
  for (const [key, n] of [['tensor', 0], ['tile', 0], ['block', 0], ['mx', 0], ['tensor', 5], ['tile', 5], ['block', 5], ['mx', 5], ['tile', 3]] as const) await go(barOf(fig, key, n), key, `bar ${key} ${n}`);
  for (const key of KEYS) await go(chipOf(fig, key), key, `chip ${key}`);
  if (mobile) {
    // 触屏上再点一次同一个色块就取消
    await pointAt(page, chipOf(fig, 'mx'), 'mx', mobile);
    await expect(fig.locator('[data-hl-on]')).toHaveCount(0);
  }
  // 代码的一行也点亮图里的那一组
  await point(page.locator(`${CODE} .ac__ln[data-hl="block"] span`).first(), mobile);
  await expect(fig.locator('.f8x__set--block')).toHaveAttribute('data-hl-on', '');
  await expect(fig.locator('.f8x__row-read[data-hl="block"]')).toHaveAttribute('data-hl-on', '');
  // 条和色块只按内部接指针，字、灰底、刻度和轴线不接
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  for (const sel of ['rect.f8x__bar', 'rect.f8x__chip']) expect(await pe(fig.locator(sel).first()), sel).toBe('fill');
  for (const sel of ['text.f8x__title', 'text.f8x__name', 'text.f8x__tick', 'line.f8x__axis', 'line.f8x__grid', 'rect.f8x__cur']) expect(await pe(fig.locator(sel).first()), sel).toBe('none');
});

test('the bars take their colours, and pointing lights a granularity in --link-hl at 1.5px in both themes', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'fillOpacity' | 'strokeWidth' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const CLEAR = 'rgba(0, 0, 0, 0)';
  for (const scheme of ['dark', 'light'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    const fig = await open(page);
    const [accent, latent, ok, muted, surface, hl] = await Promise.all(['--accent', '--viz-latent', '--ok', '--viz-muted', '--surface', '--link-hl'].map((t) => tokenColor(page, t)));
    for (const c of [accent, latent, ok, muted]) expect(hl, scheme).not.toBe(c);
    const COLOR: Record<Key, string> = { tensor: muted, tile: accent, block: latent, mx: ok };
    const OPACITY: Record<Key, string> = { tensor: '0.6', tile: '0.9', block: '0.4', mx: '0.6' };
    for (const k of KEYS)
      for (const el of [barOf(fig, k, 0), barOf(fig, k, 5), chipOf(fig, k)])
        expect([await style(el, 'fill'), await style(el, 'fillOpacity'), await style(el, 'stroke'), await style(el, 'strokeWidth')], `${scheme} ${k}`).toEqual([COLOR[k], OPACITY[k], surface, '0.5px']);
    expect([await style(fig.locator('rect.f8x__cur'), 'fill'), await style(fig.locator('rect.f8x__cur'), 'fillOpacity')], scheme).toEqual([muted, '0.15']);
    await expect(fig.locator('.f8x__key text')).toHaveText(KEYS.map((k) => NAMES[k]));
    expect(await style(fig.locator('[data-v="tensor"]'), 'color'), scheme).toBe(accent);
    const row = (key: Key) => fig.locator(`.f8x__row-read[data-hl="${key}"]`);
    for (const k of KEYS) await expect(row(k), scheme).toHaveCSS('background-color', CLEAR);
    // 真的用指针指着 128×128 的一根条：它的六根条和色块描 1.5px 的 --link-hl，填色不变；别的粒度不描
    await pointAt(page, barOf(fig, 'block', 4), 'block', mobile);
    for (const el of [barOf(fig, 'block', 0), barOf(fig, 'block', 5), chipOf(fig, 'block')]) {
      await expect(el, scheme).toHaveCSS('stroke', hl);
      await expect(el, scheme).toHaveCSS('stroke-width', '1.5px');
      expect(await style(el, 'fill'), scheme).toBe(latent);
    }
    for (const k of ['tensor', 'tile', 'mx'] as const) expect(await style(barOf(fig, k, 0), 'stroke'), `${scheme} ${k}`).toBe(surface);
    await expect(row('block'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(row('tile'), scheme).toHaveCSS('background-color', CLEAR);
    for (const k of KEYS) await expect(fig.locator(`.f8x__pair--${k}`), `${scheme} ${k}`).toHaveCSS('opacity', k === 'block' ? '1' : '0.25');
    await pointAt(page, chipOf(fig, 'mx'), 'mx', mobile);
    await expect(barOf(fig, 'mx', 2), scheme).toHaveCSS('stroke', hl);
    expect(await style(barOf(fig, 'block', 2), 'stroke'), scheme).toBe(surface);
  }
});

/** 出了画板的字、压在一起的字、压在色块上的名字 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.f8x svg').evaluate((svg: SVGSVGElement) => {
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
    for (const t of svg.querySelectorAll<SVGTextElement>('text')) {
      const b = t.getBBox();
      for (const r of svg.querySelectorAll<SVGRectElement>('rect.f8x__chip, rect.f8x__bar')) {
        const c = r.getBBox();
        if (b.x < c.x + c.width && c.x < b.x + b.width && b.y < c.y + c.height && c.y < b.y + b.height) out.push(`${t.textContent} 压住条`);
      }
    }
    return out;
  });
}

test('the figure fits, the axis and the legend carry their labels, the note says what is drawn, and no label leaves the board or covers another', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  await expect(fig.locator('text.f8x__title')).toHaveText('离群通道以外的值的平均相对误差（纵轴取对数）');
  await expect(fig.locator('text.f8x__tick')).toHaveText(['1%', '10%', '100%', ...FS, '离群通道乘上的倍数（示意）']);
  await expect(fig.locator('rect.f8x__bar')).toHaveCount(24);
  await expect(fig.locator('rect.f8x__chip')).toHaveCount(4);
  const note = fig.locator('.f8x__note');
  for (const t of [
    '示意：X 是 256 × 256 的激活（token × 通道），每个值是 mulberry32（种子 1）的四个均匀随机数之和减 2，第 20 个通道（从 0 数）乘上滑块的倍数',
    '1×128 是每个 token 每 128 个通道一个（DeepSeek-V3 2412.19437 v2 §3.3.2 给激活的分组）',
    '（DeepSeek-V3 给权重的分组，这里用在同一个 X 上只为比较）',
    '前三种的 scale γ = amax/448，位数按 FP32 的 32 位记（图里用 64 位浮点算）',
    '照 2506.08027 v2 附录 A.1 把 amax/448 向上取到 2 的幂，存成 8 位的指数',
    '条高是离群通道以外 65,280 个值的相对误差的平均，变成 0 的算 100%',
    '离群通道自己的误差不在图里。',
    '图里只有量化，没有矩阵乘和累加。',
  ])
    await expect(note, t).toContainText(t);
  await expect(fig).toHaveAttribute('aria-label', 'FP8 的四种缩放粒度：拖动离群通道的倍数，看离群通道以外的值误差多大、有多少变成 0');
  for (let i = 0; i < FS.length; i++) {
    await to(fig, i);
    expect(await stray(fig), FS[i]).toEqual([]);
  }
  await expectFiguresFit(page);
});

test('the code is the 手撕 of the page, the page has five questions, and every number in the answers is on its own item', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/distributed/fp8_training.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('E4M3_MAX = 448.0  # E4M3 最大的有限值（E5M2 是 57344）');
  for (const t of ['def e4m3(v):', 'step = np.ldexp(1.0, np.maximum(e, -6) - 3)', 'def block_shape(g, rows, cols):', 'def scale_of(amax):', 'def mx_scale(amax):', 'def quant_fp8(x, g):', 'def dequant(q, scales, g):', 'def fp8_matmul(x, w):', 'acc += (part * scale).astype(np.float32)', 'def delayed_scales(amaxes, window):', 'def current_scales(amaxes):'])
    await expect(code, t).toContainText(t);
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 6 个 @step，加上第 1 步之前的 E4M3_MAX 和 def 一行
  expect(await code.locator('.ac__ln[data-hl]').evaluateAll((els) => els.map((el) => el.getAttribute('data-hl')))).toEqual([...KEYS]);
  for (const t of ['def _check_gran', 'def _check_amax', 'def _check_matrix', 'def _check_shape', 'def _check_inner', 'def _check_history', 'def _js', 'def _num', 'def _int', 'def figure_', '_mulberry32', 'FIG_', '_prec3']) await expect(code, t).not.toContainText(t);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  for (const [type, n] of [['概念', 1], ['计算', 1], ['对比', 1], ['开放', 1], ['手撕', 1]] as const) await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  expect(await page.locator('#interview .qi').evaluateAll((els) => els.map((el) => el.getAttribute('data-qid')))).toEqual(['fp8t-gemms', 'fp8t-scale-calc', 'fp8t-compare', 'fp8t-fp4', 'fp8t-handwrite']);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  const q = (id: string) => page.locator(`#interview .qi[data-qid="fp8t-${id}"]`);
  const item = (id: string, label: string) => q(id).locator('.answer__body li').filter({ hasText: label });
  const has = async (loc: Locator, texts: readonly string[], maths: readonly string[] = []) => {
    await expect(loc, texts[0] ?? maths[0]).toHaveCount(1);
    for (const s of texts) await expect(loc, s).toContainText(s);
    for (const s of maths) await tex(loc, s);
  };
  /** 每一条答案按这个次序、以这个小标题开头，没有别的条 */
  const order = async (id: string, labels: readonly string[]) => {
    const lis = await q(id).locator('.answer__body > ul > li').evaluateAll((els) => els.map((e) => (e.textContent ?? '').trimStart()));
    expect(lis.length, id).toBe(labels.length);
    expect(labels.map((l) => lis.findIndex((t) => t.startsWith(l))), id).toEqual(labels.map((_, i) => i));
  };
  // 概念题
  await order('gemms', ['三个矩阵乘。', '格式。', '留在高精度。', '状态和通信。', '累加。', '在线的 amax。', '追问：attention 里的矩阵乘也能用 FP8 吗？']);
  await has(item('gemms', '三个矩阵乘。'), ['（Fprop）', '（Dgrad）', '（Wgrad）', '2412.19437 v2 §3.3.1 说 DeepSeek-V3 这三个都用 FP8', '输出是 BF16 或 FP32，理论上比 BF16 快一倍'], ['Y = XW', '\\nabla X = \\nabla Y\\,W^\\top', '\\nabla W = X^\\top\\nabla Y']);
  await has(item('gemms', '格式。'), ['E4M3（最大 448，最小的次正规数', 'E5M2（最大 57,344，最小的次正规数', '（2209.05433 v2 表 1）', '2209.05433 v2 §3 建议权重和激活用 E4M3、梯度用 E5M2', 'Transformer Engine 2.21 的 Format.HYBRID 就是前向 E4M3、反向 E5M2', 'DeepSeek-V3 所有张量都用 E4M3（§3.3.2）', '2506.08027 v2 §3.2.2', '按自定义的 E5M6 存，scale 取 2 的幂（§3.3.3）'], ['2^{-9}', '2^{-16}']);
  await has(item('gemms', '留在高精度。'), ['§3.3.1 列出 embedding、输出头、MoE 的门控、归一化和 attention 算子', '§3.3.3 说 AdamW 的两个矩用 BF16，主参数和用来累积 batch 的梯度留在 FP32', '2506.08027 v2 §3.2.1 只把带权重的矩阵乘', '（本页的读法）', '2505.20524 v2', '吞吐最多高 43%']);
  await has(item('gemms', '状态和通信。'), ['2310.18313 v2（FP8-LM）', '（§2.1）', '每个参数 6 字节，常规的是 16 字节（§2.2）', '2409.12517 v2 §5.2 两个矩都用 FP8（一阶 E4M3，二阶 E5M2）', 'DeepSeek-V3 的 dispatch 用 FP8、combine 留在 BF16（§3.3.3）', '见「专家并行与 all-to-all：dispatch / combine、DeepEP 与训练时的负载」那一页。']);
  await has(item('gemms', '累加。'), ['§3.3.2 说 H800 上 FP8 矩阵乘的累加只保留约 14 位', '内维 4,096 的初步测试里最大相对误差接近 2%', '（4 个 WGMMA）', '§3.5.2（v2）说 Tensor Core 把 32 个乘积按最大的指数对齐，每个只留最高的 14 位，这是 Hopper 的缺陷'], ['N_C = 128']);
  await has(item('gemms', '在线的 amax。'), ['delayed quantization', '在线算每个 1×128 和 128×128 块的 amax', '没有出现不可恢复的 loss spike，也没有回滚']);
  await has(item('gemms', '追问：attention'), ['2026 年的 2609.37852 v2（5 位作者，只看了摘要）：摘要说，', '569M', '1.67B 和 5.29B', '摘要说，它的 Delta-Matching', '同年的 2611.03344（3 位作者，只看了摘要）：摘要说，', '在 B200 上快 1.10 到 1.40 倍、在 B300 上快 1.06 到 1.42 倍', '同年的 2609.33591 v3（3 位作者，只看了摘要）：摘要说，', '124M 参数、2.5B token', '高 0.007 nats']);
  // 计算题
  await order('scale-calc', ['scale。', '和离群值同一块。', 'MXFP8 的那一组。', '别的块。', 'scale 的位数。', '核对。']);
  await has(item('scale-calc', 'scale。'), ['逐张量 1 个', '65,536 个值都用它', '1×128 有 512 个', '管 128 个值', '128×128 有 4 个，离群值那一块管 16,384 个值', 'MXFP8 有 2,048 个，离群值那一组的 4.46 向上取到 8，只管 32 个值'], ['\\gamma = 2000/448 \\approx 4.46', '2/448 \\approx 0.00446', '2^{-7} = 0.0078125']);
  await has(item('scale-calc', '和离群值同一块。'), ['0.01 除以 4.46 是 0.00224', '小了 12.8%', '2 除以 4.46 是 0.448，取 0.4375，还原成 1.95，小了 2.34%', '离群值自己落在 448，原样还原'], ['2^{-6}', '2^{-9}\\times4.46 = 0.00872', '2^{-10}\\gamma \\approx 0.00436']);
  await has(item('scale-calc', 'MXFP8 的那一组。'), ['scale 是 8：0.01 是 0.00125', '还原成 0.0156，大了 56.3%', '离群值是 250，128 到 256 之间间隔 16，取 256，还原成 2,048，大了 2.40%', '2 是 0.25，原样还原', '代价是 scale 最多大一倍']);
  await has(item('scale-calc', '别的块。'), ['0.01 是 2.24，取 2.25，还原成 0.0100，大了 0.446%', '2 落在 448', '0.01 是 1.28，取 1.25，还原成 0.00977，小了 2.34%', '不是微缩放更差']);
  await has(item('scale-calc', 'scale 的位数。'), ['32/65,536 = 1/2048、32/128 = 1/4、32/16,384 = 1/512 bit', '每个值 1/4 bit，合计 8.25 bit', '7,168 维的 token 按 1×128 有 56 个 FP32 的 scale，224 字节', '按 MXFP8 是 224 个 8 位的 scale，也是 224 字节（本页算的）', '56 个缩放因子、224 字节就是这么来的']);
  await has(item('scale-calc', '核对。'), ['quant_fp8']);
  // 对比题：每一条答案里的数钉在它自己的那一条上
  await expect(q('compare').locator('.qi__fig')).toHaveCount(1);
  await expect(q('compare').locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  await order('compare', ['在图上看。', '为什么是这个顺序。', '代价。', '怎样选。']);
  await has(item('compare', '在图上看。'), [
    '图是示意（256 × 256 的合成激活，第 20 个通道乘上倍数）',
    '1 倍时四种都在 2.24% 到 2.26%',
    '1,000 倍（初值）时逐张量、1×128、128×128、微缩放依次是 3.27%、2.40%、2.75%、2.30%，变成 0 的有 325、51、162、16 个',
    '100,000 倍时是 62.5%、13.2%、32.0%、5.70%，逐张量有 29,280 个值（44.9%）变成 0，微缩放只有 1,462 个（2.24%）',
    '四种的 scale 依次是 1、512、4、2,048 个',
  ]);
  await has(item('compare', '为什么是这个顺序。'), ['65,280 个值都和离群通道共用', '256 × 127 = 32,512 个', '比 1×128 每个 token 用自己的大', '256 × 31 = 7,936 个（本页的读法）']);
  await has(item('compare', '代价。'), ['每个值 1/2048、1/4、1/512、1/4 bit', '标准的 FP8 矩阵乘不支持（2412.19437 v2 §3.3.2）', 'Blackwell 上 MXFP8 的吞吐是 BF16 的 2 倍', '2310.10537 v3 §3 说转换成 MX 格式和转置不能交换次序', '2506.08027 v2 §3.2.1 每个张量存两份']);
  await has(item('compare', '怎样选。'), ['用 1×128 或微缩放', '128×128 就够', '（本页的读法）', 'DeepSeek-V3 附录 B.2 说按块（128×128）量化它时，一个约 16B 参数、训了约 300B token 的 MoE 发散了', '（反向按 128×1）']);
  // 开放题
  await order('fp4', ['格式。', 'NVFP4 的配方。', '卡在 Wgrad。', 'RL 的 rollout。', '追问：损失对得上就够了吗？', '追问：RL 里整条流水线都用低精度呢？']);
  await has(item('fp4', '格式。'), ['（2509.25149 v2 §2）', 'MXFP4 每 32 个值共用一个 2 的幂', '0 到 6 的 8 个非负值', '见「激活量化与低精度格式：SmoothQuant、FP8、FP4 与 KV 量化」那一页。']);
  await has(item('fp4', 'NVFP4 的配方。'), ['2509.25149 v2 §4：约 15% 的线性层留在高精度', '（12B 的模型留了 16%）', '16 × 16 的随机 Hadamard 变换', '16 × 16 的二维块', '稳定阶段损失的相对误差一直低于 1%，学习率衰减到最后略高于 1.5%', 'MMLU-pro 62.58%，FP8 的基线是 62.62%（v2 摘要）', '（附录 A.1）', 'MXFP4 要多训 36% 的 token 才赶上 NVFP4 的损失（§5）', '没有测训练的速度']);
  await has(item('fp4', '卡在 Wgrad。'), ['2605.09825 v4', 'AMD Instinct MI355X', '训到验证困惑度 3.3', '多 8% 到 9%', '多 10% 到 11%', '多 26% 到 27%', '确定的 Hadamard 变换把它拉回 8% 到 9%', '每步快 20%', '端到端快 9% 到 10%（表 2）']);
  await has(item('fp4', 'RL 的 rollout。'), ['2601.18150 v2', 'rollout 的吞吐最多高 44%', '见「训推不一致与修正」那一页。']);
  await has(item('fp4', '追问：损失对得上'), ['2026 年的 2611.12832（2 位作者，只看了摘要）：摘要说，', '1.32 倍和 1.52 倍', '验证损失只差 0.5% 和 2%', '摘要说，评估低精度的配方时', '同年的 2610.24343（10 位作者，只看了摘要）：摘要说，', '8B 稠密和 30B-A3B 的 MoE、最多 1 万亿 token', '同年的 2607.04422 v2（6 位作者，只看了摘要）：摘要说，', '2.267 和 2.286，差 0.838%', '低 0.10 个百分点']);
  await has(item('fp4', '追问：RL 里'), ['2026 年的 2609.22870（8 位作者，只看了摘要）：摘要说，', '摘要说，它的 Calibrated Clipping', '8B 到 32B', '同年的 2607.26515 v2（13 位作者，只看了摘要）：摘要说，', '从 3.59% 缩到 1.39%']);
  // 手撕题：答案里的代码、要点、易错和怎样验证
  await order('handwrite', ['代码。', '要点。', '易错。', '怎样验证。']);
  await has(item('handwrite', '代码。'), ['def e4m3(v):', 'def quant(x, br, bc):', "qx, sx = quant(np.asarray(x, dtype=np.float64), 1, 128)", "qw, sw = quant(np.asarray(w, dtype=np.float64), 128, 128)", 'acc = np.zeros((qx.shape[0], qw.shape[1]), dtype=np.float32)', 'm = max(amaxes[max(0, t - window):t] or [a])']);
  await has(item('handwrite', '要点。'), ['np.frexp 给出指数，正规数的间隔是它所在的 2 的幂的 1/8', 'np.round 恰在中间时取偶数'], ['2^{-9}', '2^{-18}', '2^{25}']);
  await has(item('handwrite', '易错。'), ['scale 写成 448/amax', '拿 E5M2 的 57,344 当最大值', '1×128 沿错了维（沿 token 切）', 'torch 2.12.0 上超过 464 的数变成 NaN，2.15.0 截到 ±448', '或窗口差一']);
  await has(item('handwrite', '怎样验证。'), ['127 个非负有限值原样不动', 'torch 2.12.0、2.15.0 先截到 ±448 再转 float8_e4m3fn', '会得到 1，精确的舍入是 1.125', '每块里都有一个 14 的整数数据上 scale 是', 'current scaling 不截，窗口的两端'], ['2^{-30}', '2^{-5}', 'XW']);
});

test('the prose, the callout, the derivation, the overview and the test paragraph say what the page derives and where it reads it, and the window papers are only in follow-ups', async ({ page }) => {
  await page.goto(URL);
  const article = page.locator('.prose');
  await expect(article.locator('mark')).toHaveCount(1);
  for (const t of [
    '2412.19437 v2 §3.3.1 说 DeepSeek-V3 把一个线性层的三个矩阵乘（前向、对输入的梯度、对权重的梯度）都换成 FP8 的输入',
    '最大只有 448，转换前要给一块值乘一个 scale',
    '每 128 个元素把 Tensor Core 的部分和提升到 FP32 累加（§3.3.2）',
    '见「激活量化与低精度格式：SmoothQuant、FP8、FP4 与 KV 量化」那一页。',
    '见「FFN 与 GLU 变体（SwiGLU）」那一页。',
    '见「优化器状态与显存：8-bit 优化器、GaLore 与主参数」那一页。',
    '见「训推不一致与修正」那一页。',
    '初值是 1,000 倍：逐张量 3.27%、1×128 2.40%、128×128 2.75%、微缩放 2.30%，变成 0 的依次是 325、51、162、16 个；拖到 100,000 倍，逐张量的误差到 62.5%，44.9% 的值变成 0。',
    '本页「手撕」一节的代码里对应的那一行也亮',
    '图是示意：',
    '前三种的 scale 是 amax/448，位数按 FP32 记，图里用 64 位浮点算',
    '条高是离群通道以外 65,280 个值的相对误差的平均，按这些设定精确算出',
    '（2209.05433 v2 表 1）；相邻两个 2 的幂之间有 8 个格点，间隔是下面那个 2 的幂的 1/8',
    '直接变成 0（本页推的）',
    '（128×128，§3.3.2）。§3.3.2 没写这两种 scale 的格式，本页按 FP32 记；「专家并行与 all-to-all：dispatch / combine、DeepEP 与训练时的负载」那一页 FP8 dispatch 每份的 56 个缩放因子是 224 字节，正是每个 4 字节。',
    '（OCP 的 MX 规范 v1.0 §5.4.1）',
    '规范 §6.3 建议（should，不是必须）',
    '就是 2310.10537 v3 算法 1 的',
    '2506.08027 v2 附录 A.1 改成把 amax/448 向上取到 2 的幂',
    'v2 的图 5 在 843M 的模型上比较两种取法，只有曲线，v1 §3.1 说 OCP 的取法会发散，或和 BF16 的差距越拉越大',
    '前向沿 ',
    'Dgrad 沿输出通道加，Wgrad 沿 token 加',
    'DeepSeek-V3 附录 B.2 说激活在前向按 1×128、反向按 128×1',
    '§3.5.2 说反向要把它读出来、反量化、转置、重新量化成 128×1 再存回去',
    '前向和 Dgrad 能用同一份（本页的读法）',
    '128 是明显提高精度又不多花时间的最小间隔',
    '不模拟 Tensor Core 里约 14 位的累加',
    'Transformer Engine 2.21 的 DelayedScaling 默认 amax_history_len=1024、amax_compute_algo=\'max\'',
    'FP8-LM 的附录 A.2（2310.18313 v2）',
    '2409.12517 v2 §2 说它假设各步的统计量一样，容易受离群值影响',
    '（本页推的，本页的测试核对）',
    'Float8CurrentScaling',
    '守卫用到文件开头的 _check_gran、_check_amax、_check_matrix、_check_shape、_check_inner 和 _check_history',
    '只用 NumPy 和标准库的 math、numbers、decimal。',
    '测试（solutions/distributed/test_fp8_training.py，在 torch 2.12.0 和 2.15.0 上跑过）核对：',
    '和 src/lib/low-bit.ts 的单元测试里 e4m3 的 15 条一样',
    '两万个随机数',
    '不截断时 2.12.0 给 NaN、2.15.0 给 ±448',
    '这些只读出来记下',
    '300 × 290 的矩阵上四种粒度的每一块',
    '（微缩放落在 224 到 448）',
    '从 100 倍起误差和变成 0 的个数都是逐张量 > 128×128 > 1×128 > 微缩放',
    '（5 × 300 乘 300 × 200 等四种形状）',
    '窗口长度 1、3、1,024 时的每一步',
    'solutions/inference/activation_fp8_fp4.py 的 fake_quant_fp8 和 solutions/rl-basics/mulberry32.py 按文件路径载入对照',
    '（读单元测试里的那张表），守卫和错误信息一样。',
  ])
    await expect(article, t).toContainText(t);
  for (const s of [
    '\\gamma = \\frac{\\mathrm{amax}}{448},\\quad \\hat x = \\gamma\\cdot\\mathrm{e4m3}(x/\\gamma)',
    '\\gamma_{\\text{MX}} = 2^{\\lceil\\log_2(\\mathrm{amax}/448)\\rceil}',
    'Y &= XW',
    '\\nabla X &= \\nabla Y\\,W^\\top',
    '\\nabla W &= X^\\top\\,\\nabla Y',
    '\\lvert x\\rvert < 2^{-6}\\gamma',
    '\\lvert x\\rvert \\le 2^{-10}\\gamma',
    '2^{\\lfloor\\log_2\\mathrm{amax}\\rfloor - 8}',
    '[256, 512)',
    'N_C = 128',
    '(448/\\mathrm{amax})/2^{\\text{margin}}',
  ])
    await tex(article, s);
  await expect(page.locator('.prose .callout')).toHaveCount(1);
  // 速览
  await expect(page.locator('#overview .stat__v')).toHaveText(['448', '1×128 / 128×128', '< 0.25%']);
  for (const t of ['（约 16B 参数、1.33T token 和 230B、0.9T 两个消融模型，2412.19437 v2 附录 B.1）', 'AdamW 的两个矩存 BF16（§3.3.3）', '（本页推的）', '2409.12517 v2 §2 说它容易受离群值影响', '2605.09825 v4 说量化 Wgrad 是收敛变慢的主要原因']) await expect(page.locator('#overview'), t).toContainText(t);
  await tex(page.locator('#overview'), '\\gamma = \\mathrm{amax}/448');
  // 2026 年 6 月以后的论文只在答案的追问里，速览、正文（含说明框）和图里都没有
  for (const id of WINDOW) {
    await expect(article, id).not.toContainText(id);
    await expect(page.locator('#overview'), id).not.toContainText(id);
    await expect(page.locator(FIG), id).not.toContainText(id);
    const li = page.locator('#interview .answer__body li').filter({ hasText: id });
    await expect(li, id).toHaveCount(1);
    expect(((await li.textContent()) ?? '').trimStart(), id).toMatch(/^追问：/);
  }
});

test('the notation defines this page letters and names the clashes, and those pages name this one in theirs', async ({ page }) => {
  await page.goto(URL);
  const note = page.locator('.prose p').filter({ hasText: '记号。' });
  await expect(note).toHaveCount(1);
  for (const s of [
    '是一个线性层的输入（激活），每行一个 token、每列一个通道；',
    '是它的权重，行是输入通道、列是输出通道；',
    '是损失对它们的梯度；矩阵乘里被加起来的那一维叫内维，写成文字。',
    '是某个张量里的一个值，',
    '是它量化再还原以后的值；',
    '是一块里绝对值的最大值，',
    '是这块的 scale，',
    '是就近舍入到 E4M3（恰在中间取尾数偶的一边，超过 448 截到 448）。',
    '是 DeepSeek-V3 提升累加的间隔（2412.19437 v2 §3.3.2 的写法）。',
    'delayed scaling 的历史长度写成文字，Transformer Engine 记作 amax_history_len。',
    '「激活量化与低精度格式：SmoothQuant、FP8、FP4 与 KV 量化」那一页的',
    '和本页一样，它的',
    '是 SmoothQuant 的平滑因子，NVFP4 的两级 scale 记作',
    '「优化器状态与显存：8-bit 优化器、GaLore 与主参数」那一页的',
    '，行是输出，和本页的',
    '差一个转置。',
    '「集合通信与数据并行：通信原语、all-reduce 的算法与 DDP 的分桶」那一页的',
    '是 Thakur 等的每字节归约时间，',
    '是 Patarasuk 和 Yuan 的元素数。',
    '「张量并行与序列并行：Megatron 的列切、行切与 SP」那一页的',
    '是 GeLU 的输出。',
    '「ZeRO-1/2/3 与 FSDP」那一页的',
    '是一层的参数分片和梯度分片。',
    '「流水线并行：GPipe、1F1B、交错调度、zero bubble 与 DualPipe」那一页的',
    '是 DeepSeek-V3 技术报告表 2 里对权重的梯度那部分的时间。',
    '「上下文并行：Ring Attention、Ulysses 与因果负载均衡」那一页的',
    '是一行里的一个分数。',
  ])
    await expect(note, s).toContainText(s);
  expect(`|${(await note.locator(ANN).allTextContents()).join('|')}|`).toBe(
    '|X|W|Y = XW|\\nabla Y|\\nabla X|\\nabla W|x|\\hat x|\\mathrm{amax}|\\gamma|\\mathrm{e4m3}(\\cdot)|N_C|X|W|s|s_{enc}|s_b|W|d_{\\text{out}}\\times d_{\\text{in}}|W|\\gamma|X|Y|W|\\nabla W|W|x|',
  );
  // 别的页的「记号」点名本页的那半句：按每一个分句钉，字母前后各带一个邻居
  const CASES = [
    ['distributed/collectives-ddp/', ['本页的式子不计；', '是一块的 scale。', '是 Patarasuk 和 Yuan 的元素数，', '是一个线性层的输入。'], ['|\\gamma|\\gamma|T|', '|X|X|s|'], 2],
    ['distributed/tensor-parallel/', ['是 GeLU 的输出（', '是一个线性层的输出），'], ['|Y|Y|Z|'], 1],
    ['distributed/zero-fsdp/', ['是一层的参数分片和梯度分片（', '是一个线性层的整个权重和它的梯度）。手撕题的代码里'], ['|W|\\nabla W|W|\\nabla W|N|'], 1],
    ['distributed/pipeline-parallel/', ['和其中对权重那部分的时间（', '是一个线性层的权重），'], ['|W|W|F\\&B|'], 1],
    ['distributed/context-parallel/', ['是一行里的一个分数（', '是某个张量里的一个值）；'], ['|x|x|o|'], 1],
  ] as const;
  for (const [p, clauses, letters, n] of CASES) {
    await page.goto(p);
    const para = page.locator('.prose p').filter({ hasText: '记号。' }).filter({ hasText: `${TITLE}的` });
    await expect(para, p).toHaveCount(1);
    expect(((await para.textContent()) ?? '').split(`${TITLE}的`).length - 1, p).toBe(n);
    for (const c of clauses) await expect(para, `${p} ${c}`).toContainText(c);
    const ann = `|${(await para.locator(ANN).allTextContents()).join('|')}|`;
    for (const l of letters) expect(ann, `${p} ${l}`).toContain(l);
  }
});

test('the glossary MXFP8 explains itself here, four pages point here and list it as related both ways, and it is the eighth page of the module', async ({ page }) => {
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['activation-fp8-fp4', 'expert-parallel', 'optimizer-memory', 'train-inference-mismatch']);
  // MXFP8 的详解就是本页；FP8、MXFP4、NVFP4 的详解在激活量化那一页
  await expect(page.locator('#gl-mxfp8')).toHaveCount(1);
  await expect(page.locator('#gl-mxfp8 .gl-pop__link')).toHaveCount(0);
  await expect(page.locator('#gl-mxfp8')).toContainText('Microscaling FP8 · 微缩放 8 位浮点');
  await expect(page.locator('#gl-mxfp8 .gl-pop__desc')).toHaveText('微缩放（Microscaling）规范里的 8 位格式：每 32 个 FP8 值共用一个 8 位的 scale，scale 只能是 2 的幂，平均每个值 8.25 bit。Blackwell 的 Tensor Core 支持。');
  for (const id of ['#gl-fp8', '#gl-mxfp4', '#gl-nvfp4']) await expect(page.locator(`${id} .gl-pop__link`), id).toHaveAttribute('href', /inference\/activation-fp8-fp4\/$/);
  const CASES = [
    ['inference/activation-fp8-fp4/', 'lowbit-kernel', `预训练里 FP8、FP4 怎样定 scale、哪些矩阵乘用低精度、什么留在高精度，见${TITLE}。`],
    ['alignment-rl/train-inference-mismatch/', 'mismatch-sources', `训练本身用 FP8 时每个矩阵乘怎样缩放、什么留在高精度，见${TITLE}。`],
    ['optimization/optimizer-memory/', 'optmem-master', `矩阵乘用 FP8 训练时优化器状态和主参数各留什么精度，见${TITLE}。`],
    ['distributed/expert-parallel/', 'ep-a2a-heavy', `2603.13606 v3 §IV-B），scale 怎样定见${TITLE}；限制每个 token 去的节点数`],
  ] as const;
  for (const [p, qid, text] of CASES) {
    await page.goto(p);
    await expect(page.locator(`#interview .qi[data-qid="${qid}"]`).filter({ hasText: text }), p).toHaveCount(1);
    await expect(page.locator('#related a[href$="distributed/fp8-training/"]'), p).toHaveCount(1);
  }
  await page.goto('distributed/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 8)).toEqual(['collectives-ddp', 'zero-fsdp', 'tensor-parallel', 'activation-recompute', 'pipeline-parallel', 'context-parallel', 'expert-parallel', 'fp8-training']);
  await expect(page.locator('article[data-topic="fp8-training"]')).toContainText('5 道面试题 · 含手撕');
  // 首页的「分布式训练 / Infra」卡片：8 个知识点、6 + 6 + 6 + 5 + 6 + 5 + 5 + 5 = 44 道题
  await page.goto('');
  await expect(page.locator('a[data-module="distributed"]')).toContainText('8 个知识点 · 44 题');
});
```

指条和色块之前先用 `elementFromPoint` 确认中心最上面的就是它自己。手机上不到 8px 宽或高的目标（390 宽时图例的色块高不到 8px）不用 `touchscreen.tap`：Chromium 会把点在这么小的目标上的一下挪到旁边，spec 对命中测试给出的那个按触屏的顺序发 `pointerdown`（`pointerType: 'touch'`）和 `click`。

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/fp8-training.spec.ts`
Expected：`143 page(s) built`；`16 failed`（页面还不存在）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/distributed/fp8-training.mdx`（`updated` 换成实施当天）：

````markdown
---
title: FP8 与 FP4 训练：缩放粒度、DeepSeek-V3 的配方与 MXFP8 / NVFP4
module: distributed
order: 8
summary: FP8 训练把线性层的三个矩阵乘（前向、对输入的梯度、对权重的梯度）的输入换成 8 位浮点，乘出来的结果用 BF16 或 FP32 存，embedding、输出头、归一化、attention 和主参数、梯度、优化器状态留在高精度。4 位指数、3 位尾数的 FP8 最大只有 448，转换前要乘一个 scale 把一块值放进它的范围；整个张量一个 scale 时，一个离群值就把同一张量里的小值挤成 0 或只剩很少的有效位。DeepSeek-V3 给激活每个 token 每 128 个通道一个 scale，给权重每 128 × 128 一个，所有张量都用 4 位指数的格式，在线算每块的最大值，每 128 个元素把 Tensor Core 的部分和提升到 FP32 累加，同时乘上两边的 scale；MXFP8 每 32 个值共用一个 2 的幂。delayed scaling 用前几步的最大值定这一步的 scale，最大值突然变大时这一步会被截掉。FP4 训练的块更小，还要留一部分层在 BF16、对权重梯度的输入做 Hadamard 变换、梯度随机舍入；损失和 BF16 对得上，也不说明学到的东西一样多。
keyPoints:
  - '三个矩阵乘（2412.19437 v2 §3.3.1）：前向 $Y = XW$、对输入的梯度 $\nabla X = \nabla Y\,W^\top$、对权重的梯度 $\nabla W = X^\top\nabla Y$ 都用 FP8 的输入，输出是 BF16 或 FP32；embedding、输出头、MoE 的门控、归一化和 attention 留在原来的精度，主参数和梯度存 FP32，AdamW 的两个矩存 BF16（§3.3.3）。'
  - 'scale：`E4M3` 最大 448，一块的 scale 是 $\gamma = \mathrm{amax}/448$，$\hat x = \gamma\cdot\mathrm{e4m3}(x/\gamma)$；$\lvert x\rvert \le 2^{-10}\gamma$ 的值变成 0，$\lvert x\rvert < 2^{-6}\gamma$ 的只剩次正规数的精度（本页推的）。整个张量一个 scale 时，一个离群值把它们都拖下去。'
  - '粒度（2412.19437 v2 §3.3.2）：激活每个 token 每 128 个通道一个 scale（1×128），权重每 128 × 128 一个，所有张量都用 `E4M3`，在线算每块的 amax；scale 沿内维变，标准的 FP8 矩阵乘不支持，DeepSeek-V3 每 $N_C = 128$ 个元素把部分和提升到 FP32 累加时乘上。MXFP8 每 32 个值一个 2 的幂（`E8M0`），2506.08027 v2 把 amax/448 向上取。'
  - 'delayed scaling：Transformer Engine 2.21 的 `DelayedScaling` 用前面最多 1,024 步 amax 的最大值定这一步的 scale。amax 突然变大时，这一步大的值被截到 448，之后窗口里的这些步小的值又被挤成 0（本页推的）；2409.12517 v2 §2 说它容易受离群值影响。'
  - 'FP4：NVFP4 每 16 个值一个 `E4M3` 的 scale，2509.25149 v2 训了 12B 参数、10 万亿 token，稳定阶段损失的相对误差低于 1%，要留约 15% 的线性层在高精度、对 Wgrad 的输入做 Hadamard 变换、梯度随机舍入；2605.09825 v4 说量化 Wgrad 是收敛变慢的主要原因。'
stats:
  - { value: "448", label: "4 位指数、3 位尾数的 FP8 最大的有限值（2209.05433 v2 表 1）；scale 取 amax/448，把一块里最大的值放到这里" }
  - { value: "1×128 / 128×128", label: "DeepSeek-V3 的激活、权重每多少个值一个 scale（2412.19437 v2 §3.3.2）" }
  - { value: "< 0.25%", label: "DeepSeek-V3 的 FP8 训练和 BF16 比，损失的相对误差（约 16B 参数、1.33T token 和 230B、0.9T 两个消融模型，2412.19437 v2 附录 B.1）" }
questions:
  - id: fp8t-gemms
    type: 概念
    q: FP8 训练里一个线性层的三个矩阵乘是什么，各用什么格式？哪些部分留在 BF16 或 FP32，为什么？H800 上 FP8 矩阵乘的累加精度不够，DeepSeek-V3 怎么办？
    a: |
      - **三个矩阵乘。** 前向 $Y = XW$（Fprop），对输入的梯度 $\nabla X = \nabla Y\,W^\top$（Dgrad），对权重的梯度 $\nabla W = X^\top\nabla Y$（Wgrad）。2412.19437 v2 §3.3.1 说 DeepSeek-V3 这三个都用 FP8，输入是 FP8 的张量，输出是 BF16 或 FP32，理论上比 BF16 快一倍；Wgrad 也用 FP8，激活就能按 FP8 存着留给反向。
      - **格式。** `E4M3`（最大 448，最小的次正规数 $2^{-9}$）精度高，`E5M2`（最大 57,344，最小的次正规数 $2^{-16}$）范围大（2209.05433 v2 表 1）。2209.05433 v2 §3 建议权重和激活用 `E4M3`、梯度用 `E5M2`；Transformer Engine 2.21 的 `Format.HYBRID` 就是前向 `E4M3`、反向 `E5M2`。DeepSeek-V3 所有张量都用 `E4M3`（§3.3.2），说靠的是细粒度的 scale，一小组值共用指数位；2506.08027 v2 §3.2.2 的 MXFP8 也一样，8B 的模型上激活的梯度用 `E5M2` 时困惑度明显变差。DeepSeek-V3 的例外是 attention 之后那个线性层的输入，按自定义的 `E5M6` 存，scale 取 2 的幂（§3.3.3）。
      - **留在高精度。** §3.3.1 列出 embedding、输出头、MoE 的门控、归一化和 attention 算子，说这样训练才稳定；主参数、权重的梯度和优化器状态也用更高的精度，§3.3.3 说 AdamW 的两个矩用 BF16，主参数和用来累积 batch 的梯度留在 FP32。2506.08027 v2 §3.2.1 只把带权重的矩阵乘（`QKV`、输出投影和 FFN）换成 MXFP8，attention 里的两个批量矩阵乘、softmax、激活函数、残差加、输入 embedding 和最后的输出投影都留在高精度。这些算子的算量小，留在高精度贵不了多少（本页的读法）。2505.20524 v2 改了模型结构，让 Transformer 块里所有矩阵乘的前向、反向都用 FP8，8B 的模型上吞吐最多高 43%。
      - **状态和通信。** 2310.18313 v2（`FP8-LM`）把梯度和它的 all-reduce 也换成 FP8（§2.1），一阶矩用 FP8、二阶矩用 FP16，主参数用带 scale 的 FP16，连同 FP8 的梯度每个参数 6 字节，常规的是 16 字节（§2.2）；2409.12517 v2 §5.2 两个矩都用 FP8（一阶 `E4M3`，二阶 `E5M2`）。DeepSeek-V3 的 dispatch 用 FP8、combine 留在 BF16（§3.3.3），每份的字节数见「专家并行与 all-to-all：dispatch / combine、DeepEP 与训练时的负载」那一页。
      - **累加。** §3.3.2 说 H800 上 FP8 矩阵乘的累加只保留约 14 位，比 FP32 低得多，内维越大越明显；两个随机矩阵、内维 4,096 的初步测试里最大相对误差接近 2%。DeepSeek-V3 每 $N_C = 128$ 个元素（4 个 `WGMMA`）把 Tensor Core 上的部分和拷到 CUDA core 的 FP32 寄存器里累加，两边的 scale 也在这时乘上。§3.5.2（v2）说 Tensor Core 把 32 个乘积按最大的指数对齐，每个只留最高的 14 位，这是 Hopper 的缺陷，以后的芯片要提高累加精度。
      - **在线的 amax。** §3.3.2 说按张量缩放的框架用 delayed quantization，记着前几步的最大绝对值来推这一步的；DeepSeek-V3 在线算每个 1×128 和 128×128 块的 amax，再定 scale、量化。它的摘要说整个训练没有出现不可恢复的 loss spike，也没有回滚。
      - **追问：attention 里的矩阵乘也能用 FP8 吗？** 2026 年的 2609.37852 v2（5 位作者，只看了摘要）：摘要说，FP8 的 attention 是完全 8 位训练剩下的障碍，前向、反向的不一致会产生过时的 delta，带着它的混合方案在 569M 参数时损失差得不多，1.67B 和 5.29B 时损失明显变大、下游变差。摘要说，它的 Delta-Matching 让 attention 核心的每个前向、反向矩阵乘都用块缩放的 FP8，不改结构，损失和下游表现与 BF16/FP32 混合精度相当。同年的 2611.03344（3 位作者，只看了摘要）：摘要说，它为 Blackwell 写了 MXFP8 和 NVFP4/FP8 混合两条训练路径的 attention 核，MXFP8 的前向加反向（含量化）比最快的基线在 `B200` 上快 1.10 到 1.40 倍、在 `B300` 上快 1.06 到 1.42 倍。同年的 2609.33591 v3（3 位作者，只看了摘要）：摘要说，它用有限个网格值近似 softmax 里的指数，124M 参数、2.5B token 时，固定窗口校准加插值、4 个区间的设定最后比 softmax 高 0.007 nats。
  - id: fp8t-scale-calc
    type: 计算
    q: $X$ 是 256 × 256 的激活（示意），每个 token 每 32 个通道里第一个是 2、其余是 0.01，只有 token 0 的第 20 个通道是离群值 2,000。分别按逐张量、1×128、128×128 和 MXFP8（每个 token 每 32 个通道一个，scale 是 amax/448 向上取到的 2 的幂）定 scale，转成 `E4M3` 再还原：各有几个 scale，几个值和离群值共用一个 scale？和离群值同一块的 0.01、2 和离群值本身变成多少？别的块里的 0.01 呢？每个值摊多少 bit 的 scale？
    a: |
      - **scale。** 逐张量 1 个，$\gamma = 2000/448 \approx 4.46$，65,536 个值都用它。1×128 有 512 个，离群值那一块（token 0 的通道 0 到 127）的是 4.46，管 128 个值，别的都是 $2/448 \approx 0.00446$。128×128 有 4 个，离群值那一块管 16,384 个值。MXFP8 有 2,048 个，离群值那一组的 4.46 向上取到 8，只管 32 个值；别的组 $2/448$ 向上取到 $2^{-7} = 0.0078125$。
      - **和离群值同一块。** 0.01 除以 4.46 是 0.00224，比最小的正规数 $2^{-6}$ 小，落在间隔 $2^{-9}$ 的次正规数上，取 $2^{-9}$，还原成 $2^{-9}\times4.46 = 0.00872$，小了 12.8%；绝对值不超过 $2^{-10}\gamma \approx 0.00436$ 的值会直接变成 0。2 除以 4.46 是 0.448，取 0.4375，还原成 1.95，小了 2.34%。离群值自己落在 448，原样还原。
      - **MXFP8 的那一组。** scale 是 8：0.01 是 0.00125，取 $2^{-9}$，还原成 0.0156，大了 56.3%；离群值是 250，128 到 256 之间间隔 16，取 256，还原成 2,048，大了 2.40%；2 是 0.25，原样还原。scale 向上取，离群值除以它以后不会超过 448，代价是 scale 最多大一倍。
      - **别的块。** scale 是 $2/448$ 时，0.01 是 2.24，取 2.25，还原成 0.0100，大了 0.446%；2 落在 448，原样还原。MXFP8 别的组 scale 是 $2^{-7}$，0.01 是 1.28，取 1.25，还原成 0.00977，小了 2.34%：和 1×128 差在 0.01 落在网格的什么地方，不是微缩放更差。
      - **scale 的位数。** FP32 的 scale 摊到每个值上是 32/65,536 = 1/2048、32/128 = 1/4、32/16,384 = 1/512 bit；MXFP8 每 32 个值一个 8 位的 scale，每个值 1/4 bit，合计 8.25 bit。DeepSeek-V3 一个 7,168 维的 token 按 1×128 有 56 个 FP32 的 scale，224 字节；按 MXFP8 是 224 个 8 位的 scale，也是 224 字节（本页算的）。「专家并行与 all-to-all：dispatch / combine、DeepEP 与训练时的负载」那一页 FP8 dispatch 每份的 56 个缩放因子、224 字节就是这么来的。
      - **核对。** 这些数都由本页的测试用 `quant_fp8` 在这个矩阵上算出来比过。
  - id: fp8t-compare
    type: 对比
    q: 对照本页「图示」一节，离群通道从 1 倍拉到 100,000 倍，四种粒度的平均误差和变成 0 的值各怎么变？为什么是逐张量最差、128×128 次之、1×128 再次、微缩放最好？细的粒度代价在哪里，激活、权重和激活的梯度各该用哪种？
    a: |
      - **在图上看。** 图是示意（256 × 256 的合成激活，第 20 个通道乘上倍数）。1 倍时四种都在 2.24% 到 2.26%，就是 3 位尾数本身的舍入误差；1,000 倍（初值）时逐张量、1×128、128×128、微缩放依次是 3.27%、2.40%、2.75%、2.30%，变成 0 的有 325、51、162、16 个；100,000 倍时是 62.5%、13.2%、32.0%、5.70%，逐张量有 29,280 个值（44.9%）变成 0，微缩放只有 1,462 个（2.24%）。四种的 scale 依次是 1、512、4、2,048 个。
      - **为什么是这个顺序。** 一个值的误差看它和谁共用 scale。逐张量时 65,280 个值都和离群通道共用；1×128 时每个 token 只有通道 0 到 127 这一块受连累，256 × 127 = 32,512 个；128×128 受连累的也是这 32,512 个，但一块的 scale 由 128 个 token 里最大的那个离群值定，比 1×128 每个 token 用自己的大；微缩放每个 token 只有通道 0 到 31 受连累，256 × 31 = 7,936 个（本页的读法）。
      - **代价。** scale 越多越占地方（每个值 1/2048、1/4、1/512、1/4 bit）；更要紧的是矩阵乘。沿内维分组的 scale 不能在乘完以后一次乘上，标准的 FP8 矩阵乘不支持（2412.19437 v2 §3.3.2），DeepSeek-V3 在提升到 FP32 时一段一段地乘；逐张量只有一个 scale，最后乘一次就行。微缩放要硬件支持，2506.08027 v2 说 Blackwell 上 MXFP8 的吞吐是 BF16 的 2 倍。转置也要重新量化：2310.10537 v3 §3 说转换成 `MX` 格式和转置不能交换次序，2506.08027 v2 §3.2.1 每个张量存两份，分别沿行和列量化。
      - **怎样选。** 激活的离群值集中在少数通道，用 1×128 或微缩放；权重的分布平稳，128×128 就够，转置以后还是同一组块，前向和反向能用同一份（本页的读法）。激活的梯度在 token 之间很不均匀，DeepSeek-V3 附录 B.2 说按块（128×128）量化它时，一个约 16B 参数、训了约 300B token 的 MoE 发散了，所以它和激活一样按 1×128 量化（反向按 128×1）。
  - id: fp8t-fp4
    type: 开放
    q: FP4 训练现在卡在哪里？NVFP4 和 MXFP4 的配方比 FP8 多做了什么？损失和 BF16 对得上，是不是就够了？
    a: |
      - **格式。** NVFP4 每 16 个值共用一个 `E4M3` 的 scale，整个张量再乘一个 FP32 的 scale（2509.25149 v2 §2）；MXFP4 每 32 个值共用一个 2 的幂。FP4 的 `E2M1` 只有 0 到 6 的 8 个非负值，格式本身见「激活量化与低精度格式：SmoothQuant、FP8、FP4 与 KV 量化」那一页。
      - **NVFP4 的配方。** 2509.25149 v2 §4：约 15% 的线性层留在高精度，大多在网络的最后（12B 的模型留了 16%）；只对 Wgrad 的输入做 16 × 16 的随机 Hadamard 变换；权重按 16 × 16 的二维块定 scale；梯度用随机舍入，权重和激活用就近舍入。12B 参数、10 万亿 token：稳定阶段损失的相对误差一直低于 1%，学习率衰减到最后略高于 1.5%；`MMLU-pro` 62.58%，FP8 的基线是 62.62%（v2 摘要）。它的 FP8 基线是 DeepSeek 式的，权重 128×128、激活和梯度 1×128（附录 A.1）。8B 的模型上，MXFP4 要多训 36% 的 token 才赶上 NVFP4 的损失（§5）。论文只讲方法，没有测训练的速度。
      - **卡在 Wgrad。** 2605.09825 v4 在原生支持 MXFP4 的 `AMD Instinct MI355X` 上从头训练 Llama 3.1-8B（C4 数据，训到验证困惑度 3.3），和 FP8 的基线比要多用的 token：只有前向用 MXFP4 时多 8% 到 9%，加上 Dgrad 多 10% 到 11%，再加上 Wgrad 多 26% 到 27%。量化 Wgrad 以后，随机舍入和随机的 Hadamard 变换都训不到目标，确定的 Hadamard 变换把它拉回 8% 到 9%。MXFP4 加 16 维的 Hadamard 比 FP8 每步快 20%，算上多用的 token，端到端快 9% 到 10%（表 2）。
      - **RL 的 rollout。** 2601.18150 v2 在 veRL 里用分块的 FP8 做 rollout（线性层权重和激活都是 8 位，KV cache 也用 FP8），配上重要性采样的修正，rollout 的吞吐最多高 44%，学习过程和 BF16 差不多；推理端和训练端精度不同带来的偏差见「训推不一致与修正」那一页。
      - **追问：损失对得上就够了吗？** 2026 年的 2611.12832（2 位作者，只看了摘要）：摘要说，在合成的人物传记上从头训练（模拟 4 位的矩阵乘），只有传记和混进网页文本两种设定下，NVFP4 要比 BF16 多见 1.32 倍和 1.52 倍的次数才记得住同样多的事实，验证损失只差 0.5% 和 2%；摘要说，评估低精度的配方时，除了损失也该测罕见的事实学得多快。同年的 2610.24343（10 位作者，只看了摘要）：摘要说，它比较了 8B 稠密和 `30B-A3B` 的 MoE、最多 1 万亿 token 的几种 NVFP4 配方，每一项技巧都让损失曲线变好，留一些高精度的层是必要的，反向里不是每个张量都同样需要去偏。同年的 2607.04422 v2（6 位作者，只看了摘要）：摘要说，3B 参数、64B token 的预训练里，BF16 和它的全栈 FP4 方案损失是 2.267 和 2.286，差 0.838%，平均准确率低 0.10 个百分点。
      - **追问：RL 里整条流水线都用低精度呢？** 2026 年的 2609.22870（8 位作者，只看了摘要）：摘要说，整条流水线都用 FP8 的 RL 还会训练不稳，训练中途熵突然升高、输出乱码；原因是 FP8 的量化噪声扭曲了重要性比，把负优势的 token 推出信任域，它们的梯度被错误地清零。摘要说，它的 Calibrated Clipping 让 FP8 的截断边界对齐 BF16 的分布，在 GRPO 和 DAPO、8B 到 32B 的模型上消除了熵的突升。同年的 2607.26515 v2（13 位作者，只看了摘要）：摘要说，FP4 的 RL 掉点主要来自 rollout 的激活量化，不是训练端；只把训练的策略换回高精度、rollout 留在 FP4，反而比全用 FP4 更差；Qwen2.5-3B 上它把和 BF16 的准确率差距从 3.59% 缩到 1.39%。
  - id: fp8t-handwrite
    type: 手撕
    q: 用 NumPy 在 CPU 上写块缩放的 FP8 矩阵乘：$X$ 每个 token 每 128 个通道一个 scale，$W$ 每 128 × 128 一个，舍入到 `E4M3`（就近、恰在中间取尾数偶的一边、超过 448 截到 448），沿内维每 128 个一段，乘完乘上两边的 scale，用 FP32 累加；再写 delayed scaling，每一步的 scale 用前面若干步 amax 的最大值。怎样验证？
    a: |
      - **代码。**
        ```python
        import numpy as np


        def e4m3(v):
            v = np.asarray(v, dtype=np.float64)
            a = np.abs(v)
            step = np.ldexp(1.0, np.maximum(np.frexp(a)[1] - 1, -6) - 3)
            return np.copysign(np.minimum(np.round(a / step) * step, 448.0), v)


        def quant(x, br, bc):
            q = np.empty_like(x)
            s = np.empty((-(-x.shape[0] // br), -(-x.shape[1] // bc)))
            for a in range(s.shape[0]):
                for b in range(s.shape[1]):
                    rows, cols = slice(a * br, (a + 1) * br), slice(b * bc, (b + 1) * bc)
                    amax = np.abs(x[rows, cols]).max()
                    s[a, b] = amax / 448 if amax > 0 else 1.0
                    q[rows, cols] = e4m3(x[rows, cols] / s[a, b])
            return q, s


        def fp8_matmul(x, w):
            qx, sx = quant(np.asarray(x, dtype=np.float64), 1, 128)
            qw, sw = quant(np.asarray(w, dtype=np.float64), 128, 128)
            acc = np.zeros((qx.shape[0], qw.shape[1]), dtype=np.float32)
            for c in range(sx.shape[1]):
                part = qx[:, 128 * c:128 * (c + 1)] @ qw[128 * c:128 * (c + 1)]
                scale = np.outer(sx[:, c], np.repeat(sw[c], 128)[:qw.shape[1]])
                acc += (part * scale).astype(np.float32)
            return acc


        def delayed_scales(amaxes, window):
            out = []
            for t, a in enumerate(amaxes):
                m = max(amaxes[max(0, t - window):t] or [a])
                out.append(m / 448 if m > 0 else 1.0)
            return out
        ```
      - **要点。** `np.frexp` 给出指数，正规数的间隔是它所在的 2 的幂的 1/8，比 $2^{-6}$ 小的按次正规数的 $2^{-9}$；`np.round` 恰在中间时取偶数。边上不够一块时切片自己变短。一段里是网格值的乘加，网格值都是 $2^{-9}$ 的整数倍、绝对值不超过 448，128 个乘积的和是 $2^{-18}$ 的整数倍、绝对值小于 $2^{25}$，float64 里怎么加都精确（本页推的）。delayed scaling 第 0 步没有历史，这里用它自己的 amax（本页的写法）。
      - **易错。** scale 写成 448/amax（那是 Transformer Engine 的 scaling factor，乘在转换之前，是本页 $\gamma$ 的倒数）；拿 `E5M2` 的 57,344 当最大值；1×128 沿错了维（沿 token 切）；边上的块没对齐；不截就转 `float8_e4m3fn`（`torch` 2.12.0 上超过 464 的数变成 NaN，2.15.0 截到 ±448）；乘完只乘一边的 scale；delayed scaling 用了这一步自己的 amax，或窗口差一。
      - **怎样验证。** `E4M3` 的 127 个非负有限值原样不动，两个值的中点取尾数偶的一边；和 `torch` 2.12.0、2.15.0 先截到 ±448 再转 `float8_e4m3fn` 的结果逐个比（输入先转成 float32：两个版本都把 float64 先舍入到 float32 再转，1.0625 加 $2^{-30}$ 会得到 1，精确的舍入是 1.125）；每块的 amax 落在 448；每块里都有一个 14 的整数数据上 scale 是 $2^{-5}$，结果和 $XW$ 一样；amax 突然变大时 delayed scaling 截掉、current scaling 不截，窗口的两端。
papers:
  - { title: "FP8 Formats for Deep Learning", arxiv: "2209.05433", year: 2022 }
  - { title: "Microscaling Data Formats for Deep Learning", arxiv: "2310.10537", year: 2023 }
  - { title: "FP8-LM: Training FP8 Large Language Models", arxiv: "2310.18313", year: 2023 }
  - { title: "OCP Microscaling Formats (MX) Specification, Version 1.0", url: "https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf", year: 2023 }
  - { title: "Scaling FP8 training to trillion-token LLMs", arxiv: "2409.12517", year: 2024 }
  - { title: "DeepSeek-V3 Technical Report", arxiv: "2412.19437", year: 2024 }
  - { title: "Towards Fully FP8 GEMM LLM Training at Scale", arxiv: "2505.20524", year: 2025 }
  - { title: "Recipes for Pre-training LLMs with MXFP8", arxiv: "2506.08027", year: 2025 }
  - { title: "Pretraining Large Language Models with NVFP4", arxiv: "2509.25149", year: 2025 }
  - { title: "FP8-RL: A Practical and Stable Low-Precision Stack for LLM Reinforcement Learning", arxiv: "2601.18150", year: 2026 }
  - { title: "Pretraining large language models with MXFP4 on Native FP4 Hardware", arxiv: "2605.09825", year: 2026 }
  - { title: "Full-Stack FP4: Stable LLM Pretraining with Quantized Projections, Optimizers, and Attention", arxiv: "2607.04422", year: 2026 }
  - { title: "HiFloat4 Format for End-To-End Reinforcement Learning Post-Training of Large Language Models", arxiv: "2607.26515", year: 2026 }
  - { title: "Towards Full Pipeline FP8 Reinforcement Learning for LLMs", arxiv: "2609.22870", year: 2026 }
  - { title: "Pretraining Transformers with Quantized Softmax in Attention", arxiv: "2609.33591", year: 2026 }
  - { title: "Delta-Matching: Closing the Final Gap of Native 8-bit Training for LLMs", arxiv: "2609.37852", year: 2026 }
  - { title: "What Matters for NVFP4 Training? A Comparative Study of Low-Precision Pretraining Recipes", arxiv: "2610.24343", year: 2026 }
  - { title: "FLAMIA: FLAsh MIcroscaling Attention for Fast and Causally Safe Training on Blackwell", arxiv: "2611.03344", year: 2026 }
  - { title: "What the Loss Curve Misses: FP4 Pretraining Slows the Acquisition of Rare Facts", arxiv: "2611.12832", year: 2026 }
  - { title: "Transformer Engine 2.21 documentation: Common API (DelayedScaling)", url: "https://docs.nvidia.com/deeplearning/transformer-engine-releases/release-2.21/api/common.html", year: 2026 }
related: [activation-fp8-fp4, expert-parallel, optimizer-memory, train-inference-mismatch]
reviewed: false
updated: 2026-12-23
---

import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import Fp8ScaleExplorer from '@/components/viz/Fp8ScaleExplorer';

## 直觉

FP8 矩阵乘的理论速度是 BF16 的两倍。2412.19437 v2 §3.3.1 说 DeepSeek-V3 把一个线性层的三个矩阵乘（前向、对输入的梯度、对权重的梯度）都换成 FP8 的输入，激活也能按 FP8 存着留给反向。乘出来的结果用 BF16 或 FP32 存，embedding、输出头、归一化、attention 和主参数、梯度、优化器状态留在高精度。

<mark>`E4M3` 最大只有 448，转换前要给一块值乘一个 scale，让这块里最大的值落到 448 附近；整个张量一个 scale 时，一个离群值把 scale 撑大，同一张量里的小值就被挤成 0 或只剩很少的有效位。块切得越细，离群值连累的值越少，代价是 scale 越多，矩阵乘也要沿内维一段一段地乘上 scale。</mark>

DeepSeek-V3 给激活每个 token 每 128 个通道一个 scale、给权重每 128 × 128 一个，所有张量都用 `E4M3`，在线算每块的最大值，每 128 个元素把 Tensor Core 的部分和提升到 FP32 累加（§3.3.2）。Blackwell 支持的微缩放格式把块缩到 32 个值，scale 只能是 2 的幂。另一条路是 delayed scaling：用前几步的最大值定这一步的 scale，省一次读数据，但最大值突然变大时这一步会被截掉。FP4 训练的块更小，还要再加几样东西才训得稳。

FP8、FP4 这些格式本身和推理时的量化，见「激活量化与低精度格式：SmoothQuant、FP8、FP4 与 KV 量化」那一页。SwiGLU 怎样在长时间训练后放大离群值，见「FFN 与 GLU 变体（SwiGLU）」那一页。优化器状态和主参数各占几个字节，见「优化器状态与显存：8-bit 优化器、GaLore 与主参数」那一页。RL 的 rollout 用 FP8、训练用 BF16 时两边的概率差多少，见「训推不一致与修正」那一页。

## 图示

<Fp8ScaleExplorer client:visible />

同一个激活矩阵按四种粒度定 scale、转成 `E4M3` 再还原。横轴是离群通道乘上的六档倍数，每档四根条，条高是离群通道以外的值的平均相对误差（纵轴取对数，变成 0 的值算 100%），当前那一档垫着灰底；读数给出每种粒度 scale 的个数、每个值摊的 scale 位数、平均误差和变成 0 的个数。指着一种粒度的条、图例里它的色块或它那一行读数，这一种的六根条、色块和读数一起亮起来，本页「手撕」一节的代码里对应的那一行也亮。初值是 1,000 倍：逐张量 3.27%、1×128 2.40%、128×128 2.75%、微缩放 2.30%，变成 0 的依次是 325、51、162、16 个；拖到 100,000 倍，逐张量的误差到 62.5%，44.9% 的值变成 0。

<Callout type="warn">

图是示意：$X$ 是 256 × 256 的合成激活（每个值是 mulberry32 的四个均匀随机数之和减 2），只有第 20 个通道乘上倍数；128×128 本来是 DeepSeek-V3 给权重的分组，这里放在同一个 $X$ 上只为比较。前三种的 scale 是 amax/448，位数按 FP32 记，图里用 64 位浮点算；微缩放照 2506.08027 v2 附录 A.1 把 amax/448 向上取到 2 的幂。条高是离群通道以外 65,280 个值的相对误差的平均，按这些设定精确算出；离群通道自己的误差不在图里。图里只有量化，没有矩阵乘和累加。

</Callout>

## 推导

**记号。** $X$ 是一个线性层的输入（激活），每行一个 token、每列一个通道；$W$ 是它的权重，行是输入通道、列是输出通道；$Y = XW$ 是输出，$\nabla Y$、$\nabla X$、$\nabla W$ 是损失对它们的梯度；矩阵乘里被加起来的那一维叫内维，写成文字。$x$ 是某个张量里的一个值，$\hat x$ 是它量化再还原以后的值；$\mathrm{amax}$ 是一块里绝对值的最大值，$\gamma$ 是这块的 scale，$\mathrm{e4m3}(\cdot)$ 是就近舍入到 `E4M3`（恰在中间取尾数偶的一边，超过 448 截到 448）。$N_C$ 是 DeepSeek-V3 提升累加的间隔（2412.19437 v2 §3.3.2 的写法）。delayed scaling 的历史长度写成文字，Transformer Engine 记作 `amax_history_len`。「激活量化与低精度格式：SmoothQuant、FP8、FP4 与 KV 量化」那一页的 $X$、$W$ 和本页一样，它的 $s$ 是 SmoothQuant 的平滑因子，NVFP4 的两级 scale 记作 $s_{enc}$、$s_b$。「优化器状态与显存：8-bit 优化器、GaLore 与主参数」那一页的 $W$ 是 $d_{\text{out}}\times d_{\text{in}}$，行是输出，和本页的 $W$ 差一个转置。「集合通信与数据并行：通信原语、all-reduce 的算法与 DDP 的分桶」那一页的 $\gamma$ 是 Thakur 等的每字节归约时间，$X$ 是 Patarasuk 和 Yuan 的元素数。「张量并行与序列并行：Megatron 的列切、行切与 SP」那一页的 $Y$ 是 GeLU 的输出。「ZeRO-1/2/3 与 FSDP」那一页的 $W$、$\nabla W$ 是一层的参数分片和梯度分片。「流水线并行：GPipe、1F1B、交错调度、zero bubble 与 DualPipe」那一页的 $W$ 是 DeepSeek-V3 技术报告表 2 里对权重的梯度那部分的时间。「上下文并行：Ring Attention、Ulysses 与因果负载均衡」那一页的 $x$ 是一行里的一个分数。

**scale 和变成 0 的门槛。** 一块的 scale 把它最大的值放到 448：

$$
\gamma = \frac{\mathrm{amax}}{448},\quad \hat x = \gamma\cdot\mathrm{e4m3}(x/\gamma)
$$

`E4M3` 的正规数从 $2^{-6}$ 到 448，比 $2^{-6}$ 小的是间隔 $2^{-9}$ 的次正规数（2209.05433 v2 表 1）；相邻两个 2 的幂之间有 8 个格点，间隔是下面那个 2 的幂的 1/8，正规数的相对误差不超过 $2^{-4}$。所以 $\lvert x\rvert < 2^{-6}\gamma$ 的值只剩次正规数的精度，$\lvert x\rvert \le 2^{-10}\gamma$ 的值落在 0 和 $2^{-9}$ 的中点以下（恰在中点时取偶数，也是 0），直接变成 0（本页推的）。离群值让 amax 变大几倍，这两个门槛就跟着变大几倍。

**四种粒度。** 逐张量整个矩阵一个 scale；DeepSeek-V3 给激活每个 token 每 128 个通道一个（1×128），给权重每 128 个输入通道 × 128 个输出通道一个（128×128，§3.3.2）。§3.3.2 没写这两种 scale 的格式，本页按 FP32 记；「专家并行与 all-to-all：dispatch / combine、DeepEP 与训练时的负载」那一页 FP8 dispatch 每份的 56 个缩放因子是 224 字节，正是每个 4 字节。MXFP8 每 32 个值一个 8 位的 `E8M0`，只能是 $2^{-127}$ 到 $2^{127}$ 的 2 的幂（`OCP` 的 `MX` 规范 v1.0 §5.4.1）。规范 §6.3 建议（should，不是必须）取不超过 amax 的最大的 2 的幂、再除以元素格式能表示的最大的 2 的幂，就是 2310.10537 v3 算法 1 的 $2^{\lfloor\log_2\mathrm{amax}\rfloor - 8}$；这样缩放后块里最大的值落在 $[256, 512)$，超过 448 的被截掉。2506.08027 v2 附录 A.1 改成把 amax/448 向上取到 2 的幂（低于 $2^{-127}$ 时取 $2^{-127}$），除以它以后不会超过 448：

$$
\gamma_{\text{MX}} = 2^{\lceil\log_2(\mathrm{amax}/448)\rceil}
$$

它说向上取对预训练最好；v2 的图 5 在 843M 的模型上比较两种取法，只有曲线，v1 §3.1 说 `OCP` 的取法会发散，或和 BF16 的差距越拉越大。FP32 的 scale 摊到每个值上，逐张量几乎是 0，1×128 是 1/4 bit，128×128 是 1/512 bit；MXFP8 每个值 8 + 8/32 = 8.25 bit。

**沿内维分组。** 三个矩阵乘的内维不一样：

$$
\begin{aligned}
Y &= XW \\
\nabla X &= \nabla Y\,W^\top \\
\nabla W &= X^\top\,\nabla Y
\end{aligned}
$$

前向沿 $X$ 的通道加，Dgrad 沿输出通道加，Wgrad 沿 token 加。2412.19437 v2 §3.3.2 的 scale 是沿内维分组的，标准的 FP8 矩阵乘不支持：乘完以后每一段要乘上它自己的两个 scale。所以前向按 1×128 存的激活，到 Wgrad 时要沿 token 分组，DeepSeek-V3 附录 B.2 说激活在前向按 1×128、反向按 128×1，激活的梯度也一样；§3.5.2 说反向要把它读出来、反量化、转置、重新量化成 128×1 再存回去。权重的 128×128 块转置以后还是同一组块，前向和 Dgrad 能用同一份（本页的读法）。

**累加和提升。** §3.3.2：H800 上 FP8 矩阵乘在 Tensor Core 里的累加只保留约 14 位，两个随机矩阵、内维 4,096 时最大相对误差接近 2%（初步测试）。DeepSeek-V3 每 $N_C = 128$ 个元素（4 个 `WGMMA`）把部分和拷到 CUDA core 的 FP32 寄存器里累加，scale 在这时乘上；它说一个 warpgroup 做提升时另一个可以接着做矩阵乘，128 是明显提高精度又不多花时间的最小间隔。本页的模型（「手撕」一节的 `fp8_matmul`）不模拟 Tensor Core 里约 14 位的累加：一段 128 个乘积精确地加起来（网格值都是 $2^{-9}$ 的整数倍、绝对值不超过 448，和是 $2^{-18}$ 的整数倍、绝对值小于 $2^{25}$，float64 存得下），再乘上两边的 scale、转成 FP32 加进累加器。

**delayed scaling。** 在线算 amax 要先把整块读一遍，再量化。delayed scaling 用前几步的 amax 定这一步的 scale：Transformer Engine 2.21 的 `DelayedScaling` 默认 `amax_history_len=1024`、`amax_compute_algo='max'`，用上一步算好的 scale、记下最近这么多步的 amax，取窗口里最大的；它的 scaling factor 是 $(448/\mathrm{amax})/2^{\text{margin}}$，乘在转换之前，`margin` 默认 0 时是本页 $\gamma$ 的倒数。`FP8-LM` 的附录 A.2（2310.18313 v2）说它不用多读一遍数据，能发挥 FP8 的全部性能，但要把 amax 的历史存成算子的参数；2409.12517 v2 §2 说它假设各步的统计量一样，容易受离群值影响。某一步的 amax 突然变大时，这一步还用着小的 scale，大的值被截到 448；之后窗口里一直记着那个大的 amax，这么多步里小的值都被挤成 0（本页推的，本页的测试核对）。DeepSeek-V3 在线算每块的 amax（§3.3.2），Transformer Engine 也有每一步现算的 `Float8CurrentScaling`。

## 手撕

NumPy，本页的手撕题。`e4m3` 用 `np.frexp` 取指数、按间隔就近舍入（恰在中间取偶数）、超过 448 截到 448，不经过 `torch` 的 float8 类型，float64 的输入也只舍入一次。`block_shape` 给出每种粒度一块的形状，`scale_of` 和 `mx_scale` 给出前三种和微缩放的 scale，`quant_fp8` 逐块量化（边上不够一块时块小一些），返回网格上的值和每块的 scale，`dequant` 把它们乘回来。`fp8_matmul` 按 1×128 和 128×128 量化 $X$、$W$，沿内维每 128 个一段乘、乘上两边的 scale、用 FP32 累加；`delayed_scales` 和 `current_scales` 给出 delayed scaling 和每一步现算的 scale。守卫用到文件开头的 `_check_gran`、`_check_amax`、`_check_matrix`、`_check_shape`、`_check_inner` 和 `_check_history`，报错信息里的数用 `_js` 照 TypeScript 的 `String` 打印。文件后面是图的孪生 `figure_*`（自己带一份 `mulberry32`）；只用 NumPy 和标准库的 `math`、`numbers`、`decimal`。

<AnnotatedCode src="distributed/fp8_training.py" region="main" />

测试（`solutions/distributed/test_fp8_training.py`，在 `torch` 2.12.0 和 2.15.0 上跑过）核对：`e4m3` 让 `E4M3` 的 127 个非负有限值原样不动，126 个中点取尾数偶的一边、中点上下 $2^{-40}$ 倍时各取近的一边，超过 448 的和无穷截到 ±448，和 `src/lib/low-bit.ts` 的单元测试里 `e4m3` 的 15 条一样；网格值、中点和它们两边相邻的 float32、两万个随机数（正态分布乘上 $2^{-14}$ 到 $2^{11}$）上，和 `torch` 先截到 ±448 再转 `float8_e4m3fn` 的结果逐个相同（输入先转成 float32），没有 NaN；不截断时 2.12.0 给 NaN、2.15.0 给 ±448，float64 先舍入到 float32 再转（1.0625 加 $2^{-30}$ 得到 1），`float8_e8m0fnu` 就近取 2 的幂，这些只读出来记下；前三种的 scale 是 amax/448（全是 0 时取 1），微缩放的 scale 是 2 的幂、amax 除以它大于 224 且不超过 448（碰到 $2^{-127}$ 的下限时除外），amax/448 恰好是 2 的幂时就是它自己，两端截在 $2^{-127}$ 和 $2^{127}$；300 × 290 的矩阵上四种粒度的每一块（边上的块小一些）和测试里按下标另算的一样，每块最大的值落在 448（微缩放落在 224 到 448）；图的数据上从 100 倍起误差和变成 0 的个数都是逐张量 > 128×128 > 1×128 > 微缩放；`fp8_matmul` 在每块里都有一个 14 的整数数据上（5 × 300 乘 300 × 200 等四种形状）和 $XW$ 一样，任意的数据上和测试里逐元素写的一遍逐位相同；delayed scaling 在 amax 突然变大时截掉、current scaling 不截，窗口长度 1、3、1,024 时的每一步；计算题里的每个数，和「手撕」答案里的代码在三种形状上和本页的解法逐位一样；`solutions/inference/activation_fp8_fp4.py` 的 `fake_quant_fp8` 和 `solutions/rl-basics/mulberry32.py` 按文件路径载入对照；守卫的两侧，不改调用者的输入；图的孪生和 `src/lib/fp8-scaling.ts`、`tests/unit/fp8-scaling.test.tsx` 的读数逐档对上（读单元测试里的那张表），守卫和错误信息一样。
````

页面里的数都有出处：`E4M3`、`E5M2` 的范围和 §3 的格式建议、GPT 的结果读 2209.05433 v2（论文没有 delayed scaling）；三个矩阵乘、留在高精度的算子、「理论上快一倍」读 2412.19437 v2 §3.3.1，1×128 和 128×128、所有张量都用 `E4M3`、在线的 amax、约 14 位的累加、内维 4,096 时接近 2%、$N_C = 128$ 和 4 个 `WGMMA` 读 §3.3.2（§3.3.2 没写这两种 scale 的格式，本页按 FP32 记，和 expert-parallel 那一页 FP8 dispatch 的 56 个 scale 是 224 字节一致），BF16 的 AdamW 两个矩、FP32 的主参数和梯度、`E5M6`、2 的幂的 scale、FP8 的 dispatch 和 BF16 的 combine 读 §3.3.3，32 个乘积对齐、留最高 14 位和转置要重新量化读 §3.5.2（v2；v1 的这一节写法不同），0.25% 读附录 B.1 的两个消融模型，激活前向 1×128、反向 128×1 和激活的梯度按块量化时发散读附录 B.2，没有不可恢复的 loss spike 读它的摘要（§3.3 的 v1 和 v2 一样）；MX 的 `E8M0` 范围读 `OCP` MX v1.0 §5.4.1，§6.3 是 should，向下取的式子是 2310.10537 v3 的算法 1（它的 §3 说转换和转置不能交换次序，没有 MXFP8 训练的结果）；向上取、只把带权重的矩阵乘换成 MXFP8、每个张量存两份、所有张量 `E4M3`、Blackwell 上 2 倍吞吐读 2506.08027 v2（附录 A.1、§3.2.1、§3.2.2；v2 4 位作者，v1 3 位；它的 8B、15T 是在 Hopper 上模拟的），v1 §3.1 说 `OCP` 的取法会发散；`FP8-LM` 的 6 字节和 16 字节、FP8 的梯度和 all-reduce、附录 A.2 的 delayed scaling 读 2310.18313 v2；2409.12517 v2 §2 和 §5.2；2505.20524 v2 的 43%；NVFP4 的配方和 12B、10T 的数读 2509.25149 v2（§2、§4、§5、附录 A.1 和摘要）；MXFP4 在 `AMD Instinct MI355X` 上的数读 2605.09825 v4（表 2）；veRL 的 44% 读 2601.18150 v2；`DelayedScaling` 的默认值和 scaling factor 读 Transformer Engine 2.21 的文档。变成 0 的门槛 $2^{-10}\gamma$、计算题里的每个数、scale 的位数和 224 字节是本页算的，测试核对；图里的数都是 Task 1 的图按这些设定精确算出的。2026 年 6 月以后的 8 篇只在追问里，都只看了摘要。

Step 4 跳过的那一个测试现在跑：`npm run test:py -- solutions/distributed/test_fp8_training.py`，两个 Python 上都是 `16 passed`。

- [ ] **Step 9: glossary、activation-fp8-fp4、train-inference-mismatch、optimizer-memory、expert-parallel、collectives-ddp、tensor-parallel、zero-fsdp、pipeline-parallel、context-parallel、它们的 spec、README**

先建页面再改别的页的 `related`：`related` 要指向已有的页面，而且必须双向，构建才过。zero-fsdp 那一句原来的分号换成句号：新的半句引了一个带冒号的标题，后面又引了 expert-parallel 的标题，一句话里不能有两个全角冒号（`colons.py`）。

`src/data/glossary.ts`，MXFP4 一条后面登记 MXFP8，详解在本页：

原文：

```ts
      desc: '微缩放（Microscaling）规范里的 4 位格式：每 32 个 FP4 值共用一个 8 位的 scale，scale 只能是 2 的幂，平均每个值 4.25 bit。Blackwell 的 Tensor Core 支持。',
      topic: 'activation-fp8-fp4',
    },
```

改成：

```ts
      desc: '微缩放（Microscaling）规范里的 4 位格式：每 32 个 FP4 值共用一个 8 位的 scale，scale 只能是 2 的幂，平均每个值 4.25 bit。Blackwell 的 Tensor Core 支持。',
      topic: 'activation-fp8-fp4',
    },
    {
      term: 'MXFP8',
      full: 'Microscaling FP8',
      zh: '微缩放 8 位浮点',
      desc: '微缩放（Microscaling）规范里的 8 位格式：每 32 个 FP8 值共用一个 8 位的 scale，scale 只能是 2 的幂，平均每个值 8.25 bit。Blackwell 的 Tensor Core 支持。',
      topic: 'fp8-training',
    },
```

`src/content/topics/inference/activation-fp8-fp4.mdx`，lowbit-kernel 的「**FP4 训练。**」一条末尾接一句指向本页：

原文：

```markdown
两边给同一个 token 的概率差得更多，见「训推不一致与修正」那一页。
```

改成：

```markdown
两边给同一个 token 的概率差得更多，见「训推不一致与修正」那一页。预训练里 FP8、FP4 怎样定 scale、哪些矩阵乘用低精度、什么留在高精度，见「FP8 与 FP4 训练：缩放粒度、DeepSeek-V3 的配方与 MXFP8 / NVFP4」那一页。
```

`src/content/topics/inference/activation-fp8-fp4.mdx`，related 加上本页（4 页）：

原文：

```yaml
related: [weight-quantization, flash-attention, train-inference-mismatch]
```

改成：

```yaml
related: [weight-quantization, flash-attention, train-inference-mismatch, fp8-training]
```

`tests/e2e/activation-fp8-fp4.spec.ts`，测试名多一页：

原文：

```ts
test('the glossary sends INT8, INT4, FP4, MXFP4, NVFP4 and FP8 here; weight-quantization, flash-attention and train-inference-mismatch point here and back', async ({ page }) => {
```

改成：

```ts
test('the glossary sends INT8, INT4, FP4, MXFP4, NVFP4 and FP8 here; weight-quantization, flash-attention, train-inference-mismatch and fp8-training point here and back', async ({ page }) => {
```

`tests/e2e/activation-fp8-fp4.spec.ts`，others 多本页（本页列它为相关、指向它，FP8 的术语卡指向它）：

原文：

```ts
const others = ['inference/weight-quantization', 'inference/flash-attention', 'alignment-rl/train-inference-mismatch'];
```

改成：

```ts
const others = ['inference/weight-quantization', 'inference/flash-attention', 'alignment-rl/train-inference-mismatch', 'distributed/fp8-training'];
```

`src/content/topics/alignment-rl/train-inference-mismatch.mdx`，mismatch-sources 的「**精度**」一条末尾接一句指向本页：

原文：

```markdown
FP8、FP4 这些低精度格式本身见「激活量化与低精度格式：SmoothQuant、FP8、FP4 与 KV 量化」那一页。
```

改成：

```markdown
FP8、FP4 这些低精度格式本身见「激活量化与低精度格式：SmoothQuant、FP8、FP4 与 KV 量化」那一页。训练本身用 FP8 时每个矩阵乘怎样缩放、什么留在高精度，见「FP8 与 FP4 训练：缩放粒度、DeepSeek-V3 的配方与 MXFP8 / NVFP4」那一页。
```

`src/content/topics/alignment-rl/train-inference-mismatch.mdx`，related 加上本页（7 页）：

原文：

```yaml
related: [grpo-variants, kl-estimators, moe-basics, continuous-batching, activation-fp8-fp4, async-rollout]
```

改成：

```yaml
related: [grpo-variants, kl-estimators, moe-basics, continuous-batching, activation-fp8-fp4, async-rollout, fp8-training]
```

`src/content/topics/optimization/optimizer-memory.mdx`，optmem-master 的「**补救。**」一条末尾接一句：优化器状态和主参数留什么精度见本页：

原文：

```markdown
状态很小的优化器（Adafactor、不带动量的 SGD）配随机舍入时，每个参数可以只有几个字节（本页的读法）。
```

改成：

```markdown
状态很小的优化器（Adafactor、不带动量的 SGD）配随机舍入时，每个参数可以只有几个字节（本页的读法）。矩阵乘用 FP8 训练时优化器状态和主参数各留什么精度，见「FP8 与 FP4 训练：缩放粒度、DeepSeek-V3 的配方与 MXFP8 / NVFP4」那一页。
```

`src/content/topics/optimization/optimizer-memory.mdx`，related 加上本页（4 页）：

原文：

```yaml
related: [shampoo-soap, zero-fsdp, qlora]
```

改成：

```yaml
related: [shampoo-soap, zero-fsdp, qlora, fp8-training]
```

`tests/e2e/optimizer-memory.spec.ts`，测试名多一页：

原文：

```ts
test('shampoo-soap, zero-fsdp and qlora list it as related both ways and point here, and it is the sixth page of the module', async ({ page }) => {
```

改成：

```ts
test('shampoo-soap, zero-fsdp, qlora and fp8-training list it as related both ways and point here, and it is the sixth page of the module', async ({ page }) => {
```

`tests/e2e/optimizer-memory.spec.ts`，related 多本页：

原文：

```ts
expect(related).toEqual(['shampoo-soap', 'zero-fsdp', 'qlora']);
```

改成：

```ts
expect(related).toEqual(['shampoo-soap', 'zero-fsdp', 'qlora', 'fp8-training']);
```

`tests/e2e/optimizer-memory.spec.ts`，本页的正文指向它：

原文：

```ts
    ['sft-peft/qlora/', '#interview', `优化器状态本身有多大、怎样把它压到 8 bit 或只在低秩子空间里存，见${TITLE}。`],
```

改成：

```ts
    ['sft-peft/qlora/', '#interview', `优化器状态本身有多大、怎样把它压到 8 bit 或只在低秩子空间里存，见${TITLE}。`],
    ['distributed/fp8-training/', '.prose', `优化器状态和主参数各占几个字节，见${TITLE}。`],
```

`src/content/topics/distributed/expert-parallel.mdx`，ep-a2a-heavy 的「**少发。**」一条里 FP8 dispatch 那一句：scale 怎样定指向本页：

原文：

```markdown
2603.13606 v3 `§IV-B`）；限制每个 token 去的节点数
```

改成：

```markdown
2603.13606 v3 `§IV-B`），scale 怎样定见「FP8 与 FP4 训练：缩放粒度、DeepSeek-V3 的配方与 MXFP8 / NVFP4」那一页；限制每个 token 去的节点数
```

`src/content/topics/distributed/expert-parallel.mdx`，related 加上本页（6 页）：

原文：

```yaml
related: [moe-inference, moe-load-balancing, pipeline-parallel, context-parallel, collectives-ddp]
```

改成：

```yaml
related: [moe-inference, moe-load-balancing, pipeline-parallel, context-parallel, collectives-ddp, fp8-training]
```

`tests/e2e/expert-parallel.spec.ts`，测试名：六页列它为相关：

原文：

```ts
five pages list it as related both ways, and it is the seventh page of the module
```

改成：

```ts
six pages list it as related both ways, and it is the seventh page of the module
```

`tests/e2e/expert-parallel.spec.ts`，related 多本页：

原文：

```ts
expect(related).toEqual(['moe-inference', 'moe-load-balancing', 'pipeline-parallel', 'context-parallel', 'collectives-ddp']);
```

改成：

```ts
expect(related).toEqual(['moe-inference', 'moe-load-balancing', 'pipeline-parallel', 'context-parallel', 'collectives-ddp', 'fp8-training']);
```

`tests/e2e/expert-parallel.spec.ts`，本页列它为相关：

原文：

```ts
    ['distributed/context-parallel/', null, '', 1],
  ] as const satisfies
```

改成：

```ts
    ['distributed/context-parallel/', null, '', 1],
    ['distributed/fp8-training/', null, '', 1],
  ] as const satisfies
```

`tests/e2e/expert-parallel.spec.ts`，首页卡片的数移到本页的 spec：

原文：

```ts
  await expect(page.locator('article[data-topic="expert-parallel"]')).toContainText('5 道面试题 · 含手撕');
  // 首页的「分布式训练 / Infra」卡片：7 个知识点、6 + 6 + 6 + 5 + 6 + 5 + 5 = 39 道题
  await page.goto('');
  await expect(page.locator('a[data-module="distributed"]')).toContainText('7 个知识点 · 39 题');
```

改成：

```ts
  await expect(page.locator('article[data-topic="expert-parallel"]')).toContainText('5 道面试题 · 含手撕');
```

`src/content/topics/distributed/collectives-ddp.mdx`，「记号」里 Thakur 的 $\gamma$ 那一句后面接本页的 $\gamma$（只动这一句）：

原文：

```markdown
$\gamma$ 是 Thakur 等的每字节归约时间，本页的式子不计。
```

改成：

```markdown
$\gamma$ 是 Thakur 等的每字节归约时间，本页的式子不计；「FP8 与 FP4 训练：缩放粒度、DeepSeek-V3 的配方与 MXFP8 / NVFP4」那一页的 $\gamma$ 是一块的 scale。
```

`src/content/topics/distributed/collectives-ddp.mdx`，「记号」里 Patarasuk 和 Yuan 的 $X$ 那一句后面接本页的 $X$（只动这一句）：

原文：

```markdown
$X$ 是 Patarasuk 和 Yuan 的元素数。
```

改成：

```markdown
$X$ 是 Patarasuk 和 Yuan 的元素数，「FP8 与 FP4 训练：缩放粒度、DeepSeek-V3 的配方与 MXFP8 / NVFP4」那一页的 $X$ 是一个线性层的输入。
```

`src/content/topics/distributed/tensor-parallel.mdx`，「记号」里 $Y$ 那一句后面接本页的 $Y$（只动这一句）：

原文：

```markdown
$Y$ 是 GeLU 的输出，$Z$ 是 MLP 的输出；
```

改成：

```markdown
$Y$ 是 GeLU 的输出（「FP8 与 FP4 训练：缩放粒度、DeepSeek-V3 的配方与 MXFP8 / NVFP4」那一页的 $Y$ 是一个线性层的输出），$Z$ 是 MLP 的输出；
```

`src/content/topics/distributed/zero-fsdp.mdx`，「记号」里分步图的 $W$、$\nabla W$ 那一句后面接本页的 $W$、$\nabla W$（只动这一句）；后面原来的分号换成句号：这一句引了带冒号的本页标题，后面又引 expert-parallel 的标题，一句话里不能有两个全角冒号：

原文：

```markdown
分步图里 $W$、$\nabla W$ 是一层的参数分片和梯度分片；手撕题的代码里
```

改成：

```markdown
分步图里 $W$、$\nabla W$ 是一层的参数分片和梯度分片（「FP8 与 FP4 训练：缩放粒度、DeepSeek-V3 的配方与 MXFP8 / NVFP4」那一页的 $W$、$\nabla W$ 是一个线性层的整个权重和它的梯度）。手撕题的代码里
```

`tests/e2e/zero-fsdp.spec.ts`，「记号」的公式按次序多本页的 W、∇W：

原文：

```ts
'M', '\\beta', 'k', 'n', 'W', '\\nabla W', 'N', 'r',
```

改成：

```ts
'M', '\\beta', 'k', 'n', 'W', '\\nabla W', 'W', '\\nabla W', 'N', 'r',
```

`tests/e2e/zero-fsdp.spec.ts`，定义按次序多本页的那半句：

原文：

```ts
'是一层的参数分片和梯度分片', '卡数写作 n（就是',
```

改成：

```ts
'是一层的参数分片和梯度分片', '是一个线性层的整个权重和它的梯度', '卡数写作 n（就是',
```

`src/content/topics/distributed/pipeline-parallel.mdx`，「记号」里 2412.19437 v2 表 2 的 $F$、$B$、$W$ 那一句后面接本页的 $W$（只动这一句）：

原文：

```markdown
它的 $F$、$B$、$W$ 是一个前向 chunk、一个完整的反向 chunk 和其中对权重那部分的时间，
```

改成：

```markdown
它的 $F$、$B$、$W$ 是一个前向 chunk、一个完整的反向 chunk 和其中对权重那部分的时间（「FP8 与 FP4 训练：缩放粒度、DeepSeek-V3 的配方与 MXFP8 / NVFP4」那一页的 $W$ 是一个线性层的权重），
```

`src/content/topics/distributed/context-parallel.mdx`，「记号」里 $x$ 那一句后面接本页的 $x$（只动这一句）：

原文：

```markdown
$x$ 是一行里的一个分数；
```

改成：

```markdown
$x$ 是一行里的一个分数（「FP8 与 FP4 训练：缩放粒度、DeepSeek-V3 的配方与 MXFP8 / NVFP4」那一页的 $x$ 是某个张量里的一个值）；
```

`tests/e2e/context-parallel.spec.ts`，$x$ 那一句后面接了本页的半句：

原文：

```ts
    '是一行里的一个分数；',
```

改成：

```ts
    '是一行里的一个分数（',
```

`README.md`，联动 key 清单：expert-parallel 的 key 后面接本页的：

原文：

```markdown
`bwd` 是反向的两次 all-to-all）；ppo-dpo-grpo 的
```

改成：

```markdown
`bwd` 是反向的两次 all-to-all）；fp8-training 的 `tensor`、`tile`、`block`、`mx`（那一种粒度的六根条、图例里它的色块和一行读数，对 `fp8_training.py` 里 `block_shape` 给这一种粒度的块形状的那一行；最后一行读数没有 key）；ppo-dpo-grpo 的
```

`README.md`，解法清单：distributed/expert_parallel.py 那一条后面接本页的：

原文：

```markdown
的 32 个读数逐个对上，守卫和错误信息一样（`_js` 打印的数按字面的值核对））、`alignment-rl/ppo_dpo_grpo.py`
```

改成：

```markdown
的 32 个读数逐个对上，守卫和错误信息一样（`_js` 打印的数按字面的值核对））、`distributed/fp8_training.py`（NumPy，测试用 CPU 上的 PyTorch，fp8-training 的手撕题；自己写的 `E4M3` 舍入（就近、恰在中间取尾数偶的一边、超过 448 截到 448）、四种粒度的块形状（逐张量、1×128、128×128、微缩放 1×32）、每块的 scale（amax/448，全是 0 时取 1；微缩放照 2506.08027 v2 附录 A.1 把 amax/448 向上取到 2 的幂，不小于 2 的 −127 次方、不大于 2 的 127 次方）、量化和还原、x 按 1×128、w 按 128×128 量化的矩阵乘（每 128 个内维一段，乘上两边的 scale 以后加进 FP32 的累加器，不模拟 Tensor Core 约 14 位的累加）、delayed scaling（用前面几步 amax 的最大值，第 0 步用它自己的）和 current scaling，图里的读数用 `figure_readouts` 算。测试核对 `E4M3` 的 127 个非负格点、恰在中间的舍入和截断，和 `torch` 2.12.0、2.15.0 先截到 ±448 再从 float32 转 `float8_e4m3fn` 的结果逐个一样（格点、中点、相邻的浮点数和随机的数）；不截就转时两个版本不同（2.12.0 超过 464 的数和无穷变成 NaN，2.15.0 截到 ±448）、float64 先舍入到 float32 再转，`float8_e8m0fnu` 的舍入，都只读不依赖；块形状、scale 和守卫，微缩放 scale 在 2 的幂上和两端；量化在 300 × 290 上和按下标算的块一样，边上的块变短；整数数据上的矩阵乘和 x @ w 一样，任意数据上和逐元素写的参照逐位一样；delayed scaling 在 amax 突然变大时截断、current scaling 不截；计算题和手撕题的答案（手撕题的代码从页面里读出来跑），`activation_fp8_fp4.py` 的 `fake_quant_fp8` 按文件路径读来对照；守卫的两侧、不改调用者的输入；图的孪生和 `src/lib/fp8-scaling.ts`、它的单元测试里六档的读数逐个对上，守卫和错误信息一样（`_js` 打印的数按字面的值核对））、`alignment-rl/ppo_dpo_grpo.py`
```

- [ ] **Step 10: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/fp8-training.spec.ts tests/e2e/activation-fp8-fp4.spec.ts tests/e2e/train-inference-mismatch.spec.ts tests/e2e/optimizer-memory.spec.ts tests/e2e/expert-parallel.spec.ts tests/e2e/collectives-ddp.spec.ts tests/e2e/tensor-parallel.spec.ts tests/e2e/zero-fsdp.spec.ts tests/e2e/pipeline-parallel.spec.ts tests/e2e/context-parallel.spec.ts tests/e2e/glossary.spec.ts`
Expected：`144 page(s) built`；`155 passed`、`1 skipped`，0 failed（本页的 spec 是 `16 passed`）。

E2E 也要抓得住典型的错误。每次只做一处修改，改的是 `npm run build` 以后 `dist/` 里的文件（页面的 HTML、图的 JS、CSS；`_astro/` 下的文件名带内容的哈希，下面写的是演练时的名字，用 `ls dist/_astro/ | command grep -E 'Fp8ScaleExplorer|BaseLayout'` 找到自己构建出来的那两个），跑 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/fp8-training.spec.ts -g "<测试名的开头>"`，看到失败后恢复（先 `cp` 到 `.superpowers/sdd/15c-logs/task-2/`，看完 `cp` 回来，再 `cmp`）；最后一条改完恢复以后再 `npm run build` 一次：

1. `distributed/fp8-training/index.html`：`依次是 3.27%、2.40%、2.75%、2.30%，变成 0 的有` 改成 `依次是 3.27%、2.40%、2.76%、2.30%，变成 0 的有`（对比题的一个数；跑「the code is the 手撕」，desktop）：`1 failed`
2. `distributed/fp8-training/index.html`：`小了 12.8%` 改成 `小了 12.9%`（计算题的一个数；跑「the code is the 手撕」，desktop）：`1 failed`
3. `distributed/fp8-training/index.html`：`大了 56.3%` 改成 `大了 56.2%`（计算题 MXFP8 那一组的数；跑「the code is the 手撕」，desktop）：`1 failed`
4. `distributed/fp8-training/index.html`：`256 × 31 = 7,936` 改成 `256 × 31 = 7,963`（对比题的读法；跑「the code is the 手撕」，desktop）：`1 failed`
5. `distributed/fp8-training/index.html`：`图是示意：` 改成 `图是示意（2609.37852）：`（窗口论文进了说明框；跑「the prose, the callout」，desktop）：`1 failed`
6. `distributed/fp8-training/index.html`：`（5 位作者，只看了摘要）` 改成 `（6 位作者，只看了摘要）`（作者数；跑「the code is the 手撕」，desktop）：`1 failed`
7. `distributed/fp8-training/index.html`：`同年的 2610.24343` 改成 `2026 年的 2610.24343`（同年的；跑「the code is the 手撕」，desktop）：`1 failed`
8. `distributed/fp8-training/index.html`：`是 SmoothQuant 的平滑因子` 改成 `是 scale`（记号的分句；跑「the notation defines」，desktop）：`1 failed`
9. `distributed/fp8-training/index.html`：`2^{\lceil\log_2(\mathrm{amax}/448)\rceil}` 改成 `2^{\lfloor\log_2(\mathrm{amax}/448)\rfloor}`（公式的源码；跑「the prose, the callout」，desktop）：`1 failed`
10. `distributed/fp8-training/index.html`：`&lt; 0.25%` 改成 `&lt; 0.5%`（速览的数；跑「the prose, the callout」，desktop）：`1 failed`
11. `distributed/fp8-training/index.html`：`href="/optimization/optimizer-memory/"` 改成 `href="/optimization/shampoo-soap/"`（related 的一项；跑「the glossary MXFP8」，desktop）：`1 failed`
12. `distributed/fp8-training/index.html`：`平均每个值 8.25 bit` 改成 `平均每个值 8.5 bit`（术语表 MXFP8 的说明；跑「the glossary MXFP8」，desktop）：`1 failed`
13. `distributed/fp8-training/index.html`：`<div class="ac__ln" data-hl="block">` 改成 `<div class="ac__ln" data-hl="tile">`（代码行的 key；跑「the code is the 手撕」，desktop）：`1 failed`
14. `distributed/fp8-training/index.html`：`</mark>` 改成 `</mark><mark>x</mark>`（多一个 mark；跑「the prose, the callout」，desktop）：`1 failed`
15. `index.html`：`8 个知识点 · 44 题` 改成 `8 个知识点 · 45 题`（首页卡片；跑「the glossary MXFP8」，desktop）：`1 failed`
16. `distributed/index.html`：`data-topic="fp8-training"` 改成 `data-topic="fp8-train"`（模块页；跑「the glossary MXFP8」，desktop）：`1 failed`
17. `distributed/collectives-ddp/index.html`：`是一块的 scale。` 改成 `是一块的缩放。`（collectives-ddp 的记号半句；跑「the notation defines」，desktop）：`1 failed`
18. `distributed/context-parallel/index.html`：`是某个张量里的一个值` 改成 `是一个值`（context-parallel 的记号半句；跑「the notation defines」，desktop）：`1 failed`
19. `distributed/expert-parallel/index.html`：`scale 怎样定见` 改成 `scale 见`（expert-parallel 的指路；跑「the glossary MXFP8」，desktop）：`1 failed`
20. `_astro/Fp8ScaleExplorer.gnyQ-zUk.js`：`个 scale（${z[e]}）` 改成 `个 scales（${z[e]}）`（读数的字；跑「the slider track is wider」，desktop）：`1 failed`
21. `_astro/Fp8ScaleExplorer.gnyQ-zUk.js`：`mx:`8 位，2 的幂`` 改成 `mx:`8 位``（微缩放 scale 的格式；跑「the slider track is wider」，desktop）：`1 failed`
22. `_astro/Fp8ScaleExplorer.gnyQ-zUk.js`：`变成 0 的依次是` 改成 `变成 0 的是`（aria-label；跑「the slider track is wider」，desktop）：`1 failed`
23. `_astro/Fp8ScaleExplorer.gnyQ-zUk.js`：`className:n===e?`f8x__tick f8x__tick--cur`:`f8x__tick`` 改成 `className:n===e+1?`f8x__tick f8x__tick--cur`:`f8x__tick``（当前那一档的刻度错一档；跑「the slider track is wider」，desktop）：`1 failed`
24. `_astro/Fp8ScaleExplorer.gnyQ-zUk.js`：`initial:3` 改成 `initial:2`（初值；跑「the slider track is wider」，desktop）：`1 failed`
25. `src/components/viz/Fp8ScaleExplorer.tsx`：`['tile', 110],` 改成 `['tile', 60],`（图例的位置；改源文件再构建：只改 dist 的 JS 时 React 水合不改属性，这一条要改源文件；跑「the figure fits」，desktop）：`1 failed`
26. `_astro/Fp8ScaleExplorer.gnyQ-zUk.js`：`离群通道自己的误差不在图里。` 改成 ``（说明里少一句；跑「the figure fits」，desktop）：`1 failed`
27. `_astro/Fp8ScaleExplorer.gnyQ-zUk.js`：`label:`离群通道的倍数`` 改成 `label:`倍数``（滑块的名字；跑「the slider track is wider」，desktop）：`1 failed`
28. `src/components/viz/Fp8ScaleExplorer.tsx`：`data-hl={g}>` 改成 `data-hl="tile">`（每组的 key 都是 tile；改源文件再构建，理由同 25；跑「each readout row lights」，desktop、mobile）：`2 failed`
29. `_astro/BaseLayout.BeIzqm7A.css`：`.f8x__bar--block{fill:var(--viz-latent);fill-opacity:.4}` 改成 `.f8x__bar--block{fill:var(--viz-latent);fill-opacity:.5}`（128×128 的不透明度；跑「the bars take their colours」，desktop）：`1 failed`
30. `_astro/BaseLayout.BeIzqm7A.css`：`.f8x__chip{stroke:var(--link-hl);stroke-width:1.5px}` 改成 `.f8x__chip{stroke:var(--link-hl);stroke-width:2px}`（亮起来的描边；跑「the bars take their colours」，desktop、mobile）：`2 failed`
31. `_astro/BaseLayout.BeIzqm7A.css`：`.viz-svg .f8x__bar,.viz-svg .f8x__chip{pointer-events:fill}` 改成 `.viz-svg .f8x__bar,.viz-svg .f8x__chip{pointer-events:all}`（条按包围盒接指针；跑「each readout row lights」，desktop）：`1 failed`
32. `_astro/BaseLayout.BeIzqm7A.css`：`,.viz-svg .f8x__grid,.viz-svg .f8x__cur{pointer-events:none}` 改成 `,.viz-svg .f8x__grid{pointer-events:none}`（灰底接指针；跑「each readout row lights」，desktop）：`1 failed`
33. `_astro/BaseLayout.BeIzqm7A.css`：`.f8x__pair--mx{opacity:.25}` 改成 `.f8x__pair--mx{opacity:.3}`（没亮的图例名字；跑「each readout row lights」，desktop）：`1 failed`
34. `_astro/BaseLayout.BeIzqm7A.css`：`.f8x__row-read[data-hl-on]{background:color-mix(in srgb, var(--link-hl) 22%, transparent)}` 改成 `.f8x__row-read[data-hl-on]{}`（亮的读数行没底色；跑「the bars take their colours」，desktop）：`1 failed`
35. `_astro/BaseLayout.BeIzqm7A.css`：`.viz-svg .f8x__tick--cur{fill:var(--text);font-weight:600}` 改成 `.viz-svg .f8x__tick--cur{fill:var(--text);font-weight:600;font-size:40px}`（当前刻度的字压住别的；跑「the figure fits」，desktop）：`1 failed`

`related` 改成单向的（比如去掉 activation-fp8-fp4 的 `fp8-training`）不在上面：构建就失败。

前面是本页的数、窗口论文、作者数、「同年的」、记号的分句、公式的源码、速览、`related`、glossary 的 `MXFP8`、代码行的 key、`mark`、首页卡片、模块页和另外三页的半句话与指针；后面是 Task 1 的组件（读数的字、微缩放 scale 的格式、读屏说明、当前那一档、初值、图例的位置、图注、滑块的名字、每组的 key）和 CSS（不透明度、点亮的描边、只按内部接指针、灰底不接指针、图例变淡、读数行的底色、刻度的字）。

`related` 改成单向的（比如去掉 expert-parallel 的 `fp8-training`）不在上面：构建就失败。

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  155 passed (155)`、`Tests  1591 passed (1591)`（和 Task 1 一样）；pytest `1566 passed`（多了 `test_fp8_training.py` 的 16 个）；`144 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（没有这个 venv 就跳过）
Expected：`1566 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1972 passed`、`12 skipped`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 218、对比 125、计算 116、开放 123、手撕 96，共 678 题（多了本页的 5 道：概念、计算、对比、开放、手撕各 1）。

Run: `python3 -c 'import re;s=open("dist/index.html",encoding="utf-8").read();t=re.sub(r"<[^>]+>"," ",s);t=re.sub(r"\s+"," ",t);[print(m) for m in re.findall(r"(分布式训练 / Infra) (\d+ 个知识点 · \d+ 题|待补充)",t)]'`
Expected：`('分布式训练 / Infra', '8 个知识点 · 44 题')`。

Run: `command grep -n "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少\|乘以\|单作者\|省.*倍\|慢.*倍" src/content/topics/distributed/fp8-training.mdx solutions/distributed/fp8_training.py solutions/distributed/test_fp8_training.py tests/e2e/fp8-training.spec.ts`
Expected：没有输出。

Run: `command grep -n '@step:[0-9]* .*：' solutions/distributed/fp8_training.py`
Expected：没有输出。

本页按 id 引用的论文都在 `papers` 里，`papers` 里的每一篇正文都引到了，2026 年 6 月以后的 id 只出现在答案里：

```bash
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))))' src/content/topics/distributed/fp8-training.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' src/content/topics/distributed/fp8-training.mdx
```

Expected：`fp8-training.mdx [] []`，第二行 `[]`。

每句话最多一个全角冒号：

Run: `python3 .superpowers/sdd/10c-logs/colons.py src/content/topics/distributed/fp8-training.mdx solutions/distributed/fp8_training.py solutions/distributed/test_fp8_training.py src/content/topics/inference/activation-fp8-fp4.mdx src/content/topics/optimization/optimizer-memory.mdx src/content/topics/distributed/expert-parallel.mdx src/content/topics/distributed/collectives-ddp.mdx src/content/topics/distributed/tensor-parallel.mdx src/content/topics/distributed/zero-fsdp.mdx src/content/topics/distributed/pipeline-parallel.mdx src/content/topics/distributed/context-parallel.mdx`
Expected：没有输出。（train-inference-mismatch 在开始前就有一句「测试检查：」带两个冒号，本任务没碰那一句，不在这里查。）

页面里的全大写缩写都登记过（`MXFP8` 是本任务登记的，`FP8`、`BF16`、`MXFP4`、`NVFP4`、`FP4`、`MoE` 等是以前的；`E4M3`、`E5M2`、`E5M6`、`E8M0`、`WGMMA`、`OCP`、`MX`、`FP8-LM`、`QKV`、`MMLU-pro`、`B200`、`B300`、`AMD Instinct MI355X`、`30B-A3B` 写在反引号里）：

Run: `python3 -I .superpowers/sdd/15c-logs/scripts/abbrmdx.py src/data/glossary.ts src/content/topics/distributed/fp8-training.mdx src/content/topics/inference/activation-fp8-fp4.mdx src/content/topics/alignment-rl/train-inference-mismatch.mdx src/content/topics/optimization/optimizer-memory.mdx src/content/topics/distributed/expert-parallel.mdx src/content/topics/distributed/collectives-ddp.mdx src/content/topics/distributed/tensor-parallel.mdx src/content/topics/distributed/zero-fsdp.mdx src/content/topics/distributed/pipeline-parallel.mdx src/content/topics/distributed/context-parallel.mdx`
Expected：每个文件后面都是 `[]`。

Run: `npm run build 2>&1 | command grep -ciE "unrecognized|strict mode"`
Expected：`0`。

- [ ] **Step 12: 量公式、代码块和图**

起预览：`npx astro preview --port 4399 --host 127.0.0.1`（用 `lsof -nP -t -iTCP:4399 -sTCP:LISTEN` 找到监听的 PID，`ps -o command= -p <PID>` 确认是本仓库的 `astro preview`）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs distributed/fp8-training/ inference/activation-fp8-fp4/ alignment-rl/train-inference-mismatch/ optimization/optimizer-memory/ distributed/expert-parallel/ distributed/collectives-ddp/ distributed/tensor-parallel/ distributed/zero-fsdp/ distributed/pipeline-parallel/ distributed/context-parallel/; done`
Expected：两种配色一样。本页 `tables=[] displays=3 cut=0 minDisplaySlack=492 pageOverflow=0`，390 下 `pageOverflow=0 scrollingDisplays=0`；activation-fp8-fp4（`tables=[{"cw":760,"nat":671,"slack":89}] displays=6 cut=0 minDisplaySlack=419`）、optimizer-memory（`displays=5 cut=0 minDisplaySlack=426`）、expert-parallel（`displays=1 cut=0 minDisplaySlack=594`）、collectives-ddp（`displays=4 cut=0 minDisplaySlack=431`）、tensor-parallel（`tables=[{"cw":760,"nat":709,"slack":51}] displays=6 cut=0 minDisplaySlack=452`）、pipeline-parallel（`displays=5 cut=0 minDisplaySlack=475`）、context-parallel（`displays=4 cut=0 minDisplaySlack=461`）390 下都是 `pageOverflow=0 scrollingDisplays=0`；train-inference-mismatch（`displays=4 cut=0 minDisplaySlack=200`，390 下 `scrollingDisplays=2`，两个式子各多出 210px）和 zero-fsdp（`tables=[{"cw":760,"nat":643,"slack":117}] displays=1 cut=0 minDisplaySlack=217`，390 下 `scrollingDisplays=1`，多出 195px）以前就这样，在自己的框里滚动。这九页本任务只加半句话、指针或 `related`，没有动式子。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs distributed/fp8-training/ distributed/`
Expected：1280 下两页都是 `scrollingPre=[] scrollingAc=[]`。390 下本页答案里的代码块多出 388px、AnnotatedCode 多出 308px，都在自己的框里滚动，不算问题（D62）；模块页 `scrollingPre=[] scrollingAc=[]`。

Run: `ORIGIN=http://127.0.0.1:4399/ ALL=1 node .superpowers/sdd/15c-logs/scripts/slack390all.mjs distributed/fp8-training/`
Expected：`displays=3 min390=82`，三个式子的余量依次是 82、175、220px，没有 `LOW` 行。最窄的是 $\gamma$ 和 $\hat x$ 那一行；三个矩阵乘写成 `aligned` 的三行（写成一行时 390 下要多出 78px）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/15c-logs/scripts/svgfit.mjs figure.viz-explorable distributed/fp8-training/`，再加 `PRESS='离群通道的倍数=Home'`（1 倍）和 `PRESS='离群通道的倍数=End'`（100,000 倍）各跑一次
Expected：三次都是 1280 下一行 `svgWidth=704`、390 下一行 `svgWidth=294`，`texts=15`，`pageOverflow=0`，下面没有别的行。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/15c-logs/scripts/sliderw.mjs distributed/fp8-training/`
Expected：十个宽度下滑块的名字都是一行（`h23`），轨道都宽于 100px：390 下 320，480 下 410，600 下 530，601 下 355，700 下 454，800、900、1280、1600 下 554，1024 下 530。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/15c-logs/scripts/valw.mjs distributed/fp8-training/`
Expected：取值「1」（Home）8.2px、「100,000」（End）57.3px，601 和 1280 下在 61px 的一列里，`over=0`、一行（`lines=1.7`）；390 下名字和取值一行，`over=0`。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/15a-logs/ctl/codew.mjs distributed/fp8-training/`
Expected：`"over":[]`（390 下行内代码都不出框，最宽的 `solutions/inference/activation_fp8_fp4.py` 346px）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/15c-logs/scripts/acwide.mjs distributed/fp8-training/`
Expected：一个代码框，`"cw": 758`、`"sw": 758`（不滚动），`"wide": []`。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/15c-logs/scripts/overflow390.mjs distributed/fp8-training/`
Expected：`"out": []`。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/15c-logs/scripts/inlinew.mjs distributed/fp8-training/ inference/activation-fp8-fp4/ alignment-rl/train-inference-mismatch/ optimization/optimizer-memory/ distributed/expert-parallel/ distributed/collectives-ddp/ distributed/tensor-parallel/ distributed/zero-fsdp/ distributed/pipeline-parallel/ distributed/context-parallel/`
Expected：390 下展开全部答案，十页都是 `overflowing=0`（本页 97 个行内式子，最宽 331px，框 350px；activation-fp8-fp4 149 个、344px，train-inference-mismatch 83 个、308px（框 320px），optimizer-memory 222 个、308px，expert-parallel 127 个、274px（框 280px），collectives-ddp 246 个、335px，tensor-parallel 370 个、348px，zero-fsdp 156 个、307px（框 320px），pipeline-parallel 368 个、345px，context-parallel 277 个、344px）。

量完按 PID 停掉预览，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 人工看一遍**

1280 和 390、亮色和暗色各看一遍：横轴是六档倍数，每档四根条，逐张量灰、1×128 主色、128×128 紫、微缩放绿，纵轴取对数（1%、10%、100%），当前那一档垫着灰底、刻度加粗。初值 1,000 倍：读数是逐张量 3.27%、1×128 2.40%、128×128 2.75%、微缩放 2.30%，变成 0 的 325、51、162、16 个；拖到 100,000 倍，逐张量 62.5%、44.9% 的值变成 0。指着一种粒度的条或图例的色块，它的六根条和色块描一圈 `--link-hl`，那一行读数和「手撕」一节代码里 `block_shape` 的那一行亮起来，图例里别的名字变淡。

- [ ] **Step 14: 提交**

```bash
git add solutions/distributed/fp8_training.py solutions/distributed/test_fp8_training.py src/content/topics/distributed/fp8-training.mdx tests/e2e/fp8-training.spec.ts src/data/glossary.ts src/content/topics/inference/activation-fp8-fp4.mdx tests/e2e/activation-fp8-fp4.spec.ts src/content/topics/alignment-rl/train-inference-mismatch.mdx src/content/topics/optimization/optimizer-memory.mdx tests/e2e/optimizer-memory.spec.ts src/content/topics/distributed/expert-parallel.mdx tests/e2e/expert-parallel.spec.ts src/content/topics/distributed/collectives-ddp.mdx src/content/topics/distributed/tensor-parallel.mdx src/content/topics/distributed/zero-fsdp.mdx tests/e2e/zero-fsdp.spec.ts src/content/topics/distributed/pipeline-parallel.mdx src/content/topics/distributed/context-parallel.mdx tests/e2e/context-parallel.spec.ts README.md
git commit -m "feat: fp8-training topic, the eighth page of the distributed module, with FP8 training as DeepSeek-V3 2412.19437 v2 writes it (all three GEMMs of a linear layer, Fprop, Dgrad and Wgrad, on FP8 inputs with BF16 or FP32 outputs and in theory twice BF16, the embedding, the output head, MoE gating, normalisation and attention kept in their precision, §3.3.1; 1×128 groups per token for activations and 128×128 blocks for weights (their scale format not given there, counted as FP32 on the page), E4M3 on every tensor, amax computed online, about 14-bit accumulation on H800 with nearly 2% maximum relative error at an inner dimension of 4,096 in a preliminary test, promotion to FP32 on CUDA cores every N_C = 128 elements, 4 WGMMAs, where both scales are multiplied in, §3.3.2; AdamW moments in BF16, master weights and gradients in FP32, E5M6 for the inputs of the linear layer after attention and power-of-two scales, the dispatch in FP8 and the combine in BF16, §3.3.3; the 32 products aligned and cut to their top 14 bits and the transposed GEMM needing a dequantise, transpose and requantise, §3.5.2 of v2; the relative loss error below 0.25% on the two ablations of about 16B parameters over 1.33T tokens and 230B over 0.9T, appendix B.1; activations quantised 1×128 forward and 128×1 backward and the ~16B MoE diverging with block-wise activation gradients, appendix B.2), the formats as 2209.05433 v2 gives them (E4M3 at most 448 with subnormals down to 2^-9, E5M2 at most 57,344, §3 recommending E4M3 for weights and activations and E5M2 for gradients, no delayed scaling in the paper), the scale gamma = amax/448 and the thresholds derived here (values at most 2^-10 gamma flushed to 0, below 2^-6 gamma only subnormal precision), MX as the OCP MX v1.0 spec writes it (E8M0 from 2^-127 to 2^127, §5.4.1, and §6.3 a should, the floor of 2310.10537 v3 algorithm 1 putting the block top in [256, 512)) against 2506.08027 v2 appendix A.1 rounding amax/448 up (v2 figure 5 only curves on 843M, v1 §3.1 saying the OCP rule diverges or widens the gap; only GEMMs with weights in MXFP8, two copies quantised along rows and columns, E4M3 on all tensors, twice BF16 on Blackwell, the 8B 15T run emulated on Hopper), the scale bits per value (1/2048, 1/4, 1/512 and 1/4, 8.25 for MXFP8, 224 bytes of scales for a 7,168-wide token either way), FP8-LM 2310.18313 v2 (FP8 gradients and all-reduce, 6 bytes a parameter against 16, delayed scaling in appendix A.2), 2409.12517 v2 §2 and §5.2, 2505.20524 v2's 43%, Transformer Engine 2.21's DelayedScaling defaults (amax_history_len 1024, max, its scaling factor (448/amax)/2^margin the inverse of gamma) and Float8CurrentScaling, NVFP4 2509.25149 v2 (16-element blocks with E4M3 scales and an FP32 tensor scale, about 15% of linear layers kept high, 16 × 16 random Hadamard on Wgrad inputs, 2-D weight blocks, stochastic rounding of gradients, 12B over 10T within 1% in the stable phase and slightly over 1.5% at decay, MMLU-pro 62.58 against 62.62, MXFP4 needing 36% more tokens at 8B, no speed measured), 2605.09825 v4 on MXFP4 hardware (8% to 9%, 10% to 11% and 26% to 27% more tokens with Fprop, Dgrad and Wgrad quantised, the deterministic Hadamard back to 8% to 9%, 20% a step and 9% to 10% end to end, table 2), 2601.18150 v2's FP8 rollout at up to 44%, and eight 2026 papers only in follow-ups (2609.37852 v2, 2611.03344, 2609.33591 v3, 2611.12832, 2610.24343, 2607.04422 v2, 2609.22870, 2607.26515 v2, abstracts only); a notation paragraph defining X, W, Y = XW, the gradients, x, x hat, amax, gamma, e4m3, N_C and the inner dimension in words, and naming activation-fp8-fp4's X, W, s, s_enc and s_b, optimizer-memory's transposed W, collectives-ddp's gamma and X, tensor-parallel's Y, zero-fsdp's W and nabla W, pipeline-parallel's W and context-parallel's x; Fp8ScaleExplorer in the figure section with a warning callout that the data are synthetic, the figure-anchored compare question (2.24% to 2.26% at 1 times, 3.27%, 2.40%, 2.75% and 2.30% with 325, 51, 162 and 16 flushed at 1,000 times, 62.5%, 13.2%, 32.0% and 5.70% at 100,000 times with 29,280 and 1,462 flushed, 32,512 and 7,936 values sharing the outlier scale), the calc answer on a hand-sized outlier matrix (gamma 4.46, 0.00872 and 12.8%, 1.95 and 2.34%, the MX scale 8 with 0.0156 and 56.3% and 2,048 and 2.40%, 0.0100 and 0.446%, 0.00977 and 2.34%), and a NumPy solution e4m3, block_shape, scale_of, mx_scale, quant_fp8, dequant, fp8_matmul, delayed_scales and current_scales tested on the 127 E4M3 values, ties and saturation and the 15 e4m3 cases of the low-bit unit test, equal to torch 2.12.0 and 2.15.0 clipping to 448 and casting float32 to float8_e4m3fn on the grid, the midpoints, their float32 neighbours and 20,000 random values, the unclipped casts (NaN on 2.12.0, 448 on 2.15.0), the double rounding through float32 and float8_e8m0fnu only read, the scales and the MX scale at powers of two and both ends, every block of a 300 × 290 matrix against blocks cut by index, the order of the four granularities on the figure data from 100 times on, fp8_matmul equal to XW on grid data and bit for bit to an elementwise reference, delayed scaling saturating on an amax jump at windows 1, 3 and 1,024 and current scaling not, the calc numbers, the handwrite code run against the solution, activation_fp8_fp4.py's fake_quant_fp8 and mulberry32.py loaded by path, the guards on both sides, unchanged inputs and the figure twins equal to src/lib/fp8-scaling.ts and its unit test's table (76 mutations killed on both Pythons), and E2E walking the six settings with their readouts, aria-labels, data-f and band, every bar and legend chip taking the pointer on its fill at 1280 and 390 with elementFromPoint first, a second tap turning it off, the colours and the 1.5px --link-hl stroke in both themes, the readout rows and code lines lighting their granularity, no stray labels at any setting, the code and the five questions item by item, the prose, the callout, the formulas, the overview and the test paragraph, the notation and the other pages' halves, and the window papers only in follow-ups (35 E2E mutations killed); the glossary registers MXFP8 here, activation-fp8-fp4, train-inference-mismatch, optimizer-memory and expert-parallel point here and list it as related, collectives-ddp, tensor-parallel, zero-fsdp, pipeline-parallel and context-parallel name this page's letters in their notation, the module page lists eight pages and the home tile reads 8 topics and 44 questions (the pin moves from expert-parallel's spec), README lists the keys and the solution (Vitest 155 files / 1591, pytest 1566 on torch 2.12.0 and 2.15.0, 144 pages)"
```

---

### Task 3: parallelism-planning 的 Explorable（`ParallelPlanExplorer`）

**推荐模型：** standard（三个新文件照抄；CSS 末尾追加；README 一处按原文插入）

**Files:**
- Create: `src/lib/parallel-plan.ts`、`src/components/viz/ParallelPlanExplorer.tsx`、`tests/unit/parallel-plan.test.tsx`
- Modify: `src/styles/viz.css`（末尾、Task 1 的 `f8x__` 一节后面追加 `ppx__` 一节）、`README.md`（图组件清单，`AbsPosExplorer` 那一条的前面）

**Interfaces:**
- Consumes：`Explorable`（只收滑块；三个滑块都按档的序号，取值用 `format` 显示成那一档的配置、ZeRO 和重算的名字）、`Board`、全站的联动高亮（`data-hl` 和点亮时的 `[data-hl-on]`，和 15a 的 `ActMemExplorer` 一样用透明的接指针矩形）；`src/lib/zero.ts` 的 `BYTES_PER_PARAM`（参数 2、梯度 2、优化器状态 12）、`isSharded` 和类型 `ZeroStage`、`ZeroState`，只读（单元测试用 `vi.doMock` 换掉它们，图跟着变）。
- Produces：
  - `src/lib/parallel-plan.ts`：设定 `PP_PSI`（$7 \times 10^{10}$）、`PP_SHAPE`（`h` 8192、`a` 64、`L` 80、`s` 4096、`b` 1）、`PP_GPUS`（64）、`PP_BATCH`（256，按序列条数）、`PP_HBM`（$80 \times 10^9$）、`PpConfig`（`{ t, p, n }`）、`PP_CONFIGS`（`1 × 1 × 64`、`8 × 1 × 8`、`4 × 2 × 8`、`1 × 8 × 8`、`8 × 8 × 1`）、`PP_ZERO_NAMES`（`DDP`、`ZeRO-1`、`ZeRO-2`、`ZeRO-3`）、`PpRecomp`（`'none' | 'sel' | 'full'`）、`PP_RECOMPS`、`PP_RECOMP_NAMES`（不重算、选择性重算、整层重算）、`PP_INIT`（`{ c: 1, z: 1, r: 1 }`：8 × 1 × 8、ZeRO-1、选择性重算）、`PP_MEM_KEYS`（`param`、`grad`、`optim`、`act`）、`PP_TIME_KEYS`（`compute`、`recomp`、`bubble`）；`ppCheckConfig(c)`、`ppMicroBatches(c)`（$256/(N_{\text{DP}} b)$）、`ppLayerActAt(shape, t, r)`、`ppLayerAct(t, r)`、`ppFirstStageLayers(p, m)`（$(L/p)\min(m, p)$）、`ppState(z, c)`、`ppMemory(c, z, r)`、`ppRatio(r)`（1、$(1 + s/3h)/(1 + s/6h)$、4/3）、`ppBubble(p, m)`（$(p - 1)/(m + p - 1)$）、`ppTime(c, r)`、`ppComm(c, z, r)`（`tp`、`dp`、`pp` 三项字节）、`ppFmt(x)`（0 写成「0」，别的按 10 进制 MB、GB、TB 取三位有效数字，只收 0 和 $[10^6, 999.5 \times 10^{12})$）、`ppPct(r)`（只收 0 和 $[10^{-8}, 1]$）、`PpReadouts` 和 `ppReadouts(ci, z, ri)`（16 个字符串：`cfg`、`m`、`zero`、`re`，四项显存和 `total`、`fit`（`放得下` 或 `放不下`），`bubble`、`recomp`、`compute`，`tp`、`dp`、`pp`）、几何 `PPX`（`W` 400、`H` 150、`TITLE_Y` 14、`Y_MEM` 22、`AXIS_Y` 42、`TICK_Y` 53、`TITLE2_Y` 72、`Y_TIME` 80、`AXIS2_Y` 100、`TICK2_Y` 111、`LEGEND_Y` 128、`LEGEND_Y2` 144、`X0` 8、`BW` 280、`BAR_H` 16、`CAP` $160 \times 10^9$、`GAP` 4、`MINW` 8、`CHIP_W` 6、`CHIP_H` 10）、`ppxMemX(bytes)`、`ppxTimeX(frac)`、`PpSeg`、`ppxMemSegs(mem)`、`ppxTimeSegs(time)`、`ppxSlots(keys)`、`ppxChipX(slot)`、`PPX_TOTAL_X`（328）。越界都抛错，错误信息是英文（`the parallel degrees t, p, N_DP must be positive integers, got …`、`t must divide the heads a = 64, got t = …`、`p must divide the layers L = 80, got p = …`、`N_DP·b must divide the global batch 256, got N_DP = …`、`t·p·N_DP must be the 64 GPUs, got …`、`the ZeRO stage is 0, 1, 2 or 3, got …`、`the recompute mode is none, sel or full, got …` 这一类），Task 4 的 Python 孪生照抄。
  - `src/components/viz/ParallelPlanExplorer.tsx`：命名导出 `ParallelPlanPlot({ ci, z, ri })`、`PP_PARAMS`（三个滑块：key `c`、`z`、`r`，名字「配置 t × p × N_DP」「ZeRO」「重算」），默认导出 `ParallelPlanExplorer`（页面里用 `client:visible`），Explorable 的 `label` 是「64 张卡上的并行配置：拖动 (t, p, N_DP)、ZeRO 和重算，看每张卡的显存、一步的时间和通信怎样变」。
  - 联动 key：`param`、`grad`、`optim`、`act`（显存条）和 `compute`、`recomp`、`bubble`（时间条），各是条里的那一段、条右边它的小格和色块、盖住它们的透明矩形、图例里它的一对（不带 key，点亮别的 key 时变淡）和一行读数；`tp`、`dp`、`pp` 只有一行读数。合计那一行没有 key。Task 4 的解法给十个 key 各挂一行代码。
  - 类名（Task 4 的 E2E 用）：`ppx`（`data-t`、`data-p`、`data-ndp`、`data-m` 是那一档的数，`data-zero` 是 0 到 3，`data-recomp` 是 `none`、`sel`、`full`，`data-fit` 是 1（放得下）或 0）、`ppx__title`、`ppx__axis`、`ppx__cap`（80 GB 的虚线）、`ppx__tick`、`ppx__total`、`ppx__set`（`--param` 等七个）、`ppx__seg`（同上七个）、`ppx__chip`、`ppx__hit`、`ppx__slot`、`ppx__key`、`ppx__pair`（`--param` 等七个）、`ppx__swatch`、`ppx__name`、`ppx__read`、`ppx__row-read`、`ppx__note`，读数的 `b[data-v]`（`param`、`grad`、`optim`、`act`、`total`、`fit`、`m`、`bubble`、`recomp`、`compute`、`tp`、`dp`、`pp`）。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/parallel-plan.test.tsx`：

```tsx
import { readFileSync } from 'node:fs';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it, vi } from 'vitest';
import ParallelPlanExplorer, { ParallelPlanPlot, PP_PARAMS } from '../../src/components/viz/ParallelPlanExplorer';
import { amLayer, AM_SEQS, AM_TPS } from '../../src/lib/act-memory';
import { over, readTokens } from '../../src/lib/contrast';
import {
  PP_BATCH,
  PP_CONFIGS,
  PP_GPUS,
  PP_HBM,
  PP_INIT,
  PP_MEM_KEYS,
  PP_PSI,
  PP_RECOMP_NAMES,
  PP_RECOMPS,
  PP_SHAPE,
  PP_TIME_KEYS,
  PP_ZERO_NAMES,
  PPX,
  PPX_TOTAL_X,
  ppBubble,
  ppCheckConfig,
  ppComm,
  ppFirstStageLayers,
  ppFmt,
  ppLayerAct,
  ppLayerActAt,
  ppMemory,
  ppMicroBatches,
  ppPct,
  ppRatio,
  ppReadouts,
  ppState,
  ppTime,
  ppxChipX,
  ppxMemSegs,
  ppxMemX,
  ppxSlots,
  ppxTimeSegs,
  ppxTimeX,
  type PpRecomp,
} from '../../src/lib/parallel-plan';
import { zeroBytesPerParam, type ZeroStage } from '../../src/lib/zero';

const render = (ci: number, z: number, ri: number) => renderToStaticMarkup(<ParallelPlanPlot ci={ci} z={z} ri={ri} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const ALL = PP_CONFIGS.flatMap((_, ci) => [0, 1, 2, 3].flatMap((z) => [0, 1, 2].map((ri) => [ci, z, ri] as const)));
const GB = 1e9;
// 每种配置一行（顺序同 PP_CONFIGS）；每一项是「ZeRO 的级、重算的档（0 不重算、1 选择性、2 整层）」后面是参数/梯度/优化器状态/激活/合计/放不放得下/bubble/重算/计算/张量并行/数据并行/流水线，
// 数和单位之间的不断行空格写成普通空格；这张表另用 Python 的 Fraction 算过
const TABLE = `00:140 GB/140 GB/840 GB/521 GB/1.64 TB/放不下/0/0/100%/0/276 GB/0 01:140 GB/140 GB/840 GB/91.3 GB/1.21 TB/放不下/0/7.14%/92.9%/0/276 GB/0 02:140 GB/140 GB/840 GB/5.37 GB/1.13 TB/放不下/0/25.0%/75.0%/0/276 GB/0 10:140 GB/140 GB/13.1 GB/521 GB/814 GB/放不下/0/0/100%/0/276 GB/0 11:140 GB/140 GB/13.1 GB/91.3 GB/384 GB/放不下/0/7.14%/92.9%/0/276 GB/0 12:140 GB/140 GB/13.1 GB/5.37 GB/298 GB/放不下/0/25.0%/75.0%/0/276 GB/0 20:140 GB/2.19 GB/13.1 GB/521 GB/676 GB/放不下/0/0/100%/0/689 GB/0 21:140 GB/2.19 GB/13.1 GB/91.3 GB/247 GB/放不下/0/7.14%/92.9%/0/689 GB/0 22:140 GB/2.19 GB/13.1 GB/5.37 GB/161 GB/放不下/0/25.0%/75.0%/0/689 GB/0 30:2.19 GB/2.19 GB/13.1 GB/521 GB/538 GB/放不下/0/0/100%/0/1.65 TB/0 31:2.19 GB/2.19 GB/13.1 GB/91.3 GB/109 GB/放不下/0/7.14%/92.9%/0/1.65 TB/0 32:2.19 GB/2.19 GB/13.1 GB/5.37 GB/22.9 GB/放得下/0/25.0%/75.0%/0/1.65 TB/0
00:17.5 GB/17.5 GB/105 GB/65.1 GB/205 GB/放不下/0/0/100%/1.20 TB/30.6 GB/0 01:17.5 GB/17.5 GB/105 GB/11.4 GB/151 GB/放不下/0/7.14%/92.9%/1.20 TB/30.6 GB/0 02:17.5 GB/17.5 GB/105 GB/5.37 GB/145 GB/放不下/0/25.0%/75.0%/1.80 TB/30.6 GB/0 10:17.5 GB/17.5 GB/13.1 GB/65.1 GB/113 GB/放不下/0/0/100%/1.20 TB/30.6 GB/0 11:17.5 GB/17.5 GB/13.1 GB/11.4 GB/59.5 GB/放得下/0/7.14%/92.9%/1.20 TB/30.6 GB/0 12:17.5 GB/17.5 GB/13.1 GB/5.37 GB/53.5 GB/放得下/0/25.0%/75.0%/1.80 TB/30.6 GB/0 20:17.5 GB/2.19 GB/13.1 GB/65.1 GB/97.9 GB/放不下/0/0/100%/1.20 TB/505 GB/0 21:17.5 GB/2.19 GB/13.1 GB/11.4 GB/44.2 GB/放得下/0/7.14%/92.9%/1.20 TB/505 GB/0 22:17.5 GB/2.19 GB/13.1 GB/5.37 GB/38.2 GB/放得下/0/25.0%/75.0%/1.80 TB/505 GB/0 30:2.19 GB/2.19 GB/13.1 GB/65.1 GB/82.6 GB/放不下/0/0/100%/1.20 TB/1.47 TB/0 31:2.19 GB/2.19 GB/13.1 GB/11.4 GB/28.9 GB/放得下/0/7.14%/92.9%/1.20 TB/1.47 TB/0 32:2.19 GB/2.19 GB/13.1 GB/5.37 GB/22.9 GB/放得下/0/25.0%/75.0%/1.80 TB/1.47 TB/0
00:17.5 GB/17.5 GB/105 GB/130 GB/270 GB/放不下/3.03%/0/97.0%/515 GB/30.6 GB/537 MB 01:17.5 GB/17.5 GB/105 GB/22.8 GB/163 GB/放不下/3.03%/6.93%/90.0%/515 GB/30.6 GB/537 MB 02:17.5 GB/17.5 GB/105 GB/5.37 GB/145 GB/放不下/3.03%/24.2%/72.7%/773 GB/30.6 GB/537 MB 10:17.5 GB/17.5 GB/13.1 GB/130 GB/178 GB/放不下/3.03%/0/97.0%/515 GB/30.6 GB/537 MB 11:17.5 GB/17.5 GB/13.1 GB/22.8 GB/70.9 GB/放得下/3.03%/6.93%/90.0%/515 GB/30.6 GB/537 MB 12:17.5 GB/17.5 GB/13.1 GB/5.37 GB/53.5 GB/放得下/3.03%/24.2%/72.7%/773 GB/30.6 GB/537 MB 20:17.5 GB/2.19 GB/13.1 GB/130 GB/163 GB/放不下/3.03%/0/97.0%/515 GB/505 GB/537 MB 21:17.5 GB/2.19 GB/13.1 GB/22.8 GB/55.6 GB/放得下/3.03%/6.93%/90.0%/515 GB/505 GB/537 MB 22:17.5 GB/2.19 GB/13.1 GB/5.37 GB/38.2 GB/放得下/3.03%/24.2%/72.7%/773 GB/505 GB/537 MB 30:2.19 GB/2.19 GB/13.1 GB/130 GB/148 GB/放不下/3.03%/0/97.0%/515 GB/1.47 TB/537 MB 31:2.19 GB/2.19 GB/13.1 GB/22.8 GB/40.3 GB/放得下/3.03%/6.93%/90.0%/515 GB/1.47 TB/537 MB 32:2.19 GB/2.19 GB/13.1 GB/5.37 GB/22.9 GB/放得下/3.03%/24.2%/72.7%/773 GB/1.47 TB/537 MB
00:17.5 GB/17.5 GB/105 GB/521 GB/661 GB/放不下/17.9%/0/82.1%/0/30.6 GB/2.15 GB 01:17.5 GB/17.5 GB/105 GB/91.3 GB/231 GB/放不下/17.9%/5.86%/76.2%/0/30.6 GB/2.15 GB 02:17.5 GB/17.5 GB/105 GB/5.37 GB/145 GB/放不下/17.9%/20.5%/61.5%/0/30.6 GB/2.15 GB 10:17.5 GB/17.5 GB/13.1 GB/521 GB/569 GB/放不下/17.9%/0/82.1%/0/30.6 GB/2.15 GB 11:17.5 GB/17.5 GB/13.1 GB/91.3 GB/139 GB/放不下/17.9%/5.86%/76.2%/0/30.6 GB/2.15 GB 12:17.5 GB/17.5 GB/13.1 GB/5.37 GB/53.5 GB/放得下/17.9%/20.5%/61.5%/0/30.6 GB/2.15 GB 20:17.5 GB/2.19 GB/13.1 GB/521 GB/554 GB/放不下/17.9%/0/82.1%/0/505 GB/2.15 GB 21:17.5 GB/2.19 GB/13.1 GB/91.3 GB/124 GB/放不下/17.9%/5.86%/76.2%/0/505 GB/2.15 GB 22:17.5 GB/2.19 GB/13.1 GB/5.37 GB/38.2 GB/放得下/17.9%/20.5%/61.5%/0/505 GB/2.15 GB 30:2.19 GB/2.19 GB/13.1 GB/521 GB/538 GB/放不下/17.9%/0/82.1%/0/1.47 TB/2.15 GB 31:2.19 GB/2.19 GB/13.1 GB/91.3 GB/109 GB/放不下/17.9%/5.86%/76.2%/0/1.47 TB/2.15 GB 32:2.19 GB/2.19 GB/13.1 GB/5.37 GB/22.9 GB/放得下/17.9%/20.5%/61.5%/0/1.47 TB/2.15 GB
00:2.19 GB/2.19 GB/13.1 GB/65.1 GB/82.6 GB/放不下/2.66%/0/97.3%/1.20 TB/0/2.15 GB 01:2.19 GB/2.19 GB/13.1 GB/11.4 GB/28.9 GB/放得下/2.66%/6.95%/90.4%/1.20 TB/0/2.15 GB 02:2.19 GB/2.19 GB/13.1 GB/5.37 GB/22.9 GB/放得下/2.66%/24.3%/73.0%/1.80 TB/0/2.15 GB 10:2.19 GB/2.19 GB/13.1 GB/65.1 GB/82.6 GB/放不下/2.66%/0/97.3%/1.20 TB/0/2.15 GB 11:2.19 GB/2.19 GB/13.1 GB/11.4 GB/28.9 GB/放得下/2.66%/6.95%/90.4%/1.20 TB/0/2.15 GB 12:2.19 GB/2.19 GB/13.1 GB/5.37 GB/22.9 GB/放得下/2.66%/24.3%/73.0%/1.80 TB/0/2.15 GB 20:2.19 GB/2.19 GB/13.1 GB/65.1 GB/82.6 GB/放不下/2.66%/0/97.3%/1.20 TB/0/2.15 GB 21:2.19 GB/2.19 GB/13.1 GB/11.4 GB/28.9 GB/放得下/2.66%/6.95%/90.4%/1.20 TB/0/2.15 GB 22:2.19 GB/2.19 GB/13.1 GB/5.37 GB/22.9 GB/放得下/2.66%/24.3%/73.0%/1.80 TB/0/2.15 GB 30:2.19 GB/2.19 GB/13.1 GB/65.1 GB/82.6 GB/放不下/2.66%/0/97.3%/1.20 TB/0/2.15 GB 31:2.19 GB/2.19 GB/13.1 GB/11.4 GB/28.9 GB/放得下/2.66%/6.95%/90.4%/1.20 TB/0/2.15 GB 32:2.19 GB/2.19 GB/13.1 GB/5.37 GB/22.9 GB/放得下/2.66%/24.3%/73.0%/1.80 TB/0/2.15 GB`.split('\n');
const line = (ci: number) =>
  [0, 1, 2, 3]
    .flatMap((z) =>
      [0, 1, 2].map((ri) => {
        const r = ppReadouts(ci, z, ri);
        return `${z}${ri}:${[r.param, r.grad, r.optim, r.act, r.total, r.fit, r.bubble, r.recomp, r.compute, r.tp, r.dp, r.pp].join('/')}`.replaceAll('\u00a0', ' ');
      }),
    )
    .join(' ');

describe('the plan of a 70B model on 64 GPUs (示意)', () => {
  it('the settings and the sliders’ start: 8 × 1 × 8, ZeRO-1, selective recompute', () => {
    expect([PP_PSI, PP_GPUS, PP_BATCH, PP_HBM]).toEqual([7e10, 64, 256, 80e9]);
    expect(PP_SHAPE).toEqual({ h: 8192, a: 64, L: 80, s: 4096, b: 1 });
    expect(PP_CONFIGS).toEqual([
      { t: 1, p: 1, n: 64 },
      { t: 8, p: 1, n: 8 },
      { t: 4, p: 2, n: 8 },
      { t: 1, p: 8, n: 8 },
      { t: 8, p: 8, n: 1 },
    ]);
    // 五种配置都是 64 张卡、都过守卫；m = 256/N_DP
    for (const c of PP_CONFIGS) expect(c.t * c.p * c.n).toBe(64);
    expect(PP_CONFIGS.map(ppMicroBatches)).toEqual([4, 32, 32, 32, 256]);
    expect(PP_ZERO_NAMES).toEqual(['DDP', 'ZeRO-1', 'ZeRO-2', 'ZeRO-3']);
    expect(PP_RECOMPS).toEqual(['none', 'sel', 'full']);
    expect(PP_RECOMP_NAMES).toEqual({ none: '不重算', sel: '选择性重算', full: '整层重算' });
    expect(PP_INIT).toEqual({ c: 1, z: 1, r: 1 });
    expect(PP_MEM_KEYS).toEqual(['param', 'grad', 'optim', 'act']);
    expect(PP_TIME_KEYS).toEqual(['compute', 'recomp', 'bubble']);
  });

  it('the model states are zero.ts’s bytes on Ψ/(tp) parameters: 140 / 48.125 / 32.8125 / 17.5 GB at t·p = 8, 1120 / 293.125 / 155.3125 / 17.5 GB at 1 × 1 × 64', () => {
    for (const c of PP_CONFIGS)
      for (const z of [0, 1, 2, 3] as ZeroStage[]) {
        const st = ppState(z, c);
        // ZeRO 在 N_DP 张卡之间切，切的是每张卡那 1/(tp) 的参数（除数是 N_DP，不是 N_DP·t·p）
        expect(st.param + st.grad + st.optim).toBe((zeroBytesPerParam(z, c.n) * PP_PSI) / (c.t * c.p));
        expect(st.param).toBe((2 * PP_PSI) / (c.t * c.p) / (z >= 3 ? c.n : 1));
        expect(st.grad).toBe((2 * PP_PSI) / (c.t * c.p) / (z >= 2 ? c.n : 1));
        expect(st.optim).toBe((12 * PP_PSI) / (c.t * c.p) / (z >= 1 ? c.n : 1));
      }
    const states = (ci: number) => [0, 1, 2, 3].map((z) => {
      const st = ppState(z, PP_CONFIGS[ci]);
      return (st.param + st.grad + st.optim) / GB;
    });
    expect(states(1)).toEqual([140, 48.125, 32.8125, 17.5]);
    expect(states(2)).toEqual([140, 48.125, 32.8125, 17.5]);
    expect(states(3)).toEqual([140, 48.125, 32.8125, 17.5]);
    // zero-fsdp 那一页 70B 在 64 张卡上：16Ψ = 1120 GB，ZeRO-2 约 155 GB，ZeRO-3 17.5 GB
    expect(states(0)).toEqual([1120, 293.125, 155.3125, 17.5]);
    // N_DP = 1 时 ZeRO 什么都不切
    expect(states(4)).toEqual([17.5, 17.5, 17.5, 17.5]);
    // ZeRO-3 时每张卡都是 16Ψ/64
    for (const c of PP_CONFIGS) {
      const st = ppState(3, c);
      expect(st.param + st.grad + st.optim).toBe((16 * PP_PSI) / 64);
    }
  });

  it('zero.ts is read, not copied: with its bytes and sharding mocked, the states change', async () => {
    vi.resetModules();
    vi.doMock('../../src/lib/zero', () => ({ BYTES_PER_PARAM: { param: 3, grad: 5, optim: 24 }, isSharded: (stage: number, state: string) => state === 'grad' && stage >= 1 }));
    const mocked = await import('../../src/lib/parallel-plan');
    expect(mocked.ppState(1, { t: 8, p: 1, n: 8 })).toEqual({ param: 3 * 8.75e9, grad: (5 * 8.75e9) / 8, optim: 24 * 8.75e9 });
    expect(mocked.ppState(3, { t: 1, p: 1, n: 64 })).toEqual({ param: 3 * 7e10, grad: (5 * 7e10) / 64, optim: 24 * 7e10 });
    vi.doUnmock('../../src/lib/zero');
    vi.resetModules();
    const real = await import('../../src/lib/parallel-plan');
    expect(real.ppState(1, { t: 8, p: 1, n: 8 })).toEqual({ param: 17.5e9, grad: 17.5e9, optim: 13.125e9 });
  });

  it('a layer’s activations are act-memory.ts’s amLayer at GPT-3 175B’s shape, with sequence parallelism on whenever t > 1', () => {
    const gpt3 = { h: 12288, a: 96, s: 0, b: 1 };
    for (const s of AM_SEQS)
      for (const t of AM_TPS) {
        const shape = { ...gpt3, s };
        expect(ppLayerActAt(shape, t, 'none')).toBe(amLayer(s, t, { sp: t > 1, sel: false, fa: false }));
        expect(ppLayerActAt(shape, t, 'sel')).toBe(amLayer(s, t, { sp: t > 1, sel: true, fa: false }));
        // t = 1 时开不开序列并行一样
        if (t === 1) expect(ppLayerActAt(shape, t, 'none')).toBe(amLayer(s, 1, { sp: false, sel: false, fa: false }));
        // 整层重算每层只存输入 2sbh，不除以 t
        expect(ppLayerActAt(shape, t, 'full')).toBe(2 * s * 12288);
      }
    // 本图的形状：sbh = 2^25，5as/h = 160；不重算 194sbh/t，选择性 34sbh/t，整层 2sbh
    const sbh = 2 ** 25;
    expect([1, 4, 8].map((t) => ppLayerAct(t, 'none'))).toEqual([194 * sbh, (194 * sbh) / 4, (194 * sbh) / 8]);
    expect([1, 4, 8].map((t) => ppLayerAct(t, 'sel'))).toEqual([34 * sbh, (34 * sbh) / 4, (34 * sbh) / 8]);
    expect([1, 4, 8].map((t) => ppLayerAct(t, 'full'))).toEqual([2 * sbh, 2 * sbh, 2 * sbh]);
    // 1F1B 的第一级存 min(m, p) 个 micro-batch、每个 L/p 层：五种配置都是 80 层；m < p 时少
    expect(PP_CONFIGS.map((c) => ppFirstStageLayers(c.p, ppMicroBatches(c)))).toEqual([80, 80, 80, 80, 80]);
    expect([ppFirstStageLayers(8, 4), ppFirstStageLayers(8, 8), ppFirstStageLayers(8, 9), ppFirstStageLayers(2, 1), ppFirstStageLayers(80, 1)]).toEqual([40, 80, 80, 40, 1]);
    // 显存里的激活就是第一级的层数乘一层：p = 8 时没有比 p = 1 少（激活不随 p 变）
    expect(ppMemory(PP_CONFIGS[3], 1, 'sel').act).toBe(ppMemory(PP_CONFIGS[0], 1, 'sel').act);
    expect(ppMemory(PP_CONFIGS[3], 1, 'sel').act).toBe(80 * 34 * sbh);
    expect(ppMemory(PP_CONFIGS[1], 1, 'sel').act).toBe((80 * 34 * sbh) / 8);
  });

  it('the bubble is (p − 1)/(m + p − 1), 7/39 at p = 8, m = 32 as pipeline-parallel’s pipe-calc; HFU/MFU is 1, 14/13 and 4/3; the step adds up to 1', () => {
    expect(ppBubble(8, 32)).toBe(7 / 39);
    expect(ppPct(ppBubble(8, 32))).toBe('17.9%');
    expect([ppBubble(2, 32), ppBubble(8, 256), ppBubble(1, 4), ppBubble(1, 1), ppBubble(8, 8)]).toEqual([1 / 33, 7 / 263, 0, 0, 7 / 15]);
    // 选择性重算：2205.05198 v1 附录 A 式 8 比式 7，去掉词表那一项，(1 + s/3h)/(1 + s/6h)；s/h = 1/2 时是 14/13
    expect(ppRatio('none')).toBe(1);
    expect(Math.abs(ppRatio('sel') - 14 / 13)).toBeLessThan(1e-15);
    expect(ppRatio('sel')).toBe((1 + 4096 / (3 * 8192)) / (1 + 4096 / (6 * 8192)));
    expect(ppRatio('full')).toBe(4 / 3);
    for (const c of PP_CONFIGS)
      for (const r of PP_RECOMPS) {
        const tm = ppTime(c, r);
        const beta = ppBubble(c.p, ppMicroBatches(c));
        expect(tm.bubble).toBe(beta);
        // MFU 的上限是 (1 − bubble)/(HFU/MFU)：HFU 的 4/3 不乘到 MFU 上
        expect(tm.compute).toBe((1 - beta) / ppRatio(r));
        expect(Math.abs(tm.compute + tm.recomp + tm.bubble - 1)).toBeLessThan(1e-15);
        if (r === 'none') expect(tm.recomp).toBe(0);
      }
    expect(ppTime(PP_CONFIGS[3], 'full').compute).toBe((32 / 39) * 0.75);
  });

  it('the communication: TP 8bsh(t − 1)/t a layer a micro-batch (6 all-reduces with full recompute), DP 2, m + 1 or 3m times Ψ/(tp) ring-scaled, PP m·bsh/t a boundary a direction', () => {
    const bsh = 2 ** 25;
    for (const [ci, c] of PP_CONFIGS.entries())
      for (const z of [0, 1, 2, 3])
        for (const r of PP_RECOMPS) {
          const m = ppMicroBatches(c);
          const x = ppComm(c, z, r);
          // tensor-parallel 那一页：每层每个 micro-batch 8bsh(t − 1)/t 个元素（4 次 all-reduce），整层重算 6 次；每张卡 L/p 层、m 个 micro-batch，BF16
          expect(x.tp, `${ci} ${z} ${r}`).toBe(m * (80 / c.p) * (r === 'full' ? 12 : 8) * bsh * ((c.t - 1) / c.t) * 2);
          const times = z <= 1 ? 2 : z === 2 ? m + 1 : 3 * m;
          expect(x.dp).toBe(times * ((c.n - 1) / c.n) * (7e10 / (c.t * c.p)) * 2);
          expect(x.pp).toBe(c.p > 1 ? (m * bsh * 2) / c.t : 0);
        }
    // 8 × 1 × 8：张量并行 32 × 80 × 8bsh·7/8 × 2 字节 = 1.20 TB；数据并行 2 × 7/8 × 8.75 × 10⁹ × 2 = 30.625 GB；ZeRO-3 是 3 × 32 倍
    expect(ppComm(PP_CONFIGS[1], 1, 'sel')).toEqual({ tp: 1202590842880, dp: 30.625e9, pp: 0 });
    expect(ppComm(PP_CONFIGS[1], 3, 'none').dp).toBe(96 * 7 / 8 * 8.75e9 * 2);
    expect(ppComm(PP_CONFIGS[1], 2, 'none').dp).toBe(33 * 7 / 8 * 8.75e9 * 2);
    // 选择性重算不多通信，整层重算是 1.5 倍
    expect(ppComm(PP_CONFIGS[1], 1, 'sel').tp).toBe(ppComm(PP_CONFIGS[1], 1, 'none').tp);
    expect(ppComm(PP_CONFIGS[1], 1, 'full').tp).toBe(1.5 * ppComm(PP_CONFIGS[1], 1, 'none').tp);
    // 1 × 1 × 64 的 ZeRO-3：zero-fsdp 那一页不累积、不乘 (N − 1)/N 时的约 420 GB（3Ψ × 2 字节），累积 m = 4 个、乘 63/64 是 1.65 TB
    expect(ppComm(PP_CONFIGS[0], 3, 'none').dp).toBe(4 * 420e9 * (63 / 64));
    // 流水线：相邻两级之间一个方向每个 micro-batch bsh/t 个元素（pipeline-parallel 那一页的 p2p_bytes），乘 m
    expect([2, 3, 4].map((ci) => ppComm(PP_CONFIGS[ci], 0, 'none').pp)).toEqual([536870912, 2147483648, 2147483648]);
    expect(ppComm(PP_CONFIGS[4], 0, 'none').dp).toBe(0);
  });

  it('the guards of the model and the formats, on both sides', () => {
    for (const bad of [0, -1, 1.5, NaN, Infinity]) {
      expect(() => ppCheckConfig({ t: bad, p: 1, n: 64 })).toThrow(`the parallel degrees t, p, N_DP must be positive integers, got ${bad}, 1, 64`);
      expect(() => ppCheckConfig({ t: 1, p: bad, n: 64 })).toThrow(`the parallel degrees t, p, N_DP must be positive integers, got 1, ${bad}, 64`);
      expect(() => ppCheckConfig({ t: 1, p: 1, n: bad })).toThrow(`the parallel degrees t, p, N_DP must be positive integers, got 1, 1, ${bad}`);
    }
    // t 要整除头数 64（4h = 512a，整除 a 就整除 4h）；p 要整除 80 层；N_DP·b 要整除 256；乘起来要是 64
    for (const t of [3, 5, 6, 128]) expect(() => ppCheckConfig({ t, p: 1, n: 1 })).toThrow(`t must divide the heads a = 64, got t = ${t}`);
    expect((4 * PP_SHAPE.h) % PP_SHAPE.a).toBe(0);
    for (const p of [3, 6, 32, 160]) expect(() => ppCheckConfig({ t: 1, p, n: 1 })).toThrow(`p must divide the layers L = 80, got p = ${p}`);
    for (const n of [3, 512]) expect(() => ppCheckConfig({ t: 1, p: 1, n })).toThrow(`N_DP·b must divide the global batch 256, got N_DP = ${n}`);
    for (const [t, p, n] of [
      [1, 1, 32],
      [8, 8, 2],
      [64, 80, 256],
    ])
      expect(() => ppCheckConfig({ t, p, n })).toThrow(`t·p·N_DP must be the 64 GPUs, got ${t}·${p}·${n} = ${t * p * n}`);
    // 收的一侧：t = 64（整除 64）、p = 1 或 80 的约数、N_DP = 256（整除 256）都过各自那一条
    for (const c of [
      { t: 64, p: 1, n: 1 },
      { t: 1, p: 16, n: 4 },
      { t: 2, p: 2, n: 16 },
      { t: 16, p: 4, n: 1 },
    ])
      expect(() => ppCheckConfig(c)).not.toThrow();
    expect(() => ppCheckConfig({ t: 1, p: 1, n: 256 })).toThrow('t·p·N_DP must be the 64 GPUs, got 1·1·256 = 256');
    expect(() => ppCheckConfig({ t: 1, p: 80, n: 1 })).toThrow('t·p·N_DP must be the 64 GPUs, got 1·80·1 = 80');
    expect(() => ppMicroBatches({ t: 2, p: 1, n: 64 })).toThrow('t·p·N_DP must be the 64 GPUs, got 2·1·64 = 128');
    for (const bad of [0, -1, 1.5, NaN]) {
      expect(() => ppLayerActAt({ h: bad, a: 1, s: 1, b: 1 }, 1, 'none')).toThrow(`the shape h, a, s, b must be positive integers, got ${bad}, 1, 1, 1`);
      expect(() => ppLayerActAt({ h: 1, a: 1, s: 1, b: bad }, 1, 'none')).toThrow(`the shape h, a, s, b must be positive integers, got 1, 1, 1, ${bad}`);
      expect(() => ppLayerAct(bad, 'none')).toThrow(`the tensor-parallel degree must be a positive integer, got ${bad}`);
      expect(() => ppFirstStageLayers(8, bad)).toThrow(`the number of micro-batches m must be a positive integer, got ${bad}`);
      expect(() => ppBubble(bad, 8)).toThrow(`the number of stages p must be a positive integer, got ${bad}`);
      expect(() => ppBubble(8, bad)).toThrow(`the number of micro-batches m must be a positive integer, got ${bad}`);
    }
    expect(ppLayerActAt({ h: 1, a: 1, s: 1, b: 1 }, 1, 'none')).toBe(39);
    for (const bad of ['all', '', 'Sel']) {
      expect(() => ppLayerAct(8, bad as PpRecomp)).toThrow(`the recompute mode is none, sel or full, got ${bad}`);
      expect(() => ppRatio(bad as PpRecomp)).toThrow(`the recompute mode is none, sel or full, got ${bad}`);
      expect(() => ppComm(PP_CONFIGS[1], 1, bad as PpRecomp)).toThrow(`the recompute mode is none, sel or full, got ${bad}`);
    }
    for (const p of [0, 3, 160, 1.5]) expect(() => ppFirstStageLayers(p, 8)).toThrow(`p must divide the layers L = 80, got p = ${p}`);
    for (const bad of [-1, 4, 0.5, NaN]) {
      expect(() => ppState(bad, PP_CONFIGS[1])).toThrow(`the ZeRO stage is 0, 1, 2 or 3, got ${bad}`);
      expect(() => ppComm(PP_CONFIGS[1], bad, 'sel')).toThrow(`the ZeRO stage is 0, 1, 2 or 3, got ${bad}`);
    }
    // 进位到 1000 时换下一个单位；TB 没有下一个，999.5 TB 起不收
    expect([0, 1e6, 999.4e6, 999.6e6, 1e9, 298493709120, 999.6e9, 1653750000000, 999.4e12].map(ppFmt)).toEqual(['0', '1.00\u00a0MB', '999\u00a0MB', '1.00\u00a0GB', '1.00\u00a0GB', '298\u00a0GB', '1.00\u00a0TB', '1.65\u00a0TB', '999\u00a0TB']);
    for (const bad of [999999, 999.5e12, 1e15, -1, NaN, Infinity]) expect(() => ppFmt(bad)).toThrow(`bytes are 0 or in [1e6, 999.5e12), got ${bad}`);
    expect([0, 1, 7 / 39, 1 / 33, 0.25, 1e-8].map(ppPct)).toEqual(['0', '100%', '17.9%', '3.03%', '25.0%', '0.00000100%']);
    for (const bad of [9e-9, 1.0001, -0.5, NaN]) expect(() => ppPct(bad)).toThrow(`a share is 0 or in [1e-8, 1], got ${bad}`);
    for (const bad of [-1, 5, 0.5, NaN]) expect(() => ppReadouts(bad, 1, 1)).toThrow(`the configuration switch is an integer in [0, 4], got ${bad}`);
    for (const bad of [-1, 4, 0.5, NaN]) expect(() => ppReadouts(1, bad, 1)).toThrow(`the ZeRO switch is an integer in [0, 3], got ${bad}`);
    for (const bad of [-1, 3, 0.5, NaN]) expect(() => ppReadouts(1, 1, bad)).toThrow(`the recompute switch is an integer in [0, 2], got ${bad}`);
  });

  it('the readouts at every setting, none near a rounding midpoint', () => {
    for (let ci = 0; ci < PP_CONFIGS.length; ci++) expect(line(ci)).toBe(TABLE[ci]);
    expect(TABLE.length).toBe(5);
    for (const [ci, z, ri] of ALL) {
      const r = ppReadouts(ci, z, ri);
      const c = PP_CONFIGS[ci];
      expect([r.cfg, r.m, r.zero, r.re]).toEqual([`${c.t} × ${c.p} × ${c.n}`, String(256 / c.n), PP_ZERO_NAMES[z], PP_RECOMP_NAMES[PP_RECOMPS[ri]]]);
      // 放不放得下按合计的字节数比 80 × 10⁹
      expect(r.fit).toBe(ppMemory(c, z, PP_RECOMPS[ri]).total <= 80e9 ? '放得下' : '放不下');
    }
    expect(ppReadouts(1, 1, 1)).toEqual({
      cfg: '8 × 1 × 8',
      m: '32',
      zero: 'ZeRO-1',
      re: '选择性重算',
      param: '17.5\u00a0GB',
      grad: '17.5\u00a0GB',
      optim: '13.1\u00a0GB',
      act: '11.4\u00a0GB',
      total: '59.5\u00a0GB',
      fit: '放得下',
      bubble: '0',
      recomp: '7.14%',
      compute: '92.9%',
      tp: '1.20\u00a0TB',
      dp: '30.6\u00a0GB',
      pp: '0',
    });
    // 三位有效数字：每个字节数（精确的整数）和百分数离进位的中点都在末位的 0.006 以外；
    // 最近的是 1 × 1 × 64、ZeRO-1、整层重算的合计 298493709120 字节，298.49370912 GB 差末位的 0.00629088
    let worst = 1;
    let at = '';
    for (const [ci, z, ri] of ALL) {
      const c = PP_CONFIGS[ci];
      const r = PP_RECOMPS[ri];
      const mem = ppMemory(c, z, r);
      const tm = ppTime(c, r);
      const cm = ppComm(c, z, r);
      for (const [k, y] of [...Object.entries(mem), ...Object.entries(cm), ...Object.entries(tm).map(([k, f]) => [k, 100 * f] as const)] as [string, number][]) {
        if (y === 0) continue;
        const f = ((y / 10 ** Math.floor(Math.log10(y))) * 100) % 1;
        if (Math.abs(f - 0.5) < worst) [worst, at] = [Math.abs(f - 0.5), `${ci} ${z} ${ri} ${k}`];
      }
    }
    expect(worst).toBeGreaterThan(0.006);
    // 准确值是 0.00629088；这里的 worst 经过一次除法和取余，差的只是浮点的舍入
    expect(Math.abs(worst - 0.00629088)).toBeLessThan(1e-9);
    expect(at).toBe('0 1 2 total');
  });
});

describe('ParallelPlanPlot', () => {
  it('the geometry helpers, with their guards and the layout', () => {
    expect(PPX).toEqual({ W: 400, H: 150, TITLE_Y: 14, Y_MEM: 22, AXIS_Y: 42, TICK_Y: 53, TITLE2_Y: 72, Y_TIME: 80, AXIS2_Y: 100, TICK2_Y: 111, LEGEND_Y: 128, LEGEND_Y2: 144, X0: 8, BW: 280, BAR_H: 16, CAP: 160e9, GAP: 4, MINW: 8, CHIP_W: 6, CHIP_H: 10 });
    expect([0, 40e9, 80e9, 120e9, 160e9, 1e12].map(ppxMemX)).toEqual([8, 78, 148, 218, 288, 288]);
    for (const bad of [-1, NaN, Infinity]) expect(() => ppxMemX(bad)).toThrow(`bytes must be a finite number ≥ 0, got ${bad}`);
    expect([0, 0.25, 0.5, 0.75, 1].map(ppxTimeX)).toEqual([8, 78, 148, 218, 288]);
    for (const bad of [-0.01, 1.01, NaN]) expect(() => ppxTimeX(bad)).toThrow(`a fraction in [0, 1], got ${bad}`);
    expect(ppxSlots(PP_MEM_KEYS)).toEqual([
      { key: 'param', x: 292, w: 8 },
      { key: 'grad', x: 300, w: 8 },
      { key: 'optim', x: 308, w: 8 },
      { key: 'act', x: 316, w: 8 },
    ]);
    expect(ppxSlots(['compute'])).toEqual([{ key: 'compute', x: 292, w: 8 }]);
    expect(ppxSlots([])).toEqual([]);
    expect([ppxChipX({ x: 292 }), ppxChipX({ x: 316 })]).toEqual([293, 317]);
    expect(PPX_TOTAL_X).toBe(328);
    // 小格里的色块比格子窄、比条矮；标题在条上面 4 以上，刻度的字在 3 长的刻度线下面，第二个标题在刻度下面，图例两行，都在画板里
    expect([PPX.CHIP_W < PPX.MINW, PPX.CHIP_H < PPX.BAR_H]).toEqual([true, true]);
    expect(PPX.TITLE_Y + 2.7 + 4).toBeLessThanOrEqual(PPX.Y_MEM);
    expect(PPX.AXIS_Y - (PPX.Y_MEM + PPX.BAR_H)).toBe(4);
    expect(PPX.TICK_Y - 0.8 * 9).toBeGreaterThan(PPX.AXIS_Y + 3);
    expect(PPX.TITLE2_Y - 0.8 * 10).toBeGreaterThanOrEqual(PPX.TICK_Y + 2.7 + 4);
    expect(PPX.TITLE2_Y + 2.7 + 4).toBeLessThanOrEqual(PPX.Y_TIME);
    expect(PPX.Y_MEM - 3).toBeGreaterThanOrEqual(PPX.TITLE_Y + 2.7);
    expect(PPX.AXIS2_Y - (PPX.Y_TIME + PPX.BAR_H)).toBe(4);
    expect(PPX.TICK2_Y - 0.8 * 9).toBeGreaterThan(PPX.AXIS2_Y + 3);
    expect(PPX.LEGEND_Y - 8).toBeGreaterThanOrEqual(PPX.TICK2_Y + 2.7 + 4);
    expect(PPX.LEGEND_Y2 - PPX.LEGEND_Y).toBeGreaterThanOrEqual(14);
    expect(PPX.LEGEND_Y2 + 2.7 + 2).toBeLessThanOrEqual(PPX.H);
    // 显存的合计按每个字 6 宽算，最宽的「1.64 TB」写到 328 + 42 = 370，还在画板里
    expect(PPX_TOTAL_X + 6 * '1.64\u00a0TB'.length).toBeLessThanOrEqual(PPX.W - 4);
  });

  it('the bars run left to right in the order of the keys, clipped at 160 GB, zero and unseen segments dropped; every key with a value has an 8-wide slot right of the axis', () => {
    const str = (gs: readonly { key: string; x: number; w: number }[]) => gs.map((g) => `${g.key}@${g.x}+${g.w}`);
    // 默认 8 × 1 × 8、ZeRO-1、选择性重算：17.5 + 17.5 + 13.125 + 11.4 GB，一 GB 1.75 宽
    expect(str(ppxMemSegs(ppMemory(PP_CONFIGS[1], 1, 'sel')))).toEqual(['param@8+30.63', 'grad@38.63+30.62', 'optim@69.25+22.97', 'act@92.22+19.96']);
    // 1 × 1 × 64 的 DDP：参数 140 GB，梯度只画到 160 GB，优化器状态和激活画不下
    expect(str(ppxMemSegs(ppMemory(PP_CONFIGS[0], 0, 'none')))).toEqual(['param@8+245', 'grad@253+35']);
    expect(str(ppxTimeSegs(ppTime(PP_CONFIGS[1], 'sel')))).toEqual(['compute@8+260', 'recomp@268+20']);
    expect(str(ppxTimeSegs(ppTime(PP_CONFIGS[1], 'none')))).toEqual(['compute@8+280']);
    expect(str(ppxTimeSegs(ppTime(PP_CONFIGS[3], 'full')))).toEqual(['compute@8+172.31', 'recomp@180.31+57.43', 'bubble@237.74+50.26']);
    let narrowest = Infinity;
    let thin = '';
    let drift = 0;
    for (const [ci, z, ri] of ALL) {
      const c = PP_CONFIGS[ci];
      const r = PP_RECOMPS[ri];
      const mem = ppMemory(c, z, r);
      const ms = ppxMemSegs(mem);
      const ts = ppxTimeSegs(ppTime(c, r));
      for (const segs of [ms, ts])
        segs.forEach((g, i) => {
          // 一段接一段，从 X0 起，每段都有宽度
          expect(g.x).toBe(i === 0 ? PPX.X0 : Number((segs[i - 1].x + segs[i - 1].w).toFixed(2)));
          expect(g.w).toBeGreaterThan(0);
          if (g.w < narrowest) [narrowest, thin] = [g.w, `${ci} ${z} ${ri} ${g.key}`];
        });
      // 显存条：看得见的段是开头的几项，右端是合计（超出 160 GB 时是轴的右端）
      expect(ms.map((g) => g.key)).toEqual(PP_MEM_KEYS.slice(0, ms.length));
      const end = ms[ms.length - 1].x + ms[ms.length - 1].w;
      drift = Math.max(drift, Math.abs(end - ppxMemX(mem.total)));
      // 时间条：是 0 的段不画，画到 100% 处
      expect(ts.map((g) => g.key)).toEqual(PP_TIME_KEYS.filter((k) => ppTime(c, r)[k] > 0));
      expect(Number((ts[ts.length - 1].x + ts[ts.length - 1].w).toFixed(2))).toBe(288);
    }
    // 实测最多差 5.7 × 10⁻¹⁴；1e-9 远小于坐标的最小单位 0.01
    expect(drift).toBeLessThan(1e-9);
    // 最窄的一段是 8 × 1 × 8、ZeRO-2、不重算时 2.19 GB 的梯度（接在 17.5 GB 的参数后面），3.82 宽；窄的段和画不下的段靠小格接指针
    expect([narrowest, thin]).toEqual([3.82, '1 2 0 grad']);
  });

  it('each key is one group with its segment, chip, hit and slot, memory then time; no two hits overlap, each segment lies in its own hit, every key has an 8-wide target, all on the board; the data- and readouts at every setting', { timeout: 30_000 }, () => {
    for (const [ci, z, ri] of ALL) {
      const c = PP_CONFIGS[ci];
      const r = PP_RECOMPS[ri];
      const mem = ppMemory(c, z, r);
      const tm = ppTime(c, r);
      const ms = ppxMemSegs(mem);
      const ts = ppxTimeSegs(tm);
      const mslots = ppxSlots(PP_MEM_KEYS);
      const tslots = ppxSlots(ts.map((g) => g.key));
      const rect = (cls: string, g: { x: number; w: number }, y: number) => `<rect class="${cls}" x="${g.x}" y="${y}" width="${g.w}" height="16"></rect>`;
      const chip = (k: string, g: { x: number }, y: number) => `<rect class="ppx__chip ppx__seg--${k}" x="${ppxChipX(g)}" y="${y + 3}" width="6" height="10"></rect>`;
      const group = (k: string, segs: readonly { key: string; x: number; w: number }[], slots: readonly { key: string; x: number; w: number }[], y: number) => {
        const on = (gs: readonly { key: string; x: number; w: number }[]) => gs.filter((g) => g.key === k);
        return `<g class="ppx__set ppx__set--${k}" data-hl="${k}">${on(segs).map((g) => rect(`ppx__seg ppx__seg--${k}`, g, y)).join('')}${on(slots).map((g) => chip(k, g, y)).join('')}${on(segs).map((g) => rect('ppx__hit', g, y)).join('')}${on(slots).map((g) => rect('ppx__slot', g, y)).join('')}</g>`;
      };
      const groups = [...PP_MEM_KEYS.map((k) => group(k, ms, mslots, 22)), ...PP_TIME_KEYS.map((k) => group(k, ts, tslots, 80))].join('');
      const html = render(ci, z, ri);
      const rd = ppReadouts(ci, z, ri);
      const tag = `${ci} ${z} ${ri}`;
      expect(html, tag).toContain(`只扣 bubble 和重算）</text>${groups}<line class="ppx__cap" x1="148" y1="19" x2="148" y2="41"></line><text class="ppx__total" x="328" y="34">${rd.total}</text><line class="ppx__axis"`);
      // 从画出来的矩形核对：接指针的矩形两两不重叠（只在边上相接），每一段都在它自己那一项的一块里，有值的每一项都有一块不窄于 8 的，都在画板里；色块在它自己的小格里
      const drawn = [...html.matchAll(/<g class="ppx__set ppx__set--(\w+)" data-hl="\w+">(.*?)<\/g>/g)].flatMap(([, k, inner]) =>
        [...inner.matchAll(/<rect class="([^"]+)" x="([^"]+)" y="([^"]+)" width="([^"]+)" height="([^"]+)">/g)].map((m) => ({ k, cls: m[1], x: +m[2], y: +m[3], w: +m[4], h: +m[5] })),
      );
      const hits = drawn.filter((q) => q.cls === 'ppx__hit' || q.cls === 'ppx__slot');
      expect(hits.length, tag).toBe(ms.length + 4 + 2 * ts.length);
      for (const [i, p] of hits.entries())
        for (const q of hits.slice(i + 1)) expect(p.x + p.w <= q.x + 1e-9 || q.x + q.w <= p.x + 1e-9 || p.y + p.h <= q.y || q.y + q.h <= p.y, `${tag} ${p.k} ${q.k}`).toBe(true);
      for (const g of drawn.filter((q) => q.cls.startsWith('ppx__seg ')))
        expect(hits.some((q) => q.k === g.k && q.cls === 'ppx__hit' && q.x === g.x && q.w === g.w && q.y === g.y && q.h === g.h), `${tag} ${g.k}`).toBe(true);
      for (const k of [...PP_MEM_KEYS, ...PP_TIME_KEYS.filter((k) => tm[k] > 0)]) expect(hits.some((q) => q.k === k && q.cls === 'ppx__slot' && q.w >= PPX.MINW), `${tag} ${k}`).toBe(true);
      for (const q of hits) expect(q.x >= 0 && q.x + q.w <= PPX.W && q.y >= 0 && q.y + q.h <= PPX.H, `${tag} ${q.k}`).toBe(true);
      for (const ch of drawn.filter((q) => q.cls.startsWith('ppx__chip ')))
        expect(hits.some((q) => q.k === ch.k && q.cls === 'ppx__slot' && q.x < ch.x && ch.x + ch.w < q.x + q.w && q.y < ch.y && ch.y + ch.h < q.y + q.h), `${tag} ${ch.k}`).toBe(true);
      // 外框的 data-、读屏说明和全部读数，每种设定都按 ppReadouts 核对
      expect(html, tag).toContain(`<div class="ppx" data-t="${c.t}" data-p="${c.p}" data-ndp="${c.n}" data-m="${256 / c.n}" data-zero="${z}" data-recomp="${r}" data-fit="${mem.total <= 80e9 ? 1 : 0}">`);
      expect(html, tag).toContain(
        `aria-label="并行配置 t × p × N_DP = ${rd.cfg}（m = ${rd.m}）、${rd.zero}、${rd.re}：每张卡显存 ${rd.total}，80\u00a0GB 的卡${rd.fit}；bubble ${rd.bubble}，重算 ${rd.recomp}，MFU 上限 ${rd.compute}（示意）；每张卡每步发张量并行 ${rd.tp}、数据并行 ${rd.dp}，流水线相邻两级之间每个方向 ${rd.pp}"`,
      );
      const KEYS = ['param', 'grad', 'optim', 'act', 'total', 'fit', 'm', 'bubble', 'recomp', 'compute', 'tp', 'dp', 'pp'] as const;
      expect(KEYS.map((k) => v(html, k)), tag).toEqual(KEYS.map((k) => rd[k]));
      // 图里的字：两个标题、合计、十个刻度、七个名字，每种设定都一样多，没有别的
      expect(count(html, /<text /g), tag).toBe(2 + 1 + 5 + 5 + 7);
      expect(count(html, /class="ppx__seg ppx__seg--/g), tag).toBe(ms.length + ts.length);
      expect(count(html, /class="ppx__chip ppx__seg--/g), tag).toBe(4 + ts.length);
      expect(html, tag).not.toContain('<!--');
    }
    // 默认（8 × 1 × 8、ZeRO-1、选择性重算）
    const h0 = render(1, 1, 1);
    expect(h0).toContain('<rect class="ppx__seg ppx__seg--act" x="92.22" y="22" width="19.96" height="16"></rect><rect class="ppx__chip ppx__seg--act" x="317" y="25" width="6" height="10"></rect><rect class="ppx__hit" x="92.22" y="22" width="19.96" height="16"></rect><rect class="ppx__slot" x="316" y="22" width="8" height="16"></rect>');
    expect(h0).toContain('<g class="ppx__set ppx__set--bubble" data-hl="bubble"></g>');
    expect(h0).toContain('<text class="ppx__total" x="328" y="34">59.5\u00a0GB</text>');
  });

  it('the titles, the 80 GB line, the axes, the ticks and the legend in two rows, the same at every setting', () => {
    const legend =
      '<g class="ppx__key"><g class="ppx__pair ppx__pair--param"><rect class="ppx__swatch ppx__seg ppx__seg--param" x="4" y="120" width="10" height="8"></rect><text class="ppx__name" x="18" y="128">参数</text></g><g class="ppx__pair ppx__pair--grad"><rect class="ppx__swatch ppx__seg ppx__seg--grad" x="48" y="120" width="10" height="8"></rect><text class="ppx__name" x="62" y="128">梯度</text></g><g class="ppx__pair ppx__pair--optim"><rect class="ppx__swatch ppx__seg ppx__seg--optim" x="92" y="120" width="10" height="8"></rect><text class="ppx__name" x="106" y="128">优化器状态</text></g><g class="ppx__pair ppx__pair--act"><rect class="ppx__swatch ppx__seg ppx__seg--act" x="170" y="120" width="10" height="8"></rect><text class="ppx__name" x="184" y="128">激活</text></g><g class="ppx__pair ppx__pair--compute"><rect class="ppx__swatch ppx__seg ppx__seg--compute" x="4" y="136" width="10" height="8"></rect><text class="ppx__name" x="18" y="144">计算（MFU 上限）</text></g><g class="ppx__pair ppx__pair--recomp"><rect class="ppx__swatch ppx__seg ppx__seg--recomp" x="114" y="136" width="10" height="8"></rect><text class="ppx__name" x="128" y="144">重算多做的前向</text></g><g class="ppx__pair ppx__pair--bubble"><rect class="ppx__swatch ppx__seg ppx__seg--bubble" x="212" y="136" width="10" height="8"></rect><text class="ppx__name" x="226" y="144">bubble</text></g></g>';
    for (const [ci, z, ri] of ALL) {
      const h = render(ci, z, ri);
      const tag = `${ci} ${z} ${ri}`;
      expect(h, tag).toContain('<text class="ppx__title" x="4" y="14">每张卡的显存（虚线是 80\u00a0GB）</text><text class="ppx__title" x="4" y="72">一步的时间（示意：只扣 bubble 和重算）</text><g class="ppx__set ppx__set--param"');
      expect(h, tag).toContain('<line class="ppx__axis" x1="8" y1="42" x2="288" y2="42"></line>');
      expect([...h.matchAll(/<line class="ppx__axis" x1="([^"]+)" y1="42" x2="[^"]+" y2="45"><\/line><text class="ppx__tick" x="[^"]+" y="53" text-anchor="middle">([^<]*)</g)].map((m) => `${m[2]}@${m[1]}`), tag).toEqual(['0@8', '40\u00a0GB@78', '80\u00a0GB@148', '120\u00a0GB@218', '160\u00a0GB@288']);
      expect(h, tag).toContain('<line class="ppx__axis" x1="8" y1="100" x2="288" y2="100"></line>');
      expect([...h.matchAll(/<line class="ppx__axis" x1="([^"]+)" y1="100" x2="[^"]+" y2="103"><\/line><text class="ppx__tick" x="[^"]+" y="111" text-anchor="middle">([^<]*)</g)].map((m) => `${m[2]}@${m[1]}`), tag).toEqual(['0@8', '25%@78', '50%@148', '75%@218', '100%@288']);
      expect(h, tag).toContain(legend);
      for (const k of [...PP_MEM_KEYS, ...PP_TIME_KEYS]) expect(count(h, new RegExp(`data-hl="${k}"`, 'g')), `${tag} ${k}`).toBe(2);
      for (const k of ['tp', 'dp', 'pp']) expect(count(h, new RegExp(`data-hl="${k}"`, 'g')), `${tag} ${k}`).toBe(1);
      expect(count(h, /data-hl=/g), tag).toBe(17);
    }
  });

  it('the readout rows carry their keys and the numbers', () => {
    const h0 = render(1, 1, 1);
    expect([...h0.matchAll(/<p class="ppx__row-read"(?: data-hl="(\w+)")?>/g)].map((m) => m[1] ?? '-')).toEqual(['param', 'grad', 'optim', 'act', '-', 'bubble', 'recomp', 'compute', 'tp', 'dp', 'pp']);
    // 十一行读数按顺序，每一行的字和数
    const read = /<div class="ppx__read">(.*?)<\/div>/.exec(h0)![1];
    expect(read.match(/<p class="ppx__row-read"[^>]*>.*?<\/p>/g)).toEqual([
      '<p class="ppx__row-read" data-hl="param">参数（BF16，每个 2 字节）：<b data-v="param">17.5\u00a0GB</b></p>',
      '<p class="ppx__row-read" data-hl="grad">梯度（BF16，每个 2 字节）：<b data-v="grad">17.5\u00a0GB</b></p>',
      '<p class="ppx__row-read" data-hl="optim">优化器状态（FP32 的主参数和 Adam 的两个矩，每个参数 12 字节）：<b data-v="optim">13.1\u00a0GB</b></p>',
      '<p class="ppx__row-read" data-hl="act">激活（1F1B 的第一级存 min(m, p) 个 micro-batch，每个 L/p 层）：<b data-v="act">11.4\u00a0GB</b></p>',
      '<p class="ppx__row-read">每张卡合计 <b data-v="total">59.5\u00a0GB</b>，80\u00a0GB 的卡<b data-v="fit">放得下</b></p>',
      '<p class="ppx__row-read" data-hl="bubble">bubble（1F1B 的 (p − 1)/(m + p − 1)，m = 256/N_DP = <b data-v="m">32</b>）：<b data-v="bubble">0</b></p>',
      '<p class="ppx__row-read" data-hl="recomp">重算多做的前向（占一步）：<b data-v="recomp">7.14%</b></p>',
      '<p class="ppx__row-read" data-hl="compute">MFU 上限（示意，只扣 bubble 和重算）：<b data-v="compute">92.9%</b></p>',
      '<p class="ppx__row-read" data-hl="tp">张量并行：每张卡每步发 <b data-v="tp">1.20\u00a0TB</b></p>',
      '<p class="ppx__row-read" data-hl="dp">数据并行：每张卡每步发 <b data-v="dp">30.6\u00a0GB</b></p>',
      '<p class="ppx__row-read" data-hl="pp">流水线：相邻两级之间每个方向每步传 <b data-v="pp">0</b></p>',
    ]);
    expect(h0).toContain('<div class="ppx" data-t="8" data-p="1" data-ndp="8" data-m="32" data-zero="1" data-recomp="sel" data-fit="1">');
    expect(h0).toContain('aria-label="并行配置 t × p × N_DP = 8 × 1 × 8（m = 32）、ZeRO-1、选择性重算：每张卡显存 59.5\u00a0GB，80\u00a0GB 的卡放得下；bubble 0，重算 7.14%，MFU 上限 92.9%（示意）；每张卡每步发张量并行 1.20\u00a0TB、数据并行 30.6\u00a0GB，流水线相邻两级之间每个方向 0"');
    // 对比题的三种配置（ZeRO-1、选择性重算）
    const pick = (ci: number) => ['total', 'fit', 'bubble', 'compute', 'tp', 'dp', 'pp'].map((k) => v(render(ci, 1, 1), k));
    expect(pick(1)).toEqual(['59.5\u00a0GB', '放得下', '0', '92.9%', '1.20\u00a0TB', '30.6\u00a0GB', '0']);
    expect(pick(2)).toEqual(['70.9\u00a0GB', '放得下', '3.03%', '90.0%', '515\u00a0GB', '30.6\u00a0GB', '537\u00a0MB']);
    expect(pick(3)).toEqual(['139\u00a0GB', '放不下', '17.9%', '76.2%', '0', '30.6\u00a0GB', '2.15\u00a0GB']);
    const big = render(0, 0, 0);
    expect(big).toContain('<div class="ppx" data-t="1" data-p="1" data-ndp="64" data-m="4" data-zero="0" data-recomp="none" data-fit="0">');
    expect(big).toContain('<text class="ppx__total" x="328" y="34">1.64\u00a0TB</text>');
  });

  it('the explorer starts at 8 × 1 × 8, ZeRO-1, selective recompute, with the three slider labels and the note', () => {
    const html = renderToStaticMarkup(<ParallelPlanExplorer />);
    expect(html).toContain('<figure class="viz-explorable" aria-label="64 张卡上的并行配置：拖动 (t, p, N_DP)、ZeRO 和重算，看每张卡的显存、一步的时间和通信怎样变">');
    expect(html).toContain('<p class="ppx__note">示意：一个 GPT 式的 70B 模型（Ψ = 7 × 10¹⁰ 个参数，隐藏维度 8,192、64 个头、80 层，不是 Llama 2 70B 的 GQA 和 SwiGLU），序列长度 4,096，micro-batch b = 1，64 张 80 GB 的卡，全局 batch 256 条序列，所以每个流水线一步 m = 256/N_DP 个 micro-batch。显存按 1 GB = 10⁹ 字节：参数、梯度 BF16 各 2 字节，优化器状态每个参数 12 字节（混合精度 Adam），每张卡存 1/(tp) 的参数，ZeRO 再在 N_DP 张卡之间切（ZeRO-1 切优化器状态，ZeRO-2 再切梯度，ZeRO-3 再切参数）；激活按 2205.05198 v1 §4 的账，t 大于 1 时都开序列并行，选择性重算不存分数和 softmax 那一段，整层重算每层只存输入 2sbh；1F1B 的第一级存 min(m, p) 个 micro-batch、每个 L/p 层，这五种配置都是 80 层的量。嵌入和输出层的激活、通信缓冲、FSDP 临时拼出的整层参数和显存碎片都不画；显存超出 160 GB 的部分不画，合计写在右边。时间只扣两样：bubble 和重算多做的 FLOPs（选择性重算按 2205.05198 v1 附录 A 式 8 比式 7、去掉词表那一项，是 14/13；整层重算是 4/3），没算通信和掉队，所以计算那一段只是 MFU 的上限。通信按 BF16 和 ring 的 (N − 1)/N：张量并行每层每个 micro-batch 4 次 all-reduce 的量（整层重算 6 次，序列并行反向多出的 all-gather 不算）；数据并行累积 m 个 micro-batch，每张卡发 DDP 和 ZeRO-1 的 2Ψ/(tp)、ZeRO-2 的 (m + 1)Ψ/(tp)、ZeRO-3 的 3mΨ/(tp) 个元素再乘 (N_DP − 1)/N_DP；流水线是相邻两级之间一个方向的量。图里的数都按这些设定精确算出。每根条右边的小色块按条里从左往右的顺序各对应一段，窄的段、画不下的段也可以指着它的色块。</p>');
    expect([...html.matchAll(/<span>([^<]*)<\/span>/g)].map((m) => m[1])).toEqual(['配置 t × p × N_DP', 'ZeRO', '重算']);
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((m) => m[1])).toEqual(['8 × 1 × 8', 'ZeRO-1', '选择性重算']);
    expect(html).toContain('<div class="ppx" data-t="8" data-p="1" data-ndp="8" data-m="32" data-zero="1" data-recomp="sel" data-fit="1">');
    expect(html).not.toContain('<!--');
  });

  it('PP_PARAMS: the three sliders, with every step’s format', () => {
    expect(PP_PARAMS.some((q) => 'step' in q)).toBe(false);
    expect(PP_PARAMS.map((q) => [q.key, q.label, q.min, q.max, q.initial])).toEqual([
      ['c', '配置 t × p × N_DP', 0, 4, 1],
      ['z', 'ZeRO', 0, 3, 1],
      ['r', '重算', 0, 2, 1],
    ]);
    expect([0, 1, 2, 3, 4].map(PP_PARAMS[0].format)).toEqual(['1 × 1 × 64', '8 × 1 × 8', '4 × 2 × 8', '1 × 8 × 8', '8 × 8 × 1']);
    expect([0, 1, 2, 3].map(PP_PARAMS[1].format)).toEqual(['DDP', 'ZeRO-1', 'ZeRO-2', 'ZeRO-3']);
    expect([0, 1, 2].map(PP_PARAMS[2].format)).toEqual(['不重算', '选择性重算', '整层重算']);
  });

  it('the colours: no fill is --warn or --link-hl, and in each bar every two fills differ by at least 20 ΔE76 in both themes, as does the lit stroke from every fill', () => {
    const css = readFileSync('src/styles/viz.css', 'utf8');
    const tokens = readFileSync('src/styles/tokens.css', 'utf8');
    const fill = (k: string) => {
      const m = new RegExp(`\\.ppx__seg--${k} \\{ fill: var\\((--[\\w-]+)\\);(?: fill-opacity: ([\\d.]+);)? \\}`).exec(css);
      if (!m) throw new Error(`no fill for ${k}`);
      return [m[1], m[2] === undefined ? 1 : Number(m[2])] as const;
    };
    expect([...PP_MEM_KEYS, ...PP_TIME_KEYS].map((k) => fill(k).join(' '))).toEqual(['--accent 1', '--ok 1', '--viz-latent 0.55', '--viz-muted 1', '--accent 1', '--viz-latent 0.55', '--viz-muted 0.4']);
    expect(css).not.toMatch(/\.ppx__seg--\w+ \{ fill: var\(--(warn|link-hl)\)/);
    // sRGB（D65）→ CIE Lab，ΔE76 是 Lab 里的欧氏距离
    const lab = ([r, g, b]: readonly number[]) => {
      const lin = (c: number) => ((c /= 255) <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
      const [R, G, B] = [lin(r), lin(g), lin(b)];
      const xyz = [(0.4124 * R + 0.3576 * G + 0.1805 * B) / 0.95047, 0.2126 * R + 0.7152 * G + 0.0722 * B, (0.0193 * R + 0.1192 * G + 0.9505 * B) / 1.08883];
      const f = (t: number) => (t > 216 / 24389 ? Math.cbrt(t) : (24389 / 27 * t + 16) / 116);
      const [fx, fy, fz] = xyz.map(f);
      return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
    };
    const dE = (a: readonly number[], b: readonly number[]) => Math.hypot(...lab(a).map((x, i) => x - lab(b)[i]));
    const near: number[] = [];
    for (const sel of [':root', "html[data-theme='dark']"]) {
      const tk = readTokens(tokens, sel);
      const surf = tk['--surface'];
      const shown = (k: string) => {
        const [name, op] = fill(k);
        const [r, g, b] = over(tk[name], '#000000').map((x) => x);
        return over(`rgba(${r}, ${g}, ${b}, ${op})`, surf);
      };
      const lit = over(tk['--link-hl'], surf);
      for (const keys of [PP_MEM_KEYS, PP_TIME_KEYS] as readonly (readonly string[])[]) {
        for (const [i, a] of keys.entries()) {
          near.push(dE(shown(a), lit));
          for (const b of keys.slice(i + 1)) near.push(dE(shown(a), shown(b)));
        }
      }
    }
    // 实测最近的一对是深色主题下主色和 0.55 的紫（32.4）
    expect(Math.min(...near)).toBeGreaterThan(20);
    expect(Math.min(...near).toFixed(1)).toBe('32.4');
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/parallel-plan.test.tsx`
Expected：失败，报 `Cannot find module '/src/components/viz/ParallelPlanExplorer'`（文件还不存在）。

- [ ] **Step 3: 模型、读数和几何**

新建 `src/lib/parallel-plan.ts`：

```ts
import { BYTES_PER_PARAM, isSharded, type ZeroStage, type ZeroState } from './zero';

/**
 * parallelism-planning 的图（示意）：一个 GPT 式的 70B 模型在 64 张 80 GB 的卡上，三种并行度 (t, p, N_DP)、ZeRO 和重算怎样改每张卡的显存、一步的时间和通信。
 * 形状是示意的：Ψ = 7 × 10¹⁰ 个参数，隐藏维度 h = 8192、a = 64 个头、L = 80 层（2205.05198 那样的 GPT 层，不是 Llama 2 70B 的 GQA 和 SwiGLU），
 * 序列长度 s = 4096、micro-batch b = 1，全局 batch 256 条序列，所以每个流水线一步 m = 256/(N_DP·b) 个 micro-batch。
 * 显存（字节，都是精确的整数）：
 *   模型状态按 src/lib/zero.ts 的 BYTES_PER_PARAM（参数 2、梯度 2、优化器状态 12）和 isSharded：每张卡存 Ψ/(tp) 个参数的状态，ZeRO 再在 N_DP 张卡之间切；
 *   激活按 2205.05198 v1 §4 的账（activation-recompute 那一页的式子），t > 1 时都开序列并行：不重算 sbh(34 + 5as/h)/t，选择性重算 34sbh/t，整层重算每层只存输入 2sbh；
 *   1F1B 的第一级存 min(m, p) 个 micro-batch、每个 L/p 层（这五种配置都是 m ≥ p，所以都是 L 层的量）。
 * 时间（示意）：只扣 1F1B 的 bubble (p − 1)/(m + p − 1) 和重算多做的 FLOPs（HFU/MFU 不重算时是 1，选择性重算 (1 + s/3h)/(1 + s/6h)，即 2205.05198 v1 附录 A 式 8 比式 7、去掉词表那一项，整层重算 4/3），
 *   没算通信和掉队，所以计算那一段是 MFU 的上限。
 * 通信（字节，BF16 每个元素 2 字节，ring 的 (N − 1)/N）：张量并行每层每个 micro-batch 4 次 all-reduce 的量 2(t − 1)/t·bsh（整层重算 6 次，序列并行反向多出的 all-gather 不算），
 *   数据并行累积 m 个 micro-batch：DDP 和 ZeRO-1 2Ψ'，ZeRO-2 (m + 1)Ψ'，ZeRO-3 3mΨ' 个元素再乘 (N_DP − 1)/N_DP（Ψ' = Ψ/(tp)），
 *   流水线是相邻两级之间一个方向每个 micro-batch bsh/t 个元素。
 */
export const PP_PSI = 70_000_000_000;
export const PP_SHAPE = { h: 8192, a: 64, L: 80, s: 4096, b: 1 } as const;
export const PP_GPUS = 64;
/** 全局 batch，按序列条数 */
export const PP_BATCH = 256;
/** 每张卡的显存（1 GB = 10⁹ 字节） */
export const PP_HBM = 80e9;

export interface PpConfig {
  t: number;
  p: number;
  n: number;
}
/** 「并行配置」滑块的五档：(t, p, N_DP)，乘起来都是 64 */
export const PP_CONFIGS: readonly PpConfig[] = [
  { t: 1, p: 1, n: 64 },
  { t: 8, p: 1, n: 8 },
  { t: 4, p: 2, n: 8 },
  { t: 1, p: 8, n: 8 },
  { t: 8, p: 8, n: 1 },
];
export const PP_ZERO_NAMES: readonly string[] = ['DDP', 'ZeRO-1', 'ZeRO-2', 'ZeRO-3'];
export type PpRecomp = 'none' | 'sel' | 'full';
export const PP_RECOMPS: readonly PpRecomp[] = ['none', 'sel', 'full'];
export const PP_RECOMP_NAMES: Readonly<Record<PpRecomp, string>> = { none: '不重算', sel: '选择性重算', full: '整层重算' };
/** 三个滑块的初值（档的序号）：8 × 1 × 8、ZeRO-1、选择性重算 */
export const PP_INIT = { c: 1, z: 1, r: 1 } as const;

export type PpMemKey = 'param' | 'grad' | 'optim' | 'act';
/** 显存条里从左往右的顺序 */
export const PP_MEM_KEYS: readonly PpMemKey[] = ['param', 'grad', 'optim', 'act'];
export type PpTimeKey = 'compute' | 'recomp' | 'bubble';
/** 时间条里从左往右的顺序 */
export const PP_TIME_KEYS: readonly PpTimeKey[] = ['compute', 'recomp', 'bubble'];

const posInt = (x: number) => Number.isInteger(x) && x > 0;

/** 配置的守卫，按这个顺序查：t、p、N_DP 是正整数，t 整除头数，p 整除层数，N_DP·b 整除全局 batch，t·p·N_DP 是 64 张卡 */
export function ppCheckConfig(c: PpConfig): void {
  const { t, p, n } = c;
  if (![t, p, n].every(posInt)) throw new Error(`the parallel degrees t, p, N_DP must be positive integers, got ${t}, ${p}, ${n}`);
  const { a, L, b } = PP_SHAPE;
  // tensor-parallel 那一页要 a 和 4h 都被 t 整除；这里 4h = 512a，整除 a 就整除 4h，所以只查 a
  if (a % t !== 0) throw new Error(`t must divide the heads a = ${a}, got t = ${t}`);
  if (L % p !== 0) throw new Error(`p must divide the layers L = ${L}, got p = ${p}`);
  if (PP_BATCH % (n * b) !== 0) throw new Error(`N_DP·b must divide the global batch ${PP_BATCH}, got N_DP = ${n}`);
  if (t * p * n !== PP_GPUS) throw new Error(`t·p·N_DP must be the ${PP_GPUS} GPUs, got ${t}·${p}·${n} = ${t * p * n}`);
}

/** 每个流水线一步的 micro-batch 数 m = 全局 batch/(N_DP·b) */
export function ppMicroBatches(c: PpConfig): number {
  ppCheckConfig(c);
  return PP_BATCH / (c.n * PP_SHAPE.b);
}

function checkRecomp(r: PpRecomp) {
  if (!PP_RECOMPS.includes(r)) throw new Error(`the recompute mode is none, sel or full, got ${r}`);
}

export interface PpShape {
  h: number;
  a: number;
  s: number;
  b: number;
}
/**
 * 一层存下的激活（字节），t > 1 时开序列并行（t = 1 时开不开一样）：不重算 (34sbh + 5as²b)/t，选择性重算 34sbh/t，整层重算 2sbh（每层只存输入，不除以 t）。
 * 形状作参数传进来，单元测试拿 GPT-3 175B 的形状和 src/lib/act-memory.ts 的 amLayer 对上。
 */
export function ppLayerActAt(shape: PpShape, t: number, r: PpRecomp): number {
  const { h, a, s, b } = shape;
  if (![h, a, s, b].every(posInt)) throw new Error(`the shape h, a, s, b must be positive integers, got ${h}, ${a}, ${s}, ${b}`);
  if (!posInt(t)) throw new Error(`the tensor-parallel degree must be a positive integer, got ${t}`);
  checkRecomp(r);
  const sbh = s * b * h;
  if (r === 'full') return 2 * sbh;
  return (34 * sbh + (r === 'none' ? 5 * a * s * s * b : 0)) / t;
}

/** 本图的形状下一层的激活 */
export function ppLayerAct(t: number, r: PpRecomp): number {
  return ppLayerActAt(PP_SHAPE, t, r);
}

/** 1F1B 时第一级存的层数：min(m, p) 个 micro-batch，每个 L/p 层 */
export function ppFirstStageLayers(p: number, m: number): number {
  if (!posInt(p) || PP_SHAPE.L % p !== 0) throw new Error(`p must divide the layers L = ${PP_SHAPE.L}, got p = ${p}`);
  if (!posInt(m)) throw new Error(`the number of micro-batches m must be a positive integer, got ${m}`);
  return (PP_SHAPE.L / p) * Math.min(m, p);
}

function checkZero(z: number): asserts z is ZeroStage {
  if (!(z === 0 || z === 1 || z === 2 || z === 3)) throw new Error(`the ZeRO stage is 0, 1, 2 or 3, got ${z}`);
}

/** 模型状态（字节）：每张卡 Ψ/(tp) 个参数的参数、梯度、优化器状态，ZeRO 切的那几种再除以 N_DP */
export function ppState(z: number, c: PpConfig): Record<ZeroState, number> {
  checkZero(z);
  ppCheckConfig(c);
  const g = PP_PSI / (c.t * c.p);
  const per = (st: ZeroState) => (BYTES_PER_PARAM[st] * g) / (isSharded(z, st) ? c.n : 1);
  return { param: per('param'), grad: per('grad'), optim: per('optim') };
}

export interface PpMemory extends Record<PpMemKey, number> {
  total: number;
}
/** 每张卡的显存：模型状态加第一级的激活 */
export function ppMemory(c: PpConfig, z: number, r: PpRecomp): PpMemory {
  const st = ppState(z, c);
  const act = ppFirstStageLayers(c.p, ppMicroBatches(c)) * ppLayerAct(c.t, r);
  return { ...st, act, total: st.param + st.grad + st.optim + act };
}

/** HFU/MFU：重算多做的 FLOPs 和模型 FLOPs 之比加 1 */
export function ppRatio(r: PpRecomp): number {
  checkRecomp(r);
  const { s, h } = PP_SHAPE;
  if (r === 'none') return 1;
  if (r === 'sel') return (1 + s / (3 * h)) / (1 + s / (6 * h));
  return 4 / 3;
}

/** 1F1B 的 bubble 占一步的比例 (p − 1)/(m + p − 1) */
export function ppBubble(p: number, m: number): number {
  if (!posInt(p)) throw new Error(`the number of stages p must be a positive integer, got ${p}`);
  if (!posInt(m)) throw new Error(`the number of micro-batches m must be a positive integer, got ${m}`);
  return (p - 1) / (m + p - 1);
}

/** 一步的时间（示意）怎样分：bubble、重算多做的前向和剩下的计算（MFU 的上限），加起来是 1 */
export function ppTime(c: PpConfig, r: PpRecomp): Record<PpTimeKey, number> {
  const bubble = ppBubble(c.p, ppMicroBatches(c));
  const compute = (1 - bubble) / ppRatio(r);
  return { compute, recomp: 1 - bubble - compute, bubble };
}

export type PpCommKey = 'tp' | 'dp' | 'pp';
/** 一步的通信（字节，BF16）：张量并行和数据并行是每张卡发的，流水线是相邻两级之间一个方向的 */
export function ppComm(c: PpConfig, z: number, r: PpRecomp): Record<PpCommKey, number> {
  checkZero(z);
  checkRecomp(r);
  const m = ppMicroBatches(c);
  const { t, p, n } = c;
  const { s, b, h, L } = PP_SHAPE;
  const bsh = b * s * h;
  const tp = m * (L / p) * (r === 'full' ? 6 : 4) * ((2 * (t - 1)) / t) * bsh * 2;
  const times = z <= 1 ? 2 : z === 2 ? m + 1 : 3 * m;
  const dp = times * ((n - 1) / n) * (PP_PSI / (t * p)) * 2;
  const pp = p > 1 ? ((m * bsh) / t) * 2 : 0;
  return { tp, dp, pp };
}

/** 字节数的读数：0 写成「0」，别的按 10 进制的 MB、GB、TB 取三位有效数字（toPrecision(3)），数和单位之间是不断行的空格；只收 0 和 [10⁶, 999.5 × 10¹²) */
export function ppFmt(x: number): string {
  if (x === 0) return '0';
  if (!(x >= 1e6 && x < 999.5e12)) throw new Error(`bytes are 0 or in [1e6, 999.5e12), got ${x}`);
  const units: readonly (readonly [number, string])[] = [
    [1e6, 'MB'],
    [1e9, 'GB'],
    [1e12, 'TB'],
  ];
  let i = x >= 1e12 ? 2 : x >= 1e9 ? 1 : 0;
  // 进位到 1000 时换下一个单位（999.6 MB 写成 1.00 GB）
  if (i < 2 && Number((x / units[i][0]).toPrecision(3)) >= 1000) i += 1;
  return `${(x / units[i][0]).toPrecision(3)}\u00a0${units[i][1]}`;
}

/** 比例的读数：0 写成「0」，别的是三位有效数字的百分数；只收 0 和 [10⁻⁸, 1] */
export function ppPct(r: number): string {
  if (r === 0) return '0';
  if (!(r >= 1e-8 && r <= 1)) throw new Error(`a share is 0 or in [1e-8, 1], got ${r}`);
  return `${(100 * r).toPrecision(3)}%`;
}

export interface PpReadouts {
  cfg: string;
  m: string;
  zero: string;
  re: string;
  param: string;
  grad: string;
  optim: string;
  act: string;
  total: string;
  fit: string;
  bubble: string;
  recomp: string;
  compute: string;
  tp: string;
  dp: string;
  pp: string;
}

function checkSwitches(ci: number, z: number, ri: number) {
  if (PP_CONFIGS[ci] === undefined) throw new Error(`the configuration switch is an integer in [0, ${PP_CONFIGS.length - 1}], got ${ci}`);
  if (PP_ZERO_NAMES[z] === undefined) throw new Error(`the ZeRO switch is an integer in [0, 3], got ${z}`);
  if (PP_RECOMPS[ri] === undefined) throw new Error(`the recompute switch is an integer in [0, 2], got ${ri}`);
}

/** 读数：三个滑块的档（配置、ZeRO、重算的序号） */
export function ppReadouts(ci: number, z: number, ri: number): PpReadouts {
  checkSwitches(ci, z, ri);
  const c = PP_CONFIGS[ci];
  const r = PP_RECOMPS[ri];
  const mem = ppMemory(c, z, r);
  const time = ppTime(c, r);
  const comm = ppComm(c, z, r);
  return {
    cfg: `${c.t} × ${c.p} × ${c.n}`,
    m: String(ppMicroBatches(c)),
    zero: PP_ZERO_NAMES[z],
    re: PP_RECOMP_NAMES[r],
    param: ppFmt(mem.param),
    grad: ppFmt(mem.grad),
    optim: ppFmt(mem.optim),
    act: ppFmt(mem.act),
    total: ppFmt(mem.total),
    fit: mem.total <= PP_HBM ? '放得下' : '放不下',
    bubble: ppPct(time.bubble),
    recomp: ppPct(time.recomp),
    compute: ppPct(time.compute),
    tp: ppFmt(comm.tp),
    dp: ppFmt(comm.dp),
    pp: ppFmt(comm.pp),
  };
}

export const PPX = {
  W: 400,
  H: 150,
  TITLE_Y: 14,
  /** 显存条：0 到 CAP（160 GB）画 BW 宽，超出的不画 */
  Y_MEM: 22,
  AXIS_Y: 42,
  TICK_Y: 53,
  TITLE2_Y: 72,
  /** 时间条：0 到 100% 画 BW 宽 */
  Y_TIME: 80,
  AXIS2_Y: 100,
  TICK2_Y: 111,
  LEGEND_Y: 128,
  LEGEND_Y2: 144,
  X0: 8,
  BW: 280,
  BAR_H: 16,
  CAP: 160e9,
  /** 条右边的小格：从轴的右端空 GAP 起，每格 MINW 宽，格里画一个 CHIP_W × CHIP_H 的色块；显存的合计写在最后一格右边 4 */
  GAP: 4,
  MINW: 8,
  CHIP_W: 6,
  CHIP_H: 10,
} as const;

const fix = (x: number) => Number(x.toFixed(2));

/** 显存条上 bytes 字节处的横坐标，超出 CAP 的画在轴的右端 */
export function ppxMemX(bytes: number): number {
  if (!(Number.isFinite(bytes) && bytes >= 0)) throw new Error(`bytes must be a finite number ≥ 0, got ${bytes}`);
  return fix(PPX.X0 + (Math.min(bytes, PPX.CAP) / PPX.CAP) * PPX.BW);
}

/** 时间条上 frac（0 到 1）处的横坐标 */
export function ppxTimeX(frac: number): number {
  if (!(frac >= 0 && frac <= 1)) throw new Error(`a fraction in [0, 1], got ${frac}`);
  return fix(PPX.X0 + frac * PPX.BW);
}

export interface PpSeg<K extends string> {
  key: K;
  x: number;
  w: number;
}
/** 显存条的各段：按 PP_MEM_KEYS 的顺序从 X0 往右接着画，超出 CAP 的部分不画，看不见（宽为 0）的段不画 */
export function ppxMemSegs(mem: Record<PpMemKey, number>): PpSeg<PpMemKey>[] {
  const out: PpSeg<PpMemKey>[] = [];
  let cum = 0;
  for (const k of PP_MEM_KEYS) {
    const x = ppxMemX(cum);
    cum += mem[k];
    const w = fix(ppxMemX(cum) - x);
    if (w > 0) out.push({ key: k, x, w });
  }
  return out;
}

/** 时间条的各段：按 PP_TIME_KEYS 的顺序，是 0 的段不画；最后一段画到 100% 处 */
export function ppxTimeSegs(time: Record<PpTimeKey, number>): PpSeg<PpTimeKey>[] {
  const out: PpSeg<PpTimeKey>[] = [];
  let cum = 0;
  for (const k of PP_TIME_KEYS) {
    if (time[k] === 0) continue;
    const x = ppxTimeX(Math.min(cum, 1));
    cum += time[k];
    out.push({ key: k, x, w: fix(ppxTimeX(Math.min(cum, 1)) - x) });
  }
  return out;
}

/** 条右边的小格：给出的每个 key 一格，按顺序从 X0 + BW + GAP 起一格接一格，每格 MINW 宽 */
export function ppxSlots<K extends string>(keys: readonly K[]): PpSeg<K>[] {
  const start = PPX.X0 + PPX.BW + PPX.GAP;
  return keys.map((key, i) => ({ key, x: fix(start + i * PPX.MINW), w: PPX.MINW }));
}

/** 小格里的色块：在格子正中，左右各空 (MINW − CHIP_W)/2 */
export function ppxChipX(slot: { x: number }): number {
  return fix(slot.x + (PPX.MINW - PPX.CHIP_W) / 2);
}

/** 显存的合计写在四个小格右边 4 */
export const PPX_TOTAL_X = fix(PPX.X0 + PPX.BW + PPX.GAP + PP_MEM_KEYS.length * PPX.MINW + 4);
```

图是示意：一个 GPT 式的 70B 模型（$\Psi = 7 \times 10^{10}$，$h = 8192$、$a = 64$、$L = 80$，2205.05198 那样的层，不是 Llama 2 70B 的 GQA 和 SwiGLU），$s = 4096$、$b = 1$，64 张 80 GB 的卡，全局 batch 256 条序列。五档配置乘起来都是 64，都满足守卫（$t$ 整除 64 个头，$p$ 整除 80 层，$N_{\text{DP}}$ 整除 256），而且都是 $m \ge p$，所以 1F1B 的第一级存的都是 80 层的量。模型状态不自己写字节数：每张卡那 $\Psi/(tp)$ 个参数乘 `zero.ts` 的 `BYTES_PER_PARAM`，`isSharded` 说切的再除以 $N_{\text{DP}}$（$t p = 8$ 时 DDP 到 ZeRO-3 是 140 / 48.125 / 32.8125 / 17.5 GB，就是 zero-fsdp 那一页的 16 / 5.5 / 3.75 / 2 字节一个参数）。激活按 2205.05198 v1 §4（activation-recompute 那一页的式子），$t > 1$ 时都开序列并行；单元测试拿 GPT-3 175B 的形状在六个 $s$、四个 $t$ 上和 `src/lib/act-memory.ts` 的 `amLayer` 对上。时间只扣 bubble 和重算（选择性重算 $14/13$，整层重算 $4/3$），通信按 BF16 和 ring 的 $(N - 1)/N$。三个滑块共 60 种设定，单元测试里的 `TABLE` 逐个钉住 12 个读数（这张表另用 Python 的 Fraction 算过），离四舍五入的中点最近的是 298.49370912 GB，差末位的 0.0063。Task 4 的 pytest 用 Python 孪生把读数和本文件、单元测试里的 `TABLE` 逐个对上。

- [ ] **Step 4: 组件**

新建 `src/components/viz/ParallelPlanExplorer.tsx`：

```tsx
import {
  PP_CONFIGS,
  PP_HBM,
  PP_INIT,
  PP_MEM_KEYS,
  PP_RECOMP_NAMES,
  PP_RECOMPS,
  PP_TIME_KEYS,
  PP_ZERO_NAMES,
  PPX,
  PPX_TOTAL_X,
  ppMemory,
  ppMicroBatches,
  ppReadouts,
  ppTime,
  ppxChipX,
  ppxMemSegs,
  ppxMemX,
  ppxSlots,
  ppxTimeSegs,
  ppxTimeX,
  type PpMemKey,
  type PpTimeKey,
} from '../../lib/parallel-plan';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

const MEM_TICKS: readonly (readonly [number, string])[] = [
  [0, '0'],
  [40e9, '40\u00a0GB'],
  [80e9, '80\u00a0GB'],
  [120e9, '120\u00a0GB'],
  [160e9, '160\u00a0GB'],
];
const TIME_TICKS: readonly (readonly [number, string])[] = [
  [0, '0'],
  [0.25, '25%'],
  [0.5, '50%'],
  [0.75, '75%'],
  [1, '100%'],
];
const NAMES: Record<PpMemKey | PpTimeKey, string> = { param: '参数', grad: '梯度', optim: '优化器状态', act: '激活', compute: '计算（MFU 上限）', recomp: '重算多做的前向', bubble: 'bubble' };
/** 图例：第一行是显存的四对，第二行是时间的三对，每一对的左端 */
const KEY_X: Record<PpMemKey | PpTimeKey, number> = { param: 4, grad: 48, optim: 92, act: 170, compute: 4, recomp: 114, bubble: 212 };

/**
 * 两根横条：上面是每张卡的显存（按 PP_MEM_KEYS 从左往右堆参数、梯度、优化器状态和激活，0 到 160 GB 画 BW 宽，超出的不画，虚线是 80 GB），下面是一步的时间（示意，计算、重算多做的前向和 bubble，加起来是 100%）。
 * 每根条的右边是每段一个小格（格里是那一段颜色的色块），显存条再右边是合计。
 * 联动 key：param、grad、optim、act、compute、recomp、bubble，各是条里的那一段（看不见、是 0 时不画）、它的小格和色块、它们接指针的矩形和一行读数；tp、dp、pp 只有一行读数（和解法里的代码行）；合计那一行没有 key。
 * 看得见的段和色块不接指针。接指针的是透明的矩形：每段一个，正好盖住它自己那一段，再加它的小格（MINW 宽），段再窄、画不下也在小格里指得到。图例没有 key：每一对讲它那一项，点亮别的项时变淡。
 */
export function ParallelPlanPlot({ ci, z, ri }: { ci: number; z: number; ri: number }) {
  const rd = ppReadouts(ci, z, ri);
  const c = PP_CONFIGS[ci];
  const r = PP_RECOMPS[ri];
  const mem = ppMemory(c, z, r);
  const time = ppTime(c, r);
  const memSegs = ppxMemSegs(mem);
  const memSlots = ppxSlots(PP_MEM_KEYS);
  const timeSegs = ppxTimeSegs(time);
  const timeSlots = ppxSlots(timeSegs.map((g) => g.key));
  const bars = [
    ...PP_MEM_KEYS.map((k) => [k, memSegs.filter((g) => g.key === k), memSlots.filter((g) => g.key === k), PPX.Y_MEM] as const),
    ...PP_TIME_KEYS.map((k) => [k, timeSegs.filter((g) => g.key === k), timeSlots.filter((g) => g.key === k), PPX.Y_TIME] as const),
  ];
  return (
    <div className="ppx" data-t={c.t} data-p={c.p} data-ndp={c.n} data-m={ppMicroBatches(c)} data-zero={z} data-recomp={r} data-fit={mem.total <= PP_HBM ? 1 : 0}>
      <Board
        width={PPX.W}
        height={PPX.H}
        label={`并行配置 t × p × N_DP = ${rd.cfg}（m = ${rd.m}）、${rd.zero}、${rd.re}：每张卡显存 ${rd.total}，80\u00a0GB 的卡${rd.fit}；bubble ${rd.bubble}，重算 ${rd.recomp}，MFU 上限 ${rd.compute}（示意）；每张卡每步发张量并行 ${rd.tp}、数据并行 ${rd.dp}，流水线相邻两级之间每个方向 ${rd.pp}`}
      >
        <text className="ppx__title" x={4} y={PPX.TITLE_Y}>
          {'每张卡的显存（虚线是 80\u00a0GB）'}
        </text>
        <text className="ppx__title" x={4} y={PPX.TITLE2_Y}>
          一步的时间（示意：只扣 bubble 和重算）
        </text>
        {bars.map(([k, segs, slots, y]) => (
          <g key={k} className={`ppx__set ppx__set--${k}`} data-hl={k}>
            {segs.map((g) => (
              <rect key="v" className={`ppx__seg ppx__seg--${k}`} x={g.x} y={y} width={g.w} height={PPX.BAR_H} />
            ))}
            {slots.map((g) => (
              <rect key="c" className={`ppx__chip ppx__seg--${k}`} x={ppxChipX(g)} y={y + (PPX.BAR_H - PPX.CHIP_H) / 2} width={PPX.CHIP_W} height={PPX.CHIP_H} />
            ))}
            {segs.map((g) => (
              <rect key="h" className="ppx__hit" x={g.x} y={y} width={g.w} height={PPX.BAR_H} />
            ))}
            {slots.map((g) => (
              <rect key="s" className="ppx__slot" x={g.x} y={y} width={g.w} height={PPX.BAR_H} />
            ))}
          </g>
        ))}
        <line className="ppx__cap" x1={ppxMemX(PP_HBM)} y1={PPX.Y_MEM - 3} x2={ppxMemX(PP_HBM)} y2={PPX.Y_MEM + PPX.BAR_H + 3} />
        <text className="ppx__total" x={PPX_TOTAL_X} y={PPX.Y_MEM + 12}>
          {rd.total}
        </text>
        <line className="ppx__axis" x1={PPX.X0} y1={PPX.AXIS_Y} x2={ppxMemX(PPX.CAP)} y2={PPX.AXIS_Y} />
        {MEM_TICKS.map(([v, name]) => (
          <g key={name}>
            <line className="ppx__axis" x1={ppxMemX(v)} y1={PPX.AXIS_Y} x2={ppxMemX(v)} y2={PPX.AXIS_Y + 3} />
            <text className="ppx__tick" x={ppxMemX(v)} y={PPX.TICK_Y} textAnchor="middle">
              {name}
            </text>
          </g>
        ))}
        <line className="ppx__axis" x1={PPX.X0} y1={PPX.AXIS2_Y} x2={ppxTimeX(1)} y2={PPX.AXIS2_Y} />
        {TIME_TICKS.map(([f, name]) => (
          <g key={name}>
            <line className="ppx__axis" x1={ppxTimeX(f)} y1={PPX.AXIS2_Y} x2={ppxTimeX(f)} y2={PPX.AXIS2_Y + 3} />
            <text className="ppx__tick" x={ppxTimeX(f)} y={PPX.TICK2_Y} textAnchor="middle">
              {name}
            </text>
          </g>
        ))}
        <g className="ppx__key">
          {[...PP_MEM_KEYS, ...PP_TIME_KEYS].map((k) => {
            const y = (PP_MEM_KEYS as readonly string[]).includes(k) ? PPX.LEGEND_Y : PPX.LEGEND_Y2;
            return (
              <g key={k} className={`ppx__pair ppx__pair--${k}`}>
                <rect className={`ppx__swatch ppx__seg ppx__seg--${k}`} x={KEY_X[k]} y={y - 8} width={10} height={8} />
                <text className="ppx__name" x={KEY_X[k] + 14} y={y}>
                  {NAMES[k]}
                </text>
              </g>
            );
          })}
        </g>
      </Board>
      <div className="ppx__read">
        <p className="ppx__row-read" data-hl="param">
          {'参数（BF16，每个 2 字节）：'}
          <b data-v="param">{rd.param}</b>
        </p>
        <p className="ppx__row-read" data-hl="grad">
          {'梯度（BF16，每个 2 字节）：'}
          <b data-v="grad">{rd.grad}</b>
        </p>
        <p className="ppx__row-read" data-hl="optim">
          {'优化器状态（FP32 的主参数和 Adam 的两个矩，每个参数 12 字节）：'}
          <b data-v="optim">{rd.optim}</b>
        </p>
        <p className="ppx__row-read" data-hl="act">
          {'激活（1F1B 的第一级存 min(m, p) 个 micro-batch，每个 L/p 层）：'}
          <b data-v="act">{rd.act}</b>
        </p>
        <p className="ppx__row-read">
          {'每张卡合计 '}
          <b data-v="total">{rd.total}</b>
          {'，80\u00a0GB 的卡'}
          <b data-v="fit">{rd.fit}</b>
        </p>
        <p className="ppx__row-read" data-hl="bubble">
          {'bubble（1F1B 的 (p − 1)/(m + p − 1)，m = 256/N_DP = '}
          <b data-v="m">{rd.m}</b>
          {'）：'}
          <b data-v="bubble">{rd.bubble}</b>
        </p>
        <p className="ppx__row-read" data-hl="recomp">
          {'重算多做的前向（占一步）：'}
          <b data-v="recomp">{rd.recomp}</b>
        </p>
        <p className="ppx__row-read" data-hl="compute">
          {'MFU 上限（示意，只扣 bubble 和重算）：'}
          <b data-v="compute">{rd.compute}</b>
        </p>
        <p className="ppx__row-read" data-hl="tp">
          {'张量并行：每张卡每步发 '}
          <b data-v="tp">{rd.tp}</b>
        </p>
        <p className="ppx__row-read" data-hl="dp">
          {'数据并行：每张卡每步发 '}
          <b data-v="dp">{rd.dp}</b>
        </p>
        <p className="ppx__row-read" data-hl="pp">
          {'流水线：相邻两级之间每个方向每步传 '}
          <b data-v="pp">{rd.pp}</b>
        </p>
      </div>
    </div>
  );
}

/** 三个滑块：并行配置、ZeRO 和重算，都按档的序号；导出给单元测试核对 */
export const PP_PARAMS = [
  { key: 'c', label: '配置 t × p × N_DP', min: 0, max: PP_CONFIGS.length - 1, initial: PP_INIT.c, format: (v: number) => `${PP_CONFIGS[v].t} × ${PP_CONFIGS[v].p} × ${PP_CONFIGS[v].n}` },
  { key: 'z', label: 'ZeRO', min: 0, max: PP_ZERO_NAMES.length - 1, initial: PP_INIT.z, format: (v: number) => PP_ZERO_NAMES[v] },
  { key: 'r', label: '重算', min: 0, max: PP_RECOMPS.length - 1, initial: PP_INIT.r, format: (v: number) => PP_RECOMP_NAMES[PP_RECOMPS[v]] },
];

export default function ParallelPlanExplorer() {
  return (
    <Explorable label="64 张卡上的并行配置：拖动 (t, p, N_DP)、ZeRO 和重算，看每张卡的显存、一步的时间和通信怎样变" params={PP_PARAMS}>
      {({ c, z, r }) => (
        <>
          <ParallelPlanPlot ci={c} z={z} ri={r} />
          <p className="ppx__note">
            示意：一个 GPT 式的 70B 模型（Ψ = 7 × 10¹⁰ 个参数，隐藏维度 8,192、64 个头、80 层，不是 Llama 2 70B 的 GQA 和 SwiGLU），序列长度 4,096，micro-batch b = 1，64 张 80 GB 的卡，全局 batch 256 条序列，所以每个流水线一步 m = 256/N_DP 个 micro-batch。显存按 1 GB = 10⁹ 字节：参数、梯度 BF16 各 2 字节，优化器状态每个参数 12 字节（混合精度 Adam），每张卡存 1/(tp) 的参数，ZeRO 再在 N_DP 张卡之间切（ZeRO-1 切优化器状态，ZeRO-2 再切梯度，ZeRO-3 再切参数）；激活按 2205.05198 v1 §4 的账，t 大于 1 时都开序列并行，选择性重算不存分数和 softmax 那一段，整层重算每层只存输入 2sbh；1F1B 的第一级存 min(m, p) 个 micro-batch、每个 L/p 层，这五种配置都是 80 层的量。嵌入和输出层的激活、通信缓冲、FSDP 临时拼出的整层参数和显存碎片都不画；显存超出 160 GB 的部分不画，合计写在右边。时间只扣两样：bubble 和重算多做的 FLOPs（选择性重算按 2205.05198 v1 附录 A 式 8 比式 7、去掉词表那一项，是 14/13；整层重算是 4/3），没算通信和掉队，所以计算那一段只是 MFU 的上限。通信按 BF16 和 ring 的 (N − 1)/N：张量并行每层每个 micro-batch 4 次 all-reduce 的量（整层重算 6 次，序列并行反向多出的 all-gather 不算）；数据并行累积 m 个 micro-batch，每张卡发 DDP 和 ZeRO-1 的 2Ψ/(tp)、ZeRO-2 的 (m + 1)Ψ/(tp)、ZeRO-3 的 3mΨ/(tp) 个元素再乘 (N_DP − 1)/N_DP；流水线是相邻两级之间一个方向的量。图里的数都按这些设定精确算出。每根条右边的小色块按条里从左往右的顺序各对应一段，窄的段、画不下的段也可以指着它的色块。
          </p>
        </>
      )}
    </Explorable>
  );
}
```

两根横条：上面每张卡的显存，从左往右堆参数、梯度、优化器状态和激活，0 到 160 GB 画 280 宽，超出的不画，合计写在右边，虚线是 80 GB；下面一步的时间，计算（MFU 的上限）、重算多做的前向和 bubble，加起来是 100%。看得见的段不接指针；每一段上面叠一个正好和它一样大的透明矩形，条右边每个有值的 key 再有一个 8 宽的小格（格里是 6 × 10 的色块），所以窄的段也有地方指（最窄的一段是 1 × 8 × 8、ZeRO-2、整层重算时的梯度，3.82 宽）。

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/parallel-plan.test.tsx`
Expected：`Tests  16 passed (16)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾（Task 1 的 `f8x__` 一节后面）追加（前面空一行）：

```css
/* ---------- ParallelPlanExplorer（parallelism-planning 的 Explorable；模型和几何在 src/lib/parallel-plan.ts） ---------- */
/* 两根横条：上面每张卡的显存（参数主色、梯度绿、优化器状态 0.55 的紫、激活灰；0 到 160 GB，超出的不画，虚线是 80 GB），下面一步的时间（计算主色、重算多做的前向 0.55 的紫、bubble 0.4 的灰）；同一根条里两两 ΔE76 至少 20（两种主题都量，见单元测试） */
/* 看得见的段和条右边的色块不接指针；接指针的是透明的矩形：每段一个，正好盖住它自己那一段，再加条右边它的小格（8 宽，格里是色块）；点亮时段和色块描 2px 的 --link-hl，接指针的矩形不描边，描边宽也是 0（pointer-events: all 时描边那一圈也接指针） */
/* 图例没有 key：每一对讲它那一项，点亮别的项时变淡；tp、dp、pp 只有读数和代码行 */
.viz-svg .ppx__name, .viz-svg .ppx__title, .viz-svg .ppx__total { font-family: var(--font-sans); font-size: 10px; fill: var(--text); }
.viz-svg .ppx__total { fill: var(--text-2); }
.viz-svg .ppx__tick { font-family: var(--font-sans); font-size: 9px; fill: var(--text-2); }
.viz-svg .ppx__name, .viz-svg .ppx__title, .viz-svg .ppx__total, .viz-svg .ppx__tick, .viz-svg .ppx__axis, .viz-svg .ppx__cap, .viz-svg .ppx__seg, .viz-svg .ppx__swatch, .viz-svg .ppx__chip { pointer-events: none; }
.ppx__axis { stroke: var(--border); stroke-width: 1; }
.ppx__cap { stroke: var(--text); stroke-width: 1; stroke-dasharray: 3 2; }
.ppx__seg, .ppx__chip { stroke: var(--surface); stroke-width: 0.5; }
.ppx__seg--param { fill: var(--accent); }
.ppx__seg--grad { fill: var(--ok); }
.ppx__seg--optim { fill: var(--viz-latent); fill-opacity: 0.55; }
.ppx__seg--act { fill: var(--viz-muted); }
.ppx__seg--compute { fill: var(--accent); }
.ppx__seg--recomp { fill: var(--viz-latent); fill-opacity: 0.55; }
.ppx__seg--bubble { fill: var(--viz-muted); fill-opacity: 0.4; }
.viz-svg .ppx__hit, .viz-svg .ppx__slot, .viz-svg [data-hl-on] .ppx__hit, .viz-svg [data-hl-on] .ppx__slot { fill: transparent; stroke: none; stroke-width: 0; pointer-events: all; }
.viz-svg [data-hl-on] .ppx__seg, .viz-svg [data-hl-on] .ppx__chip { stroke: var(--link-hl); stroke-width: 2px; }
.ppx__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.ppx__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.ppx__read b { color: var(--accent); white-space: nowrap; }
.ppx__row-read[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
html[data-hl-active]:not(:has(.ppx__set--param[data-hl-on])) .viz-svg .ppx__pair--param { opacity: 0.25; }
html[data-hl-active]:not(:has(.ppx__set--grad[data-hl-on])) .viz-svg .ppx__pair--grad { opacity: 0.25; }
html[data-hl-active]:not(:has(.ppx__set--optim[data-hl-on])) .viz-svg .ppx__pair--optim { opacity: 0.25; }
html[data-hl-active]:not(:has(.ppx__set--act[data-hl-on])) .viz-svg .ppx__pair--act { opacity: 0.25; }
html[data-hl-active]:not(:has(.ppx__set--compute[data-hl-on])) .viz-svg .ppx__pair--compute { opacity: 0.25; }
html[data-hl-active]:not(:has(.ppx__set--recomp[data-hl-on])) .viz-svg .ppx__pair--recomp { opacity: 0.25; }
html[data-hl-active]:not(:has(.ppx__set--bubble[data-hl-on])) .viz-svg .ppx__pair--bubble { opacity: 0.25; }
.ppx__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
/* 配置的取值「1 × 1 × 64」约 6em 宽，比默认的 4.5em 宽；三个滑块都用 6.5em，600 宽以下照旧（名字和数值一行、轨道一行） */
.viz-explorable:has(.ppx) .viz-slider { grid-template-columns: auto minmax(100px, 1fr) 6.5em; }
@media (max-width: 600px) {
  .viz-explorable:has(.ppx) .viz-slider { grid-template-columns: minmax(0, 1fr) auto; }
}
```

颜色：参数和计算 `--accent`，梯度 `--ok`，优化器状态和重算 `--viz-latent` 的 0.55（亮色主题里不透明的 `--viz-latent` 和 `--accent` 只差 15.9 ΔE76），激活 `--viz-muted`，bubble `--viz-muted` 的 0.4；同一根条里两两、和点亮时的 `--link-hl` 都至少差 20 ΔE76（两种主题都量，最近的 32.4，单元测试核对）。都不用 `--warn`。点亮的段和色块描 2px 的 `--link-hl`；接指针的矩形和小格 `fill: transparent; stroke: none; stroke-width: 0`，点亮时也一样（`pointer-events: all` 时描边那一圈也接指针）。图例的一对不带 key，点亮别的 key 时变淡。三个滑块的取值一列 6.5em（「1 × 1 × 64」约 6em 宽，默认的 4.5em 放不下），600px 以下照全站的写法回到名字和取值一行、滑块一行。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/parallel-plan.test.tsx`，看到失败后恢复（先 `cp <文件> .superpowers/sdd/15c-logs/task-3/<文件名>.bak`，看完 `cp` 回来，再 `cmp` 确认一样）。第 1 到 61 条改 `src/lib/parallel-plan.ts`，第 62 到 91 条改 `src/components/viz/ParallelPlanExplorer.tsx`，第 92 到 94 条改 `src/styles/viz.css`：

`src/lib/parallel-plan.ts`：

1. `export const PP_PSI = 70_000_000_000;` 改成 `export const PP_PSI = 7_000_000_000;`（参数个数写成 7B）：`8 failed`
2. `export const PP_SHAPE = { h: 8192, a: 64, L: 80, s: 4096, b: 1 } as const;` 改成 `export const PP_SHAPE = { h: 8192, a: 64, L: 80, s: 2048, b: 1 } as const;`（序列长度 2048）：`8 failed`
3. `export const PP_BATCH = 256;` 改成 `export const PP_BATCH = 512;`（全局 batch 512）：`9 failed`
4. `export const PP_HBM = 80e9;` 改成 `export const PP_HBM = 80 * 2 ** 30;`（80 GB 按 GiB 算）：`3 failed`
5. `  { t: 4, p: 2, n: 8 },` 改成 `  { t: 2, p: 4, n: 8 },`（第三档换成 2 × 4 × 8）：`5 failed`
6. `export const PP_RECOMP_NAMES: Readonly<Record<PpRecomp, string>> = { none: '不重算', sel: '选择性重算', full: '整层重算' };` 改成 `export const PP_RECOMP_NAMES: Readonly<Record<PpRecomp, string>> = { none: '不重算', sel: '整层重算', full: '选择性重算' };`（两种重算的名字对调）：`5 failed`
7. `export const PP_INIT = { c: 1, z: 1, r: 1 } as const;` 改成 `export const PP_INIT = { c: 2, z: 1, r: 1 } as const;`（初值换成 4 × 2 × 8）：`3 failed`
8. `export const PP_MEM_KEYS: readonly PpMemKey[] = ['param', 'grad', 'optim', 'act'];` 改成 `export const PP_MEM_KEYS: readonly PpMemKey[] = ['grad', 'param', 'optim', 'act'];`（显存条里参数和梯度对调）：`5 failed`
9. `export const PP_TIME_KEYS: readonly PpTimeKey[] = ['compute', 'recomp', 'bubble'];` 改成 `export const PP_TIME_KEYS: readonly PpTimeKey[] = ['compute', 'bubble', 'recomp'];`（时间条里重算和 bubble 对调）：`4 failed`
10. `  if (![t, p, n].every(posInt)) throw` 改成 `  if (![t, p].every(posInt)) throw`（不查 N_DP 是正整数）：`1 failed`
11. `  if (a % t !== 0) throw` 改成 `  if (a % (2 * t) !== 0 && t > 64) throw`（t 不整除头数也收）：`1 failed`
12. `  if (L % p !== 0) throw new Error(`p must divide the layers L = ${L}, got p = ${p}`);\n  if (PP_BATCH` 改成 `  if (PP_BATCH`（p 不整除层数也收）：`1 failed`
13. `  if (PP_BATCH % (n * b) !== 0) throw` 改成 `  if (PP_BATCH % n !== 0 && b > 1) throw`（N_DP 不整除全局 batch 也收）：`1 failed`
14. `  if (t * p * n !== PP_GPUS) throw` 改成 `  if (t * p * n > PP_GPUS) throw`（卡数不到 64 也收）：`1 failed`
15. `  return PP_BATCH / (c.n * PP_SHAPE.b);` 改成 `  return PP_BATCH / PP_SHAPE.b;`（m 不除以 N_DP（全局 batch = N_DP·b·m 不成立））：`8 failed`
16. `  if (![h, a, s, b].every(posInt)) throw` 改成 `  if (![h, a, s].every(posInt)) throw`（形状的守卫不查 b）：`1 failed`
17. `  if (!posInt(t)) throw new Error(`the tensor-parallel degree must be a positive integer, got ${t}`);` 改成 `  if (!(t > 0)) throw new Error(`the tensor-parallel degree must be a positive integer, got ${t}`);`（t 收小数）：`1 failed`
18. `  if (r === 'full') return 2 * sbh;` 改成 `  if (r === 'full') return (2 * sbh) / t;`（整层重算的 2sbh 也除以 t）：`3 failed`
19. `  return (34 * sbh + (r === 'none' ? 5 * a * s * s * b : 0)) / t;` 改成 `  return 10 * sbh + (24 * sbh + (r === 'none' ? 5 * a * s * s * b : 0)) / t;`（张量并行时没开序列并行（10sbh 不除以 t））：`6 failed`
20. `  return (34 * sbh + (r === 'none' ? 5 * a * s * s * b : 0)) / t;` 改成 `  return (34 * sbh + 5 * a * s * s * b) / t;`（选择性重算还存分数和 softmax）：`6 failed`
21. `  return (34 * sbh + (r === 'none' ? 5 * a * s * s * b : 0)) / t;` 改成 `  return (34 * sbh + (r === 'none' ? 5 * a * s * b : 0)) / t;`（分数那一项少乘一个 s）：`3 failed`
22. `  return (PP_SHAPE.L / p) * Math.min(m, p);` 改成 `  return PP_SHAPE.L / p;`（激活按每级 L/p 层算（不是第一级存 p 个 micro-batch））：`4 failed`
23. `  return (PP_SHAPE.L / p) * Math.min(m, p);` 改成 `  return (PP_SHAPE.L / p) * p;`（第一级不看 m < p）：`1 failed`
24. `  if (!posInt(p) || PP_SHAPE.L % p !== 0) throw` 改成 `  if (!posInt(p)) throw`（第一级的层数不查 p 整除 L）：`1 failed`
25. `  if (!(z === 0 || z === 1 || z === 2 || z === 3)) throw` 改成 `  if (!(z >= 0 && z <= 3)) throw`（ZeRO 的级收小数）：`1 failed`
26. `  const g = PP_PSI / (c.t * c.p);\n  const per` 改成 `  const g = PP_PSI / c.t;\n  const per`（每张卡的参数不除以 p）：`3 failed`
27. `  const per = (st: ZeroState) => (BYTES_PER_PARAM[st] * g) / (isSharded(z, st) ? c.n : 1);` 改成 `  const per = (st: ZeroState) => (BYTES_PER_PARAM[st] * g) / (isSharded(z, st) ? c.n * c.t * c.p : 1);`（ZeRO 的除数是 N_DP·t·p）：`6 failed`
28. `  const per = (st: ZeroState) => (BYTES_PER_PARAM[st] * g) / (isSharded(z, st) ? c.n : 1);` 改成 `  const per = (st: ZeroState) => (BYTES_PER_PARAM[st] * g) / (isSharded(z + 1, st) ? c.n : 1);`（ZeRO 的级差一）：`6 failed`
29. `  return { ...st, act, total: st.param + st.grad + st.optim + act };` 改成 `  return { ...st, act, total: st.param + st.grad + st.optim };`（合计没加激活）：`4 failed`
30. `  if (r === 'sel') return (1 + s / (3 * h)) / (1 + s / (6 * h));` 改成 `  if (r === 'sel') return 1 + s / (6 * h);`（选择性重算用式 9 的近似 1 + s/6h）：`4 failed`
31. `  return 4 / 3;\n}` 改成 `  return 1;\n}`（整层重算不多算 FLOPs）：`3 failed`
32. `  return (p - 1) / (m + p - 1);` 改成 `  return (p - 1) / m;`（bubble 按理想时间的 (p − 1)/m）：`4 failed`
33. `  if (!posInt(p)) throw new Error(`the number of stages p must be a positive integer, got ${p}`);` 改成 `  if (!(p >= 1)) throw new Error(`the number of stages p must be a positive integer, got ${p}`);`（p 收小数）：`1 failed`
34. `  const compute = (1 - bubble) / ppRatio(r);` 改成 `  const compute = (1 - bubble) * ppRatio(r);`（HFU 的倍数乘到 MFU 上）：`7 failed`
35. `  const compute = (1 - bubble) / ppRatio(r);` 改成 `  const compute = 1 / ppRatio(r);`（计算那一段没扣 bubble）：`6 failed`
36. `  const tp = m * (L / p) * (r === 'full' ? 6 : 4) * ((2 * (t - 1)) / t) * bsh * 2;` 改成 `  const tp = m * (L / p) * 4 * ((2 * (t - 1)) / t) * bsh * 2;`（整层重算也只 4 次 all-reduce）：`2 failed`
37. `  const tp = m * (L / p) * (r === 'full' ? 6 : 4) * ((2 * (t - 1)) / t) * bsh * 2;` 改成 `  const tp = m * L * (r === 'full' ? 6 : 4) * ((2 * (t - 1)) / t) * bsh * 2;`（张量并行按全部 L 层算）：`3 failed`
38. `  const tp = m * (L / p) * (r === 'full' ? 6 : 4) * ((2 * (t - 1)) / t) * bsh * 2;` 改成 `  const tp = m * (L / p) * (r === 'full' ? 6 : 4) * 2 * bsh * 2;`（张量并行没乘 (t − 1)/t）：`3 failed`
39. `  const times = z <= 1 ? 2 : z === 2 ? m + 1 : 3 * m;` 改成 `  const times = z <= 2 ? 2 : 3;`（数据并行不按累积的 m 算）：`2 failed`
40. `  const dp = times * ((n - 1) / n) * (PP_PSI / (t * p)) * 2;` 改成 `  const dp = times * (PP_PSI / (t * p)) * 2;`（数据并行没乘 (N − 1)/N）：`3 failed`
41. `  const pp = p > 1 ? ((m * bsh) / t) * 2 : 0;` 改成 `  const pp = p > 1 ? m * bsh * 2 : 0;`（流水线的量不除以 t）：`3 failed`
42. `  const pp = p > 1 ? ((m * bsh) / t) * 2 : 0;` 改成 `  const pp = p > 1 ? ((2 * m * bsh) / t) * 2 : 0;`（流水线写成两个方向的和）：`3 failed`
43. `  if (!(x >= 1e6 && x < 999.5e12)) throw new Error(`bytes are 0 or in [1e6, 999.5e12), got ${x}`);` 改成 `  if (!(x >= 1e6 && x <= 999.5e12)) throw new Error(`bytes are 0 or in [1e6, 999.5e12), got ${x}`);`（收 999.5 TB）：`1 failed`
44. `  if (!(x >= 1e6 && x < 999.5e12)) throw new Error(`bytes are 0 or in [1e6, 999.5e12), got ${x}`);` 改成 `  if (!(x > 1e6 && x < 999.5e12)) throw new Error(`bytes are 0 or in [1e6, 999.5e12), got ${x}`);`（不收 1 MB）：`1 failed`
45. `  if (i < 2 && Number((x / units[i][0]).toPrecision(3)) >= 1000) i += 1;` 改成 ``（进到 1000 时不换单位）：`1 failed`
46. `  return `${(x / units[i][0]).toPrecision(3)}\u00a0${units[i][1]}`;` 改成 `  return `${(x / units[i][0]).toPrecision(3)} ${units[i][1]}`;`（字节数的单位前是普通空格）：`4 failed`
47. `  if (!(r >= 1e-8 && r <= 1)) throw new Error(`a share is 0 or in [1e-8, 1], got ${r}`);` 改成 `  if (!(r >= 1e-8 && r < 1)) throw new Error(`a share is 0 or in [1e-8, 1], got ${r}`);`（不收 100%）：`5 failed`
48. `  if (!(r >= 1e-8 && r <= 1)) throw new Error(`a share is 0 or in [1e-8, 1], got ${r}`);` 改成 `  if (!(r > 1e-8 && r <= 1)) throw new Error(`a share is 0 or in [1e-8, 1], got ${r}`);`（不收 1e-8）：`1 failed`
49. `  return `${(100 * r).toPrecision(3)}%`;` 改成 `  return `${(100 * r).toFixed(1)}%`;`（百分数取一位小数）：`3 failed`
50. `  if (PP_CONFIGS[ci] === undefined) throw` 改成 `  if (ci > PP_CONFIGS.length) throw`（配置的档收越界的 5）：`1 failed`
51. `  if (PP_RECOMPS[ri] === undefined) throw` 改成 `  if (ri > 3) throw`（重算的档收 3）：`1 failed`
52. `    fit: mem.total <= PP_HBM ? '放得下' : '放不下',` 改成 `    fit: mem.total < PP_HBM / 2 ? '放得下' : '放不下',`（放不放得下按半张卡算）：`2 failed`
53. `    bubble: ppPct(time.bubble),\n    recomp: ppPct(time.recomp),` 改成 `    bubble: ppPct(time.recomp),\n    recomp: ppPct(time.bubble),`（bubble 和重算两个读数对调）：`2 failed`
54. `    tp: ppFmt(comm.tp),\n    dp: ppFmt(comm.dp),` 改成 `    tp: ppFmt(comm.dp),\n    dp: ppFmt(comm.tp),`（张量并行和数据并行两个读数对调）：`2 failed`
55. `    cfg: `${c.t} × ${c.p} × ${c.n}`,` 改成 `    cfg: `${c.t} × ${c.n} × ${c.p}`,`（配置写成 t × N_DP × p）：`2 failed`
56. `  CAP: 160e9,` 改成 `  CAP: 200e9,`（显存轴画到 200 GB）：`4 failed`
57. `    if (w > 0) out.push({ key: k, x, w });` 改成 `    out.push({ key: k, x, w });`（显存条画宽为 0 的段）：`1 failed`
58. `    if (time[k] === 0) continue;` 改成 ``（时间条画是 0 的段）：`2 failed`
59. `  const start = PPX.X0 + PPX.BW + PPX.GAP;` 改成 `  const start = PPX.X0 + PPX.BW;`（小格贴着轴的右端（没有 GAP））：`2 failed`
60. `  return fix(slot.x + (PPX.MINW - PPX.CHIP_W) / 2);` 改成 `  return fix(slot.x);`（色块贴着小格的左边）：`2 failed`
61. `  if (!(Number.isFinite(bytes) && bytes >= 0)) throw` 改成 `  if (!(bytes >= 0)) throw`（显存的坐标收无穷大）：`1 failed`
`src/components/viz/ParallelPlanExplorer.tsx`：

62. `label={`并行配置 t × p × N_DP = ${rd.cfg}（m = ${rd.m}）、${rd.zero}、${rd.re}：每张卡显存 ${rd.total}，` 改成 `label={`并行配置 t × p × N_DP = ${PP_CONFIGS[1].t} × ${PP_CONFIGS[1].p} × ${PP_CONFIGS[1].n}（m = ${rd.m}）、${rd.zero}、${rd.re}：每张卡显存 ${rd.total}，`（读屏说明里的配置停在初值）：`1 failed`
63. `MFU 上限 ${rd.compute}（示意）` 改成 `MFU 上限 ${rd.compute}`（读屏说明少了示意）：`2 failed`
64. `80\u00a0GB 的卡${rd.fit}；` 改成 `80 GB 的卡${rd.fit}；`（读屏说明的 80 GB 是普通空格）：`2 failed`
65. `data-zero={z} data-recomp={r}` 改成 `data-zero={PP_INIT.z} data-recomp={r}`（外框的 data-zero 停在初值）：`2 failed`
66. `data-ndp={c.n} data-m={ppMicroBatches(c)}` 改成 `data-ndp={c.n} data-m={256 / 8}`（外框的 data-m 停在 32）：`2 failed`
67. `data-fit={mem.total <= PP_HBM ? 1 : 0}` 改成 `data-fit={1}`（外框的 data-fit 总是 1）：`2 failed`
68. `            {segs.map((g) => (\n              <rect key="h" className="ppx__hit"` 改成 `            {segs.slice(1).map((g) => (\n              <rect key="h" className="ppx__hit"`（每根条的第一段没有接指针的矩形）：`1 failed`
69. `              <rect key="h" className="ppx__hit" x={g.x} y={y} width={g.w} height={PPX.BAR_H} />` 改成 `              <rect key="h" className="ppx__hit" x={g.x - 1} y={y} width={g.w + 2} height={PPX.BAR_H} />`（接指针的矩形比段宽）：`1 failed`
70. `            {slots.map((g) => (\n              <rect key="s" className="ppx__slot" x={g.x} y={y} width={g.w} height={PPX.BAR_H} />\n            ))}\n` 改成 ``（没有小格接指针）：`1 failed`
71. `          {'每张卡的显存（虚线是 80\u00a0GB）'}` 改成 `          {'每张卡的显存'}`（标题少了虚线的说明）：`1 failed`
72. `  [120e9, '120\u00a0GB'],` 改成 `  [120e9, '120 GB'],`（刻度的单位前是普通空格）：`1 failed`
73. `const NAMES: Record<PpMemKey | PpTimeKey, string> = { param: '参数', grad: '梯度',` 改成 `const NAMES: Record<PpMemKey | PpTimeKey, string> = { param: '梯度', grad: '参数',`（图例里参数和梯度的名字对调）：`1 failed`
74. `recomp: '重算多做的前向', bubble: 'bubble' };` 改成 `recomp: 'bubble', bubble: '重算多做的前向' };`（图例里重算和 bubble 的名字对调）：`1 failed`
75. `compute: 4, recomp: 114, bubble: 212 };` 改成 `compute: 4, recomp: 212, bubble: 114 };`（图例第二行的两对换位置）：`1 failed`
76. `              <g key={k} className={`ppx__pair ppx__pair--${k}`}>` 改成 `              <g key={k} className="ppx__pair">`（图例的一对没有 pair 类（点亮别的项时不变淡））：`1 failed`
77. `<rect className={`ppx__swatch ppx__seg ppx__seg--${k}`}` 改成 `<rect className={`ppx__swatch ppx__seg--${k}`}`（图例的色块没有 seg 类）：`1 failed`
78. `            const y = (PP_MEM_KEYS as readonly string[]).includes(k) ? PPX.LEGEND_Y : PPX.LEGEND_Y2;` 改成 `            const y = PPX.LEGEND_Y;`（图例挤在一行）：`1 failed`
79. `        <p className="ppx__row-read" data-hl="grad">` 改成 `        <p className="ppx__row-read" data-hl="param">`（梯度那一行读数的 key 写成 param）：`2 failed`
80. `        <p className="ppx__row-read" data-hl="pp">` 改成 `        <p className="ppx__row-read">`（流水线那一行读数没有 key）：`2 failed`
81. `          <b data-v="dp">{rd.dp}</b>` 改成 `          <b data-v="dp">{rd.tp}</b>`（数据并行那一行写张量并行的数）：`2 failed`
82. `          {'激活（1F1B 的第一级存 min(m, p) 个 micro-batch，每个 L/p 层）：'}` 改成 `          {'激活（每级 L/p 层）：'}`（激活那一行的说明改了）：`1 failed`
83. `          {'，80\u00a0GB 的卡'}` 改成 `          {'，80 GB 的卡'}`（合计那一行的 80 GB 是普通空格）：`1 failed`
84. `        <text className="ppx__total" x={PPX_TOTAL_X} y={PPX.Y_MEM + 12}>\n          {rd.total}` 改成 `        <text className="ppx__total" x={PPX_TOTAL_X} y={PPX.Y_MEM + 12}>\n          {rd.act}`（合计的位置写激活）：`2 failed`
85. `x1={ppxMemX(PP_HBM)} y1={PPX.Y_MEM - 3} x2={ppxMemX(PP_HBM)}` 改成 `x1={ppxMemX(PP_HBM / 2)} y1={PPX.Y_MEM - 3} x2={ppxMemX(PP_HBM / 2)}`（虚线画在 40 GB）：`1 failed`
86. `{ key: 'c', label: '配置 t × p × N_DP',` 改成 `{ key: 'c', label: '配置',`（配置滑块的名字少了 t × p × N_DP）：`2 failed`
87. `{ key: 'r', label: '重算',` 改成 `{ key: 'r', label: '激活重算',`（重算滑块的名字改了）：`2 failed`
88. `format: (v: number) => PP_ZERO_NAMES[v] },` 改成 `format: (v: number) => String(v) },`（ZeRO 滑块显示数字）：`2 failed`
89. `format: (v: number) => PP_RECOMP_NAMES[PP_RECOMPS[v]] },` 改成 `format: (v: number) => PP_RECOMPS[v] },`（重算滑块显示内部的名字）：`2 failed`
90. `没算通信和掉队，所以计算那一段只是 MFU 的上限。` 改成 `所以计算那一段就是 MFU。`（说明少了没算通信和掉队）：`1 failed`
91. `64 张 80 GB 的卡，全局 batch 256 条序列` 改成 `64 张卡，全局 batch 256 条序列`（说明少了 80 GB）：`1 failed`
`src/styles/viz.css`：

92. `.ppx__seg--optim { fill: var(--viz-latent); fill-opacity: 0.55; }` 改成 `.ppx__seg--optim { fill: var(--viz-latent); }`（优化器状态不透明（和主色的参数太近））：`1 failed`
93. `.ppx__seg--recomp { fill: var(--viz-latent); fill-opacity: 0.55; }` 改成 `.ppx__seg--recomp { fill: var(--warn); fill-opacity: 0.55; }`（重算用 --warn 填）：`1 failed`
94. `.ppx__seg--bubble { fill: var(--viz-muted); fill-opacity: 0.4; }` 改成 `.ppx__seg--bubble { fill: var(--accent); fill-opacity: 0.4; }`（bubble 用主色填（和计算太近））：`1 failed`

lib 的几条是 brief 点名的几种错：ZeRO 的除数（除以 $N_{\text{DP}}$ 还是 $N_{\text{DP}} t p$）、序列并行时激活不除以 $t$、第一级的激活按每级都除以 $p$ 算、bubble 的 $m$ 或 $p - 1$ 错、$m = 256/(N_{\text{DP}} b)$ 错、HFU 的 4/3 用在不重算上、不可行的配置（$t$ 不整除头数、$p$ 不整除层数、$t p N_{\text{DP}} \ne 64$）被接受；还有每个读数的写法、守卫（两侧都钉了值，改了错误信息也要失败）、几何。组件的几条是段、读数行、图例的对调、key 挂错、读屏说明和 `data-*` 不跟着设定变、滑块的名字和取值、不断行的空格、说明里的设定；CSS 的几条是颜色太近。接指针和点亮的 CSS 规则由 Task 4 的 E2E 核对。

- [ ] **Step 8: README**

`README.md`，图的列表里，在 AbsPosExplorer 那一项前面加 ParallelPlanExplorer 一项：

原文：

```yaml
  - `AbsPosExplorer`（absolute-position 的 Explorable，`client:visible`）
```

改成：

```yaml
  - `ParallelPlanExplorer`（parallelism-planning 的 Explorable，`client:visible`）：示意，一个 GPT 式的 70B 模型（Ψ = 7 × 10¹⁰，h = 8192、a = 64、L = 80，不是 Llama 2 70B 的 GQA 和 SwiGLU），序列长度 s = 4096、micro-batch b = 1，64 张 80 GB 的卡，全局 batch 256 条序列，每个流水线一步 m = 256/N_DP 个 micro-batch。两根横条：上面是每张卡的显存，从左往右堆参数（BF16 2 字节）、梯度（2）、优化器状态（12，混合精度 Adam）和激活，0 到 160 GB 画 280 宽（超出的不画，合计写在右边），虚线是 80 GB；模型状态按 `src/lib/zero.ts` 的 `BYTES_PER_PARAM` 和 `isSharded` 算在每张卡那 Ψ/(tp) 个参数上，ZeRO 在 N_DP 张卡之间切，激活按 2205.05198 v1 §4 的账（t 大于 1 时都开序列并行，不重算 sbh(34 + 5as/h)/t，选择性重算 34sbh/t，整层重算每层只存输入 2sbh），1F1B 的第一级存 min(m, p) 个 micro-batch、每个 L/p 层（五种配置都是 80 层的量）；嵌入和输出层的激活、通信缓冲、FSDP 临时拼出的整层参数和显存碎片不画。下面是一步的时间（示意，加起来是 100%）：bubble (p − 1)/(m + p − 1)，重算多做的前向（HFU/MFU 选择性重算 (1 + s/3h)/(1 + s/6h) = 14/13，即 2205.05198 v1 附录 A 式 8 比式 7、去掉词表那一项，整层重算 4/3），剩下的是 MFU 的上限（没算通信和掉队）。三个滑块是「配置 t × p × N_DP」（1 × 1 × 64、8 × 1 × 8、4 × 2 × 8、1 × 8 × 8、8 × 8 × 1，初值 8 × 1 × 8）、「ZeRO」（DDP、ZeRO-1、ZeRO-2、ZeRO-3，初值 ZeRO-1）和「重算」（不重算、选择性重算、整层重算，初值选择性重算）。读数：参数、梯度、优化器状态、激活、每张卡的合计和 80 GB 的卡放不放得下，m 和 bubble、重算多做的前向、MFU 上限，张量并行每张卡每步发的字节（每层每个 micro-batch 4 次 all-reduce 的量 2(t − 1)/t·bsh，整层重算 6 次，序列并行反向多出的 all-gather 不算）、数据并行每张卡每步发的字节（累积 m 个 micro-batch 时 DDP 和 ZeRO-1 2Ψ/(tp)、ZeRO-2 (m + 1)Ψ/(tp)、ZeRO-3 3mΨ/(tp) 个元素，乘 (N_DP − 1)/N_DP），流水线相邻两级之间一个方向每步传的字节（m·bsh/t），都按 BF16、1 GB = 10⁹ 字节。默认 59.5 GB（放得下），t·p = 8 时模型状态是 140 / 48.125 / 32.8125 / 17.5 GB，1 × 1 × 64 时是 1120 / 293.125 / 155.3125 / 17.5 GB，ZeRO-3 时都是 16Ψ/64 = 17.5 GB；1 × 8 × 8 的 bubble 是 7/39 = 17.9%。单元测试把 5 × 4 × 3 种设定的十二个读数逐个钉住（这张表另用 Python 的 Fraction 算过），每个字节数和百分数离四舍五入的中点都在末位的 0.006 以外（最近的是 1 × 1 × 64、ZeRO-1、整层重算的合计 298.49370912 GB）；模型状态在每种设定上都等于 `zeroBytesPerParam` 乘 Ψ/(tp)，`vi.doMock` 换掉 `zero.ts` 时读数跟着变；一层的激活在 GPT-3 175B 的形状、六种 s 和四种 t 上都等于 `src/lib/act-memory.ts` 的 `amLayer`（序列并行在 t 大于 1 时开）。数据和几何在 `src/lib/parallel-plan.ts`（`ppCheckConfig`、`ppMicroBatches`、`ppLayerActAt`、`ppLayerAct`、`ppFirstStageLayers`、`ppState`、`ppMemory`、`ppRatio`、`ppBubble`、`ppTime`、`ppComm`、`ppFmt`、`ppPct`、`ppReadouts`、`ppxMemX`、`ppxTimeX`、`ppxMemSegs`、`ppxTimeSegs`、`ppxSlots`、`ppxChipX`，守卫两侧都有测试），联动 key 是 `param`、`grad`、`optim`、`act`、`compute`、`recomp`、`bubble`（条里的那一段、它的小格和色块、它们接指针的矩形和一行读数）和 `tp`、`dp`、`pp`（只有一行读数）；合计那一行和图例没有 key，图例的那一对在点亮别的项时变淡。每段接指针的矩形正好盖住它自己那一段（描边宽是 0），再加轴右边它的小格（从 292 起，每格 8 宽，显存条四格，时间条每个不是 0 的段一格），窄的段（最窄 3.82 宽）和画不下的段在小格里也指得到；单元测试在每种设定上从画出来的矩形核对：接指针的矩形两两不重叠，每一段都在它自己的一块里，有值的每一项都有一块不窄于 8 的，都在画板里，同一根条里的填色两两 ΔE76 至少 20（两种主题都量，最近的 32.4），点亮时的 `--link-hl` 和每种填色也至少 20。
  - `AbsPosExplorer`（absolute-position 的 Explorable，`client:visible`）
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  156 passed (156)`、`Tests  1607 passed (1607)`（多了 `parallel-plan.test.tsx` 的 16 个）；pytest `1566 passed`（和开始前一样）；`144 page(s) built`（和开始前一样）。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（没有这个 venv 就跳过）
Expected：`1566 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1972 passed`、`12 skipped`（和开始前一样，本任务没有页面）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -c "ppx__" src/styles/viz.css`
Expected：`28`（新加的一节里写了 `ppx__` 的行；开始前是 0）。

- [ ] **Step 10: 图的源文件里的措辞和缩写**

Run: `command grep -n "缩小\|少了*[ 0-9.]*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少\|乘以\|单作者\|省了*[ 0-9.]*倍\|慢了*[ 0-9.]*倍" src/lib/parallel-plan.ts src/components/viz/ParallelPlanExplorer.tsx tests/unit/parallel-plan.test.tsx`
Expected：没有输出。

Run: `python3 -I .superpowers/sdd/15c-logs/scripts/figabbr.py src/components/viz/ParallelPlanExplorer.tsx src/lib/parallel-plan.ts`
Expected：`ParallelPlanExplorer.tsx []` 和 `parallel-plan.ts []`。

Run: `python3 .superpowers/sdd/10c-logs/colons.py src/lib/parallel-plan.ts src/components/viz/ParallelPlanExplorer.tsx tests/unit/parallel-plan.test.tsx`
Expected：没有输出（没有一句话里有两个全角冒号）。

- [ ] **Step 11: 提交**

```bash
git add src/lib/parallel-plan.ts src/components/viz/ParallelPlanExplorer.tsx tests/unit/parallel-plan.test.tsx src/styles/viz.css README.md
git commit -m "feat: ParallelPlanExplorer, parallelism-planning's Explorable (a sketch of a GPT-style 70B model, Ψ = 7 × 10^10 with h = 8192, a = 64 and L = 80, not Llama 2 70B's GQA and SwiGLU, at s = 4096 and b = 1 on 64 GPUs of 80 GB with a global batch of 256 sequences, so m = 256/N_DP): three sliders, the configuration t × p × N_DP (1 × 1 × 64, 8 × 1 × 8, 4 × 2 × 8, 1 × 8 × 8, 8 × 8 × 1), ZeRO (DDP to ZeRO-3) and recompute (none, selective, full), 60 settings; a memory bar per GPU (parameters and gradients in BF16, 12 bytes of optimizer state, the model states read from src/lib/zero.ts's BYTES_PER_PARAM and isSharded on the Ψ/(tp) parameters a GPU holds and sharded over N_DP, the activations by 2205.05198 v1 §4 with sequence parallelism on whenever t > 1, sbh(34 + 5as/h)/t, 34sbh/t or 2sbh, and 1F1B's first stage holding min(m, p) micro-batches of L/p layers, 80 layers for all five; drawn to 160 GB with an 80 GB line and the total on the right) and a time bar (示意: the 1F1B bubble (p − 1)/(m + p − 1), the recompute HFU/MFU of 14/13 from appendix A's eq. 8 over eq. 7 without the vocabulary term and 4/3, the rest an upper bound on MFU with no communication or stragglers); readouts for the four memory terms, the total and whether 80 GB holds it, m, the bubble, the recompute, the MFU bound, TP bytes a GPU a step (4 all-reduces of 2(t − 1)/t·bsh a layer a micro-batch, 6 with full recompute, the SP backward all-gathers not counted), DP bytes (2, m + 1 or 3m times Ψ/(tp) ring-scaled by (N_DP − 1)/N_DP) and PP bytes between two stages one way (m·bsh/t); keys param, grad, optim, act, compute, recomp, bubble (segment, slot chip, hit rects, readout row) and tp, dp, pp (readout rows); every segment hit by a transparent rect of exactly its size and every key with a value by an 8-wide slot right of the axis; data and geometry in src/lib/parallel-plan.ts with guards (ppCheckConfig, ppMicroBatches, ppLayerActAt, ppLayerAct, ppFirstStageLayers, ppState, ppMemory, ppRatio, ppBubble, ppTime, ppComm, ppFmt, ppPct, ppReadouts, ppxMemX, ppxTimeX, ppxMemSegs, ppxTimeSegs, ppxSlots, ppxChipX); a unit test pinning the twelve readouts at all 60 settings against a table computed separately with Fraction (the nearest to a rounding midpoint 298.49370912 GB, 0.0063 of the last digit away), the model states equal to zeroBytesPerParam times Ψ/(tp) at every setting (140 / 48.125 / 32.8125 / 17.5 GB at t·p = 8, 1120 / 293.125 / 155.3125 / 17.5 GB at 1 × 1 × 64), a vi.doMock of zero.ts showing it is read, a layer's activations equal to act-memory.ts's amLayer at GPT-3 175B's shape for six s and four t, 7/39 at p = 8 and m = 32, every guard at both boundaries, every group, hit and slot drawn, the aria-label and data-t, data-p, data-ndp, data-m, data-zero, data-recomp and data-fit at every setting, the legend, ticks and note, and every two fills in a bar and the lit stroke at least 20 ΔE76 apart in both themes (nearest 32.4) (94 mutations killed); the ppx__ CSS section after the previous section (the three sliders' values in a 6.5em column, the usual layout at 600 px and below) and README's figure list (Vitest 156 files / 1607, pytest 1566 on torch 2.12.0 and 2.15.0, 144 pages)"
```

---

### Task 4: parallelism-planning 知识点（Explorable 在 Task 3），分布式模块的第九页；zero-fsdp、activation-recompute、pipeline-parallel 指过来，这三页和 tensor-parallel、context-parallel、collectives-ddp、fp8-training 列为相关

**推荐模型：** standard（解法、测试、页面、spec 照抄；zero-fsdp 三处、它的 spec 一处，activation-recompute 三处、它的 spec 两处，pipeline-parallel 三处、它的 spec 两处，tensor-parallel 两处、context-parallel 两处、collectives-ddp 两处和它们的 spec，batch-size-noise-scale 一处，fp8-training 和它的 spec，README 两处，都按原文替换）

**Files:**
- Create: `solutions/distributed/parallel_plan.py`、`solutions/distributed/test_parallel_plan.py`、`src/content/topics/distributed/parallelism-planning.mdx`、`tests/e2e/parallelism-planning.spec.ts`
- Modify: `src/content/topics/distributed/zero-fsdp.mdx`（`related`、`zero-choose-70b` 的「TP + FSDP」一项末尾、「记号」里 1710.03740 v3 那一句前面）、`tests/e2e/zero-fsdp.spec.ts`（「记号」的公式末尾多六个）、`src/content/topics/distributed/activation-recompute.mdx`（`related`、HFU 和 MFU 那一段末尾、「记号」里字节数那一句前面）、`tests/e2e/activation-recompute.spec.ts`（相关的测试：测试名、`related` 多一页）、`src/content/topics/distributed/pipeline-parallel.mdx`（`related`、讲全局 batch 的那一段末尾、「记号」末尾）、`tests/e2e/pipeline-parallel.spec.ts`（同上）、`src/content/topics/distributed/tensor-parallel.mdx`（`related`、「记号」里 params-flops 的 $d$ 那一句前面）、`tests/e2e/tensor-parallel.spec.ts`（`related` 多一页）、`src/content/topics/distributed/context-parallel.mdx`（`related`、「记号」里 2105.13120 v3 那一句前面）、`tests/e2e/context-parallel.spec.ts`（测试名、`related` 多一页）、`src/content/topics/distributed/collectives-ddp.mdx`（`related`、「记号」里 batch-size-noise-scale 的 $D$ 那一句前面）、`tests/e2e/collectives-ddp.spec.ts`（`related` 多一页）、`src/content/topics/optimization/batch-size-noise-scale.mdx`（「记号」里 $G_{\text{est}}$ 那一句后面）、`src/content/topics/distributed/fp8-training.mdx`（`related`）、`tests/e2e/fp8-training.spec.ts`（`related` 多一页，首页卡片的数移到本页的 spec）、`README.md`（联动 key 清单、解法清单）

**Interfaces:**
- Consumes：Task 3 的 `ParallelPlanExplorer`（默认导出，`client:visible`；滑块名「配置 t × p × N_DP」「ZeRO」「重算」，取值 `1 × 1 × 64`、`8 × 1 × 8`、`4 × 2 × 8`、`1 × 8 × 8`、`8 × 8 × 1`，`DDP`、`ZeRO-1`、`ZeRO-2`、`ZeRO-3` 和 `不重算`、`选择性重算`、`整层重算`，默认 `8 × 1 × 8`、`ZeRO-1`、`选择性重算`；联动 key `param`、`grad`、`optim`、`act`、`compute`、`recomp`、`bubble`、`tp`、`dp`、`pp`；类名、`data-*` 和读数的 `b[data-v]` 见 Task 3 的 Produces）、`src/lib/parallel-plan.ts` 的常数和守卫的错误信息、`tests/unit/parallel-plan.test.tsx` 的 `TABLE`（本任务的 `figure_readouts` 和它在 60 种设定上逐个对上，pytest 读单元测试里的那张表）；按文件路径读的 `solutions/distributed/activation_recompute.py`（`activation_bytes`、`full_recompute_bytes`）、`pipeline_schedules.py`（`closed_form`、`micro_batches`、`p2p_bytes`）、`tensor_parallel.py`（`tp_comm_bytes`）和 `solutions/foundations/params_flops.py`（数 Llama 2 7B 的参数）。
- Produces：
  - `solutions/distributed/parallel_plan.py`（纯 Python，只用标准库的 `math`、`numbers`、`decimal`、`fractions`，可选的解法）：region 里的 `feasible(gpus, t, p, n_dp, a, h, L, batch, b=1)`、`model_state_bytes(psi, t, p, n_dp, zero)`（`param`、`grad`、`optim` 三项，`Fraction`）、`layer_activation_bytes(s, b, h, a, t=1, recompute='none')`、`first_stage_layers(L, p, m, v=1)`、`bubble_share(p, m, v=1)`、`hfu_over_mfu(s, h, recompute)`、`step_shares(p, m, s, h, recompute, v=1)`（`compute`、`recomp`、`bubble`）、`train_flops_per_token(psi, L, s, h)`、`mfu(flops_per_token, tokens_per_second, gpus, peak)`、`comm_bytes(psi, s, b, h, L, t, p, n_dp, m, zero, recompute='none', nbytes=2)`（`tp`、`dp`、`pp`）、`fitting_configs(gpus, psi, s, b, h, a, L, batch, hbm, zero, recompute, gpus_per_node=8)`（`(t, p, n_dp, total)` 的列表）；region 外的 `_num`、`_js`、`_int`、`_check_pos_int`、`_check_pos_ints`、`_check_pos_real`、`_check_zero`、`_check_recompute`、`_check_pmv`、`BYTES`、`RECOMPUTES` 和图的孪生 `FIG_PSI`、`FIG_SHAPE`、`FIG_GPUS`、`FIG_BATCH`、`FIG_HBM`、`FIG_CONFIGS`、`FIG_ZERO_NAMES`、`FIG_RECOMPS`、`FIG_RECOMP_NAMES`、`FIG_INIT`、`figure_check_config`、`figure_micro_batches`、`figure_layer_act_at`、`figure_layer_act`、`figure_first_stage_layers`、`figure_state`、`figure_memory`、`figure_ratio`、`figure_bubble`、`figure_time`、`figure_comm`、`figure_fmt`、`figure_pct`、`figure_readouts`。十个 `# @hl:` 各挂一行：`model_state_bytes` 算三项的三行（`param`、`grad`、`optim`）、`layer_activation_bytes` 的 return（`act`）、`bubble_share` 的 return（`bubble`）、`hfu_over_mfu` 里选择性重算的一行（`recomp`）、`step_shares` 算 MFU 上限的一行（`compute`）和 `comm_bytes` 算三种通信的三行（`tp`、`dp`、`pp`）。一处 `# ⚠️`、一处 `# 💡`。
  - 页面 `distributed/parallelism-planning`：标题「并行策略怎么定：显存估算、MFU 与 3D / 4D 并行的组合」，`order: 9`，6 道题 `parplan-memory-calc`（计算）、`parplan-mfu-calc`（计算）、`parplan-batch-bubble`（概念）、`parplan-mfu-loss`（概念）、`parplan-compare`（对比）、`parplan-order`（开放），没有手撕题，有「手撕」一节（可选的解法，像 optimizer-memory）；`related: [zero-fsdp, tensor-parallel, pipeline-parallel, context-parallel, collectives-ddp, activation-recompute, fp8-training]`；`papers` 12 篇（2104.04473、2201.12023、2204.02311、2205.05198、2402.15627、2407.21783、2410.06511、2412.19437、2504.14960 和只在追问里的 2609.14306、2611.08660、doi `10.1145/3839112`）；速览 16Ψ/(tp)、(p − 1)/(m + p − 1)、38%–43%。
  - zero-fsdp、activation-recompute、pipeline-parallel 各接一句指向本页；这三页和 tensor-parallel、context-parallel、collectives-ddp、fp8-training 的 `related` 加上本页；zero-fsdp、activation-recompute、pipeline-parallel、tensor-parallel、context-parallel、collectives-ddp 和 batch-size-noise-scale 的「记号」各多半句说本页的字母（本页的「记号」点名了这七页，两边都说）；README 的联动 key 清单在 Task 2 的 fp8-training 一段后面多了本页的一段，解法清单多了 `distributed/parallel_plan.py` 一条。模块页列出九页，本页的卡片是「6 道面试题 · 含手撕」，首页卡片是「分布式训练 / Infra 9 个知识点 · 50 题」，它的数从 fp8-training 的 spec 移到本页的 spec。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/distributed/test_parallel_plan.py`：

```python
"""parallel_plan.py 的测试：可行的配置（t 整除头数和 4h、p 整除层数、N_DP·b 整除全局 batch、t·p·N_DP 是卡数，每一条单独不满足时都不可行），
每张卡的模型状态和 zero-fsdp 那一页的 112 / 38.5 / 26.25 / 14 GB（7B、8 张卡）、1120 GB、≈155 GB 和 17.5 GB（70B、64 张卡）一样（也在那一页的正文里找），
t·p = 8 时是 140 / 48.125 / 32.8125 / 17.5 GB；一层的激活和 activation_recompute.py 的 activation_bytes、full_recompute_bytes 一样（按文件路径读，三种形状、
s 取 1024 到 8192、t 取 1、2、4、8、b 取 1 和 2），GPT-3 175B 的 2.87 GB、359 MB、107 MB、50.3 MB；第一级存的层数和 pipeline_schedules.py 的 closed_form 一样
（1F1B 的 p 取 1 到 8、m 取 1 到 24，交错的 v 取 2 到 4、m 是 p 的倍数），2205.05198 表 3 的 GPT-3 是 124 层；bubble 和 closed_form、micro_batches 一样，
7/39、7/23、7/15，卡数不变时 (N − N_DP)·b/B；HFU/MFU 的 14/13、4/3，2104.04473 v5 表 1 那一行的 0.750 和 39.2%，PaLM 的 1.25；
MFU 的 47.6%、44.2%、63.4%、51.2%，params_flops.py 数出的 Llama 2 7B 和 184,320 个 GPU 小时给出 39.1%（也在 params-flops 那一页的正文里找）；
通信和 tensor_parallel.py 的 tp_comm_bytes、pipeline_schedules.py 的 p2p_bytes 一样，数据并行是 zero-fsdp 那一页的 2Ψ、(A + 1)Ψ、3AΨ（A 是累积的 micro-batch 数，本页的 m）乘 (N − 1)/N，
ZeRO-3 每个 micro-batch 420 GB；放得下的配置；页面上计算题、对比题和「图示」一节的数（由图的孪生和本文件的函数算出，再在页面的源文件里找）；守卫的两侧；
图的孪生和 src/lib/parallel-plan.ts、tests/unit/parallel-plan.test.tsx 的读数在 60 种设定上逐个对上（读单元测试里的那张表和 lib 的常数来比），
每个读数离四舍五入的中点都在末位的 0.006 以外（按 Fraction 精确算），守卫和错误信息一样（每一句也在 lib 里找）。
纯 Python，不建进程组，不用网络；别的解法按文件路径读，不改 sys.path。"""
import importlib.util
import pathlib
import re
from fractions import Fraction

import pytest

from parallel_plan import (
    BYTES,
    FIG_BATCH,
    FIG_CONFIGS,
    FIG_GPUS,
    FIG_HBM,
    FIG_INIT,
    FIG_PSI,
    FIG_RECOMP_NAMES,
    FIG_RECOMPS,
    FIG_SHAPE,
    FIG_ZERO_NAMES,
    RECOMPUTES,
    SHARDED_FROM,
    _js,
    bubble_share,
    comm_bytes,
    feasible,
    figure_bubble,
    figure_check_config,
    figure_comm,
    figure_first_stage_layers,
    figure_fmt,
    figure_layer_act_at,
    figure_memory,
    figure_micro_batches,
    figure_pct,
    figure_ratio,
    figure_readouts,
    figure_state,
    figure_time,
    first_stage_layers,
    fitting_configs,
    hfu_over_mfu,
    layer_activation_bytes,
    mfu,
    model_state_bytes,
    step_shares,
    train_flops_per_token,
)

ROOT = pathlib.Path(__file__).resolve().parents[2]
GB = 10**9
PSI70 = 7 * 10**10
# 本页的 70B（示意的 GPT 式形状）：h = 8192、a = 64、L = 80，s = 4096、b = 1，64 张 80 GB 的卡，全局 batch 256 条序列
SHAPE = dict(s=4096, b=1, h=8192, a=64)
BAD_INTS = (0, -1, 1.5, float('nan'), float('inf'), True, '2')


def _load(rel, name):
    """按文件路径读别的解法（私有的模块名，不改 sys.path）"""
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


AR = _load('solutions/distributed/activation_recompute.py', '_activation_recompute_for_plan_test')
PS = _load('solutions/distributed/pipeline_schedules.py', '_pipeline_schedules_for_plan_test')
TP = _load('solutions/distributed/tensor_parallel.py', '_tensor_parallel_for_plan_test')
PF = _load('solutions/transformer/params_flops.py', '_params_flops_for_plan_test')


def page(rel):
    return (ROOT / 'src/content/topics' / rel).read_text(encoding='utf-8')


def test_feasible_checks_each_condition_on_its_own():
    # 图的五种配置都可行
    for t, p, n in FIG_CONFIGS:
        assert feasible(64, t, p, n, 64, 8192, 80, 256)
    # t 不整除头数（t = 3 也不整除 4h，t = 8、a = 12 只是不整除头数）；t 整除头数但不整除 4h（头比 4h 多的假想形状）；
    # p 不整除层数；N_DP·b 不整除全局 batch；t·p·N_DP 不是卡数
    assert not feasible(48, 3, 1, 16, 64, 8192, 80, 256) and not feasible(64, 8, 1, 8, 12, 8192, 80, 256)
    assert feasible(16, 16, 1, 1, 16, 4, 80, 256) and not feasible(16, 16, 1, 1, 16, 2, 80, 256)
    assert not feasible(48, 1, 3, 16, 64, 8192, 80, 256) and not feasible(48, 1, 5, 16, 64, 8192, 80, 256)
    assert feasible(40, 1, 5, 8, 64, 8192, 80, 256)
    assert not feasible(48, 1, 1, 48, 64, 8192, 80, 256)
    assert not feasible(64, 8, 1, 8, 64, 8192, 80, 256, b=3)
    assert feasible(64, 8, 1, 8, 64, 8192, 80, 256, b=2)
    assert not feasible(128, 8, 1, 8, 64, 8192, 80, 256) and not feasible(32, 8, 1, 8, 64, 8192, 80, 256)
    names = ('the number of GPUs', 'the tensor-parallel degree t', 'the number of stages p', 'the data-parallel degree N_DP', 'the number of heads a',
             'the hidden size h', 'the number of layers L', 'the global batch', 'the micro-batch size b')
    good = [64, 8, 1, 8, 64, 8192, 80, 256, 1]
    order = (0, 1, 2, 3, 4, 5, 6, 7, 8)
    for i, name in zip(order, names):
        for bad in BAD_INTS:
            args = list(good)
            args[i] = bad
            with pytest.raises(ValueError, match=f'^{re.escape(name)} must be a positive integer, got {re.escape(_js(bad))}$'):
                feasible(*args)


def test_model_states_match_zero_fsdp():
    zf = page('distributed/zero-fsdp.mdx')
    # 7B、8 张卡的数据并行（t = p = 1）：zero-fsdp 那一页的 112 / 38.5 / 26.25 / 14 GB
    seven = [sum(model_state_bytes(7 * 10**9, 1, 1, 8, z).values()) / GB for z in range(4)]
    assert seven == [112, Fraction(77, 2), Fraction(105, 4), 14]
    for s in (
        'DDP：$16\\Psi = 112$ GB',
        'ZeRO-1：$4\\Psi + 12\\Psi/N = 28 + 10.5 = 38.5$ GB',
        'ZeRO-2：$2\\Psi + 14\\Psi/N = 14 + 12.25 = 26.25$ GB',
        'ZeRO-3：$16\\Psi/N = 14$ GB',
    ):
        assert s in zf, s
    # 70B、64 张卡（zero-choose-70b）：1120 GB、ZeRO-2 ≈ 155 GB、ZeRO-3 17.5 GB；ZeRO-1 是 293.125 GB（那一页没算）
    seventy = [sum(model_state_bytes(PSI70, 1, 1, 64, z).values()) / GB for z in range(4)]
    assert seventy == [1120, Fraction(2345, 8), Fraction(2485, 16), Fraction(35, 2)]
    assert round(float(seventy[2])) == 155
    for s in ('$16\\Psi = 1120$ GB', '$2\\Psi + 14\\Psi/64 = 140 + 15.3 \\approx 155$ GB', '$16\\Psi/64 = 17.5$ GB', '每卡模型状态约 $16\\Psi/64$'):
        assert s in zf, s
    # t·p = 8 的两种配置（8 × 1 × 8、4 × 2 × 8）一样：140 / 48.125 / 32.8125 / 17.5 GB；三项分开看
    for t, p in ((8, 1), (4, 2)):
        assert [sum(model_state_bytes(PSI70, t, p, 8, z).values()) / GB for z in range(4)] == [140, Fraction(385, 8), Fraction(525, 16), Fraction(35, 2)]
        st = [model_state_bytes(PSI70, t, p, 8, z) for z in range(4)]
        assert [(x['param'] / GB, x['grad'] / GB, x['optim'] / GB) for x in st] == [
            (Fraction(35, 2), Fraction(35, 2), 105),
            (Fraction(35, 2), Fraction(35, 2), Fraction(105, 8)),
            (Fraction(35, 2), Fraction(35, 16), Fraction(105, 8)),
            (Fraction(35, 16), Fraction(35, 16), Fraction(105, 8)),
        ]
    # ZeRO-3 时 t·p·N_DP = 64 张卡总是 16Ψ/64，不管怎样分
    for t, p, n in FIG_CONFIGS:
        assert sum(model_state_bytes(PSI70, t, p, n, 3).values()) == Fraction(16 * PSI70, 64)
    # 和 src/lib/zero.ts 的 BYTES_PER_PARAM、isSharded 一样
    zt = (ROOT / 'src/lib/zero.ts').read_text(encoding='utf-8')
    assert 'export const BYTES_PER_PARAM: Readonly<Record<ZeroState, number>> = { param: 2, grad: 2, optim: 12 };' in zt
    assert BYTES == {'param': 2, 'grad': 2, 'optim': 12} and SHARDED_FROM == {'optim': 1, 'grad': 2, 'param': 3}
    for bad in (-1, 4, 0.5, float('nan'), '1', None):
        with pytest.raises(ValueError, match=f'^the ZeRO stage is 0, 1, 2 or 3, got {re.escape(_js(bad))}$'):
            model_state_bytes(PSI70, 8, 1, 8, bad)
    for bad in BAD_INTS:
        with pytest.raises(ValueError, match=f'^the number of parameters must be a positive integer, got {re.escape(_js(bad))}$'):
            model_state_bytes(bad, 8, 1, 8, 1)
        with pytest.raises(ValueError, match=f'^the data-parallel degree N_DP must be a positive integer, got {re.escape(_js(bad))}$'):
            model_state_bytes(PSI70, 8, 1, bad, 1)


def test_layer_activations_match_activation_recompute():
    for h, a in ((12288, 96), (8192, 64), (64, 4)):
        for s in (1024, 2048, 4096, 8192):
            for t in (1, 2, 4, 8):
                for b in (1, 2):
                    none = AR.activation_bytes(s, b, h, a, t, sp=t > 1)
                    sel = AR.activation_bytes(s, b, h, a, t, sp=t > 1, selective=True)
                    assert layer_activation_bytes(s, b, h, a, t) == Fraction(sum(none.values()))
                    assert layer_activation_bytes(s, b, h, a, t, 'sel') == Fraction(sum(sel.values()))
                    assert layer_activation_bytes(s, b, h, a, t, 'full') == AR.full_recompute_bytes(s, b, h)
                    # t = 1 时开不开序列并行一样
                    if t == 1:
                        assert sum(AR.activation_bytes(s, b, h, a, 1, sp=True).values()) == sum(none.values())
    # GPT-3 175B（activation-recompute 那一页）：什么都不开 2.87 GB，t = 8 加序列并行 359 MB，再加选择性重算 107 MB，整层重算 50.3 MB
    sbh = 2048 * 12288
    assert layer_activation_bytes(2048, 1, 12288, 96) == 114 * sbh and round(114 * sbh / GB, 2) == 2.87
    assert layer_activation_bytes(2048, 1, 12288, 96, 8) == Fraction(57, 4) * sbh and round(57 * sbh / 4 / 10**6) == 359
    assert layer_activation_bytes(2048, 1, 12288, 96, 8, 'sel') == Fraction(17, 4) * sbh and round(17 * sbh / 4 / 10**6) == 107
    assert round(layer_activation_bytes(2048, 1, 12288, 96, 8, 'full') / 10**5) == 503
    # 本页的 70B：一层 sbh = 2²⁵，不重算 194sbh/t，选择性重算 34sbh/t，整层重算 2sbh；80 层
    sbh = 2**25
    assert layer_activation_bytes(**SHAPE, t=8) == Fraction(194 * sbh, 8) == 813_694_976
    assert [round(80 * layer_activation_bytes(**SHAPE, t=t, recompute=r) / 10**8) / 10 for t, r in ((8, 'none'), (4, 'none'), (1, 'none'), (8, 'sel'), (4, 'sel'), (1, 'sel'), (8, 'full'))] == [
        65.1, 130.2, 520.8, 11.4, 22.8, 91.3, 5.4]
    for bad in ('all', '', 'Sel', None, 1):
        with pytest.raises(ValueError, match=f'^the recompute mode is none, sel or full, got {re.escape(_js(bad))}$'):
            layer_activation_bytes(4096, 1, 8192, 64, 8, bad)
    for i, name in enumerate(('the sequence length s', 'the micro-batch size b', 'the hidden size h', 'the number of heads a', 'the tensor-parallel degree t')):
        for bad in BAD_INTS:
            args = [4096, 1, 8192, 64, 8]
            args[i] = bad
            with pytest.raises(ValueError, match=f'^{re.escape(name)} must be a positive integer, got {re.escape(_js(bad))}$'):
                layer_activation_bytes(*args)


def test_first_stage_layers_match_the_simulated_peak():
    # 1F1B：第一级最多存 min(m, p) 个 micro-batch（pipeline_schedules.py 的闭式，由模拟核对过），每个 L/p 层
    for p in range(1, 9):
        L = 840
        for m in range(1, 25):
            assert first_stage_layers(L, p, m) == PS.closed_form('1f1b', p, m)['peak'][0] * Fraction(L, p)
            assert first_stage_layers(L, p, m) == (L if m >= p else Fraction(L * m, p))
    # 交错：每个 chunk L/(pv) 层，m ≥ 2p 时是 L(1 + (p − 1)/(pv))
    for p in range(1, 9):
        for v in (2, 3, 4):
            L = 840 * v
            for m in range(p, 6 * p + 1, p):
                assert first_stage_layers(L, p, m, v) == PS.closed_form('inter', p, m, v)['peak'][0] * Fraction(L, p)
                if m >= 2 * p:
                    assert first_stage_layers(L, p, m, v) == L * (1 + Fraction(p - 1, p * v))
    # 2205.05198 v1 表 3 的 GPT-3：p = 8、3 个 chunk、96 层，第一级是 124 层的量（activation-recompute、pipeline-parallel 两页都写了）
    assert first_stage_layers(96, 8, 16, 3) == 124
    # 图的五种配置都是 m ≥ p，第一级都是 80 层的量
    for t, p, n in FIG_CONFIGS:
        assert first_stage_layers(80, p, 256 // n) == 80
    with pytest.raises(ValueError, match='^the interleaved schedule needs m to be a multiple of p, got m = 12, p = 8$'):
        first_stage_layers(96, 8, 12, 3)
    with pytest.raises(ValueError, match=r'^p·v must divide the layers, got L = 80, p·v = 24$'):
        first_stage_layers(80, 8, 16, 3)
    with pytest.raises(ValueError, match=r'^p·v must divide the layers, got L = 80, p·v = 3$'):
        first_stage_layers(80, 3, 6)
    assert first_stage_layers(96, 8, 8, 3) == 96 and first_stage_layers(80, 5, 7) == 80
    for i, name in enumerate(('the number of layers L', 'the number of stages p', 'the number of micro-batches m', 'the number of chunks v')):
        for bad in BAD_INTS:
            args = [96, 8, 16, 3]
            args[i] = bad
            with pytest.raises(ValueError, match=f'^{re.escape(name)} must be a positive integer, got {re.escape(_js(bad))}$'):
                first_stage_layers(*args)


def test_bubble_and_micro_batches():
    for p in range(1, 9):
        for m in range(1, 41):
            assert bubble_share(p, m) == PS.closed_form('1f1b', p, m)['share'] == PS.closed_form('gpipe', p, m)['share']
            assert bubble_share(p, m) == Fraction(p - 1, m + p - 1)
        for v in (1, 2, 3, 4):
            for m in range(p, 8 * p + 1, p):
                assert bubble_share(p, m, v) == PS.closed_form('inter', p, m, v)['share']
    # 全局 batch 256、b = 1、p = 8：N_DP = 8、16、32 时 m = 32、16、8，bubble 占一步的 7/39、7/23、7/15
    got = [(PS.micro_batches(256, n, 1), bubble_share(8, PS.micro_batches(256, n, 1))) for n in (8, 16, 32)]
    assert got == [(32, Fraction(7, 39)), (16, Fraction(7, 23)), (8, Fraction(7, 15))]
    assert [round(float(100 * x), 1) for _, x in got] == [17.9, 30.4, 46.7]
    # 卡数 N = 64 不变、t = 1（2104.04473 v5 §3.3.1）：p = N/N_DP，bubble 是理想时间的 (p − 1)/m = (N − N_DP)·b/B，N_DP 越大越小
    for n_dp, ideal, step in ((8, Fraction(7, 32), Fraction(7, 39)), (16, Fraction(3, 16), Fraction(3, 19)), (32, Fraction(1, 8), Fraction(1, 9))):
        p, m = 64 // n_dp, PS.micro_batches(256, n_dp, 1)
        assert Fraction(p - 1, m) == Fraction(64 - n_dp, 256) == ideal
        assert bubble_share(p, m) == step
    assert [round(float(100 * x), 1) for x in (Fraction(7, 32), Fraction(3, 16), Fraction(1, 8), Fraction(3, 19), Fraction(1, 9))] == [21.9, 18.8, 12.5, 15.8, 11.1]
    with pytest.raises(ValueError, match='^the interleaved schedule needs m to be a multiple of p, got m = 6, p = 4$'):
        bubble_share(4, 6, 2)
    for i, name in enumerate(('the number of stages p', 'the number of micro-batches m', 'the number of chunks v')):
        for bad in BAD_INTS:
            args = [4, 8, 2]
            args[i] = bad
            with pytest.raises(ValueError, match=f'^{re.escape(name)} must be a positive integer, got {re.escape(_js(bad))}$'):
                bubble_share(*args)


def test_hfu_over_mfu_and_the_published_utilisations():
    assert hfu_over_mfu(4096, 8192, 'none') == 1
    assert hfu_over_mfu(4096, 8192, 'sel') == Fraction(14, 13)
    assert hfu_over_mfu(4096, 8192, 'full') == Fraction(4, 3)
    assert hfu_over_mfu(2048, 12288, 'sel') == Fraction(38, 37)
    # 2104.04473 v5 表 1 的 1T 那一行（h = 25600、L = 128、s = 2048、词表 51,200）：式 3（含重算的那遍前向）对 2205.05198 v1 附录 A 式 7 的模型 FLOPs
    h, L, s, V = 25600, 128, 2048, 51200
    model = 72 * (1 + Fraction(s, 6 * h) + Fraction(V, 12 * h * L))
    hardware = 96 * (1 + Fraction(s, 6 * h) + Fraction(V, 16 * h * L))
    ratio = model / hardware
    assert round(float(ratio), 6) == 0.750241 and round(float(ratio), 3) == 0.750
    assert round(float(Fraction(163, 312) * ratio * 100), 1) == 39.2 and round(163 / 312 * 100, 1) == 52.2
    # PaLM（2204.02311 v5）：MFU 46.2%、HFU 57.8%，之比 1.25；反向重算 75% 的非 attention 前向 FLOPs 时是 (6 + 0.75 × 2)/6
    assert round(57.8 / 46.2, 2) == 1.25 == (6 + Fraction(3, 4) * 2) / 6
    for bad in ('all', 'Full', None):
        with pytest.raises(ValueError, match=f'^the recompute mode is none, sel or full, got {re.escape(_js(bad))}$'):
            hfu_over_mfu(4096, 8192, bad)
    for bad in BAD_INTS:
        with pytest.raises(ValueError, match=f'^the sequence length s must be a positive integer, got {re.escape(_js(bad))}$'):
            hfu_over_mfu(bad, 8192, 'sel')
        with pytest.raises(ValueError, match=f'^the hidden size h must be a positive integer, got {re.escape(_js(bad))}$'):
            hfu_over_mfu(4096, bad, 'sel')
    # 一步的时间（示意）：8 × 1 × 8 时没有 bubble，选择性重算 1/14，MFU 的上限 13/14；1 × 8 × 8 时 7/39 的 bubble
    assert step_shares(1, 32, 4096, 8192, 'sel') == {'compute': Fraction(13, 14), 'recomp': Fraction(1, 14), 'bubble': 0}
    assert step_shares(8, 32, 4096, 8192, 'sel') == {'compute': Fraction(32, 39) * Fraction(13, 14), 'recomp': Fraction(32, 39) / 14, 'bubble': Fraction(7, 39)}
    assert step_shares(8, 32, 4096, 8192, 'full')['compute'] == Fraction(32, 39) * Fraction(3, 4)
    assert step_shares(8, 32, 4096, 8192, 'none') == {'compute': Fraction(32, 39), 'recomp': 0, 'bubble': Fraction(7, 39)}
    assert step_shares(8, 32, 4096, 8192, 'none', 2)['bubble'] == Fraction(7, 71)


def test_mfu_from_throughput():
    # 本页的计算题（示意的吞吐）：70B、s = 4096，64 张 A100 每秒 21,000 个 token
    flops = train_flops_per_token(PSI70, 80, 4096, 8192)
    assert flops == 452_212_254_720 == 6 * PSI70 + 12 * 80 * 4096 * 8192
    assert round(float(Fraction(12 * 80 * 4096 * 8192, 6 * PSI70)) * 100, 2) == 7.67
    m = mfu(flops, 21000, 64, 312e12)
    assert [round(float(x) * 100, 1) for x in (m, mfu(6 * PSI70, 21000, 64, 312e12), m * hfu_over_mfu(4096, 8192, 'full'), m * hfu_over_mfu(4096, 8192, 'sel'))] == [47.6, 44.2, 63.4, 51.2]
    assert m == Fraction(452_212_254_720 * 21000, 64 * 312 * 10**12)
    # params-flops 那一页：Llama 2 7B 按 6ND 和 184,320 个 A100 GPU 小时是 39.1%；参数个数用 params_flops.py 数（按文件路径读）
    llama2 = {'d': 4096, 'layers': 32, 'vocab': 32000, 'heads': 32, 'kv_heads': 32, 'head_dim': 128, 'd_ff': 11008, 'gated': True, 'norm': 'rms', 'tied': False}
    n = PF.count_params(llama2)
    assert n == 6_738_415_616
    llama_mfu = mfu(6 * n, Fraction(2 * 10**12, 184320 * 3600), 1, 312 * 10**12)
    assert round(float(llama_mfu) * 100, 1) == 39.1
    pf = page('transformer/params-flops.mdx')
    for s in ('$N = 6{,}738{,}415{,}616$', '$$\\text{MFU} = \\frac{1.22\\times10^{14}}{312\\times10^{12}} = 39.1\\%$$', '184,320'):
        assert s in pf, s
    for bad in (0, -1, float('nan'), float('inf'), True, '1'):
        for i, name in ((0, 'the FLOPs per token'), (1, 'the tokens per second'), (3, 'the peak FLOPs per second')):
            args = [flops, 21000, 64, 312e12]
            args[i] = bad
            with pytest.raises(ValueError, match=f'^{name} must be a positive finite number, got {re.escape(_js(bad))}$'):
                mfu(*args)
    for bad in BAD_INTS:
        with pytest.raises(ValueError, match=f'^the number of GPUs must be a positive integer, got {re.escape(_js(bad))}$'):
            mfu(flops, 21000, bad, 312e12)
        with pytest.raises(ValueError, match=f'^the number of layers L must be a positive integer, got {re.escape(_js(bad))}$'):
            train_flops_per_token(PSI70, bad, 4096, 8192)


def test_comm_matches_tensor_parallel_pipeline_and_zero_fsdp():
    for t, p, n in FIG_CONFIGS + ((2, 4, 8), (4, 4, 4)):
        m = PS.micro_batches(256, n, 1)
        for zero in range(4):
            for r in RECOMPUTES:
                c = comm_bytes(PSI70, 4096, 1, 8192, 80, t, p, n, m, zero, r)
                # 张量并行：tensor_parallel.py 的 tp_comm_bytes 是每个 micro-batch 的，乘 m；整层重算 6 次 all-reduce
                assert c['tp'] == m * Fraction(TP.tp_comm_bytes(1, 4096, 8192, t, 80 // p, recompute=r == 'full')['total'])
                # 流水线：pipeline_schedules.py 的 p2p_bytes 是一个 micro-batch 一个方向的
                assert c['pp'] == (m * PS.p2p_bytes(1, 4096, 8192, t) if p > 1 else 0)
                # 数据并行：zero-fsdp 那一页的 2Ψ、(A + 1)Ψ、3AΨ（A 是累积的 micro-batch 数，这里是 m），在 Ψ/(tp) 上，乘 (N − 1)/N 和 2 字节
                times = {0: 2, 1: 2, 2: m + 1, 3: 3 * m}[zero]
                assert c['dp'] == times * Fraction(PSI70, t * p) * Fraction(n - 1, n) * 2
    zf = page('distributed/zero-fsdp.mdx')
    assert 'DDP / ZeRO-1 仍为 $2\\Psi$，ZeRO-2 约 $(A+1)\\Psi$，ZeRO-3 约 $3A\\Psi$' in zf
    # zero-choose-70b：ZeRO-3 每个 micro-batch 每卡发约 420 GB（3Ψ × 2 字节，不计 (N − 1)/N）
    c = comm_bytes(PSI70, 4096, 1, 8192, 80, 1, 1, 64, 4, 3)
    assert c['dp'] * Fraction(64, 63) / 4 == 420 * GB and '每个 micro-batch 每卡要发出约 420 GB' in zf
    # 8 × 1 × 8 的张量并行：每层每个 micro-batch 4 次，每次 2 × 7/8 × bsh 个元素（2104.04473 v5 §3.2 的 8bsh(t − 1)/t），32 个 micro-batch、80 层
    assert comm_bytes(PSI70, 4096, 1, 8192, 80, 8, 1, 8, 32, 1, 'sel')['tp'] == 32 * 80 * 8 * 2**25 * Fraction(7, 8) * 2
    # 页面上对比题的数
    got = {cfg: comm_bytes(PSI70, 4096, 1, 8192, 80, *cfg, 32, 1, 'sel') for cfg in ((8, 1, 8), (4, 2, 8), (1, 8, 8))}
    assert [round(float(got[c]['tp']) / 10**9) for c in got] == [1203, 515, 0]
    assert {round(float(got[c]['dp']) / 10**8) for c in got} == {306}
    assert [round(float(got[c]['pp']) / 10**6) for c in got] == [0, 537, 2147]
    assert got[(4, 2, 8)]['tp'] == got[(8, 1, 8)]['tp'] * Fraction(3, 7)
    for bad in BAD_INTS:
        with pytest.raises(ValueError, match=f'^the number of micro-batches m must be a positive integer, got {re.escape(_js(bad))}$'):
            comm_bytes(PSI70, 4096, 1, 8192, 80, 8, 1, 8, bad, 1)
        with pytest.raises(ValueError, match=f'^the bytes per element must be a positive integer, got {re.escape(_js(bad))}$'):
            comm_bytes(PSI70, 4096, 1, 8192, 80, 8, 1, 8, 32, 1, 'sel', bad)
    with pytest.raises(ValueError, match='^the ZeRO stage is 0, 1, 2 or 3, got 4$'):
        comm_bytes(PSI70, 4096, 1, 8192, 80, 8, 1, 8, 32, 4)
    with pytest.raises(ValueError, match='^the recompute mode is none, sel or full, got off$'):
        comm_bytes(PSI70, 4096, 1, 8192, 80, 8, 1, 8, 32, 1, 'off')
    assert comm_bytes(PSI70, 4096, 1, 8192, 80, 8, 1, 8, 32, 1, nbytes=4)['dp'] == 2 * comm_bytes(PSI70, 4096, 1, 8192, 80, 8, 1, 8, 32, 1)['dp']


def test_fitting_configs_and_the_memory_calc_answer():
    fits = lambda z, r: [(t, p, n) for t, p, n, _ in fitting_configs(64, PSI70, 4096, 1, 8192, 64, 80, 256, 80 * GB, z, r)]
    assert fits(1, 'sel') == [(2, 8, 4), (2, 16, 2), (4, 2, 8), (4, 4, 4), (4, 8, 2), (4, 16, 1), (8, 1, 8), (8, 2, 4), (8, 4, 2), (8, 8, 1)]
    assert fits(3, 'sel') == [(2, 1, 32), (2, 2, 16), (2, 4, 8), (2, 8, 4), (2, 16, 2), (4, 1, 16), (4, 2, 8), (4, 4, 4), (4, 8, 2), (4, 16, 1), (8, 1, 8), (8, 2, 4), (8, 4, 2), (8, 8, 1)]
    assert fits(3, 'full')[:3] == [(1, 1, 64), (1, 2, 32), (1, 4, 16)]
    assert fits(0, 'none') == [] and (8, 1, 8) not in fits(3, 'none')
    # gpus_per_node 限制 t：一个节点 4 张卡时没有 t = 8
    assert all(t <= 4 for t, _, _, _ in fitting_configs(64, PSI70, 4096, 1, 8192, 64, 80, 256, 80 * GB, 1, 'sel', gpus_per_node=4))
    # p 一直试到层数：8 层、8 张卡的小模型每一级一层的 1 × 8 × 1 也在里面
    small = [(t, p, n) for t, p, n, _ in fitting_configs(8, 8 * 10**6, 128, 1, 64, 8, 8, 8, 80 * GB, 1, 'none')]
    assert small == [(1, 1, 8), (1, 2, 4), (1, 4, 2), (1, 8, 1), (2, 1, 4), (2, 2, 2), (2, 4, 1), (4, 1, 2), (4, 2, 1), (8, 1, 1)]
    total = {(t, p, n): x for t, p, n, x in fitting_configs(64, PSI70, 4096, 1, 8192, 64, 80, 256, 80 * GB, 1, 'sel')}
    assert round(float(total[(8, 1, 8)]) / 10**8) / 10 == 59.5 and round(float(total[(4, 2, 8)]) / 10**8) / 10 == 70.9
    # 计算题：两种配置在 DDP 到 ZeRO-3、三种重算下每张卡的合计（GB）
    def per_gpu(t, p, n, z, r):
        m = 256 // n
        return sum(model_state_bytes(PSI70, t, p, n, z).values()) + first_stage_layers(80, p, m) * layer_activation_bytes(**SHAPE, t=t, recompute=r)
    table = {(t, p): [[round(float(per_gpu(t, p, 8, z, r)) / 10**8) / 10 for r in RECOMPUTES] for z in range(4)] for t, p in ((8, 1), (4, 2))}
    assert table[(8, 1)] == [[205.1, 151.4, 145.4], [113.2, 59.5, 53.5], [97.9, 44.2, 38.2], [82.6, 28.9, 22.9]]
    assert table[(4, 2)] == [[270.2, 162.8, 145.4], [178.3, 70.9, 53.5], [163.0, 55.6, 38.2], [147.7, 40.3, 22.9]]
    with pytest.raises(ValueError, match='^the memory per GPU must be a positive finite number, got 0$'):
        fitting_configs(64, PSI70, 4096, 1, 8192, 64, 80, 256, 0, 1, 'sel')
    with pytest.raises(ValueError, match='^the GPUs per node must be a positive integer, got 0$'):
        fitting_configs(64, PSI70, 4096, 1, 8192, 64, 80, 256, 80 * GB, 1, 'sel', gpus_per_node=0)


# 和 tests/unit/parallel-plan.test.tsx 的 TABLE 一样：每种配置一行，每一项是「ZeRO 的级、重算的档」后面参数/梯度/优化器状态/激活/合计/放不放得下/bubble/重算/计算/张量并行/数据并行/流水线
KEYS = ('param', 'grad', 'optim', 'act', 'total', 'fit', 'bubble', 'recomp', 'compute', 'tp', 'dp', 'pp')


def _line(ci):
    items = []
    for z in range(4):
        for ri in range(3):
            r = figure_readouts(ci, z, ri)
            items.append(f'{z}{ri}:' + '/'.join(r[k] for k in KEYS).replace('\u00a0', ' '))
    return ' '.join(items)


# 孪生的比例和精确值的差：60 种设定上测得最大 1.9e-16，取它的 50 倍以上（字节数一点不差）
ATOL = 1e-14


def _mid(v):
    """v（> 0，精确的 Fraction）取三位有效数字时离进位的中点有多远，以末位为单位"""
    e = 0
    while v * Fraction(10) ** (2 - e) >= 1000:
        e += 1
    while v * Fraction(10) ** (2 - e) < 100:
        e -= 1
    x = v * Fraction(10) ** (2 - e)
    return abs(x - int(x) - Fraction(1, 2))


def _exact(ci, z, ri):
    """精确值（Fraction）：主区的函数在图的设定上"""
    t, p, n = FIG_CONFIGS[ci]
    r = FIG_RECOMPS[ri]
    m = FIG_BATCH // n
    st = model_state_bytes(FIG_PSI, t, p, n, z)
    act = first_stage_layers(80, p, m) * layer_activation_bytes(4096, 1, 8192, 64, t, r)
    mem = {**st, 'act': act, 'total': sum(st.values()) + act}
    return mem, step_shares(p, m, 4096, 8192, r), comm_bytes(FIG_PSI, 4096, 1, 8192, 80, t, p, n, m, z, r)


def test_figure_settings_and_table_match_the_typescript():
    assert (FIG_PSI, FIG_SHAPE, FIG_GPUS, FIG_BATCH, FIG_HBM) == (7 * 10**10, {'h': 8192, 'a': 64, 'L': 80, 's': 4096, 'b': 1}, 64, 256, 80e9)
    assert FIG_CONFIGS == ((1, 1, 64), (8, 1, 8), (4, 2, 8), (1, 8, 8), (8, 8, 1))
    assert FIG_ZERO_NAMES == ('DDP', 'ZeRO-1', 'ZeRO-2', 'ZeRO-3') and FIG_RECOMPS == RECOMPUTES == ('none', 'sel', 'full')
    assert FIG_RECOMP_NAMES == {'none': '不重算', 'sel': '选择性重算', 'full': '整层重算'} and FIG_INIT == {'c': 1, 'z': 1, 'r': 1}
    unit = (ROOT / 'tests/unit/parallel-plan.test.tsx').read_text(encoding='utf-8')
    table = re.search(r"const TABLE = `([^`]*)`\.split\('\\n'\);", unit).group(1).split('\n')
    assert [_line(ci) for ci in range(5)] == table
    lib = (ROOT / 'src/lib/parallel-plan.ts').read_text(encoding='utf-8')
    for const in ('export const PP_PSI = 70_000_000_000;', 'export const PP_SHAPE = { h: 8192, a: 64, L: 80, s: 4096, b: 1 } as const;', 'export const PP_GPUS = 64;',
                  'export const PP_BATCH = 256;', 'export const PP_HBM = 80e9;', "export const PP_ZERO_NAMES: readonly string[] = ['DDP', 'ZeRO-1', 'ZeRO-2', 'ZeRO-3'];",
                  "export const PP_RECOMPS: readonly PpRecomp[] = ['none', 'sel', 'full'];",
                  "export const PP_RECOMP_NAMES: Readonly<Record<PpRecomp, string>> = { none: '不重算', sel: '选择性重算', full: '整层重算' };",
                  'export const PP_INIT = { c: 1, z: 1, r: 1 } as const;'):
        assert const in lib, const
    cfgs = re.search(r'export const PP_CONFIGS: readonly PpConfig\[\] = \[\n((?:  \{ t: \d+, p: \d+, n: \d+ \},\n)+)\];', lib).group(1)
    assert re.findall(r'\{ t: (\d+), p: (\d+), n: (\d+) \}', cfgs) == [tuple(str(x) for x in c) for c in FIG_CONFIGS]
    # 默认的一格
    assert figure_readouts(1, 1, 1) == {
        'cfg': '8 × 1 × 8', 'm': '32', 'zero': 'ZeRO-1', 're': '选择性重算', 'param': '17.5\u00a0GB', 'grad': '17.5\u00a0GB', 'optim': '13.1\u00a0GB',
        'act': '11.4\u00a0GB', 'total': '59.5\u00a0GB', 'fit': '放得下', 'bubble': '0', 'recomp': '7.14%', 'compute': '92.9%', 'tp': '1.20\u00a0TB',
        'dp': '30.6\u00a0GB', 'pp': '0'}
    # 孪生按 TypeScript 的浮点运算算：字节数和精确值一样，比例差不到 ATOL；
    # 三位有效数字离进位的中点都在末位的 0.006 以外（换单位是乘 10³，不改有效数字），最近的是 1 × 1 × 64、ZeRO-1、整层重算的合计 298.49370912 GB
    worst, at, err = 1, None, 0
    exact_bytes = True
    for ci in range(5):
        t, p, n = FIG_CONFIGS[ci]
        for z in range(4):
            for ri in range(3):
                r = FIG_RECOMPS[ri]
                mem, time, comm = _exact(ci, z, ri)
                fig = {**figure_memory(t, p, n, z, r), **figure_comm(t, p, n, z, r)}
                for k, y in [*mem.items(), *comm.items()]:
                    exact_bytes = exact_bytes and Fraction(fig[k]) == y
                    if y:
                        d = _mid(y)
                        worst, at = min((worst, at), (d, (ci, z, ri, k)))
                ft = figure_time(t, p, n, r)
                for k, y in time.items():
                    err = max(err, abs(Fraction(ft[k]) - y))
                    if y:
                        d = _mid(100 * y)
                        worst, at = min((worst, at), (d, (ci, z, ri, k)))
    assert exact_bytes and err < ATOL
    assert worst > Fraction(6, 1000) and at == (0, 1, 2, 'total')
    assert worst == Fraction(629088, 10**8)
    assert _exact(0, 1, 2)[0]['total'] == 298_493_709_120


def test_figure_twins_have_the_same_guards_and_messages():
    for bad in ((0, 8, 8), (8, 1.5, 8), (8, 1, float('nan')), (-1, 8, 8), (True, 8, 8)):
        with pytest.raises(ValueError, match=f'^the parallel degrees t, p, N_DP must be positive integers, got {re.escape(", ".join(_js(x) for x in bad))}$'):
            figure_check_config(*bad)
    with pytest.raises(ValueError, match='^t must divide the heads a = 64, got t = 3$'):
        figure_check_config(3, 1, 8)
    with pytest.raises(ValueError, match='^p must divide the layers L = 80, got p = 3$'):
        figure_check_config(1, 3, 8)
    with pytest.raises(ValueError, match='^N_DP·b must divide the global batch 256, got N_DP = 3$'):
        figure_check_config(1, 1, 3)
    with pytest.raises(ValueError, match='^t·p·N_DP must be the 64 GPUs, got 8·1·4 = 32$'):
        figure_check_config(8, 1, 4)
    # N_DP = 256 时 N_DP·b 正好整除全局 batch，报的是卡数
    with pytest.raises(ValueError, match='^t·p·N_DP must be the 64 GPUs, got 1·1·256 = 256$'):
        figure_check_config(1, 1, 256)
    # 按这个顺序查：t 不整除头数时先报它
    with pytest.raises(ValueError, match='^t must divide the heads a = 64, got t = 3$'):
        figure_check_config(3, 3, 3)
    for t, p, n in FIG_CONFIGS:
        figure_check_config(t, p, n)
        assert figure_micro_batches(t, p, n) == 256 / n
    assert figure_layer_act_at(1, 1, 1, 1, 1, 'none') == 39
    for bad in (0, 1.5, float('nan')):
        with pytest.raises(ValueError, match=f'^the shape h, a, s, b must be positive integers, got 8192, 64, {re.escape(_js(bad))}, 1$'):
            figure_layer_act_at(8192, 64, bad, 1, 8, 'sel')
        with pytest.raises(ValueError, match=f'^the tensor-parallel degree must be a positive integer, got {re.escape(_js(bad))}$'):
            figure_layer_act_at(8192, 64, 4096, 1, bad, 'sel')
        with pytest.raises(ValueError, match=f'^the number of micro-batches m must be a positive integer, got {re.escape(_js(bad))}$'):
            figure_first_stage_layers(8, bad)
        with pytest.raises(ValueError, match=f'^the number of stages p must be a positive integer, got {re.escape(_js(bad))}$'):
            figure_bubble(bad, 8)
        with pytest.raises(ValueError, match=f'^the number of micro-batches m must be a positive integer, got {re.escape(_js(bad))}$'):
            figure_bubble(8, bad)
    for bad in ('all', '', 'Sel'):
        with pytest.raises(ValueError, match=f'^the recompute mode is none, sel or full, got {bad}$'):
            figure_layer_act_at(8192, 64, 4096, 1, 8, bad)
        with pytest.raises(ValueError, match=f'^the recompute mode is none, sel or full, got {bad}$'):
            figure_ratio(bad)
        with pytest.raises(ValueError, match=f'^the recompute mode is none, sel or full, got {bad}$'):
            figure_comm(8, 1, 8, 1, bad)
    for p in (0, 3, 160, 1.5):
        with pytest.raises(ValueError, match=f'^p must divide the layers L = 80, got p = {re.escape(_js(p))}$'):
            figure_first_stage_layers(p, 8)
    for bad in (-1, 4, 0.5, float('nan')):
        with pytest.raises(ValueError, match=f'^the ZeRO stage is 0, 1, 2 or 3, got {re.escape(_js(bad))}$'):
            figure_state(bad, 8, 1, 8)
        with pytest.raises(ValueError, match=f'^the ZeRO stage is 0, 1, 2 or 3, got {re.escape(_js(bad))}$'):
            figure_comm(8, 1, 8, bad, 'sel')
    assert [figure_ratio(r) for r in FIG_RECOMPS] == [1, (1 + 4096 / 24576) / (1 + 4096 / 49152), 4 / 3]
    # 进位到 1000 时换下一个单位；TB 没有下一个，999.5 TB 起不收
    # 正好在中点时取大的（1.125 是精确的二进制数），和 toPrecision 一样，不是银行家舍入
    assert [figure_fmt(x) for x in (0, 1e6, 999.4e6, 999.6e6, 1e9, 1.125e9, 298493709120, 999.6e9, 1653750000000, 999.4e12)] == [
        '0', '1.00\u00a0MB', '999\u00a0MB', '1.00\u00a0GB', '1.00\u00a0GB', '1.13\u00a0GB', '298\u00a0GB', '1.00\u00a0TB', '1.65\u00a0TB', '999\u00a0TB']
    for bad in (999999, 999.5e12, 1e15, -1, float('nan'), float('inf')):
        with pytest.raises(ValueError, match=rf'^bytes are 0 or in \[1e6, 999.5e12\), got {re.escape(_js(bad))}$'):
            figure_fmt(bad)
    assert [figure_pct(x) for x in (0, 1, 7 / 39, 1 / 33, 0.25, 1e-8)] == ['0', '100%', '17.9%', '3.03%', '25.0%', '0.00000100%']
    for bad in (9e-9, 1.0001, -0.5, float('nan')):
        with pytest.raises(ValueError, match=rf'^a share is 0 or in \[1e-8, 1\], got {re.escape(_js(bad))}$'):
            figure_pct(bad)
    for bad in (-1, 5, 0.5, float('nan')):
        with pytest.raises(ValueError, match=rf'^the configuration switch is an integer in \[0, 4\], got {re.escape(_js(bad))}$'):
            figure_readouts(bad, 1, 1)
    for bad in (-1, 4, 0.5, float('nan')):
        with pytest.raises(ValueError, match=rf'^the ZeRO switch is an integer in \[0, 3\], got {re.escape(_js(bad))}$'):
            figure_readouts(1, bad, 1)
    for bad in (-1, 3, 0.5, float('nan')):
        with pytest.raises(ValueError, match=rf'^the recompute switch is an integer in \[0, 2\], got {re.escape(_js(bad))}$'):
            figure_readouts(1, 1, bad)
    # _js 打印的数按字面核对
    assert [_js(x) for x in (0.5, 1.5, 1e15, 999.5e12, 9e-9, 1e20, 1e21, 1e-7, -1, True, 'x', float('-inf'))] == [
        '0.5', '1.5', '1000000000000000', '999500000000000', '9e-9', '100000000000000000000', '1e+21', '1e-7', '-1', 'true', 'x', '-Infinity']
    # 上面每一句错误信息在 src/lib/parallel-plan.ts 里也是这样写的（数换成 TypeScript 的插值）
    lib = (ROOT / 'src/lib/parallel-plan.ts').read_text(encoding='utf-8')
    for msg in ('the parallel degrees t, p, N_DP must be positive integers, got ${t}, ${p}, ${n}', 't must divide the heads a = ${a}, got t = ${t}',
                'p must divide the layers L = ${L}, got p = ${p}', 'N_DP·b must divide the global batch ${PP_BATCH}, got N_DP = ${n}',
                't·p·N_DP must be the ${PP_GPUS} GPUs, got ${t}·${p}·${n} = ${t * p * n}', 'the recompute mode is none, sel or full, got ${r}',
                'the shape h, a, s, b must be positive integers, got ${h}, ${a}, ${s}, ${b}', 'the tensor-parallel degree must be a positive integer, got ${t}',
                'p must divide the layers L = ${PP_SHAPE.L}, got p = ${p}', 'the number of micro-batches m must be a positive integer, got ${m}',
                'the ZeRO stage is 0, 1, 2 or 3, got ${z}', 'the number of stages p must be a positive integer, got ${p}',
                'bytes are 0 or in [1e6, 999.5e12), got ${x}', 'a share is 0 or in [1e-8, 1], got ${r}',
                'the configuration switch is an integer in [0, ${PP_CONFIGS.length - 1}], got ${ci}', 'the ZeRO switch is an integer in [0, 3], got ${z}',
                'the recompute switch is an integer in [0, 2], got ${ri}'):
        assert msg in lib, msg


def test_the_page_prints_the_numbers_computed_here():
    text = page('distributed/parallelism-planning.mdx')
    rd = {k: {n: v.replace('\u00a0', ' ') for n, v in figure_readouts(*k).items()} for k in ((1, 1, 1), (2, 1, 1), (3, 1, 1), (3, 1, 2), (0, 3, 2), (4, 0, 0), (4, 3, 0))}
    a, b, c = rd[(1, 1, 1)], rd[(2, 1, 1)], rd[(3, 1, 1)]
    full, z3 = rd[(3, 1, 2)], rd[(0, 3, 2)]
    # 对比题的「在图上看。」和「图示」一节的段落：每一句里的数都是图的读数
    for s in (
        f"每张卡的合计是 {a['total']}、{b['total']}、{c['total']}，最后一种放不下；激活是 {a['act']}、{b['act']}、{c['act']}，模型状态三种都是 48.1 GB。",
        f"bubble 是 {a['bubble']}、{b['bubble']}、{c['bubble']}，MFU 的上限是 {a['compute']}、{b['compute']}、{c['compute']}。",
        f"张量并行每张卡每步发 {a['tp']}、{b['tp']}、{c['tp']}，数据并行三种都是 {a['dp']}，流水线相邻两级之间每个方向 {a['pp']}、{b['pp']}、{c['pp']}。",
        f"换整层重算是 {full['total']}，放得下，MFU 的上限降到 {full['compute']}。",
        f"参数 {a['param']}、梯度 {a['grad']}、优化器状态 {a['optim']}、激活 {a['act']}，合计 {a['total']}，放得下；没有 bubble，重算多做的前向占一步的 {a['recomp']}，MFU 的上限是 {a['compute']}；张量并行每张卡每步发 {a['tp']}，数据并行 {a['dp']}。",
        f"拖到 1 × 8 × 8，激活是 {c['act']}，合计 {c['total']}，放不下，bubble 是 {c['bubble']}；再换整层重算，合计 {full['total']}，MFU 的上限降到 {full['compute']}。",
        f"1 × 1 × 64 只有 ZeRO-3 加整层重算放得下（{z3['total']}），数据并行每张卡每步发 {z3['dp']}；",
    ):
        assert s in text, s
    assert a['dp'] == b['dp'] == c['dp'] and a['bubble'] == '0' and b['fit'] == a['fit'] == '放得下' != c['fit']
    assert figure_fmt(sum(figure_memory(8, 1, 8, 1, 'sel')[k] for k in ('param', 'grad', 'optim'))) == '48.1\u00a0GB'
    # 1 × 1 × 64 只有 ZeRO-3 加整层重算放得下；8 × 8 × 1 没有数据并行，DDP 和 ZeRO-3 的读数一样（除了 ZeRO 的名字）
    assert [(z, r) for z in range(4) for r in range(3) if figure_readouts(0, z, r)['fit'] == '放得下'] == [(3, 2)]
    assert {n: v for n, v in rd[(4, 0, 0)].items() if n != 'zero'} == {n: v for n, v in rd[(4, 3, 0)].items() if n != 'zero'}
    # 4 × 2 × 8 对 8 × 1 × 8：张量并行的通信是 3/7，bubble 是 1/33；1 × 8 × 8 的激活是 8 × 1 × 8 的 8 倍
    shape = dict(psi=PSI70, s=4096, b=1, h=8192, L=80, n_dp=8, m=32, zero=1, recompute='sel')
    assert comm_bytes(t=4, p=2, **shape)['tp'] / comm_bytes(t=8, p=1, **shape)['tp'] == Fraction(3, 7)
    assert bubble_share(2, 32) == Fraction(1, 33) and Fraction(2 * 3, 4) == Fraction(3, 2) and Fraction(2 * 7, 8) == Fraction(7, 4)
    assert layer_activation_bytes(**SHAPE, t=1, recompute='sel') / layer_activation_bytes(**SHAPE, t=8, recompute='sel') == 8
    # 计算题：一层的激活和每张卡的合计（三位有效数字）、离 80 GB 还剩多少
    one = {(t, r): figure_fmt(float(layer_activation_bytes(**SHAPE, t=t, recompute=r))).replace('\u00a0', ' ') for t in (8, 4) for r in RECOMPUTES}
    assert one == {(8, 'none'): '814 MB', (4, 'none'): '1.63 GB', (8, 'sel'): '143 MB', (4, 'sel'): '285 MB', (8, 'full'): '67.1 MB', (4, 'full'): '67.1 MB'}
    for s in ('每层 814 MB', '每层 1.63 GB', '143 MB 和 285 MB', '67.1 MB，不随'):
        assert s in text, s
    def total(t, p, z, r):
        mem = sum(model_state_bytes(PSI70, t, p, 8, z).values()) + first_stage_layers(80, p, 32) * layer_activation_bytes(**SHAPE, t=t, recompute=r)
        return figure_fmt(float(mem)).replace('\u00a0', ' ')
    act80 = lambda t, r: figure_fmt(float(80 * layer_activation_bytes(**SHAPE, t=t, recompute=r))).replace('\u00a0', ' ')
    for s in (
        f"时三种做法是 {act80(8, 'none')}、{act80(8, 'sel')} 和 {act80(8, 'full')}",
        f"时是 {act80(4, 'none')}、{act80(4, 'sel')} 和 {act80(4, 'full')}",
        f"用 ZeRO-1 加选择性重算是 {total(8, 1, 1, 'sel')}，放得下；ZeRO-1 不重算 {total(8, 1, 1, 'none')}、ZeRO-3 不重算 {total(8, 1, 3, 'none')}，都放不下；ZeRO-2、ZeRO-3 加选择性重算是 {total(8, 1, 2, 'sel')} 和 {total(8, 1, 3, 'sel')}。",
        f"用 ZeRO-1 加选择性重算是 {total(4, 2, 1, 'sel')}，放得下；ZeRO-3 不重算 {total(4, 2, 3, 'none')}，放不下；ZeRO-2、ZeRO-3 加选择性重算是 {total(4, 2, 2, 'sel')} 和 {total(4, 2, 3, 'sel')}。",
        f"整层重算时两种配置一样，DDP {total(8, 1, 0, 'full')} 放不下，ZeRO-1 是 {total(8, 1, 1, 'full')}。",
    ):
        assert s in text, s
    assert [total(8, 1, z, 'full') for z in range(4)] == [total(4, 2, z, 'full') for z in range(4)]
    assert all(total(t, p, 0, r) not in ('放得下',) and float(total(t, p, 0, r).split()[0]) > 80 for t, p in ((8, 1), (4, 2)) for r in RECOMPUTES)
    # 「还有 20 GB 多」「只剩 9 GB 多」
    left = [80 * 10**9 - (sum(model_state_bytes(PSI70, t, p, 8, 1).values()) + 80 * layer_activation_bytes(**SHAPE, t=t, recompute='sel')) for t, p in ((8, 1), (4, 2))]
    assert 20 * 10**9 < left[0] < 21 * 10**9 and 9 * 10**9 < left[1] < 10 * 10**9
```

- [ ] **Step 2: 跑 pytest，确认失败**

Run: `npm run test:py -- solutions/distributed/test_parallel_plan.py`
Expected：收集时报 `ModuleNotFoundError: No module named 'parallel_plan'`（`1 error`）。

- [ ] **Step 3: 解法**

新建 `solutions/distributed/parallel_plan.py`：

```python
"""并行策略怎么定（parallelism-planning 的解法）：一个配置 (t, p, N_DP) 可不可行（feasible），每张卡的模型状态（model_state_bytes，ZeRO 0 到 3）和激活
（layer_activation_bytes、first_stage_layers），bubble 占一步的比例（bubble_share），重算让 HFU 比 MFU 高多少（hfu_over_mfu），一步的时间怎样分（step_shares，示意），
每个 token 的训练 FLOPs 和由吞吐算的 MFU（train_flops_per_token、mfu），一步的通信（comm_bytes），最后把这些拼起来列出放得下的配置（fitting_configs）。
纯 Python，能精确的地方都用 fractions.Fraction；不建进程组，不用网络。
字节按 BF16 的参数、梯度（各 2 字节）和混合精度 Adam 的优化器状态（FP32 的主参数和两个矩，12 字节）算，1 GB 是 10⁹ 字节；
激活按 2205.05198 v1 §4 的账（activation-recompute 那一页的式子），t > 1 时开序列并行（t = 1 时开不开一样）。
文件后面是图的孪生 figure_*：和 src/lib/parallel-plan.ts 的读数逐个对上，守卫和错误信息一样（照 TypeScript 的浮点运算顺序算）。
"""
import decimal
import math
import numbers
from fractions import Fraction


def _num(x):
    """和 TypeScript 的 number 对应：int、float、Fraction 都算，bool 不算"""
    return isinstance(x, numbers.Real) and not isinstance(x, bool)


def _js(x):
    """按 TypeScript 的 String(x) 打印（NaN、Infinity、2 而不是 2.0、true、字符串原样），错误信息和 src/lib/parallel-plan.ts 的一样"""
    if isinstance(x, bool):
        return 'true' if x else 'false'
    if isinstance(x, str):
        return x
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


def _check_pos_int(name, x):
    if not (_int(x) and x > 0):
        raise ValueError(f'{name} must be a positive integer, got {_js(x)}')


def _check_zero(zero):
    if not (_num(zero) and zero in (0, 1, 2, 3)):
        raise ValueError(f'the ZeRO stage is 0, 1, 2 or 3, got {_js(zero)}')


def _check_recompute(recompute):
    if not (isinstance(recompute, str) and recompute in RECOMPUTES):
        raise ValueError(f'the recompute mode is none, sel or full, got {_js(recompute)}')


# 守卫里每个参数的名字（错误信息用）
NAMES = {
    'gpus': 'the number of GPUs', 'psi': 'the number of parameters', 's': 'the sequence length s',
    'b': 'the micro-batch size b', 'h': 'the hidden size h', 'a': 'the number of heads a',
    'L': 'the number of layers L', 'batch': 'the global batch', 't': 'the tensor-parallel degree t',
    'p': 'the number of stages p', 'n_dp': 'the data-parallel degree N_DP', 'm': 'the number of micro-batches m',
    'v': 'the number of chunks v', 'nbytes': 'the bytes per element', 'gpus_per_node': 'the GPUs per node',
}


def _check_pos_ints(**xs):
    for key, x in xs.items():
        _check_pos_int(NAMES[key], x)


def _check_pos_real(name, x):
    if not (_num(x) and 0 < x < math.inf):
        raise ValueError(f'{name} must be a positive finite number, got {_js(x)}')


def _check_pmv(p, m, v):
    _check_pos_ints(p=p, m=m, v=v)
    if v > 1 and m % p != 0:
        raise ValueError(f'the interleaved schedule needs m to be a multiple of p, got m = {_js(m)}, p = {_js(p)}')


# 每个参数的字节：BF16 的参数和梯度各 2，优化器状态 12（和 src/lib/zero.ts 的 BYTES_PER_PARAM 一样）
BYTES = {'param': 2, 'grad': 2, 'optim': 12}
# ZeRO 从第几级起切这种状态：ZeRO-1 切优化器状态，ZeRO-2 再切梯度，ZeRO-3 再切参数（和 src/lib/zero.ts 的 isSharded 一样）
SHARDED_FROM = {'optim': 1, 'grad': 2, 'param': 3}
RECOMPUTES = ('none', 'sel', 'full')


# @region:main
def feasible(gpus, t, p, n_dp, a, h, L, batch, b=1):
    # @step:1 可行的配置要 t 整除头数 a 和 MLP 的 4h，p 整除层数 L，N_DP·b 整除全局 batch，t·p·N_DP 正好是卡数
    _check_pos_ints(gpus=gpus, t=t, p=p, n_dp=n_dp, a=a, h=h, L=L, batch=batch, b=b)
    tp_ok = a % t == 0 and 4 * h % t == 0
    return tp_ok and L % p == 0 and batch % (n_dp * b) == 0 and t * p * n_dp == gpus


def model_state_bytes(psi, t, p, n_dp, zero):
    # @step:2 每张卡存 Ψ/(tp) 个参数的状态，ZeRO 切的那几种再在 N_DP 张卡之间切
    _check_pos_ints(psi=psi, t=t, p=p, n_dp=n_dp)
    _check_zero(zero)
    share = Fraction(psi, t * p)
    param = BYTES['param'] * share / (n_dp if zero >= 3 else 1)  # @hl:param
    grad = BYTES['grad'] * share / (n_dp if zero >= 2 else 1)  # @hl:grad
    optim = BYTES['optim'] * share / (n_dp if zero >= 1 else 1)  # @hl:optim
    return {'param': param, 'grad': grad, 'optim': optim}


def layer_activation_bytes(s, b, h, a, t=1, recompute='none'):
    # @step:3 一层存下的激活，t > 1 时开序列并行，34sbh 和 5as²b 都除以 t；整层重算每层只存输入 2sbh，不除以 t
    _check_pos_ints(s=s, b=b, h=h, a=a, t=t)
    _check_recompute(recompute)
    if recompute == 'full':
        return Fraction(2 * s * b * h)
    # ⚠️ 5as²b 是分数和 softmax 那一段，和 s² 成正比；选择性重算不存它，反向时再算
    score = 5 * a * s * s * b if recompute == 'none' else 0
    return Fraction(34 * s * b * h + score, t)  # @hl:act


def first_stage_layers(L, p, m, v=1):
    # @step:4 第一级存几层的激活，1F1B 是 min(m, p) 个 micro-batch、每个 L/p 层，交错时 min(vm, vp + p − 1) 个 chunk、每个 L/(pv) 层
    _check_pos_ints(L=L)
    _check_pmv(p, m, v)
    if L % (p * v) != 0:
        pv = _js(p * v)
        raise ValueError(f'p·v must divide the layers, got L = {_js(L)}, p·v = {pv}')
    if v == 1:
        return Fraction(min(m, p) * L, p)
    return Fraction(min(v * m, v * p + p - 1) * L, p * v)


def bubble_share(p, m, v=1):
    # @step:5 bubble 占一步的比例，1F1B 是 (p − 1)/(m + p − 1)，交错 v 个 chunk 时是 (p − 1)/(vm + p − 1)
    _check_pmv(p, m, v)
    return Fraction(p - 1, v * m + p - 1)  # @hl:bubble


def hfu_over_mfu(s, h, recompute):
    # @step:6 HFU/MFU，选择性重算多算分数和 softmax（2205.05198 v1 附录 A 式 8 比式 7，去掉词表那一项），整层重算多一遍前向
    _check_pos_ints(s=s, h=h)
    _check_recompute(recompute)
    if recompute == 'sel':
        return (1 + Fraction(s, 3 * h)) / (1 + Fraction(s, 6 * h))  # @hl:recomp
    return Fraction(4, 3) if recompute == 'full' else Fraction(1)


def step_shares(p, m, s, h, recompute, v=1):
    # @step:7 一步的时间（示意）只扣 bubble 和重算，剩下的是 MFU 的上限；没算通信和掉队
    bubble = bubble_share(p, m, v)
    compute = (1 - bubble) / hfu_over_mfu(s, h, recompute)  # @hl:compute
    return {'compute': compute, 'recomp': 1 - bubble - compute, 'bubble': bubble}


def train_flops_per_token(psi, L, s, h):
    # @step:8 每个 token 的训练 FLOPs，矩阵乘 6Ψ，加上 attention 的 QKᵀ 和 AV 的 12Lsh（按完整的 s × s 算）
    _check_pos_ints(psi=psi, L=L, s=s, h=h)
    return 6 * psi + 12 * L * s * h


def mfu(flops_per_token, tokens_per_second, gpus, peak):
    # @step:9 MFU 是模型 FLOPs 的吞吐除以所有卡的峰值，重算多做的 FLOPs 不算
    _check_pos_real('the FLOPs per token', flops_per_token)
    _check_pos_real('the tokens per second', tokens_per_second)
    _check_pos_ints(gpus=gpus)
    _check_pos_real('the peak FLOPs per second', peak)
    achieved = Fraction(flops_per_token) * Fraction(tokens_per_second)
    return achieved / (gpus * Fraction(peak))


def comm_bytes(psi, s, b, h, L, t, p, n_dp, m, zero, recompute='none', nbytes=2):
    # @step:10 一步里每张卡发的字节，ring 的 (N − 1)/N 都算上；流水线是相邻两级之间一个方向的
    _check_pos_ints(psi=psi, s=s, b=b, h=h, L=L, t=t, p=p, n_dp=n_dp, m=m, nbytes=nbytes)
    _check_zero(zero)
    _check_recompute(recompute)
    bsh = b * s * h
    # 张量并行每层每个 micro-batch 4 次 all-reduce（整层重算 6 次），每次发 2(t − 1)/t·bsh 个元素
    calls = 6 if recompute == 'full' else 4
    tp = m * Fraction(L, p) * calls * Fraction(2 * (t - 1), t) * bsh * nbytes  # @hl:tp
    # 数据并行在 Ψ/(tp) 个参数上：DDP、ZeRO-1 一步一次，ZeRO-2、ZeRO-3 每个 micro-batch 都通信
    times = 2 if zero <= 1 else (m + 1 if zero == 2 else 3 * m)
    dp = times * Fraction(n_dp - 1, n_dp) * Fraction(psi, t * p) * nbytes  # @hl:dp
    # 流水线每个 micro-batch 传 bsh 个元素，开张量并行时每张卡只传 1/t
    pp = m * Fraction(bsh, t) * nbytes if p > 1 else Fraction(0)  # @hl:pp
    return {'tp': tp, 'dp': dp, 'pp': pp}


def fitting_configs(gpus, psi, s, b, h, a, L, batch, hbm, zero, recompute,
                    gpus_per_node=8):
    # @step:11 列出放得下的配置，t 不超过一个节点的卡数，每张卡的显存是模型状态加 1F1B 第一级的激活
    _check_pos_ints(gpus_per_node=gpus_per_node)
    _check_pos_real('the memory per GPU', hbm)
    out = []
    for t in range(1, gpus_per_node + 1):
        for p in range(1, L + 1):
            n_dp = gpus // (t * p)
            if n_dp * t * p != gpus or not feasible(gpus, t, p, n_dp, a, h, L, batch, b):
                continue
            m = batch // (n_dp * b)
            layers = first_stage_layers(L, p, m)
            act = layers * layer_activation_bytes(s, b, h, a, t, recompute)
            total = sum(model_state_bytes(psi, t, p, n_dp, zero).values()) + act
            # 💡 这里只看放不放得下；放得下的几种还要比 bubble 和通信，见 bubble_share 和 comm_bytes
            if total <= hbm:
                out.append((t, p, n_dp, total))
    return out
# @endregion


# 图的设定和孪生：和 src/lib/parallel-plan.ts 一样
FIG_PSI = 70_000_000_000
FIG_SHAPE = {'h': 8192, 'a': 64, 'L': 80, 's': 4096, 'b': 1}
FIG_GPUS = 64
FIG_BATCH = 256
FIG_HBM = 80e9
FIG_CONFIGS = ((1, 1, 64), (8, 1, 8), (4, 2, 8), (1, 8, 8), (8, 8, 1))
FIG_ZERO_NAMES = ('DDP', 'ZeRO-1', 'ZeRO-2', 'ZeRO-3')
FIG_RECOMPS = ('none', 'sel', 'full')
FIG_RECOMP_NAMES = {'none': '不重算', 'sel': '选择性重算', 'full': '整层重算'}
FIG_INIT = {'c': 1, 'z': 1, 'r': 1}


def _pos_int_js(x):
    """Number.isInteger(x) && x > 0"""
    return _int(x) and x > 0


def figure_check_config(t, p, n):
    """ppCheckConfig 的孪生：按这个顺序查"""
    if not all(_pos_int_js(x) for x in (t, p, n)):
        raise ValueError(f'the parallel degrees t, p, N_DP must be positive integers, got {_js(t)}, {_js(p)}, {_js(n)}')
    a, L, b = FIG_SHAPE['a'], FIG_SHAPE['L'], FIG_SHAPE['b']
    if a % t != 0:
        raise ValueError(f't must divide the heads a = {a}, got t = {_js(t)}')
    if L % p != 0:
        raise ValueError(f'p must divide the layers L = {L}, got p = {_js(p)}')
    if FIG_BATCH % (n * b) != 0:
        raise ValueError(f'N_DP·b must divide the global batch {FIG_BATCH}, got N_DP = {_js(n)}')
    if t * p * n != FIG_GPUS:
        raise ValueError(f't·p·N_DP must be the {FIG_GPUS} GPUs, got {_js(t)}·{_js(p)}·{_js(n)} = {_js(t * p * n)}')


def figure_micro_batches(t, p, n):
    figure_check_config(t, p, n)
    return FIG_BATCH / (n * FIG_SHAPE['b'])


def _figure_check_recomp(r):
    if r not in FIG_RECOMPS:
        raise ValueError(f'the recompute mode is none, sel or full, got {_js(r)}')


def figure_layer_act_at(h, a, s, b, t, r):
    """ppLayerActAt 的孪生"""
    if not all(_pos_int_js(x) for x in (h, a, s, b)):
        raise ValueError(f'the shape h, a, s, b must be positive integers, got {_js(h)}, {_js(a)}, {_js(s)}, {_js(b)}')
    if not _pos_int_js(t):
        raise ValueError(f'the tensor-parallel degree must be a positive integer, got {_js(t)}')
    _figure_check_recomp(r)
    sbh = s * b * h
    if r == 'full':
        return 2 * sbh
    return (34 * sbh + (5 * a * s * s * b if r == 'none' else 0)) / t


def figure_layer_act(t, r):
    sh = FIG_SHAPE
    return figure_layer_act_at(sh['h'], sh['a'], sh['s'], sh['b'], t, r)


def figure_first_stage_layers(p, m):
    """ppFirstStageLayers 的孪生"""
    L = FIG_SHAPE['L']
    if not _pos_int_js(p) or L % p != 0:
        raise ValueError(f'p must divide the layers L = {L}, got p = {_js(p)}')
    if not _pos_int_js(m):
        raise ValueError(f'the number of micro-batches m must be a positive integer, got {_js(m)}')
    return (L / p) * min(m, p)


def _figure_check_zero(z):
    if not (_num(z) and z in (0, 1, 2, 3)):
        raise ValueError(f'the ZeRO stage is 0, 1, 2 or 3, got {_js(z)}')


def figure_state(z, t, p, n):
    """ppState 的孪生"""
    _figure_check_zero(z)
    figure_check_config(t, p, n)
    g = FIG_PSI / (t * p)
    return {st: (BYTES[st] * g) / (n if z >= SHARDED_FROM[st] else 1) for st in ('param', 'grad', 'optim')}


def figure_memory(t, p, n, z, r):
    st = figure_state(z, t, p, n)
    act = figure_first_stage_layers(p, figure_micro_batches(t, p, n)) * figure_layer_act(t, r)
    return {**st, 'act': act, 'total': st['param'] + st['grad'] + st['optim'] + act}


def figure_ratio(r):
    _figure_check_recomp(r)
    s, h = FIG_SHAPE['s'], FIG_SHAPE['h']
    if r == 'none':
        return 1
    if r == 'sel':
        return (1 + s / (3 * h)) / (1 + s / (6 * h))
    return 4 / 3


def figure_bubble(p, m):
    if not _pos_int_js(p):
        raise ValueError(f'the number of stages p must be a positive integer, got {_js(p)}')
    if not _pos_int_js(m):
        raise ValueError(f'the number of micro-batches m must be a positive integer, got {_js(m)}')
    return (p - 1) / (m + p - 1)


def figure_time(t, p, n, r):
    bubble = figure_bubble(p, figure_micro_batches(t, p, n))
    compute = (1 - bubble) / figure_ratio(r)
    return {'compute': compute, 'recomp': 1 - bubble - compute, 'bubble': bubble}


def figure_comm(t, p, n, z, r):
    _figure_check_zero(z)
    _figure_check_recomp(r)
    m = figure_micro_batches(t, p, n)
    s, b, h, L = FIG_SHAPE['s'], FIG_SHAPE['b'], FIG_SHAPE['h'], FIG_SHAPE['L']
    bsh = b * s * h
    tp = m * (L / p) * (6 if r == 'full' else 4) * ((2 * (t - 1)) / t) * bsh * 2
    times = 2 if z <= 1 else (m + 1 if z == 2 else 3 * m)
    dp = times * ((n - 1) / n) * (FIG_PSI / (t * p)) * 2
    pp = ((m * bsh) / t) * 2 if p > 1 else 0
    return {'tp': tp, 'dp': dp, 'pp': pp}


def _to_precision3(x):
    """ECMAScript 的 toPrecision(3)：按 x 的精确值取三位有效数字，正好在中点时取大的；进位到 10 的下一个幂时少留一位小数（只用在 [10⁻⁶, 1000) 里，toPrecision 在这里不写成指数；进位到 1000 的由调用者换单位）"""
    d = decimal.Decimal(float(x))
    e = d.adjusted()
    q = d.quantize(decimal.Decimal(1).scaleb(e - 2), rounding=decimal.ROUND_HALF_UP)
    if q.adjusted() > e:
        q = d.quantize(decimal.Decimal(1).scaleb(e - 1), rounding=decimal.ROUND_HALF_UP)
    return f'{q:f}'


def figure_fmt(x):
    """ppFmt 的孪生：0 写成「0」，别的按 10 进制的 MB、GB、TB 取三位有效数字，数和单位之间是不断行的空格；只收 0 和 [10⁶, 999.5 × 10¹²)"""
    if _num(x) and x == 0:
        return '0'
    if not (_num(x) and 1e6 <= x < 999.5e12):
        raise ValueError(f'bytes are 0 or in [1e6, 999.5e12), got {_js(x)}')
    units = ((1e6, 'MB'), (1e9, 'GB'), (1e12, 'TB'))
    i = 2 if x >= 1e12 else 1 if x >= 1e9 else 0
    if i < 2 and float(_to_precision3(x / units[i][0])) >= 1000:
        i += 1
    return f'{_to_precision3(x / units[i][0])}\u00a0{units[i][1]}'


def figure_pct(r):
    """ppPct 的孪生：0 写成「0」，别的是三位有效数字的百分数；只收 0 和 [10⁻⁸, 1]"""
    if _num(r) and r == 0:
        return '0'
    if not (_num(r) and 1e-8 <= r <= 1):
        raise ValueError(f'a share is 0 or in [1e-8, 1], got {_js(r)}')
    return f'{_to_precision3(100 * r)}%'


def figure_readouts(ci, z, ri):
    """ppReadouts 的孪生：三个滑块的档（配置、ZeRO、重算的序号）"""
    if not (_int(ci) and 0 <= ci < len(FIG_CONFIGS)):
        raise ValueError(f'the configuration switch is an integer in [0, {len(FIG_CONFIGS) - 1}], got {_js(ci)}')
    if not (_int(z) and 0 <= z < len(FIG_ZERO_NAMES)):
        raise ValueError(f'the ZeRO switch is an integer in [0, 3], got {_js(z)}')
    if not (_int(ri) and 0 <= ri < len(FIG_RECOMPS)):
        raise ValueError(f'the recompute switch is an integer in [0, 2], got {_js(ri)}')
    ci, z, ri = int(ci), int(z), int(ri)
    t, p, n = FIG_CONFIGS[ci]
    r = FIG_RECOMPS[ri]
    mem = figure_memory(t, p, n, z, r)
    time = figure_time(t, p, n, r)
    comm = figure_comm(t, p, n, z, r)
    return {
        'cfg': f'{t} × {p} × {n}',
        'm': _js(figure_micro_batches(t, p, n)),
        'zero': FIG_ZERO_NAMES[z],
        're': FIG_RECOMP_NAMES[r],
        **{k: figure_fmt(mem[k]) for k in ('param', 'grad', 'optim', 'act', 'total')},
        'fit': '放得下' if mem['total'] <= FIG_HBM else '放不下',
        **{k: figure_pct(time[k]) for k in ('bubble', 'recomp', 'compute')},
        **{k: figure_fmt(comm[k]) for k in ('tp', 'dp', 'pp')},
    }
```

字节数和比例都用 `Fraction` 精确地算。模型状态是每张卡 $\Psi/(tp)$ 个参数，参数、梯度各 2 字节，混合精度 Adam 的优化器状态 12 字节，ZeRO-1、2、3 依次把优化器状态、梯度、参数除以 $N_{\text{DP}}$（和 zero-fsdp 那一页一样）；一层的激活按 2205.05198 v1 §4，$t > 1$ 时开序列并行，$34sbh$ 和 $5as^2b$ 都除以 $t$，选择性重算不存分数和 softmax，整层重算每层只存输入 $2sbh$；1F1B 的第一级存 $\min(m, p)$ 个 micro-batch、每个 $L/p$ 层，交错时 $\min(vm, vp + p - 1)$ 个 chunk、每个 $L/(pv)$ 层（和 `pipeline_schedules.py` 模拟出的峰值一样）。HFU/MFU 的选择性重算是 2205.05198 v1 附录 A 的式 8 比式 7、去掉词表那一项，整层重算是 4/3（本页推的）；`step_shares` 只扣 bubble 和重算，所以 `compute` 是 MFU 的上限。通信按每张卡发出的字节算，含 ring 的 $(t - 1)/t$、$(N_{\text{DP}} - 1)/N_{\text{DP}}$；张量并行每层每个 micro-batch 4 次 all-reduce（整层重算 6 次），序列并行反向时多出的 all-gather 不算；数据并行 DDP 和 ZeRO-1 是 $2\Psi/(tp)$，ZeRO-2 是 $(m + 1)\Psi/(tp)$，ZeRO-3 是 $3m\Psi/(tp)$；流水线是相邻两级之间一个方向，开张量并行时每张卡传 $1/t$。`fitting_configs` 的 $t$ 不超过一个节点的卡数，$p$ 从 1 试到层数。图的孪生照 TypeScript 的浮点运算算（`figure_*`），`_js` 照 `String` 打印报错信息里的数，`figure_fmt` 照 `toPrecision(3)`，正好在中点时取大的。

- [ ] **Step 4: 跑 pytest，确认通过**

Run: `npm run test:py -- solutions/distributed/test_parallel_plan.py -k "not page_prints"`，再用 `/private/tmp/p8d-t215/bin/python -m pytest solutions/distributed/test_parallel_plan.py -k "not page_prints"` 跑一次（没有这个 venv 就跳过）
Expected：两次都是 `11 passed, 1 deselected`（`torch` 2.12.0 和 2.15.0）。读本页的那一个测试要等 Step 8 建了页面才过；读 zero-fsdp 和 params-flops 正文的两个现在就过。跑完 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/distributed/test_parallel_plan.py -o addopts= -q`，再用 `/private/tmp/p8d-t215/bin/python -m pytest solutions/distributed/test_parallel_plan.py -o addopts= -q` 跑一次，看到失败后恢复（先 `cp solutions/distributed/parallel_plan.py .superpowers/sdd/15c-logs/task-4/parallel_plan.py.bak`，看完 `cp` 回来，再 `cmp`；每次跑之前清掉 `__pycache__`）。这一步在 Step 8 之后做（下面的失败个数含读本页的那一个测试）。两个 Python 上失败的个数一样：

`solutions/distributed/parallel_plan.py`：

1. `tp_ok = a % t == 0 and 4 * h % t == 0` 改成 `tp_ok = 4 * h % t == 0`（t 不整除头数也收）：`1 failed`
2. `tp_ok = a % t == 0 and 4 * h % t == 0` 改成 `tp_ok = a % t == 0`（不查 t 整除 4h）：`1 failed`
3. `return tp_ok and L % p == 0 and batch` 改成 `return tp_ok and batch`（p 不整除层数也收）：`2 failed`
4. `batch % (n_dp * b) == 0 and` 改成 `batch % n_dp == 0 and`（全局 batch 只要被 N_DP 整除（B = N_DP·b·m 不成立））：`1 failed`
5. `and t * p * n_dp == gpus` 改成 `and t * p * n_dp <= gpus`（t·p·N_DP 不到卡数也收）：`1 failed`
6. `    share = Fraction(psi, t * p)` 改成 `    share = Fraction(psi, t)`（每张卡的参数不除以 p）：`4 failed`
7. `(n_dp if zero >= 3 else 1)  # @hl:param` 改成 `(n_dp * t * p if zero >= 3 else 1)  # @hl:param`（ZeRO-3 的除数是 N_DP·t·p）：`4 failed`
8. `(n_dp if zero >= 3 else 1)  # @hl:param` 改成 `(n_dp if zero >= 2 else 1)  # @hl:param`（ZeRO-2 就切参数）：`4 failed`
9. `(n_dp if zero >= 2 else 1)  # @hl:grad` 改成 `(n_dp if zero >= 3 else 1)  # @hl:grad`（ZeRO-2 不切梯度）：`4 failed`
10. `(n_dp if zero >= 1 else 1)  # @hl:optim` 改成 `(n_dp if zero >= 2 else 1)  # @hl:optim`（ZeRO-1 不切优化器状态）：`4 failed`
11. `BYTES = {'param': 2, 'grad': 2, 'optim': 12}` 改成 `BYTES = {'param': 2, 'grad': 2, 'optim': 14}`（优化器状态按 14 字节）：`4 failed`
12. `BYTES = {'param': 2, 'grad': 2, 'optim': 12}` 改成 `BYTES = {'param': 2, 'grad': 4, 'optim': 12}`（梯度按 FP32）：`4 failed`
13. `        return Fraction(2 * s * b * h)\n` 改成 `        return Fraction(2 * s * b * h, t)\n`（整层重算的 2sbh 也除以 t）：`4 failed`
14. `    return Fraction(34 * s * b * h + score, t)  # @hl:act` 改成 `    return Fraction(34 * s * b * h + score)  # @hl:act`（开序列并行也不除以 t）：`4 failed`
15. `    return Fraction(34 * s * b * h + score, t)  # @hl:act` 改成 `    return 10 * s * b * h + Fraction(24 * s * b * h + score, t)  # @hl:act`（没开序列并行（10sbh 不除以 t））：`4 failed`
16. `score = 5 * a * s * s * b if recompute == 'none' else 0` 改成 `score = 5 * a * s * b if recompute == 'none' else 0`（分数少乘一个 s）：`4 failed`
17. `score = 5 * a * s * s * b if recompute == 'none' else 0` 改成 `score = 5 * a * s * s * b if recompute != 'full' else 0`（选择性重算还存分数）：`4 failed`
18. `        return Fraction(min(m, p) * L, p)\n` 改成 `        return Fraction(L, p)\n`（每级只存 L/p 层（不是第一级存 min(m, p) 个 micro-batch））：`4 failed`
19. `        return Fraction(min(m, p) * L, p)\n` 改成 `        return Fraction(p * L, p)\n`（不看 m < p）：`1 failed`
20. `    return Fraction(min(v * m, v * p + p - 1) * L, p * v)` 改成 `    return Fraction(min(v * m, v * p) * L, p * v)`（交错时第一级少了 p − 1 个 chunk）：`1 failed`
21. `    return Fraction(min(v * m, v * p + p - 1) * L, p * v)` 改成 `    return Fraction(min(v * m, v * p + p - 1) * L, p)`（每个 chunk 按 L/p 层）：`1 failed`
22. `    if L % (p * v) != 0:` 改成 `    if L % p != 0:`（不查 p·v 整除层数）：`1 failed`
23. `    return Fraction(p - 1, v * m + p - 1)  # @hl:bubble` 改成 `    return Fraction(p - 1, m + p - 1)  # @hl:bubble`（bubble 丢了 v）：`2 failed`
24. `    return Fraction(p - 1, v * m + p - 1)  # @hl:bubble` 改成 `    return Fraction(p - 1, v * m)  # @hl:bubble`（bubble 按理想时间算）：`4 failed`
25. `    if v > 1 and m % p != 0:` 改成 `    if v > 2 and m % p != 0:`（v = 2 时不查 m 是 p 的倍数）：`1 failed`
26. `        return (1 + Fraction(s, 3 * h)) / (1 + Fraction(s, 6 * h))  # @hl:recomp` 改成 `        return 1 + Fraction(s, 6 * h)  # @hl:recomp`（选择性重算的 HFU/MFU 用近似的 1 + s/6h）：`3 failed`
27. `    return Fraction(4, 3) if recompute == 'full' else Fraction(1)` 改成 `    return Fraction(5, 4) if recompute == 'full' else Fraction(1)`（整层重算按 PaLM 的 1.25）：`3 failed`
28. `    compute = (1 - bubble) / hfu_over_mfu(s, h, recompute)  # @hl:compute` 改成 `    compute = 1 - bubble  # @hl:compute`（不扣重算）：`2 failed`
29. `    return {'compute': compute, 'recomp': 1 - bubble - compute, 'bubble': bubble}\n\n\ndef train_flops` 改成 `    return {'compute': compute, 'recomp': 1 - compute, 'bubble': bubble}\n\n\ndef train_flops`（重算那一段含 bubble）：`2 failed`
30. `    return 6 * psi + 12 * L * s * h\n` 改成 `    return 6 * psi\n`（MFU 不算 attention 那一项）：`1 failed`
31. `    return 6 * psi + 12 * L * s * h\n` 改成 `    return 6 * psi + 6 * L * s * h\n`（attention 按因果一半）：`1 failed`
32. `    return achieved / (gpus * Fraction(peak))` 改成 `    return achieved * Fraction(4, 3) / (gpus * Fraction(peak))`（把 HFU 的 4/3 乘进 MFU）：`1 failed`
33. `    return achieved / (gpus * Fraction(peak))` 改成 `    return achieved / Fraction(peak)`（不除以卡数）：`1 failed`
34. `    calls = 6 if recompute == 'full' else 4` 改成 `    calls = 4`（整层重算也是 4 次 all-reduce）：`2 failed`
35. `calls * Fraction(2 * (t - 1), t) * bsh * nbytes  # @hl:tp` 改成 `calls * 2 * bsh * nbytes  # @hl:tp`（张量并行不乘 ring 的 (t − 1)/t）：`3 failed`
36. `    tp = m * Fraction(L, p) * calls` 改成 `    tp = m * L * calls`（张量并行按全部 L 层）：`3 failed`
37. `    times = 2 if zero <= 1 else (m + 1 if zero == 2 else 3 * m)` 改成 `    times = 2 if zero <= 2 else (m + 1 if zero == 2 else 3 * m)`（ZeRO-2 按 DDP 算）：`2 failed`
38. `    times = 2 if zero <= 1 else (m + 1 if zero == 2 else 3 * m)` 改成 `    times = 2 if zero <= 1 else (m + 1 if zero == 2 else 3)`（ZeRO-3 一步只 3Ψ）：`2 failed`
39. `    dp = times * Fraction(n_dp - 1, n_dp) * Fraction(psi, t * p) * nbytes  # @hl:dp` 改成 `    dp = times * Fraction(psi, t * p) * nbytes  # @hl:dp`（数据并行不乘 ring 的因子）：`2 failed`
40. `    dp = times * Fraction(n_dp - 1, n_dp) * Fraction(psi, t * p) * nbytes  # @hl:dp` 改成 `    dp = times * Fraction(n_dp - 1, n_dp) * psi * nbytes  # @hl:dp`（数据并行按全部参数）：`2 failed`
41. `    pp = m * Fraction(bsh, t) * nbytes if p > 1 else Fraction(0)  # @hl:pp` 改成 `    pp = m * bsh * nbytes if p > 1 else Fraction(0)  # @hl:pp`（流水线不按 1/t 传）：`2 failed`
42. `    pp = m * Fraction(bsh, t) * nbytes if p > 1 else Fraction(0)  # @hl:pp` 改成 `    pp = m * Fraction(bsh, t) * nbytes  # @hl:pp`（p = 1 时也算流水线通信）：`2 failed`
43. `def comm_bytes(psi, s, b, h, L, t, p, n_dp, m, zero, recompute='none', nbytes=2):` 改成 `def comm_bytes(psi, s, b, h, L, t, p, n_dp, m, zero, recompute='none', nbytes=4):`（默认按 FP32 传）：`2 failed`
44. `    for t in range(1, gpus_per_node + 1):` 改成 `    for t in range(1, gpus_per_node):`（不试 t 等于一个节点的卡数）：`1 failed`
45. `        for p in range(1, L + 1):` 改成 `        for p in range(1, L):`（不试 p 等于层数）：`1 failed`
46. `            total = sum(model_state_bytes(psi, t, p, n_dp, zero).values()) + act` 改成 `            total = sum(model_state_bytes(psi, t, p, n_dp, zero).values())`（放不放得下不算激活）：`1 failed`
47. `    _check_pos_real('the memory per GPU', hbm)` 改成 `    pass`（不查显存）：`1 failed`
48. `    if not (_int(x) and x > 0):` 改成 `    if not (_int(x) and x >= 0):`（正整数的守卫收 0）：`9 failed`
49. `    return _num(x) and math.isfinite(x) and x == int(x)` 改成 `    return _num(x) and x == int(x)`（正整数的守卫遇到无穷大时报的不是 ValueError）：`9 failed`
50. `    return isinstance(x, numbers.Real) and not isinstance(x, bool)` 改成 `    return isinstance(x, numbers.Real)`（守卫收 True）：`9 failed`
51. `zero in (0, 1, 2, 3)):\n        raise ValueError(f'the ZeRO stage is 0, 1, 2 or 3, got {_js(zero)}')` 改成 `zero in (0, 1, 2, 3, 4)):\n        raise ValueError(f'the ZeRO stage is 0, 1, 2 or 3, got {_js(zero)}')`（ZeRO 的级收 4）：`2 failed`
52. `    if not (isinstance(recompute, str) and recompute in RECOMPUTES):` 改成 `    if not (recompute in RECOMPUTES or recompute == 1):`（重算的守卫收 1）：`1 failed`
53. `    if not (_num(x) and 0 < x < math.inf):` 改成 `    if not (_num(x) and 0 < x):`（有限的正数的守卫收无穷大）：`1 failed`
54. `    if not (_num(x) and 0 < x < math.inf):` 改成 `    if not (_num(x) and 0 <= x < math.inf):`（有限的正数的守卫收 0）：`2 failed`
55. `pv = _js(p * v)` 改成 `pv = _js(p)`（错误信息里的 p·v 写成 p）：`1 failed`
56. `        return 'Infinity' if x > 0 else '-Infinity'` 改成 `        return 'inf' if x > 0 else '-inf'`（_js 打印 Python 的 inf）：`1 failed`
57. `    if k <= n <= 21:` 改成 `    if k <= n <= 20:`（_js 在 1e21 前一位就换成指数）：`1 failed`
58. `    elif -6 < n <= 0:` 改成 `    elif -7 < n <= 0:`（_js 把 1e-7 写成小数）：`1 failed`
59. `        return 'true' if x else 'false'` 改成 `        return 'True' if x else 'False'`（_js 打印 Python 的 True）：`1 failed`
60. `    if a % t != 0:\n        raise ValueError(f't must divide the heads a = {a}, got t = {_js(t)}')` 改成 `    if a % t != 0 and t > 8:\n        raise ValueError(f't must divide the heads a = {a}, got t = {_js(t)}')`（图的孪生收 t 不整除头数）：`1 failed`
61. `    if FIG_BATCH % (n * b) != 0:` 改成 `    if FIG_BATCH % (2 * n * b) != 0:`（图的孪生拒收 N_DP = 256）：`1 failed`
62. `    if t * p * n != FIG_GPUS:` 改成 `    if t * p * n > FIG_GPUS:`（图的孪生收不到 64 张卡）：`1 failed`
63. `    return FIG_BATCH / (n * FIG_SHAPE['b'])` 改成 `    return FIG_BATCH / FIG_SHAPE['b']`（图的 m 不除以 N_DP）：`3 failed`
64. `        return 2 * sbh\n` 改成 `        return 2 * sbh / t\n`（图的整层重算也除以 t）：`1 failed`
65. `    return (34 * sbh + (5 * a * s * s * b if r == 'none' else 0)) / t` 改成 `    return 34 * sbh + (5 * a * s * s * b if r == 'none' else 0) / t`（图的 34sbh 不除以 t）：`2 failed`
66. `    return (L / p) * min(m, p)` 改成 `    return L / p`（图的第一级按 L/p 层）：`2 failed`
67. `    return {st: (BYTES[st] * g) / (n if z >= SHARDED_FROM[st] else 1)` 改成 `    return {st: (BYTES[st] * g) / (n * t * p if z >= SHARDED_FROM[st] else 1)`（图的 ZeRO 除数是 N_DP·t·p）：`2 failed`
68. `SHARDED_FROM = {'optim': 1, 'grad': 2, 'param': 3}` 改成 `SHARDED_FROM = {'optim': 1, 'grad': 3, 'param': 3}`（ZeRO-2 不切梯度（图的孪生））：`2 failed`
69. `        return (1 + s / (3 * h)) / (1 + s / (6 * h))` 改成 `        return 1 + s / (6 * h)`（图的选择性重算按近似）：`3 failed`
70. `    return 4 / 3\n` 改成 `    return 5 / 4\n`（图的整层重算按 1.25）：`3 failed`
71. `    return (p - 1) / (m + p - 1)\n` 改成 `    return (p - 1) / m\n`（图的 bubble 按理想时间）：`2 failed`
72. `    tp = m * (L / p) * (6 if r == 'full' else 4)` 改成 `    tp = m * (L / p) * 4`（图的整层重算也是 4 次）：`1 failed`
73. `    pp = ((m * bsh) / t) * 2 if p > 1 else 0` 改成 `    pp = (m * bsh) * 2 if p > 1 else 0`（图的流水线不除以 t）：`2 failed`
74. `    times = 2 if z <= 1 else (m + 1 if z == 2 else 3 * m)\n    dp = times * ((n - 1) / n)` 改成 `    times = 2 if z <= 1 else (m if z == 2 else 3 * m)\n    dp = times * ((n - 1) / n)`（图的 ZeRO-2 少一次 all-gather）：`1 failed`
75. `    q = d.quantize(decimal.Decimal(1).scaleb(e - 2), rounding=decimal.ROUND_HALF_UP)` 改成 `    q = d.quantize(decimal.Decimal(1).scaleb(e - 2), rounding=decimal.ROUND_HALF_EVEN)`（toPrecision 按银行家舍入）：`1 failed`
76. `    if q.adjusted() > e:\n` 改成 `    if q.adjusted() > e + 1:\n`（进位到下一个 10 的幂时多留一位）：`1 failed`
77. `    if i < 2 and float(_to_precision3(x / units[i][0])) >= 1000:` 改成 `    if i < 2 and float(_to_precision3(x / units[i][0])) > 1000:`（999.5 MB 不进成 1.00 GB）：`1 failed`
78. `    if not (_num(x) and 1e6 <= x < 999.5e12):` 改成 `    if not (_num(x) and 1e6 <= x <= 999.5e12):`（字节数收 999.5e12）：`1 failed`
79. `    if not (_num(x) and 1e6 <= x < 999.5e12):` 改成 `    if not (_num(x) and 1e5 <= x < 999.5e12):`（字节数收 1e5）：`1 failed`
80. `    if not (_num(r) and 1e-8 <= r <= 1):` 改成 `    if not (_num(r) and 1e-8 <= r < 1):`（比例拒收 1）：`3 failed`
81. `    if not (_num(r) and 1e-8 <= r <= 1):` 改成 `    if not (_num(r) and 1e-9 <= r <= 1):`（比例收 1e-9）：`1 failed`
82. `    return f'{_to_precision3(x / units[i][0])}\u00a0{units[i][1]}'` 改成 `    return f'{_to_precision3(x / units[i][0])} {units[i][1]}'`（数和单位之间用普通空格）：`3 failed`
83. `        'fit': '放得下' if mem['total'] <= FIG_HBM else '放不下',` 改成 `        'fit': '放得下' if mem['total'] < 70e9 else '放不下',`（放得下按 70 GB）：`2 failed`
84. `        **{k: figure_pct(time[k]) for k in ('bubble', 'recomp', 'compute')},` 改成 `        **{k: figure_pct(time[j]) for k, j in zip(('bubble', 'recomp', 'compute'), ('recomp', 'bubble', 'compute'))},`（bubble 和重算的读数对调）：`2 failed`
85. `        **{k: figure_fmt(comm[k]) for k in ('tp', 'dp', 'pp')},` 改成 `        **{k: figure_fmt(comm[j]) for k, j in zip(('tp', 'dp', 'pp'), ('dp', 'tp', 'pp'))},`（张量并行和数据并行的读数对调）：`2 failed`
86. `    if not (_int(ci) and 0 <= ci < len(FIG_CONFIGS)):` 改成 `    if not (_int(ci) and 0 <= ci <= len(FIG_CONFIGS)):`（配置的档收 5）：`1 failed`
87. `    if not (_int(z) and 0 <= z < len(FIG_ZERO_NAMES)):` 改成 `    if not (_int(z) and -1 <= z < len(FIG_ZERO_NAMES)):`（ZeRO 的档收 −1）：`1 failed`
88. `FIG_RECOMP_NAMES = {'none': '不重算', 'sel': '选择性重算', 'full': '整层重算'}` 改成 `FIG_RECOMP_NAMES = {'none': '不重算', 'sel': '整层重算', 'full': '选择性重算'}`（两种重算的名字对调）：`1 failed`
89. `FIG_HBM = 80e9` 改成 `FIG_HBM = 80 * 2**30`（80 GB 按 GiB）：`1 failed`
90. `FIG_CONFIGS = ((1, 1, 64), (8, 1, 8), (4, 2, 8), (1, 8, 8), (8, 8, 1))` 改成 `FIG_CONFIGS = ((1, 1, 64), (8, 1, 8), (2, 4, 8), (1, 8, 8), (8, 8, 1))`（第三档换成 2 × 4 × 8）：`2 failed`

前面是可行条件每一条、模型状态的除数、一层激活的每一项、第一级存几层、bubble 和 HFU/MFU 的几种错（brief 点名的：ZeRO 除以 $N_{\text{DP}}tp$、序列并行时激活不除以 $t$、第一级按每级除以 $p$ 算、bubble 的 $m$ 或 $p - 1$ 错、$m$ 错、4/3 用在不重算上、不可行的配置被接受）；中间是 MFU、通信和 `fitting_configs`；后面是守卫的两侧和错误信息、图的孪生的守卫、格式和舍入、`_js` 的写法。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/parallelism-planning.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'distributed/parallelism-planning/';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const TITLE = '「并行策略怎么定：显存估算、MFU 与 3D / 4D 并行的组合」那一页';
const SLIDERS = ['配置 t × p × N_DP', 'ZeRO', '重算'] as const;
const WINDOW = ['2609.14306', '2611.08660', '10.1145/3839112'] as const;
const KEYS = ['param', 'grad', 'optim', 'act', 'compute', 'recomp', 'bubble'] as const;
const ALL_KEYS = [...KEYS, 'tp', 'dp', 'pp'] as const;
const ANN = 'annotation[encoding="application/x-tex"]';
/** 每个 key 在解法里的那一行（去掉行尾的 @hl 标记） */
const LINES = {
  param: "param = BYTES['param'] * share / (n_dp if zero >= 3 else 1)",
  grad: "grad = BYTES['grad'] * share / (n_dp if zero >= 2 else 1)",
  optim: "optim = BYTES['optim'] * share / (n_dp if zero >= 1 else 1)",
  act: 'return Fraction(34 * s * b * h + score, t)',
  compute: 'compute = (1 - bubble) / hfu_over_mfu(s, h, recompute)',
  recomp: 'return (1 + Fraction(s, 3 * h)) / (1 + Fraction(s, 6 * h))',
  bubble: 'return Fraction(p - 1, v * m + p - 1)',
  tp: 'tp = m * Fraction(L, p) * calls * Fraction(2 * (t - 1), t) * bsh * nbytes',
  dp: 'dp = times * Fraction(n_dp - 1, n_dp) * Fraction(psi, t * p) * nbytes',
  pp: 'pp = m * Fraction(bsh, t) * nbytes if p > 1 else Fraction(0)',
} as const;

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, name: string) => fig.getByRole('slider', { name, exact: true });
const READS = ['param', 'grad', 'optim', 'act', 'total', 'fit', 'm', 'bubble', 'recomp', 'compute', 'tp', 'dp', 'pp'] as const;
/** 读数里数和单位之间是不断行的空格，换成普通空格再比 */
const reads = (fig: Locator) => Promise.all(READS.map(async (k) => (await fig.locator(`[data-v="${k}"]`).textContent())?.replaceAll('\u00a0', ' ')));
/** KaTeX 的公式：按源码找 */
const tex = (loc: Locator, s: string) => expect(loc.locator(ANN, { hasText: s }), s).not.toHaveCount(0);

/** 滑块先到最左边，再往右走 n 档 */
async function to(fig: Locator, name: string, n: number) {
  await slider(fig, name).press('Home');
  for (let i = 0; i < n; i++) await slider(fig, name).press('ArrowRight');
}
async function set(fig: Locator, c: number, z: number, r: number) {
  await to(fig, SLIDERS[0], c);
  await to(fig, SLIDERS[1], z);
  await to(fig, SLIDERS[2], r);
}

/** 三个取值都在自己的格子里、只占一行（「1 × 1 × 64」最宽） */
async function inside(fig: Locator, at: string) {
  const vals = fig.locator('.viz-slider__value');
  const over = await vals.evaluateAll((els) => els.map((el) => el.scrollWidth - el.clientWidth));
  expect(over, at).toHaveLength(3);
  for (const o of over) expect(o, `${at}: value inside its column`).toBeLessThanOrEqual(0);
  const lines = await vals.evaluateAll((els) => els.map((el) => el.getBoundingClientRect().height / parseFloat(getComputedStyle(el).fontSize)));
  for (const h of lines) expect(h, `${at}: one line`).toBeLessThan(2);
}

/** 设定（配置、ZeRO、重算的序号）、三个滑块的取值和十三个读数：正文、计算题、对比题说到的设定和几个两头 */
const AT = [
  [1, 1, 1, '8 × 1 × 8', 'ZeRO-1', '选择性重算', ['17.5 GB', '17.5 GB', '13.1 GB', '11.4 GB', '59.5 GB', '放得下', '32', '0', '7.14%', '92.9%', '1.20 TB', '30.6 GB', '0']],
  [0, 0, 0, '1 × 1 × 64', 'DDP', '不重算', ['140 GB', '140 GB', '840 GB', '521 GB', '1.64 TB', '放不下', '4', '0', '0', '100%', '0', '276 GB', '0']],
  [0, 3, 2, '1 × 1 × 64', 'ZeRO-3', '整层重算', ['2.19 GB', '2.19 GB', '13.1 GB', '5.37 GB', '22.9 GB', '放得下', '4', '0', '25.0%', '75.0%', '0', '1.65 TB', '0']],
  [0, 3, 1, '1 × 1 × 64', 'ZeRO-3', '选择性重算', ['2.19 GB', '2.19 GB', '13.1 GB', '91.3 GB', '109 GB', '放不下', '4', '0', '7.14%', '92.9%', '0', '1.65 TB', '0']],
  [3, 1, 1, '1 × 8 × 8', 'ZeRO-1', '选择性重算', ['17.5 GB', '17.5 GB', '13.1 GB', '91.3 GB', '139 GB', '放不下', '32', '17.9%', '5.86%', '76.2%', '0', '30.6 GB', '2.15 GB']],
  [3, 1, 2, '1 × 8 × 8', 'ZeRO-1', '整层重算', ['17.5 GB', '17.5 GB', '13.1 GB', '5.37 GB', '53.5 GB', '放得下', '32', '17.9%', '20.5%', '61.5%', '0', '30.6 GB', '2.15 GB']],
  [2, 1, 1, '4 × 2 × 8', 'ZeRO-1', '选择性重算', ['17.5 GB', '17.5 GB', '13.1 GB', '22.8 GB', '70.9 GB', '放得下', '32', '3.03%', '6.93%', '90.0%', '515 GB', '30.6 GB', '537 MB']],
  [2, 3, 0, '4 × 2 × 8', 'ZeRO-3', '不重算', ['2.19 GB', '2.19 GB', '13.1 GB', '130 GB', '148 GB', '放不下', '32', '3.03%', '0', '97.0%', '515 GB', '1.47 TB', '537 MB']],
  [4, 0, 0, '8 × 8 × 1', 'DDP', '不重算', ['2.19 GB', '2.19 GB', '13.1 GB', '65.1 GB', '82.6 GB', '放不下', '256', '2.66%', '0', '97.3%', '1.20 TB', '0', '2.15 GB']],
  [4, 3, 0, '8 × 8 × 1', 'ZeRO-3', '不重算', ['2.19 GB', '2.19 GB', '13.1 GB', '65.1 GB', '82.6 GB', '放不下', '256', '2.66%', '0', '97.3%', '1.20 TB', '0', '2.15 GB']],
  [1, 1, 0, '8 × 1 × 8', 'ZeRO-1', '不重算', ['17.5 GB', '17.5 GB', '13.1 GB', '65.1 GB', '113 GB', '放不下', '32', '0', '0', '100%', '1.20 TB', '30.6 GB', '0']],
  [1, 3, 1, '8 × 1 × 8', 'ZeRO-3', '选择性重算', ['2.19 GB', '2.19 GB', '13.1 GB', '11.4 GB', '28.9 GB', '放得下', '32', '0', '7.14%', '92.9%', '1.20 TB', '1.47 TB', '0']],
  [1, 0, 2, '8 × 1 × 8', 'DDP', '整层重算', ['17.5 GB', '17.5 GB', '105 GB', '5.37 GB', '145 GB', '放不下', '32', '0', '25.0%', '75.0%', '1.80 TB', '30.6 GB', '0']],
] as const;
const RECOMP = ['none', 'sel', 'full'] as const;

test('every slider track is wider than 100px, every name and value fits, and the settings the page cites give the readouts, aria-label and data attributes', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.ppx');
  for (const name of SLIDERS) {
    expect((await slider(fig, name).boundingBox())!.width, name).toBeGreaterThan(100);
    expect((await fig.locator('.viz-slider__label span', { hasText: new RegExp(`^${name}$`) }).boundingBox())!.height, name).toBeLessThan(30);
  }
  let first = true;
  for (const [c, z, r, cfg, zero, re, want] of AT) {
    const tag = `${c}${z}${r}`;
    // 第一行是初值，不拖滑块
    if (!first) await set(fig, c, z, r);
    first = false;
    for (const [i, v] of [cfg, zero, re].entries()) await expect(slider(fig, SLIDERS[i]), tag).toHaveAttribute('aria-valuetext', v);
    const [t, p, n] = cfg.split(' × ');
    for (const [a, v] of [['data-t', t], ['data-p', p], ['data-ndp', n], ['data-m', want[6]], ['data-zero', String(z)], ['data-recomp', RECOMP[r]], ['data-fit', want[5] === '放得下' ? '1' : '0']] as const)
      await expect(box, `${tag} ${a}`).toHaveAttribute(a, v);
    expect(await reads(fig), tag).toEqual(want);
    const nb = (s: string) => s.replaceAll(' GB', '\u00a0GB').replaceAll(' TB', '\u00a0TB').replaceAll(' MB', '\u00a0MB');
    const [, , , , total, fit, m, bubble, recomp, compute, tp, dp, pp] = want.map(nb);
    await expect(box.locator('svg.viz-svg'), tag).toHaveAttribute(
      'aria-label',
      `并行配置 t × p × N_DP = ${cfg}（m = ${m}）、${zero}、${re}：每张卡显存 ${total}，80\u00a0GB 的卡${fit}；bubble ${bubble}，重算 ${recomp}，MFU 上限 ${compute}（示意）；每张卡每步发张量并行 ${tp}、数据并行 ${dp}，流水线相邻两级之间每个方向 ${pp}`,
    );
    await expect(fig.locator('text.ppx__total'), tag).toHaveText(total.replaceAll('\u00a0', ' '));
    await inside(fig, tag);
  }
  // 读数行逐字核对（toHaveText 会把不断行的空格折成普通的空格，这里用 textContent）：最后一个设定 8 × 1 × 8、DDP、整层重算
  expect(await fig.locator('.ppx__row-read').evaluateAll((els) => els.map((e) => e.textContent))).toEqual([
    '参数（BF16，每个 2 字节）：17.5\u00a0GB',
    '梯度（BF16，每个 2 字节）：17.5\u00a0GB',
    '优化器状态（FP32 的主参数和 Adam 的两个矩，每个参数 12 字节）：105\u00a0GB',
    '激活（1F1B 的第一级存 min(m, p) 个 micro-batch，每个 L/p 层）：5.37\u00a0GB',
    '每张卡合计 145\u00a0GB，80\u00a0GB 的卡放不下',
    'bubble（1F1B 的 (p − 1)/(m + p − 1)，m = 256/N_DP = 32）：0',
    '重算多做的前向（占一步）：25.0%',
    'MFU 上限（示意，只扣 bubble 和重算）：75.0%',
    '张量并行：每张卡每步发 1.80\u00a0TB',
    '数据并行：每张卡每步发 30.6\u00a0GB',
    '流水线：相邻两级之间每个方向每步传 0',
  ]);
  // 滑块的两头
  await set(fig, 4, 3, 2);
  for (const [i, v] of ['8 × 8 × 1', 'ZeRO-3', '整层重算'].entries()) await expect(slider(fig, SLIDERS[i])).toHaveAttribute('aria-valuetext', v);
  await inside(fig, 'ends');
  expect(errors).toEqual([]);
});

/** 指着一个元素的中心（一段看得见的颜色、一块接指针的矩形或一个小格）：那里最上面的是同一个 key 的接指针的矩形或小格 */
async function pointAt(page: Page, hit: Locator, mobile: boolean) {
  await hit.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  const b = (await hit.boundingBox())!;
  const xy = { x: b.x + b.width / 2, y: b.y + b.height / 2 };
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy)).toMatch(/^ppx__(hit|slot)$/);
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.closest('[data-hl]')?.getAttribute('data-hl'), xy)).toBe(await hit.evaluate((el) => el.closest('[data-hl]')!.getAttribute('data-hl')));
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}
const hitOf = (fig: Locator, key: string) => fig.locator(`.ppx__set--${key} rect.ppx__hit`);
const slotOf = (fig: Locator, key: string) => fig.locator(`.ppx__set--${key} rect.ppx__slot`);

test('each readout row lights its group and its code line, and pointing at every segment and slot lights its row', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  // 七个 key 在图里挂一组（条里的那一段、它的小格和色块、它们接指针的矩形）、一行读数和解法里的一行；tp、dp、pp 只有读数和代码行，合计那一行没有 key
  for (const key of ALL_KEYS) {
    const fig = await open(page);
    // bubble 在初值的配置里是 0，不画；换到 4 × 2 × 8
    if (key === 'bubble') await set(fig, 2, 1, 1);
    const row = fig.locator(`.ppx__row-read[data-hl="${key}"]`);
    await row.scrollIntoViewIfNeeded();
    await point(row, mobile);
    const inFig = (KEYS as readonly string[]).includes(key);
    if (inFig) await expect(fig.locator(`.ppx__set--${key}`), key).toHaveAttribute('data-hl-on', '');
    await expect(fig.locator('[data-hl-on]'), key).toHaveCount(inFig ? 2 : 1);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(inFig ? 3 : 2);
    await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`), key).toContainText(LINES[key]);
    for (const p of KEYS) await expect(fig.locator(`.ppx__pair--${p}`), `${key} ${p}`).toHaveCSS('opacity', p === key ? '1' : '0.25');
  }
  const fig = await open(page);
  const lit = fig.locator('.ppx__row-read[data-hl-on]');
  // 初值下指着两根条上看得见的每一段（接指针的矩形正好盖住它自己那一段），再按同样的次序指着条右边的小格（8 宽）；触屏上再点一次同一个 key 会取消，所以相邻两次指的 key 都不一样
  const order = ['param', 'grad', 'optim', 'act', 'compute', 'recomp'] as const;
  for (const [where, at] of [['hit', hitOf], ['slot', slotOf]] as const)
    for (const key of order) {
      await pointAt(page, at(fig, key), mobile);
      await expect(lit, `${where} ${key}`).toHaveAttribute('data-hl', key);
      await expect(lit, `${where} ${key}`).toHaveCount(1);
    }
  // 4 × 2 × 8：bubble 是 3.03%，那一段很窄，指它自己的矩形和它的小格都点亮 bubble
  await set(fig, 2, 1, 1);
  for (const [key, at] of [['bubble', hitOf], ['compute', slotOf], ['bubble', slotOf]] as const) {
    await pointAt(page, at(fig, key), mobile);
    await expect(lit, key).toHaveAttribute('data-hl', key);
    await expect(lit, key).toHaveCount(1);
  }
  if (mobile) {
    // 触屏上再点一次同一组取消
    const b = (await slotOf(fig, 'bubble').boundingBox())!;
    await page.touchscreen.tap(b.x + b.width / 2, b.y + b.height / 2);
    await expect(lit).toHaveCount(0);
  }
  // 1 × 1 × 64、DDP、不重算：显存超出 160 GB 的部分不画，参数和梯度的段还在，激活那一段被截掉，只在小格里指得到
  await set(fig, 0, 0, 0);
  await expect(fig.locator('.ppx__set--act rect.ppx__seg')).toHaveCount(0);
  await pointAt(page, slotOf(fig, 'act'), mobile);
  await expect(lit).toHaveAttribute('data-hl', 'act');
  // 代码的一行也点亮图里的那一组
  await set(fig, 1, 1, 1);
  await point(page.locator(`${CODE} .ac__ln[data-hl="optim"] span`).first(), mobile);
  await expect(fig.locator('.ppx__set--optim')).toHaveAttribute('data-hl-on', '');
  // 看得见的段、色块、图例、轴和字都不接指针，接指针的矩形接
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  for (const sel of ['rect.ppx__seg', 'rect.ppx__chip', 'rect.ppx__swatch', 'line.ppx__axis', 'line.ppx__cap', 'text.ppx__name', 'text.ppx__title', 'text.ppx__total', 'text.ppx__tick'])
    expect(await pe(fig.locator(sel).first()), sel).toBe('none');
  await expect(fig.locator('rect.ppx__hit').first()).toHaveCSS('pointer-events', 'all');
  await expect(fig.locator('rect.ppx__slot').first()).toHaveCSS('pointer-events', 'all');
  // 初值没有 bubble：那一段、它的小格、色块和接指针的矩形都不画
  for (const r of ['rect.ppx__hit', 'rect.ppx__seg', 'rect.ppx__slot', 'rect.ppx__chip']) await expect(fig.locator(`.ppx__set--bubble ${r}`), r).toHaveCount(0);
});

test('the segments take their colours, the hit rects stay clear, and pointing lights a segment in --link-hl in both themes', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'fillOpacity' | 'strokeWidth' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const CLEAR = 'rgba(0, 0, 0, 0)';
  for (const scheme of ['dark', 'light'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    const fig = await open(page);
    await set(fig, 2, 1, 1);
    const tok = (t: string) => tokenColor(page, t);
    const [accent, latent, ok, muted, surface, hl] = await Promise.all(['--accent', '--viz-latent', '--ok', '--viz-muted', '--surface', '--link-hl'].map(tok));
    for (const c of [accent, latent, ok, muted]) expect(hl, scheme).not.toBe(c);
    const COLOR = { param: accent, grad: ok, optim: latent, act: muted, compute: accent, recomp: latent, bubble: muted } as const;
    const OPACITY = { param: '1', grad: '1', optim: '0.55', act: '1', compute: '1', recomp: '0.55', bubble: '0.4' } as const;
    const seg = (k: keyof typeof COLOR) => fig.locator(`.ppx__set--${k} rect.ppx__seg`);
    const chip = (k: keyof typeof COLOR) => fig.locator(`.ppx__set--${k} rect.ppx__chip`);
    for (const k of KEYS) {
      expect([await style(seg(k), 'fill'), await style(seg(k), 'fillOpacity'), await style(seg(k), 'stroke')], `${scheme} ${k}`).toEqual([COLOR[k], OPACITY[k], surface]);
      expect([await style(chip(k), 'fill'), await style(chip(k), 'fillOpacity'), await style(chip(k), 'stroke')], `${scheme} ${k} chip`).toEqual([COLOR[k], OPACITY[k], surface]);
      const sw = fig.locator(`.ppx__pair--${k} rect.ppx__swatch`);
      expect([await style(sw, 'fill'), await style(sw, 'fillOpacity')], `${scheme} ${k} swatch`).toEqual([COLOR[k], OPACITY[k]]);
    }
    await expect(fig.locator('.ppx__key text')).toHaveText(['参数', '梯度', '优化器状态', '激活', '计算（MFU 上限）', '重算多做的前向', 'bubble']);
    expect(await style(fig.locator('[data-v="total"]'), 'color'), scheme).toBe(accent);
    const row = (key: string) => fig.locator(`.ppx__row-read[data-hl="${key}"]`);
    for (const k of ALL_KEYS) await expect(row(k), scheme).toHaveCSS('background-color', CLEAR);
    const pairs = (on: string | null) => Promise.all(KEYS.map((p) => expect(fig.locator(`.ppx__pair--${p}`), `${scheme} ${on} ${p}`).toHaveCSS('opacity', on === null || p === on ? '1' : '0.25')));
    await pairs(null);
    // 真的用指针指着 bubble 那一段：段和小格里的色块描 2px 的 --link-hl，填色不变；接指针的矩形点亮时也是透明、不描边、描边宽 0；图例的色块不描边
    for (const [k, other] of [['bubble', 'recomp'], ['optim', 'grad']] as const) {
      await pointAt(page, hitOf(fig, k), mobile);
      for (const r of [seg(k), chip(k)]) {
        await expect(r, `${scheme} ${k}`).toHaveCSS('stroke', hl);
        await expect(r, `${scheme} ${k}`).toHaveCSS('stroke-width', '2px');
      }
      expect(await style(seg(k), 'fill'), scheme).toBe(COLOR[k]);
      for (const r of [hitOf(fig, k), slotOf(fig, k), hitOf(fig, other), slotOf(fig, other)]) {
        await expect(r, `${scheme} ${k}`).toHaveCSS('stroke', 'none');
        await expect(r, `${scheme} ${k}`).toHaveCSS('stroke-width', '0px');
        await expect(r, `${scheme} ${k}`).toHaveCSS('fill', CLEAR);
      }
      expect(await style(seg(other), 'stroke'), scheme).toBe(surface);
      expect(await style(fig.locator(`.ppx__pair--${k} rect.ppx__swatch`), 'stroke'), scheme).toBe(surface);
      await expect(row(k), scheme).not.toHaveCSS('background-color', CLEAR);
      await expect(row(other), scheme).toHaveCSS('background-color', CLEAR);
      await pairs(k);
    }
  }
});

/** 出了画板的字、压在一起的字、压在接指针的矩形上的合计 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.ppx svg').evaluate((svg: SVGSVGElement) => {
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
    for (const t of svg.querySelectorAll<SVGTextElement>('text.ppx__total')) {
      const b = t.getBBox();
      for (const r of svg.querySelectorAll<SVGRectElement>('rect.ppx__hit, rect.ppx__slot, rect.ppx__seg')) {
        const c = r.getBBox();
        if (b.x < c.x + c.width && c.x < b.x + b.width && b.y < c.y + c.height && c.y < b.y + b.height) out.push(`${t.textContent} 压住矩形`);
      }
    }
    return out;
  });
}

test('the figure fits, the bars and axes carry their labels, and no label leaves the board or covers another', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  await expect(fig.locator('text.ppx__title')).toHaveText(['每张卡的显存（虚线是 80 GB）', '一步的时间（示意：只扣 bubble 和重算）']);
  await expect(fig.locator('text.ppx__tick')).toHaveText(['0', '40 GB', '80 GB', '120 GB', '160 GB', '0', '25%', '50%', '75%', '100%']);
  for (const t of ['示意：一个 GPT 式的 70B 模型（Ψ = 7 × 10¹⁰ 个参数，隐藏维度 8,192、64 个头、80 层，不是 Llama 2 70B 的 GQA 和 SwiGLU），序列长度 4,096，micro-batch b = 1，64 张 80 GB 的卡，全局 batch 256 条序列', '这五种配置都是 80 层的量', '显存超出 160 GB 的部分不画，合计写在右边', '没算通信和掉队，所以计算那一段只是 MFU 的上限', '每根条右边的小色块按条里从左往右的顺序各对应一段，窄的段、画不下的段也可以指着它的色块。'])
    await expect(fig.locator('.ppx__note'), t).toContainText(t);
  for (const [c, z, r] of [[1, 1, 1], [0, 0, 0], [0, 3, 2], [3, 1, 1], [2, 1, 1], [4, 0, 0], [4, 3, 2], [3, 0, 0]] as const) {
    await set(fig, c, z, r);
    expect(await stray(fig), `${c}${z}${r}`).toEqual([]);
  }
  await expectFiguresFit(page);
});

test('the code is the optional solution of the page, the page has six questions and no 手撕 question, and every number in the answers is there', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/distributed/parallel_plan.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def feasible(gpus, t, p, n_dp, a, h, L, batch, b=1):');
  for (const t of ['tp_ok = a % t == 0 and 4 * h % t == 0', 'share = Fraction(psi, t * p)', "if recompute == 'full':", 'return Fraction(min(v * m, v * p + p - 1) * L, p * v)', 'return 6 * psi + 12 * L * s * h', 'calls = 6 if recompute == \'full\' else 4', 'times = 2 if zero <= 1 else (m + 1 if zero == 2 else 3 * m)', 'n_dp = gpus // (t * p)', 'out.append((t, p, n_dp, total))'])
    await expect(code, t).toContainText(t);
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(12);
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  expect(await code.locator('.ac__ln[data-hl]').evaluateAll((els) => els.map((el) => el.getAttribute('data-hl')))).toEqual(['param', 'grad', 'optim', 'act', 'bubble', 'recomp', 'compute', 'tp', 'dp', 'pp']);
  for (const t of ['def figure_readouts', 'def figure_memory', 'def _js', 'def _num', 'def _int', 'def _check_pos_ints', 'def _check_pos_real', 'def _check_zero', 'def _check_recompute', 'def _check_pmv', 'NAMES = {', 'BYTES = {', 'FIG_CONFIGS'])
    await expect(code, t).not.toContainText(t);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  for (const [type, n] of [['概念', 2], ['计算', 2], ['对比', 1], ['开放', 1], ['手撕', 0]] as const) await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  expect(await page.locator('#interview .qi').evaluateAll((els) => els.map((el) => el.getAttribute('data-qid')))).toEqual(['parplan-memory-calc', 'parplan-mfu-calc', 'parplan-batch-bubble', 'parplan-mfu-loss', 'parplan-compare', 'parplan-order']);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  const q = (id: string) => page.locator(`#interview .qi[data-qid="parplan-${id}"]`);
  const has = async (loc: Locator, texts: readonly string[], maths: readonly string[]) => {
    for (const s of texts) await expect(loc, s).toContainText(s);
    for (const s of maths) await tex(loc, s);
  };
  const cmp = q('compare');
  await expect(cmp.locator('.qi__fig')).toHaveCount(1);
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  // 每一条答案里的数钉在它自己的那一条上
  const item = (loc: Locator, label: string) => loc.locator('.answer__body li').filter({ hasText: new RegExp(`^${label.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}`) });
  for (const [label, texts, maths] of [
    ['在图上看。', ['示意：ZeRO 拖到 ZeRO-1、重算拖到选择性重算，配置依次拖到 8 × 1 × 8、4 × 2 × 8 和 1 × 8 × 8。', '每张卡的合计是 59.5 GB、70.9 GB、139 GB，最后一种放不下；激活是 11.4 GB、22.8 GB、91.3 GB，模型状态三种都是 48.1 GB。', 'bubble 是 0、3.03%、17.9%，MFU 的上限是 92.9%、90.0%、76.2%。', '张量并行每张卡每步发 1.20 TB、515 GB、0，数据并行三种都是 30.6 GB，流水线相邻两级之间每个方向 0、537 MB、2.15 GB。'], []],
    ['8 × 1 × 8。', ['没有流水线，也就没有 bubble，激活最小', '4 次 all-reduce，每张卡每步 1.20 TB，要走节点内的 NVLink', '2104.04473 v5 §5.4.1', '张量并行的度等于一个节点的卡数（8）时最快'], []],
    ['4 × 2 × 8。', ['第一级存 2 个 micro-batch、每个 40 层，还是 80 层的量', '激活翻倍', '张量并行的通信降到 8 × 1 × 8 的 3/7（每张卡 40 层而不是 80 层', '是 3/2 而不是 7/4），级间每个方向传 537 MB，可以跨节点'], ['1/33 = 3.03\\%', '2(t - 1)/t']],
    ['1 × 8 × 8。', ['不切层内，8 级流水线', '激活是 8 × 1 × 8 的 8 倍，合计 139 GB，用 ZeRO-1 放不下', '换整层重算是 53.5 GB，放得下，MFU 的上限降到 61.5%'], ['m = 32', '7/39 = 17.9\\%']],
    ['怎么选。', ['本页的读法', 'MFU 的上限最高', '4 × 2 × 8 用 3% 的 bubble 换来不到一半的张量并行通信', '要配整层重算', '所以 MFU 的上限只是上界'], []],
  ] as const) await has(item(cmp, label), texts, maths);
  await expect(cmp.locator('.answer__body li')).toHaveCount(5);
  const mem = q('memory-calc');
  for (const [label, texts, maths] of [
    ['模型状态。', ['不切时是 140 GB（1 GB 按', '和「ZeRO-1/2/3 与 FSDP」那一页 70B 在 64 张卡上的数一样'], ['\\Psi/(tp) = 8.75\\times10^9', '35 + 105/8 = 48.125', '17.5 + 122.5/8 = 32.8125', '140/8 = 17.5', '16\\Psi/64 = 17.5']],
    ['一层的激活。', ['2205.05198 v1 §4', '每层 814 MB', '每层 1.63 GB', '143 MB 和 285 MB', '67.1 MB，不随'], ['sbh = 4096\\times8192 = 2^{25}', '5as/h = 160', '194sbh/t', '34sbh/t', '2sbh']],
    ['第一级存几层。', ['是 1 个、80 层', '是 2 个、每个 40 层，都是 80 层的量', '时三种做法是 65.1 GB、11.4 GB 和 5.37 GB', '时是 130 GB、22.8 GB 和 5.37 GB'], ['m = 256/8 = 32', '\\min(m, p)']],
    ['放得下吗。', ['（本页算的）', '用 ZeRO-1 加选择性重算是 59.5 GB，放得下', 'ZeRO-1 不重算 113 GB、ZeRO-3 不重算 82.6 GB，都放不下', 'ZeRO-2、ZeRO-3 加选择性重算是 44.2 GB 和 28.9 GB', '用 ZeRO-1 加选择性重算是 70.9 GB，放得下', 'ZeRO-3 不重算 148 GB，放不下', 'ZeRO-2、ZeRO-3 加选择性重算是 55.6 GB 和 40.3 GB', '整层重算时两种配置一样，DDP 145 GB 放不下，ZeRO-1 是 53.5 GB', 'DDP 不管怎样重算都放不下'], []],
    ['没算的。', ['59.5 GB 离 80 GB 还有 20 GB 多，70.9 GB 只剩 9 GB 多（本页的读法）'], []],
    ['追问：上下文再长', ['2026 年的 2609.14306（4 位作者，只看了摘要）', '摘要说，长上下文', '120B 到 667B', '1M 的上下文长度，是调好的 FSDP2 基线能训到的 8 到 32 倍，吞吐最多是它的 10.4 倍'], []],
  ] as const) await has(item(mem, label), texts, maths);
  const mfu = q('mfu-calc');
  for (const [label, texts, maths] of [
    ['每个 token 的 FLOPs。', ['2204.02311 v5 附录 B', '（前向', 'attention 那一项是', '的 7.67%（本页算的）'], ['6\\Psi', '6LH(2QT)', '12Lsh', '6\\times7\\times10^{10} + 12\\times80\\times4096\\times8192 = 4.52\\times10^{11}']],
    ['MFU。', ['是 44.2%，少算了 attention 那一项', '2204.02311 v5 §4.1', '不算重算（rematerialization）'], ['\\frac{4.52\\times10^{11}\\times21000}{64\\times312\\times10^{12}} = 47.6\\%']],
    ['HFU。', ['2205.05198 v1 §6.3', '输出层不重算，实际略低（本页推的）', 'HFU 51.2%'], ['47.6\\%\\times4/3 = 63.4\\%', '(1 + s/3h)/(1 + s/6h) = 14/13', '4\\times(24Bsh^2 + 4Bs^2h)']],
    ['和别的页对上。', ['184,320 个 A100 GPU 小时', '是 39.1%，见「参数量与 FLOPs（6ND）」那一页。'], ['6.74\\times10^9', '2.0\\times10^{12}']],
    ['追问：论文里', ['3,072 张 A100）每张卡每秒', '是峰值的 52%', '词表 51,200，本页算的）约 0.750', 'MFU 是 46.2%、HFU 是 57.8%，之比是 1.25', '75% 的非 attention 前向运算和全部 attention 前向运算'], ['163\\times10^{12}', '163/312\\times0.750 = 39.2\\%', 'h = 25600', 'L = 128', 's = 2048']],
  ] as const) await has(item(mfu, label), texts, maths);
  await has(mfu.locator('.qi__q'), ['21,000 个 token'], ['312\\times10^{12}', '\\Psi = 7\\times10^{10}']);
  const bb = q('batch-bubble');
  for (const [label, texts, maths] of [
    ['micro-batch 数。', ['2104.04473 v5 §3.1', '见「Batch 大小与梯度噪声尺度：临界 batch 与换 batch 的规则」那一页'], ['m = B/(N_{\\text{DP}}\\,b)']],
    ['算一下。', ['空着的时间占得越来越多'], ['7/39 = 17.9\\%', '7/23 = 30.4\\%', '7/15 = 46.7\\%']],
    ['不矛盾。', ['§3.3.1', 'bubble 是理想时间的 21.9%、18.8%、12.5%（占一步的 17.9%、15.8%、11.1%）', '论文说未必能把数据并行加到卡数那么多'], ['(N - N_{\\text{DP}})\\,b/B', 'N = 64']],
    ['怎么办。', ['每个数据并行组的 batch 从 32 条降到 16 条，MFU 从 43% 降到 41%（2407.21783 v3 表 4）', '见「流水线并行：GPipe、1F1B、交错调度、zero bubble 与 DualPipe」那一页'], ['(p - 1)/(vm + p - 1)']],
    ['追问：把 micro-batch', ['2104.04473 v5 §3.4', '它的例子里两种 batch 大小的最优', '都是 4', 'Takeaway #3'], []],
  ] as const) await has(item(bb, label), texts, maths);
  const loss = q('mfu-loss');
  for (const [label, texts] of [
    ['batch 不够分。', ['2407.21783 v3 表 4', '、数据并行 64，每组 32 条序列，MFU 43%；16,384 张卡时数据并行 128、每组 16 条，41%', '（本页的读法）']],
    ['计算和通信之比变小。', ['2402.15627 v1 表 2', 'batch 6,144 不变，3,072、6,144、8,192、12,288 张卡上的 MFU 是 59.1%、57.3%、54.9%、55.2%', 'Megatron-LM 是 48.7%、47.8%、43.3%、41.2%']],
    ['数据并行的通信没藏住。', ['2205.05198 v1 §6.3', '（2,240 张 A100）', '一步从 37.83 秒变成 39.15 秒，MFU 从 56.0% 降到 54.2%', 'MFU 从 58.0% 升到 59.5%', '§3.2 说数据并行的 all-gather 在一个模型 chunk 的前向之前发起']],
    ['跨节点的那一维。', ['2104.04473 v5 §5.4.1', '（本页的读法）', '延迟最多几十微秒']],
    ['追问：生产集群', ['2026 年 ACM Queue 的一篇（doi 10.1145/3839112，1 位作者，只看了摘要）', '这 50% 的拖累', '实际的执行成本翻倍', '主张把 MFU 当作首要的运维指标']],
  ] as const) await has(item(loss, label), texts, []);
  const ord = q('order');
  for (const [label, texts, maths] of [
    ['先定模型并行。', ['Takeaway #1（§3.2）', 'Takeaway #2（§3.3.2）', '数据并行每个 batch 只 all-reduce 一次'], ['tp']],
    ['再按带宽从里往外排。', ['2407.21783 v3 §3.3.2', 'DP（即 FSDP）在最外层', '（TP、CP、PP、DP，v3 的数；v1 和 v2 印的数据并行是 4），MFU 38%', '2410.06511 v3 §3.3.4', '度通常不超过 8'], ['8\\times16\\times16\\times8 = 16384']],
    ['MoE 的专家并行。', ['2412.19437 v2 §3.2', '在 2,048 张 H800 上用 16 路流水线并行、跨 8 个节点的 64 路专家并行和 ZeRO-1 的数据并行，不用张量并行', '2504.14960 v3 §3.2', 'TP × CP × DP × PP', 'TP × EP × DP × PP', '只要求流水线的那一维一致'], []],
    ['ZeRO 和重算一起调。', ['（论文没说是 ZeRO 的哪一级）', '8K 序列不开激活检查点也能训', '（比如 512 张卡以内）'], []],
    ['用工具搜。', ['显存估算器和性能预测工具', '2201.12023 v3', '能追上或超过手调的模型并行系统'], []],
    ['追问：自动搜出来', ['2026 年的 2611.08660（12 位作者，只看了摘要）', '最多四维的网格、最多 128 张 H100', '在大多数配置上追平或超过专家写的 TorchTitan 方案，吞吐最多高 18.3%'], []],
  ] as const) await has(item(ord, label), texts, maths);
});

test('the prose, the callout, the notation, the derivation, the test paragraph and the overview carry their numbers, and the window papers are only in the answers', async ({ page }) => {
  await page.goto(URL);
  const article = page.locator('.prose');
  const has = async (loc: Locator, texts: readonly string[], maths: readonly string[]) => {
    for (const s of texts) await expect(loc, s).toContainText(s);
    for (const s of maths) await tex(loc, s);
  };
  await has(
    article,
    [
      '张量并行怎样切、通信多少，见「张量并行与序列并行：Megatron 的列切、行切与 SP」那一页。',
      '流水线的调度和 bubble 见「流水线并行：GPipe、1F1B、交错调度、zero bubble 与 DualPipe」那一页。',
      '长序列怎样切，见「上下文并行：Ring Attention、Ulysses 与因果负载均衡」那一页。',
      'MoE 的 expert 怎样分到卡上，见「专家并行与 all-to-all：dispatch / combine、DeepEP 与训练时的负载」那一页。',
      '模型状态怎样切到数据并行的卡上，见「ZeRO-1/2/3 与 FSDP」那一页。',
      '每层的激活怎样记账，见「激活显存与重计算：每层激活的账、选择性重算与 offload」那一页。',
      '见「集合通信与数据并行：通信原语、all-reduce 的算法与 DDP 的分桶」那一页。',
      'MFU 和训练时间怎样估，见「参数量与 FLOPs（6ND）」那一页。',
      '参数 17.5 GB、梯度 17.5 GB、优化器状态 13.1 GB、激活 11.4 GB，合计 59.5 GB，放得下',
      '重算多做的前向占一步的 7.14%，MFU 的上限是 92.9%；张量并行每张卡每步发 1.20 TB，数据并行 30.6 GB',
      '拖到 1 × 8 × 8，激活是 91.3 GB，合计 139 GB，放不下，bubble 是 17.9%；再换整层重算，合计 53.5 GB，MFU 的上限降到 61.5%',
      '1 × 1 × 64 只有 ZeRO-3 加整层重算放得下（22.9 GB），数据并行每张卡每步发 1.65 TB；8 × 8 × 1 没有数据并行，ZeRO 不起作用',
      '每根条右边是每段一个小色块，顺序和条里一样，窄的段也可以指着它的色块',
      '图是示意：一个 GPT 式的 70B 模型（',
      '不是 Llama 2 70B 的 GQA 和 SwiGLU',
      '64 张 80 GB 的卡，全局 batch 256 条序列',
      '激活按 2205.05198 v1 §4 的账',
      '所以计算那一段只是 MFU 的上限',
      '序列并行反向时多出的 all-gather 不算',
      '（2104.04473 v5 §3.1 记作',
      '上下文并行和专家并行的度写成文字',
      '是一个 optimizer step 里累积的 micro-batch 数（本页的',
      '是 ring 的步号，',
      '是第几个 micro-batch，Thakur 等的',
      '是上下文并行一组里的卡数，',
      '是 Ring Attention 论文记的带宽。',
      '是 DeepSeek-V3 技术报告表 2 里一个完整的反向 chunk 的时间，它把全局 batch 写成文字，',
      '把交错的 chunk 数记作',
      '是一个位置上 logit 的最大值，',
      '是 MLP 的第二个矩阵。',
      '也是一步的 batch 大小，按样本数计，一条序列算一个样本时就是本页的',
      '是层数、头数、每个头的维度和序列长度；',
      '是论文的 batch 大小。',
      '本页读的论文版本是 2104.04473 v5、2201.12023 v3、2204.02311 v5、2205.05198 v1、2402.15627 v1、2407.21783 v3、2410.06511 v3、2412.19437 v2 和 2504.14960 v3。',
      '（2205.05198 v1 §4.2.3）',
      '（2104.04473 v5 §3.2）；整层重算时重算的前向再多 2 次',
      '后一个式子是附录 A 的式 8 比式 7、去掉词表那一项',
      '（本页推的）。图里一步的时间只扣 bubble 和重算',
      '怎么定（本页的读法）。',
      '纯 Python，本页可选的解法，没有手撕题。',
      'solutions/distributed/test_parallel_plan.py',
      '在 torch 2.12.0 和 2.15.0 的两套环境里都跑过',
      '的 112 / 38.5 / 26.25 / 14 GB（7B、8 张卡）、1120 GB、约 155 GB 和 17.5 GB（70B、64 张卡）一样',
      ' 取 1024 到 8192，',
      '取 1、2、4、8，',
      '取 1 和 2）',
      '取 1 到 8、',
      '取 1 到 24，交错的',
      '取 2 到 4），GPT-3 按 2205.05198 表 3 切是 124 层',
      '7/39、7/23、7/15',
      'HFU/MFU 的 14/13 和 4/3，表 1 那一行的 0.750 和 39.2%，PaLM 的 1.25；计算题的 47.6%、44.2%、63.4%、51.2%',
      '再算出 39.1%',
      'ZeRO-3 每个 micro-batch 420 GB；放得下的配置；页面上计算题、对比题和「图示」一节的数（由图的孪生和解法的函数算出，再在页面的源文件里找）',
      '在全部 60 种设定上逐个对上',
      '298.49370912 GB，差末位的 0.0063',
    ],
    [
      'N = tpN_{\\text{DP}}',
      'B = N_{\\text{DP}}\\,b\\,m',
      '\\text{DDP} &= \\frac{\\Psi}{tp}\\,(2 + 2 + 12)',
      '\\text{ZeRO-3} &= \\frac{\\Psi}{tp}\\cdot\\frac{16}{N_{\\text{DP}}} = \\frac{16\\Psi}{N}',
      '\\text{一层，不重算} &= \\frac{sbh}{t}\\Big(34 + \\frac{5as}{h}\\Big)',
      '\\text{一层，选择性重算} &= \\frac{34sbh}{t}',
      '\\text{一层，整层重算} &= 2sbh',
      '\\text{第一级存的层数} &= \\frac Lp\\min(m, p)',
      'L(1 + (p - 1)/(pv))',
      'm &= \\frac{B}{N_{\\text{DP}}\\,b}',
      '\\text{bubble 占一步} &= \\frac{p - 1}{m + p - 1}',
      '(N - N_{\\text{DP}})\\,b/B',
      '\\text{张量并行} &= m\\cdot\\frac Lp\\cdot8bsh\\,\\frac{t - 1}{t}',
      '\\text{数据并行} &= 2\\cdot\\frac{\\Psi}{tp}\\cdot\\frac{N_{\\text{DP}} - 1}{N_{\\text{DP}}}',
      '\\text{流水线} &= m\\cdot\\frac{bsh}{t}',
      '(m + 1)\\Psi/(tp)',
      '3\\Psi/(tp)',
      '\\text{MFU} &= \\frac{\\text{每秒 token 数}\\times(6\\Psi + 12Lsh)}{N\\times\\text{单卡峰值}}',
      '\\frac{\\text{HFU}}{\\text{MFU}} &= \\frac{1 + s/3h}{1 + s/6h}\\ \\ (\\text{选择性重算})',
      '6LH(2QT)',
      '4\\times(24Bsh^2 + 4Bs^2h)',
      '(m + 1)\\Psi',
      '3m\\Psi',
    ],
  );
  await expect(page.locator('.prose mark')).toHaveCount(1);
  await expect(page.locator('.prose mark')).toContainText('不变时，数据并行的卡越多，每条流水线的 micro-batch 越少，bubble 越大。');
  // 速览的三个数
  await expect(page.locator('#overview .stat__v')).toHaveText(['16Ψ/(tp)', '(p − 1)/(m + p − 1)', '38%–43%']);
  for (const t of ['Llama 3 405B 在一万多张 H100 上是 38% 到 43%', '2104.04473 v5 表 1 的「峰值的 52%」含重算的那遍前向，按模型 FLOPs 约是 39%（本页算的）', '整层重算是 4/3（本页推的）', '8,192 张 H100 上是 43%、16,384 张上 41%', '3,072 到 12,288 张卡从 59.1% 降到 55.2%', '[TP, CP, PP, DP]'])
    await expect(page.locator('#overview'), t).toContainText(t);
  // 2026 年 6 月以后的论文只在答案的追问里，速览、正文（含说明框）和图里都没有
  for (const id of WINDOW) {
    await expect(article, id).not.toContainText(id);
    await expect(page.locator('#overview'), id).not.toContainText(id);
    await expect(page.locator(FIG), id).not.toContainText(id);
    const lis = page.locator('#interview .answer__body li').filter({ hasText: id });
    await expect(lis, id).toHaveCount(1);
    await expect(lis, id).toContainText(/^追问：/);
  }
  // 文献按年份排，每一篇都在页上引了
  const ids = await page.locator('#references a[href*="arxiv.org"]').evaluateAll((as) => as.map((a) => a.getAttribute('href')!.match(/\d{4}\.\d{5}/)![0]));
  expect(ids).toEqual(['2104.04473', '2201.12023', '2204.02311', '2205.05198', '2402.15627', '2407.21783', '2410.06511', '2412.19437', '2504.14960', '2609.14306', '2611.08660']);
  for (const id of ids) await expect(page.locator('#overview, .prose, #interview').filter({ hasText: id }), id).not.toHaveCount(0);
  await expect(page.locator('#references a[href="https://doi.org/10.1145/3839112"]')).toHaveCount(1);
  // MFU、HFU 的详解在别的页
  await expect(page.locator('#gl-mfu .gl-pop__link')).not.toHaveCount(0);
});

test('seven pages list it as related both ways, three point here, seven name its letters in their notation, and it is the ninth page of the module', async ({ page }) => {
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['zero-fsdp', 'tensor-parallel', 'pipeline-parallel', 'context-parallel', 'collectives-ddp', 'activation-recompute', 'fp8-training']);
  const CASES = [
    ['distributed/zero-fsdp/', '#interview .qi[data-qid="zero-choose-70b"]', `把显存、bubble 和通信放在一起比张量、流水线和数据并行的几种组合，见${TITLE}。`],
    ['distributed/activation-recompute/', '.prose p', `由吞吐算 MFU、把重算和 bubble 一起算进一步的时间，见${TITLE}。`],
    ['distributed/pipeline-parallel/', '.prose p', `全局 batch、卡数和每种并行的度怎样一起定，见${TITLE}。`],
    ['distributed/tensor-parallel/', null, ''],
    ['distributed/context-parallel/', null, ''],
    ['distributed/collectives-ddp/', null, ''],
    ['distributed/fp8-training/', null, ''],
  ] as const;
  for (const [p, where, text] of CASES) {
    await page.goto(p);
    await expect(page.locator('#related a[href$="distributed/parallelism-planning/"]'), p).toHaveCount(1);
    if (where) await expect(page.locator(where).filter({ hasText: text }), p).toHaveCount(1);
  }
  // 本页的「记号」点名的七页，它们的「记号」也点名本页的字母：按分句钉，字母也按顺序钉住（前后各带一个邻居）
  for (const [p, after, texts, letters] of [
    ['distributed/zero-fsdp/', '的', ['是所有的卡数（张量、流水线和数据并行的度之积，本页的', '在那一页记作', '是一条流水线一步的 micro-batch 数（本页的', '是序列长度。本页读的论文版本是 1710.03740 v3'], '|N|N|N_{\\text{DP}}|m|A|s|'],
    ['distributed/activation-recompute/', '的', ['是一条流水线一步的 micro-batch 数，交错的 chunk 数记作', '（本页的', '是全局 batch（一步的序列条数），', '是所有的卡数。字节数按'], '|m|v|m|B|N|'],
    ['distributed/pipeline-parallel/', '把', ['把全局 batch 记作', '是所有的卡数，', '和本页一样。'], '|B = N_{\\text{DP}}\\,b\\,m|N = tpN_{\\text{DP}}|m|v|p|b|'],
    ['distributed/tensor-parallel/', '的', ['是一条流水线一步的 micro-batch 数，', '是全局 batch（一步的序列条数）。「参数量与 FLOPs（6ND）」那一页用'], '|m|B|d|'],
    ['distributed/context-parallel/', '的', ['是所有的卡数（张量、流水线和数据并行的度之积），上下文并行的度和每张卡的峰值写成文字，', '是全局 batch（一步的序列条数）。本页读的论文版本是 2105.13120 v3'], '|N|B|'],
    ['distributed/collectives-ddp/', '的', ['是所有的卡数（张量、流水线和数据并行的度之积），', '是一条流水线一步的 micro-batch 数（本页的', '是流水线的级数，', '是 attention 的头数，', '是序列长度。「Batch 大小与梯度噪声尺度'], '|N|m|A|p|a|s|D|'],
    ['optimization/batch-size-noise-scale/', '的', ['也是一步的 batch 大小，按序列条数计，一条序列算一个样本。'], '|G_{\\text{est}}|B|'],
  ] as const) {
    await page.goto(p);
    const note = page.locator('.prose p').filter({ hasText: `${TITLE}${after}` });
    await expect(note, p).toHaveCount(1);
    for (const t of texts) await expect(note, `${p} ${t}`).toContainText(t);
    expect(`|${(await note.locator(ANN).allTextContents()).join('|')}|`, p).toContain(letters);
  }
  await page.goto('distributed/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 9)).toEqual(['collectives-ddp', 'zero-fsdp', 'tensor-parallel', 'activation-recompute', 'pipeline-parallel', 'context-parallel', 'expert-parallel', 'fp8-training', 'parallelism-planning']);
  await expect(page.locator('article[data-topic="parallelism-planning"]')).toContainText('6 道面试题 · 含手撕');
  // 首页的「分布式训练 / Infra」卡片：9 个知识点、6 + 6 + 6 + 5 + 6 + 5 + 5 + 5 + 6 = 50 道题
  await page.goto('');
  await expect(page.locator('a[data-module="distributed"]')).toContainText('9 个知识点 · 50 题');
});
```

指每一段和每个小格之前先用 `elementFromPoint` 确认它中心最上面的就是它自己（接指针的矩形 `fill: transparent`、`stroke-width: 0`）。读数在 13 种设定上逐个核对，这张表是用 `figure_readouts` 算出来抄进 spec 的。

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/parallelism-planning.spec.ts`
Expected：`144 page(s) built`；`14 failed`（页面还不存在）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/distributed/parallelism-planning.mdx`（`updated` 换成实施当天）：

```markdown
---
title: 并行策略怎么定：显存估算、MFU 与 3D / 4D 并行的组合
module: distributed
order: 9
summary: 训练一个大模型之前，要定好张量并行、流水线并行和数据并行各用几张卡（长序列再加上下文并行，MoE 再加专家并行），它们的度乘起来是卡数。先估每张卡的显存：BF16 混合精度 Adam 每个参数 16 字节，每张卡存 1/(tp) 的参数，ZeRO 再在数据并行的卡之间切；激活按每层的账算，1F1B 的第一级存 L 层的量，用重算换显存。再看一步的时间：bubble 占一步的 (p − 1)/(m + p − 1)，全局 batch 和级数不变时，数据并行的卡越多，每条流水线的 micro-batch 越少；张量并行每层都要 all-reduce，一般不出节点，流水线只在相邻两级之间点对点传，数据并行一步只同步一次、能和反向重叠，放在最外层。MFU 是模型 FLOPs 的吞吐占峰值的比例，不算重算；Llama 3 405B 在一万多张 H100 上是 38% 到 43%。
keyPoints:
  - '显存（本页的模型）：每张卡的模型状态是 $\Psi/(tp)$ 个参数各 16 字节（BF16 的参数、梯度各 2，混合精度 Adam 的优化器状态 12），ZeRO-1、2、3 依次把优化器状态、梯度、参数在 $N_{\text{DP}}$ 张卡之间切；激活按 2205.05198 v1 §4，开序列并行时每层 $sbh(34 + 5as/h)/t$，选择性重算 $34sbh/t$，整层重算只存每层的输入 $2sbh$；1F1B 的第一级存 $\min(m, p)$ 个 micro-batch、每个 $L/p$ 层，$m \ge p$ 时是 $L$ 层的量，和 $p$ 无关。'
  - 'bubble 和 batch：一条流水线一步 $m = B/(N_{\text{DP}}\,b)$ 个 micro-batch（2104.04473 v5 §3.1），1F1B 的 bubble 占一步的 $(p - 1)/(m + p - 1)$。全局 batch $B$、$b$ 和 $p$ 不变时，加数据并行的卡，$m$ 变小，bubble 变大；卡数不变时（§3.3.1），数据并行的路数越大，$p$ 越小，bubble 反而越小。'
  - '放哪一层（2104.04473 v5 的 Takeaway #1、#2）：张量并行每层每个 micro-batch 都要 all-reduce，一般用到一个节点的卡数为止，更大的模型跨节点加流水线并行；模型并行的总度 $tp$ 定到放得下为止，再用数据并行扩到更多的卡。Llama 3 按 [TP, CP, PP, DP] 从里往外排，DP（即 FSDP）在最外层，因为它能异步地预取分片的参数、归约梯度，经得起长的延迟（2407.21783 v3 §3.3.2）。'
  - 'MFU（2204.02311 v5 §4.1）：观测到的吞吐（每秒的 token 数）乘每个 token 的模型 FLOPs（$6\Psi + 12Lsh$），除以所有卡的峰值；重算多做的 FLOPs 不算，算上它的是 HFU。选择性重算的 HFU/MFU 是 $(1 + s/3h)/(1 + s/6h)$（2205.05198 v1 附录 A 的式 8 比式 7，去掉词表那一项），整层重算是 4/3（本页推的）。2104.04473 v5 表 1 的「峰值的 52%」含重算的那遍前向，按模型 FLOPs 约是 39%（本页算的）。'
  - '卡多了 MFU 往下掉：Llama 3 405B 在 8,192 张 H100 上是 43%、16,384 张上 41%，每步的 token 数不变，每个数据并行组分到的 batch 小了（2407.21783 v3 §3.3.2）；MegaScale 的 175B 模型 batch 6,144 不变，3,072 到 12,288 张卡从 59.1% 降到 55.2%，计算和通信之比变小（2402.15627 v1 表 2）。'
stats:
  - { value: "16Ψ/(tp)", label: "每张卡的模型状态（字节，BF16 混合精度 Adam），ZeRO 再在 N_DP 张卡之间切，ZeRO-3 是 16Ψ/(tp·N_DP)" }
  - { value: "(p − 1)/(m + p − 1)", label: "1F1B 的 bubble 占一步的比例，m = B/(N_DP·b)：全局 batch 不变时数据并行的卡越多，m 越小（2104.04473 v5 §3.1）" }
  - { value: "38%–43%", label: "Llama 3 405B 在 8,192 到 16,384 张 H100 上的 BF16 MFU（2407.21783 v3 §3.3.2 表 4）" }
questions:
  - id: parplan-memory-calc
    type: 计算
    q: 一个 GPT 式的 70B 稠密模型（$\Psi = 7\times10^{10}$，$h = 8192$、$a = 64$、$L = 80$），序列长度 $s = 4096$、$b = 1$，在 64 张 80 GB 的卡上用 BF16 混合精度 Adam 训练，全局 batch 256 条序列。$(t, p, N_{\text{DP}})$ 取 $(8, 1, 8)$ 和 $(4, 2, 8)$ 时，每张卡的模型状态在 DDP 到 ZeRO-3 下各是多少？激活呢（开序列并行，不重算、选择性重算、整层重算）？哪些组合放得下？
    a: |
      - **模型状态。** 每个参数 16 字节（BF16 的参数 2、梯度 2，混合精度 Adam 的优化器状态 12，见「ZeRO-1/2/3 与 FSDP」那一页）。两种配置都是 $tp = 8$，每张卡存 $\Psi/(tp) = 8.75\times10^9$ 个参数的状态，不切时是 140 GB（1 GB 按 $10^9$ 字节）。ZeRO 再在 $N_{\text{DP}} = 8$ 张卡之间切，ZeRO-1 是 $35 + 105/8 = 48.125$ GB，ZeRO-2 是 $17.5 + 122.5/8 = 32.8125$ GB，ZeRO-3 是 $140/8 = 17.5$ GB。$tp\,N_{\text{DP}} = 64$ 时 ZeRO-3 总是 $16\Psi/64 = 17.5$ GB，和「ZeRO-1/2/3 与 FSDP」那一页 70B 在 64 张卡上的数一样。
      - **一层的激活。** 2205.05198 v1 §4：$sbh = 4096\times8192 = 2^{25}$，$5as/h = 160$。开序列并行时不重算是 $194sbh/t$，$t = 8$ 每层 814 MB，$t = 4$ 每层 1.63 GB；选择性重算不存分数和 softmax，是 $34sbh/t$，143 MB 和 285 MB；整层重算每层只存输入 $2sbh$，67.1 MB，不随 $t$ 变（见「激活显存与重计算：每层激活的账、选择性重算与 offload」那一页）。
      - **第一级存几层。** 每条流水线一步 $m = 256/8 = 32$ 个 micro-batch，1F1B 的第一级存 $\min(m, p)$ 个：$(8, 1, 8)$ 是 1 个、80 层，$(4, 2, 8)$ 是 2 个、每个 40 层，都是 80 层的量。$t = 8$ 时三种做法是 65.1 GB、11.4 GB 和 5.37 GB，$t = 4$ 时是 130 GB、22.8 GB 和 5.37 GB。
      - **放得下吗。** 每张卡的合计（本页算的）：$(8, 1, 8)$ 用 ZeRO-1 加选择性重算是 59.5 GB，放得下；ZeRO-1 不重算 113 GB、ZeRO-3 不重算 82.6 GB，都放不下；ZeRO-2、ZeRO-3 加选择性重算是 44.2 GB 和 28.9 GB。$(4, 2, 8)$ 用 ZeRO-1 加选择性重算是 70.9 GB，放得下；ZeRO-3 不重算 148 GB，放不下；ZeRO-2、ZeRO-3 加选择性重算是 55.6 GB 和 40.3 GB。整层重算时两种配置一样，DDP 145 GB 放不下，ZeRO-1 是 53.5 GB。DDP 不管怎样重算都放不下。
      - **没算的。** 嵌入和输出层的激活、通信缓冲、FSDP 临时拼出的整层参数和显存碎片都没算（「ZeRO-1/2/3 与 FSDP」那一页列了这几项），所以要给它们留出余量；59.5 GB 离 80 GB 还有 20 GB 多，70.9 GB 只剩 9 GB 多（本页的读法）。
      - **追问：上下文再长、换成 MoE，先放不下的是哪一块？** 2026 年的 2609.14306（4 位作者，只看了摘要）：摘要说，长上下文或大 batch 训练 MoE 时，任何一个组件的峰值超过显存就会失败，所以要压的是每一个峰值，不是平均的占用。摘要说，常用的并行方案留下四个不受控的峰值，各自随不同的量增长，是专家分发（随路由矩阵）、词表投影（随 token 数乘词表）、梯度检查点的边界（随深度乘序列长度）和优化器状态（随参数量）；哪一个先超出随模型、上下文长度和卡数变，压下最大的只会露出下一个。摘要说，在 120B 到 667B 参数的 MoE 模型上，它的四种做法合起来能训到 1M 的上下文长度，是调好的 FSDP2 基线能训到的 8 到 32 倍，吞吐最多是它的 10.4 倍。
  - id: parplan-mfu-calc
    type: 计算
    q: 同一个 70B 模型（$\Psi = 7\times10^{10}$、$L = 80$、$h = 8192$），$s = 4096$，64 张 A100（BF16 的峰值每张卡每秒 $312\times10^{12}$ 次浮点运算）一共每秒训练 21,000 个 token（示意的数）。MFU 是多少？只算 $6\Psi$ 呢？开整层重算时 HFU 最多是多少，选择性重算呢？
    a: |
      - **每个 token 的 FLOPs。** 2204.02311 v5 附录 B：不算 self-attention 时每个 token 要 $6\Psi$ 次矩阵乘的浮点运算（前向 $2\Psi$、反向 $4\Psi$），attention 的矩阵乘再加 $6LH(2QT)$（论文的字母，$HQ$ 就是 $h$，$T$ 就是 $s$），即 $12Lsh$。这里是 $6\times7\times10^{10} + 12\times80\times4096\times8192 = 4.52\times10^{11}$，attention 那一项是 $6\Psi$ 的 7.67%（本页算的）。
      - **MFU。** $\frac{4.52\times10^{11}\times21000}{64\times312\times10^{12}} = 47.6\%$；只算 $6\Psi$ 是 44.2%，少算了 attention 那一项。2204.02311 v5 §4.1 的定义是观测到的吞吐（每秒的 token 数）占系统在峰值下理论上的最大吞吐的比例，理论最大吞吐只算前向加反向要的运算，不算重算（rematerialization）。
      - **HFU。** 2205.05198 v1 §6.3 定义的硬件 FLOPs 是硬件上真正做的运算，含重算。整层重算多一遍前向，Transformer 层的运算是不重算时的 4/3（2104.04473 v5 附录的 $4\times(24Bsh^2 + 4Bs^2h)$ 对前向加反向的 3 倍，论文的字母），HFU 最多 $47.6\%\times4/3 = 63.4\%$；输出层不重算，实际略低（本页推的）。选择性重算是 $(1 + s/3h)/(1 + s/6h) = 14/13$，HFU 51.2%。
      - **和别的页对上。** 同一个式子用在 Llama 2 7B 上（$6.74\times10^9$ 个参数、$2.0\times10^{12}$ 个 token、184,320 个 A100 GPU 小时），只算 $6\Psi$ 是 39.1%，见「参数量与 FLOPs（6ND）」那一页。
      - **追问：论文里的「峰值的 52%」是 MFU 吗？** 不是。2104.04473 v5 表 1 的 1T 模型（$t = 8$、$p = 64$，3,072 张 A100）每张卡每秒 $163\times10^{12}$ 次，是峰值的 52%；它的式 3 假设了重算，计入了多出的那遍前向，所以这是硬件 FLOPs 的利用率。按 2205.05198 v1 附录 A 式 7 的模型 FLOPs 和这个式 3 之比（这一行 $h = 25600$、$L = 128$、$s = 2048$、词表 51,200，本页算的）约 0.750，MFU 约是 $163/312\times0.750 = 39.2\%$。PaLM（2204.02311 v5）的 MFU 是 46.2%、HFU 是 57.8%，之比是 1.25，附录 B 说它反向时重算 75% 的非 attention 前向运算和全部 attention 前向运算。
  - id: parplan-batch-bubble
    type: 概念
    q: 全局 batch 和流水线的级数 $p$ 都不变时，为什么数据并行的卡越多 bubble 越大？2104.04473 说数据并行的路数越大 bubble 越小，两者矛盾吗？
    a: |
      - **micro-batch 数。** 2104.04473 v5 §3.1：一条流水线一步的 micro-batch 数是 $m = B/(N_{\text{DP}}\,b)$（论文把 $N_{\text{DP}}$ 记作 $d$）。全局 batch 按收敛定，见「Batch 大小与梯度噪声尺度：临界 batch 与换 batch 的规则」那一页，不能随卡数一起变大；$B$、$b$ 和 $p$ 不变时，$N_{\text{DP}}$ 翻倍，$m$ 减半。
      - **算一下。** $B = 256$、$b = 1$、$p = 8$：$N_{\text{DP}} = 8$ 时 $m = 32$，1F1B 的 bubble 占一步的 $7/39 = 17.9\%$；$N_{\text{DP}} = 16$ 时 $m = 16$，是 $7/23 = 30.4\%$；$N_{\text{DP}} = 32$ 时 $m = 8$，是 $7/15 = 46.7\%$。卡数 $N = tpN_{\text{DP}}$ 每次翻倍，空着的时间占得越来越多。
      - **不矛盾。** §3.3.1 设 $t = 1$、卡数不变，$p = N/N_{\text{DP}}$，bubble 是理想时间的 $(p - 1)/m = (N - N_{\text{DP}})\,b/B$：数据并行的路数越大，$p$ 越小，bubble 越小。还是 $B = 256$、$b = 1$，$N = 64$：$N_{\text{DP}} = 8$、16、32 时 $p = 8$、4、2，bubble 是理想时间的 21.9%、18.8%、12.5%（占一步的 17.9%、15.8%、11.1%）。代价是每张卡放的模型更大，论文说未必能把数据并行加到卡数那么多，因为一张卡可能放不下整个模型的训练状态。
      - **怎么办。** 卡多了、全局 batch 跟不上时，可以减小 $p$（每张卡要放更多的层，用更大的 $t$、ZeRO 或重算来补），用交错的调度把 bubble 降到 $(p - 1)/(vm + p - 1)$，或者换 bubble 更小的调度，见「流水线并行：GPipe、1F1B、交错调度、zero bubble 与 DualPipe」那一页。Llama 3 405B 从 8,192 张卡加到 16,384 张时每个数据并行组的 batch 从 32 条降到 16 条，MFU 从 43% 降到 41%（2407.21783 v3 表 4）。
      - **追问：把 micro-batch 的大小 $b$ 调小行不行？** $b$ 小了 $m$ 就大，bubble 变小，但每个 micro-batch 的矩阵乘变小，卡用得不满。2104.04473 v5 §3.4 把一步的时间写成 micro-batch 个数加 $p - 1$、乘一个 micro-batch 的前向加反向的时间，后者随 $b$ 变；它的例子里两种 batch 大小的最优 $b$ 都是 4。Takeaway #3 说最优的 $b$ 取决于模型的吞吐和显存特性、流水线的深度 $p$、数据并行的路数和全局 batch。
  - id: parplan-mfu-loss
    type: 概念
    q: 同一个模型从几千张卡扩到一万多张卡，MFU 一般会往下掉。掉在哪？公开的数据怎么说？
    a: |
      - **batch 不够分。** 全局 batch 按收敛定，卡多了，每个数据并行组分到的就少了。Llama 3 405B（2407.21783 v3 表 4）在 8,192 张 H100 上用 $t = 8$、$p = 16$、数据并行 64，每组 32 条序列，MFU 43%；16,384 张卡时数据并行 128、每组 16 条，41%。论文说这一点下降是因为每步的 token 数不变、每个数据并行组的 batch 小了；按 $m = B/(N_{\text{DP}}\,b)$，每条流水线的 micro-batch 少了一半，bubble 变大（本页的读法）。
      - **计算和通信之比变小。** MegaScale（2402.15627 v1 表 2）训 175B 的模型，batch 6,144 不变，3,072、6,144、8,192、12,288 张卡上的 MFU 是 59.1%、57.3%、54.9%、55.2%，论文说 batch 固定时卡越多、计算和通信之比越小，这是预期的；同样的设置下 `Megatron-LM` 是 48.7%、47.8%、43.3%、41.2%。
      - **数据并行的通信没藏住。** 2205.05198 v1 §6.3：530B 模型扩到 8 路数据并行（2,240 张 A100），每个模型副本的 batch 不变，一步从 37.83 秒变成 39.15 秒，MFU 从 56.0% 降到 54.2%；论文没有让梯度的 all-reduce 和反向重叠，说高效的重叠几乎能完全消掉这一段。MegaScale 表 3（256 张卡、batch 256）在别的优化之上加上数据并行通信的重叠，MFU 从 58.0% 升到 59.5%；§3.2 说数据并行的 all-gather 在一个模型 chunk 的前向之前发起，reduce-scatter 在它的反向之后开始。
      - **跨节点的那一维。** 张量并行跨出节点时代价很大，2104.04473 v5 §5.4.1 说张量并行在节点内最好，所以卡多了只能加流水线和数据并行，各带来上面两种损失（本页的读法）。Llama 3 §3.3.3 说最外面的流水线和数据并行两维可能走多跳的网络，延迟最多几十微秒。
      - **追问：生产集群里实际用了多少算力？** 2026 年 `ACM Queue` 的一篇（doi `10.1145/3839112`，1 位作者，只看了摘要）：摘要说，生产训练集群里模型执行常常只用到加速器理论能力的一半，这 50% 的拖累来自层层叠加的系统开销。摘要说，利用率下降时运行时间变长，模型和硬件都不变，实际的执行成本翻倍。摘要说，文章拆解大规模分布式训练里算力损失的主要来源，主张把 MFU 当作首要的运维指标，和采购硬件一样重视。
  - id: parplan-compare
    type: 对比
    q: 对照本页「图示」一节，在 ZeRO-1、选择性重算下比较 $8\times1\times8$、$4\times2\times8$ 和 $1\times8\times8$ 三种配置：每张卡的显存、bubble、MFU 的上限和每步的通信各是多少？各自的代价在哪，你会选哪个？
    a: |
      - **在图上看。** 示意：ZeRO 拖到 ZeRO-1、重算拖到选择性重算，配置依次拖到 8 × 1 × 8、4 × 2 × 8 和 1 × 8 × 8。每张卡的合计是 59.5 GB、70.9 GB、139 GB，最后一种放不下；激活是 11.4 GB、22.8 GB、91.3 GB，模型状态三种都是 48.1 GB。bubble 是 0、3.03%、17.9%，MFU 的上限是 92.9%、90.0%、76.2%。张量并行每张卡每步发 1.20 TB、515 GB、0，数据并行三种都是 30.6 GB，流水线相邻两级之间每个方向 0、537 MB、2.15 GB。
      - **8 × 1 × 8。** 张量并行用满一个节点的 8 张卡，没有流水线，也就没有 bubble，激活最小；代价是每层每个 micro-batch 4 次 all-reduce，每张卡每步 1.20 TB，要走节点内的 NVLink。2104.04473 v5 §5.4.1 在每个节点 8 张 A100 的服务器上测，张量并行的度等于一个节点的卡数（8）时最快。
      - **4 × 2 × 8。** 2 级流水线，bubble 是 $1/33 = 3.03\%$；第一级存 2 个 micro-batch、每个 40 层，还是 80 层的量，$t$ 减半，激活翻倍。张量并行的通信降到 8 × 1 × 8 的 3/7（每张卡 40 层而不是 80 层，每次 all-reduce 每张卡发 $2(t - 1)/t$ 个 $bsh$，是 3/2 而不是 7/4），级间每个方向传 537 MB，可以跨节点。
      - **1 × 8 × 8。** 不切层内，8 级流水线，$m = 32$，bubble 是 $7/39 = 17.9\%$；激活是 8 × 1 × 8 的 8 倍，合计 139 GB，用 ZeRO-1 放不下。换整层重算是 53.5 GB，放得下，MFU 的上限降到 61.5%。
      - **怎么选。** 本页的读法：节点内的带宽够时选 8 × 1 × 8，MFU 的上限最高；张量并行的通信藏不住时，4 × 2 × 8 用 3% 的 bubble 换来不到一半的张量并行通信；1 × 8 × 8 只在不能做张量并行时才用，要配整层重算。图里没算通信的时间和掉队的卡，所以 MFU 的上限只是上界，实际的数要按 MFU 的定义测吞吐来算。
  - id: parplan-order
    type: 开放
    q: 每个节点 8 张卡、节点之间的带宽低一个量级。训练一个大模型时，张量并行、流水线并行、上下文并行、专家并行和数据并行，你按什么顺序定、各定多大？
    a: |
      - **先定模型并行。** 2104.04473 v5 的 Takeaway #1（§3.2）：张量并行一般用到一台服务器的卡数为止，更大的模型再跨服务器用流水线并行。Takeaway #2（§3.3.2）：模型并行的总度 $tp$ 要让参数和中间的状态放得下，再用数据并行扩到更多的卡。§3.3.2 说张量并行每个 micro-batch 都要 all-reduce，跨服务器代价高，数据并行每个 batch 只 all-reduce 一次。
      - **再按带宽从里往外排。** Llama 3（2407.21783 v3 §3.3.2）按 [TP, CP, PP, DP] 排，说最里层要的带宽最高、延迟最低，通常不出一台服务器，最外层可能跨多跳的网络，要经得起更长的延迟；DP（即 FSDP）在最外层，因为它能异步地预取分片的参数、归约梯度。表 4 训 131,072 个 token 的序列时是 $8\times16\times16\times8 = 16384$ 张卡（TP、CP、PP、DP，v3 的数；v1 和 v2 印的数据并行是 4），MFU 38%。TorchTitan（2410.06511 v3 §3.3.4）也让张量并行在最里层、上下文并行在它外面一层，§3.3.2 说张量并行一般限在节点内，度通常不超过 8。
      - **MoE 的专家并行。** DeepSeek-V3（2412.19437 v2 §3.2）在 2,048 张 H800 上用 16 路流水线并行、跨 8 个节点的 64 路专家并行和 ZeRO-1 的数据并行，不用张量并行。2504.14960 v3 §3.2 说以前的做法把专家并行放在数据并行的一个子组里，专家并行的度受数据并行的度限制；它让 attention 层用 TP × CP × DP × PP、MoE 层用 TP × EP × DP × PP 两套映射，只要求流水线的那一维一致。
      - **ZeRO 和重算一起调。** 模型状态放不下时数据并行用 ZeRO-3 或 FSDP，否则 ZeRO-1、ZeRO-2 通信少；Llama 3 的 FSDP 切优化器状态和梯度，参数在前向以后不重新切，免得反向时多一次 all-gather（论文没说是 ZeRO 的哪一级）。激活放不下时先开选择性重算，再不够才整层重算；Llama 3 说它的 8K 序列不开激活检查点也能训。TorchTitan v3 §3.3.1 说通信比计算快时（比如 512 张卡以内），FSDP 一种并行常常就够了。
      - **用工具搜。** Llama 3 说既要通信开销最小又不能超出显存的配置很难找，所以做了显存估算器和性能预测工具来探索配置。Alpa（2201.12023 v3）的摘要说，它把数据、算子和流水线并行统一起来，分成算子间和算子内两层，用编译的办法在每一层自动推出执行方案，生成的方案能追上或超过手调的模型并行系统。
      - **追问：自动搜出来的方案能比专家写的好吗？** 2026 年的 2611.08660（12 位作者，只看了摘要）：摘要说，生产里的 PyTorch 系统一般靠手写的方案，改起来代价高，也常沿用熟悉的模式，对具体的负载未必最好。摘要说，AutoParallel 在整个训练计算上联合搜索并行的选择，用 PyTorch 原生的抽象表达决定、生成普通的 PyTorch 程序，方案可以查看、可以重放。摘要说，在稠密、混合和 MoE 模型上，最多四维的网格、最多 128 张 H100，它在大多数配置上追平或超过专家写的 TorchTitan 方案，吞吐最多高 18.3%，还找到了统一的专家方案表达不了的方案。
papers:
  - { title: "Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM", arxiv: "2104.04473", year: 2021 }
  - { title: "Alpa: Automating Inter- and Intra-Operator Parallelism for Distributed Deep Learning", arxiv: "2201.12023", year: 2022 }
  - { title: "PaLM: Scaling Language Modeling with Pathways", arxiv: "2204.02311", year: 2022 }
  - { title: "Reducing Activation Recomputation in Large Transformer Models", arxiv: "2205.05198", year: 2022 }
  - { title: "MegaScale: Scaling Large Language Model Training to More Than 10,000 GPUs", arxiv: "2402.15627", year: 2024 }
  - { title: "The Llama 3 Herd of Models", arxiv: "2407.21783", year: 2024 }
  - { title: "TorchTitan: One-stop PyTorch native solution for production ready LLM pre-training", arxiv: "2410.06511", year: 2024 }
  - { title: "DeepSeek-V3 Technical Report", arxiv: "2412.19437", year: 2024 }
  - { title: "MoE Parallel Folding: Heterogeneous Parallelism Mappings for Efficient Large-Scale MoE Model Training with Megatron Core", arxiv: "2504.14960", year: 2025 }
  - { title: "Flattening Every Memory Peak in Long-Context Mixture-of-Experts Training", arxiv: "2609.14306", year: 2026 }
  - { title: "AutoParallel: Composable, PyTorch-Native Automatic Parallelism for Production Training", arxiv: "2611.08660", year: 2026 }
  - { title: "Finding the Real Bottleneck in Large-Scale ML Training", url: "https://doi.org/10.1145/3839112", year: 2026 }
related: [zero-fsdp, tensor-parallel, pipeline-parallel, context-parallel, collectives-ddp, activation-recompute, fp8-training]
reviewed: false
updated: 2026-12-23
---

import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import ParallelPlanExplorer from '@/components/viz/ParallelPlanExplorer';

## 直觉

一张卡放不下一个大模型的训练状态，于是几种并行一起用：张量并行把每一层的矩阵切到 $t$ 张卡上，流水线并行把层按顺序切成 $p$ 级，数据并行让 $N_{\text{DP}}$ 份模型各算全局 batch 的一部分；序列很长时再加上下文并行，MoE 再加专家并行。它们的度乘起来是卡数。定这几个数时要同时看三件事，每张卡放不放得下（模型状态和激活），一步里有多少时间空等或重算，通信走的是节点内的 NVLink 还是节点之间慢得多的网络。

<mark>先让模型并行的总度 $tp$ 大到放得下（张量并行不出节点，更大的模型跨节点加流水线），剩下的卡都给数据并行；全局 batch 和 $p$ 不变时，数据并行的卡越多，每条流水线的 micro-batch 越少，bubble 越大。</mark>

最后看 MFU，模型 FLOPs 的吞吐占所有卡峰值的比例。重算多做的运算不算进去，所以重算越多，同样的速度下 HFU 比 MFU 高得越多；卡越多，batch 越不够分，通信越难藏住，MFU 往往越低。

张量并行怎样切、通信多少，见「张量并行与序列并行：Megatron 的列切、行切与 SP」那一页。流水线的调度和 bubble 见「流水线并行：GPipe、1F1B、交错调度、zero bubble 与 DualPipe」那一页。长序列怎样切，见「上下文并行：Ring Attention、Ulysses 与因果负载均衡」那一页。MoE 的 expert 怎样分到卡上，见「专家并行与 all-to-all：dispatch / combine、DeepEP 与训练时的负载」那一页。模型状态怎样切到数据并行的卡上，见「ZeRO-1/2/3 与 FSDP」那一页。每层的激活怎样记账，见「激活显存与重计算：每层激活的账、选择性重算与 offload」那一页。数据并行的梯度怎样 all-reduce、和反向重叠，见「集合通信与数据并行：通信原语、all-reduce 的算法与 DDP 的分桶」那一页。MFU 和训练时间怎样估，见「参数量与 FLOPs（6ND）」那一页。

## 图示

<ParallelPlanExplorer client:visible />

上面那根条是每张卡的显存，从左往右是参数、梯度、优化器状态和激活，虚线是 80 GB；下面那根条是一步的时间，从左往右是计算（MFU 的上限）、重算多做的前向和 bubble。每根条右边是每段一个小色块，顺序和条里一样，窄的段也可以指着它的色块。指着一段，这一段、它的色块和它那一行读数一起亮起来，本页「手撕」一节的代码里对应的那一行也亮；张量并行、数据并行和流水线的通信只有读数和代码行。默认是 8 × 1 × 8、ZeRO-1、选择性重算：参数 17.5 GB、梯度 17.5 GB、优化器状态 13.1 GB、激活 11.4 GB，合计 59.5 GB，放得下；没有 bubble，重算多做的前向占一步的 7.14%，MFU 的上限是 92.9%；张量并行每张卡每步发 1.20 TB，数据并行 30.6 GB。拖到 1 × 8 × 8，激活是 91.3 GB，合计 139 GB，放不下，bubble 是 17.9%；再换整层重算，合计 53.5 GB，MFU 的上限降到 61.5%。1 × 1 × 64 只有 ZeRO-3 加整层重算放得下（22.9 GB），数据并行每张卡每步发 1.65 TB；8 × 8 × 1 没有数据并行，ZeRO 不起作用。

<Callout type="warn">

图是示意：一个 GPT 式的 70B 模型（$\Psi = 7\times10^{10}$，$h = 8192$、$a = 64$、$L = 80$，不是 Llama 2 70B 的 GQA 和 SwiGLU），$s = 4096$、$b = 1$，64 张 80 GB 的卡，全局 batch 256 条序列。显存按 1 GB 等于 $10^9$ 字节，激活按 2205.05198 v1 §4 的账，$t > 1$ 时都开序列并行；嵌入和输出层的激活、通信缓冲、FSDP 临时拼出的整层参数和显存碎片都不画。一步的时间只扣 bubble 和重算多做的运算，没算通信和掉队的卡，所以计算那一段只是 MFU 的上限。通信按 BF16 和 ring 的 $(t - 1)/t$、$(N_{\text{DP}} - 1)/N_{\text{DP}}$ 算，序列并行反向时多出的 all-gather 不算。图里的数都按这些设定精确算出。

</Callout>

## 推导

**记号。** $t$、$p$、$N_{\text{DP}}$ 是张量并行、流水线并行和数据并行的度（2104.04473 v5 §3.1 记作 $t$、$p$、$d$），$N = tpN_{\text{DP}}$ 是卡数；上下文并行和专家并行的度写成文字。$m$ 是一条流水线一步的 micro-batch 数，$b$ 是 micro-batch 的大小（序列条数），$B = N_{\text{DP}}\,b\,m$ 是全局 batch（一步的序列条数），$v$ 是交错时每张卡上的 chunk 数。$\Psi$ 是参数量，$s$ 是序列长度，$h$ 是隐藏维度，$a$ 是 attention 的头数，$L$ 是层数。字节数按 BF16 的参数和梯度各 2 字节、优化器状态 12 字节、16 位的激活每个元素 2 字节、dropout 的 mask 每个元素 1 字节算，1 GB 是 $10^9$ 字节；通信按每张卡发出的字节算，含 ring 的 $(t - 1)/t$ 和 $(N_{\text{DP}} - 1)/N_{\text{DP}}$。「ZeRO-1/2/3 与 FSDP」那一页的 $N$ 是数据并行的卡数（本页的 $N_{\text{DP}}$），$A$ 是一个 optimizer step 里累积的 micro-batch 数（本页的 $m$），它的代码里 $s$ 是 ring 的第几轮。「集合通信与数据并行：通信原语、all-reduce 的算法与 DDP 的分桶」那一页的 $N$ 是参与集合通信的卡数，$A$ 也是累积的 micro-batch 数，$s$ 是 ring 的步号，$a$ 是第几个 micro-batch，Thakur 等的 $p$ 是卡数。「上下文并行：Ring Attention、Ulysses 与因果负载均衡」那一页的 $N$ 是上下文并行一组里的卡数，$B$ 是 Ring Attention 论文记的带宽。「流水线并行：GPipe、1F1B、交错调度、zero bubble 与 DualPipe」那一页的 $B$ 是 DeepSeek-V3 技术报告表 2 里一个完整的反向 chunk 的时间，它把全局 batch 写成文字，$m$、$v$、$p$ 和本页一样。「激活显存与重计算：每层激活的账、选择性重算与 offload」那一页照 2205.05198 把交错的 chunk 数记作 $m$（本页的 $v$），$v$ 是词表大小，$B$ 是论文附录 A 里的 micro-batch 大小（本页的 $b$）。「张量并行与序列并行：Megatron 的列切、行切与 SP」那一页的 $m$ 是一个位置上 logit 的最大值，$B$ 是 MLP 的第二个矩阵。「Batch 大小与梯度噪声尺度：临界 batch 与换 batch 的规则」那一页的 $B$ 也是一步的 batch 大小，按样本数计，一条序列算一个样本时就是本页的 $B$。「参数量与 FLOPs（6ND）」那一页的 $N$ 是参数量（本页的 $\Psi$），$T$ 是上下文长度（本页的 $s$），$d$ 是隐藏维度，$H$ 是 head 数。计算题里照 2204.02311 v5 附录 B 写的 $6LH(2QT)$ 中，$L$、$H$、$Q$、$T$ 是层数、头数、每个头的维度和序列长度；照 2104.04473 v5 附录写的 $4\times(24Bsh^2 + 4Bs^2h)$ 中，$B$ 是论文的 batch 大小。本页读的论文版本是 2104.04473 v5、2201.12023 v3、2204.02311 v5、2205.05198 v1、2402.15627 v1、2407.21783 v3、2410.06511 v3、2412.19437 v2 和 2504.14960 v3。

**显存。** 每张卡存 $\Psi/(tp)$ 个参数的模型状态，ZeRO-1 把优化器状态、ZeRO-2 再把梯度、ZeRO-3 再把参数在 $N_{\text{DP}}$ 张卡之间切：

$$
\begin{aligned}
\text{DDP} &= \frac{\Psi}{tp}\,(2 + 2 + 12) \\
\text{ZeRO-3} &= \frac{\Psi}{tp}\cdot\frac{16}{N_{\text{DP}}} = \frac{16\Psi}{N}
\end{aligned}
$$

一层存下的激活按 2205.05198 v1 §4（开序列并行），1F1B 的第一级存 $\min(m, p)$ 个 micro-batch、每个 $L/p$ 层：

$$
\begin{aligned}
\text{一层，不重算} &= \frac{sbh}{t}\Big(34 + \frac{5as}{h}\Big) \\
\text{一层，选择性重算} &= \frac{34sbh}{t} \\
\text{一层，整层重算} &= 2sbh \\
\text{第一级存的层数} &= \frac Lp\min(m, p)
\end{aligned}
$$

$m \ge p$ 时第一级是 $L$ 层的量，和 $p$ 无关；交错的调度在 $m \ge 2p$ 时是 $L(1 + (p - 1)/(pv))$ 层（2205.05198 v1 §4.2.3）。每张卡的显存是模型状态加第一级的激活，再加没画进来的几项。

**bubble 和 batch。** 2104.04473 v5 §3.1、§2.2.1：

$$
\begin{aligned}
m &= \frac{B}{N_{\text{DP}}\,b} \\
\text{bubble 占一步} &= \frac{p - 1}{m + p - 1}
\end{aligned}
$$

交错 $v$ 个 chunk 时是 $(p - 1)/(vm + p - 1)$。$B$、$b$ 和 $p$ 不变时，$N_{\text{DP}}$ 越大，$m$ 越小，bubble 越大；$t = 1$、卡数不变时（§3.3.1），$p = N/N_{\text{DP}}$，bubble 是理想时间的 $(N - N_{\text{DP}})\,b/B$，$N_{\text{DP}}$ 越大越小。

**通信。** 一步里每张卡发出的元素数（本页的模型；数据并行那一行是 DDP 和 ZeRO-1，流水线那一行是相邻两级之间一个方向）：

$$
\begin{aligned}
\text{张量并行} &= m\cdot\frac Lp\cdot8bsh\,\frac{t - 1}{t} \\
\text{数据并行} &= 2\cdot\frac{\Psi}{tp}\cdot\frac{N_{\text{DP}} - 1}{N_{\text{DP}}} \\
\text{流水线} &= m\cdot\frac{bsh}{t}
\end{aligned}
$$

张量并行每层每个 micro-batch 前向、反向各 2 次 all-reduce，每次 $bsh$ 个元素，按 ring 每张卡发 $8bsh(t - 1)/t$ 个（2104.04473 v5 §3.2）；整层重算时重算的前向再多 2 次。数据并行的 ZeRO-2 每个 micro-batch 都 reduce-scatter 梯度、最后 all-gather 一次参数，是 $(m + 1)\Psi/(tp)$ 再乘 ring 的因子，ZeRO-3 每个 micro-batch 要 $3\Psi/(tp)$（见「ZeRO-1/2/3 与 FSDP」那一页）。流水线开张量并行时用 §4.1 的 scatter/gather，每张卡只传 $1/t$。

**MFU 和 HFU。** 2204.02311 v5 附录 B、2205.05198 v1 附录 A：

$$
\begin{aligned}
\text{MFU} &= \frac{\text{每秒 token 数}\times(6\Psi + 12Lsh)}{N\times\text{单卡峰值}} \\
\frac{\text{HFU}}{\text{MFU}} &= \frac{1 + s/3h}{1 + s/6h}\ \ (\text{选择性重算})
\end{aligned}
$$

后一个式子是附录 A 的式 8 比式 7、去掉词表那一项；整层重算多一遍前向，Transformer 层的运算是不重算时的 $4/3$（本页推的）。图里一步的时间只扣 bubble 和重算：MFU 的上限是 $(1 - \text{bubble})$ 除以 HFU/MFU。

**怎么定（本页的读法）。** 一、张量并行在节点内，$t$ 取整除头数、不超过一个节点卡数的值；二、$tp$ 加上 ZeRO 和重算，调到每张卡放得下，长序列时加上下文并行，MoE 加专家并行；三、剩下的卡给数据并行，看 $m = B/(N_{\text{DP}}\,b)$ 够不够大，不够时减小 $p$ 或用交错的调度；四、按 Llama 3 的 [TP, CP, PP, DP] 从里往外放到网络上，最后测吞吐算 MFU。

## 手撕

纯 Python，本页可选的解法，没有手撕题。`feasible` 判断一个配置 $(t, p, N_{\text{DP}})$ 可不可行；`model_state_bytes`、`layer_activation_bytes` 和 `first_stage_layers` 给出每张卡的模型状态和激活；`bubble_share`、`hfu_over_mfu` 和 `step_shares` 给出一步的时间怎样分（示意）；`train_flops_per_token` 和 `mfu` 由吞吐算 MFU；`comm_bytes` 是一步里每张卡发的字节；`fitting_configs` 把这些拼起来，列出放得下的配置。守卫用到文件开头的 `_check_pos_ints`、`_check_pos_real`、`_check_zero`、`_check_recompute` 和 `_check_pmv`（个数和度是正整数，峰值、吞吐和显存是有限的正数，ZeRO 的级是 0 到 3，重算是 `'none'`、`'sel'` 或 `'full'`，交错时 $m$ 是 $p$ 的倍数），报错信息里的数用文件开头的 `_js` 照 TypeScript 的 `String` 打印。文件后面是图的孪生 `figure_*`；只用标准库的 `math`、`numbers`、`decimal`、`fractions`。

<AnnotatedCode src="distributed/parallel_plan.py" region="main" />

测试（`solutions/distributed/test_parallel_plan.py`，在 `torch` 2.12.0 和 2.15.0 的两套环境里都跑过）核对：可行的配置每一条条件单独不满足时都不可行；每张卡的模型状态和「ZeRO-1/2/3 与 FSDP」那一页的 112 / 38.5 / 26.25 / 14 GB（7B、8 张卡）、1120 GB、约 155 GB 和 17.5 GB（70B、64 张卡）一样，也在那一页的正文里找这些式子；一层的激活和 `activation_recompute.py` 的 `activation_bytes`、`full_recompute_bytes` 一样（三种形状，$s$ 取 1024 到 8192，$t$ 取 1、2、4、8，$b$ 取 1 和 2）；第一级存的层数和 `pipeline_schedules.py` 的闭式一样（1F1B 的 $p$ 取 1 到 8、$m$ 取 1 到 24，交错的 $v$ 取 2 到 4），GPT-3 按 2205.05198 表 3 切是 124 层；bubble 和闭式、`micro_batches` 一样，7/39、7/23、7/15，卡数不变时的 $(N - N_{\text{DP}})\,b/B$；HFU/MFU 的 14/13 和 4/3，表 1 那一行的 0.750 和 39.2%，PaLM 的 1.25；计算题的 47.6%、44.2%、63.4%、51.2%，用 `params_flops.py` 数出 Llama 2 7B 的参数再算出 39.1%；通信和 `tensor_parallel.py` 的 `tp_comm_bytes`、`pipeline_schedules.py` 的 `p2p_bytes` 一样，数据并行是 $2\Psi$、$(m + 1)\Psi$、$3m\Psi$ 乘 ring 的因子，ZeRO-3 每个 micro-batch 420 GB；放得下的配置；页面上计算题、对比题和「图示」一节的数（由图的孪生和解法的函数算出，再在页面的源文件里找）；别的解法都按文件路径读，不改 `sys.path`；守卫的两侧；图的孪生和 `src/lib/parallel-plan.ts` 的读数在全部 60 种设定上逐个对上（读单元测试里的那张表和 lib 的常数来比），守卫和错误信息一样（每一句也在 lib 里找，`_js` 打印的数按字面的值核对），字节数离四舍五入的中点最近的是 298.49370912 GB，差末位的 0.0063。
```

页面里的数都有出处：$m = B/(N_{\text{DP}}\,b)$、1F1B 的 bubble、§3.3.1 的 $(N - N_{\text{DP}})\,b/B$、张量并行的 all-reduce、scatter/gather、Takeaway #1 到 #3、§3.4 的最优 $b$、§5.4.1 和表 1 的 163 TFLOP/s、52% 读 2104.04473 v5；激活的 $sbh(34 + 5as/h)$、序列并行、选择性和整层重算、交错时第一级的 $L(1 + (p - 1)/(pv))$、附录 A 的式 7 和式 8、§6.3 的 HFU 和 530B 的 37.83 / 39.15 秒、56.0% / 54.2% 读 2205.05198 v1；MFU 的定义、$6\Psi + 6LH(2QT)$、46.2% / 57.8% 和重算的 75% 读 2204.02311 v5（§4.1、附录 B）；Llama 3 的 [TP, CP, PP, DP]、表 4 的 43%、41%、38% 和 $8\times16\times16\times8$（v3 的数，v1 和 v2 印的数据并行是 4）、FSDP 和不开激活检查点的 8K 序列读 2407.21783 v3（§3.3.2、§3.3.3）；MegaScale 表 2 的 59.1% 到 55.2% 和 `Megatron-LM` 的 48.7% 到 41.2%、表 3 的 58.0% 和 59.5%、§3.2 读 2402.15627 v1；TorchTitan 读 2410.06511 v3 的 §3.3.1、§3.3.2、§3.3.4；Alpa 读 2201.12023 v3 的摘要；DeepSeek-V3 的 2,048 张 H800、16 路流水线、64 路专家并行和 ZeRO-1 读 2412.19437 v2 §3.2；MoE Parallel Folding 读 2504.14960 v3 §3.2。计算题、对比题和「图示」一节的数（每层的激活、合计、bubble、MFU 的上限、通信、7.67%、47.6%、44.2%、63.4%、51.2%、0.750、39.2%、21.9% / 18.8% / 12.5%、59.5 GB 剩下的 20 GB 多）都是本页算的，pytest 用解法和图的孪生算出来再在本页的源文件里找；21,000 个 token 每秒是示意的数。2609.14306、2611.08660 和 doi `10.1145/3839112` 只在追问里，只看了摘要。

Step 4 跳过的那一个测试现在跑：`npm run test:py -- solutions/distributed/test_parallel_plan.py`，两个 Python 上都是 `12 passed`。

- [ ] **Step 9: zero-fsdp、activation-recompute、pipeline-parallel、tensor-parallel、context-parallel、collectives-ddp、batch-size-noise-scale、fp8-training 和它们的 spec、README**

先建页面再改别的页的 `related`：`related` 要指向已有的页面，而且必须双向，构建才过。

`src/content/topics/distributed/zero-fsdp.mdx`，related 加上 parallelism-planning（第 8 个）：

原文：

```yaml
related: [ppo-dpo-grpo, mlp-backprop, rl-frameworks, lora, optimizer-memory, collectives-ddp, activation-recompute]
```

改成：

```yaml
related: [ppo-dpo-grpo, mlp-backprop, rl-frameworks, lora, optimizer-memory, collectives-ddp, activation-recompute, parallelism-planning]
```

`src/content/topics/distributed/zero-fsdp.mdx`，zero-choose-70b 的 TP + FSDP 一项末尾加指向新页的一句：

原文：

```markdown
张量并行每层怎样切、通信多少，见「张量并行与序列并行：Megatron 的列切、行切与 SP」那一页。
```

改成：

```markdown
张量并行每层怎样切、通信多少，见「张量并行与序列并行：Megatron 的列切、行切与 SP」那一页。把显存、bubble 和通信放在一起比张量、流水线和数据并行的几种组合，见「并行策略怎么定：显存估算、MFU 与 3D / 4D 并行的组合」那一页。
```

`src/content/topics/distributed/zero-fsdp.mdx`，「记号」点名新页的 N、m、s（本页的 N、A）：

原文：

```markdown
本页读的论文版本是 1710.03740 v3
```

改成：

```markdown
「并行策略怎么定：显存估算、MFU 与 3D / 4D 并行的组合」那一页的 $N$ 是所有的卡数（张量、流水线和数据并行的度之积，本页的 $N$ 在那一页记作 $N_{\text{DP}}$），$m$ 是一条流水线一步的 micro-batch 数（本页的 $A$），$s$ 是序列长度。本页读的论文版本是 1710.03740 v3
```

`tests/e2e/zero-fsdp.spec.ts`，「记号」的公式清单末尾多了新页那半句的 N、N、N_DP、m、A、s：

原文：

```ts
'W', 'N', 's', 'j', 'k', '\\beta']);
```

改成：

```ts
'W', 'N', 's', 'j', 'k', '\\beta', 'N', 'N', 'N_{\\text{DP}}', 'm', 'A', 's']);
```

`src/content/topics/distributed/activation-recompute.mdx`，related 加上 parallelism-planning（第 6 个）：

原文：

```yaml
related: [zero-fsdp, tensor-parallel, mlp-backprop, flash-attention, pipeline-parallel]
```

改成：

```yaml
related: [zero-fsdp, tensor-parallel, mlp-backprop, flash-attention, pipeline-parallel, parallelism-planning]
```

`src/content/topics/distributed/activation-recompute.mdx`，推导里 HFU 和 MFU 的那一段末尾加指向新页的一句：

原文：

```markdown
论文的方法（序列并行加选择性重算）是 $1 + s/6h$（§6.3）。
```

改成：

```markdown
论文的方法（序列并行加选择性重算）是 $1 + s/6h$（§6.3）。由吞吐算 MFU、把重算和 bubble 一起算进一步的时间，见「并行策略怎么定：显存估算、MFU 与 3D / 4D 并行的组合」那一页。
```

`src/content/topics/distributed/activation-recompute.mdx`，「记号」点名新页的 m、v、B、N：

原文：

```markdown
字节数按 16 位的激活每个元素 2 字节
```

改成：

```markdown
「并行策略怎么定：显存估算、MFU 与 3D / 4D 并行的组合」那一页的 $m$ 是一条流水线一步的 micro-batch 数，交错的 chunk 数记作 $v$（本页的 $m$），$B$ 是全局 batch（一步的序列条数），$N$ 是所有的卡数。字节数按 16 位的激活每个元素 2 字节
```

`tests/e2e/activation-recompute.spec.ts`，相关的测试：测试名加上 parallelism-planning：

原文：

```ts
test('zero-fsdp, tensor-parallel, mlp-backprop, flash-attention and pipeline-parallel list it as related both ways,
```

改成：

```ts
test('zero-fsdp, tensor-parallel, mlp-backprop, flash-attention, pipeline-parallel and parallelism-planning list it as related both ways,
```

`tests/e2e/activation-recompute.spec.ts`，相关的测试：related 多一页 parallelism-planning：

原文：

```ts
expect(related).toEqual(['zero-fsdp', 'tensor-parallel', 'mlp-backprop', 'flash-attention', 'pipeline-parallel']);
```

改成：

```ts
expect(related).toEqual(['zero-fsdp', 'tensor-parallel', 'mlp-backprop', 'flash-attention', 'pipeline-parallel', 'parallelism-planning']);
```

`src/content/topics/distributed/pipeline-parallel.mdx`，related 加上 parallelism-planning：

原文：

```yaml
related: [activation-recompute, context-parallel, expert-parallel]
```

改成：

```yaml
related: [activation-recompute, context-parallel, expert-parallel, parallelism-planning]
```

`src/content/topics/distributed/pipeline-parallel.mdx`，推导里讲全局 batch 的那一段末尾加指向新页的一句：

原文：

```markdown
下一级再在节点内 all-gather。
```

改成：

```markdown
下一级再在节点内 all-gather。全局 batch、卡数和每种并行的度怎样一起定，见「并行策略怎么定：显存估算、MFU 与 3D / 4D 并行的组合」那一页。
```

`src/content/topics/distributed/pipeline-parallel.mdx`，「记号」末尾点名新页的 B、N：

原文：

```markdown
$B$ 是 Ring Attention 论文记的带宽。
```

改成：

```markdown
$B$ 是 Ring Attention 论文记的带宽。「并行策略怎么定：显存估算、MFU 与 3D / 4D 并行的组合」那一页把全局 batch 记作 $B = N_{\text{DP}}\,b\,m$，$N = tpN_{\text{DP}}$ 是所有的卡数，$m$、$v$、$p$、$b$ 和本页一样。
```

`tests/e2e/pipeline-parallel.spec.ts`，相关的测试：测试名加上 parallelism-planning：

原文：

```ts
test('activation-recompute, context-parallel and expert-parallel list it as related both ways,
```

改成：

```ts
test('activation-recompute, context-parallel, expert-parallel and parallelism-planning list it as related both ways,
```

`tests/e2e/pipeline-parallel.spec.ts`，相关的测试：related 多一页 parallelism-planning：

原文：

```ts
expect(related).toEqual(['activation-recompute', 'context-parallel', 'expert-parallel']);
```

改成：

```ts
expect(related).toEqual(['activation-recompute', 'context-parallel', 'expert-parallel', 'parallelism-planning']);
```

`src/content/topics/distributed/tensor-parallel.mdx`，related 加上 parallelism-planning：

原文：

```yaml
related: [collectives-ddp, activation-recompute, rl-frameworks, context-parallel]
```

改成：

```yaml
related: [collectives-ddp, activation-recompute, rl-frameworks, context-parallel, parallelism-planning]
```

`src/content/topics/distributed/tensor-parallel.mdx`，「记号」点名新页的 m、B：

原文：

```markdown
「参数量与 FLOPs（6ND）」那一页用 $d$ 表示隐藏维度
```

改成：

```markdown
「并行策略怎么定：显存估算、MFU 与 3D / 4D 并行的组合」那一页的 $m$ 是一条流水线一步的 micro-batch 数，$B$ 是全局 batch（一步的序列条数）。「参数量与 FLOPs（6ND）」那一页用 $d$ 表示隐藏维度
```

`tests/e2e/tensor-parallel.spec.ts`，相关的测试：related 多一页 parallelism-planning：

原文：

```ts
expect(related).toEqual(['collectives-ddp', 'activation-recompute', 'rl-frameworks', 'context-parallel']);
```

改成：

```ts
expect(related).toEqual(['collectives-ddp', 'activation-recompute', 'rl-frameworks', 'context-parallel', 'parallelism-planning']);
```

`src/content/topics/distributed/context-parallel.mdx`，related 加上 parallelism-planning：

原文：

```yaml
related: [tensor-parallel, flash-attention, pipeline-parallel, expert-parallel]
```

改成：

```yaml
related: [tensor-parallel, flash-attention, pipeline-parallel, expert-parallel, parallelism-planning]
```

`src/content/topics/distributed/context-parallel.mdx`，「记号」点名新页的 N、B：

原文：

```markdown
本页读的论文版本是 2105.13120 v3
```

改成：

```markdown
「并行策略怎么定：显存估算、MFU 与 3D / 4D 并行的组合」那一页的 $N$ 是所有的卡数（张量、流水线和数据并行的度之积），上下文并行的度和每张卡的峰值写成文字，$B$ 是全局 batch（一步的序列条数）。本页读的论文版本是 2105.13120 v3
```

`tests/e2e/context-parallel.spec.ts`，相关的测试：测试名加上 parallelism-planning：

原文：

```ts
test('tensor-parallel, flash-attention, pipeline-parallel and expert-parallel list it as related both ways,
```

改成：

```ts
test('tensor-parallel, flash-attention, pipeline-parallel, expert-parallel and parallelism-planning list it as related both ways,
```

`tests/e2e/context-parallel.spec.ts`，相关的测试：related 多一页 parallelism-planning：

原文：

```ts
expect(related).toEqual(['tensor-parallel', 'flash-attention', 'pipeline-parallel', 'expert-parallel']);
```

改成：

```ts
expect(related).toEqual(['tensor-parallel', 'flash-attention', 'pipeline-parallel', 'expert-parallel', 'parallelism-planning']);
```

`src/content/topics/distributed/collectives-ddp.mdx`，related 加上 parallelism-planning：

原文：

```yaml
related: [zero-fsdp, tensor-parallel, batch-size-noise-scale, expert-parallel]
```

改成：

```yaml
related: [zero-fsdp, tensor-parallel, batch-size-noise-scale, expert-parallel, parallelism-planning]
```

`src/content/topics/distributed/collectives-ddp.mdx`，「记号」点名新页的 N、m、p、a、s：

原文：

```markdown
「Batch 大小与梯度噪声尺度：临界 batch 与换 batch 的规则」那一页的 $D$ 是 token 数
```

改成：

```markdown
「并行策略怎么定：显存估算、MFU 与 3D / 4D 并行的组合」那一页的 $N$ 是所有的卡数（张量、流水线和数据并行的度之积），$m$ 是一条流水线一步的 micro-batch 数（本页的 $A$），$p$ 是流水线的级数，$a$ 是 attention 的头数，$s$ 是序列长度。「Batch 大小与梯度噪声尺度：临界 batch 与换 batch 的规则」那一页的 $D$ 是 token 数
```

`tests/e2e/collectives-ddp.spec.ts`，相关的测试：related 多一页 parallelism-planning：

原文：

```ts
expect(related).toEqual(['zero-fsdp', 'tensor-parallel', 'batch-size-noise-scale', 'expert-parallel']);
```

改成：

```ts
expect(related).toEqual(['zero-fsdp', 'tensor-parallel', 'batch-size-noise-scale', 'expert-parallel', 'parallelism-planning']);
```

`src/content/topics/optimization/batch-size-noise-scale.mdx`，「记号」点名新页的 B（同一个量，按序列条数计）：

原文：

```markdown
$G_{\text{est}}$ 是一个 batch 的平均梯度。
```

改成：

```markdown
$G_{\text{est}}$ 是一个 batch 的平均梯度。「并行策略怎么定：显存估算、MFU 与 3D / 4D 并行的组合」那一页的 $B$ 也是一步的 batch 大小，按序列条数计，一条序列算一个样本。
```

`src/content/topics/distributed/fp8-training.mdx`，related 加上 parallelism-planning（第 5 个）：

原文：

```yaml
related: [activation-fp8-fp4, expert-parallel, optimizer-memory, train-inference-mismatch]
```

改成：

```yaml
related: [activation-fp8-fp4, expert-parallel, optimizer-memory, train-inference-mismatch, parallelism-planning]
```

`tests/e2e/fp8-training.spec.ts`，相关的测试：related 多一页 parallelism-planning：

原文：

```ts
  expect(related).toEqual(['activation-fp8-fp4', 'expert-parallel', 'optimizer-memory', 'train-inference-mismatch']);
```

改成：

```ts
  expect(related).toEqual(['activation-fp8-fp4', 'expert-parallel', 'optimizer-memory', 'train-inference-mismatch', 'parallelism-planning']);
```

`tests/e2e/fp8-training.spec.ts`，首页卡片的数改由本页的 spec 钉，这里删掉那三行（模块页的前 8 页照旧核对）：

原文：

```ts
  await expect(page.locator('article[data-topic="fp8-training"]')).toContainText('5 道面试题 · 含手撕');
  // 首页的「分布式训练 / Infra」卡片：8 个知识点、6 + 6 + 6 + 5 + 6 + 5 + 5 + 5 = 44 道题
  await page.goto('');
  await expect(page.locator('a[data-module="distributed"]')).toContainText('8 个知识点 · 44 题');
```

改成：

```ts
  await expect(page.locator('article[data-topic="fp8-training"]')).toContainText('5 道面试题 · 含手撕');
```

`README.md`，联动 key 的清单加上 parallelism-planning 的十个 key：

原文：

```markdown
最后一行读数没有 key）；ppo-dpo-grpo 的
```

改成：

```markdown
最后一行读数没有 key）；parallelism-planning 的 `param`、`grad`、`optim`、`act`（显存条里的那一段、它的色块、接指针的矩形和一行读数，对 `parallel_plan.py` 里 `model_state_bytes` 算这一项的那一行和 `layer_activation_bytes` 的 return）、`compute`、`recomp`、`bubble`（时间条里的那一段、它的色块、接指针的矩形和一行读数，对 `step_shares` 算 MFU 上限的那一行、`hfu_over_mfu` 里选择性重算的那一行和 `bubble_share` 的 return）、`tp`、`dp`、`pp`（只有一行读数，对 `comm_bytes` 里算这一项的那一行）；ppo-dpo-grpo 的
```

`README.md`，解法清单加上 parallel_plan.py：

原文：

```markdown
守卫和错误信息一样（`_js` 打印的数按字面的值核对））、`alignment-rl/ppo_dpo_grpo.py`
```

改成：

```markdown
守卫和错误信息一样（`_js` 打印的数按字面的值核对））、`distributed/parallel_plan.py`（纯 Python，用 `fractions` 精确地算，parallelism-planning 的可选解法，没有手撕题；可行的配置、每张卡的模型状态、一层的激活（2205.05198 v1 §4）、1F1B 和交错时第一级存的层数、bubble、HFU/MFU、MFU、一步里每张卡发的字节和放得下的配置，图里的读数用 `figure_readouts` 算。测试核对每一条可行条件；模型状态和 zero-fsdp 那一页的 7B、8 张卡和 70B、64 张卡的数一样（也在那一页的正文里找）；一层的激活和 `activation_recompute.py` 的 `activation_bytes`、`full_recompute_bytes` 一样（三种形状，s 取 1024 到 8192，t 取 1、2、4、8，b 取 1 和 2）；第一级的层数和 bubble 和 `pipeline_schedules.py` 的 `closed_form`、`micro_batches` 一样（p 取 1 到 8，交错的 v 取 2 到 4）；HFU/MFU 的 14/13 和 4/3，2104.04473 v5 表 1 那一行的 0.750 和 39.2%，PaLM 的 1.25；用 `params_flops.py` 数出 Llama 2 7B 的参数算出 39.1%；通信和 `tensor_parallel.py` 的 `tp_comm_bytes`、`pipeline_schedules.py` 的 `p2p_bytes` 一样；页面上计算题、对比题和图示一节的数；别的解法都按文件路径读；守卫的两侧；图的孪生和 `src/lib/parallel-plan.ts` 的读数在全部 60 种设定上逐个对上，守卫和错误信息一样（`_js` 打印的数按字面的值核对））、`alignment-rl/ppo_dpo_grpo.py`
```

- [ ] **Step 10: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/parallelism-planning.spec.ts tests/e2e/zero-fsdp.spec.ts tests/e2e/activation-recompute.spec.ts tests/e2e/pipeline-parallel.spec.ts tests/e2e/tensor-parallel.spec.ts tests/e2e/context-parallel.spec.ts tests/e2e/collectives-ddp.spec.ts tests/e2e/batch-size-noise-scale.spec.ts tests/e2e/fp8-training.spec.ts tests/e2e/home.spec.ts`
Expected：`145 page(s) built`；`131 passed`、`1 skipped`，0 failed（本页的 spec 是 `14 passed`）。

E2E 也要抓得住典型的错误。每次只做一处修改，`npm run build` 后跑 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/parallelism-planning.spec.ts`，看到失败后恢复（先 `cp` 到 `.superpowers/sdd/15c-logs/task-4/`，看完 `cp` 回来，再 `cmp`）；最后一条改完恢复以后再 `npm run build` 一次：

1. `.viz-svg [data-hl-on] .ppx__seg, .viz-svg [data-hl-on] .ppx__chip { stroke: var(--link-hl); stroke-width: 2px; }` 改成 `.viz-svg [data-hl-on] .ppx__seg, .viz-svg [data-hl-on] .ppx__chip { stroke: var(--link-hl); stroke-width: 1.5px; }`（`src/styles/viz.css`，点亮时描 1.5px）：`2 failed`
2. `.viz-svg [data-hl-on] .ppx__seg, .viz-svg [data-hl-on] .ppx__chip { stroke: var(--link-hl); stroke-width: 2px; }` 改成 `[data-hl-on] .ppx__seg, [data-hl-on] .ppx__chip { stroke: var(--link-hl); stroke-width: 2px; }`（`src/styles/viz.css`，点亮的规则去掉 .viz-svg 前缀，不如平时的描边具体）：`2 failed`
3. `[data-hl-on] .ppx__slot { fill: transparent; stroke: none; stroke-width: 0; pointer-events: all; }` 改成 `[data-hl-on] .ppx__slot { fill: transparent; stroke: none; pointer-events: all; }`（`src/styles/viz.css`，接指针的矩形没有 stroke-width: 0）：`2 failed`
4. `.viz-svg .ppx__hit, .viz-svg .ppx__slot, .viz-svg [data-hl-on] .ppx__hit, .viz-svg [data-hl-on] .ppx__slot {` 改成 `.viz-svg .ppx__hit, .viz-svg .ppx__slot {`（`src/styles/viz.css`，接指针的矩形没有 [data-hl-on] 的那一半，点亮时描 --link-hl）：`2 failed`
5. `.viz-svg .ppx__axis, .viz-svg .ppx__cap, .viz-svg .ppx__seg, .viz-svg .ppx__swatch` 改成 `.viz-svg .ppx__axis, .viz-svg .ppx__cap, .viz-svg .ppx__swatch`（`src/styles/viz.css`，看得见的段接指针）：`2 failed`
6. `.ppx__seg--optim { fill: var(--viz-latent); fill-opacity: 0.55; }` 改成 `.ppx__seg--optim { fill: var(--warn); fill-opacity: 0.55; }`（`src/styles/viz.css`，优化器状态用了点亮描边的 --warn）：`2 failed`
7. `.ppx__seg--grad { fill: var(--ok); }` 改成 `.ppx__seg--grad { fill: var(--accent); }`（`src/styles/viz.css`，梯度和参数一个颜色）：`2 failed`
8. `.ppx__seg--bubble { fill: var(--viz-muted); fill-opacity: 0.4; }` 改成 `.ppx__seg--bubble { fill: var(--viz-muted); fill-opacity: 0.6; }`（`src/styles/viz.css`，bubble 深了）：`2 failed`
9. `.ppx__seg, .ppx__chip { stroke: var(--surface); stroke-width: 0.5; }` 改成 `.ppx__seg, .ppx__chip { stroke: var(--border); stroke-width: 0.5; }`（`src/styles/viz.css`，平时的描边换成 --border）：`2 failed`
10. `.ppx__row-read[data-hl-on] { background:` 改成 `.ppx__row-read[data-hl] { background:`（`src/styles/viz.css`，每一行读数都有底色）：`2 failed`
11. `html[data-hl-active]:not(:has(.ppx__set--act[data-hl-on])) .viz-svg .ppx__pair--act { opacity: 0.25; }` 改成 `html[data-hl-active]:not(:has(.ppx__set--act[data-hl-on])) .viz-svg .ppx__pair--act { opacity: 0.5; }`（`src/styles/viz.css`，激活那一对变淡得不够）：`4 failed`
12. `.viz-explorable:has(.ppx) .viz-slider { grid-template-columns: auto minmax(100px, 1fr) 6.5em; }` 改成 `.viz-explorable:has(.ppx) .viz-slider { grid-template-columns: auto minmax(100px, 1fr) 4.5em; }`（`src/styles/viz.css`，取值的一列回到默认的 4.5em，「1 × 1 × 64」放不下）：`1 failed`
13. `.ppx__read b { color: var(--accent); white-space: nowrap; }` 改成 `.ppx__read b { color: var(--text); white-space: nowrap; }`（`src/styles/viz.css`，读数的数不是主色）：`2 failed`
14. `每张卡的合计是 59.5 GB、70.9 GB、139 GB，` 改成 `每张卡的合计是 59.5 GB、70.9 GB、138 GB，`（`src/content/topics/distributed/parallelism-planning.mdx`，对比题的合计错一位）：`2 failed`
15. `bubble 是理想时间的 21.9%、18.8%、12.5%` 改成 `bubble 是理想时间的 21.9%、18.8%、12.6%`（`src/content/topics/distributed/parallelism-planning.mdx`，卡数不变时的 bubble 错一位）：`2 failed`
16. `MFU 从 58.0% 升到 59.5%` 改成 `MFU 从 58.0% 升到 59.6%`（`src/content/topics/distributed/parallelism-planning.mdx`，MegaScale 表 3 的数错一位）：`2 failed`
17. `2026 年的 2611.08660（12 位作者，只看了摘要）` 改成 `2026 年的 2611.08660（11 位作者，只看了摘要）`（`src/content/topics/distributed/parallelism-planning.mdx`，作者数错）：`2 failed`
18. `MegaScale（2402.15627 v1 表 2）` 改成 `MegaScale（2402.15627 表 2）`（`src/content/topics/distributed/parallelism-planning.mdx`，少了版本）：`2 failed`
19. `表 1 那一行的 0.750 和 39.2%` 改成 `表 1 那一行的 0.751 和 39.2%`（`src/content/topics/distributed/parallelism-planning.mdx`，测试一段的数错一位）：`2 failed`
20. `最后看 MFU，模型 FLOPs 的吞吐占所有卡峰值的比例。` 改成 `最后看 MFU（2611.08660 也讲到），模型 FLOPs 的吞吐占所有卡峰值的比例。`（`src/content/topics/distributed/parallelism-planning.mdx`，窗口里的论文进了正文）：`2 failed`
21. `related: [zero-fsdp, tensor-parallel, pipeline-parallel, context-parallel, collectives-ddp, activation-recompute, fp8-training]` 改成 `related: [tensor-parallel, zero-fsdp, pipeline-parallel, context-parallel, collectives-ddp, activation-recompute, fp8-training]`（`src/content/topics/distributed/parallelism-planning.mdx`，related 的次序换了）：`2 failed`
22. `{ value: "38%–43%"` 改成 `{ value: "38–43%"`（`src/content/topics/distributed/parallelism-planning.mdx`，速览的数改了）：`2 failed`
23. `    type: 开放\n` 改成 `    type: 概念\n`（`src/content/topics/distributed/parallelism-planning.mdx`，开放题标成概念）：`2 failed`
24. `纯 Python，本页可选的解法，没有手撕题。` 改成 `纯 Python，本页的解法。`（`src/content/topics/distributed/parallelism-planning.mdx`，手撕一节不说没有手撕题）：`2 failed`
25. `每条流水线的 micro-batch 越少，bubble 越大。</mark>` 改成 `每条流水线的 micro-batch 越少。</mark>`（`src/content/topics/distributed/parallelism-planning.mdx`，重点句少了半句）：`2 failed`
26. `取 1 和 2）` 改成 `取 1、2 和 4）`（`src/content/topics/distributed/parallelism-planning.mdx`，测试一段说多了）：`2 failed`
27. `序列并行反向时多出的 all-gather 不算` 改成 `序列并行反向时多出的 all-gather 也算`（`src/content/topics/distributed/parallelism-planning.mdx`，说明框说反了）：`2 failed`
28. `重算多做的前向占一步的 7.14%` 改成 `重算多做的前向占一步的 7.15%`（`src/content/topics/distributed/parallelism-planning.mdx`，图示一段的数错一位）：`2 failed`
29. `张量并行的度等于一个节点的卡数（8）时最快` 改成 `张量并行的度等于一个节点的卡数（4）时最快`（`src/content/topics/distributed/parallelism-planning.mdx`，对比题的数错）：`2 failed`
30. `ZeRO-1 不重算 113 GB` 改成 `ZeRO-1 不重算 114 GB`（`src/content/topics/distributed/parallelism-planning.mdx`，计算题的数错一位）：`2 failed`
31. `order: 9\n` 改成 `order: 6\n`（`src/content/topics/distributed/parallelism-planning.mdx`，模块里的次序换了）：`2 failed`
32. `（本页的 $A$），$p$ 是流水线的级数，$a$ 是 attention 的头数，` 改成 `（本页的 $A$），$a$ 是 attention 的头数，`（`src/content/topics/distributed/collectives-ddp.mdx`，collectives-ddp 的记号少了 p）：`2 failed`
33. `由吞吐算 MFU、把重算和 bubble 一起算进一步的时间，见` 改成 `由吞吐算 MFU，见`（`src/content/topics/distributed/activation-recompute.mdx`，activation-recompute 的指向改了）：`2 failed`
34. `$m$、$v$、$p$、$b$ 和本页一样。` 改成 `$m$、$v$、$p$ 和本页一样。`（`src/content/topics/distributed/pipeline-parallel.mdx`，pipeline-parallel 的记号少了 b）：`2 failed`
35. `把显存、bubble 和通信放在一起比张量、流水线和数据并行的几种组合，见` 改成 `把显存和通信放在一起比几种组合，见`（`src/content/topics/distributed/zero-fsdp.mdx`，zero-fsdp 的指向改了）：`2 failed`
36. `一条序列算一个样本。` 改成 `一条序列算一个 token。`（`src/content/topics/optimization/batch-size-noise-scale.mdx`，batch-size-noise-scale 的记号说错）：`2 failed`
37. `上下文并行的度和每张卡的峰值写成文字，` 改成 `上下文并行的度写成文字，`（`src/content/topics/distributed/context-parallel.mdx`，context-parallel 的记号少了峰值）：`2 failed`
38. `的 $m$ 是一条流水线一步的 micro-batch 数，$B$ 是全局 batch（一步的序列条数）。` 改成 `的 $m$ 是一条流水线一步的 micro-batch 数，$N$ 是全局 batch（一步的序列条数）。`（`src/content/topics/distributed/tensor-parallel.mdx`，tensor-parallel 的记号字母错）：`2 failed`

`related` 改成单向的（比如去掉 zero-fsdp 的 `parallelism-planning`）不在上面：构建就失败。

前面是 Task 3 的 CSS 和组件（点亮的描边、接指针的矩形和小格、每一类的颜色和透明度、图例变淡、滑块那一列、读数、`data-*`、读屏说明）和解法里挂 key 的一行；中间是本页的数、式子、速览、记号、「手撕」一节和题目的逐条；后面是另外几页的指针、`related` 和「记号」的半句，模块里的次序和首页卡片。

`related` 改成单向的（比如去掉 zero-fsdp 的 `parallelism-planning`）不在上面：构建就失败。

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  156 passed (156)`、`Tests  1607 passed (1607)`（和 Task 3 一样）；pytest `1578 passed`（多了 `test_parallel_plan.py` 的 12 个）；`145 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（没有这个 venv 就跳过）
Expected：`1578 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1988 passed`、`12 skipped`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 220、对比 126、计算 118、开放 124、手撕 96，共 684 题（多了本页的 6 道：计算 2、概念 2、对比 1、开放 1）。

Run: `python3 -c 'import re;s=open("dist/index.html",encoding="utf-8").read();t=re.sub(r"<[^>]+>"," ",s);t=re.sub(r"\s+"," ",t);[print(m) for m in re.findall(r"(分布式训练 / Infra|手撕代码) (\d+ 个知识点 · \d+ 题|待补充)",t)]'`
Expected：`('分布式训练 / Infra', '9 个知识点 · 50 题')` 和 `('手撕代码', '120 个知识点 · 101 题')`（本页有「手撕」一节、没有手撕题，知识点多一个，题数不变）。

Run: `command grep -n "缩小\|少了*[ 0-9.]*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少\|乘以\|单作者\|省了*[ 0-9.]*倍\|慢了*[ 0-9.]*倍\|DGX" src/content/topics/distributed/parallelism-planning.mdx solutions/distributed/parallel_plan.py solutions/distributed/test_parallel_plan.py tests/e2e/parallelism-planning.spec.ts`
Expected：没有输出。

Run: `command grep -n '@step:[0-9]* .*：' solutions/distributed/parallel_plan.py`
Expected：没有输出。

本页按 id 引用的论文都在 `papers` 里，`papers` 里的每一篇正文都引到了，2026 年 6 月以后的 id 只出现在答案里：

```bash
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))))' src/content/topics/distributed/parallelism-planning.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}|10\.1145/3839112",s))))' src/content/topics/distributed/parallelism-planning.mdx
```

Expected：`parallelism-planning.mdx [] []`，第二行 `[]`。

每句话最多一个全角冒号：

Run: `python3 .superpowers/sdd/10c-logs/colons.py src/content/topics/distributed/parallelism-planning.mdx solutions/distributed/parallel_plan.py solutions/distributed/test_parallel_plan.py`
Expected：没有输出。

页面里的全大写缩写都登记过（`Megatron-LM`、`ACM Queue` 和 doi 写在反引号里）：

Run: `python3 -I .superpowers/sdd/15b-logs/scripts/abbrmdx.py src/content/topics/distributed/parallelism-planning.mdx src/content/topics/distributed/zero-fsdp.mdx src/content/topics/distributed/activation-recompute.mdx src/content/topics/distributed/pipeline-parallel.mdx src/content/topics/distributed/tensor-parallel.mdx src/content/topics/distributed/context-parallel.mdx src/content/topics/distributed/collectives-ddp.mdx src/content/topics/optimization/batch-size-noise-scale.mdx`
Expected：每个文件后面都是 `[]`。

Run: `npm run build 2>&1 | command grep -ciE "unrecognized|strict mode"`
Expected：`0`。

- [ ] **Step 12: 量公式、代码块和图**

起预览：`npx astro preview --port 4399 --host 127.0.0.1`（用 `lsof -nP -t -iTCP:4399 -sTCP:LISTEN` 找到监听的 PID，`ps -o command= -p <PID>` 确认是本仓库的 `astro preview`）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs distributed/parallelism-planning/ distributed/activation-recompute/ distributed/collectives-ddp/ distributed/tensor-parallel/ distributed/zero-fsdp/ distributed/pipeline-parallel/ distributed/context-parallel/ optimization/batch-size-noise-scale/; done`
Expected：两种配色一样。本页 `tables=[] displays=5 cut=0 minDisplaySlack=425 pageOverflow=0`，390 下 `pageOverflow=0 scrollingDisplays=0`；activation-recompute（`displays=7 cut=0 minDisplaySlack=422`）、collectives-ddp（`displays=4 cut=0 minDisplaySlack=431`）、tensor-parallel（`tables=[{"cw":760,"nat":709,"slack":51}] displays=6 cut=0 minDisplaySlack=452`）、zero-fsdp（`tables=[{"cw":760,"nat":643,"slack":117}] displays=1 cut=0 minDisplaySlack=217`）、pipeline-parallel（`displays=5 cut=0 minDisplaySlack=475`）、context-parallel（`displays=4 cut=0 minDisplaySlack=461`）、batch-size-noise-scale（`displays=12 cut=0 minDisplaySlack=467`）都和以前一样，390 下都是 `pageOverflow=0`，只有 zero-fsdp 是 `scrollingDisplays=1`（ZeRO 三级那一行公式多出 195px，以前就这样，在自己的框里滚动）。这七页本任务只加半句话和 `related`。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs distributed/parallelism-planning/ distributed/activation-recompute/ distributed/collectives-ddp/ distributed/tensor-parallel/ distributed/zero-fsdp/ distributed/pipeline-parallel/ distributed/context-parallel/ optimization/batch-size-noise-scale/ distributed/`
Expected：1280 下本页 `scrollingPre=[] scrollingAc=[]`，别的页和以前一样（zero-fsdp 的 AnnotatedCode 多出 114px，以前就这样）。390 下本页的 AnnotatedCode 多出 323px（答案里没有代码块），activation-recompute（364、304px）、collectives-ddp（380、323px）、tensor-parallel（380、249px）、zero-fsdp（235、452px）、pipeline-parallel（325、280px）、context-parallel（380、316px）、batch-size-noise-scale（254、265px）和以前一样，都在自己的框里滚动，不算问题（D62）；模块页 `scrollingPre=[] scrollingAc=[]`。

Run: `ORIGIN=http://127.0.0.1:4399/ ALL=1 node .superpowers/sdd/15c-logs/scripts/slack390all.mjs distributed/parallelism-planning/`
Expected：`displays=5 min390=15`，五个式子的余量依次是 117、36、116、98、15px，没有 `LOW` 行。最窄的是 MFU 和 HFU 那一组（「每秒 token 数」「单卡峰值」写成文字），其次是一层激活的四行。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/15c-logs/scripts/svgfit.mjs figure.viz-explorable distributed/parallelism-planning/`，再加 `PRESS='配置 t × p × N_DP=Home'`（1 × 1 × 64）、`PRESS='配置 t × p × N_DP=End,ZeRO=End,重算=End'`（8 × 8 × 1、ZeRO-3、整层重算）和 `PRESS='配置 t × p × N_DP=Home,ZeRO=Home,重算=Home'`（1 × 1 × 64、DDP、不重算，显存条画到 160 GB 为止）各跑一次
Expected：四次都是 1280 下一行 `svgWidth=704`、390 下一行 `svgWidth=294`，`texts=20`，`pageOverflow=0`，下面没有别的行。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/15c-logs/scripts/sliderw.mjs distributed/parallelism-planning/`
Expected：十个宽度下三个滑块的名字都是一行（`h23`），轨道都宽于 100px：390、480、600 下三个一样（320、410、256），601 下 311、387、395，700 下 410、486、494，800、900、1280、1600 下 136、212、220（两列，配置和 ZeRO 一行），1024 下 124、200、208。取值在 6.5em 的一列里；600px 以下名字和取值一行、轨道一行。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/15a-logs/ctl/codew.mjs distributed/parallelism-planning/`
Expected：`"over":[]`（390 下行内代码都不出框，最宽的 `src/lib/parallel-plan.ts` 207px）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/15c-logs/scripts/acwide.mjs distributed/parallelism-planning/`
Expected：一个代码框，`"cw": 758`、`"sw": 758`（不滚动），`"wide": []`。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/15c-logs/scripts/inlinew.mjs distributed/parallelism-planning/ distributed/activation-recompute/ distributed/collectives-ddp/ distributed/tensor-parallel/ distributed/zero-fsdp/ distributed/pipeline-parallel/ distributed/context-parallel/ optimization/batch-size-noise-scale/`
Expected：390 下展开全部答案，八页都是 `overflowing=0`（本页 258 个行内式子，最宽的 $4\times(24Bsh^2 + 4Bs^2h)$ 到 348px，框 350px；activation-recompute 298 个、最宽 328px，collectives-ddp 252 个、335px，tensor-parallel 372 个、348px，zero-fsdp 162 个、307px（框 320px），pipeline-parallel 374 个、345px，context-parallel 279 个、344px，batch-size-noise-scale 322 个、322px）。

量完按 PID 停掉预览，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 人工看一遍**

1280 和 390、亮色和暗色各看一遍：上面一根条是每张卡的显存，参数主色、梯度绿、优化器状态 0.55 的紫、激活灰，虚线是 80 GB，合计写在条的右边；下面一根条是一步的时间，计算主色、重算多做的前向 0.55 的紫、bubble 0.4 的灰；每根条右边每段一个小色块。默认（8 × 1 × 8、ZeRO-1、选择性重算）合计 59.5 GB、放得下，bubble 0，重算 7.14%，MFU 的上限 92.9%，张量并行 1.20 TB、数据并行 30.6 GB、流水线 0；拖到 1 × 8 × 8 合计 139 GB、放不下，bubble 17.9%；1 × 1 × 64 只有 ZeRO-3 加整层重算放得下（22.9 GB）。指着一段或它的小格，同一类的段和小格描一圈 2px 的 `--link-hl`，那一行读数和「手撕」一节代码里那一行亮起来，图例别的几对变淡；指着张量并行、数据并行、流水线的读数行，代码里那一行亮起来。1024 宽时三个滑块的名字各占一行，滑块的轨道不窄于 100px。

- [ ] **Step 14: 提交**

```bash
git add solutions/distributed/parallel_plan.py solutions/distributed/test_parallel_plan.py src/content/topics/distributed/parallelism-planning.mdx tests/e2e/parallelism-planning.spec.ts src/content/topics/distributed/zero-fsdp.mdx tests/e2e/zero-fsdp.spec.ts src/content/topics/distributed/activation-recompute.mdx tests/e2e/activation-recompute.spec.ts src/content/topics/distributed/pipeline-parallel.mdx tests/e2e/pipeline-parallel.spec.ts src/content/topics/distributed/tensor-parallel.mdx tests/e2e/tensor-parallel.spec.ts src/content/topics/distributed/context-parallel.mdx tests/e2e/context-parallel.spec.ts src/content/topics/distributed/collectives-ddp.mdx tests/e2e/collectives-ddp.spec.ts src/content/topics/optimization/batch-size-noise-scale.mdx src/content/topics/distributed/fp8-training.mdx tests/e2e/fp8-training.spec.ts README.md
git commit -m "feat: parallelism-planning topic, the ninth page of the distributed module, on choosing the tensor, pipeline and data-parallel degrees (and where context and expert parallelism go) from the memory a GPU holds, the bubble, the communication and MFU: the model states as 16 bytes for each of the Ψ/(tp) parameters a GPU holds, ZeRO-1, 2 and 3 sharding the optimizer states, gradients and parameters over N_DP as zero-fsdp does; the activations by 2205.05198 v1 §4 with sequence parallelism on whenever t > 1 (sbh(34 + 5as/h)/t, 34sbh/t with selective recompute, 2sbh with full recompute), 1F1B's first stage holding min(m, p) micro-batches of L/p layers, L layers whenever m ≥ p, and L(1 + (p − 1)/(pv)) interleaved at m ≥ 2p (§4.2.3); m = B/(N_DP·b) and the 1F1B bubble (p − 1)/(m + p − 1) (2104.04473 v5 §3.1 and §2.2.1), more data-parallel GPUs giving a bigger bubble only with B, b and p fixed and §3.3.1's (N − N_DP)·b/B, smaller as N_DP grows, with the GPUs fixed; the communication a GPU sends a step computed here (TP 4 all-reduces of 2(t − 1)/t·bsh a layer a micro-batch, 6 with full recompute, §3.2; DP 2, m + 1 or 3m times Ψ/(tp) ring-scaled by (N_DP − 1)/N_DP; PP m·bsh/t one way between two stages with §4.1's scatter/gather); MFU as 2204.02311 v5 §4.1 and appendix B define it with 6Ψ + 12Lsh, HFU/MFU (1 + s/3h)/(1 + s/6h) from 2205.05198 v1 appendix A's eq. 8 over eq. 7 without the vocabulary term and 4/3 with full recompute (the page's), 2104.04473 v5 table 1's 52% of peak counted with the recomputed forward and about 39.2% as MFU (0.750 from appendix A's eq. 7 over its eq. 3, the page's count), PaLM's 46.2% and 57.8%; Takeaways 1 to 3, Llama 3 405B's [TP, CP, PP, DP] with FSDP outermost, 43% on 8,192 and 41% on 16,384 H100s and 38% at 131,072 tokens on 8 × 16 × 16 × 8 (v3; v1 and v2 print DP 4; 2407.21783 v3 §3.3.2 and table 4), MegaScale's 59.1% to 55.2% at a fixed batch of 6,144 against Megatron-LM's 48.7% to 41.2% and table 3's overlap from 58.0% to 59.5% (2402.15627 v1), 2205.05198 v1 §6.3's 530B model at 8-way DP (37.83 to 39.15 s, 56.0% to 54.2%, the all-reduce not overlapped), TorchTitan 2410.06511 v3 §3.3.1, §3.3.2 and §3.3.4, Alpa 2201.12023 v3's abstract, DeepSeek-V3's 16-way PP, 64-way EP over 8 nodes and ZeRO-1 without TP (2412.19437 v2 §3.2) and MoE Parallel Folding's two mappings (2504.14960 v3 §3.2), and 2609.14306, 2611.08660 and the ACM Queue article doi 10.1145/3839112 only in follow-ups (abstracts only); six questions (the memory calc for (8, 1, 8) and (4, 2, 8) under DDP to ZeRO-3 and three recompute modes, 59.5 and 70.9 GB fitting with ZeRO-1 and selective recompute; the MFU calc at an illustrative 21,000 tokens a second on 64 A100s, 47.6%, 44.2% with 6Ψ only, HFU at most 63.4% and 51.2%, Llama 2 7B's 39.1% as params-flops gives it; the batch and bubble concept with 7/39, 7/23 and 7/15 against §3.3.1's 21.9%, 18.8% and 12.5%; MFU lost at scale; the figure-anchored compare of 8 × 1 × 8, 4 × 2 × 8 and 1 × 8 × 8; the open question on the order), a notation paragraph naming zero-fsdp's N and A, collectives-ddp's N, A, s, a and Thakur's p, context-parallel's N and B, pipeline-parallel's B, activation-recompute's m, v and B, tensor-parallel's m and B, batch-size-noise-scale's B and params-flops' N, T, d and H (the reviewed page unedited); ParallelPlanExplorer in the figure section with a warning callout that it is a sketch, and a 手撕 section with an optional pure-Python solution and no 手撕 question, as optimizer-memory: feasible, model_state_bytes, layer_activation_bytes, first_stage_layers, bubble_share, hfu_over_mfu, step_shares, train_flops_per_token, mfu, comm_bytes and fitting_configs in exact Fractions, tested against zero-fsdp's numbers (also found in its text), activation_recompute.py's activation_bytes and full_recompute_bytes, pipeline_schedules.py's closed_form, micro_batches and p2p_bytes, tensor_parallel.py's tp_comm_bytes and params_flops.py's count of Llama 2 7B, all loaded by file path, each feasibility condition failing on its own, the configurations that fit with p tried up to the layers, the figure twins equal to src/lib/parallel-plan.ts and its unit test's table at all 60 settings with every readout more than 0.006 of the last digit from a rounding midpoint, toPrecision's rounding of a midpoint up and _js against literal strings, the guards on both sides and every number of the calc, compare and figure paragraphs computed and then found in the page (90 mutations killed, the same counts on both Pythons), and E2E walking 13 settings with every readout, the aria-label and the data attributes, the readout rows and code lines lighting their groups, every segment and slot taking the pointer on its own extent at 1280 and 390 with a second tap turning it off, the colours and the 2px --link-hl stroke in both themes, no stray labels, the code, the six questions item by item, the prose, the callout, the notation, the derivation, the window papers only in follow-ups and the other pages' pointers, related lists and notation halves letter by letter (38 E2E mutations killed); zero-fsdp, activation-recompute and pipeline-parallel point here, they and tensor-parallel, context-parallel, collectives-ddp and fp8-training list it as related, the six distributed pages and batch-size-noise-scale name this page's letters in their notation, the module page lists nine pages and the home tile reads 9 topics and 50 questions (the pin moves from fp8-training's spec), README lists the keys and the solution (Vitest 156 files / 1607, pytest 1578 on torch 2.12.0 and 2.15.0, 145 pages)"
```

---

### Task 5: fault-tolerance 的 Explorable（`CkptIntervalExplorer`）

**推荐模型：** standard（三个新文件照抄；CSS 末尾追加；README 一处按原文插入）

**Files:**
- Create: `src/lib/ckpt-interval.ts`、`src/components/viz/CkptIntervalExplorer.tsx`、`tests/unit/ckpt-interval.test.tsx`
- Modify: `src/styles/viz.css`（末尾、前面几个任务的那一节后面追加 `ckx__` 一节）、`README.md`（图组件清单，`AbsPosExplorer` 那一条的前面）

**Interfaces:**
- Consumes：`Explorable`（只收滑块；一个滑块按档的序号，取值用 `format` 显示成那一档的数）、`Board`、全站的联动高亮（`data-hl` 和点亮时的 `[data-hl-on]`，和 15b 的 `PipelineExplorer` 一样的用法；全局的 `[data-hl-on]` 描边规则不管 `polyline`，本图的线另有一条带 `.viz-svg [data-hl-on]` 前缀的规则）。
- Produces：
  - `src/lib/ckpt-interval.ts`：设定 `CK_NS`（`[1000, 3000, 10000, 30000, 100000]`）、`CK_M1S`（`[30000, 50000, 100000]`，小时）、`CK_DELTAS`（`[0.5, 1, 2, 5]`，分钟）、`CK_RESTARTS`（`[5, 10, 20]`，分钟）、`CK_INIT`（`{ n: 2, m1: 0, d: 1, r: 1 }`：1 万张卡、30,000 小时、1 分钟、10 分钟）、`CK_STALL`（0.1）、`CK_RESTART_MEM`（1）、`CkKey`（`'sync' | 'async' | 'mem'`）、`CK_KEYS`（这个顺序）、`CK_NAMES`（`同步保存`、`异步保存`、`内存副本`）；`CkSave` 和 `ckSave(key, delta, restart)`（`stall`、`restart`、`write`：同步保存停 δ、从存储重启 R、不用等写；异步保存停 0.1、重启 R、后台写 δ；内存副本停 0.1、重启 1、不用等写）、`ckJobMtbf(m1, n)`（$M_1/N$）、`ckYoung(delta, mtbf)`（$\sqrt{2\delta M}$）、`ckFirstOrder(tau, delta, mtbf, restart)`（$\delta/\tau + \tau/(2M) + R/M$）、`ckLost(tau, mtbf, stall, restart, write = 0)`（$1 - \tau/(Me^{R/M}(e^{(\tau+\text{停顿})/M} - 1))$，`tau < write` 时抛错）、`ckBest(mtbf, stall, write = 0)`（二分法解 $u + \ln(1 - u) = -\text{停顿}/M$，再和 `write` 取大的）、读数的格式 `ckMin`（三位有效数字的分钟，只收 $[0.01, 999.5)$）、`ckPct`（三位有效数字的百分数，百分数只收 $[0.001, 999.5)$，一阶估可以超过 100%）、`ckMtbf`（不到 60 分钟写分钟，再长写小时，只收 $[1, 59970)$ 分钟）、`ckInt`（每三位一个逗号）、`CkReadouts` 和 `ckReadouts(ni, mi, di, ri)`（`n`、`m1`、`d`、`r`、`mtbf`，三种方式各 `Young`、`First`、`Best`、`Lost`，和 `bound`：异步保存的最低点是不是顶在 τ = δ 上，`'true'` 或 `'false'`）、几何 `CKX`（`W` 400、`H` 230、`X0` 44、`PW` 340、`Y0` 24、`PH` 138、`XMIN` −1、`XMAX` 3、`YMIN` −2.5、`YMAX` 0、`PER_DECADE` 40、`HB` 6、`DOT_R` 3.5、`TRI_W` 4、`TRI_H` 7、`TITLE_Y` 14、`TICK_Y` 173、`NAME_Y` 186、`LEGEND_Y` 204、`LEGEND_Y2` 221、`SWATCH_W` 12）、`ckxX(tau)`（只收 $[0.1, 1000]$）、`ckxY(share)`（只收 $[10^{-2.5}, 1]$）、`ckxTaus(delta)`（每十倍 40 个采样点，再加上 δ）、`ckxCurve`、`ckxPoints`、`ckxBands`（三条线的热区）、`CkMarks` 和 `ckxMarks`（最低点和 Young 的 τ* 落在线上的位置，异步保存的 τ* 比写一次还短时 `young` 是 `null`）、`ckxTri(x, y)`（尖朝下的三角）。越界都抛错，错误信息是英文（`the way to save is sync, async or mem, got …`、`… must be a positive finite number, got …`、`the GPU count N must be a positive integer, got …`、`an async save needs the interval τ to be at least the write time, got τ = …, write = …`、`a time in [0.01, 999.5) minutes, got …`、`the GPU slider is an integer in [0, 4], got …` 这一类），Task 6 的 Python 孪生照抄。
  - `src/components/viz/CkptIntervalExplorer.tsx`：命名导出 `CkptPlot({ ni, mi, di, ri })`、`CK_PARAMS`（四个滑块：key `n`、`m1`、`d`、`r`，名字「卡数 N」「单卡故障间隔 M₁」「保存时间 δ」「重启时间 R」，取值写成 `10,000`、`30,000 小时`、`1 分钟`、`10 分钟`，数和单位之间是不换行的空格），默认导出 `CkptIntervalExplorer`（页面里用 `client:visible`），Explorable 的 `label` 是「checkpoint 间隔和损失：拖动卡数、单卡的故障间隔、保存时间和重启时间，看三种保存方式的损失和各自的最低点怎样变」。
  - 联动 key：`sync`、`async`、`mem`，各是一条线和它的热区（`ckx__set`）、线上的圆和三角（`ckx__mk`，另成一组画在三块热区后面）和一行读数；第一行读数（整个任务的 M）和图例没有 key。Task 6 的解法给 `sync`、`mem` 各挂一行代码，`async` 两行。
  - 类名（Task 6 的 E2E 用）：`ckx`（`data-n`、`data-m1`、`data-delta`、`data-restart`、`data-bound`）、`ckx__title`、`ckx__frame`、`ckx__grid`、`ckx__tick`、`ckx__wall`（图里那条加 `ckx__wall--plot`）、`ckx__set`（`--sync`、`--async`、`--mem`）、`ckx__hitband`、`ckx__curve`（同上三个）、`ckx__mk`（同上三个）、`ckx__dot`、`ckx__tri`、`ckx__fill--sync`、`--async`、`--mem`、`--plain`、`ckx__key`、`ckx__pair`（`--sync`、`--async`、`--mem`、`--best`、`--young`、`--wall`）、`ckx__swatch`、`ckx__name`、`ckx__read`、`ckx__row-read`、`ckx__note`，读数的 `b[data-v]`（`mtbf`，三种方式各 `Young`、`First`、`Best`、`Lost`，如 `syncBest`）。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/ckpt-interval.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import CkptIntervalExplorer, { CK_PARAMS, CkptPlot } from '../../src/components/viz/CkptIntervalExplorer';
import {
  CK_DELTAS,
  CK_INIT,
  CK_KEYS,
  CK_M1S,
  CK_NAMES,
  CK_NS,
  CK_RESTART_MEM,
  CK_RESTARTS,
  CK_STALL,
  CKX,
  ckBest,
  ckFirstOrder,
  ckInt,
  ckJobMtbf,
  ckLost,
  ckMin,
  ckMtbf,
  ckPct,
  ckReadouts,
  ckSave,
  ckxBands,
  ckxCurve,
  ckxMarks,
  ckxPoints,
  ckxTaus,
  ckxTri,
  ckxX,
  ckxY,
  ckYoung,
  type CkKey,
} from '../../src/lib/ckpt-interval';

const render = (ni: number, mi: number, di: number, ri: number) => renderToStaticMarkup(<CkptPlot ni={ni} mi={mi} di={di} ri={ri} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const NB = '\u00a0';
const SETTINGS: [number, number, number, number][] = [];
for (let ni = 0; ni < CK_NS.length; ni++) for (let mi = 0; mi < CK_M1S.length; mi++) for (let di = 0; di < CK_DELTAS.length; di++) for (let ri = 0; ri < CK_RESTARTS.length; ri++) SETTINGS.push([ni, mi, di, ri]);
const FIELDS = ['mtbf', 'syncYoung', 'syncFirst', 'syncBest', 'syncLost', 'asyncYoung', 'asyncFirst', 'asyncBest', 'asyncLost', 'memYoung', 'memFirst', 'memBest', 'memLost', 'bound'] as const;
const line = (ni: number, mi: number, di: number, ri: number) => {
  const r = ckReadouts(ni, mi, di, ri);
  return `${r.n} ${r.m1} ${r.d} ${r.r}/${FIELDS.map((f) => r[f]).join('/')}`.replaceAll(NB, ' ');
};
// 每个设定一行：卡数 单卡的故障间隔（小时）保存时间 δ 重启时间 R（分钟），然后整个任务的 M，
// 同步保存、异步保存、内存副本各四个：Young 的 τ*、一阶估的损失、曲线的最低点、那里的损失，最后是异步保存的最低点是不是被写一次的时间顶住
const TABLE = `1,000 30,000 0.5 5/30.0 小时/42.4 分钟/2.63%/42.1 分钟/2.61%/19.0 分钟/1.33%/18.9 分钟/1.32%/19.0 分钟/1.11%/18.9 分钟/1.11%/false
1,000 30,000 0.5 10/30.0 小时/42.4 分钟/2.91%/42.1 分钟/2.88%/19.0 分钟/1.61%/18.9 分钟/1.60%/19.0 分钟/1.11%/18.9 分钟/1.11%/false
1,000 30,000 0.5 20/30.0 小时/42.4 分钟/3.47%/42.1 分钟/3.42%/19.0 分钟/2.17%/18.9 分钟/2.14%/19.0 分钟/1.11%/18.9 分钟/1.11%/false
1,000 30,000 1 5/30.0 小时/60.0 分钟/3.61%/59.3 分钟/3.56%/19.0 分钟/1.33%/18.9 分钟/1.32%/19.0 分钟/1.11%/18.9 分钟/1.11%/false
1,000 30,000 1 10/30.0 小时/60.0 分钟/3.89%/59.3 分钟/3.83%/19.0 分钟/1.61%/18.9 分钟/1.60%/19.0 分钟/1.11%/18.9 分钟/1.11%/false
1,000 30,000 1 20/30.0 小时/60.0 分钟/4.44%/59.3 分钟/4.36%/19.0 分钟/2.17%/18.9 分钟/2.14%/19.0 分钟/1.11%/18.9 分钟/1.11%/false
1,000 30,000 2 5/30.0 小时/84.9 分钟/4.99%/83.5 分钟/4.90%/19.0 分钟/1.33%/18.9 分钟/1.32%/19.0 分钟/1.11%/18.9 分钟/1.11%/false
1,000 30,000 2 10/30.0 小时/84.9 分钟/5.27%/83.5 分钟/5.17%/19.0 分钟/1.61%/18.9 分钟/1.60%/19.0 分钟/1.11%/18.9 分钟/1.11%/false
1,000 30,000 2 20/30.0 小时/84.9 分钟/5.83%/83.5 分钟/5.69%/19.0 分钟/2.17%/18.9 分钟/2.14%/19.0 分钟/1.11%/18.9 分钟/1.11%/false
1,000 30,000 5 5/30.0 小时/134 分钟/7.73%/131 分钟/7.53%/19.0 分钟/1.33%/18.9 分钟/1.32%/19.0 分钟/1.11%/18.9 分钟/1.11%/false
1,000 30,000 5 10/30.0 小时/134 分钟/8.01%/131 分钟/7.78%/19.0 分钟/1.61%/18.9 分钟/1.60%/19.0 分钟/1.11%/18.9 分钟/1.11%/false
1,000 30,000 5 20/30.0 小时/134 分钟/8.56%/131 分钟/8.29%/19.0 分钟/2.17%/18.9 分钟/2.14%/19.0 分钟/1.11%/18.9 分钟/1.11%/false
1,000 50,000 0.5 5/50.0 小时/54.8 分钟/1.99%/54.4 分钟/1.98%/24.5 分钟/0.983%/24.4 分钟/0.979%/24.5 分钟/0.850%/24.4 分钟/0.847%/false
1,000 50,000 0.5 10/50.0 小时/54.8 分钟/2.16%/54.4 分钟/2.14%/24.5 分钟/1.15%/24.4 分钟/1.14%/24.5 分钟/0.850%/24.4 分钟/0.847%/false
1,000 50,000 0.5 20/50.0 小时/54.8 分钟/2.49%/54.4 分钟/2.47%/24.5 分钟/1.48%/24.4 分钟/1.47%/24.5 分钟/0.850%/24.4 分钟/0.847%/false
1,000 50,000 1 5/50.0 小时/77.5 分钟/2.75%/76.8 分钟/2.72%/24.5 分钟/0.983%/24.4 分钟/0.979%/24.5 分钟/0.850%/24.4 分钟/0.847%/false
1,000 50,000 1 10/50.0 小时/77.5 分钟/2.92%/76.8 分钟/2.88%/24.5 分钟/1.15%/24.4 分钟/1.14%/24.5 分钟/0.850%/24.4 分钟/0.847%/false
1,000 50,000 1 20/50.0 小时/77.5 分钟/3.25%/76.8 分钟/3.21%/24.5 分钟/1.48%/24.4 分钟/1.47%/24.5 分钟/0.850%/24.4 分钟/0.847%/false
1,000 50,000 2 5/50.0 小时/110 分钟/3.82%/108 分钟/3.77%/24.5 分钟/0.983%/24.4 分钟/0.979%/24.5 分钟/0.850%/24.4 分钟/0.847%/false
1,000 50,000 2 10/50.0 小时/110 分钟/3.98%/108 分钟/3.93%/24.5 分钟/1.15%/24.4 分钟/1.14%/24.5 分钟/0.850%/24.4 分钟/0.847%/false
1,000 50,000 2 20/50.0 小时/110 分钟/4.32%/108 分钟/4.25%/24.5 分钟/1.48%/24.4 分钟/1.47%/24.5 分钟/0.850%/24.4 分钟/0.847%/false
1,000 50,000 5 5/50.0 小时/173 分钟/5.94%/170 分钟/5.82%/24.5 分钟/0.983%/24.4 分钟/0.979%/24.5 分钟/0.850%/24.4 分钟/0.847%/false
1,000 50,000 5 10/50.0 小时/173 分钟/6.11%/170 分钟/5.98%/24.5 分钟/1.15%/24.4 分钟/1.14%/24.5 分钟/0.850%/24.4 分钟/0.847%/false
1,000 50,000 5 20/50.0 小时/173 分钟/6.44%/170 分钟/6.29%/24.5 分钟/1.48%/24.4 分钟/1.47%/24.5 分钟/0.850%/24.4 分钟/0.847%/false
1,000 100,000 0.5 5/100 小时/77.5 分钟/1.37%/77.1 分钟/1.37%/34.6 分钟/0.661%/34.6 分钟/0.659%/34.6 分钟/0.594%/34.6 分钟/0.593%/false
1,000 100,000 0.5 10/100 小时/77.5 分钟/1.46%/77.1 分钟/1.45%/34.6 分钟/0.744%/34.6 分钟/0.742%/34.6 分钟/0.594%/34.6 分钟/0.593%/false
1,000 100,000 0.5 20/100 小时/77.5 分钟/1.62%/77.1 分钟/1.61%/34.6 分钟/0.911%/34.6 分钟/0.907%/34.6 分钟/0.594%/34.6 分钟/0.593%/false
1,000 100,000 1 5/100 小时/110 分钟/1.91%/109 分钟/1.90%/34.6 分钟/0.661%/34.6 分钟/0.659%/34.6 分钟/0.594%/34.6 分钟/0.593%/false
1,000 100,000 1 10/100 小时/110 分钟/1.99%/109 分钟/1.98%/34.6 分钟/0.744%/34.6 分钟/0.742%/34.6 分钟/0.594%/34.6 分钟/0.593%/false
1,000 100,000 1 20/100 小时/110 分钟/2.16%/109 分钟/2.14%/34.6 分钟/0.911%/34.6 分钟/0.907%/34.6 分钟/0.594%/34.6 分钟/0.593%/false
1,000 100,000 2 5/100 小时/155 分钟/2.67%/154 分钟/2.64%/34.6 分钟/0.661%/34.6 分钟/0.659%/34.6 分钟/0.594%/34.6 分钟/0.593%/false
1,000 100,000 2 10/100 小时/155 分钟/2.75%/154 分钟/2.72%/34.6 分钟/0.744%/34.6 分钟/0.742%/34.6 分钟/0.594%/34.6 分钟/0.593%/false
1,000 100,000 2 20/100 小时/155 分钟/2.92%/154 分钟/2.88%/34.6 分钟/0.911%/34.6 分钟/0.907%/34.6 分钟/0.594%/34.6 分钟/0.593%/false
1,000 100,000 5 5/100 小时/245 分钟/4.17%/242 分钟/4.11%/34.6 分钟/0.661%/34.6 分钟/0.659%/34.6 分钟/0.594%/34.6 分钟/0.593%/false
1,000 100,000 5 10/100 小时/245 分钟/4.25%/242 分钟/4.19%/34.6 分钟/0.744%/34.6 分钟/0.742%/34.6 分钟/0.594%/34.6 分钟/0.593%/false
1,000 100,000 5 20/100 小时/245 分钟/4.42%/242 分钟/4.35%/34.6 分钟/0.911%/34.6 分钟/0.907%/34.6 分钟/0.594%/34.6 分钟/0.593%/false
3,000 30,000 0.5 5/10.0 小时/24.5 分钟/4.92%/24.2 分钟/4.82%/11.0 分钟/2.66%/10.9 分钟/2.63%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
3,000 30,000 0.5 10/10.0 小时/24.5 分钟/5.75%/24.2 分钟/5.61%/11.0 分钟/3.49%/10.9 分钟/3.44%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
3,000 30,000 0.5 20/10.0 小时/24.5 分钟/7.42%/24.2 分钟/7.17%/11.0 分钟/5.16%/10.9 分钟/5.03%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
3,000 30,000 1 5/10.0 小时/34.6 分钟/6.61%/34.0 分钟/6.45%/11.0 分钟/2.66%/10.9 分钟/2.63%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
3,000 30,000 1 10/10.0 小时/34.6 分钟/7.44%/34.0 分钟/7.22%/11.0 分钟/3.49%/10.9 分钟/3.44%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
3,000 30,000 1 20/10.0 小时/34.6 分钟/9.11%/34.0 分钟/8.76%/11.0 分钟/5.16%/10.9 分钟/5.03%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
3,000 30,000 2 5/10.0 小时/49.0 分钟/9.00%/47.7 分钟/8.71%/11.0 分钟/2.66%/10.9 分钟/2.63%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
3,000 30,000 2 10/10.0 小时/49.0 分钟/9.83%/47.7 分钟/9.47%/11.0 分钟/3.49%/10.9 分钟/3.44%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
3,000 30,000 2 20/10.0 小时/49.0 分钟/11.5%/47.7 分钟/11.0%/11.0 分钟/5.16%/10.9 分钟/5.03%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
3,000 30,000 5 5/10.0 小时/77.5 分钟/13.7%/74.2 分钟/13.1%/11.0 分钟/2.66%/10.9 分钟/2.63%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
3,000 30,000 5 10/10.0 小时/77.5 分钟/14.6%/74.2 分钟/13.8%/11.0 分钟/3.49%/10.9 分钟/3.44%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
3,000 30,000 5 20/10.0 小时/77.5 分钟/16.2%/74.2 分钟/15.2%/11.0 分钟/5.16%/10.9 分钟/5.03%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
3,000 50,000 0.5 5/16.7 小时/31.6 分钟/3.66%/31.3 分钟/3.61%/14.1 分钟/1.91%/14.1 分钟/1.90%/14.1 分钟/1.51%/14.1 分钟/1.51%/false
3,000 50,000 0.5 10/16.7 小时/31.6 分钟/4.16%/31.3 分钟/4.09%/14.1 分钟/2.41%/14.1 分钟/2.39%/14.1 分钟/1.51%/14.1 分钟/1.51%/false
3,000 50,000 0.5 20/16.7 小时/31.6 分钟/5.16%/31.3 分钟/5.05%/14.1 分钟/3.41%/14.1 分钟/3.36%/14.1 分钟/1.51%/14.1 分钟/1.51%/false
3,000 50,000 1 5/16.7 小时/44.7 分钟/4.97%/44.1 分钟/4.88%/14.1 分钟/1.91%/14.1 分钟/1.90%/14.1 分钟/1.51%/14.1 分钟/1.51%/false
3,000 50,000 1 10/16.7 小时/44.7 分钟/5.47%/44.1 分钟/5.36%/14.1 分钟/2.41%/14.1 分钟/2.39%/14.1 分钟/1.51%/14.1 分钟/1.51%/false
3,000 50,000 1 20/16.7 小时/44.7 分钟/6.47%/44.1 分钟/6.30%/14.1 分钟/3.41%/14.1 分钟/3.36%/14.1 分钟/1.51%/14.1 分钟/1.51%/false
3,000 50,000 2 5/16.7 小时/63.2 分钟/6.82%/61.9 分钟/6.66%/14.1 分钟/1.91%/14.1 分钟/1.90%/14.1 分钟/1.51%/14.1 分钟/1.51%/false
3,000 50,000 2 10/16.7 小时/63.2 分钟/7.32%/61.9 分钟/7.13%/14.1 分钟/2.41%/14.1 分钟/2.39%/14.1 分钟/1.51%/14.1 分钟/1.51%/false
3,000 50,000 2 20/16.7 小时/63.2 分钟/8.32%/61.9 分钟/8.05%/14.1 分钟/3.41%/14.1 分钟/3.36%/14.1 分钟/1.51%/14.1 分钟/1.51%/false
3,000 50,000 5 5/16.7 小时/100 分钟/10.5%/96.7 分钟/10.1%/14.1 分钟/1.91%/14.1 分钟/1.90%/14.1 分钟/1.51%/14.1 分钟/1.51%/false
3,000 50,000 5 10/16.7 小时/100 分钟/11.0%/96.7 分钟/10.6%/14.1 分钟/2.41%/14.1 分钟/2.39%/14.1 分钟/1.51%/14.1 分钟/1.51%/false
3,000 50,000 5 20/16.7 小时/100 分钟/12.0%/96.7 分钟/11.5%/14.1 分钟/3.41%/14.1 分钟/3.36%/14.1 分钟/1.51%/14.1 分钟/1.51%/false
3,000 100,000 0.5 5/33.3 小时/44.7 分钟/2.49%/44.4 分钟/2.46%/20.0 分钟/1.25%/19.9 分钟/1.24%/20.0 分钟/1.05%/19.9 分钟/1.05%/false
3,000 100,000 0.5 10/33.3 小时/44.7 分钟/2.74%/44.4 分钟/2.71%/20.0 分钟/1.50%/19.9 分钟/1.49%/20.0 分钟/1.05%/19.9 分钟/1.05%/false
3,000 100,000 0.5 20/33.3 小时/44.7 分钟/3.24%/44.4 分钟/3.19%/20.0 分钟/2.00%/19.9 分钟/1.98%/20.0 分钟/1.05%/19.9 分钟/1.05%/false
3,000 100,000 1 5/33.3 小时/63.2 分钟/3.41%/62.6 分钟/3.37%/20.0 分钟/1.25%/19.9 分钟/1.24%/20.0 分钟/1.05%/19.9 分钟/1.05%/false
3,000 100,000 1 10/33.3 小时/63.2 分钟/3.66%/62.6 分钟/3.61%/20.0 分钟/1.50%/19.9 分钟/1.49%/20.0 分钟/1.05%/19.9 分钟/1.05%/false
3,000 100,000 1 20/33.3 小时/63.2 分钟/4.16%/62.6 分钟/4.09%/20.0 分钟/2.00%/19.9 分钟/1.98%/20.0 分钟/1.05%/19.9 分钟/1.05%/false
3,000 100,000 2 5/33.3 小时/89.4 分钟/4.72%/88.1 分钟/4.64%/20.0 分钟/1.25%/19.9 分钟/1.24%/20.0 分钟/1.05%/19.9 分钟/1.05%/false
3,000 100,000 2 10/33.3 小时/89.4 分钟/4.97%/88.1 分钟/4.88%/20.0 分钟/1.50%/19.9 分钟/1.49%/20.0 分钟/1.05%/19.9 分钟/1.05%/false
3,000 100,000 2 20/33.3 小时/89.4 分钟/5.47%/88.1 分钟/5.36%/20.0 分钟/2.00%/19.9 分钟/1.98%/20.0 分钟/1.05%/19.9 分钟/1.05%/false
3,000 100,000 5 5/33.3 小时/141 分钟/7.32%/138 分钟/7.14%/20.0 分钟/1.25%/19.9 分钟/1.24%/20.0 分钟/1.05%/19.9 分钟/1.05%/false
3,000 100,000 5 10/33.3 小时/141 分钟/7.57%/138 分钟/7.37%/20.0 分钟/1.50%/19.9 分钟/1.49%/20.0 分钟/1.05%/19.9 分钟/1.05%/false
3,000 100,000 5 20/33.3 小时/141 分钟/8.07%/138 分钟/7.83%/20.0 分钟/2.00%/19.9 分钟/1.98%/20.0 分钟/1.05%/19.9 分钟/1.05%/false
10,000 30,000 0.5 5/3.00 小时/13.4 分钟/10.2%/13.1 分钟/9.81%/6.00 分钟/6.11%/5.93 分钟/5.95%/6.00 分钟/3.89%/5.93 分钟/3.83%/false
10,000 30,000 0.5 10/3.00 小时/13.4 分钟/13.0%/13.1 分钟/12.3%/6.00 分钟/8.89%/5.93 分钟/8.52%/6.00 分钟/3.89%/5.93 分钟/3.83%/false
10,000 30,000 0.5 20/3.00 小时/13.4 分钟/18.6%/13.1 分钟/17.0%/6.00 分钟/14.4%/5.93 分钟/13.5%/6.00 分钟/3.89%/5.93 分钟/3.83%/false
10,000 30,000 1 5/3.00 小时/19.0 分钟/13.3%/18.3 分钟/12.6%/6.00 分钟/6.11%/5.93 分钟/5.95%/6.00 分钟/3.89%/5.93 分钟/3.83%/false
10,000 30,000 1 10/3.00 小时/19.0 分钟/16.1%/18.3 分钟/15.0%/6.00 分钟/8.89%/5.93 分钟/8.52%/6.00 分钟/3.89%/5.93 分钟/3.83%/false
10,000 30,000 1 20/3.00 小时/19.0 分钟/21.7%/18.3 分钟/19.6%/6.00 分钟/14.4%/5.93 分钟/13.5%/6.00 分钟/3.89%/5.93 分钟/3.83%/false
10,000 30,000 2 5/3.00 小时/26.8 分钟/17.7%/25.5 分钟/16.5%/6.00 分钟/6.11%/5.93 分钟/5.95%/6.00 分钟/3.89%/5.93 分钟/3.83%/false
10,000 30,000 2 10/3.00 小时/26.8 分钟/20.5%/25.5 分钟/18.8%/6.00 分钟/8.89%/5.93 分钟/8.52%/6.00 分钟/3.89%/5.93 分钟/3.83%/false
10,000 30,000 2 20/3.00 小时/26.8 分钟/26.0%/25.5 分钟/23.2%/6.00 分钟/14.4%/5.93 分钟/13.5%/6.00 分钟/3.89%/5.93 分钟/3.83%/false
10,000 30,000 5 5/3.00 小时/42.4 分钟/26.3%/39.2 分钟/23.9%/6.00 分钟/6.11%/5.93 分钟/5.95%/6.00 分钟/3.89%/5.93 分钟/3.83%/false
10,000 30,000 5 10/3.00 小时/42.4 分钟/29.1%/39.2 分钟/26.0%/6.00 分钟/8.89%/5.93 分钟/8.52%/6.00 分钟/3.89%/5.93 分钟/3.83%/false
10,000 30,000 5 20/3.00 小时/42.4 分钟/34.7%/39.2 分钟/30.0%/6.00 分钟/14.4%/5.93 分钟/13.5%/6.00 分钟/3.89%/5.93 分钟/3.83%/false
10,000 50,000 0.5 5/5.00 小时/17.3 分钟/7.44%/17.0 分钟/7.22%/7.75 分钟/4.25%/7.68 分钟/4.17%/7.75 分钟/2.92%/7.68 分钟/2.88%/false
10,000 50,000 0.5 10/5.00 小时/17.3 分钟/9.11%/17.0 分钟/8.76%/7.75 分钟/5.92%/7.68 分钟/5.75%/7.75 分钟/2.92%/7.68 分钟/2.88%/false
10,000 50,000 0.5 20/5.00 小时/17.3 分钟/12.4%/17.0 分钟/11.7%/7.75 分钟/9.25%/7.68 分钟/8.84%/7.75 分钟/2.92%/7.68 分钟/2.88%/false
10,000 50,000 1 5/5.00 小时/24.5 分钟/9.83%/23.8 分钟/9.47%/7.75 分钟/4.25%/7.68 分钟/4.17%/7.75 分钟/2.92%/7.68 分钟/2.88%/false
10,000 50,000 1 10/5.00 小时/24.5 分钟/11.5%/23.8 分钟/11.0%/7.75 分钟/5.92%/7.68 分钟/5.75%/7.75 分钟/2.92%/7.68 分钟/2.88%/false
10,000 50,000 1 20/5.00 小时/24.5 分钟/14.8%/23.8 分钟/13.9%/7.75 分钟/9.25%/7.68 分钟/8.84%/7.75 分钟/2.92%/7.68 分钟/2.88%/false
10,000 50,000 2 5/5.00 小时/34.6 分钟/13.2%/33.3 分钟/12.6%/7.75 分钟/4.25%/7.68 分钟/4.17%/7.75 分钟/2.92%/7.68 分钟/2.88%/false
10,000 50,000 2 10/5.00 小时/34.6 分钟/14.9%/33.3 分钟/14.0%/7.75 分钟/5.92%/7.68 分钟/5.75%/7.75 分钟/2.92%/7.68 分钟/2.88%/false
10,000 50,000 2 20/5.00 小时/34.6 分钟/18.2%/33.3 分钟/16.8%/7.75 分钟/9.25%/7.68 分钟/8.84%/7.75 分钟/2.92%/7.68 分钟/2.88%/false
10,000 50,000 5 5/5.00 小时/54.8 分钟/19.9%/51.5 分钟/18.5%/7.75 分钟/4.25%/7.68 分钟/4.17%/7.75 分钟/2.92%/7.68 分钟/2.88%/false
10,000 50,000 5 10/5.00 小时/54.8 分钟/21.6%/51.5 分钟/19.9%/7.75 分钟/5.92%/7.68 分钟/5.75%/7.75 分钟/2.92%/7.68 分钟/2.88%/false
10,000 50,000 5 20/5.00 小时/54.8 分钟/24.9%/51.5 分钟/22.5%/7.75 分钟/9.25%/7.68 分钟/8.84%/7.75 分钟/2.92%/7.68 分钟/2.88%/false
10,000 100,000 0.5 5/10.0 小时/24.5 分钟/4.92%/24.2 分钟/4.82%/11.0 分钟/2.66%/10.9 分钟/2.63%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
10,000 100,000 0.5 10/10.0 小时/24.5 分钟/5.75%/24.2 分钟/5.61%/11.0 分钟/3.49%/10.9 分钟/3.44%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
10,000 100,000 0.5 20/10.0 小时/24.5 分钟/7.42%/24.2 分钟/7.17%/11.0 分钟/5.16%/10.9 分钟/5.03%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
10,000 100,000 1 5/10.0 小时/34.6 分钟/6.61%/34.0 分钟/6.45%/11.0 分钟/2.66%/10.9 分钟/2.63%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
10,000 100,000 1 10/10.0 小时/34.6 分钟/7.44%/34.0 分钟/7.22%/11.0 分钟/3.49%/10.9 分钟/3.44%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
10,000 100,000 1 20/10.0 小时/34.6 分钟/9.11%/34.0 分钟/8.76%/11.0 分钟/5.16%/10.9 分钟/5.03%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
10,000 100,000 2 5/10.0 小时/49.0 分钟/9.00%/47.7 分钟/8.71%/11.0 分钟/2.66%/10.9 分钟/2.63%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
10,000 100,000 2 10/10.0 小时/49.0 分钟/9.83%/47.7 分钟/9.47%/11.0 分钟/3.49%/10.9 分钟/3.44%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
10,000 100,000 2 20/10.0 小时/49.0 分钟/11.5%/47.7 分钟/11.0%/11.0 分钟/5.16%/10.9 分钟/5.03%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
10,000 100,000 5 5/10.0 小时/77.5 分钟/13.7%/74.2 分钟/13.1%/11.0 分钟/2.66%/10.9 分钟/2.63%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
10,000 100,000 5 10/10.0 小时/77.5 分钟/14.6%/74.2 分钟/13.8%/11.0 分钟/3.49%/10.9 分钟/3.44%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
10,000 100,000 5 20/10.0 小时/77.5 分钟/16.2%/74.2 分钟/15.2%/11.0 分钟/5.16%/10.9 分钟/5.03%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
30,000 30,000 0.5 5/1.00 小时/7.75 分钟/21.2%/7.42 分钟/19.4%/3.46 分钟/14.1%/3.40 分钟/13.2%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
30,000 30,000 0.5 10/1.00 小时/7.75 分钟/29.6%/7.42 分钟/25.8%/3.46 分钟/22.4%/3.40 分钟/20.1%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
30,000 30,000 0.5 20/1.00 小时/7.75 分钟/46.2%/7.42 分钟/37.2%/3.46 分钟/39.1%/3.40 分钟/32.4%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
30,000 30,000 1 5/1.00 小时/11.0 分钟/26.6%/10.3 分钟/23.8%/3.46 分钟/14.1%/3.40 分钟/13.2%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
30,000 30,000 1 10/1.00 小时/11.0 分钟/34.9%/10.3 分钟/29.9%/3.46 分钟/22.4%/3.40 分钟/20.1%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
30,000 30,000 1 20/1.00 小时/11.0 分钟/51.6%/10.3 分钟/40.6%/3.46 分钟/39.1%/3.40 分钟/32.4%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
30,000 30,000 2 5/1.00 小时/15.5 分钟/34.2%/14.2 分钟/29.8%/3.46 分钟/14.1%/3.40 分钟/13.2%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
30,000 30,000 2 10/1.00 小时/15.5 分钟/42.5%/14.2 分钟/35.4%/3.46 分钟/22.4%/3.40 分钟/20.1%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
30,000 30,000 2 20/1.00 小时/15.5 分钟/59.2%/14.2 分钟/45.3%/3.46 分钟/39.1%/3.40 分钟/32.4%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
30,000 30,000 5 5/1.00 小时/24.5 分钟/49.2%/21.3 分钟/40.6%/3.46 分钟/14.1%/5.00 分钟/13.6%/3.46 分钟/7.44%/3.40 分钟/7.22%/true
30,000 30,000 5 10/1.00 小时/24.5 分钟/57.5%/21.3 分钟/45.4%/3.46 分钟/22.4%/5.00 分钟/20.5%/3.46 分钟/7.44%/3.40 分钟/7.22%/true
30,000 30,000 5 20/1.00 小时/24.5 分钟/74.2%/21.3 分钟/53.8%/3.46 分钟/39.1%/5.00 分钟/32.7%/3.46 分钟/7.44%/3.40 分钟/7.22%/true
30,000 50,000 0.5 5/1.67 小时/10.0 分钟/15.0%/9.67 分钟/14.1%/4.47 分钟/9.47%/4.41 分钟/9.07%/4.47 分钟/5.47%/4.41 分钟/5.36%/false
30,000 50,000 0.5 10/1.67 小时/10.0 分钟/20.0%/9.67 分钟/18.3%/4.47 分钟/14.5%/4.41 分钟/13.5%/4.47 分钟/5.47%/4.41 分钟/5.36%/false
30,000 50,000 0.5 20/1.67 小时/10.0 分钟/30.0%/9.67 分钟/26.0%/4.47 分钟/24.5%/4.41 分钟/21.7%/4.47 分钟/5.47%/4.41 分钟/5.36%/false
30,000 50,000 1 5/1.67 小时/14.1 分钟/19.1%/13.5 分钟/17.7%/4.47 分钟/9.47%/4.41 分钟/9.07%/4.47 分钟/5.47%/4.41 分钟/5.36%/false
30,000 50,000 1 10/1.67 小时/14.1 分钟/24.1%/13.5 分钟/21.7%/4.47 分钟/14.5%/4.41 分钟/13.5%/4.47 分钟/5.47%/4.41 分钟/5.36%/false
30,000 50,000 1 20/1.67 小时/14.1 分钟/34.1%/13.5 分钟/29.2%/4.47 分钟/24.5%/4.41 分钟/21.7%/4.47 分钟/5.47%/4.41 分钟/5.36%/false
30,000 50,000 2 5/1.67 小时/20.0 分钟/25.0%/18.7 分钟/22.7%/4.47 分钟/9.47%/4.41 分钟/9.07%/4.47 分钟/5.47%/4.41 分钟/5.36%/false
30,000 50,000 2 10/1.67 小时/20.0 分钟/30.0%/18.7 分钟/26.4%/4.47 分钟/14.5%/4.41 分钟/13.5%/4.47 分钟/5.47%/4.41 分钟/5.36%/false
30,000 50,000 2 20/1.67 小时/20.0 分钟/40.0%/18.7 分钟/33.4%/4.47 分钟/24.5%/4.41 分钟/21.7%/4.47 分钟/5.47%/4.41 分钟/5.36%/false
30,000 50,000 5 5/1.67 小时/31.6 分钟/36.6%/28.4 分钟/31.9%/4.47 分钟/9.47%/5.00 分钟/9.10%/4.47 分钟/5.47%/4.41 分钟/5.36%/true
30,000 50,000 5 10/1.67 小时/31.6 分钟/41.6%/28.4 分钟/35.2%/4.47 分钟/14.5%/5.00 分钟/13.5%/4.47 分钟/5.47%/4.41 分钟/5.36%/true
30,000 50,000 5 20/1.67 小时/31.6 分钟/51.6%/28.4 分钟/41.4%/4.47 分钟/24.5%/5.00 分钟/21.8%/4.47 分钟/5.47%/4.41 分钟/5.36%/true
30,000 100,000 0.5 5/3.33 小时/14.1 分钟/9.57%/13.8 分钟/9.20%/6.32 分钟/5.66%/6.26 分钟/5.52%/6.32 分钟/3.66%/6.26 分钟/3.61%/false
30,000 100,000 0.5 10/3.33 小时/14.1 分钟/12.1%/13.8 分钟/11.4%/6.32 分钟/8.16%/6.26 分钟/7.85%/6.32 分钟/3.66%/6.26 分钟/3.61%/false
30,000 100,000 0.5 20/3.33 小时/14.1 分钟/17.1%/13.8 分钟/15.8%/6.32 分钟/13.2%/6.26 分钟/12.3%/6.32 分钟/3.66%/6.26 分钟/3.61%/false
30,000 100,000 1 5/3.33 小时/20.0 分钟/12.5%/19.3 分钟/11.9%/6.32 分钟/5.66%/6.26 分钟/5.52%/6.32 分钟/3.66%/6.26 分钟/3.61%/false
30,000 100,000 1 10/3.33 小时/20.0 分钟/15.0%/19.3 分钟/14.1%/6.32 分钟/8.16%/6.26 分钟/7.85%/6.32 分钟/3.66%/6.26 分钟/3.61%/false
30,000 100,000 1 20/3.33 小时/20.0 分钟/20.0%/19.3 分钟/18.3%/6.32 分钟/13.2%/6.26 分钟/12.3%/6.32 分钟/3.66%/6.26 分钟/3.61%/false
30,000 100,000 2 5/3.33 小时/28.3 分钟/16.6%/27.0 分钟/15.6%/6.32 分钟/5.66%/6.26 分钟/5.52%/6.32 分钟/3.66%/6.26 分钟/3.61%/false
30,000 100,000 2 10/3.33 小时/28.3 分钟/19.1%/27.0 分钟/17.7%/6.32 分钟/8.16%/6.26 分钟/7.85%/6.32 分钟/3.66%/6.26 分钟/3.61%/false
30,000 100,000 2 20/3.33 小时/28.3 分钟/24.1%/27.0 分钟/21.7%/6.32 分钟/13.2%/6.26 分钟/12.3%/6.32 分钟/3.66%/6.26 分钟/3.61%/false
30,000 100,000 5 5/3.33 小时/44.7 分钟/24.9%/41.5 分钟/22.7%/6.32 分钟/5.66%/6.26 分钟/5.52%/6.32 分钟/3.66%/6.26 分钟/3.61%/false
30,000 100,000 5 10/3.33 小时/44.7 分钟/27.4%/41.5 分钟/24.6%/6.32 分钟/8.16%/6.26 分钟/7.85%/6.32 分钟/3.66%/6.26 分钟/3.61%/false
30,000 100,000 5 20/3.33 小时/44.7 分钟/32.4%/41.5 分钟/28.3%/6.32 分钟/13.2%/6.26 分钟/12.3%/6.32 分钟/3.66%/6.26 分钟/3.61%/false
100,000 30,000 0.5 5/18.0 分钟/4.24 分钟/51.3%/3.92 分钟/40.7%/1.90 分钟/38.3%/1.83 分钟/32.0%/1.90 分钟/16.1%/1.83 分钟/15.0%/false
100,000 30,000 0.5 10/18.0 分钟/4.24 分钟/79.1%/3.92 分钟/55.1%/1.90 分钟/66.1%/1.83 分钟/48.5%/1.90 分钟/16.1%/1.83 分钟/15.0%/false
100,000 30,000 0.5 20/18.0 分钟/4.24 分钟/135%/3.92 分钟/74.2%/1.90 分钟/122%/1.83 分钟/70.4%/1.90 分钟/16.1%/1.83 分钟/15.0%/false
100,000 30,000 1 5/18.0 分钟/6.00 分钟/61.1%/5.35 分钟/46.8%/1.90 分钟/38.3%/1.83 分钟/32.0%/1.90 分钟/16.1%/1.83 分钟/15.0%/false
100,000 30,000 1 10/18.0 分钟/6.00 分钟/88.9%/5.35 分钟/59.7%/1.90 分钟/66.1%/1.83 分钟/48.5%/1.90 分钟/16.1%/1.83 分钟/15.0%/false
100,000 30,000 1 20/18.0 分钟/6.00 分钟/144%/5.35 分钟/76.9%/1.90 分钟/122%/1.83 分钟/70.4%/1.90 分钟/16.1%/1.83 分钟/15.0%/false
100,000 30,000 2 5/18.0 分钟/8.49 分钟/74.9%/7.21 分钟/54.6%/1.90 分钟/38.3%/2.00 分钟/32.0%/1.90 分钟/16.1%/1.83 分钟/15.0%/true
100,000 30,000 2 10/18.0 分钟/8.49 分钟/103%/7.21 分钟/65.6%/1.90 分钟/66.1%/2.00 分钟/48.5%/1.90 分钟/16.1%/1.83 分钟/15.0%/true
100,000 30,000 2 20/18.0 分钟/8.49 分钟/158%/7.21 分钟/80.3%/1.90 分钟/122%/2.00 分钟/70.4%/1.90 分钟/16.1%/1.83 分钟/15.0%/true
100,000 30,000 5 5/18.0 分钟/13.4 分钟/102%/10.3 分钟/67.6%/1.90 分钟/38.3%/5.00 分钟/35.8%/1.90 分钟/16.1%/1.83 分钟/15.0%/true
100,000 30,000 5 10/18.0 分钟/13.4 分钟/130%/10.3 分钟/75.5%/1.90 分钟/66.1%/5.00 分钟/51.3%/1.90 分钟/16.1%/1.83 分钟/15.0%/true
100,000 30,000 5 20/18.0 分钟/13.4 分钟/186%/10.3 分钟/85.9%/1.90 分钟/122%/5.00 分钟/72.1%/1.90 分钟/16.1%/1.83 分钟/15.0%/true
100,000 50,000 0.5 5/30.0 分钟/5.48 分钟/34.9%/5.15 分钟/29.9%/2.45 分钟/24.8%/2.38 分钟/22.1%/2.45 分钟/11.5%/2.38 分钟/11.0%/false
100,000 50,000 0.5 10/30.0 分钟/5.48 分钟/51.6%/5.15 分钟/40.6%/2.45 分钟/41.5%/2.38 分钟/34.0%/2.45 分钟/11.5%/2.38 分钟/11.0%/false
100,000 50,000 0.5 20/30.0 分钟/5.48 分钟/84.9%/5.15 分钟/57.5%/2.45 分钟/74.8%/2.38 分钟/52.7%/2.45 分钟/11.5%/2.38 分钟/11.0%/false
100,000 50,000 1 5/30.0 分钟/7.75 分钟/42.5%/7.09 分钟/35.4%/2.45 分钟/24.8%/2.38 分钟/22.1%/2.45 分钟/11.5%/2.38 分钟/11.0%/false
100,000 50,000 1 10/30.0 分钟/7.75 分钟/59.2%/7.09 分钟/45.3%/2.45 分钟/41.5%/2.38 分钟/34.0%/2.45 分钟/11.5%/2.38 分钟/11.0%/false
100,000 50,000 1 20/30.0 分钟/7.75 分钟/92.5%/7.09 分钟/60.8%/2.45 分钟/74.8%/2.38 分钟/52.7%/2.45 分钟/11.5%/2.38 分钟/11.0%/false
100,000 50,000 2 5/30.0 分钟/11.0 分钟/53.2%/9.66 分钟/42.6%/2.45 分钟/24.8%/2.38 分钟/22.1%/2.45 分钟/11.5%/2.38 分钟/11.0%/false
100,000 50,000 2 10/30.0 分钟/11.0 分钟/69.8%/9.66 分钟/51.4%/2.45 分钟/41.5%/2.38 分钟/34.0%/2.45 分钟/11.5%/2.38 分钟/11.0%/false
100,000 50,000 2 20/30.0 分钟/11.0 分钟/103%/9.66 分钟/65.2%/2.45 分钟/74.8%/2.38 分钟/52.7%/2.45 分钟/11.5%/2.38 分钟/11.0%/false
100,000 50,000 5 5/30.0 分钟/17.3 分钟/74.4%/14.2 分钟/55.3%/2.45 分钟/24.8%/5.00 分钟/23.9%/2.45 分钟/11.5%/2.38 分钟/11.0%/true
100,000 50,000 5 10/30.0 分钟/17.3 分钟/91.1%/14.2 分钟/62.2%/2.45 分钟/41.5%/5.00 分钟/35.6%/2.45 分钟/11.5%/2.38 分钟/11.0%/true
100,000 50,000 5 20/30.0 分钟/17.3 分钟/124%/14.2 分钟/72.9%/2.45 分钟/74.8%/5.00 分钟/53.8%/2.45 分钟/11.5%/2.38 分钟/11.0%/true
100,000 100,000 0.5 5/1.00 小时/7.75 分钟/21.2%/7.42 分钟/19.4%/3.46 分钟/14.1%/3.40 分钟/13.2%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
100,000 100,000 0.5 10/1.00 小时/7.75 分钟/29.6%/7.42 分钟/25.8%/3.46 分钟/22.4%/3.40 分钟/20.1%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
100,000 100,000 0.5 20/1.00 小时/7.75 分钟/46.2%/7.42 分钟/37.2%/3.46 分钟/39.1%/3.40 分钟/32.4%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
100,000 100,000 1 5/1.00 小时/11.0 分钟/26.6%/10.3 分钟/23.8%/3.46 分钟/14.1%/3.40 分钟/13.2%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
100,000 100,000 1 10/1.00 小时/11.0 分钟/34.9%/10.3 分钟/29.9%/3.46 分钟/22.4%/3.40 分钟/20.1%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
100,000 100,000 1 20/1.00 小时/11.0 分钟/51.6%/10.3 分钟/40.6%/3.46 分钟/39.1%/3.40 分钟/32.4%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
100,000 100,000 2 5/1.00 小时/15.5 分钟/34.2%/14.2 分钟/29.8%/3.46 分钟/14.1%/3.40 分钟/13.2%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
100,000 100,000 2 10/1.00 小时/15.5 分钟/42.5%/14.2 分钟/35.4%/3.46 分钟/22.4%/3.40 分钟/20.1%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
100,000 100,000 2 20/1.00 小时/15.5 分钟/59.2%/14.2 分钟/45.3%/3.46 分钟/39.1%/3.40 分钟/32.4%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
100,000 100,000 5 5/1.00 小时/24.5 分钟/49.2%/21.3 分钟/40.6%/3.46 分钟/14.1%/5.00 分钟/13.6%/3.46 分钟/7.44%/3.40 分钟/7.22%/true
100,000 100,000 5 10/1.00 小时/24.5 分钟/57.5%/21.3 分钟/45.4%/3.46 分钟/22.4%/5.00 分钟/20.5%/3.46 分钟/7.44%/3.40 分钟/7.22%/true
100,000 100,000 5 20/1.00 小时/24.5 分钟/74.2%/21.3 分钟/53.8%/3.46 分钟/39.1%/5.00 分钟/32.7%/3.46 分钟/7.44%/3.40 分钟/7.22%/true`.split('\n');
/** 三位有效数字时离四舍五入的中点有多远（以最后一位为单位，0.5 是正好在一位上，0 是正好在中点上） */
const midDist = (x: number) => {
  const u = 10 ** (Math.floor(Math.log10(x)) - 2);
  const f = x / u - Math.floor(x / u);
  return Math.abs(f - 0.5);
};
/** 一个设定下各种保存方式的 M、停顿、重启、写一次的时间 */
const setting = (ni: number, mi: number, di: number, ri: number) => ({ mtbf: (60 * CK_M1S[mi]) / CK_NS[ni], delta: CK_DELTAS[di], restart: CK_RESTARTS[ri] });

describe('the checkpoint-interval model (示意 constants)', () => {
  it('the settings, the constants and the sliders’ start: 10,000 GPUs, 30,000 hours a GPU, a 1-minute save, a 10-minute restart', () => {
    expect(CK_NS).toEqual([1000, 3000, 10000, 30000, 100000]);
    expect(CK_M1S).toEqual([30000, 50000, 100000]);
    expect(CK_DELTAS).toEqual([0.5, 1, 2, 5]);
    expect(CK_RESTARTS).toEqual([5, 10, 20]);
    expect(CK_INIT).toEqual({ n: 2, m1: 0, d: 1, r: 1 });
    expect([CK_NS[CK_INIT.n], CK_M1S[CK_INIT.m1], CK_DELTAS[CK_INIT.d], CK_RESTARTS[CK_INIT.r]]).toEqual([10000, 30000, 1, 10]);
    expect([CK_STALL, CK_RESTART_MEM]).toEqual([0.1, 1]);
    expect(CK_KEYS).toEqual(['sync', 'async', 'mem']);
    expect(CK_NAMES).toEqual({ sync: '同步保存', async: '异步保存', mem: '内存副本' });
    expect(SETTINGS.length).toBe(180);
  });

  it('the three ways to save: what stalls, what restarts, what must finish before the next save', () => {
    expect(ckSave('sync', 2, 20)).toEqual({ stall: 2, restart: 20, write: 0 });
    expect(ckSave('async', 2, 20)).toEqual({ stall: 0.1, restart: 20, write: 2 });
    expect(ckSave('mem', 2, 20)).toEqual({ stall: 0.1, restart: 1, write: 0 });
    expect(ckSave('sync', Number.MIN_VALUE, 0)).toEqual({ stall: Number.MIN_VALUE, restart: 0, write: 0 });
    expect(() => ckSave('fast' as CkKey, 1, 10)).toThrow('the way to save is sync, async or mem, got fast');
    for (const bad of [0, -1, NaN, Infinity]) expect(() => ckSave('sync', bad, 10)).toThrow(`the save time δ must be a positive finite number, got ${bad}`);
    for (const bad of [-1e-9, NaN, Infinity]) expect(() => ckSave('mem', 1, bad)).toThrow(`the restart time R must be a non-negative finite number, got ${bad}`);
  });

  it('the job MTBF is M₁/N for N independent GPUs with exponential failures', () => {
    expect(ckJobMtbf(60 * 30000, 10000)).toBe(180);
    expect(ckJobMtbf(30000, 10000)).toBe(3);
    expect(ckJobMtbf(60 * 30000, 100000)).toBe(18);
    // FT-HSDP（2602.00277 v1）分析时取 10 万张卡上每 18 分钟坏一次：每张卡 30,000 小时（本页算的）
    expect(ckJobMtbf(60 * 30000, 100000)).toBe(18);
    expect(ckJobMtbf(5, 1)).toBe(5);
    expect(ckJobMtbf(Number.MIN_VALUE, Number.MAX_SAFE_INTEGER)).toBe(0);
    for (const bad of [0, -1, 1.5, NaN, Infinity, 2 ** 53]) expect(() => ckJobMtbf(100, bad)).toThrow(`the GPU count N must be a positive integer, got ${bad}`);
    for (const bad of [0, -1, NaN, Infinity]) expect(() => ckJobMtbf(bad, 10)).toThrow(`the per-GPU mean time between failures must be a positive finite number, got ${bad}`);
  });

  it('Young’s first-order interval √(2δM) and its waste √(2δ/M) + R/M: the check values the page gives', () => {
    // δ = 1 分钟、M = 180 分钟：τ* = √360 = 18.97 分钟，一阶估的损失 10.54%，R = 5 分钟时 13.32%
    expect(ckYoung(1, 180)).toBe(Math.sqrt(360));
    expect(ckYoung(1, 180).toFixed(2)).toBe('18.97');
    // 一阶估在 τ* 上是 √(2δ/M) + R/M（两种算法实测差 0，留一个末位）
    expect(Math.abs(ckFirstOrder(ckYoung(1, 180), 1, 180, 0) - Math.sqrt(2 / 180))).toBeLessThan(1e-16);
    expect(ckFirstOrder(ckYoung(1, 180), 1, 180, 0).toFixed(4)).toBe('0.1054');
    expect(ckFirstOrder(ckYoung(1, 180), 1, 180, 5).toFixed(4)).toBe('0.1332');
    // 三项各有自己的系数：δ/τ、τ/(2M)、R/M
    expect(ckFirstOrder(2, 1, 8, 4)).toBe(0.5 + 0.125 + 0.5);
    expect(ckFirstOrder(4, 3, 16, 0)).toBe(0.75 + 0.125);
    // δ 降到原来的 1/10：τ* 和损失都降到原来的 1/√10（6.000 分钟、3.333%）
    expect(ckYoung(0.1, 180)).toBe(6);
    expect(ckFirstOrder(6, 0.1, 180, 0).toFixed(5)).toBe('0.03333');
    expect(Math.abs(ckFirstOrder(ckYoung(1, 180), 1, 180, 0) / ckFirstOrder(ckYoung(0.1, 180), 0.1, 180, 0) - Math.sqrt(10))).toBeLessThan(1e-14);
    // τ* 让一阶估最小：两边各挪 1% 都更大
    for (const [d, m] of [[1, 180], [5, 18], [0.1, 6000]]) {
      const t = ckYoung(d, m);
      expect(ckFirstOrder(t * 1.01, d, m, 0)).toBeGreaterThan(ckFirstOrder(t, d, m, 0));
      expect(ckFirstOrder(t * 0.99, d, m, 0)).toBeGreaterThan(ckFirstOrder(t, d, m, 0));
    }
    for (const bad of [0, -1, NaN, Infinity]) {
      expect(() => ckYoung(bad, 180)).toThrow(`the save time δ must be a positive finite number, got ${bad}`);
      expect(() => ckYoung(1, bad)).toThrow(`the mean time between failures M must be a positive finite number, got ${bad}`);
      expect(() => ckFirstOrder(bad, 1, 180, 0)).toThrow(`the interval τ must be a positive finite number, got ${bad}`);
      expect(() => ckFirstOrder(10, bad, 180, 0)).toThrow(`the save time δ must be a positive finite number, got ${bad}`);
      expect(() => ckFirstOrder(10, 1, bad, 0)).toThrow(`the mean time between failures M must be a positive finite number, got ${bad}`);
    }
    for (const bad of [-1e-9, NaN, Infinity]) expect(() => ckFirstOrder(10, 1, 180, bad)).toThrow(`the restart time R must be a non-negative finite number, got ${bad}`);
    expect(ckYoung(Number.MIN_VALUE, 2)).toBeGreaterThan(0);
    expect(ckFirstOrder(1, 1, 1, 0)).toBe(1.5);
  });

  it('the exponential model: 1 − τ/(M e^{R/M}(e^{(τ+δ)/M} − 1)), its optimum e^{(τ+δ)/M}(1 − τ/M) = 1 and the page’s 18.31 minutes', () => {
    // δ = 1、M = 180：最低点 18.3129 分钟，损失 10.17%（R = 0；等价的开销 T_w/T_s − 1 是 11.33%），R = 5 时 12.63%；在 Young 的 18.97 分钟上 10.18%
    const b = ckBest(180, 1);
    expect(b.toFixed(4)).toBe('18.3129');
    expect(ckLost(b, 180, 1, 0).toFixed(4)).toBe('0.1017');
    expect((1 / (1 - ckLost(b, 180, 1, 0)) - 1).toFixed(4)).toBe('0.1133');
    expect(ckLost(b, 180, 1, 5).toFixed(4)).toBe('0.1263');
    expect(ckLost(ckYoung(1, 180), 180, 1, 0).toFixed(4)).toBe('0.1018');
    // 式子本身：几个点上和直接写出来的算法比（实测差 0，留几个末位）
    for (const [t, m, s, r] of [[10, 180, 1, 10], [0.1, 18, 5, 20], [1000, 6000, 0.1, 1], [3, 60, 0.5, 0]]) {
      expect(Math.abs(ckLost(t, m, s, r) - (1 - t / (m * Math.exp(r / m) * (Math.exp((t + s) / m) - 1))))).toBeLessThan(1e-12);
    }
    // 重启只乘一个 e^{R/M}：R 越大损失越大，最低点不动
    expect(ckLost(10, 180, 1, 20)).toBeGreaterThan(ckLost(10, 180, 1, 10));
    expect(1 - ckLost(10, 180, 1, 20)).toBeCloseTo((1 - ckLost(10, 180, 1, 0)) / Math.exp(20 / 180), 14);
    // 最低点满足 e^{(τ+δ)/M}(1 − τ/M) = 1（实测最多差 2.2 × 10⁻¹⁶），而且是暴力搜出来的最低点：每十倍 2000 个点里最低的那个离它不到一格
    const ms = [...new Set(SETTINGS.map(([ni, mi]) => setting(ni, mi, 0, 0).mtbf))];
    expect(ms.length).toBe(13);
    for (const m of ms)
      for (const s of [CK_STALL, ...CK_DELTAS]) {
        const t = ckBest(m, s);
        expect(Math.abs(Math.exp((t + s) / m) * (1 - t / m) - 1)).toBeLessThan(1e-14);
        let arg = 0;
        let low = Infinity;
        for (let i = 0; i <= 8000; i++) {
          const tau = 10 ** (-1 + i / 2000);
          const l = ckLost(tau, m, s, 10);
          if (l < low) [low, arg] = [l, tau];
        }
        expect(low).toBeGreaterThanOrEqual(ckLost(t, m, s, 10) - 1e-15);
        expect(Math.abs(Math.log10(arg / t))).toBeLessThan(1 / 2000);
        // R = 0 和 R = 20 时最低点一样
        expect(ckLost(t * 1.001, m, s, 0)).toBeGreaterThan(ckLost(t, m, s, 0));
        expect(ckLost(t * 0.999, m, s, 20)).toBeGreaterThan(ckLost(t, m, s, 20));
      }
    // δ ≪ M 时和一阶估一致：M = 6000、δ = 0.1 时 τ 差 0.1%，δ/M 大时差得多（M = 18、δ = 5 时 13.4 对 10.3 分钟）
    expect(Math.abs(ckBest(6000, 0.1) / ckYoung(0.1, 6000) - 1)).toBeLessThan(0.002);
    expect(ckYoung(5, 18) / ckBest(18, 5)).toBeGreaterThan(1.29);
  });

  it('an async save needs τ ≥ the write time: the optimum is pushed to it, and shorter intervals are refused', () => {
    expect(ckBest(18, 0.1, 5)).toBe(5);
    expect(ckBest(18, 0.1, 1)).toBe(ckBest(18, 0.1));
    expect(ckBest(18, 0.1, 0)).toBe(ckBest(18, 0.1));
    expect(ckLost(5, 18, 0.1, 10, 5)).toBe(ckLost(5, 18, 0.1, 10));
    expect(() => ckLost(4.999, 18, 0.1, 10, 5)).toThrow('an async save needs the interval τ to be at least the write time, got τ = 4.999, write = 5');
    for (const bad of [-1e-9, NaN, Infinity]) {
      expect(() => ckLost(5, 18, 0.1, 10, bad)).toThrow(`the write time must be a non-negative finite number, got ${bad}`);
      expect(() => ckBest(18, 0.1, bad)).toThrow(`the write time must be a non-negative finite number, got ${bad}`);
      expect(() => ckLost(5, 18, 0.1, bad)).toThrow(`the restart time R must be a non-negative finite number, got ${bad}`);
    }
    for (const bad of [0, -1, NaN, Infinity]) {
      expect(() => ckLost(bad, 18, 0.1, 10)).toThrow(`the interval τ must be a positive finite number, got ${bad}`);
      expect(() => ckLost(5, bad, 0.1, 10)).toThrow(`the mean time between failures M must be a positive finite number, got ${bad}`);
      expect(() => ckLost(5, 18, bad, 10)).toThrow(`the stall must be a positive finite number, got ${bad}`);
      expect(() => ckBest(bad, 0.1)).toThrow(`the mean time between failures M must be a positive finite number, got ${bad}`);
      expect(() => ckBest(18, bad)).toThrow(`the stall must be a positive finite number, got ${bad}`);
    }
    expect(ckLost(0.001, 18, 0.001, 0, 0)).toBeGreaterThan(0);
    expect(ckLost(Number.MIN_VALUE, 18, Number.MIN_VALUE, 0, 0)).toBe(-Infinity);
    expect(ckBest(1, Number.MIN_VALUE)).toBeGreaterThan(0);
  });
});

describe('readouts', () => {
  it('the formats: three significant digits, minutes below an hour, hours above; a percentage that can pass 100%', () => {
    expect([0.01, 1, 5.93, 18.3129, 999.4].map(ckMin)).toEqual([`0.0100${NB}分钟`, `1.00${NB}分钟`, `5.93${NB}分钟`, `18.3${NB}分钟`, `999${NB}分钟`]);
    for (const bad of [0.0099, 999.5, 1000, NaN, -1, Infinity]) expect(() => ckMin(bad)).toThrow(`a time in [0.01, 999.5) minutes, got ${bad}`);
    expect([0.00001, 0.0593, 0.15, 1.3, 9.9949].map(ckPct)).toEqual(['0.00100%', '5.93%', '15.0%', '130%', '999%']);
    for (const bad of [0.0000099, 9.996, 10, NaN, -0.1, Infinity]) expect(() => ckPct(bad)).toThrow(`a share whose percentage is in [0.001, 999.5), got ${bad}`);
    expect([1, 18, 59.9, 60, 180, 6000, 59969].map(ckMtbf)).toEqual([`1.00${NB}分钟`, `18.0${NB}分钟`, `59.9${NB}分钟`, `1.00${NB}小时`, `3.00${NB}小时`, `100${NB}小时`, `999${NB}小时`]);
    for (const bad of [0.99, 59970, NaN, -1, Infinity]) expect(() => ckMtbf(bad)).toThrow(`a mean time between failures in [1, 59970) minutes, got ${bad}`);
    expect([0, 999, 1000, 10000, 100000, 1234567, Number.MAX_SAFE_INTEGER].map(ckInt)).toEqual(['0', '999', '1,000', '10,000', '100,000', '1,234,567', '9,007,199,254,740,991']);
    for (const bad of [-1, 1.5, NaN, 2 ** 53]) expect(() => ckInt(bad)).toThrow(`a non-negative safe integer, got ${bad}`);
  });

  it('every setting: the readouts, the async optimum pushed to τ = δ exactly when Young’s τ* is shorter than the write, the aria-label and the data-*', () => {
    expect(SETTINGS.map(([ni, mi, di, ri]) => line(ni, mi, di, ri))).toEqual(TABLE);
    expect(TABLE.filter((l) => l.endsWith('/true')).length).toBe(18);
    for (const [ni, mi, di, ri] of SETTINGS) {
      const r = ckReadouts(ni, mi, di, ri);
      const { mtbf, delta, restart } = setting(ni, mi, di, ri);
      expect([r.n, r.m1, r.d, r.r]).toEqual([ckInt(CK_NS[ni]), ckInt(CK_M1S[mi]), String(delta), String(restart)]);
      expect(r.bound).toBe(String(ckYoung(CK_STALL, mtbf) < delta));
      expect(r.bound).toBe(String(ckBest(mtbf, CK_STALL) < delta));
      const h = render(ni, mi, di, ri);
      const [, mt, , , sb, sl, , , ab, al, , , mb, ml, bound] = TABLE[SETTINGS.findIndex((s) => s.join() === [ni, mi, di, ri].join())].split('/');
      const nb = (x: string) => x.replace(' ', NB);
      expect(h).toContain(
        `aria-label="${ckInt(CK_NS[ni])}${NB}张卡、每张卡平均 ${ckInt(CK_M1S[mi])}${NB}小时出一次故障，整个任务平均 ${nb(mt)} 出一次；保存 ${delta}${NB}分钟、从存储重启 ${restart}${NB}分钟时，同步保存的最低点在 ${nb(sb)}，损失 ${sl}；异步保存${bound === 'true' ? '被写一次的时间顶在' : '的最低点在'} ${nb(ab)}，损失 ${al}；内存副本的最低点在 ${nb(mb)}，损失 ${ml}"`,
      );
      expect(h.startsWith(`<div class="ckx" data-n="${CK_NS[ni]}" data-m1="${CK_M1S[mi]}" data-delta="${delta}" data-restart="${restart}" data-bound="${bound}">`)).toBe(true);
    }
    for (const bad of [-1, 5, 1.5, NaN]) expect(() => ckReadouts(bad, 0, 1, 1)).toThrow(`the GPU slider is an integer in [0, 4], got ${bad}`);
    for (const bad of [-1, 3, 0.5, NaN]) expect(() => ckReadouts(2, bad, 1, 1)).toThrow(`the failure-interval slider is an integer in [0, 2], got ${bad}`);
    for (const bad of [-1, 4, 0.5, NaN]) expect(() => ckReadouts(2, 0, bad, 1)).toThrow(`the save-time slider is an integer in [0, 3], got ${bad}`);
    for (const bad of [-1, 3, 0.5, NaN]) expect(() => ckReadouts(2, 0, 1, bad)).toThrow(`the restart slider is an integer in [0, 2], got ${bad}`);
    expect([ckReadouts(4, 0, 0, 0).n, ckReadouts(0, 2, 0, 0).m1, ckReadouts(0, 0, 3, 0).d, ckReadouts(0, 0, 0, 2).r]).toEqual(['100,000', '100,000', '5', '20']);
  });

  it('no readout sits near a rounding midpoint (at least 0.001 of the last digit away; measured 0.0063 at 1,000 GPUs, 30,000 hours, R = 20, the sync loss 4.36494…%)', () => {
    let worst = 1;
    let n = 0;
    for (const [ni, mi, di, ri] of SETTINGS) {
      const { mtbf, delta, restart } = setting(ni, mi, di, ri);
      const raw = [mtbf < 60 ? mtbf : mtbf / 60];
      for (const k of CK_KEYS) {
        const s = ckSave(k, delta, restart);
        const y = ckYoung(s.stall, mtbf);
        const b = ckBest(mtbf, s.stall, s.write);
        raw.push(y, 100 * ckFirstOrder(y, s.stall, mtbf, s.restart), b, 100 * ckLost(b, mtbf, s.stall, s.restart, s.write));
      }
      for (const x of raw) {
        n++;
        // 正好是三位有效数字的（6.00、5.00、18.0 分钟，3.00 小时）离中点 0.5
        worst = Math.min(worst, midDist(x));
      }
    }
    expect(n).toBe(180 * 13);
    expect(worst).toBeGreaterThan(0.001);
    expect(worst.toFixed(4)).toBe('0.0063');
  });
});

describe('CkptPlot', () => {
  it('the geometry helpers, with their guards and the layout', () => {
    expect([0.1, 1, 10, 100, 1000, 0.5, 2, 5].map(ckxX)).toEqual([44, 129, 214, 299, 384, 103.41, 154.59, 188.41]);
    expect([1, 0.1, 0.01, 10 ** -2.5].map(ckxY)).toEqual([24, 79.2, 134.4, 162]);
    for (const bad of [0.0999, 1000.1, NaN]) expect(() => ckxX(bad)).toThrow(`an interval in [0.1, 1000] minutes, got ${bad}`);
    for (const bad of [0.00316, 1.0000001, NaN]) expect(() => ckxY(bad)).toThrow(`a share in [10^-2.5, 1], got ${bad}`);
    expect(CKX).toEqual({ W: 400, H: 230, X0: 44, PW: 340, Y0: 24, PH: 138, XMIN: -1, XMAX: 3, YMIN: -2.5, YMAX: 0, PER_DECADE: 40, HB: 6, DOT_R: 3.5, TRI_W: 4, TRI_H: 7, TITLE_Y: 14, TICK_Y: 173, NAME_Y: 186, LEGEND_Y: 204, LEGEND_Y2: 221, SWATCH_W: 12 });
    expect(ckxTri(100, 50)).toBe('96,43 104,43 100,50');
    expect(ckxTri(10.25, 3.5)).toBe('6.25,-3.5 14.25,-3.5 10.25,3.5');
    // 161 个 10 的幂，加上不在上面的 δ（0.5、2、5 分钟；1 分钟正好是第 40 个）
    expect(ckxTaus(1).length).toBe(161);
    expect([ckxTaus(1)[0], ckxTaus(1)[40], ckxTaus(1)[160]]).toEqual([0.1, 1, 1000]);
    expect([0.5, 2, 5].map((d) => [ckxTaus(d).length, ckxTaus(d).indexOf(d)])).toEqual([[162, 28], [162, 53], [162, 68]]);
    for (const d of CK_DELTAS) for (const [a, b] of ckxTaus(d).slice(1).map((t, i) => [ckxTaus(d)[i], t])) expect(a).toBeLessThan(b);
    for (const bad of [0, NaN]) expect(() => ckxTaus(bad)).toThrow(`the save time δ must be a positive finite number, got ${bad}`);
    // 标题（10px，30 个字左右）、横轴名在画板里；刻度在框下面，两行图例和横轴名、彼此隔 14 以上，第二行的字框离下边还有 2
    expect(4 + 30 * 10).toBeLessThanOrEqual(CKX.W);
    expect(CKX.X0 + CKX.PW).toBeLessThanOrEqual(CKX.W - 16);
    expect(CKX.TICK_Y - 9).toBeGreaterThan(CKX.Y0 + CKX.PH);
    expect(CKX.TITLE_Y + 3).toBeLessThan(CKX.Y0 - 3);
    expect(CKX.LEGEND_Y - CKX.NAME_Y).toBeGreaterThanOrEqual(16);
    expect(CKX.LEGEND_Y2 - CKX.LEGEND_Y).toBeGreaterThanOrEqual(14);
    expect(CKX.LEGEND_Y2 + 2.7 + 2).toBeLessThanOrEqual(CKX.H);
  });

  it('the curves: the shared samples, the async one from τ = δ, every loss inside the axis, and the hit bands that never overlap', () => {
    let deepest = 0;
    for (const [ni, mi, di, ri] of SETTINGS) {
      const { mtbf, delta, restart } = setting(ni, mi, di, ri);
      const taus = ckxTaus(delta);
      const curves = Object.fromEntries(CK_KEYS.map((k) => [k, ckxCurve(k, mtbf, delta, restart)])) as Record<CkKey, [number, number][]>;
      expect(curves.sync.map(([t]) => t)).toEqual(taus);
      expect(curves.mem.map(([t]) => t)).toEqual(taus);
      expect(curves.async.map(([t]) => t)).toEqual(taus.filter((t) => t >= delta));
      expect(curves.async[0][0]).toBe(delta);
      let off = 0;
      for (const k of CK_KEYS) {
        const s = ckSave(k, delta, restart);
        for (const [t, l] of curves[k]) if (l !== ckLost(t, mtbf, s.stall, s.restart, s.write) || !(l >= 10 ** -2.5 && l <= 1)) off++;
        expect(ckxPoints(k, mtbf, delta, restart)).toBe(curves[k].map(([t, l]) => `${ckxX(t)},${ckxY(l)}`).join(' '));
      }
      expect(off).toBe(0);
      // 同一个 τ 上同步保存的损失最大、内存副本最小：三条线不相交（画到像素上可以相等；y 往下长）
      const ys = Object.fromEntries(CK_KEYS.map((k) => [k, new Map(curves[k].map(([t, l]) => [t, ckxY(l)]))])) as Record<CkKey, Map<number, number>>;
      let cross = 0;
      for (const t of taus) {
        if (ys.sync.get(t)! > ys.mem.get(t)!) cross++;
        if (t >= delta && (ys.sync.get(t)! > ys.async.get(t)! || ys.async.get(t)! > ys.mem.get(t)!)) cross++;
      }
      expect(cross).toBe(0);
      const bands = ckxBands(mtbf, delta, restart);
      let bad = 0;
      let lowest = 0;
      const edge = {} as Record<CkKey, Map<number, [number, number]>>;
      for (const k of CK_KEYS) {
        const p = bands[k].split(' ').map((s) => s.split(',').map(Number));
        const m = curves[k].length;
        expect(p.length).toBe(2 * m);
        edge[k] = new Map();
        curves[k].forEach(([t], i) => {
          const [x, top] = p[i];
          const [x2, bot] = p[2 * m - 1 - i];
          const y = ys[k].get(t)!;
          const others = CK_KEYS.filter((o) => o !== k && ys[o].has(t)).map((o) => ys[o].get(t)!);
          // 上沿是 y − 6、画图区的上沿和上面每条线到这条线的中点里最低的一个，下沿是 y + 6 和下面每条线到这条线的中点里最高的一个（按 0.001 取整）；下沿和画图区的下边隔 8 以上
          const top0 = Number(Math.max(y - CKX.HB, CKX.Y0, ...others.filter((o) => o <= y).map((o) => (o + y) / 2)).toFixed(3));
          const bot0 = Number(Math.min(y + CKX.HB, ...others.filter((o) => o >= y).map((o) => (o + y) / 2)).toFixed(3));
          if (x !== ckxX(t) || x2 !== ckxX(t) || top !== top0 || bot !== bot0 || top > y + 1e-9 || bot < y - 1e-9 || top < CKX.Y0 || bot > CKX.Y0 + CKX.PH - 8) bad++;
          lowest = Math.max(lowest, y);
          edge[k].set(t, [top, bot]);
        });
      }
      expect(bad).toBe(0);
      deepest = Math.max(deepest, lowest);
      // 和别的带子在每个采样点上不重叠（共用采样点，两个点之间也不重叠）
      let overlap = 0;
      for (const t of taus)
        for (const a of CK_KEYS)
          for (const b of CK_KEYS) {
            if (a >= b || !edge[a].has(t) || !edge[b].has(t)) continue;
            const [ta, ba] = edge[a].get(t)!;
            const [tb, bb] = edge[b].get(t)!;
            if (Math.min(ba, bb) - Math.max(ta, tb) > 1e-9) overlap++;
          }
      expect(overlap).toBe(0);
    }
    // 最低的一点（1,000 张卡、100,000 小时的内存副本，损失约 0.59%）画在 146.93，离下边 162 有 15.07
    expect(deepest).toBe(146.93);
    // 默认（M = 180 分钟）在 τ = 1 分钟处：三块带子各 12 高或剪到中点
    const d = ckxBands(180, 1, 10);
    const at = (k: CkKey, i: number) => {
      const p = d[k].split(' ');
      return [p[i], p[p.length - 1 - i]];
    };
    expect([at('sync', 40), at('async', 0), at('mem', 40)]).toEqual([
      ['129,33.24', '129,45.24'],
      ['129,64.68', '129,75.095'],
      ['129,75.095', '129,85.51'],
    ]);
  });

  it('the markers: a dot at each curve’s optimum and Young’s triangle with its tip on the curve, none for async when τ* is shorter than the write', () => {
    for (const [ni, mi, di, ri] of SETTINGS) {
      const { mtbf, delta, restart } = setting(ni, mi, di, ri);
      for (const k of CK_KEYS) {
        const s = ckSave(k, delta, restart);
        const mk = ckxMarks(k, mtbf, delta, restart);
        const b = ckBest(mtbf, s.stall, s.write);
        const y = ckYoung(s.stall, mtbf);
        expect(mk.best).toEqual({ x: ckxX(b), y: ckxY(ckLost(b, mtbf, s.stall, s.restart, s.write)) });
        expect(mk.young).toEqual(y < s.write ? null : { x: ckxX(y), y: ckxY(ckLost(y, mtbf, s.stall, s.restart, s.write)) });
        if (k !== 'async') expect(mk.young).not.toBeNull();
      }
    }
    expect(CK_KEYS.map((k) => ckxMarks(k, 180, 1, 10))).toEqual([
      { best: { x: 236.33, y: 69.43 }, young: { x: 237.64, y: 69.43 } },
      { best: { x: 194.73, y: 83.03 }, young: { x: 195.14, y: 83.03 } },
      { best: { x: 194.73, y: 102.19 }, young: { x: 195.14, y: 102.19 } },
    ]);
    expect(ckxMarks('async', 18, 5, 10)).toEqual({ best: { x: 188.41, y: 39.98 }, young: null });
  });

  it('the title, frame, grid, ticks and axis name at every setting', () => {
    for (const [ni, mi, di, ri] of SETTINGS) {
      const mt = TABLE[SETTINGS.findIndex((s) => s.join() === [ni, mi, di, ri].join())].split('/')[1].replace(' ', NB);
      expect(render(ni, mi, di, ri)).toContain(
        `<text class="ckx__title" x="4" y="14">整个任务平均 ${mt} 出一次故障：丢掉的墙钟时间（对数刻度）</text><rect class="ckx__frame" x="44" y="24" width="340" height="138"></rect><line class="ckx__grid" x1="44" y1="134.4" x2="384" y2="134.4"></line><line class="ckx__grid" x1="44" y1="79.2" x2="384" y2="79.2"></line><line class="ckx__grid" x1="129" y1="24" x2="129" y2="162"></line><line class="ckx__grid" x1="214" y1="24" x2="214" y2="162"></line><line class="ckx__grid" x1="299" y1="24" x2="299" y2="162"></line><text class="ckx__tick" x="41" y="137.4" text-anchor="end">1%</text><text class="ckx__tick" x="41" y="82.2" text-anchor="end">10%</text><text class="ckx__tick" x="41" y="27" text-anchor="end">100%</text><text class="ckx__tick" x="44" y="173" text-anchor="middle">0.1</text><text class="ckx__tick" x="129" y="173" text-anchor="middle">1</text><text class="ckx__tick" x="214" y="173" text-anchor="middle">10</text><text class="ckx__tick" x="299" y="173" text-anchor="middle">100</text><text class="ckx__tick" x="384" y="173" text-anchor="middle">1000</text><text class="ckx__tick" x="214" y="186" text-anchor="middle">checkpoint 间隔 τ（分钟，对数刻度）</text>`,
      );
    }
  });

  it('the groups in drawing order at every setting: the wall at τ = δ outside every group, the three sets, then the three marker groups', () => {
    for (const [ni, mi, di, ri] of SETTINGS) {
      const { mtbf, delta, restart } = setting(ni, mi, di, ri);
      const bands = ckxBands(mtbf, delta, restart);
      const wall = `<line class="ckx__wall ckx__wall--plot" x1="${ckxX(delta)}" y1="24" x2="${ckxX(delta)}" y2="162"></line>`;
      const sets = CK_KEYS.map((k) => `<g class="ckx__set ckx__set--${k}" data-hl="${k}"><polygon class="ckx__hitband" points="${bands[k]}"></polygon><polyline class="ckx__curve ckx__curve--${k}" points="${ckxPoints(k, mtbf, delta, restart)}"></polyline></g>`).join('');
      const marks = CK_KEYS.map((k) => {
        const mk = ckxMarks(k, mtbf, delta, restart);
        const tri = mk.young ? `<polygon class="ckx__tri ckx__fill--${k}" points="${ckxTri(mk.young.x, mk.young.y)}"></polygon>` : '';
        return `<g class="ckx__mk ckx__mk--${k}" data-hl="${k}">${tri}<circle class="ckx__dot ckx__fill--${k}" cx="${mk.best.x}" cy="${mk.best.y}" r="3.5"></circle></g>`;
      }).join('');
      const h = render(ni, mi, di, ri);
      expect(h).toContain(`对数刻度）</text>${wall}${sets}${marks}<g class="ckx__key">`);
      const bound = ckReadouts(ni, mi, di, ri).bound === 'true';
      expect(count(h, /class="ckx__tri ckx__fill--/g)).toBe(bound ? 2 : 3);
      expect(count(h, /class="ckx__dot ckx__fill--(sync|async|mem)"/g)).toBe(3);
    }
    // 默认：同步保存的三角尖在 (237.64, 69.43)，圆心在 (236.33, 69.43)
    const h = render(2, 0, 1, 1);
    expect(h).toContain('<g class="ckx__mk ckx__mk--sync" data-hl="sync"><polygon class="ckx__tri ckx__fill--sync" points="233.64,62.43 241.64,62.43 237.64,69.43"></polygon><circle class="ckx__dot ckx__fill--sync" cx="236.33" cy="69.43" r="3.5"></circle></g>');
    expect(h).toContain('<line class="ckx__wall ckx__wall--plot" x1="129" y1="24" x2="129" y2="162"></line>');
    // 10 万张卡、30,000 小时、δ = 5：异步保存没有三角，圆在竖虚线上
    expect(render(4, 0, 3, 1)).toContain(`<g class="ckx__mk ckx__mk--async" data-hl="async"><circle class="ckx__dot ckx__fill--async" cx="188.41" cy="39.98" r="3.5"></circle></g>`);
  });

  it('the legend at every setting, and each key on one set, one marker group and one readout row', () => {
    const legend =
      '<g class="ckx__key"><g class="ckx__pair ckx__pair--sync"><line class="ckx__swatch ckx__curve ckx__curve--sync" x1="4" y1="201" x2="16" y2="201"></line><text class="ckx__name" x="20" y="204">同步保存</text></g><g class="ckx__pair ckx__pair--async"><line class="ckx__swatch ckx__curve ckx__curve--async" x1="74" y1="201" x2="86" y2="201"></line><text class="ckx__name" x="90" y="204">异步保存</text></g><g class="ckx__pair ckx__pair--mem"><line class="ckx__swatch ckx__curve ckx__curve--mem" x1="144" y1="201" x2="156" y2="201"></line><text class="ckx__name" x="160" y="204">内存副本</text></g><g class="ckx__pair ckx__pair--best"><circle class="ckx__swatch ckx__dot ckx__fill--plain" cx="10" cy="218" r="3.5"></circle><text class="ckx__name" x="20" y="221">曲线的最低点</text></g><g class="ckx__pair ckx__pair--young"><polygon class="ckx__swatch ckx__tri ckx__fill--plain" points="94,214 102,214 98,221"></polygon><text class="ckx__name" x="108" y="221">Young 的一阶估计</text></g><g class="ckx__pair ckx__pair--wall"><line class="ckx__swatch ckx__wall" x1="210" y1="213" x2="210" y2="222"></line><text class="ckx__name" x="220" y="221">异步保存要 τ ≥ δ</text></g></g>';
    for (const [ni, mi, di, ri] of SETTINGS) {
      const h = render(ni, mi, di, ri);
      expect(h).toContain(`${legend}</svg>`);
      for (const key of CK_KEYS) expect(count(h, new RegExp(`data-hl="${key}"`, 'g'))).toBe(3);
      expect(count(h, /data-hl=/g)).toBe(9);
      expect(count(h, /class="ckx__hitband"/g)).toBe(3);
      expect(count(h, /<line class="[^"]*ckx__wall/g)).toBe(2);
      expect(count(h, /<text /g)).toBe(1 + 3 + 5 + 1 + 6);
      expect(h).not.toContain('<!--');
    }
  });

  it('the readout rows at every setting: the job MTBF without a key, then one row a way to save with its numbers', () => {
    for (const [ni, mi, di, ri] of SETTINGS) {
      const { delta, restart } = setting(ni, mi, di, ri);
      const f = TABLE[SETTINGS.findIndex((s) => s.join() === [ni, mi, di, ri].join())].split('/').map((x) => x.replace(' ', NB));
      const b = (k: string, i: number) => `<b data-v="${k}">${f[i]}</b>`;
      const n = ckInt(CK_NS[ni]);
      const m1 = ckInt(CK_M1S[mi]);
      const bound = f[14] === 'true';
      expect(render(ni, mi, di, ri)).toContain(
        `<div class="ckx__read"><p class="ckx__row-read">${n}${NB}张卡、每张卡平均 ${m1}${NB}小时出一次故障：整个任务平均 ${b('mtbf', 1)} 出一次</p>` +
          `<p class="ckx__row-read" data-hl="sync">同步保存（每次停 ${delta}${NB}分钟，从存储重启 ${restart}${NB}分钟）：Young 的 τ* ${b('syncYoung', 2)}，一阶估的损失 ${b('syncFirst', 3)}；曲线的最低点 ${b('syncBest', 4)}，损失 ${b('syncLost', 5)}</p>` +
          `<p class="ckx__row-read" data-hl="async">异步保存（每次停 0.1${NB}分钟，后台写 ${delta}${NB}分钟，从存储重启 ${restart}${NB}分钟）：Young 的 τ* ${b('asyncYoung', 6)}，一阶估的损失 ${b('asyncFirst', 7)}${bound ? '；τ 不能比写一次短，最低点顶在 ' : '；曲线的最低点 '}${b('asyncBest', 8)}，损失 ${b('asyncLost', 9)}</p>` +
          `<p class="ckx__row-read" data-hl="mem">内存副本（每次停 0.1${NB}分钟，从别的节点的内存恢复 1${NB}分钟）：Young 的 τ* ${b('memYoung', 10)}，一阶估的损失 ${b('memFirst', 11)}；曲线的最低点 ${b('memBest', 12)}，损失 ${b('memLost', 13)}</p></div></div>`,
      );
    }
    const h = render(2, 0, 1, 1);
    expect(['mtbf', 'syncYoung', 'syncFirst', 'syncBest', 'syncLost', 'asyncYoung', 'asyncFirst', 'asyncBest', 'asyncLost', 'memYoung', 'memFirst', 'memBest', 'memLost'].map((k) => v(h, k))).toEqual([
      `3.00${NB}小时`,
      `19.0${NB}分钟`,
      '16.1%',
      `18.3${NB}分钟`,
      '15.0%',
      `6.00${NB}分钟`,
      '8.89%',
      `5.93${NB}分钟`,
      '8.52%',
      `6.00${NB}分钟`,
      '3.89%',
      `5.93${NB}分钟`,
      '3.83%',
    ]);
    expect(h).toContain(`aria-label="10,000${NB}张卡、每张卡平均 30,000${NB}小时出一次故障，整个任务平均 3.00${NB}小时 出一次；保存 1${NB}分钟、从存储重启 10${NB}分钟时，同步保存的最低点在 18.3${NB}分钟，损失 15.0%；异步保存的最低点在 5.93${NB}分钟，损失 8.52%；内存副本的最低点在 5.93${NB}分钟，损失 3.83%"`);
    expect(h).toContain('<div class="ckx" data-n="10000" data-m1="30000" data-delta="1" data-restart="10" data-bound="false">');
    const x = render(4, 0, 3, 1);
    expect(['mtbf', 'syncYoung', 'syncFirst', 'syncBest', 'syncLost', 'asyncYoung', 'asyncFirst', 'asyncBest', 'asyncLost', 'memBest', 'memLost'].map((k) => v(x, k))).toEqual([
      `18.0${NB}分钟`,
      `13.4${NB}分钟`,
      '130%',
      `10.3${NB}分钟`,
      '75.5%',
      `1.90${NB}分钟`,
      '66.1%',
      `5.00${NB}分钟`,
      '51.3%',
      `1.83${NB}分钟`,
      '15.0%',
    ]);
    expect(x).toContain('<div class="ckx" data-n="100000" data-m1="30000" data-delta="5" data-restart="10" data-bound="true">');
    expect(x).toContain('；τ 不能比写一次短，最低点顶在 <b data-v="asyncBest">');
  });

  it('the explorer starts at 10,000 GPUs, 30,000 hours, a 1-minute save and a 10-minute restart, with the four slider labels and the note', () => {
    const html = renderToStaticMarkup(<CkptIntervalExplorer />);
    expect(html).toContain('<figure class="viz-explorable" aria-label="checkpoint 间隔和损失：拖动卡数、单卡的故障间隔、保存时间和重启时间，看三种保存方式的损失和各自的最低点怎样变">');
    expect(html).toContain(
      '<p class="ckx__note">示意：卡数、故障间隔和三种保存方式的时间都是随手取的，不是哪一套系统的实测。每张卡的故障彼此独立、都按指数分布，平均 M₁ 出一次，所以整个任务平均 M = M₁/N 出一次。每算 τ 存一次 checkpoint，存的时候训练停下；出故障时丢掉上次存好以后算的，再花 R 重启，存和重启的时候也可能再出故障。曲线按 1302.3752 v2 §3 给的指数分布下的精确式画（不计等机器修好的时间时，就是它引的 Daly 2006 的式 (20)），纵轴是墙钟时间里没在做有用计算的比例。同步保存每次停 δ；异步保存只停拷到主机内存的 0.1 分钟，后台写 δ，下一次保存要等上一次写完，所以 τ ≥ δ（竖虚线），写的时候出故障、这一份还没写完的损失不计；内存副本也只停 0.1 分钟，从别的节点内存里的副本恢复，重启 1 分钟。三角是 Young 的一阶估计 τ* = √(2 × 停顿 × M) 落在线上的位置，一阶估的损失是 停顿/τ + τ/(2M) + R/M，M 只有几十分钟时会超过 100%；异步保存的 τ* 比写一次还短时不画三角。读数按这个模型算出，取三位有效数字。</p>',
    );
    expect([...html.matchAll(/<span>([^<]*)<\/span>/g)].map((m) => m[1])).toEqual(['卡数 N', '单卡故障间隔 M₁', '保存时间 δ', '重启时间 R']);
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((m) => m[1])).toEqual(['10,000', `30,000${NB}小时`, `1${NB}分钟`, `10${NB}分钟`]);
    expect(html).toContain('<div class="ckx" data-n="10000" data-m1="30000" data-delta="1" data-restart="10" data-bound="false">');
    expect(html).not.toContain('<!--');
  });

  it('CK_PARAMS: the four sliders, with every step’s format', () => {
    expect(CK_PARAMS.some((q) => 'step' in q)).toBe(false);
    expect(CK_PARAMS.map((q) => [q.key, q.label, q.min, q.max, q.initial])).toEqual([
      ['n', '卡数 N', 0, 4, 2],
      ['m1', '单卡故障间隔 M₁', 0, 2, 0],
      ['d', '保存时间 δ', 0, 3, 1],
      ['r', '重启时间 R', 0, 2, 1],
    ]);
    expect(CK_NS.map((_, i) => CK_PARAMS[0].format(i))).toEqual(['1,000', '3,000', '10,000', '30,000', '100,000']);
    expect(CK_M1S.map((_, i) => CK_PARAMS[1].format(i))).toEqual([`30,000${NB}小时`, `50,000${NB}小时`, `100,000${NB}小时`]);
    expect(CK_DELTAS.map((_, i) => CK_PARAMS[2].format(i))).toEqual([`0.5${NB}分钟`, `1${NB}分钟`, `2${NB}分钟`, `5${NB}分钟`]);
    expect(CK_RESTARTS.map((_, i) => CK_PARAMS[3].format(i))).toEqual([`5${NB}分钟`, `10${NB}分钟`, `20${NB}分钟`]);
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/ckpt-interval.test.tsx`
Expected：失败，报找不到 `../../src/components/viz/CkptIntervalExplorer`（文件还不存在）。

- [ ] **Step 3: 模型、读数和几何**

新建 `src/lib/ckpt-interval.ts`：

```ts
/**
 * fault-tolerance 的图（示意）：checkpoint 间隔和损失。N 张卡、每张卡平均 M₁ 出一次故障（彼此独立、按指数分布）时，整个任务平均 M = M₁/N 出一次故障。
 * 每算 τ 存一次 checkpoint，训练停 δ；出故障时丢掉上次保存以后算的，再花 R 重启。曲线按指数分布的故障算
 * （1302.3752 v2 §3 写的 Daly 2006 的式 (20)，保存和重启的时候也可能出故障）：算 τ 的期望墙钟时间是 M e^{R/M}(e^{(τ+δ)/M} − 1)，
 * 损失（墙钟时间里没在做有用计算的比例）是 1 − τ / (M e^{R/M}(e^{(τ+δ)/M} − 1))。
 * 最低点满足 e^{(τ+δ)/M}(1 − τ/M) = 1，和 R 无关（本页推的），用二分法解。Young 的一阶近似是 τ* = √(2δM)，这时一阶估的损失是 √(2δ/M) + R/M。
 * 三种保存方式（常数是示意）：同步保存停 δ、重启 10 分钟；异步保存只停拷到主机内存的 0.1 分钟，后台写存储要 δ，下一次保存要等它写完，所以 τ ≥ δ
 * （写的时候出故障、这一份还没写完的损失不计）；内存副本也只停 0.1 分钟，从别的节点的内存恢复，重启 2 分钟。时间都按分钟。
 */
/** 卡数的五档 */
export const CK_NS: readonly number[] = [1000, 3000, 10000, 30000, 100000];
/** 每张卡的平均无故障时间（小时）的三档 */
export const CK_M1S: readonly number[] = [30000, 50000, 100000];
/** 保存时间 δ（分钟）的四档：同步保存时训练停这么久，异步保存时后台写这么久 */
export const CK_DELTAS: readonly number[] = [0.5, 1, 2, 5];
/** 从存储重启的时间 R（分钟）的三档：同步保存和异步保存都从存储里读 checkpoint */
export const CK_RESTARTS: readonly number[] = [5, 10, 20];
/** 四个滑块的初值（档的序号）：10,000 张卡、每张卡 30,000 小时、保存 1 分钟、重启 10 分钟，M = 3 小时 */
export const CK_INIT = { n: 2, m1: 0, d: 1, r: 1 } as const;
/** 异步保存和内存副本只停拷到主机内存的那一下（分钟） */
export const CK_STALL = 0.1;
/** 内存副本从别的节点的内存里恢复，重启只要 1 分钟 */
export const CK_RESTART_MEM = 1;

export type CkKey = 'sync' | 'async' | 'mem';
export const CK_KEYS: readonly CkKey[] = ['sync', 'async', 'mem'];
export const CK_NAMES: Record<CkKey, string> = { sync: '同步保存', async: '异步保存', mem: '内存副本' };

/** 一种保存方式：训练停多久、重启多久、后台写多久（下一次保存要等它写完） */
export interface CkSave {
  stall: number;
  restart: number;
  write: number;
}
export function ckSave(key: CkKey, delta: number, restart: number): CkSave {
  checkPos('the save time δ', delta);
  checkNonNeg('the restart time R', restart);
  if (key === 'sync') return { stall: delta, restart, write: 0 };
  if (key === 'async') return { stall: CK_STALL, restart, write: delta };
  if (key === 'mem') return { stall: CK_STALL, restart: CK_RESTART_MEM, write: 0 };
  throw new Error(`the way to save is sync, async or mem, got ${key}`);
}

function checkPos(name: string, x: number) {
  if (!(typeof x === 'number' && Number.isFinite(x) && x > 0)) throw new Error(`${name} must be a positive finite number, got ${x}`);
}
function checkNonNeg(name: string, x: number) {
  if (!(typeof x === 'number' && Number.isFinite(x) && x >= 0)) throw new Error(`${name} must be a non-negative finite number, got ${x}`);
}

/** 整个任务的平均无故障时间：N 张卡各自独立、按指数分布出故障时是 M₁/N（单位和 M₁ 一样） */
export function ckJobMtbf(m1: number, n: number): number {
  checkPos('the per-GPU mean time between failures', m1);
  if (!(Number.isSafeInteger(n) && n > 0)) throw new Error(`the GPU count N must be a positive integer, got ${n}`);
  return m1 / n;
}

/** Young 的一阶近似：τ* = √(2δM) */
export function ckYoung(delta: number, mtbf: number): number {
  checkPos('the save time δ', delta);
  checkPos('the mean time between failures M', mtbf);
  return Math.sqrt(2 * delta * mtbf);
}

/** 一阶估的损失：δ/τ + τ/(2M) + R/M（保存的停顿、平均丢半个间隔、重启） */
export function ckFirstOrder(tau: number, delta: number, mtbf: number, restart: number): number {
  checkPos('the interval τ', tau);
  checkPos('the save time δ', delta);
  checkPos('the mean time between failures M', mtbf);
  checkNonNeg('the restart time R', restart);
  return delta / tau + tau / (2 * mtbf) + restart / mtbf;
}

/** 按指数分布的故障算的损失：1 − τ / (M e^{R/M}(e^{(τ+δ)/M} − 1))；异步保存要 τ ≥ 写一次的时间 */
export function ckLost(tau: number, mtbf: number, stall: number, restart: number, write = 0): number {
  checkPos('the interval τ', tau);
  checkPos('the mean time between failures M', mtbf);
  checkPos('the stall', stall);
  checkNonNeg('the restart time R', restart);
  checkNonNeg('the write time', write);
  if (tau < write) throw new Error(`an async save needs the interval τ to be at least the write time, got τ = ${tau}, write = ${write}`);
  const wait = Math.expm1((tau + stall) / mtbf);
  const down = Math.exp(restart / mtbf);
  return 1 - tau / (mtbf * down * wait);
}

/** 损失最低的间隔：解 u + ln(1 − u) = −stall/M（u = τ/M，二分法），再和写一次的时间取大的 */
export function ckBest(mtbf: number, stall: number, write = 0): number {
  checkPos('the mean time between failures M', mtbf);
  checkPos('the stall', stall);
  checkNonNeg('the write time', write);
  const x = stall / mtbf;
  let lo = 0;
  let hi = 1;
  for (let i = 0; i < 200; i++) {
    const mid = (lo + hi) / 2;
    if (mid === lo || mid === hi) break;
    if (mid + Math.log1p(-mid) + x > 0) lo = mid;
    else hi = mid;
  }
  return Math.max(((lo + hi) / 2) * mtbf, write);
}

/** 时间的读数：三位有效数字的分钟；只收 [0.01, 999.5)（再大 toPrecision(3) 就写成 1.00e+3） */
export function ckMin(t: number): string {
  if (!(t >= 0.01 && t < 999.5)) throw new Error(`a time in [0.01, 999.5) minutes, got ${t}`);
  return `${t.toPrecision(3)}\u00a0分钟`;
}
/** 比例的读数：三位有效数字的百分数；百分数只收 [0.001, 999.5)（一阶估的损失可以超过 100%） */
export function ckPct(r: number): string {
  const p = 100 * r;
  if (!(p >= 0.001 && p < 999.5)) throw new Error(`a share whose percentage is in [0.001, 999.5), got ${r}`);
  return `${p.toPrecision(3)}%`;
}
/** 整个任务的平均无故障时间：不到 60 分钟写分钟，再长写小时，都是三位有效数字；只收 [1, 59970) 分钟 */
export function ckMtbf(minutes: number): string {
  if (!(minutes >= 1 && minutes < 59970)) throw new Error(`a mean time between failures in [1, 59970) minutes, got ${minutes}`);
  return minutes < 60 ? `${minutes.toPrecision(3)}\u00a0分钟` : `${(minutes / 60).toPrecision(3)}\u00a0小时`;
}
/** 整数每三位加一个逗号：10000 写成 10,000 */
export function ckInt(n: number): string {
  if (!(Number.isSafeInteger(n) && n >= 0)) throw new Error(`a non-negative safe integer, got ${n}`);
  return String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ',');
}

export interface CkReadouts {
  n: string;
  m1: string;
  d: string;
  r: string;
  mtbf: string;
  syncYoung: string;
  syncFirst: string;
  syncBest: string;
  syncLost: string;
  asyncYoung: string;
  asyncFirst: string;
  asyncBest: string;
  asyncLost: string;
  memYoung: string;
  memFirst: string;
  memBest: string;
  memLost: string;
  /** 异步保存的最低点是不是被写一次的时间顶住了（Young 的 τ* 和曲线自己的最低点都比写一次还短） */
  bound: string;
}
/** 读数：四个滑块的档（序号）给出整个任务的平均无故障时间，和每种保存方式的 Young 的 τ*、一阶估的损失、曲线的最低点和那里的损失 */
export function ckReadouts(ni: number, mi: number, di: number, ri: number): CkReadouts {
  const n = CK_NS[ni];
  const m1 = CK_M1S[mi];
  const delta = CK_DELTAS[di];
  const restart = CK_RESTARTS[ri];
  if (n === undefined) throw new Error(`the GPU slider is an integer in [0, 4], got ${ni}`);
  if (m1 === undefined) throw new Error(`the failure-interval slider is an integer in [0, 2], got ${mi}`);
  if (delta === undefined) throw new Error(`the save-time slider is an integer in [0, 3], got ${di}`);
  if (restart === undefined) throw new Error(`the restart slider is an integer in [0, 2], got ${ri}`);
  const mtbf = ckJobMtbf(60 * m1, n);
  const out: Record<string, string> = { n: ckInt(n), m1: ckInt(m1), d: String(delta), r: String(restart), mtbf: ckMtbf(mtbf) };
  let bound = false;
  for (const k of CK_KEYS) {
    const s = ckSave(k, delta, restart);
    const young = ckYoung(s.stall, mtbf);
    const best = ckBest(mtbf, s.stall, s.write);
    if (k === 'async') bound = best === s.write;
    out[`${k}Young`] = ckMin(young);
    out[`${k}First`] = ckPct(ckFirstOrder(young, s.stall, mtbf, s.restart));
    out[`${k}Best`] = ckMin(best);
    out[`${k}Lost`] = ckPct(ckLost(best, mtbf, s.stall, s.restart, s.write));
  }
  out.bound = String(bound);
  return out as unknown as CkReadouts;
}

export const CKX = {
  W: 400,
  H: 230,
  /** 画图区：横轴 log₁₀(τ/分钟) 从 −1 到 3（0.1 到 1000 分钟），纵轴 log₁₀(损失) 从 −2.5 到 0（约 0.32% 到 100%；所有设置下最低的损失约 0.59%） */
  X0: 44,
  PW: 340,
  Y0: 24,
  PH: 138,
  XMIN: -1,
  XMAX: 3,
  YMIN: -2.5,
  YMAX: 0,
  /** 每十倍 40 个采样点 */
  PER_DECADE: 40,
  /** 热区：每条线上下各 6，碰到相邻的线就剪到两条线的中点，也不出画图区的上沿（最低的损失约 0.59%，线离下沿总在 6 以外） */
  HB: 6,
  /** 最低点的圆半径；Young 的三角尖朝下、尖落在曲线上，半宽和高 */
  DOT_R: 3.5,
  TRI_W: 4,
  TRI_H: 7,
  TITLE_Y: 14,
  TICK_Y: 173,
  NAME_Y: 186,
  LEGEND_Y: 204,
  LEGEND_Y2: 221,
  SWATCH_W: 12,
} as const;

const fix = (x: number) => Number(x.toFixed(2));
/** 横坐标：间隔 τ（分钟，对数） */
export function ckxX(tau: number): number {
  if (!(tau >= 10 ** CKX.XMIN && tau <= 10 ** CKX.XMAX)) throw new Error(`an interval in [0.1, 1000] minutes, got ${tau}`);
  return fix(CKX.X0 + ((Math.log10(tau) - CKX.XMIN) * CKX.PW) / (CKX.XMAX - CKX.XMIN));
}
/** 纵坐标：损失（对数） */
export function ckxY(share: number): number {
  if (!(share >= 10 ** CKX.YMIN && share <= 10 ** CKX.YMAX)) throw new Error(`a share in [10^-2.5, 1], got ${share}`);
  return fix(CKX.Y0 + ((CKX.YMAX - Math.log10(share)) * CKX.PH) / (CKX.YMAX - CKX.YMIN));
}

/** 三条线共用的采样点：τ = 10^(−1 + i/40)，i = 0 到 160，再加上写一次的时间 δ（异步保存的起点），从小到大 */
export function ckxTaus(delta: number): number[] {
  checkPos('the save time δ', delta);
  const n = (CKX.XMAX - CKX.XMIN) * CKX.PER_DECADE;
  const taus = Array.from({ length: n + 1 }, (_, i) => 10 ** (CKX.XMIN + i / CKX.PER_DECADE));
  if (!taus.includes(delta)) taus.push(delta);
  return taus.sort((a, b) => a - b);
}
/** 一条曲线的采样点 [τ, 损失]；异步保存只取 τ ≥ 写一次的时间 */
export function ckxCurve(key: CkKey, mtbf: number, delta: number, restart: number): [number, number][] {
  const s = ckSave(key, delta, restart);
  return ckxTaus(delta)
    .filter((t) => t >= s.write)
    .map((t) => [t, ckLost(t, mtbf, s.stall, s.restart, s.write)]);
}
export function ckxPoints(key: CkKey, mtbf: number, delta: number, restart: number): string {
  return ckxCurve(key, mtbf, delta, restart)
    .map(([t, l]) => `${ckxX(t)},${ckxY(l)}`)
    .join(' ');
}
/**
 * 三条线的热区：每条线在它的每个采样点上下各 HB，和相邻的线靠得更近时剪到两条线的中点，也不出画图区的上沿（下沿用不着剪，线离它总在 HB 以外，单元测试核对）。
 * 三条线不相交（同一个 τ 上同步保存的损失最大，内存副本的最小），又用同一组采样点，所以三块热区互不重叠；几条线挤在一起的地方热区的宽是 0。
 */
export function ckxBands(mtbf: number, delta: number, restart: number): Record<CkKey, string> {
  const r3 = (v: number) => Number(v.toFixed(3));
  const ys = {} as Record<CkKey, Map<number, number>>;
  for (const k of CK_KEYS) ys[k] = new Map(ckxCurve(k, mtbf, delta, restart).map(([t, l]) => [t, ckxY(l)]));
  const out = {} as Record<CkKey, string>;
  for (const k of CK_KEYS) {
    const top: [number, number][] = [];
    const bot: [number, number][] = [];
    for (const [t, y] of ys[k]) {
      const others = CK_KEYS.filter((o) => o !== k)
        .map((o) => ys[o].get(t))
        .filter((v): v is number => v !== undefined);
      const x = ckxX(t);
      top.push([x, r3(Math.max(y - CKX.HB, CKX.Y0, ...others.filter((v) => v <= y).map((v) => (v + y) / 2)))]);
      bot.push([x, r3(Math.min(y + CKX.HB, ...others.filter((v) => v >= y).map((v) => (v + y) / 2)))]);
    }
    out[k] = [...top, ...bot.reverse()].map(([x, y]) => `${x},${y}`).join(' ');
  }
  return out;
}

export interface CkMarks {
  /** 最低点 */
  best: { x: number; y: number };
  /** Young 的 τ* 落在曲线上的位置；异步保存的 τ* 比写一次还短时不在曲线上，不画（null） */
  young: { x: number; y: number } | null;
}
/** 每条线上的两个点：最低点和 Young 的 τ* */
export function ckxMarks(key: CkKey, mtbf: number, delta: number, restart: number): CkMarks {
  const s = ckSave(key, delta, restart);
  const best = ckBest(mtbf, s.stall, s.write);
  const young = ckYoung(s.stall, mtbf);
  const at = (t: number) => ({ x: ckxX(t), y: ckxY(ckLost(t, mtbf, s.stall, s.restart, s.write)) });
  return { best: at(best), young: young < s.write ? null : at(young) };
}
/** Young 的三角：尖朝下落在 (x, y)，底边在上面 TRI_H 处 */
export function ckxTri(x: number, y: number): string {
  return [
    [x - CKX.TRI_W, y - CKX.TRI_H],
    [x + CKX.TRI_W, y - CKX.TRI_H],
    [x, y],
  ]
    .map(([a, b]) => `${fix(a)},${fix(b)}`)
    .join(' ');
}
```

图是示意，卡数、故障间隔和三种保存方式的时间都是随手取的。每张卡的故障彼此独立、都按指数分布，平均 $M_1$ 出一次，整个任务平均 $M = M_1/N$ 出一次。每条线按 1302.3752 v2 §3 给的指数分布下的精确式画：算 τ 的期望墙钟时间是 $Me^{R/M}(e^{(\tau+\text{停顿})/M} - 1)$，存和重启的时候也可能再出故障，不计等机器修好的时间（那篇说这时就是 Daly 2006 的式 (20)）；损失是 1 减去 τ 除以它。最低点满足 $e^{(\tau+\text{停顿})/M}(1 - \tau/M) = 1$，和 $R$ 无关（本页推的），令 $u = \tau/M$ 用 200 步二分法解；异步保存要 τ ≥ δ（下一次保存要等上一次写完），最低点再和 δ 取大的，180 种设定里有 18 种顶在 τ = δ 上，正好是 Young 的 τ* 比写一次还短的那 18 种（单元测试核对）。Young 的一阶估是 $\text{停顿}/\tau + \tau/(2M) + R/M$ 在 $\tau^* = \sqrt{2\times\text{停顿}\times M}$ 上的值，$M$ 只有几十分钟时超过 100%。读数取三位有效数字，180 种设定的读数离四舍五入的中点都在末位的 0.001 以外（最近的是 1,000 张卡、30,000 小时、保存 0.5 分钟、重启 20 分钟时同步保存的损失 4.36494…%，0.0063 个末位）。

- [ ] **Step 4: 组件**

新建 `src/components/viz/CkptIntervalExplorer.tsx`：

```tsx
import { CK_DELTAS, CK_INIT, CK_KEYS, CK_M1S, CK_NAMES, CK_NS, CK_RESTART_MEM, CK_RESTARTS, CK_STALL, CKX, ckInt, ckJobMtbf, ckReadouts, ckxBands, ckxMarks, ckxPoints, ckxTri, ckxX, ckxY, type CkKey } from '../../lib/ckpt-interval';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

/** 横轴标 0.1 到 1000 分钟，网格线画在中间三个 */
const X_TICKS: readonly (readonly [number, string])[] = [
  [0.1, '0.1'],
  [1, '1'],
  [10, '10'],
  [100, '100'],
  [1000, '1000'],
];
/** 纵轴标 1%、10%、100%，网格线画在前两个 */
const Y_TICKS: readonly (readonly [number, string])[] = [
  [0.01, '1%'],
  [0.1, '10%'],
  [1, '100%'],
];
/** 图例：第一行三条线，第二行三种记号；每一对的左端 */
const KEY_X = { sync: 4, async: 74, mem: 144, best: 4, young: 92, wall: 204 } as const;

/**
 * 三种保存方式各一条损失随 checkpoint 间隔变化的线（两边都是对数轴），线上标出最低点（圆）和 Young 的 τ*（尖朝下的三角，尖落在线上）。
 * 联动 key：sync、async、mem 各是一条线（热区是剪开的带子）、线上的两个记号和一行读数；记号另成一组画在三块热区后面，免得被后画的热区盖住。
 * 异步保存要 τ ≥ δ：τ = δ 处的竖虚线不在任何一组里、不接指针，点亮的不是异步保存时和它的图例一起变淡。
 * 图例没有 key：每一对讲它那一组，点亮别的组时变淡；最低点和 Young 的三角的图例讲每一条线，不变淡。
 */
export function CkptPlot({ ni, mi, di, ri }: { ni: number; mi: number; di: number; ri: number }) {
  const rd = ckReadouts(ni, mi, di, ri);
  const n = CK_NS[ni];
  const m1 = CK_M1S[mi];
  const delta = CK_DELTAS[di];
  const restart = CK_RESTARTS[ri];
  const mtbf = ckJobMtbf(60 * m1, n);
  const bands = ckxBands(mtbf, delta, restart);
  const bound = rd.bound === 'true';
  const bottom = CKX.Y0 + CKX.PH;
  const right = CKX.X0 + CKX.PW;
  return (
    <div className="ckx" data-n={n} data-m1={m1} data-delta={delta} data-restart={restart} data-bound={rd.bound}>
      <Board
        width={CKX.W}
        height={CKX.H}
        label={`${rd.n}\u00a0张卡、每张卡平均 ${rd.m1}\u00a0小时出一次故障，整个任务平均 ${rd.mtbf} 出一次；保存 ${rd.d}\u00a0分钟、从存储重启 ${rd.r}\u00a0分钟时，同步保存的最低点在 ${rd.syncBest}，损失 ${rd.syncLost}；异步保存${bound ? '被写一次的时间顶在' : '的最低点在'} ${rd.asyncBest}，损失 ${rd.asyncLost}；内存副本的最低点在 ${rd.memBest}，损失 ${rd.memLost}`}
      >
        <text className="ckx__title" x={4} y={CKX.TITLE_Y}>
          {`整个任务平均 ${rd.mtbf} 出一次故障：丢掉的墙钟时间（对数刻度）`}
        </text>
        <rect className="ckx__frame" x={CKX.X0} y={CKX.Y0} width={CKX.PW} height={CKX.PH} />
        {Y_TICKS.slice(0, -1).map(([v]) => (
          <line key={`g${v}`} className="ckx__grid" x1={CKX.X0} y1={ckxY(v)} x2={right} y2={ckxY(v)} />
        ))}
        {X_TICKS.slice(1, -1).map(([t]) => (
          <line key={`v${t}`} className="ckx__grid" x1={ckxX(t)} y1={CKX.Y0} x2={ckxX(t)} y2={bottom} />
        ))}
        {Y_TICKS.map(([v, s]) => (
          <text key={`y${v}`} className="ckx__tick" x={CKX.X0 - 3} y={ckxY(v) + 3} textAnchor="end">
            {s}
          </text>
        ))}
        {X_TICKS.map(([t, s]) => (
          <text key={`x${t}`} className="ckx__tick" x={ckxX(t)} y={CKX.TICK_Y} textAnchor="middle">
            {s}
          </text>
        ))}
        <text className="ckx__tick" x={CKX.X0 + CKX.PW / 2} y={CKX.NAME_Y} textAnchor="middle">
          checkpoint 间隔 τ（分钟，对数刻度）
        </text>
        <line className="ckx__wall ckx__wall--plot" x1={ckxX(delta)} y1={CKX.Y0} x2={ckxX(delta)} y2={bottom} />
        {CK_KEYS.map((k) => (
          <g key={k} className={`ckx__set ckx__set--${k}`} data-hl={k}>
            <polygon className="ckx__hitband" points={bands[k]} />
            <polyline className={`ckx__curve ckx__curve--${k}`} points={ckxPoints(k, mtbf, delta, restart)} />
          </g>
        ))}
        {CK_KEYS.map((k) => {
          const mk = ckxMarks(k, mtbf, delta, restart);
          return (
            <g key={k} className={`ckx__mk ckx__mk--${k}`} data-hl={k}>
              {mk.young && <polygon className={`ckx__tri ckx__fill--${k}`} points={ckxTri(mk.young.x, mk.young.y)} />}
              <circle className={`ckx__dot ckx__fill--${k}`} cx={mk.best.x} cy={mk.best.y} r={CKX.DOT_R} />
            </g>
          );
        })}
        <g className="ckx__key">
          {CK_KEYS.map((k) => (
            <g key={k} className={`ckx__pair ckx__pair--${k}`}>
              <line className={`ckx__swatch ckx__curve ckx__curve--${k}`} x1={KEY_X[k]} y1={CKX.LEGEND_Y - 3} x2={KEY_X[k] + CKX.SWATCH_W} y2={CKX.LEGEND_Y - 3} />
              <text className="ckx__name" x={KEY_X[k] + 16} y={CKX.LEGEND_Y}>
                {CK_NAMES[k]}
              </text>
            </g>
          ))}
          <g className="ckx__pair ckx__pair--best">
            <circle className="ckx__swatch ckx__dot ckx__fill--plain" cx={KEY_X.best + 6} cy={CKX.LEGEND_Y2 - 3} r={CKX.DOT_R} />
            <text className="ckx__name" x={KEY_X.best + 16} y={CKX.LEGEND_Y2}>
              曲线的最低点
            </text>
          </g>
          <g className="ckx__pair ckx__pair--young">
            <polygon className="ckx__swatch ckx__tri ckx__fill--plain" points={ckxTri(KEY_X.young + 6, CKX.LEGEND_Y2)} />
            <text className="ckx__name" x={KEY_X.young + 16} y={CKX.LEGEND_Y2}>
              Young 的一阶估计
            </text>
          </g>
          <g className="ckx__pair ckx__pair--wall">
            <line className="ckx__swatch ckx__wall" x1={KEY_X.wall + 6} y1={CKX.LEGEND_Y2 - 8} x2={KEY_X.wall + 6} y2={CKX.LEGEND_Y2 + 1} />
            <text className="ckx__name" x={KEY_X.wall + 16} y={CKX.LEGEND_Y2}>
              异步保存要 τ ≥ δ
            </text>
          </g>
        </g>
      </Board>
      <div className="ckx__read">
        <p className="ckx__row-read">
          {`${rd.n}\u00a0张卡、每张卡平均 ${rd.m1}\u00a0小时出一次故障：整个任务平均 `}
          <b data-v="mtbf">{rd.mtbf}</b>
          {' 出一次'}
        </p>
        <p className="ckx__row-read" data-hl="sync">
          {`同步保存（每次停 ${rd.d}\u00a0分钟，从存储重启 ${rd.r}\u00a0分钟）：Young 的 τ* `}
          <b data-v="syncYoung">{rd.syncYoung}</b>
          {'，一阶估的损失 '}
          <b data-v="syncFirst">{rd.syncFirst}</b>
          {'；曲线的最低点 '}
          <b data-v="syncBest">{rd.syncBest}</b>
          {'，损失 '}
          <b data-v="syncLost">{rd.syncLost}</b>
        </p>
        <p className="ckx__row-read" data-hl="async">
          {`异步保存（每次停 ${CK_STALL}\u00a0分钟，后台写 ${rd.d}\u00a0分钟，从存储重启 ${rd.r}\u00a0分钟）：Young 的 τ* `}
          <b data-v="asyncYoung">{rd.asyncYoung}</b>
          {'，一阶估的损失 '}
          <b data-v="asyncFirst">{rd.asyncFirst}</b>
          {bound ? '；τ 不能比写一次短，最低点顶在 ' : '；曲线的最低点 '}
          <b data-v="asyncBest">{rd.asyncBest}</b>
          {'，损失 '}
          <b data-v="asyncLost">{rd.asyncLost}</b>
        </p>
        <p className="ckx__row-read" data-hl="mem">
          {`内存副本（每次停 ${CK_STALL}\u00a0分钟，从别的节点的内存恢复 ${CK_RESTART_MEM}\u00a0分钟）：Young 的 τ* `}
          <b data-v="memYoung">{rd.memYoung}</b>
          {'，一阶估的损失 '}
          <b data-v="memFirst">{rd.memFirst}</b>
          {'；曲线的最低点 '}
          <b data-v="memBest">{rd.memBest}</b>
          {'，损失 '}
          <b data-v="memLost">{rd.memLost}</b>
        </p>
      </div>
    </div>
  );
}

/** 四个滑块：卡数、单卡的平均无故障时间、保存时间、从存储重启的时间，都按档的序号；导出给单元测试核对 */
export const CK_PARAMS = [
  { key: 'n', label: '卡数 N', min: 0, max: CK_NS.length - 1, initial: CK_INIT.n, format: (v: number) => ckInt(CK_NS[v]) },
  { key: 'm1', label: '单卡故障间隔 M₁', min: 0, max: CK_M1S.length - 1, initial: CK_INIT.m1, format: (v: number) => `${ckInt(CK_M1S[v])}\u00a0小时` },
  { key: 'd', label: '保存时间 δ', min: 0, max: CK_DELTAS.length - 1, initial: CK_INIT.d, format: (v: number) => `${CK_DELTAS[v]}\u00a0分钟` },
  { key: 'r', label: '重启时间 R', min: 0, max: CK_RESTARTS.length - 1, initial: CK_INIT.r, format: (v: number) => `${CK_RESTARTS[v]}\u00a0分钟` },
];

export default function CkptIntervalExplorer() {
  return (
    <Explorable label="checkpoint 间隔和损失：拖动卡数、单卡的故障间隔、保存时间和重启时间，看三种保存方式的损失和各自的最低点怎样变" params={CK_PARAMS}>
      {({ n, m1, d, r }) => (
        <>
          <CkptPlot ni={n} mi={m1} di={d} ri={r} />
          <p className="ckx__note">
            示意：卡数、故障间隔和三种保存方式的时间都是随手取的，不是哪一套系统的实测。每张卡的故障彼此独立、都按指数分布，平均 M₁ 出一次，所以整个任务平均 M = M₁/N 出一次。每算 τ 存一次 checkpoint，存的时候训练停下；出故障时丢掉上次存好以后算的，再花 R 重启，存和重启的时候也可能再出故障。曲线按 1302.3752 v2 §3 给的指数分布下的精确式画（不计等机器修好的时间时，就是它引的 Daly 2006 的式 (20)），纵轴是墙钟时间里没在做有用计算的比例。同步保存每次停 δ；异步保存只停拷到主机内存的 0.1 分钟，后台写 δ，下一次保存要等上一次写完，所以 τ ≥ δ（竖虚线），写的时候出故障、这一份还没写完的损失不计；内存副本也只停 0.1 分钟，从别的节点内存里的副本恢复，重启 1 分钟。三角是 Young 的一阶估计 τ* = √(2 × 停顿 × M) 落在线上的位置，一阶估的损失是 停顿/τ + τ/(2M) + R/M，M 只有几十分钟时会超过 100%；异步保存的 τ* 比写一次还短时不画三角。读数按这个模型算出，取三位有效数字。
          </p>
        </>
      )}
    </Explorable>
  );
}
```

两边都是对数轴：横轴 τ 从 0.1 到 1000 分钟，纵轴损失从 $10^{-2.5}$（约 0.32%）到 100%（所有设定下最低的损失约 0.59%，线离下沿总在 6 以外）。三条线用同一组采样点（每十倍 40 个，再加上 δ），不相交（同一个 τ 上同步保存的损失最大、内存副本的最小），线自己不接指针；每条线的热区是一条透明的带子，上下各 6，和相邻的线靠得更近时剪到两条线的中点，也不出画图区的上沿，所以三块热区互不重叠，看得见的线总在自己的带子里。最低点画圆（半径 3.5），Young 的 τ* 画尖朝下、尖落在线上的三角（半宽 4、高 7），都是那条线的颜色、描一圈底色，只按填充接指针，画在三块热区后面，免得被后画的热区盖住。τ = δ 的竖虚线不在任何一组里。

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/ckpt-interval.test.tsx`
Expected：`Tests  18 passed (18)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- CkptIntervalExplorer（fault-tolerance 的 Explorable；数据和几何在 src/lib/ckpt-interval.ts） ---------- */
/* 同步保存主色、异步保存绿色虚线、内存副本正文色（主色和 --viz-latent 在浅色主题里只差 15.9 ΔE76，三种颜色两两至少差 65.0）；三条线的热区是剪开的透明带子（ckxBands），三条线不相交、采样点相同，所以热区互不重叠；线、刻度和竖虚线自己不接指针 */
/* 线上的记号（最低点的圆、Young 的三角）是它那条线的颜色，描一圈底色，接指针的就是它们自己的填充；点亮时线描 2.5px、记号描 1.5px 的 --link-hl（不用 --warn 填色） */
/* 图例没有 key：三条线的每一对讲它那一组，点亮别的组时变淡；τ = δ 的竖虚线和它的图例跟着异步保存，点亮的不是异步保存时变淡；最低点和三角的图例是灰的，讲每一条线，不变淡 */
.viz-svg .ckx__name, .viz-svg .ckx__title { font-family: var(--font-sans); font-size: 10px; fill: var(--text); }
.viz-svg .ckx__tick { font-family: var(--font-sans); font-size: 9px; fill: var(--text-2); }
.viz-svg .ckx__name, .viz-svg .ckx__title, .viz-svg .ckx__tick { pointer-events: none; }
.ckx__frame { fill: none; stroke: var(--border); stroke-width: 1; }
.ckx__grid { stroke: var(--border); stroke-width: 1; }
.ckx__wall { stroke: var(--ok); stroke-width: 1; stroke-dasharray: 2 2; }
.ckx__curve { fill: none; stroke-width: 1.5; stroke-linejoin: round; }
.ckx__curve--sync { stroke: var(--accent); }
.ckx__curve--async { stroke: var(--ok); stroke-dasharray: 4 3; }
.ckx__curve--mem { stroke: var(--text); }
.ckx__dot, .ckx__tri { stroke: var(--surface); stroke-width: 0.75; }
.ckx__fill--sync { fill: var(--accent); }
.ckx__fill--async { fill: var(--ok); }
.ckx__fill--mem { fill: var(--text); }
.ckx__fill--plain { fill: var(--text-2); }
.viz-svg .ckx__frame, .viz-svg .ckx__grid, .viz-svg .ckx__wall, .viz-svg .ckx__curve, .viz-svg .ckx__swatch { pointer-events: none; }
.viz-svg .ckx__mk .ckx__dot, .viz-svg .ckx__mk .ckx__tri { pointer-events: fill; }
.viz-svg .ckx__hitband, .viz-svg [data-hl-on] .ckx__hitband { fill: transparent; stroke: none; stroke-width: 0; pointer-events: all; }
.viz-svg [data-hl-on] .ckx__curve { stroke: var(--link-hl); stroke-width: 2.5px; }
.viz-svg [data-hl-on] .ckx__dot, .viz-svg [data-hl-on] .ckx__tri { stroke: var(--link-hl); stroke-width: 1.5px; }
.ckx__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.ckx__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.ckx__read b { color: var(--accent); white-space: nowrap; }
.ckx__row-read[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
html[data-hl-active]:not(:has(.ckx__set--sync[data-hl-on])) .viz-svg .ckx__pair--sync { opacity: 0.25; }
html[data-hl-active]:not(:has(.ckx__set--async[data-hl-on])) .viz-svg .ckx__pair--async { opacity: 0.25; }
html[data-hl-active]:not(:has(.ckx__set--mem[data-hl-on])) .viz-svg .ckx__pair--mem { opacity: 0.25; }
html[data-hl-active]:not(:has(.ckx__set--async[data-hl-on])) .viz-svg :is(.ckx__wall--plot, .ckx__pair--wall) { opacity: 0.25; }
.ckx__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
/* 「单卡故障间隔」的取值写成「100,000 小时」，约 93px 宽（0.85rem 的字约 6.8em），比默认的 4.5em 宽；6.5em 时「小时」折到第二行 */
.viz-explorable:has(.ckx) .viz-slider { grid-template-columns: auto minmax(100px, 1fr) 7em; }
@media (max-width: 600px) {
  .viz-explorable:has(.ckx) .viz-slider { grid-template-columns: minmax(0, 1fr) auto; }
}
```

颜色：同步保存 `--accent`、异步保存 `--ok` 的虚线（4 3）、内存副本 `--text`；τ = δ 的竖虚线也是 `--ok`，虚线是 2 2。不用 `--viz-latent`：它和 `--accent` 在浅色主题里只差 15.9 ΔE76（深色 22.4）。三种颜色两两的 ΔE76：`--accent` 和 `--ok` 132.6（浅色）、130.1（深色），`--accent` 和 `--text` 83.2、69.6，`--ok` 和 `--text` 65.0、75.3，都在 20 以上；最低点和三角的图例是 `--text-2`。都不用 `--warn` 填色。点亮的线描 2.5px 的 `--link-hl`，点亮的圆和三角描 1.5px，这两条规则带 `.viz-svg [data-hl-on]` 前缀；热区的两半规则（`.viz-svg .ckx__hitband, .viz-svg [data-hl-on] .ckx__hitband`）都是透明、`stroke: none`、`stroke-width: 0`、`pointer-events: all`。图例的三对点亮别的组时变淡，竖虚线和它的图例跟着异步保存。滑块的取值一栏 7em：「100,000 小时」约 93px 宽，默认的 4.5em 和 6.5em（88px）都会把「小时」折到第二行（规划时量的）；600px 以下取值和名字在一行，退回全局的两栏。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/ckpt-interval.test.tsx`，看到失败后恢复（先 `cp <文件> .superpowers/sdd/15c-logs/task-5/<文件名>.bak`，看完 `cp` 回来，再 `cmp` 确认一样）。第 1 到 65 条改 `src/lib/ckpt-interval.ts`，第 66 到 91 条改 `src/components/viz/CkptIntervalExplorer.tsx`：

`src/lib/ckpt-interval.ts`：

1. `export const CK_NS: readonly number[] = [1000, 3000, 10000, 30000, 100000];` 改成 `export const CK_NS: readonly number[] = [1000, 3000, 10000, 30000, 300000];`（最多的一档换成 30 万张卡）：`8 failed`
2. `export const CK_M1S: readonly number[] = [30000, 50000, 100000];` 改成 `export const CK_M1S: readonly number[] = [30000, 60000, 100000];`（单卡故障间隔的中间一档换了）：`5 failed`
3. `export const CK_DELTAS: readonly number[] = [0.5, 1, 2, 5];` 改成 `export const CK_DELTAS: readonly number[] = [0.5, 1, 2, 4];`（保存时间的最后一档换了）：`5 failed`
4. `export const CK_RESTARTS: readonly number[] = [5, 10, 20];` 改成 `export const CK_RESTARTS: readonly number[] = [5, 10, 30];`（重启时间的最后一档换了）：`5 failed`
5. `export const CK_INIT = { n: 2, m1: 0, d: 1, r: 1 } as const;` 改成 `export const CK_INIT = { n: 3, m1: 0, d: 1, r: 1 } as const;`（卡数的初值换成 30,000）：`3 failed`
6. `export const CK_STALL = 0.1;` 改成 `export const CK_STALL = 0.2;`（异步保存和内存副本停的时间换了）：`7 failed`
7. `export const CK_RESTART_MEM = 1;` 改成 `export const CK_RESTART_MEM = 2;`（内存副本的重启时间换了）：`6 failed`
8. `{ sync: '同步保存', async: '异步保存', mem: '内存副本' }` 改成 `{ sync: '异步保存', async: '同步保存', mem: '内存副本' }`（两条线的名字对调）：`2 failed`
9. `  if (key === 'sync') return { stall: delta, restart, write: 0 };` 改成 `  if (key === 'sync') return { stall: delta, restart, write: delta };`（同步保存也要等写完）：`2 failed`
10. `  if (key === 'async') return { stall: CK_STALL, restart, write: delta };` 改成 `  if (key === 'async') return { stall: CK_STALL, restart, write: 0 };`（异步保存当成不要代价，不等上一次写完）：`6 failed`
11. `  if (key === 'async') return { stall: CK_STALL, restart, write: delta };` 改成 `  if (key === 'async') return { stall: delta, restart, write: delta };`（异步保存也停 δ）：`6 failed`
12. `  if (key === 'mem') return { stall: CK_STALL, restart: CK_RESTART_MEM, write: 0 };` 改成 `  if (key === 'mem') return { stall: CK_STALL, restart, write: 0 };`（内存副本也从存储重启）：`5 failed`
13. `  if (key === 'mem') return { stall: CK_STALL, restart: CK_RESTART_MEM, write: 0 };` 改成 `  return { stall: CK_STALL, restart: CK_RESTART_MEM, write: 0 };`（不认识的保存方式也收）：`1 failed`
14. `Number.isFinite(x) && x > 0)) throw` 改成 `Number.isFinite(x) && x >= 0)) throw`（正数的守卫收下 0）：`5 failed`
15. `Number.isFinite(x) && x > 0)) throw` 改成 `!Number.isNaN(x) && x > 0)) throw`（正数的守卫收下 Infinity）：`4 failed`
16. `Number.isFinite(x) && x >= 0)) throw` 改成 `Number.isFinite(x) && x > 0)) throw`（非负数的守卫拒绝 0（接受的一侧））：`13 failed`
17. `  if (!(Number.isSafeInteger(n) && n > 0)) throw` 改成 `  if (!(Number.isInteger(n) && n > 0)) throw`（卡数收下 2^53）：`1 failed`
18. `  if (!(Number.isSafeInteger(n) && n > 0)) throw` 改成 `  if (!(Number.isSafeInteger(n) && n > 1)) throw`（卡数拒绝 1（接受的一侧））：`1 failed`
19. `  return m1 / n;` 改成 `  return m1;`（n 张卡的平均无故障时间没除以 n）：`7 failed`
20. `  return m1 / n;` 改成 `  return m1 * n;`（n 张卡的平均无故障时间乘上了 n）：`7 failed`
21. `  return Math.sqrt(2 * delta * mtbf);` 改成 `  return Math.sqrt(delta * mtbf);`（τ* = √(2δM) 丢了 2）：`6 failed`
22. `  return Math.sqrt(2 * delta * mtbf);` 改成 `  return Math.sqrt(2 * delta / mtbf);`（τ* 写成 √(2δ/M)）：`10 failed`
23. `  return delta / tau + tau / (2 * mtbf) + restart / mtbf;` 改成 `  return delta / tau + tau / (2 * mtbf);`（一阶估的损失丢了重启项 R/M）：`4 failed`
24. `  return delta / tau + tau / (2 * mtbf) + restart / mtbf;` 改成 `  return mtbf / tau + tau / (2 * delta) + restart / mtbf;`（一阶估里 δ 和 M 对调）：`8 failed`
25. `  return delta / tau + tau / (2 * mtbf) + restart / mtbf;` 改成 `  return delta / tau + tau / mtbf + restart / mtbf;`（平均丢掉整个间隔而不是一半）：`3 failed`
26. `  if (tau < write) throw` 改成 `  if (tau <= write && write > 0) throw`（τ 正好等于写一次的时间也拒绝（接受的一侧））：`10 failed`
27. `  if (tau < write) throw` 改成 `  if (tau < 0) throw`（异步保存不查 τ ≥ 写一次的时间）：`1 failed`
28. `  const wait = Math.expm1((tau + stall) / mtbf);` 改成 `  const wait = Math.expm1(tau / mtbf);`（损失里丢了保存的停顿）：`9 failed`
29. `  const down = Math.exp(restart / mtbf);` 改成 `  const down = 1;`（损失里丢了重启）：`7 failed`
30. `  return 1 - tau / (mtbf * down * wait);` 改成 `  return tau / (mtbf * down * wait);`（返回的是有用的比例而不是损失）：`10 failed`
31. `    if (mid + Math.log1p(-mid) + x > 0) lo = mid;` 改成 `    if (mid + Math.log1p(-mid) + x < 0) lo = mid;`（二分的方向反了）：`9 failed`
32. `    if (mid + Math.log1p(-mid) + x > 0) lo = mid;` 改成 `    if (mid + Math.log1p(-mid) - x > 0) lo = mid;`（最低点的等式里 δ/M 的符号反了）：`10 failed`
33. `  for (let i = 0; i < 200; i++) {` 改成 `  for (let i = 0; i < 30; i++) {`（二分只做 30 次）：`1 failed`
34. `  return Math.max(((lo + hi) / 2) * mtbf, write);` 改成 `  return ((lo + hi) / 2) * mtbf;`（最低点不顶到写一次的时间）：`8 failed`
35. `  if (!(t >= 0.01 && t < 999.5)) throw` 改成 `  if (!(t > 0.01 && t < 999.5)) throw`（时间的读数拒绝 0.01（接受的一侧））：`1 failed`
36. `  if (!(t >= 0.01 && t < 999.5)) throw` 改成 `  if (!(t >= 0.01 && t <= 999.5)) throw`（时间的读数收下 999.5）：`1 failed`
37. `  return `${t.toPrecision(3)}\u00a0分钟`;` 改成 `  return `${t.toPrecision(3)} 分钟`;`（时间读数里的 \u00a0 换成空格）：`3 failed`
38. `  if (!(p >= 0.001 && p < 999.5)) throw` 改成 `  if (!(p > 0.001 && p < 999.5)) throw`（比例拒绝 0.001%（接受的一侧））：`1 failed`
39. `  return `${p.toPrecision(3)}%`;` 改成 `  return `${p.toFixed(1)}%`;`（比例取一位小数而不是三位有效数字）：`3 failed`
40. `  if (!(minutes >= 1 && minutes < 59970)) throw` 改成 `  if (!(minutes > 1 && minutes < 59970)) throw`（M 的读数拒绝 1 分钟（接受的一侧））：`1 failed`
41. `  if (!(minutes >= 1 && minutes < 59970)) throw` 改成 `  if (!(minutes >= 1 && minutes <= 59970)) throw`（M 的读数收下 59970 分钟）：`1 failed`
42. `  return minutes < 60 ? `` 改成 `  return minutes <= 60 ? ``（正好 60 分钟写成分钟）：`4 failed`
43. `String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ',')` 改成 `String(n).replace(/\B(?=(\d{4})+(?!\d))/g, ',')`（每四位一个逗号）：`5 failed`
44. `  if (!(Number.isSafeInteger(n) && n >= 0)) throw new Error(`a non-negative` 改成 `  if (!(Number.isSafeInteger(n) && n > 0)) throw new Error(`a non-negative`（整数的读数拒绝 0（接受的一侧））：`1 failed`
45. `  if (n === undefined) throw` 改成 `  if (n === undefined && ni !== 5) throw`（卡数的滑块收下 5）：`1 failed`
46. `  if (restart === undefined) throw` 改成 `  if (restart === undefined && ri !== 3) throw`（重启的滑块收下 3）：`1 failed`
47. `    if (k === 'async') bound = best === s.write;` 改成 `    if (k === 'async') bound = false;`（异步保存是否顶住的标记总是 false）：`3 failed`
48. `    out[`${k}First`] = ckPct(ckFirstOrder(young, s.stall, mtbf, s.restart));` 改成 `    out[`${k}First`] = ckPct(ckFirstOrder(best, s.stall, mtbf, s.restart));`（一阶估的损失按曲线的最低点算）：`2 failed`
49. `    out[`${k}Lost`] = ckPct(ckLost(best, mtbf, s.stall, s.restart, s.write));` 改成 `    out[`${k}Lost`] = ckPct(ckLost(young < s.write ? s.write : young, mtbf, s.stall, s.restart, s.write));`（最低点的损失按 Young 的 τ* 算）：`2 failed`
50. `  const mtbf = ckJobMtbf(60 * m1, n);\n  const out` 改成 `  const mtbf = ckJobMtbf(m1, n);\n  const out`（单卡的故障间隔没从小时换成分钟）：`6 failed`
51. `  HB: 6,` 改成 `  HB: 8,`（热区上下各 8）：`2 failed`
52. `  DOT_R: 3.5,` 改成 `  DOT_R: 4,`（最低点的圆大了）：`3 failed`
53. `  TRI_H: 7,` 改成 `  TRI_H: 6,`（三角矮了）：`3 failed`
54. `  return fix(CKX.X0 + ((Math.log10(tau) - CKX.XMIN) * CKX.PW) / (CKX.XMAX - CKX.XMIN));` 改成 `  return fix(CKX.X0 + (Math.log10(tau) * CKX.PW) / (CKX.XMAX - CKX.XMIN));`（横轴的起点不对）：`5 failed`
55. `  return fix(CKX.Y0 + ((CKX.YMAX - Math.log10(share)) * CKX.PH) / (CKX.YMAX - CKX.YMIN));` 改成 `  return fix(CKX.Y0 + ((CKX.YMAX - Math.log10(share)) * CKX.PH) / 3);`（纵轴还按 3 个十倍画）：`5 failed`
56. `  if (!taus.includes(delta)) taus.push(delta);` 改成 ``（采样点里没有 δ）：`2 failed`
57. `  return taus.sort((a, b) => a - b);` 改成 `  return taus;`（采样点没排序（δ 排在最后））：`2 failed`
58. `    .filter((t) => t >= s.write)` 改成 `    .filter((t) => t > s.write)`（异步保存的线不从 τ = δ 起）：`1 failed`
59. `      top.push([x, r3(Math.max(y - CKX.HB, CKX.Y0, ...others.filter((v) => v <= y).map((v) => (v + y) / 2)))]);` 改成 `      top.push([x, r3(Math.max(y - CKX.HB, ...others.filter((v) => v <= y).map((v) => (v + y) / 2)))]);`（热区出画图区的上沿）：`1 failed`
60. `      top.push([x, r3(Math.max(y - CKX.HB, CKX.Y0, ...others.filter((v) => v <= y).map((v) => (v + y) / 2)))]);` 改成 `      top.push([x, r3(Math.max(y - CKX.HB, CKX.Y0))]);`（热区的上沿不剪到相邻线的中点）：`1 failed`
61. `      bot.push([x, r3(Math.min(y + CKX.HB, ...others.filter((v) => v >= y).map((v) => (v + y) / 2)))]);` 改成 `      bot.push([x, r3(Math.min(y + CKX.HB, ...others.filter((v) => v > y).map((v) => (v + y) / 2)))]);`（挤在一起的线下沿不剪）：`1 failed`
62. `      bot.push([x, r3(Math.min(y + CKX.HB, ...others.filter((v) => v >= y).map((v) => (v + y) / 2)))]);` 改成 `      bot.push([x, r3(Math.min(y + CKX.HB, ...others.filter((v) => v >= y).map((v) => (v + 2 * y) / 3)))]);`（下沿剪到三分之一处）：`1 failed`
63. `  return { best: at(best), young: young < s.write ? null : at(young) };` 改成 `  return { best: at(best), young: at(Math.max(young, s.write)) };`（异步保存的 τ* 比写一次还短时也画三角）：`2 failed`
64. `  return { best: at(best), young: young < s.write ? null : at(young) };` 改成 `  return { best: at(young < s.write ? s.write : young), young: young < s.write ? null : at(young) };`（圆画在 Young 的 τ* 上）：`2 failed`
65. `    [x, y],\n  ]` 改成 `    [x, y + CKX.TRI_H],\n  ]`（三角的尖不在线上）：`3 failed`
`src/components/viz/CkptIntervalExplorer.tsx`：

66. `data-delta={delta} data-restart` 改成 `data-delta={CK_DELTAS[1]} data-restart`（data-delta 留在初值）：`2 failed`
67. `data-bound={rd.bound}>` 改成 `data-bound="false">`（data-bound 总是 false）：`2 failed`
68. `同步保存的最低点在 ${rd.syncBest}` 改成 `同步保存的最低点在 ${rd.syncYoung}`（读屏说明里同步保存的最低点写成 Young 的 τ*）：`2 failed`
69. `异步保存${bound ? '被写一次的时间顶在' : '的最低点在'}` 改成 `异步保存的最低点在`（读屏说明在顶住时不改说法）：`1 failed`
70. `label={`${rd.n}\u00a0张卡、` 改成 `label={`${rd.n} 张卡、`（读屏说明里的 \u00a0 换成空格）：`2 failed`
71. ``整个任务平均 ${rd.mtbf} 出一次故障：丢掉的墙钟时间（对数刻度）`` 改成 ``整个任务平均 ${ckReadouts(2, 0, 1, 1).mtbf} 出一次故障：丢掉的墙钟时间（对数刻度）``（标题的 M 留在初值）：`1 failed`
72. `x1={ckxX(delta)} y1={CKX.Y0} x2={ckxX(delta)}` 改成 `x1={ckxX(1)} y1={CKX.Y0} x2={ckxX(1)}`（竖虚线留在 δ = 1）：`1 failed`
73. `<polygon className="ckx__hitband" points={bands[k]} />` 改成 `<polygon className="ckx__hitband" points={bands.sync} />`（三块热区都是同步保存的）：`1 failed`
74. `<polyline className={`ckx__curve ckx__curve--${k}`} points={ckxPoints(k, mtbf, delta, restart)} />` 改成 `<polyline className={`ckx__curve ckx__curve--${k === 'mem' ? 'async' : k}`} points={ckxPoints(k, mtbf, delta, restart)} />`（内存副本的线用异步保存的颜色）：`1 failed`
75. `{mk.young && <polygon` 改成 `{mk.young && k !== 'sync' && <polygon`（同步保存的三角没画）：`1 failed`
76. `<circle className={`ckx__dot ckx__fill--${k}`}` 改成 `<circle className={`ckx__dot ckx__fill--plain`}`（线上的圆是灰的）：`1 failed`
77. `<g key={k} className={`ckx__pair ckx__pair--${k}`}>` 改成 `<g key={k} className={`ckx__pair ckx__pair--${k === 'sync' ? 'mem' : k === 'mem' ? 'sync' : k}`}>`（图例的两对对调）：`1 failed`
78. `              Young 的一阶估计` 改成 `              Young 的估计`（图例的名字改了）：`1 failed`
79. `              异步保存要 τ ≥ δ` 改成 `              异步保存要 τ ≤ δ`（竖虚线的图例改了）：`1 failed`
80. `<p className="ckx__row-read" data-hl="async">` 改成 `<p className="ckx__row-read" data-hl="mem">`（异步保存那一行读数的 key 写成 mem）：`2 failed`
81. `<b data-v="syncLost">{rd.syncLost}</b>` 改成 `<b data-v="syncLost">{rd.asyncLost}</b>`（同步保存那一行写了异步保存的损失）：`1 failed`
82. `{bound ? '；τ 不能比写一次短，最低点顶在 ' : '；曲线的最低点 '}` 改成 `{'；曲线的最低点 '}`（顶住时读数的说法不变）：`1 failed`
83. ``异步保存（每次停 ${CK_STALL}\u00a0分钟` 改成 ``异步保存（每次停 ${rd.d}\u00a0分钟`（异步保存那一行写成停 δ）：`1 failed`
84. `从别的节点的内存恢复 ${CK_RESTART_MEM}\u00a0分钟` 改成 `从别的节点的内存恢复 ${rd.r}\u00a0分钟`（内存副本那一行写成从存储重启的时间）：`1 failed`
85. `{ key: 'd', label: '保存时间 δ',` 改成 `{ key: 'd', label: '保存时长 δ',`（滑块的名字改了）：`2 failed`
86. `initial: CK_INIT.d,` 改成 `initial: 0,`（保存时间的滑块从第一档起）：`2 failed`
87. `format: (v: number) => `${ckInt(CK_M1S[v])}\u00a0小时` }` 改成 `format: (v: number) => `${ckInt(CK_M1S[v])} 小时` }`（滑块的值里的 \u00a0 换成空格）：`2 failed`
88. `  [1000, '1000'],` 改成 `  [1000, '1e3'],`（横轴最后一个刻度写成 1e3）：`1 failed`
89. `x={CKX.X0 - 3} y={ckxY(v) + 3} textAnchor="end"` 改成 `x={CKX.X0 - 3} y={ckxY(v)} textAnchor="end"`（纵轴刻度没下移 3）：`1 failed`
90. `r={CKX.DOT_R} />\n            </g>` 改成 `r={4} />\n            </g>`（线上的圆比图例的大）：`1 failed`
91. `后台写 δ，下一次保存要等上一次写完` 改成 `后台写 δ`（图注不说要等写完）：`1 failed`

lib 的几条是设定的每一档和初值、三种保存方式各自停多久、重启多久、要不要等写完，守卫的两侧（接受的一侧也钉了），任务的 MTBF 没除以 $N$ 或乘了 $N$，Young 的式子丢了 2 或写成 $\sqrt{2\delta/M}$，一阶估丢了 $R/M$、$\delta$ 和 $M$ 对调、丢整个间隔，异步保存不查 τ ≥ δ 或 τ = δ 也拒绝，精确式丢了停顿或重启、返回有效的比例，二分的方向和符号、只做 30 次、不顶到写一次的时间，每个读数的格式，几何、采样点、热区的剪法和记号的位置。组件的几条是 `data-*`、读屏说明（含顶住时的说法和不换行的空格）、标题、竖虚线、热区挂错 key、颜色、图例、读数行的 key 和文字、滑块的名字、初值和取值、刻度和图注。接指针、点亮和变淡的 CSS 规则由 Task 6 的 E2E 核对。

- [ ] **Step 8: README**

`README.md`，组件清单里 `AbsPosExplorer` 那一条的前面，加本任务的图：

原文：

```yaml
  - `AbsPosExplorer`（absolute-position 的 Explorable，
```

改成：

```yaml
  - `CkptIntervalExplorer`（fault-tolerance 的 Explorable，`client:visible`）：示意，三种保存 checkpoint 的方式下，墙钟时间里没在做有用计算的比例（损失）随 checkpoint 间隔 τ 的变化（两边都是对数轴，τ 从 0.1 到 1000 分钟，损失从约 0.32% 到 100%）。故障在 N 张卡上彼此独立、都按指数分布，每张卡平均 M₁ 出一次，整个任务平均 M = M₁/N 出一次；每算 τ 存一次、存的时候训练停下，出故障时丢掉上次存好以后算的、再花 R 重启，存和重启的时候也可能再出故障。曲线按 1302.3752 v2 §3 给的指数分布下的精确式画：算 τ 的期望墙钟时间是 M e^{R/M}(e^{(τ+停顿)/M} − 1)，损失是 1 − τ/(M e^{R/M}(e^{(τ+停顿)/M} − 1))（不计等机器修好的时间时，就是它引的 Daly 2006 的式 (20)）；最低点满足 e^{(τ+停顿)/M}(1 − τ/M) = 1、和 R 无关（本页推的），用二分法解。同步保存每次停 δ、从存储重启 R；异步保存只停拷到主机内存的 0.1 分钟、后台写 δ，下一次保存要等上一次写完，所以 τ ≥ δ（画一条竖虚线；写的时候出故障、这一份还没写完的损失不计）；内存副本也只停 0.1 分钟，从别的节点内存里的副本恢复，重启 1 分钟。每条线上一个圆是它的最低点，一个尖朝下、尖落在线上的三角是 Young 的一阶估计 τ* = √(2 × 停顿 × M)；异步保存的 τ* 比写一次还短时不画三角，最低点顶在 τ = δ（18 种设定）。四个滑块是「卡数 N」（1,000、3,000、10,000、30,000、100,000，初值 10,000）、「单卡故障间隔 M₁」（30,000、50,000、100,000 小时，初值 30,000）、「保存时间 δ」（0.5、1、2、5 分钟，初值 1）和「重启时间 R」（5、10、20 分钟，初值 10）；常数都是随手取的，不是哪一套系统的实测。四行读数：整个任务的 M，每种方式的 Young 的 τ*、一阶估的损失 停顿/τ + τ/(2M) + R/M（M 只有几十分钟时会超过 100%）、曲线的最低点和那里的损失（三位有效数字）。单元测试把 5 × 3 × 4 × 3 = 180 种设定的读数、读屏说明、外框的 `data-`、标题、读数行、图例、线和记号逐个钉住，读数离四舍五入的中点都在末位的 0.001 以外（最近的约 0.0063）；在 13 种 M 和 5 种停顿上核对最低点满足上面的等式（差不到 10⁻¹⁴），每十倍 2000 个点暴力搜出来的最低点离它不到一格，δ = 1 分钟、M = 180 分钟时 Young 的 τ* 18.97 分钟、一阶估 10.54%（R = 5 时 13.32%），精确的最低点 18.31 分钟、损失 10.17%。默认（10,000 张卡、30,000 小时、δ = 1、R = 10）M = 3.00 小时，同步保存的最低点 18.3 分钟、损失 15.0%，异步保存 5.93 分钟、8.52%，内存副本 5.93 分钟、3.83%。数据和几何在 `src/lib/ckpt-interval.ts`（`ckJobMtbf`、`ckYoung`、`ckFirstOrder`、`ckLost`、`ckBest`、`ckSave`、`ckMin`、`ckPct`、`ckMtbf`、`ckInt`、`ckReadouts`、`ckxTaus`、`ckxCurve`、`ckxBands`、`ckxMarks`、`ckxTri`，守卫两侧都有测试），滑块的参数导出成 `CK_PARAMS` 给单元测试核对。联动 key：`sync`、`async`、`mem`（各是一条线、线上的圆和三角、一行读数；第一行读数没有 key；图例里三条线的名字在点亮别的 key 时变淡，τ = δ 的竖虚线和它的图例跟着 `async`）。三条线不相交、用同一组采样点（每十倍 40 个，再加上 δ），热区是每条线上下各 6 的带子，靠近别的线时剪到两条线的中点、不出画图区（`ckxBands`），三块热区互不重叠（描边宽是 0，`pointer-events: all` 时描边那一圈也接指针）；圆和三角画在三块热区后面，只接它的填充（`pointer-events: fill`）。
  - `AbsPosExplorer`（absolute-position 的 Explorable，
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  157 passed (157)`、`Tests  1625 passed (1625)`（多了 `ckpt-interval.test.tsx` 的 18 个）；pytest `1578 passed`（和开始前一样）；`145 page(s) built`（和开始前一样）。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（没有这个 venv 就跳过）
Expected：`1578 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1988 passed`、`12 skipped`（和开始前一样，本任务没有页面）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -c "ckx__" src/styles/viz.css`
Expected：`29`（新加的一节里写了 `ckx__` 的行；开始前是 0）。

- [ ] **Step 10: 图的源文件里的措辞和缩写**

Run: `command grep -n "缩小\|少了*[ 0-9.]*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少\|乘以\|单作者\|省了*[ 0-9.]*倍\|慢了*[ 0-9.]*倍" src/lib/ckpt-interval.ts src/components/viz/CkptIntervalExplorer.tsx tests/unit/ckpt-interval.test.tsx`
Expected：没有输出。

Run: `python3 -I .superpowers/sdd/15c-logs/scripts/figabbr.py src/components/viz/CkptIntervalExplorer.tsx src/lib/ckpt-interval.ts`
Expected：`CkptIntervalExplorer.tsx []` 和 `ckpt-interval.ts []`（图里不写 `MTBF`：标题和读数写「整个任务平均 … 出一次故障」，`MTBF` 到 Task 6 才登记）。

Run: `python3 .superpowers/sdd/10c-logs/colons.py src/lib/ckpt-interval.ts src/components/viz/CkptIntervalExplorer.tsx tests/unit/ckpt-interval.test.tsx`
Expected：没有输出（没有一句话里有两个全角冒号）。

- [ ] **Step 11: 提交**

```bash
git add src/lib/ckpt-interval.ts src/components/viz/CkptIntervalExplorer.tsx tests/unit/ckpt-interval.test.tsx src/styles/viz.css README.md
git commit -m "feat: CkptIntervalExplorer, fault-tolerance's Explorable (a sketch, all constants made up: the share of wall-clock time not spent on useful work against the checkpoint interval tau from 0.1 to 1000 minutes, both axes logarithmic, for three ways to save; failures on N GPUs independent and exponential with a per-GPU mean M1, so the job fails every M = M1/N on average; each curve from the exact exponential expression 1302.3752 v2 section 3 gives, 1 - tau/(M e^(R/M)(e^((tau + stall)/M) - 1)), with failures during saves and restarts counted and no repair downtime, which it says is Daly 2006 eq. (20); the optimum solves e^((tau + stall)/M)(1 - tau/M) = 1, independent of R, the page's derivation, found by bisection on u + ln(1 - u) = -stall/M; a synchronous save stalls for delta and restarts from storage in R, an asynchronous one stalls 0.1 minute for the copy to host memory and writes for delta in the background, so tau >= delta, drawn as a dashed line, and an in-memory copy stalls 0.1 minute and restarts in 1 minute; a dot at each curve's optimum and a downward triangle with its tip on the curve at Young's first-order tau* = sqrt(2 x stall x M), none for the async curve when tau* is shorter than the write, which happens at 18 of the settings, where its optimum sits on tau = delta); four sliders, the GPUs 1,000 to 100,000 in five steps, the per-GPU failure interval 30,000, 50,000 and 100,000 hours, the save time 0.5, 1, 2 and 5 minutes and the restart time 5, 10 and 20 minutes, starting at 10,000 GPUs, 30,000 hours, 1 and 10 minutes (M = 3.00 hours, the sync optimum 18.3 minutes losing 15.0%, async 5.93 minutes and 8.52%, the in-memory copy 5.93 minutes and 3.83%); readouts for M and, per way, Young's tau*, the first-order loss stall/tau + tau/(2M) + R/M, which passes 100% when M is tens of minutes, the optimum and its loss, three significant digits, no readout within 0.001 of a rounding midpoint at any of the 180 settings (the nearest 0.0063 of the last digit); keys sync, async and mem, each a curve with a hit band clipped at the midpoints with its neighbours and the frame top, its two markers drawn after all three bands so the bands never cover them, and a readout row; data and geometry in src/lib/ckpt-interval.ts with guards on both sides; a unit test pinning all 180 settings' readouts, aria-labels, data-n, data-m1, data-delta, data-restart and data-bound, the title, frame, grid, ticks, wall, curves, bands, markers, legend and readout rows at every setting, the optimum's equation within 1e-14 on 13 values of M and 5 stalls and a brute-force grid of 2000 points a decade, the check values (18.97 minutes and 10.54% first order, 13.32% with R = 5, the exact optimum 18.31 minutes losing 10.17%), the bands' clipping rule and that they never overlap, and the sliders (91 mutations killed); the ckx__ CSS section at the end of viz.css (sync in the accent colour, async in --ok dashed, the in-memory copy in the text colour, since the accent and --viz-latent are only 15.9 apart in Delta E76 in the light theme; the slider values in a 7em column, since 100,000 hours is about 93 px wide and wraps in 6.5em) and README's figure list (Vitest 157 files / 1625, pytest 1578 on torch 2.12.0 and 2.15.0, 145 pages)"
```

---

### Task 6: fault-tolerance 知识点（Explorable 在 Task 5），分布式模块的第十页，也是最后一页；training-stability、rl-frameworks 指过来，四页列为相关，collectives-ddp、pipeline-parallel 的「记号」说本页的字母

**推荐模型：** standard（解法、测试、页面、spec 照抄；glossary 一处、training-stability 两处、它的 spec 三处、rl-frameworks 两处、它的 spec 三处、collectives-ddp 两处、它的 spec 一处、pipeline-parallel 一处、它的 spec 三处、parallelism-planning 一处、它的 spec 四处、README 三处，都按原文替换）

**Files:**
- Create: `solutions/distributed/fault_tolerance.py`、`solutions/distributed/test_fault_tolerance.py`、`src/content/topics/distributed/fault-tolerance.mdx`、`tests/e2e/fault-tolerance.spec.ts`
- Modify: `src/data/glossary.ts`（`EP` 一条后面、`MDP` 一条前面登记 `MTBF` 和 `ETTR`）、`src/content/topics/pretraining/training-stability.mdx`（`related`、`stability-handle` 的「回滚、跳数据」一条末尾）、`tests/e2e/training-stability.spec.ts`（相关的测试：测试名、`related` 多一页、列它为相关的页多一页）、`src/content/topics/rl-gym/rl-frameworks.mdx`（`related`、「容错」一条末尾）、`tests/e2e/rl-frameworks.spec.ts`（相关的测试：测试名、`related` 多一页、指过来和列为相关的页多一页）、`src/content/topics/distributed/collectives-ddp.mdx`（`related`、「记号」里定义 $M$、$M_i$ 的那一句末尾）、`tests/e2e/collectives-ddp.spec.ts`（`related` 多一页）、`src/content/topics/distributed/pipeline-parallel.mdx`（「记号」里 $M_B$、$M_W$ 的那一句）、`tests/e2e/pipeline-parallel.spec.ts`（「记号」的测试：测试名、半句、点名它的页多一页）、`src/content/topics/distributed/parallelism-planning.mdx`（`related`）、`tests/e2e/parallelism-planning.spec.ts`（相关的测试：测试名、`related` 多一页、列它为相关的页多一页，首页卡片的数移到本页的 spec）、`README.md`（图组件清单里 Task 5 那一条的末尾、联动 key 清单、解法清单）

**Interfaces:**
- Consumes：Task 5 的 `CkptIntervalExplorer`（默认导出，`client:visible`；滑块名「卡数 N」「单卡故障间隔 M₁」「保存时间 δ」「重启时间 R」；联动 key `sync`、`async`、`mem`；类名和读数的 `b[data-v]` 见 Task 5 的 Produces）和 `src/lib/ckpt-interval.ts` 的读数、守卫的错误信息，`tests/unit/ckpt-interval.test.tsx` 的 `TABLE`（本任务的 `figure_readouts` 和它逐个对上，pytest 用正则从那个文件里读）。
- Produces：
  - `solutions/distributed/fault_tolerance.py`（标准库加 CPU 上的 `torch`，不建进程组，不写文件，必做）：region 里的 `job_mtbf(m1, n)`、`young_interval(delta, mtbf)`、`waste_first_order(tau, delta, mtbf, restart=0)`、`lost_share(tau, mtbf, stall, restart=0, write=0)`、`best_interval(mtbf, stall, write=0)`、`save_state(model, optimizer, scheduler, step, data_pos)`（返回 `bytes`）、`load_state(blob, model, optimizer, scheduler)`（返回第几步和数据位置）；region 外的 `_num`、`_js`、`_int`、`_pos`、`_nonneg`、`BATCH`、`DATA_X`、`DATA_Y`、`make_run(seed=0)`、`train(model, optimizer, scheduler, data_pos, steps)` 和图的孪生 `FIG_NS`、`FIG_M1S`、`FIG_DELTAS`、`FIG_RESTARTS`、`FIG_STALL`、`FIG_RESTART_MEM`、`FIG_KEYS`、`figure_save`、`figure_min`、`figure_pct`、`figure_mtbf`、`figure_int`、`figure_readouts`。四个 `# @hl:` 是 `lost_share` 里查 τ ≥ 写的一行和 `best_interval` 最后一行（`async`）、算 $e^{(\tau+\text{停顿})/M} - 1$ 的一行（`sync`）、算 $e^{R/M}$ 的一行（`mem`）；六个 `@step`。
  - 页面 `distributed/fault-tolerance`：标题「大规模训练的容错：checkpoint 间隔、异步保存、弹性与掉队者」，`order: 10`，5 道题 `fault-young`（概念）、`fault-calc`（计算）、`fault-ckpt`（概念）、`fault-compare`（对比，指着图）、`fault-100k`（开放），没有手撕题，正文有「手撕」一节；`related: [parallelism-planning, training-stability, collectives-ddp, rl-frameworks]`；`papers` 15 篇（Young 1974 和 Daly 2006 按 doi，1302.3752、2204.02311、2402.15627、2407.20143、2407.21783、2410.18124、2602.00277、2603.00357，和只在追问里的 2607.04749、2609.18178、2610.07593、`SIGCOMM` 的 doi 10.1145/3789240.3829152、`ASE` 的 doi 10.1145/3832783.3834462）；速览 √(2δM)、419 次、44% → 80%。
  - glossary 多了 `MTBF`、`ETTR`（详解都在本页）；training-stability、rl-frameworks 各接一句指向本页，它们和 collectives-ddp、parallelism-planning 的 `related` 加上本页；collectives-ddp、pipeline-parallel 的「记号」各多半句说本页的 $M$、$M_1$（collectives-ddp 还有 $R$；本页的「记号」点名了这两页，两边都说）；README 的组件清单里 Task 5 那一条末尾说代码行的联动，联动 key 清单在 ppo-dpo-grpo 的 key 前面多了本页的一段，解法清单在 `alignment-rl/ppo_dpo_grpo.py` 那一条前面多了 `distributed/fault_tolerance.py` 一条。模块页列出 10 页，本页的卡片写「5 道面试题 · 含手撕」，首页卡片是「分布式训练 / Infra 10 个知识点 · 55 题」，它的数从 parallelism-planning 的 spec 移到本页的 spec。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/distributed/test_fault_tolerance.py`：

```python
"""fault_tolerance.py 的测试：N 张卡的任务平均 M₁/N 出一次故障，Young 的一阶间隔 √(2δM) 和一阶估的损失 δ/τ + τ/(2M) + R/M（本页的核对值，δ 降到原来的 1/10 时
τ* 和前两项都降到原来的 1/√10），指数分布下精确的损失（1302.3752 v2 §3 的式子，D = 0 时就是它引的 Daly 2006 的式 (20)；在三组设定上和按指数分布抽故障时刻的模拟比，
每组 10 万段），它的最低点满足 e^{(τ+δ)/M}(1 − τ/M) = 1、和 R 无关、比 √(2δM) 短，在 13 个 M、5 个停顿上和每十倍 2000 个点的暴力搜索比，
异步保存要 τ ≥ 写一次的时间，一阶估在 10 万张卡上不准，本页计算题和对比题里的数（Llama 3 v3 §3.3.4、FT-HSDP 2602.00277 v1 §6.1 推出来的数也算一遍）；
一份能逐位接着训的 checkpoint（CPU 上的 float32，模型带 dropout：一口气训 10 步和训 5 步、存、读进另一个 seed 建的对象、再训 5 步逐位一样；少存随机数状态、数据位置、
优化器或学习率调度的任何一样都对不上），不写文件；`torch` 2.12.0 和 2.15.0 的 torch.distributed.checkpoint 的 save、async_save、load、get_state_dict、
torchrun 的参数和说明、init_process_group 的超时、fork_rng 的默认设备（两个版本不一样）都只用 inspect 读，DataLoader 没有 state_dict（不建进程组，不开端口，不连网络）；
守卫的两侧，不改调用者的输入；图的孪生和 src/lib/ckpt-interval.ts、tests/unit/ckpt-interval.test.tsx 的读数在 180 种设定上逐个对上
（读单元测试里的那张表和 lib 的常数来比），守卫和错误信息一样（每一句也在 lib 里找），读数离四舍五入的中点都在最后一位的 0.001 以外。
在 torch 2.12.0 和 2.15.0 上跑过。"""
import dataclasses
import decimal
import inspect
import io
import math
import pathlib
import random
import re
from fractions import Fraction

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.distributed.run as torchrun
from torch.distributed.checkpoint import default_planner, staging, state_dict_saver
from torch.distributed.checkpoint.state_dict import get_state_dict

from fault_tolerance import (
    BATCH,
    DATA_X,
    FIG_DELTAS,
    FIG_KEYS,
    FIG_M1S,
    FIG_NS,
    FIG_RESTART_MEM,
    FIG_RESTARTS,
    FIG_STALL,
    _js,
    best_interval,
    figure_int,
    figure_min,
    figure_mtbf,
    figure_pct,
    figure_readouts,
    figure_save,
    job_mtbf,
    load_state,
    lost_share,
    make_run,
    save_state,
    train,
    waste_first_order,
    young_interval,
)

ROOT = pathlib.Path(__file__).resolve().parents[2]
NB = '\u00a0'
BAD_POS = (0, -1, float('nan'), float('inf'), True, '1')
SETTINGS = [(ni, mi, di, ri) for ni in range(5) for mi in range(3) for di in range(4) for ri in range(3)]


def _norm(s):
    return ' '.join(s.split())


def _setting(ni, mi, di, ri):
    return job_mtbf(60 * FIG_M1S[mi], FIG_NS[ni]), FIG_DELTAS[di], FIG_RESTARTS[ri]


def test_js_prints_as_typescript_does():
    assert [_js(x) for x in (float('nan'), float('inf'), float('-inf'), 1e21, 1e20, 1e-7, 1e-6, True, False, 2.0, 0.5, 2**53, 'x', -3, 5e-324)] == [
        'NaN', 'Infinity', '-Infinity', '1e+21', '100000000000000000000', '1e-7', '0.000001', 'true', 'false', '2', '0.5', '9007199254740992', 'x', '-3',
        '5e-324']


def test_the_job_fails_m1_over_n_on_average():
    # N 张卡各自独立、按指数分布出故障：任务的故障率是 N 倍
    assert job_mtbf(60 * 30000, 10000) == 180
    assert job_mtbf(30000, 10000) == 3
    assert job_mtbf(5, 1) == 5
    # FT-HSDP（2602.00277 v1）分析时取 10 万张卡上每 18 分钟坏一次：每张卡 30,000 小时（本页算的）
    assert job_mtbf(60 * 30000, 100000) == 18
    assert job_mtbf(5e-324, 2**53 - 1) == 0
    for bad in (0, -1, 1.5, float('nan'), float('inf'), 2**53, True, '2'):
        with pytest.raises(ValueError, match=f'^the GPU count N must be a positive integer, got {re.escape(_js(bad))}$'):
            job_mtbf(100, bad)
    for bad in BAD_POS:
        with pytest.raises(ValueError, match=f'^the per-GPU mean time between failures must be a positive finite number, got {_js(bad)}$'):
            job_mtbf(bad, 10)


def test_young_and_the_first_order_waste():
    # δ = 1 分钟、M = 180 分钟：τ* = √360 = 18.97 分钟，一阶估的损失 10.54%，R = 5 分钟时 13.32%
    assert young_interval(1, 180) == math.sqrt(360)
    assert f'{young_interval(1, 180):.2f}' == '18.97'
    assert f'{waste_first_order(young_interval(1, 180), 1, 180):.4f}' == '0.1054'
    assert f'{waste_first_order(young_interval(1, 180), 1, 180, 5):.4f}' == '0.1332'
    # 在 τ* 上前两项相等，合起来是 √(2δ/M)（实测差 0，留一个末位）
    for d, m in ((1, 180), (5, 18), (0.1, 6000), (2, 183.10546875)):
        t = young_interval(d, m)
        assert math.isclose(d / t, t / (2 * m), rel_tol=0, abs_tol=1e-16)
        assert math.isclose(waste_first_order(t, d, m), math.sqrt(2 * d / m), rel_tol=0, abs_tol=1e-16)
        # τ* 让一阶估最小：两边各挪 1% 都更大
        assert waste_first_order(1.01 * t, d, m) > waste_first_order(t, d, m) < waste_first_order(0.99 * t, d, m)
    # 三项各有自己的系数：δ/τ、τ/(2M)、R/M
    assert waste_first_order(2, 1, 8, 4) == 0.5 + 0.125 + 0.5
    assert waste_first_order(4, 3, 16) == 0.75 + 0.125
    # δ 降到原来的 1/10：τ* 和前两项都降到原来的 1/√10（6.000 分钟、3.333%），R/M 不变
    assert young_interval(0.1, 180) == 6
    assert f'{waste_first_order(6, 0.1, 180):.5f}' == '0.03333'
    assert math.isclose(waste_first_order(young_interval(1, 180), 1, 180) / waste_first_order(6, 0.1, 180), math.sqrt(10), rel_tol=0, abs_tol=1e-14)
    assert waste_first_order(6, 0.1, 180, 10) - waste_first_order(6, 0.1, 180) == pytest.approx(10 / 180, rel=0, abs=1e-16)
    # 卡多 100 倍（M 降到原来的 1/100）时 τ* 降到原来的 1/10、前两项升到原来的 10 倍；卡多 10 倍时前两项升到原来的 √10 倍，R/M 升到原来的 10 倍
    for d, m in ((1, 180), (5, 18000), (0.1, 6000)):
        assert math.isclose(young_interval(d, m) / young_interval(d, m / 100), 10, rel_tol=1e-15)
        assert math.isclose(waste_first_order(young_interval(d, m / 100), d, m / 100) / waste_first_order(young_interval(d, m), d, m), 10, rel_tol=1e-15)
        assert math.isclose(waste_first_order(young_interval(d, m / 10), d, m / 10) / waste_first_order(young_interval(d, m), d, m), math.sqrt(10), rel_tol=1e-15)
        assert math.isclose(job_mtbf(m, 10) / job_mtbf(m, 100), 10, rel_tol=1e-15)
    for bad in BAD_POS:
        with pytest.raises(ValueError, match=f'^the save time δ must be a positive finite number, got {_js(bad)}$'):
            young_interval(bad, 180)
        with pytest.raises(ValueError, match=f'^the mean time between failures M must be a positive finite number, got {_js(bad)}$'):
            young_interval(1, bad)
        with pytest.raises(ValueError, match=f'^the interval τ must be a positive finite number, got {_js(bad)}$'):
            waste_first_order(bad, 1, 180)
        with pytest.raises(ValueError, match=f'^the save time δ must be a positive finite number, got {_js(bad)}$'):
            waste_first_order(10, bad, 180)
        with pytest.raises(ValueError, match=f'^the mean time between failures M must be a positive finite number, got {_js(bad)}$'):
            waste_first_order(10, 1, bad)
    for bad in (-1e-9, float('nan'), float('inf'), True, '0'):
        with pytest.raises(ValueError, match=f'^the restart time R must be a non-negative finite number, got {_js(bad)}$'):
            waste_first_order(10, 1, 180, bad)
    assert young_interval(5e-324, 2) > 0
    assert waste_first_order(1, 1, 1, 0) == 1.5


def _simulate(tau, mtbf, stall, restart, segments, seed):
    """按指数分布抽故障时刻：每一段要连着算 τ 再停 stall 存完才算数，中途坏了就丢掉这一段、重启 restart（重启时也会坏，坏了重来）"""
    rng = random.Random(seed)
    total = 0.0
    for _ in range(segments):
        while True:
            f = rng.expovariate(1 / mtbf)
            if f >= tau + stall:
                total += tau + stall
                break
            total += f
            while True:
                g = rng.expovariate(1 / mtbf)
                if g >= restart:
                    total += restart
                    break
                total += g
    return 1 - segments * tau / total


def test_the_exponential_model_and_a_simulation_of_it():
    # 1302.3752 v2 §3：Time_final = (µ + D) e^{R/µ}(e^{T/µ} − 1) Time_base/(T − C)，周期 T = τ + δ 含保存的 C = δ；不计等机器修好的 D 时就是 Daly 式 (20)
    for t, m, s, r in ((10, 180, 1, 10), (0.1, 18, 5, 20), (1000, 6000, 0.1, 1), (3, 60, 0.5, 0)):
        period = t + s
        final_over_base = m * math.exp(r / m) * (math.exp(period / m) - 1) / (period - s)
        assert math.isclose(lost_share(t, m, s, r), 1 - 1 / final_over_base, rel_tol=0, abs_tol=1e-12)
    # 重启只乘一个 e^{R/M}：损失变大，最低点不动
    assert lost_share(10, 180, 1, 20) > lost_share(10, 180, 1, 10)
    assert math.isclose(1 - lost_share(10, 180, 1, 20), (1 - lost_share(10, 180, 1, 0)) / math.exp(20 / 180), rel_tol=0, abs_tol=1e-15)
    # 写一次的时间只在守卫里：τ ≥ write 时损失和不写一样
    assert lost_share(5, 18, 0.1, 10, 5) == lost_share(5, 18, 0.1, 10)
    # 模拟：每组 10 万段，seed 0；300 个 seed 上和式子最多差 0.0022、0.0047、0.0017，这里留 10 倍以上
    # （把 e^{R/M} 去掉、把停顿去掉，或者换成一阶估，总有一组差出容差）
    for (t, m, s, r), tol in (((10, 18, 5, 10), 0.03), ((5, 30, 1, 20), 0.05), ((20, 180, 1, 0), 0.02)):
        assert abs(_simulate(t, m, s, r, 100000, 0) - lost_share(t, m, s, r)) < tol, (t, m, s, r)
    for bad in BAD_POS:
        with pytest.raises(ValueError, match=f'^the interval τ must be a positive finite number, got {_js(bad)}$'):
            lost_share(bad, 180, 1)
        with pytest.raises(ValueError, match=f'^the mean time between failures M must be a positive finite number, got {_js(bad)}$'):
            lost_share(10, bad, 1)
        with pytest.raises(ValueError, match=f'^the stall must be a positive finite number, got {_js(bad)}$'):
            lost_share(10, 180, bad)
    for bad in (-1e-9, float('nan'), float('inf'), True):
        with pytest.raises(ValueError, match=f'^the restart time R must be a non-negative finite number, got {_js(bad)}$'):
            lost_share(10, 180, 1, bad)
        with pytest.raises(ValueError, match=f'^the write time must be a non-negative finite number, got {_js(bad)}$'):
            lost_share(10, 180, 1, 0, bad)
    assert lost_share(10, 180, 1, 0, 0) == lost_share(10, 180, 1)
    # expm1 在极小的 τ 上下溢：式子在 τ ≪ 一个浮点数的精度时没有意义，图里的 τ 从 0.1 分钟起
    assert lost_share(0.001, 18, 0.001) > 0


def test_the_optimum_solves_its_equation_beats_a_grid_and_does_not_depend_on_r():
    # δ = 1、M = 180：最低点 18.3129 分钟，损失 10.17%（等价的开销 T_w/T_s − 1 是 11.33%），R = 5 时 12.63%；在 Young 的 18.97 分钟上 10.18%
    b = best_interval(180, 1)
    assert f'{b:.4f}' == '18.3129'
    assert f'{lost_share(b, 180, 1):.4f}' == '0.1017'
    assert f'{1 / (1 - lost_share(b, 180, 1)) - 1:.4f}' == '0.1133'
    assert f'{lost_share(b, 180, 1, 5):.4f}' == '0.1263'
    assert f'{lost_share(young_interval(1, 180), 180, 1):.4f}' == '0.1018'
    # δ 降到原来的 1/10：最低点 5.934 分钟，损失 3.296%
    assert (f'{best_interval(180, 0.1):.3f}', f'{lost_share(best_interval(180, 0.1), 180, 0.1):.5f}') == ('5.934', '0.03296')
    mtbfs = sorted({_setting(ni, mi, 0, 0)[0] for ni, mi, _, _ in SETTINGS})
    assert len(mtbfs) == 13
    for m in mtbfs:
        for s in (FIG_STALL, *FIG_DELTAS):
            t = best_interval(m, s)
            # e^{(τ+δ)/M}(1 − τ/M) = 1（实测最多差 2.2 × 10⁻¹⁶）
            assert abs(math.exp((t + s) / m) * (1 - t / m) - 1) < 1e-14, (m, s)
            # u + ln(1 − u) = −δ/M 展开是 u²/2 + u³/3 + … = δ/M，只留第一项就是 √(2δM)；后面的项都是正的，所以最低点比 √(2δM) 短
            assert t < young_interval(s, m), (m, s)
            # 暴力搜：τ 从 0.01 分钟到 M，每十倍 2000 个点，最低的那个离二分法的最低点不到一格，损失也不比它低
            lo = math.log10(0.01)
            grid = [10 ** (lo + i / 2000) for i in range(int((math.log10(m) - lo) * 2000))]
            for r in (0, 5, 20):
                g = min(grid, key=lambda x: lost_share(x, m, s, r))
                assert abs(math.log10(g) - math.log10(t)) <= 1 / 2000, (m, s, r)
                assert lost_share(t, m, s, r) <= lost_share(g, m, s, r) + 1e-15, (m, s, r)
                # 和 R 无关：每个 R 都是同一个最低点，两边挪 0.1% 都更大
                assert lost_share(t * 1.001, m, s, r) > lost_share(t, m, s, r) < lost_share(t * 0.999, m, s, r), (m, s, r)
    for bad in BAD_POS:
        with pytest.raises(ValueError, match=f'^the mean time between failures M must be a positive finite number, got {_js(bad)}$'):
            best_interval(bad, 1)
        with pytest.raises(ValueError, match=f'^the stall must be a positive finite number, got {_js(bad)}$'):
            best_interval(180, bad)
    for bad in (-1e-9, float('nan'), float('inf'), True):
        with pytest.raises(ValueError, match=f'^the write time must be a non-negative finite number, got {_js(bad)}$'):
            best_interval(180, 1, bad)
    assert best_interval(180, 1, 0) == best_interval(180, 1)


def test_an_async_save_needs_the_interval_to_cover_the_write():
    # 后台写 5 分钟，下一次保存要等它写完：τ ≥ 5
    assert lost_share(5, 18, 0.1, 10, 5) > 0
    for t in (5 - 1e-12, 4.9, 0.1):
        with pytest.raises(ValueError, match=f'^an async save needs the interval τ to be at least the write time, got τ = {_js(t)}, write = 5$'):
            lost_share(t, 18, 0.1, 10, 5)
    with pytest.raises(ValueError, match='^an async save needs the interval τ to be at least the write time, got τ = 2, write = 5$'):
        lost_share(2.0, 18, 0.1, 10, 5.0)
    # 不受限的最低点 1.83 分钟比写一次短：最低点顶在 τ = 5；写得够快时不受影响
    assert f'{best_interval(18, 0.1):.2f}' == '1.83'
    assert best_interval(18, 0.1, 5) == 5
    assert best_interval(18, 0.1, 1) == best_interval(18, 0.1)
    assert best_interval(180, 0.1, 5) == best_interval(180, 0.1) > 5
    # 图的 180 种设定里有 18 种顶住；顶住的正好是 Young 的 τ* 比写一次短的那些，没顶住的不受限的最低点离写一次的时间都在 5% 以外
    bound = []
    for st in SETTINGS:
        m, d, r = _setting(*st)
        free = best_interval(m, FIG_STALL)
        if free < d:
            bound.append(st)
        assert abs(free - d) > 0.05 * d, st
        assert (free < d) == (young_interval(FIG_STALL, m) < d), st
    assert len(bound) == 18


def test_the_first_order_estimate_breaks_down_at_100k_gpus():
    # 10 万张卡、每张卡 50,000 小时：M = 30 分钟，τ* = 7.75 分钟，一阶估 25.8% + 33.3% = 59.2%，精确的最低点 7.09 分钟、损失 45.3%
    m = job_mtbf(60 * 50000, 100000)
    t = young_interval(1, m)
    assert (m, f'{t:.2f}', f'{100 * waste_first_order(t, 1, m):.1f}', f'{100 * 10 / m:.1f}', f'{100 * waste_first_order(t, 1, m, 10):.1f}') == (30, '7.75', '25.8', '33.3', '59.2')
    assert (f'{best_interval(m, 1):.2f}', f'{100 * lost_share(best_interval(m, 1), m, 1, 10):.1f}') == ('7.09', '45.3')
    # 一阶估能超过 100%：10 万张卡、30,000 小时、保存 5 分钟、重启 10 分钟时是 130%，精确的是 75.5%
    m = job_mtbf(60 * 30000, 100000)
    assert waste_first_order(young_interval(5, m), 5, m, 10) > 1
    assert f'{100 * lost_share(best_interval(m, 5), m, 5, 10):.1f}' == '75.5'
    # 卡少时两者很接近：1,000 张卡、30,000 小时、保存 1 分钟、不计重启时差不到 0.1 个百分点
    m = job_mtbf(60 * 30000, 1000)
    assert abs(waste_first_order(young_interval(1, m), 1, m) - lost_share(best_interval(m, 1), m, 1)) < 0.001


def test_the_calc_and_the_open_answers():
    # 计算题：16,384 张卡，每张卡 50,000 小时（示意），保存 1 分钟，重启 10 分钟
    m = job_mtbf(60 * 50000, 16384)
    t = young_interval(1, m)
    assert (f'{m:.1f}', f'{m / 60:.2f}', f'{t:.2f}') == ('183.1', '3.05', '19.14')
    assert (f'{100 / t:.2f}', f'{100 * t / (2 * m):.2f}', f'{100 * (1 / t + t / (2 * m)):.2f}', f'{100 * 10 / m:.2f}', f'{100 * waste_first_order(t, 1, m, 10):.1f}') == (
        '5.23', '5.23', '10.45', '5.46', '15.9')
    b = best_interval(m, 1)
    assert (f'{b:.2f}', f'{100 * lost_share(b, m, 1, 10):.2f}') == ('18.48', '14.87')
    # 保存降到 0.1 分钟：τ* 和前两项降到原来的 1/√10，重启那一项不变
    t = young_interval(0.1, m)
    assert (f'{t:.2f}', f'{100 * (0.1 / t + t / (2 * m)):.2f}', f'{100 * waste_first_order(t, 0.1, m, 10):.2f}') == ('6.05', '3.30', '8.77')
    b = best_interval(m, 0.1)
    assert (f'{b:.2f}', f'{100 * lost_share(b, m, 0.1, 10):.2f}') == ('5.99', '8.41')
    # Llama 3（2407.21783 v3 §3.3.4）：54 天里 419 次意外中断，平均 185.6 分钟一次；按 16,384 张卡算，每张卡约 50,677 小时（本页算的）
    per = Fraction(54 * 24 * 60, 419)
    assert (54 * 24 * 60, f'{float(per):.1f}', f'{float(per * 16384 / 60):,.0f}') == (77760, '185.6', '50,677')
    # FT-HSDP（2602.00277 v1 §6.1）的分析：每 18 分钟坏一次、修 10 分钟、12 份副本
    assert Fraction(18 - 10, 18) == Fraction(4, 9) and f'{float(Fraction(4, 9)):.1%}' == '44.4%'
    ft = (8 + 7 * Fraction(11, 12)) / 18
    assert ft == Fraction(173, 216) and f'{float(ft):.1%}' == '80.1%'


def _params(model):
    return [p.detach().clone() for p in model.parameters()]


def _same(a, b):
    return len(a) == len(b) and all(torch.equal(x, y) for x, y in zip(a, b))


def _opt_tensors(opt):
    return [v for s in opt.state_dict()['state'].values() for v in s.values() if torch.is_tensor(v)]


def test_a_checkpoint_resumes_bit_for_bit():
    # 一口气训 10 步
    model, opt, sched = make_run(0)
    assert train(model, opt, sched, 0, 10) == 10 * BATCH
    want, want_opt, want_rng, want_lr = _params(model), _opt_tensors(opt), torch.get_rng_state(), sched.get_last_lr()
    # 训 5 步、存；读进另一个 seed 建的对象（权重、随机数都不一样），再训 5 步
    model, opt, sched = make_run(0)
    pos = train(model, opt, sched, 0, 5)
    at5 = _params(model)
    blob = save_state(model, optimizer=opt, scheduler=sched, step=5, data_pos=pos)
    assert isinstance(blob, bytes)
    model2, opt2, sched2 = make_run(7)
    assert not _same(_params(model2), _params(make_run(0)[0]))
    assert not _same(_params(model2), _params(model))
    assert load_state(blob, model2, opt2, sched2) == (5, 20)
    assert train(model2, opt2, sched2, 20, 5) == 40
    assert _same(_params(model2), want)
    assert _same(_opt_tensors(opt2), want_opt)
    assert torch.equal(torch.get_rng_state(), want_rng)
    # StepLR 每 3 步减半：10 步以后是 0.01 × 0.5³
    assert sched2.get_last_lr() == want_lr == [0.00125]
    # 存下来的东西：三个 state_dict、CPU 随机数发生器的状态、第几步、数据读到第几条
    state = torch.load(io.BytesIO(blob), weights_only=True)
    assert sorted(state) == ['data_pos', 'model', 'optimizer', 'rng', 'scheduler', 'step']
    assert (state['step'], state['data_pos']) == (5, 20)
    assert state['rng'].dtype == torch.uint8 and state['rng'].numel() == 5056
    assert sorted(state['optimizer']) == ['param_groups', 'state']
    assert state['scheduler']['last_epoch'] == 5
    # bytearray 也能读，读进来的就是第 5 步的参数
    model3, opt3, sched3 = make_run(3)
    assert load_state(bytearray(blob), model3, opt3, sched3) == (5, 20)
    assert _same(_params(model3), at5)


def _resume_without(skip):
    """训 5 步、存，读回时少恢复一样（或者数据从头读），再训 5 步，返回参数"""
    model, opt, sched = make_run(0)
    pos = train(model, opt, sched, 0, 5)
    blob = save_state(model, opt, sched, 5, pos)
    model, opt, sched = make_run(7)
    state = torch.load(io.BytesIO(blob), weights_only=True)
    model.load_state_dict(state['model'])
    if skip != 'optimizer':
        opt.load_state_dict(state['optimizer'])
    if skip != 'scheduler':
        sched.load_state_dict(state['scheduler'])
    if skip != 'rng':
        torch.set_rng_state(state['rng'])
    train(model, opt, sched, 0 if skip == 'data_pos' else state['data_pos'], 5)
    return _params(model), sched.get_last_lr()


def test_each_missing_piece_breaks_the_resume():
    model, opt, sched = make_run(0)
    train(model, opt, sched, 0, 10)
    want = _params(model)
    assert _same(_resume_without(None)[0], want)
    # dropout 的 mask 从 CPU 随机数发生器来；数据从头读会再训一遍前 5 步的数据；不读优化器时 Adam 的两个矩从 0 开始；
    # 学习率存在优化器的 param_groups 里、StepLR 只在它上面乘，所以少读优化器或者少读调度，10 步以后的学习率都是 0.0025 而不是 0.00125
    for skip, lr_want in (('rng', 0.00125), ('data_pos', 0.00125), ('optimizer', 0.0025), ('scheduler', 0.0025)):
        got, lr = _resume_without(skip)
        assert not _same(got, want), skip
        assert lr == [lr_want], skip


def test_nothing_is_written_to_disk(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model, opt, sched = make_run(0)
    blob = save_state(model, opt, sched, 0, 0)
    load_state(blob, *make_run(1))
    assert list(tmp_path.iterdir()) == []


def test_the_guards_of_the_checkpoint_and_the_toy_training():
    model, opt, sched = make_run(0)
    for step, pos in ((-1, 0), (0, -1), (1.5, 0), (0, 2.5), (float('nan'), 0), (0, float('inf')), (True, 0), (0, '1')):
        with pytest.raises(ValueError, match=f'^the step and the data position are non-negative integers, got {_js(step)}, {_js(pos)}$'):
            save_state(model, opt, sched, step, pos)
    assert load_state(save_state(model, opt, sched, 0, 0), model, opt, sched) == (0, 0)
    got = load_state(save_state(model, opt, sched, 2.0, 8.0), model, opt, sched)
    assert got == (2, 8) and [type(v) for v in got] == [int, int]
    for bad in ('blob', None, torch.zeros(3), memoryview(b'x')):
        with pytest.raises(TypeError, match='^a checkpoint is the bytes that save_state returned$'):
            load_state(bad, model, opt, sched)
    assert len(DATA_X) == 64
    for pos, steps in ((-1, 1), (0, -1), (1.5, 1), (0, 0.5), (float('nan'), 1), (True, 1)):
        with pytest.raises(ValueError, match=f'^the data position and the step count are non-negative integers, got {_js(pos)}, {_js(steps)}$'):
            train(model, opt, sched, pos, steps)
    for pos, steps in ((61, 1), (0, 17), (64, 1)):
        with pytest.raises(ValueError, match=rf'^the data run out: {pos} \+ {steps} × 4 > 64$'):
            train(model, opt, sched, pos, steps)
    assert train(model, opt, sched, 60, 1) == 64
    assert train(model, opt, sched, 64, 0) == 64


def test_the_inputs_are_not_changed():
    model, opt, sched = make_run(0)
    train(model, opt, sched, 0, 2)
    before, rng, lr = _params(model), torch.get_rng_state(), sched.get_last_lr()
    blob = save_state(model, opt, sched, 2, 8)
    # 存的时候不动模型、学习率和随机数发生器
    assert _same(_params(model), before) and torch.equal(torch.get_rng_state(), rng) and sched.get_last_lr() == lr
    buf = bytearray(blob)
    load_state(buf, *make_run(1))
    assert bytes(buf) == blob
    for x in (FIG_NS, FIG_M1S, FIG_DELTAS, FIG_RESTARTS, FIG_KEYS):
        keep = list(x)
        figure_readouts(2, 0, 1, 1)
        assert x == keep


def test_torch_checkpointing_read_with_inspect():
    # torch 2.12.0 和 2.15.0 的 torch.distributed.checkpoint：签名、文档和 async_save 默认怎样拷到 CPU（只读，不调用，不建进程组）
    assert list(inspect.signature(dcp.save).parameters) == ['state_dict', 'checkpoint_id', 'storage_writer', 'planner', 'process_group', 'no_dist', 'use_collectives']
    assert list(inspect.signature(dcp.async_save).parameters) == [
        'state_dict', 'checkpoint_id', 'storage_writer', 'planner', 'process_group', 'async_checkpointer_type', 'async_stager', 'no_dist', 'use_collectives']
    assert list(inspect.signature(dcp.load).parameters) == ['state_dict', 'checkpoint_id', 'storage_reader', 'planner', 'process_group', 'no_dist']
    assert inspect.signature(dcp.async_save).parameters['async_checkpointer_type'].default.value == 'thread'
    assert 'by having each rank only save their local shards' in _norm(dcp.save.__doc__)
    doc = _norm(dcp.async_save.__doc__)
    assert 'This code first de-stages the state_dict on to the staging storage (defaults to CPU memory), and then calls the `save` in a separate thread.' in doc
    assert 'This feature is experimental and subject to change.' in doc
    src = inspect.getsource(inspect.unwrap(state_dict_saver.async_save))
    # 默认的 stager 四个开关都关：不用 pinned memory、不用共享内存、拷贝不异步、不 non_blocking，所以拷到 CPU 这一段在 async_save 返回之前做完
    assert re.search(r'async_stager = DefaultStager\(\s*StagingOptions\(\s*False,\s*False,\s*False,\s*False,?\s*\)\s*\)', src)
    assert [f.name for f in dataclasses.fields(staging.StagingOptions)] == ['use_pinned_memory', 'use_shared_memory', 'use_async_staging', 'use_non_blocking_copy']
    assert all(f.default is True for f in dataclasses.fields(staging.StagingOptions))
    assert 'A CPU backend must be enabled for async save' in src
    assert 'Each rank will try to read the least amount of data necessary to fulfill the requested `state_dict`.' in _norm(dcp.load.__doc__)
    # 换并行配置加载：get_state_dict 给出的 state_dict 能按别的卡数、别的并行方式重新切，默认的读计划用多次读来重新切
    assert 'returning a model and optimizer state_dict that can be resharded with a different number of trainers and/or different parallelisms' in _norm(get_state_dict.__doc__)
    # 这段说明写在函数体第一行的后面，不是 __doc__，从源码里读
    assert 'It handles resharding by issuing multiple read requests against storage in order to match load requirements.' in _norm(inspect.getsource(default_planner.create_default_local_load_plan))
    # torchrun：--nnodes 默认 1:1，--max-restarts 默认 0；出故障或成员变化时所有活着的 worker 都被杀掉重启
    run_src = inspect.getsource(torchrun)
    assert '"--nnodes",' in run_src and run_src.count('default="1:1"') == 1
    assert re.search(r'"--max-restarts",\s*"--max_restarts",\s*action=env,\s*type=int,\s*default=0,', run_src)
    assert 'On failures or membership changes ALL surviving workers are killed immediately. Make sure to checkpoint your progress.' in _norm(run_src)
    # 节点数可变时不要写死 WORLD_SIZE；成员一变就组成新的一组，每个 worker 拿到新的 RANK 和 WORLD_SIZE 从头起
    assert 'When using elasticity (``min_size!=max_size``) DO NOT hard code assumptions about ``WORLD_SIZE`` as the world size can change as nodes are allowed to leave and join.' in _norm(run_src)
    assert _norm(run_src).count('a new ``WorkerGroup`` is formed, and all workers are started with a new ``RANK`` and ``WORLD_SIZE``.') == 2
    # NCCL 的集合通信默认 10 分钟超时（文档字符串）
    assert 'Default value is 10 minutes for NCCL and 30 minutes for other backends.' in _norm(dist.init_process_group.__doc__)
    # 随机数：fork_rng 的默认设备 2.12.0 是 'cuda'，2.15.0 是 None（取当前的加速器）
    want = {'2.12': 'cuda', '2.15': None}[torch.__version__[:4]]
    assert inspect.signature(torch.random.fork_rng).parameters['device_type'].default == want
    # GPU 上每张卡的发生器另有一组函数
    assert callable(torch.cuda.get_rng_state_all) and callable(torch.cuda.set_rng_state_all)
    # 调度器存的是它自己 __dict__ 里除了优化器的每一项；学习率在优化器的 param_groups 里
    assert 'It contains an entry for every variable in ``self.__dict__`` which is not the optimizer.' in _norm(torch.optim.lr_scheduler.LRScheduler.state_dict.__doc__)
    # 数据读到哪里要自己存：DataLoader、RandomSampler、DistributedSampler 都没有 state_dict
    for cls in (torch.utils.data.DataLoader, torch.utils.data.RandomSampler, torch.utils.data.distributed.DistributedSampler):
        assert not hasattr(cls, 'state_dict') and not hasattr(cls, 'load_state_dict'), cls
    assert not dist.is_initialized()


# 和 tests/unit/ckpt-interval.test.tsx 的 TABLE 一样：卡数 单卡的故障间隔（小时）保存时间 重启时间，然后 M 和三种保存方式各四个读数，最后是 bound（不换行的空格写成空格）
TABLE = '''1,000 30,000 0.5 5/30.0 小时/42.4 分钟/2.63%/42.1 分钟/2.61%/19.0 分钟/1.33%/18.9 分钟/1.32%/19.0 分钟/1.11%/18.9 分钟/1.11%/false
1,000 30,000 0.5 10/30.0 小时/42.4 分钟/2.91%/42.1 分钟/2.88%/19.0 分钟/1.61%/18.9 分钟/1.60%/19.0 分钟/1.11%/18.9 分钟/1.11%/false
1,000 30,000 0.5 20/30.0 小时/42.4 分钟/3.47%/42.1 分钟/3.42%/19.0 分钟/2.17%/18.9 分钟/2.14%/19.0 分钟/1.11%/18.9 分钟/1.11%/false
1,000 30,000 1 5/30.0 小时/60.0 分钟/3.61%/59.3 分钟/3.56%/19.0 分钟/1.33%/18.9 分钟/1.32%/19.0 分钟/1.11%/18.9 分钟/1.11%/false
1,000 30,000 1 10/30.0 小时/60.0 分钟/3.89%/59.3 分钟/3.83%/19.0 分钟/1.61%/18.9 分钟/1.60%/19.0 分钟/1.11%/18.9 分钟/1.11%/false
1,000 30,000 1 20/30.0 小时/60.0 分钟/4.44%/59.3 分钟/4.36%/19.0 分钟/2.17%/18.9 分钟/2.14%/19.0 分钟/1.11%/18.9 分钟/1.11%/false
1,000 30,000 2 5/30.0 小时/84.9 分钟/4.99%/83.5 分钟/4.90%/19.0 分钟/1.33%/18.9 分钟/1.32%/19.0 分钟/1.11%/18.9 分钟/1.11%/false
1,000 30,000 2 10/30.0 小时/84.9 分钟/5.27%/83.5 分钟/5.17%/19.0 分钟/1.61%/18.9 分钟/1.60%/19.0 分钟/1.11%/18.9 分钟/1.11%/false
1,000 30,000 2 20/30.0 小时/84.9 分钟/5.83%/83.5 分钟/5.69%/19.0 分钟/2.17%/18.9 分钟/2.14%/19.0 分钟/1.11%/18.9 分钟/1.11%/false
1,000 30,000 5 5/30.0 小时/134 分钟/7.73%/131 分钟/7.53%/19.0 分钟/1.33%/18.9 分钟/1.32%/19.0 分钟/1.11%/18.9 分钟/1.11%/false
1,000 30,000 5 10/30.0 小时/134 分钟/8.01%/131 分钟/7.78%/19.0 分钟/1.61%/18.9 分钟/1.60%/19.0 分钟/1.11%/18.9 分钟/1.11%/false
1,000 30,000 5 20/30.0 小时/134 分钟/8.56%/131 分钟/8.29%/19.0 分钟/2.17%/18.9 分钟/2.14%/19.0 分钟/1.11%/18.9 分钟/1.11%/false
1,000 50,000 0.5 5/50.0 小时/54.8 分钟/1.99%/54.4 分钟/1.98%/24.5 分钟/0.983%/24.4 分钟/0.979%/24.5 分钟/0.850%/24.4 分钟/0.847%/false
1,000 50,000 0.5 10/50.0 小时/54.8 分钟/2.16%/54.4 分钟/2.14%/24.5 分钟/1.15%/24.4 分钟/1.14%/24.5 分钟/0.850%/24.4 分钟/0.847%/false
1,000 50,000 0.5 20/50.0 小时/54.8 分钟/2.49%/54.4 分钟/2.47%/24.5 分钟/1.48%/24.4 分钟/1.47%/24.5 分钟/0.850%/24.4 分钟/0.847%/false
1,000 50,000 1 5/50.0 小时/77.5 分钟/2.75%/76.8 分钟/2.72%/24.5 分钟/0.983%/24.4 分钟/0.979%/24.5 分钟/0.850%/24.4 分钟/0.847%/false
1,000 50,000 1 10/50.0 小时/77.5 分钟/2.92%/76.8 分钟/2.88%/24.5 分钟/1.15%/24.4 分钟/1.14%/24.5 分钟/0.850%/24.4 分钟/0.847%/false
1,000 50,000 1 20/50.0 小时/77.5 分钟/3.25%/76.8 分钟/3.21%/24.5 分钟/1.48%/24.4 分钟/1.47%/24.5 分钟/0.850%/24.4 分钟/0.847%/false
1,000 50,000 2 5/50.0 小时/110 分钟/3.82%/108 分钟/3.77%/24.5 分钟/0.983%/24.4 分钟/0.979%/24.5 分钟/0.850%/24.4 分钟/0.847%/false
1,000 50,000 2 10/50.0 小时/110 分钟/3.98%/108 分钟/3.93%/24.5 分钟/1.15%/24.4 分钟/1.14%/24.5 分钟/0.850%/24.4 分钟/0.847%/false
1,000 50,000 2 20/50.0 小时/110 分钟/4.32%/108 分钟/4.25%/24.5 分钟/1.48%/24.4 分钟/1.47%/24.5 分钟/0.850%/24.4 分钟/0.847%/false
1,000 50,000 5 5/50.0 小时/173 分钟/5.94%/170 分钟/5.82%/24.5 分钟/0.983%/24.4 分钟/0.979%/24.5 分钟/0.850%/24.4 分钟/0.847%/false
1,000 50,000 5 10/50.0 小时/173 分钟/6.11%/170 分钟/5.98%/24.5 分钟/1.15%/24.4 分钟/1.14%/24.5 分钟/0.850%/24.4 分钟/0.847%/false
1,000 50,000 5 20/50.0 小时/173 分钟/6.44%/170 分钟/6.29%/24.5 分钟/1.48%/24.4 分钟/1.47%/24.5 分钟/0.850%/24.4 分钟/0.847%/false
1,000 100,000 0.5 5/100 小时/77.5 分钟/1.37%/77.1 分钟/1.37%/34.6 分钟/0.661%/34.6 分钟/0.659%/34.6 分钟/0.594%/34.6 分钟/0.593%/false
1,000 100,000 0.5 10/100 小时/77.5 分钟/1.46%/77.1 分钟/1.45%/34.6 分钟/0.744%/34.6 分钟/0.742%/34.6 分钟/0.594%/34.6 分钟/0.593%/false
1,000 100,000 0.5 20/100 小时/77.5 分钟/1.62%/77.1 分钟/1.61%/34.6 分钟/0.911%/34.6 分钟/0.907%/34.6 分钟/0.594%/34.6 分钟/0.593%/false
1,000 100,000 1 5/100 小时/110 分钟/1.91%/109 分钟/1.90%/34.6 分钟/0.661%/34.6 分钟/0.659%/34.6 分钟/0.594%/34.6 分钟/0.593%/false
1,000 100,000 1 10/100 小时/110 分钟/1.99%/109 分钟/1.98%/34.6 分钟/0.744%/34.6 分钟/0.742%/34.6 分钟/0.594%/34.6 分钟/0.593%/false
1,000 100,000 1 20/100 小时/110 分钟/2.16%/109 分钟/2.14%/34.6 分钟/0.911%/34.6 分钟/0.907%/34.6 分钟/0.594%/34.6 分钟/0.593%/false
1,000 100,000 2 5/100 小时/155 分钟/2.67%/154 分钟/2.64%/34.6 分钟/0.661%/34.6 分钟/0.659%/34.6 分钟/0.594%/34.6 分钟/0.593%/false
1,000 100,000 2 10/100 小时/155 分钟/2.75%/154 分钟/2.72%/34.6 分钟/0.744%/34.6 分钟/0.742%/34.6 分钟/0.594%/34.6 分钟/0.593%/false
1,000 100,000 2 20/100 小时/155 分钟/2.92%/154 分钟/2.88%/34.6 分钟/0.911%/34.6 分钟/0.907%/34.6 分钟/0.594%/34.6 分钟/0.593%/false
1,000 100,000 5 5/100 小时/245 分钟/4.17%/242 分钟/4.11%/34.6 分钟/0.661%/34.6 分钟/0.659%/34.6 分钟/0.594%/34.6 分钟/0.593%/false
1,000 100,000 5 10/100 小时/245 分钟/4.25%/242 分钟/4.19%/34.6 分钟/0.744%/34.6 分钟/0.742%/34.6 分钟/0.594%/34.6 分钟/0.593%/false
1,000 100,000 5 20/100 小时/245 分钟/4.42%/242 分钟/4.35%/34.6 分钟/0.911%/34.6 分钟/0.907%/34.6 分钟/0.594%/34.6 分钟/0.593%/false
3,000 30,000 0.5 5/10.0 小时/24.5 分钟/4.92%/24.2 分钟/4.82%/11.0 分钟/2.66%/10.9 分钟/2.63%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
3,000 30,000 0.5 10/10.0 小时/24.5 分钟/5.75%/24.2 分钟/5.61%/11.0 分钟/3.49%/10.9 分钟/3.44%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
3,000 30,000 0.5 20/10.0 小时/24.5 分钟/7.42%/24.2 分钟/7.17%/11.0 分钟/5.16%/10.9 分钟/5.03%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
3,000 30,000 1 5/10.0 小时/34.6 分钟/6.61%/34.0 分钟/6.45%/11.0 分钟/2.66%/10.9 分钟/2.63%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
3,000 30,000 1 10/10.0 小时/34.6 分钟/7.44%/34.0 分钟/7.22%/11.0 分钟/3.49%/10.9 分钟/3.44%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
3,000 30,000 1 20/10.0 小时/34.6 分钟/9.11%/34.0 分钟/8.76%/11.0 分钟/5.16%/10.9 分钟/5.03%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
3,000 30,000 2 5/10.0 小时/49.0 分钟/9.00%/47.7 分钟/8.71%/11.0 分钟/2.66%/10.9 分钟/2.63%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
3,000 30,000 2 10/10.0 小时/49.0 分钟/9.83%/47.7 分钟/9.47%/11.0 分钟/3.49%/10.9 分钟/3.44%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
3,000 30,000 2 20/10.0 小时/49.0 分钟/11.5%/47.7 分钟/11.0%/11.0 分钟/5.16%/10.9 分钟/5.03%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
3,000 30,000 5 5/10.0 小时/77.5 分钟/13.7%/74.2 分钟/13.1%/11.0 分钟/2.66%/10.9 分钟/2.63%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
3,000 30,000 5 10/10.0 小时/77.5 分钟/14.6%/74.2 分钟/13.8%/11.0 分钟/3.49%/10.9 分钟/3.44%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
3,000 30,000 5 20/10.0 小时/77.5 分钟/16.2%/74.2 分钟/15.2%/11.0 分钟/5.16%/10.9 分钟/5.03%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
3,000 50,000 0.5 5/16.7 小时/31.6 分钟/3.66%/31.3 分钟/3.61%/14.1 分钟/1.91%/14.1 分钟/1.90%/14.1 分钟/1.51%/14.1 分钟/1.51%/false
3,000 50,000 0.5 10/16.7 小时/31.6 分钟/4.16%/31.3 分钟/4.09%/14.1 分钟/2.41%/14.1 分钟/2.39%/14.1 分钟/1.51%/14.1 分钟/1.51%/false
3,000 50,000 0.5 20/16.7 小时/31.6 分钟/5.16%/31.3 分钟/5.05%/14.1 分钟/3.41%/14.1 分钟/3.36%/14.1 分钟/1.51%/14.1 分钟/1.51%/false
3,000 50,000 1 5/16.7 小时/44.7 分钟/4.97%/44.1 分钟/4.88%/14.1 分钟/1.91%/14.1 分钟/1.90%/14.1 分钟/1.51%/14.1 分钟/1.51%/false
3,000 50,000 1 10/16.7 小时/44.7 分钟/5.47%/44.1 分钟/5.36%/14.1 分钟/2.41%/14.1 分钟/2.39%/14.1 分钟/1.51%/14.1 分钟/1.51%/false
3,000 50,000 1 20/16.7 小时/44.7 分钟/6.47%/44.1 分钟/6.30%/14.1 分钟/3.41%/14.1 分钟/3.36%/14.1 分钟/1.51%/14.1 分钟/1.51%/false
3,000 50,000 2 5/16.7 小时/63.2 分钟/6.82%/61.9 分钟/6.66%/14.1 分钟/1.91%/14.1 分钟/1.90%/14.1 分钟/1.51%/14.1 分钟/1.51%/false
3,000 50,000 2 10/16.7 小时/63.2 分钟/7.32%/61.9 分钟/7.13%/14.1 分钟/2.41%/14.1 分钟/2.39%/14.1 分钟/1.51%/14.1 分钟/1.51%/false
3,000 50,000 2 20/16.7 小时/63.2 分钟/8.32%/61.9 分钟/8.05%/14.1 分钟/3.41%/14.1 分钟/3.36%/14.1 分钟/1.51%/14.1 分钟/1.51%/false
3,000 50,000 5 5/16.7 小时/100 分钟/10.5%/96.7 分钟/10.1%/14.1 分钟/1.91%/14.1 分钟/1.90%/14.1 分钟/1.51%/14.1 分钟/1.51%/false
3,000 50,000 5 10/16.7 小时/100 分钟/11.0%/96.7 分钟/10.6%/14.1 分钟/2.41%/14.1 分钟/2.39%/14.1 分钟/1.51%/14.1 分钟/1.51%/false
3,000 50,000 5 20/16.7 小时/100 分钟/12.0%/96.7 分钟/11.5%/14.1 分钟/3.41%/14.1 分钟/3.36%/14.1 分钟/1.51%/14.1 分钟/1.51%/false
3,000 100,000 0.5 5/33.3 小时/44.7 分钟/2.49%/44.4 分钟/2.46%/20.0 分钟/1.25%/19.9 分钟/1.24%/20.0 分钟/1.05%/19.9 分钟/1.05%/false
3,000 100,000 0.5 10/33.3 小时/44.7 分钟/2.74%/44.4 分钟/2.71%/20.0 分钟/1.50%/19.9 分钟/1.49%/20.0 分钟/1.05%/19.9 分钟/1.05%/false
3,000 100,000 0.5 20/33.3 小时/44.7 分钟/3.24%/44.4 分钟/3.19%/20.0 分钟/2.00%/19.9 分钟/1.98%/20.0 分钟/1.05%/19.9 分钟/1.05%/false
3,000 100,000 1 5/33.3 小时/63.2 分钟/3.41%/62.6 分钟/3.37%/20.0 分钟/1.25%/19.9 分钟/1.24%/20.0 分钟/1.05%/19.9 分钟/1.05%/false
3,000 100,000 1 10/33.3 小时/63.2 分钟/3.66%/62.6 分钟/3.61%/20.0 分钟/1.50%/19.9 分钟/1.49%/20.0 分钟/1.05%/19.9 分钟/1.05%/false
3,000 100,000 1 20/33.3 小时/63.2 分钟/4.16%/62.6 分钟/4.09%/20.0 分钟/2.00%/19.9 分钟/1.98%/20.0 分钟/1.05%/19.9 分钟/1.05%/false
3,000 100,000 2 5/33.3 小时/89.4 分钟/4.72%/88.1 分钟/4.64%/20.0 分钟/1.25%/19.9 分钟/1.24%/20.0 分钟/1.05%/19.9 分钟/1.05%/false
3,000 100,000 2 10/33.3 小时/89.4 分钟/4.97%/88.1 分钟/4.88%/20.0 分钟/1.50%/19.9 分钟/1.49%/20.0 分钟/1.05%/19.9 分钟/1.05%/false
3,000 100,000 2 20/33.3 小时/89.4 分钟/5.47%/88.1 分钟/5.36%/20.0 分钟/2.00%/19.9 分钟/1.98%/20.0 分钟/1.05%/19.9 分钟/1.05%/false
3,000 100,000 5 5/33.3 小时/141 分钟/7.32%/138 分钟/7.14%/20.0 分钟/1.25%/19.9 分钟/1.24%/20.0 分钟/1.05%/19.9 分钟/1.05%/false
3,000 100,000 5 10/33.3 小时/141 分钟/7.57%/138 分钟/7.37%/20.0 分钟/1.50%/19.9 分钟/1.49%/20.0 分钟/1.05%/19.9 分钟/1.05%/false
3,000 100,000 5 20/33.3 小时/141 分钟/8.07%/138 分钟/7.83%/20.0 分钟/2.00%/19.9 分钟/1.98%/20.0 分钟/1.05%/19.9 分钟/1.05%/false
10,000 30,000 0.5 5/3.00 小时/13.4 分钟/10.2%/13.1 分钟/9.81%/6.00 分钟/6.11%/5.93 分钟/5.95%/6.00 分钟/3.89%/5.93 分钟/3.83%/false
10,000 30,000 0.5 10/3.00 小时/13.4 分钟/13.0%/13.1 分钟/12.3%/6.00 分钟/8.89%/5.93 分钟/8.52%/6.00 分钟/3.89%/5.93 分钟/3.83%/false
10,000 30,000 0.5 20/3.00 小时/13.4 分钟/18.6%/13.1 分钟/17.0%/6.00 分钟/14.4%/5.93 分钟/13.5%/6.00 分钟/3.89%/5.93 分钟/3.83%/false
10,000 30,000 1 5/3.00 小时/19.0 分钟/13.3%/18.3 分钟/12.6%/6.00 分钟/6.11%/5.93 分钟/5.95%/6.00 分钟/3.89%/5.93 分钟/3.83%/false
10,000 30,000 1 10/3.00 小时/19.0 分钟/16.1%/18.3 分钟/15.0%/6.00 分钟/8.89%/5.93 分钟/8.52%/6.00 分钟/3.89%/5.93 分钟/3.83%/false
10,000 30,000 1 20/3.00 小时/19.0 分钟/21.7%/18.3 分钟/19.6%/6.00 分钟/14.4%/5.93 分钟/13.5%/6.00 分钟/3.89%/5.93 分钟/3.83%/false
10,000 30,000 2 5/3.00 小时/26.8 分钟/17.7%/25.5 分钟/16.5%/6.00 分钟/6.11%/5.93 分钟/5.95%/6.00 分钟/3.89%/5.93 分钟/3.83%/false
10,000 30,000 2 10/3.00 小时/26.8 分钟/20.5%/25.5 分钟/18.8%/6.00 分钟/8.89%/5.93 分钟/8.52%/6.00 分钟/3.89%/5.93 分钟/3.83%/false
10,000 30,000 2 20/3.00 小时/26.8 分钟/26.0%/25.5 分钟/23.2%/6.00 分钟/14.4%/5.93 分钟/13.5%/6.00 分钟/3.89%/5.93 分钟/3.83%/false
10,000 30,000 5 5/3.00 小时/42.4 分钟/26.3%/39.2 分钟/23.9%/6.00 分钟/6.11%/5.93 分钟/5.95%/6.00 分钟/3.89%/5.93 分钟/3.83%/false
10,000 30,000 5 10/3.00 小时/42.4 分钟/29.1%/39.2 分钟/26.0%/6.00 分钟/8.89%/5.93 分钟/8.52%/6.00 分钟/3.89%/5.93 分钟/3.83%/false
10,000 30,000 5 20/3.00 小时/42.4 分钟/34.7%/39.2 分钟/30.0%/6.00 分钟/14.4%/5.93 分钟/13.5%/6.00 分钟/3.89%/5.93 分钟/3.83%/false
10,000 50,000 0.5 5/5.00 小时/17.3 分钟/7.44%/17.0 分钟/7.22%/7.75 分钟/4.25%/7.68 分钟/4.17%/7.75 分钟/2.92%/7.68 分钟/2.88%/false
10,000 50,000 0.5 10/5.00 小时/17.3 分钟/9.11%/17.0 分钟/8.76%/7.75 分钟/5.92%/7.68 分钟/5.75%/7.75 分钟/2.92%/7.68 分钟/2.88%/false
10,000 50,000 0.5 20/5.00 小时/17.3 分钟/12.4%/17.0 分钟/11.7%/7.75 分钟/9.25%/7.68 分钟/8.84%/7.75 分钟/2.92%/7.68 分钟/2.88%/false
10,000 50,000 1 5/5.00 小时/24.5 分钟/9.83%/23.8 分钟/9.47%/7.75 分钟/4.25%/7.68 分钟/4.17%/7.75 分钟/2.92%/7.68 分钟/2.88%/false
10,000 50,000 1 10/5.00 小时/24.5 分钟/11.5%/23.8 分钟/11.0%/7.75 分钟/5.92%/7.68 分钟/5.75%/7.75 分钟/2.92%/7.68 分钟/2.88%/false
10,000 50,000 1 20/5.00 小时/24.5 分钟/14.8%/23.8 分钟/13.9%/7.75 分钟/9.25%/7.68 分钟/8.84%/7.75 分钟/2.92%/7.68 分钟/2.88%/false
10,000 50,000 2 5/5.00 小时/34.6 分钟/13.2%/33.3 分钟/12.6%/7.75 分钟/4.25%/7.68 分钟/4.17%/7.75 分钟/2.92%/7.68 分钟/2.88%/false
10,000 50,000 2 10/5.00 小时/34.6 分钟/14.9%/33.3 分钟/14.0%/7.75 分钟/5.92%/7.68 分钟/5.75%/7.75 分钟/2.92%/7.68 分钟/2.88%/false
10,000 50,000 2 20/5.00 小时/34.6 分钟/18.2%/33.3 分钟/16.8%/7.75 分钟/9.25%/7.68 分钟/8.84%/7.75 分钟/2.92%/7.68 分钟/2.88%/false
10,000 50,000 5 5/5.00 小时/54.8 分钟/19.9%/51.5 分钟/18.5%/7.75 分钟/4.25%/7.68 分钟/4.17%/7.75 分钟/2.92%/7.68 分钟/2.88%/false
10,000 50,000 5 10/5.00 小时/54.8 分钟/21.6%/51.5 分钟/19.9%/7.75 分钟/5.92%/7.68 分钟/5.75%/7.75 分钟/2.92%/7.68 分钟/2.88%/false
10,000 50,000 5 20/5.00 小时/54.8 分钟/24.9%/51.5 分钟/22.5%/7.75 分钟/9.25%/7.68 分钟/8.84%/7.75 分钟/2.92%/7.68 分钟/2.88%/false
10,000 100,000 0.5 5/10.0 小时/24.5 分钟/4.92%/24.2 分钟/4.82%/11.0 分钟/2.66%/10.9 分钟/2.63%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
10,000 100,000 0.5 10/10.0 小时/24.5 分钟/5.75%/24.2 分钟/5.61%/11.0 分钟/3.49%/10.9 分钟/3.44%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
10,000 100,000 0.5 20/10.0 小时/24.5 分钟/7.42%/24.2 分钟/7.17%/11.0 分钟/5.16%/10.9 分钟/5.03%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
10,000 100,000 1 5/10.0 小时/34.6 分钟/6.61%/34.0 分钟/6.45%/11.0 分钟/2.66%/10.9 分钟/2.63%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
10,000 100,000 1 10/10.0 小时/34.6 分钟/7.44%/34.0 分钟/7.22%/11.0 分钟/3.49%/10.9 分钟/3.44%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
10,000 100,000 1 20/10.0 小时/34.6 分钟/9.11%/34.0 分钟/8.76%/11.0 分钟/5.16%/10.9 分钟/5.03%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
10,000 100,000 2 5/10.0 小时/49.0 分钟/9.00%/47.7 分钟/8.71%/11.0 分钟/2.66%/10.9 分钟/2.63%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
10,000 100,000 2 10/10.0 小时/49.0 分钟/9.83%/47.7 分钟/9.47%/11.0 分钟/3.49%/10.9 分钟/3.44%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
10,000 100,000 2 20/10.0 小时/49.0 分钟/11.5%/47.7 分钟/11.0%/11.0 分钟/5.16%/10.9 分钟/5.03%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
10,000 100,000 5 5/10.0 小时/77.5 分钟/13.7%/74.2 分钟/13.1%/11.0 分钟/2.66%/10.9 分钟/2.63%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
10,000 100,000 5 10/10.0 小时/77.5 分钟/14.6%/74.2 分钟/13.8%/11.0 分钟/3.49%/10.9 分钟/3.44%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
10,000 100,000 5 20/10.0 小时/77.5 分钟/16.2%/74.2 分钟/15.2%/11.0 分钟/5.16%/10.9 分钟/5.03%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
30,000 30,000 0.5 5/1.00 小时/7.75 分钟/21.2%/7.42 分钟/19.4%/3.46 分钟/14.1%/3.40 分钟/13.2%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
30,000 30,000 0.5 10/1.00 小时/7.75 分钟/29.6%/7.42 分钟/25.8%/3.46 分钟/22.4%/3.40 分钟/20.1%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
30,000 30,000 0.5 20/1.00 小时/7.75 分钟/46.2%/7.42 分钟/37.2%/3.46 分钟/39.1%/3.40 分钟/32.4%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
30,000 30,000 1 5/1.00 小时/11.0 分钟/26.6%/10.3 分钟/23.8%/3.46 分钟/14.1%/3.40 分钟/13.2%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
30,000 30,000 1 10/1.00 小时/11.0 分钟/34.9%/10.3 分钟/29.9%/3.46 分钟/22.4%/3.40 分钟/20.1%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
30,000 30,000 1 20/1.00 小时/11.0 分钟/51.6%/10.3 分钟/40.6%/3.46 分钟/39.1%/3.40 分钟/32.4%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
30,000 30,000 2 5/1.00 小时/15.5 分钟/34.2%/14.2 分钟/29.8%/3.46 分钟/14.1%/3.40 分钟/13.2%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
30,000 30,000 2 10/1.00 小时/15.5 分钟/42.5%/14.2 分钟/35.4%/3.46 分钟/22.4%/3.40 分钟/20.1%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
30,000 30,000 2 20/1.00 小时/15.5 分钟/59.2%/14.2 分钟/45.3%/3.46 分钟/39.1%/3.40 分钟/32.4%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
30,000 30,000 5 5/1.00 小时/24.5 分钟/49.2%/21.3 分钟/40.6%/3.46 分钟/14.1%/5.00 分钟/13.6%/3.46 分钟/7.44%/3.40 分钟/7.22%/true
30,000 30,000 5 10/1.00 小时/24.5 分钟/57.5%/21.3 分钟/45.4%/3.46 分钟/22.4%/5.00 分钟/20.5%/3.46 分钟/7.44%/3.40 分钟/7.22%/true
30,000 30,000 5 20/1.00 小时/24.5 分钟/74.2%/21.3 分钟/53.8%/3.46 分钟/39.1%/5.00 分钟/32.7%/3.46 分钟/7.44%/3.40 分钟/7.22%/true
30,000 50,000 0.5 5/1.67 小时/10.0 分钟/15.0%/9.67 分钟/14.1%/4.47 分钟/9.47%/4.41 分钟/9.07%/4.47 分钟/5.47%/4.41 分钟/5.36%/false
30,000 50,000 0.5 10/1.67 小时/10.0 分钟/20.0%/9.67 分钟/18.3%/4.47 分钟/14.5%/4.41 分钟/13.5%/4.47 分钟/5.47%/4.41 分钟/5.36%/false
30,000 50,000 0.5 20/1.67 小时/10.0 分钟/30.0%/9.67 分钟/26.0%/4.47 分钟/24.5%/4.41 分钟/21.7%/4.47 分钟/5.47%/4.41 分钟/5.36%/false
30,000 50,000 1 5/1.67 小时/14.1 分钟/19.1%/13.5 分钟/17.7%/4.47 分钟/9.47%/4.41 分钟/9.07%/4.47 分钟/5.47%/4.41 分钟/5.36%/false
30,000 50,000 1 10/1.67 小时/14.1 分钟/24.1%/13.5 分钟/21.7%/4.47 分钟/14.5%/4.41 分钟/13.5%/4.47 分钟/5.47%/4.41 分钟/5.36%/false
30,000 50,000 1 20/1.67 小时/14.1 分钟/34.1%/13.5 分钟/29.2%/4.47 分钟/24.5%/4.41 分钟/21.7%/4.47 分钟/5.47%/4.41 分钟/5.36%/false
30,000 50,000 2 5/1.67 小时/20.0 分钟/25.0%/18.7 分钟/22.7%/4.47 分钟/9.47%/4.41 分钟/9.07%/4.47 分钟/5.47%/4.41 分钟/5.36%/false
30,000 50,000 2 10/1.67 小时/20.0 分钟/30.0%/18.7 分钟/26.4%/4.47 分钟/14.5%/4.41 分钟/13.5%/4.47 分钟/5.47%/4.41 分钟/5.36%/false
30,000 50,000 2 20/1.67 小时/20.0 分钟/40.0%/18.7 分钟/33.4%/4.47 分钟/24.5%/4.41 分钟/21.7%/4.47 分钟/5.47%/4.41 分钟/5.36%/false
30,000 50,000 5 5/1.67 小时/31.6 分钟/36.6%/28.4 分钟/31.9%/4.47 分钟/9.47%/5.00 分钟/9.10%/4.47 分钟/5.47%/4.41 分钟/5.36%/true
30,000 50,000 5 10/1.67 小时/31.6 分钟/41.6%/28.4 分钟/35.2%/4.47 分钟/14.5%/5.00 分钟/13.5%/4.47 分钟/5.47%/4.41 分钟/5.36%/true
30,000 50,000 5 20/1.67 小时/31.6 分钟/51.6%/28.4 分钟/41.4%/4.47 分钟/24.5%/5.00 分钟/21.8%/4.47 分钟/5.47%/4.41 分钟/5.36%/true
30,000 100,000 0.5 5/3.33 小时/14.1 分钟/9.57%/13.8 分钟/9.20%/6.32 分钟/5.66%/6.26 分钟/5.52%/6.32 分钟/3.66%/6.26 分钟/3.61%/false
30,000 100,000 0.5 10/3.33 小时/14.1 分钟/12.1%/13.8 分钟/11.4%/6.32 分钟/8.16%/6.26 分钟/7.85%/6.32 分钟/3.66%/6.26 分钟/3.61%/false
30,000 100,000 0.5 20/3.33 小时/14.1 分钟/17.1%/13.8 分钟/15.8%/6.32 分钟/13.2%/6.26 分钟/12.3%/6.32 分钟/3.66%/6.26 分钟/3.61%/false
30,000 100,000 1 5/3.33 小时/20.0 分钟/12.5%/19.3 分钟/11.9%/6.32 分钟/5.66%/6.26 分钟/5.52%/6.32 分钟/3.66%/6.26 分钟/3.61%/false
30,000 100,000 1 10/3.33 小时/20.0 分钟/15.0%/19.3 分钟/14.1%/6.32 分钟/8.16%/6.26 分钟/7.85%/6.32 分钟/3.66%/6.26 分钟/3.61%/false
30,000 100,000 1 20/3.33 小时/20.0 分钟/20.0%/19.3 分钟/18.3%/6.32 分钟/13.2%/6.26 分钟/12.3%/6.32 分钟/3.66%/6.26 分钟/3.61%/false
30,000 100,000 2 5/3.33 小时/28.3 分钟/16.6%/27.0 分钟/15.6%/6.32 分钟/5.66%/6.26 分钟/5.52%/6.32 分钟/3.66%/6.26 分钟/3.61%/false
30,000 100,000 2 10/3.33 小时/28.3 分钟/19.1%/27.0 分钟/17.7%/6.32 分钟/8.16%/6.26 分钟/7.85%/6.32 分钟/3.66%/6.26 分钟/3.61%/false
30,000 100,000 2 20/3.33 小时/28.3 分钟/24.1%/27.0 分钟/21.7%/6.32 分钟/13.2%/6.26 分钟/12.3%/6.32 分钟/3.66%/6.26 分钟/3.61%/false
30,000 100,000 5 5/3.33 小时/44.7 分钟/24.9%/41.5 分钟/22.7%/6.32 分钟/5.66%/6.26 分钟/5.52%/6.32 分钟/3.66%/6.26 分钟/3.61%/false
30,000 100,000 5 10/3.33 小时/44.7 分钟/27.4%/41.5 分钟/24.6%/6.32 分钟/8.16%/6.26 分钟/7.85%/6.32 分钟/3.66%/6.26 分钟/3.61%/false
30,000 100,000 5 20/3.33 小时/44.7 分钟/32.4%/41.5 分钟/28.3%/6.32 分钟/13.2%/6.26 分钟/12.3%/6.32 分钟/3.66%/6.26 分钟/3.61%/false
100,000 30,000 0.5 5/18.0 分钟/4.24 分钟/51.3%/3.92 分钟/40.7%/1.90 分钟/38.3%/1.83 分钟/32.0%/1.90 分钟/16.1%/1.83 分钟/15.0%/false
100,000 30,000 0.5 10/18.0 分钟/4.24 分钟/79.1%/3.92 分钟/55.1%/1.90 分钟/66.1%/1.83 分钟/48.5%/1.90 分钟/16.1%/1.83 分钟/15.0%/false
100,000 30,000 0.5 20/18.0 分钟/4.24 分钟/135%/3.92 分钟/74.2%/1.90 分钟/122%/1.83 分钟/70.4%/1.90 分钟/16.1%/1.83 分钟/15.0%/false
100,000 30,000 1 5/18.0 分钟/6.00 分钟/61.1%/5.35 分钟/46.8%/1.90 分钟/38.3%/1.83 分钟/32.0%/1.90 分钟/16.1%/1.83 分钟/15.0%/false
100,000 30,000 1 10/18.0 分钟/6.00 分钟/88.9%/5.35 分钟/59.7%/1.90 分钟/66.1%/1.83 分钟/48.5%/1.90 分钟/16.1%/1.83 分钟/15.0%/false
100,000 30,000 1 20/18.0 分钟/6.00 分钟/144%/5.35 分钟/76.9%/1.90 分钟/122%/1.83 分钟/70.4%/1.90 分钟/16.1%/1.83 分钟/15.0%/false
100,000 30,000 2 5/18.0 分钟/8.49 分钟/74.9%/7.21 分钟/54.6%/1.90 分钟/38.3%/2.00 分钟/32.0%/1.90 分钟/16.1%/1.83 分钟/15.0%/true
100,000 30,000 2 10/18.0 分钟/8.49 分钟/103%/7.21 分钟/65.6%/1.90 分钟/66.1%/2.00 分钟/48.5%/1.90 分钟/16.1%/1.83 分钟/15.0%/true
100,000 30,000 2 20/18.0 分钟/8.49 分钟/158%/7.21 分钟/80.3%/1.90 分钟/122%/2.00 分钟/70.4%/1.90 分钟/16.1%/1.83 分钟/15.0%/true
100,000 30,000 5 5/18.0 分钟/13.4 分钟/102%/10.3 分钟/67.6%/1.90 分钟/38.3%/5.00 分钟/35.8%/1.90 分钟/16.1%/1.83 分钟/15.0%/true
100,000 30,000 5 10/18.0 分钟/13.4 分钟/130%/10.3 分钟/75.5%/1.90 分钟/66.1%/5.00 分钟/51.3%/1.90 分钟/16.1%/1.83 分钟/15.0%/true
100,000 30,000 5 20/18.0 分钟/13.4 分钟/186%/10.3 分钟/85.9%/1.90 分钟/122%/5.00 分钟/72.1%/1.90 分钟/16.1%/1.83 分钟/15.0%/true
100,000 50,000 0.5 5/30.0 分钟/5.48 分钟/34.9%/5.15 分钟/29.9%/2.45 分钟/24.8%/2.38 分钟/22.1%/2.45 分钟/11.5%/2.38 分钟/11.0%/false
100,000 50,000 0.5 10/30.0 分钟/5.48 分钟/51.6%/5.15 分钟/40.6%/2.45 分钟/41.5%/2.38 分钟/34.0%/2.45 分钟/11.5%/2.38 分钟/11.0%/false
100,000 50,000 0.5 20/30.0 分钟/5.48 分钟/84.9%/5.15 分钟/57.5%/2.45 分钟/74.8%/2.38 分钟/52.7%/2.45 分钟/11.5%/2.38 分钟/11.0%/false
100,000 50,000 1 5/30.0 分钟/7.75 分钟/42.5%/7.09 分钟/35.4%/2.45 分钟/24.8%/2.38 分钟/22.1%/2.45 分钟/11.5%/2.38 分钟/11.0%/false
100,000 50,000 1 10/30.0 分钟/7.75 分钟/59.2%/7.09 分钟/45.3%/2.45 分钟/41.5%/2.38 分钟/34.0%/2.45 分钟/11.5%/2.38 分钟/11.0%/false
100,000 50,000 1 20/30.0 分钟/7.75 分钟/92.5%/7.09 分钟/60.8%/2.45 分钟/74.8%/2.38 分钟/52.7%/2.45 分钟/11.5%/2.38 分钟/11.0%/false
100,000 50,000 2 5/30.0 分钟/11.0 分钟/53.2%/9.66 分钟/42.6%/2.45 分钟/24.8%/2.38 分钟/22.1%/2.45 分钟/11.5%/2.38 分钟/11.0%/false
100,000 50,000 2 10/30.0 分钟/11.0 分钟/69.8%/9.66 分钟/51.4%/2.45 分钟/41.5%/2.38 分钟/34.0%/2.45 分钟/11.5%/2.38 分钟/11.0%/false
100,000 50,000 2 20/30.0 分钟/11.0 分钟/103%/9.66 分钟/65.2%/2.45 分钟/74.8%/2.38 分钟/52.7%/2.45 分钟/11.5%/2.38 分钟/11.0%/false
100,000 50,000 5 5/30.0 分钟/17.3 分钟/74.4%/14.2 分钟/55.3%/2.45 分钟/24.8%/5.00 分钟/23.9%/2.45 分钟/11.5%/2.38 分钟/11.0%/true
100,000 50,000 5 10/30.0 分钟/17.3 分钟/91.1%/14.2 分钟/62.2%/2.45 分钟/41.5%/5.00 分钟/35.6%/2.45 分钟/11.5%/2.38 分钟/11.0%/true
100,000 50,000 5 20/30.0 分钟/17.3 分钟/124%/14.2 分钟/72.9%/2.45 分钟/74.8%/5.00 分钟/53.8%/2.45 分钟/11.5%/2.38 分钟/11.0%/true
100,000 100,000 0.5 5/1.00 小时/7.75 分钟/21.2%/7.42 分钟/19.4%/3.46 分钟/14.1%/3.40 分钟/13.2%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
100,000 100,000 0.5 10/1.00 小时/7.75 分钟/29.6%/7.42 分钟/25.8%/3.46 分钟/22.4%/3.40 分钟/20.1%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
100,000 100,000 0.5 20/1.00 小时/7.75 分钟/46.2%/7.42 分钟/37.2%/3.46 分钟/39.1%/3.40 分钟/32.4%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
100,000 100,000 1 5/1.00 小时/11.0 分钟/26.6%/10.3 分钟/23.8%/3.46 分钟/14.1%/3.40 分钟/13.2%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
100,000 100,000 1 10/1.00 小时/11.0 分钟/34.9%/10.3 分钟/29.9%/3.46 分钟/22.4%/3.40 分钟/20.1%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
100,000 100,000 1 20/1.00 小时/11.0 分钟/51.6%/10.3 分钟/40.6%/3.46 分钟/39.1%/3.40 分钟/32.4%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
100,000 100,000 2 5/1.00 小时/15.5 分钟/34.2%/14.2 分钟/29.8%/3.46 分钟/14.1%/3.40 分钟/13.2%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
100,000 100,000 2 10/1.00 小时/15.5 分钟/42.5%/14.2 分钟/35.4%/3.46 分钟/22.4%/3.40 分钟/20.1%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
100,000 100,000 2 20/1.00 小时/15.5 分钟/59.2%/14.2 分钟/45.3%/3.46 分钟/39.1%/3.40 分钟/32.4%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
100,000 100,000 5 5/1.00 小时/24.5 分钟/49.2%/21.3 分钟/40.6%/3.46 分钟/14.1%/5.00 分钟/13.6%/3.46 分钟/7.44%/3.40 分钟/7.22%/true
100,000 100,000 5 10/1.00 小时/24.5 分钟/57.5%/21.3 分钟/45.4%/3.46 分钟/22.4%/5.00 分钟/20.5%/3.46 分钟/7.44%/3.40 分钟/7.22%/true
100,000 100,000 5 20/1.00 小时/24.5 分钟/74.2%/21.3 分钟/53.8%/3.46 分钟/39.1%/5.00 分钟/32.7%/3.46 分钟/7.44%/3.40 分钟/7.22%/true'''.split('\n')
FIELDS = ['mtbf'] + [f'{k}{x}' for k in ('sync', 'async', 'mem') for x in ('Young', 'First', 'Best', 'Lost')] + ['bound']


def test_figure_settings_and_table_match_the_typescript():
    assert (FIG_NS, FIG_M1S, FIG_DELTAS, FIG_RESTARTS, FIG_STALL, FIG_RESTART_MEM, FIG_KEYS) == (
        [1000, 3000, 10000, 30000, 100000], [30000, 50000, 100000], [0.5, 1, 2, 5], [5, 10, 20], 0.1, 1, ['sync', 'async', 'mem'])
    lines = []
    for st in SETTINGS:
        r = figure_readouts(*st)
        lines.append(f"{r['n']} {r['m1']} {r['d']} {r['r']}/" + '/'.join(r[k] for k in FIELDS).replace(NB, ' '))
    assert lines == TABLE
    assert len(TABLE) == 180 and sum(x.endswith('/true') for x in TABLE) == 18
    # 这张表和设定就是 TypeScript 那边的：读单元测试里的 TABLE 和 lib 导出的常数
    unit = (ROOT / 'tests/unit/ckpt-interval.test.tsx').read_text(encoding='utf-8')
    assert re.search(r"const TABLE = `([^`]*)`\.split\('\\n'\);", unit).group(1).split('\n') == TABLE
    lib = (ROOT / 'src/lib/ckpt-interval.ts').read_text(encoding='utf-8')
    for const in ('CK_NS: readonly number[] = [1000, 3000, 10000, 30000, 100000];', 'CK_M1S: readonly number[] = [30000, 50000, 100000];',
                  'CK_DELTAS: readonly number[] = [0.5, 1, 2, 5];', 'CK_RESTARTS: readonly number[] = [5, 10, 20];', 'CK_STALL = 0.1;', 'CK_RESTART_MEM = 1;',
                  "CK_KEYS: readonly CkKey[] = ['sync', 'async', 'mem'];"):
        assert f'export const {const}' in lib, const
    assert figure_readouts(2, 0, 1, 1) == {
        'n': '10,000', 'm1': '30,000', 'd': '1', 'r': '10', 'mtbf': f'3.00{NB}小时',
        'syncYoung': f'19.0{NB}分钟', 'syncFirst': '16.1%', 'syncBest': f'18.3{NB}分钟', 'syncLost': '15.0%',
        'asyncYoung': f'6.00{NB}分钟', 'asyncFirst': '8.89%', 'asyncBest': f'5.93{NB}分钟', 'asyncLost': '8.52%',
        'memYoung': f'6.00{NB}分钟', 'memFirst': '3.89%', 'memBest': f'5.93{NB}分钟', 'memLost': '3.83%', 'bound': 'false'}


def _mid_dist(x):
    """三位有效数字时 x 的精确值离四舍五入的中点有多远（以最后一位为单位）"""
    q = Fraction(x) / Fraction(10) ** (decimal.Decimal(x).adjusted() - 2)
    return abs(q - math.floor(q) - Fraction(1, 2))


def test_no_readout_sits_near_a_rounding_midpoint():
    # 每个读数（M，每种保存方式的 τ*、一阶估、最低点、损失）按 toPrecision(3) 打印；离中点最近的是 0.0063 个末位，两边的 libm 差几个末位也打印得一样
    worst = Fraction(1)
    for st in SETTINGS:
        m, d, r = _setting(*st)
        xs = [m if m < 60 else m / 60]
        for k in FIG_KEYS:
            s = figure_save(k, d, r)
            y = young_interval(s['stall'], m)
            b = best_interval(m, s['stall'], s['write'])
            xs += [y, 100 * waste_first_order(y, s['stall'], m, s['restart']), b, 100 * lost_share(b, m, s['stall'], s['restart'], s['write'])]
        worst = min(worst, *(_mid_dist(x) for x in xs))
    assert f'{float(worst):.4f}' == '0.0063'
    assert worst > Fraction(1, 1000)


def test_figure_twins_have_the_same_guards_and_messages():
    assert figure_save('sync', 2, 20) == {'stall': 2, 'restart': 20, 'write': 0}
    assert figure_save('async', 2, 20) == {'stall': 0.1, 'restart': 20, 'write': 2}
    assert figure_save('mem', 2, 20) == {'stall': 0.1, 'restart': 1, 'write': 0}
    assert figure_save('sync', 5e-324, 0) == {'stall': 5e-324, 'restart': 0, 'write': 0}
    with pytest.raises(ValueError, match='^the way to save is sync, async or mem, got fast$'):
        figure_save('fast', 1, 10)
    for bad in BAD_POS:
        with pytest.raises(ValueError, match=f'^the save time δ must be a positive finite number, got {_js(bad)}$'):
            figure_save('sync', bad, 10)
    for bad in (-1e-9, float('nan'), float('inf')):
        with pytest.raises(ValueError, match=f'^the restart time R must be a non-negative finite number, got {_js(bad)}$'):
            figure_save('mem', 1, bad)
    assert [figure_min(x) for x in (0.01, 1, 5.93, 18.3129, 999.4)] == [f'0.0100{NB}分钟', f'1.00{NB}分钟', f'5.93{NB}分钟', f'18.3{NB}分钟', f'999{NB}分钟']
    # 正好在中点时和 toPrecision 一样取大的（1.125、10.25 在二进制里是精确的），进位到下一个 10 的幂时少留一位小数：node 给出 1.13、10.3、10.0
    assert [figure_min(x) for x in (1.125, 10.25, 9.9951)] == [f'1.13{NB}分钟', f'10.3{NB}分钟', f'10.0{NB}分钟']
    for bad in (0.0099, 999.5, 1000, float('nan'), -1, float('inf'), True):
        with pytest.raises(ValueError, match=rf'^a time in \[0.01, 999.5\) minutes, got {_js(bad)}$'):
            figure_min(bad)
    assert [figure_pct(x) for x in (0.00001, 0.0593, 0.15, 1.3, 9.9949)] == ['0.00100%', '5.93%', '15.0%', '130%', '999%']
    for bad in (0.0000099, 9.996, 10, float('nan'), -0.1, float('inf'), True):
        with pytest.raises(ValueError, match=rf'^a share whose percentage is in \[0.001, 999.5\), got {_js(bad)}$'):
            figure_pct(bad)
    assert [figure_mtbf(x) for x in (1, 18, 59.9, 60, 180, 6000, 59969)] == [
        f'1.00{NB}分钟', f'18.0{NB}分钟', f'59.9{NB}分钟', f'1.00{NB}小时', f'3.00{NB}小时', f'100{NB}小时', f'999{NB}小时']
    for bad in (0.99, 59970, float('nan'), -1, float('inf'), True):
        with pytest.raises(ValueError, match=rf'^a mean time between failures in \[1, 59970\) minutes, got {_js(bad)}$'):
            figure_mtbf(bad)
    assert [figure_int(x) for x in (0, 999, 1000, 10000, 100000, 1234567, 2**53 - 1)] == ['0', '999', '1,000', '10,000', '100,000', '1,234,567', '9,007,199,254,740,991']
    for bad in (-1, 1.5, float('nan'), 2**53, True):
        with pytest.raises(ValueError, match=f'^a non-negative safe integer, got {_js(bad)}$'):
            figure_int(bad)
    for what, top, pos in (('GPU', 4, 0), ('failure-interval', 2, 1), ('save-time', 3, 2), ('restart', 2, 3)):
        for bad in (-1, top + 1, 0.5, float('nan'), True):
            args = [2, 0, 1, 1]
            args[pos] = bad
            with pytest.raises(ValueError, match=rf'^the {what} slider is an integer in \[0, {top}\], got {_js(bad)}$'):
                figure_readouts(*args)
        args = [2, 0, 1, 1]
        args[pos] = top
        assert figure_readouts(*args)['bound'] in ('true', 'false')
    assert figure_readouts(4, 0, 3, 1)['bound'] == 'true' and figure_readouts(4, 0, 3, 1)['asyncBest'] == f'5.00{NB}分钟'
    # 上面每一句错误信息在 src/lib/ckpt-interval.ts 里也是这样写的（数换成 TypeScript 的插值）
    lib = (ROOT / 'src/lib/ckpt-interval.ts').read_text(encoding='utf-8')
    for msg in ('the way to save is sync, async or mem, got ${key}', '${name} must be a positive finite number, got ${x}', '${name} must be a non-negative finite number, got ${x}',
                'the GPU count N must be a positive integer, got ${n}', "'the per-GPU mean time between failures'", "'the save time δ'", "'the mean time between failures M'",
                "'the interval τ'", "'the restart time R'", "'the stall'", "'the write time'",
                'an async save needs the interval τ to be at least the write time, got τ = ${tau}, write = ${write}',
                'a time in [0.01, 999.5) minutes, got ${t}', 'a share whose percentage is in [0.001, 999.5), got ${r}',
                'a mean time between failures in [1, 59970) minutes, got ${minutes}', 'a non-negative safe integer, got ${n}',
                'the GPU slider is an integer in [0, 4], got ${ni}', 'the failure-interval slider is an integer in [0, 2], got ${mi}',
                'the save-time slider is an integer in [0, 3], got ${di}', 'the restart slider is an integer in [0, 2], got ${ri}'):
        assert msg in lib, msg


def test_the_code_lines_linked_to_the_figure():
    # 本页「手撕」一节的代码（@region:main）里，图的三个 key 各亮哪几行：sync 是停顿进来的那一行，mem 是重启那一行，async 是 τ ≥ 写一次的两行
    src = (ROOT / 'solutions/distributed/fault_tolerance.py').read_text(encoding='utf-8')
    main = src[src.index('# @region:main'):src.index('# @endregion')]
    hl = {k: [ln.split('  # @hl:')[0].strip() for ln in main.split('\n') if ln.endswith(f'# @hl:{k}')] for k in FIG_KEYS}
    assert hl == {'sync': ['wait = math.expm1((tau + stall) / mtbf)'], 'async': ['if tau < write:', 'return max((lo + hi) / 2 * mtbf, write)'],
                  'mem': ['down = math.exp(restart / mtbf)']}
    assert re.findall(r'# @step:(\d)', main) == ['1', '2', '3', '4', '5', '6']
    assert '：' not in ''.join(ln for ln in main.split('\n') if '@step' in ln)
```

- [ ] **Step 2: 跑 pytest，确认失败**

Run: `npm run test:py -- solutions/distributed/test_fault_tolerance.py`
Expected：收集时报 `ModuleNotFoundError: No module named 'fault_tolerance'`（`1 error`）。

- [ ] **Step 3: 解法**

新建 `solutions/distributed/fault_tolerance.py`：

```python
"""大规模训练的容错（fault-tolerance 的解法）：N 张卡的任务多久坏一次（job_mtbf），Young 的一阶 checkpoint 间隔和一阶估的损失
（young_interval、waste_first_order），按指数分布的故障精确算的损失和它的最低点（lost_share、best_interval），
和一份能逐位接着训的 checkpoint（save_state、load_state：模型、优化器、学习率调度、CPU 随机数发生器的状态、读到第几条数据、第几步，
存进内存里的 bytes，不写文件）。前一半是纯 Python，时间都按分钟；后一半只用 CPU 上的 torch，不建进程组，不用网络。

损失（1302.3752 v2 §3 给的指数分布下的精确式，不计等机器修好的时间时就是它引的 Daly 2006 的式 (20)）：每算 τ 存一次、训练停 stall，
出故障时丢掉上次存好以后算的、再花 restart 重启，存和重启的时候也可能再出故障；算 τ 的期望墙钟时间是 M e^{R/M}(e^{(τ+stall)/M} − 1)，
损失是 1 − τ / (M e^{R/M}(e^{(τ+stall)/M} − 1))。最低点满足 e^{(τ+stall)/M}(1 − τ/M) = 1、和 R 无关（本页推的）。
异步保存只停拷到主机内存的那一下，后台写 write，下一次保存要等它写完，所以 τ ≥ write（写的时候出故障、这一份还没写完的损失不计）。
文件后面是一个带 dropout 的小模型和训练循环（make_run、train），和图的孪生 figure_*：和 src/lib/ckpt-interval.ts 的读数逐个对上，守卫和错误信息一样。
"""
import decimal
import io
import math
import numbers

import torch


def _num(x):
    """和 TypeScript 的 number 对应：int、float 都算，bool 不算"""
    return isinstance(x, numbers.Real) and not isinstance(x, bool)


def _js(x):
    """按 TypeScript 的 String(x) 打印（NaN、Infinity、2 而不是 2.0、true、字符串原样），错误信息和 src/lib/ckpt-interval.ts 的一样"""
    if isinstance(x, bool):
        return 'true' if x else 'false'
    if isinstance(x, str):
        return x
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


def _pos(name, x):
    if not (_num(x) and math.isfinite(x) and x > 0):
        raise ValueError(f'{name} must be a positive finite number, got {_js(x)}')


def _nonneg(name, x):
    if not (_num(x) and math.isfinite(x) and x >= 0):
        raise ValueError(f'{name} must be a non-negative finite number, got {_js(x)}')


# @region:main
def job_mtbf(m1, n):
    # @step:1 N 张卡各自独立、按指数分布出故障时，任务的故障率是一张卡的 N 倍，平均 M = M₁/N 出一次故障
    _pos('the per-GPU mean time between failures', m1)
    if not (_int(n) and 0 < n <= 2**53 - 1):
        raise ValueError(f'the GPU count N must be a positive integer, got {_js(n)}')
    return m1 / n


def young_interval(delta, mtbf):
    # @step:2 一阶近似，每算 τ 停 δ 存一次，出故障平均丢半个间隔，损失 δ/τ + τ/(2M) + R/M 在 τ* = √(2δM) 最小
    _pos('the save time δ', delta)
    _pos('the mean time between failures M', mtbf)
    return math.sqrt(2 * delta * mtbf)


def waste_first_order(tau, delta, mtbf, restart=0):
    _pos('the interval τ', tau)
    _pos('the save time δ', delta)
    _pos('the mean time between failures M', mtbf)
    _nonneg('the restart time R', restart)
    return delta / tau + tau / (2 * mtbf) + restart / mtbf


def lost_share(tau, mtbf, stall, restart=0, write=0):
    # @step:3 精确的损失，算 τ 的期望墙钟时间是 M e^{R/M}(e^{(τ+δ)/M} − 1)，没在做有用计算的比例是 1 − τ 除以它
    _pos('the interval τ', tau)
    _pos('the mean time between failures M', mtbf)
    _pos('the stall', stall)
    _nonneg('the restart time R', restart)
    _nonneg('the write time', write)
    if tau < write:  # @hl:async
        msg = 'an async save needs the interval τ to be at least the write time'
        raise ValueError(f'{msg}, got τ = {_js(tau)}, write = {_js(write)}')
    wait = math.expm1((tau + stall) / mtbf)  # @hl:sync
    down = math.exp(restart / mtbf)  # @hl:mem
    return 1 - tau / (mtbf * down * wait)


def best_interval(mtbf, stall, write=0):
    # @step:4 最低点满足 e^{(τ+δ)/M}(1 − τ/M) = 1，和 R 无关；令 u = τ/M，二分法解 u + ln(1 − u) = −δ/M，异步保存再和写一次的时间取大的
    _pos('the mean time between failures M', mtbf)
    _pos('the stall', stall)
    _nonneg('the write time', write)
    x = stall / mtbf
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if mid in (lo, hi):
            break
        if mid + math.log1p(-mid) + x > 0:
            lo = mid
        else:
            hi = mid
    return max((lo + hi) / 2 * mtbf, write)  # @hl:async


def save_state(model, optimizer, scheduler, step, data_pos):
    # @step:5 能逐位接着训的 checkpoint 存模型、优化器、学习率调度的状态，CPU 随机数发生器的状态（dropout 的 mask 从它来），第几步、数据读到第几条
    if not (_int(step) and step >= 0 and _int(data_pos) and data_pos >= 0):
        msg = 'the step and the data position are non-negative integers'
        raise ValueError(f'{msg}, got {_js(step)}, {_js(data_pos)}')
    buf = io.BytesIO()
    state = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
             'scheduler': scheduler.state_dict(), 'rng': torch.get_rng_state(),
             'step': int(step), 'data_pos': int(data_pos)}
    torch.save(state, buf)
    return buf.getvalue()


def load_state(blob, model, optimizer, scheduler):
    # @step:6 读回到新建的对象里，最后才恢复随机数发生器（建对象时也会用它）；返回第几步和数据读到第几条
    if not isinstance(blob, (bytes, bytearray)):
        raise TypeError('a checkpoint is the bytes that save_state returned')
    state = torch.load(io.BytesIO(blob), weights_only=True)
    model.load_state_dict(state['model'])
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])
    torch.set_rng_state(state['rng'])
    return state['step'], state['data_pos']
# @endregion


# 一个带 dropout 的小模型和一串固定的数据（示意）：每一步读 BATCH 条，读到第几条就是数据的位置
BATCH = 4
_g = torch.Generator().manual_seed(1234)
DATA_X = torch.randn(64, 4, generator=_g)
DATA_Y = torch.randn(64, 1, generator=_g)


def make_run(seed=0):
    """按 seed 建模型、Adam 和每 3 步减半学习率的 StepLR"""
    torch.manual_seed(seed)
    model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Dropout(0.5), torch.nn.Linear(8, 1))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)
    return model, optimizer, scheduler


def train(model, optimizer, scheduler, data_pos, steps):
    """从第 data_pos 条数据起训 steps 步（训练模式，dropout 开着），返回新的数据位置"""
    if not (_int(data_pos) and data_pos >= 0 and _int(steps) and steps >= 0):
        raise ValueError(f'the data position and the step count are non-negative integers, got {_js(data_pos)}, {_js(steps)}')
    if data_pos + steps * BATCH > len(DATA_X):
        raise ValueError(f'the data run out: {_js(data_pos)} + {_js(steps)} × {BATCH} > {len(DATA_X)}')
    data_pos = int(data_pos)
    model.train()
    for _ in range(int(steps)):
        x, y = DATA_X[data_pos:data_pos + BATCH], DATA_Y[data_pos:data_pos + BATCH]
        data_pos += BATCH
        loss = ((model(x) - y) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
    return data_pos


# ---------- 图的孪生：和 src/lib/ckpt-interval.ts 一样的设定、规则和错误信息 ----------
FIG_NS = [1000, 3000, 10000, 30000, 100000]
FIG_M1S = [30000, 50000, 100000]
FIG_DELTAS = [0.5, 1, 2, 5]
FIG_RESTARTS = [5, 10, 20]
FIG_STALL = 0.1
FIG_RESTART_MEM = 1
FIG_KEYS = ['sync', 'async', 'mem']


def figure_save(key, delta, restart):
    """一种保存方式：训练停多久、重启多久、后台写多久（ckSave）"""
    _pos('the save time δ', delta)
    _nonneg('the restart time R', restart)
    if key == 'sync':
        return {'stall': delta, 'restart': restart, 'write': 0}
    if key == 'async':
        return {'stall': FIG_STALL, 'restart': restart, 'write': delta}
    if key == 'mem':
        return {'stall': FIG_STALL, 'restart': FIG_RESTART_MEM, 'write': 0}
    raise ValueError(f'the way to save is sync, async or mem, got {_js(key)}')


def _to_precision3(x):
    """ECMAScript 的 toPrecision(3)：按 x 的精确值取三位有效数字，正好在中点时取大的；进位到 10 的下一个幂时少留一位小数（只用在 [10⁻⁶, 999.5) 里，toPrecision 在这里不写成指数）"""
    d = decimal.Decimal(float(x))
    e = d.adjusted()
    q = d.quantize(decimal.Decimal(1).scaleb(e - 2), rounding=decimal.ROUND_HALF_UP)
    if q.adjusted() > e:
        q = d.quantize(decimal.Decimal(1).scaleb(e - 1), rounding=decimal.ROUND_HALF_UP)
    return f'{q:f}'


def figure_min(t):
    if not (_num(t) and 0.01 <= t < 999.5):
        raise ValueError(f'a time in [0.01, 999.5) minutes, got {_js(t)}')
    return f'{_to_precision3(t)}\u00a0分钟'


def figure_pct(r):
    p = 100 * r if _num(r) else math.nan
    if not (0.001 <= p < 999.5):
        raise ValueError(f'a share whose percentage is in [0.001, 999.5), got {_js(r)}')
    return f'{_to_precision3(p)}%'


def figure_mtbf(minutes):
    if not (_num(minutes) and 1 <= minutes < 59970):
        raise ValueError(f'a mean time between failures in [1, 59970) minutes, got {_js(minutes)}')
    return f'{_to_precision3(minutes)}\u00a0分钟' if minutes < 60 else f'{_to_precision3(minutes / 60)}\u00a0小时'


def figure_int(n):
    if not (_int(n) and 0 <= n <= 2**53 - 1):
        raise ValueError(f'a non-negative safe integer, got {_js(n)}')
    return f'{int(n):,}'


def _slider(values, i, what):
    if not (_int(i) and 0 <= i < len(values)):
        raise ValueError(f'the {what} slider is an integer in [0, {len(values) - 1}], got {_js(i)}')
    return values[int(i)]


def figure_readouts(ni, mi, di, ri):
    """四个滑块的档给出整个任务的 M 和每种保存方式的 Young 的 τ*、一阶估的损失、最低点、那里的损失（ckReadouts）"""
    n = _slider(FIG_NS, ni, 'GPU')
    m1 = _slider(FIG_M1S, mi, 'failure-interval')
    delta = _slider(FIG_DELTAS, di, 'save-time')
    restart = _slider(FIG_RESTARTS, ri, 'restart')
    mtbf = job_mtbf(60 * m1, n)
    out = {'n': figure_int(n), 'm1': figure_int(m1), 'd': _js(delta), 'r': _js(restart), 'mtbf': figure_mtbf(mtbf)}
    bound = False
    for k in FIG_KEYS:
        s = figure_save(k, delta, restart)
        young = young_interval(s['stall'], mtbf)
        best = best_interval(mtbf, s['stall'], s['write'])
        if k == 'async':
            bound = best == s['write']
        out[f'{k}Young'] = figure_min(young)
        out[f'{k}First'] = figure_pct(waste_first_order(young, s['stall'], mtbf, s['restart']))
        out[f'{k}Best'] = figure_min(best)
        out[f'{k}Lost'] = figure_pct(lost_share(best, mtbf, s['stall'], s['restart'], s['write']))
    out['bound'] = _js(bound)
    return out
```

前一半是纯 Python，时间都按分钟。`job_mtbf` 是 $M_1/N$；`young_interval`、`waste_first_order` 是一阶近似 $\tau^* = \sqrt{2\delta M}$ 和 $\delta/\tau + \tau/(2M) + R/M$；`lost_share` 是 1302.3752 v2 §3 给的指数分布下的精确式 $1 - \tau/(Me^{R/M}(e^{(\tau+\text{停顿})/M} - 1))$（不计等机器修好的时间时就是它引的 Daly 2006 的式 (20)），用 `math.expm1`；`best_interval` 用 200 步二分法解 $u + \ln(1 - u) = -\text{停顿}/M$（`math.log1p`），异步保存再和写一次的时间取大的。后一半只用 CPU 上的 `torch`：`save_state` 把模型、优化器、学习率调度、CPU 随机数发生器的状态、第几步和数据位置用 `torch.save` 存进 `io.BytesIO`，`load_state` 用 `weights_only=True` 读回新建的对象，最后才恢复随机数发生器。`make_run` 和 `train` 是一个带 `Dropout(0.5)` 的小模型（Adam，学习率 0.01，每 3 步减半的 `StepLR`）和 64 条固定的数据，每步读 4 条。测试里的 Monte Carlo 用 `random.Random(0)` 每组抽 10 万段，容差是规划时 300 个种子里最大误差的约 10 倍；`torch` 的 `save`、`async_save`、`load`、`get_state_dict`、`create_default_local_load_plan`、`StagingOptions`、`LRScheduler.state_dict`、`torchrun`、`init_process_group`、`fork_rng` 只用 `inspect` 读签名、文档和源码，不调用，不建进程组。

- [ ] **Step 4: 跑 pytest，确认通过**

Run: `npm run test:py -- solutions/distributed/test_fault_tolerance.py`，再用 `/private/tmp/p8d-t215/bin/python -m pytest solutions/distributed/test_fault_tolerance.py` 跑一次（没有这个 venv 就跳过）
Expected：两次都是 `18 passed`（`torch` 2.12.0 和 2.15.0）。跑完 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/distributed/test_fault_tolerance.py -o addopts= -q`，再用 `/private/tmp/p8d-t215/bin/python -m pytest solutions/distributed/test_fault_tolerance.py -o addopts= -q` 跑一次，看到失败后恢复（先 `cp solutions/distributed/fault_tolerance.py .superpowers/sdd/15c-logs/task-6/fault_tolerance.py.bak`，看完 `cp` 回来，再 `cmp`；每次跑之前清掉 `__pycache__`）。两个 Python 上失败的个数一样：

`solutions/distributed/fault_tolerance.py`：

1. `return isinstance(x, numbers.Real) and not isinstance(x, bool)` 改成 `return isinstance(x, numbers.Real)`（true 和 false 也当成数）：`6 failed`
2. `return 'true' if x else 'false'` 改成 `return 'True' if x else 'False'`（布尔值照 Python 打印）：`3 failed`
3. `return 'Infinity' if x > 0 else '-Infinity'` 改成 `return 'inf' if x > 0 else '-inf'`（无穷照 Python 打印）：`1 failed`
4. `        return 'NaN'` 改成 `        return 'nan'`（NaN 照 Python 打印）：`1 failed`
5. `    if k <= n <= 21:` 改成 `    if k <= n <= 20:`（21 位的整数写成指数）：`1 failed`
6. `    elif -6 < n <= 0:` 改成 `    elif -7 < n <= 0:`（1e-7 写成小数）：`1 failed`
7. `{abs(n - 1)}'` 改成 `{abs(n)}'`（指数差一）：`1 failed`
8. `    return _num(x) and math.isfinite(x) and x == int(x)` 改成 `    return _num(x) and math.isfinite(x)`（小数也算整数）：`3 failed`
9. `    if not (_num(x) and math.isfinite(x) and x > 0):` 改成 `    if not (_num(x) and math.isfinite(x) and x >= 0):`（_pos 收 0）：`5 failed`
10. `        raise ValueError(f'{name} must be a positive finite number, got {_js(x)}')` 改成 `        raise ValueError(f'{name} must be a positive finite number, got {x}')`（_pos 的错误信息照 Python 打印）：`5 failed`
11. `    if not (_num(x) and math.isfinite(x) and x >= 0):` 改成 `    if not (_num(x) and math.isfinite(x) and x > 0):`（_nonneg 不收 0）：`10 failed`
12. `    if not (_num(x) and math.isfinite(x) and x >= 0):` 改成 `    if not (_num(x) and x >= 0):`（_nonneg 收无穷）：`4 failed`
13. `    return m1 / n\n` 改成 `    return m1 * n\n`（任务的 MTBF 乘 N）：`9 failed`
14. `    return m1 / n\n` 改成 `    return m1\n`（任务的 MTBF 不除以 N）：`10 failed`
15. `    return m1 / n\n` 改成 `    return m1 / math.sqrt(n)\n`（除以 √N）：`9 failed`
16. `    if not (_int(n) and 0 < n <= 2**53 - 1):` 改成 `    if not (_int(n) and 0 <= n <= 2**53 - 1):`（卡数收 0）：`1 failed`
17. `    if not (_int(n) and 0 < n <= 2**53 - 1):` 改成 `    if not (_int(n) and 0 < n <= 2**53):`（卡数收 2^53）：`1 failed`
18. `    _pos('the per-GPU mean time between failures', m1)` 改成 `    _nonneg('the per-GPU mean time between failures', m1)`（单卡的 MTBF 收 0）：`1 failed`
19. `    return math.sqrt(2 * delta * mtbf)` 改成 `    return math.sqrt(delta * mtbf)`（Young 的间隔少了 2）：`6 failed`
20. `    return math.sqrt(2 * delta * mtbf)` 改成 `    return 2 * math.sqrt(delta * mtbf)`（2 放到根号外）：`6 failed`
21. `    return math.sqrt(2 * delta * mtbf)` 改成 `    return math.sqrt(2 * delta / mtbf)`（δ 除以 M）：`8 failed`
22. `    return math.sqrt(2 * delta * mtbf)` 改成 `    return math.sqrt(2 * delta * mtbf) + delta`（Young 的间隔加上 δ（1302.3752 写的含保存的周期））：`6 failed`
23. `    _pos('the save time δ', delta)\n    _pos('the mean time between failures M', mtbf)\n    return math.sqrt` 改成 `    _pos('the mean time between failures M', mtbf)\n    return math.sqrt`（young_interval 不查 δ）：`1 failed`
24. `    return delta / tau + tau / (2 * mtbf) + restart / mtbf` 改成 `    return delta / tau + tau / mtbf + restart / mtbf`（出故障丢整个间隔）：`4 failed`
25. `    return delta / tau + tau / (2 * mtbf) + restart / mtbf` 改成 `    return delta / tau + tau / (2 * mtbf)`（一阶估不计重启）：`5 failed`
26. `    return delta / tau + tau / (2 * mtbf) + restart / mtbf` 改成 `    return delta / tau + tau / (2 * mtbf) + restart / (2 * mtbf)`（重启只算一半）：`5 failed`
27. `    return delta / tau + tau / (2 * mtbf) + restart / mtbf` 改成 `    return delta / (tau + delta) + tau / (2 * mtbf) + restart / mtbf`（停顿按含保存的周期算）：`5 failed`
28. `    _nonneg('the restart time R', restart)\n    return delta / tau` 改成 `    _pos('the restart time R', restart)\n    return delta / tau`（一阶估不收 R = 0）：`2 failed`
29. `    if tau < write:  # @hl:async` 改成 `    if tau <= write:  # @hl:async`（异步保存不收 τ = δ）：`6 failed`
30. `    if tau < write:  # @hl:async` 改成 `    if False:  # @hl:async`（异步保存不查 τ ≥ δ）：`2 failed`
31. `got τ = {_js(tau)}, write = {_js(write)}')` 改成 `got τ = {tau}, write = {write}')`（τ ≥ δ 的错误信息照 Python 打印）：`1 failed`
32. `    _nonneg('the write time', write)\n    if tau` 改成 `    _pos('the write time', write)\n    if tau`（lost_share 不收 write = 0）：`8 failed`
33. `    _pos('the stall', stall)\n    _nonneg('the restart time R', restart)\n    _nonneg('the write time', write)\n    if tau` 改成 `    _nonneg('the stall', stall)\n    _nonneg('the restart time R', restart)\n    _nonneg('the write time', write)\n    if tau`（lost_share 收停顿 0）：`1 failed`
34. `    wait = math.expm1((tau + stall) / mtbf)  # @hl:sync` 改成 `    wait = math.expm1(tau / mtbf)  # @hl:sync`（保存的时候不会出故障）：`7 failed`
35. `    wait = math.expm1((tau + stall) / mtbf)  # @hl:sync` 改成 `    wait = (tau + stall) / mtbf  # @hl:sync`（指数换成一阶）：`7 failed`
36. `    wait = math.expm1((tau + stall) / mtbf)  # @hl:sync` 改成 `    wait = math.exp((tau + stall) / mtbf)  # @hl:sync`（少减 1）：`7 failed`
37. `    down = math.exp(restart / mtbf)  # @hl:mem` 改成 `    down = 1 + restart / mtbf  # @hl:mem`（重启的时候不会再出故障）：`7 failed`
38. `    down = math.exp(restart / mtbf)  # @hl:mem` 改成 `    down = 1  # @hl:mem`（不计重启）：`7 failed`
39. `    return 1 - tau / (mtbf * down * wait)` 改成 `    return tau / (mtbf * down * wait)`（返回有效的比例）：`6 failed`
40. `    return 1 - tau / (mtbf * down * wait)` 改成 `    return 1 - tau / (mtbf * down * wait + stall)`（停顿多算一次）：`6 failed`
41. `    x = stall / mtbf` 改成 `    x = mtbf / stall`（δ/M 写反）：`7 failed`
42. `    x = stall / mtbf` 改成 `    x = stall / mtbf / 2`（方程右边少一半）：`6 failed`
43. `        if mid + math.log1p(-mid) + x > 0:` 改成 `        if mid + math.log1p(-mid) - x > 0:`（方程的符号错）：`8 failed`
44. `        if mid + math.log1p(-mid) + x > 0:` 改成 `        if mid + math.log1p(-mid) + x < 0:`（二分的方向反了）：`7 failed`
45. `        if mid + math.log1p(-mid) + x > 0:` 改成 `        if mid - mid * mid / 2 + x > 0:`（ln(1 − u) 只留到二阶，最低点就是 Young 的）：`7 failed`
46. `    for _ in range(200):` 改成 `    for _ in range(20):`（只二分 20 次）：`1 failed`
47. `    lo, hi = 0.0, 1.0` 改成 `    lo, hi = 0.0, 0.5`（u 只在 0 到 0.5 里找）：`3 failed`
48. `    return max((lo + hi) / 2 * mtbf, write)  # @hl:async` 改成 `    return (lo + hi) / 2 * mtbf  # @hl:async`（最低点不和写一次的时间取大的）：`5 failed`
49. `    return max((lo + hi) / 2 * mtbf, write)  # @hl:async` 改成 `    return max((lo + hi) / 2 * mtbf, write) + write / 2  # @hl:async`（最低点多出半个写）：`5 failed`
50. `    _pos('the stall', stall)\n    _nonneg('the write time', write)\n    x = stall` 改成 `    _nonneg('the stall', stall)\n    _nonneg('the write time', write)\n    x = stall`（best_interval 收停顿 0）：`1 failed`
51. `    _pos('the mean time between failures M', mtbf)\n    _pos('the stall', stall)\n    _nonneg('the write time', write)\n    x = stall` 改成 `    _pos('the stall', stall)\n    _nonneg('the write time', write)\n    x = stall`（best_interval 不查 M）：`1 failed`
52. `    if not (_int(step) and step >= 0 and _int(data_pos) and data_pos >= 0):` 改成 `    if not (_int(step) and step >= 0):`（save_state 不查数据位置）：`1 failed`
53. `    if not (_int(step) and step >= 0 and _int(data_pos) and data_pos >= 0):` 改成 `    if not (_int(step) and _int(data_pos) and data_pos >= 0):`（save_state 收负的步数）：`1 failed`
54. `got {_js(step)}, {_js(data_pos)}')` 改成 `got {step}, {data_pos}')`（save_state 的错误信息照 Python 打印）：`1 failed`
55. `'step': int(step), 'data_pos': int(data_pos)}` 改成 `'step': int(step), 'data_pos': 0}`（不存数据位置）：`3 failed`
56. `'step': int(step), 'data_pos': int(data_pos)}` 改成 `'step': 0, 'data_pos': int(data_pos)}`（不存第几步）：`2 failed`
57. `'step': int(step), 'data_pos': int(data_pos)}` 改成 `'step': step, 'data_pos': data_pos}`（步数和位置原样存（2.0 不转成 2））：`1 failed`
58. `    return buf.getvalue()` 改成 `    open('ckpt.pt', 'wb').write(buf.getvalue())\n    return buf.getvalue()`（另外写一份文件）：`1 failed`
59. `    if not isinstance(blob, (bytes, bytearray)):` 改成 `    if not isinstance(blob, bytes):`（load_state 不收 bytearray）：`2 failed`
60. `    if not isinstance(blob, (bytes, bytearray)):` 改成 `    if isinstance(blob, str):`（load_state 收别的东西）：`1 failed`
61. `        raise TypeError('a checkpoint is the bytes that save_state returned')` 改成 `        raise ValueError('a checkpoint is the bytes that save_state returned')`（错误的类型换成 ValueError）：`1 failed`
62. `    model.load_state_dict(state['model'])` 改成 `    pass`（不读模型）：`1 failed`
63. `    optimizer.load_state_dict(state['optimizer'])` 改成 `    pass`（不读优化器）：`1 failed`
64. `    scheduler.load_state_dict(state['scheduler'])` 改成 `    pass`（不读调度器）：`1 failed`
65. `    torch.set_rng_state(state['rng'])` 改成 `    pass`（不恢复随机数发生器）：`1 failed`
66. `    return state['step'], state['data_pos']` 改成 `    return state['step'], 0`（返回的数据位置是 0）：`2 failed`
67. `    torch.manual_seed(seed)` 改成 `    torch.manual_seed(0)`（make_run 不管 seed）：`1 failed`
68. `    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)` 改成 `    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)`（每 5 步减半）：`2 failed`
69. `torch.nn.Dropout(0.5)` 改成 `    torch.nn.Dropout(0.0)`（不带 dropout（少恢复随机数状态也对得上））：`1 failed`
70. `    if data_pos + steps * BATCH > len(DATA_X):` 改成 `    if data_pos + steps * BATCH >= len(DATA_X):`（正好读完也报错）：`1 failed`
71. `        data_pos += BATCH\n` 改成 `        data_pos += BATCH - 1\n`（每步少挪一条）：`2 failed`
72. `        scheduler.step()\n` 改成 `        pass\n`（不走调度器）：`2 failed`
73. `FIG_NS = [1000, 3000, 10000, 30000, 100000]` 改成 `FIG_NS = [1000, 3000, 10000, 30000, 300000]`（最多的一档换成 30 万张卡）：`4 failed`
74. `FIG_M1S = [30000, 50000, 100000]` 改成 `FIG_M1S = [30000, 60000, 100000]`（单卡故障间隔的中间一档换了）：`2 failed`
75. `FIG_DELTAS = [0.5, 1, 2, 5]` 改成 `FIG_DELTAS = [0.5, 1, 2, 4]`（保存时间的最后一档换了）：`3 failed`
76. `FIG_RESTARTS = [5, 10, 20]` 改成 `FIG_RESTARTS = [5, 10, 30]`（重启时间的最后一档换了）：`2 failed`
77. `FIG_STALL = 0.1` 改成 `FIG_STALL = 0.2`（异步保存和内存副本停的时间换了）：`3 failed`
78. `FIG_RESTART_MEM = 1` 改成 `FIG_RESTART_MEM = 2`（内存副本重启 2 分钟）：`2 failed`
79. `FIG_KEYS = ['sync', 'async', 'mem']` 改成 `FIG_KEYS = ['sync', 'mem', 'async']`（三种方式的次序换了）：`1 failed`
80. `        return {'stall': delta, 'restart': restart, 'write': 0}` 改成 `        return {'stall': delta, 'restart': restart, 'write': delta}`（同步保存也要 τ ≥ δ）：`1 failed`
81. `        return {'stall': FIG_STALL, 'restart': restart, 'write': delta}` 改成 `        return {'stall': FIG_STALL, 'restart': FIG_RESTART_MEM, 'write': delta}`（异步保存从内存重启）：`2 failed`
82. `        return {'stall': FIG_STALL, 'restart': FIG_RESTART_MEM, 'write': 0}` 改成 `        return {'stall': FIG_STALL, 'restart': restart, 'write': 0}`（内存副本从存储重启）：`2 failed`
83. `        return {'stall': FIG_STALL, 'restart': restart, 'write': delta}` 改成 `        return {'stall': delta, 'restart': restart, 'write': delta}`（异步保存也停 δ）：`2 failed`
84. `    raise ValueError(f'the way to save is sync, async or mem, got {_js(key)}')` 改成 `    raise ValueError(f'the way to save is sync, async or mem, got {key!r}')`（错误信息加引号）：`1 failed`
85. `    q = d.quantize(decimal.Decimal(1).scaleb(e - 2), rounding=decimal.ROUND_HALF_UP)` 改成 `    q = d.quantize(decimal.Decimal(1).scaleb(e - 2), rounding=decimal.ROUND_HALF_EVEN)`（正好在中点时取偶数）：`1 failed`
86. `    if q.adjusted() > e:` 改成 `    if False:`（进位到下一个 10 的幂时不少留一位）：`1 failed`
87. `    if not (_num(t) and 0.01 <= t < 999.5):` 改成 `    if not (_num(t) and 0.01 <= t <= 999.5):`（时间收 999.5）：`1 failed`
88. `    if not (0.001 <= p < 999.5):` 改成 `    if not (0.001 < p < 999.5):`（比例不收 0.001%）：`1 failed`
89. `f'{_to_precision3(minutes)}\u00a0分钟' if minutes < 60 else` 改成 `f'{_to_precision3(minutes)}\u00a0分钟' if minutes <= 60 else`（正好 60 分钟写成分钟）：`2 failed`
90. `    if not (_num(minutes) and 1 <= minutes < 59970):` 改成 `    if not (_num(minutes) and 1 <= minutes < 60000):`（MTBF 收 59970 分钟）：`1 failed`
91. `    return f'{int(n):,}'` 改成 `    return str(int(n))`（整数不加逗号）：`2 failed`
92. `    if not (_int(n) and 0 <= n <= 2**53 - 1):` 改成 `    if not (_int(n) and 0 < n <= 2**53 - 1):`（整数不收 0）：`1 failed`
93. `    if not (_int(i) and 0 <= i < len(values)):` 改成 `    if not (_int(i) and 0 <= i <= len(values)):`（滑块的档多收一个）：`1 failed`
94. `got {_js(i)}')\n    return values` 改成 `got {i}')\n    return values`（滑块的错误信息照 Python 打印）：`1 failed`
95. `is an integer in [0, {len(values) - 1}]` 改成 `is an integer in [0, {len(values)}]`（错误信息里的上界差一）：`1 failed`
96. `    mtbf = job_mtbf(60 * m1, n)\n    out` 改成 `    mtbf = job_mtbf(m1, n)\n    out`（单卡的 MTBF 不换成分钟）：`2 failed`
97. `            bound = best == s['write']` 改成 `            bound = best != s['write']`（顶住的判断反了）：`2 failed`
98. `    out['bound'] = _js(bound)` 改成 `    out['bound'] = str(bound)`（bound 照 Python 打印）：`2 failed`
99. `        young = young_interval(s['stall'], mtbf)` 改成 `        young = young_interval(delta, mtbf)`（三种方式的 τ* 都按 δ 算）：`1 failed`
100. `        out[f'{k}First'] = figure_pct(waste_first_order(young, s['stall'], mtbf, s['restart']))` 改成 `        out[f'{k}First'] = figure_pct(waste_first_order(young, s['stall'], mtbf))`（一阶估的读数不计重启）：`1 failed`
101. `        out[f'{k}Lost'] = figure_pct(lost_share(best, mtbf, s['stall'], s['restart'], s['write']))` 改成 `        out[f'{k}Lost'] = figure_pct(lost_share(best, mtbf, s['stall'], 0, s['write']))`（最低点的损失不计重启）：`1 failed`
102. `    wait = math.expm1((tau + stall) / mtbf)  # @hl:sync` 改成 `    wait = math.expm1((tau + stall) / mtbf)  # @hl:mem`（联动的 key 挂错）：`1 failed`
103. `    down = math.exp(restart / mtbf)  # @hl:mem` 改成 `    down = math.exp(restart / mtbf)`（内存副本的一行不挂 key）：`1 failed`
104. `    # @step:4 最低点满足` 改成 `    # @step:5 最低点满足`（步骤的编号重了）：`1 failed`
105. `    # @step:3 精确的损失，算 τ` 改成 `    # @step:3 精确的损失：算 τ`（步骤说明多一个全角冒号）：`1 failed`

前几条是 `_js` 和守卫的两侧、错误信息；中间是 brief 点名的几种错：任务的 MTBF 不除以 $N$、乘 $N$ 或除以 $\sqrt{N}$，Young 的式子少了 2、$\delta$ 除以 $M$、加上 $\delta$（1302.3752 写的含保存的周期），一阶估丢整个间隔、不计重启，精确式里保存的时候不出故障、换成一阶、不计重启，二分的方向和符号、只留二阶（最低点就是 Young 的）、只在 $u \le 0.5$ 里找，异步保存不查 τ ≥ 写、最低点不和写取大的；checkpoint 少存或少读随机数状态、数据位置、优化器、调度器、模型，另外写一份文件，`make_run` 不管 seed，不带 dropout；后面是图的孪生的设定、三种保存方式、格式和读数，挂 key 的行和 `@step`。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/fault-tolerance.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'distributed/fault-tolerance/';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const TITLE = '「大规模训练的容错：checkpoint 间隔、异步保存、弹性与掉队者」那一页';
const SLIDERS = ['卡数 N', '单卡故障间隔 M₁', '保存时间 δ', '重启时间 R'] as const;
const KEYS = ['sync', 'async', 'mem'] as const;
const PAIRS = ['sync', 'async', 'mem', 'best', 'young', 'wall'] as const;
const WINDOW = ['2607.04749', '2609.18178', '2610.07593', '10.1145/3789240.3829152', '10.1145/3832783.3834462'] as const;
const LINES = {
  sync: 'wait = math.expm1((tau + stall) / mtbf)',
  mem: 'down = math.exp(restart / mtbf)',
  async: 'if tau < write:',
} as const;
const NB = '\u00a0';
const READS = ['mtbf', 'syncYoung', 'syncFirst', 'syncBest', 'syncLost', 'asyncYoung', 'asyncFirst', 'asyncBest', 'asyncLost', 'memYoung', 'memFirst', 'memBest', 'memLost'] as const;
// 几个设定的读数（和 tests/unit/ckpt-interval.test.tsx 的 TABLE 里那几行一样）：卡数、单卡的故障间隔、保存时间、重启时间各是第几档
const ROWS: Record<string, string> = {
  '2 0 1 1': '10,000 30,000 1 10/3.00 小时/19.0 分钟/16.1%/18.3 分钟/15.0%/6.00 分钟/8.89%/5.93 分钟/8.52%/6.00 分钟/3.89%/5.93 分钟/3.83%/false',
  '0 0 0 0': '1,000 30,000 0.5 5/30.0 小时/42.4 分钟/2.63%/42.1 分钟/2.61%/19.0 分钟/1.33%/18.9 分钟/1.32%/19.0 分钟/1.11%/18.9 分钟/1.11%/false',
  '0 2 0 0': '1,000 100,000 0.5 5/100 小时/77.5 分钟/1.37%/77.1 分钟/1.37%/34.6 分钟/0.661%/34.6 分钟/0.659%/34.6 分钟/0.594%/34.6 分钟/0.593%/false',
  '4 0 3 1': '100,000 30,000 5 10/18.0 分钟/13.4 分钟/130%/10.3 分钟/75.5%/1.90 分钟/66.1%/5.00 分钟/51.3%/1.90 分钟/16.1%/1.83 分钟/15.0%/true',
  '4 1 1 1': '100,000 50,000 1 10/30.0 分钟/7.75 分钟/59.2%/7.09 分钟/45.3%/2.45 分钟/41.5%/2.38 分钟/34.0%/2.45 分钟/11.5%/2.38 分钟/11.0%/false',
  '4 2 3 2': '100,000 100,000 5 20/1.00 小时/24.5 分钟/74.2%/21.3 分钟/53.8%/3.46 分钟/39.1%/5.00 分钟/32.7%/3.46 分钟/7.44%/3.40 分钟/7.22%/true',
};

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, name: string) => fig.getByRole('slider', { name, exact: true });
/** 读数的字（不换行的空格换成普通空格再比；\u00a0 本身在第一个 test 里逐字核对） */
const reads = async (fig: Locator) => (await Promise.all(READS.map((k) => fig.locator(`[data-v="${k}"]`).textContent()))).map((s) => s!.replaceAll(NB, ' '));
/** KaTeX 的公式：按源码找 */
const tex = (loc: Locator, s: string) => expect(loc.locator('annotation[encoding="application/x-tex"]', { hasText: s }), s).not.toHaveCount(0);

/** 四个滑块各拖到第几档（先到最左边，再往右走） */
async function set(fig: Locator, at: readonly number[]) {
  for (const [i, name] of SLIDERS.entries()) {
    await slider(fig, name).press('Home');
    for (let k = 0; k < at[i]; k++) await slider(fig, name).press('ArrowRight');
  }
}

/** 四个取值都在自己的格子里、只占一行（「100,000 小时」最宽） */
async function inside(fig: Locator, at: string) {
  const vals = fig.locator('.viz-slider__value');
  const over = await vals.evaluateAll((els) => els.map((el) => el.scrollWidth - el.clientWidth));
  expect(over, at).toHaveLength(4);
  for (const o of over) expect(o, `${at}: value inside its column`).toBeLessThanOrEqual(0);
  const lines = await vals.evaluateAll((els) => els.map((el) => el.getBoundingClientRect().height / parseFloat(getComputedStyle(el).fontSize)));
  for (const h of lines) expect(h, `${at}: one line`).toBeLessThan(2);
}

test('every slider track is wider than 100px, every name and value fits, each slider moves its own input, and six settings give the readouts', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.ckx');
  for (const name of SLIDERS) {
    expect((await slider(fig, name).boundingBox())!.width, name).toBeGreaterThan(100);
    expect((await fig.locator('.viz-slider__label span', { hasText: new RegExp(`^${name}$`) }).boundingBox())!.height, name).toBeLessThan(30);
  }
  const at = async (key: string) => {
    const [head, ...vals] = ROWS[key].split('/');
    const [n, m1, d, r] = head.split(' ');
    const bound = vals.pop()!;
    await expect(slider(fig, '卡数 N'), key).toHaveAttribute('aria-valuetext', n);
    await expect(slider(fig, '单卡故障间隔 M₁'), key).toHaveAttribute('aria-valuetext', `${m1}${NB}小时`);
    await expect(slider(fig, '保存时间 δ'), key).toHaveAttribute('aria-valuetext', `${d}${NB}分钟`);
    await expect(slider(fig, '重启时间 R'), key).toHaveAttribute('aria-valuetext', `${r}${NB}分钟`);
    await expect(box, key).toHaveAttribute('data-n', n.replaceAll(',', ''));
    await expect(box, key).toHaveAttribute('data-m1', m1.replaceAll(',', ''));
    await expect(box, key).toHaveAttribute('data-delta', d);
    await expect(box, key).toHaveAttribute('data-restart', r);
    await expect(box, key).toHaveAttribute('data-bound', bound);
    expect(await reads(fig), key).toEqual(vals);
    await expect(fig.locator('text.ckx__title'), key).toHaveText(`整个任务平均 ${vals[0]} 出一次故障：丢掉的墙钟时间（对数刻度）`);
    // 异步保存的最低点被写一次的时间顶住时，读数和读屏说明换一种说法，Young 的三角不画
    await expect(fig.locator('.ckx__row-read[data-hl="async"]'), key).toContainText(bound === 'true' ? 'τ 不能比写一次短，最低点顶在' : '曲线的最低点');
    await expect(fig.locator('.ckx__mk--async polygon.ckx__tri'), key).toHaveCount(bound === 'true' ? 0 : 1);
    await expect(fig.locator('svg[role="img"]'), key).toHaveAttribute('aria-label', new RegExp(bound === 'true' ? '异步保存被写一次的时间顶在' : '异步保存的最低点在'));
    await inside(fig, key);
  };
  // 初值：1 万张卡、每张卡 30,000 小时、保存 1 分钟、重启 10 分钟
  await at('2 0 1 1');
  // toHaveText 会把不换行的空格折成普通的空格，读数行和读屏说明里的 \u00a0 逐字核对
  expect(await fig.locator('.ckx__row-read').evaluateAll((els) => els.map((e) => e.textContent))).toEqual([
    `10,000${NB}张卡、每张卡平均 30,000${NB}小时出一次故障：整个任务平均 3.00${NB}小时 出一次`,
    `同步保存（每次停 1${NB}分钟，从存储重启 10${NB}分钟）：Young 的 τ* 19.0${NB}分钟，一阶估的损失 16.1%；曲线的最低点 18.3${NB}分钟，损失 15.0%`,
    `异步保存（每次停 0.1${NB}分钟，后台写 1${NB}分钟，从存储重启 10${NB}分钟）：Young 的 τ* 6.00${NB}分钟，一阶估的损失 8.89%；曲线的最低点 5.93${NB}分钟，损失 8.52%`,
    `内存副本（每次停 0.1${NB}分钟，从别的节点的内存恢复 1${NB}分钟）：Young 的 τ* 6.00${NB}分钟，一阶估的损失 3.89%；曲线的最低点 5.93${NB}分钟，损失 3.83%`,
  ]);
  await expect(fig.locator('svg[role="img"]')).toHaveAttribute(
    'aria-label',
    `10,000${NB}张卡、每张卡平均 30,000${NB}小时出一次故障，整个任务平均 3.00${NB}小时 出一次；保存 1${NB}分钟、从存储重启 10${NB}分钟时，同步保存的最低点在 18.3${NB}分钟，损失 15.0%；异步保存的最低点在 5.93${NB}分钟，损失 8.52%；内存副本的最低点在 5.93${NB}分钟，损失 3.83%`,
  );
  // 每个滑块只动自己的输入：从初值起各拖一档
  await slider(fig, '卡数 N').press('ArrowRight');
  await expect(box).toHaveAttribute('data-n', '30000');
  await expect(box).toHaveAttribute('data-m1', '30000');
  await slider(fig, '卡数 N').press('ArrowLeft');
  await slider(fig, '单卡故障间隔 M₁').press('ArrowRight');
  await expect(box).toHaveAttribute('data-n', '10000');
  await expect(box).toHaveAttribute('data-m1', '50000');
  await slider(fig, '单卡故障间隔 M₁').press('ArrowLeft');
  await slider(fig, '保存时间 δ').press('ArrowRight');
  await expect(box).toHaveAttribute('data-delta', '2');
  await expect(box).toHaveAttribute('data-restart', '10');
  await slider(fig, '保存时间 δ').press('ArrowLeft');
  await slider(fig, '重启时间 R').press('ArrowRight');
  await expect(box).toHaveAttribute('data-delta', '1');
  await expect(box).toHaveAttribute('data-restart', '20');
  for (const key of ['0 0 0 0', '0 2 0 0', '4 1 1 1', '4 0 3 1', '4 2 3 2']) {
    await set(fig, key.split(' ').map(Number));
    await at(key);
  }
  // 被顶住时读屏说明的那一段，逐字
  await expect(fig.locator('svg[role="img"]')).toHaveAttribute('aria-label', new RegExp(`异步保存被写一次的时间顶在 5.00${NB}分钟，损失 32.7%`));
  expect(errors).toEqual([]);
});

/** 指着一条线、一个圆或一个三角：线按坐标点在离 x 最近的那个点上，圆点在圆心，三角点在重心 */
async function pointAt(page: Page, el: Locator, x: number, want: string, mobile: boolean) {
  await el.evaluate((e) => e.scrollIntoView({ block: 'center' }));
  const xy = await el.evaluate((e, x0) => {
    const m = (e as SVGGraphicsElement).getScreenCTM()!;
    let p: { x: number; y: number };
    if (e instanceof SVGPolylineElement) {
      const pts = [...Array(e.points.numberOfItems).keys()].map((i) => e.points.getItem(i));
      p = pts.reduce((a, b) => (Math.abs(b.x - x0) < Math.abs(a.x - x0) ? b : a));
    } else if (e instanceof SVGCircleElement) p = { x: e.cx.baseVal.value, y: e.cy.baseVal.value };
    else {
      const pts = [...Array((e as SVGPolygonElement).points.numberOfItems).keys()].map((i) => (e as SVGPolygonElement).points.getItem(i));
      p = { x: pts.reduce((s, q) => s + q.x, 0) / pts.length, y: pts.reduce((s, q) => s + q.y, 0) / pts.length };
    }
    return { x: m.a * p.x + m.c * p.y + m.e, y: m.b * p.x + m.d * p.y + m.f };
  }, x);
  // 指针落在这一组自己的形状上（线是剪开的带子，记号是它自己的填充）
  const hit = await page.evaluate(({ x, y }) => {
    const e = document.elementFromPoint(x, y);
    return `${e?.getAttribute('class')} ${e?.closest('[data-hl]')?.getAttribute('data-hl')}`;
  }, xy);
  expect(hit, want).toBe(want);
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}
const curveOf = (fig: Locator, key: string) => fig.locator(`.ckx__set--${key} polyline.ckx__curve`);
const dotOf = (fig: Locator, key: string) => fig.locator(`.ckx__mk--${key} circle.ckx__dot`);
const triOf = (fig: Locator, key: string) => fig.locator(`.ckx__mk--${key} polygon.ckx__tri`);
/** 默认时三条线在 τ = 1 分钟（x = 129）处隔得最开，也离圆和三角远 */
const AT_X = 129;

/**
 * 每条线上每隔两个点取一个，指针都落在这条线自己的一组（带子，或它自己的圆和三角）上。不算的点：线的两端（带子的边上）、
 * 离画图区的上沿（y = 24，损失 100%）不到 1 的，和离别的线不到 2 的（带子剪到两条线的中点，那里两条线也看不出分开）。
 * 别的线的圆和三角画在三块带子后面，盖住这条线的一小段时，指针落在那个记号上（看得见的也是它），这样的点每个设定上不超过 2 个
 */
async function everyPointHitsItsOwn(page: Page, fig: Locator, at: string) {
  await fig.locator('.ckx svg').evaluate((e) => e.scrollIntoView({ block: 'center' }));
  const ys = await fig.locator('polyline.ckx__curve').evaluateAll((els) =>
    els.slice(0, 3).map((e) => Object.fromEntries([...Array((e as SVGPolylineElement).points.numberOfItems).keys()].map((i) => {
      const p = (e as SVGPolylineElement).points.getItem(i);
      return [p.x, p.y];
    }))),
  );
  let checked = 0;
  let covered = 0;
  for (const [ki, key] of KEYS.entries()) {
    const others = ys.filter((_, j) => j !== ki);
    const { bad, n, under } = await curveOf(fig, key).evaluate((e, [k, others]) => {
      const pl = e as SVGPolylineElement;
      const m = pl.getScreenCTM()!;
      const out: string[] = [];
      let n = 0;
      let under = 0;
      for (let i = 3; i < pl.points.numberOfItems - 1; i += 3) {
        const p = pl.points.getItem(i);
        if (p.y < 25 || others.some((o) => o[p.x] !== undefined && Math.abs(o[p.x] - p.y) < 2)) continue;
        n++;
        const x = m.a * p.x + m.c * p.y + m.e;
        const y = m.b * p.x + m.d * p.y + m.f;
        const el = document.elementFromPoint(x, y);
        const hit = el?.closest('[data-hl]')?.getAttribute('data-hl');
        if (hit !== k && el?.closest('.ckx__mk') && el.matches('.ckx__dot, .ckx__tri')) under++;
        else if (hit !== k) out.push(`${i} (${p.x}, ${p.y}) → ${hit}`);
      }
      return { bad: out, n, under };
    }, [key, others] as const);
    expect(bad, `${at} ${key}`).toEqual([]);
    checked += n;
    covered += under;
  }
  expect(covered, at).toBeLessThanOrEqual(2);
  // 每个设定上查过的点不少（三条线一共 161 个采样点的三分之一左右）
  expect(checked, at).toBeGreaterThan(60);
}

test('each readout row lights its curve, its markers and its code lines, and pointing at a curve, a dot or a triangle lights the row', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  // 每个 key 在图里挂两组（线和热区、线上的记号）、一行读数；在解法里 sync、mem 各挂一行，async 两行
  for (const key of KEYS) {
    const fig = await open(page);
    const row = fig.locator(`.ckx__row-read[data-hl="${key}"]`);
    await row.scrollIntoViewIfNeeded();
    await point(row, mobile);
    await expect(fig.locator(`.ckx__set--${key}`), key).toHaveAttribute('data-hl-on', '');
    await expect(fig.locator(`.ckx__mk--${key}`), key).toHaveAttribute('data-hl-on', '');
    await expect(fig.locator('[data-hl-on]'), key).toHaveCount(3);
    const n = key === 'async' ? 2 : 1;
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(3 + n);
    await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`), key).toHaveCount(n);
    await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`).first(), key).toContainText(LINES[key]);
    if (key === 'async') await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`).nth(1)).toContainText('return max((lo + hi) / 2 * mtbf, write)');
    // 图例的三条线变淡（自己那一对除外），竖虚线和它的图例跟着 async，圆和三角的图例不变淡
    for (const p of PAIRS) {
      const on = p === key || p === 'best' || p === 'young' || (p === 'wall' && key === 'async');
      await expect(fig.locator(`.ckx__pair--${p}`), `${key} ${p}`).toHaveCSS('opacity', on ? '1' : '0.25');
    }
    await expect(fig.locator('line.ckx__wall--plot'), key).toHaveCSS('opacity', key === 'async' ? '1' : '0.25');
  }
  const fig = await open(page);
  const lit = fig.locator('.ckx__row-read[data-hl-on]');
  // 默认的设定：每条线上的点都落在自己的一组上
  await everyPointHitsItsOwn(page, fig, 'default');
  // 相邻两次指的 key 都不一样（触屏上再点一次同一个 key 会取消）
  const seq = [
    ['sync', curveOf(fig, 'sync'), 'ckx__hitband sync'],
    ['async', curveOf(fig, 'async'), 'ckx__hitband async'],
    ['mem', curveOf(fig, 'mem'), 'ckx__hitband mem'],
    ['sync', dotOf(fig, 'sync'), 'ckx__dot ckx__fill--sync sync'],
    ['mem', triOf(fig, 'mem'), 'ckx__tri ckx__fill--mem mem'],
    ['async', dotOf(fig, 'async'), 'ckx__dot ckx__fill--async async'],
    ['sync', triOf(fig, 'sync'), 'ckx__tri ckx__fill--sync sync'],
    ['mem', dotOf(fig, 'mem'), 'ckx__dot ckx__fill--mem mem'],
    ['async', triOf(fig, 'async'), 'ckx__tri ckx__fill--async async'],
  ] as const;
  for (const [key, el, want] of seq) {
    await pointAt(page, el, AT_X, want, mobile);
    await expect(lit, want).toHaveAttribute('data-hl', key);
    await expect(lit, want).toHaveCount(1);
  }
  if (mobile) {
    // 再点一次同一组就取消
    await pointAt(page, triOf(fig, 'async'), AT_X, 'ckx__tri ckx__fill--async async', mobile);
    await expect(lit).toHaveCount(0);
    await expect(fig.locator('[data-hl-on]')).toHaveCount(0);
  }
  // 卡数、保存时间拉到最大（异步保存顶在竖虚线上）和四个角，每条线上的点也都落在自己的一组上
  for (const at of [[4, 0, 3, 1], [0, 0, 0, 0], [4, 2, 3, 2], [0, 2, 0, 2], [4, 0, 0, 0]]) {
    await set(fig, at);
    await everyPointHitsItsOwn(page, fig, at.join(' '));
  }
  // 代码的一行也点亮图里的那一组
  await point(page.locator(`${CODE} .ac__ln[data-hl="mem"] span`).first(), mobile);
  await expect(fig.locator('.ckx__set--mem')).toHaveAttribute('data-hl-on', '');
  await expect(fig.locator('.ckx__mk--mem')).toHaveAttribute('data-hl-on', '');
  // 框、网格、竖虚线、看得见的线、图例和字都不接指针；热区接全部，圆和三角只接填充
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  for (const sel of ['rect.ckx__frame', 'line.ckx__grid', 'line.ckx__wall--plot', 'polyline.ckx__curve', 'line.ckx__swatch', 'circle.ckx__swatch', 'polygon.ckx__swatch', 'line.ckx__wall.ckx__swatch', 'text.ckx__name', 'text.ckx__title', 'text.ckx__tick'])
    expect(await pe(fig.locator(sel).first()), sel).toBe('none');
  expect(await pe(fig.locator('polygon.ckx__hitband').first())).toBe('all');
  for (const sel of ['.ckx__mk circle.ckx__dot', '.ckx__mk polygon.ckx__tri']) expect(await pe(fig.locator(sel).first()), sel).toBe('fill');
});

test('the code is the main region of the solution, the page has five questions and no 手撕 question, and every number in the answers, the prose and the callout is there', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/distributed/fault_tolerance.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def job_mtbf(m1, n):');
  for (const t of ['def young_interval(delta, mtbf):', 'def waste_first_order(tau, delta, mtbf, restart=0):', 'def lost_share(tau, mtbf, stall, restart=0, write=0):', 'def best_interval(mtbf, stall, write=0):', 'if mid + math.log1p(-mid) + x > 0:', 'def save_state(model, optimizer, scheduler, step, data_pos):', "'rng': torch.get_rng_state()", 'state = torch.load(io.BytesIO(blob), weights_only=True)', "torch.set_rng_state(state['rng'])"])
    await expect(code, t).toContainText(t);
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 6 个 @step，加上第 1 步之前的 def 一行
  expect(await code.locator('.ac__ln[data-hl]').evaluateAll((els) => els.map((el) => el.getAttribute('data-hl')))).toEqual(['async', 'sync', 'mem', 'async']);
  for (const t of ['def figure_readouts', 'def _js', 'def _pos', 'def make_run', 'def train', 'DATA_X', 'def figure_save']) await expect(code, t).not.toContainText(t);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  for (const [type, n] of [['概念', 2], ['计算', 1], ['对比', 1], ['开放', 1], ['手撕', 0]] as const) await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  expect(await page.locator('#interview .qi').evaluateAll((els) => els.map((el) => el.getAttribute('data-qid')))).toEqual(['fault-young', 'fault-calc', 'fault-ckpt', 'fault-compare', 'fault-100k']);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  const q = (id: string) => page.locator(`#interview .qi[data-qid="fault-${id}"]`);
  const has = async (loc: Locator, texts: readonly string[], maths: readonly string[]) => {
    for (const s of texts) await expect(loc, s).toContainText(s);
    for (const s of maths) await tex(loc, s);
  };
  const item = (id: string, head: string) => q(id).locator('.answer__body li').filter({ hasText: head });
  await has(item('young', '记账。'), ['（本页推的一阶近似）'], ['\\phi(\\tau) = \\delta/\\tau + \\tau/(2M) + R/M', '(\\tau/2 + R)/M']);
  await has(item('young', '最小。'), ['前两项合起来 10.54%（本页算的）'], ['\\tau^* = \\sqrt{2\\delta M}', '\\phi(\\tau^*) = \\sqrt{2\\delta/M} + R/M', '\\tau^* = \\sqrt{360} = 18.97']);
  await has(item('young', '谁写的。'), ['Young 1974 和 Daly 2006 的原文本页没有读到，只看了元数据。', '2410.18124 v1 §1 把 Young 的结果写成', '1302.3752 v2 §1 把含保存的周期写成', '把', '归给 Daly'], ['T_c = \\sqrt{2T_fT_s}', 'T_{\\text{opt}} = \\sqrt{2\\mu C} + C', '\\sqrt{2(\\mu + R)C} + C']);
  await has(item('young', '精确的模型。'), ['1302.3752 v2 §3', '那篇说这是精确值，Daly 2006 的式 (20) 是同一个式子', '（本页推的，见「推导」一节）'], ['Me^{R/M}(e^{(\\tau+\\delta)/M} - 1)', 'e^{(\\tau+\\delta)/M}(1 - \\tau/M) = 1']);
  await has(item('young', '比一阶短。'), ['18.31 分钟，丢 10.17%；在 Young 的 18.97 分钟上丢 10.18%', '（本页的测试核对）'], ['-u - \\ln(1 - u) = \\delta/M', 'u^2/2 + u^3/3 + \\dots']);
  await has(item('young', '什么时候不准。'), ['每张卡 50,000 小时时', '保存停 1 分钟、重启 10 分钟', '一阶估丢 25.8% + 33.3% = 59.2%，精确的最低点是 7.09 分钟、丢 45.3%（本页算的）', '每张卡 30,000 小时、保存 5 分钟时是 130%，精确的是 75.5%'], ['M = 30', '\\tau^* = 7.75']);
  await has(item('young', '追问：'), ['间隔只降到原来的 1/10，前两项升到原来的 10 倍'], ['\\delta/(2M)', '\\tau^{*2} = 2\\delta M']);
  await has(item('calc', '任务的 MTBF。'), ['约 3.05 小时（本页的模型）', '54 天（77,760 分钟）里有 419 次意外中断（2407.21783 v3 §3.3.4），平均 185.6 分钟一次', '§3.3.1 说最多用到 16K 张 H100', '每张卡约 50,677 小时（本页算的）'], ['M = M_1/N = 50000\\times60/16384 = 183.1']);
  await has(item('calc', 'Young 的间隔。'), ['各 5.23%，合起来 10.45%', '；一共 15.9%', '最低点 18.48 分钟，丢 14.87%'], ['\\tau^* = \\sqrt{2\\times1\\times183.1} = 19.14', 'R/M = 10/183.1 = 5.46\\%']);
  await has(item('calc', '停顿降到 0.1 分钟。'), ['前两项合起来 3.30%', '还是 5.46%，一共 8.77%（精确的最低点 5.99 分钟、丢 8.41%）'], ['\\tau^* = \\sqrt{2\\times0.1\\times183.1} = 6.05', '1/\\sqrt{10}']);
  await has(item('calc', '10 万张卡。'), ['一阶估 25.8% + 33.3% = 59.2%，精确的最低点 7.09 分钟、丢 45.3%（本页算的）', '每 18 分钟坏一次，相当于每张卡约 30,000 小时（本页算的）'], ['M = 50000\\times60/100000 = 30', '\\tau^* = \\sqrt{60} = 7.75']);
  await has(item('ckpt', '模型和优化器。'), ['每个参数一共 16 字节（见「ZeRO-1/2/3 与 FSDP」那一页）'], []);
  await has(item('ckpt', '学习率调度。'), ['LRScheduler.state_dict', 'param_groups', '每 3 步减半的 StepLR', '10 步以后的学习率都是 0.0025，不是 0.00125'], []);
  await has(item('ckpt', '随机数状态。'), ["2.12.0 是 'cuda'，2.15.0 是 None（取当前的加速器）", 'torch.cuda.get_rng_state_all'], []);
  await has(item('ckpt', '数据读到哪里、第几步。'), ['DataLoader、RandomSampler、DistributedSampler 都没有 state_dict', 'PaLM（2204.02311 v5 §5）', '（见「训练稳定性：loss spike、z-loss 与输出 logit 发散」那一页）'], []);
  await has(item('ckpt', '逐位一样。'), ['一口气训 10 步，和训 5 步、存、读进另一个 seed 建的对象、再训 5 步', '（v5 §5）'], []);
  await has(item('ckpt', '换卡数、换并行方式。'), ['get_state_dict', 'ByteCheckpoint（2407.20143 v4）', '平均降到原来的 1/54.20，保存、读取最多快 9.96 倍、8.80 倍', '表 4 里 128 张卡用 FSDP 微调 4B 的 vDiT 那一行', 'v1 的摘要是 529.22 倍和 3.51 倍'], []);
  const cmp = q('compare');
  await expect(cmp.locator('.qi__fig')).toHaveCount(1);
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  await has(item('compare', '异步保存。'), ['2402.15627 v1 §4.4', '这一段只要几秒', 'HDFS', '（默认是 CPU 内存）', '标着 experimental', '有进程组时还要有 CPU 的后端（gloo）'], []);
  await has(item('compare', '内存副本。'), ['（本页的图里取 1 分钟，示意）'], []);
  await has(item('compare', '最低点。'), ['（本页推的）'], ['\\tau^* = \\sqrt{2\\times\\text{停顿}\\times M}']);
  await has(
    item('compare', '在图上看。'),
    [
      '图是示意',
      '默认 1 万张卡、每张卡 30,000 小时、保存 1 分钟、从存储重启 10 分钟，整个任务平均 3.00 小时出一次故障',
      '同步保存的最低点 18.3 分钟、丢 15.0%',
      '异步保存（停 0.1 分钟、后台写 1 分钟）的最低点 5.93 分钟、丢 8.52%',
      '内存副本（停 0.1 分钟、重启 1 分钟）的最低点也是 5.93 分钟，丢 3.83%',
      '同步保存的最低点 10.3 分钟、丢 75.5%（一阶估是 130%）',
      '异步保存不受限的最低点 1.83 分钟比写一次的 5 分钟短，顶在 5.00 分钟，丢 51.3%',
      '内存副本 1.83 分钟、丢 15.0%',
    ],
    ['M = 18.0'],
  );
  await has(item('compare', '追问：'), ['2026 年的 2609.18178（2 位作者，只看了摘要）', '1.216B 参数', '最多多出 656.7%，占 32.5 GiB 主机内存，每小时往存储写 3.39 TB', '16 张 RTX 5880', 'Mistral-7B', '冷启动的 1.197 倍', 'NVRx', '1.194 倍（checkpoint 是 5 步以前的），18 步以前时是 1.698 倍'], []);
  await has(item('100k', '坏得更勤。'), ['同步恢复最多要 10 分钟，只剩 8 分钟训练，有效训练时间是 8/18 = 44%', 'SPARe（2603.00357 v3）', '最多 60 万张卡时', '少 40% 到 50%'], ['\\sqrt{10}']);
  await has(item('100k', '换掉容错的单位。'), ['FT-HSDP（2602.00277 v1）', 'FTAR', '98K 张 H100 上（12 份副本、每份 8,192 张卡、分在 4 栋楼）', '一共停了约 3 分钟，其中 60 秒是检测故障的超时', '这是分析，不是长时间跑出来的数', '256 张卡上训 3B 激活参数的 MoE'], ['(8 + 7\\times11/12)/18 = 80\\%']);
  await has(item('100k', '弹性。'), ['（默认 1:1）', '--max-restarts（默认 0）', '所有还活着的 worker 都被马上杀掉', 'WORLD_SIZE', '重启是整组重来'], []);
  await has(item('100k', '掉队者。'), ['2407.21783 v3 §3.3.4 说一个掉队者就能拖慢几千张卡', '约 0.5% 的机器明显慢', '慢约 10% 的几台机器', 'MFU 提高了约 0.7%', 'NCCL 默认 10 分钟超时（别的后端 30 分钟）', 'Kubernetes'], []);
  await has(item('100k', '指标。'), ['54 天里在 90% 以上', '2402.15627 v1 §6.3', 'ByteCheckpoint（2407.20143 v4 §1）叫它 ETTR', '（本页的读法）'], []);
  await has(item('100k', '别的指标呢？'), ['（doi 10.1145/3832783.3834462，11 位作者，只看了摘要）', 'ETPR', '三个月里的几千个训练任务', '同年 SIGCOMM 的一篇（doi 10.1145/3789240.3829152，41 位作者，只看了摘要）', '降到原来的 1/11'], ['O(N)']);
  await has(item('100k', '不停下来？'), ['2026 年的 2607.04749（6 位作者，只看了摘要）', 'Megatron-LM', '1/6.37 到 1/2.33', '同年的 2610.07593（12 位作者，只看了摘要）：v2 的摘要说', '最多 64 张 H100', '最多少用 50% 的卡', '基线的 90% 以上'], []);
  // 每个追问里报告论文的每一句都带「摘要说」
  for (const id of ['compare', '100k']) {
    for (const li of await q(id).locator('.answer__body li').filter({ hasText: '只看了摘要' }).all()) {
      const t = (await li.textContent())!.replace(/^追问：[^？]*？/, '');
      for (const s of t.split('。').filter((x) => x.trim())) expect(s, s).toContain('摘要说');
    }
  }
  const article = page.locator('.prose');
  await has(
    article,
    [
      '466 次中断，47 次是计划内的维护，419 次是意外的，约 78% 归到确认的或怀疑的硬件问题，GPU 的问题占 58.7%',
      '只有三次需要大量的人工介入',
      '有效训练时间在 90% 以上',
      '出了 loss spike 怎样回滚、跳数据，见「训练稳定性：loss spike、z-loss 与输出 logit 发散」那一页。',
      '要看 all-reduce 怎样同步梯度，见「集合通信与数据并行：通信原语、all-reduce 的算法与 DDP 的分桶」那一页。',
      'RL 训练里只恢复出故障的那个角色，见「RL 训练框架：verl、OpenRLHF、slime 与 AReaL 的架构」那一页。',
      '异步保存只停 0.1 分钟',
      '默认 1 万张卡、每张卡 30,000 小时、保存 1 分钟、从存储重启 10 分钟，整个任务平均 3.00 小时出一次故障，同步保存的最低点 18.3 分钟、丢 15.0%，异步保存 5.93 分钟、丢 8.52%，内存副本 5.93 分钟、丢 3.83%',
      '卡数拉到 10 万、保存拉到 5 分钟时，异步保存的最低点顶在竖虚线上',
      '图是示意',
      '内存副本假设也停 0.1 分钟，从别的节点的内存恢复只要 1 分钟',
      '（本页的模型）',
      '本页的测试按指数分布抽故障时刻模拟了三组设定',
      '最低点是 18.31 分钟，Young 的是 18.97 分钟',
      '（每组 10 万段）',
      '和每十倍 2000 个点的暴力搜索一样',
      'R 取 0、5、20 分钟时不动',
      '在 180 种设定上的读数逐个一样，读数离四舍五入的中点都在最后一位的 0.001 以外',
      '只用标准库的 decimal、io、math、numbers',
    ],
    [
      'M = \\frac{M_1}{N}',
      '\\phi(\\tau) &\\approx \\frac{\\delta}{\\tau} + \\frac{\\tau}{2M} + \\frac{R}{M}',
      '\\mathbb{E}_x &= M\\big(e^{x/M} - 1\\big)',
      'Me^{R/M}(e^{(\\tau+\\delta)/M} - 1)',
      'e^{(\\tau+\\delta)/M}\\Big(1 - \\frac{\\tau}{M}\\Big) &= 1',
      '\\frac{u^2}{2} + \\frac{u^3}{3} + \\dots &= \\frac{\\delta}{M}',
      '\\max(\\tau_{\\text{opt}}, w)',
      '-u - \\ln(1 - u) = \\delta/M',
    ],
  );
  // 「记号」：本页的字母，和另外五页、两篇论文的写法
  const note = page.locator('.prose p').filter({ hasText: '记号。' });
  await expect(note).toHaveCount(1);
  await has(
    note,
    [
      '是整个任务的 MTBF',
      '是异步保存后台写一次的时间',
      '「集合通信与数据并行：通信原语、all-reduce 的算法与 DDP 的分桶」那一页的',
      '是一次 all-reduce 里每张卡的缓冲区的字节数',
      '是第一个桶），',
      '个桶就绪的时刻。',
      '「流水线并行：GPipe、1F1B、交错调度、zero bubble 与 DualPipe」那一页的',
      '是为一个 B、一个 W 存的激活，',
      '是 GPipe 论文里的 micro-batch 数。',
      '「ZeRO-1/2/3 与 FSDP」那一页的',
      '是数据并行的卡数，本页的',
      '「参数量与 FLOPs（6ND）」那一页和「RL 训练框架：verl、OpenRLHF、slime 与 AReaL 的架构」那一页的',
      '是参数个数。',
    ],
    ['M = M_1/N', 'T_f', 'T_s', '\\mu', 'M_i', 'R_i', 'M_B', 'M_W', '\\mathbb{E}_x'],
  );
  // 速览的三个数
  await expect(page.locator('#overview .stat__v')).toHaveText(['√(2δM)', '419 次', '44% → 80%']);
  // 2026 年 6 月以后的论文只在答案里，速览、正文（含说明框）和图里都没有
  for (const id of WINDOW) {
    await expect(article, id).not.toContainText(id);
    await expect(page.locator('#overview'), id).not.toContainText(id);
    await expect(page.locator(FIG), id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
});

test('the curves, the dots and the triangles take their colours, and pointing lights them in --link-hl in both themes', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'strokeDasharray' | 'strokeWidth') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const CLEAR = 'rgba(0, 0, 0, 0)';
  for (const scheme of ['dark', 'light'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    const fig = await open(page);
    const [accent, ok, text, text2, surface, hl] = await Promise.all(['--accent', '--ok', '--text', '--text-2', '--surface', '--link-hl'].map((t) => tokenColor(page, t)));
    // 点亮的描边和每一种填色、线色都不一样（不用 --warn 填色）
    for (const c of [accent, ok, text, text2]) expect(hl, scheme).not.toBe(c);
    const COLOR = { sync: accent, async: ok, mem: text } as const;
    const DASH = { sync: 'none', async: '4px, 3px', mem: 'none' } as const;
    for (const k of KEYS) {
      expect([await style(curveOf(fig, k), 'stroke'), await style(curveOf(fig, k), 'strokeDasharray'), await style(curveOf(fig, k), 'strokeWidth')], `${scheme} ${k}`).toEqual([COLOR[k], DASH[k], '1.5px']);
      expect([await style(dotOf(fig, k), 'fill'), await style(dotOf(fig, k), 'stroke'), await style(dotOf(fig, k), 'strokeWidth')], `${scheme} ${k}`).toEqual([COLOR[k], surface, '0.75px']);
      expect([await style(triOf(fig, k), 'fill'), await style(triOf(fig, k), 'stroke')], `${scheme} ${k}`).toEqual([COLOR[k], surface]);
      const band = fig.locator(`.ckx__set--${k} polygon.ckx__hitband`);
      expect([await style(band, 'fill'), await style(band, 'stroke'), await style(band, 'strokeWidth')], `${scheme} ${k}`).toEqual([CLEAR, 'none', '0px']);
    }
    const wall = fig.locator('line.ckx__wall--plot');
    expect([await style(wall, 'stroke'), await style(wall, 'strokeDasharray')], scheme).toEqual([ok, '2px, 2px']);
    // 图例的线和图里的一样；最低点和三角的图例是灰的；竖虚线的图例是绿色虚线
    const sw = fig.locator('.ckx__key line.ckx__swatch');
    expect(await sw.evaluateAll((els) => els.map((el) => `${getComputedStyle(el).stroke} ${getComputedStyle(el).strokeDasharray}`)), scheme).toEqual([`${accent} none`, `${ok} 4px, 3px`, `${text} none`, `${ok} 2px, 2px`]);
    expect([await style(fig.locator('.ckx__key circle.ckx__swatch'), 'fill'), await style(fig.locator('.ckx__key polygon.ckx__swatch'), 'fill')], scheme).toEqual([text2, text2]);
    await expect(fig.locator('.ckx__key text')).toHaveText(['同步保存', '异步保存', '内存副本', '曲线的最低点', 'Young 的一阶估计', '异步保存要 τ ≥ δ']);
    const row = (key: string) => fig.locator(`.ckx__row-read[data-hl="${key}"]`);
    for (const k of KEYS) await expect(row(k), scheme).toHaveCSS('background-color', CLEAR);
    await expect(fig.locator('[data-v="syncBest"]'), scheme).toHaveCSS('color', accent);
    // 指着异步保存的线：它变成 2.5px 的 --link-hl，它的圆和三角描 1.5px 的 --link-hl、填色不变，热区仍然透明、描边宽 0
    await pointAt(page, curveOf(fig, 'async'), AT_X, 'ckx__hitband async', mobile);
    await expect(curveOf(fig, 'async'), scheme).toHaveCSS('stroke', hl);
    await expect(curveOf(fig, 'async'), scheme).toHaveCSS('stroke-width', '2.5px');
    for (const el of [dotOf(fig, 'async'), triOf(fig, 'async')]) {
      await expect(el, scheme).toHaveCSS('stroke', hl);
      await expect(el, scheme).toHaveCSS('stroke-width', '1.5px');
      await expect(el, scheme).toHaveCSS('fill', ok);
    }
    const band = fig.locator('.ckx__set--async polygon.ckx__hitband');
    await expect(band, scheme).toHaveCSS('stroke', 'none');
    await expect(band, scheme).toHaveCSS('stroke-width', '0px');
    await expect(band, scheme).toHaveCSS('fill', CLEAR);
    expect(await style(curveOf(fig, 'sync'), 'stroke'), scheme).toBe(accent);
    expect(await style(dotOf(fig, 'sync'), 'stroke'), scheme).toBe(surface);
    await expect(row('async'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(fig.locator('.ckx__set--sync'), scheme).toHaveCSS('opacity', '0.25');
    await expect(wall, scheme).toHaveCSS('opacity', '1');
    // 指着同步保存的圆：线和记号点亮，竖虚线变淡
    await pointAt(page, dotOf(fig, 'sync'), AT_X, 'ckx__dot ckx__fill--sync sync', mobile);
    await expect(curveOf(fig, 'sync'), scheme).toHaveCSS('stroke', hl);
    await expect(dotOf(fig, 'sync'), scheme).toHaveCSS('stroke-width', '1.5px');
    await expect(dotOf(fig, 'sync'), scheme).toHaveCSS('fill', accent);
    await expect(wall, scheme).toHaveCSS('opacity', '0.25');
    // 指着内存副本的三角
    await pointAt(page, triOf(fig, 'mem'), AT_X, 'ckx__tri ckx__fill--mem mem', mobile);
    await expect(triOf(fig, 'mem'), scheme).toHaveCSS('stroke', hl);
    await expect(curveOf(fig, 'mem'), scheme).toHaveCSS('stroke-width', '2.5px');
    await expect(triOf(fig, 'mem'), scheme).toHaveCSS('fill', text);
  }
});

/** 出了画板的字、压在一起的字 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.ckx svg').evaluate((svg: SVGSVGElement) => {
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
  await expect(fig.locator('text.ckx__tick')).toHaveText(['1%', '10%', '100%', '0.1', '1', '10', '100', '1000', 'checkpoint 间隔 τ（分钟，对数刻度）']);
  await expect(fig.locator('.ckx__note')).toContainText('示意：卡数、故障间隔和三种保存方式的时间都是随手取的');
  await expect(fig.locator('.ckx__note')).toContainText('1302.3752 v2 §3');
  await expect(fig.locator('.ckx__note')).toContainText('所以 τ ≥ δ（竖虚线）');
  for (const at of [[2, 0, 1, 1], [0, 0, 0, 0], [4, 2, 3, 2], [4, 0, 3, 0], [0, 2, 0, 2]]) {
    await set(fig, at);
    expect(await stray(fig), at.join(' ')).toEqual([]);
  }
  await expectFiguresFit(page);
});

test('the glossary MTBF and ETTR point here, four pages list it as related both ways, two point here, two name its letters, and it is the tenth page of the module', async ({ page }) => {
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['parallelism-planning', 'training-stability', 'collectives-ddp', 'rl-frameworks']);
  // MTBF、ETTR 的详解就是本页
  await expect(page.locator('#gl-mtbf .gl-pop__link')).toHaveCount(0);
  await expect(page.locator('#gl-mtbf .gl-pop__desc')).toHaveText('平均多久出一次故障。N 张卡各自独立、按指数分布出故障时，整个任务的 MTBF 是一张卡的 1/N，卡越多坏得越勤；checkpoint 的间隔按它来定。');
  await expect(page.locator('#gl-ettr .gl-pop__link')).toHaveCount(0);
  await expect(page.locator('#gl-ettr .gl-pop__desc')).toHaveText('一个训练任务真正在做有用训练的时间和它经过的墙钟时间之比，出故障、重启、保存 checkpoint 停下的时间都不算有效。');
  const CASES = [
    ['pretraining/training-stability/', 'stability-handle', `训练中途机器坏了时多久存一次 checkpoint、要存哪些东西才能逐位接上，见${TITLE}。`],
    ['rl-gym/rl-frameworks/', 'rlfw-tradeoffs', `预训练时怎样按故障间隔定 checkpoint 的间隔、怎样只重启坏掉的那一份数据并行副本，见${TITLE}。`],
    ['distributed/collectives-ddp/', null, ''],
    ['distributed/parallelism-planning/', null, ''],
  ] as const;
  for (const [p, qid, text] of CASES) {
    await page.goto(p);
    if (qid) await expect(page.locator(`#interview .qi[data-qid="${qid}"]`).filter({ hasText: text }), p).toHaveCount(1);
    await expect(page.locator('#related a[href$="distributed/fault-tolerance/"]'), p).toHaveCount(1);
  }
  // 本页的「记号」点名的两页，它们的「记号」也说了本页的 M、M_1（collectives-ddp 还说了 R）
  for (const [p, texts, maths] of [
    ['distributed/collectives-ddp/', ['的', '是整个任务平均多久出一次故障，', '是一张卡的，', '是出故障以后重启的时间，和本页的', '不是一回事）。'], ['M_1', 'R_i']],
    ['distributed/pipeline-parallel/', ['的', '是整个任务平均多久出一次故障，', '是一张卡的），'], ['M_1', 'M_B']],
  ] as const) {
    await page.goto(p);
    const note = page.locator('.prose p').filter({ hasText: `${TITLE}的` });
    await expect(note, p).toHaveCount(1);
    for (const t of texts) await expect(note, `${p} ${t}`).toContainText(t);
    for (const s of maths) await tex(note, s);
  }
  await page.goto('distributed/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 10)).toEqual(['collectives-ddp', 'zero-fsdp', 'tensor-parallel', 'activation-recompute', 'pipeline-parallel', 'context-parallel', 'expert-parallel', 'fp8-training', 'parallelism-planning', 'fault-tolerance']);
  // 没有手撕题，但正文有「手撕」一节，卡片也写「含手撕」
  await expect(page.locator('article[data-topic="fault-tolerance"]')).toContainText('5 道面试题 · 含手撕');
  // 首页的「分布式训练 / Infra」卡片：10 个知识点、6 + 6 + 6 + 5 + 6 + 5 + 5 + 5 + 6 + 5 = 55 道题
  await page.goto('');
  await expect(page.locator('a[data-module="distributed"]')).toContainText('10 个知识点 · 55 题');
});
```

指线、圆和三角之前先用 `elementFromPoint` 确认指针下最上面的是它自己的那一组（线的热区是剪开的透明带子，圆和三角按填充接指针）。每条线上每隔两个点取一个查一遍，不查线的两端、离画图区上沿不到 1 的点和离别的线不到 2 的点（带子在那里剪到两条线的中点，两条线也看不出分开）；别的线的圆和三角盖住这条线的一小段时，指针落在那个记号上（看得见的也是它），每个设定上最多 2 个（规划时 1,000 张卡、30,000 小时、保存 0.5 分钟、重启 5 分钟时，内存副本的三角盖住了异步保存的线上的一个点）。

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/fault-tolerance.spec.ts`
Expected：`145 page(s) built`；`12 failed`（页面还不存在；用到图的测试要等到 `test.slow()` 的超时）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/distributed/fault-tolerance.mdx`（`updated` 换成实施当天）：

```markdown
---
title: 大规模训练的容错：checkpoint 间隔、异步保存、弹性与掉队者
module: distributed
order: 10
summary: 同步训练里一张卡坏了，整个任务都要停下来、从上一个 checkpoint 重来。N 张卡各自独立、按指数分布出故障时，整个任务平均 M₁/N 出一次故障，卡越多坏得越勤。每算 τ 停 δ 存一次 checkpoint，一阶近似下丢掉的墙钟时间占 δ/τ + τ/(2M) + R/M，Young 的间隔 √(2δM) 让它最小；按指数分布精确地算，最低点比它短一点，和重启时间 R 无关。缩短停顿靠异步保存（只停拷到主机内存的那一下，后台再写到存储），缩短重启靠从内存里的副本恢复。能逐位接着训的 checkpoint 除了模型和优化器，还要存学习率调度、随机数状态和数据读到哪里。到十万张卡时，容错的单位要从整个任务换成一份数据并行的副本，还要找出还活着但慢的掉队者。
keyPoints:
  - '整个任务多久坏一次：同步训练里一张卡出故障就可能要重启整个任务（2407.21783 v3 §3.3.4）。$N$ 张卡各自独立、按指数分布出故障、每张卡平均 $M_1$ 出一次时，整个任务平均 $M = M_1/N$ 出一次（本页的模型）。Llama 3 405B 预训练的 54 天里有 466 次中断，419 次是意外的，其中约 78% 归到确认的或怀疑的硬件问题。'
  - 'Young 的一阶间隔：每算 $\tau$ 停 $\delta$ 存一次，出故障时平均丢半个间隔、再花 $R$ 重启，丢掉的比例约是 $\delta/\tau + \tau/(2M) + R/M$，在 $\tau^* = \sqrt{2\delta M}$ 最小，那里前两项相等，合起来是 $\sqrt{2\delta/M}$（2410.18124 v1 §1 把 Young 的式子写成 $T_c = \sqrt{2T_fT_s}$）。$\delta$ 降到原来的 1/10，$\tau^*$ 和前两项都降到原来的 $1/\sqrt{10}$。'
  - '精确的指数模型（1302.3752 v2 §3，不计等机器修好的时间时就是它引的 Daly 2006 的式 (20)）：丢掉的比例是 $1 - \tau/(Me^{R/M}(e^{(\tau+\delta)/M} - 1))$，最低点满足 $e^{(\tau+\delta)/M}(1 - \tau/M) = 1$，比 $\sqrt{2\delta M}$ 短，和 $R$ 无关（本页推的）。$\tau$、$\delta$、$R$ 不比 $M$ 小很多时一阶估不准，10 万张卡、$M = 30$ 分钟时一阶估是 59.2%，精确的是 45.3%。'
  - '缩短停顿和重启：异步保存只停拷到主机内存的那一下，后台写到存储，下一次保存要等它写完，所以 $\tau$ 不能比写一次短（2402.15627 v1 §4.4 的两段式）；`torch` 2.12.0 和 2.15.0 的 `async_save` 默认在返回之前拷完。从别的节点内存里的副本恢复，重启不用从存储读（本页的图里取 1 分钟，示意）。'
  - '接着训和更大的规模：checkpoint 要存模型、优化器、学习率调度、随机数状态、第几步和数据读到哪里（`torch` 2.12.0 和 2.15.0 的 `DataLoader` 没有 `state_dict`）。十万张卡时 `FT-HSDP`（2602.00277 v1）只重启坏掉的那一份数据并行副本，按它的分析有效训练时间从 44% 升到 80%；还活着但慢的掉队者要另外找（2407.21783 v3 §3.3.4、2402.15627 v1 §5.1）。'
stats:
  - { value: "√(2δM)", label: "Young 的一阶 checkpoint 间隔，δ 是保存时训练停下的时间，M 是整个任务平均多久出一次故障（2410.18124 v1 §1 的写法换了字母）" }
  - { value: "419 次", label: "Llama 3 405B 预训练 54 天里意外中断的次数，一共 466 次，47 次是计划内的（2407.21783 v3 §3.3.4）" }
  - { value: "44% → 80%", label: "10 万张卡上按每 18 分钟坏一次、修 10 分钟、12 份副本分析的有效训练时间，整个任务重启对只重启坏掉的那一份数据并行副本（2602.00277 v1 §6.1）" }
questions:
  - id: fault-young
    type: 概念
    q: Young 的一阶 checkpoint 间隔 $\sqrt{2\delta M}$ 是怎么推出来的？那时丢掉多少时间？什么时候这个估计不准，精确地算，最低点在哪？
    a: |
      - **记账。** 每算 $\tau$ 停 $\delta$ 存一次，存 checkpoint 占墙钟时间的约 $\delta/\tau$。整个任务平均 $M$ 出一次故障；出故障时丢掉上次存好以后算的，平均半个间隔 $\tau/2$（$\tau \ll M$ 时故障落在一个间隔里的位置差不多均匀），再花 $R$ 重启，所以每单位时间约丢 $(\tau/2 + R)/M$。合起来丢掉的比例约是 $\phi(\tau) = \delta/\tau + \tau/(2M) + R/M$（本页推的一阶近似）。
      - **最小。** $\phi'(\tau) = -\delta/\tau^2 + 1/(2M) = 0$，$\tau^* = \sqrt{2\delta M}$；这时 $\delta/\tau^* = \tau^*/(2M)$，前两项相等，$\phi(\tau^*) = \sqrt{2\delta/M} + R/M$。$R$ 不影响 $\tau^*$。$\delta = 1$ 分钟、$M = 180$ 分钟时 $\tau^* = \sqrt{360} = 18.97$ 分钟，前两项合起来 10.54%（本页算的）。
      - **谁写的。** Young 1974 和 Daly 2006 的原文本页没有读到，只看了元数据。2410.18124 v1 §1 把 Young 的结果写成 $T_c = \sqrt{2T_fT_s}$（$T_f$ 是平均故障间隔，$T_s$ 是露在外面的保存时间）。1302.3752 v2 §1 把含保存的周期写成 $T_{\text{opt}} = \sqrt{2\mu C} + C$，说这是 Young 的式子，把 $\sqrt{2(\mu + R)C} + C$ 归给 Daly。去掉周期里的保存，算的时间都是 $\sqrt{2\times\text{保存}\times\text{MTBF}}$，和这里的 $\tau^*$ 一样。
      - **精确的模型。** 1302.3752 v2 §3：故障按指数分布来、存和重启时也会出故障时，算 $\tau$ 的期望墙钟时间是 $Me^{R/M}(e^{(\tau+\delta)/M} - 1)$（不计等机器修好的时间），那篇说这是精确值，Daly 2006 的式 (20) 是同一个式子。丢掉的比例是 $1 - \tau/(Me^{R/M}(e^{(\tau+\delta)/M} - 1))$，最低点满足 $e^{(\tau+\delta)/M}(1 - \tau/M) = 1$，$R$ 只乘一个常数 $e^{R/M}$，不动最低点（本页推的，见「推导」一节）。
      - **比一阶短。** 令 $u = \tau/M$，最低点的方程是 $-u - \ln(1 - u) = \delta/M$，左边是 $u^2/2 + u^3/3 + \dots$；只留第一项就是 $\tau^* = \sqrt{2\delta M}$，后面的项都是正的，所以精确的最低点短一点。$\delta = 1$、$M = 180$ 分钟、不计重启时它是 18.31 分钟，丢 10.17%；在 Young 的 18.97 分钟上丢 10.18%，最低点附近很平（本页的测试核对）。
      - **什么时候不准。** 一阶近似要 $\tau$、$\delta$、$R$ 都比 $M$ 小很多。卡多了 $M$ 变短：10 万张卡、每张卡 50,000 小时时 $M = 30$ 分钟，保存停 1 分钟、重启 10 分钟，$\tau^* = 7.75$ 分钟，一阶估丢 25.8% + 33.3% = 59.2%，精确的最低点是 7.09 分钟、丢 45.3%（本页算的）。$M$ 只有十几分钟、保存要几分钟时一阶估会超过 100%，本页的图里 10 万张卡、每张卡 30,000 小时、保存 5 分钟时是 130%，精确的是 75.5%。
      - **追问：为什么间隔和 $\sqrt{M}$ 成正比，不和 $M$ 成正比？** 存得勤，每次停 $\delta$ 的开销 $\delta/\tau$ 大；隔得久，出故障丢的 $\tau/(2M)$ 大。两项一个随 $\tau$ 下降、一个随 $\tau$ 上升，乘积 $\delta/(2M)$ 和 $\tau$ 无关，最低点在两项相等处，$\tau^{*2} = 2\delta M$。所以卡多 100 倍、$M$ 降到原来的 1/100 时，间隔只降到原来的 1/10，前两项升到原来的 10 倍。
  - id: fault-calc
    type: 计算
    q: 一个任务用 16,384 张卡，每张卡平均 50,000 小时出一次故障（示意），故障各自独立、按指数分布。保存一次 checkpoint 训练停 1 分钟，出故障后重启要 10 分钟。整个任务平均多久坏一次？Young 的间隔是多少，一阶估丢掉多少时间？保存的停顿降到 0.1 分钟（6 秒）呢？卡数换成 10 万张呢？
    a: |
      - **任务的 MTBF。** $M = M_1/N = 50000\times60/16384 = 183.1$ 分钟，约 3.05 小时（本页的模型）。作为对照，Llama 3 405B 预训练的 54 天（77,760 分钟）里有 419 次意外中断（2407.21783 v3 §3.3.4），平均 185.6 分钟一次；按 16,384 张卡摊（§3.3.1 说最多用到 16K 张 H100），每张卡约 50,677 小时（本页算的）。这只是数量级的对照，中断不全是卡坏了，也不一定每次都用着全部的卡。
      - **Young 的间隔。** $\tau^* = \sqrt{2\times1\times183.1} = 19.14$ 分钟。一阶估里 $\delta/\tau^*$ 和 $\tau^*/(2M)$ 各 5.23%，合起来 10.45%；重启 $R/M = 10/183.1 = 5.46\%$；一共 15.9%。按精确的指数模型（本页的图用的模型），最低点 18.48 分钟，丢 14.87%。
      - **停顿降到 0.1 分钟。** $\tau^* = \sqrt{2\times0.1\times183.1} = 6.05$ 分钟，降到原来的 $1/\sqrt{10}$；前两项合起来 3.30%，也降到原来的 $1/\sqrt{10}$；重启那一项不变，还是 5.46%，一共 8.77%（精确的最低点 5.99 分钟、丢 8.41%）。停顿小了以后重启占了大头，再要少丢就得缩短 $R$，或者出故障时别让整个任务重启。
      - **10 万张卡。** $M = 50000\times60/100000 = 30$ 分钟，$\tau^* = \sqrt{60} = 7.75$ 分钟；一阶估 25.8% + 33.3% = 59.2%，精确的最低点 7.09 分钟、丢 45.3%（本页算的）。$\tau$、$R$ 和 $M$ 差不多大时，一阶估的「平均丢半个间隔」「存和重启的时候不出故障」都不成立了。2602.00277 v1 §1 说按他们的估计 10 万张卡上每 18 分钟坏一次，相当于每张卡约 30,000 小时（本页算的）。
  - id: fault-ckpt
    type: 概念
    q: 一个能逐位接着训的 checkpoint 要存哪些东西？少存一样会怎样？换了卡数或并行方式还能加载吗？
    a: |
      - **模型和优化器。** 参数和优化器的状态（Adam 的两个矩和步数）。只存参数、用新建的优化器接着训，两个矩从 0 开始，每一步更新的大小和方向都变了。混合精度时还要存 FP32 的主参数，每个参数一共 16 字节（见「ZeRO-1/2/3 与 FSDP」那一页）。
      - **学习率调度。** `torch` 2.12.0 和 2.15.0 的 `LRScheduler.state_dict` 存 `self.__dict__` 里除了优化器的每一项（`last_epoch` 这些）；学习率本身存在优化器的 `param_groups` 里，调度器每一步在它上面乘。本页的测试用每 3 步减半的 `StepLR`，少读调度器或少读优化器，10 步以后的学习率都是 0.0025，不是 0.00125。
      - **随机数状态。** dropout 的 mask、数据的打乱都从随机数发生器来。本页的玩具模型带 dropout，少恢复 CPU 随机数发生器的状态，接着训的参数就对不上。GPU 上每张卡还有自己的发生器（`torch.cuda.get_rng_state_all`）；`torch.random.fork_rng` 的 `device_type` 默认值 2.12.0 是 `'cuda'`，2.15.0 是 `None`（取当前的加速器）。
      - **数据读到哪里、第几步。** `torch` 2.12.0 和 2.15.0 的 `DataLoader`、`RandomSampler`、`DistributedSampler` 都没有 `state_dict`，读到第几条要自己存。PaLM（2204.02311 v5 §5）的数据管线让一个 batch 的内容只由步数决定，训练从任何 checkpoint 起都逐位可复现；回滚、跳数据的对照就是这样做出来的（见「训练稳定性：loss spike、z-loss 与输出 logit 发散」那一页）。
      - **逐位一样。** 本页的测试在 CPU 上用 float32：一口气训 10 步，和训 5 步、存、读进另一个 seed 建的对象、再训 5 步，参数、Adam 的状态、学习率和随机数状态逐位一样；少存随机数状态、数据位置、优化器或调度器的任何一样都对不上。GPU 上还要算子本身确定（同样的输入每次给出同样的结果），PaLM 靠逐位确定的建模框架（v5 §5）。
      - **换卡数、换并行方式。** `torch` 2.12.0 和 2.15.0 的 `torch.distributed.checkpoint.save` 让每个 rank 只存本地的分片，换了切法就要按新的切法重新切。`get_state_dict` 的文档说，它给出的模型和优化器的 `state_dict` 能按别的卡数、别的并行方式重新切；默认的读计划用多次读凑出新的分片。ByteCheckpoint（2407.20143 v4）的摘要说，训练恢复、换资源和换并行配置都要把分布式的 checkpoint 从一种并行方式重新切到另一种，它用和并行方式无关的表示，在读的时候重新切。和 `DCP`、Megatron 的分布式 checkpoint 比，训练的停顿平均降到原来的 1/54.20，保存、读取最多快 9.96 倍、8.80 倍（这两个都是表 4 里 128 张卡用 FSDP 微调 4B 的 vDiT 那一行；v1 的摘要是 529.22 倍和 3.51 倍）。
  - id: fault-compare
    type: 对比
    q: 对照本页「图示」一节，同步保存、异步保存和内存副本各省掉了哪一段时间？三条曲线的最低点为什么不一样？异步保存什么时候不能按最低点存？
    a: |
      - **同步保存。** 训练停下来，等 checkpoint 写到存储才接着算，每次停 $\delta$；出故障后从存储读回来，重启要 $R$。
      - **异步保存。** 训练只停拷到主机内存的那一下，后台再写到存储。2402.15627 v1 §4.4 先把每张卡上的状态写到主机内存，优化了 PyTorch 的序列化、用了 pinned memory 以后这一段只要几秒，再由后台进程写到 `HDFS`。`torch` 2.12.0 和 2.15.0 的 `async_save` 文档说它先把 `state_dict` 拷到暂存的地方（默认是 CPU 内存），再在另一个线程里 `save`，标着 experimental；源码里默认的暂存四个开关都关着，拷到 CPU 这一段在 `async_save` 返回之前做完，后台只做序列化和写，有进程组时还要有 CPU 的后端（`gloo`）。下一次保存要等上一次写完，所以间隔不能比写一次短。
      - **内存副本。** 停顿和异步保存一样小，出故障后从别的节点内存里的副本读回来，不用从存储读，重启也短（本页的图里取 1 分钟，示意）。
      - **最低点。** 一阶估里 $\tau^* = \sqrt{2\times\text{停顿}\times M}$：异步保存和内存副本的停顿一样，最低点也一样；$R$ 只把整条曲线往上推，不动最低点，精确的模型也是这样（本页推的）。同步保存停得久，最低点靠右、整条曲线高。异步保存不受限的最低点比写一次短时，它顶在写一次的时间上。
      - **在图上看。** 图是示意，卡数、故障间隔和三种保存方式的时间都是随手取的。默认 1 万张卡、每张卡 30,000 小时、保存 1 分钟、从存储重启 10 分钟，整个任务平均 3.00 小时出一次故障。同步保存的最低点 18.3 分钟、丢 15.0%；异步保存（停 0.1 分钟、后台写 1 分钟）的最低点 5.93 分钟、丢 8.52%；内存副本（停 0.1 分钟、重启 1 分钟）的最低点也是 5.93 分钟，丢 3.83%。卡数拉到 10 万、保存拉到 5 分钟时 $M = 18.0$ 分钟，同步保存的最低点 10.3 分钟、丢 75.5%（一阶估是 130%）；异步保存不受限的最低点 1.83 分钟比写一次的 5 分钟短，顶在 5.00 分钟，丢 51.3%；内存副本 1.83 分钟、丢 15.0%。
      - **追问：异步保存有什么代价？** 2026 年的 2609.18178（2 位作者，只看了摘要）：摘要说，在一个 1.216B 参数的 decoder 上，每次更新都异步存一次时延迟最多多出 656.7%，占 32.5 GiB 主机内存，每小时往存储写 3.39 TB。摘要说，通信在一个已经提交的 optimizer step 上失败时显存里的状态还是好的，接不下去是因为 FSDP 这类框架在模块的包装和参数层级里缓存了通信句柄；它重新绑定这些引用，在 16 张 `RTX 5880` 上全参数训 `Mistral-7B` 时不用回放 checkpoint，整个训练的有效吞吐是冷启动的 1.197 倍，是从 `NVRx` 的 checkpoint 恢复的 1.194 倍（checkpoint 是 5 步以前的），18 步以前时是 1.698 倍。
  - id: fault-100k
    type: 开放
    q: 训练从 1 万张卡扩到 10 万张卡，容错要怎样变？
    a: |
      - **坏得更勤。** 卡多 10 倍，$M$ 降到原来的 1/10，一阶估里前两项升到原来的 $\sqrt{10}$ 倍，$R/M$ 升到原来的 10 倍；要拉起、初始化的进程也更多。2602.00277 v1 §1 说，按他们的估计 10 万张卡上每 18 分钟坏一次，同步恢复最多要 10 分钟，只剩 8 分钟训练，有效训练时间是 8/18 = 44%。`SPARe`（2603.00357 v3）的摘要说，十万张卡以上时故障是常态，重启的开销可能占训练墙钟时间的大头；它把冗余和 checkpoint 一起优化，摘要说最多 60 万张卡时，训练用的时间比传统的复制少 40% 到 50%。
      - **换掉容错的单位。** `FT-HSDP`（2602.00277 v1）把数据并行的副本当作容错的单位：出故障时只把含坏卡的那一份副本下线重启，别的副本接着训；副本之间用它的 `FTAR` 做梯度的 all-reduce（CPU 管加人、减人这些控制，GPU 传数据），恢复的副本用不阻塞的追赶协议接回来。§6.1 在 98K 张 H100 上（12 份副本、每份 8,192 张卡、分在 4 栋楼）杀掉一份再接回来，一共停了约 3 分钟，其中 60 秒是检测故障的超时；按每 18 分钟坏一次、修好一份要 10 分钟、12 份副本分析，有效训练时间是 $(8 + 7\times11/12)/18 = 80\%$。这是分析，不是长时间跑出来的数。§6.2 在 256 张卡上训 3B 激活参数的 MoE，说这样恢复对最终模型的质量没有明显的影响。
      - **弹性。** `torch` 2.12.0 和 2.15.0 的 `torchrun` 的 `--nnodes` 可以写成节点数的范围（默认 `1:1`），`--max-restarts`（默认 0）是最多重启几次。它的说明写着，出故障或成员变化时所有还活着的 worker 都被马上杀掉，要自己存好 checkpoint；节点数可变时不要写死 `WORLD_SIZE`。也就是说，重启是整组重来，不是原地接着算。
      - **掉队者。** 还活着但慢的卡不报错，却让所有卡等它。2407.21783 v3 §3.3.4 说一个掉队者就能拖慢几千张卡，常表现为通信在跑但慢，他们先查几个进程组里最可疑的通信。2402.15627 v1 §5.1 在热力图上看到约 0.5% 的机器明显慢，训练的效率由最慢的机器决定；§6.3 把前向比别的 rank 慢约 10% 的几台机器去掉以后，MFU 提高了约 0.7%。卡死靠超时发现：`torch` 2.12.0 和 2.15.0 的 `init_process_group` 文档说 NCCL 默认 10 分钟超时（别的后端 30 分钟），超时以后异步中止、进程退出；2402.15627 v1 §4.1 用心跳和自检找出坏机器，交给 Kubernetes 换掉。
      - **指标。** 2407.21783 v3 §3.3.4 的有效训练时间是有用训练的时间除以经过的时间，54 天里在 90% 以上；2402.15627 v1 §6.3 的是迭代数乘每次迭代的时间、再除以总的训练时间，在 90% 以上；ByteCheckpoint（2407.20143 v4 §1）叫它 ETTR，是有用训练的时间和墙钟时间之比。按这几种定义，一步变慢不算丢掉的时间（本页的读法），掉队者要另看每一步的吞吐或 MFU。
      - **追问：别的指标呢？** 2026 年 `ASE` 的一篇（doi `10.1145/3832783.3834462`，11 位作者，只看了摘要）：摘要说，ETTR 这类指标主要算故障和重启丢的时间，不直接反映还活着、进展很慢的任务；它提出 `ETPR`，把生产率的损失拆成开始执行之前的损失、分配了却没在做有用计算的时间和执行质量的下降，在快手的生产集群上看了三个月里的几千个训练任务。摘要说，生产率主要损失在 fail-stop 和 fail-hang 的诊断和恢复上，还有让故障更难定位的 fail-slow。同年 `SIGCOMM` 的一篇（doi `10.1145/3789240.3829152`，41 位作者，只看了摘要）：摘要说，十万多张卡上硬件故障从例外变成常事，初始化、资源管理这些原来很轻的操作也变难了；它提前建好进程组、用 $O(N)$ 的拓扑发现，把启动时间降到原来的 1/11。
      - **追问：卡数变了能不能不停下来？** 2026 年的 2607.04749（6 位作者，只看了摘要）：摘要说，现有的弹性训练靠 checkpoint，把完整的状态存到存储、换了资源再读回来，迁移时所有的卡都停着；它按状态在哪张卡上，直接在卡之间点对点地搬，集成在 `Megatron-LM` 里，迁移的开销是基于 checkpoint 的方法的 1/6.37 到 1/2.33。同年的 2610.07593（12 位作者，只看了摘要）：v2 的摘要说，它用显存的超额分配让分布式训练在更少的卡上跑，在最多 64 张 H100、`RoCE` 互联上，比放得下训练状态的最少卡数最多少用 50% 的卡，每张卡的吞吐保持在基线的 90% 以上。
papers:
  - { title: "A first order approximation to the optimum checkpoint interval", url: "https://doi.org/10.1145/361147.361115", year: 1974 }
  - { title: "A higher order estimate of the optimum checkpoint interval for restart dumps", url: "https://doi.org/10.1016/j.future.2004.11.016", year: 2006 }
  - { title: "Checkpointing algorithms and fault prediction", arxiv: "1302.3752", year: 2013 }
  - { title: "PaLM: Scaling Language Modeling with Pathways", arxiv: "2204.02311", year: 2022 }
  - { title: "MegaScale: Scaling Large Language Model Training to More Than 10,000 GPUs", arxiv: "2402.15627", year: 2024 }
  - { title: "ByteCheckpoint: A Unified Checkpointing System for Large Foundation Model Development", arxiv: "2407.20143", year: 2024 }
  - { title: "The Llama 3 Herd of Models", arxiv: "2407.21783", year: 2024 }
  - { title: "Optimal Checkpoint Interval with Availability as an Objective Function", arxiv: "2410.18124", year: 2024 }
  - { title: "Training LLMs with Fault Tolerant HSDP on 100,000 GPUs", arxiv: "2602.00277", year: 2026 }
  - { title: "SPARe: Stacked Parallelism with Adaptive Reordering for Fault-Tolerant LLM Pretraining Systems with 100k+ GPUs", arxiv: "2603.00357", year: 2026 }
  - { title: "Direct Model State Migration for Elastic Training of Large Language Models", arxiv: "2607.04749", year: 2026 }
  - { title: "Zero-I/O Fault Recovery for Sharded Deep Learning via Dynamic Framework Dependency Rebinding", arxiv: "2609.18178", year: 2026 }
  - { title: "TRANSIT: Transparent Scale-in for Multi-Node LLM Training", arxiv: "2610.07593", year: 2026 }
  - { title: "Connecting 100K+ GPUs: Building the Communication Stack for Large-Scale LLM Training", url: "https://doi.org/10.1145/3789240.3829152", year: 2026 }
  - { title: "Characterizing and Mitigating Productivity Loss in Large-Scale Model Training: An Empirical Study", url: "https://doi.org/10.1145/3832783.3834462", year: 2026 }
related: [parallelism-planning, training-stability, collectives-ddp, rl-frameworks]
reviewed: false
updated: 2026-12-23
---

import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import CkptIntervalExplorer from '@/components/viz/CkptIntervalExplorer';

## 直觉

同步训练每一步都要所有的卡一起做完，一张卡坏了，整个任务都要停下来、从上一个 checkpoint 重来。2407.21783 v3 §3.3.4 说，Llama 3 405B 预训练的 54 天里有 466 次中断，47 次是计划内的维护，419 次是意外的，约 78% 归到确认的或怀疑的硬件问题，GPU 的问题占 58.7%；只有三次需要大量的人工介入，其余都由自动化处理，有效训练时间在 90% 以上。

<mark>$N$ 张卡各自独立出故障时，整个任务平均 $M = M_1/N$ 出一次故障；每算 $\tau$ 停 $\delta$ 存一次，存得勤停顿多，存得少出故障丢得多，一阶近似下 $\tau^* = \sqrt{2\delta M}$ 最好，丢掉的比例约是 $\sqrt{2\delta/M} + R/M$。</mark>

要少丢，可以缩短停顿（异步保存，训练只停拷到主机内存的那一下，后台再写到存储），缩短重启（从别的节点内存里的副本恢复，不从存储读），或者出故障时不让整个任务停（只重启坏掉的那一份数据并行副本）。checkpoint 还要存全：模型、优化器、学习率调度、随机数状态和数据读到哪里，少一样就接不上原来的训练。卡多了以后还有一类问题不报错，还活着但慢的掉队者让所有卡等它。

出了 loss spike 怎样回滚、跳数据，见「训练稳定性：loss spike、z-loss 与输出 logit 发散」那一页。一张卡慢了为什么所有卡都要等它，要看 all-reduce 怎样同步梯度，见「集合通信与数据并行：通信原语、all-reduce 的算法与 DDP 的分桶」那一页。RL 训练里只恢复出故障的那个角色，见「RL 训练框架：verl、OpenRLHF、slime 与 AReaL 的架构」那一页。

## 图示

<CkptIntervalExplorer client:visible />

横轴是 checkpoint 间隔 $\tau$，纵轴是没在做有用计算的墙钟时间占比，都是对数刻度。三条曲线是三种保存方式，按 1302.3752 v2 §3 的指数模型画（存和重启的时候也会出故障，不计等机器修好的时间）。滑块上的保存时间 $\delta$ 是同步保存每次停下的时间，也是异步保存后台写一次的时间（异步保存只停 0.1 分钟）。圆点是每条曲线的最低点，倒三角是 Young 的 $\sqrt{2\times\text{停顿}\times M}$ 落在曲线上的位置，竖虚线是异步保存的 $\tau \ge \delta$。指着一条曲线，它的最低点、倒三角和那一行读数一起亮起来，本页「手撕」一节的代码里对应的行也亮（同步保存亮停顿进来的那一行，内存副本亮重启的那一行，异步保存亮间隔不能比写一次短的两行）。默认 1 万张卡、每张卡 30,000 小时、保存 1 分钟、从存储重启 10 分钟，整个任务平均 3.00 小时出一次故障，同步保存的最低点 18.3 分钟、丢 15.0%，异步保存 5.93 分钟、丢 8.52%，内存副本 5.93 分钟、丢 3.83%。卡数拉到 10 万、保存拉到 5 分钟时，异步保存的最低点顶在竖虚线上。

<Callout type="warn">

图是示意：卡数、单卡的故障间隔、保存和重启的时间都是随手取的，不是哪个集群量出来的。故障假设各自独立、按指数分布；异步保存假设训练只停 0.1 分钟（拷到主机内存）、后台写 $\delta$，写的时候出故障、这一份还没写完的损失不计；内存副本假设也停 0.1 分钟，从别的节点的内存恢复只要 1 分钟。读数按这个模型算出，取三位有效数字；一阶估在 $M$ 只有几十分钟时可以超过 100%。

</Callout>

## 推导

**记号。** $N$ 是卡数，$M_1$ 是一张卡平均多久出一次故障，$M = M_1/N$ 是整个任务的 MTBF；$\tau$ 是两次保存之间算的时间，$\delta$ 是保存一次训练停下的时间（异步保存时是拷到主机内存的那一下），$w$ 是异步保存后台写一次的时间，$R$ 是出故障以后重启、读回 checkpoint 的时间，$u = \tau/M$，$\phi$ 是丢掉的墙钟时间占比，$\mathbb{E}_x$ 是出故障就从头来时连着撑过长度 $x$ 要的期望时间，$y$ 是坏的时刻；时间都按分钟。2410.18124 v1 把平均故障间隔记作 $T_f$、保存时间记作 $T_s$；1302.3752 v2 把平台的 MTBF 记作 $\mu$、保存记作 $C$、含保存的周期记作 $T$、恢复记作 $R$、停机记作 $D$。「集合通信与数据并行：通信原语、all-reduce 的算法与 DDP 的分桶」那一页的 $M$ 是一次 all-reduce 里每张卡的缓冲区的字节数，$M_i$ 是第 $i$ 个桶的大小（$M_1$ 是第一个桶），$R_i$ 是第 $i$ 个桶就绪的时刻。「流水线并行：GPipe、1F1B、交错调度、zero bubble 与 DualPipe」那一页的 $M_B$、$M_W$ 是为一个 B、一个 W 存的激活，$M$ 是 GPipe 论文里的 micro-batch 数。「ZeRO-1/2/3 与 FSDP」那一页的 $N$ 是数据并行的卡数，本页的 $N$ 是整个任务的卡数。「参数量与 FLOPs（6ND）」那一页和「RL 训练框架：verl、OpenRLHF、slime 与 AReaL 的架构」那一页的 $N$ 是参数个数。

**整个任务的 MTBF。** 每张卡的故障时刻按平均 $M_1$ 的指数分布、彼此独立时，第一个故障的时刻是 $N$ 个指数分布里最小的那个，还是指数分布，速率是 $N/M_1$（本页的模型）：

$$
M = \frac{M_1}{N}
$$

同一台机器上的卡、同一个交换机下的机器会一起坏，那时就不能当作各自独立。卡多 10 倍，$M$ 降到原来的 1/10。

**一阶近似。** 存 checkpoint 占约 $\delta/\tau$；出故障时平均丢半个间隔，再花 $R$ 重启，每单位时间约丢 $(\tau/2 + R)/M$（本页推的）：

$$
\begin{aligned}
\phi(\tau) &\approx \frac{\delta}{\tau} + \frac{\tau}{2M} + \frac{R}{M} \\
\tau^* &= \sqrt{2\delta M} \\
\phi(\tau^*) &\approx \sqrt{\frac{2\delta}{M}} + \frac{R}{M}
\end{aligned}
$$

这要 $\tau$、$\delta$、$R$ 都比 $M$ 小很多：故障落在一个间隔里的位置差不多均匀，存和重启的时候不出故障。

**精确的模型。** 出故障就从头来时，连着撑过长度 $x$ 的概率是 $e^{-x/M}$，否则在 $y < x$ 时坏、再从头来：

$$
\begin{aligned}
\mathbb{E}_x &= xe^{-x/M} + \int_0^x \big(y + \mathbb{E}_x\big)\frac{e^{-y/M}}{M}\,dy \\
\mathbb{E}_x &= M\big(e^{x/M} - 1\big)
\end{aligned}
$$

一段要连着撑过 $x = \tau + \delta$，平均坏 $e^{x/M} - 1$ 次，每次坏了还要撑过一次重启，平均 $\mathbb{E}_R = M(e^{R/M} - 1)$；合起来是 $Me^{R/M}(e^{(\tau+\delta)/M} - 1)$（本页推的），就是 1302.3752 v2 §3 说的精确值（那篇还算上等机器修好的停机 $D$，第一个因子是 $\mu + D$，并说 Daly 2006 的式 (20) 是 $D = 0$ 时的这个式子）。本页的测试按指数分布抽故障时刻模拟了三组设定，和它对上。丢掉的比例：

$$
\phi(\tau) = 1 - \frac{\tau}{Me^{R/M}\big(e^{(\tau+\delta)/M} - 1\big)}
$$

**最低点。** $R$ 只在常数因子 $e^{R/M}$ 里，最低点就是 $\tau/(e^{(\tau+\delta)/M} - 1)$ 最大的地方，求导等于 0（本页推的）：

$$
\begin{aligned}
e^{(\tau+\delta)/M}\Big(1 - \frac{\tau}{M}\Big) &= 1 \\
-u - \ln(1 - u) &= \frac{\delta}{M} \\
\frac{u^2}{2} + \frac{u^3}{3} + \dots &= \frac{\delta}{M}
\end{aligned}
$$

只留第一项，$u = \sqrt{2\delta/M}$，就是 $\tau^* = \sqrt{2\delta M}$；后面的项都是正的，精确的最低点比它短。1302.3752 v2 §3 用 Lambert 函数写出了最优的周期（本页没有核对那个式子），本页的解法用二分法解第二行。$\delta = 1$、$M = 180$ 分钟时最低点是 18.31 分钟，Young 的是 18.97 分钟。

**异步保存。** 训练停 $\delta$（拷到主机内存）、后台写 $w$，下一次保存要等上一次写完，所以 $\tau \ge w$；本页的模型不计写的时候出故障、这一份还没写完的损失。$\phi$ 在最低点左边下降，所以受限时最低点是 $\max(\tau_{\text{opt}}, w)$，$\tau_{\text{opt}}$ 是上面方程的解。

**能接着训的 checkpoint。** 本页的解法在 CPU 上把模型、优化器、学习率调度的 `state_dict`、CPU 随机数发生器的状态、第几步和数据读到第几条存进内存里的 bytes（`torch.save` 到 `io.BytesIO`，不写文件），读回时最后才恢复随机数发生器，因为新建模型和优化器时也会用它。

## 手撕

纯 Python 加 CPU 上的 `torch`，不建进程组，不写文件。`job_mtbf`、`young_interval`、`waste_first_order` 是一阶近似，`lost_share` 是指数模型丢掉的比例（异步保存时 `write` 是后台写一次的时间，间隔比它短就报错），`best_interval` 用二分法解 $-u - \ln(1 - u) = \delta/M$ 找最低点；`save_state`、`load_state` 把训练状态存进 bytes，再读回新建的对象。守卫用到文件开头的 `_pos`、`_nonneg` 和 `_int`，报错信息里的数用 `_js` 照 TypeScript 的 `String` 打印。文件后面还有一个带 dropout 的小模型和训练循环（`make_run`、`train`）和图的孪生 `figure_*`；`torch` 之外只用标准库的 `decimal`、`io`、`math`、`numbers`。

<AnnotatedCode src="distributed/fault_tolerance.py" region="main" />

测试（`solutions/distributed/test_fault_tolerance.py`，在 `torch` 2.12.0 和 2.15.0 上跑过）核对：$M = M_1/N$；Young 的间隔和一阶估（$\delta = 1$、$M = 180$ 分钟时 18.97 分钟、10.54%，$\delta$ 降到原来的 1/10 时 $\tau^*$ 和前两项都降到原来的 $1/\sqrt{10}$，卡多 10 倍、100 倍时前两项升到原来的 $\sqrt{10}$ 倍、10 倍）；指数模型和 1302.3752 v2 §3 的式子一样，在三组设定上和按指数分布抽故障时刻的模拟（每组 10 万段）对上；最低点在 13 个 $M$、5 个停顿上满足 $e^{(\tau+\delta)/M}(1 - \tau/M) = 1$，比 $\sqrt{2\delta M}$ 短，和每十倍 2000 个点的暴力搜索一样，$R$ 取 0、5、20 分钟时不动；异步保存的 $\tau \ge w$；一阶估在 10 万张卡上的 59.2% 和精确的 45.3%，计算题和对比题的数；CPU 上带 dropout 的小模型一口气训 10 步，和训 5 步、存、读进另一个 seed 建的对象、再训 5 步，参数、Adam 的状态、学习率和随机数状态逐位一样，少存随机数状态、数据位置、优化器或调度器都对不上，存和读都不写文件；`torch` 的 `save`、`async_save`、`load`、`get_state_dict`、`LRScheduler.state_dict` 的说明、`torchrun` 的参数和说明、`init_process_group` 的超时和 `fork_rng` 的默认设备只用 `inspect` 读；守卫的两侧，不改调用者的输入；图的孪生和 `src/lib/ckpt-interval.ts` 在 180 种设定上的读数逐个一样，读数离四舍五入的中点都在最后一位的 0.001 以外。
```

页面里的数都有出处：Llama 3 的 466 次、47 次、419 次、78%、58.7%、三次人工介入、90% 以上、16K 张 H100、掉队者和 NCCL 的超时读 2407.21783 v3 §3.3.1 和 §3.3.4；MegaScale 的两段式保存、`HDFS`、约 0.5% 的慢机器、去掉慢约 10% 的几台机器后 MFU 提高约 0.7% 读 2402.15627 v1 §4.4、§5.1、§6.3；PaLM 的跳数据读 2204.02311 v5 §5；ByteCheckpoint 的 ETTR（§1）、1/54.20、9.96 倍、8.80 倍、表 4 和 v1 摘要的 529.22 倍、3.51 倍读 2407.20143 v4；Young 的式子的写法读 2410.18124 v1 §1 和 1302.3752 v2 §1、§3（Young 1974 和 Daly 2006 只看了元数据）；`FT-HSDP` 的 18 分钟、10 分钟、44%、80%、98K 张 H100、12 份副本、约 3 分钟、60 秒读 2602.00277 v1 §1、§6.1；`SPARe` 读 2603.00357 v3 的摘要；`torch` 的部分读 2.12.0 和 2.15.0 的源码和文档，pytest 核对。本页的模型、一阶估和精确式的数（3.05 小时、19.14 分钟、5.23%、10.45%、5.46%、15.9%、18.48 分钟、14.87%、6.05 分钟、3.30%、8.77%、5.99 分钟、8.41%、7.75 分钟、59.2%、7.09 分钟、45.3%、130%、75.5%、50,677 小时、185.6 分钟、4/9、173/216）和对比题「在图上看」的数都是本页算的，pytest 核对。2607.04749、2609.18178、2610.07593 和两篇 doi 只在追问里，只看了摘要。

- [ ] **Step 9: glossary、training-stability、rl-frameworks、collectives-ddp、pipeline-parallel、parallelism-planning 和它们的 spec、README**

先建页面再改四页的 `related`：`related` 要指向已有的页面，而且必须双向，构建才过。

`src/data/glossary.ts`，`EP` 一条后面、`MDP` 一条前面，登记 `MTBF` 和 `ETTR`（详解都在本页）：

原文：

```ts
    {
      term: 'MDP',
```

改成：

```ts
    {
      term: 'MTBF',
      full: 'Mean Time Between Failures',
      zh: '平均无故障时间',
      desc: '平均多久出一次故障。N 张卡各自独立、按指数分布出故障时，整个任务的 MTBF 是一张卡的 1/N，卡越多坏得越勤；checkpoint 的间隔按它来定。',
      topic: 'fault-tolerance',
    },
    {
      term: 'ETTR',
      full: 'Effective Training Time Ratio',
      zh: '有效训练时间占比',
      desc: '一个训练任务真正在做有用训练的时间和它经过的墙钟时间之比，出故障、重启、保存 checkpoint 停下的时间都不算有效。',
      topic: 'fault-tolerance',
    },
    {
      term: 'MDP',
```

`src/content/topics/pretraining/training-stability.mdx`，`related` 加上本页：

原文：

```yaml
related: [qk-norm, moe-load-balancing, scaling-laws, sgd-momentum-adam]
```

改成：

```yaml
related: [qk-norm, moe-load-balancing, scaling-laws, sgd-momentum-adam, fault-tolerance]
```

`src/content/topics/pretraining/training-stability.mdx`，`stability-handle` 的「回滚、跳数据」一条末尾，接一句指向本页：

原文：

```markdown
Molybog 等（2304.09871）§7.1 说，跳 batch 只在训练早期比较管用。
```

改成：

```markdown
Molybog 等（2304.09871）§7.1 说，跳 batch 只在训练早期比较管用。训练中途机器坏了时多久存一次 checkpoint、要存哪些东西才能逐位接上，见「大规模训练的容错：checkpoint 间隔、异步保存、弹性与掉队者」那一页。
```

`src/content/topics/rl-gym/rl-frameworks.mdx`，`related` 加上本页：

原文：

```yaml
related: [async-rollout, zero-fsdp, speculative-decoding, pd-disaggregation, tensor-parallel]
```

改成：

```yaml
related: [async-rollout, zero-fsdp, speculative-decoding, pd-disaggregation, tensor-parallel, fault-tolerance]
```

`src/content/topics/rl-gym/rl-frameworks.mdx`，「容错」一条末尾，接一句指向本页：

原文：

```markdown
端到端训练快 8.4% 到 17.4%。
```

改成：

```markdown
端到端训练快 8.4% 到 17.4%。预训练时怎样按故障间隔定 checkpoint 的间隔、怎样只重启坏掉的那一份数据并行副本，见「大规模训练的容错：checkpoint 间隔、异步保存、弹性与掉队者」那一页。
```

`src/content/topics/distributed/collectives-ddp.mdx`，`related` 加上本页：

原文：

```yaml
related: [zero-fsdp, tensor-parallel, batch-size-noise-scale, expert-parallel, parallelism-planning]
```

改成：

```yaml
related: [zero-fsdp, tensor-parallel, batch-size-noise-scale, expert-parallel, parallelism-planning, fault-tolerance]
```

`src/content/topics/distributed/collectives-ddp.mdx`，「记号」里定义 $M$、$M_i$ 的那一句末尾，说本页的 $M$、$M_1$、$R$：

原文：

```markdown
$M_i$ 是第 $i$ 个桶的大小。
```

改成：

```markdown
$M_i$ 是第 $i$ 个桶的大小（「大规模训练的容错：checkpoint 间隔、异步保存、弹性与掉队者」那一页的 $M$ 是整个任务平均多久出一次故障，$M_1$ 是一张卡的，$R$ 是出故障以后重启的时间，和本页的 $M$、$M_1$、$R_i$ 不是一回事）。
```

`src/content/topics/distributed/pipeline-parallel.mdx`，「记号」里 $M_B$、$M_W$ 的那一句，说本页的 $M$、$M_1$：

原文：

```markdown
$M_B$、$M_W$ 是为一个 B、一个 W 存的激活，
```

改成：

```markdown
$M_B$、$M_W$ 是为一个 B、一个 W 存的激活（「大规模训练的容错：checkpoint 间隔、异步保存、弹性与掉队者」那一页的 $M$ 是整个任务平均多久出一次故障，$M_1$ 是一张卡的），
```

`tests/e2e/training-stability.spec.ts`，相关的测试：测试名、`related` 多一页、本页也列它为相关：

原文：

```ts
test('qk-norm and moe-load-balancing point here, they and scaling-laws list it as related both ways, and it is the third page of the module'
```

改成：

```ts
test('qk-norm and moe-load-balancing point here, they, scaling-laws and fault-tolerance list it as related both ways, and it is the third page of the module'
```

`tests/e2e/training-stability.spec.ts`，`related` 的列表多了本页：

原文：

```ts
expect(related).toEqual(['qk-norm', 'moe-load-balancing', 'scaling-laws', 'sgd-momentum-adam']);
```

改成：

```ts
expect(related).toEqual(['qk-norm', 'moe-load-balancing', 'scaling-laws', 'sgd-momentum-adam', 'fault-tolerance']);
```

`tests/e2e/training-stability.spec.ts`，列它为相关的页多了本页：

原文：

```ts
for (const p of ['transformer/qk-norm/', 'architectures/moe-load-balancing/', 'pretraining/scaling-laws/']) {
```

改成：

```ts
for (const p of ['transformer/qk-norm/', 'architectures/moe-load-balancing/', 'pretraining/scaling-laws/', 'distributed/fault-tolerance/']) {
```

`tests/e2e/rl-frameworks.spec.ts`，相关的测试：测试名：

原文：

```ts
test('six pages point here, five list it as related, and rl-frameworks closes the ten pages of rl-gym'
```

改成：

```ts
test('seven pages point here, six list it as related, and rl-frameworks closes the ten pages of rl-gym'
```

`tests/e2e/rl-frameworks.spec.ts`，`related` 的列表多了本页：

原文：

```ts
expect(related.sort()).toEqual(['async-rollout', 'pd-disaggregation', 'speculative-decoding', 'tensor-parallel', 'zero-fsdp']);
```

改成：

```ts
expect(related.sort()).toEqual(['async-rollout', 'fault-tolerance', 'pd-disaggregation', 'speculative-decoding', 'tensor-parallel', 'zero-fsdp']);
```

`tests/e2e/rl-frameworks.spec.ts`，指过来、列它为相关的页多了本页（本页的「直觉」和「记号」都写了 rl-frameworks 的标题）：

原文：

```ts
const back = ['rl-gym/async-rollout/', 'distributed/zero-fsdp/', 'inference/speculative-decoding/', 'inference/pd-disaggregation/', 'distributed/tensor-parallel/'];
```

改成：

```ts
const back = ['rl-gym/async-rollout/', 'distributed/zero-fsdp/', 'inference/speculative-decoding/', 'inference/pd-disaggregation/', 'distributed/tensor-parallel/', 'distributed/fault-tolerance/'];
```

`tests/e2e/collectives-ddp.spec.ts`，`related` 的列表多了本页：

原文：

```ts
expect(related).toEqual(['zero-fsdp', 'tensor-parallel', 'batch-size-noise-scale', 'expert-parallel', 'parallelism-planning']);
```

改成：

```ts
expect(related).toEqual(['zero-fsdp', 'tensor-parallel', 'batch-size-noise-scale', 'expert-parallel', 'parallelism-planning', 'fault-tolerance']);
```

`tests/e2e/pipeline-parallel.spec.ts`，「记号」的测试：测试名（点名的页多了本页）：

原文：

```ts
test('the notation names the clashes with five pages, and those pages name this one'
```

改成：

```ts
test('the notation names the clashes with six pages, and those pages name this one'
```

`tests/e2e/pipeline-parallel.spec.ts`，「记号」里多了说本页的半句：

原文：

```ts
    '是 Ring Attention 论文记的带宽。',
  ])
```

改成：

```ts
    '是 Ring Attention 论文记的带宽。',
    '「大规模训练的容错：checkpoint 间隔、异步保存、弹性与掉队者」那一页的',
    '是整个任务平均多久出一次故障，',
  ])
```

`tests/e2e/pipeline-parallel.spec.ts`，本页的「记号」也点名流水线并行那一页：

原文：

```ts
    ['distributed/zero-fsdp/', `${TITLE}的`, ['是 GPipe 论文里的级数', '在那一页记作', '是 DeepSeek-V3 技术报告表 2 里对权重的梯度那部分的时间，不是本页分步图里的参数分片'], ['N_{\\text{DP}}']],
```

改成：

```ts
    ['distributed/zero-fsdp/', `${TITLE}的`, ['是 GPipe 论文里的级数', '在那一页记作', '是 DeepSeek-V3 技术报告表 2 里对权重的梯度那部分的时间，不是本页分步图里的参数分片'], ['N_{\\text{DP}}']],
    ['distributed/fault-tolerance/', `${TITLE}的`, ['是为一个 B、一个 W 存的激活，', '是 GPipe 论文里的 micro-batch 数。'], ['M_B']],
```

`src/content/topics/distributed/parallelism-planning.mdx`，`related` 加上本页：

原文：

```yaml
related: [zero-fsdp, tensor-parallel, pipeline-parallel, context-parallel, collectives-ddp, activation-recompute, fp8-training]
```

改成：

```yaml
related: [zero-fsdp, tensor-parallel, pipeline-parallel, context-parallel, collectives-ddp, activation-recompute, fp8-training, fault-tolerance]
```

`tests/e2e/parallelism-planning.spec.ts`，测试名：列它为相关的页多了本页：

原文：

```ts
test('seven pages list it as related both ways, three point here, seven name its letters in their notation, and it is the ninth page of the module'
```

改成：

```ts
test('eight pages list it as related both ways, three point here, seven name its letters in their notation, and it is the ninth page of the module'
```

`tests/e2e/parallelism-planning.spec.ts`，`related` 的列表多了本页：

原文：

```ts
expect(related).toEqual(['zero-fsdp', 'tensor-parallel', 'pipeline-parallel', 'context-parallel', 'collectives-ddp', 'activation-recompute', 'fp8-training']);
```

改成：

```ts
expect(related).toEqual(['zero-fsdp', 'tensor-parallel', 'pipeline-parallel', 'context-parallel', 'collectives-ddp', 'activation-recompute', 'fp8-training', 'fault-tolerance']);
```

`tests/e2e/parallelism-planning.spec.ts`，列它为相关的页多了本页：

原文：

```ts
    ['distributed/fp8-training/', null, ''],
  ] as const;
```

改成：

```ts
    ['distributed/fp8-training/', null, ''],
    ['distributed/fault-tolerance/', null, ''],
  ] as const;
```

`tests/e2e/parallelism-planning.spec.ts`，首页卡片的数移到本页的 spec：

原文：

```ts
  await expect(page.locator('article[data-topic="parallelism-planning"]')).toContainText('6 道面试题 · 含手撕');
  // 首页的「分布式训练 / Infra」卡片：9 个知识点、6 + 6 + 6 + 5 + 6 + 5 + 5 + 5 + 6 = 50 道题
  await page.goto('');
  await expect(page.locator('a[data-module="distributed"]')).toContainText('9 个知识点 · 50 题');
```

改成：

```ts
  await expect(page.locator('article[data-topic="parallelism-planning"]')).toContainText('6 道面试题 · 含手撕');
```

`README.md`，组件清单里本任务的图那一条末尾，说代码行的联动和 Python 孪生：

原文：

```markdown
圆和三角画在三块热区后面，只接它的填充（`pointer-events: fill`）。
```

改成：

```markdown
圆和三角画在三块热区后面，只接它的填充（`pointer-events: fill`）。联动 key 也对 `solutions/distributed/fault_tolerance.py` 里的代码行：`sync` 是 `lost_share` 里算 `wait` 的一行，`mem` 是算 `down` 的一行，`async` 是 `lost_share` 的守卫和 `best_interval` 的 return 两行；那个文件里的 `figure_*` 是这张图的 Python 孪生，守卫和错误信息一样，它的测试读单元测试里的 `TABLE`，逐个核对 180 种设定。
```

`README.md`，联动 key 清单里，ppo-dpo-grpo 的 key 前面加本页的：

原文：

```markdown
；ppo-dpo-grpo 的 `policy`
```

改成：

```markdown
；fault-tolerance 的 `sync`、`async`、`mem`（一条线、线上的圆和三角和一行读数，`async` 还有竖虚线；对 `fault_tolerance.py` 里 `lost_share` 算 `wait` 的一行（`sync`）、算 `down` 的一行（`mem`），`async` 是 `lost_share` 的守卫和 `best_interval` 的 return 两行）；ppo-dpo-grpo 的 `policy`
```

`README.md`，解法清单里，`alignment-rl/ppo_dpo_grpo.py` 那一条前面加本页的解法：

原文：

```markdown
、`alignment-rl/ppo_dpo_grpo.py`（DPO loss 和 GRPO，PyTorch）
```

改成：

```markdown
、`distributed/fault_tolerance.py`（纯 Python 加 PyTorch CPU，可选，fault-tolerance 没有手撕题；N 张卡的任务平均多久坏一次、Young 的一阶间隔和一阶估的损失、按指数分布精确算的损失和它的最低点（二分法），一份能逐位接着训的 checkpoint（模型、优化器、学习率调度、CPU 随机数发生器的状态、第几步和数据读到第几条，存进内存里的 bytes，不写文件），以及图的孪生。测试核对 M = M₁/N，δ = 1 分钟、M = 180 分钟时 Young 的 18.97 分钟和 10.54%，指数模型和 1302.3752 v2 §3 的式子一样、在三组设定上和按指数分布抽故障时刻的模拟（每组 10 万段）对上，最低点在 13 个 M、5 个停顿上满足 e^{(τ+δ)/M}(1 − τ/M) = 1、比 √(2δM) 短、和每十倍 2000 个点的暴力搜索一样、R 取 0、5、20 分钟时不动，异步保存的 τ ≥ 写一次的时间，计算题和对比题的数；带 dropout 的小模型在 CPU 上一口气训 10 步，和训 5 步、存、读进另一个 seed 建的对象再训 5 步逐位一样，少存随机数状态、数据位置、优化器或调度器都对不上，不写文件；`torch` 2.12.0、2.15.0 的 `torch.distributed.checkpoint`、`torchrun`、`init_process_group` 的超时和 `fork_rng` 的默认设备只用 `inspect` 读，不建进程组；守卫的两侧、不改调用者的输入；图的孪生和 `src/lib/ckpt-interval.ts` 在 180 种设定上的读数逐个对上，守卫和错误信息一样）、`alignment-rl/ppo_dpo_grpo.py`（DPO loss 和 GRPO，PyTorch）
```

- [ ] **Step 10: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/fault-tolerance.spec.ts tests/e2e/training-stability.spec.ts tests/e2e/rl-frameworks.spec.ts tests/e2e/collectives-ddp.spec.ts tests/e2e/pipeline-parallel.spec.ts tests/e2e/parallelism-planning.spec.ts tests/e2e/glossary.spec.ts tests/e2e/module.spec.ts tests/e2e/home.spec.ts`
Expected：`146 page(s) built`；`102 passed`，0 failed（本页的 spec 是 `12 passed`）。

E2E 也要抓得住典型的错误。每次只做一处修改，`npm run build` 后跑 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/fault-tolerance.spec.ts`，看到失败后恢复（先 `cp` 到 `.superpowers/sdd/15c-logs/task-6/`，看完 `cp` 回来，再 `cmp`）；最后一条改完恢复以后再 `npm run build` 一次：

1. `.viz-svg [data-hl-on] .ckx__curve { stroke: var(--link-hl); stroke-width: 2.5px; }` 改成 `.viz-svg [data-hl-on] .ckx__curve { stroke: var(--link-hl); stroke-width: 1.5px; }`（`src/styles/viz.css`，点亮的线不加粗）：`2 failed`
2. `.viz-svg [data-hl-on] .ckx__curve { stroke: var(--link-hl); stroke-width: 2.5px; }` 改成 `.viz-svg [data-hl-on] .ckx__curve { stroke-width: 2.5px; }`（`src/styles/viz.css`，点亮的线不换成 --link-hl）：`2 failed`
3. `.viz-svg [data-hl-on] .ckx__dot, .viz-svg [data-hl-on] .ckx__tri { stroke: var(--link-hl); stroke-width: 1.5px; }` 改成 `[data-hl-on] .ckx__dot, [data-hl-on] .ckx__tri { stroke: var(--link-hl); stroke-width: 1.5px; }`（`src/styles/viz.css`，记号点亮的规则去掉 .viz-svg 前缀，不如全局的规则具体，描成 2.5px）：`2 failed`
4. `.viz-svg .ckx__mk .ckx__dot, .viz-svg .ckx__mk .ckx__tri { pointer-events: fill; }` 改成 `.viz-svg .ckx__mk .ckx__dot, .viz-svg .ckx__mk .ckx__tri { pointer-events: all; }`（`src/styles/viz.css`，记号的描边也接指针）：`2 failed`
5. `.viz-svg .ckx__hitband, .viz-svg [data-hl-on] .ckx__hitband { fill: transparent; stroke: none; stroke-width: 0; pointer-events: all; }` 改成 `.viz-svg .ckx__hitband, .viz-svg [data-hl-on] .ckx__hitband { fill: transparent; stroke: none; stroke-width: 0; pointer-events: none; }`（`src/styles/viz.css`，热区不接指针）：`4 failed`
6. `.viz-svg .ckx__hitband, .viz-svg [data-hl-on] .ckx__hitband { fill: transparent; stroke: none; stroke-width: 0; pointer-events: all; }` 改成 `.viz-svg .ckx__hitband, .viz-svg [data-hl-on] .ckx__hitband { fill: transparent; stroke: none; pointer-events: all; }`（`src/styles/viz.css`，热区没写 stroke-width: 0，点亮时全局的规则给它 2.5px）：`3 failed`
7. `.viz-svg .ckx__hitband, .viz-svg [data-hl-on] .ckx__hitband { fill: transparent;` 改成 `.viz-svg .ckx__hitband { fill: transparent;`（`src/styles/viz.css`，热区的规则少了点亮的一半，点亮时描上 --link-hl）：`3 failed`
8. `.viz-svg .ckx__wall, .viz-svg .ckx__curve, .viz-svg .ckx__swatch { pointer-events: none; }` 改成 `.viz-svg .ckx__wall, .viz-svg .ckx__swatch { pointer-events: none; }`（`src/styles/viz.css`，看得见的线自己也接指针）：`4 failed`
9. `.viz-svg .ckx__frame, .viz-svg .ckx__grid, .viz-svg .ckx__wall,` 改成 `.viz-svg .ckx__frame, .viz-svg .ckx__grid,`（`src/styles/viz.css`，竖虚线接指针）：`2 failed`
10. `.viz-svg .ckx__name, .viz-svg .ckx__title, .viz-svg .ckx__tick { pointer-events: none; }` 改成 `.viz-svg .ckx__name, .viz-svg .ckx__title { pointer-events: none; }`（`src/styles/viz.css`，刻度的字接指针）：`2 failed`
11. `.ckx__curve--async { stroke: var(--ok); stroke-dasharray: 4 3; }` 改成 `.ckx__curve--async { stroke: var(--ok); }`（`src/styles/viz.css`，异步保存的线不是虚线）：`2 failed`
12. `.ckx__curve--mem { stroke: var(--text); }` 改成 `.ckx__curve--mem { stroke: var(--text-2); }`（`src/styles/viz.css`，内存副本的线换成 --text-2）：`2 failed`
13. `.ckx__curve--sync { stroke: var(--accent); }` 改成 `.ckx__curve--sync { stroke: var(--viz-latent); }`（`src/styles/viz.css`，同步保存的线换成 --viz-latent）：`2 failed`
14. `.ckx__fill--async { fill: var(--ok); }` 改成 `.ckx__fill--async { fill: var(--accent); }`（`src/styles/viz.css`，异步保存的记号用了同步保存的颜色）：`2 failed`
15. `.ckx__dot, .ckx__tri { stroke: var(--surface); stroke-width: 0.75; }` 改成 `.ckx__dot, .ckx__tri { stroke: var(--border); stroke-width: 0.75; }`（`src/styles/viz.css`，记号平时的描边换成 --border）：`2 failed`
16. `.ckx__fill--plain { fill: var(--text-2); }` 改成 `.ckx__fill--plain { fill: var(--text); }`（`src/styles/viz.css`，最低点和三角的图例换成 --text）：`2 failed`
17. `.ckx__wall { stroke: var(--ok); stroke-width: 1; stroke-dasharray: 2 2; }` 改成 `.ckx__wall { stroke: var(--ok); stroke-width: 1; stroke-dasharray: 4 3; }`（`src/styles/viz.css`，竖虚线和异步保存的线一样的虚线）：`2 failed`
18. `.ckx__row-read[data-hl-on] { background:` 改成 `.ckx__row-read[data-hl] { background:`（`src/styles/viz.css`，每一行读数都有底色）：`2 failed`
19. `html[data-hl-active]:not(:has(.ckx__set--mem[data-hl-on])) .viz-svg .ckx__pair--mem { opacity: 0.25; }` 改成 `html[data-hl-active]:not(:has(.ckx__set--mem[data-hl-on])) .viz-svg .ckx__pair--mem { opacity: 0.5; }`（`src/styles/viz.css`，内存副本那一对变淡得不够）：`2 failed`
20. `.viz-svg :is(.ckx__wall--plot, .ckx__pair--wall) { opacity: 0.25; }` 改成 `.viz-svg :is(.ckx__pair--wall) { opacity: 0.25; }`（`src/styles/viz.css`，图里的竖虚线不跟着变淡）：`4 failed`
21. `.viz-explorable:has(.ckx) .viz-slider { grid-template-columns: auto minmax(100px, 1fr) 7em; }` 改成 `.viz-explorable:has(.ckx) .viz-slider { grid-template-columns: auto minmax(100px, 1fr) 6.5em; }`（`src/styles/viz.css`，取值一栏 6.5em，「100,000 小时」折成两行）：`1 failed`
22. `.ckx__read b { color: var(--accent); white-space: nowrap; }` 改成 `.ckx__read b { color: var(--text); white-space: nowrap; }`（`src/styles/viz.css`，读数的数不用主色）：`2 failed`
23. `    wait = math.expm1((tau + stall) / mtbf)  # @hl:sync` 改成 `    wait = math.expm1((tau + stall) / mtbf)`（`solutions/distributed/fault_tolerance.py`，同步保存那一行代码不挂 key）：`4 failed`
24. `    # @step:6 读回到新建的对象里` 改成 `    # 读回到新建的对象里`（`solutions/distributed/fault_tolerance.py`，少了第 6 步）：`2 failed`
25. `related: [parallelism-planning, training-stability, collectives-ddp, rl-frameworks]` 改成 `related: [parallelism-planning, collectives-ddp, training-stability, rl-frameworks]`（`src/content/topics/distributed/fault-tolerance.mdx`，相关的次序换了）：`2 failed`
26. `order: 10` 改成 `order: 6`（`src/content/topics/distributed/fault-tolerance.mdx`，在模块里排到 context-parallel 前面）：`2 failed`
27. `  - { value: "419 次",` 改成 `  - { value: "466 次",`（`src/content/topics/distributed/fault-tolerance.mdx`，速览写成所有的中断）：`2 failed`
28. `  - { value: "44% → 80%",` 改成 `  - { value: "44% → 81%",`（`src/content/topics/distributed/fault-tolerance.mdx`，速览的有效训练时间）：`2 failed`
29. `各 5.23%，合起来 10.45%` 改成 `各 5.23%，合起来 10.46%`（`src/content/topics/distributed/fault-tolerance.mdx`，计算题的数）：`2 failed`
30. `NCCL 默认 10 分钟超时（别的后端 30 分钟）` 改成 `NCCL 默认 30 分钟超时`（`src/content/topics/distributed/fault-tolerance.mdx`，开放题的超时）：`2 failed`
31. `只有三次需要大量的人工介入，其余都由自动化处理` 改成 `只有三次需要大量的人工介入（2607.04749），其余都由自动化处理`（`src/content/topics/distributed/fault-tolerance.mdx`，2026 年 7 月的论文进了正文）：`2 failed`
32. `    q: 对照本页「图示」一节，同步保存` 改成 `    q: 同步保存`（`src/content/topics/distributed/fault-tolerance.mdx`，对比题不指着图）：`2 failed`
33. `e^{(\tau+\delta)/M}\Big(1 - \frac{\tau}{M}\Big) &= 1 \\` 改成 `e^{(\tau+\delta)/M}\Big(1 - \frac{\tau}{M}\Big) &= 0 \\`（`src/content/topics/distributed/fault-tolerance.mdx`，最低点的式子）：`2 failed`
34. `内存副本假设也停 0.1 分钟` 改成 `内存副本假设停 0.1 分钟`（`src/content/topics/distributed/fault-tolerance.mdx`，说明框少一个字）：`2 failed`
35. `是第一个桶），` 改成 `是第一个桶的大小），`（`src/content/topics/distributed/fault-tolerance.mdx`，本页记号里 collectives-ddp 的一半）：`2 failed`
36. `「参数量与 FLOPs（6ND）」那一页和「RL 训练框架：verl、OpenRLHF、slime 与 AReaL 的架构」那一页的` 改成 `「参数量与 FLOPs（6ND）」那一页的`（`src/content/topics/distributed/fault-tolerance.mdx`，本页记号少说 rl-frameworks 的 N）：`2 failed`
37. `## 手撕` 改成 `## 代码`（`src/content/topics/distributed/fault-tolerance.mdx`，没有「手撕」一节）：`4 failed`
38. `要存哪些东西才能逐位接上，见` 改成 `要存哪些东西，见`（`src/content/topics/pretraining/training-stability.mdx`，training-stability 指过来的一句）：`2 failed`
39. `怎样只重启坏掉的那一份数据并行副本，见` 改成 `怎样只重启坏掉的副本，见`（`src/content/topics/rl-gym/rl-frameworks.mdx`，rl-frameworks 指过来的一句）：`2 failed`
40. `是出故障以后重启的时间，和本页的` 改成 `是重启的时间，和本页的`（`src/content/topics/distributed/collectives-ddp.mdx`，collectives-ddp 记号的一半）：`2 failed`
41. `$M_1$ 是一张卡的），$i$ 是` 改成 `$M_1$ 是单卡的），$i$ 是`（`src/content/topics/distributed/pipeline-parallel.mdx`，pipeline-parallel 记号的一半）：`2 failed`
42. `整个任务的 MTBF 是一张卡的 1/N，卡越多坏得越勤；` 改成 `整个任务的 MTBF 是一张卡的 1/N，卡越多坏得越快；`（`src/data/glossary.ts`，glossary 的 MTBF）：`2 failed`
43. `      desc: '一个训练任务真正在做有用训练的时间和它经过的墙钟时间之比，出故障、重启、保存 checkpoint 停下的时间都不算有效。',\n      topic: 'fault-tolerance',` 改成 `      desc: '一个训练任务真正在做有用训练的时间和它经过的墙钟时间之比，出故障、重启、保存 checkpoint 停下的时间都不算有效。',\n      topic: 'training-stability',`（`src/data/glossary.ts`，ETTR 指到别的页）：`2 failed`

前面是 Task 5 的 CSS（点亮的描边、它的颜色和前缀、记号只按填充接指针、热区接指针和它的 `stroke-width: 0`、点亮的那一半规则、线、竖虚线和刻度不接指针、三条线和记号的颜色和虚线、平时的描边、灰的图例、读数行的底色、图例和竖虚线变淡、取值的一栏、读数的颜色）和解法里挂 key 的一行、`@step`；中间是本页的 `related`、次序、速览、答案和式子里的数、2026 年 7 月的论文不进正文、对比题指着图、说明框、本页「记号」里另外两页的一半、「手撕」一节；后面是另外四页的半句话和指针、glossary 的 `MTBF` 和 `ETTR`。

`related` 改成单向的（比如去掉 training-stability 的 `fault-tolerance`）不在上面：构建就失败。

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  157 passed (157)`、`Tests  1625 passed (1625)`（和 Task 5 一样）；pytest `1596 passed`（多了 `test_fault_tolerance.py` 的 18 个）；`146 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（没有这个 venv 就跳过）
Expected：`1596 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`2002 passed`、`12 skipped`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 222、对比 127、计算 119、开放 125、手撕 96，共 689 题（多了本页的 5 道：概念 2、计算 1、对比 1、开放 1）。

Run: `python3 -c 'import re;s=open("dist/index.html",encoding="utf-8").read();t=re.sub(r"<[^>]+>"," ",s);t=re.sub(r"\s+"," ",t);[print(m) for m in re.findall(r"(分布式训练 / Infra) (\d+ 个知识点 · \d+ 题|待补充)",t)]'`
Expected：`('分布式训练 / Infra', '10 个知识点 · 55 题')`。

Run: `command grep -n "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少\|乘以\|单作者\|省.*倍\|慢.*倍" src/content/topics/distributed/fault-tolerance.mdx solutions/distributed/fault_tolerance.py solutions/distributed/test_fault_tolerance.py tests/e2e/fault-tolerance.spec.ts`
Expected：没有输出。

Run: `command grep -n '@step:[0-9]* .*：' solutions/distributed/fault_tolerance.py`
Expected：没有输出。

本页按 id 引用的论文都在 `papers` 里，`papers` 里的每一篇 arXiv 正文都引到了，2026 年 6 月以后的 id 和两篇 2026 年的 doi 只出现在答案里：

```bash
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))))' src/content/topics/distributed/fault-tolerance.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}|10\.1145/3[78][0-9]{5}\.[0-9]{7}",s))))' src/content/topics/distributed/fault-tolerance.mdx
```

Expected：`fault-tolerance.mdx [] []`，第二行 `[]`。

每句话最多一个全角冒号：

Run: `python3 .superpowers/sdd/10c-logs/colons.py src/content/topics/distributed/fault-tolerance.mdx solutions/distributed/fault_tolerance.py solutions/distributed/test_fault_tolerance.py src/content/topics/pretraining/training-stability.mdx src/content/topics/rl-gym/rl-frameworks.mdx src/content/topics/distributed/collectives-ddp.mdx src/content/topics/distributed/pipeline-parallel.mdx`
Expected：没有输出。

页面里的全大写缩写都登记过（`MTBF`、`ETTR` 是本任务登记的；`FT-HSDP`、`FTAR`、`DCP`、`HDFS`、`SPARe`、`RTX 5880`、`NVRx`、`RoCE`、`ETPR`、`ASE`、`SIGCOMM`、`WORLD_SIZE` 写在反引号里）：

Run: `python3 -I .superpowers/sdd/15c-logs/scripts/abbrmdx.py src/data/glossary.ts src/content/topics/distributed/fault-tolerance.mdx src/content/topics/pretraining/training-stability.mdx src/content/topics/rl-gym/rl-frameworks.mdx src/content/topics/distributed/collectives-ddp.mdx src/content/topics/distributed/pipeline-parallel.mdx`
Expected：每个文件后面都是 `[]`。

Run: `npm run build 2>&1 | command grep -ciE "unrecognized|strict mode"`
Expected：`0`。

- [ ] **Step 12: 量公式、代码块和图**

起预览：`npx astro preview --port 4399 --host 127.0.0.1`（用 `lsof -nP -t -iTCP:4399 -sTCP:LISTEN` 找到监听的 PID，`ps -o command= -p <PID>` 确认是本仓库的 `astro preview`）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs distributed/fault-tolerance/ pretraining/training-stability/ rl-gym/rl-frameworks/ distributed/collectives-ddp/ distributed/pipeline-parallel/; done`
Expected：两种配色一样。本页 `tables=[] displays=5 cut=0 minDisplaySlack=446 pageOverflow=0`，390 下 `pageOverflow=0 scrollingDisplays=0`；training-stability（`tables=[] displays=3 cut=0 minDisplaySlack=534`）、rl-frameworks（`tables=[{"cw":760,"nat":710,"slack":50}] displays=5 cut=0 minDisplaySlack=456`）、collectives-ddp（`displays=4 cut=0 minDisplaySlack=431`）、pipeline-parallel（`displays=5 cut=0 minDisplaySlack=475`），390 下都是 `pageOverflow=0 scrollingDisplays=0`。另外四页本任务只加一句或半句、`related` 多一项。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs distributed/fault-tolerance/ pretraining/training-stability/ rl-gym/rl-frameworks/ distributed/collectives-ddp/ distributed/pipeline-parallel/ distributed/`
Expected：1280 下六页都是 `scrollingPre=[] scrollingAc=[]`（本页的 fault_tolerance.py 每行都在 758px 的代码框里，不横向滚动）；390 下本页 `scrollingPre=[] scrollingAc=[{"i":0,"over":294}]`，training-stability `scrollingAc=[{"i":0,"over":330}]`，rl-frameworks `scrollingAc=[{"i":0,"over":265}]`，collectives-ddp `scrollingPre=[{"i":0,"over":380}] scrollingAc=[{"i":0,"over":323}]`，pipeline-parallel `scrollingPre=[{"i":0,"over":325}] scrollingAc=[{"i":0,"over":280}]`，模块页两样都是 `[]`。390 下代码框横向滚动是每页都有的（另外四页的数和基线一样，本任务没动它们的代码）。

Run: `ORIGIN=http://127.0.0.1:4399/ ALL=1 node .superpowers/sdd/15c-logs/scripts/slack390all.mjs distributed/fault-tolerance/`
Expected：`displays=5 min390=36`，五个式子的余量依次是 272、156、36、69、150px，没有 `LOW` 行。最窄的是 $\mathbb{E}_x$ 的积分那一组。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/15c-logs/scripts/svgfit.mjs figure.viz-explorable distributed/fault-tolerance/`，再加 `PRESS='卡数 N=End,保存时间 δ=End'`（10 万张卡、保存 5 分钟，异步保存顶在竖虚线上、没有三角）、`PRESS='卡数 N=Home,单卡故障间隔 M₁=Home,保存时间 δ=Home,重启时间 R=Home'` 和 `PRESS='卡数 N=End,单卡故障间隔 M₁=End,保存时间 δ=End,重启时间 R=End'` 各跑一次
Expected：四次都是 1280 下一行 `texts=16 pageOverflow=0 svgWidth=704`、390 下一行 `texts=16 pageOverflow=0 svgWidth=294`，下面没有别的行（每个设定上的字不出画板、不互相压住，spec 也查）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/15c-logs/scripts/sliderw.mjs distributed/fault-tolerance/`
Expected：十个宽度下四个滑块的名字都是一行（`h23`），轨道都宽于 100px：390、480、600 下四个一样（320、410、256），601 下 375、315、350、349，700 下 474、414、449、448，800、900、1280、1600 下 200、140、175、174，1024 下 188、128、163、162（最窄的是「单卡故障间隔 M₁」，名字最长）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/15c-logs/scripts/valw.mjs distributed/fault-tolerance/`
Expected：最宽的取值「100,000 小时」92.7px，601px 以上在 7em（95px）的一栏里一行放下（`lines=1.7`，一行），别的取值都更窄；390 下取值和名字一行，取值一栏按内容宽。规划时 6.5em（88px）这一栏会把它折成两行（`lines=3.4`）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/15c-logs/scripts/acwide.mjs distributed/fault-tolerance/`
Expected：一行 `{"cw": 758, "sw": 758, "wide": []}`：代码框 758px，最长的一行也放得下，没有超宽的行。规划时的写法有四行超出（1080、954、946、780px），所以 lost_share 和 save_state 的报错先把说明放进 msg、state 字典分三行写。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/15c-logs/scripts/inlinew.mjs distributed/fault-tolerance/ pretraining/training-stability/ rl-gym/rl-frameworks/ distributed/collectives-ddp/ distributed/pipeline-parallel/`
Expected：390 下展开全部答案，五页都是 `overflowing=0`（本页 194 个行内式子，最宽的 $M = M_1/N$ 到 346px，框 350px；training-stability 244 个、最宽 348px，rl-frameworks 42 个、343px，collectives-ddp 258 个、335px，pipeline-parallel 376 个、345px）。

量完按 PID 停掉预览，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 人工看一遍**

1280 和 390、亮色和暗色各看一遍：横轴是 checkpoint 间隔（0.1 到 1000 分钟），纵轴是丢掉的墙钟时间（1% 到 100%），都是对数刻度；同步保存是主色实线、异步保存绿色虚线、内存副本正文色实线，每条线上有一个圆（最低点）和一个尖朝下的三角（Young 的 τ*），τ = δ 处一条绿色的细虚线。默认（1 万张卡、30,000 小时、保存 1 分钟、重启 10 分钟）标题写「整个任务平均 3.00 小时 出一次故障」，同步保存的最低点 18.3 分钟、丢 15.0%，异步保存 5.93 分钟、丢 8.52%，内存副本 5.93 分钟、丢 3.83%。卡数拉到 10 万、保存拉到 5 分钟时，异步保存的线从竖虚线起，没有三角，读数写「τ 不能比写一次短，最低点顶在 5.00 分钟」。指着一条线、一个圆或一个三角，那条线描 2.5px 的 `--link-hl`、它的圆和三角描 1.5px，那一行读数和「手撕」一节代码里挂着它的行亮起来，别的线和它们的图例变淡（指着异步保存时竖虚线不变淡）。

- [ ] **Step 14: 提交**

```bash
git add solutions/distributed/fault_tolerance.py solutions/distributed/test_fault_tolerance.py src/content/topics/distributed/fault-tolerance.mdx tests/e2e/fault-tolerance.spec.ts src/data/glossary.ts src/content/topics/pretraining/training-stability.mdx tests/e2e/training-stability.spec.ts src/content/topics/rl-gym/rl-frameworks.mdx tests/e2e/rl-frameworks.spec.ts src/content/topics/distributed/collectives-ddp.mdx tests/e2e/collectives-ddp.spec.ts src/content/topics/distributed/pipeline-parallel.mdx tests/e2e/pipeline-parallel.spec.ts src/content/topics/distributed/parallelism-planning.mdx tests/e2e/parallelism-planning.spec.ts README.md
git commit -m "feat: fault-tolerance topic, the tenth page of the distributed module, with how often a large synchronous job fails and what that costs (failures on N GPUs independent and exponential, so the job fails every M = M1/N on average, the page's model; Llama 3 405B's 54 days with 466 interruptions, 47 planned and 419 unexpected, about 78% put down to confirmed or suspected hardware and 58.7% to GPUs, three needing significant manual work and over 90% effective training time, 2407.21783 v3 section 3.3.4, and its 16K H100s, section 3.3.1), Young's first-order interval as the page derives it (stall/tau + tau/(2M) + R/M, minimal at tau* = sqrt(2 delta M) where the first two terms are equal, sqrt(2 delta/M) together; the formula as 2410.18124 v1 section 1 writes it, T_c = sqrt(2 T_f T_s), and 1302.3752 v2 section 1's period sqrt(2 mu C) + C and Daly's sqrt(2(mu + R)C) + C, Young 1974 and Daly 2006 read only as metadata), the exact exponential model of 1302.3752 v2 section 3 (the expected wall time of tau of work M e^(R/M)(e^((tau + delta)/M) - 1), which it says is Daly 2006 eq. (20) with no repair downtime, derived on the page from the expected time to survive x, M(e^(x/M) - 1)), its optimum e^((tau + delta)/M)(1 - tau/M) = 1, independent of R and shorter than sqrt(2 delta M) since -u - ln(1 - u) = u^2/2 + u^3/3 + ... (18.31 against 18.97 minutes at delta = 1 and M = 180, losing 10.17% against 10.18%), the first order breaking down at 100,000 GPUs (M = 30 minutes, 59.2% against the exact 45.3%, and 130% against 75.5% at 30,000 hours and a 5-minute save), asynchronous saving as MegaScale's two stages (2402.15627 v1 section 4.4, a few seconds to host memory, then HDFS in the background) and torch 2.12.0 and 2.15.0's experimental async_save (staged to CPU memory before it returns by default, a CPU backend needed), so tau >= the write time and the optimum is max(tau_opt, w), in-memory copies restarting without storage, what a checkpoint needs to resume bit for bit (model, optimizer, learning-rate schedule, RNG state, step and data position, DataLoader, RandomSampler and DistributedSampler having no state_dict, fork_rng's default device cuda on 2.12.0 and None on 2.15.0, PaLM's skipped batches, 2204.02311 v5 section 5), resharding on load (get_state_dict, ByteCheckpoint 2407.20143 v4 with its ETTR, 1/54.20, 9.96 and 8.80 times, and v1's abstract figures), FT-HSDP's analysis on 100,000 GPUs (2602.00277 v1 sections 1 and 6.1: a failure every 18 minutes, up to 10 minutes to recover, 8/18 = 44% against 80% with 12 replicas, about 3 minutes of stall on 98K H100s of which 60 seconds detection, an analysis and not a long run), SPARe's abstract (2603.00357 v3), torchrun's elasticity (nnodes default 1:1, max-restarts default 0, all surviving workers killed on a failure or membership change, a new worker group with a new RANK and WORLD_SIZE), stragglers (2407.21783 v3 section 3.3.4, 2402.15627 v1 sections 5.1 and 6.3, about 0.5% slow machines and about 0.7% MFU from removing the ones about 10% slower) and NCCL's default 10-minute timeout, and five 2026 papers only in follow-ups (2607.04749, 2609.18178, 2610.07593, the SIGCOMM paper doi 10.1145/3789240.3829152 and the ASE paper doi 10.1145/3832783.3834462, abstracts only); a notation paragraph defining N, M1, M, tau, delta, w, R, u, phi, the expected time E_x and y and naming 2410.18124's T_f and T_s, 1302.3752's mu, C, T, R and D, collectives-ddp's M, M_i and R_i, pipeline-parallel's M_B, M_W and GPipe's M, zero-fsdp's N and params-flops' and rl-frameworks' N; CkptIntervalExplorer in the figure section with a warning callout that it is a sketch, the figure-anchored compare question (the default's 3.00 hours, 18.3 minutes losing 15.0%, 5.93 and 8.52%, 5.93 and 3.83%, and at 100,000 GPUs and a 5-minute save 10.3 minutes losing 75.5%, the async optimum 1.83 minutes pushed to 5.00 losing 51.3%, the in-memory copy 1.83 and 15.0%), the calc answer for 16,384 GPUs at 50,000 hours (183.1 minutes, 19.14 minutes, 5.23% each and 10.45%, 5.46% and 15.9%, the exact 18.48 and 14.87%; 6.05 minutes, 3.30% and 8.77% at a 0.1-minute stall, 5.99 and 8.41% exact; 7.75 minutes and 59.2% at 100,000 GPUs, 7.09 and 45.3% exact; Llama 3's 77,760 minutes over 419 interruptions, 185.6 minutes, about 50,677 hours a GPU), and a ## 手撕 section with no 手撕 question: a solution job_mtbf, young_interval, waste_first_order, lost_share, best_interval (bisection), save_state and load_state (torch.save into io.BytesIO, weights_only=True on load, the RNG restored last), tested for M1/N and its guards, Young's interval and the first-order waste with the sqrt(10) and 10 times scalings, the exponential model against a Monte Carlo of exponential failures (100,000 segments a setting, tolerances about 10 times the worst error over 300 seeds), the optimum against its equation within 1e-14 on 13 values of M and 5 stalls and a grid of 2000 points a decade, independent of R, the async bound at 18 settings, the 100,000-GPU breakdown, the calc and open answers' numbers, a CPU model with dropout trained 10 steps straight against 5, saved, loaded into objects built from another seed and 5 more, bit for bit in parameters, Adam state, learning rate and RNG, each of the RNG state, data position, optimizer and scheduler left out breaking it, nothing written to disk, torch's checkpoint, scheduler, torchrun, init_process_group and fork_rng read only through inspect, no process group, the guards on both sides, unchanged inputs and the figure twins equal to src/lib/ckpt-interval.ts at all 180 settings with the same messages (105 mutations killed on both Pythons), and E2E checking every slider, the readouts and data attributes at six settings, every readout row lighting its curve, markers and code lines, every curve point, dot and triangle taking the pointer through elementFromPoint at six settings at 1280 and 390, the colours and the lit --link-hl strokes in both themes with clear hit bands of stroke-width 0, a second tap turning it off, no stray labels, the code, the five questions, every number in the answers item by item, the prose, the callout, the notation, the overview and the window papers only in answers (43 E2E mutations killed); the glossary registers MTBF and ETTR with their detail here, training-stability and rl-frameworks point here, the three and parallelism-planning list it as related, collectives-ddp and pipeline-parallel name this page's M and M1 (and R) in their notation, the module page lists ten pages with this one's card saying 含手撕, the home tile reads 10 topics and 55 questions (the pin moves from parallelism-planning's spec), README lists the code lines linked to the figure, the keys and the solution (Vitest 157 files / 1625, pytest 1596 on torch 2.12.0 and 2.15.0, 146 pages)"
```

---

## 依赖已有页面的原文

本计划一共 88 处「原文 / 改成」。下面 76 条原文在本计划开始以前就在分支上（重放的基线 `f0807dc`），各用一次。其中第 1、31、58 条锚在同一处，都是 README 图组件清单里 `AbsPosExplorer` 那一条的开头，只是三条锚的长短不同；Task 1、3、5 依次在它前面插本任务的图。锚点的字不变，后面的任务照样找得到。第 57 条（Task 4 的解法清单）在基线上落在 `distributed/expert_parallel.py` 那一条的结尾。Task 2 在那一条后面插了 `distributed/fp8_training.py`，它和 expert_parallel 那一条以同样的话结尾，所以 Task 2 以后这条锚落在 fp8_training 那一条的结尾，Task 4 照样插在 `alignment-rl/ppo_dpo_grpo.py` 前面。另外 12 处「原文」锚在本计划前面的任务写的行上，由前面的任务保证，不在下面的清单里：

- **Task 4 的 4 处：**
  - Task 2 写的 README「联动高亮」里 fp8-training 的 key 的结尾（「最后一行读数没有 key）；ppo-dpo-grpo 的」）；
  - Task 2 新建的 fp8-training 页面的 `related`；
  - fp8-training 的 spec 的 `related` 断言；
  - fp8-training 的 spec 里首页卡片的三行。这条锚连着它前面钉本页卡片的一行，那一行留着。
- **Task 6 的 8 处：**
  - Task 4 改过的 collectives-ddp 的 `related`，和 collectives-ddp 的 spec 的 `related` 断言；
  - Task 4 新建的 parallelism-planning 页面的 `related`；
  - parallelism-planning 的 spec 的测试名、`related` 断言和 `CASES` 的最后一项（`['distributed/fp8-training/', null, ''],` 和下一行的 `] as const;`）；
  - parallelism-planning 的 spec 里首页卡片的三行（同上）；
  - Task 5 写的 README 里 `CkptIntervalExplorer` 那一条的最后一句（「圆和三角画在三块热区后面，只接它的填充（`pointer-events: fill`）。」）。

改到的已有页面有 13 页：activation-fp8-fp4、train-inference-mismatch、optimizer-memory、expert-parallel、collectives-ddp、tensor-parallel、zero-fsdp、pipeline-parallel、context-parallel、activation-recompute、batch-size-noise-scale、training-stability、rl-frameworks。它们都是 `reviewed: false`，本计划不改它们的 `reviewed` 和 `updated`；`reviewed: true` 的页一个都不改。

各条原文是谁写的，规划时用 `git blame f0807dc` 只读地查过，查的是每条锚的第一行：

- **15b**：
  - pipeline-parallel 那一版（`4c23586`）：第 36、39、40 条（activation-recompute 的 `related` 和它的 spec），第 42 条（pipeline-parallel 讲全局 batch 的一段），第 72 条（pipeline-parallel 的 spec 讲「记号」的测试名）。
  - context-parallel 那一版（`7035cc4`）：第 46、48 条（tensor-parallel 的 `related` 和它的 spec 的断言）。
  - expert-parallel 那一版（`36df1c4`）：
    - 第 14–19 条（expert-parallel 和它的 spec）；
    - 第 25 条（zero-fsdp 的 spec 里定义的次序）；
    - 第 41、44、45 条（pipeline-parallel 的 `related` 和它的 spec）；
    - 第 49、51、52 条（context-parallel 的 `related` 和它的 spec）；
    - 第 53、55 条（collectives-ddp 的 `related` 和它的 spec 的断言）。
  - D312、D313 的 `bb4a5e4` 改过的：
    - 六页的「记号」：第 20–23、26、27、34、38、43、47、50、54、64、65 条；
    - zero-fsdp 的 spec 里「记号」的公式：第 24、35 条；
    - context-parallel 的 spec：第 28 条；
    - pipeline-parallel 的 spec 讲「记号」的两处：第 73、74 条；
    - README 的联动 key 和解法清单：第 29、30、57、75、76 条。
- **15a**：
  - tensor-parallel 那一版（`9be428b`）：第 62 条（rl-frameworks 的 `related`），第 69–71 条（rl-frameworks 的 spec 讲 related 的测试）。
  - activation-recompute 那一版（`ce2fb67`）：第 32 条（zero-fsdp 的 `related`），第 37 条（activation-recompute 讲 HFU 和 MFU 的一段）。
  - D298、D299 的 `b8c68f1` 改过的第 33 条（zero-fsdp 的 `zero-choose-70b`）。
- **更早的计划**：
  - README 的 `AbsPosExplorer`：第 1、31、58 条，13b 的 `cc6d76b`。
  - activation-fp8-fp4 那一版（`a329758`）：第 2 条（glossary 的 `MXFP4`），第 3–6 条（activation-fp8-fp4 的两处和它的 spec），第 7 条（train-inference-mismatch 的「精度」一条）。
  - async-rollout 那一版（`f9fdf89`）：最后改的 train-inference-mismatch 的 `related`（第 8 条）。
  - optimizer-memory 那一版（`524d527`）：第 9–13 条。
  - D286 的 `606e8fa` 改过的 batch-size-noise-scale 的「记号」（第 56 条）。
  - mdp-bellman 那一版（`a125992`）：glossary 的 `MDP`（第 59 条）。
  - sgd-momentum-adam 那一版（`2a211a9`）：最后改的 training-stability 的 `related`（第 60 条）和它的 spec 的 `related` 断言（第 67 条）。
  - training-stability 那一版（`67b15fa`）：`stability-handle`（第 61 条），以及它的 spec 的测试名和循环（第 66、68 条）。
  - rl-frameworks 那一版（`059cff5`）：「容错」一条（第 63 条）。

规划结束时，在 `git archive f0807dc` 解出来的一份树上逐条跑过下面的检查命令，76 条都打印 `1`。开始前在本分支上再跑一遍，每行都应该打印 `1`。有不是 `1` 的，按那一条的「找不到时」处理；处理完不用在那个任务的提交说明里另写。

1. Task 1，`README.md`，图组件清单里 `AbsPosExplorer` 那一条的开头：前面插 `Fp8ScaleExplorer` 一条（排在 15b 的 `EpA2aStepper` 后面）。找不到时：在同一个清单里找到前一个任务加的那一条图（Task 1 找 15b 的 `EpA2aStepper`），把新条目接在它后面，别的条目不动；都找不到时停下来问控制方。
2. Task 2，`src/data/glossary.ts`，`MXFP4` 一条 `desc` 的开头那一行（锚在它的 `desc` 上）：这一条后面登记 `MXFP8`。找不到时：找到 `term: 'MXFP4'` 那一条，把「改成」里的 `MXFP8` 一条接在它的 `},` 后面；已经有 `term: 'MXFP8'` 时只把它的 `topic` 改成 `fp8-training`。
3. Task 2，`src/content/topics/inference/activation-fp8-fp4.mdx`，`lowbit-kernel` 答案「**FP4 训练。**」一条的最后一句：后面接一句指向 fp8-training。找不到时：在 `lowbit-kernel` 的答案里找到这一条，把「改成」里新加的一句接在这一条的末尾；找不到这一条时停下来问控制方。Task 2 的 spec 钉着新加的那一句。
4. Task 2，`src/content/topics/inference/activation-fp8-fp4.mdx`，`related` 的末尾加 `fp8-training`（共 4 个）。找不到时：这一行变了：在现有的列表末尾加上 `fp8-training`，别的不动；加完超过 8 个时停下来问控制方。
5. Task 2，`tests/e2e/activation-fp8-fp4.spec.ts`，讲缩写表和 related 的那个测试的名字：列它为相关、指过来的页多 fp8-training。找不到时：在这个 spec 里找讲 related 的那个测试，测试名照现在列它为相关、指过来的页数改。
6. Task 2，`tests/e2e/activation-fp8-fp4.spec.ts`，`others` 列表（列它为相关、指过来的页）：加上 fp8-training。找不到时：在这个测试里找 `const others` 那一行，在列表末尾加上 `'distributed/fp8-training'`。
7. Task 2，`src/content/topics/alignment-rl/train-inference-mismatch.mdx`，`mismatch-sources` 答案「**精度**」一条的最后一句：后面接一句指向 fp8-training。找不到时：在 `mismatch-sources` 的答案里找到这一条，把「改成」里新加的一句接在这一条的末尾；找不到这一条时停下来问控制方。fp8-training 的 spec 钉着新加的那一句。
8. Task 2，`src/content/topics/alignment-rl/train-inference-mismatch.mdx`，`related` 的末尾加 `fp8-training`（共 7 个）。找不到时：这一行变了：在现有的列表末尾加上 `fp8-training`，别的不动；加完超过 8 个时停下来问控制方。
9. Task 2，`src/content/topics/optimization/optimizer-memory.mdx`，`optmem-master` 答案「**补救。**」一条的最后一句：后面接一句，优化器状态和主参数留什么精度见 fp8-training。找不到时：在 `optmem-master` 的答案里找到这一条，把「改成」里新加的一句接在这一条的末尾；找不到这一条时停下来问控制方。Task 2 的 spec 钉着新加的那一句。
10. Task 2，`src/content/topics/optimization/optimizer-memory.mdx`，`related` 的末尾加 `fp8-training`（共 4 个）。找不到时：这一行变了：在现有的列表末尾加上 `fp8-training`，别的不动；加完超过 8 个时停下来问控制方。
11. Task 2，`tests/e2e/optimizer-memory.spec.ts`，讲 related 的那个测试的名字：列它为相关、指过来的页多 fp8-training。找不到时：在这个 spec 里找讲 related 的那个测试，测试名照现在列它为相关、指过来的页数改。
12. Task 2，`tests/e2e/optimizer-memory.spec.ts`，钉的 `related` 加上 `fp8-training`。找不到时：照 optimizer-memory 的 MDX 现在的 `related` 写断言（顺序和 MDX 一样）。
13. Task 2，`tests/e2e/optimizer-memory.spec.ts`，指过来的页的列表里 qlora 那一项：后面加 fp8-training 一项。找不到时：在这个列表的末尾（`] as const` 前面）加上「改成」里新加的一项。
14. Task 2，`src/content/topics/distributed/expert-parallel.mdx`，`ep-a2a-heavy` 答案「**少发。**」一条里 FP8 dispatch 那一句（以 `§IV-B`）结尾的括号）：后面接半句，scale 怎样定指向 fp8-training。找不到时：在这一条里找讲 FP8 dispatch、224 字节 scale 的那一句，把「改成」里新加的半句接在它后面；找不到时停下来问控制方。Task 2 的 spec 钉着它。
15. Task 2，`src/content/topics/distributed/expert-parallel.mdx`，`related` 的末尾加 `fp8-training`（共 6 个）。找不到时：这一行变了：在现有的列表末尾加上 `fp8-training`，别的不动；加完超过 8 个时停下来问控制方。
16. Task 2，`tests/e2e/expert-parallel.spec.ts`，讲 related 的那个测试的名字（「five pages list it as related both ways」）：五页改成六页。找不到时：在这个 spec 里找讲 related 的那个测试，测试名照现在列它为相关、指过来的页数改。
17. Task 2，`tests/e2e/expert-parallel.spec.ts`，钉的 `related` 加上 `fp8-training`。找不到时：照 expert-parallel 的 MDX 现在的 `related` 写断言（顺序和 MDX 一样）。
18. Task 2，`tests/e2e/expert-parallel.spec.ts`，列它为相关的页的列表的最后一项（context-parallel）：后面加 fp8-training 一项。找不到时：在这个列表的末尾（`] as const satisfies` 前面）加上「改成」里新加的一项。
19. Task 2，`tests/e2e/expert-parallel.spec.ts`，首页卡片的钉子（「7 个知识点 · 39 题」那三行）：删掉，交给 fp8-training 的 spec（`5 道面试题 · 含手撕` 那一行留着）。找不到时：在这个 spec 里找 `a[data-module="distributed"]` 那一行，连同它前面的注释和 `page.goto('')` 一起删掉；已经没有这三行时跳过。
20. Task 2，`src/content/topics/distributed/collectives-ddp.mdx`，「记号」里 Thakur 等的 $\gamma$ 那一个分句：后面接半句，说 fp8-training 的 $\gamma$。找不到时：在「记号」里找定义 Thakur 等的 $\gamma$ 的那一句，把「改成」里新加的半句接在它后面；找不到「记号」一段时停下来问控制方。Task 2 的 spec 钉着它。
21. Task 2，`src/content/topics/distributed/collectives-ddp.mdx`，「记号」里 Patarasuk 和 Yuan 的 $X$ 那一个分句：后面接半句，说 fp8-training 的 $X$。找不到时：在「记号」里找定义 Patarasuk 和 Yuan 的 $X$ 的那一句，把「改成」里新加的半句接在它后面；找不到「记号」一段时停下来问控制方。Task 2 的 spec 钉着它。
22. Task 2，`src/content/topics/distributed/tensor-parallel.mdx`，「记号」里 $Y$、$Z$ 那一个分句：后面接半句，说 fp8-training 的 $Y$。找不到时：在「记号」里找定义 $Y$（GeLU 的输出）的那一句，把「改成」里新加的半句接在它后面；找不到「记号」一段时停下来问控制方。Task 2 的 spec 钉着它。
23. Task 2，`src/content/topics/distributed/zero-fsdp.mdx`，「记号」里分步图的 $W$、$\nabla W$ 那一个分句：后面接半句，说 fp8-training 的 $W$、$\nabla W$，后面的分号换成句号。找不到时：在「记号」里找定义分步图的 $W$、$\nabla W$ 的那一句，把「改成」里新加的半句接在它后面；找不到「记号」一段时停下来问控制方。Task 2 改这个 spec 钉的公式和定义的次序（下面两条）。
24. Task 2，`tests/e2e/zero-fsdp.spec.ts`，「记号」的公式按出现的次序（`note.locator(ANN)` 那一行）：$W$、$\nabla W$ 后面多 fp8-training 那半句的 $W$、$\nabla W$。找不到时：在这个 spec 里找 `note.locator(ANN)` 那一行，照 zero-fsdp 的「记号」现在的公式次序写。
25. Task 2，`tests/e2e/zero-fsdp.spec.ts`，「记号」的定义按次序的列表：分步图那一句后面多 fp8-training 的那半句。找不到时：在同一个测试里找 `是一层的参数分片和梯度分片` 那一项，把「改成」里新加的一项接在它后面。
26. Task 2，`src/content/topics/distributed/pipeline-parallel.mdx`，「记号」里 2412.19437 v2 表 2 的 $F$、$B$、$W$ 那一个分句：后面接半句，说 fp8-training 的 $W$。找不到时：在「记号」里找定义表 2 的 $F$、$B$、$W$ 的那一句，把「改成」里新加的半句接在它后面；找不到「记号」一段时停下来问控制方。fp8-training 的 spec 钉着它。
27. Task 2，`src/content/topics/distributed/context-parallel.mdx`，「记号」里 $x$ 那一个分句：后面接括号，说 fp8-training 的 $x$。找不到时：在「记号」里找定义 $x$（一行里的一个分数）的那一句，把「改成」里新加的半句接在它后面；找不到「记号」一段时停下来问控制方。Task 2 的 spec 钉着它。
28. Task 2，`tests/e2e/context-parallel.spec.ts`，钉「记号」定义的列表里 $x$ 那一项：跟着改。找不到时：在这个 spec 里找 `是一行里的一个分数；` 那一项，换成「改成」的一项。
29. Task 2，`README.md`，「联动高亮」那一条里 expert-parallel 的 key 的结尾（`bwd` 是反向的两次 all-to-all）和 ppo-dpo-grpo 的开头：中间插 fp8-training 的 key。找不到时：在「联动高亮」那一条里找到前一个任务加的那一段 key（Task 2 找 expert-parallel 的），把新的一段接在它后面，别的不动。
30. Task 2，`README.md`，手撕代码清单里 `distributed/expert_parallel.py` 那一条的结尾和 `alignment-rl/ppo_dpo_grpo.py` 的开头：中间插 `distributed/fp8_training.py`。找不到时：在手撕代码清单里找到前一个任务加的那一条解法（Task 2 找 `distributed/expert_parallel.py`），把新条目接在它后面，别的不动。
31. Task 3，`README.md`，图组件清单里 `AbsPosExplorer` 那一条的开头（锚到 `client:visible`）：前面插 `ParallelPlanExplorer` 一条（排在 Task 1 的 `Fp8ScaleExplorer` 后面）。找不到时：在同一个清单里找到前一个任务加的那一条图（Task 3 找 Task 1 的 `Fp8ScaleExplorer`），把新条目接在它后面，别的条目不动；都找不到时停下来问控制方。
32. Task 4，`src/content/topics/distributed/zero-fsdp.mdx`，`related` 的末尾加 `parallelism-planning`（共 8 个，到上限）。找不到时：这一行变了：在现有的列表末尾加上 `parallelism-planning`，别的不动；加完超过 8 个时停下来问控制方。
33. Task 4，`src/content/topics/distributed/zero-fsdp.mdx`，`zero-choose-70b` 答案里 TP + FSDP 一项的最后一句（指向 tensor-parallel 的那一句）：后面接一句指向 parallelism-planning。找不到时：在 `zero-choose-70b` 的答案里找到这一条，把「改成」里新加的一句接在这一条的末尾；找不到这一条时停下来问控制方。Task 4 的 spec 钉着新加的那一句。
34. Task 4，`src/content/topics/distributed/zero-fsdp.mdx`，「记号」一段的最后一句（「本页读的论文版本是 1710.03740 v3」）：前面插一句，说 parallelism-planning 的 $N$、$m$、$s$。找不到时：把「改成」里新加的一句插在「记号」一段的最后一句前面；找不到「记号」一段时停下来问控制方。Task 4 的 spec 钉着它。
35. Task 4，`tests/e2e/zero-fsdp.spec.ts`，「记号」的公式按出现的次序（`note.locator(ANN)` 那一行的末尾）：加上 parallelism-planning 那一句的公式。找不到时：在这个 spec 里找 `note.locator(ANN)` 那一行，照 zero-fsdp 的「记号」现在的公式次序写。
36. Task 4，`src/content/topics/distributed/activation-recompute.mdx`，`related` 的末尾加 `parallelism-planning`（共 6 个）。找不到时：这一行变了：在现有的列表末尾加上 `parallelism-planning`，别的不动；加完超过 8 个时停下来问控制方。
37. Task 4，`src/content/topics/distributed/activation-recompute.mdx`，「推导」里 HFU 和 MFU 那一段的最后一句（$1 + s/6h$，§6.3）：后面接一句指向 parallelism-planning。找不到时：在「推导」里找讲 HFU 和 MFU 的那一段，把「改成」里新加的一句接在段末；找不到时停下来问控制方。Task 4 的 spec 钉着它。
38. Task 4，`src/content/topics/distributed/activation-recompute.mdx`，「记号」里讲字节数的那一句的开头：前面插一句，说 parallelism-planning 的 $m$、$v$、$B$、$N$。找不到时：把「改成」里新加的一句插在「记号」里讲字节数的那一句前面；找不到「记号」一段时停下来问控制方。Task 4 的 spec 钉着它。
39. Task 4，`tests/e2e/activation-recompute.spec.ts`，讲 related 的那个测试的名字：加上 parallelism-planning。找不到时：在这个 spec 里找讲 related 的那个测试，测试名照现在列它为相关、指过来的页数改。
40. Task 4，`tests/e2e/activation-recompute.spec.ts`，钉的 `related` 加上 `parallelism-planning`。找不到时：照 activation-recompute 的 MDX 现在的 `related` 写断言（顺序和 MDX 一样）。
41. Task 4，`src/content/topics/distributed/pipeline-parallel.mdx`，`related` 的末尾加 `parallelism-planning`（共 4 个）。找不到时：这一行变了：在现有的列表末尾加上 `parallelism-planning`，别的不动；加完超过 8 个时停下来问控制方。
42. Task 4，`src/content/topics/distributed/pipeline-parallel.mdx`，「推导」里讲全局 batch 的那一段的最后一句（「下一级再在节点内 all-gather。」）：后面接一句指向 parallelism-planning。找不到时：在「推导」里找讲全局 batch 和级间传输的那一段，把「改成」里新加的一句接在段末；找不到时停下来问控制方。Task 4 的 spec 钉着它。
43. Task 4，`src/content/topics/distributed/pipeline-parallel.mdx`，「记号」里「$B$ 是 Ring Attention 论文记的带宽。」那一个分句：后面接一句，说 parallelism-planning 的 $B$、$N$。找不到时：在「记号」里找定义上下文并行那一页的 $B$ 的那一句，把「改成」里新加的半句接在它后面；找不到「记号」一段时停下来问控制方。Task 4 的 spec 钉着它，Task 6 的 spec 也锚在这一项上。
44. Task 4，`tests/e2e/pipeline-parallel.spec.ts`，讲 related 的那个测试的名字：加上 parallelism-planning。找不到时：在这个 spec 里找讲 related 的那个测试，测试名照现在列它为相关、指过来的页数改。
45. Task 4，`tests/e2e/pipeline-parallel.spec.ts`，钉的 `related` 加上 `parallelism-planning`。找不到时：照 pipeline-parallel 的 MDX 现在的 `related` 写断言（顺序和 MDX 一样）。
46. Task 4，`src/content/topics/distributed/tensor-parallel.mdx`，`related` 的末尾加 `parallelism-planning`（共 5 个）。找不到时：这一行变了：在现有的列表末尾加上 `parallelism-planning`，别的不动；加完超过 8 个时停下来问控制方。
47. Task 4，`src/content/topics/distributed/tensor-parallel.mdx`，「记号」里 params-flops 用 $d$ 那一句的开头：前面插一句，说 parallelism-planning 的 $m$、$B$。找不到时：把「改成」里新加的一句插在「记号」里讲 params-flops 的 $d$ 那一句前面；找不到「记号」一段时停下来问控制方。Task 4 的 spec 钉着它。
48. Task 4，`tests/e2e/tensor-parallel.spec.ts`，钉的 `related` 加上 `parallelism-planning`。找不到时：照 tensor-parallel 的 MDX 现在的 `related` 写断言（顺序和 MDX 一样）。
49. Task 4，`src/content/topics/distributed/context-parallel.mdx`，`related` 的末尾加 `parallelism-planning`（共 5 个）。找不到时：这一行变了：在现有的列表末尾加上 `parallelism-planning`，别的不动；加完超过 8 个时停下来问控制方。
50. Task 4，`src/content/topics/distributed/context-parallel.mdx`，「记号」一段的最后一句（「本页读的论文版本是 2105.13120 v3」）：前面插一句，说 parallelism-planning 的 $N$、$B$。找不到时：把「改成」里新加的一句插在「记号」一段的最后一句前面；找不到「记号」一段时停下来问控制方。Task 4 的 spec 钉着它。
51. Task 4，`tests/e2e/context-parallel.spec.ts`，讲 related 的那个测试的名字：加上 parallelism-planning。找不到时：在这个 spec 里找讲 related 的那个测试，测试名照现在列它为相关、指过来的页数改。
52. Task 4，`tests/e2e/context-parallel.spec.ts`，钉的 `related` 加上 `parallelism-planning`。找不到时：照 context-parallel 的 MDX 现在的 `related` 写断言（顺序和 MDX 一样）。
53. Task 4，`src/content/topics/distributed/collectives-ddp.mdx`，`related` 的末尾加 `parallelism-planning`（共 5 个）。找不到时：这一行变了：在现有的列表末尾加上 `parallelism-planning`，别的不动；加完超过 8 个时停下来问控制方。
54. Task 4，`src/content/topics/distributed/collectives-ddp.mdx`，「记号」里讲 batch-size-noise-scale 的 $D$ 那一句的开头：前面插一句，说 parallelism-planning 的 $N$、$m$、$p$、$a$、$s$。找不到时：把「改成」里新加的一句插在「记号」里讲 batch-size-noise-scale 的那一句前面；找不到「记号」一段时停下来问控制方。Task 4 的 spec 钉着它。
55. Task 4，`tests/e2e/collectives-ddp.spec.ts`，钉的 `related` 加上 `parallelism-planning`。找不到时：照 collectives-ddp 的 MDX 现在的 `related` 写断言（顺序和 MDX 一样）。
56. Task 4，`src/content/topics/optimization/batch-size-noise-scale.mdx`，「记号」里 $G_{\text{est}}$ 那一个分句：后面接一句，说 parallelism-planning 的 $B$（同一个量，按序列条数计）。找不到时：在「记号」里找定义 $G_{\text{est}}$ 的那一句，把「改成」里新加的半句接在它后面；找不到「记号」一段时停下来问控制方。parallelism-planning 的 spec 钉着它。
57. Task 4，`README.md`，手撕代码清单里前一条解法的结尾（演练时是 Task 2 加的 `distributed/fp8_training.py` 那一条，它和 expert_parallel 那一条以同样的话结尾）和 `alignment-rl/ppo_dpo_grpo.py` 的开头：中间插 `distributed/parallel_plan.py`。找不到时：在手撕代码清单里找到前一个任务加的那一条解法（Task 4 找 Task 2 的 `distributed/fp8_training.py`），把新条目接在它后面，别的不动。
58. Task 5，`README.md`，图组件清单里 `AbsPosExplorer` 那一条的开头：前面插 `CkptIntervalExplorer` 一条（排在 Task 3 的 `ParallelPlanExplorer` 后面）。找不到时：在同一个清单里找到前一个任务加的那一条图（Task 5 找 Task 3 的 `ParallelPlanExplorer`），把新条目接在它后面，别的条目不动；都找不到时停下来问控制方。
59. Task 6，`src/data/glossary.ts`，`MDP` 一条的开头（`{` 和 `term: 'MDP'` 两行）：前面登记 `MTBF` 和 `ETTR`。找不到时：找到 `term: 'MDP'` 那一条，把「改成」里的两条插在它前面；已经有 `term: 'MTBF'` 或 `term: 'ETTR'` 时只把它的 `topic` 改成 `fault-tolerance`。
60. Task 6，`src/content/topics/pretraining/training-stability.mdx`，`related` 的末尾加 `fault-tolerance`（共 5 个）。找不到时：这一行变了：在现有的列表末尾加上 `fault-tolerance`，别的不动；加完超过 8 个时停下来问控制方。
61. Task 6，`src/content/topics/pretraining/training-stability.mdx`，`stability-handle` 答案「**回滚、跳数据。**」一条的最后一句（Molybog 等 §7.1）：后面接一句指向 fault-tolerance。找不到时：在 `stability-handle` 的答案里找到这一条，把「改成」里新加的一句接在这一条的末尾；找不到这一条时停下来问控制方。Task 6 的 spec 钉着新加的那一句。
62. Task 6，`src/content/topics/rl-gym/rl-frameworks.mdx`，`related` 的末尾加 `fault-tolerance`（共 6 个）。找不到时：这一行变了：在现有的列表末尾加上 `fault-tolerance`，别的不动；加完超过 8 个时停下来问控制方。
63. Task 6，`src/content/topics/rl-gym/rl-frameworks.mdx`，`rlfw-tradeoffs` 答案「**容错。**」一条的最后一句（快 8.4% 到 17.4%）：后面接一句指向 fault-tolerance。找不到时：在 `rlfw-tradeoffs` 的答案里找到这一条，把「改成」里新加的一句接在这一条的末尾；找不到这一条时停下来问控制方。Task 6 的 spec 钉着新加的那一句。
64. Task 6，`src/content/topics/distributed/collectives-ddp.mdx`，「记号」里 $M_i$ 那一个分句：后面加括号，说 fault-tolerance 的 $M$、$M_1$、$R$。找不到时：在「记号」里找定义 $M_i$（第 $i$ 个桶的大小）的那一句，把「改成」里新加的半句接在它后面；找不到「记号」一段时停下来问控制方。Task 6 的 spec 钉着它。
65. Task 6，`src/content/topics/distributed/pipeline-parallel.mdx`，「记号」里 $M_B$、$M_W$ 那一个分句：后面加括号，说 fault-tolerance 的 $M$、$M_1$。找不到时：在「记号」里找定义 $M_B$、$M_W$ 的那一句，把「改成」里新加的半句接在它后面；找不到「记号」一段时停下来问控制方。Task 6 的 spec 钉着它。
66. Task 6，`tests/e2e/training-stability.spec.ts`，讲 related 的那个测试的名字：列它为相关的页多 fault-tolerance。找不到时：在这个 spec 里找讲 related 的那个测试，测试名照现在列它为相关、指过来的页数改。
67. Task 6，`tests/e2e/training-stability.spec.ts`，钉的 `related` 加上 `fault-tolerance`。找不到时：照 training-stability 的 MDX 现在的 `related` 写断言（顺序和 MDX 一样）。
68. Task 6，`tests/e2e/training-stability.spec.ts`，列它为相关的页的循环（qk-norm、moe-load-balancing、scaling-laws）：加上 fault-tolerance。找不到时：在这个测试里找这个 `for` 循环，在列表末尾加上 `'distributed/fault-tolerance/'`。
69. Task 6，`tests/e2e/rl-frameworks.spec.ts`，讲 related 的那个测试的名字：指过来、列为相关的页各多一页。找不到时：在这个 spec 里找讲 related 的那个测试，测试名照现在列它为相关、指过来的页数改。
70. Task 6，`tests/e2e/rl-frameworks.spec.ts`，钉的 `related`（排过序）加上 `fault-tolerance`。找不到时：照 rl-frameworks 的 MDX 现在的 `related` 写断言（顺序和 MDX 一样）。
71. Task 6，`tests/e2e/rl-frameworks.spec.ts`，`back` 列表（指过来、列为相关的页）：加上 fault-tolerance。找不到时：在这个测试里找 `const back` 那一行，在列表末尾加上 `'distributed/fault-tolerance/'`。
72. Task 6，`tests/e2e/pipeline-parallel.spec.ts`，讲「记号」的那个测试的名字：点名的页多一页。找不到时：在这个 spec 里找讲「记号」冲突的那个测试，测试名照现在点名的页数加一。
73. Task 6，`tests/e2e/pipeline-parallel.spec.ts`，「记号」的分句列表的最后一项（「是 Ring Attention 论文记的带宽。」）：后面加 fault-tolerance 那半句。找不到时：在这个测试的分句列表末尾（`])` 前面）加上「改成」里新加的一项。
74. Task 6，`tests/e2e/pipeline-parallel.spec.ts`，别的页的「记号」点名本页的 `CASES` 里 zero-fsdp 那一项：后面加 fault-tolerance 一项。找不到时：在 `CASES` 的末尾（`] as const;` 前面）加上「改成」里新加的一项。
75. Task 6，`README.md`，「联动高亮」那一条里 ppo-dpo-grpo 的 key 的开头：前面插 fault-tolerance 的 key（排在 Task 4 的 parallelism-planning 后面）。找不到时：在「联动高亮」那一条里找到前一个任务加的那一段 key（Task 6 找 Task 4 的 parallelism-planning 的），把新的一段接在它后面，别的不动。
76. Task 6，`README.md`，手撕代码清单里 `alignment-rl/ppo_dpo_grpo.py` 那一条（连同前面的「、」）：前面插 `distributed/fault_tolerance.py`（排在 Task 4 的 `distributed/parallel_plan.py` 后面）。找不到时：在手撕代码清单里找到前一个任务加的那一条解法（Task 6 找 Task 4 的 `distributed/parallel_plan.py`），把新条目接在它后面，别的不动。

检查命令（在仓库根目录跑，每行都应该打印 `1`，顺序和上面的编号一样）：

```bash
command grep -cF '  - `AbsPosExplorer`（absolute-position 的 Explorable' README.md
python3 -c 'print(open("src/data/glossary.ts", encoding="utf-8").read().count("      desc: \x27微缩放（Microscaling）规范里的 4 位格式：每 32 个 FP4 值共用一个 8 位的 scale，scale 只能是 2 的幂，平均每个值 4.25 bit。Blackwell 的 Tensor Core 支持。\x27,\n      topic: \x27activation-fp8-fp4\x27,\n    },\n"))'
command grep -cF '两边给同一个 token 的概率差得更多，见「训推不一致与修正」那一页。' src/content/topics/inference/activation-fp8-fp4.mdx
command grep -cF 'related: [weight-quantization, flash-attention, train-inference-mismatch]' src/content/topics/inference/activation-fp8-fp4.mdx
python3 -c 'print(open("tests/e2e/activation-fp8-fp4.spec.ts", encoding="utf-8").read().count("test(\x27the glossary sends INT8, INT4, FP4, MXFP4, NVFP4 and FP8 here; weight-quantization, flash-attention and train-inference-mismatch point here and back\x27, async ({ page }) => {"))'
python3 -c 'print(open("tests/e2e/activation-fp8-fp4.spec.ts", encoding="utf-8").read().count("const others = [\x27inference/weight-quantization\x27, \x27inference/flash-attention\x27, \x27alignment-rl/train-inference-mismatch\x27];"))'
command grep -cF 'FP8、FP4 这些低精度格式本身见「激活量化与低精度格式：SmoothQuant、FP8、FP4 与 KV 量化」那一页。' src/content/topics/alignment-rl/train-inference-mismatch.mdx
command grep -cF 'related: [grpo-variants, kl-estimators, moe-basics, continuous-batching, activation-fp8-fp4, async-rollout]' src/content/topics/alignment-rl/train-inference-mismatch.mdx
command grep -cF '状态很小的优化器（Adafactor、不带动量的 SGD）配随机舍入时，每个参数可以只有几个字节（本页的读法）。' src/content/topics/optimization/optimizer-memory.mdx
command grep -cF 'related: [shampoo-soap, zero-fsdp, qlora]' src/content/topics/optimization/optimizer-memory.mdx
python3 -c 'print(open("tests/e2e/optimizer-memory.spec.ts", encoding="utf-8").read().count("test(\x27shampoo-soap, zero-fsdp and qlora list it as related both ways and point here, and it is the sixth page of the module\x27, async ({ page }) => {"))'
python3 -c 'print(open("tests/e2e/optimizer-memory.spec.ts", encoding="utf-8").read().count("expect(related).toEqual([\x27shampoo-soap\x27, \x27zero-fsdp\x27, \x27qlora\x27]);"))'
python3 -c 'print(open("tests/e2e/optimizer-memory.spec.ts", encoding="utf-8").read().count("    [\x27sft-peft/qlora/\x27, \x27#interview\x27, `优化器状态本身有多大、怎样把它压到 8 bit 或只在低秩子空间里存，见${TITLE}。`],\n"))'
command grep -cF '2603.13606 v3 `§IV-B`）；限制每个 token 去的节点数' src/content/topics/distributed/expert-parallel.mdx
command grep -cF 'related: [moe-inference, moe-load-balancing, pipeline-parallel, context-parallel, collectives-ddp]' src/content/topics/distributed/expert-parallel.mdx
command grep -cF 'five pages list it as related both ways, and it is the seventh page of the module' tests/e2e/expert-parallel.spec.ts
python3 -c 'print(open("tests/e2e/expert-parallel.spec.ts", encoding="utf-8").read().count("expect(related).toEqual([\x27moe-inference\x27, \x27moe-load-balancing\x27, \x27pipeline-parallel\x27, \x27context-parallel\x27, \x27collectives-ddp\x27]);"))'
python3 -c 'print(open("tests/e2e/expert-parallel.spec.ts", encoding="utf-8").read().count("    [\x27distributed/context-parallel/\x27, null, \x27\x27, 1],\n  ] as const satisfies"))'
python3 -c 'print(open("tests/e2e/expert-parallel.spec.ts", encoding="utf-8").read().count("  await expect(page.locator(\x27article[data-topic=\"expert-parallel\"]\x27)).toContainText(\x275 道面试题 · 含手撕\x27);\n  // 首页的「分布式训练 / Infra」卡片：7 个知识点、6 + 6 + 6 + 5 + 6 + 5 + 5 = 39 道题\n  await page.goto(\x27\x27);\n  await expect(page.locator(\x27a[data-module=\"distributed\"]\x27)).toContainText(\x277 个知识点 · 39 题\x27);\n"))'
command grep -cF '$\gamma$ 是 Thakur 等的每字节归约时间，本页的式子不计。' src/content/topics/distributed/collectives-ddp.mdx
command grep -cF '$X$ 是 Patarasuk 和 Yuan 的元素数。' src/content/topics/distributed/collectives-ddp.mdx
command grep -cF '$Y$ 是 GeLU 的输出，$Z$ 是 MLP 的输出；' src/content/topics/distributed/tensor-parallel.mdx
command grep -cF '分步图里 $W$、$\nabla W$ 是一层的参数分片和梯度分片；手撕题的代码里' src/content/topics/distributed/zero-fsdp.mdx
python3 -c 'print(open("tests/e2e/zero-fsdp.spec.ts", encoding="utf-8").read().count("\x27M\x27, \x27\\\\beta\x27, \x27k\x27, \x27n\x27, \x27W\x27, \x27\\\\nabla W\x27, \x27N\x27, \x27r\x27,"))'
python3 -c 'print(open("tests/e2e/zero-fsdp.spec.ts", encoding="utf-8").read().count("\x27是一层的参数分片和梯度分片\x27, \x27卡数写作 n（就是\x27,"))'
command grep -cF '它的 $F$、$B$、$W$ 是一个前向 chunk、一个完整的反向 chunk 和其中对权重那部分的时间，' src/content/topics/distributed/pipeline-parallel.mdx
command grep -cF '$x$ 是一行里的一个分数；' src/content/topics/distributed/context-parallel.mdx
python3 -c 'print(open("tests/e2e/context-parallel.spec.ts", encoding="utf-8").read().count("    \x27是一行里的一个分数；\x27,\n"))'
command grep -cF '`bwd` 是反向的两次 all-to-all）；ppo-dpo-grpo 的' README.md
command grep -cF '的 32 个读数逐个对上，守卫和错误信息一样（`_js` 打印的数按字面的值核对））、`alignment-rl/ppo_dpo_grpo.py`' README.md
command grep -cF '  - `AbsPosExplorer`（absolute-position 的 Explorable，`client:visible`）' README.md
command grep -cF 'related: [ppo-dpo-grpo, mlp-backprop, rl-frameworks, lora, optimizer-memory, collectives-ddp, activation-recompute]' src/content/topics/distributed/zero-fsdp.mdx
command grep -cF '张量并行每层怎样切、通信多少，见「张量并行与序列并行：Megatron 的列切、行切与 SP」那一页。' src/content/topics/distributed/zero-fsdp.mdx
command grep -cF '本页读的论文版本是 1710.03740 v3' src/content/topics/distributed/zero-fsdp.mdx
python3 -c 'print(open("tests/e2e/zero-fsdp.spec.ts", encoding="utf-8").read().count("\x27W\x27, \x27N\x27, \x27s\x27, \x27j\x27, \x27k\x27, \x27\\\\beta\x27]);"))'
command grep -cF 'related: [zero-fsdp, tensor-parallel, mlp-backprop, flash-attention, pipeline-parallel]' src/content/topics/distributed/activation-recompute.mdx
command grep -cF '论文的方法（序列并行加选择性重算）是 $1 + s/6h$（§6.3）。' src/content/topics/distributed/activation-recompute.mdx
command grep -cF '字节数按 16 位的激活每个元素 2 字节' src/content/topics/distributed/activation-recompute.mdx
python3 -c 'print(open("tests/e2e/activation-recompute.spec.ts", encoding="utf-8").read().count("test(\x27zero-fsdp, tensor-parallel, mlp-backprop, flash-attention and pipeline-parallel list it as related both ways,"))'
python3 -c 'print(open("tests/e2e/activation-recompute.spec.ts", encoding="utf-8").read().count("expect(related).toEqual([\x27zero-fsdp\x27, \x27tensor-parallel\x27, \x27mlp-backprop\x27, \x27flash-attention\x27, \x27pipeline-parallel\x27]);"))'
command grep -cF 'related: [activation-recompute, context-parallel, expert-parallel]' src/content/topics/distributed/pipeline-parallel.mdx
command grep -cF '下一级再在节点内 all-gather。' src/content/topics/distributed/pipeline-parallel.mdx
command grep -cF '$B$ 是 Ring Attention 论文记的带宽。' src/content/topics/distributed/pipeline-parallel.mdx
python3 -c 'print(open("tests/e2e/pipeline-parallel.spec.ts", encoding="utf-8").read().count("test(\x27activation-recompute, context-parallel and expert-parallel list it as related both ways,"))'
python3 -c 'print(open("tests/e2e/pipeline-parallel.spec.ts", encoding="utf-8").read().count("expect(related).toEqual([\x27activation-recompute\x27, \x27context-parallel\x27, \x27expert-parallel\x27]);"))'
command grep -cF 'related: [collectives-ddp, activation-recompute, rl-frameworks, context-parallel]' src/content/topics/distributed/tensor-parallel.mdx
command grep -cF '「参数量与 FLOPs（6ND）」那一页用 $d$ 表示隐藏维度' src/content/topics/distributed/tensor-parallel.mdx
python3 -c 'print(open("tests/e2e/tensor-parallel.spec.ts", encoding="utf-8").read().count("expect(related).toEqual([\x27collectives-ddp\x27, \x27activation-recompute\x27, \x27rl-frameworks\x27, \x27context-parallel\x27]);"))'
command grep -cF 'related: [tensor-parallel, flash-attention, pipeline-parallel, expert-parallel]' src/content/topics/distributed/context-parallel.mdx
command grep -cF '本页读的论文版本是 2105.13120 v3' src/content/topics/distributed/context-parallel.mdx
python3 -c 'print(open("tests/e2e/context-parallel.spec.ts", encoding="utf-8").read().count("test(\x27tensor-parallel, flash-attention, pipeline-parallel and expert-parallel list it as related both ways,"))'
python3 -c 'print(open("tests/e2e/context-parallel.spec.ts", encoding="utf-8").read().count("expect(related).toEqual([\x27tensor-parallel\x27, \x27flash-attention\x27, \x27pipeline-parallel\x27, \x27expert-parallel\x27]);"))'
command grep -cF 'related: [zero-fsdp, tensor-parallel, batch-size-noise-scale, expert-parallel]' src/content/topics/distributed/collectives-ddp.mdx
command grep -cF '「Batch 大小与梯度噪声尺度：临界 batch 与换 batch 的规则」那一页的 $D$ 是 token 数' src/content/topics/distributed/collectives-ddp.mdx
python3 -c 'print(open("tests/e2e/collectives-ddp.spec.ts", encoding="utf-8").read().count("expect(related).toEqual([\x27zero-fsdp\x27, \x27tensor-parallel\x27, \x27batch-size-noise-scale\x27, \x27expert-parallel\x27]);"))'
command grep -cF '$G_{\text{est}}$ 是一个 batch 的平均梯度。' src/content/topics/optimization/batch-size-noise-scale.mdx
command grep -cF '守卫和错误信息一样（`_js` 打印的数按字面的值核对））、`alignment-rl/ppo_dpo_grpo.py`' README.md
command grep -cF '  - `AbsPosExplorer`（absolute-position 的 Explorable，' README.md
python3 -c 'print(open("src/data/glossary.ts", encoding="utf-8").read().count("    {\n      term: \x27MDP\x27,\n"))'
command grep -cF 'related: [qk-norm, moe-load-balancing, scaling-laws, sgd-momentum-adam]' src/content/topics/pretraining/training-stability.mdx
command grep -cF 'Molybog 等（2304.09871）§7.1 说，跳 batch 只在训练早期比较管用。' src/content/topics/pretraining/training-stability.mdx
command grep -cF 'related: [async-rollout, zero-fsdp, speculative-decoding, pd-disaggregation, tensor-parallel]' src/content/topics/rl-gym/rl-frameworks.mdx
command grep -cF '端到端训练快 8.4% 到 17.4%。' src/content/topics/rl-gym/rl-frameworks.mdx
command grep -cF '$M_i$ 是第 $i$ 个桶的大小。' src/content/topics/distributed/collectives-ddp.mdx
command grep -cF '$M_B$、$M_W$ 是为一个 B、一个 W 存的激活，' src/content/topics/distributed/pipeline-parallel.mdx
python3 -c 'print(open("tests/e2e/training-stability.spec.ts", encoding="utf-8").read().count("test(\x27qk-norm and moe-load-balancing point here, they and scaling-laws list it as related both ways, and it is the third page of the module\x27"))'
python3 -c 'print(open("tests/e2e/training-stability.spec.ts", encoding="utf-8").read().count("expect(related).toEqual([\x27qk-norm\x27, \x27moe-load-balancing\x27, \x27scaling-laws\x27, \x27sgd-momentum-adam\x27]);"))'
python3 -c 'print(open("tests/e2e/training-stability.spec.ts", encoding="utf-8").read().count("for (const p of [\x27transformer/qk-norm/\x27, \x27architectures/moe-load-balancing/\x27, \x27pretraining/scaling-laws/\x27]) {"))'
python3 -c 'print(open("tests/e2e/rl-frameworks.spec.ts", encoding="utf-8").read().count("test(\x27six pages point here, five list it as related, and rl-frameworks closes the ten pages of rl-gym\x27"))'
python3 -c 'print(open("tests/e2e/rl-frameworks.spec.ts", encoding="utf-8").read().count("expect(related.sort()).toEqual([\x27async-rollout\x27, \x27pd-disaggregation\x27, \x27speculative-decoding\x27, \x27tensor-parallel\x27, \x27zero-fsdp\x27]);"))'
python3 -c 'print(open("tests/e2e/rl-frameworks.spec.ts", encoding="utf-8").read().count("const back = [\x27rl-gym/async-rollout/\x27, \x27distributed/zero-fsdp/\x27, \x27inference/speculative-decoding/\x27, \x27inference/pd-disaggregation/\x27, \x27distributed/tensor-parallel/\x27];"))'
python3 -c 'print(open("tests/e2e/pipeline-parallel.spec.ts", encoding="utf-8").read().count("test(\x27the notation names the clashes with five pages, and those pages name this one\x27"))'
python3 -c 'print(open("tests/e2e/pipeline-parallel.spec.ts", encoding="utf-8").read().count("    \x27是 Ring Attention 论文记的带宽。\x27,\n  ])"))'
python3 -c 'print(open("tests/e2e/pipeline-parallel.spec.ts", encoding="utf-8").read().count("    [\x27distributed/zero-fsdp/\x27, `${TITLE}的`, [\x27是 GPipe 论文里的级数\x27, \x27在那一页记作\x27, \x27是 DeepSeek-V3 技术报告表 2 里对权重的梯度那部分的时间，不是本页分步图里的参数分片\x27], [\x27N_{\\\\text{DP}}\x27]],\n"))'
command grep -cF '；ppo-dpo-grpo 的 `policy`' README.md
command grep -cF '、`alignment-rl/ppo_dpo_grpo.py`（DPO loss 和 GRPO，PyTorch）' README.md
```

## Self-review

- **brief 的覆盖：**
  - 三个知识点 fp8-training、parallelism-planning、fault-tolerance，order 8、9、10，写完以后分布式训练这个模块的十页齐了。
  - 新题 5 + 6 + 5 = 16 道，题目 id 前缀 `fp8t-`、`parplan-`、`fault-`（规划时查过没人用）。
  - 只有 fp8-training 有手撕题（`fp8t-handwrite`）。parallelism-planning 和 fault-tolerance 有「手撕」一节和解法，没有手撕题。
  - 每页一道对比题，对着本页的图（`Fp8ScaleExplorer`、`ParallelPlanExplorer`、`CkptIntervalExplorer`），要用户确认（Design decision 1）。
  - 三张图的数都在 `src/lib/` 里算出。合成的矩阵、示意的 70B 和随手取的时间在图注和提示框里写明「示意」，parallelism-planning 的 MFU 读数也标「示意」（Design decision 5）。
  - 三个解法必做，都不建进程组、不开网络、不写文件。`torch` 只在 CPU 上用：
    - fp8-training 的测试拿它的 `float8_e4m3fn` 对照；
    - fault-tolerance 的解法和测试存取一个小模型的状态；
    - parallelism-planning 不用 `torch`。
    - 两个版本上都读了源码、跑了小例子（Design decision 11）。
  - 16 篇窗口论文只在追问里：fp8-training 8 篇，parallelism-planning 3 篇，fault-tolerance 5 篇。
- **15a、15b 审核的教训：** 逐条对过，见 Design decision 8。
  - `aria-label`、`data-*` 和每一行读数，单元测试在每个设定上都钉了：6 个、60 个、180 个。
  - 接指针的范围就是看得见的那一块：
    - parallelism-planning 的透明矩形和它盖住的一样大，不窄于 8，`stroke-width: 0`；
    - fault-tolerance 的三块热区按相邻两线的中点和框顶裁开，线上的圆和三角画在热区后面、只接填充。
  - 每个守卫两边都钉，两个孪生报同样的话，`_js` 按字面的字符串核对。
  - 页面、答案、图注、「测试」一段和 README 里的每个数都钉了，对比题的答案按条钉。
  - 等价的写法比完所有情况：
    - 四种粒度逐块量化，和按下标另算的比；
    - 显存的式子，和 zero-fsdp、activation-recompute、pipeline-parallel、tensor-parallel 的解法在同样的设定下逐个比；
    - 精确的最低点，和每十倍 2000 个点的网格比。
  - 「记号」撞车两边都写，每一处都有 spec 钉。例外是 activation-fp8-fp4、optimizer-memory、zero-fsdp、rl-frameworks 四页，只在新页这边写了，留给批次审核（Design decision 3）。
  - 论文和 `torch` 的版本，每一处出现都带。
- **变异检查：**
  - Vitest：Task 1 的 110 条、Task 3 的 94 条、Task 5 的 91 条。
  - pytest：Task 2 的 76 条、Task 4 的 90 条、Task 6 的 105 条，两种 Python 上失败的个数一样。
  - E2E：Task 2 的 35 条、Task 4 的 38 条、Task 6 的 43 条。
  - 规划时每一条都单独跑过，都失败，失败的个数写在清单里。E2E 的先 `npm run build` 再跑本页的 spec；Task 2 的第 25、28 条改组件的源文件，要重新构建。
  - E2E 的变异是在各自分开的分支上跑的。接到链上以后原文变了的只有两条：Task 4 的第 21 条和 Task 6 的第 25 条（两页的 `related` 各多一页），都在链上重跑过，还是 `2 failed`。
  - `related` 改成单向的，构建就失败，所以不放进 E2E 的清单。
- **没有占位：**
  - 每一步的代码、命令和预期输出都写全了。
  - 演练树上的文件原样贴进来：三个新页面，三个解法和它们的测试，三个组件，三个库文件和它们的单元测试，三个 spec，三段 CSS。
  - 88 处「原文 / 改成」，都是演练时按次序替换过的字。
- **名字一致：**
  - Task 1、3、5 的 Produces 里的函数名、常数、类名和联动 key，和 Task 2、4、6 的页面、spec、`@hl` 一致（演练时每个任务的 E2E 都过了）。
  - 三个 Python 孪生的读数和守卫，和 TypeScript 的逐个相同（pytest 读单元测试里的表）。
- **演练时改过的地方（都已经在上面的文字里）：**
  - fault-tolerance 的图，滑块的值栏从 6.5em 改成 7em：「100,000 小时」约 93px，在 88px 里换行，E2E 抓到的。
  - parallelism-planning 的第一个滑块改叫「配置 t × p × N_DP」：原来的「并行配置 t × p × N_DP」在 1024 下折行。图的 `aria-label` 仍以「并行配置 t × p × N_DP = …」开头。
  - parallelism-planning 的图注写 8,192、4,096。
  - `test_parallel_plan.py` 里一行引了四句 zero-fsdp 的话，每句各带一个冒号，拆成四行。
  - parallelism-planning 的测试补了五条：张量并行的度不整除头数、$p = L$、`_js` 的 1e20、图的 batch 守卫用 $2n$、`ROUND_HALF_EVEN`。原来这五条变异活下来。
  - fault-tolerance 的最低点用二分法解 $u + \ln(1 - u) = -\text{stall}/M$：标准库没有 Lambert W，两个孪生二分同样的双精度数，到最后一位都一样。
  - fault-tolerance 的内存副本那条线用 `--text`：`--viz-latent` 在浅色主题下离 `--accent` 只有 15.9 ΔE76。
- **接链时补的（三页分在三个分支上演练，各自看不见另外两页）：**
  - Task 4 的 3 处：fp8-training 的 `related`、它的 spec 的 `related` 断言、首页卡片的钉子。
  - Task 6 的：
    - 5 处 parallelism-planning：`related`，spec 的测试名、`related` 断言、`CASES`，首页卡片的钉子；
    - collectives-ddp 的 `related` 和它的 spec 两处，改成以 Task 4 的字为原文；
    - fault-tolerance 页面和 spec 里的 `related`、`CASES`、模块页的前 10 页和首页的「10 个知识点 · 55 题」。
  - README 的锚改成后面的任务排在前面的任务后面。
  - MEAS 里 Task 2、Task 4 也改到的几页（collectives-ddp、tensor-parallel、zero-fsdp、pipeline-parallel、context-parallel），行内公式的个数和最宽的宽度在链上重新量过。
- **重放：** 在 `f0807dc` 的一份新克隆上只按本计划的文字从头做了一遍。`node_modules` 用 `cp -cR` 拷过来，删掉了 `node_modules/.astro`。
  - 开始前的检查打印 `ready for plan 15c`；「依赖已有页面的原文」的 76 条检查命令都打印 `1`。
  - 照每个任务的「新建」、「原文 / 改成」、「末尾追加」和提交的命令做完六个任务：`85ab049`、`d8ffc1d`、`6008417`、`ba2e9a6`、`6b05570`、`a4a1516`。
  - 每个提交的树都和演练的一样，提交说明和计划里写的一样。
  - 每个任务以后的 typecheck、Vitest、两种 Python 上的 pytest、页数、题库各类题数和首页卡片，都和那个任务 Step 9 或 Step 11 的预期一样。
  - Task 6 以后完整的 E2E 是 `2002 passed`、`12 skipped`，9.0 分钟，和演练的一样。
  - Task 4 的第 21 条 E2E 变异改成链上的字以后，在重放的 Task 4 上跑，`2 failed`。
  - 重放以后只改了任务步骤以外的说明，「新建」、「原文 / 改成」和提交的命令一个字没动：备份放到 `15c-logs/task-N/`、Task 6 的标题写「第十页」、Design decision 3 和本节。
