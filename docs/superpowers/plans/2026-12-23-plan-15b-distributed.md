# Plan 15b：分布式训练（二）流水线并行、上下文并行、专家并行 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 第二阶段第 10 批 `distributed`（「分布式训练 / Infra」，D287）三份计划（15a、15b、15c，D288）的第二份。15b 写这个模块的 order 5–7：order 5 的流水线并行（GPipe 和 1F1B 的 bubble、1F1B 为什么省激活、交错调度、zero bubble 把反向拆成对输入的梯度 B 和对权重的梯度 W、DualPipe），order 6 的上下文并行（Ring Attention 按块合并的 online softmax、因果掩码下按 head-tail 切块的负载均衡、Ulysses 的 all-to-all 和它的头数上限），order 7 的专家并行（一层 MoE 的 dispatch / combine 两次 all-to-all 和反向的两次、每个 token 的字节数、DeepEP、训练时最忙的卡）。新题 16 道（前沿文件 `.superpowers/sdd/phase2-batch10-distributed-frontier.md` 的 A5–A7 和 D 节表格的第 5–7 行）。15a 的四页只加指向新页的句子、`related` 和「记号」里点名的冲突。

本计划登记 2 个新缩写（`PP`、`CP`），把 `EP` 一条的 `topic` 从 moe-inference 改到新页（`desc` 补上「前向时」和训练的反向再做两次），`SP` 一条的最后一句照 2309.14509 v2 的正文改写。做完以后 distributed 模块有 7 个知识点、39 道题，首页「分布式训练 / Infra」的卡片从「4 个知识点 · 23 题」变成「7 个知识点 · 39 题」，「手撕代码」从「115 个知识点 · 97 题」变成「118 个知识点 · 100 题」（三页新页都有「手撕」一节和手撕题）。约定见 `.superpowers/sdd/batch1-conventions.md`；本计划的决定追加在那里的「15b 决定」一节（规划时已经先写好了一版，执行时按实际情况更新）。本计划写成后放在 `docs/superpowers/plans/2026-12-23-plan-15b-distributed.md`。

| 知识点 | order | 图 | 手撕 | 题数 |
|---|---|---|---|---|
| `pipeline-parallel`（流水线并行：GPipe、1F1B、交错调度、zero bubble 与 DualPipe） | 5 | Explorable（`PipelineExplorer`，示意）：$p$ 级流水线、一步 $m$ 个 micro-batch，每级一条泳道，四种调度（GPipe、1F1B、交错 1F1B（$v = 2$）、`ZB-H1`）按本页的规则排顺序、按依赖精确模拟（前向 1、整个反向 2，`ZB-H1` 的 B、W 各 1），空着的时间画成灰的方块；滑块「调度」「流水线级数 p」（2、4、8）和「micro-batch 数 m」（8、16、32）；读数是每级的前向、反向、W 和空闲，一步用时和每级最多同时存几个 micro-batch 的激活 | 必做，纯 Python：`pipeline_schedules.py`（`gpipe`、`one_f_one_b`、`interleaved`、`simulate`、`bubble`、`peak_in_flight`；region 外是守卫、`run`、`closed_form`、计算题的 `micro_batches`、`p2p_bytes` 和图的孪生） | 6 |
| `context-parallel`（上下文并行：Ring Attention、Ulysses 与因果负载均衡） | 6 | Stepper（`RingAttnStepper`，示意）：4 张卡、序列切成 8 块，两张 8 × 8 的因果块网格并排（左按顺序切、右头尾配对），五步：两种切法一共要算的、ring 的 4 轮（每轮每卡手里的 K、V 来自哪张卡，算了哪些整块、对角块，拿到但跳过的块），下面每卡一根累计工作量的条 | 必做，NumPy：`context_parallel.py`（`contiguous_layout`、`head_tail_layout`、`block_attention`、`merge`、`block_kind`、`ring_attention`、`ulysses_all_to_all` 和它的逆；region 外是守卫、不切的 `attention`、`ulysses_attention`、块数和通信量、图的孪生） | 5 |
| `expert-parallel`（专家并行与 all-to-all：dispatch / combine、DeepEP 与训练时的负载） | 7 | Stepper（`EpA2aStepper`，示意）：4 张卡、8 个 expert、16 个 token、偏向 e2 的 top-2 路由（打分是假设的），七步：路由、permute、dispatch 的 4 × 4 份数矩阵、各 expert 和各卡算的份数（虚线是容量 4）、combine、unpermute 和门权重、反向的两次 all-to-all | 必做，NumPy（测试另用 CPU 上的 `torch`）：`expert_parallel.py`（`route_topk`、`capacity_keep`、`permute`、`all_to_all`、`ep_moe_forward`、`ep_moe_backward`；region 外是守卫、不切分的 `moe_forward_dense`、字节数和图的孪生） | 5 |

**Architecture:**
- **一共 6 个任务：Task 1、3、5 是三张图，Task 2、4、6 是三页新页。** pipeline-parallel 的图在 Task 1、页面在 Task 2；context-parallel 的图在 Task 3、页面在 Task 4；expert-parallel 的图在 Task 5、页面在 Task 6。图的任务写库、组件、单元测试、CSS 和 README 的图条目，页面任务写解法、pytest、页面、spec、缩写表、指针和 README 的 key 与解法条目。三页按 order 建，任何时候都没有指向还没建的页面的句子：指向一页的句子在那一页建好的任务里加（Task 2 加 activation-recompute、collectives-ddp 指向 pipeline-parallel 的句子，Task 4 加 tensor-parallel、flash-attention、rope 指向 context-parallel 的句子，Task 6 加 moe-basics、moe-load-balancing、moe-inference、collectives-ddp 指向 expert-parallel 的句子；新页之间的链接也一样：pipeline-parallel 在 Task 4、Task 6 各加一个 `related`，context-parallel 在 Task 6 加一个；每一句的原文和改成见各任务）。
- 图的数和几何放在 `src/lib/`（`pipeline-schedule.ts`、`cp-ring.ts`、`ep-a2a.ts`），是纯函数，用 Vitest 测。三张图都不读别的库（调度是这张图自己模拟的，块的网格和路由表是这张图自己的示意输入），所以没有 `vi.doMock` 的测试；`src/lib/moe-inference.ts` 不读也不改。组件用 `renderToStaticMarkup` 测：画图部分是命名导出的 `PipelinePlot`、`RingAttnFigure`、`EpA2aFigure`，Explorable 的滑块参数导出成 `PS_PARAMS`，两张分步图的步骤标题和说明导出成 `RING_STEPS`、`EA_STEPS`。
  - 三张图在 `solutions/distributed/` 里各有一个 Python 孪生（`pipeline_schedules.py`、`context_parallel.py`、`expert_parallel.py` 里的 `figure_readouts`，pipeline-parallel 还有 `figure_order`、`figure_simulate`，context-parallel 还有 `figure_state` 等，expert-parallel 还有 `FIG_LOGITS`、`figure_send_counts`），图里的读数逐个对上，守卫也对等（TypeScript 拒绝的坏值，Python 一样拒绝，报一样的话，数字照 TypeScript 的 `String(x)` 打印）。三个新解法各自独立，不互相导入，也不导入 15a 的解法，`_num`、`_js` 各抄一份；测试按 pytest 默认的 prepend 导入，`pytest.ini` 不用改。context-parallel、expert-parallel 的测试另外按文件路径读 15a 以前的两个解法来对照：`solutions/inference/flash_attention.py` 的 `merge_partials`（split-KV 的合并）和 `solutions/inference/moe_inference.py` 的 `a2a_bytes_per_token`（`importlib.util.spec_from_file_location`，私有的模块名，不改 `sys.path`），解法本身不导入它们。三个文件名在两个 Python 上都不和标准库或已装的模块重名（规划时用 `importlib.util.find_spec` 查过 `pipeline_schedules`、`context_parallel`、`expert_parallel`）。
- **图里的数都是确定的。** pipeline-parallel 的图是四种调度按本页的规则排出的顺序，按依赖精确模拟（时间是 1/2 的整数倍），和 2104.04473 v5、2401.10241 v1 的闭式逐个对上；context-parallel 的图是 4 张卡、8 块时因果网格上每一轮每张卡算的块，按块数计；expert-parallel 的图是 16 个 token 按一张固定的路由表走一层 MoE，按 (token, expert) 的份数计。单位时间、块的网格和路由表都是示意，在图下的说明和提示框里写「示意」，引到它的数的地方也写，不冒充测出来的结果。读数在每个滑块设定、每一步上都离进位的中点远（单元测试和 pytest 各查一次）。
- **页数：** 140 → 141（Task 2）→ 142（Task 4）→ 143（Task 6），Task 1、3、5 不加页。模块页、首页、`samples.spec.ts`、`smoke.spec.ts` 都按 `src/content` 自动算。首页卡片「分布式训练 / Infra」在 `71f69b1` 上由 `activation-recompute.spec.ts` 钉着（「4 个知识点 · 23 题」）：Task 2 把这一处删掉、在 pipeline-parallel 的 spec 钉「5 个知识点 · 29 题」，Task 4 把它移到 context-parallel 的 spec（「6 个知识点 · 34 题」），Task 6 移到 expert-parallel 的 spec（「7 个知识点 · 39 题」）。「手撕代码」的卡片没有 spec 钉数（`home.spec.ts` 按 `src/content` 算）。
- **已有页面只加指向、改 `related` 和「记号」。** 见各任务的「原文 / 改成」和末尾「依赖已有页面的原文」。`src/styles/viz.css` 有 3 处「末尾追加」（Task 1、3、5），不用原文定位；`src/data/glossary.ts` 加 2 条（Task 2 的 `PP`、Task 4 的 `CP`），改 2 条（Task 4 的 `SP` 的 `desc`，tensor-parallel 的 spec 钉的那一句跟着改，Task 6 的 `EP` 的 `topic`）。
- **`related` 在用到的那个任务里补齐。** 构建检查 `related` 必须双向、指向的知识点必须存在，所以每个任务把两边一起改：
  - Task 2 后 pipeline-parallel 是 `[activation-recompute]`，activation-recompute 的末尾加 pipeline-parallel（共 5 个）。
  - Task 4 后 context-parallel 是 `[tensor-parallel, flash-attention, pipeline-parallel]`，tensor-parallel 的末尾加 context-parallel（共 4 个），flash-attention 逐行列出的末尾加 `  - context-parallel`（共 5 个），pipeline-parallel 变成 `[activation-recompute, context-parallel]`。
  - Task 6 后 expert-parallel 是 `[moe-inference, moe-load-balancing, pipeline-parallel, context-parallel, collectives-ddp]`，moe-inference 的末尾加 expert-parallel（共 4 个），moe-load-balancing 的末尾加 expert-parallel（共 5 个），collectives-ddp 的末尾加 expert-parallel（共 4 个），pipeline-parallel 变成 `[activation-recompute, context-parallel, expert-parallel]`，context-parallel 变成 `[tensor-parallel, flash-attention, pipeline-parallel, expert-parallel]`。
  - moe-basics、rope 只在正文加链接，`related` 不动。`reviewed: true` 的页面（params-flops、attention-variants、glu-ffn、hyper-connections-attnres 等）不改，新页面单向链过去。

**Tech Stack:**
- Astro 7.5（static）+ MDX、React 19（`@astrojs/react`）
- Vitest 4（`react-dom/server` 的 `renderToStaticMarkup`）、Playwright
- Python 3.12+ / pytest 9、NumPy和 CPU 上的 PyTorch（只在测试里：读 `torch.distributed` 的源码和签名、核对合并式和反向）（都是已有的依赖）。规划时本机的 Python 是 3.14.6（numpy 2.4.6、pytest 9.0.3、torch 2.12.0），CI 版本的 venv `/private/tmp/p8d-t215` 是 numpy 2.5.5、pytest 9.2.0、torch 2.15.0，两边的结果一样（差别见 Design decision 11）。测试不建进程组、不开 socket、不依赖时钟和 libm 的最后一位：集合通信在 NumPy 的数组列表上模拟，调度用 `fractions.Fraction` 精确算，和浮点比较时写 `rtol=0` 和明确的绝对误差，理由和实测的误差写在注释里；没有用 SciPy。
- 不新增依赖

**相关文档：**
- Spec：`docs/superpowers/specs/2026-12-14-llm-interview-review-site-design.md`。主要看 §3 里 distributed 那一行、§5.2 头部字段、§5.3 手撕代码、§7.2 交互组件（Explorable、Stepper）、§7.4 联动、§9 准确性、§10 质量检查。
- 前沿检索：`.superpowers/sdd/phase2-batch10-distributed-frontier.md`。相关的条目：A5 pipeline-parallel、A6 context-parallel、A7 expert-parallel，以及它们引用的 B、C 条目（2026 年 6 月以后的只进追问）；D 节表格的第 5–7 行和表格之后的说明（15b 的指针和 `related`、题目 id 的前缀、解法的文件名、写作口径、要核对的 [记忆]）；E 节。`.superpowers/sdd/progress.md` 的 D287、D288 和 15a 的 D292–D300。
- 第 1 批约定和 5a–15a 的决定：`.superpowers/sdd/batch1-conventions.md`，尤其是「15a 决定」「15a 审核后确认的事实（15b 起照用）」（本计划的 Design decision 8 逐条落实了；执行前再读一遍，控制方以后又加了的照它改）。
- 上一份计划：`docs/superpowers/plans/2026-12-22-plan-15a-distributed.md`，格式、检查顺序和 Explorable 的写法都和本计划一样。Stepper 的先例是 zero-fsdp 的 `FsdpStepper`、flash-attention 的 `FlashAttentionStepper`、moe-load-balancing 的 `LoadBalanceStepper`。
- 内容范例：15a 的 `activation-recompute.mdx`（Explorable 加必做的解法）和 `collectives-ddp.mdx`；`src/lib/act-memory.ts` 和它的单元测试（D297 的指针槽）。
- 规划时的核对笔记：`.superpowers/sdd/15b-logs/facts/facts-pipe.md`、`facts-cp.md`、`facts-ep.md`（每一份末尾有对前沿文件的更正和没能确认的条目）。

**前置条件和分支：** `main` 在 `71f69b1`（15a 在 `ce2fb67` 写完，D298、D299 的 `b8c68f1` 和 D300 的 `71f69b1` 修了审核的意见）。本计划在 `71f69b1` 的副本上演练，写完以后又在 `71f69b1` 的一份新克隆上只按本计划的文字重放了一遍（见 Self-review 的「重放」一条）。控制方从 `main` 建 `plan-15b-distributed`。开始前按末尾的检查命令逐条复核。开始前的数（在 `71f69b1` 上实测）：typecheck 退出码 0，Vitest 151 个文件、1518 个测试，pytest 1483（两个 Python 一样），140 页，E2E 1902 passed、12 skipped；题目 657 道（概念 212、对比 121、计算 112、开放 120、手撕 92），首页「分布式训练 / Infra」是「4 个知识点 · 23 题」，「手撕代码」是「115 个知识点 · 97 题」，「架构」是「11 个知识点 · 56 题」，「位置编码」是「7 个知识点 · 40 题」，「推理优化」是「14 个知识点 · 74 题」。

```bash
git switch plan-15b-distributed
test -f docs/superpowers/plans/2026-12-22-plan-15a-distributed.md && test -f src/content/topics/distributed/activation-recompute.mdx && test -f src/content/topics/distributed/collectives-ddp.mdx && test -f src/content/topics/distributed/tensor-parallel.mdx && test -f src/content/topics/distributed/zero-fsdp.mdx && test -f src/content/topics/inference/flash-attention.mdx && test -f src/content/topics/inference/moe-inference.mdx && test -f src/content/topics/architectures/moe-basics.mdx && test -f src/content/topics/architectures/moe-load-balancing.mdx && test -f src/content/topics/position-encoding/rope.mdx && test -f solutions/inference/flash_attention.py && test -f solutions/inference/moe_inference.py && test ! -e src/content/topics/distributed/pipeline-parallel.mdx && test ! -e src/content/topics/distributed/context-parallel.mdx && test ! -e src/content/topics/distributed/expert-parallel.mdx && test ! -e solutions/distributed/pipeline_schedules.py && test ! -e solutions/distributed/context_parallel.py && test ! -e solutions/distributed/expert_parallel.py && test ! -e src/lib/pipeline-schedule.ts && test ! -e src/lib/cp-ring.ts && test ! -e src/lib/ep-a2a.ts && test "$(command grep -rc 'psx__\|crx__\|eax__' src tests | command grep -v ':0$' | wc -l | tr -d ' ')" = 0 && test "$(command grep -rc 'id: pipe-\|id: cp-\|id: ep-' src | command grep -v ':0$' | wc -l | tr -d ' ')" = 0 && test "$(command grep -c "term: 'PP'\|term: 'CP'" src/data/glossary.ts)" = 0 && test "$(command grep -l '^reviewed: true' src/content/topics/distributed/*.mdx src/content/topics/inference/flash-attention.mdx src/content/topics/inference/moe-inference.mdx src/content/topics/architectures/moe-basics.mdx src/content/topics/architectures/moe-load-balancing.mdx src/content/topics/position-encoding/rope.mdx | wc -l | tr -d ' ')" = 0 && echo 'ready for plan 15b'
```

Expected：打印 `ready for plan 15b`（倒数第四项确认 CSS 前缀 `psx__`、`crx__`、`eax__` 还没有人用过，倒数第三项确认题目 id 的前缀 `pipe-`、`cp-`、`ep-` 还没有人用过，倒数第二项确认两个新缩写还没登记，最后一项确认本计划改到的已有页面都还是 `reviewed: false`）。没有打印就停下，找控制方确认分支。然后按末尾「依赖已有页面的原文」一节的检查命令逐条确认；有对不上的，按那一节的说明处理。

## Design decisions

1. **对比题：三页各一道（E12），题干都以「对照本页「图示」一节，」开头，答案里各有一条「**在图上看。**」，按它点名的设定或步核对过，读到的每个数由 E2E 按条钉住（KaTeX 里的也钉）。** `pipe-compare` 在 $p = 8$、$m = 32$ 时比四种调度的一步用时、每级空闲和每级最多存几个，再把 $m$ 拖回 8；`cp-compare` 比 Megatron 的序列并行、Ulysses 和 Ring Attention 各切什么、用什么通信、每卡发多少，「在图上看」一条读分步图的五步（每卡的整块和对角块、每轮 K、V 的来源、空等的卡、14 块和 8 块的时间）；`ep-compare` 读分步图的七步（份数矩阵、过网络的份数和字节、最忙的 GPU 1、容量因子 1 时丢的 6 份、t0 的门权重、反向的两次）。三道都是对着图的对比题（12a–15a 的先例，D253、D269、D282、D292），**要用户在批次审核时确认**；`cp-compare` 主要是三种做法的文字对比，只有「在图上看」一条对着图，最需要用户看一眼，不同意的改成概念题（id、题数不变）。
2. **任务顺序、order、前缀和标题。** `PipelineExplorer`（Task 1）→ pipeline-parallel（2）→ `RingAttnStepper`（3）→ context-parallel（4）→ `EpA2aStepper`（5）→ expert-parallel（6），理由见 Architecture。order 照前沿文件 D 表：5、6、7。题目 id 前缀 `pipe-`、`cp-`、`ep-`（规划时在 `src` 里查过没人用）。CSS 前缀 `psx__`、`crx__`、`eax__`（规划时在 `src`、`tests` 里查过没人用）。库文件 `src/lib/pipeline-schedule.ts`（导出以 `ps`、`PS_`、`psx`、`PSX`、类型 `Ps` 开头）、`src/lib/cp-ring.ts`（`cr`、`CR_`、`crx`、`CRX`、`Cr`）、`src/lib/ep-a2a.ts`（`ea`、`EA_`、`eax`、`EAX`、`Ea`；没用 `EP_`，`src/lib/rl-exposure.ts` 已经用了）。解法 `pipeline_schedules.py`、`context_parallel.py`、`expert_parallel.py`。标题：「流水线并行：GPipe、1F1B、交错调度、zero bubble 与 DualPipe」「上下文并行：Ring Attention、Ulysses 与因果负载均衡」「专家并行与 all-to-all：dispatch / combine、DeepEP 与训练时的负载」。
3. **记号（前沿文件 E10、D288）：** 三页和 15a 的四页共用 Megatron 的 $s$（序列长度）、$b$（micro-batch）、$h$（隐藏维度）、$a$（头数）、$L$（层数）、$t$（张量并行的度），流水线的 $p$（级数）；别的并行度一起出现时数据并行的路数写 $N_{\text{DP}}$。
   - pipeline-parallel：$p$、$r$（级的序号，从 0 起）、$m$（一步的 micro-batch 数）、$v$（交错时每张卡的 chunk 数）、$c$（chunk 的序号）、$B = N_{\text{DP}}\,b\,m$（全局 batch），2401.10241 v1 的 $T_F$、$T_B$（对输入的梯度）、$T_W$（对权重的梯度）、$M_B$、$M_W$、$i$；论文的 $t_f$、$t_b$、$t_{pb}$、$t_{id}$、$d$（2104.04473），$K$、$M$（1811.06965），2412.19437 表 2 的 $PP$、$F$、$B$、$W$、$F\&B$，`torch` 的动作名 `F`、`B`（整个反向）、`I`、`W` 在「记号」里对照。
   - context-parallel：$N$（上下文并行一组里的卡数）、$r$、$j$（ring 的第几轮），$s$、$h$、$a$、$a_{kv}$、$h_{kv} = h\,a_{kv}/a$、$t$，$Q$、$K$、$V$（attention 的三个投影），图里的 $q$、$k$（query 块和 key 块的编号），$c$（一块的 token 数），合并的 $o$、$\mathrm{lse}$（和 flash-attention 一样），$F$、$\beta$；数学里不用 $m$（流水线的 micro-batch 数），合并按 lse 写。
   - expert-parallel：$G$（专家并行的卡数）、$E$（routed expert 数）、$k$（每个 token 选几个）、$e$，expert $e$ 在 GPU $\lfloor e/(E/G)\rfloor$，$h$、$s$、$b$，每张卡 $sb$ 个 token（不用 $B$、$n$），$C$（容量，和 moe-basics 的定义一样）、$\text{cf}$（容量因子）。
   - 和已有页面的冲突，每页的「记号」点名，**两边都写**（「15a 审核后确认的事实」第 17 条）：一页的「记号」点名别页把同一个字母用作别的意思时，那一页的「记号」也点名这一页。本计划改到的「记号」：activation-recompute（Task 2 的 $v$、$m$、$B$，Task 4 的 $N$、$k$，Task 6 的 $k$）、collectives-ddp（Task 2 的 $p$、$r$、$s$、$m$、$T_F$、$T_B$、$T_W$、$M_B$、$M_W$，Task 4 的 $N$、$r$、$s$、$j$、$k$，Task 6 的 $E$、$k$）、tensor-parallel（Task 2 的 $m$、$B$、$p$，Task 4 的 $V$、$j$）、zero-fsdp（Task 2 的 $s$、$N_{\text{DP}}$，Task 4 的 $N$、$s$、$j$、$k$，Task 6 的 $k$）、flash-attention（Task 4 的 $N$、$s$）、pipeline-parallel（Task 4 的 $c$、$r$、$N$）、context-parallel（Task 4 写进新页的 pipeline-parallel 的 $c$、$r$，Task 6 的 $k$）、expert-parallel（新页里写 context-parallel 的 $k$）。`reviewed: true` 的页（params-flops、attention-variants、glu-ffn）只在新页这边写。每一处改动都锚在别的 15b 任务不改的那半句上，或者写成前面任务改完以后的样子；钉着这些「记号」的 spec（zero-fsdp、expert-parallel 的公式清单）在同一个任务里改。各页完整的记号见「15b 决定」。
4. **缩写表（E6、D288）：** 登记 `PP`（Pipeline Parallelism，流水线并行，`topic: 'pipeline-parallel'`，Task 2，接在 `SP` 后面）、`CP`（Context Parallelism，上下文并行，`topic: 'context-parallel'`，Task 4，接在 `PP` 后面）；`EP` 的 `topic` 从 moe-inference 改成 expert-parallel，`desc` 补上「前向时」和训练的反向再两次（Task 6）；`SP` 的 `desc` 最后一句改成照 2309.14509 v2 的正文说（§1、图 2 把自己叫作 DeepSpeed sequence parallelism，摘要只把自己放在序列并行的工作里；Task 4，tensor-parallel 的 spec 钉的那一句跟着改）。`MXFP8` 留给 15c。规划时在 `tests/` 里查过：只有 tensor-parallel 的 spec 钉 `SP` 的 `desc`，moe-inference 的 spec 查 `EP` 的详解页（Task 6 改）。散文里没登记的全大写名字放反引号（`ZB-H1`、`ZB-H2`、`ZB-V`、`ZB1P`、`USP`、`NVSHMEM`、`IBGDA`、`EDP`、`Megatron-LM`、`MI300X`、NCCL EP 的节号 `§IV-B` 这类罗马数字），论文标题里的不算。规划时 `15b-logs/scripts/abbrmdx.py` 查三页和改到的页都是 `[]`；`figabbr.py` 查三张图的源文件，pipeline-schedule.ts 是 `['ZB']`（图里的调度名 `ZB-H1` 只出现在滑块的值和图例里，2401.10241 的名字，不是缩写；页面里都放反引号），另外两张是 `[]`。
5. **示意和精确。** 见 Architecture。pipeline-parallel 的提示框和图下的说明写明单位时间是示意（前向 1、整个反向 2，`ZB-H1` 的 B、W 各 1，交错时一个 chunk 的前向 1/2、反向 1）、不计级间传输、每级的顺序是本页的规则（1F1B 的热身个数论文没写，照 `torch` 2.12.0 和 2.15.0 的 `Schedule1F1B`；`ZB-H1` 的 W 什么时候做是本页的规则，和 2401.10241 v1 表 2 的空闲、峰值对得上）；context-parallel 的写明 4 张卡、8 块是示意，一块对角块算半块是本页的记账；expert-parallel 的写明 16 个 token 的 router 打分是假设的（偏向 e2），一个 token 选同一张卡上的两个 expert 算两份（上界），每份按 DeepSeek-V3 的 7168、BF16 算 14 KiB，容量线只是对照、图里不丢 token。DualPipe 不进图：2412.19437 v2 的表 2 核对过（bubble、参数两份、激活 $PP + 1$），但论文没有给出排程的规则（图 5 只是 8 级、20 个 micro-batch 的一个例子），页面在开放题里引表 2、用文字讲排法。
6. **2026 年 6 月以后的论文（D36、E11 的严格读法）：** 只在「**追问」开头的段落里，第一次出现写「2026 年的 xxxx（N 位作者，只看了摘要）」（DOI 的写「2026 年 `<期刊>` 的一篇（doi …，N 位作者，只看了摘要）」），同一段里后面的写「同年的 xxxx（…）」，转述摘要的每一句都带「摘要说」；图注、图里的字、步骤说明、速览里不出现（E2E 查 `#overview`、`.prose`、图）。pipeline-parallel 有 1 篇：2606.30634；context-parallel 有 5 篇：2612.04363、2606.08476、2609.33133、2607.01817 和只有 DOI 的 `10.1007/s44443-026-00910-4`；expert-parallel 有 6 篇：2606.04101（v1、v2 撤回了，引 v3 的摘要）、2608.28511、2609.35481、2610.00671、2610.05744、2610.09372。作者数都写在页面上，规划时按摘要页核对（`15b-logs/facts/` 的三份笔记）。
7. **写作口径（前沿文件 E 节、brief 和 11a–15a 的教训）：**
   - 每一句结论都写明设定：模型和大小、卡数、互联、比的是谁、版本 vN（例如 2401.10241 v1 的 23%、31% 是摘要的「最多」，表里没有 31% 这一格，页面照摘要引）。
   - 论文的结果写在它真正出现的实验上，论文的记号和本页不同的照本页的写，「记号」里注明论文的写法（三种 B：2401.10241 的对输入的梯度、2412.19437 表 2 的整个反向、`torch` 的 `B` 是整个反向、`I` 是对输入的梯度）。
   - 业界的做法写「公开配置写的是」并点名配置，或写「`torch` 的源码里是」并带版本；[记忆] 的不写成事实（DeepEP 的低延迟 kernel「纯 RDMA」没核对到，不写）。
   - 代码的行为带版本：`torch` 2.12.0 和 2.15.0 的 `Schedule1F1B`（$m < p$ 时报错）、`ScheduleInterleaved1F1B`（只要求 $m$ 是 $\max(1, \lfloor m/p\rfloor)$ 的倍数，比论文松，页面不把论文的条件说成 `torch` 的）、`ScheduleZBVZeroBubble`、`ScheduleDualPipeV`（每张卡正好两个 stage、$m \ge 2p$），`context_parallel`（默认先 all-gather，`"alltoall"` 还是沿环传，默认按头尾配对重排），带自动求导的 `all_to_all_single`（反向把两组 split sizes 对调）。
   - 「本页算的」「本页推的」「本页的规则」「本页的读法」标出不是论文原话的数和推理，每个「本页算的」数都有测试。
   - 「成正比」和别的规模关系在每一处都带上条件（summary、keyPoints、答案、「推导」、指针句）。
   - 引用本页的题写「见本页「面试追问」一节里讲…的那道题」，别的页的题写「那一页「面试追问」一节里讲…的那道题」，别的页写「「〈标题〉」那一页」，读者看到的文字里不写题目 id。
8. **15a 审核后确认的事实，本计划这样落实：**
   - **钉住哪个是哪个，读数行的次序也钉；`aria-label` 和 `data-*` 在每个设定、每一步上都钉。** 单元测试在 36 个滑块设定上（pipeline-parallel）、5 步上（context-parallel）、7 步上（expert-parallel）钉图的 `aria-label`、`data-kind`、`data-p`、`data-m`、`data-v`、`data-step`、`data-mat` 和每一行读数；E2E 在两头和点名的设定上再查。
   - **接指针的范围就是看得见的那一块（D297），透明形状加 `stroke-width: 0`（D298）。** pipeline-parallel 的方块和图例色块自己接指针（`pointer-events: fill`，不垫透明形状，交错、$p = 8$、$m = 32$ 时有一千多个方块），最窄 1.5 宽的方块在图例里有 10 × 8 的色块；context-parallel 每一格、每一段条下面是和它一样大的透明形状（对角块是三角形）；expert-parallel 每一格上面是和它一样大的透明矩形，都不窄于 8、任何一步都不重叠。E2E 在 1280 和 390、两种主题下先用 `elementFromPoint` 确认最上面的是要指的那个，再逐种指。
   - **每个参数都变一次，每个常数都在非默认值上测一次，守卫两边都钉，每个守卫分支都走到，两个孪生都钉。** 守卫拒绝的一侧钉报错的整句，接受的一侧钉每个边界上的值能过；inf、NaN 在 `int()` 之前就拒绝，拒绝 `bool` 时也拒绝 `np.True_`；Python 和 TS 的同一个守卫报同样的话（`_js` 按 ECMAScript 的 `Number::toString` 打印，测试按字面的字符串核对 `NaN`、`Infinity`、`-Infinity`、`1e+21`、`1e-7`、`true`、`false`）；格式化函数接受的范围两边一样，两头都钉。删掉任何一个守卫分支，两个 Python 上都至少失败 1 个。页面说不改输入的函数，测试查原地修改。
   - **页面自己说的数都钉。** 散文、推导、答案、图注、提示框、「测试」一段和 README 里写的每个数都有 pytest 断言或 E2E 钉住；对比题答案里的每一组数按条钉；同一个数在页面出现两次时，E2E 两处都查；「测试」一段和 README 说的不比测试查的多。
   - **等价的两种写法比完所有步，不只比第一步**（Ring Attention 每张卡、每一轮的输出和 lse 都和不切的比，专家并行的前向和反向都和不切分的层比）；**测试数据让每一项都起作用**（不用 one-hot 的 softmax 把合并藏起来，路由的打分让 top-2 的两个门权重都不是 0 或 1，Ring Attention 的分数放大到 lse 有几百时也比）。
   - **注释说查了的，后面就有断言；在每个设定上核对「一直」「都」「最快」这种句子**（图下的说明和图注里每一句关于图的话，在所有设定、所有步上用 lib 核对过）。
   - **画的次序让该看见的看得见；标签、图注、读数在 1280 和 390 下都放得下**（三个 spec 查字没有出框、没有互相压住）。
   - **滑块的值那一栏放得下最长的值**（「交错 1F1B（v = 2）」约 136px，调度这一个滑块的值栏是 10.5em；E2E 在两端查每个滑块的值都只占一行、不出栏）。
   - **读数里数和单位之间用 `\u00a0`，页面正文不用。** 单元测试和 pytest 按 `\u00a0` 比对；E2E 的 `toContainText` 会把不断行空格折成普通空格，要钉它就用 `textContent`。
   - **答案、图注和提示框里引的图上的数，E2E 都钉，KaTeX 里的也钉**（`annotation[encoding="application/x-tex"]` 按 TeX 源码查）；KaTeX 的 `\text` 里不写 µ，构建日志里没有 `unrecognized`、`strict mode`。
   - 命中路径写 `.viz-svg .xx__hit, .viz-svg [data-hl-on] .xx__hit`，E2E 在两种主题下查点亮时透明形状的 `stroke` 是 `none`、`stroke-width` 是 `0px`、填充透明；点亮的描边是 `--link-hl`，点亮的颜色和不点亮时的颜色在两种主题下都不一样（D188；三张图的填色和线色都不用 `--link-hl` 和 `--warn`）。
   - **点亮时的 CSS 在 E2E 里真的用指针点亮、两种主题都查**；手机上再点一次同一组会熄掉，相邻两次指的 key 都不一样；手机上指不到 8px 以下的方块时，E2E 直接派发 `pointerdown` 和 `click`（Chromium 的点击校正会把点移到旁边的方块上）。
   - **容差的理由写实测的误差；版本每一份都带**（图注、测试的名字、代码的注释、README 里写 `torch` 2.12.0、2.15.0 和论文的 vN）；一处加了条件，所有副本都加。
   - **单位换算写明**（KiB 是 1024 字节；FP8 的每份 7168 字节另加 224 字节的缩放因子；块数按整块 1、对角块 1/2）。
   - **说清是谁的实现，说法和代码的范围一样宽。** 「手撕」一段照实写解法 import 的东西；页面显示的代码用到没显示的辅助函数或常量时，「手撕」那一段写一句它是什么、在哪个文件里。
   - **README 的图条目照抄图注的限定**（「示意」、单位时间、路由表是假设的）。
   - `@step` 的说明里不写全角冒号；⚠️、💡 的注释紧贴在它解释的那一行上面，守卫放在 `@step` 那一行下面。
   - `title`、`summary` 里的名字不加反引号；删掉一段时写明它前面的空行删不删。
   - 锚在前面任务写的行上的「原文」，写的是那个任务改完以后的样子（12b 的 D204-1 / C26）；执行时前面的任务被审核改过，先按改过的复核。计划里的预期失败数和对图形状的描述在最后一次重放上重新量过。
9. **每页加了什么（和已有页面的分工，前沿文件 A5–A7 的「分工」、E3、E4）：** activation-recompute 讲第一级存多少层的激活（2205.05198 v1 §4.2.3），pipeline-parallel 指过去、只把式子换成本页的字母；collectives-ddp 讲 all-reduce 和 all-to-all 的原语，expert-parallel 只讲 dispatch / combine 和字节数；tensor-parallel 讲 Megatron 的序列并行，context-parallel 只讲 attention 按序列切的三种做法；flash-attention 讲分块和 split-KV 的合并，context-parallel 用同一个合并式、不重推；moe-basics 讲容量和 top-k，moe-load-balancing 讲辅助损失和 expert 级的均衡，moe-inference 讲推理时的大规模专家并行，expert-parallel 只讲训练时的通信和最忙的卡；rope 讲位置编码的外推，长上下文的训练配方留给 long-context（还没建，不链）。hardware、parallelism-planning、fp8-training、fault-tolerance 还没建，不链（15c 加指回来的句子）。
10. **`related` 和指针（前沿文件 D 节、E4、E5、D288）：** 见 Architecture 和「15b 决定」的指针一条。改到的已有页面都是 `reviewed: false`；`reviewed: true` 的页面不改。每一句指针照目标页的标题写成「「〈标题〉」那一页」，用目标页自己的说法；引的标题里有冒号的那一句不再有别的全角冒号（`colons.py` 查；moe-basics 的「通信」一项已经有一个全角冒号，指针另起一句）。钉着被改的句子的 spec 在同一个任务里改（activation-recompute、tensor-parallel、flash-attention、moe-inference、collectives-ddp、zero-fsdp 的 spec，pipeline-parallel 和 context-parallel 的 spec 在后面的任务里跟着改 `related` 和首页卡片）。pd-disaggregation 的可选指针没有加（那一项已经有一个全角冒号，目标是 15a 的 tensor-parallel）。
11. **`torch` 2.12.0 和 2.15.0。** 规划时在两个版本上读了源码、用 `inspect` 和 CPU 上的小例子试过，不建进程组：
    - `torch.distributed.pipelining`：类名、`get_schedule_class` 认的 9 个名字（不分大小写）、各调度的检查和报错（`Schedule1F1B` 在 $m < p$ 时 `ValueError`，`ScheduleInterleaved1F1B` 要求 $m$ 是 $\max(1, \lfloor m/p\rfloor)$ 的倍数，`ScheduleZBVZeroBubble` 要正好两个 stage，`ScheduleDualPipeV` 还要 $m \ge 2p$）、热身的式子和算出来的计算顺序（F、B、I、W）两个版本一样。不同的是 2.15.0 多了 `WAIT_SEND_F`、`WAIT_SEND_B`、`WAIT_REDUCE_GRAD` 三种动作（单 stage 的调度最后多一个 `WAIT_REDUCE_GRAD`），多 stage 的构造函数多了几个 FSDP、P2P 的参数，`step` 多了 `loss_kwargs` 等参数。测试只比计算的顺序：`Schedule1F1B` 用只记账的假 stage 跑 `_step_microbatches`（只记前向、反向），多 stage 的调度直接调排计算顺序的私有方法 `_calculate_single_rank_operations`（里面没有通信和等待的动作），用 `inspect` 读的只是两个版本都有的报错和文档字符串，不比签名的全貌。
    - `torch.distributed.tensor.experimental` 的 `context_parallel`：`set_rotate_method` 认的 `"allgather"`（默认）、`"alltoall"`（用 `all_to_all_single` 往下一张卡传，还是沿环），`_cp_options.enable_load_balance` 默认 `True`，`_HeadTailLoadBalancer(16, 4, "cpu")._generate_indices()` 都是 `[[0, 1, 14, 15, 2, 3, 12, 13, 4, 5, 10, 11, 6, 7, 8, 9]]`。不同的是 2.15.0 的 `context_parallel` 在进上下文时把 `enable_load_balance` 设成 `load_balancer is not None`、出来时恢复，长度不能被 2 × 卡数整除时默认不给 balancer（2.12.0 照样给、到切的时候才报错），按文档拼接的 `_PerDocumentHeadTailLoadBalancer` 的排法变了。页面只说两个版本一样的那几条；测试只读两个版本都有的源码片段，只调 `_HeadTailLoadBalancer` 的整除长度。
    - `all_to_all_single`、`all_to_all` 的签名（名字和默认值；2.15.0 多了类型注解）、`torch.distributed.nn.functional` 里 `_AlltoAllSingle` 的反向把两组 split sizes 对调，两个版本一样；`all_to_all` 没有 split 的参数。测试用 `inspect.signature` 读参数名、用 `inspect.getsource` 读反向那两行，不比类型注解。

### 联动 key

| 页面 | key | 图里 | 代码里 |
|---|---|---|---|
| pipeline-parallel | `fwd`、`bwd`、`wgrad`、`idle` | 这一类的全部方块、$m = 8$ 时方块里的数、图例里它的色块和一行读数（`wgrad` 只在 `ZB-H1` 时有）；最后一行读数没有 key | `simulate` 给 F、B、W 定依赖的三行（`fwd`、`bwd`、`wgrad`），`bubble` 算每级空闲的那一行（`idle`） |
| context-parallel | `full`、`diag`、`skip`、`ring` | 两张网格里那一种块、条里的那一段、它们接指针的透明形状和一行读数（`full`、`diag`、`skip`），手里的 K、V 来自哪张卡那一行读数（`ring`） | `ring_attention` 里算整块、算对角块和跳过整块的三行，把 K、V 传给下一张卡的那一行（`ring`） |
| expert-parallel | `route`、`permute`、`dispatch`、`expert`、`combine`、`unpermute`、`bwd` | 每一步的那一组格子（各自接指针的透明矩形）和一行读数 | `route_topk` 取 top-$k$ 的一行、`permute` 按目的卡排序的一行、前向的两次 all-to-all、`capacity_keep` 排队的一行和算 expert 的一行、放回原位和按门权重加起来的两行、反向的两次 all-to-all |

每页的 key 不重复；页与页之间可以重复（联动只在一页之内）。

### 核对过的数字

规划时按 2026-12-23 能取到的版本读了原文的相关小节（核对笔记在 `.superpowers/sdd/15b-logs/facts/`），页面里的数都写了出处（节、式、表、图、版本）。图里的数、「推导」里代入的数和计算题的数由本计划的代码算出，测试逐个核对；「15b 决定」列出最需要再核对的事实。

### 维度表和公式的余量

规划时在 Task 6 以后的树上用 `.superpowers/sdd/15b-logs/scripts/meas15b.sh` 量过（亮色和暗色一样）；Task 2、4、6 的 Step 12 各有那一步的预期，下面是三页都写完以后的数：

- **表：** 本计划没有新的维度表。改到的页面里有两张表，本计划都不改：tensor-parallel 的（1280 下 `cw` 760px、`nat` 709px，余量 51px）和 zero-fsdp 的（`cw` 760px、`nat` 643px，余量 117px）；390 下都在自己的框里横向滚动。
- **显示公式：** 1280 下都没有被截断的，最小余量 pipeline-parallel 475px、context-parallel 461px、expert-parallel 594px；改到的页面和以前一样（activation-recompute 422px、collectives-ddp 431px、tensor-parallel 452px、zero-fsdp 217px、flash-attention 419px、rope 445px、moe-basics 488px、moe-load-balancing 500px、moe-inference 546px）。390 下展开全部答案，三页都不滚动，最小余量 pipeline-parallel 65px（1F1B 和 `ZB-H1` 的 bubble 那一组）、context-parallel 51px（按顺序切和头尾配对那一组）、expert-parallel 184px；zero-fsdp 原有的 `\underbrace` 一行滚动 195px，本计划不动。
- **行内公式：** 390 下展开全部答案，十二页都是 `overflowing=0`；最宽的 pipeline-parallel 345px（框 350px）、context-parallel 308px（框 350px）、expert-parallel 278px（框 280px，计算题的 $4\times112896 = 451584$，余量只有 2px）。
- **代码：** 三个解法的 AnnotatedCode 1280 下都是 `cw` = `sw` = 758px（不滚动），最长的一行是 expert-parallel 的 `ys[es == e] = ffn(...)`（735px）；答案里的代码块 1280 下都不滚动。390 下三页的代码块多出 325、380、372px，AnnotatedCode 多出 280、316、343px，都在自己的框里滚动（D62）。改到的已有页面里原来 1280 下就滚动的 AnnotatedCode（zero-fsdp 114px、moe-basics 165px、moe-load-balancing 13px）本计划不动。
- **滑块（只有 pipeline-parallel 有）：** 十种宽度下三个滑块的名字都是一行（`h23`），轨道最窄 153px（1024 下的「micro-batch 数 m」），390 下三个都是 320px，480 下都是 410px，600 下都是 256px，601 下 341、370、340px，700 下 440、469、439px，800、900、1280、1600 下 166、195、165px。
- **图：** 三张图 1280 下画板 704px、390 下 294px，字都在画板里（`PipelineExplorer` 默认 80 个字、`ZB-H1` 113 个、`ZB-H1` 的 $p = 8$、$m = 32$ 20 个；`RingAttnStepper` 每步 62 个；`EpA2aStepper` 七步依次 53、70、105、126、126、143、143 个）。`PipelineExplorer` 最窄的方块（交错、$p = 8$、$m = 32$ 的一个 chunk 的前向，1.5 个画板单位）1280 下 2.64px、390 下 1.10px，所以图例给每一类留了 10 × 8 的色块；`RingAttnStepper` 一格 1280 下 26.4px、390 下 11px，最窄的透明形状 14.1px、5.9px。

## Global Constraints

- **端口：** 绝不使用、也不探测 4321 端口（本机另有一个无关的服务）。
  - E2E 只用这一种方式运行：`env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`。只跑某个文件时在后面加路径，例如 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/pipeline-parallel.spec.ts`。4399 是控制方分配给实施者的端口（规划时演练用的是 4397，审核用 4393–4396，控制方用 4398）；控制方指定别的端口时，全文的 4399 一起换。量宽度时起的预览也用 4399，见下面的「测量工具」。
  - E2E 测的是 `dist/`，改了代码或内容要先 `npm run build`。
  - Playwright 的 `webServer` 会复用已经在这个端口上的服务：跑 E2E 前先停掉自己开的 preview，否则测到的是旧的 `dist`。端口上已经有别人的服务时换一个空端口，不要动别人的进程。
  - 跑完用 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 确认没有输出。停服务只停自己开的，按自己记下的、或 `lsof` 查到的自己那个进程的 PID 停（`astro preview` 会自己转到后台，PID 在它打印的那一行里）。别的代理可能同时在 4393–4398 上跑服务，那些进程一律不碰。跑完也查一下有没有自己留下的无头 Chromium。
  - 只监听本机：预览用 `npx astro preview --port 4399 --host 127.0.0.1`，不绑定 `0.0.0.0`。
- **shell：** 命令都写 `command grep`、`command find`。macOS 的 `sed -i` 要写成 `sed -i ''`。不带引号的 heredoc 里不要写反引号。zsh 里变量后面紧跟冒号时写成 `"${rev}:path"`，zsh 也不会按空格拆开 `$G` 这样的变量（要拆时写成数组 `"${G[@]}"`，或写成脚本用 bash 跑）。不要用 `git stash`。
- **每个任务的检查顺序：** `npm run typecheck` → `npx vitest run` → `npm run test:py`（和 CI 版本的 Python，见下） → `npm run build` → E2E 全量 → 题数和措辞的 `command grep`、图的源文件里的缩写、`papers` 的核对、`@step` 里的全角冒号、全角冒号的检查。每一步的预期输出写在任务里。只加单元测试的任务也跑 E2E 全量：它的数字应该不变。本地 E2E 全量大约 8 到 10 分钟（`71f69b1` 上 7.8 分钟，本计划加三个 spec）。机器负载很高时，偶尔有和本计划无关的测试在 `page.goto`、点击或水合上超时；单独重跑那个 spec 能过的，不算失败。CI 的构建任务限时 60 分钟，CI 上的 E2E 大约是本地的两倍：新 spec 只写必要的测试，图的重测试写 `test.slow()`。
- **日期：** 新页面的 `updated` 写实施当天的日期（控制方给出，或者 `date +%F`，本地时间）。下面文件里写的 `updated: 2026-12-23` 只是占位，建页面时就换成实施当天。构建拒绝晚于本地当天的日期（D183、D191），不要用 `TZ` 之类的办法绕过。只加句子、改 `related` 或「记号」的已有页面（activation-recompute、collectives-ddp、tensor-parallel、zero-fsdp、flash-attention、rope、moe-basics、moe-load-balancing、moe-inference）的 `updated`、`reviewed` 都不动；本计划没有原地升级的页面。
- **依赖：** 不新增任何 npm 或 Python 依赖。
- **日志和备份：** 写进 `.superpowers/sdd/15b-logs/`（`.superpowers/` 已经 gitignore；开始前 `mkdir -p .superpowers/sdd/15b-logs/bak`），不要只放在 `/tmp`。这个目录里已经有规划时演练的日志和快照（`rec/`、`tmpl/`、`bak/`、`bundles/`、`facts/`、`scripts/`、`proto/`、`stage-*/`、`dl-*/`、`*.out`、`*.log`），不用管；备份文件的名字是文件名加 `.bak`。
- **测量工具就地运行：** `.superpowers/sdd/tools/measure.mjs`、`pre-scroll.mjs` 和 `.superpowers/sdd/15b-logs/scripts/` 里的 `slack390.mjs`、`slack390all.mjs`、`svgfit.mjs`、`sliderw.mjs`、`acwide.mjs`、`inlinew.mjs`、`valw.mjs`、`tbl390.mjs` 在仓库根目录直接 `node …` 运行，不要拷进仓库根目录。`measure.mjs` 加 `SHOTS=0` 不存截图。量的时候开一个 preview：`npx astro preview --port 4399 --host 127.0.0.1`，每条命令都写 `ORIGIN=http://127.0.0.1:4399/`（`15b-logs/scripts` 里的几个脚本不写时默认是规划时演练用的 4397，`measure.mjs` 默认 4398，所以一定要写）。量完按 PID 停掉；4399 被别人占着时换一个空端口。
- **Python：** 用 `npm run test:py`，有 `.venv/` 就用里面的 Python。不要往全局 Python 里 `pip install`。只跑一个文件时在后面加路径：`npm run test:py -- solutions/distributed/test_pipeline_schedules.py`。`pytest.ini` 的 `addopts` 已经有 `-q`，命令里不要再加 `-q`，变异检查时用 `-q -o addopts=` 换掉它。`pytest.ini` 不用改（见 Architecture）。
  - CI 版本的 venv：`/private/tmp/p8d-t215`，它是指向 `.superpowers/sdd/ci-venv` 的符号链接；不在时用 `ln -sfn "$PWD/.superpowers/sdd/ci-venv" /private/tmp/p8d-t215` 重建，不要改这个 venv。每个任务的完整检查也用它跑一遍 `python -m pytest`（它的 `torch` 是 CI 的 2.15.0、numpy 2.5.5）；没有就跳过，在报告里说。
  - **没有进程组、没有网络。** 集合通信都在 NumPy 的数组上模拟（每张卡一个数组，「卡」就是列表里的下标），流水线的调度用 `fractions.Fraction` 精确模拟。不调 `torch.distributed.init_process_group`，不用 gloo、NCCL，不开 socket。`torch` 只用 CPU 上的张量和 autograd（context-parallel 的测试用 `torch` 的 `sigmoid`、`logsigmoid` 核对 `_SDPAMerger` 的合并式，expert-parallel 的测试用 autograd 核对反向）。页面点名的 `torch.distributed` 的 API（`torch.distributed.pipelining` 的 `Schedule1F1B`、`ScheduleInterleaved1F1B`、`ScheduleInterleavedZeroBubble`、`ScheduleZBVZeroBubble`、`ScheduleDualPipeV`、`get_schedule_class`，`torch.distributed.tensor.experimental` 的 `context_parallel`、`set_rotate_method` 和私有的 `_HeadTailLoadBalancer`，`all_to_all_single`、`all_to_all` 和 `torch.distributed.nn.functional` 带自动求导的 all-to-all）在两个版本的源码里读过，每一处都写「`torch` 2.12.0 和 2.15.0」；测试只用 `inspect` 读签名、源码和模块里的常数，或者调不需要进程组的私有方法（pipeline-parallel 用只记账的假 stage 跑 `Schedule1F1B._step_microbatches`、调多 stage 调度排计算顺序的私有方法，context-parallel 调 `_HeadTailLoadBalancer(16, 4, "cpu")._generate_indices()`），不建进程组（三个测试都查 `torch.distributed.is_initialized()` 是假）。
  - 做「确认测试抓得住典型的错误」那几步时，先执行 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`，并在命令前加 `PYTHONDONTWRITEBYTECODE=1`。
  - 这几步改的文件都还没提交：恢复要靠备份，**不要用 git 的检出或还原命令恢复文件**，那会把同一任务里其他还没提交的修改也一起冲掉。改之前 `cp <文件> .superpowers/sdd/15b-logs/bak/<文件名>.bak`，看完 `cp` 回来，再用 `cmp` 确认和备份一样。
  - 变异检查和完整检查不要同时跑（AnnotatedCode 在构建时读解法文件），两个变异检查也不要同时跑（它们共用备份）。提交前再清一次 `__pycache__`。
  - 一个变异跑了 5 分钟还没结束就按 PID 停掉，算「抓得住」以外的问题记下来，不要让它一直跑（本计划的库和解法里的循环都有固定的步数）。
- **import 路径：** `src/lib/**` 和 `src/components/viz/**` 用相对路径（Vitest 没有 `@/` 别名）；MDX 和 `.astro` 用 `@/`；解法和测试按模块名 import（`from pipeline_schedules import …`）。
- **内容规则：**
  - 界面和正文用中文，技术术语保留英文。只用公开资料，网站对整个互联网公开。使用包容性用语。
  - 新页面的头部：`reviewed: false`，`updated` 写实施当天（见上面的「日期」）。不用 YAML 锚点和 `<<:` 合并键。`reviewed: true` 的页面一页都不改（规划时查过：params-flops、attention-variants、glu-ffn、hyper-connections-attnres、attention-basics、gated-attention、norm-placement、qk-norm、residual-stream、rmsnorm-dyt、weight-tying 是 `reviewed: true`；本计划改的已有页面 activation-recompute、collectives-ddp、tensor-parallel、zero-fsdp、flash-attention、rope、moe-basics、moe-load-balancing、moe-inference 都是 `reviewed: false`）。新页面可以单向链到 `reviewed: true` 的页面，不改它们。
  - 还没建的页面不链、不写「见……那一页」：hardware、long-context、fp8-training、parallelism-planning、fault-tolerance（15c 和以后的计划加指回来的句子）；本计划的三页在建好以前也一样（Task 2 以前没有 pipeline-parallel，Task 4 以前没有 context-parallel，Task 6 以前没有 expert-parallel）。链路带宽只写数量级和论文、公开配置里写的数。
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
  - 本计划没有新的维度表（Compare）；改到的页面里 tensor-parallel 和 zero-fsdp 各有一张，本计划不改，1280 下余量照旧（实测 tensor-parallel `cw` 760px、`nat` 709px，余量 51px，zero-fsdp 余量 117px），390 下表在自己的框里横向滚动、页面不滚动。
  - MDX 里组件属性不能出现 `>`。正文里 `$…$` 以外不要写 `{`、`}`。`Callout` 的 `type` 只有 `warn`、`ask`、`ok`。
  - 删掉一段时，计划写明它前面的空行删不删（「原文」里带上要删的空行，或写明不带）。
- **代码：**
  - 手撕代码用 `# @step:n 说明`（单独一行，说明里不写全角冒号）、`# @hl:key`、`# @region:main` / `# @endregion` 标记；⚠️ 和 💡 的注释各占一行，放在它解释的那一行代码正上方，守卫放在注释上面。
  - 一个页面里的 `data-hl` key 不重复（见「联动 key」）。
  - 解法只用标准库（`math`、`numbers`、`fractions`，守卫判断数和打印数时用）和 NumPy（context-parallel、expert-parallel），pipeline-parallel 的解法只用标准库；三个解法都不 import `torch`。测试另用 `torch` 核对（见上面的「没有进程组」），context-parallel、expert-parallel 的测试按文件路径读 `solutions/inference/flash_attention.py` 的 `merge_partials`、`solutions/inference/moe_inference.py` 的 `a2a_bytes_per_token` 来对照（`importlib.util.spec_from_file_location`，私有的模块名，不改 `sys.path`）。`exp`、`log` 的结果在不同的 libm 上最后几位可能不同，测试里和它们比较时写 `rtol=0` 和明确的 `atol`，理由和实测的误差写在注释里；逐个相等只用在整数、整数值的浮点数、`Fraction`、2 的幂和按同一个式子算出来的两边。不依赖时钟。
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
    - 流水线的调度（纯 Python 的模拟）：GPipe 的 bubble 占一步的 $(p-1)/(m+p-1)$ 和占理想时间的 $(p-1)/m$ 写反；1F1B 第 $r$ 级的热身个数差一（或每一级一样多）；1F1B 每级最多同时存的 micro-batch 数（$\min(m, p-r)$，$r$ 从 0 数）和 GPipe 的 $m$ 对调；交错调度的 bubble $(p-1)/(vm)$ 丢了 $v$、不查 $m$ 是不是 $p$ 的倍数；反向排在它的前向前面，或第 $r+1$ 级的前向排在第 $r$ 级的前面；zero bubble 的 W 排在它的 B 前面，或 B、W 不拆；一步用时或每级空闲漏了最后一级的收尾；两级的泳道对调。
    - 上下文并行（NumPy）：因果 mask 放到对角线的另一侧、对角块当成整块、算了对角线以上的块；合并时不按 $e^{\mathrm{lse}_i - \mathrm{lse}}$ 重新缩放，或只用一边的 lse；ring 的发送方向反了或少一轮；头尾配对给第 $r$ 张卡的第 $r$、$2N-1-r$ 块差一；按顺序切和头尾配对的负载对调；Ulysses 的 all-to-all 把收 head、散序列弄反，或不查 head 数能不能被卡数整除；任何一张卡的输出和不切的因果 attention 不一样；原地改输入。
    - 专家并行（NumPy）：expert 放错卡（本页的放法是 expert $e$ 在 GPU $\lfloor e/(E/G)\rfloor$）；all-to-all 的份数矩阵转置了；combine 的门权重没乘、乘了两次或没按本页的规则归一化；token 的原来顺序没恢复（逆排列错）；按容量丢 token 时记到别的 expert 上或留错了 token；top-$k$ 一样大时取的 expert 和不切分的层不同；输出和不切分的 MoE 层不一样；原地改输入。
    - 图：每一条泳道、每一块、每一格、每一步的对调，图例对、读数的 key、读数行、步骤说明的对调和滑块名字的改动；某一个设定或某一步上 `aria-label` 或 `data-*` 没跟着变；点亮的描边和填色一样；点亮的接指针形状没有 `[data-hl-on]` 的一半；接指针的范围比元素大，或透明的接指针形状没有 `stroke-width: 0`；少一个 `\u00a0`。
  - 每张图和表都要在 1280×800 和 390×844 下、亮色和暗色主题下各看一遍（各任务「人工看一遍」那一步）。
- **修改已有文件：** 每处修改都写成「原文 / 改成」两个代码块。原文在文件里恰好出现一次，可能只是一行里的一段；代码块末尾的换行只是排版，不算在原文里。用编辑工具做精确替换，不要凭印象重写整段。「末尾追加（前面空一行）」是在文件末尾先加一个空行，再加代码块的内容和一个换行。本计划开始以前就有的原文对不上时，按「依赖已有页面的原文」一节处理。
- **网址：** 线上地址是 `/llm-knowledge/<module>/<id>/`，本地 preview 的 base 是 `/`。E2E 里写相对路径（`distributed/collectives-ddp/`）。
- **分支与提交：** 在 `plan-15b-distributed` 分支上工作（控制方从 `main` 建），每个任务一个提交，提交信息逐字使用任务里给的。`git add` 只加任务里列出的文件（不要 `git add -A`）。git 的用户名和 noreply 邮箱已经配好，不要改 git config。不要 push、不要合并，由控制方合并和部署。
- **评审快照：** 评审要拷一份树时，`node_modules` 用 `cp -cR` 克隆，不要软链，并删掉 `node_modules/.astro`；同时跑的两个评审用不同端口。

---

## File Structure

| 文件 | 职责 | 任务 |
|---|---|---|
| `src/lib/pipeline-schedule.ts`、`src/components/viz/PipelineExplorer.tsx`、`tests/unit/pipeline-schedule.test.tsx`（新） | 四种调度每一级的动作顺序、按依赖的精确模拟（1/2 的整数倍）、读数和几何，pipeline-parallel 的 Explorable | 1 |
| `src/styles/viz.css`（末尾追加） | `psx__`、`crx__`、`eax__` 各一节 | 1、3、5 |
| `solutions/distributed/pipeline_schedules.py` + `test_pipeline_schedules.py`（新） | 排 GPipe、1F1B（`ZB-H1`）、交错 1F1B 的顺序，按依赖模拟，一步用时、每级空闲和每级最多存几个，闭式、计算题和图的孪生（纯 Python，必做；测试对 `torch` 2.12.0、2.15.0 的 `torch.distributed.pipelining` 的顺序和报错，不建进程组） | 2 |
| `src/content/topics/distributed/pipeline-parallel.mdx`、`tests/e2e/pipeline-parallel.spec.ts`（新） | 知识点内容和 E2E；模块的第五页 | 2（Task 4、6 改 `related`、「记号」和 spec 的 `related`、首页卡片） |
| `src/data/glossary.ts` | 新登记 `PP`（Task 2）、`CP`（Task 4）；`SP` 的 `desc` 最后一句（Task 4）；`EP` 的 `desc` 和 `topic`（Task 6） | 2、4、6 |
| activation-recompute 的 MDX 和 spec | Task 2：指向 pipeline-parallel 的一句、「记号」、`related`，spec 不再钉首页卡片；Task 4、6：「记号」各加半句 | 2、4、6 |
| collectives-ddp 的 MDX 和 spec | Task 2：「把模型切开」一条指向 pipeline-parallel、「记号」；Task 4：「记号」；Task 6：指向 expert-parallel 的一句、「记号」、`related` 和 spec 的 `related` | 2、4、6 |
| tensor-parallel 的 MDX 和 spec | Task 2：「记号」；Task 4：指向 context-parallel 的一句、「记号」、`related`，spec 的 `SP` 和 `related` | 2、4 |
| zero-fsdp 的 MDX 和 spec | 「记号」各加半句，spec 的公式清单跟着改（`related` 不动） | 2、4、6 |
| `src/lib/cp-ring.ts`、`src/components/viz/RingAttnStepper.tsx`、`tests/unit/cp-ring.test.tsx`（新） | 4 张卡、8 块的因果块网格，两种切法每一轮每卡算的块、K、V 的来源、累计的工作量、读数和几何，context-parallel 的 Stepper | 3 |
| `solutions/distributed/context_parallel.py` + `test_context_parallel.py`（新） | 两种切法、按块算 attention 和 lse、按 lse 合并、因果的 Ring Attention、Ulysses 的两次 all-to-all、块数和通信量、图的孪生（NumPy，必做；测试对不切的因果 attention、`flash_attention.py` 的 `merge_partials`、`torch` 2.12.0、2.15.0 的 `context_parallel` 的默认值和 `_HeadTailLoadBalancer`，不建进程组） | 4 |
| `src/content/topics/distributed/context-parallel.mdx`、`tests/e2e/context-parallel.spec.ts`（新） | 知识点内容和 E2E；模块的第六页 | 4（Task 6 改 `related`、「记号」和 spec 的 `related`、首页卡片） |
| flash-attention 的 MDX 和 spec，rope 的 MDX（Task 4） | 指向 context-parallel 的一句（flash-attention 的 split-KV 合并、rope 的长上下文那道题），flash-attention 的「记号」和 `related` | 4 |
| `src/lib/ep-a2a.ts`、`src/components/viz/EpA2aStepper.tsx`、`tests/unit/ep-a2a.test.tsx`（新） | 4 张卡、8 个 expert、16 个 token 的一层 MoE 走七步：路由、份数矩阵、各 expert 和各卡的份数、容量、门权重、反向，读数和几何，expert-parallel 的 Stepper | 5 |
| `solutions/distributed/expert_parallel.py` + `test_expert_parallel.py`（新） | 路由、按容量排队、permute、all-to-all、各卡的 expert、combine、unpermute 和反向，不切分的同一层，字节数，图的孪生（NumPy，必做；测试对不切分的层、CPU 上 `torch` 的 autograd、`moe_inference.py` 的 `a2a_bytes_per_token`、`torch` 2.12.0、2.15.0 的 all-to-all 的签名和反向，不建进程组） | 6 |
| `src/content/topics/distributed/expert-parallel.mdx`、`tests/e2e/expert-parallel.spec.ts`（新） | 知识点内容和 E2E；模块的第七页 | 6 |
| moe-basics、moe-load-balancing、moe-inference 的 MDX，moe-inference 的 spec（Task 6） | 指向 expert-parallel 的一句，moe-load-balancing、moe-inference 的 `related` | 6 |
| `README.md` | 图组件清单（Task 1、3、5，Task 6 补一句孪生）、联动 key（Task 2、4、6）、手撕代码清单（Task 2、4、6） | 1–6 |

## Tasks

### Task 1: pipeline-parallel 的 Explorable（`PipelineExplorer`）

**推荐模型：** standard（三个新文件照抄；CSS 末尾追加；README 一处按原文替换）

**Files:**
- Create: `src/lib/pipeline-schedule.ts`、`src/components/viz/PipelineExplorer.tsx`、`tests/unit/pipeline-schedule.test.tsx`
- Modify: `src/styles/viz.css`（末尾、15a 的 `amx__` 一节后面追加 `psx__` 一节）、`README.md`（图组件清单，`AbsPosExplorer` 那一条的前面）

**Interfaces:**
- Consumes：`Explorable`（只收滑块，三个滑块都按档的序号，取值用 `format` 显示成调度的名字或那一档的数）、`Board`、全站的联动高亮（`data-hl` 和点亮时的 `[data-hl-on]`，和 15a 的 `ActMemExplorer` 一样的用法）。不读别的 lib：图里的数都是模拟出来的，没有要和别的页面共用的数。
- Produces：
  - `src/lib/pipeline-schedule.ts`：设定 `PsKind`（`'gpipe' | '1f1b' | 'inter' | 'zbh1'`）、`PS_KINDS`（这个顺序）、`PS_NAMES`（`GPipe`、`1F1B`、`交错 1F1B（v = 2）`、`ZB-H1`）、`PS_PS`（`[2, 4, 8]`）、`PS_MS`（`[8, 16, 32]`）、`PS_V`（2）、`PS_INIT`（`{ k: 0, p: 1, m: 0 }`：GPipe、$p = 4$、$m = 8$）、`PsOp`（`'F' | 'B' | 'W'`）、`PsKey`（`'fwd' | 'bwd' | 'wgrad' | 'idle'`）、`PS_KEY`（`{ F: 'fwd', B: 'bwd', W: 'wgrad' }`）、`PsAct`（`{ op, mb, chunk }`）、`PsRun`（再加 `start`、`end`）；`psDur(kind, op)`（GPipe、1F1B 前向 1、反向 2；交错时一个 chunk 的前向 1/2、反向 1；ZB-H1 的 F、B、W 各 1）、`psOrder(kind, p, m)`（每一级一个动作列表）、`psSimulate(kind, p, m, order?)`（每个动作的起止时刻；`order` 不传时用 `psOrder` 的）、`psSpan(runs)`、`psBusy(lane)`、`psPeak(kind, runs)`（每级最多同时存几个 micro-batch 的激活，交错时一个 chunk 算 1/2 个）、`psNum(x)`（只收 1/2 的非负整数倍，照 `String` 打印）、`psFrac(num, den)`（约分后的分数，分母是 1 时只写分子）、`psPct(r)`（三位有效数字的百分数，只收 $[10^{-8}, 1]$）、`PsReadouts` 和 `psReadouts(ki, pi, mi)`（17 个字符串：`kind`、`p`、`m`，前向、反向、W 各三个 `nf`/`df`/`fwd`、`nb`/`db`/`bwd`、`nw`/`dw`/`wgrad`（次数、每次多久、共多久），`span`、`idle`、`share`、`rel`、`peak`（每级一个数，用「、」连起来））、几何 `PSX`（`W` 400、`H` 208、`TITLE_Y` 14、`LANE_X` 36、`X0` 40、`TW` 352、`Y0` 22、`PLOT_H` 128、`GAP` 2、`AXIS_Y` 156、`TICK_Y` 167、`NAME_Y` 180、`LEGEND_Y` 200、`CHIP_W` 10、`CHIP_H` 8、`DIGIT_W` 5、`MB_PAD` 2）、`psxScale(p, m)`（$3m + 3(p - 1)$）、`psxX(t, scale)`、`psxLane(p, r)`、`PsBlock`、`psxBlocks(runs, scale)`、`psxIdle(runs, scale)`、`psxLabels(blocks, m)`、`psxTicks(scale)`。越界都抛错，错误信息是英文（`the schedule is gpipe, 1f1b, inter or zbh1, got …`、`the number of stages p must be a positive integer, got …`、`the interleaved schedule needs m to be a multiple of p, got m = …, p = …`、`zbh1 here needs m >= p, got …`、`the schedule deadlocks: no stage can start its next action`、`a time is a non-negative multiple of 1/2, got …` 这一类），Task 2 的 Python 孪生照抄。
  - `src/components/viz/PipelineExplorer.tsx`：命名导出 `PipelinePlot({ ki, pi, mi })`、`PS_PARAMS`（三个滑块：key `k`、`p`、`m`，名字「调度」「流水线级数 p」「micro-batch 数 m」），默认导出 `PipelineExplorer`（页面里用 `client:visible`），Explorable 的 `label` 是「流水线的四种调度：拖动调度、级数 p 和 micro-batch 数 m，看每一级什么时候空着、最多同时存几个 micro-batch 的激活」。
  - 联动 key：`fwd`、`bwd`、`wgrad`、`idle`，各是那一类的全部方块、$m = 8$ 时方块里的数、图例里它的色块和一行读数（`wgrad` 只在 ZB-H1 时有）；最后一行读数（一步用时和每级最多存几个）和图例的名字没有 key。Task 2 的解法给四个 key 各挂一行代码。
  - 类名（Task 2 的 E2E 用）：`psx`（`data-kind` 是 `PS_KINDS` 里的名字，`data-p`、`data-m` 是那一档的数）、`psx__title`、`psx__lane`、`psx__set`（`--fwd`、`--bwd`、`--wgrad`、`--idle`）、`psx__act`（同上四个，交错时第二个 chunk 再加 `psx__act--c1`）、`psx__mb`、`psx__chip`、`psx__axis`、`psx__tick`、`psx__key`、`psx__name`、`psx__pair`（`--fwd` 等四个）、`psx__read`、`psx__row-read`、`psx__note`，读数的 `b[data-v]`（`fwd`、`bwd`、`wgrad`、`idle`、`share`、`rel`、`span`、`peak`）。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/pipeline-schedule.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import PipelineExplorer, { PipelinePlot, PS_PARAMS } from '../../src/components/viz/PipelineExplorer';
import {
  PS_INIT,
  PS_KEY,
  PS_KINDS,
  PS_MS,
  PS_NAMES,
  PS_PS,
  PS_V,
  PSX,
  psBusy,
  psDur,
  psFrac,
  psNum,
  psOrder,
  psPct,
  psPeak,
  psReadouts,
  psSimulate,
  psSpan,
  psxBlocks,
  psxIdle,
  psxLabels,
  psxLane,
  psxScale,
  psxTicks,
  psxX,
  type PsAct,
  type PsBlock,
  type PsKind,
  type PsRun,
} from '../../src/lib/pipeline-schedule';

const render = (ki: number, pi: number, mi: number) => renderToStaticMarkup(<PipelinePlot ki={ki} pi={pi} mi={mi} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
/** 一级的顺序写成「F0 F1 B0 …」，交错时带上 chunk：「F0.1」是 micro-batch 0 的第二个 chunk */
const seq = (kind: PsKind, lane: readonly PsAct[]) => lane.map((a) => `${a.op}${a.mb}${kind === 'inter' ? `.${a.chunk}` : ''}`).join(' ');
const of = (lane: readonly PsRun[], op: string, mb: number, chunk = 0) => lane.find((a) => a.op === op && a.mb === mb && a.chunk === chunk) as PsRun;
/** 有效的设定：交错要 m 是 p 的倍数，ZB-H1 要 m ≥ p */
const valid = (kind: PsKind, p: number, m: number) => (kind === 'inter' ? m % p === 0 : kind === 'zbh1' ? m >= p : true);
/** 每种调度每级空闲的闭式：GPipe、1F1B 3(p − 1)（2104.04473 v5 §2.2.1 的 (p − 1)(t_f + t_b)），交错 3(p − 1)/v（§2.2.2），ZB-H1 (p − 1)(T_F + T_B − T_W) = p − 1（2401.10241 v1 表 2） */
const IDLE: Record<PsKind, (p: number) => number> = { gpipe: (p) => 3 * (p - 1), '1f1b': (p) => 3 * (p - 1), inter: (p) => (3 * (p - 1)) / PS_V, zbh1: (p) => p - 1 };
// 每个设定一行：调度 p m 后面是 nf/df/fwd/nb/db/bwd/nw/dw/wgrad/span/idle/share/rel/peak（peak 里的「、」写成「,」）
const TABLE = `gpipe 2 8 8/1/8/8/2/16/0/0/0/27/3/11.1%/1/8/8,8
gpipe 2 16 16/1/16/16/2/32/0/0/0/51/3/5.88%/1/16/16,16
gpipe 2 32 32/1/32/32/2/64/0/0/0/99/3/3.03%/1/32/32,32
gpipe 4 8 8/1/8/8/2/16/0/0/0/33/9/27.3%/3/8/8,8,8,8
gpipe 4 16 16/1/16/16/2/32/0/0/0/57/9/15.8%/3/16/16,16,16,16
gpipe 4 32 32/1/32/32/2/64/0/0/0/105/9/8.57%/3/32/32,32,32,32
gpipe 8 8 8/1/8/8/2/16/0/0/0/45/21/46.7%/7/8/8,8,8,8,8,8,8,8
gpipe 8 16 16/1/16/16/2/32/0/0/0/69/21/30.4%/7/16/16,16,16,16,16,16,16,16
gpipe 8 32 32/1/32/32/2/64/0/0/0/117/21/17.9%/7/32/32,32,32,32,32,32,32,32
1f1b 2 8 8/1/8/8/2/16/0/0/0/27/3/11.1%/1/8/2,1
1f1b 2 16 16/1/16/16/2/32/0/0/0/51/3/5.88%/1/16/2,1
1f1b 2 32 32/1/32/32/2/64/0/0/0/99/3/3.03%/1/32/2,1
1f1b 4 8 8/1/8/8/2/16/0/0/0/33/9/27.3%/3/8/4,3,2,1
1f1b 4 16 16/1/16/16/2/32/0/0/0/57/9/15.8%/3/16/4,3,2,1
1f1b 4 32 32/1/32/32/2/64/0/0/0/105/9/8.57%/3/32/4,3,2,1
1f1b 8 8 8/1/8/8/2/16/0/0/0/45/21/46.7%/7/8/8,7,6,5,4,3,2,1
1f1b 8 16 16/1/16/16/2/32/0/0/0/69/21/30.4%/7/16/8,7,6,5,4,3,2,1
1f1b 8 32 32/1/32/32/2/64/0/0/0/117/21/17.9%/7/32/8,7,6,5,4,3,2,1
inter 2 8 16/1/2/8/16/1/16/0/0/0/25.5/1.5/5.88%/1/16/2.5,1.5
inter 2 16 32/1/2/16/32/1/32/0/0/0/49.5/1.5/3.03%/1/32/2.5,1.5
inter 2 32 64/1/2/32/64/1/64/0/0/0/97.5/1.5/1.54%/1/64/2.5,1.5
inter 4 8 16/1/2/8/16/1/16/0/0/0/28.5/4.5/15.8%/3/16/5.5,4.5,3.5,2.5
inter 4 16 32/1/2/16/32/1/32/0/0/0/52.5/4.5/8.57%/3/32/5.5,4.5,3.5,2.5
inter 4 32 64/1/2/32/64/1/64/0/0/0/100.5/4.5/4.48%/3/64/5.5,4.5,3.5,2.5
inter 8 8 16/1/2/8/16/1/16/0/0/0/34.5/10.5/30.4%/7/16/8,8,8,8,7.5,6.5,5.5,4.5
inter 8 16 32/1/2/16/32/1/32/0/0/0/58.5/10.5/17.9%/7/32/11.5,10.5,9.5,8.5,7.5,6.5,5.5,4.5
inter 8 32 64/1/2/32/64/1/64/0/0/0/106.5/10.5/9.86%/7/64/11.5,10.5,9.5,8.5,7.5,6.5,5.5,4.5
zbh1 2 8 8/1/8/8/1/8/8/1/8/25/1/4.00%/1/24/2,2
zbh1 2 16 16/1/16/16/1/16/16/1/16/49/1/2.04%/1/48/2,2
zbh1 2 32 32/1/32/32/1/32/32/1/32/97/1/1.03%/1/96/2,2
zbh1 4 8 8/1/8/8/1/8/8/1/8/27/3/11.1%/1/8/4,4,4,4
zbh1 4 16 16/1/16/16/1/16/16/1/16/51/3/5.88%/1/16/4,4,4,4
zbh1 4 32 32/1/32/32/1/32/32/1/32/99/3/3.03%/1/32/4,4,4,4
zbh1 8 8 8/1/8/8/1/8/8/1/8/31/7/22.6%/7/24/8,8,8,8,8,8,8,8
zbh1 8 16 16/1/16/16/1/16/16/1/16/55/7/12.7%/7/48/8,8,8,8,8,8,8,8
zbh1 8 32 32/1/32/32/1/32/32/1/32/103/7/6.80%/7/96/8,8,8,8,8,8,8,8`.split('\n');
const SETTINGS = PS_KINDS.flatMap((_, ki) => PS_PS.flatMap((_p, pi) => PS_MS.map((_m, mi) => [ki, pi, mi] as const)));
const line = (ki: number, pi: number, mi: number) => {
  const r = psReadouts(ki, pi, mi);
  return `${PS_KINDS[ki]} ${r.p} ${r.m} ${[r.nf, r.df, r.fwd, r.nb, r.db, r.bwd, r.nw, r.dw, r.wgrad, r.span, r.idle, r.share, r.rel, r.peak].join('/').replaceAll('、', ',')}`;
};

describe('the four schedules (GPipe, 1F1B, interleaved 1F1B with v = 2, ZB-H1)', () => {
  it('the settings and the sliders’ start: GPipe, p = 4, m = 8', () => {
    expect(PS_KINDS).toEqual(['gpipe', '1f1b', 'inter', 'zbh1']);
    expect(PS_NAMES).toEqual({ gpipe: 'GPipe', '1f1b': '1F1B', inter: '交错 1F1B（v = 2）', zbh1: 'ZB-H1' });
    expect([PS_PS, PS_MS, PS_V]).toEqual([[2, 4, 8], [8, 16, 32], 2]);
    expect(PS_INIT).toEqual({ k: 0, p: 1, m: 0 });
    expect(PS_KEY).toEqual({ F: 'fwd', B: 'bwd', W: 'wgrad' });
    // 每个设定 m 都不小于 p，也是 p 的倍数：交错和 ZB-H1 的条件都满足
    for (const p of PS_PS) for (const m of PS_MS) expect([m >= p, m % p]).toEqual([true, 0]);
  });

  it('the unit times: T_F = 1 and a full backward 2, a chunk half of that, ZB-H1’s F, B and W 1 each', () => {
    expect(['F', 'B'].map((op) => psDur('gpipe', op as 'F'))).toEqual([1, 2]);
    expect(['F', 'B'].map((op) => psDur('1f1b', op as 'F'))).toEqual([1, 2]);
    expect(['F', 'B'].map((op) => psDur('inter', op as 'F'))).toEqual([0.5, 1]);
    expect(['F', 'B', 'W'].map((op) => psDur('zbh1', op as 'F'))).toEqual([1, 1, 1]);
    for (const k of ['gpipe', '1f1b', 'inter'] as const) expect(() => psDur(k, 'W')).toThrow(`only zbh1 splits off W, got W in ${k}`);
    expect(() => psDur('zbh1', 'X' as 'F')).toThrow('an action is F, B or W, got X');
    expect(() => psDur('gpipe', 'X' as 'F')).toThrow('an action is F, B or W, got X');
    expect(() => psDur('zb' as PsKind, 'F')).toThrow('the schedule is gpipe, 1f1b, inter or zbh1, got zb');
  });

  it('the orders, written out for small pipelines', () => {
    const o = (kind: PsKind, p: number, m: number) => psOrder(kind, p, m).map((lane) => seq(kind, lane));
    expect(o('gpipe', 2, 3)).toEqual(['F0 F1 F2 B0 B1 B2', 'F0 F1 F2 B0 B1 B2']);
    // 1F1B：第 r 级先做 p − r 个前向，然后反向、前向交替
    expect(o('1f1b', 4, 8)).toEqual([
      'F0 F1 F2 F3 B0 F4 B1 F5 B2 F6 B3 F7 B4 B5 B6 B7',
      'F0 F1 F2 B0 F3 B1 F4 B2 F5 B3 F6 B4 F7 B5 B6 B7',
      'F0 F1 B0 F2 B1 F3 B2 F4 B3 F5 B4 F6 B5 F7 B6 B7',
      'F0 B0 F1 B1 F2 B2 F3 B3 F4 B4 F5 B5 F6 B6 F7 B7',
    ]);
    // m 比 p 小时只做 m 个前向（`torch` 的 Schedule1F1B 这时会报错，本页的规则照样排）
    expect(o('1f1b', 4, 2)).toEqual(['F0 F1 B0 B1', 'F0 F1 B0 B1', 'F0 F1 B0 B1', 'F0 B0 F1 B1']);
    // ZB-H1：第 r 级攒着的 W 多于 r 个时做最早的那个
    expect(o('zbh1', 4, 8)).toEqual([
      'F0 F1 F2 F3 B0 W0 F4 B1 W1 F5 B2 W2 F6 B3 W3 F7 B4 W4 B5 W5 B6 W6 B7 W7',
      'F0 F1 F2 B0 F3 B1 W0 F4 B2 W1 F5 B3 W2 F6 B4 W3 F7 B5 W4 B6 W5 B7 W6 W7',
      'F0 F1 B0 F2 B1 F3 B2 W0 F4 B3 W1 F5 B4 W2 F6 B5 W3 F7 B6 W4 B7 W5 W6 W7',
      'F0 B0 F1 B1 F2 B2 F3 B3 W0 F4 B4 W1 F5 B5 W2 F6 B6 W3 F7 B7 W4 W5 W6 W7',
    ]);
    // 交错（v = 2）：先做 2(p − r − 1) + (v − 1)p 个前向，前向每 p 个 micro-batch 换一个 chunk，反向的 chunk 倒过来
    expect(o('inter', 2, 4)).toEqual([
      'F0.0 F1.0 F0.1 F1.1 F2.0 B0.1 F3.0 B1.1 F2.1 B0.0 F3.1 B1.0 B2.1 B3.1 B2.0 B3.0',
      'F0.0 F1.0 F0.1 B0.1 F1.1 B1.1 F2.0 B0.0 F3.0 B1.0 F2.1 B2.1 F3.1 B3.1 B2.0 B3.0',
    ]);
  });

  // 单独跑不到 1.5 秒；整套 Vitest 和别的任务一起跑时会慢好几倍，给 30 秒
  it('every order holds each action once; 1F1B, ZB-H1 and the interleaved one warm up as their rules say', { timeout: 30_000 }, () => {
    for (let p = 1; p <= 8; p++)
      for (let m = 1; m <= 40; m++)
        for (const kind of PS_KINDS) {
          if (!valid(kind, p, m)) continue;
          const order = psOrder(kind, p, m);
          expect(order.length).toBe(p);
          const vv = kind === 'inter' ? PS_V : 1;
          const ops = kind === 'zbh1' ? ['F', 'B', 'W'] : ['F', 'B'];
          const want = ops.flatMap((op) => Array.from({ length: m * vv }, (_, i) => `${op}${i % m}.${Math.floor(i / m)}`)).sort();
          order.forEach((lane, r) => {
            const tag = `${kind} ${p} ${m} ${r}`;
            expect(lane.map((a) => `${a.op}${a.mb}.${a.chunk}`).sort(), tag).toEqual(want);
            const firstB = lane.findIndex((a) => a.op === 'B');
            const warm = lane.slice(0, firstB).filter((a) => a.op === 'F').length;
            if (kind === 'gpipe') expect(warm, tag).toBe(m);
            if (kind === '1f1b' || kind === 'zbh1') expect(warm, tag).toBe(Math.min(m, p - r));
            // 交错：热身的 2(p − r − 1) + (v − 1)p 个，再加稳态的第一个前向
            if (kind === 'inter') expect(warm, tag).toBe(Math.min(vv * m, 2 * (p - r - 1) + (vv - 1) * p + 1));
            // 同一个 micro-batch、同一个 chunk 先 F 后 B，ZB-H1 的 W 在它的 B 后面
            for (const a of lane.filter((x) => x.op === 'B')) {
              const at = (op: string) => lane.findIndex((x) => x.op === op && x.mb === a.mb && x.chunk === a.chunk);
              expect(at('F') < at('B'), tag).toBe(true);
              if (kind === 'zbh1') expect(at('B') < at('W'), tag).toBe(true);
            }
            if (kind === 'zbh1') {
              // 去掉 W 就是 1F1B 的顺序；任何时候攒着的 W 不多于 r 个（做完 B 的那一刻可以多一个，马上做掉）
              expect(seq(kind, lane.filter((a) => a.op !== 'W')), tag).toBe(seq(kind, psOrder('1f1b', p, m)[r]));
              let pend = 0;
              for (const a of lane) {
                if (a.op === 'B') pend += 1;
                if (a.op === 'W') pend -= 1;
                if (a.op === 'F') expect(pend, tag).toBeLessThanOrEqual(r);
              }
            }
          });
        }
  });

  it('the guards of the orders', () => {
    for (const bad of [0, -1, 1.5, NaN, Infinity]) {
      expect(() => psOrder('gpipe', bad, 8)).toThrow(`the number of stages p must be a positive integer, got ${bad}`);
      expect(() => psOrder('gpipe', 4, bad)).toThrow(`the number of micro-batches m must be a positive integer, got ${bad}`);
    }
    expect(() => psOrder('GPipe' as PsKind, 4, 8)).toThrow('the schedule is gpipe, 1f1b, inter or zbh1, got GPipe');
    for (const [p, m] of [
      [4, 6],
      [4, 2],
      [8, 12],
    ])
      expect(() => psOrder('inter', p, m)).toThrow(`the interleaved schedule needs m to be a multiple of p, got m = ${m}, p = ${p}`);
    expect(psOrder('inter', 4, 4).length).toBe(4);
    for (const [p, m] of [
      [4, 3],
      [8, 7],
    ])
      expect(() => psOrder('zbh1', p, m)).toThrow(`zbh1 here needs m >= p, got m = ${m}, p = ${p}`);
    expect(psOrder('zbh1', 4, 4).length).toBe(4);
  });
});

describe('the simulation', () => {
  it('each action starts as soon as its stage is free and its inputs are ready, and never earlier', () => {
    for (const p of [1, 2, 3, 4, 8])
      for (const m of [1, 2, 3, 4, 5, 8, 16])
        for (const kind of PS_KINDS) {
          if (!valid(kind, p, m)) continue;
          const runs = psSimulate(kind, p, m);
          const vv = kind === 'inter' ? PS_V : 1;
          const order = psOrder(kind, p, m);
          runs.forEach((lane, r) => {
            const tag = `${kind} ${p} ${m} ${r}`;
            // 照 psOrder 的顺序做完，每个动作的时长是 psDur
            expect(seq(kind, lane), tag).toBe(seq(kind, order[r]));
            lane.forEach((a, i) => {
              expect(a.end - a.start, tag).toBe(psDur(kind, a.op));
              const deps: number[] = [i === 0 ? 0 : lane[i - 1].end];
              const k = a.chunk * p + r;
              // 第 k 段在第 k mod p 级上，是第 ⌊k/p⌋ 个 chunk
              const at = (op: string, kk: number) => of(runs[kk % p], op, a.mb, Math.floor(kk / p)).end;
              if (a.op === 'F' && k > 0) deps.push(at('F', k - 1));
              if (a.op === 'B') {
                deps.push(at('F', k));
                if (k < p * vv - 1) deps.push(at('B', k + 1));
              }
              if (a.op === 'W') deps.push(at('B', k));
              expect(a.start, tag).toBe(Math.max(...deps));
            });
          });
        }
  });

  it('the idle time of every stage matches the closed forms, and so do the peaks', () => {
    for (let p = 1; p <= 8; p++)
      for (let m = 1; m <= 40; m++)
        for (const kind of PS_KINDS) {
          if (!valid(kind, p, m)) continue;
          const tag = `${kind} ${p} ${m}`;
          const runs = psSimulate(kind, p, m);
          const span = psSpan(runs);
          // 每一级都做 m 个前向和 m 个反向，共 3m，空闲一样多
          for (const lane of runs) expect(span - psBusy(lane), tag).toBe(IDLE[kind](p));
          expect(span, tag).toBe(3 * m + IDLE[kind](p));
          // 气泡占理想时间的比例：(p − 1)/m、(p − 1)/(vm)、(p − 1)/(3m)
          const rel = { gpipe: (p - 1) / m, '1f1b': (p - 1) / m, inter: (p - 1) / (PS_V * m), zbh1: (p - 1) / (3 * m) }[kind];
          expect(IDLE[kind](p) / (3 * m), tag).toBeCloseTo(rel, 14);
          const peak = psPeak(kind, runs);
          const want = runs.map((_, r) =>
            kind === 'gpipe' ? m : kind === '1f1b' ? Math.min(m, p - r) : kind === 'zbh1' ? p : Math.min(PS_V * m, 2 * (p - r - 1) + (PS_V - 1) * p + 1) / PS_V,
          );
          expect(peak, tag).toEqual(want);
          // 交错：m ≥ 2p 时第一级存 p + (p − 1)/v 级的量，就是 2205.05198 v1 §4.2.3 的 L(1 + (p − 1)/(pv)) 层（每级 L/p 层）
          if (kind === 'inter' && m >= 2 * p) expect(peak[0], tag).toBe(p + (p - 1) / PS_V);
        }
    // ZB-H1 的气泡是 1F1B 的三分之一（2401.10241 v1 §2.1），1F1B 和 GPipe 一样长
    for (const p of [2, 4, 8]) for (const m of [8, 16, 32]) expect([psSpan(psSimulate('1f1b', p, m)) - 3 * m, psSpan(psSimulate('gpipe', p, m)) - 3 * m]).toEqual([3 * (psSpan(psSimulate('zbh1', p, m)) - 3 * m), 3 * (p - 1)]);
  });

  it('the frontier’s p = 8 numbers: 46.7% at m = 8; 17.9% and 7/32 at m = 32; interleaved 9.86% and 7/64', () => {
    expect(['share', 'rel'].map((k) => psReadouts(0, 2, 0)[k as 'share'])).toEqual(['46.7%', '7/8']);
    expect(['share', 'rel'].map((k) => psReadouts(0, 2, 2)[k as 'share'])).toEqual(['17.9%', '7/32']);
    expect(['share', 'rel'].map((k) => psReadouts(2, 2, 2)[k as 'share'])).toEqual(['9.86%', '7/64']);
    // 7/32 = 21.875%，7/64 = 10.9375%
    expect([(100 * 7) / 32, (100 * 7) / 64]).toEqual([21.875, 10.9375]);
  });

  it('a wrong order deadlocks or breaks the rules, and the simulation says so', () => {
    // 最后一级先排反向：等自己的前向，永远等不到
    const bad = psOrder('1f1b', 2, 2).map((lane) => [...lane]);
    bad[1] = [bad[1][1], bad[1][0], bad[1][2], bad[1][3]];
    expect(seq('1f1b', bad[1])).toBe('B0 F0 F1 B1');
    expect(() => psSimulate('1f1b', 2, 2, bad)).toThrow('the schedule deadlocks: no stage can start its next action');
    expect(() => psSimulate('1f1b', 2, 2, [bad[0]])).toThrow('the order has one list per stage, got 1 lists for p = 2');
    expect(() => psSimulate('1f1b', 2, 2, [...bad, bad[0]])).toThrow('the order has one list per stage, got 3 lists for p = 2');
    // ZB-H1 的 W 排到它的 B 前面：W 等自己的 B，B 又排在 W 后面，卡住
    const zb = psOrder('zbh1', 2, 2).map((lane) => [...lane]);
    expect(seq('zbh1', zb[0])).toBe('F0 F1 B0 W0 B1 W1');
    zb[0] = [zb[0][0], zb[0][1], zb[0][3], zb[0][2], zb[0][4], zb[0][5]];
    expect(() => psSimulate('zbh1', 2, 2, zb)).toThrow('the schedule deadlocks: no stage can start its next action');
    // 换一个合法的顺序（GPipe 的）也能模拟，结果和 psSimulate('gpipe', …) 一样
    expect(psSimulate('1f1b', 2, 2, psOrder('gpipe', 2, 2))).toEqual(psSimulate('gpipe', 2, 2));
    expect(() => psPeak('zb' as PsKind, psSimulate('gpipe', 2, 2))).toThrow('the schedule is gpipe, 1f1b, inter or zbh1, got zb');
  });

  it('the step’s span is the latest end on any stage', () => {
    const run = (end: number): PsRun => ({ op: 'F', mb: 0, chunk: 0, start: end - 1, end });
    expect(psSpan([[run(3)], [run(5)], [run(4)]])).toBe(5);
    expect(psSpan([[run(2), run(7)], [run(5)]])).toBe(7);
    expect(psBusy([run(2), run(7), { op: 'B', mb: 0, chunk: 0, start: 7, end: 9 }])).toBe(4);
  });

  it('the formats, with their guards', () => {
    expect([0, 0.5, 1, 33, 106.5].map(psNum)).toEqual(['0', '0.5', '1', '33', '106.5']);
    for (const bad of [-0.5, 0.25, 1 / 3, NaN, Infinity]) expect(() => psNum(bad)).toThrow(`a time is a non-negative multiple of 1/2, got ${bad}`);
    expect([psFrac(9, 24), psFrac(21, 96), psFrac(0, 5), psFrac(6, 3), psFrac(1, 2), psFrac(7, 7)]).toEqual(['3/8', '7/32', '0', '2', '1/2', '1']);
    for (const bad of [-1, 0.5, NaN]) expect(() => psFrac(bad, 2)).toThrow(`the numerator is a non-negative integer, got ${bad}`);
    for (const bad of [0, -2, 1.5, NaN]) expect(() => psFrac(1, bad)).toThrow(`the denominator is a positive integer, got ${bad}`);
    // 比例收 [10⁻⁸, 1]：再小 toPrecision(3) 就写成指数（9e-9 是 9.00e-7%）
    expect([1, 0.04, 21 / 45, 7 / 39, 1e-8].map(psPct)).toEqual(['100%', '4.00%', '46.7%', '17.9%', '0.00000100%']);
    for (const bad of [0, 9e-9, 1.0001, -0.5, NaN]) expect(() => psPct(bad)).toThrow(`a ratio in [1e-8, 1], got ${bad}`);
  });

  it('the readouts at every setting, none near a rounding midpoint', () => {
    expect(SETTINGS.map(([ki, pi, mi]) => line(ki, pi, mi))).toEqual(TABLE);
    expect(psReadouts(0, 1, 0)).toEqual({ kind: 'GPipe', p: '4', m: '8', nf: '8', df: '1', fwd: '8', nb: '8', db: '2', bwd: '16', nw: '0', dw: '0', wgrad: '0', span: '33', idle: '9', share: '27.3%', rel: '3/8', peak: '8、8、8、8' });
    expect(psReadouts(2, 2, 2).kind).toBe('交错 1F1B（v = 2）');
    for (const bad of [-1, 4, 0.5, NaN]) expect(() => psReadouts(bad, 1, 0)).toThrow(`the schedule slider is an integer in [0, 3], got ${bad}`);
    for (const bad of [-1, 3, 0.5, NaN]) expect(() => psReadouts(0, bad, 0)).toThrow(`the stage slider is an integer in [0, 2], got ${bad}`);
    for (const bad of [-1, 3, 0.5, NaN]) expect(() => psReadouts(0, 1, bad)).toThrow(`the micro-batch slider is an integer in [0, 2], got ${bad}`);
    // 占一步的比例取三位有效数字：精确值是 (p − 1)/(m + p − 1)、(p − 1)/(2m + p − 1)、(p − 1)/(3m + p − 1) 这样的分数，
    // 离进位的中点最近的是 7/39 = 17.948…%，差末位的 0.0128；空闲和理想时间的比写成分数，不取整
    let worst = 1;
    let at = '';
    for (const [ki, pi, mi] of SETTINGS) {
      const kind = PS_KINDS[ki];
      const m = PS_MS[mi];
      const span = psSpan(psSimulate(kind, PS_PS[pi], m));
      const y = (100 * (span - 3 * m)) / span;
      const f = ((y / 10 ** Math.floor(Math.log10(y))) * 100) % 1;
      if (Math.abs(f - 0.5) < worst) [worst, at] = [Math.abs(f - 0.5), `${kind} ${PS_PS[pi]} ${m}`];
    }
    expect(worst).toBeGreaterThan(0.01);
    // 准确值是 1/78：7/39 = 17.948…%，取三位有效数字时 179.487… 离中点 179.5 差 1/78 = 0.0128 个末位；这里差的只是浮点的舍入（实测 1.6 × 10⁻¹⁴）
    expect(Math.abs(worst - 1 / 78)).toBeLessThan(1e-9);
    expect(at).toBe('gpipe 8 32');
  });
});

describe('PipelinePlot', () => {
  it('the geometry helpers, with their guards and the layout', () => {
    expect(PSX).toEqual({ W: 400, H: 208, TITLE_Y: 14, LANE_X: 36, X0: 40, TW: 352, Y0: 22, PLOT_H: 128, GAP: 2, AXIS_Y: 156, TICK_Y: 167, NAME_Y: 180, LEGEND_Y: 200, CHIP_W: 10, CHIP_H: 8, DIGIT_W: 5, MB_PAD: 2 });
    expect([psxScale(4, 8), psxScale(8, 32), psxScale(2, 8)]).toEqual([33, 117, 27]);
    for (const bad of [0, 1.5, NaN]) expect(() => psxScale(bad, 8)).toThrow(`the number of stages p must be a positive integer, got ${bad}`);
    expect(() => psxScale(4, 0)).toThrow('the number of micro-batches m must be a positive integer, got 0');
    expect([0, 16.5, 33].map((t) => psxX(t, 33))).toEqual([40, 216, 392]);
    expect(psxX(1, 117)).toBe(43.01);
    for (const bad of [-0.5, 33.5, NaN]) expect(() => psxX(bad, 33)).toThrow(`a time in [0, 33], got ${bad}`);
    for (const bad of [0, -1, Infinity, NaN]) expect(() => psxX(0, bad)).toThrow(`the scale must be a positive finite number, got ${bad}`);
    expect([0, 1].map((r) => psxLane(2, r))).toEqual([
      { y: 22, h: 62 },
      { y: 86, h: 62 },
    ]);
    expect([0, 3].map((r) => psxLane(4, r))).toEqual([
      { y: 22, h: 30 },
      { y: 118, h: 30 },
    ]);
    expect([0, 7].map((r) => psxLane(8, r))).toEqual([
      { y: 22, h: 14 },
      { y: 134, h: 14 },
    ]);
    for (const bad of [-1, 4, 1.5, NaN]) expect(() => psxLane(4, bad)).toThrow(`the stage index is an integer in [0, 3], got ${bad}`);
    expect(() => psxLane(0, 0)).toThrow('the number of stages p must be a positive integer, got 0');
    expect([psxTicks(27), psxTicks(45), psxTicks(51), psxTicks(69), psxTicks(99), psxTicks(117)]).toEqual([
      [0, 5, 10, 15, 20, 25],
      [0, 5, 10, 15, 20, 25, 30, 35, 40, 45],
      [0, 10, 20, 30, 40, 50],
      [0, 10, 20, 30, 40, 50, 60],
      [0, 20, 40, 60, 80],
      [0, 20, 40, 60, 80, 100],
    ]);
    for (const bad of [0, -1, Infinity, NaN]) expect(() => psxTicks(bad)).toThrow(`the scale must be a positive finite number, got ${bad}`);
    // 泳道的底（22 + 128 = 150）离轴 6；刻度的字（9px，基线以上约 0.8em）在 3 长的刻度线下面，轴的名字比刻度低 13；图例的字（10px）在轴的名字下面 20，下沿离画板底还有 4 以上
    expect(PSX.AXIS_Y - (PSX.Y0 + PSX.PLOT_H)).toBe(6);
    expect(PSX.TICK_Y - 0.8 * 9).toBeGreaterThan(PSX.AXIS_Y + 3);
    expect(PSX.NAME_Y - PSX.TICK_Y).toBeGreaterThanOrEqual(12);
    expect(PSX.LEGEND_Y - PSX.CHIP_H - PSX.NAME_Y).toBeGreaterThanOrEqual(8);
    expect(PSX.LEGEND_Y + 2.7 + 4).toBeLessThanOrEqual(PSX.H);
    // 标题在第一条泳道上面：字框（10px）的下沿离泳道还有 4 以上；「第 0 级」（9px，约 28 宽）右对齐在 36，左端在 8
    expect(PSX.TITLE_Y + 2.7 + 4).toBeLessThanOrEqual(PSX.Y0);
    expect(PSX.LANE_X - 28).toBeGreaterThanOrEqual(4);
    expect(PSX.X0 + PSX.TW).toBeLessThanOrEqual(PSX.W - 4);
    expect(PSX.CHIP_W).toBeGreaterThanOrEqual(8);
  });

  it('the blocks and the idle gaps tile each lane from 0 to the step’s end, every one wider than 0; labels only where every block holds one', () => {
    let narrowest = Infinity;
    let at = '';
    const labelled: string[] = [];
    for (const [ki, pi, mi] of SETTINGS) {
      const kind = PS_KINDS[ki];
      const p = PS_PS[pi];
      const m = PS_MS[mi];
      const runs = psSimulate(kind, p, m);
      const scale = psxScale(p, m);
      const span = psSpan(runs);
      expect(span).toBeLessThanOrEqual(scale);
      const blocks = psxBlocks(runs, scale);
      const idle = psxIdle(runs, scale);
      const tag = `${kind} ${p} ${m}`;
      expect(blocks.length, tag).toBe(runs.flat().length);
      for (let r = 0; r < p; r++) {
        const { y, h } = psxLane(p, r);
        const lane = [...blocks, ...idle].filter((b) => b.r === r).sort((a, b) => a.x - b.x);
        // 一块接一块，从 X0 到这一步结束的横坐标；同一条泳道上的都在这条泳道里
        lane.forEach((b, i) => {
          expect(b.x, tag).toBe(i === 0 ? PSX.X0 : Number((lane[i - 1].x + lane[i - 1].w).toFixed(2)));
          expect(b.w, tag).toBeGreaterThan(0);
          expect([b.y, b.h], tag).toEqual([y, h]);
          if (b.w < narrowest) [narrowest, at] = [b.w, `${tag} ${b.key}`];
        });
        const last = lane[lane.length - 1];
        expect(Math.abs(last.x + last.w - psxX(span, scale)), tag).toBeLessThan(1e-9);
        // 空闲的方块不相邻：两段空闲中间总有一个动作
        lane.forEach((b, i) => {
          if (i > 0 && b.key === 'idle') expect(lane[i - 1].key, tag).not.toBe('idle');
        });
      }
      // 每个动作的方块对上它的时刻
      runs.forEach((lane, r) =>
        lane.forEach((a) => {
          const b = blocks.find((x) => x.r === r && x.mb === a.mb && x.chunk === a.chunk && x.key === PS_KEY[a.op]) as PsBlock;
          expect([b.x, Number((b.x + b.w).toFixed(2))], tag).toEqual([psxX(a.start, scale), psxX(a.end, scale)]);
        }),
      );
      // 空闲的总长：每级 span − 3m；每块的宽是两个取到两位小数的坐标之差，一条泳道最多 14 块，最多差 0.14（实测最多 0.04）
      for (let r = 0; r < p; r++) {
        const t = idle.filter((b) => b.r === r).reduce((s, b) => s + b.w, 0);
        expect(Math.abs(t - ((span - 3 * m) / scale) * PSX.TW), tag).toBeLessThan(0.14);
      }
      if (psxLabels(blocks, m)) labelled.push(tag);
    }
    // 写数字的只有 m = 8 时的 GPipe、1F1B、ZB-H1：最窄的方块（一个前向）是 13.03、10.66、7.82 宽，放得下一位数（5 + 2）；交错时一个 chunk 的前向只有 6.51 宽
    expect(labelled).toEqual(['gpipe 2 8', 'gpipe 4 8', 'gpipe 8 8', '1f1b 2 8', '1f1b 4 8', '1f1b 8 8', 'zbh1 2 8', 'zbh1 4 8', 'zbh1 8 8']);
    expect(psxLabels([{ key: 'fwd', r: 0, x: 40, w: 6.99, y: 22, h: 14, mb: 0, chunk: 0 }], 8)).toBe(false);
    expect(psxLabels([{ key: 'fwd', r: 0, x: 40, w: 7, y: 22, h: 14, mb: 0, chunk: 0 }], 8)).toBe(true);
    expect(psxLabels([{ key: 'fwd', r: 0, x: 40, w: 11.99, y: 22, h: 14, mb: 0, chunk: 0 }], 16)).toBe(false);
    expect(psxLabels([{ key: 'fwd', r: 0, x: 40, w: 12, y: 22, h: 14, mb: 0, chunk: 0 }], 16)).toBe(true);
    // 按最大的编号 m − 1 的位数算：m = 10 时最大是 9，一位数，7 宽就够
    expect(psxLabels([{ key: 'fwd', r: 0, x: 40, w: 7, y: 22, h: 14, mb: 9, chunk: 0 }], 10)).toBe(true);
    // 空闲的方块不算：再窄也不影响写不写
    expect(psxLabels([{ key: 'idle', r: 0, x: 40, w: 1, y: 22, h: 14, mb: -1, chunk: 0 }], 8)).toBe(true);
    expect(() => psxLabels([], 0)).toThrow('the number of micro-batches m must be a positive integer, got 0');
    // 最窄的是 p = 8、m = 32 交错时一个 chunk 的前向，1.5 宽，靠图例的色块接指针
    expect([narrowest, at]).toEqual([1.5, 'inter 8 32 fwd']);
  });

  // 单独跑不到 1.5 秒；整套 Vitest 和别的任务一起跑时会慢好几倍，给 30 秒
  it('each key is one group with its blocks, labels and legend chip, drawn as fwd, bwd, (wgrad), idle; the aria-label, data- and readouts at every setting', { timeout: 30_000 }, () => {
    for (const [ki, pi, mi] of SETTINGS) {
      const kind = PS_KINDS[ki];
      const p = PS_PS[pi];
      const m = PS_MS[mi];
      const tag = `${kind} ${p} ${m}`;
      const runs = psSimulate(kind, p, m);
      const scale = psxScale(p, m);
      const blocks = psxBlocks(runs, scale);
      const idle = psxIdle(runs, scale);
      const labels = psxLabels(blocks, m);
      const keys = kind === 'zbh1' ? ['fwd', 'bwd', 'wgrad', 'idle'] : ['fwd', 'bwd', 'idle'];
      const chipX = kind === 'zbh1' ? [4, 60, 172, 290] : [4, 64, 190];
      const groups = keys
        .map((k, i) => {
          const mine = k === 'idle' ? idle : blocks.filter((b) => b.key === k);
          const rects = mine.map((b) => `<rect class="psx__act psx__act--${k}${b.chunk === 1 ? ' psx__act--c1' : ''}" x="${b.x}" y="${b.y}" width="${b.w}" height="${b.h}"></rect>`);
          const texts = labels && k !== 'idle' ? mine.map((b) => `<text class="psx__mb" x="${Number((b.x + b.w / 2).toFixed(2))}" y="${Number((b.y + b.h / 2 + 3).toFixed(2))}" text-anchor="middle">${b.mb}</text>`) : [];
          return `<g class="psx__set psx__set--${k}" data-hl="${k}">${rects.join('')}${texts.join('')}<rect class="psx__chip psx__act--${k}" x="${chipX[i]}" y="192" width="10" height="8"></rect></g>`;
        })
        .join('');
      const html = render(ki, pi, mi);
      const rd = psReadouts(ki, pi, mi);
      expect(html, tag).toContain(`级</text>${groups}<line class="psx__axis" x1="40" y1="156" x2="392" y2="156"></line>`);
      expect(html, tag).toContain(`<div class="psx" data-kind="${kind}" data-p="${p}" data-m="${m}">`);
      expect(html, tag).toContain(`aria-label="${rd.kind}，p = ${p}、m = ${m}：一步用时 ${rd.span}，每级空闲 ${rd.idle}，占一步的 ${rd.share}，是理想时间 3m 的 ${rd.rel}；每级最多同时存 ${rd.peak}\u00a0个 micro-batch 的激活"`);
      const KEYS = ['fwd', 'bwd', ...(kind === 'zbh1' ? ['wgrad'] : []), 'idle', 'share', 'rel', 'span', 'peak'] as const;
      expect(
        KEYS.map((k) => v(html, k)),
        tag,
      ).toEqual(KEYS.map((k) => rd[k as 'fwd']));
      expect(count(html, /data-v="wgrad"/g), tag).toBe(kind === 'zbh1' ? 1 : 0);
      // 从画出来的矩形核对：接指针的方块（动作、空闲和图例的色块）两两不重叠（只在边上相接；坐标都是两位小数，1e-9 只容浮点加法的舍入），都在画板里，每个 key 都有一块不窄于 8 的
      const drawn = [...html.matchAll(/<g class="psx__set psx__set--(\w+)" data-hl="\w+">(.*?)<\/g>/g)].flatMap(([, k, inner]) =>
        [...inner.matchAll(/<rect class="([^"]+)" x="([^"]+)" y="([^"]+)" width="([^"]+)" height="([^"]+)">/g)].map((g) => ({ k, cls: g[1], x: +g[2], y: +g[3], w: +g[4], h: +g[5] })),
      );
      expect(drawn.length, tag).toBe(blocks.length + idle.length + keys.length);
      const sorted = [...drawn].sort((a, b) => a.y - b.y || a.x - b.x);
      for (const [i, a] of sorted.entries())
        for (const b of sorted.slice(i + 1)) {
          if (b.y >= a.y + a.h) break;
          expect(a.x + a.w <= b.x + 1e-9 || b.x + b.w <= a.x + 1e-9 || a.y + a.h <= b.y || b.y + b.h <= a.y, `${tag} ${a.k} ${b.k}`).toBe(true);
        }
      for (const g of drawn) expect(g.x >= 0 && g.x + g.w <= PSX.W && g.y >= 0 && g.y + g.h <= PSX.H, `${tag} ${g.k}`).toBe(true);
      for (const k of keys) expect(drawn.some((g) => g.k === k && g.w >= 8 && g.h >= 8), `${tag} ${k}`).toBe(true);
      expect(count(html, /psx__act--c1/g), tag).toBe(kind === 'inter' ? p * m * 2 : 0);
      expect(count(html, /<text class="psx__mb"/g), tag).toBe(labels ? blocks.length : 0);
      expect(count(html, /<text /g), tag).toBe(1 + p + (labels ? blocks.length : 0) + psxTicks(scale).length + 1 + keys.length);
      expect(html, tag).not.toContain('<!--');
    }
  });

  it('the default picture: GPipe, p = 4, m = 8, its title, lanes, ticks, legend and some blocks', () => {
    const h0 = render(0, 1, 0);
    expect(h0).toContain(
      '<text class="psx__title" x="4" y="14">每一级在一步里做什么（GPipe，横轴是时间）</text><text class="psx__lane" x="36" y="40" text-anchor="end">第 0 级</text><text class="psx__lane" x="36" y="72" text-anchor="end">第 1 级</text><text class="psx__lane" x="36" y="104" text-anchor="end">第 2 级</text><text class="psx__lane" x="36" y="136" text-anchor="end">第 3 级</text><g class="psx__set psx__set--fwd" data-hl="fwd"><rect class="psx__act psx__act--fwd" x="40" y="22" width="10.67" height="30"></rect>',
    );
    // 第 3 级的第一个前向从 3 开始（等前面三级）；第 0 级的最后一个反向在 33 做完，第 1 级的第一个反向在 15 开始
    expect(h0).toContain('<rect class="psx__act psx__act--fwd" x="72" y="118" width="10.67" height="30"></rect>');
    expect(h0).toContain('<rect class="psx__act psx__act--bwd" x="370.67" y="22" width="21.33" height="30"></rect><rect class="psx__act psx__act--bwd" x="200" y="54" width="21.33" height="30"></rect>');
    // 第 0 级的第一个反向等到 3 + 8 + 2 × 3 = 17 才开始（前向在 8 做完，后三级各要一个前向和一个反向），中间空着 9
    expect(h0).toContain('<rect class="psx__act psx__act--bwd" x="221.33" y="22" width="21.34" height="30"></rect>');
    expect(h0).toContain('<g class="psx__set psx__set--idle" data-hl="idle"><rect class="psx__act psx__act--idle" x="125.33" y="22" width="96" height="30"></rect>');
    expect(h0).toContain('<text class="psx__mb" x="45.34" y="40" text-anchor="middle">0</text>');
    expect([...h0.matchAll(/<line class="psx__axis" x1="([^"]+)" y1="156" x2="[^"]+" y2="159"><\/line><text class="psx__tick" x="[^"]+" y="167" text-anchor="middle">([^<]*)</g)].map((g) => `${g[2]}@${g[1]}`)).toEqual([
      '0@40',
      '5@93.33',
      '10@146.67',
      '15@200',
      '20@253.33',
      '25@306.67',
      '30@360',
    ]);
    expect(h0).toContain('<text class="psx__tick" x="216" y="180" text-anchor="middle">时间（前向 T_F = 1，示意）</text>');
    expect(h0).toContain(
      '<g class="psx__key"><text class="psx__name psx__pair--fwd" x="18" y="200">前向 F</text><text class="psx__name psx__pair--bwd" x="78" y="200">反向（B 和 W 一起）</text><text class="psx__name psx__pair--idle" x="204" y="200">空闲</text></g>',
    );
    const zb = render(3, 1, 0);
    expect(zb).toContain(
      '<g class="psx__key"><text class="psx__name psx__pair--fwd" x="18" y="200">前向 F</text><text class="psx__name psx__pair--bwd" x="74" y="200">B（对输入的梯度）</text><text class="psx__name psx__pair--wgrad" x="186" y="200">W（对权重的梯度）</text><text class="psx__name psx__pair--idle" x="304" y="200">空闲</text></g>',
    );
    expect(zb).toContain('<rect class="psx__chip psx__act--wgrad" x="172" y="192" width="10" height="8"></rect>');
    const inter = render(2, 0, 0);
    expect(inter).toContain('<text class="psx__title" x="4" y="14">每一级在一步里做什么（交错 1F1B（v = 2），横轴是时间）</text>');
    // 第 0 级第三个前向是 micro-batch 0 的第二个 chunk，画得浅一些
    expect(inter).toContain('<rect class="psx__act psx__act--fwd" x="40" y="22" width="6.52" height="62"></rect><rect class="psx__act psx__act--fwd" x="46.52" y="22" width="6.52" height="62"></rect><rect class="psx__act psx__act--fwd psx__act--c1" x="53.04" y="22" width="6.52" height="62"></rect>');
    expect(count(inter, /<text class="psx__mb"/g)).toBe(0);
  });

  it('the readout rows carry their keys, the counts and the formula of each schedule', () => {
    const h0 = render(0, 1, 0);
    // 一行一行核对，前后接着的那一行的开头也带上
    expect(h0).toContain('<div class="psx__read"><p class="psx__row-read" data-hl="fwd">前向 F：每级 8 次、每次 1，共 <b data-v="fwd">8</b></p><p class="psx__row-read" data-hl="bwd">');
    expect(h0).toContain('<p class="psx__row-read" data-hl="bwd">反向（B 和 W 一起）：每级 8 次、每次 2，共 <b data-v="bwd">16</b></p><p class="psx__row-read" data-hl="idle">');
    expect(h0).toContain(
      '<p class="psx__row-read" data-hl="idle">每级空闲（气泡）<b data-v="idle">9</b>，占一步的 <b data-v="share">27.3%</b>，是理想时间 3m 的 <b data-v="rel">3/8</b>，就是 (p − 1)/m</p><p class="psx__row-read">一步用时 <b data-v="span">33</b>；每级最多同时存 <b data-v="peak">8、8、8、8</b>\u00a0个 micro-batch 的激活</p></div>',
    );
    expect(h0).toContain('aria-label="GPipe，p = 4、m = 8：一步用时 33，每级空闲 9，占一步的 27.3%，是理想时间 3m 的 3/8；每级最多同时存 8、8、8、8\u00a0个 micro-batch 的激活"');
    expect(render(1, 2, 2)).toContain(
      '<p class="psx__row-read" data-hl="idle">每级空闲（气泡）<b data-v="idle">21</b>，占一步的 <b data-v="share">17.9%</b>，是理想时间 3m 的 <b data-v="rel">7/32</b>，就是 (p − 1)/m</p><p class="psx__row-read">一步用时 <b data-v="span">117</b>；每级最多同时存 <b data-v="peak">8、7、6、5、4、3、2、1</b>\u00a0个 micro-batch 的激活</p>',
    );
    const inter = render(2, 2, 2);
    expect(inter).toContain('<div class="psx__read"><p class="psx__row-read" data-hl="fwd">前向 F：每级 64 次、每次 1/2，共 <b data-v="fwd">32</b></p><p class="psx__row-read" data-hl="bwd">');
    expect(inter).toContain(
      '<p class="psx__row-read" data-hl="bwd">反向（B 和 W 一起）：每级 64 次、每次 1，共 <b data-v="bwd">64</b></p><p class="psx__row-read" data-hl="idle">每级空闲（气泡）<b data-v="idle">10.5</b>，占一步的 <b data-v="share">9.86%</b>，是理想时间 3m 的 <b data-v="rel">7/64</b>，就是 (p − 1)/(vm)</p><p class="psx__row-read">一步用时 <b data-v="span">106.5</b>；每级最多同时存 <b data-v="peak">11.5、10.5、9.5、8.5、7.5、6.5、5.5、4.5</b>\u00a0个 micro-batch 的激活（一个 chunk 的算 1/2 个）</p></div>',
    );
    expect(inter).toContain('<div class="psx" data-kind="inter" data-p="8" data-m="32">');
    const zb = render(3, 1, 0);
    expect(zb).toContain('<div class="psx__read"><p class="psx__row-read" data-hl="fwd">前向 F：每级 8 次、每次 1，共 <b data-v="fwd">8</b></p><p class="psx__row-read" data-hl="bwd">');
    expect(zb).toContain('<p class="psx__row-read" data-hl="bwd">B（对输入的梯度）：每级 8 次、每次 1，共 <b data-v="bwd">8</b></p><p class="psx__row-read" data-hl="wgrad">');
    expect(zb).toContain(
      '<p class="psx__row-read" data-hl="wgrad">W（对权重的梯度）：每级 8 次、每次 1，共 <b data-v="wgrad">8</b></p><p class="psx__row-read" data-hl="idle">每级空闲（气泡）<b data-v="idle">3</b>，占一步的 <b data-v="share">11.1%</b>，是理想时间 3m 的 <b data-v="rel">1/8</b>，就是 (p − 1)/(3m)</p><p class="psx__row-read">一步用时 <b data-v="span">27</b>；每级最多同时存 <b data-v="peak">4、4、4、4</b>\u00a0个 micro-batch 的激活</p></div>',
    );
    for (const [ki, pi, mi] of SETTINGS) {
      const html = render(ki, pi, mi);
      const zbh = PS_KINDS[ki] === 'zbh1';
      expect([...html.matchAll(/<p class="psx__row-read"(?: data-hl="(\w+)")?>/g)].map((g) => g[1] ?? '-')).toEqual(zbh ? ['fwd', 'bwd', 'wgrad', 'idle', '-'] : ['fwd', 'bwd', 'idle', '-']);
      expect(count(html, /data-hl=/g)).toBe(zbh ? 8 : 6);
    }
  });

  it('the explorer starts at GPipe, p = 4, m = 8, with the three slider labels and the note', () => {
    const html = renderToStaticMarkup(<PipelineExplorer />);
    expect(html).toContain('<figure class="viz-explorable" aria-label="流水线的四种调度：拖动调度、级数 p 和 micro-batch 数 m，看每一级什么时候空着、最多同时存几个 micro-batch 的激活">');
    expect(html).toContain(
      '<p class="psx__note">示意：每一行是一级（一张卡），横轴是时间。前向 T_F = 1，整个反向 2（2104.04473 v5 图 3 假设反向是前向的两倍）；ZB-H1 把反向拆成 B（对输入的梯度）和 W（对权重的梯度），各 1（2401.10241 v1 §2 假设 T_F = T_B = T_W）；交错 1F1B 每张卡两个 chunk，每个 chunk 的前向 1/2、反向 1，第二个 chunk 画得浅一些。不计级间传激活和梯度的时间。每一级按本页的规则排顺序，一个动作等它依赖的动作做完才开始，图里的数都按这些设定精确算出。横轴按同样 p、m 时 GPipe 的一步画，短的调度右边空着。m = 8 时 GPipe、1F1B 和 ZB-H1 的方块里写着第几个 micro-batch（从 0 数），交错的方块太窄，不写。窄的方块也可以指着图例里它的色块。</p>',
    );
    expect([...html.matchAll(/<span>([^<]*)<\/span>/g)].map((g) => g[1])).toEqual(['调度', '流水线级数 p', 'micro-batch 数 m']);
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((g) => g[1])).toEqual(['GPipe', '4', '8']);
    expect(html).toContain('<div class="psx" data-kind="gpipe" data-p="4" data-m="8">');
    expect(html).not.toContain('<!--');
  });

  it('PS_PARAMS: the three sliders, with every step’s format', () => {
    expect(PS_PARAMS.some((q) => 'step' in q)).toBe(false);
    expect(PS_PARAMS.map((q) => [q.key, q.label, q.min, q.max, q.initial])).toEqual([
      ['k', '调度', 0, 3, 0],
      ['p', '流水线级数 p', 0, 2, 1],
      ['m', 'micro-batch 数 m', 0, 2, 0],
    ]);
    expect([0, 1, 2, 3].map(PS_PARAMS[0].format)).toEqual(['GPipe', '1F1B', '交错 1F1B（v = 2）', 'ZB-H1']);
    expect([0, 1, 2].map(PS_PARAMS[1].format)).toEqual(['2', '4', '8']);
    expect([0, 1, 2].map(PS_PARAMS[2].format)).toEqual(['8', '16', '32']);
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/pipeline-schedule.test.tsx`
Expected：失败，报找不到 `../../src/components/viz/PipelineExplorer`（文件还不存在）。

- [ ] **Step 3: 调度、模拟、读数和几何**

新建 `src/lib/pipeline-schedule.ts`：

```ts
/**
 * pipeline-parallel 的图（示意）：p 级流水线、一步 m 个 micro-batch 时，四种调度下每一级（每张卡）在一步里什么时候做什么。
 * 单位时间（示意）：前向 T_F = 1，整个反向 2（2104.04473 v5 图 3 假设反向是前向的两倍）；ZB-H1 把反向拆成 B（对输入的梯度）和 W（对权重的梯度），
 * 各 1（2401.10241 v1 §2 的 T_F = T_B = T_W）；交错 1F1B 每张卡两个 chunk（v = 2），每个 chunk 的前向 1/2、反向 1。不计级间传激活和梯度的时间。
 * 每一级的顺序（本页的规则，r 从 0 数）：
 *   GPipe：先做完 m 个前向，再做 m 个反向；
 *   1F1B：先做 min(m, p − r) 个前向，然后一个反向、一个前向交替，前向做完后把剩下的反向做完（`torch` 2.12.0 和 2.15.0 的 Schedule1F1B 也是这样）；
 *   交错 1F1B：先做 min(vm, 2(p − r − 1) + (v − 1)p) 个 chunk 的前向，然后一个前向、一个反向交替；前向每 p 个 micro-batch 换一个 chunk（chunk 0、1、0、1……），
 *     反向的 chunk 倒过来（1、0、1、0……），要求 m 是 p 的倍数（2104.04473 v5 §2.2.2）；m 是 p 的倍数时和 `torch` 2.12.0、2.15.0 的 ScheduleInterleaved1F1B 排出来的一样；
 *   ZB-H1：按 1F1B 的顺序做 F 和 B，第 r 级把 W 往后放，攒着的 W 多于 r 个时做最早的那个，最后把剩下的做完；要求 m ≥ p。
 * 模拟：每一级按自己的顺序一个接一个做；一个动作等这一级上一个动作做完、它依赖的动作也做完才开始。F 等前一级（交错时是前一个 chunk 所在的级）同一个 micro-batch 的 F，
 * B 等自己的 F 和后一级的 B，W 等自己的 B。时间都是 1/2 的整数倍，加减都是精确的。
 */
export type PsKind = 'gpipe' | '1f1b' | 'inter' | 'zbh1';
export const PS_KINDS: readonly PsKind[] = ['gpipe', '1f1b', 'inter', 'zbh1'];
export const PS_NAMES: Record<PsKind, string> = { gpipe: 'GPipe', '1f1b': '1F1B', inter: '交错 1F1B（v = 2）', zbh1: 'ZB-H1' };
export const PS_PS: readonly number[] = [2, 4, 8];
export const PS_MS: readonly number[] = [8, 16, 32];
/** 交错时每张卡的 chunk 数 */
export const PS_V = 2;
/** 三个滑块的初值（档的序号）：GPipe、p = 4、m = 8 */
export const PS_INIT = { k: 0, p: 1, m: 0 } as const;

export type PsOp = 'F' | 'B' | 'W';
/** 联动 key：前向、反向（ZB-H1 里是 B）、W、空闲 */
export type PsKey = 'fwd' | 'bwd' | 'wgrad' | 'idle';
export const PS_KEY: Record<PsOp, PsKey> = { F: 'fwd', B: 'bwd', W: 'wgrad' };
export interface PsAct {
  op: PsOp;
  mb: number;
  chunk: number;
}
export interface PsRun extends PsAct {
  start: number;
  end: number;
}

function checkKind(kind: PsKind) {
  if (!PS_KINDS.includes(kind)) throw new Error(`the schedule is gpipe, 1f1b, inter or zbh1, got ${kind}`);
}
function checkPM(p: number, m: number) {
  if (!(Number.isInteger(p) && p > 0)) throw new Error(`the number of stages p must be a positive integer, got ${p}`);
  if (!(Number.isInteger(m) && m > 0)) throw new Error(`the number of micro-batches m must be a positive integer, got ${m}`);
}

/** 一个动作的时间：GPipe、1F1B 前向 1、反向 2；交错时一个 chunk 的前向 1/2、反向 1；ZB-H1 的 F、B、W 各 1 */
export function psDur(kind: PsKind, op: PsOp): number {
  checkKind(kind);
  if (op === 'W' && kind !== 'zbh1') throw new Error(`only zbh1 splits off W, got W in ${kind}`);
  if (op !== 'F' && op !== 'B' && op !== 'W') throw new Error(`an action is F, B or W, got ${op}`);
  if (kind === 'zbh1') return 1;
  if (kind === 'inter') return op === 'F' ? 1 / 2 : 1;
  return op === 'F' ? 1 : 2;
}

/** 每一级的动作顺序（第 r 个数组是第 r 级的） */
export function psOrder(kind: PsKind, p: number, m: number): PsAct[][] {
  checkKind(kind);
  checkPM(p, m);
  if (kind === 'inter' && m % p !== 0) throw new Error(`the interleaved schedule needs m to be a multiple of p, got m = ${m}, p = ${p}`);
  if (kind === 'zbh1' && m < p) throw new Error(`zbh1 here needs m >= p, got m = ${m}, p = ${p}`);
  const out: PsAct[][] = [];
  for (let r = 0; r < p; r++) {
    const o: PsAct[] = [];
    const add = (op: PsOp, mb: number, chunk = 0) => o.push({ op, mb, chunk });
    if (kind === 'gpipe') {
      for (let j = 0; j < m; j++) add('F', j);
      for (let j = 0; j < m; j++) add('B', j);
    } else if (kind === 'inter') {
      const v = PS_V;
      const total = v * m;
      // 第 i 个前向：每 p 个 micro-batch 换一个 chunk；第 i 个反向的 chunk 倒过来
      const fwd = (i: number) => add('F', Math.floor(i / (p * v)) * p + (i % p), Math.floor((i % (p * v)) / p));
      const bwd = (i: number) => add('B', Math.floor(i / (p * v)) * p + (i % p), v - 1 - Math.floor((i % (p * v)) / p));
      const warm = Math.min(total, 2 * (p - r - 1) + (v - 1) * p);
      let f = 0;
      for (; f < warm; f++) fwd(f);
      for (let b = 0; b < total; b++) {
        if (f < total) fwd(f++);
        bwd(b);
      }
    } else {
      const warm = Math.min(m, p - r);
      let f = 0;
      for (; f < warm; f++) add('F', f);
      const pending: number[] = [];
      for (let b = 0; b < m; b++) {
        add('B', b);
        if (kind === 'zbh1') {
          pending.push(b);
          if (pending.length > r) add('W', pending.shift() as number);
        }
        if (f < m) add('F', f++);
      }
      for (const j of pending) add('W', j);
    }
    out.push(o);
  }
  return out;
}

/** 按顺序模拟：每个动作在这一级上一个动作做完、它依赖的动作也做完时开始；order 默认是 psOrder 排的（单元测试也传别的顺序进来，看排错了会不会卡住） */
export function psSimulate(kind: PsKind, p: number, m: number, order: readonly (readonly PsAct[])[] = psOrder(kind, p, m)): PsRun[][] {
  if (order.length !== p) throw new Error(`the order has one list per stage, got ${order.length} lists for p = ${p}`);
  const v = kind === 'inter' ? PS_V : 1;
  const done = new Map<string, number>();
  const id = (op: PsOp, mb: number, k: number) => `${op} ${mb} ${k}`;
  const free = new Array<number>(p).fill(0);
  const next = new Array<number>(p).fill(0);
  const runs: PsRun[][] = order.map(() => []);
  let left = order.reduce((n, o) => n + o.length, 0);
  while (left > 0) {
    let moved = false;
    for (let r = 0; r < p; r++) {
      const a = order[r][next[r]];
      if (a === undefined) continue;
      // k 是这个动作所在的那一段在整条流水线里的位置（交错时 chunk c 在第 r 级的那一段是 cp + r）
      const k = a.chunk * p + r;
      const deps: string[] = [];
      if (a.op === 'F' && k > 0) deps.push(id('F', a.mb, k - 1));
      if (a.op === 'B') {
        deps.push(id('F', a.mb, k));
        if (k < p * v - 1) deps.push(id('B', a.mb, k + 1));
      }
      if (a.op === 'W') deps.push(id('B', a.mb, k));
      if (!deps.every((d) => done.has(d))) continue;
      const start = Math.max(free[r], ...deps.map((d) => done.get(d) as number));
      const end = start + psDur(kind, a.op);
      done.set(id(a.op, a.mb, k), end);
      runs[r].push({ ...a, start, end });
      free[r] = end;
      next[r] += 1;
      left -= 1;
      moved = true;
    }
    if (!moved) throw new Error('the schedule deadlocks: no stage can start its next action');
  }
  return runs;
}

/** 一步用时：最后一个动作做完的时刻 */
export function psSpan(runs: readonly (readonly PsRun[])[]): number {
  return Math.max(...runs.flat().map((a) => a.end));
}

/** 第 r 级忙的时间（各级都一样：m 个前向和 m 个反向，3m） */
export function psBusy(lane: readonly PsRun[]): number {
  return lane.reduce((s, a) => s + (a.end - a.start), 0);
}

/**
 * 每一级最多同时存几个 micro-batch 的激活：前向开始时加一个，反向（ZB-H1 是 W）做完时减一个，同一时刻先减后加；
 * 交错时按 chunk 数再除以 v，就是按整级的层算的个数
 */
export function psPeak(kind: PsKind, runs: readonly (readonly PsRun[])[]): number[] {
  checkKind(kind);
  const v = kind === 'inter' ? PS_V : 1;
  const free: PsOp = kind === 'zbh1' ? 'W' : 'B';
  return runs.map((lane) => {
    const ev: [number, number][] = [];
    for (const a of lane) {
      if (a.op === 'F') ev.push([a.start, 1]);
      if (a.op === free) ev.push([a.end, -1]);
    }
    ev.sort((x, y) => x[0] - y[0] || x[1] - y[1]);
    let n = 0;
    let most = 0;
    for (const [, d] of ev) {
      n += d;
      most = Math.max(most, n);
    }
    return most / v;
  });
}

/** 时间和个数的读数：都是 1/2 的整数倍，照 String 打印（106.5、33） */
export function psNum(x: number): string {
  if (!(Number.isFinite(x) && x >= 0 && Number.isInteger(2 * x))) throw new Error(`a time is a non-negative multiple of 1/2, got ${x}`);
  return String(x);
}

function gcd(a: number, b: number): number {
  return b === 0 ? a : gcd(b, a % b);
}
/** 约分后的分数 a/b（分母是 1 时只写分子）；只收非负整数的分子和正整数的分母 */
export function psFrac(num: number, den: number): string {
  if (!(Number.isInteger(num) && num >= 0)) throw new Error(`the numerator is a non-negative integer, got ${num}`);
  if (!(Number.isInteger(den) && den > 0)) throw new Error(`the denominator is a positive integer, got ${den}`);
  const g = gcd(num, den);
  return den / g === 1 ? String(num / g) : `${num / g}/${den / g}`;
}

/** 比例的读数：三位有效数字的百分数；只收 [10⁻⁸, 1]（再小 toPrecision 就写成指数了） */
export function psPct(r: number): string {
  if (!(r >= 1e-8 && r <= 1)) throw new Error(`a ratio in [1e-8, 1], got ${r}`);
  return `${(100 * r).toPrecision(3)}%`;
}

export interface PsReadouts {
  kind: string;
  p: string;
  m: string;
  nf: string;
  df: string;
  fwd: string;
  nb: string;
  db: string;
  bwd: string;
  nw: string;
  dw: string;
  wgrad: string;
  span: string;
  idle: string;
  share: string;
  rel: string;
  peak: string;
}

function checkSliders(ki: number, pi: number, mi: number) {
  if (PS_KINDS[ki] === undefined) throw new Error(`the schedule slider is an integer in [0, 3], got ${ki}`);
  if (PS_PS[pi] === undefined) throw new Error(`the stage slider is an integer in [0, 2], got ${pi}`);
  if (PS_MS[mi] === undefined) throw new Error(`the micro-batch slider is an integer in [0, 2], got ${mi}`);
}

/** 读数：每级前向、反向、W 各做几次、每次多久、共多久，一步用时，每级空闲，空闲占一步的比例，空闲是理想时间 3m 的几分之几，每级最多存几个 micro-batch 的激活 */
export function psReadouts(ki: number, pi: number, mi: number): PsReadouts {
  checkSliders(ki, pi, mi);
  const kind = PS_KINDS[ki];
  const p = PS_PS[pi];
  const m = PS_MS[mi];
  const runs = psSimulate(kind, p, m);
  const span = psSpan(runs);
  const busy = psBusy(runs[0]);
  const idle = span - busy;
  const count = (op: PsOp) => runs[0].filter((a) => a.op === op).length;
  const time = (op: PsOp) => runs[0].filter((a) => a.op === op).reduce((s, a) => s + (a.end - a.start), 0);
  const dur = (op: PsOp) => (count(op) === 0 ? '0' : psFrac(2 * psDur(kind, op), 2));
  return {
    kind: PS_NAMES[kind],
    p: String(p),
    m: String(m),
    nf: String(count('F')),
    df: dur('F'),
    fwd: psNum(time('F')),
    nb: String(count('B')),
    db: dur('B'),
    bwd: psNum(time('B')),
    nw: String(count('W')),
    dw: dur('W'),
    wgrad: psNum(time('W')),
    span: psNum(span),
    idle: psNum(idle),
    share: psPct(idle / span),
    rel: psFrac(2 * idle, 2 * busy),
    peak: psPeak(kind, runs).map(psNum).join('、'),
  };
}

export const PSX = {
  W: 400,
  H: 208,
  TITLE_Y: 14,
  /** 每一级的名字右对齐在这里，时间轴从 X0 起，TW 宽 */
  LANE_X: 36,
  X0: 40,
  TW: 352,
  /** p 条泳道平分 PLOT_H 高，每条比它占的高度矮 GAP */
  Y0: 22,
  PLOT_H: 128,
  GAP: 2,
  AXIS_Y: 156,
  TICK_Y: 167,
  NAME_Y: 180,
  LEGEND_Y: 200,
  /** 图例的色块：CHIP_W × CHIP_H，也接指针（每个 key 都有一块不窄于 8 的地方） */
  CHIP_W: 10,
  CHIP_H: 8,
  /** 方块里写第几个 micro-batch：每个数字按 DIGIT_W 宽算，左右再留 MB_PAD；有一块放不下时整张图都不写 */
  DIGIT_W: 5,
  MB_PAD: 2,
} as const;

const fix = (x: number) => Number(x.toFixed(2));
/** 横轴的长度：同样 p、m 时 GPipe 的一步，3m + 3(p − 1)，四种调度里最长的 */
export function psxScale(p: number, m: number): number {
  checkPM(p, m);
  return 3 * m + 3 * (p - 1);
}
/** 时刻 t 的横坐标 */
export function psxX(t: number, scale: number): number {
  if (!(Number.isFinite(scale) && scale > 0)) throw new Error(`the scale must be a positive finite number, got ${scale}`);
  if (!(t >= 0 && t <= scale)) throw new Error(`a time in [0, ${scale}], got ${t}`);
  return fix(PSX.X0 + (t / scale) * PSX.TW);
}
/** 第 r 级那条泳道的上沿和高 */
export function psxLane(p: number, r: number): { y: number; h: number } {
  checkPM(p, 1);
  if (!(Number.isInteger(r) && r >= 0 && r < p)) throw new Error(`the stage index is an integer in [0, ${p - 1}], got ${r}`);
  const pitch = PSX.PLOT_H / p;
  return { y: fix(PSX.Y0 + r * pitch), h: fix(pitch - PSX.GAP) };
}

export interface PsBlock {
  key: PsKey;
  r: number;
  x: number;
  w: number;
  y: number;
  h: number;
  /** 空闲的方块是 -1 */
  mb: number;
  chunk: number;
}
/** 每个动作一个方块，按级、再按时间的顺序 */
export function psxBlocks(runs: readonly (readonly PsRun[])[], scale: number): PsBlock[] {
  const p = runs.length;
  return runs.flatMap((lane, r) => {
    const { y, h } = psxLane(p, r);
    return lane.map((a) => {
      const x = psxX(a.start, scale);
      return { key: PS_KEY[a.op], r, x, w: fix(psxX(a.end, scale) - x), y, h, mb: a.mb, chunk: a.chunk };
    });
  });
}
/** 每一级空着的时间段（一步之内）：开头等前一级、中间等别的级、最后等这一步结束，各画一块灰的 */
export function psxIdle(runs: readonly (readonly PsRun[])[], scale: number): PsBlock[] {
  const p = runs.length;
  const span = psSpan(runs);
  return runs.flatMap((lane, r) => {
    const { y, h } = psxLane(p, r);
    const out: PsBlock[] = [];
    let at = 0;
    for (const t of [...lane.map((a): [number, number] => [a.start, a.end]), [span, span] as [number, number]]) {
      if (t[0] > at) {
        const x = psxX(at, scale);
        out.push({ key: 'idle', r, x, w: fix(psxX(t[0], scale) - x), y, h, mb: -1, chunk: 0 });
      }
      at = t[1];
    }
    return out;
  });
}
/** 方块里写不写第几个 micro-batch：最窄的一块也放得下 m − 1 的位数时才写 */
export function psxLabels(blocks: readonly PsBlock[], m: number): boolean {
  checkPM(1, m);
  const need = PSX.DIGIT_W * String(m - 1).length + PSX.MB_PAD;
  return blocks.filter((b) => b.key !== 'idle').every((b) => b.w >= need);
}
/** 刻度：一步不长于 45 时每 5 一个，不长于 69 时每 10 一个，再长每 20 一个 */
export function psxTicks(scale: number): number[] {
  if (!(Number.isFinite(scale) && scale > 0)) throw new Error(`the scale must be a positive finite number, got ${scale}`);
  const step = scale <= 45 ? 5 : scale <= 69 ? 10 : 20;
  const out: number[] = [];
  for (let t = 0; t <= scale; t += step) out.push(t);
  return out;
}
```

图是示意：$p$ 级流水线、一步 $m$ 个 micro-batch，单位时间前向 $T_F = 1$、整个反向 2（2104.04473 v5 图 3 假设反向是前向的两倍）；ZB-H1 把反向拆成 B（对输入的梯度）和 W（对权重的梯度），各 1（2401.10241 v1 §2 的 $T_F = T_B = T_W$）；交错 1F1B 每张卡两个 chunk，一个 chunk 的前向 1/2、反向 1。不计级间传激活和梯度的时间。每一级的顺序是本页的规则（第 $r$ 级从 0 数）：GPipe 先做完 $m$ 个前向再做 $m$ 个反向；1F1B 先做 $\min(m, p - r)$ 个前向，然后一个反向、一个前向交替（`torch` 2.12.0 和 2.15.0 的 `Schedule1F1B` 也是这样，Task 2 的 pytest 核对）；交错 1F1B 先做 $\min(vm, 2(p - r - 1) + (v - 1)p)$ 个 chunk 的前向，然后一个前向、一个反向交替，前向每 $p$ 个 micro-batch 换一个 chunk，反向的 chunk 倒过来，要 $m$ 是 $p$ 的倍数（2104.04473 v5 §2.2.2）；ZB-H1 按 1F1B 的顺序做 F 和 B，第 $r$ 级攒着的 W 多于 $r$ 个时做最早的那个，要 $m \ge p$。模拟时一个动作等这一级上一个动作做完、它依赖的动作也做完才开始（F 等前一段同一个 micro-batch 的 F，B 等自己的 F 和后一段的 B，W 等自己的 B；交错时 chunk $c$ 在第 $r$ 级的那一段是整条流水线的第 $cp + r$ 段），时间都是 1/2 的整数倍，加减是精确的。三个滑块的每个设定 $m \ge p$、$m$ 是 $p$ 的倍数，交错和 ZB-H1 的条件都满足。单元测试在 $p = 1$ 到 8、$m = 1$ 到 40 上核对每个顺序每个动作恰好一次、热身个数、每个动作都在它能开始的最早时刻开始、每级空闲和最多存几个的闭式（GPipe 和 1F1B 每级空 $3(p - 1)$，交错 $3(p - 1)/v$，ZB-H1 $p - 1$；最多存 $m$、$\min(m, p - r)$、$\min(vm, vp + p - 1 - 2r)/v$、$p$），在 36 种设定上逐个钉住读数，离四舍五入的中点最近的是 $7/39 = 17.948\ldots\%$，差末位的 1/78。Task 2 的 pytest 用 Python 孪生把读数和本文件、单元测试里的 `TABLE` 逐个对上。

- [ ] **Step 4: 组件**

新建 `src/components/viz/PipelineExplorer.tsx`：

```tsx
import { PS_INIT, PS_KINDS, PS_MS, PS_NAMES, PS_PS, PSX, psReadouts, psSimulate, psxBlocks, psxIdle, psxLabels, psxLane, psxScale, psxTicks, psxX, type PsKey } from '../../lib/pipeline-schedule';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

/** 图例：每个 key 一对（色块和名字），色块的左端；ZB-H1 多一对 W，反向那一对的名字也不一样 */
const LEGEND: Record<'plain' | 'zb', readonly (readonly [PsKey, number, string])[]> = {
  plain: [
    ['fwd', 4, '前向 F'],
    ['bwd', 64, '反向（B 和 W 一起）'],
    ['idle', 190, '空闲'],
  ],
  zb: [
    ['fwd', 4, '前向 F'],
    ['bwd', 60, 'B（对输入的梯度）'],
    ['wgrad', 172, 'W（对权重的梯度）'],
    ['idle', 290, '空闲'],
  ],
};
const BWD_ROW = { plain: '反向（B 和 W 一起）', zb: 'B（对输入的梯度）' } as const;
const REL = { gpipe: '(p − 1)/m', '1f1b': '(p − 1)/m', inter: '(p − 1)/(vm)', zbh1: '(p − 1)/(3m)' } as const;

/**
 * p 条泳道，每条是一级（一张卡），横轴是时间，长度按同样 p、m 时 GPipe 的一步（psxScale）画；每个动作一个方块，空着的时间画成灰的方块。
 * 联动 key：fwd（前向）、bwd（反向，ZB-H1 里是 B）、wgrad（ZB-H1 的 W）、idle（空闲），各是那一类的全部方块、m = 8 时方块里的数字、图例里它的色块和一行读数；最后一行读数没有 key。
 * 方块和图例的色块自己接指针，只接它的内部（pointer-events: fill），描边不算，所以接指针的地方就是看得见的那一块；窄的方块也可以指着图例里它的色块（10 × 8）。
 * 图例的名字不接指针，点亮别的 key 时变淡。
 */
export function PipelinePlot({ ki, pi, mi }: { ki: number; pi: number; mi: number }) {
  const rd = psReadouts(ki, pi, mi);
  const kind = PS_KINDS[ki];
  const p = PS_PS[pi];
  const m = PS_MS[mi];
  const runs = psSimulate(kind, p, m);
  const scale = psxScale(p, m);
  const blocks = psxBlocks(runs, scale);
  const idle = psxIdle(runs, scale);
  const labels = psxLabels(blocks, m);
  const legend = LEGEND[kind === 'zbh1' ? 'zb' : 'plain'];
  return (
    <div className="psx" data-kind={kind} data-p={p} data-m={m}>
      <Board
        width={PSX.W}
        height={PSX.H}
        label={`${rd.kind}，p = ${p}、m = ${m}：一步用时 ${rd.span}，每级空闲 ${rd.idle}，占一步的 ${rd.share}，是理想时间 3m 的 ${rd.rel}；每级最多同时存 ${rd.peak}\u00a0个 micro-batch 的激活`}
      >
        <text className="psx__title" x={4} y={PSX.TITLE_Y}>
          {`每一级在一步里做什么（${rd.kind}，横轴是时间）`}
        </text>
        {runs.map((_, r) => {
          const { y, h } = psxLane(p, r);
          return (
            <text key={r} className="psx__lane" x={PSX.LANE_X} y={Number((y + h / 2 + 3).toFixed(2))} textAnchor="end">
              {`第 ${r} 级`}
            </text>
          );
        })}
        {legend.map(([k, lx]) => (
          <g key={k} className={`psx__set psx__set--${k}`} data-hl={k}>
            {(k === 'idle' ? idle : blocks.filter((b) => b.key === k)).map((b) => (
              <rect key={`${b.r} ${b.x}`} className={`psx__act psx__act--${k}${b.chunk === 1 ? ' psx__act--c1' : ''}`} x={b.x} y={b.y} width={b.w} height={b.h} />
            ))}
            {labels && k !== 'idle'
              ? blocks
                  .filter((b) => b.key === k)
                  .map((b) => (
                    <text key={`t${b.r} ${b.x}`} className="psx__mb" x={Number((b.x + b.w / 2).toFixed(2))} y={Number((b.y + b.h / 2 + 3).toFixed(2))} textAnchor="middle">
                      {b.mb}
                    </text>
                  ))
              : null}
            <rect className={`psx__chip psx__act--${k}`} x={lx} y={PSX.LEGEND_Y - PSX.CHIP_H} width={PSX.CHIP_W} height={PSX.CHIP_H} />
          </g>
        ))}
        <line className="psx__axis" x1={PSX.X0} y1={PSX.AXIS_Y} x2={psxX(scale, scale)} y2={PSX.AXIS_Y} />
        {psxTicks(scale).map((t) => (
          <g key={t}>
            <line className="psx__axis" x1={psxX(t, scale)} y1={PSX.AXIS_Y} x2={psxX(t, scale)} y2={PSX.AXIS_Y + 3} />
            <text className="psx__tick" x={psxX(t, scale)} y={PSX.TICK_Y} textAnchor="middle">
              {t}
            </text>
          </g>
        ))}
        <text className="psx__tick" x={psxX(scale / 2, scale)} y={PSX.NAME_Y} textAnchor="middle">
          时间（前向 T_F = 1，示意）
        </text>
        <g className="psx__key">
          {legend.map(([k, lx, name]) => (
            <text key={k} className={`psx__name psx__pair--${k}`} x={lx + PSX.CHIP_W + 4} y={PSX.LEGEND_Y}>
              {name}
            </text>
          ))}
        </g>
      </Board>
      <div className="psx__read">
        <p className="psx__row-read" data-hl="fwd">
          {`前向 F：每级 ${rd.nf} 次、每次 ${rd.df}，共 `}
          <b data-v="fwd">{rd.fwd}</b>
        </p>
        <p className="psx__row-read" data-hl="bwd">
          {`${BWD_ROW[kind === 'zbh1' ? 'zb' : 'plain']}：每级 ${rd.nb} 次、每次 ${rd.db}，共 `}
          <b data-v="bwd">{rd.bwd}</b>
        </p>
        {kind === 'zbh1' ? (
          <p className="psx__row-read" data-hl="wgrad">
            {`W（对权重的梯度）：每级 ${rd.nw} 次、每次 ${rd.dw}，共 `}
            <b data-v="wgrad">{rd.wgrad}</b>
          </p>
        ) : null}
        <p className="psx__row-read" data-hl="idle">
          {'每级空闲（气泡）'}
          <b data-v="idle">{rd.idle}</b>
          {'，占一步的 '}
          <b data-v="share">{rd.share}</b>
          {'，是理想时间 3m 的 '}
          <b data-v="rel">{rd.rel}</b>
          {`，就是 ${REL[kind]}`}
        </p>
        <p className="psx__row-read">
          {'一步用时 '}
          <b data-v="span">{rd.span}</b>
          {'；每级最多同时存 '}
          <b data-v="peak">{rd.peak}</b>
          {kind === 'inter' ? '\u00a0个 micro-batch 的激活（一个 chunk 的算 1/2 个）' : '\u00a0个 micro-batch 的激活'}
        </p>
      </div>
    </div>
  );
}

/** 三个滑块：调度、级数、micro-batch 数，都按档的序号；导出给单元测试核对 */
export const PS_PARAMS = [
  { key: 'k', label: '调度', min: 0, max: PS_KINDS.length - 1, initial: PS_INIT.k, format: (v: number) => PS_NAMES[PS_KINDS[v]] },
  { key: 'p', label: '流水线级数 p', min: 0, max: PS_PS.length - 1, initial: PS_INIT.p, format: (v: number) => String(PS_PS[v]) },
  { key: 'm', label: 'micro-batch 数 m', min: 0, max: PS_MS.length - 1, initial: PS_INIT.m, format: (v: number) => String(PS_MS[v]) },
];

export default function PipelineExplorer() {
  return (
    <Explorable label="流水线的四种调度：拖动调度、级数 p 和 micro-batch 数 m，看每一级什么时候空着、最多同时存几个 micro-batch 的激活" params={PS_PARAMS}>
      {({ k, p, m }) => (
        <>
          <PipelinePlot ki={k} pi={p} mi={m} />
          <p className="psx__note">
            示意：每一行是一级（一张卡），横轴是时间。前向 T_F = 1，整个反向 2（2104.04473 v5 图 3 假设反向是前向的两倍）；ZB-H1 把反向拆成 B（对输入的梯度）和 W（对权重的梯度），各 1（2401.10241 v1 §2 假设 T_F = T_B = T_W）；交错 1F1B 每张卡两个 chunk，每个 chunk 的前向 1/2、反向 1，第二个 chunk 画得浅一些。不计级间传激活和梯度的时间。每一级按本页的规则排顺序，一个动作等它依赖的动作做完才开始，图里的数都按这些设定精确算出。横轴按同样 p、m 时 GPipe 的一步画，短的调度右边空着。m = 8 时 GPipe、1F1B 和 ZB-H1 的方块里写着第几个 micro-batch（从 0 数），交错的方块太窄，不写。窄的方块也可以指着图例里它的色块。
          </p>
        </>
      )}
    </Explorable>
  );
}
```

每一级一条泳道，横轴按同样 $p$、$m$ 时 GPipe 的一步画（四种里最长的，短的调度右边空着），每个动作一个方块，空着的时间是灰的方块。方块和图例的色块自己接指针，只接内部（`pointer-events: fill`），描边不算，所以指针下点亮的 key 总是看得见的那一块自己的；最窄的方块是交错、$p = 8$、$m = 32$ 时的前向，1.5 宽（1280 下 2.64px，390 下 1.10px），每个 key 在图例里都有一块 10 × 8 的色块可以指。方块不再叠透明的接指针形状：$p = 8$、$m = 32$ 时交错的一张图有一千多个方块（每级 128 个动作），叠一层就翻倍。$m = 8$ 时每个方块里写第几个 micro-batch（最窄的一块也放得下时才写，$m = 8$ 时交错的不写）。

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/pipeline-schedule.test.tsx`
Expected：`Tests  19 passed (19)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾（15a 的 `amx__` 一节后面）追加（前面空一行）：

```css
/* ---------- PipelineExplorer（pipeline-parallel 的 Explorable；调度、模拟和几何在 src/lib/pipeline-schedule.ts） ---------- */
/* p 条泳道，每条是一级；方块的颜色：前向主色、反向（ZB-H1 里是 B）绿、W 紫、空闲淡灰；交错时第二个 chunk 的方块淡一些 */
/* 方块和图例的色块自己接指针，只接内部（pointer-events: fill），描边不算，所以接指针的地方就是看得见的那一块；点亮时描 1.5px 的 --link-hl */
/* 图例的名字不接指针，点亮别的 key 时变淡 */
.viz-svg .psx__title, .viz-svg .psx__lane, .viz-svg .psx__name { font-family: var(--font-sans); font-size: 10px; fill: var(--text); }
.viz-svg .psx__lane { font-size: 9px; fill: var(--text-2); }
.viz-svg .psx__tick { font-family: var(--font-sans); font-size: 9px; fill: var(--text-2); }
.viz-svg .psx__mb { font-family: var(--font-sans); font-size: 8px; fill: var(--surface); }
.viz-svg .psx__title, .viz-svg .psx__lane, .viz-svg .psx__name, .viz-svg .psx__tick, .viz-svg .psx__mb, .viz-svg .psx__axis { pointer-events: none; }
.psx__axis { stroke: var(--border); stroke-width: 1; }
.psx__act, .psx__chip { stroke: var(--surface); stroke-width: 0.5; }
.psx__act--fwd { fill: var(--accent); }
.psx__act--bwd { fill: var(--ok); }
.psx__act--wgrad { fill: var(--viz-latent); }
.psx__act--idle { fill: var(--viz-muted); fill-opacity: 0.3; }
.psx__act--c1 { fill-opacity: 0.55; }
.viz-svg .psx__act, .viz-svg .psx__chip { pointer-events: fill; }
.viz-svg [data-hl-on] .psx__act, .viz-svg [data-hl-on] .psx__chip { stroke: var(--link-hl); stroke-width: 1.5px; }
.psx__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.psx__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.psx__read b { color: var(--accent); white-space: nowrap; }
.psx__row-read[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
html[data-hl-active]:not(:has(.psx__set--fwd[data-hl-on])) .viz-svg .psx__pair--fwd { opacity: 0.25; }
html[data-hl-active]:not(:has(.psx__set--bwd[data-hl-on])) .viz-svg .psx__pair--bwd { opacity: 0.25; }
html[data-hl-active]:not(:has(.psx__set--wgrad[data-hl-on])) .viz-svg .psx__pair--wgrad { opacity: 0.25; }
html[data-hl-active]:not(:has(.psx__set--idle[data-hl-on])) .viz-svg .psx__pair--idle { opacity: 0.25; }
.psx__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
/* 调度的取值「交错 1F1B（v = 2）」约 10em 宽，比默认的 4.5em 宽；只给第一个滑块，另外两个照旧（两列时 m 的名字和轨道才放得下） */
.viz-explorable:has(.psx) .viz-slider:first-child { grid-template-columns: auto minmax(100px, 1fr) 10.5em; }
@media (max-width: 600px) {
  .viz-explorable:has(.psx) .viz-slider:first-child { grid-template-columns: minmax(0, 1fr) auto; }
}
```

颜色：前向 `--accent`，反向（ZB-H1 里是 B）`--ok`，W `--viz-latent`，空闲 `--viz-muted` 的 0.3；交错时第二个 chunk 的方块 `fill-opacity: 0.55`。都不用 `--warn`，所以点亮时的 `--link-hl` 和每一种平时的颜色都不一样。点亮的方块和色块描 1.5px 的 `--link-hl`，这条规则带 `.viz-svg [data-hl-on]` 前缀，比全局的 `rect` 规则（2.5px）更具体。图例的名字不接指针，点亮别的 key 时变淡。调度那个滑块的取值一列 10.5em（「交错 1F1B（v = 2）」约 10em 宽，默认的 4.5em 放不下，会换行；另外两个滑块照旧，两列时 m 的名字和 100px 的轨道才放得下），600px 以下照全站的写法回到名字和取值一行、滑块一行；ZB-H1 的图例有四对，色块在 4、60、172、290，每个名字的右端和下一块色块之间都留着空（Task 2 的 E2E 查名字不压色块）。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/pipeline-schedule.test.tsx`，看到失败后恢复（先 `cp <文件> .superpowers/sdd/15b-logs/bak/<文件名>.bak`，看完 `cp` 回来，再 `cmp` 确认一样）。第 1 到 66 条改 `src/lib/pipeline-schedule.ts`，第 67 到 85 条改 `src/components/viz/PipelineExplorer.tsx`：

`src/lib/pipeline-schedule.ts`：

1. `const warm = Math.min(m, p - r);` 改成 `const warm = Math.min(m, p - r - 1);`（1F1B 的热身少一个）：`10 failed`
2. `const warm = Math.min(m, p - r);` 改成 `const warm = Math.min(m, p - r + 1);`（1F1B 的热身多一个）：`6 failed`
3. `const warm = Math.min(m, p - r);` 改成 `const warm = Math.min(m, p);`（每一级热身一样多）：`9 failed`
4. `const warm = Math.min(total, 2 * (p - r - 1) + (v - 1) * p);` 改成 `const warm = Math.min(total, 2 * (p - r - 1));`（交错的热身少了 (v − 1)p）：`10 failed`
5. `const warm = Math.min(total, 2 * (p - r - 1) + (v - 1) * p);` 改成 `const warm = Math.min(total, (p - r - 1) + (v - 1) * p);`（交错的热身每隔一级只多一个）：`5 failed`
6. `const fwd = (i: number) => add('F', Math.floor(i / (p * v)) * p + (i % p), Math.floor((i % (p * v)) / p));` 改成 `const fwd = (i: number) => add('F', Math.floor(i / v), i % v);`（交错的前向每个 micro-batch 换 chunk）：`9 failed`
7. `const bwd = (i: number) => add('B', Math.floor(i / (p * v)) * p + (i % p), v - 1 - Math.floor((i % (p * v)) / p));` 改成 `const bwd = (i: number) => add('B', Math.floor(i / (p * v)) * p + (i % p), Math.floor((i % (p * v)) / p));`（交错的反向 chunk 没倒过来）：`9 failed`
8. `if (kind === 'inter' && m % p !== 0) throw` 改成 `if (kind === 'inter' && m < p) throw`（不查 m 是不是 p 的倍数）：`1 failed`
9. `if (kind === 'zbh1' && m < p) throw` 改成 `if (kind === 'zbh1' && m < 1) throw`（不查 ZB-H1 的 m ≥ p）：`1 failed`
10. `if (f < total) fwd(f++);\n        bwd(b);` 改成 `bwd(b);\n        if (f < total) fwd(f++);`（交错的稳态先反向后前向）：`10 failed`
11. `if (pending.length > r) add('W', pending.shift() as number);` 改成 `if (pending.length > 0) add('W', pending.shift() as number);`（ZB-H1 每级都马上做 W）：`4 failed`
12. `if (pending.length > r) add('W', pending.shift() as number);` 改成 `if (pending.length > r) add('W', pending.pop() as number);`（ZB-H1 先做最晚的 W）：`1 failed`
13. `        add('B', b);\n        if (kind === 'zbh1') {\n          pending.push(b);\n          if (pending.length > r) add('W', pending.shift() as number);\n        }` 改成 `        if (kind === 'zbh1') {\n          pending.push(b);\n          if (pending.length > r) add('W', pending.shift() as number);\n        }\n        add('B', b);`（W 排在它的 B 前面）：`10 failed`
14. `for (const j of pending) add('W', j);` 改成 ``（最后攒着的 W 丢了）：`4 failed`
15. `for (let j = 0; j < m; j++) add('B', j);` 改成 `for (let j = m - 1; j >= 0; j--) add('B', j);`（GPipe 的反向倒着做）：`1 failed`
16. `  return op === 'F' ? 1 : 2;` 改成 `  return op === 'F' ? 1 : 1;`（整个反向和前向一样长）：`6 failed`
17. `if (kind === 'inter') return op === 'F' ? 1 / 2 : 1;` 改成 `if (kind === 'inter') return op === 'F' ? 1 : 2;`（交错时 chunk 没有变短（丢了 v））：`7 failed`
18. `  if (kind === 'zbh1') return 1;` 改成 `  if (kind === 'zbh1') return op === 'B' ? 2 : 1;`（ZB-H1 的 B 没拆（还是整个反向））：`7 failed`
19. `if (op === 'W' && kind !== 'zbh1') throw` 改成 `if (op === 'W' && kind === 'gpipe') throw`（只在 GPipe 里拒绝 W）：`1 failed`
20. `if (op !== 'F' && op !== 'B' && op !== 'W') throw` 改成 `if (op !== 'F' && op !== 'B') throw`（W 也当成不认识的动作）：`9 failed`
21. `if (a.op === 'F' && k > 0) deps.push(id('F', a.mb, k - 1));` 改成 ``（后一级的前向不等前一级）：`7 failed`
22. `        deps.push(id('F', a.mb, k));\n` 改成 ``（反向不等自己的前向）：`1 failed`
23. `if (k < p * v - 1) deps.push(id('B', a.mb, k + 1));` 改成 `if (k < p - 1) deps.push(id('B', a.mb, k + 1));`（交错时最后一级第一个 chunk 的反向不等第二个 chunk）：`1 failed`
24. `if (a.op === 'W') deps.push(id('B', a.mb, k));` 改成 ``（W 不等它的 B）：`1 failed`
25. `const k = a.chunk * p + r;` 改成 `const k = a.chunk + r;`（交错时段的位置算错）：`8 failed`
26. `const start = Math.max(free[r], ...deps.map((d) => done.get(d) as number));` 改成 `const start = Math.max(0, ...deps.map((d) => done.get(d) as number));`（一级上的动作可以重叠）：`9 failed`
27. `if (!moved) throw new Error('the schedule deadlocks: no stage can start its next action');` 改成 `if (!moved) break;`（卡住时不报错）：`1 failed`
28. `if (order.length !== p) throw` 改成 `if (order.length < p) throw`（顺序的级数多了也收）：`1 failed`
29. `return Math.max(...runs.flat().map((a) => a.end));` 改成 `return Math.max(...runs.slice(0, -1).flat().map((a) => a.end));`（一步用时没算最后一级的冷却）：`1 failed`
30. `return Math.max(...runs.flat().map((a) => a.end));` 改成 `return Math.max(...runs[0].map((a) => a.end));`（一步用时只看第一级）：`1 failed`
31. `const free: PsOp = kind === 'zbh1' ? 'W' : 'B';` 改成 `const free: PsOp = 'B';`（ZB-H1 在 B 做完时就放掉激活）：`3 failed`
32. `if (a.op === free) ev.push([a.end, -1]);` 改成 `if (a.op !== 'F') ev.push([a.end, -1]);`（ZB-H1 的 B 和 W 各放一次激活）：`3 failed`
33. `ev.sort((x, y) => x[0] - y[0] || x[1] - y[1]);` 改成 `ev.sort((x, y) => x[0] - y[0] || y[1] - x[1]);`（同一时刻先加后减）：`3 failed`
34. `    return most / v;` 改成 `    return most;`（交错的峰值没除以 v）：`3 failed`
35. `if (!(Number.isFinite(x) && x >= 0 && Number.isInteger(2 * x))) throw` 改成 `if (!(Number.isFinite(x) && x >= 0)) throw`（时间不查是不是 1/2 的倍数）：`1 failed`
36. `return den / g === 1 ? String(num / g) : `${num / g}/${den / g}`;` 改成 `return `${num / g}/${den / g}`;`（分母是 1 时也写分母）：`3 failed`
37. `return den / g === 1 ? String(num / g) : `${num / g}/${den / g}`;` 改成 `return den / g === 1 ? String(num / g) : `${num}/${den}`;`（不约分）：`4 failed`
38. `if (!(Number.isInteger(num) && num >= 0)) throw` 改成 `if (!(Number.isInteger(num) && num > 0)) throw`（分子 0 也拒绝）：`1 failed`
39. `if (!(r >= 1e-8 && r <= 1)) throw` 改成 `if (!(r >= 1e-8 && r < 1)) throw`（比例 1 被拒绝）：`1 failed`
40. `return `${(100 * r).toPrecision(3)}%`;` 改成 `return `${(100 * r).toPrecision(4)}%`;`（四位有效数字）：`4 failed`
41. `share: psPct(idle / span),` 改成 `share: psPct(idle / (3 * m)),`（占一步的比例除成理想时间）：`3 failed`
42. `rel: psFrac(2 * idle, 2 * busy),` 改成 `rel: psFrac(2 * idle, 2 * span),`（和理想时间的比除成一步用时）：`3 failed`
43. `const idle = span - busy;` 改成 `const idle = span - busy - psDur(kind, 'F');`（空闲少算了一个前向）：`4 failed`
44. `peak: psPeak(kind, runs).map(psNum).join('、'),` 改成 `peak: psPeak(kind, runs).map(psNum).reverse().join('、'),`（峰值的级倒过来（两级的行换了））：`2 failed`
45. `const dur = (op: PsOp) => (count(op) === 0 ? '0' : psFrac(2 * psDur(kind, op), 2));` 改成 `const dur = (op: PsOp) => (count(op) === 0 ? '0' : psFrac(psDur(kind, op), 1));`（每次多久不约分 1/2）：`5 failed`
46. `if (PS_KINDS[ki] === undefined) throw` 改成 `if (ki > 3) throw`（调度的滑块不查负数和小数）：`1 failed`
47. `if (PS_PS[pi] === undefined) throw` 改成 `if (pi > 2) throw`（级数的滑块不查负数和小数）：`1 failed`
48. `if (PS_MS[mi] === undefined) throw` 改成 `if (mi > 2) throw`（micro-batch 的滑块不查负数和小数）：`1 failed`
49. `if (!PS_KINDS.includes(kind)) throw` 改成 `if (kind === undefined) throw`（不认识的调度也收）：`3 failed`
50. `if (!(Number.isInteger(p) && p > 0)) throw` 改成 `if (!(p > 0)) throw`（级数不查整数）：`2 failed`
51. `if (!(Number.isInteger(m) && m > 0)) throw` 改成 `if (!(m > 0)) throw`（micro-batch 数不查整数）：`1 failed`
52. `export const PS_INIT = { k: 0, p: 1, m: 0 } as const;` 改成 `export const PS_INIT = { k: 0, p: 2, m: 0 } as const;`（初值换成 p = 8）：`3 failed`
53. `inter: '交错 1F1B（v = 2）'` 改成 `inter: '交错 1F1B'`（调度的名字少了 v = 2）：`4 failed`
54. `  return 3 * m + 3 * (p - 1);` 改成 `  return 3 * m + 3 * p;`（横轴多了一格）：`3 failed`
55. `return fix(PSX.X0 + (t / scale) * PSX.TW);` 改成 `return fix(PSX.X0 + (t / scale) * PSX.TW + 0.5);`（方块往右挪了半格）：`4 failed`
56. `if (!(t >= 0 && t <= scale)) throw` 改成 `if (!(t >= 0)) throw`（时刻不查上限）：`1 failed`
57. `return { y: fix(PSX.Y0 + r * pitch), h: fix(pitch - PSX.GAP) };` 改成 `return { y: fix(PSX.Y0 + (p - 1 - r) * pitch), h: fix(pitch - PSX.GAP) };`（泳道从下往上排（各级的行换了））：`2 failed`
58. `return { y: fix(PSX.Y0 + r * pitch), h: fix(pitch - PSX.GAP) };` 改成 `return { y: fix(PSX.Y0 + r * pitch), h: fix(pitch) };`（泳道之间没有空隙）：`2 failed`
59. `if (!(Number.isInteger(r) && r >= 0 && r < p)) throw` 改成 `if (!(r >= 0 && r < p)) throw`（第几级不查整数）：`1 failed`
60. `if (t[0] > at) {` 改成 `if (t[0] >= at) {`（画出宽 0 的空闲方块）：`2 failed`
61. `[span, span] as [number, number]]) {` 改成 `[span - 1, span] as [number, number]]) {`（最后等这一步结束的空闲少画一格）：`1 failed`
62. `const need = PSX.DIGIT_W * String(m - 1).length + PSX.MB_PAD;` 改成 `const need = PSX.DIGIT_W * String(m).length + PSX.MB_PAD;`（按 m 的位数算（m = 8 时还是一位，m = 16 时两位））：`1 failed`
63. `return blocks.filter((b) => b.key !== 'idle').every((b) => b.w >= need);` 改成 `return blocks.every((b) => b.w >= need);`（空闲的方块也算进写不写数字）：`1 failed`
64. `return blocks.filter((b) => b.key !== 'idle').every((b) => b.w >= need);` 改成 `return blocks.filter((b) => b.key !== 'idle').some((b) => b.w >= need);`（有一块放得下就写）：`2 failed`
65. `const step = scale <= 45 ? 5 : scale <= 69 ? 10 : 20;` 改成 `const step = scale < 45 ? 5 : scale <= 69 ? 10 : 20;`（45 时刻度换成每 10 一个）：`1 failed`
66. `export const PS_KEY: Record<PsOp, PsKey> = { F: 'fwd', B: 'bwd', W: 'wgrad' };` 改成 `export const PS_KEY: Record<PsOp, PsKey> = { F: 'bwd', B: 'fwd', W: 'wgrad' };`（前向和反向的 key 换了）：`3 failed`
`src/components/viz/PipelineExplorer.tsx`：

67. `    ['bwd', 64, '反向（B 和 W 一起）'],\n    ['idle', 190, '空闲'],` 改成 `    ['idle', 64, '空闲'],\n    ['bwd', 190, '反向（B 和 W 一起）'],`（图例的两对换了）：`2 failed`
68. `    ['wgrad', 172, 'W（对权重的梯度）'],` 改成 `    ['wgrad', 172, 'W（对输入的梯度）'],`（W 的名字写错）：`1 failed`
69. `const REL = { gpipe: '(p − 1)/m', '1f1b': '(p − 1)/m', inter: '(p − 1)/(vm)', zbh1: '(p − 1)/(3m)' } as const;` 改成 `const REL = { gpipe: '(p − 1)/m', '1f1b': '(p − 1)/m', inter: '(p − 1)/m', zbh1: '(p − 1)/(3m)' } as const;`（交错的公式丢了 v）：`1 failed`
70. `const BWD_ROW = { plain: '反向（B 和 W 一起）', zb: 'B（对输入的梯度）' } as const;` 改成 `const BWD_ROW = { plain: 'B（对输入的梯度）', zb: '反向（B 和 W 一起）' } as const;`（反向那一行的名字换了）：`1 failed`
71. `<b data-v="share">{rd.share}</b>` 改成 `<b data-v="share">{rd.rel}</b>`（比例和分数的读数换了）：`2 failed`
72. `<p className="psx__row-read" data-hl="idle">` 改成 `<p className="psx__row-read" data-hl="bwd">`（空闲那一行的 key 换了）：`1 failed`
73. `{kind === 'zbh1' ? (\n          <p className="psx__row-read" data-hl="wgrad">` 改成 `{kind !== 'gpipe' ? (\n          <p className="psx__row-read" data-hl="wgrad">`（W 那一行在 1F1B 和交错里也画）：`2 failed`
74. `<div className="psx" data-kind={kind} data-p={p} data-m={m}>` 改成 `<div className="psx" data-kind={kind} data-p={p} data-m={PS_MS[0]}>`（外框的 data-m 不随滑块变）：`2 failed`
75. `label={`${rd.kind}，p = ${p}、m = ${m}：一步用时 ${rd.span}，` 改成 `label={`${rd.kind}，p = ${p}、m = ${m}：一步用时 ${psxScale(p, m)}，`（读屏说明写的是 GPipe 的一步）：`1 failed`
76. `每级最多同时存 ${rd.peak}\u00a0个 micro-batch 的激活`}` 改成 `每级最多同时存 ${rd.peak} 个 micro-batch 的激活`}`（读屏说明少了不断行的空格）：`2 failed`
77. `{kind === 'inter' ? '\u00a0个 micro-batch 的激活（一个 chunk 的算 1/2 个）' : '\u00a0个 micro-batch 的激活'}` 改成 `{kind === 'inter' ? ' 个 micro-batch 的激活（一个 chunk 的算 1/2 个）' : '\u00a0个 micro-batch 的激活'}`（交错那一行少了不断行的空格）：`1 failed`
78. `className={`psx__act psx__act--${k}${b.chunk === 1 ? ' psx__act--c1' : ''}`}` 改成 `className={`psx__act psx__act--${k}`}`（第二个 chunk 不画浅）：`2 failed`
79. `{labels && k !== 'idle'` 改成 `{k !== 'idle'`（放不下也写数字）：`2 failed`
80. `y={PSX.LEGEND_Y - PSX.CHIP_H} width={PSX.CHIP_W} height={PSX.CHIP_H} />` 改成 `y={PSX.LEGEND_Y - PSX.CHIP_H} width={6} height={PSX.CHIP_H} />`（图例的色块窄于 8）：`2 failed`
81. `<text key={k} className={`psx__name psx__pair--${k}`} x={lx + PSX.CHIP_W + 4} y={PSX.LEGEND_Y}>` 改成 `<text key={k} className="psx__name" x={lx + PSX.CHIP_W + 4} y={PSX.LEGEND_Y}>`（图例的名字没有 pair 类（点亮别的 key 时不变淡））：`1 failed`
82. `{ key: 'p', label: '流水线级数 p',` 改成 `{ key: 'p', label: '级数 p',`（滑块的名字改了）：`2 failed`
83. `format: (v: number) => PS_NAMES[PS_KINDS[v]] },` 改成 `format: (v: number) => PS_KINDS[v] },`（调度滑块显示内部的名字）：`2 failed`
84. `时间（前向 T_F = 1，示意）` 改成 `时间（示意）`（轴的名字少了单位）：`1 failed`
85. `第二个 chunk 画得浅一些。不计级间传激活和梯度的时间。` 改成 `第二个 chunk 画得浅一些。`（说明少了不计传输时间）：`1 failed`

lib 的几条是 brief 点名的几种错：1F1B 的热身差一个或每一级一样多、交错的热身和 chunk 的顺序、交错丢了 $v$ 或不查 $m$ 是不是 $p$ 的倍数、反向排在前向前面、后一级的前向不等前一级、ZB-H1 的 W 排在 B 前面或 B、W 不拆、一步用时只算第一级（漏了最后一级的收尾）、两级的泳道对调；还有每个读数的写法和键、守卫（两侧都钉了值，改了错误信息也要失败）、几何。组件的几条是图例的两对对调、名字、key 挂错、读数行对调、读屏说明和 `data-*` 不跟着设定变、滑块的名字和取值、不换行的空格、说明里的设定。接指针和点亮的 CSS 规则由 Task 2 的 E2E 核对。

- [ ] **Step 8: README**

`README.md`，组件清单里 `AbsPosExplorer` 那一条的前面，加本任务的图：

原文：

```yaml
  - `AbsPosExplorer`（absolute-position 的 Explorable，
```

改成：

```yaml
  - `PipelineExplorer`（pipeline-parallel 的 Explorable，`client:visible`）：示意，p 级流水线、一步 m 个 micro-batch 时四种调度下每一级（每张卡）在一步里什么时候做什么。p 条泳道平分 128 高，横轴是时间，长度按同样 p、m 时 GPipe 的一步 3m + 3(p − 1) 画（四种里最长的，短的调度右边空着），每个动作一个方块，空着的时间画成灰的方块；前向 T_F = 1、整个反向 2（2104.04473 v5 图 3 的假设），ZB-H1 把反向拆成 B（对输入的梯度）和 W（对权重的梯度）各 1（2401.10241 v1 §2 的 T_F = T_B = T_W），交错 1F1B 每张卡两个 chunk、每个 chunk 的前向 1/2、反向 1（第二个 chunk 的方块淡一些），不计级间传激活和梯度的时间；方块里写第几个 micro-batch（从 0 数），最窄的方块放不下 m − 1 的位数（每位 5 宽，再加 2）时整张图都不写，所以只有 m = 8 时的 GPipe、1F1B、ZB-H1 写。每一级的顺序是本页的规则（r 从 0 数）：GPipe 先做完 m 个前向再做 m 个反向；1F1B 先做 min(m, p − r) 个前向，然后反向、前向交替；交错的先做 min(vm, 2(p − r − 1) + (v − 1)p) 个 chunk 的前向，然后前向、反向交替，前向每 p 个 micro-batch 换一个 chunk、反向的 chunk 倒过来（要求 m 是 p 的倍数）；ZB-H1 按 1F1B 的顺序做 F 和 B，第 r 级攒着的 W 多于 r 个时做最早的那个（要求 m ≥ p）。模拟时每个动作等这一级上一个动作和它依赖的动作做完才开始（F 等前一段的 F，B 等自己的 F 和后一段的 B，W 等自己的 B），时间都是 1/2 的整数倍，精确。三个滑块是「调度」（GPipe、1F1B、交错 1F1B（v = 2）、ZB-H1，初值 GPipe）、「流水线级数 p」（2、4、8，初值 4）和「micro-batch 数 m」（8、16、32，初值 8）。读数：每级前向、反向（ZB-H1 是 B 和 W）各几次、每次多久、共多久，每级空闲（气泡）、它占一步的比例（三位有效数字）、它是理想时间 3m 的几分之几（约分的分数，后面写上 (p − 1)/m、(p − 1)/(vm) 或 (p − 1)/(3m)），一步用时，每级最多同时存几个 micro-batch 的激活（前向开始时加一、反向做完时减一，ZB-H1 是 W 做完时减，同一时刻先减后加，交错的再除以 v）。单元测试把 4 × 3 × 3 种设定的读数逐个钉住；在 p = 1 到 8、m = 1 到 40 的有效设定上核对每级空闲都是 3(p − 1)（GPipe、1F1B）、3(p − 1)/v（交错）、p − 1（ZB-H1，是 1F1B 的三分之一），每级最多存的个数是 m、min(m, p − r)、min(vm, 2(p − r − 1) + (v − 1)p + 1)/v、p（交错在 m ≥ 2p 时第一级是 p + (p − 1)/v），1F1B、ZB-H1 和交错的热身个数，ZB-H1 去掉 W 就是 1F1B 的顺序；在 p = 1、2、3、4、8 和 m = 1、2、3、4、5、8、16 的有效设定上核对每个动作都在这一级空下来、它依赖的动作做完时开始；排错的顺序（反向排到自己的前向前面、W 排到它的 B 前面）会卡住并报错。占一步的比例离四舍五入的中点都在末位的 0.01 以外（最近的是 p = 8、m = 32 的 GPipe，7/39 = 17.948…%，差末位的 1/78）。默认（GPipe、p = 4、m = 8）一步 33，每级空闲 9，占 27.3%，是理想时间的 3/8；p = 8 时 m = 8 的 GPipe 空闲占 46.7%，m = 32 时 17.9%、是理想时间的 7/32，同样 m = 32 的交错 9.86%、7/64。数据和几何在 `src/lib/pipeline-schedule.ts`（`psOrder`、`psSimulate`、`psSpan`、`psBusy`、`psPeak`、`psReadouts`、`psNum`、`psFrac`、`psPct`、`psxBlocks`、`psxIdle`、`psxLabels`、`psxTicks`，守卫两侧都有测试），联动 key 是 `fwd`、`bwd`、`wgrad`（只在 ZB-H1）、`idle`（那一类的全部方块、方块里的数字、图例里它的色块和一行读数；最后一行读数没有 key，图例的名字在点亮别的 key 时变淡）；方块和图例的色块自己接指针，只接它的内部（`pointer-events: fill`，描边不算），所以接指针的地方就是看得见的那一块，窄的方块（最窄 1.5 宽，p = 8、m = 32 交错时一个 chunk 的前向）也可以指着图例里它 10 × 8 的色块；单元测试在每种设定上从画出来的矩形核对：每条泳道上的方块一块接一块铺到这一步结束，接指针的矩形两两不重叠，都在画板里，每个 key 都有一块不窄于 8 的；读屏说明、外框的 `data-` 和读数在每种设定上都和 `psReadouts` 对上。`solutions/distributed/pipeline_schedules.py` 的 `figure_*` 孪生和本文件逐个设定对上。
  - `AbsPosExplorer`（absolute-position 的 Explorable，
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  152 passed (152)`、`Tests  1537 passed (1537)`（多了 `pipeline-schedule.test.tsx` 的 19 个）；pytest `1483 passed`（和开始前一样）；`140 page(s) built`（和开始前一样）。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（没有这个 venv 就跳过）
Expected：`1483 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1902 passed`、`12 skipped`（和开始前一样，本任务没有页面）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -c "psx__" src/styles/viz.css`
Expected：`23`（新加的一节里写了 `psx__` 的行；开始前是 0）。

- [ ] **Step 10: 图的源文件里的措辞和缩写**

Run: `command grep -n "缩小\|少了*[ 0-9.]*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少\|乘以\|单作者\|省了*[ 0-9.]*倍\|慢了*[ 0-9.]*倍" src/lib/pipeline-schedule.ts src/components/viz/PipelineExplorer.tsx tests/unit/pipeline-schedule.test.tsx`
Expected：没有输出。

Run: `python3 -I .superpowers/sdd/15b-logs/scripts/figabbr.py src/components/viz/PipelineExplorer.tsx src/lib/pipeline-schedule.ts`
Expected：`PipelineExplorer.tsx []` 和 `pipeline-schedule.ts ['ZB']`（`ZB-H1` 是 2401.10241 的调度名，图里只能写成纯文本；页面里写成 `` `ZB-H1` ``）。

Run: `python3 .superpowers/sdd/10c-logs/colons.py src/lib/pipeline-schedule.ts src/components/viz/PipelineExplorer.tsx tests/unit/pipeline-schedule.test.tsx`
Expected：没有输出（没有一句话里有两个全角冒号）。

- [ ] **Step 11: 提交**

```bash
git add src/lib/pipeline-schedule.ts src/components/viz/PipelineExplorer.tsx tests/unit/pipeline-schedule.test.tsx src/styles/viz.css README.md
git commit -m "feat: PipelineExplorer, pipeline-parallel's Explorable (a sketch: p pipeline stages, m micro-batches a step, one lane per stage and time along x scaled to GPipe's step at the same p and m, 3m + 3(p − 1), the longest of the four, so shorter schedules leave room on the right): every action a block and every idle gap a grey block; unit times T_F = 1 and a full backward 2 (2104.04473 v5 figure 3), ZB-H1's B (input gradient) and W (weight gradient) 1 each (2401.10241 v1 §2's T_F = T_B = T_W), the interleaved schedule's two chunks a GPU with a chunk's forward 1/2 and backward 1, the second chunk drawn lighter, no time for sending activations or gradients between stages; each stage's order by the page's rules (GPipe all m forwards then all m backwards; 1F1B min(m, p − r) forwards, then a backward and a forward in turn, as torch 2.12.0 and 2.15.0's Schedule1F1B; interleaved min(vm, 2(p − r − 1) + (v − 1)p) warm-up chunk forwards, then a forward and a backward in turn, forwards changing chunk every p micro-batches and backwards taking the chunks in reverse, with m a multiple of p (2104.04473 v5 §2.2.2), the same order as torch 2.12.0 and 2.15.0's ScheduleInterleaved1F1B when m is a multiple of p; ZB-H1 1F1B's order of F and B with each W held back until stage r has more than r waiting, with m ≥ p) and an exact simulation in multiples of 1/2 (an action starts when its stage is free and its inputs are done: F after the same micro-batch's F one segment earlier, B after its own F and the next segment's B, W after its own B; a deadlocked order is reported); sliders 调度 (GPipe, 1F1B, 交错 1F1B（v = 2）, ZB-H1, shown by name), 流水线级数 p (2, 4, 8) and micro-batch 数 m (8, 16, 32), so m ≥ p and m is a multiple of p at every setting, starting at GPipe, p = 4, m = 8; readout rows for the forwards, the backwards (B in ZB-H1) and W per stage (count, unit time, total), the idle time per stage with its share of the step (three significant digits) and its ratio to the ideal 3m as a reduced fraction beside (p − 1)/m, (p − 1)/(vm) or (p − 1)/(3m), and a last row with the step's length and the most micro-batches' activations each stage holds at once (m on every stage for GPipe, min(m, p − r) for 1F1B, min(vm, vp + p − 1 − 2r)/v for the interleaved one counting a chunk as 1/2, so p + (p − 1)/v on the first stage when m ≥ 2p, and p on every stage for ZB-H1); 33, 9, 27.3% and 3/8 at the start, 117, 21, 17.9% and 7/32 for GPipe and 1F1B at p = 8 and m = 32, 106.5, 10.5, 9.86% and 7/64 interleaved with 11.5 on the first stage, 103, 7, 6.80% and 7/96 for ZB-H1, and 45, 21 and 46.7% for GPipe at p = 8 and m = 8; the blocks and the legend chips take the pointer themselves with pointer-events: fill (the interior, not the stroke), so where the pointer lights a key is exactly the visible block, and a block too narrow to point at (1.5 wide at the narrowest, interleaved p = 8 and m = 32) has its key's 10 × 8 legend chip; the keys fwd, bwd, wgrad and idle each light every block of their kind, the micro-batch numbers drawn in the blocks at m = 8 when every block holds its number, the chip and one readout row, lit blocks and chips get a 1.5px --link-hl stroke and the legend names fade when another key is lit; data, simulation and geometry in src/lib/pipeline-schedule.ts (psDur, psOrder, psSimulate, psSpan, psBusy, psPeak, psNum, psFrac, psPct, psReadouts, PSX, psxScale, psxX, psxLane, psxBlocks, psxIdle, psxLabels, psxTicks) with guards on both sides; a unit test pinning the orders written out for small pipelines, every order holding each action once and warming up by its rule for p = 1 to 8 and m = 1 to 40, every start time as early as its stage and inputs allow, the idle times and peaks against the closed forms, wrong orders deadlocking, every readout at all 36 settings (the nearest to a rounding midpoint 7/39 = 17.948…%, 1/78 of the last digit away), the blocks and idle gaps tiling every lane, each key's group, the aria-label, data-kind, data-p, data-m and data-v at every setting, the default picture and the sliders (85 mutations killed); the psx__ CSS section at the end of viz.css (the 调度 slider's value in a 10.5em column so 「交错 1F1B（v = 2）」 stays on one line, the other two as usual, and the usual layout at 600 px and below) and README's figure list (Vitest 152 files / 1537, pytest 1483 on torch 2.12.0 and 2.15.0, 140 pages)"
```

---

### Task 2: pipeline-parallel 知识点（Explorable 在 Task 1），分布式模块的第五页；activation-recompute、collectives-ddp 指过来，activation-recompute 列为相关

**推荐模型：** standard（解法、测试、页面、spec 照抄；glossary 一处、activation-recompute 三处、它的 spec 四处、collectives-ddp 两处、tensor-parallel 一处、zero-fsdp 一处、它的 spec 一处、README 两处，都按原文替换）

**Files:**
- Create: `solutions/distributed/pipeline_schedules.py`、`solutions/distributed/test_pipeline_schedules.py`、`src/content/topics/distributed/pipeline-parallel.mdx`、`tests/e2e/pipeline-parallel.spec.ts`
- Modify: `src/data/glossary.ts`（`SP` 一条后面登记 `PP`）、`src/content/topics/distributed/activation-recompute.mdx`（`related`、「**流水线。**」一段末尾、「记号」里附录 A 的 $B$ 那一句后面）、`tests/e2e/activation-recompute.spec.ts`（相关的测试：测试名、`related` 多一页、本页指向它、首页卡片的数移到本页的 spec）、`src/content/topics/distributed/collectives-ddp.mdx`（`dp-scale` 的「把模型切开」一条、「记号」里讲 activation-recompute 的那一句末尾）、`src/content/topics/distributed/tensor-parallel.mdx`（「记号」里交叉熵的 $z_j$、$y$、$m$ 那一句）、`src/content/topics/distributed/zero-fsdp.mdx`（「记号」里讲 activation-recompute 的字母那一句后面）、`tests/e2e/zero-fsdp.spec.ts`（「记号」的公式末尾多三个）、`README.md`（联动 key 清单、解法清单）

**Interfaces:**
- Consumes：Task 1 的 `PipelineExplorer`（默认导出，`client:visible`；滑块名「调度」「流水线级数 p」「micro-batch 数 m」，取值 `GPipe`、`1F1B`、`交错 1F1B（v = 2）`、`ZB-H1` 和 2、4、8 和 8、16、32；联动 key `fwd`、`bwd`、`wgrad`、`idle`；类名和读数的 `b[data-v]` 见 Task 1 的 Produces）和 `src/lib/pipeline-schedule.ts` 的读数、守卫的错误信息，`tests/unit/pipeline-schedule.test.tsx` 的 `TABLE`（本任务的 `figure_readouts` 和它逐个对上，pytest 里抄了一份）。
- Produces：
  - `solutions/distributed/pipeline_schedules.py`（纯 Python，只用标准库，必做）：region 里的 `gpipe(p, m)`、`one_f_one_b(p, m, split=False)`（`split=True` 是 `ZB-H1`）、`interleaved(p, m, v=2)`（每一级一个动作列表，动作是 `(op, j, c)`）、`simulate(order, dur, v=1)`（每个动作的 `(op, j, c, start, end)`，卡住时 `ValueError(DEADLOCK)`）、`bubble(runs)`（一步用时和每级空闲）、`peak_in_flight(runs, v=1, last='B')`（每级最多同时存几个 micro-batch 的激活，`Fraction`）；region 外的 `_num`、`_js`、`_int`、`_check_pm`、`_check_inter`、`_check_order`、`DEADLOCK`、`DURATIONS`、`KINDS`、`run(kind, p, m, v=2)`、`closed_form(kind, p, m, v=2)`、`micro_batches(B, n_dp, b)`、`p2p_bytes(b, s, h, t=1, nbytes=2)` 和图的孪生 `FIG_NAMES`、`FIG_PS`、`FIG_MS`、`FIG_V`、`figure_dur`、`figure_order`、`figure_simulate`、`figure_peak`、`figure_num`、`figure_frac`、`figure_pct`、`figure_readouts`。四个 `# @hl:` 是 `simulate` 给 F、B、W 定依赖的三行（`fwd`、`bwd`、`wgrad`）和 `bubble` 算空闲的一行（`idle`）。
  - 页面 `distributed/pipeline-parallel`：标题「流水线并行：GPipe、1F1B、交错调度、zero bubble 与 DualPipe」，`order: 5`，6 道题 `pipe-bubble`（概念）、`pipe-calc`（计算）、`pipe-zero-bubble`（概念）、`pipe-compare`（对比）、`pipe-dualpipe`（开放）、`pipe-handwrite`（手撕）；`related: [activation-recompute]`；`papers` 10 篇（1806.03377、1811.06965、2006.09503、2104.04473、2107.06925、2205.05198、2401.10241、2405.15362、2412.19437 和只在追问里的 2606.30634）；速览 (p − 1)/m、1/v、1/3。
  - glossary 多了 `PP`（详解在本页）；activation-recompute 和 collectives-ddp 各接一句指向本页，activation-recompute 的 `related` 加上本页；activation-recompute、collectives-ddp、tensor-parallel、zero-fsdp 的「记号」各多半句说本页的字母（本页的「记号」点名了这四页，两边都说）；README 的联动 key 清单在 activation-recompute 的 key 后面多了本页的一段，解法清单在 `distributed/activation_recompute.py` 那一条后面多了 `distributed/pipeline_schedules.py` 一条。模块页列出五页，首页卡片是「分布式训练 / Infra 5 个知识点 · 29 题」，它的数从 activation-recompute 的 spec 移到本页的 spec。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/distributed/test_pipeline_schedules.py`：

````python
"""pipeline_schedules.py 的测试：四种调度的顺序（小流水线逐个写出来；p = 1 到 8、m = 1 到 40 时每个动作恰好一次、热身的个数）、
模拟（每个动作都在它的这一级空出来、依赖的动作也做完的那一刻开始），每级的空闲和最多存几个 micro-batch 的激活和闭式一样
（2104.04473 v5 §2.2 的 (p − 1)/m 和 (p − 1)/(vm)，交错的 v 取 1 到 4；GPipe v5 §2.3 的 (p − 1)/(m + p − 1)；2401.10241 v1 表 2 的 (p − 1)(T_F + T_B − T_W)，
三组 T_W < T_F < T_B 的单位时间也是；DeepSeek-V3（2412.19437 v2）表 2 的两行换成 2401.10241 的字母是同一个式子），
2205.05198 表 3 的 GPT-3（p = 8、交错 3 个 chunk、96 层）第一级存 124 层的量，1F1B 的热身缺一个前向时一步变长、多一个时多存一个，
手撕题答案里的代码和解法的结果一样，排错的顺序会卡住，计算题和对比题的数；
`torch` 2.12.0 和 2.15.0 的顺序：用只记账的假 stage 跑 Schedule1F1B 真正执行的 _step_microbatches，调 ScheduleInterleaved1F1B 和
ScheduleInterleavedZeroBubble 排每张卡计算顺序的私有方法 _calculate_single_rank_operations（不建进程组，不发消息），构造函数里的检查、动作的字母、ScheduleZBVZeroBubble 和 ScheduleDualPipeV 的文档字符串和检查用 inspect 读；
守卫的两侧，不改调用者的输入；图的孪生和 src/lib/pipeline-schedule.ts、tests/unit/pipeline-schedule.test.tsx 的读数在 36 种设定上逐个对上，守卫和错误信息一样。
在 torch 2.12.0 和 2.15.0 上跑过。"""
import copy
import inspect
import pathlib
import re
import textwrap
import types
from fractions import Fraction

import pytest
import torch
from torch.distributed.pipelining import schedules as S

from pipeline_schedules import (
    DEADLOCK,
    DURATIONS,
    FIG_MS,
    FIG_NAMES,
    FIG_PS,
    FIG_V,
    KINDS,
    _js,
    bubble,
    closed_form,
    figure_dur,
    figure_frac,
    figure_num,
    figure_order,
    figure_peak,
    figure_pct,
    figure_readouts,
    figure_simulate,
    gpipe,
    interleaved,
    micro_batches,
    one_f_one_b,
    p2p_bytes,
    peak_in_flight,
    run,
    simulate,
)

BAD_INTS = (0, -1, 1.5, float('nan'), float('inf'), True, '2')


def seq(lane, chunks=False):
    return ' '.join(f'{a[0]}{a[1]}' + (f'.{a[2]}' if chunks else '') for a in lane)


def valid(kind, p, m):
    return m % p == 0 if kind == 'inter' else m >= p if kind == 'zbh1' else True


def test_the_orders_written_out_for_small_pipelines():
    assert [seq(x) for x in gpipe(2, 3)] == ['F0 F1 F2 B0 B1 B2'] * 2
    # 第 r 级先做 min(m, p − r) 个前向，然后反向、前向交替
    assert [seq(x) for x in one_f_one_b(4, 8)] == [
        'F0 F1 F2 F3 B0 F4 B1 F5 B2 F6 B3 F7 B4 B5 B6 B7',
        'F0 F1 F2 B0 F3 B1 F4 B2 F5 B3 F6 B4 F7 B5 B6 B7',
        'F0 F1 B0 F2 B1 F3 B2 F4 B3 F5 B4 F6 B5 F7 B6 B7',
        'F0 B0 F1 B1 F2 B2 F3 B3 F4 B4 F5 B5 F6 B6 F7 B7',
    ]
    assert [seq(x) for x in one_f_one_b(4, 2)] == ['F0 F1 B0 B1', 'F0 F1 B0 B1', 'F0 F1 B0 B1', 'F0 B0 F1 B1']
    assert [seq(x) for x in one_f_one_b(4, 8, split=True)] == [
        'F0 F1 F2 F3 B0 W0 F4 B1 W1 F5 B2 W2 F6 B3 W3 F7 B4 W4 B5 W5 B6 W6 B7 W7',
        'F0 F1 F2 B0 F3 B1 W0 F4 B2 W1 F5 B3 W2 F6 B4 W3 F7 B5 W4 B6 W5 B7 W6 W7',
        'F0 F1 B0 F2 B1 F3 B2 W0 F4 B3 W1 F5 B4 W2 F6 B5 W3 F7 B6 W4 B7 W5 W6 W7',
        'F0 B0 F1 B1 F2 B2 F3 B3 W0 F4 B4 W1 F5 B5 W2 F6 B6 W3 F7 B7 W4 W5 W6 W7',
    ]
    # 交错（v = 2）：先做 2(p − r − 1) + (v − 1)p 个前向，前向每 p 个 micro-batch 换一个 chunk，反向的 chunk 倒过来
    assert [seq(x, True) for x in interleaved(2, 4)] == [
        'F0.0 F1.0 F0.1 F1.1 F2.0 B0.1 F3.0 B1.1 F2.1 B0.0 F3.1 B1.0 B2.1 B3.1 B2.0 B3.0',
        'F0.0 F1.0 F0.1 B0.1 F1.1 B1.1 F2.0 B0.0 F3.0 B1.0 F2.1 B2.1 F3.1 B3.1 B2.0 B3.0',
    ]
    # v = 3、p = 2、m = 2：每级先做 2(p − r − 1) + 2p 个前向
    assert [seq(x, True) for x in interleaved(2, 2, 3)] == [
        'F0.0 F1.0 F0.1 F1.1 F0.2 F1.2 B0.2 B1.2 B0.1 B1.1 B0.0 B1.0',
        'F0.0 F1.0 F0.1 F1.1 F0.2 B0.2 F1.2 B1.2 B0.1 B1.1 B0.0 B1.0',
    ]


def test_every_order_holds_each_action_once_and_warms_up_by_its_rule():
    for p in range(1, 9):
        for m in range(1, 41):
            for kind in KINDS:
                if not valid(kind, p, m):
                    continue
                order = run(kind, p, m)[0]
                v = FIG_V if kind == 'inter' else 1
                ops = 'FBW' if kind == 'zbh1' else 'FB'
                want = sorted((op, j, c) for op in ops for j in range(m) for c in range(v))
                assert len(order) == p
                for r, lane in enumerate(order):
                    tag = (kind, p, m, r)
                    assert sorted(lane) == want, tag
                    first_b = next(i for i, a in enumerate(lane) if a[0] == 'B')
                    warm = sum(1 for a in lane[:first_b] if a[0] == 'F')
                    assert warm == {
                        'gpipe': m,
                        '1f1b': min(m, p - r),
                        'zbh1': min(m, p - r),
                        # 热身的 2(p − r − 1) + (v − 1)p 个，再加稳态的第一个前向
                        'inter': min(v * m, 2 * (p - r - 1) + (v - 1) * p + 1),
                    }[kind], tag
                    pos = {a: i for i, a in enumerate(lane)}
                    for op, j, c in lane:
                        if op == 'B':
                            assert pos[('F', j, c)] < pos[('B', j, c)], tag
                        if op == 'W':
                            assert pos[('B', j, c)] < pos[('W', j, c)], tag
                    if kind == 'zbh1':
                        # 去掉 W 就是 1F1B 的顺序；做一个前向时攒着的 W 不多于 r 个
                        assert [a for a in lane if a[0] != 'W'] == one_f_one_b(p, m)[r], tag
                        waiting = 0
                        for a in lane:
                            waiting += {'B': 1, 'W': -1, 'F': 0}[a[0]]
                            if a[0] == 'F':
                                assert waiting <= r, tag


def test_each_action_starts_as_soon_as_its_stage_and_inputs_are_ready():
    for p in (1, 2, 3, 4, 8):
        for m in (1, 2, 3, 4, 5, 8, 16):
            for kind in KINDS:
                if not valid(kind, p, m):
                    continue
                order, runs = run(kind, p, m)
                v = FIG_V if kind == 'inter' else 1
                end = {(a[0], a[1], a[2] * p + r): a[4] for r, lane in enumerate(runs) for a in lane}
                for r, lane in enumerate(runs):
                    tag = (kind, p, m, r)
                    assert [a[:3] for a in lane] == order[r], tag
                    for i, (op, j, c, start, stop) in enumerate(lane):
                        assert stop - start == DURATIONS[kind][op], tag
                        k = c * p + r
                        deps = [lane[i - 1][4] if i else 0]
                        if op == 'F' and k > 0:
                            deps.append(end[('F', j, k - 1)])
                        if op == 'B':
                            deps.append(end[('F', j, k)])
                            if k < p * v - 1:
                                deps.append(end[('B', j, k + 1)])
                        if op == 'W':
                            deps.append(end[('B', j, k)])
                        assert start == max(deps), tag
                # 前一段的前向先于后一段，后一段的反向先于前一段
                for (op, j, k), t in end.items():
                    if op == 'F' and k > 0:
                        assert end[('F', j, k - 1)] <= t - DURATIONS[kind]['F']
                    if op == 'B' and k < p * v - 1:
                        assert end[('B', j, k + 1)] <= t - DURATIONS[kind]['B']


def test_the_idle_time_and_the_peaks_match_the_closed_forms():
    for p in range(1, 9):
        for m in range(1, 41):
            for kind in KINDS:
                if not valid(kind, p, m):
                    continue
                tag = (kind, p, m)
                runs = run(kind, p, m)[1]
                span, idle = bubble(runs)
                c = closed_form(kind, p, m)
                # 每一级都做 m 个前向和 m 个反向，共 3m，空闲一样多
                assert idle == [c['idle']] * p, tag
                assert span == c['span'] == 3 * m + c['idle'], tag
                v = FIG_V if kind == 'inter' else 1
                assert figure_peak(kind, runs) == peak_in_flight(runs, v, 'W' if kind == 'zbh1' else 'B') == c['peak'], tag
                # 气泡是理想时间的 (p − 1)/m、(p − 1)/(vm)、(p − 1)/(3m)
                assert c['rel'] == {'gpipe': Fraction(p - 1, m), '1f1b': Fraction(p - 1, m), 'inter': Fraction(p - 1, 2 * m), 'zbh1': Fraction(p - 1, 3 * m)}[kind], tag
                # GPipe v5 §2.3 的 (K − 1)/(M + K − 1)：气泡占一步的比例
                if kind in ('gpipe', '1f1b'):
                    assert c['share'] == Fraction(p - 1, m + p - 1), tag
                if kind == 'inter' and m >= 2 * p:
                    assert c['peak'][0] == p + Fraction(p - 1, 2), tag
    # 写错的闭式：(p − 1)/(m + p − 1) 当成理想时间的比例，或者交错丢了 v
    assert closed_form('gpipe', 8, 32)['rel'] == Fraction(7, 32) != Fraction(7, 39)
    assert closed_form('inter', 8, 32)['rel'] == Fraction(7, 64) != Fraction(7, 32)


def test_the_interleaved_bubble_for_v_from_1_to_4_and_the_first_stage_of_gpt3():
    for v in (1, 2, 3, 4):
        for p in range(1, 9):
            for m in range(p, 41, p):
                order, runs = run('inter', p, m, v)
                span, idle = bubble(runs)
                assert idle == [Fraction(3 * (p - 1), v)] * p, (v, p, m)
                assert peak_in_flight(runs, v) == closed_form('inter', p, m, v)['peak'], (v, p, m)
                if m >= 2 * p:
                    # 第一级最多存 vp + p − 1 个 chunk 的激活，就是 p + (p − 1)/v 个 micro-batch
                    assert peak_in_flight(runs, v)[0] == p + Fraction(p - 1, v), (v, p, m)
    # 2205.05198 表 3 的 GPT-3 175B：p = 8、交错 3 个 chunk（那一页的 m = 3）、96 层；第一级最多存 31/3 个 micro-batch 的量，每个 96/8 层，共 124 层，
    # 就是 L(1 + (p − 1)/(pv))（「激活显存与重计算」那一页算的 124 层）
    runs = run('inter', 8, 24, 3)[1]
    first = peak_in_flight(runs, 3)[0]
    assert first == Fraction(31, 3)
    assert first * Fraction(96, 8) == 124 == 96 * (1 + Fraction(7, 8 * 3))


def test_zb_h1_has_a_third_of_the_1f1b_bubble_and_table_2_holds_for_other_unit_times():
    for p in (2, 4, 8):
        for m in (8, 16, 32):
            zb = bubble(run('zbh1', p, m)[1])[1][0]
            assert bubble(run('1f1b', p, m)[1])[1][0] == 3 * zb == 3 * (p - 1)
            # 同样 F、B、W 各 1，B 和 W 不拆（一个反向 2）就是 1F1B 的气泡
            unsplit = simulate(one_f_one_b(p, m), {'F': 1, 'B': 2})
            assert bubble(unsplit)[1][0] == 3 * (p - 1)
    # 2401.10241 v1 表 2：(p − 1)(T_F + T_B − T_W)；三组 T_W < T_F < T_B 的单位时间也是
    for t in ({'F': 4, 'B': 5, 'W': 3}, {'F': 2, 'B': 3, 'W': 1}, {'F': 3, 'B': 4, 'W': 2}):
        for p in range(1, 9):
            for m in range(p, 33):
                idle = bubble(simulate(one_f_one_b(p, m, split=True), t))[1]
                assert idle == [(p - 1) * (t['F'] + t['B'] - t['W'])] * p, (t, p, m)
                full = bubble(simulate(one_f_one_b(p, m), {'F': t['F'], 'B': t['B'] + t['W']}))[1]
                assert full == [(p - 1) * (t['F'] + t['B'] + t['W'])] * p, (t, p, m)
                # DeepSeek-V3 表 2 的 B 是整个反向（T_B + T_W）：1F1B 一行 (PP − 1)(F + B)、ZB1P 一行 (PP − 1)(F + B − 2W)
                b = t['B'] + t['W']
                assert (idle[0], full[0]) == ((p - 1) * (t['F'] + b - 2 * t['W']), (p - 1) * (t['F'] + b))


def _warm_up_off_by(p, m, d):
    """1F1B，但第 r 级热身做 min(m, p − r) + d 个前向（不少于 1 个）"""
    out = []
    for r in range(p):
        f = max(1, min(m, p - r + d))
        lane = [('F', j, 0) for j in range(f)]
        for j in range(m):
            lane.append(('B', j, 0))
            if f < m:
                lane.append(('F', f, 0))
                f += 1
        out.append(lane)
    return out


def test_one_warm_up_forward_fewer_is_slower_and_one_more_stores_one_more():
    assert _warm_up_off_by(4, 8, 0) == one_f_one_b(4, 8)
    # 追问的数：p = 4、m = 8 时少做一个，一步从 33 变成 54；多做一个，一步还是 33，每级多存一个
    fewer, more = (simulate(_warm_up_off_by(4, 8, d), DURATIONS['1f1b']) for d in (-1, 1))
    assert bubble(run('1f1b', 4, 8)[1])[0] == 33
    assert bubble(fewer)[0] == 54
    assert bubble(more)[0] == 33 and peak_in_flight(more) == [5, 4, 3, 2]
    for p in range(2, 9):
        for m in range(p, 25):
            span = bubble(run('1f1b', p, m)[1])[0]
            fewer, more = (simulate(_warm_up_off_by(p, m, d), DURATIONS['1f1b']) for d in (-1, 1))
            assert bubble(fewer)[0] > span, (p, m)
            assert bubble(more)[0] == span, (p, m)
            assert peak_in_flight(more) == [min(m, p - r + 1) for r in range(p)], (p, m)


def test_the_code_in_the_handwrite_answer_gives_the_same_orders_and_times():
    # 手撕题答案里的代码（没有守卫）和解法排出的顺序、模拟的结果、空闲和最多存几个都一样
    page = pathlib.Path(__file__).resolve().parents[2] / 'src/content/topics/distributed/pipeline-parallel.mdx'
    text = page.read_text(encoding='utf-8')
    item = text[text.index('id: pipe-handwrite'):]
    code = textwrap.dedent(re.search(r'```python\n(.*?)\n *```', item, re.S).group(1))
    ns = {}
    exec(compile(code, 'pipe-handwrite', 'exec'), ns)
    assert sorted(k for k in ns if not k.startswith('__')) == ['bubble', 'one_f_one_b', 'peak_in_flight', 'simulate']
    for p in range(1, 9):
        for m in range(1, 25):
            for split in (False, True):
                if split and m < p:
                    continue
                kind = 'zbh1' if split else '1f1b'
                order = ns['one_f_one_b'](p, m, split)
                assert order == one_f_one_b(p, m, split), (p, m, split)
                runs = ns['simulate'](order, DURATIONS[kind])
                assert runs == run(kind, p, m)[1], (p, m, split)
                assert ns['bubble'](runs) == bubble(runs)
                last = 'W' if split else 'B'
                assert ns['peak_in_flight'](runs, last) == peak_in_flight(runs, 1, last), (p, m, split)
            if m % p == 0:
                order = interleaved(p, m)
                assert ns['simulate'](order, DURATIONS['inter'], 2) == run('inter', p, m)[1], (p, m)
    with pytest.raises(ValueError, match='^deadlock$'):
        ns['simulate']([[('B', 0, 0), ('F', 0, 0)]], DURATIONS['1f1b'])


def test_wrong_orders_deadlock_or_change_the_answer():
    # 最后一级先排反向：等自己的前向，永远等不到
    bad = [list(x) for x in one_f_one_b(2, 2)]
    bad[1] = [bad[1][1], bad[1][0], bad[1][2], bad[1][3]]
    assert seq(bad[1]) == 'B0 F0 F1 B1'
    with pytest.raises(ValueError, match=DEADLOCK):
        simulate(bad, DURATIONS['1f1b'])
    # W 排到它的 B 前面
    zb = [list(x) for x in one_f_one_b(2, 2, split=True)]
    assert seq(zb[0]) == 'F0 F1 B0 W0 B1 W1'
    zb[0] = [zb[0][0], zb[0][1], zb[0][3], zb[0][2], zb[0][4], zb[0][5]]
    with pytest.raises(ValueError, match=DEADLOCK):
        simulate(zb, DURATIONS['zbh1'])
    # 各级的顺序倒过来：第 0 级按最后一级的排，做完一个前向就等反向，后面的级又在等它的前向，卡住；只对调第 0、1 级也一样
    for swapped in (one_f_one_b(4, 8)[::-1], [one_f_one_b(4, 8)[i] for i in (1, 0, 2, 3)]):
        with pytest.raises(ValueError, match=DEADLOCK):
            simulate(swapped, DURATIONS['1f1b'])
    # 换一个合法的顺序（GPipe 的）当 1F1B 跑，结果和 GPipe 一样
    assert simulate(gpipe(2, 2), DURATIONS['1f1b']) == run('gpipe', 2, 2)[1]
    # 一步用时是所有级里最晚的那个结束时刻，不只看第 0 级或漏掉最后一级；每级空闲按整步算
    span, idle = bubble([[('F', 0, 0, 0, 3)], [('F', 0, 0, 1, 5)], [('F', 0, 0, 0, 4)]])
    assert (span, idle) == (5, [2, 1, 1])
    assert bubble([[('F', 0, 0, 0, 1)], [('F', 0, 0, 1, 2), ('B', 0, 0, 2, 7)]]) == (7, [6, 1])
    # 只有一级时没有气泡
    assert all(bubble(run(k, 1, 4)[1])[1] == [0] for k in KINDS)


def test_the_calc_and_compare_answers():
    # 计算题：B = 512、N_DP = 16、b = 1 → m = 32；p = 8
    m = micro_batches(512, 16, 1)
    assert m == 32 and micro_batches(128, 16, 1) == 8
    pct = lambda x: round(100 * float(x), 4)
    rows = {k: closed_form(k, 8, 32) for k in KINDS}
    assert [rows[k]['rel'] for k in KINDS] == [Fraction(7, 32), Fraction(7, 32), Fraction(7, 64), Fraction(7, 96)]
    assert [pct(rows[k]['rel']) for k in KINDS] == [21.875, 21.875, 10.9375, 7.2917]
    assert [rows[k]['share'] for k in KINDS] == [Fraction(7, 39), Fraction(7, 39), Fraction(7, 71), Fraction(7, 103)]
    assert [figure_pct(float(rows[k]['share'])) for k in KINDS] == ['17.9%', '17.9%', '9.86%', '6.80%']
    small = {k: closed_form(k, 8, 8) for k in KINDS}
    assert [small[k]['rel'] for k in KINDS] == [Fraction(7, 8), Fraction(7, 8), Fraction(7, 16), Fraction(7, 24)]
    assert [figure_pct(float(small[k]['share'])) for k in KINDS] == ['46.7%', '46.7%', '30.4%', '22.6%']
    assert (pct(Fraction(7, 16)), pct(Fraction(7, 24))) == (43.75, 29.1667)
    # 相邻两级之间一个 micro-batch 传 bsh 个 BF16：s = 4096、h = 8192 时 64 MiB；一步前向、反向各 m 次，4 GiB；t = 8 的 scatter/gather 每张卡 8 MiB；交错 v = 2 时次数翻倍
    MiB = 2**20
    assert p2p_bytes(1, 4096, 8192) == 64 * MiB == 67108864
    assert 2 * m * p2p_bytes(1, 4096, 8192) == 4 * 2**30
    assert 2 * 2 * m * p2p_bytes(1, 4096, 8192) == 8 * 2**30
    assert p2p_bytes(1, 4096, 8192, t=8) == 8 * MiB
    # 对比题：p = 8、m = 32 时图上的一步用时、每级空闲、第一级最多存几个
    assert [rows[k]['span'] for k in KINDS] == [117, 117, Fraction(213, 2), 103]
    assert [rows[k]['idle'] for k in KINDS] == [21, 21, Fraction(21, 2), 7]
    assert [rows[k]['peak'] for k in ('gpipe', 'zbh1')] == [[32] * 8, [8] * 8]
    assert rows['1f1b']['peak'] == list(range(8, 0, -1))
    assert rows['inter']['peak'] == [Fraction(23 - 2 * r, 2) for r in range(8)]
    assert float(rows['inter']['peak'][0]) == 11.5
    # m = 8 时交错的第一级被 m 封顶：最多存 vm/v = 8 个
    assert small['inter']['peak'][:5] == [8, 8, 8, 8, Fraction(15, 2)]
    # GPipe 存 m 个，1F1B 第一级存 p 个：32/8 = 4 倍
    assert rows['gpipe']['peak'][0] / rows['1f1b']['peak'][0] == 4


def _torch_1f1b(p, m):
    """用只记账的假 stage 跑 torch 的 Schedule1F1B._step_microbatches（真正执行的那个循环）：收发的列表都是空的，不碰进程组"""
    out = []
    for r in range(p):
        log = []

        class Stage:
            stage_index = r
            submod = None

            def forward_one_chunk(self, i, *a, **k):
                log.append(('F', i, 0))

            def backward_one_chunk(self, i, **k):
                log.append(('B', i, 0))

            def __getattr__(self, name):
                if name.startswith('get_') and name.endswith('_ops'):
                    return lambda *a, **k: []
                return lambda *a, **k: None

        me = types.SimpleNamespace(
            _stage=Stage(), _n_microbatches=m, _num_stages=p, scale_grads=True, _finalize_gradients=True,
            _check_inputs=lambda *a: ([()] * m, [{}] * m), _initialize_stage=lambda *a: None,
            _maybe_compute_loss=lambda *a: None, _maybe_get_loss=lambda *a: None, _update_losses=lambda *a: None,
        )
        S.Schedule1F1B._step_microbatches(me, [()] * m, [{}] * m)
        out.append(log)
    return out


def _torch_rank_ops(cls, p, m, v):
    """torch 的多 stage 调度在构造函数里按 _calculate_single_rank_operations 排每张卡的计算顺序；这里不构造，直接调它（去掉空位）"""
    rounds = max(1, m // p)
    me = types.SimpleNamespace(n_local_stages=v, pp_group_size=p, microbatches_per_round=m // rounds, _n_microbatches=m)
    letter = {'F': 'F', 'B': 'B', 'I': 'B', 'W': 'W'}
    return [[(letter[a.computation_type.value], a.microbatch_index, a.stage_index // p) for a in cls._calculate_single_rank_operations(me, r) if a is not None] for r in range(p)]


def test_the_orders_match_torch_pipelining():
    # 1F1B：每一级先做 min(m, p − r) 个前向，然后 1B1F（`torch` 的源码里这样叫）；m < p 时 torch 的构造函数报错
    for p in range(1, 9):
        for m in range(p, 41):
            assert _torch_1f1b(p, m) == one_f_one_b(p, m), (p, m)
    src = inspect.getsource(S.Schedule1F1B)
    assert 'self._num_stages - self._stage.stage_index' in src and '# 1B1F phase' in src
    assert 'if n_microbatches < self._num_stages:' in src and 'must be greater than \\\nor equal to the number of stages' in src
    # 交错 1F1B：m 是 p 的倍数时，v = 1 到 4 都和 torch 排的一样
    for v in (1, 2, 3, 4):
        for p in range(1, 9):
            for m in range(p, 41, p):
                assert _torch_rank_ops(S.ScheduleInterleaved1F1B, p, m, v) == interleaved(p, m, v), (v, p, m)
    # torch 只要 m 是轮数 max(1, m // p) 的倍数（论文要 m 是 p 的倍数）：p = 4、m = 6 时它能排，和本页的不一样
    init = inspect.getsource(S.ScheduleInterleaved1F1B.__init__)
    assert 'self.number_of_rounds = max(1, n_microbatches // self.pp_group_size)' in init
    assert 'if n_microbatches % self.number_of_rounds != 0:' in init
    with pytest.raises(ValueError, match='the interleaved schedule needs m to be a multiple of p, got m = 6, p = 4'):
        interleaved(4, 6)
    assert len(_torch_rank_ops(S.ScheduleInterleaved1F1B, 4, 6, 2)[0]) == 24
    # ZB-H1：torch 的 ScheduleInterleavedZeroBubble（文档字符串说是 ZB1P）按每张卡一个 stage 排，顺序和本页的一样（torch 把 B 叫 I）
    for p in range(1, 9):
        for m in range(p, 41):
            assert _torch_rank_ops(S.ScheduleInterleavedZeroBubble, p, m, 1) == one_f_one_b(p, m, split=True), (p, m)
    assert 'ZB1P' in S.ScheduleInterleavedZeroBubble.__doc__
    # 动作的字母：torch 的 B 是整个反向，I 是对输入的梯度，W 是对权重的梯度
    T = S._ComputationType
    assert (T.FORWARD.value, T.FULL_BACKWARD.value, T.BACKWARD_INPUT.value, T.BACKWARD_WEIGHT.value) == ('F', 'B', 'I', 'W')
    # ZBV：文档字符串指向 2401.10241 的第 6 节，每张卡正好两个 stage
    assert 'https://arxiv.org/pdf/2401.10241 Section 6' in S.ScheduleZBVZeroBubble.__doc__
    assert 'ZBV requires exactly 2 stages per rank' in inspect.getsource(S.ScheduleZBVZeroBubble)
    # DualPipeV：基于 DeepSeek 的 DualPipe、照它开源的代码写的；每张卡两个 stage，m 不小于 stage 的总数 2p
    doc = ' '.join(S.ScheduleDualPipeV.__doc__.split())
    assert 'based on the DualPipe schedule introduced by DeepSeek in https://arxiv.org/pdf/2412.19437' in doc
    assert 'https://github.com/deepseek-ai/DualPipe' in doc
    dual = inspect.getsource(S.ScheduleDualPipeV)
    assert 'DualPipeV requires at least as many microbatches as stages' in dual and 'ZBV requires exactly 2 stages per rank' in dual
    assert S.get_schedule_class('dualpipev') is S.ScheduleDualPipeV and S.get_schedule_class('1F1B') is S.Schedule1F1B
    assert torch.__version__.split('+')[0] in ('2.12.0', '2.15.0')
    assert not torch.distributed.is_initialized()


def test_guards_on_both_sides():
    for bad in BAD_INTS:
        with pytest.raises(ValueError, match=f'the number of stages p must be a positive integer, got {_js(bad)}$'):
            gpipe(bad, 8)
        with pytest.raises(ValueError, match=f'the number of micro-batches m must be a positive integer, got {_js(bad)}$'):
            one_f_one_b(4, bad)
        with pytest.raises(ValueError, match=f'the number of chunks v must be a positive integer, got {_js(bad)}$'):
            interleaved(4, 8, bad)
    assert len(gpipe(1, 1)) == 1 and len(interleaved(1, 1, 1)) == 1
    with pytest.raises(ValueError, match='^the interleaved schedule needs m to be a multiple of p, got m = 2, p = 4$'):
        interleaved(4, 2)
    assert len(interleaved(4, 4)) == 4
    with pytest.raises(ValueError, match='^zbh1 here needs m >= p, got m = 3, p = 4$'):
        one_f_one_b(4, 3, split=True)
    assert len(one_f_one_b(4, 4, split=True)) == 4 and len(one_f_one_b(4, 3)) == 4
    with pytest.raises(ValueError, match='^the schedule is gpipe, 1f1b, inter or zbh1, got GPipe$'):
        run('GPipe', 4, 8)
    with pytest.raises(ValueError, match='^the schedule is gpipe, 1f1b, inter or zbh1, got zb$'):
        closed_form('zb', 4, 8)
    with pytest.raises(ValueError, match='^zbh1 here needs m >= p, got m = 3, p = 4$'):
        closed_form('zbh1', 4, 3)
    with pytest.raises(ValueError, match='^the interleaved schedule needs m to be a multiple of p, got m = 6, p = 4$'):
        closed_form('inter', 4, 6)
    o = gpipe(2, 2)
    for bad_dur in ({'F': 0, 'B': 2}, {'F': 1, 'B': -1}, {'F': 1, 'X': 2}, {'F': 1, 'B': float('inf')}, [1, 2]):
        with pytest.raises(ValueError, match='^the durations map F, B or W to positive numbers'):
            simulate(o, bad_dur)
    with pytest.raises(ValueError, match=r"^an action is \(op, micro-batch, chunk\) with op in \['B', 'F'\], got \('W', 0, 0\)$"):
        simulate([[('W', 0, 0)]], {'F': 1, 'B': 2})
    for bad_act in (('F', -1, 0), ('F', 0, 1), ('F', 0.5, 0), ['F', 0, 0], ('F', 0)):
        with pytest.raises(ValueError, match='^an action is'):
            simulate([[bad_act]], {'F': 1, 'B': 2})
    assert simulate([[('F', 0, 0), ('F', 0, 1)]], {'F': 1}, v=2) == [[('F', 0, 0, 0, 1), ('F', 0, 1, 1, 2)]]
    for bad_order in ([], ()):
        with pytest.raises(ValueError, match='^the order has one list of actions per stage, at least one stage$'):
            simulate(bad_order, {'F': 1})
    with pytest.raises(ValueError, match='^the number of chunks v must be a positive integer, got 0$'):
        simulate(o, DURATIONS['gpipe'], v=0)
    for name, args in (('the global batch B', (0, 16, 1)), ('the data-parallel size N_DP', (512, 1.5, 1)), ('the micro-batch size b', (512, 16, True))):
        with pytest.raises(ValueError, match=f'^{name} must be a positive integer, got '):
            micro_batches(*args)
    with pytest.raises(ValueError, match=r'^the global batch B must be a multiple of N_DP·b, got B = 500, N_DP·b = 16$'):
        micro_batches(500, 16, 1)
    with pytest.raises(ValueError, match=r'^the global batch B must be a multiple of N_DP·b, got B = 512, N_DP·b = 48$'):
        micro_batches(512, 16, 3)
    assert (micro_batches(16, 16, 1), micro_batches(512, 16, 2)) == (1, 16)
    for i, name in enumerate(('b', 's', 'h', 't', 'nbytes')):
        args = [1, 4096, 8192, 1, 2]
        args[i] = 0
        with pytest.raises(ValueError, match=f'^{name} must be a positive integer, got 0$'):
            p2p_bytes(*args)
    with pytest.raises(ValueError, match='^bsh must be a multiple of t, got bsh = 9, t = 2$'):
        p2p_bytes(1, 3, 3, 2)
    assert p2p_bytes(1, 1, 1) == 2


def test_the_inputs_are_not_changed():
    o = one_f_one_b(4, 8, split=True)
    keep = copy.deepcopy(o)
    dur = {'F': 1, 'B': 1, 'W': 1}
    runs = simulate(o, dur)
    assert o == keep and dur == {'F': 1, 'B': 1, 'W': 1}
    keep_runs = copy.deepcopy(runs)
    bubble(runs)
    peak_in_flight(runs, 1, 'W')
    figure_peak('zbh1', runs)
    assert runs == keep_runs
    assert DURATIONS == {'gpipe': {'F': 1, 'B': 2}, '1f1b': {'F': 1, 'B': 2}, 'inter': {'F': Fraction(1, 2), 'B': 1}, 'zbh1': {'F': 1, 'B': 1, 'W': 1}}


def test_js_prints_as_typescript_does():
    assert [_js(x) for x in (float('nan'), float('inf'), float('-inf'), 1e21, 1e-7, True, False, 2.0, 0.5, Fraction(213, 2), 'x', -3)] == [
        'NaN', 'Infinity', '-Infinity', '1e+21', '1e-7', 'true', 'false', '2', '0.5', '106.5', 'x', '-3']


# 和 tests/unit/pipeline-schedule.test.tsx 的 TABLE 一样：kind p m，然后 nf/df/fwd/nb/db/bwd/nw/dw/wgrad/span/idle/share/rel/peak（「、」写成「,」）
TABLE = '''gpipe 2 8 8/1/8/8/2/16/0/0/0/27/3/11.1%/1/8/8,8
gpipe 2 16 16/1/16/16/2/32/0/0/0/51/3/5.88%/1/16/16,16
gpipe 2 32 32/1/32/32/2/64/0/0/0/99/3/3.03%/1/32/32,32
gpipe 4 8 8/1/8/8/2/16/0/0/0/33/9/27.3%/3/8/8,8,8,8
gpipe 4 16 16/1/16/16/2/32/0/0/0/57/9/15.8%/3/16/16,16,16,16
gpipe 4 32 32/1/32/32/2/64/0/0/0/105/9/8.57%/3/32/32,32,32,32
gpipe 8 8 8/1/8/8/2/16/0/0/0/45/21/46.7%/7/8/8,8,8,8,8,8,8,8
gpipe 8 16 16/1/16/16/2/32/0/0/0/69/21/30.4%/7/16/16,16,16,16,16,16,16,16
gpipe 8 32 32/1/32/32/2/64/0/0/0/117/21/17.9%/7/32/32,32,32,32,32,32,32,32
1f1b 2 8 8/1/8/8/2/16/0/0/0/27/3/11.1%/1/8/2,1
1f1b 2 16 16/1/16/16/2/32/0/0/0/51/3/5.88%/1/16/2,1
1f1b 2 32 32/1/32/32/2/64/0/0/0/99/3/3.03%/1/32/2,1
1f1b 4 8 8/1/8/8/2/16/0/0/0/33/9/27.3%/3/8/4,3,2,1
1f1b 4 16 16/1/16/16/2/32/0/0/0/57/9/15.8%/3/16/4,3,2,1
1f1b 4 32 32/1/32/32/2/64/0/0/0/105/9/8.57%/3/32/4,3,2,1
1f1b 8 8 8/1/8/8/2/16/0/0/0/45/21/46.7%/7/8/8,7,6,5,4,3,2,1
1f1b 8 16 16/1/16/16/2/32/0/0/0/69/21/30.4%/7/16/8,7,6,5,4,3,2,1
1f1b 8 32 32/1/32/32/2/64/0/0/0/117/21/17.9%/7/32/8,7,6,5,4,3,2,1
inter 2 8 16/1/2/8/16/1/16/0/0/0/25.5/1.5/5.88%/1/16/2.5,1.5
inter 2 16 32/1/2/16/32/1/32/0/0/0/49.5/1.5/3.03%/1/32/2.5,1.5
inter 2 32 64/1/2/32/64/1/64/0/0/0/97.5/1.5/1.54%/1/64/2.5,1.5
inter 4 8 16/1/2/8/16/1/16/0/0/0/28.5/4.5/15.8%/3/16/5.5,4.5,3.5,2.5
inter 4 16 32/1/2/16/32/1/32/0/0/0/52.5/4.5/8.57%/3/32/5.5,4.5,3.5,2.5
inter 4 32 64/1/2/32/64/1/64/0/0/0/100.5/4.5/4.48%/3/64/5.5,4.5,3.5,2.5
inter 8 8 16/1/2/8/16/1/16/0/0/0/34.5/10.5/30.4%/7/16/8,8,8,8,7.5,6.5,5.5,4.5
inter 8 16 32/1/2/16/32/1/32/0/0/0/58.5/10.5/17.9%/7/32/11.5,10.5,9.5,8.5,7.5,6.5,5.5,4.5
inter 8 32 64/1/2/32/64/1/64/0/0/0/106.5/10.5/9.86%/7/64/11.5,10.5,9.5,8.5,7.5,6.5,5.5,4.5
zbh1 2 8 8/1/8/8/1/8/8/1/8/25/1/4.00%/1/24/2,2
zbh1 2 16 16/1/16/16/1/16/16/1/16/49/1/2.04%/1/48/2,2
zbh1 2 32 32/1/32/32/1/32/32/1/32/97/1/1.03%/1/96/2,2
zbh1 4 8 8/1/8/8/1/8/8/1/8/27/3/11.1%/1/8/4,4,4,4
zbh1 4 16 16/1/16/16/1/16/16/1/16/51/3/5.88%/1/16/4,4,4,4
zbh1 4 32 32/1/32/32/1/32/32/1/32/99/3/3.03%/1/32/4,4,4,4
zbh1 8 8 8/1/8/8/1/8/8/1/8/31/7/22.6%/7/24/8,8,8,8,8,8,8,8
zbh1 8 16 16/1/16/16/1/16/16/1/16/55/7/12.7%/7/48/8,8,8,8,8,8,8,8
zbh1 8 32 32/1/32/32/1/32/32/1/32/103/7/6.80%/7/96/8,8,8,8,8,8,8,8'''.split('\n')
SETTINGS = [(ki, pi, mi) for ki in range(4) for pi in range(3) for mi in range(3)]
KEYS = ('nf', 'df', 'fwd', 'nb', 'db', 'bwd', 'nw', 'dw', 'wgrad', 'span', 'idle', 'share', 'rel', 'peak')


def test_figure_settings_and_table_match_the_typescript():
    assert (KINDS, FIG_PS, FIG_MS, FIG_V) == (('gpipe', '1f1b', 'inter', 'zbh1'), (2, 4, 8), (8, 16, 32), 2)
    assert FIG_NAMES == {'gpipe': 'GPipe', '1f1b': '1F1B', 'inter': '交错 1F1B（v = 2）', 'zbh1': 'ZB-H1'}
    lines = []
    for ki, pi, mi in SETTINGS:
        r = figure_readouts(ki, pi, mi)
        assert (r['kind'], r['p'], r['m']) == (FIG_NAMES[KINDS[ki]], str(FIG_PS[pi]), str(FIG_MS[mi]))
        lines.append(f"{KINDS[ki]} {r['p']} {r['m']} " + '/'.join(r[k] for k in KEYS).replace('、', ','))
    assert lines == TABLE
    assert figure_readouts(0, 1, 0) == {'kind': 'GPipe', 'p': '4', 'm': '8', 'nf': '8', 'df': '1', 'fwd': '8', 'nb': '8', 'db': '2', 'bwd': '16', 'nw': '0', 'dw': '0', 'wgrad': '0', 'span': '33', 'idle': '9', 'share': '27.3%', 'rel': '3/8', 'peak': '8、8、8、8'}
    # 占一步的比例取三位有效数字：精确值离进位的中点最近的是 7/39 = 17.948…%（179.487… 离 179.5 差 1/78 个末位），三个设定都是它；这里按分数精确算
    dist = {}
    for k in KINDS:
        for p in FIG_PS:
            for m in FIG_MS:
                y = 100 * closed_form(k, p, m)['share']
                z = y * Fraction(10) ** (3 - len(str(int(y))))
                dist[(k, p, m)] = abs(z - int(z) - Fraction(1, 2))
    worst = min(dist.values())
    assert worst == Fraction(1, 78)
    assert sorted(x for x, d in dist.items() if d == worst) == [('1f1b', 8, 32), ('gpipe', 8, 32), ('inter', 8, 16)]


def test_figure_twins_have_the_same_guards_and_messages():
    assert [figure_dur(k, op) for k in KINDS for op in 'FB'] == [1, 2, 1, 2, Fraction(1, 2), 1, 1, 1]
    assert figure_dur('zbh1', 'W') == 1
    for k in ('gpipe', '1f1b', 'inter'):
        with pytest.raises(ValueError, match=f'^only zbh1 splits off W, got W in {k}$'):
            figure_dur(k, 'W')
    with pytest.raises(ValueError, match='^an action is F, B or W, got X$'):
        figure_dur('gpipe', 'X')
    with pytest.raises(ValueError, match='^the schedule is gpipe, 1f1b, inter or zbh1, got zb$'):
        figure_dur('zb', 'F')
    for bad in (0, -1, 1.5, float('nan'), float('inf')):
        with pytest.raises(ValueError, match=f'^the number of stages p must be a positive integer, got {_js(bad)}$'):
            figure_order('gpipe', bad, 8)
        with pytest.raises(ValueError, match=f'^the number of micro-batches m must be a positive integer, got {_js(bad)}$'):
            figure_order('gpipe', 4, bad)
    for p, m in ((4, 6), (4, 2), (8, 12)):
        with pytest.raises(ValueError, match=f'^the interleaved schedule needs m to be a multiple of p, got m = {m}, p = {p}$'):
            figure_order('inter', p, m)
    for p, m in ((4, 3), (8, 7)):
        with pytest.raises(ValueError, match=f'^zbh1 here needs m >= p, got m = {m}, p = {p}$'):
            figure_order('zbh1', p, m)
    assert len(figure_order('inter', 4, 4)) == len(figure_order('zbh1', 4, 4)) == 4
    assert figure_order('inter', 2, 4) == interleaved(2, 4)
    bad = [list(x) for x in figure_order('1f1b', 2, 2)]
    for n in (1, 3):
        with pytest.raises(ValueError, match=f'^the order has one list per stage, got {n} lists for p = 2$'):
            figure_simulate('1f1b', 2, 2, (bad + bad)[:n])
    bad[1] = [bad[1][1], bad[1][0], bad[1][2], bad[1][3]]
    with pytest.raises(ValueError, match=f'^{DEADLOCK}$'):
        figure_simulate('1f1b', 2, 2, bad)
    with pytest.raises(ValueError, match='^only zbh1 splits off W, got W in 1f1b$'):
        figure_simulate('1f1b', 1, 1, [[('F', 0, 0), ('B', 0, 0), ('W', 0, 0)]])
    assert figure_simulate('1f1b', 2, 2, figure_order('gpipe', 2, 2)) == figure_simulate('gpipe', 2, 2)
    with pytest.raises(ValueError, match='^the schedule is gpipe, 1f1b, inter or zbh1, got zb$'):
        figure_peak('zb', figure_simulate('gpipe', 2, 2))
    assert [figure_num(x) for x in (0, 0.5, 1, 33, Fraction(213, 2))] == ['0', '0.5', '1', '33', '106.5']
    for bad in (-0.5, 0.25, 1 / 3, float('nan'), float('inf'), True):
        with pytest.raises(ValueError, match=f'^a time is a non-negative multiple of 1/2, got {_js(bad)}$'):
            figure_num(bad)
    assert [figure_frac(9, 24), figure_frac(21, 96), figure_frac(0, 5), figure_frac(6, 3), figure_frac(1, 2), figure_frac(7, 7)] == ['3/8', '7/32', '0', '2', '1/2', '1']
    for bad in (-1, 0.5, float('nan')):
        with pytest.raises(ValueError, match=f'^the numerator is a non-negative integer, got {_js(bad)}$'):
            figure_frac(bad, 2)
    for bad in (0, -2, 1.5, float('nan')):
        with pytest.raises(ValueError, match=f'^the denominator is a positive integer, got {_js(bad)}$'):
            figure_frac(1, bad)
    assert [figure_pct(x) for x in (1, 0.04, 21 / 45, 7 / 39, 1e-8)] == ['100%', '4.00%', '46.7%', '17.9%', '0.00000100%']
    for bad in (0, 9e-9, 1.0001, -0.5, float('nan')):
        with pytest.raises(ValueError, match=rf'^a ratio in \[1e-8, 1\], got {_js(bad)}$'):
            figure_pct(bad)
    for bad in (-1, 4, 0.5, float('nan')):
        with pytest.raises(ValueError, match=rf'^the schedule slider is an integer in \[0, 3\], got {_js(bad)}$'):
            figure_readouts(bad, 1, 0)
    for bad in (-1, 3, 0.5, float('nan')):
        with pytest.raises(ValueError, match=rf'^the stage slider is an integer in \[0, 2\], got {_js(bad)}$'):
            figure_readouts(0, bad, 0)
        with pytest.raises(ValueError, match=rf'^the micro-batch slider is an integer in \[0, 2\], got {_js(bad)}$'):
            figure_readouts(0, 1, bad)
    assert figure_readouts(3, 2, 2)['kind'] == 'ZB-H1' and figure_readouts(2, 2, 2)['kind'] == '交错 1F1B（v = 2）'
````

- [ ] **Step 2: 跑 pytest，确认失败**

Run: `npm run test:py -- solutions/distributed/test_pipeline_schedules.py`
Expected：收集时报 `ModuleNotFoundError: No module named 'pipeline_schedules'`（`1 error`）。

- [ ] **Step 3: 解法**

新建 `solutions/distributed/pipeline_schedules.py`：

```python
"""流水线并行的调度（pipeline-parallel 的解法）：GPipe、1F1B、交错 1F1B 和 ZB-H1 每一级的动作顺序（gpipe、one_f_one_b、interleaved），
按依赖关系模拟出每个动作的起止时刻（simulate），一步里每级空着的时间（bubble）和每级最多同时存几个 micro-batch 的激活（peak_in_flight）。
纯 Python，时间用 fractions.Fraction，加减都是精确的；不建进程组，不用网络。

一个动作写成 (op, j, c)：op 是 'F'（前向）、'B'（反向；ZB-H1 里只是对输入的梯度）或 'W'（ZB-H1 里对权重的梯度），j 是第几个 micro-batch，
c 是这张卡上的第几个 chunk（不交错时总是 0），都从 0 数。simulate 的结果是每一级一个列表，元素是 (op, j, c, start, end)。
单位时间（示意，DURATIONS）：GPipe、1F1B 前向 1、反向 2（2104.04473 v5 图 3 假设反向是前向的两倍）；交错 1F1B（v = 2）一个 chunk 的前向 1/2、反向 1；
ZB-H1 的 F、B、W 各 1（2401.10241 v1 §2 假设 T_F = T_B = T_W）。不计级间传激活和梯度的时间。
文件后面是 run（排好顺序再模拟）、闭式（closed_form）、由全局 batch 算 micro-batch 数（micro_batches）、相邻两级之间传的字节（p2p_bytes），
和图的孪生 figure_*：和 src/lib/pipeline-schedule.ts 的读数逐个对上，守卫和错误信息一样。
"""
import decimal
import math
import numbers
from fractions import Fraction


def _num(x):
    """和 TypeScript 的 number 对应：int、float、Fraction 都算，bool 不算"""
    return isinstance(x, numbers.Real) and not isinstance(x, bool)


def _js(x):
    """按 TypeScript 的 String(x) 打印（NaN、Infinity、2 而不是 2.0、true、字符串原样），错误信息和 src/lib/pipeline-schedule.ts 的一样"""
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


def _check_pm(p, m):
    if not (_int(p) and p > 0):
        raise ValueError(f'the number of stages p must be a positive integer, got {_js(p)}')
    if not (_int(m) and m > 0):
        raise ValueError(f'the number of micro-batches m must be a positive integer, got {_js(m)}')


def _check_inter(p, m, v):
    if not (_int(v) and v > 0):
        raise ValueError(f'the number of chunks v must be a positive integer, got {_js(v)}')
    if m % p != 0:
        raise ValueError(f'the interleaved schedule needs m to be a multiple of p, got m = {_js(m)}, p = {_js(p)}')


def _check_order(order, dur, v):
    """order 是每一级一个动作列表；dur 给每种动作一个正的时长；chunk 在 [0, v) 里"""
    if not (_int(v) and v > 0):
        raise ValueError(f'the number of chunks v must be a positive integer, got {_js(v)}')
    if not (isinstance(dur, dict) and all(op in ('F', 'B', 'W') and _num(t) and 0 < t < math.inf for op, t in dur.items())):
        raise ValueError(f'the durations map F, B or W to positive numbers, got {dur!r}')
    if not (isinstance(order, (list, tuple)) and len(order) > 0):
        raise ValueError('the order has one list of actions per stage, at least one stage')
    for lane in order:
        for a in lane:
            ok = isinstance(a, tuple) and len(a) == 3 and a[0] in dur and _int(a[1]) and a[1] >= 0
            if not (ok and _int(a[2]) and 0 <= a[2] < v):
                raise ValueError(f'an action is (op, micro-batch, chunk) with op in {sorted(dur)}, got {a!r}')


DEADLOCK = 'the schedule deadlocks: no stage can start its next action'


# @region:main
def gpipe(p, m):
    # @step:1 GPipe 每一级先做完 m 个前向，再做 m 个反向
    _check_pm(p, m)
    lane = [('F', j, 0) for j in range(m)] + [('B', j, 0) for j in range(m)]
    return [list(lane) for _ in range(p)]


def one_f_one_b(p, m, split=False):
    # @step:2 1F1B 的第 r 级先做 min(m, p − r) 个前向，然后一个反向、一个前向交替；split=True 是 ZB-H1，反向拆成 B 和 W，第 r 级攒着的 W 多于 r 个时做最早的那个
    _check_pm(p, m)
    if split and m < p:
        raise ValueError(f'zbh1 here needs m >= p, got m = {_js(m)}, p = {_js(p)}')
    out = []
    for r in range(p):
        f = min(m, p - r)
        order = [('F', j, 0) for j in range(f)]
        waiting = []
        for j in range(m):
            order.append(('B', j, 0))
            if split:
                waiting.append(j)
                if len(waiting) > r:
                    order.append(('W', waiting.pop(0), 0))
            if f < m:
                order.append(('F', f, 0))
                f += 1
        out.append(order + [('W', j, 0) for j in waiting])
    return out


def interleaved(p, m, v=2):
    # @step:3 交错 1F1B 每张卡 v 个 chunk，第 r 级先做 2(p − r − 1) + (v − 1)p 个前向，然后一个前向、一个反向交替；前向每 p 个 micro-batch 换一个 chunk，反向的 chunk 倒过来
    _check_pm(p, m)
    _check_inter(p, m, v)

    def act(op, i):
        c = i % (p * v) // p
        return (op, i // (p * v) * p + i % p, c if op == 'F' else v - 1 - c)

    out = []
    for r in range(p):
        f = min(v * m, 2 * (p - r - 1) + (v - 1) * p)
        order = [act('F', i) for i in range(f)]
        for i in range(v * m):
            if f < v * m:
                order.append(act('F', f))
                f += 1
            order.append(act('B', i))
        out.append(order)
    return out


def simulate(order, dur, v=1):
    # @step:4 每一级按顺序一个接一个做；一个动作等这一级的上一个动作做完，也等它依赖的动作做完
    _check_order(order, dur, v)
    p = len(order)
    done, free, nxt = {}, [0] * p, [0] * p
    runs = [[] for _ in range(p)]
    left = sum(len(lane) for lane in order)
    while left:
        moved = False
        for r in range(p):
            if nxt[r] == len(order[r]):
                continue
            op, j, c = order[r][nxt[r]]
            k = c * p + r  # 这一段在整条流水线里是第几段
            if op == 'F':
                deps = [('F', j, k - 1)] if k > 0 else []  # @hl:fwd
            elif op == 'B':
                deps = [('F', j, k)] + ([('B', j, k + 1)] if k < p * v - 1 else [])  # @hl:bwd
            else:
                deps = [('B', j, k)]  # @hl:wgrad
            if any(d not in done for d in deps):
                continue
            start = max([free[r]] + [done[d] for d in deps])
            free[r] = done[(op, j, k)] = start + dur[op]
            runs[r].append((op, j, c, start, free[r]))
            nxt[r] += 1
            left -= 1
            moved = True
        if not moved:
            raise ValueError(DEADLOCK)
    return runs


def bubble(runs):
    # @step:5 一步用时是最后一个动作做完的时刻；每一级空着的时间是一步用时减去它忙的时间
    span = max(a[4] for lane in runs for a in lane)
    return span, [span - sum(a[4] - a[3] for a in lane) for lane in runs]  # @hl:idle


def peak_in_flight(runs, v=1, last='B'):
    # @step:6 前向开始时多存一个 micro-batch 的激活，last（ZB-H1 是 W）做完时少一个；同一时刻先减后加，交错时再除以 v
    out = []
    for lane in runs:
        ev = [(a[3], 1) for a in lane if a[0] == 'F']
        ev += [(a[4], -1) for a in lane if a[0] == last]
        n = most = 0
        for _, d in sorted(ev):
            n += d
            most = max(most, n)
        out.append(Fraction(most, v))
    return out
# @endregion


# 单位时间（示意）：GPipe、1F1B 前向 1、反向 2；交错一个 chunk 的前向 1/2、反向 1；ZB-H1 的 F、B、W 各 1
DURATIONS = {
    'gpipe': {'F': 1, 'B': 2},
    '1f1b': {'F': 1, 'B': 2},
    'inter': {'F': Fraction(1, 2), 'B': 1},
    'zbh1': {'F': 1, 'B': 1, 'W': 1},
}
KINDS = ('gpipe', '1f1b', 'inter', 'zbh1')


def _check_kind(kind):
    if kind not in KINDS:
        raise ValueError(f'the schedule is gpipe, 1f1b, inter or zbh1, got {_js(kind)}')


def run(kind, p, m, v=2):
    """排好 kind 的顺序再模拟；返回 (order, runs)。v 只用在交错的调度上"""
    _check_kind(kind)
    if kind == 'gpipe':
        order = gpipe(p, m)
    elif kind == 'inter':
        order = interleaved(p, m, v)
    else:
        order = one_f_one_b(p, m, split=kind == 'zbh1')
    dur = {'F': Fraction(1, v), 'B': Fraction(2, v)} if kind == 'inter' else DURATIONS[kind]
    return order, simulate(order, dur, v if kind == 'inter' else 1)


def closed_form(kind, p, m, v=2):
    """单位时间按 DURATIONS 时的闭式：每级空闲、一步用时、空闲是理想时间 3m 的几分之几、占一步的几分之几、每级最多存几个 micro-batch 的激活。
    GPipe、1F1B 每级空 (p − 1)(t_f + t_b) = 3(p − 1)，交错 3(p − 1)/v（2104.04473 v5 §2.2.1、§2.2.2）；ZB-H1 (p − 1)(T_F + T_B − T_W) = p − 1（2401.10241 v1 表 2）。
    最多存的个数：GPipe m；1F1B min(m, p − r)；交错 min(vm, vp + p − 1 − 2r)/v；ZB-H1 p（要 m ≥ p）。这些个数是本页按本页的规则推的，测试拿模拟的结果核对"""
    _check_kind(kind)
    _check_pm(p, m)
    if kind == 'inter':
        _check_inter(p, m, v)
    if kind == 'zbh1' and m < p:
        raise ValueError(f'zbh1 here needs m >= p, got m = {_js(m)}, p = {_js(p)}')
    idle = {'gpipe': 3 * (p - 1), '1f1b': 3 * (p - 1), 'inter': Fraction(3 * (p - 1), v), 'zbh1': p - 1}[kind]
    span = 3 * m + idle
    if kind == 'gpipe':
        peak = [Fraction(m)] * p
    elif kind == '1f1b':
        peak = [Fraction(min(m, p - r)) for r in range(p)]
    elif kind == 'inter':
        peak = [Fraction(min(v * m, v * p + p - 1 - 2 * r), v) for r in range(p)]
    else:
        peak = [Fraction(p)] * p
    return {'idle': Fraction(idle), 'span': Fraction(span), 'rel': Fraction(idle, 3 * m), 'share': Fraction(idle, span), 'peak': peak}


def micro_batches(B, n_dp, b):
    """一条流水线一步的 micro-batch 数 m = B/(N_DP·b)（2104.04473 v5 §3.1 的 m = (1/b)·(B/d)）；B 要是 N_DP·b 的倍数"""
    for name, x in (('the global batch B', B), ('the data-parallel size N_DP', n_dp), ('the micro-batch size b', b)):
        if not (_int(x) and x > 0):
            raise ValueError(f'{name} must be a positive integer, got {_js(x)}')
    if B % (n_dp * b) != 0:
        raise ValueError(f'the global batch B must be a multiple of N_DP·b, got B = {_js(B)}, N_DP·b = {_js(n_dp * b)}')
    return B // (n_dp * b)


def p2p_bytes(b, s, h, t=1, nbytes=2):
    """相邻两级之间一个 micro-batch 前向传的激活（反向传的梯度一样大）：bsh 个元素（2104.04473 v5 §3.2），每个 nbytes 字节；
    张量并行 t 时每张卡只传 bsh/t，下一级再 all-gather（§4.1 的 scatter/gather），所以除以 t"""
    for name, x in (('b', b), ('s', s), ('h', h), ('t', t), ('nbytes', nbytes)):
        if not (_int(x) and x > 0):
            raise ValueError(f'{name} must be a positive integer, got {_js(x)}')
    if (b * s * h) % t != 0:
        raise ValueError(f'bsh must be a multiple of t, got bsh = {_js(b * s * h)}, t = {_js(t)}')
    return b * s * h // t * nbytes


# 图的设定和孪生：和 src/lib/pipeline-schedule.ts 一样
FIG_NAMES = {'gpipe': 'GPipe', '1f1b': '1F1B', 'inter': '交错 1F1B（v = 2）', 'zbh1': 'ZB-H1'}
FIG_PS = (2, 4, 8)
FIG_MS = (8, 16, 32)
FIG_V = 2


def figure_dur(kind, op):
    """psDur 的孪生"""
    _check_kind(kind)
    if op == 'W' and kind != 'zbh1':
        raise ValueError(f'only zbh1 splits off W, got W in {_js(kind)}')
    if op not in ('F', 'B', 'W'):
        raise ValueError(f'an action is F, B or W, got {_js(op)}')
    if kind == 'zbh1':
        return Fraction(1)
    if kind == 'inter':
        return Fraction(1, 2) if op == 'F' else Fraction(1)
    return Fraction(1) if op == 'F' else Fraction(2)


def figure_order(kind, p, m):
    """psOrder 的孪生：守卫的顺序和错误信息一样（先查调度的名字，再查 p、m，再查交错和 ZB-H1 的条件）"""
    return run(kind, p, m, FIG_V)[0]


def figure_simulate(kind, p, m, order=None):
    """psSimulate 的孪生：order 不传时用 figure_order 的"""
    if order is None:
        order = figure_order(kind, p, m)
    if len(order) != p:
        raise ValueError(f'the order has one list per stage, got {_js(len(order))} lists for p = {_js(p)}')
    _check_kind(kind)
    ops = {a[0] for lane in order for a in lane}
    dur = {op: figure_dur(kind, op) for op in sorted(ops)}
    return simulate(order, dur, FIG_V if kind == 'inter' else 1)


def figure_peak(kind, runs):
    """psPeak 的孪生"""
    _check_kind(kind)
    return peak_in_flight(runs, FIG_V if kind == 'inter' else 1, 'W' if kind == 'zbh1' else 'B')


def figure_num(x):
    """psNum 的孪生：只收 1/2 的非负整数倍，照 String 打印"""
    if not (_num(x) and math.isfinite(x) and x >= 0 and _int(2 * x)):
        raise ValueError(f'a time is a non-negative multiple of 1/2, got {_js(x)}')
    return _js(x)


def figure_frac(num, den):
    """psFrac 的孪生：约分后的分数，分母是 1 时只写分子"""
    if not (_int(num) and num >= 0):
        raise ValueError(f'the numerator is a non-negative integer, got {_js(num)}')
    if not (_int(den) and den > 0):
        raise ValueError(f'the denominator is a positive integer, got {_js(den)}')
    g = math.gcd(int(num), int(den))
    a, b = int(num) // g, int(den) // g
    return _js(a) if b == 1 else f'{a}/{b}'


def _to_precision3(x):
    """ECMAScript 的 toPrecision(3)：按 x 的精确值取三位有效数字，正好在中点时取大的；进位到 10 的下一个幂时少留一位小数（只用在 [10⁻⁶, 100] 里，toPrecision 在这里不写成指数）"""
    d = decimal.Decimal(float(x))
    e = d.adjusted()
    q = d.quantize(decimal.Decimal(1).scaleb(e - 2), rounding=decimal.ROUND_HALF_UP)
    if q.adjusted() > e:
        q = d.quantize(decimal.Decimal(1).scaleb(e - 1), rounding=decimal.ROUND_HALF_UP)
    return f'{q:f}'


def figure_pct(r):
    """psPct 的孪生：三位有效数字的百分数；只收 [10⁻⁸, 1]（再小 toPrecision 就写成指数了）"""
    if not (_num(r) and 1e-8 <= r <= 1):
        raise ValueError(f'a ratio in [1e-8, 1], got {_js(r)}')
    return f'{_to_precision3(100 * r)}%'


def figure_readouts(ki, pi, mi):
    """psReadouts 的孪生：三个滑块的档（序号）给出 17 个读数，和 TypeScript 的一样都是字符串"""
    if not (_int(ki) and 0 <= ki <= 3):
        raise ValueError(f'the schedule slider is an integer in [0, 3], got {_js(ki)}')
    if not (_int(pi) and 0 <= pi <= 2):
        raise ValueError(f'the stage slider is an integer in [0, 2], got {_js(pi)}')
    if not (_int(mi) and 0 <= mi <= 2):
        raise ValueError(f'the micro-batch slider is an integer in [0, 2], got {_js(mi)}')
    kind, p, m = KINDS[int(ki)], FIG_PS[int(pi)], FIG_MS[int(mi)]
    runs = figure_simulate(kind, p, m)
    span, idles = bubble(runs)
    lane = runs[0]
    busy = sum(a[4] - a[3] for a in lane)
    idle = idles[0]

    def count(op):
        return sum(1 for a in lane if a[0] == op)

    def time(op):
        return sum((a[4] - a[3] for a in lane if a[0] == op), Fraction(0))

    def dur(op):
        return '0' if count(op) == 0 else figure_frac(2 * figure_dur(kind, op), 2)

    return {
        'kind': FIG_NAMES[kind],
        'p': _js(p),
        'm': _js(m),
        'nf': _js(count('F')), 'df': dur('F'), 'fwd': figure_num(time('F')),
        'nb': _js(count('B')), 'db': dur('B'), 'bwd': figure_num(time('B')),
        'nw': _js(count('W')), 'dw': dur('W'), 'wgrad': figure_num(time('W')),
        'span': figure_num(span),
        'idle': figure_num(idle),
        # 和 TypeScript 一样先按浮点数除：idle、span 都是 1/2 的整数倍，在浮点数里是精确的
        'share': figure_pct(float(idle) / float(span)),
        'rel': figure_frac(2 * idle, 2 * busy),
        'peak': '、'.join(figure_num(x) for x in figure_peak(kind, runs)),
    }
```

单位时间和 Task 1 的图一样（示意）：GPipe、1F1B 前向 1、整个反向 2，交错时一个 chunk 的前向 1/2、反向 1，`ZB-H1` 的 F、B、W 各 1，时间用 `Fraction`，加减都精确。每一级的顺序是本页的规则（第 $r$ 级从 0 数）：1F1B 先做 $\min(m, p - r)$ 个前向，然后一个反向、一个前向交替，`torch` 2.12.0 和 2.15.0 的 `Schedule1F1B` 真正执行的 `_step_microbatches` 也是这个顺序（论文没写热身的个数）；交错的照 `ScheduleInterleaved1F1B` 排，先做 $2(p - r - 1) + (v - 1)p$ 个 chunk 的前向（不超过 $vm$）；`ZB-H1` 按 1F1B 的顺序做 F 和 B，第 $r$ 级攒着的 W 多于 $r$ 个时做最早的那个，和 `ScheduleInterleavedZeroBubble` 每张卡一个 stage 时排的一样。测试和 `torch` 比顺序时不建进程组：`Schedule1F1B` 用一个只记账的假 stage 跑 `_step_microbatches`（收发的列表都是空的），两个多 stage 的调度直接调排计算顺序的私有方法 `_calculate_single_rank_operations`，不构造调度对象；构造函数里的检查、动作的字母（`torch` 的 `B` 是整个反向，`I` 是对输入的梯度）、`ScheduleZBVZeroBubble` 和 `ScheduleDualPipeV` 的文档字符串和检查只用 `inspect` 读。测试还从页面读手撕题答案里的代码，和解法的结果比。

- [ ] **Step 4: 跑 pytest，确认通过**

Run: `npm run test:py -- solutions/distributed/test_pipeline_schedules.py`，再用 `/private/tmp/p8d-t215/bin/python -m pytest solutions/distributed/test_pipeline_schedules.py` 跑一次（没有这个 venv 就跳过）
Expected：两次都是 `16 passed`（`torch` 2.12.0 和 2.15.0）。读页面的那一个测试要等 Step 8 建了页面才过，所以这一步先跑 `-k "not handwrite"`，是 `15 passed, 1 deselected`；Step 8 以后再跑全部。跑完 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/distributed/test_pipeline_schedules.py -o addopts= -q`，再用 `/private/tmp/p8d-t215/bin/python -m pytest solutions/distributed/test_pipeline_schedules.py -o addopts= -q` 跑一次，看到失败后恢复（先 `cp solutions/distributed/pipeline_schedules.py .superpowers/sdd/15b-logs/bak/pipeline_schedules.py.bak`，看完 `cp` 回来，再 `cmp`；每次跑之前清掉 `__pycache__`）。这一步在 Step 8 之后做（有一个测试读页面）；两个 Python 上失败的个数一样：

`solutions/distributed/pipeline_schedules.py`：

1. `    if not (_int(p) and p > 0):\n        raise ValueError(f'the number of stages p` 改成 `    if not (_int(p) and p >= 0):\n        raise ValueError(f'the number of stages p`（p = 0 也收）：`2 failed`
2. `    if not (_int(m) and m > 0):\n        raise ValueError(f'the number of micro-batches m` 改成 `    if not (_int(m) and m >= 0):\n        raise ValueError(f'the number of micro-batches m`（m = 0 也收）：`2 failed`
3. `'the number of stages p must be a positive integer, got` 改成 `'the number of stages must be a positive integer, got`（错误信息改了）：`2 failed`
4. `        raise ValueError(f'the number of chunks v must be a positive integer, got {_js(v)}')\n    if m % p != 0:` 改成 `        pass\n    if m % p != 0:`（交错不查 v）：`1 failed`
5. `    if m % p != 0:\n        raise ValueError(f'the interleaved schedule needs m` 改成 `    if False:\n        raise ValueError(f'the interleaved schedule needs m`（交错不查 m 是不是 p 的倍数）：`3 failed`
6. `    if split and m < p:` 改成 `    if split and m < p - 1:`（ZB-H1 收 m = p − 1）：`2 failed`
7. `0 < t < math.inf for op, t in dur.items()` 改成 `0 <= t < math.inf for op, t in dur.items()`（时长收 0）：`1 failed`
8. `ok = isinstance(a, tuple) and len(a) == 3 and a[0] in dur and` 改成 `ok = isinstance(a, tuple) and len(a) == 3 and a[0] in 'FBW' and`（动作不查有没有时长）：`1 failed`
9. `and _int(a[1]) and a[1] >= 0` 改成 `and _int(a[1])`（micro-batch 收负数）：`1 failed`
10. `_int(a[2]) and 0 <= a[2] < v` 改成 `_int(a[2]) and 0 <= a[2] <= v`（chunk 收 v）：`1 failed`
11. `isinstance(order, (list, tuple)) and len(order) > 0` 改成 `isinstance(order, (list, tuple)) and len(order) >= 0`（收空的顺序）：`1 failed`
12. `    if kind not in KINDS:` 改成 `    if kind not in KINDS + ('GPipe',):`（调度的名字收 GPipe）：`1 failed`
13. `    if kind == 'zbh1' and m < p:\n        raise ValueError(f'zbh1 here needs m >= p, got m = {_js(m)}, p = {_js(p)}')\n    idle =` 改成 `    idle =`（闭式不查 ZB-H1 的 m ≥ p）：`1 failed`
14. `    if kind == 'inter':\n        _check_inter(p, m, v)` 改成 `    if False:\n        _check_inter(p, m, v)`（闭式不查交错的条件）：`1 failed`
15. `    if B % (n_dp * b) != 0:` 改成 `    if B % n_dp != 0:`（B 只查是不是 N_DP 的倍数）：`1 failed`
16. `, ('the micro-batch size b', b)):` 改成 `):`（b 不查）：`1 failed`
17. `    if (b * s * h) % t != 0:\n        raise` 改成 `    if False:\n        raise`（bsh 不查是不是 t 的倍数）：`1 failed`
18. `        if not (_int(x) and x > 0):\n            raise ValueError(f'{name} must be a positive integer, got {_js(x)}')\n    if (b * s * h)` 改成 `        if not (_int(x) and x >= 0):\n            raise ValueError(f'{name} must be a positive integer, got {_js(x)}')\n    if (b * s * h)`（p2p_bytes 收 0）：`1 failed`
19. `        f = min(m, p - r)\n` 改成 `        f = min(m, p - r - 1)\n`（1F1B 的热身少一个）：`12 failed`
20. `        f = min(m, p - r)\n` 改成 `        f = min(m, p - r + 1)\n`（1F1B 的热身多一个）：`10 failed`
21. `        f = min(m, p - r)\n` 改成 `        f = min(m, p)\n`（每一级热身一样多）：`10 failed`
22. `                if len(waiting) > r:` 改成 `                if len(waiting) > r + 1:`（ZB-H1 多攒一个 W）：`8 failed`
23. `                if len(waiting) >` 改成 `                if len(waiting) + 1 >`（ZB-H1 少攒一个 W）：`6 failed`
24. `order.append(('W', waiting.pop(0), 0))` 改成 `order.append(('W', waiting.pop(), 0))`（先做最晚的 W）：`3 failed`
25. `        out.append(order + [('W', j, 0) for j in waiting])` 改成 `        out.append(order)`（剩下的 W 没做）：`6 failed`
26. `            if f < m:\n                order.append(('F', f, 0))` 改成 `            if f < m - 1:\n                order.append(('F', f, 0))`（少做一个前向）：`12 failed`
27. `    for r in range(p):\n        f = min(m, p - r)` 改成 `    for r in reversed(range(p)):\n        f = min(m, p - r)`（各级的顺序倒过来（两级对调））：`12 failed`
28. `[('B', j, 0) for j in range(m)]` 改成 `[('B', j, 0) for j in reversed(range(m))]`（GPipe 的反向倒着做）：`1 failed`
29. `    order = one_f_one_b(p, m, split=kind == 'zbh1')` 改成 `    order = one_f_one_b(p, m, split=False)`（ZB-H1 的 B 和 W 不拆）：`6 failed`
30. `        return (op, i // (p * v) * p + i % p, c if op == 'F' else v - 1 - c)` 改成 `        return (op, i // (p * v) * p + i % p, c)`（反向的 chunk 不倒过来）：`10 failed`
31. `        f = min(v * m, 2 * (p - r - 1) + (v - 1) * p)` 改成 `        f = min(v * m, 2 * (p - r - 1) + v * p)`（交错的热身多 p 个）：`6 failed`
32. `        f = min(v * m, 2 * (p - r - 1) + (v - 1) * p)` 改成 `        f = min(v * m, (p - r - 1) + (v - 1) * p)`（交错的热身少乘 2）：`6 failed`
33. `        c = i % (p * v) // p` 改成 `        c = i % v`（前向每个 micro-batch 换一个 chunk）：`9 failed`
34. `    dur = {'F': Fraction(1, v), 'B': Fraction(2, v)} if kind == 'inter'` 改成 `    dur = {'F': 1, 'B': 2} if kind == 'inter'`（交错的 chunk 不除以 v（丢了 v））：`4 failed`
35. `    idle = {'gpipe': 3 * (p - 1), '1f1b': 3 * (p - 1), 'inter': Fraction(3 * (p - 1), v),` 改成 `    idle = {'gpipe': 3 * (p - 1), '1f1b': 3 * (p - 1), 'inter': 3 * (p - 1),`（交错的闭式丢了 v）：`3 failed`
36. `                deps = [('F', j, k - 1)] if k > 0 else []  # @hl:fwd` 改成 `                deps = []  # @hl:fwd`（后一级的前向不等前一级）：`9 failed`
37. `                deps = [('F', j, k)] + ([('B', j, k + 1)] if k < p * v - 1 else [])  # @hl:bwd` 改成 `                deps = [('B', j, k + 1)] if k < p * v - 1 else []  # @hl:bwd`（反向不等自己的前向）：`2 failed`
38. `                deps = [('F', j, k)] + ([('B', j, k + 1)] if k < p * v - 1 else [])  # @hl:bwd` 改成 `                deps = [('F', j, k)]  # @hl:bwd`（反向不等后一级的反向）：`8 failed`
39. `if k < p * v - 1 else [])` 改成 `if k < p - 1 else [])`（交错时最后一个 chunk 之前就不等了）：`2 failed`
40. `                deps = [('B', j, k)]  # @hl:wgrad` 改成 `                deps = []  # @hl:wgrad`（W 不等它的 B）：`1 failed`
41. `            k = c * p + r  #` 改成 `            k = c + r * v  #`（段的编号错了）：`7 failed`
42. `            start = max([free[r]] + [done[d] for d in deps])` 改成 `            start = max([0] + [done[d] for d in deps])`（不等这一级的上一个动作）：`9 failed`
43. `            runs[r].append((op, j, c, start, free[r]))` 改成 `            runs[(r + 1) % p].append((op, j, c, start, free[r]))`（记到别的级上（两级对调））：`6 failed`
44. `    span = max(a[4] for lane in runs for a in lane)` 改成 `    span = max(a[4] for a in runs[0])`（一步用时只看第 0 级）：`1 failed`
45. `    span = max(a[4] for lane in runs for a in lane)` 改成 `    span = max(a[4] for lane in runs[:-1] for a in lane)`（一步用时漏了最后一级）：`5 failed`
46. `[span - sum(a[4] - a[3] for a in lane) for lane in runs]` 改成 `[lane[-1][4] - sum(a[4] - a[3] for a in lane) for lane in runs]`（每级空闲只算到它自己做完）：`5 failed`
47. `        for _, d in sorted(ev):` 改成 `        for _, d in sorted(ev, key=lambda e: e[0]):`（同一时刻先加后减）：`5 failed`
48. `        out.append(Fraction(most, v))` 改成 `        out.append(Fraction(most))`（交错时不除以 v）：`3 failed`
49. `    return peak_in_flight(runs, FIG_V if kind == 'inter' else 1, 'W' if kind == 'zbh1' else 'B')` 改成 `    return peak_in_flight(runs, FIG_V if kind == 'inter' else 1, 'B')`（ZB-H1 做完 B 就不算在途）：`2 failed`
50. `'rel': Fraction(idle, 3 * m), 'share': Fraction(idle, span)` 改成 `'rel': Fraction(idle, span), 'share': Fraction(idle, span)`（(p − 1)/(m + p − 1) 当成理想时间的比例）：`2 failed`
51. `'rel': Fraction(idle, 3 * m), 'share': Fraction(idle, span)` 改成 `'rel': Fraction(idle, 3 * m), 'share': Fraction(idle, 3 * m)`（(p − 1)/m 当成占一步的比例）：`3 failed`
52. `        peak = [Fraction(min(m, p - r)) for r in range(p)]` 改成 `        peak = [Fraction(m)] * p`（1F1B 每级存 m 个（GPipe 的））：`2 failed`
53. `v * p + p - 1 - 2 * r` 改成 `v * p + p - 2 * r`（交错第一级多一个）：`3 failed`
54. `'inter': Fraction(3 * (p - 1), v), 'zbh1': p - 1}` 改成 `'inter': Fraction(3 * (p - 1), v), 'zbh1': 3 * (p - 1)}`（ZB-H1 的气泡按 1F1B 的）：`3 failed`
55. `    span = 3 * m + idle` 改成 `    span = 3 * m`（一步用时不加气泡）：`3 failed`
56. `    return B // (n_dp * b)` 改成 `    return B // n_dp`（m 不除以 b）：`1 failed`
57. `    return b * s * h // t * nbytes` 改成 `    return b * s * h * nbytes`（scatter/gather 不除以 t）：`1 failed`
58. `    'zbh1': {'F': 1, 'B': 1, 'W': 1},\n}` 改成 `    'zbh1': {'F': 1, 'B': 2, 'W': 1},\n}`（ZB-H1 的 B 按整个反向）：`3 failed`
59. `    if op == 'W' and kind != 'zbh1':` 改成 `    if op == 'W' and kind == 'gpipe':`（交错、1F1B 也收 W）：`1 failed`
60. `'only zbh1 splits off W, got W in` 改成 `'only zbh1 splits W, got W in`（错误信息改了）：`1 failed`
61. `    if op not in ('F', 'B', 'W'):` 改成 `    if op not in ('F', 'B', 'W', 'X'):`（收 X）：`1 failed`
62. `        return Fraction(1, 2) if op == 'F' else Fraction(1)` 改成 `        return Fraction(1) if op == 'F' else Fraction(1)`（交错的 chunk 前向按 1）：`2 failed`
63. `    if len(order) != p:` 改成 `    if len(order) < p:`（多一级不报错）：`1 failed`
64. `'the order has one list per stage, got` 改成 `'the order has a list per stage, got`（错误信息改了）：`1 failed`
65. `math.isfinite(x) and x >= 0 and _int(2 * x)` 改成 `math.isfinite(x) and x >= 0 and _int(4 * x)`（收 1/4）：`1 failed`
66. `math.isfinite(x) and x >= 0 and _int(2 * x)` 改成 `math.isfinite(x) and x >= -1 and _int(2 * x)`（收负数）：`1 failed`
67. `    if not (_int(num) and num >= 0):` 改成 `    if not (_int(num) and num >= -1):`（分子收负数）：`1 failed`
68. `    if not (_int(den) and den > 0):` 改成 `    if not (_int(den) and den >= 0):`（分母收 0）：`1 failed`
69. `    return _js(a) if b == 1 else f'{a}/{b}'` 改成 `    return f'{a}/{b}'`（分母是 1 也写出来）：`2 failed`
70. `    g = math.gcd(int(num), int(den))` 改成 `    g = 1`（不约分）：`2 failed`
71. `    if not (_num(r) and 1e-8 <= r <= 1):` 改成 `    if not (_num(r) and 1e-8 < r <= 1):`（不收 1e-8）：`1 failed`
72. `    q = d.quantize(decimal.Decimal(1).scaleb(e - 2), rounding=decimal.ROUND_HALF_UP)` 改成 `    q = d.quantize(decimal.Decimal(1).scaleb(e - 1), rounding=decimal.ROUND_HALF_UP)`（两位有效数字）：`3 failed`
73. `    if not (_int(ki) and 0 <= ki <= 3):` 改成 `    if not (_int(ki) and 0 <= ki <= 4):`（调度滑块收 4）：`1 failed`
74. `    if not (_int(pi) and 0 <= pi <= 2):` 改成 `    if not (_int(pi) and 0 <= pi <= 3):`（级数滑块收 3）：`1 failed`
75. `    if not (_int(mi) and 0 <= mi <= 2):` 改成 `    if not (_int(mi) and 0 <= mi <= 3):`（micro-batch 滑块收 3）：`1 failed`
76. `'the micro-batch slider is an integer in [0, 2], got` 改成 `'the micro-batch slider is an integer in [0, 3], got`（错误信息改了）：`1 failed`
77. `        'share': figure_pct(float(idle) / float(span)),` 改成 `        'share': figure_pct(float(idle) / float(3 * m)),`（占一步的比例按理想时间算）：`1 failed`
78. `        'rel': figure_frac(2 * idle, 2 * busy),` 改成 `        'rel': figure_frac(2 * idle, 2 * span),`（理想时间的比例按一步算）：`1 failed`
79. `'fwd': figure_num(time('F')),` 改成 `'fwd': figure_num(time('B')),`（前向的读数用了反向的）：`1 failed`
80. `'nw': _js(count('W')), 'dw': dur('W'),` 改成 `'nw': _js(count('B')), 'dw': dur('W'),`（W 的次数用了 B 的）：`1 failed`
81. `        'peak': '、'.join(` 改成 `        'peak': ', '.join(`（分隔符改了）：`1 failed`
82. `        return '0' if count(op) == 0 else figure_frac(2 * figure_dur(kind, op), 2)` 改成 `        return figure_frac(2 * figure_dur(kind, op), 2)`（没有 W 时也查 W 的时长）：`2 failed`
83. `    kind, p, m = KINDS[int(ki)], FIG_PS[int(pi)], FIG_MS[int(mi)]` 改成 `    kind, p, m = KINDS[int(ki)], FIG_PS[int(mi)], FIG_MS[int(pi)]`（级数和 micro-batch 的滑块对调）：`1 failed`
84. `'inter': '交错 1F1B（v = 2）',` 改成 `'inter': '交错 1F1B',`（交错的名字少了 v）：`2 failed`
85. `FIG_V = 2` 改成 `FIG_V = 3`（图的 v 改了）：`5 failed`
86. `        return 'true' if x else 'false'` 改成 `        return 'True' if x else 'False'`（bool 按 Python 打印）：`1 failed`
87. `    if k <= n <= 21:` 改成 `    if k <= n <= 22:`（1e21 不写成指数）：`1 failed`
88. `    elif -6 < n <= 0:` 改成 `    elif -7 < n <= 0:`（1e-7 不写成指数）：`1 failed`

前几条是守卫的两侧和错误信息；中间是 brief 点名的几种错：1F1B 的热身差一个或每一级一样多，`ZB-H1` 多攒或少攒一个 W、W 不等它的 B，交错的热身、chunk 的顺序、丢了 $v$，F 不等前一段、B 不等后一段或自己的 F，一步用时只看第 0 级或漏了最后一级，空闲只算到这一级做完，最多存几个时先加后减或不除以 $v$；后面是闭式、计算题的两个函数、图的孪生的格式和读数，`_js` 的写法。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/pipeline-parallel.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'distributed/pipeline-parallel/';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const TITLE = '「流水线并行：GPipe、1F1B、交错调度、zero bubble 与 DualPipe」那一页';
const SLIDERS = ['调度', '流水线级数 p', 'micro-batch 数 m'] as const;
const KINDS = ['GPipe', '1F1B', '交错 1F1B（v = 2）', 'ZB-H1'] as const;
const PS = [2, 4, 8] as const;
const MS = [8, 16, 32] as const;
const WINDOW = ['2606.30634'] as const;
const KEYS = ['fwd', 'bwd', 'wgrad', 'idle'] as const;
type Key = (typeof KEYS)[number];
const LINES: Record<Key, string> = {
  fwd: "deps = [('F', j, k - 1)] if k > 0 else []",
  bwd: "deps = [('F', j, k)] + ([('B', j, k + 1)] if k < p * v - 1 else [])",
  wgrad: "deps = [('B', j, k)]",
  idle: 'return span, [span - sum(a[4] - a[3] for a in lane) for lane in runs]',
};

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, name: string) => fig.getByRole('slider', { name, exact: true });
/** 滑块先到最左边，再往右走 n 档 */
async function to(fig: Locator, name: string, n: number) {
  await slider(fig, name).press('Home');
  for (let i = 0; i < n; i++) await slider(fig, name).press('ArrowRight');
}
/** 一种设定：调度、p、m 的序号 */
async function set(fig: Locator, k: number, p: number, m: number) {
  await to(fig, '调度', k);
  await to(fig, '流水线级数 p', p);
  await to(fig, 'micro-batch 数 m', m);
}
const READS = ['fwd', 'bwd', 'wgrad', 'idle', 'share', 'rel', 'span', 'peak'] as const;
/** 读数；没有 W 那一行时 wgrad 是 null */
const reads = (fig: Locator) => fig.locator('.psx__read').evaluate((el, keys) => keys.map((k) => el.querySelector(`[data-v="${k}"]`)?.textContent ?? null), [...READS]);
/** KaTeX 的公式：按源码找 */
const tex = (loc: Locator, s: string) => expect(loc.locator('annotation[encoding="application/x-tex"]', { hasText: s }), s).not.toHaveCount(0);
const texOf = (loc: Locator, s: string) => loc.locator('annotation[encoding="application/x-tex"]').filter({ hasText: new RegExp(`^${s.replace(/[\\^$.*+?()[\]{}|]/g, '\\$&')}$`) });

/** 三个取值都在自己的格子里、只占一行（「交错 1F1B（v = 2）」最宽） */
async function inside(fig: Locator, at: string) {
  const vals = fig.locator('.viz-slider__value');
  const over = await vals.evaluateAll((els) => els.map((el) => el.scrollWidth - el.clientWidth));
  expect(over, at).toHaveLength(3);
  for (const o of over) expect(o, `${at}: value inside its column`).toBeLessThanOrEqual(0);
  const lines = await vals.evaluateAll((els) => els.map((el) => el.getBoundingClientRect().height / parseFloat(getComputedStyle(el).fontSize)));
  for (const h of lines) expect(h, `${at}: one line`).toBeLessThan(2);
}

test('every slider track is wider than 100px, every name and value fits, and the ends and the settings the page cites give the readouts', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  for (const name of SLIDERS) {
    expect((await slider(fig, name).boundingBox())!.width, name).toBeGreaterThan(100);
    expect((await fig.locator('.viz-slider__label span', { hasText: new RegExp(`^${name}$`) }).boundingBox())!.height, name).toBeLessThan(30);
  }
  const box = fig.locator('.psx');
  const at = async (k: number, p: number, m: number, want: readonly (string | null)[]) => {
    const tag = `${KINDS[k]} ${PS[p]} ${MS[m]}`;
    await set(fig, k, p, m);
    await expect(slider(fig, '调度'), tag).toHaveAttribute('aria-valuetext', KINDS[k]);
    await expect(slider(fig, '流水线级数 p'), tag).toHaveAttribute('aria-valuetext', String(PS[p]));
    await expect(slider(fig, 'micro-batch 数 m'), tag).toHaveAttribute('aria-valuetext', String(MS[m]));
    await expect(box, tag).toHaveAttribute('data-kind', ['gpipe', '1f1b', 'inter', 'zbh1'][k]);
    await expect(box, tag).toHaveAttribute('data-p', String(PS[p]));
    await expect(box, tag).toHaveAttribute('data-m', String(MS[m]));
    expect(await reads(fig), tag).toEqual(want);
    const [, , , idle, share, rel, span, peak] = want;
    await expect(box.locator('svg'), tag).toHaveAttribute('aria-label', `${KINDS[k]}，p = ${PS[p]}、m = ${MS[m]}：一步用时 ${span}，每级空闲 ${idle}，占一步的 ${share}，是理想时间 3m 的 ${rel}；每级最多同时存 ${peak}\u00a0个 micro-batch 的激活`);
    await expect(box.locator('.psx__lane'), tag).toHaveCount(PS[p]);
    await inside(fig, tag);
  };
  const rows = () => fig.locator('.psx__row-read').evaluateAll((els) => els.map((e) => e.textContent));
  const x8 = (s: string) => Array(8).fill(s).join('、');
  // 初值：GPipe、p = 4、m = 8
  await at(0, 1, 0, ['8', '16', null, '9', '27.3%', '3/8', '33', '8、8、8、8']);
  expect(await rows()).toEqual([
    '前向 F：每级 8 次、每次 1，共 8',
    '反向（B 和 W 一起）：每级 8 次、每次 2，共 16',
    '每级空闲（气泡）9，占一步的 27.3%，是理想时间 3m 的 3/8，就是 (p − 1)/m',
    '一步用时 33；每级最多同时存 8、8、8、8\u00a0个 micro-batch 的激活',
  ]);
  // 「图示」一节说到的四种调度（p = 4、m = 8）
  await at(1, 1, 0, ['8', '16', null, '9', '27.3%', '3/8', '33', '4、3、2、1']);
  await at(2, 1, 0, ['8', '16', null, '4.5', '15.8%', '3/16', '28.5', '5.5、4.5、3.5、2.5']);
  expect(await rows()).toEqual([
    '前向 F：每级 16 次、每次 1/2，共 8',
    '反向（B 和 W 一起）：每级 16 次、每次 1，共 16',
    '每级空闲（气泡）4.5，占一步的 15.8%，是理想时间 3m 的 3/16，就是 (p − 1)/(vm)',
    '一步用时 28.5；每级最多同时存 5.5、4.5、3.5、2.5\u00a0个 micro-batch 的激活（一个 chunk 的算 1/2 个）',
  ]);
  await at(3, 1, 0, ['8', '8', '8', '3', '11.1%', '1/8', '27', '4、4、4、4']);
  expect(await rows()).toEqual([
    '前向 F：每级 8 次、每次 1，共 8',
    'B（对输入的梯度）：每级 8 次、每次 1，共 8',
    'W（对权重的梯度）：每级 8 次、每次 1，共 8',
    '每级空闲（气泡）3，占一步的 11.1%，是理想时间 3m 的 1/8，就是 (p − 1)/(3m)',
    '一步用时 27；每级最多同时存 4、4、4、4\u00a0个 micro-batch 的激活',
  ]);
  // 对比题：p = 8、m = 32 的四种，再把 m 拖回 8
  await at(0, 2, 2, ['32', '64', null, '21', '17.9%', '7/32', '117', x8('32')]);
  await at(1, 2, 2, ['32', '64', null, '21', '17.9%', '7/32', '117', '8、7、6、5、4、3、2、1']);
  await at(2, 2, 2, ['32', '64', null, '10.5', '9.86%', '7/64', '106.5', '11.5、10.5、9.5、8.5、7.5、6.5、5.5、4.5']);
  await at(3, 2, 2, ['32', '32', '32', '7', '6.80%', '7/96', '103', x8('8')]);
  await at(0, 2, 0, ['8', '16', null, '21', '46.7%', '7/8', '45', x8('8')]);
  await at(2, 2, 0, ['8', '16', null, '10.5', '30.4%', '7/16', '34.5', '8、8、8、8、7.5、6.5、5.5、4.5']);
  await at(3, 2, 0, ['8', '8', '8', '7', '22.6%', '7/24', '31', x8('8')]);
  // 两头：p = 2、m = 8 的 GPipe，p = 2、m = 32 的 ZB-H1
  await at(0, 0, 0, ['8', '16', null, '3', '11.1%', '1/8', '27', '8、8']);
  await at(3, 0, 2, ['32', '32', '32', '1', '1.03%', '1/96', '97', '2、2']);
  expect(errors).toEqual([]);
});

/** 指着一个方块或图例的色块的中心：那里最上面的就是它（方块只按内部接指针），属于同一个 key */
async function pointAt(page: Page, el: Locator, key: Key, mobile: boolean) {
  await el.evaluate((e) => e.scrollIntoView({ block: 'center' }));
  const b = (await el.boundingBox())!;
  const xy = { x: b.x + b.width / 2, y: b.y + b.height / 2 };
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy), key).toMatch(new RegExp(`^psx__(act|chip) psx__act--${key}( psx__act--c1)?$`));
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.closest('[data-hl]')?.getAttribute('data-hl'), xy), key).toBe(key);
  if (mobile && b.width < 8) {
    // 触屏上 Chromium 会把点在不到 8px 宽的方块上的一下挪到旁边的方块（所以窄的方块有图例的色块可点）：
    // 这里把上面命中测试给出的那个方块当作点到的，按触屏的顺序发 pointerdown 和 click
    await el.dispatchEvent('pointerdown', { pointerType: 'touch', isPrimary: true, bubbles: true });
    await el.dispatchEvent('click', { detail: 1, bubbles: true });
  } else if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}
const blockOf = (fig: Locator, key: Key, n: number) => fig.locator(`.psx__set--${key} rect.psx__act`).nth(n);
const chipOf = (fig: Locator, key: Key) => fig.locator(`.psx__set--${key} rect.psx__chip`);

test('each readout row lights its group and its code line, and pointing at a block or a legend chip lights the row', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  // 每个 key 在图里挂一组（那一类的全部方块、方块里的数字、图例里的色块）、一行读数、解法里的一行；最后一行读数没有 key。W 只在 ZB-H1 里有
  for (const key of KEYS) {
    const fig = await open(page);
    if (key === 'wgrad') await set(fig, 3, 1, 0);
    const row = fig.locator(`.psx__row-read[data-hl="${key}"]`);
    await row.scrollIntoViewIfNeeded();
    await point(row, mobile);
    await expect(fig.locator(`.psx__set--${key}`), key).toHaveAttribute('data-hl-on', '');
    await expect(fig.locator('[data-hl-on]'), key).toHaveCount(2);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(3);
    await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`), key).toContainText(LINES[key]);
    const shown = key === 'wgrad' ? KEYS : (['fwd', 'bwd', 'idle'] as const);
    for (const p of shown) await expect(fig.locator(`.psx__pair--${p}`), `${key} ${p}`).toHaveCSS('opacity', p === key ? '1' : '0.25');
  }
  const fig = await open(page);
  const lit = fig.locator('.psx__row-read[data-hl-on]');
  const go = async (el: Locator, key: Key, tag: string) => {
    await pointAt(page, el, key, mobile);
    await expect(lit, tag).toHaveAttribute('data-hl', key);
    await expect(lit, tag).toHaveCount(1);
  };
  // 默认（GPipe、p = 4、m = 8）：每一类的第一块、最后一块和图例的色块；触屏上再点一次同一个 key 会取消，所以相邻两次指的 key 都不一样
  for (const [key, n] of [['fwd', 0], ['bwd', 0], ['idle', 0], ['fwd', -1], ['idle', -1], ['bwd', -1]] as const) await go(blockOf(fig, key, n), key, `block ${key} ${n}`);
  for (const key of ['fwd', 'bwd', 'idle'] as const) await go(chipOf(fig, key), key, `chip ${key}`);
  // ZB-H1、p = 8、m = 32：每个方块只有 352/103 宽；W 的方块和色块
  await set(fig, 3, 2, 2);
  for (const [key, n] of [['wgrad', 0], ['bwd', 5], ['wgrad', -1], ['idle', 3], ['fwd', 40]] as const) await go(blockOf(fig, key, n), key, `zb block ${key} ${n}`);
  for (const key of ['wgrad', 'idle', 'fwd', 'bwd'] as const) await go(chipOf(fig, key), key, `zb chip ${key}`);
  // 交错、p = 8、m = 32：一个 chunk 的前向只有 1/2，最窄的方块；第二个 chunk 的方块
  await set(fig, 2, 2, 2);
  await go(fig.locator('.psx__set--fwd rect.psx__act--c1').first(), 'fwd', 'inter c1');
  await go(blockOf(fig, 'bwd', 7), 'bwd', 'inter bwd');
  await go(fig.locator('.psx__set--fwd rect.psx__act:not(.psx__act--c1)').nth(9), 'fwd', 'inter c0');
  // 代码的一行也点亮图里的那一组
  await point(page.locator(`${CODE} .ac__ln[data-hl="idle"] span`).first(), mobile);
  await expect(fig.locator('.psx__set--idle')).toHaveAttribute('data-hl-on', '');
  // 方块和色块只按内部接指针，字和轴不接
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  await set(fig, 0, 1, 0);
  for (const sel of ['rect.psx__act', 'rect.psx__chip']) expect(await pe(fig.locator(sel).first()), sel).toBe('fill');
  for (const sel of ['text.psx__title', 'text.psx__lane', 'text.psx__name', 'text.psx__tick', 'text.psx__mb', 'line.psx__axis']) expect(await pe(fig.locator(sel).first()), sel).toBe('none');
});

test('the blocks take their colours, and pointing lights a group in --link-hl at 1.5px in both themes', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'fillOpacity' | 'strokeWidth' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const CLEAR = 'rgba(0, 0, 0, 0)';
  for (const scheme of ['dark', 'light'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    const fig = await open(page);
    const [accent, latent, ok, muted, surface, hl] = await Promise.all(['--accent', '--viz-latent', '--ok', '--viz-muted', '--surface', '--link-hl'].map((t) => tokenColor(page, t)));
    for (const c of [accent, latent, ok, muted]) expect(hl, scheme).not.toBe(c);
    const COLOR: Record<Key, string> = { fwd: accent, bwd: ok, wgrad: latent, idle: muted };
    const OPACITY: Record<Key, string> = { fwd: '1', bwd: '1', wgrad: '1', idle: '0.3' };
    await set(fig, 3, 1, 0);
    for (const k of KEYS) {
      for (const el of [blockOf(fig, k, 0), blockOf(fig, k, -1), chipOf(fig, k)]) {
        expect([await style(el, 'fill'), await style(el, 'fillOpacity'), await style(el, 'stroke'), await style(el, 'strokeWidth')], `${scheme} ${k}`).toEqual([COLOR[k], OPACITY[k], surface, '0.5px']);
      }
    }
    await expect(fig.locator('.psx__key text')).toHaveText(['前向 F', 'B（对输入的梯度）', 'W（对权重的梯度）', '空闲']);
    expect(await style(fig.locator('[data-v="span"]'), 'color'), scheme).toBe(accent);
    const row = (key: Key) => fig.locator(`.psx__row-read[data-hl="${key}"]`);
    for (const k of KEYS) await expect(row(k), scheme).toHaveCSS('background-color', CLEAR);
    // 真的用指针指着一块 B：这一类的方块和色块描 1.5px 的 --link-hl，填色不变；别的类不描
    await pointAt(page, blockOf(fig, 'bwd', 3), 'bwd', mobile);
    for (const el of [blockOf(fig, 'bwd', 0), blockOf(fig, 'bwd', -1), chipOf(fig, 'bwd')]) {
      await expect(el, scheme).toHaveCSS('stroke', hl);
      await expect(el, scheme).toHaveCSS('stroke-width', '1.5px');
      expect(await style(el, 'fill'), scheme).toBe(ok);
    }
    for (const k of ['fwd', 'wgrad', 'idle'] as const) expect(await style(blockOf(fig, k, 0), 'stroke'), `${scheme} ${k}`).toBe(surface);
    await expect(row('bwd'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(row('fwd'), scheme).toHaveCSS('background-color', CLEAR);
    for (const k of KEYS) await expect(fig.locator(`.psx__pair--${k}`), `${scheme} ${k}`).toHaveCSS('opacity', k === 'bwd' ? '1' : '0.25');
    for (const k of ['fwd', 'wgrad', 'idle'] as const) await expect(fig.locator(`.psx__set--${k}`), `${scheme} ${k}`).toHaveCSS('opacity', '0.25');
    // 交错：第二个 chunk 的方块半透明，空闲的方块 0.3
    await pointAt(page, chipOf(fig, 'idle'), 'idle', mobile);
    await expect(blockOf(fig, 'idle', 0), scheme).toHaveCSS('stroke', hl);
    await set(fig, 2, 1, 0);
    const c1 = fig.locator('.psx__set--fwd rect.psx__act--c1').first();
    expect([await style(c1, 'fill'), await style(c1, 'fillOpacity')], scheme).toEqual([accent, '0.55']);
    const b1 = fig.locator('.psx__set--bwd rect.psx__act--c1').first();
    expect([await style(b1, 'fill'), await style(b1, 'fillOpacity')], scheme).toEqual([ok, '0.55']);
  }
});

/** 出了画板的字、压在一起的字 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.psx svg').evaluate((svg: SVGSVGElement) => {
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
    // 图例的名字不压在色块上
    for (const t of svg.querySelectorAll<SVGTextElement>('text.psx__name')) {
      const b = t.getBBox();
      for (const r of svg.querySelectorAll<SVGRectElement>('rect.psx__chip')) {
        const c = r.getBBox();
        if (b.x < c.x + c.width && c.x < b.x + b.width && b.y < c.y + c.height && c.y < b.y + b.height) out.push(`${t.textContent} 压住色块`);
      }
    }
    return out;
  });
}

test('the figure fits, the lanes and the axis carry their labels, the blocks hold their micro-batch only where they fit, and no label leaves the board or covers another', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  await expect(fig.locator('text.psx__title')).toHaveText('每一级在一步里做什么（GPipe，横轴是时间）');
  await expect(fig.locator('text.psx__lane')).toHaveText(['第 0 级', '第 1 级', '第 2 级', '第 3 级']);
  await expect(fig.locator('text.psx__tick')).toHaveText(['0', '5', '10', '15', '20', '25', '30', '时间（前向 T_F = 1，示意）']);
  await expect(fig.locator('.psx__key text')).toHaveText(['前向 F', '反向（B 和 W 一起）', '空闲']);
  // m = 8、不是交错的调度时每个方块里写着第几个 micro-batch：4 级各 16 个
  await expect(fig.locator('text.psx__mb')).toHaveCount(64);
  await expect(fig.locator('.psx__set--fwd text.psx__mb').first()).toHaveText('0');
  await expect(fig.locator('.psx__set--bwd text.psx__mb').last()).toHaveText('7');
  await expect(fig.locator('.psx__note')).toContainText('m = 8 时 GPipe、1F1B 和 ZB-H1 的方块里写着第几个 micro-batch（从 0 数），交错的方块太窄，不写。');
  for (const [k, p, m, labels] of [[0, 1, 0, 64], [3, 1, 0, 96], [2, 1, 0, 0], [2, 2, 2, 0], [0, 0, 2, 0], [3, 2, 0, 192], [1, 2, 1, 0]] as const) {
    await set(fig, k, p, m);
    const tag = `${k} ${p} ${m}`;
    await expect(fig.locator('text.psx__mb'), tag).toHaveCount(labels);
    expect(await stray(fig), tag).toEqual([]);
  }
  await expect(fig.locator('text.psx__tick')).toHaveText(['0', '10', '20', '30', '40', '50', '60', '时间（前向 T_F = 1，示意）']);
  await expectFiguresFit(page);
});

test('the code is the 手撕 of the page, the page has six questions, and every number in the answers, the prose and the callout is there', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/distributed/pipeline_schedules.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def gpipe(p, m):');
  for (const t of ['def one_f_one_b(p, m, split=False):', 'f = min(m, p - r)', 'if len(waiting) > r:', 'def interleaved(p, m, v=2):', 'f = min(v * m, 2 * (p - r - 1) + (v - 1) * p)', 'def simulate(order, dur, v=1):', 'raise ValueError(DEADLOCK)', 'def bubble(runs):', "def peak_in_flight(runs, v=1, last='B'):", 'out.append(Fraction(most, v))'])
    await expect(code, t).toContainText(t);
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 6 个 @step，加上第 1 步之前的 def 一行
  expect(await code.locator('.ac__ln[data-hl]').evaluateAll((els) => els.map((el) => el.getAttribute('data-hl')))).toEqual(['fwd', 'bwd', 'wgrad', 'idle']);
  for (const t of ['def _check_pm', 'def _check_inter', 'def _check_order', 'def _js', 'def _num', 'def _int', 'def run', 'def closed_form', 'def micro_batches', 'def p2p_bytes', 'def figure_readouts', 'DEADLOCK =', 'DURATIONS']) await expect(code, t).not.toContainText(t);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  for (const [type, n] of [['概念', 2], ['计算', 1], ['对比', 1], ['开放', 1], ['手撕', 1]] as const) await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  const q = (id: string) => page.locator(`#interview .qi[data-qid="pipe-${id}"]`);
  const item = (id: string, label: string) => q(id).locator('.answer__body li').filter({ hasText: label });
  const has = async (loc: Locator, texts: readonly string[], maths: readonly string[] = []) => {
    for (const s of texts) await expect(loc, s).toContainText(s);
    for (const s of maths) await tex(loc, s);
  };
  // 对比题：每一条答案里的数钉在它自己的那一条上
  await expect(q('compare').locator('.qi__fig')).toHaveCount(1);
  await expect(q('compare').locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  await has(item('compare', '在图上看。'), [
    'GPipe 一步 117，每级空 21，占一步的 17.9%，是理想时间',
    '的 7/32，每级都存 32 个',
    '1F1B 的一步、空闲一样，第 0 级存 8 个，往后每级少一个，最后一级 1 个',
    '交错 1F1B 一步 106.5，每级空 10.5，占 9.86%，是理想时间的 7/64，第 0 级存 11.5 个（一个 chunk 算半个），最后一级 4.5 个',
    'ZB-H1 一步 103，每级空 7，占 6.80%，是理想时间的 7/96，每级都存 8 个',
    '拖回 8，GPipe 每级空的还是 21，占一步的 46.7%；交错的第 0 到 3 级都是 8 个',
  ]);
  await expect(texOf(item('compare', '在图上看。'), '3m = 96')).toHaveCount(1);
  await has(item('compare', 'GPipe 和 1F1B。'), ['第 0 级只有 GPipe 的 1/4', '2104.04473 v5 §2.2.1 用 PipeDream-Flush']);
  await has(item('compare', '交错。'), ['个 micro-batch 的激活', '§5.3.2 在 96 张卡上比较 GPT-3 175B 的吞吐（图 12）'], ['(p - 1)/v']);
  await has(item('compare', '峰值激活和 1F1B 一样'), ['峰值不变'], ['(i - 1)M_W', 'M_W < M_B', '(2p - 1)M_B']);
  await has(item('compare', '怎么选。'), ['见「Batch 大小与梯度噪声尺度：临界 batch 与换 batch 的规则」那一页'], ['m = B/(N_{\\text{DP}}\\,b)']);
  // 计算题
  await has(item('calc', 'micro-batch 数。'), ['是 '], ['m = 512/16 = 32']);
  await has(item('calc', '按这里的记账'), ['还占一步的 17.9%'], ['(p - 1)/m = 7/32 = 21.875\\%', 'm + p - 1 = 39', '7/39 = 17.9\\%', 'M \\ge 4K']);
  await has(item('calc', '本页算的）'), [], ['(p - 1)/(vm) = 7/64 = 10.9375\\%', '7/71 = 9.86\\%', '7/96 = 7.29\\%', '7/103 = 6.80\\%', '3mT_F']);
  await has(item('calc', '将近一半的时间空着'), ['（占 30.4%）', '（占 22.6%）'], ['7/8 = 87.5\\%', '7/15 = 46.7\\%', '7/16 = 43.75\\%', '7/24 = 29.2\\%']);
  await has(item('calc', '点对点传的量。'), ['是 64 MiB（67.1 MB', '共 4 GiB', '8 GiB（§2.2.2）', '8 MiB', '吞吐最多高 11%'], ['bsh = 1\\times4096\\times8192 = 2^{25}', 'bsh/t']);
  // bubble 题
  await has(q('bubble'), ['一步从 33 变成 54', '一步还是 33，每级多存一个', '（本页的读法）', 'torch 2.12.0 和 2.15.0', '1B1F'], ['t_{pb} = (p - 1)(t_f + t_b)', '(p - 1)/(m + p - 1)', 'O((K - 1)/(M + K - 1))', '\\min(m, p - r)', 'O\\big(mb + \\tfrac{L}{p}\\,b\\big)', 'O(mbL)', 'M \\ge 4K']);
  // zero bubble 题
  await has(q('zero-bubble'), ['最多比 1F1B 高 23%', '最多高 31%', '1.5B 到 28.3B', '7% 到 55%', '1F1B 的 1/2', '降到 1/3 时吞吐相当', '代价只是级间的通信翻倍', 'ZB1P', '本页的测试核对', '最多 32 张 A100（4 个节点'], ['(p - 1)(T_F + T_B + T_W)', '(p - 1)(T_F + T_B - T_W)', 'M_B = sb(34h + 5as)', 'M_W = 32sbh', '(p - i + 1)M_B + (i - 1)M_W', '(2p - 1)M_B', 'T_W < T_F < T_B']);
  // DualPipe 题
  await has(q('dualpipe'), ['2048 张 H800（每个节点 8 张）', '16 路流水线并行、跨 8 个节点的 64 路专家并行', '约为 1:1', '20 个 SM', '8 个 PP rank、20 个 micro-batch', '1.16 到 2.34 倍', '最多降到原来的一半', '13 亿参数的 GPT-2', '最多是数据并行的 5 倍', '最多提高到 20 倍', '64 张 V100 上、38 亿参数', '（5 位作者，只看了摘要）', '最多 100 亿参数', 'ScheduleDualPipeV'], ['(PP - 1)(F + B)', '(PP - 1)(F + B - 2W)', '(\\tfrac{PP}{2} - 1)(F\\&B + B - 3W)', 'PP + 1', '1/PP', 'T_B + T_W']);
  for (const s of ['摘要说，PipeDream-2BW 不管流水线多深', '摘要说，延迟一步时退化多少主要看优化器', '摘要说，它还提出一种和优化器无关'])
    await expect(item('dualpipe', '追问：能不能不 flush'), s).toContainText(s);
  // 手撕题：答案里的代码
  await has(q('handwrite'), ["def peak_in_flight(runs, last='B'):", "raise ValueError('deadlock')", 'Fraction', 'sorted', 'torch 2.12.0、2.15.0'], ['cp + r', 't_f/v']);
  const article = page.locator('.prose');
  await has(article, [
    '见「激活显存与重计算：每层激活的账、选择性重算与 offload」那一页。',
    '见「张量并行与序列并行：Megatron 的列切、行切与 SP」那一页。',
    '见「集合通信与数据并行：通信原语、all-reduce 的算法与 DDP 的分桶」那一页。',
    '见「ZeRO-1/2/3 与 FSDP」那一页。',
    '2104.04473 v5 §3.2 的 Takeaway #1',
    '一步 33，每级空 9，占一步的 27.3%，是理想时间',
    '每级最多存 4、3、2、1 个；交错 1F1B 一步 28.5，每级空 4.5；ZB-H1 一步 27，每级空 3，是 1F1B 的三分之一，每级都存 4 个',
    '图是示意：前向',
    'DualPipe 不在图里，2412.19437 v2 用图 5 的一个例子（8 个 PP rank、20 个 micro-batch）画出整个调度。',
    '124 层的量（本页的测试用模拟核对）',
    '本页的 ZB-H1 规则',
    '占一步的比例离四舍五入的中点最近的是',
  ], ['t_{pb} &= (p - 1)(t_f + t_b)', '\\frac{t_{pb}}{t_{id}} &= \\frac{p - 1}{m}', '\\frac{t_{pb}^{\\text{int}}}{t_{id}} &= \\frac1v\\cdot\\frac{p - 1}{m}', 'L\\Big(1 + \\frac{p - 1}{pv}\\Big)', '\\text{ZB-H1} &= (p - 1)(T_F + T_B - T_W)', 'm = \\frac1b\\cdot\\frac{B}{N_{\\text{DP}}}', '2(p - r - 1) + (v - 1)p', '7/39 = 17.948\\ldots\\%']);
  // 速览的三个数
  await expect(page.locator('#overview .stat__v')).toHaveText(['(p − 1)/m', '1/v', '1/3']);
  // 2026 年 6 月以后的论文只在答案里，速览、正文（含说明框）和图里都没有
  for (const id of WINDOW) {
    await expect(article, id).not.toContainText(id);
    await expect(page.locator('#overview'), id).not.toContainText(id);
    await expect(page.locator(FIG), id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
  // PP 的详解就是本页
  await expect(page.locator('#gl-pp')).toContainText('Pipeline Parallelism · 流水线并行');
  await expect(page.locator('#gl-pp .gl-pop__link')).toHaveCount(0);
});

test('the notation names the clashes with five pages, and those pages name this one', async ({ page }) => {
  await page.goto(URL);
  const note = page.locator('.prose p').filter({ hasText: '记号。' });
  await expect(note).toHaveCount(1);
  for (const s of [
    '「激活显存与重计算：每层激活的账、选择性重算与 offload」那一页照 2205.05198 把交错的 chunk 数记作',
    '（论文的 interleaving stages，就是本页的',
    '「张量并行与序列并行：Megatron 的列切、行切与 SP」那一页的',
    '是 MLP 的第二个矩阵',
    '「集合通信与数据并行：通信原语、all-reduce 的算法与 DDP 的分桶」那一页的',
    '「ZeRO-1/2/3 与 FSDP」那一页的',
    '是每个参数的优化器状态占的字节数',
    '「参数量与 FLOPs（6ND）」那一页的',
    '「Batch 大小与梯度噪声尺度：临界 batch 与换 batch 的规则」那一页的',
    '的动作里 B 是整个反向，I 是对输入的梯度，W 是对权重的梯度',
  ])
    await expect(note, s).toContainText(s);
  for (const s of ['N_{\\text{DP}}', 'B = N_{\\text{DP}}\\,b\\,m', 'T_B + T_W', 'F\\&B', 't_{pb}', 't_{id}', 'PP']) await tex(note, s);
  const CASES = [
    ['distributed/activation-recompute/', `${TITLE}照 Megatron 的写法把交错的 chunk 数记作`],
    ['distributed/activation-recompute/', `四种调度怎样排、每级最多同时存几个 micro-batch 的激活，见${TITLE}，那一页把交错的 chunk 数记作`],
    ['distributed/tensor-parallel/', `${TITLE}的`],
    ['distributed/collectives-ddp/', `${TITLE}的`],
    ['distributed/zero-fsdp/', `${TITLE}的`],
  ] as const;
  for (const [p, text] of CASES) {
    await page.goto(p);
    await expect(page.locator('.prose p').filter({ hasText: text }), `${p} ${text}`).toHaveCount(1);
  }
  await page.goto('distributed/collectives-ddp/');
  await expect(page.locator('#interview li').filter({ hasText: `（流水线并行，见${TITLE}）` })).toHaveCount(1);
});

test('activation-recompute lists it as related both ways and points here, and it is the fifth page of the module', async ({ page }) => {
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['activation-recompute']);
  await page.goto('distributed/activation-recompute/');
  await expect(page.locator('#related a[href$="distributed/pipeline-parallel/"]')).toHaveCount(1);
  await page.goto('distributed/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 5)).toEqual(['collectives-ddp', 'zero-fsdp', 'tensor-parallel', 'activation-recompute', 'pipeline-parallel']);
  await expect(page.locator('article[data-topic="pipeline-parallel"]')).toContainText('6 道面试题 · 含手撕');
  // 首页的「分布式训练 / Infra」卡片：5 个知识点、6 + 6 + 6 + 5 + 6 = 29 道题
  await page.goto('');
  await expect(page.locator('a[data-module="distributed"]')).toContainText('5 个知识点 · 29 题');
});
```

指方块之前先用 `elementFromPoint` 确认方块中心最上面的就是它自己。手机上不到 8px 宽的方块（`ZB-H1` 和交错在 $p = 8$、$m = 32$ 时）不用 `touchscreen.tap`：Chromium 会把点在这么窄的方块上的一下挪到旁边的方块（规划时 `ZB-H1` 的第 40 个前向就点亮了 W，所以图例给每一类留了色块），spec 对命中测试给出的那个方块按触屏的顺序发 `pointerdown`（`pointerType: 'touch'`）和 `click`。

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/pipeline-parallel.spec.ts`
Expected：`140 page(s) built`；`14 failed`（页面还不存在；用到图的测试要等到 `test.slow()` 的超时）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/distributed/pipeline-parallel.mdx`（`updated` 换成实施当天）：

````markdown
---
title: 流水线并行：GPipe、1F1B、交错调度、zero bubble 与 DualPipe
module: distributed
order: 5
summary: 流水线并行把模型的层按顺序切成 p 级、放到不同的卡上，一个 batch 切成 m 个 micro-batch 依次流过各级，相邻两级之间只点对点传激活和它的梯度。一步开头后面的级在等前向、末尾前面的级在等反向，这段空闲叫 bubble。GPipe 先做完所有前向再做反向，bubble 是理想时间的 (p − 1)/m，每级要存 m 个 micro-batch 的激活；1F1B 热身以后前向、反向交替，bubble 一样大，每级最多存 p 个。交错调度让每张卡放 v 个不相邻的 chunk，bubble 降到原来的 1/v，点对点通信是原来的 v 倍。zero bubble 把反向拆成对输入的梯度和对权重的梯度，后者只等本级，可以挪去填空；前向和这两部分一样长时，不多占显存就能把 bubble 降到 1F1B 的三分之一。DeepSeek-V3 的 DualPipe 从两头同时送 micro-batch，把计算和通信重叠起来。
keyPoints:
  - 'bubble（2104.04473 v5 §2.2.1）：$p$ 级流水线、一步 $m$ 个 micro-batch，开头 $p - 1$ 个前向、末尾 $p - 1$ 个反向的时间里总有级空着，$t_{pb} = (p - 1)(t_f + t_b)$，是理想时间 $m(t_f + t_b)$ 的 $(p - 1)/m$，占一步的 $(p - 1)/(m + p - 1)$（1811.06965 v5 §2.3 写作 $O((K - 1)/(M + K - 1))$）。所以要 $m \gg p$；$m$ 由全局 batch 定，$m = B/(N_{\text{DP}}\,b)$（§3.1）。'
  - '1F1B（2006.09503 v3 §3.2 的 PipeDream-Flush）：热身时各级做的前向不一样多，然后一个前向、一个反向交替。bubble 和 GPipe 一样大，但每级最多同时存 $p$ 个 micro-batch 的激活，GPipe 要存 $m$ 个（2104.04473 v5 §2.2.1）。本页让第 $r$ 级（从 0 数）先做 $\min(m, p - r)$ 个前向，它就最多存这么多；`torch` 2.12.0 和 2.15.0 的 `Schedule1F1B` 也这样排，要求 $m \ge p$。'
  - '交错 1F1B（2104.04473 v5 §2.2.2）：每张卡放 $v$ 个不相邻的 chunk，bubble 降到 $(p - 1)/(vm)$，要求 $m$ 是 $p$ 的倍数，点对点通信也是原来的 $v$ 倍；第一级最多存 $L(1 + (p - 1)/(pv))$ 层的激活（2205.05198 v1 §4.2.3，那篇把 $v$ 记作 $m$）。'
  - 'zero bubble（2401.10241 v1）：反向拆成对输入的梯度 B 和对权重的梯度 W，W 只等本级的 B，可以挪去填空。$T_F = T_B = T_W$ 时 `ZB-H1` 的 bubble 是 1F1B 的三分之一、峰值激活一样；`ZB-H2` 多存激活，bubble 为 0，还要去掉 optimizer step 之间的同步，改成事后校验。'
  - 'DualPipe（2412.19437 v2 §3.2.1）：从流水线两头同时送 micro-batch，一对前向、反向 chunk 里把计算和 all-to-all、PP 的通信重叠起来。表 2 的 bubble 是 $(\tfrac{PP}{2} - 1)(F\&B + B - 3W)$，参数存两份，激活是 $PP + 1$（1F1B 是 $PP$）。'
stats:
  - { value: "(p − 1)/m", label: "GPipe 和 1F1B 的 bubble 占理想时间的比例，p 是级数，m 是一步的 micro-batch 数（2104.04473 v5 §2.2.1）" }
  - { value: "1/v", label: "交错调度每张卡放 v 个 chunk，bubble 降到原来的 1/v，点对点通信是原来的 v 倍（2104.04473 v5 §2.2.2）" }
  - { value: "1/3", label: "前向、对输入的梯度、对权重的梯度一样长时，不多占显存的 zero bubble 调度把 bubble 降到 1F1B 的 1/3（2401.10241 v1 §2.1）" }
questions:
  - id: pipe-bubble
    type: 概念
    q: 流水线并行的 bubble 是怎么来的？GPipe 的 bubble 有多大，1F1B 为什么 bubble 一样大、激活显存却小得多？
    a: |
      - **怎么切。** 模型的层按顺序切成 $p$ 段，叫 $p$ 级，第 $r$ 级（从 0 数）放在一张卡上；一个 batch 切成 $m$ 个 micro-batch，前向从第 0 级流到第 $p - 1$ 级，反向倒着流回来，相邻两级之间点对点传激活和它的梯度。每个 micro-batch 的反向用它前向时的那份参数，一步末尾把 $m$ 个 micro-batch 的梯度累加起来，再一起更新参数（1811.06965 v5 §2.2）。
      - **bubble。** 2104.04473 v5 §2.2：为了让 optimizer step 严格同步，每一步末尾要等流水线排空（pipeline flush），开头和末尾都有卡空着，这段时间叫 pipeline bubble。GPipe 先做完 $m$ 个前向再做 $m$ 个反向，开头 $p - 1$ 个前向、末尾 $p - 1$ 个反向的时间里总有级在等：$t_{pb} = (p - 1)(t_f + t_b)$，理想时间是 $m(t_f + t_b)$，bubble 是理想时间的 $(p - 1)/m$（§2.2.1），按占一步的比例算是 $(p - 1)/(m + p - 1)$，就是 1811.06965 v5 §2.3 的 $O((K - 1)/(M + K - 1))$。
      - **1F1B。** 1806.03377 v1 §3.3：PipeDream 进入稳态以后每一级交替做一个前向、一个反向，叫 1F1B。2006.09503 v3 §3.2 的 PipeDream-Flush 用 PipeDream 的 1F1B 顺序，只存一份权重，定期 flush 流水线。论文没写热身做几个前向；本页让第 $r$ 级先做 $\min(m, p - r)$ 个（热身），然后一个反向、一个前向交替，前向做完以后把剩下的反向做完（`torch` 2.12.0 和 2.15.0 的 `Schedule1F1B` 也这样排，源码里把稳态叫 1B1F）。2104.04473 v5 §2.2.1 说 bubble 的时间和 GPipe 一样，但还没做反向、要存着激活的 micro-batch 最多是流水线的级数，GPipe 要存 $m$ 个；$m \gg p$ 时 1F1B 的激活显存小得多。
      - **为什么一样大。** 每一级在一步里都做 $m$ 个前向和 $m$ 个反向。最后一级要等前面 $p - 1$ 级把第一个前向传过来，第 0 级做完最后一个反向之前，要等它从后面 $p - 1$ 级传回来；1F1B 只改了中间前向、反向的先后，开头和末尾这两段等待一样长（本页的读法）。本页的图里，GPipe 和 1F1B 在每个设定上的一步用时、每级空闲都一样。
      - **GPipe 怎样省激活。** 1811.06965 v5 §2.3：每张卡只存各级边界上的输出，反向时重算本级的前向，峰值激活降到 $O\big(mb + \tfrac{L}{p}\,b\big)$，不切、不重算时是 $O(mbL)$（这里换成了本页的字母，一条流水线一步 $mb$ 条序列，每级 $L/p$ 层）。论文说它的实验里 $M \ge 4K$ 时 bubble 几乎可以忽略，部分是因为反向时的重算可以提前排、不用等前面的层传来的梯度。
      - **追问：为什么热身是 $p - r$ 个？** 第 $r$ 级做完一个 micro-batch 的前向，到它的反向传回第 $r$ 级，中间隔着后面 $p - r - 1$ 级的前向和反向；稳态里这段时间第 $r$ 级要接着做别的 micro-batch，才不空着，所以要同时有 $p - r$ 个在途（本页的读法）。按本页图里的单位时间（前向 1、整个反向 2），热身少做一个（第 $r$ 级 $p - r - 1$ 个，最后一级还是 1 个），$p = 4$、$m = 8$ 时一步从 33 变成 54；多做一个，一步还是 33，每级多存一个 micro-batch 的激活（本页的测试核对）。
  - id: pipe-calc
    type: 计算
    q: 一个 Transformer 用 $p = 8$ 级流水线训练，数据并行 $N_{\text{DP}} = 16$，micro-batch 大小 $b = 1$，全局 batch $B = 512$ 条序列，$s = 4096$，$h = 8192$，激活按 BF16 传。每条流水线一步有几个 micro-batch？不计传输，GPipe 和 1F1B 的 bubble 是理想时间的几分之几、占一步的多少？$v = 2$ 的交错调度和 `ZB-H1`（$T_F = T_B = T_W$）呢？$B$ 降到 128 呢？相邻两级之间每个 micro-batch 传多少字节？
    a: |
      - **micro-batch 数。** 2104.04473 v5 §3.1：$m = \frac1b\cdot\frac{B}{N_{\text{DP}}}$（论文把 $N_{\text{DP}}$ 记作 $d$），$m = 512/16 = 32$，是 $p$ 的 4 倍。
      - **GPipe 和 1F1B。** bubble 是理想时间的 $(p - 1)/m = 7/32 = 21.875\%$；一步是 $m + p - 1 = 39$ 个 $t_f + t_b$，bubble 占 $7/39 = 17.9\%$。1F1B 的 bubble 一样大（§2.2.1）。1811.06965 v5 §2.3 说它的实验里 $M \ge 4K$ 时 bubble 几乎可以忽略，按这里的记账，$m = 4p$ 时还占一步的 17.9%。
      - **交错和 `ZB-H1`。** $v = 2$ 时是 $(p - 1)/(vm) = 7/64 = 10.9375\%$，占一步的 $7/71 = 9.86\%$（$m = 32$ 是 $p$ 的倍数，满足 §2.2.2 的条件）。`ZB-H1` 每级空 $(p - 1)T_F$，理想时间是 $3mT_F$，是 $7/96 = 7.29\%$，占一步的 $7/103 = 6.80\%$（2401.10241 v1 表 2 在 $T_F = T_B = T_W$ 时的值，本页算的）。
      - **$B = 128$。** $m = 8$，和 $p$ 一样：GPipe 和 1F1B 是 $7/8 = 87.5\%$，占一步的 $7/15 = 46.7\%$，将近一半的时间空着；交错是 $7/16 = 43.75\%$（占 30.4%），`ZB-H1` 是 $7/24 = 29.2\%$（占 22.6%）。$m$ 要比 $p$ 大好几倍，bubble 才小。
      - **点对点传的量。** §3.2：相邻两级之间每个 micro-batch 前向传 $bsh$ 个元素的激活，反向传同样大的梯度。$bsh = 1\times4096\times8192 = 2^{25}$，BF16 每个 2 字节，是 64 MiB（67.1 MB，1 MiB 是 $2^{20}$ 字节）。一步里每对相邻的级前向、反向各传 32 次，共 4 GiB；交错时是 $v$ 倍，8 GiB（§2.2.2）。开了 $t = 8$ 的张量并行时，§4.1 的 scatter/gather 让每张卡只传 $bsh/t$，8 MiB，下一级再在节点内 all-gather；§5.7 说通信多的调度（大 batch 加交错）因此吞吐最多高 11%。
  - id: pipe-zero-bubble
    type: 概念
    q: zero bubble 把反向拆成哪两部分？为什么对权重的梯度可以往后放，`ZB-H1`、`ZB-H2`、`ZB-V` 各省下多少 bubble、多用多少显存？
    a: |
      - **拆开反向。** 2401.10241 v1 §1：一层 $y = f(x, W)$ 的反向要算两样，对输入的梯度（记作 B）和对参数的梯度（记作 W），前向记作 F。前一级的 B 要等这一级的 B 传回来，所以 F 和 B 在各级之间是串着的；W 只要在同一级同一个 micro-batch 的 B 之后，什么时候做都行（§2）。所以可以把 W 挪到原本空着的地方。
      - **`ZB-H1`。** §2.1：大体按 1F1B 排，按热身的个数调整 W 开始的位置，每个 worker 在途的 micro-batch 一样多，峰值显存不超过 1F1B。表 2：1F1B 的 bubble 是 $(p - 1)(T_F + T_B + T_W)$，`ZB-H1` 是 $(p - 1)(T_F + T_B - T_W)$；§2 假设 $T_F = T_B = T_W$，这时是三分之一。本页的 `ZB-H1` 按 1F1B 的顺序做 F 和 B，第 $r$ 级攒着的 W 多于 $r$ 个时做最早的那个（本页的规则，要 $m \ge p$），模拟出来正是表 2 的数，换成三组 $T_W < T_F < T_B$ 的单位时间也是（本页的测试核对）；它和 `torch` 2.12.0、2.15.0 的 `ScheduleInterleavedZeroBubble` 按每张卡一个 stage 排出来的顺序一样（`torch` 把 B 叫 I，文档字符串说这个类实现的是论文的 `ZB1P`；论文 §5.1 的 `ZB-1p` 是把激活限制在 $pM_B$ 时自动搜出来的调度）。
      - **显存。** §2.3：为一个 B 存的激活记作 $M_B$、为一个 W 存的记作 $M_W$，第 $i$ 个 worker（从 1 数）存 $(p - i + 1)M_B + (i - 1)M_W$，峰值是 $pM_B$，和 1F1B 一样。表 1 按层算 $M_B = sb(34h + 5as)$、$M_W = 32sbh$，W 要的比 B 少。本页的图把只等 W 的 micro-batch 也算一个，所以每级都是 $p$ 个。
      - **`ZB-H2`。** §2.2：允许比 1F1B 多存激活、micro-batch 够多时，热身多做几个 F 填满第一个 B 之前的空，末尾重排 W，梯形变成平行四边形，单位时间相等时 bubble 为 0；表 2 的峰值是 $(2p - 1)M_B$。这要去掉 optimizer step 之间的同步（§2.2），§4 把事先的同步换成事后的校验：每级把部分归约的全局状态传给下一级，按它决定这一步要不要跳过（比如有 NaN、梯度范数超过裁剪的阈值），下一步热身时再把完整的状态从最后一级传回第一级，发现不对就回滚、按完整的状态重做。
      - **`ZB-V`。** §6：模型切成 $2p$ 个 chunk，先从第一张卡分到最后一张、再倒回来，像个 V；$T_F = T_B = T_W$ 时 bubble 为 0，峰值仍是 $pM_B$，论文说约是 `ZB-H2` 的一半。`torch` 2.12.0 和 2.15.0 有 `ScheduleZBVZeroBubble`，文档字符串让读者看 2401.10241 的第 6 节，要求每张卡正好两个 stage。
      - **实测。** §5 在最多 32 张 A100（4 个节点，用 `RoCE` 互连）上基于 `Megatron-LM` 训 1.5B 到 28.3B 的模型；摘要说，显存上限差不多时吞吐最多比 1F1B 高 23%，放宽显存时最多高 31%。2405.15362 v4 把流水线的调度看成一个基本块（building block）反复排，摘要说基本块的寿命决定峰值激活，它的一族基本块能把峰值激活降到 1F1B 的 1/2 而不损失效率、降到 1/3 时吞吐相当，纯流水线并行时吞吐比 1F1B 高 7% 到 55%；§1 说代价只是级间的通信翻倍。
  - id: pipe-compare
    type: 对比
    q: 对照本页「图示」一节，在 $p = 8$、$m = 32$ 时比较 GPipe、1F1B、交错 1F1B（$v = 2$）和 `ZB-H1`：一步多久、每级空多久、每级最多同时存几个 micro-batch 的激活？各自的代价是什么，什么时候选哪个？
    a: |
      - **在图上看。** 把 $p$ 拖到 8、$m$ 拖到 32（示意的单位时间，前向 1、整个反向 2）：GPipe 一步 117，每级空 21，占一步的 17.9%，是理想时间 $3m = 96$ 的 7/32，每级都存 32 个；1F1B 的一步、空闲一样，第 0 级存 8 个，往后每级少一个，最后一级 1 个；交错 1F1B 一步 106.5，每级空 10.5，占 9.86%，是理想时间的 7/64，第 0 级存 11.5 个（一个 chunk 算半个），最后一级 4.5 个；`ZB-H1` 一步 103，每级空 7，占 6.80%，是理想时间的 7/96，每级都存 8 个。把 $m$ 拖回 8，GPipe 每级空的还是 21，占一步的 46.7%；交错的第 0 到 3 级都是 8 个，被 $m$ 封顶。
      - **GPipe 和 1F1B。** bubble 一样大，1F1B 把每级存的激活从 $m$ 个降到最多 $p$ 个，$m = 32$、$p = 8$ 时第 0 级只有 GPipe 的 1/4，所以 2104.04473 v5 §2.2.1 用 PipeDream-Flush。GPipe 的顺序最简单，靠重算省激活（1811.06965 v5 §2.3）。
      - **交错。** bubble 降到原来的 $1/v$，代价是点对点通信是原来的 $v$ 倍，$m$ 要是 $p$ 的倍数（§2.2.2），第一级多存 $(p - 1)/v$ 个 micro-batch 的激活。§5.3.2 在 96 张卡上比较 GPT-3 175B 的吞吐（图 12），说不开 §4.1 的 scatter/gather 时，batch 大的时候默认的调度比交错的快。
      - **`ZB-H1`。** 峰值激活和 1F1B 一样，单位时间相等时 bubble 是 1F1B 的三分之一；代价是反向要拆成两个算子分开调度，W 要的激活多存一会儿（第 $i$ 个 worker 比 1F1B 多存 $(i - 1)M_W$，$M_W < M_B$，峰值不变）。单位时间相等时 `ZB-H2`、`ZB-V` 能把 bubble 降到 0，`ZB-H2` 的峰值激活是 $(2p - 1)M_B$，`ZB-V` 要每张卡两个 chunk。
      - **怎么选。** 一般不用 GPipe 的顺序，用 1F1B；能把反向拆开时换 `ZB-H1`，峰值激活不变、bubble 更小；$m$ 加不上去、bubble 还是太大，级间的通信又藏得住时，用交错或 `ZB-V`；$m \gg p$ 时各种调度的 bubble 都小，差别也小（本页的读法）。$m = B/(N_{\text{DP}}\,b)$ 受全局 batch 限制，全局 batch 又受收敛限制，见「Batch 大小与梯度噪声尺度：临界 batch 与换 batch 的规则」那一页。
  - id: pipe-dualpipe
    type: 开放
    q: DeepSeek-V3 的 DualPipe 解决的是什么问题？和 1F1B、`ZB1P` 比省在哪、代价是什么，什么时候值得用？
    a: |
      - **问题。** 2412.19437 v2 §3.1、§3.2：DeepSeek-V3 在 2048 张 H800（每个节点 8 张）上训练，用 16 路流水线并行、跨 8 个节点的 64 路专家并行和 ZeRO-1 的数据并行，不用张量并行。§3.2.1 说跨节点的专家并行带来的通信让计算和通信的比约为 1:1，效率不高。
      - **做法。** §3.2.1：每个 chunk 分成 attention、all-to-all dispatch、MLP、all-to-all combine 四部分，反向的 attention 和 MLP 再像 zero bubble 那样拆成对输入的和对权重的两部分，另有 PP 的通信；一对前向、反向 chunk 里把这些部分重新排列，手动调整通信和计算各用多少 `SM`，论文说 all-to-all 和 PP 的通信都能完全藏住（图 4）。整个调度是双向的，从流水线两头同时送 micro-batch（图 5 是 8 个 PP rank、20 个 micro-batch 的例子）。§3.2.2 说 20 个 `SM` 就够用满 `IB` 和 NVLink 的带宽。
      - **表 2。** $F$ 是一个前向 chunk 的时间，$B$ 是一个完整的反向 chunk，$W$ 是对权重的那部分，$F\&B$ 是重叠在一起的一对前向和反向 chunk：1F1B 的 bubble 是 $(PP - 1)(F + B)$、参数 1 份、激活 $PP$；`ZB1P` 是 $(PP - 1)(F + B - 2W)$、1 份、$PP$；DualPipe 是 $(\tfrac{PP}{2} - 1)(F\&B + B - 3W)$、2 份、$PP + 1$。这里的 $B$ 是整个反向，换成 2401.10241 的字母是 $T_B + T_W$，前两行就是 2401.10241 表 2 的 1F1B 和 `ZB-H1`（本页换算的，测试核对）。正文说激活的峰值只多 $1/PP$；参数存两份，因为专家并行的路数很大，显存不会显著增加；和 Chimera 比，只要求级数和 micro-batch 数都是 2 的倍数，不要求 micro-batch 数是级数的倍数，bubble 和激活也不随 micro-batch 数增长。
      - **Chimera。** 2107.06925 v5 §3.1 把两条方向相反的流水线合在一起，每条用 1F1B 调度一半的 micro-batch；摘要说和最新的同步流水线方法比，bubble 的个数最多降到原来的一半，在 Piz Daint 的 2,048 个 GPU 节点上训 13 亿参数的 GPT-2 时，吞吐是最新的同步和异步流水线方法的 1.16 到 2.34 倍。它的表 2 里权重也是两份。
      - **什么时候值得用。** 级间和专家并行的通信重、能拿计算去盖住的时候；参数存两份要显存放得下（DeepSeek-V3 靠专家并行把每张卡的参数摊小）；实现要能把一层拆成几部分重排、控制每部分用的 `SM`。`torch` 2.12.0 和 2.15.0 有 `ScheduleDualPipeV`，文档字符串说是基于 DualPipe 的一个变体、照 DeepSeek 开源的代码写的，要求每张卡正好两个 stage，micro-batch 数不少于 stage 的总数 $2p$。
      - **追问：能不能不 flush，用异步的流水线？** 1806.03377 v1 §3.4 的 PipeDream 不等流水线排空，每个在途的 minibatch（这篇的说法）存一份它前向时用的权重（weight stashing），论文说 $p$ 级时第 1 级的梯度用的是延迟 $p$ 步的权重；摘要说在五个模型、两个集群上，到目标精度的速度最多是数据并行的 5 倍。2006.09503 v3 §1 的 PipeDream-2BW 只存两份权重，每级的延迟都是 1 步，这一步的更新用的是上一版权重上算的梯度；摘要说训大的 GPT 和 `BERT` 时速度最多提高到 20 倍，§5.2 说这是在 64 张 V100 上、38 亿参数的模型和张量并行比的。2026 年的 2606.30634（5 位作者，只看了摘要）：摘要说，PipeDream-2BW 不管流水线多深，梯度都只延迟一步，但大家认为在延迟下优化本来就不稳定，所以用得不多。摘要说，延迟一步时退化多少主要看优化器，`AdamW` 退化得厉害，`Muon` 这类新方法很稳。摘要说，它还提出一种和优化器无关、受 error feedback 启发的修正；在最多 100 亿参数的模型上，这些做法弥合了和同步训练的差距。
  - id: pipe-handwrite
    type: 手撕
    q: 手撕：写出 GPipe、1F1B（含 `ZB-H1`）和交错 1F1B 每一级的动作顺序，按依赖关系模拟出每个动作的起止时刻，算出每级的 bubble 和最多同时存几个 micro-batch 的激活；怎样验证？
    a: |
      - **代码。**

        ```python
        def one_f_one_b(p, m, split=False):
            out = []
            for r in range(p):
                f = min(m, p - r)
                order = [('F', j, 0) for j in range(f)]
                waiting = []
                for j in range(m):
                    order.append(('B', j, 0))
                    if split:
                        waiting.append(j)
                        if len(waiting) > r:
                            order.append(('W', waiting.pop(0), 0))
                    if f < m:
                        order.append(('F', f, 0))
                        f += 1
                out.append(order + [('W', j, 0) for j in waiting])
            return out

        def simulate(order, dur, v=1):
            p = len(order)
            done, free, nxt = {}, [0] * p, [0] * p
            runs = [[] for _ in range(p)]
            left = sum(len(lane) for lane in order)
            while left:
                moved = False
                for r in range(p):
                    if nxt[r] == len(order[r]):
                        continue
                    op, j, c = order[r][nxt[r]]
                    k = c * p + r
                    if op == 'F':
                        deps = [('F', j, k - 1)] if k > 0 else []
                    elif op == 'B':
                        deps = [('F', j, k)]
                        if k < p * v - 1:
                            deps.append(('B', j, k + 1))
                    else:
                        deps = [('B', j, k)]
                    if any(d not in done for d in deps):
                        continue
                    start = max([free[r]] + [done[d] for d in deps])
                    free[r] = done[(op, j, k)] = start + dur[op]
                    runs[r].append((op, j, c, start, free[r]))
                    nxt[r] += 1
                    left -= 1
                    moved = True
                if not moved:
                    raise ValueError('deadlock')
            return runs

        def bubble(runs):
            span = max(a[4] for lane in runs for a in lane)
            return span, [span - sum(a[4] - a[3] for a in lane) for lane in runs]

        def peak_in_flight(runs, last='B'):
            out = []
            for lane in runs:
                ev = [(a[3], 1) for a in lane if a[0] == 'F']
                ev += [(a[4], -1) for a in lane if a[0] == last]
                n = most = 0
                for _, d in sorted(ev):
                    n += d
                    most = max(most, n)
                out.append(most)
            return out
        ```

      - **要点。** 动作写成（F、B 或 W，第几个 micro-batch，第几个 chunk），一个动作在这一级空出来、它依赖的动作也做完时开始：F 等前一段的 F，B 等自己的 F 和后一段的 B，W 等自己的 B；交错时 chunk $c$ 在第 $r$ 级的那一段是第 $cp + r$ 段。交错时一个 chunk 的前向、反向是 $t_f/v$、$t_b/v$，时长用 `Fraction` 就能精确相加。最多存几个：前向开始时加一，反向（`ZB-H1` 是 W）做完时减一，同一时刻先减后加（`sorted` 把 $-1$ 排在 $+1$ 前面）。
      - **易错。** 热身的个数差一（写成 $p - r - 1$ 或每一级都做 $p$ 个）；一步用时只看第 0 级或漏了最后一级；每级的空闲只算到它自己做完；交错时 chunk 的前向、反向不除以 $v$，或不查 $m$ 是不是 $p$ 的倍数；W 不等它的 B，或 B、W 不拆；同一时刻先加后减，最多存的个数多算一个。
      - **怎样验证。** $p = 1$ 到 8、$m = 1$ 到 40 时，每个顺序里每个动作恰好一次，每个动作都在它能开始的最早时刻开始；每级空闲是 GPipe 和 1F1B 的 $(p - 1)(t_f + t_b)$、交错的 $1/v$（$v$ 取 1 到 4）、`ZB-H1` 的 $(p - 1)(T_F + T_B - T_W)$；排错的顺序（最后一级先排反向、两级对调、W 排在它的 B 前面）会卡住。顺序和 `torch` 2.12.0、2.15.0 的 `Schedule1F1B`、`ScheduleInterleaved1F1B` 排的逐个比。
papers:
  - { title: "PipeDream: Fast and Efficient Pipeline Parallel DNN Training", arxiv: "1806.03377", year: 2018 }
  - { title: "GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism", arxiv: "1811.06965", year: 2018 }
  - { title: "Memory-Efficient Pipeline-Parallel DNN Training", arxiv: "2006.09503", year: 2020 }
  - { title: "Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM", arxiv: "2104.04473", year: 2021 }
  - { title: "Chimera: Efficiently Training Large-Scale Neural Networks with Bidirectional Pipelines", arxiv: "2107.06925", year: 2021 }
  - { title: "Reducing Activation Recomputation in Large Transformer Models", arxiv: "2205.05198", year: 2022 }
  - { title: "Zero Bubble Pipeline Parallelism", arxiv: "2401.10241", year: 2023 }
  - { title: "Pipeline Parallelism with Controllable Memory", arxiv: "2405.15362", year: 2024 }
  - { title: "DeepSeek-V3 Technical Report", arxiv: "2412.19437", year: 2024 }
  - { title: "One-Step Gradient Delay is Not a Barrier for Large-Scale Asynchronous Pipeline Parallel LLM Pretraining", arxiv: "2606.30634", year: 2026 }
related: [activation-recompute]
reviewed: false
updated: 2026-12-23
---

import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import PipelineExplorer from '@/components/viz/PipelineExplorer';

## 直觉

数据并行每张卡放一整份模型。模型放不下一张卡时，张量并行把每一层切开，流水线并行则把层按顺序分成几段，叫几级，第 $r$ 级放在一张卡（或一组做张量并行的卡）上：前向时激活从一级传到下一级，反向时梯度倒着传回来。相邻两级之间只点对点传一个 micro-batch 的激活或梯度，比张量并行每层的 all-reduce 少得多；2104.04473 v5 §3.2 的 Takeaway #1 说，张量并行一般用到一台服务器的卡数为止，更大的模型再跨服务器用流水线并行。

<mark>一个 batch 切成 $m$ 个 micro-batch 依次流过 $p$ 级；一步开头后面的级在等第一个前向，末尾前面的级在等最后一个反向，这段空闲叫 bubble，占理想时间的 $(p - 1)/m$，所以 $m$ 要比 $p$ 大好几倍。</mark>

GPipe 先做完所有前向再做反向，每级要存 $m$ 个 micro-batch 的激活；1F1B 热身以后前向、反向交替，bubble 一样大，每级最多存 $p$ 个。交错调度让每张卡放几个不相邻的 chunk，bubble 变小，点对点通信变多。zero bubble 把反向拆成对输入的梯度和对权重的梯度，后者不在各级之间的关键路径上，可以挪去填空。DeepSeek-V3 的 DualPipe 从两头同时送 micro-batch，并把计算和专家并行的 all-to-all、级间的通信重叠起来。

每级存下的激活怎样记账、交错时第一级存多少层的量，见「激活显存与重计算：每层激活的账、选择性重算与 offload」那一页。节点内怎样做张量并行，见「张量并行与序列并行：Megatron 的列切、行切与 SP」那一页。数据并行的梯度怎样 all-reduce，见「集合通信与数据并行：通信原语、all-reduce 的算法与 DDP 的分桶」那一页。模型状态怎样切到数据并行的卡上，见「ZeRO-1/2/3 与 FSDP」那一页。

## 图示

<PipelineExplorer client:visible />

每一行是一级，横轴是时间，每个动作一个方块，空着的时间也画成方块（图例里的「空闲」）；方块的颜色见图例，交错 1F1B 的第二个 chunk 画得浅一些；$m = 8$ 时 GPipe、1F1B 和 `ZB-H1` 的方块里写着第几个 micro-batch（交错的方块太窄，不写）。横轴按同样 $p$、$m$ 时 GPipe 的一步画，短的调度右边空着；窄的方块也可以指着图例里它的色块。指着一类方块，这一类的方块、图例里它的色块和它那一行读数一起亮起来，「手撕」一节代码里对应的那一行也亮。默认是 GPipe、$p = 4$、$m = 8$：一步 33，每级空 9，占一步的 27.3%，是理想时间 $3m = 24$ 的 3/8，每级都存着 8 个 micro-batch 的激活。换成 1F1B，一步和空闲不变，每级最多存 4、3、2、1 个；交错 1F1B 一步 28.5，每级空 4.5；`ZB-H1` 一步 27，每级空 3，是 1F1B 的三分之一，每级都存 4 个。

<Callout type="warn">

图是示意：前向 $T_F = 1$、整个反向 2（2104.04473 v5 图 3 假设反向是前向的两倍）；`ZB-H1` 的 B、W 各 1（2401.10241 v1 §2 假设 $T_F = T_B = T_W$）；交错 1F1B 每张卡 2 个 chunk，一个 chunk 的前向 1/2、反向 1。不计级间传激活和梯度的时间，也不计 optimizer step。每一级的顺序按本页「推导」一节的规则排，一个动作等它依赖的动作做完才开始；图里的数都按这些设定精确算出，交错时一个 chunk 的激活算半个 micro-batch。DualPipe 不在图里，2412.19437 v2 用图 5 的一个例子（8 个 PP rank、20 个 micro-batch）画出整个调度。

</Callout>

## 推导

**记号。** $p$ 是流水线的级数，$r$ 是级的序号（从 0 起），$m$ 是一条流水线一步的 micro-batch 数，$v$ 是交错时每张卡上的 chunk 数（2104.04473 v5 §2.2.2 的写法），$c$ 是 chunk 的序号（从 0 起），$b$ 是 micro-batch 的大小（序列条数），$s$ 是序列长度，$h$ 是隐藏维度，$a$ 是 attention 的头数，$L$ 是层数，$t$ 是张量并行的度，$B$ 是全局 batch 的大小（一步的序列条数），$N_{\text{DP}}$ 是数据并行的路数，$B = N_{\text{DP}}\,b\,m$。$T_F$、$T_B$、$T_W$ 是一个 micro-batch 在一级上的前向、对输入的梯度、对权重的梯度的时间，整个反向是 $T_B + T_W$；$M_B$、$M_W$ 是为一个 B、一个 W 存的激活，$i$ 是 worker 的序号（从 1 起）；这些是 2401.10241 v1 的写法，正文里的 F、B、W 是动作的名字。2104.04473 把一个 micro-batch 的前向、反向时间记作 $t_f$、$t_b$（$t_b = T_B + T_W$），bubble 的时间记作 $t_{pb}$，理想时间记作 $t_{id}$，数据并行的路数记作 $d$；1811.06965 v5 把级数记作 $K$、micro-batch 数记作 $M$（v1 到 v4 记作 $T$）；2412.19437 v2 的表 2 把级数记作 $PP$，它的 $F$、$B$、$W$ 是一个前向 chunk、一个完整的反向 chunk 和其中对权重那部分的时间，$F\&B$ 是重叠在一起的一对前向和反向 chunk 的时间，所以它的 $B$ 是 2401.10241 的 $T_B + T_W$；`torch` 2.12.0 和 2.15.0 的动作里 `B` 是整个反向，`I` 是对输入的梯度，`W` 是对权重的梯度。「激活显存与重计算：每层激活的账、选择性重算与 offload」那一页照 2205.05198 把交错的 chunk 数记作 $m$（论文的 interleaving stages，就是本页的 $v$），$v$ 是词表大小，$B$ 是论文附录 A 里的 micro-batch 大小，$p$ 也是流水线的级数，$s$、$b$、$h$、$a$、$L$、$t$ 和本页一样。「张量并行与序列并行：Megatron 的列切、行切与 SP」那一页的 $B$ 是 MLP 的第二个矩阵，$m$ 是一个位置上 logit 的最大值，$p$ 是流水线并行的度，$s$、$b$、$h$、$a$、$L$、$t$ 和本页一样。「集合通信与数据并行：通信原语、all-reduce 的算法与 DDP 的分桶」那一页的 $r$ 是卡的序号，$s$ 是 ring 的步号，$M$ 是缓冲区的字节数，$T$ 是一次 all-reduce 的时间，$A$ 是一个 optimizer step 里累积的 micro-batch 数，$a$ 是第几个 micro-batch，Thakur 等的 $p$ 是卡数。「ZeRO-1/2/3 与 FSDP」那一页的 $N$ 是数据并行的卡数（本页的 $N_{\text{DP}}$），$K$ 是每个参数的优化器状态占的字节数，$A$ 也是累积的 micro-batch 数，它的代码里 $s$ 是 ring 的第几轮。「参数量与 FLOPs（6ND）」那一页的 $T$ 是上下文长度，$d$ 是隐藏维度，$N$ 是参数量。「Batch 大小与梯度噪声尺度：临界 batch 与换 batch 的规则」那一页的 $B$ 也是一步的 batch 大小。

**bubble。** 2104.04473 v5 §2.2.1 按 GPipe 的调度数：开头 $p - 1$ 个前向、末尾 $p - 1$ 个反向的时间里有级空着，

$$
\begin{aligned}
t_{pb} &= (p - 1)(t_f + t_b) \\
t_{id} &= m(t_f + t_b) \\
\frac{t_{pb}}{t_{id}} &= \frac{p - 1}{m}
\end{aligned}
$$

占一步的比例是 $t_{pb}/(t_{pb} + t_{id}) = (p - 1)/(m + p - 1)$。1F1B 的 bubble 一样大（§2.2.1）。本页的 1F1B 规则：第 $r$ 级先做 $\min(m, p - r)$ 个前向，然后一个反向、一个前向交替，前向做完以后把剩下的反向做完；这样第 $r$ 级最多同时存 $\min(m, p - r)$ 个 micro-batch 的激活，GPipe 是 $m$ 个。

**交错。** 每张卡放 $v$ 个 chunk，第 $c$ 个 chunk（从 0 数）在第 $r$ 级上的那一段是整条流水线的第 $cp + r$ 段，一个 chunk 的前向、反向是 $t_f/v$、$t_b/v$（§2.2.2）：

$$
\begin{aligned}
t_{pb}^{\text{int}} &= \frac{(p - 1)(t_f + t_b)}{v} \\
\frac{t_{pb}^{\text{int}}}{t_{id}} &= \frac1v\cdot\frac{p - 1}{m}
\end{aligned}
$$

本页照 `torch` 2.12.0 和 2.15.0 的 `ScheduleInterleaved1F1B` 排：第 $r$ 级先做 $2(p - r - 1) + (v - 1)p$ 个 chunk 的前向，然后一个前向、一个反向交替，前向每 $p$ 个 micro-batch 换一个 chunk，反向的 chunk 倒过来；本页的测试在 $m$ 是 $p$ 的倍数时逐个比过，`torch` 只要求 $m$ 是轮数 $\max(1, \lfloor m/p\rfloor)$ 的倍数。第一级最多同时有 $vp + p - 1$ 个（micro-batch，chunk）存着激活（$m \ge 2p$ 时），每个是 $L/(pv)$ 层：

$$
\frac{(vp + p - 1)L}{pv} = L\Big(1 + \frac{p - 1}{pv}\Big)
$$

就是 2205.05198 v1 §4.2.3 的式子（那篇的 $m$ 是本页的 $v$）；GPT-3 175B 按它的表 3 切（$p = 8$，3 个 chunk，96 层）是 124 层的量（本页的测试用模拟核对）。

**zero bubble。** 2401.10241 v1 表 2：

$$
\begin{aligned}
\text{1F1B} &= (p - 1)(T_F + T_B + T_W) \\
\text{ZB-H1} &= (p - 1)(T_F + T_B - T_W) \\
\text{ZB-H2} &= (p - 1)(T_F + T_B - 2T_W)
\end{aligned}
$$

峰值激活分别是 $pM_B$、$pM_B$、$(2p - 1)M_B$。$T_F = T_B = T_W$ 时三者是 $3(p - 1)T_F$、$(p - 1)T_F$ 和 0。本页的 `ZB-H1` 规则：按 1F1B 的顺序做 F 和 B，第 $r$ 级攒着的 W 多于 $r$ 个时做最早的那个，最后把剩下的 W 做完，要 $m \ge p$。

**micro-batch 数和通信。** 2104.04473 v5 §3.1：

$$
m = \frac1b\cdot\frac{B}{N_{\text{DP}}}
$$

全局 batch 和 $p$ 不变时，数据并行的路数越大，$m$ 越小，bubble 越大。§3.2：相邻两级之间每个 micro-batch 前向传 $bsh$ 个元素，反向传同样多的梯度；开张量并行时 §4.1 的 scatter/gather 让每张卡只传 $bsh/t$，下一级再在节点内 all-gather。

## 手撕

纯 Python，本页的手撕题。`gpipe`、`one_f_one_b`（`split=True` 是 `ZB-H1`）、`interleaved` 给出每一级的动作列表，一个动作是 `(op, j, c)`：`op` 是 `'F'`、`'B'` 或 `'W'`，`j` 是第几个 micro-batch，`c` 是第几个 chunk。`simulate` 按依赖关系算出每个动作的起止时刻，`bubble` 给出一步用时和每级空闲，`peak_in_flight` 给出每级最多同时存几个 micro-batch 的激活。守卫用到文件开头的 `_check_pm`、`_check_inter` 和 `_check_order`（$p$、$m$、$v$ 是正整数，交错要 $m$ 是 $p$ 的倍数，时长是正数，每个动作的 chunk 在 $[0, v)$ 里），卡住时抛出信息是 `DEADLOCK` 的 `ValueError`。文件后面还有 `run`（排好顺序再模拟，单位时间见 `DURATIONS`）、`closed_form`（闭式）、`micro_batches`（$m = B/(N_{\text{DP}}\,b)$）、`p2p_bytes`（$bsh/t$ 个元素的字节数）和图的孪生 `figure_*`；只用标准库的 `math`、`numbers`、`decimal`、`fractions`。

<AnnotatedCode src="distributed/pipeline_schedules.py" region="main" />

测试（`solutions/distributed/test_pipeline_schedules.py`，在 `torch` 2.12.0 和 2.15.0 上跑过）核对：小流水线的顺序逐个写出来比；$p = 1$ 到 8、$m = 1$ 到 40 时每个顺序里每个动作恰好一次，热身的个数照规则（1F1B 和 `ZB-H1` 是 $\min(m, p - r)$），同一个 micro-batch 先 F 后 B、`ZB-H1` 的 W 在它的 B 后面；每个动作都在这一级空出来、它依赖的动作也做完的那一刻开始（$p$ 取 1、2、3、4、8，$m$ 取 1 到 5、8、16）；每级空闲、一步用时和每级最多存几个和闭式一样（GPipe、1F1B 是理想时间的 $(p - 1)/m$，占一步的 $(p - 1)/(m + p - 1)$，交错的 $v$ 取 1 到 4，第一级在 $m \ge 2p$ 时存 $p + (p - 1)/v$ 个）；GPT-3 175B 按 2205.05198 表 3 切时第一级存 124 层的量；`ZB-H1` 的 bubble 是 1F1B 的三分之一，三组 $T_W < T_F < T_B$ 的单位时间也符合 2401.10241 表 2，换成 2412.19437 表 2 的字母是同一个式子；1F1B 的热身缺一个前向时一步变长（$p = 4$、$m = 8$ 时是 54），多一个时一步不变、每级多存一个（$p$ 取 2 到 8）；答案里的代码和解法排出的顺序、模拟的结果一样；排错的顺序（最后一级先排反向、各级倒过来、对调两级、W 排在它的 B 前面）会卡住；计算题和对比题的数；顺序和 `torch` 2.12.0、2.15.0 排的逐个比（`Schedule1F1B` 用一个只记账的假 stage 跑它真正执行的 `_step_microbatches`，$m \ge p$；`ScheduleInterleaved1F1B` 的 $v$ 取 1 到 4、$m$ 是 $p$ 的倍数，`ScheduleInterleavedZeroBubble` 每张卡一个 stage，两个都直接调排计算顺序的私有方法 `_calculate_single_rank_operations`），不建进程组、不发消息，构造函数里的检查、动作的字母、`ScheduleZBVZeroBubble` 和 `ScheduleDualPipeV` 的文档字符串和检查用 `inspect` 读；守卫的两侧，不改调用者的输入；图的孪生和 `src/lib/pipeline-schedule.ts` 的读数在全部 36 种设定上逐个对上，守卫和错误信息一样（`_js` 打印的数按字面的值核对），占一步的比例离四舍五入的中点最近的是 $7/39 = 17.948\ldots\%$，差末位的 1/78。
````

页面里的数都有出处：bubble 的式子、PipeDream-Flush 的显存、交错的 $1/v$ 和通信、$m = B/(N_{\text{DP}}\,b)$、$bsh$ 和 scatter/gather 读 2104.04473 v5，GPipe 的 $O((K - 1)/(M + K - 1))$、$M \ge 4K$ 和重算读 1811.06965 v5（v1 到 v4 没有），1F1B 的名字读 1806.03377 v1，PipeDream-Flush 和 2BW 读 2006.09503 v3，zero bubble 的表 1、表 2、§2.1 到 §6 和摘要的 23%、31% 读 2401.10241 v1（它的 v1 是 2023 年 11 月 30 日提交的，`papers` 里写 2023），2405.15362 读 v4 的摘要和 §1，Chimera 读 2107.06925 v5 的摘要和 §3.1，DualPipe 读 2412.19437 v2 的 §3.1 到 §3.2.2 和表 2，第一级的 $L(1 + (p - 1)/(pv))$ 是 2205.05198 v1 §4.2.3 的式子换了字母；图里的读数、计算题的分数和百分数、对比题「在图上看」的数、热身差一个时的 54、GPT-3 的 124 层、DeepSeek 表 2 和 2401.10241 表 2 是同一个式子，都是本页算的，pytest 核对。2606.30634 只在追问里，只看了摘要。

Step 4 跳过的那一个测试现在跑：`npm run test:py -- solutions/distributed/test_pipeline_schedules.py`，两个 Python 上都是 `16 passed`。

- [ ] **Step 9: glossary、activation-recompute、collectives-ddp、tensor-parallel、zero-fsdp、activation-recompute 和 zero-fsdp 的 spec、README**

先建页面再改 activation-recompute 的 `related`：`related` 要指向已有的页面，而且必须双向，构建才过。

`src/data/glossary.ts`，glossary：SP 一条后面登记 PP，详解在本页：

原文：

```ts
      topic: 'tensor-parallel',
    },
    {
      term: 'BF16',
```

改成：

```ts
      topic: 'tensor-parallel',
    },
    {
      term: 'PP',
      full: 'Pipeline Parallelism',
      zh: '流水线并行',
      desc: '把模型的层按顺序切成几段（级），放到不同的卡上，一个 batch 再切成若干 micro-batch 依次流过各级；相邻两级之间点对点传激活和它的梯度。',
      topic: 'pipeline-parallel',
    },
    {
      term: 'BF16',
```

`src/content/topics/distributed/activation-recompute.mdx`，activation-recompute：「流水线。」一段末尾指向本页，并说本页把交错的 chunk 数记作 v：

原文：

```markdown
交错的调度要存 $L(1 + (p - 1)/(pm))$ 层的量（§4.2.3）。
```

改成：

```markdown
交错的调度要存 $L(1 + (p - 1)/(pm))$ 层的量（§4.2.3）。四种调度怎样排、每级最多同时存几个 micro-batch 的激活，见「流水线并行：GPipe、1F1B、交错调度、zero bubble 与 DualPipe」那一页，那一页把交错的 chunk 数记作 $v$，这个式子写成 $L(1 + (p - 1)/(pv))$。
```

`src/content/topics/distributed/activation-recompute.mdx`，activation-recompute 的「记号」：附录 A 的 B 那一句后面，说本页的 v、m、B：

原文：

```markdown
（本页只用这些式子的比值，$B$ 约掉了）。
```

改成：

```markdown
（本页只用这些式子的比值，$B$ 约掉了）。「流水线并行：GPipe、1F1B、交错调度、zero bubble 与 DualPipe」那一页照 Megatron 的写法把交错的 chunk 数记作 $v$、一步的 micro-batch 数记作 $m$、全局 batch 的大小记作 $B$。
```

`src/content/topics/distributed/activation-recompute.mdx`，activation-recompute 的 related 加上本页：

原文：

```yaml
related: [zero-fsdp, tensor-parallel, mlp-backprop, flash-attention]
```

改成：

```yaml
related: [zero-fsdp, tensor-parallel, mlp-backprop, flash-attention, pipeline-parallel]
```

`src/content/topics/distributed/collectives-ddp.mdx`，collectives-ddp：「把模型切开」一条里的「本页不讲」换成指向本页：

原文：

```markdown
传的是段之间的激活（流水线并行，本页不讲）。
```

改成：

```markdown
传的是段之间的激活（流水线并行，见「流水线并行：GPipe、1F1B、交错调度、zero bubble 与 DualPipe」那一页）。
```

`src/content/topics/distributed/collectives-ddp.mdx`，collectives-ddp 的「记号」：讲 activation-recompute 的那一句末尾，说本页的 p、r、s、m、T_F、T_B、T_W、M_B、M_W：

原文：

```markdown
$p$ 是流水线的级数，$a$ 也是 head 数，$g(n)$ 是递归分段时的显存。
```

改成：

```markdown
$p$ 是流水线的级数，$a$ 也是 head 数，$g(n)$ 是递归分段时的显存。「流水线并行：GPipe、1F1B、交错调度、zero bubble 与 DualPipe」那一页的 $p$ 是流水线的级数，$r$ 是级的序号，$s$ 是序列长度，$m$ 是一条流水线一步的 micro-batch 数，$T_F$、$T_B$、$T_W$ 是一级上前向、对输入的梯度、对权重的梯度的时间，$M_B$、$M_W$ 是为它们存的激活。
```

`src/content/topics/distributed/tensor-parallel.mdx`，tensor-parallel 的「记号」：只在交叉熵的 z_j、y、m 那一句里，说本页的 m、B、p：

原文：

```markdown
$z_j$ 是一个位置上第 $j$ 个词的 logit，$y$ 是目标词的 id，$m$ 是这个位置所有 logit 的最大值。
```

改成：

```markdown
$z_j$ 是一个位置上第 $j$ 个词的 logit，$y$ 是目标词的 id，$m$ 是这个位置所有 logit 的最大值；「流水线并行：GPipe、1F1B、交错调度、zero bubble 与 DualPipe」那一页的 $m$ 是一条流水线一步的 micro-batch 数，$B$ 是全局 batch 的大小，$p$ 也是流水线的级数。
```

`src/content/topics/distributed/zero-fsdp.mdx`，zero-fsdp 的「记号」：讲 activation-recompute 的字母那一句后面，说本页的 $s$ 和数据并行的卡数（本页的「记号」点名了 zero-fsdp，两边都说）：

原文：

```markdown
$k$ 是分成的段数，$K$ 是 attention 的键。
```

改成：

```markdown
$k$ 是分成的段数，$K$ 是 attention 的键。「流水线并行：GPipe、1F1B、交错调度、zero bubble 与 DualPipe」那一页的 $s$ 也是序列长度，本页的 $N$ 在那一页记作 $N_{\text{DP}}$。
```

`tests/e2e/activation-recompute.spec.ts`，activation-recompute 的 spec：测试名里加上 pipeline-parallel：

原文：

```ts
test('zero-fsdp, tensor-parallel, mlp-backprop and flash-attention list it as related both ways, three of them point here, and it is the fourth page of the module', async ({ page }) => {
```

改成：

```ts
test('zero-fsdp, tensor-parallel, mlp-backprop, flash-attention and pipeline-parallel list it as related both ways, four of them point here, and it is the fourth page of the module', async ({ page }) => {
```

`tests/e2e/activation-recompute.spec.ts`，activation-recompute 的 spec：related 多一页：

原文：

```ts
  expect(related).toEqual(['zero-fsdp', 'tensor-parallel', 'mlp-backprop', 'flash-attention']);
```

改成：

```ts
  expect(related).toEqual(['zero-fsdp', 'tensor-parallel', 'mlp-backprop', 'flash-attention', 'pipeline-parallel']);
```

`tests/e2e/activation-recompute.spec.ts`，activation-recompute 的 spec：本页列它为相关、指向它：

原文：

```ts
    ['inference/flash-attention/', null, ''],
  ] as const;
```

改成：

```ts
    ['inference/flash-attention/', null, ''],
    ['distributed/pipeline-parallel/', '.prose', `每级存下的激活怎样记账、交错时第一级存多少层的量，见${TITLE}。`],
  ] as const;
```

`tests/e2e/activation-recompute.spec.ts`，activation-recompute 的 spec：首页卡片的数移到本页的 spec：

原文：

```ts
  await expect(page.locator('article[data-topic="activation-recompute"]')).toContainText('5 道面试题 · 含手撕');
  // 首页的「分布式训练 / Infra」卡片：4 个知识点、6 + 6 + 6 + 5 = 23 道题
  await page.goto('');
  await expect(page.locator('a[data-module="distributed"]')).toContainText('4 个知识点 · 23 题');
});
```

改成：

```ts
  await expect(page.locator('article[data-topic="activation-recompute"]')).toContainText('5 道面试题 · 含手撕');
});
```

`tests/e2e/zero-fsdp.spec.ts`，zero-fsdp 的 spec：「记号」的公式按出现的顺序，末尾多了本页的 $s$、$N$、$N_{\text{DP}}$：

原文：

```ts
'n = sb', 's', 'k', 'K']
```

改成：

```ts
'n = sb', 's', 'k', 'K', 's', 'N', 'N_{\\text{DP}}']
```

`README.md`，README 的联动 key 清单：activation-recompute 的 key 后面加本页的一段：

原文：

```markdown
；ppo-dpo-grpo 的 `policy`
```

改成：

```markdown
；pipeline-parallel 的 `fwd`、`bwd`、`wgrad`、`idle`（这一类的全部方块、方块里的数字、图例里它的色块和一行读数，对 `pipeline_schedules.py` 里 `simulate` 给 F、B、W 定依赖的三行和 `bubble` 算空闲的那一行；最后一行读数没有 key）；ppo-dpo-grpo 的 `policy`
```

`README.md`，README 的解法清单：distributed/activation_recompute.py 那一条后面加 distributed/pipeline_schedules.py：

原文：

```markdown
、`alignment-rl/ppo_dpo_grpo.py`（DPO loss 和 GRPO，PyTorch）
```

改成：

```markdown
、`distributed/pipeline_schedules.py`（纯 Python，pipeline-parallel 的手撕题；排 GPipe、1F1B（`split=True` 是 `ZB-H1`）和交错 1F1B 每一级的动作顺序，按依赖关系模拟每个动作的起止时刻，算一步用时、每级空闲和每级最多同时存几个 micro-batch 的激活。测试（`torch` 2.12.0 和 2.15.0）核对小流水线的顺序逐个写出来比，p = 1 到 8、m = 1 到 40 时每个动作恰好一次、热身的个数照规则，每个动作都在这一级空出来、依赖的动作也做完的那一刻开始，每级空闲、一步用时和每级最多存几个和闭式一样（GPipe、1F1B 是理想时间的 (p − 1)/m、占一步的 (p − 1)/(m + p − 1)，交错的 v 取 1 到 4），GPT-3 175B 按 2205.05198 表 3 切时第一级存 124 层的量，`ZB-H1` 的空闲是 1F1B 的三分之一、三组 T_W < T_F < T_B 的单位时间也符合 2401.10241 表 2（换成 2412.19437 表 2 的字母是同一个式子），1F1B 的热身缺一个前向时一步变长、多一个时多存一个，手撕题答案里的代码和解法的结果一样，排错的顺序会卡住，计算题和对比题的数；顺序和 `torch` 的 `Schedule1F1B`（用只记账的假 stage 跑它真正执行的 `_step_microbatches`）、`ScheduleInterleaved1F1B` 和 `ScheduleInterleavedZeroBubble`（直接调排计算顺序的私有方法 `_calculate_single_rank_operations`）排的逐个比，不建进程组、不发消息，构造函数里的检查、动作的字母、`ScheduleZBVZeroBubble` 和 `ScheduleDualPipeV` 的文档字符串和检查用 `inspect` 读；守卫的两侧、不改调用者的输入；图的孪生和 `src/lib/pipeline-schedule.ts` 的读数在全部 36 种设定上逐个对上，守卫和错误信息一样（`_js` 打印的数按字面的值核对），占一步的比例离四舍五入的中点最近的差末位的 1/78）、`alignment-rl/ppo_dpo_grpo.py`（DPO loss 和 GRPO，PyTorch）
```

- [ ] **Step 10: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/pipeline-parallel.spec.ts tests/e2e/activation-recompute.spec.ts tests/e2e/collectives-ddp.spec.ts tests/e2e/tensor-parallel.spec.ts tests/e2e/zero-fsdp.spec.ts tests/e2e/glossary.spec.ts`
Expected：`141 page(s) built`；`81 passed`、`1 skipped`，0 failed（本页的 spec 是 `14 passed`）。

E2E 也要抓得住典型的错误。每次只做一处修改，`npm run build` 后跑 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/pipeline-parallel.spec.ts`，看到失败后恢复（先 `cp` 到 `.superpowers/sdd/15b-logs/bak/`，看完 `cp` 回来，再 `cmp`）；最后一条改完恢复以后再 `npm run build` 一次：

1. `.viz-svg [data-hl-on] .psx__act, .viz-svg [data-hl-on] .psx__chip { stroke: var(--link-hl); stroke-width: 1.5px; }` 改成 `.viz-svg [data-hl-on] .psx__act, .viz-svg [data-hl-on] .psx__chip { stroke: var(--link-hl); stroke-width: 2.5px; }`（`src/styles/viz.css`，点亮时描 2.5px）：`2 failed`
2. `.viz-svg [data-hl-on] .psx__act, .viz-svg [data-hl-on] .psx__chip { stroke: var(--link-hl); stroke-width: 1.5px; }` 改成 `[data-hl-on] .psx__act, [data-hl-on] .psx__chip { stroke: var(--link-hl); stroke-width: 1.5px; }`（`src/styles/viz.css`，点亮的规则去掉 .viz-svg 前缀，不如全局的 rect 规则具体）：`2 failed`
3. `.viz-svg .psx__act, .viz-svg .psx__chip { pointer-events: fill; }` 改成 `.viz-svg .psx__act, .viz-svg .psx__chip { pointer-events: all; }`（`src/styles/viz.css`，描边也接指针）：`2 failed`
4. `.viz-svg .psx__tick, .viz-svg .psx__mb, .viz-svg .psx__axis { pointer-events: none; }` 改成 `.viz-svg .psx__tick, .viz-svg .psx__axis { pointer-events: none; }`（`src/styles/viz.css`，方块里的数字接指针）：`4 failed`
5. `.psx__act--fwd { fill: var(--accent); }` 改成 `.psx__act--fwd { fill: var(--ok); }`（`src/styles/viz.css`，前向和反向一个颜色）：`2 failed`
6. `.psx__act--wgrad { fill: var(--viz-latent); }` 改成 `.psx__act--wgrad { fill: var(--warn); }`（`src/styles/viz.css`，W 用了点亮描边的 --warn）：`2 failed`
7. `.psx__act--idle { fill: var(--viz-muted); fill-opacity: 0.3; }` 改成 `.psx__act--idle { fill: var(--viz-muted); fill-opacity: 0.5; }`（`src/styles/viz.css`，空闲的方块深了）：`2 failed`
8. `.psx__act--c1 { fill-opacity: 0.55; }` 改成 `.psx__act--c1 { fill-opacity: 0.8; }`（`src/styles/viz.css`，第二个 chunk 的方块不够淡）：`2 failed`
9. `.psx__act, .psx__chip { stroke: var(--surface); stroke-width: 0.5; }` 改成 `.psx__act, .psx__chip { stroke: var(--border); stroke-width: 0.5; }`（`src/styles/viz.css`，平时的描边换成 --border）：`2 failed`
10. `.psx__row-read[data-hl-on] { background:` 改成 `.psx__row-read[data-hl] { background:`（`src/styles/viz.css`，每一行读数都有底色）：`2 failed`
11. `.viz-svg .psx__pair--bwd { opacity: 0.25; }` 改成 `.viz-svg .psx__pair--bwd { opacity: 0.5; }`（`src/styles/viz.css`，反向那一对变淡得不够）：`2 failed`
12. `.viz-explorable:has(.psx) .viz-slider:first-child { grid-template-columns: auto minmax(100px, 1fr) 10.5em; }` 改成 `.viz-explorable:has(.psx) .viz-slider:first-child { grid-template-columns: auto minmax(100px, 1fr) 4.5em; }`（`src/styles/viz.css`，取值的一列回到默认的 4.5em，「交错 1F1B（v = 2）」换行）：`1 failed`
13. `['idle', 290, '空闲'],` 改成 `['idle', 268, '空闲'],`（`src/components/viz/PipelineExplorer.tsx`，ZB-H1 的图例里 W 的名字压住空闲的色块）：`2 failed`
14. `交错的方块太窄，不写。` 改成 `交错的方块不写。`（`src/components/viz/PipelineExplorer.tsx`，图注改了）：`2 failed`
15. `横轴是时间）` 改成 `横轴是时刻）`（`src/components/viz/PipelineExplorer.tsx`，标题改了）：`2 failed`
16. `时间（前向 T_F = 1，示意）` 改成 `时间（T_F = 1，示意）`（`src/components/viz/PipelineExplorer.tsx`，横轴的名字改了）：`2 failed`
17. `第 ${r} 级` 改成 `第 ${r + 1} 级`（`src/components/viz/PipelineExplorer.tsx`，泳道从 1 数）：`2 failed`
18. `（一个 chunk 的算 1/2 个）` 改成 `（一个 chunk 算半个）`（`src/components/viz/PipelineExplorer.tsx`，交错时最后一行的说明改了）：`2 failed`
19. `p = ${p}、m = ${m}：一步用时 ${rd.span}` 改成 `p = ${p}、m = ${m}，一步用时 ${rd.span}`（`src/components/viz/PipelineExplorer.tsx`，读屏说明改了）：`2 failed`
20. `data-kind={kind}` 改成 `data-kind={rd.kind}`（`src/components/viz/PipelineExplorer.tsx`，data-kind 写成显示的名字）：`2 failed`
21. `deps = [('B', j, k)]  # @hl:wgrad` 改成 `deps = [('B', j, k)]`（`solutions/distributed/pipeline_schedules.py`，W 那一行不挂 key）：`4 failed`
22. `每级最多存 4、3、2、1 个` 改成 `每级最多存 4、3、2、2 个`（`src/content/topics/distributed/pipeline-parallel.mdx`，图注里 1F1B 的峰值）：`2 failed`
23. `DualPipe 不在图里，2412.19437 v2 用图 5 的一个例子（8 个 PP rank` 改成 `DualPipe 不在图里，2412.19437 v2 用图 5 的一个例子（16 个 PP rank`（`src/content/topics/distributed/pipeline-parallel.mdx`，说明框里图 5 的设定）：`2 failed`
24. `第 0 级存 11.5 个` 改成 `第 0 级存 12 个`（`src/content/topics/distributed/pipeline-parallel.mdx`，对比题交错的第 0 级）：`2 failed`
25. `一步 106.5，每级空 10.5` 改成 `一步 106.5，每级空 10`（`src/content/topics/distributed/pipeline-parallel.mdx`，对比题交错的空闲）：`2 failed`
26. `3m = 96` 改成 `3m = 32`（`src/content/topics/distributed/pipeline-parallel.mdx`，对比题的理想时间）：`2 failed`
27. `吞吐最多高 11%` 改成 `吞吐高 11%`（`src/content/topics/distributed/pipeline-parallel.mdx`，上界丢了「最多」）：`2 failed`
28. `7/39 = 17.9\%$` 改成 `7/39 = 18.0\%$`（`src/content/topics/distributed/pipeline-parallel.mdx`，计算题 1F1B 的占比）：`2 failed`
29. `M_W = 32sbh` 改成 `M_W = 32sb`（`src/content/topics/distributed/pipeline-parallel.mdx`，zero bubble 题 W 的显存）：`2 failed`
30. `最多比 1F1B 高 23%` 改成 `比 1F1B 高 23%`（`src/content/topics/distributed/pipeline-parallel.mdx`，zero bubble 题的上界丢了「最多」）：`2 failed`
31. `1.16 到 2.34 倍` 改成 `1.16 到 2.43 倍`（`src/content/topics/distributed/pipeline-parallel.mdx`，Chimera 的加速比）：`2 failed`
32. `raise ValueError('deadlock')` 改成 `raise ValueError('stuck')`（`src/content/topics/distributed/pipeline-parallel.mdx`，手撕答案的错误）：`2 failed`
33. `一步从 33 变成 54` 改成 `一步从 33 变成 45`（`src/content/topics/distributed/pipeline-parallel.mdx`，热身缺一个前向时的一步）：`2 failed`
34. `pv}\Big)` 改成 `v}\Big)`（`src/content/topics/distributed/pipeline-parallel.mdx`，第一级存的层数丢了 p）：`2 failed`
35. `- { value: "1/3",` 改成 `- { value: "1/2",`（`src/content/topics/distributed/pipeline-parallel.mdx`，速览的第三个数）：`2 failed`
36. `order: 5` 改成 `order: 0`（`src/content/topics/distributed/pipeline-parallel.mdx`，模块里排到第一个）：`2 failed`
37. `（论文的 interleaving stages` 改成 `（论文的 interleaved stages`（`src/content/topics/distributed/pipeline-parallel.mdx`，记号里 2205.05198 的说法）：`2 failed`
38. `是每个参数的优化器状态占的字节数` 改成 `是优化器状态的字节数`（`src/content/topics/distributed/pipeline-parallel.mdx`，记号里 zero-fsdp 的 K）：`2 failed`
39. `见「ZeRO-1/2/3 与 FSDP」那一页。` 改成 `见 ZeRO 那一页。`（`src/content/topics/distributed/pipeline-parallel.mdx`，直觉一节的指针）：`2 failed`
40. `那一页照 Megatron 的写法把交错的 chunk` 改成 `那一页照 Megatron 的论文把交错的 chunk`（`src/content/topics/distributed/activation-recompute.mdx`，activation-recompute 记号的另一半）：`2 failed`
41. `那一页，那一页把交错的 chunk 数记作` 改成 `那一页，它把交错的 chunk 数记作`（`src/content/topics/distributed/activation-recompute.mdx`，activation-recompute 流水线一段的指针）：`2 failed`
42. `那一页的 $p$ 是流水线的级数` 改成 `那页的 $p$ 是流水线的级数`（`src/content/topics/distributed/collectives-ddp.mdx`，collectives-ddp 记号的另一半）：`2 failed`
43. `（流水线并行，见「流水线并行：GPipe、1F1B、交错调度、zero bubble 与 DualPipe」那一页）` 改成 `（流水线并行）`（`src/content/topics/distributed/collectives-ddp.mdx`，collectives-ddp 答案里的指针）：`2 failed`
44. `那一页的 $m$ 是一条流水线一步的` 改成 `那页的 $m$ 是一条流水线一步的`（`src/content/topics/distributed/tensor-parallel.mdx`，tensor-parallel 记号的另一半）：`2 failed`
45. `full: 'Pipeline Parallelism',` 改成 `full: 'Pipeline Parallel',`（`src/data/glossary.ts`，PP 的全称）：`2 failed`
46. `      topic: 'pipeline-parallel',` 改成 `      topic: 'tensor-parallel',`（`src/data/glossary.ts`，PP 指到别的页）：`2 failed`
47. `.viz-explorable:has(.psx) .viz-slider:first-child { grid-template-columns: auto minmax(100px, 1fr) 10.5em; }` 改成 `.viz-explorable:has(.psx) .viz-slider { grid-template-columns: auto minmax(100px, 1fr) 10.5em; }`（`src/styles/viz.css`，三个滑块的取值都是 10.5em，两列时 m 的名字换行）：`2 failed`
48. `那一页的 $s$ 也是序列长度，本页的 $N$ 在那一页记作` 改成 `那页的 $s$ 也是序列长度，本页的 $N$ 在那一页记作`（`src/content/topics/distributed/zero-fsdp.mdx`，zero-fsdp 记号的另一半）：`2 failed`

前面是 Task 1 的 CSS 和组件（点亮的描边和它的前缀、只按内部接指针、字不接指针、每一类的颜色和透明度、平时的描边、读数行的底色、图例变淡、调度取值的一列、图例的位置、图注、标题、横轴、泳道的名字、读屏说明、`data-kind`）和解法里挂 key 的一行；中间是本页的数、式子、速览、模块里的次序和记号；后面是另外三页的半句话和指针、glossary 的 `PP`、调度取值一列的 CSS，最后一条是 zero-fsdp「记号」的半句。

`related` 改成单向的（比如去掉 activation-recompute 的 `pipeline-parallel`）不在上面：构建就失败。

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  152 passed (152)`、`Tests  1537 passed (1537)`（和 Task 1 一样）；pytest `1499 passed`（多了 `test_pipeline_schedules.py` 的 16 个）；`141 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（没有这个 venv 就跳过）
Expected：`1499 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1918 passed`、`12 skipped`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 214、对比 122、计算 113、开放 121、手撕 93，共 663 题（多了本页的 6 道：概念 2、计算 1、对比 1、开放 1、手撕 1）。

Run: `python3 -c 'import re;s=open("dist/index.html",encoding="utf-8").read();t=re.sub(r"<[^>]+>"," ",s);t=re.sub(r"\s+"," ",t);[print(m) for m in re.findall(r"(分布式训练 / Infra) (\d+ 个知识点 · \d+ 题|待补充)",t)]'`
Expected：`('分布式训练 / Infra', '5 个知识点 · 29 题')`。

Run: `command grep -n "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少\|乘以\|单作者\|省.*倍\|慢.*倍" src/content/topics/distributed/pipeline-parallel.mdx solutions/distributed/pipeline_schedules.py solutions/distributed/test_pipeline_schedules.py tests/e2e/pipeline-parallel.spec.ts`
Expected：没有输出。

Run: `command grep -n '@step:[0-9]* .*：' solutions/distributed/pipeline_schedules.py`
Expected：没有输出。

本页按 id 引用的论文都在 `papers` 里，`papers` 里的每一篇正文都引到了，2026 年 6 月以后的 id 只出现在答案里：

```bash
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))))' src/content/topics/distributed/pipeline-parallel.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' src/content/topics/distributed/pipeline-parallel.mdx
```

Expected：`pipeline-parallel.mdx [] []`，第二行 `[]`。

每句话最多一个全角冒号：

Run: `python3 .superpowers/sdd/10c-logs/colons.py src/content/topics/distributed/pipeline-parallel.mdx solutions/distributed/pipeline_schedules.py solutions/distributed/test_pipeline_schedules.py`
Expected：没有输出。

页面里的全大写缩写都登记过（`PP` 是本任务登记的，`SP`、`TP`、`HFU` 是 15a 的；`ZB-H1`、`ZB-H2`、`ZB-V`、`ZB1P`、`ZB-1p`、`SM`、`IB`、`RoCE`、`BERT` 写在反引号里）：

Run: `python3 -I .superpowers/sdd/15b-logs/scripts/abbrmdx.py src/data/glossary.ts src/content/topics/distributed/pipeline-parallel.mdx src/content/topics/distributed/activation-recompute.mdx src/content/topics/distributed/collectives-ddp.mdx src/content/topics/distributed/tensor-parallel.mdx src/content/topics/distributed/zero-fsdp.mdx`
Expected：每个文件后面都是 `[]`。

Run: `npm run build 2>&1 | command grep -ciE "unrecognized|strict mode"`
Expected：`0`。

- [ ] **Step 12: 量公式、代码块和图**

起预览：`npx astro preview --port 4399 --host 127.0.0.1`（用 `lsof -nP -t -iTCP:4399 -sTCP:LISTEN` 找到监听的 PID，`ps -o command= -p <PID>` 确认是本仓库的 `astro preview`）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs distributed/pipeline-parallel/ distributed/activation-recompute/ distributed/collectives-ddp/ distributed/tensor-parallel/; done`
Expected：两种配色一样。本页 `tables=[] displays=5 cut=0 minDisplaySlack=475 pageOverflow=0`，390 下 `pageOverflow=0 scrollingDisplays=0`；activation-recompute（`displays=7 cut=0 minDisplaySlack=422`）、collectives-ddp（`displays=4 cut=0 minDisplaySlack=431`）、tensor-parallel（`tables=[{"cw":760,"nat":709,"slack":51}] displays=6 cut=0 minDisplaySlack=452`）都和以前一样，390 下都是 `pageOverflow=0 scrollingDisplays=0`。这三页本任务只加半句话、一个指针或「相关」里的一项，不动式子和表。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs distributed/pipeline-parallel/ distributed/activation-recompute/ distributed/collectives-ddp/ distributed/tensor-parallel/ distributed/`
Expected：1280 下五页都是 `scrollingPre=[] scrollingAc=[]`。390 下本页答案里的代码块多出 325px、AnnotatedCode 多出 280px，activation-recompute（364、304px）、collectives-ddp（380、323px）、tensor-parallel（380、249px）和以前一样，都在自己的框里滚动，不算问题（D62）；模块页 `scrollingPre=[] scrollingAc=[]`。

Run: `ORIGIN=http://127.0.0.1:4399/ ALL=1 node .superpowers/sdd/15b-logs/scripts/slack390all.mjs distributed/pipeline-parallel/`
Expected：`displays=5 min390=65`，五个式子的余量依次是 172、164、87、65、238px，没有 `LOW` 行。最窄的是 1F1B 和 `ZB-H1` 的 bubble 那一组。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/15b-logs/scripts/svgfit.mjs figure.viz-explorable distributed/pipeline-parallel/`，再加 `PRESS='调度=End'`（`ZB-H1`、$p = 4$、$m = 8$，图例四对、方块里 96 个数）和 `PRESS='调度=End,流水线级数 p=End,micro-batch 数 m=End'`（`ZB-H1`、$p = 8$、$m = 32$）各跑一次
Expected：三次都是 1280 下一行 `svgWidth=704`、390 下一行 `svgWidth=294`，`pageOverflow=0`，字数依次是 `texts=80`、`texts=113`、`texts=20`，下面没有别的行（图例的名字不压色块由 spec 查）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/15b-logs/scripts/sliderw.mjs distributed/pipeline-parallel/`
Expected：十个宽度下三个滑块的名字都是一行（`h23`），轨道都宽于 100px：390、480、600 下三个一样（320、410、256），601 下 341、370、340，700 下 440、469、439，800、900、1280、1600 下 166、195、165（两列，调度和 $p$ 一行），1024 下 154、183、153。调度的取值「交错 1F1B（v = 2）」136px，601px 以上在 10.5em（143px）的一列里一行放下；600px 以下名字和取值一行、轨道一行。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/15b-logs/scripts/acwide.mjs distributed/pipeline-parallel/`
Expected：一个代码框，`"cw": 758`、`"sw": 758`（不滚动），`"wide": []`。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/15b-logs/scripts/inlinew.mjs distributed/pipeline-parallel/ distributed/activation-recompute/ distributed/collectives-ddp/ distributed/tensor-parallel/`
Expected：390 下展开全部答案，四页都是 `overflowing=0`（本页 347 个行内式子，最宽的 `(p - 1)T_F` 到 345px，框 350px）。

量完按 PID 停掉预览，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 人工看一遍**

1280 和 390、亮色和暗色各看一遍：每一行是一级，横轴是时间，前向是主色、反向（`ZB-H1` 里是 B）绿色、W 紫色、空闲是灰的方块，交错的第二个 chunk 浅一些。默认（GPipe、$p = 4$、$m = 8$）一步 33、每级空 9、占 27.3%，方块里写着 0 到 7；换成 1F1B 一步不变，每级最多存 4、3、2、1 个；交错一步 28.5；`ZB-H1` 一步 27，图例多一对 W。$p = 8$、$m = 32$ 时交错的方块很窄，指着图例的色块也能点亮那一类。指着一类方块，同一类的方块和色块描一圈 `--link-hl`，那一行读数和「手撕」一节代码里那一行亮起来，别的类和图例的名字变淡。

- [ ] **Step 14: 提交**

```bash
git add solutions/distributed/pipeline_schedules.py solutions/distributed/test_pipeline_schedules.py src/content/topics/distributed/pipeline-parallel.mdx tests/e2e/pipeline-parallel.spec.ts src/data/glossary.ts src/content/topics/distributed/activation-recompute.mdx tests/e2e/activation-recompute.spec.ts src/content/topics/distributed/collectives-ddp.mdx src/content/topics/distributed/tensor-parallel.mdx src/content/topics/distributed/zero-fsdp.mdx tests/e2e/zero-fsdp.spec.ts README.md
git commit -m "feat: pipeline-parallel topic, the fifth page of the distributed module, with the bubble as 2104.04473 v5 §2.2.1 counts it (p − 1 forwards at the start and p − 1 backwards at the end, t_pb = (p − 1)(t_f + t_b), (p − 1)/m of the ideal time, (p − 1)/(m + p − 1) of the step as 1811.06965 v5 §2.3's O((K − 1)/(M + K − 1)), m ≫ p, GPipe's re-materialisation and its M ≥ 4K remark), 1F1B (1806.03377 v1 §3.3's name, 2006.09503 v3 §3.2's PipeDream-Flush with one weight version and flushes, the same bubble as GPipe and at most p micro-batches in flight against GPipe's m by 2104.04473 v5 §2.2.1; the page's warm-up of min(m, p − r) forwards on stage r, which torch 2.12.0 and 2.15.0's Schedule1F1B also runs before its 1B1F loop, one warm-up forward fewer making p = 4, m = 8 take 54 instead of 33 and one more storing one more, the page's reading of why), the interleaved schedule (§2.2.2: v chunks a GPU, the bubble divided by v, v times the point-to-point traffic, m a multiple of p in v1 to v5 while torch only asks m to be a multiple of max(1, ⌊m/p⌋), the first stage holding L(1 + (p − 1)/(pv)) layers' worth, 2205.05198 v1 §4.2.3's formula in its letters, 124 layers for its table 3's GPT-3 run, the warm-up 2(p − r − 1) + (v − 1)p chunk forwards as torch's ScheduleInterleaved1F1B, §5.3.2's default schedule beating it at large batch without §4.1's scatter/gather), zero bubble (2401.10241 v1: B and W, W only after its own B, ZB-H1 a third of 1F1B's bubble at T_F = T_B = T_W with peak pM_B, table 2's three rows and table 1's M_B = sb(34h + 5as) and M_W = 32sbh, worker i holding (p − i + 1)M_B + (i − 1)M_W, ZB-H2's parallelogram with (2p − 1)M_B and §4's post-update validation with rollback, ZB-V's 2p chunks at pM_B, the abstract's 23% and 31% on up to 32 A100s; the page's ZB-H1 rule of doing the oldest W once stage r holds more than r, which equals torch 2.12.0 and 2.15.0's ScheduleInterleavedZeroBubble at one stage a GPU whose docstring says ZB1P, while §5.1's ZB-1p is the searched schedule; 2405.15362 v4's building blocks at 1/2 and 1/3 of 1F1B's activations and 7% to 55%), DualPipe (2412.19437 v2 §3.1 and §3.2: 2048 H800s, 16-way PP, 64-way EP over 8 nodes and ZeRO-1 without TP, the 1:1 computation-to-communication ratio, each chunk split into attention, all-to-all dispatch, MLP and all-to-all combine with the backward split as in zero bubble, figure 5's 8 PP ranks and 20 micro-batches, 20 SMs, table 2's (PP − 1)(F + B), (PP − 1)(F + B − 2W) and (PP/2 − 1)(F&B + B − 3W) with 1×, 1× and 2× parameters and PP, PP and PP + 1 activations, its B the full backward so its first two rows are 2401.10241's 1F1B and ZB-H1, stages and micro-batches only divisible by 2 against Chimera; 2107.06925 v5's two pipelines with up to half the bubbles and 1.16 to 2.34 times the throughput on 2,048 Piz Daint nodes; torch's ScheduleDualPipeV with two stages a GPU and m at least 2p), asynchronous pipelines in a follow-up (1806.03377 v1's weight stashing and up to 5 times data parallelism, 2006.09503 v3's 2BW with a one-step delay and up to 20 times on 64 V100s against tensor parallelism, and 2606.30634 from its abstract only), the calc answer (m = 512/16 = 32, 7/32 = 21.875% and 7/39 = 17.9%, interleaved 7/64 and 7/71, ZB-H1 7/96 and 7/103, at B = 128 7/8, 7/15, 7/16 and 7/24, bsh = 2^25 elements, 64 MiB a micro-batch, 4 GiB a step a pair and 8 GiB interleaved, 8 MiB a GPU with §4.1's scatter/gather at t = 8 and §5.7's up to 11%), a notation paragraph naming p, r, m, v, c, b, s, h, a, L, t, B = N_DP·b·m, T_F, T_B, T_W, M_B, M_W and i with 2104.04473's t_f, t_b, t_pb, t_id and d, GPipe's K and M (T in v1 to v4), DeepSeek's PP, F, B, W and F&B, torch's B, I and W, and the clashes with activation-recompute (its m is this page's v, its v the vocabulary, its B appendix A's micro-batch), tensor-parallel, collectives-ddp, zero-fsdp, params-flops and batch-size-noise-scale; PipelineExplorer in the figure section with a warning callout that it is a sketch and DualPipe is not in it, the figure-anchored compare question (117, 21, 17.9% and 7/32 with 32 micro-batches a stage for GPipe, 8 down to 1 for 1F1B, 106.5, 10.5, 9.86% and 7/64 with 11.5 to 4.5 interleaved, 103, 7, 6.80% and 7/96 with 8 a stage for ZB-H1, 46.7% at m = 8 and the interleaved first four stages capped at 8), and a pure-Python solution gpipe, one_f_one_b (split=True is ZB-H1), interleaved, simulate, bubble and peak_in_flight with run, closed_form, micro_batches, p2p_bytes and the figure twins outside the shown region, tested on the orders written out, every order holding each action once with its warm-up for p = 1 to 8 and m = 1 to 40, every start as early as its stage and inputs allow, the idle times, spans and peaks against the closed forms (v = 1 to 4 interleaved), GPT-3's 124 layers, table 2 for three sets of T_W < T_F < T_B and DeepSeek's two rows in its letters, the warm-up off by one, the answer's code giving the solution's results, wrong orders deadlocking, the calc and compare numbers, the orders against torch 2.12.0 and 2.15.0 (Schedule1F1B's executed _step_microbatches with a recording fake stage, ScheduleInterleaved1F1B and ScheduleInterleavedZeroBubble through _calculate_single_rank_operations, no process group, the checks, action letters and ZBV and DualPipeV docstrings read with inspect), the guards on both sides, unchanged inputs and the figure twins equal to src/lib/pipeline-schedule.ts at all 36 settings (88 mutations killed on both Pythons), and E2E pinning the sliders, readouts, aria-label and data- at the cited settings, every key's blocks and chips pointable at 1280 and 390 with elementFromPoint (on a phone a block narrower than 8 px gets the touch pointerdown and click on the element the hit test gives at its centre, since Chromium moves a tap on it to a neighbour, which is why the chips are there), the colours and 1.5px lit strokes in both themes, the block labels, no stray text and no legend name over a chip, every number in the answers and the prose, the notation and the other pages' halves, and the window paper's place (48 E2E mutations killed); PP registered in the glossary, activation-recompute points here, lists it as related and its spec moves the home-card pin here, collectives-ddp points here, the notation halves on activation-recompute, collectives-ddp, tensor-parallel and zero-fsdp (each names this page's letters, as this page names theirs), the module page lists five pages and the home tile reads 5 topics and 29 questions, README lists the keys and the solution (Vitest 152 files / 1537, pytest 1499 on torch 2.12.0 and 2.15.0, 141 pages)"
```

---

### Task 3: context-parallel 的分步图（`RingAttnStepper`）

**推荐模型：** standard（三个新文件照抄；CSS 末尾追加；README 一处按原文替换）

**Files:**
- Create: `src/lib/cp-ring.ts`、`src/components/viz/RingAttnStepper.tsx`、`tests/unit/cp-ring.test.tsx`
- Modify: `src/styles/viz.css`（末尾、Task 1 的 `psx__` 一节后面追加 `crx__` 一节）、`README.md`（图组件清单，`AbsPosExplorer` 那一条的前面；Task 1 在它前面加了 `PipelineExplorer`，本条接在 `PipelineExplorer` 后面）

**Interfaces:**
- Consumes：`Stepper`（`label`、`steps: { title, caption? }[]`、`children(step)`，只有上一步、下一步两个按钮，没有开关）、`Board`、全站的联动高亮（`data-hl` 和点亮时的 `[data-hl-on]`，和 FsdpStepper 一样的用法）。不读别的 lib：块数都是数出来的，没有要和别的页面共用的数。
- Produces：
  - `src/lib/cp-ring.ts`：设定 `CR_N`（4）、`CrLayout`（`'contig' | 'headtail'`）、`CR_LAYOUTS`（`['contig', 'headtail']`，左边按顺序切、右边头尾配对）、`CrKind`（`'full' | 'diag' | 'skip'`）、`CR_KINDS`、`CR_STEP_COUNT`（$N + 1 = 5$：第 0 步是两种切法一共要算的，第 1 到 4 步是 ring 的第 0 到 3 轮）；`crChunks(layout, r, n = CR_N)`（GPU $r$ 的两块：按顺序切 $[2r, 2r + 1]$，头尾配对 $[r, 2N - 1 - r]$）、`crOwner(layout, c, n)`、`crKind(q, k, n)`（$k < q$ 是 `full`，$k = q$ 是 `diag`，$k > q$ 是 `skip`）、`crSrc(r, j, n)`（第 $j$ 轮 GPU $r$ 手里的 K、V 是 GPU $(r - j) \bmod N$ 的）、`CrCount`（三种块各几个）、`crRound(layout, r, j, n)`、`crCum(layout, r, j, n)`（第 0 到 $j$ 轮累计）、`crWork(c)`（整块记 1、对角块记 1/2，本页的规则）、`crTime(layout, j, n)`（每轮取各卡计算量的最大值加起来）、`CrState`（`'all' | 'now' | 'done' | 'todo'`）和 `crState(layout, q, k, step)`、`crList(xs)`（每卡一个数用「 / 」连起来，只收非空的非负安全整数）、`CrReadouts` 和 `crReadouts(step)`（第 0 步 10 个键 `full-c-sum`、`full-h-sum`、`diag-c-sum`、`diag-h-sum`、`skip-c-sum`、`skip-h-sum`、`work-c`、`work-h`、`time-c`、`time-h`；第 1 到 4 步 15 个键 `src`、`full-c`、`full-h`、`diag-c`、`diag-h`、`skip-c`、`skip-h` 加上第 0 步除了两个 `skip-*-sum` 的 8 个；`c` 是按顺序切，`h` 是头尾配对）、几何 `CRX`（`W` 400、`H` 262、`TITLE_Y` 12、`GX` `[40, 232]`、`COL_Y` 26、`GY` 30、`C` 16、`INSET` 0.5、`CHIP` 6、`BAR_TITLE_Y` 172、`BAR_Y` 178、`BAR_H` 9、`BAR_STEP` 12、`U` 8、`LEGEND_Y` 240、`LEGEND_Y2` 254）、`CrxBox`、`crxCell(layout, q, k)`（往里缩 0.5 的 15 × 15 方框）、`crxTri(layout, q)`（对角块的下三角）、`CrxBar` 和 `crxBar(layout, r, count)`（整块一段每块 8 宽，接着对角块一段每块 4 宽）。越界都抛错，错误信息是英文（`the GPU count must be a positive integer, got …`、`the layout is contig or headtail, got …`、`the GPU index is an integer in [0, 3], got …` 这一类、`the step is an integer in [0, 4], got …`、`the counts are non-negative safe integers, got …`），Task 4 的 Python 孪生照抄。
  - `src/components/viz/RingAttnStepper.tsx`：命名导出 `RING_STEPS`（5 步的标题和说明）、`RingAttnFigure({ step })`，默认导出 `RingAttnStepper`（页面里用 `client:visible`），Stepper 的 `label` 是「因果 Ring Attention：4 张卡、序列切成 8 块，按顺序切和头尾配对并排，一轮一轮看每卡算哪些块」。5 步的标题：「① 两种切法：每卡两块 query」「② 第 1 轮：先算自己的 K、V」「③ 第 2 轮：按顺序切时 GPU 0 空等」「④ 第 3 轮：空等的卡多了一张」「⑤ 第 4 轮：传了 3 次，算完」。
  - 联动 key：`full`、`diag`、`skip`，各是两张网格里那一种块、两组条里的那一段（`skip` 没有条）、它们接指针的透明形状和一行读数；`ring` 是「手里的 K、V 来自哪张卡」那一行读数（第 0 步是讲 ring 怎么传的一行）。计算量那一行和图例没有 key。Task 4 的解法给四个 key 各挂几行代码。
  - 类名（Task 4 的 E2E 用）：`crx`（`data-step` 是 0 到 4）、`crx__frame`、`crx__title`、`crx__num`、`crx__chip`、`crx__gpu`、`crx__val`、`crx__set`（`--full`、`--diag`、`--skip`）、`crx__cell`（`--full`、`--diag`、`--skip`；`crx__g0` 到 `crx__g3` 是这一行的 query 在哪张卡上；`crx__st--all`、`--now`、`--done`、`--todo`；`data-l` 是 `c` 或 `h`，`data-q`、`data-k`）、`crx__bar`（`--full`、`--diag`，`crx__g0` 到 `crx__g3`，`data-l`、`data-r`）、`crx__hit`、`crx__key`、`crx__pair`（`--g0` 到 `--g3`、`--full`、`--diag`、`--skip`、`--now`、`--done`、`--todo`、`--held`）、`crx__swatch`、`crx__name`、`crx__read`、`crx__row-read`、`crx__note`，读数的 `b[data-v]`（`crReadouts` 的键）。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/cp-ring.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import RingAttnStepper, { RING_STEPS, RingAttnFigure } from '../../src/components/viz/RingAttnStepper';
import { CR_KINDS, CR_LAYOUTS, CR_N, CR_STEP_COUNT, CRX, crChunks, crCum, crKind, crList, crOwner, crReadouts, crRound, crSrc, crState, crTime, crWork, crxBar, crxCell, crxTri, type CrCount, type CrKind, type CrLayout } from '../../src/lib/cp-ring';

const render = (step: number) => renderToStaticMarkup(<RingAttnFigure step={step} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const range = (n: number) => Array.from({ length: n }, (_, i) => i);
const cnt = (full: number, diag: number, skip: number): CrCount => ({ full, diag, skip });
const TAG = { contig: 'c', headtail: 'h' } as const;
// torch 2.12.0 和 2.15.0 的私有类 _HeadTailLoadBalancer(16, 4, "cpu")._generate_indices() 的结果（facts-cp §9 在两个版本里调用过，一样）：16 个 token 分给 4 张卡，每卡 4 个；这里只写成常数，不 import torch
const TORCH_HEAD_TAIL_16_4 = [0, 1, 14, 15, 2, 3, 12, 13, 4, 5, 10, 11, 6, 7, 8, 9];
// 每一步的读数，「键=值」用「|」隔开；第 0 步是一共要算的，之后是 ring 的第 0 到 3 轮（c 按顺序切，h 头尾配对，每个值是 GPU 0 到 GPU 3）
const TABLE = [
  'full-c-sum=1 / 5 / 9 / 13|full-h-sum=7 / 7 / 7 / 7|diag-c-sum=2 / 2 / 2 / 2|diag-h-sum=2 / 2 / 2 / 2|work-c=2 / 6 / 10 / 14|work-h=8 / 8 / 8 / 8|time-c=14|time-h=8|skip-c-sum=13 / 9 / 5 / 1|skip-h-sum=7 / 7 / 7 / 7',
  'src=0 / 1 / 2 / 3|full-c=1 / 1 / 1 / 1|full-h=1 / 1 / 1 / 1|diag-c=2 / 2 / 2 / 2|diag-h=2 / 2 / 2 / 2|skip-c=1 / 1 / 1 / 1|skip-h=1 / 1 / 1 / 1|full-c-sum=1 / 1 / 1 / 1|full-h-sum=1 / 1 / 1 / 1|diag-c-sum=2 / 2 / 2 / 2|diag-h-sum=2 / 2 / 2 / 2|work-c=2 / 2 / 2 / 2|work-h=2 / 2 / 2 / 2|time-c=2|time-h=2',
  'src=3 / 0 / 1 / 2|full-c=0 / 4 / 4 / 4|full-h=2 / 2 / 2 / 2|diag-c=0 / 0 / 0 / 0|diag-h=0 / 0 / 0 / 0|skip-c=4 / 0 / 0 / 0|skip-h=2 / 2 / 2 / 2|full-c-sum=1 / 5 / 5 / 5|full-h-sum=3 / 3 / 3 / 3|diag-c-sum=2 / 2 / 2 / 2|diag-h-sum=2 / 2 / 2 / 2|work-c=2 / 6 / 6 / 6|work-h=4 / 4 / 4 / 4|time-c=6|time-h=4',
  'src=2 / 3 / 0 / 1|full-c=0 / 0 / 4 / 4|full-h=2 / 2 / 2 / 2|diag-c=0 / 0 / 0 / 0|diag-h=0 / 0 / 0 / 0|skip-c=4 / 4 / 0 / 0|skip-h=2 / 2 / 2 / 2|full-c-sum=1 / 5 / 9 / 9|full-h-sum=5 / 5 / 5 / 5|diag-c-sum=2 / 2 / 2 / 2|diag-h-sum=2 / 2 / 2 / 2|work-c=2 / 6 / 10 / 10|work-h=6 / 6 / 6 / 6|time-c=10|time-h=6',
  'src=1 / 2 / 3 / 0|full-c=0 / 0 / 0 / 4|full-h=2 / 2 / 2 / 2|diag-c=0 / 0 / 0 / 0|diag-h=0 / 0 / 0 / 0|skip-c=4 / 4 / 4 / 0|skip-h=2 / 2 / 2 / 2|full-c-sum=1 / 5 / 9 / 13|full-h-sum=7 / 7 / 7 / 7|diag-c-sum=2 / 2 / 2 / 2|diag-h-sum=2 / 2 / 2 / 2|work-c=2 / 6 / 10 / 14|work-h=8 / 8 / 8 / 8|time-c=14|time-h=8',
];
// 网格每一格在每一步的状态：a 全画（第 0 步）、n 本轮、d 之前的轮、t 还没轮到；每步 8 行（q = 0 到 7），每行 8 个字（k = 0 到 7）
const STATES: Record<CrLayout, string[]> = {
  contig: [
    'aaaaaaaa aaaaaaaa aaaaaaaa aaaaaaaa aaaaaaaa aaaaaaaa aaaaaaaa aaaaaaaa',
    'nntttttt nntttttt ttnntttt ttnntttt ttttnntt ttttnntt ttttttnn ttttttnn',
    'ddttttnn ddttttnn nnddtttt nnddtttt ttnnddtt ttnnddtt ttttnndd ttttnndd',
    'ddttnndd ddttnndd ddddttnn ddddttnn nnddddtt nnddddtt ttnndddd ttnndddd',
    'ddnndddd ddnndddd ddddnndd ddddnndd ddddddnn ddddddnn nndddddd nndddddd',
  ],
  headtail: [
    'aaaaaaaa aaaaaaaa aaaaaaaa aaaaaaaa aaaaaaaa aaaaaaaa aaaaaaaa aaaaaaaa',
    'nttttttn tnttttnt ttnttntt tttnnttt tttnnttt ttnttntt tnttttnt nttttttn',
    'dttnnttd ndttttdn tndttdnt ttnddntt ttnddntt tndttdnt ndttttdn dttnnttd',
    'dtnddntd ddtnntdd nddttddn tnddddnt tnddddnt nddttddn ddtnntdd dtnddntd',
    'dnddddnd ddnddndd dddnnddd nddddddn nddddddn dddnnddd ddnddndd dnddddnd',
  ],
};
const table = (step: number) => Object.entries(crReadouts(step)).map(([k, x]) => `${k}=${x}`).join('|');

describe('the causal ring (data)', () => {
  it('the two layouts: GPU r holds chunks 2r, 2r + 1 or r, 2N − 1 − r, every chunk on exactly one GPU; head-tail is torch’s _HeadTailLoadBalancer(16, 4) pattern', () => {
    expect([CR_N, CR_STEP_COUNT, CR_LAYOUTS, CR_KINDS]).toEqual([4, 5, ['contig', 'headtail'], ['full', 'diag', 'skip']]);
    expect(range(4).map((r) => crChunks('contig', r))).toEqual([
      [0, 1],
      [2, 3],
      [4, 5],
      [6, 7],
    ]);
    expect(range(4).map((r) => crChunks('headtail', r))).toEqual([
      [0, 7],
      [1, 6],
      [2, 5],
      [3, 4],
    ]);
    expect(range(8).map((c) => crOwner('contig', c))).toEqual([0, 0, 1, 1, 2, 2, 3, 3]);
    expect(range(8).map((c) => crOwner('headtail', c))).toEqual([0, 1, 2, 3, 3, 2, 1, 0]);
    // 16 个 token 切成 8 块、每块 2 个：torch 给 rank r 的 4 个 token 正好是第 r 块和第 7 − r 块
    for (const r of range(4)) expect([...new Set(TORCH_HEAD_TAIL_16_4.slice(4 * r, 4 * r + 4).map((t) => Math.floor(t / 2)))]).toEqual(crChunks('headtail', r));
    for (const n of range(8).map((i) => i + 1))
      for (const l of CR_LAYOUTS) {
        const all = range(n).flatMap((r) => crChunks(l, r, n));
        expect([...all].sort((x, y) => x - y)).toEqual(range(2 * n));
        for (const r of range(n)) for (const c of crChunks(l, r, n)) expect(crOwner(l, c, n)).toBe(r);
      }
  });

  it('the kinds: k < q is a full block, k = q a diagonal block, k > q is skipped; 28, 8 and 28 of the 8 × 8 grid', () => {
    expect([crKind(7, 0), crKind(2, 1), crKind(3, 3), crKind(0, 7), crKind(1, 2)]).toEqual(['full', 'full', 'diag', 'skip', 'skip']);
    const kinds = range(8).flatMap((q) => range(8).map((k) => crKind(q, k)));
    expect(CR_KINDS.map((k) => kinds.filter((x) => x === k).length)).toEqual([28, 8, 28]);
    expect(crKind(1, 0, 1)).toBe('full');
  });

  it('the ring: in round j GPU r holds the K and V of GPU (r − j) mod N, which it got from GPU r − 1; over N rounds every GPU sees every GPU’s once', () => {
    expect(range(4).map((j) => range(4).map((r) => crSrc(r, j)))).toEqual([
      [0, 1, 2, 3],
      [3, 0, 1, 2],
      [2, 3, 0, 1],
      [1, 2, 3, 0],
    ]);
    for (const n of range(8).map((i) => i + 1))
      for (const r of range(n)) {
        expect(new Set(range(n).map((j) => crSrc(r, j, n))).size).toBe(n);
        expect(crSrc(r, 0, n)).toBe(r);
        // 下一轮 GPU r 手里的，就是这一轮 GPU r − 1 手里的（每轮发给 r + 1）
        for (const j of range(n - 1)) expect(crSrc(r, j + 1, n)).toBe(crSrc((r - 1 + n) % n, j, n));
      }
  });

  it('every block on or below the diagonal is computed exactly once, by the GPU holding its query, in the round that GPU holds its key', () => {
    for (const n of range(8).map((i) => i + 1))
      for (const l of CR_LAYOUTS) {
        const seen = new Map<string, number>();
        for (const j of range(n))
          for (const r of range(n)) {
            const ks = crChunks(l, crSrc(r, j, n), n);
            const c = cnt(0, 0, 0);
            for (const q of crChunks(l, r, n))
              for (const k of ks) {
                const kind = crKind(q, k, n);
                c[kind] += 1;
                if (kind === 'skip') continue;
                expect(seen.has(`${q},${k}`)).toBe(false);
                seen.set(`${q},${k}`, j);
                expect(j).toBe((crOwner(l, q, n) - crOwner(l, k, n) + n) % n);
              }
            expect(crRound(l, r, j, n)).toEqual(c);
          }
        expect(seen.size).toBe(n * (2 * n + 1));
      }
  });

  it('per GPU and round: 1 full and 2 diagonal blocks first; then contiguous has 4 full or none, head-tail 2 full every round; totals 4r + 1 against 2N − 1', () => {
    for (const n of range(8).map((i) => i + 1))
      for (const r of range(n)) {
        for (const l of CR_LAYOUTS) expect(crRound(l, r, 0, n)).toEqual(cnt(1, 2, 1));
        for (const j of range(n).slice(1)) {
          expect(crRound('contig', r, j, n)).toEqual(j <= r ? cnt(4, 0, 0) : cnt(0, 0, 4));
          expect(crRound('headtail', r, j, n)).toEqual(cnt(2, 0, 2));
        }
        expect(crCum('contig', r, n - 1, n)).toEqual(cnt(4 * r + 1, 2, 4 * n - 3 - 4 * r));
        expect(crCum('headtail', r, n - 1, n)).toEqual(cnt(2 * n - 1, 2, 2 * n - 1));
        for (const j of range(n)) expect(crCum('contig', r, j, n).full).toBe(1 + 4 * Math.min(j, r));
      }
    expect(range(4).map((r) => crCum('contig', r, 3).full)).toEqual([1, 5, 9, 13]);
    expect(range(4).map((r) => crCum('headtail', r, 3).full)).toEqual([7, 7, 7, 7]);
    // 块数（对角块记 1 块）：3、7、11、15 和 9
    expect(range(4).map((r) => crCum('contig', r, 3).full + crCum('contig', r, 3).diag)).toEqual([3, 7, 11, 15]);
    expect(crCum('headtail', 2, 3).full + crCum('headtail', 2, 3).diag).toBe(9);
  });

  it('work counts a diagonal block as half; every round waits for its busiest GPU: 4N − 2 = 14 contiguous, 2N = 8 head-tail, 1.75 = 2 − 1/N times', () => {
    expect([crWork(cnt(13, 2, 1)), crWork(cnt(0, 0, 4)), crWork(cnt(1, 1, 0))]).toEqual([14, 0, 1.5]);
    expect(range(4).map((j) => crTime('contig', j))).toEqual([2, 6, 10, 14]);
    expect(range(4).map((j) => crTime('headtail', j))).toEqual([2, 4, 6, 8]);
    for (const n of range(8).map((i) => i + 1)) {
      expect(crTime('contig', n - 1, n)).toBe(4 * n - 2);
      expect(crTime('headtail', n - 1, n)).toBe(2 * n);
      // 头尾配对每卡都一样，等于平均：没有空等
      for (const r of range(n)) expect(crWork(crCum('headtail', r, n - 1, n))).toBe(2 * n);
      expect(crTime('contig', n - 1, n) / crTime('headtail', n - 1, n)).toBeCloseTo(2 - 1 / n, 12);
    }
    expect(crTime('contig', 3) / crTime('headtail', 3)).toBe(1.75);
  });

  it('the state of every cell at every step', () => {
    for (const l of CR_LAYOUTS)
      for (const s of range(CR_STEP_COUNT)) {
        const rows = range(8).map((q) => range(8).map((k) => crState(l, q, k, s)[0]).join(''));
        expect(rows.join(' '), `${l} ${s}`).toBe(STATES[l][s]);
        if (s === 0) continue;
        // 本轮的格子：每一行是它的卡这一轮手里的那两块 key
        for (const q of range(8)) expect(range(8).filter((k) => crState(l, q, k, s) === 'now')).toEqual(crChunks(l, crSrc(crOwner(l, q), s - 1)));
      }
  });

  it('the readouts at every step: the totals first, then each round and the running sums', () => {
    for (const s of range(CR_STEP_COUNT)) expect(table(s), `step ${s}`).toBe(TABLE[s]);
    const [first, last] = [crReadouts(0), crReadouts(CR_STEP_COUNT - 1)];
    for (const k of ['full-c-sum', 'full-h-sum', 'diag-c-sum', 'diag-h-sum', 'work-c', 'work-h', 'time-c', 'time-h']) expect(last[k], k).toBe(first[k]);
  });

  it('the guards, on both sides, and crList’s range', () => {
    for (const bad of [0, -1, 1.5, NaN, Infinity, true as unknown as number]) {
      expect(() => crChunks('contig', 0, bad)).toThrow(`the GPU count must be a positive integer, got ${bad}`);
      expect(() => crSrc(0, 0, bad)).toThrow(`the GPU count must be a positive integer, got ${bad}`);
      expect(() => crTime('contig', 0, bad)).toThrow(`the GPU count must be a positive integer, got ${bad}`);
    }
    for (const bad of ['ring', '', 'Contig']) {
      expect(() => crChunks(bad as CrLayout, 0)).toThrow(`the layout is contig or headtail, got ${bad}`);
      expect(() => crOwner(bad as CrLayout, 0)).toThrow(`the layout is contig or headtail, got ${bad}`);
      expect(() => crxCell(bad as CrLayout, 0, 0)).toThrow(`the layout is contig or headtail, got ${bad}`);
    }
    for (const bad of [-1, 4, 0.5, NaN]) {
      expect(() => crChunks('headtail', bad)).toThrow(`the GPU index is an integer in [0, 3], got ${bad}`);
      expect(() => crSrc(bad, 0)).toThrow(`the GPU index is an integer in [0, 3], got ${bad}`);
      expect(() => crSrc(0, bad)).toThrow(`the round is an integer in [0, 3], got ${bad}`);
      expect(() => crCum('contig', 0, bad)).toThrow(`the round is an integer in [0, 3], got ${bad}`);
      expect(() => crTime('headtail', bad)).toThrow(`the round is an integer in [0, 3], got ${bad}`);
      expect(() => crxBar('contig', bad, cnt(1, 2, 1))).toThrow(`the GPU index is an integer in [0, 3], got ${bad}`);
    }
    for (const bad of [-1, 8, 2.5, NaN]) {
      expect(() => crOwner('contig', bad)).toThrow(`the chunk index is an integer in [0, 7], got ${bad}`);
      expect(() => crKind(bad, 0)).toThrow(`the query chunk is an integer in [0, 7], got ${bad}`);
      expect(() => crKind(0, bad)).toThrow(`the key chunk is an integer in [0, 7], got ${bad}`);
      expect(() => crxCell('contig', bad, 0)).toThrow(`the query chunk is an integer in [0, 7], got ${bad}`);
      expect(() => crxCell('contig', 0, bad)).toThrow(`the key chunk is an integer in [0, 7], got ${bad}`);
    }
    // 边上的值都收：最后一张卡、最后一轮、最后一块
    expect([crChunks('contig', 3), crSrc(3, 3), crOwner('headtail', 7), crKind(7, 7)]).toEqual([[6, 7], 0, 0, 'diag']);
    expect(crChunks('headtail', 0, 1)).toEqual([0, 1]);
    for (const bad of [-1, 5, 0.5, NaN]) {
      expect(() => crState('contig', 0, 0, bad)).toThrow(`the step is an integer in [0, 4], got ${bad}`);
      expect(() => crReadouts(bad)).toThrow(`the step is an integer in [0, 4], got ${bad}`);
      expect(() => render(bad)).toThrow(`step ${bad} out of range`);
    }
    // crList 只收非负的安全整数：0 和 2⁵³ − 1 收，−1、2⁵³、1.5 和空的都不收
    expect([crList([0]), crList([2 ** 53 - 1, 3])]).toEqual(['0', '9007199254740991 / 3']);
    for (const bad of [[-1], [2 ** 53], [1.5], [], [NaN], [2, Infinity]]) expect(() => crList(bad)).toThrow(`the counts are non-negative safe integers, got ${bad.join(', ')}`);
    for (const bad of [cnt(-1, 0, 0), cnt(0, 0.5, 0), cnt(0, 0, NaN)]) expect(() => crxBar('contig', 0, bad)).toThrow(`the counts are non-negative safe integers, got ${bad.full}, ${bad.diag}, ${bad.skip}`);
  });
});

/** 一种块在每一步画出来的样子：先是两张网格里的格子和两组条里的那一段，再是一样多、一样大的透明形状 */
function expectedSet(kind: CrKind, step: number): string {
  const j = step === 0 ? CR_N - 1 : step - 1;
  const vis: string[] = [];
  const hit: string[] = [];
  for (const l of CR_LAYOUTS)
    for (const q of range(8))
      for (const k of range(8)) {
        if (crKind(q, k) !== kind) continue;
        const st = crState(l, q, k, step);
        const g = crOwner(l, q);
        const data = `data-l="${TAG[l]}" data-q="${q}" data-k="${k}"`;
        const b = crxCell(l, q, k);
        if (kind === 'diag') {
          vis.push(`<polygon class="crx__cell crx__cell--diag crx__g${g} crx__st--${st}" points="${crxTri(l, q)}" ${data}></polygon>`);
          hit.push(`<polygon class="crx__hit" points="${crxTri(l, q)}"></polygon>`);
        } else {
          vis.push(
            kind === 'full'
              ? `<rect class="crx__cell crx__cell--full crx__g${g} crx__st--${st}" x="${b.x}" y="${b.y}" width="15" height="15" ${data}></rect>`
              : `<rect class="crx__cell crx__cell--skip crx__st--${st}" x="${b.x + 0.5}" y="${b.y + 0.5}" width="14" height="14" ${data}></rect>`,
          );
          hit.push(`<rect class="crx__hit" x="${b.x}" y="${b.y}" width="15" height="15"></rect>`);
        }
      }
  if (kind !== 'skip')
    for (const l of CR_LAYOUTS)
      for (const r of range(4)) {
        const bar = crxBar(l, r, crCum(l, r, j));
        const seg = kind === 'full' ? bar.full : bar.diag;
        vis.push(`<rect class="crx__bar crx__bar--${kind} crx__g${r}" x="${seg.x}" y="${seg.y}" width="${seg.w}" height="9" data-l="${TAG[l]}" data-r="${r}"></rect>`);
        hit.push(`<rect class="crx__hit" x="${seg.x}" y="${seg.y}" width="${seg.w}" height="9"></rect>`);
      }
  return `<g class="crx__set crx__set--${kind}" data-hl="${kind}">${vis.join('')}${hit.join('')}</g>`;
}

describe('RingAttnFigure', () => {
  it('the geometry: CRX, the cells, the triangles and the bars, all on the board', () => {
    expect(CRX).toEqual({ W: 400, H: 262, TITLE_Y: 12, GX: [40, 232], COL_Y: 26, GY: 30, C: 16, INSET: 0.5, CHIP: 6, BAR_TITLE_Y: 172, BAR_Y: 178, BAR_H: 9, BAR_STEP: 12, U: 8, LEGEND_Y: 240, LEGEND_Y2: 254 });
    expect([crxCell('contig', 0, 0), crxCell('contig', 7, 0), crxCell('headtail', 7, 7), crxCell('headtail', 0, 3)]).toEqual([
      { x: 40.5, y: 30.5, w: 15, h: 15 },
      { x: 40.5, y: 142.5, w: 15, h: 15 },
      { x: 344.5, y: 142.5, w: 15, h: 15 },
      { x: 280.5, y: 30.5, w: 15, h: 15 },
    ]);
    // 下三角：左上、左下、右下；块里第 i 个 query 只看前 i 个 key
    expect([crxTri('contig', 0), crxTri('headtail', 5)]).toEqual(['40.5,30.5 40.5,45.5 55.5,45.5', '312.5,110.5 312.5,125.5 327.5,125.5']);
    expect(crxBar('headtail', 3, cnt(7, 2, 7))).toEqual({ y: 214, full: { x: 232, y: 214, w: 56, h: 9 }, diag: { x: 288, y: 214, w: 8, h: 9 }, end: 296 });
    expect(crxBar('contig', 0, cnt(1, 2, 13))).toEqual({ y: 178, full: { x: 40, y: 178, w: 8, h: 9 }, diag: { x: 48, y: 178, w: 8, h: 9 }, end: 56 });
    // 两张网格不重叠，右边那张的行号（右对齐在 x0 − 12，一个 9px 的数字约 5 宽）在左边那张的右边以外；网格下面 14 是条的标题，条在网格的宽里
    const right = CRX.GX[0] + 8 * CRX.C;
    expect(right).toBe(168);
    expect(CRX.GX[1] - 3 - CRX.CHIP - 3 - 5).toBeGreaterThan(right);
    expect(CRX.GX[1] + 8 * CRX.C).toBeLessThanOrEqual(CRX.W - 4);
    expect(CRX.BAR_TITLE_Y - (CRX.GY + 8 * CRX.C)).toBe(14);
    expect(CRX.BAR_Y - CRX.BAR_TITLE_Y).toBeGreaterThanOrEqual(6);
    // 最长的条（按顺序切的 GPU 3，14 个单位）是 112 宽，值写在右边 3，按每个数字 6 宽算到 167，不碰右边的「GPU 0」（右对齐在 228，9px 时约 24 宽）
    const longest = crxBar('contig', 3, crCum('contig', 3, 3));
    expect([longest.end, longest.end + 3 + 2 * 6]).toEqual([152, 167]);
    expect(longest.end + 3 + 2 * 6).toBeLessThan(CRX.GX[1] - 4 - 27);
    expect(crxBar('headtail', 3, crCum('headtail', 3, 3)).end + 3 + 6).toBeLessThanOrEqual(CRX.W - 4);
    expect(CRX.BAR_Y + 3 * CRX.BAR_STEP + CRX.BAR_H).toBe(223);
    expect(CRX.LEGEND_Y - 8 - (CRX.BAR_Y + 3 * CRX.BAR_STEP + CRX.BAR_H)).toBeGreaterThanOrEqual(8);
    expect(CRX.LEGEND_Y2 - CRX.LEGEND_Y).toBe(14);
    expect(CRX.LEGEND_Y2 + 2.7 + 4).toBeLessThanOrEqual(CRX.H);
    // 每根条的每一段都不窄于 8（整块那一段最少是 1 块，对角块那一段总是 2 块），不用另给小格
    for (const s of range(CR_STEP_COUNT))
      for (const l of CR_LAYOUTS)
        for (const r of range(4)) {
          const b = crxBar(l, r, crCum(l, r, s === 0 ? 3 : s - 1));
          expect([b.full.w >= 8, b.diag.w >= 8], `${s} ${l} ${r}`).toEqual([true, true]);
        }
  });

  it('each kind is one group: its cells in both grids and its bar segments, then a transparent hit of exactly each one’s shape; drawn full, diag, skip; no two hits overlap', () => {
    for (const s of range(CR_STEP_COUNT)) {
      const html = render(s);
      expect(html, `step ${s}`).toContain(`对角块记 1/2）</text>${CR_KINDS.map((k) => expectedSet(k, s)).join('')}<g class="crx__key">`);
      expect([...html.matchAll(/data-hl="(\w+)"/g)].map((m) => m[1])).toEqual(['full', 'diag', 'skip', 'ring', 'full', 'diag', 'skip']);
      // 从画出来的形状核对：每个看得见的形状后面都有一个一样大的透明形状（对角块是同一个三角形），接指针的矩形互不重叠，都在画板里
      const rects = [...html.matchAll(/<rect class="crx__hit" x="([^"]+)" y="([^"]+)" width="([^"]+)" height="([^"]+)">/g)].map((m) => ({ x: +m[1], y: +m[2], w: +m[3], h: +m[4] }));
      const tris = [...html.matchAll(/<polygon class="crx__hit" points="([^"]+)">/g)].map((m) => m[1]);
      expect([rects.length, tris.length]).toEqual([2 * (28 + 28) + 2 * 2 * 4, 2 * 8]);
      expect(tris).toEqual([...html.matchAll(/<polygon class="crx__cell crx__cell--diag [^"]+" points="([^"]+)"/g)].map((m) => m[1]));
      for (const [i, p] of rects.entries()) {
        expect(p.x >= 0 && p.x + p.w <= CRX.W && p.y >= 0 && p.y + p.h <= CRX.H).toBe(true);
        for (const q of rects.slice(i + 1)) expect(p.x + p.w <= q.x || q.x + q.w <= p.x || p.y + p.h <= q.y || q.y + q.h <= p.y, `${s} ${JSON.stringify(p)} ${JSON.stringify(q)}`).toBe(true);
      }
      // 不用算的块画 14 × 14 的方框和 1 宽的描边，外沿正好是它那块 15 × 15 的透明矩形
      expect(count(html, /class="crx__cell crx__cell--skip [^"]+" x="[^"]+" y="[^"]+" width="14" height="14"/g)).toBe(56);
      expect(count(html, /class="crx__cell crx__cell--full [^"]+" x="[^"]+" y="[^"]+" width="15" height="15"/g)).toBe(56);
      expect(html).not.toContain('<!--');
    }
    // 每一步每张网格各状态的格子数（整块、对角块和不用算的都算）
    const states = (s: number) => [...render(s).matchAll(/class="crx__cell crx__cell--\w+ (?:crx__g\d )?crx__st--(\w+)" (?:x="[^"]+" y="[^"]+" width="[^"]+" height="[^"]+"|points="[^"]+") data-l="(\w)"/g)].map((m) => `${m[2]}${m[1]}`);
    const tally = (s: number) => ['call', 'cnow', 'cdone', 'ctodo', 'hall', 'hnow', 'hdone', 'htodo'].map((k) => states(s).filter((x) => x === k).length);
    expect(range(5).map(tally)).toEqual([
      [64, 0, 0, 0, 64, 0, 0, 0],
      [0, 16, 0, 48, 0, 16, 0, 48],
      [0, 16, 16, 32, 0, 16, 16, 32],
      [0, 16, 32, 16, 0, 16, 32, 16],
      [0, 16, 48, 0, 0, 16, 48, 0],
    ]);
  });

  it('the frame: the titles, the key-chunk numbers, the query-chunk numbers with their owner chips, the bars’ labels and values at every step', () => {
    for (const s of range(CR_STEP_COUNT)) {
      const html = render(s);
      const j = s === 0 ? 3 : s - 1;
      for (const [li, l] of CR_LAYOUTS.entries()) {
        const x0 = CRX.GX[li];
        const title = `<text class="crx__title" x="${x0 + 64}" y="12" text-anchor="middle">${l === 'contig' ? '按顺序切' : '头尾配对'}</text>`;
        const cols = range(8).map((k) => `<text class="crx__num" x="${x0 + 16 * k + 8}" y="26" text-anchor="middle">${k}</text>`);
        const rows = range(8).map((q) => `<g><rect class="crx__chip crx__g${crOwner(l, q)}" x="${x0 - 9}" y="${30 + 16 * q + 5}" width="6" height="6"></rect><text class="crx__num" x="${x0 - 12}" y="${30 + 16 * q + 8}" text-anchor="end" dominant-baseline="central">${q}</text></g>`);
        const bars = range(4).map((r) => {
          const c = crCum(l, r, j);
          const bar = crxBar(l, r, c);
          return `<g><text class="crx__gpu" x="${x0 - 4}" y="${bar.y + 4.5}" text-anchor="end" dominant-baseline="central">GPU ${r}</text><text class="crx__val" x="${bar.end + 3}" y="${bar.y + 4.5}" dominant-baseline="central">${crWork(c)}</text></g>`;
        });
        expect(html, `${s} ${l}`).toContain(`<g class="crx__frame">${title}${cols.join('')}${rows.join('')}${bars.join('')}</g>`);
      }
      expect(html).toContain('<text class="crx__title" x="200" y="172" text-anchor="middle">每卡的计算量（整块记 1，对角块记 1/2）</text>');
      expect(count(html, /<text /g)).toBe(2 * (1 + 8 + 8 + 4 + 4) + 1 + 4 + 3 + 4);
    }
    // 条上的值：第 3 步（第 2 轮）按顺序切 2、6、6、6，头尾配对 4
    expect([...render(2).matchAll(/<text class="crx__val" x="([^"]+)" y="[^"]+" dominant-baseline="central">(\d+)</g)].map((m) => `${m[2]}@${m[1]}`)).toEqual(['2@59', '6@91', '6@91', '6@91', '4@267', '4@267', '4@267', '4@267']);
  });

  it('the legend: four GPU colours, three kinds and four states, without keys', () => {
    const html = render(0);
    expect(html).toContain(
      '<g class="crx__key"><g class="crx__pair crx__pair--g0"><rect class="crx__swatch crx__g0" x="4" y="232" width="8" height="8"></rect><text class="crx__name" x="15" y="240">GPU 0</text></g><g class="crx__pair crx__pair--g1"><rect class="crx__swatch crx__g1" x="50" y="232" width="8" height="8"></rect><text class="crx__name" x="61" y="240">GPU 1</text></g><g class="crx__pair crx__pair--g2"><rect class="crx__swatch crx__g2" x="96" y="232" width="8" height="8"></rect><text class="crx__name" x="107" y="240">GPU 2</text></g><g class="crx__pair crx__pair--g3"><rect class="crx__swatch crx__g3" x="142" y="232" width="8" height="8"></rect><text class="crx__name" x="153" y="240">GPU 3</text></g>' +
        '<g class="crx__pair crx__pair--full"><rect class="crx__swatch crx__swatch--kind" x="192" y="232" width="8" height="8"></rect><text class="crx__name" x="203" y="240">整块</text></g><g class="crx__pair crx__pair--diag"><polygon class="crx__swatch crx__swatch--kind" points="234,232 234,240 242,240"></polygon><text class="crx__name" x="245" y="240">对角块</text></g><g class="crx__pair crx__pair--skip"><rect class="crx__swatch crx__swatch--skip" x="287" y="233" width="6" height="6"></rect><text class="crx__name" x="297" y="240">不用算</text></g>' +
        '<g class="crx__pair crx__pair--now"><rect class="crx__swatch crx__swatch--kind crx__st--now" x="4" y="246" width="8" height="8"></rect><text class="crx__name" x="15" y="254">本轮在算</text></g><g class="crx__pair crx__pair--done"><rect class="crx__swatch crx__swatch--kind crx__st--done" x="70" y="246" width="8" height="8"></rect><text class="crx__name" x="81" y="254">之前的轮</text></g><g class="crx__pair crx__pair--todo"><rect class="crx__swatch crx__swatch--kind crx__st--todo" x="136" y="246" width="8" height="8"></rect><text class="crx__name" x="147" y="254">还没轮到</text></g><g class="crx__pair crx__pair--held"><rect class="crx__swatch crx__swatch--skip crx__st--now" x="203" y="247" width="6" height="6"></rect><text class="crx__name" x="213" y="254">拿到但不用算</text></g></g>',
    );
    // 图例按每个汉字 10 宽、每个数字和字母 6 宽、空格 3 宽算：「GPU 0」那一对到 42，离下一对的 50 还有 8；「GPU 3」到 180，「整块」从 192 起；最右的「不用算」到 327，第二行的「拿到但不用算」到 273，都在画板里
    expect([15 + 3 * 6 + 3 + 6, 153 + 3 * 6 + 3 + 6, 297 + 3 * 10, 213 + 6 * 10]).toEqual([42, 180, 327, 273]);
    expect(297 + 3 * 10).toBeLessThanOrEqual(CRX.W - 4);
  });

  it('the readout rows at every step carry their keys and numbers; the aria-label and data-step follow the step', () => {
    const nb = '\u00a0';
    const rows = (s: number) => {
      const r = crReadouts(s);
      const b = (k: string) => `<b data-v="${k}">${r[k]}</b>`;
      const work = `<p class="crx__row-read">对角块按半块算，每卡${s === 0 ? '一共' : '累计'}：按顺序切 ${b('work-c')}，头尾配对 ${b('work-h')}；每轮等最忙的卡，${s === 0 ? `4${nb}轮要 ` : '到这一轮共 '}${b('time-c')}${nb}块和 ${b('time-h')}${nb}块的时间</p>`;
      if (s === 0)
        return [
          `<p class="crx__row-read" data-hl="ring">每卡先只有自己那两块的 K、V；之后每轮发给下一张卡（GPU 3 发给 GPU 0），4${nb}轮传 3${nb}次</p>`,
          `<p class="crx__row-read" data-hl="full">整块（k &lt; q）一共：按顺序切 ${b('full-c-sum')}，头尾配对 ${b('full-h-sum')}</p>`,
          `<p class="crx__row-read" data-hl="diag">对角块（k = q，只算下三角）一共：按顺序切 ${b('diag-c-sum')}，头尾配对 ${b('diag-h-sum')}</p>`,
          `<p class="crx__row-read" data-hl="skip">拿到但不用算的块（k &gt; q）一共：按顺序切 ${b('skip-c-sum')}，头尾配对 ${b('skip-h-sum')}</p>`,
          work,
        ].join('');
      return [
        `<p class="crx__row-read" data-hl="ring">第 ${s} 轮，GPU 0 到 GPU 3 手里的 K、V 来自 GPU ${b('src')}</p>`,
        `<p class="crx__row-read" data-hl="full">整块（k &lt; q）本轮：按顺序切 ${b('full-c')}，头尾配对 ${b('full-h')}；累计 ${b('full-c-sum')}、${b('full-h-sum')}</p>`,
        `<p class="crx__row-read" data-hl="diag">对角块（k = q，只算下三角）本轮：按顺序切 ${b('diag-c')}，头尾配对 ${b('diag-h')}；累计 ${b('diag-c-sum')}、${b('diag-h-sum')}</p>`,
        `<p class="crx__row-read" data-hl="skip">拿到但不用算的块（k &gt; q）本轮：按顺序切 ${b('skip-c')}，头尾配对 ${b('skip-h')}</p>`,
        work,
      ].join('');
    };
    for (const s of range(CR_STEP_COUNT)) {
      const html = render(s);
      const r = crReadouts(s);
      expect(html, `step ${s}`).toContain(`<div class="crx__read">${rows(s)}</div>`);
      expect(html).toContain(`<div class="crx" data-step="${s}">`);
      expect(html).toContain(`aria-label="Ring Attention 第 ${s + 1} 步，${RING_STEPS[s].title}；每卡累计的计算量，按顺序切 ${r['work-c']}，头尾配对 ${r['work-h']}"`);
      // 每一个读数都在：第 0 步 10 个，之后 15 个
      expect(Object.keys(r).map((k) => v(html, k))).toEqual(Object.values(r));
      expect(count(html, /data-v=/g)).toBe(s === 0 ? 10 : 15);
    }
    expect(render(2)).toContain('aria-label="Ring Attention 第 3 步，③ 第 2 轮：按顺序切时 GPU 0 空等；每卡累计的计算量，按顺序切 2 / 6 / 6 / 6，头尾配对 4 / 4 / 4 / 4"');
    expect(['src', 'full-c', 'skip-c', 'full-h', 'time-c', 'time-h'].map((k) => v(render(2), k))).toEqual(['3 / 0 / 1 / 2', '0 / 4 / 4 / 4', '4 / 0 / 0 / 0', '2 / 2 / 2 / 2', '6', '4']);
    expect(render(0)).toContain(
      '<p class="crx__note">示意：4 张卡、序列切成 8 块，每格是一块 query 对一块 key 的分数，行号旁的色块是这一行的 query 在哪张卡上，格子和条的颜色同它。块数都是数出来的；对角块记半块、每轮的时间按最忙的卡算是本页的规则（块里有 c 个 token 时对角块要算 c(c + 1)/2 个分数，c 大时约一半）。</p>',
    );
  });

  it('the five steps’ titles and captions, with the numbers the lib computes', () => {
    expect(RING_STEPS.map((s) => s.title)).toEqual([
      '① 两种切法：每卡两块 query',
      '② 第 1 轮：先算自己的 K、V',
      '③ 第 2 轮：按顺序切时 GPU 0 空等',
      '④ 第 3 轮：空等的卡多了一张',
      '⑤ 第 4 轮：传了 3 次，算完',
    ]);
    expect(RING_STEPS.map((s) => s.caption)).toEqual([
      '序列切成 8 块，4 张卡各拿两块的 Q、K、V。左边按顺序切，GPU r 拿第 2r、2r + 1 块；右边头尾配对，GPU r 拿第 r、7 − r 块（Llama 3 的上下文并行这样切，2407.21783 v3 §3.3.2）。第 q 块 query 只看 k ≤ q 的 key：k < q 是整块，k = q 的对角块按 mask 只算下三角，k > q 不用算。按顺序切时 GPU 3 一共 13 个整块，GPU 0 只有 1 个；头尾配对每卡都是 7 个。',
      '每卡先用自己那两块的 K、V，算 1 个整块和 2 个对角块，剩下一块在上三角，不用算。算的同时把这两块 K、V 发给下一张卡（GPU 3 发给 GPU 0），收上一张卡的。只要算一块的时间不短于传一块 K、V 的时间，传输就藏在计算后面（2310.01889 v4 §3）。',
      'GPU r 手里是 GPU r − 1 的 K、V。按顺序切时，这些 key 都在 GPU 1、GPU 2、GPU 3 的 query 前面，各是 4 个整块；GPU 0 拿到的是 GPU 3 的第 6、7 块，全在上三角，这一轮没有要算的。头尾配对时每卡 2 个整块、2 个不用算。',
      '按顺序切时 GPU 0、GPU 1 拿到的 key 都在自己的 query 后面，空等；GPU 2、GPU 3 各算 4 个整块。每一轮要等最慢的卡算完（2311.09431 v1 §1），所以按顺序切每轮都是 4 个整块的时间，头尾配对每卡仍是 2 个。',
      '最后一轮收到的 K、V 不再往下传，4 轮一共传 3 次。按顺序切一共 1、5、9、13 个整块，每轮等最忙的卡，共 14 块的时间；头尾配对每卡 7 个整块，共 8 块的时间，按顺序切是它的 1.75 倍（对角块按半块算）。每卡把各轮的结果按每行的 lse 合并，和不切的因果 attention 一样（只差浮点舍入）。',
    ]);
    // 说明里的数和 lib 算的一样：第 1 轮每卡 1 个整块、2 个对角块；第 2、3 轮按顺序切空等的卡和 4 个整块，头尾配对每卡 2 个
    expect(crRound('contig', 0, 0)).toEqual(cnt(1, 2, 1));
    expect([crRound('contig', 0, 1), crRound('contig', 1, 1), crRound('headtail', 0, 1)]).toEqual([cnt(0, 0, 4), cnt(4, 0, 0), cnt(2, 0, 2)]);
    expect([0, 1, 2, 3].map((r) => crRound('contig', r, 2).full)).toEqual([0, 0, 4, 4]);
    expect(crChunks('contig', crSrc(0, 1))).toEqual([6, 7]);
  });

  it('the stepper starts at step 1 with its label, count, title and the figure', () => {
    const html = renderToStaticMarkup(<RingAttnStepper />);
    expect(html).toContain('<figure class="viz-stepper" aria-label="因果 Ring Attention：4 张卡、序列切成 8 块，按顺序切和头尾配对并排，一轮一轮看每卡算哪些块">');
    expect(html).toContain('<div class="viz-stepper__stage" data-step="0"><div class="crx" data-step="0">');
    expect(html).toContain('<span class="viz-stepper__count mono">1 / 5</span><strong class="viz-stepper__title">① 两种切法：每卡两块 query</strong>');
    expect(html).toContain(`<span class="viz-stepper__text">${RING_STEPS[0].caption!.replace('<', '&lt;').replace('>', '&gt;')}</span>`);
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/cp-ring.test.tsx`
Expected：失败，报找不到 `../../src/components/viz/RingAttnStepper`（文件还不存在）。

- [ ] **Step 3: 块的种类、ring、读数和几何**

新建 `src/lib/cp-ring.ts`：

```ts
/**
 * context-parallel 的图（示意）：4 张卡、序列切成 8 块的因果 Ring Attention。
 * 8 × 8 的块网格：行是 query 块 q，列是 key 块 k（都从 0 数）。因果 attention 里第 q 块只看 k ≤ q：
 *   full 是 k < q 的整块，整块都算；diag 是 k = q 的对角块，块里按 mask 只算下三角（c 个 token 时 c(c + 1)/2 个分数，c 大时约一半）；skip 是 k > q 的块，不用算。
 * 两种切法：contig 按顺序切（GPU r 拿第 2r、2r + 1 块），headtail 头尾配对（GPU r 拿第 r、2N − 1 − r 块，2407.21783 v3 §3.3.2 的切法）。
 * ring：第 j 轮（从 0 数）GPU r 手里是 GPU (r − j) mod N 的那两块 K、V，每轮算完发给 GPU r + 1、收 GPU r − 1 的；N 轮传 N − 1 次。
 * 每卡每轮算的是自己两块 query 对手里两块 key 的四个块。块数都是精确数出来的；计算量里对角块记 1/2、每轮的时间按最忙的卡算，是本页的规则。
 */
export const CR_N = 4;
export type CrLayout = 'contig' | 'headtail';
/** 左边按顺序切，右边头尾配对 */
export const CR_LAYOUTS: readonly CrLayout[] = ['contig', 'headtail'];
export type CrKind = 'full' | 'diag' | 'skip';
export const CR_KINDS: readonly CrKind[] = ['full', 'diag', 'skip'];
/** 第 0 步是两种切法一共要算的，第 1 到 N 步是 ring 的第 0 到 N − 1 轮 */
export const CR_STEP_COUNT = CR_N + 1;

function checkN(n: number) {
  if (!(Number.isInteger(n) && n > 0)) throw new Error(`the GPU count must be a positive integer, got ${n}`);
}
function checkLayout(layout: string) {
  if (layout !== 'contig' && layout !== 'headtail') throw new Error(`the layout is contig or headtail, got ${layout}`);
}
function checkIndex(what: string, x: number, hi: number) {
  if (!(Number.isInteger(x) && x >= 0 && x <= hi)) throw new Error(`${what} is an integer in [0, ${hi}], got ${x}`);
}

/** GPU r 的两块 query（也是它开始时手里的两块 K、V），从小到大 */
export function crChunks(layout: CrLayout, r: number, n: number = CR_N): [number, number] {
  checkN(n);
  checkLayout(layout);
  checkIndex('the GPU index', r, n - 1);
  return layout === 'contig' ? [2 * r, 2 * r + 1] : [r, 2 * n - 1 - r];
}

/** 第 c 块在哪张卡上 */
export function crOwner(layout: CrLayout, c: number, n: number = CR_N): number {
  checkN(n);
  checkLayout(layout);
  checkIndex('the chunk index', c, 2 * n - 1);
  if (layout === 'contig') return Math.floor(c / 2);
  return c < n ? c : 2 * n - 1 - c;
}

/** 第 q 块 query 对第 k 块 key */
export function crKind(q: number, k: number, n: number = CR_N): CrKind {
  checkN(n);
  checkIndex('the query chunk', q, 2 * n - 1);
  checkIndex('the key chunk', k, 2 * n - 1);
  return k < q ? 'full' : k === q ? 'diag' : 'skip';
}

/** 第 j 轮 GPU r 手里的 K、V 是哪张卡的：每轮发给下一张卡（r + 1），所以是 (r − j) mod n */
export function crSrc(r: number, j: number, n: number = CR_N): number {
  checkN(n);
  checkIndex('the GPU index', r, n - 1);
  checkIndex('the round', j, n - 1);
  return (r - j + n) % n;
}

export type CrCount = Record<CrKind, number>;

/** 第 j 轮 GPU r 的四个块：自己的两块 query 对手里的两块 key */
export function crRound(layout: CrLayout, r: number, j: number, n: number = CR_N): CrCount {
  const ks = crChunks(layout, crSrc(r, j, n), n);
  const out: CrCount = { full: 0, diag: 0, skip: 0 };
  for (const q of crChunks(layout, r, n)) for (const k of ks) out[crKind(q, k, n)] += 1;
  return out;
}

/** 第 0 到 j 轮累计 */
export function crCum(layout: CrLayout, r: number, j: number, n: number = CR_N): CrCount {
  checkN(n);
  checkIndex('the round', j, n - 1);
  const out: CrCount = { full: 0, diag: 0, skip: 0 };
  for (let i = 0; i <= j; i++) {
    const c = crRound(layout, r, i, n);
    for (const k of CR_KINDS) out[k] += c[k];
  }
  return out;
}

/** 计算量：整块记 1，对角块记 1/2（本页的规则） */
export function crWork(c: CrCount): number {
  return c.full + c.diag / 2;
}

/** 每轮等最忙的卡，第 0 到 j 轮每轮取各卡计算量的最大值，加起来；2311.09431 v1 §1 说每一轮的时间由最慢的卡决定 */
export function crTime(layout: CrLayout, j: number, n: number = CR_N): number {
  checkN(n);
  checkIndex('the round', j, n - 1);
  let t = 0;
  for (let i = 0; i <= j; i++) t += Math.max(...Array.from({ length: n }, (_, r) => crWork(crRound(layout, r, i, n))));
  return t;
}

export type CrState = 'all' | 'now' | 'done' | 'todo';
function checkStep(step: number) {
  if (!(Number.isInteger(step) && step >= 0 && step < CR_STEP_COUNT)) throw new Error(`the step is an integer in [0, ${CR_STEP_COUNT - 1}], got ${step}`);
}

/** 第 step 步网格里 (q, k) 那一格：第 0 步全画出来（all）；之后是本轮的（now）、之前轮的（done）、之后轮的（todo）。GPU g 在第 (g − o) mod N 轮拿到 GPU o 的 K、V */
export function crState(layout: CrLayout, q: number, k: number, step: number): CrState {
  checkStep(step);
  const g = crOwner(layout, q);
  const o = crOwner(layout, k);
  if (step === 0) return 'all';
  const held = (g - o + CR_N) % CR_N;
  const j = step - 1;
  return held === j ? 'now' : held < j ? 'done' : 'todo';
}

/** 每卡一个数，GPU 0 到 GPU N − 1 用「 / 」连起来；只收非负的安全整数 */
export function crList(xs: readonly number[]): string {
  if (!(xs.length > 0 && xs.every((x) => Number.isSafeInteger(x) && x >= 0))) throw new Error(`the counts are non-negative safe integers, got ${xs.join(', ')}`);
  return xs.join(' / ');
}

/** 读数：第 0 步是一共要算的（全是累计的键），之后是本轮的和到这一轮累计的；c 是按顺序切，h 是头尾配对 */
export type CrReadouts = Record<string, string>;
const GPUS = Array.from({ length: CR_N }, (_, r) => r);

export function crReadouts(step: number): CrReadouts {
  checkStep(step);
  const j = step === 0 ? CR_N - 1 : step - 1;
  const cum = (l: CrLayout) => GPUS.map((r) => crCum(l, r, j));
  const [cc, ch] = [cum('contig'), cum('headtail')];
  const out: CrReadouts = {
    'full-c-sum': crList(cc.map((c) => c.full)),
    'full-h-sum': crList(ch.map((c) => c.full)),
    'diag-c-sum': crList(cc.map((c) => c.diag)),
    'diag-h-sum': crList(ch.map((c) => c.diag)),
    'work-c': crList(cc.map(crWork)),
    'work-h': crList(ch.map(crWork)),
    'time-c': String(crTime('contig', j)),
    'time-h': String(crTime('headtail', j)),
  };
  if (step === 0) {
    out['skip-c-sum'] = crList(cc.map((c) => c.skip));
    out['skip-h-sum'] = crList(ch.map((c) => c.skip));
    return out;
  }
  const now = (l: CrLayout) => GPUS.map((r) => crRound(l, r, j));
  const [nc, nh] = [now('contig'), now('headtail')];
  return {
    src: crList(GPUS.map((r) => crSrc(r, j))),
    'full-c': crList(nc.map((c) => c.full)),
    'full-h': crList(nh.map((c) => c.full)),
    'diag-c': crList(nc.map((c) => c.diag)),
    'diag-h': crList(nh.map((c) => c.diag)),
    'skip-c': crList(nc.map((c) => c.skip)),
    'skip-h': crList(nh.map((c) => c.skip)),
    ...out,
  };
}

export const CRX = {
  W: 400,
  H: 262,
  TITLE_Y: 12,
  /** 两张网格的左上角 x：按顺序切在左，头尾配对在右 */
  GX: [40, 232],
  COL_Y: 26,
  GY: 30,
  /** 一格 C 宽；整块和对角块往里缩 INSET，格和格之间空 1 */
  C: 16,
  INSET: 0.5,
  /** 行号左边是这一行的 query 在哪张卡上的色块 */
  CHIP: 6,
  BAR_TITLE_Y: 172,
  BAR_Y: 178,
  BAR_H: 9,
  BAR_STEP: 12,
  /** 条里一个整块 U 宽，对角块 U/2 */
  U: 8,
  LEGEND_Y: 240,
  LEGEND_Y2: 254,
} as const;

const fix = (x: number) => Number(x.toFixed(2));
const gx = (layout: CrLayout) => {
  checkLayout(layout);
  return CRX.GX[CR_LAYOUTS.indexOf(layout)];
};

export interface CrxBox {
  x: number;
  y: number;
  w: number;
  h: number;
}

/** (q, k) 那一格往里缩 INSET 的方框：整块画它，不用算的块画它往里再缩 INSET 的 1 宽描边（外沿正好是它），接指针的矩形也是它 */
export function crxCell(layout: CrLayout, q: number, k: number): CrxBox {
  checkIndex('the query chunk', q, 2 * CR_N - 1);
  checkIndex('the key chunk', k, 2 * CR_N - 1);
  return { x: fix(gx(layout) + k * CRX.C + CRX.INSET), y: fix(CRX.GY + q * CRX.C + CRX.INSET), w: CRX.C - 2 * CRX.INSET, h: CRX.C - 2 * CRX.INSET };
}

/** 对角块的下三角（左上、左下、右下）：块里第 i 个 query 只看前 i 个 key */
export function crxTri(layout: CrLayout, q: number): string {
  const b = crxCell(layout, q, q);
  return `${b.x},${b.y} ${b.x},${fix(b.y + b.h)} ${fix(b.x + b.w)},${fix(b.y + b.h)}`;
}

export interface CrxBar {
  y: number;
  full: CrxBox;
  diag: CrxBox;
  /** 条的右端 */
  end: number;
}

/** GPU r 那根条：整块一段（每块 U 宽）接对角块一段（每块 U/2 宽），从网格的左边起 */
export function crxBar(layout: CrLayout, r: number, c: CrCount): CrxBar {
  checkIndex('the GPU index', r, CR_N - 1);
  if (!CR_KINDS.every((k) => Number.isSafeInteger(c[k]) && c[k] >= 0)) throw new Error(`the counts are non-negative safe integers, got ${c.full}, ${c.diag}, ${c.skip}`);
  const x0 = gx(layout);
  const y = CRX.BAR_Y + r * CRX.BAR_STEP;
  const fw = c.full * CRX.U;
  const dw = (c.diag * CRX.U) / 2;
  return { y, full: { x: x0, y, w: fw, h: CRX.BAR_H }, diag: { x: x0 + fw, y, w: dw, h: CRX.BAR_H }, end: x0 + fw + dw };
}
```

图是示意：4 张卡、序列切成 8 块，网格的行是 query 块 $q$、列是 key 块 $k$（都从 0 数）。$k < q$ 的整块整块都算，$k = q$ 的对角块按因果 mask 只算下三角（块里有 $c$ 个 token 时是 $c(c + 1)/2$ 个分数，$c$ 大时约一半），$k > q$ 的块不用算。按顺序切时 GPU $r$ 拿第 $2r$、$2r + 1$ 块，头尾配对时拿第 $r$、$7 - r$ 块（2407.21783 v3 §3.3.2 的切法）；单元测试核对头尾配对和 `torch` 2.12.0、2.15.0 的私有类 `_HeadTailLoadBalancer(16, 4)` 给的排列一样，那个排列写成常数，不 import torch。ring 的第 $j$ 轮 GPU $r$ 手里是 GPU $(r - j) \bmod 4$ 的 K、V，4 轮传 3 次。块数都是精确数出来的；对角块记半块、每轮的时间按最忙的卡算是本页的规则（2311.09431 v1 §1 说每一轮的时间由最慢的卡决定）。单元测试在 $N = 1$ 到 8 上核对对角线上和以下的每个块恰好算一次、两种切法每卡每轮的块数和时间的闭式（按顺序切 $4N - 2$、头尾配对 $2N$），在每一步上逐格钉住状态、逐个钉住读数。按顺序切一共 1、5、9、13 个整块、14 块的时间，头尾配对每卡 7 个整块、8 块的时间，是它的 1.75 倍（$2 - 1/N$）。Task 4 的 pytest 用 Python 孪生把读数和本文件、单元测试里的 `TABLE`、`STATES` 逐个对上。

- [ ] **Step 4: 组件**

新建 `src/components/viz/RingAttnStepper.tsx`：

```tsx
import type { ReactElement } from 'react';
import { CR_KINDS, CR_LAYOUTS, CR_N, CR_STEP_COUNT, CRX, crChunks, crCum, crKind, crOwner, crReadouts, crState, crTime, crWork, crxBar, crxCell, crxTri, type CrCount, type CrKind, type CrLayout } from '../../lib/cp-ring';
import { Board } from './primitives/Board';
import { Stepper, type StepDef } from './Stepper';

const CHUNKS = 2 * CR_N;
const GPUS = Array.from({ length: CR_N }, (_, r) => r);
const IDX = Array.from({ length: CHUNKS }, (_, i) => i);
const CONTIG_TOTAL = GPUS.map((r) => crCum('contig', r, CR_N - 1).full);
const HEADTAIL_TOTAL = crCum('headtail', 0, CR_N - 1).full;
const [TIME_C, TIME_H] = [crTime('contig', CR_N - 1), crTime('headtail', CR_N - 1)];

/** 5 步的标题和说明：第 1 步是两种切法一共要算的，之后是 ring 的 4 轮 */
export const RING_STEPS: StepDef[] = [
  {
    title: '① 两种切法：每卡两块 query',
    caption: `序列切成 ${CHUNKS} 块，${CR_N} 张卡各拿两块的 Q、K、V。左边按顺序切，GPU r 拿第 2r、2r + 1 块；右边头尾配对，GPU r 拿第 r、${CHUNKS - 1} − r 块（Llama 3 的上下文并行这样切，2407.21783 v3 §3.3.2）。第 q 块 query 只看 k ≤ q 的 key：k < q 是整块，k = q 的对角块按 mask 只算下三角，k > q 不用算。按顺序切时 GPU ${CR_N - 1} 一共 ${CONTIG_TOTAL[CR_N - 1]} 个整块，GPU 0 只有 ${CONTIG_TOTAL[0]} 个；头尾配对每卡都是 ${HEADTAIL_TOTAL} 个。`,
  },
  {
    title: '② 第 1 轮：先算自己的 K、V',
    caption: `每卡先用自己那两块的 K、V，算 1 个整块和 2 个对角块，剩下一块在上三角，不用算。算的同时把这两块 K、V 发给下一张卡（GPU ${CR_N - 1} 发给 GPU 0），收上一张卡的。只要算一块的时间不短于传一块 K、V 的时间，传输就藏在计算后面（2310.01889 v4 §3）。`,
  },
  {
    title: '③ 第 2 轮：按顺序切时 GPU 0 空等',
    caption: `GPU r 手里是 GPU r − 1 的 K、V。按顺序切时，这些 key 都在 GPU 1、GPU 2、GPU 3 的 query 前面，各是 4 个整块；GPU 0 拿到的是 GPU 3 的第 ${crChunks('contig', CR_N - 1).join('、')} 块，全在上三角，这一轮没有要算的。头尾配对时每卡 2 个整块、2 个不用算。`,
  },
  {
    title: '④ 第 3 轮：空等的卡多了一张',
    caption: '按顺序切时 GPU 0、GPU 1 拿到的 key 都在自己的 query 后面，空等；GPU 2、GPU 3 各算 4 个整块。每一轮要等最慢的卡算完（2311.09431 v1 §1），所以按顺序切每轮都是 4 个整块的时间，头尾配对每卡仍是 2 个。',
  },
  {
    title: `⑤ 第 ${CR_N} 轮：传了 ${CR_N - 1} 次，算完`,
    caption: `最后一轮收到的 K、V 不再往下传，${CR_N} 轮一共传 ${CR_N - 1} 次。按顺序切一共 ${CONTIG_TOTAL.join('、')} 个整块，每轮等最忙的卡，共 ${TIME_C} 块的时间；头尾配对每卡 ${HEADTAIL_TOTAL} 个整块，共 ${TIME_H} 块的时间，按顺序切是它的 ${TIME_C / TIME_H} 倍（对角块按半块算）。每卡把各轮的结果按每行的 lse 合并，和不切的因果 attention 一样（只差浮点舍入）。`,
  },
];

if (RING_STEPS.length !== CR_STEP_COUNT) throw new Error('RING_STEPS must match CR_STEP_COUNT');

const TITLES: Record<CrLayout, string> = { contig: '按顺序切', headtail: '头尾配对' };
const TAG: Record<CrLayout, string> = { contig: 'c', headtail: 'h' };
const KIND_KEY: readonly (readonly [string, string, number])[] = [
  ['full', '整块', 192],
  ['diag', '对角块', 234],
  ['skip', '不用算', 286],
];
const STATE_KEY: readonly (readonly [string, string, number])[] = [
  ['now', '本轮在算', 4],
  ['done', '之前的轮', 70],
  ['todo', '还没轮到', 136],
  ['held', '拿到但不用算', 202],
];

interface Shape {
  vis: ReactElement;
  hit: ReactElement;
}

/** 一种块在两张网格里的格子和两组条里的那一段：看得见的形状不接指针，每个上面叠一个一样大的透明形状接指针 */
function shapesOf(kind: CrKind, step: number): Shape[] {
  const out: Shape[] = [];
  const bars = (l: CrLayout) => GPUS.map((r) => crxBar(l, r, crCum(l, r, step === 0 ? CR_N - 1 : step - 1)));
  for (const l of CR_LAYOUTS)
    for (const q of IDX)
      for (const k of IDX) {
        if (crKind(q, k) !== kind) continue;
        const st = crState(l, q, k, step);
        const g = crOwner(l, q);
        const id = `${TAG[l]}${q}-${k}`;
        const data = { 'data-l': TAG[l], 'data-q': q, 'data-k': k };
        if (kind === 'diag') {
          const pts = crxTri(l, q);
          out.push({ vis: <polygon key={`v${id}`} className={`crx__cell crx__cell--diag crx__g${g} crx__st--${st}`} points={pts} {...data} />, hit: <polygon key={`h${id}`} className="crx__hit" points={pts} /> });
        } else {
          const b = crxCell(l, q, k);
          // 不用算的块只画 1 宽的描边，描边的中线再往里缩 INSET，外沿正好是方框
          const vis =
            kind === 'full' ? (
              <rect key={`v${id}`} className={`crx__cell crx__cell--full crx__g${g} crx__st--${st}`} x={b.x} y={b.y} width={b.w} height={b.h} {...data} />
            ) : (
              <rect key={`v${id}`} className={`crx__cell crx__cell--skip crx__st--${st}`} x={b.x + CRX.INSET} y={b.y + CRX.INSET} width={b.w - 2 * CRX.INSET} height={b.h - 2 * CRX.INSET} {...data} />
            );
          out.push({ vis, hit: <rect key={`h${id}`} className="crx__hit" x={b.x} y={b.y} width={b.w} height={b.h} /> });
        }
      }
  if (kind === 'skip') return out;
  for (const l of CR_LAYOUTS)
    bars(l).forEach((bar, r) => {
      const seg = kind === 'full' ? bar.full : bar.diag;
      const id = `${TAG[l]}bar${r}`;
      out.push({
        vis: <rect key={`v${id}`} className={`crx__bar crx__bar--${kind} crx__g${r}`} x={seg.x} y={seg.y} width={seg.w} height={seg.h} data-l={TAG[l]} data-r={r} />,
        hit: <rect key={`h${id}`} className="crx__hit" x={seg.x} y={seg.y} width={seg.w} height={seg.h} />,
      });
    });
  return out;
}

/**
 * 第 step 步：左右两张 8 × 8 的块网格（行 query 块 q，列 key 块 k），格子的颜色是这一行的 query 所在的卡；下面每卡一根条，是到这一步累计的计算量。
 * 联动 key：full、diag、skip，各是两张网格里那一种块（和条里的那一段）、它们接指针的透明形状、一行读数；ring 是「手里的 K、V 来自哪张卡」那一行读数。
 * 看得见的格子和条不接指针，每个上面叠一个和它一样大的透明形状接指针（对角块是三角形）；图例没有 key，点亮别的项时变淡。
 */
export function RingAttnFigure({ step }: { step: number }) {
  if (!(Number.isInteger(step) && step >= 0 && step < CR_STEP_COUNT)) throw new Error(`step ${step} out of range`);
  const rd = crReadouts(step);
  const j = step === 0 ? CR_N - 1 : step - 1;
  const work = (l: CrLayout) => GPUS.map((r) => crCum(l, r, j));
  const sets = CR_KINDS.map((kind) => [kind, shapesOf(kind, step)] as const);
  return (
    <div className="crx" data-step={step}>
      <Board width={CRX.W} height={CRX.H} label={`Ring Attention 第 ${step + 1} 步，${RING_STEPS[step].title}；每卡累计的计算量，按顺序切 ${rd['work-c']}，头尾配对 ${rd['work-h']}`}>
        {CR_LAYOUTS.map((l, li) => (
          <g key={l} className="crx__frame">
            <text className="crx__title" x={CRX.GX[li] + (CHUNKS * CRX.C) / 2} y={CRX.TITLE_Y} textAnchor="middle">
              {TITLES[l]}
            </text>
            {IDX.map((k) => (
              <text key={`k${k}`} className="crx__num" x={CRX.GX[li] + k * CRX.C + CRX.C / 2} y={CRX.COL_Y} textAnchor="middle">
                {String(k)}
              </text>
            ))}
            {IDX.map((q) => (
              <g key={`q${q}`}>
                <rect className={`crx__chip crx__g${crOwner(l, q)}`} x={CRX.GX[li] - 3 - CRX.CHIP} y={CRX.GY + q * CRX.C + (CRX.C - CRX.CHIP) / 2} width={CRX.CHIP} height={CRX.CHIP} />
                <text className="crx__num" x={CRX.GX[li] - 12} y={CRX.GY + q * CRX.C + CRX.C / 2} textAnchor="end" dominantBaseline="central">
                  {String(q)}
                </text>
              </g>
            ))}
            {GPUS.map((r) => {
              const bar = crxBar(l, r, work(l)[r]);
              return (
                <g key={`b${r}`}>
                  <text className="crx__gpu" x={CRX.GX[li] - 4} y={bar.y + CRX.BAR_H / 2} textAnchor="end" dominantBaseline="central">
                    {`GPU ${r}`}
                  </text>
                  <text className="crx__val" x={bar.end + 3} y={bar.y + CRX.BAR_H / 2} dominantBaseline="central">
                    {String(crWork(work(l)[r]))}
                  </text>
                </g>
              );
            })}
          </g>
        ))}
        <text className="crx__title" x={CRX.W / 2} y={CRX.BAR_TITLE_Y} textAnchor="middle">
          每卡的计算量（整块记 1，对角块记 1/2）
        </text>
        {sets.map(([kind, shapes]) => (
          <g key={kind} className={`crx__set crx__set--${kind}`} data-hl={kind}>
            {shapes.map((s) => s.vis)}
            {shapes.map((s) => s.hit)}
          </g>
        ))}
        <g className="crx__key">
          {GPUS.map((r) => (
            <g key={r} className={`crx__pair crx__pair--g${r}`}>
              <rect className={`crx__swatch crx__g${r}`} x={4 + 46 * r} y={CRX.LEGEND_Y - 8} width={8} height={8} />
              <text className="crx__name" x={15 + 46 * r} y={CRX.LEGEND_Y}>
                {`GPU ${r}`}
              </text>
            </g>
          ))}
          {KIND_KEY.map(([k, name, x]) => (
            <g key={k} className={`crx__pair crx__pair--${k}`}>
              {k === 'diag' ? (
                <polygon className="crx__swatch crx__swatch--kind" points={`${x},${CRX.LEGEND_Y - 8} ${x},${CRX.LEGEND_Y} ${x + 8},${CRX.LEGEND_Y}`} />
              ) : (
                <rect className={`crx__swatch crx__swatch--${k === 'skip' ? 'skip' : 'kind'}`} x={x + (k === 'skip' ? 1 : 0)} y={CRX.LEGEND_Y - 8 + (k === 'skip' ? 1 : 0)} width={k === 'skip' ? 6 : 8} height={k === 'skip' ? 6 : 8} />
              )}
              <text className="crx__name" x={x + 11} y={CRX.LEGEND_Y}>
                {name}
              </text>
            </g>
          ))}
          {STATE_KEY.map(([k, name, x]) => (
            <g key={k} className={`crx__pair crx__pair--${k}`}>
              {k === 'held' ? (
                <rect className="crx__swatch crx__swatch--skip crx__st--now" x={x + 1} y={CRX.LEGEND_Y2 - 7} width={6} height={6} />
              ) : (
                <rect className={`crx__swatch crx__swatch--kind crx__st--${k}`} x={x} y={CRX.LEGEND_Y2 - 8} width={8} height={8} />
              )}
              <text className="crx__name" x={x + 11} y={CRX.LEGEND_Y2}>
                {name}
              </text>
            </g>
          ))}
        </g>
      </Board>
      <div className="crx__read">
        {step === 0 ? (
          <>
            <p className="crx__row-read" data-hl="ring">
              {`每卡先只有自己那两块的 K、V；之后每轮发给下一张卡（GPU ${CR_N - 1} 发给 GPU 0），${CR_N}\u00a0轮传 ${CR_N - 1}\u00a0次`}
            </p>
            <p className="crx__row-read" data-hl="full">
              {'整块（k < q）一共：按顺序切 '}
              <b data-v="full-c-sum">{rd['full-c-sum']}</b>
              {'，头尾配对 '}
              <b data-v="full-h-sum">{rd['full-h-sum']}</b>
            </p>
            <p className="crx__row-read" data-hl="diag">
              {'对角块（k = q，只算下三角）一共：按顺序切 '}
              <b data-v="diag-c-sum">{rd['diag-c-sum']}</b>
              {'，头尾配对 '}
              <b data-v="diag-h-sum">{rd['diag-h-sum']}</b>
            </p>
            <p className="crx__row-read" data-hl="skip">
              {'拿到但不用算的块（k > q）一共：按顺序切 '}
              <b data-v="skip-c-sum">{rd['skip-c-sum']}</b>
              {'，头尾配对 '}
              <b data-v="skip-h-sum">{rd['skip-h-sum']}</b>
            </p>
          </>
        ) : (
          <>
            <p className="crx__row-read" data-hl="ring">
              {`第 ${step} 轮，GPU 0 到 GPU ${CR_N - 1} 手里的 K、V 来自 GPU `}
              <b data-v="src">{rd.src}</b>
            </p>
            <p className="crx__row-read" data-hl="full">
              {'整块（k < q）本轮：按顺序切 '}
              <b data-v="full-c">{rd['full-c']}</b>
              {'，头尾配对 '}
              <b data-v="full-h">{rd['full-h']}</b>
              {'；累计 '}
              <b data-v="full-c-sum">{rd['full-c-sum']}</b>
              {'、'}
              <b data-v="full-h-sum">{rd['full-h-sum']}</b>
            </p>
            <p className="crx__row-read" data-hl="diag">
              {'对角块（k = q，只算下三角）本轮：按顺序切 '}
              <b data-v="diag-c">{rd['diag-c']}</b>
              {'，头尾配对 '}
              <b data-v="diag-h">{rd['diag-h']}</b>
              {'；累计 '}
              <b data-v="diag-c-sum">{rd['diag-c-sum']}</b>
              {'、'}
              <b data-v="diag-h-sum">{rd['diag-h-sum']}</b>
            </p>
            <p className="crx__row-read" data-hl="skip">
              {'拿到但不用算的块（k > q）本轮：按顺序切 '}
              <b data-v="skip-c">{rd['skip-c']}</b>
              {'，头尾配对 '}
              <b data-v="skip-h">{rd['skip-h']}</b>
            </p>
          </>
        )}
        <p className="crx__row-read">
          {`对角块按半块算，每卡${step === 0 ? '一共' : '累计'}：按顺序切 `}
          <b data-v="work-c">{rd['work-c']}</b>
          {'，头尾配对 '}
          <b data-v="work-h">{rd['work-h']}</b>
          {step === 0 ? `；每轮等最忙的卡，${CR_N}\u00a0轮要 ` : '；每轮等最忙的卡，到这一轮共 '}
          <b data-v="time-c">{rd['time-c']}</b>
          {'\u00a0块和 '}
          <b data-v="time-h">{rd['time-h']}</b>
          {'\u00a0块的时间'}
        </p>
      </div>
      <p className="crx__note">
        {`示意：${CR_N} 张卡、序列切成 ${CHUNKS} 块，每格是一块 query 对一块 key 的分数，行号旁的色块是这一行的 query 在哪张卡上，格子和条的颜色同它。块数都是数出来的；对角块记半块、每轮的时间按最忙的卡算是本页的规则（块里有 c 个 token 时对角块要算 c(c + 1)/2 个分数，c 大时约一半）。`}
      </p>
    </div>
  );
}

/** context-parallel 页「图示」的分步动画：因果 Ring Attention 在 4 张卡上一轮一轮算哪些块，按顺序切和头尾配对并排 */
export default function RingAttnStepper() {
  return (
    <Stepper label={`因果 Ring Attention：${CR_N} 张卡、序列切成 ${CHUNKS} 块，按顺序切和头尾配对并排，一轮一轮看每卡算哪些块`} steps={RING_STEPS}>
      {(step) => <RingAttnFigure step={step} />}
    </Stepper>
  );
}
```

两张网格左右并排，下面每卡一根条，是到这一步累计的计算量；格子和条的颜色是这一行的 query 所在的卡，本轮在算的不透明，之前的轮 0.4，还没轮到的 0.12，这一轮拿到却不用算的块是虚线框。看得见的形状不接指针，每个上面叠一个和它一样大的透明形状接指针（对角块是三角形，不用算的块是它外沿的方框），所以指针下的颜色总是点亮它自己的 key；格子 15 宽，条里最窄的一段 8 宽（对角块那一段总是 2 块、每块 4 宽，整块那一段最少 1 块、8 宽），都不用另加接指针的位置（画板 400 × 262；量过，1280 宽时画板 704 px、格子 26.4 px、最窄的接指针形状 14.1 px，390 宽时画板 294 px、格子 11 px、最窄的 5.9 px）。图例分两行，没有 key：卡的颜色和三种状态在点亮任何一项时变淡，三种块各自在点亮别的种类时变淡。

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/cp-ring.test.tsx`
Expected：`Tests  16 passed (16)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾（Task 1 的 `psx__` 一节后面）追加（前面空一行）：

```css
/* ---------- RingAttnStepper（context-parallel 的 Stepper；数据和几何在 src/lib/cp-ring.ts） ---------- */
/* 两张 8 × 8 的块网格并排，左边按顺序切、右边头尾配对；格子和条的颜色是这一行的 query 所在的卡：GPU 0 主色、GPU 1 绿、GPU 2 紫、GPU 3 正文色（都不用 --warn，点亮时的 --link-hl 和每一种颜色都不一样） */
/* 整块是方块、对角块是下三角、不用算的块只画 1 宽的灰描边（这一轮拿到了却不用算的是正文色的虚线）；本轮在算的不透明，之前的轮 0.4，还没轮到的 0.12 */
/* 看得见的格子和条不接指针；接指针的是叠在上面、和它一样大的透明形状，描边宽也是 0（pointer-events: all 时描边那一圈也接指针）；点亮时格子和条描 1.5px 的 --link-hl */
/* 图例没有 key：每一对讲它那一项，点亮别的项时变淡；卡的颜色和轮次的四对点亮哪一项都变淡 */
.viz-svg .crx__title, .viz-svg .crx__name { font-family: var(--font-sans); font-size: 10px; fill: var(--text); }
.viz-svg .crx__num, .viz-svg .crx__gpu, .viz-svg .crx__val { font-family: var(--font-sans); font-size: 9px; fill: var(--text-2); }
.viz-svg .crx__title, .viz-svg .crx__name, .viz-svg .crx__num, .viz-svg .crx__gpu, .viz-svg .crx__val, .viz-svg .crx__chip, .viz-svg .crx__cell, .viz-svg .crx__bar, .viz-svg .crx__swatch { pointer-events: none; }
.crx__g0 { fill: var(--accent); }
.crx__g1 { fill: var(--ok); }
.crx__g2 { fill: var(--viz-latent); }
.crx__g3 { fill: var(--text); }
.crx__st--done { fill-opacity: 0.4; }
.crx__st--todo { fill-opacity: 0.12; }
.crx__bar--diag { fill-opacity: 0.45; }
.crx__swatch--kind { fill: var(--text-2); }
.crx__cell--skip, .crx__swatch--skip { fill: none; stroke: var(--viz-muted); stroke-opacity: 0.6; stroke-width: 1; }
.crx__cell--skip.crx__st--now, .crx__swatch--skip.crx__st--now { stroke: var(--text); stroke-opacity: 1; stroke-dasharray: 2 2; }
.viz-svg .crx__hit, .viz-svg [data-hl-on] .crx__hit { fill: transparent; stroke: none; stroke-width: 0; pointer-events: all; }
.viz-svg [data-hl-on] .crx__cell, .viz-svg [data-hl-on] .crx__bar { stroke: var(--link-hl); stroke-opacity: 1; stroke-width: 1.5px; stroke-dasharray: none; }
.crx__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.crx__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.crx__read b { color: var(--accent); white-space: nowrap; }
.crx__row-read[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
html[data-hl-active] .viz-svg :is(.crx__pair--g0, .crx__pair--g1, .crx__pair--g2, .crx__pair--g3, .crx__pair--now, .crx__pair--done, .crx__pair--todo) { opacity: 0.25; }
html[data-hl-active]:not(:has(.crx__set--full[data-hl-on])) .viz-svg .crx__pair--full { opacity: 0.25; }
html[data-hl-active]:not(:has(.crx__set--diag[data-hl-on])) .viz-svg .crx__pair--diag { opacity: 0.25; }
html[data-hl-active]:not(:has(.crx__set--skip[data-hl-on])) .viz-svg :is(.crx__pair--skip, .crx__pair--held) { opacity: 0.25; }
.crx__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

颜色：GPU 0 `--accent`，GPU 1 `--ok`，GPU 2 `--viz-latent`，GPU 3 `--text`；不用算的块是 `--viz-muted` 的描边；都不用 `--warn`，所以点亮时的 `--link-hl` 和每一种平时的颜色都不一样。点亮的格子和条描 1.5px 的 `--link-hl`（虚线也换成实线），填色不变。全局的 `[data-hl-on]` 规则会给 `rect` 和 `polygon` 描边，接指针的形状的规则带上 `[data-hl-on]` 再写一遍，点亮时也是透明、不描边、`stroke-width: 0`（`pointer-events: all` 时描边的那一圈也接指针）。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/cp-ring.test.tsx`，看到失败后恢复（先 `cp <文件> .superpowers/sdd/15b-logs/bak/<文件名>.bak`，看完 `cp` 回来，再 `cmp` 确认一样）。第 1 到 46 条改 `src/lib/cp-ring.ts`，第 47 到 81 条改 `src/components/viz/RingAttnStepper.tsx`；`Test Files  1 failed` 是改完以后模块加载就抛错、一个测试也没跑：

`src/lib/cp-ring.ts`：

1. `[2 * r, 2 * r + 1] : [r, 2 * n - 1 - r]` 改成 `[2 * r, 2 * r + 1] : [r, 2 * n - 2 - r]`（头尾配对给 GPU r 的第二块少 1）：`7 failed`
2. `[2 * r, 2 * r + 1] : [r, 2 * n - 1 - r]` 改成 `[2 * r, 2 * r + 1] : [r, 2 * n - r]`（头尾配对给 GPU r 的第二块多 1）：`Test Files  1 failed`
3. `return layout === 'contig' ? [2 * r, 2 * r + 1] :` 改成 `return layout !== 'contig' ? [2 * r, 2 * r + 1] :`（两种切法对调）：`11 failed`
4. `if (layout === 'contig') return Math.floor(c / 2);` 改成 `if (layout === 'contig') return c % n;`（按顺序切的块按模 N 分（Striped 的分法））：`3 failed`
5. `return c < n ? c : 2 * n - 1 - c;` 改成 `return c < n ? c : 2 * n - c;`（头尾配对的后半段归错卡）：`4 failed`
6. `return k < q ? 'full' : k === q ? 'diag' : 'skip';` 改成 `return k > q ? 'full' : k === q ? 'diag' : 'skip';`（mask 放在对角线的另一边）：`7 failed`
7. `return k < q ? 'full' : k === q ? 'diag' : 'skip';` 改成 `return k <= q ? 'full' : 'skip';`（对角块当整块）：`10 failed`
8. `return k < q ? 'full' : k === q ? 'diag' : 'skip';` 改成 `return k < q ? 'full' : k === q ? 'diag' : 'full';`（上三角也算）：`10 failed`
9. `return (r - j + n) % n;` 改成 `return (r + j) % n;`（ring 的方向反了（发给 r − 1））：`9 failed`
10. `return (r - j + n) % n;` 改成 `return (r - j + n + 1) % n;`（第 0 轮拿的就是上一张卡的）：`11 failed`
11. `for (let i = 0; i <= j; i++) {` 改成 `for (let i = 1; i <= j; i++) {`（累计漏了第 0 轮）：`7 failed`
12. `for (let i = 0; i <= j; i++) {` 改成 `for (let i = 0; i < j; i++) {`（累计漏了最后一轮）：`7 failed`
13. `for (const q of crChunks(layout, r, n)) for (const k of ks)` 改成 `for (const q of crChunks(layout, r, n)) for (const k of crChunks(layout, r, n))`（K、V 不转，每轮都用自己的）：`8 failed`
14. `return c.full + c.diag / 2;` 改成 `return c.full + c.diag;`（对角块记一整块）：`5 failed`
15. `t += Math.max(...Array.from` 改成 `t += Math.min(...Array.from`（每轮按最快的卡算）：`4 failed`
16. `t += Math.max(...Array.from({ length: n }, (_, r) => crWork(crRound(layout, r, i, n))));` 改成 `t += Array.from({ length: n }, (_, r) => crWork(crRound(layout, r, i, n))).reduce((a, b) => a + b, 0) / n;`（每轮按平均算，不等最忙的卡）：`4 failed`
17. `return held === j ? 'now' : held < j ? 'done' : 'todo';` 改成 `return held === j ? 'now' : held > j ? 'done' : 'todo';`（之前的轮和之后的轮对调）：`2 failed`
18. `const held = (g - o + CR_N) % CR_N;` 改成 `const held = (o - g + CR_N) % CR_N;`（网格的状态按反方向的 ring 算）：`1 failed`
19. `if (step === 0) return 'all';` 改成 `if (step === 0) return 'now';`（第 0 步的格子当本轮）：`2 failed`
20. `return xs.join(' / ');` 改成 `return xs.join('/');`（读数的分隔）：`3 failed`
21. `xs.every((x) => Number.isSafeInteger(x) && x >= 0)` 改成 `xs.every((x) => Number.isInteger(x) && x >= 0)`（收 2⁵³）：`1 failed`
22. `xs.every((x) => Number.isSafeInteger(x) && x >= 0)` 改成 `xs.every((x) => Number.isSafeInteger(x) && x > 0)`（不收 0）：`5 failed`
23. `if (!(xs.length > 0 && xs.every(` 改成 `if (!(xs.every(`（收空的）：`1 failed`
24. `if (!(Number.isInteger(n) && n > 0))` 改成 `if (!(n > 0))`（卡数的守卫收小数）：`1 failed`
25. `if (!(Number.isInteger(x) && x >= 0 && x <= hi))` 改成 `if (!(Number.isInteger(x) && x >= 0 && x < hi))`（下标的守卫不收最后一个）：`Test Files  1 failed`
26. `throw new Error(`${what} is an integer in [0, ${hi}], got ${x}`);` 改成 `throw new Error(`${what} is an integer in [0, ${hi + 1}), got ${x}`);`（下标守卫的错误信息）：`1 failed`
27. `if (layout !== 'contig' && layout !== 'headtail')` 改成 `if (layout !== 'contig' && layout !== 'headtail' && layout !== 'ring')`（切法的守卫收 ring）：`1 failed`
28. `step >= 0 && step < CR_STEP_COUNT)) throw` 改成 `step >= 0 && step <= CR_STEP_COUNT)) throw`（步数的守卫收 5）：`1 failed`
29. `const j = step === 0 ? CR_N - 1 : step - 1;\n  const cum` 改成 `const j = step === 0 ? 0 : step - 1;\n  const cum`（第 0 步的读数是第 1 轮的，不是一共的）：`1 failed`
30. `'time-c': String(crTime('contig', j)),` 改成 `'time-c': String(crTime('headtail', j)),`（两种切法的时间读成一样）：`2 failed`
31. `'full-c': crList(nc.map((c) => c.full)),\n    'full-h': crList(nh.map((c) => c.full)),` 改成 `'full-c': crList(nh.map((c) => c.full)),\n    'full-h': crList(nc.map((c) => c.full)),`（本轮整块的两个读数对调）：`2 failed`
32. `'skip-c': crList(nc.map((c) => c.skip)),` 改成 `'skip-c': crList(nc.map((c) => c.diag)),`（不用算的读成对角块）：`2 failed`
33. `src: crList(GPUS.map((r) => crSrc(r, j))),` 改成 `src: crList(GPUS.map((r) => (r + j) % CR_N)),`（读数写成发往哪张卡）：`2 failed`
34. `'work-c': crList(cc.map(crWork)),` 改成 `'work-c': crList(cc.map((c) => c.full + c.diag)),`（按顺序切的计算量把对角块记整块）：`2 failed`
35. `'diag-c-sum': crList(cc.map((c) => c.diag)),` 改成 `'diag-c-sum': crList(cc.map((c) => c.full)),`（累计对角块读成整块）：`1 failed`
36. `out['skip-c-sum'] = crList(cc.map((c) => c.skip));` 改成 `out['skip-c-sum'] = crList(ch.map((c) => c.skip));`（一共不用算的读成头尾配对的）：`1 failed`
37. `  C: 16,\n` 改成 `  C: 15,\n`（格子的边长）：`3 failed`
38. `  INSET: 0.5,\n` 改成 `  INSET: 1,\n`（格子往里缩的量）：`2 failed`
39. `y: fix(CRX.GY + q * CRX.C + CRX.INSET)` 改成 `y: fix(CRX.GY + k * CRX.C + CRX.INSET)`（网格转置（行和列对调））：`2 failed`
40. `return `${b.x},${b.y} ${b.x},${fix(b.y + b.h)} ${fix(b.x + b.w)},${fix(b.y + b.h)}`;` 改成 `return `${b.x},${b.y} ${fix(b.x + b.w)},${b.y} ${fix(b.x + b.w)},${fix(b.y + b.h)}`;`（对角块画成上三角）：`1 failed`
41. `const dw = (c.diag * CRX.U) / 2;` 改成 `const dw = c.diag * CRX.U;`（条里的对角块画成一整块宽）：`2 failed`
42. `const y = CRX.BAR_Y + r * CRX.BAR_STEP;` 改成 `const y = CRX.BAR_Y + (CR_N - 1 - r) * CRX.BAR_STEP;`（条的上下次序反了）：`1 failed`
43. `diag: { x: x0 + fw, y,` 改成 `diag: { x: x0, y,`（对角块那一段压在整块那一段上）：`2 failed`
44. `return CRX.GX[CR_LAYOUTS.indexOf(layout)];` 改成 `return CRX.GX[1 - CR_LAYOUTS.indexOf(layout)];`（两张网格对调位置）：`2 failed`
45. `if (!CR_KINDS.every((k) => Number.isSafeInteger(c[k]) && c[k] >= 0))` 改成 `if (!CR_KINDS.every((k) => c[k] >= 0))`（条的守卫收小数）：`1 failed`
46. `  BAR_STEP: 12,\n` 改成 `  BAR_STEP: 10,\n`（条的行距）：`1 failed`
`src/components/viz/RingAttnStepper.tsx`：

47. `crx__cell crx__cell--full crx__g${g} crx__st--${st}` 改成 `crx__cell crx__cell--full crx__g${(g + 1) % CR_N} crx__st--${st}`（整块按错的卡上色）：`1 failed`
48. `crx__cell crx__cell--diag crx__g${g} crx__st--${st}` 改成 `crx__cell crx__cell--diag crx__g${g} crx__st--all`（对角块的状态不随步变）：`1 failed`
49. `className={`crx__cell crx__cell--skip crx__st--${st}`}` 改成 `className={`crx__cell crx__cell--skip crx__st--todo`}`（不用算的块不标本轮拿到的）：`1 failed`
50. `x={b.x + CRX.INSET} y={b.y + CRX.INSET} width={b.w - 2 * CRX.INSET}` 改成 `x={b.x} y={b.y + CRX.INSET} width={b.w}`（不用算的方框比它接指针的矩形宽）：`1 failed`
51. `hit: <rect key={`h${id}`} className="crx__hit" x={b.x} y={b.y} width={b.w} height={b.h} />` 改成 `hit: <rect key={`h${id}`} className="crx__hit" x={b.x} y={b.y} width={b.w + 1} height={b.h} />`（格子接指针的矩形比格子宽）：`1 failed`
52. `hit: <rect key={`h${id}`} className="crx__hit" x={seg.x} y={seg.y} width={seg.w} height={seg.h} />` 改成 `hit: <rect key={`h${id}`} className="crx__hit" x={seg.x} y={seg.y} width={seg.w} height={seg.h + 3} />`（条接指针的矩形比条高）：`1 failed`
53. `hit: <polygon key={`h${id}`} className="crx__hit" points={pts} />` 改成 `hit: <rect key={`h${id}`} className="crx__hit" x={crxCell(l, q, q).x} y={crxCell(l, q, q).y} width={15} height={15} />`（对角块接指针的是整格，比三角形大）：`1 failed`
54. `const seg = kind === 'full' ? bar.full : bar.diag;` 改成 `const seg = kind === 'full' ? bar.diag : bar.full;`（条的两段对调 key）：`1 failed`
55. `crxBar(l, r, crCum(l, r, step === 0 ? CR_N - 1 : step - 1))` 改成 `crxBar(l, r, crCum(l, r, CR_N - 1))`（条不随步变（总是一共的））：`1 failed`
56. `{shapes.map((s) => s.vis)}\n            {shapes.map((s) => s.hit)}` 改成 `{shapes.map((s) => s.hit)}\n            {shapes.map((s) => s.vis)}`（透明形状画在看得见的下面）：`1 failed`
57. `data-hl={kind}>` 改成 `data-hl={kind === 'skip' ? 'diag' : kind}>`（不用算的块挂成 diag）：`1 failed`
58. `const TITLES: Record<CrLayout, string> = { contig: '按顺序切', headtail: '头尾配对' };` 改成 `const TITLES: Record<CrLayout, string> = { contig: '头尾配对', headtail: '按顺序切' };`（两张网格的标题对调）：`1 failed`
59. `className={`crx__chip crx__g${crOwner(l, q)}`}` 改成 `className={`crx__chip crx__g${crOwner('contig', q)}`}`（头尾配对的行号色块按顺序切的上色）：`1 failed`
60. `                {String(k)}\n` 改成 `                {String(k + 1)}\n`（列号从 1 数）：`1 failed`
61. `                    {`GPU ${r}`}\n` 改成 `                    {`GPU ${r + 1}`}\n`（条的名字从 GPU 1 数）：`1 failed`
62. `{String(crWork(work(l)[r]))}` 改成 `{String(work(l)[r].full)}`（条上的值只数整块）：`1 failed`
63. `  ['full', '整块', 192],\n  ['diag', '对角块', 234],` 改成 `  ['full', '对角块', 192],\n  ['diag', '整块', 234],`（图例两对的名字对调）：`1 failed`
64. `  ['done', '之前的轮', 70],\n  ['todo', '还没轮到', 136],` 改成 `  ['done', '还没轮到', 70],\n  ['todo', '之前的轮', 136],`（图例的两种状态对调）：`1 failed`
65. `<p className="crx__row-read" data-hl="full">\n              {'整块（k < q）本轮：` 改成 `<p className="crx__row-read" data-hl="diag">\n              {'整块（k < q）本轮：`（整块那一行挂成 diag）：`2 failed`
66. `<b data-v="full-c">{rd['full-c']}</b>` 改成 `<b data-v="full-c">{rd['full-h']}</b>`（读数的键对错了值）：`1 failed`
67. `{'\u00a0块的时间'}` 改成 `{' 块的时间'}`（数和单位之间不是不断行的空格）：`1 failed`
68. `${CR_N}\u00a0轮传 ${CR_N - 1}\u00a0次` 改成 `${CR_N} 轮传 ${CR_N - 1} 次`（第 1 步那一行数和单位之间不是不断行的空格）：`1 failed`
69. `label={`Ring Attention 第 ${step + 1} 步，${RING_STEPS[step].title}；` 改成 `label={`Ring Attention 第 ${step + 1} 步，${RING_STEPS[0].title}；`（读屏说明的标题停在第 1 步）：`1 failed`
70. `<div className="crx" data-step={step}>` 改成 `<div className="crx" data-step={0}>`（外框的 data-step 不随步变）：`1 failed`
71. `按顺序切是它的 ${TIME_C / TIME_H} 倍` 改成 `按顺序切是它的 ${TIME_H / TIME_C} 倍`（倍数倒过来）：`1 failed`
72. `GPU 0 只有 ${CONTIG_TOTAL[0]} 个` 改成 `GPU 0 只有 ${CONTIG_TOTAL[1]} 个`（说明里 GPU 0 的整块数）：`1 failed`
73. `caption: `GPU r 手里是 GPU r − 1 的 K、V。` 改成 `caption: `GPU r 手里是 GPU r + 1 的 K、V。`（说明里 ring 的方向）：`1 failed`
74. `label={`因果 Ring Attention：${CR_N} 张卡` 改成 `label={`Ring Attention：${CR_N} 张卡`（Stepper 的读屏说明）：`1 failed`
75. `对角块记半块、每轮的时间按最忙的卡算是本页的规则` 改成 `对角块记半块、每轮的时间按最忙的卡算`（说明不写本页的规则）：`1 failed`
76. `{step === 0 ? `；每轮等最忙的卡，${CR_N}\u00a0轮要 ` : '；每轮等最忙的卡，到这一轮共 '}` 改成 `{'；每轮等最忙的卡，到这一轮共 '}`（第 1 步的时间那一行写成到这一轮）：`1 failed`
77. `const data = { 'data-l': TAG[l], 'data-q': q, 'data-k': k };` 改成 `const data = { 'data-l': TAG[l], 'data-q': k, 'data-k': q };`（格子的 data-q、data-k 对调）：`1 failed`
78. `    title: '④ 第 3 轮：空等的卡多了一张',` 改成 `    title: '④ 第 3 轮：按顺序切时 GPU 0 空等',`（第 4 步的标题抄了第 3 步的）：`1 failed`
79. `<rect className={`crx__swatch crx__g${r}`} x={4 + 46 * r}` 改成 `<rect className={`crx__swatch crx__g${(r + 1) % CR_N}`} x={4 + 46 * r}`（图例的卡和颜色对不上）：`1 failed`
80. `{`对角块按半块算，每卡${step === 0 ? '一共' : '累计'}：按顺序切 `}` 改成 `{'对角块按半块算，每卡累计：按顺序切 '}`（第 1 步的计算量那一行写成累计）：`1 failed`
81. `<text className="crx__name" x={15 + 46 * r} y={CRX.LEGEND_Y}>` 改成 `<text className="crx__name" x={13 + 46 * r} y={CRX.LEGEND_Y}>`（图例的字压到色块上）：`1 failed`

lib 的几条是 brief 点名的几种错：头尾配对的下标差 1、两种切法对调、按模 $N$ 分（Striped 的分法）、mask 放在对角线另一边、对角块当整块、上三角也算、ring 的方向反了或第 0 轮就拿上一张卡的、累计漏了一轮、K、V 不转、对角块记一整块、每轮按最快的卡或按平均算；还有每一格的状态、读数的写法和键、守卫（两侧都钉了值，改了错误信息也要失败）、网格和条的几何。组件的几条是格子的颜色类和状态、接指针的形状比看得见的大、透明形状画在下面、key 挂错、标题、行号和列号、条的名字和值、图例的名字和颜色、读数行的 key 和数、不换行的空格、读屏说明、外框的 `data-step`、说明里的数和「本页的规则」。

- [ ] **Step 8: README**

`README.md`，图组件清单里 `AbsPosExplorer` 那一条的前面（链上 Task 1 在它前面加了 `PipelineExplorer`，本条接在它后面），加本任务的图：

原文：

```yaml
  - `AbsPosExplorer`（absolute-position 的 Explorable，
```

改成：

```yaml
  - `RingAttnStepper`（context-parallel 的「图示」，`client:visible`）：Stepper，示意，4 张卡、序列切成 8 块的因果 Ring Attention 走 5 步：第 1 步是两种切法一共要算的，之后是 ring 的 4 轮；画图的是 `RingAttnFigure`（`step`）。左右两张 8 × 8 的块网格（行是 query 块 q、列是 key 块 k，都从 0 数）：左边按顺序切（GPU r 拿第 2r、2r + 1 块），右边头尾配对（GPU r 拿第 r、7 − r 块，2407.21783 v3 §3.3.2 的切法；单元测试核对它和 `torch` 2.12.0、2.15.0 的私有类 `_HeadTailLoadBalancer(16, 4)` 给的排列一样，那个排列写成常数，不 import torch）。k < q 是整块（方块），k = q 是对角块（下三角，块里按 mask 只算一半左右），k > q 不用算（灰描边）；格子的颜色是这一行的 query 所在的卡，本轮在算的不透明，之前的轮 0.4，还没轮到的 0.12，这一轮拿到了却不用算的是虚线框。第 j 轮（从 0 数）GPU r 手里是 GPU (r − j) mod 4 的 K、V，每轮发给下一张卡，4 轮传 3 次。网格下面每卡一根条，是到这一步累计的计算量（整块记 1、对角块记 1/2，本页的规则）。读数：这一轮各卡手里的 K、V 来自哪张卡，整块、对角块、拿到但不用算的块这一轮各几个和累计几个，按半块算的累计计算量，每轮等最忙的卡时到这一轮共几块的时间；按顺序切一共 1、5、9、13 个整块（每卡还有 2 个对角块），4 轮 14 块的时间，头尾配对每卡 7 个整块，8 块的时间。数据和几何在 `src/lib/cp-ring.ts`（`crChunks`、`crOwner`、`crKind`、`crSrc`、`crRound`、`crCum`、`crWork`、`crTime`、`crState`、`crList`、`crReadouts`、`crxCell`、`crxTri`、`crxBar`，守卫两侧都有测试）。单元测试在 N = 1 到 8 上核对对角线上和以下的每个块恰好算一次、两种切法每卡每轮的块数和时间的闭式（按顺序切 4N − 2、头尾配对 2N），在每一步上逐格钉住状态、逐个钉住读数、读屏说明和外框的 `data-step`，并从画出来的形状核对每个格子和条的每一段上面都叠着一个一样大的透明形状接指针，接指针的矩形互不重叠、都在画板里。联动 key：`full`、`diag`、`skip`（两张网格里那一种块、条里的那一段、它们接指针的形状和一行读数）、`ring`（手里的 K、V 来自哪张卡那一行读数）；累计计算量那一行和图例没有 key，图例在点亮别的项时变淡。`solutions/distributed/context_parallel.py` 的 `figure_*` 孪生和本文件逐步对上。
  - `AbsPosExplorer`（absolute-position 的 Explorable，
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  153 passed (153)`、`Tests  1553 passed (1553)`（多了 `cp-ring.test.tsx` 的 16 个）；pytest `1499 passed`（和 Task 2 以后一样）；`141 page(s) built`（和 Task 2 以后一样）。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（没有这个 venv 就跳过）
Expected：`1499 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1918 passed`、`12 skipped`（和 Task 2 以后一样，本任务没有页面）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -c "crx__" src/styles/viz.css`
Expected：`24`（新加的一节里写了 `crx__` 的行；开始前是 0）。

- [ ] **Step 10: 图的源文件里的措辞和缩写**

Run: `command grep -n "缩小\|少了*[ 0-9.]*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少\|乘以\|单作者\|省了*[ 0-9.]*倍\|慢了*[ 0-9.]*倍" src/lib/cp-ring.ts src/components/viz/RingAttnStepper.tsx tests/unit/cp-ring.test.tsx`
Expected：没有输出。

Run: `python3 -I .superpowers/sdd/15b-logs/scripts/figabbr.py src/components/viz/RingAttnStepper.tsx src/lib/cp-ring.ts`
Expected：`RingAttnStepper.tsx []` 和 `cp-ring.ts []`（卡写成「GPU 0」这样带空格，`GPU` 已登记；`K`、`V` 是单个字母）。

Run: `python3 .superpowers/sdd/10c-logs/colons.py src/lib/cp-ring.ts src/components/viz/RingAttnStepper.tsx tests/unit/cp-ring.test.tsx`
Expected：没有输出（没有一句话里有两个全角冒号）。

- [ ] **Step 11: 提交**

```bash
git add src/lib/cp-ring.ts src/components/viz/RingAttnStepper.tsx tests/unit/cp-ring.test.tsx src/styles/viz.css README.md
git commit -m "feat: RingAttnStepper, context-parallel's Stepper (a sketch of causal Ring Attention on 4 GPUs with the sequence cut into 8 chunks, five steps: the totals of both layouts, then the ring's 4 rounds): two 8 × 8 block grids side by side, rows the query chunk q and columns the key chunk k, k < q a full block (a square), k = q a diagonal block (the lower triangle, about half computed under the mask), k > q skipped (a grey outline), each cell coloured by the GPU holding its query (GPU 0 accent, GPU 1 green, GPU 2 purple, GPU 3 the text colour, none --warn), opaque in the round it is computed, 0.4 before and 0.12 after, the blocks a GPU holds but skips this round dashed; left the contiguous split (GPU r holds chunks 2r, 2r + 1), right head-tail (chunks r and 7 − r, 2407.21783 v3 §3.3.2's split, checked against torch 2.12.0 and 2.15.0's private _HeadTailLoadBalancer(16, 4) pattern written as a constant, torch not imported); in round j GPU r holds GPU (r − j) mod 4's K and V and sends them to r + 1, 4 rounds and 3 transfers; under the grids one bar per GPU of the work so far (a full block 1, a diagonal block 1/2, the page's rule); readout rows for where each GPU's K and V come from, the full, diagonal and held-but-skipped blocks this round and so far, the work so far and the time when every round waits for its busiest GPU (2311.09431 v1 §1), the contiguous split 1, 5, 9, 13 full blocks and 14 blocks of time against head-tail's 7 and 8 (1.75 = 2 − 1/N times); data and geometry in src/lib/cp-ring.ts with guards on both sides (crChunks, crOwner, crKind, crSrc, crRound, crCum, crWork, crTime, crState, crList, crReadouts, crxCell, crxTri, crxBar), the keys full, diag, skip (the cells of that kind in both grids, their bar segments, their hit shapes and a readout row) and ring (the K/V-source row), each visible cell and bar segment under a transparent hit shape of exactly its own extent (the diagonal one a triangle, stroke-width 0), a unit test checking for N = 1 to 8 that every block on or below the diagonal is computed exactly once and the closed forms per GPU and round (4N − 2 and 2N), and pinning every cell's state, every readout, the aria-label and data-step at every step, the groups' markup and drawing order, the frame, the legend and the five captions (81 mutations killed), the crx__ CSS section with both halves of the hit rule, and README's figure list (Vitest 153 files / 1553, pytest 1499 on torch 2.12.0 and 2.15.0, 141 pages)"
```

---

### Task 4: context-parallel 知识点（Stepper 在 Task 3），分布式模块的第六页；tensor-parallel、flash-attention 列为相关并指过来，rope 指过来

**推荐模型：** standard（解法、测试、页面、spec 照抄；glossary 两处、tensor-parallel 三处、flash-attention 三处、rope 一处、tensor-parallel 的 spec 两处、flash-attention 的 spec 一处、pipeline-parallel 的 spec 三处、pipeline-parallel 两处、zero-fsdp 一处、它的 spec 一处、collectives-ddp 一处、activation-recompute 一处、README 两处，都按原文替换）

**Files:**
- Create: `solutions/distributed/context_parallel.py`、`solutions/distributed/test_context_parallel.py`、`src/content/topics/distributed/context-parallel.mdx`、`tests/e2e/context-parallel.spec.ts`
- Modify: `src/data/glossary.ts`（`SP` 一条 desc 的最后一句；Task 2 的 `PP` 一条后面登记 `CP`）、`src/content/topics/distributed/tensor-parallel.mdx`（`related`、「直觉」最后一段末尾、「记号」里 $V$ 的定义）、`tests/e2e/tensor-parallel.spec.ts`（`SP` 的 desc、`related` 的断言）、`src/content/topics/inference/flash-attention.mdx`（`related`、「记号」末尾、split-KV 合并那一段末尾）、`tests/e2e/flash-attention.spec.ts`（`related` 的个数）、`src/content/topics/position-encoding/rope.mdx`（`rope-long-context-plan` 第 2 条的括号）、`src/content/topics/distributed/pipeline-parallel.mdx`（`related`、「记号」末尾）、`tests/e2e/pipeline-parallel.spec.ts`（测试名、`related` 的断言、删掉首页卡片的断言）、`src/content/topics/distributed/zero-fsdp.mdx`、`src/content/topics/distributed/collectives-ddp.mdx`、`src/content/topics/distributed/activation-recompute.mdx`（「记号」里 Task 2 加的那一句后面）、`tests/e2e/zero-fsdp.spec.ts`（「记号」的公式末尾多四个）、`README.md`（联动 key、解法清单）

**Interfaces:**
- Consumes：Task 3 的 `RingAttnStepper`（默认导出，`client:visible`；5 步的标题、联动 key `full`、`diag`、`skip`、`ring`，类名和读数的 `b[data-v]` 见 Task 3 的 Produces）和 `src/lib/cp-ring.ts` 的 `CR_N`、`CR_LAYOUTS`、`CR_KINDS`、`CR_STEP_COUNT`、守卫的错误信息，`tests/unit/cp-ring.test.tsx` 的 `TABLE`、`STATES`（本任务的 `figure_*` 孪生和它们逐个对上，pytest 读这两个文件）；`solutions/inference/flash_attention.py` 的 `merge_partials`（测试按文件路径读进来，私有的模块名 `_cp_flash_attention`，不改 `sys.path`）；Task 2 登记的 `PP`（`CP` 接在它后面）、Task 2 的 pipeline-parallel 页面和 spec（`related` 是 `[activation-recompute]`，最后一个测试末尾是首页卡片的三行）、Task 2 在 README 两处加的字，Task 2 在 zero-fsdp、collectives-ddp、activation-recompute 的「记号」里加的那一句和 zero-fsdp 的 spec 里加的三个公式；15a 的 tensor-parallel、flash-attention 和它们的 spec，15a 登记的 `SP`；rope（没审过，可以改正文）。
- Produces：
  - `solutions/distributed/context_parallel.py`（NumPy，必做）：region 里的 `contiguous_layout(n)`、`head_tail_layout(n)`（GPU $r$ 拿第 $2r$、$2r + 1$ 块或第 $r$、$2N - 1 - r$ 块）、`block_attention(q, k, v, q_pos=None, k_pos=None)`（一块 query 对一块 key，返回归一化的输出和每行的 lse；给了全局位置就加因果 mask）、`merge(o, lse, o_new, lse_new)`（按 lse 合并）、`block_kind(qc, kc, causal=True)`（`'full'`、`'diag'`、`'skip'`）、`ring_attention(q, k, v, layout, causal=True, log=None)`（返回每卡的输出和 lse 两个列表）、`ulysses_all_to_all(shards, log=None)` 和 `ulysses_all_to_all_inverse(parts, log=None)`；region 外的 `_num`、`_js`、`_int`、守卫 `_check_gpus`、`_check_chunks`、`_check_qkv`、`_check_ring`、`_check_heads`、`_check_seq`、`_check_shards`，`Log`（`blocks`、`sends`、`a2a`），不切的 `attention`，`all_to_all`、`unshard`、`ulysses_attention(q, k, v, n, causal=True, log=None)`（GQA、MQA 时复制 K、V 的 head）、`causal_pairs(layout, c)`、`ring_kv_elements(s, h_kv, n)`、`ulysses_elements(s, h, h_kv, n)`、`overlap_block(flops, bandwidth)`，图的常数 `FIG_N`、`FIG_LAYOUTS`、`FIG_KINDS`、`FIG_STEP_COUNT` 和图的孪生 `figure_chunks`、`figure_owner`、`figure_kind`、`figure_src`、`figure_round`、`figure_cum`、`figure_work`、`figure_time`、`figure_state`、`figure_list`、`figure_readouts`。代码里挂的 key：`skip`（跳过整块的那一行）、`full`、`diag`（算整块、对角块的两行）、`ring`（把 K、V 传给下一张卡的那一行）。
  - 页面 `distributed/context-parallel`：标题「上下文并行：Ring Attention、Ulysses 与因果负载均衡」，`order: 6`，5 道题 `cp-compare`（对比）、`cp-ring-merge`（概念）、`cp-causal-calc`（计算）、`cp-ulysses`（概念）、`cp-handwrite`（手撕）；`related: [tensor-parallel, flash-attention, pipeline-parallel]`；`papers` 13 篇（2105.13120、2205.05198、2309.14509、2310.01889、2311.09431、2405.07719、2407.21783、2605.08524 和只在追问里的 2606.08476、2607.01817、2609.33133、2612.04363、doi 10.1007/s44443-026-00910-4 的期刊论文）；速览 1.75×、1K、128K。
  - glossary 多了 `CP`（详解在本页），`SP` 的最后一句改成照 2309.14509 v2 的正文说；tensor-parallel、flash-attention 各接一句指向本页并在「记号」里说同一个字母在本页的意思，rope 的括号指向本页；zero-fsdp、collectives-ddp、activation-recompute、pipeline-parallel 的「记号」各多一句说本页的字母（本页的「记号」点名了这四页，两边都说，本页的 spec 核对）；tensor-parallel、flash-attention、pipeline-parallel 的 `related` 加上本页；README 的联动 key 清单在 Task 2 加的 pipeline-parallel 后面多了本页的一段，解法清单在 Task 2 加的 `distributed/pipeline_schedules.py` 后面多了 `distributed/context_parallel.py` 一条。模块页列出六页，首页卡片是「分布式训练 / Infra 6 个知识点 · 34 题」，它的数从 pipeline-parallel 的 spec 移到本页的 spec。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/distributed/test_context_parallel.py`：

```python
"""context_parallel.py 的测试：两种切法，因果的 Ring Attention 每张卡的输出和每行的 lse 和不切的因果 attention 一样（N = 1 到 8，两种切法，
也测了不加 mask 和分数很大时），ring 的记录（第 j 轮 GPU r 手里是 GPU (r − j) mod N 的 K、V，发给 r + 1，N 轮传 N − 1 次，对角线上和以下的块
各算一次，上面的一块也不算），按 lse 合并和整段的 softmax 一样、和顺序无关，和 flash-attention 页的 merge_partials、torch 的 _SDPAMerger
的写法一样；Ulysses 的 all-to-all 把序列换成 head、再换回来，和不切的一样（MHA、GQA、MQA），head 数的条件；每卡的块数、(query, key) 对数
和通信量的闭式，计算题和对比题里的数；守卫的两侧，不改调用者的输入；图的孪生和 src/lib/cp-ring.ts、tests/unit/cp-ring.test.tsx 逐个对上，
守卫和错误信息一样。merge_partials 用 importlib 按文件路径读 solutions/inference/flash_attention.py（私有的模块名，不改 sys.path）。
torch 只用来读 2.12.0 和 2.15.0 的 context parallel 的默认值和源码里的几行（inspect），调用私有的 _HeadTailLoadBalancer 的 _generate_indices，
和用 torch 的 sigmoid、logsigmoid 算 _SDPAMerger 的式子；不起进程组（前后 torch.distributed.is_initialized() 都是 False）。
在 torch 2.12.0、numpy 2.4.6 和 torch 2.15.0、numpy 2.5.5 上跑过。"""
import copy
import importlib.util
import inspect
import math
import os
import re
from fractions import Fraction

import numpy as np
import pytest
import torch

from context_parallel import (
    FIG_KINDS,
    FIG_LAYOUTS,
    FIG_N,
    FIG_STEP_COUNT,
    Log,
    _js,
    all_to_all,
    attention,
    block_attention,
    block_kind,
    causal_pairs,
    contiguous_layout,
    figure_chunks,
    figure_cum,
    figure_kind,
    figure_list,
    figure_owner,
    figure_readouts,
    figure_round,
    figure_src,
    figure_state,
    figure_time,
    figure_work,
    head_tail_layout,
    merge,
    overlap_block,
    ring_attention,
    ring_kv_elements,
    ulysses_all_to_all,
    ulysses_all_to_all_inverse,
    ulysses_attention,
    ulysses_elements,
    unshard,
)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LAYOUTS = {'contig': contiguous_layout, 'headtail': head_tail_layout}
# 每卡的输出、lse 和不切的比：float64，实测最多差 2.2e-15（N = 1 到 8、每块 1 或 3 个 token），给 10 倍以上的余量
ATOL = 3e-14
BAD_INTS = (0, -1, 1.5, float('nan'), float('inf'), True, np.True_, '2')


@pytest.fixture(autouse=True)
def _raise_on_float_errors():
    # 正常的路径上没有溢出、没有 0/0：整块被 mask 掉的块不算，exp(−inf) = 0 不算错
    with np.errstate(divide='raise', over='raise', invalid='raise'):
        yield


def _qkv(s, heads=2, d=4, dv=3, seed=0, scale=1.0):
    r = np.random.default_rng(seed)
    return scale * r.standard_normal((heads, s, d)), r.standard_normal((heads, s, d)), r.standard_normal((heads, s, dv))


def _positions(layout, c):
    return [np.concatenate([np.arange(x * c, (x + 1) * c) for x in cs]) for cs in layout]


def test_the_two_layouts_and_torch_head_tail_order():
    for n in range(1, 9):
        assert contiguous_layout(n) == [[2 * r, 2 * r + 1] for r in range(n)]
        assert head_tail_layout(n) == [[r, 2 * n - 1 - r] for r in range(n)]
        for lay in (contiguous_layout(n), head_tail_layout(n)):
            assert sorted(c for cs in lay for c in cs) == list(range(2 * n))
        # 头尾配对的两块编号加起来都是 2N − 1
        assert {sum(cs) for cs in head_tail_layout(n)} == {2 * n - 1}
    # torch 2.12.0 和 2.15.0 的 _HeadTailLoadBalancer(16, 4) 和 (8, 2) 的排列（facts-cp §9 调用过），这里写成常数；下面 test_torch_context_parallel 再调一次
    assert np.concatenate(_positions(head_tail_layout(4), 2)).tolist() == [0, 1, 14, 15, 2, 3, 12, 13, 4, 5, 10, 11, 6, 7, 8, 9]
    assert np.concatenate(_positions(head_tail_layout(2), 2)).tolist() == [0, 1, 6, 7, 2, 3, 4, 5]


@pytest.mark.parametrize('name', ['contig', 'headtail'])
def test_every_gpu_gets_what_unsplit_causal_attention_gives_its_tokens(name):
    worst = 0.0
    for n in range(1, 9):
        for c in (1, 3):
            s = 2 * n * c
            q, k, v = _qkv(s, seed=n * 10 + c)
            want, want_lse = attention(q, k, v)
            lay = LAYOUTS[name](n)
            outs, lses = ring_attention(q, k, v, lay)
            for r, p in enumerate(_positions(lay, c)):
                # 每张卡上是它自己那几块 token 的输出和 lse，顺序和它的块一样
                assert outs[r].shape == (2, 2 * c, 3) and lses[r].shape == (2, 2 * c)
                worst = max(worst, np.abs(outs[r] - want[:, p]).max(), np.abs(lses[r] - want_lse[:, p]).max())
            np.testing.assert_allclose(unshard(outs, lay), want, rtol=0, atol=ATOL)
            np.testing.assert_allclose(unshard(lses, lay, axis=-1), want_lse, rtol=0, atol=ATOL)
            # 不加 mask 时每一块都是整块，也和不切的一样
            outs, lses = ring_attention(q, k, v, lay, causal=False)
            np.testing.assert_allclose(unshard(outs, lay), attention(q, k, v, causal=False)[0], rtol=0, atol=ATOL)
    assert worst < ATOL / 10
    # 分数很大（q 放大 300 倍，lse 到 861，e^861 超出 float64）时也不溢出：每块先减去自己的最大值，合并用 logaddexp
    q, k, v = _qkv(16, seed=3, scale=300.0)
    lay = LAYOUTS[name](4)
    want, want_lse = attention(q, k, v)
    assert np.abs(want_lse).max() > 800
    outs, lses = ring_attention(q, k, v, lay)
    # 分数大了，exp 的自变量的舍入误差跟着变大：输出实测差 4.3e-14，给 5e-13；lse 实测差 0，给 1e-15 的相对误差
    np.testing.assert_allclose(unshard(outs, lay), want, rtol=0, atol=5e-13)
    np.testing.assert_allclose(unshard(lses, lay, axis=-1), want_lse, rtol=1e-15, atol=0)


def test_the_ring_log_blocks_sends_and_the_figure():
    for n in range(1, 9):
        for name, fn in LAYOUTS.items():
            lay = fn(n)
            log = Log()
            q, k, v = _qkv(2 * n * 2, seed=n, dv=4)
            ring_attention(q, k, v, lay, log=log)
            owner = {x: r for r, cs in enumerate(lay) for x in cs}
            # 每轮每卡算它的 2 块 query 对手里的 2 块 key，共 4n² 块；手里的 K、V 是 GPU (r − j) mod n 的
            assert len(log.blocks) == 4 * n * n
            for j, r, src, qc, kc, kind in log.blocks:
                assert src == (r - j) % n and owner[qc] == r and owner[kc] == src
                assert kind == ('full' if kc < qc else 'diag' if kc == qc else 'skip')
            # 对角线上和以下的块恰好各算一次，上三角的一块也不算
            done = [(qc, kc) for *_, qc, kc, kind in log.blocks if kind != 'skip']
            assert sorted(done) == sorted((x, y) for x in range(2 * n) for y in range(x + 1))
            # 传 n − 1 轮，每轮每卡发给 r + 1 一次：两块 K 和两块 V，每块 2 个 token × 2 个 head × 4 维
            assert log.sends == [(j, r, (r + 1) % n, 2 * 2 * (2 * 2 * 4)) for j in range(n - 1) for r in range(n)]
            per_gpu = sum(x for _, r, _, x in log.sends if r == 0)
            assert per_gpu == ring_kv_elements(4 * n, 2 * 4, n)
            # 每卡一共算的块：按顺序切 4r + 1 个整块，头尾配对 2n − 1 个，都有 2 个对角块
            for r in range(n):
                mine = [kind for _, g, *_, kind in log.blocks if g == r]
                full = 4 * r + 1 if name == 'contig' else 2 * n - 1
                assert (mine.count('full'), mine.count('diag')) == (full, 2)
                for j in range(n):
                    got = [kind for jj, g, *_, kind in log.blocks if (jj, g) == (j, r)]
                    # 图的孪生按同样的规则数出来的一样
                    assert {x: got.count(x) for x in FIG_KINDS} == figure_round(name, r, j, n)
            # 每轮等最忙的卡：按顺序切 4n − 2，头尾配对 2n（对角块记半块）
            work = lambda kinds: kinds.count('full') + kinds.count('diag') / 2
            t = sum(max(work([kind for jj, g, *_, kind in log.blocks if (jj, g) == (j, r)]) for r in range(n)) for j in range(n))
            assert t == figure_time(name, n - 1, n) == (4 * n - 2 if name == 'contig' else 2 * n)
            assert figure_time('contig', n - 1, n) / figure_time('headtail', n - 1, n) == 2 - 1 / n
            # 头尾配对时第 1 轮起每卡每轮算 2 个整块（4 块里的一半）：传输要藏住，每卡的块要大一倍（本页推的）
            if name == 'headtail':
                for j in range(1, n):
                    assert all(figure_round(name, r, j, n) == {'full': 2, 'diag': 0, 'skip': 2} for r in range(n))


def test_the_merge_is_exact_and_any_order_works():
    r = np.random.default_rng(7)
    q, k, v = r.standard_normal((3, 4)), r.standard_normal((12, 4)), r.standard_normal((12, 5))
    want, want_lse = block_attention(q, k, v)
    # 按 lse 合并和整段的一样：实测最多差 4.4e-16，给 5e-15
    for cuts in ([0, 6, 12], [0, 3, 8, 12], [0, 1, 2, 7, 12], [0, 5, 6, 9, 12]):
        parts = [block_attention(q, k[a:b], v[a:b]) for a, b in zip(cuts, cuts[1:])]
        # 从左往右一段一段合并、反过来合并、两两分组合并，都和整段的一样
        for order in (parts, parts[::-1], parts[1:] + parts[:1]):
            o, l = order[0]
            for o2, l2 in order[1:]:
                o, l = merge(o, l, o2, l2)
            np.testing.assert_allclose(o, want, rtol=0, atol=5e-15)
            np.testing.assert_allclose(l, want_lse, rtol=0, atol=5e-15)
        if len(parts) == 4:
            o, l = merge(*merge(*parts[0], *parts[1]), *merge(*parts[2], *parts[3]))
            np.testing.assert_allclose(o, want, rtol=0, atol=5e-15)
        # 每段的权重 e^(lse_段 − lse) 按行加起来是 1
        w = np.exp(np.stack([p[1] for p in parts]) - want_lse)
        np.testing.assert_allclose(w.sum(axis=0), 1, rtol=0, atol=5e-15)
    # 和 flash-attention 页的 merge_partials（按文件路径读，私有的模块名）一样：实测输出差 5.6e-17、lse 差 0
    spec = importlib.util.spec_from_file_location('_cp_flash_attention', os.path.join(ROOT, 'solutions', 'inference', 'flash_attention.py'))
    flash = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(flash)
    parts = [block_attention(q, k[a:b], v[a:b]) for a, b in ((0, 4), (4, 9), (9, 12))]
    o, l = merge(*merge(*parts[0], *parts[1]), *parts[2])
    fo, fl = flash.merge_partials([p[0] for p in parts], [p[1] for p in parts])
    np.testing.assert_allclose(o, fo, rtol=0, atol=1e-15)
    np.testing.assert_allclose(l, fl, rtol=0, atol=1e-15)
    # torch 2.12.0 和 2.15.0 的 _SDPAMerger 的写法：out − σ(lse_b − lse)(out − o_b)，lse − log σ(lse − lse_b)；用 torch 的函数在 float64 上算，实测输出差 1.1e-16、lse 差 0，给 2e-15
    (o1, l1), (o2, l2) = parts[0], parts[1]
    to, tl, tb, tbl = (torch.from_numpy(x) for x in (o1, l1, o2, l2))
    t_out = to - torch.sigmoid(tbl - tl)[:, None] * (to - tb)
    t_lse = tl - torch.nn.functional.logsigmoid(tl - tbl)
    mo, ml = merge(o1, l1, o2, l2)
    np.testing.assert_allclose(t_out.numpy(), mo, rtol=0, atol=2e-15)
    np.testing.assert_allclose(t_lse.numpy(), ml, rtol=0, atol=2e-15)


def test_a_fully_masked_block_cannot_be_merged_so_the_ring_skips_it():
    q, k, v = _qkv(4, heads=1)
    with np.errstate(invalid='ignore'):
        # 一块里每个 key 都在 query 后面：每行都看不见 key，softmax 是 0/0
        o, l = block_attention(q[0, :2], k[0, 2:], v[0, 2:], np.arange(2), np.arange(2, 4))
        assert np.isnan(o).all() and np.isnan(l).all()
        # (0, −inf) 是单位元，和一块真的合并时不改它；两块都是 (0, −inf) 时合并出 nan
        z, zl = np.zeros((2, 3)), np.full(2, -np.inf)
        o1, l1 = block_attention(q[0, :2], k[0, :2], v[0, :2])
        mo, ml = merge(z, zl, o1, l1)
        assert np.array_equal(mo, o1) and np.array_equal(ml, l1)
        mo, ml = merge(z, zl, z, zl)
        assert np.isnan(mo).all() and np.isneginf(ml).all()
    assert block_kind(2, 3) == 'skip' and block_kind(3, 3) == 'diag' and block_kind(3, 2) == 'full' and block_kind(2, 3, causal=False) == 'full'


def test_ulysses_swaps_sequence_for_heads_and_back():
    r = np.random.default_rng(1)
    for n in (1, 2, 4, 8):
        a, s, d = 8, 16, 3
        shards = [r.standard_normal((a, s // n, d)) for _ in range(n)]
        log = Log()
        parts = ulysses_all_to_all(shards, log)
        g = a // n
        for i, p in enumerate(parts):
            # GPU i 拿到整条序列、第 i 组 head：第 r 段序列来自 GPU r
            assert p.shape == (g, s, d)
            for src in range(n):
                assert np.array_equal(p[:, src * (s // n):(src + 1) * (s // n)], shards[src][i * g:(i + 1) * g])
        back = ulysses_all_to_all_inverse(parts, log)
        assert all(np.array_equal(x, y) for x, y in zip(back, shards))
        # 每张卡发出自己那一份的 (n − 1)/n，另外的 1/n 留给自己
        assert log.a2a == [[shards[0].size * (n - 1) // n] * n] * 2
    with pytest.raises(ValueError, match=r'^the head count must be divisible by the GPU count, got 6 heads on 4 GPUs$'):
        ulysses_all_to_all([np.zeros((6, 2, 1))] * 4)
    with pytest.raises(ValueError, match=r'^the sequence length must be divisible by the GPU count, got 6 on 4 GPUs$'):
        ulysses_all_to_all_inverse([np.zeros((2, 6, 1))] * 4)
    with pytest.raises(ValueError, match=r'^needs a non-empty list of finite arrays shaped \(heads, sequence, d\), the same on every GPU$'):
        ulysses_all_to_all([np.zeros((2, 2, 1)), np.zeros((2, 3, 1))])
    with pytest.raises(ValueError, match=r'^needs a non-empty list of finite arrays shaped \(heads, sequence, d\), the same on every GPU$'):
        ulysses_all_to_all([np.full((2, 2, 1), np.nan)] * 2)
    # all-to-all：recv[i][r] 是 send[r][i]
    send = [[np.full((1,), 10 * r + i) for i in range(3)] for r in range(3)]
    recv = all_to_all(send)
    assert [[int(x[0]) for x in row] for row in recv] == [[0, 10, 20], [1, 11, 21], [2, 12, 22]]
    # 收到的是拷贝，不和发出的共用内存
    assert not any(np.shares_memory(recv[i][r], send[r][i]) for r in range(3) for i in range(3))


@pytest.mark.parametrize('a, a_kv, n', [(8, 8, 1), (8, 8, 2), (8, 8, 8), (8, 2, 2), (8, 2, 4), (8, 2, 8), (8, 1, 4), (12, 4, 2), (6, 3, 3)])
def test_ulysses_attention_matches_unsplit_with_mha_gqa_and_mqa(a, a_kv, n):
    r = np.random.default_rng(a * 100 + a_kv * 10 + n)
    s, d = 12 * n, 4
    q, k, v = r.standard_normal((a, s, d)), r.standard_normal((a_kv, s, d)), r.standard_normal((a_kv, s, 5))
    g = a // a_kv
    want = attention(q, np.repeat(k, g, axis=0), np.repeat(v, g, axis=0))[0]
    log = Log()
    outs = ulysses_attention(q, k, v, n, log=log)
    # 每个 head 的乘法和不切的一样，逐位相等（实测差 0）
    assert all(np.array_equal(o, want[:, i * (s // n):(i + 1) * (s // n)]) for i, o in enumerate(outs))
    # Q、K、V、输出各一次 all-to-all；a_kv 小于 n 时每个 K、V 的 head 复制 n/a_kv 份，发出去的 K、V 跟着变多（本页推的）
    kv = max(a_kv, n)
    assert len(log.a2a) == 4
    sent = sum(x[0] for x in log.a2a)
    want_sent = (n - 1) / n * (s / n) * (a * d + kv * d + kv * 5 + a * 5)
    assert sent == want_sent
    assert ulysses_elements(s, a * d, kv * d, n) == (n - 1) / n * (s / n) * (2 * a * d + 2 * kv * d)


def test_ulysses_head_conditions():
    q, k, v = np.zeros((8, 12, 2)), np.zeros((2, 12, 2)), np.zeros((2, 12, 2))
    with pytest.raises(ValueError, match=r'^the head count must be divisible by the GPU count, got 8 heads on 3 GPUs$'):
        ulysses_attention(np.zeros((8, 12, 2)), np.zeros((8, 12, 2)), np.zeros((8, 12, 2)), 3)
    with pytest.raises(ValueError, match=r'^the KV heads and the GPU count must divide one another, got 2 KV heads on 3 GPUs$'):
        ulysses_attention(np.zeros((6, 12, 2)), k, v, 3)
    with pytest.raises(ValueError, match=r'^the KV heads and the GPU count must divide one another, got 4 KV heads on 6 GPUs$'):
        ulysses_attention(np.zeros((12, 12, 2)), np.zeros((4, 12, 2)), np.zeros((4, 12, 2)), 6)
    with pytest.raises(ValueError, match=r'^the query heads must be a multiple of the KV heads, got 8 and 3$'):
        ulysses_attention(q, np.zeros((3, 12, 2)), np.zeros((3, 12, 2)), 1)
    with pytest.raises(ValueError, match=r'^the sequence length must be divisible by the GPU count, got 12 on 8 GPUs$'):
        ulysses_attention(q, k, v, 8)
    with pytest.raises(ValueError, match=r'^q must be \(a, s, d\), k \(a_kv, s, d\) and v \(a_kv, s, d_v\)$'):
        ulysses_attention(q, np.zeros((2, 6, 2)), v, 2)
    with pytest.raises(ValueError, match=r'^q, k and v must be finite$'):
        ulysses_attention(q, np.full((2, 12, 2), np.nan), v, 2)
    for bad in BAD_INTS:
        with pytest.raises(ValueError, match=rf'^the GPU count must be a positive integer, got {re.escape(_js(bad))}$'):
            ulysses_attention(q, k, v, bad)


def test_block_counts_pairs_and_the_calc_answer():
    # 每卡的 (query, key) 对数：头尾配对每卡正好是 s(s + 1)/2 的 1/N，按顺序切 GPU r 是 (4r + 2)c² + c（c 是每块的 token 数）
    for n in range(1, 9):
        for c in (1, 2, 5):
            s = 2 * n * c
            assert causal_pairs(head_tail_layout(n), c) == [s * (s + 1) // (2 * n)] * n
            assert causal_pairs(contiguous_layout(n), c) == [(4 * r + 2) * c * c + c for r in range(n)]
    # 2405.07719 v5 §3 的例子：16 个 token 按顺序放在 4 张卡上，GPU 3 和 GPU 0 是 58 和 10 对（5.8 倍）；按块数、对角块记半块是 3.5 比 0.5（7 倍，本页算的）
    assert causal_pairs([[0], [1], [2], [3]], 4) == [10, 26, 42, 58]
    assert [figure_work(figure_cum('contig', r, 3)) for r in (0, 3)] == [2, 14]
    # 头尾配对后 16 个 token、4 张卡每卡 34 对（2405.07719 v5 算法 2 的切法；正文写的 GPU 3 拿 5、6、11、12 号 token 是 38 对，和算法 2 的 6、7、8、9 号不一样）
    assert causal_pairs(head_tail_layout(4), 2) == [34] * 4
    assert sum(p + 1 for p in (5, 6, 11, 12)) == 38 and sum(p + 1 for p in (6, 7, 8, 9)) == 34
    # 计算题，2407.21783 v3 表 4 的 CP = 16、序列 131,072：32 块，每块 4,096 个 token，每卡 8,192 个
    n, s = 16, 131072
    c = s // (2 * n)
    assert (c, s // n) == (4096, 8192)
    cc = [figure_cum('contig', r, n - 1, n) for r in range(n)]
    ch = [figure_cum('headtail', r, n - 1, n) for r in range(n)]
    assert (cc[0], cc[-1]) == ({'full': 1, 'diag': 2, 'skip': 61}, {'full': 61, 'diag': 2, 'skip': 1})
    assert all(x == {'full': 31, 'diag': 2, 'skip': 31} for x in ch)
    assert (figure_work(cc[0]), figure_work(cc[-1]), figure_work(ch[0])) == (2, 62, 32)
    assert (figure_time('contig', n - 1, n), figure_time('headtail', n - 1, n)) == (62, 32)
    assert 62 / 32 == 1.9375 == 2 - 1 / n
    pc, ph = causal_pairs(contiguous_layout(n), c), causal_pairs(head_tail_layout(n), c)
    assert (pc[0], pc[-1], ph[0]) == (33558528, 1040191488, 536875008)
    assert ph[0] * n == s * (s + 1) // 2
    assert round(pc[-1] / pc[0], 1) == 31.0 and round(pc[-1] / ph[0], 3) == 1.937
    # ring 上每轮等最忙的卡：按 (query, key) 对数算也是 1,040,191,488 对 536,875,008（按顺序切时最忙的总是 GPU 15）
    pairs = lambda qc, kc: c * c if kc < qc else c * (c + 1) // 2 if kc == qc else 0
    for lay, want in ((contiguous_layout(n), pc[-1]), (head_tail_layout(n), ph[0])):
        rounds = [max(sum(pairs(x, y) for x in lay[r] for y in lay[(r - j) % n]) for r in range(n)) for j in range(n)]
        assert sum(rounds) == want


def test_overlap_condition_and_volumes():
    # 2310.01889 v4 §3、表 2：c ≥ F/B（本页写作 c ≥ Fβ）；A100 的 312 TFLOPS，NVLink 300 GB/s 时 1040 个 token，每卡最少 6c = 6240；
    # InfiniBand 12.5 GB/s 时 24,960 和 149,760（v4 的表 2 印的是 24.5K 和 149.5K）
    assert overlap_block(312e12, 300e9) == 1040 and 6 * overlap_block(312e12, 300e9) == 6240
    assert overlap_block(312e12, 12.5e9) == 24960 and 6 * overlap_block(312e12, 12.5e9) == 149760
    for bad in (0, -1, float('nan'), True):
        with pytest.raises(ValueError, match=rf'^FLOPS and bandwidth must be positive, got {re.escape(_js(bad))} and 1$'):
            overlap_block(bad, 1)
        with pytest.raises(ValueError, match=rf'^FLOPS and bandwidth must be positive, got 1 and {re.escape(_js(bad))}$'):
            overlap_block(1, bad)
    # 对比题：一层的前向、每张卡发出的元素数，以 sh 为单位（一条序列，b = 1）；N = t = 8
    t = n = 8
    sp = 4 * (t - 1) / t  # Megatron 的序列并行：2 次 all-gather 加 2 次 reduce-scatter，按 ring 每次 (t − 1)/t
    ul = ulysses_elements(1, 1, 1, n)  # Ulysses，MHA
    ring = ring_kv_elements(1, 1, n)  # Ring Attention，MHA
    assert (sp, ul, ring) == (3.5, 0.4375, 1.75)
    assert sp / ul == n  # 正好是 N 倍，2309.14509 v2 §3.2 说的 P 倍
    # GQA、K、V 是 h/8（a_kv = a/8）时 Ring 是 0.21875sh
    assert ring_kv_elements(1, 1 / 8, n) == 0.21875
    # Ulysses 随 N 变小、Ring 不随 N 变小：N 从 2 到 64，Ring 一直在 1sh 到 2sh 之间
    assert [ring_kv_elements(1, 1, m) for m in (2, 4, 64)] == [1, 1.5, 1.96875]
    assert [ulysses_elements(1, 1, 1, m) for m in (2, 4, 64)] == [1, 0.75, 0.0615234375]


def test_guards_on_both_sides():
    q, k, v = _qkv(8)
    for bad in BAD_INTS:
        for fn in (contiguous_layout, head_tail_layout):
            with pytest.raises(ValueError, match=rf'^the GPU count must be a positive integer, got {re.escape(_js(bad))}$'):
                fn(bad)
        with pytest.raises(ValueError, match=rf'^the GPU count must be a positive integer, got {re.escape(_js(bad))}$'):
            ring_kv_elements(1, 1, bad)
        with pytest.raises(ValueError, match=rf'^the GPU count must be a positive integer, got {re.escape(_js(bad))}$'):
            ulysses_elements(1, 1, 1, bad)
        with pytest.raises(ValueError, match=rf'^the chunk size must be a positive integer, got {re.escape(_js(bad))}$'):
            causal_pairs(head_tail_layout(2), bad)
    lay_msg = r'^the layout must give every GPU the same number of chunks and each chunk to exactly one GPU, got '
    for bad in ([], [[]], [[0, 1], [2]], [[0, 1], [1, 2]], [[0, 2], [3, 4]], [[0, 1.5]], [[0, True]], 'contig', None):
        with pytest.raises(ValueError, match=lay_msg + re.escape(repr(bad)) + '$'):
            ring_attention(q, k, v, bad)
    with pytest.raises(ValueError, match=r'^the sequence length 8 must be divisible by the 6 chunks$'):
        ring_attention(q, k, v, head_tail_layout(3))
    with pytest.raises(ValueError, match=r'^q, k and v must be arrays shaped \(\.\.\., s, d\), \(\.\.\., s, d\) and \(\.\.\., s, d_v\)$'):
        ring_attention(q, k[:, :4], v, head_tail_layout(2))
    with pytest.raises(ValueError, match=r'^q, k and v must be arrays shaped'):
        ring_attention(q[0, 0], k[0, 0], v[0, 0], head_tail_layout(1))
    with pytest.raises(ValueError, match=r'^q, k and v must be finite$'):
        ring_attention(q, k, np.full_like(v, np.inf), head_tail_layout(2))
    # 边上的都收：一张卡、每块一个 token
    outs, _ = ring_attention(q[:, :2], k[:, :2], v[:, :2], head_tail_layout(1))
    np.testing.assert_allclose(outs[0], attention(q[:, :2], k[:, :2], v[:, :2])[0], rtol=0, atol=ATOL)
    assert causal_pairs(head_tail_layout(1), 1) == [3] and contiguous_layout(1) == [[0, 1]]


def test_the_inputs_are_not_changed():
    q, k, v = _qkv(16, heads=4)
    q0, k0, v0 = q.copy(), k.copy(), v.copy()
    lay = head_tail_layout(4)
    lay0 = copy.deepcopy(lay)
    outs, _ = ring_attention(q, k, v, lay)
    assert np.array_equal(q, q0) and np.array_equal(k, k0) and np.array_equal(v, v0) and lay == lay0
    # 输出是新的数组，改它不改输入
    outs[0][...] = 0
    assert np.array_equal(q, q0) and np.array_equal(k, k0) and np.array_equal(v, v0)
    shards = [x.copy() for x in np.split(q, 4, axis=1)]
    before = [x.copy() for x in shards]
    parts = ulysses_all_to_all(shards)
    parts[0][...] = 0
    assert all(np.array_equal(x, y) for x, y in zip(shards, before))
    q8, k2, v2 = np.random.default_rng(0).standard_normal((8, 8, 2)), np.ones((2, 8, 2)), np.ones((2, 8, 3))
    saved = [x.copy() for x in (q8, k2, v2)]
    ulysses_attention(q8, k2, v2, 4)
    assert all(np.array_equal(x, y) for x, y in zip((q8, k2, v2), saved))


def _read(rel):
    with open(os.path.join(ROOT, rel), encoding='utf-8') as f:
        return f.read()


def test_figure_settings_and_tables_match_the_typescript():
    ts = _read('src/lib/cp-ring.ts')
    assert re.search(r'^export const CR_N = (\d+);$', ts, re.M).group(1) == str(FIG_N)
    assert re.search(r"^export const CR_LAYOUTS: readonly CrLayout\[\] = \[([^\]]*)\];$", ts, re.M).group(1) == ', '.join(f"'{x}'" for x in FIG_LAYOUTS)
    assert re.search(r"^export const CR_KINDS: readonly CrKind\[\] = \[([^\]]*)\];$", ts, re.M).group(1) == ', '.join(f"'{x}'" for x in FIG_KINDS)
    assert re.search(r'^export const CR_STEP_COUNT = CR_N \+ 1;$', ts, re.M) and FIG_STEP_COUNT == FIG_N + 1
    unit = _read('tests/unit/cp-ring.test.tsx')
    table = re.findall(r"'([^']*)'", re.search(r'const TABLE = \[\n(.*?)\n\];', unit, re.S).group(1))
    assert len(table) == FIG_STEP_COUNT
    for step, row in enumerate(table):
        assert '|'.join(f'{k}={x}' for k, x in figure_readouts(step).items()) == row
    states = re.search(r'const STATES: Record<CrLayout, string\[\]> = \{\n(.*?)\n\};', unit, re.S).group(1)
    for layout in FIG_LAYOUTS:
        rows = re.findall(r"'([^']*)'", re.search(rf'  {layout}: \[\n(.*?)\n  \],', states, re.S).group(1))
        assert len(rows) == FIG_STEP_COUNT
        for step, row in enumerate(rows):
            assert ' '.join(''.join(figure_state(layout, q, k, step)[0] for k in range(8)) for q in range(8)) == row
    # 守卫的错误信息：Python 的每一条在 TypeScript 里都有（TypeScript 的写成模板字符串）
    for msg in ('the GPU count must be a positive integer, got ', 'the layout is contig or headtail, got ', 'is an integer in [0, ', 'the step is an integer in [0, ', 'the counts are non-negative safe integers, got '):
        assert msg in ts
    for what in ('the GPU index', 'the round', 'the chunk index', 'the query chunk', 'the key chunk'):
        assert f"'{what}'" in ts


def test_figure_twins_with_the_same_numbers_and_guards():
    assert [figure_readouts(s)['src'] for s in range(1, 5)] == ['0 / 1 / 2 / 3', '3 / 0 / 1 / 2', '2 / 3 / 0 / 1', '1 / 2 / 3 / 0']
    assert figure_readouts(0)['full-c-sum'] == '1 / 5 / 9 / 13' and figure_readouts(0)['time-c'] == '14' and figure_readouts(0)['time-h'] == '8'
    assert [figure_chunks('contig', 3), figure_src(3, 3), figure_owner('headtail', 7), figure_kind(7, 7), figure_chunks('headtail', 0, 1)] == [[6, 7], 0, 0, 'diag', [0, 1]]
    for bad in (0, -1, 1.5, float('nan'), float('inf'), True):
        for fn in (lambda b: figure_chunks('contig', 0, b), lambda b: figure_src(0, 0, b), lambda b: figure_time('contig', 0, b)):
            with pytest.raises(ValueError, match=rf'^the GPU count must be a positive integer, got {re.escape(_js(bad))}$'):
                fn(bad)
    for bad in ('ring', '', 'Contig'):
        for fn in (lambda b: figure_chunks(b, 0), lambda b: figure_owner(b, 0)):
            with pytest.raises(ValueError, match=rf'^the layout is contig or headtail, got {bad}$'):
                fn(bad)
    for bad in (-1, 4, 0.5, float('nan')):
        cases = (
            ('the GPU index', lambda b: figure_chunks('headtail', b)),
            ('the GPU index', lambda b: figure_src(b, 0)),
            ('the round', lambda b: figure_src(0, b)),
            ('the round', lambda b: figure_cum('contig', 0, b)),
            ('the round', lambda b: figure_time('headtail', b)),
        )
        for what, fn in cases:
            with pytest.raises(ValueError, match=rf'^{what} is an integer in \[0, 3\], got {re.escape(_js(bad))}$'):
                fn(bad)
    for bad in (-1, 8, 2.5, float('nan')):
        for what, fn in (('the chunk index', lambda b: figure_owner('contig', b)), ('the query chunk', lambda b: figure_kind(b, 0)), ('the key chunk', lambda b: figure_kind(0, b))):
            with pytest.raises(ValueError, match=rf'^{what} is an integer in \[0, 7\], got {re.escape(_js(bad))}$'):
                fn(bad)
    for bad in (-1, 5, 0.5, float('nan')):
        with pytest.raises(ValueError, match=rf'^the step is an integer in \[0, 4\], got {re.escape(_js(bad))}$'):
            figure_state('contig', 0, 0, bad)
        with pytest.raises(ValueError, match=rf'^the step is an integer in \[0, 4\], got {re.escape(_js(bad))}$'):
            figure_readouts(bad)
    # crList 只收非负的安全整数：0 和 2⁵³ − 1 收，−1、2⁵³、1.5 和空的都不收
    assert [figure_list([0]), figure_list([2 ** 53 - 1, 3])] == ['0', '9007199254740991 / 3']
    for bad, shown in (([-1], '-1'), ([2 ** 53], '9007199254740992'), ([1.5], '1.5'), ([], ''), ([float('nan')], 'NaN'), ([2, float('inf')], '2, Infinity')):
        with pytest.raises(ValueError, match=rf'^the counts are non-negative safe integers, got {re.escape(shown)}$'):
            figure_list(bad)


def test_js_prints_numbers_as_typescript_does():
    assert [_js(x) for x in (float('nan'), float('inf'), float('-inf'), 1e21, 1e-7, True, False, 2.0, -0.5, 1.5, 999999, 'contig')] == [
        'NaN', 'Infinity', '-Infinity', '1e+21', '1e-7', 'true', 'false', '2', '-0.5', '1.5', '999999', 'contig']
    assert [_js(x) for x in (9007199254740992, 1e20, 0.000001, -2.5e-7, np.True_)] == ['9007199254740992', '100000000000000000000', '0.000001', '-2.5e-7', 'true']


def test_torch_context_parallel_defaults_read_from_the_source():
    import torch.distributed as dist
    from torch.distributed.tensor import experimental
    from torch.distributed.tensor.experimental import _attention as cp
    from torch.distributed.tensor.experimental._context_parallel import _attention as impl

    assert not dist.is_initialized()
    # 公开的只有 context_parallel；set_rotate_method 收 "allgather"（默认）和 "alltoall"，默认开着按头尾配对重排
    assert 'context_parallel' in experimental.__all__ and experimental.context_parallel is cp.context_parallel
    assert cp._cp_options.enable_load_balance is True and cp._cp_options.rotate_method is cp._RotateMethod.ALL_GATHER
    src = inspect.getsource(cp.set_rotate_method)
    assert 'if rotate_method == "allgather":' in src and '"alltoall"' in src
    # "alltoall" 是用 all-to-all 的调用把每卡的 K、V 发给下一张卡（rank r 发给 r + 1），反向总是这样传 dK、dV；合并写成 sigmoid 和 logsigmoid
    body = inspect.getsource(impl)
    for line in (
        'dsts = list(range(1, size)) + [0]',
        'dkv_rotater = _create_rotater(group, 2, method=_RotateMethod.ALL_TO_ALL)',
        'out = out - F.sigmoid(block_lse - lse) * (out - block_out)',
        'lse = lse - F.logsigmoid(lse - block_lse)',
        'raise RuntimeError("Load balancing requires `is_causal=True`.")',
    ):
        assert line in body, line
    # 私有的 _HeadTailLoadBalancer：16 个 token、4 张卡，和本页的头尾配对一样（每块 2 个 token）
    got = cp._HeadTailLoadBalancer(16, 4, 'cpu')._generate_indices().tolist()
    assert got == [np.concatenate(_positions(head_tail_layout(4), 2)).tolist()]
    assert not dist.is_initialized()
```

- [ ] **Step 2: 跑 pytest，确认失败**

Run: `npm run test:py -- solutions/distributed/test_context_parallel.py`
Expected：收集时报 `ModuleNotFoundError: No module named 'context_parallel'`（`1 error`）。

- [ ] **Step 3: 解法**

新建 `solutions/distributed/context_parallel.py`：

```python
"""上下文并行（context-parallel 的解法）：因果的 Ring Attention、两种切法和 Ulysses 的 all-to-all，NumPy。

N 张卡用长度为 N 的列表模拟，第 r 个元素是 GPU r 上的数组；ring 上的传递和 all-to-all 都在列表上做，Log 记下 ring 的每一块
（第几轮、哪张卡、手里的 K、V 来自哪张卡、query 块、key 块、种类）、每一次传递（第几轮、从、到、元素数）和每一次 all-to-all
每张卡发给别的卡的元素数。不起进程组、不开 socket。
序列切成 2N 块：contiguous_layout 让 GPU r 拿第 2r、2r + 1 块，head_tail_layout 让它拿第 r、2N − 1 − r 块（2407.21783 v3 §3.3.2）。
ring_attention 的第 j 轮（从 0 数）GPU r 手里是 GPU (r − j) mod N 的那几块 K、V，算完发给 GPU r + 1、收 GPU r − 1 的
（2310.01889 v4 §3），N 轮传 N − 1 次。key 块在 query 块前面的整块不用 mask，同一块的对角块按全局位置加因果 mask，
key 块在 query 块后面的整块被 mask 掉、不算；每一块算出归一化的输出和每行的 lse，按 lse 合并（和 flash-attention 页
split-KV 的合并是同一个式子）。每块 query 在第 0 轮先算到自己的对角块，所以它的第一块就是状态，用不到 (0, −inf) 这个单位元。
ulysses_all_to_all 把「每卡一段序列、全部 a 个 head」换成「每卡整条序列、a/N 个 head」，ulysses_all_to_all_inverse 换回来；
ulysses_attention 在两次之间各算各的 head（2309.14509 v2 §3.1）。GQA 时 K、V 只有 a_kv 个 head：a_kv 是 N 的倍数就照样切，
N 是 a_kv 的倍数就先把每个 K、V 的 head 复制 N/a_kv 份再换（本页推的），别的情况不收。
figure_* 是图的孪生，和 src/lib/cp-ring.ts 的读数逐个对上，守卫和错误信息一样。
"""
import decimal
import math
import numbers

import numpy as np


def _num(x):
    """和 TypeScript 的 number 对应：int、float 都算，bool 不算（NumPy 的 bool 也不是 numbers.Real）"""
    return isinstance(x, numbers.Real) and not isinstance(x, bool)


def _js(x):
    """按 TypeScript 的 String(x) 打印（NaN、Infinity、2 而不是 2.0、true、字符串原样），错误信息和 src/lib/cp-ring.ts 的一样"""
    if isinstance(x, (bool, np.bool_)):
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


def _check_gpus(n):
    if not (_int(n) and n > 0):
        raise ValueError(f'the GPU count must be a positive integer, got {_js(n)}')


def _check_chunks(layout):
    """每张卡的块数一样（不是 0 块），所有的块合起来正好是 0 到 2N − 1 这样的连续编号、每块只在一张卡上"""
    ok = isinstance(layout, (list, tuple)) and len(layout) > 0 and all(isinstance(cs, (list, tuple)) for cs in layout)
    if ok:
        flat = [c for cs in layout for c in cs]
        ok = len(layout[0]) > 0 and all(len(cs) == len(layout[0]) for cs in layout)
        ok = ok and all(_int(c) for c in flat) and sorted(flat) == list(range(len(flat)))
    if not ok:
        raise ValueError(f'the layout must give every GPU the same number of chunks and each chunk to exactly one GPU, got {layout!r}')
    return len(layout), len(layout) * len(layout[0])


def _check_qkv(q, k, v):
    arrays = isinstance(q, np.ndarray) and isinstance(k, np.ndarray) and isinstance(v, np.ndarray)
    if not (arrays and q.ndim >= 2 and q.shape == k.shape and v.shape[:-1] == q.shape[:-1]):
        raise ValueError('q, k and v must be arrays shaped (..., s, d), (..., s, d) and (..., s, d_v)')
    if not all(np.all(np.isfinite(x)) for x in (q, k, v)):
        raise ValueError('q, k and v must be finite')


def _check_ring(q, k, v, layout):
    n, chunks = _check_chunks(layout)
    _check_qkv(q, k, v)
    c = q.shape[-2] // chunks
    if c * chunks != q.shape[-2]:
        raise ValueError(f'the sequence length {q.shape[-2]} must be divisible by the {chunks} chunks')
    return n, c


def _check_heads(a, n):
    if a % n:
        raise ValueError(f'the head count must be divisible by the GPU count, got {a} heads on {int(n)} GPUs')


def _check_seq(s, n):
    if s % n:
        raise ValueError(f'the sequence length must be divisible by the GPU count, got {s} on {int(n)} GPUs')


class Log:
    """ring 的每一块 (j, r, src, q 块, k 块, 种类)、每一次传递 (j, 从, 到, 元素数)，每一次 all-to-all 每张卡发给别的卡的元素数"""

    def __init__(self):
        self.blocks = []
        self.sends = []
        self.a2a = []


def attention(q, k, v, causal=True):
    """不切的 softmax attention（每个 head 各算各的），返回输出和每行的 lse；causal 时第 i 个 query 只看前 i + 1 个 key"""
    _check_qkv(q, k, v)
    pos = np.arange(q.shape[-2])
    return block_attention(q, k, v, pos, pos) if causal else block_attention(q, k, v)


# @region:main
def contiguous_layout(n):
    # @step:1 序列切成 2n 块；按顺序切时 GPU r 拿第 2r、2r + 1 块，头尾配对时拿第 r 块和第 2n − 1 − r 块
    _check_gpus(n)
    return [[2 * r, 2 * r + 1] for r in range(n)]


def head_tail_layout(n):
    _check_gpus(n)
    return [[r, 2 * n - 1 - r] for r in range(n)]


def block_attention(q, k, v, q_pos=None, k_pos=None):
    # @step:2 一块 query 对一块 key，给了全局位置就加因果 mask（key 的位置不超过 query 的才看得见）
    s = q @ k.swapaxes(-1, -2) / math.sqrt(q.shape[-1])
    if q_pos is not None:
        s = np.where(k_pos[None, :] <= q_pos[:, None], s, -np.inf)
    m = s.max(axis=-1, keepdims=True)
    p = np.exp(s - m)
    l = p.sum(axis=-1, keepdims=True)
    # 返回归一化的输出和每行的 lse = m + log l
    return (p @ v) / l, (m + np.log(l))[..., 0]


def merge(o, lse, o_new, lse_new):
    # @step:3 两段按每行的 lse 合并，lse 取两段的 logsumexp，每段的权重 e^(lse_段 − lse) 按行加起来是 1
    out = np.logaddexp(lse, lse_new)
    w, w_new = np.exp(lse - out)[..., None], np.exp(lse_new - out)[..., None]
    return w * o + w_new * o_new, out


def block_kind(qc, kc, causal=True):
    # @step:4 第 qc 块 query 对第 kc 块 key，kc < qc 是整块，kc = qc 是对角块，kc > qc 整块被 mask 掉，不算
    if not causal or kc < qc:
        return 'full'
    return 'diag' if kc == qc else 'skip'


def ring_attention(q, k, v, layout, causal=True, log=None):
    n, c = _check_ring(q, k, v, layout)  # GPU 数，每块的 token 数
    log = Log() if log is None else log
    pos = [np.concatenate([np.arange(x * c, (x + 1) * c) for x in cs]) for cs in layout]
    # 每卡留着自己那几块的 Q；K、V 连同「来自哪张卡」一起在环上转
    kv = [(r, k[..., p, :], v[..., p, :]) for r, p in enumerate(pos)]
    numel = kv[0][1].size + kv[0][2].size
    state = [{} for _ in range(n)]
    for j in range(n):
        for r, (src, k_h, v_h) in enumerate(kv):
            # @step:5 第 j 轮 GPU r 手里是 GPU (r − j) mod n 的 K、V；算完的块按 lse 合并进这块 query 的状态
            for a, qc in enumerate(layout[r]):
                qp = pos[r][a * c:(a + 1) * c]
                for b, kc in enumerate(layout[src]):
                    kind = block_kind(qc, kc, causal)
                    log.blocks.append((j, r, src, qc, kc, kind))
                    if kind == 'skip':  # @hl:skip
                        continue
                    kb = slice(b * c, (b + 1) * c)
                    args = (q[..., qp, :], k_h[..., kb, :], v_h[..., kb, :])
                    if kind == 'full':
                        o_b, l_b = block_attention(*args)  # @hl:full
                    else:
                        o_b, l_b = block_attention(*args, qp, pos[src][kb])  # @hl:diag
                    st = state[r].get(qc)
                    state[r][qc] = (o_b, l_b) if st is None else merge(*st, o_b, l_b)
        if j < n - 1:
            # @step:6 算完把手里的 K、V 发给下一张卡、收上一张卡的；n 轮只传 n − 1 次
            log.sends += [(j, r, (r + 1) % n, numel) for r in range(n)]
            kv = [kv[(r - 1) % n] for r in range(n)]  # @hl:ring
    # 每卡按自己那几块的顺序把输出和 lse 拼起来
    outs = [np.concatenate([state[r][x][0] for x in layout[r]], -2) for r in range(n)]
    lses = [np.concatenate([state[r][x][1] for x in layout[r]], -1) for r in range(n)]
    return outs, lses


def ulysses_all_to_all(shards, log=None):
    # @step:7 Ulysses 把每卡一段序列、全部 a 个 head 换成每卡整条序列、a/n 个 head，GPU r 把第 i 组 head 发给 GPU i
    n, a = _check_shards(shards)
    _check_heads(a, n)
    g = a // n
    recv = all_to_all([[x[i * g:(i + 1) * g] for i in range(n)] for x in shards], log)
    # GPU i 收到的 n 段按序列的顺序拼起来
    return [np.concatenate(parts, axis=1) for parts in recv]


def ulysses_all_to_all_inverse(parts, log=None):
    # 反过来：每卡整条序列、a/n 个 head → 每卡一段序列、全部 head
    n, _ = _check_shards(parts)
    s = parts[0].shape[1]
    _check_seq(s, n)
    c = s // n
    recv = all_to_all([[x[:, r * c:(r + 1) * c] for r in range(n)] for x in parts], log)
    return [np.concatenate(p, axis=0) for p in recv]
# @endregion


def _check_shards(xs):
    ok = isinstance(xs, (list, tuple)) and len(xs) > 0 and all(isinstance(x, np.ndarray) and x.ndim == 3 for x in xs)
    if not (ok and all(x.shape == xs[0].shape for x in xs) and all(np.all(np.isfinite(x)) for x in xs)):
        raise ValueError('needs a non-empty list of finite arrays shaped (heads, sequence, d), the same on every GPU')
    return len(xs), xs[0].shape[0]


def all_to_all(send, log=None):
    """send[r][i] 是 GPU r 发给 GPU i 的数组；返回 recv，recv[i][r] 是 GPU i 从 GPU r 收到的（拷贝）。发给自己的不过网络，不记"""
    n = len(send)
    if log is not None:
        log.a2a.append([sum(send[r][i].size for i in range(n) if i != r) for r in range(n)])
    return [[send[r][i].copy() for r in range(n)] for i in range(n)]


def unshard(parts, layout, axis=-2):
    """每卡一段（按 layout 的块）拼回原来的顺序，和 torch 的 context_parallel_unshard 做的事一样"""
    _n, chunks = _check_chunks(layout)
    c = parts[0].shape[axis] // len(layout[0])
    pieces = {}
    for cs, x in zip(layout, parts):
        for a, ch in enumerate(cs):
            pieces[ch] = np.take(x, np.arange(a * c, (a + 1) * c), axis=axis)
    return np.concatenate([pieces[ch] for ch in range(chunks)], axis=axis)


def ulysses_attention(q, k, v, n, causal=True, log=None):
    """q 是 (a, s, d)，k、v 是 (a_kv, s, d)；按序列等分成 n 段放在 n 张卡上，前后各一次 all-to-all，返回每卡那段序列的输出"""
    _check_gpus(n)
    arrays = all(isinstance(x, np.ndarray) and x.ndim == 3 for x in (q, k, v))
    if not (arrays and k.shape[1:] == q.shape[1:] and v.shape[:2] == k.shape[:2]):
        raise ValueError('q must be (a, s, d), k (a_kv, s, d) and v (a_kv, s, d_v)')
    if not all(np.all(np.isfinite(x)) for x in (q, k, v)):
        raise ValueError('q, k and v must be finite')
    a, a_kv = q.shape[0], k.shape[0]
    _check_heads(a, n)
    if a % a_kv:
        raise ValueError(f'the query heads must be a multiple of the KV heads, got {a} and {a_kv}')
    if a_kv % n and n % a_kv:
        raise ValueError(f'the KV heads and the GPU count must divide one another, got {a_kv} KV heads on {int(n)} GPUs')
    if a_kv % n:
        # GQA、MQA：K、V 的 head 不够分，每个复制 n/a_kv 份，GPU i 拿到它那几个 query head 要用的那一个（本页推的）
        k, v = np.repeat(k, n // a_kv, axis=0), np.repeat(v, n // a_kv, axis=0)
    s = q.shape[1]
    _check_seq(s, n)
    c = s // n
    seq = lambda x: [x[:, r * c:(r + 1) * c] for r in range(int(n))]
    qs, ks, vs = (ulysses_all_to_all(seq(x), log) for x in (q, k, v))
    group = q.shape[0] // k.shape[0]  # 每个 K、V 的 head 配几个 query head
    outs = [attention(qi, np.repeat(ki, group, axis=0), np.repeat(vi, group, axis=0), causal)[0] for qi, ki, vi in zip(qs, ks, vs)]
    return ulysses_all_to_all_inverse(outs, log)


def causal_pairs(layout, c):
    """每卡要算的 (query, key) 对数：第 p 个 token 看前 p + 1 个；每块 c 个 token"""
    _check_chunks(layout)
    if not (_int(c) and c > 0):
        raise ValueError(f'the chunk size must be a positive integer, got {_js(c)}')
    c = int(c)
    return [sum(c * (x * c + 1) + c * (c - 1) // 2 for x in cs) for cs in layout]


def ring_kv_elements(s, h_kv, n):
    """ring 上每张卡一层的前向一共发出的 K、V 元素数：n − 1 次，每次 K、V 各 s/n 个 token × h_kv"""
    _check_gpus(n)
    return 2 * (n - 1) * s * h_kv / n


def ulysses_elements(s, h, h_kv, n):
    """Ulysses 每张卡一层的前向发出的元素数：Q、K、V、输出各一次 all-to-all，每次留下自己那 1/n，发出 (n − 1)/n"""
    _check_gpus(n)
    return (n - 1) / n * s / n * (2 * h + 2 * h_kv)


def overlap_block(flops, bandwidth):
    """2310.01889 v4 §3：一块 c 个 token 的计算 4dc²/F 不短于传 K、V 的 4cd/B，就是 c ≥ F/B（F 按 FLOP/s，B 按字节/s，bf16）"""
    if not (_num(flops) and flops > 0 and _num(bandwidth) and bandwidth > 0):
        raise ValueError(f'FLOPS and bandwidth must be positive, got {_js(flops)} and {_js(bandwidth)}')
    return flops / bandwidth


# 图的设定：和 src/lib/cp-ring.ts 一样
FIG_N = 4
FIG_LAYOUTS = ('contig', 'headtail')
FIG_KINDS = ('full', 'diag', 'skip')
FIG_STEP_COUNT = FIG_N + 1


def _fig_index(what, x, hi):
    if not (_int(x) and 0 <= x <= hi):
        raise ValueError(f'{what} is an integer in [0, {hi}], got {_js(x)}')
    return int(x)


def _fig_layout(layout):
    if layout not in FIG_LAYOUTS:
        raise ValueError(f'the layout is contig or headtail, got {_js(layout)}')


def figure_chunks(layout, r, n=FIG_N):
    """crChunks 的孪生"""
    _check_gpus(n)
    _fig_layout(layout)
    r = _fig_index('the GPU index', r, n - 1)
    return [2 * r, 2 * r + 1] if layout == 'contig' else [r, 2 * int(n) - 1 - r]


def figure_owner(layout, c, n=FIG_N):
    """crOwner 的孪生"""
    _check_gpus(n)
    _fig_layout(layout)
    c = _fig_index('the chunk index', c, 2 * n - 1)
    if layout == 'contig':
        return c // 2
    return c if c < n else 2 * int(n) - 1 - c


def figure_kind(q, k, n=FIG_N):
    """crKind 的孪生"""
    _check_gpus(n)
    q = _fig_index('the query chunk', q, 2 * n - 1)
    k = _fig_index('the key chunk', k, 2 * n - 1)
    return 'full' if k < q else 'diag' if k == q else 'skip'


def figure_src(r, j, n=FIG_N):
    """crSrc 的孪生"""
    _check_gpus(n)
    r = _fig_index('the GPU index', r, n - 1)
    j = _fig_index('the round', j, n - 1)
    return (r - j + int(n)) % int(n)


def figure_round(layout, r, j, n=FIG_N):
    """crRound 的孪生"""
    ks = figure_chunks(layout, figure_src(r, j, n), n)
    out = {'full': 0, 'diag': 0, 'skip': 0}
    for q in figure_chunks(layout, r, n):
        for k in ks:
            out[figure_kind(q, k, n)] += 1
    return out


def figure_cum(layout, r, j, n=FIG_N):
    """crCum 的孪生"""
    _check_gpus(n)
    j = _fig_index('the round', j, n - 1)
    out = {'full': 0, 'diag': 0, 'skip': 0}
    for i in range(j + 1):
        for kind, x in figure_round(layout, r, i, n).items():
            out[kind] += x
    return out


def figure_work(c):
    """crWork 的孪生：整块记 1，对角块记 1/2（本页的规则）"""
    return c['full'] + c['diag'] / 2


def figure_time(layout, j, n=FIG_N):
    """crTime 的孪生：每轮取各卡计算量的最大值，加起来"""
    _check_gpus(n)
    j = _fig_index('the round', j, n - 1)
    return sum(max(figure_work(figure_round(layout, r, i, n)) for r in range(int(n))) for i in range(j + 1))


def _fig_step(step):
    if not (_int(step) and 0 <= step < FIG_STEP_COUNT):
        raise ValueError(f'the step is an integer in [0, {FIG_STEP_COUNT - 1}], got {_js(step)}')
    return int(step)


def figure_state(layout, q, k, step):
    """crState 的孪生：第 0 步是 all；之后是本轮的 now、之前轮的 done、之后轮的 todo"""
    step = _fig_step(step)
    g, o = figure_owner(layout, q), figure_owner(layout, k)
    if step == 0:
        return 'all'
    held, j = (g - o + FIG_N) % FIG_N, step - 1
    return 'now' if held == j else 'done' if held < j else 'todo'


def figure_list(xs):
    """crList 的孪生：每卡一个数用「 / 」连起来，只收非空的非负安全整数"""
    if not (len(xs) > 0 and all(_int(x) and 0 <= x <= 2 ** 53 - 1 for x in xs)):
        raise ValueError(f'the counts are non-negative safe integers, got {", ".join(_js(x) for x in xs)}')
    return ' / '.join(_js(x) for x in xs)


def figure_readouts(step):
    """crReadouts 的孪生：第 0 步是一共要算的，之后是本轮的和到这一轮累计的；c 是按顺序切，h 是头尾配对"""
    step = _fig_step(step)
    j = FIG_N - 1 if step == 0 else step - 1
    gpus = range(FIG_N)
    cc = [figure_cum('contig', r, j) for r in gpus]
    ch = [figure_cum('headtail', r, j) for r in gpus]
    out = {
        'full-c-sum': figure_list([c['full'] for c in cc]),
        'full-h-sum': figure_list([c['full'] for c in ch]),
        'diag-c-sum': figure_list([c['diag'] for c in cc]),
        'diag-h-sum': figure_list([c['diag'] for c in ch]),
        'work-c': figure_list([figure_work(c) for c in cc]),
        'work-h': figure_list([figure_work(c) for c in ch]),
        'time-c': _js(figure_time('contig', j)),
        'time-h': _js(figure_time('headtail', j)),
    }
    if step == 0:
        out['skip-c-sum'] = figure_list([c['skip'] for c in cc])
        out['skip-h-sum'] = figure_list([c['skip'] for c in ch])
        return out
    nc = [figure_round('contig', r, j) for r in gpus]
    nh = [figure_round('headtail', r, j) for r in gpus]
    return {
        'src': figure_list([figure_src(r, j) for r in gpus]),
        'full-c': figure_list([c['full'] for c in nc]),
        'full-h': figure_list([c['full'] for c in nh]),
        'diag-c': figure_list([c['diag'] for c in nc]),
        'diag-h': figure_list([c['diag'] for c in nh]),
        'skip-c': figure_list([c['skip'] for c in nc]),
        'skip-h': figure_list([c['skip'] for c in nh]),
        **out,
    }
```

解法只用 NumPy 和标准库，在列表上模拟 $N$ 张卡：`ring_attention` 每卡留着自己那几块的 Q，K、V 连同「来自哪张卡」一起在环上转，第 $j$ 轮 GPU $r$ 手里是 GPU $(r - j) \bmod N$ 的，算完发给 $r + 1$，$N$ 轮传 $N - 1$ 次；key 块在 query 块后面的整块不算（它每行都看不见 key，算出来是 0/0，两块这样的按 lse 合并是 nan），对角块按全局位置加 mask。GQA、MQA 时复制 K、V 的 head 是本页推的。测试里 `torch` 只用来读 2.12.0 和 2.15.0 的 `context_parallel` 的默认值和源码里的几行（`inspect`），调一次私有的 `_HeadTailLoadBalancer(16, 4, 'cpu')._generate_indices()`，再用 `torch.sigmoid`、`logsigmoid` 算一遍 `_SDPAMerger` 的合并；不起进程组，不开 socket，前后 `torch.distributed.is_initialized()` 都是 `False`。2.15.0 的 `context_parallel` 在上下文里按有没有 load balancer 改写 `enable_load_balance`，本页不讲这一点，测试也不碰。

- [ ] **Step 4: 跑 pytest，确认通过**

Run: `npm run test:py -- solutions/distributed/test_context_parallel.py`，再用 `/private/tmp/p8d-t215/bin/python -m pytest solutions/distributed/test_context_parallel.py` 跑一次（没有这个 venv 就跳过）
Expected：两次都是 `25 passed`（`torch` 2.12.0、numpy 2.4.6 和 `torch` 2.15.0、numpy 2.5.5）。跑完 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/distributed/test_context_parallel.py -o addopts= -q`，再用 `/private/tmp/p8d-t215/bin/python -m pytest solutions/distributed/test_context_parallel.py -o addopts= -q` 跑一次，看到失败后恢复（先 `cp solutions/distributed/context_parallel.py .superpowers/sdd/15b-logs/bak/context_parallel.py.bak`，看完 `cp` 回来，再 `cmp`；每次跑之前清掉 `__pycache__`）。都改 `solutions/distributed/context_parallel.py`，两个 Python 上失败的个数一样：

`solutions/distributed/context_parallel.py`：

1. `return [[2 * r, 2 * r + 1] for r in range(n)]` 改成 `return [[r, 2 * n - 1 - r] for r in range(n)]`（按顺序切写成头尾配对）：`3 failed`
2. `    _check_gpus(n)\n    return [[r, 2 * n - 1 - r] for r in range(n)]` 改成 `    _check_gpus(n)\n    return [[2 * r, 2 * r + 1] for r in range(n)]`（头尾配对写成按顺序切（两个合起来是对调））：`4 failed`
3. `    _check_gpus(n)\n    return [[r, 2 * n - 1 - r] for r in range(n)]` 改成 `    _check_gpus(n)\n    return [[r, 2 * n - 2 - r] for r in range(n)]`（头尾配对差 1）：`7 failed`
4. `s = q @ k.swapaxes(-1, -2) / math.sqrt(q.shape[-1])` 改成 `s = q @ k.swapaxes(-1, -2)`（不除以 √d）：`2 failed`
5. `np.where(k_pos[None, :] <= q_pos[:, None], s, -np.inf)` 改成 `np.where(k_pos[None, :] >= q_pos[:, None], s, -np.inf)`（mask 放在对角线的另一边）：`4 failed`
6. `np.where(k_pos[None, :] <= q_pos[:, None], s, -np.inf)` 改成 `np.where(k_pos[None, :] < q_pos[:, None], s, -np.inf)`（对角线上的分数也遮掉）：`14 failed`
7. `    m = s.max(axis=-1, keepdims=True)\n` 改成 `    m = 0 * s.max(axis=-1, keepdims=True)\n`（不减每行的最大值（分数大时溢出））：`2 failed`
8. `return (p @ v) / l, (m + np.log(l))[..., 0]` 改成 `return (p @ v) / l, np.log(l)[..., 0]`（lse 少了 m）：`4 failed`
9. `return (p @ v) / l, (m + np.log(l))[..., 0]` 改成 `return p @ v, (m + np.log(l))[..., 0]`（输出不归一化）：`4 failed`
10. `out = np.logaddexp(lse, lse_new)` 改成 `out = np.maximum(lse, lse_new)`（合并时只取一边的 lse）：`4 failed`
11. `w, w_new = np.exp(lse - out)[..., None], np.exp(lse_new - out)[..., None]` 改成 `w, w_new = 0.5 + 0 * out[..., None], 0.5 + 0 * out[..., None]`（不按 lse 重新加权（两段平均））：`5 failed`
12. `w, w_new = np.exp(lse - out)[..., None], np.exp(lse_new - out)[..., None]` 改成 `w, w_new = np.exp(lse - out)[..., None], np.exp(lse - out)[..., None]`（两段的权重都按旧的一段算）：`5 failed`
13. `return w * o + w_new * o_new, out` 改成 `return w * o + w_new * o_new, lse`（合并后 lse 不更新）：`4 failed`
14. `if not causal or kc < qc:` 改成 `if not causal or kc <= qc:`（对角块当整块）：`4 failed`
15. `return 'diag' if kc == qc else 'skip'` 改成 `return 'diag' if kc == qc else 'full'`（上三角的块也算）：`5 failed`
16. `if not causal or kc < qc:` 改成 `if kc < qc:`（不加 mask 时也按因果分块）：`3 failed`
17. `pos = [np.concatenate([np.arange(x * c, (x + 1) * c) for x in cs]) for cs in layout]` 改成 `pos = [np.arange(r * 2 * c, (r + 1) * 2 * c) for r, cs in enumerate(layout)]`（全局位置不看切法）：`1 failed`
18. `kv = [kv[(r - 1) % n] for r in range(n)]  # @hl:ring` 改成 `kv = [kv[(r + 1) % n] for r in range(n)]  # @hl:ring`（ring 的方向反了（收下一张卡的））：`1 failed`
19. `        if j < n - 1:\n` 改成 `        if j < n - 2:\n`（少传一次）：`3 failed`
20. `    for j in range(n):\n        for r, (src, k_h, v_h) in enumerate(kv):` 改成 `    for j in range(n - 1):\n        for r, (src, k_h, v_h) in enumerate(kv):`（少算一轮）：`4 failed`
21. `log.sends += [(j, r, (r + 1) % n, numel) for r in range(n)]` 改成 `log.sends += [(j, r, (r - 1) % n, numel) for r in range(n)]`（记录里发给上一张卡）：`1 failed`
22. `numel = kv[0][1].size + kv[0][2].size` 改成 `numel = kv[0][1].size`（发出的元素只算 K）：`1 failed`
23. `if kind == 'skip':  # @hl:skip` 改成 `if kind == 'skip' and j > 0:  # @hl:skip`（第 1 轮以后上三角的块也算（0/0））：`5 failed`
24. `o_b, l_b = block_attention(*args, qp, pos[src][kb])  # @hl:diag` 改成 `o_b, l_b = block_attention(*args)  # @hl:diag`（对角块不加 mask）：`2 failed`
25. `state[r][qc] = (o_b, l_b) if st is None else merge(*st, o_b, l_b)` 改成 `state[r][qc] = (o_b, l_b)`（不合并，留最后一块）：`3 failed`
26. `log.blocks.append((j, r, src, qc, kc, kind))` 改成 `log.blocks.append((j, r, r, qc, kc, kind))`（记录里的来源写成自己）：`1 failed`
27. `outs = [np.concatenate([state[r][x][0] for x in layout[r]], -2) for r in range(n)]` 改成 `outs = [np.concatenate([state[r][x][0] for x in layout[r][::-1]], -2) for r in range(n)]`（输出按块的倒序拼）：`3 failed`
28. `kv = [(r, k[..., p, :], v[..., p, :]) for r, p in enumerate(pos)]` 改成 `kv = [(r, k[..., p, :], k[..., p, :]) for r, p in enumerate(pos)]`（V 换成 K）：`3 failed`
29. `    numel = kv[0][1].size + kv[0][2].size\n` 改成 `    numel = kv[0][1].size + kv[0][2].size\n    k[..., 0, :] = 0\n`（改了调用者的 k（K、V 已经拷出来，结果不变））：`2 failed`
30. `recv = all_to_all([[x[i * g:(i + 1) * g] for i in range(n)] for x in shards], log)` 改成 `recv = all_to_all([[x[i::n] for i in range(n)] for x in shards], log)`（head 按模 n 分组）：`7 failed`
31. `return [np.concatenate(parts, axis=1) for parts in recv]` 改成 `return [np.concatenate(parts, axis=0) for parts in recv]`（Ulysses 换反了方向（拼成 head））：`10 failed`
32. `    n, a = _check_shards(shards)\n    _check_heads(a, n)\n` 改成 `    n, a = _check_shards(shards)\n`（all-to-all 不检查 head 数）：`1 failed`
33. `return [np.concatenate(p, axis=0) for p in recv]` 改成 `return [np.concatenate(p, axis=1) for p in recv]`（反向的 all-to-all 拼错了轴）：`9 failed`
34. `    s = parts[0].shape[1]\n    _check_seq(s, n)\n` 改成 `    s = parts[0].shape[1]\n`（反向不检查序列长度）：`1 failed`
35. `    if not (_int(n) and n > 0):` 改成 `    if not (_num(n) and n > 0):`（卡数收小数）：`3 failed`
36. `    if not (_int(n) and n > 0):` 改成 `    if not (_int(n) and n >= 0):`（卡数收 0）：`3 failed`
37. `return isinstance(x, numbers.Real) and not isinstance(x, bool)` 改成 `return isinstance(x, numbers.Real)`（bool 当数）：`4 failed`
38. `return _num(x) and math.isfinite(x) and x == int(x)` 改成 `return _num(x) and (not math.isfinite(x) or x == int(x))`（无穷大当整数）：`3 failed`
39. `ok = len(layout[0]) > 0 and all(len(cs) == len(layout[0]) for cs in layout)` 改成 `ok = all(len(cs) == len(layout[0]) for cs in layout)`（每卡 0 块也收）：`1 failed`
40. `ok = ok and all(_int(c) for c in flat) and sorted(flat) == list(range(len(flat)))` 改成 `ok = ok and all(_int(c) for c in flat)`（重复或缺号的块也收）：`1 failed`
41. `ok = len(layout[0]) > 0 and all(len(cs) == len(layout[0]) for cs in layout)` 改成 `ok = len(layout[0]) > 0`（每卡块数不一样也收）：`1 failed`
42. `q.ndim >= 2 and q.shape == k.shape and v.shape[:-1] == q.shape[:-1]` 改成 `q.ndim >= 2 and v.shape[:-1] == q.shape[:-1]`（q、k 形状不一样也收）：`1 failed`
43. `    if not all(np.all(np.isfinite(x)) for x in (q, k, v)):\n        raise ValueError('q, k and v must be finite')\n\n\ndef _check_ring` 改成 `    if False:\n        raise ValueError('q, k and v must be finite')\n\n\ndef _check_ring`（不检查有限）：`1 failed`
44. `if c * chunks != q.shape[-2]:` 改成 `if c * chunks > q.shape[-2]:`（序列长度不能整除块数也收）：`1 failed`
45. `    if a % n:\n        raise ValueError(f'the head count` 改成 `    if a < n:\n        raise ValueError(f'the head count`（head 数不整除卡数也收）：`2 failed`
46. `    if s % n:\n        raise ValueError(f'the sequence length must be divisible by the GPU count` 改成 `    if s < n:\n        raise ValueError(f'the sequence length must be divisible by the GPU count`（序列长度不整除卡数也收）：`2 failed`
47. `if not (ok and all(x.shape == xs[0].shape for x in xs) and all(np.all(np.isfinite(x)) for x in xs)):` 改成 `if not (ok and all(np.all(np.isfinite(x)) for x in xs)):`（每卡形状不一样也收）：`1 failed`
48. `if not (ok and all(x.shape == xs[0].shape for x in xs) and all(np.all(np.isfinite(x)) for x in xs)):` 改成 `if not (ok and all(x.shape == xs[0].shape for x in xs)):`（nan 也收）：`1 failed`
49. `return [[send[r][i].copy() for r in range(n)] for i in range(n)]` 改成 `return [[send[r][i] for r in range(n)] for i in range(n)]`（收到的不拷贝（和发出的共用内存））：`1 failed`
50. `log.a2a.append([sum(send[r][i].size for i in range(n) if i != r) for r in range(n)])` 改成 `log.a2a.append([sum(send[r][i].size for i in range(n)) for r in range(n)])`（发给自己的也算进通信量）：`10 failed`
51. `    if a % a_kv:\n` 改成 `    if False:\n`（query head 不是 KV head 的倍数也收）：`1 failed`
52. `    if a_kv % n and n % a_kv:\n` 改成 `    if False:\n`（KV head 和卡数互不整除也收）：`1 failed`
53. `k, v = np.repeat(k, n // a_kv, axis=0), np.repeat(v, n // a_kv, axis=0)` 改成 `k, v = np.tile(k, (n // a_kv, 1, 1)), np.tile(v, (n // a_kv, 1, 1))`（复制 KV head 的顺序错了）：`2 failed`
54. `    return ulysses_all_to_all_inverse(outs, log)\n` 改成 `    q[...] = 0\n    return ulysses_all_to_all_inverse(outs, log)\n`（改了调用者的 q）：`1 failed`
55. `c * (x * c + 1) + c * (c - 1) // 2` 改成 `c * (x * c + 1) + c * (c + 1) // 2`（每块多数 c 个对）：`2 failed`
56. `    if not (_int(c) and c > 0):\n        raise ValueError(f'the chunk size` 改成 `    if not (c > 0):\n        raise ValueError(f'the chunk size`（块大小收小数）：`1 failed`
57. `return 2 * (n - 1) * s * h_kv / n` 改成 `return 2 * n * s * h_kv / n`（ring 多传一次）：`2 failed`
58. `return (n - 1) / n * s / n * (2 * h + 2 * h_kv)` 改成 `return (n - 1) / n * s / n * (3 * h + h_kv)`（Ulysses 把 K、V 当成 Q 的宽度）：`5 failed`
59. `return flops / bandwidth` 改成 `return 6 * flops / bandwidth`（块大小乘了 6（那是序列长度））：`1 failed`
60. `if not (_num(flops) and flops > 0 and _num(bandwidth) and bandwidth > 0):` 改成 `if not (_num(flops) and flops > 0 and _num(bandwidth)):`（带宽收 0）：`1 failed`
61. `FIG_N = 4\n` 改成 `FIG_N = 5\n`（图的卡数和 TypeScript 不一样）：`2 failed`
62. `return [2 * r, 2 * r + 1] if layout == 'contig' else [r, 2 * int(n) - 1 - r]` 改成 `return [2 * r, 2 * r + 1] if layout == 'contig' else [r, 2 * int(n) - r]`（孪生的头尾配对差 1）：`4 failed`
63. `return c if c < n else 2 * int(n) - 1 - c` 改成 `return c if c < n else c - int(n)`（孪生的后半段归错卡）：`2 failed`
64. `return 'full' if k < q else 'diag' if k == q else 'skip'` 改成 `return 'full' if k <= q else 'skip'`（孪生把对角块当整块）：`4 failed`
65. `return (r - j + int(n)) % int(n)` 改成 `return (r + j) % int(n)`（孪生的 ring 方向反了）：`3 failed`
66. `return c['full'] + c['diag'] / 2` 改成 `return c['full'] + c['diag']`（孪生的对角块记 1）：`4 failed`
67. `    return sum(max(figure_work` 改成 `    return sum(min(figure_work`（孪生每轮取最闲的卡）：`4 failed`
68. `return 'now' if held == j else 'done' if held < j else 'todo'` 改成 `return 'now' if held == j else 'todo' if held < j else 'done'`（孪生的之前、之后对调）：`1 failed`
69. `all(_int(x) and 0 <= x <= 2 ** 53 - 1 for x in xs)` 改成 `all(_int(x) and 0 <= x for x in xs)`（孪生的列表收超过安全整数的数）：`1 failed`
70. `return ' / '.join(_js(x) for x in xs)` 改成 `return ', '.join(_js(x) for x in xs)`（孪生的分隔符不一样）：`2 failed`
71. `if not (_int(step) and 0 <= step < FIG_STEP_COUNT):` 改成 `if not (_int(step) and 0 <= step <= FIG_STEP_COUNT):`（孪生收第 5 步）：`1 failed`
72. `if not (_int(x) and 0 <= x <= hi):` 改成 `if not (_int(x) and 0 <= x < hi):`（孪生的下标上界少 1）：`4 failed`
73. `    if layout not in FIG_LAYOUTS:\n` 改成 `    if False:\n`（孪生不检查切法）：`1 failed`
74. `        'time-h': _js(figure_time('headtail', j)),` 改成 `        'time-h': _js(figure_time('contig', j)),`（孪生的头尾配对时间用了按顺序切的）：`2 failed`
75. `return 'true' if x else 'false'` 改成 `return 'True' if x else 'False'`（_js 打印 Python 的 True）：`1 failed`
76. `    if k <= n <= 21:` 改成 `    if k <= n <= 20:`（_js 的 1e21 边界错了）：`1 failed`
77. `    elif -6 < n <= 0:` 改成 `    elif -7 < n <= 0:`（_js 的 1e-7 边界错了）：`1 failed`
78. `return 'Infinity' if x > 0 else '-Infinity'` 改成 `return 'Infinity'`（_js 把 -Infinity 打成 Infinity）：`1 failed`

前几条是 brief 点名的几种错：切法（对调、头尾配对差 1）、不除以 $\sqrt d$、mask 放在对角线的另一边或遮掉对角线、不减每行的最大值、lse 少了最大值、输出不归一化、合并时只取一边的 lse 或不按 lse 重新加权、对角块当整块、上三角的块也算、ring 的方向反了、少传一次或少算一轮、不合并、输出按倒序拼、V 换成 K、改了调用者的输入、Ulysses 的 head 分组和方向错了、不检查 head 数；后面是守卫的两侧和错误信息、通信量和块数的式子、图的孪生的读数和守卫，`_js` 的写法。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/context-parallel.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'distributed/context-parallel/';
const FIG = 'figure.viz-stepper';
const CODE = 'figure.ac';
const TITLE = '「上下文并行：Ring Attention、Ulysses 与因果负载均衡」那一页';
const WINDOW = ['2612.04363', '2606.08476', '2609.33133', '2607.01817', '10.1007/s44443-026-00910-4'] as const;
const KINDS = ['full', 'diag', 'skip'] as const;
const LINES = {
  skip: "if kind == 'skip':",
  full: 'o_b, l_b = block_attention(*args)',
  diag: 'o_b, l_b = block_attention(*args, qp, pos[src][kb])',
  ring: 'kv = [kv[(r - 1) % n] for r in range(n)]',
} as const;
const TITLES = ['① 两种切法：每卡两块 query', '② 第 1 轮：先算自己的 K、V', '③ 第 2 轮：按顺序切时 GPU 0 空等', '④ 第 3 轮：空等的卡多了一张', '⑤ 第 4 轮：传了 3 次，算完'] as const;
/** 每一步的读数（和 src/lib/cp-ring.ts 的 crReadouts、单元测试的表一样） */
const READS: Record<string, string>[] = [
  { 'full-c-sum': '1 / 5 / 9 / 13', 'full-h-sum': '7 / 7 / 7 / 7', 'diag-c-sum': '2 / 2 / 2 / 2', 'diag-h-sum': '2 / 2 / 2 / 2', 'skip-c-sum': '13 / 9 / 5 / 1', 'skip-h-sum': '7 / 7 / 7 / 7', 'work-c': '2 / 6 / 10 / 14', 'work-h': '8 / 8 / 8 / 8', 'time-c': '14', 'time-h': '8' },
  { src: '0 / 1 / 2 / 3', 'full-c': '1 / 1 / 1 / 1', 'full-h': '1 / 1 / 1 / 1', 'diag-c': '2 / 2 / 2 / 2', 'diag-h': '2 / 2 / 2 / 2', 'skip-c': '1 / 1 / 1 / 1', 'skip-h': '1 / 1 / 1 / 1', 'full-c-sum': '1 / 1 / 1 / 1', 'full-h-sum': '1 / 1 / 1 / 1', 'work-c': '2 / 2 / 2 / 2', 'work-h': '2 / 2 / 2 / 2', 'time-c': '2', 'time-h': '2' },
  { src: '3 / 0 / 1 / 2', 'full-c': '0 / 4 / 4 / 4', 'full-h': '2 / 2 / 2 / 2', 'diag-c': '0 / 0 / 0 / 0', 'skip-c': '4 / 0 / 0 / 0', 'skip-h': '2 / 2 / 2 / 2', 'full-c-sum': '1 / 5 / 5 / 5', 'full-h-sum': '3 / 3 / 3 / 3', 'work-c': '2 / 6 / 6 / 6', 'work-h': '4 / 4 / 4 / 4', 'time-c': '6', 'time-h': '4' },
  { src: '2 / 3 / 0 / 1', 'full-c': '0 / 0 / 4 / 4', 'full-h': '2 / 2 / 2 / 2', 'skip-c': '4 / 4 / 0 / 0', 'skip-h': '2 / 2 / 2 / 2', 'full-c-sum': '1 / 5 / 9 / 9', 'full-h-sum': '5 / 5 / 5 / 5', 'work-c': '2 / 6 / 10 / 10', 'work-h': '6 / 6 / 6 / 6', 'time-c': '10', 'time-h': '6' },
  { src: '1 / 2 / 3 / 0', 'full-c': '0 / 0 / 0 / 4', 'full-h': '2 / 2 / 2 / 2', 'skip-c': '4 / 4 / 4 / 0', 'skip-h': '2 / 2 / 2 / 2', 'full-c-sum': '1 / 5 / 9 / 13', 'full-h-sum': '7 / 7 / 7 / 7', 'diag-c-sum': '2 / 2 / 2 / 2', 'work-c': '2 / 6 / 10 / 14', 'work-h': '8 / 8 / 8 / 8', 'time-c': '14', 'time-h': '8' },
];

/** KaTeX 的公式：按源码找 */
const tex = (loc: Locator, s: string) => expect(loc.locator('annotation[encoding="application/x-tex"]', { hasText: s }), s).not.toHaveCount(0);
/** 答案里加粗标题是 label 的那一条（正好一条） */
const item = async (q: Locator, label: string) => {
  const li = q.locator('.answer__body li').filter({ has: q.page().locator('strong', { hasText: new RegExp(`^${label.replace(/[?？()（）]/g, '\\$&')}$`) }) });
  await expect(li, label).toHaveCount(1);
  return li;
};
const has = async (loc: Locator, texts: readonly string[], maths: readonly string[] = []) => {
  for (const s of texts) await expect(loc, s).toContainText(s);
  for (const s of maths) await tex(loc, s);
};

/** 按按钮：触屏上点按 */
async function press(button: Locator, mobile: boolean) {
  if (mobile) await button.tap();
  else await button.click();
}

/** 从第 1 步往后走 n 步 */
async function stepTo(page: Page, n: number, mobile = false) {
  const fig = await hydrate(page, FIG);
  const next = fig.getByRole('button', { name: '下一步 →' });
  for (let i = 0; i < n; i++) await press(next, mobile);
  await expect(fig.locator('.viz-stepper__count')).toHaveText(`${n + 1} / 5`);
  return fig;
}

/** 指着一个接指针的形状里面的一点：先看 elementFromPoint 落在它自己身上，再悬停或点按 */
async function pointAt(page: Page, el: Locator, mobile: boolean, where: 'centre' | 'lower' | 'upper' = 'centre') {
  await el.evaluate((e) => e.scrollIntoView({ block: 'center' }));
  const xy = await el.evaluate((e, w) => {
    const r = e.getBoundingClientRect();
    const [fx, fy] = w === 'centre' ? [0.5, 0.5] : w === 'lower' ? [0.25, 0.75] : [0.75, 0.25];
    return { x: r.left + fx * r.width, y: r.top + fy * r.height };
  }, where);
  const own = await el.evaluate((e, p) => document.elementFromPoint(p.x, p.y) === e, xy);
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
  return own;
}

/** 画板里的字：都在画板里、互不相压，条右边的数不压在条上 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.crx svg').evaluate((svg: SVGSVGElement) => {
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
    for (const t of svg.querySelectorAll<SVGTextElement>('text.crx__val, text.crx__gpu')) {
      const b = t.getBBox();
      for (const r of svg.querySelectorAll<SVGGraphicsElement>('.crx__hit')) {
        const c = r.getBBox();
        if (b.x < c.x + c.width && c.x < b.x + b.width && b.y < c.y + c.height && c.y < b.y + b.height) out.push(`${t.textContent} 压住接指针的形状`);
      }
    }
    return out;
  });
}

test('the stepper walks the totals and the ring’s four rounds: counter, data-step, title, aria-label, cell states and every readout at every step', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  await expect(fig).toHaveAttribute('aria-label', '因果 Ring Attention：4 张卡、序列切成 8 块，按顺序切和头尾配对并排，一轮一轮看每卡算哪些块');
  const next = fig.getByRole('button', { name: '下一步 →' });
  for (let s = 0; s < 5; s++) {
    if (s > 0) await press(next, mobile);
    await expect(fig.locator('.viz-stepper__count'), `${s}`).toHaveText(`${s + 1} / 5`);
    await expect(fig.locator('.viz-stepper__title'), `${s}`).toHaveText(TITLES[s]);
    await expect(fig.locator('.crx'), `${s}`).toHaveAttribute('data-step', String(s));
    const rd = READS[s];
    await expect(fig.locator('.crx svg'), `${s}`).toHaveAttribute('aria-label', `Ring Attention 第 ${s + 1} 步，${TITLES[s]}；每卡累计的计算量，按顺序切 ${rd['work-c']}，头尾配对 ${rd['work-h']}`);
    for (const [k, v] of Object.entries(rd)) await expect(fig.locator(`[data-v="${k}"]`), `${s} ${k}`).toHaveText(v);
    // 每张网格 64 格：28 个整块、8 个对角块、28 个不用算的块
    await expect(fig.locator('.crx__cell--full'), `${s}`).toHaveCount(56);
    await expect(fig.locator('.crx__cell--diag'), `${s}`).toHaveCount(16);
    await expect(fig.locator('.crx__cell--skip'), `${s}`).toHaveCount(56);
    if (s === 0) {
      await expect(fig.locator('.crx__cell.crx__st--all')).toHaveCount(128);
      await expect(fig.locator('[data-v="src"]')).toHaveCount(0);
    } else {
      // 每轮每卡拿到一张卡的两块 K、V，对自己的两块 query：每张网格 16 格
      await expect(fig.locator('.crx__cell.crx__st--now'), `${s}`).toHaveCount(32);
      await expect(fig.locator('.crx__cell.crx__st--done'), `${s}`).toHaveCount(32 * (s - 1));
      await expect(fig.locator('.crx__cell.crx__st--todo'), `${s}`).toHaveCount(32 * (4 - s));
      // 本轮拿到但不用算的块（虚线框）：按顺序切 4、4、8、12，头尾配对 4、8、8、8
      await expect(fig.locator('.crx__cell--skip.crx__st--now'), `${s}`).toHaveCount([8, 12, 16, 20][s - 1]);
    }
  }
  await expect(next).toHaveAttribute('aria-disabled', 'true');
  expect(errors).toEqual([]);
});

test('each linked line of the code lights its kind of block in both grids and the bars, and its readout row', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const fig = await stepTo(page, 1, mobile);
  const code = page.locator(CODE);
  for (const key of ['full', 'diag', 'skip', 'ring'] as const) {
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(fig.locator(`.crx__row-read[data-hl="${key}"]`), key).toHaveAttribute('data-hl-on', '');
    if (key !== 'ring') await expect(fig.locator(`.crx__set--${key}`), key).toHaveAttribute('data-hl-on', '');
    // 一组形状（或没有）、一行读数和代码那一行
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(key === 'ring' ? 2 : 3);
    for (const p of ['g0', 'g1', 'g2', 'g3', 'now', 'done', 'todo']) await expect(fig.locator(`.crx__pair--${p}`), `${key} ${p}`).toHaveCSS('opacity', '0.25');
    for (const k of KINDS) await expect(fig.locator(`.crx__pair--${k}`), `${key} ${k}`).toHaveCSS('opacity', k === key ? '1' : '0.25');
    await expect(fig.locator('.crx__pair--held'), key).toHaveCSS('opacity', key === 'skip' ? '1' : '0.25');
  }
});

test('every kind of shape takes the pointer on its own visible extent and lights its set in --link-hl, in both themes; a second tap turns it off', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'strokeWidth' | 'strokeDasharray' | 'pointerEvents') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  for (const scheme of ['dark', 'light'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    await page.goto(URL);
    const fig = await stepTo(page, 1, mobile);
    const [accent, ok, latent, text, muted, hl] = await Promise.all(['--accent', '--ok', '--viz-latent', '--text', '--viz-muted', '--link-hl'].map((t) => tokenColor(page, t)));
    // 四张卡的颜色：格子、条和行号旁的色块
    for (const [g, c] of [[0, accent], [1, ok], [2, latent], [3, text]] as const) {
      expect(hl, `${scheme} g${g}`).not.toBe(c);
      for (const sel of [`.crx__cell--full.crx__g${g}`, `.crx__cell--diag.crx__g${g}`, `.crx__bar.crx__g${g}`, `.crx__chip.crx__g${g}`]) expect(await style(fig.locator(sel).first(), 'fill'), `${scheme} ${sel}`).toBe(c);
    }
    expect(await style(fig.locator('.crx__cell--skip').first(), 'fill'), scheme).toBe('none');
    expect(await style(fig.locator('.crx__cell--skip:not(.crx__st--now)').first(), 'stroke'), scheme).toBe(muted);
    expect(await style(fig.locator('.crx__cell--skip.crx__st--now').first(), 'strokeDasharray'), scheme).toBe('2px, 2px');
    // 看得见的形状和字不接指针，透明的形状接，而且不描边
    for (const sel of ['.crx__cell--full', '.crx__cell--diag', '.crx__cell--skip', '.crx__bar', '.crx__chip', '.crx__swatch', 'text.crx__num', 'text.crx__val', 'text.crx__name', 'text.crx__title']) expect(await style(fig.locator(sel).first(), 'pointerEvents'), sel).toBe('none');
    const hits = fig.locator('.crx__hit');
    await expect(hits).toHaveCount(56 + 8 + 16 + 8 + 56);
    for (const n of [0, 60, 100]) {
      expect(await style(hits.nth(n), 'pointerEvents'), `${n}`).toBe('all');
      expect(await style(hits.nth(n), 'strokeWidth'), `${n}`).toBe('0px');
    }
    const hit = (kind: string, n: number) => fig.locator(`.crx__set--${kind} .crx__hit`).nth(n);
    // 相邻两次指的 key 都不一样（触屏上再点一次同一个 key 会取消）：左边的整块、两张网格的对角块、虚线框、两种条、右边的整块
    const TARGETS = [
      ['full', hit('full', 0), 'centre'],
      ['diag', hit('diag', 0), 'lower'],
      ['skip', hit('skip', 0), 'centre'],
      ['full', hit('full', 63), 'centre'],
      ['diag', hit('diag', 23), 'centre'],
      ['skip', hit('skip', 55), 'centre'],
      ['diag', hit('diag', 15), 'lower'],
      ['full', hit('full', 28), 'centre'],
    ] as const;
    for (const [i, [kind, el, where]] of TARGETS.entries()) {
      const at = `${scheme} ${i} ${kind}`;
      expect(await pointAt(page, el, mobile, where), at).toBe(true);
      await expect(fig.locator(`.crx__set--${kind}`), at).toHaveAttribute('data-hl-on', '');
      await expect(fig.locator('.crx__set[data-hl-on]'), at).toHaveCount(1);
      await expect(fig.locator(`.crx__row-read[data-hl="${kind}"]`), at).toHaveAttribute('data-hl-on', '');
      await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`), at).toContainText(LINES[kind]);
      for (const sel of ['.crx__cell', ...(kind === 'skip' ? [] : ['.crx__bar'])]) {
        const lit = fig.locator(`.crx__set--${kind} ${sel}`).first();
        expect(await style(lit, 'stroke'), `${at} ${sel}`).toBe(hl);
        expect(await style(lit, 'strokeWidth'), `${at} ${sel}`).toBe('1.5px');
        expect(await style(lit, 'strokeDasharray'), `${at} ${sel}`).toBe('none');
      }
      expect(await style(el, 'strokeWidth'), at).toBe('0px');
    }
    // 对角块的右上半不接指针（那一半不算）
    const diag = hit('diag', 3);
    await diag.evaluate((e) => e.scrollIntoView({ block: 'center' }));
    const upper = await diag.evaluate((e) => {
      const r = e.getBoundingClientRect();
      return document.elementFromPoint(r.left + 0.85 * r.width, r.top + 0.15 * r.height)?.closest('.crx__set--diag') ?? null;
    });
    expect(upper, scheme).toBeNull();
    if (mobile) {
      // 再点一次同一个整块：全部取消
      expect(await pointAt(page, hit('full', 28), mobile), scheme).toBe(true);
      await expect(page.locator('[data-hl-on]'), scheme).toHaveCount(0);
    }
  }
});

test('the figure fits and no label leaves the board, covers another or sits on a shape at every step', async ({ page }) => {
  test.slow();
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  await expectFiguresFit(page);
  await expect(fig.locator('text.crx__title')).toHaveText(['按顺序切', '头尾配对', '每卡的计算量（整块记 1，对角块记 1/2）']);
  await expect(fig.locator('text.crx__name')).toHaveText(['GPU 0', 'GPU 1', 'GPU 2', 'GPU 3', '整块', '对角块', '不用算', '本轮在算', '之前的轮', '还没轮到', '拿到但不用算']);
  await expect(fig.locator('.crx__note')).toContainText('示意：4 张卡、序列切成 8 块，每格是一块 query 对一块 key 的分数');
  const next = fig.getByRole('button', { name: '下一步 →' });
  for (let s = 0; s < 5; s++) {
    if (s > 0) await next.click();
    await expect(fig.locator('.crx')).toHaveAttribute('data-step', String(s));
    expect(await stray(fig), `${s}`).toEqual([]);
    await expect(fig.locator('text.crx__val')).toHaveText(READS[s]['work-c'].split(' / ').concat(READS[s]['work-h'].split(' / ')));
  }
  await expectFiguresFit(page);
});

test('the code is the 手撕 of the page, the page has five questions, and every number in the answers is there, item by item', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/distributed/context_parallel.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def contiguous_layout(n):');
  for (const t of ['return [[r, 2 * n - 1 - r] for r in range(n)]', "return 'diag' if kc == qc else 'skip'", 'out = np.logaddexp(lse, lse_new)', 'return w * o + w_new * o_new, out', 'def ring_attention(q, k, v, layout, causal=True, log=None):', 'def ulysses_all_to_all(shards, log=None):', 'def ulysses_all_to_all_inverse(parts, log=None):'])
    await expect(code, t).toContainText(t);
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(8); // 7 个 @step，加上第 1 步之前的 def 一行
  expect(await code.locator('.ac__ln[data-hl]').evaluateAll((els) => els.map((el) => el.getAttribute('data-hl')))).toEqual(['skip', 'full', 'diag', 'ring']);
  for (const t of ['def figure_readouts', 'def _js', 'def _num', 'def _check_shards', 'def _check_heads', 'def _check_seq', 'def all_to_all', 'def ulysses_attention', 'def causal_pairs', 'def ring_kv_elements', 'def overlap_block', 'def attention(', 'class Log']) await expect(code, t).not.toContainText(t);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  for (const [type, n] of [['概念', 2], ['计算', 1], ['对比', 1], ['手撕', 1]] as const) await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  const q = (id: string) => page.locator(`#interview .qi[data-qid="cp-${id}"]`);

  const cmp = q('compare');
  await expect(cmp.locator('.qi__fig')).toHaveCount(1);
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  await has(await item(cmp, '在图上看。'), ['按顺序切每卡 1 / 5 / 9 / 13 个整块，头尾配对每卡 7 个，两种切法每卡都有 2 个对角块。', '依次是 0 / 1 / 2 / 3、3 / 0 / 1 / 2、2 / 3 / 0 / 1、1 / 2 / 3 / 0', '4 轮传 3 次', '拿到但不用算的是 4 / 0 / 0 / 0，第 4、5 步空等的卡多到 2 张、3 张', '按顺序切要 14 块的时间，头尾配对 8 块']);
  await has(await item(cmp, 'Megatron 的序列并行。'), ['（2205.05198 v1 §4.2.2）', '一层的前向 2 次 all-gather、2 次 reduce-scatter', '本页按张量并行那一页的式子取前向的一半'], ['4\\frac{t-1}{t}sh']);
  await has(await item(cmp, 'Ulysses。'), ['（2309.14509 v2 §3.1）', '论文 §3.2 说每条链路的量是', '（本页推的）', '正好是它的 1/8，论文说 Megatron 的是 P 倍'], ['a/N', '4sh/N', '4Nh/P', '4\\frac{N-1}{N^2}sh', 'N = t = 8', '3.5sh', '0.4375sh']);
  await has(await item(cmp, 'Ring Attention。'), ['（2310.01889 v4 §3、算法 1）', '论文附录的代码记的是还没归一化的分子、分母和每行的最大值', '和 all-gather K、V 一样多'], ['2\\frac{N-1}{N}sh_{kv}', '1.75sh']);
  await has(await item(cmp, '怎么组合。'), ['2405.07719 v5 §3 把卡排成二维', 'Ulysses 是 8 次 all-to-all', 'Ring 是点对点的 4 份', '6 次 all-gather 和 4 次 reduce-scatter，共 10 份', '（2407.21783 v3 §3.3.2，见计算题）'], ['8/N']);

  const rm = q('ring-merge');
  await has(await item(rm, '合并。'), ['split-KV 的合并是同一个式子', 'torch 2.12.0 和 2.15.0', '代数上一样（本页推的，测试按数核对）'], ['\\mathrm{lse} = \\log(e^{\\mathrm{lse}_1} + e^{\\mathrm{lse}_2})', 'o - \\sigma(\\mathrm{lse}_b - \\mathrm{lse})(o - o_b)', '\\mathrm{lse} - \\log\\sigma(\\mathrm{lse} - \\mathrm{lse}_b)']);
  await has(await item(rm, '为什么对。'), ['2310.01889 v4 §3 说这是内层循环对 K、V 块的置换不变性', '更早的 2105.13120 v3 也沿环传 K、V，但先传 K 算出整行的分数、再传 V']);
  await has(await item(rm, '因果。'), ['算出来是 0/0', '两块这样的合并起来是 nan', '（本页的写法）'], ['(0, -\\infty)']);
  await has(await item(rm, '藏住传输。'), ['A100 的 312 TFLOPs、NVLink 300 GB/s 时', '表里写 1.0K，再乘 6 说每卡的序列最短要 6.2K（论文没有推这个 6）', '走 12.5 GB/s 的 InfiniBand 时', '是 24,960，v4 的表 2 印的是 24.5K 和 149.5K', '每卡的块要大一倍（本页推的）'], ['4hc^2', '4ch\\beta', 'c \\ge F\\beta', 'F/B', 'c \\ge 1040']);
  await has(await item(rm, '反向。'), ['论文说反向也一样重叠', '反向总是用 all-to-all 的调用把 dK、dV 发给下一张卡（还是沿环传）']);
  await has(await item(rm, '追问：能不能把传输放进 attention 的 kernel 里？'), ['2026 年的 2612.04363（7 位作者，只看了摘要）：摘要说，', '13 个开源 CP 库里最快的那个的 1.12、1.23、1.39 倍', '最多降了 15%（双向视频）、28%（流式视频）、35%（图像扩散）和 4% 到 17%（LLM 的 prefill）']);

  const cc = q('causal-calc');
  await expect(cc.locator('.qi__q')).toContainText('131,072 个 token 的序列（2407.21783 v3 表 4）');
  await has(await item(cc, '切块。'), ['32 块，每块 4,096 个 token；两种切法每卡都是 8,192 个 token', '（本页的规则）']);
  await has(await item(cc, '按顺序切。'), ['GPU 0 是 1 个整块，计算量 2；GPU 15 是 61 个，计算量 62，是 GPU 0 的 31 倍', 'GPU 0 是 33,558,528 对，GPU 15 是 1,040,191,488 对'], ['4r + 1']);
  await has(await item(cc, '头尾配对。'), ['每卡都是 31 个整块和 2 个对角块，计算量 32，(query, key) 对都是 536,875,008', '的 1/16'], ['31 - r', 's(s + 1)/2']);
  await has(await item(cc, '时间。'), ['按顺序切是 62，头尾配对是 32，是它的 1.9375 倍', '按顺序切第 1 轮是 2，之后每轮都有卡算 4 个整块', '1,040,191,488 比 536,875,008，约 1.937 倍'], ['2 - 1/N', '2 + 4\\times15 = 62', '2 + 2\\times15 = 32', '4N - 2', '2N']);
  await has(await item(cc, '别的切法。'), ['2311.09431 v1 的 Striped Attention', '（§1）', '最多是 Ring Attention 的 1.45 倍（A100 和 TPUv4），16 个 TPUv4 上 786K 时是 1.65 倍', '差不多是 GPU 0 的 7 倍（按块数、对角块记半块是 3.5 比 0.5，本页算的）'], ['i \\bmod N']);
  await has(await item(cc, '文档打包。'), ['不一定均衡（本页推的）', '2605.08524 v1 的摘要说', '最多 256 张卡', '1.13 到 2.21 倍']);
  await has(await item(cc, '追问：一条序列里打包了长短不一的文档，或者一个 prompt 带着很多条回答时，CP 还能怎样少传、少等？'), [
    '2026 年的 2606.08476（8 位作者，只看了摘要）：摘要说，',
    '最多是最好的 CP 框架的 1.63 倍',
    '同年的 2609.33133（6 位作者，只看了摘要）：摘要说，',
    '最多 64 个加速器上，平均每步的时间降到动态 CP 的 1/1.18（最多 1/2.23），降到带 prompt 复用的 Megatron ring CP 基线的 1/2.63、不复用的 1/7.08',
    '（doi 10.1007/s44443-026-00910-4，6 位作者，检索结果里没有 arXiv id，Crossref 里也没有摘要，只看了题目）',
  ]);

  const ul = q('ulysses');
  await has(await item(ul, '为什么。'), ['2309.14509 v2 没写这个条件；2405.07719 v5 §3 说 Ulysses 的度不能超过 head 数，2310.01889 v4 §6 也说它受 head 数限制']);
  await has(await item(ul, 'GQA、MQA。'), ['Llama 3 8B 的 KV head 是 8，Ulysses 的度最多 8', '（本页推的，测试在'], ['N/a_{kv}', 'a_{kv} = 2', 'a_{kv} = 1']);
  await has(await item(ul, '二维。'), ['Llama 3 8B 要 16 路时，Ulysses 取 8、Ring 取 2']);
  await has(await item(ul, '和张量并行。'), ['2405.07719 v5 §3 说两者冲突', '（本页推的）', '张量并行、Ulysses、Ring、ZeRO 数据并行、流水线并行', '（2407.21783 v3 §3.3.2）'], ['a/t', 'a_{kv}/t']);
  await has(await item(ul, '通信。'), ['2309.14509 v2 §3.2', '2405.07719 v5 §4 说'], ['1/G', 'a/a_{kv}']);
  await has(await item(ul, '追问：Ulysses 的 all-to-all 和计算能重叠吗？'), ['2026 年的 2607.01817（4 位作者，只看了摘要）：摘要说，', '比 Ulysses 快 10% 到 17.5%，比 Ring Attention 快 5% 到 14.5%，在 Wan2.2 上端到端快 6.8%', '比例超过 20% 时推荐用']);

  const hw = q('handwrite');
  await expect(hw.locator('.answer__body pre')).toContainText('def ring_attention(q, k, v, n):');
  await expect(hw.locator('.answer__body pre')).toContainText('chunks = [[r, 2 * n - 1 - r] for r in range(n)]');
  await has(await item(hw, '易错。'), ['（结果不变，但和图里每轮的 K、V 来源对不上）'], ['2N - 2 - r']);
  await has(await item(hw, '怎样验证。'), ['float64 下', '每块 1 或 3 个 token'], ['2.2\\times10^{-15}']);

  // 2026 年 6 月以后的论文只在答案里，速览、正文（含说明框）和图里都没有
  for (const id of WINDOW) {
    await expect(page.locator('.prose'), id).not.toContainText(id);
    await expect(page.locator('#overview'), id).not.toContainText(id);
    await expect(page.locator(FIG), id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
});

test('the overview, the prose, the callout and the derivation carry their numbers, formulas, sources and versions', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('#overview .stat__v')).toHaveText(['1.75×', '1K', '128K']);
  for (const t of ['（示意，本页的规则，是 2 − 1/N 倍）', '（2310.01889 v4 表 2）', '（2407.21783 v3 §3.3.2、表 4）', '（本页推的）', '2405.07719 v5 §3', 'USP', '"alltoall"']) await expect(page.locator('#overview'), t).toContainText(t);
  const prose = page.locator('.prose');
  await has(prose, [
    '见「张量并行与序列并行：Megatron 的列切、行切与 SP」那一页。',
    '见「FlashAttention 1/2/3：分块、online softmax 与 split-KV」那一页。',
    '见「集合通信与数据并行：通信原语、all-reduce 的算法与 DDP 的分桶」那一页。',
    '见「激活显存与重计算：每层激活的账、选择性重算与 offload」那一页。',
    '见「MHA / MQA / GQA / MLA」那一页。',
    '按顺序切每卡 1 / 5 / 9 / 13 个整块，头尾配对每卡 7 个',
    '按顺序切共 14 块的时间，头尾配对 8 块',
    '图是示意：4 张卡、序列切成 8 块',
    'torch 2.12.0 和 2.15.0 的私有类 _HeadTailLoadBalancer 给的排列也一样',
    '本页读的论文版本是 2105.13120 v3、2205.05198 v1、2309.14509 v2、2310.01889 v4、2311.09431 v1、2405.07719 v5、2407.21783 v3 和 2605.08524 v1。',
    '（2407.21783 写作 CP，2309.14509 写作',
    '的 block size）',
    '「ZeRO-1/2/3 与 FSDP」那一页的',
    '「参数量与 FLOPs（6ND）」那一页的',
    '一条序列、一层的前向，每张卡发出的元素数（本页推的）',
    'A100 的 312 TFLOPs、NVLink 300 GB/s 时',
    '（本页推的）。按 (query, key) 对精确地数',
    '_attention 模块里的 set_rotate_method("alltoall") 换成',
    '这时不加因果 mask 的 attention 会报错',
  ], [
    'h_{kv} = h\\,a_{kv}/a',
    'B = 1/\\beta',
    '\\text{序列并行} &= 4\\,\\frac{t-1}{t}\\,sh',
    '\\text{Ulysses} &= \\frac{N-1}{N}\\cdot\\frac{s}{N}\\,(2h + 2h_{kv})',
    '\\text{Ring} &= 2\\,\\frac{N-1}{N}\\,s\\,h_{kv}',
    'o &= e^{\\mathrm{lse}_1 - \\mathrm{lse}}\\,o_1 + e^{\\mathrm{lse}_2 - \\mathrm{lse}}\\,o_2',
    '\\frac{4hc^2}{F} \\ge 4ch\\,\\beta \\iff c \\ge F\\beta',
    'F\\beta = 1040',
    '2F\\beta',
    '\\text{按顺序切} &= 2 + 4(N - 1) = 4N - 2',
    '\\text{头尾配对} &= 2 + 2(N - 1) = 2N',
  ]);
  await expect(page.locator('.prose .callout')).toContainText('的 Striped Attention 不在图里。');
  // CP 的详解就是本页，SP 的详解在张量并行那一页
  await expect(page.locator('#gl-cp')).toContainText('Context Parallelism · 上下文并行');
  await expect(page.locator('#gl-cp')).toContainText('attention 要的 K、V 沿环一块一块传过来，或者先 all-gather 再算。');
  await expect(page.locator('#gl-cp .gl-pop__link')).toHaveCount(0);
});

test('tensor-parallel, flash-attention and pipeline-parallel list it as related both ways, tensor-parallel, flash-attention and rope point here, zero-fsdp, collectives-ddp, activation-recompute and pipeline-parallel name its letters in their notation, the SP entry quotes 2309.14509 v2, and it is the sixth page of the module', async ({ page }) => {
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['tensor-parallel', 'flash-attention', 'pipeline-parallel']);
  const CASES = [
    ['distributed/tensor-parallel/', '.prose', `序列并行只切 attention 以外的部分，attention 本身按序列切（Ring Attention、Ulysses），见${TITLE}。`],
    ['distributed/tensor-parallel/', '.prose', `${TITLE}的`],
    ['inference/flash-attention/', '.prose', `上下文并行的 Ring Attention 每收到一块 K、V 也这样合并，见${TITLE}。`],
    ['inference/flash-attention/', '.prose', `${TITLE}的`],
  ] as const;
  for (const [p, where, text] of CASES) {
    await page.goto(p);
    await expect(page.locator('#related a[href$="distributed/context-parallel/"]'), p).toHaveCount(1);
    await expect(page.locator(where).filter({ hasText: text }), `${p} ${text}`).toHaveCount(1);
  }
  await page.goto('distributed/tensor-parallel/');
  await expect(page.locator('.prose p', { hasText: `${TITLE}的` })).toContainText('是 attention 的值投影，');
  await expect(page.locator('.prose p', { hasText: `${TITLE}的` })).toContainText('是 ring 的第几轮）');
  await expect(page.locator('#gl-sp')).toContainText('DeepSpeed Ulysses 的论文（2309.14509 v2）把自己叫作 DeepSpeed sequence parallelism（§1、图 2）。');
  await page.goto('inference/flash-attention/');
  await expect(page.locator('.prose p', { hasText: `${TITLE}的` })).toContainText('是卡数，序列长度记作');
  await page.goto('distributed/pipeline-parallel/');
  await expect(page.locator('#related a[href$="distributed/context-parallel/"]')).toHaveCount(1);
  // 本页的「记号」点名的四页，它们的「记号」也点名本页
  for (const [p, text] of [
    ['distributed/zero-fsdp/', '也是卡数（上下文并行一组里的）'],
    ['distributed/collectives-ddp/', '也是卡数（上下文并行一组里的）'],
    ['distributed/activation-recompute/', '是上下文并行一组里的卡数'],
    ['distributed/pipeline-parallel/', '是一块的 token 数'],
  ] as const) {
    await page.goto(p);
    await expect(page.locator('.prose p').filter({ hasText: `${TITLE}的` }), p).toHaveCount(1);
    await expect(page.locator('.prose p').filter({ hasText: `${TITLE}的` }), p).toContainText(text);
  }
  await page.goto('position-encoding/rope/');
  await expect(page.locator('#related a[href$="distributed/context-parallel/"]')).toHaveCount(0);
  await expect(page.locator('#interview .qi[data-qid="rope-long-context-plan"]')).toContainText(`按序列切分的并行（context parallel，见${TITLE}）`);
  await expect(page.locator('#interview .qi[data-qid="rope-long-context-plan"]')).toContainText('以后讲长上下文的模块会展开');
  await page.goto('distributed/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 6)).toEqual(['collectives-ddp', 'zero-fsdp', 'tensor-parallel', 'activation-recompute', 'pipeline-parallel', 'context-parallel']);
  await expect(page.locator('article[data-topic="context-parallel"]')).toContainText('5 道面试题 · 含手撕');
  // 首页的「分布式训练 / Infra」卡片：6 个知识点、6 + 6 + 6 + 5 + 6 + 5 = 34 道题
  await page.goto('');
  await expect(page.locator('a[data-module="distributed"]')).toContainText('6 个知识点 · 34 题');
});
```

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/context-parallel.spec.ts`
Expected：`141 page(s) built`；`14 failed`（页面还不存在；7 个测试，桌面和手机各一遍）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/distributed/context-parallel.mdx`（`updated` 换成实施当天）：

````markdown
---
title: 上下文并行：Ring Attention、Ulysses 与因果负载均衡
module: distributed
order: 6
summary: 序列长到一张卡放不下它的激活时，要把一条序列本身切到多张卡上，这就是上下文并行（CP）。难处在 attention，每个 query 要看它前面所有的 key。Megatron 的序列并行只切 attention 以外的部分；DeepSpeed Ulysses 在 attention 前后各做一次 all-to-all，换成每卡整条序列、几个 head，受 head 数限制；Ring Attention 让每卡留着自己那段 Q，K、V 沿环一块一块传过来，按每行的 lse 合并，和整段算的一样，块够大时传输藏在计算后面。因果 mask 下按顺序切时排在后面的卡活多，切成 2N 块、头尾配对就均衡了；Llama 3 这样切，先 all-gather K、V 再算。
keyPoints:
  - '三种按序列切的做法：Megatron 的序列并行（2205.05198 v1）只切 LayerNorm、dropout，attention 里每卡仍是整条序列、按 head 切；Ulysses（2309.14509 v2）在 attention 前后各做一次 all-to-all，换成每卡整条序列、$a/N$ 个 head；Ring Attention（2310.01889 v4）每卡留着自己那段 Q，K、V 沿环传 $N - 1$ 次。一层的前向每卡发出的元素数约是 $4sh$、$4sh/N$ 和 $2sh_{kv}$（本页推的）。'
  - '合并：2310.01889 v4 §3 说一块 query 对几块 K、V 可以按任意顺序算，只要按每块的统计量正确地重新缩放。本页按每行的 lse 合并，每块算出归一化的输出 $o_i$ 和每行的 $\mathrm{lse}_i$，$\mathrm{lse} = \log(e^{\mathrm{lse}_1} + e^{\mathrm{lse}_2})$，$o = e^{\mathrm{lse}_1 - \mathrm{lse}}o_1 + e^{\mathrm{lse}_2 - \mathrm{lse}}o_2$，和 split-KV 的合并是同一个式子，结果和整段算的一样。一块 $c$ 个 token 的计算 $4hc^2/F$ 不短于传 K、V 的 $4ch\beta$，也就是 $c \ge F\beta$ 时，传输藏在计算后面；A100 走 NVLink 时 $c$ 约是 1K（表 2）。'
  - '因果的负载（本页推的）：序列切成 $2N$ 块，按顺序切时 GPU $r$ 要算 $4r + 1$ 个整块和 2 个对角块，对角块记半块时最后一张卡是第一张的 $2N - 1$ 倍；头尾配对（GPU $r$ 拿第 $r$、$2N - 1 - r$ 块）每卡都是 $2N - 1$ 个整块。ring 每轮等最忙的卡，两种切法分别要 $4N - 2$ 和 $2N$ 块的时间。'
  - 'Ulysses 的 head 数（2405.07719 v5 §3）：all-to-all 以后每卡算 $a/N$ 个 head，$N$ 不能超过 head 数；GQA 时还受 K、V 的 head 数限制，Llama 3 8B 的 8 个 KV head 让度最多是 8。张量并行也按 head 切，两者叠加时分的是同一批 head；Ring 不受这个限制，`USP` 把两者排成二维，16 路可以是 8 × 2。'
  - 'Llama 3 和 `torch`：Llama 3 的 CP 按头尾配对切，先 all-gather K、V 再算，因为文档级的 mask 好写、GQA 时 K、V 小（2407.21783 v3 §3.3.2）。`torch` 2.12.0 和 2.15.0 的实验性接口 `context_parallel` 默认也是先 all-gather，可以换成 `"alltoall"`（还是沿环传），默认按头尾配对重排序列。'
stats:
  - { value: "1.75×", label: "4 张卡、序列切成 8 块时，ring 每轮等最忙的卡，按顺序切要 14 块的时间，头尾配对 8 块（示意，本页的规则，是 2 − 1/N 倍）" }
  - { value: "1K", label: "A100 走 NVLink 时，每卡的块不短于约 1K 个 token，传 K、V 就藏在计算后面（2310.01889 v4 表 2）" }
  - { value: "128K", label: "Llama 3 405B 用 16 路上下文并行训 131,072 个 token 的序列，按头尾配对切、先 all-gather K、V（2407.21783 v3 §3.3.2、表 4）" }
questions:
  - id: cp-compare
    type: 对比
    q: 对照本页「图示」一节，Megatron 的序列并行、DeepSpeed Ulysses 和 Ring Attention 各把什么按序列切开？每层用什么通信、每张卡发多少、受什么限制？
    a: |
      - **在图上看。** 第 1 步是两种切法一共要算的（示意，4 张卡、8 块）：按顺序切每卡 1 / 5 / 9 / 13 个整块，头尾配对每卡 7 个，两种切法每卡都有 2 个对角块。第 2 到 5 步是 ring 的 4 轮，手里的 K、V 来自哪张卡依次是 0 / 1 / 2 / 3、3 / 0 / 1 / 2、2 / 3 / 0 / 1、1 / 2 / 3 / 0，每轮发给下一张卡，4 轮传 3 次。第 3 步按顺序切时 GPU 0 拿到的 4 块都在上三角，拿到但不用算的是 4 / 0 / 0 / 0，第 4、5 步空等的卡多到 2 张、3 张。每轮等最忙的卡，按顺序切要 14 块的时间，头尾配对 8 块。
      - **Megatron 的序列并行。** 和张量并行用同一组卡（2205.05198 v1 §4.2.2）。attention 和 MLP 里按 head、按列切，只把块外的 LayerNorm、dropout 按序列切开，attention 里每卡仍是整条序列。一层的前向 2 次 all-gather、2 次 reduce-scatter，按 ring 每卡发出 $4\frac{t-1}{t}sh$ 个元素（一条序列，本页按张量并行那一页的式子取前向的一半）。度就是张量并行的度，要整除 head 数，一般不超过一台服务器的卡数。
      - **Ulysses。** 每卡一段序列走完 attention 以外的部分。attention 前对 Q、K、V 做 all-to-all，换成每卡整条序列、$a/N$ 个 head，算完对输出再做一次，换回每卡一段序列（2309.14509 v2 §3.1）。论文 §3.2 说每条链路的量是 $4sh/N$（它写作 $4Nh/P$，$N$ 是序列长度、$P$ 是卡数），序列长度和卡数按比例增长时不变；按每卡发出自己那一份的 $(N-1)/N$ 算，K、V 和 Q 一样宽时是 $4\frac{N-1}{N^2}sh$（本页推的）。$N = t = 8$ 时 Megatron 的序列并行每卡发 $3.5sh$，Ulysses 发 $0.4375sh$，正好是它的 1/8，论文说 Megatron 的是 P 倍。限制是 head 数，见 Ulysses 那道题。
      - **Ring Attention。** attention 也按序列切，Q 留在本地，K、V 沿环每轮传一次，$N$ 轮传 $N - 1$ 次（2310.01889 v4 §3、算法 1），每到一块就合并进去（本页按每行的 lse 合并，论文附录的代码记的是还没归一化的分子、分母和每行的最大值）。每卡一层的前向发出 $2\frac{N-1}{N}sh_{kv}$ 个元素（本页推的），和 all-gather K、V 一样多，不随 $N$ 变小；$N = 8$、K、V 和 Q 一样宽时是 $1.75sh$。好处是它和计算重叠，每卡的块够大时藏得住，也不受 head 数限制；因果 mask 下要按头尾配对切。
      - **怎么组合。** 2405.07719 v5 §3 把卡排成二维，一维做 Ulysses、另一维做 Ring，两个度乘起来是序列并行的度。它的表 2 按一层前向加反向、以一层激活的大小为单位数：Ulysses 是 8 次 all-to-all，共 $8/N$ 份；Ring 是点对点的 4 份；张量并行加序列并行是 6 次 all-gather 和 4 次 reduce-scatter，共 10 份。Llama 3 的 CP 不绕环，先 all-gather K、V（2407.21783 v3 §3.3.2，见计算题）。
  - id: cp-ring-merge
    type: 概念
    q: Ring Attention 每收到一块 K、V，怎样和已经算好的结果合并？为什么结果和整段算的一样？传输什么时候能藏在计算后面？
    a: |
      - **合并。** 一块 query 对一块 key 算出归一化的输出 $o_i$ 和每行的 $\mathrm{lse}_i$（这一行对这块里每个 key 的分数取 logsumexp）。两块合并成 $\mathrm{lse} = \log(e^{\mathrm{lse}_1} + e^{\mathrm{lse}_2})$、$o = e^{\mathrm{lse}_1 - \mathrm{lse}}\,o_1 + e^{\mathrm{lse}_2 - \mathrm{lse}}\,o_2$，和「FlashAttention 1/2/3：分块、online softmax 与 split-KV」那一页 split-KV 的合并是同一个式子。`torch` 2.12.0 和 2.15.0 的 context parallel 写成 $o - \sigma(\mathrm{lse}_b - \mathrm{lse})(o - o_b)$ 和 $\mathrm{lse} - \log\sigma(\mathrm{lse} - \mathrm{lse}_b)$，代数上一样（本页推的，测试按数核对）。
      - **为什么对。** softmax 的分母是一行对所有 key 的 $\sum e^x$，两块各自的分母是 $e^{\mathrm{lse}_1}$、$e^{\mathrm{lse}_2}$，加起来就是合起来的；归一化的输出是 $V$ 的加权平均，按两块分母的占比再加权，就是合起来的加权平均。所以只差浮点舍入，和合并的顺序、分组都无关，2310.01889 v4 §3 说这是内层循环对 K、V 块的置换不变性。每行只多存一个 lse，不存整行的分数；更早的 2105.13120 v3 也沿环传 K、V，但先传 K 算出整行的分数、再传 V，每卡要存整行的分数。
      - **因果。** key 全在 query 后面的整块不算，它每行都看不见 key，算出来是 0/0；把它记成 $(0, -\infty)$ 和别的块合并不改结果，但两块这样的合并起来是 nan。对角块按全局位置加 mask。第 1 轮每卡手里是自己的 K、V，每块 query 都有自己的对角块可算，状态从第 1 轮就有了，之后的块都合并进这个状态，不会有两块 $(0, -\infty)$ 相合并（本页的写法）。
      - **藏住传输。** 2310.01889 v4 §3：一块 $c$ 个 token，算分数和乘 $V$ 共 $4hc^2$ 次浮点运算（论文把隐藏维度记作 $d$），K、V 按 bf16 各 $2ch$ 字节，共 $4ch$；计算 $4hc^2/F$ 不短于传输 $4ch\beta$，就是 $c \ge F\beta$（论文写作 $F/B$，$B$ 是带宽）。表 2 里 A100 的 312 TFLOPs、NVLink 300 GB/s 时 $c \ge 1040$，表里写 1.0K，再乘 6 说每卡的序列最短要 6.2K（论文没有推这个 6）。走 12.5 GB/s 的 InfiniBand 时按 $F/B$ 是 24,960，v4 的表 2 印的是 24.5K 和 149.5K。头尾配对时第 2 轮起每卡每轮只算 4 块里的 2 块，要藏住传输，每卡的块要大一倍（本页推的）。
      - **反向。** 论文说反向也一样重叠。`torch` 2.12.0 和 2.15.0 的 context parallel 前向默认先 all-gather K、V，反向总是用 all-to-all 的调用把 dK、dV 发给下一张卡（还是沿环传）。
      - **追问：能不能把传输放进 attention 的 kernel 里？** 2026 年的 2612.04363（7 位作者，只看了摘要）：摘要说，现有的实现不改 attention 的 kernel，用单独的集合通信和布局拷贝交换数据，kernel 要么等传输，要么和放在另一个 stream 上的通信抢流式多处理器。摘要说，它把通信融进一个 FlashAttention-4 的 kernel，支持 Ulysses、K/V all-gather、pass-Q 和统一的 CP 几种算法，每个线程块里一个 FlashAttention-4 用不上的 warp 通过 NVLink 把 Q、K、V 按 attention 要的布局拷到别的卡上，算的 warp 一边收一边算。摘要说，在 2、4、8 张 B200 上，kernel 的几何平均速度是 13 个开源 CP 库里最快的那个的 1.12、1.23、1.39 倍；在 vLLM-Omni、SGLang 和 FastFrames 里，Transformer 前向的延迟最多降了 15%（双向视频）、28%（流式视频）、35%（图像扩散）和 4% 到 17%（LLM 的 prefill）。
  - id: cp-causal-calc
    type: 计算
    q: 因果 mask 下，Llama 3 405B 的长上下文阶段用 16 路上下文并行训 131,072 个 token 的序列（2407.21783 v3 表 4）。切成 32 块、按顺序切和按头尾配对时，每张卡各算几个块、几个 (query, key) 对？先 all-gather K、V 和沿环传时，各要多少块的时间？
    a: |
      - **切块。** 32 块，每块 4,096 个 token；两种切法每卡都是 8,192 个 token。下面整块记 1、对角块记 1/2（本页的规则）。
      - **按顺序切。** GPU $r$ 拿第 $2r$、$2r + 1$ 块，要算它们对前面所有块的 $4r + 1$ 个整块和 2 个对角块（本页推的）。GPU 0 是 1 个整块，计算量 2；GPU 15 是 61 个，计算量 62，是 GPU 0 的 31 倍。按 (query, key) 对精确地数，GPU 0 是 33,558,528 对，GPU 15 是 1,040,191,488 对。
      - **头尾配对。** GPU $r$ 拿第 $r$、$31 - r$ 块，每卡都是 31 个整块和 2 个对角块，计算量 32，(query, key) 对都是 536,875,008，正好是整条序列 $s(s + 1)/2$ 的 1/16。
      - **时间。** Llama 3 先 all-gather K、V，每卡把自己的块一次算完，时间看最忙的卡，按顺序切是 62，头尾配对是 32，是它的 1.9375 倍，就是 $2 - 1/N$（本页推的）。沿环传时每轮等最忙的卡，按顺序切第 1 轮是 2，之后每轮都有卡算 4 个整块，共 $2 + 4\times15 = 62$；头尾配对每轮每卡一样，共 $2 + 2\times15 = 32$。一般地是 $4N - 2$ 和 $2N$。按 (query, key) 对数也是 1,040,191,488 比 536,875,008，约 1.937 倍。
      - **别的切法。** 2311.09431 v1 的 Striped Attention 让第 $i$ 个 token 在第 $i \bmod N$ 张卡上，它说 ring 每一轮的时间由最慢的卡决定（§1）；摘要说 256K 的序列上端到端的吞吐最多是 Ring Attention 的 1.45 倍（A100 和 TPUv4），16 个 TPUv4 上 786K 时是 1.65 倍。2405.07719 v5 §3 说 4 张卡按顺序切时 GPU 3 的计算量差不多是 GPU 0 的 7 倍（按块数、对角块记半块是 3.5 比 0.5，本页算的），它的算法 2 和 Llama 3 一样头尾配对。
      - **文档打包。** 一条序列里打包了很多文档、文档之间互相看不见时，计算量是每个文档自己的三角形，按位置头尾配对不一定均衡（本页推的）；2407.21783 v3 §3.3.2 说先 all-gather 的做法方便支持文档级的 mask。2605.08524 v1 的摘要说，训练数据里序列长短差得很远，现有的设计要么把短序列切得太碎、计算低效、通信多余，要么长短分开处理、不装箱、负载不均；它按块切分和调度，允许任意的点对点通信，把长短序列的块装箱，在最多 256 张卡上近于线性地扩展，attention 的 MFU 是原来的 1.13 到 2.21 倍。
      - **追问：一条序列里打包了长短不一的文档，或者一个 prompt 带着很多条回答时，CP 还能怎样少传、少等？** 2026 年的 2606.08476（8 位作者，只看了摘要）：摘要说，现有的 CP 方法因为静态的序列切分和传 K、V，有负载不均、kernel 低效和多余的通信；它用知道切法的通信去掉多余的 K、V 传输，提出 Whole-Doc 的切法，再用启发式搜索把 Whole-Doc 和 Per-Doc 两种切法组合起来。摘要说，在多种数据集上速度最多是最好的 CP 框架的 1.63 倍。同年的 2609.33133（6 位作者，只看了摘要）：摘要说，标准的 CP 把每对 prompt 和回答拼成一条序列，同一个 prompt 的 K、V 每条回答都要重算一遍，或者在网络上重新转一遍；它先把共享的 prompt 的 K、V 算一次，再把各条回答排到几条回放的通道上。摘要说，在四个真实的后训练负载、最多 64 个加速器上，平均每步的时间降到动态 CP 的 1/1.18（最多 1/2.23），降到带 prompt 复用的 `Megatron` ring CP 基线的 1/2.63、不复用的 1/7.08。同年还有一篇期刊论文（doi `10.1007/s44443-026-00910-4`，6 位作者，检索结果里没有 arXiv id，Crossref 里也没有摘要，只看了题目），题目是 `ATAC: Anchor-tail aware context parallelism for LLM training`。
  - id: cp-ulysses
    type: 概念
    q: DeepSpeed Ulysses 为什么受 head 数限制？GQA、MQA 时怎么办？它和张量并行能不能叠加？
    a: |
      - **为什么。** all-to-all 以后每卡拿整条序列、$a/N$ 个 head，各算各的 head，所以 $N$ 要整除 $a$，不能超过 head 数。2309.14509 v2 没写这个条件；2405.07719 v5 §3 说 Ulysses 的度不能超过 head 数，2310.01889 v4 §6 也说它受 head 数限制、每卡要收齐整条序列。
      - **GQA、MQA。** K、V 只有 $a_{kv}$ 个 head。2405.07719 v5 §3 说 Llama 3 8B 的 KV head 是 8，Ulysses 的度最多 8，MQA（1 个 KV head）时不能用。把每个 K、V 的 head 复制 $N/a_{kv}$ 份再换也算得对（本页推的，测试在 $a = 8$、$a_{kv} = 2$、$N = 4$ 和 8 与 $a_{kv} = 1$、$N = 4$ 上核对），代价是每卡收发的 K、V 变成原来的 $N/a_{kv}$ 倍。
      - **二维。** 2405.07719 v5 §3 把卡排成二维，一维做 Ulysses、另一维做 Ring，两个度乘起来是序列并行的度：Llama 3 8B 要 16 路时，Ulysses 取 8、Ring 取 2。
      - **和张量并行。** 张量并行也按 head 切，2405.07719 v5 §3 说两者冲突。$t$ 路张量并行以后每卡只剩 $a/t$ 个 head，Ulysses 的度最多是 $a/t$，GQA 时是 $a_{kv}/t$（本页推的）。Ring 不受 head 数限制，可以和张量并行叠在一起；2405.07719 v5 建议四维混合并行里进程组的维度从低到高依次是张量并行、Ulysses、Ring、ZeRO 数据并行、流水线并行，Llama 3 是张量并行、上下文并行、流水线并行、数据并行（FSDP），最里面的那一维要最高的带宽（2407.21783 v3 §3.3.2）。
      - **通信。** 2309.14509 v2 §3.2 说 Ulysses 每条链路的量是 $4sh/N$，序列长度和卡数一起长时不变。2405.07719 v5 §4 说 GQA 让 Ulysses 和 Ring 里 K、V 的通信降到原来的 $1/G$（$G$ 是它说的 GQA 组数，按本页的记号是 $a/a_{kv}$），张量并行加序列并行的不变。
      - **追问：Ulysses 的 all-to-all 和计算能重叠吗？** 2026 年的 2607.01817（4 位作者，只看了摘要）：摘要说，基于 all-to-all 的序列并行处理中长的序列时，通信和计算严格串行；它利用多头 attention 各 head 互相独立，把 head 分成几块，用两个 CUDA stream 让一块的通信和另一块的计算重叠。摘要说，在四种 GPU 平台、2 到 8 张卡上，31K 到 56K 个 token 的视频生成序列比 Ulysses 快 10% 到 17.5%，比 Ring Attention 快 5% 到 14.5%，在 Wan2.2 上端到端快 6.8%。摘要说，收益和通信占的比例正相关，比例超过 20% 时推荐用。
  - id: cp-handwrite
    type: 手撕
    q: 用 NumPy 写因果的 Ring Attention：序列切成 $2N$ 块、按头尾配对放在 $N$ 张卡上，每卡留着自己的 Q，K、V 沿环传，每块按 lse 合并。怎样验证它和整段的因果 attention 一样？
    a: |
      - **代码。** 单个 head，`q`、`k`、`v` 是 $(s, d)$ 的数组，返回每张卡上它那两块 token 的输出：

        ```python
        import numpy as np

        def block(q, k, v, qp=None, kp=None):
            s = q @ k.T / np.sqrt(q.shape[-1])
            if qp is not None:  # 对角块按全局位置加因果 mask
                s = np.where(kp[None, :] <= qp[:, None], s, -np.inf)
            m = s.max(-1, keepdims=True)
            p = np.exp(s - m)
            l = p.sum(-1, keepdims=True)
            return p @ v / l, (m + np.log(l))[:, 0]

        def merge(o1, l1, o2, l2):
            l = np.logaddexp(l1, l2)
            return np.exp(l1 - l)[:, None] * o1 + np.exp(l2 - l)[:, None] * o2, l

        def ring_attention(q, k, v, n):
            c = len(q) // (2 * n)
            chunks = [[r, 2 * n - 1 - r] for r in range(n)]
            pos = [np.r_[a * c:(a + 1) * c, b * c:(b + 1) * c] for a, b in chunks]
            kv = [(r, k[p], v[p]) for r, p in enumerate(pos)]
            out = [{} for _ in range(n)]
            for j in range(n):
                for r, (src, kh, vh) in enumerate(kv):
                    for a, qc in enumerate(chunks[r]):
                        qp = pos[r][a * c:(a + 1) * c]
                        for b, kc in enumerate(chunks[src]):
                            if kc > qc:  # 整块被 mask 掉，不算
                                continue
                            kb = slice(b * c, (b + 1) * c)
                            mask = (qp, pos[src][kb]) if kc == qc else ()
                            o, l = block(q[qp], kh[kb], vh[kb], *mask)
                            st = out[r].get(qc)
                            out[r][qc] = (o, l) if st is None else merge(*st, o, l)
                if j < n - 1:  # 发给下一张卡、收上一张卡的
                    kv = [kv[(r - 1) % n] for r in range(n)]
            return [np.concatenate([out[r][x][0] for x in chunks[r]]) for r in range(n)]
        ```

      - **要点。** 每卡开始时手里是自己的 K、V，第 $j$ 轮是 GPU $(r - j) \bmod N$ 的，K、V 要带着「来自哪张卡」一起转，才知道这几块 key 的编号。key 块在 query 块前面是整块，同一块是对角块、按全局位置加 mask，在后面的整块不算。合并按 lse 加权，第一块直接当状态。$N$ 轮只传 $N - 1$ 次。Ulysses 的 all-to-all 让 GPU $r$ 把第 $i$ 组 head 发给 GPU $i$，收到的 $N$ 段按序列的顺序拼起来，head 数要能被 $N$ 整除。
      - **易错。** mask 放在对角线的另一边；对角块当整块；key 在后面的块也算（每行都看不见 key，0/0）；合并时只取一边的 lse，或者不按 $e^{\mathrm{lse}_i - \mathrm{lse}}$ 重新加权；ring 的方向反了（结果不变，但和图里每轮的 K、V 来源对不上）或少传一轮；头尾配对写成 $2N - 2 - r$；Ulysses 把 head 和序列的方向换反，或不检查 head 数；就地改了输入。
      - **怎样验证。** float64 下 $N = 1$ 到 8、两种切法、每块 1 或 3 个 token，每张卡的输出和每行的 lse 都和不切的因果 attention 在它那些 token 上一样，实测最多差 $2.2\times10^{-15}$；分数放大到 lse 有 861 时也不溢出。记录下每一轮每张卡算的块，对角线上和以下的块各算一次，上三角的一块也没算。
papers:
  - { title: "Sequence Parallelism: Long Sequence Training from System Perspective", arxiv: "2105.13120", year: 2021 }
  - { title: "Reducing Activation Recomputation in Large Transformer Models", arxiv: "2205.05198", year: 2022 }
  - { title: "DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models", arxiv: "2309.14509", year: 2023 }
  - { title: "Ring Attention with Blockwise Transformers for Near-Infinite Context", arxiv: "2310.01889", year: 2023 }
  - { title: "Striped Attention: Faster Ring Attention for Causal Transformers", arxiv: "2311.09431", year: 2023 }
  - { title: "USP: A Unified Sequence Parallelism Approach for Long Context Generative AI", arxiv: "2405.07719", year: 2024 }
  - { title: "The Llama 3 Herd of Models", arxiv: "2407.21783", year: 2024 }
  - { title: "Unleashing Scalable Context Parallelism for Foundation Models Pre-Training via FCP", arxiv: "2605.08524", year: 2026 }
  - { title: "FlashCP: Load-Balanced Communication-Efficient Context Parallelism for LLM Training", arxiv: "2606.08476", year: 2026 }
  - { title: "HCMS: Head-Chunked Multi-Stream Pipeline for Communication-Computation Overlap in Long-Sequence Parallel Attention", arxiv: "2607.01817", year: 2026 }
  - { title: "Splitting Prompt Prefill from Response Replay for Context-Parallel Long-Context LLM Post-Training", arxiv: "2609.33133", year: 2026 }
  - { title: "Lightning Context Parallel", arxiv: "2612.04363", year: 2026 }
  - { title: "ATAC: Anchor-tail aware context parallelism for LLM training", url: "https://doi.org/10.1007/s44443-026-00910-4", year: 2026 }
related: [tensor-parallel, flash-attention, pipeline-parallel]
reviewed: false
updated: 2026-12-23
---

import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import RingAttnStepper from '@/components/viz/RingAttnStepper';

## 直觉

attention 的激活和序列长度成正比，不用 FlashAttention 时还有一项和长度的平方成正比。张量并行加上序列并行以后，attention 里每张卡仍要看到整条序列；序列长到十几万个 token 时，一张卡放不下一条序列的激活，要把序列本身切到多张卡上，这就是上下文并行（CP）。<mark>难处在 attention：每个 query 要看它前面所有的 key，切开以后每张卡都要拿到别的卡上的 K、V。</mark>

按序列切有三种做法。Megatron 的序列并行只切 attention 和 MLP 以外的 LayerNorm、dropout，attention 里仍按 head 切，是张量并行的一部分。DeepSpeed Ulysses 在 attention 前用一次 all-to-all，把「每卡一段序列、全部 head」换成「每卡整条序列、几个 head」，各算各的 head，算完再换回来，所以它的度受 head 数限制。Ring Attention 让每卡留着自己那段 Q，K、V 沿环一块一块传过来，每到一块就按每行的 lse 合并，和整段算的一样；一块够大时，传下一块的时间藏在算这一块的时间后面。

因果 mask 让切法要紧起来。排在后面的 query 要看的 key 多，按顺序切时最后一张卡的活最多，ring 每一轮都要等最忙的卡。把序列切成 $2N$ 块、让第 $r$ 张卡拿第 $r$ 块和倒数第 $r + 1$ 块（头尾配对），每张卡的计算量就一样了。Llama 3 这样切，而且不绕环，先 all-gather K、V 再算：文档级的 mask 好写，GQA 下 K、V 也小。

Megatron 的序列并行怎样和张量并行一起切、通信多少，见「张量并行与序列并行：Megatron 的列切、行切与 SP」那一页。一块 attention 怎样用 online softmax 算、split-KV 怎样按 lse 合并，见「FlashAttention 1/2/3：分块、online softmax 与 split-KV」那一页。all-gather、all-to-all 和 ring 上每张卡发多少，见「集合通信与数据并行：通信原语、all-reduce 的算法与 DDP 的分桶」那一页。每层的激活怎样随序列长度变、还能怎样省，见「激活显存与重计算：每层激活的账、选择性重算与 offload」那一页。GQA、MQA 怎样让几个 query head 共用一组 K、V，见「MHA / MQA / GQA / MLA」那一页。

## 图示

<RingAttnStepper client:visible />

左右两张 8 × 8 的块网格，行是 query 块、列是 key 块，格子的颜色是这一行的 query 所在的卡；左边按顺序切，右边头尾配对，网格下面每卡一根条，是到这一步累计的计算量。第 1 步是一共要算的，按顺序切每卡 1 / 5 / 9 / 13 个整块，头尾配对每卡 7 个。之后每一步是 ring 的一轮，本轮在算的块不透明，之前几轮算过的半透明，之后几轮的更淡；不用算的块是灰框，本轮拿到了却不用算的是虚线框，第 3 步按顺序切时 GPU 0 拿到的块都在上三角。4 轮下来，每轮等最忙的卡，按顺序切共 14 块的时间，头尾配对 8 块。

<Callout type="warn">

图是示意：4 张卡、序列切成 8 块，每格是一块 query 对一块 key 的分数，块数都是精确数出来的。对角块记半块、每轮的时间按最忙的卡算是本页的规则，真实的时间还看块的大小、kernel 的效率和传输藏不藏得住。头尾配对是 2407.21783 v3 §3.3.2 的切法，`torch` 2.12.0 和 2.15.0 的私有类 `_HeadTailLoadBalancer` 给的排列也一样；按 $i \bmod N$ 分 token 的 Striped Attention 不在图里。

</Callout>

## 推导

**记号。** $N$ 是上下文并行一组里的卡数（2407.21783 写作 CP，2309.14509 写作 $P$），$r$ 是卡的编号，$j$ 是 ring 的第几轮，都从 0 数。$s$ 是序列长度（2309.14509 记作 $N$），$h$ 是隐藏维度（2310.01889 记作 $d$），$a$ 是 attention 的 head 数，$a_{kv}$ 是 K、V 的 head 数，$h_{kv} = h\,a_{kv}/a$ 是每个 token 的 K（或 V）的宽度，$t$ 是张量并行的度。这四个字母和「张量并行与序列并行：Megatron 的列切、行切与 SP」那一页一样。「激活显存与重计算：每层激活的账、选择性重算与 offload」那一页也这样记。$Q$、$K$、$V$ 是 attention 的三个投影。序列切成 $2N$ 块，图里的 $q$、$k$ 是 query 块和 key 块的编号；$c$ 是一块的 token 数，讲重叠时是每卡每轮算的那一段 query（2310.01889 的 block size）。$o$、$\mathrm{lse}$ 是一块算出的归一化输出和每行的 logsumexp，和「FlashAttention 1/2/3：分块、online softmax 与 split-KV」那一页一样。$F$ 是每张卡每秒的浮点运算数，$\beta$ 是每字节的传输时间（2310.01889 写的是带宽 $B = 1/\beta$），和「集合通信与数据并行：通信原语、all-reduce 的算法与 DDP 的分桶」那一页一样；「ZeRO-1/2/3 与 FSDP」那一页的 $\beta$ 是每个元素的时间。别的页里同一个字母的意思不同。「张量并行与序列并行：Megatron 的列切、行切与 SP」那一页的 $V$ 是词表的大小，$j$ 是词的编号。「FlashAttention 1/2/3：分块、online softmax 与 split-KV」那一页的 $N$ 是序列长度，$d$ 是 head 的维度，$s$ 是 split-KV 的段号。「参数量与 FLOPs（6ND）」那一页的 $N$ 是参数量，$T$ 是上下文长度，$d$ 是隐藏维度，$H$ 是 head 数。「ZeRO-1/2/3 与 FSDP」那一页的 $N$ 也是卡数（数据并行的），$k$ 是 `reshard_after_forward` 重新切到的小组的卡数，$s$ 是 ring 的第几轮，$j$ 是分片的编号。「集合通信与数据并行：通信原语、all-reduce 的算法与 DDP 的分桶」那一页的 $N$ 也是卡数，$s$ 是 ring 的步号，$k$ 是 recursive doubling 的步号，$j$ 是缓冲区切成的片的序号。「激活显存与重计算：每层激活的账、选择性重算与 offload」那一页的 $k$ 是分成的段数。「流水线并行：GPipe、1F1B、交错调度、zero bubble 与 DualPipe」那一页的 $c$ 是 chunk 的序号，$r$ 是级的序号。本页读的论文版本是 2105.13120 v3、2205.05198 v1、2309.14509 v2、2310.01889 v4、2311.09431 v1、2405.07719 v5、2407.21783 v3 和 2605.08524 v1。

**三种切法的通信。** 一条序列、一层的前向，每张卡发出的元素数（本页推的）。Megatron 的序列并行前向是 2 次 all-gather 和 2 次 reduce-scatter，按 ring 每次每卡发 $\frac{t-1}{t}sh$。Ulysses 对 Q、K、V 和输出各做一次 all-to-all，每卡留下自己那一份的 $1/N$、发出其余的。Ring Attention 每轮把手里的 K、V（各 $\frac{s}{N}h_{kv}$ 个）发给下一张卡，传 $N - 1$ 次：

$$
\begin{aligned}
\text{序列并行} &= 4\,\frac{t-1}{t}\,sh \\
\text{Ulysses} &= \frac{N-1}{N}\cdot\frac{s}{N}\,(2h + 2h_{kv}) \\
\text{Ring} &= 2\,\frac{N-1}{N}\,s\,h_{kv}
\end{aligned}
$$

Ulysses 随 $N$ 变小，$N = t$、K、V 和 Q 一样宽时正好是 Megatron 的 $1/N$；Ring 和 all-gather K、V 一样多，不随 $N$ 变小，但它分 $N - 1$ 次、每次和一轮计算重叠。

**合并。** 一行对两块 key 的 logsumexp 是 $\mathrm{lse}_1$、$\mathrm{lse}_2$，归一化的输出是 $o_1$、$o_2$：

$$
\begin{aligned}
\mathrm{lse} &= \log\big(e^{\mathrm{lse}_1} + e^{\mathrm{lse}_2}\big) \\
o &= e^{\mathrm{lse}_1 - \mathrm{lse}}\,o_1 + e^{\mathrm{lse}_2 - \mathrm{lse}}\,o_2
\end{aligned}
$$

两个权重加起来是 1，满足结合律和交换律，几块可以按任意顺序合并。$\mathrm{lse}$ 用 logaddexp 算，先减去两者中大的那个，分数很大也不溢出。

**藏住传输。** 2310.01889 v4 §3：每卡每轮算 $c$ 个 query 对 $c$ 个 key，分数和乘 $V$ 共 $4hc^2$ 次浮点运算，K、V 按 bf16 共 $4ch$ 字节，

$$
\frac{4hc^2}{F} \ge 4ch\,\beta \iff c \ge F\beta
$$

A100 的 312 TFLOPs、NVLink 300 GB/s 时 $F\beta = 1040$。因果 mask 下头尾配对第 2 轮起只算一半的块，左边减半，$c$ 要不小于 $2F\beta$（本页推的）。

**因果的负载。** 按顺序切时 GPU $r$ 的两块是 $2r$、$2r + 1$，前面各有 $2r$、$2r + 1$ 块，共 $4r + 1$ 个整块；头尾配对的两块是 $r$、$2N - 1 - r$，共 $2N - 1$ 个，和 $r$ 无关。ring 的第 1 轮每卡算自己的 1 个整块和 2 个对角块，计算量是 2。之后按顺序切时 GPU $N - 1$ 手里总是前面的卡的块，每轮 4 个整块；头尾配对时每卡每轮正好 2 个整块、2 个不用算。所以每轮等最忙的卡时

$$
\begin{aligned}
\text{按顺序切} &= 2 + 4(N - 1) = 4N - 2 \\
\text{头尾配对} &= 2 + 2(N - 1) = 2N
\end{aligned}
$$

两者之比是 $2 - 1/N$，$N$ 大时接近 2（本页推的）。按 (query, key) 对精确地数，头尾配对每卡正好是 $s(s + 1)/2$ 的 $1/N$。

**Ulysses 的 head。** 一次 all-to-all 以后 GPU $i$ 拿的是第 $i$ 组 $a/N$ 个 query head 的整条序列，要 $N$ 整除 $a$。K、V 的 head 是 $a_{kv}$ 个：$a_{kv}$ 是 $N$ 的倍数时照样切；$N$ 是 $a_{kv}$ 的倍数时，每个 K、V 的 head 复制 $N/a_{kv}$ 份，GPU $i$ 拿到它那几个 query head 要用的那一个（本页推的）；别的情况分不开。

**`torch`。** `torch` 2.12.0 和 2.15.0 的 `torch.distributed.tensor.experimental.context_parallel` 是实验性接口，在上下文里换掉 `scaled_dot_product_attention`，把给的缓冲区按序列切到 mesh 上。默认 `rotate_method` 是先 all-gather K、V；`_attention` 模块里的 `set_rotate_method("alltoall")` 换成用 all-to-all 的调用把每卡的 K、V 发给下一张卡，还是沿环传，反向总是这样传 dK、dV。默认 `enable_load_balance=True`，按头尾配对重排序列，这时不加因果 mask 的 attention 会报错。

## 手撕

NumPy，本页的手撕题。`contiguous_layout`、`head_tail_layout` 给出每张卡的块，`block_attention` 算一块 query 对一块 key（给了全局位置就加因果 mask），`merge` 按 lse 合并，`ring_attention` 在 $N$ 张卡的列表上模拟 ring，`ulysses_all_to_all` 和它的反向在列表上做 all-to-all。守卫用到文件开头的 `_check_gpus`、`_check_chunks`、`_check_qkv`、`_check_ring`、`_check_heads`、`_check_seq` 和文件后面的 `_check_shards`，`all_to_all`（也在后面）在列表上交换数组，`Log` 记下每一块、每一次传递和每一次 all-to-all 发出的元素数。文件后面还有不切的 `attention`、`unshard`（把每卡的一段拼回原来的顺序）、`ulysses_attention`（GQA 时复制 K、V 的 head）、`causal_pairs`、`ring_kv_elements`、`ulysses_elements`、`overlap_block` 和图的孪生 `figure_*`，测试用它们核对推导和图；只用 NumPy 和标准库的 `math`、`numbers`、`decimal`。

<AnnotatedCode src="distributed/context_parallel.py" region="main" />

测试（`solutions/distributed/test_context_parallel.py`，在 `torch` 2.12.0 和 2.15.0 上跑过）核对：$N = 1$ 到 8、两种切法、每块 1 或 3 个 token、两个 head，每张卡的输出和每行的 lse 和不切的因果 attention 在它那些 token 上一样（实测最多差 $2.2\times10^{-15}$），不加 mask 时也一样，分数放大到 lse 有 861 时不溢出；ring 的记录里第 $j$ 轮 GPU $r$ 手里是 GPU $(r - j) \bmod N$ 的 K、V，每轮发给 $r + 1$，传 $N - 1$ 轮，对角线上和以下的块各算一次、上三角的一块也不算，每卡的整块是 $4r + 1$ 或 $2N - 1$，每轮等最忙的卡是 $4N - 2$ 和 $2N$，每卡发出的元素数是上面 Ring 那一行；四种切点的合并按三种顺序和两两分组都和整段的一样，和 `solutions/inference/flash_attention.py` 的 `merge_partials`（按文件路径读进来）一样，和 `torch` 的 sigmoid、logsigmoid 写的合并一样，整块被 mask 掉时是 0/0、两块 $(0, -\infty)$ 合并是 nan；Ulysses 的 all-to-all 换过去再换回来不变，每卡发出 $(N-1)/N$，MHA、GQA（$a = 8$、$a_{kv} = 2$ 时 $N = 2$、4、8，$a = 12$、$a_{kv} = 4$ 时 $N = 2$，$a = 6$、$a_{kv} = 3$ 时 $N = 3$）和 MQA（$N = 4$）的输出和不切的逐位相等，四次 all-to-all 发出的是上面 Ulysses 那一行（复制以后的 K、V），head 数不合时报错；计算题的 61、31、62、32、33,558,528、1,040,191,488 和 536,875,008，2405.07719 的 16 个 token 的例子（58 比 10，头尾配对每卡 34），表 2 的 1040 和 24,960，对比题的 $3.5sh$、$0.4375sh$、$1.75sh$；守卫的两侧，不改调用者的输入；图的孪生和 `src/lib/cp-ring.ts`、单元测试的读数和每一格的状态逐个对上，守卫和错误信息一样。`torch` 只读不跑：用 inspect 读 `context_parallel` 的默认值和源码里的几行，调一次私有的 `_HeadTailLoadBalancer(16, 4)` 的 `_generate_indices`，不起进程组。
````

页面里的数都有出处：Ring Attention 的 $c \ge F/B$、表 2 的 1.0K、6.2K、24.5K、149.5K 和「论文没有推这个 6」读 2310.01889 v4 §3（InfiniBand 那一行 v1、v2 和 v3、v4 印的不一样，本页照 v4），Ulysses 的 $4Nh/P$ 和 Megatron 的「P 倍」读 2309.14509 v2 §3.2，head 数的限制、Llama 3 8B 的 8 个 KV head、8 × 2、「7 倍」、表 2 的 8/N、4、10 和 GQA 的 1/G 读 2405.07719 v5 §3、§4，Striped Attention 的 1.45 倍、1.65 倍读 2311.09431 v1 的摘要，Llama 3 的头尾配对、先 all-gather 的两个理由、[TP, CP, PP, DP] 读 2407.21783 v3 §3.3.2，表 4 的 16 路、131,072 和 DP 8 读 v3（v1、v2 印的是 DP 4），`torch` 的默认值读 2.12.0 和 2.15.0 的源码。三种做法每卡发出的元素数、头尾配对时块要大一倍、因果时每卡的块数和 $4N - 2$、$2N$、计算题的块数和 (query, key) 对数、GQA 时复制 K、V 的 head、Ulysses 叠张量并行时度最多 $a/t$ 都是本页推的或算的，正文写明了。五篇 2026 年 6 月以后的论文只在追问里，只看了摘要（ATAC 那篇只看了题目）。

- [ ] **Step 9: glossary、tensor-parallel、flash-attention、rope、zero-fsdp、collectives-ddp、activation-recompute、pipeline-parallel、四个 spec、README**

先建页面再改三页的 `related`：`related` 要指向已有的页面，而且必须双向，构建才过。`CP` 的锚点、pipeline-parallel 的两处和它的 spec 的三处、zero-fsdp 和它的 spec、collectives-ddp、activation-recompute 的「记号」各一处、README 两处的原文是 Task 2 写的或改过以后的字；tensor-parallel「记号」的锚点只在「$V$ 是词表的大小」这几个字上（同一行讲交叉熵的那一句 Task 2 改过）。

`src/data/glossary.ts`，缩写表 `SP` 一条的 desc 的最后一句：2309.14509 的摘要只把自己放在序列并行的工作里，明说「DeepSpeed sequence parallelism」的是 §1 和图 2 的图注（v1、v2 一样），改成照正文说：

原文：

```ts
DeepSpeed Ulysses 的论文（2309.14509）在摘要里把自己算作序列并行。
```

改成：

```ts
DeepSpeed Ulysses 的论文（2309.14509 v2）把自己叫作 DeepSpeed sequence parallelism（§1、图 2）。
```

`src/data/glossary.ts`，缩写表里 Task 2 加的 `PP` 一条的后面，登记 `CP`（新词条，详解在本页；锚点是 Task 2 写的那一条的最后两行）：

原文：

```ts
      topic: 'pipeline-parallel',
    },
```

改成：

```ts
      topic: 'pipeline-parallel',
    },
    {
      term: 'CP',
      full: 'Context Parallelism',
      zh: '上下文并行',
      desc: '把一条序列切到多张卡上，每卡算自己那段 token；attention 要的 K、V 沿环一块一块传过来，或者先 all-gather 再算。',
      topic: 'context-parallel',
    },
```

`tests/e2e/tensor-parallel.spec.ts`，第 133 行钉的 `SP` 的 desc 的最后一句，跟着改（第 132 行那句不变）：

原文：

```ts
  await expect(page.locator('#gl-sp')).toContainText('DeepSpeed Ulysses 的论文（2309.14509）在摘要里把自己算作序列并行。');
```

改成：

```ts
  await expect(page.locator('#gl-sp')).toContainText('DeepSpeed Ulysses 的论文（2309.14509 v2）把自己叫作 DeepSpeed sequence parallelism（§1、图 2）。');
```

`src/content/topics/distributed/tensor-parallel.mdx`，frontmatter 的 related，最后加上本页：

原文：

```yaml
related: [collectives-ddp, activation-recompute, rl-frameworks]
```

改成：

```yaml
related: [collectives-ddp, activation-recompute, rl-frameworks, context-parallel]
```

`src/content/topics/distributed/tensor-parallel.mdx`，「直觉」最后一段（指向别的页的那一段）的最后一句，后面接一句：序列并行只切 attention 以外的部分，attention 按序列切指向本页：

原文：

```markdown
张量并行以外怎样再省激活（选择性重算、整层重算和 offload），见「激活显存与重计算：每层激活的账、选择性重算与 offload」那一页。
```

改成：

```markdown
张量并行以外怎样再省激活（选择性重算、整层重算和 offload），见「激活显存与重计算：每层激活的账、选择性重算与 offload」那一页。序列并行只切 attention 以外的部分，attention 本身按序列切（Ring Attention、Ulysses），见「上下文并行：Ring Attention、Ulysses 与因果负载均衡」那一页。
```

`src/content/topics/distributed/tensor-parallel.mdx`，「记号」里 $V$ 的定义后面，说本页的 $V$ 是 attention 的值投影、$j$ 是 ring 的第几轮（锚点只在「$V$ 是词表的大小」这几个字上，同一行讲交叉熵的 $z_j$、$y$、$m$ 那一句 Task 2 改）：

原文：

```markdown
$V$ 是词表的大小
```

改成：

```markdown
$V$ 是词表的大小（「上下文并行：Ring Attention、Ulysses 与因果负载均衡」那一页的 $V$ 是 attention 的值投影，$j$ 是 ring 的第几轮）
```

`tests/e2e/tensor-parallel.spec.ts`，钉的 related 加上本页：

原文：

```ts
  expect(related).toEqual(['collectives-ddp', 'activation-recompute', 'rl-frameworks']);
```

改成：

```ts
  expect(related).toEqual(['collectives-ddp', 'activation-recompute', 'rl-frameworks', 'context-parallel']);
```

`src/content/topics/inference/flash-attention.mdx`，「推导」里 split-KV 的合并那一段（第 232 行，FlashInfer 的 attention state）的最后，接一句指向本页：

原文：

```markdown
$\oplus$ 满足结合律和交换律，几段可以按任意顺序、任意分组合并。
```

改成：

```markdown
$\oplus$ 满足结合律和交换律，几段可以按任意顺序、任意分组合并。上下文并行的 Ring Attention 每收到一块 K、V 也这样合并，见「上下文并行：Ring Attention、Ulysses 与因果负载均衡」那一页。
```

`src/content/topics/inference/flash-attention.mdx`，「记号」那一段（第 186 行）的最后，说本页的 $N$（序列长度）在那一页是卡数：

原文：

```markdown
K、V 切成 $T_c = \lceil N / B_c \rceil$ 块。HBM 读写按「数」计。
```

改成：

```markdown
K、V 切成 $T_c = \lceil N / B_c \rceil$ 块。HBM 读写按「数」计。「上下文并行：Ring Attention、Ulysses 与因果负载均衡」那一页的 $N$ 是卡数，序列长度记作 $s$。
```

`src/content/topics/inference/flash-attention.mdx`，frontmatter 的 related（逐行列出的写法），最后加上本页：

原文：

```yaml
  - activation-recompute
```

改成：

```yaml
  - activation-recompute
  - context-parallel
```

`tests/e2e/flash-attention.spec.ts`，第 188 行钉的 related 从 4 个变成 5 个（本页的 spec 核对 flash-attention 链到本页）：

原文：

```ts
  await expect(page.locator('#related a')).toHaveCount(4);
```

改成：

```ts
  await expect(page.locator('#related a')).toHaveCount(5);
```

`src/content/topics/position-encoding/rope.mdx`，「一个在 4K 长度上训练的模型，要支持 32K 上下文，你会怎么做？」那道题（rope-long-context-plan）第 2 条（第 111 行）里的「按序列切分的并行（context parallel）」，括号里指向本页；「以后讲长上下文的模块会展开」不动：

原文：

```markdown
按序列切分的并行（context parallel）
```

改成：

```markdown
按序列切分的并行（context parallel，见「上下文并行：Ring Attention、Ulysses 与因果负载均衡」那一页）
```

`src/content/topics/distributed/zero-fsdp.mdx`，zero-fsdp 的「记号」：Task 2 加的讲 pipeline-parallel 的那一句后面，说本页的 $N$、$s$、$j$、$k$（本页的「记号」点名了 zero-fsdp，两边都说）：

原文：

```markdown
本页的 $N$ 在那一页记作 $N_{\text{DP}}$。
```

改成：

```markdown
本页的 $N$ 在那一页记作 $N_{\text{DP}}$。「上下文并行：Ring Attention、Ulysses 与因果负载均衡」那一页的 $N$ 也是卡数（上下文并行一组里的），$s$ 也是序列长度，$j$ 是 ring 的第几轮，$k$ 是 key 块的编号。
```

`tests/e2e/zero-fsdp.spec.ts`，zero-fsdp 的 spec：「记号」的公式末尾多了本页的 $N$、$s$、$j$、$k$（Task 2 改过的这一行）：

原文：

```ts
'K', 's', 'N', 'N_{\\text{DP}}']
```

改成：

```ts
'K', 's', 'N', 'N_{\\text{DP}}', 'N', 's', 'j', 'k']
```

`src/content/topics/distributed/collectives-ddp.mdx`，collectives-ddp 的「记号」：Task 2 加的讲 pipeline-parallel 的那一句后面，说本页的 $N$、$r$、$s$、$j$、$k$（两边都说）：

原文：

```markdown
$M_B$、$M_W$ 是为它们存的激活。
```

改成：

```markdown
$M_B$、$M_W$ 是为它们存的激活。「上下文并行：Ring Attention、Ulysses 与因果负载均衡」那一页的 $N$ 也是卡数（上下文并行一组里的），$r$ 也是卡的序号，$s$ 是序列长度，$j$ 是 ring 的第几轮，$k$ 是 key 块的编号。
```

`src/content/topics/distributed/activation-recompute.mdx`，activation-recompute 的「记号」：Task 2 加的讲 pipeline-parallel 的那一句后面，说本页的 $N$、$k$（两边都说）：

原文：

```markdown
全局 batch 的大小记作 $B$。
```

改成：

```markdown
全局 batch 的大小记作 $B$。「上下文并行：Ring Attention、Ulysses 与因果负载均衡」那一页的 $N$ 是上下文并行一组里的卡数，$k$ 是 key 块的编号，$s$、$h$、$a$、$t$ 和本页一样。
```

`src/content/topics/distributed/pipeline-parallel.mdx`，pipeline-parallel 的「记号」：最后一句后面，说本页的 $c$、$r$、$N$（两页的 $c$ 意思不同，两边都说）：

原文：

```markdown
「Batch 大小与梯度噪声尺度：临界 batch 与换 batch 的规则」那一页的 $B$ 也是一步的 batch 大小。
```

改成：

```markdown
「Batch 大小与梯度噪声尺度：临界 batch 与换 batch 的规则」那一页的 $B$ 也是一步的 batch 大小。「上下文并行：Ring Attention、Ulysses 与因果负载均衡」那一页的 $c$ 是一块的 token 数，$r$ 是卡的序号，$N$ 是上下文并行一组里的卡数。
```

`src/content/topics/distributed/pipeline-parallel.mdx`，pipeline-parallel 的 `related` 加上本页：

原文：

```yaml
related: [activation-recompute]
```

改成：

```yaml
related: [activation-recompute, context-parallel]
```

`tests/e2e/pipeline-parallel.spec.ts`，pipeline-parallel 的 spec：测试名里加上本页：

原文：

```ts
test('activation-recompute lists it as related both ways and points here, and it is the fifth page of the module',
```

改成：

```ts
test('activation-recompute and context-parallel list it as related both ways, activation-recompute points here, and it is the fifth page of the module',
```

`tests/e2e/pipeline-parallel.spec.ts`，pipeline-parallel 的 spec：钉的 `related` 多一页：

原文：

```ts
  expect(related).toEqual(['activation-recompute']);
```

改成：

```ts
  expect(related).toEqual(['activation-recompute', 'context-parallel']);
```

`tests/e2e/pipeline-parallel.spec.ts`，pipeline-parallel 的 spec：首页卡片的数移到本页的 spec：

原文：

```ts
  await expect(page.locator('article[data-topic="pipeline-parallel"]')).toContainText('6 道面试题 · 含手撕');
  // 首页的「分布式训练 / Infra」卡片：5 个知识点、6 + 6 + 6 + 5 + 6 = 29 道题
  await page.goto('');
  await expect(page.locator('a[data-module="distributed"]')).toContainText('5 个知识点 · 29 题');
```

改成：

```ts
  await expect(page.locator('article[data-topic="pipeline-parallel"]')).toContainText('6 道面试题 · 含手撕');
```

`README.md`，高亮 key 的列表，接在 activation-recompute 那一条后面、ppo-dpo-grpo 那一条前面（链上 Task 2 在这里先加了 pipeline-parallel，本条接在它后面）：

原文：

```markdown
；ppo-dpo-grpo 的 `policy`、`reference`、`reward`、`value`（四个模型）
```

改成：

```markdown
；context-parallel 的 `full`、`diag`、`skip`（两张网格里那一种块、条里的那一段、它们接指针的形状和一行读数，对 `context_parallel.py` 里 `ring_attention` 算整块、算对角块和跳过整块的那一行）、`ring`（手里的 K、V 来自哪张卡那一行读数，对 `ring_attention` 里把 K、V 传给下一张卡的那一行）；ppo-dpo-grpo 的 `policy`、`reference`、`reward`、`value`（四个模型）
```

`README.md`，手撕解法的列表，接在 distributed/activation_recompute.py 那一条后面、alignment-rl/ppo_dpo_grpo.py 前面（链上 Task 2 在这里先加了 distributed/pipeline_schedules.py，本条接在它后面）：

原文：

```markdown
、`alignment-rl/ppo_dpo_grpo.py`（DPO loss 和 GRPO，PyTorch）
```

改成：

```markdown
、`distributed/context_parallel.py`（NumPy，context-parallel 的手撕题；把序列切成 2N 块，按顺序或头尾配对放到 N 张卡上，在列表上模拟因果的 Ring Attention：每块 query 对每块 key 算归一化的输出和每行的 lse，按 lse 合并，K、V 沿环传 N − 1 次；还有 Ulysses 的两次 all-to-all（GQA 时复制 K、V 的 head），每张卡的块数、(query, key) 对数和通信量。测试（`torch` 2.12.0 和 2.15.0）核对 N = 1 到 8、两种切法、每块 1 或 3 个 token 时每张卡的输出和每行的 lse 和不切的因果 attention 一样（实测最多差 2.2 × 10⁻¹⁵），不加 mask 时也一样，分数放大到 lse 有 861 时不溢出；ring 每轮算的块、K、V 的来源和每卡发出的元素数，对角线上和以下的块各算一次、上三角的一块也不算，每卡的整块是 4r + 1 或 2N − 1，每轮等最忙的卡是 4N − 2 和 2N；按 lse 合并和整段的一样、和顺序及分组无关，和 `solutions/inference/flash_attention.py` 的 `merge_partials`（按文件路径读进来）、`torch` 的 sigmoid 和 logsigmoid 的写法一样，整块被 mask 掉的块不能合并；Ulysses 换过去再换回来不变，MHA、GQA 和 MQA 的输出和不切的逐位相等，head 数不合时报错；计算题里 Llama 3（2407.21783 v3）的块数和 (query, key) 对数，2405.07719 v5 的 16 个 token 的例子，2310.01889 v4 表 2 的 1040 和 24,960，对比题的通信量；`torch` 只用 `inspect` 读 `context_parallel` 的默认值和源码里的几行、调一次私有的 `_HeadTailLoadBalancer`，不起进程组；守卫的两侧、不改调用者的输入；图的孪生和 `src/lib/cp-ring.ts` 的读数、每一格的状态逐个对上，守卫和错误信息一样（`_js` 打印的数按字面的值核对））、`alignment-rl/ppo_dpo_grpo.py`（DPO loss 和 GRPO，PyTorch）
```

- [ ] **Step 10: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/context-parallel.spec.ts tests/e2e/pipeline-parallel.spec.ts tests/e2e/tensor-parallel.spec.ts tests/e2e/flash-attention.spec.ts tests/e2e/rope.spec.ts tests/e2e/activation-recompute.spec.ts tests/e2e/zero-fsdp.spec.ts tests/e2e/collectives-ddp.spec.ts tests/e2e/glossary.spec.ts tests/e2e/clamp.spec.ts`
Expected：`142 page(s) built`；`139 passed`、`1 skipped`，0 failed（本页的 spec 是 `14 passed`）。

E2E 也要抓得住典型的错误。每次只做一处修改，`npm run build` 后跑 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/context-parallel.spec.ts`，看到失败后恢复（先 `cp` 到 `.superpowers/sdd/15b-logs/bak/`，看完 `cp` 回来，再 `cmp`）；最后一条改完恢复以后再 `npm run build` 一次：

1. `按顺序切每卡 1 / 5 / 9 / 13 个整块，头尾配对每卡 7 个，两种切法` 改成 `按顺序切每卡 1 / 5 / 9 / 12 个整块，头尾配对每卡 7 个，两种切法`（`src/content/topics/distributed/context-parallel.mdx`，对比题「在图上看」的整块数错一个）：`2 failed`
2. `依次是 0 / 1 / 2 / 3、3 / 0 / 1 / 2、` 改成 `依次是 0 / 1 / 2 / 3、1 / 2 / 3 / 0、`（`src/content/topics/distributed/context-parallel.mdx`，第 2 轮的来源写反了方向）：`2 failed`
3. `Megatron 的序列并行每卡发 $3.5sh$` 改成 `Megatron 的序列并行每卡发 $3.75sh$`（`src/content/topics/distributed/context-parallel.mdx`，对比题 Ulysses 一条里 Megatron 的通信量）：`2 failed`
4. `K、V 和 Q 一样宽时是 $1.75sh$` 改成 `K、V 和 Q 一样宽时是 $1.5sh$`（`src/content/topics/distributed/context-parallel.mdx`，对比题 Ring 一条的通信量）：`2 failed`
5. `300 GB/s 时 $c \ge 1040$` 改成 `300 GB/s 时 $c \ge 1000$`（`src/content/topics/distributed/context-parallel.mdx`，藏住传输的块大小）：`2 failed`
6. `GPU 0 是 33,558,528 对` 改成 `GPU 0 是 33,554,432 对`（`src/content/topics/distributed/context-parallel.mdx`，计算题按 (query, key) 对数少了 c）：`2 failed`
7. `是它的 1.9375 倍` 改成 `是它的 1.9 倍`（`src/content/topics/distributed/context-parallel.mdx`，计算题的比值）：`2 failed`
8. `2026 年的 2612.04363（7 位作者` 改成 `2026 年的 2612.04363（6 位作者`（`src/content/topics/distributed/context-parallel.mdx`，窗口论文的作者数）：`2 failed`
9. `{ value: "1.75×"` 改成 `{ value: "2×"`（`src/content/topics/distributed/context-parallel.mdx`，速览的第一个数）：`2 failed`
10. `2309.14509 v2、2310.01889 v4、2311.09431 v1` 改成 `2309.14509 v1、2310.01889 v4、2311.09431 v1`（`src/content/topics/distributed/context-parallel.mdx`，记号里读的版本）：`2 failed`
11. `Striped Attention 不在图里。` 改成 `Striped Attention 不在图中。`（`src/content/topics/distributed/context-parallel.mdx`，说明框的最后一句）：`2 failed`
12. `每到一块就按每行的 lse 合并，和整段算的一样` 改成 `每到一块就按每行的 lse 合并（2612.04363），和整段算的一样`（`src/content/topics/distributed/context-parallel.mdx`，窗口论文进了正文）：`2 failed`
13. `\text{Ring} &= 2\,\frac{N-1}{N}\,s\,h_{kv}` 改成 `\text{Ring} &= 2\,\frac{N}{N-1}\,s\,h_{kv}`（`src/content/topics/distributed/context-parallel.mdx`，Ring 的通信量公式）：`2 failed`
14. `\text{按顺序切} &= 2 + 4(N - 1) = 4N - 2` 改成 `\text{按顺序切} &= 2 + 4(N - 1) = 4N - 4`（`src/content/topics/distributed/context-parallel.mdx`，ring 时间的闭式）：`2 failed`
15. `Ulysses 取 8、Ring 取 2` 改成 `Ulysses 取 4、Ring 取 4`（`src/content/topics/distributed/context-parallel.mdx`，二维的度）：`2 failed`
16. `order: 6\n` 改成 `order: 3\n`（`src/content/topics/distributed/context-parallel.mdx`，本页排到模块的第 3 页）：`2 failed`
17. `或者先 all-gather 再算。` 改成 `或者先 all-reduce 再算。`（`src/data/glossary.ts`，CP 词条的 desc）：`2 failed`
18. `DeepSpeed sequence parallelism（§1、图 2）。` 改成 `DeepSpeed sequence parallelism（§1）。`（`src/data/glossary.ts`，SP 词条的出处）：`2 failed`
19. `也这样合并，见「上下文并行` 改成 `也这么合并，见「上下文并行`（`src/content/topics/inference/flash-attention.mdx`，flash-attention 指向本页的一句）：`2 failed`
20. `attention 本身按序列切（Ring Attention、Ulysses），见` 改成 `attention 本身按序列切（Ring Attention 和 Ulysses），见`（`src/content/topics/distributed/tensor-parallel.mdx`，tensor-parallel 指向本页的一句）：`2 failed`
21. `（context parallel，见「上下文并行` 改成 `（context parallel；见「上下文并行`（`src/content/topics/position-encoding/rope.mdx`，rope 指向本页的括号）：`2 failed`
22. `title: '③ 第 2 轮：按顺序切时 GPU 0 空等'` 改成 `title: '③ 第 2 轮：GPU 0 空等'`（`src/components/viz/RingAttnStepper.tsx`，第 3 步的标题）：`2 failed`
23. `.crx__g2 { fill: var(--viz-latent); }` 改成 `.crx__g2 { fill: var(--accent); }`（`src/styles/viz.css`，GPU 2 的颜色和 GPU 0 一样）：`2 failed`
24. `.viz-svg .crx__hit, .viz-svg [data-hl-on] .crx__hit { fill: transparent; stroke: none; stroke-width: 0; pointer-events: all; }` 改成 `.viz-svg .crx__hit, .viz-svg [data-hl-on] .crx__hit { fill: transparent; stroke: none; pointer-events: all; }`（`src/styles/viz.css`，接指针的形状没有 stroke-width 0）：`2 failed`
25. `stroke: var(--link-hl); stroke-opacity: 1; stroke-width: 1.5px; stroke-dasharray: none; }` 改成 `stroke: var(--link-hl); stroke-opacity: 1; stroke-width: 1px; stroke-dasharray: none; }`（`src/styles/viz.css`，点亮的描边变细）：`2 failed`
26. `.viz-svg .crx__cell, .viz-svg .crx__bar, .viz-svg .crx__swatch { pointer-events: none; }` 改成 `.viz-svg .crx__bar, .viz-svg .crx__swatch { pointer-events: none; }`（`src/styles/viz.css`，看得见的格子也接指针）：`2 failed`
27. `:is(.crx__pair--skip, .crx__pair--held) { opacity: 0.25; }` 改成 `:is(.crx__pair--skip) { opacity: 0.25; }`（`src/styles/viz.css`，点亮别的 key 时「拿到但不用算」的图例不变淡）：`2 failed`
28. `stroke-opacity: 1; stroke-dasharray: 2 2; }` 改成 `stroke-opacity: 1; stroke-dasharray: 3 2; }`（`src/styles/viz.css`，虚线框的虚线变了）：`2 failed`
29. `那一页的 $N$ 也是卡数（上下文并行一组里的），$s$ 也是序列长度，$j$ 是 ring 的第几轮` 改成 `那一页的 $N$ 也是卡数，$s$ 也是序列长度，$j$ 是 ring 的第几轮`（`src/content/topics/distributed/zero-fsdp.mdx`，zero-fsdp 记号的另一半）：`2 failed`
30. `那一页的 $N$ 也是卡数（上下文并行一组里的），$r$ 也是卡的序号` 改成 `那页的 $N$ 也是卡数（上下文并行一组里的），$r$ 也是卡的序号`（`src/content/topics/distributed/collectives-ddp.mdx`，collectives-ddp 记号的另一半）：`2 failed`
31. `那一页的 $N$ 是上下文并行一组里的卡数` 改成 `那一页的 $N$ 是一组里的卡数`（`src/content/topics/distributed/activation-recompute.mdx`，activation-recompute 记号的另一半）：`2 failed`
32. `那一页的 $c$ 是一块的 token 数` 改成 `那一页的 $c$ 是块的大小`（`src/content/topics/distributed/pipeline-parallel.mdx`，pipeline-parallel 记号的另一半）：`2 failed`
33. `$V$ 是 attention 的值投影，$j$ 是 ring 的第几轮）` 改成 `$V$ 是 attention 的值投影）`（`src/content/topics/distributed/tensor-parallel.mdx`，tensor-parallel 记号里本页的 $j$）：`2 failed`

`related` 不在这张表里：只在一边去掉本页，构建就失败（`related` 必须双向），轮不到 spec。

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  153 passed (153)`、`Tests  1553 passed (1553)`（和 Task 3 一样）；pytest `1524 passed`（多了 `test_context_parallel.py` 的 25 个）；`142 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（没有这个 venv 就跳过）
Expected：`1524 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1934 passed`、`12 skipped`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 216、对比 123、计算 114、开放 121、手撕 94，共 668 题（多了本页的 5 道）。

Run: `python3 -c 'import re;s=open("dist/index.html",encoding="utf-8").read();t=re.sub(r"<[^>]+>"," ",s);t=re.sub(r"\s+"," ",t);[print(m) for m in re.findall(r"(分布式训练 / Infra) (\d+ 个知识点 · \d+ 题|待补充)",t)]'`
Expected：`('分布式训练 / Infra', '6 个知识点 · 34 题')`。

Run: `command grep -c "unrecognized\|strict mode" <(npm run build 2>&1)`
Expected：`0`。

Run: `command grep -n "缩小\|少了*[ 0-9.]*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少\|乘以\|单作者\|省了*[ 0-9.]*倍\|慢了*[ 0-9.]*倍" src/content/topics/distributed/context-parallel.mdx solutions/distributed/context_parallel.py solutions/distributed/test_context_parallel.py tests/e2e/context-parallel.spec.ts`
Expected：没有输出。

Run: `command grep -n '@step:[0-9]* .*：' solutions/distributed/context_parallel.py`
Expected：没有输出。

本页按 id 引用的论文都在 `papers` 里，`papers` 里的每一篇正文都引到了，2026 年 6 月以后的 id 只出现在答案里：

```bash
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))))' src/content/topics/distributed/context-parallel.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}|s44443",s))))' src/content/topics/distributed/context-parallel.mdx
```

Expected：`context-parallel.mdx [] []`，第二行 `[]`。

每句话最多一个全角冒号：

Run: `python3 .superpowers/sdd/10c-logs/colons.py src/content/topics/distributed/context-parallel.mdx src/content/topics/distributed/tensor-parallel.mdx src/content/topics/inference/flash-attention.mdx src/content/topics/position-encoding/rope.mdx solutions/distributed/context_parallel.py solutions/distributed/test_context_parallel.py`
Expected：每个 mdx 文件后面是 `[]`，py 文件没有输出。

页面里的全大写缩写都登记过（`CP` 是本任务登记的，`SP`、`TP` 是 15a 的，`PP` 是 Task 2 的；`USP`、`ATAC` 写在反引号里）：

Run: `python3 -I .superpowers/sdd/15b-logs/scripts/abbrmdx.py src/data/glossary.ts src/content/topics/distributed/context-parallel.mdx src/content/topics/distributed/tensor-parallel.mdx src/content/topics/inference/flash-attention.mdx src/content/topics/position-encoding/rope.mdx src/content/topics/distributed/zero-fsdp.mdx src/content/topics/distributed/collectives-ddp.mdx src/content/topics/distributed/activation-recompute.mdx src/content/topics/distributed/pipeline-parallel.mdx`
Expected：每个文件后面都是 `[]`。

- [ ] **Step 12: 量公式、代码块和图**

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs distributed/context-parallel/ distributed/tensor-parallel/ inference/flash-attention/ position-encoding/rope/ distributed/activation-recompute/; done`
Expected：两种配色一样。本页 `tables=[] displays=4 cut=0 minDisplaySlack=461 pageOverflow=0`，390 下 `pageOverflow=0 scrollingDisplays=0`；tensor-parallel（`tables=[{"cw":760,"nat":709,"slack":51}] displays=6 cut=0 minDisplaySlack=452`）、flash-attention（`displays=10 cut=0 minDisplaySlack=419`）、rope（`displays=4 cut=0 minDisplaySlack=445`）、activation-recompute（`displays=7 cut=0 minDisplaySlack=422`）都和以前一样，390 下都是 `pageOverflow=0 scrollingDisplays=0`。这几页本任务只加一句话或「相关」里的一项，不动式子和表。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs distributed/context-parallel/ distributed/tensor-parallel/ inference/flash-attention/ position-encoding/rope/ distributed/`
Expected：1280 下五页都是 `scrollingPre=[] scrollingAc=[]`。390 下本页答案里的代码块多出 380px、AnnotatedCode 多出 316px，tensor-parallel（380、249px）、flash-attention（175、273px）、rope（285、273px）和以前一样，都在自己的框里滚动，不算问题（D62）；模块页 `scrollingPre=[] scrollingAc=[]`。

Run: `ORIGIN=http://127.0.0.1:4399/ ALL=1 node .superpowers/sdd/15b-logs/scripts/slack390all.mjs distributed/context-parallel/`
Expected：`displays=4 min390=51`，四个式子的余量依次是 56、125、119、51px，没有 `LOW` 行。最窄的是两种切法的块数那一组。三种切法的通信量那一组用短标签（`\text{序列并行}`、`\text{Ulysses}`、`\text{Ring}`）；规划时第一版写的是长名字，390 下多出 52px。

Run: `ORIGIN=http://127.0.0.1:4399/ STEPS=5 node .superpowers/sdd/15b-logs/scripts/svgfit.mjs figure.viz-stepper distributed/context-parallel/`
Expected：五步各一行，1280 下都是 `texts=62 pageOverflow=0 svgWidth=704`，390 下都是 `texts=62 pageOverflow=0 svgWidth=294`，下面没有别的行（每一步的读数和格子由 spec 查）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/15b-logs/scripts/acwide.mjs distributed/context-parallel/`
Expected：一个代码框，`"cw": 758`、`"sw": 758`（不滚动），`"wide": []`。最长的一行 88 个字符。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/15b-logs/scripts/inlinew.mjs distributed/context-parallel/ distributed/tensor-parallel/ inference/flash-attention/ position-encoding/rope/ distributed/activation-recompute/`
Expected：390 下展开全部答案，五页都是 `overflowing=0`（本页 243 个行内式子，最宽的 `h_{kv} = h\,a_{kv}/a` 到 308px，框 350px）。

- [ ] **Step 13: 人工看一遍**

1280 和 390、亮色和暗色各看一遍：「图示」是 Task 3 的分步图，第 1 步按顺序切每卡 1 / 5 / 9 / 13 个整块、头尾配对每卡 7 个，最后一步按顺序切 14 块的时间、头尾配对 8 块。指着代码里挂了 key 的四行，图里对应的那一种块（两张网格和条里的那一段）和读数行亮起来；指着一格、一个对角块的下三角或条里的一段，同一种块描 1.5px 的高亮色、读数行有底色，对角块的右上半指上去什么也不亮。「推导」一节三种做法的通信量那个式子在 390 下不滚动。tensor-parallel、flash-attention 指过来的两句和两处「记号」、rope 的括号各读一遍，pipeline-parallel 的「相关」里有本页。

- [ ] **Step 14: 提交**

```bash
git add solutions/distributed/context_parallel.py solutions/distributed/test_context_parallel.py src/content/topics/distributed/context-parallel.mdx tests/e2e/context-parallel.spec.ts src/data/glossary.ts src/content/topics/distributed/tensor-parallel.mdx tests/e2e/tensor-parallel.spec.ts src/content/topics/inference/flash-attention.mdx tests/e2e/flash-attention.spec.ts src/content/topics/position-encoding/rope.mdx src/content/topics/distributed/pipeline-parallel.mdx tests/e2e/pipeline-parallel.spec.ts src/content/topics/distributed/zero-fsdp.mdx tests/e2e/zero-fsdp.spec.ts src/content/topics/distributed/collectives-ddp.mdx src/content/topics/distributed/activation-recompute.mdx README.md
git commit -m "feat: context-parallel topic, the sixth page of the distributed module, with the three ways of cutting a sequence across GPUs as their papers write them (Megatron's sequence parallelism, 2205.05198 v1 §4.2.2, cutting only the LayerNorm and dropout around attention with 2 all-gathers and 2 reduce-scatters a layer forward; DeepSpeed Ulysses, 2309.14509 v2 §3.1–§3.2, one all-to-all before attention and one after, 4Nh/P per link and Megatron's P times that; Ring Attention, 2310.01889 v4 §3 and algorithm 1, Q staying put and K, V passed N − 1 times round the ring, the permutation invariance of the inner loop, the overlap rule 4dc²/F ≥ 4cd/B so c ≥ F/B, table 2's 1.0K and 6.2K for A100 over NVLink and v4's printed 24.5K and 149.5K for InfiniBand where F/B is 24,960, the factor 6 not derived), the page's per-GPU forward volumes 4(t − 1)/t·sh, (N − 1)/N·s/N·(2h + 2h_kv) and 2(N − 1)/N·s·h_kv (3.5sh, 0.4375sh and 1.75sh at N = t = 8), the lse merge written as the flash-attention page's split-KV merge and torch's sigmoid/logsigmoid form shown equal, 2105.13120 v3's two rings with full score rows, the causal load as the page derives it (2N chunks, 4r + 1 full blocks and 2 diagonal ones contiguously against 2N − 1 head-tail, 4N − 2 against 2N blocks of time when every round waits for its busiest GPU, 2311.09431 v1 §1, a block twice as large to hide the transfer under head-tail), the calc answer for 2407.21783 v3 table 4's 16-way CP at 131,072 tokens (61 and 1 full blocks, 62 against 32, 1.9375 = 2 − 1/16, 33,558,528, 1,040,191,488 and 536,875,008 query-key pairs; v1 and v2 print DP 4), Llama 3's head-tail chunks and all-gathered K, V with its two reasons (§3.3.2), 2405.07719 v5's head limit, Llama 3 8B's 8 KV heads, the 8 × 2 mesh, the 「nearly 7 times」 (3.5 against 0.5 blocks, the page's count), table 2's 8/N, 4 and 10 units, GQA's 1/G and tip 7's group order, GQA replication of K, V heads and Ulysses at most a/t under tensor parallelism (both the page's), 2605.08524 v1's abstract, torch 2.12.0 and 2.15.0's experimental context_parallel (all-gather by default, set_rotate_method('alltoall') still a ring pass, dK and dV always passed that way, load balancing on by default and non-causal attention then refused), and five 2026 papers only in follow-ups (2612.04363, 2606.08476, 2609.33133, 2607.01817 and the ATAC journal paper, doi 10.1007/s44443-026-00910-4, title only); a notation paragraph defining N, r, j, s, h, a, a_kv, h_kv, t, Q, K, V, q, k, c, o, lse, F and β and naming tensor-parallel's V and j, flash-attention's N, d and s, params-flops' N, T, d and H, zero-fsdp's N, β, k, s and j, collectives-ddp's N, s, k and j and activation-recompute's k; RingAttnStepper in the figure section with a warning callout that it is a sketch, the figure-anchored compare question, and a NumPy solution (contiguous_layout, head_tail_layout, block_attention, merge, block_kind, ring_attention, ulysses_all_to_all and its inverse) tested for N = 1 to 8 on both layouts with chunks of 1 and 3 tokens against unsplit causal attention per GPU (worst 2.2e-15) and without the mask, scores up to an lse of 861, the ring log (sources, sends, every block on or below the diagonal once, none above, 4r + 1 and 2N − 1, 4N − 2 and 2N, the volume), the merge in three orders and pairwise against the whole, against flash_attention.py's merge_partials loaded by path and torch's formula, a fully masked block's 0/0 and two (0, −∞) giving nan, Ulysses round trips and MHA, GQA and MQA bitwise equal to the unsplit attention with the all-to-all volumes, the calc and compare numbers, table 2's 1040 and 24,960, torch read with inspect and one private _HeadTailLoadBalancer call (no process group), the guards on both sides, unchanged inputs and the figure twins equal to src/lib/cp-ring.ts and its unit test's tables with the same messages (78 mutations killed on both Pythons), and E2E pinning every step's counter, title, aria-label, cell states and readouts, the code lines lighting their kind of block, every kind of shape taking the pointer on its own extent with elementFromPoint first at 1280 and 390 in both themes (the diagonal block's upper half not), the colours, the lit 1.5px --link-hl strokes and the hit shapes' stroke-width 0, the second tap turning it off, no stray labels at any step, every number in the answers item by item, the derivation's formulas, the window papers only in answers and the pointers (33 E2E mutations killed); CP registered in the glossary and SP's last sentence now quotes 2309.14509 v2's §1 and figure 2, tensor-parallel and flash-attention point here and name this page's V, j and N in their notation, zero-fsdp, collectives-ddp, activation-recompute and pipeline-parallel name this page's letters in theirs as this page names their N, s, j, k, r and c, rope's parenthesis points here, tensor-parallel, flash-attention and pipeline-parallel list it as related, the module page lists six pages and the home tile reads 6 topics and 34 questions, README lists the keys and the solution (Vitest 153 files / 1553, pytest 1524 on torch 2.12.0 and 2.15.0, 142 pages)"
```

---

### Task 5: expert-parallel 的分步图（`EpA2aStepper`）

**推荐模型：** standard（三个新文件照抄；CSS 末尾追加；README 一处按原文替换）

**Files:**
- Create: `src/lib/ep-a2a.ts`、`src/components/viz/EpA2aStepper.tsx`、`tests/unit/ep-a2a.test.tsx`
- Modify: `src/styles/viz.css`（末尾、Task 3 的那一节后面追加 `eax__` 一节）、`README.md`（图组件清单，`AbsPosExplorer` 那一条的前面，Task 1、Task 3 加的两条后面）

**Interfaces:**
- Consumes：`Stepper`（`StepDef` 的 `title`、`caption`；只收步，没有开关）、`Board`、全站的联动高亮（和 Task 1、Task 3 一样的用法）。不读别的 lib：路由表是本图自己的假设数据，Task 6 的 Python 孪生照抄。
- Produces：
  - `src/lib/ep-a2a.ts`：设定 `EA_G`（4 张卡）、`EA_E`（8 个 expert）、`EA_K`（每个 token 选 2 个）、`EA_T`（16 个 token）、`EA_EPG`（每张卡 2 个 expert）、`EA_TPG`（每张卡 4 个 token）、`EA_HIDDEN`（7168，DeepSeek-V3 的隐藏维度）、`EA_NBYTES`（2，BF16）、`EA_CF`（1，只画容量线）、`EA_FEAT`（0，第 ⑥ 步讲 t0 的门）、`EA_LOGITS`（16 × 8 的假设打分，偏向 e2）；`eaSoftmax(row)`、`EaRoute` 和 `eaRoute(logits, k)`（每行 softmax，取最大的 k 个，一样大时取编号小的，再在这 k 个上归一化，返回 `idx`、`prob`、`gate`）、`EA_ROUTE`、`eaGpuOf(e)`（$\lfloor e/2\rfloor$）、`eaHomeOf(t)`（$\lfloor t/4\rfloor$）、`eaSendCounts(idx)`（4 × 4 的份数矩阵，行发列收）、`eaTranspose`、`eaExpertLoads(idx)`、`eaRowSums`、`eaColSums`、`eaLocal`（对角线的和）、`eaWire`（不在对角线上的和）、`eaCapacity(t, e, k, cf)`（$\lceil cf\cdot k\cdot t/e\rceil$）、`eaKiB(copies)`（每份 14 KiB，数和单位之间是不断行的空格，只收非负整数）、`eaF3(x)`（`toFixed(3)`，只收 $[0, 1]$）、`EaReadouts` 和 `eaReadouts()`（`copies`、`perExpert`、`perGpu`、`send`（四行，各是「2 / 4 / 1 / 1」的写法）、`local`、`wire`、`copyKiB`、`wireKiB`、`recvGpu`、`recvN`、`recvKiB`、`recvMean`、`experts`、`gpus`、`busyGpu`、`busyN`、`ratio`、`cap`、`over`、`backGpu`、`backN`、`p1`、`p2`、`w1`、`w2`、`a2a`、`wire4`、`wire4KiB`、`perTok`）、`EA_STEP_COUNT`（7）、`EaMat`（`'none' | 'dispatch' | 'combine' | 'bwd'`）、`EaShown` 和 `eaShown(step)`（`perm` 从第 ② 步起，`mat` 是 ①② `none`、③④ `dispatch`、⑤⑥ `combine`、⑦ `bwd`，`expert` 从第 ④ 步起，`out` 从第 ⑥ 步起）、`eaMatrix(mat)`（`bwd` 和 `dispatch` 一样，`combine` 是转置）、几何 `EAX`（`W` 400、`H` 252，四张卡的面板从 `PX` 4 起每 `PSTEP` 100 一张，token 一列 `TW` 20 宽、间距 `TSTEP` 24，两格的上边 `CELL_Y` 26、40，段 `PERM_Y` 67、每份 `UNIT` 11.5、段间 `SGAP` 1.5，输出 `OUT_Y` 97，矩阵从 `MX` 40、`MY` 140 起、格子 `MW` 28 × `MH` 16，柱从 `EX` 186 起、`BW` 16 宽、每份 `EUNIT` 7 高、底在 `BASE` 210，图例 `LEGEND_Y` 246）、`eaxTokX(t)`、`EaxSeg` 和 `eaxSegs(g, send)`（份数是 0 的段不画）、`eaxMatX(j)`、`eaxMatY(i)`、`eaxBarX(e)`、`eaxBarY(n)`（越界都抛错，错误信息是英文，Task 6 的 Python 孪生照抄）。
  - `src/components/viz/EpA2aStepper.tsx`：命名导出 `EA_STEPS`（7 步的标题和说明）、`EA_ARIA`（每一步给读屏的说明）、`EpA2aFigure({ step })`，默认导出 `EpA2aStepper`（页面里用 `client:visible`）。画板的 `aria-label` 是「专家并行第 n 步：标题；说明」。
  - 联动 key：`route`（token 的格子）、`permute`（按目的卡排好的段）、`dispatch`、`combine`、`bwd`（份数矩阵的格子，同一个矩阵的 key 跟着步走）、`expert`（每个 expert 的柱）、`unpermute`（输出的格子），各有一行读数；Task 6 的解法给每个 key 挂一到两行代码。每个看得见的格子后面画一个一样大的透明矩形接指针（`eax__hit`，在同一组里），最窄的段 10 宽。
  - 类名（Task 6 的 E2E 用）：`eax`（`data-step` 从 0 起，`data-mat`）、`eax__head`、`eax__sw`、`eax__gpu`、`eax__tok`、`eax__route`、`eax__cell`（`--local`）、`eax__ctext`、`eax__hit`、`eax__title`、`eax__perm`、`eax__seg`（`--local`）、`eax__out`、`eax__ocell`、`eax__mat`、`eax__mcell`（`--local`）、`eax__label`、`eax__sum`、`eax__exp`、`eax__bar`、`eax__count`、`eax__cap`、`eax__elabel`、`eax__glabel`（`--max`）、`eax__key`、`eax__chip`、`eax__name`、`eax__read`、`eax__row`、`eax__note`，颜色类 `eax__c0` 到 `eax__c3`（expert 所在的卡），读数的 `b[data-v]`（`eaReadouts` 的 key，`send` 写成 `send0` 到 `send3`）。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/ep-a2a.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import EpA2aStepper, { EA_ARIA, EA_STEPS, EpA2aFigure } from '../../src/components/viz/EpA2aStepper';
import {
  EA_CF,
  EA_E,
  EA_EPG,
  EA_FEAT,
  EA_G,
  EA_HIDDEN,
  EA_K,
  EA_LOGITS,
  EA_NBYTES,
  EA_ROUTE,
  EA_STEP_COUNT,
  EA_T,
  EA_TPG,
  EAX,
  eaCapacity,
  eaColSums,
  eaExpertLoads,
  eaF3,
  eaGpuOf,
  eaHomeOf,
  eaKiB,
  eaLocal,
  eaMatrix,
  eaReadouts,
  eaRoute,
  eaRowSums,
  eaSendCounts,
  eaShown,
  eaSoftmax,
  eaTranspose,
  eaWire,
  eaxBarX,
  eaxBarY,
  eaxMatX,
  eaxMatY,
  eaxSegs,
  eaxTokX,
} from '../../src/lib/ep-a2a';

/** 「~」写不断行的空格 */
const nb = (s: string) => s.replaceAll('~', '\u00a0');
const render = (step: number) => renderToStaticMarkup(<EpA2aFigure step={step} />);
const STEPS = [0, 1, 2, 3, 4, 5, 6] as const;
interface R {
  cls: string;
  x: number;
  y: number;
  w: number;
  h: number;
}
const rects = (html: string): R[] =>
  [...html.matchAll(/<rect class="([^"]+)" x="([^"]+)" y="([^"]+)" width="([^"]+)" height="([^"]+)"/g)].map((m) => ({ cls: m[1], x: Number(m[2]), y: Number(m[3]), w: Number(m[4]), h: Number(m[5]) }));
/** 一组联动的图元（组里没有嵌套的 g） */
const group = (html: string, cls: string) => {
  const m = new RegExp(`<g class="${cls}" data-hl="([^"]+)">([\\s\\S]*?)</g>`).exec(html);
  return m ? { key: m[1], body: m[2] } : null;
};
const texts = (html: string, cls: string) => [...html.matchAll(new RegExp(`<text class="${cls}"[^>]*>([^<]*)</text>`, 'g'))].map((m) => m[1]);
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const strip = (s: string) => s.replace(/<[^>]+>/g, '');
const geo = (r: R) => [r.x, r.y, r.w, r.h];

// 图里的路由、份数矩阵、每个 expert 的份数，按 EA_LOGITS 手算一遍写死（e 在 GPU ⌊e/2⌋，t 在 GPU ⌊t/4⌋）
const ROUTE = [[2, 0], [2, 4], [3, 1], [6, 3], [2, 7], [0, 3], [2, 5], [6, 0], [2, 6], [3, 2], [4, 0], [7, 2], [2, 1], [5, 6], [3, 4], [7, 2]];
const SEND = [
  [2, 4, 1, 1],
  [2, 3, 1, 2],
  [1, 4, 1, 2],
  [1, 3, 2, 2],
];
const LOADS = [4, 2, 9, 5, 3, 2, 4, 3];
const gpuOf = (e: number) => Math.floor(e / 2);
const homeOf = (t: number) => Math.floor(t / 4);
const MATS = ['none', 'none', 'dispatch', 'dispatch', 'combine', 'combine', 'bwd'] as const;
const ROWS = [['route'], ['route', 'permute'], ['route', 'permute', 'dispatch'], ['route', 'permute', 'dispatch', 'expert'], ['route', 'permute', 'dispatch', 'expert', 'combine'], ['route', 'permute', 'dispatch', 'expert', 'combine', 'unpermute'], ['route', 'permute', 'dispatch', 'expert', 'combine', 'unpermute', 'bwd']];
const READS: Record<string, string> = {
  copies: '32',
  perExpert: '4',
  perGpu: '8',
  send0: '2 / 4 / 1 / 1',
  send1: '2 / 3 / 1 / 2',
  send2: '1 / 4 / 1 / 2',
  send3: '1 / 3 / 2 / 2',
  local: '8',
  wire: '24',
  copyKiB: nb('14~KiB'),
  wireKiB: nb('336~KiB'),
  recvGpu: nb('GPU~1'),
  recvN: '11',
  recvKiB: nb('154~KiB'),
  recvMean: '6',
  experts: '4 / 2 / 9 / 5 / 3 / 2 / 4 / 3',
  gpus: '6 / 14 / 5 / 7',
  busyGpu: nb('GPU~1'),
  busyN: '14',
  ratio: '1.75',
  cap: '4',
  over: '6',
  backGpu: nb('GPU~1'),
  backN: '11',
  p1: '0.437',
  p2: '0.161',
  w1: '0.731',
  w2: '0.269',
  a2a: '4',
  wire4: '96',
  wire4KiB: nb('1344~KiB'),
  perTok: nb('84~KiB'),
};
/** 每一行读数显示从第几步起 */
const ROW_TEXT: Record<string, string> = {
  route: nb('16~个 token 各选 2~个 expert，一共 32~份；8~个 expert 平均各 4~份，4~张卡平均各 8~份'),
  permute: nb('每张卡发给 GPU~0 / 1 / 2 / 3 的份数：GPU~0 2 / 4 / 1 / 1，GPU~1 2 / 3 / 1 / 2，GPU~2 1 / 4 / 1 / 2，GPU~3 1 / 3 / 2 / 2'),
  dispatch: nb('dispatch：对角线上的 8~份留在本卡，24~份过网络，每份 14~KiB（7168~个 BF16），共 336~KiB；从别的卡收得最多的是 GPU~1，11~份（154~KiB），平均每张卡 6~份'),
  expert: nb('每个 expert 收到 4 / 2 / 9 / 5 / 3 / 2 / 4 / 3~份，每张卡 6 / 14 / 5 / 7~份；GPU~1 要算 14~份，是平均的 1.75~倍；容量因子取 1 时 C = 4，超出的有 6~份'),
  combine: nb('combine：份数矩阵是 dispatch 的转置，往别的卡发得最多的是 GPU~1，11~份；过网络的份数、字节数和 dispatch 一样'),
  unpermute: nb('t0 的门：softmax 以后 e2 0.437、e0 0.161，只留这两个、再除以它们的和，得 0.731、0.269；y0 就是 e2、e0 的输出按这两个权重相加（e2 那份从 GPU~1 回来，e0 那份没离开 GPU~0）'),
  bwd: nb('训练时每层每一步 4~次 all-to-all，过网络 96~份、1344~KiB，平均每个 token 84~KiB'),
};
const TITLES = [
  '① 路由：每个 token 选 2 个 expert',
  '② permute：按目的卡排好',
  '③ dispatch：一次 all-to-all',
  '④ expert 计算：最忙的卡决定这一层多久',
  '⑤ combine：反方向再一次 all-to-all',
  '⑥ unpermute：放回原位，按门权重加起来',
  '⑦ 反向：再两次 all-to-all',
];
const ARIA = [
  nb('16~个 token 各选 2~个 expert，一共 32~份'),
  nb('发给四张卡的份数 GPU~0 2 / 4 / 1 / 1，GPU~1 2 / 3 / 1 / 2，GPU~2 1 / 4 / 1 / 2，GPU~3 1 / 3 / 2 / 2'),
  nb('8~份留在本卡，24~份过网络，共 336~KiB；GPU~1 从别的卡收 11~份'),
  nb('每张卡算 6 / 14 / 5 / 7~份，GPU~1 最忙，是平均的 1.75~倍；容量 4 时超出 6~份'),
  nb('份数矩阵是 dispatch 的转置，GPU~1 往别的卡发 11~份'),
  't0 的门权重 0.731、0.269',
  nb('每层每一步 4~次 all-to-all，过网络 96~份、1344~KiB'),
];

describe('ep-a2a data: 4 GPUs, 8 experts, 16 tokens, top-2', () => {
  it('the setting, the logits and the routing they give', () => {
    expect([EA_G, EA_E, EA_K, EA_T, EA_EPG, EA_TPG, EA_HIDDEN, EA_NBYTES, EA_CF, EA_FEAT]).toEqual([4, 8, 2, 16, 2, 4, 7168, 2, 1, 0]);
    expect(EA_LOGITS).toHaveLength(16);
    for (const r of EA_LOGITS) expect(r).toHaveLength(8);
    expect(EA_ROUTE.idx).toEqual(ROUTE);
    // 每行第一选择比第二选择高 0.3 以上，第二选择比别的高 0.3 以上，没有并列
    for (const [t, r] of EA_LOGITS.entries()) {
      const [a, b] = ROUTE[t];
      const rest = r.filter((_, e) => e !== a && e !== b);
      expect(r[a] - r[b]).toBeGreaterThanOrEqual(0.3 - 1e-12);
      expect(r[b] - Math.max(...rest)).toBeGreaterThanOrEqual(0.3 - 1e-12);
    }
  });
  it('the gate: softmax over all 8 experts, the top 2, renormalised over those 2', () => {
    const p = eaSoftmax(EA_LOGITS[0]);
    expect(p.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 14);
    expect(EA_ROUTE.prob[0][0]).toBeCloseTo(0.43665882361511, 12);
    expect(EA_ROUTE.prob[0][1]).toBeCloseTo(0.16063780401411, 12);
    expect(EA_ROUTE.prob[0]).toEqual([p[2], p[0]]);
    // 在选中的两个上归一化：e2 和 e0 的 logits 差 1，门权重是 σ(1) 和 σ(−1)
    expect(EA_ROUTE.gate[0][0]).toBeCloseTo(1 / (1 + Math.exp(-1)), 14);
    expect(EA_ROUTE.gate[0][1]).toBeCloseTo(1 / (1 + Math.exp(1)), 14);
    for (const [t, g] of EA_ROUTE.gate.entries()) {
      expect(g[0] + g[1]).toBeCloseTo(1, 14);
      expect(g[0] / g[1]).toBeCloseTo(EA_ROUTE.prob[t][0] / EA_ROUTE.prob[t][1], 12);
      expect(g[0]).toBeGreaterThan(g[1]);
    }
    // 一样大时取编号小的；k = 1 时门恒为 1
    expect(eaRoute([[0, 1, 1, 0]], 2).idx).toEqual([[1, 2]]);
    expect(eaRoute([[1, 1, 1, 1]], 3).idx).toEqual([[0, 1, 2]]);
    expect(eaRoute([[0.5, 2, 1]], 1)).toEqual({ idx: [[1]], prob: [[eaSoftmax([0.5, 2, 1])[1]]], gate: [[1]] });
  });
  it('the placement: expert e on GPU ⌊e/2⌋, token t on GPU ⌊t/4⌋', () => {
    expect(Array.from({ length: 8 }, (_, e) => eaGpuOf(e))).toEqual([0, 0, 1, 1, 2, 2, 3, 3]);
    expect(Array.from({ length: 16 }, (_, t) => eaHomeOf(t))).toEqual([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]);
  });
  it('the send matrix, its transpose, the loads, the local and wire copies and the capacity', () => {
    const s = eaSendCounts(ROUTE);
    expect(s).toEqual(SEND);
    expect(eaTranspose(s)).toEqual([
      [2, 2, 1, 1],
      [4, 3, 4, 3],
      [1, 1, 1, 2],
      [1, 2, 2, 2],
    ]);
    expect(eaRowSums(s)).toEqual([8, 8, 8, 8]);
    expect(eaColSums(s)).toEqual([6, 14, 5, 7]);
    expect(eaExpertLoads(ROUTE)).toEqual(LOADS);
    expect([eaLocal(s), eaWire(s)]).toEqual([8, 24]);
    // 一个不对称的小例子：看出行和列有没有弄反
    expect(eaWire([[1, 2], [3, 4]])).toBe(5);
    expect(eaColSums([[1, 2], [3, 4]])).toEqual([4, 6]);
    expect(eaCapacity(16, 8, 2, 1)).toBe(4);
    expect(eaCapacity(10, 8, 2, 1.25)).toBe(4); // ⌈3.125⌉
    expect(eaCapacity(16, 8, 1, 1)).toBe(2);
    expect(eaCapacity(16, 3, 2, 1)).toBe(11); // ⌈10.67⌉
  });
  it('the formats: KiB from copies, three decimals in [0, 1]', () => {
    expect([0, 1, 24, 96].map(eaKiB)).toEqual(['0~KiB', '14~KiB', '336~KiB', '1344~KiB'].map(nb));
    expect(eaKiB(1)).toBe(`${(EA_HIDDEN * EA_NBYTES) / 1024}\u00a0KiB`);
    expect([0, 1, 0.4366, 0.0005001].map(eaF3)).toEqual(['0.000', '1.000', '0.437', '0.001']);
  });
  it('the guards, with their messages', () => {
    expect(() => eaSoftmax([])).toThrow('a row of finite logits, got ');
    expect(() => eaSoftmax([1, Number.NaN])).toThrow('a row of finite logits, got 1, NaN');
    expect(() => eaRoute([], 2)).toThrow('at least one token, got 0');
    expect(() => eaRoute([[1, 2], [1]], 1)).toThrow('every token has the same number of logits');
    for (const k of [0, 9, 1.5]) expect(() => eaRoute(EA_LOGITS, k)).toThrow(`k must be an integer in [1, 8], got ${k}`);
    expect(() => eaRoute([[1, Infinity]], 1)).toThrow('a row of finite logits, got 1, Infinity');
    for (const e of [-1, 8, 1.5]) expect(() => eaGpuOf(e)).toThrow(`an expert in [0, 7], got ${e}`);
    for (const t of [-1, 16, 0.5]) expect(() => eaHomeOf(t)).toThrow(`a token in [0, 15], got ${t}`);
    expect(() => eaSendCounts(ROUTE.slice(1))).toThrow('one row per token (16), got 15');
    expect(() => eaSendCounts([[8, 0], ...ROUTE.slice(1)])).toThrow('an expert in [0, 7], got 8');
    expect(() => eaExpertLoads([[2, -1]])).toThrow('an expert in [0, 7], got -1');
    expect(() => eaCapacity(0, 8, 2, 1)).toThrow('tokens, experts and k must be positive integers, got 0, 8, 2');
    expect(() => eaCapacity(16, 8.5, 2, 1)).toThrow('tokens, experts and k must be positive integers, got 16, 8.5, 2');
    expect(() => eaCapacity(16, 8, 0, 1)).toThrow('tokens, experts and k must be positive integers, got 16, 8, 0');
    for (const cf of [0, -1, Infinity, Number.NaN]) expect(() => eaCapacity(16, 8, 2, cf)).toThrow(`the capacity factor must be a positive finite number, got ${cf}`);
    for (const c of [-1, 1.5]) expect(() => eaKiB(c)).toThrow(`copies must be a non-negative integer, got ${c}`);
    for (const x of [-0.001, 1.001, Number.NaN]) expect(() => eaF3(x)).toThrow(`a probability in [0, 1], got ${x}`);
    for (const s of [-1, 7, 1.5]) expect(() => eaShown(s)).toThrow(`step must be an integer in [0, 6], got ${s}`);
    expect(() => eaMatrix('none')).toThrow('no matrix at mat = none');
    for (const g of [-1, 4]) expect(() => eaxSegs(g, SEND)).toThrow(`a GPU in [0, 3], got ${g}`);
    for (const n of [-1, 0.5]) expect(() => eaxBarY(n)).toThrow(`copies must be a non-negative integer, got ${n}`);
    expect(() => render(7)).toThrow('step must be an integer in [0, 6], got 7');
  });
  it('the readouts, every one', () => {
    const { send, ...rest } = eaReadouts();
    expect({ ...rest, send0: send[0], send1: send[1], send2: send[2], send3: send[3] }).toEqual(READS);
    // 门权重和概率离三位小数的四舍五入中点都远：最近的是 0.43666 离 0.4365 差 0.00016
    for (const x of [...EA_ROUTE.prob[0], ...EA_ROUTE.gate[0]]) expect(Math.abs(((x * 1000) % 1) - 0.5)).toBeGreaterThan(0.1);
  });
  it('what each step shows and which matrix', () => {
    expect(EA_STEP_COUNT).toBe(7);
    expect(STEPS.map((s) => eaShown(s))).toEqual(
      MATS.map((mat, s) => ({ perm: s >= 1, mat, expert: s >= 3, out: s >= 5 })),
    );
    expect(eaMatrix('dispatch')).toEqual(SEND);
    expect(eaMatrix('bwd')).toEqual(SEND);
    expect(eaMatrix('combine')).toEqual(eaTranspose(SEND));
  });
  it('the geometry helpers', () => {
    expect(EAX).toMatchObject({ W: 400, H: 252, PX: 4, PSTEP: 100, PW: 92, TW: 20, TSTEP: 24, CELL_H: 12, PERM_Y: 67, PERM_H: 14, UNIT: 11.5, SGAP: 1.5, OUT_Y: 97, OUT_H: 12, MX: 40, MSTEP: 30, MW: 28, MY: 140, MYSTEP: 18, MH: 16, EX: 186, ESTEP: 54, EPAIR: 20, BW: 16, EUNIT: 7, BASE: 210 });
    expect(EAX.CELL_Y).toEqual([26, 40]);
    expect(Array.from({ length: 16 }, (_, t) => eaxTokX(t))).toEqual([4, 28, 52, 76, 104, 128, 152, 176, 204, 228, 252, 276, 304, 328, 352, 376]);
    expect(eaxSegs(0, SEND)).toEqual([
      { dst: 0, n: 2, x: 4, w: 21.5 },
      { dst: 1, n: 4, x: 27, w: 44.5 },
      { dst: 2, n: 1, x: 73, w: 10 },
      { dst: 3, n: 1, x: 84.5, w: 10 },
    ]);
    expect(eaxSegs(3, SEND).map((s) => [s.dst, s.n, s.x, s.w])).toEqual([[0, 1, 304, 10], [1, 3, 315.5, 33], [2, 2, 350, 21.5], [3, 2, 373, 21.5]]);
    // 份数是 0 的段不画
    expect(eaxSegs(1, [[8, 0, 0, 0], [0, 0, 5, 3]]).map((s) => s.dst)).toEqual([2, 3]);
    expect([0, 1, 2, 3].map(eaxMatX)).toEqual([40, 70, 100, 130]);
    expect([0, 1, 2, 3].map(eaxMatY)).toEqual([140, 158, 176, 194]);
    expect(Array.from({ length: 8 }, (_, e) => eaxBarX(e))).toEqual([186, 206, 240, 260, 294, 314, 348, 368]);
    expect([0, 4, 9].map(eaxBarY)).toEqual([210, 182, 147]);
  });
});

describe('EpA2aFigure', () => {
  it('the root’s data-step and data-mat, the aria-label and the matrix title at every step', () => {
    for (const s of STEPS) {
      const html = render(s);
      expect(html.startsWith(`<div class="eax" data-step="${s}" data-mat="${MATS[s]}">`)).toBe(true);
      expect(html).toContain(`aria-label="专家并行第 ${s + 1} 步：${TITLES[s]}；${ARIA[s]}"`);
      const title = texts(html, 'eax__title');
      const want = [s >= 1 ? '按目的卡排好、要发出去的份（格里是份数）' : null, s >= 5 ? '收回来、放回原位、按门权重加起来的输出' : null, { none: null, dispatch: 'dispatch 的份数（行发，列收）', combine: 'combine 的份数（行发，列收）', bwd: '反向第一次的份数（和 dispatch 同向）' }[MATS[s]], s >= 3 ? '每个 expert 收到的份数（虚线是容量 4）' : null].filter((x) => x !== null);
      expect(title, `step ${s}`).toEqual(want);
      expect(html).not.toContain('<!-- -->');
    }
    expect(EA_ARIA).toEqual(ARIA);
  });

  it('the panel headers, the token names and the 32 token cells with their colours, local outlines and labels', () => {
    const html = render(0);
    expect(texts(html, 'eax__gpu')).toEqual(['GPU 0 · e0 e1', 'GPU 1 · e2 e3', 'GPU 2 · e4 e5', 'GPU 3 · e6 e7']);
    expect(rects(html).filter((r) => r.cls.startsWith('eax__sw')).map((r) => [r.cls, r.x, r.y, r.w, r.h])).toEqual([0, 1, 2, 3].map((g) => [`eax__sw eax__c${g}`, 4 + 100 * g, 3, 8, 8]));
    expect(texts(html, 'eax__tok')).toEqual(Array.from({ length: 16 }, (_, t) => `t${t}`));
    const g = group(html, 'eax__route')!;
    expect(g.key).toBe('route');
    const cells = rects(g.body).filter((r) => r.cls.startsWith('eax__cell'));
    const want = ROUTE.flatMap((pair, t) => pair.map((e, slot) => ({ cls: `eax__cell eax__c${gpuOf(e)}${gpuOf(e) === homeOf(t) ? ' eax__cell--local' : ''}`, x: 4 + 100 * homeOf(t) + 24 * (t % 4), y: [26, 40][slot], w: 20, h: 12 })));
    expect(cells).toEqual(want);
    expect(cells.filter((c) => c.cls.includes('--local'))).toHaveLength(8);
    expect(texts(g.body, 'eax__ctext')).toEqual(ROUTE.flat().map((e) => `e${e}`));
  });

  it('the permuted segments from step 2 on: one per destination, coloured by it, the GPU’s own one outlined', () => {
    expect(group(render(0), 'eax__perm')).toBeNull();
    for (const s of STEPS.slice(1)) {
      const g = group(render(s), 'eax__perm')!;
      expect(g.key).toBe('permute');
      const segs = rects(g.body).filter((r) => r.cls.startsWith('eax__seg'));
      const want = SEND.flatMap((row, src) => {
        let cum = 0;
        return row.map((n, dst) => {
          const r = { cls: `eax__seg eax__c${dst}${dst === src ? ' eax__seg--local' : ''}`, x: 4 + 100 * src + cum * 11.5, y: 67, w: n * 11.5 - 1.5, h: 14 };
          cum += n;
          return r;
        });
      });
      expect(segs).toEqual(want);
      expect(texts(g.body, 'eax__ctext')).toEqual(SEND.flat().map(String));
    }
  });

  it('the matrix: dispatch at steps 3–4, its transpose at 5–6, the dispatch direction again at 7; cells coloured by the expert’s GPU, the diagonal outlined, both sums', () => {
    for (const s of [0, 1]) expect(group(render(s), 'eax__mat')).toBeNull();
    for (const s of [2, 3, 4, 5, 6]) {
      const html = render(s);
      const g = group(html, 'eax__mat')!;
      expect(g.key).toBe(MATS[s]);
      const m = MATS[s] === 'combine' ? SEND[0].map((_, j) => SEND.map((r) => r[j])) : SEND;
      const cells = rects(g.body).filter((r) => r.cls.startsWith('eax__mcell'));
      const want = m.flatMap((row, i) => row.map((_, j) => ({ cls: `eax__mcell eax__c${MATS[s] === 'combine' ? i : j}${i === j ? ' eax__mcell--local' : ''}`, x: 40 + 30 * j, y: 140 + 18 * i, w: 28, h: 16 })));
      expect(cells, `step ${s}`).toEqual(want);
      expect(texts(g.body, 'eax__ctext')).toEqual(m.flat().map(String));
      const sums = texts(html, 'eax__sum');
      const rows = m.map((r) => r.reduce((a, b) => a + b, 0));
      const cols = m[0].map((_, j) => m.reduce((a, r) => a + r[j], 0));
      expect(sums).toEqual([...rows, ...cols].map(String));
      expect(rows).toEqual(MATS[s] === 'combine' ? [6, 14, 5, 7] : [8, 8, 8, 8]);
      expect(texts(html, 'eax__label')).toEqual(['GPU 0', 'GPU 1', 'GPU 2', 'GPU 3', 'GPU 0', 'GPU 1', 'GPU 2', 'GPU 3', '发', '收']);
      // 行的名字在格子左边 4、竖直居中；列的名字在格子上面，合计在 x = 170 那一列和 y = 222 那一行
      expect(html).toContain('<text class="eax__label" x="36" y="148" text-anchor="end" dominant-baseline="central">GPU 0</text>');
      expect(html).toContain('<text class="eax__label" x="54" y="136" text-anchor="middle">GPU 0</text>');
      expect(html).toContain(`<text class="eax__sum" x="170" y="202" text-anchor="middle" dominant-baseline="central">${rows[3]}</text>`);
      expect(html).toContain(`<text class="eax__sum" x="144" y="222" text-anchor="middle">${cols[3]}</text>`);
    }
  });

  it('the expert bars from step 4 on, with the counts, the capacity line at 4, the expert and GPU labels, the busiest bold', () => {
    for (const s of [0, 1, 2]) {
      const html = render(s);
      expect(group(html, 'eax__exp')).toBeNull();
      expect(html).not.toContain('eax__cap');
      expect(html).not.toContain('eax__glabel');
    }
    for (const s of [3, 4, 5, 6]) {
      const html = render(s);
      const g = group(html, 'eax__exp')!;
      expect(g.key).toBe('expert');
      const bars = rects(g.body).filter((r) => r.cls.startsWith('eax__bar'));
      expect(bars).toEqual(LOADS.map((n, e) => ({ cls: `eax__bar eax__c${gpuOf(e)}`, x: 186 + 54 * gpuOf(e) + 20 * (e % 2), y: 210 - 7 * n, w: 16, h: 7 * n })));
      expect([...g.body.matchAll(/<text class="eax__count" x="([^"]+)" y="([^"]+)"[^>]*>([^<]*)</g)].map((m) => [Number(m[1]), Number(m[2]), m[3]])).toEqual(LOADS.map((n, e) => [186 + 54 * gpuOf(e) + 20 * (e % 2) + 8, 210 - 7 * n - 3, String(n)]));
      expect(html).toContain('<line class="eax__cap" x1="180" y1="182" x2="390" y2="182"></line>');
      expect(texts(html, 'eax__elabel')).toEqual(['e0', 'e1', 'e2', 'e3', 'e4', 'e5', 'e6', 'e7']);
      expect([...html.matchAll(/<text class="(eax__glabel[^"]*)" x="([^"]+)"[^>]*>([^<]*)</g)].map((m) => [m[1], Number(m[2]), m[3]])).toEqual([
        ['eax__glabel', 204, nb('GPU 0 6~份')],
        ['eax__glabel eax__glabel--max', 258, nb('GPU 1 14~份')],
        ['eax__glabel', 312, nb('GPU 2 5~份')],
        ['eax__glabel', 366, nb('GPU 3 7~份')],
      ]);
    }
  });

  it('the outputs from step 6 on: one per token, back in its place', () => {
    for (const s of [0, 1, 2, 3, 4]) expect(group(render(s), 'eax__out')).toBeNull();
    for (const s of [5, 6]) {
      const g = group(render(s), 'eax__out')!;
      expect(g.key).toBe('unpermute');
      expect(rects(g.body).filter((r) => r.cls === 'eax__ocell')).toEqual(Array.from({ length: 16 }, (_, t) => ({ cls: 'eax__ocell', x: 4 + 100 * homeOf(t) + 24 * (t % 4), y: 97, w: 20, h: 12 })));
      expect(texts(g.body, 'eax__ctext')).toEqual(Array.from({ length: 16 }, (_, t) => `y${t}`));
    }
  });

  it('every hit rect is exactly its own visible rect, drawn after them; no two hits overlap; all on the board', () => {
    const groups = ['eax__route', 'eax__perm', 'eax__out', 'eax__mat', 'eax__exp'];
    for (const s of STEPS) {
      const html = render(s);
      const all: { key: string; r: R }[] = [];
      for (const cls of groups) {
        const g = group(html, cls);
        if (!g) continue;
        const rs = rects(g.body);
        const vis = rs.filter((r) => r.cls !== 'eax__hit');
        const hits = rs.filter((r) => r.cls === 'eax__hit');
        expect(hits.map(geo), `${s} ${cls}`).toEqual(vis.map(geo));
        // 透明矩形都画在看得见的后面（盖在上面）
        expect(rs.findIndex((r) => r.cls === 'eax__hit')).toBe(vis.length);
        for (const r of hits) all.push({ key: g.key, r });
      }
      expect(all.length).toBe([32, s >= 1 ? 16 : 0, s >= 5 ? 16 : 0, s >= 2 ? 16 : 0, s >= 3 ? 8 : 0].reduce((a, b) => a + b, 0));
      for (const { r } of all) {
        expect(r.x).toBeGreaterThanOrEqual(0);
        expect(r.y).toBeGreaterThanOrEqual(0);
        expect(r.x + r.w).toBeLessThanOrEqual(EAX.W);
        expect(r.y + r.h).toBeLessThanOrEqual(EAX.H);
        expect(Math.min(r.w, r.h)).toBeGreaterThanOrEqual(8);
      }
      for (let i = 0; i < all.length; i++)
        for (let j = i + 1; j < all.length; j++) {
          const [a, b] = [all[i].r, all[j].r];
          const overlap = a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;
          expect(overlap, `${s}: ${geo(a)} ${geo(b)}`).toBe(false);
        }
    }
  });

  it('the readout rows: which ones at each step, their keys and every number', () => {
    for (const s of STEPS) {
      const html = render(s);
      const rows = [...html.matchAll(/<p class="eax__row" data-hl="([^"]+)">([\s\S]*?)<\/p>/g)];
      expect(rows.map((m) => m[1]), `step ${s}`).toEqual(ROWS[s]);
      for (const m of rows) expect(strip(m[2]), `${s} ${m[1]}`).toBe(ROW_TEXT[m[1]]);
    }
    const last = render(6);
    for (const [k, want] of Object.entries(READS)) expect(v(last, k), k).toBe(want);
    expect(render(6).match(/data-v="/g)).toHaveLength(Object.keys(READS).length);
  });

  it('the legend and the note', () => {
    const html = render(0);
    expect(html).toContain('<rect class="eax__chip" x="4" y="238" width="12" height="9" rx="2"></rect>');
    expect(texts(html, 'eax__name')).toEqual(['颜色是 expert 所在的卡；虚线框是 expert 就在本卡上，这一份不过网络']);
    expect(html).toContain('<p class="eax__note">示意：16 个 token 的 router 打分是假设的（偏向 e2），份数和字节数按这张表精确算出。每份是一个 token 的隐状态，按 DeepSeek-V3 的隐藏维度 7168、BF16 算是 14336 字节，就是 14 KiB（1 KiB 是 1024 字节）；第 ⑦ 步的 4 次都按 BF16 算。一个 token 选了同一张卡上的两个 expert 时算两份（t9），是上界。</p>');
  });

  it('seven steps with their titles; the captions cite only papers from before June 2026, with versions', () => {
    expect(EA_STEPS.map((s) => s.title)).toEqual(TITLES);
    const caps = EA_STEPS.map((s) => s.caption ?? '').join(' ');
    expect(caps).not.toMatch(/26(0[6-9]|1[0-2])\.\d{4,5}/);
    for (const id of caps.match(/\d{4}\.\d{5}/g) ?? []) expect(caps).toMatch(new RegExp(`${id.replace('.', '\\.')} v\\d`));
    expect(caps.match(/\d{4}\.\d{5} v\d/g)).toEqual(['2504.14960 v3', '2412.19437 v2', '2006.16668 v1', '2412.19437 v2']);
    // 说明里的数和图、读数一样
    expect(EA_STEPS[3].caption).toContain('C = ⌈1 × 2 × 16 / 8⌉ = 4');
    expect(EA_STEPS[3].caption).toContain('GPU 1 要算 14 份，平均是 8 份');
    expect(EA_STEPS[3].caption).toContain('丢掉超出的 6 份');
    expect(EA_STEPS[1].caption).toContain('t9 选的 e3、e2 都在 GPU 1');
    expect(ROUTE[9].map(gpuOf)).toEqual([1, 1]);
  });

  it('the stepper: its label, step 1 of 7 and the first figure', () => {
    const html = renderToStaticMarkup(<EpA2aStepper />);
    expect(html).toContain('aria-label="专家并行的一层 MoE：4 张卡、8 个 expert、16 个 token，每个 token 选 2 个；依次看路由、按目的卡排好、dispatch、expert 计算、combine、放回原位加权，最后是反向的两次 all-to-all"');
    expect(html).toContain('1 / 7');
    expect(html).toContain(`<strong class="viz-stepper__title">${TITLES[0]}</strong>`);
    expect(html).toContain('<div class="eax" data-step="0" data-mat="none">');
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/ep-a2a.test.tsx`
Expected：失败，报找不到 `../../src/components/viz/EpA2aStepper`（文件还不存在）。

- [ ] **Step 3: 路由、份数矩阵、读数和几何**

新建 `src/lib/ep-a2a.ts`：

```ts
/**
 * expert-parallel「图示」：4 张卡、8 个 expert、16 个 token、每个 token 选 2 个 expert 的一层 MoE，分 7 步看专家并行的两次 all-to-all（示意）。
 * 放法：GPU g 放 e(2g)、e(2g + 1) 两个 expert（expert e 在 GPU ⌊e/2⌋），t(4r) 到 t(4r + 3) 四个 token 在 GPU r 上。
 * 门：router 的打分 EA_LOGITS 是假设的（偏向 e2）；每行做 softmax，取最大的 2 个（一样大时取编号小的），再在这 2 个上归一化（除以它们的和）。
 * 份数按（token, expert）算：一个 token 选了同一张卡上的两个 expert 时算两份（上界，实现可以只送一份）；expert 就在 token 所在的卡上的那一份不过网络。
 * 每份是一个 token 的隐状态，按 DeepSeek-V3 的隐藏维度 7168、BF16 算是 14336 字节 = 14 KiB（KiB 是 1024 字节）。
 * 和 solutions/distributed/expert_parallel.py 的 FIG_LOGITS、figure_readouts 是同一张表、同样的规则（test_expert_parallel.py 逐个核对）。
 */
export const EA_G = 4;
export const EA_E = 8;
export const EA_K = 2;
export const EA_T = 16;
/** 每张卡的 expert 数和 token 数 */
export const EA_EPG = EA_E / EA_G;
export const EA_TPG = EA_T / EA_G;
export const EA_HIDDEN = 7168;
export const EA_NBYTES = 2;
/** 容量因子（第 ④ 步的虚线） */
export const EA_CF = 1;
/** 第 ⑥ 步拿来说明门权重的 token */
export const EA_FEAT = 0;

/** 16 个 token 对 8 个 expert 的 router logits（示意）：第一选择 1.6 到 2.3，第二选择 1.0 到 1.2，别的不超过 0.6 */
export const EA_LOGITS: readonly (readonly number[])[] = [
  [1.0, 0.2, 2.0, 0.5, -0.3, 0.1, 0.4, -0.5],
  [-0.2, -0.4, 1.6, -0.5, 1.1, -0.2, -0.5, 0.0],
  [-0.5, 1.1, -0.1, 2.0, -0.5, -0.3, 0.2, 0.5],
  [0.6, -0.5, 0.4, 1.1, -0.4, -0.5, 1.7, 0.4],
  [0.2, -0.2, 1.8, -0.5, -0.5, -0.4, 0.2, 1.1],
  [2.1, -0.2, 0.4, 1.0, -0.3, 0.1, 0.0, 0.5],
  [0.6, -0.5, 2.1, 0.3, -0.4, 1.1, -0.6, 0.2],
  [1.2, -0.2, 0.2, 0.1, 0.1, -0.1, 1.9, 0.5],
  [-0.5, 0.2, 1.6, 0.6, 0.4, -0.3, 1.1, 0.2],
  [-0.4, -0.5, 1.1, 1.7, -0.4, -0.3, -0.1, 0.4],
  [1.0, 0.5, 0.4, 0.4, 2.3, -0.1, -0.2, 0.5],
  [-0.4, -0.3, 1.1, 0.0, 0.1, -0.3, -0.6, 1.9],
  [0.5, 1.2, 2.2, 0.1, 0.2, -0.5, 0.5, 0.3],
  [-0.1, -0.1, -0.5, 0.2, -0.5, 1.8, 0.9, -0.4],
  [-0.6, -0.4, -0.5, 1.8, 1.0, 0.4, 0.1, -0.4],
  [-0.2, -0.5, 1.0, 0.6, 0.0, 0.0, -0.5, 1.8],
];

export function eaSoftmax(row: readonly number[]): number[] {
  if (!(row.length > 0 && row.every(Number.isFinite))) throw new Error(`a row of finite logits, got ${row.join(', ')}`);
  const m = Math.max(...row);
  const ex = row.map((x) => Math.exp(x - m));
  const z = ex.reduce((a, b) => a + b, 0);
  return ex.map((x) => x / z);
}

export interface EaRoute {
  /** idx[t]：token t 选的 k 个 expert，分数从高到低 */
  idx: number[][];
  /** prob[t]：这 k 个 expert 的 softmax 概率（8 个 expert 一起做的 softmax） */
  prob: number[][];
  /** gate[t]：在这 k 个上归一化以后的门权重，和是 1 */
  gate: number[][];
}

/** 每行 softmax，取最大的 k 个（一样大时取编号小的），再在这 k 个上归一化 */
export function eaRoute(logits: readonly (readonly number[])[], k: number): EaRoute {
  if (logits.length === 0) throw new Error('at least one token, got 0');
  const e = logits[0].length;
  if (!logits.every((r) => r.length === e)) throw new Error('every token has the same number of logits');
  if (!(Number.isInteger(k) && k >= 1 && k <= e)) throw new Error(`k must be an integer in [1, ${e}], got ${k}`);
  const idx: number[][] = [];
  const prob: number[][] = [];
  const gate: number[][] = [];
  for (const row of logits) {
    const p = eaSoftmax(row);
    const order = p.map((_, i) => i).sort((a, b) => p[b] - p[a] || a - b);
    const top = order.slice(0, k);
    const g = top.map((i) => p[i]);
    const z = g.reduce((a, b) => a + b, 0);
    idx.push(top);
    prob.push(g);
    gate.push(g.map((x) => x / z));
  }
  return { idx, prob, gate };
}

export const EA_ROUTE: EaRoute = eaRoute(EA_LOGITS, EA_K);

/** expert e 在哪张卡上 */
export function eaGpuOf(e: number): number {
  if (!(Number.isInteger(e) && e >= 0 && e < EA_E)) throw new Error(`an expert in [0, ${EA_E - 1}], got ${e}`);
  return Math.floor(e / EA_EPG);
}
/** token t 在哪张卡上 */
export function eaHomeOf(t: number): number {
  if (!(Number.isInteger(t) && t >= 0 && t < EA_T)) throw new Error(`a token in [0, ${EA_T - 1}], got ${t}`);
  return Math.floor(t / EA_TPG);
}

/** dispatch 的份数矩阵：send[i][j] 是 GPU i 上的 token 发给 GPU j 上的 expert 的份数 */
export function eaSendCounts(idx: readonly (readonly number[])[]): number[][] {
  if (idx.length !== EA_T) throw new Error(`one row per token (${EA_T}), got ${idx.length}`);
  const s = Array.from({ length: EA_G }, () => Array<number>(EA_G).fill(0));
  idx.forEach((row, t) => row.forEach((e) => (s[eaHomeOf(t)][eaGpuOf(e)] += 1)));
  return s;
}

/** 矩阵的转置：combine 把 dispatch 送来的份原路送回 */
export const eaTranspose = (m: readonly (readonly number[])[]): number[][] => m[0].map((_, j) => m.map((row) => row[j]));
/** 每个 expert 收到的份数 */
export function eaExpertLoads(idx: readonly (readonly number[])[]): number[] {
  const c = Array<number>(EA_E).fill(0);
  for (const row of idx)
    for (const e of row) {
      eaGpuOf(e); // 顺便检查 expert 的编号
      c[e] += 1;
    }
  return c;
}
export const eaRowSums = (m: readonly (readonly number[])[]): number[] => m.map((r) => r.reduce((a, b) => a + b, 0));
export const eaColSums = (m: readonly (readonly number[])[]): number[] => eaRowSums(eaTranspose(m));
/** 对角线上的（留在本卡）和不在对角线上的（过网络）份数 */
export const eaLocal = (m: readonly (readonly number[])[]): number => m.reduce((a, r, i) => a + r[i], 0);
export const eaWire = (m: readonly (readonly number[])[]): number => eaRowSums(m).reduce((a, b) => a + b, 0) - eaLocal(m);

/** 容量 C = ⌈cf · k · T / E⌉（和「MoE 基础」那一页的定义一样） */
export function eaCapacity(t: number, e: number, k: number, cf: number): number {
  if (![t, e, k].every((x) => Number.isInteger(x) && x > 0)) throw new Error(`tokens, experts and k must be positive integers, got ${t}, ${e}, ${k}`);
  if (!(Number.isFinite(cf) && cf > 0)) throw new Error(`the capacity factor must be a positive finite number, got ${cf}`);
  return Math.ceil((cf * k * t) / e);
}

/** 份数换成 KiB：每份 7168 个 BF16 = 14336 字节 = 14 KiB，数和单位之间是不断行的空格；只收非负整数 */
export function eaKiB(copies: number): string {
  if (!(Number.isInteger(copies) && copies >= 0)) throw new Error(`copies must be a non-negative integer, got ${copies}`);
  return `${(copies * EA_HIDDEN * EA_NBYTES) / 1024}\u00a0KiB`;
}
/** [0, 1] 里的概率和门权重，三位小数 */
export function eaF3(x: number): string {
  if (!(x >= 0 && x <= 1)) throw new Error(`a probability in [0, 1], got ${x}`);
  return x.toFixed(3);
}
const slash = (v: readonly number[]) => v.join(' / ');
const gpuName = (g: number) => `GPU\u00a0${g}`;
/** 最大的那一项的下标（一样大时取前面的） */
const argmax = (v: readonly number[]) => v.reduce((best, x, i) => (x > v[best] ? i : best), 0);

export interface EaReadouts {
  copies: string;
  perExpert: string;
  perGpu: string;
  send: string[];
  local: string;
  wire: string;
  copyKiB: string;
  wireKiB: string;
  recvGpu: string;
  recvN: string;
  recvKiB: string;
  recvMean: string;
  experts: string;
  gpus: string;
  busyGpu: string;
  busyN: string;
  ratio: string;
  cap: string;
  over: string;
  backGpu: string;
  backN: string;
  p1: string;
  p2: string;
  w1: string;
  w2: string;
  a2a: string;
  wire4: string;
  wire4KiB: string;
  perTok: string;
}

/** 图下面的读数（路由是固定的，每一步都一样；第几步才显示哪一行由组件决定） */
export function eaReadouts(): EaReadouts {
  const s = eaSendCounts(EA_ROUTE.idx);
  const recv = eaColSums(s).map((c, j) => c - s[j][j]);
  const back = eaRowSums(eaTranspose(s)).map((c, i) => c - s[i][i]);
  const loads = eaExpertLoads(EA_ROUTE.idx);
  const gpus = eaColSums(s);
  const copies = EA_T * EA_K;
  const cap = eaCapacity(EA_T, EA_E, EA_K, EA_CF);
  const busy = argmax(gpus);
  const wire = eaWire(s);
  const { prob, gate } = EA_ROUTE;
  return {
    copies: String(copies),
    perExpert: String(copies / EA_E),
    perGpu: String(copies / EA_G),
    send: s.map(slash),
    local: String(eaLocal(s)),
    wire: String(wire),
    copyKiB: eaKiB(1),
    wireKiB: eaKiB(wire),
    recvGpu: gpuName(argmax(recv)),
    recvN: String(Math.max(...recv)),
    recvKiB: eaKiB(Math.max(...recv)),
    recvMean: String(wire / EA_G),
    experts: slash(loads),
    gpus: slash(gpus),
    busyGpu: gpuName(busy),
    busyN: String(gpus[busy]),
    ratio: String(gpus[busy] / (copies / EA_G)),
    cap: String(cap),
    over: String(loads.reduce((a, c) => a + Math.max(0, c - cap), 0)),
    backGpu: gpuName(argmax(back)),
    backN: String(Math.max(...back)),
    p1: eaF3(prob[EA_FEAT][0]),
    p2: eaF3(prob[EA_FEAT][1]),
    w1: eaF3(gate[EA_FEAT][0]),
    w2: eaF3(gate[EA_FEAT][1]),
    a2a: '4',
    wire4: String(4 * wire),
    wire4KiB: eaKiB(4 * wire),
    perTok: eaKiB((4 * wire) / EA_T),
  };
}

/** Stepper 的 7 步（从 0 起）：① 路由、② permute、③ dispatch、④ expert 计算、⑤ combine、⑥ unpermute、⑦ 反向 */
export const EA_STEP_COUNT = 7;
export type EaMat = 'none' | 'dispatch' | 'combine' | 'bwd';
export interface EaShown {
  /** 按目的卡排好的段（第 ② 步起） */
  perm: boolean;
  /** 份数矩阵画哪一个：③④ dispatch，⑤⑥ combine（转置），⑦ 反向的第一次（和 dispatch 同向） */
  mat: EaMat;
  /** 每个 expert 的份数和容量线（第 ④ 步起） */
  expert: boolean;
  /** 放回原位的输出（第 ⑥ 步起） */
  out: boolean;
}
export function eaShown(step: number): EaShown {
  if (!(Number.isInteger(step) && step >= 0 && step < EA_STEP_COUNT)) throw new Error(`step must be an integer in [0, ${EA_STEP_COUNT - 1}], got ${step}`);
  const mat: EaMat = step < 2 ? 'none' : step < 4 ? 'dispatch' : step < 6 ? 'combine' : 'bwd';
  return { perm: step >= 1, mat, expert: step >= 3, out: step >= 5 };
}
/** 每一步画的份数矩阵（行发、列收） */
export function eaMatrix(mat: EaMat): number[][] {
  const s = eaSendCounts(EA_ROUTE.idx);
  if (mat === 'dispatch' || mat === 'bwd') return s;
  if (mat === 'combine') return eaTranspose(s);
  throw new Error(`no matrix at mat = ${mat}`);
}

/** 几何（SVG 坐标） */
export const EAX = {
  W: 400,
  H: 252,
  /** 四张卡的面板：GPU g 从 PX + g · PSTEP 起，PW 宽；标题前有一个 SW 见方的色块 */
  PX: 4,
  PSTEP: 100,
  PW: 92,
  HEAD_Y: 10,
  SW: 8,
  /** token 一列 TW 宽、间距 TSTEP；名字的基线 TOK_Y，第一、第二选择两格的上边 CELL_Y */
  TW: 20,
  TSTEP: 24,
  TOK_Y: 22,
  CELL_Y: [26, 40] as const,
  CELL_H: 12,
  /** 按目的卡排好的 8 份：每份 UNIT 宽，段和段之间空 SGAP */
  PERM_TITLE_Y: 63,
  PERM_Y: 67,
  PERM_H: 14,
  UNIT: 11.5,
  SGAP: 1.5,
  /** 放回原位的输出 */
  OUT_TITLE_Y: 93,
  OUT_Y: 97,
  OUT_H: 12,
  /** 份数矩阵：第 j 列从 MX + j · MSTEP 起，格子 MW × MH，第 i 行的上边 MY + i · MYSTEP */
  MAT_TITLE_Y: 124,
  MX: 40,
  MSTEP: 30,
  MW: 28,
  MCOL_Y: 136,
  MY: 140,
  MYSTEP: 18,
  MH: 16,
  MSUM_X: 170,
  MSUM_Y: 222,
  /** 每个 expert 一根柱：第 g 组从 EX + g · ESTEP 起，组里两根柱相距 EPAIR，柱宽 BW，每份 EUNIT 高，底在 BASE */
  EX: 186,
  ESTEP: 54,
  EPAIR: 20,
  BW: 16,
  EUNIT: 7,
  BASE: 210,
  ELABEL_Y: 220,
  GLABEL_Y: 231,
  CAP_X0: 180,
  CAP_X1: 390,
  LEGEND_Y: 246,
} as const;

/** token t 那一列的左边 */
export function eaxTokX(t: number): number {
  const g = eaHomeOf(t);
  return EAX.PX + g * EAX.PSTEP + (t % EA_TPG) * EAX.TSTEP;
}
export interface EaxSeg {
  /** 目的卡 */
  dst: number;
  n: number;
  x: number;
  w: number;
}
/** GPU g 按目的卡排好的段：份数是 0 的不画，每段 n · UNIT − SGAP 宽 */
export function eaxSegs(g: number, send: readonly (readonly number[])[]): EaxSeg[] {
  if (!(Number.isInteger(g) && g >= 0 && g < EA_G)) throw new Error(`a GPU in [0, ${EA_G - 1}], got ${g}`);
  const out: EaxSeg[] = [];
  let cum = 0;
  send[g].forEach((n, dst) => {
    if (n === 0) return;
    out.push({ dst, n, x: EAX.PX + g * EAX.PSTEP + cum * EAX.UNIT, w: n * EAX.UNIT - EAX.SGAP });
    cum += n;
  });
  return out;
}
export const eaxMatX = (j: number): number => EAX.MX + j * EAX.MSTEP;
export const eaxMatY = (i: number): number => EAX.MY + i * EAX.MYSTEP;
/** expert e 那根柱的左边 */
export function eaxBarX(e: number): number {
  return EAX.EX + eaGpuOf(e) * EAX.ESTEP + (e % EA_EPG) * EAX.EPAIR;
}
/** n 份的柱的上边 */
export function eaxBarY(n: number): number {
  if (!(Number.isInteger(n) && n >= 0)) throw new Error(`copies must be a non-negative integer, got ${n}`);
  return EAX.BASE - n * EAX.EUNIT;
}
```

图是示意：16 个 token 的 router 打分是假设的（偏向 e2）。门权重是 8 个 expert 一起做 softmax、取最大的 2 个，再在这 2 个上归一化，GShard（2006.16668 v1）的 top-2 也这样归一化。份数按（token, expert）算，t9 选了同一张卡上的 e3 和 e2，算两份，是上界。单元测试把路由表、份数矩阵（行的合计都是 8，列的合计 6 / 14 / 5 / 7，对角线 8 份、过网络 24 份）、每个 expert 的份数（4 / 2 / 9 / 5 / 3 / 2 / 4 / 3）按定义手算一遍写死，32 个读数逐个钉住；t0 的 softmax 0.437、0.161 和门权重 0.731、0.269 离 `toFixed(3)` 的中点都远。

- [ ] **Step 4: 组件**

新建 `src/components/viz/EpA2aStepper.tsx`：

```tsx
import {
  EA_CF,
  EA_E,
  EA_EPG,
  EA_FEAT,
  EA_G,
  EA_K,
  EA_ROUTE,
  EA_STEP_COUNT,
  EA_T,
  EAX,
  eaCapacity,
  eaColSums,
  eaExpertLoads,
  eaGpuOf,
  eaHomeOf,
  eaMatrix,
  eaReadouts,
  eaRowSums,
  eaSendCounts,
  eaShown,
  eaxBarX,
  eaxBarY,
  eaxMatX,
  eaxMatY,
  eaxSegs,
  eaxTokX,
  type EaMat,
} from '../../lib/ep-a2a';
import { Board } from './primitives/Board';
import { Stepper, type StepDef } from './Stepper';

/** 7 步的标题和说明：机制照 2006.16668 v1、2412.19437 v2、2504.14960 v3 */
export const EA_STEPS: StepDef[] = [
  {
    title: '① 路由：每个 token 选 2 个 expert',
    caption:
      '4 张卡、8 个 expert、16 个 token。GPU 0 放 e0、e1，GPU 1 放 e2、e3，依此类推；t0 到 t3 在 GPU 0 上，t4 到 t7 在 GPU 1 上，依此类推（attention 照数据并行切，每张卡算自己的 token）。router 给 8 个 expert 打分、做 softmax，每个 token 取最大的 2 个。打分是假设的，偏向 e2（示意）。格子的颜色是那个 expert 所在的卡，虚线框表示 expert 就在 token 所在的卡上。',
  },
  {
    title: '② permute：按目的卡排好',
    caption:
      '每张卡有 4 × 2 = 8 份要送出去，每份是一个 token 的隐状态。先按 expert 所在的卡排成连续的 4 段，发给 GPU j 的就是第 j 段，all-to-all 才能一段一段地发（2504.14960 v3 §3.1.2 也是先做这一步重排）。t9 选的 e3、e2 都在 GPU 1，这里算两份，是上界：送到同一张卡上的几个 expert 时，实现可以只送一份。',
  },
  {
    title: '③ dispatch：一次 all-to-all',
    caption:
      '第 i 行第 j 列是 GPU i 发给 GPU j 的份数，也就是第 ② 步里 GPU i 的第 j 段。每张卡发出的都是 8 份（行的合计），收到的是它那两个 expert 的份数（列的合计），路由偏斜时各卡收到的差很多。对角线上的留在本卡，不过网络。每份按 DeepSeek-V3 的隐藏维度 7168、BF16 算是 14 KiB。',
  },
  {
    title: '④ expert 计算：最忙的卡决定这一层多久',
    caption:
      '每张卡只算收到的份，各个 expert 各算各的，不用通信。e2 被 9 份选中，它所在的 GPU 1 要算 14 份，平均是 8 份；不丢 token 时，别的卡算完也要等 GPU 1。虚线是容量因子取 1 时的容量 C = ⌈1 × 2 × 16 / 8⌉ = 4，按容量丢 token 的做法会丢掉超出的 6 份（那个 token 少经过一个 expert）；DeepSeek-V3 训练时一个都不丢（2412.19437 v2 §2.1.2）。',
  },
  {
    title: '⑤ combine：反方向再一次 all-to-all',
    caption:
      '每张卡把算好的结果原路送回 token 所在的卡，份数矩阵正好是 dispatch 的转置。dispatch 时从别的卡收得最多的 GPU 1，现在往别的卡发得最多。每份的大小不变，过网络的份数也和 dispatch 一样。',
  },
  {
    title: '⑥ unpermute：放回原位，按门权重加起来',
    caption:
      '收回来的份按第 ② 步的逆排列放回原来的位置，每个 token 的 2 份按门权重加起来，就是这一层 MoE 的输出。门权重是 softmax 以后只留选中的 2 个、再除以它们的和，GShard（2006.16668 v1）的 top-2 也这样归一化。',
  },
  {
    title: '⑦ 反向：再两次 all-to-all',
    caption:
      '反向传播把这条路倒着走一遍。输出的梯度先按 dispatch 的方向送到 expert（combine 的反向），expert 算完梯度，再按 combine 的方向送回 token（dispatch 的反向）。一次 all-to-all 的梯度就是一次方向相反的 all-to-all，所以训练时每个 MoE 层每一步有 4 次；DeepSeek-V3（2412.19437 v2）图 4 的通信那一行也是 dispatch、combine 的前向和反向各一次。',
  },
];

if (EA_STEPS.length !== EA_STEP_COUNT) throw new Error('EA_STEPS must match EA_STEP_COUNT');

const RD = eaReadouts();
const SEND = eaSendCounts(EA_ROUTE.idx);
const LOADS = eaExpertLoads(EA_ROUTE.idx);
const GPU_LOADS = eaColSums(SEND);
const BUSY = GPU_LOADS.indexOf(Math.max(...GPU_LOADS));
const CAP_Y = eaxBarY(eaCapacity(EA_T, EA_E, EA_K, EA_CF));
const GPUS = Array.from({ length: EA_G }, (_, g) => g);
const TOKENS = Array.from({ length: EA_T }, (_, t) => t);
const EXPERTS = Array.from({ length: EA_E }, (_, e) => e);
const [FEAT_A, FEAT_B] = EA_ROUTE.idx[EA_FEAT];

/** 每一步给读屏的说明（接在标题后面） */
export const EA_ARIA: readonly string[] = [
  `16\u00a0个 token 各选 2\u00a0个 expert，一共 ${RD.copies}\u00a0份`,
  `发给四张卡的份数 GPU\u00a00 ${RD.send[0]}，GPU\u00a01 ${RD.send[1]}，GPU\u00a02 ${RD.send[2]}，GPU\u00a03 ${RD.send[3]}`,
  `${RD.local}\u00a0份留在本卡，${RD.wire}\u00a0份过网络，共 ${RD.wireKiB}；${RD.recvGpu} 从别的卡收 ${RD.recvN}\u00a0份`,
  `每张卡算 ${RD.gpus}\u00a0份，${RD.busyGpu} 最忙，是平均的 ${RD.ratio}\u00a0倍；容量 ${RD.cap} 时超出 ${RD.over}\u00a0份`,
  `份数矩阵是 dispatch 的转置，${RD.backGpu} 往别的卡发 ${RD.backN}\u00a0份`,
  `t${EA_FEAT} 的门权重 ${RD.w1}、${RD.w2}`,
  `每层每一步 ${RD.a2a}\u00a0次 all-to-all，过网络 ${RD.wire4}\u00a0份、${RD.wire4KiB}`,
];

const MAT_TITLE: Record<Exclude<EaMat, 'none'>, string> = {
  dispatch: 'dispatch 的份数（行发，列收）',
  combine: 'combine 的份数（行发，列收）',
  bwd: '反向第一次的份数（和 dispatch 同向）',
};

/** 一个格子：看得见的矩形和正中的文字，都不接指针（接指针的透明矩形另外画在整组的最后） */
function Cell({ cls, x, y, w, h, text }: { cls: string; x: number; y: number; w: number; h: number; text: string }) {
  return (
    <>
      <rect className={cls} x={x} y={y} width={w} height={h} rx={2} />
      <text className="eax__ctext" x={x + w / 2} y={y + h / 2} textAnchor="middle" dominantBaseline="central">
        {text}
      </text>
    </>
  );
}

/**
 * 第 step 步（从 0 起）：上面是四张卡的 token（每个 token 两格，写着它选的 expert），第 ② 步起是按目的卡排好的段，第 ⑥ 步起是放回原位的输出；
 * 下面左边是份数矩阵（③④ dispatch，⑤⑥ combine，⑦ 反向的第一次），右边是每个 expert 收到的份数（第 ④ 步起）。
 * 颜色都是 expert 所在的卡：token 的格子、段是目的卡，dispatch 的矩阵按列（收的卡），combine 的按行（发的卡），柱是 expert 自己的卡；虚线框是留在本卡、不过网络的份。
 * 联动 key：route（token 的格子）、permute（段）、unpermute（输出）、dispatch / combine / bwd（矩阵的格子）、expert（柱），各有一行读数和一行代码。
 * 看得见的图元不接指针，接指针的是每个格子上面一样大的透明矩形（eax__hit），所以指着哪个格子就点亮它那一组。
 */
export function EpA2aFigure({ step }: { step: number }) {
  const sh = eaShown(step);
  const mat = sh.mat === 'none' ? null : eaMatrix(sh.mat);
  const tokCells = TOKENS.flatMap((t) =>
    EA_ROUTE.idx[t].map((e, slot) => ({ t, e, slot, x: eaxTokX(t), y: EAX.CELL_Y[slot], local: eaGpuOf(e) === eaHomeOf(t) })),
  );
  const segs = GPUS.flatMap((g) => eaxSegs(g, SEND).map((s) => ({ ...s, g })));
  return (
    <div className="eax" data-step={step} data-mat={sh.mat}>
      <Board width={EAX.W} height={EAX.H} label={`专家并行第 ${step + 1} 步：${EA_STEPS[step].title}；${EA_ARIA[step]}`}>
        {GPUS.map((g) => (
          <g key={g} className="eax__head">
            <rect className={`eax__sw eax__c${g}`} x={EAX.PX + g * EAX.PSTEP} y={EAX.HEAD_Y - EAX.SW + 1} width={EAX.SW} height={EAX.SW} />
            <text className="eax__gpu" x={EAX.PX + g * EAX.PSTEP + EAX.SW + 3} y={EAX.HEAD_Y}>
              {`GPU ${g} · e${g * EA_EPG} e${g * EA_EPG + 1}`}
            </text>
          </g>
        ))}
        {TOKENS.map((t) => (
          <text key={t} className="eax__tok" x={eaxTokX(t) + EAX.TW / 2} y={EAX.TOK_Y} textAnchor="middle">
            {`t${t}`}
          </text>
        ))}
        <g className="eax__route" data-hl="route">
          {tokCells.map((c) => (
            <Cell key={`${c.t}-${c.slot}`} cls={`eax__cell eax__c${eaGpuOf(c.e)}${c.local ? ' eax__cell--local' : ''}`} x={c.x} y={c.y} w={EAX.TW} h={EAX.CELL_H} text={`e${c.e}`} />
          ))}
          {tokCells.map((c) => (
            <rect key={`h${c.t}-${c.slot}`} className="eax__hit" x={c.x} y={c.y} width={EAX.TW} height={EAX.CELL_H} />
          ))}
        </g>
        {sh.perm && (
          <>
            <text className="eax__title" x={EAX.PX} y={EAX.PERM_TITLE_Y}>
              按目的卡排好、要发出去的份（格里是份数）
            </text>
            <g className="eax__perm" data-hl="permute">
              {segs.map((s) => (
                <Cell key={`${s.g}-${s.dst}`} cls={`eax__seg eax__c${s.dst}${s.dst === s.g ? ' eax__seg--local' : ''}`} x={s.x} y={EAX.PERM_Y} w={s.w} h={EAX.PERM_H} text={String(s.n)} />
              ))}
              {segs.map((s) => (
                <rect key={`h${s.g}-${s.dst}`} className="eax__hit" x={s.x} y={EAX.PERM_Y} width={s.w} height={EAX.PERM_H} />
              ))}
            </g>
          </>
        )}
        {sh.out && (
          <>
            <text className="eax__title" x={EAX.PX} y={EAX.OUT_TITLE_Y}>
              收回来、放回原位、按门权重加起来的输出
            </text>
            <g className="eax__out" data-hl="unpermute">
              {TOKENS.map((t) => (
                <Cell key={t} cls="eax__ocell" x={eaxTokX(t)} y={EAX.OUT_Y} w={EAX.TW} h={EAX.OUT_H} text={`y${t}`} />
              ))}
              {TOKENS.map((t) => (
                <rect key={`h${t}`} className="eax__hit" x={eaxTokX(t)} y={EAX.OUT_Y} width={EAX.TW} height={EAX.OUT_H} />
              ))}
            </g>
          </>
        )}
        {mat && sh.mat !== 'none' && (
          <>
            <text className="eax__title" x={EAX.PX} y={EAX.MAT_TITLE_Y}>
              {MAT_TITLE[sh.mat]}
            </text>
            {GPUS.map((j) => (
              <text key={`c${j}`} className="eax__label" x={eaxMatX(j) + EAX.MW / 2} y={EAX.MCOL_Y} textAnchor="middle">
                {`GPU ${j}`}
              </text>
            ))}
            {GPUS.map((i) => (
              <text key={`r${i}`} className="eax__label" x={EAX.MX - 4} y={eaxMatY(i) + EAX.MH / 2} textAnchor="end" dominantBaseline="central">
                {`GPU ${i}`}
              </text>
            ))}
            <text className="eax__label" x={EAX.MSUM_X} y={EAX.MCOL_Y} textAnchor="middle">
              发
            </text>
            {eaRowSums(mat).map((n, i) => (
              <text key={`rs${i}`} className="eax__sum" x={EAX.MSUM_X} y={eaxMatY(i) + EAX.MH / 2} textAnchor="middle" dominantBaseline="central">
                {String(n)}
              </text>
            ))}
            <text className="eax__label" x={EAX.MX - 4} y={EAX.MSUM_Y} textAnchor="end">
              收
            </text>
            {eaColSums(mat).map((n, j) => (
              <text key={`cs${j}`} className="eax__sum" x={eaxMatX(j) + EAX.MW / 2} y={EAX.MSUM_Y} textAnchor="middle">
                {String(n)}
              </text>
            ))}
            <g className="eax__mat" data-hl={sh.mat}>
              {mat.flatMap((row, i) =>
                row.map((n, j) => (
                  <Cell key={`${i}-${j}`} cls={`eax__mcell eax__c${sh.mat === 'combine' ? i : j}${i === j ? ' eax__mcell--local' : ''}`} x={eaxMatX(j)} y={eaxMatY(i)} w={EAX.MW} h={EAX.MH} text={String(n)} />
                )),
              )}
              {mat.flatMap((row, i) => row.map((_, j) => <rect key={`h${i}-${j}`} className="eax__hit" x={eaxMatX(j)} y={eaxMatY(i)} width={EAX.MW} height={EAX.MH} />))}
            </g>
          </>
        )}
        {sh.expert && (
          <>
            <text className="eax__title" x={EAX.EX} y={EAX.MAT_TITLE_Y}>
              {`每个 expert 收到的份数（虚线是容量 ${RD.cap}）`}
            </text>
            <line className="eax__cap" x1={EAX.CAP_X0} y1={CAP_Y} x2={EAX.CAP_X1} y2={CAP_Y} />
            <g className="eax__exp" data-hl="expert">
              {EXPERTS.map((e) => (
                <rect key={e} className={`eax__bar eax__c${eaGpuOf(e)}`} x={eaxBarX(e)} y={eaxBarY(LOADS[e])} width={EAX.BW} height={LOADS[e] * EAX.EUNIT} />
              ))}
              {EXPERTS.map((e) => (
                <text key={`n${e}`} className="eax__count" x={eaxBarX(e) + EAX.BW / 2} y={eaxBarY(LOADS[e]) - 3} textAnchor="middle">
                  {String(LOADS[e])}
                </text>
              ))}
              {EXPERTS.map((e) => (
                <rect key={`h${e}`} className="eax__hit" x={eaxBarX(e)} y={eaxBarY(LOADS[e])} width={EAX.BW} height={LOADS[e] * EAX.EUNIT} />
              ))}
            </g>
            {EXPERTS.map((e) => (
              <text key={`e${e}`} className="eax__elabel" x={eaxBarX(e) + EAX.BW / 2} y={EAX.ELABEL_Y} textAnchor="middle">
                {`e${e}`}
              </text>
            ))}
            {GPUS.map((g) => (
              <text key={`g${g}`} className={g === BUSY ? 'eax__glabel eax__glabel--max' : 'eax__glabel'} x={EAX.EX + g * EAX.ESTEP + (EAX.EPAIR + EAX.BW) / 2} y={EAX.GLABEL_Y} textAnchor="middle">
                {`GPU ${g} ${GPU_LOADS[g]}\u00a0份`}
              </text>
            ))}
          </>
        )}
        <g className="eax__key">
          <rect className="eax__chip" x={EAX.PX} y={EAX.LEGEND_Y - 8} width={12} height={9} rx={2} />
          <text className="eax__name" x={EAX.PX + 16} y={EAX.LEGEND_Y}>
            颜色是 expert 所在的卡；虚线框是 expert 就在本卡上，这一份不过网络
          </text>
        </g>
      </Board>
      <div className="eax__read mono">
        <p className="eax__row" data-hl="route">
          {'16\u00a0个 token 各选 2\u00a0个 expert，一共 '}
          <b data-v="copies">{RD.copies}</b>
          {'\u00a0份；8\u00a0个 expert 平均各 '}
          <b data-v="perExpert">{RD.perExpert}</b>
          {'\u00a0份，4\u00a0张卡平均各 '}
          <b data-v="perGpu">{RD.perGpu}</b>
          {'\u00a0份'}
        </p>
        {sh.perm && (
          <p className="eax__row" data-hl="permute">
            {'每张卡发给 GPU\u00a00 / 1 / 2 / 3 的份数：'}
            {GPUS.map((g) => (
              <span key={g}>
                {`${g === 0 ? '' : '，'}GPU\u00a0${g} `}
                <b data-v={`send${g}`}>{RD.send[g]}</b>
              </span>
            ))}
          </p>
        )}
        {sh.mat !== 'none' && (
          <p className="eax__row" data-hl="dispatch">
            {'dispatch：对角线上的 '}
            <b data-v="local">{RD.local}</b>
            {'\u00a0份留在本卡，'}
            <b data-v="wire">{RD.wire}</b>
            {'\u00a0份过网络，每份 '}
            <b data-v="copyKiB">{RD.copyKiB}</b>
            {'（7168\u00a0个 BF16），共 '}
            <b data-v="wireKiB">{RD.wireKiB}</b>
            {'；从别的卡收得最多的是 '}
            <b data-v="recvGpu">{RD.recvGpu}</b>
            {'，'}
            <b data-v="recvN">{RD.recvN}</b>
            {'\u00a0份（'}
            <b data-v="recvKiB">{RD.recvKiB}</b>
            {'），平均每张卡 '}
            <b data-v="recvMean">{RD.recvMean}</b>
            {'\u00a0份'}
          </p>
        )}
        {sh.expert && (
          <p className="eax__row" data-hl="expert">
            {'每个 expert 收到 '}
            <b data-v="experts">{RD.experts}</b>
            {'\u00a0份，每张卡 '}
            <b data-v="gpus">{RD.gpus}</b>
            {'\u00a0份；'}
            <b data-v="busyGpu">{RD.busyGpu}</b>
            {' 要算 '}
            <b data-v="busyN">{RD.busyN}</b>
            {'\u00a0份，是平均的 '}
            <b data-v="ratio">{RD.ratio}</b>
            {'\u00a0倍；容量因子取 1 时 C = '}
            <b data-v="cap">{RD.cap}</b>
            {'，超出的有 '}
            <b data-v="over">{RD.over}</b>
            {'\u00a0份'}
          </p>
        )}
        {step >= 4 && (
          <p className="eax__row" data-hl="combine">
            {'combine：份数矩阵是 dispatch 的转置，往别的卡发得最多的是 '}
            <b data-v="backGpu">{RD.backGpu}</b>
            {'，'}
            <b data-v="backN">{RD.backN}</b>
            {'\u00a0份；过网络的份数、字节数和 dispatch 一样'}
          </p>
        )}
        {sh.out && (
          <p className="eax__row" data-hl="unpermute">
            {`t${EA_FEAT} 的门：softmax 以后 e${FEAT_A} `}
            <b data-v="p1">{RD.p1}</b>
            {`、e${FEAT_B} `}
            <b data-v="p2">{RD.p2}</b>
            {'，只留这两个、再除以它们的和，得 '}
            <b data-v="w1">{RD.w1}</b>
            {'、'}
            <b data-v="w2">{RD.w2}</b>
            {`；y${EA_FEAT} 就是 e${FEAT_A}、e${FEAT_B} 的输出按这两个权重相加（e${FEAT_A} 那份从 GPU\u00a0${eaGpuOf(FEAT_A)} 回来，e${FEAT_B} 那份没离开 GPU\u00a0${eaGpuOf(FEAT_B)}）`}
          </p>
        )}
        {step === 6 && (
          <p className="eax__row" data-hl="bwd">
            {'训练时每层每一步 '}
            <b data-v="a2a">{RD.a2a}</b>
            {'\u00a0次 all-to-all，过网络 '}
            <b data-v="wire4">{RD.wire4}</b>
            {'\u00a0份、'}
            <b data-v="wire4KiB">{RD.wire4KiB}</b>
            {'，平均每个 token '}
            <b data-v="perTok">{RD.perTok}</b>
          </p>
        )}
      </div>
      <p className="eax__note">
        示意：16 个 token 的 router 打分是假设的（偏向 e2），份数和字节数按这张表精确算出。每份是一个 token 的隐状态，按 DeepSeek-V3 的隐藏维度 7168、BF16 算是 14336 字节，就是 14 KiB（1 KiB 是 1024 字节）；第 ⑦ 步的 4 次都按 BF16 算。一个 token 选了同一张卡上的两个 expert 时算两份（t9），是上界。
      </p>
    </div>
  );
}

/** expert-parallel 页「图示」的分步动画：一层 MoE 在 4 张卡上的路由、dispatch、expert 计算、combine 和反向 */
export default function EpA2aStepper() {
  return (
    <Stepper
      label="专家并行的一层 MoE：4 张卡、8 个 expert、16 个 token，每个 token 选 2 个；依次看路由、按目的卡排好、dispatch、expert 计算、combine、放回原位加权，最后是反向的两次 all-to-all"
      steps={EA_STEPS}
    >
      {(step) => <EpA2aFigure step={step} />}
    </Stepper>
  );
}
```

上面是四张卡的 token（每个 token 两格，写着它选的 expert），第 ② 步起是按目的卡排好的段，第 ⑥ 步起是放回原位的输出；下面左边是份数矩阵，右边是每个 expert 收到的份数（第 ④ 步起，虚线是容量 4）。颜色都是 expert 所在的卡：token 的格子和段是目的卡，dispatch 的矩阵按列（收的卡），combine 的按行（发的卡），柱是 expert 自己的卡；虚线框是留在本卡、不过网络的份。看得见的图元都不接指针，每个格子后面的透明矩形接。

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/ep-a2a.test.tsx`
Expected：`Tests  20 passed (20)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾（Task 3 的那一节后面）追加（前面空一行）：

```css
/* ---------- EpA2aStepper（expert-parallel 的分步图；数据和几何在 src/lib/ep-a2a.ts） ---------- */
/* 颜色都是 expert 所在的卡：GPU 0 灰、GPU 1 主色、GPU 2 绿、GPU 3 紫，都按 0.35 的不透明度填，格里的字用正文色；虚线框是留在本卡、不过网络的份；输出的格子不分卡，用浅底 */
/* 看得见的格子、段、柱和字都不接指针；接指针的是每个格子上面一样大的透明矩形（eax__hit），点亮时格子描 2px 的 --link-hl，透明矩形不描边，描边宽也是 0（pointer-events: all 时描边那一圈也接指针） */
.viz-svg .eax__gpu, .viz-svg .eax__title, .viz-svg .eax__name { font-family: var(--font-sans); font-size: 9px; fill: var(--text); }
.viz-svg .eax__label, .viz-svg .eax__glabel { font-family: var(--font-sans); font-size: 8.5px; fill: var(--text); }
.viz-svg .eax__tok, .viz-svg .eax__elabel { font-family: var(--font-sans); font-size: 8px; fill: var(--text-2); }
.viz-svg .eax__ctext, .viz-svg .eax__sum, .viz-svg .eax__count { font-family: var(--font-sans); font-size: 8.5px; fill: var(--text); }
.viz-svg .eax__count { font-weight: 700; paint-order: stroke; stroke: var(--surface); stroke-width: 3px; stroke-linejoin: round; }
.viz-svg .eax__glabel--max { font-weight: 700; fill: var(--accent); }
.viz-svg .eax__gpu, .viz-svg .eax__title, .viz-svg .eax__label, .viz-svg .eax__name, .viz-svg .eax__glabel, .viz-svg .eax__tok, .viz-svg .eax__elabel, .viz-svg .eax__ctext, .viz-svg .eax__sum, .viz-svg .eax__count, .viz-svg .eax__cell, .viz-svg .eax__seg, .viz-svg .eax__mcell, .viz-svg .eax__ocell, .viz-svg .eax__bar, .viz-svg .eax__sw, .viz-svg .eax__chip, .viz-svg .eax__cap { pointer-events: none; }
.eax__c0 { fill: var(--viz-muted); fill-opacity: 0.35; }
.eax__c1 { fill: var(--accent); fill-opacity: 0.35; }
.eax__c2 { fill: var(--ok); fill-opacity: 0.35; }
.eax__c3 { fill: var(--viz-latent); fill-opacity: 0.35; }
.eax__cell, .eax__seg, .eax__mcell, .eax__bar { stroke: var(--text-2); stroke-width: 0.5; }
.eax__cell--local, .eax__seg--local, .eax__mcell--local, .eax__chip { stroke: var(--text); stroke-width: 1; stroke-dasharray: 3 2; }
.eax__chip { fill: none; }
.eax__ocell { fill: var(--surface-2); stroke: var(--text-2); stroke-width: 0.5; }
.eax__cap { stroke: var(--text); stroke-width: 1; stroke-dasharray: 4 2; }
.viz-svg .eax__hit, .viz-svg [data-hl-on] .eax__hit { fill: transparent; stroke: none; stroke-width: 0; pointer-events: all; }
.viz-svg [data-hl-on] .eax__cell, .viz-svg [data-hl-on] .eax__seg, .viz-svg [data-hl-on] .eax__mcell, .viz-svg [data-hl-on] .eax__ocell, .viz-svg [data-hl-on] .eax__bar { stroke: var(--link-hl); stroke-width: 2px; }
.eax__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.eax__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.eax__read b { color: var(--accent); white-space: nowrap; }
.eax__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
.eax__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

颜色：GPU 0 `--viz-muted`、GPU 1 `--accent`、GPU 2 `--ok`、GPU 3 `--viz-latent`，都是 0.35 的填色透明度；输出的格子 `--surface-2`；留在本卡的份描 1 的 `--text` 虚线。都不用 `--warn`，所以点亮时的 `--link-hl` 和每一种平时的颜色都不一样。点亮的格子、段、柱描 2px 的 `--link-hl`，填色不变。全局的 `[data-hl-on]` 规则会给图元描 2.5px 的边，接指针的矩形的规则带上 `[data-hl-on]` 再写一遍，点亮时也是透明、不描边、描边宽 0（`pointer-events: all` 时描边那一圈也接指针）。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/ep-a2a.test.tsx`，看到失败后恢复（先 `cp <文件> .superpowers/sdd/15b-logs/bak/<文件名>.bak`，看完 `cp` 回来，再 `cmp` 确认一样）。第 1 到 50 条改 `src/lib/ep-a2a.ts`，第 51 到 85 条改 `src/components/viz/EpA2aStepper.tsx`：

`src/lib/ep-a2a.ts`：

1. `return Math.floor(e / EA_EPG);` 改成 `return e % EA_G;`（expert 轮流放：e 在 GPU e mod 4）：`all (file fails to load) failed`
2. `return Math.floor(t / EA_TPG);` 改成 `return t % EA_G;`（token 轮流放）：`all (file fails to load) failed`
3. `(s[eaHomeOf(t)][eaGpuOf(e)] += 1)` 改成 `(s[eaGpuOf(e)][eaHomeOf(t)] += 1)`（份数矩阵转置了（行收、列发））：`9 failed`
4. `=> m[0].map((_, j) => m.map((row) => row[j]));` 改成 `=> m.map((row) => [...row]);`（combine 没有转置）：`6 failed`
5. `p[b] - p[a] || a - b` 改成 `p[b] - p[a] || b - a`（一样大时取编号大的）：`1 failed`
6. `gate.push(g.map((x) => x / z));` 改成 `gate.push(g);`（门权重没有在选中的两个上归一化）：`4 failed`
7. `Math.exp(x - m)` 改成 `Math.exp(2 * (x - m))`（softmax 多了温度）：`4 failed`
8. `a + r[i], 0)` 改成 `a + r[m.length - 1 - i], 0)`（本卡的份数读成反对角线）：`all (file fails to load) failed`
9. `reduce((a, b) => a + b, 0) - eaLocal(m);` 改成 `reduce((a, b) => a + b, 0);`（过网络的份数算上了本卡的）：`4 failed`
10. `return Math.ceil((cf * k * t) / e);` 改成 `return Math.floor((cf * k * t) / e);`（容量向下取整）：`1 failed`
11. `return Math.ceil((cf * k * t) / e);` 改成 `return Math.ceil((cf * t) / e);`（容量漏了 k）：`5 failed`
12. `* EA_NBYTES) / 1024}` 改成 `* EA_NBYTES) / 1000}`（KiB 按 1000 字节）：`4 failed`
13. `}\u00a0KiB`;` 改成 `} KiB`;`（KiB 前面不是不断行的空格）：`4 failed`
14. `return x.toFixed(3);` 改成 `return x.toFixed(2);`（两位小数）：`4 failed`
15. `const recv = eaColSums(s).map((c, j) => c - s[j][j]);` 改成 `const recv = eaColSums(s);`（收的份数算上了本卡的）：`3 failed`
16. `const back = eaRowSums(eaTranspose(s)).map((c, i) => c - s[i][i]);` 改成 `const back = eaRowSums(s).map((c, i) => c - s[i][i]);`（combine 发的份数按 dispatch 的行算）：`3 failed`
17. `ratio: String(gpus[busy] / (copies / EA_G)),` 改成 `ratio: String(gpus[busy] / (copies / EA_E)),`（最忙的卡和每个 expert 的平均比）：`3 failed`
18. `over: String(loads.reduce((a, c) => a + Math.max(0, c - cap), 0)),` 改成 `over: String(loads.filter((c) => c > cap).length),`（超出容量的数成了超出的 expert 个数）：`3 failed`
19. `p1: eaF3(prob[EA_FEAT][0]),\n    p2: eaF3(prob[EA_FEAT][1]),` 改成 `p1: eaF3(prob[EA_FEAT][1]),\n    p2: eaF3(prob[EA_FEAT][0]),`（两个概率对调）：`2 failed`
20. `w1: eaF3(gate[EA_FEAT][0]),` 改成 `w1: eaF3(prob[EA_FEAT][0]),`（第一个门权重写成了没归一化的概率）：`3 failed`
21. `perTok: eaKiB((4 * wire) / EA_T),` 改成 `perTok: eaKiB((2 * wire) / EA_T),`（每个 token 只算前向的两次）：`2 failed`
22. `wire4: String(4 * wire),` 改成 `wire4: String(2 * wire),`（训练时只算两次）：`3 failed`
23. `recvMean: String(wire / EA_G),` 改成 `recvMean: String(wire / EA_T),`（平均按 token 数除）：`2 failed`
24. `perm: step >= 1,` 改成 `perm: step >= 2,`（排好的段晚一步出现）：`5 failed`
25. `expert: step >= 3,` 改成 `expert: step >= 2,`（expert 的柱早一步出现）：`5 failed`
26. `out: step >= 5 };` 改成 `out: step >= 6 };`（输出晚一步出现）：`5 failed`
27. `step < 6 ? 'combine' : 'bwd';` 改成 `step < 5 ? 'combine' : 'bwd';`（第 ⑥ 步画成反向）：`3 failed`
28. `if (mat === 'dispatch' || mat === 'bwd') return s;` 改成 `if (mat === 'dispatch') return s;`（反向的第一次画成转置）：`8 failed`
29. `w: n * EAX.UNIT - EAX.SGAP` 改成 `w: n * EAX.UNIT`（段和段之间没有空隙）：`2 failed`
30. `if (n === 0) return;\n` 改成 ``（份数是 0 的段也画）：`1 failed`
31. `(e % EA_EPG) * EAX.EPAIR` 改成 `(e % EA_EPG) * EAX.BW`（一组里的两根柱贴在一起）：`2 failed`
32. `return EAX.BASE - n * EAX.EUNIT;` 改成 `return EAX.BASE - n * EAX.EUNIT - 1;`（柱的上边错 1）：`2 failed`
33. `k >= 1 && k <= e)` 改成 `k >= 1 && k <= e + 1)`（k 的守卫放过 E + 1）：`1 failed`
34. `e >= 0 && e < EA_E)` 改成 `e >= 0 && e <= EA_E)`（expert 的守卫放过 8）：`1 failed`
35. `Number.isInteger(t) && t >= 0 && t < EA_T` 改成 `Number.isInteger(t) && t < EA_T`（token 的守卫放过负数）：`1 failed`
36. `if (idx.length !== EA_T)` 改成 `if (idx.length > EA_T)`（少几行也不报错）：`1 failed`
37. `Number.isInteger(x) && x > 0)) throw` 改成 `Number.isInteger(x) && x >= 0)) throw`（容量的守卫放过 0）：`1 failed`
38. `Number.isFinite(cf) && cf > 0` 改成 `Number.isFinite(cf) && cf >= 0`（容量因子的守卫放过 0）：`1 failed`
39. `Number.isInteger(copies) && copies >= 0)) throw new Error(`copies must be a non-negative integer, got ${copies}`);\n  return` 改成 `Number.isInteger(copies) && copies >= -1)) throw new Error(`copies must be a non-negative integer, got ${copies}`);\n  return`（KiB 的守卫放过 −1）：`1 failed`
40. `x >= 0 && x <= 1)` 改成 `x >= 0 && x <= 1.01)`（三位小数的守卫放过 1.001）：`1 failed`
41. `step >= 0 && step < EA_STEP_COUNT` 改成 `step >= 0 && step <= EA_STEP_COUNT`（步数的守卫放过 7）：`1 failed`
42. `if (!(row.length > 0 && row.every(Number.isFinite)))` 改成 `if (!row.every(Number.isFinite))`（softmax 收空行）：`1 failed`
43. `  if (!logits.every((r) => r.length === e)) throw new Error('every token has the same number of logits');\n` 改成 ``（不查每行一样长）：`1 failed`
44. ``k must be an integer in [1, ${e}], got ${k}`` 改成 ``k must be an integer in [1, ${e}], got k = ${k}``（错误信息改了）：`1 failed`
45. `Number.isInteger(n) && n >= 0)) throw new Error(`copies must be a non-negative integer, got ${n}`)` 改成 `Number.isInteger(n) && n >= -1)) throw new Error(`copies must be a non-negative integer, got ${n}`)`（柱高的守卫放过 −1）：`1 failed`
46. `g >= 0 && g < EA_G)` 改成 `g >= 0 && g <= EA_G)`（GPU 的守卫放过 4）：`1 failed`
47. `throw new Error(`no matrix at mat = ${mat}`);` 改成 `return s;`（none 也给矩阵）：`1 failed`
48. `[1.2, -0.2, 0.2, 0.1, 0.1, -0.1, 1.9, 0.5],` 改成 `[1.2, -0.2, 0.2, 0.1, 0.1, -0.1, 1.9, 1.3],`（t7 的第二选择换成 e7）：`9 failed`
49. `export const EA_FEAT = 0;` 改成 `export const EA_FEAT = 1;`（讲门权重的换成 t1）：`4 failed`
50. `export const EA_CF = 1;` 改成 `export const EA_CF = 1.25;`（容量因子 1.25）：`5 failed`
`src/components/viz/EpA2aStepper.tsx`：

51. `title: '② permute：按目的卡排好',` 改成 `title: '② permute：按目的卡排序',`（第 ② 步的标题）：`2 failed`
52. `GPU 1 要算 14 份，平均是 8 份` 改成 `GPU 1 要算 14 份，平均是 7 份`（第 ④ 步说明里的平均）：`1 failed`
53. `${RD.wire}\u00a0份过网络，共 ${RD.wireKiB}；` 改成 `${RD.local}\u00a0份过网络，共 ${RD.wireKiB}；`（读屏说明里的过网络份数）：`1 failed`
54. `；${EA_ARIA[step]}`}>` 改成 `；${EA_ARIA[0]}`}>`（读屏说明停在第 ① 步）：`1 failed`
55. `<div className="eax" data-step={step} data-mat={sh.mat}>` 改成 `<div className="eax" data-step={0} data-mat={sh.mat}>`（data-step 停在 0）：`1 failed`
56. `<div className="eax" data-step={step} data-mat={sh.mat}>` 改成 `<div className="eax" data-step={step} data-mat="dispatch">`（data-mat 写死）：`2 failed`
57. `cls={`eax__cell eax__c${eaGpuOf(c.e)}` 改成 `cls={`eax__cell eax__c${eaHomeOf(c.t)}`（token 的格子按 token 所在的卡上色）：`1 failed`
58. `local: eaGpuOf(e) === eaHomeOf(t)` 改成 `local: eaGpuOf(e) !== eaHomeOf(t)`（虚线框画反）：`1 failed`
59. `cls={`eax__seg eax__c${s.dst}` 改成 `cls={`eax__seg eax__c${s.g}`（段按发的卡上色）：`1 failed`
60. `eax__c${sh.mat === 'combine' ? i : j}` 改成 `eax__c${j}`（combine 的矩阵按收的卡上色）：`1 failed`
61. `${i === j ? ' eax__mcell--local' : ''}` 改成 `${i === 0 ? ' eax__mcell--local' : ''}`（矩阵的虚线框不在对角线上）：`1 failed`
62. `<g className="eax__mat" data-hl={sh.mat}>` 改成 `<g className="eax__mat" data-hl="dispatch">`（矩阵的 key 写死）：`1 failed`
63. `className={`eax__bar eax__c${eaGpuOf(e)}`}` 改成 `className={`eax__bar eax__c${e % EA_G}`}`（柱的颜色按 e mod 4）：`1 failed`
64. `className="eax__hit" x={c.x} y={c.y} width={EAX.TW} height={EAX.CELL_H}` 改成 `className="eax__hit" x={c.x} y={c.y} width={EAX.TW + 4} height={EAX.CELL_H}`（token 格子接指针的矩形比格子宽）：`1 failed`
65. `className="eax__hit" x={eaxBarX(e)} y={eaxBarY(LOADS[e])}` 改成 `className="eax__hit" x={eaxBarX(e)} y={eaxBarY(LOADS[e]) - 20}`（柱接指针的矩形比柱高）：`1 failed`
66. `className="eax__hit" x={eaxMatX(j)} y={eaxMatY(i)} width={EAX.MW} height={EAX.MH}` 改成 `className="eax__hit" x={eaxMatX(j)} y={eaxMatY(i)} width={EAX.MSTEP} height={EAX.MH}`（矩阵格子接指针的矩形伸到下一格）：`1 failed`
67. `<p className="eax__row" data-hl="expert">` 改成 `<p className="eax__row" data-hl="combine">`（读数行的 key 对错）：`1 failed`
68. `<b data-v="recvN">{RD.recvN}</b>` 改成 `<b data-v="recvN">{RD.recvMean}</b>`（读数换成了平均）：`1 failed`
69. `{step >= 4 && (` 改成 `{step >= 3 && (`（combine 那一行早一步出现）：`1 failed`
70. `{step === 6 && (` 改成 `{step >= 5 && (`（反向那一行早一步出现）：`1 failed`
71. `{'\u00a0份；8\u00a0个 expert 平均各 '}` 改成 `{' 份；8\u00a0个 expert 平均各 '}`（读数里少一个不断行的空格）：`1 failed`
72. `className={g === BUSY ? 'eax__glabel eax__glabel--max' : 'eax__glabel'}` 改成 `className={g === 0 ? 'eax__glabel eax__glabel--max' : 'eax__glabel'}`（加粗的不是最忙的卡）：`1 failed`
73. `eaxBarY(eaCapacity(EA_T, EA_E, EA_K, EA_CF))` 改成 `eaxBarY(eaCapacity(EA_T, EA_E, 1, EA_CF))`（容量线按 k = 1 画）：`1 failed`
74. `combine: 'combine 的份数（行发，列收）',` 改成 `combine: 'dispatch 的份数（行发，列收）',`（combine 的矩阵标题）：`1 failed`
75. `按目的卡排好、要发出去的份（格里是份数）` 改成 `按目的卡排好、要发出去的份`（段的标题）：`1 failed`
76. `颜色是 expert 所在的卡；虚线框是 expert 就在本卡上，这一份不过网络` 改成 `颜色是 token 所在的卡；虚线框是 expert 就在本卡上，这一份不过网络`（图例的字）：`1 failed`
77. `BF16 算是 14336 字节` 改成 `BF16 算是 14000 字节`（说明里的字节数）：`1 failed`
78. `y={eaxBarY(LOADS[e]) - 3}` 改成 `y={eaxBarY(LOADS[e]) + 9}`（柱上的份数写进柱里）：`1 failed`
79. `依次看路由、按目的卡排好、dispatch` 改成 `依次看路由、dispatch`（整体的读屏说明）：`1 failed`
80. `{`t${t}`}` 改成 `{`t${t + 1}`}`（token 的名字从 1 起）：`1 failed`
81. `text={`y${t}`}` 改成 `text={`y${t % 4}`}`（输出的名字）：`1 failed`
82. `{`GPU ${g} · e${g * EA_EPG} e${g * EA_EPG + 1}`}` 改成 `{`GPU ${g} · e${g} e${g + 4}`}`（面板标题写的 expert）：`1 failed`
83. `{eaRowSums(mat).map((n, i) => (` 改成 `{eaColSums(mat).map((n, i) => (`（行的合计写成列的）：`1 failed`
84. `从 GPU\u00a0${eaGpuOf(FEAT_A)} 回来` 改成 `从 GPU\u00a0${eaHomeOf(EA_FEAT)} 回来`（t0 的 e2 那份写成从本卡回来）：`1 failed`
85. `{`${g === 0 ? '' : '，'}GPU\u00a0${g} `}` 改成 `{`${g === 0 ? '' : '，'}GPU ${g} `}`（读数里 GPU 和编号之间不是不断行的空格）：`1 failed`

lib 的几条是 brief 点名的几种错：expert 放错卡（轮流放）、token 放错卡，份数矩阵转置了、combine 没有转置，对角线也算过网络，门权重不归一化或没做 softmax，一样大的打分取了编号大的，容量往下取整；还有读数的写法（不断行的空格、KiB 的换算、`toFixed(3)` 的范围）、守卫的两侧和错误信息、每一步显示什么、几何（段宽、柱高、矩阵的位置）。组件的几条是标题和说明里的数和版本、格子的颜色类（矩阵按列还是按行）、虚线框、接指针的矩形的大小和画的次序、读数行的 key 和字、读屏说明、`data-step` 和 `data-mat`。

- [ ] **Step 8: README**

`README.md`，组件清单里 `AbsPosExplorer` 那一条的前面（Task 1、Task 3 在它前面加了 `PipelineExplorer`、`RingAttnStepper`，本条接在它们后面），加本任务的图：

原文：

```yaml
  - `AbsPosExplorer`（absolute-position 的 Explorable，
```

改成：

```yaml
  - `EpA2aStepper`（expert-parallel 的「图示」，`client:visible`）：Stepper，一层 MoE 在 4 张卡上的专家并行，示意。8 个 expert（GPU g 放 e2g、e2g+1）、16 个 token（t4r 到 t4r+3 在 GPU r 上）、每个 token 选 2 个 expert；router 的打分是假设的（偏向 e2），每行 softmax 以后取最大的 2 个，再在这 2 个上归一化。份数按（token, expert）算，一个 token 选了同一张卡上的两个 expert 时算两份（t9，上界）；每份按 DeepSeek-V3 的隐藏维度 7168、BF16 算是 14 KiB（1 KiB 是 1024 字节）。7 步：① 路由（每个 token 两格，颜色是 expert 所在的卡，虚线框是留在本卡的份）、② permute（每张卡按目的卡排好的段，份数 2 / 4 / 1 / 1 等）、③ dispatch（4 × 4 的份数矩阵，行发列收，对角线的 8 份留在本卡，24 份、336 KiB 过网络，GPU 1 从别的卡收 11 份）、④ expert 计算（每个 expert 的份数 4 / 2 / 9 / 5 / 3 / 2 / 4 / 3，每张卡 6 / 14 / 5 / 7，GPU 1 是平均的 1.75 倍；虚线是容量因子 1 时的容量 4，超出 6 份）、⑤ combine（矩阵转置）、⑥ unpermute（放回原位的输出，t0 的门权重 0.731、0.269）、⑦ 反向的两次 all-to-all（一层一步 4 次，96 份、1344 KiB，平均每个 token 84 KiB）；画图的是 `EpA2aFigure`（`step`）。联动 key：`route`、`permute`、`dispatch`、`expert`、`combine`、`unpermute`、`bwd`（矩阵在第 ⑦ 步换成 `bwd`），各是图里那一组格子（每个格子上面盖一个一样大的透明矩形接指针）、一行读数和解法里的一行代码。数据和几何在 `src/lib/ep-a2a.ts`。
  - `AbsPosExplorer`（absolute-position 的 Explorable，
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  154 passed (154)`、`Tests  1573 passed (1573)`（多了 `ep-a2a.test.tsx` 的 20 个）；pytest `1524 passed`（和 Task 4 以后一样）；`142 page(s) built`（和 Task 4 以后一样）。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（没有这个 venv 就跳过）
Expected：`1524 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1934 passed`、`12 skipped`（和 Task 4 以后一样，本任务没有页面）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -c "eax__" src/styles/viz.css`
Expected：`24`（新加的一节里写了 `eax__` 的行；开始前是 0）。

- [ ] **Step 10: 图的源文件里的措辞和缩写**

Run: `command grep -n "缩小\|少了*[ 0-9.]*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少\|乘以\|单作者\|省了*[ 0-9.]*倍\|慢了*[ 0-9.]*倍" src/lib/ep-a2a.ts src/components/viz/EpA2aStepper.tsx tests/unit/ep-a2a.test.tsx`
Expected：没有输出。

Run: `python3 -I .superpowers/sdd/15b-logs/scripts/figabbr.py src/components/viz/EpA2aStepper.tsx src/lib/ep-a2a.ts`
Expected：`EpA2aStepper.tsx []` 和 `ep-a2a.ts []`（图里的全大写词都已登记；`DeepSeek-V3`、`GShard` 不是全大写）。

Run: `python3 .superpowers/sdd/10c-logs/colons.py src/lib/ep-a2a.ts src/components/viz/EpA2aStepper.tsx tests/unit/ep-a2a.test.tsx`
Expected：没有输出（没有一句话里有两个全角冒号；步的标题里的一个冒号是标题本身）。

- [ ] **Step 11: 提交**

```bash
git add src/lib/ep-a2a.ts src/components/viz/EpA2aStepper.tsx tests/unit/ep-a2a.test.tsx src/styles/viz.css README.md
git commit -m "feat: EpA2aStepper, expert-parallel's Stepper (a sketch of one MoE layer under expert parallelism on 4 GPUs with 8 experts, GPU g holding e2g and e2g+1, and 16 tokens, t4r to t4r+3 on GPU r, each choosing 2 experts by hypothetical router logits skewed towards e2: softmax over the 8 experts, the top 2 with ties to the lower index, renormalised over those 2 as GShard 2006.16668 v1 does for its top-2): seven steps, ① the routing (two cells a token, coloured by the expert's GPU, the 8 copies whose expert is on the token's own GPU outlined), ② permute (each GPU's 8 copies in one segment per destination, 2 / 4 / 1 / 1, 2 / 3 / 1 / 2, 1 / 4 / 1 / 2, 1 / 3 / 2 / 2), ③ dispatch (the 4 × 4 send matrix, rows sending and columns receiving, row sums 8, column sums 6 / 14 / 5 / 7, the diagonal's 8 copies local and 24 copies, 336 KiB, on the wire at 14 KiB a copy for DeepSeek-V3's hidden size 7168 in BF16, GPU 1 receiving 11 from the others against a mean of 6), ④ the expert compute (copies per expert 4 / 2 / 9 / 5 / 3 / 2 / 4 / 3, GPU 1 at 14, 1.75 times the mean of 8, the dashed capacity line at C = ⌈1 × 2 × 16 / 8⌉ = 4 with 6 copies over it, DeepSeek-V3 2412.19437 v2 §2.1.2 dropping none), ⑤ combine (the transpose, coloured by the sending expert GPU), ⑥ unpermute (the outputs back in place, t0's softmax 0.437 and 0.161 renormalised to 0.731 and 0.269) and ⑦ the backward's two all-to-alls (four a layer a step as in DeepSeek-V3 v2's figure 4, 96 copies, 1344 KiB, 84 KiB a token); a copy is counted per (token, expert) pair, so t9's e3 and e2 on GPU 1 are two copies, an upper bound; keys route, permute, dispatch, expert, combine, unpermute and bwd, each a group of cells, a readout row and (from Task 6) a code line, every cell taking the pointer through a transparent rect of exactly its own size drawn after it, none narrower than 8 and none overlapping at any step; data and geometry in src/lib/ep-a2a.ts with guards (eaSoftmax, eaRoute, eaGpuOf, eaHomeOf, eaSendCounts, eaTranspose, eaExpertLoads, eaRowSums, eaColSums, eaLocal, eaWire, eaCapacity, eaKiB, eaF3, eaReadouts, eaShown, eaMatrix, eaxTokX, eaxSegs, eaxMatX, eaxMatY, eaxBarX, eaxBarY); a unit test pinning the routing, the matrix, the loads, every readout, every guard and its message, what each step shows, every cell's geometry, class and label, the aria-label, data-step and data-mat at all seven steps, the readout rows and their text per step, the legend, the note and the captions' paper versions (85 mutations killed); the eax__ CSS section after the previous section and README's figure list (Vitest 154 files / 1573, pytest 1524 on torch 2.12.0 and 2.15.0, 142 pages)"
```

---

### Task 6: expert-parallel 知识点（分步图在 Task 5），分布式模块的第七页；moe-basics、moe-load-balancing、moe-inference、collectives-ddp 指过来，术语表的 `EP` 改指本页

**推荐模型：** standard（解法、测试、页面、spec 照抄；glossary 一处、moe-basics 一处、moe-load-balancing 两处、moe-inference 两处、collectives-ddp 三处、activation-recompute 一处、zero-fsdp 一处、pipeline-parallel 一处、它的 spec 两处、context-parallel 两处、它的 spec 三处、moe-inference、collectives-ddp 的 spec 各一处、zero-fsdp 的 spec 两处、README 三处，都按原文替换）

**Files:**
- Create: `solutions/distributed/expert_parallel.py`、`solutions/distributed/test_expert_parallel.py`、`src/content/topics/distributed/expert-parallel.mdx`、`tests/e2e/expert-parallel.spec.ts`
- Modify: `src/data/glossary.ts`（`EP` 一条的说明和详解页）、`src/content/topics/architectures/moe-basics.mdx`（`moe-basics-tradeoffs` 的「通信」一项末尾）、`src/content/topics/architectures/moe-load-balancing.mdx`（`related`、`moe-lb-why` 的「等最忙的」一项末尾）、`src/content/topics/inference/moe-inference.mdx`（`related`、`moe-inf-wide-ep` 里训练时 64 路专家并行那一句）、`src/content/topics/distributed/collectives-ddp.mdx`（`related`、`coll-primitives` 的「谁用哪种」、「记号」里 $E_i$ 那一句）、`src/content/topics/distributed/activation-recompute.mdx`（「记号」里 $k$ 那一句）、`src/content/topics/distributed/zero-fsdp.mdx`（「记号」里 `reshard_after_forward` 的 $k$ 那一句）、`src/content/topics/distributed/pipeline-parallel.mdx`（`related`）、`tests/e2e/pipeline-parallel.spec.ts`（测试名、`related` 的断言）、`src/content/topics/distributed/context-parallel.mdx`（`related`、「记号」里 Task 4 写的讲 pipeline-parallel 的那一句后面）、`tests/e2e/moe-inference.spec.ts`（`EP` 的详解页、`related`）、`tests/e2e/collectives-ddp.spec.ts`（`related`）、`tests/e2e/zero-fsdp.spec.ts`（「记号」的公式和定义的次序）、`tests/e2e/context-parallel.spec.ts`（测试名、`related` 的断言、删掉首页卡片的断言）、`README.md`（`EpA2aStepper` 一条末尾、联动 key、解法清单）

**Interfaces:**
- Consumes：Task 5 的 `EpA2aStepper`（默认导出，`client:visible`；7 步，标题见 `EA_STEPS`；联动 key `route`、`permute`、`dispatch`、`expert`、`combine`、`unpermute`、`bwd`；类名和读数的 `b[data-v]` 见 Task 5 的 Produces）和 `src/lib/ep-a2a.ts` 的 `EA_LOGITS`、`EA_*` 常数、守卫的错误信息，`tests/unit/ep-a2a.test.tsx` 的 `ROUTE`、`LOADS`、`SEND`、`READS`（本任务的 `FIG_LOGITS`、`figure_send_counts`、`figure_kib`、`figure_f3`、`figure_readouts` 和它们逐个对上，pytest 读这两个文件）；`solutions/inference/moe_inference.py` 的 `a2a_bytes_per_token`（只读，测试按文件路径加载，模块名 `_moe_inference_for_ep_test`，不改 `sys.path`）；Task 2 的 pipeline-parallel 和 Task 4 的 context-parallel（本任务给两页的 `related` 加上本页，首页卡片的断言从 context-parallel 的 spec 移到本页的 spec）；moe-basics、moe-load-balancing、moe-inference、collectives-ddp、activation-recompute、zero-fsdp 都没审过（`reviewed: false`）。
- Produces：
  - `solutions/distributed/expert_parallel.py`（NumPy，CPU 上模拟，必做）：region 里的 `route_topk(logits, k)`（每行 softmax，取最大的 $k$ 个，一样大时取编号小的，在这 $k$ 个上归一化，返回 `idx`、`gate`）、`capacity_keep(idx, n_experts, cap)`（先排所有 token 的第一选择、再排第二选择，同一轮按 token 顺序）、`permute(idx, keep, gpus, n_experts)`（每张卡按目的卡稳定排序，返回 `order` 和份数矩阵 `send`）、`all_to_all(chunks)`（「卡 × 卡」的块转置）、`ep_moe_forward(x, logits, experts, k, gpus, capacity_factor=None)`（返回 `y` 和 `cache`）、`ep_moe_backward(dy, cache)`（返回 `dx`、`dlogits`、每个 expert 的 `{'wi', 'wo'}` 梯度）；region 外的 `_num`、`_js`、`_int`、守卫 `_check_pos_int`、`_softmax_rows`、`_check_route`、`_check_layout`、`_check_forward`、`_check_dy`，`expert_gpu`、`token_gpu`、`capacity`、`ffn`（GShard 式 (2) 的两层 ReLU FFN）、`_split`、`moe_forward_dense`（不切分的同一层）、`send_counts`、`wire_copies`、`a2a_bytes_per_token(k, gpus, bytes_per_copy)`（`Fraction`）、`training_bytes_per_token(k, gpus, hidden, fp8=False, scale_bytes=0)`，图的常数 `FIG_G`、`FIG_E`、`FIG_K`、`FIG_T`、`FIG_HIDDEN`、`FIG_NBYTES`、`FIG_CF`、`FIG_FEAT`、`FIG_LOGITS` 和图的孪生。代码里挂的 key：`route`（top-k 那一行）、`expert`（容量排队的一行和算 expert 的一行）、`permute`（按目的卡排序的一行）、`dispatch`、`combine`（前向的两次 all-to-all）、`unpermute`（放回原位、按门权重加起来的两行）、`bwd`（反向的两次 all-to-all）。
  - 页面 `distributed/expert-parallel`：标题「专家并行与 all-to-all：dispatch / combine、DeepEP 与训练时的负载」，`order: 7`，5 道题 `ep-calc`（计算）、`ep-steps`（概念）、`ep-compare`（对比）、`ep-a2a-heavy`（开放）、`ep-handwrite`（手撕）；`related: [moe-inference, moe-load-balancing, pipeline-parallel, context-parallel, collectives-ddp]`；`papers` 10 篇（2006.16668、2412.19437、2504.14960、2603.13606 和只在追问里的 2606.04101、2608.28511、2609.35481、2610.00671、2610.05744、2610.09372）；速览 4 次、441 KiB、1:1。
  - 术语表的 `EP` 详解改到本页；moe-basics、moe-load-balancing、moe-inference、collectives-ddp 各接一句指向本页，moe-load-balancing、moe-inference、collectives-ddp、pipeline-parallel、context-parallel 的 `related` 都加上本页；collectives-ddp、activation-recompute、zero-fsdp、context-parallel 的「记号」说本页的 $E$、$k$（本页的「记号」点名了这四页，两边都说，本页的 spec 核对）。README 的 `EpA2aStepper` 一条末尾说解法里的孪生，联动 key 清单接在 Task 4 的 key 后面，解法清单接在 Task 4 的解法后面。模块页列出七页，首页卡片是「分布式训练 / Infra 7 个知识点 · 39 题」，它的数从 context-parallel 的 spec 移到本页的 spec。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/distributed/test_expert_parallel.py`：

````python
"""expert_parallel.py 的测试：路由（softmax 取最大的 k 个、一样大时取编号小的、在这 k 个上归一化）和放法（expert e 在 GPU ⌊e/(E/G)⌋，token t 在 GPU ⌊t/(T/G)⌋）；
permute 的份数矩阵和按定义数的一样，排好的顺序是目的卡、token、第几选择；all_to_all 是块的转置，做两次回到原样；
专家并行的前向在 1、2、4、8 张卡上和不切分的层逐位一样（整数值的数据，不丢和容量因子 0.5、1、1.25 都一样），任意的浮点数据差在 1e-13 以内；
容量按「MoE 基础」那一页的规则丢（图里的 6 份逐个核对），反向的 dx、router 打分和 expert 权重的梯度和 torch 2.12.0、2.15.0 的自动求导（float64）对得上，
前向两次、反向两次 all-to-all 的份数矩阵依次是 send、它的转置、send、它的转置；字节数和计算题里的数，和 solutions/inference/moe_inference.py 的 a2a_bytes_per_token 对得上；
torch 的 all_to_all_single 只用 inspect 读（不建进程组）；守卫的两侧，不改调用者的输入；图的孪生和 src/lib/ep-a2a.ts、tests/unit/ep-a2a.test.tsx 的读数逐个对上，守卫和错误信息一样。"""
import copy
import importlib.util
import inspect
import math
import os
import re
import textwrap
from fractions import Fraction

import numpy as np
import pytest
import torch

import expert_parallel as ep
from expert_parallel import (
    FIG_LOGITS,
    _js,
    a2a_bytes_per_token,
    all_to_all,
    capacity,
    capacity_keep,
    ep_moe_backward,
    ep_moe_forward,
    expert_gpu,
    figure_f3,
    figure_kib,
    figure_readouts,
    figure_send_counts,
    moe_forward_dense,
    permute,
    route_topk,
    send_counts,
    token_gpu,
    training_bytes_per_token,
    wire_copies,
)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BAD_INTS = (-1, 1.5, float('nan'), float('inf'), True, np.True_, '2')
# 不切分的层和 torch 对照时的容差：测到的最大误差是 7.1e-15（expert 权重的梯度），其余不超过 3.6e-15
ATOL = 1e-13
FIG_ROUTE = [[2, 0], [2, 4], [3, 1], [6, 3], [2, 7], [0, 3], [2, 5], [6, 0], [2, 6], [3, 2], [4, 0], [7, 2], [2, 1], [5, 6], [3, 4], [7, 2]]
FIG_SEND = [[2, 4, 1, 1], [2, 3, 1, 2], [1, 4, 1, 2], [1, 3, 2, 2]]


def _read(rel):
    with open(os.path.join(ROOT, rel), encoding='utf-8') as f:
        return f.read()


def make_layer(T, E, h=5, f=7, seed=0, integer=True):
    """T 个 token、E 个 expert 的一层：整数值的 x 和权重（矩阵乘是精确的），打分取一位小数"""
    rng = np.random.default_rng(seed)
    draw = (lambda *s: rng.integers(-3, 4, s).astype(float)) if integer else (lambda *s: rng.normal(size=s))
    x = draw(T, h)
    logits = rng.normal(size=(T, E)).round(1)
    experts = [{'wi': draw(h, f), 'wo': draw(f, h)} for _ in range(E)]
    return x, logits, experts


def kept(cache):
    keep = np.zeros(cache['idx'].shape, dtype=bool)
    for t, j in cache['order']:
        keep[t, j] = True
    return keep


class Log:
    """替换 all_to_all，记下每一次的份数矩阵：m[i][j] 是 GPU i 发给 GPU j 的行数"""

    def __init__(self, monkeypatch):
        self.mats = []
        real = ep.all_to_all
        def logged(chunks):
            self.mats.append(np.array([[len(c[0]) if isinstance(c, tuple) else len(c) for c in row] for row in chunks]))
            return real(chunks)
        monkeypatch.setattr(ep, 'all_to_all', logged)


def test_route_topk_takes_the_k_largest_with_ties_to_the_lower_index_and_renormalises():
    x, logits, _ = make_layer(24, 8, seed=3)
    for k in (1, 2, 3, 8):
        idx, gate = route_topk(logits, k)
        p = np.exp(logits - logits.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        for t in range(24):
            want = sorted(range(8), key=lambda e: (-p[t, e], e))[:k]
            assert idx[t].tolist() == want
            np.testing.assert_allclose(gate[t], p[t, want] / p[t, want].sum(), rtol=1e-15, atol=0)
            # 在这 k 个上归一化，就是只在这 k 个打分上做 softmax（反向用的就是这一点）
            z = np.exp(logits[t, want] - logits[t, want].max())
            np.testing.assert_allclose(gate[t], z / z.sum(), rtol=1e-14, atol=0)
        np.testing.assert_allclose(gate.sum(axis=1), 1, rtol=1e-15, atol=0)
    # 一样大时取编号小的：四个一样大的打分取前两个；打分整体加一个数不改路由
    idx, gate = route_topk([[1.0, 1.0, 1.0, 1.0], [0.0, 2.0, 2.0, 0.0], [3.0, 1.0, 3.0, 3.0]], 2)
    assert idx.tolist() == [[0, 1], [1, 2], [0, 2]] and gate.tolist() == [[0.5, 0.5]] * 3
    assert route_topk(logits + 7, 2)[0].tolist() == route_topk(logits, 2)[0].tolist()


def test_placement_send_counts_and_the_permuted_order():
    assert [expert_gpu(e, 8, 4) for e in range(8)] == [0, 0, 1, 1, 2, 2, 3, 3]
    assert [expert_gpu(e, 16, 4) for e in range(16)] == [e // 4 for e in range(16)]
    assert [token_gpu(t, 16, 4) for t in range(16)] == [t // 4 for t in range(16)]
    assert [token_gpu(t, 24, 8) for t in range(24)] == [t // 3 for t in range(24)]
    for G, E, k in ((1, 8, 2), (2, 8, 2), (4, 8, 2), (8, 8, 2), (4, 16, 4), (2, 4, 1)):
        x, logits, _ = make_layer(24, E, seed=G + E)
        idx, _ = route_topk(logits, k)
        for keep in (np.ones(idx.shape, dtype=bool), capacity_keep(idx, E, capacity(24, E, k, 1.0))):
            order, send = permute(idx, keep, G, E)
            assert send.tolist() == send_counts(idx, keep, G, E).tolist()
            n = 24 // G
            for r, (t, j) in enumerate(order):
                # 每张卡只发自己的 token、没被丢掉的份，一份不多一份不少
                assert sorted(zip(t.tolist(), j.tolist())) == [(a, b) for a in range(r * n, (r + 1) * n) for b in range(k) if keep[a, b]]
                # 按目的卡排好，同一张目的卡里按 token、再按第几选择
                key = [(int(idx[a, b]) // (E // G), int(a), int(b)) for a, b in zip(t, j)]
                assert key == sorted(key)
                assert np.bincount([q[0] for q in key], minlength=G).tolist() == send[r].tolist()
    # 图的份数矩阵：行发、列收，不对称（转置以后不一样）
    idx, _ = route_topk(FIG_LOGITS, 2)
    assert idx.tolist() == FIG_ROUTE
    _, send = permute(idx, np.ones(idx.shape, dtype=bool), 4, 8)
    assert send.tolist() == FIG_SEND and send.T.tolist() != FIG_SEND
    assert figure_send_counts(idx).tolist() == FIG_SEND
    assert wire_copies(send) == 24 and int(np.trace(send)) == 8


def test_all_to_all_is_a_block_transpose_and_doing_it_twice_gives_the_blocks_back():
    for g in range(1, 6):
        chunks = [[(i, j) for j in range(g)] for i in range(g)]
        out = all_to_all(chunks)
        assert out == [[(i, j) for i in range(g)] for j in range(g)]
        assert all_to_all(out) == chunks
    # 份数不一样的块（整数，内积是精确的）：u 按 send 切、v 按 send 的转置切，<all_to_all(u), v> = <u, all_to_all(v)>，所以它的梯度是反方向的 all-to-all
    rng = np.random.default_rng(5)
    s = np.array(FIG_SEND)
    u = [[rng.integers(-9, 10, (s[i, j], 3)) for j in range(4)] for i in range(4)]
    v = [[rng.integers(-9, 10, (s[j, i], 3)) for j in range(4)] for i in range(4)]
    lhs = sum(np.sum(a * b) for ra, rb in zip(all_to_all(u), v) for a, b in zip(ra, rb))
    rhs = sum(np.sum(a * b) for ra, rb in zip(u, all_to_all(v)) for a, b in zip(ra, rb))
    assert lhs == rhs


@pytest.mark.parametrize('G,E,k', [(1, 8, 2), (2, 8, 2), (4, 8, 2), (8, 8, 2), (4, 16, 4), (2, 4, 1), (4, 8, 8)])
def test_the_ep_forward_equals_the_unsplit_layer(G, E, k):
    for cf in (None, 0.5, 1.0, 1.25):
        x, logits, experts = make_layer(24, E, seed=10 * G + E + k)
        y, cache = ep_moe_forward(x, logits, experts, k, G, cf)
        # 整数值的数据：expert 的输出是精确的，门权重乘上去、按第几选择的顺序加起来，两边逐位一样
        assert np.array_equal(y, moe_forward_dense(x, logits, experts, k, cf))
        keep = np.ones(cache['idx'].shape, dtype=bool) if cf is None else capacity_keep(cache['idx'], E, capacity(24, E, k, cf))
        assert kept(cache).tolist() == keep.tolist()
        x, logits, experts = make_layer(24, E, seed=G + k, integer=False)
        y, _ = ep_moe_forward(x, logits, experts, k, G, cf)
        np.testing.assert_allclose(y, moe_forward_dense(x, logits, experts, k, cf), rtol=0, atol=ATOL)
    # 门权重要乘上去、只乘一次：去掉门（全 1）或者乘两次，结果都和不切分的层不一样
    x, logits, experts = make_layer(24, E, seed=1)
    y, cache = ep_moe_forward(x, logits, experts, k, G)
    o, gate = cache['o'], cache['gate']
    assert np.array_equal(y, (gate[..., None] * o).sum(axis=1))
    if k > 1:
        assert not np.allclose(o.sum(axis=1), y) and not np.allclose((gate[..., None] ** 2 * o).sum(axis=1), y)


def test_capacity_drops_follow_the_moe_basics_rule():
    assert capacity(16, 8, 2, 1) == 4 and capacity(4096, 64, 2, 1.25) == 160 and capacity(16, 8, 2, 1.01) == 5
    idx, _ = route_topk(FIG_LOGITS, 2)
    keep = capacity_keep(idx, 8, 4)
    dropped = sorted((t, j) for t in range(16) for j in range(2) if not keep[t, j])
    # e2 收 9 份，第一选择 t0、t1、t4、t6 留下，t8、t12 丢掉，第二选择 t9、t11、t15 全丢
    # e3 收 5 份，第一选择 t2、t9、t14 和第二选择 t3 留下，t5 丢掉
    assert dropped == [(5, 1), (8, 0), (9, 1), (11, 1), (12, 0), (15, 1)]
    assert [int(idx[t, j]) for t, j in dropped] == [3, 2, 2, 2, 2, 2]
    loads = np.bincount(idx.reshape(-1), minlength=8)
    kept_per_expert = np.bincount(idx[keep], minlength=8)
    assert kept_per_expert.tolist() == np.minimum(loads, 4).tolist() and int((~keep).sum()) == int(np.maximum(loads - 4, 0).sum()) == 6
    # 任意的路由：每个 expert 留下 min(收到的, C) 份；丢掉的第一选择所在的 expert，第一选择就已经满了
    for seed in range(20):
        _, logits, _ = make_layer(24, 8, seed=seed)
        for k in (1, 2, 3):
            idx, _ = route_topk(logits, k)
            for cap in (1, 2, 4, 7):
                keep = capacity_keep(idx, 8, cap)
                assert np.bincount(idx[keep], minlength=8).tolist() == np.minimum(np.bincount(idx.reshape(-1), minlength=8), cap).tolist()
                for t, j in zip(*np.nonzero(~keep)):
                    e = idx[t, j]
                    ahead = int((idx[:, :j] == e).sum()) + int((idx[:t, j] == e).sum())
                    assert ahead >= cap
                for t, j in zip(*np.nonzero(keep)):
                    e = idx[t, j]
                    assert int((idx[:, :j] == e).sum()) + int((idx[:t, j] == e).sum()) < cap
    # 丢掉的那份是 0，门权重不重新归一化；两份都丢掉的 token 输出是 0（只剩残差）
    x, logits, experts = make_layer(16, 8, seed=2)
    y, cache = ep_moe_forward(x, np.array(FIG_LOGITS), experts, 2, 4, 1)
    gate = cache['gate']
    assert np.array_equal(y[5], gate[5, 0] * ep.ffn(experts[0], x[5:6])[0])
    assert np.array_equal(y[8], gate[8, 1] * ep.ffn(experts[6], x[8:9])[0])
    # 图的容量因子取 1：要发的 26 份，过网络的从 24 份降到 19 份（t5 那份本来留在本卡），GPU 1 只算 8 份
    assert cache['send'].sum() == 26 and wire_copies(cache['send']) == 19 and cache['send'][:, 1].sum() == 8
    y, cache = ep_moe_forward(x, np.array(FIG_LOGITS), experts, 2, 4, 0.25)
    assert capacity(16, 8, 2, 0.25) == 1 and not np.any(y[~kept(cache).any(axis=1)])


@pytest.mark.parametrize('G', [1, 2, 4, 8])
@pytest.mark.parametrize('cf', [None, 1.0])
def test_the_backward_matches_torch_autograd_of_the_unsplit_layer(G, cf, monkeypatch):
    x, logits, experts = make_layer(24, 8, seed=G, integer=False)
    log = Log(monkeypatch)
    y, cache = ep_moe_forward(x, logits, experts, 2, G, cf)
    dy = np.random.default_rng(G).normal(size=y.shape)
    dx, dlogits, grads = ep_moe_backward(dy, cache)
    # 前向两次、反向两次：dispatch、combine、combine 的反向（和 dispatch 同向）、dispatch 的反向（和 combine 同向）
    s = cache['send']
    assert [m.tolist() for m in log.mats] == [s.tolist(), s.T.tolist(), s.tolist(), s.T.tolist()]
    X = torch.tensor(x, requires_grad=True)
    L = torch.tensor(logits, requires_grad=True)
    Wi = [torch.tensor(w['wi'], requires_grad=True) for w in experts]
    Wo = [torch.tensor(w['wo'], requires_grad=True) for w in experts]
    idx, keep = cache['idx'], kept(cache)
    top = torch.softmax(L, dim=1).gather(1, torch.tensor(idx))
    gate = top / top.sum(dim=1, keepdim=True)
    rows = []
    for t in range(24):
        acc = torch.zeros(5, dtype=torch.float64)
        for j in range(2):
            if keep[t, j]:
                e = idx[t, j]
                acc = acc + gate[t, j] * (torch.relu(X[t] @ Wi[e]) @ Wo[e])
        rows.append(acc)
    Y = torch.stack(rows)
    (Y * torch.tensor(dy)).sum().backward()
    np.testing.assert_allclose(y, Y.detach().numpy(), rtol=0, atol=ATOL)
    np.testing.assert_allclose(dx, X.grad.numpy(), rtol=0, atol=ATOL)
    np.testing.assert_allclose(dlogits, L.grad.numpy(), rtol=0, atol=ATOL)
    for e in range(8):
        for name, w in (('wi', Wi[e]), ('wo', Wo[e])):
            want = np.zeros(w.shape) if w.grad is None else w.grad.numpy()
            np.testing.assert_allclose(grads[e][name], want, rtol=0, atol=ATOL)
    # 没选中的打分梯度是 0
    chosen = np.zeros(logits.shape, dtype=bool)
    np.put_along_axis(chosen, idx, True, axis=1)
    assert not np.any(dlogits[~chosen])


def test_torch_all_to_all_single_is_read_with_inspect_only():
    """torch 2.12.0 和 2.15.0：all_to_all_single 收两组 split sizes（份数不一样的 all-to-all），all_to_all 没有；
    torch.distributed.nn.functional 里带自动求导的那个，反向是把两组 split sizes 对调的 all-to-all。只读源码，不建进程组"""
    import torch.distributed as dist
    import torch.distributed.nn.functional as dnf
    assert not dist.is_initialized()
    p = inspect.signature(dist.all_to_all_single).parameters
    assert list(p)[:6] == ['output', 'input', 'output_split_sizes', 'input_split_sizes', 'group', 'async_op']
    assert [p[n].default for n in ('output_split_sizes', 'input_split_sizes', 'group', 'async_op')] == [None, None, None, False]
    assert list(inspect.signature(dist.all_to_all).parameters) == ['output_tensor_list', 'input_tensor_list', 'group', 'async_op']
    assert '`all_to_all_single` is experimental and subject to change' in dist.all_to_all_single.__doc__
    src = inspect.getsource(dnf._AlltoAllSingle)
    assert 'ctx.output_split_sizes = input_split_sizes' in src and 'ctx.input_split_sizes = output_split_sizes' in src
    back = src[src.index('def backward'):]
    assert '_AlltoAllSingle.apply' in back and 'ctx.output_split_sizes' in back and 'ctx.input_split_sizes' in back
    assert not dist.is_initialized()


def test_byte_counts_and_the_calc_answer():
    # 一次 all-to-all，BF16，DeepSeek-V3 的 k = 8、hidden 7168、64 路专家并行：8 × 14336 × 63/64
    one = a2a_bytes_per_token(8, 64, 2 * 7168)
    assert one == 112896 and one / 1024 == Fraction(441, 4)
    # 一层每步四次：451584 字节 = 441 KiB
    assert training_bytes_per_token(8, 64, 7168) == 4 * one == 451584 == 441 * 1024
    # FP8 每份 7168 字节加 56 个 FP32 缩放因子（224 字节）：一次 58212 字节，是 BF16 的 0.516 倍
    assert 224 == 7168 // 128 * 4
    fp8 = a2a_bytes_per_token(8, 64, 7168 + 224)
    assert fp8 == 58212 and f'{float(fp8 / one):.3f}' == '0.516'
    both = training_bytes_per_token(8, 64, 7168, fp8=True, scale_bytes=224)
    assert both == 2 * fp8 + 2 * one == 342216 and f'{100 * float(both / 451584):.1f}' == '75.8'
    assert f'{float(both) / 1024:.0f}' == '334'
    # 每个 token 最多送到 4 个节点、每个节点经 InfiniBand 一份：FP8 时一次 dispatch 最多 4 × 7392 字节
    assert 4 * (7168 + 224) == 29568
    assert training_bytes_per_token(8, 64, 7168, fp8=True) == 338688 and Fraction(338688, 451584) == Fraction(3, 4)
    # 一张卡时都留在本卡；G 越大越接近 k 份
    assert a2a_bytes_per_token(8, 1, 14336) == 0 and a2a_bytes_per_token(2, 4, 14336) == Fraction(3, 2) * 14336
    # 和 moe-inference 那一页的公式（前向的 dispatch 加 combine）对得上：按文件路径读，不改 sys.path
    spec = importlib.util.spec_from_file_location('_moe_inference_for_ep_test', os.path.join(ROOT, 'solutions/inference/moe_inference.py'))
    mi = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mi)
    for k, g in ((8, 64), (8, 8), (4, 8), (2, 4), (8, 1)):
        assert mi.a2a_bytes_per_token(k, g) == 2 * a2a_bytes_per_token(k, g, 2 * 7168)
    assert mi.a2a_bytes_per_token(8, 64) == 225792 and mi.a2a_bytes_per_token(8, 8) == 200704
    # 图：16 个 token 各 2 份、4 张卡，过网络 24 份，正好是均匀时的 32 × 3/4；一次 336 KiB，四次 1344 KiB，每个 token 84 KiB
    assert 16 * a2a_bytes_per_token(2, 4, 1) == 24
    assert 24 * 14336 == 336 * 1024 and 4 * 24 * 14336 / 16 == 84 * 1024


def test_guards_on_both_sides():
    x, logits, experts = make_layer(16, 8)
    with pytest.raises(ValueError, match=r'^at least one token, got 0$'):
        route_topk([], 2)
    with pytest.raises(ValueError, match=r'^every token has the same number of logits$'):
        route_topk([[1.0, 2.0], [1.0]], 1)
    for bad in (0, 9) + BAD_INTS:
        with pytest.raises(ValueError, match=rf'^k must be an integer in \[1, 8\], got {re.escape(_js(bad))}$'):
            route_topk(logits, bad)
    assert route_topk(logits, 1)[0].shape == (16, 1) and route_topk(logits, 8)[0].shape == (16, 8)
    for row, msg in (([1.0, float('nan')], '1, NaN'), ([float('inf'), 0], 'Infinity, 0'), ([-float('inf'), 2.5], '-Infinity, 2.5'), ([True, 1.0], 'true, 1'), (['a', 1.0], 'a, 1')):
        with pytest.raises(ValueError, match=rf'^a row of finite logits, got {re.escape(msg)}$'):
            route_topk([row], 1)
    with pytest.raises(ValueError, match=r'^k must be an integer in \[1, 0\], got 1$'):
        route_topk([[]], 1)
    for f, n in ((expert_gpu, 'an expert'), (token_gpu, 'a token')):
        for bad in (8,) + BAD_INTS:
            with pytest.raises(ValueError, match=rf'^{n} in \[0, 7\], got {re.escape(_js(bad))}$'):
                f(bad, 8, 4)
        assert f(0, 8, 4) == 0 and f(7, 8, 4) == 3 and f(np.int64(5), 8, 4) == 2
    for bad in (0,) + BAD_INTS:
        for args, shown in (((bad, 8, 2), (bad, 8, 2)), ((16, bad, 2), (16, bad, 2)), ((16, 8, bad), (16, 8, bad))):
            with pytest.raises(ValueError, match=rf'^tokens, experts and k must be positive integers, got {re.escape(", ".join(_js(v) for v in shown))}$'):
                capacity(*args, 1)
    for bad in (0, -1, float('nan'), float('inf'), True, None, '1'):
        with pytest.raises(ValueError, match=rf'^the capacity factor must be a positive finite number, got {re.escape(_js(bad))}$'):
            capacity(16, 8, 2, bad)
    assert capacity(16, 8, 2, 1e-9) == 1 and capacity(1, 1, 1, 1) == 1
    for bad in (0,) + BAD_INTS:
        with pytest.raises(ValueError, match=rf'^the number of GPUs must be a positive integer, got {re.escape(_js(bad))}$'):
            ep_moe_forward(x, logits, experts, 2, bad)
    with pytest.raises(ValueError, match=r'^the experts must split evenly over the GPUs, got E = 8, G = 3$'):
        ep_moe_forward(x[:12], logits[:12], experts, 2, 3)
    with pytest.raises(ValueError, match=r'^the tokens must split evenly over the GPUs, got T = 12, G = 8$'):
        ep_moe_forward(x[:12], logits[:12], experts, 2, 8)
    with pytest.raises(ValueError, match=r'^one row of logits per token, got 15 rows for 16 tokens$'):
        ep_moe_forward(x, logits[:15], experts, 2, 4)
    with pytest.raises(ValueError, match=r'^one expert per logit, got 7 experts for 8 logits$'):
        ep_moe_forward(x, logits, experts[:7], 2, 4)
    for bad in (x.tolist(), x[0], np.where(np.eye(16, 5) > 0, np.nan, x)):
        with pytest.raises(ValueError, match=r'^x must be a 2-D array of finite numbers, one row per token$'):
            ep_moe_forward(bad, logits, experts, 2, 4)
    with pytest.raises(ValueError, match=r'^the capacity factor must be a positive finite number, got 0$'):
        ep_moe_forward(x, logits, experts, 2, 4, 0)
    with pytest.raises(ValueError, match=r'^the capacity factor must be a positive finite number, got 0$'):
        moe_forward_dense(x, logits, experts, 2, 0)
    assert ep_moe_forward(x, logits, experts, 2, 1)[0].shape == ep_moe_forward(x, logits, experts, 2, 8)[0].shape == (16, 5)
    _, cache = ep_moe_forward(x, logits, experts, 2, 4)
    for bad in (np.zeros((16, 4)), np.zeros((15, 5)), np.full((16, 5), np.inf), np.zeros((16, 5)).tolist()):
        with pytest.raises(ValueError, match=r'^dy must be a finite array of the output shape 16 × 5$'):
            ep_moe_backward(bad, cache)
    with pytest.raises(ValueError, match=r'^one row per token \(16\), got 15$'):
        figure_send_counts(FIG_ROUTE[:15])
    with pytest.raises(ValueError, match=r'^an expert in \[0, 7\], got 8$'):
        figure_send_counts(FIG_ROUTE[:15] + [[8, 0]])
    for bad in (-1, 1.5, float('nan'), float('inf'), True, np.True_, '2'):
        with pytest.raises(ValueError, match=rf'^copies must be a non-negative integer, got {re.escape(_js(bad))}$'):
            figure_kib(bad)
    for bad in (-0.001, 1.001, float('nan'), True, '0.5'):
        with pytest.raises(ValueError, match=rf'^a probability in \[0, 1\], got {re.escape(_js(bad))}$'):
            figure_f3(bad)
    assert figure_kib(0) == '0\u00a0KiB' and figure_f3(0) == '0.000' and figure_f3(1) == '1.000'
    for name, args in (('k', (0, 64, 14336)), ('the number of GPUs', (8, 0, 14336)), ('the bytes per copy', (8, 64, 0))):
        with pytest.raises(ValueError, match=rf'^{name} must be a positive integer, got 0$'):
            a2a_bytes_per_token(*args)
    with pytest.raises(ValueError, match=r'^the hidden size must be a positive integer, got 1.5$'):
        training_bytes_per_token(8, 64, 1.5)
    with pytest.raises(ValueError, match=r"^fp8 must be True or False, got 1$"):
        training_bytes_per_token(8, 64, 7168, fp8=1)
    for bad in (-1, 1.5, float('nan'), True):
        with pytest.raises(ValueError, match=rf'^the scale bytes must be a non-negative integer, got {re.escape(_js(bad))}$'):
            training_bytes_per_token(8, 64, 7168, True, bad)
    assert training_bytes_per_token(8, 64, 7168, False, 224) == 451584


def test_js_prints_like_typescript():
    vals = (2, 2.0, -1, 1.5, -0.5, 0.001, 999999, 1e15, 1e20, 1e21, 1e-7, -2.5e-7, float('nan'), float('inf'), float('-inf'), True, False, '2', None, np.int64(3), 1.75)
    assert [_js(v) for v in vals] == ['2', '2', '-1', '1.5', '-0.5', '0.001', '999999', '1000000000000000', '100000000000000000000', '1e+21', '1e-7', '-2.5e-7', 'NaN', 'Infinity', '-Infinity', 'true', 'false', '2', 'None', '3', '1.75']
    # toFixed(3)：按精确的二进制值取三位小数，正好在中点时取大的（0.0625 是精确的二进制小数，Python 的 :.3f 会给 0.062）
    assert [figure_f3(v) for v in (0.0625, 0.4375, 0.0005, 0.43665882361511, 0.16063780401411)] == ['0.063', '0.438', '0.001', '0.437', '0.161']
    assert f'{0.0625:.3f}' == '0.062'


def test_the_inputs_are_not_changed():
    x, logits, experts = make_layer(16, 8, seed=4)
    saved = copy.deepcopy((x, logits, experts))
    y, cache = ep_moe_forward(x, logits, experts, 2, 4, 1.0)
    dy = np.ones_like(y)
    dy0 = dy.copy()
    ep_moe_backward(dy, cache)
    moe_forward_dense(x, logits, experts, 2, 1.0)
    assert np.array_equal(x, saved[0]) and np.array_equal(logits, saved[1]) and np.array_equal(dy, dy0)
    assert all(np.array_equal(a[n], b[n]) for a, b in zip(experts, saved[2]) for n in ('wi', 'wo'))
    rows = [list(r) for r in FIG_LOGITS]
    route_topk(rows, 2)
    assert rows == [list(r) for r in FIG_LOGITS]
    idx, _ = route_topk(FIG_LOGITS, 2)
    idx0, keep = idx.copy(), np.ones(idx.shape, dtype=bool)
    permute(idx, keep, 4, 8)
    capacity_keep(idx, 8, 4)
    assert np.array_equal(idx, idx0) and keep.all()
    chunks = [[(i, j) for j in range(3)] for i in range(3)]
    all_to_all(chunks)
    assert chunks == [[(i, j) for j in range(3)] for i in range(3)]


def test_the_handwrite_answer_code_matches_the_unsplit_layer():
    mdx = _read('src/content/topics/distributed/expert-parallel.mdx')
    q = mdx[mdx.index('  - id: ep-handwrite'):mdx.index('\npapers:')]
    code = textwrap.dedent(re.search(r'```python\n(.*?)\n *```', q, re.S).group(1))
    ns = {}
    exec(compile(code, 'ep-handwrite', 'exec'), ns)
    for G, E, k in ((1, 8, 2), (2, 8, 2), (4, 8, 2), (8, 8, 2), (4, 16, 4)):
        x, logits, experts = make_layer(24, E, seed=G + k)
        assert np.array_equal(ns['ep_moe_forward'](x, logits, experts, k, G), moe_forward_dense(x, logits, experts, k))
    assert ns['route_topk'](np.array(FIG_LOGITS), 2)[0].tolist() == FIG_ROUTE


def test_figure_twins_match_the_typescript():
    ts = _read('src/lib/ep-a2a.ts')
    block = re.search(r'export const EA_LOGITS: readonly \(readonly number\[\]\)\[\] = \[\n(.*?)\n\];', ts, re.S).group(1)
    assert tuple(tuple(float(v) for v in row.split(',')) for row in re.findall(r'\[([^\]]*)\]', block)) == FIG_LOGITS
    consts = dict(re.findall(r'export const (EA_[A-Z]+) = (\d+);', ts))
    assert {k: int(v) for k, v in consts.items()} == {'EA_G': 4, 'EA_E': 8, 'EA_K': 2, 'EA_T': 16, 'EA_HIDDEN': 7168, 'EA_NBYTES': 2, 'EA_CF': 1, 'EA_FEAT': 0}
    assert (ep.FIG_G, ep.FIG_E, ep.FIG_K, ep.FIG_T, ep.FIG_HIDDEN, ep.FIG_NBYTES, ep.FIG_CF, ep.FIG_FEAT) == (4, 8, 2, 16, 7168, 2, 1, 0)
    unit = _read('tests/unit/ep-a2a.test.tsx')
    lit = lambda name: re.search(rf'^const {name} = (.*);$', unit, re.M).group(1)
    assert lit('ROUTE') == str(FIG_ROUTE) and lit('LOADS') == '[4, 2, 9, 5, 3, 2, 4, 3]'
    send = re.search(r'^const SEND = \[\n(.*?)\n\];', unit, re.S | re.M).group(1)
    assert [[int(v) for v in r.split(',')] for r in re.findall(r'\[([^\]]*)\]', send)] == FIG_SEND
    reads = re.search(r'^const READS: Record<string, string> = \{\n(.*?)\n\};', unit, re.S | re.M).group(1)
    want = {}
    for key, nb, val in re.findall(r"^  (\w+): (nb\()?'([^']*)'\)?,$", reads, re.M):
        want[key] = val.replace('~', '\u00a0') if nb else val
    got = figure_readouts()
    got.update({f'send{i}': r for i, r in enumerate(got.pop('send'))})
    assert got == want and len(want) == 32
    # 图的读数和解法一致：dispatch 过网络 24 份、最忙的 GPU 1 收 14 份；门权重是 σ(1) 和 σ(−1)（t0 的两个打分差 1.0）
    assert figure_readouts()['send'] == [' / '.join(map(str, r)) for r in FIG_SEND]
    assert [figure_f3(1 / (1 + math.exp(-1))), figure_f3(1 / (1 + math.exp(1)))] == [got['w1'], got['w2']]
    # 守卫的错误信息：每一条都原样出现在 TypeScript 里
    for msg in (
        'a row of finite logits, got ',
        'at least one token, got 0',
        'every token has the same number of logits',
        'k must be an integer in [1, ${e}], got ${k}',
        'an expert in [0, ${EA_E - 1}], got ${e}',
        'a token in [0, ${EA_T - 1}], got ${t}',
        'one row per token (${EA_T}), got ${idx.length}',
        'tokens, experts and k must be positive integers, got ${t}, ${e}, ${k}',
        'the capacity factor must be a positive finite number, got ${cf}',
        'copies must be a non-negative integer, got ${copies}',
        'a probability in [0, 1], got ${x}',
    ):
        assert msg in ts
````

- [ ] **Step 2: 跑 pytest，确认失败**

Run: `npm run test:py -- solutions/distributed/test_expert_parallel.py`
Expected：收集时报 `ModuleNotFoundError: No module named 'expert_parallel'`（`1 error`）。

- [ ] **Step 3: 解法**

新建 `solutions/distributed/expert_parallel.py`：

```python
"""专家并行（expert-parallel 的解法）：一层 MoE 分在 G 张卡上，每张卡放 E/G 个 expert、有 T/G 个 token，NumPy，CPU 上模拟。

前向是路由（route_topk）、按目的卡排好（permute）、dispatch 的 all-to-all、每张卡算自己的 expert、combine 的 all-to-all、
放回原位按门权重加起来；反向（ep_moe_backward）是方向反过来的两次 all-to-all，最后把门的梯度传回 router 的打分。
G 张卡用长度为 G 的列表模拟；all_to_all 把「卡 × 卡」的块转置一次（GPU i 的第 j 块送到 GPU j），不起进程组、不开 socket。
expert 是 GShard（2006.16668 v1）式 (2) 的两层 ReLU FFN，wo · ReLU(wi · x)；expert e 在 GPU ⌊e/(E/G)⌋，token t 在 GPU ⌊t/(T/G)⌋。
路由每行做 softmax，取最大的 k 个（一样大时取编号小的），在这 k 个上归一化。给容量因子时按「MoE 基础」那一页的规则排队，
先排所有 token 的第一选择、再排第二选择，同一轮按 token 顺序，每个 expert 留前 C = ⌈cf · k · T/E⌉ 个，整个 batch 一起排。
moe_forward_dense 是不切分的同一层，用来对照；字节数的函数给计算题用。
FIG_LOGITS 和 figure_* 是图的孪生，和 src/lib/ep-a2a.ts 的读数逐个对上，守卫和错误信息一样。
"""
import decimal
import math
import numbers
from fractions import Fraction

import numpy as np


def _num(x):
    """和 TypeScript 的 number 对应：int、float 和 NumPy 的数都算，bool 不算（np.True_ 不是 numbers.Real，也不算）"""
    return isinstance(x, numbers.Real) and not isinstance(x, bool)


def _js(x):
    """按 TypeScript 的 String(x) 打印（NaN、Infinity、2 而不是 2.0、true、字符串原样），错误信息和 src/lib/ep-a2a.ts 的一样"""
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


def _softmax_rows(logits):
    """eaSoftmax 的孪生，按行做；每行先减去最大值"""
    rows = [list(r) for r in logits]
    for r in rows:
        if not (len(r) > 0 and all(_num(v) and math.isfinite(v) for v in r)):
            raise ValueError(f'a row of finite logits, got {", ".join(_js(v) for v in r)}')
    z = np.array(rows, dtype=float)
    ex = np.exp(z - z.max(axis=1, keepdims=True))
    return ex / ex.sum(axis=1, keepdims=True)


def _check_route(logits, k):
    """eaRoute 的守卫，顺序和信息都一样"""
    if len(logits) == 0:
        raise ValueError('at least one token, got 0')
    e = len(logits[0])
    if not all(len(r) == e for r in logits):
        raise ValueError('every token has the same number of logits')
    if not (_int(k) and 1 <= k <= e):
        raise ValueError(f'k must be an integer in [1, {e}], got {_js(k)}')


def _check_layout(n_tokens, n_experts, gpus):
    _check_pos_int('the number of GPUs', gpus)
    if n_experts % gpus:
        raise ValueError(f'the experts must split evenly over the GPUs, got E = {n_experts}, G = {gpus}')
    if n_tokens % gpus:
        raise ValueError(f'the tokens must split evenly over the GPUs, got T = {n_tokens}, G = {gpus}')


def expert_gpu(e, n_experts, gpus):
    """expert e 在哪张卡上：GPU ⌊e/(E/G)⌋（eaGpuOf 的孪生）"""
    if not (_int(e) and 0 <= e < n_experts):
        raise ValueError(f'an expert in [0, {n_experts - 1}], got {_js(e)}')
    return int(e) // (n_experts // gpus)


def token_gpu(t, n_tokens, gpus):
    """token t 在哪张卡上：GPU ⌊t/(T/G)⌋（eaHomeOf 的孪生）"""
    if not (_int(t) and 0 <= t < n_tokens):
        raise ValueError(f'a token in [0, {n_tokens - 1}], got {_js(t)}')
    return int(t) // (n_tokens // gpus)


def capacity(n_tokens, n_experts, k, cf):
    """容量 C = ⌈cf · k · T/E⌉，和「MoE 基础」那一页的定义一样（eaCapacity 的孪生）"""
    if not all(_int(v) and v > 0 for v in (n_tokens, n_experts, k)):
        raise ValueError(f'tokens, experts and k must be positive integers, got {_js(n_tokens)}, {_js(n_experts)}, {_js(k)}')
    if not (_num(cf) and math.isfinite(cf) and cf > 0):
        raise ValueError(f'the capacity factor must be a positive finite number, got {_js(cf)}')
    return math.ceil(cf * k * n_tokens / n_experts)


def ffn(w, x):
    """GShard 式 (2) 的 expert：wo · ReLU(wi · x)，x 的每一行是一个 token"""
    return np.maximum(x @ w['wi'], 0) @ w['wo']


def _split(rows, experts, sizes):
    """按 send 的一行把排好的份切成 G 块，每块连同每份要去的 expert 一起发"""
    cut = np.cumsum(sizes)[:-1]
    return list(zip(np.split(rows, cut), np.split(experts, cut)))


def _check_forward(x, logits, experts, k, gpus, capacity_factor):
    if not (isinstance(x, np.ndarray) and x.ndim == 2 and np.all(np.isfinite(x))):
        raise ValueError('x must be a 2-D array of finite numbers, one row per token')
    _check_route(logits, k)
    t, e = len(logits), len(logits[0])
    if len(x) != t:
        raise ValueError(f'one row of logits per token, got {t} rows for {len(x)} tokens')
    if len(experts) != e:
        raise ValueError(f'one expert per logit, got {len(experts)} experts for {e} logits')
    _check_layout(t, e, gpus)
    if capacity_factor is not None:
        capacity(t, e, k, capacity_factor)


def _check_dy(dy, o):
    if not (isinstance(dy, np.ndarray) and dy.shape == (o.shape[0], o.shape[2]) and np.all(np.isfinite(dy))):
        raise ValueError(f'dy must be a finite array of the output shape {o.shape[0]} × {o.shape[2]}')


# @region:main
def route_topk(logits, k):
    # @step:1 每行做 softmax，取最大的 k 个（一样大时取编号小的，和不切分的层一样），在这 k 个上归一化
    _check_route(logits, k)
    p = _softmax_rows(logits)
    idx = np.argsort(-p, axis=1, kind='stable')[:, :k]  # @hl:route
    top = np.take_along_axis(p, idx, axis=1)
    return idx, top / top.sum(axis=1, keepdims=True)


def capacity_keep(idx, n_experts, cap):
    # @step:2 给容量时先排所有 token 的第一选择，再排第二选择，同一轮按 token 顺序，每个 expert 留前 cap 个
    keep = np.zeros(idx.shape, dtype=bool)
    seen = np.zeros(n_experts, dtype=int)
    for j in range(idx.shape[1]):
        for t in range(idx.shape[0]):
            # ⚠️ 这里整个 batch 一起排，要知道所有卡的路由；GShard 把 token 分成组，每组各自排队（2006.16668 v1 §2.2）
            keep[t, j] = seen[idx[t, j]] < cap  # @hl:expert
            seen[idx[t, j]] += 1
    return keep


def permute(idx, keep, gpus, n_experts):
    # @step:3 每张卡把自己要发的份按目的卡排好；目的卡是 ⌊e/(E/G)⌋，同一张目的卡里按 token、再按第几选择
    n = len(idx) // gpus
    order, send = [], []
    for r in range(gpus):
        t, j = np.nonzero(keep[r * n:(r + 1) * n])  # 行优先：token 在前，第几选择在后
        t = t + r * n
        dst = idx[t, j] // (n_experts // gpus)
        o = np.argsort(dst, kind='stable')  # @hl:permute
        order.append((t[o], j[o]))
        send.append(np.bincount(dst, minlength=gpus))
    return order, np.array(send)


def all_to_all(chunks):
    # @step:4 all-to-all 让 GPU i 的第 j 块送到 GPU j，GPU j 收到的块按发出的卡 0、1、…、G − 1 排，就是「卡 × 卡」的块转置一次
    g = len(chunks)
    return [[chunks[i][j] for i in range(g)] for j in range(g)]


def ep_moe_forward(x, logits, experts, k, gpus, capacity_factor=None):
    _check_forward(x, logits, experts, k, gpus, capacity_factor)
    idx, gate = route_topk(logits, k)
    T, E = len(x), len(experts)
    keep = np.ones(idx.shape, dtype=bool)
    if capacity_factor is not None:
        keep = capacity_keep(idx, E, capacity(T, E, k, capacity_factor))
    order, send = permute(idx, keep, gpus, E)
    # @step:5 dispatch 前，每张卡按 send 的一行把排好的份切成 G 块，连同每份去哪个 expert 一起发
    chunks = [_split(x[t], idx[t, j], send[r]) for r, (t, j) in enumerate(order)]
    recv = all_to_all(chunks)  # @hl:dispatch
    # @step:6 每张卡只有自己的 E/G 个 expert，收到的行按 expert 挑出来算，结果放回原来的行，块的大小不变
    epg = E // gpus
    outs, saved = [], []
    for g, blocks in enumerate(recv):
        xs = np.concatenate([b[0] for b in blocks])
        es = np.concatenate([b[1] for b in blocks])
        ys = np.zeros(xs.shape)
        for e in np.unique(es):
            # ⚠️ 用的是这张卡上的 expert 表，放错卡的份会算错或越界，不会悄悄算对
            ys[es == e] = ffn(experts[g * epg:(g + 1) * epg][e - g * epg], xs[es == e])  # @hl:expert
        outs.append(np.split(ys, np.cumsum([len(b[0]) for b in blocks])[:-1]))
        saved.append((xs, es))
    # @step:7 combine 把结果原路送回，份数矩阵是 dispatch 的转置
    back = all_to_all(outs)  # @hl:combine
    # @step:8 unpermute 把收回的份放回 permute 之前的（token, 第几选择），再按门权重加起来；被丢掉的那份是 0
    o = np.zeros(idx.shape + (x.shape[1],))
    for r, (t, j) in enumerate(order):
        o[t, j] = np.concatenate(back[r])  # @hl:unpermute
    y = (gate[..., None] * o).sum(axis=1)  # @hl:unpermute
    cache = dict(idx=idx, gate=gate, order=order, send=send, o=o, saved=saved,
                 experts=experts, gpus=gpus)
    return y, cache


def ep_moe_backward(dy, cache):
    # @step:9 反向先在本卡算，每份输出的梯度是门权重乘 dy，门的梯度是 dy 和这一份输出的内积
    idx, gate, order, send = cache['idx'], cache['gate'], cache['order'], cache['send']
    _check_dy(dy, cache['o'])
    dgate = (dy[:, None, :] * cache['o']).sum(axis=2)
    chunks = [_split(gate[t, j, None] * dy[t], idx[t, j], send[r])
              for r, (t, j) in enumerate(order)]
    # @step:10 combine 的反向把这些梯度按 dispatch 的方向送到 expert 所在的卡，份数矩阵还是 send
    recv = all_to_all(chunks)  # @hl:bwd
    experts, epg = cache['experts'], len(cache['experts']) // cache['gpus']
    grads = [{'wi': np.zeros(w['wi'].shape), 'wo': np.zeros(w['wo'].shape)}
             for w in experts]
    outs = []
    for g, blocks in enumerate(recv):
        (xs, es), dys = cache['saved'][g], np.concatenate([b[0] for b in blocks])
        dxs = np.zeros(xs.shape)
        for e in np.unique(es):
            m, w = es == e, experts[g * epg:(g + 1) * epg][e - g * epg]
            a = xs[m] @ w['wi']
            # 💡 expert 的权重梯度只在它自己的卡上算，专家并行不为它通信；数据并行的副本之间照常 all-reduce
            dh = (dys[m] @ w['wo'].T) * (a > 0)
            grads[e]['wo'] += np.maximum(a, 0).T @ dys[m]
            grads[e]['wi'] += xs[m].T @ dh
            dxs[m] = dh @ w['wi'].T
        outs.append(np.split(dxs, np.cumsum([len(b[0]) for b in blocks])[:-1]))
    # @step:11 dispatch 的反向把输入的梯度按 combine 的方向送回 token 所在的卡，一个 token 的几份加起来
    back = all_to_all(outs)  # @hl:bwd
    dx = np.zeros(dy.shape)
    for r, (t, j) in enumerate(order):
        np.add.at(dx, t, np.concatenate(back[r]))
    # @step:12 门是选中的 k 个打分上的 softmax，梯度按 softmax 的公式传回打分，没选中的打分梯度是 0
    dlogits = np.zeros((len(dy), len(experts)))
    dsel = gate * (dgate - (gate * dgate).sum(axis=1, keepdims=True))
    np.put_along_axis(dlogits, idx, dsel, axis=1)
    return dx, dlogits, grads
# @endregion


def moe_forward_dense(x, logits, experts, k, capacity_factor=None):
    """不切分的同一层：每个 token 逐个算它选的、没被丢掉的 expert，按门权重加起来（相加的顺序和 ep_moe_forward 一样）"""
    _check_forward(x, logits, experts, k, 1, capacity_factor)
    idx, gate = route_topk(logits, k)
    T, E = len(x), len(experts)
    keep = np.ones(idx.shape, dtype=bool)
    if capacity_factor is not None:
        keep = capacity_keep(idx, E, capacity(T, E, k, capacity_factor))
    o = np.zeros(idx.shape + (x.shape[1],))
    for t in range(T):
        for j in range(k):
            if keep[t, j]:
                o[t, j] = ffn(experts[idx[t, j]], x[t:t + 1])[0]
    return (gate[..., None] * o).sum(axis=1)


def send_counts(idx, keep, gpus, n_experts):
    """dispatch 的份数矩阵，直接按定义数：send[i][j] 是 GPU i 上的 token 发给 GPU j 上的 expert 的份数"""
    _check_layout(len(idx), n_experts, gpus)
    s = np.zeros((gpus, gpus), dtype=int)
    for t in range(len(idx)):
        for j in range(idx.shape[1]):
            if keep[t, j]:
                s[token_gpu(t, len(idx), gpus), expert_gpu(idx[t, j], n_experts, gpus)] += 1
    return s


def wire_copies(send):
    """一次 all-to-all 过网络的份数：不在对角线上的（对角线上的留在本卡）"""
    return int(np.sum(send) - np.trace(send))


def a2a_bytes_per_token(k, gpus, bytes_per_copy):
    """expert 均匀地分在 G 张卡上时，一次 all-to-all 平均每个 token 过网络的字节：k 份里平均 (G − 1)/G 份在别的卡上，精确的分数"""
    _check_pos_int('k', k)
    _check_pos_int('the number of GPUs', gpus)
    _check_pos_int('the bytes per copy', bytes_per_copy)
    return Fraction(k * bytes_per_copy * (gpus - 1), gpus)


def training_bytes_per_token(k, gpus, hidden, fp8=False, scale_bytes=0):
    """一层每步的四次 all-to-all（前向 dispatch、combine，反向两次）平均每个 token 过网络的字节。
    都按 BF16（每个元素 2 字节）；fp8 时前向的 dispatch 和反向第一次（送进 down-projection 的梯度）按每个元素 1 字节、
    另加 scale_bytes 字节的缩放因子，两次 combine 留在 BF16（本页对 2412.19437 v2 §3.3.3 的读法）"""
    _check_pos_int('the hidden size', hidden)
    if not isinstance(fp8, bool):
        raise ValueError(f'fp8 must be True or False, got {fp8!r}')
    if not (_int(scale_bytes) and scale_bytes >= 0):
        raise ValueError(f'the scale bytes must be a non-negative integer, got {_js(scale_bytes)}')
    bf16 = a2a_bytes_per_token(k, gpus, 2 * hidden)
    first = a2a_bytes_per_token(k, gpus, hidden + scale_bytes) if fp8 else bf16
    return 2 * first + 2 * bf16


# 图的设定：和 src/lib/ep-a2a.ts 一样
FIG_G, FIG_E, FIG_K, FIG_T = 4, 8, 2, 16
FIG_HIDDEN, FIG_NBYTES, FIG_CF, FIG_FEAT = 7168, 2, 1, 0
FIG_LOGITS = (
    (1.0, 0.2, 2.0, 0.5, -0.3, 0.1, 0.4, -0.5),
    (-0.2, -0.4, 1.6, -0.5, 1.1, -0.2, -0.5, 0.0),
    (-0.5, 1.1, -0.1, 2.0, -0.5, -0.3, 0.2, 0.5),
    (0.6, -0.5, 0.4, 1.1, -0.4, -0.5, 1.7, 0.4),
    (0.2, -0.2, 1.8, -0.5, -0.5, -0.4, 0.2, 1.1),
    (2.1, -0.2, 0.4, 1.0, -0.3, 0.1, 0.0, 0.5),
    (0.6, -0.5, 2.1, 0.3, -0.4, 1.1, -0.6, 0.2),
    (1.2, -0.2, 0.2, 0.1, 0.1, -0.1, 1.9, 0.5),
    (-0.5, 0.2, 1.6, 0.6, 0.4, -0.3, 1.1, 0.2),
    (-0.4, -0.5, 1.1, 1.7, -0.4, -0.3, -0.1, 0.4),
    (1.0, 0.5, 0.4, 0.4, 2.3, -0.1, -0.2, 0.5),
    (-0.4, -0.3, 1.1, 0.0, 0.1, -0.3, -0.6, 1.9),
    (0.5, 1.2, 2.2, 0.1, 0.2, -0.5, 0.5, 0.3),
    (-0.1, -0.1, -0.5, 0.2, -0.5, 1.8, 0.9, -0.4),
    (-0.6, -0.4, -0.5, 1.8, 1.0, 0.4, 0.1, -0.4),
    (-0.2, -0.5, 1.0, 0.6, 0.0, 0.0, -0.5, 1.8),
)


def figure_send_counts(idx):
    """eaSendCounts 的孪生：16 个 token、不丢"""
    if len(idx) != FIG_T:
        raise ValueError(f'one row per token ({FIG_T}), got {len(idx)}')
    s = np.zeros((FIG_G, FIG_G), dtype=int)
    for t, row in enumerate(idx):
        for e in row:
            s[token_gpu(t, FIG_T, FIG_G), expert_gpu(e, FIG_E, FIG_G)] += 1
    return s


def figure_kib(copies):
    """eaKiB 的孪生：每份 7168 个 BF16 = 14336 字节 = 14 KiB，数和单位之间是不断行的空格；只收非负整数"""
    if not (_int(copies) and copies >= 0):
        raise ValueError(f'copies must be a non-negative integer, got {_js(copies)}')
    return f'{_js(copies * FIG_HIDDEN * FIG_NBYTES / 1024)}\u00a0KiB'


def figure_f3(x):
    """eaF3 的孪生：[0, 1] 里的数按 toFixed(3) 打印（按精确的二进制值取三位小数，正好在中点时取大的）"""
    if not (_num(x) and 0 <= x <= 1):
        raise ValueError(f'a probability in [0, 1], got {_js(x)}')
    return f'{decimal.Decimal(float(x)).quantize(decimal.Decimal("0.001"), rounding=decimal.ROUND_HALF_UP):f}'


def figure_readouts():
    """eaReadouts 的孪生：图下面的读数，字符串和 TypeScript 的逐个一样"""
    idx, gate = route_topk(FIG_LOGITS, FIG_K)
    prob = np.take_along_axis(_softmax_rows(FIG_LOGITS), idx, axis=1)
    s = figure_send_counts(idx)
    recv = [int(s[:, j].sum() - s[j, j]) for j in range(FIG_G)]
    back = [int(s.T[i].sum() - s[i, i]) for i in range(FIG_G)]
    loads = [int(c) for c in np.bincount(idx.reshape(-1), minlength=FIG_E)]
    gpus = [int(c) for c in s.sum(axis=0)]
    copies = FIG_T * FIG_K
    cap = capacity(FIG_T, FIG_E, FIG_K, FIG_CF)
    busy = gpus.index(max(gpus))
    wire = wire_copies(s)
    slash = lambda v: ' / '.join(_js(c) for c in v)
    gpu = lambda g: f'GPU\u00a0{g}'
    return {
        'copies': _js(copies),
        'perExpert': _js(copies / FIG_E),
        'perGpu': _js(copies / FIG_G),
        'send': [slash(r) for r in s],
        'local': _js(int(np.trace(s))),
        'wire': _js(wire),
        'copyKiB': figure_kib(1),
        'wireKiB': figure_kib(wire),
        'recvGpu': gpu(recv.index(max(recv))),
        'recvN': _js(max(recv)),
        'recvKiB': figure_kib(max(recv)),
        'recvMean': _js(wire / FIG_G),
        'experts': slash(loads),
        'gpus': slash(gpus),
        'busyGpu': gpu(busy),
        'busyN': _js(gpus[busy]),
        'ratio': _js(gpus[busy] / (copies / FIG_G)),
        'cap': _js(cap),
        'over': _js(sum(max(0, c - cap) for c in loads)),
        'backGpu': gpu(back.index(max(back))),
        'backN': _js(max(back)),
        'p1': figure_f3(prob[FIG_FEAT][0]),
        'p2': figure_f3(prob[FIG_FEAT][1]),
        'w1': figure_f3(gate[FIG_FEAT][0]),
        'w2': figure_f3(gate[FIG_FEAT][1]),
        'a2a': '4',
        'wire4': _js(4 * wire),
        'wire4KiB': figure_kib(4 * wire),
        'perTok': figure_kib(4 * wire / FIG_T),
    }
```

$G$ 张卡用长度为 $G$ 的列表模拟，不起进程组、不开 socket。`all_to_all` 只是把块换个位置：GPU $i$ 的第 $j$ 块送到 GPU $j$，GPU $j$ 收到的块按发出的卡排好。前向和不切分的层逐位一样靠两点：相加的顺序一样（每个 token 按第几选择加），测试的数据取整数值（矩阵乘在任何分块下都精确）。反向的两次 all-to-all 用前向的份数矩阵（第一次是 `send`，第二次是它的转置，`all_to_all` 自己就是转置），门的梯度按选中的 $k$ 个打分上的 softmax 传回。`torch` 2.12.0 和 2.15.0 的 `all_to_all_single` 只用 `inspect` 读（参数和默认值、文档里实验性的说明、带自动求导的 `_AlltoAllSingle` 在反向时对调两组 split sizes），测试开始和结束时 `torch.distributed.is_initialized()` 都是 `False`。

- [ ] **Step 4: 跑 pytest，确认通过**

Run: `npm run test:py -- solutions/distributed/test_expert_parallel.py`，再用 `/private/tmp/p8d-t215/bin/python -m pytest solutions/distributed/test_expert_parallel.py` 跑一次（没有这个 venv 就跳过）
Expected：两次都是 `26 passed`（`torch` 2.12.0 和 2.15.0）。跑完 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/distributed/test_expert_parallel.py -o addopts= -q`，再用 `/private/tmp/p8d-t215/bin/python -m pytest solutions/distributed/test_expert_parallel.py -o addopts= -q` 跑一次，看到失败后恢复（先 `cp solutions/distributed/expert_parallel.py .superpowers/sdd/15b-logs/bak/expert_parallel.py.bak`，看完 `cp` 回来，再 `cmp`；每次跑之前清掉 `__pycache__`）。都改 `solutions/distributed/expert_parallel.py`，两个 Python 上失败的个数一样：

`solutions/distributed/expert_parallel.py`：

1. `idx = np.argsort(-p, axis=1, kind='stable')[:, :k]` 改成 `idx = np.argsort(p, axis=1, kind='stable')[:, ::-1][:, :k]`（打分一样大时取编号大的）：`10 failed`
2. `[:, :k]  # @hl:route` 改成 `[:, 1:k + 1]  # @hl:route`（跳过最大的那个）：`7 failed`
3. `    return idx, top / top.sum(axis=1, keepdims=True)` 改成 `    return idx, top`（门权重不在选中的 k 个上归一化）：`11 failed`
4. `    p = _softmax_rows(logits)\n    idx` 改成 `    p = _softmax_rows(logits) ** 2\n    p /= p.sum(axis=1, keepdims=True)\n    idx`（门权重不是 softmax 的概率）：`11 failed`
5. `    p = _softmax_rows(logits)\n    idx` 改成 `    p = _softmax_rows(logits)\n    if isinstance(logits, np.ndarray):\n        logits -= logits.max(axis=1, keepdims=True)\n    idx`（改了调用者的打分（softmax 对平移不变，输出不变））：`1 failed`
6. `keep[t, j] = seen[idx[t, j]] < cap` 改成 `keep[t, j] = seen[idx[t, j]] <= cap`（每个 expert 多留一个）：`1 failed`
7. `    for j in range(idx.shape[1]):\n        for t in range(idx.shape[0]):` 改成 `    for t in range(idx.shape[0]):\n        for j in range(idx.shape[1]):`（按 token 排队，不是先排完所有第一选择）：`1 failed`
8. `            seen[idx[t, j]] += 1` 改成 `            seen[idx[t, 0]] += 1`（记到第一选择的 expert 上）：`1 failed`
9. `        dst = idx[t, j] // (n_experts // gpus)` 改成 `        dst = idx[t, j] % gpus`（expert 轮流放在各卡上）：`13 failed`
10. `        o = np.argsort(dst, kind='stable')` 改成 `        o = np.argsort(-dst, kind='stable')`（目的卡倒着排）：`16 failed`
11. `        order.append((t[o], j[o]))` 改成 `        order.append((t, j))`（记下的顺序不是排好以后的）：`16 failed`
12. `        send.append(np.bincount(dst, minlength=gpus))` 改成 `        send.append(np.bincount(dst, minlength=gpus)[::-1])`（份数矩阵的一行倒过来）：`16 failed`
13. `        t, j = np.nonzero(keep[r * n:(r + 1) * n])` 改成 `        t, j = np.nonzero(np.ones_like(keep[r * n:(r + 1) * n]))`（丢掉的份也发）：`9 failed`
14. `        t = t + r * n` 改成 `        t = t + r`（token 的编号偏错）：`14 failed`
15. `    return [[chunks[i][j] for i in range(g)] for j in range(g)]` 改成 `    return [[chunks[j][i] for i in range(g)] for j in range(g)]`（all-to-all 不转置）：`16 failed`
16. `    chunks = [_split(x[t], idx[t, j], send[r]) for r, (t, j) in enumerate(order)]` 改成 `    chunks = [_split(x[t], idx[t, j], send.T[r]) for r, (t, j) in enumerate(order)]`（dispatch 按转置的份数切）：`14 failed`
17. `ffn(experts[g * epg:(g + 1) * epg][e - g * epg], xs[es == e])` 改成 `ffn(experts[g * epg:(g + 1) * epg][(e - g * epg + 1) % epg], xs[es == e])`（本卡的 expert 表里取错了）：`13 failed`
18. `ffn(experts[g * epg:(g + 1) * epg][e - g * epg], xs[es == e])` 改成 `ffn(experts[(g + 1) % gpus * epg:((g + 1) % gpus + 1) * epg][e - g * epg], xs[es == e])`（用了下一张卡的 expert 表）：`13 failed`
19. `        outs.append(np.split(ys, np.cumsum([len(b[0]) for b in blocks])[:-1]))` 改成 `        outs.append(np.split(ys, np.cumsum([len(b[0]) for b in blocks][::-1])[:-1]))`（结果按倒过来的块大小切）：`14 failed`
20. `    back = all_to_all(outs)  # @hl:combine` 改成 `    back = outs  # @hl:combine`（不做 combine）：`17 failed`
21. `        o[t, j] = np.concatenate(back[r])  # @hl:unpermute` 改成 `        o[t, j] = np.concatenate(back[r][::-1])  # @hl:unpermute`（收回的块倒着放回）：`13 failed`
22. `    y = (gate[..., None] * o).sum(axis=1)  # @hl:unpermute` 改成 `    y = o.sum(axis=1)  # @hl:unpermute`（不乘门权重）：`15 failed`
23. `    y = (gate[..., None] * o).sum(axis=1)  # @hl:unpermute` 改成 `    y = (gate[..., None] * gate[..., None] * o).sum(axis=1)  # @hl:unpermute`（门权重乘了两次）：`15 failed`
24. `    order, send = permute(idx, keep, gpus, E)` 改成 `    order, send = permute(idx, np.ones(idx.shape, dtype=bool), gpus, E)`（专家并行时不按容量丢）：`8 failed`
25. `    dgate = (dy[:, None, :] * cache['o']).sum(axis=2)` 改成 `    dgate = np.zeros(gate.shape)`（门没有梯度）：`8 failed`
26. `    chunks = [_split(gate[t, j, None] * dy[t], idx[t, j], send[r])` 改成 `    chunks = [_split(dy[t], idx[t, j], send[r])`（反向不乘门权重）：`8 failed`
27. `    chunks = [_split(gate[t, j, None] * dy[t], idx[t, j], send[r])` 改成 `    chunks = [_split(gate[t, j, None] * dy[t], idx[t, j], send.T[r])`（反向第一次按转置的份数切）：`6 failed`
28. `    recv = all_to_all(chunks)  # @hl:bwd` 改成 `    recv = chunks  # @hl:bwd`（反向少了第一次 all-to-all）：`9 failed`
29. `            dh = (dys[m] @ w['wo'].T) * (a > 0)` 改成 `            dh = dys[m] @ w['wo'].T`（反向没有 ReLU 的掩码）：`8 failed`
30. `            grads[e]['wo'] += np.maximum(a, 0).T @ dys[m]` 改成 `            grads[e]['wo'] += a.T @ dys[m]`（wo 的梯度用了 ReLU 之前的值）：`8 failed`
31. `            grads[e]['wi'] += xs[m].T @ dh` 改成 `            grads[e - g * epg]['wi'] += xs[m].T @ dh`（权重梯度记到本卡的编号上）：`6 failed`
32. `        outs.append(np.split(dxs, np.cumsum([len(b[0]) for b in blocks])[:-1]))` 改成 `        outs.append(np.split(dxs, np.cumsum([len(b[0]) for b in blocks][::-1])[:-1]))`（输入的梯度按倒过来的块大小切）：`7 failed`
33. `    back = all_to_all(outs)  # @hl:bwd` 改成 `    back = outs  # @hl:bwd`（反向少了第二次 all-to-all）：`9 failed`
34. `        np.add.at(dx, t, np.concatenate(back[r]))` 改成 `        dx[t] = np.concatenate(back[r])`（一个 token 的几份梯度没加起来）：`8 failed`
35. `    dsel = gate * (dgate - (gate * dgate).sum(axis=1, keepdims=True))` 改成 `    dsel = gate * dgate`（softmax 的梯度少了减去的那一项）：`8 failed`
36. `    np.put_along_axis(dlogits, idx, dsel, axis=1)` 改成 `    np.put_along_axis(dlogits, idx[:, ::-1], dsel, axis=1)`（打分的梯度放错了位置）：`8 failed`
37. `    dx = np.zeros(dy.shape)\n` 改成 `    dx = dy\n    dx *= 0\n`（改了调用者的 dy）：`9 failed`
38. `                o[t, j] = ffn(experts[idx[t, j]], x[t:t + 1])[0]` 改成 `                o[t, j] = ffn(experts[idx[t, 0]], x[t:t + 1])[0]`（不切分的层只算第一选择）：`7 failed`
39. `                s[token_gpu(t, len(idx), gpus), expert_gpu(idx[t, j], n_experts, gpus)] += 1` 改成 `                s[expert_gpu(idx[t, j], n_experts, gpus), token_gpu(t, len(idx), gpus)] += 1`（按定义数的份数矩阵转置了）：`1 failed`
40. `    return int(np.sum(send) - np.trace(send))` 改成 `    return int(np.sum(send))`（对角线也算过网络）：`3 failed`
41. `    return Fraction(k * bytes_per_copy * (gpus - 1), gpus)` 改成 `    return Fraction(k * bytes_per_copy, 1)`（每份都过网络）：`2 failed`
42. `    return 2 * first + 2 * bf16` 改成 `    return 4 * first`（四次都用 FP8）：`1 failed`
43. `    return 2 * first + 2 * bf16` 改成 `    return first + 3 * bf16`（只有前向的 dispatch 用 FP8）：`1 failed`
44. `    first = a2a_bytes_per_token(k, gpus, hidden + scale_bytes) if fp8 else bf16` 改成 `    first = a2a_bytes_per_token(k, gpus, hidden) if fp8 else bf16`（不算缩放因子）：`1 failed`
45. `    bf16 = a2a_bytes_per_token(k, gpus, 2 * hidden)` 改成 `    bf16 = a2a_bytes_per_token(k, gpus, hidden)`（BF16 按 1 字节算）：`2 failed`
46. `    if not (_int(x) and x > 0):` 改成 `    if not (_int(x) and x >= 0):`（收 0）：`1 failed`
47. `        if not (len(r) > 0 and all(_num(v) and math.isfinite(v) for v in r)):` 改成 `        if not (len(r) > 0 and all(_num(v) for v in r)):`（收 NaN、Infinity）：`1 failed`
48. `        if not (len(r) > 0 and all(_num(v) and math.isfinite(v) for v in r)):` 改成 `        if not (len(r) > 0 and all(isinstance(v, numbers.Real) and math.isfinite(v) for v in r)):`（收 True）：`1 failed`
49. `        raise ValueError('at least one token, got 0')` 改成 `        raise ValueError('at least one token')`（错误信息不一样）：`1 failed`
50. `    if not all(len(r) == e for r in logits):` 改成 `    if False:`（不查每行一样长）：`1 failed`
51. `    if not (_int(k) and 1 <= k <= e):` 改成 `    if not (_int(k) and 0 <= k <= e):`（收 k = 0）：`1 failed`
52. `    if not (_int(k) and 1 <= k <= e):` 改成 `    if not (_int(k) and 1 <= k <= e + 1):`（收 k = E + 1）：`1 failed`
53. `    if n_experts % gpus:` 改成 `    if False:`（不查 expert 能不能平分）：`1 failed`
54. `    if n_tokens % gpus:` 改成 `    if False:`（不查 token 能不能平分）：`1 failed`
55. `    if not (_int(e) and 0 <= e < n_experts):` 改成 `    if not (_int(e) and 0 <= e <= n_experts):`（收 e = E）：`1 failed`
56. `    if not (_int(t) and 0 <= t < n_tokens):` 改成 `    if not (_int(t) and 0 <= t <= n_tokens):`（收 t = T）：`1 failed`
57. `    if not all(_int(v) and v > 0 for v in (n_tokens, n_experts, k)):` 改成 `    if not all(_int(v) and v > 0 for v in (n_tokens, n_experts)):`（不查 k）：`1 failed`
58. `    if not (_num(cf) and math.isfinite(cf) and cf > 0):` 改成 `    if not (_num(cf) and math.isfinite(cf) and cf >= 0):`（收容量因子 0）：`1 failed`
59. `    return math.ceil(cf * k * n_tokens / n_experts)` 改成 `    return math.floor(cf * k * n_tokens / n_experts)`（容量往下取整）：`2 failed`
60. `    if not (isinstance(x, np.ndarray) and x.ndim == 2 and np.all(np.isfinite(x))):` 改成 `    if not (isinstance(x, np.ndarray) and x.ndim == 2):`（收 NaN）：`1 failed`
61. `    if len(x) != t:` 改成 `    if False:`（不查打分的行数）：`1 failed`
62. `    if len(experts) != e:` 改成 `    if False:`（不查 expert 的个数）：`1 failed`
63. `dy.shape == (o.shape[0], o.shape[2])` 改成 `dy.shape[0] == o.shape[0]`（不查 dy 的列数）：`1 failed`
64. `    if not isinstance(fp8, bool):` 改成 `    if False:`（不查 fp8）：`1 failed`
65. `    if not (_int(scale_bytes) and scale_bytes >= 0):` 改成 `    if not (_num(scale_bytes) and scale_bytes >= 0):`（缩放因子收 1.5）：`1 failed`
66. `    if len(idx) != FIG_T:` 改成 `    if False:`（图的份数矩阵不查行数）：`1 failed`
67. `    if not (_int(copies) and copies >= 0):` 改成 `    if not (_num(copies) and copies >= 0):`（figure_kib 收 1.5）：`1 failed`
68. `    if not (_num(x) and 0 <= x <= 1):` 改成 `    if not (_num(x) and 0 <= x):`（figure_f3 收 1.001）：`1 failed`
69. `rounding=decimal.ROUND_HALF_UP` 改成 `rounding=decimal.ROUND_HALF_EVEN`（中点取偶数）：`1 failed`
70. `    if k <= n <= 21:` 改成 `    if k <= n <= 20:`（_js 在 1e21 以前就用指数）：`1 failed`
71. `    elif -6 < n <= 0:` 改成 `    elif -7 < n <= 0:`（_js 的 1e-7 不用指数）：`1 failed`
72. `        return 'true' if x else 'false'` 改成 `        return 'True' if x else 'False'`（_js 按 Python 打印 bool）：`2 failed`
73. `    recv = [int(s[:, j].sum() - s[j, j]) for j in range(FIG_G)]` 改成 `    recv = [int(s[:, j].sum()) for j in range(FIG_G)]`（从别的卡收的份数算上了本卡）：`1 failed`
74. `        'over': _js(sum(max(0, c - cap) for c in loads)),` 改成 `        'over': _js(sum(c > cap for c in loads)),`（超出的按 expert 数）：`1 failed`
75. `        'recvMean': _js(wire / FIG_G),` 改成 `        'recvMean': _js(wire / FIG_E),`（平均按 expert 数分）：`1 failed`
76. `    (1.0, 0.2, 2.0, 0.5, -0.3, 0.1, 0.4, -0.5),` 改成 `    (1.0, 0.2, 2.0, 0.5, -0.3, 0.1, 0.4, -0.4),`（图的打分和 TypeScript 的不一样）：`1 failed`
77. `FIG_HIDDEN, FIG_NBYTES, FIG_CF, FIG_FEAT = 7168, 2, 1, 0` 改成 `FIG_HIDDEN, FIG_NBYTES, FIG_CF, FIG_FEAT = 7168, 2, 1.25, 0`（图的容量因子）：`1 failed`

前几条是 brief 点名的几种错：一样大的打分取了编号大的、门权重不归一化或不是 softmax、改了调用者的输入；容量排队的顺序和规则；expert 放错卡（轮流放）、目的卡的次序、记下的顺序不是排好以后的、丢掉的份也发；all-to-all 不转置、dispatch 按转置的份数切、取错了本卡的 expert、combine 不做或按倒过来的块大小切、unpermute 倒着放回、门权重不乘或乘两次、专家并行时不按容量丢；反向的几条是门没有梯度、不乘门权重、少了一次 all-to-all、ReLU 的掩码、权重梯度记错、一个 token 的几份梯度没加起来、softmax 的梯度和放的位置；后面是对照用的不切分的层和份数矩阵、字节数（对角线、四次里哪几次用 FP8、缩放因子、BF16 的字节数）、守卫的两侧和错误信息、`_js` 的写法、图的孪生的读数、打分和容量因子。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/expert-parallel.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'distributed/expert-parallel/';
const FIG = 'figure.viz-stepper';
const CODE = 'figure.ac';
const TITLE = '「专家并行与 all-to-all：dispatch / combine、DeepEP 与训练时的负载」那一页';
const WINDOW = ['2606.04101', '2608.28511', '2609.35481', '2610.00671', '2610.05744', '2610.09372'] as const;
const ANN = 'annotation[encoding="application/x-tex"]';
/** 读数里数和单位之间是不断行的空格，写成 ~ */
const nb = (s: string) => s.replaceAll('~', '\u00a0');
/** KaTeX 的公式：按源码找 */
const tex = (loc: Locator, s: string) => expect(loc.locator(ANN, { hasText: s }), s).not.toHaveCount(0);

// 图里的路由、份数矩阵、每个 expert 的份数，和 tests/unit/ep-a2a.test.tsx 一样按 EA_LOGITS 手算（e 在 GPU ⌊e/2⌋，t 在 GPU ⌊t/4⌋）
const ROUTE = [[2, 0], [2, 4], [3, 1], [6, 3], [2, 7], [0, 3], [2, 5], [6, 0], [2, 6], [3, 2], [4, 0], [7, 2], [2, 1], [5, 6], [3, 4], [7, 2]];
const SEND = [
  [2, 4, 1, 1],
  [2, 3, 1, 2],
  [1, 4, 1, 2],
  [1, 3, 2, 2],
];
const SEND_T = SEND[0].map((_, j) => SEND.map((r) => r[j]));
const LOADS = [4, 2, 9, 5, 3, 2, 4, 3];
const MATS = ['none', 'none', 'dispatch', 'dispatch', 'combine', 'combine', 'bwd'] as const;
const KEYS = ['route', 'permute', 'dispatch', 'expert', 'combine', 'unpermute', 'bwd'] as const;
type Key = (typeof KEYS)[number];
const TITLES = [
  '① 路由：每个 token 选 2 个 expert',
  '② permute：按目的卡排好',
  '③ dispatch：一次 all-to-all',
  '④ expert 计算：最忙的卡决定这一层多久',
  '⑤ combine：反方向再一次 all-to-all',
  '⑥ unpermute：放回原位，按门权重加起来',
  '⑦ 反向：再两次 all-to-all',
];
const ARIA = [
  nb('16~个 token 各选 2~个 expert，一共 32~份'),
  nb('发给四张卡的份数 GPU~0 2 / 4 / 1 / 1，GPU~1 2 / 3 / 1 / 2，GPU~2 1 / 4 / 1 / 2，GPU~3 1 / 3 / 2 / 2'),
  nb('8~份留在本卡，24~份过网络，共 336~KiB；GPU~1 从别的卡收 11~份'),
  nb('每张卡算 6 / 14 / 5 / 7~份，GPU~1 最忙，是平均的 1.75~倍；容量 4 时超出 6~份'),
  nb('份数矩阵是 dispatch 的转置，GPU~1 往别的卡发 11~份'),
  't0 的门权重 0.731、0.269',
  nb('每层每一步 4~次 all-to-all，过网络 96~份、1344~KiB'),
];
/** 每一行读数的字（textContent，保留不断行的空格） */
const ROW_TEXT: Record<Key, string> = {
  route: nb('16~个 token 各选 2~个 expert，一共 32~份；8~个 expert 平均各 4~份，4~张卡平均各 8~份'),
  permute: nb('每张卡发给 GPU~0 / 1 / 2 / 3 的份数：GPU~0 2 / 4 / 1 / 1，GPU~1 2 / 3 / 1 / 2，GPU~2 1 / 4 / 1 / 2，GPU~3 1 / 3 / 2 / 2'),
  dispatch: nb('dispatch：对角线上的 8~份留在本卡，24~份过网络，每份 14~KiB（7168~个 BF16），共 336~KiB；从别的卡收得最多的是 GPU~1，11~份（154~KiB），平均每张卡 6~份'),
  expert: nb('每个 expert 收到 4 / 2 / 9 / 5 / 3 / 2 / 4 / 3~份，每张卡 6 / 14 / 5 / 7~份；GPU~1 要算 14~份，是平均的 1.75~倍；容量因子取 1 时 C = 4，超出的有 6~份'),
  combine: nb('combine：份数矩阵是 dispatch 的转置，往别的卡发得最多的是 GPU~1，11~份；过网络的份数、字节数和 dispatch 一样'),
  unpermute: nb('t0 的门：softmax 以后 e2 0.437、e0 0.161，只留这两个、再除以它们的和，得 0.731、0.269；y0 就是 e2、e0 的输出按这两个权重相加（e2 那份从 GPU~1 回来，e0 那份没离开 GPU~0）'),
  bwd: nb('训练时每层每一步 4~次 all-to-all，过网络 96~份、1344~KiB，平均每个 token 84~KiB'),
};
/** 每一步有哪几行读数（从第几步起显示） */
const ROWS: readonly (readonly Key[])[] = [1, 2, 3, 4, 5, 6, 7].map((n) => KEYS.slice(0, n));
/** 每个 key 在解法里的行 */
const LINES: Record<Key, readonly string[]> = {
  route: ["idx = np.argsort(-p, axis=1, kind='stable')[:, :k]"],
  permute: ["o = np.argsort(dst, kind='stable')"],
  dispatch: ['recv = all_to_all(chunks)'],
  expert: ['keep[t, j] = seen[idx[t, j]] < cap', 'ys[es == e] = ffn(experts[g * epg:(g + 1) * epg][e - g * epg], xs[es == e])'],
  combine: ['back = all_to_all(outs)'],
  unpermute: ['o[t, j] = np.concatenate(back[r])', 'y = (gate[..., None] * o).sum(axis=1)'],
  bwd: ['recv = all_to_all(chunks)', 'back = all_to_all(outs)'],
};
/** 每个 key 在图里的那一组（dispatch、combine、bwd 是同一个矩阵，key 跟着步走） */
const GROUP: Record<Key, string> = {
  route: '.eax__route',
  permute: '.eax__perm',
  dispatch: '.eax__mat',
  expert: '.eax__exp',
  combine: '.eax__mat',
  unpermute: '.eax__out',
  bwd: '.eax__mat',
};
const VISIBLE = 'rect.eax__cell, rect.eax__seg, rect.eax__mcell, rect.eax__ocell, rect.eax__bar';

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

/** 按按钮：触屏上点按。Playwright 在触屏项目里的 click 会把鼠标移过去，鼠标可能正好停在带 data-hl 的格子上，触发悬停高亮 */
async function press(button: Locator, mobile: boolean) {
  if (mobile) await button.tap();
  else await button.click();
}

/** 走到第 n 步（从 0 起） */
async function stepTo(fig: Locator, n: number, mobile: boolean) {
  const now = Number((await fig.locator('.viz-stepper__count').textContent())!.split(' / ')[0]) - 1;
  const button = fig.getByRole('button', { name: n > now ? '下一步 →' : '← 上一步' });
  for (let i = 0; i < Math.abs(n - now); i++) await press(button, mobile);
  await expect(fig.locator('.viz-stepper__count')).toHaveText(`${n + 1} / 7`);
}

/** 指着一个看得见的格子的中心：那里最上面的是同一组里一样大的透明矩形 */
async function pointAt(page: Page, cell: Locator, mobile: boolean) {
  await cell.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  const b = (await cell.boundingBox())!;
  const xy = { x: b.x + b.width / 2, y: b.y + b.height / 2 };
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy)).toBe('eax__hit');
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.closest('[data-hl]')?.getAttribute('data-hl'), xy)).toBe(await cell.evaluate((el) => el.closest('[data-hl]')!.getAttribute('data-hl')));
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}

test('the stepper walks the seven steps with their titles, aria-labels, cells, matrices and readout rows', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.eax');
  const next = fig.getByRole('button', { name: '下一步 →' });
  const prev = fig.getByRole('button', { name: '← 上一步' });
  await expect(prev).toHaveAttribute('aria-disabled', 'true');
  for (let n = 0; n < 7; n++) {
    if (n > 0) await next.click();
    const tag = `step ${n + 1}`;
    await expect(fig.locator('.viz-stepper__count'), tag).toHaveText(`${n + 1} / 7`);
    await expect(fig.locator('.viz-stepper__title'), tag).toHaveText(TITLES[n]);
    await expect(box, tag).toHaveAttribute('data-step', String(n));
    await expect(box, tag).toHaveAttribute('data-mat', MATS[n]);
    await expect(box.locator('svg.viz-svg'), tag).toHaveAttribute('aria-label', `专家并行第 ${n + 1} 步：${TITLES[n]}；${ARIA[n]}`);
    // 每一步画了哪几组：token 的格子一直在，段从 ② 起，矩阵从 ③ 起，柱从 ④ 起，输出从 ⑥ 起；每个格子一个接指针的矩形
    const counts = { cell: 32, seg: n >= 1 ? 16 : 0, mcell: MATS[n] === 'none' ? 0 : 16, bar: n >= 3 ? 8 : 0, ocell: n >= 5 ? 16 : 0 };
    for (const [k, c] of Object.entries(counts)) await expect(box.locator(`rect.eax__${k}`), `${tag} ${k}`).toHaveCount(c);
    await expect(box.locator('rect.eax__hit'), tag).toHaveCount(Object.values(counts).reduce((a, b) => a + b, 0));
    expect(await box.locator('.eax__row').evaluateAll((els) => els.map((e) => [e.getAttribute('data-hl'), e.textContent])), tag).toEqual(ROWS[n].map((k) => [k, ROW_TEXT[k]]));
    // 矩阵：③④ 是 dispatch 的份数，⑤⑥ 是它的转置，⑦ 又是 dispatch 的；行发列收，右边是行的合计、下面是列的合计
    const mat = box.locator('.eax__mat');
    if (MATS[n] === 'none') await expect(mat, tag).toHaveCount(0);
    else {
      const m = MATS[n] === 'combine' ? SEND_T : SEND;
      await expect(mat, tag).toHaveAttribute('data-hl', MATS[n]);
      await expect(mat.locator('text.eax__ctext'), tag).toHaveText(m.flat().map(String));
      const rows = m.map((r) => r.reduce((a, b) => a + b, 0));
      const cols = m[0].map((_, j) => m.reduce((a, r) => a + r[j], 0));
      await expect(box.locator('text.eax__sum'), tag).toHaveText([...rows, ...cols].map(String));
      await expect(box.locator('rect.eax__mcell--local'), tag).toHaveCount(4);
    }
  }
  // 格子里的字：token 选的 expert、每段的份数、每个 expert 的份数和输出
  await expect(box.locator('.eax__route text.eax__ctext')).toHaveText(ROUTE.flat().map((e) => `e${e}`));
  await expect(box.locator('rect.eax__cell--local')).toHaveCount(8);
  await expect(box.locator('.eax__perm text.eax__ctext')).toHaveText(SEND.flat().map(String));
  await expect(box.locator('rect.eax__seg--local')).toHaveCount(4);
  await expect(box.locator('text.eax__count')).toHaveText(LOADS.map(String));
  await expect(box.locator('.eax__out text.eax__ctext')).toHaveText(Array.from({ length: 16 }, (_, t) => `y${t}`));
  expect(await box.locator('text.eax__glabel').evaluateAll((els) => els.map((e) => [e.getAttribute('class'), e.textContent]))).toEqual(
    [6, 14, 5, 7].map((c, g) => [g === 1 ? 'eax__glabel eax__glabel--max' : 'eax__glabel', nb(`GPU ${g} ${c}~份`)]),
  );
  await expect(box.locator('text.eax__title')).toHaveText(['按目的卡排好、要发出去的份（格里是份数）', '收回来、放回原位、按门权重加起来的输出', '反向第一次的份数（和 dispatch 同向）', '每个 expert 收到的份数（虚线是容量 4）']);
  await expect(next).toHaveAttribute('aria-disabled', 'true');
  for (let n = 5; n >= 0; n--) await prev.click();
  await expect(box).toHaveAttribute('data-step', '0');
  await expect(box.locator('.eax__row')).toHaveCount(1);
  expect(errors).toEqual([]);
});

test('every visible cell takes the pointer through a transparent rect of exactly its size in its own group, and nothing visible takes it', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  const fig = await open(page);
  for (const n of [3, 5, 6]) {
    await stepTo(fig, n, mobile);
    const svg = fig.locator('.eax svg');
    await svg.evaluate((el) => el.scrollIntoView({ block: 'center' }));
    // 每个看得见的格子的中心和四个角附近，最上面的都是同一组里位置、大小和它一样的透明矩形
    const bad = await svg.evaluate((root, sel) => {
      const out: string[] = [];
      for (const r of root.querySelectorAll<SVGRectElement>(sel)) {
        const b = r.getBoundingClientRect();
        const key = r.closest('[data-hl]')?.getAttribute('data-hl');
        for (const [fx, fy] of [[0.5, 0.5], [0.12, 0.12], [0.88, 0.12], [0.12, 0.88], [0.88, 0.88]]) {
          const el = document.elementFromPoint(b.left + b.width * fx, b.top + b.height * fy);
          const same = el?.getAttribute('class') === 'eax__hit' && el.closest('[data-hl]')?.getAttribute('data-hl') === key && ['x', 'y', 'width', 'height'].every((a) => el.getAttribute(a) === r.getAttribute(a));
          if (!same) out.push(`${r.getAttribute('class')} (${r.getAttribute('x')}, ${r.getAttribute('y')}) at ${fx}, ${fy}: ${el?.getAttribute('class')}`);
        }
      }
      return out;
    }, VISIBLE);
    expect(bad, `step ${n + 1}`).toEqual([]);
  }
  // ⑦ 上什么都画了：看得见的格子、段、柱、线和字都不接指针，接指针的矩形接
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  for (const sel of [
    'rect.eax__cell', 'rect.eax__seg', 'rect.eax__mcell', 'rect.eax__ocell', 'rect.eax__bar', 'rect.eax__sw', 'rect.eax__chip', 'line.eax__cap',
    'text.eax__gpu', 'text.eax__title', 'text.eax__label', 'text.eax__name', 'text.eax__glabel', 'text.eax__tok', 'text.eax__elabel', 'text.eax__ctext', 'text.eax__sum', 'text.eax__count',
  ])
    expect(await pe(fig.locator(sel).first()), sel).toBe('none');
  for (const g of ['.eax__route', '.eax__perm', '.eax__mat', '.eax__exp', '.eax__out']) await expect(fig.locator(`${g} rect.eax__hit`).first(), g).toHaveCSS('pointer-events', 'all');
});

test('pointing at every kind of cell lights its group, its readout row and its code lines, with a 2px --link-hl stroke and clear hit rects, in both themes', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const style = (loc: Locator, prop: 'fill' | 'fillOpacity' | 'stroke' | 'strokeWidth' | 'strokeDasharray' | 'opacity') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const CLEAR = 'rgba(0, 0, 0, 0)';
  for (const scheme of ['dark', 'light'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    const fig = await open(page);
    const [muted, accent, ok, latent, text2, text, hl] = await Promise.all(['--viz-muted', '--accent', '--ok', '--viz-latent', '--text-2', '--text', '--link-hl'].map((t) => tokenColor(page, t)));
    // 颜色是 expert 所在的卡（矩阵：dispatch 按列、combine 按行）；点亮的描边和四种填色都不一样
    const FILL = [muted, accent, ok, latent];
    for (const c of FILL) expect(hl, scheme).not.toBe(c);
    await stepTo(fig, 3, mobile);
    for (const [g, c] of FILL.entries()) {
      const sw = fig.locator(`rect.eax__sw.eax__c${g}`);
      expect([await style(sw, 'fill'), await style(sw, 'fillOpacity')], `${scheme} GPU ${g}`).toEqual([c, '0.35']);
    }
    const cell = (t: number, slot: number) => fig.locator('.eax__route rect.eax__cell').nth(2 * t + slot);
    // t1 选的 e2（GPU 1）不在本卡；t0 选的 e0 在本卡，虚线框
    expect([await style(cell(1, 0), 'fill'), await style(cell(1, 0), 'stroke'), await style(cell(1, 0), 'strokeDasharray')], scheme).toEqual([accent, text2, 'none']);
    expect([await style(cell(0, 1), 'fill'), await style(cell(0, 1), 'stroke')], scheme).toEqual([muted, text]);
    expect(await style(cell(0, 1), 'strokeDasharray'), scheme).not.toBe('none');
    const mcell = (i: number, j: number) => fig.locator('.eax__mat rect.eax__mcell').nth(4 * i + j);
    expect(await style(mcell(0, 2), 'fill'), `${scheme} dispatch colours by column`).toBe(ok);
    const bar = (e: number) => fig.locator('rect.eax__bar').nth(e);
    // 依次指着 ④ 的四种格子、⑥ 的 combine 矩阵和输出、⑦ 的反向矩阵和柱；触屏上再点同一组会取消，所以相邻两次的 key 都不一样
    const seq: [number, Key, () => Locator][] = [
      [3, 'route', () => cell(9, 0)],
      [3, 'permute', () => fig.locator('.eax__perm rect.eax__seg').nth(5)],
      [3, 'dispatch', () => mcell(2, 1)],
      [3, 'expert', () => bar(2)],
      [5, 'combine', () => mcell(1, 2)],
      [5, 'unpermute', () => fig.locator('.eax__out rect.eax__ocell').nth(0)],
      [6, 'bwd', () => mcell(3, 3)],
      [6, 'expert', () => bar(5)],
    ];
    for (const [n, key, target] of seq) {
      await stepTo(fig, n, mobile);
      const tag = `${scheme} ${n + 1} ${key}`;
      await pointAt(page, target(), mobile);
      await expect(page.locator('[data-hl-on]'), tag).toHaveCount(2 + LINES[key].length);
      await expect(fig.locator(GROUP[key]), tag).toHaveAttribute('data-hl-on', '');
      await expect(fig.locator('.eax__row[data-hl-on]'), tag).toHaveAttribute('data-hl', key);
      await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`), tag).toContainText([...LINES[key]]);
      await expect(target(), tag).toHaveCSS('stroke', hl);
      await expect(target(), tag).toHaveCSS('stroke-width', '2px');
      const hit = fig.locator(`${GROUP[key]} rect.eax__hit`).first();
      for (const [p, v] of [['stroke', 'none'], ['stroke-width', '0px'], ['fill', CLEAR]] as const) await expect(hit, `${tag} ${p}`).toHaveCSS(p, v);
      await expect(fig.locator(GROUP[key]), tag).toHaveCSS('opacity', '1');
      const other = key === 'route' ? '.eax__perm' : '.eax__route';
      await expect(fig.locator(other), tag).toHaveCSS('opacity', '0.25');
      expect(await style(fig.locator(`${other} rect`).first(), 'stroke'), tag).not.toBe(hl);
    }
    // 输出的格子填 --surface-2，点亮时也描 2px 的 --link-hl（上面查过），没点亮的组照常
    if (mobile) {
      // 再点一次同一组：取消
      await pointAt(page, bar(5), mobile);
      await expect(page.locator('[data-hl-on]'), scheme).toHaveCount(0);
      await expect(page.locator('html'), scheme).not.toHaveAttribute('data-hl-active', '');
    }
  }
});

test('each readout row and each code line lights its group, and the matrix key follows the step', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  const fig = await open(page);
  // ⑦：七行读数都在；图里没有 dispatch、combine 的矩阵（这一步的矩阵是反向的第一次），那两行只点亮自己和代码
  await stepTo(fig, 6, mobile);
  for (const key of KEYS) {
    const row = fig.locator(`.eax__row[data-hl="${key}"]`);
    await row.scrollIntoViewIfNeeded();
    await point(row, mobile);
    const inFigure = !(key === 'dispatch' || key === 'combine');
    await expect(page.locator('[data-hl-on]'), key).toHaveCount((inFigure ? 2 : 1) + LINES[key].length);
    await expect(row, key).toHaveAttribute('data-hl-on', '');
    await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`), key).toContainText([...LINES[key]]);
    if (inFigure) await expect(fig.locator(GROUP[key]), key).toHaveAttribute('data-hl-on', '');
    else await expect(fig.locator('.eax [data-hl-on]'), key).toHaveCount(1);
  }
  // 代码的一行点亮图里的那一组：③ 的矩阵是 dispatch 的，⑤ 的是 combine 的，⑦ 的是反向的
  const code = page.locator(CODE);
  for (const [n, key, nth] of [[2, 'dispatch', 0], [4, 'combine', 0], [6, 'bwd', 1], [6, 'unpermute', 1], [6, 'expert', 0]] as const) {
    await stepTo(fig, n, mobile);
    const line = code.locator(`.ac__ln[data-hl="${key}"]`).nth(nth);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(fig.locator(GROUP[key]), `${n + 1} ${key}`).toHaveAttribute('data-hl', key);
    await expect(fig.locator(GROUP[key]), `${n + 1} ${key}`).toHaveAttribute('data-hl-on', '');
    await expect(fig.locator(`.eax__row[data-hl="${key}"]`), `${n + 1} ${key}`).toHaveAttribute('data-hl-on', '');
    await expect(page.locator('[data-hl-on]'), `${n + 1} ${key}`).toHaveCount(2 + LINES[key].length);
  }
});

/** 出了画板的字、压在一起的字、出了自己格子的字 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.eax svg').evaluate((svg: SVGSVGElement) => {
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
    // 格子里的字左右各留 1.5 个单位
    for (const t of svg.querySelectorAll<SVGTextElement>('text.eax__ctext')) {
      const r = t.previousElementSibling as SVGRectElement;
      const b = t.getBBox();
      const c = r.getBBox();
      if (b.x < c.x + 1.5 || b.x + b.width > c.x + c.width - 1.5) out.push(`格子：${t.textContent}`);
    }
    return out;
  });
}

test('the figure fits, every label fits its cell, and no label leaves the board or covers another at any step', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const fig = await open(page);
  await expectFiguresFit(page);
  for (let n = 0; n < 7; n++) {
    await stepTo(fig, n, mobile);
    expect(await stray(fig), `step ${n + 1}`).toEqual([]);
  }
  await expectFiguresFit(page);
  await expect(fig.locator('text.eax__gpu')).toHaveText(['GPU 0 · e0 e1', 'GPU 1 · e2 e3', 'GPU 2 · e4 e5', 'GPU 3 · e6 e7']);
  await expect(fig.locator('text.eax__name')).toHaveText('颜色是 expert 所在的卡；虚线框是 expert 就在本卡上，这一份不过网络');
  await expect(fig.locator('.eax__note')).toContainText('按 DeepSeek-V3 的隐藏维度 7168、BF16 算是 14336 字节，就是 14 KiB（1 KiB 是 1024 字节）；第 ⑦ 步的 4 次都按 BF16 算。');
  // 说明里的论文都带版本
  const caps: string[] = [];
  for (let n = 0; n < 7; n++) {
    await stepTo(fig, n, mobile);
    caps.push((await fig.locator('.viz-stepper__text').textContent()) ?? '');
  }
  expect(caps.join('').match(/\d{4}\.\d{5} v\d/g)).toEqual(['2504.14960 v3', '2412.19437 v2', '2006.16668 v1', '2412.19437 v2']);
  expect(caps[2]).toContain('每份按 DeepSeek-V3 的隐藏维度 7168、BF16 算是 14 KiB');
  expect(caps[3]).toContain('C = ⌈1 × 2 × 16 / 8⌉ = 4');
});

test('the code is the 手撕 of the page and the page has five questions of five types', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/distributed/expert_parallel.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def route_topk(logits, k):');
  for (const t of [
    'def capacity_keep(idx, n_experts, cap):',
    'def permute(idx, keep, gpus, n_experts):',
    'def all_to_all(chunks):',
    'return [[chunks[i][j] for i in range(g)] for j in range(g)]',
    'def ep_moe_forward(x, logits, experts, k, gpus, capacity_factor=None):',
    'def ep_moe_backward(dy, cache):',
    'np.add.at(dx, t, np.concatenate(back[r]))',
    'np.put_along_axis(dlogits, idx, dsel, axis=1)',
  ])
    await expect(code, t).toContainText(t);
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(13); // 12 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  expect(await code.locator('.ac__ln[data-hl]').evaluateAll((els) => els.map((el) => el.getAttribute('data-hl')))).toEqual(['route', 'expert', 'permute', 'dispatch', 'expert', 'combine', 'unpermute', 'unpermute', 'bwd', 'bwd']);
  for (const t of ['def _js', 'def _num', 'def _int', 'def _check_pos_int', 'def _softmax_rows', 'def _check_route', 'def _check_layout', 'def _check_forward', 'def _check_dy', 'def capacity(', 'def ffn', 'def _split', 'def expert_gpu', 'def token_gpu', 'def moe_forward_dense', 'def send_counts', 'def wire_copies', 'def a2a_bytes_per_token', 'def training_bytes_per_token', 'def figure_', 'FIG_LOGITS'])
    await expect(code, t).not.toContainText(t);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  expect(await page.locator('#interview .qi').evaluateAll((els) => els.map((el) => [el.getAttribute('data-qid'), el.getAttribute('data-type')]))).toEqual([
    ['ep-calc', '计算'],
    ['ep-steps', '概念'],
    ['ep-compare', '对比'],
    ['ep-a2a-heavy', '开放'],
    ['ep-handwrite', '手撕'],
  ]);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-qid="ep-compare"] .qi__fig')).toHaveCount(1);
  // 手撕题的代码：路由、块转置和不丢 token 的前向
  const hw = page.locator('#interview .qi[data-qid="ep-handwrite"] .answer__body pre');
  await expect(hw).toHaveCount(1);
  for (const t of ['def route_topk(logits, k):', 'def all_to_all(chunks):', 'def ep_moe_forward(x, logits, experts, k, gpus):', 'w = experts[g * epg:(g + 1) * epg][e - g * epg]', 'return (gate[..., None] * o).sum(axis=1)'])
    await expect(hw, t).toContainText(t);
});

test('every number in the five answers is there, each on its own item', async ({ page }) => {
  await page.goto(URL);
  const q = (id: string) => page.locator(`#interview .qi[data-qid="ep-${id}"]`);
  const item = (id: string, label: string) => q(id).locator('.answer__body li').filter({ hasText: label });
  const has = async (id: string, label: string, texts: readonly string[], maths: readonly string[] = []) => {
    const li = item(id, label);
    await expect(li, `${id} ${label}`).toHaveCount(1);
    for (const s of texts) await expect(li, `${id} ${label}: ${s}`).toContainText(s);
    for (const s of maths) await tex(li, s);
  };
  for (const s of ['h = 7168', 'k = 8']) await tex(q('calc').locator('.qi__q'), s);
  await has('calc', '一次 all-to-all。', ['就是 14 KiB（1 KiB 是 1024 字节）', '字节，110.25 KiB（本页算的）'], ['7168\\times2 = 14336', '8\\times14336\\times63/64 = 112896']);
  await has('calc', '一层一步四次。', ['字节，正好 441 KiB', '64 张卡时是 225792 字节，训练再乘 2', '「MoE 推理：大规模专家并行、负载均衡与 attention–FFN 分离」那一页的'], ['4\\times112896 = 451584', '2\\cdot k\\cdot 2d\\cdot(G-1)/G']);
  await has('calc', 'FP8 的一份。', ['2412.19437 v2 §3.3.3', '前向和反向的 combine 都留在 BF16', '2603.13606 v3 §IV-B', 'FP8 的 7168 字节加 56 个缩放因子 224 字节，共 7392 字节', '是 BF16 的 0.516 倍，不是正好一半'], ['8\\times7392\\times63/64 = 58212']);
  await has('calc', '一层一步。', ['2603.13606 v3 §III-F1', '约 334 KiB，是全用 BF16 的 75.8%；不算缩放因子是 75%'], ['2\\times58212 + 2\\times112896 = 342216']);
  await has('calc', '跨节点的份数。', ['最多送到 4 个节点', '（本页按 §3.2.2 算的）', '平均每个节点选 3.2 个 expert', 'expert 选到 13 个'], ['4\\times7392 = 29568', '4\\times3.2']);
  await has('calc', '追问：', ['2026 年的 2608.28511（2 位作者，只看了摘要）', 'CE-MoE', '2B 到 31.5B', '31.5B 时它少用 33.3% 的 GPU 小时']);
  await has('steps', '放法。', ['GShard（2006.16668 v1）图 3', '2504.14960 v3 §3.2', '只要求两边的流水线并行一样'], ['E/G']);
  await has('steps', '路由和 permute。', ['（2504.14960 v3 §3.1.2）']);
  await has('steps', 'dispatch。', ['2504.14960 v3 §3.3 用的是 All-to-All-V', 'torch 2.12.0 和 2.15.0 的 torch.distributed.all_to_all_single 用 output_split_sizes、input_split_sizes', 'torch.distributed.all_to_all 收两个张量的列表（每张卡一个），没有这两个参数，两个的文档都说是实验性的']);
  await has('steps', 'expert 计算。', ['torch.nn.functional.grouped_mm']);
  await has('steps', 'combine 和 unpermute。', ['份数矩阵是 dispatch 的转置', '2603.13606 v3 §III-B']);
  await has('steps', '反向。', ['（本页的测试按内积核对）', '一层一步共四次', 'torch.distributed.nn.functional.all_to_all_single 在前向时把两组 split sizes 对调着存下来', '2603.13606 v3 §III-F1']);
  await has('steps', '权重的梯度。', ['Expert-DP（EDP）']);
  await has('steps', '追问：', ['2026 年的 2610.00671（7 位作者，只看了摘要）', 'MegaFlux', '8 张 B200 上每个方向 147 种配置里', '前向的几何平均是固定放法的同一套 megakernel 的 1.45 倍，反向 1.28 倍，最高 2.14 倍和 2.64 倍', 'DeepSeek-V4-Pro', '1.13 到 1.26 倍']);
  // 对比题：「在图上看」的每个数都对着图
  const cmp = q('compare');
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  await expect(item('compare', '在图上看。')).toHaveText(
    '在图上看。 一共 32 份，8 个 expert 平均各 4 份，4 张卡平均各 8 份。第 ② 步每张卡发给 GPU 0 / 1 / 2 / 3 的份数是 GPU 0 2 / 4 / 1 / 1，GPU 1 2 / 3 / 1 / 2，GPU 2 1 / 4 / 1 / 2，GPU 3 1 / 3 / 2 / 2。第 ③ 步 dispatch 对角线上的 8 份留在本卡，24 份过网络，每份 14 KiB，共 336 KiB；从别的卡收得最多的是 GPU 1，11 份（154 KiB），平均每张卡 6 份。第 ④ 步每个 expert 收到 4 / 2 / 9 / 5 / 3 / 2 / 4 / 3 份，每张卡 6 / 14 / 5 / 7 份，GPU 1 要算 14 份，是平均的 1.75 倍；容量因子取 1 时容量是 4，超出的有 6 份。第 ⑤ 步 combine 的矩阵是转置，往别的卡发得最多的是 GPU 1，11 份。第 ⑥ 步 t0 的两个 expert 是 e2 和 e0，softmax 的概率是 0.437 和 0.161，归一化以后的门权重是 0.731 和 0.269。第 ⑦ 步一层一步 4 次 all-to-all，96 份过网络，1344 KiB，平均每个 token 84 KiB。',
  );
  await has('compare', 'dispatch 和 combine。', ['（GPU 1）在 combine 时发得最多', '（本页算的）', 'GPU 1 从别的卡收 11 份，平均是 6 份'], ['32\\times3/4']);
  await has('compare', '最忙的卡。', ['GPU 1 要算 14 份（e2 的 9 份加 e3 的 5 份）', `（见「MoE 负载均衡：辅助损失、z-loss 与 aux-loss-free」那一页）`, '2412.19437 v2 §2.1.2']);
  await has('compare', '容量因子取 1。', ['和「MoE 基础：稀疏 FFN、top-k 路由与容量」那一页一样', 'e2 留下 t0、t1、t4、t6，丢掉 t8、t12 的第一选择和 t9、t11、t15 的第二选择', 'e3 留下 t2、t9、t14 的第一选择和 t3 的第二选择，丢掉 t5 的第二选择（本页的测试逐个核对）', 'GPU 1 只算 8 份，要发的份少了 6 份，过网络的从 24 份降到 19 份（t5 的那一份本来就留在本卡）', 't8、t12 只剩第二选择'], ['C = \\lceil 1\\times2\\times16/8\\rceil = 4']);
  await has('compare', '怎样缓解。', [
    '见「MoE 负载均衡：辅助损失、z-loss 与 aux-loss-free」那一页',
    '见「MoE 推理：大规模专家并行、负载均衡与 attention–FFN 分离」那一页',
  ]);
  await has('compare', '追问：', [
    '2026 年的 2606.04101（13 位作者，只看了摘要，v1 和 v2 已撤回，这里是 v3）',
    'UltraEP',
    '在最多 256 张卡、106B 到 671B 的 MoE 模型上',
    '理想吞吐的 94.3%，是不做平衡的 1.49 倍',
    '从 1.30 到 4.01 降到 1.01 到 1.04',
    '同年的 2609.35481（6 位作者，只看了摘要）',
    '在 32 张 H800 上接进 Megatron-LM，三个 MoE 模型的端到端训练吞吐提高 6.2% 到 11.4%',
  ]);
  await has('a2a-heavy', '先分清是带宽还是等人。', ['（本页的对比题）', '按本页计算题的算法']);
  await has('a2a-heavy', '少发。', ['每份 7392 字节，BF16 是 14336 字节（2412.19437 v2 §3.3.3，2603.13606 v3 §IV-B）', '（2412.19437 v2 §3.2.2）', '（本页的图把它算成两份，是上界）', '2504.14960 v3 §3.2']);
  await has('a2a-heavy', '藏起来。', ['2412.19437 v2 §3.2.1 的 DualPipe', '用 H800 的 132 个里的 20 个（§3.5.1）', '（§3.2.2）']);
  await has('a2a-heavy', '换通信库。', ['（2603.13606 v3 的第 8 篇参考文献）', 'NVSHMEM 和 IBGDA', '（256 个 expert、隐藏维度 7168、128 个 token、top-8、BF16）', '在 2 到 8 个节点上和 DeepEP 一样快或更快、单节点慢约 4%', '在 1 到 4 个节点上慢 5% 到 12%、8 个节点时持平', '在 vLLM 0.10 上跑 Qwen3-30B-A3B，吞吐比 DeepEP 低 7% 到 10%', '没有测，接口还是实验性的']);
  await has('a2a-heavy', '减不均衡。', ['（概念题和对比题的追问）']);
  await has('a2a-heavy', '改模型。', ['（计算题的追问）']);
  await has('a2a-heavy', '追问：', [
    '2026 年的 2610.09372（3 位作者，只看了摘要）',
    '每个节点 8 张 MI300X',
    '32 路专家并行、top-2 时这些集合通信能占训练一步的 45%，top-6 时 60%',
    '最多去掉 58% 要发的行',
    '从 12.5% 升到 59%',
    '8 到 64 路专家并行',
    '把 all-to-all 的时间降到原来的 1/2.63 到 1/1.16，一步的时间最多降到原来的 1/1.41',
    '同年的 2610.05744（11 位作者，只看了摘要）',
    'CIPHER-MoE',
    'top-1 expert 的负载最多降了 64.9 个百分点，训练速度是原来的 1.10 到 1.94 倍',
  ]);
  await has('handwrite', '要点。', ['照着 order 放回（token, 第几选择）那一格', '门权重最后乘一次'], ['\\lfloor e/(E/G)\\rfloor']);
  await has('handwrite', '易错。', ['combine 时没有转置', '没用 permute 的逆'], ['k']);
  await has('handwrite', '反向。', ['两次，方向和前向反过来', '没选中的打分梯度是 0']);
  await has('handwrite', '怎样验证。', ['在 1、2、4、8 张卡上的输出比', '两边逐位一样', 'torch 的自动求导（float64）', '一层的前向加反向正好四次', '依次是 dispatch 的、它的转置、dispatch 的、它的转置'], ['10^{-13}']);
});

test('the prose, the callout, the notation, the overview and the 测试 paragraph carry their numbers, and the 2026 papers are only in the follow-ups', async ({ page }) => {
  await page.goto(URL);
  const article = page.locator('.prose');
  for (const t of [
    '和容量见「MoE 基础：稀疏 FFN、top-k 路由与容量」那一页。',
    '负载均衡的辅助损失和偏置见「MoE 负载均衡：辅助损失、z-loss 与 aux-loss-free」那一页。',
    '推理时的大规模专家并行和热门 expert 的副本见「MoE 推理：大规模专家并行、负载均衡与 attention–FFN 分离」那一页。',
    'all-to-all 这个原语见「集合通信与数据并行：通信原语、all-reduce 的算法与 DDP 的分桶」那一页。',
    '第 ③ 步的矩阵行是发、列是收，对角线上的 8 份留在本卡，24 份过网络；第 ④ 步 GPU 1 要算 14 份，是平均的 1.75 倍，别的卡等它；第 ⑤ 步的矩阵是第 ③ 步的转置；第 ⑦ 步的矩阵和第 ③ 步一样',
    'DeepSeek-V3 的设定下按 BF16 是一次 112896 字节、一层一步 451584 字节（计算题）',
    '（2412.19437 v2 §3.2.2）',
    'GShard 把 token 分成组、每组各自排队（2006.16668 v1 §2.2），2504.14960 v3 §3.3 说按整条序列丢和按子序列丢两种都可以，它默认按子序列丢',
    '2412.19437 v2 §2.1.2 说 DeepSeek-V3 训练和推理都不丢 token',
    '（GShard 式 (2) 的两层 ReLU FFN）',
  ])
    await expect(article, t).toContainText(t);
  await expect(article.locator('mark')).toHaveCount(1);
  const callout = article.locator('.callout');
  await expect(callout).toHaveCount(1);
  for (const t of ['图是示意：16 个 token 的 router 打分是假设的（偏向 e2）', 't9 选了同一张卡上的 e3 和 e2，算两份，是上界', '每份按 DeepSeek-V3 的隐藏维度 7168、BF16 算 14 KiB，第 ⑦ 步的四次都按 BF16 算', '容量线只是对照，图里的几步都不丢 token'])
    await expect(callout, t).toContainText(t);
  for (const s of ['k\\cdot\\frac{G-1}{G}\\cdot h\\ \\text{个元素}', 'sbk']) await tex(article, s);
  // 推导以「记号」开头：每个符号按出现的顺序，别的页的同名符号也说了
  const first = await page.locator('.prose h2', { hasText: '推导' }).evaluate((h) => h.nextElementSibling?.textContent ?? '');
  expect(first.startsWith('记号。')).toBe(true);
  const note = page.locator('.prose p', { hasText: '记号。' });
  await expect(note).toHaveCount(1);
  await expect(note.locator(ANN)).toHaveText(['G', 'E', 'k', 'e', '\\lfloor e/(E/G)\\rfloor', 'h', 's', 'b', 'sb', 'C', '\\text{cf}', 'd', 'T', 'T', 'd', 'd', 'B', 'f', 'N', 'N', 'K', 'k', 'k', 'k', 'E_i', 'i', 'N', 'k', 'G', 'G', 'C', 'h', 'd']);
  for (const t of ['1 KiB 是 1024 字节', '（2412.19437 v2 也写', '「激活显存与重计算：每层激活的账、选择性重算与 offload」那一页的', '是分成的段数', 'reshard_after_forward 重新切到的小组的卡数', '是 recursive doubling 的步号', '「上下文并行：Ring Attention、Ulysses 与因果负载均衡」那一页的', '「MHA / MQA / GQA / MLA」那一页的', 'GShard（2006.16668 v1）的', '「FFN 与 GLU 变体（SwiGLU）」那一页的'])
    await expect(note, t).toContainText(t);
  // 测试那一段说的都是 test_expert_parallel.py 核对过的
  const tests = article.locator('p', { hasText: '测试（solutions/distributed/test_expert_parallel.py' });
  await expect(tests).toHaveCount(1);
  for (const t of ['在 torch 2.12.0 和 2.15.0 上跑过', '不丢和容量因子 0.5、1、1.25 时都和不切分的层逐位一样（整数值的数据）', '容量的 4、160、5，图里丢掉的 6 份逐个对上', '图的容量因子取 1 时 GPU 1 只算 8 份、过网络 19 份', '（实测最大', '计算题的 112896、451584、58212、342216 字节，0.516、75.8%、75%、334 KiB', 'solutions/inference/moe_inference.py 的 a2a_bytes_per_token（按文件路径读）的前向两次对得上，经 InfiniBand 最多 29568 字节', '本页「手撕」题里的代码在 1、2、4、8 张卡上和不切分的层逐位一样', '的 32 个读数逐个对上'])
    await expect(tests, t).toContainText(t);
  for (const s of ['10^{-13}', '7.1\\times10^{-15}', '\\lfloor e/(E/G)\\rfloor']) await tex(tests, s);
  // 速览：三个数，五条要点
  await expect(page.locator('#overview .stat__v')).toHaveText(['4 次', '441 KiB', '1:1']);
  for (const t of ['（2412.19437 v2 图 4）', '全按 BF16（本页算的）', '2412.19437 v2 §3.2.1 说跨节点的专家并行让计算和通信约是 1:1', 'DISPATCH(F)、DISPATCH(B)、COMBINE(F)、COMBINE(B)', '按 BF16 是一次 112896 字节，一层一步四次 451584 字节，正好 441 KiB', '时是 342216 字节，是全用 BF16 的 75.8%（本页对 2412.19437 v2 §3.3.3 的读法）', '2048 张 H800，16 路流水线并行、跨 8 个节点的 64 路专家并行、ZeRO-1 数据并行，不用张量并行', '（NVLink 160 GB/s，约是 InfiniBand 50 GB/s 的 3.2 倍）', '20 个流式多处理器', 'dispatch 在 2 到 8 个节点上不慢于 DeepEP、单节点慢约 4%，combine 在 1 到 4 个节点上慢 5% 到 12%'])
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
  expect(ids).toEqual(['2006.16668', '2412.19437', '2504.14960', '2603.13606', '2606.04101', '2608.28511', '2609.35481', '2610.00671', '2610.05744', '2610.09372']);
  for (const id of ids) await expect(page.locator('#overview, .prose, #interview').filter({ hasText: id }), id).not.toHaveCount(0);
});

test('the glossary EP points here, the MoE pages and collectives-ddp point here, five pages list it as related both ways, and it is the seventh page of the module', async ({ page }) => {
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['moe-inference', 'moe-load-balancing', 'pipeline-parallel', 'context-parallel', 'collectives-ddp']);
  // EP 的详解就是本页
  await expect(page.locator('#gl-ep')).toHaveCount(1);
  await expect(page.locator('#gl-ep .gl-pop__link')).toHaveCount(0);
  await expect(page.locator('#gl-ep .gl-pop__desc')).toHaveText('把一层 MoE 的 expert 分到多张卡上，每张卡只放其中几个；前向时每个 MoE 层前后各做一次 all-to-all，把 token 送到它选的 expert 所在的卡，再把结果收回来，训练的反向再做两次。');
  const CASES = [
    ['architectures/moe-basics/', 'moe-basics-tradeoffs', `训练时反向还要两次，这几次 all-to-all 怎样做、字节数怎样算，见${TITLE}。`, 0],
    ['architectures/moe-load-balancing/', 'moe-lb-why', `最忙的卡也是 dispatch 时收的份数最多的卡，见${TITLE}。`, 1],
    ['inference/moe-inference/', 'moe-inf-wide-ep', `和推理时的 32 路、320 路不是一回事，训练时的专家并行见${TITLE}。`, 1],
    ['distributed/collectives-ddp/', 'coll-primitives', `混合专家模型把 token 分给不同卡上的专家时用 all-to-all，见${TITLE}。`, 1],
    ['distributed/pipeline-parallel/', null, '', 1],
    ['distributed/context-parallel/', null, '', 1],
  ] as const satisfies readonly (readonly [string, string | null, string, number])[];
  for (const [p, qid, text, rel] of CASES) {
    await page.goto(p);
    if (qid) await expect(page.locator(`#interview .qi[data-qid="${qid}"]`).filter({ hasText: text }), p).toHaveCount(1);
    await expect(page.locator('#related a[href$="distributed/expert-parallel/"]'), p).toHaveCount(rel);
  }
  // context-parallel 的「记号」也说了本页的 k
  await page.goto('distributed/context-parallel/');
  await expect(page.locator('.prose p', { hasText: `${TITLE}的` })).toContainText('是每个 token 选的 expert 数');
  await page.goto('distributed/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 7)).toEqual(['collectives-ddp', 'zero-fsdp', 'tensor-parallel', 'activation-recompute', 'pipeline-parallel', 'context-parallel', 'expert-parallel']);
  await expect(page.locator('article[data-topic="expert-parallel"]')).toContainText('5 道面试题 · 含手撕');
  // 首页的「分布式训练 / Infra」卡片：7 个知识点、6 + 6 + 6 + 5 + 6 + 5 + 5 = 39 道题
  await page.goto('');
  await expect(page.locator('a[data-module="distributed"]')).toContainText('7 个知识点 · 39 题');
});
```

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/expert-parallel.spec.ts`
Expected：`142 page(s) built`；`18 failed`（页面还不存在；等图水合的测试要等到超时）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/distributed/expert-parallel.mdx`（`updated` 换成实施当天）：

````markdown
---
title: 专家并行与 all-to-all：dispatch / combine、DeepEP 与训练时的负载
module: distributed
order: 7
summary: 专家并行把一层 MoE 的 expert 分到多张卡上，每张卡只放其中几个，MoE 层以外的层照常每张卡一份。前向先把每个 token 要发的份按目的卡排好，用一次 all-to-all（dispatch）送到它选的 expert 所在的卡，算完再用一次 all-to-all（combine）原路送回、按门权重加起来；all-to-all 的梯度是方向反过来的 all-to-all，所以训练的反向还有两次，一层一步四次。每个 token 每次发出 k 份隐状态，expert 均匀分布时平均 (G − 1)/G 份过网络，按 DeepSeek-V3 的设定一层一步约 441 KiB；DeepSeek-V3 把 dispatch 改成 FP8、让每个 token 最多去 4 个节点，并把通信藏到计算后面。路由不均匀时，最忙的那张卡收得最多、算得也最多，不丢 token 时这一层要等它。DeepSeek 开源的 DeepEP 和 NCCL EP 是专门做 dispatch 和 combine 的通信库。
keyPoints:
  - '放法和前向的五步：$G$ 张卡各放 $E/G$ 个 expert，本页按编号连续地放，expert $e$ 在 GPU $\lfloor e/(E/G)\rfloor$ 上，MoE 层以外的层每张卡一份（GShard，2006.16668 v1 图 3）。前向是 permute（按目的卡排好）、dispatch 的 all-to-all、各卡只算自己的 expert、combine 的 all-to-all（原路送回）和 unpermute（放回原位、按门权重加起来），2504.14960 v3 §3.1.2 把它们分成 token dispatching、expert computation 和 token restore 三个阶段，各卡收发的份数不一样，用的是 All-to-All-V（§3.3）。'
  - '反向再两次：all-to-all 只是把块换个位置，是线性的，它的梯度是方向反过来的 all-to-all。combine 的反向把输出的梯度送到 expert 所在的卡，dispatch 的反向把输入的梯度送回 token 所在的卡，一层一步共四次（2412.19437 v2 图 4 的通信那一行有 `DISPATCH(F)`、`DISPATCH(B)`、`COMBINE(F)`、`COMBINE(B)`）。`torch` 2.12.0 和 2.15.0 带自动求导的 `all_to_all_single` 在反向时把两组 split sizes 对调。'
  - '字节数（本页算的）：每份是一个 token 的隐状态，$h$ 个元素；expert 均匀分布时，每次 all-to-all 每个 token 平均有 $k(G-1)/G$ 份过网络。DeepSeek-V3 的 $h = 7168$、$k = 8$、64 路专家并行（2412.19437 v2 §3.2、§4.2）按 BF16 是一次 112896 字节，一层一步四次 451584 字节，正好 441 KiB。前向和反向的 dispatch 用 FP8（每份 7168 字节加 224 字节的缩放因子，2603.13606 v3 `§IV-B`）时是 342216 字节，是全用 BF16 的 75.8%（本页对 2412.19437 v2 §3.3.3 的读法）。'
  - 'DeepSeek-V3 的训练（2412.19437 v2 §3.1、§3.2）：2048 张 H800，16 路流水线并行、跨 8 个节点的 64 路专家并行、ZeRO-1 数据并行，不用张量并行。论文说跨节点的专家并行让计算和通信约是 1:1，DualPipe 把一对前向、反向块里的计算和通信重叠起来。每个 token 最多送到 4 个节点，先经 InfiniBand 送到目标节点上同号的卡，再经 NVLink 转给放着它的 expert 的卡（NVLink 160 GB/s，约是 InfiniBand 50 GB/s 的 3.2 倍），论文说 20 个流式多处理器就够用满两种带宽（§3.2.2）。它不丢 token（§2.1.2）。'
  - 'DeepEP 和 NCCL EP：DeepSeek 开源的 DeepEP 是专门做 dispatch 和 combine 的通信库，2603.13606 v3 说它用 `NVSHMEM` 和 `IBGDA` 从 GPU 上直接发起 RDMA，低延迟和高吞吐两种模式各有一套 Python 接口。同一篇的 NCCL EP 把两种模式放进 NCCL 的一套接口，低延迟模式在 1 到 8 个节点的 H100 上测过，dispatch 在 2 到 8 个节点上不慢于 DeepEP、单节点慢约 4%，combine 在 1 到 4 个节点上慢 5% 到 12%；高吞吐模式还没有测，接口还是实验性的。'
stats:
  - { value: "4 次", label: "训练时每个 MoE 层每步的 all-to-all，前向 dispatch、combine 各一次，反向两次（2412.19437 v2 图 4）" }
  - { value: "441 KiB", label: "DeepSeek-V3 的设定下一层一步平均每个 token 经 all-to-all 发出的字节，全按 BF16（本页算的）" }
  - { value: "1:1", label: "2412.19437 v2 §3.2.1 说跨节点的专家并行让计算和通信约是 1:1，所以要把通信藏到计算后面" }
questions:
  - id: ep-calc
    type: 计算
    q: 按 DeepSeek-V3 的设定（隐藏维度 $h = 7168$，每个 token 选 $k = 8$ 个 routed expert，跨 8 个节点的 64 路专家并行），一个 MoE 层在一个训练步里，平均每个 token 要经 all-to-all 发出多少字节？前向和反向的 dispatch 改用 FP8 以后呢？
    a: |
      - **一次 all-to-all。** 每份是一个 token 的隐状态，BF16 是 $7168\times2 = 14336$ 字节，就是 14 KiB（1 KiB 是 1024 字节）。expert 均匀地分在 64 张卡上时，8 份里平均 $63/64$ 在别的卡上，一次是 $8\times14336\times63/64 = 112896$ 字节，110.25 KiB（本页算的）。
      - **一层一步四次。** 前向的 dispatch、combine，反向两次，共 $4\times112896 = 451584$ 字节，正好 441 KiB。「MoE 推理：大规模专家并行、负载均衡与 attention–FFN 分离」那一页的 $2\cdot k\cdot 2d\cdot(G-1)/G$ 是前向的两次，64 张卡时是 225792 字节，训练再乘 2。
      - **FP8 的一份。** 2412.19437 v2 §3.3.3 说 MoE 的 up-projection 之前的激活先量化成 FP8 再 dispatch，down-projection 之前的激活梯度也一样，前向和反向的 combine 都留在 BF16。2603.13606 v3 `§IV-B` 给的 DeepSeek-V3 的一份是 FP8 的 7168 字节加 56 个缩放因子 224 字节，共 7392 字节。一次 FP8 的 all-to-all 是 $8\times7392\times63/64 = 58212$ 字节，是 BF16 的 0.516 倍，不是正好一半。
      - **一层一步。** 按 2603.13606 v3 `§III-F1` 的叫法，反向也是先 dispatch（把输出的梯度送到 expert）、再 combine（把输入的梯度收回来）。本页把 §3.3.3 读成前向和反向的 dispatch 用 FP8、两次 combine 用 BF16，一层一步是 $2\times58212 + 2\times112896 = 342216$ 字节，约 334 KiB，是全用 BF16 的 75.8%；不算缩放因子是 75%。
      - **跨节点的份数。** 上面按（token, expert）一份一份地算，是上界。2412.19437 v2 §3.2.2 让每个 token 最多送到 4 个节点，先经 InfiniBand 送到目标节点上同号的那张卡，再在节点内经 NVLink 转发，所以一次 dispatch 经 InfiniBand 的每个 token 最多 4 份，FP8 时最多 $4\times7392 = 29568$ 字节（本页按 §3.2.2 算的），其余的走 NVLink。论文说这样每个 token 平均每个节点选 3.2 个 expert 也不多花 NVLink 的开销，expert 选到 13 个（$4\times3.2$）通信的开销也不变。
      - **追问：all-to-all 太贵，能不能少放几层 MoE？** 2026 年的 2608.28511（2 位作者，只看了摘要）：摘要说，用专家并行训练 MoE 语言模型时，dispatch 和 combine 的 all-to-all 能占端到端训练时间的很大一部分。摘要说，`CE-MoE` 把 expert 的容量集中在少数几层 routed MoE 层里，用额外的 token-mixing 层和稠密的 FFN 层保持深度；在 2B 到 31.5B 总参数的一组规模上、总参数和激活参数都对齐时，训练成本更低，验证 loss 和下游评测和全 MoE 的基线相当。摘要说，31.5B 时它少用 33.3% 的 GPU 小时，下游的平均分和推理吞吐也更高。
  - id: ep-steps
    type: 概念
    q: 专家并行下，一个 MoE 层的前向分哪几步，每一步在哪张卡上、要不要通信？训练的反向为什么还要两次 all-to-all，方向怎样？
    a: |
      - **放法。** $G$ 张卡各放 $E/G$ 个 expert，attention 和别的层不切，每张卡一份，各算各的 token。GShard（2006.16668 v1）图 3 的说明是 MoE 层分到各个设备上、别的层都复制。2504.14960 v3 §3.2 说以前的做法把专家并行组放在数据并行组的一个子组里，专家并行的度受数据并行的度限制；它的 MoE Parallel Folding 让 attention 层按张量并行、上下文并行、数据并行和流水线并行切，MoE 层另按张量并行、专家并行、数据并行和流水线并行切，只要求两边的流水线并行一样。
      - **路由和 permute。** 每张卡给自己的 token 算 router 的打分、选 top-$k$，不用通信。permute 把要发给同一张卡、同一个 expert 的份排在一起，内存连续，好整块发出去（2504.14960 v3 §3.1.2）。
      - **dispatch。** 一次 all-to-all，第 $i$ 张卡排好的第 $j$ 段送到第 $j$ 张卡，每张卡只收到自己的 expert 要的份。各卡发多少不一样，2504.14960 v3 §3.3 用的是 All-to-All-V。`torch` 2.12.0 和 2.15.0 的 `torch.distributed.all_to_all_single` 用 `output_split_sizes`、`input_split_sizes` 给出各段的大小，`torch.distributed.all_to_all` 收两个张量的列表（每张卡一个），没有这两个参数，两个的文档都说是实验性的。
      - **expert 计算。** 不通信。每张卡把收到的份按 expert 分组，各做各的矩阵乘；`torch` 2.12.0 和 2.15.0 的 `torch.nn.functional.grouped_mm` 的文档说它就是为 MoE 里每个 expert 的 token 数不一样而设的。不丢 token 时，份数最多的那张卡决定这一层算多久。
      - **combine 和 unpermute。** 第二次 all-to-all 把结果原路送回，份数矩阵是 dispatch 的转置；unpermute 按 permute 的逆把每份放回原来的位置，再按门权重加起来（2504.14960 v3 §3.1.2 的 token restore）。门权重也可以在 combine 里乘，2603.13606 v3 `§III-B` 说给了 top-$k$ 的权重时，combine 先加权求和、再送回 token 所在的卡。
      - **反向。** all-to-all 只是把块换个位置，是线性的，它的梯度是把同样大小的块按反方向送回去（本页的测试按内积核对）。所以 combine 的反向把输出的梯度送到 expert 所在的卡，方向和 dispatch 一样；dispatch 的反向把输入的梯度送回 token 所在的卡，方向和 combine 一样，一层一步共四次。`torch` 2.12.0 和 2.15.0 的 `torch.distributed.nn.functional.all_to_all_single` 在前向时把两组 split sizes 对调着存下来，反向时就按对调以后的大小做一次 all-to-all。2603.13606 v3 `§III-F1` 的训练伪代码在反向里也是先 dispatch、再 combine。
      - **权重的梯度。** expert 的权重梯度只在它自己的卡上算，专家并行不为它通信；同一个 expert 在几个数据并行的副本上各有一份时，照常在这些副本之间 all-reduce，2504.14960 v3 §3.2 把 MoE 层的这一组叫 Expert-DP（`EDP`）。
      - **追问：把热门的 expert 临时复制到闲的卡上，训练时要多做什么？** 2026 年的 2610.00671（7 位作者，只看了摘要）：摘要说，expert 的放法固定时，路由的偏斜让一些卡成为掉队者，忙的卡决定这一层的时间，别的卡闲着；复制热门的 expert 能把活分给闲的卡，但副本要先收到 expert 的权重才能算，训练时副本上的部分权重梯度还要在 expert 原来所在的卡上加起来。摘要说，`MegaFlux` 不改 router 的输出，在 8 张 B200 上每个方向 147 种配置里，前向的几何平均是固定放法的同一套 megakernel 的 1.45 倍，反向 1.28 倍，最高 2.14 倍和 2.64 倍；接进 vLLM 做 DeepSeek-V4-Pro 的 prefill，端到端的中位数是固定放法的 1.13 到 1.26 倍。
  - id: ep-compare
    type: 对比
    q: 对照本页「图示」一节，16 个 token 的路由偏向 e2 时，dispatch 和 combine 各有多少份留在本卡、多少份过网络？哪张卡最忙，不丢 token 时为什么整层要等它？容量因子取 1 又会怎样？
    a: |
      - **在图上看。** 一共 32 份，8 个 expert 平均各 4 份，4 张卡平均各 8 份。第 ② 步每张卡发给 GPU 0 / 1 / 2 / 3 的份数是 GPU 0 2 / 4 / 1 / 1，GPU 1 2 / 3 / 1 / 2，GPU 2 1 / 4 / 1 / 2，GPU 3 1 / 3 / 2 / 2。第 ③ 步 dispatch 对角线上的 8 份留在本卡，24 份过网络，每份 14 KiB，共 336 KiB；从别的卡收得最多的是 GPU 1，11 份（154 KiB），平均每张卡 6 份。第 ④ 步每个 expert 收到 4 / 2 / 9 / 5 / 3 / 2 / 4 / 3 份，每张卡 6 / 14 / 5 / 7 份，GPU 1 要算 14 份，是平均的 1.75 倍；容量因子取 1 时容量是 4，超出的有 6 份。第 ⑤ 步 combine 的矩阵是转置，往别的卡发得最多的是 GPU 1，11 份。第 ⑥ 步 t0 的两个 expert 是 e2 和 e0，softmax 的概率是 0.437 和 0.161，归一化以后的门权重是 0.731 和 0.269。第 ⑦ 步一层一步 4 次 all-to-all，96 份过网络，1344 KiB，平均每个 token 84 KiB。
      - **dispatch 和 combine。** 两次的份数一样、方向相反，combine 的份数矩阵是 dispatch 的转置，dispatch 时收得最多的卡（GPU 1）在 combine 时发得最多。这张表里过网络的 24 份正好是均匀时的 $32\times3/4$（本页算的）；偏斜显在各卡收发得不一样，GPU 1 从别的卡收 11 份，平均是 6 份。
      - **最忙的卡。** 不丢 token 时 GPU 1 要算 14 份（e2 的 9 份加 e3 的 5 份），别的卡算完也要等它，combine 才能发完，所以这一层的时间看最忙的卡，不看平均（见「MoE 负载均衡：辅助损失、z-loss 与 aux-loss-free」那一页）。它也是 dispatch 时收得最多的卡，计算和通信都堵在它身上。2412.19437 v2 §2.1.2 说 DeepSeek-V3 训练时不丢 token，靠负载均衡让各卡差不多忙。
      - **容量因子取 1。** 容量 $C = \lceil 1\times2\times16/8\rceil = 4$，定义和「MoE 基础：稀疏 FFN、top-k 路由与容量」那一页一样。按那一页的规则先排所有 token 的第一选择、再排第二选择，e2 留下 t0、t1、t4、t6，丢掉 t8、t12 的第一选择和 t9、t11、t15 的第二选择；e3 留下 t2、t9、t14 的第一选择和 t3 的第二选择，丢掉 t5 的第二选择（本页的测试逐个核对）。丢了以后 GPU 1 只算 8 份，要发的份少了 6 份，过网络的从 24 份降到 19 份（t5 的那一份本来就留在本卡）；代价是这些 token 少经过一个 expert，t8、t12 只剩第二选择。
      - **怎样缓解。** 辅助损失或按负载调的偏置让路由均匀些，见「MoE 负载均衡：辅助损失、z-loss 与 aux-loss-free」那一页。推理时可以给热门的 expert 加副本，见「MoE 推理：大规模专家并行、负载均衡与 attention–FFN 分离」那一页。
      - **追问：训练时能不能每个 micro-batch 都重新平衡？** 2026 年的 2606.04101（13 位作者，只看了摘要，v1 和 v2 已撤回，这里是 v3）：摘要说，大规模的专家并行把卡之间的负载不均放大成计算上的掉队者、all-to-all 的瓶颈和激活显存的尖峰，按历史负载定期重新分配 expert 的做法在负载变化时不可靠。摘要说，`UltraEP` 利用机架级节点里几十张卡之间的 scale-up 互连，在关键路径上每个 micro-batch、每一层都重新平衡；在最多 256 张卡、106B 到 671B 的 MoE 模型上，训练和推理的 prefill 平均达到强制均衡时理想吞吐的 94.3%，是不做平衡的 1.49 倍，卡之间最后的不均衡从 1.30 到 4.01 降到 1.01 到 1.04。同年的 2609.35481（6 位作者，只看了摘要）：摘要说，`TopoEP` 在每个 MoE 层、每个 micro-batch 把当前的路由结果变成复制热门 expert、把 token 改送到副本的决定，执行时不用依赖数据的主机同步；在 32 张 H800 上接进 `Megatron-LM`，三个 MoE 模型的端到端训练吞吐提高 6.2% 到 11.4%。
  - id: ep-a2a-heavy
    type: 开放
    q: 训练一个大的 MoE 模型，profile 发现每层的 all-to-all 占了一步的一大块时间。你会从哪里下手？
    a: |
      - **先分清是带宽还是等人。** all-to-all 要等所有卡都到齐，一张卡的 expert 份数多、算得慢，别的卡就在下一次 all-to-all 那里等它，profile 里看起来也像通信慢。先看各卡收到的份数差多少（本页的对比题），再按本页计算题的算法估每个 token 的字节数，和链路的带宽比。
      - **少发。** dispatch 用 FP8，每份 7392 字节，BF16 是 14336 字节（2412.19437 v2 §3.3.3，2603.13606 v3 `§IV-B`）；限制每个 token 去的节点数，跨节点只发一份、到了再在节点内转发（2412.19437 v2 §3.2.2）；同一张卡上的几个 expert 只送一份（本页的图把它算成两份，是上界）。专家并行组尽量放在 NVLink 连着的卡里，2504.14960 v3 §3.2 说折叠以后的并行组更紧凑，更容易放进节点内的高带宽互连。
      - **藏起来。** 2412.19437 v2 §3.2.1 的 DualPipe 把每个块分成 attention、all-to-all dispatch、MLP、all-to-all combine 四段，一对前向、反向的块交错着跑，一个的通信和另一个的计算重叠，论文说 all-to-all 和流水线的通信都能完全藏住。通信的 kernel 占的流式多处理器要少，DeepSeek-V3 用 H800 的 132 个里的 20 个（§3.5.1），论文说这 20 个就够用满 InfiniBand 和 NVLink 的带宽（§3.2.2）。
      - **换通信库。** DeepSeek 开源的 DeepEP（2603.13606 v3 的第 8 篇参考文献）：那篇论文说它用 `NVSHMEM` 和 `IBGDA` 从 GPU 上直接发起 RDMA，低延迟和高吞吐两种模式各有一套 Python 接口，有 FP8 量化、基于 hook 的重叠和对 DeepSeek-V3 分组受限路由的优化。NCCL EP 是同一篇做的 NCCL 上的同类库，低延迟模式（256 个 expert、隐藏维度 7168、128 个 token、top-8、BF16）的 dispatch 在 2 到 8 个节点上和 DeepEP 一样快或更快、单节点慢约 4%，combine 在 1 到 4 个节点上慢 5% 到 12%、8 个节点时持平；在 vLLM 0.10 上跑 `Qwen3-30B-A3B`，吞吐比 DeepEP 低 7% 到 10%。论文说它的高吞吐模式（训练用的）还在优化、没有测，接口还是实验性的。
      - **减不均衡。** 辅助损失、按负载调的偏置，见「MoE 负载均衡：辅助损失、z-loss 与 aux-loss-free」那一页；也可以把热门的 expert 复制到闲的卡上（概念题和对比题的追问）。
      - **改模型。** 少放几层 MoE（计算题的追问），或者每个 token 少选几个 expert，都直接减少份数，但会改变模型的质量，要重新验证。
      - **追问：把常被一起选中的 expert 放在一起有多大用？** 2026 年的 2610.09372（3 位作者，只看了摘要）：摘要说，专家并行下每个 MoE 层在前向和反向都要做 all-to-all，在每个节点 8 张 `MI300X` 的集群上，32 路专家并行、top-2 时这些集合通信能占训练一步的 45%，top-6 时 60%。摘要说，把常被一起选中的 expert 放在同一张卡上，再配一个对每张卡只发一次 token 的 dispatcher，最多去掉 58% 要发的行；序列并行把 token 分到专家并行组里时再打乱 token，单节点上落在 token 自己的卡上的分配从 12.5% 升到 59%。摘要说，在 `Megatron-LM` 里、8 到 64 路专家并行、top-2 和 top-6 时，两种方法把 all-to-all 的时间降到原来的 1/2.63 到 1/1.16，一步的时间最多降到原来的 1/1.41。同年的 2610.05744（11 位作者，只看了摘要）：摘要说，`CIPHER-MoE` 不改 router 在 token 一侧的 top-k 选择，从 expert 一侧按亲和度筛 token、显式控制容量，减轻热门 expert 的负载；在包括 DeepSeek-V4-Pro 在内的大模型上，top-1 expert 的负载最多降了 64.9 个百分点，训练速度是原来的 1.10 到 1.94 倍。
  - id: ep-handwrite
    type: 手撕
    q: 手撕：用 NumPy 模拟专家并行的一层 MoE 的前向，从路由、permute、dispatch 到各卡的 expert、combine 和 unpermute；反向要几次 all-to-all，怎样验证它和不切分的层一样？
    a: |
      - **代码。**

        ```python
        import numpy as np

        def route_topk(logits, k):
            p = np.exp(logits - logits.max(axis=1, keepdims=True))
            p /= p.sum(axis=1, keepdims=True)
            idx = np.argsort(-p, axis=1, kind='stable')[:, :k]  # 一样大时取编号小的
            top = np.take_along_axis(p, idx, axis=1)
            return idx, top / top.sum(axis=1, keepdims=True)

        def all_to_all(chunks):  # chunks[i][j] 是 GPU i 发给 GPU j 的块
            g = len(chunks)
            return [[chunks[i][j] for i in range(g)] for j in range(g)]

        def ep_moe_forward(x, logits, experts, k, gpus):
            idx, gate = route_topk(logits, k)
            n, epg = len(x) // gpus, len(experts) // gpus
            order, chunks = [], []
            for r in range(gpus):  # permute，按目的卡排好
                t, j = np.divmod(np.arange(n * k), k)
                t = t + r * n
                o = np.argsort(idx[t, j] // epg, kind='stable')
                t, j = t[o], j[o]
                cut = np.cumsum(np.bincount(idx[t, j] // epg, minlength=gpus))[:-1]
                order.append((t, j))
                chunks.append(list(zip(np.split(x[t], cut), np.split(idx[t, j], cut))))
            outs = []
            for g, blocks in enumerate(all_to_all(chunks)):  # dispatch
                xs = np.concatenate([b[0] for b in blocks])
                es = np.concatenate([b[1] for b in blocks])
                ys = np.zeros(xs.shape)
                for e in np.unique(es):  # 本卡只有 E/G 个 expert
                    w = experts[g * epg:(g + 1) * epg][e - g * epg]
                    ys[es == e] = np.maximum(xs[es == e] @ w['wi'], 0) @ w['wo']
                outs.append(np.split(ys, np.cumsum([len(b[0]) for b in blocks])[:-1]))
            back = all_to_all(outs)  # combine
            o = np.zeros(idx.shape + (x.shape[1],))
            for r, (t, j) in enumerate(order):  # unpermute
                o[t, j] = np.concatenate(back[r])
            return (gate[..., None] * o).sum(axis=1)
        ```

      - **要点。** expert $e$ 在 GPU $\lfloor e/(E/G)\rfloor$ 上，每张卡把自己的份按目的卡稳定排序，同一张目的卡里的顺序是 token、再第几选择。all-to-all 是「卡 × 卡」的块转置，GPU $j$ 收到的块按发出的卡排好；expert 算完块的大小不变，combine 原路送回以后，GPU $r$ 收到的顺序就是它 permute 以后的顺序，unpermute 照着 `order` 放回（token, 第几选择）那一格。门权重最后乘一次。
      - **易错。** expert 放错卡（本卡的 expert 表里找不到它）；combine 时没有转置，按 dispatch 的份数切；门权重忘了乘、乘了两次，或者没在选中的 $k$ 个上归一化；unpermute 时按排序以后的顺序放回，没用 permute 的逆；top-$k$ 遇到一样大的打分时和不切分的层取的不一样；给了容量时丢错了 expert 或 token。
      - **反向。** 两次，方向和前向反过来：combine 的反向把输出的梯度按 dispatch 的份数送到 expert 所在的卡，dispatch 的反向把输入的梯度按 combine 的份数送回来，一个 token 的几份梯度加起来。门权重是选中的 $k$ 个打分上的 softmax，梯度按 softmax 的公式传回这 $k$ 个打分，没选中的打分梯度是 0。
      - **怎样验证。** 不切分的同一层逐个 token 算它的 $k$ 个 expert，和专家并行在 1、2、4、8 张卡上的输出比：x 和 expert 的权重取整数值时矩阵乘是精确的，门权重乘上去、按第几选择的顺序加起来，两边逐位一样；任意的浮点数据差在 $10^{-13}$ 以内。反向和 `torch` 的自动求导（float64）比 x、router 打分和 expert 权重的梯度。把 `all_to_all` 换成记账的版本，一层的前向加反向正好四次，份数矩阵依次是 dispatch 的、它的转置、dispatch 的、它的转置。
papers:
  - { title: "GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding", arxiv: "2006.16668", year: 2020 }
  - { title: "DeepSeek-V3 Technical Report", arxiv: "2412.19437", year: 2024 }
  - { title: "MoE Parallel Folding: Heterogeneous Parallelism Mappings for Efficient Large-Scale MoE Model Training with Megatron Core", arxiv: "2504.14960", year: 2025 }
  - { title: "NCCL EP: Towards a Unified Expert Parallel Communication API for NCCL", arxiv: "2603.13606", year: 2026 }
  - { title: "UltraEP: Unleash MoE Training and Inference on Rack-Scale Nodes with Near-Optimal Load Balancing", arxiv: "2606.04101", year: 2026 }
  - { title: "Training Communication-Efficient Mixture-of-Experts Language Models with Layer Re-Configuration", arxiv: "2608.28511", year: 2026 }
  - { title: "TopoEP: Topology-Aware Load Balancing for Expert-Parallel MoE Training", arxiv: "2609.35481", year: 2026 }
  - { title: "MegaFlux: Skew-Resilient MoE Megakernels via Pipelined Expert Replication", arxiv: "2610.00671", year: 2026 }
  - { title: "CIPHER-MoE: Balancing Efficiency and Routing Fidelity in Trillion-Scale MoE Training", arxiv: "2610.05744", year: 2026 }
  - { title: "Expert Coupling in MoE Pretraining: Reducing All-to-All Overhead with Correlated Placement and Token Shuffling", arxiv: "2610.09372", year: 2026 }
related: [moe-inference, moe-load-balancing, pipeline-parallel, context-parallel, collectives-ddp]
reviewed: false
updated: 2026-12-23
---

import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import EpA2aStepper from '@/components/viz/EpA2aStepper';

## 直觉

MoE 的参数大部分在 expert 里。expert 一多，一张卡放不下一层的全部 expert，也算不完所有 token 的 expert；专家并行把一层的 expert 分到 $G$ 张卡上，每张卡只放 $E/G$ 个，attention 和别的层照常每张卡一份，各算各的 token。

麻烦在于 token 选的 expert 可能在任何一张卡上。每个 MoE 层的前向要先把 token 的隐状态送到它选的 expert 所在的卡，算完再送回来，两次都是 all-to-all：每张卡给每张卡各发一块，块的大小由路由决定。训练时反向还要再来两次，一层一步四次。每个 token 每次要发 $k$ 份隐状态，卡一多，几乎每一份都要过网络。

<mark>专家并行用两次 all-to-all 换来每张卡只放、只算一部分 expert：通信量跟着 $k$ 和隐藏维度走，时间看最忙的那张卡。</mark>

路由不均匀时，最忙的卡既收得最多、又算得最多，别的卡等它；所以负载均衡在专家并行下不只是质量问题，也是速度问题。DeepSeek-V3 用了几种办法：dispatch 用 FP8，每个 token 最多去 4 个节点，跨节点先经 InfiniBand 再在节点内经 NVLink 转发，用 DualPipe 把通信藏到计算后面。DeepSeek 开源的 DeepEP 和 NCCL EP 是专门做这两次 all-to-all 的通信库。

路由、top-$k$ 和容量见「MoE 基础：稀疏 FFN、top-k 路由与容量」那一页。负载均衡的辅助损失和偏置见「MoE 负载均衡：辅助损失、z-loss 与 aux-loss-free」那一页。推理时的大规模专家并行和热门 expert 的副本见「MoE 推理：大规模专家并行、负载均衡与 attention–FFN 分离」那一页。all-to-all 这个原语见「集合通信与数据并行：通信原语、all-reduce 的算法与 DDP 的分桶」那一页。

## 图示

<EpA2aStepper client:visible />

4 张卡、8 个 expert（GPU g 放 e2g 和 e2g+1）、16 个 token（GPU r 上是 t4r 到 t4r+3），每个 token 选 2 个 expert。电脑上把鼠标移到格子、份数矩阵、柱子或下面的一行读数上（手机上点一下），同一组格子、读数里对应的一行和「手撕」里做这一步的那一行代码一起高亮。第 ③ 步的矩阵行是发、列是收，对角线上的 8 份留在本卡，24 份过网络；第 ④ 步 GPU 1 要算 14 份，是平均的 1.75 倍，别的卡等它；第 ⑤ 步的矩阵是第 ③ 步的转置；第 ⑦ 步的矩阵和第 ③ 步一样，因为反向的第一次和 dispatch 同向。

<Callout type="warn">

图是示意：16 个 token 的 router 打分是假设的（偏向 e2），份数和字节数按这张表精确算出。门权重是 8 个 expert 一起做 softmax、取最大的 2 个，再在这 2 个上归一化。份数按（token, expert）算，t9 选了同一张卡上的 e3 和 e2，算两份，是上界；每份按 DeepSeek-V3 的隐藏维度 7168、BF16 算 14 KiB，第 ⑦ 步的四次都按 BF16 算。容量线只是对照，图里的几步都不丢 token。

</Callout>

## 推导

**记号。** $G$ 是专家并行的卡数，$E$ 是一层的 routed expert 数，$k$ 是每个 token 选的 expert 数，expert $e$（从 0 起编号）放在 GPU $\lfloor e/(E/G)\rfloor$ 上。$h$ 是隐藏维度，$s$ 是序列长度，$b$ 是 micro-batch 的大小，每张卡一个 micro-batch 有 $sb$ 个 token。$C$ 是每个 expert 的容量，$\text{cf}$ 是容量因子。字节数按 BF16 每个元素 2 字节、FP8 每个元素 1 字节算，1 KiB 是 1024 字节。「MoE 基础：稀疏 FFN、top-k 路由与容量」那一页的容量定义和本页一样，它用 $d$ 表示隐藏维度、$T$ 表示一起排队的 token 数（本页不用 $T$）。「MoE 推理：大规模专家并行、负载均衡与 attention–FFN 分离」那一页也用 $d$ 表示隐藏维度（2412.19437 v2 也写 $d$），它的 $B$ 是一步里进这一层的 token 数，$f$ 是 expert 矩阵的中间维度。「MoE 负载均衡：辅助损失、z-loss 与 aux-loss-free」那一页把 expert 数记作 $N$。「MoE 细粒度专家与共享专家（DeepSeekMoE）」那一页把 expert 数和每个 token 选的数记作 $N$、$K$。「激活显存与重计算：每层激活的账、选择性重算与 offload」那一页的 $k$ 是分成的段数。「ZeRO-1/2/3 与 FSDP」那一页的 $k$ 是 `reshard_after_forward` 重新切到的小组的卡数。「集合通信与数据并行：通信原语、all-reduce 的算法与 DDP 的分桶」那一页的 $k$ 是 recursive doubling 的步号，$E_i$ 是第 $i$ 个桶结束通信的时刻，卡数记作 $N$。「上下文并行：Ring Attention、Ulysses 与因果负载均衡」那一页的 $k$ 是 key 块的编号。「MHA / MQA / GQA / MLA」那一页的 $G$ 是 GQA 的组数，GShard（2006.16668 v1）的 $G$ 是一个 batch 分成的组数、$C$ 是每组的容量。「FFN 与 GLU 变体（SwiGLU）」那一页的 $h$ 是 FFN 的中间维度，「参数量与 FLOPs（6ND）」那一页用 $d$ 表示隐藏维度。

**一层的五步。** 每张卡有 $sb$ 个 token，路由以后是 $sbk$ 份，每份是一个 token 的隐状态（$h$ 个元素）。

1. permute：按目的卡 $\lfloor e/(E/G)\rfloor$ 把这 $sbk$ 份稳定地排好，数出发给每张卡的份数，就是份数矩阵的一行。
2. dispatch：一次 all-to-all，第 $i$ 张卡的第 $j$ 段送到第 $j$ 张卡；第 $j$ 张卡收到的是份数矩阵的第 $j$ 列，按发出的卡排好。
3. expert 计算：每张卡只算自己的 $E/G$ 个 expert，不通信。
4. combine：结果原路送回，份数矩阵转置。
5. unpermute：按 permute 的逆放回（token, 第几选择）那一格，按门权重加起来。

对角线上的份（expert 就在 token 所在的卡上）不过网络。

**字节数。** expert 均匀地分在 $G$ 张卡上时，一份落在本卡的概率是 $1/G$，所以一次 all-to-all 每个 token 平均有

$$
k\cdot\frac{G-1}{G}\cdot h\ \text{个元素}
$$

过网络，再乘每个元素的字节数；每张卡一个 micro-batch 再乘 $sb$。$G = 1$ 时是 0，$G$ 大时趋向 $kh$ 个元素。训练时一层一步四次；DeepSeek-V3 的设定下按 BF16 是一次 112896 字节、一层一步 451584 字节（计算题）。这是按（token, expert）一份一份算的上界：一个 token 选了同一张卡上的几个 expert 时可以只送一份，DeepSeek-V3 跨节点时每个目标节点只经 InfiniBand 送一份，到了再经 NVLink 转发（2412.19437 v2 §3.2.2）。

**反向。** 把所有卡上排好的份连成一个长向量，all-to-all 就是乘一个只含 0 和 1 的置换矩阵，它的转置把每一块按原样送回去，就是块大小对调的那次 all-to-all。前向是 dispatch、expert、combine，反向倒着走。combine 的反向乘它的转置，块的大小是 dispatch 的份数矩阵，方向和 dispatch 一样；expert 在自己的卡上反传，权重的梯度也留在这张卡上；dispatch 的反向，块的大小是转置以后的份数矩阵，方向和 combine 一样。门权重是选中的 $k$ 个打分上的 softmax，梯度在 token 所在的卡上传回 router，不用通信。

**负载和容量。** 不丢 token 时，一张卡要算的份数是份数矩阵那一列的和，这一层的时间看最大的一列；最大的一列是平均的几倍，这一层 expert 计算的时间大致就是均匀时的几倍。给容量时每个 expert 最多收 $C$ 份，$C$ 是一起排队的 token 数乘 $k$ 除以 $E$，再乘 $\text{cf}$，向上取整，超出的在 dispatch 之前就丢掉，不占带宽。本页的解法让整个 batch 一起排队，要知道所有卡的路由；GShard 把 token 分成组、每组各自排队（2006.16668 v1 §2.2），2504.14960 v3 §3.3 说按整条序列丢和按子序列丢两种都可以，它默认按子序列丢。2412.19437 v2 §2.1.2 说 DeepSeek-V3 训练和推理都不丢 token。

## 手撕

NumPy，本页的手撕题。`route_topk` 做路由，`capacity_keep` 按容量排队，`permute` 按目的卡排好并数出份数矩阵，`all_to_all` 是块的转置，`ep_moe_forward` 把一层的前向串起来，`ep_moe_backward` 是反向。代码里用到文件开头的 `_check_route`、`_softmax_rows`、`_check_forward`、`_check_dy`（守卫：打分是有限的数、每行一样长，$k$ 是 $[1, E]$ 里的整数，卡数是正整数，expert 和 token 能平分到各卡上）、`capacity`（$C$）、`ffn`（GShard 式 (2) 的两层 ReLU FFN）和 `_split`（按份数矩阵的一行切块）。文件后面还有不切分的同一层 `moe_forward_dense`、按定义数份数矩阵的 `send_counts`、`expert_gpu`、`token_gpu`、`wire_copies`、字节数的 `a2a_bytes_per_token` 和 `training_bytes_per_token`，以及图的孪生 `FIG_LOGITS` 和 `figure_*`；只用 NumPy 和标准库的 `math`、`numbers`、`decimal`、`fractions`。

<AnnotatedCode src="distributed/expert_parallel.py" region="main" />

测试（`solutions/distributed/test_expert_parallel.py`，在 `torch` 2.12.0 和 2.15.0 上跑过）核对：路由是 softmax 以后取最大的 $k$ 个（$k$ = 1、2、3、8），一样大时取编号小的，在这 $k$ 个上归一化，就是只在这 $k$ 个打分上做 softmax；expert $e$ 在 GPU $\lfloor e/(E/G)\rfloor$、token 按编号连续地分到各卡，`permute` 的份数矩阵和按定义数的一样，每张卡只发自己的、没被丢掉的份，顺序是目的卡、token、第几选择，图的份数矩阵不对称；`all_to_all` 是块的转置、做两次回到原样，份数不一样的块（整数）上它和反方向的那次满足内积相等；专家并行的前向在 1、2、4、8 张卡（$E$ = 4、8、16，$k$ = 1、2、4、8）上，不丢和容量因子 0.5、1、1.25 时都和不切分的层逐位一样（整数值的数据），任意的浮点数据差在 $10^{-13}$ 以内，去掉门权重或乘两次都不一样；容量的 4、160、5，图里丢掉的 6 份逐个对上，任意路由下每个 expert 留下的份数、丢掉的正好是排在容量之后的，丢掉的那份是 0、门权重不重新归一化，图的容量因子取 1 时 GPU 1 只算 8 份、过网络 19 份；反向的 x、router 打分和 expert 权重的梯度在 1、2、4、8 张卡、不丢和容量因子 1 时和 `torch` 的自动求导（float64）差在 $10^{-13}$ 以内（实测最大 $7.1\times10^{-15}$），没选中的打分梯度是 0，前向、反向四次 all-to-all 的份数矩阵依次是 dispatch 的、它的转置、dispatch 的、它的转置；`torch` 的 `all_to_all_single` 只用 `inspect` 读（参数和默认值、实验性的说明、带自动求导的那个在反向时对调两组 split sizes），不建进程组；计算题的 112896、451584、58212、342216 字节，0.516、75.8%、75%、334 KiB，和 `solutions/inference/moe_inference.py` 的 `a2a_bytes_per_token`（按文件路径读）的前向两次对得上，经 InfiniBand 最多 29568 字节；本页「手撕」题里的代码在 1、2、4、8 张卡上和不切分的层逐位一样；守卫的两侧，不改调用者的输入；`_js` 打印的数按字面的值核对；图的孪生和 `src/lib/ep-a2a.ts`、`tests/unit/ep-a2a.test.tsx` 的 32 个读数逐个对上，守卫和错误信息一样。
````

页面里的数都有出处：DeepSeek-V3 的设定（$h = 7168$、$k = 8$、64 路专家并行跨 8 个节点、2048 张 H800、每个 token 最多 4 个节点、20 个流式多处理器、计算和通信约 1:1、NVLink 160 GB/s 和 InfiniBand 50 GB/s、不丢 token、图 4 的四次通信、§3.3.3 的 FP8）读 2412.19437 v2，MoE Parallel Folding 和三个阶段、All-to-All-V、按子序列丢读 2504.14960 v3，NCCL EP 和 DeepEP 的说法、一份 FP8 的 7392 字节读 2603.13606 v3，GShard 的放法、分组排队和 top-2 的归一化读 2006.16668 v1；一层一步 451584 字节（441 KiB）、FP8 时 342216 字节（75.8%）、经 InfiniBand 最多 29568 字节和对比题「在图上看」的数都是本页算的，pytest 逐个核对，§3.3.3 读成前向和反向的 dispatch 用 FP8、两次 combine 用 BF16 是本页的读法，正文写明了。六篇 2026 年 6 月以后的论文只在追问里，只看了摘要。DeepEP 不在 `papers` 里，只按 2603.13606 v3 的描述讲。

- [ ] **Step 9: glossary、四个 MoE 和通信的页面、三个「记号」、pipeline-parallel 和 context-parallel 的 related、六个 spec、README**

先建页面再改五页的 `related`：`related` 要指向已有的页面，而且必须双向，构建才过。pipeline-parallel、context-parallel 的 `related`，context-parallel「记号」里讲 pipeline-parallel 的那一句，pipeline-parallel 和 context-parallel 的 spec 和 README 的三处的原文是 Task 2、Task 4、Task 5 写的或改过以后的字。

`src/data/glossary.ts`，`EP` 的详解从 moe-inference 改到本页；desc 补上「前向时」和训练的反向再两次（原文只说前后各一次，是前向的）：

原文：

```ts
      desc: '把一层 MoE 的 expert 分到多张卡上，每张卡只放其中几个；每个 MoE 层前后各做一次 all-to-all，把 token 送到它选的 expert 所在的卡，再把结果收回来。',
      topic: 'moe-inference',
```

改成：

```ts
      desc: '把一层 MoE 的 expert 分到多张卡上，每张卡只放其中几个；前向时每个 MoE 层前后各做一次 all-to-all，把 token 送到它选的 expert 所在的卡，再把结果收回来，训练的反向再做两次。',
      topic: 'expert-parallel',
```

`src/content/topics/architectures/moe-basics.mdx`，「通信」那一项后面另起一句，指到本页（这一项已经有一个全角冒号，新句子只有标题里的那一个）：

原文：

```markdown
      2. **通信**：expert 分在不同的卡上（专家并行），每个 MoE 层前后各一次 all-to-all，把 token 送到它的 expert、再收回来。
```

改成：

```markdown
      2. **通信**：expert 分在不同的卡上（专家并行），每个 MoE 层前后各一次 all-to-all，把 token 送到它的 expert、再收回来。训练时反向还要两次，这几次 all-to-all 怎样做、字节数怎样算，见「专家并行与 all-to-all：dispatch / combine、DeepEP 与训练时的负载」那一页。
```

`src/content/topics/architectures/moe-load-balancing.mdx`，「等最忙的」那一项的末尾另起一句，指到本页：

原文：

```markdown
      - **等最忙的**：不丢 token 时，专家并行把 expert 放在不同的卡上，最忙的那张卡决定这一层要算多久。
```

改成：

```markdown
      - **等最忙的**：不丢 token 时，专家并行把 expert 放在不同的卡上，最忙的那张卡决定这一层要算多久。最忙的卡也是 dispatch 时收的份数最多的卡，见「专家并行与 all-to-all：dispatch / combine、DeepEP 与训练时的负载」那一页。
```

`src/content/topics/architectures/moe-load-balancing.mdx`，`related` 加上本页：

原文：

```yaml
related: [moe-basics, moe-fine-grained-shared, moe-inference, training-stability]
```

改成：

```yaml
related: [moe-basics, moe-fine-grained-shared, moe-inference, training-stability, expert-parallel]
```

`src/content/topics/inference/moe-inference.mdx`，训练时 64 路专家并行那一句的末尾指到本页：

原文：

```markdown
      - 训练时是 64 路专家并行、跨 8 个节点（§3.2），和推理时的 32 路、320 路不是一回事。
```

改成：

```markdown
      - 训练时是 64 路专家并行、跨 8 个节点（§3.2），和推理时的 32 路、320 路不是一回事，训练时的专家并行见「专家并行与 all-to-all：dispatch / combine、DeepEP 与训练时的负载」那一页。
```

`src/content/topics/inference/moe-inference.mdx`，`related` 加上本页：

原文：

```yaml
related: [moe-basics, moe-load-balancing, pd-disaggregation]
```

改成：

```yaml
related: [moe-basics, moe-load-balancing, pd-disaggregation, expert-parallel]
```

`src/content/topics/distributed/collectives-ddp.mdx`，「谁用哪种」里混合专家模型用 all-to-all 的那一句指到本页：

原文：

```markdown
张量并行在层内 all-reduce 激活；混合专家模型把 token 分给不同卡上的专家时用 all-to-all。
```

改成：

```markdown
张量并行在层内 all-reduce 激活；混合专家模型把 token 分给不同卡上的专家时用 all-to-all，见「专家并行与 all-to-all：dispatch / combine、DeepEP 与训练时的负载」那一页。
```

`src/content/topics/distributed/collectives-ddp.mdx`，`related` 加上本页：

原文：

```yaml
related: [zero-fsdp, tensor-parallel, batch-size-noise-scale]
```

改成：

```yaml
related: [zero-fsdp, tensor-parallel, batch-size-noise-scale, expert-parallel]
```

`src/content/topics/distributed/collectives-ddp.mdx`，「记号」里 $R_i$、$S_i$、$E_i$ 那一句：本页的 $E$ 是 expert 数、$k$ 是每个 token 选的 expert 数，两边都说：

原文：

```markdown
$R_i$、$S_i$、$E_i$ 是第 $i$ 个桶就绪、开始和结束通信的时刻。
```

改成：

```markdown
$R_i$、$S_i$、$E_i$ 是第 $i$ 个桶就绪、开始和结束通信的时刻（「专家并行与 all-to-all：dispatch / combine、DeepEP 与训练时的负载」那一页的 $E$ 是 expert 数，$k$ 是每个 token 选的 expert 数）。
```

`src/content/topics/distributed/activation-recompute.mdx`，「记号」里 1604.06174 的 $n$、$k$ 那一句：本页的 $k$ 是每个 token 选的 expert 数：

原文：

```markdown
$k$ 是分成的段数，$g(n)$ 是它递归分段时的显存。
```

改成：

```markdown
$k$ 是分成的段数（「专家并行与 all-to-all：dispatch / combine、DeepEP 与训练时的负载」那一页的 $k$ 是每个 token 选的 expert 数），$g(n)$ 是它递归分段时的显存。
```

`src/content/topics/distributed/zero-fsdp.mdx`，「记号」里 `reshard_after_forward` 的 $k$ 那一句后面：本页的 $k$ 是每个 token 选的 expert 数：

原文：

```markdown
`reshard_after_forward` 的整数 $k$ 是 forward 以后重新切到的小组的卡数；
```

改成：

```markdown
`reshard_after_forward` 的整数 $k$ 是 forward 以后重新切到的小组的卡数，「专家并行与 all-to-all：dispatch / combine、DeepEP 与训练时的负载」那一页的 $k$ 是每个 token 选的 expert 数；
```

`tests/e2e/zero-fsdp.spec.ts`，「记号」的公式按出现的顺序：reshard 的 $k$ 后面多了本页的 $k$：

原文：

```ts
'r', 's', 'j', 'k', 'O(\\sqrt n)'
```

改成：

```ts
'r', 's', 'j', 'k', 'k', 'O(\\sqrt n)'
```

`tests/e2e/zero-fsdp.spec.ts`，「记号」的定义按出现的顺序：多了本页的 $k$：

原文：

```ts
'是 forward 以后重新切到的小组的卡数', '是层数'
```

改成：

```ts
'是 forward 以后重新切到的小组的卡数', '是每个 token 选的 expert 数', '是层数'
```

`tests/e2e/moe-inference.spec.ts`，术语表的 `EP` 改指本页；本页加进 related 的对照：

原文：

```ts
test('the glossary sends EP here; moe-basics points here in its trade-offs, and moe-basics, moe-load-balancing and pd-disaggregation are related both ways', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('#gl-ep')).toHaveCount(1);
  await expect(page.locator('#gl-ep .gl-pop__link')).toHaveCount(0); // 当前页就是详解
  const others = ['architectures/moe-basics', 'architectures/moe-load-balancing', 'inference/pd-disaggregation'];
```

改成：

```ts
test('the glossary sends EP to expert-parallel; moe-basics points here in its trade-offs, and moe-basics, moe-load-balancing, pd-disaggregation and expert-parallel are related both ways', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('#gl-ep')).toHaveCount(1);
  await expect(page.locator('#gl-ep .gl-pop__link')).toHaveAttribute('href', /\/distributed\/expert-parallel\/$/); // 详解在专家并行那一页
  const others = ['architectures/moe-basics', 'architectures/moe-load-balancing', 'inference/pd-disaggregation', 'distributed/expert-parallel'];
```

`tests/e2e/collectives-ddp.spec.ts`，related 加上 expert-parallel：

原文：

```ts
  expect(related).toEqual(['zero-fsdp', 'tensor-parallel', 'batch-size-noise-scale']);
```

改成：

```ts
  expect(related).toEqual(['zero-fsdp', 'tensor-parallel', 'batch-size-noise-scale', 'expert-parallel']);
```

`src/content/topics/distributed/pipeline-parallel.mdx`，pipeline-parallel 的 `related`（Task 4 加了 context-parallel）末尾加上本页：

原文：

```yaml
related: [activation-recompute, context-parallel]
```

改成：

```yaml
related: [activation-recompute, context-parallel, expert-parallel]
```

`tests/e2e/pipeline-parallel.spec.ts`，pipeline-parallel 的 spec：测试名里加上本页（Task 4 改过的这一行）：

原文：

```ts
test('activation-recompute and context-parallel list it as related both ways, activation-recompute points here, and it is the fifth page of the module',
```

改成：

```ts
test('activation-recompute, context-parallel and expert-parallel list it as related both ways, activation-recompute points here, and it is the fifth page of the module',
```

`tests/e2e/pipeline-parallel.spec.ts`，pipeline-parallel 的 spec：钉的 `related` 多一页：

原文：

```ts
  expect(related).toEqual(['activation-recompute', 'context-parallel']);
```

改成：

```ts
  expect(related).toEqual(['activation-recompute', 'context-parallel', 'expert-parallel']);
```

`src/content/topics/distributed/context-parallel.mdx`，context-parallel 的 `related` 末尾加上本页：

原文：

```yaml
related: [tensor-parallel, flash-attention, pipeline-parallel]
```

改成：

```yaml
related: [tensor-parallel, flash-attention, pipeline-parallel, expert-parallel]
```

`src/content/topics/distributed/context-parallel.mdx`，context-parallel 的「记号」：Task 4 写的讲 pipeline-parallel 的 $c$、$r$ 那一句后面，说本页的 $k$（两页的 $k$ 意思不同，两边都说）：

原文：

```markdown
那一页的 $c$ 是 chunk 的序号，$r$ 是级的序号。
```

改成：

```markdown
那一页的 $c$ 是 chunk 的序号，$r$ 是级的序号。「专家并行与 all-to-all：dispatch / combine、DeepEP 与训练时的负载」那一页的 $k$ 是每个 token 选的 expert 数。
```

`tests/e2e/context-parallel.spec.ts`，context-parallel 的 spec：测试名里加上本页：

原文：

```ts
test('tensor-parallel, flash-attention and pipeline-parallel list it as related both ways,
```

改成：

```ts
test('tensor-parallel, flash-attention, pipeline-parallel and expert-parallel list it as related both ways,
```

`tests/e2e/context-parallel.spec.ts`，context-parallel 的 spec：钉的 `related` 多一页：

原文：

```ts
  expect(related).toEqual(['tensor-parallel', 'flash-attention', 'pipeline-parallel']);
```

改成：

```ts
  expect(related).toEqual(['tensor-parallel', 'flash-attention', 'pipeline-parallel', 'expert-parallel']);
```

`tests/e2e/context-parallel.spec.ts`，context-parallel 的 spec：首页卡片的数移到本页的 spec：

原文：

```ts
  await expect(page.locator('article[data-topic="context-parallel"]')).toContainText('5 道面试题 · 含手撕');
  // 首页的「分布式训练 / Infra」卡片：6 个知识点、6 + 6 + 6 + 5 + 6 + 5 = 34 道题
  await page.goto('');
  await expect(page.locator('a[data-module="distributed"]')).toContainText('6 个知识点 · 34 题');
```

改成：

```ts
  await expect(page.locator('article[data-topic="context-parallel"]')).toContainText('5 道面试题 · 含手撕');
```

`README.md`，`EpA2aStepper` 那一条的末尾：解法里的孪生：

原文：

```markdown
数据和几何在 `src/lib/ep-a2a.ts`。
```

改成：

```markdown
数据和几何在 `src/lib/ep-a2a.ts`，`solutions/distributed/expert_parallel.py` 的 `FIG_LOGITS` 和 `figure_readouts` 是同一张表、同样的规则。
```

`README.md`，联动高亮的 key 清单，接在 ppo-dpo-grpo 前面（Task 2、Task 4 的 key 在本条前面）：

原文：

```markdown
；ppo-dpo-grpo 的 `policy`、`reference`、`reward`、`value`（四个模型）
```

改成：

```markdown
；expert-parallel 的 `route`、`permute`、`dispatch`、`expert`、`combine`、`unpermute`、`bwd`（图里那一组格子和一行读数，对 `expert_parallel.py` 里做这一步的代码：`expert` 还有 `capacity_keep` 排队的那一行，`unpermute` 是放回原位和加权的两行，`bwd` 是反向的两次 all-to-all）；ppo-dpo-grpo 的 `policy`、`reference`、`reward`、`value`（四个模型）
```

`README.md`，手撕代码清单，接在 ppo_dpo_grpo.py 前面（Task 2、Task 4 的解法在本条前面）：

原文：

```markdown
、`alignment-rl/ppo_dpo_grpo.py`（DPO loss 和 GRPO，PyTorch）
```

改成：

```markdown
、`distributed/expert_parallel.py`（NumPy，测试用 CPU 上的 PyTorch，expert-parallel 的手撕题；专家并行的一层 MoE 在 G 张卡上模拟：路由（softmax 以后取最大的 k 个，一样大时取编号小的，在这 k 个上归一化）、按 moe-basics 的规则按容量排队、permute、all-to-all（块的转置）、各卡只算自己的 expert（GShard 2006.16668 v1 式 (2) 的两层 ReLU FFN）、combine 和 unpermute，反向是方向反过来的两次 all-to-all，最后把门的梯度传回 router 的打分；`a2a_bytes_per_token`、`training_bytes_per_token` 算字节数，图里的读数用 `figure_readouts` 算。测试核对专家并行的前向在 1、2、4、8 张卡上、不丢和容量因子 0.5、1、1.25 时和不切分的层逐位一样（整数值的数据），任意的浮点数据差在 1e-13 以内；图里按容量丢掉的 6 份逐个对上；反向的梯度和 `torch` 2.12.0、2.15.0 的自动求导（float64）差在 1e-13 以内，前向、反向四次 all-to-all 的份数矩阵依次是 dispatch 的、它的转置、dispatch 的、它的转置；计算题的字节数，和 `inference/moe_inference.py` 的 `a2a_bytes_per_token`（按文件路径读）对得上；`torch` 的 `all_to_all_single` 只用 `inspect` 读，不建进程组；页面「手撕」题里的代码和不切分的层逐位一样；守卫的两侧、不改调用者的输入；图的孪生和 `src/lib/ep-a2a.ts` 的 32 个读数逐个对上，守卫和错误信息一样（`_js` 打印的数按字面的值核对））、`alignment-rl/ppo_dpo_grpo.py`（DPO loss 和 GRPO，PyTorch）
```

- [ ] **Step 10: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/expert-parallel.spec.ts tests/e2e/moe-inference.spec.ts tests/e2e/moe-basics.spec.ts tests/e2e/moe-load-balancing.spec.ts tests/e2e/collectives-ddp.spec.ts tests/e2e/zero-fsdp.spec.ts tests/e2e/activation-recompute.spec.ts tests/e2e/pipeline-parallel.spec.ts tests/e2e/context-parallel.spec.ts tests/e2e/glossary.spec.ts tests/e2e/clamp.spec.ts`
Expected：`143 page(s) built`；`167 passed`、`1 skipped`，0 failed（本页的 spec 是 `18 passed`）。

E2E 也要抓得住典型的错误。每次只做一处修改，`npm run build` 后跑 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/expert-parallel.spec.ts`，看到失败后恢复（先 `cp` 到 `.superpowers/sdd/15b-logs/bak/`，看完 `cp` 回来，再 `cmp`）；最后一条改完恢复以后再 `npm run build` 一次：

1. `.viz-svg .eax__hit, .viz-svg [data-hl-on] .eax__hit { fill: transparent; stroke: none; stroke-width: 0; pointer-events: all; }` 改成 `.viz-svg .eax__hit, .viz-svg [data-hl-on] .eax__hit { fill: transparent; stroke: none; pointer-events: all; }`（`src/styles/viz.css`，透明矩形的描边宽不是 0）：`2 failed`
2. `.viz-svg .eax__hit, .viz-svg [data-hl-on] .eax__hit {` 改成 `.viz-svg .eax__hit {`（`src/styles/viz.css`，只剩没点亮时的一半，点亮时透明矩形按全局的规则描边）：`2 failed`
3. `.viz-svg [data-hl-on] .eax__hit { fill: transparent; stroke: none; stroke-width: 0; pointer-events: all; }` 改成 `.viz-svg [data-hl-on] .eax__hit { fill: transparent; stroke: none; stroke-width: 0; pointer-events: none; }`（`src/styles/viz.css`，透明矩形不接指针）：`4 failed`
4. `.viz-svg [data-hl-on] .eax__ocell, .viz-svg [data-hl-on] .eax__bar {` 改成 `.viz-svg [data-hl-on] .eax__ocell {`（`src/styles/viz.css`，柱子点亮时按全局的 2.5px 描边）：`2 failed`
5. `.viz-svg [data-hl-on] .eax__mcell, .viz-svg [data-hl-on] .eax__ocell,` 改成 `.viz-svg [data-hl-on] .eax__mcell,`（`src/styles/viz.css`，输出的格子点亮时按全局的 2.5px 描边）：`2 failed`
6. `.eax__c1 { fill: var(--accent); fill-opacity: 0.35; }` 改成 `.eax__c1 { fill: var(--link-hl); fill-opacity: 0.35; }`（`src/styles/viz.css`，GPU 1 的颜色和点亮的描边一样）：`2 failed`
7. `.viz-svg .eax__elabel, .viz-svg .eax__ctext,` 改成 `.viz-svg .eax__elabel,`（`src/styles/viz.css`，格子里的字接指针）：`2 failed`
8. `.eax__mcell--local, .eax__chip { stroke: var(--text); stroke-width: 1; stroke-dasharray: 3 2; }` 改成 `.eax__mcell--local, .eax__chip { stroke: var(--text); stroke-width: 1; }`（`src/styles/viz.css`，留在本卡的份没有虚线框）：`2 failed`
9. `className="eax__hit" x={c.x} y={c.y} width={EAX.TW} height={EAX.CELL_H}` 改成 `className="eax__hit" x={c.x} y={c.y} width={EAX.TW - 4} height={EAX.CELL_H}`（`src/components/viz/EpA2aStepper.tsx`，token 格子的透明矩形窄了 4；Vitest 也失败）：`2 failed`
10. `<g className="eax__exp" data-hl="expert">` 改成 `<g className="eax__exp" data-hl="experts">`（`src/components/viz/EpA2aStepper.tsx`，柱子那一组的 key 和代码、读数对不上；Vitest 也失败）：`4 failed`
11. `<p className="eax__row" data-hl="dispatch">` 改成 `<p className="eax__row" data-hl="combine">`（`src/components/viz/EpA2aStepper.tsx`，dispatch 那一行读数挂了 combine 的 key；Vitest 也失败）：`6 failed`
12. `<div className="eax" data-step={step} data-mat={sh.mat}>` 改成 `<div className="eax" data-step={step} data-mat="none">`（`src/components/viz/EpA2aStepper.tsx`，data-mat 不跟着步走；Vitest 也失败）：`2 failed`
13. `    recv = all_to_all(chunks)  # @hl:dispatch` 改成 `    recv = all_to_all(chunks)`（`solutions/distributed/expert_parallel.py`，dispatch 那一行代码没有挂 key）：`6 failed`
14. `    back = all_to_all(outs)  # @hl:combine` 改成 `    back = all_to_all(outs)  # @hl:bwd`（`solutions/distributed/expert_parallel.py`，combine 那一行挂了反向的 key）：`6 failed`
15. `            # ⚠️ 用的是这张卡上的 expert 表` 改成 `            # 用的是这张卡上的 expert 表`（`solutions/distributed/expert_parallel.py`，易错点变成普通注释）：`2 failed`
16. `24 份过网络，每份 14 KiB，共 336 KiB；从别的卡` 改成 `24 份过网络，每份 14 KiB，共 338 KiB；从别的卡`（`src/content/topics/distributed/expert-parallel.mdx`，对比题「在图上看」的字节数）：`2 failed`
17. `GPU 1 要算 14 份，是平均的 1.75 倍；容量因子取 1 时容量是 4` 改成 `GPU 1 要算 14 份，是平均的 1.8 倍；容量因子取 1 时容量是 4`（`src/content/topics/distributed/expert-parallel.mdx`，对比题「在图上看」的倍数）：`2 failed`
18. `归一化以后的门权重是 0.731 和 0.269` 改成 `归一化以后的门权重是 0.73 和 0.27`（`src/content/topics/distributed/expert-parallel.mdx`，对比题「在图上看」的门权重）：`2 failed`
19. `是 BF16 的 0.516 倍，不是正好一半` 改成 `是 BF16 的 0.52 倍，不是正好一半`（`src/content/topics/distributed/expert-parallel.mdx`，计算题的比值）：`2 failed`
20. `$8\times7392\times63/64 = 58212$` 改成 `$8\times7392\times63/64 \approx 58212$`（`src/content/topics/distributed/expert-parallel.mdx`，计算题的式子）：`2 failed`
21. `v1 和 v2 已撤回，这里是 v3` 改成 `v1 已撤回，这里是 v3`（`src/content/topics/distributed/expert-parallel.mdx`，追问里的版本）：`2 failed`
22. `DeepEP 和 NCCL EP 是专门做这两次 all-to-all 的通信库。` 改成 `DeepEP 和 NCCL EP 是专门做这两次 all-to-all 的通信库（2610.09372）。`（`src/content/topics/distributed/expert-parallel.mdx`，2026 年 6 月以后的论文进了正文）：`2 failed`
23. `{ value: "441 KiB"` 改成 `{ value: "441 KB"`（`src/content/topics/distributed/expert-parallel.mdx`，速览的数）：`2 failed`
24. `  - id: ep-a2a-heavy\n    type: 开放` 改成 `  - id: ep-a2a-heavy\n    type: 概念`（`src/content/topics/distributed/expert-parallel.mdx`，题型）：`2 failed`
25. `related: [moe-inference, moe-load-balancing, pipeline-parallel, context-parallel, collectives-ddp]` 改成 `related: [moe-load-balancing, moe-inference, pipeline-parallel, context-parallel, collectives-ddp]`（`src/content/topics/distributed/expert-parallel.mdx`，related 的次序）：`2 failed`
26. `「激活显存与重计算：每层激活的账、选择性重算与 offload」那一页的 $k$ 是分成的段数。「ZeRO` 改成 `「ZeRO`（`src/content/topics/distributed/expert-parallel.mdx`，「记号」漏了 activation-recompute 的 k）：`2 failed`
27. `（实测最大 $7.1\times10^{-15}$）` 改成 `（实测最大 $7\times10^{-15}$）`（`src/content/topics/distributed/expert-parallel.mdx`，「测试」一段的实测误差）：`2 failed`
28. `容量线只是对照，图里的几步都不丢 token。` 改成 `图里的几步都不丢 token。`（`src/content/topics/distributed/expert-parallel.mdx`，说明框漏了容量线的说明）：`2 failed`
29. `w = experts[g * epg:(g + 1) * epg][e - g * epg]` 改成 `w = experts[e]`（`src/content/topics/distributed/expert-parallel.mdx`，手撕题的代码用了全局的 expert 表（pytest 不失败，这样也算得对））：`2 failed`
30. `（NVLink 160 GB/s，约是 InfiniBand 50 GB/s 的 3.2 倍）` 改成 `（NVLink 160 GB/s，约是 InfiniBand 50 GB/s 的 3 倍）`（`src/content/topics/distributed/expert-parallel.mdx`，要点里的倍数）：`2 failed`
31. `order: 7` 改成 `order: 3`（`src/content/topics/distributed/expert-parallel.mdx`，模块页里的位置）：`2 failed`
32. `再收回来。训练时反向还要两次，这几次 all-to-all 怎样做、字节数怎样算，见「专家并行与 all-to-all：dispatch / combine、DeepEP 与训练时的负载」那一页。` 改成 `再收回来。`（`src/content/topics/architectures/moe-basics.mdx`，moe-basics 不指过来）：`2 failed`
33. `要算多久。最忙的卡也是 dispatch 时收的份数最多的卡，见「专家并行与 all-to-all：dispatch / combine、DeepEP 与训练时的负载」那一页。` 改成 `要算多久。`（`src/content/topics/architectures/moe-load-balancing.mdx`，moe-load-balancing 不指过来）：`2 failed`
34. `，训练时的专家并行见「专家并行与 all-to-all：dispatch / combine、DeepEP 与训练时的负载」那一页。` 改成 `。`（`src/content/topics/inference/moe-inference.mdx`，moe-inference 不指过来）：`2 failed`
35. `用 all-to-all，见「专家并行与 all-to-all：dispatch / combine、DeepEP 与训练时的负载」那一页。` 改成 `用 all-to-all。`（`src/content/topics/distributed/collectives-ddp.mdx`，collectives-ddp 不指过来）：`2 failed`
36. `      topic: 'expert-parallel',` 改成 `      topic: 'moe-inference',`（`src/data/glossary.ts`，EP 的详解还在 moe-inference）：`2 failed`
37. `再把结果收回来，训练的反向再做两次。` 改成 `再把结果收回来。`（`src/data/glossary.ts`，EP 的说明没说反向）：`2 failed`
38. `那一页的 $k$ 是每个 token 选的 expert 数。本页读的论文版本是` 改成 `那一页的 $k$ 是 expert 数。本页读的论文版本是`（`src/content/topics/distributed/context-parallel.mdx`，context-parallel 记号的另一半）：`2 failed`

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  154 passed (154)`、`Tests  1573 passed (1573)`（和 Task 5 一样）；pytest `1550 passed`（多了 `test_expert_parallel.py` 的 26 个）；`143 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（没有这个 venv 就跳过）
Expected：`1550 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1954 passed`、`12 skipped`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 217、对比 124、计算 115、开放 122、手撕 95，共 673 题（多了本页的 5 道）。

Run: `python3 -c 'import re;s=open("dist/index.html",encoding="utf-8").read();t=re.sub(r"<[^>]+>"," ",s);t=re.sub(r"\s+"," ",t);[print(m) for m in re.findall(r"(分布式训练 / Infra) (\d+ 个知识点 · \d+ 题|待补充)",t)]'`
Expected：`('分布式训练 / Infra', '7 个知识点 · 39 题')`。

Run: `command grep -n "缩小\|少了*[ 0-9.]*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少\|乘以\|单作者\|省了*[ 0-9.]*倍\|慢了*[ 0-9.]*倍" src/content/topics/distributed/expert-parallel.mdx solutions/distributed/expert_parallel.py solutions/distributed/test_expert_parallel.py tests/e2e/expert-parallel.spec.ts`
Expected：没有输出。

Run: `command grep -n '@step:[0-9]* .*：' solutions/distributed/expert_parallel.py`
Expected：没有输出。

本页按 id 引用的论文都在 `papers` 里，`papers` 里的每一篇正文都引到了，2026 年 6 月以后的 id 只出现在答案里：

```bash
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))))' src/content/topics/distributed/expert-parallel.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' src/content/topics/distributed/expert-parallel.mdx
```

Expected：`expert-parallel.mdx [] []`，第二行 `[]`。

每句话最多一个全角冒号：

Run: `python3 .superpowers/sdd/10c-logs/colons.py src/content/topics/distributed/expert-parallel.mdx solutions/distributed/expert_parallel.py solutions/distributed/test_expert_parallel.py tests/e2e/expert-parallel.spec.ts`
Expected：没有输出。

页面里的全大写缩写都登记过（`EP` 早就登记了，本任务只改它的说明和详解页；NCCL EP 的章节号 `§IV-B`、`§III-F1`、`§III-B` 写在反引号里，罗马数字不当缩写查）：

Run: `python3 -I .superpowers/sdd/15b-logs/scripts/abbrmdx.py src/data/glossary.ts src/content/topics/distributed/expert-parallel.mdx src/content/topics/architectures/moe-basics.mdx src/content/topics/architectures/moe-load-balancing.mdx src/content/topics/inference/moe-inference.mdx src/content/topics/distributed/collectives-ddp.mdx src/content/topics/distributed/activation-recompute.mdx src/content/topics/distributed/zero-fsdp.mdx src/content/topics/distributed/context-parallel.mdx`
Expected：每个文件后面都是 `[]`。

- [ ] **Step 12: 量公式、代码块和图**

起预览：`npx astro preview --port 4399 --host 127.0.0.1`（用 `lsof -nP -t -iTCP:4399 -sTCP:LISTEN` 找到监听的 PID，`ps -o command= -p <PID>` 确认是本仓库的 `astro preview`）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs distributed/expert-parallel/ architectures/moe-basics/ architectures/moe-load-balancing/ inference/moe-inference/ distributed/collectives-ddp/ distributed/activation-recompute/ distributed/zero-fsdp/; done`
Expected：两种配色一样。本页 `tables=[] displays=1 cut=0 minDisplaySlack=594 pageOverflow=0`，390 下 `pageOverflow=0 scrollingDisplays=0`；moe-basics（`displays=2 minDisplaySlack=488`）、moe-load-balancing（`displays=6 minDisplaySlack=500`）、moe-inference（`displays=6 minDisplaySlack=546`）、collectives-ddp（`displays=4 minDisplaySlack=431`）、activation-recompute（`displays=7 minDisplaySlack=422`）在 390 下都是 `scrollingDisplays=0`，zero-fsdp（`slack":117`、`minDisplaySlack=217`，390 下原有的那一行 `\underbrace` 滚动 195px）和以前一样：这几页只多了一句话，不动式子。本页「推导」唯一的式子只写 $k\cdot\frac{G-1}{G}\cdot h$ 个元素，说明的话放在式子外面（规划时第一版把整句话写进 `\text{}`，390 下多出 347px）。

Run: `ORIGIN=http://127.0.0.1:4399/ ALL=1 node .superpowers/sdd/15b-logs/scripts/slack390all.mjs distributed/expert-parallel/`
Expected：`displays=1 min390=184`，没有 `LOW` 行。

Run: `ORIGIN=http://127.0.0.1:4399/ STEPS=7 node .superpowers/sdd/15b-logs/scripts/svgfit.mjs figure.viz-stepper distributed/expert-parallel/`
Expected：1280 和 390 下 7 步都没有出画板、压在一起的字（每一步格子里的字不出格子，由 spec 的 `stray` 查）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/15b-logs/scripts/acwide.mjs distributed/expert-parallel/`
Expected：一个代码框，`"cw": 758`、`"sw": 758`（1280 下不滚动），`"wide": []`；最长的一行是 `ys[es == e] = ffn(experts[g * epg:(g + 1) * epg][e - g * epg], xs[es == e])`，735px。显示的代码每行不超过 90 个字符（反向里四行原来超过 90 的拆成了两行）。390 下代码框在自己的框里滚动（691px 的内容放在 348px 的框里），不算问题（D62）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/15b-logs/scripts/inlinew.mjs distributed/expert-parallel/ architectures/moe-basics/ architectures/moe-load-balancing/ inference/moe-inference/ distributed/collectives-ddp/ distributed/activation-recompute/ distributed/zero-fsdp/`
Expected：390 下展开全部答案，七页都是 `overflowing=0`。本页 112 个行内式子，最宽的 278px（计算题的 $4\times112896 = 451584$），框 280px。

量完按 PID 停掉预览，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 人工看一遍**

1280 和 390、亮色和暗色各看一遍：上面是四张卡的 token，每个 token 两格（GPU 0 灰、GPU 1 主色、GPU 2 绿、GPU 3 紫），expert 就在本卡上的格子是虚线框（8 份）。第 ② 步每张卡按目的卡排成连续的段（GPU 0 2 / 4 / 1 / 1，依此类推）；第 ③ 步的矩阵行是发、列是收，行的合计都是 8，列的合计 6 / 14 / 5 / 7，对角线 8 份、过网络 24 份、336 KiB；第 ④ 步 e2 的柱有 9 份，GPU 1 共 14 份、是平均的 1.75 倍，虚线是容量 4；第 ⑤ 步的矩阵是转置、按行着色；第 ⑥ 步出现输出的一行，t0 的门权重 0.731、0.269；第 ⑦ 步的矩阵和第 ③ 步一样，读数是一层一步 4 次、96 份、1344 KiB、每个 token 84 KiB。指着格子、段、矩阵的格子、柱、输出（每个格子都指得到），同一组描 2px 的高亮色、读数那一行有底色、代码里挂了同一个 key 的一到两行亮起来，别的组变淡；指着读数行或代码的一行，图里那一组亮起来。390 下图不出框、字不出格子，读数不出框；「推导」的式子在 390 下不滚动。moe-basics、moe-load-balancing、moe-inference、collectives-ddp 指过来的四句各读一遍，术语表的 `EP` 点开指向本页，pipeline-parallel、context-parallel 的「相关」里有本页。

- [ ] **Step 14: 提交**

```bash
git add solutions/distributed/expert_parallel.py solutions/distributed/test_expert_parallel.py src/content/topics/distributed/expert-parallel.mdx tests/e2e/expert-parallel.spec.ts src/data/glossary.ts src/content/topics/architectures/moe-basics.mdx src/content/topics/architectures/moe-load-balancing.mdx src/content/topics/inference/moe-inference.mdx src/content/topics/distributed/collectives-ddp.mdx src/content/topics/distributed/activation-recompute.mdx src/content/topics/distributed/zero-fsdp.mdx src/content/topics/distributed/pipeline-parallel.mdx src/content/topics/distributed/context-parallel.mdx tests/e2e/moe-inference.spec.ts tests/e2e/collectives-ddp.spec.ts tests/e2e/zero-fsdp.spec.ts tests/e2e/context-parallel.spec.ts tests/e2e/pipeline-parallel.spec.ts README.md
git commit -m "feat: expert-parallel topic, the seventh page of the distributed module, with expert parallelism as GShard 2006.16668 v1 places it (each of G GPUs holding E/G experts, the other layers replicated, figure 3; the top-2 gates renormalised over the chosen two; groups queueing on their own, §2.2), the forward's five steps (permute by destination GPU, the dispatch all-to-all, each GPU computing only its own experts, the combine all-to-all back along the same path, unpermute and the gate-weighted sum; 2504.14960 v3 §3.1.2's token dispatching, expert computation and token restore, All-to-All-V in §3.3, MoE Parallel Folding's separate attention and MoE mappings sharing only the pipeline degree and the Expert-DP group in §3.2, dropping by full sequence or sub-sequence with the latter the default), the backward's two all-to-alls in the opposite directions (an all-to-all is a permutation, its gradient the transposed one, four a layer a step as 2412.19437 v2's figure 4 lists DISPATCH(F), DISPATCH(B), COMBINE(F) and COMBINE(B), 2603.13606 v3 §III-F1's training pseudocode dispatching first in the backward too, torch 2.12.0 and 2.15.0's autograd all_to_all_single swapping its split sizes), the bytes per token per layer per step computed here (k(G − 1)/G copies of h elements an all-to-all when experts are uniform; DeepSeek-V3's h = 7168, k = 8 and 64-way EP over 8 nodes give 112896 bytes an all-to-all and 451584 bytes, 441 KiB, a step in BF16; 2603.13606 v3 §IV-B's FP8 copy of 7168 bytes plus 224 bytes of scales, 58212 bytes an all-to-all, 0.516 of BF16, and 342216 bytes, 334 KiB, 75.8% of all-BF16 with the forward and backward dispatch in FP8 and both combines in BF16, the page's reading of §3.3.3; at most 4 copies and 29568 bytes a token over InfiniBand with §3.2.2's node limit; moe-inference's forward-only formula at 225792 bytes, doubled for training), DeepSeek-V3's training setup (2048 H800s, 16-way PP, 64-way EP over 8 nodes, ZeRO-1 DP, no TP, computation to communication about 1:1, DualPipe, 20 SMs of 132, NVLink 160 GB/s about 3.2 times InfiniBand's 50 GB/s, no token dropped, §2.1.2, §3.1, §3.2, §3.5.1), DeepSeek's DeepEP described only through 2603.13606 v3 (NVSHMEM and IBGDA, two modes with their own Python interfaces) and NCCL EP's low-latency numbers (dispatch no slower than DeepEP on 2 to 8 H100 nodes and about 4% slower on one, combine 5% to 12% slower on 1 to 4 nodes and level on 8, 7% to 10% lower throughput than DeepEP for Qwen3-30B-A3B on vLLM 0.10, the high-throughput mode not yet measured, the interface experimental), and six 2026 papers only in follow-ups (2606.04101 v3, 2608.28511, 2609.35481, 2610.00671, 2610.05744, 2610.09372); a notation paragraph defining G, E, k, e, h, s, b, sb, C and cf and naming moe-basics' d and T, moe-inference's d, B and f, moe-load-balancing's N, moe-fine-grained-shared's N and K, activation-recompute's k, zero-fsdp's k, collectives-ddp's k, E_i and N, context-parallel's k, attention-variants' G, GShard's G and C, glu-ffn's h and params-flops' d; EpA2aStepper in the figure section with a warning callout that the router scores are hypothetical, the figure-anchored compare question (32 copies, the send rows 2 / 4 / 1 / 1, 2 / 3 / 1 / 2, 1 / 4 / 1 / 2, 1 / 3 / 2 / 2, 8 local and 24 on the wire at 14 KiB, 336 KiB, GPU 1 receiving 11 against a mean of 6 and computing 14, 1.75 times the mean, the capacity 4 with 6 over it and the dropped copies named one by one, 19 on the wire after dropping, t0's 0.437 and 0.161 renormalised to 0.731 and 0.269, 96 copies, 1344 KiB and 84 KiB a token a step), and a NumPy solution route_topk, capacity_keep, permute, all_to_all, ep_moe_forward and ep_moe_backward over simulated GPUs tested on k = 1, 2, 3, 8 and ties, the placement and the send matrix against a direct count, the block transpose and its adjoint, the forward equal bit for bit to the unsplit layer on integer data for 1, 2, 4 and 8 GPUs with E = 4, 8, 16 and k = 1, 2, 4, 8, without dropping and at capacity factors 0.5, 1 and 1.25 (float data within 1e-13), the capacity rule's drops in the figure, the backward against torch autograd in float64 for 1, 2, 4 and 8 GPUs (measured 7.1e-15) with the four all-to-alls' matrices in order, torch's all_to_all_single read only through inspect, the calc answer's numbers and moe-inference's a2a_bytes_per_token loaded by file path, the 手撕 answer's code run against the unsplit layer, the guards on both sides, unchanged inputs, _js against literal strings and the figure twins equal to src/lib/ep-a2a.ts and its unit test's 32 readouts (77 mutations killed on both Pythons), and E2E walking the seven steps with their titles, aria-labels, cells, matrices and readout rows, every cell taking the pointer through its own hit rect at 1280 and 390, pointing at every kind of cell in both themes with a 2px --link-hl stroke, clear hit rects with stroke-width 0 and a second tap turning it off, the readout rows and code lines lighting their groups, no stray labels at any step, the code and the five questions, every number in the answers item by item, the prose, the callout, the notation, the overview and the test paragraph, and the window papers only in follow-ups (38 E2E mutations killed); the glossary's EP points here and says the backward does two more, moe-basics, moe-load-balancing, moe-inference and collectives-ddp point here, moe-load-balancing, moe-inference, collectives-ddp, pipeline-parallel and context-parallel list it as related, collectives-ddp, activation-recompute, zero-fsdp and context-parallel name this page's E and k in their notation, the module page lists seven pages and the home tile reads 7 topics and 39 questions (the pin moves from context-parallel's spec), README lists the keys and the solution (Vitest 154 files / 1573, pytest 1550 on torch 2.12.0 and 2.15.0, 143 pages)"
```

---

## 依赖已有页面的原文

本计划一共 67 处「原文 / 改成」。下面 43 条原文在本计划开始以前就在分支上（重放的基线 `71f69b1`）；其中 README 的三条被几个任务各用一次：第 1 条（`AbsPosExplorer` 的开头，Task 1、3、5 依次在它前面插本任务的图）、第 16 条（`alignment-rl/ppo_dpo_grpo.py` 那一条，Task 2、4、6 依次在它前面插本任务的解法）、第 28 条（ppo-dpo-grpo 的 key 的长锚，Task 4、6 依次在它前面插本任务的 key）。都是插在锚点前面，锚点的字不变，后面的任务照样找得到；别的 40 条各用一次。另外 19 处「原文」锚在本计划前面的任务写的行上，由前面的任务保证，不在下面的清单里：

- **Task 4 的 10 处：** glossary 里 Task 2 登记的 `PP` 一条的结尾（`topic: 'pipeline-parallel',` 和 `},` 两行，`CP` 接在后面）；Task 2 加在 zero-fsdp「记号」里的那一句的末尾（「本页的 $N$ 在那一页记作 $N_{\text{DP}}$。」）和 zero-fsdp 的 spec 里那一行的末尾（`'K', 's', 'N', 'N_{\\text{DP}}']`）；Task 2 加在 collectives-ddp「记号」里的那一句的末尾（「$M_B$、$M_W$ 是为它们存的激活。」）和 activation-recompute「记号」里的那一句的末尾（「全局 batch 的大小记作 $B$。」）；Task 2 新建的 pipeline-parallel 页面的「记号」最后一句和 `related`，它的 spec 的最后一个测试的名字、`related` 的断言和首页卡片的三行。
- **Task 6 的 9 处：** Task 4 改过的 pipeline-parallel 的 `related`、它的 spec 的测试名和 `related` 的断言；Task 4 新建的 context-parallel 页面的 `related` 和「记号」里讲 pipeline-parallel 的那一句（「那一页的 $c$ 是 chunk 的序号，$r$ 是级的序号。」），它的 spec 的测试名的开头、`related` 的断言和首页卡片的三行；Task 5 写的 README 里 `EpA2aStepper` 那一条的最后一句（「数据和几何在 `src/lib/ep-a2a.ts`。」）。

改到的已有页面（activation-recompute、collectives-ddp、tensor-parallel、zero-fsdp、flash-attention、rope、moe-basics、moe-load-balancing、moe-inference）都是 `reviewed: false`，本计划不改它们的 `reviewed` 和 `updated`；`reviewed: true` 的页一个都不改。各条原文是谁写的（`git blame 71f69b1`，规划时只读地查过）：

- **15a**：collectives-ddp 第一版（`4a8c354`）的第 6、35 条；tensor-parallel 那一版（`9be428b`）写的 glossary 的 `SP`（第 2、17 条）、tensor-parallel 的 spec 钉 `SP` 的一行（第 18 条）和 collectives-ddp 的 `related`、spec 的 `related` 断言（第 36、43 条）；activation-recompute 那一版（`ce2fb67`）写的第 3、5、10–13 条（activation-recompute 和它的 spec）、第 19、20、22 条（tensor-parallel 的 `related`、「直觉」最后一句和 spec 的 `related` 断言）和第 25、26 条（flash-attention 的 `related` 和 spec 的个数）；D298、D299 的 `b8c68f1` 改过的第 15、28 条（README 的联动 key）和第 41 条（zero-fsdp 的 spec）；D300 的 `71f69b1` 改过的第 4、7、8、9、21、37、38、39 条（四页的「记号」）、第 14、40 条（zero-fsdp 的 spec 里「记号」的公式）和第 16 条（README 的解法清单）。
- **更早的计划**：README 的 `AbsPosExplorer`（第 1 条，13b 的 `cc6d76b`）；rope 的括号（第 27 条，rope 升级时的 `b89b295`）；flash-attention 的合并一段和「记号」（第 23、24 条，flash-attention 第一版 `e391c69`）；moe-inference 那一版（`2cb86a2`）写的 glossary 的 `EP`（第 29 条）、moe-inference 的两处和它的 spec（第 33、34、42 条）；moe-basics 的「通信」一项（第 30 条，`0e18def`）；moe-load-balancing 的「等最忙的」一项（第 31 条，`bc92172`）和 `related`（第 32 条，training-stability 那一版 `67b15fa` 最后改这一行）。

规划结束时用只读的 `git show 71f69b1:<文件>` 在真仓库上逐条跑过，43 条都打印 `1`。开始前在本分支上再跑一遍，每行都应该打印 `1`；有不是 `1` 的，按那一条的「找不到时」处理，处理完在那个任务的提交说明里不用另写。下面「同 `related` 的通则」是：这一行变了时，在现有的列表末尾加上本页，别的不动；加完超过 8 个时停下来问控制方。

1. Task 1、3、5，`README.md`，图组件清单里 `AbsPosExplorer` 那一条的开头：前面插本任务的图（Task 1 的 `PipelineExplorer`、Task 3 的 `RingAttnStepper`、Task 5 的 `EpA2aStepper`，依次排在 15a 的 `ActMemExplorer` 后面）。找不到时：在同一个清单里找到 `ActMemExplorer` 那一条（Task 3、5 找前一个任务加的那一条），把新条目接在它后面，别的条目不动；两条都找不到时停下来问控制方。
2. Task 2，`src/data/glossary.ts`，`SP` 一条的结尾和下一条 `BF16` 的开头：中间登记 `PP`。找不到时：找到 `term: 'SP'` 那一条，把「改成」里的 `PP` 一条接在它的 `},` 后面；已经有 `term: 'PP'` 时只把它的 `topic` 改成 `pipeline-parallel`。
3. Task 2，`src/content/topics/distributed/activation-recompute.mdx`，「推导」里「**流水线。**」那一段的最后一句（「交错的调度要存 $L(1 + (p - 1)/(pm))$ 层的量（§4.2.3）。」）：后面接一句指向 pipeline-parallel。找不到时：在这一段里找讲交错调度存几层的那一句，把「改成」里新加的一句接在段末；找不到这一段时停下来问控制方。Task 2 的 spec 钉着新加的那一句。
4. Task 2，`src/content/topics/distributed/activation-recompute.mdx`，「记号」里讲附录 A 的 $B$ 的那一句（以「$B$ 约掉了）。」结尾）：后面接一句，说 pipeline-parallel 把 $v$、$m$、$B$ 记作什么。找不到时：把「改成」里新加的一句接在「记号」一段的末尾（「本页读的论文版本是」那一句前面）；找不到「记号」一段时停下来问控制方。Task 2 的 spec 钉着新加的那一句。
5. Task 2，`src/content/topics/distributed/activation-recompute.mdx`，`related` 的末尾加 `pipeline-parallel`（共 5 个）。找不到时：这一行变了：在现有的列表末尾加上 `pipeline-parallel`，别的不动；加完超过 8 个时停下来问控制方。
6. Task 2，`src/content/topics/distributed/collectives-ddp.mdx`，`coll-primitives` 答案「把模型切开」一条里的「（流水线并行，本页不讲）」：换成指向 pipeline-parallel。找不到时：在这道题里找「流水线并行」那几个字，把后面的括号换成「改成」的括号；找不到时停下来问控制方。Task 2 的 spec 钉着新的括号。
7. Task 2，`src/content/topics/distributed/collectives-ddp.mdx`，「记号」里讲 activation-recompute 的字母那一句（以「$g(n)$ 是递归分段时的显存。」结尾）：后面接一句，说 pipeline-parallel 的 $p$、$r$、$s$、$m$、$T_F$、$T_B$、$T_W$、$M_B$、$M_W$。找不到时：把「改成」里新加的一句接在「记号」一段的末尾；找不到「记号」一段时停下来问控制方。Task 2 的 spec 钉着它。
8. Task 2，`src/content/topics/distributed/tensor-parallel.mdx`，「记号」里交叉熵的 $z_j$、$y$、$m$ 那一句：句号换成分号，接上 pipeline-parallel 的 $m$、$B$、$p$。找不到时：在「记号」里找讲交叉熵的 $m$ 的那一句，把「改成」里分号后面的半句接在它后面；找不到时停下来问控制方。Task 2 的 spec 钉着它。
9. Task 2，`src/content/topics/distributed/zero-fsdp.mdx`，「记号」里讲 activation-recompute 的字母那一句（以「$K$ 是 attention 的键。」结尾）：后面接一句，说 pipeline-parallel 的 $s$ 和 $N_{\text{DP}}$。找不到时：把「改成」里新加的一句接在「记号」一段的末尾；找不到「记号」一段时停下来问控制方。Task 2 的 spec 钉着它，Task 4、6 的「原文」接在它后面。
10. Task 2，`tests/e2e/activation-recompute.spec.ts`，讲 related 的那个测试的名字：加上 pipeline-parallel，「three of them point here」改成「four」。找不到时：在这个 spec 里找讲 related 的那个测试，测试名照现在列它为相关、指过来的页数各加一。
11. Task 2，`tests/e2e/activation-recompute.spec.ts`，钉的 `related` 加上 `pipeline-parallel`。找不到时：照 activation-recompute 的 MDX 现在的 `related` 写断言（顺序和 MDX 一样）。
12. Task 2，`tests/e2e/activation-recompute.spec.ts`，列它为相关、指过来的页的列表的最后一项（flash-attention）：后面加 pipeline-parallel 一项。找不到时：在这个列表的末尾（`] as const;` 前面）加上「改成」里新加的一项。
13. Task 2，`tests/e2e/activation-recompute.spec.ts`，首页卡片的钉子（「4 个知识点 · 23 题」那三行）：删掉，交给 pipeline-parallel 的 spec（`5 道面试题 · 含手撕` 那一行留着）。找不到时：在这个 spec 里找 `a[data-module="distributed"]` 那一行，连同它前面的注释和 `page.goto('')` 一起删掉；找不到时不删（pipeline-parallel 的 spec 照样钉新的数）。
14. Task 2，`tests/e2e/zero-fsdp.spec.ts`，「记号」的公式按出现的顺序（`note.locator(ANN)` 那一行）的末尾：加上 pipeline-parallel 那一句的 $s$、$N$、$N_{\text{DP}}$。找不到时：在这个 spec 里找 `note.locator(ANN)` 那一行，在列表末尾加上 `'s', 'N', 'N_{\\text{DP}}'`；Task 4 的「原文」是加完以后的末尾。
15. Task 2，`README.md`，「联动高亮」那一条里 ppo-dpo-grpo 的 key 的开头（前面是 activation-recompute 的 key）：前面插 pipeline-parallel 的 key。找不到时：在同一个清单里找到 activation-recompute 的 key，把新的一段接在它后面，别的不动。
16. Task 2、4、6，`README.md`，手撕代码清单里 `alignment-rl/ppo_dpo_grpo.py` 那一条（连同前面的「、」）：前面插本任务的解法（Task 2 的 `distributed/pipeline_schedules.py`、Task 4 的 `distributed/context_parallel.py`、Task 6 的 `distributed/expert_parallel.py`，依次排在 `distributed/activation_recompute.py` 后面）。找不到时：在同一个清单里找到 `distributed/activation_recompute.py` 那一条（Task 4、6 找前一个任务加的那一条），把新条目接在它后面。
17. Task 4，`src/data/glossary.ts`，`SP` 一条的 `desc` 的最后一句：照 2309.14509 v2 的 §1 和图 2 改写。找不到时：找到 `term: 'SP'` 那一条，把 `desc` 里讲 DeepSpeed Ulysses 的那一句换成「改成」的一句；没有这一句时把它接在 `desc` 的末尾。tensor-parallel 的 spec 跟着改（下一条）。
18. Task 4，`tests/e2e/tensor-parallel.spec.ts`，钉 `SP` 的 `desc` 最后一句的那一行：跟着改。找不到时：在这个 spec 里找 `#gl-sp` 的断言里讲 DeepSpeed Ulysses 的那一行，换成「改成」的一行；没有这一行时加上它。
19. Task 4，`src/content/topics/distributed/tensor-parallel.mdx`，`related` 的末尾加 `context-parallel`（共 4 个）。找不到时：同 `related` 的通则：在现有的列表末尾加上，别的不动；加完超过 8 个时停下来问控制方。
20. Task 4，`src/content/topics/distributed/tensor-parallel.mdx`，「直觉」最后一段（指向别的页的那一段）的最后一句：后面接一句，attention 按序列切指向 context-parallel。找不到时：把「改成」里新加的一句接在「直觉」一节最后一段的末尾；找不到时停下来问控制方。Task 4 的 spec 钉着新加的那一句。
21. Task 4，`src/content/topics/distributed/tensor-parallel.mdx`，「记号」里 $V$ 的定义（只锚在「$V$ 是词表的大小」这几个字上）：后面加括号，说 context-parallel 的 $V$ 和 $j$。找不到时：在「记号」里找 $V$ 的定义，把「改成」里的括号接在它后面；找不到时停下来问控制方。Task 4 的 spec 钉着它。
22. Task 4，`tests/e2e/tensor-parallel.spec.ts`，钉的 `related` 加上 `context-parallel`。找不到时：照 tensor-parallel 的 MDX 现在的 `related` 写断言（顺序和 MDX 一样）。
23. Task 4，`src/content/topics/inference/flash-attention.mdx`，「推导」里 split-KV 合并那一段（FlashInfer 的 attention state）的最后一句：后面接一句指向 context-parallel。找不到时：在「推导」里找 $\oplus$ 合并的那一段，把「改成」里新加的一句接在段末；找不到时停下来问控制方。Task 4 的 spec 钉着它。
24. Task 4，`src/content/topics/inference/flash-attention.mdx`，「记号」一段的最后两句：后面接一句，说 context-parallel 的 $N$ 是卡数。找不到时：把「改成」里新加的一句接在「记号」一段的末尾；找不到「记号」一段时停下来问控制方。Task 4 的 spec 钉着它。
25. Task 4，`src/content/topics/inference/flash-attention.mdx`，逐行列出的 `related` 的最后一项（`  - activation-recompute`，下一行是 `papers:`）：后面加 `  - context-parallel`。找不到时：在 `related:` 下逐行列出的最后一项后面加一行。
26. Task 4，`tests/e2e/flash-attention.spec.ts`，钉 `related` 个数的那一行：4 改成 5。找不到时：照 flash-attention 的 MDX 现在的 `related` 的个数写；context-parallel 的链接由 Task 4 的 spec 核对。
27. Task 4，`src/content/topics/position-encoding/rope.mdx`，`rope-long-context-plan` 第 2 条里的「按序列切分的并行（context parallel）」：括号里指向 context-parallel（「以后讲长上下文的模块会展开」不动）。找不到时：在这道题里找「context parallel」，把「改成」里括号里加的半句接在它后面；找不到时停下来问控制方。Task 4 的 spec 钉着它。
28. Task 4、6，`README.md`，「联动高亮」那一条里 ppo-dpo-grpo 的 key 的开头，锚得长一些（连同后面的 `reference`、`reward`、`value` 和「（四个模型）」）：Task 4 的 context-parallel、Task 6 的 expert-parallel 的 key 插在它前面。找不到时：同上一条：在同一个清单里找到前一个任务加的那一段，把新的一段接在它后面，别的不动。
29. Task 6，`src/data/glossary.ts`，`EP` 一条的 `desc` 和 `topic`：`desc` 补上前向、反向各几次 all-to-all，`topic` 改到 expert-parallel。找不到时：找到 `term: 'EP'` 那一条，只把它的 `topic` 换成 `expert-parallel`，再照「改成」改 `desc`；找不到这一条时停下来问控制方。
30. Task 6，`src/content/topics/architectures/moe-basics.mdx`，`moe-basics-tradeoffs` 的「**通信**」一项的最后：另起一句指向 expert-parallel。找不到时：在这道题里找「**通信**」那一项，把「改成」里新加的一句接在它的末尾；找不到时停下来问控制方。Task 6 的 spec 钉着它。
31. Task 6，`src/content/topics/architectures/moe-load-balancing.mdx`，`moe-lb-why` 的「**等最忙的**」一项的最后：另起一句指向 expert-parallel。找不到时：在这道题里找「等最忙的」那一项，把「改成」里新加的一句接在它的末尾；找不到时停下来问控制方。Task 6 的 spec 钉着它。
32. Task 6，`src/content/topics/architectures/moe-load-balancing.mdx`，`related` 的末尾加 `expert-parallel`（共 5 个）。找不到时：同 `related` 的通则。
33. Task 6，`src/content/topics/inference/moe-inference.mdx`，`moe-inf-wide-ep` 里训练时 64 路专家并行那一句的最后：指向 expert-parallel。找不到时：在这道题里找「64 路专家并行」那一句，把「改成」里新加的半句接在它后面；找不到时停下来问控制方。Task 6 的 spec 钉着它。
34. Task 6，`src/content/topics/inference/moe-inference.mdx`，`related` 的末尾加 `expert-parallel`（共 4 个）。找不到时：同 `related` 的通则。
35. Task 6，`src/content/topics/distributed/collectives-ddp.mdx`，`coll-primitives`「谁用哪种」里混合专家模型用 all-to-all 的那一句：后面指向 expert-parallel。找不到时：在这道题里找「all-to-all」那一句，把「改成」里新加的半句接在它后面；找不到时停下来问控制方。Task 6 的 spec 钉着它。
36. Task 6，`src/content/topics/distributed/collectives-ddp.mdx`，`related` 的末尾加 `expert-parallel`（共 4 个）。找不到时：同 `related` 的通则。
37. Task 6，`src/content/topics/distributed/collectives-ddp.mdx`，「记号」里 $R_i$、$S_i$、$E_i$ 那一句：后面说 expert-parallel 的 $E$、$k$。找不到时：在「记号」里找 $E_i$ 的定义，把「改成」里新加的半句接在它后面；找不到时停下来问控制方。Task 6 的 spec 钉着它。
38. Task 6，`src/content/topics/distributed/activation-recompute.mdx`，「记号」里 1604.06174 的 $n$、$k$ 那一句：后面说 expert-parallel 的 $k$。找不到时：在「记号」里找讲分段数 $k$ 的那一句，把「改成」里新加的半句接在它后面；找不到时停下来问控制方。Task 6 的 spec 钉着它。
39. Task 6，`src/content/topics/distributed/zero-fsdp.mdx`，「记号」里 `reshard_after_forward` 的 $k$ 那一句：后面说 expert-parallel 的 $k$。找不到时：在「记号」里找 `reshard_after_forward` 的 $k$，把「改成」里新加的半句接在它后面；找不到时停下来问控制方。zero-fsdp 的 spec 跟着改（下两条）。
40. Task 6，`tests/e2e/zero-fsdp.spec.ts`，「记号」的公式按出现的顺序：reshard 的 $k$ 后面多一个 $k$。找不到时：在这个 spec 里找 `note.locator(ANN)` 那一行，在 `'O(\\sqrt n)'` 前面的 `'k'` 后面再加一个 `'k'`。
41. Task 6，`tests/e2e/zero-fsdp.spec.ts`，「记号」的定义按出现的顺序：多一条 expert-parallel 的 $k$。找不到时：在这个 spec 里找 `'是 forward 以后重新切到的小组的卡数'`，把「改成」里新加的一项接在它后面。
42. Task 6，`tests/e2e/moe-inference.spec.ts`，讲 `EP` 和 related 的那个测试：`EP` 改指 expert-parallel，related 多一页。找不到时：在这个 spec 里找 `#gl-ep` 的那个测试：`.gl-pop__link` 的断言改成链接以 `distributed/expert-parallel/` 结尾，`others` 列表的末尾加上 `distributed/expert-parallel`，测试名照「改成」；找不到这个测试时停下来问控制方。
43. Task 6，`tests/e2e/collectives-ddp.spec.ts`，钉的 `related` 加上 `expert-parallel`。找不到时：照 collectives-ddp 的 MDX 现在的 `related` 写断言（顺序和 MDX 一样）。

检查命令（在仓库根目录跑，每行都应该打印 `1`，顺序和上面的编号一样）：

```bash
command grep -cF '  - `AbsPosExplorer`（absolute-position 的 Explorable，' README.md
python3 -c 'print(open("src/data/glossary.ts", encoding="utf-8").read().count("      topic: \x27tensor-parallel\x27,\n    },\n    {\n      term: \x27BF16\x27,"))'
command grep -cF '交错的调度要存 $L(1 + (p - 1)/(pm))$ 层的量（§4.2.3）。' src/content/topics/distributed/activation-recompute.mdx
command grep -cF '（本页只用这些式子的比值，$B$ 约掉了）。' src/content/topics/distributed/activation-recompute.mdx
command grep -cF 'related: [zero-fsdp, tensor-parallel, mlp-backprop, flash-attention]' src/content/topics/distributed/activation-recompute.mdx
command grep -cF '传的是段之间的激活（流水线并行，本页不讲）。' src/content/topics/distributed/collectives-ddp.mdx
command grep -cF '$p$ 是流水线的级数，$a$ 也是 head 数，$g(n)$ 是递归分段时的显存。' src/content/topics/distributed/collectives-ddp.mdx
command grep -cF '$z_j$ 是一个位置上第 $j$ 个词的 logit，$y$ 是目标词的 id，$m$ 是这个位置所有 logit 的最大值。' src/content/topics/distributed/tensor-parallel.mdx
command grep -cF '$k$ 是分成的段数，$K$ 是 attention 的键。' src/content/topics/distributed/zero-fsdp.mdx
python3 -c 'print(open("tests/e2e/activation-recompute.spec.ts", encoding="utf-8").read().count("test(\x27zero-fsdp, tensor-parallel, mlp-backprop and flash-attention list it as related both ways, three of them point here, and it is the fourth page of the module\x27, async ({ page }) => {"))'
python3 -c 'print(open("tests/e2e/activation-recompute.spec.ts", encoding="utf-8").read().count("  expect(related).toEqual([\x27zero-fsdp\x27, \x27tensor-parallel\x27, \x27mlp-backprop\x27, \x27flash-attention\x27]);"))'
python3 -c 'print(open("tests/e2e/activation-recompute.spec.ts", encoding="utf-8").read().count("    [\x27inference/flash-attention/\x27, null, \x27\x27],\n  ] as const;"))'
python3 -c 'print(open("tests/e2e/activation-recompute.spec.ts", encoding="utf-8").read().count("  await expect(page.locator(\x27article[data-topic=\"activation-recompute\"]\x27)).toContainText(\x275 道面试题 · 含手撕\x27);\n  // 首页的「分布式训练 / Infra」卡片：4 个知识点、6 + 6 + 6 + 5 = 23 道题\n  await page.goto(\x27\x27);\n  await expect(page.locator(\x27a[data-module=\"distributed\"]\x27)).toContainText(\x274 个知识点 · 23 题\x27);\n});"))'
python3 -c 'print(open("tests/e2e/zero-fsdp.spec.ts", encoding="utf-8").read().count("\x27n = sb\x27, \x27s\x27, \x27k\x27, \x27K\x27]"))'
command grep -cF '；ppo-dpo-grpo 的 `policy`' README.md
command grep -cF '、`alignment-rl/ppo_dpo_grpo.py`（DPO loss 和 GRPO，PyTorch）' README.md
command grep -cF 'DeepSpeed Ulysses 的论文（2309.14509）在摘要里把自己算作序列并行。' src/data/glossary.ts
python3 -c 'print(open("tests/e2e/tensor-parallel.spec.ts", encoding="utf-8").read().count("  await expect(page.locator(\x27#gl-sp\x27)).toContainText(\x27DeepSpeed Ulysses 的论文（2309.14509）在摘要里把自己算作序列并行。\x27);"))'
command grep -cF 'related: [collectives-ddp, activation-recompute, rl-frameworks]' src/content/topics/distributed/tensor-parallel.mdx
command grep -cF '张量并行以外怎样再省激活（选择性重算、整层重算和 offload），见「激活显存与重计算：每层激活的账、选择性重算与 offload」那一页。' src/content/topics/distributed/tensor-parallel.mdx
command grep -cF '$V$ 是词表的大小' src/content/topics/distributed/tensor-parallel.mdx
python3 -c 'print(open("tests/e2e/tensor-parallel.spec.ts", encoding="utf-8").read().count("  expect(related).toEqual([\x27collectives-ddp\x27, \x27activation-recompute\x27, \x27rl-frameworks\x27]);"))'
command grep -cF '$\oplus$ 满足结合律和交换律，几段可以按任意顺序、任意分组合并。' src/content/topics/inference/flash-attention.mdx
command grep -cF 'K、V 切成 $T_c = \lceil N / B_c \rceil$ 块。HBM 读写按「数」计。' src/content/topics/inference/flash-attention.mdx
command grep -cF '  - activation-recompute' src/content/topics/inference/flash-attention.mdx
python3 -c 'print(open("tests/e2e/flash-attention.spec.ts", encoding="utf-8").read().count("  await expect(page.locator(\x27#related a\x27)).toHaveCount(4);"))'
command grep -cF '按序列切分的并行（context parallel）' src/content/topics/position-encoding/rope.mdx
command grep -cF '；ppo-dpo-grpo 的 `policy`、`reference`、`reward`、`value`（四个模型）' README.md
python3 -c 'print(open("src/data/glossary.ts", encoding="utf-8").read().count("      desc: \x27把一层 MoE 的 expert 分到多张卡上，每张卡只放其中几个；每个 MoE 层前后各做一次 all-to-all，把 token 送到它选的 expert 所在的卡，再把结果收回来。\x27,\n      topic: \x27moe-inference\x27,"))'
command grep -cF '      2. **通信**：expert 分在不同的卡上（专家并行），每个 MoE 层前后各一次 all-to-all，把 token 送到它的 expert、再收回来。' src/content/topics/architectures/moe-basics.mdx
command grep -cF '      - **等最忙的**：不丢 token 时，专家并行把 expert 放在不同的卡上，最忙的那张卡决定这一层要算多久。' src/content/topics/architectures/moe-load-balancing.mdx
command grep -cF 'related: [moe-basics, moe-fine-grained-shared, moe-inference, training-stability]' src/content/topics/architectures/moe-load-balancing.mdx
command grep -cF '      - 训练时是 64 路专家并行、跨 8 个节点（§3.2），和推理时的 32 路、320 路不是一回事。' src/content/topics/inference/moe-inference.mdx
command grep -cF 'related: [moe-basics, moe-load-balancing, pd-disaggregation]' src/content/topics/inference/moe-inference.mdx
command grep -cF '张量并行在层内 all-reduce 激活；混合专家模型把 token 分给不同卡上的专家时用 all-to-all。' src/content/topics/distributed/collectives-ddp.mdx
command grep -cF 'related: [zero-fsdp, tensor-parallel, batch-size-noise-scale]' src/content/topics/distributed/collectives-ddp.mdx
command grep -cF '$R_i$、$S_i$、$E_i$ 是第 $i$ 个桶就绪、开始和结束通信的时刻。' src/content/topics/distributed/collectives-ddp.mdx
command grep -cF '$k$ 是分成的段数，$g(n)$ 是它递归分段时的显存。' src/content/topics/distributed/activation-recompute.mdx
command grep -cF '`reshard_after_forward` 的整数 $k$ 是 forward 以后重新切到的小组的卡数；' src/content/topics/distributed/zero-fsdp.mdx
python3 -c 'print(open("tests/e2e/zero-fsdp.spec.ts", encoding="utf-8").read().count("\x27r\x27, \x27s\x27, \x27j\x27, \x27k\x27, \x27O(\\\\sqrt n)\x27"))'
python3 -c 'print(open("tests/e2e/zero-fsdp.spec.ts", encoding="utf-8").read().count("\x27是 forward 以后重新切到的小组的卡数\x27, \x27是层数\x27"))'
python3 -c 'print(open("tests/e2e/moe-inference.spec.ts", encoding="utf-8").read().count("test(\x27the glossary sends EP here; moe-basics points here in its trade-offs, and moe-basics, moe-load-balancing and pd-disaggregation are related both ways\x27, async ({ page }) => {\n  await page.goto(URL);\n  await expect(page.locator(\x27#gl-ep\x27)).toHaveCount(1);\n  await expect(page.locator(\x27#gl-ep .gl-pop__link\x27)).toHaveCount(0); // 当前页就是详解\n  const others = [\x27architectures/moe-basics\x27, \x27architectures/moe-load-balancing\x27, \x27inference/pd-disaggregation\x27];"))'
python3 -c 'print(open("tests/e2e/collectives-ddp.spec.ts", encoding="utf-8").read().count("  expect(related).toEqual([\x27zero-fsdp\x27, \x27tensor-parallel\x27, \x27batch-size-noise-scale\x27]);"))'
```

## Self-review

- **brief 的覆盖：** 三个知识点（pipeline-parallel、context-parallel、expert-parallel），order 5、6、7；新题 6 + 5 + 5 = 16 道，题目 id 前缀 `pipe-`、`cp-`、`ep-`（规划时查过没人用）。每页一道对比题，对着本页的图（`PipelineExplorer`、`RingAttnStepper`、`EpA2aStepper`），要用户确认（Design decision 1）。三张图的数都在 `src/lib/` 里精确算出，玩具设定在图注和提示框里写明「示意」；DualPipe 不进图（Design decision 5）。三个解法必做，都不建进程组、不开网络，集合通信在列表上模拟；`torch` 只在测试里用，两个版本上读源码、跑 CPU 上的小例子（Design decision 11）。12 篇窗口论文只在追问里。
- **15a 审核的教训：** 逐条对过（Design decision 8）：`aria-label` 和 `data-*` 在每个设定、每一步上钉住；接指针的范围就是看得见的那一块（pipeline-parallel 用 `pointer-events: fill`，两张分步图的透明形状 `stroke-width: 0`），窄的方块在图例里有色块；每个守卫两边都钉、两个孪生报同样的话，`_js` 按字面字符串核对；页面、答案、图注、「测试」一段和 README 里的每个数都钉，对比题答案按条钉；等价的两种写法比完所有步（Ring Attention 每卡每轮、专家并行的前向和反向）；「记号」撞车两边都写（Design decision 3 的最后一条，接链时补齐，每一处都有 spec 钉、有 E2E 变异）；版本每一份都带。
- **变异检查：** Task 1 的 85 条、Task 3 的 81 条、Task 5 的 85 条（Vitest）；Task 2 的 88 条、Task 4 的 78 条、Task 6 的 77 条（pytest，两种 Python 上失败的个数一样）；E2E 的 Task 2 48 条、Task 4 33 条、Task 6 38 条。规划时每一条都单独跑过，都失败，失败的个数写在清单里（E2E 的先 `npm run build` 再跑本页的 spec）；`related` 改成单向的构建就失败，不放进 E2E 清单。
- **没有占位：** 每一步的代码、命令和预期输出都写全了；三个新页面、三个解法和它们的测试、三个组件、三个库文件和单元测试、三个 spec、三段 CSS 都是演练树上的文件原样贴进来的；67 处「原文 / 改成」都是演练时按次序替换过的字。
- **名字一致：** Task 1、3、5 的 Produces 里的函数名、常数、类名、联动 key 和 Task 2、4、6 的页面、spec、`@hl` 一致（演练时每个任务的 E2E 都过了）；三个 Python 孪生的读数和守卫和 TypeScript 的逐个相同（pytest 读单元测试里的表）。
- **演练时改过的地方（都已经在上面的文字里）：** pipeline-parallel 的图例色块挪到 4、60、172、290（`ZB-H1` 的 W 的名字原来压住空闲的色块），调度这一个滑块的值栏 10.5em（「交错 1F1B（v = 2）」在 4.5em 里换行），手机上窄的方块直接派发触屏事件；context-parallel 三种做法的通信量用短标签（390 下多出 52px），两个守卫的报错合到 `_check_heads`、`_check_seq`；expert-parallel「推导」的式子只留式子（390 下多出 347px），显示的代码每行不超过 90 个字符（反向里四行拆成两行），`_js` 加了 1e20 的字面核对（原来有一条变异活下来）；context-parallel 的测试加了 nan 分片和 `all_to_all` 返回副本的断言（原来两条变异活下来）。接链时补的（分开的分支里没有别的新页）：Task 2 的 2 处（zero-fsdp 的「记号」半句和它的 spec 里的公式）和 pipeline-parallel 的 spec 查 zero-fsdp 的那一行；Task 4 的 9 处（zero-fsdp、collectives-ddp、activation-recompute、pipeline-parallel 的「记号」，zero-fsdp 的 spec，pipeline-parallel 的 `related` 和它的 spec 的三处），tensor-parallel 括号里的 $j$，context-parallel 页面里讲 pipeline-parallel 的一句和它的 spec 查四页的循环；Task 6 的 8 处（pipeline-parallel、context-parallel 的 `related`，两个 spec 的测试名和 `related`，context-parallel 的「记号」，首页卡片的钉子），expert-parallel 页面里讲 context-parallel 的 $k$ 的一句和它的 spec 查 context-parallel 的那一段；E2E 变异 Task 2 第 48 条、Task 4 第 29–33 条、Task 6 第 38 条。
- **重放：** 在 `71f69b1` 的一份新克隆（`node_modules` 用 `cp -cR` 拷过来，删掉 `node_modules/.astro`）上只按本计划的文字从头做：开始前的检查打印 `ready for plan 15b`，「依赖已有页面的原文」的 43 条检查命令都打印 `1`；照每个任务的「新建」、「原文 / 改成」、「末尾追加」和提交的命令做完六个任务（`5716435`、`54b3e8f`、`1a3e5db`、`2e26f66`、`b900655`、`382b7f0`），每个提交的树和提交说明都和演练的一样；每个任务以后的 typecheck、Vitest、两种 Python 上的 pytest 和页数都和那个任务 Step 11 的预期一样，Task 6 以后完整的 E2E 是 `1954 passed`、`12 skipped`（和演练的一样）。第一遍重放时 Task 4 的提交说明里有一对双引号（`set_rotate_method` 的参数），在 `git commit -m` 的双引号里把说明截断了；改成单引号以后又从 Task 3 的提交重放了 Task 4–6。
