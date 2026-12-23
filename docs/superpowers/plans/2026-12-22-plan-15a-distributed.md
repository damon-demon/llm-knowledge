# Plan 15a：分布式训练（一）集合通信与数据并行、ZeRO 与 FSDP 的升级、张量并行、激活显存与重计算 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 第二阶段第 10 批 `distributed`（「分布式训练 / Infra」，D287）三份计划（15a、15b、15c，D288）的第一份。15a 写这个模块的 order 1–4：order 1 的集合通信与数据并行（六种原语，α-β 模型下 ring、recursive doubling 和分层的 all-reduce，DDP 的分桶和反向的重叠，梯度累积只同步一次，带宽低时的几种做法），order 2 的 zero-fsdp（v0.1 的页面原地升级：「记号」、对照图示的对比题、FSDP2 和冻结参数、分布式矩阵优化器的追问、论文的版本，两张图、代码和测试不动），order 3 的张量并行（Megatron 的列切、行切，$f$、$g$ 两个算子和每层四次 all-reduce，按词表切的嵌入和交叉熵，序列并行），order 4 的激活显存与重计算（2205.05198 的每层激活的账，张量并行、序列并行、选择性重算、FlashAttention 各去掉哪几项，`torch.utils.checkpoint`，$\sqrt n$ 的分段）。新题 17 道（前沿文件 `.superpowers/sdd/phase2-batch10-distributed-frontier.md` 的 A1–A4 和 D 节表格的第 1–4 行），zero-fsdp 的 6 道题 id、类型不变。

本计划登记 4 个新缩写（`DP`、`NCCL`、`SP`、`HFU`），把 `DDP`、`TP` 两条的 `topic` 改到新页。做完以后 distributed 模块有 4 个知识点、23 道题，首页「分布式训练 / Infra」的卡片从「1 个知识点 · 6 题」变成「4 个知识点 · 23 题」，「手撕代码」从「112 个知识点 · 94 题」变成「115 个知识点 · 97 题」（三页新页都有「手撕」一节和手撕题）。约定见 `.superpowers/sdd/batch1-conventions.md`；本计划的决定追加在那里的「15a 决定」一节（规划时已经先写好了一版，执行时按实际情况更新）。本计划写成后放在 `docs/superpowers/plans/2026-12-22-plan-15a-distributed.md`。

| 知识点 | order | 图 | 手撕 | 题数 |
|---|---|---|---|---|
| `collectives-ddp`（集合通信与数据并行：通信原语、all-reduce 的算法与 DDP 的分桶） | 1 | Explorable（`CollectivesExplorer`，示意）：两级的 α-β 模型（每个节点 8 张卡，节点内 2 µs 加每 MiB 5 µs，跨节点 20 µs 加每 MiB 30 µs）下 ring、recursive doubling、分层三种 all-reduce 的时间随每张卡的消息变（左，对数轴），64 张卡上一个玩具模型的 12 个梯度张量按就绪的顺序装桶、每个桶的 all-reduce 和反向重叠（右）；滑块「卡数 N」（16 到 1024，7 档）和「桶的上限」（4、16、25、64、256 MiB） | 必做，NumPy 和 CPU 上的 `torch`：`collectives.py`（`ring_all_reduce`、`recursive_doubling_all_reduce`、`hierarchical_all_reduce`、`ddp_buckets`；region 外是 α-β 的时间、通信排队、`torch` 默认的桶、梯度累积、梯度就绪的顺序和图的孪生） | 6 |
| `zero-fsdp`（ZeRO-1/2/3 与 FSDP，标题不变） | 2 | Compare（`ZeroShards`）+ Stepper（`FsdpStepper`），都不动 | 已有的 `zero_fsdp.py` 和它的测试，不动 | 6（不变） |
| `tensor-parallel`（张量并行与序列并行：Megatron 的列切、行切与 SP） | 3 | Compare：不切、TP、TP + SP 三行，「LayerNorm 的输入」「MLP 的中间激活」「每层的通信」「每层的激活（字节）」四列（每卡每层的通信量写在图注里）（1909.08053 v4 §3、2104.04473 v5 §3.2、2205.05198 v1 §4） | 必做，NumPy 和 CPU 上的 `torch`：`tensor_parallel.py`（`tp_mlp`、`tp_mlp_backward`、`vocab_parallel_ce`；region 外是模拟的集合通信和调用记录、按词表切的嵌入、序列并行的 MLP、按头和列切的一层 Transformer） | 6 |
| `activation-recompute`（激活显存与重计算：每层激活的账、选择性重算与 offload） | 4 | Explorable（`ActMemExplorer`）：GPT-3 175B 的形状上一层存下的激活按项堆成两根条（「什么都不开」和当前设置），按 2205.05198 v1 §4.1 的闭式；滑块「序列长度 s」（1024 到 32768，6 档）、「张量并行 t」（1、2、4、8）和三个开关「序列并行」「选择性重算」「FlashAttention」 | 必做，CPU 上的 `torch`：`activation_recompute.py`（`activation_bytes`、`segment_sizes`、`checkpointed`、`best_segments`；`torch.utils.checkpoint` 都写 `use_reentrant=False`；region 外是 $\sqrt n$ 分段的代价和图的孪生） | 5 |

**Architecture:**
- **一共 6 个任务：Task 1、5 是两张图，Task 2、4、6 是三页新页，Task 3 是 zero-fsdp 的升级。** collectives-ddp 的图在 Task 1、页面在 Task 2；zero-fsdp 在 Task 3（只改页面和它的 spec）；tensor-parallel 的图是页面里的 `Compare` 表，没有单独的图任务（Task 4）；activation-recompute 的图在 Task 5、页面在 Task 6。图的任务写库、组件、单元测试和 CSS，页面任务写解法、pytest、页面、spec 和指针。四页按 order 建，任何时候都没有指向还没建的页面的句子：指向一页的句子在那一页建好的任务里加（Task 2 加 zero-fsdp、batch-size-noise-scale 指向 collectives-ddp 的句子，Task 3 的「记号」点名 collectives-ddp 的 $\beta$，Task 4 加 rl-frameworks、zero-fsdp、collectives-ddp 指向 tensor-parallel 的句子，Task 6 加 mlp-backprop、zero-fsdp、tensor-parallel 指向 activation-recompute 的句子；每一句的原文和改成见各任务）。
- 图的数和几何放在 `src/lib/`（`collectives.ts`、`act-memory.ts`），是纯函数，用 Vitest 测。两张图都不读别的库（α-β 模型的常数是这张图自己的示意值；2205.05198 的系数和 GPT-3 的形状只在这张图里用），所以没有 `vi.doMock` 的测试；`src/lib/zero.ts`、`src/lib/param-count.ts` 不读也不改，`tests/unit/zero-figures.test.tsx`、`tests/unit/opt-memory.test.tsx` 照旧过。组件用 `renderToStaticMarkup` 测：画图部分是命名导出的 `CollectivesPlot`、`ActMemPlot`，滑块的参数导出成 `CL_PARAMS`、`AM_PARAMS`。
  - 两张图在 `solutions/distributed/` 里各有一个 Python 孪生（`collectives.py`、`activation_recompute.py` 里的 `figure_readouts`），图里的读数逐个对上，守卫也对等（TypeScript 拒绝的坏值，Python 一样拒绝，报一样的话，数字照 TypeScript 的 `String(x)` 打印）。三个新解法各自独立，不互相导入，也不导入 `zero_fsdp.py`，`_num`、`_js` 各抄一份；测试按 pytest 默认的 prepend 导入，`pytest.ini` 不用改。三个文件名在两个 Python 上都不和标准库或已装的模块重名（规划时用 `importlib.util.find_spec` 查过 `collectives`、`tensor_parallel`、`activation_recompute`）。`zero_fsdp.py` 和 `test_zero_fsdp.py` 不动（前沿文件 A2）。
- **图里的数都是确定的。** collectives-ddp 的图是三种算法的闭式和一条按桶排队的时间线，activation-recompute 的图是 2205.05198 v1 式 (1)、(2)、(4) 的逐项展开，都是闭式。collectives-ddp 的常数和玩具模型在图下的说明和提示框里写「示意」，不冒充测出来的结果；activation-recompute 的每一项写明是 2205.05198 v1 §4.1 的哪一项，FlashAttention 去掉 $5as^2b$ 写明是本页推的。读数在每个滑块设定上都离进位的中点远（单元测试和 pytest 各查一次）。
- **页数：** 137 → 138（Task 2）→ 139（Task 4）→ 140（Task 6），Task 1、3、5 不加页。模块页、首页、`samples.spec.ts`、`smoke.spec.ts` 都按 `src/content` 自动算。首页卡片「分布式训练 / Infra」在 `606e8fa` 上没有 spec 钉；Task 2 的 spec 也不钉（模块到 Task 6 才写完），Task 4 的 spec 钉「3 个知识点 · 18 题」，Task 6 把它移到 activation-recompute 的 spec（「4 个知识点 · 23 题」）。
- **已有页面只加指向、改 `related`；zero-fsdp 原地升级。** 见各任务的「原文 / 改成」和末尾「依赖已有页面的原文」。`src/styles/viz.css` 有 2 处「末尾追加」（Task 1、5），不用原文定位；`src/data/glossary.ts` 加 4 条、改 2 条的 `topic`（Task 2、4、6）。
- **`related` 在用到的那个任务里补齐。** 构建检查 `related` 必须双向、指向的知识点必须存在，所以每个任务把两边一起改：
  - Task 2 后 collectives-ddp 是 `[zero-fsdp, batch-size-noise-scale]`，zero-fsdp 的末尾加 collectives-ddp（共 6 个），batch-size-noise-scale 的末尾加 collectives-ddp（共 4 个）。
  - Task 3 不改 `related`。
  - Task 4 后 tensor-parallel 是 `[collectives-ddp, rl-frameworks]`，collectives-ddp 变成 `[zero-fsdp, tensor-parallel, batch-size-noise-scale]`，rl-frameworks 的末尾加 tensor-parallel（共 5 个）。zero-fsdp 只在正文加一句，`related` 不动（它到 Task 6 是 7 个，15c 加 parallelism-planning 是第 8 个）。
  - Task 6 后 activation-recompute 是 `[zero-fsdp, tensor-parallel, mlp-backprop, flash-attention]`，zero-fsdp 的末尾加 activation-recompute（共 7 个），tensor-parallel 变成 `[collectives-ddp, activation-recompute, rl-frameworks]`，mlp-backprop 的末尾加 activation-recompute（共 3 个），flash-attention 的末尾加 activation-recompute（共 4 个）。
  - `reviewed: true` 的页面（params-flops、attention-variants、glu-ffn 等）不改，新页面单向链过去。

**Tech Stack:**
- Astro 7.5（static）+ MDX、React 19（`@astrojs/react`）
- Vitest 4（`react-dom/server` 的 `renderToStaticMarkup`）、Playwright
- Python 3.12+ / pytest 9、NumPy 和 CPU 上的 PyTorch（都是已有的依赖；14a–14c 的测试已经在 CI 里用 `torch`）。规划时本机的 Python 是 3.14.6（numpy 2.4.6、pytest 9.0.3、torch 2.12.0），CI 版本的 venv `/private/tmp/p8d-t215` 是 numpy 2.5.5、pytest 9.2.0、torch 2.15.0，两边的结果一样（差别见 Design decision 11）。测试不建进程组、不开 socket、不依赖时钟和 libm 的最后一位：和 `torch` 比较时用 float64、CPU，写 `rtol=0` 和明确的绝对误差，理由和实测的误差写在注释里；没有用 SciPy。
- 不新增依赖

**相关文档：**
- Spec：`docs/superpowers/specs/2026-12-14-llm-interview-review-site-design.md`。主要看 §3 里 distributed 那一行和 v0.1 的 zero-fsdp、§5.2 头部字段、§5.3 手撕代码、§7.2 交互组件（Explorable）、§7.3 Compare、§7.4 联动、§9 准确性、§10 质量检查。
- 前沿检索：`.superpowers/sdd/phase2-batch10-distributed-frontier.md`。相关的条目：A1 collectives-ddp、A2 zero-fsdp、A3 tensor-parallel、A4 activation-recompute，以及它们引用的 B、C 条目（2026 年 6 月以后的只进追问）；D 节表格的第 1–4 行和表格之后的说明（15a 的指针和 `related`、E11 的可建清单、题目 id 的前缀、解法的文件名、可以复用的库、写作口径、要核对的 [记忆]）；E 节。`.superpowers/sdd/progress.md` 的 D287、D288 和 14c 的 D282–D286。
- 第 1 批约定和 5a–14c 的决定：`.superpowers/sdd/batch1-conventions.md`，尤其是「14c 决定」「14c 审核后确认的事实（15a 起照用）」（本计划的 Design decision 8 逐条落实了；执行前再读一遍，控制方以后又加了的照它改）。
- 上一份计划：`docs/superpowers/plans/2026-12-22-plan-14c-optimizers.md`，格式、检查顺序和 Explorable 的写法都和本计划一样。13a 的 `docs/superpowers/plans/2026-12-20-plan-13a-rope.md` 是原地升级 v0.1 页面的先例。
- 内容范例：14c 的 `batch-size-noise-scale.mdx`（对数轴的 Explorable 加必做的解法）和 `hyperparameter-transfer.mdx`（Compare 表加解法）；14b 的 `optimizer-memory.mdx`（堆叠的条）。
- 规划时的核对笔记：`.superpowers/sdd/15a-logs/facts/facts-coll.md`、`facts-zero.md`、`facts-tp.md`、`facts-act.md`。

**前置条件和分支：** `main` 在 `606e8fa`（14c 在 `9d2c1dc` 写完，D284、D285 的 `065d260` 和 D286 的 `606e8fa` 修了审核的意见）。本计划在 `606e8fa` 的副本上演练（`/private/tmp/p15a-scratch`），写完以后只按本计划的文字在 `606e8fa` 的一份新克隆（`/private/tmp/p15a-replay`）上逐个任务重放过，6 个任务的树和提交说明都和演练的一样（见 Self-review 的「重放」一条）。控制方从 `main` 建 `plan-15a-distributed`。开始前按末尾的检查命令逐条复核。开始前的数（在 `606e8fa` 上实测）：typecheck 退出码 0，Vitest 149 个文件、1489 个测试，pytest 1352（两个 Python 一样），137 页，E2E 1856 passed、12 skipped；题目 640 道（概念 206、对比 118、计算 109、开放 118、手撕 89），首页「分布式训练 / Infra」是「1 个知识点 · 6 题」，「优化器与训练动态」是「9 个知识点 · 49 题」，「手撕代码」是「112 个知识点 · 94 题」。

```bash
git switch plan-15a-distributed
test -f docs/superpowers/plans/2026-12-22-plan-14c-optimizers.md && test -f src/content/topics/distributed/zero-fsdp.mdx && test -f solutions/distributed/zero_fsdp.py && test -f solutions/distributed/test_zero_fsdp.py && test -f src/content/topics/optimization/batch-size-noise-scale.mdx && test -f src/content/topics/rl-gym/rl-frameworks.mdx && test -f src/content/topics/coding/mlp-backprop.mdx && test -f src/content/topics/inference/flash-attention.mdx && test -f src/lib/zero.ts && test -f src/lib/param-count.ts && test ! -e src/content/topics/distributed/collectives-ddp.mdx && test ! -e src/content/topics/distributed/tensor-parallel.mdx && test ! -e src/content/topics/distributed/activation-recompute.mdx && test ! -e solutions/distributed/collectives.py && test ! -e solutions/distributed/tensor_parallel.py && test ! -e solutions/distributed/activation_recompute.py && test ! -e src/lib/collectives.ts && test ! -e src/lib/act-memory.ts && test "$(command grep -rc 'clx__\|amx__' src tests | command grep -v ':0$' | wc -l | tr -d ' ')" = 0 && test "$(command grep -rc 'id: coll-\|id: tp-\|id: actmem-' src | command grep -v ':0$' | wc -l | tr -d ' ')" = 0 && test "$(command grep -c "term: 'DP'\|term: 'NCCL'\|term: 'SP'\|term: 'HFU'" src/data/glossary.ts)" = 0 && command grep -qx 'reviewed: false' src/content/topics/distributed/zero-fsdp.mdx && echo 'ready for plan 15a'
```

Expected：打印 `ready for plan 15a`（倒数第四项确认 CSS 前缀 `clx__`、`amx__` 还没有人用过，倒数第三项确认题目 id 的前缀 `coll-`、`tp-`、`actmem-` 还没有人用过，倒数第二项确认四个新缩写还没登记，最后一项确认 zero-fsdp 还是 `reviewed: false`）。没有打印就停下，找控制方确认分支。然后按末尾「依赖已有页面的原文」一节的检查命令逐条确认；有对不上的，按那一节的说明处理。

## Design decisions

1. **对比题：四页各一道（E12），题干都以「对照本页「图示」一节，」开头。** 两张 Explorable 的页上，答案里各有一条「**在图上看。**」，按它点名的设定核对过，读到的每个数由 E2E 钉住（KaTeX 里的也钉）：`coll-compare` 比三种 all-reduce 在 64 张卡上 1 KiB 和 1 GiB 的时间、交点，把卡数拖到 16、1024，把桶的上限拖到 4、16、64、256 MiB；`actmem-compare` 比 $s = 2048$、$t = 8$ 时一层的五项和开了序列并行、选择性重算、FlashAttention 以后的。tensor-parallel 的 `tp-compare` 对着 `Compare` 表比三行，表里每一格都是在 1909.08053 v4、2104.04473 v5、2205.05198 v1 里读过的（图注点名了节和式），[记忆] 的不进表；zero-fsdp 改写的 `zero-comm-volume` 对着它已有的 `ZeroShards` 面板和表读。四道都是对着图或表的对比题（12a–14c 的先例，D253、D269、D282），**要用户在批次审核时确认**，不同意的改成概念题（id、题数不变）。
2. **任务顺序、order、前缀和标题。** `CollectivesExplorer`（Task 1）→ collectives-ddp（2）→ zero-fsdp 的升级（3）→ tensor-parallel（4）→ `ActMemExplorer`（5）→ activation-recompute（6），理由见 Architecture。order 照前沿文件 D 表：1、2、3、4（zero-fsdp 在 `606e8fa` 上已经是 `order: 2`，不改）。题目 id 前缀 `coll-`、`tp-`、`actmem-`（规划时在 `src` 里查过没人用；zero-fsdp 的 `zero-` 不变）。CSS 前缀 `clx__`、`amx__`（规划时在 `src`、`tests` 里查过没人用；tensor-parallel 的表用全站的 `Compare`，不加 CSS）。库文件 `src/lib/collectives.ts`（导出以 `cl`、`CL_`、`clx` 开头）、`src/lib/act-memory.ts`（导出以 `am`、`AM_`、`amx` 开头）。解法 `collectives.py`、`tensor_parallel.py`、`activation_recompute.py`。标题：「集合通信与数据并行：通信原语、all-reduce 的算法与 DDP 的分桶」「张量并行与序列并行：Megatron 的列切、行切与 SP」「激活显存与重计算：每层激活的账、选择性重算与 offload」；zero-fsdp 的标题「ZeRO-1/2/3 与 FSDP」不变。
3. **记号（前沿文件 E10、D288）：** 四页共用 Megatron 的 $s$（序列长度）、$b$（micro-batch）、$h$（隐藏维度）、$a$（头数）、$L$（层数）、$V$（词表）、$t$（张量并行的度），zero-fsdp 的 $\Psi$（参数个数）和 $N$（卡数）；别的并行度一起出现时数据并行的度写 $N_{\text{DP}}$。
   - collectives-ddp：$N$ 张卡、每个节点 $g$ 张，rank $r$，消息 $M$（每张卡的缓冲区，按字节），α-β 模型的 $\alpha$（每条消息的延迟，秒）和 $\beta$（每字节的时间，秒每字节，带宽的倒数），节点内、跨节点的 $\alpha_{\text{in}}$、$\beta_{\text{in}}$、$\alpha_{\text{out}}$、$\beta_{\text{out}}$，recursive doubling 的第 $k$ 步，桶的上限（字节；`torch` 的 `bucket_cap_mb` 按 MiB），第 $i$ 个桶的就绪时间 $R_i$、开始 $S_i$、结束 $E_i$、大小 $M_i$ 和 all-reduce 的时间 $T(M_i)$，交点 $M^*$ 和 $\Delta_\alpha$、$\Delta_\beta$，梯度累积的 $A$ 个 micro-batch。
   - zero-fsdp：$\Psi$、$N$、$K$（优化器状态每个参数的字节数）、$A$，通信量按元素数（$\Psi$ 的倍数），所以本页的 $\beta$ 是每个元素的时间（第 94 行原来的写法），collectives-ddp 的 $\beta$ 是每字节的时间；分步图的 $W$、$\nabla W$，手撕题代码里的 $n$、$r$、$s$、$j$，`reshard_after_forward` 的整数 $k$。
   - tensor-parallel：$X$（输入，$sb\times h$）、$A$、$B$（MLP 的两个矩阵，各按列、按行切成 $A_i$、$B_i$）、$Y$、$Z$，1909.08053 的 $f$（前向不动、反向 all-reduce）和 $g$（前向 all-reduce、反向不动），2205.05198 的 $g_{\text{sp}}$、$\bar g_{\text{sp}}$（论文写 $g$、$\bar g$，本页加下标免得和 1909.08053 的 $g$ 混），词表 $V$ 按 $t$ 份切，每份补齐到 128 的倍数。
   - activation-recompute：$s$、$b$、$h$、$a$、$L$、$t$ 照 2205.05198，激活按 16 位存、dropout 的 mask 每个元素 1 字节，GB 是 $10^9$ 字节；重算的 $n$ 层分成 $k$ 段，代价 $n/k + k$。
   - 和已有页面的冲突，每页的「记号」点名：params-flops 把参数个数记作 $N$、token 数记作 $T$、隐藏维度记作 $d$、头数记作 $H$（本模块写 $\Psi$、$h$、$a$，$N$ 是卡数）；优化器几页的 $\beta$ 是 Adam 的衰减率；batch-size-noise-scale 的 $B$ 是 batch、$D$ 是 token 数（本模块的 $b$ 是 micro-batch，tensor-parallel 的 $B$ 是第二个矩阵）。每页一个符号只有一个意思，「记号」一段定义正文、keyPoints、「推导」、答案和图注用到的每个符号。各页完整的记号见「15a 决定」。
4. **缩写表（E6、D288）：** 登记 `DP`（Data Parallelism，数据并行，`topic: 'collectives-ddp'`；已有页面里的「数据并行」不改）、`NCCL`（NVIDIA Collective Communications Library，英伟达集合通信库，`topic: 'collectives-ddp'`）、`SP`（Sequence Parallelism，序列并行，`topic: 'tensor-parallel'`，`desc` 写明 Megatron 的 SP 和 TP 一起用、Ulysses 一类按序列切注意力的做法属于上下文并行）、`HFU`（Hardware FLOPs Utilization，`topic: 'activation-recompute'`）；`DDP` 的 `topic` 改成 collectives-ddp、`TP` 的改成 tensor-parallel，`desc` 不动；`MFU` 留在 params-flops。规划时在 `tests/` 里查过：没有测试钉 `DDP`、`TP` 的 `topic`（`clamp.spec.ts` 只点 TP 的按钮），`tests/unit/glossary.test.ts` 用的是自造的词条。`PP`、`CP`、`EP`、`MXFP8` 留给 15b、15c。散文里没登记的全大写名字放反引号（collectives-ddp 的 `MPICH`、`C4` 和期刊、会议的名字），论文标题里的不算；`NVIDIA` 没有登记，正文写「英伟达」。规划时 `15a-logs/scripts/abbrmdx.py` 查四页都是 `[]`，`figabbr.py` 查两张图的源文件都是 `[]`。
5. **示意和精确。** 见 Architecture。collectives-ddp 的提示框写明图是两级的 α-β 模型、常数是随手取的、不是哪一种硬件的实测，右边的桶上限对每个桶一样（像显式给了 `bucket_cap_mb`，`torch` 默认的第一个桶是 1 MiB），每个桶取 64 张卡上最快的算法；activation-recompute 的提示框写明条是 2205.05198 v1 §4.1 的闭式，FlashAttention 一档是本页推的、它存下的 $O(s)$ 的统计量没有画；tensor-parallel 的表注写明每一格照哪一节、哪个式子。
6. **2026 年 6 月以后的论文（D36、E11 的严格读法）：** 只在「**追问」开头的段落里，第一次出现写「2026 年的 xxxx（N 位作者，只看了摘要）」（DOI 的写「2026 年 `<会议>` 的一篇（doi …，N 位作者，只看了摘要）」），同一段里后面的写「同年的 xxxx（…）」，转述摘要的每一句都带「摘要说」；图注、图里的字、表里、速览里不出现（E2E 查 `#overview`、`.prose`、图和表注）。collectives-ddp 有 6 篇：2606.22768、2607.13332、2610.03457 和三篇只有 DOI 的（`10.1145/3789240.3829152`、`10.1145/3789240.3828748`、`10.1109/HPEC72120.2026.11802082`）；zero-fsdp 有 3 篇：2606.27153、2609.21594、2610.39412；activation-recompute 有 3 篇：2609.14306、2610.13003、2611.09614；tensor-parallel 没有。作者数都写在页面上，规划时按摘要页核对（`15a-logs/facts/` 的四份笔记）。
7. **写作口径（前沿文件 E 节、brief 和 11a–14c 的教训）：**
   - 每一句结论都写明设定：模型和大小、卡数、互联、比的是谁、版本 vN（例如 2006.15704 v1 的 38.0%、35.2% 是 32 张卡上两个模型用 NCCL 时让通信和反向重叠快多少，§5.1）。
   - 论文的结果写在它真正出现的实验上，论文的记号和本页不同的照本页的写，「记号」里注明论文的写法。
   - 业界的做法写「公开配置写的是」并点名配置，或写「`torch` 的文档这样建议」并带版本；[记忆] 的不写成事实。链路带宽只写数量级和「节点内高一个量级」（hardware 那一页还没建）。
   - 代码的行为带版本：`torch` 2.12.0 和 2.15.0 的 DDP（`bucket_cap_mb` 默认 `None`、换成 25 MiB，第一个桶 1 MiB，第一轮以后按就绪的顺序重新装桶）、FSDP2 的 `fully_shard` 和 `reshard_after_forward`、`torch.distributed.tensor.parallel` 的 `ColwiseParallel`、`RowwiseParallel`、`SequenceParallel`、`loss_parallel`、`torch.utils.checkpoint`（规划时读了两个版本的源码，差别见 Design decision 11）；论文写版本 vN 和节、式、表。
   - 「本页算的」「本页的读法」「本页推的」「本页的取法」标出不是论文原话的数和推理，每个「本页算的」数都有测试。
   - 「成正比」和别的规模关系在每一处都带上条件（summary、keyPoints、答案、「推导」、指针句）。
   - 引用本页的题写「见本页「面试追问」一节里讲…的那道题」，别的页的题写「那一页「面试追问」一节里讲…的那道题」，别的页写「「〈标题〉」那一页」，读者看到的文字里不写题目 id。
8. **13a–14c 审核后确认的事实，本计划这样落实：**
   - **钉住哪个是哪个，读数行的次序也钉。** 图的单元测试钉每条线的点（用 lib 的 `clx*`、`amx*` 算）、每一段、每个刻度、标题、竖线、每一组和画的次序、图例的每一对（色块和名字）、每个读数的 key 在它自己那一行、读数行按出现次序的 key 数组、每个滑块的名字、范围、初值和每一档的写法（`CL_PARAMS`、`AM_PARAMS`）。E2E 在初值和两端查每个滑块的 `aria-valuetext`。
   - **每个参数都变一次，每个常数都在非默认值上测一次，守卫两边都钉，每个守卫分支都走到，两个孪生都钉。** 卡数、每节点的卡数、消息、四个 α-β 常数、桶的上限，张量并行的度、头数、词表，序列长度、序列并行和两种重算，分段数都在测试里换过值。每个守卫拒绝的一侧钉报错的整句，接受的一侧钉每个边界上的值能过；inf、NaN 在 `int()` 之前就拒绝，守卫拒绝 `bool` 时也拒绝 `np.True_`；Python 和 TS 的同一个守卫报同样的话（`_js` 按 ECMAScript 的 `Number::toString` 打印）。删掉任何一个守卫分支，两个 Python 上都至少失败 1 个。页面说不改输入的函数，测试查原地修改。
   - **页面自己说的数都钉。** 散文、推导、答案、图注、提示框、「测试」一段和 README 里写的每个数都有 pytest 断言或 E2E 钉住；对比题答案里的每一组数都钉，不只钉一组；同一个数在页面出现两次时，E2E 两处都查。加了一项检查，README 和页面的「测试」一段都说。
   - **等价的两种写法比完所有步，不只比第一步**（activation-recompute 的重算和不重算比完多步的梯度和参数，tensor-parallel 的切和不切比前向、反向和拼起来的权重梯度）。
   - **注释说查了的，后面就有断言；在每个设定上核对「一直」「都」「最快」这种句子。** 图下的说明和图注里每一句关于图的话，在所有滑块设定上用 lib 核对过（例如「ring 在这些卡数上都不是最快的」「25 MiB 时反向结束以后要等的最少」）。
   - **画的次序让该看见的看得见；标签、图注、读数在 1280 和 390 下都放得下**（两个 spec 在每个设定下查字没有出框、没有互相压住）。靠得近的线各自都指得到：collectives-ddp 的三条线的热区剪到和邻居的中点（`clxBands`），规划时在 7 档卡数、两种板宽下量过每条线上的点落在自己热区里的比例，最低 0.900（512 张卡时的分层；ring 最低 0.913，在 32 张卡时，recursive doubling 最低 0.917，在 16 张卡时）；E2E 在 16、64、1024 张卡上逐条指。
   - **滑块的值那一栏放得下最长的值**（「256 MiB」57.3px、默认的 4.5em 是 61px；E2E 在两端查每个滑块的值都只占一行、不出栏）。
   - **读数里数和单位之间用 `\u00a0`，页面正文不用。** 单元测试和 pytest 按 `\u00a0` 比对；E2E 的 `toContainText` 会把不断行空格折成普通空格，要钉它就用 `textContent`。
   - **答案、图注和提示框里引的图上的数，E2E 都钉，KaTeX 里的也钉**（`annotation[encoding="application/x-tex"]` 按 TeX 源码查）。
   - 命中路径写 `.viz-svg .xx__hitband, .viz-svg [data-hl-on] .xx__hitband { … }`，透明的大圈同样两半都写，E2E 在两种主题下查点亮时热区的 `stroke` 是 `none`、填充透明；点亮时要赢的规则加 `.viz-svg` 前缀，点亮的描边是 `--link-hl`（线 2.5px、段 1.5px），点亮的颜色和不点亮时的颜色在两种主题下都不一样（D188；两张图的填色和线色都不用 `--link-hl` 和 `--warn`，collectives-ddp 反向结束以后的那一截用正文色）；没有 key 的图例按对变淡；看起来能点、其实没有响应的元素设 `pointer-events: none`。
   - **点亮时的 CSS 在 E2E 里真的用指针点亮、两种主题都查**；先用 `elementFromPoint` 确认最上面的是要指的那个元素再指；手机上再点一次同一组会熄掉，相邻两次指的 key 都不一样。
   - **容差的理由写实测的误差；版本每一份都带**（图注、测试的名字、代码的注释里写 `torch` 2.12.0、2.15.0）。固定种子算出来的数，答案和「测试」一段都写「固定种子」，pytest 在两个 numpy 上钉住并查离进位的中点远。
   - **说清是谁的实现，说法和代码的范围一样宽。** 「手撕」一段照实写解法 import 的东西；页面显示的代码用到没显示的辅助函数或常量时，「手撕」那一段写一句它是什么、在哪个文件里。
   - **README 的图条目照抄图注的限定**（「示意」、常数是随手取的、FlashAttention 一档是本页推的）。
   - `@step` 的说明里不写全角冒号；⚠️、💡 的注释紧贴在它解释的那一行上面，守卫放在 `@step` 那一行下面。
   - `title`、`summary` 里的名字不加反引号；删掉一段时写明它前面的空行删不删。
   - 锚在前面任务写的行上的「原文」，写的是那个任务改完以后的样子（12b 的 D204-1 / C26）；执行时前面的任务被审核改过，先按改过的复核。计划里的预期失败数和对图形状的描述在最后一次重放上重新量过。
9. **每页加了什么（和已有页面的分工，前沿文件 A1–A4 的「分工」、E3、E4）：** zero-fsdp 讲 ring reduce-scatter / all-gather 的步骤、带宽的下界和 ring 的 α-β 时间，collectives-ddp 指过去、不重推，只讲别的算法、分层和 DDP；params-flops（`reviewed: true`）讲 MFU 的定义和 $6ND$，activation-recompute 只讲重算让 HFU 和 MFU 分开；optimizer-memory 讲每个参数的字节数；batch-size-noise-scale 讲临界 batch 和数据并行下两种 batch 的估计，collectives-ddp 只讲同步；loss-aggregation、chat-template 讲梯度累积时 loss 的分母；mlp-backprop 讲为什么要存激活，flash-attention 讲分块和不存分数矩阵，activation-recompute 指过去、只讲账和重算；attention-variants（`reviewed: true`）讲 GQA 的 KV 头，tensor-parallel 单向链过去。hardware、pipeline-parallel、context-parallel、expert-parallel、parallelism-planning 还没建，不链（15b、15c 加指回来的句子）。
10. **`related` 和指针（前沿文件 D 节、E4、E5、D288）：** 见 Architecture 和「15a 决定」的指针一条。改到的已有页面（zero-fsdp、batch-size-noise-scale、rl-frameworks、mlp-backprop、flash-attention）都是 `reviewed: false`；`reviewed: true` 的页面不改。每一句指针照目标页的标题写成「「〈标题〉」那一页」，用目标页自己的说法；引的标题里有冒号的那一句不再有别的全角冒号（`colons.py` 查）。钉着被改的句子的 spec 在同一个任务里改（rl-frameworks、batch-size-noise-scale、flash-attention 的 spec；zero-fsdp 的「直觉」里被 `lora.spec.ts`、`optimizer-memory.spec.ts`、`rl-frameworks.spec.ts` 按原句钉着的三句不动）。
11. **`torch` 2.12.0 和 2.15.0。** 规划时在两个版本上读了源码、用 `inspect` 和 CPU 上的小例子试过，不建进程组：
    - DDP：两个版本一样。`bucket_cap_mb` 的默认值是 `None`，`_DEFAULT_BUCKET_CAP_MB` 是 25、`_MB_TO_BYTES` 是 1048576，`dist._DEFAULT_FIRST_BUCKET_BYTES` 是 1048576；`_BucketCapacityConfig.create(None, None, False)` 给第一个桶 1 MiB、之后 25 MiB，`create(25, None, False)` 的第一个桶也是 25 MiB；`compute_bucket_size_limits` 在 `find_unused_parameters=False` 时是 `([sys.maxsize], [])`（第一轮一个桶），为真时是 `([1048576, 26214400], [])`；`dist._compute_bucket_assignment_by_size` 在两个版本上给的桶一样；`Sequential(Linear, ReLU, Linear, ReLU, Linear)` 上 `register_post_accumulate_grad_hook` 的次序一样（最后一层的 bias、weight 最先）。测试只读这些常数和签名、调这两个不需要进程组的函数，最后查 `torch.distributed.is_initialized()` 是假。
    - `torch.utils.checkpoint.checkpoint` 的签名不同：2.12.0 是 `(function, *args, use_reentrant=None, context_fn, determinism_check, debug, early_stop, **kwargs)`，2.15.0 是 `(function=None, *args, use_reentrant=None, preserve_rng_state=True, context_fn, determinism_check, debug, early_stop, respect_saved_tensors_hooks=None, **kwargs)`。两个版本不写 `use_reentrant` 时都警告；解法和测试只用两个版本都有的写法 `checkpoint(fn, *args, use_reentrant=False)`，测试查前向跑了几次、CPU、float64 上用 Adam 走 5 步以后 loss、梯度和参数都和不重算的逐位相等。
    - `ColwiseParallel`、`RowwiseParallel` 的分片（`Shard(0)`、`Shard(1)`）、`SequenceParallel`、`loss_parallel` 在两个版本上一样，测试用 `inspect` 读源码，不建进程组；FSDP2 的 `fully_shard` 的 `reshard_after_forward` 在两个版本上都是 `bool | int | None = None`。

### 联动 key

| 页面 | key | 图里 | 代码里 |
|---|---|---|---|
| collectives-ddp | `ring`、`rd`、`hier`、`cross`、`bwd`、`comm`、`exposed` | 左边三条线（各带剪开的透明热区）和交点的圈（`cross`），右边反向的各段（`bwd`）、各桶的通信（`comm`）和反向结束以后的那一截（`exposed`），各一行读数 | `ring_all_reduce` 的 `return`（`ring`）、`recursive_doubling_all_reduce` 的伙伴那一行（`rd`）、`hierarchical_all_reduce` 跨节点的那一行（`hier`）、`ddp_buckets` 关桶的那一行（`comm`）；`cross`、`bwd`、`exposed` 不挂 |
| tensor-parallel | `col`、`comm` | 表的「MLP 的中间激活」「每层的通信」两列 | `tp_mlp` 做 GeLU 的那一行（`col`），`tp_mlp` 和 `tp_mlp_backward` 的两个 `all_reduce`（`comm`） |
| activation-recompute | `score`、`attn`、`mlp`、`ln`、`mask` | 两根条里的那一段（它接指针的矩形）和一行读数 | `activation_bytes` 返回的字典的五行 |

zero-fsdp 的联动不变。每页的 key 不重复；两页之间可以重复（联动只在一页之内）。

### 核对过的数字

规划时按 2026-12-22 能取到的版本读了原文的相关小节（核对笔记在 `.superpowers/sdd/15a-logs/facts/`），页面里的数都写了出处（节、式、表、图、版本）。图里的数、「推导」里代入的数和计算题的数由本计划的代码算出，测试逐个核对；「15a 决定」列出最需要再核对的事实。

### 维度表和公式的余量

维度表（Compare）只有 tensor-parallel 的一张。规划时在 4397 上量（命令写 4399），两种配色一样：
- collectives-ddp：1280 下 4 个显示公式最小余量 431px，没有被截断的；390 下展开全部答案最小余量 21px（桶的时间线 $S_i$、$E_i$ 那一行），没有滚动的公式；1280 下 AnnotatedCode 和答案里的代码块都不滚动（`"cw": 758`、`"sw": 758`；docstring 拆行、`ranks` 的注释放到上一行、分层的守卫放进 region 外的 `_check_nodes` 以前多出 376px）。图里 27 个字在 1280 和 390 下都在画板里、互不重叠；两条滑块轨道十种宽度下最窄 208px（1024 下的「桶的上限」），名字都是一行（23px）；取值「16」16.4px、「1024」32.8px、「4 MiB」41px、「256 MiB」57.3px，在默认的 4.5em（61px）里。
- zero-fsdp：表在 1280 下 `cw` 760px、`nat` 643px，余量 117px，1 个显示公式余量 217px，都和改以前一样。原有的两处不合现在的规矩，本计划不改：390 下从 DDP 到 ZeRO-3 的那一行 `\underbrace` 多出 195px，1280 下 AnnotatedCode 里 `zero_fsdp.py` 的一行注释（858px）多出 114px（这个文件和它的测试不动）。本计划在这一页加的都是文字和行内式子，390 下 `inlinew` 是 `overflowing=0`。
- tensor-parallel：表在 1280 下 `cw` 760px、`nat` 709px，余量 51px（要求 30px 以上）；390 下表在自己的框里横向滚动（框 350px、表 709px），页面不滚动。1280 下 6 个显示公式最小余量 452px；390 下展开全部答案最小余量 42px（每层的通信和计算之比），没有滚动的公式；1280 下 AnnotatedCode 和答案里的代码块都不滚动。规划时第一版的表多一列「每卡每层的通信量」、通信写成「前向、反向各 2 次 …」，`nat` 972px、余量 −212px；反向的式子两两写一行时 390 下多出 26px；docstring 写成一行、$dZ$ 的守卫写在 region 里时 AnnotatedCode 多出 161px，答案的代码多出 135px。
- activation-recompute：1280 下 7 个显示公式最小余量 422px，没有被截断的；390 下展开全部答案最小余量 12px（张量并行加选择性重算那一组），没有滚动的公式，页面不横向溢出；1280 下 AnnotatedCode 和答案里的代码块都不滚动。图里 16 个字在 1280 和 390 下都在画板里；五条滑块轨道十种宽度下最窄 172px（1024 下的「FlashAttention」），名字都是一行（23px）；取值「1024」32.8px、「32768」41px、「1」「8」8.2px、「关」「开」13.6px，在默认的 4.5em（61px）里。规划时第一版一层的账是三行的 `aligned`（1280 下截掉 22px、390 下多出 432px），改成列表；keyPoint 里一整段的 `torch.utils.checkpoint.checkpoint(fn,` 在 390 下把页面撑宽 23px。
- 改到的已有页面：batch-size-noise-scale 1280 下最小余量 467px、rl-frameworks 456px（表的余量 50px）、flash-attention 419px，390 下都不滚动，都和改以前一样；mlp-backprop 原有的两个式子 1280 下截掉 127px、390 下滚动（537、81px），本计划只在它的答案里加一句、不动式子。加的句子里只有行内的式子或没有式子；四页和这些页在 390 下展开全部答案，`inlinew` 都是 `overflowing=0`。

## Global Constraints

- **端口：** 绝不使用、也不探测 4321 端口（本机另有一个无关的服务）。
  - E2E 只用这一种方式运行：`env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`。只跑某个文件时在后面加路径，例如 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/collectives-ddp.spec.ts`。4399 是控制方分配给实施者的端口（规划时演练用的是 4397，审核用 4393–4396，控制方用 4398）；控制方指定别的端口时，全文的 4399 一起换。量宽度时起的预览也用 4399，见下面的「测量工具」。
  - E2E 测的是 `dist/`，改了代码或内容要先 `npm run build`。
  - Playwright 的 `webServer` 会复用已经在这个端口上的服务：跑 E2E 前先停掉自己开的 preview，否则测到的是旧的 `dist`。端口上已经有别人的服务时换一个空端口，不要动别人的进程。
  - 跑完用 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 确认没有输出。停服务只停自己开的，按自己记下的、或 `lsof` 查到的自己那个进程的 PID 停（`astro preview` 会自己转到后台，PID 在它打印的那一行里）。别的代理可能同时在 4393–4398 上跑服务，那些进程一律不碰。跑完也查一下有没有自己留下的无头 Chromium。
  - 只监听本机：预览用 `npx astro preview --port 4399 --host 127.0.0.1`，不绑定 `0.0.0.0`。
- **shell：** 命令都写 `command grep`、`command find`。macOS 的 `sed -i` 要写成 `sed -i ''`。不带引号的 heredoc 里不要写反引号。zsh 里变量后面紧跟冒号时写成 `"${rev}:path"`，zsh 也不会按空格拆开 `$G` 这样的变量（要拆时写成数组 `"${G[@]}"`，或写成脚本用 bash 跑）。不要用 `git stash`。
- **每个任务的检查顺序：** `npm run typecheck` → `npx vitest run` → `npm run test:py`（和 CI 版本的 Python，见下） → `npm run build` → E2E 全量 → 题数和措辞的 `command grep`、图的源文件里的缩写、`papers` 的核对、`@step` 里的全角冒号、全角冒号的检查。每一步的预期输出写在任务里。只加单元测试的任务也跑 E2E 全量：它的数字应该不变。本地 E2E 全量大约 7 到 9 分钟。机器负载很高时，偶尔有和本计划无关的测试在 `page.goto`、点击或水合上超时；单独重跑那个 spec 能过的，不算失败。CI 的构建任务限时 60 分钟，CI 上的 E2E 大约是本地的两倍：新 spec 只写必要的测试，图的重测试写 `test.slow()`。
- **日期：** 新页面的 `updated` 和 zero-fsdp 改过的 `updated` 写实施当天的日期（控制方给出，或者 `date +%F`，本地时间）。下面文件里写的 `updated: 2026-12-22` 只是占位，建页面或改 zero-fsdp 时就换成实施当天。构建拒绝晚于本地当天的日期（D183、D191），不要用 `TZ` 之类的办法绕过。只加句子、改 `related` 的已有页面（batch-size-noise-scale、rl-frameworks、mlp-backprop、flash-attention）的 `updated`、`reviewed` 都不动；zero-fsdp 是本计划升级的页面（D288），`updated` 改成实施当天，`reviewed` 不动。
- **依赖：** 不新增任何 npm 或 Python 依赖。
- **日志和备份：** 写进 `.superpowers/sdd/15a-logs/`（`.superpowers/` 已经 gitignore；开始前 `mkdir -p .superpowers/sdd/15a-logs/bak`），不要只放在 `/tmp`。这个目录里已经有规划时演练的日志和快照（`rec/`、`tmpl/`、`bak/`、`bundles/`、`facts/`、`scripts/`、`proto/`、`stage-*/`、`dl-*/`、`*.out`、`*.log`），不用管；备份文件的名字是文件名加 `.bak`。
- **测量工具就地运行：** `.superpowers/sdd/tools/measure.mjs`、`pre-scroll.mjs` 和 `.superpowers/sdd/15a-logs/scripts/` 里的 `slack390.mjs`、`slack390all.mjs`、`svgfit.mjs`、`sliderw.mjs`、`acwide.mjs`、`inlinew.mjs`、`valw.mjs`、`tbl390.mjs` 在仓库根目录直接 `node …` 运行，不要拷进仓库根目录。`measure.mjs` 加 `SHOTS=0` 不存截图。量的时候开一个 preview：`npx astro preview --port 4399 --host 127.0.0.1`，每条命令都写 `ORIGIN=http://127.0.0.1:4399/`（`15a-logs/scripts` 里的几个脚本不写时默认是规划时演练用的 4397，`measure.mjs` 默认 4398，所以一定要写）。量完按 PID 停掉；4399 被别人占着时换一个空端口。
- **Python：** 用 `npm run test:py`，有 `.venv/` 就用里面的 Python。不要往全局 Python 里 `pip install`。只跑一个文件时在后面加路径：`npm run test:py -- solutions/distributed/test_collectives.py`。`pytest.ini` 的 `addopts` 已经有 `-q`，命令里不要再加 `-q`，变异检查时用 `-q -o addopts=` 换掉它。`pytest.ini` 不用改（见 Architecture）。
  - CI 版本的 venv：`/private/tmp/p8d-t215`，它是指向 `.superpowers/sdd/ci-venv` 的符号链接；不在时用 `ln -sfn "$PWD/.superpowers/sdd/ci-venv" /private/tmp/p8d-t215` 重建，不要改这个 venv。每个任务的完整检查也用它跑一遍 `python -m pytest`（它的 `torch` 是 CI 的 2.15.0、numpy 2.5.5）；没有就跳过，在报告里说。
  - **没有进程组、没有网络。** 集合通信都在 NumPy 的数组上模拟（每张卡一个数组，「卡」就是列表里的下标）。不调 `torch.distributed.init_process_group`，不用 gloo、NCCL，不开 socket。`torch` 只用 CPU 上的 autograd、`torch.nn` 的层和 `torch.utils.checkpoint`（每次都写 `use_reentrant=False`：两个版本不写时都警告、默认走 reentrant 的那一种）。页面点名的 `torch.distributed` 的 API（DDP 的 `bucket_cap_mb`、第一个桶的 1 MiB、`no_sync()`，FSDP2 的 `fully_shard`、`reshard_after_forward`，`torch.distributed.tensor.parallel` 的几种切法）在两个版本的源码里读过，每一处都写「`torch` 2.12.0 和 2.15.0」；测试只用 `inspect` 读签名和模块里的常数，或读源码，不建进程组（collectives-ddp 的测试最后查 `torch.distributed.is_initialized()` 是假）。
  - 做「确认测试抓得住典型的错误」那几步时，先执行 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`，并在命令前加 `PYTHONDONTWRITEBYTECODE=1`。
  - 这几步改的文件都还没提交：恢复要靠备份，**不要用 git 的检出或还原命令恢复文件**，那会把同一任务里其他还没提交的修改也一起冲掉。改之前 `cp <文件> .superpowers/sdd/15a-logs/bak/<文件名>.bak`，看完 `cp` 回来，再用 `cmp` 确认和备份一样。
  - 变异检查和完整检查不要同时跑（AnnotatedCode 在构建时读解法文件），两个变异检查也不要同时跑（它们共用备份）。提交前再清一次 `__pycache__`。
  - 一个变异跑了 5 分钟还没结束就按 PID 停掉，算「抓得住」以外的问题记下来，不要让它一直跑（本计划的库和解法里的循环都有固定的步数）。
- **import 路径：** `src/lib/**` 和 `src/components/viz/**` 用相对路径（Vitest 没有 `@/` 别名）；MDX 和 `.astro` 用 `@/`；解法和测试按模块名 import（`from collectives import …`）。
- **内容规则：**
  - 界面和正文用中文，技术术语保留英文。只用公开资料，网站对整个互联网公开。使用包容性用语。
  - 新页面的头部：`reviewed: false`，`updated` 写实施当天（见上面的「日期」）。不用 YAML 锚点和 `<<:` 合并键。`reviewed: true` 的页面一页都不改（规划时查过：params-flops、attention-variants、glu-ffn、hyper-connections-attnres、attention-basics、gated-attention、norm-placement、qk-norm、residual-stream、rmsnorm-dyt、weight-tying 是 `reviewed: true`；本计划改的已有页面 zero-fsdp、batch-size-noise-scale、rl-frameworks、mlp-backprop、flash-attention 都是 `reviewed: false`）。新页面可以单向链到 `reviewed: true` 的页面，不改它们。
  - 还没建的页面不链、不写「见……那一页」：hardware、pipeline-parallel、context-parallel、expert-parallel、fp8-training、parallelism-planning、fault-tolerance（15b、15c 加指回来的句子）。链路带宽只写数量级和「节点内高一个量级」。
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
  - 速览里的行内代码不会折行（`global.css` 的 `overflow-wrap: anywhere` 只管 `.prose` 和 `.answer`）：keyPoints 里一段不带空格的代码不要超过约 25 个字符，否则 390 下页面会横向溢出（规划时 activation-recompute 的 `torch.utils.checkpoint.checkpoint(fn,` 把页面撑宽了 23px；`measure.mjs` 的 390 一行报 `pageOverflow`）。
  - 维度表（Compare）只有 tensor-parallel 的一张：1280 下余量至少 30px（CI 的字体宽约 1.2%；实测 `cw` 760px、`nat` 709px，余量 51px），390 下表在自己的框里横向滚动、页面不滚动（和 hyperparameter-transfer 的表一样）。
  - MDX 里组件属性不能出现 `>`。正文里 `$…$` 以外不要写 `{`、`}`。`Callout` 的 `type` 只有 `warn`、`ask`、`ok`。
  - 删掉一段时，计划写明它前面的空行删不删（「原文」里带上要删的空行，或写明不带）。
- **代码：**
  - 手撕代码用 `# @step:n 说明`（单独一行，说明里不写全角冒号）、`# @hl:key`、`# @region:main` / `# @endregion` 标记；⚠️ 和 💡 的注释各占一行，放在它解释的那一行代码正上方，守卫放在注释上面。
  - 一个页面里的 `data-hl` key 不重复（见「联动 key」）。
  - 解法只用 NumPy、`math`、标准库的 `numbers`、`decimal`、`fractions`（守卫判断数和打印数时用）和 CPU 上的 `torch`（tensor-parallel、activation-recompute 的解法 import 它，collectives-ddp 只在 `accumulate_and_sync` 里 import，`grad_ready_order` 收的是 `torch` 的模型）。测试另用 `inspect` 读 `torch` 的签名和常数。三角函数、`exp`、`log`、`tanh` 的结果在不同的 libm 上最后几位可能不同，测试里和它们比较时写 `rtol=0` 和明确的 `atol`，理由和实测的误差写在注释里；逐个相等只用在整数、整数值的浮点数、2 的幂和按同一个式子算出来的两边。不依赖时钟。
  - 每个守卫两侧都钉：拒绝的一侧钉报错的整句（`match` 写全），接受的一侧钉边界上的值能过；有 TypeScript 孪生的，两边报同样的话（逐字一样）。每个守卫的每一个分支都有测试走到（删掉任何一个分支，两个 Python 上都至少失败 1 个）。
- **图：**
  - 颜色只用 `src/styles/tokens.css` 的变量。文字只用 `--text`、`--text-2`、`--accent`、`--warn-text`。条形上不写字。`tests/unit/contrast.test.ts` 不用改。图的填色和线色不用 `--warn`（它和点亮时的 `--link-hl` 是同一个颜色）。
  - CSS 只追加到 `src/styles/viz.css` 末尾，不改已有规则。类名前缀见 Design decision 2。
  - 命中路径写成 `.viz-svg .xx__hitband, .viz-svg [data-hl-on] .xx__hitband { … }`（D166，14c 审核：两半都要，点亮时热区也保持透明、没有描边；E2E 在两种主题下查 `stroke` 是 `none`）。点亮时要赢的规则也加 `.viz-svg` 前缀。细的线垫一块透明的带子、小的圆垫一个透明的大圆接指针；靠得近的几条线，各自的带子剪到和邻居的中点（每条线在每个设定下都指得到，E2E 在两头的设定上逐条指）；看起来能点、其实没有响应的元素设 `pointer-events: none`。点亮时的描边或填充在两种主题下都和不点亮时不一样（D188）。
  - 带 `data-hl` 的 `g` 不要嵌套。SVG 里的文字宽度要实测（`svgfit.mjs`、spec 里的 `expectFiguresFit`）。
  - React 组件里一段文字有变量时用一个模板字符串写成一个文字节点（单元测试查没有注释节点）。
  - 单元测试钉「哪一个是哪一个」（Design decision 8 的第一条）：每条线、每一段、每个刻度、每条虚线、每个圆圈、每个图例对、每个读数的 key 和每个滑块的参数（组件导出的 `XX_PARAMS`）；图下的说明里关于形状的每一句在所有设定上用 lib 核对。读别的库的常数的，用 `vi.doMock` 证明真的在读。
  - E2E 只用 `toHaveText` / `toContainText` / 计数 / 属性 / 计算样式断言，不比较 HTML。手机上用 `tap`。Explorable 用 `hydrate()` 等水合以后再操作。点亮时的样式用真的指针（`hover`，手机上 `tap`）点亮以后查，两种主题各查一遍（Design decision 8）。
  - 测试要能区分方案：每个任务的「确认测试抓得住典型的错误」一步写了换一种实现时应该失败的测试。brief 点名的几种都在：
    - 集合通信（NumPy 模拟）：ring 的片差一、发送方向反了；recursive doubling 的伙伴不是 `rank ^ 2**k`、卡数不是 2 的幂时不处理（页面写明支持哪些 $N$，守卫拒绝其余的）；分层的节点内、跨节点两段对调，或跨节点那一段每张卡都做；梯度加了不除以 $N$、除了两次；各卡结果不同；原地改输入。
    - α-β 时间：ring 的带宽系数 $2(N-1)/N$ 写成 2 或 $(N-1)/N$；延迟项 $2(N-1)\alpha$ 和 $(N-1)\alpha$、$\log_2N\,\alpha$ 在算法之间对调；延迟主导和带宽主导的交点算错。
    - DDP 的桶：按前向而不是反向的顺序装；第一个桶的 1 MiB 和后面的 25 MiB 差一个参数；一个参数被拆到两个桶（DDP 不拆）；桶没满就开始通信；`no_sync()` 的累积每个 micro-batch 都 all-reduce。
    - 张量并行：列切和行切对调（拼接和相加）；行切以后的 all-reduce 丢了；GeLU 放在加起来以后（必须先列切）；每层前向、反向各两次 all-reduce 数错（$f$、$g$）；按词表切的交叉熵用本地的最大值而不是 all-reduce 以后的、指数和不加起来、目标 logit 的分片偏移差一；SP 的 all-gather 和 reduce-scatter 对调，或说它的通信量比 TP 大。
    - 激活值的显存（2205.05198 v1）：每层的常数 34 写成 24 或 10；注意力的 $5as/h$ 丢了或不除以 $t$；没有 SP 时 10 那一项也除以 $t$；选择性重算去掉的项不对；FlashAttention 去掉的比分数和 softmax 那几项多；字节和元素数混了。
    - 重算：每段前向的次数算成一次而不是两次；梯度只在第一步比；`use_reentrant` 不写；$\sqrt n$ 的段数取整的方向反了；原地改输入。
    - 图：每一条线、每一段、每一格、开关的每一档、图例对、读数的 key、读数行的次序和滑块的名字的对调；点亮的描边和填色一样；点亮的热区没有 `[data-hl-on]` 的一半；少一个 `\u00a0`。
  - 每张图和表都要在 1280×800 和 390×844 下、亮色和暗色主题下各看一遍（各任务「人工看一遍」那一步）。
- **修改已有文件：** 每处修改都写成「原文 / 改成」两个代码块。原文在文件里恰好出现一次，可能只是一行里的一段；代码块末尾的换行只是排版，不算在原文里。用编辑工具做精确替换，不要凭印象重写整段。「末尾追加（前面空一行）」是在文件末尾先加一个空行，再加代码块的内容和一个换行。本计划开始以前就有的原文对不上时，按「依赖已有页面的原文」一节处理。
- **网址：** 线上地址是 `/llm-knowledge/<module>/<id>/`，本地 preview 的 base 是 `/`。E2E 里写相对路径（`distributed/collectives-ddp/`）。
- **分支与提交：** 在 `plan-15a-distributed` 分支上工作（控制方从 `main` 建），每个任务一个提交，提交信息逐字使用任务里给的。`git add` 只加任务里列出的文件（不要 `git add -A`）。git 的用户名和 noreply 邮箱已经配好，不要改 git config。不要 push、不要合并，由控制方合并和部署。
- **评审快照：** 评审要拷一份树时，`node_modules` 用 `cp -cR` 克隆，不要软链，并删掉 `node_modules/.astro`；同时跑的两个评审用不同端口。

---

## File Structure

| 文件 | 职责 | 任务 |
|---|---|---|
| `src/lib/collectives.ts`、`src/components/viz/CollectivesExplorer.tsx`、`tests/unit/collectives.test.tsx`（新） | 两级的 α-β 模型下三种 all-reduce 的时间和交点、DDP 装桶和反向重叠的时间线、读数和几何（三条线的热区剪开，`clxBands`），collectives-ddp 的 Explorable | 1 |
| `src/styles/viz.css`（末尾追加） | `clx__`、`amx__` 各一节 | 1、5 |
| `solutions/distributed/collectives.py` + `test_collectives.py`（新） | 逐次发送地模拟 ring、recursive doubling、分层的 all-reduce，DDP 的装桶规则、通信排队、梯度累积和 `no_sync` 的语义、图的孪生（NumPy + `torch` CPU，必做；测试对 `torch` 2.12.0、2.15.0 的 `_compute_bucket_assignment_by_size`、`_BucketCapacityConfig` 和 DDP 的钩子顺序，不建进程组） | 2 |
| `src/content/topics/distributed/collectives-ddp.mdx`、`tests/e2e/collectives-ddp.spec.ts`（新） | 知识点内容和 E2E；模块的第一页 | 2 |
| `src/data/glossary.ts`（Task 2、4、6） | 新登记 `DP`、`NCCL`（Task 2）、`SP`（Task 4）、`HFU`（Task 6）；`DDP`、`TP` 的 `topic` 改到新页（`desc` 不动） | 2、4、6 |
| batch-size-noise-scale 的 MDX 和 spec（Task 2） | 「梯度累积」一条后面指向 collectives-ddp 的一句和 `related` | 2 |
| zero-fsdp 的 MDX（Task 2、3、4、6）和 spec（Task 3） | Task 2：`related` 和指向 collectives-ddp 的一句；Task 3：页内 12 处升级和 spec 的 4 个新测试；Task 4：指向 tensor-parallel 的一句（`related` 不动）；Task 6：指向 activation-recompute 的一句和 `related` | 2、3、4、6 |
| `solutions/distributed/tensor_parallel.py` + `test_tensor_parallel.py`（新） | Megatron 的列切和行切的 MLP、按头切的 attention、按词表切的嵌入和交叉熵、序列并行、每层的通信量和激活值（NumPy + `torch` CPU，必做；测试对不切的前向、`autograd` 的梯度、`torch` 的交叉熵和 tanh 近似的 GeLU，以及 `torch` 2.12.0、2.15.0 的 `ColwiseParallel`、`RowwiseParallel` 切 `nn.Linear` 的维度） | 4 |
| `src/content/topics/distributed/tensor-parallel.mdx`、`tests/e2e/tensor-parallel.spec.ts`（新） | 知识点内容（`Compare` 表）和 E2E；模块的第三页 | 4 |
| rl-frameworks 的 MDX 和 spec，collectives-ddp 的 MDX 和 spec（Task 4） | rl-frameworks 指向 tensor-parallel 的一句和两页的 `related` | 4 |
| `src/lib/act-memory.ts`、`src/components/viz/ActMemExplorer.tsx`、`tests/unit/act-memory.test.tsx`（新） | 2205.05198 v1 表 2 的每层激活值拆成五段、三个开关和两个滑块、读数和几何，activation-recompute 的 Explorable | 5 |
| `solutions/distributed/activation_recompute.py` + `test_activation_recompute.py`（新） | 每层激活值的五段、分段重算和 $\sqrt n$ 的段数、图的孪生（NumPy + `torch` CPU，必做；测试对 `torch` 2.12.0、2.15.0 的 `torch.utils.checkpoint`，`use_reentrant=False`） | 6 |
| `src/content/topics/distributed/activation-recompute.mdx`、`tests/e2e/activation-recompute.spec.ts`（新） | 知识点内容和 E2E；模块的第四页 | 6 |
| mlp-backprop 的 MDX，flash-attention、tensor-parallel 的 MDX 和 spec（Task 6） | mlp-backprop、tensor-parallel 指向 activation-recompute 的一句，三页的 `related`；tensor-parallel 的 spec 不再钉首页卡片 | 6 |
| `README.md` | 图组件清单（Task 1、5）、联动 key（Task 2、4、6）、手撕代码清单（Task 2、4、6） | 1–6 |

## Tasks

### Task 1: collectives-ddp 的 Explorable（`CollectivesExplorer`）

**推荐模型：** standard（三个新文件照抄；CSS 末尾追加；README 一处按原文替换）

**Files:**
- Create: `src/lib/collectives.ts`、`src/components/viz/CollectivesExplorer.tsx`、`tests/unit/collectives.test.tsx`
- Modify: `src/styles/viz.css`（末尾、14c 的 `bnx__` 一节后面追加 `clx__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`Explorable`、`Board`、全站的联动高亮（和 14c 的 `NoiseScaleExplorer` 一样的用法）。不读别的 lib：图是 α-β 模型的闭式，不和 `zero.ts`、`param-count.ts` 共用数，所以没有 `vi.doMock` 的测试。
- Produces：
  - `src/lib/collectives.ts`：常数 `CL_G`（每个节点 8 张卡）、`CL_ALPHA_I`（2 µs）、`CL_BETA_I`（每 MiB 5 µs）、`CL_ALPHA_O`（20 µs）、`CL_BETA_O`（每 MiB 30 µs）、`CL_NS`（`[16, 32, …, 1024]` 七档）、`CL_CAPS`（`[4, 16, 25, 64, 256]` MiB）、`CL_INIT`（`{ n: 2, cap: 2 }`：64 张卡、25 MiB）、`CL_SIZES`（`[16, 8]` 重复 6 次，按反向里就绪的顺序，共 144 MiB）、`CL_BWD`（反向每 MiB 30 µs）、`CL_DDP_N`（右边固定 64 张卡）、`CL_SMALL`（1/1024 MiB）、`CL_BIG`（1024 MiB）、`ClAlgo` 和 `CL_ALGOS`（`ring`、`rd`、`hier`）；`clTime(algo, n, m)`（µs）、`clCross(n)`（recursive doubling 和分层一样快的消息，MiB）、`clBest(n, m)`、`clBuckets(sizes, cap)`（整个张量放进去、不小于上限就关上）、`clTimeline(cap)`（`buckets` 的每一项是 `size`、`ready`、`start`、`end`、`algo`，还有 `bwd`、`comm`、`end`、`exposed`）、`clFmtTime(us)`（三位有效数字，µs、ms、s，只收 $[1, 10^9)$）、`clFmtSize(mib)`（只收 $[1, 1000)$）、`clReadouts(ni, ci)`（`n`、`cap`、`ringS`、`ringB`、`rdS`、`rdB`、`hierS`、`hierB`、`cross`、`buckets`、`sizes`、`bwd`、`comm`、`exposed` 十四个字符串）、`clCurve(algo, n)`（161 个点，log₂ 的步长 1/8）、几何 `CLX`（`W` 400、`H` 212，左右两块各 150 宽）和 `clxX`、`clxY`、`clxT`（三个坐标，越界就抛错）、`clxBands(n)`（三条线的热区，每条线上下各 `HB` = 6，靠近别的线时剪到两条线的中点，彼此不重叠）。
  - `src/components/viz/CollectivesExplorer.tsx`：命名导出 `CollectivesPlot({ ni, ci })`、默认导出 `CollectivesExplorer`（页面里用 `client:visible`），两个滑块的参数导出成 `CL_PARAMS`。滑块的 key 是 `n`、`cap`，名字是「卡数 N」「桶的上限」，取值写成那一档的数（`64`、`25 MiB`，单位前是不换行的空格）。
  - 联动 key：`ring`、`rd`、`hier`（左边的一条线和它的热区、一行读数）、`cross`（交点的圈、一行读数）、`bwd`（右边反向的各段、一行读数）、`comm`（通信的各段、一行读数）、`exposed`（反向结束以后的那一截、最后一行读数）。反向结束的竖线不在任何一组里。Task 2 的解法给 `ring`、`rd`、`hier`、`comm` 各挂一行代码，`cross`、`bwd`、`exposed` 不挂。
  - 类名（Task 2 的 E2E 用）：`clx`（`data-n`、`data-cap`，是那一档的数）、`clx__title`、`clx__frame`、`clx__grid`、`clx__ytick`、`clx__tick`、`clx__end`、`clx__set`（`--ring`、`--rd`、`--hier`、`--bwd`、`--comm`、`--exposed`、`--cross`）、`clx__hitband`、`clx__curve`（`--ring`、`--rd`、`--hier`）、`clx__seg`（`--bwd`、`--comm`，深浅交替的 `--a`、`--b`）、`clx__exposed`、`clx__hitring`、`clx__ring`、`clx__key`、`clx__pair`（七组和 `--end`）、`clx__swatch`、`clx__name`、`clx__read`、`clx__row-read`、`clx__note`，读数的 `b[data-v]`（`ringS`、`ringB`、`rdS`、`rdB`、`hierS`、`hierB`、`cross`、`bwd`、`buckets`、`sizes`、`comm`、`exposed`）。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/collectives.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import CollectivesExplorer, { CL_PARAMS, CollectivesPlot } from '../../src/components/viz/CollectivesExplorer';
import {
  CL_ALGOS,
  CL_ALPHA_I,
  CL_ALPHA_O,
  CL_BETA_I,
  CL_BETA_O,
  CL_BIG,
  CL_BWD,
  CL_CAPS,
  CL_DDP_N,
  CL_G,
  CL_INIT,
  CL_NS,
  CL_SIZES,
  CL_SMALL,
  CLX,
  clBest,
  clBuckets,
  clCross,
  clCurve,
  clFmtSize,
  clFmtTime,
  clReadouts,
  clTime,
  clTimeline,
  clxBands,
  clxT,
  clxX,
  clxY,
  type ClAlgo,
} from '../../src/lib/collectives';

const render = (ni: number, ci: number) => renderToStaticMarkup(<CollectivesPlot ni={ni} ci={ci} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const NB = '\u00a0';
// 每一档卡数（16 到 1024）的读数：ring、recursive doubling、分层在 1 KiB 和 1 GiB 时的时间，recursive doubling 和分层的交点
const TABLE_N = [
  '600 µs/58.2 ms/26.0 µs/46.1 ms/68.0 µs/12.9 ms/1.29 MiB',
  '1.24 ms/60.8 ms/46.1 µs/76.8 ms/148 µs/14.9 ms/1.68 MiB',
  '2.52 ms/63.0 ms/66.1 µs/108 ms/308 µs/16.0 ms/2.70 MiB',
  '5.08 ms/66.0 ms/86.1 µs/138 ms/628 µs/16.8 ms/4.55 MiB',
  '10.2 ms/71.4 ms/106 µs/169 ms/1.27 ms/17.7 ms/7.80 MiB',
  '20.4 ms/81.8 ms/126 µs/200 ms/2.55 ms/19.1 ms/13.5 MiB',
  '40.9 ms/102 ms/146 µs/231 ms/5.11 ms/21.7 ms/23.8 MiB',
];
// 每一档桶的上限（4、16、25、64、256 MiB）的读数：桶数/各桶的大小/反向/通信合计/反向结束以后还要等的时间
const TABLE_CAP = [
  '12/16、8、16、8、16、8、16、8、16、8、16、8/4.32 ms/5.90 ms/2.06 ms',
  '7/16、24、24、24、24、24、8/4.32 ms/4.36 ms/866 µs',
  '4/40、32、40、32/4.32 ms/3.44 ms/798 µs',
  '3/64、72、8/4.32 ms/3.13 ms/1.60 ms',
  '1/144/4.32 ms/2.51 ms/2.51 ms',
];
const left = (ni: number, ci: number) => {
  const r = clReadouts(ni, ci);
  return [r.ringS, r.ringB, r.rdS, r.rdB, r.hierS, r.hierB, r.cross].join('/').replaceAll(NB, ' ');
};
const right = (ni: number, ci: number) => {
  const r = clReadouts(ni, ci);
  return [r.buckets, r.sizes, r.bwd, r.comm, r.exposed].join('/').replaceAll(NB, ' ');
};
const pts = (a: ClAlgo, n: number) =>
  clCurve(a, n)
    .map(([m, t]) => `${clxX(m)},${clxY(t)}`)
    .join(' ');
/** 三位有效数字时离四舍五入的中点有多远（以最后一位为单位，0.5 是正好在一位上，0 是正好在中点上） */
const midDist = (x: number) => {
  const u = 10 ** (Math.floor(Math.log10(x)) - 2);
  const f = x / u - Math.floor(x / u);
  return Math.abs(f - 0.5);
};

describe('three all-reduce algorithms on a two-level α-β model (示意 constants)', () => {
  it('the settings, the constants and the sliders’ start: 64 GPUs, a 25 MiB bucket cap', () => {
    expect(CL_NS).toEqual([16, 32, 64, 128, 256, 512, 1024]);
    expect(CL_CAPS).toEqual([4, 16, 25, 64, 256]);
    expect(CL_INIT).toEqual({ n: 2, cap: 2 });
    expect([CL_NS[CL_INIT.n], CL_CAPS[CL_INIT.cap]]).toEqual([64, 25]);
    expect([CL_G, CL_ALPHA_I, CL_BETA_I, CL_ALPHA_O, CL_BETA_O, CL_BWD, CL_DDP_N, CL_SMALL, CL_BIG]).toEqual([8, 2, 5, 20, 30, 30, 64, 1 / 1024, 1024]);
    expect(CL_SIZES).toEqual([16, 8, 16, 8, 16, 8, 16, 8, 16, 8, 16, 8]);
    expect(CL_SIZES.reduce((s, x) => s + x, 0)).toBe(144);
    expect(CL_ALGOS).toEqual(['ring', 'rd', 'hier']);
  });

  it('each time is a latency term plus a bandwidth term linear in M, with the coefficients of the three algorithms', () => {
    for (const n of CL_NS) {
      const k = Math.log2(n / 8);
      // 两个 2 的幂的消息上 T(1) 和 T(2) 都是精确的二进制小数：延迟项是 2T(1) − T(2)，带宽项的系数是 T(2) − T(1)
      const lat = (a: ClAlgo) => 2 * clTime(a, n, 1) - clTime(a, n, 2);
      const bw = (a: ClAlgo) => clTime(a, n, 2) - clTime(a, n, 1);
      // ring：2(N − 1) 步，每步等跨节点的一跳；每张卡收发 2(N − 1)/N 条消息
      expect(lat('ring')).toBe(2 * (n - 1) * 20);
      expect(bw('ring')).toBe(((2 * (n - 1)) / n) * 30);
      // recursive doubling：节点内 log₂8 = 3 步、跨节点 log₂(N/8) 步，每步整条消息
      expect(lat('rd')).toBe(3 * 2 + k * 20);
      expect(bw('rd')).toBe(3 * 5 + k * 30);
      // 分层：节点内 reduce-scatter 和 all-gather 各 7 步、每步 M/8；跨节点 ring 2(N/8 − 1) 步，每步 (M/8)/(N/8) = M/N
      expect(lat('hier')).toBe(2 * 7 * 2 + 2 * (n / 8 - 1) * 20);
      expect(bw('hier')).toBe(((2 * 7) / 8) * 5 + ((2 * (n / 8 - 1)) / n) * 30);
    }
    // 16 卡（两个节点）时：ring 600 + 56.25 M，recursive doubling 26 + 45 M，分层 68 + 12.5 M（µs，M 按 MiB）
    expect([clTime('ring', 16, 4), clTime('rd', 16, 4), clTime('hier', 16, 4)]).toEqual([825, 206, 118]);
    // 分层在 g 个跨节点的环上各传 M/g：跨节点的带宽项是 ring 的 (N/8 − 1)/(N − 1)
    expect(clTime('hier', 1024, 1024) - clTime('hier', 1024, 0.5 ** 30)).toBeCloseTo((((2 * 7) / 8) * 5 + ((2 * 127) / 1024) * 30) * (1024 - 0.5 ** 30), 6);
  });

  it('recursive doubling wins small messages, the hierarchical one large ones, and the flat ring never wins', () => {
    for (const n of CL_NS) {
      const c = clCross(n);
      // 交点上两者相等：实测最多差 2.2 × 10⁻¹⁶（相对，一个 ulp），10⁻¹² 留余地
      expect(Math.abs(clTime('rd', n, c) / clTime('hier', n, c) - 1)).toBeLessThan(1e-12);
      expect(clTime('rd', n, c * 0.99)).toBeLessThan(clTime('hier', n, c * 0.99));
      expect(clTime('rd', n, c * 1.01)).toBeGreaterThan(clTime('hier', n, c * 1.01));
      expect(clBest(n, CL_SMALL)).toBe('rd');
      expect(clBest(n, CL_BIG)).toBe('hier');
      expect(clBest(n, c * 0.99)).toBe('rd');
      expect(clBest(n, c * 1.01)).toBe('hier');
      for (const [m, t] of clCurve('ring', n)) expect(t).toBeGreaterThan(Math.min(clTime('rd', n, m), clTime('hier', n, m)));
      // 1 KiB 时 ring 比分层慢，1 GiB 时 32 卡以上比 recursive doubling 快
      expect(clTime('ring', n, CL_SMALL)).toBeGreaterThan(clTime('hier', n, CL_SMALL));
      if (n >= 32) expect(clTime('ring', n, CL_BIG)).toBeLessThan(clTime('rd', n, CL_BIG));
    }
    expect(CL_NS.map(clCross).map((c) => Number(c.toFixed(4)))).toEqual([1.2923, 1.6825, 2.6983, 4.5463, 7.7995, 13.5408, 23.7634]);
    // 16 卡：交点是 (68 − 26)/(45 − 12.5) = 42/32.5 MiB
    expect(clCross(16)).toBeCloseTo(42 / 32.5, 14);
  });

  it('the guards on the GPU count, the message size and the algorithm', () => {
    for (const bad of [8, 12, 24, 1000, 16.5, NaN, Infinity]) {
      expect(() => clTime('ring', bad, 1)).toThrow(`the GPU count is a power of 2, at least 16 (two nodes of 8), got ${bad}`);
      expect(() => clCross(bad)).toThrow(`the GPU count is a power of 2, at least 16 (two nodes of 8), got ${bad}`);
    }
    expect(clTime('ring', 2048, 1)).toBe(2 * 2047 * (20 + 30 / 2048));
    for (const bad of [0, -1, NaN, Infinity]) expect(() => clTime('rd', 64, bad)).toThrow(`a message size must be a positive finite number of MiB, got ${bad}`);
    expect(() => clTime('tree' as ClAlgo, 64, 1)).toThrow('the algorithm is one of ring, rd, hier, got tree');
    expect(() => clCurve('tree' as ClAlgo, 64)).toThrow('the algorithm is one of ring, rd, hier, got tree');
  });
});

describe('DDP buckets on 64 GPUs', () => {
  it('a bucket takes whole tensors in order and closes once it reaches the cap (≥, not >)', () => {
    const sizes = (cap: number) => clBuckets(CL_SIZES, cap).map((b) => b.reduce((s, i) => s + CL_SIZES[i], 0));
    expect(CL_CAPS.map(sizes)).toEqual([[16, 8, 16, 8, 16, 8, 16, 8, 16, 8, 16, 8], [16, 24, 24, 24, 24, 24, 8], [40, 32, 40, 32], [64, 72, 8], [144]]);
    // 上限 16 时第一个张量正好 16，自成一桶；64 时前五个正好 64
    expect(clBuckets(CL_SIZES, 16)[0]).toEqual([0]);
    expect(clBuckets(CL_SIZES, 64)[0]).toEqual([0, 1, 2, 3, 4]);
    expect(clBuckets(CL_SIZES, 25)).toEqual([[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]]);
    // 比上限大的张量不拆开：自成一桶；最后不满的桶照样发
    expect(clBuckets([30, 1, 1], 25)).toEqual([[0], [1, 2]]);
    expect(clBuckets([1, 30, 2], 25)).toEqual([[0, 1], [2]]);
    expect(clBuckets([25], 25)).toEqual([[0]]);
    for (const bad of [0, -1, NaN, Infinity]) expect(() => clBuckets(CL_SIZES, bad)).toThrow(`a bucket cap must be a positive finite number of MiB, got ${bad}`);
    for (const bad of [[], [1, 0], [1, -2], [NaN], [Infinity]]) expect(() => clBuckets(bad, 25)).toThrow('the gradient sizes must be a non-empty list of positive finite numbers');
  });

  it('the timeline: a bucket starts when its last gradient is ready and the previous bucket is done', () => {
    const tl = clTimeline(25);
    expect(tl.buckets).toEqual([
      { size: 40, ready: 1200, start: 1200, end: 2120.5, algo: 'hier' },
      { size: 32, ready: 2160, start: 2160, end: 2958, algo: 'hier' },
      { size: 40, ready: 3360, start: 3360, end: 4280.5, algo: 'hier' },
      { size: 32, ready: 4320, start: 4320, end: 5118, algo: 'hier' },
    ]);
    expect([tl.bwd, tl.comm, tl.end, tl.exposed]).toEqual([4320, 3437, 5118, 798]);
    // 上限 4 MiB 时通信排队：第二个桶 720 µs 就绪，要等第一个桶 1033 µs 结束
    const q = clTimeline(4);
    expect(q.buckets.slice(0, 2)).toEqual([
      { size: 16, ready: 480, start: 480, end: 1033, algo: 'hier' },
      { size: 8, ready: 720, start: 1033, end: 1463.5, algo: 'hier' },
    ]);
    for (const cap of CL_CAPS) {
      const t = clTimeline(cap);
      let prev = 0;
      for (const b of t.buckets) {
        expect(b.start).toBe(Math.max(b.ready, prev));
        expect(b.end - b.start).toBe(clTime('hier', 64, b.size));
        // 桶都比 64 卡的交点（2.70 MiB）大，最快的都是分层
        expect(b.algo).toBe(clBest(64, b.size));
        prev = b.end;
      }
      expect(t.end).toBe(prev);
      expect(t.exposed).toBe(t.end - 4320);
      expect(t.comm).toBe(t.buckets.reduce((s, b) => s + b.end - b.start, 0));
      expect(t.buckets.at(-1)!.ready).toBe(4320);
    }
    // 暴露的通信随上限先降后升，25 MiB 最少
    expect(CL_CAPS.map((c) => clTimeline(c).exposed)).toEqual([2061, 866, 798, 1601, 2513]);
  });
});

describe('readouts', () => {
  it('the formats: three significant digits, µs below 1000, then ms, then s; the crossover in MiB', () => {
    expect([1, 26.0372, 999.4, 999.6, 1000, 4320, 999_400, 999_600, 2.5e6].map(clFmtTime)).toEqual([
      `1.00${NB}µs`,
      `26.0${NB}µs`,
      `999${NB}µs`,
      `1.00${NB}ms`,
      `1.00${NB}ms`,
      `4.32${NB}ms`,
      `999${NB}ms`,
      `1.00${NB}s`,
      `2.50${NB}s`,
    ]);
    for (const bad of [0.99, 1e9, NaN, -1]) expect(() => clFmtTime(bad)).toThrow(`a time in [1, 1e9) µs, got ${bad}`);
    expect([1, 2.698257, 23.76, 999.4].map(clFmtSize)).toEqual([`1.00${NB}MiB`, `2.70${NB}MiB`, `23.8${NB}MiB`, `999${NB}MiB`]);
    for (const bad of [0.99, 1000, NaN]) expect(() => clFmtSize(bad)).toThrow(`a size in [1, 1000) MiB, got ${bad}`);
  });

  it('every setting: the left readouts follow the GPU count, the right ones the bucket cap', () => {
    for (let ni = 0; ni < CL_NS.length; ni++)
      for (let ci = 0; ci < CL_CAPS.length; ci++) {
        expect(left(ni, ci)).toBe(TABLE_N[ni]);
        expect(right(ni, ci)).toBe(TABLE_CAP[ci]);
        const r = clReadouts(ni, ci);
        expect([r.n, r.cap]).toEqual([String(CL_NS[ni]), String(CL_CAPS[ci])]);
      }
    for (const bad of [-1, 7, 1.5, NaN]) expect(() => clReadouts(bad, 2)).toThrow(`the GPU switch is an integer in [0, 6], got ${bad}`);
    for (const bad of [-1, 5, 0.5, NaN]) expect(() => clReadouts(2, bad)).toThrow(`the bucket switch is an integer in [0, 4], got ${bad}`);
  });

  it('no readout sits near a rounding midpoint (at least 0.03 of the last digit away)', () => {
    const raw: number[] = [];
    for (const n of CL_NS) {
      for (const a of CL_ALGOS) raw.push(clTime(a, n, CL_SMALL), clTime(a, n, CL_BIG));
      raw.push(clCross(n));
    }
    for (const cap of CL_CAPS) {
      const t = clTimeline(cap);
      raw.push(t.comm, t.exposed, t.bwd);
    }
    // 毫秒的读数在 TypeScript 里先除以 1000：按除过的数量
    const shown = raw.map((x) => (x >= 999.5 && x < 1e6 ? x / 1000 : x));
    expect(Math.min(...shown.map(midDist))).toBeGreaterThan(0.03);
    expect(raw.length).toBe(7 * 7 + 5 * 3);
  });
});

describe('CollectivesPlot', () => {
  it('the geometry helpers, with their guards and the layout', () => {
    expect([2 ** -10, 2 ** -5, 1, 2 ** 5, 2 ** 10].map(clxX)).toEqual([34, 71.5, 109, 146.5, 184]);
    expect([10, 100, 1e3, 1e4, 1e5, 1e6].map(clxY)).toEqual([146, 121.2, 96.4, 71.6, 46.8, 22]);
    expect([0, 1200, 4320, 7000].map(clxT)).toEqual([236, 261.71, 328.57, 386]);
    for (const bad of [2 ** -10.01, 1025, NaN]) expect(() => clxX(bad)).toThrow(`a message size in [1/1024, 1024] MiB, got ${bad}`);
    for (const bad of [9.99, 1e6 + 1, NaN]) expect(() => clxY(bad)).toThrow(`a time in [10, 1e6] µs, got ${bad}`);
    for (const bad of [-1, 7001, NaN]) expect(() => clxT(bad)).toThrow(`a time in [0, 7000] µs, got ${bad}`);
    expect(CLX).toEqual({ W: 400, H: 212, LX: 34, LW: 150, RX: 236, RW: 150, XMIN: -10, XMAX: 10, YMIN: 1, YMAX: 6, TMAX: 7000, PY: 22, PH: 124, BWD_Y: 40, COMM_Y: 84, BAR_H: 14, EXP_Y: 110, HB: 6, TICK_Y: 157, NAME_Y: 169, LEGEND_Y: 189, LEGEND_Y2: 205 });
    // 左边横轴的「1 GiB」往左写，右端在框的右边 184；右边的纵轴名「反向」「通信」（9px，约宽 18）右对齐在 233，左端离 184 还有 30
    expect(CLX.LX + CLX.LW + 30 + 18 + 3).toBeLessThanOrEqual(CLX.RX);
    // 两个标题（10px，各 15、16 个字左右）都在自己那一格里
    expect(CLX.LX + 15 * 10).toBeLessThanOrEqual(CLX.RX);
    expect(CLX.RX + 15 * 10).toBeLessThanOrEqual(CLX.W);
    // 反向、通信两行和暴露的那一截一行一行往下，不重叠，都在框里
    expect(CLX.BWD_Y + CLX.BAR_H).toBeLessThan(CLX.COMM_Y);
    expect(CLX.COMM_Y + CLX.BAR_H).toBeLessThan(CLX.EXP_Y);
    expect(CLX.EXP_Y + 6).toBeLessThan(CLX.PY + CLX.PH);
    // 刻度的字框在框的下面；两行图例和横轴的名字、彼此都隔 14 以上，第二行的字框离画板的下边还要 2
    expect(CLX.TICK_Y - 9).toBeGreaterThan(CLX.PY + CLX.PH);
    expect(CLX.LEGEND_Y - CLX.NAME_Y).toBeGreaterThanOrEqual(16);
    expect(CLX.LEGEND_Y2 - CLX.LEGEND_Y).toBeGreaterThanOrEqual(14);
    expect(CLX.LEGEND_Y2 + 2.7 + 2).toBeLessThanOrEqual(CLX.H);
    // 所有时间都在纵轴里，右边的时间线在 7 ms 里
    for (const n of CL_NS) for (const a of CL_ALGOS) for (const [, t] of clCurve(a, n)) expect(t >= 10 && t <= 1e6).toBe(true);
    expect(Math.max(...CL_CAPS.map((c) => clTimeline(c).end))).toBe(6833);
  });

  it('the curves: 161 points from 1 KiB to 1 GiB, and the hit bands that never overlap', () => {
    for (const n of CL_NS) {
      for (const a of CL_ALGOS) {
        const c = clCurve(a, n);
        expect(c.length).toBe(161);
        expect(c[0]).toEqual([2 ** -10, clTime(a, n, 2 ** -10)]);
        expect(c[80]).toEqual([1, clTime(a, n, 1)]);
        expect(c[160]).toEqual([1024, clTime(a, n, 1024)]);
      }
      const bands = clxBands(n);
      const parse = (a: ClAlgo) => {
        const p = bands[a].split(' ').map((s) => s.split(',').map(Number));
        expect(p.length).toBe(322);
        return p.slice(0, 161).map(([x, top], i) => ({ x, top, bot: p[321 - i][1] }));
      };
      const b = Object.fromEntries(CL_ALGOS.map((a) => [a, parse(a)])) as Record<ClAlgo, { x: number; top: number; bot: number }[]>;
      const ys = Object.fromEntries(CL_ALGOS.map((a) => [a, clCurve(a, n).map(([, t]) => clxY(t))])) as Record<ClAlgo, number[]>;
      for (let i = 0; i < 161; i++)
        for (const a of CL_ALGOS) {
          const { x, top, bot } = b[a][i];
          expect(x).toBe(clxX(clCurve(a, n)[i][0]));
          // 带子包住自己的线，上下各不超过 6
          expect(top).toBeLessThanOrEqual(ys[a][i] + 1e-9);
          expect(bot).toBeGreaterThanOrEqual(ys[a][i] - 1e-9);
          expect(ys[a][i] - top).toBeLessThanOrEqual(CLX.HB + 1e-9);
          expect(bot - ys[a][i]).toBeLessThanOrEqual(CLX.HB + 1e-9);
          // 和别的带子不重叠
          for (const o of CL_ALGOS) if (o !== a) expect(Math.min(bot, b[o][i].bot) - Math.max(top, b[o][i].top)).toBeLessThanOrEqual(1e-9);
        }
      // 每块热区都有面积：一半以上的点上宽度不小于 4
      for (const a of CL_ALGOS) expect(b[a].filter(({ top, bot }) => bot - top >= 4).length).toBeGreaterThan(80);
    }
  });

  it('the frames, the grid, the ticks, the titles and the row names', () => {
    const h = render(2, 2);
    expect(h).toContain('<text class="clx__title" x="34" y="16">64 卡 all-reduce 的时间</text><text class="clx__title" x="236" y="16">64 卡上的 DDP：反向和通信</text>');
    expect(render(6, 0)).toContain('<text class="clx__title" x="34" y="16">1024 卡 all-reduce 的时间</text><text class="clx__title" x="236" y="16">64 卡上的 DDP：反向和通信</text>');
    expect(h).toContain(
      '<rect class="clx__frame" x="34" y="22" width="150" height="124"></rect><line class="clx__grid" x1="34" y1="121.2" x2="184" y2="121.2"></line><line class="clx__grid" x1="34" y1="96.4" x2="184" y2="96.4"></line><line class="clx__grid" x1="34" y1="71.6" x2="184" y2="71.6"></line><line class="clx__grid" x1="34" y1="46.8" x2="184" y2="46.8"></line><rect class="clx__frame" x="236" y="22" width="150" height="124"></rect>',
    );
    expect([...h.matchAll(/class="clx__ytick" x="([^"]+)" y="([^"]+)" text-anchor="end">([^<]*)</g)].map((m) => `${m[3]}@${m[1]},${m[2]}`)).toEqual([
      '10 µs@31,149',
      '0.1 ms@31,124.2',
      '1 ms@31,99.4',
      '10 ms@31,74.6',
      '0.1 s@31,49.8',
      '1 s@31,25',
      '反向@233,50',
      '通信@233,94',
    ]);
    expect([...h.matchAll(/class="clx__tick" x="([^"]+)" y="([^"]+)" text-anchor="(\w+)">([^<]*)</g)].map((m) => `${m[4]}@${m[1]},${m[2]} ${m[3]}`)).toEqual([
      '1 KiB@34,157 start',
      '1 MiB@109,157 middle',
      '1 GiB@184,157 end',
      '0 ms@236,157 start',
      '2 ms@278.86,157 middle',
      '4 ms@321.71,157 middle',
      '6 ms@364.57,157 middle',
      '每张卡的消息（对数刻度）@109,169 middle',
      '时间@311,169 middle',
    ]);
  });

  it('the groups in drawing order: ring, rd, hier, bwd, comm, exposed, and cross last; the backward end outside every group', () => {
    for (let ni = 0; ni < CL_NS.length; ni++)
      for (let ci = 0; ci < CL_CAPS.length; ci++) {
        const n = CL_NS[ni];
        const tl = clTimeline(CL_CAPS[ci]);
        const bands = clxBands(n);
        const curves = CL_ALGOS.map((a) => `<g class="clx__set clx__set--${a}" data-hl="${a}"><polygon class="clx__hitband" points="${bands[a]}"></polygon><polyline class="clx__curve clx__curve--${a}" points="${pts(a, n)}"></polyline></g>`).join('');
        let prev = 0;
        const bwd = tl.buckets
          .map((b, i) => {
            const x0 = clxT(prev);
            prev = b.ready;
            return `<rect class="clx__seg clx__seg--bwd clx__seg--${i % 2 ? 'b' : 'a'}" x="${x0}" y="40" width="${Number((clxT(b.ready) - x0).toFixed(2))}" height="14"></rect>`;
          })
          .join('');
        const comm = tl.buckets.map((b, i) => `<rect class="clx__seg clx__seg--comm clx__seg--${i % 2 ? 'b' : 'a'}" x="${clxT(b.start)}" y="84" width="${Number((clxT(b.end) - clxT(b.start)).toFixed(2))}" height="14"></rect>`).join('');
        const exp = `<rect class="clx__exposed" x="328.57" y="110" width="${Number((clxT(tl.end) - 328.57).toFixed(2))}" height="6"></rect>`;
        const c = clCross(n);
        const cross = `<circle class="clx__hitring" cx="${clxX(c)}" cy="${clxY(clTime('rd', n, c))}" r="7"></circle><circle class="clx__ring" cx="${clxX(c)}" cy="${clxY(clTime('rd', n, c))}" r="4"></circle>`;
        expect(render(ni, ci)).toContain(
          `通信</text><line class="clx__end" x1="328.57" y1="22" x2="328.57" y2="146"></line>${curves}<g class="clx__set clx__set--bwd" data-hl="bwd">${bwd}</g><g class="clx__set clx__set--comm" data-hl="comm">${comm}</g><g class="clx__set clx__set--exposed" data-hl="exposed">${exp}</g><g class="clx__set clx__set--cross" data-hl="cross">${cross}</g><g class="clx__key">`,
        );
      }
    // 默认（64 卡、25 MiB）：四个桶的反向段从 236 起接着画，通信段在各自就绪的地方开始，暴露的那一截从 4.32 ms 到 5.118 ms
    const h = render(2, 2);
    expect(h).toContain(
      '<rect class="clx__seg clx__seg--bwd clx__seg--a" x="236" y="40" width="25.71" height="14"></rect><rect class="clx__seg clx__seg--bwd clx__seg--b" x="261.71" y="40" width="20.58" height="14"></rect><rect class="clx__seg clx__seg--bwd clx__seg--a" x="282.29" y="40" width="25.71" height="14"></rect><rect class="clx__seg clx__seg--bwd clx__seg--b" x="308" y="40" width="20.57" height="14"></rect>',
    );
    expect(h).toContain(
      '<rect class="clx__seg clx__seg--comm clx__seg--a" x="261.71" y="84" width="19.73" height="14"></rect><rect class="clx__seg clx__seg--comm clx__seg--b" x="282.29" y="84" width="17.1" height="14"></rect><rect class="clx__seg clx__seg--comm clx__seg--a" x="308" y="84" width="19.73" height="14"></rect><rect class="clx__seg clx__seg--comm clx__seg--b" x="328.57" y="84" width="17.1" height="14"></rect>',
    );
    expect(h).toContain('<rect class="clx__exposed" x="328.57" y="110" width="17.1" height="6"></rect>');
    expect(h).toContain('<circle class="clx__ring" cx="119.74" cy="107.73" r="4"></circle>');
    // 交点随卡数右移：16 卡 1.29 MiB，1024 卡 23.8 MiB
    expect([0, 6].map((ni) => /<circle class="clx__ring" cx="([^"]+)"/.exec(render(ni, 2))?.[1])).toEqual(['111.77', '143.28']);
  });

  it('the legend pairs in two rows, and each key on one figure group and one readout row', () => {
    const h = render(2, 2);
    expect(h).toContain(
      '<g class="clx__key"><g class="clx__pair clx__pair--ring"><line class="clx__swatch clx__curve clx__curve--ring" x1="4" y1="186" x2="16" y2="186"></line><text class="clx__name" x="20" y="189">ring</text></g><g class="clx__pair clx__pair--rd"><line class="clx__swatch clx__curve clx__curve--rd" x1="48" y1="186" x2="60" y2="186"></line><text class="clx__name" x="64" y="189">recursive doubling</text></g><g class="clx__pair clx__pair--hier"><line class="clx__swatch clx__curve clx__curve--hier" x1="170" y1="186" x2="182" y2="186"></line><text class="clx__name" x="186" y="189">分层</text></g><g class="clx__pair clx__pair--cross"><circle class="clx__swatch clx__ring" cx="226" cy="186" r="3"></circle><text class="clx__name" x="236" y="189">交点</text></g><g class="clx__pair clx__pair--bwd"><rect class="clx__swatch clx__seg clx__seg--bwd clx__seg--a" x="4" y="197" width="12" height="8"></rect><text class="clx__name" x="20" y="205">反向</text></g><g class="clx__pair clx__pair--comm"><rect class="clx__swatch clx__seg clx__seg--comm clx__seg--a" x="54" y="197" width="12" height="8"></rect><text class="clx__name" x="70" y="205">通信</text></g><g class="clx__pair clx__pair--exposed"><rect class="clx__swatch clx__exposed" x="104" y="199" width="12" height="5"></rect><text class="clx__name" x="120" y="205">反向结束后的通信</text></g><g class="clx__pair clx__pair--end"><line class="clx__swatch clx__end" x1="220" y1="197" x2="220" y2="206"></line><text class="clx__name" x="230" y="205">反向结束</text></g></g>',
    );
    for (const [ni, ci] of [[2, 2], [0, 0], [6, 4]]) {
      const r = render(ni, ci);
      for (const key of ['ring', 'rd', 'hier', 'cross', 'bwd', 'comm', 'exposed']) expect(count(r, new RegExp(`data-hl="${key}"`, 'g'))).toBe(2);
      expect(count(r, /data-hl=/g)).toBe(14);
      expect(count(r, /class="clx__hitband"/g)).toBe(3);
      expect(count(r, /class="clx__hitring"/g)).toBe(1);
      expect(count(r, /class="clx__end"/g)).toBe(1);
      expect(count(r, /<text /g)).toBe(2 + 8 + 9 + 8);
      expect(r).not.toContain('<!--');
    }
    expect(count(render(2, 0), /class="clx__seg clx__seg--comm/g)).toBe(12);
    expect(count(render(2, 4), /class="clx__seg clx__seg--bwd/g)).toBe(1);
  });

  it('the readout rows carry their keys and the numbers, and the aria-label says the same', () => {
    const h = render(2, 2);
    expect(['ringS', 'ringB', 'rdS', 'rdB', 'hierS', 'hierB', 'cross', 'bwd', 'buckets', 'sizes', 'comm', 'exposed'].map((k) => v(h, k))).toEqual([
      `2.52${NB}ms`,
      `63.0${NB}ms`,
      `66.1${NB}µs`,
      `108${NB}ms`,
      `308${NB}µs`,
      `16.0${NB}ms`,
      `2.70${NB}MiB`,
      `4.32${NB}ms`,
      '4',
      '40、32、40、32',
      `3.44${NB}ms`,
      `798${NB}µs`,
    ]);
    expect(h).toContain(`<p class="clx__row-read" data-hl="ring">ring：1${NB}KiB 时 <b data-v="ringS">2.52${NB}ms</b>，1${NB}GiB 时 <b data-v="ringB">63.0${NB}ms</b></p>`);
    expect(h).toContain(`<p class="clx__row-read" data-hl="rd">recursive doubling：<b data-v="rdS">66.1${NB}µs</b>、<b data-v="rdB">108${NB}ms</b></p>`);
    expect(h).toContain(`<p class="clx__row-read" data-hl="hier">分层：<b data-v="hierS">308${NB}µs</b>、<b data-v="hierB">16.0${NB}ms</b></p>`);
    expect(h).toContain(`<p class="clx__row-read" data-hl="cross">消息小于 <b data-v="cross">2.70${NB}MiB</b> 时 recursive doubling 最快，再大分层最快</p>`);
    expect(h).toContain(`<p class="clx__row-read" data-hl="bwd">反向 <b data-v="bwd">4.32${NB}ms</b>，梯度装进 <b data-v="buckets">4</b> 个桶：<b data-v="sizes">40、32、40、32</b>${NB}MiB</p>`);
    expect(h).toContain(`<p class="clx__row-read" data-hl="comm">通信合计 <b data-v="comm">3.44${NB}ms</b>（这些桶在 64 卡上都是分层最快）</p>`);
    expect(h).toContain(`<p class="clx__row-read" data-hl="exposed">反向结束以后还要等 <b data-v="exposed">798${NB}µs</b></p>`);
    expect([...h.matchAll(/<p class="clx__row-read" data-hl="(\w+)"/g)].map((m) => m[1])).toEqual(['ring', 'rd', 'hier', 'cross', 'bwd', 'comm', 'exposed']);
    expect(h).toContain(`aria-label="64 张卡：消息小于 2.70${NB}MiB 时 recursive doubling 最快，再大分层最快；64 张卡、桶的上限 25 MiB 时 4 个桶，通信合计 3.44${NB}ms，反向结束以后还要等 798${NB}µs"`);
    expect(h).toContain('<div class="clx" data-n="64" data-cap="25">');
    const lo = render(0, 0);
    expect(['ringS', 'rdS', 'hierB', 'cross', 'buckets', 'exposed'].map((k) => v(lo, k))).toEqual([`600${NB}µs`, `26.0${NB}µs`, `12.9${NB}ms`, `1.29${NB}MiB`, '12', `2.06${NB}ms`]);
    expect(lo).toContain('<div class="clx" data-n="16" data-cap="4">');
    const hi = render(6, 4);
    expect(['ringB', 'rdB', 'hierB', 'cross', 'buckets', 'sizes', 'exposed'].map((k) => v(hi, k))).toEqual([`102${NB}ms`, `231${NB}ms`, `21.7${NB}ms`, `23.8${NB}MiB`, '1', '144', `2.51${NB}ms`]);
  });

  it('the explorer starts at 64 GPUs with a 25 MiB cap, with the two slider labels and the note', () => {
    const html = renderToStaticMarkup(<CollectivesExplorer />);
    expect(html).toContain('<figure class="viz-explorable" aria-label="all-reduce 的算法和 DDP 的桶：拖动卡数看三种算法的时间怎样变，拖动桶的上限看通信怎样和反向重叠">');
    expect(html).toContain(
      '<p class="clx__note">示意：两级的 α-β 模型，常数是随手取的，不是哪一种硬件的实测。每个节点 8 张卡，每张卡有自己的一条跨节点链路；一条消息在节点内要 2 µs 加上每 MiB 5 µs，跨节点要 20 µs 加上每 MiB 30 µs。ring 是一个串起所有卡的环，每一步都要等跨节点的那一跳；recursive doubling 先在节点内走 3 步、再跨节点走 log₂(N/8) 步，每步交换整条消息；分层先在节点内 reduce-scatter，再让 8 个跨节点的环各 all-reduce 自己那 1/8，最后在节点内 all-gather。右边固定 64 张卡：一个玩具模型的 12 个梯度张量（每层 MLP 16 MiB、attention 8 MiB，共 6 层）按反向里就绪的顺序装桶，整个张量放进去，装到不小于上限就关上，所有桶用同一个上限；反向每 MiB 梯度 30 µs，一个桶的梯度算完就开始 all-reduce，用 64 卡上最快的那种，通信排成一队。读数按这个模型精确算出，取三位有效数字。</p>',
    );
    expect([...html.matchAll(/<span>([^<]*)<\/span>/g)].map((m) => m[1])).toEqual(['卡数 N', '桶的上限']);
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((m) => m[1])).toEqual(['64', `25${NB}MiB`]);
    expect(html).toContain('<div class="clx" data-n="64" data-cap="25">');
    expect(html).not.toContain('<!--');
  });

  it('CL_PARAMS: the GPU and bucket-cap sliders, with every step’s format', () => {
    expect(CL_PARAMS.some((q) => 'step' in q)).toBe(false);
    expect(CL_PARAMS.map((q) => [q.key, q.label, q.min, q.max, q.initial])).toEqual([
      ['n', '卡数 N', 0, 6, 2],
      ['cap', '桶的上限', 0, 4, 2],
    ]);
    expect(CL_NS.map((_, i) => CL_PARAMS[0].format(i))).toEqual(['16', '32', '64', '128', '256', '512', '1024']);
    expect(CL_CAPS.map((_, i) => CL_PARAMS[1].format(i))).toEqual([`4${NB}MiB`, `16${NB}MiB`, `25${NB}MiB`, `64${NB}MiB`, `256${NB}MiB`]);
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/collectives.test.tsx`
Expected：失败，报找不到 `../../src/components/viz/CollectivesExplorer`（文件还不存在）。

- [ ] **Step 3: 三种算法的时间、桶和几何**

新建 `src/lib/collectives.ts`：

```ts
/**
 * collectives-ddp 的图（示意）：两级的 α-β 模型下三种 all-reduce 的时间，和 64 卡上 DDP 的桶怎样和反向重叠。
 * 每个节点 g = 8 张卡、共 N/g 个节点，每张卡有自己的一条跨节点链路。一条消息在节点内要 α_i = 2 µs 加上每 MiB 5 µs，
 * 跨节点要 α_o = 20 µs 加上每 MiB 30 µs（β 按每 MiB 的微秒数写；常数是示意，不是哪一种硬件的实测）。M 是每张卡上要 all-reduce 的字节数（MiB）。
 * ring 是一个串起所有 N 张卡的环，每一步每张卡发 M/N，要等环上跨节点的那一跳，共 2(N − 1)(α_o + Mβ_o/N)。
 * recursive doubling 第 k 步和 rank ^ 2^k 交换整条消息、相加；前 log₂g 步的伙伴在同一个节点里，后 log₂(N/g) 步跨节点，共
 * log₂g·(α_i + Mβ_i) + log₂(N/g)·(α_o + Mβ_o)。
 * 分层是节点内 ring reduce-scatter，再在 g 个跨节点的 ring 上各 all-reduce 自己那 M/g，最后节点内 ring all-gather，共
 * 2(g − 1)(α_i + Mβ_i/g) + 2(N/g − 1)(α_o + Mβ_o/N)。
 * 右边的 DDP：梯度按反向里就绪的顺序（12 个张量，一层的 MLP 16 MiB、attention 8 MiB，共 6 层 144 MiB）装桶，一个桶装进整个张量、装到不小于上限就关上；
 * 反向每 MiB 梯度 30 µs，一个桶的梯度全部算完就开始 all-reduce，用 64 卡上三种里最快的那种，通信排成一队：开始 = max(就绪, 上一个桶结束)。
 */
export const CL_G = 8;
/** 节点内、跨节点的 α（µs）和 β（每 MiB 的 µs） */
export const CL_ALPHA_I = 2;
export const CL_BETA_I = 5;
export const CL_ALPHA_O = 20;
export const CL_BETA_O = 30;
/** 卡数的七档：2 到 128 个节点 */
export const CL_NS: readonly number[] = [16, 32, 64, 128, 256, 512, 1024];
/** 桶的上限（MiB）的五档；25 是 `torch` 2.12.0 和 2.15.0 的 DDP 的默认值 */
export const CL_CAPS: readonly number[] = [4, 16, 25, 64, 256];
/** 两个滑块的初值（档的序号，0 起）：64 卡，桶的上限 25 MiB */
export const CL_INIT = { n: 2, cap: 2 } as const;
/** 右边的玩具模型：梯度就绪的顺序（反向从最后一层往前），每层先 MLP（16 MiB）、再 attention（8 MiB） */
export const CL_SIZES: readonly number[] = [16, 8, 16, 8, 16, 8, 16, 8, 16, 8, 16, 8];
/** 反向每 MiB 梯度的时间（µs） */
export const CL_BWD = 30;
/** 右边固定的卡数 */
export const CL_DDP_N = 64;
/** 读数里的两种消息大小：1 KiB 和 1 GiB（MiB） */
export const CL_SMALL = 1 / 1024;
export const CL_BIG = 1024;

export type ClAlgo = 'ring' | 'rd' | 'hier';
export const CL_ALGOS: readonly ClAlgo[] = ['ring', 'rd', 'hier'];

function checkN(n: number) {
  if (!(Number.isInteger(n) && n >= 2 * CL_G && Number.isInteger(Math.log2(n)))) throw new Error(`the GPU count is a power of 2, at least 16 (two nodes of 8), got ${n}`);
}
function checkM(m: number) {
  if (!(Number.isFinite(m) && m > 0)) throw new Error(`a message size must be a positive finite number of MiB, got ${m}`);
}

/** 一次 all-reduce 的时间（µs）：n 张卡，每张卡 m MiB */
export function clTime(algo: ClAlgo, n: number, m: number): number {
  checkN(n);
  checkM(m);
  const nodes = n / CL_G;
  if (algo === 'ring') return 2 * (n - 1) * (CL_ALPHA_O + (m * CL_BETA_O) / n);
  if (algo === 'rd') return Math.log2(CL_G) * (CL_ALPHA_I + m * CL_BETA_I) + Math.log2(nodes) * (CL_ALPHA_O + m * CL_BETA_O);
  if (algo === 'hier') return 2 * (CL_G - 1) * (CL_ALPHA_I + (m * CL_BETA_I) / CL_G) + 2 * (nodes - 1) * (CL_ALPHA_O + (m * CL_BETA_O) / n);
  throw new Error(`the algorithm is one of ring, rd, hier, got ${algo}`);
}

/** recursive doubling 和分层一样快的消息大小（MiB）：延迟项之差除以带宽项之差；比它小 recursive doubling 快，比它大分层快 */
export function clCross(n: number): number {
  checkN(n);
  const nodes = n / CL_G;
  const lat = 2 * (CL_G - 1) * CL_ALPHA_I + 2 * (nodes - 1) * CL_ALPHA_O - (Math.log2(CL_G) * CL_ALPHA_I + Math.log2(nodes) * CL_ALPHA_O);
  const bw = Math.log2(CL_G) * CL_BETA_I + Math.log2(nodes) * CL_BETA_O - ((2 * (CL_G - 1) * CL_BETA_I) / CL_G + (2 * (nodes - 1) * CL_BETA_O) / n);
  return lat / bw;
}

/** 最快的那种（不会相等：图里的七档卡数、桶的大小都不在交点上） */
export function clBest(n: number, m: number): ClAlgo {
  const t = CL_ALGOS.map((a) => clTime(a, n, m));
  return CL_ALGOS[t.indexOf(Math.min(...t))];
}

/** 装桶：按给的顺序把整个张量放进当前的桶，桶的大小不小于上限就关上；返回每个桶里张量的序号 */
export function clBuckets(sizes: readonly number[], cap: number): number[][] {
  if (!(Number.isFinite(cap) && cap > 0)) throw new Error(`a bucket cap must be a positive finite number of MiB, got ${cap}`);
  if (sizes.length === 0 || !sizes.every((s) => Number.isFinite(s) && s > 0)) throw new Error('the gradient sizes must be a non-empty list of positive finite numbers');
  const out: number[][] = [];
  let cur: number[] = [];
  let total = 0;
  sizes.forEach((s, i) => {
    cur.push(i);
    total += s;
    if (total >= cap) {
      out.push(cur);
      cur = [];
      total = 0;
    }
  });
  if (cur.length > 0) out.push(cur);
  return out;
}

export interface ClBucket {
  size: number;
  ready: number;
  start: number;
  end: number;
  algo: ClAlgo;
}
export interface ClTimeline {
  buckets: ClBucket[];
  bwd: number;
  comm: number;
  end: number;
  exposed: number;
}
/** 右边的时间线：每个桶的梯度在它最后一个张量算完时就绪，通信排成一队 */
export function clTimeline(cap: number): ClTimeline {
  const groups = clBuckets(CL_SIZES, cap);
  let ready = 0;
  let end = 0;
  let comm = 0;
  const buckets = groups.map((g) => {
    const size = g.reduce((s, i) => s + CL_SIZES[i], 0);
    ready += size * CL_BWD;
    const algo = clBest(CL_DDP_N, size);
    const t = clTime(algo, CL_DDP_N, size);
    const start = Math.max(ready, end);
    end = start + t;
    comm += t;
    return { size, ready, start, end, algo };
  });
  const bwd = CL_SIZES.reduce((s, x) => s + x, 0) * CL_BWD;
  return { buckets, bwd, comm, end, exposed: end - bwd };
}

/** 时间的读数：三位有效数字，小于 1000 µs 写 µs，再大写 ms，到 1000 ms 写 s；只收 [1 µs, 1000 s) */
export function clFmtTime(us: number): string {
  if (!(us >= 1 && us < 1e9)) throw new Error(`a time in [1, 1e9) µs, got ${us}`);
  if (Number(us.toPrecision(3)) < 1000) return `${us.toPrecision(3)}\u00a0µs`;
  const ms = us / 1000;
  if (Number(ms.toPrecision(3)) < 1000) return `${ms.toPrecision(3)}\u00a0ms`;
  return `${(ms / 1000).toPrecision(3)}\u00a0s`;
}
/** 消息大小的读数（交点）：三位有效数字的 MiB；图里的交点在 1.29 到 23.8 MiB，只收 [1, 1000) */
export function clFmtSize(mib: number): string {
  if (!(mib >= 1 && mib < 1000)) throw new Error(`a size in [1, 1000) MiB, got ${mib}`);
  return `${mib.toPrecision(3)}\u00a0MiB`;
}

export interface ClReadouts {
  n: string;
  cap: string;
  ringS: string;
  ringB: string;
  rdS: string;
  rdB: string;
  hierS: string;
  hierB: string;
  cross: string;
  buckets: string;
  sizes: string;
  bwd: string;
  comm: string;
  exposed: string;
}
/** 读数：左边三种算法在 1 KiB 和 1 GiB 时的时间和两者的交点（随卡数变），右边 64 卡上的桶、反向、通信合计和反向结束以后还要等的时间（随桶的上限变） */
export function clReadouts(ni: number, ci: number): ClReadouts {
  const n = CL_NS[ni];
  const cap = CL_CAPS[ci];
  if (n === undefined) throw new Error(`the GPU switch is an integer in [0, 6], got ${ni}`);
  if (cap === undefined) throw new Error(`the bucket switch is an integer in [0, 4], got ${ci}`);
  const tl = clTimeline(cap);
  return {
    n: String(n),
    cap: String(cap),
    ringS: clFmtTime(clTime('ring', n, CL_SMALL)),
    ringB: clFmtTime(clTime('ring', n, CL_BIG)),
    rdS: clFmtTime(clTime('rd', n, CL_SMALL)),
    rdB: clFmtTime(clTime('rd', n, CL_BIG)),
    hierS: clFmtTime(clTime('hier', n, CL_SMALL)),
    hierB: clFmtTime(clTime('hier', n, CL_BIG)),
    cross: clFmtSize(clCross(n)),
    buckets: String(tl.buckets.length),
    sizes: tl.buckets.map((b) => String(b.size)).join('、'),
    bwd: clFmtTime(tl.bwd),
    comm: clFmtTime(tl.comm),
    exposed: clFmtTime(tl.exposed),
  };
}

export const CLX = {
  W: 400,
  H: 212,
  LX: 34,
  LW: 150,
  RX: 236,
  RW: 150,
  /** 左边的横轴是 log₂(M/MiB)，从 −10 到 10（1 KiB 到 1 GiB）；纵轴是 log₁₀(T/µs)，从 1 到 6（10 µs 到 1 s） */
  XMIN: -10,
  XMAX: 10,
  YMIN: 1,
  YMAX: 6,
  /** 右边横轴：0 到 7 ms */
  TMAX: 7000,
  PY: 22,
  PH: 124,
  /** 右边两行（反向、通信）的上沿和高，暴露的通信画在通信那一行下面 */
  BWD_Y: 40,
  COMM_Y: 84,
  BAR_H: 14,
  EXP_Y: 110,
  /** 热区：每条线上下各 6，碰到相邻的线就剪到两条线的中点 */
  HB: 6,
  TICK_Y: 157,
  NAME_Y: 169,
  LEGEND_Y: 189,
  LEGEND_Y2: 205,
} as const;

const fix = (x: number) => Number(x.toFixed(2));
/** 左边：消息大小（MiB，log₂）的横坐标 */
export function clxX(m: number): number {
  if (!(m >= 2 ** CLX.XMIN && m <= 2 ** CLX.XMAX)) throw new Error(`a message size in [1/1024, 1024] MiB, got ${m}`);
  return fix(CLX.LX + ((Math.log2(m) - CLX.XMIN) * CLX.LW) / (CLX.XMAX - CLX.XMIN));
}
/** 左边：时间（µs，log₁₀）的纵坐标 */
export function clxY(us: number): number {
  if (!(us >= 10 ** CLX.YMIN && us <= 10 ** CLX.YMAX)) throw new Error(`a time in [10, 1e6] µs, got ${us}`);
  return fix(CLX.PY + ((CLX.YMAX - Math.log10(us)) * CLX.PH) / (CLX.YMAX - CLX.YMIN));
}
/** 右边：时间（µs）的横坐标 */
export function clxT(us: number): number {
  if (!(us >= 0 && us <= CLX.TMAX)) throw new Error(`a time in [0, 7000] µs, got ${us}`);
  return fix(CLX.RX + (us * CLX.RW) / CLX.TMAX);
}
/** 一条曲线：log₂M = −10, −9.875, …, 10（161 个点）处的时间，返回 [M, µs] */
export function clCurve(algo: ClAlgo, n: number): [number, number][] {
  if (!CL_ALGOS.includes(algo)) throw new Error(`the algorithm is one of ring, rd, hier, got ${algo}`);
  return Array.from({ length: 161 }, (_, i) => {
    const m = 2 ** (CLX.XMIN + i / 8);
    return [m, clTime(algo, n, m)];
  });
}
/** 三条线的热区：每条线上下各 HB 的带子，和相邻的线靠得更近时剪到两条线的中点（相等的地方带子宽 0），所以三块热区不重叠 */
export function clxBands(n: number): Record<ClAlgo, string> {
  const ys = Object.fromEntries(CL_ALGOS.map((a) => [a, clCurve(a, n).map(([, t]) => clxY(t))])) as Record<ClAlgo, number[]>;
  const xs = clCurve('ring', n).map(([m]) => clxX(m));
  const r3 = (v: number) => Number(v.toFixed(3));
  const out = {} as Record<ClAlgo, string>;
  for (const a of CL_ALGOS) {
    const top: number[] = [];
    const bot: number[] = [];
    xs.forEach((_, i) => {
      const y = ys[a][i];
      const others = CL_ALGOS.filter((b) => b !== a).map((b) => ys[b][i]);
      top.push(r3(Math.max(y - CLX.HB, ...others.filter((v) => v <= y).map((v) => (v + y) / 2))));
      bot.push(r3(Math.min(y + CLX.HB, ...others.filter((v) => v >= y).map((v) => (v + y) / 2))));
    });
    const pts = [...xs.map((x, i) => [x, top[i]]), ...xs.map((x, i) => [x, bot[i]]).reverse()];
    out[a] = pts.map(([x, y]) => `${x},${y}`).join(' ');
  }
  return out;
}
```

图是示意：两级的 α-β 模型，常数是随手取的（节点内一条消息 2 µs 加上每 MiB 5 µs，跨节点 20 µs 加上每 MiB 30 µs），不是哪一种硬件的实测。七档卡数都是 2 的幂，`clTime` 的式子和 Task 2 的 `allreduce_time` 一样；左边的读数取 1 KiB 和 1 GiB 两个消息，右边五档桶的上限给出 12、7、4、3、1 个桶，反向结束以后还要等的时间在 25 MiB 时最少（2.06 ms、866 µs、798 µs、1.60 ms、2.51 ms）。所有读数都取三位有效数字，单元测试核对过它们离进位的中点在末位的 0.03 以外。Task 2 的 pytest 用 Python 孪生把 35 种设定的读数和本文件逐个对上。

- [ ] **Step 4: 组件**

新建 `src/components/viz/CollectivesExplorer.tsx`：

```tsx
import { CL_ALGOS, CL_CAPS, CL_DDP_N, CL_INIT, CL_NS, CLX, clCross, clCurve, clReadouts, clTime, clTimeline, clxBands, clxT, clxX, clxY, type ClAlgo } from '../../lib/collectives';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

/** 左边横轴标 1 KiB、1 MiB、1 GiB（第一个从刻度往右写，最后一个往左写，都不出框） */
const X_TICKS: readonly (readonly [number, string])[] = [
  [2 ** -10, '1 KiB'],
  [1, '1 MiB'],
  [2 ** 10, '1 GiB'],
];
/** 左边纵轴标 10 µs 到 1 s 的六个 10 的幂（三位数的写成 0.1 ms、0.1 s，免得出框），网格线画在中间四个 */
const Y_TICKS: readonly (readonly [number, string])[] = [
  [10, '10 µs'],
  [100, '0.1 ms'],
  [1e3, '1 ms'],
  [1e4, '10 ms'],
  [1e5, '0.1 s'],
  [1e6, '1 s'],
];
/** 右边横轴标 0、2、4、6 ms */
const T_TICKS: readonly number[] = [0, 2000, 4000, 6000];
const NAMES: Record<ClAlgo, string> = { ring: 'ring', rd: 'recursive doubling', hier: '分层' };
/** 图例：第一行讲左边，第二行讲右边；每一对的左端 */
const KEY_X = { ring: 4, rd: 48, hier: 170, cross: 220, bwd: 4, comm: 54, exposed: 104, end: 214 } as const;
const pts = (algo: ClAlgo, n: number) =>
  clCurve(algo, n)
    .map(([m, t]) => `${clxX(m)},${clxY(t)}`)
    .join(' ');

/**
 * 左边是 n 张卡上三种 all-reduce 的时间随消息大小的变化（两边都是对数轴），右边是 64 卡上 DDP 的梯度按桶 all-reduce、和反向重叠的时间线。
 * 联动 key：ring、rd、hier 各是一条曲线（热区是剪开的带子）和一行读数；cross 是 recursive doubling 和分层的交点（一个圈）和一行读数；
 * bwd 是反向那一行的各段，comm 是通信那一行的各段，exposed 是反向结束以后还在通信的那一截，各有一行读数。
 * 反向结束的竖线不在任何一组里。图例没有 key：每一对讲它那一组，点亮别的组时变淡；「反向结束」点亮哪一组都变淡。
 * cross 最后画：交点上三块热区的宽都是 0，指针落在圈上。
 */
export function CollectivesPlot({ ni, ci }: { ni: number; ci: number }) {
  const rd = clReadouts(ni, ci);
  const n = CL_NS[ni];
  const cap = CL_CAPS[ci];
  const tl = clTimeline(cap);
  const bands = clxBands(n);
  const cross = clCross(n);
  const bottom = CLX.PY + CLX.PH;
  let prev = 0;
  const segs = tl.buckets.map((b, i) => {
    const x0 = clxT(prev);
    prev = b.ready;
    return { x0, x1: clxT(b.ready), tone: i % 2 === 0 ? 'a' : 'b' };
  });
  return (
    <div className="clx" data-n={n} data-cap={cap}>
      <Board
        width={CLX.W}
        height={CLX.H}
        label={`${n} 张卡：消息小于 ${rd.cross} 时 recursive doubling 最快，再大分层最快；64 张卡、桶的上限 ${cap} MiB 时 ${rd.buckets} 个桶，通信合计 ${rd.comm}，反向结束以后还要等 ${rd.exposed}`}
      >
        <text className="clx__title" x={CLX.LX} y={CLX.PY - 6}>
          {`${n} 卡 all-reduce 的时间`}
        </text>
        <text className="clx__title" x={CLX.RX} y={CLX.PY - 6}>
          {`${CL_DDP_N} 卡上的 DDP：反向和通信`}
        </text>
        <rect className="clx__frame" x={CLX.LX} y={CLX.PY} width={CLX.LW} height={CLX.PH} />
        {Y_TICKS.slice(1, -1).map(([t]) => (
          <line key={`g${t}`} className="clx__grid" x1={CLX.LX} y1={clxY(t)} x2={CLX.LX + CLX.LW} y2={clxY(t)} />
        ))}
        <rect className="clx__frame" x={CLX.RX} y={CLX.PY} width={CLX.RW} height={CLX.PH} />
        {Y_TICKS.map(([t, s]) => (
          <text key={`y${t}`} className="clx__ytick" x={CLX.LX - 3} y={clxY(t) + 3} textAnchor="end">
            {s}
          </text>
        ))}
        {X_TICKS.map(([m, s], i) => (
          <text key={`x${s}`} className="clx__tick" x={clxX(m)} y={CLX.TICK_Y} textAnchor={i === 0 ? 'start' : i === X_TICKS.length - 1 ? 'end' : 'middle'}>
            {s}
          </text>
        ))}
        {T_TICKS.map((t, i) => (
          <text key={`t${t}`} className="clx__tick" x={clxT(t)} y={CLX.TICK_Y} textAnchor={i === 0 ? 'start' : 'middle'}>
            {`${t / 1000} ms`}
          </text>
        ))}
        <text className="clx__tick" x={CLX.LX + CLX.LW / 2} y={CLX.NAME_Y} textAnchor="middle">
          每张卡的消息（对数刻度）
        </text>
        <text className="clx__tick" x={CLX.RX + CLX.RW / 2} y={CLX.NAME_Y} textAnchor="middle">
          时间
        </text>
        <text className="clx__ytick" x={CLX.RX - 3} y={CLX.BWD_Y + CLX.BAR_H / 2 + 3} textAnchor="end">
          反向
        </text>
        <text className="clx__ytick" x={CLX.RX - 3} y={CLX.COMM_Y + CLX.BAR_H / 2 + 3} textAnchor="end">
          通信
        </text>
        <line className="clx__end" x1={clxT(tl.bwd)} y1={CLX.PY} x2={clxT(tl.bwd)} y2={bottom} />
        {CL_ALGOS.map((a) => (
          <g key={a} className={`clx__set clx__set--${a}`} data-hl={a}>
            <polygon className="clx__hitband" points={bands[a]} />
            <polyline className={`clx__curve clx__curve--${a}`} points={pts(a, n)} />
          </g>
        ))}
        <g className="clx__set clx__set--bwd" data-hl="bwd">
          {segs.map((s, i) => (
            <rect key={i} className={`clx__seg clx__seg--bwd clx__seg--${s.tone}`} x={s.x0} y={CLX.BWD_Y} width={Number((s.x1 - s.x0).toFixed(2))} height={CLX.BAR_H} />
          ))}
        </g>
        <g className="clx__set clx__set--comm" data-hl="comm">
          {tl.buckets.map((b, i) => (
            <rect key={i} className={`clx__seg clx__seg--comm clx__seg--${i % 2 === 0 ? 'a' : 'b'}`} x={clxT(b.start)} y={CLX.COMM_Y} width={Number((clxT(b.end) - clxT(b.start)).toFixed(2))} height={CLX.BAR_H} />
          ))}
        </g>
        <g className="clx__set clx__set--exposed" data-hl="exposed">
          <rect className="clx__exposed" x={clxT(tl.bwd)} y={CLX.EXP_Y} width={Number((clxT(tl.end) - clxT(tl.bwd)).toFixed(2))} height={6} />
        </g>
        <g className="clx__set clx__set--cross" data-hl="cross">
          <circle className="clx__hitring" cx={clxX(cross)} cy={clxY(clTime('rd', n, cross))} r={7} />
          <circle className="clx__ring" cx={clxX(cross)} cy={clxY(clTime('rd', n, cross))} r={4} />
        </g>
        <g className="clx__key">
          {CL_ALGOS.map((a) => (
            <g key={a} className={`clx__pair clx__pair--${a}`}>
              <line className={`clx__swatch clx__curve clx__curve--${a}`} x1={KEY_X[a]} y1={CLX.LEGEND_Y - 3} x2={KEY_X[a] + 12} y2={CLX.LEGEND_Y - 3} />
              <text className="clx__name" x={KEY_X[a] + 16} y={CLX.LEGEND_Y}>
                {NAMES[a]}
              </text>
            </g>
          ))}
          <g className="clx__pair clx__pair--cross">
            <circle className="clx__swatch clx__ring" cx={KEY_X.cross + 6} cy={CLX.LEGEND_Y - 3} r={3} />
            <text className="clx__name" x={KEY_X.cross + 16} y={CLX.LEGEND_Y}>
              交点
            </text>
          </g>
          {(['bwd', 'comm'] as const).map((k) => (
            <g key={k} className={`clx__pair clx__pair--${k}`}>
              <rect className={`clx__swatch clx__seg clx__seg--${k} clx__seg--a`} x={KEY_X[k]} y={CLX.LEGEND_Y2 - 8} width={12} height={8} />
              <text className="clx__name" x={KEY_X[k] + 16} y={CLX.LEGEND_Y2}>
                {k === 'bwd' ? '反向' : '通信'}
              </text>
            </g>
          ))}
          <g className="clx__pair clx__pair--exposed">
            <rect className="clx__swatch clx__exposed" x={KEY_X.exposed} y={CLX.LEGEND_Y2 - 6} width={12} height={5} />
            <text className="clx__name" x={KEY_X.exposed + 16} y={CLX.LEGEND_Y2}>
              反向结束后的通信
            </text>
          </g>
          <g className="clx__pair clx__pair--end">
            <line className="clx__swatch clx__end" x1={KEY_X.end + 6} y1={CLX.LEGEND_Y2 - 8} x2={KEY_X.end + 6} y2={CLX.LEGEND_Y2 + 1} />
            <text className="clx__name" x={KEY_X.end + 16} y={CLX.LEGEND_Y2}>
              反向结束
            </text>
          </g>
        </g>
      </Board>
      <div className="clx__read">
        <p className="clx__row-read" data-hl="ring">
          {'ring：1\u00a0KiB 时 '}
          <b data-v="ringS">{rd.ringS}</b>
          {'，1\u00a0GiB 时 '}
          <b data-v="ringB">{rd.ringB}</b>
        </p>
        <p className="clx__row-read" data-hl="rd">
          {'recursive doubling：'}
          <b data-v="rdS">{rd.rdS}</b>
          {'、'}
          <b data-v="rdB">{rd.rdB}</b>
        </p>
        <p className="clx__row-read" data-hl="hier">
          {'分层：'}
          <b data-v="hierS">{rd.hierS}</b>
          {'、'}
          <b data-v="hierB">{rd.hierB}</b>
        </p>
        <p className="clx__row-read" data-hl="cross">
          {'消息小于 '}
          <b data-v="cross">{rd.cross}</b>
          {' 时 recursive doubling 最快，再大分层最快'}
        </p>
        <p className="clx__row-read" data-hl="bwd">
          {'反向 '}
          <b data-v="bwd">{rd.bwd}</b>
          {'，梯度装进 '}
          <b data-v="buckets">{rd.buckets}</b>
          {' 个桶：'}
          <b data-v="sizes">{rd.sizes}</b>
          {'\u00a0MiB'}
        </p>
        <p className="clx__row-read" data-hl="comm">
          {'通信合计 '}
          <b data-v="comm">{rd.comm}</b>
          {'（这些桶在 64 卡上都是分层最快）'}
        </p>
        <p className="clx__row-read" data-hl="exposed">
          {'反向结束以后还要等 '}
          <b data-v="exposed">{rd.exposed}</b>
        </p>
      </div>
    </div>
  );
}

/** 两个滑块：卡数和桶的上限，都按档的序号；导出给单元测试核对 */
export const CL_PARAMS = [
  { key: 'n', label: '卡数 N', min: 0, max: CL_NS.length - 1, initial: CL_INIT.n, format: (v: number) => String(CL_NS[v]) },
  { key: 'cap', label: '桶的上限', min: 0, max: CL_CAPS.length - 1, initial: CL_INIT.cap, format: (v: number) => `${CL_CAPS[v]}\u00a0MiB` },
];

export default function CollectivesExplorer() {
  return (
    <Explorable label="all-reduce 的算法和 DDP 的桶：拖动卡数看三种算法的时间怎样变，拖动桶的上限看通信怎样和反向重叠" params={CL_PARAMS}>
      {({ n, cap }) => (
        <>
          <CollectivesPlot ni={n} ci={cap} />
          <p className="clx__note">
            示意：两级的 α-β 模型，常数是随手取的，不是哪一种硬件的实测。每个节点 8 张卡，每张卡有自己的一条跨节点链路；一条消息在节点内要 2 µs 加上每 MiB 5 µs，跨节点要 20 µs 加上每 MiB 30 µs。ring 是一个串起所有卡的环，每一步都要等跨节点的那一跳；recursive doubling 先在节点内走 3 步、再跨节点走 log₂(N/8) 步，每步交换整条消息；分层先在节点内 reduce-scatter，再让 8 个跨节点的环各 all-reduce 自己那 1/8，最后在节点内 all-gather。右边固定 64 张卡：一个玩具模型的 12 个梯度张量（每层 MLP 16 MiB、attention 8 MiB，共 6 层）按反向里就绪的顺序装桶，整个张量放进去，装到不小于上限就关上，所有桶用同一个上限；反向每 MiB 梯度 30 µs，一个桶的梯度算完就开始 all-reduce，用 64 卡上最快的那种，通信排成一队。读数按这个模型精确算出，取三位有效数字。
          </p>
        </>
      )}
    </Explorable>
  );
}
```

三条线都细，各垫一块剪开的透明带子接指针（`clxBands`）：每条线上下各 6，靠近别的线时剪到两条线的中点，三块不重叠，交点上三块的宽都是 0；`cross` 最后画，交点上半径 7 的透明圆接指针。右边反向、通信的每一段和反向结束以后的那一截本身接指针，图例里同样的类不接。纵轴的六个刻度里三位数的写成 0.1 ms、0.1 s，标在框的左边不出画板。图例分两行，按对变淡：七组的每一对只在它那一组点亮时不变淡，「反向结束」一对不在任何一组里，点亮哪一组都变淡。

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/collectives.test.tsx`
Expected：`Tests  17 passed (17)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾（14c 的 `bnx__` 一节后面）追加（前面空一行）：

```css
/* ---------- CollectivesExplorer（collectives-ddp 的 Explorable；数据和几何在 src/lib/collectives.ts） ---------- */
/* 左边 ring 主色、recursive doubling 绿色虚线、分层紫色；三条线的热区是剪开的透明带子（clxBands），互不重叠，线和刻度自己不接指针 */
/* 交点是一个圈（垫一个透明的大圆接指针）；右边反向是灰的、通信是主色，相邻的桶深浅交替，反向结束以后的那一截是正文色（不用和 --link-hl 一样的 --warn）；反向结束的竖线不在组里 */
/* 图例没有 key：每一对讲它那一组，点亮别的组时变淡；「反向结束」点亮哪一组都变淡 */
.viz-svg .clx__name, .viz-svg .clx__title { font-family: var(--font-sans); font-size: 10px; fill: var(--text); }
.viz-svg .clx__ytick, .viz-svg .clx__tick { font-family: var(--font-sans); font-size: 9px; fill: var(--text-2); }
.viz-svg .clx__name, .viz-svg .clx__title, .viz-svg .clx__ytick, .viz-svg .clx__tick { pointer-events: none; }
.clx__frame { fill: none; stroke: var(--border); stroke-width: 1; }
.clx__grid { stroke: var(--border); stroke-width: 1; }
.clx__end { stroke: var(--text-2); stroke-width: 1; stroke-dasharray: 2 2; }
.clx__ring { fill: none; stroke: var(--text); stroke-width: 1.25; }
.clx__curve { fill: none; stroke-width: 1.5; stroke-linejoin: round; }
.clx__curve--ring { stroke: var(--accent); }
.clx__curve--rd { stroke: var(--ok); stroke-dasharray: 4 3; }
.clx__curve--hier { stroke: var(--viz-latent); }
.clx__seg { stroke: var(--surface); stroke-width: 0.5; }
.clx__seg--bwd.clx__seg--a { fill: color-mix(in srgb, var(--text-2) 55%, transparent); }
.clx__seg--bwd.clx__seg--b { fill: color-mix(in srgb, var(--text-2) 30%, transparent); }
.clx__seg--comm.clx__seg--a { fill: var(--accent); }
.clx__seg--comm.clx__seg--b { fill: color-mix(in srgb, var(--accent) 50%, transparent); }
.clx__exposed { fill: var(--text); }
.viz-svg .clx__frame, .viz-svg .clx__grid, .viz-svg .clx__end, .viz-svg .clx__ring, .viz-svg .clx__curve, .viz-svg .clx__swatch { pointer-events: none; }
.viz-svg .clx__set .clx__seg, .viz-svg .clx__set .clx__exposed { pointer-events: all; }
.viz-svg .clx__hitband, .viz-svg [data-hl-on] .clx__hitband { fill: transparent; stroke: none; pointer-events: all; }
.viz-svg .clx__hitring, .viz-svg [data-hl-on] .clx__hitring { fill: transparent; stroke: none; pointer-events: all; }
.viz-svg [data-hl-on] .clx__curve, .viz-svg [data-hl-on] .clx__ring { stroke: var(--link-hl); stroke-width: 2.5px; }
.viz-svg [data-hl-on] .clx__seg, .viz-svg [data-hl-on] .clx__exposed { stroke: var(--link-hl); stroke-width: 1.5px; }
.clx__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.clx__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.clx__read b { color: var(--accent); white-space: nowrap; }
.clx__row-read[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
html[data-hl-active] .viz-svg .clx__pair--end { opacity: 0.25; }
html[data-hl-active]:not(:has(.clx__set--ring[data-hl-on])) .viz-svg .clx__pair--ring { opacity: 0.25; }
html[data-hl-active]:not(:has(.clx__set--rd[data-hl-on])) .viz-svg .clx__pair--rd { opacity: 0.25; }
html[data-hl-active]:not(:has(.clx__set--hier[data-hl-on])) .viz-svg .clx__pair--hier { opacity: 0.25; }
html[data-hl-active]:not(:has(.clx__set--cross[data-hl-on])) .viz-svg .clx__pair--cross { opacity: 0.25; }
html[data-hl-active]:not(:has(.clx__set--bwd[data-hl-on])) .viz-svg .clx__pair--bwd { opacity: 0.25; }
html[data-hl-active]:not(:has(.clx__set--comm[data-hl-on])) .viz-svg .clx__pair--comm { opacity: 0.25; }
html[data-hl-active]:not(:has(.clx__set--exposed[data-hl-on])) .viz-svg .clx__pair--exposed { opacity: 0.25; }
.clx__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

颜色：ring `--accent`，recursive doubling `--ok` 的虚线，分层 `--viz-latent`，圈 `--text`，反向结束的竖线 `--text-2` 的虚线，反向的各段是 `--text-2` 混透明的两种深浅，通信的各段是 `--accent` 和它的一半，反向结束以后的那一截 `--text`；都不用 `--warn`，所以点亮时的 `--link-hl`（就是 `--warn`）和每一种平时的颜色都不一样。点亮的线和圈 2.5px，点亮的段描 1.5px 的 `--link-hl`、填色不变。两种热区的规则都带 `[data-hl-on]` 的一半，点亮时也是透明、没有描边。刻度用无衬线字体（等宽字体下「0.1 ms」也放得下，换成无衬线是为了给不同平台的字体留余地）。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/collectives.test.tsx`，看到失败后恢复（先 `cp <文件> .superpowers/sdd/15a-logs/bak/<文件名>.bak`，看完 `cp` 回来，再 `cmp` 确认一样）。第 1 到 23 条改 `src/lib/collectives.ts`，第 24 到 38 条改 `src/components/viz/CollectivesExplorer.tsx`：

`src/lib/collectives.ts`：

1. `if (algo === 'ring') return 2 * (n - 1) * (CL_ALPHA_O + (m * CL_BETA_O) / n);` 改成 `if (algo === 'ring') return 2 * (n - 1) * CL_ALPHA_O + 2 * m * CL_BETA_O;`（ring 的带宽项写成 2M）：`4 failed`
2. `if (algo === 'ring') return 2 * (n - 1) * (CL_ALPHA_O + (m * CL_BETA_O) / n);` 改成 `if (algo === 'ring') return 2 * (n - 1) * CL_ALPHA_O + ((n - 1) / n) * m * CL_BETA_O;`（ring 的带宽项写成 (N − 1)/N）：`4 failed`
3. `if (algo === 'ring') return 2 * (n - 1) * (CL_ALPHA_O + (m * CL_BETA_O) / n);` 改成 `if (algo === 'ring') return 2 * (n - 1) * (CL_ALPHA_I + (m * CL_BETA_O) / n);`（ring 每步只等节点内的延迟）：`5 failed`
4. `if (algo === 'rd') return Math.log2(CL_G) * (CL_ALPHA_I + m * CL_BETA_I) + Math.log2(nodes) * (CL_ALPHA_O + m * CL_BETA_O);` 改成 `if (algo === 'rd') return Math.log2(CL_G) * (CL_ALPHA_O + m * CL_BETA_I) + Math.log2(nodes) * (CL_ALPHA_I + m * CL_BETA_O);`（recursive doubling 两段的延迟换了）：`5 failed`
5. `if (algo === 'rd') return Math.log2(CL_G) * (CL_ALPHA_I + m * CL_BETA_I) + Math.log2(nodes) * (CL_ALPHA_O + m * CL_BETA_O);` 改成 `if (algo === 'rd') return Math.log2(CL_G) * (CL_ALPHA_I + m * CL_BETA_I) + Math.log2(n) * (CL_ALPHA_O + m * CL_BETA_O);`（跨节点走了 log₂N 步）：`5 failed`
6. `if (algo === 'hier') return 2 * (CL_G - 1) * (CL_ALPHA_I + (m * CL_BETA_I) / CL_G) + 2 * (nodes - 1) * (CL_ALPHA_O + (m * CL_BETA_O) / n);` 改成 `if (algo === 'hier') return 2 * (CL_G - 1) * (CL_ALPHA_I + (m * CL_BETA_I) / CL_G) + 2 * (n - 1) * (CL_ALPHA_O + (m * CL_BETA_O) / n);`（跨节点那一段在所有卡上走环）：`11 failed`
7. `if (algo === 'hier') return 2 * (CL_G - 1) * (CL_ALPHA_I + (m * CL_BETA_I) / CL_G) + 2 * (nodes - 1) * (CL_ALPHA_O + (m * CL_BETA_O) / n);` 改成 `if (algo === 'hier') return 2 * (CL_G - 1) * (CL_ALPHA_O + (m * CL_BETA_O) / CL_G) + 2 * (nodes - 1) * (CL_ALPHA_I + (m * CL_BETA_I) / n);`（两段的链路换了）：`11 failed`
8. `if (algo === 'hier') return 2 * (CL_G - 1) * (CL_ALPHA_I + (m * CL_BETA_I) / CL_G) + 2 * (nodes - 1) * (CL_ALPHA_O + (m * CL_BETA_O) / n);` 改成 `if (algo === 'hier') return 2 * (CL_G - 1) * (CL_ALPHA_I + (m * CL_BETA_I) / CL_G) + 2 * (nodes - 1) * (CL_ALPHA_O + (m * CL_BETA_O) / nodes);`（跨节点每步传 M/节点数，没有先除以 8）：`11 failed`
9. `if (algo === 'hier') return 2 * (CL_G - 1) * (CL_ALPHA_I + (m * CL_BETA_I) / CL_G) + 2 * (nodes - 1) * (CL_ALPHA_O + (m * CL_BETA_O) / n);` 改成 `if (algo === 'hier') return (CL_G - 1) * (CL_ALPHA_I + (m * CL_BETA_I) / CL_G) + 2 * (nodes - 1) * (CL_ALPHA_O + (m * CL_BETA_O) / n);`（节点内只算了 reduce-scatter）：`7 failed`
10. `- (Math.log2(CL_G) * CL_ALPHA_I + Math.log2(nodes) * CL_ALPHA_O);` 改成 `- (Math.log2(CL_G) * CL_ALPHA_I + Math.log2(n) * CL_ALPHA_O);`（交点的延迟项用错了步数）：`6 failed`
11. `return CL_ALGOS[t.indexOf(Math.min(...t))];` 改成 `return CL_ALGOS[t.indexOf(Math.max(...t))];`（选了最慢的）：`9 failed`
12. `    if (total >= cap) {` 改成 `    if (total > cap) {`（正好到上限的桶不关）：`4 failed`
13. `  if (cur.length > 0) out.push(cur);\n` 改成 ``（最后不满的桶丢了）：`8 failed`
14. `export const CL_SIZES: readonly number[] = [16, 8, 16, 8, 16, 8, 16, 8, 16, 8, 16, 8];` 改成 `export const CL_SIZES: readonly number[] = [8, 16, 8, 16, 8, 16, 8, 16, 8, 16, 8, 16];`（按前向的顺序装桶）：`7 failed`
15. `    const start = Math.max(ready, end);` 改成 `    const start = Math.max(ready - size * CL_BWD, end);`（桶还没装满就开始通信）：`9 failed`
16. `    const start = Math.max(ready, end);` 改成 `    const start = ready;`（通信不排队）：`4 failed`
17. `  return { buckets, bwd, comm, end, exposed: end - bwd };` 改成 `  return { buckets, bwd, comm, end, exposed: comm };`（暴露的通信写成通信合计）：`3 failed`
18. `    const algo = clBest(CL_DDP_N, size);` 改成 `    const algo = clBest(CL_DDP_N, CL_SMALL);`（按 1 KiB 选算法）：`8 failed`
19. `  if (Number(us.toPrecision(3)) < 1000) return` 改成 `  if (us < 1000) return`（999.6 µs 写成 1.00e+3 µs）：`1 failed`
20. `return `${us.toPrecision(3)}\u00a0µs`;` 改成 `return `${us.toPrecision(3)} µs`;`（单位前是普通空格）：`2 failed`
21. `  return `${mib.toPrecision(3)}\u00a0MiB`;` 改成 `  return `${mib.toFixed(2)}\u00a0MiB`;`（交点写两位小数）：`3 failed`
22. `    ringS: clFmtTime(clTime('ring', n, CL_SMALL)),` 改成 `    ringS: clFmtTime(clTime('rd', n, CL_SMALL)),`（ring 的读数写成 recursive doubling 的）：`2 failed`
23. `export const CL_SMALL = 1 / 1024;` 改成 `export const CL_SMALL = 1 / 1000;`（1 KiB 写成 1000 字节）：`1 failed`
24. `      top.push(r3(Math.max(y - CLX.HB, ...others.filter((v) => v <= y).map((v) => (v + y) / 2))));` 改成 `      top.push(r3(y - CLX.HB));`（热区上沿不剪）：`1 failed`
25. `  return fix(CLX.PY + ((CLX.YMAX - Math.log10(us)) * CLX.PH) / (CLX.YMAX - CLX.YMIN));` 改成 `  return fix(CLX.PY + ((Math.log10(us) - CLX.YMIN) * CLX.PH) / (CLX.YMAX - CLX.YMIN));`（纵轴上下颠倒）：`3 failed`
26. `export const CL_INIT = { n: 2, cap: 2 } as const;` 改成 `export const CL_INIT = { n: 3, cap: 2 } as const;`（初值 128 卡）：`3 failed`
`src/components/viz/CollectivesExplorer.tsx`：

27. `        {CL_ALGOS.map((a) => (\n          <g key={a} className={`clx__set` 改成 `        {[...CL_ALGOS].reverse().map((a) => (\n          <g key={a} className={`clx__set`（三条线倒着画）：`1 failed`
28. `        <p className="clx__row-read" data-hl="rd">` 改成 `        <p className="clx__row-read" data-hl="hier">`（第二行读数挂错 key）：`2 failed`
29. `                {k === 'bwd' ? '反向' : '通信'}` 改成 `                {k === 'bwd' ? '通信' : '反向'}`（图例的两个名字换了）：`1 failed`
30. `className={`clx__seg clx__seg--comm clx__seg--${i % 2 === 0 ? 'a' : 'b'}`}` 改成 `className={`clx__seg clx__seg--comm clx__seg--a`}`（通信段不交替）：`1 failed`
31. `    const x0 = clxT(prev);` 改成 `    const x0 = clxT(0);`（反向段都从 0 画起）：`1 failed`
32. `<rect className="clx__exposed" x={clxT(tl.bwd)}` 改成 `<rect className="clx__exposed" x={clxT(tl.buckets[tl.buckets.length - 1].start)}`（暴露的那一截从最后一个桶开始通信时画）：`1 failed`
33. `<circle className="clx__hitring" cx={clxX(cross)} cy={clxY(clTime('rd', n, cross))} r={7} />` 改成 `<circle className="clx__hitring" cx={clxX(cross)} cy={clxY(clTime('rd', n, cross))} r={4} />`（交点的热区和圈一样大）：`1 failed`
34. `          {`${n} 卡 all-reduce 的时间`}` 改成 `          {`${CL_DDP_N} 卡 all-reduce 的时间`}`（左边的标题不随卡数变）：`1 failed`
35. `  { key: 'n', label: '卡数 N',` 改成 `  { key: 'n', label: '卡数',`（滑块名少了 N）：`2 failed`
36. `format: (v: number) => `${CL_CAPS[v]}\u00a0MiB` },` 改成 `format: (v: number) => `${CL_CAPS[v]} MiB` },`（滑块取值的单位前是普通空格）：`2 failed`
37. `          {'\u00a0MiB'}\n` 改成 `          {' MiB'}\n`（桶的大小后面是普通空格）：`1 failed`
38. `<line className="clx__end" x1={clxT(tl.bwd)} y1={CLX.PY} x2={clxT(tl.bwd)} y2={bottom} />` 改成 `<line className="clx__end" x1={clxT(tl.end)} y1={CLX.PY} x2={clxT(tl.end)} y2={bottom} />`（竖线画在通信结束处）：`1 failed`

lib 的几条是 brief 点名的几种错（ring 的系数写成 2 或 $(N-1)/N$、两级的延迟对调、交点算错、桶在等于上限时不关、桶不排队、反向就绪的时间按桶的开头算），读数的写法（有效数字、单位的边界）和守卫（去掉一处检查或改了错误信息），热区的剪法；组件的几条是曲线和读数行的 key 对调、画的次序、图例的位置和名字、不换行的空格、滑块的名字和取值的写法、标题跟着卡数变、竖线的位置。CSS 的颜色、线宽和热区的 `[data-hl-on]` 一半由 Task 2 的 E2E 钉住。

- [ ] **Step 8: README**

`README.md`，图组件清单里 `NoiseScaleExplorer` 那一条（以联动 key 结尾）后面加一条：

原文：

```markdown
联动 key：`steps`、`samples`、`lin`、`sqrt`（各是一条线和它上面的点、一行读数）、`crit`（左边的圈、右边的竖线和第三行读数）。
```

改成：

```markdown
联动 key：`steps`、`samples`、`lin`、`sqrt`（各是一条线和它上面的点、一行读数）、`crit`（左边的圈、右边的竖线和第三行读数）。
  - `CollectivesExplorer`（collectives-ddp 的 Explorable，`client:visible`）：示意，两级的 α-β 模型，常数是随手取的（每个节点 8 张卡，每张卡一条跨节点链路；节点内一条消息 2 µs 加上每 MiB 5 µs，跨节点 20 µs 加上每 MiB 30 µs）。左边是 N 张卡上三种 all-reduce 的时间随每张卡的消息大小的变化（两边都是对数轴，1 KiB 到 1 GiB、10 µs 到 1 s）：ring 是一个串起所有卡的环、每一步等跨节点的那一跳，2(N − 1)(α_o + Mβ_o/N)；recursive doubling 先在节点内走 3 步、再跨节点走 log₂(N/8) 步，每步交换整条消息；分层是节点内 reduce-scatter、8 个跨节点的环各 all-reduce 1/8、节点内 all-gather。recursive doubling 和分层的交点画一个圈。右边固定 64 张卡：一个玩具模型的 12 个梯度张量（每层 MLP 16 MiB、attention 8 MiB，共 6 层）按反向里就绪的顺序装桶，整个张量放进去、装到不小于上限就关上（所有桶同一个上限，和显式给 `bucket_cap_mb` 时一样），反向每 MiB 30 µs，一个桶的梯度算完就开始 all-reduce（用 64 卡上最快的那种），通信排成一队；画反向、通信两行（相邻的桶深浅交替）、反向结束以后的那一截和反向结束的竖线。两个滑块是「卡数 N」（16 到 1024 的七档，初值 64）和「桶的上限」（4、16、25、64、256 MiB，初值 25）。七行读数：三种算法在 1 KiB 和 1 GiB 时的时间，交点，反向的时间和各桶的大小，通信合计，反向结束以后还要等的时间（三位有效数字，没有读数挨着四舍五入的中点）。数据和几何在 `src/lib/collectives.ts`（`clTime`、`clCross`、`clBest`、`clBuckets`、`clTimeline`、`clFmtTime`、`clFmtSize`、`clReadouts`、`clCurve`、`clxBands`），滑块的参数导出成 `CL_PARAMS` 给单元测试核对。联动 key：`ring`、`rd`、`hier`（各是一条线和一行读数）、`cross`（交点的圈和一行读数）、`bwd`、`comm`、`exposed`（右边反向的各段、通信的各段、反向结束以后的那一截，各有一行读数）。三条线会相交，热区是每条线上下各 6 的带子，靠近别的线时剪到两条线的中点（`clxBands`），三块热区不重叠。
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  150 passed (150)`、`Tests  1506 passed (1506)`（多了 `collectives.test.tsx` 的 17 个）；pytest `1352 passed`（和开始前一样）；`137 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（没有这个 venv 就跳过）
Expected：`1352 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1856 passed`、`12 skipped`（和开始前一样，本任务没有页面）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -c "clx__" src/styles/viz.css`
Expected：`36`（新加的一节里写了 `clx__` 的行；开始前是 0）。

- [ ] **Step 10: 图的源文件里的措辞和缩写**

Run: `command grep -n "缩小\|少了*[ 0-9.]*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少\|乘以\|单作者\|省了*[ 0-9.]*倍\|慢了*[ 0-9.]*倍" src/lib/collectives.ts src/components/viz/CollectivesExplorer.tsx tests/unit/collectives.test.tsx`
Expected：没有输出。

Run: `python3 -I .superpowers/sdd/15a-logs/scripts/figabbr.py src/components/viz/CollectivesExplorer.tsx src/lib/collectives.ts`（在仓库根目录跑，它按相对路径读 `src/data/glossary.ts`）
Expected：`CollectivesExplorer.tsx []` 和 `collectives.ts []`（图里的 `DDP`、`MLP` 已经登记；`KiB`、`MiB`、`GiB` 不是全大写的词）。

Run: `python3 .superpowers/sdd/10c-logs/colons.py src/lib/collectives.ts src/components/viz/CollectivesExplorer.tsx tests/unit/collectives.test.tsx`
Expected：没有输出（没有一句话里有两个全角冒号）。

- [ ] **Step 11: 提交**

```bash
git add src/lib/collectives.ts src/components/viz/CollectivesExplorer.tsx tests/unit/collectives.test.tsx src/styles/viz.css README.md
git commit -m "feat: CollectivesExplorer, collectives-ddp's Explorable (示意, a two-level α-β model with 8 GPUs per node and one inter-node link per GPU, 2 µs plus 5 µs per MiB inside a node and 20 µs plus 30 µs per MiB across nodes): on the left the time of three all-reduce algorithms against the message per GPU on N GPUs (log scales, 1 KiB to 1 GiB and 10 µs to 1 s), the flat ring 2(N − 1)(α_o + Mβ_o/N) whose every step waits for the inter-node hop, recursive doubling (partner rank ^ 2^k, three intra-node steps and log₂(N/8) inter-node ones, the whole message each step) and the hierarchical one (intra-node reduce-scatter, eight inter-node rings on 1/8 each, intra-node all-gather), with a ring where recursive doubling and the hierarchical one cross (1.29 MiB at 16 GPUs to 23.8 MiB at 1024) and hit bands clipped at the midpoints to the neighbouring curves (clxBands) so the three never overlap; on the right DDP on 64 GPUs, a toy model's 12 gradient tensors (MLP 16 MiB and attention 8 MiB per layer, 6 layers) put whole into buckets in gradient-ready order, a bucket closing once it reaches the cap (≥) with the same cap for every bucket (as with an explicit bucket_cap_mb), backward at 30 µs per MiB and each bucket's all-reduce starting when its last gradient is ready and the previous bucket is done, with the fastest algorithm at 64 GPUs (the hierarchical one for every bucket here); sliders for N (16 to 1024, starting at 64) and the cap (4, 16, 25, 64, 256 MiB, starting at 25); seven readout rows (each algorithm at 1 KiB and 1 GiB, the crossing, the backward and the bucket sizes, the total communication, the communication left after the backward: 2.06 ms, 866 µs, 798 µs, 1.60 ms and 2.51 ms over the five caps, least at 25 MiB), three significant digits and none within 0.03 of a last digit of a rounding midpoint, a no-break space before each unit; data and geometry in src/lib/collectives.ts with guards on both sides, CL_PARAMS exported, the keys ring, rd, hier, cross, bwd, comm and exposed (cross drawn last), a unit test pinning every readout at all 35 settings, the latency and bandwidth coefficients, the crossing, the bucket rule at its equality cases, the timeline's queue, the formats' boundaries, the bands' disjointness, the frames, ticks, titles, groups and their drawing order, the legend and the readout rows (38 mutations killed), the clx__ CSS section and README's figure list (Vitest 150 files / 1506, pytest 1352 on torch 2.12.0 and 2.15.0, 137 pages)"
```

---

### Task 2: collectives-ddp 知识点（Explorable 在 Task 1），分布式模块的第一页；zero-fsdp、batch-size-noise-scale 指过来

**推荐模型：** standard（解法、测试、页面、spec 照抄；glossary 两处、batch-size-noise-scale 两处、它的 spec 一处、zero-fsdp 两处、README 两处各按原文替换）

**Files:**
- Create: `solutions/distributed/collectives.py`、`solutions/distributed/test_collectives.py`、`src/content/topics/distributed/collectives-ddp.mdx`、`tests/e2e/collectives-ddp.spec.ts`
- Modify: `src/data/glossary.ts`（DDP 一条的 `topic`，新的 DP、NCCL 两条）、`src/content/topics/optimization/batch-size-noise-scale.mdx`（`related`、bsz-change 那道题「梯度累积」一条的末尾）、`tests/e2e/batch-size-noise-scale.spec.ts`（`related` 的断言）、`src/content/topics/distributed/zero-fsdp.mdx`（`related`、zero-ring-reduce-scatter 那道题答案的最后一段）、`README.md`（联动 key、解法清单）

**Interfaces:**
- Consumes：Task 1 的 `CollectivesExplorer`（默认导出，`client:visible`；滑块名「卡数 N」「桶的上限」；联动 key `ring`、`rd`、`hier`、`cross`、`bwd`、`comm`、`exposed`；类名和读数的 `b[data-v]` 见 Task 1 的 Produces）和 `src/lib/collectives.ts` 的常数、守卫的错误信息，`tests/unit/collectives.test.tsx` 的 `TABLE_N`、`TABLE_CAP`（本任务的 `figure_time`、`figure_cross`、`figure_timeline`、`figure_fmt_time`、`figure_fmt_size`、`figure_readouts` 和它们逐个对上，pytest 读这两个文件）；zero-fsdp 的 `related`（5 个）和 zero-ring-reduce-scatter 的答案（`zero_fsdp.py` 和它的测试不动）；batch-size-noise-scale 的 `related`、bsz-change 的答案和它的 spec；`src/data/glossary.ts` 的 DDP、FSDP 两条；14c 的解法里的 `_num`、`_js`（本任务的文件里照着写一份，不 import）。
- Produces：
  - `solutions/distributed/collectives.py`（NumPy 和 CPU 上的 `torch`，必做）：region 里的 `ring_all_reduce(bufs)`（返回 `(outs, sends)`，`sends` 是 `(src, dst, 元素数)` 的列表）、`recursive_doubling_all_reduce(bufs)`（同上；卡数不是 2 的幂时先折、最后发回去）、`hierarchical_all_reduce(bufs, g)`（同上，节点内和跨节点的发送都在 `sends` 里，测试按发送方、接收方在不在同一个节点分开数）、`ddp_buckets(sizes, caps)`（返回每个桶里张量的下标，`caps[k]` 是第 k 个桶的上限，后面的桶用最后一个）；region 外的 `_num`、`_js`、`_int`、守卫 `_check_bufs`、`_check_nodes`、`_check_alg`、`_check_sizes`、`_check_spans`，`allreduce_time(algo, n, m, g, a_in, b_in, a_out, b_out)`、`comm_timeline(ready, comm)`（返回 `(starts, ends)`）、`DDP_FIRST_BUCKET_BYTES`、`DDP_BUCKET_BYTES`、`ddp_default_buckets(sizes)`、`accumulate_and_sync(replicas, micro_batches, loss_fn)`（返回同步的次数）、`grad_ready_order(model, loss_fn)`，图的常数 `FIG_*` 和图的孪生。代码里挂的 key：`ring`、`rd`、`hier`（三种 all-reduce 各一行）、`comm`（`ddp_buckets` 关桶的一行），`cross`、`bwd`、`exposed` 不挂。
  - 页面 `distributed/collectives-ddp`：标题「集合通信与数据并行：通信原语、all-reduce 的算法与 DDP 的分桶」，`order: 1`，6 道题 `coll-primitives`（概念）、`coll-algorithms`（概念）、`coll-calc`（计算）、`coll-compare`（对比）、`coll-low-bandwidth`（开放）、`coll-handwrite`（手撕）；`related: [zero-fsdp, batch-size-noise-scale]`（Task 4 在两个之间加 tensor-parallel）。
  - glossary 的 DDP 一条指到本页，新的 DP（Data Parallelism、数据并行）、NCCL（NVIDIA Collective Communications Library、英伟达集合通信库）两条也指到本页。zero-fsdp 的 `related` 末尾加本页（共 6 个），zero-ring-reduce-scatter 的答案接一句指向本页；batch-size-noise-scale 的 `related` 末尾加本页（共 4 个），bsz-change 的「梯度累积」一条接一句指向本页。本任务的 spec 不钉首页卡片的数（分布式模块到 Task 6 才写完，模块卡片的数由 Task 6 的 spec 钉）。README 的联动 key 清单在 zero-fsdp 的 key 前面多了本页的一段，解法清单在 `distributed/zero_fsdp.py` 那一条前面多了 `distributed/collectives.py` 一条。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/distributed/test_collectives.py`：

```python
"""collectives.py 的测试：三种 all-reduce 在整数值的浮点数上逐个卡数、逐个长度和 np.sum 正好相等，每张卡的结果一样，
每一次发送的发送方、接收方和元素数照算法核对（ring 只发给右边、recursive doubling 的伙伴是 rank ^ 2^k、分层只有 1/g 跨节点），
α-β 模型的系数就是模拟里数出来的消息数和每张卡发的元素数；DDP 的装桶和 torch 自己的分桶函数一致，默认上限读 torch 的模块常数，
梯度就绪的顺序是反着的层序，通信排队，梯度累积只同步一次、梯度和整个 batch 一起算的一样；守卫的两侧；
图的孪生和 src/lib/collectives.ts、tests/unit/collectives.test.tsx 的读数逐个对上，守卫和错误信息一样；计算题里的数。
没有进程组，也不开 socket：torch 只用 autograd、nn 和分桶的纯函数。"""
import copy
import inspect
import math
import os
import re
import sys
from decimal import Decimal

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.parallel.distributed as ddp_mod

from collectives import (
    DDP_BUCKET_BYTES,
    DDP_FIRST_BUCKET_BYTES,
    FIG_AI,
    FIG_AO,
    FIG_BI,
    FIG_BIG,
    FIG_BO,
    FIG_BWD,
    FIG_CAPS,
    FIG_DDP_N,
    FIG_G,
    FIG_NS,
    FIG_SIZES,
    FIG_SMALL,
    _js,
    accumulate_and_sync,
    allreduce_time,
    comm_timeline,
    ddp_buckets,
    ddp_default_buckets,
    figure_cross,
    figure_fmt_size,
    figure_fmt_time,
    figure_readouts,
    figure_time,
    figure_timeline,
    grad_ready_order,
    hierarchical_all_reduce,
    recursive_doubling_all_reduce,
    ring_all_reduce,
)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ALL = (ring_all_reduce, recursive_doubling_all_reduce, lambda b: hierarchical_all_reduce(b, 1))


def _bufs(n, length, seed=0):
    """n 张卡、每张 length 个元素的整数值 float64（−1000 到 1000，固定种子）：加法全都精确，结果可以和 np.sum 比相等"""
    rng = np.random.default_rng(seed)
    return [rng.integers(-1000, 1001, size=length).astype(np.float64) for _ in range(n)]


def _per_rank(sends, n):
    """每张卡发出的消息数和元素数"""
    msgs, elems = [0] * n, [0] * n
    for src, _, size in sends:
        msgs[src] += 1
        elems[src] += size
    return msgs, elems


@pytest.mark.parametrize('n', range(1, 10))
def test_ring_is_exact_the_same_everywhere_and_only_sends_to_the_right(n):
    for length in sorted({1, max(n - 1, 1), n, n + 1, 2 * n + 3, 17}):
        bufs = _bufs(n, length, seed=n * 100 + length)
        outs, sends = ring_all_reduce(bufs)
        total = np.sum(bufs, axis=0)
        for o in outs:
            assert o.dtype == np.float64 and np.array_equal(o, total)
        assert all(dst == (src + 1) % n for src, dst, _ in sends)
        msgs, elems = _per_rank(sends, n)
        assert msgs == [2 * (n - 1)] * n
        # 第 s 步发第 (r − s) 片和第 (r + 1 − s) 片：rank r 发了除第 r + 1 片以外的每一片、除第 r + 2 片以外的每一片
        sizes = [len(c) for c in np.array_split(np.zeros(length), n)]
        assert elems == [(2 * length - sizes[(r + 1) % n] - sizes[(r + 2) % n]) if n > 1 else 0 for r in range(n)]


@pytest.mark.parametrize('n', [2, 3, 4, 8, 16])
def test_ring_sends_two_n_minus_one_over_n_of_the_buffer_when_it_divides(n):
    length = 3 * n
    _, sends = ring_all_reduce(_bufs(n, length))
    _, elems = _per_rank(sends, n)
    assert elems == [2 * (n - 1) * length // n] * n


def test_ring_on_random_floats_is_bitwise_the_same_on_every_gpu():
    # ring 和分层的每一片只在一张卡上加一遍再原样复制，recursive doubling 两两相加的两边是同两个数（浮点加法可交换）：各卡的结果逐位相同；和 np.sum 的加法次序不同，容差 10⁻¹³，实测最多差 2.7 × 10⁻¹⁵
    rng = np.random.default_rng(7)
    for n in (3, 5, 8):
        bufs = [rng.standard_normal(1000) for _ in range(n)]
        outs, _ = ring_all_reduce(bufs)
        assert all(np.array_equal(o, outs[0]) for o in outs)
        np.testing.assert_allclose(outs[0], np.sum(bufs, axis=0), rtol=0, atol=1e-13)
        for f in (recursive_doubling_all_reduce, lambda b: hierarchical_all_reduce(b, 1)):
            o2, _ = f(bufs)
            assert all(np.array_equal(o, o2[0]) for o in o2)
            np.testing.assert_allclose(o2[0], np.sum(bufs, axis=0), rtol=0, atol=1e-13)


@pytest.mark.parametrize('n', range(1, 18))
def test_recursive_doubling_is_exact_for_every_gpu_count(n):
    for length in (1, 5, 16):
        bufs = _bufs(n, length, seed=n)
        outs, sends = recursive_doubling_all_reduce(bufs)
        for o in outs:
            assert np.array_equal(o, np.sum(bufs, axis=0))
        assert all(size == length for _, _, size in sends)


@pytest.mark.parametrize('n', [1, 2, 4, 8, 16])
def test_recursive_doubling_partners_are_rank_xor_two_to_the_k(n):
    _, sends = recursive_doubling_all_reduce(_bufs(n, 4))
    want = [(r, r ^ k, 4) for k in (2**j for j in range(int(math.log2(n)))) for r in range(n)]
    assert sends == want
    msgs, elems = _per_rank(sends, n)
    assert msgs == [int(math.log2(n))] * n and elems == [4 * int(math.log2(n))] * n


def test_recursive_doubling_folds_the_extra_gpus_when_n_is_not_a_power_of_two():
    # N = 5：r = 1，0 号折进 1 号；参加的是 1、2、3、4（新序号 0 到 3），两步以后 1 号把结果发回 0 号
    _, sends = recursive_doubling_all_reduce(_bufs(5, 2))
    assert [(a, b) for a, b, _ in sends] == [(0, 1), (1, 2), (2, 1), (3, 4), (4, 3), (1, 3), (2, 4), (3, 1), (4, 2), (1, 0)]
    # N = 6：r = 2，0 → 1、2 → 3；参加的是 1、3、4、5
    _, sends = recursive_doubling_all_reduce(_bufs(6, 2))
    assert [(a, b) for a, b, _ in sends] == [(0, 1), (2, 3), (1, 3), (3, 1), (4, 5), (5, 4), (1, 4), (3, 5), (4, 1), (5, 3), (1, 0), (3, 2)]


@pytest.mark.parametrize('n,g', [(1, 1), (4, 2), (6, 2), (6, 3), (8, 1), (8, 2), (8, 4), (8, 8), (12, 4), (16, 4), (16, 8), (32, 8)])
def test_hierarchical_is_exact_and_only_one_gth_crosses_the_nodes(n, g):
    for length in sorted({g, n, 2 * n + 3, 37}):
        bufs = _bufs(n, length, seed=n + g + length)
        outs, sends = hierarchical_all_reduce(bufs, g)
        for o in outs:
            assert np.array_equal(o, np.sum(bufs, axis=0))
        nodes = n // g
        intra = [(a, b, m) for a, b, m in sends if a // g == b // g]
        inter = [(a, b, m) for a, b, m in sends if a // g != b // g]
        # 节点内只发给同一节点里右边的卡，跨节点只在本地序号相同的卡之间
        assert all(b == a // g * g + (a % g + 1) % g for a, b, _ in intra)
        assert all(a % g == b % g for a, b, _ in inter)
        assert _per_rank(intra, n)[0] == [2 * (g - 1)] * n
        assert _per_rank(inter, n)[0] == [2 * (nodes - 1)] * n
    # 长度能被 N 整除时：节点内每张卡发 2(g − 1)/g 个缓冲区，跨节点只发 2(N/g − 1)/N 个
    length = 2 * n
    _, sends = hierarchical_all_reduce(_bufs(n, length), g)
    intra = [(a, b, m) for a, b, m in sends if a // g == b // g]
    inter = [(a, b, m) for a, b, m in sends if a // g != b // g]
    assert _per_rank(intra, n)[1] == [2 * (g - 1) * length // g] * n
    assert _per_rank(inter, n)[1] == [2 * (n // g - 1) * length // n] * n


@pytest.mark.parametrize('n,g', [(16, 8), (32, 8), (64, 4), (16, 2), (8, 1)])
def test_the_alpha_beta_coefficients_are_the_counted_messages_and_elements(n, g):
    # 每张卡的消息数是 α 的系数、发的元素数是 β 的系数（a、b 取 0 或 1 把一项单独拿出来）；长度 4N 能被 N 整除，这些都是整数，比相等
    length = 4 * n
    t = lambda algo, ai, bi, ao, bo: allreduce_time(algo, n, length, g, ai, bi, ao, bo)
    _, ring = ring_all_reduce(_bufs(n, length))
    assert t('ring', 0, 0, 1, 0) == _per_rank(ring, n)[0][0] == 2 * (n - 1)
    assert t('ring', 0, 0, 0, 1) == _per_rank(ring, n)[1][0] == 2 * (n - 1) * length / n
    _, rd = recursive_doubling_all_reduce(_bufs(n, length))
    rd_in = [x for x in rd if x[0] // g == x[1] // g]
    rd_out = [x for x in rd if x[0] // g != x[1] // g]
    assert t('rd', 1, 0, 0, 0) == _per_rank(rd_in, n)[0][0] == math.log2(g)
    assert t('rd', 0, 0, 1, 0) == _per_rank(rd_out, n)[0][0] == math.log2(n // g)
    assert t('rd', 0, 1, 0, 0) == _per_rank(rd_in, n)[1][0] and t('rd', 0, 0, 0, 1) == _per_rank(rd_out, n)[1][0]
    _, hier = hierarchical_all_reduce(_bufs(n, length), g)
    h_in = [x for x in hier if x[0] // g == x[1] // g]
    h_out = [x for x in hier if x[0] // g != x[1] // g]
    assert t('hier', 1, 0, 0, 0) == _per_rank(h_in, n)[0][0] == 2 * (g - 1)
    assert t('hier', 0, 0, 1, 0) == _per_rank(h_out, n)[0][0] == 2 * (n // g - 1)
    assert t('hier', 0, 1, 0, 0) == _per_rank(h_in, n)[1][0] == 2 * (g - 1) * length / g
    assert t('hier', 0, 0, 0, 1) == _per_rank(h_out, n)[1][0] == 2 * (n // g - 1) * length / n


def test_the_calc_answer():
    # 7B 参数的 BF16 梯度是 14 GB；8 张卡（每张一个「节点」，g = 1）做 ring，每张卡发 2 × 7/8 × 14 GB = 24.5 GB
    m = 7e9 * 2
    assert allreduce_time('ring', 8, m, 1, 0, 0, 0, 1) == 24.5e9
    # α = 10 µs、β = 1/(100 GB/s)：带宽项 0.245 s，延迟项 2 × 7 × 10 µs = 140 µs
    big = allreduce_time('ring', 8, m, 1, 0, 0, 10e-6, 1 / 100e9)
    assert big == pytest.approx(0.245 + 140e-6, rel=0, abs=1e-15)
    # 1 KiB：ring 的带宽项只有 17.92 ns，延迟项还是 140 µs；recursive doubling 3 步，30.03 µs
    small = 1024
    assert allreduce_time('ring', 8, small, 1, 0, 0, 0, 1 / 100e9) == pytest.approx(17.92e-9, rel=0, abs=1e-22)
    assert allreduce_time('ring', 8, small, 1, 0, 0, 10e-6, 1 / 100e9) == pytest.approx(140.01792e-6, rel=0, abs=1e-18)
    assert allreduce_time('rd', 8, small, 1, 0, 0, 10e-6, 1 / 100e9) == pytest.approx(30.03072e-6, rel=0, abs=1e-18)


def test_ddp_buckets_close_at_the_cap_and_never_split_a_tensor():
    mib = 1024 * 1024
    assert ddp_buckets([16 * mib, 8 * mib, 16 * mib, 8 * mib, 16 * mib], [25 * mib]) == [[0, 1, 2], [3, 4]]
    assert ddp_buckets([16, 16, 8], [16]) == [[0], [1], [2]]  # 正好等于上限就关上
    assert ddp_buckets([15, 16, 8], [16]) == [[0, 1], [2]]
    assert ddp_buckets([3, 1, 5, 2], [8, 12]) == [[0, 1, 2], [3]]
    assert ddp_buckets([0.25 * mib, 10 * mib, 10 * mib, 10 * mib, 10 * mib], [mib, 25 * mib]) == [[0, 1], [2, 3, 4]]
    # 默认上限：就绪的第一个梯度正好 1 MiB 时自成一桶，少 4 个字节就和下一个合在一起
    assert ddp_default_buckets([mib, 24 * mib, mib, 4]) == [[0], [1, 2], [3]]
    assert ddp_default_buckets([mib - 4, 4, 25 * mib - 4, 4]) == [[0, 1], [2, 3]]
    assert ddp_default_buckets([mib - 4, 8, 25 * mib, 4]) == [[0, 1], [2], [3]]


def test_ddp_buckets_agree_with_torchs_own_bucket_assignment():
    # torch 2.12.0 和 2.15.0 的 dist._compute_bucket_assignment_by_size 是 DDP 分桶用的纯函数（不需要进程组）；
    # 给 tensor_indices 时按给的顺序装（第一轮以后重新装桶就是这样调的），float32 每个元素 4 个字节；固定种子的 300 组
    rng = np.random.default_rng(3)
    for _ in range(300):
        numels = rng.integers(1, 40, size=rng.integers(1, 12)).tolist()
        caps = (rng.integers(1, 200, size=rng.integers(1, 4)) * 4).tolist()
        tensors = [torch.empty(k, dtype=torch.float32) for k in numels]
        got, _ = dist._compute_bucket_assignment_by_size(tensors, caps, [False] * len(tensors), list(range(len(tensors))))
        assert ddp_buckets([4 * k for k in numels], caps) == got


def test_the_default_caps_are_torchs():
    # torch 2.12.0 和 2.15.0：DDP 的 bucket_cap_mb 默认是 None，换成模块常数 25 MiB，第一个桶 1 MiB
    assert inspect.signature(ddp_mod.DistributedDataParallel.__init__).parameters['bucket_cap_mb'].default is None
    assert ddp_mod._DEFAULT_BUCKET_CAP_MB == 25 and ddp_mod._MB_TO_BYTES == 1024 * 1024
    assert dist._DEFAULT_FIRST_BUCKET_BYTES == DDP_FIRST_BUCKET_BYTES == 1024 * 1024
    default = ddp_mod._BucketCapacityConfig.create(None, None, False)
    assert (default.first_bucket_bytes_cap, default.bucket_bytes_cap) == (DDP_FIRST_BUCKET_BYTES, DDP_BUCKET_BYTES)
    # 显式写 bucket_cap_mb = 25 时第一个桶也是 25 MiB（图里的「桶的上限」就是这种写法）
    explicit = ddp_mod._BucketCapacityConfig.create(25, None, False)
    assert (explicit.first_bucket_bytes_cap, explicit.bucket_bytes_cap) == (DDP_BUCKET_BYTES, DDP_BUCKET_BYTES)
    # 第一轮（find_unused_parameters=False 时）所有梯度在一个桶里；要找没用到的参数时第一轮就按 1 MiB、25 MiB 装
    assert default.compute_bucket_size_limits(static_graph=False, find_unused_parameters=False) == ([sys.maxsize], [])
    assert default.compute_bucket_size_limits(static_graph=False, find_unused_parameters=True) == ([DDP_FIRST_BUCKET_BYTES, DDP_BUCKET_BYTES], [])
    assert not dist.is_initialized()


def test_gradients_become_ready_in_reverse_layer_order_and_fill_the_default_buckets():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(512, 2048), nn.ReLU(), nn.Linear(2048, 2048), nn.ReLU(), nn.Linear(2048, 512))
    x = torch.randn(2, 512)
    names = grad_ready_order(model, lambda m: m(x).square().mean())
    assert sorted(names) == sorted(n for n, _ in model.named_parameters())
    layers = [int(n.split('.')[0]) for n in names]
    assert layers == sorted(layers, reverse=True)  # 最后一层的梯度最先就绪
    params = dict(model.named_parameters())
    sizes = [params[n].numel() * 4 for n in names]
    got = [[names[i] for i in b] for b in ddp_default_buckets(sizes)]
    # 第一个桶：最后一层的 bias（2 KiB）加 weight（4 MiB）就过了 1 MiB；其余 20.0 MiB 不到 25 MiB，装成一桶
    assert [sorted(b) for b in got] == [['4.bias', '4.weight'], ['0.bias', '0.weight', '2.bias', '2.weight']]
    want, _ = dist._compute_bucket_assignment_by_size([params[n] for n in names], [DDP_FIRST_BUCKET_BYTES, DDP_BUCKET_BYTES], [False] * 6, list(range(6)))
    assert ddp_default_buckets(sizes) == want
    assert all(p.grad is not None for p in model.parameters())
    # 钩子摘掉了：再反传一次不再记
    model(x).sum().backward()
    assert len(names) == 6


def test_comm_waits_for_its_bucket_and_for_the_previous_one():
    assert comm_timeline([10], [1]) == [(10, 11)]  # 桶装满以前不能开始
    assert comm_timeline([0, 1, 2], [5, 1, 1]) == [(0, 5), (5, 6), (6, 7)]  # 排队
    assert comm_timeline([0, 10, 12], [2, 1, 3]) == [(0, 2), (10, 11), (12, 15)]


def _mlp():
    torch.manual_seed(1)
    return nn.Sequential(nn.Linear(3, 5), nn.Tanh(), nn.Linear(5, 2)).double()


@pytest.mark.parametrize('n,a', [(1, 1), (4, 1), (4, 3), (3, 5)])
def test_accumulation_syncs_once_and_matches_the_whole_batch(n, a):
    base = _mlp()
    replicas = [copy.deepcopy(base) for _ in range(n)]
    g = torch.Generator().manual_seed(2)
    data = [[(torch.randn(4, 3, generator=g, dtype=torch.float64), torch.randn(4, 2, generator=g, dtype=torch.float64)) for _ in range(a)] for _ in range(n)]
    loss = nn.functional.mse_loss
    assert accumulate_and_sync(replicas, data, loss) == 1
    ref = copy.deepcopy(base)
    xs = torch.cat([x for mb in data for x, _ in mb])
    ys = torch.cat([y for mb in data for _, y in mb])
    loss(ref(xs), ys).backward()
    # 每个 micro-batch 一样大，整个 batch 的平均就是 N·A 个平均的平均；加法次序不同，容差 10⁻¹⁴，实测最多差 4.2 × 10⁻¹⁷
    for ps in zip(ref.parameters(), *(m.parameters() for m in replicas)):
        for p in ps[1:]:
            assert torch.equal(p.grad, ps[1].grad)
            np.testing.assert_allclose(p.grad.numpy(), ps[0].grad.numpy(), rtol=0, atol=1e-14)


def test_the_inputs_are_not_changed():
    bufs = _bufs(8, 13)
    keep = [b.copy() for b in bufs]
    for f in (ring_all_reduce, recursive_doubling_all_reduce, lambda b: hierarchical_all_reduce(b, 4)):
        f(bufs)
        assert all(np.array_equal(b, k) for b, k in zip(bufs, keep))
    outs, _ = ring_all_reduce(bufs)
    outs[0][0] = 1e9  # 结果是各自的新数组
    assert outs[1][0] != 1e9
    # 只有一张卡时也返回新数组，不是调用者的那个
    for f in (ring_all_reduce, recursive_doubling_all_reduce, lambda b: hierarchical_all_reduce(b, 1)):
        one = [np.arange(3.0)]
        assert not np.shares_memory(f(one)[0][0], one[0])
    sizes, caps, ready, comm = [3, 1, 5], [4], [1.0, 2.0], [1.0, 1.0]
    ddp_buckets(sizes, caps)
    comm_timeline(ready, comm)
    assert (sizes, caps, ready, comm) == ([3, 1, 5], [4], [1.0, 2.0], [1.0, 1.0])
    data = [[(torch.ones(2, 3, dtype=torch.float64), torch.zeros(2, 2, dtype=torch.float64))] for _ in range(2)]
    accumulate_and_sync([_mlp(), _mlp()], data, nn.functional.mse_loss)
    assert all(torch.equal(x, torch.ones(2, 3, dtype=torch.float64)) and torch.equal(y, torch.zeros(2, 2, dtype=torch.float64)) for mb in data for x, y in mb)


def test_guards_on_both_sides():
    bad_lists = [np.zeros(3), [], (np.zeros(2), [1.0, 2.0]), [np.zeros(2), 'x']]
    bad_shapes = [[np.zeros(2), np.zeros(3)], [np.zeros((2, 2))], [np.zeros(0)]]
    bad_values = [[np.arange(3)], [np.array([1.0, np.nan])], [np.array([np.inf, 1.0])], [np.zeros(2), np.array([1, 2], dtype=np.int64)]]
    for f in ALL:
        for bad in bad_lists:
            with pytest.raises(ValueError, match=r'^needs a non-empty list of NumPy arrays, one per GPU$'):
                f(bad)
        for bad in bad_shapes:
            with pytest.raises(ValueError, match=r'^every GPU needs a non-empty 1-D buffer of the same length$'):
                f(bad)
        for bad in bad_values:
            with pytest.raises(ValueError, match=r'^the buffers must hold finite floating-point numbers$'):
                f(bad)
        f([np.zeros(1)])
    for g in (0, 3, 2.5, 5, 8, True, float('nan')):
        with pytest.raises(ValueError, match=rf'^needs a whole number of nodes and at least g elements per buffer: 8 GPUs of 4, {re.escape(_js(g))} per node$'):
            hierarchical_all_reduce(_bufs(8, 4), g)
    hierarchical_all_reduce(_bufs(8, 4), 4)
    hierarchical_all_reduce(_bufs(8, 4), 2.0)
    with pytest.raises(ValueError, match=r'^the algorithm is one of ring, rd, hier, got tree$'):
        allreduce_time('tree', 16, 1, 8, 1, 1, 1, 1)
    for n, g in ((8, 8), (24, 8), (16, 3), (12, 3), (12, 2), (16.5, 8), (16, 0), (True, 1), (16, True)):
        with pytest.raises(ValueError, match=rf'^needs g a power of 2 and n = g times a power of 2, at least two nodes: n = {re.escape(_js(n))}, g = {re.escape(_js(g))}$'):
            allreduce_time('ring', n, 1, g, 1, 1, 1, 1)
    for m in (0, -1, float('nan'), float('inf'), True):
        with pytest.raises(ValueError, match=rf'^a message size must be a positive finite number, got {re.escape(_js(m))}$'):
            allreduce_time('ring', 16, m, 8, 1, 1, 1, 1)
    for i in range(4):
        for bad in (-1, float('nan'), float('inf'), True):
            coefs = [1, 1, 1, 1]
            coefs[i] = bad
            with pytest.raises(ValueError, match=r'^the latencies and the times per byte must be non-negative finite numbers$'):
                allreduce_time('ring', 16, 1, 8, *coefs)
    assert allreduce_time('ring', 2, 1, 1, 0, 0, 0, 0) == 0 and allreduce_time('ring', 16.0, 1, 8.0, 1, 1, 1, 1) > 0
    for sizes in ([], [0], [-1], [float('nan')], [float('inf')], [True], [1, np.True_]):
        with pytest.raises(ValueError, match=r'^the gradient sizes must be a non-empty list of positive finite numbers$'):
            ddp_buckets(sizes, [1])
    for caps in ([], [0], [-1], [float('nan')], [float('inf')], [True], [1, np.True_]):
        with pytest.raises(ValueError, match=r'^the bucket caps must be a non-empty list of positive finite numbers$'):
            ddp_buckets([1], caps)
    for ready, comm in (([], []), ([1], []), ([1, 2], [1]), ([-1], [1]), ([1], [-1]), ([float('nan')], [1]), ([1], [float('inf')]), ([True], [1])):
        with pytest.raises(ValueError, match=r'^needs the same non-zero number of ready times and communication times, all non-negative and finite$'):
            comm_timeline(ready, comm)
    assert comm_timeline([0], [0]) == [(0, 0)]
    one = [(torch.zeros(1, 3, dtype=torch.float64), torch.zeros(1, 2, dtype=torch.float64))]
    for replicas, mbs in (([], []), ([_mlp()], []), ([_mlp()], [one, one]), ([_mlp(), _mlp()], [one, one * 2]), ([_mlp()], [[]])):
        with pytest.raises(ValueError, match=r'^needs one replica per GPU and the same non-zero number of micro-batches on every GPU$'):
            accumulate_and_sync(replicas, mbs, nn.functional.mse_loss)


def _read(rel):
    with open(os.path.join(ROOT, rel), encoding='utf-8') as f:
        return f.read()


def _table(unit, name):
    return re.findall(r"'([^']*)'", re.search(rf'const {name} = \[\n(.*?)\n\];', unit, re.S).group(1))


def test_figure_constants_and_guard_messages_match_the_typescript():
    ts = _read('src/lib/collectives.ts')
    const = lambda name: re.search(rf'export const {name} = ([^;]+);', ts).group(1)
    assert [int(const(k)) for k in ('CL_G', 'CL_ALPHA_I', 'CL_BETA_I', 'CL_ALPHA_O', 'CL_BETA_O', 'CL_BWD', 'CL_DDP_N', 'CL_BIG')] == [FIG_G, FIG_AI, FIG_BI, FIG_AO, FIG_BO, FIG_BWD, FIG_DDP_N, FIG_BIG]
    assert const('CL_SMALL') == '1 / 1024' and FIG_SMALL == 1 / 1024
    nums = lambda name: [int(x) for x in re.search(rf'export const {name}: readonly number\[\] = \[([^\]]*)\]', ts).group(1).split(',')]
    assert nums('CL_NS') == FIG_NS and nums('CL_CAPS') == FIG_CAPS and nums('CL_SIZES') == FIG_SIZES
    for msg in (
        'the GPU count is a power of 2, at least 16 (two nodes of 8), got ',
        'a message size must be a positive finite number of MiB, got ',
        'the algorithm is one of ring, rd, hier, got ',
        'a bucket cap must be a positive finite number of MiB, got ',
        'the gradient sizes must be a non-empty list of positive finite numbers',
        'a time in [1, 1e9) µs, got ',
        'a size in [1, 1000) MiB, got ',
        'the GPU switch is an integer in [0, 6], got ',
        'the bucket switch is an integer in [0, 4], got ',
    ):
        assert msg in ts


def test_figure_twins_match_the_typescript_readouts():
    unit = _read('tests/unit/collectives.test.tsx')
    left, right = _table(unit, 'TABLE_N'), _table(unit, 'TABLE_CAP')
    keys_l = ('ringS', 'ringB', 'rdS', 'rdB', 'hierS', 'hierB', 'cross')
    keys_r = ('buckets', 'sizes', 'bwd', 'comm', 'exposed')
    for ni in range(7):
        for ci in range(5):
            r = figure_readouts(ni, ci)
            assert '/'.join(r[k] for k in keys_l).replace('\u00a0', ' ') == left[ni]
            assert '/'.join(r[k] for k in keys_r).replace('\u00a0', ' ') == right[ci]
            assert (r['n'], r['cap']) == (str(FIG_NS[ni]), str(FIG_CAPS[ci]))
    assert figure_readouts(2.0, 2.0) == figure_readouts(2, 2)
    # 时间和大小前面是不换行的空格
    assert figure_readouts(2, 2)['comm'] == '3.44\u00a0ms' and figure_readouts(0, 2)['rdS'] == '26.0\u00a0µs' and figure_readouts(0, 0)['cross'] == '1.29\u00a0MiB'


def test_figure_timeline_and_the_crossings():
    buckets, bwd, comm, end = figure_timeline(25)
    assert buckets == [(40, 1200, 1200, 2120.5), (32, 2160, 2160, 2958), (40, 3360, 3360, 4280.5), (32, 4320, 4320, 5118)]
    assert (bwd, comm, end) == (4320, 3437, 5118)
    exposed = [figure_timeline(c)[3] - 4320 for c in FIG_CAPS]
    assert exposed.index(min(exposed)) == FIG_CAPS.index(25)
    # 4 MiB 的桶：通信比反向慢，后面的桶要排队，开始时间晚于就绪时间
    small = figure_timeline(4)[0]
    assert any(start > ready for _, ready, start, _ in small)
    # 交点：recursive doubling 和分层一样快；左边 recursive doubling 快、右边分层快，ring 在图里的范围从来不是最快的
    assert [round(figure_cross(n), 4) for n in FIG_NS] == [1.2923, 1.6825, 2.6983, 4.5463, 7.7995, 13.5408, 23.7634]
    for n in FIG_NS:
        c = figure_cross(n)
        # 两边各是十来次乘加，容差是值的 10⁻¹²，实测最多差 1.7 × 10⁻¹⁶ 倍
        assert abs(figure_time('rd', n, c) - figure_time('hier', n, c)) <= 1e-12 * figure_time('rd', n, c)
        assert figure_time('rd', n, c * 0.99) < figure_time('hier', n, c * 0.99)
        assert figure_time('rd', n, c * 1.01) > figure_time('hier', n, c * 1.01)
        for k in range(-80, 81):
            m = 2 ** (k / 8)
            assert figure_time('ring', n, m) > min(figure_time('rd', n, m), figure_time('hier', n, m))


def test_figure_readouts_are_away_from_rounding_midpoints():
    # 三位有效数字的读数离进位的中点在末位的 0.03 以外（读的是 double 的精确值）
    vals = []
    for n in FIG_NS:
        for a in ('ring', 'rd', 'hier'):
            vals += [figure_time(a, n, FIG_SMALL), figure_time(a, n, FIG_BIG)]
        vals.append(figure_cross(n))
    for c in FIG_CAPS:
        _, bwd, comm, end = figure_timeline(c)
        vals += [bwd, comm, end - bwd]
    for v in vals:
        for x in (v, v / 1000, v / 1e6):
            if 1 <= x < 1000:
                d = Decimal(x)
                f = (d / Decimal(1).scaleb(d.adjusted() - 2)) % 1
                assert abs(f - Decimal('0.5')) > Decimal('0.03') or f == 0


def test_figure_guards_on_both_sides():
    for bad in (8, 24, 16.5, -16, float('nan'), float('inf'), True, np.True_):
        msg = rf'^the GPU count is a power of 2, at least 16 \(two nodes of 8\), got {re.escape(_js(bad))}$'
        with pytest.raises(ValueError, match=msg):
            figure_time('ring', bad, 1)
        with pytest.raises(ValueError, match=msg):
            figure_cross(bad)
    for bad in (0, -1, float('nan'), float('inf'), True):
        with pytest.raises(ValueError, match=rf'^a message size must be a positive finite number of MiB, got {re.escape(_js(bad))}$'):
            figure_time('ring', 16, bad)
        with pytest.raises(ValueError, match=rf'^a bucket cap must be a positive finite number of MiB, got {re.escape(_js(bad))}$'):
            figure_timeline(bad)
    with pytest.raises(ValueError, match=r'^the algorithm is one of ring, rd, hier, got tree$'):
        figure_time('tree', 16, 1)
    assert figure_time('ring', 16.0, 1) == figure_time('ring', 16, 1) and figure_cross(2048) > 0
    for bad in (0.999, 1e9, -1, float('nan'), float('inf'), True):
        with pytest.raises(ValueError, match=rf'^a time in \[1, 1e9\) µs, got {re.escape(_js(bad))}$'):
            figure_fmt_time(bad)
    assert [figure_fmt_time(x) for x in (1, 999.4, 999.5, 1500, 999_499, 999_500, 5e8)] == ['1.00\u00a0µs', '999\u00a0µs', '1.00\u00a0ms', '1.50\u00a0ms', '999\u00a0ms', '1.00\u00a0s', '500\u00a0s']
    for bad in (0.999, 1000, -1, float('nan'), True):
        with pytest.raises(ValueError, match=rf'^a size in \[1, 1000\) MiB, got {re.escape(_js(bad))}$'):
            figure_fmt_size(bad)
    assert [figure_fmt_size(x) for x in (1, 23.7634, 999.4)] == ['1.00\u00a0MiB', '23.8\u00a0MiB', '999\u00a0MiB']
    for bad in (-1, 7, 0.5, float('nan'), True, np.True_):
        with pytest.raises(ValueError, match=rf'^the GPU switch is an integer in \[0, 6\], got {re.escape(_js(bad))}$'):
            figure_readouts(bad, 2)
    for bad in (-1, 5, 0.5, float('nan'), True, np.True_):
        with pytest.raises(ValueError, match=rf'^the bucket switch is an integer in \[0, 4\], got {re.escape(_js(bad))}$'):
            figure_readouts(2, bad)
```

- [ ] **Step 2: 跑 pytest，确认失败**

Run: `npm run test:py -- solutions/distributed/test_collectives.py`
Expected：收集时报 `ModuleNotFoundError: No module named 'collectives'`（`1 error`）。

- [ ] **Step 3: 解法**

新建 `solutions/distributed/collectives.py`：

```python
"""集合通信与数据并行（collectives-ddp 的解法）：在 NumPy 里模拟 N 张卡上的 all-reduce（ring、recursive doubling、分层），
α-β 模型下三种算法的时间，DDP 按梯度就绪的顺序装桶、桶和反向的重叠，以及梯度累积时只在最后一个 micro-batch 同步（CPU 上的 torch）。

每张卡的缓冲区是一个 NumPy 数组，「卡」就是列表里的下标；没有进程组，也不开 socket。三种 all-reduce 都返回每张卡上的结果（新数组，不改调用者的）
和每一次发送 (发送方, 接收方, 元素数)，测试按它核对每张卡发了多少、发给谁。figure_* 是图的孪生，和 src/lib/collectives.ts 的读数逐个对上，守卫和错误信息一样。
"""
import decimal
import math
import numbers

import numpy as np


def _num(x):
    """和 TypeScript 的 number 对应：int、float 和 NumPy 的数都算，bool 不算"""
    return isinstance(x, numbers.Real) and not isinstance(x, (bool, np.bool_))


def _js(x):
    """标量按 TypeScript 的 String(x) 打印（NaN、Infinity、2 而不是 2.0），错误信息和 src/lib/collectives.ts 的一样"""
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


def _check_bufs(bufs):
    if not (isinstance(bufs, (list, tuple)) and len(bufs) >= 1 and all(isinstance(b, np.ndarray) for b in bufs)):
        raise ValueError('needs a non-empty list of NumPy arrays, one per GPU')
    if any(b.shape != bufs[0].shape for b in bufs) or bufs[0].ndim != 1 or bufs[0].size == 0:
        raise ValueError('every GPU needs a non-empty 1-D buffer of the same length')
    if not all(np.issubdtype(b.dtype, np.floating) and np.all(np.isfinite(b)) for b in bufs):
        raise ValueError('the buffers must hold finite floating-point numbers')


def _check_alg(algo, n, m, g, coefs):
    if algo not in ('ring', 'rd', 'hier'):
        raise ValueError(f'the algorithm is one of ring, rd, hier, got {algo}')
    if not (_int(g) and g >= 1 and int(g) & (int(g) - 1) == 0 and _int(n) and n >= 2 * g and n % g == 0 and int(n // g) & int(n // g - 1) == 0):
        raise ValueError(f'needs g a power of 2 and n = g times a power of 2, at least two nodes: n = {_js(n)}, g = {_js(g)}')
    if not (_num(m) and math.isfinite(m) and m > 0):
        raise ValueError(f'a message size must be a positive finite number, got {_js(m)}')
    if not all(_num(x) and math.isfinite(x) and x >= 0 for x in coefs):
        raise ValueError('the latencies and the times per byte must be non-negative finite numbers')


def _check_sizes(sizes, caps):
    if not (len(sizes) > 0 and all(_num(x) and math.isfinite(x) and x > 0 for x in sizes)):
        raise ValueError('the gradient sizes must be a non-empty list of positive finite numbers')
    if not (len(caps) > 0 and all(_num(c) and math.isfinite(c) and c > 0 for c in caps)):
        raise ValueError('the bucket caps must be a non-empty list of positive finite numbers')


def _check_nodes(bufs, g):
    n = len(bufs)
    if not (_int(g) and 1 <= g <= bufs[0].size and n % g == 0):
        raise ValueError(f'needs a whole number of nodes and at least g elements per buffer: {n} GPUs of {bufs[0].size}, {_js(g)} per node')


def _check_spans(ready, comm):
    if not (len(ready) == len(comm) > 0 and all(_num(x) and math.isfinite(x) and x >= 0 for x in [*ready, *comm])):
        raise ValueError('needs the same non-zero number of ready times and communication times, all non-negative and finite')


# @region:main
def ring_all_reduce(bufs):
    """ring：每张卡把缓冲区切成 N 片，先 reduce-scatter、再 all-gather，
    每一步只发给右边的卡（rank + 1）"""
    _check_bufs(bufs)
    n = len(bufs)
    parts = [np.array_split(b.copy(), n) for b in bufs]
    sends = []
    # @step:1 reduce-scatter 走 N − 1 步，第 s 步 rank r 把第 (r − s) 片发给右边，右边加到自己那片上
    for s in range(n - 1):
        msgs = [(r, (r - s) % n, parts[r][(r - s) % n].copy()) for r in range(n)]
        for r, c, data in msgs:
            parts[(r + 1) % n][c] += data
            sends.append((r, (r + 1) % n, data.size))
    # @step:2 这时 rank r 的第 (r + 1) 片已经加全，all-gather 再走 N − 1 步，收到的片直接覆盖
    for s in range(n - 1):
        msgs = [(r, (r + 1 - s) % n, parts[r][(r + 1 - s) % n].copy()) for r in range(n)]
        for r, c, data in msgs:
            parts[(r + 1) % n][c] = data
            sends.append((r, (r + 1) % n, data.size))
    return [np.concatenate(p) for p in parts], sends  # @hl:ring


def recursive_doubling_all_reduce(bufs):
    """recursive doubling：第 k 步和 rank ^ 2^k 交换整个缓冲区、相加，N 是 2 的幂时 log₂N 步；
    N 不是 2 的幂时先把多出来的 r = N − 2^⌊log₂N⌋ 张折进去
    （前 2r 张里偶数号发给右边的奇数号），最后再把结果发回去"""
    _check_bufs(bufs)
    n = len(bufs)
    p = 1 << (n.bit_length() - 1)
    extra = n - p
    cur = [b.copy() for b in bufs]
    sends = []
    # @step:3 N 不是 2 的幂时，前 2r 张卡里的偶数号先把缓冲区加到右边的奇数号上
    for r in range(0, 2 * extra, 2):
        cur[r + 1] = cur[r + 1] + cur[r]
        sends.append((r, r + 1, cur[r].size))
    # 参加的 p 张卡，下标 i 是新的序号
    ranks = [r for r in range(n) if r >= 2 * extra or r % 2 == 1]
    # @step:4 剩下 2 的幂张卡，第 k 步和 i ^ k 交换整个缓冲区、相加
    k = 1
    while k < p:
        # 💡 i 和 i ^ k 互为伙伴，两两交换，每张卡上的结果一样
        partner = [i ^ k for i in range(p)]  # @hl:rd
        new = [cur[ranks[i]] + cur[ranks[partner[i]]] for i in range(p)]
        sends += [(ranks[i], ranks[partner[i]], cur[ranks[i]].size) for i in range(p)]
        for i in range(p):
            cur[ranks[i]] = new[i]
        k *= 2
    for r in range(0, 2 * extra, 2):  # 结果发回给折进去的偶数号
        cur[r] = cur[r + 1].copy()
        sends.append((r + 1, r, cur[r].size))
    return cur, sends


def hierarchical_all_reduce(bufs, g):
    """分层：节点内 ring reduce-scatter，跨节点在每个本地序号上 ring all-reduce 自己那一片，
    节点内 ring all-gather"""
    _check_bufs(bufs)
    _check_nodes(bufs, g)
    n = len(bufs)
    g = int(g)
    nodes = n // g
    sends = []
    parts = [np.array_split(b.copy(), g) for b in bufs]
    # @step:5 节点内 ring reduce-scatter，本地序号 j 拿到第 j 片在节点内的和
    for node in range(nodes):
        ids = [node * g + j for j in range(g)]
        for s in range(g - 1):
            msgs = [(j, (j - 1 - s) % g, parts[ids[j]][(j - 1 - s) % g].copy())
                    for j in range(g)]
            for j, c, data in msgs:
                parts[ids[(j + 1) % g]][c] += data
                sends.append((ids[j], ids[(j + 1) % g], data.size))
    # @step:6 跨节点只传 1/g，各节点本地序号 j 的卡对第 j 片做 ring all-reduce
    for j in range(g):
        ids = [node * g + j for node in range(nodes)]
        out, s2 = ring_all_reduce([parts[i][j] for i in ids])  # @hl:hier
        for i, o in zip(ids, out):
            parts[i][j] = o
        sends += [(ids[a], ids[b], m) for a, b, m in s2]
    # @step:7 节点内 ring all-gather，每张卡拿回整个缓冲区
    for node in range(nodes):
        ids = [node * g + j for j in range(g)]
        for s in range(g - 1):
            msgs = [(j, (j - s) % g, parts[ids[j]][(j - s) % g].copy())
                    for j in range(g)]
            for j, c, data in msgs:
                parts[ids[(j + 1) % g]][c] = data
                sends.append((ids[j], ids[(j + 1) % g], data.size))
    return [np.concatenate(p) for p in parts], sends


def ddp_buckets(sizes, caps):
    """按给的顺序装桶：整个张量放进当前的桶，桶的字节数不小于当前的上限就关上、
    换下一个上限（最后一个一直用下去）"""
    _check_sizes(sizes, caps)
    # @step:8 按反向里梯度就绪的顺序放整个张量，桶不小于上限就关上，交给 all-reduce
    out, cur, total, k = [], [], 0, 0
    for i, s in enumerate(sizes):
        cur.append(i)
        total += s
        # ⚠️ 先放进去再比上限，桶可以超过上限；放之前就按上限关桶不是 DDP 的规则
        if total >= caps[min(k, len(caps) - 1)]:  # @hl:comm
            out.append(cur)
            cur, total, k = [], 0, k + 1
    if cur:
        out.append(cur)
    return out


# @endregion


def allreduce_time(algo, n, m, g, a_in, b_in, a_out, b_out):
    """α-β 模型下一次 all-reduce 的时间：n 张卡、每节点 g 张，每张卡 m 字节；a 是一条消息的延迟，b 是每字节的时间"""
    _check_alg(algo, n, m, g, (a_in, b_in, a_out, b_out))
    nodes = n // g
    if algo == 'ring':
        return 2 * (n - 1) * (a_out + m * b_out / n)
    if algo == 'rd':
        return math.log2(g) * (a_in + m * b_in) + math.log2(nodes) * (a_out + m * b_out)
    return 2 * (g - 1) * (a_in + m * b_in / g) + 2 * (nodes - 1) * (a_out + m * b_out / n)


def comm_timeline(ready, comm):
    """一个桶在 ready[i] 就绪、要通信 comm[i]；通信排成一队，返回每个桶的 (开始, 结束)"""
    _check_spans(ready, comm)
    spans, end = [], 0.0
    for r, c in zip(ready, comm):
        start = max(r, end)
        end = start + c
        spans.append((start, end))
    return spans
# torch 2.12.0 和 2.15.0 的 DDP 默认（字节）：第一轮反向以后按梯度就绪的顺序重新装桶，第一个桶的上限 1 MiB，其余 25 MiB
DDP_FIRST_BUCKET_BYTES = 1024 * 1024
DDP_BUCKET_BYTES = 25 * 1024 * 1024


def ddp_default_buckets(sizes):
    """按默认上限装桶，sizes 是按就绪顺序排的梯度字节数"""
    return ddp_buckets(sizes, [DDP_FIRST_BUCKET_BYTES, DDP_BUCKET_BYTES])


def accumulate_and_sync(replicas, micro_batches, loss_fn):
    """数据并行加梯度累积（CPU 上的 torch）：每张卡一个模型副本，A 个 micro-batch 只在本地累加梯度（no_sync），
    最后一个 micro-batch 以后把梯度 all-reduce 再除以卡数；返回 all-reduce 的次数。每个 micro-batch 的 loss 是平均，除以 A 再反传。"""
    import torch

    n = len(replicas)
    if n == 0 or len(micro_batches) != n or len({len(mb) for mb in micro_batches}) != 1 or len(micro_batches[0]) == 0:
        raise ValueError('needs one replica per GPU and the same non-zero number of micro-batches on every GPU')
    a = len(micro_batches[0])
    syncs = 0
    for i in range(a):
        for model, batches in zip(replicas, micro_batches):
            x, y = batches[i]
            (loss_fn(model(x), y) / a).backward()  # no_sync：只在本地累加
        if i == a - 1:  # 最后一个 micro-batch：all-reduce 一次，再除以卡数
            for ps in zip(*(list(m.parameters()) for m in replicas)):
                out, _ = ring_all_reduce([p.grad.detach().reshape(-1).numpy() for p in ps])
                for p, o in zip(ps, out):
                    p.grad = torch.from_numpy(o / n).reshape(p.shape)
            syncs += 1
    return syncs


def grad_ready_order(model, loss_fn):
    """反向里梯度就绪的顺序（CPU 上的 torch）：给每个参数挂 post-accumulate-grad 钩子，记下名字。
    DDP 第一轮反向以后按这个顺序重新装桶；钩子用完就摘掉，梯度留在 .grad 里。"""
    names = []
    hooks = [p.register_post_accumulate_grad_hook(lambda _, name=name: names.append(name)) for name, p in model.named_parameters()]
    try:
        loss_fn(model).backward()
    finally:
        for h in hooks:
            h.remove()
    return names


# 图的孪生：src/lib/collectives.ts 的常数和读数（µs、MiB）
FIG_G = 8
FIG_AI, FIG_BI, FIG_AO, FIG_BO = 2, 5, 20, 30
FIG_NS = [16, 32, 64, 128, 256, 512, 1024]
FIG_CAPS = [4, 16, 25, 64, 256]
FIG_SIZES = [16, 8] * 6
FIG_BWD = 30
FIG_DDP_N = 64
FIG_SMALL = 1 / 1024
FIG_BIG = 1024


def figure_time(algo, n, m):
    """clTime 的孪生（守卫和 TypeScript 一样先查卡数、再查消息、最后查算法）"""
    if not (_int(n) and n >= 2 * FIG_G and math.log2(n) == int(math.log2(n))):
        raise ValueError(f'the GPU count is a power of 2, at least 16 (two nodes of 8), got {_js(n)}')
    if not (_num(m) and math.isfinite(m) and m > 0):
        raise ValueError(f'a message size must be a positive finite number of MiB, got {_js(m)}')
    if algo not in ('ring', 'rd', 'hier'):
        raise ValueError(f'the algorithm is one of ring, rd, hier, got {algo}')
    return allreduce_time(algo, int(n), m, FIG_G, FIG_AI, FIG_BI, FIG_AO, FIG_BO)


def figure_cross(n):
    """clCross 的孪生：recursive doubling 和分层一样快的消息（MiB）"""
    if not (_int(n) and n >= 2 * FIG_G and math.log2(n) == int(math.log2(n))):
        raise ValueError(f'the GPU count is a power of 2, at least 16 (two nodes of 8), got {_js(n)}')
    nodes = n / FIG_G
    lat = 2 * (FIG_G - 1) * FIG_AI + 2 * (nodes - 1) * FIG_AO - (math.log2(FIG_G) * FIG_AI + math.log2(nodes) * FIG_AO)
    bw = math.log2(FIG_G) * FIG_BI + math.log2(nodes) * FIG_BO - (2 * (FIG_G - 1) * FIG_BI / FIG_G + 2 * (nodes - 1) * FIG_BO / n)
    return lat / bw


def figure_timeline(cap):
    """clTimeline 的孪生：返回 (每个桶的 (大小, 就绪, 开始, 结束), 反向, 通信合计, 结束)"""
    if not (_num(cap) and math.isfinite(cap) and cap > 0):
        raise ValueError(f'a bucket cap must be a positive finite number of MiB, got {_js(cap)}')
    groups = ddp_buckets(FIG_SIZES, [cap])
    sizes = [sum(FIG_SIZES[i] for i in b) for b in groups]
    ready = list(np.cumsum(sizes) * FIG_BWD)
    comm = [min(figure_time(a, FIG_DDP_N, s) for a in ('ring', 'rd', 'hier')) for s in sizes]
    spans = comm_timeline(ready, comm)
    return [(s, float(r), a, b) for s, r, (a, b) in zip(sizes, ready, spans)], sum(FIG_SIZES) * FIG_BWD, sum(comm), spans[-1][1]


def _prec3(x):
    """toPrecision(3)：按 x 的精确值取三位有效数字，正好在中点时取大的；进位到 10 的下一个幂时少留一位小数"""
    d = decimal.Decimal(float(x))
    e = d.adjusted()
    q = d.quantize(decimal.Decimal(1).scaleb(e - 2), rounding=decimal.ROUND_HALF_UP)
    if q.adjusted() > e:
        q = d.quantize(decimal.Decimal(1).scaleb(e - 1), rounding=decimal.ROUND_HALF_UP)
    return f'{q:f}'


def figure_fmt_time(us):
    """clFmtTime 的孪生"""
    if not (_num(us) and 1 <= us < 1e9):
        raise ValueError(f'a time in [1, 1e9) µs, got {_js(us)}')
    if float(_prec3(us)) < 1000:
        return f'{_prec3(us)}\u00a0µs'
    ms = us / 1000
    if float(_prec3(ms)) < 1000:
        return f'{_prec3(ms)}\u00a0ms'
    return f'{_prec3(ms / 1000)}\u00a0s'


def figure_fmt_size(mib):
    """clFmtSize 的孪生"""
    if not (_num(mib) and 1 <= mib < 1000):
        raise ValueError(f'a size in [1, 1000) MiB, got {_js(mib)}')
    return f'{_prec3(mib)}\u00a0MiB'


def figure_readouts(ni, ci):
    """clReadouts 的孪生"""
    if not (_int(ni) and 0 <= ni <= 6):
        raise ValueError(f'the GPU switch is an integer in [0, 6], got {_js(ni)}')
    if not (_int(ci) and 0 <= ci <= 4):
        raise ValueError(f'the bucket switch is an integer in [0, 4], got {_js(ci)}')
    n, cap = FIG_NS[int(ni)], FIG_CAPS[int(ci)]
    buckets, bwd, comm, end = figure_timeline(cap)
    t = {a: (figure_fmt_time(figure_time(a, n, FIG_SMALL)), figure_fmt_time(figure_time(a, n, FIG_BIG))) for a in ('ring', 'rd', 'hier')}
    return {
        'n': _js(n),
        'cap': _js(cap),
        'ringS': t['ring'][0],
        'ringB': t['ring'][1],
        'rdS': t['rd'][0],
        'rdB': t['rd'][1],
        'hierS': t['hier'][0],
        'hierB': t['hier'][1],
        'cross': figure_fmt_size(figure_cross(n)),
        'buckets': _js(len(buckets)),
        'sizes': '、'.join(_js(b[0]) for b in buckets),
        'bwd': figure_fmt_time(bwd),
        'comm': figure_fmt_time(comm),
        'exposed': figure_fmt_time(end - bwd),
    }
```

三种 all-reduce 都在 NumPy 的缓冲区上模拟，每发一条消息记一条 `(src, dst, 元素数)`，测试按这个表数步数和字节，和 α-β 模型的系数对上（$N = 16, 32, 64$ 每节点 8 张卡、$N = 64$ 每节点 4 张、$N = 16$ 每节点 2 张、$N = 8$ 每节点 1 张）。`ddp_buckets` 的规则照 `torch` 的 `_compute_bucket_assignment_by_size`（整个张量放进去，桶不小于上限就关上，第一个桶的上限单独给）；测试拿 300 组随机的大小和上限和 `torch` 自己的函数比，再对上 `torch` 2.12.0 和 2.15.0 的默认值（第一个桶 1 MiB、后面每个 25 MiB）和 `compute_bucket_size_limits` 的返回。`accumulate_and_sync` 和 `grad_ready_order` 只用 CPU 上的 autograd 和 `register_post_accumulate_grad_hook`，不建进程组（测试最后查 `torch.distributed.is_initialized()` 是假）。

- [ ] **Step 4: 跑 pytest，确认通过**

Run: `npm run test:py -- solutions/distributed/test_collectives.py`，再用 `/private/tmp/p8d-t215/bin/python -m pytest solutions/distributed/test_collectives.py` 跑一次（没有这个 venv 就跳过）
Expected：两次都是 `72 passed`（`torch` 2.12.0 和 2.15.0）。跑完 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/distributed/test_collectives.py -o addopts= -q`，再用 `PYTHONDONTWRITEBYTECODE=1 /private/tmp/p8d-t215/bin/python -m pytest solutions/distributed/test_collectives.py -o addopts= -q` 跑一次（没有这个 venv 就跳过），看到失败后恢复（先 `cp solutions/distributed/collectives.py .superpowers/sdd/15a-logs/bak/collectives.py.bak`，看完 `cp` 回来，再 `cmp`；每次跑之前清掉 `__pycache__`）。都改 `solutions/distributed/collectives.py`，失败的数两个 Python 一样：

`solutions/distributed/collectives.py`：

1. `        msgs = [(r, (r - s) % n, parts[r][(r - s) % n].copy()) for r in range(n)]` 改成 `        msgs = [(r, (r - s + 1) % n, parts[r][(r - s + 1) % n].copy()) for r in range(n)]`（reduce-scatter 的片差一）：`22 failed`
2. `            parts[(r + 1) % n][c] += data\n            sends.append((r, (r + 1) % n, data.size))` 改成 `            parts[(r - 1) % n][c] += data\n            sends.append((r, (r - 1) % n, data.size))`（reduce-scatter 发给左边）：`17 failed`
3. `        msgs = [(r, (r + 1 - s) % n, parts[r][(r + 1 - s) % n].copy()) for r in range(n)]` 改成 `        msgs = [(r, (r - s) % n, parts[r][(r - s) % n].copy()) for r in range(n)]`（all-gather 的片差一）：`22 failed`
4. `            parts[(r + 1) % n][c] = data\n` 改成 `            parts[(r + 1) % n][c] += data\n`（all-gather 也相加）：`22 failed`
5. `    parts = [np.array_split(b.copy(), n) for b in bufs]` 改成 `    parts = [np.array_split(b, n) for b in bufs]`（ring 原地改输入）：`10 failed`
6. `    for s in range(n - 1):\n        msgs = [(r, (r - s) % n` 改成 `    for s in range(n - 2):\n        msgs = [(r, (r - s) % n`（reduce-scatter 少一步）：`32 failed`
7. `        partner = [i ^ k for i in range(p)]  # @hl:rd` 改成 `        partner = [(i + k) % p for i in range(p)]  # @hl:rd`（伙伴不是 i ^ k）：`5 failed`
8. `    p = 1 << (n.bit_length() - 1)` 改成 `    p = n`（不是 2 的幂时不折）：`14 failed`
9. `    for r in range(0, 2 * extra, 2):  # 结果发回给折进去的偶数号\n        cur[r] = cur[r + 1].copy()` 改成 `    for r in range(0, 2 * extra, 2):  # 结果发回给折进去的偶数号\n        pass`（不发回去）：`13 failed`
10. `        cur[r + 1] = cur[r + 1] + cur[r]\n` 改成 `        cur[r + 1] = cur[r + 1] + cur[r] + cur[r]\n`（折进去时加了两遍）：`13 failed`
11. `    cur = [b.copy() for b in bufs]\n    sends = []\n    # @step:3` 改成 `    cur = list(bufs)\n    sends = []\n    # @step:3`（recursive doubling 不复制（检查原地））：`1 failed`
12. `            msgs = [(j, (j - 1 - s) % g, parts[ids[j]][(j - 1 - s) % g].copy())` 改成 `            msgs = [(j, (j - s) % g, parts[ids[j]][(j - s) % g].copy())`（节点内 reduce-scatter 的片差一）：`10 failed`
13. `        out, s2 = ring_all_reduce([parts[i][j] for i in ids])  # @hl:hier` 改成 `        out, s2 = ring_all_reduce([np.concatenate(parts[i]) for i in ids])  # @hl:hier`（跨节点传整个缓冲区）：`14 failed`
14. `        ids = [node * g + j for node in range(nodes)]` 改成 `        ids = [i for i in range(n) if i % g == j or True]`（每张卡都参加每一片的跨节点 all-reduce）：`14 failed`
15. `            msgs = [(j, (j - s) % g, parts[ids[j]][(j - s) % g].copy())` 改成 `            msgs = [(j, (j - 1 - s) % g, parts[ids[j]][(j - 1 - s) % g].copy())`（节点内 all-gather 的片差一）：`10 failed`
16. `    for node in range(nodes):\n        ids = [node * g + j for j in range(g)]\n        for s in range(g - 1):\n            msgs = [(j, (j - s) % g` 改成 `    for node in range(nodes - 1):\n        ids = [node * g + j for j in range(g)]\n        for s in range(g - 1):\n            msgs = [(j, (j - s) % g`（最后一个节点不做 all-gather（各卡结果不同））：`10 failed`
17. `        if total >= caps[min(k, len(caps) - 1)]:  # @hl:comm` 改成 `        if total > caps[min(k, len(caps) - 1)]:  # @hl:comm`（等于上限不关桶）：`5 failed`
18. `        if total >= caps[min(k, len(caps) - 1)]:  # @hl:comm` 改成 `        if total >= caps[-1]:  # @hl:comm`（第一个桶也用最后的上限）：`3 failed`
19. `            cur, total, k = [], 0, k + 1` 改成 `            cur, total, k = [], 0, k`（上限不往后换）：`3 failed`
20. `    for i, s in enumerate(sizes):\n        cur.append(i)\n        total += s` 改成 `    for i, s in enumerate(sizes):\n        if cur and total + s > caps[min(k, len(caps) - 1)]:\n            out.append(cur)\n            cur, total, k = [], 0, k + 1\n        cur.append(i)\n        total += s`（超过上限以前先关桶）：`6 failed`
21. `DDP_FIRST_BUCKET_BYTES = 1024 * 1024\n` 改成 `DDP_FIRST_BUCKET_BYTES = 1024 * 1024 + 1\n`（第一个桶上限多 1）：`2 failed`
22. `DDP_FIRST_BUCKET_BYTES = 1024 * 1024\n` 改成 `DDP_FIRST_BUCKET_BYTES = 1024 * 1024 - 4\n`（第一个桶上限少 4）：`2 failed`
23. `DDP_BUCKET_BYTES = 25 * 1024 * 1024\n` 改成 `DDP_BUCKET_BYTES = 25 * 1024 * 1024 + 1\n`（桶上限多 1）：`2 failed`
24. `DDP_BUCKET_BYTES = 25 * 1024 * 1024\n` 改成 `DDP_BUCKET_BYTES = 25 * 1024 * 1024 - 4\n`（桶上限少 4）：`2 failed`
25. `        start = max(r, end)\n` 改成 `        start = end\n`（桶没装满就开始通信）：`3 failed`
26. `        start = max(r, end)\n` 改成 `        start = r\n`（通信不排队）：`4 failed`
27. `        return 2 * (n - 1) * (a_out + m * b_out / n)` 改成 `        return 2 * (n - 1) * (a_out + m * b_out)`（ring 的带宽系数写成 2(N − 1)）：`7 failed`
28. `        return 2 * (n - 1) * (a_out + m * b_out / n)` 改成 `        return 2 * (a_out + m * b_out * (n - 1) / n)`（ring 的系数写成 2、2(N − 1)/N 只留在带宽上）：`8 failed`
29. `        return 2 * (n - 1) * (a_out + m * b_out / n)` 改成 `        return (n - 1) * (a_out + m * b_out / n)`（ring 的系数写成 N − 1）：`8 failed`
30. `        return math.log2(g) * (a_in + m * b_in) + math.log2(nodes) * (a_out + m * b_out)` 改成 `        return math.log2(g) * (a_out + m * b_in) + math.log2(nodes) * (a_in + m * b_out)`（recursive doubling 的两个延迟换了）：`9 failed`
31. `    return 2 * (g - 1) * (a_in + m * b_in / g) + 2 * (nodes - 1) * (a_out + m * b_out / n)` 改成 `    return 2 * (g - 1) * (a_out + m * b_in / g) + 2 * (nodes - 1) * (a_in + m * b_out / n)`（分层的两个延迟换了）：`8 failed`
32. `    return 2 * (g - 1) * (a_in + m * b_in / g) + 2 * (nodes - 1) * (a_out + m * b_out / n)` 改成 `    return 2 * (g - 1) * (a_in + m * b_in / g) + 2 * (nodes - 1) * (a_out + m * b_out / nodes)`（分层跨节点传 1/节点数）：`7 failed`
33. `                    p.grad = torch.from_numpy(o / n).reshape(p.shape)` 改成 `                    p.grad = torch.from_numpy(o).reshape(p.shape)`（不除以卡数）：`3 failed`
34. `                    p.grad = torch.from_numpy(o / n).reshape(p.shape)` 改成 `                    p.grad = torch.from_numpy(o / n / n).reshape(p.shape)`（除了两次）：`3 failed`
35. `        if i == a - 1:  # 最后一个 micro-batch：all-reduce 一次，再除以卡数` 改成 `        if True:  # 最后一个 micro-batch：all-reduce 一次，再除以卡数`（每个 micro-batch 都 all-reduce）：`2 failed`
36. `            (loss_fn(model(x), y) / a).backward()` 改成 `            loss_fn(model(x), y).backward()`（loss 不除以 A）：`2 failed`
37. `    hooks = [p.register_post_accumulate_grad_hook(lambda _, name=name: names.append(name)) for name, p in model.named_parameters()]\n    try:\n        loss_fn(model).backward()\n    finally:\n        for h in hooks:\n            h.remove()\n    return names` 改成 `    hooks = [p.register_post_accumulate_grad_hook(lambda _, name=name: names.append(name)) for name, p in model.named_parameters()]\n    try:\n        loss_fn(model).backward()\n    finally:\n        for h in hooks:\n            h.remove()\n    return [n for n, _ in model.named_parameters()]`（就绪顺序写成正向的参数顺序）：`1 failed`
38. `        for h in hooks:\n            h.remove()\n` 改成 `        pass\n`（钩子不摘）：`1 failed`
39. `    if not (_int(g) and 1 <= g <= bufs[0].size and n % g == 0):` 改成 `    if not (_int(g) and 1 <= g and n % g == 0):`（分层不查每张卡的元素数）：`1 failed`
40. `    if any(b.shape != bufs[0].shape for b in bufs) or bufs[0].ndim != 1 or bufs[0].size == 0:` 改成 `    if any(b.shape != bufs[0].shape for b in bufs) or bufs[0].size == 0:`（不查一维）：`1 failed`
41. `    if not all(np.issubdtype(b.dtype, np.floating) and np.all(np.isfinite(b)) for b in bufs):` 改成 `    if not all(np.all(np.isfinite(b)) for b in bufs):`（不查浮点）：`1 failed`
42. `    if not (_int(g) and g >= 1 and int(g) & (int(g) - 1) == 0 and _int(n) and n >= 2 * g and n % g == 0 and int(n // g) & int(n // g - 1) == 0):` 改成 `    if not (_int(g) and g >= 1 and _int(n) and n >= 2 * g and n % g == 0 and int(n // g) & int(n // g - 1) == 0):`（不查 g 是 2 的幂）：`1 failed`
43. `    if not all(_num(x) and math.isfinite(x) and x >= 0 for x in coefs):` 改成 `    if not all(_num(x) and x >= 0 for x in coefs):`（不查系数有限）：`1 failed`
44. `    if not (len(ready) == len(comm) > 0 and all(` 改成 `    if not (len(ready) > 0 and all(`（不查两个列表一样长）：`1 failed`
45. `    if n == 0 or len(micro_batches) != n or len({len(mb) for mb in micro_batches}) != 1 or len(micro_batches[0]) == 0:` 改成 `    if n == 0 or len(micro_batches) != n or len(micro_batches[0]) == 0:`（不查各卡 micro-batch 一样多）：`1 failed`
46. `    if not (_num(us) and 1 <= us < 1e9):` 改成 `    if not (_num(us) and 1 <= us <= 1e9):`（时间读数收 1e9）：`1 failed`
47. `    if float(_prec3(us)) < 1000:` 改成 `    if us < 1000:`（999.5 µs 写成 µs）：`1 failed`
48. `    if not (_num(mib) and 1 <= mib < 1000):` 改成 `    if not (_num(mib) and 1 < mib < 1000):`（大小读数不收 1）：`1 failed`
49. `    if not (_int(ni) and 0 <= ni <= 6):` 改成 `    if not (_int(ni) and 0 <= ni <= 7):`（卡数开关收 7）：`1 failed`
50. `    if not (_int(ci) and 0 <= ci <= 4):` 改成 `    if not (_num(ci) and 0 <= ci <= 4):`（桶开关收 0.5）：`1 failed`
51. `    if not (_int(n) and n >= 2 * FIG_G and math.log2(n) == int(math.log2(n))):\n        raise ValueError(f'the GPU count is a power of 2, at least 16 (two nodes of 8), got {_js(n)}')\n    if not (_num(m)` 改成 `    if not (_int(n) and n >= FIG_G and math.log2(n) == int(math.log2(n))):\n        raise ValueError(f'the GPU count is a power of 2, at least 16 (two nodes of 8), got {_js(n)}')\n    if not (_num(m)`（孪生收 8 卡）：`1 failed`
52. `    lat = 2 * (FIG_G - 1) * FIG_AI + 2 * (nodes - 1) * FIG_AO - (math.log2(FIG_G) * FIG_AI + math.log2(nodes) * FIG_AO)` 改成 `    lat = 2 * (FIG_G - 1) * FIG_AI + 2 * (nodes - 1) * FIG_AO - (math.log2(FIG_G) * FIG_AO + math.log2(nodes) * FIG_AI)`（交点的延迟换了）：`2 failed`
53. `    ready = list(np.cumsum(sizes) * FIG_BWD)` 改成 `    ready = list((np.cumsum(sizes) - sizes) * FIG_BWD)`（桶在第一个梯度就绪时就算就绪）：`3 failed`
54. `FIG_SIZES = [16, 8] * 6` 改成 `FIG_SIZES = [8, 16] * 6`（梯度大小的次序反了）：`4 failed`
55. `FIG_AO, FIG_BO = 2, 5, 20, 30` 改成 `FIG_AO, FIG_BO = 2, 5, 20, 31`（跨节点 β 改了）：`3 failed`
56. `        'sizes': '、'.join(_js(b[0]) for b in buckets),` 改成 `        'sizes': ','.join(_js(b[0]) for b in buckets),`（桶大小的分隔符）：`1 failed`
57. `        return f'{_prec3(us)}\u00a0µs'` 改成 `        return f'{_prec3(us)} µs'`（µs 前面不是不换行的空格）：`2 failed`

第 1 到 26 条是 brief 点名的几种错（ring 的片差一、发错方向、all-gather 也相加，recursive doubling 的伙伴、不折、不发回去，分层的跨节点传整个缓冲区，桶在等于上限时不关、第一个桶的上限、桶不排队），第 27 到 32 条是 α-β 系数，第 33 到 38 条是梯度累积和就绪的顺序，第 39 到 45 条是守卫，后面是图的孪生。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/collectives-ddp.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'distributed/collectives-ddp/';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const TITLE = '「集合通信与数据并行：通信原语、all-reduce 的算法与 DDP 的分桶」那一页';
const SLIDERS = ['卡数 N', '桶的上限'] as const;
const WINDOW = ['2606.22768', '2607.13332', '2610.03457', '10.1145/3789240.3829152', '10.1145/3789240.3828748', '10.1109/HPEC72120.2026.11802082'] as const;
const LINES = {
  ring: 'return [np.concatenate(p) for p in parts], sends',
  rd: 'partner = [i ^ k for i in range(p)]',
  hier: 'out, s2 = ring_all_reduce([parts[i][j] for i in ids])',
  comm: 'if total >= caps[min(k, len(caps) - 1)]:',
} as const;
const KEYS = ['ring', 'rd', 'hier', 'cross', 'bwd', 'comm', 'exposed'] as const;
const PAIRS = ['ring', 'rd', 'hier', 'cross', 'bwd', 'comm', 'exposed', 'end'] as const;
const NB = '\u00a0';

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, name: string) => fig.getByRole('slider', { name, exact: true });
const READS = ['ringS', 'ringB', 'rdS', 'rdB', 'hierS', 'hierB', 'cross', 'bwd', 'buckets', 'sizes', 'comm', 'exposed'] as const;
/** 读数的字（不换行的空格换成普通空格再比；\u00a0 本身在第一个 test 里逐字核对） */
const reads = async (fig: Locator) => (await Promise.all(READS.map((k) => fig.locator(`[data-v="${k}"]`).textContent()))).map((s) => s!.replaceAll(NB, ' '));
/** KaTeX 的公式：按源码找 */
const tex = (loc: Locator, s: string) => expect(loc.locator('annotation[encoding="application/x-tex"]', { hasText: s }), s).not.toHaveCount(0);

/** 滑块先到最左边，再往右走 n 档 */
async function to(fig: Locator, name: string, n: number) {
  await slider(fig, name).press('Home');
  for (let i = 0; i < n; i++) await slider(fig, name).press('ArrowRight');
}

/** 两个取值都在自己的格子里、只占一行（「256 MiB」最宽） */
async function inside(fig: Locator, at: string) {
  const vals = fig.locator('.viz-slider__value');
  const over = await vals.evaluateAll((els) => els.map((el) => el.scrollWidth - el.clientWidth));
  expect(over, at).toHaveLength(2);
  for (const o of over) expect(o, `${at}: value inside its column`).toBeLessThanOrEqual(0);
  const lines = await vals.evaluateAll((els) => els.map((el) => el.getBoundingClientRect().height / parseFloat(getComputedStyle(el).fontSize)));
  for (const h of lines) expect(h, `${at}: one line`).toBeLessThan(2);
}

// 左边七档卡数、右边五档桶的上限的读数（和 tests/unit/collectives.test.tsx 的 TABLE_N、TABLE_CAP 一样）
const LEFT: Record<string, string[]> = {
  '16': ['600 µs', '58.2 ms', '26.0 µs', '46.1 ms', '68.0 µs', '12.9 ms', '1.29 MiB'],
  '64': ['2.52 ms', '63.0 ms', '66.1 µs', '108 ms', '308 µs', '16.0 ms', '2.70 MiB'],
  '1024': ['40.9 ms', '102 ms', '146 µs', '231 ms', '5.11 ms', '21.7 ms', '23.8 MiB'],
};
const RIGHT: Record<string, string[]> = {
  '4': ['4.32 ms', '12', '16、8、16、8、16、8、16、8、16、8、16、8', '5.90 ms', '2.06 ms'],
  '16': ['4.32 ms', '7', '16、24、24、24、24、24、8', '4.36 ms', '866 µs'],
  '25': ['4.32 ms', '4', '40、32、40、32', '3.44 ms', '798 µs'],
  '64': ['4.32 ms', '3', '64、72、8', '3.13 ms', '1.60 ms'],
  '256': ['4.32 ms', '1', '144', '2.51 ms', '2.51 ms'],
};

test('every slider track is wider than 100px, every name and value fits, and both ends of both sliders give the readouts', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.clx');
  for (const name of SLIDERS) {
    expect((await slider(fig, name).boundingBox())!.width, name).toBeGreaterThan(100);
    expect((await fig.locator('.viz-slider__label span', { hasText: new RegExp(`^${name}$`) }).boundingBox())!.height, name).toBeLessThan(30);
  }
  const at = async (n: string, cap: string) => {
    await expect(slider(fig, '卡数 N'), `${n} ${cap}`).toHaveAttribute('aria-valuetext', n);
    await expect(slider(fig, '桶的上限'), `${n} ${cap}`).toHaveAttribute('aria-valuetext', `${cap}${NB}MiB`);
    await expect(box, `${n} ${cap}`).toHaveAttribute('data-n', n);
    await expect(box, `${n} ${cap}`).toHaveAttribute('data-cap', cap);
    expect(await reads(fig), `${n} ${cap}`).toEqual([...LEFT[n], ...RIGHT[cap]]);
    await expect(fig.locator('text.clx__title').first(), `${n} ${cap}`).toHaveText(`${n} 卡 all-reduce 的时间`);
    await inside(fig, `N = ${n}、上限 ${cap} MiB`);
  };
  // 初值：64 张卡，桶的上限 25 MiB
  await at('64', '25');
  // toHaveText 会把不换行的空格折成普通的空格，读数行里的 \u00a0 用 textContent 逐字核对
  expect(await fig.locator('.clx__row-read').evaluateAll((els) => els.map((e) => e.textContent))).toEqual([
    `ring：1${NB}KiB 时 2.52${NB}ms，1${NB}GiB 时 63.0${NB}ms`,
    `recursive doubling：66.1${NB}µs、108${NB}ms`,
    `分层：308${NB}µs、16.0${NB}ms`,
    `消息小于 2.70${NB}MiB 时 recursive doubling 最快，再大分层最快`,
    `反向 4.32${NB}ms，梯度装进 4 个桶：40、32、40、32${NB}MiB`,
    `通信合计 3.44${NB}ms（这些桶在 64 卡上都是分层最快）`,
    `反向结束以后还要等 798${NB}µs`,
  ]);
  await slider(fig, '卡数 N').press('Home');
  await at('16', '25');
  await slider(fig, '桶的上限').press('Home');
  await at('16', '4');
  await slider(fig, '卡数 N').press('End');
  await at('1024', '4');
  await slider(fig, '桶的上限').press('End');
  await at('1024', '256');
  await slider(fig, '卡数 N').press('Home');
  await at('16', '256');
  // 对比题里说到的另外两档桶
  await to(fig, '卡数 N', 2);
  await to(fig, '桶的上限', 1);
  await at('64', '16');
  await to(fig, '桶的上限', 3);
  await at('64', '64');
  expect(errors).toEqual([]);
});

/** 指着一条线、交点的圈或右边的一段：线按坐标点在第 n 个点上，圈点在圆心，矩形点在中心 */
async function pointAt(page: Page, el: Locator, n: number, want: string, mobile: boolean) {
  await el.evaluate((e) => e.scrollIntoView({ block: 'center' }));
  const xy = await el.evaluate((e, i) => {
    const m = (e as SVGGraphicsElement).getScreenCTM()!;
    let p: { x: number; y: number };
    if (e instanceof SVGPolylineElement) p = e.points.getItem(i);
    else if (e instanceof SVGCircleElement) p = { x: e.cx.baseVal.value, y: e.cy.baseVal.value };
    else {
      const r = e as SVGRectElement;
      p = { x: r.x.baseVal.value + r.width.baseVal.value / 2, y: r.y.baseVal.value + r.height.baseVal.value / 2 };
    }
    return { x: m.a * p.x + m.c * p.y + m.e, y: m.b * p.x + m.d * p.y + m.f };
  }, n);
  // 指针落在这一组自己的热区上（线是剪开的带子，圈是透明的大圈，右边是那一段本身）
  const hit = await page.evaluate(({ x, y }) => {
    const e = document.elementFromPoint(x, y);
    return `${e?.getAttribute('class')} ${e?.closest('[data-hl]')?.getAttribute('data-hl')}`;
  }, xy);
  expect(hit, want).toBe(want);
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}
const curveOf = (fig: Locator, key: string) => fig.locator(`.clx__set--${key} polyline.clx__curve`);
/** 默认 64 张卡时指的点：ring 在 1/32 MiB（第 40 个点），recursive doubling 在 1/128 MiB（第 24 个），分层在约 430 MiB（第 150 个）；三条线在这些地方彼此隔着 15 px 以上，也离交点的圈远 */
const AT = { ring: 40, rd: 24, hier: 150 } as const;
const target = (fig: Locator, key: (typeof KEYS)[number]) => {
  if (key === 'ring' || key === 'rd' || key === 'hier') return { el: curveOf(fig, key), n: AT[key], want: `clx__hitband ${key}` };
  if (key === 'cross') return { el: fig.locator('circle.clx__hitring'), n: 0, want: 'clx__hitring cross' };
  if (key === 'exposed') return { el: fig.locator('rect.clx__exposed').first(), n: 0, want: 'clx__exposed exposed' };
  return { el: fig.locator(`.clx__set--${key} rect.clx__seg`).nth(1), n: 0, want: `clx__seg clx__seg--${key} clx__seg--b ${key}` };
};

test('each readout row lights its group and its code line, and pointing at a curve, the ring or a segment lights the row', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  // 每个 key 在图里挂一组、一行读数；ring、rd、hier、comm 在解法里各挂一行。图例的八对没有 key：每一对讲它那一组，「反向结束」点亮哪一组都变淡
  for (const key of KEYS) {
    const fig = await open(page);
    const row = fig.locator(`.clx__row-read[data-hl="${key}"]`);
    await row.scrollIntoViewIfNeeded();
    await point(row, mobile);
    await expect(fig.locator(`.clx__set--${key}`), key).toHaveAttribute('data-hl-on', '');
    await expect(fig.locator('[data-hl-on]'), key).toHaveCount(2);
    const coded = key in LINES;
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(coded ? 3 : 2);
    if (coded) await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`), key).toContainText(LINES[key as keyof typeof LINES]);
    for (const p of PAIRS) await expect(fig.locator(`.clx__pair--${p}`), `${key} ${p}`).toHaveCSS('opacity', p === key ? '1' : '0.25');
  }
  const fig = await open(page);
  const lit = fig.locator('.clx__row-read[data-hl-on]');
  // 相邻两次指的 key 都不一样（触屏上再点一次同一个 key 会取消）
  for (const key of ['ring', 'cross', 'rd', 'bwd', 'hier', 'comm', 'exposed', 'ring'] as const) {
    const t = target(fig, key);
    await pointAt(page, t.el, t.n, t.want, mobile);
    await expect(lit, key).toHaveAttribute('data-hl', key);
    await expect(lit, key).toHaveCount(1);
  }
  // 卡数两头，三条线也都指得到（交点移动，指的点不变）
  for (const n of [0, 6]) {
    await to(fig, '卡数 N', n);
    for (const key of ['rd', 'hier', 'ring'] as const) {
      const t = target(fig, key);
      await pointAt(page, t.el, t.n, t.want, mobile);
      await expect(lit, `${n} ${key}`).toHaveAttribute('data-hl', key);
    }
  }
  // 代码的一行也点亮图里的那一组
  await point(page.locator(`${CODE} .ac__ln[data-hl="hier"] span`).first(), mobile);
  await expect(fig.locator('.clx__set--hier')).toHaveAttribute('data-hl-on', '');
  // 框、网格、反向结束的线、看得见的线和圈、图例和字都不接指针
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  for (const sel of ['rect.clx__frame', 'line.clx__grid', 'line.clx__end', 'polyline.clx__curve', 'circle.clx__ring', 'line.clx__swatch', 'rect.clx__swatch', 'circle.clx__swatch', 'text.clx__name', 'text.clx__title', 'text.clx__tick', 'text.clx__ytick'])
    expect(await pe(fig.locator(sel).first()), sel).toBe('none');
  for (const sel of ['polygon.clx__hitband', 'circle.clx__hitring', '.clx__set rect.clx__seg', '.clx__set rect.clx__exposed']) expect(await pe(fig.locator(sel).first()), sel).toBe('all');
});

test('the code is the 手撕 of the page, the page has six questions, and every number in the answers, the prose and the callout is there', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/distributed/collectives.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def ring_all_reduce(bufs):');
  for (const t of ['def recursive_doubling_all_reduce(bufs):', 'def hierarchical_all_reduce(bufs, g):', 'def ddp_buckets(sizes, caps):', 'p = 1 << (n.bit_length() - 1)', 'cur[r + 1] = cur[r + 1] + cur[r]', 'parts[ids[(j + 1) % g]][c] += data'])
    await expect(code, t).toContainText(t);
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(9); // 8 个 @step，加上第 1 步之前的 def 几行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  expect(await code.locator('.ac__ln[data-hl]').evaluateAll((els) => els.map((el) => el.getAttribute('data-hl')))).toEqual(['ring', 'rd', 'hier', 'comm']);
  for (const t of ['def figure_readouts', 'def _js', 'def _check_bufs', 'def allreduce_time', 'def comm_timeline', 'def accumulate_and_sync', 'def grad_ready_order']) await expect(code, t).not.toContainText(t);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  for (const [type, n] of [['概念', 2], ['计算', 1], ['对比', 1], ['开放', 1], ['手撕', 1]] as const) await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  const q = (id: string) => page.locator(`#interview .qi[data-qid="coll-${id}"]`);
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
      '1 KiB 时 recursive doubling 66.1 µs、分层 308 µs、ring 2.52 ms；1 GiB 时分层 16.0 ms、ring 63.0 ms、recursive doubling 108 ms',
      '消息小于 2.70 MiB 时 recursive doubling 最快',
      '右边反向 4.32 ms，梯度装进 4 个桶（40、32、40、32 MiB），通信合计 3.44 ms，反向结束以后还要等 798 µs',
      'ring 在 1 KiB 时从 600 µs 涨到 40.9 ms',
      '1 GiB 时从 58.2 ms 涨到 102 ms',
      'recursive doubling 在 1 KiB 时从 26.0 µs 到 146 µs，卡数每翻一倍多一步、多约 20 µs',
      '1 GiB 时从 46.1 ms 到 231 ms',
      '分层在 1 GiB 时只从 12.9 ms 到 21.7 ms',
      '交点从 1.29 MiB 移到 23.8 MiB',
      '12 个桶的通信合计 5.90 ms，比 4.32 ms 的反向还长',
      '多等 2.06 ms',
      '16 MiB 时 7 个桶，多等 866 µs；25 MiB 时最少，798 µs',
      '64 MiB 时 3 个桶（64、72、8 MiB），通信合计 3.13 ms',
      '多等 1.60 ms',
      '256 MiB 时 144 MiB 的梯度全在一个桶里',
      '2.51 ms 全露在外面',
      '12 个桶就是 3.70 ms（本页算的）',
      '默认 25MB',
      '10MB 到 25MB 最快',
      '是 50MB',
      '每个节点 8 条跨节点链路只用上 1 条',
      '（doi 10.1109/HPEC72120.2026.11802082，3 位作者，只看了摘要）',
      '实测快 2.2 倍',
    ],
    ['14\\alpha_{\\text{in}} + 14\\alpha_{\\text{out}} = 308', 'N-1', '2M\\beta_{\\text{out}}'],
  );
  await has(
    q('primitives'),
    ['nccl-tests', '只要用的是点对点的收发', '记在 Rabenseifner 名下', '见「ZeRO-1/2/3 与 FSDP」那一页。'],
    ['2(n-1)/n', '(n-1)/n', '2\\frac{N-1}{N}M'],
  );
  await has(
    q('algorithms'),
    ['§5.3', '引理 4', '定理 1', '§4.5', '（本页算的）', '§4.4、§5.1', '（本页推的）', '1811.05233 v2 §2.2', '1807.11205', 'NCCLHierarchicalAllreduce', 'NCCL 2.32.3', 'CollnetDirect', 'nBytes', 'NCCL 2.4'],
    ['2(N-1)\\alpha + 2\\frac{N-1}{N}M\\beta', '\\lceil 2(N-1)X/N\\rceil', '\\log_2N\\,(\\alpha + M\\beta)', 'r\\oplus2^k', '\\log_2N/2'],
  );
  await has(
    q('calc'),
    ['（14 GB）', '也收 24.5 GB', '合计约 0.245 秒', '约是 ring 的 21%（本页算的）', '（doi 10.1145/3789240.3829152，41 位作者，只看了摘要）', '最多是机架内的 30 倍', '缩短到 1/11', '占用减半'],
    ['1.4\\times10^{10}', '2\\times\\frac78\\times14 = 24.5', '2M = 28', '24.5\\times10^9\\times10^{-11} = 0.245', '= 140', '= 17.92', '3\\times(10\\text{ µs} + 10.24\\text{ ns})\\approx30.03'],
  );
  await has(
    q('low-bandwidth'),
    [
      '见「Batch 大小与梯度噪声尺度：临界 batch 与换 batch 的规则」那一页。',
      '分别快 38% 和 57%',
      '图 11(b)',
      '最多降到 1/5',
      '最多高 3.3 倍',
      '秩 2 时每个 epoch 发 8 MB、SGD 发 1023 MB（136 倍），每个 batch 的时间少 23%，测试精度 94.4% 对 94.3%',
      '困惑度是 15.02',
      '15.30',
      '通信只有它的 1/500',
      '14.72',
      '（10 位作者，只看了摘要）',
      '（5 位作者，只看了摘要）',
      '从 75% 降到 8%',
      '33.4',
      '32.6',
      '28.2',
      '（doi 10.1145/3789240.3828748，30 位作者，只看了摘要）',
      '最多压到 1/4',
      '15.2%',
      '（12 位作者，只看了摘要）',
      '330 个',
      '8.6B 参数、5000 亿 token',
      '63%',
    ],
    ['H = 500', '1/A'],
  );
  await has(
    q('handwrite'),
    ['（find_unused_parameters=False 时）', '1 MiB（dist._DEFAULT_FIRST_BUCKET_BYTES）', '300 组固定种子的随机例子', 'dist._compute_bucket_assignment_by_size'],
    ['r\\oplus2^k', '2\\frac{N/g-1}{N}M'],
  );
  const article = page.locator('.prose');
  await has(
    article,
    [
      '见「ZeRO-1/2/3 与 FSDP」那一页。',
      '见「Batch 大小与梯度噪声尺度：临界 batch 与换 batch 的规则」那一页。',
      '1 KiB 时 recursive doubling 66.1 µs 最快，1 GiB 时分层 16.0 ms 最快，交点在 2.70 MiB',
      '通信合计 3.44 ms，比 4.32 ms 的反向短，反向结束以后还要等 798 µs',
      'ring 在 1 KiB 时要 40.9 ms，交点移到 23.8 MiB',
      '12 个桶的通信合计 5.90 ms，比反向还长，要等 2.06 ms',
      '2.51 ms 的通信全在反向之后',
      '图是示意',
      '每个节点 8 条跨节点链路只用上 1 条',
      '默认的第一个桶是 1 MiB',
      '最后一个在 5.118 ms 结束，比反向多 798 µs',
      '§3.2.4',
    ],
    ['M^* = \\Delta_\\alpha/\\Delta_\\beta', '\\Delta_\\alpha = 11\\times2 + 11\\times20 = 242', '1.25\\times5 + 2.78125\\times30 = 89.6875', 'M^*\\approx2.70', 'S_i = \\max(R_i, E_{i-1})', '\\frac{1}{NA}\\sum_{r,a}\\nabla\\ell_{r,a}'],
  );
  // 速览的三个数
  await expect(page.locator('#overview .stat__v')).toHaveText(['2(N−1)/N', '25MB', '38.0%']);
  // 2026 年 6 月以后的论文只在答案里，速览、正文（含说明框）和图里都没有
  for (const id of WINDOW) {
    await expect(article, id).not.toContainText(id);
    await expect(page.locator('#overview'), id).not.toContainText(id);
    await expect(page.locator(FIG), id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
});

test('the curves, the ring and the segments take their colours, and pointing lights them in --link-hl in both themes', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color' | 'strokeDasharray') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const CLEAR = 'rgba(0, 0, 0, 0)';
  for (const scheme of ['dark', 'light'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    const fig = await open(page);
    const tok = (t: string) => tokenColor(page, t);
    const [accent, latent, ok, text, text2, hl] = await Promise.all(['--accent', '--viz-latent', '--ok', '--text', '--text-2', '--link-hl'].map(tok));
    // 点亮的描边和每一种填色、线色都不一样（反向结束后的那一截填 --text，不用和 --link-hl 一样的 --warn）
    for (const c of [accent, latent, ok, text, text2]) expect(hl, scheme).not.toBe(c);
    const COLOR = { ring: accent, rd: ok, hier: latent } as const;
    const DASH = { ring: 'none', rd: '4px, 3px', hier: 'none' } as const;
    for (const k of ['ring', 'rd', 'hier'] as const) {
      expect(await style(curveOf(fig, k), 'stroke'), `${scheme} ${k}`).toBe(COLOR[k]);
      expect(await style(curveOf(fig, k), 'strokeDasharray'), `${scheme} ${k}`).toBe(DASH[k]);
    }
    const ring = fig.locator('.clx__set--cross circle.clx__ring');
    expect(await style(ring, 'stroke'), scheme).toBe(text);
    const end = fig.locator('line.clx__end:not(.clx__swatch)');
    expect([await style(end, 'stroke'), await style(end, 'strokeDasharray')], scheme).toEqual([text2, '2px, 2px']);
    const comm = fig.locator('.clx__set--comm rect.clx__seg');
    expect(await style(comm.first(), 'fill'), scheme).toBe(accent);
    expect(await style(comm.nth(1), 'fill'), scheme).not.toBe(accent);
    const exposed = fig.locator('.clx__set--exposed rect.clx__exposed');
    expect(await style(exposed, 'fill'), scheme).toBe(text);
    const bwd = fig.locator('.clx__set--bwd rect.clx__seg');
    expect(await style(bwd.first(), 'fill'), scheme).not.toBe(await style(bwd.nth(1), 'fill'));
    // 图例的线、圈和块和图里的一样
    const sw = fig.locator('.clx__key line.clx__swatch');
    expect(await sw.evaluateAll((els) => els.map((el) => `${getComputedStyle(el).stroke} ${getComputedStyle(el).strokeDasharray}`)), scheme).toEqual([`${accent} none`, `${ok} 4px, 3px`, `${latent} none`, `${text2} 2px, 2px`]);
    expect(await style(fig.locator('.clx__key circle.clx__swatch'), 'stroke'), scheme).toBe(text);
    expect(await fig.locator('.clx__key rect.clx__swatch').evaluateAll((els) => els.map((el) => getComputedStyle(el).fill)), scheme).toEqual([await style(bwd.first(), 'fill'), accent, text]);
    await expect(fig.locator('.clx__key text')).toHaveText(['ring', 'recursive doubling', '分层', '交点', '反向', '通信', '反向结束后的通信', '反向结束']);
    expect(await style(fig.locator('[data-v="rdS"]'), 'color'), scheme).toBe(accent);
    const row = (key: string) => fig.locator(`.clx__row-read[data-hl="${key}"]`);
    for (const k of KEYS) await expect(row(k), scheme).toHaveCSS('background-color', CLEAR);
    const pairs = (on: string | null) => Promise.all(PAIRS.map((p) => expect(fig.locator(`.clx__pair--${p}`), `${scheme} ${on} ${p}`).toHaveCSS('opacity', on === null || p === on ? '1' : '0.25')));
    await pairs(null);
    // 指着 recursive doubling 的线：它变成 2.5px 的 --link-hl，热区的带子仍然透明、没有描边
    const t = target(fig, 'rd');
    await pointAt(page, t.el, t.n, t.want, mobile);
    await expect(curveOf(fig, 'rd'), scheme).toHaveCSS('stroke', hl);
    await expect(curveOf(fig, 'rd'), scheme).toHaveCSS('stroke-width', '2.5px');
    const band = fig.locator('.clx__set--rd polygon.clx__hitband');
    await expect(band, scheme).toHaveCSS('stroke', 'none');
    await expect(band, scheme).toHaveCSS('fill', CLEAR);
    expect(await style(curveOf(fig, 'hier'), 'stroke'), scheme).toBe(latent);
    expect(await style(ring, 'stroke'), scheme).toBe(text);
    await expect(row('rd'), scheme).not.toHaveCSS('background-color', CLEAR);
    await pairs('rd');
    // 指着交点的圈：圈变成 2.5px 的 --link-hl，透明的大圈没有描边
    const c = target(fig, 'cross');
    await pointAt(page, c.el, c.n, c.want, mobile);
    await expect(ring, scheme).toHaveCSS('stroke', hl);
    await expect(ring, scheme).toHaveCSS('stroke-width', '2.5px');
    await expect(fig.locator('circle.clx__hitring'), scheme).toHaveCSS('stroke', 'none');
    await expect(fig.locator('circle.clx__hitring'), scheme).toHaveCSS('fill', CLEAR);
    expect(await style(curveOf(fig, 'rd'), 'stroke'), scheme).toBe(ok);
    await pairs('cross');
    // 指着一个通信的桶：这一组的每个桶描 1.5px 的 --link-hl，填色不变
    const m = target(fig, 'comm');
    await pointAt(page, m.el, m.n, m.want, mobile);
    await expect(comm.first(), scheme).toHaveCSS('stroke', hl);
    await expect(comm.first(), scheme).toHaveCSS('stroke-width', '1.5px');
    expect(await style(comm.first(), 'fill'), scheme).toBe(accent);
    expect(await style(bwd.first(), 'stroke'), scheme).not.toBe(hl);
    await pairs('comm');
    // 指着反向结束后的那一截：它描 1.5px 的 --link-hl（不是全局规则的 2.5px），填色不变
    const e = target(fig, 'exposed');
    await pointAt(page, e.el, e.n, e.want, mobile);
    await expect(exposed, scheme).toHaveCSS('stroke', hl);
    await expect(exposed, scheme).toHaveCSS('stroke-width', '1.5px');
    expect(await style(exposed, 'fill'), scheme).toBe(text);
    await pairs('exposed');
  }
});

/** 出了画板的字、压在一起的字 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.clx svg').evaluate((svg: SVGSVGElement) => {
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
  await expect(fig.locator('text.clx__title')).toHaveText(['64 卡 all-reduce 的时间', '64 卡上的 DDP：反向和通信']);
  await expect(fig.locator('text.clx__ytick')).toHaveText(['10 µs', '0.1 ms', '1 ms', '10 ms', '0.1 s', '1 s', '反向', '通信']);
  await expect(fig.locator('text.clx__tick')).toHaveText(['1 KiB', '1 MiB', '1 GiB', '0 ms', '2 ms', '4 ms', '6 ms', '每张卡的消息（对数刻度）', '时间']);
  await expect(fig.locator('.clx__note')).toContainText('示意：两级的 α-β 模型，常数是随手取的');
  // 字都不随滑块动，四个角和默认各查一次
  for (const [n, c] of [[2, 2], [0, 0], [6, 0], [0, 4], [6, 4]] as const) {
    await to(fig, '卡数 N', n);
    await to(fig, '桶的上限', c);
    expect(await stray(fig), `N ${n} cap ${c}`).toEqual([]);
  }
  await expectFiguresFit(page);
});

test('zero-fsdp and batch-size-noise-scale list it as related both ways and point here, and it is the first page of the module', async ({ page }) => {
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['zero-fsdp', 'batch-size-noise-scale']);
  const CASES = [
    ['distributed/zero-fsdp/', '#interview', `ring、recursive doubling 和分层的 all-reduce 各在什么时候快，见${TITLE}。`],
    ['optimization/batch-size-noise-scale/', '#interview', `多卡上累积时每个 optimizer step 只同步一次梯度，DDP 怎样分桶、和反向重叠，见${TITLE}。`],
  ] as const;
  for (const [p, where, text] of CASES) {
    await page.goto(p);
    await expect(page.locator('#related a[href$="distributed/collectives-ddp/"]'), p).toHaveCount(1);
    await expect(page.locator(where).filter({ hasText: text }), p).toHaveCount(1);
  }
  await page.goto('distributed/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 2)).toEqual(['collectives-ddp', 'zero-fsdp']);
  await expect(page.locator('article[data-topic="collectives-ddp"]')).toContainText('6 道面试题 · 含手撕');
});
```

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/collectives-ddp.spec.ts`
Expected：`137 page(s) built`；`12 failed`（页面还不存在）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/distributed/collectives-ddp.mdx`（`updated` 换成实施当天）：

````markdown
---
title: 集合通信与数据并行：通信原语、all-reduce 的算法与 DDP 的分桶
module: distributed
order: 1
summary: 数据并行（DP）每一步要把各卡的梯度加起来再平均，这是一次 all-reduce。按 α-β 模型，一条消息的时间是延迟加上字节数乘上每字节的时间：ring 每张卡只发 2(N−1)/N 个缓冲区，是点对点算法的下限，但要走 2(N−1) 步，卡多、消息小时延迟占上风；recursive doubling 只走 log₂N 步，每步却发整个缓冲区；分层的做法先在节点内 reduce-scatter，跨节点只传 1/g，再在节点内 all-gather。DDP 按反向里梯度就绪的顺序把梯度装进桶，一个桶装满就 all-reduce，和后面的反向重叠；梯度累积时只在最后一个 micro-batch 同步。
keyPoints:
  - '原语：broadcast、reduce、all-reduce、reduce-scatter、all-gather、all-to-all。all-reduce 等于 reduce-scatter 加 all-gather。nccl-tests 按每张卡要发的数据把测到的带宽换算成链路上的「总线带宽」，系数是 all-reduce $2(n-1)/n$，reduce-scatter、all-gather 和 all-to-all $(n-1)/n$，broadcast、reduce 1；all-reduce 的系数只要是点对点的收发就和算法无关。'
  - 'α-β 模型（Thakur、Rabenseifner、Gropp 2005，doi `10.1177/1094342005051521`）：一条 $n$ 字节的消息要 $\alpha + n\beta$。ring all-reduce 是 $2(N-1)\alpha + 2\frac{N-1}{N}M\beta$，recursive doubling 是 $\log_2N\,(\alpha + M\beta)$；Patarasuk 和 Yuan（2009，doi `10.1016/j.jpdc.2008.09.002`）证明不压缩时总有一张卡要发不少于约 $2\frac{N-1}{N}$ 个缓冲区，ring 在元素数能被 $N$ 整除时正好达到。'
  - '分层的 all-reduce：节点内 reduce-scatter、跨节点 all-reduce 自己那 $1/g$、节点内 all-gather，就是 1811.05233 v2 §2.2 的 2D-Torus all-reduce；1807.11205 的分层做法是组内 reduce 到主卡、主卡之间 all-reduce、再 broadcast，跨组的是整个缓冲区。英伟达的集合通信库（NCCL）2.32.3 的文档说 `NCCL_ALGO` 不设时按节点的拓扑和架构自动选算法。'
  - 'DDP（2006.15704 v1，PyTorch v1.5.0）：梯度按 `model.parameters()` 的反序装桶，一个桶的梯度都就绪就异步 all-reduce，和反向重叠，默认每个桶 25MB；`no_sync` 让梯度在本地累积、退出以后第一次反向一起同步。`torch` 2.12.0 和 2.15.0 第一轮反向以后按梯度实际就绪的顺序重新装桶，第一个桶的上限 1 MiB、其余 25 MiB，装的是整个张量，桶不小于上限就关上。'
  - '带宽低时：梯度累积减少同步次数，1-bit Adam（2102.02888 v2）和 PowerSGD（1905.13727 v3）压缩梯度，DiLoCo（2311.08105 v3）每 500 步内层优化才同步一次，`C4` 上 8 个工作节点的困惑度和通信 8 倍的同步数据并行相当，通信只有它的 1/500。'
stats:
  - { value: "2(N−1)/N", label: "ring all-reduce 每张卡要发的缓冲区个数，点对点算法的下限（Patarasuk 和 Yuan 2009 引理 4）" }
  - { value: "25MB", label: "DDP 默认的桶大小（2006.15704 §4.2）" }
  - { value: "38.0%", label: "32 张卡上让通信和反向重叠，两个模型用 NCCL 时各快 38.0% 和 35.2%（2006.15704 §5.1）" }
questions:
  - id: coll-primitives
    type: 概念
    q: 集合通信有哪些原语？每种原语结束时每张卡上有什么、每张卡要发多少数据？为什么 all-reduce 可以拆成 reduce-scatter 加 all-gather，数据并行和 ZeRO 各用哪几种？
    a: |
      - **六种原语。** $N$ 张卡各有一个缓冲区。broadcast 把一张卡的缓冲区发给所有卡；reduce 把所有卡的缓冲区逐元素加起来（或取最大值等），结果放在一张卡上；all-reduce 把结果放在每张卡上；reduce-scatter 把结果切成 $N$ 片，第 $r$ 张卡只拿第 $r$ 片；all-gather 让每张卡拿到各卡那一片拼起来的整体；all-to-all 让第 $r$ 张卡把自己的第 $j$ 片发给第 $j$ 张卡，像一次转置。
      - **每张卡发多少。** nccl-tests 的 `doc/PERFORMANCE.md` 把测到的算法带宽 $S/t$ 乘上一个系数换算成「总线带宽」，好和硬件链路的峰值比：all-reduce 是 $2(n-1)/n$，reduce-scatter、all-gather 是 $(n-1)/n$（$S$ 是所有卡拼起来的大小），broadcast、reduce 是 1，all-to-all 是 $(n-1)/n$。它说 all-reduce 的系数和用 ring、树还是别的算法无关，只要用的是点对点的收发。
      - **拆开。** reduce-scatter 让每张卡算完自己那一片的和，all-gather 再把各片拼起来，两步各发 $\frac{N-1}{N}M$，合起来是 $2\frac{N-1}{N}M$，正是 ring 达到的下限（见本页「面试追问」一节里讲三种 all-reduce 的算法的那道题）。Thakur 等（2005）把先 reduce-scatter、再 all-gather 的 all-reduce 记在 Rabenseifner 名下，`MPICH` 用它做长消息。
      - **谁用哪种。** 数据并行（DP）每一步反向以后 all-reduce 梯度、再除以 $N$。ZeRO-3 和 FSDP 在每层用之前 all-gather 参数，反向以后 reduce-scatter 梯度，每张卡只更新自己那一片，见「ZeRO-1/2/3 与 FSDP」那一页。张量并行在层内 all-reduce 激活；混合专家模型把 token 分给不同卡上的专家时用 all-to-all。
  - id: coll-algorithms
    type: 概念
    q: ring、recursive doubling 和分层（两级）的 all-reduce 各怎样走？按 α-β 模型各要多少时间，消息大小和卡数变时谁快？NCCL 怎样选？
    a: |
      - **α-β 模型。** Thakur、Rabenseifner、Gropp（2005）：两张卡之间发一条 $n$ 字节的消息要 $\alpha + n\beta$，$\alpha$ 是每条消息的延迟（启动时间），$\beta$ 是每字节的传输时间。他们假设时间和同时通信的有几对、隔得多远无关，链路是双向的，每张卡同一时刻最多发一条、收一条，归约每字节另要 $\gamma$。下面的式子不计 $\gamma$，$M$ 是每张卡的缓冲区字节数。
      - **ring。** 卡排成一个环，缓冲区切成 $N$ 片。reduce-scatter 走 $N-1$ 步，第 $s$ 步第 $r$ 张卡把第 $(r-s)\bmod N$ 片发给右边，右边加到自己那一片上；这时第 $r$ 张卡的第 $(r+1)\bmod N$ 片已经加全，all-gather 再走 $N-1$ 步，收到的片直接覆盖。时间是 $2(N-1)\alpha + 2\frac{N-1}{N}M\beta$（Thakur 等 §5.3 的式子去掉 $\gamma$）。Patarasuk 和 Yuan（2009）的引理 4 证明，数据不压缩、各元素彼此无关时，总有一张卡要发不少于 $\lceil 2(N-1)X/N\rceil$ 个元素（$X$ 是元素数），定理 1 说 $X$ 能被 $N$ 整除时 ring 正好达到。带宽项最优，延迟项却随 $N$ 线性涨。
      - **recursive doubling。** 第 $k$ 步（$k = 0, 1, \dots$）第 $r$ 张卡和第 $r\oplus2^k$ 张交换整个缓冲区、相加，$\log_2N$ 步以后每张卡都有和。时间是 $\log_2N\,(\alpha + M\beta)$（Thakur 等 §4.5，`MPICH` 用它做短消息）：延迟只有 $\log_2N$ 次，带宽项却约是 ring 的 $\log_2N/2$ 倍（本页算的）。$N$ 不是 2 的幂时，本页的代码借 Thakur 等在 recursive halving 里的做法（§4.4、§5.1），先让多出来的卡把数据交给右边的邻居，最后再发回去；他们的 §4.5 没有写 all-reduce 的这种情形。
      - **分层。** 每个节点 $g$ 张卡，节点内带宽高、节点之间低。先在节点内 ring reduce-scatter，每张卡拿到自己那 $1/g$ 片在节点内的和；再让各节点本地序号相同的卡组成 $g$ 个跨节点的环，各自 all-reduce 那 $1/g$；最后在节点内 all-gather。按两级的 α-β 模型，时间是 $2(g-1)(\alpha_{\text{in}} + M\beta_{\text{in}}/g) + 2(N/g-1)(\alpha_{\text{out}} + M\beta_{\text{out}}/N)$（本页推的）。1811.05233 v2 §2.2 的 2D-Torus all-reduce 就是这三步（横向 reduce-scatter、纵向 all-reduce、横向 all-gather），它说纵向那一步的数据比 1807.11205 的分层 all-reduce 小 $X$ 倍（$X$ 是横向的卡数）；后者在组内 reduce 到一张主卡、主卡之间 ring all-reduce、再组内 broadcast，跨组的是整个缓冲区。Horovod 的 `NCCLHierarchicalAllreduce` 也是 reduce-scatter 的写法。
      - **谁快。** 消息小时延迟项为主，recursive doubling 的 $\log_2N$ 次最少；消息大时带宽项为主，ring 和分层的系数接近 2，分层跨节点只传 $1/g$。本页「图示」一节在 64 张卡上，1 KiB 时 recursive doubling 最快，1 GiB 时分层最快（示意的常数）。
      - **NCCL 怎样选。** NCCL 2.32.3 的文档说 `NCCL_ALGO` 默认不设，这时 NCCL 按节点的拓扑和架构自动选能用的算法，可选的有 `Ring`、`Tree`、`CollnetChain`、`CollnetDirect`、`NVLS`、`NVLSTree`、`PAT`，文档不鼓励在生产里设这些变量。它的调优插件的说明里，每次集合通信按字节数 `nBytes` 查一张代价表，代价低的算法和协议优先，所以选择也随消息大小变。英伟达 2019 年介绍 NCCL 2.4 的博客说，新加的双二叉树延迟是对数的，ring 的带宽更高时 NCCL 自动换回 ring。
  - id: coll-calc
    type: 计算
    q: 7B 参数的模型用 BF16 存梯度，8 张卡做数据并行，每步 ring all-reduce 一次。每张卡要发多少字节？取 $\alpha = 10$ µs、带宽 100 GB/s（$\beta = 10^{-11}$ 秒每字节），带宽项和延迟项各是多少？消息只有 1 KiB 时呢，换成 recursive doubling 呢？
    a: |
      - **字节数。** 梯度是 $7\times10^9\times2 = 1.4\times10^{10}$ 字节（14 GB）。ring 每张卡发 $2\times\frac78\times14 = 24.5$ GB，也收 24.5 GB；卡再多也不超过 $2M = 28$ GB。
      - **时间。** 带宽项 $24.5\times10^9\times10^{-11} = 0.245$ 秒，延迟项 $2\times7\times10$ µs $= 140$ µs，合计约 0.245 秒，延迟可以忽略。$\alpha$、带宽都是题目给的数。
      - **1 KiB。** 带宽项只有 $2\times\frac78\times1024\times10^{-11}$ 秒 $= 17.92$ ns，延迟项还是 140 µs，几乎全是延迟。recursive doubling 走 $\log_28 = 3$ 步，每步发整个 1 KiB，共 $3\times(10\text{ µs} + 10.24\text{ ns})\approx30.03$ µs，约是 ring 的 21%（本页算的）。
      - **怎样读。** 大消息看带宽，用 ring 或分层；小消息看延迟，用步数少的算法。DDP 把小梯度装进桶，就是为了不让每个小张量都付一次延迟（见本页「面试追问」一节里讲图里的桶的那道题）。Horovod（1802.05799 v3 §7）的 Tensor Fusion 也是这个用意，把就绪的小张量拷进一个缓冲区（默认 64 MB）再做 ring all-reduce。
      - **追问：十万张卡时通信栈难在哪？** 2026 年 `SIGCOMM` 的一篇（doi `10.1145/3789240.3829152`，41 位作者，只看了摘要）：摘要说，Meta 的 RoCE 网络连着十万多张卡、跨多栋数据中心楼，跨楼链路的延迟最多是机架内的 30 倍，混合专家模型突发的 all-to-all 会造成临时的拥塞。摘要说，它提前建好进程组、用 $O(N)$ 的拓扑发现把启动时间缩短到 1/11，用按需分配把显存的占用减半，还用自定义的传输层把链路跑满。
  - id: coll-compare
    type: 对比
    q: 对照本页「图示」一节，64 张卡时三种 all-reduce 在 1 KiB 和 1 GiB 各要多久、在哪里交叉？把卡数从 16 拖到 1024、把桶的上限从 4 MiB 拖到 256 MiB，读数怎样变，为什么桶太小、太大都不好？
    a: |
      - **在图上看。** 默认 64 张卡、桶的上限 25 MiB。1 KiB 时 recursive doubling 66.1 µs、分层 308 µs、ring 2.52 ms；1 GiB 时分层 16.0 ms、ring 63.0 ms、recursive doubling 108 ms；消息小于 2.70 MiB 时 recursive doubling 最快，再大分层最快，ring 在图里从来不是最快的。右边反向 4.32 ms，梯度装进 4 个桶（40、32、40、32 MiB），通信合计 3.44 ms，反向结束以后还要等 798 µs。
      - **拖动卡数。** 从 16 张到 1024 张，ring 在 1 KiB 时从 600 µs 涨到 40.9 ms，约和 $N-1$ 成正比；1 GiB 时从 58.2 ms 涨到 102 ms，带宽项接近 $2M\beta_{\text{out}}$ 就不再涨，涨的主要是延迟。recursive doubling 在 1 KiB 时从 26.0 µs 到 146 µs，卡数每翻一倍多一步、多约 20 µs；1 GiB 时从 46.1 ms 到 231 ms，每多一步多发一整条消息。分层在 1 GiB 时只从 12.9 ms 到 21.7 ms。交点从 1.29 MiB 移到 23.8 MiB，卡越多，延迟占的比重越大，recursive doubling 赢的消息也越大。
      - **拖动桶的上限。** 4 MiB 时每个张量自成一桶，12 个桶的通信合计 5.90 ms，比 4.32 ms 的反向还长，桶要排队，反向结束以后多等 2.06 ms；16 MiB 时 7 个桶，多等 866 µs；25 MiB 时最少，798 µs；64 MiB 时 3 个桶（64、72、8 MiB），通信合计 3.13 ms，但第一个桶要等 64 MiB 的梯度算完才开始，多等 1.60 ms；256 MiB 时 144 MiB 的梯度全在一个桶里，反向结束才开始通信，2.51 ms 全露在外面。
      - **读法。** 桶小，每个桶都付一次延迟：64 张卡上分层的延迟是 $14\alpha_{\text{in}} + 14\alpha_{\text{out}} = 308$ µs，12 个桶就是 3.70 ms（本页算的）。桶大，第一个桶开始得晚，和反向重叠的部分少。2006.15704 v1 §4.2 说的就是这个权衡，默认 25MB；§5.2 在 16 和 32 张 V100 上测到 `ResNet-50` 用 NCCL 时 10MB 到 25MB 最快，`BERT` 是 50MB，§6.1 说最优的桶大小可能随模型变大、但比线性慢。图里 ring 从来不是最快的，是因为模型里的 ring 只有一个环，每个节点 8 条跨节点链路只用上 1 条，分层让 8 条一起用，这是示意模型的取法。
      - **追问：交换机能帮着做归约吗？** 2026 年 `HPEC` 的一篇（doi `10.1109/HPEC72120.2026.11802082`，3 位作者，只看了摘要）：摘要说，在一个新的 B200 集群上，计算、节点内通信和跨节点的集合通信都接近硬件的上限。摘要说，还能挣回来的在算法上，ring all-reduce 要走两遍，在网络里做归约的 `SHARP` 省掉了这一遍，实测快 2.2 倍，all-to-all 仍受算法限制。摘要说，多节点的 `Megatron-LM` 数据并行训练里，节点间梯度同步的开销大约和每个节点的卡数成反比，所以每个节点插满卡能减少通信。上面的下限只对点对点的收发成立，交换机里做归约不在它的假设里（本页的读法，nccl-tests 的文档也这样限定）。
  - id: coll-low-bandwidth
    type: 开放
    q: 卡之间的带宽很低时（比如跨数据中心、跨洲），数据并行还能怎样省通信？梯度累积、压缩梯度和少同步各有什么代价？
    a: |
      - **先算清楚。** 每一步 all-reduce 发 $2\frac{N-1}{N}M$，带宽项和卡数几乎无关，只能减小 $M$ 或减少同步的次数。梯度累积 $A$ 个 micro-batch 才同步一次，通信降到 $1/A$，全局 batch 却变成 $A$ 倍，见「Batch 大小与梯度噪声尺度：临界 batch 与换 batch 的规则」那一页。2006.15704 v1 §5.3 说，256 张卡上每 8 次迭代同步一次时，`ResNet-50` 用 NCCL 和 `Gloo` 分别快 38% 和 57%；它的图 11(b) 里 batch 256 时这样做让最后的训练 loss 变差。
      - **压缩梯度。** 1-bit Adam（2102.02888 v2）说，Adam 的二阶矩在预热以后变得稳定，可以固定下来当预条件，之后的压缩阶段通信量最多降到 1/5，256 张卡上 `BERT-Large` 预训练的吞吐量最多高 3.3 倍（含全精度的预热阶段），带宽有限的普通集群上尤其有用。PowerSGD（1905.13727 v3）用幂迭代做低秩压缩，压缩以后仍能 all-reduce；16 张卡上 `CIFAR10` 的 `ResNet18`，秩 2 时每个 epoch 发 8 MB、SGD 发 1023 MB（136 倍），每个 batch 的时间少 23%，测试精度 94.4% 对 94.3%。
      - **少同步。** DiLoCo（2311.08105 v3）是联邦平均的变体，每个工作节点用 AdamW 走 $H = 500$ 步内层优化，再用 Nesterov 动量做外层更新。`C4` 上 8 个工作节点（150M 的模型，从一个预训练了 24000 步的检查点开始，数据按非独立同分布切开）的困惑度是 15.02，和通信 8 倍的同步数据并行（batch 是 8 倍，15.30）相当，通信只有它的 1/500；多走 8 倍的步数顺序训是 14.72，更低。
      - **把模型切开。** 也可以不复制整个模型，每个参与者只存一段，传的是段之间的激活（流水线并行，本页不讲）。
      - **代价。** 压缩有误差，要误差补偿或全精度的预热；少同步让各卡的参数在两次同步之间分开，相当于更大的有效 batch 或更陈旧的梯度；这几种都要重新调超参（本页的读法）。
      - **追问：几个隔得很远的数据中心能一起训一个模型吗？** 2026 年的 2606.22768（10 位作者，只看了摘要）：摘要说，DiLoCo 同步得不频繁，但外层同步仍然占带宽，还怕掉队的节点和临时的故障；它把精确的同步放宽成基于混合（gossip）的近似同步，把 DiLoCo 的同步拆成一个和计算重叠、没有陈旧的非阻塞混合步，加上一个让各节点更一致的阻塞混合步。摘要说，在低带宽设置下最大到十亿参数的语言模型上，它的计算利用率比 DiLoCo 高得多，训练进度从相当到很接近，出故障时更稳。同年的 2610.03457（5 位作者，只看了摘要）：v2 的摘要说，它在三台各自排队调度、没有共享文件系统、分在两个大洲（最远约 7400 km）的超算上训一个模型，在 DiLoCo 的基础上让快的站点做梯度累积，把每轮结束时的等待从 75% 降到 8%。v2 的摘要说，从零训 `Qwen3-0.6B` 两万步，三个站点的验证困惑度是 33.4，两个站点是 32.6，集中训练是 28.2。同年 `SIGCOMM` 的一篇（doi `10.1145/3789240.3828748`，30 位作者，只看了摘要）：摘要说，它的原型用云上的参数服务器连起三个异构的站点，INT8 量化加 Huffman 编码把要传的数据最多压到 1/4，`GPT-2 Medium` 比测过的最好的基线早 15.2% 的墙钟时间到达目标 loss。同年的 2607.13332（12 位作者，只看了摘要）：摘要说，它不复制模型，而是在互联网上做流水线并行，每个参与者只有模型的一段，用多方参与、容错的集合通信连起来。摘要说，330 个以消费级显卡为主的节点用 40 天训了 8.6B 参数、5000 亿 token 的 `Pluralis-8B`，效率是集中的 H100 基线的 63%。
  - id: coll-handwrite
    type: 手撕
    q: 手撕：在 NumPy 里模拟 $N$ 张卡，写出 recursive doubling 和分层的 all-reduce，再按 DDP 的规则把梯度装桶。怎样验证结果对、通信量也对？
    a: |
      - **代码。**

        ```python
        import numpy as np

        def recursive_doubling_all_reduce(bufs):  # N 是 2 的幂
            cur, n, k = [b.copy() for b in bufs], len(bufs), 1
            while k < n:
                cur = [cur[r] + cur[r ^ k] for r in range(n)]
                k *= 2
            return cur

        def hierarchical_all_reduce(bufs, g):
            n = len(bufs)
            parts = [np.array_split(b, g) for b in bufs]
            nodes = [range(i, i + g) for i in range(0, n, g)]
            # 节点内 reduce-scatter：本地序号 j 的卡拿到第 j 片在节点内的和
            local = [[sum(parts[i][j] for i in ids) for j in range(g)] for ids in nodes]
            # 跨节点：第 j 片只在各节点的第 j 张卡之间 all-reduce
            full = [sum(part[j] for part in local) for j in range(g)]
            # 节点内 all-gather
            return [np.concatenate(full) for _ in range(n)]

        def ddp_buckets(sizes, caps):  # sizes 按反向里梯度就绪的顺序
            out, cur, total = [], [], 0
            for i, s in enumerate(sizes):
                cur.append(i)
                total += s
                if total >= caps[min(len(out), len(caps) - 1)]:
                    out.append(cur)
                    cur, total = [], 0
            return out + [cur] if cur else out
        ```

      - **要点。** recursive doubling 的伙伴是 $r\oplus2^k$，对方第 $k$ 步配到的也正是自己，两两交换。分层的三步里只有中间一步跨节点，每张卡跨节点只传 $2\frac{N/g-1}{N}M$。上面的分层把每一步的求和直接写出来，本页「手撕」一节的代码逐步模拟每一次发送。DDP 装的是整个张量，桶不小于上限就关上，所以桶可以超过上限，一个比上限还大的张量也会和桶里已有的放在一起。`torch` 2.12.0 和 2.15.0 的 DDP 在第一轮（`find_unused_parameters=False` 时）把所有梯度放在一个桶里，之后按第一轮里梯度实际就绪的顺序重新装桶，第一个桶的上限是 1 MiB（`dist._DEFAULT_FIRST_BUCKET_BYTES`），其余是 25 MiB；显式给 `bucket_cap_mb` 时第一个桶也用它。
      - **易错。** $N$ 不是 2 的幂时 $r\oplus2^k$ 会配到不存在的卡，要先把多出来的卡折进去。分层的中间一步要是让每张卡都传整个缓冲区，跨节点就多传 $g$ 倍，结果照样对，只有数每张卡发了什么才查得出来。装桶时在超过上限之前就关桶、或者按正向的参数顺序装，都不是 DDP 的规则，前者桶更小、更多，后者第一个桶要等反向快结束才就绪。
      - **怎样验证。** 本页的测试用固定种子的整数值浮点数，加法都精确，和 `np.sum` 比相等，每张卡的结果一样；再逐次核对发送，ring 只发给右边、每张卡 $2(N-1)$ 条，recursive doubling 的伙伴是 $r\oplus2^k$，分层只有本地序号相同的卡之间跨节点。把 α-β 式子里的 $\alpha$、$\beta$ 取 0 或 1，系数正好是数出来的消息数和元素数。装桶在 300 组固定种子的随机例子上和 `torch` 2.12.0、2.15.0 自己的 `dist._compute_bucket_assignment_by_size` 一样（不建进程组）。
papers:
  - { title: "Optimization of Collective Communication Operations in MPICH", url: "https://doi.org/10.1177/1094342005051521", year: 2005 }
  - { title: "Bandwidth optimal all-reduce algorithms for clusters of workstations", url: "https://doi.org/10.1016/j.jpdc.2008.09.002", year: 2009 }
  - { title: "Horovod: fast and easy distributed deep learning in TensorFlow", arxiv: "1802.05799", year: 2018 }
  - { title: "Highly Scalable Deep Learning Training System with Mixed-Precision: Training ImageNet in Four Minutes", arxiv: "1807.11205", year: 2018 }
  - { title: "Massively Distributed SGD: ImageNet/ResNet-50 Training in a Flash", arxiv: "1811.05233", year: 2018 }
  - { title: "PowerSGD: Practical Low-Rank Gradient Compression for Distributed Optimization", arxiv: "1905.13727", year: 2019 }
  - { title: "PyTorch Distributed: Experiences on Accelerating Data Parallel Training", arxiv: "2006.15704", year: 2020 }
  - { title: "1-bit Adam: Communication Efficient Large-Scale Training with Adam's Convergence Speed", arxiv: "2102.02888", year: 2021 }
  - { title: "DiLoCo: Distributed Low-Communication Training of Language Models", arxiv: "2311.08105", year: 2023 }
  - { title: "Factored Gossip DiLoCo: Reducing Blocking Communication in DiLoCo", arxiv: "2606.22768", year: 2026 }
  - { title: "Agora: Collective and Permissionless Internet-Scale Pretraining of Large Language Models", arxiv: "2607.13332", year: 2026 }
  - { title: "Cross-Facility LLM Pre-training on HPC: Elastic Aggregation, Lease-Based Data Allocation, and Queue-Aware Placement", arxiv: "2610.03457", year: 2026 }
  - { title: "Connecting 100K+ GPUs: Building the Communication Stack for Large-Scale LLM Training", url: "https://doi.org/10.1145/3789240.3829152", year: 2026 }
  - { title: "Toward WAN-Aware LLM Training Across Heterogeneous, Geo-Distributed Sites", url: "https://doi.org/10.1145/3789240.3828748", year: 2026 }
  - { title: "Full-Stack Benchmarks of a Blackwell-Generation AI Cluster: Compute, Interconnect, and End-To-End Training", url: "https://doi.org/10.1109/HPEC72120.2026.11802082", year: 2026 }
related: [zero-fsdp, batch-size-noise-scale]
reviewed: false
updated: 2026-12-22
---

import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import CollectivesExplorer from '@/components/viz/CollectivesExplorer';

## 直觉

数据并行（DP）里每张卡有一份完整的模型、各算一部分数据，反向以后要把各卡的梯度加起来再除以卡数，这是一次 all-reduce。<mark>all-reduce 的时间分两部分，每条消息的延迟和按字节数算的传输时间。ring 把每张卡要发的数据压到 $2(N-1)/N$ 个缓冲区，这是点对点算法的下限，但它要走 $2(N-1)$ 步，卡多、消息小时延迟占上风。</mark>

所以通信库按消息大小和拓扑选算法。小消息用步数少的，比如 recursive doubling 只走 $\log_2N$ 步、每步交换整个缓冲区；大消息用带宽省的 ring。一个节点内带宽高、节点之间低时，分层的做法先在节点内 reduce-scatter，跨节点只传 $1/g$，再在节点内 all-gather。英伟达的集合通信库（NCCL）按拓扑和消息大小自动在几种算法之间选。

DDP 不等反向结束才通信。梯度按反向里就绪的顺序装进桶，一个桶的梯度都算完就开始 all-reduce，和后面的反向重叠。桶太小，每个桶都付一次延迟；桶太大，第一个桶开始得晚，重叠得少。梯度累积时前几个 micro-batch 只在本地累加，最后一个才同步。ZeRO 和 FSDP 怎样把 all-reduce 拆成 reduce-scatter 和 all-gather、拿通信换显存，见「ZeRO-1/2/3 与 FSDP」那一页。累积多个 micro-batch 等于换了更大的 batch，学习率等超参怎样跟着换，见「Batch 大小与梯度噪声尺度：临界 batch 与换 batch 的规则」那一页。

## 图示

<CollectivesExplorer client:visible />

左边是 $N$ 张卡上一次 all-reduce 的时间随消息大小怎样变，两个轴都是对数轴，圈是 recursive doubling 和分层一样快的交点；右边固定 64 张卡，上一行是反向，每一段是一个梯度张量，下一行是各个桶的 all-reduce，最下面一小段是反向结束以后还要等的通信。默认 64 张卡、桶的上限 25 MiB：1 KiB 时 recursive doubling 66.1 µs 最快，1 GiB 时分层 16.0 ms 最快，交点在 2.70 MiB；梯度装进 4 个桶，通信合计 3.44 ms，比 4.32 ms 的反向短，反向结束以后还要等 798 µs。把卡数拖到 1024，ring 在 1 KiB 时要 40.9 ms，交点移到 23.8 MiB。把桶的上限拖到 4 MiB，12 个桶的通信合计 5.90 ms，比反向还长，要等 2.06 ms；拖到 256 MiB，所有梯度在一个桶里，2.51 ms 的通信全在反向之后。

<Callout type="warn">

图是示意：两级的 α-β 模型，常数是随手取的，不是哪一种硬件的实测；读数按这个模型精确算出，取三位有效数字。模型里的 ring 只有一个环，每一步都要等跨节点的那一跳，每个节点 8 条跨节点链路只用上 1 条，所以它在图里从来不是最快的。右边的桶都用同一个上限，像显式给了 `bucket_cap_mb`；`torch` 2.12.0 和 2.15.0 默认的第一个桶是 1 MiB，图里没有画。每个桶只用 64 卡上最快的那种算法，通信排成一队，没有算归约的时间和计算、通信抢资源的影响。

</Callout>

## 推导

**记号。** $N$ 是卡数，$g$ 是每个节点的卡数（图里是 8），$N/g$ 是节点数；$r$ 是卡的序号（rank），从 0 起，$\oplus$ 是按位异或。$M$ 是一次 all-reduce 里每张卡的缓冲区的字节数，DDP 里也就是一个桶的大小，$M_i$ 是第 $i$ 个桶的大小。$\alpha$ 是一条消息的延迟（秒），$\beta$ 是每字节的传输时间（带宽的倒数）；图里节点内是 $\alpha_{\text{in}}$、$\beta_{\text{in}}$，跨节点是 $\alpha_{\text{out}}$、$\beta_{\text{out}}$。$\gamma$ 是 Thakur 等的每字节归约时间，本页的式子不计。$T$ 是一次 all-reduce 的时间，$M^*$ 是两种算法一样快的消息大小，$\Delta_\alpha$、$\Delta_\beta$ 是它们延迟项和带宽项的系数之差。$X$ 是 Patarasuk 和 Yuan 的元素数。$\Psi$ 是参数量，$A$ 是一个 optimizer step 里累积的 micro-batch 数，$\ell_{r,a}$ 是第 $r$ 张卡第 $a$ 个 micro-batch 的平均 loss，$t_{\text{bwd}}$ 是反向每字节梯度的时间，$R_i$、$S_i$、$E_i$ 是第 $i$ 个桶就绪、开始和结束通信的时刻。Thakur 等把卡数记作 $p$、字节数记作 $n$，nccl-tests 把卡数记作 $n$。「ZeRO-1/2/3 与 FSDP」那一页的 $\beta$ 是每个元素的时间（它的消息按元素数 $\Psi$ 计），本页的 $\beta$ 按字节。「SGD、动量与 Adam：偏差修正、ε 与 β₂」那一页的 $\beta_1$、$\beta_2$ 是 Adam 两个矩的衰减率。「参数量与 FLOPs（6ND）」那一页的 $N$ 是参数量、$T$ 是上下文长度。「Batch 大小与梯度噪声尺度：临界 batch 与换 batch 的规则」那一页的 $D$ 是 token 数，本页不用 $D$。

**三种算法的时间。** ring 走 $2(N-1)$ 步，每步每张卡发 $M/N$；recursive doubling 走 $\log_2N$ 步，每步发 $M$；分层在节点内走 $2(g-1)$ 步、每步 $M/g$，跨节点走 $2(N/g-1)$ 步、每步 $M/N$。按两级的模型（ring 每一步都要等跨节点的那一跳，recursive doubling 的前 $\log_2g$ 步在节点内）：

$$
\begin{aligned}
T_{\text{ring}} &= 2(N-1)\big(\alpha_{\text{out}} + M\beta_{\text{out}}/N\big)\\
T_{\text{rd}} &= \log_2g\,(\alpha_{\text{in}} + M\beta_{\text{in}})\\
&\quad + \log_2\tfrac{N}{g}\,(\alpha_{\text{out}} + M\beta_{\text{out}})\\
T_{\text{hier}} &= 2(g-1)\big(\alpha_{\text{in}} + M\beta_{\text{in}}/g\big)\\
&\quad + 2\big(\tfrac{N}{g}-1\big)\big(\alpha_{\text{out}} + M\beta_{\text{out}}/N\big)
\end{aligned}
$$

只有一级（$\alpha_{\text{in}} = \alpha_{\text{out}}$、$\beta_{\text{in}} = \beta_{\text{out}}$）时，前两个就是 Thakur 等的 $2(p-1)\alpha + 2\frac{p-1}{p}n\beta$ 和 $\log_2p\,(\alpha + n\beta)$。

**下限。** Patarasuk 和 Yuan 的引理 3：$N$ 张卡上一个元素的 all-reduce 要传的部分结果不少于 $2(N-1)$ 个（直观地说，$N-1$ 次把各卡的值汇到一起，$N-1$ 次把结果发到其余的卡，本页的说法）。$X$ 个元素彼此无关、不压缩时共要传 $2(N-1)X$ 个，分到 $N$ 张卡上，总有一张卡要发不少于 $\lceil2(N-1)X/N\rceil$ 个（引理 4）。ring 每张卡正好发 $2(N-1)\cdot X/N$ 个，$X$ 能被 $N$ 整除时达到（定理 1）。在交换机里做归约时归约不在 $N$ 张卡上，不受这个下限管（本页的读法）。

**交点。** 令 $T_{\text{rd}} = T_{\text{hier}}$，把两边按 $\alpha$、$\beta$ 的系数整理：

$$
\begin{aligned}
\Delta_\alpha &= (2g-2-\log_2g)\,\alpha_{\text{in}}\\
&\quad + \big(\tfrac{2N}{g}-2-\log_2\tfrac{N}{g}\big)\,\alpha_{\text{out}}\\
\Delta_\beta &= \big(\log_2g-\tfrac{2(g-1)}{g}\big)\,\beta_{\text{in}}\\
&\quad + \big(\log_2\tfrac{N}{g}-\tfrac{2(N/g-1)}{N}\big)\,\beta_{\text{out}}
\end{aligned}
$$

$M^* = \Delta_\alpha/\Delta_\beta$，消息比它小时 recursive doubling 快，比它大时分层快。图里 64 张卡时 $\Delta_\alpha = 11\times2 + 11\times20 = 242$ µs，$\Delta_\beta = 1.25\times5 + 2.78125\times30 = 89.6875$ µs 每 MiB，$M^*\approx2.70$ MiB。卡数翻倍时 $\Delta_\alpha$ 约翻倍、$\Delta_\beta$ 只多 $\beta_{\text{out}}$，交点跟着右移。

**桶和反向的重叠。** 第 $i$ 个桶的梯度在反向算到它的最后一个张量时就绪，$R_i = t_{\text{bwd}}(M_1 + \dots + M_i)$。通信排成一队：

$$
S_i = \max(R_i, E_{i-1}),\quad E_i = S_i + T(M_i)
$$

反向结束以后还要等 $E_{\text{last}} - t_{\text{bwd}}\sum_iM_i$。桶小，$\sum_iT(M_i)$ 里的延迟项多，后面的桶排队；桶大，最后一个桶就绪得晚、$T$ 又大，露在反向之后的多。图里默认的 4 个桶：$R = 1.2$、2.16、3.36、4.32 ms，每个桶都在就绪时开始，最后一个在 5.118 ms 结束，比反向多 798 µs。

**梯度累积只同步一次。** 每张卡在本地把 $A$ 个 micro-batch 的梯度各除以 $A$ 累加，最后 all-reduce 一次再除以 $N$：

$$
\frac1N\sum_{r=1}^{N}\frac1A\sum_{a=1}^{A}\nabla\ell_{r,a} = \frac{1}{NA}\sum_{r,a}\nabla\ell_{r,a}
$$

每个 micro-batch 一样大时，这就是整个 batch 的平均 loss 的梯度，和每个 micro-batch 都同步一次的结果一样，通信只有它的 $1/A$。2006.15704 v1 §3.2.4 说 `no_sync` 里 DDP 的钩子都不触发，退出以后第一次反向把累积的梯度一起同步。

## 手撕

NumPy，本页的手撕题。`ring_all_reduce` 先 reduce-scatter 再 all-gather，`recursive_doubling_all_reduce` 两两交换整个缓冲区（$N$ 不是 2 的幂时先把多出来的卡折进去），`hierarchical_all_reduce` 是节点内 reduce-scatter、跨节点 ring all-reduce 自己那一片、节点内 all-gather，三个都返回每张卡的结果和每一次发送（发送方、接收方、元素数）；`ddp_buckets` 按给的顺序装整个张量，桶不小于当前的上限就关上、换下一个上限。守卫用到文件开头的 `_check_bufs`（每张卡一个一维、一样长、不是空的浮点数组，只收有限数）、`_check_nodes`（卡数是 $g$ 的整数倍，每张卡的元素数不少于 $g$）、`_check_sizes`（梯度大小和桶的上限都是正的有限数，列表不是空的）、`_int` 和 `_js`（判断整数、照 TypeScript 的写法打印数），`_check_sizes` 里用到 `_num`。文件后面还有 `allreduce_time`（上面三个式子）、`comm_timeline`（桶的通信排队）、`DDP_FIRST_BUCKET_BYTES`、`DDP_BUCKET_BYTES` 和 `ddp_default_buckets`（`torch` 2.12.0 和 2.15.0 默认的 1 MiB、25 MiB）、`grad_ready_order`（给每个参数挂钩子、记下反向里梯度就绪的顺序）、`accumulate_and_sync`（梯度累积，只在最后一个 micro-batch 同步）和图的孪生；只用 `numpy`、`math` 和标准库的 `numbers`、`decimal`，后两个函数用 `torch`（只用 autograd 和 `nn`，不建进程组）。

<AnnotatedCode src="distributed/collectives.py" region="main" />

测试（`solutions/distributed/test_collectives.py`）核对：三种 all-reduce 在固定种子的整数值浮点数上对 1 到 17 张卡、各种长度（含比卡数短的）都和 `np.sum` 正好相等，每张卡的结果一样，随机浮点数上各卡的结果逐位相同；ring 只发给右边、每张卡 $2(N-1)$ 条，长度能被 $N$ 整除时发 $2(N-1)/N$ 个缓冲区，不能整除时按每一片的大小对上；recursive doubling 的伙伴是 $r\oplus2^k$，5 张、6 张卡时折进去、发回去的每一次发送都对上；分层在节点内只发给同一节点里右边的卡，跨节点只在本地序号相同的卡之间，每张卡节点内 $2(g-1)$ 条、跨节点 $2(N/g-1)$ 条，跨节点只传 $2(N/g-1)/N$ 个缓冲区；$\alpha$、$\beta$ 取 0 或 1 时 `allreduce_time` 的系数就是数出来的消息数和元素数；计算题里的 24.5 GB、0.245 秒、140 µs、17.92 ns 和 30.03 µs；装桶等于上限就关、在 300 组随机例子上和 `torch` 2.12.0、2.15.0 的 `dist._compute_bucket_assignment_by_size` 一样，默认上限读 `torch` 的模块常数（`_DEFAULT_BUCKET_CAP_MB`、`_MB_TO_BYTES`、`dist._DEFAULT_FIRST_BUCKET_BYTES`）、`inspect.signature` 读到的 `bucket_cap_mb` 默认值 `None` 和 `_BucketCapacityConfig` 给的上限，它的 `compute_bucket_size_limits` 在 `find_unused_parameters=False` 时第一轮只有一个不限大小的桶、为真时第一轮就按 1 MiB、25 MiB 装；一个三层的 MLP 上梯度按反着的层序就绪，装进默认的桶和 `torch` 的一样；通信等桶就绪、也等前一个桶；梯度累积只同步一次，各卡的梯度一样，和整个 batch 一起算的差不到 $10^{-14}$；不改调用者的数组；守卫的两侧；图的孪生和 `src/lib/collectives.ts` 的读数逐个对上，守卫和错误信息一样，读数离进位的中点远。
````

图示一节的说明和警示框写明图是示意（两级的 α-β 模型、随手取的常数、不是哪一种硬件的实测，右边的桶上限对每个桶一样，像显式给了 `bucket_cap_mb`）。对比题「在图上看」引的每一个数（交点 1.29、2.70、23.8 MiB，64 张卡的三种时间，五档上限的桶数和反向结束以后还要等的时间）都是图在那一档的读数，Task 1 的单元测试和本任务的 pytest 各钉一遍、E2E 再从页面上钉一遍。2026 年 6 月以后的四篇只在开放题和两道题的「**追问**」里，写成「2026 年的 xxxx（N 位作者，只看了摘要）」，每一句都有「摘要说」。

- [ ] **Step 9: glossary、batch-size-noise-scale、zero-fsdp、它们的 spec、README**

先建页面再改 batch-size-noise-scale 和 zero-fsdp 的 `related`：`related` 要指向已有的页面，而且必须双向，构建才过；glossary 的 `topic` 也要指向已有的页面。

`src/data/glossary.ts`，DDP 一条的 topic 改成本页，前面加 DP 一条（新词条，详解在本页）：

原文：

```ts
    {
      term: 'DDP',
      full: 'Distributed Data Parallel',
      zh: '分布式数据并行',
      desc: '每张卡一份完整模型、各算一部分数据，反向时 all-reduce 梯度，让各卡的参数保持一致。',
      topic: 'zero-fsdp',
    },
```

改成：

```ts
    {
      term: 'DP',
      full: 'Data Parallelism',
      zh: '数据并行',
      desc: '每张卡一份完整的模型、各算一部分数据，每一步把各卡的梯度 all-reduce 再平均；DDP 是 PyTorch 的实现。',
      topic: 'collectives-ddp',
    },
    {
      term: 'DDP',
      full: 'Distributed Data Parallel',
      zh: '分布式数据并行',
      desc: '每张卡一份完整模型、各算一部分数据，反向时 all-reduce 梯度，让各卡的参数保持一致。',
      topic: 'collectives-ddp',
    },
```

`src/data/glossary.ts`，FSDP 一条的后面，登记 NCCL（新词条，详解在本页）：

原文：

```ts
      desc: 'PyTorch 对 ZeRO-3 思路的实现：参数、梯度、优化器状态都分片，每层用前 all-gather，反向后 reduce-scatter 梯度。',
      topic: 'zero-fsdp',
    },
```

改成：

```ts
      desc: 'PyTorch 对 ZeRO-3 思路的实现：参数、梯度、优化器状态都分片，每层用前 all-gather，反向后 reduce-scatter 梯度。',
      topic: 'zero-fsdp',
    },
    {
      term: 'NCCL',
      full: 'NVIDIA Collective Communications Library',
      zh: '英伟达集合通信库',
      desc: '英伟达的 GPU 集合通信库，按拓扑、架构和消息大小在 ring、树等几种算法之间自动选。',
      topic: 'collectives-ddp',
    },
```

`src/content/topics/optimization/batch-size-noise-scale.mdx`，frontmatter 的 related，末尾加上本页：

原文：

```yaml
related: [lr-schedules, adamw-weight-decay, hyperparameter-transfer]
```

改成：

```yaml
related: [lr-schedules, adamw-weight-decay, hyperparameter-transfer, collectives-ddp]
```

`src/content/topics/optimization/batch-size-noise-scale.mdx`，bsz-change 的「梯度累积」一条的最后一句，后面接一句指向本页：

原文：

```markdown
单卡上累积出来的大 batch 不比小 batch 快（本页的读法）。
```

改成：

```markdown
单卡上累积出来的大 batch 不比小 batch 快（本页的读法）。多卡上累积时每个 optimizer step 只同步一次梯度，DDP 怎样分桶、和反向重叠，见「集合通信与数据并行：通信原语、all-reduce 的算法与 DDP 的分桶」那一页。
```

`tests/e2e/batch-size-noise-scale.spec.ts`，related 的钉，末尾加上本页：

原文：

```ts
  expect(related).toEqual(['lr-schedules', 'adamw-weight-decay', 'hyperparameter-transfer']);
```

改成：

```ts
  expect(related).toEqual(['lr-schedules', 'adamw-weight-decay', 'hyperparameter-transfer', 'collectives-ddp']);
```

`src/content/topics/distributed/zero-fsdp.mdx`，frontmatter 的 related，末尾加上本页：

原文：

```yaml
related: [ppo-dpo-grpo, mlp-backprop, rl-frameworks, lora, optimizer-memory]
```

改成：

```yaml
related: [ppo-dpo-grpo, mlp-backprop, rl-frameworks, lora, optimizer-memory, collectives-ddp]
```

`src/content/topics/distributed/zero-fsdp.mdx`，zero-ring-reduce-scatter 的「代价是延迟」一段（答案的最后一段）的最后一句，后面接一句指向本页：

原文：

```markdown
树形或分层的算法更好，通信库会按消息大小和拓扑自动选。
```

改成：

```markdown
树形或分层的算法更好，通信库会按消息大小和拓扑自动选。ring、recursive doubling 和分层的 all-reduce 各在什么时候快，见「集合通信与数据并行：通信原语、all-reduce 的算法与 DDP 的分桶」那一页。
```

`README.md`，高亮 key 的列表，接在 nope-interleaved 那一条后面、zero-fsdp 那一条前面：

原文：

```markdown
各对 `target_weight` 和 `llama4_scale` 的 return）；
```

改成：

```markdown
各对 `target_weight` 和 `llama4_scale` 的 return）；collectives-ddp 的 `ring`、`rd`、`hier`（左边的一条线和一行读数，对 `collectives.py` 里 ring 的 return、recursive doubling 算伙伴的那一行和分层跨节点 all-reduce 的那一行）、`cross`（交点的圈和一行读数）、`bwd`、`exposed`（右边反向的各段、反向结束以后的那一截，各有一行读数）、`comm`（通信的各段和一行读数，对 `ddp_buckets` 关桶的那一行）；
```

`README.md`，手撕解法的列表，接在 distributed/zero_fsdp.py 那一条前面：

原文：

```markdown
）、`distributed/zero_fsdp.py`（用 NumPy 模拟多卡的 ring reduce-scatter / all-gather）
```

改成：

```markdown
）、`distributed/collectives.py`（NumPy 和 CPU 上的 PyTorch，collectives-ddp 的手撕题；在列表上模拟 N 张卡的 ring、recursive doubling（N 不是 2 的幂时先把多出来的卡折进去）和分层的 all-reduce，都返回每一次发送，α-β 模型下三种算法的时间，DDP 按就绪的顺序装桶、通信排队，梯度累积只在最后一个 micro-batch 同步；测试用固定种子的整数值浮点数核对结果和 `np.sum` 相等、各卡一样，逐次核对发送方、接收方和元素数，α、β 取 0 或 1 时时间的系数就是数出来的消息数和元素数，装桶在 300 组固定种子的随机例子上和 `torch` 2.12.0、2.15.0 的 `dist._compute_bucket_assignment_by_size` 一样，默认的 1 MiB、25 MiB 读 `torch` 的模块常数和 `_BucketCapacityConfig`（`find_unused_parameters=False` 时第一轮只有一个不限大小的桶），梯度按反着的层序就绪，梯度累积和整个 batch 一起算的一样，不改调用者的数组，守卫的两侧，图的孪生和 `src/lib/collectives.ts` 的读数逐个对上、离进位的中点远，以及计算题里的数；不建进程组、不开 socket）、`distributed/zero_fsdp.py`（用 NumPy 模拟多卡的 ring reduce-scatter / all-gather）
```

- [ ] **Step 10: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/collectives-ddp.spec.ts tests/e2e/batch-size-noise-scale.spec.ts tests/e2e/zero-fsdp.spec.ts tests/e2e/glossary.spec.ts tests/e2e/samples.spec.ts tests/e2e/clamp.spec.ts`
Expected：`138 page(s) built`；`319 passed`、`1 skipped`，0 failed（本页的 spec 是 `12 passed`）。

E2E 也要抓得住典型的错误。每次只做一处修改，`npm run build` 后跑 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/collectives-ddp.spec.ts`，看到失败后恢复（先 `cp` 到 `.superpowers/sdd/15a-logs/bak/`，看完 `cp` 回来，再 `cmp`）；最后一条改完恢复以后再 `npm run build` 一次：

1. `related: [zero-fsdp, batch-size-noise-scale]` 改成 `related: [batch-size-noise-scale, zero-fsdp]`（`src/content/topics/distributed/collectives-ddp.mdx`，相关页的次序）：`2 failed`
2. `order: 1` 改成 `order: 3`（`src/content/topics/distributed/collectives-ddp.mdx`，不是模块的第一页）：`2 failed`
3. `{ value: "38.0%", label: "32 张` 改成 `{ value: "38%", label: "32 张`（`src/content/topics/distributed/collectives-ddp.mdx`，速览的数少一位）：`2 failed`
4. `对照本页「图示」一节，` 改成 `对照「图示」一节，`（`src/content/topics/distributed/collectives-ddp.mdx`，对比题的开头）：`2 failed`
5. `12 个桶就是 3.70 ms` 改成 `12 个桶就是 3.7 ms`（`src/content/topics/distributed/collectives-ddp.mdx`，对比题里本页算的数）：`2 failed`
6. `实测快 2.2 倍` 改成 `实测快 2.3 倍`（`src/content/topics/distributed/collectives-ddp.mdx`，对比题的追问）：`2 failed`
7. `合计约 0.245 秒` 改成 `合计约 0.25 秒`（`src/content/topics/distributed/collectives-ddp.mdx`，计算题）：`2 failed`
8. `困惑度是 15.02` 改成 `困惑度是 15.03`（`src/content/topics/distributed/collectives-ddp.mdx`，开放题的 DiLoCo）：`2 failed`
9. `11\times20 = 242$` 改成 `11\times20 = 240$`（`src/content/topics/distributed/collectives-ddp.mdx`，推导里的交点，KaTeX 的源码）：`2 failed`
10. `图是示意` 改成 `图只是示意`（`src/content/topics/distributed/collectives-ddp.mdx`，正文的说明）：`2 failed`
11. `§3.2.4` 改成 `§3.2.4（2606.22768）`（`src/content/topics/distributed/collectives-ddp.mdx`，2026 年 6 月以后的论文出现在正文里）：`2 failed`
12. `  # @hl:comm` 改成 ``（`solutions/distributed/collectives.py`，关桶的一行不挂 key）：`4 failed`
13. `# ⚠️ ` 改成 `# `（`solutions/distributed/collectives.py`，没有警示的标记）：`2 failed`
14. `.viz-svg .clx__hitband, .viz-svg [data-hl-on] .clx__hitband {` 改成 `.viz-svg .clx__hitband {`（`src/styles/viz.css`，热区的带子点亮时没有 `[data-hl-on]` 的一半）：`2 failed`
15. `.viz-svg .clx__hitring, .viz-svg [data-hl-on] .clx__hitring {` 改成 `.viz-svg .clx__hitring {`（`src/styles/viz.css`，透明的大圈点亮时没有 `[data-hl-on]` 的一半）：`2 failed`
16. `.clx__exposed { fill: var(--text); }` 改成 `.clx__exposed { fill: var(--warn); }`（`src/styles/viz.css`，反向结束后的那一截用了和 `--link-hl` 一样的颜色）：`2 failed`
17. `.clx__curve--rd { stroke: var(--ok); stroke-dasharray: 4 3; }` 改成 `.clx__curve--rd { stroke: var(--ok); }`（`src/styles/viz.css`，recursive doubling 不是虚线）：`2 failed`
18. `.viz-svg [data-hl-on] .clx__curve, .viz-svg [data-hl-on] .clx__ring { stroke: var(--link-hl); stroke-width: 2.5px; }` 改成 `.viz-svg [data-hl-on] .clx__curve, .viz-svg [data-hl-on] .clx__ring { stroke: var(--link-hl); stroke-width: 2px; }`（`src/styles/viz.css`，点亮的线细了）：`2 failed`
19. `.viz-svg [data-hl-on] .clx__seg, .viz-svg [data-hl-on] .clx__exposed { stroke: var(--link-hl); stroke-width: 1.5px; }` 改成 `.viz-svg [data-hl-on] .clx__seg { stroke: var(--link-hl); stroke-width: 1.5px; }`（`src/styles/viz.css`，反向结束后的那一截点亮时不描边）：`2 failed`
20. `html[data-hl-active] .viz-svg .clx__pair--end { opacity: 0.25; }` 改成 ``（`src/styles/viz.css`，「反向结束」一对不变淡）：`4 failed`
21. `html[data-hl-active]:not(:has(.clx__set--cross[data-hl-on])) .viz-svg .clx__pair--cross { opacity: 0.25; }` 改成 `html[data-hl-active] .viz-svg .clx__pair--cross { opacity: 0.25; }`（`src/styles/viz.css`，点亮交点时它自己的一对也变淡）：`4 failed`
22. `.viz-svg .clx__set .clx__seg, .viz-svg .clx__set .clx__exposed { pointer-events: all; }` 改成 `.viz-svg .clx__set .clx__seg { pointer-events: all; }`（`src/styles/viz.css`，反向结束后的那一截不接指针）：`2 failed`
23. `.clx__row-read[data-hl-on] {` 改成 `.clx__row-read[data-hl-off] {`（`src/styles/viz.css`，点亮的读数行没有底色）：`2 failed`
24. `.viz-svg .clx__ytick, .viz-svg .clx__tick { font-family: var(--font-sans); font-size: 9px;` 改成 `.viz-svg .clx__ytick, .viz-svg .clx__tick { font-family: var(--font-sans); font-size: 12px;`（`src/styles/viz.css`，刻度的字大了）：`2 failed`
25. `ring、recursive doubling 和分层的 all-reduce 各在什么时候快` 改成 `ring、recursive doubling 和分层的 all-reduce 各在什么时候最快`（`src/content/topics/distributed/zero-fsdp.mdx`，指过来的那一句）：`2 failed`

`related` 改成单向的（比如 batch-size-noise-scale 的 `related` 去掉 `collectives-ddp`），`npm run build` 就失败，不用跑 E2E。

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  150 passed (150)`、`Tests  1506 passed (1506)`（和 Task 1 一样）；pytest `1424 passed`（多了 `test_collectives.py` 的 72 个）；`138 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（没有这个 venv 就跳过）
Expected：`1424 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1870 passed`、`12 skipped`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 208、对比 119、计算 110、开放 119、手撕 90，共 646 题（多了本页的 6 道：概念 2、计算 1、对比 1、开放 1、手撕 1）。

Run: `python3 -c 'import re;s=open("dist/index.html",encoding="utf-8").read();t=re.sub(r"<[^>]+>"," ",s);t=re.sub(r"\s+"," ",t);[print(m) for m in re.findall(r"(分布式训练 / Infra|手撕代码) (\d+ 个知识点 · \d+ 题|待补充)",t)]'`
Expected：`('分布式训练 / Infra', '2 个知识点 · 12 题')`、`('手撕代码', '113 个知识点 · 95 题')`。

Run: `command grep -n "缩小\|少了*[ 0-9.]*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少\|乘以\|单作者\|省了*[ 0-9.]*倍\|慢了*[ 0-9.]*倍" src/content/topics/distributed/collectives-ddp.mdx solutions/distributed/collectives.py solutions/distributed/test_collectives.py tests/e2e/collectives-ddp.spec.ts`
Expected：没有输出。

Run: `command grep -n '@step:[0-9]* .*：' solutions/distributed/collectives.py`
Expected：没有输出。

Run: `python3 -I .superpowers/sdd/15a-logs/scripts/abbrmdx.py src/data/glossary.ts src/content/topics/distributed/collectives-ddp.mdx`（在仓库根目录跑）
Expected：`collectives-ddp.mdx []`（`DP`、`DDP`、`NCCL`、`ZeRO`、`FSDP`、`MLP` 都已经登记；`MPICH`、`C4` 和期刊、会议的名字放反引号）。

本页按 id 引用的论文都在 `papers` 里，`papers` 里的每一篇正文都引到了，2026 年 6 月以后的 id 只出现在答案里：

```bash
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))))' src/content/topics/distributed/collectives-ddp.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' src/content/topics/distributed/collectives-ddp.mdx
```

Expected：`collectives-ddp.mdx [] []`，第二行 `[]`。

每句话最多一个全角冒号：

Run: `python3 .superpowers/sdd/10c-logs/colons.py src/content/topics/distributed/collectives-ddp.mdx solutions/distributed/collectives.py solutions/distributed/test_collectives.py`
Expected：没有输出。batch-size-noise-scale、zero-fsdp 里新加的两句各只引了一个带冒号的标题、没有别的全角冒号；这两页里原有的两冒号句不在本任务改的地方，`colons.py` 会报出来，不用管。

- [ ] **Step 12: 量公式、代码块和图**

起预览：`npx astro preview --port 4399 --host 127.0.0.1`（用 `lsof -nP -t -iTCP:4399 -sTCP:LISTEN` 找到监听的 PID，`ps -o command= -p <PID>` 确认是本仓库的 `astro preview`）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs distributed/collectives-ddp/ optimization/batch-size-noise-scale/ distributed/zero-fsdp/; done`
Expected：两种配色一样。本页 `tables=[] displays=4 cut=0 minDisplaySlack=431 pageOverflow=0`，390 下 `pageOverflow=0 scrollingDisplays=0`；batch-size-noise-scale（`displays=12 cut=0 minDisplaySlack=467`，390 下 `pageOverflow=0 scrollingDisplays=0`）和以前一样（加的句子里没有式子）；zero-fsdp 是 `tables=[{"cw":760,"nat":643,"slack":117}] displays=1 cut=0 minDisplaySlack=217 pageOverflow=0`，390 下 `pageOverflow=0 scrollingDisplays=1`，滚动的是原有的从 DDP 到 ZeRO-3 的那一行 `\underbrace`（多出 195px），本计划不动它。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs distributed/collectives-ddp/ optimization/batch-size-noise-scale/ distributed/zero-fsdp/ distributed/`
Expected：1280 下本页、batch-size-noise-scale 和模块页都是 `scrollingPre=[] scrollingAc=[]`；zero-fsdp 是 `scrollingPre=[] scrollingAc=[{"i":0,"over":114}]`，原有的（`zero_fsdp.py` 的 region 里一行 858px 的注释，本计划不改这个文件和它的测试）。390 下本页答案里的代码块多出 380px、AnnotatedCode 多出 323px，batch-size-noise-scale（254、265px）、zero-fsdp（235、452px）和以前一样，都在自己的框里滚动，不算问题（D62）；模块页是 `scrollingPre=[] scrollingAc=[]`。

Run: `ORIGIN=http://127.0.0.1:4399/ ALL=1 node .superpowers/sdd/15a-logs/scripts/slack390all.mjs distributed/collectives-ddp/`
Expected：`displays=4 min390=21`，四个式子的余量依次是 39、83、21、57px，没有 `LOW` 行。最窄的是桶的时间线 $S_i = \max(R_i, E_{i-1})$、$E_i = S_i + T(M_i)$ 那一行；三种算法的时间和 $\Delta_\alpha$、$\Delta_\beta$ 写成多行的 `aligned`，长的一项在加号前断行、第二行缩进一个 `\quad`。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/15a-logs/scripts/svgfit.mjs figure.viz-explorable distributed/collectives-ddp/`
Expected：`[1280] distributed/collectives-ddp/ texts=27 pageOverflow=0 svgWidth=704` 和 `[390] distributed/collectives-ddp/ texts=27 pageOverflow=0 svgWidth=294`，下面没有别的行（别的设定下有没有字出框、压住，由 spec 查）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/15a-logs/scripts/sliderw.mjs distributed/collectives-ddp/`
Expected：「卡数 N」「桶的上限」390 下都是 320px、480 下 410px、600 下 256px；601 下 409、395px，700 下 508、494px；800、900、1280、1600 下 234、220px；1024 下 222、208px。两条的名字高度都是 23px（一行）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/15a-logs/scripts/valw.mjs distributed/collectives-ddp/`
Expected：两个滑块在两端的取值都在格子里、只占一行，「16」16.4px、「1024」32.8px、「4 MiB」41px、「256 MiB」57.3px；601 和 1280 下取值列是默认的 4.5em（61px），390 下取值列跟着字走，每一项都是 `over=0 lines=1.7`。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/15a-logs/scripts/acwide.mjs distributed/collectives-ddp/`
Expected：一个代码框，`"cw": 758`、`"sw": 758`（不滚动），`"wide": []`。`hierarchical_all_reduce` 的守卫放在 region 外的 `_check_nodes` 里、docstring 拆成两行、`ranks` 的注释放在上一行，就是为了这一条（规划时写在一行里多出 376px）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/15a-logs/scripts/inlinew.mjs distributed/collectives-ddp/ optimization/batch-size-noise-scale/ distributed/zero-fsdp/`
Expected：390 下展开全部答案，三页都是 `overflowing=0`（本页最宽的行内式子 334px，框 350px）。

量完按 PID 停掉预览，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 人工看一遍**

1280 和 390、亮色和暗色各看一遍：左边是三种 all-reduce 的时间（ring 主色实线、recursive doubling 绿色虚线、分层紫色），横轴 1 KiB 到 1 GiB、纵轴 10 µs 到 1 s，recursive doubling 和分层相交的地方有一个圈；右边是 64 张卡上的反向（灰色，深浅交替）和每个桶的 all-reduce（主色，深浅交替），反向结束的地方一条灰的竖的虚线，竖线右边还在通信的那一截是正文色。默认（64 张卡、25 MiB）交点在 2.70 MiB，四个桶依次是 40、32、40、32 MiB，反向 4.32 ms、通信一共 3.44 ms，反向结束以后还要等 798 µs；把上限拖到 4 MiB 是 12 个桶、2.06 ms，拖到 256 MiB 是 1 个桶、2.51 ms。指着代码里挂了 key 的四行，图里对应的线或段和读数行亮起来；指着一条线，它变成 2.5px 的高亮色、读数行有底色，别的图例变淡；指着圈，圈和交点那一行一起亮。390 下两个滑块各占一行，名字和取值都只占一行，图例不压住横轴的名字，读数不出框。「推导」一节的式子在 390 下不滚动。DP、NCCL 的缩写弹出框在本页没有「详解」链接，在 zero-fsdp 上 DDP 的弹出框链到本页。batch-size-noise-scale、zero-fsdp 里新加的句子都在。

- [ ] **Step 14: 提交**

```bash
git add solutions/distributed/collectives.py solutions/distributed/test_collectives.py src/content/topics/distributed/collectives-ddp.mdx tests/e2e/collectives-ddp.spec.ts src/data/glossary.ts src/content/topics/optimization/batch-size-noise-scale.mdx tests/e2e/batch-size-noise-scale.spec.ts src/content/topics/distributed/zero-fsdp.mdx README.md
git commit -m "feat: collectives-ddp topic, the first page of the distributed module, with the collective primitives (broadcast, reduce, all-reduce, reduce-scatter, all-gather, all-to-all; all-reduce as reduce-scatter plus all-gather; nccl-tests' bus-bandwidth factors 2(n − 1)/n, (n − 1)/n and 1), the α-β model as Thakur, Rabenseifner and Gropp 2005 write it (ring 2(N − 1)α + 2(N − 1)/N Mβ, recursive doubling log₂N (α + Mβ) with partners r ^ 2^k and the fold for N not a power of 2), Patarasuk and Yuan 2009's lower bound of about 2(N − 1)/N buffers sent by some GPU (lemma 4, reached by the ring when N divides the elements), the hierarchical all-reduce (intra-node reduce-scatter, an inter-node ring on 1/g, intra-node all-gather) as 1811.05233 v2 §2.2's 2D-Torus all-reduce against 1807.11205's reduce, all-reduce and broadcast with the whole buffer crossing, NCCL 2.32.3's NCCL_ALGO chosen by topology when unset, DDP as 2006.15704 v1 describes it for PyTorch v1.5.0 (buckets in the reverse of model.parameters(), each all-reduced asynchronously once all its gradients are ready and overlapped with the backward, 25MB by default, no_sync, 38.0% and 35.2% faster with overlap on 32 GPUs, §5.1), torch 2.12.0 and 2.15.0's rebuilt buckets in the order gradients became ready after the first backward with a 1 MiB first bucket and 25 MiB after it, whole tensors and a bucket closing once it reaches the cap, the calc answer (24.5 GB per GPU for 7B BF16 gradients on 8 GPUs, 0.245 s of bandwidth and 140 µs of latency at 10 µs and 100 GB/s, 17.92 ns of bandwidth at 1 KiB, recursive doubling's 30.03 µs, about 21% of the ring), the figure-anchored compare question (66.1 µs, 308 µs and 2.52 ms at 1 KiB and 16.0, 63.0 and 108 ms at 1 GiB on 64 GPUs, the crossing from 1.29 to 23.8 MiB, 12, 7, 4, 3 and 1 buckets with 2.06 ms, 866 µs, 798 µs, 1.60 ms and 2.51 ms left after the backward), low-bandwidth training (gradient accumulation syncing once per optimizer step, 1-bit Adam 2102.02888 v2, PowerSGD 1905.13727 v3 at rank 2 sending 8 MB against 1023 MB, DiLoCo 2311.08105 v3 syncing every 500 inner steps at 1/500 of the communication), and six 2026 papers only in answers (2606.22768, 2607.13332, 2610.03457 v2 and three by DOI); CollectivesExplorer in the figure section with a warning that it is a sketch with arbitrary constants and one cap for every bucket, the derivation's crossing M* = Δα/Δβ (242 µs over 89.6875 µs per MiB, 2.70 MiB at 64 GPUs), the bucket timeline S_i = max(R_i, E_{i−1}), E_i = S_i + T(M_i), and accumulation's 1/(NA) sum, and a NumPy and CPU torch solution ring_all_reduce, recursive_doubling_all_reduce, hierarchical_all_reduce and ddp_buckets over simulated buffers with a send log, tested exact on integer-valued floats for every GPU count and bitwise alike across GPUs on random floats, the partners and the folds for N = 5 and 6, the intra- and inter-node counts and volumes, the α-β coefficients equal to the counted messages and elements at (16, 8), (32, 8), (64, 4), (16, 2) and (8, 1), the calc answer, the buckets at their equality cases and against torch's own _compute_bucket_assignment_by_size on 300 seeded cases, torch's default caps, _BucketCapacityConfig and compute_bucket_size_limits on both versions, gradients ready in reverse layer order through post-accumulate-grad hooks with the default buckets equal to torch's, the communication queue, accumulation syncing once and matching the whole batch for four (N, A) pairs (atol 1e-14, measured 4.2e-17), no process group, the inputs unchanged, the figure twins equal to src/lib/collectives.ts and its unit test's tables at all 35 settings with the same guard messages, the crossings and the rounding-midpoint distances, and the guards on both sides (57 mutations killed on both Pythons); E2E checking both ends of both sliders with the values inside their columns, the readout rows, code lines, curves, the ring and the segments lighting each other with the legend pairs dimming by group, every curve pointed at at 16, 64 and 1024 GPUs, the colours, dashes and lit strokes in both themes with the hit bands and the hit ring transparent when lit, no stray labels at the four corners and the default, the answers' numbers (through the KaTeX annotation where they are formulas) and the window papers' places (25 E2E mutations killed); the glossary's DDP points here and DP and NCCL are new, zero-fsdp and batch-size-noise-scale list it as related and point here, the module page lists two pages, README lists the keys and the solution (Vitest 150 files / 1506, pytest 1424 on torch 2.12.0 and 2.15.0, 138 pages)"
```

---

### Task 3: zero-fsdp 的升级（「记号」、对照图示的对比题、论文版本、FSDP2 与冻结参数、分布式矩阵优化器的追问），Compare、分步图和手撕不动

**推荐模型：** standard（页面 12 处、spec 两处，都按原文替换）

**Files:**
- Modify: `src/content/topics/distributed/zero-fsdp.mdx`（12 处，见 Step 3）、`tests/e2e/zero-fsdp.spec.ts`（开头的 import；末尾加 4 个测试）
- 不改：`src/components/viz/ZeroShards.tsx`、`src/components/viz/FsdpStepper.tsx`、`src/lib/zero.ts`、`solutions/distributed/zero_fsdp.py`、`solutions/distributed/test_zero_fsdp.py`，以及它们已有的单元测试、pytest 和 E2E；图注；本页的 `related`（Task 2 加了 collectives-ddp，Task 6 再加 activation-recompute）；「直觉」里被 `lora.spec.ts`、`optimizer-memory.spec.ts`、`rl-frameworks.spec.ts` 按原句固定的三句指针；Task 2 在 `zero-ring-reduce-scatter` 最后一段（「**代价是延迟。**」）末尾加的一句。

**Interfaces:**
- Consumes：Task 2 的 collectives-ddp（标题「集合通信与数据并行：通信原语、all-reduce 的算法与 DDP 的分桶」；本任务的「记号」说那一页的 $\beta$ 是每字节的时间、消息按字节数 $M$ 计）；本页现在的 `related`（Task 2 改过，本任务不改）。
- Produces：
  - 6 道题的 id、类型和题数都不变（`zero-memory-7b` 计算、`zero-comm-volume` 对比、`zero-fsdp2-vs-fsdp1` 概念、`zero-what-remains` 概念、`zero-choose-70b` 开放、`zero-ring-reduce-scatter` 手撕）；`zero-comm-volume` 的题干以「对照本页「图示」一节，」开头，答案的第一条是「**在图上看。**」。
  - 「推导」一节的第一段是「**记号。**」，最后一句列出本页读的九篇论文的版本。`papers` 从 9 篇变成 12 篇：末尾加了 `zero-fsdp2-vs-fsdp1` 追问里的 2606.27153、2609.21594、2610.39412（只在答案里）。
  - Task 4 在 `zero-choose-70b` 的「**TP + FSDP**」一条末尾（「这是 70B 级别常见的组合；再大就加流水线并行。」）、Task 6 在 `zero-what-remains` 第 1 条末尾（「减小 micro-batch 用梯度累积补回来。」）和 `related` 上加句子；本任务改的是这两道题里别的条目（ZeRO++ 一条、第 3 条），这几处锚点不变。

本任务改的是一个已有页面里的 12 处，改动是：
- 「推导」一节开头加「记号」一段，定义本页用到的 $\Psi$、$N$、$K$、$A$、字节和 GB、通信量的单位、$\alpha$、$\beta$、分步图的 $W$、$\nabla W$、手撕题代码里的 $n$、$r$、$s$、$j$、`reshard_after_forward` 的整数 $k$、激活值那道题的 $n$；写明 optimizer-memory 和 params-flops 把参数个数记作 $N$、本模块的 $N$ 是卡数，本页的 $\beta$ 是每个元素的时间、collectives-ddp 的是每字节的时间；最后一句列出版本，1.88 GB 是 1910.02054 v3 的表 1（图 1 和 §5.3 写的是 1.9 GB）。
- `zero-comm-volume` 改成对照图示的对比题：题干以「对照本页「图示」一节，」开头，答案先读四个面板底部条的 16Ψ、7Ψ、5.5Ψ、4Ψ（$N = 4$）、表里 7.5B、64 卡的一列和「每步通信」一列，再按面板讲 DDP、ZeRO-1/2、ZeRO-3 的通信，指出分步图的第 2、4、6 步；梯度累积的 $(A+1)\Psi$、$3A\Psi$ 写明假设每个 micro-batch 都通信，补上 2304.11277 v2 §3.3.4 不通信地累积时的 $(2A+1)\Psi$（本页算的）。
- `zero-fsdp2-vs-fsdp1`：TorchTitan 的 7% 和 1.5% 写明出处（2410.06511 v3 附录 B.1）、没写卡数和硬件，显存和吞吐各自的原因分开写；`reshard_after_forward` 一段写明 `torch` 2.12.0 和 2.15.0、补上 `None`（默认），原来一句里的两个冒号去掉一个；加「冻结的参数」一段（FSDP1 文档的限制、`fully_shard` 文档和 issue #114299 的说法，LoRA 的读法是本页的，指向 lora）和一个追问（2606.27153、2609.21594、2610.39412，指向 muon 和 shampoo-soap，单向，不加 `related`）。
- keyPoint 2 和「推导」的「每步通信量」加上「不累积梯度」的条件；「限流」一条写明 2304.11277 v2 §3.4.2、`torch` 2.12.0 和 2.15.0；`zero-what-remains` 第 3 条写明 ZeRO-R 在 v3、切的是模型并行的卡；`zero-choose-70b` 的 ZeRO++ 一条写明是跨节点、相对 ZeRO-3、靠 INT8 的权重、节点内多存一份权重和 INT4 的梯度（2306.10209 v1）；`zero-ring-reduce-scatter` 的「至少」换掉（Step 5 的用词检查）；`updated` 改成实施当天。

- [ ] **Step 1: 写失败的 E2E**

新加的 4 个测试钉住本任务加的文字：「推导」的第一段是「记号」，里面的定义、两页 $\beta$ 的区别和版本；对比题的开头和答案里的每一组数；`zero-fsdp2-vs-fsdp1` 的 `torch` 版本、冻结参数的说法、三篇 2026 年的论文的位置和顺序（只在答案里，每句都有「摘要说」）；ZeRO++、ZeRO-R、限流的出处和「不累积梯度」的条件。

`tests/e2e/zero-fsdp.spec.ts`，开头的 import，加 `Locator` 类型：

原文：

```ts
import { expect, test, type Page } from '@playwright/test';
```

改成：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
```

`tests/e2e/zero-fsdp.spec.ts`，末尾的测试后面接 4 个新测试（钉住本任务加的文字）：

原文：

```ts
test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});
```

改成：

```ts
test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});

/** 一个 KaTeX 公式的 TeX 原文里含有 s */
const tex = (loc: Locator, s: string) => expect(loc.locator('annotation[encoding="application/x-tex"]', { hasText: s }), s).not.toHaveCount(0);
const WINDOW = ['2606.27153', '2609.21594', '2610.39412'];

test('推导 opens with the notation: Ψ and N against the other pages, K, A, β per element against β per byte, and the versions read', async ({ page }) => {
  await page.goto(URL);
  const first = await page.locator('.prose h2', { hasText: '推导' }).evaluate((h) => h.nextElementSibling?.textContent ?? '');
  expect(first.startsWith('记号。')).toBe(true);
  const note = page.locator('.prose p', { hasText: '记号。' });
  await expect(note).toHaveCount(1);
  for (const t of [
    '这是 1910.02054 的写法，「优化器状态与显存：8-bit 优化器、GaLore 与主参数」那一页把它记作',
    '「参数量与 FLOPs（6ND）」那一页的',
    '也是参数个数，本模块的',
    '是数据并行的卡数（1910.02054 记作',
    '1 GB 按',
    '是一个 optimizer step 里累积的 micro-batch 数',
    '是每个元素的传输时间，本页的消息按元素数计；「集合通信与数据并行：通信原语、all-reduce 的算法与 DDP 的分桶」那一页的消息按字节数',
    '是每字节的时间',
    '激活值那道题里',
    '本页读的论文版本是 1710.03740 v3、1910.02054 v3（v1 已撤回，ZeRO-R 只在 v3 里）、1604.06174 v2、2006.15704 v1、2101.06840 v1、2104.07857 v1、2304.11277 v2、2306.10209 v1、2410.06511 v3',
    '7.5B、64 卡的 1.88 GB 是 1910.02054 v3 的表 1，同一篇的图 1 和 §5.3 写的是 1.9 GB',
  ])
    await expect(note, t).toContainText(t);
  for (const s of ['\\Psi', 'N_d', 'K = 12', '10^9', '(N-1)/N', '\\alpha', '\\beta', 'M', '\\nabla W', 'O(\\sqrt n)']) await tex(note, s);
});

test('the 对比 question reads the four panels, the table and the stepper, and says when 3AΨ holds', async ({ page }) => {
  await page.goto(URL);
  const cmp = page.locator('#interview .qi[data-qid="zero-comm-volume"]');
  await expect(cmp).toHaveAttribute('data-type', '对比');
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  for (const t of [
    '在图上看。',
    '16Ψ（基准）、7Ψ（DDP 的 44%）、5.5Ψ（DDP 的 34%）、4Ψ（DDP 的 25%）',
    '「7.5B、N = 64」一列是 120 GB、31.4 GB、16.6 GB、1.88 GB（1910.02054 v3 的表 1）',
    '前三行都是',
    '按 1910.02054 v3 §7 的算法',
    '一步只有一个 micro-batch',
    '就是 1910.02054 v3 §7.2.2 说的 1.5 倍',
    '第 2、4 步是这两次 all-gather，第 6 步是 reduce-scatter',
    '通信量是 1.5 倍，不代表时间是 1.5 倍',
    '后两个数假设每个 micro-batch 都通信；2304.11277 v2 §3.3.4 说 FSDP 也可以不通信地累积',
    '（本页算的），代价是梯度不再分片',
  ])
    await expect(cmp, t).toContainText(t);
  for (const s of ['2\\Psi', '3\\Psi', '4\\Psi', 'N = 4', '(N-1)/N', '(A+1)\\Psi', '3A\\Psi', '(2A+1)\\Psi']) await tex(cmp, s);
  // 答案读的数就是图里的
  await expect(page.locator('[data-cmp-panel="ZeRO-2"] .zs__val')).toHaveText('5.5Ψ（DDP 的 34%）');
  await expect(page.locator('figure.cmp tbody tr').nth(2).locator('td').nth(3)).toHaveText('16.6 GB');
});

test('zero-fsdp2-vs-fsdp1 gives the frozen-parameter rules of torch 2.12.0 and 2.15.0 and keeps the window papers on matrix optimizers in its follow-up', async ({ page }) => {
  await page.goto(URL);
  const q = page.locator('#interview .qi[data-qid="zero-fsdp2-vs-fsdp1"]');
  for (const t of [
    'torch 2.12.0 和 2.15.0 的 fully_shard 有一个相关参数 reshard_after_forward。',
    'None（默认）对根模块是 False、对别的模块是 True',
    'TorchTitan（2410.06511 v3 附录 B.1）报告',
    '没有写用了几张卡、什么硬件',
    'FP32 的 reduce-scatter 只跑一个除法的 kernel',
    'torch 2.12.0 和 2.15.0 的 FSDP1 文档说，use_orig_params=False（默认）时每个 FSDP 实例管的参数必须全都冻结或全都不冻结',
    '按参数切分放宽了对冻结参数的限制',
    'pytorch/pytorch 的 issue #114299',
    '可以放进同一个 fully_shard 组（本页的读法，这几份文档都没有提到 LoRA）',
    'LoRA 本身见「LoRA：低秩更新、α/r 与合并回去」那一页。',
    '见「Muon 与 MuonClip：Newton–Schulz 正交化」那一页。',
    '见「Shampoo 与 Adafactor：Kronecker 预条件与分解的二阶矩」那一页。',
  ])
    await expect(q, t).toContainText(t);
  await expect(page.locator('#related a[href$="sft-peft/lora/"]')).toHaveCount(1);
  await expect(page.locator('#related a[href$="optimization/muon/"]')).toHaveCount(0);
  const ask = q.locator('p', { hasText: '追问：按参数切分以后，Muon 这类要整块矩阵的优化器怎么办？' });
  await expect(ask).toHaveCount(1);
  for (const t of [
    '2026 年的 2606.27153（11 位作者，只看了摘要）：摘要说',
    '原生的 Muon 实现的开销是前向加反向的 2 倍以上（说的是实现的开销，不是 Newton–Schulz 的 FLOPs，本页的读法）',
    '端到端的每步快 1.48 到 3.01 倍、优化器步快 6.85 到 163.00 倍',
    '同年的 2609.21594（17 位作者，只看了摘要）：摘要说',
    '平均每步的时间比 PyTorch FSDP2 少 29.7%',
    '同年的 2610.39412（3 位作者，只看了摘要）：摘要说',
    '每个块都落在一个分片里时，除了在数据并行的各卡之间同步激活的二阶矩，不需要别的通信',
  ])
    await expect(ask, t).toContainText(t);
  const text = (await ask.textContent()) ?? '';
  // 三篇的顺序，每一句讲论文的话都以「摘要说」开头
  expect(WINDOW.map((id) => text.indexOf(id))).toEqual([...WINDOW.map((id) => text.indexOf(id))].sort((a, b) => a - b));
  expect(text.match(/摘要说/g)).toHaveLength(6);
  for (const id of WINDOW) {
    await expect(page.locator('.prose'), id).not.toContainText(id);
    await expect(page.locator('#overview'), id).not.toContainText(id);
    await expect(page.locator('figure.cmp'), id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
});

test('the cited results carry their versions and settings: ZeRO++, ZeRO-R, the rate limiter, and the no-accumulation condition', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('#overview')).toContainText('ZeRO-2 再切梯度，不累积梯度时每步通信量都和 DDP 一样是');
  const choose = page.locator('#interview .qi[data-qid="zero-choose-70b"]');
  await expect(choose).toContainText('2306.10209 v1 报告，权重用 INT8、节点内多存一份权重、梯度用 INT4 时，每步跨节点的通信量从 ZeRO-3 的');
  await expect(choose).toContainText('即 1/4（不算节点内的通信）');
  for (const s of ['3\\Psi', '0.75\\Psi']) await tex(choose, s);
  await expect(page.locator('#interview .qi[data-qid="zero-what-remains"]')).toContainText('1910.02054 v3 的 ZeRO-R 专门处理激活值分片（在模型并行的卡之间切掉重复的激活值）');
  const prose = page.locator('.prose');
  for (const t of ['每步通信量（每张卡，不累积梯度）。', 'FSDP 有一个 rate limiter（2304.11277 v2 §3.4.2）', 'torch 2.12.0 和 2.15.0 的 FSDP1 用 limit_all_gathers=True（默认）让 CPU 最多领先两个 all-gather', '同两版的 fully_shard 文档说，FSDP2 不用 record_stream，不需要这样阻塞 CPU。'])
    await expect(prose, t).toContainText(t);
});
```

- [ ] **Step 2: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/zero-fsdp.spec.ts`
Expected：`138 page(s) built`；`8 failed`、`15 passed`、`1 skipped`（新加的 4 个测试在两个项目上都失败；原来的 8 个测试在两个项目上都通过，只有手机布局的一个在电脑上跳过）。

- [ ] **Step 3: 页面**

`updated` 换成实施当天。12 处都按原文替换；第 2 处是整道 `zero-comm-volume` 的题干和答案，第 4 处是 `zero-fsdp2-vs-fsdp1` 的最后一段，换成三段（中间各空一行）。

`src/content/topics/distributed/zero-fsdp.mdx`，keyPoints 的第 2 条，补上不累积梯度的条件：

原文：

```yaml
  - ZeRO-1 切优化器状态，ZeRO-2 再切梯度，每步通信量都和 DDP 一样是 $2\Psi$
```

改成：

```yaml
  - ZeRO-1 切优化器状态，ZeRO-2 再切梯度，不累积梯度时每步通信量都和 DDP 一样是 $2\Psi$
```

`src/content/topics/distributed/zero-fsdp.mdx`，`zero-comm-volume` 的题干和答案，改成对照「图示」的对比题（从题干一行到「梯度累积」一段为止）：

原文：

```markdown
    q: 为什么 ZeRO-1 / ZeRO-2 的通信量和 DDP 一样，而 ZeRO-3 是它的 1.5 倍？
    a: |
      按 ZeRO 论文的口径，每张卡每步收发的数据量用 $\Psi$（参数个数）衡量，忽略 $(N-1)/N$：

      - **DDP**：ring all-reduce 梯度 = reduce-scatter（$\Psi$）+ all-gather（$\Psi$）= $2\Psi$。
      - **ZeRO-1 / ZeRO-2**：把 all-reduce 拆开用。先 reduce-scatter 梯度（$\Psi$），每张卡只拿到自己负责的那一片梯度的和；用它更新自己那一片参数；再 all-gather 更新后的参数（$\Psi$）。合计还是 $2\Psi$，只是把「先汇总、再更新」变成了「各自更新一片、再汇总参数」。ZeRO-2 让完整梯度一算完就 reduce-scatter 掉，所以不需要额外通信就省了梯度显存。
      - **ZeRO-3**：参数平时也是分片的。forward 每层用前 all-gather 一次（$\Psi$），backward 每层用前再 all-gather 一次（$\Psi$），梯度 reduce-scatter（$\Psi$），合计 $3\Psi$。更新完不用再 all-gather 参数，下一次 forward 自然会拼，所以是 $3\Psi$ 而不是 $4\Psi$。

      追问：通信量是 1.5 倍，不代表时间是 1.5 倍。FSDP 会预取下一层的参数，和当前层的计算重叠；每卡算力足够、batch 足够大时，多出来的通信基本能被盖住。

      **梯度累积**：DDP 和 ZeRO-1 可以在本地累积完整梯度，每个 optimizer step 只通信一次；ZeRO-2 每个 micro-batch 都要 reduce-scatter，ZeRO-3 每个 micro-batch 还要 all-gather 参数。所以累积 $A$ 个 micro-batch 时，每个 optimizer step 的通信量是：DDP / ZeRO-1 仍为 $2\Psi$，ZeRO-2 约 $(A+1)\Psi$，ZeRO-3 约 $3A\Psi$。
```

改成：

```markdown
    q: 对照本页「图示」一节，四个面板每多切一种状态，每步的通信量怎样变？为什么 ZeRO-1、ZeRO-2 和 DDP 一样是 $2\Psi$，ZeRO-3 是它的 1.5 倍？累积 $A$ 个 micro-batch 时又怎样？
    a: |
      - **在图上看。** 四个面板从左到右每个多切一种状态，DDP 什么都不切，ZeRO-1 切优化器状态，ZeRO-2 再切梯度，ZeRO-3 / FSDP 连参数也切。$N = 4$ 时底部条的每卡模型状态是 16Ψ（基准）、7Ψ（DDP 的 44%）、5.5Ψ（DDP 的 34%）、4Ψ（DDP 的 25%）；表里「7.5B、N = 64」一列是 120 GB、31.4 GB、16.6 GB、1.88 GB（1910.02054 v3 的表 1）。表的最后一列「每步通信」前三行都是 $2\Psi$，只有 ZeRO-3 一行是 $3\Psi$。
      - **口径。** 按 1910.02054 v3 §7 的算法，每张卡每步收发的数据量用 $\Psi$（参数个数）衡量，忽略 $(N-1)/N$，一步只有一个 micro-batch。
      - **DDP（第一个面板）。** ring all-reduce 梯度 = reduce-scatter（$\Psi$）+ all-gather（$\Psi$）= $2\Psi$。
      - **ZeRO-1、ZeRO-2（第二、三个面板）。** 把 all-reduce 拆开用。先 reduce-scatter 梯度（$\Psi$），每张卡只拿到自己负责的那一片梯度的和；用它更新自己那一片参数；再 all-gather 更新后的参数（$\Psi$）。合计还是 $2\Psi$，只是把「先汇总、再更新」变成了「各自更新一片、再汇总参数」。ZeRO-2 的面板里梯度也只剩本卡的一格，因为完整梯度一算完就 reduce-scatter 掉，不需要额外通信就省了梯度显存。
      - **ZeRO-3（第四个面板）。** 参数平时也只存本卡的一格。forward 每层用前 all-gather 一次（$\Psi$），backward 每层用前再 all-gather 一次（$\Psi$），梯度 reduce-scatter（$\Psi$），合计 $3\Psi$，就是 1910.02054 v3 §7.2.2 说的 1.5 倍；下面的分步图里第 2、4 步是这两次 all-gather，第 6 步是 reduce-scatter。更新完不用再 all-gather 参数，下一次 forward 自然会拼，所以是 $3\Psi$ 而不是 $4\Psi$。
      - **通信量不是时间。** 通信量是 1.5 倍，不代表时间是 1.5 倍。FSDP 会预取下一层的参数，和当前层的计算重叠；每卡算力足够、batch 足够大时，多出来的通信基本能被盖住。
      - **梯度累积。** DDP 和 ZeRO-1 可以在本地累积完整梯度，每个 optimizer step 只通信一次；ZeRO-2 要让梯度保持分片，每个 micro-batch 都 reduce-scatter，ZeRO-3 每个 micro-batch 还要 all-gather 两次参数。所以累积 $A$ 个 micro-batch 时，每个 optimizer step 的通信量是：DDP / ZeRO-1 仍为 $2\Psi$，ZeRO-2 约 $(A+1)\Psi$，ZeRO-3 约 $3A\Psi$。后两个数假设每个 micro-batch 都通信；2304.11277 v2 §3.3.4 说 FSDP 也可以不通信地累积，每张卡存完整的梯度，那样 ZeRO-3 约 $(2A+1)\Psi$（本页算的），代价是梯度不再分片。
```

`src/content/topics/distributed/zero-fsdp.mdx`，`zero-fsdp2-vs-fsdp1` 的「好处」一段，TorchTitan 的数写明出处和没写的设置，显存和吞吐各自的原因：

原文：

```markdown
TorchTitan 报告，在 Llama 2 7B 上 FSDP2 的显存平均比 FSDP1 低约 7%，吞吐平均高约 1.5%。原因之一是 FSDP2 不用 `record_stream`，显存释放是确定的；按参数切分也让 sharded state dict 不需要通信。
```

改成：

```markdown
TorchTitan（2410.06511 v3 附录 B.1）报告，在 Llama 2 7B 上 FSDP2 的显存平均比 FSDP1 低约 7%，吞吐平均高约 1.5%，没有写用了几张卡、什么硬件。显存低是因为 FSDP2 不用 `record_stream`，显存释放是确定的；吞吐高来自两处小改动，FP32 的 reduce-scatter 只跑一个除法的 kernel，最后一个 block 在 forward 以后不重新切分（backward 一开始就要再拼它）。按参数切分也让 sharded state dict 不需要通信。
```

`src/content/topics/distributed/zero-fsdp.mdx`，`zero-fsdp2-vs-fsdp1` 的最后一段（`reshard_after_forward`），写明 `torch` 的版本和默认值、去掉一句里的第二个冒号；后面加「冻结的参数」一段和一个追问：

原文：

```markdown
      相关参数：`reshard_after_forward=True` 时 forward 后立刻释放完整参数，backward 再 all-gather 一次（ZeRO-3 的做法）；`False` 时一直保留到 backward，省一次 all-gather、多占显存；整数 k：forward 后把参数重新切到 k 张卡的小组（如节点内 8 卡），backward 的 all-gather 只在组内做，显存介于 True 和 False 之间。
```

改成：

```markdown
      `torch` 2.12.0 和 2.15.0 的 `fully_shard` 有一个相关参数 `reshard_after_forward`。`True` 时 forward 后立刻释放完整参数，backward 再 all-gather 一次（ZeRO-3 的做法）；`False` 时一直保留到 backward，省一次 all-gather、多占显存；整数 $k$ 时 forward 后把参数重新切到 $k$ 张卡的小组（如节点内 8 卡），backward 的 all-gather 只在组内做，显存介于 `True` 和 `False` 之间；`None`（默认）对根模块是 `False`、对别的模块是 `True`。

      **冻结的参数。** `torch` 2.12.0 和 2.15.0 的 FSDP1 文档说，`use_orig_params=False`（默认）时每个 FSDP 实例管的参数必须全都冻结或全都不冻结；`True` 时可以混着放，但建议避免，否则梯度占的显存会比预期多。同两版的 `fully_shard` 文档说，按参数切分放宽了对冻结参数的限制；FSDP2 的设计提案（pytorch/pytorch 的 issue #114299）说，冻结和不冻结的参数可以灵活地混在同一个通信组里，不用额外的显存。所以 LoRA 冻结的底座和可训练的低秩矩阵可以放进同一个 `fully_shard` 组（本页的读法，这几份文档都没有提到 LoRA）。LoRA 本身见「LoRA：低秩更新、α/r 与合并回去」那一页。

      **追问：按参数切分以后，Muon 这类要整块矩阵的优化器怎么办？** Muon 的 Newton–Schulz 要整块的矩阵，参数按 ZeRO-1 切开时怎样做，见「Muon 与 MuonClip：Newton–Schulz 正交化」那一页。Shampoo 的分布式实现把每块的因子分给各个 worker 去存和算，见「Shampoo 与 Adafactor：Kronecker 预条件与分解的二阶矩」那一页。2026 年的 2606.27153（11 位作者，只看了摘要）：摘要说，按逐元素的优化器设计的分布式训练设施和 Muon 这样的矩阵级优化器不匹配，原生的 Muon 实现的开销是前向加反向的 2 倍以上（说的是实现的开销，不是 Newton–Schulz 的 FLOPs，本页的读法）。摘要说，它的 DMuon 作为即插即用的模块，让端到端的每步快 1.48 到 3.01 倍、优化器步快 6.85 到 163.00 倍，每步的延迟接近 AdamW。同年的 2609.21594（17 位作者，只看了摘要）：摘要说，Muon 对整块矩阵的正交化和按参数切分冲突，它按切分的布局做分布式的 Muon。摘要说，在 `Atlas 900 A3 SuperPoD` 上，它平均每步的时间比 PyTorch FSDP2 少 29.7%。同年的 2610.39412（3 位作者，只看了摘要）：摘要说，它的 Dobb 用分块对角的特征基，在参数的分片里本地算更新。摘要说，每个块都落在一个分片里时，除了在数据并行的各卡之间同步激活的二阶矩，不需要别的通信。
```

`src/content/topics/distributed/zero-fsdp.mdx`，`zero-what-remains` 的第 3 条，ZeRO-R 的版本和激活值分片切的是哪些卡：

原文：

```markdown
ZeRO 论文里的 ZeRO-R 专门处理激活值分片、固定大小的缓冲和碎片整理。
```

改成：

```markdown
1910.02054 v3 的 ZeRO-R 专门处理激活值分片（在模型并行的卡之间切掉重复的激活值）、固定大小的缓冲和碎片整理。
```

`src/content/topics/distributed/zero-fsdp.mdx`，`zero-choose-70b` 里 ZeRO++ 那一条，写明是跨节点、相对 ZeRO-3、靠什么：

原文：

```markdown
      - 也可以用 ZeRO++ 这类方法压缩通信（论文报告通信量降到 ZeRO 的 1/4）。
```

改成：

```markdown
      - 也可以用 ZeRO++ 这类方法压缩通信：2306.10209 v1 报告，权重用 INT8、节点内多存一份权重、梯度用 INT4 时，每步跨节点的通信量从 ZeRO-3 的 $3\Psi$ 降到 $0.75\Psi$，即 1/4（不算节点内的通信）。
```

`src/content/topics/distributed/zero-fsdp.mdx`，`zero-ring-reduce-scatter` 的「为什么带宽最优」一段，换掉「至少」（Step 5 的用词检查）：

原文：

```markdown
所以每张卡至少要发 $\frac{N-1}{N}\Psi$；
```

改成：

```markdown
所以每张卡要发的不少于 $\frac{N-1}{N}\Psi$；
```

`src/content/topics/distributed/zero-fsdp.mdx`，`papers` 末尾加追问里的三篇 2026 年的论文（正文按 id 引到的都要在 `papers` 里）：

原文：

```yaml
  - { title: "TorchTitan: One-stop PyTorch native solution for production ready LLM pre-training", arxiv: "2410.06511", year: 2024 }
```

改成：

```yaml
  - { title: "TorchTitan: One-stop PyTorch native solution for production ready LLM pre-training", arxiv: "2410.06511", year: 2024 }
  - { title: "DMuon: Efficient Distributed Muon Training with Near-Adam Overhead", arxiv: "2606.27153", year: 2026 }
  - { title: "HyperParallel-FSDP: Topology-Aware Fully Sharded Training with Layout-Driven Muon on Ascend SuperPods", arxiv: "2609.21594", year: 2026 }
  - { title: "Dobb: Shard-Local Preconditioning in Block-Diagonal Eigenbases", arxiv: "2610.39412", year: 2026 }
```

`src/content/topics/distributed/zero-fsdp.mdx`，frontmatter 的 `updated`（换成实施当天）：

原文：

```markdown
updated: 2026-12-15
```

改成：

```markdown
updated: 2026-12-22
```

`src/content/topics/distributed/zero-fsdp.mdx`，「推导」一节开头，加「记号」一段：

原文：

```markdown
**每参数的字节数。** 混合精度训练里
```

改成：

```markdown
**记号。** $\Psi$ 是模型的参数个数，这是 1910.02054 的写法，「优化器状态与显存：8-bit 优化器、GaLore 与主参数」那一页把它记作 $N$。「参数量与 FLOPs（6ND）」那一页的 $N$ 也是参数个数，本模块的 $N$ 是数据并行的卡数（1910.02054 记作 $N_d$）。$K$ 是每个参数的优化器状态占的字节数，混合精度 Adam 是 $K = 12$；每卡模型状态按字节算，1 GB 按 $10^9$ 字节算。每步通信量按每张卡收发的元素个数算，以 $\Psi$ 为单位，忽略 $(N-1)/N$；$A$ 是一个 optimizer step 里累积的 micro-batch 数。α-β 模型里 $\alpha$ 是每发一条消息的固定开销，$\beta$ 是每个元素的传输时间，本页的消息按元素数计；「集合通信与数据并行：通信原语、all-reduce 的算法与 DDP 的分桶」那一页的消息按字节数 $M$ 计，那里的 $\beta$ 是每字节的时间。分步图里 $W$、$\nabla W$ 是一层的参数分片和梯度分片；手撕题的代码里卡数写作 $n$（就是 $N$），$r$ 是卡的编号，$s$ 是 ring 的第几轮，$j$ 是分片的编号；`reshard_after_forward` 的整数 $k$ 是 forward 以后重新切到的小组的卡数；激活值那道题里 $O(\sqrt n)$ 的 $n$ 是层数。本页读的论文版本是 1710.03740 v3、1910.02054 v3（v1 已撤回，ZeRO-R 只在 v3 里）、1604.06174 v2、2006.15704 v1、2101.06840 v1、2104.07857 v1、2304.11277 v2、2306.10209 v1、2410.06511 v3；7.5B、64 卡的 1.88 GB 是 1910.02054 v3 的表 1，同一篇的图 1 和 §5.3 写的是 1.9 GB。

**每参数的字节数。** 混合精度训练里
```

`src/content/topics/distributed/zero-fsdp.mdx`，「推导」里「每步通信量」的条件：

原文：

```markdown
**每步通信量**（每张卡）。
```

改成：

```markdown
**每步通信量**（每张卡，不累积梯度）。
```

`src/content/topics/distributed/zero-fsdp.mdx`，「FSDP 的实现细节」里「限流」一条，写明论文的节和 `torch` 的版本：

原文：

```markdown
- **限流**：FSDP 有一个 rate limiter，限制同时在途的 all-gather 个数，FSDP1 的 `limit_all_gathers` 让 CPU 最多领先两个 all-gather，保证缓存分配器能跨 stream 复用显存块，避免 cudaMalloc retry；FSDP2 不用 `record_stream`，不再需要它。
```

改成：

```markdown
- **限流**：FSDP 有一个 rate limiter（2304.11277 v2 §3.4.2），限制同时在途的 all-gather 个数，`torch` 2.12.0 和 2.15.0 的 FSDP1 用 `limit_all_gathers=True`（默认）让 CPU 最多领先两个 all-gather，保证缓存分配器能跨 stream 复用显存块，避免 cudaMalloc retry；同两版的 `fully_shard` 文档说，FSDP2 不用 `record_stream`，不需要这样阻塞 CPU。
```

- [ ] **Step 4: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/zero-fsdp.spec.ts tests/e2e/samples.spec.ts tests/e2e/lora.spec.ts tests/e2e/optimizer-memory.spec.ts tests/e2e/rl-frameworks.spec.ts tests/e2e/collectives-ddp.spec.ts`
Expected：`138 page(s) built`；`323 passed`、`1 skipped`，0 failed（本页的 spec 是 `23 passed`、`1 skipped`）。

E2E 也要抓得住典型的错误。每次只做一处修改，`npm run build` 后跑 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/zero-fsdp.spec.ts`，看到失败后恢复（先 `cp` 到 `.superpowers/sdd/15a-logs/bak/`，看完 `cp` 回来，再 `cmp`）；最后一条改完恢复以后再 `npm run build` 一次。都改 `src/content/topics/distributed/zero-fsdp.mdx`：

1. `**记号。** $\Psi$ 是模型的参数个数` 改成 `**符号。** $\Psi$ 是模型的参数个数`（`src/content/topics/distributed/zero-fsdp.mdx`，「推导」的第一段不再以「记号。」开头）：`2 failed`
2. `那里的 $\beta$ 是每字节的时间` 改成 `那里的 $\beta$ 也是每个元素的时间`（`src/content/topics/distributed/zero-fsdp.mdx`，记号里两页的 β 说成一样）：`2 failed`
3. `$\beta$ 是每个元素的传输时间，本页的消息按元素数计` 改成 `$\beta$ 是每字节的传输时间，本页的消息按元素数计`（`src/content/topics/distributed/zero-fsdp.mdx`，本页的 β 说成每字节）：`2 failed`
4. `本模块的 $N$ 是数据并行的卡数（1910.02054 记作 $N_d$）` 改成 `本模块的 $N$ 是数据并行的卡数`（`src/content/topics/distributed/zero-fsdp.mdx`，记号不再说论文的写法）：`2 failed`
5. `、2304.11277 v2、2306.10209 v1、2410.06511 v3；` 改成 `、2304.11277 v1、2306.10209 v1、2410.06511 v3；`（`src/content/topics/distributed/zero-fsdp.mdx`，记号里 FSDP 论文的版本写错）：`2 failed`
6. `同一篇的图 1 和 §5.3 写的是 1.9 GB` 改成 `同一篇的图 1 和 §5.3 写的也是 1.88 GB`（`src/content/topics/distributed/zero-fsdp.mdx`，1.88 和 1.9 的出处说错）：`2 failed`
7. `    q: 对照本页「图示」一节，四个面板每多切一种状态` 改成 `    q: 四个面板每多切一种状态`（`src/content/topics/distributed/zero-fsdp.mdx`，对比题不再以「对照本页「图示」一节，」开头）：`2 failed`
8. `5.5Ψ（DDP 的 34%）、4Ψ（DDP 的 25%）；表里` 改成 `5.5Ψ（DDP 的 35%）、4Ψ（DDP 的 25%）；表里`（`src/content/topics/distributed/zero-fsdp.mdx`，答案读错 ZeRO-2 面板的比例）：`2 failed`
9. `16.6 GB、1.88 GB（1910.02054 v3 的表 1）` 改成 `16.6 GB、1.9 GB（1910.02054 v3 的表 1）`（`src/content/topics/distributed/zero-fsdp.mdx`，答案里 ZeRO-3 的数换成图 1 的）：`2 failed`
10. `第 2、4 步是这两次 all-gather，第 6 步是 reduce-scatter` 改成 `第 2、3 步是这两次 all-gather，第 6 步是 reduce-scatter`（`src/content/topics/distributed/zero-fsdp.mdx`，答案读错分步图）：`2 failed`
11. `那样 ZeRO-3 约 $(2A+1)\Psi$（本页算的）` 改成 `那样 ZeRO-3 约 $2A\Psi$（本页算的）`（`src/content/topics/distributed/zero-fsdp.mdx`，不通信地累积时漏了最后一次 reduce-scatter）：`2 failed`
12. `后两个数假设每个 micro-batch 都通信；` 改成 ``（`src/content/topics/distributed/zero-fsdp.mdx`，去掉 $3A\Psi$ 的条件）：`2 failed`
13. `- ZeRO-1 切优化器状态，ZeRO-2 再切梯度，不累积梯度时每步通信量` 改成 `- ZeRO-1 切优化器状态，ZeRO-2 再切梯度，每步通信量`（`src/content/topics/distributed/zero-fsdp.mdx`，keyPoint 去掉条件）：`2 failed`
14. `` `use_orig_params=False`（默认）时每个 FSDP 实例管的参数 `` 改成 `` `use_orig_params=True` 时每个 FSDP 实例管的参数 ``（`src/content/topics/distributed/zero-fsdp.mdx`，FSDP1 的限制说反）：`2 failed`
15. `（本页的读法，这几份文档都没有提到 LoRA）` 改成 `` （`torch` 的文档这样建议） ``（`src/content/topics/distributed/zero-fsdp.mdx`，把本页的读法写成文档的话）：`2 failed`
16. `2026 年的 2606.27153（11 位作者，只看了摘要）` 改成 `2026 年的 2606.27153（12 位作者，只看了摘要）`（`src/content/topics/distributed/zero-fsdp.mdx`，作者数写错）：`2 failed`
17. `端到端的每步快 1.48 到 3.01 倍` 改成 `端到端的每步快 1.48 到 3.10 倍`（`src/content/topics/distributed/zero-fsdp.mdx`，摘要的数抄错）：`2 failed`
18. `摘要说，它的 DMuon 作为即插即用的模块` 改成 `它的 DMuon 作为即插即用的模块`（`src/content/topics/distributed/zero-fsdp.mdx`，讲论文的一句没有「摘要说」）：`2 failed`
19. `摘要说，每个块都落在一个分片里时，` 改成 `摘要说，`（`src/content/topics/distributed/zero-fsdp.mdx`，Dobb 去掉条件）：`2 failed`
20. `` 同年的 2609.21594（17 位作者，只看了摘要）：摘要说，Muon 对整块矩阵的正交化和按参数切分冲突，它按切分的布局做分布式的 Muon。摘要说，在 `Atlas 900 A3 SuperPoD` 上，它平均每步的时间比 PyTorch FSDP2 少 29.7%。同年的 2610.39412（3 位作者，只看了摘要）：摘要说，它的 Dobb 用分块对角的特征基，在参数的分片里本地算更新。 `` 改成 `` 同年的 2610.39412（3 位作者，只看了摘要）：摘要说，它的 Dobb 用分块对角的特征基，在参数的分片里本地算更新。同年的 2609.21594（17 位作者，只看了摘要）：摘要说，Muon 对整块矩阵的正交化和按参数切分冲突，它按切分的布局做分布式的 Muon。摘要说，在 `Atlas 900 A3 SuperPoD` 上，它平均每步的时间比 PyTorch FSDP2 少 29.7%。 ``（`src/content/topics/distributed/zero-fsdp.mdx`，后两篇的顺序对调）：`2 failed`
21. `- **限流**：FSDP 有一个 rate limiter（2304.11277 v2 §3.4.2）` 改成 `- **限流**：FSDP 有一个 rate limiter（2304.11277 v2 §3.4.2，见 2606.27153）`（`src/content/topics/distributed/zero-fsdp.mdx`，窗口内的论文出现在正文；`papers` 里有它，构建照样过）：`4 failed`
22. `从 ZeRO-3 的 $3\Psi$ 降到 $0.75\Psi$，即 1/4（不算节点内的通信）` 改成 `从 ZeRO 的 $3\Psi$ 降到 $0.75\Psi$，即 1/4`（`src/content/topics/distributed/zero-fsdp.mdx`，ZeRO++ 的基准和口径都没了）：`2 failed`
23. `1910.02054 v3 的 ZeRO-R 专门处理激活值分片（在模型并行的卡之间切掉重复的激活值）` 改成 `1910.02054 v3 的 ZeRO-R 专门处理激活值分片（在数据并行的卡之间切掉重复的激活值）`（`src/content/topics/distributed/zero-fsdp.mdx`，ZeRO-R 切的卡说错）：`2 failed`
24. `FSDP 有一个 rate limiter（2304.11277 v2 §3.4.2）` 改成 `FSDP 有一个 rate limiter（2304.11277 v2 §3.4.1）`（`src/content/topics/distributed/zero-fsdp.mdx`，引错节）：`2 failed`
25. `见「Muon 与 MuonClip：Newton–Schulz 正交化」那一页。Shampoo` 改成 `见「Muon：Newton–Schulz 正交化」那一页。Shampoo`（`src/content/topics/distributed/zero-fsdp.mdx`，指针里的标题写错）：`2 failed`

- [ ] **Step 5: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  150 passed (150)`、`Tests  1506 passed (1506)`（和 Task 2 一样）；pytest `1424 passed`（和 Task 2 一样）；`138 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（没有这个 venv 就跳过）
Expected：`1424 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1878 passed`、`12 skipped`（`zero-fsdp.spec.ts` 多了 4 × 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 208、对比 119、计算 110、开放 119、手撕 90，共 646 题（和 Task 2 一样；`zero-comm-volume` 原来就是对比题）。

Run: `command grep -n "缩小\|少了*[ 0-9.]*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少\|乘以\|单作者\|省了*[ 0-9.]*倍\|慢了*[ 0-9.]*倍" src/content/topics/distributed/zero-fsdp.mdx tests/e2e/zero-fsdp.spec.ts`
Expected：没有输出（原来 `zero-ring-reduce-scatter` 里的一处「至少」在 Step 3 换掉了）。

本页按 id 引用的论文都在 `papers` 里，`papers` 里的每一篇正文都引到了，2026 年 6 月以后的 id 只出现在答案里：

```bash
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))))' src/content/topics/distributed/zero-fsdp.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' src/content/topics/distributed/zero-fsdp.mdx
```

Expected：`zero-fsdp.mdx [] []`，第二行 `[]`。

每句话最多一个全角冒号（原来 `reshard_after_forward` 那一句有两个，Step 3 改掉了）：

Run: `python3 .superpowers/sdd/10c-logs/colons.py src/content/topics/distributed/zero-fsdp.mdx`
Expected：没有输出。

- [ ] **Step 6: 量公式和代码块**

本任务没有加行间公式、代码块和表，加的行内公式是 $N_d$、$(N-1)/N$、$O(\sqrt n)$、$(A+1)\Psi$、$3A\Psi$、$(2A+1)\Psi$、$0.75\Psi$。起预览：`npx astro preview --port 4399 --host 127.0.0.1`（用 `lsof -nP -t -iTCP:4399 -sTCP:LISTEN` 找到监听的 PID，`ps -o command= -p <PID>` 确认是本仓库的 `astro preview`）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs distributed/zero-fsdp/ distributed/collectives-ddp/; done`
Expected：两种配色一样。本页 `tables=[{"cw":760,"nat":643,"slack":117}] displays=1 cut=0 minDisplaySlack=217 pageOverflow=0`（表和那一个式子都没改，和改以前一样），390 下 `pageOverflow=0 scrollingDisplays=1`，滚动的是原有的从 DDP 到 ZeRO-3 的那一行 `\underbrace`（多出 195px），本任务不动它；collectives-ddp 和 Task 2 以后一样（`displays=4 cut=0 minDisplaySlack=431`，390 下 `pageOverflow=0 scrollingDisplays=0`）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs distributed/zero-fsdp/ distributed/collectives-ddp/ distributed/`
Expected：1280 下本页是 `scrollingPre=[] scrollingAc=[{"i":0,"over":114}]`，和改以前一样（`zero_fsdp.py` 的 region 里一行 858px 的注释，本计划不改这个文件）；collectives-ddp 和模块页是 `scrollingPre=[] scrollingAc=[]`。390 下本页（235、452px）、collectives-ddp（380、323px）在自己的框里滚动，不算问题（D62）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/15a-logs/scripts/inlinew.mjs distributed/zero-fsdp/ distributed/collectives-ddp/`
Expected：390 下展开全部答案，两页都是 `overflowing=0`（本页最宽的行内式子 300px，框 320px）。

量完按 PID 停掉预览，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 7: 人工看一遍**

1280 和 390、亮色和暗色各看一遍：Compare 的四个面板、表和分步图和改之前一样（图注也没改）；「推导」一节第一段是「记号」，最后一句是九篇论文的版本；对比题的题干以「对照本页「图示」一节，」开头，「在图上看」一条读到的 16Ψ、7Ψ（DDP 的 44%）、5.5Ψ（DDP 的 34%）、4Ψ（DDP 的 25%）和 120 GB、31.4 GB、16.6 GB、1.88 GB 和图上的一样；`zero-fsdp2-vs-fsdp1` 的答案最后是「冻结的参数」一段和一个追问，三篇 2026 年的论文只在这个追问里；「直觉」里指向 LoRA、优化器状态、RL 训练框架的三句和改之前一字不差；本页缩写里多了 `INT8`、`INT4`（ZeRO++ 一条）。

- [ ] **Step 8: 提交**

```bash
git add src/content/topics/distributed/zero-fsdp.mdx tests/e2e/zero-fsdp.spec.ts
git commit -m "feat: zero-fsdp upgraded in place with the Compare, the stepper, the code, zero_fsdp.py, the six question ids and related unchanged: the derivation opens with a notation paragraph (Ψ the parameter count where optimizer-memory and params-flops write N, N the data-parallel cards as 1910.02054's N_d, K = 12 bytes for mixed-precision Adam, 1 GB as 10^9 bytes, communication in elements per card in units of Ψ ignoring (N-1)/N, A micro-batches per optimizer step, α per message and β per element where collectives-ddp counts messages in bytes M and its β is per byte, the stepper's W and ∇W, the 手撕 code's n, r, s and j, reshard_after_forward's integer k and the activation answer's n) ending with the versions of the nine papers (1910.02054 v3 since v1 is withdrawn and ZeRO-R is only in v3, its table 1's 1.88 GB where figure 1 and §5.3 say 1.9 GB); zero-comm-volume becomes a 对比 question read off the figure (16Ψ, 7Ψ, 5.5Ψ and 4Ψ at N = 4 as 44%, 34% and 25% of DDP, the table's 7.5B column at 64 cards, 2Ψ for DDP, ZeRO-1 and ZeRO-2 and 3Ψ for ZeRO-3 as §7.2.2's 1.5 times with the stepper's steps 2, 4 and 6, and under accumulation (A+1)Ψ and 3AΨ when every micro-batch communicates and (2A+1)Ψ, the page's own count, when FSDP accumulates full gradients locally as 2304.11277 v2 §3.3.4 allows); zero-fsdp2-vs-fsdp1 cites TorchTitan's 7% and 1.5% to 2410.06511 v3 appendix B.1 with the setting it does not state and the memory and throughput reasons apart, gives reshard_after_forward for torch 2.12.0 and 2.15.0 with None (the default) false for the root and true elsewhere, adds the frozen-parameter rules (FSDP1's all frozen or none with use_orig_params=False, fully_shard relaxing them, issue #114299 mixing them in one group without extra memory, LoRA's frozen base and adapters in one group as the page's reading, pointing to lora) and a 追问 on matrix optimizers under per-parameter sharding pointing to muon and shampoo-soap (2606.27153, 2609.21594 and 2610.39412 only there, each from its abstract, added to papers); keyPoint 2 and the derivation's per-step communication say without gradient accumulation, ZeRO++ is 2306.10209 v1's cross-node 3Ψ to 0.75Ψ against ZeRO-3 with INT8 weights, a second copy within the node and INT4 gradients, ZeRO-R partitions activations across the model-parallel cards (v3), the rate limiter is 2304.11277 v2 §3.4.2 with torch's limit_all_gathers=True and FSDP2 needing no record_stream, a sentence with two full-width colons loses one and 至少 becomes 不少于; four E2E tests pin the notation, every number group of the 对比 answer, the frozen-parameter and 追问 text and the window papers' places (25 E2E mutations killed) (Vitest 150 files / 1506, pytest 1424 on torch 2.12.0 and 2.15.0, 138 pages)"
```

---

### Task 4: tensor-parallel 知识点（表格、手撕题），分布式模块的第三页；rl-frameworks、zero-fsdp 指过来，collectives-ddp 列为相关

**推荐模型：** standard（解法、测试、页面、spec 照抄；glossary 一处、rl-frameworks 两处、它的 spec 三处、zero-fsdp 一处、collectives-ddp 和它的 spec 各一处、README 两处各按原文替换）

**Files:**
- Create: `solutions/distributed/tensor_parallel.py`、`solutions/distributed/test_tensor_parallel.py`、`src/content/topics/distributed/tensor-parallel.mdx`、`tests/e2e/tensor-parallel.spec.ts`
- Modify: `src/data/glossary.ts`（TP 一条加 `topic`，新的 SP 一条）、`src/content/topics/rl-gym/rl-frameworks.mdx`（`related`、第 42 行「为什么实际更慢。」一条的末尾）、`tests/e2e/rl-frameworks.spec.ts`（测试名、`related` 的断言、`back` 列表）、`src/content/topics/distributed/zero-fsdp.mdx`（zero-choose-70b 那道题「**TP + FSDP**」一条的末尾）、`src/content/topics/distributed/collectives-ddp.mdx`（`related`，Task 2 写的）、`tests/e2e/collectives-ddp.spec.ts`（`related` 的断言，Task 2 写的）、`README.md`（联动 key、解法清单）

**Interfaces:**
- Consumes：`Compare`（和 hyperparameter-transfer 一样只有表、没有 board；列的 `hl` 和 AnnotatedCode 的 `# @hl:<key>` 联动）；Task 2 的 collectives-ddp 页（标题「集合通信与数据并行：通信原语、all-reduce 的算法与 DDP 的分桶」、`related` 和它的 spec）；Task 3 改过的 zero-fsdp 页（zero-choose-70b 的「**TP + FSDP**」一条 Task 3 不动）；rl-frameworks 的 `related`、第 42 行和它的 spec；`src/data/glossary.ts` 的 TP 一条；reviewed 的 attention-variants、glu-ffn（只从本页链过去，不改它们）；14c 的解法里的 `_num`、`_js`（本任务的文件里照着写一份，不 import）。
- Produces：
  - `solutions/distributed/tensor_parallel.py`（NumPy 和 CPU 上的 `torch`，必做）：region 里的 `tp_mlp(x, a, b, t, comm)`（返回每张卡上的 $Z$）、`tp_mlp_backward(x, a, b, t, dz, comm)`（返回 `(dx, das, dbs)`）、`vocab_parallel_ce(logits, targets, comm)`（返回每张卡上每个位置的交叉熵）；region 外的 `Comm`（`calls` 是 `(kind, numel, op)` 的列表、`kinds()`）、`all_reduce(xs, comm, op='sum')`、`all_gather`、`reduce_scatter`、`ring_volume(calls, t)`、`gelu`、`gelu_grad`、`vocab_parallel_embedding(ids, tables, comm)`、`sp_mlp(x_seq, a, b, comm)`、`pad_vocab(v, t, per_gpu=128)`、`tp_comm_bytes(b, s, h, t, layers, nbytes=2, recompute=False)`（返回 `message`、`per_all_reduce`、`per_layer`、`total`）、`layer_activation_bytes(s, b, h, a, t=1, sp=False)`、`torch` 的 `_F`、`_G`、`_Gsp`、`_GspBar`、`WEIGHTS`、`COLUMN`、`ROW`、`make_weights(h, heads, seed=0)`、`shard_weights(w, t, heads)`、`dense_layer(x, w, heads)`、`tp_layer(x, shards, heads, comm, sp=False)` 和守卫。代码里挂的 key：`col`（`tp_mlp` 每张卡做 GeLU 的一行）、`comm`（`tp_mlp` 和 `tp_mlp_backward` 的两个 all-reduce）。
  - 页面 `distributed/tensor-parallel`：标题「张量并行与序列并行：Megatron 的列切、行切与 SP」，`order: 3`，6 道题 `tp-mlp-split`（概念）、`tp-operators`（概念）、`tp-calc`（计算）、`tp-compare`（对比）、`tp-degree`（开放）、`tp-handwrite`（手撕）；`related: [collectives-ddp, rl-frameworks]`（Task 6 再加 activation-recompute）。表除「切法」以外的四列「LayerNorm 的输入」「MLP 的中间激活」（`hl: 'col'`）「每层的通信」（`hl: 'comm'`）「每层的激活（字节）」（`key: true`），每卡每层的通信量写在图注里，三行「不切」「TP」「TP + SP」。
  - glossary 的 TP 一条指到本页，新的 SP 一条（Sequence Parallelism、序列并行）也指到本页。rl-frameworks 的 `related` 末尾加本页（共 5 个），第 42 行接一句指向本页；zero-fsdp 的「**TP + FSDP**」一条接一句指向本页（`related` 不动）；collectives-ddp 的 `related` 在 zero-fsdp 和 batch-size-noise-scale 之间加本页。首页卡片的数由本页的 spec 钉（Task 2 的 spec 没有钉，Task 6 再移到 activation-recompute 的 spec）。README 的联动 key 清单在 zero-fsdp 的 key 后面多了本页的一段，解法清单在 `distributed/zero_fsdp.py` 那一条后面多了 `distributed/tensor_parallel.py` 一条。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/distributed/test_tensor_parallel.py`：

```python
"""tensor_parallel.py 的测试：列表上模拟的集合通信和按 ring 算的通信量，列切 + 行切的 MLP（前向、反向）和不切的一样，
f 的反向要 all-reduce，词表并行的交叉熵和 `torch` 2.12.0 和 2.15.0 的 cross_entropy 一样，序列并行的 reduce-scatter + all-gather 等于 all-reduce、
通信量不变，一层的 f、g 前向、反向各 2 次（`torch` 的自动求导，float64），本页「图示」一节的表逐格对上，计算题和对比题里的数，守卫的两侧。
不起进程组：`torch` 的 ColwiseParallel、RowwiseParallel 怎样切 nn.Linear 的权重，用 inspect 读它们的源码。"""
import ast
import inspect
import math
import os
import re

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from tensor_parallel import (
    COLUMN,
    ROW,
    WEIGHTS,
    Comm,
    _js,
    all_gather,
    all_reduce,
    dense_layer,
    gelu,
    gelu_grad,
    layer_activation_bytes,
    make_weights,
    pad_vocab,
    reduce_scatter,
    ring_volume,
    shard_weights,
    sp_mlp,
    tp_comm_bytes,
    tp_layer,
    tp_mlp,
    tp_mlp_backward,
    vocab_parallel_ce,
    vocab_parallel_embedding,
)

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
MDX = os.path.join(ROOT, 'src', 'content', 'topics', 'distributed', 'tensor-parallel.mdx')
MiB, GiB = 2 ** 20, 2 ** 30


@pytest.fixture(autouse=True)
def _raise_on_float_errors():
    # 下溢不算错：交叉熵里 exp(很负的数) 本来就是 0
    with np.errstate(divide='raise', over='raise', invalid='raise'):
        yield


def _rng(seed=0):
    return np.random.default_rng(seed)


def _mlp_data(n=6, h=8, f=32, seed=0):
    r = _rng(seed)
    return r.standard_normal((n, h)), r.standard_normal((h, f)) / math.sqrt(h), r.standard_normal((f, h)) / math.sqrt(f)


def _dense(x, a, b):
    return gelu(x @ a) @ b


def test_collectives_on_lists_of_arrays():
    r = _rng(1)
    xs = [r.standard_normal((4, 3)) for _ in range(4)]
    keep = [x.copy() for x in xs]
    comm = Comm()
    s = all_reduce(xs, comm)
    m = all_reduce(xs, comm, op='max')
    for out in s:
        assert np.array_equal(out, np.sum(np.stack(keep), axis=0))
    for out in m:
        assert np.array_equal(out, np.max(np.stack(keep), axis=0))
    s[0][0, 0] = 99.0  # 每张卡一份自己的拷贝
    assert s[1][0, 0] != 99.0
    g = all_gather(xs, comm)
    rs = reduce_scatter(xs, comm)
    for out in g:
        assert np.array_equal(out, np.concatenate(keep, axis=0))
    for i, out in enumerate(rs):
        assert np.array_equal(out, np.sum(np.stack(keep), axis=0)[i:i + 1])
    # reduce-scatter 再 all-gather 就是 all-reduce（ring all-reduce 正是这两步）
    for a, b in zip(all_gather(reduce_scatter(xs, comm), comm), all_reduce(xs, comm)):
        assert np.array_equal(a, b)
    assert comm.calls[:4] == [('all_reduce', 12, 'sum'), ('all_reduce', 12, 'max'), ('all_gather', 12, None), ('reduce_scatter', 12, None)]
    assert all(np.array_equal(x, k) for x, k in zip(xs, keep))


def test_ring_volume_per_gpu():
    calls = [('all_reduce', 80, 'sum'), ('all_gather', 10, None), ('reduce_scatter', 80, None)]
    # all-reduce 2(t − 1)/t·n，all-gather 每张卡的 n 发给另外 t − 1 张，reduce-scatter (t − 1)/t·n
    assert ring_volume(calls, 8) == 2 * 7 / 8 * 80 + 7 * 10 + 7 / 8 * 80 == 280
    assert ring_volume(calls, 1) == 0
    # reduce-scatter 和 all-gather 合起来正好是一次 all-reduce
    assert ring_volume([('reduce_scatter', 64, None), ('all_gather', 8, None)], 8) == ring_volume([('all_reduce', 64, 'sum')], 8) == 112


@pytest.mark.parametrize('t', [1, 2, 4, 8])
def test_tp_mlp_matches_the_unsplit_mlp_with_one_all_reduce(t):
    x, a, b = _mlp_data()
    keep = [x.copy(), a.copy(), b.copy()]
    comm = Comm()
    out = tp_mlp(x, a, b, t, comm)
    assert len(out) == t
    for z in out:
        # 和不切的只差浮点加法的次序；容差 10⁻¹⁴，两个 Python 上实测最多 4.4 × 10⁻¹⁶
        np.testing.assert_allclose(z, _dense(x, a, b), rtol=0, atol=1e-14)
    assert comm.calls == [('all_reduce', 6 * 8, 'sum')]
    assert all(np.array_equal(u, k) for u, k in zip((x, a, b), keep))


def test_splitting_a_by_rows_would_need_a_sync_before_gelu():
    # 1909.08053 v4 式 (2)：A 按行切时每张卡得到 X_i A_i，GeLU(X1A1 + X2A2) ≠ GeLU(X1A1) + GeLU(X2A2)
    x, a, _ = _mlp_data()
    x1, x2 = np.split(x, 2, axis=1)
    a1, a2 = np.split(a, 2, axis=0)
    assert np.allclose(x1 @ a1 + x2 @ a2, x @ a, rtol=0, atol=1e-14)  # 实测最多 4.4 × 10⁻¹⁶
    assert np.max(np.abs(gelu(x1 @ a1) + gelu(x2 @ a2) - gelu(x @ a))) > 0.1  # 实测 0.80
    # 按列切就不用同步：[GeLU(XA1), GeLU(XA2)] 拼起来就是 GeLU(XA)（式 (3)）
    c1, c2 = np.split(a, 2, axis=1)
    assert np.array_equal(np.concatenate([gelu(x @ c1), gelu(x @ c2)], axis=1), gelu(x @ a))


def test_gelu_is_torch_tanh_gelu_and_its_derivative_is_autograd():
    x = np.linspace(-6, 6, 241)
    xt = torch.tensor(x, requires_grad=True)
    y = F.gelu(xt, approximate='tanh')
    y.sum().backward()
    # 同一个式子，只差浮点的次序；容差 10⁻¹⁴，两个 Python 上实测最多 8.9 × 10⁻¹⁶（值）和 2.9 × 10⁻¹⁵（导数）
    np.testing.assert_allclose(gelu(x), y.detach().numpy(), rtol=0, atol=1e-14)
    np.testing.assert_allclose(gelu_grad(x), xt.grad.numpy(), rtol=0, atol=1e-14)


@pytest.mark.parametrize('t', [1, 2, 4, 8])
def test_tp_mlp_backward_is_autograd_and_dx_needs_the_all_reduce(t):
    x, a, b = _mlp_data(seed=2)
    dz = _rng(3).standard_normal(x.shape)
    xt, at, bt = (torch.tensor(u, requires_grad=True) for u in (x, a, b))
    (F.gelu(xt @ at, approximate='tanh') @ bt * torch.tensor(dz)).sum().backward()
    comm = Comm()
    dx, das, dbs = tp_mlp_backward(x, a, b, t, dz, comm)
    # 和不切的自动求导只差浮点加法的次序；容差 10⁻¹³，两个 Python 上实测最多 1.3 × 10⁻¹⁵
    np.testing.assert_allclose(dx, xt.grad.numpy(), rtol=0, atol=1e-13)
    np.testing.assert_allclose(np.concatenate(das, axis=1), at.grad.numpy(), rtol=0, atol=1e-13)
    np.testing.assert_allclose(np.concatenate(dbs, axis=0), bt.grad.numpy(), rtol=0, atol=1e-13)
    assert [d.shape for d in das] == [(8, 32 // t)] * t and [d.shape for d in dbs] == [(32 // t, 8)] * t
    assert comm.calls == [('all_reduce', 6 * 8, 'sum')]
    if t > 1:
        # 只看一张卡的部分和不够：少了 f 的反向那次 all-reduce，dX 就错了
        u0 = x @ np.split(a, t, axis=1)[0]
        only0 = ((dz @ np.split(b, t, axis=0)[0].T) * gelu_grad(u0)) @ np.split(a, t, axis=1)[0].T
        assert np.max(np.abs(only0 - dx)) > 0.1  # 实测最小的是 1.3


def test_a_fused_gate_up_matrix_needs_gate_i_and_up_i_on_rank_i():
    # SwiGLU：gate 和 up 拼成一个 h × 2f 的矩阵 [G | U]。直接按列切成 t 段，前一半的卡只拿到 gate、后一半只拿到 up；
    # 第 i 张卡要拿 G 的第 i 组列和 U 的第 i 组列，才能在本卡上算 silu(XG_i) ⊙ XU_i（本页推的）
    r = _rng(7)
    x, g, u, w = r.standard_normal((6, 8)), r.standard_normal((8, 32)), r.standard_normal((8, 32)), r.standard_normal((32, 8))
    silu = lambda z: z / (1 + np.exp(-z))
    ref = (silu(x @ g) * (x @ u)) @ w
    t = 4
    fused = np.concatenate([g, u], axis=1)
    good = [np.concatenate([g_i, u_i], axis=1) for g_i, u_i in zip(np.split(g, t, axis=1), np.split(u, t, axis=1))]
    for shards, ok in ((good, True), (np.split(fused, t, axis=1), False)):
        parts = []
        for i, f_i in enumerate(shards):
            gate, up = np.split(x @ f_i, 2, axis=1)
            parts.append((silu(gate) * up) @ np.split(w, t, axis=0)[i])
        err = np.max(np.abs(sum(parts) - ref))
        # 对的切法只差浮点的次序（两个 Python 上实测 1.4 × 10⁻¹⁴），直接切开的差得很远（实测 110）
        assert (err < 1e-13) if ok else (err > 1.0)


def _ce_data(t, n=10, v_per=6, seed=4):
    r = _rng(seed)
    full = r.standard_normal((n, t * v_per)) * 3
    full[:, 0] += 1000.0  # 很大的 logit：不减最大值就会溢出
    # 目标落在每一段的第一个和最后一个词上，再加几个随机的
    edges = [i * v_per for i in range(t)] + [i * v_per + v_per - 1 for i in range(t)]
    targets = np.array((edges + list(r.integers(0, t * v_per, n)))[:n], dtype=np.int64)
    return full, targets


@pytest.mark.parametrize('t', [1, 2, 3, 4])
def test_vocab_parallel_ce_is_torch_cross_entropy_with_three_small_all_reduces(t):
    full, targets = _ce_data(t)
    # 每一段词表的最大值不一样：用自己那一段的最大值就对不上
    shards = np.split(full, t, axis=1)
    if t > 1:
        assert len({float(s.max()) for s in shards}) == t
    keep = [s.copy() for s in shards] + [targets.copy()]
    comm = Comm()
    out = vocab_parallel_ce(shards, targets, comm)
    ref = F.cross_entropy(torch.tensor(full), torch.tensor(targets), reduction='none').numpy()
    assert len(out) == t
    for loss in out:
        # 和 torch 只差浮点的次序；容差 10⁻¹³，两个 Python 上实测是 0（有一列加了 1000）
        np.testing.assert_allclose(loss, ref, rtol=0, atol=1e-13)
    # 三次 all-reduce，每次 n 个数（Megatron-LM 的 _VocabParallelCrossEntropy：最大值、目标的 logit、指数和）
    assert comm.calls == [('all_reduce', 10, 'max'), ('all_reduce', 10, 'sum'), ('all_reduce', 10, 'sum')]
    assert all(np.array_equal(s, k) for s, k in zip(shards + [targets], keep))


@pytest.mark.parametrize('t', [1, 2, 4])
def test_vocab_parallel_embedding_is_a_lookup_with_one_all_reduce(t):
    r = _rng(8)
    table = r.standard_normal((4 * t, 5))
    # 每一段词表的第一个和最后一个词，加上几个随机的
    ids = np.array([0, 4 * t - 1] + [4 * i for i in range(t)] + [4 * i + 3 for i in range(t)] + list(r.integers(0, 4 * t, 3)), dtype=np.int64)
    keep = table.copy()
    comm = Comm()
    out = vocab_parallel_embedding(ids, np.split(table, t, axis=0), comm)
    for e in out:
        assert np.array_equal(e, table[ids])  # 每个位置只有一张卡不是 0，加起来没有舍入
    assert comm.calls == [('all_reduce', ids.size * 5, 'sum')]
    assert np.array_equal(table, keep)


def test_vocab_parallel_ce_never_moves_the_logits():
    full, targets = _ce_data(8, n=4, v_per=16)
    comm = Comm()
    vocab_parallel_ce(np.split(full, 8, axis=1), targets, comm)
    # 收集 logits 要 n × V = 512 个数，这里每次只有 n = 4 个
    assert max(n for _, n, _ in comm.calls) == 4 and full.size == 512


@pytest.mark.parametrize('t', [1, 2, 4])
def test_sp_mlp_gives_the_sequence_shards_of_the_unsplit_mlp_with_the_same_volume(t):
    x, a, b = _mlp_data(n=8, seed=5)
    comm = Comm()
    out = sp_mlp(np.split(x, t, axis=0), a, b, comm)
    for z, ref in zip(out, np.split(_dense(x, a, b), t, axis=0)):
        np.testing.assert_allclose(z, ref, rtol=0, atol=1e-14)  # 两个 Python 上实测最多 3.3 × 10⁻¹⁶
    assert comm.kinds() == ['all_gather', 'reduce_scatter']
    tp = Comm()
    tp_mlp(x, a, b, t, tp)
    # 序列并行把一次 all-reduce 换成 all-gather 和 reduce-scatter：按 ring 算每张卡发的一样多
    assert ring_volume(comm.calls, t) == ring_volume(tp.calls, t) == 2 * (t - 1) / t * 8 * 8


def _layer_case(t, sp, s=8, h=16, heads=4, seed=0):
    w = make_weights(h, heads, seed)
    x = torch.tensor(_rng(seed + 10).standard_normal((s, h)), requires_grad=True)
    ref = dense_layer(x, w, heads)
    gy = torch.tensor(_rng(seed + 20).standard_normal((s, h)))
    (ref * gy).sum().backward()
    shards = shard_weights(w, t, heads)
    x2 = x.detach().clone().requires_grad_()
    comm = Comm()
    if sp:
        xs = [c.detach().clone().requires_grad_() for c in torch.chunk(x2.detach(), t, dim=0)]
        outs = tp_layer(xs, shards, heads, comm, sp=True)
        y = torch.cat(outs, dim=0)
        fwd = list(comm.calls)
        (y * gy).sum().backward()
        dx = torch.cat([c.grad for c in xs], dim=0)
    else:
        y = tp_layer(x2, shards, heads, comm)
        fwd = list(comm.calls)
        (y * gy).sum().backward()
        dx = x2.grad
    return x, w, ref, shards, y, dx, fwd, comm.calls[len(fwd):]


@pytest.mark.parametrize('t', [1, 2, 4])
@pytest.mark.parametrize('sp', [False, True])
def test_a_layer_split_by_heads_and_columns_matches_the_unsplit_layer(t, sp):
    x, w, ref, shards, y, dx, _, _ = _layer_case(t, sp)
    # float64，和不切的只差浮点的次序；容差 10⁻¹³，两个 Python 上实测最多 5.3 × 10⁻¹⁵（输出、dX 和权重的梯度）
    torch.testing.assert_close(y, ref, rtol=0, atol=1e-13)
    torch.testing.assert_close(dx, x.grad, rtol=0, atol=1e-13)
    for k in WEIGHTS:
        # 每张卡的权重梯度拼起来就是不切的梯度：Q、K、V 和 A 按列拼，输出投影和 B 按行拼
        got = torch.cat([p[k].grad for p in shards], dim=1 if k in COLUMN else 0)
        torch.testing.assert_close(got, w[k].grad, rtol=0, atol=1e-13)
    assert set(COLUMN) | set(ROW) == set(WEIGHTS) and not set(COLUMN) & set(ROW)


@pytest.mark.parametrize('t', [2, 4])
def test_f_and_g_two_all_reduces_forward_and_two_backward_and_sp_the_same_volume(t):
    *_, fwd, bwd = _layer_case(t, sp=False)
    sh = 8 * 16
    # 1909.08053 v4 图 4：一层前向 2 次（两个 g）、反向 2 次（两个 f）all-reduce，每次 s·b·h 个数（这里 b = 1）
    assert fwd == [('all_reduce', sh, 'sum')] * 2 and bwd == [('all_reduce', sh, 'sum')] * 2
    *_, fwd_sp, bwd_sp = _layer_case(t, sp=True)
    # 2205.05198 v1：序列并行时是 4 次 all-gather 和 4 次 reduce-scatter，前向是 g_sp、g_sp_bar 各 2 次，反向倒过来
    assert [c[0] for c in fwd_sp] == ['all_gather', 'reduce_scatter'] * 2
    assert [c[0] for c in bwd_sp] == ['all_gather', 'reduce_scatter'] * 2
    # 每层每张卡的通信量（ring）：两种都是 8bsh(t − 1)/t（2104.04473 v5 §3.2；序列并行不多也不少）
    assert ring_volume(fwd + bwd, t) == ring_volume(fwd_sp + bwd_sp, t) == 8 * sh * (t - 1) / t


def _compare_rows():
    """读本页 mdx 里 <Compare> 的三行，cells 是 JS 的单引号字符串（\\\\ 是一个反斜杠），和 Python 的字面量写法一样"""
    rows = {}
    with open(MDX, encoding='utf-8') as f:
        for m in re.finditer(r"\{ name: '([^']+)', cells: (\[.*?\]) \}", f.read()):
            rows[m.group(1)] = ast.literal_eval(m.group(2))
    return rows


ACT = {
    '$sbh(34 + \\tfrac{5as}{h})$': lambda s, b, h, a, t: s * b * h * (34 + 5 * a * s / h),
    '$sbh(10 + \\tfrac{24}{t} + \\tfrac{5as}{ht})$': lambda s, b, h, a, t: s * b * h * (10 + 24 / t + 5 * a * s / (h * t)),
    '$\\tfrac{sbh}{t}(34 + \\tfrac{5as}{h})$': lambda s, b, h, a, t: s * b * h * (34 + 5 * a * s / h) / t,
}


def test_the_compare_cells_are_the_simulation_and_the_formulas():
    rows = _compare_rows()
    assert list(rows) == ['不切', 'TP', 'TP + SP']
    assert [c[0] for c in rows.values()] == ['$s\\times b\\times h$', '$s\\times b\\times h$', '$\\tfrac{s}{t}\\times b\\times h$']
    assert [c[1] for c in rows.values()] == ['$s\\times b\\times 4h$', '$s\\times b\\times \\tfrac{4h}{t}$', '$s\\times b\\times \\tfrac{4h}{t}$']
    assert [c[2] for c in rows.values()] == ['无', '4 次 all-reduce', '4 次 all-gather、4 次 reduce-scatter']
    assert [c[3] for c in rows.values()] == list(ACT)
    # 形状：模拟里每张卡上 LayerNorm 的输入和 FC1 的输出（b = 1）
    s, h, t = 8, 16, 4
    x, a, b = _mlp_data(n=s, h=h, f=4 * h, seed=6)
    assert np.split(x, t, axis=0)[0].shape == (s // t, h)
    assert (x @ np.split(a, t, axis=1)[0]).shape == (s, 4 * h // t)
    # 通信：前向、反向各 2 次，一层共 4 次；序列并行共 4 次 all-gather、4 次 reduce-scatter；
    # 图注的通信量 8bsh(t − 1)/t 两种都一样（上面的测试逐次核对过）
    *_, fwd, bwd = _layer_case(t, sp=False)
    assert len(fwd) == len(bwd) == 2
    assert [c[0] for c in fwd + bwd] == ['all_reduce'] * 4
    *_, fwd_sp, bwd_sp = _layer_case(t, sp=True)
    calls = [c[0] for c in fwd_sp + bwd_sp]
    assert (calls.count('all_gather'), calls.count('reduce_scatter'), len(calls)) == (4, 4, 8)
    # 激活：和 layer_activation_bytes 一样，t = 1 时三格一样
    for shape in ((2048, 1, 12288, 96), (4096, 2, 8192, 64), (512, 4, 1024, 16)):
        for tt in (1, 2, 8):
            got = [f(*shape, tt) for f in ACT.values()]
            want = [layer_activation_bytes(*shape), layer_activation_bytes(*shape, t=tt), layer_activation_bytes(*shape, t=tt, sp=True)]
            assert all(math.isclose(g, w_, rel_tol=1e-15) for g, w_ in zip(got, want)), (shape, tt)
            if tt == 1:
                assert len({round(g) for g in got}) == 1


def test_activation_bytes_for_the_gpt3_shape_in_the_compare_answer():
    # 175B 的形状：s = 2048、b = 1、h = 12288、a = 96，t = 8；5as/h = 80
    shape = (2048, 1, 12288, 96)
    assert 5 * 96 * 2048 / 12288 == 80
    full, tp, sp = layer_activation_bytes(*shape), layer_activation_bytes(*shape, t=8), layer_activation_bytes(*shape, t=8, sp=True)
    assert (full, tp, sp) == (114 * 2048 * 12288, 23 * 2048 * 12288, 14.25 * 2048 * 12288)
    assert [f'{v / 1e9:.3g}' for v in (full, tp, sp)] == ['2.87', '0.579', '0.359']
    # TP 去掉的 24sbh 和 5as²b 都除以 t，剩下 10sbh 不除；加上序列并行，10sbh 也除以 t
    assert tp - sp == 10 * 2048 * 12288 * (1 - 1 / 8)


def test_the_calc_answer():
    r = tp_comm_bytes(1, 4096, 8192, 8, 80)
    # bsh = 2²⁵ 个元素，BF16 是 64 MiB；ring 每张卡每次发 2·7/8 倍，112 MiB；每层 4 次，448 MiB；80 层 35 GiB
    assert 1 * 4096 * 8192 == 2 ** 25
    assert (r['message'], r['per_all_reduce'], r['per_layer'], r['total']) == (64 * MiB, 112 * MiB, 448 * MiB, 35 * GiB)
    # 2104.04473 v5 §3.2 的 8bsh(t − 1)/t 个元素，乘 2 字节
    assert r['per_layer'] == 8 * 2 ** 25 * 7 / 8 * 2
    rr = tp_comm_bytes(1, 4096, 8192, 8, 80, recompute=True)
    assert (rr['per_layer'], rr['total']) == (672 * MiB, 52.5 * GiB)
    # 按题目给的示意带宽：NVLink 每张卡 300 GB/s、跨节点每张卡 25 GB/s
    assert f'{35 * GiB / 300e9:.3g}' == '0.125' and f'{35 * GiB / 25e9:.3g}' == '1.5'
    assert round(35 * GiB / 25e9, 3) == 1.503
    # 计算：每层前向加反向 72bsh²(1 + s/6h) FLOPs（2205.05198 v1 式 (7)，不算词表那一项），每张卡 1/t
    flops = 72 * 4096 * 8192 ** 2 * (1 + 4096 / (6 * 8192)) / 8 * 80
    assert f'{flops:.4g}' == '2.144e+14' and f'{flops / 400e12:.3g}' == '0.536'
    # 通信和计算的时间：NVLink 上约是计算的 0.234，跨节点约 2.80 倍
    assert f'{35 * GiB / 300e9 / (flops / 400e12):.3g}' == '0.234' and f'{35 * GiB / 25e9 / (flops / 400e12):.3g}' == '2.8'
    # 通信（个元素）和计算（FLOPs）之比 8bsh(t − 1)/t ÷ (72bsh²(1 + s/6h)/t) = (t − 1)/(9h(1 + s/6h))
    for b, s, h, t in ((1, 4096, 8192, 8), (2, 2048, 12288, 4), (4, 1024, 4096, 2)):
        comm = 8 * b * s * h * (t - 1) / t
        comp = 72 * b * s * h ** 2 * (1 + s / (6 * h)) / t
        assert math.isclose(comm / comp, (t - 1) / (9 * h * (1 + s / (6 * h))), rel_tol=1e-14)
    # t = 1 时不通信
    assert tp_comm_bytes(1, 4096, 8192, 1, 80)['total'] == 0


def test_vocab_padding():
    # 1909.08053 v4 §5.1：每张卡上的词表是 128 的倍数，到 8 路就是 1024 的倍数，50,257 补到 51,200，每张卡 6,400
    assert pad_vocab(50257, 8) == 51200 and 51200 // 8 == 6400 == 50 * 128
    assert pad_vocab(51200, 8) == 51200 and pad_vocab(1, 1) == 128 and pad_vocab(129, 1, per_gpu=1) == 129
    assert pad_vocab(50257, 1) == 50304


def test_torch_shards_nn_linear_like_the_page():
    # 不起进程组，只读源码（inspect）：`torch` 2.12.0 和 2.15.0 的 ColwiseParallel 把 nn.Linear 的权重切成 Shard(0)，RowwiseParallel 切成 Shard(1)
    from torch.distributed.tensor.parallel import style

    assert '[Shard(0)]' in inspect.getsource(style.ColwiseParallel._partition_linear_fn)
    assert '[Shard(1)],' in inspect.getsource(style.RowwiseParallel._partition_linear_fn)
    # nn.Linear 的权重是 out × in，Y = XWᵀ；第 0 维切开就是按列切本页的 A = Wᵀ，第 1 维切开就是按行切 B
    _, a, b = _mlp_data()
    fc1, fc2 = torch.nn.Linear(8, 32, bias=False, dtype=torch.float64), torch.nn.Linear(32, 8, bias=False, dtype=torch.float64)
    with torch.no_grad():
        fc1.weight.copy_(torch.tensor(a.T))
        fc2.weight.copy_(torch.tensor(b.T))
    for w_i, a_i in zip(torch.chunk(fc1.weight, 4, dim=0), np.split(a, 4, axis=1)):
        assert np.array_equal(w_i.detach().numpy().T, a_i)
    for w_i, b_i in zip(torch.chunk(fc2.weight, 4, dim=1), np.split(b, 4, axis=0)):
        assert np.array_equal(w_i.detach().numpy().T, b_i)


BAD_INT = (0, -1, 2.5, float('nan'), float('inf'), True, np.True_, '2', None)


def test_js_prints_numbers_like_javascript():
    # 错误信息里的数照 JavaScript 的 String(x) 打印，和本站别的解法一样
    cases = [(0, '0'), (-1, '-1'), (2.0, '2'), (2.5, '2.5'), (123.0, '123'), (0.001, '0.001'), (1e-7, '1e-7'), (-2.5e-7, '-2.5e-7'),
             (1e21, '1e+21'), (1.5e300, '1.5e+300'), (float('nan'), 'NaN'), (float('inf'), 'Infinity'), (float('-inf'), '-Infinity'),
             (np.float64(0.1), '0.1'), (True, 'True'), ('2', "'2'"), (None, 'None')]
    assert [_js(v) for v, _ in cases] == [w for _, w in cases]


def test_guards():
    x, a, b = _mlp_data()
    for bad in BAD_INT:
        shown = re.escape(_js(bad))
        for name, call in (
            ('t', lambda v: tp_mlp(x, a, b, v, Comm())),
            ('t', lambda v: tp_mlp_backward(x, a, b, v, x, Comm())),
            ('t', lambda v: ring_volume([], v)),
            ('t', lambda v: shard_weights(make_weights(8, 2), v, 2)),
            ('v', lambda v: pad_vocab(v, 8)),
            ('t', lambda v: pad_vocab(10, v)),
            ('per_gpu', lambda v: pad_vocab(10, 8, v)),
            ('b', lambda v: tp_comm_bytes(v, 1, 1, 1, 1)),
            ('s', lambda v: tp_comm_bytes(1, v, 1, 1, 1)),
            ('h', lambda v: tp_comm_bytes(1, 1, v, 1, 1)),
            ('t', lambda v: tp_comm_bytes(1, 1, 1, v, 1)),
            ('layers', lambda v: tp_comm_bytes(1, 1, 1, 1, v)),
            ('nbytes', lambda v: tp_comm_bytes(1, 1, 1, 1, 1, v)),
            ('s', lambda v: layer_activation_bytes(v, 1, 1, 1)),
            ('b', lambda v: layer_activation_bytes(1, v, 1, 1)),
            ('h', lambda v: layer_activation_bytes(1, 1, v, 1)),
            ('a', lambda v: layer_activation_bytes(1, 1, 1, v)),
            ('t', lambda v: layer_activation_bytes(1, 1, 1, 1, v)),
            ('h', lambda v: make_weights(v, 1)),
            ('heads', lambda v: make_weights(8, v)),
        ):
            with pytest.raises(ValueError, match=rf'^{name} must be an integer of at least 1, got {shown}$'):
                call(bad)
    with pytest.raises(ValueError, match=r'^the MLP width 32 must be divisible by t = 3$'):
        tp_mlp(x, a, b, 3, Comm())
    for bad_x in (x[0], x.astype(np.float64) * np.nan, [list(r) for r in x]):
        with pytest.raises(ValueError, match=r'^x must be a 2-D array of finite numbers \(tokens × h\)$'):
            tp_mlp(bad_x, a, b, 2, Comm())
    for aa, bb in ((a.T, b), (a, b.T), (a[:4], b), (a[:, :16], b), (list(a), b), (a, list(b)), (a[None], b)):
        with pytest.raises(ValueError, match=r'^a must be h × f and b f × h with h = 8, got a '):
            tp_mlp(x, aa, bb, 2, Comm())
    for dz in (x[:3], x * np.inf, list(x)):
        with pytest.raises(ValueError, match=r'^dz must be a finite array shaped like x \(6, 8\)$'):
            tp_mlp_backward(x, a, b, 2, dz, Comm())
    for bad in ([], (), None, x, [x, 'y']):
        with pytest.raises(ValueError, match=r'^needs a non-empty list of arrays, one per GPU$'):
            all_reduce(bad, Comm())
    for bad in ([x, x[:3]], [x, x * np.nan]):
        with pytest.raises(ValueError, match=r'^every GPU must hold a finite array of the same shape$'):
            all_gather(bad, Comm())
    for bad in ('mean', 'SUM', None, 0):
        with pytest.raises(ValueError, match=rf"^op is 'sum' or 'max', got {re.escape(repr(bad))}$"):
            all_reduce([x], Comm(), op=bad)
    with pytest.raises(ValueError, match=r'^the first axis \(6\) must be divisible by t = 4$'):
        reduce_scatter([x] * 4, Comm())
    # 序列并行的 MLP：all-gather 先查每张卡上的那一段，拼起来再查 MLP 的形状和宽度
    with pytest.raises(ValueError, match=r'^every GPU must hold a finite array of the same shape$'):
        sp_mlp([x[:4], x[4:]], a, b, Comm())
    with pytest.raises(ValueError, match=r'^a must be h × f and b f × h with h = 8, got a \(32, 8\) and b \(32, 8\)$'):
        sp_mlp(np.split(x, 2, axis=0), a.T, b, Comm())
    with pytest.raises(ValueError, match=r'^the MLP width 32 must be divisible by t = 3$'):
        sp_mlp(np.split(x, 3, axis=0), a, b, Comm())
    full, targets = _ce_data(2)
    shards = np.split(full, 2, axis=1)
    with pytest.raises(ValueError, match=r'^each GPU holds an n × V/t array of logits$'):
        vocab_parallel_ce([s[0] for s in shards], targets, Comm())
    for bad_t in (targets[:-1], np.append(targets, 0), targets.astype(np.float64), targets + 12, targets - 13, list(targets), targets[:, None]):
        with pytest.raises(ValueError, match=r'^targets must be 10 integers in \[0, 12\)$'):
            vocab_parallel_ce(shards, bad_t, Comm())
    table = np.zeros((12, 3))
    with pytest.raises(ValueError, match=r'^each GPU holds a V/t × h slice of the embedding table$'):
        vocab_parallel_embedding(np.array([0]), [table[:, 0], table[:, 1]], Comm())
    for bad_ids in (np.array([24]), np.array([-1]), np.array([0.0]), np.array([[0]]), [0, 1]):
        with pytest.raises(ValueError, match=r'^ids must be a 1-D array of integers in \[0, 24\)$'):
            vocab_parallel_embedding(bad_ids, [table, table], Comm())
    with pytest.raises(ValueError, match=r'^needs a non-empty list of arrays, one per GPU$'):
        vocab_parallel_embedding(np.array([0]), [], Comm())
    with pytest.raises(ValueError, match=r'^h = 10 must be divisible by the 4 heads$'):
        make_weights(10, 4)
    with pytest.raises(ValueError, match=r'^the 4 heads must be divisible by t = 3$'):
        shard_weights(make_weights(12, 4), 3, 4)
    # 接受的一侧：t = 1、NumPy 的整数和 2.0 这样的整数值、边上的目标 0 和 V − 1
    assert len(tp_mlp(x, a, b, np.int64(2), Comm())) == 2 and len(tp_mlp(x, a, b, 1.0, Comm())) == 1
    edge = np.array([0, 11] * 5, dtype=np.int64)
    np.testing.assert_allclose(vocab_parallel_ce(shards, edge, Comm())[0],
                               F.cross_entropy(torch.tensor(full), torch.tensor(edge), reduction='none').numpy(), rtol=0, atol=1e-13)
    assert pad_vocab(np.int64(50257), 8.0) == 51200 and tp_comm_bytes(1, 1, 1, 2, 1)['total'] == 8
    assert layer_activation_bytes(np.int64(2), 1, 1, 1) == 2 * (34 + 10) and ring_volume([('all_reduce', 4, 'sum')], np.int64(2)) == 4
    assert len(shard_weights(make_weights(np.int64(8), 2.0), 2, 2)) == 2
```

- [ ] **Step 2: 跑 pytest，确认失败**

Run: `npm run test:py -- solutions/distributed/test_tensor_parallel.py`
Expected：收集时报 `ModuleNotFoundError: No module named 'tensor_parallel'`（`1 error`）。

- [ ] **Step 3: 解法**

新建 `solutions/distributed/tensor_parallel.py`：

```python
"""张量并行（tensor-parallel 的解法）：Megatron 的列切 + 行切的 MLP、按 head 切的 attention、序列并行和词表并行的交叉熵，NumPy 和 CPU 上的 `torch`。

t 张卡用一个长度为 t 的列表模拟，第 i 个元素是第 i 张卡上的数组；集合通信（all-reduce、all-gather、reduce-scatter）在列表上做，
Comm 记下每一次调用和每张卡上的元素数，ring_volume 按 ring 算每张卡发出的元素数。不起进程组、不开 socket。
算子的名字照 1909.08053 v4：f 的前向是恒等、反向 all-reduce，g 的前向 all-reduce、反向是恒等。序列并行照 2205.05198 v1 的 g 和 ḡ
（g 的前向 all-gather、反向 reduce-scatter，ḡ 反过来），本文件记作 g_sp 和 g_sp_bar，免得和上面的 g 混。
tp_mlp、tp_mlp_backward、sp_mlp、vocab_parallel_ce 只用 NumPy；tp_layer 用 `torch` 的自动求导（float64），f、g、g_sp、g_sp_bar 写成
torch.autograd.Function，前向、反向各记一次通信。GeLU 用 tanh 近似，和 torch.nn.functional.gelu(x, approximate='tanh') 一样。
"""
import decimal
import math
import numbers

import numpy as np
import torch
import torch.nn.functional as F

GELU_C = math.sqrt(2 / math.pi)


def _num(x):
    """和 TypeScript 的 number 对应：int、float 和 NumPy 的数都算，bool 不算（np.True_ 不是 numbers.Real，也不算）"""
    return isinstance(x, numbers.Real) and not isinstance(x, bool)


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


def _check_int(name, v, low=1):
    if not (_num(v) and math.isfinite(v) and v == int(v) and v >= low):
        raise ValueError(f'{name} must be an integer of at least {low}, got {_js(v)}')


def _check_ranks(xs):
    if not (isinstance(xs, (list, tuple)) and len(xs) >= 1 and all(isinstance(x, np.ndarray) for x in xs)):
        raise ValueError('needs a non-empty list of arrays, one per GPU')
    if any(x.shape != xs[0].shape for x in xs) or not all(np.all(np.isfinite(x)) for x in xs):
        raise ValueError('every GPU must hold a finite array of the same shape')


def _check_axis0(n, t):
    if n % t:
        raise ValueError(f'the first axis ({n}) must be divisible by t = {t}')


def _check_mlp(x, a, b, t):
    _check_int('t', t)
    if not (isinstance(x, np.ndarray) and x.ndim == 2 and np.all(np.isfinite(x))):
        raise ValueError('x must be a 2-D array of finite numbers (tokens × h)')
    h = x.shape[1]
    if not (isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.ndim == 2 and a.shape[0] == h and b.shape == (a.shape[1], h)):
        raise ValueError(f'a must be h × f and b f × h with h = {h}, got a {getattr(a, "shape", None)} and b {getattr(b, "shape", None)}')
    if a.shape[1] % t:
        raise ValueError(f'the MLP width {a.shape[1]} must be divisible by t = {int(t)}')
    return int(t)


def _check_dz(dz, x):
    if not (isinstance(dz, np.ndarray) and dz.shape == x.shape and np.all(np.isfinite(dz))):
        raise ValueError(f'dz must be a finite array shaped like x {x.shape}')


def gelu(x):
    """GeLU 的 tanh 近似（逐元素）"""
    return 0.5 * x * (1 + np.tanh(GELU_C * (x + 0.044715 * x ** 3)))


def gelu_grad(x):
    """gelu 的导数"""
    u = GELU_C * (x + 0.044715 * x ** 3)
    th = np.tanh(u)
    return 0.5 * (1 + th) + 0.5 * x * (1 - th ** 2) * GELU_C * (1 + 3 * 0.044715 * x ** 2)


class Comm:
    """记下每一次集合通信：(种类, 每张卡上输入的元素数, 归约的方式)"""

    def __init__(self):
        self.calls = []

    def log(self, kind, numel, op=None):
        self.calls.append((kind, int(numel), op))

    def kinds(self):
        return [c[0] for c in self.calls]


def all_reduce(xs, comm, op='sum'):
    """每张卡拿到所有卡的和（或逐元素的最大值），各自一份拷贝"""
    _check_ranks(xs)
    if op not in ('sum', 'max'):
        raise ValueError(f"op is 'sum' or 'max', got {op!r}")
    total = np.max(np.stack(xs), axis=0) if op == 'max' else np.sum(np.stack(xs), axis=0)
    comm.log('all_reduce', xs[0].size, op)
    return [total.copy() for _ in xs]


def all_gather(xs, comm):
    """沿第 0 维拼起来，每张卡一份"""
    _check_ranks(xs)
    out = np.concatenate(xs, axis=0)
    comm.log('all_gather', xs[0].size)
    return [out.copy() for _ in xs]


def reduce_scatter(xs, comm):
    """先求和，再沿第 0 维切成 t 段，第 i 张卡拿第 i 段"""
    _check_ranks(xs)
    _check_axis0(xs[0].shape[0], len(xs))
    parts = np.split(np.sum(np.stack(xs), axis=0), len(xs), axis=0)
    comm.log('reduce_scatter', xs[0].size)
    return [p.copy() for p in parts]


def ring_volume(calls, t):
    """按 ring 算每张卡发出的元素数：all-reduce 2(t − 1)/t·n，all-gather (t − 1)·n（n 是每张卡的输入），reduce-scatter (t − 1)/t·n"""
    _check_int('t', t)
    per = {'all_reduce': 2 * (t - 1) / t, 'all_gather': t - 1, 'reduce_scatter': (t - 1) / t}
    return sum(per[kind] * n for kind, n, _ in calls)


# @region:main
def tp_mlp(x, a, b, t, comm):
    """Z = GeLU(XA)B 切到 t 张卡上：A（h × 4h）按列切，B（4h × h）按行切；
    返回每张卡上的 Z（都一样）"""
    t = _check_mlp(x, a, b, t)
    # @step:1 前向，A 按列切，每张卡各自做 GeLU，B 按行切，最后一次 all-reduce
    a_cols = np.split(a, t, axis=1)
    b_rows = np.split(b, t, axis=0)
    xs = [x] * t  # f 的前向是恒等，每张卡都有完整的 X
    ys = [gelu(x_i @ a_i) for x_i, a_i in zip(xs, a_cols)]  # @hl:col
    zs = [y_i @ b_i for y_i, b_i in zip(ys, b_rows)]  # 每张卡只有 Z 的一个部分和
    # ⚠️ GeLU 不是线性的，A 按行切时要先把 X_i A_i 加起来才能做 GeLU，多一次同步
    return all_reduce(zs, comm)  # @hl:comm


def tp_mlp_backward(x, a, b, t, dz, comm):
    """反向：dz 是 Z 上的梯度，每张卡都一样（g 的反向是恒等）；
    返回 dX 和每张卡上的 dA_i、dB_i"""
    t = _check_mlp(x, a, b, t)
    _check_dz(dz, x)
    # @step:2 反向，权重的梯度各卡自己算，X 的梯度要 all-reduce
    dxs, das, dbs = [], [], []
    for a_i, b_i in zip(np.split(a, t, axis=1), np.split(b, t, axis=0)):
        u_i = x @ a_i  # GeLU 的输入
        dbs.append(gelu(u_i).T @ dz)
        du_i = (dz @ b_i.T) * gelu_grad(u_i)
        das.append(x.T @ du_i)
        dxs.append(du_i @ a_i.T)  # 只是 dX 的一个部分和
    # 💡 每张卡的 X 都用到了，dX 是 t 张卡上的部分和加起来，这就是 f 的反向
    return all_reduce(dxs, comm)[0], das, dbs  # @hl:comm


def vocab_parallel_ce(logits, targets, comm):
    """logits[i] 是第 i 张卡上那一段词表的 logits（n × V/t），targets 是 n 个词的 id；
    返回每张卡上每个位置的交叉熵（都一样）"""
    _check_ce(logits, targets)
    # @step:3 词表并行的交叉熵，只通信三个 n 维的向量，不收集 n × V 的 logits
    n, v = logits[0].shape
    rows = np.arange(n)
    # ⚠️ 每张卡减的必须是同一个数：减自己那段的最大值，各卡的指数和就加不到一起
    m = all_reduce([l.max(axis=1) for l in logits], comm, op='max')
    pred, sums = [], []
    for i, (l, m_i) in enumerate(zip(logits, m)):
        z = l - m_i[:, None]  # 减去全局的最大值，指数不会溢出
        k = targets - i * v  # 目标在这一段词表里的下标
        mine = (k >= 0) & (k < v)
        pred.append(np.where(mine, z[rows, np.where(mine, k, 0)], 0.0))
        sums.append(np.exp(z).sum(axis=1))
    pred = all_reduce(pred, comm)  # 只有目标所在的那张卡不是 0
    sums = all_reduce(sums, comm)
    return [np.log(s) - p for s, p in zip(sums, pred)]
# @endregion


def _check_ids(ids, vocab, n=None):
    if not (isinstance(ids, np.ndarray) and ids.ndim == 1 and (n is None or len(ids) == n)
            and np.issubdtype(ids.dtype, np.integer) and np.all((ids >= 0) & (ids < vocab))):
        raise ValueError(f'targets must be {n} integers in [0, {vocab})' if n is not None else f'ids must be a 1-D array of integers in [0, {vocab})')


def _check_ce(logits, targets):
    _check_ranks(logits)
    if logits[0].ndim != 2:
        raise ValueError('each GPU holds an n × V/t array of logits')
    n, v = logits[0].shape
    _check_ids(targets, v * len(logits), n)


def vocab_parallel_embedding(ids, tables, comm):
    """输入嵌入按词表切：tables[i] 是第 i 张卡上 V/t × h 的一段嵌入表，ids 是 n 个词的 id；
    每张卡只查自己那一段，不在这一段的位置填 0，再 all-reduce（Megatron-LM 的 VocabParallelEmbedding，commit 4be0120f）"""
    _check_ranks(tables)
    if tables[0].ndim != 2:
        raise ValueError('each GPU holds a V/t × h slice of the embedding table')
    v = tables[0].shape[0]
    _check_ids(ids, v * len(tables))
    outs = []
    for i, e in enumerate(tables):
        k = ids - i * v
        mine = (k >= 0) & (k < v)
        outs.append(np.where(mine[:, None], e[np.where(mine, k, 0)], 0.0))
    return all_reduce(outs, comm)


def sp_mlp(x_seq, a, b, comm):
    """序列并行的 MLP：x_seq[i] 是第 i 张卡上按序列切的一段（n/t × h，LayerNorm 和 dropout 就在这一段上做）；
    g_sp 的前向 all-gather 出完整的 X，列切 + 行切照旧，ḡ 的前向用 reduce-scatter 代替 all-reduce；返回每张卡上的那一段 Z"""
    x = all_gather(x_seq, comm)  # all_gather 先查 x_seq
    t = _check_mlp(x[0], a, b, len(x))
    ys = [gelu(x_i @ a_i) for x_i, a_i in zip(x, np.split(a, t, axis=1))]
    zs = [y_i @ b_i for y_i, b_i in zip(ys, np.split(b, t, axis=0))]
    return reduce_scatter(zs, comm)


def pad_vocab(v, t, per_gpu=128):
    """把词表补到 per_gpu·t 的倍数，让每张卡上的那一段是 per_gpu 的倍数（1909.08053 v4 §5.1：128 × 8 = 1024，50,257 补到 51,200）"""
    _check_int('v', v)
    _check_int('t', t)
    _check_int('per_gpu', per_gpu)
    m = int(per_gpu) * int(t)
    return -(-int(v) // m) * m


def tp_comm_bytes(b, s, h, t, layers, nbytes=2, recompute=False):
    """每个 micro-batch、每张卡上 TP 发出的字节数（ring）：一次 all-reduce 的消息是 bsh 个元素，每张卡发 2(t − 1)/t 倍；
    每层前向、反向各 2 次（2104.04473 v5 §3.2 的 8bsh(t − 1)/t 个元素），整层重算时重算的前向再多 2 次（本页推的）"""
    for name, val in (('b', b), ('s', s), ('h', h), ('t', t), ('layers', layers), ('nbytes', nbytes)):
        _check_int(name, val)
    msg = b * s * h * nbytes
    per_ar = 2 * (t - 1) * msg / t
    per_layer = (6 if recompute else 4) * per_ar
    return {'message': msg, 'per_all_reduce': per_ar, 'per_layer': per_layer, 'total': per_layer * layers}


def layer_activation_bytes(s, b, h, a, t=1, sp=False):
    """每层每个 micro-batch 存的激活（字节；16 位的激活、1 字节的 dropout mask）：2205.05198 v1 式 (1)、(2)、(4)。
    只加 TP 时是 sbh(10 + 24/t + 5as/(ht))，TP 加序列并行时是 sbh(34 + 5as/h)/t；t = 1 时两个都是式 (1) 的 sbh(34 + 5as/h)"""
    for name, val in (('s', s), ('b', b), ('h', h), ('a', a), ('t', t)):
        _check_int(name, val)
    if sp:
        return s * b * h * (34 + 5 * a * s / h) / t
    return s * b * h * (10 + 24 / t + 5 * a * s / (h * t))


# ---- `torch` 的自动求导：f、g（TP）和 g_sp、g_sp_bar（序列并行），t 张卡上的张量放在一个 tuple 里 ----


class _F(torch.autograd.Function):
    """f：前向是恒等（每张卡一份完整的 X），反向 all-reduce（t 张卡上的部分梯度加起来）"""

    @staticmethod
    def forward(ctx, x, t, comm):
        ctx.comm = comm
        return tuple(x.clone() for _ in range(t))

    @staticmethod
    def backward(ctx, *gs):
        ctx.comm.log('all_reduce', gs[0].numel(), 'sum')
        return sum(gs), None, None


class _G(torch.autograd.Function):
    """g：前向 all-reduce（部分和加起来），反向是恒等（每张卡拿到同样的梯度）"""

    @staticmethod
    def forward(ctx, comm, *zs):
        ctx.t = len(zs)
        comm.log('all_reduce', zs[0].numel(), 'sum')
        return sum(zs)

    @staticmethod
    def backward(ctx, g):
        return (None,) + tuple(g.clone() for _ in range(ctx.t))


class _Gsp(torch.autograd.Function):
    """g_sp：前向沿序列 all-gather，反向 reduce-scatter"""

    @staticmethod
    def forward(ctx, comm, *xs):
        ctx.comm, ctx.t = comm, len(xs)
        comm.log('all_gather', xs[0].numel())
        full = torch.cat(xs, dim=0)
        return tuple(full.clone() for _ in xs)

    @staticmethod
    def backward(ctx, *gs):
        ctx.comm.log('reduce_scatter', gs[0].numel())
        return (None,) + tuple(c.clone() for c in torch.chunk(sum(gs), ctx.t, dim=0))


class _GspBar(torch.autograd.Function):
    """g_sp_bar：前向 reduce-scatter（部分和加起来、沿序列切开），反向 all-gather"""

    @staticmethod
    def forward(ctx, comm, *zs):
        ctx.comm, ctx.t = comm, len(zs)
        comm.log('reduce_scatter', zs[0].numel())
        return tuple(c.clone() for c in torch.chunk(sum(zs), len(zs), dim=0))

    @staticmethod
    def backward(ctx, *gs):
        ctx.comm.log('all_gather', gs[0].numel())
        full = torch.cat(gs, dim=0)
        return (None,) + tuple(full.clone() for _ in range(ctx.t))


WEIGHTS = ('wq', 'wk', 'wv', 'wo', 'a', 'b')
COLUMN = ('wq', 'wk', 'wv', 'a')  # 按列切（attention 按 head 切 Q、K、V 的投影）
ROW = ('wo', 'b')  # 按行切


def make_weights(h, heads, seed=0):
    """一层的权重（float64，需要梯度）：Q、K、V、输出投影各 h × h，MLP 的 A 是 h × 4h、B 是 4h × h"""
    _check_int('h', h)
    _check_int('heads', heads)
    if h % heads:
        raise ValueError(f'h = {int(h)} must be divisible by the {int(heads)} heads')
    g = torch.Generator().manual_seed(int(seed))
    shapes = {'wq': (h, h), 'wk': (h, h), 'wv': (h, h), 'wo': (h, h), 'a': (h, 4 * h), 'b': (4 * h, h)}
    return {k: (torch.randn(*shapes[k], generator=g, dtype=torch.float64) / math.sqrt(shapes[k][0])).requires_grad_() for k in WEIGHTS}


def shard_weights(w, t, heads):
    """切给 t 张卡：Q、K、V 和 A 按列切（每张卡 heads/t 个 head），输出投影和 B 按行切；每一片是新的叶子张量"""
    _check_int('t', t)
    if heads % t:
        raise ValueError(f'the {int(heads)} heads must be divisible by t = {int(t)}')
    return [{k: torch.chunk(w[k].detach(), t, dim=1 if k in COLUMN else 0)[i].clone().requires_grad_() for k in WEIGHTS} for i in range(t)]


def _attention(x, wq, wk, wv, heads):
    """因果的多头 attention（不带输出投影）；x 是 s × h，wq、wk、wv 是 h × (heads·d)"""
    s = x.shape[0]
    d = wq.shape[1] // heads
    q, k, v = (torch.reshape(x @ w, (s, heads, d)).transpose(0, 1) for w in (wq, wk, wv))
    scores = q @ k.transpose(1, 2) / math.sqrt(d)
    mask = torch.ones(s, s, dtype=torch.bool).triu(1)
    p = torch.softmax(scores.masked_fill(mask, float('-inf')), dim=-1)
    return (p @ v).transpose(0, 1).reshape(s, heads * d)


def dense_layer(x, w, heads):
    """不切的一层（pre-LN，LayerNorm 不带参数，没有 dropout）：x 是 s × h（b = 1）"""
    h = x.shape[1]
    x = x + _attention(F.layer_norm(x, (h,)), w['wq'], w['wk'], w['wv'], heads) @ w['wo']
    return x + F.gelu(F.layer_norm(x, (h,)) @ w['a'], approximate='tanh') @ w['b']


def tp_layer(x, shards, heads, comm, sp=False):
    """切到 t 张卡上的一层：sp=False 时 x 是完整的 s × h，LayerNorm 和残差在每张卡上重复做，块前是 f、块后是 g；
    sp=True 时 x 是 t 段按序列切的 s/t × h，LayerNorm 和残差只做自己那一段，块前是 g_sp、块后是 g_sp_bar。返回和 x 一样摆法的输出"""
    t = len(shards)
    seq = list(x) if sp else None
    h = (seq[0] if sp else x).shape[1]

    def block(inp, fn):
        if sp:
            ins = _Gsp.apply(comm, *[F.layer_norm(x_i, (h,)) for x_i in inp])
            outs = _GspBar.apply(comm, *[fn(x_i, p) for x_i, p in zip(ins, shards)])
            return [x_i + o for x_i, o in zip(inp, outs)]
        ins = _F.apply(F.layer_norm(inp, (h,)), t, comm)
        return inp + _G.apply(comm, *[fn(x_i, p) for x_i, p in zip(ins, shards)])

    def attn(x_i, p):
        return _attention(x_i, p['wq'], p['wk'], p['wv'], heads // t) @ p['wo']

    def mlp(x_i, p):
        return F.gelu(x_i @ p['a'], approximate='tanh') @ p['b']

    return block(block(seq if sp else x, attn), mlp)
```

`# @region:main` 里只有 `tp_mlp`、`tp_mlp_backward`、`vocab_parallel_ce` 三个函数：`@hl:col` 在 `tp_mlp` 做 GeLU 的那一行，`@hl:comm` 在 `tp_mlp` 和 `tp_mlp_backward` 的两个 `all_reduce` 上；守卫都在 region 外的 `_check_*` 里。测试的容差都是 `rtol=0` 加明确的 `atol`（float64 上只差求和的次序）：MLP、GeLU 和序列并行 `1e-14`（实测最多 4.4e-16、GeLU 的导数 2.9e-15、序列并行 3.3e-16），反向、交叉熵和整层 `1e-13`（实测 1.3e-15、0、5.3e-15），两种 Python 一样。

- [ ] **Step 4: 跑 pytest**

Run: `npm run test:py -- solutions/distributed/test_tensor_parallel.py`
Expected：`1 failed, 38 passed`，失败的是 `test_the_compare_cells_are_the_simulation_and_the_formulas`（它读本页的表，页面在 Step 8 才建）。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/distributed/test_tensor_parallel.py -o addopts= -q`，再用 `PYTHONDONTWRITEBYTECODE=1 /private/tmp/p8d-t215/bin/python -m pytest solutions/distributed/test_tensor_parallel.py -o addopts= -q` 跑一次（没有这个 venv 就跳过），看到失败后恢复（先 `cp solutions/distributed/tensor_parallel.py .superpowers/sdd/15a-logs/bak/tensor_parallel.py.bak`，看完 `cp` 回来，再 `cmp`；每次跑之前清掉 `__pycache__`）。这一步放到 Step 8 建好页面以后做（下面失败的数不含页面还不存在时的那一个）。都改 `solutions/distributed/tensor_parallel.py`，失败的数两个 Python 一样：

`solutions/distributed/tensor_parallel.py`：

1. `    a_cols = np.split(a, t, axis=1)` 改成 `    a_cols = np.split(a, t, axis=0)`（A 按行切）：`6 failed`
2. `    b_rows = np.split(b, t, axis=0)` 改成 `    b_rows = np.split(b, t, axis=1)`（B 按列切）：`6 failed`
3. `    a_cols = np.split(a, t, axis=1)\n    b_rows = np.split(b, t, axis=0)` 改成 `    a_cols = np.split(a, t, axis=0)\n    b_rows = np.split(b, t, axis=1)`（列切、行切换了）：`6 failed`
4. `    return all_reduce(zs, comm)  # @hl:comm` 改成 `    return zs  # @hl:comm`（行切之后不 all-reduce）：`6 failed`
5. `    ys = [gelu(x_i @ a_i) for x_i, a_i in zip(xs, a_cols)]  # @hl:col` 改成 `    ys = [x_i @ a_i for x_i, a_i in zip(xs, a_cols)]  # @hl:col`（每张卡不做 GeLU）：`4 failed`
6. `    ys = [gelu(x_i @ a_i) for x_i, a_i in zip(xs, a_cols)]  # @hl:col\n    zs = [y_i @ b_i for y_i, b_i in zip(ys, b_rows)]  # 每张卡只有 Z 的一个部分和\n    # ⚠️ GeLU 不是线性的，A 按行切时要先把 X_i A_i 加起来才能做 GeLU，多一次同步\n    return all_reduce(zs, comm)  # @hl:comm` 改成 `    ys = [x_i @ a_i for x_i, a_i in zip(xs, a_cols)]  # @hl:col\n    zs = [y_i @ b_i for y_i, b_i in zip(ys, b_rows)]  # 每张卡只有 Z 的一个部分和\n    # ⚠️ GeLU 不是线性的，A 按行切时要先把 X_i A_i 加起来才能做 GeLU，多一次同步\n    return [gelu(z) for z in all_reduce(zs, comm)]  # @hl:comm`（GeLU 放到 all-reduce 之后）：`4 failed`
7. `    return all_reduce(dxs, comm)[0], das, dbs  # @hl:comm` 改成 `    return dxs[0], das, dbs  # @hl:comm`（f 的反向不 all-reduce，dX 只有一张卡的部分和）：`4 failed`
8. `        dbs.append(gelu(u_i).T @ dz)` 改成 `        dbs.append(u_i.T @ dz)`（dB 用了 GeLU 之前的值）：`4 failed`
9. `        du_i = (dz @ b_i.T) * gelu_grad(u_i)` 改成 `        du_i = dz @ b_i.T`（漏了 GeLU 的导数）：`4 failed`
10. `        das.append(x.T @ du_i)` 改成 `        das.append(x.T @ (dz @ b_i.T))`（dA 没乘 GeLU 的导数）：`4 failed`
11. `    return 0.5 * (1 + th) + 0.5 * x * (1 - th ** 2) * GELU_C * (1 + 3 * 0.044715 * x ** 2)` 改成 `    return 0.5 * (1 + th) + 0.5 * x * (1 - th ** 2) * GELU_C * (1 + 0.044715 * x ** 2)`（GeLU 的导数少了 3）：`5 failed`
12. `    return 0.5 * x * (1 + np.tanh(GELU_C * (x + 0.044715 * x ** 3)))` 改成 `    return 0.5 * x * (1 + np.tanh(GELU_C * x))`（GeLU 少了三次项，不再是 torch 的 tanh 近似）：`5 failed`
13. `        z = l - m_i[:, None]  # 减去全局的最大值，指数不会溢出` 改成 `        z = l - l.max(axis=1)[:, None]  # 减去全局的最大值，指数不会溢出`（每张卡减自己那段的最大值）：`4 failed`
14. `    m = all_reduce([l.max(axis=1) for l in logits], comm, op='max')` 改成 `    m = all_reduce([l.max(axis=1) for l in logits], comm, op='sum')`（最大值用了求和的 all-reduce）：`4 failed`
15. `    sums = all_reduce(sums, comm)` 改成 `    sums = list(sums)`（指数和不 all-reduce）：`6 failed`
16. `    pred = all_reduce(pred, comm)  # 只有目标所在的那张卡不是 0` 改成 `    pred = list(pred)  # 只有目标所在的那张卡不是 0`（目标的 logit 不 all-reduce）：`5 failed`
17. `        k = targets - i * v  # 目标在这一段词表里的下标` 改成 `        k = targets - i * v + 1  # 目标在这一段词表里的下标`（目标的下标差一）：`5 failed`
18. `        mine = (k >= 0) & (k < v)\n        pred.append` 改成 `        mine = (k >= 0) & (k <= v)\n        pred.append`（边界写成 k <= v）：`4 failed`
19. `        pred.append(np.where(mine, z[rows, np.where(mine, k, 0)], 0.0))` 改成 `        pred.append(z[rows, np.where(mine, k, 0)])`（不是目标所在的卡也贡献一个 logit）：`4 failed`
20. `        z = l - m_i[:, None]  # 减去全局的最大值，指数不会溢出` 改成 `        l -= m_i[:, None]\n        z = l  # 减去全局的最大值，指数不会溢出`（原地改了调用者的 logits）：`4 failed`
21. `    total = np.max(np.stack(xs), axis=0) if op == 'max' else np.sum(np.stack(xs), axis=0)` 改成 `    total = np.min(np.stack(xs), axis=0) if op == 'max' else np.sum(np.stack(xs), axis=0)`（取最大值的 all-reduce 取了最小值）：`6 failed`
22. `    return [total.copy() for _ in xs]` 改成 `    return [total for _ in xs]`（每张卡共用一份结果）：`1 failed`
23. `    out = np.concatenate(xs, axis=0)` 改成 `    out = np.concatenate(xs[::-1], axis=0)`（all-gather 拼反了次序）：`3 failed`
24. `    parts = np.split(np.sum(np.stack(xs), axis=0), len(xs), axis=0)` 改成 `    parts = np.split(np.concatenate(xs, axis=0)[: xs[0].shape[0]], len(xs), axis=0)`（reduce-scatter 不求和）：`3 failed`
25. `    comm.log('all_gather', xs[0].size)` 改成 `    comm.log('all_gather', xs[0].size * len(xs))`（all-gather 记成输出的元素数）：`3 failed`
26. `'all_gather': t - 1,` 改成 `'all_gather': (t - 1) * t,`（all-gather 的通信量多算 t 倍）：`5 failed`
27. `'reduce_scatter': (t - 1) / t}` 改成 `'reduce_scatter': t - 1}`（reduce-scatter 的通信量多算 t 倍，序列并行看起来通信更多）：`5 failed`
28. `'all_reduce': 2 * (t - 1) / t,` 改成 `'all_reduce': (t - 1) / t,`（all-reduce 只算一半）：`6 failed`
29. `    x = all_gather(x_seq, comm)  # all_gather 先查 x_seq` 改成 `    x = [np.concatenate(x_seq, axis=0)] * len(x_seq)  # all_gather 先查 x_seq`（序列并行进块时不记 all-gather）：`4 failed`
30. `    return reduce_scatter(zs, comm)` 改成 `    return [np.split(z, len(zs), axis=0)[i] for i, z in enumerate(all_reduce(zs, comm))]`（序列并行出块时用 all-reduce 再切）：`3 failed`
31. `    ys = [gelu(x_i @ a_i) for x_i, a_i in zip(x, np.split(a, t, axis=1))]` 改成 `    ys = [gelu(x_i @ a_i) for x_i, a_i in zip(x_seq, np.split(a, t, axis=1))]`（序列并行的块只用本卡的那一段）：`2 failed`
32. `        ctx.comm.log('all_reduce', gs[0].numel(), 'sum')\n        return sum(gs), None, None` 改成 `        return sum(gs), None, None`（f 的反向不记 all-reduce）：`3 failed`
33. `        return sum(gs), None, None` 改成 `        return gs[0], None, None`（f 的反向不把各卡的梯度加起来）：`2 failed`
34. `        comm.log('all_reduce', zs[0].numel(), 'sum')\n        return sum(zs)` 改成 `        comm.log('all_reduce', zs[0].numel(), 'sum')\n        comm.log('all_reduce', zs[0].numel(), 'sum')\n        return sum(zs)`（g 的前向记了两次）：`3 failed`
35. `        return (None,) + tuple(g.clone() for _ in range(ctx.t))` 改成 `        return (None,) + tuple(g.clone() / ctx.t for _ in range(ctx.t))`（g 的反向除以 t）：`2 failed`
36. `        ins = _F.apply(F.layer_norm(inp, (h,)), t, comm)` 改成 `        ins = tuple(F.layer_norm(inp, (h,)) for _ in range(t))`（块前没有 f）：`3 failed`
37. `        ctx.comm.log('reduce_scatter', gs[0].numel())\n        return (None,) + tuple(c.clone() for c in torch.chunk(sum(gs), ctx.t, dim=0))` 改成 `        ctx.comm.log('all_gather', gs[0].numel())\n        return (None,) + tuple(c.clone() for c in torch.chunk(sum(gs), ctx.t, dim=0))`（g_sp 的反向记成 all-gather（all-gather 和 reduce-scatter 换了））：`3 failed`
38. `torch.chunk(sum(gs), ctx.t, dim=0))` 改成 `torch.chunk(gs[0], ctx.t, dim=0))`（g_sp 的反向不求和）：`2 failed`
39. `        comm.log('reduce_scatter', zs[0].numel())\n        return tuple(c.clone() for c in torch.chunk(sum(zs), len(zs), dim=0))` 改成 `        comm.log('all_reduce', zs[0].numel(), 'sum')\n        return tuple(c.clone() for c in torch.chunk(sum(zs), len(zs), dim=0))`（g_sp_bar 的前向记成 all-reduce）：`3 failed`
40. `        full = torch.cat(gs, dim=0)\n        return (None,) + tuple(full.clone() for _ in range(ctx.t))` 改成 `        full = torch.cat(gs, dim=0) / ctx.t\n        return (None,) + tuple(full.clone() for _ in range(ctx.t))`（g_sp_bar 的反向除以 t）：`2 failed`
41. `    return [{k: torch.chunk(w[k].detach(), t, dim=1 if k in COLUMN else 0)` 改成 `    return [{k: torch.chunk(w[k].detach(), t, dim=0 if k in COLUMN else 1)`（权重的列切、行切换了）：`7 failed`
42. `COLUMN = ('wq', 'wk', 'wv', 'a')` 改成 `COLUMN = ('wq', 'wk', 'wv', 'wo', 'a')`（输出投影也按列切）：`9 failed`
43. `        return _attention(x_i, p['wq'], p['wk'], p['wv'], heads // t) @ p['wo']` 改成 `        return _attention(x_i, p['wq'], p['wk'], p['wv'], heads) @ p['wo']`（每张卡按全部 head 切自己那一片）：`4 failed`
44. `    per_layer = (6 if recompute else 4) * per_ar` 改成 `    per_layer = 4 * per_ar`（整层重算时不多算两次）：`1 failed`
45. `    per_ar = 2 * (t - 1) * msg / t` 改成 `    per_ar = (t - 1) * msg / t`（ring all-reduce 少算一半）：`2 failed`
46. `    return s * b * h * (10 + 24 / t + 5 * a * s / (h * t))` 改成 `    return s * b * h * (10 / t + 24 / t + 5 * a * s / (h * t))`（只加 TP 时 10sbh 也除以 t）：`2 failed`
47. `        return s * b * h * (34 + 5 * a * s / h) / t` 改成 `        return s * b * h * (34 + 5 * a * s / h)`（序列并行不除以 t）：`2 failed`
48. `    m = int(per_gpu) * int(t)` 改成 `    m = int(per_gpu)`（词表只补到 128 的倍数）：`2 failed`
49. `        outs.append(np.where(mine[:, None], e[np.where(mine, k, 0)], 0.0))` 改成 `        outs.append(e[np.where(mine, k, 0)])`（输入嵌入查不到的位置不填 0）：`2 failed`
50. `    if not (_num(v) and math.isfinite(v) and v == int(v) and v >= low):` 改成 `    if not (_num(v) and math.isfinite(v) and v >= low):`（整数的守卫收 2.5）：`1 failed`
51. `    if not (_num(v) and math.isfinite(v) and v == int(v) and v >= low):` 改成 `    if not (_num(v) and v == int(v) and v >= low):`（整数的守卫不查有限）：`1 failed`
52. `    return isinstance(x, numbers.Real) and not isinstance(x, bool)` 改成 `    return isinstance(x, numbers.Real)`（True 也当成 1）：`2 failed`
53. `    if not (isinstance(xs, (list, tuple)) and len(xs) >= 1 and all(` 改成 `    if not (isinstance(xs, (list, tuple)) and all(`（收空的列表）：`1 failed`
54. `and all(isinstance(x, np.ndarray) for x in xs)):` 改成 `):`（列表里收不是数组的东西）：`1 failed`
55. `    if any(x.shape != xs[0].shape for x in xs) or not all(np.all(np.isfinite(x)) for x in xs):` 改成 `    if any(x.shape != xs[0].shape for x in xs):`（各卡的数组收 NaN）：`1 failed`
56. `    if any(x.shape != xs[0].shape for x in xs) or not all(np.all(np.isfinite(x)) for x in xs):` 改成 `    if not all(np.all(np.isfinite(x)) for x in xs):`（各卡的数组形状可以不一样）：`1 failed`
57. `    if n % t:` 改成 `    if False:`（reduce-scatter 不查第 0 维能不能被 t 整除）：`1 failed`
58. `isinstance(x, np.ndarray) and x.ndim == 2 and np.all(np.isfinite(x))` 改成 `isinstance(x, np.ndarray) and np.all(np.isfinite(x))`（MLP 的输入收一维的）：`1 failed`
59. `isinstance(x, np.ndarray) and x.ndim == 2 and np.all(np.isfinite(x))` 改成 `isinstance(x, np.ndarray) and x.ndim == 2`（MLP 的输入收 NaN）：`1 failed`
60. `a.ndim == 2 and a.shape[0] == h and b.shape == (a.shape[1], h)` 改成 `a.ndim == 2 and a.shape[0] == h and b.ndim == 2`（B 的形状不查）：`1 failed`
61. `a.ndim == 2 and a.shape[0] == h and b.shape == (a.shape[1], h)` 改成 `a.ndim == 2 and b.shape == (a.shape[1], h)`（A 的行数不查）：`1 failed`
62. `    if a.shape[1] % t:` 改成 `    if False:`（MLP 的宽度不查能不能被 t 整除）：`1 failed`
63. `    t = _check_mlp(x, a, b, t)\n    _check_dz(dz, x)` 改成 `    t = int(t)\n    _check_dz(dz, x)`（反向不查 MLP）：`1 failed`
64. `isinstance(dz, np.ndarray) and dz.shape == x.shape and np.all(np.isfinite(dz))` 改成 `isinstance(dz, np.ndarray) and np.all(np.isfinite(dz))`（dz 的形状不查）：`1 failed`
65. `isinstance(dz, np.ndarray) and dz.shape == x.shape and np.all(np.isfinite(dz))` 改成 `isinstance(dz, np.ndarray) and dz.shape == x.shape`（dz 收无穷大）：`1 failed`
66. `    if op not in ('sum', 'max'):` 改成 `    if op not in ('sum', 'max', 'mean'):`（all-reduce 收 mean）：`1 failed`
67. `    _check_ce(logits, targets)` 改成 `    pass`（交叉熵不查输入）：`1 failed`
68. `    if logits[0].ndim != 2:` 改成 `    if False:`（交叉熵收一维的 logits）：`1 failed`
69. `np.issubdtype(ids.dtype, np.integer) and ` 改成 ``（词的 id 收浮点数）：`1 failed`
70. `np.all((ids >= 0) & (ids < vocab))` 改成 `np.all(ids >= 0)`（词的 id 收超出词表的）：`1 failed`
71. `np.all((ids >= 0) & (ids < vocab))` 改成 `np.all(ids < vocab)`（词的 id 收负数）：`1 failed`
72. `ids.ndim == 1 and (n is None or len(ids) == n)` 改成 `(n is None or len(ids) == n)`（嵌入的 id 收二维的）：`1 failed`
73. `(n is None or len(ids) == n)` 改成 `(n is None or len(ids) >= n)`（目标多于 n 个也收）：`1 failed`
74. `    if tables[0].ndim != 2:` 改成 `    if False:`（嵌入表收一维的）：`1 failed`
75. `    _check_ranks(tables)` 改成 ``（嵌入表不查列表）：`1 failed`
76. `    t = _check_mlp(x[0], a, b, len(x))` 改成 `    t = len(x)`（序列并行的 MLP 不查形状）：`1 failed`
77. `    _check_int('t', t)\n    per = {` 改成 `    per = {`（ring_volume 不查 t）：`1 failed`
78. `    _check_int('per_gpu', per_gpu)` 改成 ``（pad_vocab 不查 per_gpu）：`1 failed`
79. `('layers', layers), ('nbytes', nbytes)):` 改成 `('layers', layers)):`（tp_comm_bytes 不查每个元素的字节数）：`1 failed`
80. `(('s', s), ('b', b), ('h', h), ('a', a), ('t', t))` 改成 `(('s', s), ('b', b), ('h', h), ('t', t))`（layer_activation_bytes 不查 head 数）：`1 failed`
81. `    if h % heads:` 改成 `    if False:`（make_weights 不查 h 能不能被 head 数整除）：`1 failed`
82. `    if heads % t:` 改成 `    if False:`（shard_weights 不查 head 数能不能被 t 整除）：`1 failed`
83. `        return 'NaN'` 改成 `        return 'nan'`（NaN 打印成 Python 的写法）：`1 failed`
84. `        return 'Infinity' if x > 0 else '-Infinity'` 改成 `        return 'Infinity'`（负无穷打印成 Infinity）：`1 failed`
85. `    elif -6 < n <= 0:` 改成 `    elif -7 < n <= 0:`（1e-7 打印成小数）：`1 failed`
86. `    if k <= n <= 21:` 改成 `    if k <= n <= 22:`（1e21 打印成整数）：`1 failed`
87. `    _check_dz(dz, x)` 改成 ``（tp_mlp_backward 不查 dz）：`1 failed`

87 条在两种 Python 上都失败，失败的个数一样。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/tensor-parallel.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, point } from './viz-helpers';

const URL = 'distributed/tensor-parallel/';
const TITLE = '「张量并行与序列并行：Megatron 的列切、行切与 SP」那一页';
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
/** 一个元素的文字，公式换回 $TeX$，空白合成一个 */
const flat = (loc: Locator) =>
  loc.evaluate((el) => {
    const c = el.cloneNode(true) as HTMLElement;
    for (const k of c.querySelectorAll('.katex')) k.replaceWith('$' + (k.querySelector('annotation')?.textContent ?? '') + '$');
    return c.textContent?.replace(/\s+/g, ' ').trim();
  });
const has = async (loc: Locator, texts: string[], formulas: string[] = []) => {
  for (const t of texts) await expect(loc, t).toContainText(t);
  for (const s of formulas) await tex(loc, s);
};
const q = (page: Page, id: string) => page.locator(`#interview .qi[data-qid="tp-${id}"]`);
const WINDOW_RE = /26(0[6-9]|1[0-2])\.\d{5}/;

test('the table compares no split, TP and TP + SP on shapes, communication and activations, with no empty board', async ({ page }) => {
  await page.goto(URL);
  const fig = page.locator('figure.cmp');
  await expect(fig.locator('thead th')).toHaveText(['切法', 'LayerNorm 的输入', 'MLP 的中间激活', '每层的通信', '每层的激活（字节）']);
  await expect(fig.locator('tbody th')).toHaveText(['不切', 'TP', 'TP + SP']);
  await expect(fig.locator('thead th.cmp__key')).toHaveText('每层的激活（字节）');
  await expect(fig.locator('tbody td.cmp__key')).toHaveCount(3);
  // 和 solutions/distributed/tensor_parallel.py 的模拟、layer_activation_bytes 一样（test_the_compare_cells_are_the_simulation_and_the_formulas 逐格核对）
  expect(await column(page, 0)).toEqual(['$s\\times b\\times h$', '$s\\times b\\times h$', '$\\tfrac{s}{t}\\times b\\times h$']);
  expect(await column(page, 1)).toEqual(['$s\\times b\\times 4h$', '$s\\times b\\times \\tfrac{4h}{t}$', '$s\\times b\\times \\tfrac{4h}{t}$']);
  expect(await column(page, 2)).toEqual(['无', '4 次 all-reduce', '4 次 all-gather、4 次 reduce-scatter']);
  expect(await column(page, 3)).toEqual(['$sbh(34 + \\tfrac{5as}{h})$', '$sbh(10 + \\tfrac{24}{t} + \\tfrac{5as}{ht})$', '$\\tfrac{sbh}{t}(34 + \\tfrac{5as}{h})$']);
  await expect(fig.locator('.cmp__panel')).toHaveCount(0);
  await expect(fig.locator('.cmp__board')).toBeHidden();
  await has(
    fig.locator('figcaption'),
    [
      '每一格是一个 micro-batch 在一张卡上的量',
      '形状按 2205.05198 v1 的',
      '「MLP 的中间激活」是',
      '（GeLU 的输入和输出也是这个形状）',
      'TP 一行照 1909.08053 v4 §3，TP + SP 一行照 2205.05198 v1 §4.2.2',
      '形状是本页按它的切法写的。',
      '前向、反向各占一半',
      '不含嵌入和交叉熵。',
      '乘上每个元素的字节数（BF16 是 2）就是字节；这是 2104.04473 v5 §3.2 写的（v3 起才有这句），2205.05198 v1 说序列并行用的带宽和它一样。',
      '序列并行为省显存在反向多做的一次 all-gather、整层重算时重算的前向多做的两次 all-reduce，表里和这个数都没有算。',
      '「每层的激活」一列是 2205.05198 v1 的式 (1)、(2)、(4)，按 16 位的激活、1 字节的 dropout mask 算，不重算。',
      '底色突出的这一列是三行的分别',
      '指着「MLP 的中间激活」或「每层的通信」一格，本页「手撕」一节的代码里对应的行会亮起来。',
      '本页「手撕」一节的测试核对了每一格',
    ],
    ['s\\times b\\times h', 'X^s_i', 'Z^h_i', 'h\\to 4h', '8bsh\\tfrac{t-1}{t}', '10sbh', 't = 1', '1/t'],
  );
  // 图注和表里不放 2026 年 6 月以后的论文
  await expect(fig).not.toContainText(WINDOW_RE);
  await expectFiguresFit(page);
});

test('pointing at a linked column lights its lines in the code, and pointing at a line lights the column', async ({ page }, info) => {
  await page.goto(URL);
  const mobile = info.project.name === 'mobile';
  const table = page.locator('figure.cmp');
  const code = page.locator('figure.ac');
  await expect(table.locator('[data-hl="col"]')).toHaveCount(4); // 表头和三格
  await expect(table.locator('[data-hl="comm"]')).toHaveCount(4);
  await expect(code.locator('.ac__ln[data-hl="col"]')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl="comm"]')).toHaveCount(2);
  await point(table.locator('td[data-hl="col"]').first(), mobile);
  await expect(page.locator('html')).toHaveAttribute('data-hl-active', '');
  await expect(code.locator('.ac__ln[data-hl-on]')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl-on]')).toContainText('ys = [gelu(x_i @ a_i) for x_i, a_i in zip(xs, a_cols)]');
  await expect(table.locator('td[data-hl-on]')).toHaveCount(3);
  await expect(table.locator('th[data-hl-on]')).toHaveCount(1);
  await point(table.locator('td[data-hl="comm"]').nth(1), mobile);
  await expect(code.locator('.ac__ln[data-hl-on]')).toHaveCount(2);
  await expect(code.locator('.ac__ln[data-hl-on]').first()).toContainText('return all_reduce(zs, comm)');
  await expect(code.locator('.ac__ln[data-hl-on]').last()).toContainText('return all_reduce(dxs, comm)[0], das, dbs');
  await expect(table.locator('td[data-hl="col"][data-hl-on]')).toHaveCount(0);
  // 手机上再点一次同一组会熄掉：先指 col 的那一行，再指 comm 的
  await point(code.locator('.ac__ln[data-hl="col"]'), mobile);
  await expect(table.locator('td[data-hl="col"][data-hl-on]')).toHaveCount(3);
  await point(code.locator('.ac__ln[data-hl="comm"]').last(), mobile);
  await expect(table.locator('td[data-hl-on]')).toHaveCount(3);
  await expect(table.locator('td[data-hl="comm"][data-hl-on]')).toHaveCount(3);
});

test('the page has six questions with a 手撕 question, shows the solution, pins the numbers of its answers and names its helpers', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  for (const [type, n] of [['概念', 2], ['计算', 1], ['对比', 1], ['开放', 1], ['手撕', 1]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('#overview .stat__v')).toHaveText(['4 次', '1/t', '76%']);
  const overview = page.locator('#overview');
  await has(
    overview,
    [
      '每张卡每层每个 micro-batch 发 8bsh(t − 1)/t 个元素，2104.04473 建议 TP 用到一台服务器的卡数为止',
      '每层的激活降到不切的 1/t',
      '多一次同步（式 (2)）',
      '图 4 说一共 4 次',
      '（2104.04473 v5 §3.2，v3 起才有这句）',
      'Megatron-LM 的代码（commit 4be0120f）是三次',
      '8 路时 50,257 补到 51,200',
      '§6.2 实测 reduce-scatter 加 all-gather 比一次 all-reduce 慢',
      '§5.4.1 在每台 8 张 A100 的服务器上',
      '8.3B 在 512 张 V100 上（8 路 TP、64 路数据并行）相对 39 TFLOPs 的单卡基线的扩展效率；§5.1 和图 5 写的是 74%',
    ],
    ['Y = \\mathrm{GeLU}(XA)', 'Z = \\mathrm{Dropout}(YB)', '8bsh\\tfrac{t-1}{t}', 'b\\times s\\times V', 'g_{\\text{sp}}', '\\bar g_{\\text{sp}}', 'sbh(34 + 5as/h)', 'sbh(10 + 24/t + 5as/(ht))', '\\tfrac{sbh}{t}(34 + 5as/h)', 't = 8'],
  );
  await expect(overview.locator('.abbrs dt', { hasText: /^SP$/ })).toHaveCount(1);
  await expect(page.locator('#gl-sp')).toContainText('Sequence Parallelism · 序列并行');
  await expect(page.locator('#gl-sp')).toContainText('Ulysses 一类按序列切 attention 的做法属于上下文并行。');
  // 本页就是 SP、TP 的详解，弹出框里不再链回本页
  await expect(page.locator('#gl-sp .gl-pop__link, #gl-tp .gl-pop__link')).toHaveCount(0);

  await has(
    q(page, 'mlp-split'),
    [
      '（后一个写在图 3a 里）',
      '（式 (3)），中间不用同步',
      '（本页推的；三篇论文都没有写这条，2104.04473 v5 表 1 里',
      'GQA、MQA 的 KV head 在 TP 下怎样分到各卡，见「MHA / MQA / GQA / MLA」那一页。',
      '1909.08053 v4 图 4 说一共 4 次',
      '见「FFN 与 GLU 变体（SwiGLU）」那一页（那一页的',
      '（本页推的，本页的测试核对了两种切法）',
    ],
    ['[A_1, \\dots, A_t]', '[B_1; \\dots; B_t]', 'Y_i = \\mathrm{GeLU}(XA_i)', '\\mathrm{GeLU}(X_1A_1 + X_2A_2) \\ne \\mathrm{GeLU}(X_1A_1) + \\mathrm{GeLU}(X_2A_2)'],
  );
  await has(
    q(page, 'operators'),
    [
      '1909.08053 v4 图 3 的说明',
      '代码 1 的',
      '（本页的测试核对了，只用一张卡的部分和时',
      '（图 5）',
      '2205.05198 v1 §4.2.2 把这一段按',
      '一层前向、反向一共 4 次 all-gather 和 4 次 reduce-scatter，只加 TP 时是 4 次 all-reduce。',
      '（本页的测试核对了一层的总量相同）',
      '这一次不在「4 次和 4 次」里（本页的读法）',
      '表 4（22B 的一层，',
      '前向从 7.7 ms 降到 7.2 ms',
      '前向加反向从 19.6 ms 降到 19.0 ms',
      '论文说序列并行主要的好处是省下的激活显存。',
    ],
    ['dX = \\sum_i dU_iA_i^\\top', 'U_i = XA_i', 'dA_i = X^\\top dU_i', 'dB_i = Y_i^\\top dZ', '2\\tfrac{t-1}{t}bsh', '\\tfrac{t-1}{t}bsh', 'bsh/t'],
  );
  await has(
    q(page, 'calc'),
    [
      'BF16 是 64 MiB',
      '112 MiB',
      '448 MiB，正是 2104.04473 v5 §3.2 的',
      '80 层是 35 GiB',
      '每层 6 次、672 MiB，80 层 52.5 GiB（本页推的；§3.2 的式子不含这两次）',
      '按示意的带宽（本页的取法）',
      '35 GiB 要 0.125 s',
      '（一张 200 Gbps 的网卡）时约 1.5 s',
      '2205.05198 v1 式 (7) 去掉词表那一项，不算重算',
      '每张卡按 400 TFLOPs 算（示意）要 0.536 s',
      '通信约是计算的 0.23 倍',
      '跨节点约是 2.8 倍，TP 就成了瓶颈（本页算的）',
      '（本页推的）',
    ],
    ['bsh = 4096\\times8192 = 2^{25}', '2\\cdot\\tfrac{7}{8}', '8bsh\\tfrac{t-1}{t}', '72bsh^2(1 + s/6h)', '2.144\\times10^{14}', '72bsh^2(1 + s/6h)/t', '\\tfrac{t-1}{9h(1 + s/6h)}'],
  );

  const cmp = q(page, 'compare');
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  await has(
    cmp,
    [
      '在图上看。',
      '（2205.05198 v1 §4.2.2 写成',
      '表里没有算。不切时不通信。',
      '（16 位的激活、1 字节的 dropout mask）',
      '整个是不切时的',
      '2205.05198 v1 §6.1 说序列并行和选择性重算各把激活砍掉约一半，合起来不到只加 TP（式 (2)）时的 20%。',
    ],
    ['h\\to 4h', 's\\times b\\times \\tfrac{4h}{t}', '\\tfrac{s}{t}\\times b\\times h', '24sbh', '5as^2b', '10sbh', '5as/h = 80'],
  );
  // 「在图上看」读到的三格（公式换回 $TeX$）
  const look = await flat(cmp.locator('li', { hasText: '在图上看。' }));
  expect(look).toContain(
    '每层不切是 $114\\,sbh$，约 2.87 GB；只加 TP 是 $23\\,sbh$，约 0.579 GB；加上序列并行是 $14.25\\,sbh$，约 0.359 GB（1 GB 按 $10^9$ 字节，本页算的，测试核对了）',
  );

  await has(
    q(page, 'degree'),
    [
      '2104.04473 v5 §3.2 的 Takeaway #1 说',
      'TP 的度等于一台的卡数（8）时最快',
      '§3.3.2 给的理由是 TP 每个 micro-batch 都要 all-reduce',
      '到 20B 左右都好用',
      '的四个模型（22B 到 1T）都取',
      '（本页推的，三篇论文都没有写这条）',
      '附录 D.1',
      '50,257 补到 51,200，8 路时每张卡 6,400',
      'Takeaway #2',
      '共 512 张 V100（附录 B.1）',
      '节点内 TP、节点间 FSDP 的组合见「ZeRO-1/2/3 与 FSDP」那一页。',
      '每步同步权重时要重新切分，见「RL 训练框架：verl、OpenRLHF、slime 与 AReaL 的架构」那一页。',
      'torch 2.12.0 和 2.15.0 的 torch.distributed.tensor.parallel 用 parallelize_module',
      'ColwiseParallel 把 nn.Linear 的权重',
      '切成 Shard(0)，就是本页按列切',
      'RowwiseParallel 切成 Shard(1)',
      'SequenceParallel 管 nn.LayerNorm、nn.Dropout 和 RMSNorm 那一段',
      '文档说目前只支持交叉熵',
    ],
    ['128\\times8 = 1024', 't\\cdot p', '\\text{out}\\times\\text{in}'],
  );
  const hw = q(page, 'handwrite');
  await has(
    hw,
    [
      'def tp_mlp(x, a, b, t):',
      'return sum(parts)  # g：all-reduce',
      'def vocab_parallel_ce(logits, targets):',
      'm = np.max([l.max(axis=1) for l in logits], axis=0)  # all-reduce，取最大值',
      'return np.log(sums) - pred',
      '_VocabParallelCrossEntropy（commit 4be0120f）',
      'k <= v',
      'GeLU 放到求和之后（只有',
      '有一列 logit 加了 1000，目标落在每段的第一个和最后一个词上',
      '交叉熵 3 次、每次',
    ],
    ['n = sb', 'iV/t', 't = 1'],
  );

  const code = page.locator('figure.ac');
  await expect(code.locator('.ac__file')).toHaveText('solutions/distributed/tensor_parallel.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def tp_mlp(x, a, b, t, comm):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(4); // 3 个 @step，加上第 1 步之前 tp_mlp 的开头
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await has(code, [
    'xs = [x] * t  # f 的前向是恒等，每张卡都有完整的 X',
    'dxs.append(du_i @ a_i.T)  # 只是 dX 的一个部分和',
    "m = all_reduce([l.max(axis=1) for l in logits], comm, op='max')",
    'k = targets - i * v  # 目标在这一段词表里的下标',
    'return [np.log(s) - p for s, p in zip(sums, pred)]',
  ]);
  // region 外的名字：代码里不显示，「手撕」一节的文字逐个点到
  const HIDDEN = [
    '_check_int', '_check_ranks', '_check_axis0', '_check_mlp', '_check_dz', '_check_ids', '_check_ce', 'GELU_C', 'gelu_grad', 'ring_volume', 'all_gather', 'reduce_scatter',
    'vocab_parallel_embedding', 'sp_mlp', 'pad_vocab', 'tp_comm_bytes', 'layer_activation_bytes', '_GspBar', 'make_weights', 'shard_weights', '_attention', 'dense_layer', 'tp_layer',
  ];
  const hand = page.locator('.prose p', { hasText: '本页的手撕题。' });
  for (const name of HIDDEN) {
    await expect(code, name).not.toContainText(`def ${name}`);
    await expect(hand, name).toContainText(name);
  }
  for (const t of ['def _num', 'def _js', 'def gelu(', 'class Comm', 'def all_reduce', 'class _F(', 'class _G(', 'class _Gsp(', 'WEIGHTS = (', 'COLUMN = (', 'ROW = ('])
    await expect(code, t).not.toContainText(t);
  for (const t of ['WEIGHTS', 'COLUMN', 'ROW', '_F', '_G', '_Gsp', 'Comm', 'all_reduce', 'gelu']) await expect(hand, t).toContainText(t);

  const prose = page.locator('.prose');
  await expect(prose.locator('mark')).toHaveCount(1);
  await has(
    prose,
    [
      'ring 上每张卡发多少，见「集合通信与数据并行：通信原语、all-reduce 的算法与 DDP 的分桶」那一页。',
      '节点内 TP 加节点间 FSDP 的组合，见「ZeRO-1/2/3 与 FSDP」那一页。',
      '每步要重新切分权重，见「RL 训练框架：verl、OpenRLHF、slime 与 AReaL 的架构」那一页。',
      '是 LayerNorm 的输出，不是本页的 GeLU 的输出',
      '2104.04473 的 Takeaway #1 用',
      '「参数量与 FLOPs（6ND）」那一页用',
      '「ZeRO-1/2/3 与 FSDP」那一页的',
      '「FFN 与 GLU 变体（SwiGLU）」那一页的',
      '「Batch 大小与梯度噪声尺度：临界 batch 与换 batch 的规则」那一页的',
      '1909.08053 v4 附录 B.2 说，并行块外面（残差路径上）的 dropout 每张卡用同一个种子',
      '这就是 2104.04473 v5 §3.2 的式子。',
      '这三次 all-reduce 是 Megatron-LM 的 _VocabParallelCrossEntropy（commit 4be0120f）的做法。',
      '填 0 是同一份代码的 VocabParallelEmbedding。',
      '只用 numpy、torch、math 和标准库的 numbers、decimal。',
      '三次 all-reduce 各是',
      '和直接查表逐位一样、只 all-reduce 一次',
      '（读源码，不起进程组）',
      '守卫的两侧，不改调用者的数组；对比题、计算题里的数和词表补齐的 51,200。',
    ],
    [
      'Y_i &= \\mathrm{GeLU}(XA_i)',
      'Z &= \\mathrm{Dropout}\\Big(\\sum_{i=1}^{t} Y_iB_i\\Big)',
      'dU_i &= (dZ\\,B_i^\\top)\\odot\\mathrm{GeLU}\'(U_i)',
      'dB_i &= Y_i^\\top dZ',
      'dA_i &= X^\\top dU_i',
      'dX &= \\sum_{i=1}^{t} dU_iA_i^\\top',
      '8bsh\\,\\frac{t-1}{t}',
      '\\frac{t-1}{9h\\,(1 + s/6h)}',
      '\\text{loss} = \\log\\sum_{j=1}^{V} e^{z_j - m} - (z_y - m)',
      '11sbh + 5as^2b',
      '19sbh',
      'sbh\\Big(10 + \\frac{24}{t} + \\frac{5as}{ht}\\Big)',
      '\\frac{sbh}{t}\\Big(34 + \\frac{5as}{h}\\Big)',
      '\\sqrt{2/\\pi}',
      'g_{\\text{sp}}',
      '\\bar f',
    ],
  );
  // 2026 年 6 月以后的论文哪里都没有（本页不需要）
  await expect(page.locator('main')).not.toContainText(WINDOW_RE);
});

test('rl-frameworks and collectives-ddp list it as related both ways, rl-frameworks and zero-fsdp point here, TP links here from other pages, and it is the third page of the module', async ({ page }) => {
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['collectives-ddp', 'rl-frameworks']);
  const CASES = [
    ['rl-gym/rl-frameworks/', '#interview', true, '张量并行怎样按列、按行切一层的矩阵', `，见${TITLE}。`],
    ['distributed/zero-fsdp/', '#interview', false, '张量并行每层怎样切、通信多少', `，见${TITLE}。`],
  ] as const;
  for (const [p, where, listed, head, tail] of CASES) {
    await page.goto(p);
    await expect(page.locator('#related a[href$="distributed/tensor-parallel/"]'), p).toHaveCount(listed ? 1 : 0);
    await expect(page.locator(where).filter({ hasText: head }).filter({ hasText: tail }), p).toHaveCount(1);
  }
  await page.goto('distributed/collectives-ddp/');
  await expect(page.locator('#related a[href$="distributed/tensor-parallel/"]')).toHaveCount(1);
  // 别的页上 TP 的弹出框链到本页
  await page.goto('transformer/attention-variants/');
  await expect(page.locator('#gl-tp .gl-pop__link')).toHaveAttribute('href', /distributed\/tensor-parallel\/$/);
  await expect(page.locator('#gl-tp .gl-pop__link')).toHaveText('→ 详解：张量并行与序列并行：Megatron 的列切、行切与 SP');
  await page.goto('distributed/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 3)).toEqual(['collectives-ddp', 'zero-fsdp', 'tensor-parallel']);
  await expect(page.locator('article[data-topic="tensor-parallel"]')).toContainText('6 道面试题 · 含手撕');
  // 首页的「分布式训练 / Infra」卡片：3 个知识点、6 + 6 + 6 = 18 道题
  await page.goto('');
  await expect(page.locator('a[data-module="distributed"]')).toContainText('3 个知识点 · 18 题');
});
```

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/tensor-parallel.spec.ts`
Expected：`138 page(s) built`；`8 failed`（页面还不存在）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/distributed/tensor-parallel.mdx`（`updated` 换成实施当天）：

````markdown
---
title: 张量并行与序列并行：Megatron 的列切、行切与 SP
module: distributed
order: 3
summary: 张量并行把一层里的矩阵切到 t 张卡上一起算。MLP 的第一个矩阵按列切，每张卡各自做 GeLU，第二个按行切，两个矩阵乘法之间不用通信，只在块的出口把部分和 all-reduce 一次；attention 按 head 切。Megatron 的 f 前向恒等、反向 all-reduce，g 反过来，一层前向、反向各 2 次 all-reduce，每张卡每层每个 micro-batch 发 8bsh(t − 1)/t 个元素，2104.04473 建议 TP 用到一台服务器的卡数为止。词表也按段切，交叉熵只交换每个位置的几个数。序列并行把 TP 没切的 LayerNorm 和 dropout 按序列切开，all-reduce 换成 reduce-scatter 和 all-gather，通信量不变，每层的激活降到不切的 1/t。
keyPoints:
  - 'MLP 先列后行（1909.08053 v4 §3）：$Y = \mathrm{GeLU}(XA)$、$Z = \mathrm{Dropout}(YB)$。$A$ 按列切，每张卡各自做 GeLU（式 (3)）；按行切时 GeLU 之前要先把 $X_iA_i$ 加起来，多一次同步（式 (2)）。$B$ 按行切，直接吃本卡 GeLU 的输出，块的出口 all-reduce 一次把部分和加起来。attention 的 Q、K、V 按 head 切，输出投影按行切。'
  - '$f$ 和 $g$（1909.08053 v4 图 3）：$f$ 前向是恒等、反向 all-reduce，放在并行块的入口；$g$ 前向 all-reduce、反向是恒等，放在出口。一层前向、反向各 2 次 all-reduce，图 4 说一共 4 次；每次 $bsh$ 个元素，按 ring 每张卡每层每个 micro-batch 发 $8bsh\tfrac{t-1}{t}$ 个（2104.04473 v5 §3.2，v3 起才有这句）。LayerNorm、dropout 和残差在每张卡上重复做。'
  - '词表并行（1909.08053 v4 §3、§5.1）：嵌入按词表切成 $t$ 段，输入嵌入之后 all-reduce 一次；输出层和交叉熵合在一起，通信降到 $b\times s$，不收集 $b\times s\times V$ 的 logits。`Megatron-LM` 的代码（commit 4be0120f）是三次 $b\cdot s$ 大小的 all-reduce，最大值、目标的 logit 和指数和。每张卡上的词表补到 128 的倍数，8 路时 50,257 补到 51,200。'
  - '序列并行（2205.05198 v1 §4.2.2）：TP 没切的 LayerNorm 和 dropout 按序列切开，进出并行块的 all-reduce 换成 all-gather 和 reduce-scatter（论文把 1909.08053 的 $g$ 改叫 $\bar f$，新的 $g$、$\bar g$ 是这两个，本页写成 $g_{\text{sp}}$、$\bar g_{\text{sp}}$）。ring all-reduce 就是 reduce-scatter 加 all-gather，论文说通信量不变；反向为省显存多一次 all-gather（和计算重叠），§6.2 实测 reduce-scatter 加 all-gather 比一次 all-reduce 慢。'
  - '激活和 TP 的度：每层的激活不切时是 $sbh(34 + 5as/h)$ 字节，只加 TP 是 $sbh(10 + 24/t + 5as/(ht))$，加上序列并行是 $\tfrac{sbh}{t}(34 + 5as/h)$（2205.05198 v1 式 (1)、(2)、(4)）。TP 每个 micro-batch 都要 all-reduce，2104.04473 v5 的 Takeaway #1 说 TP 一般用到一台服务器的卡数为止，§5.4.1 在每台 8 张 A100 的服务器上 $t = 8$ 时最快。'
stats:
  - { value: "4 次", label: "一层前向、反向一共的 all-reduce（1909.08053 v4 图 4，每次 b·s·h 个元素）" }
  - { value: "1/t", label: "TP 加序列并行时，每层的激活是不切时的几分之一（2205.05198 v1 式 (4)）" }
  - { value: "76%", label: "1909.08053 摘要：8.3B 在 512 张 V100 上（8 路 TP、64 路数据并行）相对 39 TFLOPs 的单卡基线的扩展效率；§5.1 和图 5 写的是 74%" }
questions:
  - id: tp-mlp-split
    type: 概念
    q: 张量并行怎样切 Transformer 一层里的 MLP 和 attention？MLP 的第一个矩阵为什么按列切、第二个按行切，反过来会怎样？一层要通信几次，SwiGLU 拼起来的矩阵怎样切？
    a: |
      - **MLP。** 1909.08053 v4 §3 的 MLP 是 $Y = \mathrm{GeLU}(XA)$、$Z = \mathrm{Dropout}(YB)$（后一个写在图 3a 里）。$A$ 按列切成 $[A_1, \dots, A_t]$，第 $i$ 张卡算 $XA_i$ 再各自做 GeLU，得到 $Y_i = \mathrm{GeLU}(XA_i)$（式 (3)），中间不用同步。$B$ 按行切成 $[B_1; \dots; B_t]$，第 $i$ 张卡直接用自己的 $Y_i$ 算 $Y_iB_i$，它是 $YB$ 的一个部分和，dropout 之前 all-reduce 一次把它们加起来。
      - **反过来。** $A$ 按行切、$X$ 按列切（式 (2)）时每张卡得到 $X_iA_i$，GeLU 不是线性的，$\mathrm{GeLU}(X_1A_1 + X_2A_2) \ne \mathrm{GeLU}(X_1A_1) + \mathrm{GeLU}(X_2A_2)$，GeLU 之前就要同步一次。先列后行，两个矩阵乘法之间没有通信，第二个矩阵直接吃本卡的输出。
      - **attention。** Q、K、V 的投影按列切，矩阵乘法按 head 落在各张卡上，每个 head 的 attention 在一张卡上算完，不用通信；输出投影按行切，直接吃这些 head 的输出，之后和 MLP 一样 all-reduce 一次（§3）。每张卡的 head 数要是整数，$a$ 要能被 $t$ 整除（本页推的；三篇论文都没有写这条，2104.04473 v5 表 1 里 $t > 1$ 的配置都满足）。GQA、MQA 的 KV head 在 TP 下怎样分到各卡，见「MHA / MQA / GQA / MLA」那一页。
      - **一层几次。** MLP 和 attention 各在前向 all-reduce 一次、反向一次，一层前向 2 次、反向 2 次，1909.08053 v4 图 4 说一共 4 次。LayerNorm、dropout 和残差不切，每张卡重复算，LayerNorm 的参数各存一份（§3）。
      - **SwiGLU。** gate 和 up 常拼成一个矩阵、做一次矩阵乘法，见「FFN 与 GLU 变体（SwiGLU）」那一页（那一页的 $h$ 是 FFN 的中间维度）。TP 下不能把拼好的矩阵直接按列切成 $t$ 段，$t$ 是偶数时那样前一半的卡只拿到 gate、后一半只拿到 up；第 $i$ 张卡要拿 gate 的第 $i$ 组列和 up 的第 $i$ 组列，才能在本卡上做逐元素的乘积（本页推的，本页的测试核对了两种切法）。
  - id: tp-operators
    type: 概念
    q: Megatron 的 $f$ 和 $g$ 是什么，$f$ 的反向为什么要 all-reduce？序列并行把它们换成了什么，为什么说通信量不变，实测呢？
    a: |
      - **f 和 g。** 1909.08053 v4 图 3 的说明：$f$ 前向是恒等、反向 all-reduce，$g$ 前向 all-reduce、反向是恒等，两者共轭。$f$ 在 attention、MLP 两个并行块的入口，$g$ 在出口；代码 1 的 $f$ 只有几行，forward 返回输入，backward 对梯度做 all-reduce。
      - **f 的反向。** 每张卡都用完整的 $X$ 算 $XA_i$，$X$ 的梯度是 $t$ 张卡的贡献之和 $dX = \sum_i dU_iA_i^\top$（$U_i = XA_i$），每张卡只有自己那一项，所以要 all-reduce。少了这一次，每张卡往前传的只是一个部分和（本页的测试核对了，只用一张卡的部分和时 $dX$ 差得很远）。权重的梯度 $dA_i = X^\top dU_i$、$dB_i = Y_i^\top dZ$ 只用本卡的东西，不用通信。$g$ 反过来，前向要把部分和加起来，反向时每张卡拿到的 $dZ$ 都一样，直接用。
      - **名字。** 2205.05198 v1 把这两个算子叫 $f$ 和 $\bar f$（$\bar f$ 就是这里的 $g$），把 $g$、$\bar g$ 留给序列并行，$g$ 前向 all-gather、反向 reduce-scatter，$\bar g$ 反过来（图 5）。本页用 1909.08053 的 $f$、$g$，序列并行的两个写成 $g_{\text{sp}}$、$\bar g_{\text{sp}}$。
      - **序列并行换了什么。** LayerNorm 和 dropout 沿序列各算各的，2205.05198 v1 §4.2.2 把这一段按 $s$ 切到 $t$ 张卡上。进入并行块之前要完整的输入，$g_{\text{sp}}$ 沿序列 all-gather；出来时部分和要相加、再按序列切开，$\bar g_{\text{sp}}$ 用一次 reduce-scatter 同时做这两件事。一层前向、反向一共 4 次 all-gather 和 4 次 reduce-scatter，只加 TP 时是 4 次 all-reduce。
      - **通信量为什么不变。** ring all-reduce 就是一次 reduce-scatter 加一次 all-gather，论文由此说两者用的带宽一样，序列并行不增加通信。按 ring 算每张卡发的元素数，$bsh$ 个元素的 all-reduce 是 $2\tfrac{t-1}{t}bsh$，reduce-scatter 和把各卡的 $bsh/t$ 收齐的 all-gather 各是 $\tfrac{t-1}{t}bsh$（本页的测试核对了一层的总量相同）。
      - **代价。** 为了省显存，第一个矩阵乘法的输入（LayerNorm 的输出，2205.05198 记作 $Y$）只存本卡那一段，反向时再 all-gather 一次，论文把它和算这个输入的梯度重叠起来；这一次不在「4 次和 4 次」里（本页的读法）。§6.2 说数据量一样，reduce-scatter 加 all-gather 却比一次 all-reduce 慢；表 4（22B 的一层，$t = 8$）里只加序列并行时前向从 7.7 ms 降到 7.2 ms（LayerNorm 和 dropout 只算 $1/t$ 的数据），前向加反向从 19.6 ms 降到 19.0 ms。论文说序列并行主要的好处是省下的激活显存。
  - id: tp-calc
    type: 计算
    q: 一个 80 层、$h = 8192$ 的模型，$s = 4096$、$b = 1$，BF16，$t = 8$ 做张量并行。一个 micro-batch 里每张卡要发多少字节？整层重算时呢？按 NVLink 每张卡 300 GB/s、跨节点每张卡 25 GB/s，通信各要多久，和这张卡上的计算比呢？
    a: |
      - **一次 all-reduce。** 每次 all-reduce 的张量是 $bsh = 4096\times8192 = 2^{25}$ 个元素，BF16 是 64 MiB。ring 上每张卡发它的 $2\cdot\tfrac{7}{8}$ 倍，112 MiB。
      - **每层和整个模型。** 每层前向、反向各 2 次，448 MiB，正是 2104.04473 v5 §3.2 的 $8bsh\tfrac{t-1}{t}$ 个元素乘 2 字节；80 层是 35 GiB。整层重算时，重算的前向又过两个 $g$，每层 6 次、672 MiB，80 层 52.5 GiB（本页推的；§3.2 的式子不含这两次）。
      - **时间。** 按示意的带宽（本页的取法），NVLink 每张卡 300 GB/s 时 35 GiB 要 0.125 s，跨节点每张卡 25 GB/s（一张 200 Gbps 的网卡）时约 1.5 s。2104.04473 v5 的集群每台 8 张 A100，配 8 张 200 Gbps 的 InfiniBand 网卡。
      - **和计算比。** 每层前向加反向约 $72bsh^2(1 + s/6h)$ 次浮点运算（2205.05198 v1 式 (7) 去掉词表那一项，不算重算），每张卡做 $1/t$，80 层合计 $2.144\times10^{14}$；每张卡按 400 TFLOPs 算（示意）要 0.536 s。NVLink 上通信约是计算的 0.23 倍，还能和计算重叠一部分；跨节点约是 2.8 倍，TP 就成了瓶颈（本页算的）。
      - **规律。** 每张卡每层通信 $8bsh\tfrac{t-1}{t}$ 个元素、计算 $72bsh^2(1 + s/6h)/t$ 次浮点运算，两者之比是 $\tfrac{t-1}{9h(1 + s/6h)}$（本页推的）。$t$ 越大，每次浮点运算要通信的越多，$h$ 越大越少；$t$ 加倍时每张卡的计算减半，通信却几乎不变。
  - id: tp-compare
    type: 对比
    q: 对照本页「图示」一节，不切、只加 TP、TP 加序列并行时，每张卡上 LayerNorm 的输入和 MLP 的中间激活各多大，每层怎样通信、通信多少，每层存多少激活？GPT-3 175B 的形状、$t = 8$ 时各是多少？
    a: |
      - **形状。** 不切时 LayerNorm 的输入是 $s\times b\times h$，MLP 的中间激活（$h\to 4h$ 那个矩阵乘法的输出，GeLU 的输入和输出也是这个形状）是 $s\times b\times 4h$。只加 TP 时 $A$ 按列切，中间激活每张卡是 $s\times b\times \tfrac{4h}{t}$，LayerNorm 的输入仍是完整的 $s\times b\times h$，每张卡重复算。加上序列并行，LayerNorm 和 dropout 那一段每张卡只有 $\tfrac{s}{t}\times b\times h$，中间激活和只加 TP 时一样（2205.05198 v1 §4.2.2 写成 $X^s_i$、$Z^h_i$，形状是本页按它的切法写的）。
      - **通信。** 只加 TP 时每层前向、反向各 2 次 all-reduce（表里的 4 次），序列并行换成前向、反向各 2 次 all-gather 和 2 次 reduce-scatter，按 ring 每张卡每层每个 micro-batch 都是 $8bsh\tfrac{t-1}{t}$ 个元素；序列并行为省显存在反向多做的那次 all-gather，表里没有算。不切时不通信。
      - **激活。** 每层每个 micro-batch 存的字节数照 2205.05198 v1 的式 (1)、(2)、(4)（16 位的激活、1 字节的 dropout mask）。只加 TP 时 attention 和 MLP 块里的 $24sbh$ 和 $5as^2b$ 除以 $t$，LayerNorm、两个块的输入和两个 dropout mask 的 $10sbh$ 不除，$t$ 再大也降不到 $10sbh$ 以下；加上序列并行，这 $10sbh$ 也除以 $t$，整个是不切时的 $1/t$。
      - **在图上看。** GPT-3 175B 的形状（$s = 2048$、$b = 1$、$h = 12288$、$a = 96$，$5as/h = 80$）、$t = 8$ 时，每层不切是 $114\,sbh$，约 2.87 GB；只加 TP 是 $23\,sbh$，约 0.579 GB；加上序列并行是 $14.25\,sbh$，约 0.359 GB（1 GB 按 $10^9$ 字节，本页算的，测试核对了）。2205.05198 v1 §6.1 说序列并行和选择性重算各把激活砍掉约一半，合起来不到只加 TP（式 (2)）时的 20%。
  - id: tp-degree
    type: 开放
    q: 给一个模型定张量并行的度 $t$，要看什么？为什么一般不跨节点？词表和 head 数有什么约束，和数据并行、FSDP、RL 框架怎样配合，`torch` 里怎样写？
    a: |
      - **不跨节点。** 2104.04473 v5 §3.2 的 Takeaway #1 说，用每台有若干张 GPU 的服务器时，TP 一般用到一台的卡数为止，更大的模型再跨服务器用流水线并行。§5.4.1 在每台 8 张 A100 的服务器上测，TP 的度等于一台的卡数（8）时最快。§3.3.2 给的理由是 TP 每个 micro-batch 都要 all-reduce，数据并行一个 batch 才做一次；每层的矩阵切成 $t$ 份以后变小，GPU 不一定跑得满。§1 说只用 TP 时在这种服务器上到 20B 左右都好用，再大就要跨服务器，all-reduce 走比 NVLink 慢的链路。2205.05198 v1 的四个模型（22B 到 1T）都取 $t = 8$。
      - **形状的约束。** 每张卡上的 head 数和 FFN 的宽度都要是整数，$a$ 和 $4h$ 要能被 $t$ 整除（本页推的，三篇论文都没有写这条）。$t$ 大了每张卡的矩阵变窄，1909.08053 v4 附录 D.1 也说 head 多了以后 attention 里的矩阵乘法变小、扩展效率略降。
      - **词表。** 1909.08053 v4 §5.1 说每张卡上的词表最好是 128 的倍数，logits 的矩阵乘法才高效；它最多用 8 路，就把词表补到 $128\times8 = 1024$ 的倍数，50,257 补到 51,200，8 路时每张卡 6,400。2104.04473 v5 的模型都用 51,200。
      - **和数据并行、FSDP。** 2104.04473 v5 的 Takeaway #2 说，模型并行的总度 $t\cdot p$ 取到参数和中间状态放得下为止，再用数据并行扩到更多卡。1909.08053 的 8.3B 是 8 路 TP 加 64 路数据并行，共 512 张 V100（附录 B.1）。节点内 TP、节点间 FSDP 的组合见「ZeRO-1/2/3 与 FSDP」那一页。
      - **RL 训练。** 训练端按 FSDP 或 Megatron 的方式切，推理引擎按自己的张量并行切，每步同步权重时要重新切分，见「RL 训练框架：verl、OpenRLHF、slime 与 AReaL 的架构」那一页。
      - **`torch`。** `torch` 2.12.0 和 2.15.0 的 `torch.distributed.tensor.parallel` 用 `parallelize_module` 给每个子模块套一种切法。`ColwiseParallel` 把 `nn.Linear` 的权重（$\text{out}\times\text{in}$）切成 `Shard(0)`，就是本页按列切 $A$；`RowwiseParallel` 切成 `Shard(1)`，按行切 $B$；`SequenceParallel` 管 `nn.LayerNorm`、`nn.Dropout` 和 RMSNorm 那一段；`loss_parallel` 在 logits 按类别那一维切开时算交叉熵，文档说目前只支持交叉熵。
  - id: tp-handwrite
    type: 手撕
    q: 手撕：用 NumPy 模拟 $t$ 张卡，写列切加行切的 MLP 和它的反向，再写词表并行的交叉熵；怎样验证它们和不切的一样？
    a: |
      - **代码。**

        ```python
        import numpy as np

        def gelu(x):
            return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))

        def tp_mlp(x, a, b, t):
            a_cols = np.split(a, t, axis=1)
            b_rows = np.split(b, t, axis=0)
            parts = [gelu(x @ a_i) @ b_i for a_i, b_i in zip(a_cols, b_rows)]
            return sum(parts)  # g：all-reduce

        def vocab_parallel_ce(logits, targets):
            v = logits[0].shape[1]
            rows = np.arange(len(targets))
            m = np.max([l.max(axis=1) for l in logits], axis=0)  # all-reduce，取最大值
            pred, sums = 0.0, 0.0
            for i, l in enumerate(logits):
                z = l - m[:, None]
                k = targets - i * v
                mine = (k >= 0) & (k < v)
                hit = np.where(mine, z[rows, np.where(mine, k, 0)], 0.0)
                pred = pred + hit  # all-reduce，求和
                sums = sums + np.exp(z).sum(axis=1)  # all-reduce，求和
            return np.log(sums) - pred
        ```

      - **要点。** $A$ 按列切、每张卡各自做 GeLU，$B$ 按行切，只在最后求和（$g$）；反向时权重的梯度各卡自己算，$X$ 的梯度是各卡部分和的 all-reduce（$f$）。交叉熵先用取最大值的 all-reduce 拿到全局的最大值，指数才不会溢出；目标的 logit 只在拥有它的那张卡上不是 0，别的卡贡献 0，再求和；指数和也求和。三次都只有 $n = sb$ 个数，和 `Megatron-LM` 的 `_VocabParallelCrossEntropy`（commit 4be0120f）一样。
      - **易错。** 每张卡减自己那段的最大值，各卡的指数和就乘了不同的数、加不到一起；目标的下标忘了减本卡的偏移 $iV/t$，或者把边界写成 `k <= v`；GeLU 放到求和之后（只有 $t = 1$ 时对）；$f$ 的反向漏了 all-reduce，每张卡往前传的梯度只有自己那一项。
      - **怎样验证。** 本页的测试在 float64 下和不切的 MLP、`torch` 的自动求导（`torch` 2.12.0 和 2.15.0）比，$t$ 取 1、2、4、8；交叉熵和 `torch.nn.functional.cross_entropy` 比，有一列 logit 加了 1000，目标落在每段的第一个和最后一个词上。再数通信，MLP 前向 1 次 all-reduce，交叉熵 3 次、每次 $n$ 个数；一层（attention 按 head 切加 MLP）前向、反向各 2 次 all-reduce，序列并行时前向、反向各 2 次 all-gather 和 2 次 reduce-scatter，按 ring 算的通信量一样。
papers:
  - { title: "Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism", arxiv: "1909.08053", year: 2019 }
  - { title: "Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM", arxiv: "2104.04473", year: 2021 }
  - { title: "Reducing Activation Recomputation in Large Transformer Models", arxiv: "2205.05198", year: 2022 }
related: [collectives-ddp, rl-frameworks]
reviewed: false
updated: 2026-12-22
---

import Compare from '@/components/compare/Compare.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';

## 直觉

一层的矩阵太大、一张卡放不下或算得太慢时，可以把矩阵切开，让几张卡各算一部分。<mark>MLP 的第一个矩阵按列切、第二个按行切，每张卡各自做 GeLU，两个矩阵乘法之间不用通信，只在块的出口把部分和 all-reduce 一次；attention 按 head 切也是这样。一层前向、反向各 2 次 all-reduce，每张卡每层每个 micro-batch 发 $8bsh\tfrac{t-1}{t}$ 个元素，所以张量并行一般只在一台服务器的几张卡之间做。</mark>

TP 不切的 LayerNorm、dropout 和残差在每张卡上重复做，它们的激活不随 $t$ 变小。序列并行把这一段按序列切开，进出并行块时的 all-reduce 换成 all-gather 和 reduce-scatter，按 ring 算通信量不变，每层的激活降到不切时的 $1/t$。词表也按段切，交叉熵只交换每个位置的几个数，不收集整个 logits。

all-reduce、all-gather、reduce-scatter 各是什么、ring 上每张卡发多少，见「集合通信与数据并行：通信原语、all-reduce 的算法与 DDP 的分桶」那一页。按数据并行切模型状态、节点内 TP 加节点间 FSDP 的组合，见「ZeRO-1/2/3 与 FSDP」那一页。RL 训练时训练端和推理引擎的切法不同、每步要重新切分权重，见「RL 训练框架：verl、OpenRLHF、slime 与 AReaL 的架构」那一页。

## 图示

<Compare
  label="不切、只加 TP、TP 加序列并行时，每张卡上 LayerNorm 的输入和 MLP 的中间激活、每层的通信和每层的激活"
  corner="切法"
  columns={[
    { label: 'LayerNorm 的输入' },
    { label: 'MLP 的中间激活', hl: 'col' },
    { label: '每层的通信', hl: 'comm' },
    { label: '每层的激活（字节）', key: true },
  ]}
  rows={[
    { name: '不切', cells: ['$s\\times b\\times h$', '$s\\times b\\times 4h$', '无', '$sbh(34 + \\tfrac{5as}{h})$'] },
    { name: 'TP', cells: ['$s\\times b\\times h$', '$s\\times b\\times \\tfrac{4h}{t}$', '4 次 all-reduce', '$sbh(10 + \\tfrac{24}{t} + \\tfrac{5as}{ht})$'] },
    { name: 'TP + SP', cells: ['$\\tfrac{s}{t}\\times b\\times h$', '$s\\times b\\times \\tfrac{4h}{t}$', '4 次 all-gather、4 次 reduce-scatter', '$\\tfrac{sbh}{t}(34 + \\tfrac{5as}{h})$'] },
  ]}
>
  <Fragment slot="caption">

每一格是一个 micro-batch 在一张卡上的量，$t$ 是张量并行的度，$t = 1$ 时三行一样。形状按 2205.05198 v1 的 $s\times b\times h$ 排；「MLP 的中间激活」是 $h\to 4h$ 那个矩阵乘法的输出（GeLU 的输入和输出也是这个形状），attention 的 Q、K、V 按 head 切，每张卡也是 $1/t$。TP 一行照 1909.08053 v4 §3，TP + SP 一行照 2205.05198 v1 §4.2.2，那里把分到第 $i$ 张卡的部分写成 $X^s_i$（按 $s$ 切）、$Z^h_i$（按 $h$ 切），形状是本页按它的切法写的。

「每层的通信」一列是一层 attention 加 MLP 在前向、反向里的集合通信，前向、反向各占一半（1909.08053 v4 图 4、2205.05198 v1 §4.2.2），不含嵌入和交叉熵。按 ring 算，只加 TP 时每张卡每层发 $8bsh\tfrac{t-1}{t}$ 个元素，乘上每个元素的字节数（BF16 是 2）就是字节；这是 2104.04473 v5 §3.2 写的（v3 起才有这句），2205.05198 v1 说序列并行用的带宽和它一样。序列并行为省显存在反向多做的一次 all-gather、整层重算时重算的前向多做的两次 all-reduce，表里和这个数都没有算。

「每层的激活」一列是 2205.05198 v1 的式 (1)、(2)、(4)，按 16 位的激活、1 字节的 dropout mask 算，不重算。底色突出的这一列是三行的分别，只加 TP 时 LayerNorm、dropout 和两个块的输入共 $10sbh$ 不随 $t$ 变小，加上序列并行以后整个是不切时的 $1/t$。指着「MLP 的中间激活」或「每层的通信」一格，本页「手撕」一节的代码里对应的行会亮起来。本页「手撕」一节的测试核对了每一格，形状、通信的次数和通信量用模拟，激活和式子对上。

  </Fragment>
</Compare>

## 推导

**记号。** $s$ 是序列长度，$b$ 是 micro-batch 的大小，$h$ 是隐藏维度，$a$ 是 attention 的 head 数，$L$ 是层数，$V$ 是词表的大小，$t$ 是张量并行的度（一组里的卡数），$p$ 是流水线并行的度；1909.08053 把隐藏维度记作 $H$、词表记作 $v$，2205.05198 的词表也是 $v$。$X$ 是一个并行块的输入，形状 $s\times b\times h$（本页的代码把 $sb$ 个 token 排成 $n = sb$ 行）；$A$（$h\times 4h$）、$B$（$4h\times h$）是 MLP 的两个矩阵；$U_i = XA_i$ 是第 $i$ 张卡上 GeLU 的输入，$Y$ 是 GeLU 的输出，$Z$ 是 MLP 的输出；下标 $i$ 表示第 $i$ 张卡上的那一片，$A_i$ 是 $A$ 的第 $i$ 组列，$B_i$ 是 $B$ 的第 $i$ 组行。$dX$、$dU_i$、$dZ$ 这样的写法是 loss 对它们的梯度，$\odot$ 是逐元素乘，$\mathrm{GeLU}'$ 是 GeLU 的导数。$f$、$g$ 是 1909.08053 的两个算子，2205.05198 把它们记作 $f$、$\bar f$，它的 $g$、$\bar g$ 是序列并行的两个算子，本页写成 $g_{\text{sp}}$、$\bar g_{\text{sp}}$；2205.05198 的 $Y$ 是 LayerNorm 的输出，不是本页的 GeLU 的输出；2104.04473 的 Takeaway #1 用 $g$ 表示一台服务器上的卡数，本页写成文字。$z_j$ 是一个位置上第 $j$ 个词的 logit，$y$ 是目标词的 id，$m$ 是这个位置所有 logit 的最大值。「参数量与 FLOPs（6ND）」那一页用 $d$ 表示隐藏维度、$H$ 表示 head 数、$T$ 表示上下文长度、$N$ 表示参数量；「ZeRO-1/2/3 与 FSDP」那一页的 $N$ 是卡数、$\Psi$ 是参数量；「FFN 与 GLU 变体（SwiGLU）」那一页的 $h$ 是 FFN 的中间维度；「Batch 大小与梯度噪声尺度：临界 batch 与换 batch 的规则」那一页的 $B$ 是 batch 的大小，本页的 $B$ 是矩阵。

**MLP。** 1909.08053 v4 §3 先列后行：

$$
\begin{aligned}
Y_i &= \mathrm{GeLU}(XA_i) \\
Z &= \mathrm{Dropout}\Big(\sum_{i=1}^{t} Y_iB_i\Big)
\end{aligned}
$$

GeLU 逐元素，$\mathrm{GeLU}(XA)$ 的第 $i$ 组列就是 $\mathrm{GeLU}(XA_i)$；$YB$ 按 $B$ 的行分块，正好是 $t$ 个部分和，$g$ 的 all-reduce 把它们加起来。反向时：

$$
\begin{aligned}
dU_i &= (dZ\,B_i^\top)\odot\mathrm{GeLU}'(U_i) \\
dB_i &= Y_i^\top dZ \\
dA_i &= X^\top dU_i \\
dX &= \sum_{i=1}^{t} dU_iA_i^\top
\end{aligned}
$$

前三个只用本卡的东西，$dX$ 是 $t$ 个部分和，要 all-reduce，这就是 $f$ 的反向。1909.08053 v4 附录 B.2 说，并行块外面（残差路径上）的 dropout 每张卡用同一个种子，块里的 dropout 每张卡的种子不同。

**通信量。** 一次 all-reduce 的张量是 $bsh$ 个元素，ring 上每张卡发 $2\tfrac{t-1}{t}bsh$ 个，一层 4 次：

$$
8bsh\,\frac{t-1}{t}
$$

这就是 2104.04473 v5 §3.2 的式子。每张卡每层的计算约是 $72bsh^2(1 + s/6h)/t$ 次浮点运算（2205.05198 v1 式 (7)，前向加反向、不算词表），两者之比是

$$
\frac{8bsh\,(t-1)/t}{72bsh^2(1 + s/6h)/t} = \frac{t-1}{9h\,(1 + s/6h)}
$$

序列并行时，$bsh$ 个元素的部分和做 reduce-scatter，每张卡发 $\tfrac{t-1}{t}bsh$ 个；all-gather 把各卡的 $bsh/t$ 收齐，每张卡也发 $\tfrac{t-1}{t}bsh$ 个，一对正好是一次 all-reduce。

**交叉熵。** 第 $i$ 张卡有 logits 的第 $i$ 段，每个位置 $V/t$ 个数。对一个位置：

$$
\text{loss} = \log\sum_{j=1}^{V} e^{z_j - m} - (z_y - m)
$$

$m$、指数和、$z_y - m$ 都是每个位置一个数。$m$ 用取最大值的 all-reduce，指数和用求和的 all-reduce，$z_y - m$ 只在 $y$ 所在的那张卡上不是 0、别的卡贡献 0，也用求和的 all-reduce。1909.08053 v4 §3 只说把输出层和交叉熵合在一起、通信降到 $b\times s$；这三次 all-reduce 是 `Megatron-LM` 的 `_VocabParallelCrossEntropy`（commit 4be0120f）的做法。输入嵌入也按词表切，每张卡查自己那一段，id 不在这一段的位置填 0，再 all-reduce 一次；论文说要这一次 all-reduce，填 0 是同一份代码的 `VocabParallelEmbedding`。

**激活。** 2205.05198 v1 §4.1 数每层存的字节：attention 块 $11sbh + 5as^2b$，MLP 块 $19sbh$，两个 LayerNorm $4sbh$，合计是式 (1) 的 $sbh(34 + 5as/h)$。只加 TP 时，块里的 $24sbh$（Q 和 K 的 $4sbh$、V 的 $2sbh$、输出投影的输入 $2sbh$、GeLU 的输入 $8sbh$、第二个矩阵乘法的输入 $8sbh$）和 $5as^2b$ 都除以 $t$，剩下的 $10sbh$ 是两个 LayerNorm 的 $4sbh$、两个块的输入（Q、K、V 投影的输入和 MLP 的输入）各 $2sbh$ 和两个 dropout mask 各 $sbh$，得到式 (2)；序列并行把这 $10sbh$ 也除以 $t$，得到式 (4)：

$$
\begin{aligned}
&sbh\Big(10 + \frac{24}{t} + \frac{5as}{ht}\Big) \\
&\frac{sbh}{t}\Big(34 + \frac{5as}{h}\Big)
\end{aligned}
$$

## 手撕

NumPy 和 CPU 上的 `torch`，本页的手撕题。`tp_mlp` 是列切加行切的 MLP，`tp_mlp_backward` 是它的反向，`vocab_parallel_ce` 是词表并行的交叉熵；$t$ 张卡是一个长度为 $t$ 的列表，第 $i$ 个元素是第 $i$ 张卡上的数组。文件开头的 `all_reduce`、`all_gather`、`reduce_scatter` 在列表上做集合通信，`Comm` 记下每一次通信和每张卡上的元素数，`ring_volume` 按 ring 算每张卡发的元素数，`gelu`、`gelu_grad` 是 GeLU 的 tanh 近似（`GELU_C` 是 $\sqrt{2/\pi}$）和它的导数。守卫 `_check_int`、`_check_ranks`、`_check_axis0`、`_check_mlp`、`_check_dz` 也在文件开头，`_check_ids`、`_check_ce` 在下面显示的部分之后（$t$、batch、维数都是正整数，每张卡上是形状一样的有限数组，$t$ 能整除 MLP 的宽度，反向的 $dZ$ 和 $X$ 形状一样，词的 id 是范围里的整数）。文件后面还有 `vocab_parallel_embedding`（按词表切的输入嵌入）、`sp_mlp`（序列并行的 MLP），`pad_vocab`、`tp_comm_bytes`、`layer_activation_bytes`（计算题和对比题的数），以及用 `torch` 的自动求导写的一层：`_F`、`_G` 是 $f$、$g$，`_Gsp`、`_GspBar` 是 $g_{\text{sp}}$、$\bar g_{\text{sp}}$，`make_weights`、`shard_weights`（`WEIGHTS`、`COLUMN`、`ROW` 是一层的六个矩阵和它们的切法）、`_attention`、`dense_layer` 和 `tp_layer`。只用 `numpy`、`torch`、`math` 和标准库的 `numbers`、`decimal`。

<AnnotatedCode src="distributed/tensor_parallel.py" region="main" />

测试（`solutions/distributed/test_tensor_parallel.py`）核对：集合通信在列表上的结果，reduce-scatter 再 all-gather 就是 all-reduce，ring 上每张卡发的元素数；`tp_mlp` 在 $t$ 取 1、2、4、8 时和不切的 MLP 一样、只 all-reduce 一次；$A$ 按行切时 GeLU 之前不同步就错，按列切拼起来就是 $\mathrm{GeLU}(XA)$；`gelu`、`gelu_grad` 和 `torch` 的 tanh 近似的 GeLU、自动求导一样；`tp_mlp_backward` 和 `torch` 的自动求导一样，只用一张卡的部分和时 $dX$ 差得很远；SwiGLU 拼起来的矩阵，第 $i$ 张卡拿 gate 和 up 的第 $i$ 组列时对，直接切开时错；`vocab_parallel_ce` 在 $t$ 取 1 到 4 时和 `torch.nn.functional.cross_entropy` 一样（有一列 logit 加了 1000，目标落在每段的边上），三次 all-reduce 各是 $n$ 个数，不收集 logits；`vocab_parallel_embedding` 和直接查表逐位一样、只 all-reduce 一次；`sp_mlp` 给出不切的 MLP 按序列切开的各段，通信量和 `tp_mlp` 一样；一层（attention 按 head 切加 MLP）在 $t$ 取 1、2、4、加不加序列并行时，输出、输入的梯度和各卡权重的梯度拼起来都和不切的一样（`torch` 2.12.0 和 2.15.0 的自动求导，float64），$f$、$g$ 前向、反向各 2 次 all-reduce，序列并行时前向、反向各 2 次 all-gather 和 2 次 reduce-scatter，通信量一样；本页「图示」一节的表逐格对上；`torch` 2.12.0 和 2.15.0 的 `ColwiseParallel`、`RowwiseParallel` 把 `nn.Linear` 的权重切成 `Shard(0)`、`Shard(1)`（读源码，不起进程组），切开的正是本页 $A$ 的列和 $B$ 的行；守卫的两侧，不改调用者的数组；对比题、计算题里的数和词表补齐的 51,200。
````

本页的 `related` 这时是 `[collectives-ddp, rl-frameworks]`（Task 6 加 `activation-recompute`）；「直觉」里指向 collectives-ddp 的一句用的是 Task 2 的标题。

Run: `npm run test:py -- solutions/distributed/test_tensor_parallel.py`，再用 `/private/tmp/p8d-t215/bin/python -m pytest solutions/distributed/test_tensor_parallel.py` 跑一次（没有这个 venv 就跳过）
Expected：两次都是 `39 passed`（`torch` 2.12.0 和 2.15.0）。跑完 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`。然后做 Step 5。

- [ ] **Step 9: glossary、rl-frameworks、zero-fsdp、collectives-ddp、三个 spec、README**

先建页面再改 rl-frameworks 和 collectives-ddp 的 `related`：`related` 要指向已有的页面，而且必须双向，构建才过；glossary 的 `topic` 也要指向已有的页面。

`src/data/glossary.ts`，TP 一条改成多行、加上 `topic`（详解指到本页，desc 不变），后面接新的 SP 一条：

原文：

```ts
    { term: 'TP', full: 'Tensor Parallelism', zh: '张量并行', desc: '把一层内的权重矩阵切分到多张卡上并行计算。' },
```

改成：

```ts
    {
      term: 'TP',
      full: 'Tensor Parallelism',
      zh: '张量并行',
      desc: '把一层内的权重矩阵切分到多张卡上并行计算。',
      topic: 'tensor-parallel',
    },
    {
      term: 'SP',
      full: 'Sequence Parallelism',
      zh: '序列并行',
      desc: 'Megatron 的 SP 和 TP 一起用：把 TP 没切的 LayerNorm、dropout 按序列切到各卡上，all-reduce 换成 reduce-scatter 和 all-gather。Ulysses 一类按序列切 attention 的做法属于上下文并行。',
      topic: 'tensor-parallel',
    },
```

`src/content/topics/rl-gym/rl-frameworks.mdx`，frontmatter 的 related，末尾加上本页：

原文：

```yaml
related: [async-rollout, zero-fsdp, speculative-decoding, pd-disaggregation]
```

改成：

```yaml
related: [async-rollout, zero-fsdp, speculative-decoding, pd-disaggregation, tensor-parallel]
```

`src/content/topics/rl-gym/rl-frameworks.mdx`，「为什么实际更慢。」一条（第 42 行）的最后一句，后面接一句指向本页：

原文：

```markdown
文档说 235B 时网络远没有跑满，大部分时间花在推理端把一批批权重装进 vLLM。
```

改成：

```markdown
文档说 235B 时网络远没有跑满，大部分时间花在推理端把一批批权重装进 vLLM。张量并行怎样按列、按行切一层的矩阵，见「张量并行与序列并行：Megatron 的列切、行切与 SP」那一页。
```

`tests/e2e/rl-frameworks.spec.ts`，测试名里指过来的页数和列为相关的页数各加一：

原文：

```ts
test('five pages point here, four list it as related, and rl-frameworks closes the ten pages of rl-gym'
```

改成：

```ts
test('six pages point here, five list it as related, and rl-frameworks closes the ten pages of rl-gym'
```

`tests/e2e/rl-frameworks.spec.ts`，related 的钉（排过序），加上本页：

原文：

```ts
expect(related.sort()).toEqual(['async-rollout', 'pd-disaggregation', 'speculative-decoding', 'zero-fsdp']);
```

改成：

```ts
expect(related.sort()).toEqual(['async-rollout', 'pd-disaggregation', 'speculative-decoding', 'tensor-parallel', 'zero-fsdp']);
```

`tests/e2e/rl-frameworks.spec.ts`，指过来、也列为相关的页，加上本页：

原文：

```ts
const back = ['rl-gym/async-rollout/', 'distributed/zero-fsdp/', 'inference/speculative-decoding/', 'inference/pd-disaggregation/'];
```

改成：

```ts
const back = ['rl-gym/async-rollout/', 'distributed/zero-fsdp/', 'inference/speculative-decoding/', 'inference/pd-disaggregation/', 'distributed/tensor-parallel/'];
```

`src/content/topics/distributed/zero-fsdp.mdx`，「70B 的模型、64 张卡」那道题（zero-choose-70b）「**TP + FSDP**」一条（第 74 行）的最后一句，后面接一句指向本页；related 不动：

原文：

```markdown
这是 70B 级别常见的组合；再大就加流水线并行。
```

改成：

```markdown
这是 70B 级别常见的组合；再大就加流水线并行。张量并行每层怎样切、通信多少，见「张量并行与序列并行：Megatron 的列切、行切与 SP」那一页。
```

`src/content/topics/distributed/collectives-ddp.mdx`，frontmatter 的 related（Task 2 写的），在 zero-fsdp 和 batch-size-noise-scale 之间加上本页：

原文：

```yaml
related: [zero-fsdp, batch-size-noise-scale]
```

改成：

```yaml
related: [zero-fsdp, tensor-parallel, batch-size-noise-scale]
```

`tests/e2e/collectives-ddp.spec.ts`，related 的钉（Task 2 写的），加上本页：

原文：

```ts
  expect(related).toEqual(['zero-fsdp', 'batch-size-noise-scale']);
```

改成：

```ts
  expect(related).toEqual(['zero-fsdp', 'tensor-parallel', 'batch-size-noise-scale']);
```

`README.md`，高亮 key 的列表，接在 zero-fsdp 那一条后面：

原文：

```markdown
zero-fsdp 的 `param`、`grad`、`optim`（三种模型状态）和 `ag`、`rs`（all-gather、reduce-scatter）；
```

改成：

```markdown
zero-fsdp 的 `param`、`grad`、`optim`（三种模型状态）和 `ag`、`rs`（all-gather、reduce-scatter）；tensor-parallel 的 `col`（表的「MLP 的中间激活」一列，对 `tensor_parallel.py` 里 `tp_mlp` 每张卡做 GeLU 的那一行）、`comm`（表的「每层的通信」一列，对 `tp_mlp` 和 `tp_mlp_backward` 的两个 all-reduce）；
```

`README.md`，手撕解法的列表，接在 distributed/zero_fsdp.py 那一条后面：

原文：

```markdown
`distributed/zero_fsdp.py`（用 NumPy 模拟多卡的 ring reduce-scatter / all-gather）、
```

改成：

```markdown
`distributed/zero_fsdp.py`（用 NumPy 模拟多卡的 ring reduce-scatter / all-gather）、`distributed/tensor_parallel.py`（NumPy 和 CPU 上的 PyTorch，tensor-parallel 的手撕题；在列表上模拟 t 张卡的 all-reduce、all-gather、reduce-scatter，按 ring 算每张卡发的元素数，列切加行切的 MLP 和它的反向，词表并行的交叉熵和输入嵌入，序列并行的 MLP，计算题和对比题的通信量、激活和词表补齐，以及用 `torch` 的自动求导写的一层（f、g 和序列并行的两个算子，attention 按 head 切）。测试核对集合通信的结果、reduce-scatter 再 all-gather 就是 all-reduce，MLP 在 t 取 1、2、4、8 时和不切的一样、只 all-reduce 一次，A 按行切时 GeLU 之前要同步，GeLU 和它的导数和 `torch` 一样，反向和 `torch` 的自动求导一样、只用一张卡的部分和时 dX 错，SwiGLU 拼起来的矩阵要按卡取 gate 和 up 的列，交叉熵和 `torch.nn.functional.cross_entropy` 一样（有一列 logit 加了 1000、目标落在每段的边上）、三次 all-reduce 各是 n 个数，输入嵌入和直接查表逐位一样，序列并行的 MLP 给出不切的各段、通信量不变，一层在 t 取 1、2、4、加不加序列并行时输出和所有梯度都和不切的一样（`torch` 2.12.0 和 2.15.0，float64）、f 和 g 前向反向各 2 次 all-reduce、序列并行时各 2 次 all-gather 和 reduce-scatter，页面里表的每一格，`ColwiseParallel`、`RowwiseParallel` 把 `nn.Linear` 的权重切成 `Shard(0)`、`Shard(1)`（读源码，不起进程组），守卫的两侧、不改调用者的数组，以及计算题、对比题里的数和词表补齐的 51,200）、
```

- [ ] **Step 10: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/tensor-parallel.spec.ts tests/e2e/rl-frameworks.spec.ts tests/e2e/zero-fsdp.spec.ts tests/e2e/collectives-ddp.spec.ts tests/e2e/glossary.spec.ts tests/e2e/clamp.spec.ts`
Expected：`139 page(s) built`；`87 passed`、`1 skipped`，0 failed（本页的 spec 是 `8 passed`）。

E2E 也要抓得住典型的错误。每次只做一处修改，`npm run build` 后跑 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/tensor-parallel.spec.ts`，看到失败后恢复（先 `cp` 到 `.superpowers/sdd/15a-logs/bak/`，看完 `cp` 回来，再 `cmp`）；最后一条改完恢复以后再 `npm run build` 一次：

1. `{ label: 'MLP 的中间激活', hl: 'col' },` 改成 `{ label: 'MLP 的中间激活' },`（`src/content/topics/distributed/tensor-parallel.mdx`，这一列不联动）：`2 failed`
2. `{ label: '每层的通信', hl: 'comm' },` 改成 `{ label: '每层的通信', hl: 'col' },`（`src/content/topics/distributed/tensor-parallel.mdx`，通信一列挂了 GeLU 那一行的 key）：`2 failed`
3. `{ label: '每层的激活（字节）', key: true },` 改成 `{ label: '每层的激活（字节）' },`（`src/content/topics/distributed/tensor-parallel.mdx`，关键列没有底色）：`2 failed`
4. `'4 次 all-reduce', '$sbh(10` 改成 `'2 次 all-reduce', '$sbh(10`（`src/content/topics/distributed/tensor-parallel.mdx`，表里 TP 的通信次数；pytest 的 `test_the_compare_cells_are_the_simulation_and_the_formulas` 也失败）：`2 failed`
5. `'$\\tfrac{sbh}{t}(34 + \\tfrac{5as}{h})$'] },` 改成 `'$sbh(34 + \\tfrac{5as}{h})/t$'] },`（`src/content/topics/distributed/tensor-parallel.mdx`，TP + SP 的激活换了写法）：`2 failed`
6. `说序列并行用的带宽和它一样。` 改成 `说序列并行用的带宽和它一样（2606.12345）。`（`src/content/topics/distributed/tensor-parallel.mdx`，2026 年 6 月以后的论文进了图注）：`4 failed`
7. `，前向、反向各占一半（1909.08053` 改成 `（1909.08053`（`src/content/topics/distributed/tensor-parallel.mdx`，图注没说表里的次数是前向、反向合起来的）：`2 failed`
8. `（v3 起才有这句）` 改成 `（v1 起就有这句）`（`src/content/topics/distributed/tensor-parallel.mdx`，图注里的版本）：`2 failed`
9. `  - { value: "76%", label:` 改成 `  - { value: "74%", label:`（`src/content/topics/distributed/tensor-parallel.mdx`，速览的数）：`2 failed`
10. `    type: 开放` 改成 `    type: 概念`（`src/content/topics/distributed/tensor-parallel.mdx`，题型）：`2 failed`
11. `35 GiB 要 0.125 s` 改成 `35 GiB 要 0.12 s`（`src/content/topics/distributed/tensor-parallel.mdx`，计算题的数）：`2 failed`
12. `两者之比是 $\tfrac{t-1}{9h(1 + s/6h)}$` 改成 `两者之比是 $\tfrac{t-1}{9h}$`（`src/content/topics/distributed/tensor-parallel.mdx`，计算题的式子丢了条件）：`2 failed`
13. `只加 TP 是 $23\,sbh$，约 0.579 GB` 改成 `只加 TP 是 $23\,sbh$，约 0.58 GB`（`src/content/topics/distributed/tensor-parallel.mdx`，对比题「在图上看」的数）：`2 failed`
14. `` `RowwiseParallel` 切成 `Shard(1)` `` 改成 `` `RowwiseParallel` 切成 `Shard(0)` ``（`src/content/topics/distributed/tensor-parallel.mdx`，开放题里 `torch` 的切法）：`2 failed`
15. `            return sum(parts)  # g：all-reduce` 改成 `            return sum(parts)`（`src/content/topics/distributed/tensor-parallel.mdx`，手撕题的代码少了注释）：`2 failed`
16. `` `_check_ids`、`_check_ce` 在下面显示的部分之后 `` 改成 `` `_check_ce` 在下面显示的部分之后 ``（`src/content/topics/distributed/tensor-parallel.mdx`，「手撕」一节漏了一个 region 外的名字）：`2 failed`
17. `` `_check_mlp`、`_check_dz` 也在文件开头 `` 改成 `` `_check_mlp` 也在文件开头 ``（`src/content/topics/distributed/tensor-parallel.mdx`，「手撕」一节漏了 region 外的 `_check_dz`）：`2 failed`
18. `related: [collectives-ddp, rl-frameworks]` 改成 `related: [rl-frameworks, collectives-ddp]`（`src/content/topics/distributed/tensor-parallel.mdx`，related 的次序）：`2 failed`
19. `    return all_reduce(zs, comm)  # @hl:comm` 改成 `    return all_reduce(zs, comm)`（`solutions/distributed/tensor_parallel.py`，前向的 all-reduce 没有挂 key）：`4 failed`
20. `    # ⚠️ 每张卡减的必须是同一个数` 改成 `    # 每张卡减的必须是同一个数`（`solutions/distributed/tensor_parallel.py`，易错点变成普通注释）：`2 failed`
21. `张量并行怎样按列、按行切一层的矩阵，见` 改成 `张量并行怎样切一层的矩阵，见`（`src/content/topics/rl-gym/rl-frameworks.mdx`，rl-frameworks 指过来的那句改了字）：`2 failed`
22. `张量并行每层怎样切、通信多少，见` 改成 `张量并行每层怎样切，见`（`src/content/topics/distributed/zero-fsdp.mdx`，zero-fsdp 指过来的那句改了字）：`2 failed`
23. `      desc: '把一层内的权重矩阵切分到多张卡上并行计算。',\n      topic: 'tensor-parallel',\n` 改成 `      desc: '把一层内的权重矩阵切分到多张卡上并行计算。',\n`（`src/data/glossary.ts`，TP 的弹出框不链到本页）：`2 failed`
24. `做法属于上下文并行。',` 改成 `做法属于序列并行。',`（`src/data/glossary.ts`，SP 的说明改了字）：`2 failed`

`related` 改成单向的（比如 rl-frameworks 的 `related` 去掉 `tensor-parallel`），`npm run build` 就失败，不用跑 E2E。

第 23 条的 `\n` 是换行（删掉 `TP` 一条的 `topic` 那一行）。

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  150 passed (150)`、`Tests  1506 passed (1506)`（和 Task 3 一样）；pytest `1463 passed`（多了 `test_tensor_parallel.py` 的 39 个）；`139 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（没有这个 venv 就跳过）
Expected：`1463 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1888 passed`、`12 skipped`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 210、对比 120、计算 111、开放 120、手撕 91，共 652 题（多了本页的 6 道：概念 2、计算 1、对比 1、开放 1、手撕 1）。

Run: `python3 -c 'import re;s=open("dist/index.html",encoding="utf-8").read();t=re.sub(r"<[^>]+>"," ",s);t=re.sub(r"\s+"," ",t);[print(m) for m in re.findall(r"(分布式训练 / Infra|手撕代码) (\d+ 个知识点 · \d+ 题|待补充)",t)]'`
Expected：`('分布式训练 / Infra', '3 个知识点 · 18 题')`、`('手撕代码', '114 个知识点 · 96 题')`。

Run: `command grep -n "缩小\|少了*[ 0-9.]*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少\|乘以\|单作者\|省了*[ 0-9.]*倍\|慢了*[ 0-9.]*倍" src/content/topics/distributed/tensor-parallel.mdx solutions/distributed/tensor_parallel.py solutions/distributed/test_tensor_parallel.py tests/e2e/tensor-parallel.spec.ts`
Expected：没有输出。

Run: `command grep -n '@step:[0-9]* .*：' solutions/distributed/tensor_parallel.py`
Expected：没有输出。

本页按 id 引用的论文都在 `papers` 里，`papers` 里的每一篇正文都引到了，本页没有 2026 年 6 月以后的论文：

```bash
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))))' src/content/topics/distributed/tensor-parallel.mdx
command grep -c "26\(0[6-9]\|1[0-2]\)\.[0-9]\{5\}" src/content/topics/distributed/tensor-parallel.mdx
```

Expected：`tensor-parallel.mdx [] []`，第二行 `0`。

每句话最多一个全角冒号：

Run: `python3 .superpowers/sdd/10c-logs/colons.py src/content/topics/distributed/tensor-parallel.mdx solutions/distributed/tensor_parallel.py solutions/distributed/test_tensor_parallel.py`
Expected：没有输出。rl-frameworks、zero-fsdp 里新加的两句各只引了一个带冒号的标题、没有别的全角冒号；这两页里原有的两冒号句不在本任务改的地方，`colons.py` 会报出来，不用管。

页面里的全大写缩写都登记过（`SP` 是本任务登记的，`TP` 原来就有、本任务给它加了 `topic`）：

Run: `python3 -I .superpowers/sdd/15a-logs/scripts/abbrmdx.py src/data/glossary.ts src/content/topics/distributed/tensor-parallel.mdx src/content/topics/rl-gym/rl-frameworks.mdx`（在仓库根目录跑）
Expected：`tensor-parallel.mdx []` 和 `rl-frameworks.mdx []`。

- [ ] **Step 12: 量表格和公式**

起预览：`npx astro preview --port 4399 --host 127.0.0.1`（用 `lsof -nP -t -iTCP:4399 -sTCP:LISTEN` 找到监听的 PID，`ps -o command= -p <PID>` 确认是本仓库的 `astro preview`）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs distributed/tensor-parallel/ rl-gym/rl-frameworks/ distributed/zero-fsdp/ distributed/collectives-ddp/; done`
Expected：两种配色一样。本页 `tables=[{"cw":760,"nat":709,"slack":51}] displays=6 cut=0 minDisplaySlack=452 pageOverflow=0`，390 下 `pageOverflow=0 scrollingDisplays=0`；rl-frameworks（`tables=[{"cw":760,"nat":710,"slack":50}] displays=5 cut=0 minDisplaySlack=456`，390 下 `pageOverflow=0 scrollingDisplays=0`）、zero-fsdp（`slack":117`、`minDisplaySlack=217`，390 下原有的那一行 `\underbrace` 滚动 195px）、collectives-ddp（`minDisplaySlack=431`）和以前一样。表的余量要求 30px 以上（CI 的字体宽约 1.2%）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/15a-logs/scripts/colw.mjs distributed/tensor-parallel/`
Expected：`"cw": 760`、`"nat": 709`，五列（含「切法」）依次是 77、124、109、248、150px；最宽的一格是 TP + SP 的「4 次 all-gather、4 次 reduce-scatter」。规划时第一版有「每卡每层的通信量」一列、通信写成「前向、反向各 2 次 all-gather 和 2 次 reduce-scatter」（340px）、激活写成 $sbh(10 + 24/t + 5as/(ht))$（206px），`nat` 972px、余量 −212px；通信量挪进图注、次数写成一层合起来的、激活的分数写成 `\tfrac` 以后才放得下。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs distributed/tensor-parallel/ rl-gym/rl-frameworks/ distributed/zero-fsdp/ distributed/collectives-ddp/ distributed/`
Expected：1280 下本页、rl-frameworks、collectives-ddp 和模块页都是 `scrollingPre=[] scrollingAc=[]`；zero-fsdp 是原有的 `scrollingAc=[{"i":0,"over":114}]`。390 下本页答案里的代码块多出 380px、AnnotatedCode 多出 249px，rl-frameworks（AnnotatedCode 265px）、zero-fsdp（235、452px）、collectives-ddp（380、323px）和以前一样，都在自己的框里滚动，不算问题（D62）。规划时第一版答案里的 `tp_mlp` 把两次 `np.split` 写在列表推导里（1280 下多出 135px），AnnotatedCode 里 `tp_mlp`、`tp_mlp_backward`、`vocab_parallel_ce` 的 docstring 各写成一行、$dZ$ 的守卫写在 `tp_mlp_backward` 里（多出 161px）。

Run: `ORIGIN=http://127.0.0.1:4399/ ALL=1 node .superpowers/sdd/15a-logs/scripts/slack390all.mjs distributed/tensor-parallel/`
Expected：`displays=6 min390=42`，六个式子的余量依次是 142、111、264、42、94、174px，没有 `LOW` 行。最窄的是「推导」里每层的通信和计算之比那一个。反向的四个式子各占一行（规划时第一版两两写在一行，390 下多出 26px）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/15a-logs/scripts/acwide.mjs distributed/tensor-parallel/`
Expected：一个代码框，`"cw": 758`、`"sw": 758`（不滚动），`"wide": []`。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/15a-logs/scripts/tbl390.mjs distributed/tensor-parallel/`
Expected：`[390] distributed/tensor-parallel/ {"tables":[{"cw":350,"sw":709,"ox":"auto"}],"page":0}`：表在自己的框里横向滚动，页面不滚动。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/15a-logs/scripts/inlinew.mjs distributed/tensor-parallel/ rl-gym/rl-frameworks/ distributed/zero-fsdp/ distributed/collectives-ddp/`
Expected：390 下展开全部答案，四页都是 `overflowing=0`。本页的 `widest=279 room=280` 是在等号后面折了行的 $dA_i = X^\top dU_i$（折行的行内式子的框横跨两行，不是溢出）。

量完按 PID 停掉预览，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 人工看一遍**

1280 和 390、亮色和暗色各看一遍：表有三行（不切、TP、TP + SP）、四列（「切法」一列之外），「每层的激活（字节）」一列有底色，没有空的 board；1280 下表不横向滚动，390 下表在自己的框里横向滚动、页面不横向溢出。指着「MLP 的中间激活」一格，代码里 `ys = [gelu(...)]` 那一行亮起来；指着「每层的通信」一格，`tp_mlp` 和 `tp_mlp_backward` 的两个 `return all_reduce(...)` 亮起来；反过来指着这三行，表里对应的一列亮起来。「手撕」一节显示 `tensor_parallel.py` 的 region，3 个步骤、两个 ⚠️、一个 💡。「推导」一节的式子在 390 下不滚动。SP、TP 的缩写弹出框在本页没有「详解」链接，在 attention-variants 上 TP 的弹出框链到本页。rl-frameworks、zero-fsdp 里新加的句子都在。

- [ ] **Step 14: 提交**

```bash
git add solutions/distributed/tensor_parallel.py solutions/distributed/test_tensor_parallel.py src/content/topics/distributed/tensor-parallel.mdx tests/e2e/tensor-parallel.spec.ts src/data/glossary.ts src/content/topics/rl-gym/rl-frameworks.mdx tests/e2e/rl-frameworks.spec.ts src/content/topics/distributed/zero-fsdp.mdx src/content/topics/distributed/collectives-ddp.mdx tests/e2e/collectives-ddp.spec.ts README.md
git commit -m "feat: tensor-parallel topic, the third page of the distributed module, with Megatron's tensor parallelism as 1909.08053 v4 §3 writes it (the MLP's Y = GeLU(XA) split by columns so each GPU applies the GeLU on its own, eq. (2)'s row split rejected for needing a sync before the GeLU, Z = Dropout(YB) split by rows with one all-reduce of the partial sums, attention split by heads with the output projection by rows, f identity forward and all-reduce backward and g the reverse, two all-reduces forward and two backward per layer as figure 4 counts, LayerNorm, dropout and the residual duplicated, the residual-path dropout seeded alike and the in-block dropout seeded per GPU (appendix B.2); the input embedding split along the vocabulary with one all-reduce and the output layer fused with the cross-entropy so the communication drops to b × s, which Megatron-LM's code at commit 4be0120f does with three b·s all-reduces for the max, the target logit and the exp-sum; the vocabulary padded to a multiple of 128 per GPU, 50,257 to 51,200 at 8-way; the abstract's 76% against §5.1's 74%), 2104.04473 v5's 8bsh(t − 1)/t per layer per device per micro-batch (§3.2, from v3 on), Takeaway #1 (TP up to the GPUs of a server, §5.4.1 fastest at t = 8 on 8-A100 servers), §3.3.2's reasons and Takeaway #2, 2205.05198 v1's sequence parallelism (LayerNorm and dropout split along s, its renaming of f, g to f, f̄ and its g, ḡ written g_sp, ḡ_sp here, four all-gathers and four reduce-scatters using the same ring bandwidth as four all-reduces, the extra backward all-gather overlapped, reduce-scatter plus all-gather measured slower than one all-reduce, table 4's 22B layer at t = 8 from 7.7 to 7.2 ms forward and 19.6 to 19.0 ms in all) and its activation bytes per layer (eq. (1) sbh(34 + 5as/h), eq. (2) sbh(10 + 24/t + 5as/(ht)), eq. (4) (sbh/t)(34 + 5as/h), the 10sbh TP leaves whole, under 20% of eq. (2) with selective recompute), the calc answer (64, 112 and 448 MiB and 35 GiB for 80 layers at h = 8192, s = 4096, b = 1, t = 8 in BF16, 52.5 GiB with full recompute derived here, 0.125 s at 300 GB/s and about 1.5 s at 25 GB/s against 0.536 s of compute at an illustrative 400 TFLOPs, the ratio (t − 1)/(9h(1 + s/6h))), the compare answer's GPT-3 175B layer at t = 8 (2.87, 0.579 and 0.359 GB), the fused SwiGLU gate/up matrix needing gate_i and up_i on rank i and the heads divisible by t (both derived here; 2104.04473 v5 table 1's configurations satisfy the latter), and torch 2.12.0 and 2.15.0's ColwiseParallel (Shard(0)), RowwiseParallel (Shard(1)), SequenceParallel and loss_parallel; a Compare table (no split, TP and TP + SP by the LayerNorm input, the MLP's intermediate activation (hl col), the collectives per layer (hl comm; 4 all-reduces, or 4 all-gathers and 4 reduce-scatters) and the per-layer activation bytes as the key column) with a caption giving the sources, what each cell counts and the per-GPU volume per layer, 51 px of slack at 1280, and a NumPy and CPU torch solution tp_mlp, tp_mlp_backward and vocab_parallel_ce over simulated collectives with a call log and ring volumes, tested against the unsplit MLP for t = 1, 2, 4, 8 with one all-reduce, torch's tanh GeLU and autograd in float64, torch.nn.functional.cross_entropy with a +1000 logit and targets on the shard edges with three n-sized all-reduces, the vocabulary-parallel embedding equal to the lookup bit for bit, the sequence-parallel MLP with the same volume, an attention-plus-MLP layer split by heads and columns with and without SP whose output, input gradient and concatenated weight gradients match the unsplit layer with f and g two all-reduces each way and SP two all-gathers and two reduce-scatters each way, the table read from the page cell by cell, the fused gate/up split both ways, torch's ColwiseParallel and RowwiseParallel partitions read with inspect (no process group), the answers' numbers, the number printer and the guards on both sides (87 mutations killed on both Pythons); E2E pinning every cell, the key column, the caption, the column-to-code links both ways, the answers' numbers (through the KaTeX annotation where they are formulas), the helpers the shown code leaves out, the SP glossary entry and TP's link here (24 E2E mutations killed); the glossary's TP points here and SP is new, rl-frameworks lists it as related and its weight-sync item points here, zero-fsdp's TP + FSDP item points here, collectives-ddp lists it as related, the module page lists three pages and the home tile reads 3 topics and 18 questions, README lists the keys and the solution (Vitest 150 files / 1506, pytest 1463 on torch 2.12.0 and 2.15.0, 139 pages)"
```

---

### Task 5: activation-recompute 的 Explorable（`ActMemExplorer`）

**推荐模型：** standard（三个新文件照抄；CSS 末尾追加；README 一处按原文替换）

**Files:**
- Create: `src/lib/act-memory.ts`、`src/components/viz/ActMemExplorer.tsx`、`tests/unit/act-memory.test.tsx`
- Modify: `src/styles/viz.css`（末尾、Task 1 的 `clx__` 一节后面追加 `amx__` 一节）、`README.md`（图组件清单，`AbsPosExplorer` 那一条的前面）

**Interfaces:**
- Consumes：`Explorable`、`Board`、全站的联动高亮（和 Task 1 一样的用法）。`Explorable` 只收滑块，三个开关写成 0、1 两档的滑块，取值显示成「关」「开」。不读别的 lib：图是 2205.05198 v1 §4.1 的闭式，没有要和别的页面共用的数。
- Produces：
  - `src/lib/act-memory.ts`：设定 `AM_SEQS`（`[1024, 2048, …, 32768]` 六档）、`AM_TPS`（`[1, 2, 4, 8]`）、`AM_SHAPE`（`{ h: 12288, a: 96, L: 96, b: 1 }`，GPT-3 175B 的形状）、`AM_INIT`（`{ s: 1, t: 3, sp: 0, sel: 0, fa: 0 }`：$s = 2048$、$t = 8$、三个开关都关，是表 2 只开张量并行的那一行）、`AmTerm`（`'score' | 'attn' | 'mlp' | 'ln' | 'mask'`）、`AM_TERMS`（条里从左往右的顺序）、`AmOpts`（`{ sp, sel, fa }`，都是 `boolean`）；`amTerms(s, t, o)`（一层每一项的字节数：`score` $5as^2b/t$，选择性重算或 FlashAttention 开着时是 0；`attn` $2sbh/d + 8sbh/t$；`mlp` $2sbh/d + 16sbh/t$；`ln` $4sbh/d$；`mask` $2sbh/d$；开序列并行时 $d = t$，否则 $d = 1$）、`amLayer(s, t, o)`（一层合计）、`amFmt(x)`（三位有效数字加单位 MB、GB、TB，按 10 进制，只收 0 和 $[10^6, 999.5\times10^{12})$）、`amPct(r)`（比例写成百分数，只收 $(0, 1]$）、`AmReadouts` 和 `amReadouts(si, ti, sp, sel, fa)`（`s`、`t`，五项各一个 key 和加 `0` 的「什么都不开」时的，`layer`、`layer0`、`ratio`、`model`、`model0`，共 17 个字符串）、几何 `AMX`（`W` 400、`H` 140、`X0` 68、`BW` 260，两根条的 `Y_BASE` 22、`Y_NOW` 46、`BAR_H` 16，`LEGEND_Y` 114、`LEGEND_Y2` 130，`MINW` 8）、`amxX(frac)`、`AmSeg`、`amSegments(terms, scale)`、`amHits(segs)`、`amTotalX(hits)`（越界都抛错，错误信息是英文，Task 6 的 Python 孪生照抄）。
  - `src/components/viz/ActMemExplorer.tsx`：命名导出 `ActMemPlot({ si, ti, sp, sel, fa })`、默认导出 `ActMemExplorer`（页面里用 `client:visible`），五个滑块的参数导出成 `AM_PARAMS`。滑块的 key 是 `s`、`t`、`sp`、`sel`、`fa`，名字是「序列长度 s」「张量并行 t」「序列并行」「选择性重算」「FlashAttention」；前两个的取值写成那一档的数（`2048`），不写序号，三个开关写成「关」「开」。$t = 1$ 时序列并行开不开读数一样（不禁用这个开关）。
  - 联动 key：`score`、`attn`、`mlp`、`ln`、`mask`，各是两根条里的那一段（是 0 时不画）、它接指针的矩形和一行读数；合计那一行没有 key，图例的五对也没有 key。Task 6 的解法给五个 key 各挂一行代码（`activation_bytes` 返回的字典的五行）。
  - 类名（Task 6 的 E2E 用）：`amx`（`data-s`、`data-t` 是那一档的数，`data-sp`、`data-sel`、`data-fa` 是 0、1）、`amx__title`、`amx__label`、`amx__set`（`--score` 等五个）、`amx__seg`（同上）、`amx__hit`、`amx__total`、`amx__axis`、`amx__tick`、`amx__key`、`amx__pair`（同上）、`amx__swatch`、`amx__name`、`amx__read`、`amx__row-read`、`amx__note`，读数的 `b[data-v]`（`score`、`attn`、`mlp`、`ln`、`mask`、`score0`、`attn0`、`mlp0`、`ln0`、`mask0`、`layer`、`ratio`、`model`、`model0`）。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/act-memory.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import ActMemExplorer, { ActMemPlot, AM_PARAMS } from '../../src/components/viz/ActMemExplorer';
import { AM_INIT, AM_SEQS, AM_SHAPE, AM_TERMS, AM_TPS, AMX, amFmt, amHits, amLayer, amPct, amReadouts, amSegments, amTerms, amTotalX, amxX, type AmTerm } from '../../src/lib/act-memory';

const render = (si: number, ti: number, sp = 0, sel = 0, fa = 0) => renderToStaticMarkup(<ActMemPlot si={si} ti={ti} sp={sp} sel={sel} fa={fa} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const NONE = { sp: false, sel: false, fa: false };
const { h, a, L } = AM_SHAPE;
// 每档序列长度一行；每一项是「t、序列并行（s）、不存分数和 softmax（r 是选择性重算或 FlashAttention）后面是五项/每层/占什么都不开的比例/96 层」，数和单位之间的不断行空格写成普通空格
const TABLE = [
  '1:503 MB/126 MB/226 MB/50.3 MB/25.2 MB/931 MB/100%/89.4 GB 1r:0/126 MB/226 MB/50.3 MB/25.2 MB/428 MB/45.9%/41.1 GB 1s:503 MB/126 MB/226 MB/50.3 MB/25.2 MB/931 MB/100%/89.4 GB 1sr:0/126 MB/226 MB/50.3 MB/25.2 MB/428 MB/45.9%/41.1 GB 2:252 MB/75.5 MB/126 MB/50.3 MB/25.2 MB/528 MB/56.8%/50.7 GB 2r:0/75.5 MB/126 MB/50.3 MB/25.2 MB/277 MB/29.7%/26.6 GB 2s:252 MB/62.9 MB/113 MB/25.2 MB/12.6 MB/466 MB/50.0%/44.7 GB 2sr:0/62.9 MB/113 MB/25.2 MB/12.6 MB/214 MB/23.0%/20.5 GB 4:126 MB/50.3 MB/75.5 MB/50.3 MB/25.2 MB/327 MB/35.1%/31.4 GB 4r:0/50.3 MB/75.5 MB/50.3 MB/25.2 MB/201 MB/21.6%/19.3 GB 4s:126 MB/31.5 MB/56.6 MB/12.6 MB/6.29 MB/233 MB/25.0%/22.3 GB 4sr:0/31.5 MB/56.6 MB/12.6 MB/6.29 MB/107 MB/11.5%/10.3 GB 8:62.9 MB/37.7 MB/50.3 MB/50.3 MB/25.2 MB/226 MB/24.3%/21.7 GB 8r:0/37.7 MB/50.3 MB/50.3 MB/25.2 MB/164 MB/17.6%/15.7 GB 8s:62.9 MB/15.7 MB/28.3 MB/6.29 MB/3.15 MB/116 MB/12.5%/11.2 GB 8sr:0/15.7 MB/28.3 MB/6.29 MB/3.15 MB/53.5 MB/5.74%/5.13 GB',
  '1:2.01 GB/252 MB/453 MB/101 MB/50.3 MB/2.87 GB/100%/275 GB 1r:0/252 MB/453 MB/101 MB/50.3 MB/856 MB/29.8%/82.1 GB 1s:2.01 GB/252 MB/453 MB/101 MB/50.3 MB/2.87 GB/100%/275 GB 1sr:0/252 MB/453 MB/101 MB/50.3 MB/856 MB/29.8%/82.1 GB 2:1.01 GB/151 MB/252 MB/101 MB/50.3 MB/1.56 GB/54.4%/150 GB 2r:0/151 MB/252 MB/101 MB/50.3 MB/554 MB/19.3%/53.2 GB 2s:1.01 GB/126 MB/226 MB/50.3 MB/25.2 MB/1.43 GB/50.0%/138 GB 2sr:0/126 MB/226 MB/50.3 MB/25.2 MB/428 MB/14.9%/41.1 GB 4:503 MB/101 MB/151 MB/101 MB/50.3 MB/906 MB/31.6%/87.0 GB 4r:0/101 MB/151 MB/101 MB/50.3 MB/403 MB/14.0%/38.7 GB 4s:503 MB/62.9 MB/113 MB/25.2 MB/12.6 MB/717 MB/25.0%/68.9 GB 4sr:0/62.9 MB/113 MB/25.2 MB/12.6 MB/214 MB/7.46%/20.5 GB 8:252 MB/75.5 MB/101 MB/101 MB/50.3 MB/579 MB/20.2%/55.6 GB 8r:0/75.5 MB/101 MB/101 MB/50.3 MB/327 MB/11.4%/31.4 GB 8s:252 MB/31.5 MB/56.6 MB/12.6 MB/6.29 MB/359 MB/12.5%/34.4 GB 8sr:0/31.5 MB/56.6 MB/12.6 MB/6.29 MB/107 MB/3.73%/10.3 GB',
  '1:8.05 GB/503 MB/906 MB/201 MB/101 MB/9.76 GB/100%/937 GB 1r:0/503 MB/906 MB/201 MB/101 MB/1.71 GB/17.5%/164 GB 1s:8.05 GB/503 MB/906 MB/201 MB/101 MB/9.76 GB/100%/937 GB 1sr:0/503 MB/906 MB/201 MB/101 MB/1.71 GB/17.5%/164 GB 2:4.03 GB/302 MB/503 MB/201 MB/101 MB/5.13 GB/52.6%/493 GB 2r:0/302 MB/503 MB/201 MB/101 MB/1.11 GB/11.3%/106 GB 2s:4.03 GB/252 MB/453 MB/101 MB/50.3 MB/4.88 GB/50.0%/469 GB 2sr:0/252 MB/453 MB/101 MB/50.3 MB/856 MB/8.76%/82.1 GB 4:2.01 GB/201 MB/302 MB/201 MB/101 MB/2.82 GB/28.9%/271 GB 4r:0/201 MB/302 MB/201 MB/101 MB/805 MB/8.25%/77.3 GB 4s:2.01 GB/126 MB/226 MB/50.3 MB/25.2 MB/2.44 GB/25.0%/234 GB 4sr:0/126 MB/226 MB/50.3 MB/25.2 MB/428 MB/4.38%/41.1 GB 8:1.01 GB/151 MB/201 MB/201 MB/101 MB/1.66 GB/17.0%/159 GB 8r:0/151 MB/201 MB/201 MB/101 MB/654 MB/6.70%/62.8 GB 8s:1.01 GB/62.9 MB/113 MB/25.2 MB/12.6 MB/1.22 GB/12.5%/117 GB 8sr:0/62.9 MB/113 MB/25.2 MB/12.6 MB/214 MB/2.19%/20.5 GB',
  '1:32.2 GB/1.01 GB/1.81 GB/403 MB/201 MB/35.6 GB/100%/3.42 TB 1r:0/1.01 GB/1.81 GB/403 MB/201 MB/3.42 GB/9.60%/329 GB 1s:32.2 GB/1.01 GB/1.81 GB/403 MB/201 MB/35.6 GB/100%/3.42 TB 1sr:0/1.01 GB/1.81 GB/403 MB/201 MB/3.42 GB/9.60%/329 GB 2:16.1 GB/604 MB/1.01 GB/403 MB/201 MB/18.3 GB/51.4%/1.76 TB 2r:0/604 MB/1.01 GB/403 MB/201 MB/2.21 GB/6.21%/213 GB 2s:16.1 GB/503 MB/906 MB/201 MB/101 MB/17.8 GB/50.0%/1.71 TB 2sr:0/503 MB/906 MB/201 MB/101 MB/1.71 GB/4.80%/164 GB 4:8.05 GB/403 MB/604 MB/403 MB/201 MB/9.66 GB/27.1%/928 GB 4r:0/403 MB/604 MB/403 MB/201 MB/1.61 GB/4.52%/155 GB 4s:8.05 GB/252 MB/453 MB/101 MB/50.3 MB/8.91 GB/25.0%/855 GB 4sr:0/252 MB/453 MB/101 MB/50.3 MB/856 MB/2.40%/82.1 GB 8:4.03 GB/302 MB/403 MB/403 MB/201 MB/5.34 GB/15.0%/512 GB 8r:0/302 MB/403 MB/403 MB/201 MB/1.31 GB/3.67%/126 GB 8s:4.03 GB/126 MB/226 MB/50.3 MB/25.2 MB/4.45 GB/12.5%/428 GB 8sr:0/126 MB/226 MB/50.3 MB/25.2 MB/428 MB/1.20%/41.1 GB',
  '1:129 GB/2.01 GB/3.62 GB/805 MB/403 MB/136 GB/100%/13.0 TB 1r:0/2.01 GB/3.62 GB/805 MB/403 MB/6.85 GB/5.04%/657 GB 1s:129 GB/2.01 GB/3.62 GB/805 MB/403 MB/136 GB/100%/13.0 TB 1sr:0/2.01 GB/3.62 GB/805 MB/403 MB/6.85 GB/5.04%/657 GB 2:64.4 GB/1.21 GB/2.01 GB/805 MB/403 MB/68.9 GB/50.7%/6.61 TB 2r:0/1.21 GB/2.01 GB/805 MB/403 MB/4.43 GB/3.26%/425 GB 2s:64.4 GB/1.01 GB/1.81 GB/403 MB/201 MB/67.8 GB/50.0%/6.51 TB 2sr:0/1.01 GB/1.81 GB/403 MB/201 MB/3.42 GB/2.52%/329 GB 4:32.2 GB/805 MB/1.21 GB/805 MB/403 MB/35.4 GB/26.1%/3.40 TB 4r:0/805 MB/1.21 GB/805 MB/403 MB/3.22 GB/2.37%/309 GB 4s:32.2 GB/503 MB/906 MB/201 MB/101 MB/33.9 GB/25.0%/3.26 TB 4sr:0/503 MB/906 MB/201 MB/101 MB/1.71 GB/1.26%/164 GB 8:16.1 GB/604 MB/805 MB/805 MB/403 MB/18.7 GB/13.8%/1.80 TB 8r:0/604 MB/805 MB/805 MB/403 MB/2.62 GB/1.93%/251 GB 8s:16.1 GB/252 MB/453 MB/101 MB/50.3 MB/17.0 GB/12.5%/1.63 TB 8sr:0/252 MB/453 MB/101 MB/50.3 MB/856 MB/0.631%/82.1 GB',
  '1:515 GB/4.03 GB/7.25 GB/1.61 GB/805 MB/529 GB/100%/50.8 TB 1r:0/4.03 GB/7.25 GB/1.61 GB/805 MB/13.7 GB/2.59%/1.31 TB 1s:515 GB/4.03 GB/7.25 GB/1.61 GB/805 MB/529 GB/100%/50.8 TB 1sr:0/4.03 GB/7.25 GB/1.61 GB/805 MB/13.7 GB/2.59%/1.31 TB 2:258 GB/2.42 GB/4.03 GB/1.61 GB/805 MB/267 GB/50.4%/25.6 TB 2r:0/2.42 GB/4.03 GB/1.61 GB/805 MB/8.86 GB/1.67%/850 GB 2s:258 GB/2.01 GB/3.62 GB/805 MB/403 MB/265 GB/50.0%/25.4 TB 2sr:0/2.01 GB/3.62 GB/805 MB/403 MB/6.85 GB/1.29%/657 GB 4:129 GB/1.61 GB/2.42 GB/1.61 GB/805 MB/135 GB/25.6%/13.0 TB 4r:0/1.61 GB/2.42 GB/1.61 GB/805 MB/6.44 GB/1.22%/618 GB 4s:129 GB/1.01 GB/1.81 GB/403 MB/201 MB/132 GB/25.0%/12.7 TB 4sr:0/1.01 GB/1.81 GB/403 MB/201 MB/3.42 GB/0.647%/329 GB 8:64.4 GB/1.21 GB/1.61 GB/1.61 GB/805 MB/69.7 GB/13.2%/6.69 TB 8r:0/1.21 GB/1.61 GB/1.61 GB/805 MB/5.23 GB/0.989%/503 GB 8s:64.4 GB/503 MB/906 MB/201 MB/101 MB/66.1 GB/12.5%/6.35 TB 8sr:0/503 MB/906 MB/201 MB/101 MB/1.71 GB/0.323%/164 GB',
];
const line = (si: number) =>
  AM_TPS.flatMap((t, ti) =>
    [0, 1].flatMap((sp) =>
      [0, 1].map((rm) => {
        const r = amReadouts(si, ti, sp, rm, 0);
        return `${t}${sp ? 's' : ''}${rm ? 'r' : ''}:${[r.score, r.attn, r.mlp, r.ln, r.mask, r.layer, r.ratio, r.model].join('/')}`.replaceAll('\u00a0', ' ');
      }),
    ),
  ).join(' ');
const GB = (x: number) => Number((x / 1e9).toFixed(3));

describe('the activations of one layer (2205.05198 v1 §4.1, GPT-3 175B)', () => {
  it('the settings and the sliders’ start: s = 2048, t = 8, the three switches off', () => {
    expect(AM_SEQS).toEqual([1024, 2048, 4096, 8192, 16384, 32768]);
    expect(AM_TPS).toEqual([1, 2, 4, 8]);
    expect(AM_SHAPE).toEqual({ h: 12288, a: 96, L: 96, b: 1 });
    expect(AM_INIT).toEqual({ s: 1, t: 3, sp: 0, sel: 0, fa: 0 });
    expect(AM_TERMS).toEqual(['score', 'attn', 'mlp', 'ln', 'mask']);
  });

  it('the five terms add up to the six rows of table 2, at every s and t', () => {
    for (const s of [...AM_SEQS, 1000, 3000])
      for (const t of [...AM_TPS, 3, 16]) {
        const sbh = s * h;
        const r = (sp: boolean, sel: boolean, fa = false) => amLayer(s, t, { sp, sel, fa });
        // 都是整数或整数除以 t，t 是 2 的幂时精确；3、16 和 1000、3000 有舍入，12 位够（实测最多差 1 ulp）
        const close = (x: number, y: number) => expect(Math.abs(x - y) / y).toBeLessThan(1e-12);
        close(r(false, false), t === 1 ? sbh * (34 + (5 * a * s) / h) : sbh * (10 + 24 / t + (5 * a * s) / (h * t))); // 式 1、式 2
        close(r(true, false), (sbh / t) * (34 + (5 * a * s) / h)); // 式 4
        close(r(false, true), sbh * (10 + 24 / t)); // 张量并行加选择性重算
        close(r(true, true), (34 * sbh) / t); // 再加序列并行
        // FlashAttention 和选择性重算去掉的是同一项，两个都开也只去掉一次
        expect(r(false, false, true)).toBe(r(false, true));
        expect(r(true, true, true)).toBe(r(true, true));
        expect(amTerms(s, t, { sp: false, sel: true, fa: true })).toEqual(amTerms(s, t, { sp: false, sel: true, fa: false }));
        expect(amTerms(s, t, NONE).score).toBe((5 * a * s * s) / t);
      }
    // 逐项：五段加起来是 34 和 5as²b；只开张量并行时不除以 t 的是 LayerNorm 4、dropout 的 mask 2、QKV 和第一个线性层的输入各 2，共 10
    const x = amTerms(2048, 1, NONE);
    const sbh = 2048 * h;
    expect([x.attn / sbh, x.mlp / sbh, x.ln / sbh, x.mask / sbh, x.score / (a * 2048 * 2048)]).toEqual([10, 18, 4, 2, 5]);
    const y = amTerms(2048, 8, NONE);
    expect([y.attn / sbh, y.mlp / sbh, y.ln / sbh, y.mask / sbh, (y.score * 8) / (a * 2048 * 2048)]).toEqual([3, 4, 4, 2, 5]);
    const z = amTerms(2048, 8, { sp: true, sel: false, fa: false });
    expect([z.attn, z.mlp, z.ln, z.mask].map((u) => (u * 8) / sbh)).toEqual([10, 18, 4, 2]);
    // t = 1 时序列并行开不开都一样
    for (const s of AM_SEQS) expect(amTerms(s, 1, { sp: true, sel: false, fa: false })).toEqual(amTerms(s, 1, NONE));
  });

  it('the GPT-3 numbers of facts-act: 0.856, 2.013, 2.869, 0.579, 0.359, 0.327, 0.107 GB a layer, and 5as/h = 80', () => {
    const s = 2048;
    expect((5 * a * s) / h).toBe(80);
    expect(GB(34 * s * h)).toBe(0.856);
    expect(GB(amTerms(s, 1, NONE).score)).toBe(2.013);
    expect([NONE, { sp: false, sel: false, fa: false }].map((o) => GB(amLayer(s, 1, o)))).toEqual([2.869, 2.869]);
    expect([
      [false, false],
      [true, false],
      [false, true],
      [true, true],
    ].map(([sp, sel]) => GB(amLayer(s, 8, { sp, sel, fa: false })))).toEqual([0.579, 0.359, 0.327, 0.107]);
    // 96 层：275.4、55.6、34.4、31.4、10.27 GB；选择性重算省下 80/114 = 70.2%
    expect([amLayer(s, 1, NONE), amLayer(s, 8, NONE), amLayer(s, 8, { sp: true, sel: false, fa: false }), amLayer(s, 8, { sp: false, sel: true, fa: false }), amLayer(s, 8, { sp: true, sel: true, fa: false })].map((x) => Number(((L * x) / 1e9).toFixed(2)))).toEqual([275.41, 55.57, 34.43, 31.41, 10.27]);
    expect(Number((1 - amLayer(s, 1, { sp: false, sel: true, fa: false }) / amLayer(s, 1, NONE)).toFixed(3))).toBe(0.702);
  });

  it('the guards of the model and the formats, on both sides', () => {
    for (const bad of [0, -1, 1.5, NaN, Infinity, true as unknown as number]) {
      expect(() => amTerms(bad, 1, NONE)).toThrow(`the sequence length must be a positive integer, got ${bad}`);
      expect(() => amTerms(2048, bad, NONE)).toThrow(`the tensor-parallel degree must be a positive integer, got ${bad}`);
      expect(() => amLayer(bad, 1, NONE)).toThrow(`the sequence length must be a positive integer, got ${bad}`);
    }
    for (const bad of [{ sp: 1, sel: false, fa: false }, { sp: false, sel: 0, fa: false }, { sp: false, sel: false, fa: 'yes' }])
      expect(() => amTerms(2048, 8, bad as unknown as typeof NONE)).toThrow(`the switches sp, sel, fa must be true or false, got ${bad.sp}, ${bad.sel}, ${bad.fa}`);
    expect(amTerms(1, 1, NONE)).toEqual({ score: 480, attn: 122880, mlp: 221184, ln: 49152, mask: 24576 });
    // 进位到 1000 时换下一个单位；TB 没有下一个，999.5 TB 起不收
    expect([0, 1e6, 999.4e6, 999.6e6, 1e9, 2.868903936e9, 999.6e9, 50792283242496, 999.4e12].map(amFmt)).toEqual(['0', '1.00\u00a0MB', '999\u00a0MB', '1.00\u00a0GB', '1.00\u00a0GB', '2.87\u00a0GB', '1.00\u00a0TB', '50.8\u00a0TB', '999\u00a0TB']);
    for (const bad of [999999, 999.5e12, 1e15, -1, NaN, Infinity]) expect(() => amFmt(bad)).toThrow(`bytes are 0 or in [1e6, 999.5e12), got ${bad}`);
    expect([1, 0.5, 0.2016, 0.00323, 0.0574].map(amPct)).toEqual(['100%', '50.0%', '20.2%', '0.323%', '5.74%']);
    for (const bad of [0, 1.0001, -0.5, NaN]) expect(() => amPct(bad)).toThrow(`a ratio in (0, 1], got ${bad}`);
  });

  it('the readouts at every setting, none near a rounding midpoint', () => {
    for (let si = 0; si < AM_SEQS.length; si++) expect(line(si)).toBe(TABLE[si]);
    // 选择性重算、FlashAttention、两个都开，读数都一样
    for (let si = 0; si < 6; si++)
      for (let ti = 0; ti < 4; ti++)
        for (const sp of [0, 1]) {
          const r = amReadouts(si, ti, sp, 1, 0);
          expect(amReadouts(si, ti, sp, 0, 1)).toEqual(r);
          expect(amReadouts(si, ti, sp, 1, 1)).toEqual(r);
          expect([r.score0, r.layer0, r.model0]).toEqual([amReadouts(si, 0, 0, 0, 0).score, amReadouts(si, 0, 0, 0, 0).layer, amReadouts(si, 0, 0, 0, 0).model]);
        }
    expect(amReadouts(1, 3, 0, 0, 0)).toEqual({
      s: '2048',
      t: '8',
      score: '252\u00a0MB',
      attn: '75.5\u00a0MB',
      mlp: '101\u00a0MB',
      ln: '101\u00a0MB',
      mask: '50.3\u00a0MB',
      score0: '2.01\u00a0GB',
      attn0: '252\u00a0MB',
      mlp0: '453\u00a0MB',
      ln0: '101\u00a0MB',
      mask0: '50.3\u00a0MB',
      layer: '579\u00a0MB',
      layer0: '2.87\u00a0GB',
      ratio: '20.2%',
      model: '55.6\u00a0GB',
      model0: '275\u00a0GB',
    });
    for (const bad of [-1, 6, 0.5, NaN]) expect(() => amReadouts(bad, 3, 0, 0, 0)).toThrow(`the sequence switch is an integer in [0, 5], got ${bad}`);
    for (const bad of [-1, 4, 0.5, NaN]) expect(() => amReadouts(1, bad, 0, 0, 0)).toThrow(`the TP switch is an integer in [0, 3], got ${bad}`);
    for (const bad of [2, -1, 0.5, NaN]) {
      expect(() => amReadouts(1, 3, bad, 0, 0)).toThrow(`the switches are 0 or 1, got ${bad}, 0, 0`);
      expect(() => amReadouts(1, 3, 0, bad, 0)).toThrow(`the switches are 0 or 1, got 0, ${bad}, 0`);
      expect(() => amReadouts(1, 3, 0, 0, bad)).toThrow(`the switches are 0 or 1, got 0, 0, ${bad}`);
    }
    // 三位有效数字：每个字节数（精确的整数，除以 10⁶、10⁹ 或 10¹² 只舍入一次）和比例离进位的中点都在末位的 0.002 以外；
    // 最近的是 s = 2048、t = 2、选择性重算时 96 层的 53150220288 字节，53.150220288 GB 差末位的 0.0022
    let worst = 1;
    let at = '';
    for (const s of AM_SEQS)
      for (const t of AM_TPS)
        for (const sp of [false, true])
          for (const sel of [false, true]) {
            const o = { sp, sel, fa: false };
            const x = amTerms(s, t, o);
            const layer = amLayer(s, t, o);
            for (const [k, y] of [...AM_TERMS.map((k) => [k, x[k]] as const), ['layer', layer] as const, ['model', L * layer] as const, ['ratio', (100 * layer) / amLayer(s, 1, NONE)] as const]) {
              if (y === 0) continue;
              const f = ((y / 10 ** Math.floor(Math.log10(y))) * 100) % 1;
              if (Math.abs(f - 0.5) < worst) [worst, at] = [Math.abs(f - 0.5), `${s} ${t} ${sp} ${sel} ${k}`];
            }
          }
    expect(worst).toBeGreaterThan(0.002);
    expect(worst).toBeCloseTo(0.0022, 4);
    expect(at).toBe('2048 2 false true model');
  });
});

describe('ActMemPlot', () => {
  it('the geometry helpers, with their guards and the layout', () => {
    expect([0, 0.25, 0.5, 0.75, 1].map(amxX)).toEqual([68, 133, 198, 263, 328]);
    for (const bad of [-0.01, 1.01, NaN]) expect(() => amxX(bad)).toThrow(`a fraction in [0, 1], got ${bad}`);
    expect(AMX).toEqual({ W: 400, H: 140, TITLE_Y: 14, LABEL_X: 62, X0: 68, BW: 260, BAR_H: 16, Y_BASE: 22, Y_NOW: 46, AXIS_Y: 70, TICK_Y: 81, NAME_Y: 94, LEGEND_Y: 114, LEGEND_Y2: 130, MINW: 8 });
    // 「什么都不开」（10px，5 个字）右对齐在 62，左端在 12；两根条隔 8，轴在第二根条下面 8；刻度的字（9px，基线以上约 0.8em）在 3 长的刻度线下面，轴的名字比刻度低 13
    expect(AMX.LABEL_X - 5 * 10).toBeGreaterThanOrEqual(4);
    expect(AMX.Y_NOW - (AMX.Y_BASE + AMX.BAR_H)).toBe(8);
    expect(AMX.AXIS_Y - (AMX.Y_NOW + AMX.BAR_H)).toBe(8);
    expect(AMX.TICK_Y - 0.8 * 9).toBeGreaterThan(AMX.AXIS_Y + 3);
    expect(AMX.NAME_Y - AMX.TICK_Y).toBeGreaterThanOrEqual(12);
    expect(AMX.LEGEND_Y - AMX.NAME_Y).toBeGreaterThanOrEqual(16);
    expect(AMX.LEGEND_Y2 - AMX.LEGEND_Y).toBeGreaterThanOrEqual(14);
    expect(AMX.LEGEND_Y2 + 2.7 + 2).toBeLessThanOrEqual(AMX.H);
    // 标题在第一根条上面：字框（10px）的下沿离条还有 4 以上
    expect(AMX.TITLE_Y + 2.7 + 4).toBeLessThanOrEqual(AMX.Y_BASE);
  });

  it('the segments run left to right in the order of AM_TERMS, zero terms dropped; the hits are at least 8 wide, in the same order, without gaps or overlaps', () => {
    const scale = amLayer(2048, 1, NONE);
    expect(amSegments(amTerms(2048, 1, NONE), scale)).toEqual([
      { key: 'score', x: 68, w: 182.46 },
      { key: 'attn', x: 250.46, w: 22.8 },
      { key: 'mlp', x: 273.26, w: 41.06 },
      { key: 'ln', x: 314.32, w: 9.12 },
      { key: 'mask', x: 323.44, w: 4.56 },
    ]);
    expect(amHits(amSegments(amTerms(2048, 1, NONE), scale)).map((g) => `${g.key}@${g.x}+${g.w}`)).toEqual(['score@68+182.46', 'attn@250.46+22.8', 'mlp@273.26+41.06', 'ln@314.32+9.12', 'mask@323.44+8']);
    expect(amHits(amSegments(amTerms(2048, 8, { sp: true, sel: false, fa: false }), scale)).map((g) => `${g.key}@${g.x}+${g.w}`)).toEqual(['score@68+22.81', 'attn@90.81+8', 'mlp@98.81+8', 'ln@106.81+8', 'mask@114.81+8']);
    const s5 = amLayer(32768, 1, NONE);
    expect(amSegments(amTerms(32768, 8, { sp: true, sel: true, fa: false }), s5).map((g) => g.key)).toEqual(['attn', 'mlp', 'ln', 'mask']);
    expect(amHits(amSegments(amTerms(32768, 1, NONE), s5)).map((g) => `${g.key}@${g.x}+${g.w}`)).toEqual(['score@68+253.27', 'attn@321.27+8', 'mlp@329.27+8', 'ln@337.27+8', 'mask@345.27+8']);
    expect(amHits([])).toEqual([]);
    expect(() => amSegments(amTerms(2048, 1, NONE), 0)).toThrow('the scale must be a positive finite number, got 0');
    expect(() => amSegments(amTerms(2048, 1, NONE), scale / 2)).toThrow(`a fraction in [0, 1], got ${amTerms(2048, 1, NONE).score / (scale / 2)}`);
    // 合计写在接指针的矩形右边 4；s = 32768、t = 1 的 529 GB 最靠右，按每个字 6 宽算到 393.27，还在画板里
    expect(amTotalX(amHits(amSegments(amTerms(2048, 1, NONE), scale)))).toBe(335.44);
    expect(amTotalX([{ key: 'mask', x: 115.89, w: 8 }])).toBe(127.89);
    expect(() => amTotalX([])).toThrow('a bar has at least one segment, got 0');
    let right = 0;
    let widest = 0;
    for (const s of AM_SEQS)
      for (const t of AM_TPS)
        for (const sp of [false, true])
          for (const sel of [false, true]) {
            const sc = amLayer(s, 1, NONE);
            for (const tm of [amTerms(s, 1, NONE), amTerms(s, t, { sp, sel, fa: false })]) {
              const segs = amSegments(tm, sc);
              const hits = amHits(segs);
              expect(segs.map((g) => g.key)).toEqual(AM_TERMS.filter((k) => tm[k] > 0));
              expect(hits.map((g) => g.key)).toEqual(segs.map((g) => g.key));
              expect(hits[0].x).toBe(68);
              segs.forEach((g, i) => {
                // 看得见的段一段接一段，从 X0 到合计的位置；接指针的矩形不窄于 8、盖住自己那一段的右端，下一个从它的右端起
                expect(g.x).toBe(i === 0 ? 68 : Number((segs[i - 1].x + segs[i - 1].w).toFixed(2)));
                expect(hits[i].w).toBeGreaterThanOrEqual(AMX.MINW);
                expect(hits[i].x + hits[i].w).toBeGreaterThanOrEqual(g.x + g.w - 0.005);
                if (i > 0) expect(hits[i].x).toBe(Number((hits[i - 1].x + hits[i - 1].w).toFixed(2)));
              });
              const last = segs[segs.length - 1];
              expect(Math.abs(last.x + last.w - amxX(AM_TERMS.reduce((u, k) => u + tm[k], 0) / sc))).toBeLessThan(0.006);
              widest = Math.max(widest, hits[hits.length - 1].x + hits[hits.length - 1].w);
              expect(amTotalX(hits)).toBe(Number((hits[hits.length - 1].x + hits[hits.length - 1].w + 4).toFixed(2)));
            }
            const rd = amReadouts(AM_SEQS.indexOf(s), AM_TPS.indexOf(t), sp ? 1 : 0, sel ? 1 : 0, 0);
            right = Math.max(right, amTotalX(amHits(amSegments(amTerms(s, 1, NONE), sc))) + 6 * rd.layer0.length, amTotalX(amHits(amSegments(amTerms(s, t, { sp, sel, fa: false }), sc))) + 6 * rd.layer.length);
          }
    expect(right).toBe(393.27);
    expect(right).toBeLessThanOrEqual(AMX.W - 4);
    // 接指针的矩形最多伸到 353.27（s = 32768 的「什么都不开」：窄的四段各 8），还在画板里
    expect(widest).toBe(353.27);
    expect(widest).toBeLessThanOrEqual(AMX.W - 4);
  });

  it('each term is one group with its two segments and their hits, drawn as score, attn, mlp, ln, mask', () => {
    for (let si = 0; si < 6; si++)
      for (let ti = 0; ti < 4; ti++)
        for (const [sp, sel, fa] of [
          [0, 0, 0],
          [1, 0, 0],
          [0, 1, 0],
          [1, 0, 1],
        ]) {
          const s = AM_SEQS[si];
          const t = AM_TPS[ti];
          const sc = amLayer(s, 1, NONE);
          const base = amSegments(amTerms(s, 1, NONE), sc);
          const now = amSegments(amTerms(s, t, { sp: sp === 1, sel: sel === 1, fa: fa === 1 }), sc);
          const [hb, hn] = [amHits(base), amHits(now)];
          const rect = (cls: string, g: { x: number; w: number }, y: number) => `<rect class="${cls}" x="${g.x}" y="${y}" width="${g.w}" height="16"></rect>`;
          const groups = AM_TERMS.map((k) => {
            const vis = [...base.filter((g) => g.key === k).map((g) => rect(`amx__seg amx__seg--${k}`, g, 22)), ...now.filter((g) => g.key === k).map((g) => rect(`amx__seg amx__seg--${k}`, g, 46))];
            const hit = [...hb.filter((g) => g.key === k).map((g) => rect('amx__hit', g, 22)), ...hn.filter((g) => g.key === k).map((g) => rect('amx__hit', g, 46))];
            return `<g class="amx__set amx__set--${k}" data-hl="${k}">${vis.join('')}${hit.join('')}</g>`;
          }).join('');
          const html = render(si, ti, sp, sel, fa);
          const rd = amReadouts(si, ti, sp, sel, fa);
          expect(html, `${s} ${t} ${sp}${sel}${fa}`).toContain(`当前设置</text>${groups}<text class="amx__total" x="${amTotalX(hb)}" y="34">${rd.layer0}</text><text class="amx__total" x="${amTotalX(hn)}" y="58">${rd.layer}</text><line class="amx__axis"`);
        }
    // 默认（s = 2048、t = 8）时下面那根条的分数和 softmax 只剩 1/8；合计写在接指针的矩形右端加 4：上面 331.44 + 4，下面 123.89 + 4
    const h0 = render(1, 3);
    expect(h0).toContain('<rect class="amx__seg amx__seg--score" x="68" y="46" width="22.81" height="16"></rect>');
    expect(h0).toContain('<text class="amx__total" x="335.44" y="34">2.87\u00a0GB</text><text class="amx__total" x="127.89" y="58">579\u00a0MB</text>');
    expect(count(render(1, 3, 0, 1, 0), /amx__seg--score/g)).toBe(1 + 1); // 「什么都不开」那根和图例，下面那根没有
  });

  it('the bar labels, the axis, the ticks, the title and the legend in two rows', () => {
    const h0 = render(1, 3);
    expect(h0).toContain('<text class="amx__title" x="4" y="14">一层存下的激活（GPT-3 175B 的形状，micro-batch 为 1）</text><text class="amx__label" x="62" y="34" text-anchor="end">什么都不开</text><text class="amx__label" x="62" y="58" text-anchor="end">当前设置</text>');
    expect(h0).toContain('<line class="amx__axis" x1="68" y1="70" x2="328" y2="70"></line>');
    expect([...h0.matchAll(/<line class="amx__axis" x1="([^"]+)" y1="70" x2="[^"]+" y2="73"><\/line><text class="amx__tick" x="[^"]+" y="81" text-anchor="middle">([^<]*)</g)].map((m) => `${m[2]}@${m[1]}`)).toEqual(['0@68', '25%@133', '50%@198', '75%@263', '100%@328']);
    expect(h0).toContain('<text class="amx__tick" x="198" y="94" text-anchor="middle">占「什么都不开」那一层的比例</text>');
    expect(h0).toContain(
      '<g class="amx__key"><g class="amx__pair amx__pair--score"><rect class="amx__swatch amx__seg amx__seg--score" x="4" y="106" width="10" height="8"></rect><text class="amx__name" x="18" y="114">分数和 softmax</text></g><g class="amx__pair amx__pair--attn"><rect class="amx__swatch amx__seg amx__seg--attn" x="104" y="106" width="10" height="8"></rect><text class="amx__name" x="118" y="114">attention 的线性部分</text></g><g class="amx__pair amx__pair--mlp"><rect class="amx__swatch amx__seg amx__seg--mlp" x="236" y="106" width="10" height="8"></rect><text class="amx__name" x="250" y="114">MLP</text></g><g class="amx__pair amx__pair--ln"><rect class="amx__swatch amx__seg amx__seg--ln" x="4" y="122" width="10" height="8"></rect><text class="amx__name" x="18" y="130">LayerNorm</text></g><g class="amx__pair amx__pair--mask"><rect class="amx__swatch amx__seg amx__seg--mask" x="86" y="122" width="10" height="8"></rect><text class="amx__name" x="100" y="130">dropout 的 mask</text></g></g>',
    );
    for (const [si, ti, sp, sel, fa] of [
      [1, 3, 0, 0, 0],
      [0, 0, 0, 0, 0],
      [5, 3, 1, 1, 1],
    ]) {
      const r = render(si, ti, sp, sel, fa);
      for (const key of AM_TERMS) expect(count(r, new RegExp(`data-hl="${key}"`, 'g'))).toBe(2);
      expect(count(r, /data-hl=/g)).toBe(10);
      expect(count(r, /class="amx__hit"/g)).toBe(sel || fa ? 9 : 10);
      expect(count(r, /class="amx__seg /g)).toBe(sel || fa ? 9 : 10);
      expect(count(r, /class="amx__swatch amx__seg amx__seg--/g)).toBe(5);
      expect(count(r, /<text /g)).toBe(1 + 2 + 2 + 5 + 1 + 5);
      expect(r).not.toContain('<!--');
    }
  });

  it('the readout rows carry their keys and the numbers, and the aria-label says the same', () => {
    const h0 = render(1, 3);
    const KEYS = ['score', 'attn', 'mlp', 'ln', 'mask', 'score0', 'attn0', 'mlp0', 'ln0', 'mask0', 'layer', 'ratio', 'model', 'model0'];
    expect(KEYS.map((k) => v(h0, k))).toEqual(['252\u00a0MB', '75.5\u00a0MB', '101\u00a0MB', '101\u00a0MB', '50.3\u00a0MB', '2.01\u00a0GB', '252\u00a0MB', '453\u00a0MB', '101\u00a0MB', '50.3\u00a0MB', '579\u00a0MB', '20.2%', '55.6\u00a0GB', '275\u00a0GB']);
    expect(h0).toContain('<p class="amx__row-read" data-hl="score">分数和 softmax（5as²b）：<b data-v="score">252\u00a0MB</b>，什么都不开时 <b data-v="score0">2.01\u00a0GB</b></p>');
    expect(h0).toContain('<p class="amx__row-read" data-hl="attn">attention 的线性部分（10sbh）：<b data-v="attn">75.5\u00a0MB</b>，什么都不开时 <b data-v="attn0">252\u00a0MB</b></p>');
    expect(h0).toContain('<p class="amx__row-read" data-hl="mlp">MLP（18sbh）：<b data-v="mlp">101\u00a0MB</b>，什么都不开时 <b data-v="mlp0">453\u00a0MB</b></p>');
    expect(h0).toContain('<p class="amx__row-read" data-hl="ln">LayerNorm 的输入（4sbh）：<b data-v="ln">101\u00a0MB</b>，什么都不开时 <b data-v="ln0">101\u00a0MB</b></p>');
    expect(h0).toContain('<p class="amx__row-read" data-hl="mask">两个 dropout 的 mask（2sbh）：<b data-v="mask">50.3\u00a0MB</b>，什么都不开时 <b data-v="mask0">50.3\u00a0MB</b></p>');
    expect(h0).toContain('<p class="amx__row-read">每层 <b data-v="layer">579\u00a0MB</b>，是什么都不开的 <b data-v="ratio">20.2%</b>；96\u00a0层 <b data-v="model">55.6\u00a0GB</b>，什么都不开时 <b data-v="model0">275\u00a0GB</b></p>');
    expect([...h0.matchAll(/<p class="amx__row-read"(?: data-hl="(\w+)")?>/g)].map((m) => m[1] ?? '-')).toEqual(['score', 'attn', 'mlp', 'ln', 'mask', '-']);
    expect(h0).toContain('aria-label="序列长度 2048、张量并行 8，序列并行关、选择性重算关、FlashAttention 关：每层 579\u00a0MB，是什么都不开的 20.2%；96 层 55.6\u00a0GB"');
    expect(h0).toContain('<div class="amx" data-s="2048" data-t="8" data-sp="0" data-sel="0" data-fa="0">');
    const all = render(1, 3, 1, 1, 0);
    expect(['score', 'layer', 'ratio', 'model'].map((k) => v(all, k))).toEqual(['0', '107\u00a0MB', '3.73%', '10.3\u00a0GB']);
    expect(all).toContain('aria-label="序列长度 2048、张量并行 8，序列并行开、选择性重算开、FlashAttention 关：每层 107\u00a0MB，是什么都不开的 3.73%；96 层 10.3\u00a0GB"');
    const big = render(5, 0, 0, 0, 1);
    expect(['score', 'score0', 'layer', 'ratio', 'model', 'model0'].map((k) => v(big, k))).toEqual(['0', '515\u00a0GB', '13.7\u00a0GB', '2.59%', '1.31\u00a0TB', '50.8\u00a0TB']);
    expect(big).toContain('<text class="amx__total" x="357.27" y="34">529\u00a0GB</text>');
    expect(big).toContain('<div class="amx" data-s="32768" data-t="1" data-sp="0" data-sel="0" data-fa="1">');
  });

  it('the explorer starts at s = 2048, t = 8 with every switch off, with the five slider labels and the note', () => {
    const html = renderToStaticMarkup(<ActMemExplorer />);
    expect(html).toContain('<figure class="viz-explorable" aria-label="每层存多少激活：拖动序列长度和张量并行度，开关序列并行、选择性重算和 FlashAttention，看每一项怎样变">');
    expect(html).toContain(
      '<p class="amx__note">示意：按 2205.05198 v1 §4.1 的账算一层 Transformer 存下的激活，GPT-3 175B 的形状（隐藏维度 12288、96 个头、96 层），micro-batch 为 1；激活按 16 位存，dropout 的 mask 每个元素 1 字节，MB、GB、TB 按 10 进制。只算 Transformer 层里的激活，不算嵌入、输出层和流水线在途的 micro-batch。张量并行时，LayerNorm 的输入、两个 dropout 的 mask、QKV 和 MLP 第一个线性层的输入（共 10sbh）每张卡存一份完整的，别的项除以 t；序列并行把这 10sbh 也按序列切成 1/t，t = 1 时开不开一样。选择性重算不存分数和 softmax 这一段（QKᵀ、softmax、softmax 的 dropout、乘 V），反向时重算；FlashAttention 也不存这一段（反向时重算分数，dropout 的 mask 由随机数状态重新生成），这是本页推的，不算它每行存的 softmax 统计量；两个都开时这一项也只去掉一次。整层重算每层只存输入，不在图里。图里的数都按这些设定精确算出。</p>',
    );
    expect([...html.matchAll(/<span>([^<]*)<\/span>/g)].map((m) => m[1])).toEqual(['序列长度 s', '张量并行 t', '序列并行', '选择性重算', 'FlashAttention']);
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((m) => m[1])).toEqual(['2048', '8', '关', '关', '关']);
    expect(html).toContain('<div class="amx" data-s="2048" data-t="8" data-sp="0" data-sel="0" data-fa="0">');
    expect(html).not.toContain('<!--');
  });

  it('AM_PARAMS: the two sliders and the three switches, with every step’s format', () => {
    expect(AM_PARAMS.some((q) => 'step' in q)).toBe(false);
    expect(AM_PARAMS.map((q) => [q.key, q.label, q.min, q.max, q.initial])).toEqual([
      ['s', '序列长度 s', 0, 5, 1],
      ['t', '张量并行 t', 0, 3, 3],
      ['sp', '序列并行', 0, 1, 0],
      ['sel', '选择性重算', 0, 1, 0],
      ['fa', 'FlashAttention', 0, 1, 0],
    ]);
    expect(AM_SEQS.map((_, i) => AM_PARAMS[0].format(i))).toEqual(['1024', '2048', '4096', '8192', '16384', '32768']);
    expect(AM_TPS.map((_, i) => AM_PARAMS[1].format(i))).toEqual(['1', '2', '4', '8']);
    for (const p of AM_PARAMS.slice(2)) expect([0, 1].map(p.format)).toEqual(['关', '开']);
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/act-memory.test.tsx`
Expected：失败，报找不到 `../../src/components/viz/ActMemExplorer`（文件还不存在）。

- [ ] **Step 3: 每一项的字节数、读数和几何**

新建 `src/lib/act-memory.ts`：

```ts
/**
 * activation-recompute 的图（示意）：2205.05198 v1 §4.1 的每层激活账，按 GPT-3 175B 的形状（h = 12288、a = 96 个头、L = 96 层）、micro-batch b = 1 算。
 * 激活按 16 位存、每个元素 2 字节，dropout 的 mask 每个元素 1 字节；只算 Transformer 层里的激活（嵌入、输出层、流水线在途的 micro-batch 都不算），字节数都是精确的整数。
 * 一层的五项（论文 §4.1 的逐项，本页把它们分成五段）：
 *   score：分数和 softmax 这一段，5as²b（softmax 的输出 2as²b、它的 dropout mask as²b、dropout 的输出 2as²b）；
 *   attn：attention 的线性部分，10sbh（QKV 共用的输入 2、Q 和 K 4、V 2、输出投影的输入 2）；
 *   mlp：MLP，18sbh（第一个线性层的输入 2、GeLU 的输入 8、第二个线性层的输入 8）；
 *   ln：两个 LayerNorm 的输入，4sbh；
 *   mask：attention 和 MLP 后面两个 dropout 的 mask，2sbh。
 * 合计 sbh(34 + 5as/h)（式 1）。张量并行 t（式 2）：块里的激活除以 t（Q、K、V、输出投影的输入、GeLU 和第二个线性层的输入，共 24sbh，和 5as²b），
 * 块的输入（QKV 和第一个线性层的输入）、LayerNorm 和两个 dropout 的 mask（共 10sbh）每张卡存一份完整的；序列并行（式 4）把这 10sbh 也按序列切成 1/t，t = 1 时开不开一样。
 * 选择性重算（§5）不存 score 这一段，反向时重算；FlashAttention 也不存它（S、P 反向时重算，dropout 的 mask 由随机数状态重新生成，是本页推的，不算它存的每行的统计量）；两个都开时也只去掉一次。
 */
export const AM_SEQS: readonly number[] = [1024, 2048, 4096, 8192, 16384, 32768];
export const AM_TPS: readonly number[] = [1, 2, 4, 8];
/** GPT-3 175B 的形状（2205.05198 v1 表 3）和 micro-batch */
export const AM_SHAPE = { h: 12288, a: 96, L: 96, b: 1 } as const;
/** 五个滑块的初值（档的序号，开关 0 是关）：s = 2048、t = 8，三个开关都关，就是论文表 2 只开张量并行的那一行 */
export const AM_INIT = { s: 1, t: 3, sp: 0, sel: 0, fa: 0 } as const;

export type AmTerm = 'score' | 'attn' | 'mlp' | 'ln' | 'mask';
/** 条里从左往右的顺序：最大的分数和 softmax 在最左，窄的段在右边，接指针的矩形往右借位置时只借空白 */
export const AM_TERMS: readonly AmTerm[] = ['score', 'attn', 'mlp', 'ln', 'mask'];
export interface AmOpts {
  sp: boolean;
  sel: boolean;
  fa: boolean;
}

function checkS(s: number) {
  if (!(Number.isInteger(s) && s > 0)) throw new Error(`the sequence length must be a positive integer, got ${s}`);
}
function checkT(t: number) {
  if (!(Number.isInteger(t) && t > 0)) throw new Error(`the tensor-parallel degree must be a positive integer, got ${t}`);
}

/** 一层每一项的字节数 */
export function amTerms(s: number, t: number, o: AmOpts): Record<AmTerm, number> {
  checkS(s);
  checkT(t);
  if (![o.sp, o.sel, o.fa].every((x) => typeof x === 'boolean')) throw new Error(`the switches sp, sel, fa must be true or false, got ${o.sp}, ${o.sel}, ${o.fa}`);
  const { h, a, b } = AM_SHAPE;
  const sbh = s * b * h;
  // 序列并行时，张量并行区以外的 10sbh 也除以 t
  const d = o.sp ? t : 1;
  return {
    score: o.sel || o.fa ? 0 : (5 * a * s * s * b) / t,
    attn: (2 * sbh) / d + (8 * sbh) / t,
    mlp: (2 * sbh) / d + (16 * sbh) / t,
    ln: (4 * sbh) / d,
    mask: (2 * sbh) / d,
  };
}

/** 一层合计（按 AM_TERMS 的顺序加，都是整数，加起来是精确的） */
export function amLayer(s: number, t: number, o: AmOpts): number {
  const x = amTerms(s, t, o);
  return AM_TERMS.reduce((sum, k) => sum + x[k], 0);
}

/** 字节数的读数：0 写成「0」，别的按 10 进制的 MB、GB、TB 取三位有效数字（toPrecision(3)），数和单位之间是不断行的空格；只收 0 和 [10⁶, 999.5 × 10¹²)（再大就舍入成 1000 TB 了） */
export function amFmt(x: number): string {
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

/** 比例的读数：三位有效数字的百分数，只收 (0, 1] */
export function amPct(r: number): string {
  if (!(r > 0 && r <= 1)) throw new Error(`a ratio in (0, 1], got ${r}`);
  return `${(100 * r).toPrecision(3)}%`;
}

export interface AmReadouts {
  s: string;
  t: string;
  score: string;
  attn: string;
  mlp: string;
  ln: string;
  mask: string;
  score0: string;
  attn0: string;
  mlp0: string;
  ln0: string;
  mask0: string;
  layer: string;
  layer0: string;
  ratio: string;
  model: string;
  model0: string;
}

const NONE: AmOpts = { sp: false, sel: false, fa: false };
function checkSwitches(si: number, ti: number, sw: readonly number[]) {
  if (AM_SEQS[si] === undefined) throw new Error(`the sequence switch is an integer in [0, 5], got ${si}`);
  if (AM_TPS[ti] === undefined) throw new Error(`the TP switch is an integer in [0, 3], got ${ti}`);
  if (!sw.every((x) => x === 0 || x === 1)) throw new Error(`the switches are 0 or 1, got ${sw.join(', ')}`);
}

/** 读数：当前设置和「什么都不开」（t = 1、三个开关都关）的每一项、每层合计、整个模型（L 层），和当前是什么都不开的几成 */
export function amReadouts(si: number, ti: number, sp: number, sel: number, fa: number): AmReadouts {
  checkSwitches(si, ti, [sp, sel, fa]);
  const s = AM_SEQS[si];
  const t = AM_TPS[ti];
  const now = amTerms(s, t, { sp: sp === 1, sel: sel === 1, fa: fa === 1 });
  const base = amTerms(s, 1, NONE);
  const layer = amLayer(s, t, { sp: sp === 1, sel: sel === 1, fa: fa === 1 });
  const layer0 = amLayer(s, 1, NONE);
  return {
    s: String(s),
    t: String(t),
    score: amFmt(now.score),
    attn: amFmt(now.attn),
    mlp: amFmt(now.mlp),
    ln: amFmt(now.ln),
    mask: amFmt(now.mask),
    score0: amFmt(base.score),
    attn0: amFmt(base.attn),
    mlp0: amFmt(base.mlp),
    ln0: amFmt(base.ln),
    mask0: amFmt(base.mask),
    layer: amFmt(layer),
    layer0: amFmt(layer0),
    ratio: amPct(layer / layer0),
    model: amFmt(AM_SHAPE.L * layer),
    model0: amFmt(AM_SHAPE.L * layer0),
  };
}

export const AMX = {
  W: 400,
  H: 140,
  TITLE_Y: 14,
  /** 两根条的名字右对齐在这里，条从 X0 起，「什么都不开」那根正好 BW 宽 */
  LABEL_X: 62,
  X0: 68,
  BW: 260,
  BAR_H: 16,
  Y_BASE: 22,
  Y_NOW: 46,
  AXIS_Y: 70,
  TICK_Y: 81,
  NAME_Y: 94,
  LEGEND_Y: 114,
  LEGEND_Y2: 130,
  /** 每一段接指针的矩形的最小宽度 */
  MINW: 8,
} as const;

const fix = (x: number) => Number(x.toFixed(2));
/** 占「什么都不开」那根条的比例（0 到 1）的横坐标 */
export function amxX(frac: number): number {
  if (!(frac >= 0 && frac <= 1)) throw new Error(`a fraction in [0, 1], got ${frac}`);
  return fix(AMX.X0 + frac * AMX.BW);
}

export interface AmSeg {
  key: AmTerm;
  x: number;
  w: number;
}
/** 一根条的各段：按 AM_TERMS 的顺序从 X0 往右接着画，是 0 的项不画；scale 是「什么都不开」那一层的字节数（整根条的宽） */
export function amSegments(terms: Record<AmTerm, number>, scale: number): AmSeg[] {
  if (!(Number.isFinite(scale) && scale > 0)) throw new Error(`the scale must be a positive finite number, got ${scale}`);
  const out: AmSeg[] = [];
  let cum = 0;
  for (const k of AM_TERMS) {
    const v = terms[k];
    if (v === 0) continue;
    const x = amxX(cum / scale);
    cum += v;
    out.push({ key: k, x, w: fix(amxX(cum / scale) - x) });
  }
  return out;
}

/** 接指针的矩形：从条的左端起一段接一段，每段不窄于 MINW；窄的段往右借位置（最大的分数和 softmax 在最左，借的是右边的窄段和条外的空白） */
export function amHits(segs: readonly AmSeg[]): AmSeg[] {
  const out: AmSeg[] = [];
  let end = segs.length > 0 ? segs[0].x : AMX.X0;
  for (const g of segs) {
    const x = Math.max(g.x, end);
    end = fix(Math.max(g.x + g.w, x + AMX.MINW));
    out.push({ key: g.key, x, w: fix(end - x) });
  }
  return out;
}

/** 合计写在一根条的接指针的矩形右边 4：窄的段借了位置时，字也跟着往右，不压在接指针的矩形上 */
export function amTotalX(hits: readonly AmSeg[]): number {
  if (hits.length === 0) throw new Error('a bar has at least one segment, got 0');
  const last = hits[hits.length - 1];
  return fix(last.x + last.w + 4);
}
```

图是示意：按 2205.05198 v1 §4.1 的账算一层 Transformer 存下的激活，激活按 16 位存，dropout 的 mask 每个元素 1 字节，只算 Transformer 层里的。论文的 attention 一项 $11sbh + 5as^2b$、MLP 一项 $19sbh$ 里各有一个 dropout 的 mask（$sbh$），图把这两个 mask 单独算一段（`mask`，$2sbh$），attention 的线性部分是 $10sbh$、MLP 是 $18sbh$，合计仍是式 1 的 $sbh(34 + 5as/h)$。FlashAttention 去掉 $5as^2b$ 那一段是本页推的，不算它每行存的 softmax 统计量；和选择性重算一起开也只去掉一次。字节数都是精确的整数，单元测试把 6 × 4 × 2 × 2 种设定（序列并行、选择性重算或 FlashAttention）的读数逐个钉住，每个读数离四舍五入的中点都在末位的 0.002 以外（最近的是 $s = 2048$、$t = 2$、只开选择性重算时 96 层的 53.150220288 GB）。$t = 8$、$s = 2048$ 时和表 2 的前五行、facts-act 的 0.856、2.013、2.869、0.579、0.359、0.327、0.107 GB 一致。Task 6 的 pytest 用 Python 孪生把读数和本文件、`TABLE` 逐个对上。

- [ ] **Step 4: 组件**

新建 `src/components/viz/ActMemExplorer.tsx`：

```tsx
import { AM_INIT, AM_SEQS, AM_SHAPE, AM_TERMS, AM_TPS, AMX, amHits, amLayer, amReadouts, amSegments, amTerms, amTotalX, amxX, type AmTerm } from '../../lib/act-memory';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

const TICKS: readonly (readonly [number, string])[] = [
  [0, '0'],
  [0.25, '25%'],
  [0.5, '50%'],
  [0.75, '75%'],
  [1, '100%'],
];
const NAMES: Record<AmTerm, string> = { score: '分数和 softmax', attn: 'attention 的线性部分', mlp: 'MLP', ln: 'LayerNorm', mask: 'dropout 的 mask' };
/** 图例：第一行三对、第二行两对，每一对的左端和它在第几行 */
const KEY_AT: Record<AmTerm, readonly [number, number]> = { score: [4, AMX.LEGEND_Y], attn: [104, AMX.LEGEND_Y], mlp: [236, AMX.LEGEND_Y], ln: [4, AMX.LEGEND_Y2], mask: [86, AMX.LEGEND_Y2] };
const onOff = (v: number) => (v ? '开' : '关');

/**
 * 两根横条画一层存下的激活，同一个比例尺：上面是「什么都不开」（t = 1，三个开关都关，整根条是 BW 宽），下面是当前设置；每根条按 AM_TERMS 的顺序从左往右堆五段，条的右边是合计。
 * 联动 key：score、attn、mlp、ln、mask，各是两根条里的那一段（是 0 时不画）、它们接指针的矩形和一行读数；合计那一行没有 key。
 * 看得见的段不接指针，接指针的是每段上面一个透明的矩形，不窄于 MINW，窄的段往右借位置（amHits）。图例没有 key：每一对讲它那一项，点亮别的项时变淡。
 */
export function ActMemPlot({ si, ti, sp, sel, fa }: { si: number; ti: number; sp: number; sel: number; fa: number }) {
  const rd = amReadouts(si, ti, sp, sel, fa);
  const s = AM_SEQS[si];
  const t = AM_TPS[ti];
  const o = { sp: sp === 1, sel: sel === 1, fa: fa === 1 };
  const none = { sp: false, sel: false, fa: false };
  const scale = amLayer(s, 1, none);
  const base = amSegments(amTerms(s, 1, none), scale);
  const now = amSegments(amTerms(s, t, o), scale);
  const [hb, hn] = [amHits(base), amHits(now)];
  const bars = [
    [base, hb, AMX.Y_BASE],
    [now, hn, AMX.Y_NOW],
  ] as const;
  return (
    <div className="amx" data-s={s} data-t={t} data-sp={sp} data-sel={sel} data-fa={fa}>
      <Board
        width={AMX.W}
        height={AMX.H}
        label={`序列长度 ${s}、张量并行 ${t}，序列并行${onOff(sp)}、选择性重算${onOff(sel)}、FlashAttention ${onOff(fa)}：每层 ${rd.layer}，是什么都不开的 ${rd.ratio}；${AM_SHAPE.L} 层 ${rd.model}`}
      >
        <text className="amx__title" x={4} y={AMX.TITLE_Y}>
          一层存下的激活（GPT-3 175B 的形状，micro-batch 为 1）
        </text>
        <text className="amx__label" x={AMX.LABEL_X} y={AMX.Y_BASE + 12} textAnchor="end">
          什么都不开
        </text>
        <text className="amx__label" x={AMX.LABEL_X} y={AMX.Y_NOW + 12} textAnchor="end">
          当前设置
        </text>
        {AM_TERMS.map((k) => (
          <g key={k} className={`amx__set amx__set--${k}`} data-hl={k}>
            {bars.flatMap(([segs, , y]) => segs.filter((g) => g.key === k).map((g) => <rect key={`v${y}`} className={`amx__seg amx__seg--${k}`} x={g.x} y={y} width={g.w} height={AMX.BAR_H} />))}
            {bars.flatMap(([, hits, y]) => hits.filter((g) => g.key === k).map((g) => <rect key={`h${y}`} className="amx__hit" x={g.x} y={y} width={g.w} height={AMX.BAR_H} />))}
          </g>
        ))}
        <text className="amx__total" x={amTotalX(hb)} y={AMX.Y_BASE + 12}>
          {rd.layer0}
        </text>
        <text className="amx__total" x={amTotalX(hn)} y={AMX.Y_NOW + 12}>
          {rd.layer}
        </text>
        <line className="amx__axis" x1={AMX.X0} y1={AMX.AXIS_Y} x2={amxX(1)} y2={AMX.AXIS_Y} />
        {TICKS.map(([f, name]) => (
          <g key={name}>
            <line className="amx__axis" x1={amxX(f)} y1={AMX.AXIS_Y} x2={amxX(f)} y2={AMX.AXIS_Y + 3} />
            <text className="amx__tick" x={amxX(f)} y={AMX.TICK_Y} textAnchor="middle">
              {name}
            </text>
          </g>
        ))}
        <text className="amx__tick" x={amxX(0.5)} y={AMX.NAME_Y} textAnchor="middle">
          占「什么都不开」那一层的比例
        </text>
        <g className="amx__key">
          {AM_TERMS.map((k) => (
            <g key={k} className={`amx__pair amx__pair--${k}`}>
              <rect className={`amx__swatch amx__seg amx__seg--${k}`} x={KEY_AT[k][0]} y={KEY_AT[k][1] - 8} width={10} height={8} />
              <text className="amx__name" x={KEY_AT[k][0] + 14} y={KEY_AT[k][1]}>
                {NAMES[k]}
              </text>
            </g>
          ))}
        </g>
      </Board>
      <div className="amx__read">
        <p className="amx__row-read" data-hl="score">
          {'分数和 softmax（5as²b）：'}
          <b data-v="score">{rd.score}</b>
          {'，什么都不开时 '}
          <b data-v="score0">{rd.score0}</b>
        </p>
        <p className="amx__row-read" data-hl="attn">
          {'attention 的线性部分（10sbh）：'}
          <b data-v="attn">{rd.attn}</b>
          {'，什么都不开时 '}
          <b data-v="attn0">{rd.attn0}</b>
        </p>
        <p className="amx__row-read" data-hl="mlp">
          {'MLP（18sbh）：'}
          <b data-v="mlp">{rd.mlp}</b>
          {'，什么都不开时 '}
          <b data-v="mlp0">{rd.mlp0}</b>
        </p>
        <p className="amx__row-read" data-hl="ln">
          {'LayerNorm 的输入（4sbh）：'}
          <b data-v="ln">{rd.ln}</b>
          {'，什么都不开时 '}
          <b data-v="ln0">{rd.ln0}</b>
        </p>
        <p className="amx__row-read" data-hl="mask">
          {'两个 dropout 的 mask（2sbh）：'}
          <b data-v="mask">{rd.mask}</b>
          {'，什么都不开时 '}
          <b data-v="mask0">{rd.mask0}</b>
        </p>
        <p className="amx__row-read">
          {'每层 '}
          <b data-v="layer">{rd.layer}</b>
          {'，是什么都不开的 '}
          <b data-v="ratio">{rd.ratio}</b>
          {`；${AM_SHAPE.L}\u00a0层 `}
          <b data-v="model">{rd.model}</b>
          {'，什么都不开时 '}
          <b data-v="model0">{rd.model0}</b>
        </p>
      </div>
    </div>
  );
}

/** 五个滑块：序列长度和张量并行度按档的序号，三个开关是 0、1；导出给单元测试核对 */
export const AM_PARAMS = [
  { key: 's', label: '序列长度 s', min: 0, max: AM_SEQS.length - 1, initial: AM_INIT.s, format: (v: number) => String(AM_SEQS[v]) },
  { key: 't', label: '张量并行 t', min: 0, max: AM_TPS.length - 1, initial: AM_INIT.t, format: (v: number) => String(AM_TPS[v]) },
  { key: 'sp', label: '序列并行', min: 0, max: 1, initial: AM_INIT.sp, format: onOff },
  { key: 'sel', label: '选择性重算', min: 0, max: 1, initial: AM_INIT.sel, format: onOff },
  { key: 'fa', label: 'FlashAttention', min: 0, max: 1, initial: AM_INIT.fa, format: onOff },
];

export default function ActMemExplorer() {
  return (
    <Explorable label="每层存多少激活：拖动序列长度和张量并行度，开关序列并行、选择性重算和 FlashAttention，看每一项怎样变" params={AM_PARAMS}>
      {({ s, t, sp, sel, fa }) => (
        <>
          <ActMemPlot si={s} ti={t} sp={sp} sel={sel} fa={fa} />
          <p className="amx__note">
            示意：按 2205.05198 v1 §4.1 的账算一层 Transformer 存下的激活，GPT-3 175B 的形状（隐藏维度 12288、96 个头、96 层），micro-batch 为 1；激活按 16 位存，dropout 的 mask 每个元素 1 字节，MB、GB、TB 按 10 进制。只算 Transformer 层里的激活，不算嵌入、输出层和流水线在途的 micro-batch。张量并行时，LayerNorm 的输入、两个 dropout 的 mask、QKV 和 MLP 第一个线性层的输入（共 10sbh）每张卡存一份完整的，别的项除以 t；序列并行把这 10sbh 也按序列切成 1/t，t = 1 时开不开一样。选择性重算不存分数和 softmax 这一段（QKᵀ、softmax、softmax 的 dropout、乘 V），反向时重算；FlashAttention 也不存这一段（反向时重算分数，dropout 的 mask 由随机数状态重新生成），这是本页推的，不算它每行存的 softmax 统计量；两个都开时这一项也只去掉一次。整层重算每层只存输入，不在图里。图里的数都按这些设定精确算出。
          </p>
        </>
      )}
    </Explorable>
  );
}
```

两根横条同一个比例尺：上面是「什么都不开」（$t = 1$、三个开关都关，整根条 260 宽），下面是当前设置。看得见的段不接指针，每段上面垫一个透明的矩形接指针，不窄于 8，窄的段往右借位置（`amHits`）；合计写在接指针的矩形右边 4（`amTotalX`），不压在借出去的矩形上。图例分两行，没有 key：每一对讲它那一项，点亮别的项时变淡。

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/act-memory.test.tsx`
Expected：`Tests  12 passed (12)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾（Task 1 的 `clx__` 一节后面）追加（前面空一行）：

```css
/* ---------- ActMemExplorer（activation-recompute 的 Explorable；数据和几何在 src/lib/act-memory.ts） ---------- */
/* 两根横条同一个比例尺：上面「什么都不开」，下面当前设置；五段各一个颜色：分数和 softmax 紫、attention 的线性部分主色、MLP 绿、LayerNorm 灰、dropout 的 mask 淡灰 */
/* 看得见的段不接指针，每段上面垫一个透明的矩形接指针（至少 8 宽，窄的段往右借位置）；点亮时段描 2px 的 --link-hl，垫的矩形不描边 */
/* 图例没有 key：每一对讲它那一项，点亮别的项时变淡 */
.viz-svg .amx__name, .viz-svg .amx__title, .viz-svg .amx__label, .viz-svg .amx__total { font-family: var(--font-sans); font-size: 10px; fill: var(--text); }
.viz-svg .amx__total { fill: var(--text-2); }
.viz-svg .amx__tick { font-size: 9px; fill: var(--text-2); }
.viz-svg .amx__name, .viz-svg .amx__title, .viz-svg .amx__label, .viz-svg .amx__total, .viz-svg .amx__tick, .viz-svg .amx__axis, .viz-svg .amx__seg, .viz-svg .amx__swatch { pointer-events: none; }
.amx__axis { stroke: var(--border); stroke-width: 1; }
.amx__seg { stroke: var(--surface); stroke-width: 0.5; }
.amx__seg--score { fill: var(--viz-latent); }
.amx__seg--attn { fill: var(--accent); }
.amx__seg--mlp { fill: var(--ok); }
.amx__seg--ln { fill: var(--viz-muted); }
.amx__seg--mask { fill: var(--viz-muted); fill-opacity: 0.45; }
.viz-svg .amx__hit, .viz-svg [data-hl-on] .amx__hit { fill: transparent; stroke: none; pointer-events: all; }
.viz-svg [data-hl-on] .amx__seg { stroke: var(--link-hl); stroke-width: 2px; }
.amx__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.amx__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.amx__read b { color: var(--accent); white-space: nowrap; }
.amx__row-read[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
html[data-hl-active]:not(:has(.amx__set--score[data-hl-on])) .viz-svg .amx__pair--score { opacity: 0.25; }
html[data-hl-active]:not(:has(.amx__set--attn[data-hl-on])) .viz-svg .amx__pair--attn { opacity: 0.25; }
html[data-hl-active]:not(:has(.amx__set--mlp[data-hl-on])) .viz-svg .amx__pair--mlp { opacity: 0.25; }
html[data-hl-active]:not(:has(.amx__set--ln[data-hl-on])) .viz-svg .amx__pair--ln { opacity: 0.25; }
html[data-hl-active]:not(:has(.amx__set--mask[data-hl-on])) .viz-svg .amx__pair--mask { opacity: 0.25; }
.amx__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

颜色：分数和 softmax `--viz-latent`，attention 的线性部分 `--accent`，MLP `--ok`，LayerNorm `--viz-muted`，dropout 的 mask `--viz-muted` 的 0.45 透明度；都不用 `--warn`，所以点亮时的 `--link-hl` 和每一种平时的颜色都不一样。点亮的段描 2px 的 `--link-hl`，填色不变。全局的 `[data-hl-on]` 规则会给图元描边，接指针的矩形的规则带上 `[data-hl-on]` 再写一遍，点亮时也是透明、不描边。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/act-memory.test.tsx`，看到失败后恢复（先 `cp <文件> .superpowers/sdd/15a-logs/bak/<文件名>.bak`，看完 `cp` 回来，再 `cmp` 确认一样）。第 1 到 35 条改 `src/lib/act-memory.ts`，第 36 到 52 条改 `src/components/viz/ActMemExplorer.tsx`：

`src/lib/act-memory.ts`：

1. `attn: (2 * sbh) / d + (8 * sbh) / t,` 改成 `attn: (2 * sbh) / t + (8 * sbh) / t,`（只开张量并行时 QKV 的输入也除以 t）：`5 failed`
2. `ln: (4 * sbh) / d,` 改成 `ln: (4 * sbh) / t,`（只开张量并行时 LayerNorm 的输入也除以 t）：`5 failed`
3. `const d = o.sp ? t : 1;` 改成 `const d = t;`（不开序列并行，10sbh 也除以 t（34 全除以 t））：`5 failed`
4. `const d = o.sp ? t : 1;` 改成 `const d = 1;`（序列并行不起作用（10 永远不除））：`5 failed`
5. `(5 * a * s * s * b) / t,` 改成 `5 * a * s * s * b,`（5as²b 不除以 t）：`6 failed`
6. `score: o.sel || o.fa ? 0 : (5 * a * s * s * b) / t,` 改成 `score: 0,`（丢掉 5as/h 那一项）：`8 failed`
7. `(5 * a * s * s * b) / t,` 改成 `(4 * a * s * s * b) / t,`（分数和 softmax 漏了 dropout 的 mask（4as²b））：`7 failed`
8. `score: o.sel || o.fa ? 0 : (5 * a * s * s * b) / t,\n    attn: (2 * sbh) / d + (8 * sbh) / t,\n    mlp: (2 * sbh) / d` 改成 `score: o.fa ? 0 : (5 * a * s * s * b) / t,\n    attn: (2 * sbh) / d + (8 * sbh) / t,\n    mlp: o.sel ? 0 : (2 * sbh) / d`（选择性重算去掉的是 MLP 的一部分）：`7 failed`
9. `score: o.sel || o.fa ? 0 :` 改成 `score: o.fa ? 0 :`（选择性重算不起作用）：`6 failed`
10. `attn: (2 * sbh) / d + (8 * sbh) / t,` 改成 `attn: (2 * sbh) / d + (o.fa ? 0 : (8 * sbh) / t),`（FlashAttention 连 Q、K、V 也去掉）：`3 failed`
11. `ln: (4 * sbh) / d,` 改成 `ln: (2 * sbh) / d,`（LayerNorm 的输入按元素数算（不乘 2 字节））：`7 failed`
12. `mask: (2 * sbh) / d,` 改成 `mask: (4 * sbh) / d,`（dropout 的 mask 按 2 字节算）：`7 failed`
13. `mlp: (2 * sbh) / d + (16 * sbh) / t,` 改成 `mlp: (2 * sbh) / d + (12 * sbh) / t,`（GeLU 的输入按 h 而不是 4h 算（MLP 少 4sbh））：`7 failed`
14. `const sbh = s * b * h;` 改成 `const sbh = s * b * h * 2;`（又乘一次 2 字节）：`7 failed`
15. `if (!(Number.isInteger(s) && s > 0))` 改成 `if (!(Number.isInteger(s) && s >= 0))`（序列长度的守卫收 0）：`1 failed`
16. `if (!(Number.isInteger(t) && t > 0))` 改成 `if (!(t > 0))`（张量并行度的守卫收小数）：`1 failed`
17. `every((x) => typeof x === 'boolean')` 改成 `every((x) => x !== undefined)`（开关的守卫收 0、1）：`1 failed`
18. `x >= 1e6 && x < 999.5e12` 改成 `x >= 1e6 && x <= 999.5e12`（格式的上界）：`1 failed`
19. `x >= 1e6 && x < 999.5e12` 改成 `x >= 1e5 && x < 999.5e12`（格式的下界）：`1 failed`
20. `return `${(x / units[i][0]).toPrecision(3)}` 改成 `return `${(x / units[i][0]).toPrecision(4)}`（四位有效数字）：`5 failed`
21. `>= 1000) i += 1;` 改成 `> 1000) i += 1;`（进位到 1000 时不换单位）：`1 failed`
22. `if (!(r > 0 && r <= 1))` 改成 `if (!(r > 0 && r < 1))`（比例的守卫不收 1）：`5 failed`
23. `ratio: amPct(layer / layer0),` 改成 `ratio: amPct(layer / amLayer(s, t, NONE)),`（比例按只开张量并行的那一层算）：`2 failed`
24. `const base = amTerms(s, 1, NONE);` 改成 `const base = amTerms(s, t, NONE);`（「什么都不开」的读数用了当前的 t）：`2 failed`
25. `model0: amFmt(AM_SHAPE.L * layer0),` 改成 `model0: amFmt(AM_SHAPE.L * layer),`（96 层的两个读数一样）：`2 failed`
26. `ln: amFmt(now.ln),\n    mask: amFmt(now.mask),` 改成 `ln: amFmt(now.mask),\n    mask: amFmt(now.ln),`（两项的读数对调）：`2 failed`
27. `AM_SHAPE = { h: 12288, a: 96,` 改成 `AM_SHAPE = { h: 12288, a: 128,`（头数）：`7 failed`
28. `AM_INIT = { s: 1, t: 3,` 改成 `AM_INIT = { s: 1, t: 2,`（滑块的初值）：`3 failed`
29. `the sequence switch is an integer in [0, 5]` 改成 `the sequence switch is an integer in [0, 6]`（守卫的错误信息）：`1 failed`
30. `return fix(AMX.X0 + frac * AMX.BW);` 改成 `return fix(AMX.X0 + frac * (AMX.BW - 1));`（横坐标的比例尺）：`5 failed`
31. `    if (v === 0) continue;\n` 改成 ``（是 0 的段也画）：`3 failed`
32. `const x = Math.max(g.x, end);` 改成 `const x = g.x;`（接指针的矩形互相压住）：`2 failed`
33. `end = fix(Math.max(g.x + g.w, x + AMX.MINW));` 改成 `end = fix(Math.max(g.x + g.w, x + AMX.MINW / 2));`（接指针的矩形最窄 4）：`3 failed`
34. `return fix(last.x + last.w + 4);` 改成 `return fix(last.x + last.w + 2);`（合计离条的距离）：`3 failed`
35. `  LEGEND_Y2: 130,` 改成 `  LEGEND_Y2: 128,`（第二行图例）：`2 failed`
`src/components/viz/ActMemExplorer.tsx`：

36. `ln: 'LayerNorm', mask: 'dropout 的 mask'` 改成 `ln: 'dropout 的 mask', mask: 'LayerNorm'`（图例的名字换了）：`1 failed`
37. `ln: [4, AMX.LEGEND_Y2], mask: [86, AMX.LEGEND_Y2]` 改成 `ln: [86, AMX.LEGEND_Y2], mask: [4, AMX.LEGEND_Y2]`（图例两对的位置换了）：`1 failed`
38. `<p className="amx__row-read" data-hl="ln">` 改成 `<p className="amx__row-read" data-hl="mask">`（读数行的 key）：`2 failed`
39. `<b data-v="mlp">{rd.mlp}</b>` 改成 `<b data-v="mlp">{rd.mlp0}</b>`（MLP 那行写了什么都不开时的数）：`1 failed`
40. `<rect key={`v${y}`} className={`amx__seg amx__seg--${k}`}` 改成 `<rect key={`v${y}`} className="amx__seg"`（段没有颜色的类）：`2 failed`
41. `{`；${AM_SHAPE.L}\u00a0层 `}` 改成 `{`；${AM_SHAPE.L} 层 `}`（「96 层」没有不换行的空格）：`1 failed`
42. `label: '序列长度 s'` 改成 `label: '序列长度'`（滑块的名字）：`2 failed`
43. `const onOff = (v: number) => (v ? '开' : '关');` 改成 `const onOff = (v: number) => (v ? '是' : '否');`（开关的写法）：`3 failed`
44. `            {bars.flatMap(([segs, , y]) => segs.filter((g) => g.key === k).map((g) => <rect key={`v${y}`} className={`amx__seg amx__seg--${k}`} x={g.x} y={y} width={g.w} height={AMX.BAR_H} />))}\n            {bars.flatMap(([, hits, y]) => hits.filter((g) => g.key === k).map((g) => <rect key={`h${y}`} className="amx__hit" x={g.x} y={y} width={g.w} height={AMX.BAR_H} />))}` 改成 `            {bars.flatMap(([, hits, y]) => hits.filter((g) => g.key === k).map((g) => <rect key={`h${y}`} className="amx__hit" x={g.x} y={y} width={g.w} height={AMX.BAR_H} />))}\n            {bars.flatMap(([segs, , y]) => segs.filter((g) => g.key === k).map((g) => <rect key={`v${y}`} className={`amx__seg amx__seg--${k}`} x={g.x} y={y} width={g.w} height={AMX.BAR_H} />))}`（接指针的矩形画在看得见的段下面）：`1 failed`
45. `        {AM_TERMS.map((k) => (\n          <g key={k} className={`amx__set` 改成 `        {[...AM_TERMS].reverse().map((k) => (\n          <g key={k} className={`amx__set`（五组画的顺序倒过来）：`1 failed`
46. `{bars.flatMap(([, hits, y]) => hits.filter` 改成 `{[bars[0]].flatMap(([, hits, y]) => hits.filter`（当前设置那根条没有接指针的矩形）：`2 failed`
47. `<text className="amx__total" x={amTotalX(hb)} y={AMX.Y_BASE + 12}>\n          {rd.layer0}` 改成 `<text className="amx__total" x={amTotalX(hb)} y={AMX.Y_BASE + 12}>\n          {rd.layer}`（上面那根条的合计写了当前的）：`2 failed`
48. `<text className="amx__total" x={amTotalX(hn)}` 改成 `<text className="amx__total" x={amTotalX(hb)}`（下面的合计放在上面那根条的右端）：`1 failed`
49. `  [0.25, '25%'],` 改成 `  [0.25, '20%'],`（刻度的字）：`1 failed`
50. `是什么都不开的 ${rd.ratio}；` 改成 `是什么都不开的 ${rd.layer0}；`（读屏说明里的比例）：`1 failed`
51. `t = 1 时开不开一样` 改成 `t = 1 时也切`（说明里的字）：`1 failed`
52. `y={KEY_AT[k][1] - 8} width={10} height={8} />` 改成 `y={KEY_AT[k][1] - 10} width={10} height={8} />`（图例色块的位置）：`1 failed`

lib 的几条是 brief 点名的几种错：只开张量并行时把不该切的 $10sbh$ 也除以 $t$、该切的不除，$5as^2b$ 不除以 $t$ 或丢掉，选择性重算去掉错了项或不起作用，FlashAttention 多去掉了 $Q$、$K$、$V$，字节数（16 位的 2 字节、mask 的 1 字节）乘错，序列并行和 $t$ 的关系；还有读数的写法（有效数字、进位换单位、格式的范围）和守卫（两侧都钉了值，改了错误信息也要失败），「什么都不开」的读数用了当前的 $t$，两项读数对调，头数，滑块的初值，横坐标的比例尺，是 0 的段也画，接指针的矩形互相压住，图例的位置。组件的几条是图例的名字和位置、读数行的 key 和数、段的颜色类、不换行的空格、滑块的名字和开关的写法、画的次序、只给一根条接指针、两个合计的位置、刻度的字、读屏说明和说明里的字。

- [ ] **Step 8: README**

`README.md`，组件清单里 `AbsPosExplorer` 那一条的前面（Task 1 在它前面加了 `CollectivesExplorer`，本条接在它后面），加本任务的图：

原文：

```yaml
  - `AbsPosExplorer`（absolute-position 的 Explorable，
```

改成：

```yaml
  - `ActMemExplorer`（activation-recompute 的 Explorable，`client:visible`）：示意，按 2205.05198 v1 §4.1 的账算一层 Transformer 存下的激活，GPT-3 175B 的形状（h = 12288、a = 96、L = 96），micro-batch b = 1；激活按 16 位存，dropout 的 mask 每个元素 1 字节，MB、GB、TB 按 10 进制；只算 Transformer 层里的激活，不算嵌入、输出层和流水线在途的 micro-batch。两根横条同一个比例尺：上面是「什么都不开」（t = 1、三个开关都关，整根条 260 宽），下面是「当前设置」，每根从左往右堆五段：分数和 softmax（5as²b）、attention 的线性部分（10sbh）、MLP（18sbh）、LayerNorm 的输入（4sbh）、两个 dropout 的 mask（2sbh），条的右边是合计。只开张量并行时，LayerNorm 的输入、两个 mask、QKV 和 MLP 第一个线性层的输入（共 10sbh）每张卡存一份完整的，别的项除以 t；序列并行把这 10sbh 也除以 t，t = 1 时开不开一样；选择性重算和 FlashAttention 都不存分数和 softmax 那一段，两个都开也只去掉一次（FlashAttention 去掉它是本页推的，不算它每行存的 softmax 统计量）；整层重算每层只存输入，不在图里。五个滑块是「序列长度 s」（1024 到 32768 的六档，初值 2048）、「张量并行 t」（1、2、4、8，初值 8）和三个开关「序列并行」「选择性重算」「FlashAttention」（0、1 两档的滑块，写成关、开，初值都关）。读数：五项各几字节和什么都不开时各几字节，每层的合计和它是什么都不开的几成，96 层的合计和什么都不开时的；三位有效数字，单元测试把 6 × 4 × 2 × 2 种设定的读数逐个钉住，每个字节数和比例离四舍五入的中点都在末位的 0.002 以外（最近的是 s = 2048、t = 2、只开选择性重算时 96 层的 53.150220288 GB，差 0.0022）。默认每层 579 MB（什么都不开的 20.2%，96 层 55.6 GB），t = 8 时和表 2 的前五行一致：什么都不开 2.87 GB、张量并行 579 MB、加序列并行 359 MB、加选择性重算 327 MB、都开 107 MB（3.73%，96 层 10.3 GB）。数据和几何在 `src/lib/act-memory.ts`（`amTerms`、`amLayer`、`amReadouts`、`amFmt`、`amPct`、`amSegments`、`amHits`、`amTotalX`，守卫两侧都有测试），联动 key 是 `score`、`attn`、`mlp`、`ln`、`mask`（两根条里的那一段、它接指针的矩形、图例的那一对和一行读数；合计那一行没有 key）；窄的段接指针的矩形不窄于 8、往右借位置，合计写在接指针的矩形右边 4。`solutions/distributed/activation_recompute.py` 的 `figure_*` 孪生和本文件逐个设定对上。
  - `AbsPosExplorer`（absolute-position 的 Explorable，
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  151 passed (151)`、`Tests  1518 passed (1518)`（多了 `act-memory.test.tsx` 的 12 个）；pytest `1463 passed`（和 Task 4 以后一样）；`139 page(s) built`（和 Task 4 以后一样）。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（没有这个 venv 就跳过）
Expected：`1463 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1888 passed`、`12 skipped`（和 Task 4 以后一样，本任务没有页面）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -c "amx__" src/styles/viz.css`
Expected：`23`（新加的一节里写了 `amx__` 的行；开始前是 0）。

- [ ] **Step 10: 图的源文件里的措辞和缩写**

Run: `command grep -n "缩小\|少了*[ 0-9.]*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少\|乘以\|单作者\|省了*[ 0-9.]*倍\|慢了*[ 0-9.]*倍" src/lib/act-memory.ts src/components/viz/ActMemExplorer.tsx tests/unit/act-memory.test.tsx`
Expected：没有输出。

Run: `python3 -I .superpowers/sdd/15a-logs/scripts/figabbr.py src/components/viz/ActMemExplorer.tsx src/lib/act-memory.ts`
Expected：`ActMemExplorer.tsx []` 和 `act-memory.ts []`（图里的全大写词都已登记；`FlashAttention`、`LayerNorm` 不是全大写）。

Run: `python3 .superpowers/sdd/10c-logs/colons.py src/lib/act-memory.ts src/components/viz/ActMemExplorer.tsx tests/unit/act-memory.test.tsx`
Expected：没有输出（没有一句话里有两个全角冒号）。

- [ ] **Step 11: 提交**

```bash
git add src/lib/act-memory.ts src/components/viz/ActMemExplorer.tsx tests/unit/act-memory.test.tsx src/styles/viz.css README.md
git commit -m "feat: ActMemExplorer, activation-recompute's Explorable (a sketch of 2205.05198 v1 §4.1's per-layer activation count for GPT-3 175B's shape, h = 12288, a = 96, L = 96, micro-batch 1, 16-bit activations and 1-byte dropout masks, MB, GB and TB as powers of 10, only the Transformer layers): two stacked bars on one linear scale, 「什么都不开」 (t = 1, every switch off, the full 260 width) above and 「当前设置」 below, each with five segments left to right, the scores and softmax 5as²b, the attention's linear part 10sbh, the MLP 18sbh, the LayerNorm inputs 4sbh and the two block dropout masks 2sbh (the paper's 11sbh and 19sbh with their masks taken out, still sbh(34 + 5as/h) in all), and the layer's total right of each bar; tensor parallelism divides the 24sbh inside the blocks and 5as²b by t and keeps the 10sbh of the block inputs, LayerNorm inputs and masks whole (eq. 2), sequence parallelism divides those by t too (eq. 4) and changes nothing at t = 1, selective recomputation and FlashAttention each drop the 5as²b segment and together drop it once (FlashAttention's is the page's derivation, without its per-row softmax statistics); sliders for s (1024 to 32768, six powers of 2, starting at 2048) and t (1, 2, 4, 8, starting at 8) and three switches written as 0/1 sliders shown as 关 and 开 since Explorable takes sliders only; readout rows for each term now and with everything off, the layer's total and its share of everything off, and 96 layers, three significant digits with a no-break space before each unit, 579 MB, 20.2% and 55.6 GB at the default and table 2's first five rows at t = 8 (2.87 GB, 579 MB, 359 MB, 327 MB, 107 MB); data and geometry in src/lib/act-memory.ts with guards on both sides (amTerms, amLayer, amFmt, amPct, amReadouts, amSegments, amHits, amTotalX), the keys score, attn, mlp, ln and mask, each segment's transparent hit rect no narrower than 8 and borrowing to the right, the total 4 right of the last hit rect, a unit test pinning every readout at all 96 settings (none within 0.002 of a rounding midpoint in the last digit, the nearest 96 layers at s = 2048, t = 2 with selective recomputation, 53.150220288 GB), facts-act's 0.856, 2.013, 2.869, 0.579, 0.359, 0.327 and 0.107 GB, the segments, hit rects and totals at every setting, the groups and their drawing order, the labels, ticks, title, two legend rows and AM_PARAMS (52 mutations killed), the amx__ CSS section with the [data-hl-on] half of the hit rule after T1's clx__, and README's figure list (Vitest 151 files / 1518, pytest 1463 on torch 2.12.0 and 2.15.0, 139 pages)"
```

---

### Task 6: activation-recompute 知识点（Explorable 在 Task 5），分布式模块的第四页；mlp-backprop、zero-fsdp、tensor-parallel 指过来，flash-attention 列为相关

**推荐模型：** standard（解法、测试、页面、spec 照抄；glossary 一处、mlp-backprop 两处、flash-attention 一处、zero-fsdp 两处、tensor-parallel 两处、flash-attention 的 spec 一处、tensor-parallel 的 spec 两处、README 两处，都按原文替换）

**Files:**
- Create: `solutions/distributed/activation_recompute.py`、`solutions/distributed/test_activation_recompute.py`、`src/content/topics/distributed/activation-recompute.mdx`、`tests/e2e/activation-recompute.spec.ts`
- Modify: `src/data/glossary.ts`（`MFU` 一条后面登记 `HFU`）、`src/content/topics/coding/mlp-backprop.mdx`（`related`、`mlp-autodiff-modes` 讲显存代价的一段末尾）、`src/content/topics/inference/flash-attention.mdx`（`related`）、`tests/e2e/flash-attention.spec.ts`（`related` 的个数）、`src/content/topics/distributed/zero-fsdp.mdx`（`related`、`zero-what-remains` 第 1 条末尾）、`src/content/topics/distributed/tensor-parallel.mdx`（`related`、「直觉」最后一段末尾）、`tests/e2e/tensor-parallel.spec.ts`（`related` 的断言，删掉首页卡片的断言）、`README.md`（联动 key、解法清单）

**Interfaces:**
- Consumes：Task 5 的 `ActMemExplorer`（默认导出，`client:visible`；滑块名「序列长度 s」「张量并行 t」「序列并行」「选择性重算」「FlashAttention」；联动 key `score`、`attn`、`mlp`、`ln`、`mask`；类名和读数的 `b[data-v]` 见 Task 5 的 Produces）和 `src/lib/act-memory.ts` 的 `AM_SEQS`、`AM_TPS`、`AM_SHAPE`、`AM_TERMS`、守卫的错误信息，`tests/unit/act-memory.test.tsx` 的 `TABLE`（本任务的 `figure_terms`、`figure_layer`、`figure_fmt`、`figure_pct`、`figure_readouts` 和它们逐个对上，pytest 读这两个文件）；Task 4 的 tensor-parallel 页面、它的 spec 和 README 里它的两段（`related`、「直觉」最后一句、README 的锚点都是 Task 4 写的），Task 4 登记的 `SP`；Task 2 的 collectives-ddp（本模块第一页）和 Task 2、Task 3 改过的 zero-fsdp（`related` 末尾是 Task 2 加的 collectives-ddp；`zero-what-remains` 第 1 条 Task 3 没改）；params-flops 的 `MFU` 一条（只读，params-flops 已审过，不改）。
- Produces：
  - `solutions/distributed/activation_recompute.py`（CPU 上的 PyTorch，必做）：region 里的 `activation_bytes(s, b, h, a, t=1, sp=False, selective=False, flash=False)`（一层存下的激活的五项，返回 `{'score', 'attn', 'mlp', 'ln', 'mask'}` 的字节数）、`segment_sizes(n, segments)`（大小最多差 1、大的在前）、`checkpointed(blocks, x, segments)`（每段 `checkpoint(_run, list(blocks[lo:lo + k]), x, use_reentrant=False)`）、`best_segments(n)`（满足 $k(k + 1)\ge n$ 的最小的 $k$）；region 外的 `_num`、`_js`、`_int`、守卫 `_check_pos_int`、`_check_shape`、`_check_switches`、`_check_segments`、`_run`，`chen_cost(n, k)`（`Fraction`，$n/k + k$）、`full_recompute_bytes(s, b, h)`（$2sbh$），图的常数 `FIG_SEQS`、`FIG_TPS`、`FIG_SHAPE`、`FIG_TERMS` 和图的孪生。代码里挂的 key：`score`、`attn`、`mlp`、`ln`、`mask`（`activation_bytes` 返回的字典的五行）。
  - 页面 `distributed/activation-recompute`：标题「激活显存与重计算：每层激活的账、选择性重算与 offload」，`order: 4`，5 道题 `actmem-calc`（计算）、`actmem-checkpoint`（概念）、`actmem-cost`（概念）、`actmem-compare`（对比）、`actmem-handwrite`（手撕）；`related: [zero-fsdp, tensor-parallel, mlp-backprop, flash-attention]`；`papers` 6 篇（1604.06174、2205.05198、2205.14135 和只在追问里的 2609.14306、2610.13003、2611.09614）；速览 80、70%、2√n。
  - glossary 多了 `HFU`（详解在本页）；mlp-backprop、zero-fsdp、tensor-parallel 各接一句指向本页，四页的 `related` 都加上本页；README 的联动 key 清单在 tensor-parallel 的 key 后面多了本页的一段，解法清单在 `distributed/tensor_parallel.py` 那一条后面多了 `distributed/activation_recompute.py` 一条。模块页列出四页，首页卡片是「分布式训练 / Infra 4 个知识点 · 23 题」，它的数从 tensor-parallel 的 spec 移到本页的 spec。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/distributed/test_activation_recompute.py`：

```python
"""activation_recompute.py 的测试：每层激活的五项加起来是 2205.05198 v1 表 2 的六行（任意形状，精确的分数），GPT-3 175B 的数（0.856、2.013、2.869、0.579、0.359、0.327、0.107 GB）和计算题里的数；
checkpointed 的前向只存每段的输入，每个块的前向在反向时再跑一遍（forward pre-hook 计数），float64 下训练几步以后的 loss、梯度和参数和不重算时一模一样，块里有 dropout 时也一样（默认恢复随机数状态），
不恢复时就不一样；use_reentrant 不写时警告、按 True 跑；torch 的 checkpoint_sequential 最后一段不重算；1604.06174 的 n/k + k 在 √n 四舍五入处最小；守卫的两侧，不改调用者的输入；
图的孪生和 src/lib/act-memory.ts、tests/unit/act-memory.test.tsx 的读数逐个对上，守卫和错误信息一样。
torch 的默认值只用 inspect 读：inspect.signature 读 checkpoint 的 use_reentrant、early_stop 和 save_on_cpu 的 pin_memory，preserve_rng_state 在 torch 2.15.0 的签名里，
在 torch 2.12.0 里是 **kwargs 里取的，用 inspect.getsource 读那一行。在 torch 2.12.0 和 2.15.0 上跑过。"""
import copy
import inspect
import math
import os
import re
import warnings
from fractions import Fraction

import numpy as np
import pytest
import torch
from torch.utils.checkpoint import checkpoint, checkpoint_sequential

from activation_recompute import (
    FIG_SEQS,
    FIG_SHAPE,
    FIG_TERMS,
    FIG_TPS,
    _js,
    _run,
    activation_bytes,
    best_segments,
    checkpointed,
    chen_cost,
    figure_fmt,
    figure_layer,
    figure_pct,
    figure_readouts,
    figure_terms,
    full_recompute_bytes,
    segment_sizes,
)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GPT3 = dict(h=12288, a=96)
BAD_INTS = (0, -1, 1.5, float('nan'), float('inf'), True, np.True_, '2')


class Block(torch.nn.Module):
    """一个 pre-LN 的 MLP 块，带残差，输出前一个 dropout；float64"""

    def __init__(self, d, p):
        super().__init__()
        self.ln = torch.nn.LayerNorm(d, dtype=torch.float64)
        self.fc1 = torch.nn.Linear(d, 4 * d, dtype=torch.float64)
        self.fc2 = torch.nn.Linear(4 * d, d, dtype=torch.float64)
        self.drop = torch.nn.Dropout(p)

    def forward(self, x):
        return x + self.drop(self.fc2(torch.nn.functional.gelu(self.fc1(self.ln(x)))))


def make_blocks(n, p=0.0, d=8, seed=0):
    torch.manual_seed(seed)
    return torch.nn.ModuleList([Block(d, p) for _ in range(n)])


def _layer(**kw):
    return sum(activation_bytes(**kw).values())


def test_the_five_terms_add_up_to_the_six_rows_of_table_2():
    # 任意形状（含 b = 2 和 MT-NLG 的 h = 20480、a = 128），和表 2 按精确的分数比：五项都是整数除以 t，t 是 2 的幂时浮点数也是精确的；
    # t = 3 时每项除以 3 各舍入一次，相对误差给 2e-16（实测最多 7.9e-17）
    worst = 0
    for s, b, h, a in ((2048, 1, 12288, 96), (2048, 2, 20480, 128), (1000, 3, 768, 12), (4096, 1, 4096, 32)):
        for t in (1, 2, 3, 4, 8, 16):
            sbh = Fraction(s * b * h)
            r = lambda sp, sel, fa=False: sum(Fraction(v) for v in activation_bytes(s, b, h, a, t, sp, sel, fa).values())
            q = Fraction(5 * a * s, h)
            for got, want in (
                (r(False, False), sbh * (34 + q) if t == 1 else sbh * (10 + Fraction(24, t) + q / t)),  # 式 1、式 2
                (r(True, False), sbh / t * (34 + q)),  # 式 4
                (r(False, True), sbh * (10 + Fraction(24, t))),  # 张量并行加选择性重算
                (r(True, True), 34 * sbh / t),  # 再加序列并行（式 6 的一层）
            ):
                if t == 3:
                    worst = max(worst, abs(got - want) / want)
                else:
                    assert got == want
            # FlashAttention 去掉的和选择性重算一样，两个都开也只去掉一次
            assert r(False, False, True) == r(False, True) and r(True, True, True) == r(True, True)
    assert 0 < worst < Fraction(2, 10**16)
    # 逐项：五段是 34sbh 和 5as²b；只开张量并行时不除以 t 的是 LayerNorm 的输入 4、两个 mask 2、QKV 和第一个线性层的输入各 2，共 10
    s = 2048
    sbh = s * GPT3['h']
    x = activation_bytes(s, 1, **GPT3)
    assert list(x) == list(FIG_TERMS)
    assert [x['attn'] / sbh, x['mlp'] / sbh, x['ln'] / sbh, x['mask'] / sbh, x['score'] / (GPT3['a'] * s * s)] == [10, 18, 4, 2, 5]
    y = activation_bytes(s, 1, **GPT3, t=8)
    assert [y['attn'] / sbh, y['mlp'] / sbh, y['ln'] / sbh, y['mask'] / sbh, y['score'] * 8 / (GPT3['a'] * s * s)] == [3, 4, 4, 2, 5]
    z = activation_bytes(s, 1, **GPT3, t=8, sp=True)
    assert [z[k] * 8 / sbh for k in ('attn', 'mlp', 'ln', 'mask')] == [10, 18, 4, 2]
    # t = 1 时序列并行开不开一样；整层重算每层 2sbh，不除以 t
    assert activation_bytes(s, 1, **GPT3, sp=True) == x
    assert full_recompute_bytes(s, 1, GPT3['h']) == 2 * sbh == 50331648


def test_the_gpt3_numbers_and_the_calc_answer():
    s, L = 2048, 96
    gb = lambda v: round(v / 1e9, 3)
    assert 5 * GPT3['a'] * s / GPT3['h'] == 80
    assert gb(34 * s * GPT3['h']) == 0.856 and gb(activation_bytes(s, 1, **GPT3)['score']) == 2.013
    rows = [_layer(s=s, b=1, **GPT3), _layer(s=s, b=1, **GPT3, t=8), _layer(s=s, b=1, **GPT3, t=8, sp=True), _layer(s=s, b=1, **GPT3, t=8, selective=True), _layer(s=s, b=1, **GPT3, t=8, sp=True, selective=True), full_recompute_bytes(s, 1, GPT3['h'])]
    assert [gb(v) for v in rows] == [2.869, 0.579, 0.359, 0.327, 0.107, 0.05]
    assert [round(L * v / 1e9, 2) for v in rows] == [275.41, 55.57, 34.43, 31.41, 10.27, 4.83]
    # 选择性重算省下 80/114 = 70.2%（MT-NLG 的 64/98 = 65.3%）；序列并行加选择性重算是只开张量并行的 1/5.41（论文说「5x」）
    assert round(1 - _layer(s=s, b=1, **GPT3, selective=True) / rows[0], 3) == 0.702
    assert round(1 - _layer(s=s, b=1, h=20480, a=128, selective=True) / _layer(s=s, b=1, h=20480, a=128), 3) == 0.653
    assert rows[1] / rows[4] == 23 / 4.25 and round(rows[1] / rows[4], 2) == 5.41
    # 计算题：表 3 的切法 t = 8、p = 8、交错 m = 3，第一级流水线存 L(1 + (p − 1)/(pm)) = 124 层的激活
    layers = Fraction(L) * (1 + Fraction(8 - 1, 8 * 3))
    assert layers == 124
    assert [figure_fmt(124 * v) for v in rows] == ['356\u00a0GB', '71.8\u00a0GB', '44.5\u00a0GB', '40.6\u00a0GB', '13.3\u00a0GB', '6.24\u00a0GB']
    # 放得下吗：175B 个参数每个 16 字节、切成 t × p = 64 份是每张卡 43.75 GB，加上第一级的激活，只有两个都开时在 80 GB 以内（约 57 GB）
    state = 175e9 * 16 / 64
    assert state == 43.75e9
    assert [round((124 * v + state) / 1e9, 2) for v in rows[1:5]] == [115.52, 88.22, 84.32, 57.01]
    # 对比题：s = 32768、t = 1 时什么都不开的一层里分数和 softmax 占 97.4%
    assert round(activation_bytes(32768, 1, **GPT3)['score'] / _layer(s=32768, b=1, **GPT3), 3) == 0.974
    # 整层重算多做一遍前向：HFU/MFU = 1 + (1/3)(1 + s/6h)/(1 + s/6h + v/12hL)，175B 是 1.332（本页推的）；论文的方法是 1 + s/6h = 1.028
    h, v = GPT3['h'], 51200
    ratio = 1 + Fraction(1, 3) * (1 + Fraction(s, 6 * h)) / (1 + Fraction(s, 6 * h) + Fraction(v, 12 * h * L))
    assert round(float(ratio), 3) == 1.332 and round(1 + s / (6 * h), 3) == 1.028
    # 表 5：整层重算和本文方法的迭代时间之比减 1 就是吞吐的提升；MFU × (1 + s/6h)（h 是表 3 里各自的隐藏维度）约是 HFU，差不到 0.15（实测最多 0.11，22B 的 43.81 对 43.7）
    for hh, full, ours, gain, mfu, hfu in ((6144, 1.42, 1.10, 29.0, 41.5, 43.7), (12288, 18.13, 13.75, 31.8, 51.4, 52.8), (20480, 49.05, 37.83, 29.7, 56.0, 57.0), (25600, 94.42, 71.49, 32.1, 56.3, 57.0)):
        # 两个时间各只有三四位有效数字，算出的提升和表里的差不到 0.1 个百分点（实测最多 0.09，22B 的 29.09 对 29.0）
        assert abs(100 * (full / ours - 1) - gain) < 0.1
        assert abs(mfu * (1 + s / (6 * hh)) - hfu) < 0.15
    # 1604.06174：96 层分 10 段，存 19.6 层的激活；16 层分 4 段是 8 = 2√16
    assert best_segments(96) == 10 and chen_cost(96, 10) == Fraction(98, 5)
    assert best_segments(16) == 4 and chen_cost(16, 4) == 8


def test_checkpointed_saves_only_the_segment_inputs():
    blocks = make_blocks(6)
    x = torch.randn(3, 8, dtype=torch.float64)
    seen = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: seen.append(t) or t, lambda t: t):
        y = checkpointed(blocks, x, 3)
    # 外面的 hook 只看到三段的输入（各 3 × 8）；段里要存的张量交给 checkpoint 自己的 hook，前向时一个都不存
    assert len(seen) == 3 and all(t.shape == (3, 8) for t in seen) and torch.equal(seen[0], x)
    assert torch.equal(seen[1], _run(blocks[:2], x)) and torch.equal(seen[2], _run(blocks[:4], x))
    plain, one = [], []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: plain.append(t) or t, lambda t: t):
        z = _run(blocks, x)
    with torch.autograd.graph.saved_tensors_hooks(lambda t: one.append(t) or t, lambda t: t):
        blocks[0](x)
    # 不重算时每个块存的一样多（LayerNorm、两个线性层、GeLU 的输入和统计量，还有权重），比一段的输入多得多
    assert len(plain) == 6 * len(one) and len(one) > 5
    assert torch.equal(y, z)


def test_a_checkpointed_block_runs_its_forward_twice():
    blocks = make_blocks(6)
    pre, post = [0] * 6, [0] * 6
    hooks = []
    for i, blk in enumerate(blocks):
        hooks.append(blk.register_forward_pre_hook(lambda m, a, i=i: pre.__setitem__(i, pre[i] + 1)))
        hooks.append(blk.register_forward_hook(lambda m, a, o, i=i: post.__setitem__(i, post[i] + 1)))
    x = torch.randn(3, 8, dtype=torch.float64)
    y = checkpointed(blocks, x, 2)
    assert pre == [1] * 6 and post == [1] * 6
    y.sum().backward()
    # 反向时每一段的前向重跑一遍：每个块的 forward 都进了两次
    assert pre == [2] * 6
    # early_stop 默认是 True：重算到这一段要存的最后一个张量就停，段里最后一块的 forward 没走完，它的 forward hook 不触发
    assert inspect.signature(checkpoint).parameters['early_stop'].default is True
    assert post == [2, 2, 1, 2, 2, 1]
    pre[:], post[:] = [0] * 6, [0] * 6
    checkpoint(_run, list(blocks[:3]), x, use_reentrant=False, early_stop=False).sum().backward()
    assert pre[:3] == [2, 2, 2] and post[:3] == [2, 2, 2]
    pre[:], post[:] = [0] * 6, [0] * 6
    _run(blocks, x).sum().backward()
    assert pre == [1] * 6 and post == [1] * 6
    # torch 的 checkpoint_sequential：每段 n // segments 个块，余下的都在最后一段，最后一段不重算
    pre[:] = [0] * 6
    w = checkpoint_sequential(list(blocks), 4, x, use_reentrant=False)
    w.sum().backward()
    assert pre == [2, 2, 2, 1, 1, 1] and torch.equal(w, y)
    for hk in hooks:
        hk.remove()


@pytest.mark.parametrize('segments', [1, 2, 4, 6])
@pytest.mark.parametrize('p', [0.0, 0.3])
def test_training_for_several_steps_matches_the_plain_run_exactly(segments, p):
    plain = make_blocks(6, p=p)
    ckpt = copy.deepcopy(plain)
    opt_a = torch.optim.Adam(plain.parameters(), lr=1e-2)
    opt_b = torch.optim.Adam(ckpt.parameters(), lr=1e-2)
    data = torch.Generator().manual_seed(1)
    for step in range(5):
        x = torch.randn(4, 3, 8, dtype=torch.float64, generator=data)
        out = []
        for model, opt, run in ((plain, opt_a, lambda m: _run(m, x)), (ckpt, opt_b, lambda m: checkpointed(m, x, segments))):
            torch.manual_seed(100 + step)  # 两次前向的 dropout 从同一个随机数状态开始
            opt.zero_grad()
            loss = (run(model) ** 2).mean()
            loss.backward()
            out.append((loss.detach(), torch.get_rng_state()))
            opt.step()
        # float64 的 CPU 上重算出来的每个张量和第一次一样，所以 loss、梯度、走完一步的参数都完全相等（rtol = atol = 0，实测差 0）
        assert torch.equal(out[0][0], out[1][0])
        # 重算不动全局的随机数状态：反向以后两边的状态一样
        assert torch.equal(out[0][1], out[1][1])
        for a, b in zip(plain.parameters(), ckpt.parameters()):
            assert torch.equal(a.grad, b.grad) and torch.equal(a, b)
    if p:
        # dropout 真的在起作用：训练模式和 eval 模式的输出不一样
        z = torch.randn(3, 8, dtype=torch.float64)
        assert not torch.equal(_run(plain, z), _run(plain.eval(), z))


def test_dropout_needs_the_rng_state_and_it_is_preserved_by_default():
    p = inspect.signature(checkpoint).parameters
    if 'preserve_rng_state' in p:  # torch 2.15.0：写在签名里
        assert p['preserve_rng_state'].default is True
    else:  # torch 2.12.0：从 **kwargs 里取，默认 True
        assert 'kwargs.pop("preserve_rng_state", True)' in inspect.getsource(checkpoint)
    grads = []
    for run in (
        lambda m, x: _run(m, x),
        lambda m, x: checkpointed(m, x, 2),
        lambda m, x: checkpoint(_run, list(m), x, use_reentrant=False, preserve_rng_state=False),
    ):
        blocks = make_blocks(4, p=0.5)
        x = torch.randn(3, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(2))
        torch.manual_seed(7)
        run(blocks, x).sum().backward()
        grads.append([q.grad for q in blocks.parameters()])
    assert all(torch.equal(a, b) for a, b in zip(grads[0], grads[1]))
    # 不恢复随机数状态时，重算用的是反向时的状态，dropout 的 mask 换了一套，梯度就错了（不报错：默认只核对重算出的张量的形状、类型和设备）
    assert inspect.signature(checkpoint).parameters['determinism_check'].default == 'default'
    assert not all(torch.equal(a, b) for a, b in zip(grads[0], grads[2]))


def test_use_reentrant_has_to_be_written_out():
    assert inspect.signature(checkpoint).parameters['use_reentrant'].default is None
    lin = torch.nn.Linear(3, 2, dtype=torch.float64)
    x = torch.arange(6, dtype=torch.float64).reshape(2, 3)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        y = checkpoint(lin, x)
    msgs = [str(w.message) for w in caught]
    assert any(m.startswith('torch.utils.checkpoint: the use_reentrant parameter should be passed explicitly.') for m in msgs)
    # 不写时按 use_reentrant=True 跑：输入都不要梯度时输出也不要（torch 警告「Gradients will be None」），lin 的参数拿不到梯度
    assert 'None of the inputs have requires_grad=True. Gradients will be None' in msgs
    assert not y.requires_grad
    y = checkpoint(lin, x, use_reentrant=False)
    assert y.requires_grad
    y.sum().backward()
    assert lin.weight.grad.tolist() == [[3.0, 5.0, 7.0], [3.0, 5.0, 7.0]]
    # checkpointed 的输入不要梯度时，块里参数的梯度照样和不重算时一样
    blocks = make_blocks(3)
    checkpointed(blocks, x[:, :2].repeat(1, 4), 3).sum().backward()
    g = [q.grad.clone() for q in blocks.parameters()]
    blocks.zero_grad()
    _run(blocks, x[:, :2].repeat(1, 4)).sum().backward()
    assert all(torch.equal(a, q.grad) for a, q in zip(g, blocks.parameters()))


def test_save_on_cpu_is_there_and_does_not_change_the_gradients():
    # 激活 offload：前向存的张量放到 CPU 内存，反向时再拷回来；pin_memory 默认 False（在 CPU 上跑，只核对结果不变）
    assert inspect.signature(torch.autograd.graph.save_on_cpu.__init__).parameters['pin_memory'].default is False
    blocks = make_blocks(3)
    x = torch.randn(3, 8, dtype=torch.float64)
    _run(blocks, x).sum().backward()
    g = [q.grad.clone() for q in blocks.parameters()]
    blocks.zero_grad()
    with torch.autograd.graph.save_on_cpu():
        y = _run(blocks, x)
    y.sum().backward()
    assert all(torch.equal(a, q.grad) for a, q in zip(g, blocks.parameters()))


def test_segment_sizes_and_the_square_root_rule():
    assert segment_sizes(10, 3) == [4, 3, 3] and segment_sizes(6, 6) == [1] * 6 and segment_sizes(7, 1) == [7] and segment_sizes(96, 10) == [10] * 6 + [9] * 4
    for n in range(1, 40):
        for k in range(1, n + 1):
            sz = segment_sizes(n, k)
            assert sum(sz) == n and len(sz) == k and max(sz) - min(sz) <= 1 and sz == sorted(sz, reverse=True)
    for n in range(1, 401):
        costs = [chen_cost(n, k) for k in range(1, n + 1)]
        best = min(costs)
        k = best_segments(n)
        # 枚举所有 k：best_segments 是 n/k + k 最小处里最小的 k，就是 √n 四舍五入（√n 从不正好是半整数）
        assert chen_cost(n, k) == best and costs.index(best) + 1 == k
        assert k == math.floor(math.sqrt(n) + 0.5)
        assert chen_cost(n, k) >= 2 * math.sqrt(n) - 1e-12
    # 取整的方向：n = 7 时 √7 ≈ 2.65，往下取整的 2 是 5.5，3 是 16/3；n = 11 时 √11 ≈ 3.32，往上取整的 4 是 6.75，3 是 20/3
    assert best_segments(7) == 3 and chen_cost(7, 2) == Fraction(11, 2) and chen_cost(7, 3) == Fraction(16, 3)
    assert best_segments(11) == 3 and chen_cost(11, 4) == Fraction(27, 4) and chen_cost(11, 3) == Fraction(20, 3)
    # k(k + 1) = n 时 k 和 k + 1 一样好，取少的那个
    assert best_segments(12) == 3 and chen_cost(12, 3) == chen_cost(12, 4) == 7
    assert best_segments(1) == 1 and best_segments(2) == 1 and best_segments(3) == 2


def test_guards_on_both_sides():
    for bad in BAD_INTS:
        for name, kw in (('the sequence length', 's'), ('the micro-batch size', 'b'), ('the hidden size', 'h'), ('the number of heads', 'a'), ('the tensor-parallel degree', 't')):
            args = dict(s=2048, b=1, h=12288, a=96, t=8)
            args[kw] = bad
            with pytest.raises(ValueError, match=rf'^{name} must be a positive integer, got {re.escape(_js(bad))}$'):
                activation_bytes(**args)
        with pytest.raises(ValueError, match=rf'^the number of blocks must be a positive integer, got {re.escape(_js(bad))}$'):
            best_segments(bad)
        with pytest.raises(ValueError, match=rf'^the number of blocks must be a positive integer, got {re.escape(_js(bad))}$'):
            segment_sizes(bad, 1)
        for name, i in (('the sequence length', 0), ('the micro-batch size', 1), ('the hidden size', 2)):
            args = [2048, 1, 12288]
            args[i] = bad
            with pytest.raises(ValueError, match=rf'^{name} must be a positive integer, got {re.escape(_js(bad))}$'):
                full_recompute_bytes(*args)
    for bad in (1, 0, None, 'yes', np.True_):
        for i in range(3):
            sw = [False, False, False]
            sw[i] = bad
            with pytest.raises(ValueError, match=r'^the switches sp, selective, flash must be True or False, got '):
                activation_bytes(2048, 1, 12288, 96, 8, *sw)
    for bad in (0, 7, 1.5, True, float('nan')):
        with pytest.raises(ValueError, match=rf'^segments must be an integer in \[1, 6\], got {re.escape(_js(bad))}$'):
            segment_sizes(6, bad)
        with pytest.raises(ValueError, match=rf'^segments must be an integer in \[1, 6\], got {re.escape(_js(bad))}$'):
            checkpointed(make_blocks(6), torch.zeros(1, 8, dtype=torch.float64), bad)
        with pytest.raises(ValueError, match=rf'^segments must be an integer in \[1, 6\], got {re.escape(_js(bad))}$'):
            chen_cost(6, bad)
    with pytest.raises(ValueError, match=r'^the number of blocks must be a positive integer, got 0$'):
        checkpointed([], torch.zeros(1, 8), 1)
    # 正好在边上的都收
    assert segment_sizes(1, 1) == [1] and activation_bytes(1, 1, 1, 1)['score'] == 5 and full_recompute_bytes(1, 1, 1) == 2


def test_the_inputs_are_not_changed():
    blocks = make_blocks(4, p=0.3)
    before = [q.detach().clone() for q in blocks.parameters()]
    ids = [id(m) for m in blocks]
    x = torch.randn(3, 8, dtype=torch.float64, requires_grad=True)
    x0 = x.detach().clone()
    torch.manual_seed(0)
    checkpointed(blocks, x, 2).sum().backward()
    assert torch.equal(x.detach(), x0) and x.grad is not None
    assert [id(m) for m in blocks] == ids and len(blocks) == 4
    assert all(torch.equal(a, q.detach()) for a, q in zip(before, blocks.parameters()))


# tests/unit/act-memory.test.tsx 的 TABLE：每档序列长度一行，「t、序列并行（s）、不存分数和 softmax（r），后面是五项/每层/比例/96 层」，不断行的空格写成普通空格
TABLE = [
  '1:503 MB/126 MB/226 MB/50.3 MB/25.2 MB/931 MB/100%/89.4 GB 1r:0/126 MB/226 MB/50.3 MB/25.2 MB/428 MB/45.9%/41.1 GB 1s:503 MB/126 MB/226 MB/50.3 MB/25.2 MB/931 MB/100%/89.4 GB 1sr:0/126 MB/226 MB/50.3 MB/25.2 MB/428 MB/45.9%/41.1 GB 2:252 MB/75.5 MB/126 MB/50.3 MB/25.2 MB/528 MB/56.8%/50.7 GB 2r:0/75.5 MB/126 MB/50.3 MB/25.2 MB/277 MB/29.7%/26.6 GB 2s:252 MB/62.9 MB/113 MB/25.2 MB/12.6 MB/466 MB/50.0%/44.7 GB 2sr:0/62.9 MB/113 MB/25.2 MB/12.6 MB/214 MB/23.0%/20.5 GB 4:126 MB/50.3 MB/75.5 MB/50.3 MB/25.2 MB/327 MB/35.1%/31.4 GB 4r:0/50.3 MB/75.5 MB/50.3 MB/25.2 MB/201 MB/21.6%/19.3 GB 4s:126 MB/31.5 MB/56.6 MB/12.6 MB/6.29 MB/233 MB/25.0%/22.3 GB 4sr:0/31.5 MB/56.6 MB/12.6 MB/6.29 MB/107 MB/11.5%/10.3 GB 8:62.9 MB/37.7 MB/50.3 MB/50.3 MB/25.2 MB/226 MB/24.3%/21.7 GB 8r:0/37.7 MB/50.3 MB/50.3 MB/25.2 MB/164 MB/17.6%/15.7 GB 8s:62.9 MB/15.7 MB/28.3 MB/6.29 MB/3.15 MB/116 MB/12.5%/11.2 GB 8sr:0/15.7 MB/28.3 MB/6.29 MB/3.15 MB/53.5 MB/5.74%/5.13 GB',
  '1:2.01 GB/252 MB/453 MB/101 MB/50.3 MB/2.87 GB/100%/275 GB 1r:0/252 MB/453 MB/101 MB/50.3 MB/856 MB/29.8%/82.1 GB 1s:2.01 GB/252 MB/453 MB/101 MB/50.3 MB/2.87 GB/100%/275 GB 1sr:0/252 MB/453 MB/101 MB/50.3 MB/856 MB/29.8%/82.1 GB 2:1.01 GB/151 MB/252 MB/101 MB/50.3 MB/1.56 GB/54.4%/150 GB 2r:0/151 MB/252 MB/101 MB/50.3 MB/554 MB/19.3%/53.2 GB 2s:1.01 GB/126 MB/226 MB/50.3 MB/25.2 MB/1.43 GB/50.0%/138 GB 2sr:0/126 MB/226 MB/50.3 MB/25.2 MB/428 MB/14.9%/41.1 GB 4:503 MB/101 MB/151 MB/101 MB/50.3 MB/906 MB/31.6%/87.0 GB 4r:0/101 MB/151 MB/101 MB/50.3 MB/403 MB/14.0%/38.7 GB 4s:503 MB/62.9 MB/113 MB/25.2 MB/12.6 MB/717 MB/25.0%/68.9 GB 4sr:0/62.9 MB/113 MB/25.2 MB/12.6 MB/214 MB/7.46%/20.5 GB 8:252 MB/75.5 MB/101 MB/101 MB/50.3 MB/579 MB/20.2%/55.6 GB 8r:0/75.5 MB/101 MB/101 MB/50.3 MB/327 MB/11.4%/31.4 GB 8s:252 MB/31.5 MB/56.6 MB/12.6 MB/6.29 MB/359 MB/12.5%/34.4 GB 8sr:0/31.5 MB/56.6 MB/12.6 MB/6.29 MB/107 MB/3.73%/10.3 GB',
  '1:8.05 GB/503 MB/906 MB/201 MB/101 MB/9.76 GB/100%/937 GB 1r:0/503 MB/906 MB/201 MB/101 MB/1.71 GB/17.5%/164 GB 1s:8.05 GB/503 MB/906 MB/201 MB/101 MB/9.76 GB/100%/937 GB 1sr:0/503 MB/906 MB/201 MB/101 MB/1.71 GB/17.5%/164 GB 2:4.03 GB/302 MB/503 MB/201 MB/101 MB/5.13 GB/52.6%/493 GB 2r:0/302 MB/503 MB/201 MB/101 MB/1.11 GB/11.3%/106 GB 2s:4.03 GB/252 MB/453 MB/101 MB/50.3 MB/4.88 GB/50.0%/469 GB 2sr:0/252 MB/453 MB/101 MB/50.3 MB/856 MB/8.76%/82.1 GB 4:2.01 GB/201 MB/302 MB/201 MB/101 MB/2.82 GB/28.9%/271 GB 4r:0/201 MB/302 MB/201 MB/101 MB/805 MB/8.25%/77.3 GB 4s:2.01 GB/126 MB/226 MB/50.3 MB/25.2 MB/2.44 GB/25.0%/234 GB 4sr:0/126 MB/226 MB/50.3 MB/25.2 MB/428 MB/4.38%/41.1 GB 8:1.01 GB/151 MB/201 MB/201 MB/101 MB/1.66 GB/17.0%/159 GB 8r:0/151 MB/201 MB/201 MB/101 MB/654 MB/6.70%/62.8 GB 8s:1.01 GB/62.9 MB/113 MB/25.2 MB/12.6 MB/1.22 GB/12.5%/117 GB 8sr:0/62.9 MB/113 MB/25.2 MB/12.6 MB/214 MB/2.19%/20.5 GB',
  '1:32.2 GB/1.01 GB/1.81 GB/403 MB/201 MB/35.6 GB/100%/3.42 TB 1r:0/1.01 GB/1.81 GB/403 MB/201 MB/3.42 GB/9.60%/329 GB 1s:32.2 GB/1.01 GB/1.81 GB/403 MB/201 MB/35.6 GB/100%/3.42 TB 1sr:0/1.01 GB/1.81 GB/403 MB/201 MB/3.42 GB/9.60%/329 GB 2:16.1 GB/604 MB/1.01 GB/403 MB/201 MB/18.3 GB/51.4%/1.76 TB 2r:0/604 MB/1.01 GB/403 MB/201 MB/2.21 GB/6.21%/213 GB 2s:16.1 GB/503 MB/906 MB/201 MB/101 MB/17.8 GB/50.0%/1.71 TB 2sr:0/503 MB/906 MB/201 MB/101 MB/1.71 GB/4.80%/164 GB 4:8.05 GB/403 MB/604 MB/403 MB/201 MB/9.66 GB/27.1%/928 GB 4r:0/403 MB/604 MB/403 MB/201 MB/1.61 GB/4.52%/155 GB 4s:8.05 GB/252 MB/453 MB/101 MB/50.3 MB/8.91 GB/25.0%/855 GB 4sr:0/252 MB/453 MB/101 MB/50.3 MB/856 MB/2.40%/82.1 GB 8:4.03 GB/302 MB/403 MB/403 MB/201 MB/5.34 GB/15.0%/512 GB 8r:0/302 MB/403 MB/403 MB/201 MB/1.31 GB/3.67%/126 GB 8s:4.03 GB/126 MB/226 MB/50.3 MB/25.2 MB/4.45 GB/12.5%/428 GB 8sr:0/126 MB/226 MB/50.3 MB/25.2 MB/428 MB/1.20%/41.1 GB',
  '1:129 GB/2.01 GB/3.62 GB/805 MB/403 MB/136 GB/100%/13.0 TB 1r:0/2.01 GB/3.62 GB/805 MB/403 MB/6.85 GB/5.04%/657 GB 1s:129 GB/2.01 GB/3.62 GB/805 MB/403 MB/136 GB/100%/13.0 TB 1sr:0/2.01 GB/3.62 GB/805 MB/403 MB/6.85 GB/5.04%/657 GB 2:64.4 GB/1.21 GB/2.01 GB/805 MB/403 MB/68.9 GB/50.7%/6.61 TB 2r:0/1.21 GB/2.01 GB/805 MB/403 MB/4.43 GB/3.26%/425 GB 2s:64.4 GB/1.01 GB/1.81 GB/403 MB/201 MB/67.8 GB/50.0%/6.51 TB 2sr:0/1.01 GB/1.81 GB/403 MB/201 MB/3.42 GB/2.52%/329 GB 4:32.2 GB/805 MB/1.21 GB/805 MB/403 MB/35.4 GB/26.1%/3.40 TB 4r:0/805 MB/1.21 GB/805 MB/403 MB/3.22 GB/2.37%/309 GB 4s:32.2 GB/503 MB/906 MB/201 MB/101 MB/33.9 GB/25.0%/3.26 TB 4sr:0/503 MB/906 MB/201 MB/101 MB/1.71 GB/1.26%/164 GB 8:16.1 GB/604 MB/805 MB/805 MB/403 MB/18.7 GB/13.8%/1.80 TB 8r:0/604 MB/805 MB/805 MB/403 MB/2.62 GB/1.93%/251 GB 8s:16.1 GB/252 MB/453 MB/101 MB/50.3 MB/17.0 GB/12.5%/1.63 TB 8sr:0/252 MB/453 MB/101 MB/50.3 MB/856 MB/0.631%/82.1 GB',
  '1:515 GB/4.03 GB/7.25 GB/1.61 GB/805 MB/529 GB/100%/50.8 TB 1r:0/4.03 GB/7.25 GB/1.61 GB/805 MB/13.7 GB/2.59%/1.31 TB 1s:515 GB/4.03 GB/7.25 GB/1.61 GB/805 MB/529 GB/100%/50.8 TB 1sr:0/4.03 GB/7.25 GB/1.61 GB/805 MB/13.7 GB/2.59%/1.31 TB 2:258 GB/2.42 GB/4.03 GB/1.61 GB/805 MB/267 GB/50.4%/25.6 TB 2r:0/2.42 GB/4.03 GB/1.61 GB/805 MB/8.86 GB/1.67%/850 GB 2s:258 GB/2.01 GB/3.62 GB/805 MB/403 MB/265 GB/50.0%/25.4 TB 2sr:0/2.01 GB/3.62 GB/805 MB/403 MB/6.85 GB/1.29%/657 GB 4:129 GB/1.61 GB/2.42 GB/1.61 GB/805 MB/135 GB/25.6%/13.0 TB 4r:0/1.61 GB/2.42 GB/1.61 GB/805 MB/6.44 GB/1.22%/618 GB 4s:129 GB/1.01 GB/1.81 GB/403 MB/201 MB/132 GB/25.0%/12.7 TB 4sr:0/1.01 GB/1.81 GB/403 MB/201 MB/3.42 GB/0.647%/329 GB 8:64.4 GB/1.21 GB/1.61 GB/1.61 GB/805 MB/69.7 GB/13.2%/6.69 TB 8r:0/1.21 GB/1.61 GB/1.61 GB/805 MB/5.23 GB/0.989%/503 GB 8s:64.4 GB/503 MB/906 MB/201 MB/101 MB/66.1 GB/12.5%/6.35 TB 8sr:0/503 MB/906 MB/201 MB/101 MB/1.71 GB/0.323%/164 GB',
]


def _read(rel):
    with open(os.path.join(ROOT, rel), encoding='utf-8') as f:
        return f.read()


def test_figure_settings_and_table_match_the_typescript():
    ts = _read('src/lib/act-memory.ts')
    nums = lambda name: tuple(int(x) for x in re.search(rf'export const {name}: readonly number\[\] = \[([^\]]*)\]', ts).group(1).split(','))
    assert nums('AM_SEQS') == FIG_SEQS and nums('AM_TPS') == FIG_TPS
    m = re.search(r'export const AM_SHAPE = \{ h: (\d+), a: (\d+), L: (\d+), b: (\d+) \} as const;', ts)
    assert dict(zip('haLb', map(int, m.groups()))) == FIG_SHAPE
    assert re.search(r"export const AM_TERMS: readonly AmTerm\[\] = \[([^\]]*)\];", ts).group(1) == ', '.join(f"'{k}'" for k in FIG_TERMS)
    unit = _read('tests/unit/act-memory.test.tsx')
    block = re.search(r'const TABLE = \[\n(.*?)\n\];', unit, re.S).group(1)
    assert re.findall(r"'([^']*)'", block) == TABLE
    # 守卫的错误信息：Python 的每一条都原样出现在 TypeScript 里
    for msg in (
        'the sequence length must be a positive integer, got ',
        'the tensor-parallel degree must be a positive integer, got ',
        'the switches sp, sel, fa must be true or false, got ',
        'bytes are 0 or in [1e6, 999.5e12), got ',
        'a ratio in (0, 1], got ',
        'the sequence switch is an integer in [0, 5], got ',
        'the TP switch is an integer in [0, 3], got ',
        'the switches are 0 or 1, got ',
    ):
        assert msg in ts


def test_figure_twins_match_the_typescript_readouts_with_the_same_guards():
    for si, row in enumerate(TABLE):
        items = []
        for ti, t in enumerate(FIG_TPS):
            for sp in (0, 1):
                for rm in (0, 1):
                    r = figure_readouts(si, ti, sp, rm, 0)
                    items.append(f"{t}{'s' if sp else ''}{'r' if rm else ''}:" + '/'.join(r[k] for k in ('score', 'attn', 'mlp', 'ln', 'mask', 'layer', 'ratio', 'model')).replace('\u00a0', ' '))
        assert ' '.join(items) == row
    assert figure_readouts(1, 3, 0, 0, 0) == {
        's': '2048', 't': '8', 'score': '252\u00a0MB', 'attn': '75.5\u00a0MB', 'mlp': '101\u00a0MB', 'ln': '101\u00a0MB', 'mask': '50.3\u00a0MB',
        'score0': '2.01\u00a0GB', 'attn0': '252\u00a0MB', 'mlp0': '453\u00a0MB', 'ln0': '101\u00a0MB', 'mask0': '50.3\u00a0MB',
        'layer': '579\u00a0MB', 'layer0': '2.87\u00a0GB', 'ratio': '20.2%', 'model': '55.6\u00a0GB', 'model0': '275\u00a0GB',
    }
    assert [figure_readouts(1, 3, 1, 1, 0)[k] for k in ('layer', 'ratio', 'model')] == ['107\u00a0MB', '3.73%', '10.3\u00a0GB']
    assert [figure_readouts(5, 0, 0, 0, 1)[k] for k in ('score0', 'layer', 'layer0', 'ratio', 'model', 'model0')] == ['515\u00a0GB', '13.7\u00a0GB', '529\u00a0GB', '2.59%', '1.31\u00a0TB', '50.8\u00a0TB']
    # 孪生和解法一致；选择性重算、FlashAttention、两个都开时读数一样
    for s in FIG_SEQS:
        for t in FIG_TPS:
            for sp in (False, True):
                for sel in (False, True):
                    assert figure_terms(s, t, sp, sel, False) == activation_bytes(s, 1, 12288, 96, t, sp, sel)
                    assert figure_layer(s, t, sp, sel, False) == sum(activation_bytes(s, 1, 12288, 96, t, sp, sel).values())
    for si in range(6):
        for ti in range(4):
            for sp in (0, 1):
                assert figure_readouts(si, ti, sp, 0, 1) == figure_readouts(si, ti, sp, 1, 1) == figure_readouts(si, ti, sp, 1, 0)
    # 三位有效数字和 toPrecision(3) 一样：末尾的 0 留着，进位到 1000 时换下一个单位，TB 到 999.5 为止
    assert [figure_fmt(x) for x in (0, 1e6, 999.4e6, 999.6e6, 1e9, 2.868903936e9, 999.6e9, 50792283242496, 999.4e12)] == ['0', '1.00\u00a0MB', '999\u00a0MB', '1.00\u00a0GB', '1.00\u00a0GB', '2.87\u00a0GB', '1.00\u00a0TB', '50.8\u00a0TB', '999\u00a0TB']
    assert [figure_pct(x) for x in (1, 0.5, 0.2016, 0.00323, 0.0574)] == ['100%', '50.0%', '20.2%', '0.323%', '5.74%']
    # 正好在中点时取大的（ECMAScript 的 toPrecision；1.125 是精确的二进制小数），不是取偶数
    assert figure_fmt(1.125e6) == '1.13\u00a0MB'
    for bad in (0, -1, 1.5, float('nan'), float('inf'), True, np.True_):
        with pytest.raises(ValueError, match=rf'^the sequence length must be a positive integer, got {re.escape(_js(bad))}$'):
            figure_terms(bad, 1, False, False, False)
        with pytest.raises(ValueError, match=rf'^the tensor-parallel degree must be a positive integer, got {re.escape(_js(bad))}$'):
            figure_terms(2048, bad, False, False, False)
        with pytest.raises(ValueError, match=rf'^the sequence length must be a positive integer, got {re.escape(_js(bad))}$'):
            figure_layer(bad, 1, False, False, False)
    assert _js(True) == 'true' and _js('yes') == 'yes' and _js(1.0) == '1' and _js(float('nan')) == 'NaN' and _js(None) == 'None'
    for sw, msg in (((1, False, False), '1, false, false'), ((False, 0, False), 'false, 0, false'), ((False, False, 'yes'), 'false, false, yes')):
        with pytest.raises(ValueError, match=rf'^the switches sp, sel, fa must be true or false, got {re.escape(msg)}$'):
            figure_terms(2048, 8, *sw)
    for bad in (999999, 999.5e12, 1e15, -1, float('nan'), float('inf'), True, np.True_):
        with pytest.raises(ValueError, match=rf'^bytes are 0 or in \[1e6, 999.5e12\), got {re.escape(_js(bad))}$'):
            figure_fmt(bad)
    for bad in (0, 1.0001, -0.5, float('nan'), True, np.True_):
        with pytest.raises(ValueError, match=rf'^a ratio in \(0, 1\], got {re.escape(_js(bad))}$'):
            figure_pct(bad)
    for bad in (-1, 6, 0.5, float('nan'), True, np.True_):
        with pytest.raises(ValueError, match=rf'^the sequence switch is an integer in \[0, 5\], got {re.escape(_js(bad))}$'):
            figure_readouts(bad, 3, 0, 0, 0)
    for bad in (-1, 4, 0.5, float('nan'), True, np.True_):
        with pytest.raises(ValueError, match=rf'^the TP switch is an integer in \[0, 3\], got {re.escape(_js(bad))}$'):
            figure_readouts(1, bad, 0, 0, 0)
    for bad in (2, -1, 0.5, float('nan'), True, np.True_):
        for i in range(3):
            sw = [0, 0, 0]
            sw[i] = bad
            with pytest.raises(ValueError, match=rf'^the switches are 0 or 1, got {re.escape(", ".join(_js(v) for v in sw))}$'):
                figure_readouts(1, 3, *sw)
    # 三位有效数字的读数离进位的中点在末位的 0.002 以外（最近的是 s = 2048、t = 2、只开选择性重算时 96 层的 53150220288 字节，差 0.0022）
    worst = (1, None)
    for s in FIG_SEQS:
        for t in FIG_TPS:
            for sp in (False, True):
                for sel in (False, True):
                    x = figure_terms(s, t, sp, sel, False)
                    layer = figure_layer(s, t, sp, sel, False)
                    vals = [x[k] for k in FIG_TERMS] + [layer, 96 * layer, Fraction(100) * Fraction(layer) / Fraction(figure_layer(s, 1, False, False, False))]
                    for v in vals:
                        if v == 0:
                            continue
                        f = Fraction(v)
                        e = math.floor(math.log10(f))
                        r = f / Fraction(10) ** (e - 2)
                        d = abs(r - math.floor(r) - Fraction(1, 2))
                        if d < worst[0]:
                            worst = (d, (s, t, sp, sel, v))
    assert worst[0] > Fraction(2, 1000) and round(float(worst[0]), 4) == 0.0022 and worst[1] == (2048, 2, False, True, 53150220288.0)
```

- [ ] **Step 2: 跑 pytest，确认失败**

Run: `npm run test:py -- solutions/distributed/test_activation_recompute.py`
Expected：收集时报 `ModuleNotFoundError: No module named 'activation_recompute'`（`1 error`）。

- [ ] **Step 3: 解法**

新建 `solutions/distributed/activation_recompute.py`：

```python
"""激活显存与重计算（activation-recompute 的解法）：2205.05198 v1 §4.1 的每层激活账（activation_bytes），
torch.utils.checkpoint 的分段重算（checkpointed，use_reentrant=False），和 1604.06174 v2 式 (1) 的 √n 分段（best_segments），CPU 上的 PyTorch。

activation_bytes 按 16 位的激活（每个元素 2 字节）和 1 字节的 dropout mask 记账，分成五项：score（分数和 softmax，5as²b）、
attn（attention 的线性部分，10sbh）、mlp（18sbh）、ln（两个 LayerNorm 的输入，4sbh）、mask（attention 和 MLP 后面两个 dropout 的 mask，2sbh）；
论文把两个 mask 分别算在 attention（11sbh）和 MLP（19sbh）里，合计一样是 34sbh + 5as²b。
checkpointed 把 n 个块分成 segments 段（segment_sizes），每段只存段的输入，反向时把这一段的前向重算一遍再反传；
best_segments 是让 n/k + k 最小的段数 k。figure_* 是图的孪生，和 src/lib/act-memory.ts 的读数逐个对上，守卫和错误信息一样。
"""
import decimal
import math
import numbers
from fractions import Fraction

from torch.utils.checkpoint import checkpoint


def _num(x):
    """和 TypeScript 的 number 对应：int、float 都算，bool 不算（NumPy 的 bool 也不是 numbers.Real）"""
    return isinstance(x, numbers.Real) and not isinstance(x, bool)


def _js(x):
    """按 TypeScript 的 String(x) 打印（NaN、Infinity、2 而不是 2.0、true、字符串原样），错误信息和 src/lib/act-memory.ts 的一样"""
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


def _check_shape(s, b, h, a, t):
    _check_pos_int('the sequence length', s)
    _check_pos_int('the micro-batch size', b)
    _check_pos_int('the hidden size', h)
    _check_pos_int('the number of heads', a)
    _check_pos_int('the tensor-parallel degree', t)


def _check_switches(sp, selective, flash):
    if not all(isinstance(x, bool) for x in (sp, selective, flash)):
        raise ValueError(f'the switches sp, selective, flash must be True or False, got {sp!r}, {selective!r}, {flash!r}')


def _check_segments(n, segments):
    _check_pos_int('the number of blocks', n)
    if not (_int(segments) and 1 <= segments <= n):
        raise ValueError(f'segments must be an integer in [1, {n}], got {_js(segments)}')


def _run(blocks, x):
    for block in blocks:
        x = block(x)
    return x


# @region:main
def activation_bytes(s, b, h, a, t=1, sp=False, selective=False, flash=False):
    # @step:1 一层存下的激活按 2205.05198 v1 §4.1 逐项记账，16 位的激活每个元素 2 字节，dropout 的 mask 每个元素 1 字节
    _check_shape(s, b, h, a, t)
    _check_switches(sp, selective, flash)
    sbh = s * b * h
    # @step:2 张量并行时块里的激活除以 t；块的输入、LayerNorm 的输入和两个 dropout 的 mask（共 10sbh）每张卡存一份完整的，序列并行把它们也切成 1/t
    d = t if sp else 1
    return {
        # ⚠️ 5as²b 和 s² 成正比，序列长时是最大的一项；选择性重算和 FlashAttention 都不存它，两个都开也只去掉一次
        'score': 0 if selective or flash else 5 * a * s * s * b / t,  # @hl:score
        'attn': 2 * sbh / d + 8 * sbh / t,  # @hl:attn
        'mlp': 2 * sbh / d + 16 * sbh / t,  # @hl:mlp
        'ln': 4 * sbh / d,  # @hl:ln
        'mask': 2 * sbh / d,  # @hl:mask
    }


def segment_sizes(n, segments):
    # @step:3 n 个块分成 segments 段，段的大小最多差 1，大的在前
    _check_segments(n, segments)
    q, r = divmod(n, segments)
    return [q + 1] * r + [q] * (segments - r)


def checkpointed(blocks, x, segments):
    # @step:4 每段只存它的输入；反向传到这一段时 checkpoint 先把它的前向重算一遍，再反传
    sizes = segment_sizes(len(blocks), segments)
    lo = 0
    for k in sizes:
        # ⚠️ 写明 use_reentrant=False：不写时 torch 2.12.0 和 2.15.0 都警告，并按 True 跑；True 时输入不要梯度的话，段里参数的梯度传不回来
        # 💡 默认 preserve_rng_state=True，重算时恢复进入这一段时的随机数状态，dropout 的 mask 和第一次一样
        x = checkpoint(_run, list(blocks[lo:lo + k]), x, use_reentrant=False)
        lo += k
    return x


def best_segments(n):
    # @step:5 按 1604.06174 式 (1)，存 k 个段的输入，反向时一次只重算一段的 n/k 个块，共 n/k + k，k = √n 时最小，是 2√n
    _check_pos_int('the number of blocks', n)
    k = math.isqrt(n)
    # 💡 k 换成 k + 1 时 n/k + k 少了 n/(k(k + 1)) − 1：最好的整数 k 是满足 k(k + 1) ≥ n 的最小的，就是 √n 四舍五入，不是往下取整
    if k * (k + 1) < n:
        k += 1
    return k
# @endregion


def chen_cost(n, k):
    """1604.06174 式 (1) 的记账：k 个段的输入加上一段的 n/k 个块，按「一个块存下的激活」为单位，精确的分数"""
    _check_segments(n, k)
    return Fraction(n, k) + k


def full_recompute_bytes(s, b, h):
    """2205.05198 v1 表 2 的最后一行：每层只存输入，2sbh 字节，不除以 t（论文说每张卡只存 1/t 时是 2sbh/t，但每层要多一次 all-gather，它没有这样做）；不含反向时正在重算的那一层的整套激活"""
    _check_pos_int('the sequence length', s)
    _check_pos_int('the micro-batch size', b)
    _check_pos_int('the hidden size', h)
    return 2 * s * b * h


# 图的设定：和 src/lib/act-memory.ts 一样
FIG_SEQS = (1024, 2048, 4096, 8192, 16384, 32768)
FIG_TPS = (1, 2, 4, 8)
FIG_SHAPE = {'h': 12288, 'a': 96, 'L': 96, 'b': 1}
FIG_TERMS = ('score', 'attn', 'mlp', 'ln', 'mask')


def figure_terms(s, t, sp, sel, fa):
    """amTerms 的孪生：GPT-3 175B 的形状、micro-batch 为 1"""
    if not (_int(s) and s > 0):
        raise ValueError(f'the sequence length must be a positive integer, got {_js(s)}')
    if not (_int(t) and t > 0):
        raise ValueError(f'the tensor-parallel degree must be a positive integer, got {_js(t)}')
    if not all(isinstance(x, bool) for x in (sp, sel, fa)):
        raise ValueError(f'the switches sp, sel, fa must be true or false, got {_js(sp)}, {_js(sel)}, {_js(fa)}')
    return activation_bytes(s, FIG_SHAPE['b'], FIG_SHAPE['h'], FIG_SHAPE['a'], t, sp, sel, fa)


def figure_layer(s, t, sp, sel, fa):
    """amLayer 的孪生：按 score、attn、mlp、ln、mask 的顺序加"""
    x = figure_terms(s, t, sp, sel, fa)
    total = 0
    for k in FIG_TERMS:
        total += x[k]
    return total


def _to_precision3(x):
    """ECMAScript 的 toPrecision(3)：按 x 的精确值取三位有效数字，正好在中点时取大的；进位到 10 的下一个幂时少留一位小数（只用在 [0.1, 1000) 里）"""
    d = decimal.Decimal(float(x))
    e = d.adjusted()
    q = d.quantize(decimal.Decimal(1).scaleb(e - 2), rounding=decimal.ROUND_HALF_UP)
    if q.adjusted() > e:
        q = d.quantize(decimal.Decimal(1).scaleb(e - 1), rounding=decimal.ROUND_HALF_UP)
    return f'{q:f}'


def figure_fmt(x):
    """amFmt 的孪生：0 写成「0」，别的按 10 进制的 MB、GB、TB 取三位有效数字，数和单位之间是不断行的空格"""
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
    """amPct 的孪生：三位有效数字的百分数"""
    if not (_num(r) and 0 < r <= 1):
        raise ValueError(f'a ratio in (0, 1], got {_js(r)}')
    return f'{_to_precision3(100 * r)}%'


def figure_readouts(si, ti, sp, sel, fa):
    """amReadouts 的孪生：当前设置和「什么都不开」（t = 1、三个开关都关）的每一项、每层、L 层，和当前是什么都不开的几成"""
    if not (_int(si) and 0 <= si <= 5):
        raise ValueError(f'the sequence switch is an integer in [0, 5], got {_js(si)}')
    if not (_int(ti) and 0 <= ti <= 3):
        raise ValueError(f'the TP switch is an integer in [0, 3], got {_js(ti)}')
    if not all(_num(x) and x in (0, 1) for x in (sp, sel, fa)):
        raise ValueError(f'the switches are 0 or 1, got {_js(sp)}, {_js(sel)}, {_js(fa)}')
    s, t = FIG_SEQS[int(si)], FIG_TPS[int(ti)]
    o = (sp == 1, sel == 1, fa == 1)
    now = figure_terms(s, t, *o)
    base = figure_terms(s, 1, False, False, False)
    layer = figure_layer(s, t, *o)
    layer0 = figure_layer(s, 1, False, False, False)
    out = {'s': _js(s), 't': _js(t)}
    out.update({k: figure_fmt(now[k]) for k in FIG_TERMS})
    out.update({f'{k}0': figure_fmt(base[k]) for k in FIG_TERMS})
    out.update({
        'layer': figure_fmt(layer),
        'layer0': figure_fmt(layer0),
        'ratio': figure_pct(layer / layer0),
        'model': figure_fmt(FIG_SHAPE['L'] * layer),
        'model0': figure_fmt(FIG_SHAPE['L'] * layer0),
    })
    return out
```

`torch` 2.12.0 和 2.15.0 上 `use_reentrant` 的默认是 `None`：不写时警告，并按 `True`（旧的 reentrant 实现）跑，输入不要梯度时输出也不要梯度、段里参数的梯度传不回来，所以解法写明 `use_reentrant=False`。`preserve_rng_state` 默认 `True`，重算时恢复进入这一段时的随机数状态，块里有 dropout 时梯度也和不重算时一样；`early_stop` 默认 `True`，所以段里最后一块的 forward post-hook 在重算时不触发，pre-hook 触发两次。测试只用 `inspect` 读这些默认值（`use_reentrant`、`early_stop`、`determinism_check`、`save_on_cpu` 的 `pin_memory` 读签名；`preserve_rng_state` 在 2.15.0 的签名里，在 2.12.0 里是 `kwargs.pop("preserve_rng_state", True)`，读 `inspect.getsource` 的那一行）。不起进程组，不开 socket。

- [ ] **Step 4: 跑 pytest，确认通过**

Run: `npm run test:py -- solutions/distributed/test_activation_recompute.py`，再用 `/private/tmp/p8d-t215/bin/python -m pytest solutions/distributed/test_activation_recompute.py` 跑一次（没有这个 venv 就跳过）
Expected：两次都是 `20 passed`（`torch` 2.12.0、numpy 2.4.6 和 `torch` 2.15.0、numpy 2.5.5）。跑完 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/distributed/test_activation_recompute.py -o addopts= -q`，再用 `/private/tmp/p8d-t215/bin/python -m pytest solutions/distributed/test_activation_recompute.py -o addopts= -q` 跑一次，看到失败后恢复（先 `cp solutions/distributed/activation_recompute.py .superpowers/sdd/15a-logs/bak/activation_recompute.py.bak`，看完 `cp` 回来，再 `cmp`；每次跑之前清掉 `__pycache__`）。都改 `solutions/distributed/activation_recompute.py`，两个 Python 上失败的个数一样：

`solutions/distributed/activation_recompute.py`：

1. `    d = t if sp else 1\n` 改成 `    d = t\n`（不开序列并行，10sbh 也除以 t）：`3 failed`
2. `    d = t if sp else 1\n` 改成 `    d = 1\n`（序列并行不起作用）：`3 failed`
3. `5 * a * s * s * b / t,  # @hl:score` 改成 `5 * a * s * s * b,  # @hl:score`（5as²b 不除以 t）：`3 failed`
4. `'score': 0 if selective or flash else` 改成 `'score': 0 if True else`（丢掉 5as/h 那一项）：`4 failed`
5. `'score': 0 if selective or flash else` 改成 `'score': 0 if flash else`（选择性重算不起作用）：`3 failed`
6. `'score': 0 if selective or flash else` 改成 `'score': 0 if selective else`（FlashAttention 不起作用）：`2 failed`
7. `'attn': 2 * sbh / d + 8 * sbh / t,` 改成 `'attn': 2 * sbh / d + (0 if flash else 8 * sbh / t),`（FlashAttention 连 Q、K、V 也去掉）：`2 failed`
8. `'ln': 4 * sbh / d,` 改成 `'ln': 2 * sbh / d,`（LayerNorm 的输入按元素数算）：`3 failed`
9. `'mask': 2 * sbh / d,` 改成 `'mask': 4 * sbh / d,`（dropout 的 mask 按 2 字节算）：`3 failed`
10. `'mlp': 2 * sbh / d + 16 * sbh / t,` 改成 `'mlp': 2 * sbh / d + 12 * sbh / t,`（GeLU 的输入按 h 算）：`3 failed`
11. `5 * a * s * s * b / t,  # @hl:score` 改成 `4 * a * s * s * b / t,  # @hl:score`（漏了 softmax 的 dropout mask）：`4 failed`
12. `return [q + 1] * r + [q] * (segments - r)` 改成 `return [q] * (segments - r) + [q + 1] * r`（大的段放在后面）：`1 failed`
13. `return [q + 1] * r + [q] * (segments - r)` 改成 `return [q] * segments`（丢掉余下的块）：`3 failed`
14. `x = checkpoint(_run, list(blocks[lo:lo + k]), x, use_reentrant=False)` 改成 `x = checkpoint(_run, list(blocks[lo:lo + k]), x, use_reentrant=True)`（旧的 reentrant 实现）：`12 failed`
15. `x = checkpoint(_run, list(blocks[lo:lo + k]), x, use_reentrant=False)` 改成 `x = _run(list(blocks[lo:lo + k]), x)`（不重算）：`2 failed`
16. `x = checkpoint(_run, list(blocks[lo:lo + k]), x, use_reentrant=False)` 改成 `x = checkpoint(_run, list(blocks[lo:lo + k]), x, use_reentrant=False, preserve_rng_state=False)`（不恢复随机数状态）：`5 failed`
17. `        lo += k\n` 改成 ``（每段都从第一个块起）：`10 failed`
18. `    if k * (k + 1) < n:\n        k += 1` 改成 `    if k * (k + 1) <= n:\n        k += 1`（一样好时取多的那个）：`1 failed`
19. `    if k * (k + 1) < n:\n        k += 1` 改成 `    if False:\n        k += 1`（√n 往下取整）：`2 failed`
20. `    k = math.isqrt(n)\n` 改成 `    k = math.isqrt(n - 1) + 1\n`（√n 往上取整）：`1 failed`
21. `return Fraction(n, k) + k` 改成 `return n / k + k`（按浮点数算）：`2 failed`
22. `return 2 * s * b * h` 改成 `return 4 * s * b * h`（整层重算存的字节数）：`3 failed`
23. `if not (_int(x) and x > 0):` 改成 `if not (_int(x) and x >= 0):`（正整数的守卫收 0）：`1 failed`
24. `return _num(x) and math.isfinite(x) and x == int(x)` 改成 `return _num(x) and x == int(x)`（整数的守卫不查有限）：`2 failed`
25. `return isinstance(x, numbers.Real) and not isinstance(x, bool)` 改成 `return isinstance(x, numbers.Real)`（数的守卫收 bool）：`2 failed`
26. `    if not all(isinstance(x, bool) for x in (sp, selective, flash)):` 改成 `    if not all(x in (True, False) for x in (sp, selective, flash)):`（开关的守卫收 0、1）：`1 failed`
27. `if not (_int(segments) and 1 <= segments <= n):` 改成 `if not (_int(segments) and 1 <= segments < n):`（段数不收 n）：`5 failed`
28. `segments must be an integer in [1, {n}], got` 改成 `segments must be an integer in [0, {n}], got`（守卫的错误信息）：`1 failed`
29. `if not (_num(x) and 1e6 <= x < 999.5e12):` 改成 `if not (_num(x) and 1e6 <= x < 1e15):`（格式的上界）：`1 failed`
30. `if i < 2 and float(_to_precision3(x / units[i][0])) >= 1000:` 改成 `if i < 2 and float(_to_precision3(x / units[i][0])) > 1000:`（进位到 1000 时不换单位）：`1 failed`
31. `rounding=decimal.ROUND_HALF_UP)\n    if q.adjusted() > e:` 改成 `rounding=decimal.ROUND_HALF_EVEN)\n    if q.adjusted() > e:`（中点取偶数）：`1 failed`
32. `    if q.adjusted() > e:\n        q = d.quantize(decimal.Decimal(1).scaleb(e - 1), rounding=decimal.ROUND_HALF_UP)\n    return f'{q:f}'` 改成 `    return f'{q:f}'`（进位到 10 的幂时多留一位）：`1 failed`
33. `'ratio': figure_pct(layer / layer0),` 改成 `'ratio': figure_pct(layer / figure_layer(s, t, False, False, False)),`（比例按只开张量并行算）：`1 failed`
34. `    base = figure_terms(s, 1, False, False, False)\n` 改成 `    base = figure_terms(s, t, False, False, False)\n`（「什么都不开」用了当前的 t）：`1 failed`
35. `if not (_int(si) and 0 <= si <= 5):` 改成 `if not (_int(si) and 0 <= si <= 6):`（序列档的守卫）：`1 failed`
36. `FIG_SEQS = (1024, 2048, 4096, 8192, 16384, 32768)` 改成 `FIG_SEQS = (1024, 2048, 4096, 8192, 16384, 32000)`（图的序列长度）：`2 failed`
37. `FIG_SHAPE = {'h': 12288, 'a': 96, 'L': 96, 'b': 1}` 改成 `FIG_SHAPE = {'h': 12288, 'a': 128, 'L': 96, 'b': 1}`（图的头数）：`2 failed`
38. `    if not all(isinstance(x, bool) for x in (sp, sel, fa)):` 改成 `    if not all(x in (0, 1) for x in (sp, sel, fa)):`（图的开关守卫收 0、1）：`1 failed`
39. `the switches sp, sel, fa must be true or false, got` 改成 `the switches sp, sel, fa must be True or False, got`（图的守卫信息）：`1 failed`
40. `if not (_num(r) and 0 < r <= 1):` 改成 `if not (_num(r) and 0 < r < 1):`（比例的守卫不收 1）：`1 failed`
41. `'model': figure_fmt(FIG_SHAPE['L'] * layer),` 改成 `'model': figure_fmt((FIG_SHAPE['L'] - 1) * layer),`（层数少一）：`1 failed`
42. `return 'true' if x else 'false'` 改成 `return 'True' if x else 'False'`（按 Python 写 bool）：`1 failed`
43. `    if isinstance(x, str):\n        return x\n` 改成 ``（字符串按 repr 打印）：`1 failed`
44. `_check_pos_int('the hidden size', h)\n    _check_pos_int('the number of heads', a)` 改成 `_check_pos_int('the hidden dim', h)\n    _check_pos_int('the number of heads', a)`（隐藏维度的守卫信息）：`1 failed`
45. `    _check_pos_int('the micro-batch size', b)\n    _check_pos_int('the hidden size', h)\n    return 2 * s * b * h` 改成 `    _check_pos_int('the hidden size', h)\n    return 2 * s * b * h`（整层重算不查 micro-batch）：`1 failed`

前几条是 brief 点名的几种错：序列并行切错了（不开也切、开了不切），$5as^2b$ 不除以 $t$ 或丢掉，选择性重算、FlashAttention 不起作用或多去掉了 $Q$、$K$、$V$，字节数按元素数算、mask 按 2 字节算、GeLU 的输入按 $h$ 算、漏了 softmax 的 dropout mask；分段重算的几条是段的大小和次序、丢掉余下的块、`use_reentrant=True`、不重算、`preserve_rng_state=False`、每段都从第一个块起；$\sqrt n$ 分段的几条是取整的方向（往下、往上、一样好时取多的）和按浮点数算；后面是守卫的两侧和错误信息、图的孪生的格式（上界、进位换单位、中点、进位到 10 的幂）、读数、序列档、形状和开关，`_js` 的写法。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/activation-recompute.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'distributed/activation-recompute/';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const TITLE = '「激活显存与重计算：每层激活的账、选择性重算与 offload」那一页';
const SLIDERS = ['序列长度 s', '张量并行 t', '序列并行', '选择性重算', 'FlashAttention'] as const;
const WINDOW = ['2609.14306', '2610.13003', '2611.09614'] as const;
const KEYS = ['score', 'attn', 'mlp', 'ln', 'mask'] as const;
const LINES = {
  score: "'score': 0 if selective or flash else 5 * a * s * s * b / t,",
  attn: "'attn': 2 * sbh / d + 8 * sbh / t,",
  mlp: "'mlp': 2 * sbh / d + 16 * sbh / t,",
  ln: "'ln': 4 * sbh / d,",
  mask: "'mask': 2 * sbh / d,",
} as const;

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, name: string) => fig.getByRole('slider', { name, exact: true });
const READS = ['score', 'attn', 'mlp', 'ln', 'mask', 'score0', 'attn0', 'mlp0', 'ln0', 'mask0', 'layer', 'ratio', 'model', 'model0'] as const;
/** 读数里数和单位之间是不断行的空格，换成普通空格再比 */
const reads = (fig: Locator) => Promise.all(READS.map(async (k) => (await fig.locator(`[data-v="${k}"]`).textContent())?.replaceAll('\u00a0', ' ')));
/** KaTeX 的公式：按源码找 */
const tex = (loc: Locator, s: string) => expect(loc.locator('annotation[encoding="application/x-tex"]', { hasText: s }), s).not.toHaveCount(0);

/** 滑块先到最左边，再往右走 n 档 */
async function to(fig: Locator, name: string, n: number) {
  await slider(fig, name).press('Home');
  for (let i = 0; i < n; i++) await slider(fig, name).press('ArrowRight');
}

/** 五个取值都在自己的格子里、只占一行（「32768」最宽） */
async function inside(fig: Locator, at: string) {
  const vals = fig.locator('.viz-slider__value');
  const over = await vals.evaluateAll((els) => els.map((el) => el.scrollWidth - el.clientWidth));
  expect(over, at).toHaveLength(5);
  for (const o of over) expect(o, `${at}: value inside its column`).toBeLessThanOrEqual(0);
  const lines = await vals.evaluateAll((els) => els.map((el) => el.getBoundingClientRect().height / parseFloat(getComputedStyle(el).fontSize)));
  for (const h of lines) expect(h, `${at}: one line`).toBeLessThan(2);
}

/** 一种设定：五个滑块的序号和开关 */
async function set(fig: Locator, si: number, ti: number, sp: number, sel: number, fa: number) {
  await to(fig, '序列长度 s', si);
  await to(fig, '张量并行 t', ti);
  await to(fig, '序列并行', sp);
  await to(fig, '选择性重算', sel);
  await to(fig, 'FlashAttention', fa);
}

test('every slider track is wider than 100px, every name and value fits, and the ends and the settings the page cites give the readouts', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.amx');
  for (const name of SLIDERS) {
    expect((await slider(fig, name).boundingBox())!.width, name).toBeGreaterThan(100);
    expect((await fig.locator('.viz-slider__label span', { hasText: new RegExp(`^${name}$`) }).boundingBox())!.height, name).toBeLessThan(30);
  }
  const at = async (s: string, t: string, sw: readonly [string, string, string], want: string[]) => {
    const tag = `${s} ${t} ${sw.join('')}`;
    await expect(slider(fig, '序列长度 s'), tag).toHaveAttribute('aria-valuetext', s);
    await expect(slider(fig, '张量并行 t'), tag).toHaveAttribute('aria-valuetext', t);
    for (const [i, name] of (['序列并行', '选择性重算', 'FlashAttention'] as const).entries()) await expect(slider(fig, name), tag).toHaveAttribute('aria-valuetext', sw[i]);
    await expect(box, tag).toHaveAttribute('data-s', s);
    await expect(box, tag).toHaveAttribute('data-t', t);
    expect(await reads(fig), tag).toEqual(want);
    await inside(fig, tag);
  };
  const OFF = ['关', '关', '关'] as const;
  // 初值：s = 2048、t = 8，三个开关都关，是表 2 只开张量并行的那一行
  await at('2048', '8', OFF, ['252 MB', '75.5 MB', '101 MB', '101 MB', '50.3 MB', '2.01 GB', '252 MB', '453 MB', '101 MB', '50.3 MB', '579 MB', '20.2%', '55.6 GB', '275 GB']);
  // toHaveText 会把不断行的空格折成普通的空格，读数行用 textContent 逐字核对
  expect(await fig.locator('.amx__row-read').evaluateAll((els) => els.map((e) => e.textContent))).toEqual([
    '分数和 softmax（5as²b）：252\u00a0MB，什么都不开时 2.01\u00a0GB',
    'attention 的线性部分（10sbh）：75.5\u00a0MB，什么都不开时 252\u00a0MB',
    'MLP（18sbh）：101\u00a0MB，什么都不开时 453\u00a0MB',
    'LayerNorm 的输入（4sbh）：101\u00a0MB，什么都不开时 101\u00a0MB',
    '两个 dropout 的 mask（2sbh）：50.3\u00a0MB，什么都不开时 50.3\u00a0MB',
    '每层 579\u00a0MB，是什么都不开的 20.2%；96\u00a0层 55.6\u00a0GB，什么都不开时 275\u00a0GB',
  ]);
  // 两个滑块的两头
  await slider(fig, '序列长度 s').press('Home');
  await at('1024', '8', OFF, ['62.9 MB', '37.7 MB', '50.3 MB', '50.3 MB', '25.2 MB', '503 MB', '126 MB', '226 MB', '50.3 MB', '25.2 MB', '226 MB', '24.3%', '21.7 GB', '89.4 GB']);
  await slider(fig, '张量并行 t').press('Home');
  await at('1024', '1', OFF, ['503 MB', '126 MB', '226 MB', '50.3 MB', '25.2 MB', '503 MB', '126 MB', '226 MB', '50.3 MB', '25.2 MB', '931 MB', '100%', '89.4 GB', '89.4 GB']);
  await slider(fig, '序列长度 s').press('End');
  await at('32768', '1', OFF, ['515 GB', '4.03 GB', '7.25 GB', '1.61 GB', '805 MB', '515 GB', '4.03 GB', '7.25 GB', '1.61 GB', '805 MB', '529 GB', '100%', '50.8 TB', '50.8 TB']);
  await slider(fig, '张量并行 t').press('End');
  await at('32768', '8', OFF, ['64.4 GB', '1.21 GB', '1.61 GB', '1.61 GB', '805 MB', '515 GB', '4.03 GB', '7.25 GB', '1.61 GB', '805 MB', '69.7 GB', '13.2%', '6.69 TB', '50.8 TB']);
  // 三个开关：正文和对比题里说到的设定
  const D0 = ['2.01 GB', '252 MB', '453 MB', '101 MB', '50.3 MB'];
  await set(fig, 1, 3, 1, 0, 0);
  await at('2048', '8', ['开', '关', '关'], ['252 MB', '31.5 MB', '56.6 MB', '12.6 MB', '6.29 MB', ...D0, '359 MB', '12.5%', '34.4 GB', '275 GB']);
  await set(fig, 1, 3, 0, 1, 0);
  await at('2048', '8', ['关', '开', '关'], ['0', '75.5 MB', '101 MB', '101 MB', '50.3 MB', ...D0, '327 MB', '11.4%', '31.4 GB', '275 GB']);
  const BOTH = ['0', '31.5 MB', '56.6 MB', '12.6 MB', '6.29 MB', ...D0, '107 MB', '3.73%', '10.3 GB', '275 GB'];
  await set(fig, 1, 3, 1, 1, 0);
  await at('2048', '8', ['开', '开', '关'], BOTH);
  // FlashAttention 去掉的是同一段：单开、和选择性重算一起开，读数都一样
  await set(fig, 1, 3, 1, 0, 1);
  await at('2048', '8', ['开', '关', '开'], BOTH);
  await set(fig, 1, 3, 1, 1, 1);
  await at('2048', '8', ['开', '开', '开'], BOTH);
  // t = 1 时序列并行开不开一样
  await set(fig, 1, 0, 1, 0, 0);
  await at('2048', '1', ['开', '关', '关'], [...D0, ...D0, '2.87 GB', '100%', '275 GB', '275 GB']);
  const B5 = ['515 GB', '4.03 GB', '7.25 GB', '1.61 GB', '805 MB'];
  await set(fig, 5, 0, 0, 0, 1);
  await at('32768', '1', ['关', '关', '开'], ['0', '4.03 GB', '7.25 GB', '1.61 GB', '805 MB', ...B5, '13.7 GB', '2.59%', '1.31 TB', '50.8 TB']);
  await set(fig, 5, 3, 1, 1, 0);
  await at('32768', '8', ['开', '开', '关'], ['0', '503 MB', '906 MB', '201 MB', '101 MB', ...B5, '1.71 GB', '0.323%', '164 GB', '50.8 TB']);
  expect(errors).toEqual([]);
});

/** 指着一段的接指针的矩形：点在它的中心，那里最上面的就是它 */
async function pointAt(page: Page, hit: Locator, mobile: boolean) {
  await hit.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  const b = (await hit.boundingBox())!;
  const xy = { x: b.x + b.width / 2, y: b.y + b.height / 2 };
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy)).toBe('amx__hit');
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.closest('[data-hl]')?.getAttribute('data-hl'), xy)).toBe(await hit.evaluate((el) => el.closest('[data-hl]')!.getAttribute('data-hl')));
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}
/** 每一项的接指针的矩形：n = 0 是「什么都不开」那根条，1 是当前设置 */
const hitOf = (fig: Locator, key: string, n: number) => fig.locator(`.amx__set--${key} rect.amx__hit`).nth(n);

test('each readout row lights its group and its code line, and pointing at a segment of either bar lights the row', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  // 每个 key 在图里挂一组（两根条里的那一段和它接指针的矩形）、一行读数、解法里的一行；合计那一行没有 key。图例的五对没有 key：每一对讲它那一组，点亮别的组时变淡
  for (const key of KEYS) {
    const fig = await open(page);
    const row = fig.locator(`.amx__row-read[data-hl="${key}"]`);
    await row.scrollIntoViewIfNeeded();
    await point(row, mobile);
    await expect(fig.locator(`.amx__set--${key}`), key).toHaveAttribute('data-hl-on', '');
    await expect(fig.locator('[data-hl-on]'), key).toHaveCount(2);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(3);
    await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`), key).toContainText(LINES[key]);
    for (const p of KEYS) await expect(fig.locator(`.amx__pair--${p}`), `${key} ${p}`).toHaveCSS('opacity', p === key ? '1' : '0.25');
  }
  const fig = await open(page);
  const lit = fig.locator('.amx__row-read[data-hl-on]');
  // 默认设定下指着两根条上的每一段（窄的 attn、mlp、mask 在下面那根条上只有 6.84、9.12、4.57 宽，接指针的矩形不窄于 8）；触屏上再点一次同一个 key 会取消，所以相邻两次指的 key 都不一样
  for (const [key, n] of [['score', 0], ['attn', 1], ['mlp', 1], ['ln', 1], ['mask', 1], ['score', 1], ['mask', 0], ['ln', 0], ['mlp', 0], ['attn', 0]] as const) {
    await pointAt(page, hitOf(fig, key, n), mobile);
    await expect(lit, `${key} ${n}`).toHaveAttribute('data-hl', key);
    await expect(lit, `${key} ${n}`).toHaveCount(1);
  }
  // 代码的一行也点亮图里的那一组
  await point(page.locator(`${CODE} .ac__ln[data-hl="ln"] span`).first(), mobile);
  await expect(fig.locator('.amx__set--ln')).toHaveAttribute('data-hl-on', '');
  // 看得见的段、图例、轴和字都不接指针，接指针的矩形接
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  for (const sel of ['rect.amx__seg', 'rect.amx__swatch', 'line.amx__axis', 'text.amx__name', 'text.amx__title', 'text.amx__label', 'text.amx__total', 'text.amx__tick'])
    expect(await pe(fig.locator(sel).first()), sel).toBe('none');
  await expect(fig.locator('rect.amx__hit').first()).toHaveCSS('pointer-events', 'all');
  // 开了选择性重算，下面那根条没有分数那一段，也没有它接指针的矩形
  await set(fig, 1, 3, 0, 1, 0);
  await expect(fig.locator('.amx__set--score rect.amx__hit')).toHaveCount(1);
  await expect(fig.locator('.amx__set--score rect.amx__seg')).toHaveCount(1);
});

test('the code is the 手撕 of the page, the page has five questions, and every number in the answers, the prose and the callout is there', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/distributed/activation_recompute.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def activation_bytes(s, b, h, a, t=1, sp=False, selective=False, flash=False):');
  for (const t of ['d = t if sp else 1', 'def segment_sizes(n, segments):', 'return [q + 1] * r + [q] * (segments - r)', 'x = checkpoint(_run, list(blocks[lo:lo + k]), x, use_reentrant=False)', 'def best_segments(n):', 'if k * (k + 1) < n:'])
    await expect(code, t).toContainText(t);
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(2);
  expect(await code.locator('.ac__ln[data-hl]').evaluateAll((els) => els.map((el) => el.getAttribute('data-hl')))).toEqual(['score', 'attn', 'mlp', 'ln', 'mask']);
  for (const t of ['def figure_readouts', 'def _js', 'def _check_shape', 'def chen_cost', 'def full_recompute_bytes', 'def _run']) await expect(code, t).not.toContainText(t);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  for (const [type, n] of [['概念', 2], ['计算', 1], ['对比', 1], ['手撕', 1]] as const) await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  const q = (id: string) => page.locator(`#interview .qi[data-qid="actmem-${id}"]`);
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
      '分数和 softmax 那一段是 252 MB（什么都不开时 2.01 GB），每层 579 MB，是什么都不开的 20.2%，96 层 55.6 GB',
      'LayerNorm 的输入从 101 MB 降到 12.6 MB，两个 dropout 的 mask 从 50.3 MB 降到 6.29 MB，每层 359 MB',
      '只开选择性重算，分数那一段没了，每层 327 MB',
      '两个都开是 107 MB，是什么都不开的 3.73%，96 层 10.3 GB',
      '拖到 32768',
      '放回 1，分数那一段是 515 GB，占一层 529 GB 的大头',
      '开 FlashAttention 以后每层 13.7 GB，是 2.59%，96 层 1.31 TB',
      '每层还有 1.71 GB，96 层 164 GB',
      '一层里 97.4% 是这一段（本页算的，515 GB 比 529 GB）',
      '4 次 all-reduce 换成 4 次 all-gather 加 4 次 reduce-scatter',
      '（3 位作者，只看了摘要）',
      '涨了 141 倍，主机链路的带宽只涨了 3.9 倍',
      '11% 到 38%',
      '96% 到 100% 的吞吐，是最好的基线的 1.10 到 1.11 倍',
      '基于 trace 的模拟',
    ],
    ['s = 2048', 't = 8', 's = 32768', 't = 1', '10sbh', 's^2'],
  );
  await has(
    q('calc'),
    ['2.87 GB', '579 MB', '359 MB', '327 MB', '107 MB', '50.3 MB', '共 124 层', '71.8 GB、44.5 GB、40.6 GB、13.3 GB 和 6.24 GB', '每张卡 43.75 GB', '加起来约 57 GB', '是 1.332（本页推的', '预期多 33%', 'MFU 是 51.4%、HFU 是 52.8%', '（4 位作者，只看了摘要）', '120B 到 667B', '1M 的上下文长度', '8 到 32 倍', '10.4 倍'],
    ['sbh = 2048\\times12288 = 25165824', 'sbh(10 + 24/8 + 80/8) = 23sbh', 'sbh(34 + 80)/8 = 14.25sbh', 'sbh(10 + 24/8) = 13sbh', '34sbh/8 = 4.25sbh', '1 + (p - 1)/(pm) = 1 + 7/24', 't\\times p = 64', 'v = 51200', '1 + s/6h\\approx1.028'],
  );
  await has(
    q('checkpoint'),
    ['往下取整的 2 段是 5.5', '是 10 段，共 19.6 层的量', 'Griewank 和 Walther 的 Revolve', 'torch 2.12.0 和 2.15.0', 'use_reentrant=False', 'early_stop=True', 'n // segments', 'Gradients will be None', 'preserve_rng_state=True', 'determinism_check', '附录 B.4'],
    ['O(n/k) + O(k)', 'k = \\sqrt n', 'O(2\\sqrt n)', 'n/(k(k + 1)) - 1', 'k(k + 1)\\ge n', '16/3', 'n = 96', 'g(n) = k + g(n/(k + 1))', 'k\\log_{k+1}n', '\\log_2 n'],
  );
  await has(
    q('cost'),
    ['预期多 33%', '从 19.6 ms 变成 27.2 ms，多 39%', '530B 和 1T 上是 36%', '多约 30% 的运行时间', '省 70% 的激活', '只多 2.7% 的 FLOPs', '65% 和 1.6%', '多 7%（再加序列并行是 4%）', '2% 对 36%', '只有约 0.9%', '312 TFLOPs', '约是 4/3（本页推的）', '29.0%、31.8%、29.7%、32.1%', '2240 张卡', '从 37.83 秒变成 39.15 秒', '从 56.0% 降到 54.2%', '42.1% 快 29%', '（2 位作者，只看了摘要）', '三分之二', '1.7%、1.2% 和 2.5%'],
    ['2sbh', '5as^2b', 's = 2048', '4Bs^2h', '1 + s/6h'],
  );
  await has(q('handwrite'), ['use_reentrant=False', 'preserve_rng_state', 'torch.equal', '训练 5 步', 'torch 2.12.0 和 2.15.0'], ['10sbh', '34sbh', '5as^2b', 'n/k + k', '2sbh']);
  const article = page.locator('.prose');
  await has(
    article,
    [
      '见「ZeRO-1/2/3 与 FSDP」那一页。',
      '见「张量并行与序列并行：Megatron 的列切、行切与 SP」那一页。',
      '见「MLP 反向传播」那一页。',
      '见「FlashAttention 1/2/3：分块、online softmax 与 split-KV」那一页。',
      '见「参数量与 FLOPs（6ND）」那一页。',
      '分数和 softmax 只剩 252 MB',
      '每层 579 MB，是什么都不开的 20.2%',
      '开序列并行，每层 359 MB；再开选择性重算，每层 107 MB，96 层 10.3 GB',
      '上面那根条几乎全是分数和 softmax（515 GB），开 FlashAttention 以后每层只剩 13.7 GB',
      '图是示意：按 2205.05198 v1 §4.1 的账算',
      'FlashAttention 去掉分数和 softmax 那一段是本页推的',
      '（本页推的，GPT-3 是 1.332）',
      'torch 2.12.0 和 2.15.0',
    ],
    ['11sbh + 5as^2b', '2as^2b + 2sbh', '19sbh', '2\\times2sbh = 4sbh', '\\text{每层} = sbh\\Big(34 + \\frac{5as}{h}\\Big)', '\\text{再加序列并行} &= \\frac{34sbh}{t}', '&= O(2\\sqrt n)\\quad (k = \\sqrt n)', '1 - \\frac{n}{k(k + 1)}', 'g(n) = k + g\\Big(\\frac{n}{k + 1}\\Big) = k\\log_{k+1}n', 'L(1 + (p - 1)/(pm))', '80/114 = 70.2\\%'],
  );
  // 速览的三个数
  await expect(page.locator('#overview .stat__v')).toHaveText(['80', '70%', '2√n']);
  // 2026 年 6 月以后的论文只在答案里，速览、正文（含说明框）和图里都没有
  for (const id of WINDOW) {
    await expect(article, id).not.toContainText(id);
    await expect(page.locator('#overview'), id).not.toContainText(id);
    await expect(page.locator(FIG), id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
  // HFU 的详解就是本页
  await expect(page.locator('#gl-hfu')).toHaveCount(1);
  await expect(page.locator('#gl-hfu .gl-pop__link')).toHaveCount(0);
});

test('the segments take their colours, the hit rects stay clear, and pointing lights a segment in --link-hl in both themes', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'fillOpacity' | 'strokeWidth' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const CLEAR = 'rgba(0, 0, 0, 0)';
  for (const scheme of ['dark', 'light'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    const fig = await open(page);
    const tok = (t: string) => tokenColor(page, t);
    const [accent, latent, ok, muted, surface, hl] = await Promise.all(['--accent', '--viz-latent', '--ok', '--viz-muted', '--surface', '--link-hl'].map(tok));
    for (const c of [accent, latent, ok, muted]) expect(hl, scheme).not.toBe(c);
    const COLOR = { score: latent, attn: accent, mlp: ok, ln: muted, mask: muted } as const;
    const OPACITY = { score: '1', attn: '1', mlp: '1', ln: '1', mask: '0.45' } as const;
    const seg = (k: keyof typeof COLOR, n: number) => fig.locator(`.amx__set--${k} rect.amx__seg`).nth(n);
    for (const k of KEYS) {
      for (const n of [0, 1]) {
        expect(await style(seg(k, n), 'fill'), `${scheme} ${k} ${n}`).toBe(COLOR[k]);
        expect(await style(seg(k, n), 'fillOpacity'), `${scheme} ${k} ${n}`).toBe(OPACITY[k]);
        expect(await style(seg(k, n), 'stroke'), `${scheme} ${k} ${n}`).toBe(surface);
      }
      // 图例的色块和条里的一样
      const sw = fig.locator(`.amx__pair--${k} rect.amx__swatch`);
      expect([await style(sw, 'fill'), await style(sw, 'fillOpacity')], `${scheme} ${k}`).toEqual([COLOR[k], OPACITY[k]]);
    }
    await expect(fig.locator('.amx__key text')).toHaveText(['分数和 softmax', 'attention 的线性部分', 'MLP', 'LayerNorm', 'dropout 的 mask']);
    expect(await style(fig.locator('[data-v="layer"]'), 'color'), scheme).toBe(accent);
    const row = (key: string) => fig.locator(`.amx__row-read[data-hl="${key}"]`);
    for (const k of KEYS) await expect(row(k), scheme).toHaveCSS('background-color', CLEAR);
    const pairs = (on: string | null) => Promise.all(KEYS.map((p) => expect(fig.locator(`.amx__pair--${p}`), `${scheme} ${on} ${p}`).toHaveCSS('opacity', on === null || p === on ? '1' : '0.25')));
    await pairs(null);
    // 真的用指针指着下面那根条的 mask：两根条上的 mask 描 2px 的 --link-hl，填色不变；接指针的矩形点亮时也是透明、不描边；图例的色块不描边
    const hit = hitOf(fig, 'mask', 1);
    await pointAt(page, hit, mobile);
    for (const n of [0, 1]) {
      await expect(seg('mask', n), `${scheme} ${n}`).toHaveCSS('stroke', hl);
      await expect(seg('mask', n), `${scheme} ${n}`).toHaveCSS('stroke-width', '2px');
      expect(await style(seg('mask', n), 'fill'), scheme).toBe(muted);
    }
    for (const n of [0, 1]) {
      await expect(hitOf(fig, 'mask', n), `${scheme} ${n}`).toHaveCSS('stroke', 'none');
      await expect(hitOf(fig, 'mask', n), `${scheme} ${n}`).toHaveCSS('fill', CLEAR);
    }
    expect(await style(seg('ln', 1), 'stroke'), scheme).toBe(surface);
    expect(await style(fig.locator('.amx__pair--mask rect.amx__swatch'), 'stroke'), scheme).toBe(surface);
    await expect(row('mask'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(row('ln'), scheme).toHaveCSS('background-color', CLEAR);
    await pairs('mask');
    // 指着「什么都不开」那根条的分数那一段
    await pointAt(page, hitOf(fig, 'score', 0), mobile);
    await expect(seg('score', 0), scheme).toHaveCSS('stroke', hl);
    await expect(seg('score', 1), scheme).toHaveCSS('stroke', hl);
    expect(await style(seg('mask', 0), 'stroke'), scheme).toBe(surface);
    await expect(hitOf(fig, 'score', 0), scheme).toHaveCSS('stroke', 'none');
    await expect(row('score'), scheme).not.toHaveCSS('background-color', CLEAR);
    await pairs('score');
  }
});

/** 出了画板的字、压在一起的字 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.amx svg').evaluate((svg: SVGSVGElement) => {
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
    // 合计的字不压在接指针的矩形上
    for (const t of svg.querySelectorAll<SVGTextElement>('text.amx__total')) {
      const b = t.getBBox();
      for (const r of svg.querySelectorAll<SVGRectElement>('rect.amx__hit')) {
        const c = r.getBBox();
        if (b.x < c.x + c.width && c.x < b.x + b.width && b.y < c.y + c.height && c.y < b.y + b.height) out.push(`${t.textContent} 压住接指针的矩形`);
      }
    }
    return out;
  });
}

test('the figure fits, the bars and the axis carry their labels, and no label leaves the board or covers another', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  await expect(fig.locator('text.amx__title')).toHaveText('一层存下的激活（GPT-3 175B 的形状，micro-batch 为 1）');
  await expect(fig.locator('text.amx__label')).toHaveText(['什么都不开', '当前设置']);
  await expect(fig.locator('text.amx__tick')).toHaveText(['0', '25%', '50%', '75%', '100%', '占「什么都不开」那一层的比例']);
  await expect(fig.locator('text.amx__total')).toHaveText(['2.87 GB', '579 MB']);
  // 默认、两个滑块的四个角、开关全开，各查一次
  for (const [si, ti, sp, sel, fa] of [[1, 3, 0, 0, 0], [0, 0, 0, 0, 0], [5, 0, 0, 0, 0], [0, 3, 1, 1, 1], [5, 3, 0, 0, 0], [5, 3, 1, 1, 1], [5, 0, 0, 0, 1]] as const) {
    await set(fig, si, ti, sp, sel, fa);
    expect(await stray(fig), `${si}${ti}${sp}${sel}${fa}`).toEqual([]);
  }
  await expectFiguresFit(page);
});

test('zero-fsdp, tensor-parallel, mlp-backprop and flash-attention list it as related both ways, three of them point here, and it is the fourth page of the module', async ({ page }) => {
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['zero-fsdp', 'tensor-parallel', 'mlp-backprop', 'flash-attention']);
  const CASES = [
    ['coding/mlp-backprop/', '#interview', `一层 Transformer 存多少激活、选择性重算和整层重算各省多少，见${TITLE}。`],
    ['distributed/zero-fsdp/', '#interview', `每层的激活怎样记账、这几种办法各省多少，见${TITLE}。`],
    ['distributed/tensor-parallel/', '.prose', `张量并行以外怎样再省激活（选择性重算、整层重算和 offload），见${TITLE}。`],
    ['inference/flash-attention/', null, ''],
  ] as const;
  for (const [p, where, text] of CASES) {
    await page.goto(p);
    await expect(page.locator('#related a[href$="distributed/activation-recompute/"]'), p).toHaveCount(1);
    if (where) await expect(page.locator(where).filter({ hasText: text }), p).toHaveCount(1);
  }
  await page.goto('distributed/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 4)).toEqual(['collectives-ddp', 'zero-fsdp', 'tensor-parallel', 'activation-recompute']);
  await expect(page.locator('article[data-topic="activation-recompute"]')).toContainText('5 道面试题 · 含手撕');
  // 首页的「分布式训练 / Infra」卡片：4 个知识点、6 + 6 + 6 + 5 = 23 道题
  await page.goto('');
  await expect(page.locator('a[data-module="distributed"]')).toContainText('4 个知识点 · 23 题');
});
```

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/activation-recompute.spec.ts`
Expected：`139 page(s) built`；`12 failed`（页面还不存在；用到图的测试要等到 `test.slow()` 的超时）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/distributed/activation-recompute.mdx`（`updated` 换成实施当天）：

````markdown
---
title: 激活显存与重计算：每层激活的账、选择性重算与 offload
module: distributed
order: 4
summary: 训练时前向的中间结果要存到反向用完，这就是激活显存。2205.05198 按 16 位的激活逐项记账，一层 Transformer 存 sbh(34 + 5as/h) 字节；GPT-3 175B 在序列长度 2048、micro-batch 为 1 时 5as/h = 80，attention 里和序列长度的平方成正比的那一段比其余各项加起来还大。张量并行把块里的激活切成 1/t，序列并行再切 LayerNorm 和 dropout 那一部分；选择性重算只在反向时重算那一段，在 GPT-3 175B、序列长度 2048 时省下一层约 70% 的激活，论文说只多约 2.7% 的 FLOPs。整层重算每层只存输入，反向时多做一遍前向，按 FLOPs 约多三分之一；Chen 等把 n 层分成约 √n 段，显存降到 O(√n)。不想重算时可以把激活 offload 到 CPU 内存，代价是主机链路的带宽。
keyPoints:
  - '每层激活的账（2205.05198 v1 §4.1，式 1）：激活按 16 位存、每个元素 2 字节，dropout 的 mask 每个元素 1 字节，一层是 $sbh(34 + 5as/h)$ 字节。GPT-3 175B（$h = 12288$、$a = 96$）在 $s = 2048$、$b = 1$ 时 $34sbh$ 是 0.856 GB，$5as^2b$ 是 2.013 GB，一层 2.869 GB，96 层 275 GB（按 $10^9$ 字节算）。'
  - '张量并行和序列并行（式 2、式 4）：只开张量并行时是 $sbh(10 + 24/t + 5as/(ht))$，不除以 $t$ 的 $10sbh$ 是 LayerNorm 的输入 4、两个 dropout 的 mask 2、$Q$、$K$、$V$ 共用的输入 2 和 MLP 第一个线性层的输入 2；序列并行把这一部分也按序列切开，一层是 $sbh(34 + 5as/h)/t$，论文说通信量和只开张量并行时一样。'
  - '选择性重算（§5）：不存 $5as^2b$ 那一段（$QK^\top$、softmax、softmax 的 dropout、乘 $V$），反向时重算。GPT-3 175B 在 $s = 2048$ 时 $5as/h = 80$，省下一层 70% 的激活，论文说只多 2.7% 的 FLOPs（`MT-NLG` 是 65% 和 1.6%）；和序列并行一起是 $34sbh/t$，$t = 8$ 时每层 107 MB，是只开张量并行的 1/5.41。FlashAttention 本来就不存这一段（本页推的）。'
  - '整层重算和 $\sqrt n$ 分段（1604.06174 v2）：每段只存输入，反向时把这一段的前向重算一遍；$n$ 层等分成 $k$ 段时显存是 $O(n/k) + O(k)$，$k = \sqrt n$ 时是 $O(2\sqrt n)$，代价是多做一遍前向，`ImageNet` 上 1000 层的 `ResNet` 从 48G 降到 7G，`Titan X` 上多约 30% 的运行时间。2205.05198 的整层重算每层存 $2sbh$，按 FLOPs 预期多 33%，22B 的一层上测到 39%；HFU 把重算多做的 FLOPs 算进去，MFU 不算。'
  - 'PyTorch（`torch` 2.12.0 和 2.15.0）：`torch.utils.checkpoint` 的 `checkpoint(fn, x, use_reentrant=False)` 前向时只存 `fn` 的输入，反向时重跑 `fn`，默认 `preserve_rng_state=True`，dropout 的 mask 和第一次一样；`use_reentrant` 不写时警告并按 `True` 跑。`torch.autograd.graph.save_on_cpu` 把前向存的张量放到 CPU 内存。1F1B 的流水线里第一级要存 $L$ 层的激活、和流水线级数无关，交错的调度再乘 $1 + (p - 1)/(pm)$。'
stats:
  - { value: "80", label: "GPT-3 175B、序列长度 2048 时 5as/h = 80，比一层其余激活的 34 还大（2205.05198 §5）" }
  - { value: "70%", label: "选择性重算在 GPT-3 175B、序列长度 2048 时省下的激活，论文说只多 2.7% 的 FLOPs（2205.05198 §5）" }
  - { value: "2√n", label: "n 层分成 √n 段时，段的输入加上重算一段的激活，共约 2√n 层（1604.06174 式 1）" }
questions:
  - id: actmem-calc
    type: 计算
    q: GPT-3 175B（$h = 12288$、$a = 96$、$L = 96$）按 2205.05198 表 3 的切法训练：$s = 2048$，micro-batch 为 1，张量并行 $t = 8$，流水线 $p = 8$、交错 $m = 3$。第一级流水线的一张卡要存多少激活？分别按只开张量并行、加序列并行、加选择性重算、两个都开、整层重算算；整层重算时 HFU 比 MFU 高多少？
    a: |
      - **一层。** $sbh = 2048\times12288 = 25165824$。按表 2：什么都不开是 $sbh(34 + 80)$，2.87 GB；只开张量并行是 $sbh(10 + 24/8 + 80/8) = 23sbh$，579 MB；加序列并行是 $sbh(34 + 80)/8 = 14.25sbh$，359 MB；张量并行加选择性重算是 $sbh(10 + 24/8) = 13sbh$，327 MB；序列并行和选择性重算都开是 $34sbh/8 = 4.25sbh$，107 MB；整层重算每层只存输入 $2sbh$，50.3 MB（表 2 的最后一行，不除以 $t$；论文说每张卡只存 $1/t$ 要每层多一次 all-gather，它没有这样做）。按 $10^9$ 字节算 GB。
      - **第一级流水线。** §4.2.3：1F1B 的调度里第一级要存 $p$ 个 micro-batch 的激活，每级 $L/p$ 层，所以是 $L$ 层的量，和 $p$ 无关；交错的调度再乘 $1 + (p - 1)/(pm) = 1 + 7/24$，共 124 层。五种做法分别是 71.8 GB、44.5 GB、40.6 GB、13.3 GB 和 6.24 GB（本页按表 2 乘的，不算嵌入、输出层，也不算整层重算时反向正在重算的那一层的整套激活）。
      - **放得下吗。** 80 GB 的 A100 上还有模型状态：混合精度的 Adam 每个参数 16 字节，175B 切成 $t\times p = 64$ 份是每张卡 43.75 GB（本页算的，表 3 的运行没有数据并行）。只开张量并行（71.8 GB）放不下，加序列并行（44.5 GB）也放不下，两个都开是 13.3 GB，加起来约 57 GB；只开选择性重算的 40.6 GB 也放不下。所以论文的设置要两个一起开。
      - **HFU。** 整层重算每层多做一遍前向。按论文式 7 的模型 FLOPs，前向约占一步的 1/3：$\text{HFU}/\text{MFU} = 1 + \tfrac13(1 + s/6h)/(1 + s/6h + v/12hL)$，GPT-3（词表 $v = 51200$）是 1.332（本页推的，论文没给整层重算的 HFU，§6.2 说预期多 33%）。论文的方法是 $1 + s/6h\approx1.028$（§6.3），表 5 里 175B 的 MFU 是 51.4%、HFU 是 52.8%。
      - **追问：上下文到百万 token 时，检查点本身还放得下吗？** 2026 年的 2609.14306（4 位作者，只看了摘要）：摘要说，长上下文或大 batch 训练 MoE 模型时，任何一个组件的峰值超过显存就会失败，常用的并行方案留下四个不受控的峰值，各自随不同的量增长，是专家分发、词表投影、梯度检查点的边界（随深度乘序列长度）和优化器状态。摘要说，它对这四个峰值各给一种方法，其中选择性检查点 offload 把每个检查点边界上那个长期存活的张量放在 CPU 内存里。摘要说，四种方法都只改计算和数据移动的顺序与粒度，loss 和梯度保持精确。摘要说，组合起来在 120B 到 667B 的 MoE 模型上能以 1M 的上下文长度训练，是调好的 FSDP2 基线的 8 到 32 倍，吞吐最高是它的 10.4 倍。
  - id: actmem-checkpoint
    type: 概念
    q: activation checkpointing 是怎样用计算换显存的？从 1604.06174 推出 $\sqrt n$ 分段；PyTorch 的 checkpoint 在前向、反向各做了什么，块里有 dropout 时为什么不会错？
    a: |
      - **分段。** 1604.06174 §4.1：把网络分成若干段，只记住每段的输出（下一段的输入），段里的中间结果全部丢掉；反向传到这一段时，从它的输入把前向重算一遍，再反传。显存是段的输出加上反传一段时的最大开销（式 1）：$n$ 层等分成 $k$ 段时是 $O(n/k) + O(k)$，$k = \sqrt n$ 时是 $O(2\sqrt n)$，只多做一遍前向。
      - **取几段。** 以「一个块存下的激活」为单位记成 $n/k + k$（本页的记账）。$k$ 换成 $k + 1$ 时少了 $n/(k(k + 1)) - 1$，所以最好的整数 $k$ 是满足 $k(k + 1)\ge n$ 的最小的，就是 $\sqrt n$ 四舍五入，不是往下取整（本页推的）：$n = 7$ 时往下取整的 2 段是 5.5，3 段是 $16/3$；$n = 96$ 时是 10 段，共 19.6 层的量。
      - **递归。** §4.4：段里再分段，$g(n) = k + g(n/(k + 1))$，解出 $k\log_{k+1}n$；$k = 1$ 时是 $\log_2 n$，但前向要多做 $O(\log n)$ 遍（摘要说是 $O(n\log n)$ 的额外前向计算），论文说所以不常用。v2 的 §2 说，这个想法在自动微分里叫 gradient checkpointing（Griewank 和 Walther 的 Revolve）。
      - **PyTorch。** `torch` 2.12.0 和 2.15.0 的 `torch.utils.checkpoint.checkpoint(fn, x, use_reentrant=False)`：前向时用 saved-tensor hook 接管 `fn` 里要存的张量，只留 `fn` 的输入；反向用到其中任何一个时，从输入把 `fn` 重跑一遍，拿到要的张量再反传。默认 `early_stop=True`，重算到要存的最后一个张量就停，所以段里最后一块的 forward hook 在重算时不触发，forward pre-hook 触发。`torch.utils.checkpoint.checkpoint_sequential` 每段 `n // segments` 块，余下的都在最后一段，最后一段不重算。
      - **use_reentrant。** 不写时 `torch` 2.12.0 和 2.15.0 都警告，并按 `use_reentrant=True` 跑：那是基于 `autograd.Function` 的旧实现，输入都不要梯度时输出也不要梯度，段里参数的梯度传不回来（`torch` 警告「Gradients will be None」）。一律写 `use_reentrant=False`。
      - **dropout。** 重算时 dropout 要用和第一次一样的 mask。checkpoint 默认 `preserve_rng_state=True`：进入这一段时记下随机数状态，重算时恢复，重算完再换回来，全局的随机数状态和不重算时一样（`torch` 2.12.0 和 2.15.0，本页的测试核对过）。`preserve_rng_state=False` 时重算用的是反向时的状态，mask 换了一套，梯度就错了，而且不报错：默认的 `determinism_check` 只核对重算出的张量的形状、类型和设备。FlashAttention 也不存 dropout 的 mask，而是存随机数生成器的状态、反向时重新生成（2205.14135 附录 B.4）。
  - id: actmem-cost
    type: 概念
    q: 重算的代价有多大？整层重算和选择性重算各多做多少计算；2205.05198 为什么报 MFU 和 HFU 两个数，摘要里的 54.2% 和 42.1% 是怎么比的？
    a: |
      - **整层重算。** 每层只存输入（$2sbh$），反向时把整层的前向重做一遍。前向约占一步 FLOPs 的 1/3，论文 §6.2 说预期多 33%；表 4 在 22B 的一层上测到前向加反向从 19.6 ms 变成 27.2 ms，多 39%，论文说多出的部分来自反向时让 all-reduce 和权重梯度的计算重叠的一个优化；530B 和 1T 上是 36%。1604.06174 §5.4 在 `Titan X` 上测到分段重算多约 30% 的运行时间（1000 层的 `ResNet`）。
      - **选择性重算。** 只重算 $5as^2b$ 那一段，它占的显存多、要的 FLOPs 少：GPT-3 175B 在 $s = 2048$ 时省 70% 的激活，论文说只多 2.7% 的 FLOPs（`MT-NLG` 是 65% 和 1.6%）。表 4 的 22B：一层的前向加反向多 7%（再加序列并行是 4%），整层重算是 39%；530B 和 1T 上是 2% 对 36%。2.7% 和 1.6% 是按附录 A 的式 8、9 算的；正文说选择性重算每层多 $4Bs^2h$ 次运算（$B$ 是论文里的全局 batch），按这个数算只有约 0.9%，两处不一致（本页核对的），所以本页的图不给多做的 FLOPs。
      - **MFU 和 HFU。** §6.3：模型 FLOPs 是一次前向加反向按模型本身要做的运算，和实现无关；硬件 FLOPs 是实际执行的，重算多做的也算进去。两个都按每秒除以峰值算力（A100 是 312 TFLOPs），得到 MFU 和 HFU。论文的方法 HFU/MFU 约是 $1 + s/6h$；整层重算约是 4/3（本页推的）。比较两种做法要看 MFU，HFU 高可能只是多算了。
      - **54.2% 和 42.1%。** 表 5：序列并行加选择性重算比整层重算，22B、175B、530B、1T 的吞吐分别高 29.0%、31.8%、29.7%、32.1%（两者迭代时间之比减 1）。54.2% 是 530B 扩到 8 路数据并行（2240 张卡）时的 MFU：迭代时间从 37.83 秒变成 39.15 秒，MFU 从 56.0% 降到 54.2%；摘要说这比用重算时的 42.1% 快 29%，42.1% 只出现在摘要里。摘要的「激活显存降到 1/5」和「重算的开销少了 90% 以上」都是序列并行和选择性重算一起的结果，1/5 相对的是只开张量并行（式 2）。
      - **追问：重算能不能只做一部分、近似地做？** 2026 年的 2611.09614（2 位作者，只看了摘要）：摘要说，重算可能代价很高，对 Transformer 的线性层尤其如此；常见的近似计算要么带来在反向中累积的误差，要么没用上第一次前向的信息。摘要说，它利用第一次前向收集的信息，用贪心选择或随机 sketch 只重算最重要的那部分层组件，可以给出无偏的梯度估计。摘要说，用在 Llama-488M 的 FFN、attention 或两者上时，只重算三分之二的层组件，困惑度分别只增加 1.7%、1.2% 和 2.5%。
  - id: actmem-compare
    type: 对比
    q: 对照本页「图示」一节，序列并行、选择性重算和 FlashAttention 各去掉了哪一部分激活？什么时候选哪个，什么时候干脆整层重算或 offload 到 CPU？
    a: |
      - **在图上看。** 默认 $s = 2048$、$t = 8$：分数和 softmax 那一段是 252 MB（什么都不开时 2.01 GB），每层 579 MB，是什么都不开的 20.2%，96 层 55.6 GB。开序列并行，LayerNorm 的输入从 101 MB 降到 12.6 MB，两个 dropout 的 mask 从 50.3 MB 降到 6.29 MB，每层 359 MB；只开选择性重算，分数那一段没了，每层 327 MB；两个都开是 107 MB，是什么都不开的 3.73%，96 层 10.3 GB。FlashAttention 去掉的是同一段，和选择性重算一起开时读数不变。把 $s$ 拖到 32768、$t$ 放回 1，分数那一段是 515 GB，占一层 529 GB 的大头；开 FlashAttention 以后每层 13.7 GB，是 2.59%，96 层 1.31 TB。$t = 8$ 时序列并行和选择性重算都开，每层还有 1.71 GB，96 层 164 GB。
      - **序列并行。** 只切张量并行区以外的 $10sbh$，不多做计算；论文说 4 次 all-reduce 换成 4 次 all-gather 加 4 次 reduce-scatter，带宽一样，代价是反向时多一次 all-gather，和计算重叠。它只在已经开了张量并行时有用，$t = 1$ 时图里开不开一样。
      - **选择性重算和 FlashAttention。** 都去掉和 $s^2$ 成正比的那一段，序列越长省得越多：$s = 32768$、$t = 1$ 时什么都不开的一层里 97.4% 是这一段（本页算的，515 GB 比 529 GB）。选择性重算在反向时用普通的 attention 把它算出来，FlashAttention 的反向在片上按块重算 $S$、$P$，本来就不存它（2205.14135 §3.1 说这可以看作一种选择性的梯度检查点）。按本页的账，用了 FlashAttention 以后，选择性重算就没有可省的了。
      - **整层重算。** 这些都开了还放不下时，每层只存输入 $2sbh$，代价是多一遍前向，按 FLOPs 约多三分之一；也可以只对一部分层这样做，在显存和计算之间取中间（本页的建议）。
      - **offload。** 不重算，把前向存的张量拷到 CPU 内存，反向时再拷回来，`torch` 2.12.0 和 2.15.0 有 `torch.autograd.graph.save_on_cpu`（`pin_memory` 默认是 `False`）。拷贝要藏在前向和反向的计算后面，藏不住时就要等主机链路。
      - **追问：主机链路的带宽还够把激活 offload 出去吗？** 2026 年的 2610.13003（3 位作者，只看了摘要）：摘要说，2015 年的 `Titan X` 上，PCIe 的带宽够在前向时把 `VGG-16` 的激活全部 offload 出去，现在不行了，从 `Titan X` 到 H100，训练的峰值吞吐涨了 141 倍，主机链路的带宽只涨了 3.9 倍，A100 上主机链路只能藏住它研究的 Transformer 模型 11% 到 38% 的激活的传输。摘要说，它把主机链路的时间当成预算，用一次 profile 过的迭代把前向的链路预算分给重算最贵的张量，剩下的缺口靠重算最便宜的张量补上。摘要说，在 A100 上对 `BERT-Large`、`GPT-2 XL` 和一个 Llama-7B 式的模型做的基于 trace 的模拟里，它用一半的激活显存保住了不限显存时 96% 到 100% 的吞吐，是最好的基线的 1.10 到 1.11 倍。
  - id: actmem-handwrite
    type: 手撕
    q: 手撕：按 2205.05198 的账写出一层的激活字节数，再用 torch.utils.checkpoint 写一个分段重算的前向；怎样验证它和不重算时完全一样？
    a: |
      - **代码。**

        ```python
        import math
        from torch.utils.checkpoint import checkpoint

        def activation_bytes(s, b, h, a, t=1, sp=False, selective=False, flash=False):
            sbh = s * b * h
            d = t if sp else 1
            return {
                'score': 0 if selective or flash else 5 * a * s * s * b / t,
                'attn': 2 * sbh / d + 8 * sbh / t,
                'mlp': 2 * sbh / d + 16 * sbh / t,
                'ln': 4 * sbh / d,
                'mask': 2 * sbh / d,
            }

        def run(blocks, x):
            for block in blocks:
                x = block(x)
            return x

        def checkpointed(blocks, x, segments):
            q, r = divmod(len(blocks), segments)
            lo = 0
            for k in [q + 1] * r + [q] * (segments - r):
                x = checkpoint(run, list(blocks[lo:lo + k]), x, use_reentrant=False)
                lo += k
            return x

        def best_segments(n):
            k = math.isqrt(n)
            return k + 1 if k * (k + 1) < n else k
        ```

      - **要点。** 每层的账按字节算：16 位的激活每个元素 2 字节，dropout 的 mask 1 字节。只开张量并行时 $10sbh$ 不除以 $t$，序列并行时也除；$5as^2b$ 总是除以 $t$。`checkpointed` 每段只存输入，段的大小最多差 1；`best_segments` 是让 $n/k + k$ 最小的 $k$。
      - **易错。** 把字节数写成元素个数（漏乘 2，或把 mask 也按 2 字节算）；只开张量并行时把 $34sbh$ 全除以 $t$；不写 `use_reentrant=False`（`torch` 2.12.0 和 2.15.0 会按 `True` 跑，输入不要梯度时段里参数拿不到梯度）；关掉 `preserve_rng_state`，dropout 的 mask 和第一次不一样；把 $\sqrt n$ 往下取整当成最好的段数；以为整层重算的 $2sbh$ 就是峰值，忘了反向时正在重算的那一层的整套激活。
      - **怎样验证。** 在 float64 的 CPU 上，同一个模型复制两份，一份直接跑、一份分段重算，每一步前把全局种子设成一样，块里放 dropout，用 Adam 训练 5 步：每一步的 loss、梯度和走完一步的参数都逐位相等（`torch.equal`，实测差 0），反向以后全局的随机数状态也一样；`preserve_rng_state=False` 时梯度就不一样了。forward pre-hook 数到每个块在前向时进一次、反向以后是两次。外面套一个 saved-tensor hook，分段重算的前向只看到每段的输入。
papers:
  - { title: "Training Deep Nets with Sublinear Memory Cost", arxiv: "1604.06174", year: 2016 }
  - { title: "Reducing Activation Recomputation in Large Transformer Models", arxiv: "2205.05198", year: 2022 }
  - { title: "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness", arxiv: "2205.14135", year: 2022 }
  - { title: "Flattening Every Memory Peak in Long-Context Mixture-of-Experts Training", arxiv: "2609.14306", year: 2026 }
  - { title: "SlackSwap: Bandwidth-Aware Activation Swapping and Recomputation for Memory-Efficient DNN Training", arxiv: "2610.13003", year: 2026 }
  - { title: "Know What You Need: Efficient Activation Checkpointing", arxiv: "2611.09614", year: 2026 }
related: [zero-fsdp, tensor-parallel, mlp-backprop, flash-attention]
reviewed: false
updated: 2026-12-22
---

import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import ActMemExplorer from '@/components/viz/ActMemExplorer';

## 直觉

反向传播要用前向的中间结果：线性层要它的输入，GeLU 要它的输入，softmax 要它的输出。这些张量从前向算出来一直存到反向用完，这就是激活显存。<mark>它和 micro-batch、序列长度、层数都成正比，attention 里还有一段和序列长度的平方成正比；模型状态切开以后，序列一长它常常是一张卡上最大的一块。</mark>

2205.05198 把一层 Transformer 存下的激活逐项记账，按 16 位存是 $sbh(34 + 5as/h)$ 字节。GPT-3 175B 在序列长度 2048 时 $5as/h = 80$，那一段（softmax 的输出、它的 dropout mask 和 dropout 的输出）比一层其余各项加起来还大。张量并行把块里的激活切成 $1/t$，但 LayerNorm 和 dropout 那一部分每张卡还是存一份完整的；序列并行沿序列把这一部分也切开。

剩下的办法是不存、反向时再算一遍。选择性重算只重算和 $s^2$ 成正比的那一段：它占的显存最多，要的计算最少。整层重算每层只存输入，反向时把整层的前向重做一遍，按 FLOPs 约多三分之一。1604.06174 把 $n$ 层分成约 $\sqrt n$ 段，只存每段的输入，显存降到 $O(\sqrt n)$，只多做一遍前向。FlashAttention 在反向时按块重算 attention 的分数，本来就不存这一段。不想重算时，也可以把激活 offload 到 CPU 内存，反向时再拷回来，代价是主机链路的带宽。

模型状态（参数、梯度、优化器状态）怎样切到多张卡上，见「ZeRO-1/2/3 与 FSDP」那一页。张量并行怎样把块里的激活切成 $1/t$、序列并行多了哪些通信，见「张量并行与序列并行：Megatron 的列切、行切与 SP」那一页。反向传播为什么要存中间结果，见「MLP 反向传播」那一页。FlashAttention 怎样分块、在反向时重算，见「FlashAttention 1/2/3：分块、online softmax 与 split-KV」那一页。MFU 怎样算，见「参数量与 FLOPs（6ND）」那一页。

## 图示

<ActMemExplorer client:visible />

两根横条用同一个比例尺：上面是「什么都不开」（$t = 1$），下面是当前设置，每根从左往右是分数和 softmax、attention 的线性部分、MLP、LayerNorm 的输入、两个 dropout 的 mask，条的右边是一层的合计。默认 $s = 2048$、$t = 8$ 是论文表 2 只开张量并行的那一行：分数和 softmax 只剩 252 MB，LayerNorm 的输入和两个 mask 不变，每层 579 MB，是什么都不开的 20.2%。开序列并行，每层 359 MB；再开选择性重算，每层 107 MB，96 层 10.3 GB。把 $s$ 拖到 32768、$t$ 放回 1，上面那根条几乎全是分数和 softmax（515 GB），开 FlashAttention 以后每层只剩 13.7 GB。

<Callout type="warn">

图是示意：按 2205.05198 v1 §4.1 的账算一层 Transformer 存下的激活，GPT-3 175B 的形状，micro-batch 为 1，激活按 16 位存，dropout 的 mask 每个元素 1 字节，MB、GB、TB 按 10 进制；读数按这些设定精确算出，取三位有效数字。只算 Transformer 层里的激活，不算嵌入、输出层和流水线在途的 micro-batch。FlashAttention 去掉分数和 softmax 那一段是本页推的，不算它每行存的 softmax 统计量。整层重算每层只存输入，不在图里。

</Callout>

## 推导

**记号。** $s$ 是序列长度，$b$ 是 micro-batch 的大小（序列条数），$h$ 是隐藏维度，$a$ 是 attention 的头数，$L$ 是层数，$t$ 是张量并行度（2205.05198 的写法；「参数量与 FLOPs（6ND）」那一页把隐藏维度记作 $d$、头数记作 $H$，$N$ 是参数量、$T$ 是 token 数；「ZeRO-1/2/3 与 FSDP」那一页的 $N$ 是卡数、$\Psi$ 是参数量）。$p$ 是流水线的级数，$m$ 是交错的调度的交错级数（论文的 interleaving stages），$v$ 是词表大小，$B$ 只出现在论文的 FLOPs 式子里，是全局 batch（「Batch 大小与梯度噪声尺度：临界 batch 与换 batch 的规则」那一页的 $B$ 是一步的 batch 大小）。$Q$、$K$、$V$ 是 attention 的三个投影，$S = QK^\top$ 是分数，$P = \operatorname{softmax}(S)$（2205.14135 把序列长度记作 $N$）。$n$ 是 1604.06174 里网络的层数（本页的解法里是块数），$k$ 是分成的段数，$g(n)$ 是它递归分段时的显存。字节数按 16 位的激活每个元素 2 字节、dropout 的 mask 每个元素 1 字节算，GB 是 $10^9$ 字节。

**一层的账。** 2205.05198 v1 §4.1 逐项列了一层要为反向存的张量（字节）。

- attention 共 $11sbh + 5as^2b$。$Q$、$K$、$V$ 共用的输入 $2sbh$，$QK^\top$ 要的 $Q$ 和 $K$ 共 $4sbh$，softmax 的输出 $2as^2b$，它的 dropout mask $as^2b$，乘 $V$ 时要的 dropout 的输出和 $V$ 共 $2as^2b + 2sbh$，输出投影的输入 $2sbh$，最后的 dropout 的 mask $sbh$。
- MLP 共 $19sbh$。两个线性层的输入 $2sbh$ 和 $8sbh$，GeLU 的输入 $8sbh$，dropout 的 mask $sbh$。
- 两个 LayerNorm 的输入共 $2\times2sbh = 4sbh$。

合计是式 1：

$$
\text{每层} = sbh\Big(34 + \frac{5as}{h}\Big)
$$

本页的图把两个 dropout 的 mask（$2sbh$）单独算一段，attention 的线性部分就是 $10sbh$、MLP 是 $18sbh$。

**张量并行和序列并行。** 张量并行把 attention 和 MLP 块里的激活按头、按 $4h$ 那一维切成 $1/t$（$Q$、$K$、$V$，输出投影的输入，GeLU 和第二个线性层的输入，共 $24sbh$，还有 $5as^2b$）；块的输入（$Q$、$K$、$V$ 共用的输入和第一个线性层的输入）、LayerNorm 的输入和两个 dropout 的 mask 共 $10sbh$，每张卡存一份完整的（式 2）。序列并行把这 $10sbh$ 沿序列切开（式 4）：

$$
\begin{aligned}
\text{只开张量并行} &= sbh\Big(10 + \frac{24}{t} + \frac{5as}{ht}\Big) \\
\text{加序列并行} &= \frac{sbh}{t}\Big(34 + \frac{5as}{h}\Big)
\end{aligned}
$$

序列并行时，块的输入在反向时要先 all-gather 回来，论文让它和计算重叠；一次前向加反向里 4 次 all-reduce 换成 4 次 reduce-scatter 和 4 次 all-gather，论文说带宽一样，所以不多通信。

**选择性重算。** 不存 $5as^2b$ 那一段，反向时从存着的 $Q$、$K$、$V$ 重算：

$$
\begin{aligned}
\text{张量并行加选择性重算} &= sbh\Big(10 + \frac{24}{t}\Big) \\
\text{再加序列并行} &= \frac{34sbh}{t}
\end{aligned}
$$

GPT-3 175B 在 $s = 2048$ 时 $5as/h = 80$，省下 $80/114 = 70.2\%$。最后一行和头数无关、和 $s$ 成正比（式 6 乘上层数）。FlashAttention 的反向从存着的输出和每行的 softmax 统计量在片上按块重算 $S$、$P$，dropout 的 mask 由随机数生成器的状态重新生成（2205.14135 §3.1、附录 B.4），所以它也不存这一段，只多存每行的统计量（本页推的）。

**整层重算和 $\sqrt n$ 分段。** 每层只存输入时一层是 $2sbh$，$L$ 层是 $2sbhL$（论文说每张卡只存 $1/t$ 时是 $2sbhL/t$，但每层要多一次 all-gather，它没有这样做）。1604.06174 把 $n$ 层分成 $k$ 段，存 $k$ 个段的输入，反向时一次重算一段的 $n/k$ 层（式 1）：

$$
\begin{aligned}
\text{显存} &= O\Big(\frac nk\Big) + O(k) \\
&= O(2\sqrt n)\quad (k = \sqrt n)
\end{aligned}
$$

按「一个块存下的激活」为单位记成 $n/k + k$，$k$ 换成 $k + 1$ 时变化是

$$
\begin{aligned}
&\Big(\frac{n}{k + 1} + k + 1\Big) - \Big(\frac nk + k\Big) \\
&\quad = 1 - \frac{n}{k(k + 1)}
\end{aligned}
$$

所以最好的整数 $k$ 是满足 $k(k + 1)\ge n$ 的最小的；$(k - \tfrac12)^2 < n$ 和 $(k + \tfrac12)^2 > n$ 夹出来，它就是 $\sqrt n$ 四舍五入（本页推的）。递归地分下去（§4.4）：

$$
g(n) = k + g\Big(\frac{n}{k + 1}\Big) = k\log_{k+1}n
$$

**流水线。** 1F1B 的调度里第一级要存 $p$ 个 micro-batch 的激活，每级 $L/p$ 层，所以是 $L$ 层的量，和 $p$ 无关；交错的调度要存 $L(1 + (p - 1)/(pm))$ 层的量（§4.2.3）。

**FLOPs。** 论文式 7 的模型 FLOPs 是 $72BLsh^2(1 + s/6h + v/12hL)$（$B$ 是全局 batch，前向占 1/3）。整层重算多做一遍前向，

$$
\begin{aligned}
\frac{\text{HFU}}{\text{MFU}} &= 1 + \frac13\cdot\frac{1 + s/6h}{1 + s/6h + v/12hL} \\
&\approx \frac43
\end{aligned}
$$

（本页推的，GPT-3 是 1.332）。论文的方法（序列并行加选择性重算）是 $1 + s/6h$（§6.3）。

## 手撕

PyTorch（CPU），本页的手撕题。`activation_bytes` 按 2205.05198 的账给出一层的五项字节数，`segment_sizes` 把 $n$ 个块分成大小最多差 1 的段，`checkpointed` 每段用 `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` 包起来，`best_segments` 是让 $n/k + k$ 最小的段数。守卫用到文件开头的 `_check_shape`、`_check_switches`、`_check_segments` 和 `_check_pos_int`（$s$、$b$、$h$、$a$、$t$ 和块数是正整数，三个开关只收 `True`、`False`，段数是 $[1, n]$ 里的整数），`checkpointed` 一段一段地调 `_run`。文件后面还有 `chen_cost`（$n/k + k$，精确的分数）、`full_recompute_bytes`（$2sbh$）和图的孪生 `figure_*`，测试用它们核对推导和图；只用 `torch`、`math` 和标准库的 `numbers`、`decimal`、`fractions`。

<AnnotatedCode src="distributed/activation_recompute.py" region="main" />

测试（`solutions/distributed/test_activation_recompute.py`，在 `torch` 2.12.0 和 2.15.0 上跑过）核对：五项加起来是表 2 的六行（式 1、2、4、6 和整层重算的 $2sbh$），四种形状、六种 $t$ 按精确的分数比，$t = 3$ 时差不到 $2\times10^{-16}$ 的相对误差；$t = 1$ 时序列并行开不开一样，FlashAttention 和选择性重算一起开也只去掉一次；GPT-3 的 0.856、2.013、2.869、0.579、0.359、0.327、0.107 GB，70.2%、`MT-NLG` 的 65.3% 和 5.41 倍，计算题的 124 层和五个读数，HFU/MFU 的 1.332，表 5 的吞吐提升和 MFU 乘 $1 + s/6h$ 约是 HFU；分段重算的前向只存每段的输入，每个块的 forward 在反向以后进了两次，`early_stop` 默认 `True` 时段里最后一块的 forward hook 只触发一次，`checkpoint_sequential` 的最后一段不重算；float64 下每段 1、2、4、6 块、有没有 dropout，Adam 训练 5 步的 loss、梯度、参数都和不重算时逐位相等，全局的随机数状态也一样，`preserve_rng_state=False` 时梯度不一样；`use_reentrant` 不写时警告、输入不要梯度时输出也不要梯度；`save_on_cpu` 不改梯度；$n = 1$ 到 400 时枚举所有段数，`best_segments` 是 $n/k + k$ 最小处里最小的 $k$、就是 $\sqrt n$ 四舍五入（$n = 7$、11、12 的取整方向）；守卫的两侧，不改调用者的输入和模型；`torch` 的默认值只用 `inspect` 读（`use_reentrant`、`early_stop`、`determinism_check`、`pin_memory` 读签名，`preserve_rng_state` 在 2.15.0 的签名里、在 2.12.0 里读 `inspect.getsource` 的那一行）；图的孪生和 `src/lib/act-memory.ts` 的读数在全部 96 种设定上逐个对上，守卫和错误信息一样，读数离四舍五入的中点都在末位的 0.002 以外。
````

页面里的数都有出处：表 2 的六行、§5 的 70% 和 2.7%、表 4、表 5、§6.3 的数读 2205.05198 v1，$\sqrt n$ 分段和 `ResNet` 的 48G、7G 读 1604.06174 v2，FlashAttention 的反向读 2205.14135；整层重算的 HFU/MFU 约 4/3（GPT-3 是 1.332）、FlashAttention 去掉 $5as^2b$ 那一段、计算题的 124 层和五个读数、43.75 GB 的模型状态、对比题「在图上看」的 97.4% 都是本页推的或算的，正文写明了。论文式 8 的「多出的 FLOPs」和式 7 对不上，本页不给多出的 FLOPs 的读数。三篇 2026 年的论文只在追问里，只看了摘要。

- [ ] **Step 9: glossary、mlp-backprop、flash-attention、zero-fsdp、tensor-parallel、两个 spec、README**

先建页面再改四页的 `related`：`related` 要指向已有的页面，而且必须双向，构建才过。zero-fsdp 的 `related` 和 tensor-parallel 的两处、README 的两处的原文是 Task 2、Task 4 改过以后的字。

`src/data/glossary.ts`，缩写表 `MFU` 一条的后面，登记 `HFU`（新词条，详解在本页）：

原文：

```ts
PaLM 提出。',
      topic: 'params-flops',
    },
```

改成：

```ts
PaLM 提出。',
      topic: 'params-flops',
    },
    {
      term: 'HFU',
      full: 'Hardware FLOPs Utilization',
      zh: '硬件 FLOPs 利用率',
      desc: '和 MFU 一样，但把重算激活多做的 FLOPs 也算进去。',
      topic: 'activation-recompute',
    },
```

`src/content/topics/coding/mlp-backprop.mdx`，「反向模式和前向模式的自动微分有什么区别？」那道题（mlp-autodiff-modes）讲显存代价的一段（第 119 行）的最后一句，后面接一句指向本页：

原文：

```markdown
activation checkpointing 只存一部分，反传时重算，用计算换显存。
```

改成：

```markdown
activation checkpointing 只存一部分，反传时重算，用计算换显存。一层 Transformer 存多少激活、选择性重算和整层重算各省多少，见「激活显存与重计算：每层激活的账、选择性重算与 offload」那一页。
```

`src/content/topics/coding/mlp-backprop.mdx`，frontmatter 的 related，加上本页：

原文：

```yaml
related: [zero-fsdp, sgd-momentum-adam]
```

改成：

```yaml
related: [zero-fsdp, sgd-momentum-adam, activation-recompute]
```

`src/content/topics/inference/flash-attention.mdx`，frontmatter 的 related（逐行列出的写法），最后加上本页：

原文：

```yaml
  - activation-fp8-fp4
papers:
```

改成：

```yaml
  - activation-fp8-fp4
  - activation-recompute
papers:
```

`tests/e2e/flash-attention.spec.ts`，第 188–189 行钉的 related 从 3 个变成 4 个，本页在 distributed 模块里，单独钉一行：

原文：

```ts
  await expect(page.locator('#related a')).toHaveCount(3);
  for (const other of ['prefill-decode', 'paged-attention', 'activation-fp8-fp4']) await expect(page.locator(`#related a[href$="inference/${other}/"]`), other).toHaveCount(1);
```

改成：

```ts
  await expect(page.locator('#related a')).toHaveCount(4);
  for (const other of ['prefill-decode', 'paged-attention', 'activation-fp8-fp4']) await expect(page.locator(`#related a[href$="inference/${other}/"]`), other).toHaveCount(1);
  await expect(page.locator('#related a[href$="distributed/activation-recompute/"]')).toHaveCount(1);
```

`src/content/topics/distributed/zero-fsdp.mdx`，「用了 ZeRO-3 以后，显存还被什么占着？」那道题（zero-what-remains）第 1 条（激活值）的最后一句，后面接一句指向本页（锚点按 606e8fa 写，Task 3 没有改这一句）：

原文：

```markdown
减小 micro-batch 用梯度累积补回来。
```

改成：

```markdown
减小 micro-batch 用梯度累积补回来。每层的激活怎样记账、这几种办法各省多少，见「激活显存与重计算：每层激活的账、选择性重算与 offload」那一页。
```

`src/content/topics/distributed/zero-fsdp.mdx`，frontmatter 的 related，最后加上本页（原文是 Task 2 在末尾加了 collectives-ddp 以后的字）：

原文：

```yaml
related: [ppo-dpo-grpo, mlp-backprop, rl-frameworks, lora, optimizer-memory, collectives-ddp]
```

改成：

```yaml
related: [ppo-dpo-grpo, mlp-backprop, rl-frameworks, lora, optimizer-memory, collectives-ddp, activation-recompute]
```

`src/content/topics/distributed/tensor-parallel.mdx`，frontmatter 的 related（Task 4 写的），在 collectives-ddp 后面加上本页：

原文：

```yaml
related: [collectives-ddp, rl-frameworks]
```

改成：

```yaml
related: [collectives-ddp, activation-recompute, rl-frameworks]
```

`src/content/topics/distributed/tensor-parallel.mdx`，「直觉」最后一段的最后一句（Task 4 写的），后面接一句指向本页：

原文：

```markdown
RL 训练时训练端和推理引擎的切法不同、每步要重新切分权重，见「RL 训练框架：verl、OpenRLHF、slime 与 AReaL 的架构」那一页。
```

改成：

```markdown
RL 训练时训练端和推理引擎的切法不同、每步要重新切分权重，见「RL 训练框架：verl、OpenRLHF、slime 与 AReaL 的架构」那一页。张量并行以外怎样再省激活（选择性重算、整层重算和 offload），见「激活显存与重计算：每层激活的账、选择性重算与 offload」那一页。
```

`tests/e2e/tensor-parallel.spec.ts`，Task 4 的 spec 钉的 related 加上本页：

原文：

```ts
  expect(related).toEqual(['collectives-ddp', 'rl-frameworks']);
```

改成：

```ts
  expect(related).toEqual(['collectives-ddp', 'activation-recompute', 'rl-frameworks']);
```

`tests/e2e/tensor-parallel.spec.ts`，最后一个测试的最后三行（首页卡片的注释、`page.goto('')` 和断言，Task 4 写的）：删掉，首页卡片的数交给本页的 spec（它们前面一行是模块页的断言，不是空行，没有空行要删）：

原文：

```ts
  await expect(page.locator('article[data-topic="tensor-parallel"]')).toContainText('6 道面试题 · 含手撕');
  // 首页的「分布式训练 / Infra」卡片：3 个知识点、6 + 6 + 6 = 18 道题
  await page.goto('');
  await expect(page.locator('a[data-module="distributed"]')).toContainText('3 个知识点 · 18 题');
```

改成：

```ts
  await expect(page.locator('article[data-topic="tensor-parallel"]')).toContainText('6 道面试题 · 含手撕');
```

`README.md`，高亮 key 的列表，接在 Task 4 加的 tensor-parallel 那一条后面（锚点是 Task 4 写的字）：

原文：

```markdown
`comm`（表的「每层的通信」一列，对 `tp_mlp` 和 `tp_mlp_backward` 的两个 all-reduce）；
```

改成：

```markdown
`comm`（表的「每层的通信」一列，对 `tp_mlp` 和 `tp_mlp_backward` 的两个 all-reduce）；activation-recompute 的 `score`、`attn`、`mlp`、`ln`、`mask`（两根条里的那一段和它接指针的矩形、一行读数，对 `activation_recompute.py` 里 `activation_bytes` 返回的字典的五行；合计那一行和图例没有 key）；
```

`README.md`，手撕解法的列表，接在 Task 4 加的 distributed/tensor_parallel.py 那一条后面（锚点是 Task 4 写的字）：

原文：

```markdown
以及计算题、对比题里的数和词表补齐的 51,200）、
```

改成：

```markdown
以及计算题、对比题里的数和词表补齐的 51,200）、`distributed/activation_recompute.py`（CPU 上的 PyTorch，activation-recompute 的手撕题；按 2205.05198 v1 §4.1 的账算一层存下的激活的五项（16 位的激活、1 字节的 dropout mask，张量并行、序列并行、选择性重算和 FlashAttention），把 n 个块分成大小最多差 1 的段、每段用 `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` 包起来，让 n/k + k 最小的段数 `best_segments`。测试核对五项加起来是 2205.05198 表 2 的六行（四种形状、六种 t 按精确的分数比，t = 3 时差不到 2 × 10⁻¹⁶ 的相对误差），t = 1 时序列并行开不开一样、FlashAttention 和选择性重算一起开也只去掉一次，GPT-3 175B 的 0.856、2.013、2.869、0.579、0.359、0.327、0.107 GB 和计算题、HFU/MFU 的数；分段重算的前向只存每段的输入，每个块的 forward 在反向以后进了两次（`early_stop` 默认 `True` 时段里最后一块的 forward hook 只触发一次），`checkpoint_sequential` 的最后一段不重算；float64 下每段 1、2、4、6 块、有没有 dropout，Adam 训练 5 步的 loss、梯度、参数都和不重算时逐位相等，全局的随机数状态也一样，`preserve_rng_state=False` 时梯度不一样（`torch` 2.12.0 和 2.15.0）；`use_reentrant` 不写时警告、输入不要梯度时输出也不要梯度，`save_on_cpu` 不改梯度；n = 1 到 400 时枚举所有段数，`best_segments` 是 n/k + k 最小处里最小的 k、就是 √n 四舍五入；`torch` 的默认值只用 `inspect` 读；守卫的两侧、不改调用者的输入和模型；图的孪生和 `src/lib/act-memory.ts` 的读数在全部 96 种设定上逐个对上，守卫和错误信息一样，读数离四舍五入的中点都在末位的 0.002 以外）、
```

- [ ] **Step 10: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/activation-recompute.spec.ts tests/e2e/flash-attention.spec.ts tests/e2e/tensor-parallel.spec.ts tests/e2e/zero-fsdp.spec.ts tests/e2e/mlp-backprop.spec.ts tests/e2e/glossary.spec.ts tests/e2e/clamp.spec.ts`
Expected：`140 page(s) built`；`98 passed`、`2 skipped`，0 failed（本页的 spec 是 `12 passed`）。

E2E 也要抓得住典型的错误。每次只做一处修改，`npm run build` 后跑 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/activation-recompute.spec.ts`，看到失败后恢复（先 `cp` 到 `.superpowers/sdd/15a-logs/bak/`，看完 `cp` 回来，再 `cmp`）；最后一条改完恢复以后再 `npm run build` 一次：

1. `.viz-svg [data-hl-on] .amx__seg { stroke: var(--link-hl); stroke-width: 2px; }` 改成 `.viz-svg [data-hl-on] .amx__seg { stroke: var(--link-hl); stroke-width: 1px; }`（`src/styles/viz.css`，点亮的段描边变细）：`2 failed`
2. `.viz-svg .amx__hit, .viz-svg [data-hl-on] .amx__hit { fill: transparent; stroke: none; pointer-events: all; }` 改成 `.viz-svg .amx__hit { fill: transparent; stroke: none; pointer-events: all; }`（`src/styles/viz.css`，去掉带 `[data-hl-on]` 的一半，点亮时全局的规则给接指针的矩形描边）：`2 failed`
3. `.viz-svg .amx__hit, .viz-svg [data-hl-on] .amx__hit { fill: transparent; stroke: none; pointer-events: all; }` 改成 `.viz-svg .amx__hit, .viz-svg [data-hl-on] .amx__hit { fill: transparent; stroke: none; pointer-events: none; }`（`src/styles/viz.css`，接指针的矩形不接指针）：`4 failed`
4. `.amx__seg--mask { fill: var(--viz-muted); fill-opacity: 0.45; }` 改成 `.amx__seg--mask { fill: var(--viz-muted); fill-opacity: 0.6; }`（`src/styles/viz.css`，mask 的透明度）：`2 failed`
5. `.amx__seg--score { fill: var(--viz-latent); }` 改成 `.amx__seg--score { fill: var(--accent); }`（`src/styles/viz.css`，分数那一段和 attention 的线性部分同色）：`2 failed`
6. `.amx__row-read[data-hl-on] { background:` 改成 `.amx__row-read[data-hl] { background:`（`src/styles/viz.css`，没点亮的读数行也有底色）：`2 failed`
7. `html[data-hl-active]:not(:has(.amx__set--mlp[data-hl-on])) .viz-svg .amx__pair--mlp { opacity: 0.25; }` 改成 `html[data-hl-active]:not(:has(.amx__set--mlp[data-hl-on])) .viz-svg .amx__pair--ln { opacity: 0.25; }`（`src/styles/viz.css`，图例变淡对错了一对）：`4 failed`
8. `.amx__read b { color: var(--accent); white-space: nowrap; }` 改成 `.amx__read b { color: var(--text); white-space: nowrap; }`（`src/styles/viz.css`，读数的颜色）：`2 failed`
9. `label: '张量并行 t'` 改成 `label: '张量并行度 t'`（`src/components/viz/ActMemExplorer.tsx`，滑块的名字）：`6 failed`
10. `{ key: 'sp', label: '序列并行', min: 0, max: 1, initial: AM_INIT.sp, format: onOff },` 改成 `{ key: 'sp', label: '序列并行', min: 0, max: 1, initial: AM_INIT.sp, format: (v: number) => String(v) },`（`src/components/viz/ActMemExplorer.tsx`，开关的取值写成 0、1）：`2 failed`
11. `；${AM_SHAPE.L}\u00a0层 ` 改成 `；${AM_SHAPE.L} 层 `（`src/components/viz/ActMemExplorer.tsx`，数和单位之间不是不断行的空格）：`2 failed`
12. `<p className="amx__row-read" data-hl="ln">` 改成 `<p className="amx__row-read" data-hl="mask">`（`src/components/viz/ActMemExplorer.tsx`，读数行的 key）：`4 failed`
13. `<text className="amx__total" x={amTotalX(hb)}` 改成 `<text className="amx__total" x={amxX(1)}`（`src/components/viz/ActMemExplorer.tsx`，上面那根条的合计压在窄段借出去的接指针的矩形上）：`2 failed`
14. `<rect key={`h${y}`} className="amx__hit"` 改成 `<rect key={`h${y}`} className="amx__seg amx__hit"`（`src/components/viz/ActMemExplorer.tsx`，接指针的矩形带上看得见的段的类，不接指针）：`4 failed`
15. `mask: 'dropout 的 mask' };` 改成 `mask: 'dropout mask' };`（`src/components/viz/ActMemExplorer.tsx`，图例的名字）：`2 failed`
16. `一层存下的激活（GPT-3 175B 的形状，micro-batch 为 1）` 改成 `一层存下的激活（GPT-3 175B）`（`src/components/viz/ActMemExplorer.tsx`，图的标题）：`2 failed`
17. `export const AM_INIT = { s: 1, t: 3, sp: 0, sel: 0, fa: 0 } as const;` 改成 `export const AM_INIT = { s: 1, t: 2, sp: 0, sel: 0, fa: 0 } as const;`（`src/lib/act-memory.ts`，初值不是表 2 只开张量并行的那一行）：`4 failed`
18. `对照本页「图示」一节，` 改成 `对照本页的「图示」一节，`（`src/content/topics/distributed/activation-recompute.mdx`，对比题的开头）：`2 failed`
19. `是什么都不开的 3.73%` 改成 `是什么都不开的 3.7%`（`src/content/topics/distributed/activation-recompute.mdx`，对比题「在图上看」的数）：`2 failed`
20. `共 124 层` 改成 `共 123 层`（`src/content/topics/distributed/activation-recompute.mdx`，计算题的数）：`2 failed`
21. `80/114 = 70.2\%` 改成 `80/114 = 70\%`（`src/content/topics/distributed/activation-recompute.mdx`，「推导」的式子）：`2 failed`
22. `（2 位作者，只看了摘要）` 改成 `（3 位作者，只看了摘要）`（`src/content/topics/distributed/activation-recompute.mdx`，2611.09614 的作者数）：`2 failed`
23. `FlashAttention 去掉分数和 softmax 那一段是本页推的` 改成 `FlashAttention 去掉分数和 softmax 那一段是本页推的（2611.09614）`（`src/content/topics/distributed/activation-recompute.mdx`，2026 年 6 月以后的论文进了正文的说明框）：`2 failed`
24. `  - { value: "70%", label:` 改成 `  - { value: "74%", label:`（`src/content/topics/distributed/activation-recompute.mdx`，速览的数）：`2 failed`
25. `    type: 对比` 改成 `    type: 概念`（`src/content/topics/distributed/activation-recompute.mdx`，题型）：`2 failed`
26. `related: [zero-fsdp, tensor-parallel, mlp-backprop, flash-attention]` 改成 `related: [tensor-parallel, zero-fsdp, mlp-backprop, flash-attention]`（`src/content/topics/distributed/activation-recompute.mdx`，related 的次序）：`2 failed`
27. `        'ln': 4 * sbh / d,  # @hl:ln` 改成 `        'ln': 4 * sbh / d,`（`solutions/distributed/activation_recompute.py`，LayerNorm 那一行没有挂 key）：`4 failed`
28. `        # ⚠️ 5as²b 和 s² 成正比` 改成 `        # 5as²b 和 s² 成正比`（`solutions/distributed/activation_recompute.py`，易错点变成普通注释；pytest 不受影响）：`2 failed`
29. `一层 Transformer 存多少激活、选择性重算和整层重算各省多少，见` 改成 `一层 Transformer 存多少激活，见`（`src/content/topics/coding/mlp-backprop.mdx`，mlp-backprop 指过来的那句改了字）：`2 failed`
30. `每层的激活怎样记账、这几种办法各省多少，见` 改成 `每层的激活怎样记账，见`（`src/content/topics/distributed/zero-fsdp.mdx`，zero-fsdp 指过来的那句改了字）：`2 failed`
31. `张量并行以外怎样再省激活（选择性重算、整层重算和 offload），见` 改成 `张量并行以外怎样再省激活，见`（`src/content/topics/distributed/tensor-parallel.mdx`，tensor-parallel 指过来的那句改了字）：`2 failed`
32. `      topic: 'activation-recompute',` 改成 `      topic: 'params-flops',`（`src/data/glossary.ts`，HFU 的详解不在本页，弹出框多了链接）：`2 failed`

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  151 passed (151)`、`Tests  1518 passed (1518)`（和 Task 5 一样）；pytest `1483 passed`（多了 `test_activation_recompute.py` 的 20 个）；`140 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（没有这个 venv 就跳过）
Expected：`1483 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1902 passed`、`12 skipped`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 212、对比 121、计算 112、开放 120、手撕 92，共 657 题（多了本页的 5 道）。

Run: `python3 -c 'import re;s=open("dist/index.html",encoding="utf-8").read();t=re.sub(r"<[^>]+>"," ",s);t=re.sub(r"\s+"," ",t);[print(m) for m in re.findall(r"(分布式训练 / Infra) (\d+ 个知识点 · \d+ 题|待补充)",t)]'`
Expected：`('分布式训练 / Infra', '4 个知识点 · 23 题')`。

Run: `command grep -n "缩小\|少了*[ 0-9.]*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少\|乘以\|单作者\|省了*[ 0-9.]*倍\|慢了*[ 0-9.]*倍" src/content/topics/distributed/activation-recompute.mdx solutions/distributed/activation_recompute.py solutions/distributed/test_activation_recompute.py tests/e2e/activation-recompute.spec.ts`
Expected：没有输出。

Run: `command grep -n '@step:[0-9]* .*：' solutions/distributed/activation_recompute.py`
Expected：没有输出。

本页按 id 引用的论文都在 `papers` 里，`papers` 里的每一篇正文都引到了，2026 年 6 月以后的 id 只出现在答案里：

```bash
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))))' src/content/topics/distributed/activation-recompute.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' src/content/topics/distributed/activation-recompute.mdx
```

Expected：`activation-recompute.mdx [] []`，第二行 `[]`。

每句话最多一个全角冒号：

Run: `python3 .superpowers/sdd/10c-logs/colons.py src/content/topics/distributed/activation-recompute.mdx src/content/topics/coding/mlp-backprop.mdx solutions/distributed/activation_recompute.py solutions/distributed/test_activation_recompute.py`
Expected：没有输出。

页面里的全大写缩写都登记过（`HFU` 是本任务登记的，`SP`、`TP` 是 Task 4 的）：

Run: `python3 -I .superpowers/sdd/15a-logs/scripts/abbrmdx.py src/data/glossary.ts src/content/topics/distributed/activation-recompute.mdx src/content/topics/coding/mlp-backprop.mdx src/content/topics/distributed/zero-fsdp.mdx`
Expected：每个文件后面都是 `[]`。

- [ ] **Step 12: 量公式、代码块和图**

起预览：`npx astro preview --port 4399 --host 127.0.0.1`（用 `lsof -nP -t -iTCP:4399 -sTCP:LISTEN` 找到监听的 PID，`ps -o command= -p <PID>` 确认是本仓库的 `astro preview`）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs distributed/activation-recompute/ coding/mlp-backprop/ inference/flash-attention/ distributed/zero-fsdp/ distributed/tensor-parallel/; done`
Expected：两种配色一样。本页 `tables=[] displays=7 cut=0 minDisplaySlack=422 pageOverflow=0`，390 下 `pageOverflow=0 scrollingDisplays=0`；flash-attention（`displays=10 cut=0 minDisplaySlack=419`，390 下 `scrollingDisplays=0`）、zero-fsdp（`slack":117`、`minDisplaySlack=217`，390 下原有的那一行 `\underbrace` 滚动 195px）、tensor-parallel（和 Task 4 以后一样）都和以前一样；mlp-backprop 是 `displays=2 cut=1 minDisplaySlack=-125`，390 下 `scrollingDisplays=2`（537、81px），是原有的前向一行（四个式子用 `\quad` 连成一行）和反向那一组，本计划只在它的答案里加一句，不动式子。本页 390 下的 `pageOverflow=0` 要紧：keyPoint 里写成一整段的 `torch.utils.checkpoint.checkpoint(fn, x, use_reentrant=False)` 在速览里不折行，规划时第一版把页面撑宽了 23px。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs distributed/activation-recompute/ coding/mlp-backprop/ inference/flash-attention/ distributed/zero-fsdp/ distributed/tensor-parallel/ distributed/`
Expected：1280 下本页、mlp-backprop、flash-attention、tensor-parallel 和模块页都是 `scrollingPre=[] scrollingAc=[]`；zero-fsdp 是原有的 `scrollingAc=[{"i":0,"over":114}]`。390 下本页答案里的代码块多出 364px、AnnotatedCode 多出 304px，mlp-backprop（49、258px）、flash-attention（175、273px）、zero-fsdp（235、452px）、tensor-parallel（380、249px）和以前一样，都在自己的框里滚动，不算问题（D62）。

Run: `ORIGIN=http://127.0.0.1:4399/ ALL=1 node .superpowers/sdd/15a-logs/scripts/slack390all.mjs distributed/activation-recompute/`
Expected：`displays=7 min390=12`，七个式子的余量依次是 157、32、12、119、113、66、48px，没有 `LOW` 行。最窄的是张量并行加选择性重算那一组。一层的账是列表、不是式子（规划时第一版写成三行的 `aligned`，1280 下截掉 22px、390 下多出 432px）；$\sqrt n$ 分段的显存和 $k$ 换成 $k + 1$ 的变化各拆成两行（一行时多出 34、20px），HFU 的式子把 $\approx\frac43$ 放到第二行（一行时只余 8px）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/15a-logs/scripts/svgfit.mjs figure.viz-explorable distributed/activation-recompute/`
Expected：`[1280] distributed/activation-recompute/ texts=16 pageOverflow=0 svgWidth=704` 和 `[390] distributed/activation-recompute/ texts=16 pageOverflow=0 svgWidth=294`，下面没有别的行（别的设定下有没有字出框、压住，由 spec 查）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/15a-logs/scripts/sliderw.mjs distributed/activation-recompute/`
Expected：「序列长度 s」「张量并行 t」「序列并行」「选择性重算」「FlashAttention」五条，390 下都是 320px、480 下 410px、600 下 256px；601 下 385、387、395、382、359px，700 下 484、486、494、481、458px；800、900、1280、1600 下 210、212、220、207、184px；1024 下 198、200、208、195、172px。五条的名字高度都是 23px（一行）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/15a-logs/scripts/valw.mjs distributed/activation-recompute/`
Expected：五个滑块在两端的取值都在格子里、只占一行，「1024」32.8px、「32768」41px、「1」「8」8.2px、「关」「开」13.6px；601 和 1280 下取值列是默认的 4.5em（61px），390 下取值列跟着字走，每一项都是 `over=0 lines=1.7`。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/15a-logs/scripts/acwide.mjs distributed/activation-recompute/`
Expected：一个代码框，`"cw": 758`、`"sw": 758`（不滚动），`"wide": []`。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/15a-logs/scripts/inlinew.mjs distributed/activation-recompute/ coding/mlp-backprop/ inference/flash-attention/ distributed/zero-fsdp/ distributed/tensor-parallel/`
Expected：390 下展开全部答案，五页都是 `overflowing=0`（本页最宽的行内式子 293px，框 350px）。

量完按 PID 停掉预览，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 人工看一遍**

1280 和 390、亮色和暗色各看一遍：两根横条同一个比例尺，上面「什么都不开」、下面「当前设置」，从左往右是分数和 softmax（紫色）、attention 的线性部分（主色）、MLP（绿色）、LayerNorm 的输入（灰色）、两个 dropout 的 mask（淡灰），条的右边是合计。默认（$s = 2048$、$t = 8$、三个开关都关）合计是 2.87 GB 和 579 MB，读数是每层 579 MB、什么都不开的 20.2%、96 层 55.6 GB；开序列并行是 359 MB，再开选择性重算是 107 MB（3.73%，96 层 10.3 GB），只开选择性重算是 327 MB；单开 FlashAttention 和选择性重算一起开读数一样；$t$ 拖到 1 时序列并行开不开一样。把 $s$ 拖到 32768、$t$ 放回 1，上面那根条几乎全是分数和 softmax（515 GB，一层 529 GB），开 FlashAttention 以后每层 13.7 GB（2.59%，96 层 1.31 TB）。指着代码里挂了 key 的五行，图里对应的两段和读数行亮起来；指着一段（窄的段也指得到），两根条上的这一项描 2px 的高亮色、读数行有底色，别的图例变淡。390 下五个滑块各占一行，名字和取值都只占一行，两行图例不压住横轴的名字，合计和读数不出框。「推导」一节的式子在 390 下不滚动。mlp-backprop、zero-fsdp、tensor-parallel 指过来的三句各读一遍，flash-attention 的「相关」里有本页。

- [ ] **Step 14: 提交**

```bash
git add solutions/distributed/activation_recompute.py solutions/distributed/test_activation_recompute.py src/content/topics/distributed/activation-recompute.mdx tests/e2e/activation-recompute.spec.ts src/data/glossary.ts src/content/topics/coding/mlp-backprop.mdx src/content/topics/inference/flash-attention.mdx tests/e2e/flash-attention.spec.ts src/content/topics/distributed/zero-fsdp.mdx src/content/topics/distributed/tensor-parallel.mdx tests/e2e/tensor-parallel.spec.ts README.md
git commit -m "feat: activation-recompute topic, the fourth page of the distributed module, with the per-layer activation count as 2205.05198 v1 §4.1 writes it (16-bit activations and 1-byte dropout masks, sbh(34 + 5as/h) bytes a layer by eq. 1, 34sbh = 0.856 GB and 5as²b = 2.013 GB for GPT-3 175B at s = 2048 and b = 1 where 5as/h = 80), tensor parallelism keeping the 10sbh of the LayerNorm inputs, dropout masks and block inputs whole (eq. 2) and sequence parallelism cutting them too at the same communication volume as the paper says (eq. 4, 4 all-reduces becoming 4 all-gathers and 4 reduce-scatters), selective recomputation dropping 5as²b, 70% of GPT-3's activations at s = 2048 for 2.7% more FLOPs (65% and 1.6% for MT-NLG, §5) and with sequence parallelism 107 MB a layer at t = 8, 1/5.41 of tensor parallelism alone, FlashAttention not storing that segment either (the page's derivation from 2205.14135 §3.1 and appendix B.4, without its per-row statistics), full recomputation's 2sbh a layer and about 4/3 the FLOPs (HFU/MFU 1.332 for GPT-3, the page's derivation, where §6.2 expects 33%), Chen et al.'s segments (1604.06174 v2 eq. 1's O(n/k) + O(k), 2√n at k = √n, the best integer k the smallest with k(k + 1) ≥ n, which is √n rounded, the page's derivation, and §4.4's recursive k log_{k+1} n), the first pipeline stage holding L layers' worth under 1F1B and L(1 + (p − 1)/(pm)) interleaved (§4.2.3; 124 layers for table 3's GPT-3 run, 71.8, 44.5, 40.6, 13.3 and 6.24 GB beside 43.75 GB of model state a card, the page's arithmetic), MFU against HFU (the abstract's 54.2% against 42.1%, table 5's 51.4% and 52.8% at 175B), torch.utils.checkpoint on torch 2.12.0 and 2.15.0 (use_reentrant=False written out since leaving it out warns and runs the reentrant implementation, preserve_rng_state=True by default, early_stop, determinism_check, checkpoint_sequential's last segment not recomputed, save_on_cpu), and three 2026 papers only in follow-ups (2609.14306, 2610.13003, 2611.09614); a notation paragraph defining s, b, h, a, L, t, p, m, v, B, n and k and naming params-flops' d, H, N and T, zero-fsdp's N and Ψ and batch-size-noise-scale's B; ActMemExplorer in the figure section with a warning callout that it is a sketch, the figure-anchored compare question (252 MB, 579 MB, 20.2% and 55.6 GB at the default, 359 MB with sequence parallelism, 327 MB with selective recomputation, 107 MB, 3.73% and 10.3 GB with both, 515 GB of a 529 GB layer at s = 32768 and t = 1, 13.7 GB, 2.59% and 1.31 TB with FlashAttention, 1.71 GB and 164 GB at s = 32768 and t = 8 with both), and a PyTorch solution activation_bytes, segment_sizes, checkpointed and best_segments tested on table 2's six rows as exact fractions over four shapes and six degrees, the GPT-3 numbers and the calc answer, the saved tensors (only the segment inputs), forward hooks counting two forwards for every checkpointed block, five Adam steps in float64 bitwise equal to the plain run with and without dropout for 1, 2, 4 and 6 blocks a segment with the global RNG state unchanged and preserve_rng_state=False giving other gradients, the use_reentrant warning, save_on_cpu, every segment count for n = 1 to 400, torch's defaults read only through inspect, the guards on both sides, unchanged inputs and the figure twins equal to src/lib/act-memory.ts and its unit test's table at all 96 settings with the same guard messages (45 mutations killed on both Pythons), and E2E pinning the sliders' ends and the cited settings, the rows lighting their code lines, every segment pointable on both bars, the colours and lit strokes in both themes, no stray labels, every number in the answers and the prose and the window papers' places (32 E2E mutations killed); HFU registered in the glossary, mlp-backprop, zero-fsdp and tensor-parallel point here and list it as related, flash-attention lists it, the module page lists four pages and the home tile reads 4 topics and 23 questions, README lists the keys and the solution (Vitest 151 files / 1518, pytest 1483 on torch 2.12.0 and 2.15.0, 140 pages)"
```

---

## 依赖已有页面的原文

下面 40 条原文在本计划开始以前就在分支上（重放的基线 `606e8fa`），每条只用一次；另外 9 处「原文」锚在本计划前面的任务写的行上（Task 4 的 2 处：collectives-ddp 的 `related` 和它的 spec 的 `related` 断言，都是 Task 2 写的；Task 6 的 7 处：zero-fsdp 的 `related`（Task 2 在末尾加了 collectives-ddp 以后的字），tensor-parallel 的 `related`、「直觉」最后一句、spec 的 `related` 断言和首页卡片的三行，README 里 tensor-parallel 的 key 和 `distributed/tensor_parallel.py` 那一条，都是 Task 4 写的）。这 9 处由前面的任务保证，不在下面的清单里。

改到的已有页面（batch-size-noise-scale、zero-fsdp、rl-frameworks、mlp-backprop、flash-attention）都是 `reviewed: false`；`reviewed: true` 的页一个都不改。各条原文是谁写的（`git blame 606e8fa`，规划时只读地查过）：

- **zero-fsdp 第一版（`54fdc7a`）**：glossary 的 `DDP`、`FSDP` 两条（第 2、3 条），zero-fsdp 页里的第 8、13–18、20–24、31、40 条，zero-fsdp 的 spec 的两条（第 11、12 条）。第 19 条是 plan 3 终审（`e883282`）改的，第 7 条（`related`）是 14b 的 optimizer-memory（`524d527`）改的。
- **14c**：README 里 `NoiseScaleExplorer` 的 key（第 1 条，`065d260`）、联动 key 清单（第 9、32 条，`99334be` 最后改这一行）和手撕代码清单（第 10、33 条，`606e8fa` 最后改这一行）；batch-size-noise-scale 的 `related`、「梯度累积」一条的最后一句和 spec 的 `related` 断言（第 4、5、6 条，`9d2c1dc`、`065d260`）。
- **更早的计划**：glossary 的 `TP` 一条（第 25 条，`284bda3`，缩写表）和 `MFU` 一条的结尾（第 35 条，`305dffd`，params-flops）；rl-frameworks 的 `related`、spec 的三处（第 26、28–30 条，`059cff5`，10c）和第 42 行的一句（第 27 条，D158 的 `49ecf03`）；README 的 `AbsPosExplorer`（第 34 条，`cc6d76b`，13b）；mlp-backprop 的一句（第 36 条，`dc8dac9`）和 `related`（第 37 条，14a 的 `2a211a9`）；flash-attention 的 `related` 和 spec 的 `related` 断言（第 38、39 条，8d 的 `a329758`）。

规划结束时用只读的 `git show 606e8fa:<文件>` 在真仓库上逐条跑过，40 条都打印 `1`。开始前在本分支上再跑一遍，每行都应该打印 `1`；有不是 `1` 的，按那一条的「找不到时」处理，处理完在那个任务的提交说明里不用另写。

1. Task 1，`README.md`，图组件清单里 `NoiseScaleExplorer` 那一条的最后一句（以 `crit` 的联动 key 结尾）：后面插 `CollectivesExplorer` 一条。找不到时：这一条被别的计划改过：在同一个清单里找到 `NoiseScaleExplorer` 那一条，把「改成」里新加的一条接在它后面，别的条目不动；找不到 `NoiseScaleExplorer` 时停下来问控制方。
2. Task 2，`src/data/glossary.ts`，`DDP` 一条：`topic` 改成 `collectives-ddp`，前面加 `DP` 一条。找不到时：`desc` 被改写了：找到 `term: 'DDP'` 那一条，只把它的 `topic: 'zero-fsdp'` 换成 `topic: 'collectives-ddp'`，`desc` 不动，再把「改成」里的 `DP` 一条插在它前面；找不到这一条时停下来问控制方。
3. Task 2，`src/data/glossary.ts`，`FSDP` 一条的 `desc` 和结尾：后面登记 `NCCL`。找不到时：找到 `term: 'FSDP'` 那一条，把「改成」里的 `NCCL` 一条接在它的 `},` 后面；已经有 `term: 'NCCL'` 时只把它的 `topic` 改成 `collectives-ddp`。
4. Task 2，`src/content/topics/optimization/batch-size-noise-scale.mdx`，`related` 的末尾加 `collectives-ddp`（共 4 个）。找不到时：这一行变了：在现有的列表末尾加上 `collectives-ddp`，别的不动；加完超过 8 个时停下来问控制方。
5. Task 2，同一页 `bsz-change` 那道题「梯度累积」一条的最后一句（「单卡上累积出来的大 batch 不比小 batch 快（本页的读法）。」）：后面接一句指向 collectives-ddp。找不到时：这句被改写了：把「改成」里新加的一句接在「梯度累积」这一条的末尾；找不到这一条时停下来问控制方。Task 2 的 spec 钉着新加的那一句。
6. Task 2，`tests/e2e/batch-size-noise-scale.spec.ts`，最后一个测试里 `related` 的断言。找不到时：照 batch-size-noise-scale 的 MDX 现在的 `related` 写断言（顺序和 MDX 一样）。
7. Task 2，`src/content/topics/distributed/zero-fsdp.mdx`，`related` 的末尾加 `collectives-ddp`（共 6 个；Task 6 再加 `activation-recompute`，共 7 个）。找不到时：同第 4 条。Task 6 的「原文」是加完以后的这一行。
8. Task 2，同一页 `zero-ring-reduce-scatter` 答案的最后一段（「代价是延迟」）的最后一句：后面接一句指向 collectives-ddp。找不到时：把「改成」里新加的一句接在这道题答案最后一段的末尾；找不到这道题时停下来问控制方。Task 2 的 spec 钉着新加的那一句。
9. Task 2，`README.md`，「联动高亮」那一条里 nope-interleaved 的 key 的最后一段（「各对 `target_weight` 和 `llama4_scale` 的 return）；」）：后面插 collectives-ddp 的 key（在 zero-fsdp 的 key 前面）。找不到时：在同一个清单里找到 zero-fsdp 的 key，把新的一段插在它前面，别的不动。
10. Task 2，`README.md`，手撕代码清单里 `distributed/zero_fsdp.py` 那一条（前面是上一条的「）、」）：前面插 `distributed/collectives.py`。找不到时：在同一个清单里找到 `zero_fsdp.py` 那一条，照「改成」把新条目插在它前面，别的不动。
11. Task 3，`tests/e2e/zero-fsdp.spec.ts`，开头的 import：加 `type Locator`。找不到时：在开头从 `@playwright/test` 导入的那一行里加上 `type Locator`，别的不动。
12. Task 3，同一个 spec 的最后一个测试（`the figures fit the viewport`）：后面接 4 个新测试。找不到时：把 4 个新测试接在文件末尾（前面空一行）。
13. Task 3，`src/content/topics/distributed/zero-fsdp.mdx`，`keyPoints` 的第 2 条的开头：补上「不累积梯度」的条件。找不到时：这一条被改写了：在 `keyPoints` 里找讲 ZeRO-1、ZeRO-2 通信量的那一条，把「改成」里加的条件加在「每步通信量」的说法旁边；找不到时停下来问控制方。Task 3 的 spec 钉着新的说法。
14. Task 3，同一页 `zero-comm-volume` 的题干和答案（从 `q:` 一行到「梯度累积」一段为止）：整段换成对照「图示」的对比题。找不到时：这道题被改写了：停下来问控制方，不要凭印象合并（Task 3 的 spec 钉着新题干的开头和答案里的每一组数）。
15. Task 3，同一页 `zero-fsdp2-vs-fsdp1` 的「好处」一段（TorchTitan 的 7% 和 1.5%）：写明出处、没写的设置和各自的原因。找不到时：在这道题里找「TorchTitan」那一句，换成「改成」的两句；找不到时停下来问控制方。
16. Task 3，同一道题的最后一段（`reshard_after_forward`）：换成「改成」的三段（版本和默认值、冻结的参数、追问）。找不到时：在这道题里找 `reshard_after_forward` 那一段，整段换掉；找不到时停下来问控制方（追问里的三篇 2026 年的论文 Task 3 的 spec 钉着位置和次序）。
17. Task 3，同一页 `zero-what-remains` 第 3 条里讲 ZeRO-R 的一句：写明版本和切的是哪些卡。找不到时：在这一条里找「ZeRO-R」，把那一句换成「改成」的一句；找不到时停下来问控制方。
18. Task 3，同一页 `zero-choose-70b` 里 ZeRO++ 那一条：写明是跨节点、相对 ZeRO-3、靠什么。找不到时：在这道题里找「ZeRO++」那一条，整条换掉；找不到时停下来问控制方。
19. Task 3，同一页 `zero-ring-reduce-scatter` 的「为什么带宽最优」一段里「至少要发」那半句：换掉「至少」。找不到时：在这一段里找「至少」，照「改成」换掉；找不到「至少」就不改（Step 5 的用词检查不报就行）。
20. Task 3，同一页 `papers` 的最后一条（TorchTitan，2410.06511）：后面加三篇 2026 年的论文。找不到时：把三条加在 `papers` 的末尾，已经有的不重复加。
21. Task 3，同一页 frontmatter 的 `updated: 2026-12-15`：换成实施当天。找不到时：把 `updated:` 那一行换成实施当天。
22. Task 3，同一页「推导」一节的第一段的开头（「**每参数的字节数。** 混合精度训练里」）：前面加「记号」一段。找不到时：把「记号」一段加在「推导」一节标题下的第一段前面（前后各空一行）。
23. Task 3，同一页「推导」里「**每步通信量**（每张卡）。」：加上不累积梯度的条件。找不到时：在「推导」里找「每步通信量」的小标题，照「改成」加上条件。
24. Task 3，同一页「FSDP 的实现细节」里「限流」一条：写明论文的节和 `torch` 的版本。找不到时：在这一节里找「限流」那一条，整条换成「改成」；找不到时停下来问控制方。
25. Task 4，`src/data/glossary.ts`，`TP` 一条（单行的写法）：改成多行、加 `topic: 'tensor-parallel'`，后面接 `SP` 一条。找不到时：找到 `term: 'TP'` 那一条，只给它加上 `topic: 'tensor-parallel'`（`desc` 不动），再把「改成」里的 `SP` 一条接在它后面；已经有 `term: 'SP'` 时只改它的 `topic`。
26. Task 4，`src/content/topics/rl-gym/rl-frameworks.mdx`，`related` 的末尾加 `tensor-parallel`（共 5 个）。找不到时：同第 4 条。
27. Task 4，同一页第 42 行「为什么实际更慢。」一条的最后一句（「文档说 235B 时网络远没有跑满……」）：后面接一句指向 tensor-parallel。找不到时：把「改成」里新加的一句接在「为什么实际更慢。」这一条的末尾；找不到这一条时停下来问控制方。Task 4 的 spec 钉着新加的那一句。
28. Task 4，`tests/e2e/rl-frameworks.spec.ts`，测试名里「five pages point here, four list it as related」：各加一（six、five）。找不到时：在这个 spec 里找讲指过来的页的那个测试，测试名照现在的页数各加一。
29. Task 4，同一个 spec 里排过序的 `related` 断言：加上 `tensor-parallel`。找不到时：照 rl-frameworks 的 MDX 现在的 `related` 排好序写断言。
30. Task 4，同一个 spec 的 `const back = [...]`：加上 `distributed/tensor-parallel/`。找不到时：在指过来、也列为相关的页的列表末尾加上它。
31. Task 4，`src/content/topics/distributed/zero-fsdp.mdx`，`zero-choose-70b` 的「**TP + FSDP**」一条（第 74 行）的最后一句：后面接一句指向 tensor-parallel，`related` 不动。找不到时：把「改成」里新加的一句接在「TP + FSDP」这一条的末尾；找不到这一条时停下来问控制方。Task 4 的 spec 钉着新加的那一句。
32. Task 4，`README.md`，「联动高亮」里 zero-fsdp 的 key 的那一段：后面插 tensor-parallel 的 key。找不到时：在同一个清单里找到 zero-fsdp 的 key，把新的一段接在它后面。
33. Task 4，`README.md`，手撕代码清单里 `distributed/zero_fsdp.py` 那一条（连同后面的「、」）：后面插 `distributed/tensor_parallel.py`。找不到时：在同一个清单里找到 `zero_fsdp.py` 那一条，把新条目接在它后面。
34. Task 5，`README.md`，图组件清单里 `AbsPosExplorer` 那一条的开头：前面插 `ActMemExplorer`（Task 1 的 `CollectivesExplorer` 在它前面）。找不到时：在同一个清单里找到 `CollectivesExplorer` 那一条，把新条目接在它后面。
35. Task 6，`src/data/glossary.ts`，`MFU` 一条的结尾（`desc` 以「PaLM 提出。」结尾、`topic: 'params-flops'`）：后面登记 `HFU`。找不到时：找到 `term: 'MFU'` 那一条，把「改成」里的 `HFU` 一条接在它的 `},` 后面；已经有 `term: 'HFU'` 时只改它的 `topic`。
36. Task 6，`src/content/topics/coding/mlp-backprop.mdx`，`mlp-autodiff-modes` 讲显存代价的一段（第 119 行）的最后一句：后面接一句指向 activation-recompute。找不到时：在这道题里找「activation checkpointing」那一句，把「改成」里新加的一句接在它后面；找不到时停下来问控制方。Task 6 的 spec 钉着新加的那一句。
37. Task 6，同一页的 `related`：末尾加 `activation-recompute`（共 3 个）。找不到时：同第 4 条。
38. Task 6，`src/content/topics/inference/flash-attention.mdx`，逐行列出的 `related` 的最后一项（`  - activation-fp8-fp4`，下一行是 `papers:`）：后面加 `  - activation-recompute`。找不到时：在 `related:` 下逐行列出的最后一项后面加一行。
39. Task 6，`tests/e2e/flash-attention.spec.ts`，第 188–189 行钉 `related` 的两行：个数从 3 改成 4，本页单独钉一行。找不到时：照 flash-attention 的 MDX 现在的 `related` 写断言，activation-recompute 的链接以 `distributed/activation-recompute/` 结尾。
40. Task 6，`src/content/topics/distributed/zero-fsdp.mdx`，`zero-what-remains` 第 1 条（激活值）的最后一句（「减小 micro-batch 用梯度累积补回来。」，Task 3 不改这一句）：后面接一句指向 activation-recompute。找不到时：把「改成」里新加的一句接在第 1 条的末尾；找不到这一条时停下来问控制方。Task 6 的 spec 钉着新加的那一句。

检查命令（在仓库根目录跑，每行都应该打印 `1`，顺序和上面的编号一样）：

```bash
command grep -cF '联动 key：`steps`、`samples`、`lin`、`sqrt`（各是一条线和它上面的点、一行读数）、`crit`（左边的圈、右边的竖线和第三行读数）。' README.md
python3 -c 'print(open("src/data/glossary.ts", encoding="utf-8").read().count("    {\n      term: \x27DDP\x27,\n      full: \x27Distributed Data Parallel\x27,\n      zh: \x27分布式数据并行\x27,\n      desc: \x27每张卡一份完整模型、各算一部分数据，反向时 all-reduce 梯度，让各卡的参数保持一致。\x27,\n      topic: \x27zero-fsdp\x27,\n    },\n"))'
python3 -c 'print(open("src/data/glossary.ts", encoding="utf-8").read().count("      desc: \x27PyTorch 对 ZeRO-3 思路的实现：参数、梯度、优化器状态都分片，每层用前 all-gather，反向后 reduce-scatter 梯度。\x27,\n      topic: \x27zero-fsdp\x27,\n    },\n"))'
command grep -cxF 'related: [lr-schedules, adamw-weight-decay, hyperparameter-transfer]' src/content/topics/optimization/batch-size-noise-scale.mdx
command grep -cF '单卡上累积出来的大 batch 不比小 batch 快（本页的读法）。' src/content/topics/optimization/batch-size-noise-scale.mdx
python3 -c 'print(open("tests/e2e/batch-size-noise-scale.spec.ts", encoding="utf-8").read().count("  expect(related).toEqual([\x27lr-schedules\x27, \x27adamw-weight-decay\x27, \x27hyperparameter-transfer\x27]);\n"))'
command grep -cxF 'related: [ppo-dpo-grpo, mlp-backprop, rl-frameworks, lora, optimizer-memory]' src/content/topics/distributed/zero-fsdp.mdx
command grep -cF '树形或分层的算法更好，通信库会按消息大小和拓扑自动选。' src/content/topics/distributed/zero-fsdp.mdx
command grep -cF '各对 `target_weight` 和 `llama4_scale` 的 return）；' README.md
command grep -cF '）、`distributed/zero_fsdp.py`（用 NumPy 模拟多卡的 ring reduce-scatter / all-gather）' README.md
python3 -c 'print(open("tests/e2e/zero-fsdp.spec.ts", encoding="utf-8").read().count("import { expect, test, type Page } from \x27@playwright/test\x27;"))'
python3 -c 'print(open("tests/e2e/zero-fsdp.spec.ts", encoding="utf-8").read().count("test(\x27the figures fit the viewport\x27, async ({ page }) => {\n  await page.goto(URL);\n  await expectFiguresFit(page);\n});"))'
command grep -cF '  - ZeRO-1 切优化器状态，ZeRO-2 再切梯度，每步通信量都和 DDP 一样是 $2\Psi$' src/content/topics/distributed/zero-fsdp.mdx
python3 -c 'print(open("src/content/topics/distributed/zero-fsdp.mdx", encoding="utf-8").read().count("    q: 为什么 ZeRO-1 / ZeRO-2 的通信量和 DDP 一样，而 ZeRO-3 是它的 1.5 倍？\n    a: |\n      按 ZeRO 论文的口径，每张卡每步收发的数据量用 $\\Psi$（参数个数）衡量，忽略 $(N-1)/N$：\n\n      - **DDP**：ring all-reduce 梯度 = reduce-scatter（$\\Psi$）+ all-gather（$\\Psi$）= $2\\Psi$。\n      - **ZeRO-1 / ZeRO-2**：把 all-reduce 拆开用。先 reduce-scatter 梯度（$\\Psi$），每张卡只拿到自己负责的那一片梯度的和；用它更新自己那一片参数；再 all-gather 更新后的参数（$\\Psi$）。合计还是 $2\\Psi$，只是把「先汇总、再更新」变成了「各自更新一片、再汇总参数」。ZeRO-2 让完整梯度一算完就 reduce-scatter 掉，所以不需要额外通信就省了梯度显存。\n      - **ZeRO-3**：参数平时也是分片的。forward 每层用前 all-gather 一次（$\\Psi$），backward 每层用前再 all-gather 一次（$\\Psi$），梯度 reduce-scatter（$\\Psi$），合计 $3\\Psi$。更新完不用再 all-gather 参数，下一次 forward 自然会拼，所以是 $3\\Psi$ 而不是 $4\\Psi$。\n\n      追问：通信量是 1.5 倍，不代表时间是 1.5 倍。FSDP 会预取下一层的参数，和当前层的计算重叠；每卡算力足够、batch 足够大时，多出来的通信基本能被盖住。\n\n      **梯度累积**：DDP 和 ZeRO-1 可以在本地累积完整梯度，每个 optimizer step 只通信一次；ZeRO-2 每个 micro-batch 都要 reduce-scatter，ZeRO-3 每个 micro-batch 还要 all-gather 参数。所以累积 $A$ 个 micro-batch 时，每个 optimizer step 的通信量是：DDP / ZeRO-1 仍为 $2\\Psi$，ZeRO-2 约 $(A+1)\\Psi$，ZeRO-3 约 $3A\\Psi$。"))'
command grep -cF 'TorchTitan 报告，在 Llama 2 7B 上 FSDP2 的显存平均比 FSDP1 低约 7%，吞吐平均高约 1.5%。原因之一是 FSDP2 不用 `record_stream`，显存释放是确定的；按参数切分也让 sharded state dict 不需要通信。' src/content/topics/distributed/zero-fsdp.mdx
command grep -cF '      相关参数：`reshard_after_forward=True` 时 forward 后立刻释放完整参数，backward 再 all-gather 一次（ZeRO-3 的做法）；`False` 时一直保留到 backward，省一次 all-gather、多占显存；整数 k：forward 后把参数重新切到 k 张卡的小组（如节点内 8 卡），backward 的 all-gather 只在组内做，显存介于 True 和 False 之间。' src/content/topics/distributed/zero-fsdp.mdx
command grep -cF 'ZeRO 论文里的 ZeRO-R 专门处理激活值分片、固定大小的缓冲和碎片整理。' src/content/topics/distributed/zero-fsdp.mdx
command grep -cF '      - 也可以用 ZeRO++ 这类方法压缩通信（论文报告通信量降到 ZeRO 的 1/4）。' src/content/topics/distributed/zero-fsdp.mdx
command grep -cF '所以每张卡至少要发 $\frac{N-1}{N}\Psi$；' src/content/topics/distributed/zero-fsdp.mdx
command grep -cF '  - { title: "TorchTitan: One-stop PyTorch native solution for production ready LLM pre-training", arxiv: "2410.06511", year: 2024 }' src/content/topics/distributed/zero-fsdp.mdx
command grep -cF 'updated: 2026-12-15' src/content/topics/distributed/zero-fsdp.mdx
command grep -cF '**每参数的字节数。** 混合精度训练里' src/content/topics/distributed/zero-fsdp.mdx
command grep -cF '**每步通信量**（每张卡）。' src/content/topics/distributed/zero-fsdp.mdx
command grep -cF -e '- **限流**：FSDP 有一个 rate limiter，限制同时在途的 all-gather 个数，FSDP1 的 `limit_all_gathers` 让 CPU 最多领先两个 all-gather，保证缓存分配器能跨 stream 复用显存块，避免 cudaMalloc retry；FSDP2 不用 `record_stream`，不再需要它。' src/content/topics/distributed/zero-fsdp.mdx
python3 -c 'print(open("src/data/glossary.ts", encoding="utf-8").read().count("    { term: \x27TP\x27, full: \x27Tensor Parallelism\x27, zh: \x27张量并行\x27, desc: \x27把一层内的权重矩阵切分到多张卡上并行计算。\x27 },\n"))'
command grep -cF 'related: [async-rollout, zero-fsdp, speculative-decoding, pd-disaggregation]' src/content/topics/rl-gym/rl-frameworks.mdx
command grep -cF '文档说 235B 时网络远没有跑满，大部分时间花在推理端把一批批权重装进 vLLM。' src/content/topics/rl-gym/rl-frameworks.mdx
python3 -c 'print(open("tests/e2e/rl-frameworks.spec.ts", encoding="utf-8").read().count("test(\x27five pages point here, four list it as related, and rl-frameworks closes the ten pages of rl-gym\x27"))'
python3 -c 'print(open("tests/e2e/rl-frameworks.spec.ts", encoding="utf-8").read().count("expect(related.sort()).toEqual([\x27async-rollout\x27, \x27pd-disaggregation\x27, \x27speculative-decoding\x27, \x27zero-fsdp\x27]);"))'
python3 -c 'print(open("tests/e2e/rl-frameworks.spec.ts", encoding="utf-8").read().count("const back = [\x27rl-gym/async-rollout/\x27, \x27distributed/zero-fsdp/\x27, \x27inference/speculative-decoding/\x27, \x27inference/pd-disaggregation/\x27];"))'
command grep -cF '这是 70B 级别常见的组合；再大就加流水线并行。' src/content/topics/distributed/zero-fsdp.mdx
command grep -cF 'zero-fsdp 的 `param`、`grad`、`optim`（三种模型状态）和 `ag`、`rs`（all-gather、reduce-scatter）；' README.md
command grep -cF '`distributed/zero_fsdp.py`（用 NumPy 模拟多卡的 ring reduce-scatter / all-gather）、' README.md
command grep -cF '  - `AbsPosExplorer`（absolute-position 的 Explorable，' README.md
python3 -c 'print(open("src/data/glossary.ts", encoding="utf-8").read().count("PaLM 提出。\x27,\n      topic: \x27params-flops\x27,\n    },\n"))'
command grep -cF 'activation checkpointing 只存一部分，反传时重算，用计算换显存。' src/content/topics/coding/mlp-backprop.mdx
command grep -cF 'related: [zero-fsdp, sgd-momentum-adam]' src/content/topics/coding/mlp-backprop.mdx
python3 -c 'print(open("src/content/topics/inference/flash-attention.mdx", encoding="utf-8").read().count("  - activation-fp8-fp4\npapers:"))'
python3 -c 'print(open("tests/e2e/flash-attention.spec.ts", encoding="utf-8").read().count("  await expect(page.locator(\x27#related a\x27)).toHaveCount(3);\n  for (const other of [\x27prefill-decode\x27, \x27paged-attention\x27, \x27activation-fp8-fp4\x27]) await expect(page.locator(`#related a[href$=\"inference/${other}/\"]`), other).toHaveCount(1);\n"))'
command grep -cF '减小 micro-batch 用梯度累积补回来。' src/content/topics/distributed/zero-fsdp.mdx
```

## Self-review

- **brief 的覆盖：** 四个知识点（collectives-ddp、zero-fsdp、tensor-parallel、activation-recompute），order 1、2、3、4；新题 6 + 6 + 5 = 17 道，zero-fsdp 的 6 道 id 和类型不变；题目 id 前缀 `coll-`、`tp-`、`actmem-`（规划时查过没人用）。每页一道对比题，对着本页的图或表（zero-fsdp 的对着它已有的 `ZeroShards` 和 `FsdpStepper`）。两张 Explorable（`CollectivesExplorer`、`ActMemExplorer`）的数都在 `src/lib/` 里精确算出，CollectivesExplorer 的常数是示意、图注和提示框写明；tensor-parallel 的图是 `Compare` 表（三行四列，1280 下 `cw` 760px、`nat` 709px，余量 51px）。三个解法都必做、都有手撕题，NumPy 和 CPU 上的 `torch`，测试不建进程组、不开 socket，`torch.utils.checkpoint` 都写 `use_reentrant=False`，和 `torch` 比较都是 float64、`rtol=0` 加明确的 `atol`（理由和实测误差写在注释里）；`zero_fsdp.py` 和它的测试不动。三个文件名在两种 Python 上都不和标准库或已装的模块重名。2026 年 6 月以后的 12 篇只在「**追问」段落里，每句都有「摘要说」。没有链接 hardware、pipeline-parallel、context-parallel、expert-parallel、parallelism-planning。记号、`related`（都不超过 8 个、都是双向的）、指针、[记忆] 的条目和最需要核对的事实见「15a 决定」。
- **14c 审核的教训：** 逐条对过（Design decision 8）：挨得近的三条线的热区剪到和邻居的中点，每个设定下每条线自己的热区占比在规划时量过（最低 0.900），E2E 逐条去指；热区的 CSS 两半都写，E2E 在两种主题下查点亮时 `stroke` 是 `none`；「成正比」每一份都带条件；「记号」定义每个符号，跨页撞车的点名；对比题答案里的每一组数都钉；等价的两种写法比完所有步（重算比 5 步 Adam，张量并行比前向、反向和拼起来的权重梯度）；每个守卫分支都有测试走到；删一段时写明前面的空行（tensor-parallel 的 spec 删首页卡片的三行时前面一行是断言，没有空行要删）。
- **变异检查：** Task 1 的 38 条（Vitest，`collectives.ts`）、Task 5 的 52 条（Vitest，`act-memory.ts`）；Task 2 的 57 条、Task 4 的 87 条、Task 6 的 45 条（pytest，两种 Python 上失败的个数一样）；E2E 的 Task 2 25 条、Task 3 25 条、Task 4 24 条、Task 6 32 条。规划时每一条都单独跑过（E2E 的先 `npm run build` 再跑本页的 spec），都失败，失败的个数写在清单里；`related` 改成单向的构建就失败，不放进 E2E 清单。Task 3 不改解法，没有 pytest 的变异。
- **没有占位：** 每一步的代码、命令和预期输出都写全了；三个新页面、三个解法和它们的测试、两个组件、两个库文件和单元测试、四个 spec 的新文件和改动、两段 CSS 都是演练树上的文件原样贴进来的。
- **名字一致：** Task 1、5 的 Interfaces 里的函数名、`data-v`、联动 key 和 Task 2、6 的 spec、页面、`@hl` 一致（演练时每个任务的 E2E 都过了）；两个 Python 孪生的读数和守卫和 TypeScript 的逐个相同（单元测试和 pytest 钉的是同一组数、同一句报错）。Task 4 的 `col`、`comm` 在表头、表格和代码里一致。
- **演练时改过的地方（都已经在上面的文字里）：** CollectivesExplorer 反向结束以后的那一截原来填 `--warn`（就是 `--link-hl`），改成正文色；对数轴的刻度从「100 µs」「100 ms」改成「0.1 ms」「0.1 s」（390 下出框）；`collectives.py` 的 AnnotatedCode 在 1280 下多出 376px，docstring 拆行、`ranks` 的注释放到上一行、分层的守卫挪进 `_check_nodes`、两个推导式在 `for` 前断行；collectives-ddp 的 spec 加查反向结束以后的那一截点亮时是 1.5px（E2E 变异第 19 条原来没有失败，全局的点亮规则会描 2.5px）；collectives-ddp 只写了名字的 Horovod 补了 id（Tensor Fusion 那一句，1802.05799 v3 §7）；tensor-parallel 的 spec 原来钉整张模块列表和首页卡片，改成 `ids.slice(0, 3)`，首页卡片在 Task 6 移到 activation-recompute 的 spec；Task 6 的 Step 10 加跑 `glossary.spec.ts` 和 `clamp.spec.ts`（新的缩写和新的手撕题）；T3 的 E2E 变异清单里两条（`use_orig_params` 和三篇的顺序）改成能逐字替换的写法。第一版没有量宽度的两页在演练时改过：tensor-parallel 的表去掉「每卡每层的通信量」一列（挪进图注）、通信写成一层合起来的次数、激活的分数写成 `\tfrac`（余量从 −212px 到 51px），反向的四个式子各占一行，三个 docstring 拆成两行、$dZ$ 的守卫挪进 region 外的 `_check_dz`（多了一条变异，共 87 条），答案里 `tp_mlp` 的两次切分各占一行，spec 在手机上先指 `col` 的一行再指 `comm` 的（第二下点同一组会熄掉）；activation-recompute 一层的账从三行的 `aligned` 改成列表，$\sqrt n$ 分段的两个式子和 HFU 的式子各拆成两行，keyPoint 里过长的行内代码拆开（390 下页面原来宽出 23px）。
- **重放：** 计划写完以后，在真仓库 `main`（`606e8fa`）的一份新克隆（`/private/tmp/p15a-replay`，分支 `plan-15a-distributed`，`node_modules` 从主仓库 `cp -cR`，没有 `.astro`）上只按本计划的文字逐个任务重放（`.superpowers/sdd/15a-logs/scripts/replay.py`）：开始前在 `606e8fa` 的 `git archive` 上跑开头的检查，打印 `ready for plan 15a`，末尾 40 条原文的检查命令都打印 `1`；6 个任务都干净地提交（Task 1 到 6 依次是 `472b900`、`3e60857`、`abc3c85`、`84c6d29`、`52032ba`、`9ca700f`），每个任务的「原文」都正好用上一次、没有剩下的、没有认不出的文件块，6 个任务的树和提交说明都和演练树的提交（`74f12f4`、`709f4e0`、`bb67796`、`1c7430d`、`ef67959`、`654e458`）一样。每个任务以后的检查（E2E 以外）在重放树上跑过、和「预期的数字」一致：typecheck 都是 0；Vitest 150/1506、150/1506、150/1506、150/1506、151/1518、151/1518；pytest 1352、1424、1424、1463、1463、1483（两种 Python 一样）；137、138、138、139、139、140 页；题库 640、646、646、652、652、657；卡片 分布式训练 / Infra 1 · 6、2 · 12、2 · 12、3 · 18、3 · 18、4 · 23，手撕代码 112 · 94、113 · 95、113 · 95、114 · 96、114 · 96、115 · 97，优化器与训练动态一直是 9 · 49。E2E 每个任务都在演练树的同一棵树上跑过（1856、1870、1878、1888、1888、1902 passed，skipped 都是 12）；重放树上 Task 6 以后的 E2E 全量是 `1902 passed`、`12 skipped`（7.3 分钟），六个任务的措辞 `command grep`、`@step` 的全角冒号和 `colons.py` 都没有输出，四页的论文 id 核对都是 `[] []`、2026 年 6 月以后的 id 只在答案里，缩写的核对在四个新页和改到的四个已有页面上都是 `[]`。重放完以后 Task 4 补了一步缩写的核对（tensor-parallel 和 rl-frameworks，在重放树的 Task 4 上跑过，两页都是 `[]`），只改了步骤的文字、不改文件。重放的提交存成 `15a-logs/bundles/replay.bundle`（`606e8fa..plan-15a-distributed`），演练的存成 `15a-logs/bundles/plan-15a.bundle`。
