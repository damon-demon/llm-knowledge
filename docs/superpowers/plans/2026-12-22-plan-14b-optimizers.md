# Plan 14b：优化器与训练动态（二）Muon 与 MuonClip，Shampoo 与 Adafactor，优化器状态与显存 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 第二阶段第 9 批 `optimization`（「优化器与训练动态」，D249）三份计划（14a、14b、14c，D251）的第二份。14b 写这个模块的 order 4–6：order 4 的 Muon 与 MuonClip（Newton–Schulz 迭代怎样把更新的奇异值推到 1、三次和五次的系数、Muon 一步的动量和学习率的两种调整、哪些参数用 Muon、Kimi K2 的 QK-Clip），order 5 的 Shampoo 与 Adafactor（Kronecker 因子的预条件和 $-1/4$ 次幂、`SOAP` 在 Shampoo 的特征基里跑 Adam、Adafactor 只存每行、每列的二阶矩），order 6 的优化器状态与显存（混合精度的 AdamW 每个参数 16 字节、换优化器、8-bit 的按块量化、GaLore 的低秩状态、要不要 FP32 的主参数）。新题 16 道（前沿文件 `.superpowers/sdd/phase2-batch9-optimization-frontier.md` 的 A4–A6 和 D 节表格的第 4–6 行）。已有页面只加指向和 `related`。

本计划不登记新缩写。做完以后 optimization 模块有 6 个知识点、32 道题，首页「优化器与训练动态」的卡片从「3 个知识点 · 16 题」变成「6 个知识点 · 32 题」，「手撕代码」从「106 个知识点 · 91 题」变成「109 个知识点 · 92 题」（三页都有「手撕」一节，只有 muon 有手撕题）。约定见 `.superpowers/sdd/batch1-conventions.md`；本计划的决定追加在那里的「14b 决定」一节（规划时已经先写好了一版，执行时按实际情况更新）。本计划写成后放在 `docs/superpowers/plans/2026-12-22-plan-14b-optimizers.md`。

| 知识点 | order | 图 | 手撕 | 题数 |
|---|---|---|---|---|
| `muon`（Muon 与 MuonClip：Newton–Schulz 正交化） | 4 | Explorable（`NewtonSchulzExplorer`）：16 个奇异值从 $10^{-3}$ 到 1 的矩阵，除以 Frobenius 范数以后，一步的多项式 $p(\sigma)$（左）和走 $k$ 步以后的 16 个奇异值（右，对数轴，精确的正交化是 1 处的点线）；滑块「方法」（三次、五次）和「步数 k」（0 到 10） | 必做，NumPy + CPU 上的 `torch`：`muon.py`（`newton_schulz`、`muon_step`；测试对 `torch` 2.12.0、2.15.0 的 `torch.optim.Muon`；region 外是图的孪生） | 6 |
| `shampoo-soap`（Shampoo 与 Adafactor：Kronecker 预条件与分解的二阶矩） | 5 | Compare：AdamW、Adafactor、Shampoo、`SOAP`、Muon 五行，「二阶矩怎样存」「4096 × 4096 的状态」「额外的计算」三列 | 可选，NumPy，没有手撕题：`shampoo.py`（`mat_power`、`shampoo_step`、`adafactor_step`、`soap_step`；测试对 `torch.optim.Adafactor`，Shampoo 和 `SOAP` 按论文的式子和性质） | 5 |
| `optimizer-memory`（优化器状态与显存：8-bit 优化器、GaLore 与主参数） | 6 | Explorable（`OptMemoryExplorer`）：六种优化器（AdamW、8-bit AdamW、GaLore、Lion / Muon、Adafactor、SGD）每个参数的字节，按 BF16 的参数和梯度、FP32 的主参数、$m$、$v$、缩放和投影矩阵堆成横条；滑块「主参数」（FP32、不存）和「GaLore 的 r」（128 到 2048） | 可选，NumPy，没有手撕题：`optimizer_memory.py`（`blockwise_quantize`、`dequantize`、`bf16_round`、`galore_state`；测试对 `torch` 的 float32 到 bfloat16 的转换；region 外是图的孪生） | 5 |

**Architecture:**
- **一共 5 个任务：Task 1、4 是两张图，Task 2、3、5 是三页。** muon 的图在 Task 1、页面在 Task 2；shampoo-soap 的图是页面里的 `Compare` 表，没有单独的图任务（Task 3）；optimizer-memory 的图在 Task 4、页面在 Task 5。图的任务写库、组件、单元测试和 CSS，页面任务写解法、pytest、页面、spec 和指针。三页按 order 建，任何时候都没有指向还没建的页面的句子：指向一页的句子在那一页建好的任务里加（Task 2 加 lion-sign-descent、adamw-weight-decay、lora、deltanet-family 指向 muon 的四句，Task 3 加 muon、lion-sign-descent 指向 shampoo-soap 的两句，Task 5 加 shampoo-soap、zero-fsdp、qlora 指向 optimizer-memory 的三句）。
- 图的数和几何放在 `src/lib/`（`newton-schulz.ts`、`opt-memory.ts`），是纯函数，用 Vitest 测；`opt-memory.ts` 只读 `src/lib/zero.ts` 的 `BYTES_PER_PARAM`（不改它的导出）。组件用 `renderToStaticMarkup` 测：画图部分是命名导出的 `NewtonSchulzPlot`、`OptMemoryPlot`，滑块的参数导出成 `NS_PARAMS`、`OM_PARAMS`。
  - 每张图在 `solutions/optimization/` 里有一个 Python 孪生（`muon.py`、`optimizer_memory.py` 里的 `figure_readouts`），图里的读数逐个对上，守卫也对等（TypeScript 拒绝的坏值，Python 一样拒绝，报一样的话，数字照 TypeScript 的 `String(x)` 打印）。三个解法各自独立，不互相导入，`_num`、`_js` 各抄一份；测试按 pytest 默认的 prepend 导入，`pytest.ini` 不用改。
- **图里的数都是确定的。** Newton–Schulz 的图是固定的多项式按固定的步数复合，16 个奇异值是固定的等比数列；显存的图是按设定精确算出的字节（都是 2 的幂的分数）。两张图的玩具设定在图下的说明和提示框里写「示意」，不冒充测出来的结果。读数在每个滑块设定上都离进位的中点远（单元测试和 pytest 各查一次）。
- **页数：** 131 → 132（Task 2）→ 133（Task 3）→ 134（Task 5），Task 1、4 不加页。模块页、首页、`samples.spec.ts`、`smoke.spec.ts` 都按 `src/content` 自动算；首页卡片的数由最新的一页的 spec 钉（Task 2 从 lion-sign-descent 的 spec 拿过来，Task 3、5 依次交给 shampoo-soap、optimizer-memory 的 spec）。
- **已有页面只加指向、改 `related`：** 见各任务的「原文 / 改成」和末尾「依赖已有页面的原文」。`src/styles/viz.css` 有 2 处「末尾追加」（Task 1、4），不用原文定位。
- **`related` 在用到的那个任务里补齐。** 构建检查 `related` 必须双向、指向的知识点必须存在，所以每个任务把两边一起改：Task 2 后 muon 是 `[lion-sign-descent, adamw-weight-decay]`，lion-sign-descent、adamw-weight-decay 的末尾各加 muon（各 3 个）。Task 3 后 shampoo-soap 是 `[muon, lion-sign-descent]`，muon 在两页之间加 shampoo-soap（`[lion-sign-descent, shampoo-soap, adamw-weight-decay]`），lion-sign-descent 的末尾加 shampoo-soap（共 4 个）。Task 5 后 optimizer-memory 是 `[shampoo-soap, zero-fsdp, qlora]`，shampoo-soap 在两页之间加 optimizer-memory（`[muon, optimizer-memory, lion-sign-descent]`），zero-fsdp 的末尾加 optimizer-memory（共 5 个），qlora 的末尾加 optimizer-memory（共 4 个）。lora、deltanet-family 只在一个追问里加一句指向 muon，`related` 不动（lora 已有 5 个，前沿文件 D 节说不加）；qk-norm、attention-variants 是 `reviewed: true`，不改，muon 单向指过去。

**Tech Stack:**
- Astro 7.5（static）+ MDX、React 19（`@astrojs/react`）
- Vitest 4（`react-dom/server` 的 `renderToStaticMarkup`）、Playwright
- Python 3.12+ / pytest 9、NumPy 和 CPU 上的 PyTorch（都是已有的依赖；14a 的 `test_adam.py`、`test_adamw.py` 已经在 CI 里用 `torch.optim`）。规划时本机的 Python 是 3.14.6（numpy 2.4.6、pytest 9.0.3、torch 2.12.0），CI 版本的 venv `/private/tmp/p8d-t215` 是 numpy 2.5.5、pytest 9.2.0、torch 2.15.0，两边的结果一样。测试不依赖哪个版本的库才有的行为、不依赖时钟和 libm 的最后一位：和 `torch.optim` 比较时用 float64、CPU，写 `rtol=0` 和明确的绝对误差，理由和实测的误差写在注释里；没有用 SciPy。
- 不新增依赖

**相关文档：**
- Spec：`docs/superpowers/specs/2026-12-14-llm-interview-review-site-design.md`。主要看 §3 里 optimization 那一行、§5.2 头部字段、§5.3 手撕代码、§7.2 交互组件（Explorable）、§7.3 Compare、§7.4 联动、§9 准确性、§10 质量检查。
- 前沿检索：`.superpowers/sdd/phase2-batch9-optimization-frontier.md`。相关的条目：A4 muon、A5 shampoo-soap、A6 optimizer-memory，以及它们引用的 B、C 条目（2026 年 6 月以后的只进追问）；D 节表格的第 4–6 行和表格之后的说明（14b 的指针和 `related`、题目 id 的前缀、解法的文件名、不写的清单、要核对的 [记忆]）；E 节（E5、E6、E10–E12）。`.superpowers/sdd/progress.md` 的 D249、D251、D267。
- 第 1 批约定和 5a–14a 的决定：`.superpowers/sdd/batch1-conventions.md`，尤其是「13a 审核后确认的事实（13b 起照用）」「13b 审核后确认的事实（14a 起照用）」「14a 决定」「14a 审核后确认的事实（14b 起照用）」（本计划的 Design decision 8 逐条落实了；执行前再读一遍，控制方以后又加了的照它改）。
- 上一份计划：`docs/superpowers/plans/2026-12-21-plan-14a-optimizers.md`，格式、检查顺序和 Explorable 的写法都和本计划一样；两档的开关照 14a 的 `SteepestExplorer` 的「范数」。
- 内容范例：14a 的 `src/content/topics/optimization/lion-sign-descent.mdx`（Explorable 加必做的解法）；12b 的 `src/content/topics/sft-peft/peft-variants.mdx` 和 13a 的 `src/content/topics/position-encoding/rope-base-length.mdx`（Compare 表加可选的解法、没有手撕题）。

**前置条件和分支：** `main` 在 `d27bbea`（14a 在 `c04ffbd` 写完，D263 的 `794dedd` 和 D268 的 `d27bbea` 修了审核的意见）。本计划在 `d27bbea` 的副本上演练，并按本计划的文字在新的副本上重放过。控制方从 `main` 建 `plan-14b-optimizers`。开始前按末尾的检查命令逐条复核。

```bash
git switch plan-14b-optimizers
test -f docs/superpowers/plans/2026-12-21-plan-14a-optimizers.md && test -f src/content/topics/optimization/lion-sign-descent.mdx && test -f src/content/topics/optimization/adamw-weight-decay.mdx && test -f solutions/optimization/lion.py && test -f src/content/topics/distributed/zero-fsdp.mdx && test -f src/content/topics/sft-peft/qlora.mdx && test -f src/lib/zero.ts && test ! -e src/content/topics/optimization/muon.mdx && test ! -e src/content/topics/optimization/shampoo-soap.mdx && test ! -e src/content/topics/optimization/optimizer-memory.mdx && test ! -e solutions/optimization/muon.py && test ! -e src/lib/newton-schulz.ts && test ! -e src/lib/opt-memory.ts && test "$(command grep -rc 'nsx__\|omx__' src tests | command grep -v ':0$' | wc -l | tr -d ' ')" = 0 && command grep -q 'BYTES_PER_PARAM: Readonly<Record<ZeroState, number>> = { param: 2, grad: 2, optim: 12 };' src/lib/zero.ts && echo 'ready for plan 14b'
```

Expected：打印 `ready for plan 14b`（倒数第二项确认 CSS 前缀 `nsx__`、`omx__` 还没有人用过，最后一项确认 `zero.ts` 的 16 字节还是 Task 4、5 读的那一行）。没有打印就停下，找控制方确认分支。然后按末尾「依赖已有页面的原文」一节的检查命令逐条确认；有对不上的，按那一节的说明处理。

## Design decisions

1. **对比题：三页各一道（E12），题干都以「对照本页「图示」一节，」开头。** 两张 Explorable 的页上，答案里各有一条「**在图上看。**」，按它点名的设定核对过，读到的每个数由 E2E 钉住（KaTeX 里的也钉）：`muon-compare` 比三次、五次的 Newton–Schulz 和精确的正交化（NewtonSchulzExplorer 的默认五次、5 步，拖到 7 步、10 步、0 步、1 步，切到三次的 5 步、10 步），`optmem-compare` 比六种优化器每个参数的字节（OptMemoryExplorer 的默认存 FP32 的主参数、$r = 1024$，关掉主参数，把 $r$ 拖到 128、2048）。shampoo-soap 的 `shampoo-compare` 对着 `Compare` 表比五种优化器的二阶矩、状态和每步多做的计算，表里每一格都是核对过的事实，[记忆] 的不进表。三道都是对着图或表的对比题（12a–14a 的先例），**要用户在批次审核时确认**，不同意的改成概念题（id、题数不变）。
2. **任务顺序、order、前缀和标题。** `NewtonSchulzExplorer`（Task 1）→ muon（2）→ shampoo-soap（3）→ `OptMemoryExplorer`（4）→ optimizer-memory（5），理由见 Architecture。order 照前沿文件 D 表：4、5、6。题目 id 前缀 `muon-`、`shampoo-`、`optmem-`。CSS 前缀 `nsx__`、`omx__`（规划时在 `src`、`tests` 里查过没人用；shampoo-soap 的表用全站的 `Compare`，不加 CSS）。库文件 `src/lib/newton-schulz.ts`、`src/lib/opt-memory.ts`。shampoo-soap 的标题写「Shampoo 与 Adafactor：Kronecker 预条件与分解的二阶矩」：前沿文件写的「Shampoo 与 SOAP」过不了缩写检查（`SOAP` 不登记，`title`、`summary`、`stats` 里又不能放反引号），`SOAP` 在正文、题目和答案里放反引号。
3. **记号（前沿文件 E10）：** 三页共用：学习率 $\eta$、weight decay $\lambda$、第 $t$ 步、梯度 $G_t$（矩阵）或 $g_t$（向量），Adam 的 $m_t$、$v_t$、$\beta_1$、$\beta_2$、$\epsilon$ 照 sgd-momentum-adam。矩阵的形状写 $d_{\text{out}}\times d_{\text{in}}$（$d_{\text{out}}$ 行），不用 `torch` 的 $A\times B$，也不用论文的 $m\times n$（本模块的 $m$ 是一阶矩）。muon 的动量系数写 $\beta$（`torch` 的 `momentum`），动量缓冲写 $M_t$，Newton–Schulz 的系数写 $a$、$b$、$c$，迭代写 $X_k$（$X_0$ 是除以 Frobenius 范数以后的矩阵），奇异值写 $\sigma$，一步的多项式写 $p$，$\epsilon$ 是 Frobenius 范数的下限，按形状调过的学习率写 $\eta'$，一步的 token 数写 $B$。shampoo-soap 的左右因子写 $L_t$、$R_t$（初值 $\epsilon_0 I$），Adafactor 的行、列均值写 $r_t$、$c_t$，更新写 $\Delta_t$，`SOAP` 的特征基写 $Q_L$、$Q_R$。optimizer-memory 的块大小写 $B$、第 $b$ 块的缩放 $s_b$（2110.02861 记作 $N_b$），GaLore 的秩 $r$、投影矩阵 $P_t$、$Q_t$、重算间隔 $T$、缩放系数 $\alpha$，参数个数 $N$，「每个参数的字节」是本页的单位。和 14a 的冲突：muon 的 $\beta$ 是 Muon 的动量（sgd-momentum-adam 的 $\beta$ 是 SGD 动量的系数，意思一样、各页各自定义）；lion-sign-descent 的 $u$ 是单位球上的方向（向量）、$h$ 是锐度，muon 讲谱范数下的最速下降时锐度照写 $h$、方向是矩阵所以写 $Y$，都在 muon 的「记号」里重新定义；lion 那一页的 $c_t$ 是插值，shampoo-soap 的 $c_t$ 是 Adafactor 的列均值，两页各自定义。每页一个符号只有一个意思，「记号」一段定义正文、keyPoints、「推导」和图注用到的每个符号。各页完整的记号见「14b 决定」。
4. **缩写表（E6）：** 不登记新缩写。「Newton–Schulz」写全称，不写 NS；`SOAP`、`FOAM`、`K-FAC`、`LDAdam` 放反引号、不登记；`BF16`、`FP32`、`FP16`、`INT8`、`GPU`、`CPU`、`SGD` 已经登记。构建会拦下的名字（`GLUE`、`BLEU`、`WMT`、`RTX 4090`、`C4`、`GPT-2`）都放反引号；`LLaMA`、`ImageNet` 大小写混合、构建不拦，按「名字放反引号」也放反引号；`title`、`summary`、`stats` 里不能放反引号，这几个名字不出现在那里。图里的字只有已经登记的缩写，`figabbr.py` 查两张图的源文件都是 `[]`。
5. **示意和精确。** 见 Architecture。muon 的提示框写明 16 个奇异值是按式子取的、不是真实梯度的，图在 float64 里算、`torch` 2.12.0、2.15.0 的 `torch.optim.Muon` 在 bfloat16 里算；optimizer-memory 的提示框写明图只算模型状态、不算激活值，GaLore 和 Adafactor 按一个 $4096\times4096$ 的矩阵算，8-bit 的缩放按 FP32 算是本页的取法（2110.02861 没写缩放存成什么）。
6. **2026 年 6 月以后的论文（D36、E11 的严格读法）：** 只在「**追问」开头的段落里，第一次出现写「2026 年的 xxxx（N 位作者，只看了摘要）」，同一段里后面的写「同年的 xxxx（…）」，转述摘要的每一句都带「摘要说」；图注、图里的字、表里、速览里不出现（E2E 查 `#overview`、`.prose` 和图）。muon 有 4 篇：2606.21514、2608.26288、2609.11655、2610.30280；shampoo-soap 有 3 篇：2610.18695、2611.16905、2612.27616；optimizer-memory 有 4 篇：2607.05872（1 位作者）、2609.35392（7 位作者）、2611.31166（3 位作者）、2611.31113（1 位作者）。作者数都写在页面上，规划时按 arXiv 的摘要页和 API 核对。
7. **写作口径（前沿文件 E 节、brief 和 11a–14a 的教训）：**
   - 每一句结论都写明设定：模型和大小、token 数、batch、比的是谁、是不是训练结束时比的（例如 2403.03507 v2 表 2 的 1B、$r = 512$ 在 `C4` 上，困惑度 15.64 对满秩的 15.56）。
   - 论文的结果写在它真正出现的实验上（2110.02861 v2 表 1 的四个任务各有各的模型；分页优化器在 2305.14314，不在 2110.02861），论文的模型照它的简化写（2403.03507 的算法 2 假设 $d_{\text{out}}\le d_{\text{in}}$，长的一边投影时换成 $G_tQ_t$）。
   - 业界的做法写「公开配置写的是」并点名配置，或写「`torch` 的文档这样建议」并带版本（哪些参数用 Muon：`torch` 2.12.0、2.15.0 的文档说 Muon 只给隐藏层的二维参数，别的用 AdamW）；[记忆] 的不写成事实。
   - 代码的行为带版本：`torch` 2.12.0 和 2.15.0 的 `torch.optim.Muon`、`torch.optim.Adafactor`（规划时读了两个版本的源码，差别见 Design decision 11）；论文写版本 vN 和节、式、表。
   - 「本页算的」「本页的读法」「本页的取法」标出不是论文原话的数和推理，每个「本页算的」数都有测试。
   - 引用本页的题写「见本页「面试追问」一节里讲…的那道题」，别的页的题写「那一页「面试追问」一节里讲…的那道题」，别的页写「「〈标题〉」那一页」，读者看到的文字里不写题目 id。
8. **13a、13b、14a 审核后确认的事实，本计划这样落实：**
   - **钉住哪个是哪个，读数行的次序也钉。** 图的单元测试钉每条线、每个刻度和标题的位置（用 lib 的 `nsx*`、`omx*` 算）、每根条的每一段（`data-opt`、`data-b` 和坐标）、图例的每一对（色块和名字）、每个读数的 key 在它自己那一行、读数行按出现次序的 key 数组、每个滑块的名字、范围、初值和每一档的写法（`NS_PARAMS`、`OM_PARAMS`）。每个开关档位都钉整组图元（三次和五次、存和不存主参数各钉一遍）。E2E 在初值和两端查每个滑块的 `aria-valuetext`。
   - **每个参数都变一次，守卫两边都钉，两个孪生都钉。** Newton–Schulz 的系数、步数、$\epsilon$，Muon 的 $\beta$、Nesterov、学习率的两种调整、weight decay，Shampoo 的幂、Adafactor 的衰减和裁剪、`SOAP` 的 $\beta_1$、$\beta_2$，量化的块大小和位数、GaLore 的形状和 $r$ 都在测试里换过值；每个守卫拒绝的一侧钉报错的整句，接受的一侧钉边界上的值能过，空的输入也走一遍；守卫拒绝 `bool` 时也拒绝 `np.bool_`；Python 和 TS 的同一个守卫报同样的话（`_js` 按 ECMAScript 的 `Number::toString` 打印）。页面说不改输入的函数，测试查原地修改。
   - **注释说查了的，后面就有断言；在每个设定上核对「一直」「都」「第一步就」这种句子。** 图下的说明和图注里每一句关于图的话，在所有滑块设定上用 lib 核对过（例如「7 步以后读数不变」：五次的 7 到 10 步读数一样）。
   - **画的次序让该看见的看得见；标签、图注、读数在 1280 和 390 下都放得下**（两个 spec 的第五个测试在每个设定下查字没有出框、没有互相压住，显存图还查合计的字不压住条）。
   - **滑块的值那一栏放得下最长的值。** 「三次」「五次」「10」「FP32」「不存」「2048」在默认的 4.5em 里都放得下（Task 2、5 的 Step 12 在两端量过），E2E 在两端查每个滑块的值都只占一行、不出栏。
   - **读数里数和单位之间用 `\u00a0`，页面正文不用。** 科学记数法的 `\u00a0×\u00a010`、「4\u00a0字节」这样的读数在组件和 lib 里，单元测试和 pytest 按 `\u00a0` 比对；页面正文照旧用普通空格。
   - **答案、图注和提示框里引的图上的数，E2E 都钉，KaTeX 里的也钉**（`annotation[encoding="application/x-tex"]` 按 TeX 源码查）。
   - 命中路径写 `.viz-svg .xx__hitline, .viz-svg [data-hl-on] .xx__hitline { … }`，点亮时要赢的规则加 `.viz-svg` 前缀，点亮的描边是 `--link-hl`（线 2.5px，条的段 2px）；细线垫 12px 的透明粗线，条的段本身接指针；没有 key 的图例按对变淡，每一对只在它讲的那一组点亮时不变淡（显存图「主参数」一对在不存主参数时点亮第一行也变淡）；看起来能点、其实没有响应的元素设 `pointer-events: none`。
   - **点亮时的 CSS 在 E2E 里真的用指针点亮、两种主题都查**；先用 `elementFromPoint` 确认最上面的是要指的那条线或那一段再指；手机上再点一次同一组会熄掉，相邻两次指的 key 都不一样。
   - **容差的理由写实测的误差；版本每一份都带**（图注、测试的名字、代码的注释里写 `torch` 2.12.0、2.15.0）。
   - `@step` 的说明里不写全角冒号；⚠️、💡 的注释紧贴在它解释的那一行上面，守卫放在 `@step` 那一行下面；页面显示的代码用到没显示的辅助函数或常量时，「手撕」那一段写一句它是什么、在哪个文件里。
   - 锚在前面任务写的行上的「原文」，写的是那个任务改完以后的样子（12b 的 D204-1 / C26）；执行时前面的任务被审核改过，先按改过的复核。
9. **每页加了什么（和已有页面的分工，前沿文件 E3、E4）：** lion-sign-descent 讲 $\ell_\infty$ 下的最速下降，muon 讲谱范数下的（按奇异值而不是按坐标拉平）；adamw-weight-decay 讲 weight decay 和时间尺度，muon 讲 Muon 怎样让更新的均方根对齐 AdamW、直接用 AdamW 调好的学习率和 weight decay；qk-norm（`reviewed: true`）讲 QK-norm 和 logit 增长，muon 只讲 MuonClip 的 QK-Clip 怎样按 head 缩放，单向指过去；zero-fsdp 讲 16 字节怎样切到多张卡上，optimizer-memory 讲这 16 字节本身怎样变；qlora 讲 NF4、双重量化和分页优化器，optimizer-memory 讲 8-bit 的优化器状态和 GaLore；lora 讲冻结权重的低秩旁路，optimizer-memory 讲 GaLore 和它的不同（全参数、换子空间）。
10. **`related` 和指针（前沿文件 D 节、E4、D251）：** 见 Architecture 和「14b 决定」的指针一条。改到的已有页面都是 `reviewed: false`，`reviewed`、`updated` 都不动；`reviewed: true` 的页面（qk-norm、attention-variants）不改，新页面只单向链过去。指向 14c 的页面（lr-schedules、batch-size-noise-scale、hyperparameter-transfer）的 `related` 由 14c 加。
11. **`torch` 2.12.0 和 2.15.0 的 Muon。** 两个版本的 `torch.optim.Muon` 的更新一样：动量 `buf.lerp_(grad, 1 - momentum)`（缓冲从 0 开始）、Nesterov 时 `grad.lerp(buf, momentum)`、Newton–Schulz 在 bfloat16 里算（行比列多时先转置，除以 Frobenius 范数、下限 $\epsilon$）、weight decay 先乘 $1 - \eta\lambda$、`adjust_lr_fn` 是 `None` 或 `'original'` 时乘 $\sqrt{\max(1, d_{\text{out}}/d_{\text{in}})}$，`'match_rms_adamw'` 时乘 $0.2\sqrt{\max(d_{\text{out}}, d_{\text{in}})}$，一维的参数报错。2.15.0 多了 `'spectral_unclamped'`（$\sqrt{d_{\text{out}}/d_{\text{in}}}$，本计划的解法不收、守卫报错），bfloat16 的转换换了写法（数一样）。测试只用两个版本都有的东西：把 `torch.optim._muon._zeropower_via_newtonschulz` 换成逐行照抄、只把 bfloat16 换成 float64 的一份（`monkeypatch`），再跑原样的 `torch.optim.Muon` 20 步，`rtol=0, atol=1e-12`；原样的 bfloat16 只比一步，容差 0.08（理由和实测的误差在测试的注释里，两个版本实测一样）。`torch.optim.Adafactor` 两个版本的更新式一样（见 Task 3）。

### 联动 key

| 页面 | key | 图里 | 代码里 |
|---|---|---|---|
| muon | `norm`、`poly`、`iter` | 右边底下的 16 条短线和第一行读数；左边当前方法的曲线和第二行读数；右边当前方法的曲线、16 个圆点和第三行读数 | `newton_schulz` 里除以 Frobenius 范数的一行、多项式的一行、循环的一行 |
| optimizer-memory | `master`、`moments`、`galore` | 六根条的主参数段和第一行读数；AdamW、8-bit AdamW、Lion / Muon、Adafactor 的状态段和第二行读数；GaLore 那根条的 $m$、$v$、投影矩阵和第三行读数 | 不挂（解法是按块量化和 BF16 的舍入，和图的字节账是两件事） |

shampoo-soap 的表没有联动。每页的 key 不重复；两页之间可以重复（联动只在一页之内）。

### 核对过的数字

规划时按 2026-12-21 能取到的版本读了原文的相关小节（核对笔记在 `.superpowers/sdd/14b-logs/facts/facts-muon.md`、`facts-shampoo.md`、`facts-memory.md`），页面里的数都写了出处（节、式、表、图、版本）。图里的数、「推导」里代入的数和计算题的数由本计划的代码算出，测试逐个核对；「14b 决定」列出最需要再核对的事实。

### 维度表和公式的余量

维度表（Compare）只有 shampoo-soap 的一张。规划时在 4397 上量（命令写 4399），两种配色一样：
- muon：1280 下 3 个显示公式最小余量 438px，没有被截断的；390 下展开全部答案最小余量 28px（谱范数下最速下降的三行），没有滚动的公式；1280 下 AnnotatedCode 和答案里的代码块都不滚动（`"cw": 758`、`"sw": 758`）。图里 20 个字在 1280 和 390 下都在画板里、互不重叠；两条滑块轨道十种宽度下最窄 225px（1024 下的「步数 k」），名字都是一行（23px）；取值「三次」「五次」27.2px、「0」8.2px、「10」16.4px，在默认的 4.5em（61px）里。
- shampoo-soap：表在 1280 下 `cw` 760px、`nat` 522px，余量 238px（要求 30px 以上）；390 下表在自己的框里横向滚动（框 350px、表 522px），页面不滚动。1280 下 5 个显示公式最小余量 450px，没有被截断的；390 下展开全部答案最小余量 40px（$\operatorname{vec}$ 和 Kronecker 积的那一行），没有滚动的公式；代码块 1280 下不滚动。
- optimizer-memory：1280 下 5 个显示公式最小余量 426px，没有被截断的；390 下展开全部答案最小余量 16px（「推导」一节开头每个参数的字节那几行，标签写 `\text{8-bit}` 以前只余 7px），没有滚动的公式；1280 下 AnnotatedCode 不滚动（`dequantize` 报错的一行拆开以前宽 1033px）。图里 24 个字在 1280 和 390 下都在画板里、互不重叠；两条滑块轨道十种宽度下最窄 192px（1024 下的「GaLore 的 r」），名字都是一行；取值「FP32」「2048」32.8px、「不存」27.2px、「128」24.6px，在默认的 4.5em 里。
- 改到的已有页面：lion-sign-descent 1280 下最小余量 435px、adamw-weight-decay 473px、lora 527px、deltanet-family 423px（表的余量 114px）、qlora 433px（390 下 23px），都和改以前一样；zero-fsdp 的表余量 117px，390 下 DDP 到 ZeRO-3 那一行开始前就滚动（`over` 195），1280 下它的 AnnotatedCode 开始前就多出 114px，本计划只在「直觉」里加一句，不动。加的句子里只有行内的式子或没有式子；三页新页和 lion-sign-descent、zero-fsdp、qlora 在 390 下展开全部答案，`inlinew` 都是 `overflowing=0`。

## Global Constraints

- **端口：** 绝不使用、也不探测 4321 端口（本机另有一个无关的服务）。
  - E2E 只用这一种方式运行：`env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`。只跑某个文件时在后面加路径，例如 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/muon.spec.ts`。4399 是控制方分配给实施者的端口（规划时演练用的是 4397，审核用 4393–4396，控制方用 4398）；控制方指定别的端口时，全文的 4399 一起换。量宽度时起的预览也用 4399，见下面的「测量工具」。
  - E2E 测的是 `dist/`，改了代码或内容要先 `npm run build`。
  - Playwright 的 `webServer` 会复用已经在这个端口上的服务：跑 E2E 前先停掉自己开的 preview，否则测到的是旧的 `dist`。端口上已经有别人的服务时换一个空端口，不要动别人的进程。
  - 跑完用 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 确认没有输出。停服务只停自己开的，按自己记下的、或 `lsof` 查到的自己那个进程的 PID 停（`astro preview` 会自己转到后台，PID 在它打印的那一行里）。别的代理可能同时在 4393–4398 上跑服务，那些进程一律不碰。跑完也查一下有没有自己留下的无头 Chromium。
  - 只监听本机：预览用 `npx astro preview --port 4399 --host 127.0.0.1`，不绑定 `0.0.0.0`。
- **shell：** 命令都写 `command grep`、`command find`。macOS 的 `sed -i` 要写成 `sed -i ''`。不带引号的 heredoc 里不要写反引号。zsh 里变量后面紧跟冒号时写成 `"${rev}:path"`，zsh 也不会按空格拆开 `$G` 这样的变量（要拆时写成数组 `"${G[@]}"`，或写成脚本用 bash 跑）。不要用 `git stash`。
- **每个任务的检查顺序：** `npm run typecheck` → `npx vitest run` → `npm run test:py`（和 CI 版本的 Python，见下） → `npm run build` → E2E 全量 → 题数和措辞的 `command grep`、图的源文件里的缩写、`papers` 的核对、`@step` 里的全角冒号、全角冒号的检查。每一步的预期输出写在任务里。只加单元测试的任务也跑 E2E 全量：它的数字应该不变。本地 E2E 全量大约 6 到 7 分钟。机器负载很高时，偶尔有和本计划无关的测试在 `page.goto`、点击或水合上超时；单独重跑那个 spec 能过的，不算失败。
- **日期：** 新页面的 `updated` 写实施当天的日期（控制方给出，或者 `date +%F`，本地时间）。下面三个新页面的文件里写的 `updated: 2026-12-21` 只是占位，建页面时就换成实施当天。构建拒绝晚于本地当天的日期（D183），不要用 `TZ` 之类的办法绕过。被改的已有页面的 `updated`、`reviewed` 都不动（本计划不整页改写已有页面）。
- **依赖：** 不新增任何 npm 或 Python 依赖。
- **日志和备份：** 写进 `.superpowers/sdd/14b-logs/`（`.superpowers/` 已经 gitignore；开始前 `mkdir -p .superpowers/sdd/14b-logs/bak`），不要只放在 `/tmp`。这个目录里已经有规划时演练的日志和快照（`rec/`、`tmpl/`、`bak/`、`bundles/`、`facts/`、`scripts/`、`*.out`、`*.log`），不用管；备份文件的名字是文件名加 `.bak`。
- **测量工具就地运行：** `.superpowers/sdd/tools/measure.mjs`、`pre-scroll.mjs` 和 `.superpowers/sdd/14b-logs/scripts/` 里的 `slack390.mjs`、`slack390all.mjs`、`svgfit.mjs`、`sliderw.mjs`、`acwide.mjs` 在仓库根目录直接 `node …` 运行，不要拷进仓库根目录。`measure.mjs` 加 `SHOTS=0` 不存截图。量的时候开一个 preview：`npx astro preview --port 4399 --host 127.0.0.1`，每条命令都写 `ORIGIN=http://127.0.0.1:4399/`（`14b-logs/scripts` 里的几个脚本不写时默认是规划时演练用的 4397，`measure.mjs` 默认 4398，所以一定要写）。量完按 PID 停掉；4399 被别人占着时换一个空端口。
- **Python：** 用 `npm run test:py`，有 `.venv/` 就用里面的 Python。不要往全局 Python 里 `pip install`。只跑一个文件时在后面加路径：`npm run test:py -- solutions/optimization/test_muon.py`。`pytest.ini` 的 `addopts` 已经有 `-q`，命令里不要再加 `-q`，变异检查时用 `-q -o addopts=` 换掉它。`pytest.ini` 不用改（见 Architecture）。和 `torch` 比较的测试用 CPU，两个版本的 `torch`（2.12.0 和 2.15.0）都要过。
  - CI 版本的 venv：`/private/tmp/p8d-t215`，它是指向 `.superpowers/sdd/ci-venv` 的符号链接；不在时用 `ln -sfn "$PWD/.superpowers/sdd/ci-venv" /private/tmp/p8d-t215` 重建，不要改这个 venv。每个任务的完整检查也用它跑一遍 `python -m pytest`（它的 `torch` 是 CI 的 2.15.0）；没有就跳过，在报告里说。
  - 做「确认测试抓得住典型的错误」那几步时，先执行 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`，并在命令前加 `PYTHONDONTWRITEBYTECODE=1`。
  - 这几步改的文件都还没提交：恢复要靠备份，**不要用 git 的检出或还原命令恢复文件**，那会把同一任务里其他还没提交的修改也一起冲掉。改之前 `cp <文件> .superpowers/sdd/14b-logs/bak/<文件名>.bak`，看完 `cp` 回来，再用 `cmp` 确认和备份一样。
  - 变异检查和完整检查不要同时跑（AnnotatedCode 在构建时读解法文件），两个变异检查也不要同时跑（它们共用备份）。提交前再清一次 `__pycache__`。
  - 一个变异跑了 5 分钟还没结束就按 PID 停掉，算「抓得住」以外的问题记下来，不要让它一直跑（本计划的库和解法里的循环都有固定的步数，Newton–Schulz 最多 10 步）。
- **import 路径：** `src/lib/**` 和 `src/components/viz/**` 用相对路径（Vitest 没有 `@/` 别名）；MDX 和 `.astro` 用 `@/`；解法和测试按模块名 import（`from muon import …`）。
- **内容规则：**
  - 界面和正文用中文，技术术语保留英文。只用公开资料，网站对整个互联网公开。使用包容性用语。
  - 新页面的头部：`reviewed: false`，`updated` 写实施当天（见上面的「日期」）。不用 YAML 锚点和 `<<:` 合并键。被改的已有页面不改 `updated`，也不改 `reviewed`。`reviewed: true` 的页面一页都不改（本计划改的已有页面 adamw-weight-decay、lion-sign-descent、lora、deltanet-family、zero-fsdp、qlora 都是 `reviewed: false`；qk-norm、attention-variants 是 `reviewed: true`，不动，只从 muon 单向指过去）。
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
  - 措辞（4a 终审）：完整检查里的 `command grep` 查的那几种说法都不要写（同一行里先有「少」后有「倍」也会命中，「多少」也算；「至少」也算；「缩小」也算；「乘以」「单作者」也算，同一行里「省」或「慢」后面有「倍」也算）；倍数写「是它的 x 倍」；乘法写「乘上 x」；「最多」表示 up to；引用别的页面写「「〈页面标题〉」那一页」，引用本页写「本页「〈节名〉」一节」；不写题目 id；不写「下一题」；正文里的数学符号放进 `$…$`，代码标识符放进反引号；一句话里最多一个全角冒号（页面标题里的冒号也算：一句只引一个带冒号的标题，引用它的那一句里不能再有别的全角冒号；`python3 .superpowers/sdd/10c-logs/colons.py <文件>` 检查）；不写给写作者看的话（规划、作者、计划这类词）；颜色的说法两种主题都成立（写主色、警示色、灰色，不写深浅）；百分数和百分点分清。
  - 公式宽度：1280 宽下不能有被截断的公式；不要用 `\qquad` 把两个式子连成一行，放不下的拆成两个 `$$` 或用 `aligned`；新页面在 390 上不能有滚动的公式，答案里的显示公式要短。
  - 代码块宽度：答案里的代码块和 AnnotatedCode 在 1280 上不能横向滚动（`pre-scroll.mjs` 报 0），注释写短、不要对齐注释，长的一行拆成两行（一行超过约 90 个字符时 AnnotatedCode 在 1280 下就会滚动，`scripts/acwide.mjs` 列出是哪一行）。
  - 维度表（Compare）只有 shampoo-soap 的一张：1280 下余量至少 30px（CI 的字体宽约 1.2%；实测 238px），390 下表在自己的框里横向滚动、页面不滚动（和 `peft-variants` 的表一样）。
  - MDX 里组件属性不能出现 `>`。正文里 `$…$` 以外不要写 `{`、`}`。`Callout` 的 `type` 只有 `warn`、`ask`、`ok`。
- **代码：**
  - 手撕代码用 `# @step:n 说明`（单独一行，说明里不写全角冒号）、`# @hl:key`、`# @region:main` / `# @endregion` 标记；⚠️ 和 💡 的注释各占一行，放在它解释的那一行代码正上方，守卫放在注释上面。
  - 一个页面里的 `data-hl` key 不重复（见「联动 key」）。
  - 三个解法都只用 NumPy 和 `math`（测试另用 CPU 上的 `torch`：muon 对 `torch.optim.Muon`，shampoo-soap 对 `torch.optim.Adafactor`，optimizer-memory 对 float32 到 bfloat16 的转换）；和 `torch.optim` 比较的值用 float64，BF16 的舍入按 float32 的位逐个比较。三角函数、`exp`、`log` 的结果在不同的 libm 上最后几位可能不同，测试里和它们比较时写 `rtol=0` 和明确的 `atol`，理由写在注释里；逐个相等只用在整数、2 的幂和按同一个式子算出来的两边。
  - 每个守卫两侧都钉：拒绝的一侧钉报错的整句（`match` 写全），接受的一侧钉边界上的值能过；有 TypeScript 孪生的，两边报同样的话（逐字一样）。
- **图：**
  - 颜色只用 `src/styles/tokens.css` 的变量。文字只用 `--text`、`--text-2`、`--accent`、`--warn-text`。条形上不写字。`tests/unit/contrast.test.ts` 不用改。
  - CSS 只追加到 `src/styles/viz.css` 末尾，不改已有规则。类名前缀见 Design decision 2。
  - 命中路径写成 `.viz-svg .xx__hitline, .viz-svg [data-hl-on] .xx__hitline { … }`（D166）。点亮时要赢的规则也加 `.viz-svg` 前缀。细的柱子和小格子垫一块透明的矩形、细的线垫一条 12px 的透明粗线接指针；看起来能点、其实没有响应的元素设 `pointer-events: none`。
  - 带 `data-hl` 的 `g` 不要嵌套。SVG 里的文字宽度要实测（`svgfit.mjs`、spec 里的 `expectFiguresFit`）。
  - React 组件里一段文字有变量时用一个模板字符串写成一个文字节点（单元测试查没有注释节点）。
  - 单元测试钉「哪一个是哪一个」（Design decision 8 的第一条）：每个格子、每根柱子、每个刻度、每条虚线和短线、每个图例对、每个读数的 key 和每个滑块的参数（组件导出的 `XX_PARAMS`）；图下的说明里关于形状的每一句在所有设定上用 lib 核对。
  - E2E 只用 `toHaveText` / `toContainText` / 计数 / 属性 / 计算样式断言，不比较 HTML。手机上用 `tap`。Explorable 用 `hydrate()` 等水合以后再操作。点亮时的样式用真的指针（`hover`，手机上 `tap`）点亮以后查，两种主题各查一遍（Design decision 8）。
  - 测试要能区分方案：每个任务的「确认测试抓得住典型的错误」一步写了换一种实现时应该失败的测试（brief 点名的几种都在：Newton–Schulz 的 $a$、$b$、$c$ 对调、五次换成三次、不先除以 Frobenius 范数、$XX^\top$ 写成 $X^\top X$、高的矩阵不转置、多走或少走一步；Muon 去掉 Nesterov、动量写成 $\beta B + G$、两种调学习率的办法对调、`original` 不截到 1、衰减不乘学习率；Shampoo 的 $L_t$、$R_t$ 对调、幂写成 $-1/2$、不累积；SOAP 的动量或二阶矩不转进特征基、转回去用错方向；显存的主参数按 BF16 算、Adam 的两个状态算成一个、8-bit 的缩放和块大小没算、GaLore 的投影放错边或不随 $r$ 变、16 字节不是从 `src/lib/zero.ts` 读的；图里每一行、每根柱子、每一段、开关的每一档、图例对、读数的 key、读数行的次序、滑块的名字、范围、初值和写法的对调，守卫两侧的放宽和收紧，点亮时的线宽、底色和变淡）。
  - 每张图都要在 1280×800 和 390×844 下、亮色和暗色主题下各看一遍（Task 2、3、5 第 13 步的「人工看一遍」）。
- **修改已有文件：** 每处修改都写成「原文 / 改成」两个代码块。原文在文件里恰好出现一次，可能只是一行里的一段；代码块末尾的换行只是排版，不算在原文里。用编辑工具做精确替换，不要凭印象重写整段。「末尾追加（前面空一行）」是在文件末尾先加一个空行，再加代码块的内容和一个换行。本计划开始以前就有的原文对不上时，按「依赖已有页面的原文」一节处理。
- **网址：** 线上地址是 `/llm-knowledge/<module>/<id>/`，本地 preview 的 base 是 `/`。E2E 里写相对路径（`optimization/muon/`）。
- **分支与提交：** 在 `plan-14b-optimizers` 分支上工作（控制方从 `main` 建），每个任务一个提交，提交信息逐字使用任务里给的。`git add` 只加任务里列出的文件（不要 `git add -A`）。git 的用户名和 noreply 邮箱已经配好，不要改 git config。不要 push、不要合并，由控制方合并和部署。
- **评审快照：** 评审要拷一份树时，`node_modules` 用 `cp -cR` 克隆，不要软链，并删掉 `node_modules/.astro`；同时跑的两个评审用不同端口。

---

---

## File Structure

| 文件 | 职责 | 任务 |
|---|---|---|
| `src/lib/newton-schulz.ts`、`src/components/viz/NewtonSchulzExplorer.tsx`、`tests/unit/newton-schulz.test.tsx`（新） | 三次、五次的 Newton–Schulz 多项式、16 个奇异值走 $k$ 步以后的值、读数和几何，muon 的 Explorable | 1 |
| `src/styles/viz.css`（末尾追加） | `nsx__`、`omx__` 各一节 | 1、4 |
| `solutions/optimization/muon.py` + `test_muon.py`（新） | Newton–Schulz 和 Muon 的一步、图的孪生（NumPy，必做；测试对 `torch` 2.12.0、2.15.0 的 `torch.optim.Muon`） | 2 |
| `src/content/topics/optimization/muon.mdx`、`tests/e2e/muon.spec.ts`（新） | 知识点内容和 E2E；模块的第四页 | 2 |
| lion-sign-descent、adamw-weight-decay 的 MDX 和 spec（Task 2、3） | 「直觉」里指向 muon（Task 2）、shampoo-soap（Task 3，只改 lion-sign-descent）的句子和 `related`；lion-sign-descent 的 spec 不再钉首页卡片 | 2、3 |
| lora、deltanet-family 的 MDX（Task 2） | 一个追问的末尾加一句指向 muon（`related` 不变；这两句由 muon 的 spec 钉住，两页自己的 spec 不改） | 2 |
| `solutions/optimization/shampoo.py` + `test_shampoo.py`（新） | 矩阵的幂、Shampoo、Adafactor 和 `SOAP` 的一步、几种优化器的状态个数（NumPy，可选；测试对 `torch.optim.Adafactor`） | 3 |
| `src/content/topics/optimization/shampoo-soap.mdx`、`tests/e2e/shampoo-soap.spec.ts`（新） | 知识点内容（`Compare` 表）和 E2E；模块的第五页 | 3 |
| muon 的 MDX 和 spec（Task 3） | 「直觉」第三段指向 shampoo-soap 的一句和 `related`；spec 不再钉首页卡片 | 3 |
| `src/lib/opt-memory.ts`、`src/components/viz/OptMemoryExplorer.tsx`、`tests/unit/opt-memory.test.tsx`（新） | 六种优化器每个参数各部分的字节、读数和几何，optimizer-memory 的 Explorable（读 `src/lib/zero.ts` 的 `BYTES_PER_PARAM`） | 4 |
| `solutions/optimization/optimizer_memory.py` + `test_optimizer_memory.py`（新） | 按块量化、BF16 的舍入、GaLore 的状态个数、图的孪生（NumPy，可选；测试对 `torch` 的 float32 到 bfloat16 的转换） | 5 |
| `src/content/topics/optimization/optimizer-memory.mdx`、`tests/e2e/optimizer-memory.spec.ts`（新） | 知识点内容和 E2E；模块的第六页 | 5 |
| shampoo-soap、zero-fsdp、qlora 的 MDX，shampoo-soap、qlora 的 spec（Task 5） | 一句指向 optimizer-memory 和 `related`；shampoo-soap 的 spec 不再钉首页卡片 | 5 |
| `README.md`（改） | 图组件、联动 key、现有的解法 | 1–5 |

## 预期的数字

**基线（明确的假设）：** `d27bbea` 的副本上的完整检查，规划时量的：typecheck 0，Vitest 145 个文件 / 1427 个测试，pytest 两个 Python 都是 1231，131 页，E2E 1784 passed + 12 skipped，题库 607（概念 193、对比 112、计算 102、开放 114、手撕 86），首页「优化器与训练动态」「3 个知识点 · 16 题」、「位置编码」「7 个知识点 · 40 题」、「手撕代码」「106 个知识点 · 91 题」。这和 14a 的计划写的 Task 6 以后的数字一样。开始前先跑一次完整检查；`main` 上的数和这里不同时，下表每一格按同样的差值平移，**增量**（最后一列）不变。

每个任务结束时：

| 任务结束后 | Vitest（文件 / 测试） | pytest | 页面 | E2E passed / skipped | 题库 | 增量从哪来 |
|---|---|---|---|---|---|---|
| 开始前 | 145 / 1427 | 1231 | 131 | 1784 / 12 | 607 | — |
| Task 1 | 146 / 1443 | 1231 | 131 | 1784 / 12 | 607 | `newton-schulz.test.tsx` 16 个（+1 / +16） |
| Task 2 | 146 / 1443 | 1261 | 132 | 1798 / 12 | 613 | `test_muon.py` 30 个；`muon.spec.ts` 6 个 × 2 个项目，`samples.spec.ts` 按知识点数多 2 个；知识点 1 页；题 +6 |
| Task 3 | 146 / 1443 | 1278 | 133 | 1806 / 12 | 618 | `test_shampoo.py` 17 个；`shampoo-soap.spec.ts` 3 个 × 2 个项目，`samples.spec.ts` 多 2 个；知识点 1 页；题 +5 |
| Task 4 | 147 / 1458 | 1278 | 133 | 1806 / 12 | 618 | `opt-memory.test.tsx` 15 个（+1 / +15） |
| Task 5 | 147 / 1458 | 1288 | 134 | 1820 / 12 | 623 | `test_optimizer_memory.py` 10 个；`optimizer-memory.spec.ts` 6 个 × 2 个项目，`samples.spec.ts` 多 2 个；知识点 1 页；题 +5 |

**站点级的数字：**
- 题库：Task 2 后 613 道（概念 196、对比 113、计算 103、开放 114、手撕 87），Task 3 后 618 道（概念 198、对比 114、计算 104、开放 115、手撕 87），Task 5 后 623 道（概念 199、对比 115、计算 106、开放 116、手撕 87）。muon 加了 6 道：概念 3，计算、对比、手撕各 1；shampoo-soap 加 5 道：概念 2，计算、对比、开放各 1；optimizer-memory 加 5 道：计算 2，概念、对比、开放各 1。
- 首页卡片：「优化器与训练动态」从「3 个知识点 · 16 题」到 Task 2 后「4 个知识点 · 22 题」、Task 3 后「5 个知识点 · 27 题」、Task 5 后「6 个知识点 · 32 题」；「手撕代码」从「106 个知识点 · 91 题」到 Task 2 后「107 · 92」、Task 3 后「108 · 92」、Task 5 后「109 · 92」（shampoo-soap、optimizer-memory 有「手撕」一节、没有手撕题）；其他模块不变。
- 模块页 `/optimization/`：Task 2 后多 muon「6 道面试题 · 含手撕」，Task 3 后多 shampoo-soap「5 道面试题 · 含手撕」，Task 5 后多 optimizer-memory「5 道面试题 · 含手撕」，按 order 排。
- E2E 里的这些数字由 `tests/e2e/content.ts` 在测试时读 `src/content` 算出（`home.spec.ts`、`module.spec.ts`、`smoke.spec.ts`、`samples.spec.ts` 都不用手改）；每个页面任务的完整检查用 `command grep` 核对一次题数。

---

## Tasks

### Task 1: muon 的 Explorable（`NewtonSchulzExplorer`）

**推荐模型：** standard（三个新文件照抄；CSS 末尾追加；README 一处按原文替换）

**Files:**
- Create: `src/lib/newton-schulz.ts`、`src/components/viz/NewtonSchulzExplorer.tsx`、`tests/unit/newton-schulz.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `nsx__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`Explorable`、`Board`、全站的联动高亮（和 14a 的 `SteepestExplorer` 一样的用法）。不依赖已有的库。
- Produces：
  - `src/lib/newton-schulz.ts`：设定 `NS_METHODS`（`三次`、`五次`）、`NS_COEFFS`（`[1.5, -0.5, 0]`、`[3.4445, -4.775, 2.0315]`）、`NS_FORMULAS`（两个多项式的写法）、`NS_KMAX`（10）、`NS_INIT`（`{ method: 1, k: 5 }`：五次、5 步）、`NS_SIGMAS`（16 个奇异值 $10^{-3+3i/15}$）、`NS_FRO`（它们的 Frobenius 范数，约 1.29）、`NS_NORMED`（除以 `NS_FRO` 以后，$7.8\times10^{-4}$ 到 0.78）；`nsPoly(x, method)`（一步的 $p(\sigma) = a\sigma + b\sigma^3 + c\sigma^5$，写成 $\sigma(a + \sigma^2(b + c\sigma^2))$）、`nsIter(x, method, k)`（$p$ 复合 $k$ 次）、`nsFmt`（0.1 以上两位小数，0.01 到 0.1 三位小数，再小的两位有效数字的科学记数法，`\u00a0×\u00a010` 加上标的指数）、`nsErr(values)`（$\max\lvert x - 1\rvert$）、`nsReadouts(method, k)`（`method`、`fro`、`smin`、`smax`、`coef`、`slope`、`p1`、`min`、`max`、`err`）；几何 `NSX`、`nsxL`、`nsxE`、`nsxR`、`nsxY`、`nsCurveL(method)`（126 个点）、`nsCurveR(method, k)`（201 个点，返回 `[指数, 值]`）。坏的参数抛整句（方法不是 0 或 1，步数不是 0 到 10 的整数，奇异值是负数或不是有限数，读数不是正的有限数，空的数组，坐标出了画板的范围）。
  - `src/components/viz/NewtonSchulzExplorer.tsx`：命名导出 `NewtonSchulzPlot({ method, k })`、默认导出 `NewtonSchulzExplorer`（页面里用 `client:visible`），两个滑块的参数导出成 `NS_PARAMS`（单元测试逐个核对名字、范围、初值和每一档的写法）。滑块的 key 是 `m`、`k`，名字是「方法」「步数 k」。
  - 联动 key：`norm`（右边底下的 16 条短线和第一行读数）、`poly`（左边当前方法的曲线和第二行读数）、`iter`（右边当前方法的曲线和 16 个圆点、第三行读数）。Task 2 的解法给这三个 key 各挂一行代码。
  - 类名（Task 2 的 E2E 用）：`nsx`（`data-method`、`data-k`）、`nsx__title`、`nsx__frame`、`nsx__grid`、`nsx__ytick`、`nsx__tick`、`nsx__exact`、`nsx__curve`、`nsx__curve--other`、`nsx__poly`、`nsx__norm`、`nsx__iter`、`nsx__hitline`、`nsx__rug`、`nsx__dot`、`nsx__key`、`nsx__pair`（`--cur`、`--other`、`--exact`、`--dot`）、`nsx__swatch`、`nsx__name`、`nsx__read`、`nsx__row-read`、`nsx__note`，读数的 `b[data-v]`（`fro`、`smin`、`smax`、`coef`、`slope`、`p1`、`min`、`max`、`err`）。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/newton-schulz.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import NewtonSchulzExplorer, { NS_PARAMS, NewtonSchulzPlot } from '../../src/components/viz/NewtonSchulzExplorer';
import { NS_COEFFS, NS_FORMULAS, NS_FRO, NS_INIT, NS_KMAX, NS_METHODS, NS_NORMED, NS_SIGMAS, NSX, nsCurveL, nsCurveR, nsErr, nsFmt, nsIter, nsPoly, nsReadouts, nsxE, nsxL, nsxR, nsxY } from '../../src/lib/newton-schulz';

const render = (method: number, k: number) => renderToStaticMarkup(<NewtonSchulzPlot method={method} k={k} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const S = '\u00a0×\u00a010';
// 每个步数的读数：k 步以后 16 个奇异值的最小值 / 最大值 / 离 1 最远的距离，按 k = 0, 1, …, 10 排
const CUBIC = `7.8${S}⁻⁴/0.78/1.00 1.2${S}⁻³/0.93/1.00 1.7${S}⁻³/0.99/1.00 2.6${S}⁻³/1.00/1.00 3.9${S}⁻³/1.00/1.00 5.9${S}⁻³/1.00/0.99 8.8${S}⁻³/1.00/0.99 0.013/1.00/0.99 0.020/1.00/0.98 0.030/1.00/0.97 0.045/1.00/0.96`;
const QUINTIC = `7.8${S}⁻⁴/0.78/1.00 2.7${S}⁻³/1.18/1.00 9.2${S}⁻³/1.17/0.99 0.032/1.20/0.97 0.11/1.18/0.89 0.37/1.16/0.63 0.69/1.20/0.31 0.68/1.13/0.32 0.68/1.13/0.32 0.68/1.13/0.32 0.68/1.13/0.32`;
const line = (m: number) => Array.from({ length: 11 }, (_, k) => nsReadouts(m, k)).map((r) => `${r.min}/${r.max}/${r.err}`).join(' ');

describe('the singular values, the two polynomials and k steps', () => {
  it('the methods, the coefficients, the formulas and the sliders’ start', () => {
    expect(NS_METHODS).toEqual(['三次', '五次']);
    expect(NS_COEFFS).toEqual([
      [1.5, -0.5, 0],
      [3.4445, -4.775, 2.0315],
    ]);
    expect(NS_FORMULAS).toEqual(['1.5σ − 0.5σ³', '3.4445σ − 4.7750σ³ + 2.0315σ⁵']);
    expect(NS_KMAX).toBe(10);
    expect(NS_INIT).toEqual({ method: 1, k: 5 });
  });

  it('16 singular values from 10⁻³ to 1, divided by the Frobenius norm 1.29', () => {
    expect(NS_SIGMAS).toHaveLength(16);
    expect(NS_SIGMAS[0]).toBe(1e-3);
    expect(NS_SIGMAS[15]).toBe(1);
    // 相邻两个差 10^0.2 倍：10 的幂各差不到 1 个 ulp，比值的相对误差最坏约 3 × 10⁻¹⁶，13 位（5 × 10⁻¹³）够；实测 4.4 × 10⁻¹⁶
    for (let i = 1; i < 16; i++) expect(NS_SIGMAS[i] / NS_SIGMAS[i - 1]).toBeCloseTo(10 ** 0.2, 13);
    // 平方和开方：Math.hypot 和逐项相加只差几个 ulp，12 位（5 × 10⁻¹³）够；实测 2.2 × 10⁻¹⁶
    expect(NS_FRO).toBeCloseTo(Math.sqrt(NS_SIGMAS.reduce((s, x) => s + x * x, 0)), 12);
    expect(NS_FRO).toBeCloseTo(1.2889626, 6);
    expect(NS_NORMED[0]).toBeCloseTo(7.758177e-4, 9);
    expect(NS_NORMED[15]).toBeCloseTo(0.7758177, 6);
    // 除以 Frobenius 范数以后平方和是 1，最大的奇异值一定不超过 1
    expect(NS_NORMED.reduce((s, x) => s + x * x, 0)).toBeCloseTo(1, 14);
    expect(Math.max(...NS_NORMED)).toBeLessThan(1);
  });

  it('one step p(σ) = aσ + bσ³ + cσ⁵: the slope a at 0, p(1) = a + b + c, the quintic’s bump, and the guards on both sides', () => {
    // 同一个多项式的两种写法：σ(a + σ²(b + cσ²)) 和逐项相加差几个 ulp，σ ≤ 1.25 时 13 位（5 × 10⁻¹⁴）够；实测 4.4 × 10⁻¹⁶
    for (const m of [0, 1]) {
      const [a, b, c] = NS_COEFFS[m];
      for (const x of [0, 0.001, 0.3, 0.7, 1, 1.2]) expect(nsPoly(x, m)).toBeCloseTo(a * x + b * x ** 3 + c * x ** 5, 13);
    }
    expect(nsPoly(0, 0)).toBe(0);
    expect(nsPoly(1, 0)).toBe(1);
    // 0.7009999999999996：三个系数相加在浮点里差一点，3 位就看得出是 0.701
    expect(nsPoly(1, 1)).toBeCloseTo(0.701, 12);
    // 小的 σ 每步乘上约 a：三次是 1.5 倍，五次是 3.4445 倍（10⁻⁶ 时三次方项是 10⁻¹⁸，相对差 10⁻¹²）
    expect(nsPoly(1e-6, 0) / 1e-6).toBeCloseTo(1.5, 10);
    expect(nsPoly(1e-6, 1) / 1e-6).toBeCloseTo(3.4445, 10);
    // 五次的峰在 σ ≈ 0.5545，高约 1.2024；1.0501 附近是谷，约 0.6818
    expect(nsPoly(0.5545, 1)).toBeCloseTo(1.2024, 4);
    expect(nsPoly(1.0501, 1)).toBeCloseTo(0.6818, 4);
    expect(nsPoly(0.5545, 1)).toBeGreaterThan(nsPoly(0.54, 1));
    expect(nsPoly(0.5545, 1)).toBeGreaterThan(nsPoly(0.57, 1));
    for (const bad of [-1e-9, -1, NaN, Infinity]) expect(() => nsPoly(bad, 1)).toThrow(`a singular value must be a non-negative finite number, got ${bad}`);
    for (const bad of [2, -1, 0.5, NaN]) expect(() => nsPoly(0.5, bad)).toThrow(`the method switch is 0 or 1, got ${bad}`);
  });

  it('k steps compose p k times; the cubic reaches 1 from the middle, the quintic stalls between 0.68 and 1.14', () => {
    expect(nsIter(0.3, 1, 0)).toBe(0.3);
    expect(nsIter(0.3, 1, 2)).toBe(nsPoly(nsPoly(0.3, 1), 1));
    expect(nsIter(0.3, 0, 3)).toBe(nsPoly(nsPoly(nsPoly(0.3, 0), 0), 0));
    // 三次的迭代在 1 附近是二次收敛：0.5 走 10 步离 1 不到 10⁻¹²
    expect(Math.abs(nsIter(0.5, 0, 10) - 1)).toBeLessThan(1e-12);
    // 五次的不收敛到 1：走 8 步以后 16 个值都在 [0.68, 1.14] 里，最小的约 0.682
    for (const x of NS_NORMED) {
      const y = nsIter(x, 1, 8);
      expect(y).toBeGreaterThan(0.68);
      expect(y).toBeLessThan(1.14);
    }
    expect(nsIter(NS_NORMED[0], 1, 5)).toBeCloseTo(0.3694, 4);
    expect(nsIter(NS_NORMED[0], 0, 5)).toBeCloseTo(0.005891, 6);
    for (const bad of [-1, 11, 2.5, NaN]) expect(() => nsIter(0.5, 1, bad)).toThrow(`the number of steps must be an integer in [0, 10], got ${bad}`);
    expect(nsIter(0.5, 1, 10)).toBeGreaterThan(0);
  });

  it('the readout format: two decimals from 0.1, three from 0.01, two significant digits below, with no-break spaces', () => {
    expect([0.369, 1.1644, 0.1, 0.0447, 0.01, 0.0099, 7.758e-4].map(nsFmt)).toEqual(['0.37', '1.16', '0.10', '0.045', '0.010', `9.9${S}⁻³`, `7.8${S}⁻⁴`]);
    for (const bad of [0, -1, NaN, Infinity]) expect(() => nsFmt(bad)).toThrow(`a positive finite number, got ${bad}`);
  });

  it('the distance from 1 is the larger of the two sides: max |x − 1|, the spectral-norm distance to UVᵀ', () => {
    // 图里的 16 个值总是最小的那个离 1 最远，这里另取几组让上面那一侧更远
    expect(nsErr([0.9, 1.3])).toBeCloseTo(0.3, 15);
    expect(nsErr([0.5, 1.2])).toBeCloseTo(0.5, 15);
    expect(nsErr([1])).toBe(0);
    expect(() => nsErr([])).toThrow('at least one value');
  });

  it('the readouts at every step for both methods, none near a rounding midpoint', () => {
    expect(line(0)).toBe(CUBIC);
    expect(line(1)).toBe(QUINTIC);
    expect(nsReadouts(1, 5)).toEqual({ method: '五次', fro: '1.29', smin: `7.8${S}⁻⁴`, smax: '0.78', coef: '3.4445σ − 4.7750σ³ + 2.0315σ⁵', slope: '3.4445', p1: '0.701', min: '0.37', max: '1.16', err: '0.63' });
    expect(nsReadouts(0, 0)).toEqual({ method: '三次', fro: '1.29', smin: `7.8${S}⁻⁴`, smax: '0.78', coef: '1.5σ − 0.5σ³', slope: '1.5', p1: '1.000', min: `7.8${S}⁻⁴`, max: '0.78', err: '1.00' });
    for (const bad of [2, -1, NaN]) expect(() => nsReadouts(bad, 5)).toThrow(`the method switch is 0 or 1, got ${bad}`);
    expect(() => nsReadouts(1, 11)).toThrow('the number of steps must be an integer in [0, 10], got 11');
    // 每个读数离四舍五入的中点都在末位的 0.02 以外（最近的是三次走 10 步的离 1 最远 0.95529，离 0.955 差末位的 0.029）
    const digit = (x: number) => (x >= 0.1 ? 100 : x >= 0.01 ? 1000 : 10 / 10 ** Math.floor(Math.log10(x)));
    for (const m of [0, 1])
      for (let k = 0; k <= 10; k++) {
        const vals = NS_NORMED.map((x) => nsIter(x, m, k));
        for (const x of [Math.min(...vals), Math.max(...vals), Math.max(...vals.map((y) => Math.abs(y - 1))), NS_FRO, NS_NORMED[0], NS_NORMED[15]]) {
          const r = (x * digit(x)) % 1;
          expect(Math.abs(r - 0.5)).toBeGreaterThan(0.02);
        }
      }
  });

  it('the two curves: 126 points of p on [0, 1.25] and 201 points of k steps on 10⁻⁴ to 1', () => {
    const l = nsCurveL(1);
    expect(l).toHaveLength(126);
    expect(l[0]).toEqual([0, 0]);
    expect(l[100]).toEqual([1, nsPoly(1, 1)]);
    expect(l[125][0]).toBe(1.25);
    const r = nsCurveR(0, 3);
    expect(r).toHaveLength(201);
    expect(r[0]).toEqual([-4, nsIter(1e-4, 0, 3)]);
    expect(r[200]).toEqual([0, nsIter(1, 0, 3)]);
    expect(r[100][0]).toBe(-2);
    // 两边的值都在纵轴的 0 到 1.3 里：三次把 [0, 1] 映到 [0, 1]，五次在 [0, 1.25] 上最高约 1.2024
    for (const m of [0, 1]) {
      expect(Math.max(...nsCurveL(m).map(([, y]) => y))).toBeLessThan(1.21);
      for (let k = 0; k <= 10; k++) expect(Math.max(...nsCurveR(m, k).map(([, y]) => y))).toBeLessThan(1.21);
    }
  });
});

describe('NewtonSchulzPlot', () => {
  it('the geometry helpers, with their guards and the layout', () => {
    expect([nsxL(0), nsxL(0.5), nsxL(1), nsxL(1.25)]).toEqual([30, 84.4, 138.8, 166]);
    expect([nsxE(-4), nsxE(-3), nsxE(-2), nsxE(0)]).toEqual([222, 263, 304, 386]);
    expect([nsxR(1e-4), nsxR(0.01), nsxR(1)]).toEqual([222, 304, 386]);
    expect([nsxY(1.3), nsxY(1), nsxY(0.5), nsxY(0)]).toEqual([22, 51.54, 100.77, 150]);
    for (const bad of [-0.01, 1.26, NaN]) expect(() => nsxL(bad)).toThrow(`a singular value in [0, 1.25], got ${bad}`);
    for (const bad of [-4.01, 0.01, NaN]) expect(() => nsxE(bad)).toThrow(`an exponent in [-4, 0], got ${bad}`);
    for (const bad of [9.9e-5, 1.01, NaN]) expect(() => nsxR(bad)).toThrow(`a singular value in [1e-4, 1], got ${bad}`);
    for (const bad of [-0.01, 1.31, NaN]) expect(() => nsxY(bad)).toThrow(`a value in [0, 1.3], got ${bad}`);
    // 右边纵轴的「0.5」（9px，约宽 13）离左边的框还有 20 以上；最右的「1」约宽 5，离画板的右边还要 10；
    // 刻度的字框（9px，约高 10.8）在框的下面；横轴的名字比刻度低 12（低 11 时 412px 宽的屏上量到过压住刻度 0.3）；图例和横轴的名字隔 16，图例的字框离画板的下边还要 2
    expect(NSX.LX + NSX.LW + 20 + 13 + 3).toBeLessThanOrEqual(NSX.RX);
    expect(NSX.RX + NSX.RW + 2.5 + 10).toBeLessThanOrEqual(NSX.W);
    expect(NSX.TICK_Y - 9).toBeGreaterThan(NSX.PY + NSX.PH);
    expect(NSX.NAME_Y - NSX.TICK_Y).toBeGreaterThanOrEqual(12);
    expect(NSX.LEGEND_Y - NSX.NAME_Y).toBeGreaterThanOrEqual(16);
    expect(NSX.LEGEND_Y + 2.7 + 2).toBeLessThanOrEqual(NSX.H);
  });

  it('the frames, the grid, the exact line at 1, the ticks and the titles', () => {
    const h = render(1, 5);
    expect(h).toContain('<text class="nsx__title" x="30" y="16">一步：σ 换成 p(σ)</text><text class="nsx__title" x="222" y="16">走 5 步以后的 16 个奇异值</text>');
    expect(render(0, 10)).toContain('<text class="nsx__title" x="222" y="16">走 10 步以后的 16 个奇异值</text>');
    expect(h).toContain('<rect class="nsx__frame" x="30" y="22" width="136" height="128"></rect><line class="nsx__grid" x1="30" y1="100.77" x2="166" y2="100.77"></line>');
    expect(h).toContain('<rect class="nsx__frame" x="222" y="22" width="164" height="128"></rect><line class="nsx__grid" x1="222" y1="100.77" x2="386" y2="100.77"></line>');
    expect(h).toContain('<line class="nsx__exact" x1="30" y1="51.54" x2="166" y2="51.54"></line>');
    expect(h).toContain('<line class="nsx__exact" x1="222" y1="51.54" x2="386" y2="51.54"></line>');
    expect([...h.matchAll(/class="nsx__ytick" x="([^"]+)" y="([^"]+)" text-anchor="end">([^<]*)</g)].map((m) => `${m[3]}@${m[1]},${m[2]}`)).toEqual(['0.5@27,103.77', '1@27,54.54', '0.5@219,103.77', '1@219,54.54']);
    expect([...h.matchAll(/class="nsx__tick" x="([^"]+)" y="([^"]+)" text-anchor="middle">([^<]*)</g)].map((m) => `${m[3]}@${m[1]},${m[2]}`)).toEqual([
      '0@30,161',
      '0.5@84.4,161',
      '1@138.8,161',
      '10⁻⁴@222,161',
      '10⁻³@263,161',
      '10⁻²@304,161',
      '10⁻¹@345,161',
      '1@386,161',
      'σ@98,173',
      '归一化以后的 σ（对数刻度）@304,173',
    ]);
  });

  it('the curves: the current method in its groups, the other one dashed outside them, on both sides', () => {
    const L = (m: number) => nsCurveL(m).map(([x, y]) => `${nsxL(x)},${nsxY(y)}`).join(' ');
    const R = (m: number, k: number) => nsCurveR(m, k).map(([e, y]) => `${nsxE(e)},${nsxY(y)}`).join(' ');
    for (const [m, k] of [[1, 5], [0, 5], [1, 0], [0, 10]]) {
      const h = render(m, k);
      expect(h).toContain(`<polyline class="nsx__curve nsx__curve--other" points="${L(1 - m)}"></polyline><g class="nsx__poly" data-hl="poly"><polyline class="nsx__hitline" points="${L(m)}"></polyline><polyline class="nsx__curve" points="${L(m)}"></polyline></g><polyline class="nsx__curve nsx__curve--other" points="${R(1 - m, k)}"></polyline><g class="nsx__norm" data-hl="norm">`);
      expect(h).toContain(`<g class="nsx__iter" data-hl="iter"><polyline class="nsx__hitline" points="${R(m, k)}"></polyline><polyline class="nsx__curve" points="${R(m, k)}"></polyline><circle class="nsx__dot"`);
    }
    // 几个点：五次在 σ = 1 处是 0.701，三次是 1；右边 k = 0 时曲线就是 y = σ
    expect(L(1).split(' ')[100]).toBe(`138.8,${nsxY(0.701)}`);
    expect(L(0).split(' ')[100]).toBe('138.8,51.54');
    expect(R(1, 0).split(' ')[200]).toBe('386,51.54');
    expect(R(1, 0).split(' ')[150]).toBe(`345,${nsxY(0.1)}`);
  });

  it('the rug of the 16 normalised singular values in the norm group, and the 16 dots after k steps in the iter group', () => {
    const h = render(1, 5);
    const xs = NS_NORMED.map(nsxR);
    expect(xs[0]).toBe(258.48);
    expect(xs[15]).toBe(381.48);
    const rug = xs.map((x) => `<line class="nsx__rug" x1="${x}" y1="144" x2="${x}" y2="150"></line>`).join('');
    expect(h).toContain(`<g class="nsx__norm" data-hl="norm"><line class="nsx__hitline" x1="258.48" y1="147" x2="381.48" y2="147"></line>${rug}</g>`);
    for (const [m, k] of [[1, 5], [0, 0], [0, 10], [1, 8]]) {
      const dots = NS_NORMED.map((s) => `<circle class="nsx__dot" cx="${nsxR(s)}" cy="${nsxY(nsIter(s, m, k))}" r="2.5"></circle>`).join('');
      expect(render(m, k)).toContain(`${dots}</g><g class="nsx__key">`);
    }
    // 五次走 5 步以后最小的那个值 0.369 落在 0.5 的网格线下面，三次走 0 步时最大的 0.776 在 1 的点线下面
    expect(h).toContain('<circle class="nsx__dot" cx="258.48" cy="113.62" r="2.5"></circle>');
    expect(render(0, 0)).toContain('<circle class="nsx__dot" cx="381.48" cy="73.61" r="2.5"></circle>');
  });

  it('the legend pairs, and each key on one figure group and one readout row', () => {
    const h = render(1, 5);
    expect(h).toContain('<g class="nsx__pair nsx__pair--cur"><line class="nsx__swatch nsx__curve" x1="4" y1="186" x2="16" y2="186"></line><text class="nsx__name" x="20" y="189">当前方法</text></g>');
    expect(h).toContain('<g class="nsx__pair nsx__pair--other"><line class="nsx__swatch nsx__curve nsx__curve--other" x1="72" y1="186" x2="84" y2="186"></line><text class="nsx__name" x="88" y="189">另一个方法</text></g>');
    expect(h).toContain('<g class="nsx__pair nsx__pair--exact"><line class="nsx__swatch nsx__exact" x1="150" y1="186" x2="162" y2="186"></line><text class="nsx__name" x="166" y="189">精确：都是 1</text></g>');
    expect(h).toContain('<g class="nsx__pair nsx__pair--dot"><circle class="nsx__swatch nsx__dot" cx="246" cy="186" r="2.5"></circle><text class="nsx__name" x="252" y="189">奇异值（走 k 步以后）</text></g>');
    for (const [m, k] of [[1, 5], [0, 0], [0, 10]]) {
      const r = render(m, k);
      for (const key of ['norm', 'poly', 'iter']) expect(count(r, new RegExp(`data-hl="${key}"`, 'g'))).toBe(2);
      expect(count(r, /data-hl=/g)).toBe(6);
      expect(count(r, /class="nsx__rug"/g)).toBe(16);
      expect(count(r, /class="nsx__dot"/g)).toBe(16);
      expect(r).not.toContain('<!--');
    }
  });

  it('the readout rows carry their keys and the numbers, and the aria-label says the same', () => {
    const h = render(1, 5);
    expect(['fro', 'smin', 'smax', 'coef', 'slope', 'p1', 'min', 'max', 'err'].map((k) => v(h, k))).toEqual(['1.29', `7.8${S}⁻⁴`, '0.78', '3.4445σ − 4.7750σ³ + 2.0315σ⁵', '3.4445', '0.701', '0.37', '1.16', '0.63']);
    expect(h).toContain(`<p class="nsx__row-read" data-hl="norm">除以 Frobenius 范数 <b data-v="fro">1.29</b> 以后，奇异值从 <b data-v="smin">7.8${S}⁻⁴</b> 到 <b data-v="smax">0.78</b></p>`);
    expect(h).toContain('<p class="nsx__row-read" data-hl="poly">一步 p(σ) = <b data-v="coef">3.4445σ − 4.7750σ³ + 2.0315σ⁵</b>，p′(0) = <b data-v="slope">3.4445</b>，p(1) = <b data-v="p1">0.701</b></p>');
    expect(h).toContain('<p class="nsx__row-read" data-hl="iter">走 5 步以后：最小 <b data-v="min">0.37</b>，最大 <b data-v="max">1.16</b>，离 1 最远 <b data-v="err">0.63</b></p>');
    expect(h).toContain('aria-label="五次 Newton–Schulz、5 步：一步的 p′(0) = 3.4445，p(1) = 0.701；5 步以后最小的奇异值 0.37，最大 1.16，离 1 最远 0.63"');
    expect(h).toContain('<div class="nsx" data-method="1" data-k="5">');
    // 三行的次序：归一化、一步、k 步
    expect([...h.matchAll(/<p class="nsx__row-read" data-hl="(\w+)"/g)].map((m) => m[1])).toEqual(['norm', 'poly', 'iter']);
    const c = render(0, 10);
    expect(['coef', 'slope', 'p1', 'min', 'max', 'err'].map((k) => v(c, k))).toEqual(['1.5σ − 0.5σ³', '1.5', '1.000', '0.045', '1.00', '0.96']);
    expect(c).toContain('<p class="nsx__row-read" data-hl="iter">走 10 步以后：最小 <b data-v="min">0.045</b>');
    expect(c).toContain('aria-label="三次 Newton–Schulz、10 步：一步的 p′(0) = 1.5，p(1) = 1.000；10 步以后最小的奇异值 0.045，最大 1.00，离 1 最远 0.96"');
    expect(c).toContain('<div class="nsx" data-method="0" data-k="10">');
  });

  it('the explorer starts at the quintic with 5 steps, with the two slider labels and the note', () => {
    const html = renderToStaticMarkup(<NewtonSchulzExplorer />);
    expect(html).toContain('<figure class="viz-explorable" aria-label="Newton–Schulz 迭代：切换三次和五次的多项式、拖动步数，看奇异值怎样被推向 1">');
    expect(html).toContain(
      '<p class="nsx__note">示意：一个矩阵的 16 个奇异值从 10⁻³ 到 1 按对数均匀取，先除以 Frobenius 范数（右边底下的短线），再走 k 步 Newton–Schulz 迭代。每一步把每个奇异值 σ 换成 p(σ) = aσ + bσ³ + cσ⁵（左边），奇异向量不变，所以只看奇异值就够了；精确的正交化把它们都换成 1（点线）。三次的系数 (1.5, −0.5, 0) 是经典的迭代，五次的 (3.4445, −4.7750, 2.0315) 是 Keller Jordan 的博客和 torch 2.12.0、2.15.0 的 torch.optim.Muon 的默认值。图里的数都在 float64 里精确算出，torch 实际在 bfloat16 里算。</p>',
    );
    expect([...html.matchAll(/<span>([^<]*)<\/span>/g)].map((m) => m[1])).toEqual(['方法', '步数 k']);
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((m) => m[1])).toEqual(['五次', '5']);
    expect(html).toContain('<div class="nsx" data-method="1" data-k="5">');
    expect(html).not.toContain('<!--');
  });

  it('NS_PARAMS: the method and step sliders, with every step’s format', () => {
    expect(NS_PARAMS.some((q) => 'step' in q)).toBe(false);
    expect(NS_PARAMS.map((q) => [q.key, q.label, q.min, q.max, q.initial])).toEqual([
      ['m', '方法', 0, 1, 1],
      ['k', '步数 k', 0, 10, 5],
    ]);
    expect([0, 1].map((i) => NS_PARAMS[0].format(i))).toEqual(['三次', '五次']);
    expect(Array.from({ length: 11 }, (_, i) => NS_PARAMS[1].format(i))).toEqual(['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '10']);
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/newton-schulz.test.tsx`
Expected：失败，报找不到 `../../src/components/viz/NewtonSchulzExplorer`（文件还不存在）。

- [ ] **Step 3: 奇异值、两个多项式、读数和几何**

新建 `src/lib/newton-schulz.ts`：

```ts
/**
 * muon 的图的设定（示意）：一个矩阵的 16 个奇异值从 10⁻³ 到 1 按对数均匀取，先除以 Frobenius 范数 ‖G‖_F，再走 k 步 Newton–Schulz 迭代。
 * 每一步把每个奇异值 σ 换成 p(σ) = aσ + bσ³ + cσ⁵，奇异向量不变，所以只看奇异值就够了；精确的正交化 UVᵀ 把它们都换成 1。
 * 三次的系数 (1.5, −0.5, 0) 是经典的 Newton–Schulz 迭代；五次的 (3.4445, −4.7750, 2.0315) 是 Keller Jordan 2024 年的博客和
 * torch 2.12.0、2.15.0 的 torch.optim.Muon 的默认值。
 */
export const NS_METHODS: readonly string[] = ['三次', '五次'];
export const NS_COEFFS: readonly (readonly [number, number, number])[] = [
  [1.5, -0.5, 0],
  [3.4445, -4.775, 2.0315],
];
export const NS_FORMULAS: readonly string[] = ['1.5σ − 0.5σ³', '3.4445σ − 4.7750σ³ + 2.0315σ⁵'];
/** 步数滑块的最大值 */
export const NS_KMAX = 10;
export const NS_INIT = { method: 1, k: 5 } as const;
/** 16 个奇异值 10^(−3 + 3i/15)，i = 0, 1, …, 15 */
export const NS_SIGMAS: readonly number[] = Array.from({ length: 16 }, (_, i) => 10 ** (-3 + (3 * i) / 15));
/** 这个矩阵的 Frobenius 范数：奇异值的平方和开方，约 1.29 */
export const NS_FRO = Math.hypot(...NS_SIGMAS);
/** 除以 Frobenius 范数以后的奇异值：7.8 × 10⁻⁴ 到 0.78 */
export const NS_NORMED: readonly number[] = NS_SIGMAS.map((s) => s / NS_FRO);

function checkMethod(method: number) {
  if (!(method === 0 || method === 1)) throw new Error(`the method switch is 0 or 1, got ${method}`);
}
function checkK(k: number) {
  if (!(Number.isInteger(k) && k >= 0 && k <= NS_KMAX)) throw new Error(`the number of steps must be an integer in [0, 10], got ${k}`);
}
function checkSigma(x: number) {
  if (!(x >= 0 && Number.isFinite(x))) throw new Error(`a singular value must be a non-negative finite number, got ${x}`);
}

/** 一步的多项式 p(σ) = aσ + bσ³ + cσ⁵，写成 σ(a + σ²(b + cσ²))，Python 的孪生用同一个式子，结果逐位一样 */
export function nsPoly(x: number, method: number): number {
  checkSigma(x);
  checkMethod(method);
  const [a, b, c] = NS_COEFFS[method];
  const y = x * x;
  return x * (a + y * (b + c * y));
}

/** 走 k 步：p 复合 k 次 */
export function nsIter(x: number, method: number, k: number): number {
  checkK(k);
  let v = x;
  for (let i = 0; i < k; i++) v = nsPoly(v, method);
  return v;
}

const SUP: Record<string, string> = { '-': '⁻', '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹' };
/** 读数的写法：0.1 以上两位小数，0.01 到 0.1 三位小数，0.01 以下两位有效数字的科学记数法（「7.8 × 10⁻⁴」，中间是不换行的空格） */
export function nsFmt(x: number): string {
  if (!(x > 0 && Number.isFinite(x))) throw new Error(`a positive finite number, got ${x}`);
  if (x >= 0.1) return x.toFixed(2);
  if (x >= 0.01) return x.toFixed(3);
  const [mant, exp] = x.toExponential(1).split('e');
  return `${mant}\u00a0×\u00a010${exp.split('').map((c) => SUP[c]).join('')}`;
}

/** 离 1 最远的距离 max |x − 1|：正交化以后的矩阵和精确的 UVᵀ 在谱范数下差这么多 */
export function nsErr(values: readonly number[]): number {
  if (values.length === 0) throw new Error('at least one value');
  return Math.max(...values.map((x) => Math.abs(x - 1)));
}

/** NewtonSchulzExplorer 的读数：归一化（‖G‖_F 和归一化以后最小、最大的奇异值）、一步的多项式（p′(0) = a 照原样写，p(1) = a + b + c 三位小数）、k 步以后 16 个奇异值的最小值、最大值和离 1 最远的距离 */
export function nsReadouts(method: number, k: number) {
  checkMethod(method);
  const v = NS_NORMED.map((x) => nsIter(x, method, k));
  const [a, b, c] = NS_COEFFS[method];
  return {
    method: NS_METHODS[method],
    fro: NS_FRO.toFixed(2),
    smin: nsFmt(NS_NORMED[0]),
    smax: nsFmt(NS_NORMED[15]),
    coef: NS_FORMULAS[method],
    slope: String(a),
    p1: (a + b + c).toFixed(3),
    min: nsFmt(Math.min(...v)),
    max: nsFmt(Math.max(...v)),
    err: nsFmt(nsErr(v)),
  };
}

/** 图的几何：左边是 σ（0 到 1.25）对 p(σ)，右边是归一化以后的 σ（对数，10⁻⁴ 到 1）对 k 步以后的值；两边纵轴都是 0 到 1.3 */
export const NSX = {
  W: 400,
  H: 194,
  LX: 30,
  LW: 136,
  SMAX: 1.25,
  RX: 222,
  RW: 164,
  LOGMIN: -4,
  PY: 22,
  PH: 128,
  YMAX: 1.3,
  RUG: 6,
  TICK_Y: 161,
  NAME_Y: 173,
  LEGEND_Y: 189,
} as const;

/** 左边：σ 的横坐标 */
export function nsxL(x: number): number {
  if (!(x >= 0 && x <= NSX.SMAX)) throw new Error(`a singular value in [0, 1.25], got ${x}`);
  return Number((NSX.LX + (x * NSX.LW) / NSX.SMAX).toFixed(2));
}
/** 右边：以 10 为底的指数 e（−4 到 0）的横坐标 */
export function nsxE(e: number): number {
  if (!(e >= NSX.LOGMIN && e <= 0)) throw new Error(`an exponent in [-4, 0], got ${e}`);
  return Number((NSX.RX + ((e - NSX.LOGMIN) * NSX.RW) / -NSX.LOGMIN).toFixed(2));
}
/** 右边：σ 的横坐标（对数），σ 在 10⁻⁴ 到 1 之间 */
export function nsxR(x: number): number {
  if (!(x >= 1e-4 && x <= 1)) throw new Error(`a singular value in [1e-4, 1], got ${x}`);
  return nsxE(Math.log10(x));
}
/** 两边共用的纵坐标 */
export function nsxY(y: number): number {
  if (!(y >= 0 && y <= NSX.YMAX)) throw new Error(`a value in [0, 1.3], got ${y}`);
  return Number((NSX.PY + ((NSX.YMAX - y) * NSX.PH) / NSX.YMAX).toFixed(2));
}
/** 左边的曲线：σ = 0, 0.01, …, 1.25 时的 p(σ) */
export function nsCurveL(method: number): [number, number][] {
  return Array.from({ length: 126 }, (_, i) => [i / 100, nsPoly(i / 100, method)]);
}
/** 右边的曲线：指数 e = −4 + i/50（i = 0, 1, …, 200）处 σ = 10^e 走 k 步以后的值，返回 [e, 值] */
export function nsCurveR(method: number, k: number): [number, number][] {
  return Array.from({ length: 201 }, (_, i) => {
    const e = NSX.LOGMIN + i / 50;
    return [e, nsIter(10 ** e, method, k)];
  });
}
```

图里的数都是精确的：16 个奇异值按固定的式子取，多项式在 float64 里复合 $k$ 次。Newton–Schulz 迭代只改奇异值、不改奇异向量（每一步是 $X \leftarrow aX + b(XX^\top)X + c(XX^\top)^2X$，代入 $X = U\Sigma V^\top$ 就是 $U\,p(\Sigma)\,V^\top$），所以只看奇异值就够了；Task 2 的 pytest 拿 float64 的奇异值分解核对 `newton_schulz`，Python 孪生的读数又和本文件逐个对上。五次的系数是 `torch` 2.12.0 和 2.15.0 的 `torch.optim.Muon` 的默认值（规划时读了两个版本的源码），它们在 bfloat16 里算，图在 float64 里算，Task 2 的页面在图下的说明和提示框里写明。

- [ ] **Step 4: 组件**

新建 `src/components/viz/NewtonSchulzExplorer.tsx`：

```tsx
import { NS_INIT, NS_KMAX, NS_METHODS, NS_NORMED, NSX, nsCurveL, nsCurveR, nsIter, nsReadouts, nsxE, nsxL, nsxR, nsxY } from '../../lib/newton-schulz';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

/** 纵轴不标 0：右边的「0」会压住横轴最左的「10⁻⁴」 */
const Y_TICKS: readonly (readonly [number, string])[] = [
  [0.5, '0.5'],
  [1, '1'],
];
const L_TICKS: readonly (readonly [number, string])[] = [
  [0, '0'],
  [0.5, '0.5'],
  [1, '1'],
];
const R_TICKS: readonly (readonly [number, string])[] = [
  [-4, '10⁻⁴'],
  [-3, '10⁻³'],
  [-2, '10⁻²'],
  [-1, '10⁻¹'],
  [0, '1'],
];
const left = (method: number) => nsCurveL(method).map(([x, y]) => `${nsxL(x)},${nsxY(y)}`).join(' ');
const right = (method: number, k: number) => nsCurveR(method, k).map(([e, y]) => `${nsxE(e)},${nsxY(y)}`).join(' ');

/**
 * 左边：一步的多项式 p(σ)（当前方法实线、另一个方法虚线），点线是精确的正交化（都换成 1）。
 * 右边：归一化以后的 σ（对数刻度）走 k 步以后的值，底下的短线是 16 个奇异值归一化以后的位置，圆点是它们走 k 步以后的值。
 * 联动 key：norm（右边底下的短线和第一行读数 ↔ muon.py 里除以 Frobenius 范数的一行）、poly（左边当前方法的曲线和第二行读数 ↔ 一步的多项式那一行）、
 * iter（右边当前方法的曲线和圆点、第三行读数 ↔ 循环 k 次的那一行）。
 * 图例没有 key：「另一个方法」和「精确」不在任何一组里，点亮哪一组都变淡；「当前方法」讲两边的实线（poly、iter），「奇异值」讲圆点（iter），点亮的组里没有它讲的东西时变淡。
 */
export function NewtonSchulzPlot({ method, k }: { method: number; k: number }) {
  const rd = nsReadouts(method, k);
  const other = 1 - method;
  const bottom = NSX.PY + NSX.PH;
  const y1 = nsxY(1);
  const rug = bottom - NSX.RUG / 2;
  return (
    <div className="nsx" data-method={method} data-k={k}>
      <Board
        width={NSX.W}
        height={NSX.H}
        label={`${rd.method} Newton–Schulz、${k} 步：一步的 p′(0) = ${rd.slope}，p(1) = ${rd.p1}；${k} 步以后最小的奇异值 ${rd.min}，最大 ${rd.max}，离 1 最远 ${rd.err}`}
      >
        <text className="nsx__title" x={NSX.LX} y={NSX.PY - 6}>
          一步：σ 换成 p(σ)
        </text>
        <text className="nsx__title" x={NSX.RX} y={NSX.PY - 6}>
          {`走 ${k} 步以后的 16 个奇异值`}
        </text>
        {[NSX.LX, NSX.RX].map((x0) => (
          <g key={x0}>
            <rect className="nsx__frame" x={x0} y={NSX.PY} width={x0 === NSX.LX ? NSX.LW : NSX.RW} height={NSX.PH} />
            <line className="nsx__grid" x1={x0} y1={nsxY(0.5)} x2={x0 + (x0 === NSX.LX ? NSX.LW : NSX.RW)} y2={nsxY(0.5)} />
            {Y_TICKS.map(([v, s]) => (
              <text key={s} className="nsx__ytick" x={x0 - 3} y={nsxY(v) + 3} textAnchor="end">
                {s}
              </text>
            ))}
            <line className="nsx__exact" x1={x0} y1={y1} x2={x0 + (x0 === NSX.LX ? NSX.LW : NSX.RW)} y2={y1} />
          </g>
        ))}
        {L_TICKS.map(([x, s]) => (
          <text key={`l${s}`} className="nsx__tick" x={nsxL(x)} y={NSX.TICK_Y} textAnchor="middle">
            {s}
          </text>
        ))}
        {R_TICKS.map(([e, s]) => (
          <text key={`r${s}`} className="nsx__tick" x={nsxE(e)} y={NSX.TICK_Y} textAnchor="middle">
            {s}
          </text>
        ))}
        <text className="nsx__tick" x={NSX.LX + NSX.LW / 2} y={NSX.NAME_Y} textAnchor="middle">
          σ
        </text>
        <text className="nsx__tick" x={NSX.RX + NSX.RW / 2} y={NSX.NAME_Y} textAnchor="middle">
          归一化以后的 σ（对数刻度）
        </text>
        <polyline className="nsx__curve nsx__curve--other" points={left(other)} />
        <g className="nsx__poly" data-hl="poly">
          <polyline className="nsx__hitline" points={left(method)} />
          <polyline className="nsx__curve" points={left(method)} />
        </g>
        <polyline className="nsx__curve nsx__curve--other" points={right(other, k)} />
        <g className="nsx__norm" data-hl="norm">
          <line className="nsx__hitline" x1={nsxR(NS_NORMED[0])} y1={rug} x2={nsxR(NS_NORMED[15])} y2={rug} />
          {NS_NORMED.map((s, i) => (
            <line key={i} className="nsx__rug" x1={nsxR(s)} y1={bottom - NSX.RUG} x2={nsxR(s)} y2={bottom} />
          ))}
        </g>
        <g className="nsx__iter" data-hl="iter">
          <polyline className="nsx__hitline" points={right(method, k)} />
          <polyline className="nsx__curve" points={right(method, k)} />
          {NS_NORMED.map((s, i) => (
            <circle key={i} className="nsx__dot" cx={nsxR(s)} cy={nsxY(nsIter(s, method, k))} r={2.5} />
          ))}
        </g>
        <g className="nsx__key">
          <g className="nsx__pair nsx__pair--cur">
            <line className="nsx__swatch nsx__curve" x1={4} y1={NSX.LEGEND_Y - 3} x2={16} y2={NSX.LEGEND_Y - 3} />
            <text className="nsx__name" x={20} y={NSX.LEGEND_Y}>
              当前方法
            </text>
          </g>
          <g className="nsx__pair nsx__pair--other">
            <line className="nsx__swatch nsx__curve nsx__curve--other" x1={72} y1={NSX.LEGEND_Y - 3} x2={84} y2={NSX.LEGEND_Y - 3} />
            <text className="nsx__name" x={88} y={NSX.LEGEND_Y}>
              另一个方法
            </text>
          </g>
          <g className="nsx__pair nsx__pair--exact">
            <line className="nsx__swatch nsx__exact" x1={150} y1={NSX.LEGEND_Y - 3} x2={162} y2={NSX.LEGEND_Y - 3} />
            <text className="nsx__name" x={166} y={NSX.LEGEND_Y}>
              精确：都是 1
            </text>
          </g>
          <g className="nsx__pair nsx__pair--dot">
            <circle className="nsx__swatch nsx__dot" cx={246} cy={NSX.LEGEND_Y - 3} r={2.5} />
            <text className="nsx__name" x={252} y={NSX.LEGEND_Y}>
              奇异值（走 k 步以后）
            </text>
          </g>
        </g>
      </Board>
      <div className="nsx__read">
        <p className="nsx__row-read" data-hl="norm">
          {'除以 Frobenius 范数 '}
          <b data-v="fro">{rd.fro}</b>
          {' 以后，奇异值从 '}
          <b data-v="smin">{rd.smin}</b>
          {' 到 '}
          <b data-v="smax">{rd.smax}</b>
        </p>
        <p className="nsx__row-read" data-hl="poly">
          {'一步 p(σ) = '}
          <b data-v="coef">{rd.coef}</b>
          {'，p′(0) = '}
          <b data-v="slope">{rd.slope}</b>
          {'，p(1) = '}
          <b data-v="p1">{rd.p1}</b>
        </p>
        <p className="nsx__row-read" data-hl="iter">
          {`走 ${k} 步以后：最小 `}
          <b data-v="min">{rd.min}</b>
          {'，最大 '}
          <b data-v="max">{rd.max}</b>
          {'，离 1 最远 '}
          <b data-v="err">{rd.err}</b>
        </p>
      </div>
    </div>
  );
}

/** 两个滑块：方法、步数；导出给单元测试核对 */
export const NS_PARAMS = [
  { key: 'm', label: '方法', min: 0, max: 1, initial: NS_INIT.method, format: (v: number) => NS_METHODS[v] },
  { key: 'k', label: '步数 k', min: 0, max: NS_KMAX, initial: NS_INIT.k, format: (v: number) => `${v}` },
];

export default function NewtonSchulzExplorer() {
  return (
    <Explorable label="Newton–Schulz 迭代：切换三次和五次的多项式、拖动步数，看奇异值怎样被推向 1" params={NS_PARAMS}>
      {({ m, k }) => (
        <>
          <NewtonSchulzPlot method={m} k={k} />
          <p className="nsx__note">
            示意：一个矩阵的 16 个奇异值从 10⁻³ 到 1 按对数均匀取，先除以 Frobenius 范数（右边底下的短线），再走 k 步 Newton–Schulz 迭代。每一步把每个奇异值 σ 换成 p(σ) = aσ + bσ³ + cσ⁵（左边），奇异向量不变，所以只看奇异值就够了；精确的正交化把它们都换成 1（点线）。三次的系数 (1.5, −0.5, 0) 是经典的迭代，五次的 (3.4445, −4.7750, 2.0315) 是 Keller Jordan 的博客和 torch 2.12.0、2.15.0 的 torch.optim.Muon 的默认值。图里的数都在 float64 里精确算出，torch 实际在 bfloat16 里算。
          </p>
        </>
      )}
    </Explorable>
  );
}
```

两边的曲线和底下的短线都细，各垫一条 12px 的透明粗线接指针；看得见的线、圆点、短线、刻度和图例自己不接指针。纵轴不标 0：右边的「0」会压住横轴最左的「10⁻⁴」。横轴的名字比刻度低 12（14a 的终审在 412px 宽的屏上量到低 11 时压住刻度 0.3 到 0.4），图例再低 16。图例按对变淡：「另一个方法」和「精确：都是 1」不在任何一组里，点亮哪一组都变淡；「当前方法」在 `poly`、`iter` 点亮时不变淡，「奇异值」只在 `iter` 点亮时不变淡。

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/newton-schulz.test.tsx`
Expected：`Tests  16 passed (16)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- NewtonSchulzExplorer（muon 的 Explorable；数据和几何在 src/lib/newton-schulz.ts） ---------- */
/* 两边的曲线和底下的短线都细：各垫一条透明的粗线接指针，看得见的线、圆点、短线和刻度自己不接 */
/* 图例没有 key：「另一个方法」和「精确」不在任何一组里，点亮哪一组都变淡；「当前方法」讲两边的实线（poly、iter），「奇异值」讲圆点（iter），点亮的组里没有它讲的东西时变淡 */
.viz-svg .nsx__name, .viz-svg .nsx__title { font-family: var(--font-sans); font-size: 10px; fill: var(--text); }
.viz-svg .nsx__ytick, .viz-svg .nsx__tick { font-size: 9px; fill: var(--text-2); }
.viz-svg .nsx__name, .viz-svg .nsx__title, .viz-svg .nsx__ytick, .viz-svg .nsx__tick { pointer-events: none; }
.nsx__frame { fill: none; stroke: var(--border); stroke-width: 1; }
.nsx__grid { stroke: var(--border); stroke-width: 1; }
.nsx__exact { stroke: var(--text); stroke-width: 1; stroke-dasharray: 1 2; }
.nsx__curve { fill: none; stroke: var(--accent); stroke-width: 1.5; }
.nsx__curve--other { stroke: var(--viz-muted); stroke-dasharray: 4 3; }
.nsx__rug { stroke: var(--text); stroke-width: 1; }
.nsx__dot { fill: var(--accent); stroke: var(--surface); stroke-width: 1; }
.viz-svg .nsx__frame, .viz-svg .nsx__grid, .viz-svg .nsx__exact, .viz-svg .nsx__curve, .viz-svg .nsx__rug, .viz-svg .nsx__dot, .viz-svg .nsx__swatch { pointer-events: none; }
.viz-svg .nsx__hitline, .viz-svg [data-hl-on] .nsx__hitline { fill: none; stroke: transparent; stroke-width: 12px; pointer-events: stroke; }
.viz-svg [data-hl-on] .nsx__curve, .viz-svg [data-hl-on] .nsx__rug { stroke: var(--link-hl); stroke-width: 2.5px; }
.viz-svg [data-hl-on] .nsx__dot { fill: var(--link-hl); stroke: var(--text); stroke-width: 1px; }
.nsx__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.nsx__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.nsx__read b { color: var(--accent); white-space: nowrap; }
.nsx__row-read[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
html[data-hl-active] .viz-svg .nsx__pair--other, html[data-hl-active] .viz-svg .nsx__pair--exact { opacity: 0.25; }
html[data-hl-active]:not(:has(.nsx__poly[data-hl-on], .nsx__iter[data-hl-on])) .viz-svg .nsx__pair--cur { opacity: 0.25; }
html[data-hl-active]:not(:has(.nsx__iter[data-hl-on])) .viz-svg .nsx__pair--dot { opacity: 0.25; }
.nsx__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/newton-schulz.test.tsx`，看到失败后恢复（先 `cp <文件> .superpowers/sdd/14b-logs/bak/<文件名>.bak`，看完 `cp` 回来，再 `cmp` 确认一样）。第 1 到 48 条改 `src/lib/newton-schulz.ts`，第 49 到 93 条改 `src/components/viz/NewtonSchulzExplorer.tsx`：

`src/lib/newton-schulz.ts`：

1. `  [3.4445, -4.775, 2.0315],\n];` 改成 `  [3.4445, 2.0315, -4.775],\n];`（五次的 b、c 对调）：`11 failed`
2. `  [3.4445, -4.775, 2.0315],\n];` 改成 `  [-4.775, 3.4445, 2.0315],\n];`（五次的 a、b 对调）：`11 failed`
3. `  [3.4445, -4.775, 2.0315],\n];` 改成 `  [1.5, -0.5, 0],\n];`（五次用了三次的系数）：`7 failed`
4. `  [1.5, -0.5, 0],\n  [3.4445` 改成 `  [-0.5, 1.5, 0],\n  [3.4445`（三次的 a、b 对调）：`11 failed`
5. `  return x * (a + y * (b + c * y));` 改成 `  return x * (a + y * (b + c * x));`（五次项写成 σ⁴）：`10 failed`
6. `  return x * (a + y * (b + c * y));` 改成 `  return a + y * (b + c * y);`（少乘一个 σ）：`10 failed`
7. `  return x * (a + y * (b + c * y));` 改成 `  return x * (a + x * (b + c * y));`（三次项写成 σ²）：`10 failed`
8. `  for (let i = 0; i < k; i++) v = nsPoly(v, method);` 改成 `  for (let i = 0; i <= k; i++) v = nsPoly(v, method);`（多走一步）：`5 failed`
9. `  for (let i = 0; i < k; i++) v = nsPoly(v, method);` 改成 `  for (let i = 1; i < k; i++) v = nsPoly(v, method);`（少走一步）：`4 failed`
10. `export const NS_FRO = Math.hypot(...NS_SIGMAS);` 改成 `export const NS_FRO = Math.max(...NS_SIGMAS);`（Frobenius 范数换成谱范数（最大的奇异值））：`5 failed`
11. `export const NS_FRO = Math.hypot(...NS_SIGMAS);` 改成 `export const NS_FRO = NS_SIGMAS.reduce((s, x) => s + x * x, 0);`（平方和不开方）：`5 failed`
12. `NS_SIGMAS.map((s) => s / NS_FRO);` 改成 `NS_SIGMAS.map((s) => s);`（不归一化）：`5 failed`
13. `10 ** (-3 + (3 * i) / 15)` 改成 `10 ** (-3 + (3 * i) / 16)`（奇异值的间距错）：`5 failed`
14. `  if (x >= 0.1) return x.toFixed(2);` 改成 `  if (x > 0.1) return x.toFixed(2);`（0.1 本身归到三位小数）：`1 failed`
15. `  if (x >= 0.01) return x.toFixed(3);` 改成 `  if (x > 0.01) return x.toFixed(3);`（0.01 本身归到科学记数法）：`1 failed`
16. `  if (x >= 0.01) return x.toFixed(3);` 改成 `  if (x >= 0.01) return x.toFixed(2);`（0.01 到 0.1 只留两位小数）：`3 failed`
17. `x.toExponential(1).split('e')` 改成 `x.toExponential(2).split('e')`（科学记数法多一位）：`3 failed`
18. ``${mant}\u00a0×\u00a010${` 改成 ``${mant} × 10${`（不换行的空格换成普通空格）：`3 failed`
19. `    min: nsFmt(Math.min(...v)),\n    max: nsFmt(Math.max(...v)),` 改成 `    min: nsFmt(Math.max(...v)),\n    max: nsFmt(Math.min(...v)),`（最小、最大对调）：`2 failed`
20. `  return Math.max(...values.map((x) => Math.abs(x - 1)));` 改成 `  return 1 - Math.min(...values);`（离 1 最远只看最小值）：`1 failed`
21. `  return Math.max(...values.map((x) => Math.abs(x - 1)));` 改成 `  return Math.max(...values.map((x) => x - 1)) + 1e-9;`（离 1 最远不取绝对值）：`6 failed`
22. `    slope: String(a),` 改成 `    slope: a.toFixed(2),`（p′(0) 只留两位小数）：`2 failed`
23. `    p1: (a + b + c).toFixed(3),` 改成 `    p1: (a + b).toFixed(3),`（p(1) 少加 c）：`2 failed`
24. `    fro: NS_FRO.toFixed(2),` 改成 `    fro: NS_FRO.toFixed(3),`（Frobenius 范数三位小数）：`2 failed`
25. `    smin: nsFmt(NS_NORMED[0]),\n    smax: nsFmt(NS_NORMED[15]),` 改成 `    smin: nsFmt(NS_NORMED[15]),\n    smax: nsFmt(NS_NORMED[0]),`（归一化以后的最小、最大对调）：`2 failed`
26. `  if (!(method === 0 || method === 1))` 改成 `  if (!(method === 0 || method === 1 || method === 2))`（方法的开关接受 2）：`2 failed`
27. `  if (!(Number.isInteger(k) && k >= 0 && k <= NS_KMAX))` 改成 `  if (!(Number.isInteger(k) && k >= 0 && k < NS_KMAX))`（步数的守卫在 10 收紧）：`8 failed`
28. `  if (!(Number.isInteger(k) && k >= 0 && k <= NS_KMAX))` 改成 `  if (!(Number.isInteger(k) && k >= 0 && k <= NS_KMAX + 1))`（步数的守卫在 10 放宽）：`2 failed`
29. `  if (!(Number.isInteger(k) && k >= 0 && k <= NS_KMAX))` 改成 `  if (!(Number.isInteger(k) && k >= -1 && k <= NS_KMAX))`（步数的守卫在 0 放宽）：`1 failed`
30. `  if (!(Number.isInteger(k) && k >= 0 && k <= NS_KMAX))` 改成 `  if (!(k >= 0 && k <= NS_KMAX))`（步数不查整数）：`1 failed`
31. `  if (!(x >= 0 && Number.isFinite(x))) throw new Error(`a singular value must` 改成 `  if (!(x > 0 && Number.isFinite(x))) throw new Error(`a singular value must`（奇异值的守卫在 0 收紧）：`8 failed`
32. `  if (!(x >= 0 && Number.isFinite(x))) throw new Error(`a singular value must` 改成 `  if (!(x >= -1e-9 && Number.isFinite(x))) throw new Error(`a singular value must`（奇异值的守卫在 0 放宽）：`1 failed`
33. `  if (!(x >= 0 && Number.isFinite(x))) throw new Error(`a singular value must` 改成 `  if (!(x >= 0)) throw new Error(`a singular value must`（奇异值不查有限）：`1 failed`
34. `  if (!(x > 0 && Number.isFinite(x))) throw new Error(`a positive finite number` 改成 `  if (!(x >= 0 && Number.isFinite(x))) throw new Error(`a positive finite number`（读数的守卫接受 0）：`1 failed`
35. `  if (!(x >= 0 && x <= NSX.SMAX)) throw` 改成 `  if (!(x >= 0 && x < NSX.SMAX)) throw`（左边横坐标的守卫在 1.25 收紧）：`7 failed`
36. `  if (!(x >= 0 && x <= NSX.SMAX)) throw` 改成 `  if (!(x >= -0.01 && x <= NSX.SMAX)) throw`（左边横坐标的守卫在 0 放宽）：`1 failed`
37. `  if (!(e >= NSX.LOGMIN && e <= 0)) throw` 改成 `  if (!(e >= NSX.LOGMIN && e <= 0.01)) throw`（指数的守卫在 0 放宽）：`1 failed`
38. `  if (!(e >= NSX.LOGMIN && e <= 0)) throw` 改成 `  if (!(e > NSX.LOGMIN && e <= 0)) throw`（指数的守卫在 −4 收紧）：`7 failed`
39. `  if (!(x >= 1e-4 && x <= 1)) throw` 改成 `  if (!(x >= 9e-5 && x <= 1)) throw`（右边横坐标的守卫在 10⁻⁴ 放宽）：`1 failed`
40. `  if (!(x >= 1e-4 && x <= 1)) throw` 改成 `  if (!(x >= 1e-4 && x < 1)) throw`（右边横坐标的守卫在 1 收紧）：`1 failed`
41. `  if (!(y >= 0 && y <= NSX.YMAX)) throw` 改成 `  if (!(y >= 0 && y <= NSX.YMAX + 0.05)) throw`（纵坐标的守卫在 1.3 放宽）：`1 failed`
42. `  if (!(y >= 0 && y <= NSX.YMAX)) throw` 改成 `  if (!(y > 0 && y <= NSX.YMAX)) throw`（纵坐标的守卫在 0 收紧）：`7 failed`
43. `  NAME_Y: 173,` 改成 `  NAME_Y: 172,`（横轴的名字只比刻度低 11）：`2 failed`
44. `  LEGEND_Y: 189,` 改成 `  LEGEND_Y: 188,`（图例和横轴的名字只隔 15）：`2 failed`
45. `  RX: 222,` 改成 `  RX: 198,`（右边的面板挪得离左边太近）：`4 failed`
46. `  return Array.from({ length: 126 }, (_, i) => [i / 100, nsPoly(i / 100, method)]);` 改成 `  return Array.from({ length: 125 }, (_, i) => [i / 100, nsPoly(i / 100, method)]);`（左边的曲线少画到 1.25）：`1 failed`
47. `    const e = NSX.LOGMIN + i / 50;` 改成 `    const e = NSX.LOGMIN + i / 40;`（右边曲线的间距错）：`7 failed`
48. `    return [e, nsIter(10 ** e, method, k)];` 改成 `    return [e, nsIter(10 ** e, method, Math.max(0, k - 1))];`（右边的曲线少走一步）：`1 failed`
`src/components/viz/NewtonSchulzExplorer.tsx`：

49. `<polyline className="nsx__curve nsx__curve--other" points={left(other)} />` 改成 `<polyline className="nsx__curve nsx__curve--other" points={left(method)} />`（左边的虚线画成当前方法）：`1 failed`
50. `<polyline className="nsx__curve" points={left(method)} />` 改成 `<polyline className="nsx__curve" points={left(other)} />`（左边的实线画成另一个方法）：`1 failed`
51. `<polyline className="nsx__hitline" points={left(method)} />` 改成 `<polyline className="nsx__hitline" points={left(other)} />`（左边的粗线垫在另一个方法上）：`1 failed`
52. `<polyline className="nsx__curve nsx__curve--other" points={right(other, k)} />` 改成 `<polyline className="nsx__curve nsx__curve--other" points={right(other, 0)} />`（右边的虚线不走 k 步）：`1 failed`
53. `<polyline className="nsx__curve" points={right(method, k)} />` 改成 `<polyline className="nsx__curve" points={right(other, k)} />`（右边的实线画成另一个方法）：`1 failed`
54. `<polyline className="nsx__hitline" points={right(method, k)} />` 改成 `<polyline className="nsx__hitline" points={right(method, 0)} />`（右边的粗线不走 k 步）：`1 failed`
55. `cy={nsxY(nsIter(s, method, k))}` 改成 `cy={nsxY(nsIter(s, other, k))}`（圆点用另一个方法）：`1 failed`
56. `cy={nsxY(nsIter(s, method, k))}` 改成 `cy={nsxY(nsIter(s, method, 0))}`（圆点不走 k 步）：`1 failed`
57. `<circle key={i} className="nsx__dot" cx={nsxR(s)}` 改成 `<circle key={i} className="nsx__dot" cx={nsxR(NS_NORMED[15 - i])}`（圆点的横坐标倒过来）：`1 failed`
58. `<line key={i} className="nsx__rug" x1={nsxR(s)} y1={bottom - NSX.RUG} x2={nsxR(s)} y2={bottom} />` 改成 `<line key={i} className="nsx__rug" x1={nsxR(s)} y1={bottom - 2 * NSX.RUG} x2={nsxR(s)} y2={bottom} />`（短线画长一倍）：`1 failed`
59. `  const rug = bottom - NSX.RUG / 2;` 改成 `  const rug = bottom - NSX.RUG;`（短线的粗线挪到短线的顶上）：`1 failed`
60. `<line className="nsx__hitline" x1={nsxR(NS_NORMED[0])} y1={rug} x2={nsxR(NS_NORMED[15])} y2={rug} />` 改成 `<line className="nsx__hitline" x1={nsxR(NS_NORMED[1])} y1={rug} x2={nsxR(NS_NORMED[15])} y2={rug} />`（短线的粗线从第二个起）：`1 failed`
61. `  const y1 = nsxY(1);` 改成 `  const y1 = nsxY(1.2);`（点线画在 1.2）：`1 failed`
62. `  [0.5, '0.5'],\n  [1, '1'],\n];\nconst L_TICKS` 改成 `  [0.5, '0.5'],\n  [1, '1.0'],\n];\nconst L_TICKS`（纵轴的「1」写成「1.0」）：`1 failed`
63. `  [-3, '10⁻³'],\n  [-2, '10⁻²'],` 改成 `  [-3, '10⁻²'],\n  [-2, '10⁻³'],`（右边的两个刻度对调）：`1 failed`
64. `  [0.5, '0.5'],\n  [1, '1'],\n];\nconst R_TICKS` 改成 `  [0.5, '0.5'],\n  [1.25, '1'],\n];\nconst R_TICKS`（左边的「1」放到 1.25）：`1 failed`
65. `<line className="nsx__grid" x1={x0} y1={nsxY(0.5)}` 改成 `<line className="nsx__grid" x1={x0} y1={nsxY(0.6)}`（网格线不在 0.5）：`1 failed`
66. `<text className="nsx__tick" x={NSX.LX + NSX.LW / 2} y={NSX.NAME_Y} textAnchor="middle">\n          σ\n` 改成 `<text className="nsx__tick" x={NSX.LX + NSX.LW / 2} y={NSX.TICK_Y + 11} textAnchor="middle">\n          σ\n`（左边横轴的名字只低 11）：`1 failed`
67. `          一步：σ 换成 p(σ)\n` 改成 `          一步：p(σ)\n`（左边的标题改了）：`1 failed`
68. `{`走 ${k} 步以后的 16 个奇异值`}` 改成 `{'走 k 步以后的 16 个奇异值'}`（右边的标题不写步数）：`1 failed`
69. `              当前方法\n` 改成 `              另一个方法\n`（图例「当前方法」的名字改了）：`1 failed`
70. `<g className="nsx__pair nsx__pair--cur">` 改成 `<g className="nsx__pair nsx__pair--other">`（「当前方法」挂到 other 的组上）：`1 failed`
71. `<g className="nsx__pair nsx__pair--dot">` 改成 `<g className="nsx__pair nsx__pair--exact">`（「奇异值」挂到 exact 的组上）：`1 failed`
72. `<line className="nsx__swatch nsx__exact" x1={150}` 改成 `<line className="nsx__swatch nsx__curve" x1={150}`（「精确」的色块画成实线）：`1 failed`
73. `              精确：都是 1\n` 改成 `              精确：UVᵀ\n`（图例「精确」的名字改了）：`1 failed`
74. `<g className="nsx__poly" data-hl="poly">` 改成 `<g className="nsx__poly" data-hl="iter">`（左边的曲线挂到 iter）：`2 failed`
75. `<g className="nsx__norm" data-hl="norm">` 改成 `<g className="nsx__norm" data-hl="iter">`（短线挂到 iter）：`3 failed`
76. `<p className="nsx__row-read" data-hl="poly">` 改成 `<p className="nsx__row-read" data-hl="norm">`（第二行读数挂到 norm）：`2 failed`
77. `<b data-v="min">{rd.min}</b>` 改成 `<b data-v="max">{rd.min}</b>`（读数的 key min 换成 max）：`1 failed`
78. `<b data-v="smin">{rd.smin}</b>` 改成 `<b data-v="smin">{rd.smax}</b>`（归一化的最小值读成最大值）：`1 failed`
79. `<b data-v="err">{rd.err}</b>` 改成 `<b data-v="err">{rd.max}</b>`（离 1 最远读成最大值）：`1 failed`
80. `<b data-v="slope">{rd.slope}</b>` 改成 `<b data-v="slope">{rd.p1}</b>`（p′(0) 读成 p(1)）：`1 failed`
81. `{'，p(1) = '}` 改成 `{'，p(0) = '}`（第二行的字改了）：`1 failed`
82. `{`走 ${k} 步以后：最小 `}` 改成 `{'走 k 步以后：最小 '}`（第三行不写步数）：`1 failed`
83. `{' 以后，奇异值从 '}` 改成 `{'，奇异值从 '}`（第一行的字改了）：`1 failed`
84. `label={`${rd.method} Newton–Schulz、${k} 步：` 改成 `label={`${rd.method} Newton–Schulz：`（aria-label 不写步数）：`1 failed`
85. `，离 1 最远 ${rd.err}`}` 改成 `，离 1 最远 ${rd.max}`}`（aria-label 的离 1 最远写成最大值）：`1 failed`
86. `<div className="nsx" data-method={method} data-k={k}>` 改成 `<div className="nsx" data-method={method} data-k={k + 1}>`（data-k 多 1）：`2 failed`
87. `{ key: 'm', label: '方法',` 改成 `{ key: 'm', label: '多项式',`（滑块的名字改了）：`2 failed`
88. `label: '步数 k', min: 0, max: NS_KMAX, initial: NS_INIT.k,` 改成 `label: '步数 k', min: 0, max: NS_KMAX - 1, initial: NS_INIT.k,`（步数滑块少一档）：`1 failed`
89. `label: '步数 k', min: 0, max: NS_KMAX, initial: NS_INIT.k,` 改成 `label: '步数 k', min: 0, max: NS_KMAX, initial: 3,`（步数的初值改了）：`2 failed`
90. `initial: NS_INIT.method, format: (v: number) => NS_METHODS[v] }` 改成 `initial: 0, format: (v: number) => NS_METHODS[v] }`（方法的初值改成三次）：`2 failed`
91. `format: (v: number) => `${v}` }` 改成 `format: (v: number) => `${v} 步` }`（步数的写法改了）：`2 failed`
92. `          <NewtonSchulzPlot method={m} k={k} />` 改成 `          <NewtonSchulzPlot method={k % 2} k={m} />`（两个滑块接反）：`1 failed`
93. `精确的正交化把它们都换成 1（点线）` 改成 `精确的正交化把它们都换成 1`（说明少了「点线」）：`1 failed`

lib 的几条是 brief 点名的几种错（五次的 $a$、$b$、$c$ 对调，五次用了三次的系数，Frobenius 范数换成谱范数或者不开方，不归一化，多走或少走一步）和多项式的写法、读数的写法、读数、守卫（每个守卫的两侧都放宽或收紧一格，测试在两侧各钉了一个值）、版面的几个常数；组件的几条是两边的曲线、粗线、短线、圆点、点线、刻度、标题、图例的色块和名字、联动的 key、读数的 key 和写法、aria-label，最后几条是 `NS_PARAMS` 的名字、范围、初值、写法和两个滑块接反。「离 1 最远只看最小值」在图的 16 个值上和 $\max\lvert x - 1\rvert$ 一样（图里总是最小的那个离 1 最远），所以单独导出了 `nsErr`，测试另取两组让上面那一侧更远。

- [ ] **Step 8: README**

`README.md`，图组件清单里 `AbsPosExplorer` 那一条的开头（13b 写的），前面插一条 `NewtonSchulzExplorer`（14a 的 `SteepestExplorer` 那一条在它前面）：

原文：

```yaml
  - `AbsPosExplorer`（absolute-position 的 Explorable，
```

改成：

```yaml
  - `NewtonSchulzExplorer`（muon 的 Explorable，`client:visible`）：一个矩阵的 16 个奇异值从 10⁻³ 到 1 按对数均匀取，除以 Frobenius 范数以后（7.8 × 10⁻⁴ 到 0.78）走 k 步 Newton–Schulz 迭代，每一步把每个奇异值 σ 换成 p(σ) = aσ + bσ³ + cσ⁵。左边是一步的 p(σ)（σ 从 0 到 1.25，当前方法实线、另一个虚线），右边是归一化以后的 σ（对数刻度，10⁻⁴ 到 1）走 k 步以后的值，底下的短线是 16 个奇异值归一化以后的位置，圆点是它们走 k 步以后的值；两边的点线是精确的正交化（都是 1）。两个滑块是「方法」（三次 (1.5, −0.5, 0)、五次 (3.4445, −4.7750, 2.0315)，初值五次）和「步数 k」（0 到 10，初值 5）。三行读数：Frobenius 范数和归一化以后最小、最大的奇异值，一步的多项式和 p′(0)、p(1)，k 步以后 16 个值的最小值、最大值和离 1 最远的距离。数据和几何在 `src/lib/newton-schulz.ts`（`nsPoly`、`nsIter`、`nsFmt`、`nsReadouts`、`nsCurveL`、`nsCurveR`），图里的数都在 float64 里精确算出。滑块的参数导出成 `NS_PARAMS` 给单元测试核对。联动 key：`norm`（右边底下的短线和第一行读数）、`poly`（左边当前方法的曲线和第二行读数）、`iter`（右边当前方法的曲线和圆点、第三行读数）。
  - `AbsPosExplorer`（absolute-position 的 Explorable，
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  146 passed (146)`、`Tests  1443 passed (1443)`（多了 `newton-schulz.test.tsx` 的 16 个）；pytest `1231 passed`（和开始前一样）；`131 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（没有这个 venv 就跳过）
Expected：`1231 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1784 passed`、`12 skipped`（和开始前一样，本任务没有页面）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -c "nsx__" src/styles/viz.css`
Expected：`22`（新加的一节里写了 `nsx__` 的行；开始前是 0）。

- [ ] **Step 10: 图的源文件里的措辞和缩写**

Run: `command grep -n "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少\|乘以\|单作者\|省.*倍\|慢.*倍" src/lib/newton-schulz.ts src/components/viz/NewtonSchulzExplorer.tsx tests/unit/newton-schulz.test.tsx`
Expected：没有输出。

Run: `python3 -I .superpowers/sdd/14b-logs/scripts/figabbr.py src/components/viz/NewtonSchulzExplorer.tsx src/lib/newton-schulz.ts`
Expected：`NewtonSchulzExplorer.tsx []` 和 `newton-schulz.ts []`（图里没有全大写的词；精确的正交化写成「都是 1」，不写 `UVᵀ` 这样会被当成缩写的字）。

- [ ] **Step 11: 提交**

```bash
git add src/lib/newton-schulz.ts src/components/viz/NewtonSchulzExplorer.tsx tests/unit/newton-schulz.test.tsx src/styles/viz.css README.md
git commit -m "feat: NewtonSchulzExplorer, muon's Explorable: 16 singular values from 10^-3 to 1 (log-spaced) divided by the Frobenius norm 1.29 (7.8e-4 to 0.78) and taken through k Newton-Schulz steps, each step mapping sigma to p(sigma) = a sigma + b sigma^3 + c sigma^5 with the singular vectors unchanged; on the left the one-step p on [0, 1.25] (current method solid, the other dashed), on the right the k-step map on a log axis from 10^-4 to 1 with a rug of the 16 normalised values and their 16 dots after k steps, the exact orthogonalisation as a dotted line at 1 on both sides; sliders for the method (the cubic (1.5, -0.5, 0) and the quintic (3.4445, -4.7750, 2.0315) of Keller Jordan's blog and torch 2.12.0 and 2.15.0's torch.optim.Muon, starting at the quintic) and k from 0 to 10 (starting at 5); readouts of the Frobenius norm and the normalised extremes, the polynomial with p'(0) and p(1) (3.4445 and 0.701 for the quintic), and the minimum, maximum and largest distance from 1 after k steps (0.37, 1.16 and 0.63 at the start; 0.68, 1.13 and 0.32 from 7 steps on; the cubic's 0.045 after 10 steps), all exact in float64; data and geometry in src/lib/newton-schulz.ts with guards on both sides, NS_PARAMS exported, the keys norm, poly and iter, a unit test pinning every setting's readouts (none near a rounding midpoint), the polynomial against its expanded form, the cubic converging and the quintic stalling, the positions of the frames, ticks, curves, rug and dots, the legend pairs (each dimming when the lit group holds nothing it describes), readout rows and slider labels (93 mutations killed), the nsx__ CSS section and README's figure list (Vitest 146 files / 1443 tests, pytest 1231, 131 pages)"
```

---

### Task 2: muon 知识点（Explorable 在 Task 1），优化器模块的第四页；lion-sign-descent、adamw-weight-decay 指过来，lora、deltanet-family 单向指过来

**推荐模型：** standard（解法、测试、页面、spec 照抄；lion-sign-descent 两处、adamw-weight-decay 两处、lora 一处、deltanet-family 一处、两个已有 spec 共四处、README 两处各按原文替换）

**Files:**
- Create: `solutions/optimization/muon.py`、`solutions/optimization/test_muon.py`、`src/content/topics/optimization/muon.mdx`、`tests/e2e/muon.spec.ts`
- Modify: `src/content/topics/optimization/lion-sign-descent.mdx`（「直觉」第三段的末尾、`related`）、`src/content/topics/optimization/adamw-weight-decay.mdx`（「直觉」里指针那一段的末尾、`related`）、`src/content/topics/sft-peft/lora.mdx`（「LoRA 一定要用 Adam 吗？」那个追问的末尾）、`src/content/topics/architectures/deltanet-family.mdx`（「几种变体怎么选？」那个追问的末尾）、`tests/e2e/lion-sign-descent.spec.ts`（最后一个测试的名字、`related` 和模块页的断言，去掉首页卡片的断言）、`tests/e2e/adamw-weight-decay.spec.ts`（`related` 的断言）、`README.md`（联动 key、解法清单）

**Interfaces:**
- Consumes：Task 1 的 `NewtonSchulzExplorer`（默认导出，`client:visible`；滑块名「方法」「步数 k」；联动 key `norm`、`poly`、`iter`；类名和读数的 `b[data-v]` 见 Task 1 的 Produces）和 `src/lib/newton-schulz.ts` 的 `nsPoly`、`nsIter`、`nsFmt`、`nsErr`、`nsReadouts`（本任务的 `figure_poly`、`figure_iter`、`figure_fmt`、`figure_err`、`figure_readouts` 和它们逐个对上，单元测试里的两张读数表原样抄进 pytest，守卫的话一字不差）；14a 的 `lion.py` 的 `_num`、`_js`（本任务的文件里各抄一份，不 import）；lion-sign-descent、adamw-weight-decay、lora、deltanet-family 的原文和 `related`，两个 14a spec 的断言（见「依赖已有页面的原文」）。
- Produces：
  - `solutions/optimization/muon.py`（NumPy，必做；测试用 CPU 上的 `torch`）：region 里的 `newton_schulz(G, coeffs=QUINTIC, steps=5, eps=1e-7)`（返回和 `G` 一样形状的矩阵，不改调用者的数组）、`muon_step(W, G, buf, lr, momentum=0.95, nesterov=True, weight_decay=0.1, adjust_lr='original', coeffs=QUINTIC, steps=5, eps=1e-7)`（返回新的权重和动量缓冲）；region 外的常数 `QUINTIC`、`CUBIC`、`METHODS`、`FORMULAS`、`KMAX`、`SIGMAS`、`FRO`、`NORMED`，`_num`、`_js`、守卫 `_check_matrix`、`_check_ns`、`_check_step`、`_check_method`、`_check_k`、`_check_sigma`，图的孪生 `figure_poly`、`figure_iter`、`figure_fmt`、`figure_err`、`figure_readouts`。代码里挂的 key：`norm`、`poly`、`iter`，各一行。
  - 页面 `optimization/muon`：标题「Muon 与 MuonClip：Newton–Schulz 正交化」，`order: 4`，6 道题 `muon-steepest`（概念）、`muon-ns`（概念）、`muon-calc`（计算）、`muon-compare`（对比）、`muon-which`（概念）、`muon-code`（手撕）；`related: [lion-sign-descent, adamw-weight-decay]`（Task 3 在两页之间加 shampoo-soap）。
  - lion-sign-descent 的 `related` 末尾加本页（共 3 个，Task 3 再加 shampoo-soap），adamw-weight-decay 的 `related` 末尾加本页（共 3 个），两页的「直觉」各加一句指向本页；lora、deltanet-family 各在一个追问的末尾加一句指向本页，`related` 不动（lora 已有 5 个；本页不指回这两页）。qk-norm、attention-variants 是 `reviewed: true`，不改，本页单向指过去。`lion-sign-descent.spec.ts` 的模块页只核对前三页、首页卡片的数交给本页的 spec；`adamw-weight-decay.spec.ts` 的 `related` 跟着改。README 的联动 key 清单在 lion-sign-descent 的 key 后面多了本页的一段、解法清单在 `optimization/lion.py` 那一条后面多了 `optimization/muon.py` 一条。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/optimization/test_muon.py`：

```python
import math

import numpy as np
import pytest
import torch
import torch.optim._muon as tmuon

from muon import (
    CUBIC,
    FRO,
    KMAX,
    NORMED,
    QUINTIC,
    SIGMAS,
    _js,
    figure_err,
    figure_fmt,
    figure_iter,
    figure_poly,
    figure_readouts,
    muon_step,
    newton_schulz,
)

S = '\u00a0×\u00a010'
# 和 tests/unit/newton-schulz.test.tsx 的表一样：k 步以后 16 个奇异值的最小值 / 最大值 / 离 1 最远的距离，按 k = 0, 1, …, 10 排
CUBIC_ROW = f'7.8{S}⁻⁴/0.78/1.00 1.2{S}⁻³/0.93/1.00 1.7{S}⁻³/0.99/1.00 2.6{S}⁻³/1.00/1.00 3.9{S}⁻³/1.00/1.00 5.9{S}⁻³/1.00/0.99 8.8{S}⁻³/1.00/0.99 0.013/1.00/0.99 0.020/1.00/0.98 0.030/1.00/0.97 0.045/1.00/0.96'
QUINTIC_ROW = f'7.8{S}⁻⁴/0.78/1.00 2.7{S}⁻³/1.18/1.00 9.2{S}⁻³/1.17/0.99 0.032/1.20/0.97 0.11/1.18/0.89 0.37/1.16/0.63 0.69/1.20/0.31 0.68/1.13/0.32 0.68/1.13/0.32 0.68/1.13/0.32 0.68/1.13/0.32'


def _mat(shape, seed):
    return np.random.default_rng(seed).standard_normal(shape)


def _svd_ns(G, coeffs, steps, eps=1e-7):
    """参照：先做奇异值分解，再对每个奇异值 σ/max(‖G‖_F, eps) 用 k 次多项式，奇异向量不动"""
    U, s, Vt = np.linalg.svd(G, full_matrices=False)
    x = s / max(np.linalg.norm(G), eps)
    a, b, c = coeffs
    for _ in range(steps):
        x = a * x + b * x**3 + c * x**5
    return (U * x) @ Vt


def _orth(n, seed):
    q, r = np.linalg.qr(_mat((n, n), seed))
    return q * np.sign(np.diag(r))


SHAPES = ((4, 8), (8, 4), (16, 16), (5, 3), (1, 6), (6, 1))


def test_newton_schulz_only_moves_the_singular_values():
    # 每一步是 X ← aX + b(XXᵀ)X + c(XXᵀ)²X，代入 X = UΣVᵀ 就是 U p(Σ) Vᵀ：和先分解、再对奇异值逐个用多项式一样
    for i, shape in enumerate(SHAPES):
        G = _mat(shape, i)
        for coeffs in (QUINTIC, CUBIC):
            for steps in (0, 1, 2, 5, 6):
                got = newton_schulz(G, coeffs, steps)
                assert got.shape == G.shape
                # float64 里每步几次矩阵乘，元素不超过 1.21，几步的舍入累计在 10⁻¹⁵ 量级；容差 10⁻¹²，实测最大 1.8 × 10⁻¹⁵（torch 2.12.0、2.15.0 的环境一样）
                np.testing.assert_allclose(got, _svd_ns(G, coeffs, steps), rtol=0, atol=1e-12)


def test_tall_matrices_go_through_the_wide_one():
    # 行比列多时先转置（XXᵀ 是小的那个 Gram 矩阵），最后转置回来：G 和 Gᵀ 走的是同一串运算，结果逐位互为转置
    for shape in ((8, 4), (6, 1), (5, 3)):
        G = _mat(shape, 7)
        assert np.array_equal(newton_schulz(G), newton_schulz(G.T).T)
    # 宽的矩阵不转置：XXᵀ 是行数 × 行数
    assert newton_schulz(_mat((2, 50), 3)).shape == (2, 50)


def test_the_cubic_converges_to_uv_t_and_the_quintic_does_not():
    # 条件数不大的满秩矩阵，经典的三次走 30 步就是精确的正交化 UVᵀ；五次停在离 1 大约 0.3 的地方
    U, V = _orth(6, 1), _orth(6, 2)
    s = np.array([1.0, 0.8, 0.5, 0.3, 0.2, 0.1])
    G = (U * s) @ V.T
    # 三次在 1 附近二次收敛，30 步以后离 UVᵀ 只剩舍入；容差 10⁻¹²，实测 5.6 × 10⁻¹⁶
    np.testing.assert_allclose(newton_schulz(G, CUBIC, 30), U @ V.T, rtol=0, atol=1e-12)
    sv = np.linalg.svd(newton_schulz(G, QUINTIC, 30), compute_uv=False)
    assert sv.min() > 0.68 and sv.max() < 1.21
    assert np.abs(sv - 1).max() > 0.25
    # 精确的正交化正交：(UVᵀ)ᵀ(UVᵀ) = I；容差 10⁻¹²，实测 2.2 × 10⁻¹⁶
    O = newton_schulz(G, CUBIC, 30)
    np.testing.assert_allclose(O.T @ O, np.eye(6), rtol=0, atol=1e-12)


def test_the_figure_matrix_after_five_steps():
    # 图里的矩阵：16 个奇异值 10^(−3 + 3i/15)，奇异向量随机取。走 k 步以后的奇异值就是图里的 16 个圆点
    U, V = _orth(16, 4), _orth(16, 5)
    G = (U * np.array(SIGMAS)) @ V.T
    for coeffs, method in ((CUBIC, 0), (QUINTIC, 1)):
        for k in (0, 1, 5, 10):
            sv = np.sort(np.linalg.svd(newton_schulz(G, coeffs, k), compute_uv=False))
            want = np.sort([figure_iter(x, method, k) for x in NORMED])
            # 奇异值分解本身带 10⁻¹⁵ 量级的误差，10 步的复合再放大一些；容差 10⁻¹²，实测 1.1 × 10⁻¹⁴
            np.testing.assert_allclose(sv, want, rtol=0, atol=1e-12)
    sv5 = np.linalg.svd(newton_schulz(G, QUINTIC, 5), compute_uv=False)
    assert figure_readouts(1, 5)['min'] == f'{sv5.min():.2f}' == '0.37'
    assert figure_readouts(1, 5)['max'] == f'{sv5.max():.2f}' == '1.16'


def test_dividing_by_the_frobenius_norm_and_where_eps_goes():
    G = _mat((3, 5), 11)
    n = np.linalg.norm(G)
    # 0 步就是归一化：除以 Frobenius 范数（不是谱范数），最大的奇异值小于 1；容差：一次除法，实测 0
    np.testing.assert_allclose(newton_schulz(G, steps=0), G / n, rtol=0, atol=1e-15)
    assert np.linalg.norm(newton_schulz(G, steps=0)) == pytest.approx(1, abs=1e-15)
    assert np.linalg.svd(newton_schulz(G, steps=0), compute_uv=False).max() < 1
    # eps 是分母的下限，不是加在分母上：‖G‖_F = 1 时结果不变，‖G‖_F 比 eps 小时除以 eps（三行都是一次除法，容差 10⁻¹⁵，实测 0；eps 加在分母上差 10⁻⁷）
    G1 = G / n
    np.testing.assert_allclose(newton_schulz(G1, steps=0), G1, rtol=0, atol=1e-15)
    tiny = G1 * 5e-8
    np.testing.assert_allclose(newton_schulz(tiny, steps=0), tiny / 1e-7, rtol=0, atol=1e-15)
    np.testing.assert_allclose(newton_schulz(tiny, steps=0, eps=1e-9), G1, rtol=0, atol=1e-15)
    # 零矩阵：不出 NaN
    assert np.array_equal(newton_schulz(np.zeros((3, 4))), np.zeros((3, 4)))


def test_newton_schulz_guards_and_inputs():
    G = _mat((3, 4), 0)
    before = G.copy()
    newton_schulz(G)
    assert np.array_equal(G, before)
    assert newton_schulz(G.tolist()).shape == (3, 4)
    for bad in (np.ones(4), np.ones((2, 2, 2)), 3.0):
        with pytest.raises(ValueError, match=r'^Muon only takes 2-D matrices, got shape '):
            newton_schulz(bad)
    for bad in ((1.0, 2.0), (1.0, 2.0, float('nan')), (1.0, 2.0, 3.0, 4.0)):
        with pytest.raises(ValueError, match=r'^three finite coefficients a, b, c, got '):
            newton_schulz(G, bad)
    for bad, s in ((-1, '-1'), (100, '100'), (2.5, '2.5'), (True, 'True'), (float('nan'), 'NaN')):
        with pytest.raises(ValueError, match=rf'^the number of steps must be an integer in \[0, 100\), got {s}$'):
            newton_schulz(G, steps=bad)
    newton_schulz(G, steps=99)
    newton_schulz(G, steps=0)
    for bad, s in ((0, '0'), (-1e-7, '-1e-7'), (float('inf'), 'Infinity')):
        with pytest.raises(ValueError, match=rf'^eps must be a positive finite number, got {s}$'):
            newton_schulz(G, eps=bad)


def _ns_float64(grad, ns_coefficients, ns_steps, eps):
    """torch 2.12.0、2.15.0 的 _zeropower_via_newtonschulz 逐行照抄，只把 bfloat16 换成 float64"""
    a, b, c = ns_coefficients
    ortho_grad = grad.to(dtype=torch.float64, copy=True)
    if grad.size(0) > grad.size(1):
        ortho_grad = ortho_grad.T
    ortho_grad.div_(ortho_grad.norm().clamp(min=eps))
    for _ in range(ns_steps):
        gram_matrix = ortho_grad @ ortho_grad.T
        gram_update = torch.addmm(gram_matrix, gram_matrix, gram_matrix, beta=b, alpha=c)
        ortho_grad = torch.addmm(ortho_grad, gram_update, ortho_grad, beta=a)
    if grad.size(0) > grad.size(1):
        ortho_grad = ortho_grad.T
    return ortho_grad


def _torch_run(W0, grads, kw, monkeypatch=None):
    p = torch.nn.Parameter(torch.tensor(W0, dtype=torch.float64))
    opt = torch.optim.Muon([p], **kw)
    if monkeypatch is not None:
        monkeypatch.setattr(tmuon, '_zeropower_via_newtonschulz', _ns_float64)
    out = []
    for g in grads:
        p.grad = torch.tensor(g, dtype=torch.float64)
        opt.step()
        out.append((p.detach().numpy().copy(), opt.state[p]['momentum_buffer'].numpy().copy()))
    return out


SETS = (
    {'lr': 0.02},
    {'lr': 0.02, 'nesterov': False},
    {'lr': 0.01, 'momentum': 0.9, 'weight_decay': 0.0},
    {'lr': 0.05, 'weight_decay': 0.3, 'adjust_lr_fn': 'match_rms_adamw'},
    {'lr': 1e-3, 'momentum': 0.0, 'ns_steps': 3},
)


def _ours_kw(kw):
    o = {'lr': kw['lr']}
    for k in ('momentum', 'nesterov', 'weight_decay'):
        if k in kw:
            o[k] = kw[k]
    if 'adjust_lr_fn' in kw:
        o['adjust_lr'] = kw['adjust_lr_fn']
    if 'ns_steps' in kw:
        o['steps'] = kw['ns_steps']
    return o


@pytest.mark.parametrize('shape', [(8, 4), (4, 8), (6, 6)])
@pytest.mark.parametrize('kw', SETS)
def test_muon_step_matches_torch_with_a_float64_newton_schulz(kw, shape, monkeypatch):
    # torch.optim.Muon（2.12.0、2.15.0）的一步：缓冲 lerp_ 成指数移动平均，Nesterov 时 grad.lerp(buf, β)，Newton–Schulz，
    # 权重先乘 1 − ηλ（没调过的学习率），再减调过的学习率乘正交化的更新。只把它的 Newton–Schulz 换成 float64 的照抄，其余照原样跑 20 步
    rng = np.random.default_rng(0)
    W0 = rng.standard_normal(shape)
    grads = [rng.standard_normal(shape) for _ in range(20)]
    ref = _torch_run(W0, grads, kw, monkeypatch)
    W, buf = W0, np.zeros(shape)
    for g, (tw, tb) in zip(grads, ref):
        W, buf = muon_step(W, g, buf, **_ours_kw(kw))
        # torch 的 lerp 和本文件的 βb + (1 − β)g 末位不同，Newton–Schulz 把差放大几倍，20 步累计在 10⁻¹⁵ 量级；容差 10⁻¹²，权重实测最大 6.7 × 10⁻¹⁶、缓冲 2.2 × 10⁻¹⁶（两个版本一样）
        np.testing.assert_allclose(W, tw, rtol=0, atol=1e-12)
        np.testing.assert_allclose(buf, tb, rtol=0, atol=1e-12)


def test_muon_step_against_the_unchanged_torch_muon_in_bfloat16():
    # 原样的 torch.optim.Muon 在 bfloat16 里做 Newton–Schulz：只比一步，按 bfloat16 放宽。
    # bfloat16 的单位舍入是 2⁻⁸ ≈ 0.0039，5 步大约 15 次舍入，输出的元素不超过 1.21，误差的粗上界约 0.07；容差 0.08，
    # 规划时在本机的 torch 2.12.0 和 2.15.0 上这四个矩阵实测最大 0.029（两个版本一样）
    for i, shape in enumerate(((8, 4), (4, 8), (16, 16), (3, 5))):
        rng = np.random.default_rng(10 + i)
        W0, g = rng.standard_normal(shape), rng.standard_normal(shape)
        (tw, tb), = _torch_run(W0, [g], {'lr': 0.02})
        W, buf = muon_step(W0, g, np.zeros(shape), 0.02)
        scale = 0.02 * math.sqrt(max(1, shape[0] / shape[1]))
        np.testing.assert_allclose((W - tw) / scale, 0, rtol=0, atol=0.08)
        # 缓冲不经过 Newton–Schulz，两边都是 float64；容差 10⁻¹⁵，实测 0
        np.testing.assert_allclose(buf, tb, rtol=0, atol=1e-15)
        # torch 的更新确实在 bfloat16 里：(W0(1 − ηλ) − W) / 调过的学习率，每个数都是 bfloat16 能表示的
        upd = torch.tensor((W0 * (1 - 0.02 * 0.1) - tw) / scale)
        # 减法和除法在 float64 里各带一点舍入（实测离最近的 bfloat16 数最多 8.9 × 10⁻¹⁵），不在 bfloat16 里的数一般差 10⁻⁴ 量级；容差 10⁻⁹
        assert torch.allclose(upd, upd.bfloat16().double(), rtol=0, atol=1e-9)


def test_torch_muon_defaults_and_shape_checks():
    p = torch.nn.Parameter(torch.zeros(3, 4))
    d = torch.optim.Muon([p]).defaults
    assert (d['lr'], d['weight_decay'], d['momentum'], d['nesterov'], d['ns_steps'], d['eps'], d['adjust_lr_fn']) == (1e-3, 0.1, 0.95, True, 5, 1e-7, None)
    assert tuple(d['ns_coefficients']) == QUINTIC
    # 本文件的默认值和 torch 一样（学习率没有默认值）
    W, buf = muon_step(np.ones((3, 4)), np.ones((3, 4)), np.zeros((3, 4)), 1e-3)
    W2, _ = muon_step(np.ones((3, 4)), np.ones((3, 4)), np.zeros((3, 4)), 1e-3, 0.95, True, 0.1, 'original', QUINTIC, 5, 1e-7)
    assert np.array_equal(W, W2)
    # torch 不收不是二维的参数（norm 的增益、bias 这类一维的，要交给 AdamW）
    with pytest.raises(ValueError, match='Muon only supports 2D parameters'):
        torch.optim.Muon([torch.nn.Parameter(torch.zeros(5))])
    with pytest.raises(ValueError, match=r'^Muon only takes 2-D matrices, got shape \(5,\)$'):
        muon_step(np.zeros(5), np.zeros(5), np.zeros(5), 1e-3)


def test_the_two_ways_of_scaling_the_learning_rate():
    rng = np.random.default_rng(3)
    for shape in ((8, 2), (2, 8), (64, 64)):
        W0, g = rng.standard_normal(shape), rng.standard_normal(shape)
        m = 0.95
        O = newton_schulz((1 - m) * g + m * ((1 - m) * g))  # 第 1 步：缓冲是 (1 − β)g，Nesterov 再和 g 插值一次
        for adjust, scale in (('original', math.sqrt(max(1, shape[0] / shape[1]))), ('match_rms_adamw', 0.2 * math.sqrt(max(shape)))):
            W, _ = muon_step(W0, g, np.zeros(shape), 0.01, weight_decay=0.0, adjust_lr=adjust)
            # 同样的运算，只是先后不同；容差 10⁻¹⁵，实测 0
            np.testing.assert_allclose(W, W0 - 0.01 * scale * O, rtol=0, atol=1e-15)
    # 高的矩阵按 √(行/列) 放大，宽的不变：(8, 2) 是 2 倍，(2, 8) 是 1 倍
    assert math.sqrt(max(1, 8 / 2)) == 2 and math.sqrt(max(1, 2 / 8)) == 1
    with pytest.raises(ValueError, match=r"^adjust_lr must be 'original' or 'match_rms_adamw', got 'spectral_unclamped'$"):
        muon_step(W0, g, np.zeros(shape), 0.01, adjust_lr='spectral_unclamped')


def test_match_rms_adamw_gives_an_update_rms_of_0_2_lr():
    # 2502.16982 v1 的引理 1：满秩的 UVᵀ 的均方根是 1/√max(A, B)；式 (4) 乘上 0.2√max(A, B)，更新的均方根就是 0.2η
    rng = np.random.default_rng(5)
    for shape in ((16, 4), (4, 16), (32, 32)):
        U, _ = np.linalg.qr(rng.standard_normal((shape[0], min(shape))))
        V, _ = np.linalg.qr(rng.standard_normal((shape[1], min(shape))))
        g = (U * np.linspace(1, 0.5, min(shape))) @ V.T  # 条件数 2，三次 40 步就是精确的正交化
        W0 = rng.standard_normal(shape)
        W, _ = muon_step(W0, g, np.zeros(shape), 0.01, momentum=0.0, weight_decay=0.0, adjust_lr='match_rms_adamw', coeffs=CUBIC, steps=40)
        rms = math.sqrt(np.mean((W - W0) ** 2))
        # 三次收敛以后 UVᵀ 只剩舍入；容差 10⁻¹²，实测 2.2 × 10⁻¹⁸，下一行 2.8 × 10⁻¹⁷
        assert rms == pytest.approx(0.2 * 0.01, abs=1e-12)
        assert math.sqrt(np.mean((U @ V.T) ** 2)) == pytest.approx(1 / math.sqrt(max(shape)), abs=1e-12)
    # 4096 × 4096：学习率放大 0.2 × 64 = 12.8 倍，UVᵀ 的均方根是 1/64
    assert 0.2 * math.sqrt(4096) == pytest.approx(12.8, abs=1e-12)


def test_the_sum_form_of_the_momentum_gives_the_same_step():
    # 2502.16982 v1 的式 (1) 和 torch 的注释写成 B ← βB + G、Nesterov 时 G + βB；torch 的代码是 B ← βB + (1 − β)G。
    # 两种写法的缓冲差一个固定的倍数 1/(1 − β)，Newton–Schulz 先除以 Frobenius 范数，一步一样；缓冲不一样
    rng = np.random.default_rng(8)
    shape = (4, 6)  # 宽的矩阵，学习率不放大
    W, buf, Ws, bs = np.zeros(shape), np.zeros(shape), np.zeros(shape), np.zeros(shape)
    for _ in range(10):
        g = rng.standard_normal(shape)
        W, buf = muon_step(W, g, buf, 0.02)
        bs = 0.95 * bs + g
        Ws = Ws * (1 - 0.02 * 0.1) - 0.02 * newton_schulz(g + 0.95 * bs)
        # 缓冲正好差 1/(1 − β) = 20 倍：舍入在 10⁻¹⁵ 量级；容差 10⁻¹²，实测 8.0 × 10⁻¹⁵
        np.testing.assert_allclose(bs, buf / 0.05, rtol=0, atol=1e-12)
    # 归一化把倍数消掉；容差 10⁻¹²，实测 6.9 × 10⁻¹⁷
    np.testing.assert_allclose(W, Ws, rtol=0, atol=1e-12)


def test_weight_decay_uses_the_plain_learning_rate_before_the_update():
    # 梯度和缓冲都是 0 时只剩衰减：W(1 − ηλ)，(8, 2) 的学习率放大 2 倍，衰减不放大（同样的乘法，容差 10⁻¹⁵，实测 0）
    W0 = np.arange(16.0).reshape(8, 2)
    W, buf = muon_step(W0, np.zeros((8, 2)), np.zeros((8, 2)), 0.02, weight_decay=0.1)
    np.testing.assert_allclose(W, W0 * (1 - 0.002), rtol=0, atol=1e-15)
    assert np.array_equal(buf, np.zeros((8, 2)))
    # 衰减在更新之前：W(1 − ηλ) − η'O，不是 (W − η'O)(1 − ηλ)（同样的运算，容差 10⁻¹⁵，实测 0；对调的写法差 3.6 × 10⁻³）
    rng = np.random.default_rng(9)
    W0, g = rng.standard_normal((4, 4)), rng.standard_normal((4, 4))
    W, _ = muon_step(W0, g, np.zeros((4, 4)), 0.1, weight_decay=0.5)
    m = 0.95
    O = newton_schulz((1 - m) * g + m * ((1 - m) * g))
    np.testing.assert_allclose(W, W0 * (1 - 0.05) - 0.1 * O, rtol=0, atol=1e-15)
    assert np.abs(W - (W0 - 0.1 * O) * (1 - 0.05)).max() > 1e-4


def test_muon_step_does_not_change_its_inputs_and_its_guards():
    rng = np.random.default_rng(1)
    W, g, buf = rng.standard_normal((3, 4)), rng.standard_normal((3, 4)), rng.standard_normal((3, 4))
    keep = [x.copy() for x in (W, g, buf)]
    muon_step(W, g, buf, 0.02)
    for x, y in zip((W, g, buf), keep):
        assert np.array_equal(x, y)
    for bad, s in ((0, '0'), (-0.1, '-0.1'), (float('nan'), 'NaN'), (float('inf'), 'Infinity'), (True, 'True')):
        with pytest.raises(ValueError, match=rf'^the learning rate must be a positive finite number, got {s}$'):
            muon_step(W, g, buf, bad)
    for bad, s in ((1, '1'), (-0.1, '-0.1'), (np.True_, 'np.True_')):
        with pytest.raises(ValueError, match=rf'^the momentum must be in \[0, 1\), got {s}$'):
            muon_step(W, g, buf, 0.02, momentum=bad)
    muon_step(W, g, buf, 0.02, momentum=0)
    for bad, s in ((-1e-9, '-1e-9'), (float('inf'), 'Infinity')):
        with pytest.raises(ValueError, match=rf'^the weight decay must be a non-negative finite number, got {s}$'):
            muon_step(W, g, buf, 0.02, weight_decay=bad)
    muon_step(W, g, buf, 0.02, weight_decay=0)


def test_the_overhead_numbers_of_the_calc_answer():
    # 一步 Newton–Schulz 在 n × n 上是三次矩阵乘，6n³ 次浮点运算；5 步 30n³。这个矩阵每步前向加反向约 6n²B（B 是一步的 token 数），比值 5n/B
    n = 4096
    for B, want in ((4e6, 0.00512), (5e5, 0.04096)):
        assert 30 * n**3 / (6 * n**2 * B) == pytest.approx(want, rel=1e-12)
    # 博客的上界 Tm/B（T = 5 步）：NanoGPT 的 m = 768、B = 524288 是 0.73%，405B 的 m = 16384、B = 1.6 × 10⁷ 是 0.51%
    assert 5 * 768 / 524288 == pytest.approx(0.00732, abs=5e-6)
    assert 5 * 16384 / 16e6 == pytest.approx(0.00512, abs=5e-6)


def test_figure_twins_match_the_typescript_readouts_with_the_same_guards():
    line = lambda m: ' '.join('/'.join(figure_readouts(m, k)[x] for x in ('min', 'max', 'err')) for k in range(KMAX + 1))  # noqa: E731
    assert line(0) == CUBIC_ROW
    assert line(1) == QUINTIC_ROW
    assert figure_readouts(1, 5) == {'method': '五次', 'fro': '1.29', 'smin': f'7.8{S}⁻⁴', 'smax': '0.78', 'coef': '3.4445σ − 4.7750σ³ + 2.0315σ⁵', 'slope': '3.4445', 'p1': '0.701', 'min': '0.37', 'max': '1.16', 'err': '0.63'}
    assert figure_readouts(0, 0)['slope'] == '1.5' and figure_readouts(0, 0)['p1'] == '1.000'
    assert len(SIGMAS) == 16 and SIGMAS[0] == pytest.approx(1e-3, rel=1e-15) and SIGMAS[15] == 1
    # 平方和开方和 TypeScript 的 Math.hypot 只差几个 ulp；容差 10⁻¹²，实测 0
    assert FRO == pytest.approx(1.2889626373782939, abs=1e-12)
    assert figure_poly(1, 1) == pytest.approx(0.701, abs=1e-12)
    assert figure_poly(1, 0) == 1
    assert [figure_fmt(x) for x in (0.369, 0.1, 0.0447, 0.01, 0.0099, 7.758e-4)] == ['0.37', '0.10', '0.045', '0.010', f'9.9{S}⁻³', f'7.8{S}⁻⁴']
    # 守卫和 src/lib/newton-schulz.ts 一样，数照 TypeScript 的 String 打印；开关接受 1.0
    assert figure_readouts(1.0, 5) == figure_readouts(1, 5)
    for bad in (2, -1, 0.5, float('nan'), True, np.True_):
        with pytest.raises(ValueError, match=rf'^the method switch is 0 or 1, got {_js(bad)}$'):
            figure_readouts(bad, 5)
    for bad in (-1, 11, 2.5, float('nan'), True):
        with pytest.raises(ValueError, match=rf'^the number of steps must be an integer in \[0, 10\], got {_js(bad)}$'):
            figure_iter(0.5, 1, bad)
    figure_iter(0.5, 1, 10)
    for bad in (-1e-9, float('nan'), float('inf')):
        with pytest.raises(ValueError, match=rf'^a singular value must be a non-negative finite number, got {_js(bad)}$'):
            figure_poly(bad, 1)
    assert figure_poly(0, 1) == 0
    for bad in (0, -1, float('nan'), float('inf')):
        with pytest.raises(ValueError, match=rf'^a positive finite number, got {_js(bad)}$'):
            figure_fmt(bad)
    # 离 1 最远：图里总是最小的那个更远，另取两组让上面那一侧更远（和 nsErr 的测试一样）
    assert figure_err([0.9, 1.3]) == pytest.approx(0.3, abs=1e-15)
    assert figure_err([0.5, 1.2]) == pytest.approx(0.5, abs=1e-15)
    with pytest.raises(ValueError, match='^at least one value$'):
        figure_err([])
    assert _js(-1e-9) == '-1e-9' and _js(1e-7) == '1e-7' and _js(2.0) == '2' and _js(float('inf')) == 'Infinity'
```

- [ ] **Step 2: 跑 pytest，确认失败**

Run: `npm run test:py -- solutions/optimization/test_muon.py`
Expected：收集时报 `ModuleNotFoundError: No module named 'muon'`（`1 error`）。

- [ ] **Step 3: 解法**

新建 `solutions/optimization/muon.py`：

```python
"""Muon 的 Newton–Schulz 正交化和一步（muon 的手撕题）：照 Keller Jordan 2024 年的博客和 `torch.optim.Muon`（2.12.0、2.15.0 的写法一样，只是 2.15.0 多了一种调学习率的选项），NumPy。

`torch` 的 Newton–Schulz 在 bfloat16 里算，这里在 float64 里算；测试拿 float64 的奇异值分解核对 newton_schulz，拿 float64 的 `torch.optim.Muon`
（把它的 Newton–Schulz 换成逐行照抄、只去掉 bfloat16 的那一份）逐步核对 muon_step，再拿原样的 `torch.optim.Muon` 按 bfloat16 的误差放宽容差核对一步。
图的 TypeScript 孪生是 src/lib/newton-schulz.ts，figure_readouts 和它的 nsReadouts 逐个对上。
"""
import decimal
import math
import numbers

import numpy as np

QUINTIC = (3.4445, -4.775, 2.0315)  # Keller Jordan 的五次系数，torch 2.12.0、2.15.0 的默认值
CUBIC = (1.5, -0.5, 0.0)  # 经典的三次 Newton–Schulz
METHODS = ('三次', '五次')
FORMULAS = ('1.5σ − 0.5σ³', '3.4445σ − 4.7750σ³ + 2.0315σ⁵')
KMAX = 10  # 图里步数滑块的最大值


def _num(x):
    """和 TypeScript 的 number 对应：int、float 和 NumPy 的数都算，bool 不算"""
    return isinstance(x, numbers.Real) and not isinstance(x, (bool, np.bool_))


def _js(x):
    """标量按 TypeScript 的 String(x) 打印（NaN、Infinity、2 而不是 2.0、1e-8 而不是 1e-08），错误信息和 src/lib/newton-schulz.ts 的一样"""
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


def _check_matrix(G):
    if np.ndim(G) != 2:
        raise ValueError(f'Muon only takes 2-D matrices, got shape {np.shape(G)}')


def _check_ns(coeffs, steps, eps):
    if not (len(coeffs) == 3 and all(_num(c) and math.isfinite(c) for c in coeffs)):
        raise ValueError(f'three finite coefficients a, b, c, got {coeffs!r}')
    if not (_num(steps) and math.isfinite(steps) and steps == int(steps) and 0 <= steps < 100):
        raise ValueError(f'the number of steps must be an integer in [0, 100), got {_js(steps)}')
    if not (_num(eps) and eps > 0 and math.isfinite(eps)):
        raise ValueError(f'eps must be a positive finite number, got {_js(eps)}')


def _check_step(lr, momentum, weight_decay, adjust_lr):
    if not (_num(lr) and lr > 0 and math.isfinite(lr)):
        raise ValueError(f'the learning rate must be a positive finite number, got {_js(lr)}')
    if not (_num(momentum) and 0 <= momentum < 1):
        raise ValueError(f'the momentum must be in [0, 1), got {_js(momentum)}')
    if not (_num(weight_decay) and weight_decay >= 0 and math.isfinite(weight_decay)):
        raise ValueError(f'the weight decay must be a non-negative finite number, got {_js(weight_decay)}')
    if adjust_lr not in ('original', 'match_rms_adamw'):
        raise ValueError(f"adjust_lr must be 'original' or 'match_rms_adamw', got {adjust_lr!r}")


# @region:main
def newton_schulz(G, coeffs=QUINTIC, steps=5, eps=1e-7):
    # @step:1 宽的矩阵，先除以 Frobenius 范数，奇异值都落进 [0, 1]
    _check_matrix(G)
    _check_ns(coeffs, steps, eps)
    a, b, c = coeffs
    X = np.array(G, dtype=float)
    tall = X.shape[0] > X.shape[1]
    if tall:
        X = X.T
    X = X / max(np.linalg.norm(X), eps)  # @hl:norm
    # @step:2 每步把每个奇异值 σ 换成 aσ + bσ³ + cσ⁵
    for _ in range(int(steps)):  # @hl:iter
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X  # @hl:poly
    # ⚠️ 转置回去：输出和 G 一样形状
    return X.T if tall else X


def muon_step(W, G, buf, lr, momentum=0.95, nesterov=True,
              weight_decay=0.1, adjust_lr='original',
              coeffs=QUINTIC, steps=5, eps=1e-7):
    # @step:3 动量是 G 的指数移动平均，Nesterov 再往前看一步
    _check_matrix(W)
    _check_step(lr, momentum, weight_decay, adjust_lr)
    G = np.asarray(G, dtype=float)
    buf = momentum * buf + (1 - momentum) * G
    d = (1 - momentum) * G + momentum * buf if nesterov else buf
    O = newton_schulz(d, coeffs, steps, eps)
    # @step:4 按形状调学习率，衰减乘的是没调过的学习率
    rows, cols = W.shape
    if adjust_lr == 'original':
        scale = math.sqrt(max(1, rows / cols))
    else:
        # 💡 UVᵀ 的均方根是 1/√max(rows, cols)，乘上这个就是 0.2
        scale = 0.2 * math.sqrt(max(rows, cols))
    W = W * (1 - lr * weight_decay) - lr * scale * O
    return W, buf
# @endregion


def _check_method(method):
    if not (_num(method) and method in (0, 1)):
        raise ValueError(f'the method switch is 0 or 1, got {_js(method)}')


def _check_k(k):
    if not (_num(k) and math.isfinite(k) and k == int(k) and 0 <= k <= KMAX):
        raise ValueError(f'the number of steps must be an integer in [0, 10], got {_js(k)}')


def _check_sigma(x):
    if not (_num(x) and x >= 0 and math.isfinite(x)):
        raise ValueError(f'a singular value must be a non-negative finite number, got {_js(x)}')


SIGMAS = tuple(10 ** (-3 + 3 * i / 15) for i in range(16))  # 图里的 16 个奇异值，10⁻³ 到 1
FRO = math.sqrt(sum(s * s for s in SIGMAS))  # 约 1.29
NORMED = tuple(s / FRO for s in SIGMAS)  # 7.8 × 10⁻⁴ 到 0.78


def figure_poly(x, method):
    """一步的多项式，写成 σ(a + σ²(b + cσ²))，和 nsPoly 逐位一样。"""
    _check_sigma(x)
    _check_method(method)
    a, b, c = (CUBIC, QUINTIC)[int(method)]
    y = x * x
    return x * (a + y * (b + c * y))


def figure_iter(x, method, k):
    """走 k 步，和 nsIter 一样。"""
    _check_k(k)
    for _ in range(int(k)):
        x = figure_poly(x, method)
    return x


_SUP = str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹')


def figure_fmt(x):
    """读数的写法，和 nsFmt 一样：0.1 以上两位小数，0.01 到 0.1 三位小数，再小的两位有效数字的科学记数法（不换行的空格）。"""
    if not (_num(x) and x > 0 and math.isfinite(x)):
        raise ValueError(f'a positive finite number, got {_js(x)}')
    if x >= 0.1:
        return f'{x:.2f}'
    if x >= 0.01:
        return f'{x:.3f}'
    mant, exp = f'{x:.1e}'.split('e')
    return f'{mant}\u00a0×\u00a010{str(int(exp)).translate(_SUP)}'


def figure_err(values):
    """离 1 最远的距离 max |x − 1|，和 nsErr 一样。"""
    if len(values) == 0:
        raise ValueError('at least one value')
    return max(abs(x - 1) for x in values)


def figure_readouts(method, k):
    """NewtonSchulzExplorer 的读数：和 src/lib/newton-schulz.ts 的 nsReadouts 一样。"""
    _check_method(method)
    v = [figure_iter(x, method, k) for x in NORMED]
    a, b, c = (CUBIC, QUINTIC)[int(method)]
    return {
        'method': METHODS[int(method)],
        'fro': f'{FRO:.2f}',
        'smin': figure_fmt(NORMED[0]),
        'smax': figure_fmt(NORMED[15]),
        'coef': FORMULAS[int(method)],
        'slope': _js(a),
        'p1': f'{a + b + c:.3f}',
        'min': figure_fmt(min(v)),
        'max': figure_fmt(max(v)),
        'err': figure_fmt(figure_err(v)),
    }
```

两个函数照 `torch` 2.12.0 和 2.15.0 的 `torch.optim.Muon`（`torch/optim/_muon.py`，规划时读了两个版本的源码）：`_single_tensor_muon` 先 `buf.lerp_(grad, 1 - momentum)`（缓冲从 0 开始），Nesterov 时更新是 `grad.lerp(buf, momentum)`，即 $(1-\beta)G + \beta M$；`_zeropower_via_newtonschulz` 行比列多时先转置，再 `div_(norm().clamp(min=eps))`（Frobenius 范数，$\epsilon$ 是分母的下限），每步 `gram = X @ X.T`、`addmm(gram, gram, gram, beta=b, alpha=c)`、`addmm(X, gram_update, X, beta=a)`，最后转置回来；权重先 `mul_(1 - lr * weight_decay)`，再减 `adjusted_lr` 乘更新。`adjust_lr_fn` 是 `None` 或 `'original'` 时乘 $\sqrt{\max(1, A/B)}$，`'match_rms_adamw'` 时乘 $0.2\sqrt{\max(A, B)}$（$A$、$B$ 是行数、列数）。两个版本的差别：2.15.0 多了 `'spectral_unclamped'`（$\sqrt{A/B}$，本文件不收，守卫报错），转成 bfloat16 的写法从 `grad.bfloat16()` 换成 `grad.to(dtype=torch.bfloat16, copy=True)`（数一样），`muon` 函数进了 `__all__`，其余是注释。测试只用两个版本都有的东西：它把 `torch.optim._muon._zeropower_via_newtonschulz` 换成逐行照抄、只把 bfloat16 换成 float64 的一份（`monkeypatch`，测试结束自动恢复），再跑原样的 `torch.optim.Muon` 20 步，比较写 `rtol=0, atol=1e-12`；原样的（bfloat16）只比一步，容差 0.08，理由和实测的误差都在测试的注释里，两个版本实测一样。`_num`、`_js` 从 `lion.py` 抄来，守卫报的话和 `src/lib/newton-schulz.ts` 逐字一样。

- [ ] **Step 4: 跑 pytest，确认通过**

Run: `npm run test:py -- solutions/optimization/test_muon.py`，再用 `/private/tmp/p8d-t215/bin/python -m pytest solutions/optimization/test_muon.py` 跑一次（没有这个 venv 就跳过）
Expected：两次都是 `30 passed`（`torch` 2.12.0 和 2.15.0）。跑完 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/optimization/test_muon.py -o addopts= -q`，看到失败后恢复（先 `cp solutions/optimization/muon.py .superpowers/sdd/14b-logs/bak/muon.py.bak`，看完 `cp` 回来，再 `cmp`；每次跑之前清掉 `__pycache__`）。都改 `solutions/optimization/muon.py`：

`solutions/optimization/muon.py`：

1. `    a, b, c = coeffs\n` 改成 `    a, c, b = coeffs\n`（五次的 b、c 对调）：`20 failed`
2. `    a, b, c = coeffs\n` 改成 `    b, a, c = coeffs\n`（a、b 对调）：`21 failed`
3. `QUINTIC = (3.4445, -4.775, 2.0315)` 改成 `QUINTIC = (1.5, -0.5, 0.0)`（五次用了三次的系数）：`20 failed`
4. `    X = X / max(np.linalg.norm(X), eps)  # @hl:norm` 改成 `    X = X  # @hl:norm`（不除以 Frobenius 范数）：`21 failed`
5. `    X = X / max(np.linalg.norm(X), eps)  # @hl:norm` 改成 `    X = X / max(np.linalg.norm(X, 2), eps)  # @hl:norm`（Frobenius 范数换成谱范数）：`19 failed`
6. `    X = X / max(np.linalg.norm(X), eps)  # @hl:norm` 改成 `    X = X / (np.linalg.norm(X) + eps)  # @hl:norm`（eps 加在分母上）：`19 failed`
7. `    X = X / max(np.linalg.norm(X), eps)  # @hl:norm` 改成 `    X = X / (np.linalg.norm(X) or eps)  # @hl:norm`（eps 只在范数是 0 时用）：`1 failed`
8. `        A = X @ X.T\n` 改成 `        A = X.T @ X\n`（XXᵀ 写成 XᵀX）：`28 failed`
9. `    if tall:\n        X = X.T\n` 改成 `    if False:\n        X = X.T\n`（高的矩阵不转置）：`11 failed`
10. `    return X.T if tall else X\n` 改成 `    return X\n`（不转置回去）：`11 failed`
11. `    for _ in range(int(steps)):  # @hl:iter` 改成 `    for _ in range(int(steps) - 1):  # @hl:iter`（少走一步）：`18 failed`
12. `    for _ in range(int(steps)):  # @hl:iter` 改成 `    for _ in range(int(steps) + 1):  # @hl:iter`（多走一步）：`19 failed`
13. `        X = a * X + (b * A + c * A @ A) @ X  # @hl:poly` 改成 `        X = a * X + (b * A + c * A @ A @ A) @ X  # @hl:poly`（五次项写成七次）：`20 failed`
14. `        X = a * X + (b * A + c * A @ A) @ X  # @hl:poly` 改成 `        X = a * X + (b * A + c * A) @ X  # @hl:poly`（五次项写成三次）：`20 failed`
15. `    d = (1 - momentum) * G + momentum * buf if nesterov else buf\n` 改成 `    d = buf\n`（去掉 Nesterov）：`10 failed`
16. `    d = (1 - momentum) * G + momentum * buf if nesterov else buf\n` 改成 `    d = momentum * G + (1 - momentum) * buf if nesterov else buf\n`（Nesterov 的两个权重对调）：`10 failed`
17. `    buf = momentum * buf + (1 - momentum) * G\n    d = (1 - momentum) * G + momentum * buf if nesterov else buf\n` 改成 `    d = (1 - momentum) * G + momentum * buf if nesterov else buf\n    buf = momentum * buf + (1 - momentum) * G\n`（Nesterov 用了旧的缓冲）：`13 failed`
18. `    buf = momentum * buf + (1 - momentum) * G\n` 改成 `    buf = momentum * buf + G\n`（动量写成 μB + G）：`14 failed`
19. `    buf = momentum * buf + (1 - momentum) * G\n` 改成 `    buf *= momentum\n    buf += (1 - momentum) * G\n`（原地改调用者的缓冲）：`1 failed`
20. `    if adjust_lr == 'original':\n` 改成 `    if adjust_lr != 'original':\n`（两种调学习率的办法对调）：`20 failed`
21. `        scale = math.sqrt(max(1, rows / cols))\n` 改成 `        scale = max(1, rows / cols)\n`（original 不开方）：`6 failed`
22. `        scale = math.sqrt(max(1, rows / cols))\n` 改成 `        scale = math.sqrt(max(1, cols / rows))\n`（original 的行、列对调）：`11 failed`
23. `        scale = math.sqrt(max(1, rows / cols))\n` 改成 `        scale = math.sqrt(rows / cols)\n`（original 不截到 1（2.15.0 的 spectral_unclamped））：`7 failed`
24. `        scale = 0.2 * math.sqrt(max(rows, cols))\n` 改成 `        scale = 0.2 * max(rows, cols)\n`（match_rms_adamw 不开方）：`5 failed`
25. `        scale = 0.2 * math.sqrt(max(rows, cols))\n` 改成 `        scale = 0.2 * math.sqrt(min(rows, cols))\n`（match_rms_adamw 用了小的那一维）：`4 failed`
26. `    W = W * (1 - lr * weight_decay) - lr * scale * O\n` 改成 `    W = (W - lr * scale * O) * (1 - lr * weight_decay)\n`（衰减放在更新之后）：`14 failed`
27. `    W = W * (1 - lr * weight_decay) - lr * scale * O\n` 改成 `    W = W * (1 - weight_decay) - lr * scale * O\n`（衰减不乘学习率）：`15 failed`
28. `    W = W * (1 - lr * weight_decay) - lr * scale * O\n` 改成 `    W = W * (1 - lr * scale * weight_decay) - lr * scale * O\n`（衰减乘调过的学习率）：`7 failed`
29. `    W = W * (1 - lr * weight_decay) - lr * scale * O\n` 改成 `    W *= 1 - lr * weight_decay\n    W -= lr * scale * O\n`（原地改调用者的权重）：`5 failed`
30. `    if np.ndim(G) != 2:\n` 改成 `    if np.ndim(G) > 2:\n`（收一维的参数）：`2 failed`
31. `    if not (_num(momentum) and 0 <= momentum < 1):` 改成 `    if not (_num(momentum) and 0 <= momentum <= 1):`（动量的守卫在 1 放宽）：`1 failed`
32. `    if not (_num(momentum) and 0 <= momentum < 1):` 改成 `    if not (_num(momentum) and 0 < momentum < 1):`（动量的守卫在 0 收紧）：`5 failed`
33. `    if not (_num(lr) and lr > 0 and math.isfinite(lr)):` 改成 `    if not (_num(lr) and lr >= 0 and math.isfinite(lr)):`（学习率的守卫在 0 放宽）：`1 failed`
34. `    if not (_num(lr) and lr > 0 and math.isfinite(lr)):` 改成 `    if not (_num(lr) and lr > 0):`（学习率不查有限）：`1 failed`
35. `    if not (_num(weight_decay) and weight_decay >= 0 and math.isfinite(weight_decay)):` 改成 `    if not (_num(weight_decay) and weight_decay > 0 and math.isfinite(weight_decay)):`（衰减的守卫在 0 收紧）：`6 failed`
36. `    if not (_num(weight_decay) and weight_decay >= 0 and math.isfinite(weight_decay)):` 改成 `    if not (_num(weight_decay) and weight_decay >= -1e-9 and math.isfinite(weight_decay)):`（衰减的守卫在 0 放宽）：`1 failed`
37. `    if adjust_lr not in ('original', 'match_rms_adamw'):` 改成 `    if adjust_lr not in ('original', 'match_rms_adamw', 'spectral_unclamped'):`（收 2.15.0 才有的 spectral_unclamped）：`1 failed`
38. `    if not (_num(steps) and math.isfinite(steps) and steps == int(steps) and 0 <= steps < 100):` 改成 `    if not (_num(steps) and math.isfinite(steps) and steps == int(steps) and 0 <= steps <= 100):`（步数的守卫在 100 放宽）：`1 failed`
39. `    if not (_num(steps) and math.isfinite(steps) and steps == int(steps) and 0 <= steps < 100):` 改成 `    if not (_num(steps) and math.isfinite(steps) and steps == int(steps) and 0 <= steps < 99):`（步数的守卫在 99 收紧）：`1 failed`
40. `    if not (_num(steps) and math.isfinite(steps) and steps == int(steps) and 0 <= steps < 100):` 改成 `    if not (_num(steps) and math.isfinite(steps) and 0 <= steps < 100):`（步数不查整数）：`1 failed`
41. `    if not (_num(steps) and math.isfinite(steps) and steps == int(steps) and 0 <= steps < 100):` 改成 `    if not (_num(steps) and math.isfinite(steps) and steps == int(steps) and 1 <= steps < 100):`（步数的守卫在 0 收紧）：`4 failed`
42. `    if not (_num(eps) and eps > 0 and math.isfinite(eps)):` 改成 `    if not (_num(eps) and eps >= 0 and math.isfinite(eps)):`（eps 的守卫在 0 放宽）：`1 failed`
43. `    if not (len(coeffs) == 3 and` 改成 `    if not (len(coeffs) >= 3 and`（系数的守卫收四个数）：`1 failed`
44. `    if not (len(coeffs) == 3 and all(_num(c) and math.isfinite(c) for c in coeffs)):` 改成 `    if not (len(coeffs) == 3 and all(_num(c) for c in coeffs)):`（系数不查有限）：`1 failed`
45. `    return isinstance(x, numbers.Real) and not isinstance(x, (bool, np.bool_))` 改成 `    return isinstance(x, numbers.Real)`（bool 也算数）：`3 failed`
46. `    elif -6 < n <= 0:` 改成 `    elif -7 < n <= 0:`（_js 把 1e-7 写成小数）：`2 failed`
47. `    a, b, c = (CUBIC, QUINTIC)[int(method)]\n    y = x * x\n` 改成 `    a, b, c = (QUINTIC, CUBIC)[int(method)]\n    y = x * x\n`（图的两个方法对调）：`2 failed`
48. `    return x * (a + y * (b + c * y))\n` 改成 `    return x * (a + y * (b + c * x))\n`（图的五次项写成 σ⁴）：`2 failed`
49. `    for _ in range(int(k)):\n` 改成 `    for _ in range(int(k) + 1):\n`（图多走一步）：`2 failed`
50. `and 0 <= k <= KMAX):` 改成 `and 0 <= k < KMAX):`（图的步数守卫在 10 收紧）：`2 failed`
51. `and 0 <= k <= KMAX):` 改成 `and -1 <= k <= KMAX):`（图的步数守卫在 0 放宽）：`1 failed`
52. `    if not (_num(method) and method in (0, 1)):` 改成 `    if not (_num(method) and method in (0, 1, 2)):`（图的开关收 2）：`1 failed`
53. `    if not (_num(x) and x >= 0 and math.isfinite(x)):` 改成 `    if not (_num(x) and x > 0 and math.isfinite(x)):`（奇异值的守卫在 0 收紧）：`1 failed`
54. `    if not (_num(x) and x > 0 and math.isfinite(x)):\n        raise ValueError(f'a positive` 改成 `    if not (_num(x) and x >= 0 and math.isfinite(x)):\n        raise ValueError(f'a positive`（读数的守卫收 0）：`1 failed`
55. `    if x >= 0.1:\n` 改成 `    if x > 0.1:\n`（0.1 本身归到三位小数）：`1 failed`
56. `    if x >= 0.01:\n` 改成 `    if x > 0.01:\n`（0.01 本身归到科学记数法）：`1 failed`
57. `    mant, exp = f'{x:.1e}'.split('e')` 改成 `    mant, exp = f'{x:.2e}'.split('e')`（科学记数法多一位）：`1 failed`
58. `    return f'{mant}\u00a0×\u00a010{` 改成 `    return f'{mant} × 10{`（不换行的空格换成普通空格）：`1 failed`
59. `    return max(abs(x - 1) for x in values)\n` 改成 `    return 1 - min(values)\n`（离 1 最远只看最小值）：`1 failed`
60. `        'slope': _js(a),\n` 改成 `        'slope': f'{a:.2f}',\n`（p′(0) 只留两位小数）：`1 failed`
61. `        'p1': f'{a + b + c:.3f}',\n` 改成 `        'p1': f'{a + b:.3f}',\n`（p(1) 少加 c）：`1 failed`
62. `FRO = math.sqrt(sum(s * s for s in SIGMAS))` 改成 `FRO = max(SIGMAS)`（图的 Frobenius 范数换成最大的奇异值）：`2 failed`
63. `10 ** (-3 + 3 * i / 15)` 改成 `10 ** (-3 + 3 * i / 16)`（图的奇异值间距错）：`2 failed`
64. `        'min': figure_fmt(min(v)),\n        'max': figure_fmt(max(v)),\n` 改成 `        'min': figure_fmt(max(v)),\n        'max': figure_fmt(min(v)),\n`（最小、最大对调）：`2 failed`

前三十条是 brief 点名的几种错：Newton–Schulz 的 $a$、$b$、$c$ 对调或五次用了三次的系数，不归一化、换成谱范数、$\epsilon$ 加在分母上，$XX^\top$ 写成 $X^\top X$，高的矩阵不转置或不转置回去，少走或多走一步，多项式的写法；Muon 一步的去掉 Nesterov、Nesterov 的两个权重对调、动量写成 $\beta M + G$、两种调学习率的办法对调或不开方、`original` 不截到 1（就是 2.15.0 的 `spectral_unclamped`）、衰减放在更新之后或不乘学习率或乘了调过的学习率、收一维的参数，以及两处原地改调用者的数组。接着是守卫的两侧（每个守卫两侧各钉了一个值）、`_js` 和图的孪生。第 7 条「$\epsilon$ 只在范数是 0 时用」只有范数比 $\epsilon$ 小时才不同，`test_dividing_by_the_frobenius_norm_and_where_eps_goes` 专门造了一个 Frobenius 范数是 $5\times10^{-8}$ 的矩阵。`_num` 里的 `np.bool_` 只写不测：NumPy 2.4.6 和 2.5.5 的 `np.bool_` 本来就不是 `numbers.Real`，去掉它不改变结果，所以第 45 条改的是整个 bool 检查。用 CI 版本的 venv（`/private/tmp/p8d-t215/bin/python -m pytest solutions/optimization/test_muon.py -o addopts= -q`）跑同样的修改，每条失败的个数一样（规划时两个 Python 都跑了一遍）。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/muon.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'optimization/muon/';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const SLIDERS = ['方法', '步数 k'] as const;
const NB = '\u00a0';
const LINES = {
  norm: 'X = X / max(np.linalg.norm(X), eps)',
  poly: 'X = a * X + (b * A + c * A @ A) @ X',
  iter: 'for _ in range(int(steps)):',
} as const;

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, name: string) => fig.getByRole('slider', { name, exact: true });
const READS = ['fro', 'smin', 'smax', 'coef', 'slope', 'p1', 'min', 'max', 'err'] as const;
const reads = (fig: Locator) => Promise.all(READS.map((k) => fig.locator(`[data-v="${k}"]`).textContent()));
/** KaTeX 的公式：按源码找（渲染出来的字和 MathML 混在一起，不好按文字比） */
const tex = (loc: Locator, s: string) => expect(loc.locator('annotation[encoding="application/x-tex"]', { hasText: s }), s).not.toHaveCount(0);
/** 10 的幂：图里的读数用不换行的空格 */
const sci = (m: string, e: string) => `${m}${NB}×${NB}10${e}`;
const QUINTIC = ['1.29', sci('7.8', '⁻⁴'), '0.78', '3.4445σ − 4.7750σ³ + 2.0315σ⁵', '3.4445', '0.701'];
const CUBIC = ['1.29', sci('7.8', '⁻⁴'), '0.78', '1.5σ − 0.5σ³', '1.5', '1.000'];

/** 滑块先到最左边，再往右走 n 档 */
async function to(fig: Locator, name: string, n: number) {
  await slider(fig, name).press('Home');
  for (let i = 0; i < n; i++) await slider(fig, name).press('ArrowRight');
}

/** 两个取值都在自己的格子里、只占一行（「五次」这样的字放不下时会折成两行，「10」放不下时伸出格子） */
async function inside(fig: Locator, at: string) {
  const vals = fig.locator('.viz-slider__value');
  const over = await vals.evaluateAll((els) => els.map((el) => el.scrollWidth - el.clientWidth));
  expect(over, at).toHaveLength(2);
  for (const o of over) expect(o, `${at}: value inside its column`).toBeLessThanOrEqual(0);
  const lines = await vals.evaluateAll((els) => els.map((el) => el.getBoundingClientRect().height / parseFloat(getComputedStyle(el).fontSize)));
  for (const h of lines) expect(h, `${at}: one line`).toBeLessThan(2);
}

test('every slider track is wider than 100px, every name and value fits, and the method and the number of steps move the singular values', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.nsx');
  for (const name of SLIDERS) {
    expect((await slider(fig, name).boundingBox())!.width, name).toBeGreaterThan(100);
    expect((await fig.locator('.viz-slider__label span', { hasText: new RegExp(`^${name}$`) }).boundingBox())!.height, name).toBeLessThan(30);
  }
  const title = fig.locator('text.nsx__title').nth(1);
  // 初值：五次、5 步
  for (const [name, v] of [['方法', '五次'], ['步数 k', '5']] as const) await expect(slider(fig, name), name).toHaveAttribute('aria-valuetext', v);
  for (const [a, v] of [['data-method', '1'], ['data-k', '5']] as const) await expect(box, a).toHaveAttribute(a, v);
  expect(await reads(fig)).toEqual([...QUINTIC, '0.37', '1.16', '0.63']);
  await expect(title).toHaveText('走 5 步以后的 16 个奇异值');
  await expect(fig.locator('.nsx__row-read[data-hl="iter"]')).toContainText('走 5 步以后：最小 ');
  // 7 步以后读数停住（对比题和图示一节读的数）
  await to(fig, '步数 k', 7);
  await expect(box).toHaveAttribute('data-k', '7');
  expect(await reads(fig)).toEqual([...QUINTIC, '0.68', '1.13', '0.32']);
  await slider(fig, '步数 k').press('End');
  await expect(slider(fig, '步数 k')).toHaveAttribute('aria-valuetext', '10');
  await expect(title).toHaveText('走 10 步以后的 16 个奇异值');
  expect(await reads(fig)).toEqual([...QUINTIC, '0.68', '1.13', '0.32']);
  await inside(fig, '五次、10 步');
  // 0 步：就是除以 Frobenius 范数以后的样子；1 步
  await slider(fig, '步数 k').press('Home');
  await expect(slider(fig, '步数 k')).toHaveAttribute('aria-valuetext', '0');
  expect(await reads(fig)).toEqual([...QUINTIC, sci('7.8', '⁻⁴'), '0.78', '1.00']);
  await inside(fig, '五次、0 步');
  await slider(fig, '步数 k').press('ArrowRight');
  expect(await reads(fig)).toEqual([...QUINTIC, sci('2.7', '⁻³'), '1.18', '1.00']);
  // 切到三次：1 步、5 步、10 步
  await slider(fig, '方法').press('Home');
  await expect(slider(fig, '方法')).toHaveAttribute('aria-valuetext', '三次');
  await expect(box).toHaveAttribute('data-method', '0');
  expect(await reads(fig)).toEqual([...CUBIC, sci('1.2', '⁻³'), '0.93', '1.00']);
  await to(fig, '步数 k', 5);
  expect(await reads(fig)).toEqual([...CUBIC, sci('5.9', '⁻³'), '1.00', '0.99']);
  await slider(fig, '步数 k').press('End');
  expect(await reads(fig)).toEqual([...CUBIC, '0.045', '1.00', '0.96']);
  await inside(fig, '三次、10 步');
  await slider(fig, '步数 k').press('Home');
  await inside(fig, '三次、0 步');
  await slider(fig, '方法').press('End');
  await expect(slider(fig, '方法')).toHaveAttribute('aria-valuetext', '五次');
  expect(errors).toEqual([]);
});

/** 指着一条线：折线按坐标点在第 n 个点上，直线点在中点 */
async function pointAtLine(page: Page, hit: Locator, n: number, mobile: boolean) {
  await hit.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  const xy = await hit.evaluate((el, i) => {
    const m = (el as SVGGraphicsElement).getScreenCTM()!;
    let p: { x: number; y: number };
    if (el instanceof SVGPolylineElement) p = el.points.getItem(i);
    else {
      const l = el as SVGLineElement;
      p = { x: (l.x1.baseVal.value + l.x2.baseVal.value) / 2, y: (l.y1.baseVal.value + l.y2.baseVal.value) / 2 };
    }
    return { x: m.a * p.x + m.c * p.y + m.e, y: m.b * p.x + m.d * p.y + m.f };
  }, n);
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy)).toBe('nsx__hitline');
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}

const PAIRS = ['cur', 'other', 'exact', 'dot'] as const;

test('each linked line lights its part of the figure, and pointing at the figure lights the line', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  // 每个 key 在图里挂一组和一行读数；图例的四对没有 key：另一个方法和精确点亮哪组都变淡，当前方法讲 poly 和 iter，奇异值讲 iter
  const WANT = { norm: ['0.25', '0.25', '0.25', '0.25'], poly: ['1', '0.25', '0.25', '0.25'], iter: ['1', '0.25', '0.25', '1'] } as const;
  for (const key of ['norm', 'poly', 'iter'] as const) {
    const fig = await open(page);
    const line = page.locator(`${CODE} .ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(fig.locator('[data-hl-on]'), key).toHaveCount(2);
    await expect(fig.locator(`.nsx__row-read[data-hl="${key}"]`), key).toHaveAttribute('data-hl-on', '');
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(3);
    for (const [i, p] of PAIRS.entries()) await expect(fig.locator(`.nsx__pair--${p}`), `${key} ${p}`).toHaveCSS('opacity', WANT[key][i]);
  }
  const fig = await open(page);
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  // 指着左边的曲线（第 60 个点）、右边的曲线（第 150 个点）、底下的短线、读数、代码和左边的曲线；触屏上再点一次同一个 key 会取消，所以相邻两次指的 key 都不一样
  await pointAtLine(page, fig.locator('.nsx__poly polyline.nsx__hitline'), 60, mobile);
  await expect(lit).toContainText(LINES.poly);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  await pointAtLine(page, fig.locator('.nsx__iter polyline.nsx__hitline'), 150, mobile);
  await expect(lit).toContainText(LINES.iter);
  await pointAtLine(page, fig.locator('.nsx__norm line.nsx__hitline'), 0, mobile);
  await expect(lit).toContainText(LINES.norm);
  await point(fig.locator('.nsx__row-read[data-hl="poly"]'), mobile);
  await expect(lit).toContainText(LINES.poly);
  await point(page.locator(`${CODE} .ac__ln[data-hl="iter"] span`).first(), mobile);
  await expect(lit).toContainText(LINES.iter);
  await pointAtLine(page, fig.locator('.nsx__poly polyline.nsx__hitline'), 60, mobile);
  await expect(lit).toContainText(LINES.poly);
  await expect(lit).toHaveCount(1);
  // 框、网格、点线、看得见的线、短线、圆点、图例和字都不接指针
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  for (const sel of ['rect.nsx__frame', 'line.nsx__grid', 'line.nsx__exact', 'polyline.nsx__curve', 'polyline.nsx__curve--other', 'line.nsx__rug', 'circle.nsx__dot', 'line.nsx__swatch', 'circle.nsx__swatch', 'text.nsx__name', 'text.nsx__title', 'text.nsx__tick', 'text.nsx__ytick'])
    expect(await pe(fig.locator(sel).first()), sel).toBe('none');
});

test('the code is the 手撕 of the page, the page has six questions, and the compare question reads the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/optimization/muon.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def newton_schulz(G, coeffs=QUINTIC, steps=5, eps=1e-7):');
  await expect(code).toContainText('def muon_step(W, G, buf, lr, momentum=0.95, nesterov=True,');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(5); // 4 个 @step，加上第 1 步之前 newton_schulz 的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  for (const t of ['def figure_readouts', 'def _check_matrix', 'def _js']) await expect(code, t).not.toContainText(t);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  for (const [type, n] of [['概念', 3], ['计算', 1], ['对比', 1], ['开放', 0], ['手撕', 1]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  const cmp = page.locator('#interview .qi[data-qid="muon-compare"]');
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  const body = cmp.locator('.answer__body');
  await expect(body).toContainText('在图上看。');
  for (const s of [
    '默认是五次、5 步，除以 Frobenius 范数 1.29 以后奇异值从',
    '走 5 步以后最小 0.37、最大 1.16，离 1 最远 0.63',
    '拖到 7 步，最小 0.68、最大 1.13，离 1 最远 0.32，再拖到 10 步也是这三个数',
    '最大 1.00，离 1 最远 0.99；拖到 10 步，最小 0.045，离 1 最远还是 0.96',
    '离 1 最远 1.00；走 1 步',
    '处到 1.20、在 1 处是 0.701，三次的在 1 处正好是 1',
    '离 1 最远约 0.32',
    '最后在 0.68 到 1.2 之间来回',
  ])
    await expect(body, s).toContainText(s);
  // 答案里用 KaTeX 写的图上的数
  for (const s of ['7.8\\times10^{-4}', '5.9\\times10^{-3}', '2.7\\times10^{-3}', '1.2\\times10^{-3}', '\\sigma \\approx 0.55', 'p^\\prime(0) = 1.5', 'p(1) = 1', 'p^\\prime(0) = 3.4445', 'p(1) = 0.701']) await tex(body, s);
  const calc = page.locator('#interview .qi[data-qid="muon-calc"]');
  for (const s of ['时是 0.51%', '时是 4.1%（本页算的）', '时是 0.7%', '时是 0.5%', '约 52% 的训练算力', '从 0.1B 的 1.4 倍降到 1.2B 的 1.1 倍', '约 1.3 倍，最高 1.4 倍', '直接用 AdamW 调好的学习率和 weight decay']) await expect(calc, s).toContainText(s);
  for (const s of ['6d^3', '30d^3', '30d^3/(6d^2B) = 5d/B', '2(2d_{\\text{in}}d_{\\text{out}}^2 + d_{\\text{out}}^3)', 'B = 4\\times10^6', 'B = 5\\times10^5', 'd = 768', 'B = 524288', 'd = 16384', 'B = 1.6\\times10^7', '1/\\sqrt{\\max(d_{\\text{out}}, d_{\\text{in}})}', '0.2\\times64 = 12.8', '0.2\\eta', '\\eta/64', '8\\times10^{-4}', '9\\times10^{-4}']) await tex(calc, s);
  const ns = page.locator('#interview .qi[data-qid="muon-ns"]');
  for (const s of ['Frobenius 范数是 1.29，最大的奇异值只剩 0.78', '图里走 7 步以后读数停在最小 0.68、最大 1.13', '只走 5 步就够了', '774M', '是 3.340，Keller Jordan 的系数是 3.398', '2.913 对 2.921', '本页没有核对它们的设定']) await expect(ns, s).toContainText(s);
  for (const s of ['7.8\\times10^{-4}', '5.9\\times10^{-3}', '\\epsilon = 10^{-7}', '(0, \\sqrt3)', '[0.7, 1.3]', '(3.4445, -4.7750, 2.0315)', 'p(1) = 0.701', 'p^\\prime(0) = 1.5']) await tex(ns, s);
  const which = page.locator('#interview .qi[data-qid="muon-which"]');
  for (const s of ['似乎推不出来，是经验', '（本页的测试核对了）', '32B 激活 / 1.04T 总参', '15.5T token', '最大 logit 很快超过 1000', '写明是一个假设', '2.15.0 的文档也这样建议：Muon 是给隐藏层的二维参数用的', '用不用要看任务（本页的读法）']) await expect(which, s).toContainText(s);
  for (const s of ['\\tau = 100', '\\gamma_j = \\tau/S_{\\max}^j', '\\sqrt{\\gamma_j}', '0.2\\sqrt{\\max(d_{\\text{out}}, d_{\\text{in}})}']) await tex(which, s);
  const steep = page.locator('#interview .qi[data-qid="muon-steepest"]');
  for (const s of ['（本页的测试核对了）', '这是推测，博客没有证明', '（本页的读法）', '代码是 buf.lerp_(grad, 1 - momentum)']) await expect(steep, s).toContainText(s);
  for (const s of ['\\eta = 10^{-3}', '\\lambda = 0.1', '\\beta = 0.95', '1/(1-\\beta)', '(\\operatorname{tr}\\Sigma/h)']) await tex(steep, s);
  const article = page.locator('.prose');
  for (const s of [
    '下的最速下降，见「Lion 与符号更新：signSGD、Lion 与最速下降的范数视角」那一页。',
    '每步的衰减和时间尺度见「AdamW 与 weight decay：解耦、时间尺度与平衡范数」那一页。',
    'Kimi K2 的 QK-Clip 逐个 head 的式子，见「QK-norm 与 attention logit 增长」那一页',
    '切分本身见「ZeRO-1/2/3 与 FSDP」那一页。',
    '除以 Frobenius 范数 1.29 以后是',
    '默认是五次、5 步，最小的奇异值到 0.37、最大的到 1.16；拖到 7 步，最小 0.68、最大 1.13，再往后读数不变',
    '大的已经是 1.00；拖到 10 步，最小的也只到 0.045',
  ])
    await expect(article, s).toContainText(s);
  for (const s of ['7.8\\times10^{-4}', '5.9\\times10^{-3}', '10^{-3}', 'p(1) = 0.701', '\\sigma \\approx 0.55', '\\sigma \\approx 1.05']) await tex(article, s);
  // 速览的三个数
  await expect(page.locator('#overview .stat__v')).toHaveText(['3.4445', '0.2', '0.5%']);
  // 2026 年 6 月以后的论文只在答案里，速览、正文和图里都没有
  for (const id of ['2606.21514', '2608.26288', '2609.11655', '2610.30280']) {
    await expect(article, id).not.toContainText(id);
    await expect(page.locator('#overview'), id).not.toContainText(id);
    await expect(page.locator(FIG), id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
});

test('the current curves take the accent, the other method the muted dashes, the exact line and the ticks the text colour, and pointing at a group lights it in --link-hl, shades its readout row and dims the legend pairs it does not hold, in both themes', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color' | 'strokeWidth') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const CLEAR = 'rgba(0, 0, 0, 0)';
  for (const scheme of ['dark', 'light'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    const fig = await open(page);
    const accent = await tokenColor(page, '--accent');
    const muted = await tokenColor(page, '--viz-muted');
    const text = await tokenColor(page, '--text');
    const hl = await tokenColor(page, '--link-hl');
    expect(hl).not.toBe(accent);
    const poly = fig.locator('.nsx__poly polyline.nsx__curve');
    const iter = fig.locator('.nsx__iter polyline.nsx__curve');
    const others = fig.locator('polyline.nsx__curve--other');
    const exact = fig.locator('line.nsx__exact:not(.nsx__swatch)');
    const rug = fig.locator('line.nsx__rug');
    const dots = fig.locator('circle.nsx__dot:not(.nsx__swatch)');
    await expect(others).toHaveCount(2);
    await expect(exact).toHaveCount(2);
    await expect(rug).toHaveCount(16);
    await expect(dots).toHaveCount(16);
    for (const l of [poly, iter]) expect(await style(l, 'stroke'), scheme).toBe(accent);
    for (const l of await others.all()) {
      expect(await style(l, 'stroke'), scheme).toBe(muted);
      await expect(l, scheme).toHaveCSS('stroke-dasharray', '4px, 3px');
    }
    for (const l of await exact.all()) {
      expect(await style(l, 'stroke'), scheme).toBe(text);
      await expect(l, scheme).toHaveCSS('stroke-dasharray', '1px, 2px');
    }
    expect(await style(rug.first(), 'stroke'), scheme).toBe(text);
    expect(await style(dots.first(), 'fill'), scheme).toBe(accent);
    // 图例的三条线和圆点和图里的一样
    const sw = fig.locator('.nsx__key line.nsx__swatch');
    expect(await sw.evaluateAll((els) => els.map((el) => getComputedStyle(el).stroke)), scheme).toEqual([accent, muted, text]);
    expect(await sw.evaluateAll((els) => els.map((el) => getComputedStyle(el).strokeDasharray)), scheme).toEqual(['none', '4px, 3px', '1px, 2px']);
    expect(await style(fig.locator('.nsx__key circle.nsx__swatch'), 'fill'), scheme).toBe(accent);
    await expect(fig.locator('.nsx__key text')).toHaveText(['当前方法', '另一个方法', '精确：都是 1', '奇异值（走 k 步以后）']);
    expect(await style(fig.locator('[data-v="err"]'), 'color'), scheme).toBe(accent);
    const row = (key: string) => fig.locator(`.nsx__row-read[data-hl="${key}"]`);
    for (const k of ['norm', 'poly', 'iter']) await expect(row(k), scheme).toHaveCSS('background-color', CLEAR);
    const pairs = (want: readonly string[]) => Promise.all(PAIRS.map((p, i) => expect(fig.locator(`.nsx__pair--${p}`), `${scheme} ${p}`).toHaveCSS('opacity', want[i])));
    await pairs(['1', '1', '1', '1']);
    // 真的用指针指着左边的曲线：它变成 2.5px 的 --link-hl，透明的粗线 12px、只在描边上接指针，第二行读数有底色
    const hit = fig.locator('.nsx__poly polyline.nsx__hitline');
    await pointAtLine(page, hit, 60, mobile);
    await expect(fig.locator('.nsx__poly'), scheme).toHaveAttribute('data-hl-on', '');
    await expect(poly, scheme).toHaveCSS('stroke', hl);
    await expect(poly, scheme).toHaveCSS('stroke-width', '2.5px');
    expect(await style(iter, 'stroke'), scheme).toBe(accent);
    expect(await style(others.first(), 'stroke'), scheme).toBe(muted);
    expect(await style(rug.first(), 'stroke'), scheme).toBe(text);
    await expect(hit, scheme).toHaveCSS('stroke', CLEAR);
    await expect(hit, scheme).toHaveCSS('stroke-width', '12px');
    await expect(hit, scheme).toHaveCSS('pointer-events', 'stroke');
    await expect(row('poly'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(row('iter'), scheme).toHaveCSS('background-color', CLEAR);
    await pairs(['1', '0.25', '0.25', '0.25']);
    // 指着底下的短线：16 条都变成 2.5px 的 --link-hl，第一行读数有底色
    await pointAtLine(page, fig.locator('.nsx__norm line.nsx__hitline'), 0, mobile);
    await expect(rug.first(), scheme).toHaveCSS('stroke', hl);
    await expect(rug.last(), scheme).toHaveCSS('stroke-width', '2.5px');
    expect(await style(poly, 'stroke'), scheme).toBe(accent);
    expect(await style(dots.first(), 'fill'), scheme).toBe(accent);
    await expect(row('norm'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(row('poly'), scheme).toHaveCSS('background-color', CLEAR);
    await pairs(['0.25', '0.25', '0.25', '0.25']);
    // 指着右边的曲线：曲线变成 2.5px 的 --link-hl，圆点填 --link-hl、描 1px 的 --text，第三行读数有底色
    await pointAtLine(page, fig.locator('.nsx__iter polyline.nsx__hitline'), 150, mobile);
    await expect(iter, scheme).toHaveCSS('stroke', hl);
    await expect(iter, scheme).toHaveCSS('stroke-width', '2.5px');
    await expect(dots.first(), scheme).toHaveCSS('fill', hl);
    await expect(dots.last(), scheme).toHaveCSS('stroke', text);
    expect(await style(poly, 'stroke'), scheme).toBe(accent);
    expect(await style(rug.first(), 'stroke'), scheme).toBe(text);
    for (const l of await exact.all()) expect(await style(l, 'stroke'), scheme).toBe(text);
    await expect(row('iter'), scheme).not.toHaveCSS('background-color', CLEAR);
    await pairs(['1', '0.25', '0.25', '1']);
  }
});

/** 出了画板的字、压在一起的字 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.nsx svg').evaluate((svg: SVGSVGElement) => {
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

test('the figure fits, the axes carry their labels, and no label leaves the board or covers another for either method at any number of steps', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  await expect(fig.locator('text.nsx__ytick')).toHaveText(['0.5', '1', '0.5', '1']);
  await expect(fig.locator('text.nsx__tick')).toHaveText(['0', '0.5', '1', '10⁻⁴', '10⁻³', '10⁻²', '10⁻¹', '1', 'σ', '归一化以后的 σ（对数刻度）']);
  await expect(fig.locator('text.nsx__title')).toHaveText(['一步：σ 换成 p(σ)', '走 5 步以后的 16 个奇异值']);
  for (const m of [0, 1]) {
    await to(fig, '方法', m);
    for (let k = 0; k <= 10; k++) {
      await to(fig, '步数 k', k);
      expect(await stray(fig), `method ${m} k ${k}`).toEqual([]);
    }
  }
  await expectFiguresFit(page);
});

test('lion-sign-descent and adamw-weight-decay list it as related both ways and point here, lora and deltanet-family point here one way, and the module lists it fourth', async ({ page }) => {
  const TITLE = '「Muon 与 MuonClip：Newton–Schulz 正交化」那一页';
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['lion-sign-descent', 'adamw-weight-decay']);
  const CASES = [
    ['optimization/lion-sign-descent/', `按奇异值而不是按坐标把更新拉平的 Muon，见${TITLE}。`, 1],
    ['optimization/adamw-weight-decay/', `Muon 怎样让更新的均方根对齐 AdamW、直接用 AdamW 调好的学习率和 weight decay，见${TITLE}。`, 1],
    ['sft-peft/lora/', `Muon 本身见${TITLE}。`, 0],
    ['architectures/deltanet-family/', `Muon 本身见${TITLE}。`, 0],
  ] as const;
  for (const [p, text, n] of CASES) {
    await page.goto(p);
    await expect(page.locator('#related a[href$="optimization/muon/"]'), p).toHaveCount(n);
    await expect(page.locator('.prose, #interview').filter({ hasText: text }), p).not.toHaveCount(0);
  }
  // reviewed: true 的两页不改，只从本页单向指过去
  for (const p of ['transformer/qk-norm/', 'transformer/attention-variants/']) {
    await page.goto(p);
    await expect(page.locator('a[href$="optimization/muon/"]'), p).toHaveCount(0);
  }
  await page.goto('optimization/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 4)).toEqual(['sgd-momentum-adam', 'adamw-weight-decay', 'lion-sign-descent', 'muon']);
  await expect(page.locator('article[data-topic="muon"]')).toContainText('6 道面试题 · 含手撕');
  // 首页的「优化器与训练动态」卡片：4 个知识点、22 道题
  await page.goto('');
  await expect(page.locator('a[data-module="optimization"]')).toContainText('4 个知识点 · 22 题');
});
```

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/muon.spec.ts`
Expected：`131 page(s) built`；`12 failed`（6 个测试 × 2 个项目，页面还不存在；用到图的测试要等到 `test.slow()` 的超时，一共约 3 分钟）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/optimization/muon.mdx`（`updated` 换成实施当天）：

````markdown
---
title: Muon 与 MuonClip：Newton–Schulz 正交化
module: optimization
order: 4
summary: Muon 只用于隐藏层的二维矩阵：先像 SGD 一样做动量，再用几步 Newton–Schulz 迭代把这个更新换成奇异值都接近 1 的矩阵，原来很小的方向也和大的一样大。精确地把奇异值都换成 1 是谱范数下的最速下降；五次多项式的系数让小的奇异值涨得快，代价是只停在 0.7 到 1.2 附近，不收敛到 1。放大到大模型要加解耦的 weight decay、按矩阵的形状调学习率，torch 2.12.0、2.15.0 的 match_rms_adamw 让更新的均方根是学习率的 0.2 倍。嵌入、输出层和一维的参数交给 AdamW。Kimi K2 的 MuonClip 在每步之后按 attention 的最大 logit 给 query 和 key 的权重乘上一个小于 1 的数，15.5T token 的预训练没有出现 loss spike。
keyPoints:
  - 'Muon 的一步（`torch` 2.12.0、2.15.0 的 `torch.optim.Muon`）：动量 $M_t = \beta M_{t-1} + (1-\beta)G_t$，Nesterov 时用 $D_t = (1-\beta)G_t + \beta M_t$，$O_t$ 是 $D_t$ 走 5 步 Newton–Schulz 的结果，$W_t = (1-\eta\lambda)W_{t-1} - \eta^\prime O_t$。默认 $\eta = 10^{-3}$、$\lambda = 0.1$、$\beta = 0.95$；衰减乘的是没调过的 $\eta$，更新乘调过的 $\eta^\prime$。2502.16982 v1 的式 (1) 和 `torch` 的注释把动量写成 $M_t = \beta M_{t-1} + G_t$，两种写法差一个固定的倍数，归一化以后一步一样。'
  - '谱范数下的最速下降（2409.20325 v2 命题 1、5 和表 1）：$G = U\Sigma V^\top$ 时，谱范数不超过 1 的矩阵里和 $G$ 内积最大的是 $UV^\top$，最大值是核范数 $\operatorname{tr}\Sigma$，锐度为 $h$ 的一步是 $-(\operatorname{tr}\Sigma/h)\,UV^\top$。符号更新对每个坐标取 $\pm1$，$UV^\top$ 对每个奇异值取 1；Muon 和 Lion 一样不用对偶范数当步长，步长固定。'
  - 'Newton–Schulz 迭代：先除以 Frobenius 范数，奇异值都落进 $[0, 1]$；每一步 $X_k = aX_{k-1} + (bA + cA^2)X_{k-1}$（$A = X_{k-1}X_{k-1}^\top$）只改奇异值，每个奇异值 $\sigma$ 换成 $p(\sigma) = a\sigma + b\sigma^3 + c\sigma^5$。经典的三次 $(1.5, -0.5, 0)$ 收敛到 1，但小的奇异值每步只放大 1.5 倍；Keller Jordan 的五次 $(3.4445, -4.7750, 2.0315)$ 让 $p^\prime(0) = 3.4445$，$p(1) = 0.701$，停在离 1 约 0.3 的地方（2505.16932 v5 §1.2）。'
  - '放大到大模型（2502.16982 v1 §2.2）：两条关键的改动是加 weight decay 和按矩阵调更新的大小。满秩的 $UV^\top$ 每个元素的均方根是 $1/\sqrt{\max(d_{\text{out}}, d_{\text{in}})}$（引理 1），乘上 $0.2\sqrt{\max(d_{\text{out}}, d_{\text{in}})}$ 就是 0.2，和 AdamW 通常的 0.2 到 0.4 对齐，可以直接用 AdamW 调好的学习率和 weight decay；Keller Jordan 的实现乘的是 $\sqrt{\max(1, d_{\text{out}}/d_{\text{in}})}$。算力最优的设置下，图 1a 里 Muon 只要约 52% 的训练算力就达到 AdamW 的效果；2509.02046 v3 在各自调好超参以后看到，0.1B 时的加速约 1.3 到 1.4 倍，1.2B 时只剩约 1.1 倍。'
  - '哪些参数用（Keller Jordan 的博客、2502.16982 v1 §2.2）：只用于隐藏层的二维矩阵；嵌入、输出层、norm 的增益和 bias 用 AdamW，`torch` 2.12.0、2.15.0 的 `Muon` 收到不是二维的参数直接报错。Kimi K2（2507.20534 v2 §2.1、算法 1）的 MuonClip 是 Muon 加上 weight decay、更新的均方根对齐和 QK-Clip，QK-Clip 在优化器的一步之后、按每个 head 的最大 logit 改 query 和 key 的权重，因为 `MLA` 推理时不显式算出完整的 key，用不了 QK-norm。'
stats:
  - { value: "3.4445", label: "五次 Newton–Schulz 的 p′(0)，三次的是 1.5：小的奇异值每步放大这么多倍，代价是 p(1) = 0.701，收敛不到 1" }
  - { value: "0.2", label: "2502.16982 v1 式 (4) 让 Muon 更新的均方根是学习率的 0.2 倍，AdamW 的通常在 0.2 到 0.4" }
  - { value: "0.5%", label: "4096 × 4096 的矩阵、每步 400 万 token 时，5 步 Newton–Schulz 的浮点运算占这个矩阵前向加反向的比例（本页算的）" }
questions:
  - id: muon-steepest
    type: 概念
    q: Muon 的一步怎样写？为什么说把更新换成 $UV^\top$ 是谱范数下的最速下降？它和 Lion 的符号更新是什么关系？
    a: |
      - **更新式。** `torch` 2.12.0、2.15.0 的 `torch.optim.Muon`：动量缓冲从 0 开始，$M_t = \beta M_{t-1} + (1-\beta)G_t$（代码是 `buf.lerp_(grad, 1 - momentum)`）；Nesterov 时用 $D_t = (1-\beta)G_t + \beta M_t$，否则 $D_t = M_t$；$O_t$ 是 $D_t$ 走 $k$ 步 Newton–Schulz 的结果；最后 $W_t = (1-\eta\lambda)W_{t-1} - \eta' O_t$。默认 $\eta = 10^{-3}$、$\lambda = 0.1$、$\beta = 0.95$、Nesterov、$k = 5$。衰减乘没调过的 $\eta$，更新乘按形状调过的 $\eta'$（见本页「面试追问」一节里讲开销的那道题）。2502.16982 v1 的式 (1) 和 `torch` 的注释写成 $M_t = \beta M_{t-1} + G_t$、Nesterov 时 $G_t + \beta M_t$，和代码的写法差一个固定的倍数 $1/(1-\beta)$，Newton–Schulz 先除以 Frobenius 范数，一步一样，只是缓冲的大小不同（本页的测试核对了）。
      - **谱范数下的最速下降。** 2409.20325 v2 的命题 1 对任何范数都成立：在二次模型 $\langle G, \Delta W\rangle + \tfrac{h}{2}\lVert\Delta W\rVert^2$ 下，最优的一步是对偶范数除以锐度 $h$，方向是单位球上和 $G$ 内积最大的方向。范数取谱范数 $\lVert\cdot\rVert_{\mathrm{op}}$（最大的奇异值）时，写 $G = U\Sigma V^\top$（$U$、$V$ 各有 $r$ 列，$r$ 是秩），$\langle G, Y\rangle = \operatorname{tr}(\Sigma\, U^\top Y V)$；$\lVert Y\rVert_{\mathrm{op}} \le 1$ 时 $U^\top Y V$ 的对角元都不超过 1，所以内积不超过 $\operatorname{tr}\Sigma$，$Y = UV^\top$ 时取到。最大值 $\operatorname{tr}\Sigma$ 是核范数，谱范数的对偶范数；一步是 $-(\operatorname{tr}\Sigma/h)\,UV^\top$（命题 5 和表 1，$G$ 满秩时唯一）。
      - **和 Lion 的关系。** $\ell_\infty$ 下的最速方向是 $\operatorname{sign}(g)$，每个坐标取 $\pm1$；谱范数下是 $UV^\top$，每个奇异值取 1，奇异向量不动。Lion 的一步固定是 $\eta$，不乘 $\lVert c_t\rVert_1$；Muon 也不乘 $\operatorname{tr}\Sigma$，步长固定是 $\eta'$。两者的方向都只看梯度的「形状」，不看它的大小。两者的不同在基：符号更新依赖坐标基，$UV^\top$ 跟着 $G$ 的奇异向量转（本页的读法）。
      - **为什么要这样做。** Keller Jordan 的博客说，Transformer 里二维参数的 SGD 动量和 Adam 的更新通常条件数很高，几乎是低秩的矩阵；他推测正交化把更新里很小、却对学习重要的「罕见方向」放大了。这是推测，博客没有证明。2409.20325 v2 讲 Shampoo 的那一节还说，Shampoo 关掉累积（$L_t = G_tG_t^\top$、$R_t = G_t^\top G_t$）时 $(GG^\top)^{-1/4}G(G^\top G)^{-1/4} = UV^\top$，博客因此把关掉动量的 Muon 看作不累积的 Shampoo。
  - id: muon-ns
    type: 概念
    q: Newton–Schulz 迭代为什么只改奇异值？经典的三次系数和 Muon 的五次系数各有什么取舍？为什么先除以 Frobenius 范数，不直接做奇异值分解？
    a: |
      - **只改奇异值。** 一步是 $X_k = aX_{k-1} + (bA + cA^2)X_{k-1}$，$A = X_{k-1}X_{k-1}^\top$。写 $X_{k-1} = U\Sigma V^\top$，$A = U\Sigma^2U^\top$，$AX_{k-1} = U\Sigma^3V^\top$，$A^2X_{k-1} = U\Sigma^5V^\top$，所以 $X_k = U\,p(\Sigma)\,V^\top$，$p(\sigma) = a\sigma + b\sigma^3 + c\sigma^5$ 对每个奇异值分别作用，$U$、$V$ 不变；走 $k$ 步就是 $p$ 复合 $k$ 次。只要 $p^{(k)}(\sigma)$ 接近 1，结果就接近 $UV^\top$。
      - **先归一化。** 迭代只在 $\sigma$ 落在一个区间里时才把它推向 1，Keller Jordan 的博客的第一个要求是起点的奇异值都在 $[0, 1]$ 里。Frobenius 范数是奇异值的平方和开方，不小于最大的奇异值，除以它以后最大的奇异值不超过 1；博客说这样缩放无害，因为 $UV^\top$ 不随 $G$ 乘一个正数而变。代价是奇异值很多时它们都被压小：本页的图里 16 个奇异值从 $10^{-3}$ 到 1，Frobenius 范数是 1.29，最大的奇异值只剩 0.78。`torch` 2.12.0、2.15.0 写成 $X / \max(\lVert X\rVert_F, \epsilon)$，$\epsilon = 10^{-7}$ 只防零矩阵。
      - **三次和五次。** 经典的三次 $p(\sigma) = (3\sigma - \sigma^3)/2$，在 $(0, \sqrt3)$ 里的奇异值都收敛到 1（2409.20325 v2 附录 A 的式 (36)），在 1 附近收敛得很快，但小的奇异值每步只放大 $p^\prime(0) = 1.5$ 倍：图里最小的 $7.8\times10^{-4}$ 走 5 步只到 $5.9\times10^{-3}$。博客说要让 $a = p^\prime(0)$ 尽量大，同时让 $p^{(N)}$ 的极限落在 $[0.7, 1.3]$ 里，因为它们在实验里看到离 1 差到约 0.3 也不伤 loss 曲线；用一种临时的梯度方法搜出 $(3.4445, -4.7750, 2.0315)$，只走 5 步就够了。代价是不收敛到 1：$p(1) = 0.701$，图里走 7 步以后读数停在最小 0.68、最大 1.13。2505.16932 v5 §1.2 说这个多项式停在误差约 0.3 的地方，但在步数很少时比 Newton–Schulz 好；`torch` 2.12.0、2.15.0 的注释说结果大约是 $US'V^\top$、$S'_{ii}$ 大约是 0.5 到 1.5 之间的均匀分布，和 $UV^\top$ 比不伤效果。
      - **为什么不做奇异值分解。** 博客说奇异值分解太慢；Newton–Schulz 只有矩阵乘，可以稳定地在 bfloat16 里算，耦合的 Newton 迭代要 float32 或更高的精度才不出数值问题。2505.16932 v5 的 Polar Express 每一步按一个极小极大问题选系数，前期和渐近都尽量快，也处理了 bfloat16 的精度；它在 `FineWeb` 上训 `GPT-2-Large`（774M），10 亿 token 时最好的验证 loss 是 3.340，Keller Jordan 的系数是 3.398；100 亿 token 时是 2.913 对 2.921。
      - **追问：步数少一点会不会反而更好？** 2026 年的 2608.26288（2 位作者，只看了摘要）：摘要说，有限步的 Newton–Schulz 对非光滑、非凸的优化反而有好处，步数只要随目标精度按对数增长就能收敛到驻点，精确的正交化却可能不收敛。2026 年的 2610.30280（4 位作者，只看了摘要）：摘要说，梯度离低秩远、最大的几个奇异方向上曲率高时正交化才划算；Muon 用的那几步 Newton–Schulz 对很小的奇异值像梯度下降一样处理，所以步数少的版本可能比精确的正交化收敛得快，在一个用 Muon 训练的 Transformer 里，attention 矩阵约四分之一的奇异值落在这个区间。两篇都只给了摘要里的结论，本页没有核对它们的设定。
  - id: muon-calc
    type: 计算
    q: 一个 $4096\times4096$ 的矩阵，每步 400 万 token 时，5 步 Newton–Schulz 的浮点运算占这个矩阵前向加反向的比例是多大？每步 50 万 token 呢？`match_rms_adamw` 给学习率乘上什么数，更新的均方根变成多大？这些开销换来多大的加速？
    a: |
      - **一步 Newton–Schulz。** $d\times d$ 的方阵（$d = d_{\text{out}} = d_{\text{in}}$），一步要算 $A = X_{k-1}X_{k-1}^\top$、$A^2$ 和 $(bA + cA^2)X_{k-1}$ 三次矩阵乘，每次 $2d^3$ 次浮点运算，一共 $6d^3$；5 步 $30d^3$。博客写的一般形式里 $d_{\text{out}} \le d_{\text{in}}$，一步 $2(2d_{\text{in}}d_{\text{out}}^2 + d_{\text{out}}^3)$，方阵时是 $6d^3$。
      - **占比。** 这个矩阵每步的前向加反向约 $6d^2B$（$B$ 是一步的 token 数，博客也这样取），比值是 $30d^3/(6d^2B) = 5d/B$。$d = 4096$、$B = 4\times10^6$ 时是 0.51%，$B = 5\times10^5$ 时是 4.1%（本页算的）。博客按同样的思路给出上界 $5d/B$（$d$ 取模型的宽度，博客把步数和宽度记作 $T$、$m$）：`NanoGPT` 的纪录 $d = 768$、$B = 524288$ 时是 0.7%，`Llama` 405B 的 $d = 16384$、$B = 1.6\times10^7$ 时是 0.5%。batch 越小，开销占得越多。
      - **调学习率。** 满秩的 $UV^\top$ 有 $\min(d_{\text{out}}, d_{\text{in}})$ 个奇异值都是 1，Frobenius 范数的平方是 $\min(d_{\text{out}}, d_{\text{in}})$，除以元素个数 $d_{\text{out}}d_{\text{in}}$ 再开方，每个元素的均方根是 $1/\sqrt{\max(d_{\text{out}}, d_{\text{in}})}$（2502.16982 v1 引理 1）。式 (4) 把更新乘上 $0.2\sqrt{\max(d_{\text{out}}, d_{\text{in}})}$，均方根就是 0.2，那篇论文说 AdamW 更新的均方根通常在 0.2 到 0.4，这样可以直接用 AdamW 调好的学习率和 weight decay。$4096\times4096$ 时放大 $0.2\times64 = 12.8$ 倍，更新的均方根是 $0.2\eta$；`torch` 2.12.0、2.15.0 的默认 `original` 乘 $\sqrt{\max(1, d_{\text{out}}/d_{\text{in}})}$，方阵时是 1，均方根只有 $\eta/64$（本页算的）。两种写法都只在 $\eta'$ 上，衰减仍然乘 $\eta$。
      - **换来的加速。** 2502.16982 v1 在 399M 到 1.5B 的稠密 `Llama` 结构上按算力最优的 token 数训练，Muon 直接用 AdamW 网格搜出来的超参，图 1a 里 Muon 只要约 52% 的训练算力就达到 AdamW 的效果，摘要说约 2 倍的算力效率。2509.02046 v3 在 0.1B 到 1.2B、数据是 `Chinchilla` 最优的 1 到 8 倍的设置下给每个优化器各自调超参，按训练结束时的验证 loss 比：摘要说矩阵类优化器的加速从 0.1B 的 1.4 倍降到 1.2B 的 1.1 倍（正文说 0.1B 时 Muon 和 `Soap` 约 1.3 倍，最高 1.4 倍）；它的附录说 2502.16982 给 AdamW 用的学习率偏低（400M 到 1.5B 用 $8\times10^{-4}$ 到 $9\times10^{-4}$）。
  - id: muon-compare
    type: 对比
    q: 对照本页「图示」一节，三次、五次的 Newton–Schulz 和精确的正交化，走 0 到 10 步时怎样处理同一个矩阵的奇异值？Muon 为什么用五次、只走 5 步？
    a: |
      - **精确的正交化。** 所有奇异值都换成 1，就是图里两边的点线；要先做奇异值分解，太慢。
      - **三次。** $p^\prime(0) = 1.5$，$p(1) = 1$：大的奇异值很快到 1，小的每步只放大 1.5 倍。
      - **五次。** $p^\prime(0) = 3.4445$，$p(1) = 0.701$：小的奇异值每步放大约 3.4 倍，大的被推过 1 又拉回来，最后在 0.68 到 1.2 之间来回，不收敛到 1。
      - **在图上看。** 默认是五次、5 步，除以 Frobenius 范数 1.29 以后奇异值从 $7.8\times10^{-4}$ 到 0.78，走 5 步以后最小 0.37、最大 1.16，离 1 最远 0.63。拖到 7 步，最小 0.68、最大 1.13，离 1 最远 0.32，再拖到 10 步也是这三个数。切到三次，5 步时最小只有 $5.9\times10^{-3}$，最大 1.00，离 1 最远 0.99；拖到 10 步，最小 0.045，离 1 最远还是 0.96。拖到 0 步，两种方法都是归一化以后的样子，离 1 最远 1.00；走 1 步，五次的最小值是 $2.7\times10^{-3}$，三次是 $1.2\times10^{-3}$。左边五次的曲线在 $\sigma \approx 0.55$ 处到 1.20、在 1 处是 0.701，三次的在 1 处正好是 1。这些都是 16 个奇异值、在 float64 里精确算的示意。
      - **为什么五次、5 步。** Keller Jordan 的博客说，离 1 差到约 0.3 在实验里不伤 loss 曲线，所以把 $p^\prime(0)$ 尽量做大，换来只走 5 步；图里五次走 7 步以后离 1 最远约 0.32，正好是这个量级。真实的梯度矩阵最小的奇异值常常比图里的还小，三次走 10 步都推不起来，五次几步就推到 0.7 附近（本页的读法）。
      - **追问：一直用 Muon 到训练结束好吗？** 2026 年的 2606.21514（6 位作者，只看了摘要）：摘要说，在一个河谷形状的 loss 上，Muon 朝解分段直线前进，梯度下降和 Adam 一类沿弯曲的路径渐近地靠近；步长有限时，同样大小的归一化更新让 Muon 在解附近容易冲过头，能用的步长随残差变小。摘要说，语言模型预训练的实验支持这个发现，从 Muon 换到 AdamW 可以保留前期的快速进展、改善后期的细调。
  - id: muon-which
    type: 概念
    q: 哪些参数用 Muon、哪些用 AdamW，为什么？Kimi K2 的 MuonClip 在 Muon 上加了什么、加在哪一步？后训练也用 Muon 吗？
    a: |
      - **只用于隐藏层的二维矩阵。** Keller Jordan 的博客：Muon 是给隐藏层的二维参数用的，标量、向量参数和输入、输出层用 AdamW 这类标准方法；卷积核把后三维摊平。博客说，经验上嵌入和最后的分类头即使是二维的也要用 AdamW 才能得到最好的效果，嵌入层的动态应该不同可以从 modular norm 的理论推出来，输出层的不同「似乎推不出来，是经验」。它还说 Q、K、V 分成三个参数分别做正交化比拼在一起好。2502.16982 v1 §2.2 也说实践中 AdamW 和 Muon 搭配，处理它称为非矩阵的参数（`RMSNorm`、输出层和嵌入），没有另给理由。`torch` 2.12.0、2.15.0 的文档也这样建议：Muon 是给隐藏层的二维参数用的，bias 和嵌入这类参数用 AdamW 这类标准方法；它的 `torch.optim.Muon` 收到不是二维的参数直接报 `ValueError`（本页的测试核对了），要自己把参数分成两组、交给两个优化器。
      - **MuonClip 加了什么。** 2507.20534 v2 §2.1 和算法 1：MuonClip 是 Muon 加上 weight decay、更新的均方根对齐（乘 $0.2\sqrt{\max(d_{\text{out}}, d_{\text{in}})}$）和 QK-Clip。QK-Clip 在优化器的一步之后做：前向时已经算出每个 head 在这个 batch 里的最大 logit $S_{\max}^j$，超过阈值 $\tau$ 时取 $\gamma_j = \tau/S_{\max}^j$，给这个 head 的 query、key 权重乘上小于 1 的数，`MLA` 里 head 自己的不带位置的部分各乘 $\sqrt{\gamma_j}$、自己的旋转位置 query 乘 $\gamma_j$，所有 head 共享的旋转位置 key 不动。它不改这一步的前向和反向，只用最大 logit 当信号改权重。K2 取 $\tau = 100$，是 32B 激活 / 1.04T 总参的 MoE，在 15.5T token 的预训练里没有出现 loss spike。逐个 head 的式子和 QK-norm、logit soft-capping 的对比，见「QK-norm 与 attention logit 增长」那一页。
      - **为什么 K2 需要它。** 那篇论文说，放大 Muon 时 attention 的 logit 会爆炸，在它的实验里 Muon 比 AdamW 更常见：9B 激活 / 53B 总参的中等规模 MoE 用原样的 Muon，最大 logit 很快超过 1000。附录 E 给的解释写明是一个假设：Muon 的更新各个奇异值一样大，权重的奇异值更容易长大。QK-norm 用不了，是因为 `MLA` 推理时 key 矩阵没有完全算出来（`MLA` 的矩阵吸收见「MHA / MQA / GQA / MLA」那一页）；2511.21377 的摘要也这样说，改用按参数给 $W_Q$、$W_K$ 不同的学习率来控制 logit 的变化。
      - **后训练。** 2507.20534 v2 §3.1 说后训练也用 Muon，并建议用 Muon 微调 K2。2605.19282 的摘要说，在 `Qwen3` 的 1.7B、4B 上用 GRPO 和 `GMPO` 做 RLVR 时 Muon 塌到 0，它提出的高通的 Newton–Schulz（`Pion`）在 MATH 和 GSM8K 上胜过 AdamW；它的解释是 RLVR 的梯度信噪比低、要保住每个 head 的分工，把所有奇异值拉平会不稳定。这两篇说的是不同的场景，用不用要看任务（本页的读法）。
      - **追问：有没有比 QK-Clip 更通用的稳住 Muon 的办法？** 2026 年的 2609.11655（3 位作者，只看了摘要）：摘要说，Muon 把谱拉平容易让训练不稳定，表现为 loss spike 和权重无限增长；`Musec` 不把所有奇异值都换成约 1，只截掉超过阈值的奇异值、保留动量原来的谱结构，软的版本可以用耦合的 Newton–Schulz 近似。摘要说它是优化器层面、不依赖结构的办法，并给出非凸、非光滑随机优化里的收敛保证。
  - id: muon-code
    type: 手撕
    q: 手撕：Newton–Schulz 正交化和 Muon 的一步；怎样和 `torch.optim.Muon` 对上？
    a: |
      - **代码。**

        ```python
        import math
        import numpy as np

        def newton_schulz(G, coeffs=(3.4445, -4.775, 2.0315),
                          steps=5, eps=1e-7):
            a, b, c = coeffs
            X = np.array(G, dtype=float)
            tall = X.shape[0] > X.shape[1]
            if tall:
                X = X.T
            X = X / max(np.linalg.norm(X), eps)
            for _ in range(steps):
                A = X @ X.T
                X = a * X + (b * A + c * A @ A) @ X
            return X.T if tall else X

        def muon_step(W, G, buf, lr, momentum=0.95,
                      weight_decay=0.1):
            buf = momentum * buf + (1 - momentum) * G
            d = (1 - momentum) * G + momentum * buf
            O = newton_schulz(d)
            rows, cols = W.shape
            scale = math.sqrt(max(1, rows / cols))
            W = W * (1 - lr * weight_decay) - lr * scale * O
            return W, buf
        ```

      - **要点。** 高的矩阵先转置，$XX^\top$ 是小的那个 Gram 矩阵，最后转置回来；先除以 Frobenius 范数，$\epsilon$ 是分母的下限；一步的多项式是 $aX + (bA + cA^2)X$。动量是梯度的指数移动平均，Nesterov 再和梯度插值一次；衰减用没调过的学习率、放在更新之前；`torch` 2.12.0、2.15.0 默认按 $\sqrt{\max(1, d_{\text{out}}/d_{\text{in}})}$ 调学习率，另一种 `match_rms_adamw` 乘 $0.2\sqrt{\max(d_{\text{out}}, d_{\text{in}})}$。
      - **怎样验证。** `torch` 的 Newton–Schulz 在 bfloat16 里算，直接比只能放宽到 bfloat16 的误差。测试先把它的 Newton–Schulz 换成逐行照抄、只去掉 bfloat16 的那一份，再用 float64 跑原样的 `torch.optim.Muon` 20 步，权重和缓冲都差不到 $10^{-12}$；原样的 `torch.optim.Muon` 只比一步，按 bfloat16 放宽。`newton_schulz` 本身和「先做奇异值分解、再对每个奇异值用 $p$」比，三次走 30 步就是 $UV^\top$。
papers:
  - { title: "Old Optimizer, New Norm: An Anthology", arxiv: "2409.20325", year: 2024 }
  - { title: "Muon: An optimizer for hidden layers in neural networks", url: "https://kellerjordan.github.io/posts/muon/", year: 2024 }
  - { title: "Muon is Scalable for LLM Training", arxiv: "2502.16982", year: 2025 }
  - { title: "The Polar Express: Optimal Matrix Sign Methods and Their Application to the Muon Algorithm", arxiv: "2505.16932", year: 2025 }
  - { title: "Kimi K2: Open Agentic Intelligence", arxiv: "2507.20534", year: 2025 }
  - { title: "Fantastic Pretraining Optimizers and Where to Find Them", arxiv: "2509.02046", year: 2025 }
  - { title: "Controlling changes to attention logits", arxiv: "2511.21377", year: 2025 }
  - { title: "Rethinking Muon Beyond Pretraining: Spectral Failures and High-Pass Remedies for VLA and RLVR", arxiv: "2605.19282", year: 2026 }
  - { title: "Towards Understanding the Power and Limits of the Muon Optimizer: A River-Valley Perspective", arxiv: "2606.21514", year: 2026 }
  - { title: "Muon with Finite Newton-Schulz: The Smoothing Benefit in Nonsmooth Nonconvex Optimization", arxiv: "2608.26288", year: 2026 }
  - { title: "Musec: MomentUm SpEctral Clipping for Stable Muon-type Training", arxiv: "2609.11655", year: 2026 }
  - { title: "A Quadratic Lens on Muon's Polar Update: Benefits, Pitfalls, and the Role of Newton-Schulz", arxiv: "2610.30280", year: 2026 }
related: [lion-sign-descent, adamw-weight-decay]
reviewed: false
updated: 2026-12-21
---

import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import NewtonSchulzExplorer from '@/components/viz/NewtonSchulzExplorer';

## 直觉

SGD 和 Adam 的更新对每个坐标分别处理，一个二维的权重矩阵在它们眼里只是一串数。Transformer 里这些矩阵的更新通常条件数很高，几乎是低秩的：少数几个方向很大，其余的方向很小。<mark>Muon 先像 SGD 一样做动量，再用几步 Newton–Schulz 迭代把这个更新换成奇异值都接近 1 的矩阵，奇异向量不动，原来很小的方向也和大的一样大；它只用于隐藏层的二维矩阵，嵌入、输出层和一维的参数交给 AdamW。</mark>Keller Jordan 的博客推测，这样放大了更新里很小、却对学习重要的方向。

把奇异值都精确地换成 1，得到的 $UV^\top$ 是谱范数下的最速下降方向，就像 $\operatorname{sign}(g)$ 是 $\ell_\infty$ 下的；Muon 和 Lion 一样不按梯度的大小定步长。Newton–Schulz 迭代只做矩阵乘，可以在 bfloat16 里算，每一步按同一个奇数次多项式改每个奇异值。Muon 的五次多项式为了少走几步，让小的奇异值涨得很快，代价是停在 1 附近、不收敛到 1。

符号更新和 $\ell_\infty$ 下的最速下降，见「Lion 与符号更新：signSGD、Lion 与最速下降的范数视角」那一页。Muon 的衰减和 `torch` 2.12.0、2.15.0 的 AdamW 一样乘学习率，每步的衰减和时间尺度见「AdamW 与 weight decay：解耦、时间尺度与平衡范数」那一页。Kimi K2 的 QK-Clip 逐个 head 的式子，见「QK-norm 与 attention logit 增长」那一页；Newton–Schulz 要整块的矩阵，2502.16982 v1 §2.3 讲了参数按 ZeRO-1 切开时怎样做，切分本身见「ZeRO-1/2/3 与 FSDP」那一页。

## 图示

<NewtonSchulzExplorer client:visible />

一个矩阵的 16 个奇异值从 $10^{-3}$ 到 1 按对数均匀取，除以 Frobenius 范数 1.29 以后是 $7.8\times10^{-4}$ 到 0.78，就是右边底下的 16 条短线。左边是一步的多项式 $p(\sigma)$，实线是当前的方法，虚线是另一个；右边是走 $k$ 步以后的 $p^{(k)}(\sigma)$（横轴是对数刻度），16 个圆点是这个矩阵的奇异值走 $k$ 步以后的值，两边的点线是精确的正交化，都是 1。默认是五次、5 步，最小的奇异值到 0.37、最大的到 1.16；拖到 7 步，最小 0.68、最大 1.13，再往后读数不变。切到三次，5 步时最小的只有 $5.9\times10^{-3}$，大的已经是 1.00；拖到 10 步，最小的也只到 0.045。

<Callout type="warn">

图是示意：16 个奇异值是按式子取的，不是真实梯度的；图在 float64 里算，`torch` 2.12.0、2.15.0 的 `torch.optim.Muon` 在 bfloat16 里算，每步还有舍入。真实的权重矩阵有成百上千个奇异值，除以 Frobenius 范数以后每个都更小，最小的可能比图里的 $7.8\times10^{-4}$ 小得多。

</Callout>

## 推导

**记号。** $W$ 是一个 $d_{\text{out}}\times d_{\text{in}}$ 的权重矩阵（$d_{\text{out}}$ 行、$d_{\text{in}}$ 列，方阵时边长写 $d$），$W_t$ 是第 $t$ 步以后的值，$G_t$ 是第 $t$ 步的梯度（不标步数时写 $G$）。$M_t$ 是动量缓冲，$\beta$ 是动量系数（Lion 那一页有 $\beta_1$、$\beta_2$ 两个，本页只有一个），$D_t$ 是送进 Newton–Schulz 的矩阵，$O_t$ 是它走完以后的结果。$\eta$ 是学习率，$\eta'$ 是按形状调过的学习率，$\lambda$ 是 weight decay 的系数。$U\Sigma V^\top$ 是奇异值分解（$U$、$V$ 各有 $r$ 列，$r$ 是秩，$\Sigma$ 是对角的），$\sigma$ 是一个奇异值，$\sigma_i$ 是第 $i$ 个，$S'$ 是 `torch` 的注释里代替 $\Sigma$ 的对角阵，$\operatorname{tr}$ 是迹，$\langle G, Y\rangle = \operatorname{tr}(G^\top Y)$ 是矩阵的内积。$\lVert\cdot\rVert_F$ 是 Frobenius 范数，$\lVert\cdot\rVert_{\mathrm{op}}$ 是谱范数（最大的奇异值），$\lVert\cdot\rVert$ 是一般的范数，$\Delta W$ 是一步，$h$ 是锐度（2409.20325 记作 $\lambda$），$Y$ 是单位球上的方向（Lion 那一页的方向是向量，写 $u$）。$X_k$ 是 Newton–Schulz 走 $k$ 步以后的矩阵（$X_0$ 是归一化以后的 $D_t$，不标步数时写 $X$），$A = X_{k-1}X_{k-1}^\top$，$a$、$b$、$c$ 是多项式的系数，$p(\sigma) = a\sigma + b\sigma^3 + c\sigma^5$，$p^{(k)}$ 是它复合 $k$ 次，$k$ 是步数，$\epsilon$ 是归一化的下限。$B$ 是一步的 token 数，$g$ 和 $c_t$ 是 Lion 那一页的梯度和插值，$\operatorname{sign}$ 按坐标取符号，$\ell_\infty$ 范数是坐标绝对值的最大值。答案里 Kimi K2 的 $S_{\max}^j$ 是第 $j$ 个 head 的最大 logit，$\tau$ 是阈值，$\gamma_j$ 是乘上的比例（小于 1），$W_Q$、$W_K$ 是 query、key 的权重，$L_t$、$R_t$ 是 Shampoo 的两个累积量。

**Muon 的一步。** `torch` 2.12.0、2.15.0 的 `torch.optim.Muon`，动量缓冲 $M_0 = 0$：

$$
\begin{aligned}
M_t &= \beta M_{t-1} + (1-\beta)\, G_t \\
D_t &= (1-\beta)\, G_t + \beta M_t \\
W_t &= (1-\eta\lambda)\, W_{t-1} - \eta'\, O_t
\end{aligned}
$$

$O_t$ 是 $D_t$ 走 $k$ 步 Newton–Schulz 的结果，不用 Nesterov 时 $D_t = M_t$。默认的 `original` 取 $\eta' = \eta\sqrt{\max(1, d_{\text{out}}/d_{\text{in}})}$，`match_rms_adamw` 取 $\eta' = 0.2\,\eta\sqrt{\max(d_{\text{out}}, d_{\text{in}})}$（2.15.0 还有一种 `spectral_unclamped`，$\eta' = \eta\sqrt{d_{\text{out}}/d_{\text{in}}}$）。2502.16982 v1 的式 (1) 写 $M_t = \beta M_{t-1} + G_t$，它乘上 $1-\beta$ 就是上面的 $M_t$；Newton–Schulz 先除以 Frobenius 范数，$O_t$ 不变。

**谱范数下的最速下降。** 2409.20325 v2 的命题 1 对 $\lVert\cdot\rVert_{\mathrm{op}}$ 写出来：

$$
\begin{aligned}
\Delta W^\star &= \arg\min_{\Delta W}\ \langle G, \Delta W\rangle + \tfrac{h}{2}\lVert\Delta W\rVert_{\mathrm{op}}^2 \\
&= -\frac{\operatorname{tr}\Sigma}{h}\ \arg\max_{\lVert Y\rVert_{\mathrm{op}} = 1} \langle G, Y\rangle \\
&= -\frac{\operatorname{tr}\Sigma}{h}\, UV^\top
\end{aligned}
$$

$\langle G, Y\rangle = \operatorname{tr}(\Sigma\, U^\top YV) = \sum_i \sigma_i (U^\top YV)_{ii}$。$\lVert Y\rVert_{\mathrm{op}} \le 1$ 时 $U^\top YV$ 的每个对角元都不超过 1，内积不超过 $\sum_i \sigma_i = \operatorname{tr}\Sigma$，$Y = UV^\top$ 时 $U^\top YV$ 是单位阵，取到等号。Muon 的方向是 $UV^\top$（Newton–Schulz 算的是它的近似），步长固定是 $\eta'$。

**Newton–Schulz 迭代。** 先 $X_0 = D_t/\max(\lVert D_t\rVert_F, \epsilon) = U\Sigma V^\top$（行比列多时先转置），第 $k$ 步：

$$
\begin{aligned}
A &= X_{k-1}X_{k-1}^\top \\
X_k &= aX_{k-1} + (bA + cA^2)\,X_{k-1} \\
&= U\, p^{(k)}(\Sigma)\, V^\top \\
p(\sigma) &= a\sigma + b\sigma^3 + c\sigma^5
\end{aligned}
$$

$\lVert X_0\rVert_F^2$ 是奇异值的平方和，所以归一化以后每个奇异值都不超过 1。三次 $(a, b, c) = (1.5, -0.5, 0)$ 的不动点是 0 和 1，$p^\prime(1) = 0$，在 1 附近二次收敛，$p^\prime(0) = 1.5$。五次 $(3.4445, -4.7750, 2.0315)$ 的 $p^\prime(0) = 3.4445$，$p(1) = 0.701$，$p$ 在 $\sigma \approx 0.55$ 处到最高约 1.20、在 $\sigma \approx 1.05$ 处到最低约 0.68，奇异值在这两个值之间来回，不收敛到 1。$d\times d$ 的方阵一步三次矩阵乘，$6d^3$ 次浮点运算。

## 手撕

NumPy，本页的手撕题。`newton_schulz` 把一个二维矩阵正交化（默认五次、5 步），`muon_step` 是 Muon 的一步，返回新的权重和动量缓冲，`adjust_lr` 是 `'original'` 或 `'match_rms_adamw'`。守卫用到文件开头的 `_check_matrix`、`_check_ns`、`_check_step`（矩阵是二维的，三个系数是有限数，步数是 0 到 99 的整数，$\epsilon$、学习率是正的有限数，动量在 $[0, 1)$ 里，weight decay 是非负的有限数），默认的系数是文件开头的 `QUINTIC`，只用 `numpy` 和 `math`。

<AnnotatedCode src="optimization/muon.py" region="main" />

测试（`solutions/optimization/test_muon.py`）核对：`newton_schulz` 和「先做奇异值分解、再对每个奇异值用 $p$」一样（六种形状，三次和五次，0、1、2、5、6 步），高的矩阵和它的转置走同一串运算，三次走 30 步就是 $UV^\top$、五次停在 0.68 到 1.21 之间，图里那个矩阵走 0、1、5、10 步的奇异值就是图里的圆点；0 步就是除以 Frobenius 范数，$\epsilon$ 是分母的下限，零矩阵不出 NaN，不改调用者的数组；`muon_step` 和把 Newton–Schulz 换成 float64 照抄的 `torch.optim.Muon`（`torch` 2.12.0、2.15.0）走 20 步一样（五组学习率、动量、Nesterov、weight decay 和两种调学习率的办法，三种形状），原样的 `torch.optim.Muon` 在 bfloat16 里算、一步以内差不到 0.08；`torch` 的默认值，它和本文件都不收一维的参数；两种调学习率的办法，`match_rms_adamw` 时更新的均方根正好是 $0.2\eta$；动量写成 $\beta M + G$ 时一步一样、缓冲差 $1/(1-\beta)$ 倍；衰减用没调过的学习率、在更新之前；不改调用者的数组，守卫的两侧；计算题里开销的数；图的孪生函数的守卫和 `src/lib/newton-schulz.ts` 一样，读数在每个步数、两种方法上和它逐个对上。
````

页面里有几处是本页自己算或读的，不挂到论文上：计算题里 5 步 Newton–Schulz 占前向加反向的 $5n/B$（$n = 4096$ 时 0.51% 和 4.1%）、`match_rms_adamw` 在 $4096\times4096$ 上的 12.8 倍和 `original` 的 $\eta/64$（页面写了「本页算的」，`test_the_overhead_numbers_of_the_calc_answer` 和 `test_match_rms_adamw_gives_an_update_rms_of_0_2_lr` 算过）；符号更新依赖坐标基、$UV^\top$ 跟着奇异向量转，真实梯度的小奇异值三次推不起来（页面写了「本页的读法」）；后训练用不用 Muon 要看任务（同上）。博客的上界原文是 $Tm/B$（$T$ 是步数、$m$ 是宽度），页面统一写成 $5d/B$（$d$ 是方阵的边长）并注明博客的记号，免得和 $d_{\text{out}}\times d_{\text{in}}$ 的写法冲突。2409.20325 的锐度 $\lambda$ 写成 $h$（$\lambda$ 留给 weight decay），单位球上的方向写成 $Y$，「记号」一段说了。四篇 2026 年 6 月以后的论文只在追问里，都写了「只看了摘要」和作者数。答案里引的 2511.21377、2605.19282 也只看了摘要，页面写的是「摘要也这样说」「摘要说」。lora、deltanet-family 的追问里本来就提到 Muon（LoRA-Muon、KDA 配 Muon），各加一句指过来；本页不指回去，它们的 `related` 也不动。

- [ ] **Step 9: lion-sign-descent、adamw-weight-decay、lora、deltanet-family、两个 spec、README**

先建页面再改两页的 `related`：`related` 要指向已有的页面，而且必须双向，构建才过。

`src/content/topics/optimization/lion-sign-descent.mdx`，「直觉」第三段的最后一句（14a 写的），后面接一句指向 muon：

原文：

```markdown
用 LionW 做 LoRA 和全量微调时最好的学习率差多少，见「LoRA：低秩更新、α/r 与合并回去」那一页。
```

改成：

```markdown
用 LionW 做 LoRA 和全量微调时最好的学习率差多少，见「LoRA：低秩更新、α/r 与合并回去」那一页。按奇异值而不是按坐标把更新拉平的 Muon，见「Muon 与 MuonClip：Newton–Schulz 正交化」那一页。
```

`src/content/topics/optimization/lion-sign-descent.mdx`，头部的 related（14a 写的），加上 muon：

原文：

```yaml
related: [sgd-momentum-adam, adamw-weight-decay]
```

改成：

```yaml
related: [sgd-momentum-adam, adamw-weight-decay, muon]
```

`src/content/topics/optimization/adamw-weight-decay.mdx`，指针那一段的最后一句（14a 写的），后面接一句指向 muon：

原文：

```markdown
换成 Lion 时学习率和 weight decay 怎样换算，见「Lion 与符号更新：signSGD、Lion 与最速下降的范数视角」那一页。
```

改成：

```markdown
换成 Lion 时学习率和 weight decay 怎样换算，见「Lion 与符号更新：signSGD、Lion 与最速下降的范数视角」那一页。Muon 怎样让更新的均方根对齐 AdamW、直接用 AdamW 调好的学习率和 weight decay，见「Muon 与 MuonClip：Newton–Schulz 正交化」那一页。
```

`src/content/topics/optimization/adamw-weight-decay.mdx`，头部的 related（14a 写的），加上 muon：

原文：

```yaml
related: [sgd-momentum-adam, lion-sign-descent]
```

改成：

```yaml
related: [sgd-momentum-adam, lion-sign-descent, muon]
```

`src/content/topics/sft-peft/lora.mdx`，「LoRA 一定要用 Adam 吗？」那个追问的最后一句，后面接一句指向 muon（related 已有 5 个，不加）：

原文：

```markdown
秩 32 的 LoRA-Muon 在多个种子平均的扫描里验证损失低于稠密的基线，摘要里只提到这一个实验。
```

改成：

```markdown
秩 32 的 LoRA-Muon 在多个种子平均的扫描里验证损失低于稠密的基线，摘要里只提到这一个实验。Muon 本身见「Muon 与 MuonClip：Newton–Schulz 正交化」那一页。
```

`src/content/topics/architectures/deltanet-family.mdx`，「几种变体怎么选？」那个追问的最后一句，后面接一句指向 muon（related 不加）：

原文：

```markdown
论文只测了训练吞吐和迭代时间，没有推理速度的基准。
```

改成：

```markdown
论文只测了训练吞吐和迭代时间，没有推理速度的基准。Muon 本身见「Muon 与 MuonClip：Newton–Schulz 正交化」那一页。
```

`tests/e2e/lion-sign-descent.spec.ts`，最后一个测试的名字（14a 写的）：本页不再是模块的最后一页：

原文：

```ts
lora does not, and the module lists the three pages in order', async
```

改成：

```ts
lora does not, and the module lists it third', async
```

`tests/e2e/lion-sign-descent.spec.ts`，本页的 related 加上 muon：

原文：

```ts
expect(related).toEqual(['sgd-momentum-adam', 'adamw-weight-decay']);
```

改成：

```ts
expect(related).toEqual(['sgd-momentum-adam', 'adamw-weight-decay', 'muon']);
```

`tests/e2e/lion-sign-descent.spec.ts`，模块页只核对前三个；首页卡片的数交给最新一页的测试：

原文：

```ts
  expect(ids).toEqual(['sgd-momentum-adam', 'adamw-weight-decay', 'lion-sign-descent']);
  await expect(page.locator('article[data-topic="lion-sign-descent"]')).toContainText('5 道面试题 · 含手撕');
  // 首页的「优化器与训练动态」卡片：3 个知识点、16 道题
  await page.goto('');
  await expect(page.locator('a[data-module="optimization"]')).toContainText('3 个知识点 · 16 题');
```

改成：

```ts
  expect(ids.slice(0, 3)).toEqual(['sgd-momentum-adam', 'adamw-weight-decay', 'lion-sign-descent']);
  await expect(page.locator('article[data-topic="lion-sign-descent"]')).toContainText('5 道面试题 · 含手撕');
```

`tests/e2e/adamw-weight-decay.spec.ts`，本页的 related 加上 muon：

原文：

```ts
expect(related).toEqual(['sgd-momentum-adam', 'lion-sign-descent']);
```

改成：

```ts
expect(related).toEqual(['sgd-momentum-adam', 'lion-sign-descent', 'muon']);
```

`README.md`，「联动高亮」一条里 lion-sign-descent 的 key（14a 写的），后面接 muon 的：

原文：

```markdown
`step`（左边的一步 Δθ 和第三行读数，对 `steepest_step` 的 return）；
```

改成：

```markdown
`step`（左边的一步 Δθ 和第三行读数，对 `steepest_step` 的 return）；muon 的 `norm`（右边底下的短线和第一行读数，对 `muon.py` 里除以 Frobenius 范数的一行）、`poly`（左边当前方法的曲线和第二行读数，对一步的多项式那一行）、`iter`（右边当前方法的曲线和圆点、第三行读数，对循环 k 步的那一行）；
```

`README.md`，手撕代码清单里 lion.py 那一条（14a 写的）的后面、position-encoding 的前面，插一条 muon.py：

原文：

```markdown
、`position-encoding/absolute_position.py`（NumPy，absolute-pos
```

改成：

```markdown
、`optimization/muon.py`（NumPy，muon 的手撕题；Newton–Schulz 正交化和 Muon 的一步，图里的读数用 `figure_readouts` 算。测试核对 `newton_schulz` 和先做奇异值分解、再对每个奇异值用 p(σ) 一样（六种形状，三次和五次，0、1、2、5、6 步），高的矩阵和它的转置走同一串运算，三次走 30 步就是 UVᵀ、五次停在 0.68 到 1.21 之间，图里那个矩阵走 0、1、5、10 步的奇异值，0 步就是除以 Frobenius 范数、ε 是分母的下限、零矩阵不出 NaN；`muon_step` 和把 Newton–Schulz 换成 float64 照抄的 `torch.optim.Muon`（`torch` 2.12.0、2.15.0）走 20 步一样（五组学习率、动量、Nesterov、weight decay 和两种调学习率的办法，三种形状），原样的 `torch.optim.Muon` 在 bfloat16 里算、一步以内差不到 0.08，`torch` 的默认值、它和本文件都不收一维的参数，`original` 和 `match_rms_adamw` 两种调学习率的办法、后者更新的均方根正好是 0.2 倍学习率，动量写成 βM + G 时一步一样、缓冲差 1/(1 − β) 倍，衰减用没调过的学习率、在更新之前，不改调用者的数组，计算题里开销的数，守卫的两侧（报错里的数照 TypeScript 的 `String` 打印），图的孪生函数的守卫和 `src/lib/newton-schulz.ts` 一样，图里每个步数、两种方法的读数和它一样）、`position-encoding/absolute_position.py`（NumPy，absolute-pos
```

- [ ] **Step 10: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/muon.spec.ts tests/e2e/lion-sign-descent.spec.ts tests/e2e/adamw-weight-decay.spec.ts tests/e2e/lora.spec.ts tests/e2e/deltanet-family.spec.ts`
Expected：`132 page(s) built`；`64 passed`，0 failed。

E2E 也要抓得住典型的错误。每次只做一处修改，`npm run build` 后跑 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/muon.spec.ts`，看到失败后恢复（先 `cp` 到 `.superpowers/sdd/14b-logs/bak/`，看完 `cp` 回来，再 `cmp`）；最后一条改完恢复以后再 `npm run build` 一次：

- `<NewtonSchulzPlot method={m} k={k} />` 改成 `<NewtonSchulzPlot method={1 - m} k={k} />`（`src/components/viz/NewtonSchulzExplorer.tsx`，图里的方法和开关相反）：`2 failed`
- `initial: NS_INIT.k, format` 改成 `initial: NS_INIT.k + 1, format`（`src/components/viz/NewtonSchulzExplorer.tsx`，步数从 6 起）：`4 failed`
- `format: (v: number) => NS_METHODS[v] },` 改成 `format: (v: number) => NS_METHODS[1 - v] },`（`src/components/viz/NewtonSchulzExplorer.tsx`，开关的两个取值写反）：`2 failed`
- `label: '步数 k', min` 改成 `label: '步数', min`（`src/components/viz/NewtonSchulzExplorer.tsx`，滑块的名字改了）：`4 failed`
- `.viz-svg [data-hl-on] .nsx__curve, .viz-svg [data-hl-on] .nsx__rug { stroke: var(--link-hl);` 改成 `.viz-svg [data-hl-on] .nsx__curve, .viz-svg [data-hl-on] .nsx__rug { stroke: var(--accent);`（`src/styles/viz.css`，点亮时曲线和短线不换色）：`2 failed`
- `.viz-svg .nsx__hitline, .viz-svg [data-hl-on] .nsx__hitline { fill: none; stroke: transparent; stroke-width: 12px; pointer-events: stroke; }` 改成 `.viz-svg .nsx__hitline, .viz-svg [data-hl-on] .nsx__hitline { fill: none; stroke: transparent; stroke-width: 12px; pointer-events: none; }`（`src/styles/viz.css`，透明的粗线不接指针）：`4 failed`
- `.nsx__row-read[data-hl-on] { background:` 改成 `.nsx__row-read[data-hl-off] { background:`（`src/styles/viz.css`，读数行点亮时没有底色）：`2 failed`
- `.viz-svg [data-hl-on] .nsx__dot { fill: var(--link-hl);` 改成 `.viz-svg [data-hl-on] .nsx__dot { fill: var(--accent);`（`src/styles/viz.css`，点亮时圆点不换色）：`2 failed`
- `html[data-hl-active]:not(:has(.nsx__iter[data-hl-on])) .viz-svg .nsx__pair--dot { opacity: 0.25; }` 改成 ``（`src/styles/viz.css`，「奇异值」一对不变淡）：`4 failed`
- `html[data-hl-active]:not(:has(.nsx__poly[data-hl-on], .nsx__iter[data-hl-on])) .viz-svg .nsx__pair--cur` 改成 `html[data-hl-active]:not(:has(.nsx__poly[data-hl-on])) .viz-svg .nsx__pair--cur`（`src/styles/viz.css`，点亮右边一组时「当前方法」一对也变淡）：`4 failed`
- `.nsx__curve--other { stroke: var(--viz-muted); stroke-dasharray: 4 3; }` 改成 `.nsx__curve--other { stroke: var(--viz-muted); }`（`src/styles/viz.css`，另一个方法画成实线）：`2 failed`
- `.nsx__exact { stroke: var(--text);` 改成 `.nsx__exact { stroke: var(--viz-muted);`（`src/styles/viz.css`，精确的点线和另一个方法一样的颜色）：`2 failed`
- `.nsx__rug { stroke: var(--text);` 改成 `.nsx__rug { stroke: var(--accent);`（`src/styles/viz.css`，短线和曲线一样的颜色）：`2 failed`
- `.nsx__note { margin: 6px 0 0;` 改成 `.viz-explorable:has(.nsx) .viz-slider { grid-template-columns: auto minmax(100px, 1fr) 0.8em; } .nsx__note { margin: 6px 0 0;`（`src/styles/viz.css`，取值列太窄：「10」伸出格子）：`1 failed`
- `.nsx__note { margin: 6px 0 0;` 改成 `.viz-explorable:has(.nsx) .viz-slider { grid-template-columns: auto minmax(100px, 1fr) 1.4em; } .nsx__note { margin: 6px 0 0;`（`src/styles/viz.css`，取值列太窄：「五次」折成两行）：`1 failed`
- `  # @hl:poly` 改成 ``（`solutions/optimization/muon.py`，多项式那一行没有 key）：`4 failed`
- `  # @hl:norm` 改成 `  # @hl:iter`（`solutions/optimization/muon.py`，归一化那一行挂了循环的 key）：`2 failed`
- `  LEGEND_Y: 189,` 改成 `  LEGEND_Y: 180,`（`src/lib/newton-schulz.ts`，图例压住横轴的名字）：`2 failed`
- `走 5 步以后最小 0.37、最大 1.16，离 1 最远 0.63` 改成 `走 5 步以后最小 0.37、最大 1.17，离 1 最远 0.63`（`src/content/topics/optimization/muon.mdx`，对比题的读数写错）：`2 failed`
- `$0.2\times64 = 12.8$` 改成 `$0.2\times64 = 12.6$`（`src/content/topics/optimization/muon.mdx`，计算题的数写错）：`2 failed`
- `{ value: "0.2", label:` 改成 `{ value: "0.3", label:`（`src/content/topics/optimization/muon.mdx`，速览的数写错）：`2 failed`
- `Newton–Schulz 迭代只做矩阵乘，` 改成 `Newton–Schulz 迭代只做矩阵乘（2608.26288），`（`src/content/topics/optimization/muon.mdx`，2026 年 6 月以后的论文进了正文）：`2 failed`
- `按奇异值而不是按坐标把更新拉平的 Muon，见` 改成 `按奇异值把更新拉平的 Muon，见`（`src/content/topics/optimization/lion-sign-descent.mdx`，lion-sign-descent 的指针句改了）：`2 failed`
- `Muon 怎样让更新的均方根对齐 AdamW、直接用` 改成 `Muon 怎样直接用`（`src/content/topics/optimization/adamw-weight-decay.mdx`，adamw-weight-decay 的指针句改了）：`2 failed`
- `Muon 本身见「Muon 与 MuonClip：Newton–Schulz 正交化」那一页。` 改成 ``（`src/content/topics/sft-peft/lora.mdx`，lora 的指针句没加）：`2 failed`
- `<NewtonSchulzExplorer client:visible />` 改成 `<NewtonSchulzExplorer />`（`src/content/topics/optimization/muon.mdx`，图不水合）：`8 failed`

前四条是滑块：图里的方法和开关反了（读数和 `data-method` 抓得住）、步数从 6 起（初值的 `aria-valuetext` 抓得住）、开关的两个取值写反、滑块的名字改了。接着是 Task 1 的样式（点亮时的 `--link-hl`、透明粗线接指针、读数行的底色、圆点点亮时变色、图例的四对按点亮的那组变淡、另一个方法的虚线、精确的点线和短线描 `--text`），只有真的用指针点亮、在两种主题下查计算样式才抓得住；两条取值列太窄的改法（「10」伸出格子、「五次」折成两行）只在桌面上失败，390 下取值单独占一行、宽度跟着字走。然后是本页的解法挂的 key、图例压住横轴的名字（Task 1 的单元测试也抓得住，这里是确认 E2E 也查出来）、对比题和计算题里的数、速览的数、2026 年 6 月以后的论文进了正文、三页指过来的句子和图的水合。规划时第一次批量跑「点亮时曲线和短线不换色」一条得到 0 failed，单独重跑和手工改都是 2 failed（主题测试在两个项目各失败一次），表里记的是重跑的数；实施时这一条如果是 0，先 `npm run build` 再跑一次。去掉 lion-sign-descent 或 adamw-weight-decay 的 `related` 里的本页不用试，`related` 不是双向的话构建就失败。

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  146 passed (146)`、`Tests  1443 passed (1443)`（和 Task 1 一样）；pytest `1261 passed`（多了 `test_muon.py` 的 30 个）；`132 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（没有这个 venv 就跳过）
Expected：`1261 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1798 passed`、`12 skipped`（本页的 spec 6 个 × 2 个项目，`samples.spec.ts` 按知识点数多 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 196、对比 113、计算 103、开放 114、手撕 87，共 613 题（多了本页的 6 道）。

Run: `python3 -c 'import re;s=open("dist/index.html",encoding="utf-8").read();t=re.sub(r"<[^>]+>"," ",s);t=re.sub(r"\s+"," ",t);[print(m) for m in re.findall(r"(优化器与训练动态|位置编码|手撕代码) (\d+ 个知识点 · \d+ 题|待补充)",t)]'`
Expected：`('优化器与训练动态', '4 个知识点 · 22 题')`、`('位置编码', '7 个知识点 · 40 题')`、`('手撕代码', '107 个知识点 · 92 题')`。

Run: `command grep -n "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少\|乘以\|单作者\|省.*倍\|慢.*倍" src/content/topics/optimization/muon.mdx solutions/optimization/muon.py solutions/optimization/test_muon.py tests/e2e/muon.spec.ts`
Expected：没有输出。

Run: `command grep -n '@step:[0-9]* .*：' solutions/optimization/muon.py`
Expected：没有输出。

本页按 id 引用的论文都在 `papers` 里，`papers` 里的每一篇正文都引到了，2026 年 6 月以后的 id 只出现在答案里：

```bash
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))))' src/content/topics/optimization/muon.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' src/content/topics/optimization/muon.mdx
```

Expected：`muon.mdx [] []`，第二行 `[]`。

每句话最多一个全角冒号：

Run: `python3 .superpowers/sdd/10c-logs/colons.py src/content/topics/optimization/muon.mdx src/content/topics/optimization/lion-sign-descent.mdx src/content/topics/optimization/adamw-weight-decay.mdx src/content/topics/sft-peft/lora.mdx`
Expected：没有输出（加的四句各引了一个带冒号的标题，句子里没有别的全角冒号；deltanet-family 不在这里查，它「直觉」里有一句开始前就有两个冒号，本任务不改那一句）。

- [ ] **Step 12: 量公式、代码块和图**

起预览：`npx astro preview --port 4399 --host 127.0.0.1`（用 `lsof -nP -t -iTCP:4399 -sTCP:LISTEN` 找到监听的 PID，`ps -o command= -p <PID>` 确认是本仓库的 `astro preview`）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs optimization/muon/ optimization/lion-sign-descent/ optimization/adamw-weight-decay/ sft-peft/lora/ architectures/deltanet-family/; done`
Expected：两种配色一样。本页 `tables=[] displays=3 cut=0 minDisplaySlack=438 pageOverflow=0`，390 下 `pageOverflow=0 scrollingDisplays=0`；lion-sign-descent（`displays=3 cut=0 minDisplaySlack=435`）、adamw-weight-decay（`displays=4 cut=0 minDisplaySlack=473`）、lora（`displays=5 cut=0 minDisplaySlack=527`）、deltanet-family（`tables=[{"cw":760,"nat":646,"slack":114}] displays=7 cut=0 minDisplaySlack=423`）和开始前一样，390 下都是 `pageOverflow=0 scrollingDisplays=0`（加的句子里没有式子）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs optimization/muon/ optimization/lion-sign-descent/ optimization/adamw-weight-decay/ optimization/`
Expected：1280 下四页都是 `scrollingPre=[] scrollingAc=[]`。390 下本页的 AnnotatedCode 在自己的框里多出 143px、手撕题答案里的代码块多出 167px，lion-sign-descent（317、213px）和 adamw-weight-decay（309、193px）也和以前一样，不算问题（D62）；模块页是 `scrollingPre=[] scrollingAc=[]`。

Run: `ORIGIN=http://127.0.0.1:4399/ ALL=1 node .superpowers/sdd/14b-logs/scripts/slack390all.mjs optimization/muon/`
Expected：`displays=3 min390=28`，三个式子的余量是 122、28、75px（最窄的是谱范数下最速下降的三行），没有 `LOW` 行。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/14b-logs/scripts/svgfit.mjs figure.viz-explorable optimization/muon/`
Expected：`[1280] optimization/muon/ texts=20 pageOverflow=0 svgWidth=704` 和 `[390] optimization/muon/ texts=20 pageOverflow=0 svgWidth=294`，下面没有别的行（别的方法和步数下有没有字出框、压住，由 spec 的第五个测试查）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/14b-logs/scripts/sliderw.mjs optimization/muon/`
Expected：「方法」「步数 k」390 下都是 320px、480 下 410px、600 下 256px；601 下 423、412px，700 下 522、511px；800、900、1280、1600 下 248、237px；1024 下 236、225px。两条的名字高度都是 23px（一行）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/14b-logs/scripts/valw.mjs optimization/muon/`
Expected：两个滑块在两端的取值都在格子里、只占一行：「三次」「五次」27.2px，「0」8.2px，「10」16.4px；601 和 1280 下取值列 61px（默认的 4.5em），390 下取值列跟着字走（27、27、8、16px），每一项都是 `over=0 lines=1.7`。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/14b-logs/scripts/acwide.mjs optimization/muon/`
Expected：一个代码框，`"cw": 758`、`"sw": 758`（不滚动），`"wide": []`。

量完按 PID 停掉预览，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 人工看一遍**

1280 和 390、亮色和暗色各看一遍：左边是一步的多项式，默认五次的实线从原点很陡地升起、在 $\sigma \approx 0.55$ 处冲过 1 的点线、在 1 处落回 0.70，三次的虚线平稳地到 1；右边对数横轴上，底下 16 条短线从 $7.8\times10^{-4}$ 排到 0.78，五次走 5 步的曲线在 $10^{-3}$ 附近升起，16 个圆点从 0.37 到 1.16。拖到 7 步以后，右边的曲线和圆点不再变；切到三次，曲线贴着 1 的点线只在右边那一段，左边的圆点还贴着底。指着代码里挂了 key 的三行，图里对应的短线、左边的曲线、右边的曲线和圆点和读数亮起来；指着它们，对应的代码亮；点亮 `norm` 时图例四对都变淡，点亮 `poly` 时只有「当前方法」不变淡，点亮 `iter` 时「当前方法」「奇异值」不变淡。390 下两个滑块各占一行，名字和取值都只占一行，图例不压住横轴的名字，读数不出框。「推导」一节的式子在 390 下不滚动。

- [ ] **Step 14: 提交**

```bash
git add solutions/optimization/muon.py solutions/optimization/test_muon.py src/content/topics/optimization/muon.mdx tests/e2e/muon.spec.ts src/content/topics/optimization/lion-sign-descent.mdx src/content/topics/optimization/adamw-weight-decay.mdx src/content/topics/sft-peft/lora.mdx src/content/topics/architectures/deltanet-family.mdx tests/e2e/lion-sign-descent.spec.ts tests/e2e/adamw-weight-decay.spec.ts README.md
git commit -m "feat: muon topic, the fourth page of the optimization module, with Muon as torch 2.12.0 and 2.15.0's torch.optim.Muon writes it (the buffer as an exponential average of the gradient by lerp, Nesterov as one more interpolation with the gradient, five quintic Newton-Schulz steps (3.4445, -4.7750, 2.0315) after dividing by max(Frobenius norm, 1e-7) with tall matrices transposed, the decay multiplied by the plain learning rate before the update, the update by the shape-adjusted one: 'original' sqrt(max(1, d_out/d_in)) and 'match_rms_adamw' 0.2 sqrt(max(d_out, d_in)), 2.15.0's 'spectral_unclamped' named only, defaults 1e-3, 0.1, 0.95, the momentum written beta and the shape d_out x d_in as on lora; 2502.16982 v1's and torch's docstring's sum form of the momentum differing by a constant factor that the normalisation removes), steepest descent under the spectral norm (2409.20325 v2's propositions 1 and 5 and table 1: UV^T with the nuclear norm as the dual, the sharpness renamed h, Shampoo without accumulation giving UV^T), the Newton-Schulz iteration (only the singular values move, the cubic converging with p'(0) = 1.5, the quintic's p'(0) = 3.4445 and p(1) = 0.701 stalling between about 0.68 and 1.20, the blog's [0.7, 1.3] and 5-step choice, 2505.16932 v5's section 1.2 and its GPT-2-Large losses 3.340 against 3.398 and 2.913 against 2.921), the overhead 5d/B (0.51% at d = 4096 and 4e6 tokens, 4.1% at 5e5, the blog's bound 0.7% and 0.5%), the update RMS 1/sqrt(max(d_out, d_in)) of 2502.16982 v1's lemma 1 and its 0.2 (12.8x at 4096, about 52% of the compute in figure 1a, 2509.02046 v3's 1.4x to 1.1x from 0.1B to 1.2B), which parameters take Muon (the blog, torch 2.12.0 and 2.15.0's docs, 2502.16982 v1 section 2.2, torch rejecting non-2-D parameters), Kimi K2's MuonClip (2507.20534 v2 section 2.1 and algorithm 1: per-head QK-Clip after the optimizer step with tau = 100, the shared rotary key left alone, the hypothesis in appendix E, 15.5T tokens without loss spikes), post-training (section 3.1, 2605.19282's abstract), and four 2026 papers only in answers (2606.21514, 2608.26288, 2609.11655, 2610.30280); NewtonSchulzExplorer in the figure section with a warning that it is a sixteen-value float64 toy, the figure-anchored compare question (0.37, 1.16 and 0.63 at the quintic's 5 steps; 0.68, 1.13 and 0.32 from 7 to 10; the cubic's 5.9e-3, 1.00 and 0.99 at 5 and 0.045 and 0.96 at 10; 7.8e-4 and 1.00 at 0; 2.7e-3 and 1.2e-3 at 1), and a NumPy solution newton_schulz and muon_step tested against the SVD with p applied to every singular value (six shapes, both polynomials, 0, 1, 2, 5 and 6 steps), the transpose, the cubic reaching UV^T in 30 steps, the figure's matrix, the Frobenius normalisation and where eps goes, torch.optim.Muon on torch 2.12.0 and 2.15.0 for 20 steps with its Newton-Schulz replaced by a float64 transcription (five settings, three shapes), the unchanged bfloat16 torch.optim.Muon for one step, torch's defaults and 1-D rejection, both learning-rate adjustments and the 0.2 lr update RMS, the sum form, the decay's order, no in-place changes, the calc answer's numbers, the guards on both sides with TypeScript's number printing and the figure twins equal to src/lib/newton-schulz.ts (64 mutations killed on both Pythons), and E2E whose theme test points for real at the two curves and the rug in both themes, checks the legend pairs dimming by group and every slider value inside its column at both ends (26 E2E mutations killed); lion-sign-descent's and adamw-weight-decay's intuitions point here and list it as related, lora's and deltanet-family's follow-ups point here one way, the module page lists four pages and the home tile reads 4 topics and 22 questions, README lists the keys and the solution (Vitest 146 files / 1443, pytest 1261, 132 pages)"
```

---

### Task 3: shampoo-soap 知识点（Compare 表），优化器模块的第五页；muon、lion-sign-descent 指过来

**推荐模型：** standard（解法、测试、页面、spec 照抄；muon 两处、lion-sign-descent 两处、两个已有 spec 共三处、README 一处各按原文替换）

**Files:**
- Create: `solutions/optimization/shampoo.py`、`solutions/optimization/test_shampoo.py`、`src/content/topics/optimization/shampoo-soap.mdx`、`tests/e2e/shampoo-soap.spec.ts`
- Modify: `src/content/topics/optimization/muon.mdx`（「直觉」第三段讲 Lion 的那一句之后、`related`）、`src/content/topics/optimization/lion-sign-descent.mdx`（「直觉」第三段的末尾、`related`）、`tests/e2e/muon.spec.ts`（`related` 的断言，去掉首页卡片的断言）、`tests/e2e/lion-sign-descent.spec.ts`（`related` 的断言）、`README.md`（解法清单）

**Interfaces:**
- Consumes：Task 2 的 muon 页（「直觉」第三段讲 Lion 的那一句、`related`）和 `muon.spec.ts` 的最后一个测试；Task 2 改过的 lion-sign-descent（「直觉」第三段末尾指向 muon 的那一句、`related`）和 `lion-sign-descent.spec.ts` 的 `related` 断言；14a 的 `lion.py` 的 `_num`（本任务的文件里抄一份，不 import）；README 解法清单里 Task 2 加的 `optimization/muon.py` 那一条后面的锚点（见「依赖已有页面的原文」）。
- Produces：
  - `solutions/optimization/shampoo.py`（NumPy，可选，本页没有手撕题；测试用 CPU 上的 `torch` 核对 Adafactor）：region 里的 `mat_power(A, p)`、`shampoo_step(W, G, L, R, lr)`（返回新的 `W, L, R`）、`adafactor_step(W, G, r, c, t, lr=1e-2, eps1=1e-30, eps2=1e-3, d=1.0)`（返回新的 `W, r, c`）、`soap_step(W, G, M, V, QL, QR, lr, beta1, beta2, eps)`（返回新的 `W, M, V`），都不改调用者的数组；region 外的 `_num`、`_rms`、守卫 `_check_matrix`、`_check_shape`、`_check_lr`、`_check_spd`、`_check_adafactor`、`_check_soap`，`soap_factors(L, R, G, beta2)`、`eigenbasis(A)`、`STATE`、`state_floats(method, m, n, block=None)`。没有挂 key（本页没有 Explorable）。
  - 页面 `optimization/shampoo-soap`：标题「Shampoo 与 Adafactor：Kronecker 预条件与分解的二阶矩」，`order: 5`，5 道题 `shampoo-kron`（概念）、`shampoo-soap`（概念）、`shampoo-calc`（计算）、`shampoo-compare`（对比）、`shampoo-scale`（开放）；`related: [muon, lion-sign-descent]`（Task 5 在中间加 optimizer-memory）。
  - muon 的 `related` 在两页之间加本页（`[lion-sign-descent, shampoo-soap, adamw-weight-decay]`），lion-sign-descent 的 `related` 末尾加本页（共 4 个），两页的「直觉」各加一句指向本页。`muon.spec.ts` 的首页卡片断言交给本页的 spec，`related` 跟着改；`lion-sign-descent.spec.ts` 的 `related` 跟着改。README 的解法清单在 `optimization/muon.py` 那一条后面多了 `optimization/shampoo.py` 一条。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/optimization/test_shampoo.py`：

```python
import math

import numpy as np
import pytest
import torch

from shampoo import STATE, adafactor_step, eigenbasis, mat_power, shampoo_step, soap_factors, soap_step, state_floats


def _spd(n, seed):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, n + 3))
    return X @ X.T / n + 0.1 * np.eye(n)


def _orth(n, seed):
    Q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((n, n)))
    return Q


def test_mat_power_raises_each_eigenvalue():
    A = _spd(5, 0)
    # 特征分解再乘回来，容差 10⁻¹²，实测 1.3 × 10⁻¹⁵
    np.testing.assert_allclose(mat_power(A, 1), A, rtol=0, atol=1e-12)
    np.testing.assert_allclose(mat_power(A, 0.5) @ mat_power(A, 0.5), A, rtol=0, atol=1e-12)
    # 四个 −1/4 次幂乘起来是逆：(A^(−1/4))⁴ A = I；容差 10⁻¹²，实测 2.6 × 10⁻¹⁵
    P = mat_power(A, -0.25)
    np.testing.assert_allclose(P @ P @ P @ P @ A, np.eye(5), rtol=0, atol=1e-12)
    for bad, msg in ((np.ones((2, 3)), 'expected a symmetric square matrix'), (np.array([[1.0, 2.0], [0.0, 1.0]]), 'expected a symmetric square matrix'), (np.diag([1.0, 0.0]), 'a negative power needs a positive definite matrix'), (np.diag([1.0, -1e-9]), 'a negative power needs a positive definite matrix')):
        with pytest.raises(ValueError, match=f'^{msg}'):
            mat_power(bad, -0.25)
    mat_power(np.diag([1.0, 1e-9]), -0.25)


def _svd_power(A, p):
    """1802.09568 §5 的做法：做奇异值分解，再对奇异值取幂（对称正定矩阵的奇异值就是特征值）"""
    U, s, Vt = np.linalg.svd(A)
    return (U * s ** p) @ Vt


def test_shampoo_matches_algorithm_1():
    # 1802.09568 v2 算法 1：L₀ = εI、R₀ = εI，Lₜ = Lₜ₋₁ + GGᵀ，Rₜ = Rₜ₋₁ + GᵀG，W ← W − η L^(−1/4) G R^(−1/4)；照抄一份，矩阵的幂按 §5 用奇异值分解算
    for shape in ((4, 6), (6, 4), (5, 5)):
        rng = np.random.default_rng(1)
        m, n = shape
        W = rng.standard_normal(shape)
        L, R = 1e-4 * np.eye(m), 1e-4 * np.eye(n)
        Wt, Lt, Rt = W.copy(), L.copy(), R.copy()
        for _ in range(20):
            G = rng.standard_normal(shape)
            W, L, R = shampoo_step(W, G, L, R, 0.1)
            Lt, Rt = Lt + G @ G.T, Rt + G.T @ G
            Wt = Wt - 0.1 * _svd_power(Lt, -0.25) @ G @ _svd_power(Rt, -0.25)
            # 特征分解和奇异值分解在末位不同，20 步累计在 10⁻¹⁵ 量级；容差 10⁻¹²，实测 7.8 × 10⁻¹⁶
            np.testing.assert_allclose(W, Wt, rtol=0, atol=1e-12)
            np.testing.assert_array_equal(L, Lt)
            np.testing.assert_array_equal(R, Rt)


def test_shampoo_is_a_kronecker_factored_preconditioner():
    # 按行展开时 vec(L^(−1/4) G R^(−1/4)) = (L^(−1/4) ⊗ R^(−1/4)) vec(G)，而 L^(−1/4) ⊗ R^(−1/4) = (L ⊗ R)^(−1/4)：
    # mn × mn 的预条件矩阵只存两个小的因子，m² + n² 个数
    L, R = _spd(3, 2), _spd(4, 3)
    G = np.random.default_rng(4).standard_normal((3, 4))
    W, _, _ = shampoo_step(np.zeros((3, 4)), G, L - G @ G.T, R - G.T @ G, 1.0)
    big = mat_power(np.kron(L, R), -0.25)
    # 12 × 12 的特征分解和两个小的分解的乘积，舍入在 10⁻¹⁵ 量级；容差 10⁻¹²，两行实测 1.1 × 10⁻¹⁵ 和 3.1 × 10⁻¹⁵
    np.testing.assert_allclose(big, np.kron(mat_power(L, -0.25), mat_power(R, -0.25)), rtol=0, atol=1e-12)
    np.testing.assert_allclose(-W.ravel(), big @ G.ravel(), rtol=0, atol=1e-12)
    assert state_floats('Shampoo', 3, 4) == 3 * 3 + 4 * 4 and (3 * 4) ** 2 == 144


def test_shampoo_without_accumulation_is_the_muon_direction():
    # 2409.20325 v2：只用这一步的梯度（L = GGᵀ、R = GᵀG）时 (GGᵀ)^(−1/4) G (GᵀG)^(−1/4) = UVᵀ，就是 Muon 精确的方向
    rng = np.random.default_rng(5)
    G = rng.standard_normal((5, 5))
    W, _, _ = shampoo_step(np.zeros((5, 5)), G, np.zeros((5, 5)), np.zeros((5, 5)), 1.0)
    U, _, Vt = np.linalg.svd(G)
    # 两次 −1/4 次幂各带一点舍入；容差 10⁻¹²，实测 1.7 × 10⁻¹⁵
    np.testing.assert_allclose(-W, U @ Vt, rtol=0, atol=1e-12)


def test_shampoo_without_accumulation_on_a_wide_matrix():
    # 长方形的 G 总有一边的 Gram 矩阵不满秩，ε = 0 时它的 −1/4 次幂不存在。L₀ = εI、R₀ = εI 时一步是
    # U diag(σ/√(σ² + ε)) Vᵀ（约化的奇异值分解），ε → 0 时才是 UVᵀ
    G = np.random.default_rng(14).standard_normal((3, 5))
    U, s, Vt = np.linalg.svd(G, full_matrices=False)
    for eps in (1e-1, 1e-4, 1e-8):
        W, _, _ = shampoo_step(np.zeros((3, 5)), G, eps * np.eye(3), eps * np.eye(5), 1.0)
        # R 的两个特征值是 ε，ε^(−1/4) 放大零空间里的舍入；容差 10⁻¹²，三个 ε 实测 8.6 × 10⁻¹⁶、7.0 × 10⁻¹⁵、4.3 × 10⁻¹⁴
        np.testing.assert_allclose(-W, (U * (s / np.sqrt(s * s + eps))) @ Vt, rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match=r'^a negative power needs a positive definite matrix$'):
        shampoo_step(np.zeros((3, 5)), G, np.zeros((3, 3)), np.zeros((5, 5)), 1.0)


def test_shampoo_does_not_change_its_inputs_and_its_guards():
    rng = np.random.default_rng(6)
    W, G = rng.standard_normal((3, 4)), rng.standard_normal((3, 4))
    L, R = np.eye(3), np.eye(4)
    keep = [x.copy() for x in (W, G, L, R)]
    shampoo_step(W, G, L, R, 0.1)
    for x, y in zip((W, G, L, R), keep):
        assert np.array_equal(x, y)
    with pytest.raises(ValueError, match=r'^L must have shape \(3, 3\), got \(4, 4\)$'):
        shampoo_step(W, G, R, R, 0.1)
    with pytest.raises(ValueError, match=r'^R must have shape \(4, 4\), got \(3, 3\)$'):
        shampoo_step(W, G, L, L, 0.1)
    with pytest.raises(ValueError, match=r'^W must have shape \(3, 4\), got \(4, 3\)$'):
        shampoo_step(W.T, G, L, R, 0.1)
    with pytest.raises(ValueError, match=r'^expected a finite 2-D matrix, got shape \(4,\)$'):
        shampoo_step(W, np.ones(4), L, R, 0.1)
    with pytest.raises(ValueError, match=r'^expected a finite 2-D matrix, got shape \(3, 4\)$'):
        shampoo_step(W, G * np.nan, L, R, 0.1)
    for bad in (0, -0.1, float('inf'), True, np.True_):
        with pytest.raises(ValueError, match=r'^the learning rate must be a positive finite number, got '):
            shampoo_step(W, G, L, R, bad)


def test_adafactor_matches_torch_in_float64():
    # torch.optim.Adafactor（2.12.0、2.15.0 的更新一样）：β̂₂ = 1 − t^(−0.8)，行、列存 g² 的均值，V̂ = r c / mean(r)，
    # U = G / max(√V̂, ε₁)，α = max(ε₂, RMS(W)) · min(lr, 1/√t)，更新的均方根超过 d 时缩回 d。ε₁ 默认是这个 dtype 的 eps
    eps1 = float(torch.finfo(torch.float64).eps)
    for shape in ((6, 4), (4, 6), (5, 5)):
        for kw in ({}, {'lr': 3e-3}, {'lr': 0.5, 'd': 2.0}, {'eps': (None, 1e-2)}):
            rng = np.random.default_rng(7)
            W0 = 0.3 * rng.standard_normal(shape)
            p = torch.nn.Parameter(torch.tensor(W0, dtype=torch.float64))
            opt = torch.optim.Adafactor([p], **kw)
            ours = {'lr': kw.get('lr', 1e-2), 'eps1': eps1, 'eps2': kw.get('eps', (None, 1e-3))[1], 'd': kw.get('d', 1.0)}
            W, r, c = W0, np.zeros((shape[0], 1)), np.zeros((1, shape[1]))
            for t in range(1, 21):
                g = rng.standard_normal(shape)
                p.grad = torch.tensor(g, dtype=torch.float64)
                opt.step()
                W, r, c = adafactor_step(W, g, r, c, t, **ours)
                st = opt.state[p]
                # torch 的 lerp 和范数、本文件的均值在末位不同，20 步累计在 10⁻¹⁵ 量级；容差 10⁻¹²，权重实测最大 1.3 × 10⁻¹⁵、行列 4.4 × 10⁻¹⁶（两个版本一样）
                np.testing.assert_allclose(W, p.detach().numpy(), rtol=0, atol=1e-12)
                np.testing.assert_allclose(r, st['row_var'].numpy(), rtol=0, atol=1e-12)
                np.testing.assert_allclose(c, st['col_var'].numpy(), rtol=0, atol=1e-12)
            # 没有一阶矩：状态里只有步数和行、列
            assert sorted(st) == ['col_var', 'row_var', 'step']


def test_adafactor_defaults_and_what_it_stores():
    d = torch.optim.Adafactor([torch.nn.Parameter(torch.zeros(2, 3))]).defaults
    assert (d['lr'], d['beta2_decay'], d['eps'], d['d'], d['weight_decay']) == (1e-2, -0.8, (None, 1e-3), 1.0, 0.0)
    # 1804.04235 的算法 6：ε₁ = 10⁻³⁰、ε₂ = 10⁻³、d = 1、ρₜ = min(10⁻², 1/√t)，本文件的默认值照它
    W, r, c = adafactor_step(np.ones((2, 3)), np.ones((2, 3)), np.zeros((2, 1)), np.zeros((1, 3)), 4)
    W2, _, _ = adafactor_step(np.ones((2, 3)), np.ones((2, 3)), np.zeros((2, 1)), np.zeros((1, 3)), 4, 1e-2, 1e-30, 1e-3, 1.0)
    assert np.array_equal(W, W2)
    # m × n 的矩阵只存 m + n 个数
    assert r.shape == (2, 1) and c.shape == (1, 3) and state_floats('Adafactor', 2, 3) == 5


def test_a_rank_one_second_moment_is_recovered_exactly():
    # 1804.04235 §3：V 本身是秩 1 时行和、列和就能把它还原。第 1 步 β̂₂ = 0，r、c 就是 g² 的行、列均值；
    # G = a bᵀ 时 V̂ = G²，U = sign(G)，均方根正好是 1，不裁剪
    a, b = np.array([1.0, -2.0, 0.5]), np.array([0.3, 1.0, -4.0, 2.0])
    G = np.outer(a, b)
    W0 = np.full((3, 4), 2.0)
    W, r, c = adafactor_step(W0, G, np.zeros((3, 1)), np.zeros((1, 4)), 1)
    # 第 1 步就是均值本身；容差 10⁻¹⁵，实测 0
    np.testing.assert_allclose(r, (G * G).mean(axis=1, keepdims=True), rtol=0, atol=1e-15)
    np.testing.assert_allclose(c, (G * G).mean(axis=0, keepdims=True), rtol=0, atol=1e-15)
    # α = max(ε₂, RMS(W)) · min(lr, 1) = 2 × 10⁻²；容差 10⁻¹⁵，实测 0
    np.testing.assert_allclose(W, W0 - 2e-2 * np.sign(G), rtol=0, atol=1e-15)
    # 存均值和存和（论文的写法 R Cᵀ / 1ᵀR）是同一个估计；乘除的次序不同，容差 10⁻¹²，两行实测都是 0
    R, C = (G * G).sum(axis=1, keepdims=True), (G * G).sum(axis=0, keepdims=True)
    np.testing.assert_allclose(R @ C / R.sum(), r @ c / r.mean(), rtol=0, atol=1e-12)
    np.testing.assert_allclose(r @ c / r.mean(), G * G, rtol=0, atol=1e-12)


def test_relative_step_size_and_update_clipping():
    G = np.array([[1.0, -1.0], [3.0, 0.5]])
    # 权重是 0 时步长是 ε₂ · min(lr, 1/√t)：第 4 步 10⁻³ × 10⁻²（零初始化的参数也能离开 0）
    W, _, _ = adafactor_step(np.zeros((2, 2)), G, np.zeros((2, 1)), np.zeros((1, 2)), 4)
    U = G / np.sqrt(_v(G, 4))
    # 这个 G 的 U 均方根大于 1，裁剪到 1（d = 1）；容差 10⁻¹⁵，实测 0
    assert math.sqrt(np.mean(U * U)) > 1
    np.testing.assert_allclose(W, -1e-5 * U / math.sqrt(np.mean(U * U)), rtol=0, atol=1e-15)
    # 1/√t 比 lr 小时用 1/√t：t = 10⁶、lr = 0.5 时是 10⁻³
    W2, _, _ = adafactor_step(np.ones((2, 2)), G, np.zeros((2, 1)), np.zeros((1, 2)), 10**6, lr=0.5)
    W3, _, _ = adafactor_step(np.ones((2, 2)), G, np.zeros((2, 1)), np.zeros((1, 2)), 10**6, lr=1e-3)
    # 同样的运算；容差 10⁻¹⁵，实测 0
    np.testing.assert_allclose(W2, W3, rtol=0, atol=1e-15)


def _v(G, t):
    """从 0 开始的第 1 步以后，行、列的均值各乘 t^(−0.8)"""
    w = t ** -0.8
    r, c = w * (G * G).mean(axis=1, keepdims=True), w * (G * G).mean(axis=0, keepdims=True)
    return r @ c / r.mean()


def test_adafactor_guards_and_inputs():
    W, G, r, c = np.ones((2, 3)), np.ones((2, 3)), np.zeros((2, 1)), np.zeros((1, 3))
    keep = [x.copy() for x in (W, G, r, c)]
    adafactor_step(W, G, r, c, 1)
    for x, y in zip((W, G, r, c), keep):
        assert np.array_equal(x, y)
    with pytest.raises(ValueError, match=r'^r must have shape \(2, 1\), got \(1, 3\)$'):
        adafactor_step(W, G, c, c, 1)
    with pytest.raises(ValueError, match=r'^c must have shape \(1, 3\), got \(2, 1\)$'):
        adafactor_step(W, G, r, r, 1)
    for bad in (0, 1.5, True, np.True_):
        with pytest.raises(ValueError, match=r'^the step count starts at 1, got '):
            adafactor_step(W, G, r, c, bad)
    for bad in (0, -1e-30, float('inf')):
        with pytest.raises(ValueError, match=r'^eps1 must be a positive finite number, got '):
            adafactor_step(W, G, r, c, 1, eps1=bad)
        with pytest.raises(ValueError, match=r'^eps2 must be a positive finite number, got '):
            adafactor_step(W, G, r, c, 1, eps2=bad)
    for bad in (0.999, float('inf')):
        with pytest.raises(ValueError, match=r'^the clipping threshold d must be a finite number >= 1, got '):
            adafactor_step(W, G, r, c, 1, d=bad)
    adafactor_step(W, G, r, c, 1, d=1)


def _adam_no_bc(W, G, M, V, lr, b1, b2, eps):
    """2409.11321 算法 3 不写偏差修正：基是单位阵时 SOAP 就是这一步"""
    M = b1 * M + (1 - b1) * G
    V = b2 * V + (1 - b2) * G * G
    return W - lr * M / (np.sqrt(V) + eps), M, V


def test_soap_with_the_identity_basis_is_adam():
    # 2409.11321 §4.1：QL、QR 都固定成单位阵就回到 Adam
    rng = np.random.default_rng(8)
    W, M, V = rng.standard_normal((3, 5)), np.zeros((3, 5)), np.zeros((3, 5))
    Wa, Ma, Va = W.copy(), M.copy(), V.copy()
    for _ in range(20):
        G = rng.standard_normal((3, 5))
        W, M, V = soap_step(W, G, M, V, np.eye(3), np.eye(5), 0.01, 0.9, 0.99, 1e-8)
        Wa, Ma, Va = _adam_no_bc(Wa, G, Ma, Va, 0.01, 0.9, 0.99, 1e-8)
        # 乘单位阵不改变数；容差 10⁻¹⁵，实测 0
        np.testing.assert_allclose(W, Wa, rtol=0, atol=1e-15)
        np.testing.assert_allclose(V, Va, rtol=0, atol=1e-15)


def test_soap_is_adam_in_the_rotated_coordinates_on_both_sides():
    # 整个问题转到 QLᵀ · QR 的坐标里（权重、梯度、动量都转），在那里做 Adam，再转回来：和 soap_step 一样。只转一边就对不上
    rng = np.random.default_rng(9)
    QL, QR = _orth(4, 10), _orth(3, 11)
    W, M, V = rng.standard_normal((4, 3)), np.zeros((4, 3)), np.zeros((4, 3))
    Wr, Mr, Vr = QL.T @ W @ QR, np.zeros((4, 3)), np.zeros((4, 3))
    for _ in range(20):
        G = rng.standard_normal((4, 3))
        W, M, V = soap_step(W, G, M, V, QL, QR, 0.02, 0.95, 0.95, 1e-8)
        Wr, Mr, Vr = _adam_no_bc(Wr, QL.T @ G @ QR, Mr, Vr, 0.02, 0.95, 0.95, 1e-8)
        # 几次正交矩阵的乘法，20 步累计在 10⁻¹⁵ 量级；容差 10⁻¹²，权重实测 8.9 × 10⁻¹⁶、二阶矩 0、动量 1.7 × 10⁻¹⁶
        np.testing.assert_allclose(QL.T @ W @ QR, Wr, rtol=0, atol=1e-12)
        np.testing.assert_allclose(V, Vr, rtol=0, atol=1e-12)
        # 动量存在原来的坐标里
        np.testing.assert_allclose(QL.T @ M @ QR, Mr, rtol=0, atol=1e-12)


def test_shampoo_with_power_one_half_is_adafactor_in_its_eigenbasis():
    # 2409.11321 v2 的 Claim 1：L、R 取一批梯度的平均 E[GGᵀ]、E[GᵀG]，幂取 1/2、再乘 √tr L（逐层的标量修正），
    # Shampoo 的方向和「在 L、R 的特征基里做 Adafactor」一样：转进去以后第 i 行的均值是 L 的第 i 个特征值 λᵢ，第 j 列是 R 的 μⱼ
    rng = np.random.default_rng(12)
    Gs = rng.standard_normal((50, 4, 6)) * np.linspace(0.5, 2, 6)
    L, R = np.mean([g @ g.T for g in Gs], axis=0), np.mean([g.T @ g for g in Gs], axis=0)
    G = Gs[0]
    shampoo = math.sqrt(np.trace(L)) * mat_power(L, -0.5) @ G @ mat_power(R, -0.5)
    QL, QR = eigenbasis(L), eigenbasis(R)
    rot = np.array([QL.T @ g @ QR for g in Gs])
    A = (rot * rot).sum(axis=2).mean(axis=0)[:, None]  # 行和的平均
    C = (rot * rot).sum(axis=1).mean(axis=0)[None, :]  # 列和的平均
    np.testing.assert_allclose(A[:, 0], np.linalg.eigvalsh(L), rtol=0, atol=1e-12)
    np.testing.assert_allclose(C[0], np.linalg.eigvalsh(R), rtol=0, atol=1e-12)
    adafactor = QL @ ((QL.T @ G @ QR) / np.sqrt(A @ C / A.sum())) @ QR.T
    # 特征分解和平均各带一点舍入；容差 10⁻¹²，实测 1.0 × 10⁻¹⁵（上面两行特征值 1.4 × 10⁻¹⁴、1.1 × 10⁻¹⁴）
    np.testing.assert_allclose(adafactor, shampoo, rtol=0, atol=1e-12)
    # 幂取 1/4（Shampoo 原来的写法）就不一样了
    assert np.abs(math.sqrt(np.trace(L)) * mat_power(L, -0.25) @ G @ mat_power(R, -0.25) - adafactor).max() > 0.1


def test_soap_factors_and_basis():
    rng = np.random.default_rng(13)
    G = rng.standard_normal((3, 5))
    L, R = soap_factors(np.eye(3), np.eye(5), G, 0.95)
    # 指数移动平均：0.95 · 旧的 + 0.05 · GGᵀ（1 − 0.95 和 0.05 在末位不同）；容差 10⁻¹²，实测 8.9 × 10⁻¹⁶
    np.testing.assert_allclose(L, 0.95 * np.eye(3) + 0.05 * G @ G.T, rtol=0, atol=1e-12)
    np.testing.assert_allclose(R, 0.95 * np.eye(5) + 0.05 * G.T @ G, rtol=0, atol=1e-12)
    Q = eigenbasis(L)
    # 特征向量正交，把 L 转成对角阵；容差 10⁻¹²，实测 5.6 × 10⁻¹⁶ 和 2.9 × 10⁻¹⁶
    np.testing.assert_allclose(Q.T @ Q, np.eye(3), rtol=0, atol=1e-12)
    D = Q.T @ L @ Q
    np.testing.assert_allclose(D - np.diag(np.diag(D)), 0, rtol=0, atol=1e-12)
    for bad in (1, -0.1, True):
        with pytest.raises(ValueError, match=r'^beta2 must be in \[0, 1\), got '):
            soap_factors(np.eye(3), np.eye(5), G, bad)
    soap_factors(np.eye(3), np.eye(5), G, 0)


def test_soap_guards_and_inputs():
    W, G, M, V = np.ones((2, 3)), np.ones((2, 3)), np.zeros((2, 3)), np.zeros((2, 3))
    QL, QR = np.eye(2), np.eye(3)
    keep = [x.copy() for x in (W, G, M, V)]
    soap_step(W, G, M, V, QL, QR, 0.1, 0.9, 0.99, 1e-8)
    for x, y in zip((W, G, M, V), keep):
        assert np.array_equal(x, y)
    with pytest.raises(ValueError, match=r'^QL must have shape \(2, 2\), got \(3, 3\)$'):
        soap_step(W, G, M, V, QR, QR, 0.1, 0.9, 0.99, 1e-8)
    with pytest.raises(ValueError, match=r'^QR must have shape \(3, 3\), got \(2, 2\)$'):
        soap_step(W, G, M, V, QL, QL, 0.1, 0.9, 0.99, 1e-8)
    for bad in (1, -0.1, True, np.True_):
        with pytest.raises(ValueError, match=r'^beta1 must be in \[0, 1\), got '):
            soap_step(W, G, M, V, QL, QR, 0.1, bad, 0.99, 1e-8)
        with pytest.raises(ValueError, match=r'^beta2 must be in \[0, 1\), got '):
            soap_step(W, G, M, V, QL, QR, 0.1, 0.9, bad, 1e-8)
    soap_step(W, G, M, V, QL, QR, 0.1, 0, 0, 1e-8)
    for bad in (0, float('inf')):
        with pytest.raises(ValueError, match=r'^eps must be a positive finite number, got '):
            soap_step(W, G, M, V, QL, QR, 0.1, 0.9, 0.99, bad)


def test_the_state_numbers_of_the_calc_answer():
    m = n = 4096
    mn = m * n
    assert [state_floats(s, m, n) for s in STATE] == [2 * mn, m + n, 2 * mn, 6 * mn, mn]
    assert state_floats('SOAP', m, n) / state_floats('AdamW', m, n) == 3
    # FP32 每个数 4 字节：AdamW 和 Shampoo 都是 128 MiB，Adafactor 32 KiB
    assert 4 * 2 * mn / 2**20 == 128 and 4 * (m + n) / 2**10 == 32
    # 全矩阵 AdaGrad 的预条件是 mn × mn 的：4096⁴ = 2⁴⁸ 个数，FP32 正好 1 PiB
    assert mn * mn == 2**48 and 4 * mn * mn == 2**50
    # 4096 × 16384：不切块的 Shampoo 是 4096² + 16384²，是 AdamW 的 2.125 倍；切成 1024 × 1024 的块，正好是 2mn
    m, n = 4096, 16384
    assert state_floats('Shampoo', m, n) / state_floats('AdamW', m, n) == 2.125
    for b in (512, 1024, 2048, 4096):
        assert state_floats('Shampoo', m, n, block=b) == 2 * m * n
    # 一次特征分解约 n³：不切块要算 4096³ + 16384³，切成 64 块 1024 × 1024 要 64 × 2 × 1024³，是前者的 1/32.5
    assert (4096**3 + 16384**3) / (64 * 2 * 1024**3) == 32.5
    for bad in ('Lion', 'adamw'):
        with pytest.raises(ValueError, match=r'^method must be one of '):
            state_floats(bad, 2, 2)
    for bad in (0, 2.5, True, np.True_):
        with pytest.raises(ValueError, match=r'^m and n must be positive integers, got '):
            state_floats('AdamW', bad, 2)
    for kw in ({'method': 'AdamW', 'block': 2}, {'method': 'Shampoo', 'block': 3}, {'method': 'Shampoo', 'block': 0}):
        with pytest.raises(ValueError, match=r'^blocking is for Shampoo with a block size dividing m and n, got '):
            state_floats(kw['method'], 4, 4, block=kw['block'])
```

- [ ] **Step 2: 跑 pytest，确认失败**

Run: `npm run test:py -- solutions/optimization/test_shampoo.py`
Expected：收集时报 `ModuleNotFoundError: No module named 'shampoo'`（`1 error`）。

- [ ] **Step 3: 解法**

新建 `solutions/optimization/shampoo.py`：

```python
"""Shampoo、Adafactor 和 SOAP 的一步（shampoo-soap 的手撕，本页可选），NumPy。

shampoo_step 照 1802.09568 v2 的算法 1（左右两个累积量、两边各取 −1/4 次幂），adafactor_step 照 `torch.optim.Adafactor`（`torch` 2.12.0、2.15.0 的写法一样，
二阶矩只存每行、每列的均值，和 1804.04235 算法 4 存和是同一个估计），soap_step 照 2409.11321 v2 的算法 3（在 Shampoo 的特征基里做 Adam）。
测试拿 float64 的 `torch.optim.Adafactor` 逐步核对 adafactor_step；`torch` 没有 Shampoo 和 SOAP，这两个按论文的式子和性质核对。
"""
import math
import numbers

import numpy as np


def _num(x):
    """int、float 和 NumPy 的数都算，bool 不算"""
    return isinstance(x, numbers.Real) and not isinstance(x, (bool, np.bool_))


def _rms(X):
    return math.sqrt(float(np.mean(X * X)))


def _check_matrix(*mats):
    for X in mats:
        if np.ndim(X) != 2 or not np.all(np.isfinite(X)):
            raise ValueError(f'expected a finite 2-D matrix, got shape {np.shape(X)}')


def _check_shape(X, shape, name):
    if np.shape(X) != shape:
        raise ValueError(f'{name} must have shape {shape}, got {np.shape(X)}')


def _check_lr(lr):
    if not (_num(lr) and lr > 0 and math.isfinite(lr)):
        raise ValueError(f'the learning rate must be a positive finite number, got {lr!r}')


def _check_spd(A):
    _check_matrix(A)
    if A.shape[0] != A.shape[1] or not np.allclose(A, A.T, rtol=0, atol=1e-12 * max(1.0, float(np.abs(A).max()))):
        raise ValueError(f'expected a symmetric square matrix, got shape {A.shape}')
    if np.linalg.eigvalsh(A).min() <= 0:
        raise ValueError('a negative power needs a positive definite matrix')


def _check_adafactor(t, lr, eps1, eps2, d):
    if not (_num(t) and t == int(t) and t >= 1):
        raise ValueError(f'the step count starts at 1, got {t!r}')
    _check_lr(lr)
    for name, x in (('eps1', eps1), ('eps2', eps2)):
        if not (_num(x) and x > 0 and math.isfinite(x)):
            raise ValueError(f'{name} must be a positive finite number, got {x!r}')
    if not (_num(d) and d >= 1 and math.isfinite(d)):
        raise ValueError(f'the clipping threshold d must be a finite number >= 1, got {d!r}')


def _check_soap(lr, beta1, beta2, eps):
    _check_lr(lr)
    for name, b in (('beta1', beta1), ('beta2', beta2)):
        if not (_num(b) and 0 <= b < 1):
            raise ValueError(f'{name} must be in [0, 1), got {b!r}')
    if not (_num(eps) and eps > 0 and math.isfinite(eps)):
        raise ValueError(f'eps must be a positive finite number, got {eps!r}')


# @region:main
def mat_power(A, p):
    # @step:1 对称正定矩阵的 p 次幂，先做特征分解，每个特征值取 p 次幂
    _check_spd(A)
    lam, Q = np.linalg.eigh(A)
    return (Q * lam ** p) @ Q.T


def shampoo_step(W, G, L, R, lr):
    # @step:2 左右两个累积量，L 是 m × m、R 是 n × n（1802.09568 算法 1）
    _check_matrix(W, G, L, R)
    m, n = G.shape
    _check_shape(W, (m, n), 'W')
    _check_shape(L, (m, m), 'L')
    _check_shape(R, (n, n), 'R')
    _check_lr(lr)
    L = L + G @ G.T
    R = R + G.T @ G
    # 💡 两边各取 −1/4 次幂，合起来是 L ⊗ R 的 −1/4 次幂
    W = W - lr * mat_power(L, -0.25) @ G @ mat_power(R, -0.25)
    return W, L, R


def adafactor_step(W, G, r, c, t, lr=1e-2, eps1=1e-30, eps2=1e-3, d=1.0):
    # @step:3 二阶矩只存每行、每列的均值，β̂₂ = 1 − t^(−0.8)
    _check_matrix(W, G, r, c)
    m, n = G.shape
    _check_shape(W, (m, n), 'W')
    _check_shape(r, (m, 1), 'r')
    _check_shape(c, (1, n), 'c')
    _check_adafactor(t, lr, eps1, eps2, d)
    w = t ** -0.8
    r = (1 - w) * r + w * (G * G).mean(axis=1, keepdims=True)
    c = (1 - w) * c + w * (G * G).mean(axis=0, keepdims=True)
    V = r @ c / max(r.mean(), eps1)
    # @step:4 相对步长；更新的均方根超过 d 时缩回 d
    U = G / np.maximum(np.sqrt(V), eps1)
    alpha = max(eps2, _rms(W)) * min(lr, 1 / math.sqrt(t))
    W = W - alpha / max(1.0, _rms(U) / d) * U
    return W, r, c


def soap_step(W, G, M, V, QL, QR, lr, beta1, beta2, eps):
    # @step:5 在 Shampoo 的特征基里做 Adam（2409.11321 算法 3）；动量存在原来的坐标里
    _check_matrix(W, G, M, V, QL, QR)
    m, n = G.shape
    for X, name in ((W, 'W'), (M, 'M'), (V, 'V')):
        _check_shape(X, (m, n), name)
    _check_shape(QL, (m, m), 'QL')
    _check_shape(QR, (n, n), 'QR')
    _check_soap(lr, beta1, beta2, eps)
    M = beta1 * M + (1 - beta1) * G
    Gr = QL.T @ G @ QR
    V = beta2 * V + (1 - beta2) * Gr * Gr
    N = (QL.T @ M @ QR) / (np.sqrt(V) + eps)
    # ⚠️ 转回原来的坐标
    W = W - lr * QL @ N @ QR.T
    return W, M, V
# @endregion


def soap_factors(L, R, G, beta2):
    """SOAP 每步也更新 L、R（指数移动平均），每 f 步取一次它们的特征向量当新的基（2409.11321 算法 3 的最后几行）"""
    _check_matrix(L, R, G)
    _check_shape(L, (G.shape[0],) * 2, 'L')
    _check_shape(R, (G.shape[1],) * 2, 'R')
    if not (_num(beta2) and 0 <= beta2 < 1):
        raise ValueError(f'beta2 must be in [0, 1), got {beta2!r}')
    return beta2 * L + (1 - beta2) * G @ G.T, beta2 * R + (1 - beta2) * G.T @ G


def eigenbasis(A):
    """对称矩阵的特征向量（按列），SOAP 的 QL、QR"""
    _check_matrix(A)
    return np.linalg.eigh(A)[1]


STATE = ('AdamW', 'Adafactor', 'Shampoo', 'SOAP', 'Muon')


def state_floats(method, m, n, block=None):
    """一个 m × n 矩阵的优化器状态有多少个数（不算权重本身）。AdamW 存 m、v；Adafactor 只存行、列（不带动量）；
    Shampoo 存 L、R（block 给定时按 block × block 切块，每块各存自己的 L、R）；SOAP 存 m、v、L、R 和两个特征基；Muon 只存动量"""
    if method not in STATE:
        raise ValueError(f'method must be one of {STATE}, got {method!r}')
    for x in (m, n):
        if not (_num(x) and x == int(x) and x >= 1):
            raise ValueError(f'm and n must be positive integers, got {x!r}')
    if block is not None and not (method == 'Shampoo' and _num(block) and block >= 1 and m % block == 0 and n % block == 0):
        raise ValueError(f'blocking is for Shampoo with a block size dividing m and n, got {block!r}')
    if method == 'AdamW':
        return 2 * m * n
    if method == 'Adafactor':
        return m + n
    if method == 'Shampoo':
        if block is None:
            return m * m + n * n
        return (m // block) * (n // block) * 2 * block * block
    if method == 'SOAP':
        return 2 * m * n + 2 * (m * m + n * n)
    return m * n
```

`torch` 2.12.0、2.15.0 都没有 Shampoo 和 `SOAP`，这两个按论文的式子和性质核对；`torch.optim.Adafactor` 两个版本的更新式一样（2.15.0 只把 `torch.norm` 换成 `torch.linalg.vector_norm`，改了文档和类型标注，`foreach` 路径的 $\epsilon_1$ 默认值改成从参数取 dtype），测试用默认的单张量路径、float64，两个版本实测的误差一样。`torch` 的 $\epsilon_1$ 是 `None` 时取这个 dtype 的 `finfo(...).eps`（float64 是 $2.2\times10^{-16}$），测试显式传给 `adafactor_step`；本文件的默认 $10^{-30}$ 照论文的算法 6。`torch` 文档里 `weight_decay` 写默认 `1e-2`，构造函数的默认是 `0.0`，测试核对的是 `defaults`。Shampoo 的长方形一步要 $\epsilon_0 > 0$：$\epsilon_0 = 0$ 时右边的 Gram 矩阵有零特征值，`mat_power` 报 `a negative power needs a positive definite matrix`。

- [ ] **Step 4: 跑 pytest，确认通过**

Run: `npm run test:py -- solutions/optimization/test_shampoo.py`，再用 `/private/tmp/p8d-t215/bin/python -m pytest solutions/optimization/test_shampoo.py` 跑一次（没有这个 venv 就跳过）
Expected：两次都是 `17 passed`（`torch` 2.12.0 和 2.15.0）。跑完 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/optimization/test_shampoo.py -o addopts= -q`，看到失败后恢复（先 `cp solutions/optimization/shampoo.py .superpowers/sdd/14b-logs/bak/shampoo.py.bak`，看完 `cp` 回来，再 `cmp`；每次跑之前清掉 `__pycache__`）。都改 `solutions/optimization/shampoo.py`（`\n` 是换行）：

`solutions/optimization/shampoo.py`：

1. `    W = W - lr * mat_power(L, -0.25) @ G @ mat_power(R, -0.25)\n` 改成 `    W = W - lr * mat_power(L, -0.5) @ G @ mat_power(R, -0.5)\n`（两边的幂写成 −1/2）：`4 failed`
2. `    W = W - lr * mat_power(L, -0.25) @ G @ mat_power(R, -0.25)\n` 改成 `    W = W - lr * mat_power(R, -0.25) @ G @ mat_power(L, -0.25)\n`（L、R 对调）：`5 failed`
3. `    L = L + G @ G.T\n    R = R + G.T @ G\n` 改成 `    L = L + G.T @ G\n    R = R + G @ G.T\n`（两个累积量对调）：`5 failed`
4. `    L = L + G @ G.T\n    R = R + G.T @ G\n` 改成 `    L = G @ G.T\n    R = G.T @ G\n`（不累积）：`4 failed`
5. `    W = W - lr * mat_power(L, -0.25) @ G @ mat_power(R, -0.25)\n` 改成 `    W -= lr * mat_power(L, -0.25) @ G @ mat_power(R, -0.25)\n`（原地改调用者的权重）：`1 failed`
6. `    return (Q * lam ** p) @ Q.T\n` 改成 `    return (Q * lam ** p) @ Q\n`（矩阵的幂少一个转置）：`6 failed`
7. `    return (Q * lam ** p) @ Q.T\n` 改成 `    return (Q * lam ** (p / 2)) @ Q.T\n`（特征值的幂取一半）：`5 failed`
8. `    r = (1 - w) * r + w * (G * G).mean(axis=1, keepdims=True)\n    c = (1 - w) * c + w * (G * G).mean(axis=0, keepdims=True)\n` 改成 `    r = (1 - w) * r + w * (G * G).mean(axis=0, keepdims=True).T[:G.shape[0]]\n    c = (1 - w) * c + w * (G * G).mean(axis=1, keepdims=True).T[:, :G.shape[1]]\n`（行、列对调）：`5 failed`
9. `    V = r @ c / max(r.mean(), eps1)\n` 改成 `    V = r @ c\n`（不除以行均值的均值）：`2 failed`
10. `    V = r @ c / max(r.mean(), eps1)\n` 改成 `    V = r @ c / max(r.sum(), eps1)\n`（存均值却除以和）：`1 failed`
11. `    w = t ** -0.8\n` 改成 `    w = t ** -0.5\n`（衰减的指数写成 −0.5）：`1 failed`
12. `    w = t ** -0.8\n` 改成 `    w = 1 - 0.999\n`（β̂₂ 固定成 0.999）：`2 failed`
13. `    r = (1 - w) * r + w * (G * G).mean(axis=1, keepdims=True)\n` 改成 `    r = w * r + (1 - w) * (G * G).mean(axis=1, keepdims=True)\n`（行的两个权重对调）：`2 failed`
14. `    alpha = max(eps2, _rms(W)) * min(lr, 1 / math.sqrt(t))\n` 改成 `    alpha = max(eps2, _rms(W)) * lr\n`（相对步长不取 1/√t）：`2 failed`
15. `    alpha = max(eps2, _rms(W)) * min(lr, 1 / math.sqrt(t))\n` 改成 `    alpha = _rms(W) * min(lr, 1 / math.sqrt(t))\n`（步长不设下限 ε₂）：`1 failed`
16. `    alpha = max(eps2, _rms(W)) * min(lr, 1 / math.sqrt(t))\n` 改成 `    alpha = min(lr, 1 / math.sqrt(t))\n`（步长不乘权重的均方根）：`3 failed`
17. `    W = W - alpha / max(1.0, _rms(U) / d) * U\n` 改成 `    W = W - alpha * U\n`（不裁剪更新）：`2 failed`
18. `    W = W - alpha / max(1.0, _rms(U) / d) * U\n` 改成 `    W = W - alpha / max(1.0, _rms(U) * d) * U\n`（裁剪的阈值写反）：`1 failed`
19. `    Gr = QL.T @ G @ QR\n` 改成 `    Gr = QL.T @ G\n`（二阶矩的梯度只转左边）：`1 failed`
20. `    N = (QL.T @ M @ QR) / (np.sqrt(V) + eps)\n` 改成 `    N = (QL.T @ M) / (np.sqrt(V) + eps)\n`（动量只转左边）：`1 failed`
21. `    W = W - lr * QL @ N @ QR.T\n` 改成 `    W = W - lr * QL @ N\n`（只转回左边）：`1 failed`
22. `    W = W - lr * QL @ N @ QR.T\n` 改成 `    W = W - lr * QL.T @ N @ QR\n`（转回去时用了转进来的方向）：`1 failed`
23. `    N = (QL.T @ M @ QR) / (np.sqrt(V) + eps)\n` 改成 `    N = M / (np.sqrt(V) + eps)\n`（动量不转进特征基）：`1 failed`
24. `    V = beta2 * V + (1 - beta2) * Gr * Gr\n` 改成 `    V = beta2 * V + (1 - beta2) * G * G\n`（二阶矩用没转的梯度）：`1 failed`
25. `    N = (QL.T @ M @ QR) / (np.sqrt(V) + eps)\n` 改成 `    N = (QL.T @ M @ QR) / np.sqrt(V + eps)\n`（eps 放进开方里）：`2 failed`
26. `    M = beta1 * M + (1 - beta1) * G\n` 改成 `    M = beta1 * M + G\n`（动量写成 β₁M + G）：`2 failed`
27. `    return beta2 * L + (1 - beta2) * G @ G.T, beta2 * R + (1 - beta2) * G.T @ G\n` 改成 `    return (1 - beta2) * L + beta2 * G @ G.T, beta2 * R + (1 - beta2) * G.T @ G\n`（L 的两个权重对调）：`1 failed`
28. `    return np.linalg.eigh(A)[1]\n` 改成 `    return np.linalg.eigh(A)[1].T\n`（特征向量按行取）：`2 failed`
29. `        return 2 * m * n + 2 * (m * m + n * n)\n` 改成 `        return 2 * m * n + (m * m + n * n)\n`（SOAP 不算两个特征基）：`1 failed`
30. `        return 2 * m * n\n    if method == 'Adafactor':` 改成 `        return m * n\n    if method == 'Adafactor':`（AdamW 的两个状态算成一个）：`1 failed`
31. `        return m + n\n` 改成 `        return 2 * (m + n)\n`（Adafactor 多算一份）：`2 failed`
32. `        return (m // block) * (n // block) * 2 * block * block\n` 改成 `        return (m // block) * (n // block) * block * block\n`（切块的 Shampoo 每块只算一个因子）：`1 failed`
33. `    if np.linalg.eigvalsh(A).min() <= 0:\n` 改成 `    if np.linalg.eigvalsh(A).min() < 0:\n`（特征值是 0 也取负的幂）：`1 failed`
34. `    if A.shape[0] != A.shape[1] or not np.allclose(A, A.T, rtol=0, atol=1e-12 * max(1.0, float(np.abs(A).max()))):\n` 改成 `    if A.shape[0] != A.shape[1]:\n`（不查对称）：`1 failed`
35. `        if np.ndim(X) != 2 or not np.all(np.isfinite(X)):\n` 改成 `        if np.ndim(X) != 2:\n`（不查有限）：`1 failed`
36. `    if not (_num(lr) and lr > 0 and math.isfinite(lr)):\n` 改成 `    if not (_num(lr) and lr >= 0 and math.isfinite(lr)):\n`（学习率的守卫在 0 放宽）：`1 failed`
37. `    if not (_num(lr) and lr > 0 and math.isfinite(lr)):\n` 改成 `    if not (_num(lr) and lr > 0):\n`（学习率不查有限）：`1 failed`
38. `    if not (_num(t) and t == int(t) and t >= 1):\n` 改成 `    if not (_num(t) and t == int(t) and t >= 0):\n`（步数从 0 起）：`1 failed`
39. `    if not (_num(t) and t == int(t) and t >= 1):\n` 改成 `    if not (_num(t) and t >= 1):\n`（步数可以不是整数）：`1 failed`
40. `    if not (_num(d) and d >= 1 and math.isfinite(d)):\n` 改成 `    if not (_num(d) and d > 0 and math.isfinite(d)):\n`（裁剪的阈值收 1 以下）：`1 failed`
41. `    if not (_num(d) and d >= 1 and math.isfinite(d)):\n` 改成 `    if not (_num(d) and d > 1 and math.isfinite(d)):\n`（裁剪的阈值在 1 收紧）：`5 failed`
42. `        if not (_num(x) and x > 0 and math.isfinite(x)):\n            raise ValueError(f'{name} must` 改成 `        if not (_num(x) and x >= 0 and math.isfinite(x)):\n            raise ValueError(f'{name} must`（ε₁、ε₂ 的守卫在 0 放宽）：`1 failed`
43. `        if not (_num(b) and 0 <= b < 1):\n` 改成 `        if not (_num(b) and 0 <= b <= 1):\n`（β 的守卫在 1 放宽）：`1 failed`
44. `        if not (_num(b) and 0 <= b < 1):\n` 改成 `        if not (_num(b) and 0 < b < 1):\n`（β 的守卫在 0 收紧）：`1 failed`
45. `    if not (_num(eps) and eps > 0 and math.isfinite(eps)):\n        raise ValueError(f'eps must` 改成 `    if not (_num(eps) and eps >= 0 and math.isfinite(eps)):\n        raise ValueError(f'eps must`（SOAP 的 eps 在 0 放宽）：`1 failed`
46. `    if not (_num(beta2) and 0 <= beta2 < 1):\n` 改成 `    if not (_num(beta2) and 0 <= beta2 <= 1):\n`（soap_factors 的 β₂ 在 1 放宽）：`1 failed`
47. `    return isinstance(x, numbers.Real) and not isinstance(x, (bool, np.bool_))\n` 改成 `    return isinstance(x, numbers.Real)\n`（bool 也算数）：`3 failed`
48. `    if block is not None and not (method == 'Shampoo' and _num(block) and block >= 1 and m % block == 0 and n % block == 0):\n` 改成 `    if block is not None and not (_num(block) and block >= 1 and m % block == 0 and n % block == 0):\n`（别的优化器也收 block）：`1 failed`
49. `    if block is not None and not (method == 'Shampoo' and _num(block) and block >= 1 and m % block == 0 and n % block == 0):\n` 改成 `    if block is not None and not (method == 'Shampoo' and _num(block) and block >= 0 and m % block == 0 and n % block == 0):\n`（block 收 0）：`1 failed`
50. `        if not (_num(x) and x == int(x) and x >= 1):\n` 改成 `        if not (_num(x) and x >= 1):\n`（m、n 可以不是整数）：`1 failed`

这 50 条覆盖了 brief 要的几类：两边的幂写成 $-1/2$、$L$ 和 $R$ 对调（更新里和累积里各一条）、Adafactor 的行和列对调、去掉除以 $\operatorname{mean}(r)$ 或把均值换成和、`SOAP` 只转一边（梯度、动量、转回来各一条）和转回去用错方向，再加上 $\hat\beta_{2,t}$ 的指数、相对步长、裁剪、状态的个数和每个守卫的两侧。论文把 $\epsilon_1$ 加在 $G_t\odot G_t$ 上，本文件照 `torch` 只把它用作下限；在测试的数上两种写法差在 $10^{-16}$ 量级，在容差以内，所以没有列这一条。两个 Python 上 50 条都被抓到，每条失败的测试数一样。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/shampoo-soap.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit } from './viz-helpers';

const URL = 'optimization/shampoo-soap/';
const TITLE = '「Shampoo 与 Adafactor：Kronecker 预条件与分解的二阶矩」那一页';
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

test('the table compares five optimizers on how they store the second moment, the state of a 4096 × 4096 matrix and the extra computation, with no empty board', async ({ page }) => {
  await page.goto(URL);
  const fig = page.locator('figure.cmp');
  await expect(fig.locator('thead th')).toHaveText(['优化器', '二阶矩怎样存', '4096 × 4096 的状态', '额外的计算']);
  await expect(fig.locator('tbody th')).toHaveText(['AdamW', 'Adafactor', 'Shampoo', 'SOAP', 'Muon']);
  await expect(fig.locator('thead th.cmp__key')).toHaveText('二阶矩怎样存');
  await expect(fig.locator('tbody td.cmp__key')).toHaveCount(5);
  expect(await column(page, 0)).toEqual(['每个元素一个 $v$', '每行、每列一个均值', '左右两个因子 $L$、$R$', '特征基里的 $v$', '不存']);
  // 和 solutions/optimization/shampoo.py 的 state_floats 在 4096 × 4096 上乘 4 字节一样
  expect(await column(page, 1)).toEqual(['128 MiB', '32 KiB', '128 MiB', '384 MiB', '64 MiB']);
  expect(await column(page, 2)).toEqual(['无', '一次外积', '隔几十步重算逆根', '每 $f$ 步换特征基', '5 步 Newton–Schulz']);
  await expect(fig.locator('.cmp__panel')).toHaveCount(0);
  await expect(fig.locator('.cmp__board')).toBeHidden();
  const cap = fig.locator('figcaption');
  for (const t of [
    '底色突出的一列「二阶矩怎样存」决定了另外两列',
    '实际的实现还存动量、grafting 的状态和算好的逆根',
    '本页「手撕」一节的 state_floats 算这一列，测试核对了。',
    '1802.09568 v2 隔 20 到 100 步才重算逆根',
    '2409.11321 v2 的主要实验取 10',
    'LM1B 上的 attention 模型每秒 3.5 步，Adam 是 4.9 步',
    '训 60 个 epoch，就达到 SGD 加 Nesterov 动量 90 个 epoch 的验证准确率',
    '比 AdamW 迭代次数降低 40% 以上、墙钟时间降低 35% 以上',
    '在 0.1B 时约 1.4 倍，在 1.2B 时约 1.1 倍',
  ])
    await expect(cap, t).toContainText(t);
  await tex(cap, '4096\\times4096');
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
  await expect(page.locator('#overview .stat__v')).toHaveText(['−1/4', '32 KiB', '40%']);
  const cmp = page.locator('#interview .qi[data-qid="shampoo-compare"]');
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  for (const t of ['AdamW 128 MiB，Adafactor 32 KiB，Shampoo 128 MiB', '384 MiB，Muon 64 MiB', 'Adafactor 只有 AdamW 的 1/4096', 'SOAP 是 AdamW 的 3 倍', '1802.09568 v2 隔 20 到 100 步', '主要实验取 10', '在 520M 以下约快 1.3 倍，1.2B 时只剩约 1.1 倍', '（本页的读法）'])
    await expect(cmp, t).toContainText(t);
  await tex(cmp, '4096\\times4096');
  const calc = page.locator('#interview .qi[data-qid="shampoo-calc"]');
  for (const t of ['1 PiB', '128 MiB', '32 KiB', '384 MiB，是 AdamW 的 3 倍', '64 MiB（本页算的）', '是 AdamW 的 2.125 倍', '正好和 AdamW 一样', '1/32.5（本页算的）', '1024、2048、4096、8192', '文档写 weight_decay 默认 1e-2，代码是 0.0', '第 1 步是 0'])
    await expect(calc, t).toContainText(t);
  for (const s of ['4096^4 = 2^{48}', '2\\times4096^2', '4096 + 4096 = 8192', '6\\times4096^2', '4096^2 + 16384^2', '64\\times2\\times1024^2', '4096^3 + 16384^3', '64\\times2\\times1024^3', '2\\times4096\\times16384', '\\hat\\beta_{2,t} = 1 - t^{-0.8}', '\\rho_t = \\min(10^{-2}, 1/\\sqrt t)', '\\epsilon_2 = 10^{-3}', '\\epsilon_1 = 10^{-30}', 'd = 1'])
    await tex(calc, s);
  const kron = page.locator('#interview .qi[data-qid="shampoo-kron"]');
  for (const t of ['FP32 正好 1 PiB', '（本页算的）', '（本页的测试核对了）', '（本页的读法）', '隔 20 到 100 步才重算一次矩阵的根', '系数 0.9 的动量', '大约超过 1200', 'Agarwal 等人 2020 年的工作', '1802.09568 本身没有 grafting'])
    await expect(kron, t).toContainText(t);
  for (const s of ['4096^4 = 2^{48}', '-1/(2k)', 'U\\Sigma^{-1/2}\\Sigma\\Sigma^{-1/2}V^\\top = UV^\\top', '\\sigma/\\sqrt{\\sigma^2 + \\epsilon_0}', '\\epsilon_0 \\to 0'])
    await tex(kron, s);
  const soap = page.locator('#interview .qi[data-qid="shampoo-soap"]');
  for (const t of ['360m、660m', '降低 40% 以上', '降低 35% 以上', '两项都降低约 20%', '比 AdamW 迭代次数降低 25%、比 Shampoo 约 10%', '作者说是初步的分析', '（本页的测试核对了，次幂取', '只在一边转的版本升高得多'])
    await expect(soap, t).toContainText(t);
  for (const s of ['f = 10', 'f = 80', '\\sqrt{\\operatorname{tr}L}', '\\sqrt{\\lambda_i\\mu_j/\\operatorname{tr}L}', '\\lambda_i\\mu_j/\\sum_i\\lambda_i'])
    await tex(soap, s);
  const scale = page.locator('#interview .qi[data-qid="shampoo-scale"]');
  for (const t of ['从 0.1B 的 1.4 倍降到 1.2B 的 1.1 倍', '53.1%', '隔 20 步 12.80%', '隔 50 步 5.15%', '隔 100 步 1.98%', '77.4% 到 77.5%', '最多比逐元素的自适应方法长 10%', '步数是它的 1/1.5、墙钟时间是 1/1.35', '0.003 nats', '降低 68%', '1/6.5', '15% 到 20%', '124M 到 760M'])
    await expect(scale, t).toContainText(t);
  const code = page.locator('figure.ac');
  await expect(code.locator('.ac__file')).toHaveText('solutions/optimization/shampoo.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def mat_power(A, p):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前 mat_power 的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(0);
  for (const t of ['W = W - lr * mat_power(L, -0.25) @ G @ mat_power(R, -0.25)', 'V = r @ c / max(r.mean(), eps1)', 'W = W - lr * QL @ N @ QR.T'])
    await expect(code).toContainText(t);
  for (const t of ['def soap_factors', 'def eigenbasis', 'def state_floats', 'def _check_spd']) await expect(code).not.toContainText(t);
  const prose = page.locator('.prose');
  await expect(prose.locator('mark')).toHaveCount(1);
  for (const t of [
    'Muon 和 Newton–Schulz 迭代，见「Muon 与 MuonClip：Newton–Schulz 正交化」那一页。',
    '下的最速下降和范数视角，见「Lion 与符号更新：signSGD、Lion 与最速下降的范数视角」那一页。',
    '和偏差修正，见「SGD、动量与 Adam：偏差修正、ε 与 β₂」那一页。',
    '（三种形状、四组设置）',
  ])
    await expect(prose, t).toContainText(t);
  for (const id of ['2610.18695', '2611.16905', '2612.27616']) {
    await expect(prose, id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
});

test('muon and lion-sign-descent list it as related both ways and point here, and it is the fifth page of the module', async ({ page }) => {
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['muon', 'lion-sign-descent']);
  const CASES = [
    ['optimization/muon/', `、要满足哪些条件，以及把二阶矩存成两个 Kronecker 因子的 Shampoo、SOAP 和只存每行、每列的 Adafactor，见${TITLE}。`],
    ['optimization/lion-sign-descent/', `按两个 Kronecker 因子给整个矩阵做预条件的 Shampoo、SOAP，以及只存每行、每列二阶矩的 Adafactor，见${TITLE}。`],
  ] as const;
  for (const [p, text] of CASES) {
    await page.goto(p);
    await expect(page.locator('#related a[href$="optimization/shampoo-soap/"]'), p).toHaveCount(1);
    await expect(page.locator('.prose').filter({ hasText: text }), p).toHaveCount(1);
  }
  await page.goto('optimization/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 5)).toEqual(['sgd-momentum-adam', 'adamw-weight-decay', 'lion-sign-descent', 'muon', 'shampoo-soap']);
  // 没有手撕题，但正文有「手撕」一节，卡片也写「含手撕」
  await expect(page.locator('article[data-topic="shampoo-soap"]')).toContainText('5 道面试题 · 含手撕');
  // 首页的「优化器与训练动态」卡片：5 个知识点、27 道题
  await page.goto('');
  await expect(page.locator('a[data-module="optimization"]')).toContainText('5 个知识点 · 27 题');
});
```

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/shampoo-soap.spec.ts`
Expected：`132 page(s) built`；`6 failed`（3 个测试 × 2 个项目，页面还不存在）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/optimization/shampoo-soap.mdx`（`updated` 换成实施当天）：

```markdown
---
title: Shampoo 与 Adafactor：Kronecker 预条件与分解的二阶矩
module: optimization
order: 5
summary: AdamW 只给每个元素一个二阶矩，全矩阵 AdaGrad 存所有元素两两之间的二阶矩，一个 4096 × 4096 的矩阵就要 1 PiB。Shampoo 用两个小矩阵近似它：左因子累积梯度乘它的转置，右因子累积转置乘梯度，更新是 L^(−1/4) G R^(−1/4)，相当于用 L ⊗ R 的 −1/4 次幂做预条件，状态从参数个数的平方降到两条边的平方和。Adafactor 反过来只存每行、每列二阶矩的均值，用它们重建一个秩 1 的二阶矩，状态是两条边之和。次幂换成 −1/2 的 Shampoo 等于在它的特征基里跑 Adafactor；在这个特征基里跑完整的 Adam、二阶矩每步更新、特征基隔几步才换，就是 2409.11321 的做法。Shampoo 关掉累积时，一步正好是 Muon 精确的方向。
keyPoints:
  - 'Shampoo（1802.09568 v2 算法 1）：$L_0 = \epsilon_0 I$、$R_0 = \epsilon_0 I$，$L_t = L_{t-1} + G_tG_t^\top$，$R_t = R_{t-1} + G_t^\top G_t$，$W_{t+1} = W_t - \eta L_t^{-1/4}G_tR_t^{-1/4}$。按行摊平时这一步就是用 $(L_t\otimes R_t)^{-1/4}$ 乘梯度，一个 $d_{\text{out}}d_{\text{in}}$ 阶的预条件只存 $d_{\text{out}}^2 + d_{\text{in}}^2$ 个数。$k$ 阶张量的每一维取 $-1/(2k)$ 次幂，矩阵是 $-1/4$；论文隔 20 到 100 步才重算一次矩阵的根。'
  - '不累积的 Shampoo（2409.20325 v2）：$L = GG^\top$、$R = G^\top G$ 时，$G = U\Sigma V^\top$ 的一步是 $U\Sigma^{-1/2}\Sigma\Sigma^{-1/2}V^\top = UV^\top$，就是 Muon 精确的方向。要只用这一步的梯度、两边都取 $-1/4$ 次幂、不加 $\epsilon_0$；长方形的 $G$ 有一边的 Gram 矩阵不满秩，$\epsilon_0 > 0$ 时每个奇异值变成 $\sigma/\sqrt{\sigma^2 + \epsilon_0}$。'
  - 'Adafactor（1804.04235 v1）：二阶矩只存每行、每列的统计，$\hat V_t = r_tc_t/\operatorname{mean}(r_t)$ 是广义 KL 散度下最优的秩 1 近似，二阶矩本身是秩 1 时精确；不存一阶矩，$\hat\beta_{2,t} = 1 - t^{-0.8}$，相对步长 $\min(10^{-2}, 1/\sqrt t)$ 乘参数的均方根，更新的均方根超过 $d = 1$ 时缩回 1。`torch` 2.12.0、2.15.0 的 `torch.optim.Adafactor` 存均值、默认 `lr=1e-2`、`weight_decay=0.0`（文档写 `1e-2`）。'
  - '2409.11321 v2 的 Claim 1：次幂取 $1/2$、乘 $\sqrt{\operatorname{tr}L}$、$L$、$R$ 取一批梯度的平均时，Shampoo 等于在 $L$、$R$ 的特征基里跑 Adafactor。`SOAP`（算法 3）在这个基里跑 Adam：二阶矩每步更新，特征基每 $f$ 步换一次，只比 Adam 多 $f$ 一个超参；360m、660m 的语言模型、batch 200 万 token 时比 AdamW 迭代次数降低 40% 以上、墙钟时间降低 35% 以上。'
  - '工程（2309.06497 v1）：参数切成块，每块各存自己的 $L$、$R$，块的因子分给一个或几个 worker，每步 `AllGather` 搜索方向；逐层的学习率 grafting 是 Shampoo 在实践中能用的主要条件；每步的墙钟时间最多比逐元素的自适应方法长 10%。2509.02046 v3 调好超参以后，矩阵类优化器相对 AdamW 的加速从 0.1B 的 1.4 倍降到 1.2B 的 1.1 倍。'
stats:
  - { value: "−1/4", label: "Shampoo 在左右两个因子上各取的次幂（1802.09568 v2 算法 1），合起来是 L ⊗ R 的 −1/4 次幂" }
  - { value: "32 KiB", label: "4096 × 4096 的矩阵、FP32 时 Adafactor 的二阶矩；AdamW 的 m、v 是 128 MiB，全矩阵 AdaGrad 是 1 PiB（本页算的）" }
  - { value: "40%", label: "2409.11321 v2 在 360m、660m 的语言模型、batch 200 万 token 时，在 Shampoo 的特征基里跑 Adam 比 AdamW 降低的迭代次数（以上）" }
questions:
  - id: shampoo-kron
    type: 概念
    q: 全矩阵 AdaGrad 为什么在大模型上不可行？Shampoo 怎样用两个小矩阵近似它，为什么两边各取 $-1/4$ 次幂？关掉累积时它的一步为什么正好是 Muon 的 $UV^\top$，要满足哪些条件？
    a: |
      - **全矩阵 AdaGrad。** 把 $d_{\text{out}}\times d_{\text{in}}$ 的梯度按行摊平成 $g_t = \operatorname{vec}(G_t)$，全矩阵 AdaGrad 用 $H_t^{-1/2}$ 乘 $g_t$，$H_t = \sum_{s\le t} g_sg_s^\top$ 是 $d_{\text{out}}d_{\text{in}}$ 阶的方阵。$4096\times4096$ 的矩阵，$H_t$ 有 $4096^4 = 2^{48}$ 个数，FP32 正好 1 PiB，求它的 $-1/2$ 次幂的计算量按 $(d_{\text{out}}d_{\text{in}})^3$ 涨（本页算的）。AdamW 只留 $H_t$ 的对角线，就是逐元素的 $v$，元素之间的相关全丢掉了。
      - **两个因子。** 1802.09568 v2 的算法 1：$L_0 = \epsilon_0 I$、$R_0 = \epsilon_0 I$，每步 $L_t = L_{t-1} + G_tG_t^\top$（$d_{\text{out}}$ 阶）、$R_t = R_{t-1} + G_t^\top G_t$（$d_{\text{in}}$ 阶），更新 $W_{t+1} = W_t - \eta L_t^{-1/4}G_tR_t^{-1/4}$。按行摊平时这一步等于用 $(L_t\otimes R_t)^{-1/4}$ 乘 $g_t$（本页的测试核对了），所以它是一个 $d_{\text{out}}d_{\text{in}}$ 阶、却只存 $d_{\text{out}}^2 + d_{\text{in}}^2$ 个数的预条件。论文 §1 说空间从两条边平方的乘积降到平方和，计算量从三次方的乘积降到 $d_{\text{out}}^3 + d_{\text{in}}^3$ 的量级。
      - **为什么是 $-1/4$。** 论文对 $k$ 阶张量的每一维取 $-1/(2k)$ 次幂（算法 2），矩阵 $k = 2$，两边各 $-1/4$；论文说这个 1/4 来自它的分析。$G$ 乘上 $c$ 时 $L_t\otimes R_t$ 乘上 $c^4$，$(L_t\otimes R_t)^{-1/4}$ 乘上 $1/c$，和 $H_t^{-1/2}$ 一样，更新的大小不随梯度的尺度变（本页的读法）。后来的工作常改用 $-1/2$，2409.11321 v2 §4.1 列了几篇。
      - **关掉累积就是 $UV^\top$。** 2409.20325 v2 讲 Shampoo 的那一节：$L_t = G_tG_t^\top$、$R_t = G_t^\top G_t$ 时，写 $G = U\Sigma V^\top$，$L^{-1/4} = U\Sigma^{-1/2}U^\top$、$R^{-1/4} = V\Sigma^{-1/2}V^\top$，一步是 $U\Sigma^{-1/2}\Sigma\Sigma^{-1/2}V^\top = UV^\top$，正是 Muon 精确的方向；Keller Jordan 的博客因此把关掉动量的 Muon 看作不累积的 Shampoo。条件是：只用这一步的梯度（不累积，也没有指数移动平均），两边都取 $-1/4$ 次幂，不加 $\epsilon_0$。论文用的是约化的奇异值分解；长方形的 $G$ 总有一边的 Gram 矩阵不满秩，不加 $\epsilon_0$ 时那一边的 $-1/4$ 次幂不存在，加上 $\epsilon_0$ 时每个奇异值变成 $\sigma/\sqrt{\sigma^2 + \epsilon_0}$，$\epsilon_0 \to 0$ 时才是 1（本页的测试核对了）。Muon 还多了动量，用 Newton–Schulz 近似 $UV^\top$。
      - **实践里的改动。** 1802.09568 v2 §6 隔 20 到 100 步才重算一次矩阵的根，说这几乎不影响准确率、摊薄了每步的时间，还给梯度加了系数 0.9 的动量；§5 说某一维大约超过 1200 时改用对角的版本。2309.06497 v1 §2.4 说，让 Shampoo 在实践中能用的一个主要条件是逐层的学习率 grafting：每层的 Shampoo 方向按另一个方法（AdaGrad、Adam、SGD 等）方向的范数重新缩放，借用那个方法调好的学习率表，这个做法出自 Agarwal 等人 2020 年的工作。1802.09568 本身没有 grafting。
  - id: shampoo-soap
    type: 概念
    q: 为什么说次幂取 $-1/2$ 的 Shampoo 是在它的特征基里跑 Adafactor？`SOAP` 在这个基础上改了什么，特征基多久换一次，换来了什么？
    a: |
      - **Claim 1。** 2409.11321 v2 §4.1 的 Claim 1：三个条件下，Shampoo 的一步和「转进 $L$、$R$ 的特征基、在那里做 Adafactor、再转回来」一样。三个条件是：次幂取 $1/2$ 而不是 $1/4$；每层的学习率乘一个标量 $\sqrt{\operatorname{tr}L}$；$L$、$R$ 取一批梯度的平均 $\mathbb E[GG^\top]$、$\mathbb E[G^\top G]$，不是随时间的累积。转进特征基以后（$G' = Q_L^\top GQ_R$），每行平方和的平均正好是 $L$ 的特征值 $\lambda_i$，每列的是 $R$ 的特征值 $\mu_j$，Adafactor 重建出的二阶矩是 $\lambda_i\mu_j/\sum_i\lambda_i$；Shampoo 在这个基里也正是把第 $(i, j)$ 个元素除以 $\sqrt{\lambda_i\mu_j/\operatorname{tr}L}$（本页的测试核对了，次幂取 $1/4$ 时就对不上）。论文为了简单去掉了动量，说带动量时也等价。
      - **`SOAP` 的一步。** 算法 3：$G' = Q_L^\top GQ_R$；动量 $m$ 存在原来的坐标里，每步转进去用；二阶矩 $v$ 在当前的基里每步像 Adam 一样更新；除完再转回原来的坐标。$L$、$R$ 每步做系数为 $\beta_2$ 的指数移动平均，每 $f$ 步才重新求一次特征向量。$Q_L$、$Q_R$ 都是单位阵时就是 Adam（本页的测试核对了）。§4.1 列的实现细节：一维的参数直接用 AdamW；语言模型首尾两层很大的那一维让对应的基保持单位阵；特征向量用一步幂迭代加 `QR` 分解更新，第一次用完整的特征分解；算法里省略的偏差修正和 weight decay 在实现里和 AdamW 一样。
      - **为什么比 Shampoo 好。** 摘要说，只降低 Shampoo 特征分解的频率会让效果变差，间隔越长越差；`SOAP` 在当前（变化很慢的）基里每步更新二阶矩，减轻了这个问题，而且只比 Adam 多一个超参，就是预条件的频率 $f$。§6.2 的图 1 右边把 $f$ 从 1 扫到 100：两种方法都比 AdamW 好，$f = 1$ 时两者接近，间隔变长时 `SOAP` 变差得比 Shampoo 慢得多。§7 说，把里面的 Adam 换成 Adafactor 只让 loss 升高很少，只在一边转的版本升高得多。
      - **结果的设置。** 摘要和 §6.1：360m、660m 的语言模型，batch 是 200 万 token，token 数是参数量的 20 倍，$f = 10$，和 AdamW 比迭代次数降低 40% 以上、墙钟时间降低 35% 以上，和 Shampoo（调过的 2309.06497 的实现）比两项都降低约 20%。§6.3 在 360m、batch 256k、$f = 80$ 时比 AdamW 迭代次数降低 25%、比 Shampoo 约 10%，作者说是初步的分析。吞吐是在一张 `H100` 上加梯度累积测的。
      - **追问：刷新放在哪些步重要吗？** 2026 年的 2610.18695（9 位作者，只看了摘要）：摘要说，Kronecker 预条件的优化器只定期重算缓存的特征分解，给定刷新的次数，刷新放在哪些步也会改变同样算力下的 held-out loss。摘要说，它在 `FineWeb` 上用 `Mousse` 优化器训 GPT 风格的模型，四次刷新固定第一次和最后一次、把中间两次往前或往后挪，两种放法的排名随学习率翻转（学习率低时晚的好，高时早的好），所以只在一个学习率上比较可能得出任意一种结论。它用的是 `Mousse`，不是 Shampoo 或 `SOAP`。
  - id: shampoo-calc
    type: 计算
    q: Adafactor 怎样只用每行、每列的均值重建二阶矩？一个 $4096\times4096$ 的矩阵，全矩阵 AdaGrad、AdamW、Adafactor、Shampoo、`SOAP`、Muon 的状态各是几个数，FP32 时多大？换成 $4096\times16384$，不切块的 Shampoo 是 AdamW 的几倍，切成 $1024\times1024$ 的块呢？
    a: |
      - **分解的二阶矩。** 1804.04235 v1 §3：把二阶矩投影成秩 1 的矩阵，在广义 KL 散度下最优的解只用行和、列和就能写出来，就是行和乘列和、再除以所有元素的和；二阶矩本身是秩 1 时精确还原。`torch` 2.12.0、2.15.0 的 `torch.optim.Adafactor` 存的是 $G_t\odot G_t$ 每行、每列的均值的指数移动平均 $r_t$、$c_t$，$\hat V_t = r_tc_t/\operatorname{mean}(r_t)$，文档说和存和数学上一样、数值上更稳。本页的测试核对了两种写法一样，秩 1 的 $G$ 第一步就精确还原 $G\odot G$。
      - **其余的设置。** 1804.04235 v1 的算法 4 和算法 6：不存一阶矩；$\hat\beta_{2,t} = 1 - t^{-0.8}$，第 1 步是 0；相对步长 $\rho_t = \min(10^{-2}, 1/\sqrt t)$ 乘参数的均方根，均方根的下限是 $\epsilon_2 = 10^{-3}$，让从 0 初始化的参数也能动；更新的均方根超过 $d = 1$ 时缩回 1；$\epsilon_1 = 10^{-30}$。`torch` 2.12.0、2.15.0 的默认是 `lr=1e-2`、`beta2_decay=-0.8`、`eps=(None, 1e-3)`、`d=1.0`、`weight_decay=0.0`：`lr` 是 $\rho_t$ 的上限（论文写死 $10^{-2}$），$\epsilon_1$ 是 `None` 时取这个 dtype 的机器精度，只用作分母和 $\sqrt{\hat V_t}$ 的下限，不像论文那样加在 $G_t\odot G_t$ 上；文档写 `weight_decay` 默认 `1e-2`，代码是 `0.0`。测试拿 float64 的 `torch.optim.Adafactor` 核对了默认值和 20 步的更新。
      - **$4096\times4096$ 的状态。** 不算权重本身，每个数 4 字节：全矩阵 AdaGrad $4096^4 = 2^{48}$ 个，1 PiB；AdamW 存 $m$、$v$，$2\times4096^2$ 个，128 MiB；Adafactor $4096 + 4096 = 8192$ 个，32 KiB；Shampoo 的 $L$、$R$ 也是 $2\times4096^2$ 个，128 MiB，方阵时 $d_{\text{out}}^2 + d_{\text{in}}^2 = 2d_{\text{out}}d_{\text{in}}$，和 AdamW 一样大；`SOAP` 存 $m$、$v$、$L$、$R$ 和两个特征基，$6\times4096^2$ 个，384 MiB，是 AdamW 的 3 倍；Muon 只存动量，64 MiB（本页算的）。
      - **长方形和切块。** $4096\times16384$（FFN 那种 4 倍宽的矩阵）：AdamW 是 $2\times4096\times16384$ 个，不切块的 Shampoo 是 $4096^2 + 16384^2$ 个，是 AdamW 的 2.125 倍，大的那一边占了大头。切成 64 块 $1024\times1024$、每块各存自己的 $L$、$R$，一共 $64\times2\times1024^2$ 个，正好和 AdamW 一样，因为块是方的，每块 $2b^2$ 个数，加起来是 $2d_{\text{out}}d_{\text{in}}$。特征分解的计算量按边长的三次方算，$4096^3 + 16384^3$ 对 $64\times2\times1024^3$，切块以后是原来的 $1/32.5$（本页算的）。2309.06497 v1 §4.2 说块的大小取 1024、2048、4096、8192 性能最好。
  - id: shampoo-compare
    type: 对比
    q: 对照本页「图示」一节，AdamW、Adafactor、Shampoo、`SOAP`、Muon 的二阶矩怎样存、状态多大、每步多做什么？什么时候选哪一个？
    a: |
      - **二阶矩。** AdamW 给每个元素存一个 $v$，是对角的预条件；Adafactor 只存每行、每列的均值，用它们重建一个秩 1 的 $v$；Shampoo 存左右两个因子，预条件是 $L\otimes R$ 的 $-1/4$ 次幂；`SOAP` 把坐标转进 $L$、$R$ 的特征基，在那里逐元素存 $v$；Muon 不存二阶矩，直接把动量换成奇异值都接近 1 的矩阵。
      - **状态。** 表里是 $4096\times4096$、FP32：AdamW 128 MiB，Adafactor 32 KiB，Shampoo 128 MiB（只算 $L$、$R$），`SOAP` 384 MiB，Muon 64 MiB。Adafactor 只有 AdamW 的 1/4096，Shampoo 在方阵上和 AdamW 一样大，`SOAP` 是 AdamW 的 3 倍。
      - **每步多做什么。** AdamW 和 Adafactor 都只做逐元素的运算（Adafactor 多一次外积）。Shampoo 每步把梯度左右各乘一个逆根，逆根隔一段才重算（1802.09568 v2 隔 20 到 100 步）；`SOAP` 每步把梯度和动量转进特征基、再把更新转回来，每 $f$ 步更新特征基（主要实验取 10）；Muon 每步 5 步 Newton–Schulz，见「Muon 与 MuonClip：Newton–Schulz 正交化」那一页。
      - **选哪一个。** 显存最紧时用 Adafactor，二阶矩只有行和列，也不存一阶矩；要按矩阵做预条件、又不想做特征分解时用 Muon，它只用于隐藏层的二维矩阵；能接受特征分解和 3 倍的状态时用 `SOAP`（本页的读法）。2509.02046 v3 在 0.1B 到 1.2B、数据是 `Chinchilla` 最优的 1 到 8 倍的设置下给每个优化器调好超参：Muon、`Soap` 这类矩阵类的方法在 520M 以下约快 1.3 倍，1.2B 时只剩约 1.1 倍；数据和参数之比小的时候 Muon 最好，到 8 倍以上时 `Kron` 和 `Soap` 超过它（§1）。
  - id: shampoo-scale
    type: 开放
    q: 矩阵预条件的优化器为什么没有在大模型上全面取代 AdamW？落地要付出哪些工程代价？
    a: |
      - **加速随规模变小。** 2509.02046 v3 的摘要说，最快的优化器（Muon、`Soap`）都用矩阵做预条件，但相对 AdamW 的加速从 0.1B 的 1.4 倍降到 1.2B 的 1.1 倍；它还说很多新优化器相对调好的基线的加速比宣称的小。它比的是训练结束时的 loss，每个优化器都调过超参。2409.11321 v2 的实验到 660m 为止，更大的规模这几篇论文都没有证据（本页的读法）。
      - **特征分解。** Shampoo 和 `SOAP` 要对 $L$、$R$ 做特征分解或求逆根，计算量按边长的三次方涨，只能隔若干步做一次。2309.06497 v1 的表 4（`ImageNet` 上的 `ResNet-50`，最大的块 1024）：每步都算时每步的时间比 SGD 加 Nesterov 动量多 53.1%，隔 20 步 12.80%，隔 50 步 5.15%，隔 100 步 1.98%，90 个 epoch 的验证准确率都在 77.4% 到 77.5% 之间。
      - **分布式。** 2309.06497 v1 §4.1：每个参数切成块，块的因子分给一个或几个 worker 去存和算（像 ZeRO-1 那样贪心地均衡负载），每步再用 `AllGather` 把搜索方向发给所有 worker，状态用 `DTensor` 存。摘要说，这样每步的墙钟时间最多比逐元素的自适应方法长 10%；§5 说 `ResNet-50` 训 60 个 epoch 就达到 SGD 加 Nesterov 动量 90 个 epoch 的验证准确率，步数是它的 1/1.5、墙钟时间是 1/1.35。参数本身怎样按 ZeRO 切开，见「ZeRO-1/2/3 与 FSDP」那一页。
      - **超参。** 实用的 Shampoo 要定 grafting 的方法、$\epsilon_0$、逆根的频率、从哪一步开始预条件（之前用 grafting 的方法走），2309.06497 v1 §3、§4.3 逐个讲了；`SOAP` 只比 Adam 多一个频率 $f$，这也是它的卖点。
      - **追问：怎样让 `SOAP` 便宜一些？** 2026 年的 2612.27616（1 位作者，只看了摘要）：摘要说，在 `FineWeb-Edu` 上预训练 124M 和 417M 的模型，只在一边做预条件的 `SOAP` 和调好的双边 `SOAP` 在 417M 上相差 0.003 nats 以内，优化器状态的字节数降低 68%、优化器的时间是 1/6.5；只刷新特征基前面一部分的版本在整个训练里保住了质量，它的速度优势要到宽度 4096 以上才出现，那里的证据是初步的。同年的 2611.16905（4 位作者，只看了摘要）：摘要说，`FOAM` 只在输入一侧做预条件，去掉输出一侧的 Kronecker 因子和它的特征分解，再用行乘列的统计量分解 Adam 的二阶矩；输出一侧的曲率是对角的、满足 `K-FAC` 的 Fisher 假设时这个估计精确，实测偏离 15% 到 20%。摘要说，它在 124M 到 760M 的预训练上验证 loss 追平强的 `SOAP` 和 Muon 基线，状态是 `SOAP` 的一半，墙钟时间和 Muon 同级。
papers:
  - { title: "Optimizing Neural Networks with Kronecker-factored Approximate Curvature", arxiv: "1503.05671", year: 2015 }
  - { title: "Shampoo: Preconditioned Stochastic Tensor Optimization", arxiv: "1802.09568", year: 2018 }
  - { title: "Adafactor: Adaptive Learning Rates with Sublinear Memory Cost", arxiv: "1804.04235", year: 2018 }
  - { title: "A Distributed Data-Parallel PyTorch Implementation of the Distributed Shampoo Optimizer for Training Neural Networks At-Scale", arxiv: "2309.06497", year: 2023 }
  - { title: "SOAP: Improving and Stabilizing Shampoo using Adam", arxiv: "2409.11321", year: 2024 }
  - { title: "Old Optimizer, New Norm: An Anthology", arxiv: "2409.20325", year: 2024 }
  - { title: "Fantastic Pretraining Optimizers and Where to Find Them", arxiv: "2509.02046", year: 2025 }
  - { title: "A Refresh Interval Does Not Fully Specify a Refresh Schedule: Learning-Rate-Dependent Placement in Kronecker-Preconditioned Language Model Training", arxiv: "2610.18695", year: 2026 }
  - { title: "Factored One-sided Adam-Moment for Practical and Scalable SOAP", arxiv: "2611.16905", year: 2026 }
  - { title: "Online Subspace Tracking for Kronecker Preconditioners: Partial-Refresh SOAP and Low-Rank Coupled KL-Shampoo", arxiv: "2612.27616", year: 2026 }
related: [muon, lion-sign-descent]
reviewed: false
updated: 2026-12-21
---

import Compare from '@/components/compare/Compare.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';

## 直觉

AdamW 给每个元素一个自己的步长，只看这个元素自己的梯度平方，同一个矩阵里元素之间的相关全丢掉了。全矩阵 AdaGrad 把整个矩阵摊平，存所有元素两两之间的二阶矩，一个 $4096\times4096$ 的矩阵就要 1 PiB。<mark>Shampoo 用两个小矩阵近似这个大矩阵：左因子 $L$ 累积 $GG^\top$，右因子 $R$ 累积 $G^\top G$，更新是 $L^{-1/4}GR^{-1/4}$，相当于用 $L\otimes R$ 的 $-1/4$ 次幂做预条件；Adafactor 反过来把逐元素的二阶矩压成每行、每列各一个数。</mark>

两者在一处相遇：2409.11321 证明，次幂换成 $-1/2$ 的 Shampoo 等于在 $L$、$R$ 的特征基里跑 Adafactor。`SOAP` 在这个特征基里跑完整的 Adam，二阶矩每步更新，特征基隔几步才换一次，比 Shampoo 更经得起不常做的特征分解。Shampoo 关掉累积时一步正好是 $UV^\top$，就是 Muon 的方向。

Muon 和 Newton–Schulz 迭代，见「Muon 与 MuonClip：Newton–Schulz 正交化」那一页。$\ell_\infty$ 下的最速下降和范数视角，见「Lion 与符号更新：signSGD、Lion 与最速下降的范数视角」那一页。Adam 的 $m$、$v$ 和偏差修正，见「SGD、动量与 Adam：偏差修正、ε 与 β₂」那一页。

## 图示

<Compare
  label="AdamW、Adafactor、Shampoo、SOAP、Muon：二阶矩怎样存、一个 4096 × 4096 的矩阵在 FP32 下的状态、每步额外的计算"
  corner="优化器"
  columns={[
    { label: '二阶矩怎样存', key: true },
    { label: '4096 × 4096 的状态' },
    { label: '额外的计算' },
  ]}
  rows={[
    { name: 'AdamW', cells: ['每个元素一个 $v$', '128 MiB', '无'] },
    { name: 'Adafactor', cells: ['每行、每列一个均值', '32 KiB', '一次外积'] },
    { name: 'Shampoo', cells: ['左右两个因子 $L$、$R$', '128 MiB', '隔几十步重算逆根'] },
    { name: 'SOAP', cells: ['特征基里的 $v$', '384 MiB', '每 $f$ 步换特征基'] },
    { name: 'Muon', cells: ['不存', '64 MiB', '5 步 Newton–Schulz'] },
  ]}
>
  <Fragment slot="caption">

底色突出的一列「二阶矩怎样存」决定了另外两列：存得越细，状态越大；用矩阵做预条件，就要矩阵运算。状态按 FP32（每个数 4 字节）算，不算权重本身：AdamW 存 $m$、$v$；Adafactor 只存每行、每列的均值，不存一阶矩；Shampoo 只算 $L$、$R$ 两个 $4096\times4096$ 的因子，实际的实现还存动量、grafting 的状态和算好的逆根；`SOAP` 存 $m$、$v$、$L$、$R$ 和两个特征基；Muon 只存动量。本页「手撕」一节的 `state_floats` 算这一列，测试核对了。

「额外的计算」是比逐元素的 Adam 多做的。Shampoo 每步把梯度左右各乘一个逆根，1802.09568 v2 隔 20 到 100 步才重算逆根；`SOAP` 每步把梯度和动量转进特征基、再把更新转回来，$f$ 是它的预条件频率，2409.11321 v2 的主要实验取 10；Muon 的 5 步 Newton–Schulz 每步都做。

代表结果是各篇论文自己报告的，设置各不相同。1802.09568 v2 的表 1 里 Shampoo 每步的速度和 SGD、Adam 相近，`LM1B` 上的 attention 模型每秒 3.5 步，Adam 是 4.9 步。2309.06497 v1 的分布式实现在 `ImageNet` 的 `ResNet-50` 上训 60 个 epoch，就达到 SGD 加 Nesterov 动量 90 个 epoch 的验证准确率。2409.11321 v2 在 360m、660m 的语言模型、batch 200 万 token 时，比 AdamW 迭代次数降低 40% 以上、墙钟时间降低 35% 以上。2509.02046 v3 给各个优化器分别调好超参以后，矩阵类的方法相对 AdamW 的加速在 0.1B 时约 1.4 倍，在 1.2B 时约 1.1 倍。

  </Fragment>
</Compare>

## 推导

**记号。** $W$ 是一个 $d_{\text{out}}\times d_{\text{in}}$ 的权重矩阵（$d_{\text{out}}$ 行、$d_{\text{in}}$ 列），$W_t$ 是第 $t$ 步的值，$G_t$ 是第 $t$ 步的梯度（不标步数时写 $G$），$\eta$ 是学习率。$\operatorname{vec}$ 把矩阵按行摊平，$g_t = \operatorname{vec}(G_t)$，$H_t$ 是全矩阵 AdaGrad 累积的 $d_{\text{out}}d_{\text{in}}$ 阶方阵。$L_t$、$R_t$ 是 Shampoo 的左右两个因子，$\epsilon_0$ 是它们的初值 $\epsilon_0 I$ 里的小常数（1802.09568 记作 $\epsilon$），$\otimes$ 是 Kronecker 积，$k$ 是张量的阶数，$b$ 是切块时块的边长。$G = U\Sigma V^\top$ 是奇异值分解，$\sigma$ 是一个奇异值。Adafactor 的 $S_t = G_t\odot G_t$ 是梯度逐元素的平方，$r_t$ 是它每行的均值（$d_{\text{out}}$ 维的列向量）、$c_t$ 是每列的均值（$d_{\text{in}}$ 维的行向量），各自做指数移动平均；$\hat V_t$ 是重建的二阶矩，$\Delta_t$ 是除以 $\sqrt{\hat V_t}$ 以后的更新，$\hat\beta_{2,t}$ 是随步数变的衰减系数，$\rho_t$ 是相对步长，$\alpha_t$ 是实际的步长，$\epsilon_1$、$\epsilon_2$ 是两个下限，$d$ 是裁剪的阈值，$\operatorname{RMS}$ 是所有元素的均方根，$\operatorname{mean}$ 是所有元素的均值，$\mathbf 1$ 是全 1 的向量。`SOAP` 的 $m_t$、$v_t$ 是 Adam 的一阶矩和二阶矩（形状和 $W$ 一样），$\beta_1$、$\beta_2$、$\epsilon$ 和「SGD、动量与 Adam：偏差修正、ε 与 β₂」那一页一样，$Q_L$、$Q_R$ 是 $L$、$R$ 的特征向量组成的正交阵，$G'$ 是转进这个基以后的梯度，$f$ 是隔多少步换一次基；$\lambda_i$、$\mu_j$ 是 $L$、$R$ 的特征值（AdamW 那一页的 $\lambda$ 是 weight decay，本页不用），$\operatorname{tr}$ 是迹，$\mathbb E$ 是对一批梯度取平均。Lion 那一页的 $c_t$ 是取符号之前的插值，和本页的 $c_t$ 无关。

**全矩阵 AdaGrad 和 Shampoo。** 全矩阵 AdaGrad 把整个矩阵当成一个 $d_{\text{out}}d_{\text{in}}$ 维的向量，$H_t = \sum_{s\le t} g_sg_s^\top$，更新是 $\operatorname{vec}(W_{t+1}) = \operatorname{vec}(W_t) - \eta H_t^{-1/2}g_t$。Shampoo（1802.09568 v2 算法 1）只存两个小的因子：

$$
\begin{aligned}
L_t &= L_{t-1} + G_tG_t^\top \\
R_t &= R_{t-1} + G_t^\top G_t \\
W_{t+1} &= W_t - \eta\, L_t^{-1/4}\, G_t\, R_t^{-1/4}
\end{aligned}
$$

按行摊平时 $\operatorname{vec}(AXB) = (A\otimes B^\top)\operatorname{vec}(X)$，$R_t$ 对称，对称正定矩阵的 Kronecker 积的幂等于幂的 Kronecker 积，所以

$$
\operatorname{vec}(L_t^{-1/4}G_tR_t^{-1/4}) = (L_t\otimes R_t)^{-1/4}\, g_t
$$

这是一个 $d_{\text{out}}d_{\text{in}}$ 阶的预条件，只存 $d_{\text{out}}^2 + d_{\text{in}}^2$ 个数。`K-FAC`（1503.05671）也用 Kronecker 积近似一个大矩阵，近似的是自然梯度里的 Fisher 矩阵，1802.09568 说它是此前主要的分解预条件的方法。

**不累积的一步。** $L = GG^\top = U\Sigma^2U^\top$、$R = G^\top G = V\Sigma^2V^\top$（$G$ 是满秩的方阵）时：

$$
\begin{aligned}
L^{-1/4}\,G\,R^{-1/4} &= U\Sigma^{-1/2}\,\Sigma\,\Sigma^{-1/2}V^\top \\
&= UV^\top
\end{aligned}
$$

$G$ 是长方形的时候，加上 $\epsilon_0 I$ 以后 $L^{-1/4}GR^{-1/4} = U\operatorname{diag}(\sigma/\sqrt{\sigma^2 + \epsilon_0})V^\top$（$U$、$V$ 取约化的奇异值分解），$\epsilon_0 \to 0$ 时是 $UV^\top$。

**Adafactor。** `torch` 2.12.0、2.15.0 的 `torch.optim.Adafactor`，$\hat\beta_{2,t} = 1 - t^{-0.8}$：

$$
\begin{aligned}
S_t &= G_t\odot G_t \\
r_t &= \hat\beta_{2,t}\, r_{t-1} + (1-\hat\beta_{2,t})\, S_t\mathbf 1/d_{\text{in}} \\
c_t &= \hat\beta_{2,t}\, c_{t-1} + (1-\hat\beta_{2,t})\, \mathbf 1^\top S_t/d_{\text{out}} \\
\hat V_t &= r_tc_t/\operatorname{mean}(r_t)
\end{aligned}
$$

$\Delta_t = G_t/\sqrt{\hat V_t}$，$\alpha_t = \max(\epsilon_2, \operatorname{RMS}(W_{t-1}))\,\rho_t$，$\rho_t = \min(\eta, 1/\sqrt t)$，更新是 $W_t = W_{t-1} - \alpha_t\Delta_t/\max(1, \operatorname{RMS}(\Delta_t)/d)$。二阶矩本身是秩 1 的 $ab^\top$ 时，行和是 $a(b^\top\mathbf 1)$，列和是 $(\mathbf 1^\top a)b^\top$，总和是 $(\mathbf 1^\top a)(b^\top\mathbf 1)$，行和乘列和再除以总和正好是 $ab^\top$。

**`SOAP`。** 2409.11321 v2 的算法 3，$Q_L$、$Q_R$ 每 $f$ 步换成 $L$、$R$ 的特征向量：

$$
\begin{aligned}
G' &= Q_L^\top G_t\, Q_R \\
m_t &= \beta_1 m_{t-1} + (1-\beta_1)\, G_t \\
v_t &= \beta_2 v_{t-1} + (1-\beta_2)\, G'\odot G' \\
W_t &= W_{t-1} - \eta\, Q_L\, \frac{Q_L^\top m_t\, Q_R}{\sqrt{v_t} + \epsilon}\, Q_R^\top
\end{aligned}
$$

$L$、$R$ 每步做系数为 $\beta_2$ 的指数移动平均。$Q_L$、$Q_R$ 是单位阵时就是没有偏差修正的 Adam。Claim 1 换成一批梯度的平均：$L = \mathbb E[GG^\top]$、$R = \mathbb E[G^\top G]$ 时，$G'$ 每行平方和的平均是 $\lambda_i$、每列的是 $\mu_j$，Adafactor 在这个基里把第 $(i, j)$ 个元素除以 $\sqrt{\lambda_i\mu_j/\sum_i\lambda_i}$；$\sqrt{\operatorname{tr}L}\,L^{-1/2}GR^{-1/2}$ 在这个基里做的是同一件事，因为 $\operatorname{tr}L = \sum_i\lambda_i$。

**状态。** 一个 $d_{\text{out}}\times d_{\text{in}}$ 的矩阵，不算权重本身：AdamW $2d_{\text{out}}d_{\text{in}}$ 个，Adafactor $d_{\text{out}} + d_{\text{in}}$ 个，Shampoo $d_{\text{out}}^2 + d_{\text{in}}^2$ 个（切成边长 $b$ 的块时是 $2d_{\text{out}}d_{\text{in}}$ 个），`SOAP` $2d_{\text{out}}d_{\text{in}} + 2(d_{\text{out}}^2 + d_{\text{in}}^2)$ 个，Muon $d_{\text{out}}d_{\text{in}}$ 个。

## 手撕

NumPy，本页可选：`mat_power` 是对称正定矩阵的幂（特征分解），`shampoo_step` 是 1802.09568 v2 算法 1 的一步，`adafactor_step` 照 `torch` 2.12.0、2.15.0 的 `torch.optim.Adafactor` 写（默认值照论文的算法 6），`soap_step` 是 2409.11321 v2 算法 3 里更新权重的部分，都返回新的权重和状态、不改调用者的数组。守卫用到文件开头的 `_check_matrix`、`_check_shape`、`_check_lr`、`_check_spd`、`_check_adafactor`、`_check_soap`；`SOAP` 每步更新 $L$、$R$ 的 `soap_factors`、求特征基的 `eigenbasis` 和数状态的 `state_floats` 在下面显示的部分之外，只用 `numpy` 和 `math`。本页的面试题里没有手撕题。

<AnnotatedCode src="optimization/shampoo.py" region="main" />

测试（`solutions/optimization/test_shampoo.py`）核对：`mat_power` 的幂和逆；`shampoo_step` 和照抄的算法 1（矩阵的幂按论文 §5 用奇异值分解算）走 20 步一样，一步等于 $(L\otimes R)^{-1/4}$ 乘摊平的梯度，不累积时方阵的一步就是 $UV^\top$，长方形的一步是 $U\operatorname{diag}(\sigma/\sqrt{\sigma^2 + \epsilon_0})V^\top$；`adafactor_step` 和 float64 的 `torch.optim.Adafactor`（`torch` 2.12.0、2.15.0）走 20 步一样（三种形状、四组设置），状态里只有步数和行、列，`torch` 的默认值，秩 1 的二阶矩第一步就精确还原、存均值和存和一样，相对步长和裁剪；`soap_step` 的基是单位阵时就是没有偏差修正的 Adam，两边都转时就是旋转坐标里的 Adam，动量存在原来的坐标里；Claim 1（次幂取 1/2、乘 $\sqrt{\operatorname{tr}L}$ 时 Shampoo 等于特征基里的 Adafactor，取 1/4 时不等）；`soap_factors` 和 `eigenbasis`；不改调用者的数组和守卫的两侧；计算题里状态的数。
```

页面里有几处是本页自己算或读的，不挂到论文上：全矩阵 AdaGrad 的 $2^{48}$ 个数、1 PiB 和表里五种优化器的状态（`state_floats` 的测试算过）、$4096\times16384$ 上的 2.125 倍和切块以后的 $1/32.5$（同上），$G$ 乘上 $c$ 时 $(L_t\otimes R_t)^{-1/4}$ 乘上 $1/c$ 的量纲读法，「选哪一个」的建议和「更大的规模没有证据」（页面写了「本页的读法」）。三篇 2026 年 6 月以后的论文只在追问里，都写了「只看了摘要」和作者数；2610.18695 用的是 `Mousse`，页面写明了不是 Shampoo 或 `SOAP`。`SOAP` 不登记缩写，正文、题目和答案里都放反引号，标题、summary 和速览里不出现（缩写检查会拦），表里的行名和 `label` 是组件的属性，不查。记号和 14a、Task 2 的冲突在「记号」一段说了：Adafactor 论文的 $R_t$、$C_t$（行和、列和）改写成均值 $r_t$、$c_t$，免得和 Shampoo 的 $R_t$ 冲突；Adafactor 论文的 $U_t$ 写成 $\Delta_t$，`SOAP` 论文的 $M$、$V$ 写成 $m_t$、$v_t$，免得和奇异值分解的 $U$、$V$ 冲突；Shampoo 的初值写 $\epsilon_0$，`SOAP` 分母上的 $\epsilon$ 和 sgd-momentum-adam 一样；$\lambda_i$ 是特征值（AdamW 那一页的 $\lambda$ 是 weight decay），Lion 那一页的 $c_t$ 是插值。

- [ ] **Step 9: muon、lion-sign-descent、两个 spec、README**

先建页面再改两页的 `related`：`related` 要指向已有的页面，而且必须双向，构建才过。

`src/content/topics/optimization/muon.mdx`，「直觉」第三段讲 Lion 的那一句（Task 2 写的），后面接一句指向 shampoo-soap：

原文：

```markdown
符号更新和 $\ell_\infty$ 下的最速下降，见「Lion 与符号更新：signSGD、Lion 与最速下降的范数视角」那一页。
```

改成：

```markdown
符号更新和 $\ell_\infty$ 下的最速下降，见「Lion 与符号更新：signSGD、Lion 与最速下降的范数视角」那一页。不累积的 Shampoo 为什么正好是 $UV^\top$、要满足哪些条件，以及把二阶矩存成两个 Kronecker 因子的 Shampoo、`SOAP` 和只存每行、每列的 Adafactor，见「Shampoo 与 Adafactor：Kronecker 预条件与分解的二阶矩」那一页。
```

`src/content/topics/optimization/muon.mdx`，头部的 related（Task 2 写的），在两页之间加上 shampoo-soap：

原文：

```yaml
related: [lion-sign-descent, adamw-weight-decay]
```

改成：

```yaml
related: [lion-sign-descent, shampoo-soap, adamw-weight-decay]
```

`src/content/topics/optimization/lion-sign-descent.mdx`，「直觉」第三段的最后一句（Task 2 加的），后面接一句指向 shampoo-soap：

原文：

```markdown
按奇异值而不是按坐标把更新拉平的 Muon，见「Muon 与 MuonClip：Newton–Schulz 正交化」那一页。
```

改成：

```markdown
按奇异值而不是按坐标把更新拉平的 Muon，见「Muon 与 MuonClip：Newton–Schulz 正交化」那一页。按两个 Kronecker 因子给整个矩阵做预条件的 Shampoo、`SOAP`，以及只存每行、每列二阶矩的 Adafactor，见「Shampoo 与 Adafactor：Kronecker 预条件与分解的二阶矩」那一页。
```

`src/content/topics/optimization/lion-sign-descent.mdx`，头部的 related（Task 2 改过），加上 shampoo-soap：

原文：

```yaml
related: [sgd-momentum-adam, adamw-weight-decay, muon]
```

改成：

```yaml
related: [sgd-momentum-adam, adamw-weight-decay, muon, shampoo-soap]
```

`tests/e2e/muon.spec.ts`，本页的 related 加上 shampoo-soap：

原文：

```ts
expect(related).toEqual(['lion-sign-descent', 'adamw-weight-decay']);
```

改成：

```ts
expect(related).toEqual(['lion-sign-descent', 'shampoo-soap', 'adamw-weight-decay']);
```

`tests/e2e/muon.spec.ts`，首页卡片的数交给最新一页的测试：

原文：

```ts
  await expect(page.locator('article[data-topic="muon"]')).toContainText('6 道面试题 · 含手撕');
  // 首页的「优化器与训练动态」卡片：4 个知识点、22 道题
  await page.goto('');
  await expect(page.locator('a[data-module="optimization"]')).toContainText('4 个知识点 · 22 题');
```

改成：

```ts
  await expect(page.locator('article[data-topic="muon"]')).toContainText('6 道面试题 · 含手撕');
```

`tests/e2e/lion-sign-descent.spec.ts`，本页的 related 加上 shampoo-soap：

原文：

```ts
expect(related).toEqual(['sgd-momentum-adam', 'adamw-weight-decay', 'muon']);
```

改成：

```ts
expect(related).toEqual(['sgd-momentum-adam', 'adamw-weight-decay', 'muon', 'shampoo-soap']);
```

`README.md`，手撕代码清单里 muon.py 那一条（Task 2 写的）的后面、position-encoding 的前面，插一条 shampoo.py：

原文：

```markdown
、`position-encoding/absolute_position.py`（NumPy，absolute-pos
```

改成：

```markdown
、`optimization/shampoo.py`（NumPy，可选，shampoo-soap 没有手撕题；对称正定矩阵的幂，Shampoo 的一步（1802.09568 v2 算法 1），照 `torch.optim.Adafactor` 写的 Adafactor 的一步，`SOAP` 更新权重的一步（2409.11321 v2 算法 3），`SOAP` 更新 L、R 和求特征基的两个函数，以及五种优化器的状态有几个数。测试核对矩阵的幂和逆，Shampoo 和照抄的算法 1（矩阵的幂用奇异值分解算）走 20 步一样、一步等于 (L ⊗ R)^(−1/4) 乘按行摊平的梯度、不累积时方阵的一步是 UVᵀ、长方形的一步加上 ε₀ 时是 U diag(σ/√(σ² + ε₀)) Vᵀ，Adafactor 和 float64 的 `torch.optim.Adafactor`（`torch` 2.12.0、2.15.0）走 20 步一样、状态只有步数和行、列、`torch` 的默认值、秩 1 的二阶矩第一步就精确还原、存均值和存和一样、相对步长和裁剪，`SOAP` 的基是单位阵时是没有偏差修正的 Adam、两边都转时是旋转坐标里的 Adam、动量存在原来的坐标里，2409.11321 v2 的 Claim 1（次幂取 1/2、乘 √tr L 时 Shampoo 等于特征基里的 Adafactor，取 1/4 时不等），不改调用者的数组，守卫的两侧（`np.True_` 也拒绝），计算题里状态的数）、`position-encoding/absolute_position.py`（NumPy，absolute-pos
```

- [ ] **Step 10: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/shampoo-soap.spec.ts tests/e2e/muon.spec.ts tests/e2e/lion-sign-descent.spec.ts`
Expected：`133 page(s) built`；`30 passed`，0 failed。

E2E 也要抓得住典型的错误。每次只做一处修改，`npm run build` 后跑 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/shampoo-soap.spec.ts`，看到失败后恢复（先 `cp` 到 `.superpowers/sdd/14b-logs/bak/`，看完 `cp` 回来，再 `cmp`）；最后一条改完恢复以后再 `npm run build` 一次：

- `'128 MiB', '隔几十步重算逆根'` 改成 `'384 MiB', '隔几十步重算逆根'`（`src/content/topics/optimization/shampoo-soap.mdx`，表里 Shampoo 的状态写错）：`2 failed`
- `{ label: '二阶矩怎样存', key: true },` 改成 `{ label: '二阶矩怎样存' },`（`src/content/topics/optimization/shampoo-soap.mdx`，没有突出的一列）：`2 failed`
- `{ name: 'Muon', cells:` 改成 `{ name: 'Lion', cells:`（`src/content/topics/optimization/shampoo-soap.mdx`，表里的一行换了优化器）：`2 failed`
- `'每 $f$ 步换特征基'` 改成 `'每 10 步换特征基'`（`src/content/topics/optimization/shampoo-soap.mdx`，表里的符号换成了数）：`2 failed`
- `'左右两个因子 $L$、$R$'` 改成 `'左右两个因子 L、R'`（`src/content/topics/optimization/shampoo-soap.mdx`，表里的公式写成了正文）：`2 failed`
- `每秒 3.5 步，Adam 是 4.9 步` 改成 `每秒 3.5 步，Adam 是 4.8 步`（`src/content/topics/optimization/shampoo-soap.mdx`，图注的数写错）：`2 failed`
- `Shampoo 只算 $L$、$R$ 两个 $4096\times4096$ 的因子` 改成 `Shampoo 只算 $L$、$R$ 两个 $4096\times1024$ 的因子`（`src/content/topics/optimization/shampoo-soap.mdx`，图注的公式写错）：`2 failed`
- `2509.02046 v3 给各个优化器分别调好超参以后` 改成 `2509.02046 v3 和 2611.16905 给各个优化器分别调好超参以后`（`src/content/topics/optimization/shampoo-soap.mdx`，2026 年 6 月以后的论文进了图注）：`4 failed`
- `Adafactor 只有 AdamW 的 1/4096` 改成 `Adafactor 只有 AdamW 的 1/2048`（`src/content/topics/optimization/shampoo-soap.mdx`，对比题的数写错）：`2 failed`
- `$64\times2\times1024^3$` 改成 `$64\times2\times1024^2$`（`src/content/topics/optimization/shampoo-soap.mdx`，计算题的公式写错）：`2 failed`
- `系数 0.9 的动量` 改成 `系数 0.99 的动量`（`src/content/topics/optimization/shampoo-soap.mdx`，概念题的数写错）：`2 failed`
- `$f = 80$` 改成 `$f = 100$`（`src/content/topics/optimization/shampoo-soap.mdx`，`SOAP` 那道题的公式写错）：`2 failed`
- `隔 100 步 1.98%` 改成 `隔 100 步 1.89%`（`src/content/topics/optimization/shampoo-soap.mdx`，开放题的数写错）：`2 failed`
- `{ value: "40%", label:` 改成 `{ value: "35%", label:`（`src/content/topics/optimization/shampoo-soap.mdx`，速览的数写错）：`2 failed`
- `    type: 开放` 改成 `    type: 概念`（`src/content/topics/optimization/shampoo-soap.mdx`，题型写错）：`2 failed`
- `## 手撕` 改成 `## 解法`（`src/content/topics/optimization/shampoo-soap.mdx`，可选的解法那一节换了名字）：`4 failed`
- `related: [muon, lion-sign-descent]` 改成 `related: [lion-sign-descent, muon]`（`src/content/topics/optimization/shampoo-soap.mdx`，related 的次序反了）：`2 failed`
- `    # 💡 两边各取 −1/4 次幂` 改成 `    # 两边各取 −1/4 次幂`（`solutions/optimization/shampoo.py`，追问的标记没了）：`2 failed`
- `    # @step:5 在 Shampoo 的特征基里做 Adam` 改成 `    # 在 Shampoo 的特征基里做 Adam`（`solutions/optimization/shampoo.py`，少了最后一步；去掉中间的一步会让构建报步号不连续）：`2 failed`
- `以及把二阶矩存成两个 Kronecker 因子的 Shampoo、` 改成 `以及把二阶矩存成两个因子的 Shampoo、`（`src/content/topics/optimization/muon.mdx`，muon 的指针句改了）：`2 failed`
- `按两个 Kronecker 因子给整个矩阵做预条件的 Shampoo、` 改成 `按两个因子给整个矩阵做预条件的 Shampoo、`（`src/content/topics/optimization/lion-sign-descent.mdx`，lion-sign-descent 的指针句改了）：`2 failed`

21 条都在规划时跑过，失败数和上面一样。前五条是表：Shampoo 一行的状态写错、「二阶矩怎样存」一列不再整列高亮、Muon 一行换了优化器、`SOAP` 一行的符号换成了数、格子里的公式写成了正文（表格按列取字，公式换成 KaTeX 的 `annotation` 再比）。第六、七条是图注的数和公式；第八条把 2026 年的论文放进图注（整页只许在面试题里出现窗口内的 id，图注和整页各查一次，两个项目各失败两次，所以是 4 个）。接着是四道题答案里的数和公式（Adafactor 的 1/4096、$64\times2\times1024^3$、动量的系数 0.9、$f = 80$、隔 100 步的 1.98%），速览的数、题型、`## 手撕` 换了名字（两个测试都查小节的标题，4 个）、`related` 的次序、解法的 💡 标记和步骤（去掉最后一步；去掉中间的一步会让构建报步号不连续，那是构建的检查、不算 E2E 的）、muon 和 lion-sign-descent 指过来的句子。去掉 muon 或 lion-sign-descent 的 `related` 里的本页不用试，`related` 不是双向的话构建就失败。

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  146 passed (146)`、`Tests  1443 passed (1443)`（和 Task 2 一样）；pytest `1278 passed`（多了 `test_shampoo.py` 的 17 个）；`133 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（没有这个 venv 就跳过）
Expected：`1278 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1806 passed`、`12 skipped`（本页的 spec 3 个 × 2 个项目，`samples.spec.ts` 按知识点数多 2 个；muon 的 spec 少了首页卡片的两行、测试数不变）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 198、对比 114、计算 104、开放 115、手撕 87，共 618 题（多了本页的 5 道）。

Run: `python3 -c 'import re;s=open("dist/index.html",encoding="utf-8").read();t=re.sub(r"<[^>]+>"," ",s);t=re.sub(r"\s+"," ",t);[print(m) for m in re.findall(r"(优化器与训练动态|位置编码|手撕代码) (\d+ 个知识点 · \d+ 题|待补充)",t)]'`
Expected：`('优化器与训练动态', '5 个知识点 · 27 题')`、`('位置编码', '7 个知识点 · 40 题')`、`('手撕代码', '108 个知识点 · 92 题')`（本页有「手撕」一节，没有手撕题）。

Run: `command grep -n "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少\|乘以\|单作者\|省.*倍\|慢.*倍" src/content/topics/optimization/shampoo-soap.mdx solutions/optimization/shampoo.py solutions/optimization/test_shampoo.py tests/e2e/shampoo-soap.spec.ts`
Expected：没有输出。

Run: `command grep -n '@step:[0-9]* .*：' solutions/optimization/shampoo.py`
Expected：没有输出。

本页按 id 引用的论文都在 `papers` 里，`papers` 里的每一篇正文都引到了，2026 年 6 月以后的 id 只出现在答案里：

```bash
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))))' src/content/topics/optimization/shampoo-soap.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' src/content/topics/optimization/shampoo-soap.mdx
```

Expected：`shampoo-soap.mdx [] []`，第二行 `[]`。

每句话最多一个全角冒号：

Run: `python3 .superpowers/sdd/10c-logs/colons.py src/content/topics/optimization/shampoo-soap.mdx src/content/topics/optimization/muon.mdx src/content/topics/optimization/lion-sign-descent.mdx`
Expected：没有输出。

- [ ] **Step 12: 量表、公式和代码块**

起预览：`npx astro preview --port 4399 --host 127.0.0.1`（用 `lsof -nP -t -iTCP:4399 -sTCP:LISTEN` 找到监听的 PID，`ps -o command= -p <PID>` 确认是本仓库的 `astro preview`）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs optimization/shampoo-soap/ optimization/muon/ optimization/lion-sign-descent/; done`
Expected：两种配色一样。本页 `tables=[{"cw":760,"nat":522,"slack":238}] displays=5 cut=0 minDisplaySlack=450 pageOverflow=0`（表的余量 238px，远超 30px），390 下 `pageOverflow=0 scrollingDisplays=0`；muon（`tables=[] displays=3 cut=0 minDisplaySlack=438`）和 lion-sign-descent（`displays=3 cut=0 minDisplaySlack=435`）和 Task 2 以后一样，390 下都是 `pageOverflow=0 scrollingDisplays=0`（加的句子里只有行内的 $UV^\top$）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs optimization/shampoo-soap/ optimization/muon/ optimization/lion-sign-descent/ optimization/`
Expected：1280 下四页都是 `scrollingPre=[] scrollingAc=[]`。390 下本页的 AnnotatedCode 在自己的框里多出 208px，没有别的代码块；muon（143、167px）和 lion-sign-descent（213、317px）和以前一样，不算问题（D62）；模块页是 `scrollingPre=[] scrollingAc=[]`。

Run: `ORIGIN=http://127.0.0.1:4399/ ALL=1 node .superpowers/sdd/14b-logs/scripts/slack390all.mjs optimization/shampoo-soap/`
Expected：`displays=5 min390=40`，五个式子的余量是 102、40、56、61、78px（最窄的是 $\operatorname{vec}(L_t^{-1/4}G_tR_t^{-1/4}) = (L_t\otimes R_t)^{-1/4}g_t$），没有 `LOW` 行。不累积的一步要写成两行、Adafactor 的式子要先写 $S_t = G_t\odot G_t$：写成一行时这两个式子在 390 下分别差 12px 和 2px。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/14b-logs/scripts/inlinew.mjs optimization/shampoo-soap/ optimization/muon/ optimization/lion-sign-descent/`
Expected：三页都是 `overflowing=0`（展开所有答案以后，没有行内公式伸出它所在的段落）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/14b-logs/scripts/acwide.mjs optimization/shampoo-soap/`
Expected：一个代码框，`"cw": 758`、`"sw": 758`（不滚动），`"wide": []`。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/14b-logs/scripts/tbl390.mjs optimization/shampoo-soap/`
Expected：`{"tables":[{"cw":350,"sw":522,"ox":"auto"}],"page":0}`（390 下表的框 350px、表本身 522px，在自己的框里横向滚动，页面不滚动；和 `peft-variants` 的表一样的做法）。

量完按 PID 停掉预览，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 人工看一遍**

1280 和 390、亮色和暗色各看一遍：「图示」一节只有一张表、没有空的面板，五行是 AdamW、Adafactor、Shampoo、`SOAP`、Muon，「二阶矩怎样存」一列有底色，表里的 $v$、$L$、$R$、$f$ 是公式；1280 下表不滚动，390 下表在自己的框里横向滚动、页面不滚动。图注三段，第一段说状态算了什么，第二段说额外的计算，第三段的结果各带论文的 id 和版本，没有 2026 年 6 月以后的论文。「推导」一节的五个式子在 390 下不滚动。「手撕」一节的代码从 `def mat_power` 开始、到 `soap_step` 的 `return` 结束，有 1 个 ⚠️ 和 1 个 💡。muon 和 lion-sign-descent 的「直觉」第三段多了一句指过来的话，`related` 里有本页。

- [ ] **Step 14: 提交**

```bash
git add solutions/optimization/shampoo.py solutions/optimization/test_shampoo.py src/content/topics/optimization/shampoo-soap.mdx tests/e2e/shampoo-soap.spec.ts src/content/topics/optimization/muon.mdx src/content/topics/optimization/lion-sign-descent.mdx tests/e2e/muon.spec.ts tests/e2e/lion-sign-descent.spec.ts README.md
git commit -m "feat: shampoo-soap topic, the fifth page of the optimization module, with full-matrix AdaGrad's preconditioner too large (4096^4 = 2^48 numbers, exactly 1 PiB in FP32 for a 4096 x 4096 matrix), Shampoo as 1802.09568 v2's algorithm 1 writes it (L_0 = R_0 = eps_0 I, the accumulated GG^T and G^T G, the -1/4 powers on both sides as one (L (x) R)^(-1/4) on the row-flattened gradient, -1/(2k) per mode for an order-k tensor, d_out^2 + d_in^2 numbers, roots recomputed every 20 to 100 steps and momentum 0.9 in section 6, the diagonal variant above about 1200), Shampoo without accumulation as Muon's UV^T (2409.20325 v2, with its conditions: this step's gradient only, -1/4 on both sides, no eps_0, and a rectangular G giving sigma/sqrt(sigma^2 + eps_0)), grafting and the distributed implementation of 2309.06497 v1 (section 2.4, blocks of 1024 to 8192, at most 10% more wall-clock per step, 60 epochs matching SGD with Nesterov at 90 on ResNet-50, table 4's 53.1%, 12.80%, 5.15% and 1.98% overheads at frequencies 1, 20, 50 and 100), Adafactor's factored second moment (1804.04235 v1 section 3 and algorithms 4 and 6: the rank-1 projection exact for a rank-1 second moment, no first moment, beta2_t = 1 - t^-0.8, relative steps min(1e-2, 1/sqrt t) times the parameter RMS with eps_2 = 1e-3, clipping at d = 1) and torch 2.12.0 and 2.15.0's torch.optim.Adafactor (row and column means, eps_1 = the dtype's eps used as a floor, lr capping rho_t, weight_decay 0.0 against the docstring's 1e-2), 2409.11321 v2's claim 1 (power 1/2, the sqrt(tr L) scalar and batch averages make Shampoo Adafactor in its eigenbasis) and SOAP's algorithm 3 (Adam in the rotated coordinates with the momentum kept in the original ones, the basis refreshed every f steps, 40% fewer iterations and 35% less wall-clock than AdamW at 360m and 660m with a 2m-token batch and f = 10, about 20% against Shampoo, 25% and 10% at 256k with f = 80), 2509.02046 v3's 1.4x to 1.1x from 0.1B to 1.2B, K-FAC (1503.05671) as background, and three 2026 papers only in answers (2610.18695, 2611.16905, 2612.27616); a Compare table (AdamW, Adafactor, Shampoo, SOAP, Muon by how they store the second moment, the FP32 state of a 4096 x 4096 matrix: 128 MiB, 32 KiB, 128 MiB, 384 MiB, 64 MiB, and the extra computation) with a caption giving what each state counts and each paper's result on its own setting, and an optional NumPy solution (mat_power, shampoo_step, adafactor_step, soap_step, soap_factors, eigenbasis, state_floats) tested against a line-by-line algorithm 1 with SVD powers for 20 steps, the Kronecker form, the no-accumulation step on square and wide matrices, float64 torch.optim.Adafactor for 20 steps on torch 2.12.0 and 2.15.0 (three shapes, four settings, state holding only the step and the row and column), torch's defaults, the rank-1 recovery, the relative step and clipping, SOAP with the identity basis as Adam without bias correction and rotated on both sides as Adam in the rotated coordinates, claim 1 (and its failure at power 1/4), the factors and basis, no in-place changes, the guards on both sides with np.True_, and the calc answer's state numbers (50 mutations killed on both Pythons), and E2E pinning every cell, the key column, the caption's and the answers' numbers (through the KaTeX annotation where they are formulas) and the window papers' places (21 E2E mutations killed); muon's and lion-sign-descent's intuitions point here and list it as related, the module page lists five pages and the home tile reads 5 topics and 27 questions, README lists the solution (Vitest 146 files / 1443, pytest 1278, 133 pages)"
```

---

### Task 4: optimizer-memory 的 Explorable（`OptMemoryExplorer`）

**推荐模型：** standard（三个新文件照抄；CSS 末尾追加；README 一处按原文替换）

**Files:**
- Create: `src/lib/opt-memory.ts`、`src/components/viz/OptMemoryExplorer.tsx`、`tests/unit/opt-memory.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `omx__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`Explorable`、`Board`、全站的联动高亮；`src/lib/zero.ts` 的 `BYTES_PER_PARAM`（只读，不改它的导出；`tests/unit/zero.test.ts` 按它算出的 16、7、5.5、4 字节固定了它，本任务的单元测试也钉了 `{ param: 2, grad: 2, optim: 12 }`）。
- Produces：
  - `src/lib/opt-memory.ts`：设定 `OM_PARTS`（`param`、`grad`、`master`、`m`、`v`、`extra`）、`OM_OPTS`（`AdamW`、`8-bit AdamW`、`GaLore`、`Lion / Muon`、`Adafactor`、`SGD`）、`OM_RANKS`（128、256、512、1024、2048）、`OM_MASTER`（`FP32`、`不存`）、`OM_INIT`（`{ master: 0, r: 3 }`：存 FP32 的主参数，r = 1024）、`OM_DIM`（4096）、`OM_BLOCK`（2048）、`OM_FP32`（`BYTES_PER_PARAM.optim / 3`，即 4）；`omBytes(opt, master, r)`（各部分的字节）、`omTotal`、`omState(opt, r)`（m、v 和其他，不含主参数）、`omFmt`（最多三位小数，去掉末尾的 0）、`omPct`（百分数，最多四位小数）、`omReadouts(master, r)`（`master`、`adamw`、`fp32`、`int8`、`scale`、`r`、`each`、`ratio`、`totals`）；几何 `OMX`、`omxX`、`omxY`、`omSegments(opt, master, r)`（从左往右的段，0 字节的不画）。坏的参数抛整句（优化器的序号不是 0 到 5 的整数，主参数开关不是 0 或 1，r 不是五档之一，字节或比例是负数或不是有限数，横坐标出了 0 到 16）。
  - `src/components/viz/OptMemoryExplorer.tsx`：命名导出 `OptMemoryPlot({ master, r })`（`r` 是秩本身，不是滑块的档）、默认导出 `OptMemoryExplorer`（页面里用 `client:visible`），两个滑块的参数导出成 `OM_PARAMS`。滑块的 key 是 `w`、`r`，名字是「主参数」「GaLore 的 r」。
  - 联动 key：`master`（六根条的主参数段和第一行读数）、`moments`（AdamW、8-bit AdamW、Lion / Muon、Adafactor 的状态段和第二行读数）、`galore`（GaLore 那根条的 m、v 和投影矩阵和第三行读数）。Task 5 的解法不挂这三个 key（解法是按块量化和 BF16 的舍入，和图的字节账是两件事），页面的正文也不挂。
  - 类名（Task 5 的 E2E 用）：`omx`（`data-master`、`data-r`）、`omx__title`、`omx__label`、`omx__total`、`omx__bf16`、`omx__master`、`omx__moments`、`omx__galore`、`omx__seg`（`--param`、`--grad`、`--master`、`--m`、`--v`、`--extra`，带 `data-opt`、`data-b`）、`omx__axis`、`omx__tick`、`omx__key`、`omx__pair`（`--bf16`、`--master`、`--m`、`--v`、`--extra`）、`omx__swatch`、`omx__name`、`omx__read`、`omx__row-read`、`omx__note`，读数的 `b[data-v]`（`master`、`adamw`、`fp32`、`int8`、`scale`、`r`、`each`、`ratio`）。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/opt-memory.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import OptMemoryExplorer, { OM_PARAMS, OptMemoryPlot } from '../../src/components/viz/OptMemoryExplorer';
import { OM_BLOCK, OM_DIM, OM_FP32, OM_INIT, OM_MASTER, OM_OPTS, OM_PARTS, OM_RANKS, OMX, omBytes, omFmt, omPct, omReadouts, omSegments, omState, omTotal, omxX, omxY } from '../../src/lib/opt-memory';
import { BYTES_PER_PARAM } from '../../src/lib/zero';

const render = (master: number, r: number) => renderToStaticMarkup(<OptMemoryPlot master={master} r={r} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const parts = (opt: number, master: number, r: number) => {
  const b = omBytes(opt, master, r);
  return OM_PARTS.map((p) => b[p]).join(' ');
};

describe('the bytes per parameter of six optimizers', () => {
  it('the settings, the sliders’ start, and FP32 read from zero.ts', () => {
    expect(OM_PARTS).toEqual(['param', 'grad', 'master', 'm', 'v', 'extra']);
    expect(OM_OPTS).toEqual(['AdamW', '8-bit AdamW', 'GaLore', 'Lion / Muon', 'Adafactor', 'SGD']);
    expect(OM_RANKS).toEqual([128, 256, 512, 1024, 2048]);
    expect(OM_MASTER).toEqual(['FP32', '不存']);
    expect(OM_INIT).toEqual({ master: 0, r: 3 });
    expect([OM_DIM, OM_BLOCK, OM_FP32]).toEqual([4096, 2048, 4]);
    // zero-fsdp 的 16 字节：参数 2、梯度 2、优化器状态 12，本图的 AdamW 正好是它
    expect(BYTES_PER_PARAM).toEqual({ param: 2, grad: 2, optim: 12 });
    expect(omTotal(0, 0, 1024)).toBe(BYTES_PER_PARAM.param + BYTES_PER_PARAM.grad + BYTES_PER_PARAM.optim);
  });

  it('every part of every bar with the FP32 master copy, at r = 1024', () => {
    // 次序：参数、梯度、主参数、m、v、其他；都是 2 的幂的分数，在浮点里是精确的，用 toBe
    expect(OM_OPTS.map((_, i) => parts(i, 0, 1024))).toEqual(['2 2 4 4 4 0', '2 2 4 1 1 0.00390625', '2 2 4 1 1 1', '2 2 4 4 0 0', '2 2 4 0 0.001953125 0', '2 2 4 0 0 0']);
    expect(OM_OPTS.map((_, i) => omTotal(i, 0, 1024))).toEqual([16, 10.00390625, 11, 12, 8.001953125, 8]);
    // 不存主参数：每根条少 4 字节
    expect(OM_OPTS.map((_, i) => omTotal(i, 1, 1024))).toEqual([12, 6.00390625, 7, 8, 4.001953125, 4]);
    expect(omBytes(5, 1, 128)).toEqual({ param: 2, grad: 2, master: 0, m: 0, v: 0, extra: 0 });
  });

  it('8-bit: one byte for each moment and one FP32 scale per 2048 values; Adafactor: a row and a column of 4096', () => {
    const q = omBytes(1, 0, 1024);
    expect(q.extra).toBe((2 * 4) / 2048);
    // 不算缩放就少 0.0039 字节：合计 10.004 变成 10
    expect(omFmt(omTotal(1, 0, 1024) - q.extra)).toBe('10');
    expect(omBytes(4, 0, 1024).v).toBe((4 * (4096 + 4096)) / (4096 * 4096));
    // 和 r 无关
    for (const r of OM_RANKS) {
      expect(omBytes(1, 0, r)).toEqual(q);
      expect(omBytes(4, 0, r).v).toBe(1 / 512);
    }
  });

  it('GaLore: m, v and the projector each 4r/4096 bytes, the state 12r/4096, at most 3/4 of AdamW’s', () => {
    expect(OM_RANKS.map((r) => parts(2, 0, r))).toEqual(['2 2 4 0.125 0.125 0.125', '2 2 4 0.25 0.25 0.25', '2 2 4 0.5 0.5 0.5', '2 2 4 1 1 1', '2 2 4 2 2 2']);
    expect(OM_RANKS.map((r) => omState(2, r))).toEqual([0.375, 0.75, 1.5, 3, 6]);
    expect(OM_RANKS.map((r) => omState(2, r) / omState(0, r))).toEqual([0.046875, 0.09375, 0.1875, 0.375, 0.75]);
    // r 翻倍状态也翻倍；r = 2048 时也只有 AdamW 的状态（8 字节）的 3/4
    for (let i = 1; i < 5; i++) expect(omState(2, OM_RANKS[i])).toBe(2 * omState(2, OM_RANKS[i - 1]));
    expect(omState(0, 1024)).toBe(8);
    expect(OM_RANKS.map((r) => omTotal(2, 0, r))).toEqual([8.375, 8.75, 9.5, 11, 14]);
  });

  it('the guards on both sides', () => {
    for (const bad of [-1, 6, 2.5, NaN]) expect(() => omBytes(bad, 0, 1024)).toThrow(`the optimizer index is an integer in [0, 5], got ${bad}`);
    for (const ok of [0, 5]) expect(() => omBytes(ok, 0, 1024)).not.toThrow();
    for (const bad of [-1, 2, 0.5, NaN]) expect(() => omBytes(0, bad, 1024)).toThrow(`the master switch is 0 or 1, got ${bad}`);
    for (const bad of [64, 127, 129, 4096, 1000, NaN]) expect(() => omBytes(0, 0, bad)).toThrow(`the rank is one of 128, 256, 512, 1024, 2048, got ${bad}`);
    for (const ok of [128, 2048]) expect(() => omBytes(2, 1, ok)).not.toThrow();
    expect(() => omTotal(6, 0, 1024)).toThrow('the optimizer index is an integer in [0, 5], got 6');
    expect(() => omState(2, 4096)).toThrow('the rank is one of 128, 256, 512, 1024, 2048, got 4096');
  });

  it('the formats: at most three decimals for bytes, an exact percentage for ratios', () => {
    expect([16, 10.00390625, 8.001953125, 0.00390625, 0.001953125, 8.375, 0.125, 0].map(omFmt)).toEqual(['16', '10.004', '8.002', '0.004', '0.002', '8.375', '0.125', '0']);
    expect([0.046875, 0.09375, 0.1875, 0.375, 0.75, 1].map(omPct)).toEqual(['4.6875%', '9.375%', '18.75%', '37.5%', '75%', '100%']);
    for (const bad of [-1e-9, NaN, Infinity]) expect(() => omFmt(bad)).toThrow(`a non-negative finite number of bytes, got ${bad}`);
    for (const bad of [-1e-9, NaN, Infinity]) expect(() => omPct(bad)).toThrow(`a non-negative finite ratio, got ${bad}`);
  });

  it('the readouts at every setting', () => {
    expect(omReadouts(0, 1024)).toEqual({ master: 'FP32，4\u00a0字节', adamw: '16\u00a0字节', fp32: '4\u00a0字节', int8: '1\u00a0字节', scale: '0.004\u00a0字节', r: '1024', each: '1\u00a0字节', ratio: '37.5%', totals: ['16', '10.004', '11', '12', '8.002', '8'] });
    expect(omReadouts(1, 128)).toEqual({ master: '不存', adamw: '12\u00a0字节', fp32: '4\u00a0字节', int8: '1\u00a0字节', scale: '0.004\u00a0字节', r: '128', each: '0.125\u00a0字节', ratio: '4.6875%', totals: ['12', '6.004', '4.375', '8', '4.002', '4'] });
    const line = (master: number) => OM_RANKS.map((r) => `${omReadouts(master, r).each}/${omReadouts(master, r).ratio}/${omReadouts(master, r).totals[2]}`).join(' ');
    expect(line(0)).toBe('0.125\u00a0字节/4.6875%/8.375 0.25\u00a0字节/9.375%/8.75 0.5\u00a0字节/18.75%/9.5 1\u00a0字节/37.5%/11 2\u00a0字节/75%/14');
    expect(line(1)).toBe('0.125\u00a0字节/4.6875%/4.375 0.25\u00a0字节/9.375%/4.75 0.5\u00a0字节/18.75%/5.5 1\u00a0字节/37.5%/7 2\u00a0字节/75%/10');
    // 每个读数在每个设定上都离进位的中点远：字节乘 1000 要么是整数（精确），要么离 .5 在末位的 0.4 以外（最近的是 10.00390625 的 0.40625）；比例乘 10⁶ 是整数
    for (const master of [0, 1])
      for (const r of OM_RANKS) {
        const xs = OM_OPTS.flatMap((_, i) => [omTotal(i, master, r), ...Object.values(omBytes(i, master, r))]);
        for (const x of xs) {
          const f = x * 1000 - Math.floor(x * 1000);
          expect(f === 0 || Math.abs(f - 0.5) > 0.4, `${x}`).toBe(true);
        }
        expect(Number.isInteger((omState(2, r) / omState(0, r)) * 1e6)).toBe(true);
      }
    expect(() => omReadouts(2, 1024)).toThrow('the master switch is 0 or 1, got 2');
    expect(() => omReadouts(0, 100)).toThrow('the rank is one of 128, 256, 512, 1024, 2048, got 100');
  });
});

describe('OptMemoryPlot', () => {
  it('the geometry helpers, with their guards and the layout', () => {
    expect([omxX(0), omxX(1), omxX(4), omxX(10.00390625), omxX(16)]).toEqual([84, 101, 152, 254.07, 356]);
    expect([0, 1, 5].map(omxY)).toEqual([20, 42, 130]);
    for (const bad of [-0.01, 16.01, NaN]) expect(() => omxX(bad)).toThrow(`bytes in [0, 16], got ${bad}`);
    expect(() => omxY(6)).toThrow('the optimizer index is an integer in [0, 5], got 6');
    // 最长的名字「8-bit AdamW」（10px，约宽 58）在条的左边、离画板左边还有 10 以上；最长的合计 16 在 356 右边 4，约宽 12，离画板右边还有 28
    expect(OMX.LABEL_X - 58).toBeGreaterThanOrEqual(10);
    expect(OMX.X0 - OMX.LABEL_X).toBeGreaterThanOrEqual(6);
    expect(omxX(16) + 4 + 12 + 20).toBeLessThanOrEqual(OMX.W);
    // 最后一根条的下边在横轴上面；刻度的字框（9px，约高 10.8）在横轴的短线下面；名字比刻度低 12，图例比名字低 16，图例的字框离画板的下边还要 2
    expect(omxY(5) + OMX.BAR_H).toBeLessThan(OMX.AXIS_Y);
    expect(OMX.TICK_Y - 9).toBeGreaterThan(OMX.AXIS_Y + 3);
    expect(OMX.NAME_Y - OMX.TICK_Y).toBeGreaterThanOrEqual(12);
    expect(OMX.LEGEND_Y - OMX.NAME_Y).toBeGreaterThanOrEqual(16);
    expect(OMX.LEGEND_Y + 2.7 + 2).toBeLessThanOrEqual(OMX.H);
  });

  it('the segments of a bar, left to right, without the empty ones', () => {
    expect(omSegments(0, 0, 1024).map((s) => `${s.part}:${s.x}+${s.w}`)).toEqual(['param:84+34', 'grad:118+34', 'master:152+68', 'm:220+68', 'v:288+68']);
    expect(omSegments(1, 0, 1024).map((s) => `${s.part}:${s.x}+${s.w}`)).toEqual(['param:84+34', 'grad:118+34', 'master:152+68', 'm:220+17', 'v:237+17', 'extra:254+0.07']);
    expect(omSegments(2, 1, 256).map((s) => `${s.part}:${s.x}+${s.w}`)).toEqual(['param:84+34', 'grad:118+34', 'm:152+4.25', 'v:156.25+4.25', 'extra:160.5+4.25']);
    expect(omSegments(4, 0, 1024).map((s) => `${s.part}:${s.x}+${s.w}`)).toEqual(['param:84+34', 'grad:118+34', 'master:152+68', 'v:220+0.03']);
    expect(omSegments(5, 1, 128).map((s) => s.part)).toEqual(['param', 'grad']);
    expect(omSegments(3, 0, 1024).map((s) => s.bytes)).toEqual([2, 2, 4, 4]);
  });

  it('the labels, the totals at the bars’ ends, the axis and its ticks', () => {
    const h = render(0, 1024);
    expect(h).toContain('<text class="omx__title" x="84" y="12">每个参数占的字节</text>');
    expect([...h.matchAll(/class="omx__label" x="78" y="([^"]+)" text-anchor="end">([^<]*)</g)].map((m) => `${m[2]}@${m[1]}`)).toEqual(['AdamW@30.5', '8-bit AdamW@52.5', 'GaLore@74.5', 'Lion / Muon@96.5', 'Adafactor@118.5', 'SGD@140.5']);
    expect([...h.matchAll(/class="omx__total" x="([^"]+)" y="([^"]+)">([^<]*)</g)].map((m) => `${m[3]}@${m[1]},${m[2]}`)).toEqual(['16@360,30.5', '10.004@258.07,52.5', '11@275,74.5', '12@292,96.5', '8.002@224.03,118.5', '8@224,140.5']);
    expect([...render(1, 128).matchAll(/class="omx__total" x="([^"]+)" y="[^"]+">([^<]*)</g)].map((m) => `${m[2]}@${m[1]}`)).toEqual(['12@292', '6.004@190.07', '4.375@162.38', '8@224', '4.002@156.03', '4@156']);
    expect(h).toContain('<line class="omx__axis" x1="84" y1="147" x2="356" y2="147"></line>');
    expect([...h.matchAll(/<line class="omx__axis" x1="([^"]+)" y1="147" x2="[^"]+" y2="150"><\/line><text class="omx__tick" x="[^"]+" y="161" text-anchor="middle">([^<]*)</g)].map((m) => `${m[2]}@${m[1]}`)).toEqual(['0@84', '4@152', '8@220', '12@288', '16@356']);
    expect(h).toContain('<text class="omx__tick" x="220" y="173" text-anchor="middle">每个参数的字节</text>');
  });

  it('the groups: BF16 outside any, the master copies, the moments of four bars, GaLore’s state', () => {
    const rect = (i: number, s: ReturnType<typeof omSegments>[number]) => `<rect class="omx__seg omx__seg--${s.part}" data-opt="${i}" data-b="${s.bytes}" x="${s.x}" y="${omxY(i)}" width="${s.w}" height="14"></rect>`;
    const of = (master: number, r: number, bars: number[], ps: string[]) => bars.flatMap((i) => omSegments(i, master, r).filter((s) => ps.includes(s.part)).map((s) => rect(i, s))).join('');
    for (const [master, r] of [[0, 1024], [1, 128], [0, 2048], [1, 512]]) {
      const h = render(master, r);
      const st = ['m', 'v', 'extra'];
      expect(h).toContain(
        `<g class="omx__bf16">${of(master, r, [0, 1, 2, 3, 4, 5], ['param', 'grad'])}</g><g class="omx__master" data-hl="master">${of(master, r, [0, 1, 2, 3, 4, 5], ['master'])}</g><g class="omx__moments" data-hl="moments">${of(master, r, [0, 1, 3, 4], st)}</g><g class="omx__galore" data-hl="galore">${of(master, r, [2], st)}</g>`,
      );
      expect(count(h, /class="omx__seg omx__seg--master"/g)).toBe(master === 0 ? 6 : 0);
      expect(count(h, /class="omx__seg omx__seg--param" data-opt/g)).toBe(6);
      expect(count(h, /class="omx__seg omx__seg--grad"/g)).toBe(6);
    }
    // 几段的位置：AdamW 的 v 从 288 画到 356；GaLore r = 2048 时 m 从 220 画 34
    expect(render(0, 1024)).toContain('<rect class="omx__seg omx__seg--v" data-opt="0" data-b="4" x="288" y="20" width="68" height="14"></rect>');
    expect(render(0, 2048)).toContain('<rect class="omx__seg omx__seg--m" data-opt="2" data-b="2" x="220" y="64" width="34" height="14"></rect>');
    expect(render(1, 128)).toContain('<g class="omx__master" data-hl="master"></g>');
  });

  it('the legend pairs, and each key on one figure group and one readout row', () => {
    const h = render(0, 1024);
    expect(h).toContain(
      '<g class="omx__key"><g class="omx__pair omx__pair--bf16"><rect class="omx__swatch omx__seg omx__seg--param" x="4" y="181" width="10" height="8"></rect><text class="omx__name" x="18" y="189">BF16 参数、梯度</text></g><g class="omx__pair omx__pair--master"><rect class="omx__swatch omx__seg omx__seg--master" x="106" y="181" width="10" height="8"></rect><text class="omx__name" x="120" y="189">主参数</text></g><g class="omx__pair omx__pair--m"><rect class="omx__swatch omx__seg omx__seg--m" x="158" y="181" width="10" height="8"></rect><text class="omx__name" x="172" y="189">一阶矩 m</text></g><g class="omx__pair omx__pair--v"><rect class="omx__swatch omx__seg omx__seg--v" x="226" y="181" width="10" height="8"></rect><text class="omx__name" x="240" y="189">二阶矩 v</text></g><g class="omx__pair omx__pair--extra"><rect class="omx__swatch omx__seg omx__seg--extra" x="294" y="181" width="10" height="8"></rect><text class="omx__name" x="308" y="189">缩放、投影矩阵</text></g></g>',
    );
    for (const [master, r] of [[0, 1024], [1, 128], [0, 2048]]) {
      const x = render(master, r);
      for (const key of ['master', 'moments', 'galore']) expect(count(x, new RegExp(`data-hl="${key}"`, 'g'))).toBe(2);
      expect(count(x, /data-hl=/g)).toBe(6);
      expect(x).not.toContain('<!--');
    }
  });

  it('the readout rows carry their keys and the numbers, and the aria-label says the same', () => {
    const h = render(0, 1024);
    expect(['master', 'adamw', 'fp32', 'int8', 'scale', 'r', 'each', 'ratio'].map((k) => v(h, k))).toEqual(['FP32，4\u00a0字节', '16\u00a0字节', '4\u00a0字节', '1\u00a0字节', '0.004\u00a0字节', '1024', '1\u00a0字节', '37.5%']);
    expect(h).toContain('<p class="omx__row-read" data-hl="master">主参数 <b data-v="master">FP32，4\u00a0字节</b>：AdamW 合计 <b data-v="adamw">16\u00a0字节</b></p>');
    expect(h).toContain('<p class="omx__row-read" data-hl="moments">AdamW 的 m、v 各 <b data-v="fp32">4\u00a0字节</b>；8-bit 的各 <b data-v="int8">1\u00a0字节</b>，每 2048\u00a0个数一个缩放，共 <b data-v="scale">0.004\u00a0字节</b></p>');
    expect(h).toContain('<p class="omx__row-read" data-hl="galore">GaLore，r = <b data-v="r">1024</b>：m、v 和投影矩阵各 <b data-v="each">1\u00a0字节</b>，状态是 AdamW 的 <b data-v="ratio">37.5%</b></p>');
    expect(h).toContain('aria-label="每个参数占的字节，主参数按 FP32 存，GaLore 的 r = 1024：AdamW 16，8-bit AdamW 10.004，GaLore 11，Lion / Muon 12，Adafactor 8.002，SGD 8"');
    expect(h).toContain('<div class="omx" data-master="0" data-r="1024">');
    // 三行的次序：主参数、两个矩、GaLore
    expect([...h.matchAll(/<p class="omx__row-read" data-hl="(\w+)"/g)].map((m) => m[1])).toEqual(['master', 'moments', 'galore']);
    const c = render(1, 128);
    expect(['master', 'adamw', 'r', 'each', 'ratio'].map((k) => v(c, k))).toEqual(['不存', '12\u00a0字节', '128', '0.125\u00a0字节', '4.6875%']);
    expect(c).toContain('<p class="omx__row-read" data-hl="master">主参数 <b data-v="master">不存</b>，更新直接写进 BF16 的参数：AdamW 合计 <b data-v="adamw">12\u00a0字节</b></p>');
    expect(c).toContain('aria-label="每个参数占的字节，主参数不存，GaLore 的 r = 128：AdamW 12，8-bit AdamW 6.004，GaLore 4.375，Lion / Muon 8，Adafactor 4.002，SGD 4"');
    expect(c).toContain('<div class="omx" data-master="1" data-r="128">');
  });

  it('the explorer starts with the FP32 master copy and r = 1024, with the two slider labels and the note', () => {
    const html = renderToStaticMarkup(<OptMemoryExplorer />);
    expect(html).toContain('<figure class="viz-explorable" aria-label="每个参数占几个字节：切换要不要 FP32 的主参数、拖动 GaLore 的 r，看六种优化器的显存账">');
    expect(html).toContain(
      '<p class="omx__note">示意：按混合精度训练算，BF16 的参数和梯度各 2 字节，主参数和优化器状态按 FP32、每个数 4 字节，AdamW 合计 16 字节。8-bit AdamW 的 m、v 各 1 字节，每 2048 个数一个缩放，缩放按 FP32 算（论文没写缩放存成什么）。GaLore 和 Adafactor 的状态和矩阵的形状有关，这里按一个 4096 × 4096 的矩阵算：GaLore 存投影以后 r × 4096 的 m、v 和 4096 × r 的投影矩阵，都按 FP32；Adafactor 只存每行、每列一个二阶矩的均值，不带动量。Lion 和 Muon 只存一个动量（Muon 的非二维参数用 AdamW，这里不算）；SGD 不带动量。激活值不在图里。图里的数都按这些设定精确算出。</p>',
    );
    expect([...html.matchAll(/<span>([^<]*)<\/span>/g)].map((m) => m[1])).toEqual(['主参数', 'GaLore 的 r']);
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((m) => m[1])).toEqual(['FP32', '1024']);
    expect(html).toContain('<div class="omx" data-master="0" data-r="1024">');
    expect(html).not.toContain('<!--');
  });

  it('OM_PARAMS: the master switch and the rank slider, with every step’s format', () => {
    expect(OM_PARAMS.some((q) => 'step' in q)).toBe(false);
    expect(OM_PARAMS.map((q) => [q.key, q.label, q.min, q.max, q.initial])).toEqual([
      ['w', '主参数', 0, 1, 0],
      ['r', 'GaLore 的 r', 0, 4, 3],
    ]);
    expect([0, 1].map((i) => OM_PARAMS[0].format(i))).toEqual(['FP32', '不存']);
    expect([0, 1, 2, 3, 4].map((i) => OM_PARAMS[1].format(i))).toEqual(['128', '256', '512', '1024', '2048']);
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/opt-memory.test.tsx`
Expected：失败，报找不到 `../../src/components/viz/OptMemoryExplorer`（文件还不存在）。

- [ ] **Step 3: 每个参数的字节、读数和几何**

新建 `src/lib/opt-memory.ts`：

```ts
import { BYTES_PER_PARAM } from './zero';

/**
 * optimizer-memory 的图的设定：混合精度训练里每个参数占几个字节。BF16 的参数和梯度各 2 字节，主参数和优化器状态按 FP32、每个数 4 字节。
 * AdamW 合计 2 + 2 + 4 + 4 + 4 = 16，和 src/lib/zero.ts 的 BYTES_PER_PARAM（参数 2、梯度 2、优化器状态 12）一致，这里直接读它、不另写一份。
 * 8-bit AdamW（2110.02861）的 m、v 各 1 字节，每 2048 个数一个缩放；论文没写缩放存成什么，这里按 FP32 算（本页的取法）。
 * GaLore（2403.03507）和 Adafactor 的状态和矩阵的形状有关，这里按一个 4096 × 4096 的矩阵算：GaLore 存投影以后 r × 4096 的 m、v 和 4096 × r 的投影矩阵（都按 FP32），
 * Adafactor 只存每行、每列一个二阶矩的均值，不带动量。Lion 和 Muon 只存一个动量；SGD 不带动量，什么状态都不存。
 */
export type OmPart = 'param' | 'grad' | 'master' | 'm' | 'v' | 'extra';
export const OM_PARTS: readonly OmPart[] = ['param', 'grad', 'master', 'm', 'v', 'extra'];
export const OM_OPTS: readonly string[] = ['AdamW', '8-bit AdamW', 'GaLore', 'Lion / Muon', 'Adafactor', 'SGD'];
/** GaLore 的秩 r 的五档 */
export const OM_RANKS: readonly number[] = [128, 256, 512, 1024, 2048];
/** 主参数开关的两档：0 是存一份 FP32 的主参数，1 是不存、更新直接写进 BF16 的参数 */
export const OM_MASTER: readonly string[] = ['FP32', '不存'];
/** 两个滑块的初值：存 FP32 的主参数，r = 1024（OM_RANKS 的第 3 档，0 起） */
export const OM_INIT = { master: 0, r: 3 } as const;
/** 矩阵是 OM_DIM × OM_DIM */
export const OM_DIM = 4096;
/** 8-bit 量化每块的个数 */
export const OM_BLOCK = 2048;
/** FP32 一个数的字节：zero.ts 的优化器状态 12 字节是主参数、m、v 各一个 FP32 */
export const OM_FP32 = BYTES_PER_PARAM.optim / 3;

function checkOpt(opt: number) {
  if (!(Number.isInteger(opt) && opt >= 0 && opt <= 5)) throw new Error(`the optimizer index is an integer in [0, 5], got ${opt}`);
}
function checkMaster(master: number) {
  if (!(master === 0 || master === 1)) throw new Error(`the master switch is 0 or 1, got ${master}`);
}
function checkRank(r: number) {
  if (!OM_RANKS.includes(r)) throw new Error(`the rank is one of 128, 256, 512, 1024, 2048, got ${r}`);
}

/** 第 opt 种优化器每个参数各部分的字节：参数、梯度、主参数、m、v、其他（8-bit 的缩放、GaLore 的投影矩阵） */
export function omBytes(opt: number, master: number, r: number): Record<OmPart, number> {
  checkOpt(opt);
  checkMaster(master);
  checkRank(r);
  const b: Record<OmPart, number> = { param: BYTES_PER_PARAM.param, grad: BYTES_PER_PARAM.grad, master: master === 0 ? OM_FP32 : 0, m: 0, v: 0, extra: 0 };
  if (opt === 0) {
    b.m = OM_FP32;
    b.v = OM_FP32;
  } else if (opt === 1) {
    b.m = 1;
    b.v = 1;
    b.extra = (2 * OM_FP32) / OM_BLOCK;
  } else if (opt === 2) {
    const each = (OM_FP32 * r) / OM_DIM;
    b.m = each;
    b.v = each;
    b.extra = each;
  } else if (opt === 3) {
    b.m = OM_FP32;
  } else if (opt === 4) {
    b.v = (OM_FP32 * 2 * OM_DIM) / (OM_DIM * OM_DIM);
  }
  return b;
}

/** 每个参数合计的字节 */
export function omTotal(opt: number, master: number, r: number): number {
  const b = omBytes(opt, master, r);
  return OM_PARTS.reduce((s, p) => s + b[p], 0);
}

/** 优化器状态的字节：m、v 和其他，不含主参数 */
export function omState(opt: number, r: number): number {
  const b = omBytes(opt, 0, r);
  return b.m + b.v + b.extra;
}

/** 字节的写法：最多三位小数，末尾的 0 去掉（10.00390625 写成「10.004」，11 写成「11」） */
export function omFmt(x: number): string {
  if (!(x >= 0 && Number.isFinite(x))) throw new Error(`a non-negative finite number of bytes, got ${x}`);
  return String(Number(x.toFixed(3)));
}

/** 比例的写法：百分数，最多四位小数（图里的比例都是 2 的幂的分数，写出来是精确的，「4.6875」「37.5」） */
export function omPct(x: number): string {
  if (!(x >= 0 && Number.isFinite(x))) throw new Error(`a non-negative finite ratio, got ${x}`);
  return `${Number((x * 100).toFixed(4))}%`;
}

/** OptMemoryExplorer 的读数：主参数、AdamW 的合计、两个矩的字节、8-bit 的缩放、GaLore 的 r、它的 m、v 和投影矩阵各几字节、它的状态是 AdamW 的几成，以及六根条的合计；数和「字节」之间是不换行的空格 */
export function omReadouts(master: number, r: number) {
  checkMaster(master);
  checkRank(r);
  return {
    master: master === 0 ? 'FP32，4\u00a0字节' : '不存',
    adamw: `${omFmt(omTotal(0, master, r))}\u00a0字节`,
    fp32: `${omFmt(OM_FP32)}\u00a0字节`,
    int8: `${omFmt(omBytes(1, master, r).m)}\u00a0字节`,
    scale: `${omFmt(omBytes(1, master, r).extra)}\u00a0字节`,
    r: String(r),
    each: `${omFmt(omBytes(2, master, r).m)}\u00a0字节`,
    ratio: omPct(omState(2, r) / omState(0, r)),
    totals: OM_OPTS.map((_, i) => omFmt(omTotal(i, master, r))),
  };
}

/** 图的几何：每种优化器一根横条，横轴是每个参数的字节，0 到 16，每字节 17 */
export const OMX = {
  W: 400,
  H: 194,
  LABEL_X: 78,
  X0: 84,
  BAR_W: 272,
  BMAX: 16,
  TITLE_Y: 12,
  Y0: 20,
  ROW: 22,
  BAR_H: 14,
  AXIS_Y: 147,
  TICK_Y: 161,
  NAME_Y: 173,
  LEGEND_Y: 189,
} as const;

/** 字节 b 的横坐标 */
export function omxX(b: number): number {
  if (!(b >= 0 && b <= OMX.BMAX)) throw new Error(`bytes in [0, 16], got ${b}`);
  return Number((OMX.X0 + (b * OMX.BAR_W) / OMX.BMAX).toFixed(2));
}
/** 第 i 根条的上边 */
export function omxY(i: number): number {
  checkOpt(i);
  return OMX.Y0 + i * OMX.ROW;
}

export interface OmSeg {
  part: OmPart;
  bytes: number;
  x: number;
  w: number;
}
/** 第 opt 根条的各段：按参数、梯度、主参数、m、v、其他的次序从左往右排，0 字节的段不画 */
export function omSegments(opt: number, master: number, r: number): OmSeg[] {
  const b = omBytes(opt, master, r);
  const out: OmSeg[] = [];
  let at = 0;
  for (const part of OM_PARTS) {
    if (b[part] === 0) continue;
    const x = omxX(at);
    at += b[part];
    out.push({ part, bytes: b[part], x, w: Number((omxX(at) - x).toFixed(2)) });
  }
  return out;
}
```

图里的数都是 2 的幂的分数（4、1、4/2048、4r/4096、8/4096²），在浮点里是精确的，单元测试用 `toBe` 比；比例写成百分数时最多四位小数，也是精确的（4.6875%、9.375%、18.75%、37.5%、75%）。每个读数离四舍五入的中点都远，单元测试在每个设定上查：字节乘 1000 要么是整数，要么离 .5 在末位的 0.4 以外（最近的是 10.00390625 的 0.40625），比例乘 $10^6$ 是整数。读数里数和「字节」之间是不换行的空格（`\u00a0`），单元测试按 `\u00a0` 比对；图下的说明是正文，用普通空格。FP32 的 4 字节从 `zero.ts` 的 `BYTES_PER_PARAM.optim / 3` 来（它的注释写明 12 字节是主参数、一阶矩、二阶矩各 4），AdamW 那根条的合计就是 zero-fsdp 的 16 字节。8-bit 的缩放按 FP32 算是本页的取法：2110.02861 只写了每块一个 $N_b = \max\lvert T_b\rvert$，没写它存成什么。GaLore 按一个 $4096\times4096$ 的矩阵算，m、v 是投影以后 $r\times4096$ 的，投影矩阵是 $4096\times r$ 的（2403.03507 第 4.4 节：$d_{\text{out}}\le d_{\text{in}}$ 时只用一个投影 $P$，状态是 $d_{\text{out}}r + 2d_{\text{in}}r$ 个数，论文把形状写成 $m\times n$），都按 FP32；方阵上投影放在哪一侧不影响字节，长方形的情况由 Task 5 的 pytest 查。

- [ ] **Step 4: 组件**

新建 `src/components/viz/OptMemoryExplorer.tsx`：

```tsx
import { OM_INIT, OM_MASTER, OM_OPTS, OM_RANKS, OMX, omReadouts, omSegments, omxX, omxY, type OmSeg } from '../../lib/opt-memory';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

const TICKS: readonly number[] = [0, 4, 8, 12, 16];
/** 进联动组 moments 的四根条：AdamW、8-bit AdamW、Lion / Muon、Adafactor；GaLore（第 2 根）的状态单独是 galore 组，SGD 没有状态 */
const MOMENT_BARS: readonly number[] = [0, 1, 3, 4];

const seg = (i: number, s: OmSeg) => <rect key={`${i}${s.part}`} className={`omx__seg omx__seg--${s.part}`} data-opt={i} data-b={s.bytes} x={s.x} y={omxY(i)} width={s.w} height={OMX.BAR_H} />;
const LEGEND: readonly (readonly [string, number, string])[] = [
  ['bf16', 4, 'BF16 参数、梯度'],
  ['master', 106, '主参数'],
  ['m', 158, '一阶矩 m'],
  ['v', 226, '二阶矩 v'],
  ['extra', 294, '缩放、投影矩阵'],
];

/**
 * 每种优化器一根横条，按每个参数的字节从左往右堆：BF16 的参数和梯度、FP32 的主参数、一阶矩 m、二阶矩 v、其他（8-bit 的缩放、GaLore 的投影矩阵），条的右边是合计。
 * 联动 key：master（六根条的主参数段和第一行读数）、moments（AdamW、8-bit AdamW、Lion / Muon、Adafactor 的状态段和第二行读数）、galore（GaLore 那根条的状态段和第三行读数）。
 * 图例没有 key：「BF16 参数、梯度」不在任何一组里，点亮哪一组都变淡；「主参数」只在 master 点亮、而且画了主参数时不变淡；m、v 和「缩放、投影矩阵」在 moments、galore 点亮时不变淡。
 */
export function OptMemoryPlot({ master, r }: { master: number; r: number }) {
  const rd = omReadouts(master, r);
  const segs = OM_OPTS.map((_, i) => omSegments(i, master, r));
  const pick = (bars: readonly number[], parts: readonly string[]) => bars.flatMap((i) => segs[i].filter((s) => parts.includes(s.part)).map((s) => seg(i, s)));
  const all = OM_OPTS.map((_, i) => i);
  const state = ['m', 'v', 'extra'];
  return (
    <div className="omx" data-master={master} data-r={r}>
      <Board
        width={OMX.W}
        height={OMX.H}
        label={`每个参数占的字节，主参数${master === 0 ? '按 FP32 存' : '不存'}，GaLore 的 r = ${r}：${OM_OPTS.map((n, i) => `${n} ${rd.totals[i]}`).join('，')}`}
      >
        <text className="omx__title" x={OMX.X0} y={OMX.TITLE_Y}>
          每个参数占的字节
        </text>
        {OM_OPTS.map((n, i) => (
          <g key={n}>
            <text className="omx__label" x={OMX.LABEL_X} y={omxY(i) + 10.5} textAnchor="end">
              {n}
            </text>
            <text className="omx__total" x={Number((omxX(segs[i].reduce((s, x) => s + x.bytes, 0)) + 4).toFixed(2))} y={omxY(i) + 10.5}>
              {rd.totals[i]}
            </text>
          </g>
        ))}
        <g className="omx__bf16">{pick(all, ['param', 'grad'])}</g>
        <g className="omx__master" data-hl="master">
          {pick(all, ['master'])}
        </g>
        <g className="omx__moments" data-hl="moments">
          {pick(MOMENT_BARS, state)}
        </g>
        <g className="omx__galore" data-hl="galore">
          {pick([2], state)}
        </g>
        <line className="omx__axis" x1={OMX.X0} y1={OMX.AXIS_Y} x2={omxX(OMX.BMAX)} y2={OMX.AXIS_Y} />
        {TICKS.map((t) => (
          <g key={t}>
            <line className="omx__axis" x1={omxX(t)} y1={OMX.AXIS_Y} x2={omxX(t)} y2={OMX.AXIS_Y + 3} />
            <text className="omx__tick" x={omxX(t)} y={OMX.TICK_Y} textAnchor="middle">
              {String(t)}
            </text>
          </g>
        ))}
        <text className="omx__tick" x={omxX(OMX.BMAX / 2)} y={OMX.NAME_Y} textAnchor="middle">
          每个参数的字节
        </text>
        <g className="omx__key">
          {LEGEND.map(([k, x, name]) => (
            <g key={k} className={`omx__pair omx__pair--${k}`}>
              <rect className={`omx__swatch omx__seg omx__seg--${k === 'bf16' ? 'param' : k}`} x={x} y={OMX.LEGEND_Y - 8} width={10} height={8} />
              <text className="omx__name" x={x + 14} y={OMX.LEGEND_Y}>
                {name}
              </text>
            </g>
          ))}
        </g>
      </Board>
      <div className="omx__read">
        <p className="omx__row-read" data-hl="master">
          {'主参数 '}
          <b data-v="master">{rd.master}</b>
          {master === 0 ? '：AdamW 合计 ' : '，更新直接写进 BF16 的参数：AdamW 合计 '}
          <b data-v="adamw">{rd.adamw}</b>
        </p>
        <p className="omx__row-read" data-hl="moments">
          {'AdamW 的 m、v 各 '}
          <b data-v="fp32">{rd.fp32}</b>
          {'；8-bit 的各 '}
          <b data-v="int8">{rd.int8}</b>
          {'，每 2048\u00a0个数一个缩放，共 '}
          <b data-v="scale">{rd.scale}</b>
        </p>
        <p className="omx__row-read" data-hl="galore">
          {'GaLore，r = '}
          <b data-v="r">{rd.r}</b>
          {'：m、v 和投影矩阵各 '}
          <b data-v="each">{rd.each}</b>
          {'，状态是 AdamW 的 '}
          <b data-v="ratio">{rd.ratio}</b>
        </p>
      </div>
    </div>
  );
}

/** 两个滑块：主参数、GaLore 的 r；导出给单元测试核对 */
export const OM_PARAMS = [
  { key: 'w', label: '主参数', min: 0, max: 1, initial: OM_INIT.master, format: (v: number) => OM_MASTER[v] },
  { key: 'r', label: 'GaLore 的 r', min: 0, max: OM_RANKS.length - 1, initial: OM_INIT.r, format: (v: number) => String(OM_RANKS[v]) },
];

export default function OptMemoryExplorer() {
  return (
    <Explorable label="每个参数占几个字节：切换要不要 FP32 的主参数、拖动 GaLore 的 r，看六种优化器的显存账" params={OM_PARAMS}>
      {({ w, r }) => (
        <>
          <OptMemoryPlot master={w} r={OM_RANKS[r]} />
          <p className="omx__note">
            示意：按混合精度训练算，BF16 的参数和梯度各 2 字节，主参数和优化器状态按 FP32、每个数 4 字节，AdamW 合计 16 字节。8-bit AdamW 的 m、v 各 1 字节，每 2048 个数一个缩放，缩放按 FP32 算（论文没写缩放存成什么）。GaLore 和 Adafactor 的状态和矩阵的形状有关，这里按一个 4096 × 4096 的矩阵算：GaLore 存投影以后 r × 4096 的 m、v 和 4096 × r 的投影矩阵，都按 FP32；Adafactor 只存每行、每列一个二阶矩的均值，不带动量。Lion 和 Muon 只存一个动量（Muon 的非二维参数用 AdamW，这里不算）；SGD 不带动量。激活值不在图里。图里的数都按这些设定精确算出。
          </p>
        </>
      )}
    </Explorable>
  );
}
```

六根条一直都在，没有选优化器的滑块：要比的就是六根条的长短和构成。没有「参数量」的滑块：图只讲每个参数几个字节，7B 的模型要多少 GB 由 Task 5 的计算题算（和 zero-fsdp 计算题的 7B、112 GB 对上）。8-bit 的缩放（0.07 宽）和 Adafactor 的二阶矩（0.03 宽）照实画，看不见，读数和条右边的合计写出来。条的段都够高（14），不用垫透明的粗线。图例按对变淡：「BF16 参数、梯度」不在任何一组里；「主参数」只在 `master` 点亮、而且画了主参数时不变淡（不存主参数时那一组是空的）；m、v 和「缩放、投影矩阵」在 `moments`、`galore` 点亮时不变淡。

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/opt-memory.test.tsx`
Expected：`Tests  15 passed (15)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- OptMemoryExplorer（optimizer-memory 的 Explorable；数据和几何在 src/lib/opt-memory.ts） ---------- */
/* 每段一个颜色：BF16 的参数和梯度灰（梯度淡一些），主参数黄，m 主色，v 紫，缩放和投影矩阵绿；段和段之间留一条底色的细缝 */
/* 图例没有 key：「BF16 参数、梯度」不在任何一组里，点亮哪一组都变淡；「主参数」只在 master 点亮、而且画了主参数时不变淡；m、v 和「缩放、投影矩阵」在 moments、galore 点亮时不变淡 */
.viz-svg .omx__name, .viz-svg .omx__title, .viz-svg .omx__label, .viz-svg .omx__total { font-family: var(--font-sans); font-size: 10px; fill: var(--text); }
.viz-svg .omx__total { fill: var(--text-2); }
.viz-svg .omx__tick { font-size: 9px; fill: var(--text-2); }
.viz-svg .omx__name, .viz-svg .omx__title, .viz-svg .omx__label, .viz-svg .omx__total, .viz-svg .omx__tick, .viz-svg .omx__axis, .viz-svg .omx__swatch { pointer-events: none; }
.omx__axis { stroke: var(--border); stroke-width: 1; }
.omx__seg { stroke: var(--surface); stroke-width: 0.5; }
.omx__seg--param { fill: var(--viz-muted); }
.omx__seg--grad { fill: var(--viz-muted); fill-opacity: 0.6; }
.omx__seg--master { fill: var(--warn); }
.omx__seg--m { fill: var(--accent); }
.omx__seg--v { fill: var(--viz-latent); }
.omx__seg--extra { fill: var(--ok); }
.viz-svg [data-hl-on] .omx__seg { stroke: var(--link-hl); stroke-width: 2px; }
.omx__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.omx__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.omx__read b { color: var(--accent); white-space: nowrap; }
.omx__row-read[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
html[data-hl-active] .viz-svg .omx__pair--bf16 { opacity: 0.25; }
html[data-hl-active]:not(:has(.omx__master[data-hl-on] .omx__seg)) .viz-svg .omx__pair--master { opacity: 0.25; }
html[data-hl-active]:not(:has(.omx__moments[data-hl-on], .omx__galore[data-hl-on])) .viz-svg :is(.omx__pair--m, .omx__pair--v, .omx__pair--extra) { opacity: 0.25; }
.omx__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/opt-memory.test.tsx`，看到失败后恢复（先 `cp <文件> .superpowers/sdd/14b-logs/bak/<文件名>.bak`，看完 `cp` 回来，再 `cmp` 确认一样）。第 1 到 51 条改 `src/lib/opt-memory.ts`，第 52 到 80 条改 `src/components/viz/OptMemoryExplorer.tsx`：

`src/lib/opt-memory.ts`：

1. `export const OM_FP32 = BYTES_PER_PARAM.optim / 3;` 改成 `export const OM_FP32 = BYTES_PER_PARAM.optim / 4;`（FP32 按 3 字节（12 字节分给四份））：`9 failed`
2. `master: master === 0 ? OM_FP32 : 0,` 改成 `master: master === 0 ? BYTES_PER_PARAM.param : 0,`（主参数按 BF16 的 2 字节算）：`9 failed`
3. `master: master === 0 ? OM_FP32 : 0,` 改成 `master: master === 1 ? OM_FP32 : 0,`（主参数开关的两档反了）：`9 failed`
4. `master: master === 0 ? OM_FP32 : 0,` 改成 `master: OM_FP32,`（不存主参数时还算 4 字节）：`6 failed`
5. `    b.m = OM_FP32;\n    b.v = OM_FP32;\n  } else if (opt === 1) {` 改成 `    b.m = OM_FP32;\n  } else if (opt === 1) {`（Adam 的两个矩只算一个）：`8 failed`
6. `    b.m = 1;\n    b.v = 1;\n    b.extra = (2 * OM_FP32) / OM_BLOCK;` 改成 `    b.m = 1;\n    b.v = 1;`（8-bit 的缩放没算）：`6 failed`
7. `    b.extra = (2 * OM_FP32) / OM_BLOCK;` 改成 `    b.extra = OM_FP32 / OM_BLOCK;`（8-bit 只给一个矩算缩放）：`6 failed`
8. `export const OM_BLOCK = 2048;` 改成 `export const OM_BLOCK = 4096;`（块大小写成 4096）：`7 failed`
9. `    b.m = 1;\n    b.v = 1;` 改成 `    b.m = 2;\n    b.v = 2;`（8-bit 的矩按 2 字节）：`6 failed`
10. `    const each = (OM_FP32 * r) / OM_DIM;` 改成 `    const each = (OM_FP32 * r * r) / (OM_DIM * OM_DIM);`（GaLore 的状态按 r² 算）：`7 failed`
11. `    const each = (OM_FP32 * r) / OM_DIM;` 改成 `    const each = (OM_FP32 * 1024) / OM_DIM;`（GaLore 的状态和 r 无关）：`6 failed`
12. `    b.extra = each;\n  } else if (opt === 3) {` 改成 `  } else if (opt === 3) {`（GaLore 的投影矩阵没算）：`6 failed`
13. `    b.v = each;\n    b.extra = each;` 改成 `    b.extra = each;`（GaLore 只存 m）：`6 failed`
14. `  } else if (opt === 3) {\n    b.m = OM_FP32;` 改成 `  } else if (opt === 3) {\n    b.v = OM_FP32;`（Lion / Muon 的动量画成二阶矩）：`1 failed`
15. `    b.v = (OM_FP32 * 2 * OM_DIM) / (OM_DIM * OM_DIM);` 改成 `    b.v = (OM_FP32 * OM_DIM) / (OM_DIM * OM_DIM);`（Adafactor 只算行、不算列）：`6 failed`
16. `    b.v = (OM_FP32 * 2 * OM_DIM) / (OM_DIM * OM_DIM);` 改成 `    b.v = OM_FP32;`（Adafactor 存满的二阶矩）：`6 failed`
17. `    b.v = (OM_FP32 * 2 * OM_DIM) / (OM_DIM * OM_DIM);` 改成 `    b.m = OM_FP32;\n    b.v = (OM_FP32 * 2 * OM_DIM) / (OM_DIM * OM_DIM);`（Adafactor 带了动量）：`5 failed`
18. `const b: Record<OmPart, number> = { param: BYTES_PER_PARAM.param, grad: BYTES_PER_PARAM.grad,` 改成 `const b: Record<OmPart, number> = { param: BYTES_PER_PARAM.param, grad: 0,`（梯度没算）：`9 failed`
19. `export const OM_OPTS: readonly string[] = ['AdamW', '8-bit AdamW', 'GaLore', 'Lion / Muon', 'Adafactor', 'SGD'];` 改成 `export const OM_OPTS: readonly string[] = ['AdamW', '8-bit AdamW', 'Lion / Muon', 'GaLore', 'Adafactor', 'SGD'];`（两种优化器的名字换了位置）：`3 failed`
20. `export const OM_RANKS: readonly number[] = [128, 256, 512, 1024, 2048];` 改成 `export const OM_RANKS: readonly number[] = [128, 256, 512, 1024, 4096];`（最大的 r 写成 4096）：`7 failed`
21. `export const OM_INIT = { master: 0, r: 3 } as const;` 改成 `export const OM_INIT = { master: 0, r: 4 } as const;`（r 的初值是 2048）：`3 failed`
22. `export const OM_MASTER: readonly string[] = ['FP32', '不存'];` 改成 `export const OM_MASTER: readonly string[] = ['不存', 'FP32'];`（开关的两个取值写反）：`3 failed`
23. `export const OM_DIM = 4096;` 改成 `export const OM_DIM = 2048;`（矩阵是 2048 × 2048）：`10 failed`
24. `opt >= 0 && opt <= 5)` 改成 `opt >= 0 && opt <= 6)`（优化器的序号放宽到 6）：`2 failed`
25. `opt >= 0 && opt <= 5)` 改成 `opt >= 1 && opt <= 5)`（优化器的序号收紧到 1 起）：`12 failed`
26. `if (!(Number.isInteger(opt) && ` 改成 `if (!(`（优化器的序号不查整数）：`1 failed`
27. `if (!(master === 0 || master === 1))` 改成 `if (!(master === 0 || master === 1 || master === 2))`（主参数开关放宽到 2）：`2 failed`
28. `if (!(master === 0 || master === 1))` 改成 `if (!(master === 0))`（主参数开关收紧到只有 0）：`8 failed`
29. `  if (!OM_RANKS.includes(r)) throw` 改成 `  if (!(r >= 128 && r <= 2048)) throw`（r 只查范围、不查五档）：`1 failed`
30. `  if (!OM_RANKS.includes(r)) throw` 改成 `  if (!(OM_RANKS.includes(r) || r === 4096)) throw`（r 放宽到 4096）：`1 failed`
31. `if (!(x >= 0 && Number.isFinite(x))) throw new Error(`a non-negative finite number of bytes` 改成 `if (!(x > 0 && Number.isFinite(x))) throw new Error(`a non-negative finite number of bytes`（字节的写法不收 0）：`1 failed`
32. `if (!(x >= 0 && Number.isFinite(x))) throw new Error(`a non-negative finite number of bytes` 改成 `if (!(x >= -1 && Number.isFinite(x))) throw new Error(`a non-negative finite number of bytes`（字节的写法收负数）：`1 failed`
33. `if (!(x >= 0 && Number.isFinite(x))) throw new Error(`a non-negative finite ratio` 改成 `if (!(x >= 0)) throw new Error(`a non-negative finite ratio`（比例的写法收无穷大）：`1 failed`
34. `  if (!(b >= 0 && b <= OMX.BMAX)) throw` 改成 `  if (!(b >= 0 && b <= OMX.BMAX + 1)) throw`（横坐标放宽到 17）：`1 failed`
35. `  if (!(b >= 0 && b <= OMX.BMAX)) throw` 改成 `  if (!(b >= 0.01 && b <= OMX.BMAX)) throw`（横坐标不收 0）：`7 failed`
36. `  return String(Number(x.toFixed(3)));` 改成 `  return String(Number(x.toFixed(2)));`（字节只留两位小数）：`4 failed`
37. `  return String(Number(x.toFixed(3)));` 改成 `  return x.toFixed(3);`（末尾的 0 不去掉）：`5 failed`
38. `  return `${Number((x * 100).toFixed(4))}%`;` 改成 `  return `${Number((x * 100).toFixed(1))}%`;`（比例只留一位小数）：`3 failed`
39. `    master: master === 0 ? 'FP32，4\u00a0字节' : '不存',` 改成 `    master: master === 0 ? '不存' : 'FP32，4\u00a0字节',`（主参数的读数反了）：`2 failed`
40. `    adamw: `${omFmt(omTotal(0, master, r))}\u00a0字节`,` 改成 `    adamw: `${omFmt(omTotal(0, master, r))} 字节`,`（读数里数和单位之间是普通的空格）：`2 failed`
41. `    ratio: omPct(omState(2, r) / omState(0, r)),` 改成 `    ratio: omPct(omState(2, r) / omTotal(0, 0, r)),`（GaLore 的比例除以 AdamW 的合计）：`2 failed`
42. `    scale: `${omFmt(omBytes(1, master, r).extra)}\u00a0字节`,` 改成 `    scale: `${omFmt(omBytes(1, master, r).extra / 2)}\u00a0字节`,`（缩放的读数只算一个矩）：`2 failed`
43. `    each: `${omFmt(omBytes(2, master, r).m)}\u00a0字节`,` 改成 `    each: `${omFmt(omState(2, r))}\u00a0字节`,`（GaLore 各项的读数写成状态的合计）：`2 failed`
44. `  const b = omBytes(opt, 0, r);\n  return b.m + b.v + b.extra;` 改成 `  const b = omBytes(opt, 0, r);\n  return b.m + b.v + b.extra + b.master;`（状态里算上了主参数）：`3 failed`
45. `    if (b[part] === 0) continue;` 改成 ``（0 字节的段也画）：`2 failed`
46. `    out.push({ part, bytes: b[part], x, w: Number((omxX(at) - x).toFixed(2)) });` 改成 `    out.push({ part, bytes: b[part], x, w: omxX(b[part]) - OMX.X0 });`（段宽按自己的字节、不按累计的两端相减）：`1 failed`
47. `  return OMX.Y0 + i * OMX.ROW;` 改成 `  return OMX.Y0 + i * OMX.BAR_H;`（条和条之间没有空隙）：`3 failed`
48. `  BAR_W: 272,` 改成 `  BAR_W: 280,`（条的满长改成 280）：`4 failed`
49. `  TICK_Y: 161,` 改成 `  TICK_Y: 159,`（刻度离横轴太近）：`2 failed`
50. `  NAME_Y: 173,` 改成 `  NAME_Y: 172,`（横轴的名字离刻度只有 11）：`2 failed`
51. `  LEGEND_Y: 189,` 改成 `  LEGEND_Y: 192,`（图例出了画板的下边）：`2 failed`
`src/components/viz/OptMemoryExplorer.tsx`：

52. `const MOMENT_BARS: readonly number[] = [0, 1, 3, 4];` 改成 `const MOMENT_BARS: readonly number[] = [0, 1, 2, 3, 4];`（GaLore 的状态也进了 moments 组）：`1 failed`
53. `const MOMENT_BARS: readonly number[] = [0, 1, 3, 4];` 改成 `const MOMENT_BARS: readonly number[] = [0, 1, 3];`（Adafactor 的状态没画）：`1 failed`
54. `          {pick([2], state)}` 改成 `          {pick([3], state)}`（galore 组画的是 Lion / Muon）：`1 failed`
55. `  const state = ['m', 'v', 'extra'];` 改成 `  const state = ['m', 'v'];`（缩放和投影矩阵没画）：`1 failed`
56. `<g className="omx__bf16">{pick(all, ['param', 'grad'])}</g>` 改成 `<g className="omx__bf16">{pick(all, ['param'])}</g>`（梯度段没画）：`1 failed`
57. `<g className="omx__master" data-hl="master">` 改成 `<g className="omx__master" data-hl="moments">`（主参数组的 key 写成 moments）：`2 failed`
58. `<g className="omx__galore" data-hl="galore">` 改成 `<g className="omx__galore">`（GaLore 组没有 key）：`2 failed`
59. `<p className="omx__row-read" data-hl="moments">` 改成 `<p className="omx__row-read" data-hl="galore">`（第二行读数的 key 写成 galore）：`2 failed`
60. `          <b data-v="each">{rd.each}</b>` 改成 `          <b data-v="ratio">{rd.each}</b>`（两个读数的 data-v 写重）：`1 failed`
61. `          <b data-v="fp32">{rd.fp32}</b>` 改成 `          <b data-v="fp32">{rd.int8}</b>`（两个矩的读数写反）：`1 failed`
62. `          {master === 0 ? '：AdamW 合计 ' : '，更新直接写进 BF16 的参数：AdamW 合计 '}` 改成 `          {'：AdamW 合计 '}`（不存主参数时没说更新写进哪里）：`1 failed`
63. `className={`omx__seg omx__seg--${s.part}`} data-opt={i}` 改成 `className={`omx__seg omx__seg--${s.part}`} data-opt={i + 1}`（段的 data-opt 差一）：`1 failed`
64. `x={s.x} y={omxY(i)} width={s.w}` 改成 `x={s.x} y={omxY(i) + 2} width={s.w}`（段比名字低 2）：`1 failed`
65. `<text className="omx__label" x={OMX.LABEL_X} y={omxY(i) + 10.5} textAnchor="end">` 改成 `<text className="omx__label" x={OMX.LABEL_X} y={omxY(i) + 10.5} textAnchor="start">`（名字左对齐、伸进条里）：`1 failed`
66. `x={Number((omxX(segs[i].reduce((s, x) => s + x.bytes, 0)) + 4).toFixed(2))}` 改成 `x={omxX(OMX.BMAX) + 4}`（合计都写在 16 的右边）：`1 failed`
67. `              {rd.totals[i]}` 改成 `              {rd.totals[5 - i]}`（合计的次序反了）：`1 failed`
68. `const TICKS: readonly number[] = [0, 4, 8, 12, 16];` 改成 `const TICKS: readonly number[] = [0, 4, 8, 12];`（少了 16 的刻度）：`1 failed`
69. `  ['master', 106, '主参数'],\n  ['m', 158, '一阶矩 m'],` 改成 `  ['m', 106, '一阶矩 m'],\n  ['master', 158, '主参数'],`（图例的两对换了位置）：`1 failed`
70. `  ['m', 158, '一阶矩 m'],\n  ['v', 226, '二阶矩 v'],` 改成 `  ['m', 158, '二阶矩 v'],\n  ['v', 226, '一阶矩 m'],`（m、v 的图例名字对调）：`1 failed`
71. `className={`omx__swatch omx__seg omx__seg--${k === 'bf16' ? 'param' : k}`}` 改成 `className={`omx__swatch omx__seg omx__seg--${k === 'bf16' ? 'grad' : k}`}`（BF16 的色块用了梯度的淡色）：`1 failed`
72. `y={OMX.LEGEND_Y - 8} width={10} height={8}` 改成 `y={OMX.LEGEND_Y - 8} width={10} height={10}`（色块高出字）：`1 failed`
73. `label={`每个参数占的字节，主参数${master === 0 ? '按 FP32 存' : '不存'}` 改成 `label={`每个参数占的字节，主参数${master === 1 ? '按 FP32 存' : '不存'}`（aria-label 的主参数反了）：`1 failed`
74. `每个参数占的字节\n        </text>` 改成 `每参数的字节\n        </text>`（标题改了）：`1 failed`
75. `          每个参数的字节\n        </text>` 改成 `          字节\n        </text>`（横轴的名字改了）：`1 failed`
76. `{ key: 'w', label: '主参数', min: 0, max: 1, initial: OM_INIT.master, format: (v: number) => OM_MASTER[v] },` 改成 `{ key: 'w', label: 'FP32 主参数', min: 0, max: 1, initial: OM_INIT.master, format: (v: number) => OM_MASTER[v] },`（开关的名字改了）：`2 failed`
77. `{ key: 'r', label: 'GaLore 的 r', min: 0, max: OM_RANKS.length - 1, initial: OM_INIT.r, format: (v: number) => String(OM_RANKS[v]) },` 改成 `{ key: 'r', label: 'GaLore 的 r', min: 0, max: OM_RANKS.length - 1, initial: OM_INIT.r, format: (v: number) => String(OM_RANKS[v]), step: 1 },`（滑块多了 step）：`1 failed`
78. `{ key: 'r', label: 'GaLore 的 r', min: 0, max: OM_RANKS.length - 1, initial: OM_INIT.r,` 改成 `{ key: 'r', label: 'GaLore 的 r', min: 0, max: OM_RANKS.length, initial: OM_INIT.r,`（r 的滑块多一档）：`1 failed`
79. `<OptMemoryPlot master={w} r={OM_RANKS[r]} />` 改成 `<OptMemoryPlot master={1 - w} r={OM_RANKS[r]} />`（开关接反）：`1 failed`
80. `Lion 和 Muon 只存一个动量（Muon 的非二维参数用 AdamW，这里不算）` 改成 `Lion 和 Muon 只存一个动量`（说明里没说 Muon 的非二维参数）：`1 failed`

lib 的几条是 brief 点名的几种错（主参数按 BF16 算、Adam 的两个矩只算一个、8-bit 的缩放没算、GaLore 的状态和 $r$ 的关系、16 字节从 `zero.ts` 读）和别的优化器的状态、守卫（每个守卫的两侧都放宽或收紧一格，测试在两侧各钉了一个值）、写法、读数、版面的几个常数；组件的几条是各组放了哪几根条、联动的 key、读数的 key 和写法、段的位置、名字和合计、刻度、图例的次序、名字和色块、aria-label、标题和横轴的名字、`OM_PARAMS` 的名字、范围和 step、开关接反、说明。GaLore 的投影放在哪一侧在方阵上不影响字节，由 Task 5 的 pytest 在长方形的矩阵上查。

- [ ] **Step 8: README**

`README.md`，图组件清单里 `AbsPosExplorer` 那一条的开头，前面插一条 `OptMemoryExplorer`（Task 1 的 `NewtonSchulzExplorer` 那一条在它前面）：

原文：

```yaml
  - `AbsPosExplorer`（absolute-position 的 Explorable，
```

改成：

```yaml
  - `OptMemoryExplorer`（optimizer-memory 的 Explorable，`client:visible`）：混合精度训练里每个参数占几个字节，六种优化器（AdamW、8-bit AdamW、GaLore、Lion / Muon、Adafactor、SGD）各一根横条，从左往右堆 BF16 的参数和梯度（各 2）、FP32 的主参数（4）、一阶矩 m、二阶矩 v 和其他（8-bit 每 2048 个数一个 FP32 的缩放、GaLore 的投影矩阵），条的右边是合计。AdamW 合计 16 字节，和 `src/lib/zero.ts` 的 `BYTES_PER_PARAM` 一致（直接读它）；GaLore 和 Adafactor 按一个 4096 × 4096 的矩阵算（GaLore 的 m、v 和投影矩阵各 4r/4096 字节，Adafactor 的每行、每列的均值共 1/512 字节）。两个滑块是「主参数」（FP32、不存，初值 FP32）和「GaLore 的 r」（128 到 2048 的五档，初值 1024）。三行读数：主参数和 AdamW 的合计，AdamW 和 8-bit 的两个矩、8-bit 的缩放，GaLore 的 m、v、投影矩阵各几字节和它的状态是 AdamW 的几成。数据和几何在 `src/lib/opt-memory.ts`（`omBytes`、`omTotal`、`omState`、`omFmt`、`omPct`、`omReadouts`、`omSegments`），图里的数都精确算出。滑块的参数导出成 `OM_PARAMS` 给单元测试核对。联动 key：`master`（六根条的主参数段和第一行读数）、`moments`（AdamW、8-bit AdamW、Lion / Muon、Adafactor 的状态段和第二行读数）、`galore`（GaLore 那根条的状态段和第三行读数）。
  - `AbsPosExplorer`（absolute-position 的 Explorable，
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  147 passed (147)`、`Tests  1458 passed (1458)`（多了 `opt-memory.test.tsx` 的 15 个）；pytest `1278 passed`（和 Task 3 以后一样）；`133 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（没有这个 venv 就跳过）
Expected：`1278 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1806 passed`、`12 skipped`（和 Task 3 以后一样，本任务没有页面）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -c "omx__" src/styles/viz.css`
Expected：`21`（新加的一节里写了 `omx__` 的行；开始前是 0）。

- [ ] **Step 10: 图的源文件里的措辞和缩写**

Run: `command grep -n "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少\|乘以\|单作者\|省.*倍\|慢.*倍" src/lib/opt-memory.ts src/components/viz/OptMemoryExplorer.tsx tests/unit/opt-memory.test.tsx`
Expected：没有输出。

Run: `python3 -I .superpowers/sdd/14b-logs/scripts/figabbr.py src/components/viz/OptMemoryExplorer.tsx src/lib/opt-memory.ts`
Expected：`OptMemoryExplorer.tsx []` 和 `opt-memory.ts []`（图里的全大写词只有已登记的 `BF16`、`FP32`、`SGD`）。

- [ ] **Step 11: 提交**

```bash
git add src/lib/opt-memory.ts src/components/viz/OptMemoryExplorer.tsx tests/unit/opt-memory.test.tsx src/styles/viz.css README.md
git commit -m "feat: OptMemoryExplorer, optimizer-memory's Explorable: the bytes per parameter of mixed-precision training as one stacked bar per optimizer (AdamW, 8-bit AdamW, GaLore, Lion / Muon, Adafactor, SGD), left to right the BF16 parameter and gradient (2 + 2), the FP32 master copy (4), the first moment m, the second moment v and the rest (8-bit's one FP32 scale per 2048 values, GaLore's projector), with the total at each bar's end: AdamW 16 as src/lib/zero.ts's BYTES_PER_PARAM (read from it, FP32 = its 12 / 3), 8-bit AdamW 10.004 (1 byte per moment and 0.0039 of scales, the scales' FP32 being the page's assumption since 2110.02861 does not say), GaLore on a 4096 x 4096 matrix with m, v and the projector each 4r/4096 (11 at r = 1024, its state 37.5% of AdamW's; 4.6875% to 75% from r = 128 to 2048), Lion / Muon 12, Adafactor 8.002 (a row and a column of means, no momentum), SGD 8, each 4 less without the master copy; sliders for the master copy (FP32 / none) and GaLore's r (five steps, starting at 1024); readouts of the master copy and AdamW's total, the two moments in FP32 and 8-bit with the scales, and GaLore's per-part bytes and share; data and geometry in src/lib/opt-memory.ts with guards on both sides, OM_PARAMS exported, the keys master, moments and galore, a unit test pinning every part of every bar, every readout at every setting (all exact binary fractions, none near a rounding midpoint, a no-break space between each number and its unit), the segments' positions, the labels, totals, axis and ticks, the groups, the legend pairs and readout rows (80 mutations killed), the omx__ CSS section and README's figure list (Vitest 147 files / 1458 tests, pytest 1278, 133 pages)"
```

---

### Task 5: optimizer-memory 知识点（Explorable），优化器模块的第六页；shampoo-soap、zero-fsdp、qlora 指过来

**推荐模型：** standard（解法、测试、页面、spec 照抄；shampoo-soap、zero-fsdp、qlora 各两处，两个已有 spec 共三处，README 一处，各按原文替换）

**Files:**
- Create: `solutions/optimization/optimizer_memory.py`、`solutions/optimization/test_optimizer_memory.py`、`src/content/topics/optimization/optimizer-memory.mdx`、`tests/e2e/optimizer-memory.spec.ts`
- Modify: `src/content/topics/optimization/shampoo-soap.mdx`（「直觉」第三段指向 sgd-momentum-adam 的那一句之后、`related`）、`src/content/topics/distributed/zero-fsdp.mdx`（「直觉」第二段末尾、`related`）、`src/content/topics/sft-peft/qlora.mdx`（`qlora-train` 答案里「分页优化器」一条的末尾、`related`）、`tests/e2e/shampoo-soap.spec.ts`（`related` 的断言，去掉首页卡片的断言）、`tests/e2e/qlora.spec.ts`（`related` 的断言）、`README.md`（解法清单）

**Interfaces:**
- Consumes：Task 4 的 `OptMemoryExplorer`（类名、联动 key 和读数见 Task 4 的 Interfaces）和 `src/lib/opt-memory.ts`（解法里图的孪生和它逐个对上）；`src/lib/zero.ts` 的 `BYTES_PER_PARAM` 那一行（pytest 用正则读出来核对 16 字节，不改它）；Task 3 的 shampoo-soap 页（「直觉」第三段指向 sgd-momentum-adam 的那一句、`related`）和 `shampoo-soap.spec.ts` 的最后一个测试；Task 2 的 `muon.py` 的 `_num`、`_js`（本任务的文件里抄一份，不 import）；zero-fsdp、qlora 两页和 `qlora.spec.ts` 里的原文、README 解法清单里 `position-encoding/absolute_position.py` 那一条前面的锚点（见「依赖已有页面的原文」）。
- Produces：
  - `solutions/optimization/optimizer_memory.py`（NumPy，可选，本页没有手撕题；测试用 CPU 上的 `torch` 核对 BF16 的舍入）：region 里的 `blockwise_quantize(x, block=BLOCK, bits=8)`（返回每个数的整数和每块的缩放）、`dequantize(q, scales, block=BLOCK, bits=8)`、`bf16_round(x)`、`galore_state(d_out, d_in, r)`；region 外的 `_num`、`_js`、守卫 `_check_quant`、`_check_values`、`_check_shape`、`_check_opt`、`_check_master`、`_check_rank`，常数 `BLOCK`、`BF16_MAX`、`OPTS`、`RANKS`、`DIM`、`BYTES`、`FP32`，图的孪生 `bytes_per_param(opt, master, r)`、`total`、`state`、`figure_fmt`、`figure_pct`、`figure_readouts(master, r)`。没有挂 key。
  - 页面 `optimization/optimizer-memory`：标题「优化器状态与显存：8-bit 优化器、GaLore 与主参数」，`order: 6`，5 道题 `optmem-bytes`（计算）、`optmem-8bit`（概念）、`optmem-galore`（计算）、`optmem-compare`（对比）、`optmem-master`（开放）；`related: [shampoo-soap, zero-fsdp, qlora]`。
  - shampoo-soap 的 `related` 在两页之间加本页（`[muon, optimizer-memory, lion-sign-descent]`），zero-fsdp、qlora 的 `related` 末尾加本页，三页各加一句指向本页的话。`shampoo-soap.spec.ts` 的首页卡片断言交给本页的 spec，`related` 跟着改；`qlora.spec.ts` 的 `related` 跟着改。README 的解法清单在 `position-encoding/absolute_position.py` 那一条前面多了 `optimization/optimizer_memory.py` 一条。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/optimization/test_optimizer_memory.py`：

```python
"""optimizer_memory.py 的测试：按块量化的误差和异常值、BF16 的舍入（拿 `torch` 2.12.0、2.15.0 的转换核对）和间隔、GaLore 的状态数、
图的字节账（和 src/lib/zero.ts 的 16 字节、src/lib/opt-memory.ts 的读数逐个对上）和计算题里的数。"""
import math
import os
import re

import numpy as np
import pytest
import torch

from optimizer_memory import (
    BF16_MAX,
    BLOCK,
    BYTES,
    DIM,
    FP32,
    OPTS,
    RANKS,
    _js,
    blockwise_quantize,
    bf16_round,
    bytes_per_param,
    dequantize,
    figure_fmt,
    figure_pct,
    figure_readouts,
    galore_state,
    state,
    total,
)

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')


def test_blockwise_round_trip_stays_within_half_a_step_of_each_block():
    x = np.random.default_rng(0).standard_normal(10000) * np.repeat([1e-3, 1e-1, 1.0, 10.0, 1e-6], 2000)
    q, s = blockwise_quantize(x)
    # 10000 个数分成 5 块，最后一块 1808 个
    assert q.dtype == np.int8 and q.shape == (10000,) and s.shape == (5,)
    assert s.tolist() == [np.abs(x[i * BLOCK:(i + 1) * BLOCK]).max() for i in range(5)]
    y = dequantize(q, s)
    err = np.abs(y - x)
    step = np.repeat(s, BLOCK)[:10000] / 127
    # 每个数离它最近的整数不超过半格；除法和乘法各差一个 ulp，容差是缩放的 10⁻¹⁵，实测最大是半格的 0.99996 倍
    assert np.all(err <= step / 2 + 1e-15 * np.repeat(s, BLOCK)[:10000])
    assert (err / step).max() == pytest.approx(0.5, abs=1e-3)
    # 每块的绝对值最大值正好变成 ±127，还原以后一点不差
    for i in range(5):
        j = i * BLOCK + np.abs(x[i * BLOCK:(i + 1) * BLOCK]).argmax()
        assert abs(int(q[j])) == 127 and y[j] == x[j]


def test_an_outlier_only_moves_its_own_block():
    x = np.random.default_rng(1).standard_normal(4 * BLOCK)
    x2 = x.copy()
    x2[BLOCK + 5] = 1000.0
    q, s = blockwise_quantize(x)
    q2, s2 = blockwise_quantize(x2)
    # 别的三块一模一样，只有第 2 块的缩放变成 1000，它里面别的数几乎都量化成 0
    for i in (0, 2, 3):
        b = slice(i * BLOCK, (i + 1) * BLOCK)
        assert np.array_equal(q[b], q2[b]) and s[i] == s2[i]
    assert s2[1] == 1000.0
    others = np.delete(np.arange(BLOCK, 2 * BLOCK), 5)
    assert np.mean(q2[others] == 0) > 0.99
    # 整个张量只用一个缩放（块就是整个张量）时，异常值把每一块的误差都放大：几乎所有的数都量化成 0，平均误差是没有异常值时的 100 倍以上，实测约 108 倍
    e_block = np.abs(dequantize(q2, s2) - x2).mean()
    qa, sa = blockwise_quantize(x2, block=x2.size)
    e_tensor = np.abs(dequantize(qa, sa, block=x2.size) - x2).mean()
    assert sa.tolist() == [1000.0] and e_tensor > 100 * np.abs(dequantize(q, s) - x).mean()
    # 按块时只有第 2 块变差，整页的平均误差是整个张量一个缩放时的 1/3.9
    assert e_tensor > 3 * e_block


def test_zero_blocks_fewer_bits_shapes_and_the_bytes_of_the_state():
    # 全是 0 的块不除以它的缩放 0：0/0 的 NaN 转成 int8 碰巧也是 0，所以让浮点的异常直接报错
    with np.errstate(all='raise'):
        q, s = blockwise_quantize(np.zeros((3, 5)), block=4)
    assert q.tolist() == [0] * 15 and s.tolist() == [0.0] * 4
    assert dequantize(q, s, block=4).tolist() == [0.0] * 15
    # 4 bit 是 −7 到 7；二维的输入按行摊平
    q4, s4 = blockwise_quantize(np.array([[1.0, -0.5], [0.25, 0.0]]), block=2, bits=4)
    assert q4.tolist() == [7, -4, 7, 0] and s4.tolist() == [1.0, 0.25]
    # n 个数存成 n 个字节加每块一个 FP32 的缩放：2048 的倍数时每个数 1 + 4/2048 字节，m、v 两份共 2.00390625，正是图里 8-bit 那根条的状态
    n = 8 * BLOCK
    qn, sn = blockwise_quantize(np.random.default_rng(2).standard_normal(n))
    per = (qn.nbytes + sn.astype(np.float32).nbytes) / n
    assert per == 1 + 4 / 2048
    assert 2 * per == state(1, 1024) == 2.00390625


def test_quantize_guards():
    for bad in (0, -1, 2.5, float('nan'), float('inf'), True, np.True_):
        with pytest.raises(ValueError, match=rf'^the block size must be a positive integer, got {re.escape(_js(bad))}$'):
            blockwise_quantize([1.0], block=bad)
    blockwise_quantize([1.0], block=1)
    for bad in (1, 9, 4.5, float('nan'), True, np.True_):
        with pytest.raises(ValueError, match=rf'^bits must be an integer in \[2, 8\], got {re.escape(_js(bad))}$'):
            blockwise_quantize([1.0], bits=bad)
    for ok in (2, 8, 8.0):
        blockwise_quantize([1.0], bits=ok)
    with pytest.raises(ValueError, match='^at least one value$'):
        blockwise_quantize([])
    for bad in (float('nan'), float('inf')):
        with pytest.raises(ValueError, match='^the values must be finite$'):
            blockwise_quantize([1.0, bad])
    q, s = blockwise_quantize(np.ones(5), block=2)
    with pytest.raises(ValueError, match=r'^one scale per block: 5 values in blocks of 2 need 3 scales, got 2$'):
        dequantize(q, s[:2], block=2)
    with pytest.raises(ValueError, match=r'^one scale per block: 5 values in blocks of 2 need 3 scales, got 4$'):
        dequantize(q, np.ones(4), block=2)
    dequantize(q, s, block=2)


def test_bf16_round_is_torch_bfloat16_bit_for_bit():
    rng = np.random.default_rng(3)
    x = (rng.standard_normal(20000) * 10.0 ** rng.uniform(-30, 30, 20000)).astype(np.float32)
    # 正好在两个 BF16 中间的数（低 16 位是 0x8000）：就近偶数，一半往上、一半往下
    ties = ((rng.integers(0x00800000, 0x7F000000, 2000, dtype=np.uint32) & 0xFFFF0000) | 0x8000).view(np.float32)
    edge = np.array([0.0, -0.0, 1.0, 1 + 2**-8, 1 + 2**-8 + 2**-20, 1 - 2**-9, 1 - 2**-9 - 2**-20, 2**-126, 2**-140, -3.0e38], dtype=np.float32)
    for v in (x, ties, -ties, edge):
        want = torch.from_numpy(v).to(torch.bfloat16).to(torch.float32).numpy()
        assert np.array_equal(bf16_round(v).view(np.uint32), want.view(np.uint32))
    # 最大的 BF16 原样不动；float32 最大的数离它超过半个间隔，舍入以后是无穷大（torch 给 inf），这里报错
    assert bf16_round(np.float32(BF16_MAX)) == BF16_MAX
    assert torch.tensor(np.finfo(np.float32).max).to(torch.bfloat16).isinf()
    with pytest.raises(ValueError, match='^a value rounds past the largest BF16 number$'):
        bf16_round(np.finfo(np.float32).max)
    with pytest.raises(ValueError, match='^the values must be finite$'):
        bf16_round([1.0, float('inf')])
    with pytest.raises(ValueError, match='^at least one value$'):
        bf16_round([])


def test_bf16_spacing_and_lost_updates_near_one():
    # 1 往上的下一个 BF16 是 1 + 2⁻⁷，往下是 1 − 2⁻⁸：8 位有效位（7 位存下来）
    assert bf16_round(np.float32(1 + 2**-7)) == 1 + 2**-7
    assert bf16_round(np.float32(1 + 2**-7 - 2**-20)) == 1 + 2**-7
    # 往上的更新小于 2⁻⁸（约 0.0039）就舍回 1，正好 2⁻⁸ 是中点、舍到偶数的 1；大一点就进到 1 + 2⁻⁷
    assert bf16_round(np.float32(1 + 2**-8)) == 1.0
    assert bf16_round(np.float32(1 + 2**-8 + 2**-20)) == 1 + 2**-7
    # 往下的更新小于 2⁻⁹（约 0.0020）就舍回 1
    assert bf16_round(np.float32(1 - 2**-9)) == 1.0
    assert bf16_round(np.float32(1 - 2**-9 - 2**-20)) == 1 - 2**-8
    # 学习率 10⁻³ 时 AdamW 一步约 10⁻³：在 1 附近往哪边都丢；3 × 10⁻³ 往上丢、往下变成 2⁻⁸ ≈ 0.0039
    assert bf16_round(np.float32(1 + 1e-3)) == 1.0 and bf16_round(np.float32(1 - 1e-3)) == 1.0
    assert bf16_round(np.float32(1 + 3e-3)) == 1.0 and bf16_round(np.float32(1 - 3e-3)) == 1 - 2**-8
    # 间隔和数的大小成正比：w 是 2 的幂时往上丢的门槛是 w/256（FP16 有 11 位有效位，1710.03740 v3 写的是 2048 倍）
    for w in (2.0**-10, 2.0**-3, 1.0, 64.0):
        assert bf16_round(np.float32(w + w / 256 * 0.99)) == w
        assert bf16_round(np.float32(w + w / 256 * 1.01)) == w + w / 128
    # 1000 步、每步 +10⁻³：直接在 BF16 里加，一步都没动；在 FP32 的主参数里加，到 2.000，每步再舍成 BF16 给前向用
    w_bf16, w_fp32 = np.float32(1.0), np.float32(1.0)
    for _ in range(1000):
        w_bf16 = bf16_round(w_bf16 + np.float32(1e-3))
        w_fp32 = w_fp32 + np.float32(1e-3)
    assert w_bf16 == 1.0
    # float32 加 1000 次的舍入误差约 10⁻⁵；容差 10⁻⁴，实测 4.5 × 10⁻⁵
    assert w_fp32 == pytest.approx(2.0, abs=1e-4)
    assert bf16_round(w_fp32) == 2.0
    # 小的权重没事：w = 0.01 附近间隔是 2⁻¹⁴ ≈ 6.1 × 10⁻⁵，10⁻³ 的更新留得下
    assert bf16_round(np.float32(0.01 + 1e-3)) != bf16_round(np.float32(0.01))


def test_galore_state_puts_the_projector_on_the_short_side():
    # 4096 × 4096、r = 1024：P 是 4096 × 1024，m、v 是 1024 × 4096，共 3 × 2²²；AdamW 的 m、v 是 2 × 4096²，GaLore 是它的 37.5%
    assert galore_state(4096, 4096, 1024) == 3 * 2**22
    assert galore_state(4096, 4096, 1024) / (2 * 4096**2) == 0.375
    # 长方形：4096 × 11008 时 d_out ≤ d_in，存 4096 × r 的 P 和 r × 11008 的 m、v；转置以后（d_out > d_in）投影成 GQ，Q 是 4096 × r，m、v 是 11008 × r，个数一样
    assert galore_state(4096, 11008, 1024) == 4096 * 1024 + 2 * 11008 * 1024 == 26738688
    assert galore_state(11008, 4096, 1024) == galore_state(4096, 11008, 1024)
    # 是 AdamW 的 m、v（2 × 4096 × 11008）的 29.7%；方阵上 r 到边长的 2/3 时和 AdamW 一样（3dr = 2d²）
    # 容差是四位小数的舍入，实测差 1.2 × 10⁻⁵
    assert galore_state(4096, 11008, 1024) / (2 * 4096 * 11008) == pytest.approx(0.2965, abs=1e-4)
    assert galore_state(3072, 3072, 2048) == 2 * 3072**2
    # 投影放在长的一边就不对了：4096 × 11008 时那样算是 11008r + 2 · 4096r，比论文的少
    assert galore_state(4096, 11008, 1024) != 11008 * 1024 + 2 * 4096 * 1024
    # 和 r 成正比；LoRA 的状态是 2mr + 2nr（同一张表 1），同一个 r 时比 GaLore 多 mr
    for r in (8, 128, 512):
        assert galore_state(4096, 11008, 2 * r) == 2 * galore_state(4096, 11008, r)
        assert 2 * 4096 * r + 2 * 11008 * r - galore_state(4096, 11008, r) == 4096 * r
    for bad in (0, -1, 2.5, float('nan'), True, np.True_):
        for args, name in (((bad, 8, 1), 'd_out'), ((8, bad, 1), 'd_in'), ((8, 8, bad), 'r')):
            with pytest.raises(ValueError, match=rf'^{name} must be a positive integer, got {re.escape(_js(bad))}$'):
                galore_state(*args)
    with pytest.raises(ValueError, match=r'^the rank must be at most min\(d_out, d_in\) = 4, got 5$'):
        galore_state(4, 9, 5)
    assert galore_state(4, 9, 4) == 4 * 4 + 2 * 9 * 4


def test_bytes_per_param_is_zero_ts_and_the_figure():
    # src/lib/zero.ts 的 BYTES_PER_PARAM 就是这里的 BYTES：从那个文件里读出来，AdamW 的 16 字节就是它的合计
    src = open(os.path.join(ROOT, 'src', 'lib', 'zero.ts'), encoding='utf-8').read()
    m = re.search(r'BYTES_PER_PARAM: Readonly<Record<ZeroState, number>> = \{ param: (\d+), grad: (\d+), optim: (\d+) \}', src)
    assert m and tuple(map(int, m.groups())) == (BYTES['param'], BYTES['grad'], BYTES['optim'])
    assert FP32 == 4 and DIM == 4096 and BLOCK == 2048
    assert total(0, 0, 1024) == sum(BYTES.values()) == 16
    row = lambda o, w, r: ' '.join(_js(bytes_per_param(o, w, r)[k]) for k in ('param', 'grad', 'master', 'm', 'v', 'extra'))  # noqa: E731
    assert [row(o, 0, 1024) for o in range(6)] == ['2 2 4 4 4 0', '2 2 4 1 1 0.00390625', '2 2 4 1 1 1', '2 2 4 4 0 0', '2 2 4 0 0.001953125 0', '2 2 4 0 0 0']
    assert [total(o, 0, 1024) for o in range(6)] == [16, 10.00390625, 11, 12, 8.001953125, 8]
    assert [total(o, 1, 1024) for o in range(6)] == [12, 6.00390625, 7, 8, 4.001953125, 4]
    assert [state(2, r) for r in RANKS] == [0.375, 0.75, 1.5, 3, 6]
    # GaLore 那根条的状态（每个参数）就是 galore_state 除以参数个数再乘 4 字节
    for r in RANKS:
        assert state(2, r) == 4 * galore_state(DIM, DIM, r) / DIM**2
    assert OPTS == ('AdamW', '8-bit AdamW', 'GaLore', 'Lion / Muon', 'Adafactor', 'SGD')


def test_figure_twins_match_the_typescript_readouts_with_the_same_guards():
    assert figure_readouts(0, 1024) == {'master': 'FP32，4\u00a0字节', 'adamw': '16\u00a0字节', 'fp32': '4\u00a0字节', 'int8': '1\u00a0字节', 'scale': '0.004\u00a0字节', 'r': '1024', 'each': '1\u00a0字节', 'ratio': '37.5%', 'totals': ['16', '10.004', '11', '12', '8.002', '8']}
    assert figure_readouts(1, 128) == {'master': '不存', 'adamw': '12\u00a0字节', 'fp32': '4\u00a0字节', 'int8': '1\u00a0字节', 'scale': '0.004\u00a0字节', 'r': '128', 'each': '0.125\u00a0字节', 'ratio': '4.6875%', 'totals': ['12', '6.004', '4.375', '8', '4.002', '4']}
    line = lambda w: ' '.join(f'{figure_readouts(w, r)["each"]}/{figure_readouts(w, r)["ratio"]}/{figure_readouts(w, r)["totals"][2]}' for r in RANKS)  # noqa: E731
    assert line(0) == '0.125\u00a0字节/4.6875%/8.375 0.25\u00a0字节/9.375%/8.75 0.5\u00a0字节/18.75%/9.5 1\u00a0字节/37.5%/11 2\u00a0字节/75%/14'
    assert line(1) == '0.125\u00a0字节/4.6875%/4.375 0.25\u00a0字节/9.375%/4.75 0.5\u00a0字节/18.75%/5.5 1\u00a0字节/37.5%/7 2\u00a0字节/75%/10'
    # 每个读数在每个设定上都离进位的中点远：字节乘 1000 要么是整数（精确），要么离 .5 在末位的 0.4 以外（最近的是 10.00390625 的 0.40625）；比例乘 10⁶ 是整数
    for w in (0, 1):
        for r in RANKS:
            for x in [v for o in range(6) for v in (total(o, w, r), *bytes_per_param(o, w, r).values())]:
                f = x * 1000 - math.floor(x * 1000)
                assert f == 0 or abs(f - 0.5) > 0.4, x
            assert (state(2, r) / state(0, r) * 10**6).is_integer()
    # 写法和 omFmt、omPct 一样：toFixed 在两边一样近时取大的（0.0625、2.0625 是精确的中点，取 0.063、2.063）
    assert [figure_fmt(x) for x in (16, 10.00390625, 8.001953125, 0.00390625, 0.001953125, 8.375, 0.125, 0, 0.0625, 2.0625)] == ['16', '10.004', '8.002', '0.004', '0.002', '8.375', '0.125', '0', '0.063', '2.063']
    assert [figure_pct(x) for x in (0.046875, 0.09375, 0.1875, 0.375, 0.75, 1)] == ['4.6875%', '9.375%', '18.75%', '37.5%', '75%', '100%']
    # 守卫和 src/lib/opt-memory.ts 一样，数照 TypeScript 的 String 打印；开关和 r 接受 1.0、1024.0
    assert figure_readouts(1.0, 1024.0) == figure_readouts(1, 1024)
    for bad in (-1, 6, 2.5, float('nan'), True, np.True_):
        with pytest.raises(ValueError, match=rf'^the optimizer index is an integer in \[0, 5\], got {re.escape(_js(bad))}$'):
            bytes_per_param(bad, 0, 1024)
    for ok in (0, 5):
        bytes_per_param(ok, 0, 1024)
    for bad in (-1, 2, 0.5, float('nan'), True, np.True_):
        with pytest.raises(ValueError, match=rf'^the master switch is 0 or 1, got {re.escape(_js(bad))}$'):
            figure_readouts(bad, 1024)
    for bad in (64, 127, 129, 4096, 1000, float('nan'), np.True_):
        with pytest.raises(ValueError, match=rf'^the rank is one of 128, 256, 512, 1024, 2048, got {re.escape(_js(bad))}$'):
            bytes_per_param(0, 0, bad)
    for ok in (128, 2048):
        bytes_per_param(2, 1, ok)
    for bad in (-1e-9, float('nan'), float('inf'), True):
        with pytest.raises(ValueError, match=rf'^a non-negative finite number of bytes, got {re.escape(_js(bad))}$'):
            figure_fmt(bad)
        with pytest.raises(ValueError, match=rf'^a non-negative finite ratio, got {re.escape(_js(bad))}$'):
            figure_pct(bad)


def test_the_calc_answer_numbers():
    gb = lambda o, w: 7e9 * total(o, w, 1024) / 1e9  # noqa: E731
    # 7B、1 GB 按 10⁹ 字节：AdamW 112 GB（zero-fsdp 的计算题也是 112）、Lion / Muon 84、8-bit AdamW 70.03、Adafactor 56.01、SGD 56
    assert [round(gb(o, 0), 2) for o in (0, 3, 1, 4, 5)] == [112, 84, 70.03, 56.01, 56]
    # 不存主参数：84、56、42.03、28.01、28
    assert [round(gb(o, 1), 2) for o in (0, 3, 1, 4, 5)] == [84, 56, 42.03, 28.01, 28]
    # 光是优化器状态（不含主参数）：AdamW 56 GB，8-bit 14.03 GB，Lion / Muon 28 GB
    assert [round(7 * state(o, 1024), 2) for o in (0, 1, 3)] == [56, 14.03, 28]
    # 8-bit 的状态是 AdamW 的 25.05%，缩放只占 8-bit 状态的 0.2%；两个容差都是写出来的位数的舍入，实测差 1.2 × 10⁻⁵ 和 6.8 × 10⁻⁷
    assert state(1, 1024) / state(0, 1024) == pytest.approx(0.2505, abs=1e-4)
    assert bytes_per_param(1, 0, 1024)['extra'] / state(1, 1024) == pytest.approx(0.00195, abs=1e-5)
    # 80 GB 的卡：AdamW 加 FP32 主参数时 16 字节，80 GB 最多放 50 亿个参数的模型状态（激活值另算）
    assert 80e9 / total(0, 0, 1024) == 5e9
```

- [ ] **Step 2: 跑 pytest，确认失败**

Run: `npm run test:py -- solutions/optimization/test_optimizer_memory.py`
Expected：收集时报 `ModuleNotFoundError: No module named 'optimizer_memory'`（`1 error`）。

- [ ] **Step 3: 解法**

新建 `solutions/optimization/optimizer_memory.py`：

```python
"""优化器状态的显存（optimizer-memory 的解法，本页可选，没有手撕题）：按块量化、BF16 的舍入和 GaLore 的状态数，NumPy。

blockwise_quantize 照 2110.02861 v2 第 2.1 节的按块量化（每块一个缩放 s_b = max|x_b|，论文记成 N_b），但用线性的 2·levels + 1 个整数，不做论文的动态量化；
bf16_round 用 float32 的位截断加就近偶数舍入，测试拿 `torch`（2.12.0、2.15.0）的 float32 到 bfloat16 的转换逐个核对；
galore_state 是 2403.03507 v2 第 4.4 节和表 1 的状态数（只用一个投影矩阵，放在短的一边）。
bytes_per_param、figure_readouts 是图的 TypeScript 孪生，和 src/lib/opt-memory.ts 的 omBytes、omReadouts 逐个对上，守卫和错误信息一样。
"""
import decimal
import math
import numbers

import numpy as np

BLOCK = 2048  # 2110.02861 v2 第 2.1 节的块大小
BF16_MAX = 3.3895313892515355e38  # BF16 最大的有限数 (2 − 2⁻⁷) · 2¹²⁷


def _num(x):
    """和 TypeScript 的 number 对应：int、float 和 NumPy 的数都算，bool 不算"""
    return isinstance(x, numbers.Real) and not isinstance(x, (bool, np.bool_))


def _js(x):
    """标量按 TypeScript 的 String(x) 打印（NaN、Infinity、2 而不是 2.0），错误信息和 src/lib/opt-memory.ts 的一样"""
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


def _check_quant(block, bits):
    if not (_num(block) and math.isfinite(block) and block == int(block) and block >= 1):
        raise ValueError(f'the block size must be a positive integer, got {_js(block)}')
    if not (_num(bits) and math.isfinite(bits) and bits == int(bits) and 2 <= bits <= 8):
        raise ValueError(f'bits must be an integer in [2, 8], got {_js(bits)}')


def _check_values(x):
    if x.size == 0:
        raise ValueError('at least one value')
    if not np.all(np.isfinite(x)):
        raise ValueError('the values must be finite')


def _check_shape(d_out, d_in, r):
    for name, v in (('d_out', d_out), ('d_in', d_in), ('r', r)):
        if not (_num(v) and math.isfinite(v) and v == int(v) and v >= 1):
            raise ValueError(f'{name} must be a positive integer, got {_js(v)}')
    if r > min(d_out, d_in):
        raise ValueError(f'the rank must be at most min(d_out, d_in) = {_js(min(d_out, d_in))}, got {_js(r)}')


# @region:main
def blockwise_quantize(x, block=BLOCK, bits=8):
    # @step:1 摊平以后每 block 个数一块，每块记下自己的绝对值最大值，就是这一块的缩放
    _check_quant(block, bits)
    x = np.asarray(x, dtype=np.float64).ravel()
    _check_values(x)
    levels = 2 ** (int(bits) - 1) - 1  # 8 bit 是 127
    pad = (-x.size) % int(block)
    xb = np.concatenate([x, np.zeros(pad)]).reshape(-1, int(block))
    scales = np.abs(xb).max(axis=1)
    # @step:2 每块除以自己的缩放落进 [−1, 1]，再就近取一个整数；全是 0 的块缩放是 0，整数也都是 0
    safe = np.where(scales > 0, scales, 1.0)
    q = np.rint(xb / safe[:, None] * levels).astype(np.int8)
    # 💡 一个异常值只放大它所在那一块的缩放，别的块的精度不受影响
    return q.ravel()[: x.size], scales


def dequantize(q, scales, block=BLOCK, bits=8):
    # @step:3 乘回各自的缩放；每个数的误差不超过本块缩放的 1/(2·levels)
    _check_quant(block, bits)
    q = np.asarray(q).ravel()
    scales = np.asarray(scales, dtype=np.float64)
    need = -(-q.size // int(block))
    if scales.shape != (need,):
        msg = f'one scale per block: {q.size} values in blocks of {_js(block)}'
        raise ValueError(f'{msg} need {need} scales, got {scales.size}')
    levels = 2 ** (int(bits) - 1) - 1
    return q.astype(np.float64) / levels * np.repeat(scales, int(block))[: q.size]


def bf16_round(x):
    # @step:4 BF16 就是 float32 的高 16 位，低 16 位按就近偶数舍入进高位，再清零
    x = np.asarray(x, dtype=np.float32)
    _check_values(x)
    b = x.view(np.uint32).astype(np.uint64)
    b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000
    y = b.astype(np.uint32).view(np.float32)
    if not np.all(np.isfinite(y)):
        raise ValueError('a value rounds past the largest BF16 number')
    # ⚠️ 1 附近 BF16 往上的间隔是 2⁻⁷、往下是 2⁻⁸：比间隔的一半还小的更新直接被舍掉
    return y


def galore_state(d_out, d_in, r):
    # @step:5 GaLore 只用一个投影矩阵、放在短的一边，d_out ≤ d_in 时存 d_out × r 的 P 和 r × d_in 的 PᵀG 的 m、v
    _check_shape(d_out, d_in, r)
    short, long = min(d_out, d_in), max(d_out, d_in)
    return short * r + 2 * long * r
# @endregion


OPTS = ('AdamW', '8-bit AdamW', 'GaLore', 'Lion / Muon', 'Adafactor', 'SGD')
RANKS = (128, 256, 512, 1024, 2048)
DIM = 4096  # 图里的矩阵是 4096 × 4096
BYTES = {'param': 2, 'grad': 2, 'optim': 12}  # src/lib/zero.ts 的 BYTES_PER_PARAM，测试从那个文件里读出来核对
FP32 = BYTES['optim'] // 3  # 主参数、m、v 各一个 FP32


def _check_opt(opt):
    if not (_num(opt) and math.isfinite(opt) and opt == int(opt) and 0 <= opt <= 5):
        raise ValueError(f'the optimizer index is an integer in [0, 5], got {_js(opt)}')


def _check_master(master):
    if not (_num(master) and master in (0, 1)):
        raise ValueError(f'the master switch is 0 or 1, got {_js(master)}')


def _check_rank(r):
    if not (_num(r) and r in RANKS):
        raise ValueError(f'the rank is one of 128, 256, 512, 1024, 2048, got {_js(r)}')


def bytes_per_param(opt, master, r):
    """第 opt 种优化器每个参数各部分的字节，和 omBytes 一样：参数、梯度、主参数、m、v、其他（8-bit 的缩放、GaLore 的投影矩阵）。"""
    _check_opt(opt)
    _check_master(master)
    _check_rank(r)
    b = {'param': BYTES['param'], 'grad': BYTES['grad'], 'master': FP32 if master == 0 else 0, 'm': 0, 'v': 0, 'extra': 0}
    if opt == 0:
        b['m'] = b['v'] = FP32
    elif opt == 1:
        b['m'] = b['v'] = 1
        b['extra'] = 2 * FP32 / BLOCK
    elif opt == 2:
        b['m'] = b['v'] = b['extra'] = FP32 * r / DIM
    elif opt == 3:
        b['m'] = FP32
    elif opt == 4:
        b['v'] = FP32 * 2 * DIM / (DIM * DIM)
    return b


def total(opt, master, r):
    return sum(bytes_per_param(opt, master, r).values())


def state(opt, r):
    b = bytes_per_param(opt, 0, r)
    return b['m'] + b['v'] + b['extra']


def _fixed(x, digits):
    """TypeScript 的 Number(x.toFixed(digits)) 再 String：正数的 toFixed 在精确的二进制值上四舍五入（两边一样近取大的）"""
    q = decimal.Decimal(x).quantize(decimal.Decimal(1).scaleb(-digits), rounding=decimal.ROUND_HALF_UP)
    return _js(float(q))


def figure_fmt(x):
    """字节的写法，和 omFmt 一样：最多三位小数，末尾的 0 去掉。"""
    if not (_num(x) and x >= 0 and math.isfinite(x)):
        raise ValueError(f'a non-negative finite number of bytes, got {_js(x)}')
    return _fixed(x, 3)


def figure_pct(x):
    """比例的写法，和 omPct 一样：百分数，最多四位小数。"""
    if not (_num(x) and x >= 0 and math.isfinite(x)):
        raise ValueError(f'a non-negative finite ratio, got {_js(x)}')
    return _fixed(x * 100, 4) + '%'


def figure_readouts(master, r):
    """OptMemoryExplorer 的读数：和 src/lib/opt-memory.ts 的 omReadouts 一样，数和「字节」之间是不换行的空格。"""
    _check_master(master)
    _check_rank(r)
    return {
        'master': 'FP32，4\u00a0字节' if master == 0 else '不存',
        'adamw': f'{figure_fmt(total(0, master, r))}\u00a0字节',
        'fp32': f'{figure_fmt(FP32)}\u00a0字节',
        'int8': f'{figure_fmt(bytes_per_param(1, master, r)["m"])}\u00a0字节',
        'scale': f'{figure_fmt(bytes_per_param(1, master, r)["extra"])}\u00a0字节',
        'r': _js(r),
        'each': f'{figure_fmt(bytes_per_param(2, master, r)["m"])}\u00a0字节',
        'ratio': figure_pct(state(2, r) / state(0, r)),
        'totals': [figure_fmt(total(i, master, r)) for i in range(6)],
    }
```

`torch` 2.12.0、2.15.0 都没有 8-bit 优化器和 GaLore（`bitsandbytes`、`galore-torch` 不在依赖里），这两样按论文的式子和性质核对；BF16 的舍入和 `torch` 的 float32 到 bfloat16 的转换逐位核对，两个版本在测试的数上一样（就近偶数舍入），float32 最大的数两个版本都舍成无穷，本文件改成报错。按块量化用的是线性的 8 bit（$-127$ 到 127），不是论文的动态树量化：测试要核对的是按块的两点（误差不超过半格、块里绝对值最大的数还原以后不差）和异常值只影响本块，这和码本是线性的还是非线性的无关，页面写明了这一点。`galore_state` 的参数写成 `d_out`、`d_in`，不用论文的 $m$、$n$：本页的 $m$ 是一阶矩。图的孪生（`bytes_per_param`、`figure_readouts`）和 `src/lib/opt-memory.ts` 逐个对上（读数里数和「字节」之间是 `\u00a0`，每个设定上的字节和比例都离四舍五入的中点远，`test_figure_twins` 也查一遍），守卫的错误信息一样；`_check_quant`、`_check_values`、`_check_shape` 只在 Python 里（TypeScript 没有量化）。测试用正则从 `src/lib/zero.ts` 读出 `BYTES_PER_PARAM`，那一行改了格式时测试会失败，不会悄悄跳过。全是 0 的块不除以它的缩放：$0/0$ 的 NaN 转成 `int8` 在 macOS 的 NumPy 上碰巧是 0，所以测试在 `np.errstate(all='raise')` 里量化全是 0 的输入。不用 SciPy，不依赖时间和 libm 的最后几位。

- [ ] **Step 4: 跑 pytest，确认通过**

Run: `npm run test:py -- solutions/optimization/test_optimizer_memory.py`，再用 `/private/tmp/p8d-t215/bin/python -m pytest solutions/optimization/test_optimizer_memory.py` 跑一次（没有这个 venv 就跳过）
Expected：两次都是 `10 passed`（`torch` 2.12.0 和 2.15.0）。跑完 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/optimization/test_optimizer_memory.py -o addopts= -q`，看到失败后恢复（先 `cp` 要改的文件到 `.superpowers/sdd/14b-logs/bak/`，看完 `cp` 回来，再 `cmp`；每次跑之前清掉 `__pycache__`）。前 53 条改 `solutions/optimization/optimizer_memory.py`，最后一条改 `src/lib/zero.ts`（`\n` 是换行）：

`solutions/optimization/optimizer_memory.py`：

1. `    levels = 2 ** (int(bits) - 1) - 1  # 8 bit 是 127\n` 改成 `    levels = 2 ** (int(bits) - 1)  # 8 bit 是 127\n`（量化的级数写成 128）：`3 failed`
2. `    scales = np.abs(xb).max(axis=1)\n` 改成 `    scales = np.full(xb.shape[0], np.abs(xb).max())\n`（整个张量一个缩放）：`3 failed`
3. `    scales = np.abs(xb).max(axis=1)\n` 改成 `    scales = np.abs(xb).mean(axis=1)\n`（缩放取平均而不是最大）：`3 failed`
4. `    q = np.rint(xb / safe[:, None] * levels).astype(np.int8)\n` 改成 `    q = np.trunc(xb / safe[:, None] * levels).astype(np.int8)\n`（截断而不是就近取整）：`3 failed`
5. `    q = np.rint(xb / safe[:, None] * levels).astype(np.int8)\n` 改成 `    q = np.floor(xb / safe[:, None] * levels).astype(np.int8)\n`（向下取整）：`2 failed`
6. `    pad = (-x.size) % int(block)\n` 改成 `    pad = x.size % int(block)\n`（补齐的个数算错）：`3 failed`
7. `    return q.ravel()[: x.size], scales\n` 改成 `    return q.ravel(), scales\n`（补上的 0 也返回）：`3 failed`
8. `    safe = np.where(scales > 0, scales, 1.0)\n` 改成 `    safe = scales\n`（全是 0 的块也除以它的缩放 0）：`1 failed`
9. `    return q.astype(np.float64) / levels * np.repeat(scales, int(block))[: q.size]\n` 改成 `    return q.astype(np.float64) / (levels + 1) * np.repeat(scales, int(block))[: q.size]\n`（还原时除以 levels + 1）：`2 failed`
10. `    return q.astype(np.float64) / levels * np.repeat(scales, int(block))[: q.size]\n` 改成 `    return q.astype(np.float64) / levels * np.tile(scales, int(block))[: q.size]\n`（缩放按块交错而不是按块重复）：`2 failed`
11. `    if scales.shape != (need,):\n` 改成 `    if scales.size < need:\n`（缩放多了不报错）：`1 failed`
12. `need {need} scales, got {scales.size}')` 改成 `need {need} scales, got {need}')`（错误信息里的个数写错）：`1 failed`
13. `    b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000\n` 改成 `    b = (b + 0x8000) & 0xFFFF0000\n`（中点都往上舍（不是就近偶数））：`2 failed`
14. `    b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000\n` 改成 `    b = b & 0xFFFF0000\n`（直接截断低 16 位）：`2 failed`
15. `    b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000\n` 改成 `    b = (b + 0x7FFF + ((b >> 15) & 1)) & 0xFFFF0000\n`（偶数看错了位）：`2 failed`
16. `    b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000\n` 改成 `    b = (b + 0x7FFF) & 0xFFFF0000\n`（中点都往下舍）：`2 failed`
17. `    b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000\n` 改成 `    b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFE0000\n`（多清了一位（7 位尾数变 6 位））：`2 failed`
18. `    if not np.all(np.isfinite(y)):\n` 改成 `    if False:\n`（舍到无穷不报错）：`1 failed`
19. `    return short * r + 2 * long * r\n` 改成 `    return long * r + 2 * short * r\n`（投影矩阵放在长的一边）：`1 failed`
20. `    short, long = min(d_out, d_in), max(d_out, d_in)\n` 改成 `    short, long = d_out, d_in\n`（总是投影 d_out 那一边）：`1 failed`
21. `    return short * r + 2 * long * r\n` 改成 `    return short * short + 2 * long * r\n`（投影矩阵按满秩算，不随 r 变）：`2 failed`
22. `    return short * r + 2 * long * r\n` 改成 `    return short * r + 2 * long * 1024\n`（m、v 不随 r 变）：`2 failed`
23. `    return short * r + 2 * long * r\n` 改成 `    return short * r + long * r\n`（m、v 只算一个）：`2 failed`
24. `    return short * r + 2 * long * r\n` 改成 `    return 2 * long * r\n`（不算投影矩阵）：`2 failed`
25. `    if r > min(d_out, d_in):\n` 改成 `    if r > max(d_out, d_in):\n`（秩只要不超过长的一边）：`1 failed`
26. `        if not (_num(v) and math.isfinite(v) and v == int(v) and v >= 1):\n` 改成 `        if not (_num(v) and math.isfinite(v) and v >= 1):\n`（形状不必是整数）：`1 failed`
27. `        if not (_num(v) and math.isfinite(v) and v == int(v) and v >= 1):\n` 改成 `        if not (_num(v) and math.isfinite(v) and v == int(v) and v >= 0):\n`（形状可以是 0）：`1 failed`
28. `    return isinstance(x, numbers.Real) and not isinstance(x, (bool, np.bool_))\n` 改成 `    return isinstance(x, numbers.Real)\n`（收下 True、False）：`3 failed`
29. `    if not (_num(bits) and math.isfinite(bits) and bits == int(bits) and 2 <= bits <= 8):\n` 改成 `    if not (_num(bits) and math.isfinite(bits) and bits == int(bits) and 1 <= bits <= 8):\n`（收下 1 bit）：`1 failed`
30. `    if not (_num(block) and math.isfinite(block) and block == int(block) and block >= 1):\n` 改成 `    if not (_num(block) and math.isfinite(block) and block >= 1):\n`（块大小不必是整数）：`1 failed`
31. `    if x.size == 0:\n` 改成 `    if False:\n`（空数组不报错）：`2 failed`
32. `    if not np.all(np.isfinite(x)):\n        raise ValueError('the values must be finite')\n` 改成 `    if False:\n        raise ValueError('the values must be finite')\n`（收下 NaN、无穷）：`2 failed`
33. `'master': FP32 if master == 0 else 0,` 改成 `'master': 2 if master == 0 else 0,`（主参数按 BF16 算）：`3 failed`
34. `    if opt == 0:\n        b['m'] = b['v'] = FP32\n` 改成 `    if opt == 0:\n        b['m'] = FP32\n`（Adam 的两个矩只算一个）：`3 failed`
35. `        b['extra'] = 2 * FP32 / BLOCK\n` 改成 `        b['extra'] = 0\n`（不算 8-bit 的缩放）：`4 failed`
36. `        b['extra'] = 2 * FP32 / BLOCK\n` 改成 `        b['extra'] = 2 * FP32 / 256\n`（缩放的块大小写成 256）：`4 failed`
37. `        b['extra'] = 2 * FP32 / BLOCK\n` 改成 `        b['extra'] = FP32 / BLOCK\n`（m、v 共用一个缩放）：`4 failed`
38. `        b['m'] = b['v'] = b['extra'] = FP32 * r / DIM\n` 改成 `        b['m'] = b['v'] = b['extra'] = FP32 * 1024 / DIM\n`（GaLore 不随 r 变）：`2 failed`
39. `        b['m'] = b['v'] = b['extra'] = FP32 * r / DIM\n` 改成 `        b['m'] = b['v'] = FP32 * r / DIM\n`（GaLore 不算投影矩阵）：`2 failed`
40. `    elif opt == 3:\n        b['m'] = FP32\n` 改成 `    elif opt == 3:\n        b['v'] = FP32\n`（Lion / Muon 的动量记成 v）：`1 failed`
41. `        b['v'] = FP32 * 2 * DIM / (DIM * DIM)\n` 改成 `        b['v'] = FP32 * DIM / (DIM * DIM)\n`（Adafactor 只存行）：`2 failed`
42. `        b['v'] = FP32 * 2 * DIM / (DIM * DIM)\n` 改成 `        b['m'] = FP32 * 2 * DIM / (DIM * DIM)\n`（Adafactor 的二阶矩记成 m）：`1 failed`
43. `    return b\n` 改成 `    if opt == 5:\n        b['m'] = FP32\n    return b\n`（SGD 带上动量）：`3 failed`
44. `BYTES = {'param': 2, 'grad': 2, 'optim': 12}` 改成 `BYTES = {'param': 2, 'grad': 4, 'optim': 12}`（梯度按 FP32 算）：`3 failed`
45. `    q = decimal.Decimal(x).quantize(decimal.Decimal(1).scaleb(-digits), rounding=decimal.ROUND_HALF_UP)\n` 改成 `    q = decimal.Decimal(x).quantize(decimal.Decimal(1).scaleb(-digits), rounding=decimal.ROUND_HALF_EVEN)\n`（中点舍到偶数（toFixed 取大的））：`1 failed`
46. `    return _fixed(x * 100, 4) + '%'\n` 改成 `    return _fixed(x * 100, 2) + '%'\n`（百分数只留两位）：`1 failed`
47. `        'ratio': figure_pct(state(2, r) / state(0, r)),\n` 改成 `        'ratio': figure_pct(state(2, r) / total(0, master, r)),\n`（比例除以 AdamW 的合计）：`1 failed`
48. `        'master': 'FP32，4\u00a0字节' if master == 0 else '不存',\n` 改成 `        'master': 'FP32' if master == 0 else '不存',\n`（主参数的读数少了字节）：`1 failed`
49. `        'adamw': f'{figure_fmt(total(0, master, r))}\u00a0字节',\n` 改成 `        'adamw': f'{figure_fmt(total(0, master, r))} 字节',\n`（读数里数和单位之间是普通的空格）：`1 failed`
50. `    if not (_num(master) and master in (0, 1)):\n` 改成 `    if not (_num(master) and master in (0, 1, 2)):\n`（开关收下 2）：`1 failed`
51. `    if not (_num(opt) and math.isfinite(opt) and opt == int(opt) and 0 <= opt <= 5):\n` 改成 `    if not (_num(opt) and math.isfinite(opt) and opt == int(opt) and 0 <= opt <= 6):\n`（优化器的序号收下 6）：`1 failed`
52. `    if not (_num(r) and r in RANKS):\n` 改成 `    if not (_num(r) and (r in RANKS or r == 64)):\n`（秩收下 64）：`1 failed`
53. `    if not (_num(x) and x >= 0 and math.isfinite(x)):\n        raise ValueError(f'a non-negative finite number of bytes` 改成 `    if not (_num(x) and math.isfinite(x)):\n        raise ValueError(f'a non-negative finite number of bytes`（字节收下负数）：`1 failed`
54. `        'totals': [figure_fmt(total(i, master, r)) for i in range(6)],\n` 改成 `        'totals': [figure_fmt(total(i, master, r)) for i in range(5)],\n`（合计少了 SGD）：`1 failed`
`src/lib/zero.ts`：

55. `export const BYTES_PER_PARAM: Readonly<Record<ZeroState, number>> = { param: 2, grad: 2, optim: 12 };` 改成 `export const BYTES_PER_PARAM: Readonly<Record<ZeroState, number>> = { param: 2, grad: 2, optim: 14 };`（zero.ts 的优化器状态改成 14 字节）：`1 failed`

这 55 条覆盖了 brief 要的几类：主参数按 BF16 算（33）、Adam 的两个矩只算一个（34，GaLore 的是 23）、不算 8-bit 的缩放或把块大小写成 256、m 和 v 共用一个缩放（35 到 37）、GaLore 的投影放在长的一边或总放在 $d_{\text{out}}$ 一边（19、20）和不随 $r$ 变（21、22、38）、`src/lib/zero.ts` 的优化器状态从 12 字节改成 14（55，Python 的测试从那个文件里读出 16 字节），再加上量化的级数、整个张量一个缩放、截断和向下取整、BF16 不按就近偶数舍入或直接截断、每个守卫的两侧和图的孪生（第 49 条把读数里数和「字节」之间不换行的空格换成普通空格）。第 8 条（全是 0 的块除以它的缩放 0）要测试在 `np.errstate(all='raise')` 里才抓得到；`_num` 去掉 `np.bool_` 那一半是等价的（`np.bool_` 不是 `numbers.Real`），所以第 28 条改成连 `bool` 也收下。两个 Python 上 55 条都被抓到，每条失败的测试数一样。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/optimizer-memory.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'optimization/optimizer-memory/';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const SLIDERS = ['主参数', 'GaLore 的 r'] as const;
const TITLE = '「优化器状态与显存：8-bit 优化器、GaLore 与主参数」那一页';

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, name: string) => fig.getByRole('slider', { name, exact: true });
const READS = ['master', 'adamw', 'fp32', 'int8', 'scale', 'r', 'each', 'ratio'] as const;
const reads = (fig: Locator) => Promise.all(READS.map((k) => fig.locator(`[data-v="${k}"]`).textContent()));
const totals = (fig: Locator) => fig.locator('text.omx__total').allTextContents();
/** KaTeX 的公式：按源码找（渲染出来的字和 MathML 混在一起，不好按文字比） */
const tex = (loc: Locator, s: string) => expect(loc.locator('annotation[encoding="application/x-tex"]', { hasText: s }), s).not.toHaveCount(0);
/** 读数里数和「字节」之间是不换行的空格 */
const B = (x: string) => `${x}\u00a0字节`;
const FIXED = [B('4'), B('1'), B('0.004')];

/** 滑块先到最左边，再往右走 n 档 */
async function to(fig: Locator, name: string, n: number) {
  await slider(fig, name).press('Home');
  for (let i = 0; i < n; i++) await slider(fig, name).press('ArrowRight');
}

/** 两个取值都在自己的格子里、只占一行（「1024」「2048」放不下时伸出格子） */
async function inside(fig: Locator, at: string) {
  const vals = fig.locator('.viz-slider__value');
  const over = await vals.evaluateAll((els) => els.map((el) => el.scrollWidth - el.clientWidth));
  expect(over, at).toHaveLength(2);
  for (const o of over) expect(o, `${at}: value inside its column`).toBeLessThanOrEqual(0);
  const lines = await vals.evaluateAll((els) => els.map((el) => el.getBoundingClientRect().height / parseFloat(getComputedStyle(el).fontSize)));
  for (const h of lines) expect(h, `${at}: one line`).toBeLessThan(2);
}

test('every slider track is wider than 100px, every name and value fits, and the master switch and the rank move the bars', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.omx');
  for (const name of SLIDERS) {
    expect((await slider(fig, name).boundingBox())!.width, name).toBeGreaterThan(100);
    expect((await fig.locator('.viz-slider__label span', { hasText: new RegExp(`^${name}$`) }).boundingBox())!.height, name).toBeLessThan(30);
  }
  // 初值：存 FP32 的主参数，r = 1024
  for (const [name, v] of [['主参数', 'FP32'], ['GaLore 的 r', '1024']] as const) await expect(slider(fig, name), name).toHaveAttribute('aria-valuetext', v);
  for (const [a, v] of [['data-master', '0'], ['data-r', '1024']] as const) await expect(box, a).toHaveAttribute(a, v);
  expect(await reads(fig)).toEqual([`FP32，${B('4')}`, B('16'), ...FIXED, '1024', B('1'), '37.5%']);
  expect(await totals(fig)).toEqual(['16', '10.004', '11', '12', '8.002', '8']);
  await expect(fig.locator('rect.omx__seg--master:not(.omx__swatch)')).toHaveCount(6);
  await inside(fig, 'FP32、r = 1024');
  // 不存主参数：每根条去掉 4 字节
  await slider(fig, '主参数').press('End');
  await expect(slider(fig, '主参数')).toHaveAttribute('aria-valuetext', '不存');
  await expect(box).toHaveAttribute('data-master', '1');
  expect(await reads(fig)).toEqual(['不存', B('12'), ...FIXED, '1024', B('1'), '37.5%']);
  expect(await totals(fig)).toEqual(['12', '6.004', '7', '8', '4.002', '4']);
  await expect(fig.locator('.omx__row-read[data-hl="master"]')).toHaveText(`主参数 不存，更新直接写进 BF16 的参数：AdamW 合计 ${B('12')}`);
  await expect(fig.locator('rect.omx__seg--master:not(.omx__swatch)')).toHaveCount(0);
  await inside(fig, '不存、r = 1024');
  // r 的两端：128 和 2048
  await slider(fig, 'GaLore 的 r').press('Home');
  await expect(slider(fig, 'GaLore 的 r')).toHaveAttribute('aria-valuetext', '128');
  await expect(box).toHaveAttribute('data-r', '128');
  expect(await reads(fig)).toEqual(['不存', B('12'), ...FIXED, '128', B('0.125'), '4.6875%']);
  expect((await totals(fig))[2]).toBe('4.375');
  await inside(fig, '不存、r = 128');
  await slider(fig, 'GaLore 的 r').press('End');
  await expect(slider(fig, 'GaLore 的 r')).toHaveAttribute('aria-valuetext', '2048');
  expect(await reads(fig)).toEqual(['不存', B('12'), ...FIXED, '2048', B('2'), '75%']);
  expect((await totals(fig))[2]).toBe('10');
  await inside(fig, '不存、r = 2048');
  await slider(fig, '主参数').press('Home');
  expect(await totals(fig)).toEqual(['16', '10.004', '14', '12', '8.002', '8']);
  await inside(fig, 'FP32、r = 2048');
  await to(fig, 'GaLore 的 r', 0);
  expect((await totals(fig))[2]).toBe('8.375');
  await inside(fig, 'FP32、r = 128');
  await to(fig, 'GaLore 的 r', 3);
  expect(await reads(fig)).toEqual([`FP32，${B('4')}`, B('16'), ...FIXED, '1024', B('1'), '37.5%']);
  expect(errors).toEqual([]);
});

/** 指着一段条：点在它的中心 */
async function pointAtSeg(page: Page, seg: Locator, mobile: boolean) {
  await seg.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  const b = (await seg.boundingBox())!;
  const xy = { x: b.x + b.width / 2, y: b.y + b.height / 2 };
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy)).toBe(await seg.getAttribute('class'));
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}

const PAIRS = ['bf16', 'master', 'm', 'v', 'extra'] as const;
const seg = (fig: Locator, opt: number, part: string) => fig.locator(`rect.omx__seg--${part}[data-opt="${opt}"]`);

test('each readout row lights its group of segments, and pointing at a segment lights its row', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  // 每个 key 在图里挂一组、一行读数，页面上没有别的地方挂（解法不挂 key）；图例的五对没有 key：BF16 点亮哪组都变淡，主参数只讲 master，m、v、缩放和投影矩阵讲 moments 和 galore
  const WANT = { master: ['0.25', '1', '0.25', '0.25', '0.25'], moments: ['0.25', '0.25', '1', '1', '1'], galore: ['0.25', '0.25', '1', '1', '1'] } as const;
  const COUNT = { master: 6, moments: 7, galore: 3 } as const;
  for (const key of ['master', 'moments', 'galore'] as const) {
    const fig = await open(page);
    const row = fig.locator(`.omx__row-read[data-hl="${key}"]`);
    await row.scrollIntoViewIfNeeded();
    await point(row, mobile);
    await expect(fig.locator(`.omx__${key}`), key).toHaveAttribute('data-hl-on', '');
    await expect(fig.locator(`.omx__${key} rect.omx__seg`), key).toHaveCount(COUNT[key]);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(2);
    for (const [i, p] of PAIRS.entries()) await expect(fig.locator(`.omx__pair--${p}`), `${key} ${p}`).toHaveCSS('opacity', WANT[key][i]);
  }
  // 不存主参数时 master 组是空的，点亮第一行时「主参数」那一对也变淡
  let fig = await open(page);
  await slider(fig, '主参数').press('End');
  await point(fig.locator('.omx__row-read[data-hl="master"]'), mobile);
  await expect(fig.locator('.omx__master')).toHaveAttribute('data-hl-on', '');
  for (const p of PAIRS) await expect(fig.locator(`.omx__pair--${p}`), `empty master ${p}`).toHaveCSS('opacity', '0.25');
  fig = await open(page);
  const lit = fig.locator('.omx__row-read[data-hl-on]');
  // 指着 AdamW 的主参数、AdamW 的 v、GaLore 的投影矩阵、Lion / Muon 的主参数、Adafactor 的主参数、GaLore 的 m；触屏上再点一次同一个 key 会取消，所以相邻两次指的 key 都不一样
  await pointAtSeg(page, seg(fig, 0, 'master'), mobile);
  await expect(lit).toHaveAttribute('data-hl', 'master');
  await pointAtSeg(page, seg(fig, 0, 'v'), mobile);
  await expect(lit).toHaveAttribute('data-hl', 'moments');
  await pointAtSeg(page, seg(fig, 2, 'extra'), mobile);
  await expect(lit).toHaveAttribute('data-hl', 'galore');
  await pointAtSeg(page, seg(fig, 3, 'master'), mobile);
  await expect(lit).toHaveAttribute('data-hl', 'master');
  await pointAtSeg(page, seg(fig, 3, 'm'), mobile);
  await expect(lit).toHaveAttribute('data-hl', 'moments');
  await pointAtSeg(page, seg(fig, 2, 'm'), mobile);
  await expect(lit).toHaveAttribute('data-hl', 'galore');
  await expect(lit).toHaveCount(1);
  // BF16 的段不在任何一组里：指着它什么都不亮
  if (!mobile) {
    await pointAtSeg(page, seg(fig, 0, 'param'), mobile);
    await expect(page.locator('[data-hl-on]')).toHaveCount(0);
  }
  // 字、横轴、图例都不接指针
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  for (const sel of ['text.omx__title', 'text.omx__label', 'text.omx__total', 'text.omx__tick', 'line.omx__axis', 'rect.omx__swatch', 'text.omx__name']) expect(await pe(fig.locator(sel).first()), sel).toBe('none');
});

test('the code is the optional solution of the page, the page has five questions, and the compare question reads the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/optimization/optimizer_memory.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def blockwise_quantize(x, block=BLOCK, bits=8):');
  for (const t of ['def dequantize(q, scales, block=BLOCK, bits=8):', 'def bf16_round(x):', 'def galore_state(d_out, d_in, r):', 'b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000', 'return short * r + 2 * long * r']) await expect(code, t).toContainText(t);
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前 blockwise_quantize 的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(0);
  for (const t of ['def bytes_per_param', 'def figure_readouts', 'def _js', 'def _check_quant']) await expect(code, t).not.toContainText(t);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  for (const [type, n] of [['概念', 1], ['计算', 2], ['对比', 1], ['开放', 1], ['手撕', 0]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  const cmp = page.locator('#interview .qi[data-qid="optmem-compare"]');
  await expect(cmp.locator('.qi__fig')).toHaveCount(1);
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  const body = cmp.locator('.answer__body');
  for (const s of [
    '在图上看。',
    '六根条的合计是 AdamW 16、8-bit AdamW 10.004、GaLore 11、Lion / Muon 12、Adafactor 8.002、SGD 8 字节',
    '每 2048 个数一个缩放，共 0.004 字节，图上看不见',
    '各 1 字节，状态是 AdamW 的 37.5%',
    'Adafactor 的二阶矩只有 0.002 字节',
    'AdamW 12、8-bit AdamW 6.004、GaLore 7、Lion / Muon 8、Adafactor 4.002、SGD 4',
    '投影矩阵各 0.125 字节，合计 8.375，状态是 AdamW 的 4.6875%',
    '时各 2 字节，合计 14，是 75%',
    '要到边长的 2/3 才和 AdamW 一样（本页算的）',
  ])
    await expect(body, s).toContainText(s);
  for (const s of ['r = 1024', 'r = 128', 'r = 2048']) await tex(body, s);
  const bytes = page.locator('#interview .qi[data-qid="optmem-bytes"]');
  for (const s of ['是 112 GB，一张 80 GB 的卡放不下', '字节，84 GB', '合计约 8.002 字节、56.01 GB', '只剩主参数，8 字节、56 GB', '合计约 10.004 字节、70.03 GB', '缩放只占 8-bit 状态的 0.2%', 'AdamW 84 GB，Lion 和 Muon 56 GB，8-bit AdamW 42.03 GB，Adafactor 28.01 GB，SGD 28 GB', '（torch 的文档这样建议）', '它说 LoRA 约 2 字节']) await expect(bytes, s).toContainText(s);
  for (const s of ['N = 7\\times10^9', '2 + 2 + 4 + 4 = 12', '4\\cdot2\\cdot4096/4096^2 = 1/512', '2\\cdot4/2048\\approx0.004']) await tex(bytes, s);
  const q8 = page.locator('#interview .qi[data-qid="optmem-8bit"]');
  for (const s of ['平均误差约是没有异常值时的 108 倍', '3 到 5 个数量级', '7 个数量级', '88.6 对 88.7', '77.1 对 77.2', '29.0 对 29.1', '困惑度 9.0 对 9.0，省 8.5 GB', '（762M）', '（1.5B）', '90% 的运行不稳定，三个改动都加上以后是 0%', '（本页的读法）']) await expect(q8, s).toContainText(s);
  for (const s of ['B = 2048', 's_b = \\max_i\\lvert x_{b,i}\\rvert', '10^{-7}', '\\sqrt v']) await tex(q8, s);
  const gal = page.locator('#interview .qi[data-qid="optmem-galore"]');
  for (const s of ['37.5%；和', '是 75%', '是 4.6875%（本页算的）', '26,738,688 个数，是 AdamW 的 29.7%', '在 50 到 1000 之间差别不大', '困惑度 15.64，满秩是 15.56', '4.38G 对 7.80G', '14.65，8-bit Adam 是 14.61（单次运行）', '降低 9.6G（65.5%）', '降低 13.5G', '总显存降低 63.3%', '只要 22.0G', '正文没有推导，本页不用它', '0.73 对 0.74', '约 39 个', '困惑度是 18.7', '以后是 19.3']) await expect(gal, s).toContainText(s);
  for (const s of ['d_{\\text{out}}r + 2d_{\\text{in}}r', '3\\times2^{22}', '2^{25}', '2(d_{\\text{out}} + d_{\\text{in}})r', 'T = 200', '\\alpha = 0.25', '4096\\times11008']) await tex(gal, s);
  const master = page.locator('#interview .qi[data-qid="optmem-master"]');
  for (const s of ['（本页算的，本页的测试和 torch 2.12.0、2.15.0 的转换逐位核对了）', '连加 1000 次', '在 FP32 里加到 2.000', '更新比', '小 256 倍就加不上', '大 2048 倍时', '相对准确率降低 80%', '增加 50%', '附录 A.3', '图 9 里即使 batch 最小也接近 FP32']) await expect(master, s).toContainText(s);
  for (const s of ['1 + 2^{-7}\\approx1.0078', '1 - 2^{-8}', '2^{-8}\\approx0.0039', '2^{-9}\\approx0.0020', '2^{-14}\\approx6.1\\times10^{-5}', '2^{-24}', '\\beta_2 = 0.95', '1.7\\times10^{-3}']) await tex(master, s);
  const article = page.locator('.prose');
  for (const s of [
    '16 字节是怎么来的、ZeRO 怎样把它们切到多张卡上，见「ZeRO-1/2/3 与 FSDP」那一页。',
    '分页优化器把状态在显存不够时换到 CPU 内存，见「QLoRA：NF4、双重量化与微调的显存账」那一页。',
    '这笔账怎么变，见「LoRA：低秩更新、α/r 与合并回去」那一页。',
    'Adafactor 怎样只存每行、每列的二阶矩，见「Shampoo 与 Adafactor：Kronecker 预条件与分解的二阶矩」那一页。',
    'Muon 为什么只用于隐藏层的二维矩阵，见「Muon 与 MuonClip：Newton–Schulz 正交化」那一页。',
    '本身，见「SGD、动量与 Adam：偏差修正、ε 与 β₂」那一页。',
    'AdamW 16、8-bit AdamW 10.004、GaLore 11、Lion / Muon 12、Adafactor 8.002、SGD 8 字节',
    '关掉主参数，每根条都去掉 4 字节，AdamW 变成 12',
    'GaLore 的状态只有 AdamW 的 4.6875%；拖到 2048，是 75%',
  ])
    await expect(article, s).toContainText(s);
  for (const s of ['B = 2048', 's_b/254', '2d_{\\text{out}}d_{\\text{in}}', '3\\times2^{22}', '1 + 2^{-7}', '1 - 2^{-8}', 'w/256']) await tex(article, s);
  // 速览的三个数
  await expect(page.locator('#overview .stat__v')).toHaveText(['16 字节', '2048', '37.5%']);
  // 2026 年 6 月以后的论文只在答案里，速览、正文和图里都没有
  for (const id of ['2607.05872', '2609.35392', '2611.31166', '2611.31113']) {
    await expect(article, id).not.toContainText(id);
    await expect(page.locator('#overview'), id).not.toContainText(id);
    await expect(page.locator(FIG), id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
});

test('the segments take their colours, and pointing at a group lights it in --link-hl, shades its readout row and dims the legend pairs it does not hold, in both themes', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color' | 'fillOpacity') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const CLEAR = 'rgba(0, 0, 0, 0)';
  for (const scheme of ['dark', 'light'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    const fig = await open(page);
    const tok = async (t: string) => tokenColor(page, t);
    const COLOR = { param: await tok('--viz-muted'), grad: await tok('--viz-muted'), master: await tok('--warn'), m: await tok('--accent'), v: await tok('--viz-latent'), extra: await tok('--ok') } as const;
    const surface = await tok('--surface');
    const hl = await tok('--link-hl');
    for (const [part, c] of Object.entries(COLOR)) {
      const segs = fig.locator(`rect.omx__seg--${part}:not(.omx__swatch)`);
      expect(await segs.evaluateAll((els) => [...new Set(els.map((el) => getComputedStyle(el).fill))]), `${scheme} ${part}`).toEqual([c]);
      expect(await style(segs.first(), 'stroke'), `${scheme} ${part}`).toBe(surface);
    }
    expect(await style(seg(fig, 0, 'grad'), 'fillOpacity'), scheme).toBe('0.6');
    expect(await style(seg(fig, 0, 'param'), 'fillOpacity'), scheme).toBe('1');
    // 图例的色块和图里的一样
    const sw = fig.locator('.omx__key rect.omx__swatch');
    expect(await sw.evaluateAll((els) => els.map((el) => getComputedStyle(el).fill)), scheme).toEqual([COLOR.param, COLOR.master, COLOR.m, COLOR.v, COLOR.extra]);
    await expect(fig.locator('.omx__key text')).toHaveText(['BF16 参数、梯度', '主参数', '一阶矩 m', '二阶矩 v', '缩放、投影矩阵']);
    expect(await style(fig.locator('[data-v="ratio"]'), 'color'), scheme).toBe(COLOR.m);
    const row = (key: string) => fig.locator(`.omx__row-read[data-hl="${key}"]`);
    for (const k of ['master', 'moments', 'galore']) await expect(row(k), scheme).toHaveCSS('background-color', CLEAR);
    const pairs = (want: readonly string[]) => Promise.all(PAIRS.map((p, i) => expect(fig.locator(`.omx__pair--${p}`), `${scheme} ${p}`).toHaveCSS('opacity', want[i])));
    await pairs(['1', '1', '1', '1', '1']);
    // 真的用指针指着 AdamW 的主参数：六段主参数描 2px 的 --link-hl，别的段不变，第一行读数有底色
    await pointAtSeg(page, seg(fig, 0, 'master'), mobile);
    await expect(fig.locator('.omx__master'), scheme).toHaveAttribute('data-hl-on', '');
    for (const s of await fig.locator('.omx__master rect').all()) {
      await expect(s, scheme).toHaveCSS('stroke', hl);
      await expect(s, scheme).toHaveCSS('stroke-width', '2px');
    }
    expect(await style(seg(fig, 0, 'v'), 'stroke'), scheme).toBe(surface);
    expect(await style(seg(fig, 2, 'm'), 'stroke'), scheme).toBe(surface);
    await expect(row('master'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(row('moments'), scheme).toHaveCSS('background-color', CLEAR);
    await pairs(['0.25', '1', '0.25', '0.25', '0.25']);
    // 指着 AdamW 的 m：四根条的状态段亮，GaLore 的不亮，第二行读数有底色
    await pointAtSeg(page, seg(fig, 0, 'm'), mobile);
    await expect(seg(fig, 4, 'v'), scheme).toHaveCSS('stroke', hl);
    await expect(seg(fig, 1, 'extra'), scheme).toHaveCSS('stroke', hl);
    expect(await style(seg(fig, 2, 'm'), 'stroke'), scheme).toBe(surface);
    expect(await style(seg(fig, 0, 'master'), 'stroke'), scheme).toBe(surface);
    await expect(row('moments'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(row('master'), scheme).toHaveCSS('background-color', CLEAR);
    await pairs(['0.25', '0.25', '1', '1', '1']);
    // 指着 GaLore 的投影矩阵：它的三段亮，第三行读数有底色
    await pointAtSeg(page, seg(fig, 2, 'extra'), mobile);
    for (const p of ['m', 'v', 'extra']) await expect(seg(fig, 2, p), `${scheme} ${p}`).toHaveCSS('stroke', hl);
    expect(await style(seg(fig, 0, 'm'), 'stroke'), scheme).toBe(surface);
    await expect(row('galore'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(row('moments'), scheme).toHaveCSS('background-color', CLEAR);
    await pairs(['0.25', '0.25', '1', '1', '1']);
  }
});

/** 出了画板的字、压在一起的字 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.omx svg').evaluate((svg: SVGSVGElement) => {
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
    // 合计的字不压住任何一段条
    for (const t of svg.querySelectorAll<SVGTextElement>('text.omx__total')) {
      const a = t.getBBox();
      for (const r of svg.querySelectorAll<SVGRectElement>('rect.omx__seg:not(.omx__swatch)')) {
        const b = r.getBBox();
        if (a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height) out.push(`${t.textContent} 压住条`);
      }
    }
    return out;
  });
}

test('the figure fits, the axis carries its labels, and no label leaves the board or covers another at any setting', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  await expect(fig.locator('text.omx__label')).toHaveText(['AdamW', '8-bit AdamW', 'GaLore', 'Lion / Muon', 'Adafactor', 'SGD']);
  await expect(fig.locator('text.omx__tick')).toHaveText(['0', '4', '8', '12', '16', '每个参数的字节']);
  await expect(fig.locator('text.omx__title')).toHaveText('每个参数占的字节');
  for (const m of [0, 1]) {
    await to(fig, '主参数', m);
    for (let r = 0; r <= 4; r++) {
      await to(fig, 'GaLore 的 r', r);
      expect(await stray(fig), `master ${m} r ${r}`).toEqual([]);
    }
  }
  await expectFiguresFit(page);
});

test('shampoo-soap, zero-fsdp and qlora list it as related both ways and point here, and it is the sixth page of the module', async ({ page }) => {
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['shampoo-soap', 'zero-fsdp', 'qlora']);
  const CASES = [
    ['optimization/shampoo-soap/', '.prose', `Adafactor 和别的优化器每个参数各占几个字节、怎样把状态压到 8 bit，见${TITLE}。`],
    ['distributed/zero-fsdp/', '.prose', `换成别的优化器、或把状态压到 8 bit 时这笔账怎么变，见${TITLE}。`],
    ['sft-peft/qlora/', '#interview', `优化器状态本身有多大、怎样把它压到 8 bit 或只在低秩子空间里存，见${TITLE}。`],
  ] as const;
  for (const [p, where, text] of CASES) {
    await page.goto(p);
    await expect(page.locator('#related a[href$="optimization/optimizer-memory/"]'), p).toHaveCount(1);
    await expect(page.locator(where).filter({ hasText: text }), p).toHaveCount(1);
  }
  await page.goto('optimization/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 6)).toEqual(['sgd-momentum-adam', 'adamw-weight-decay', 'lion-sign-descent', 'muon', 'shampoo-soap', 'optimizer-memory']);
  // 没有手撕题，但正文有「手撕」一节，卡片也写「含手撕」
  await expect(page.locator('article[data-topic="optimizer-memory"]')).toContainText('5 道面试题 · 含手撕');
  // 首页的「优化器与训练动态」卡片：6 个知识点、32 道题
  await page.goto('');
  await expect(page.locator('a[data-module="optimization"]')).toContainText('6 个知识点 · 32 题');
});
```

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/optimizer-memory.spec.ts`
Expected：`133 page(s) built`；`12 failed`（6 个测试 × 2 个项目，页面还不存在）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/optimization/optimizer-memory.mdx`（`updated` 换成实施当天）：

```markdown
---
title: 优化器状态与显存：8-bit 优化器、GaLore 与主参数
module: optimization
order: 6
summary: 混合精度训练里 AdamW 每个参数占 16 字节，BF16 的参数和梯度只占 4 字节，其余 12 字节是 FP32 的主参数和两个矩。换成只存一个动量的 Lion 或 Muon、不带动量的 SGD，把两个矩按块压到 8 bit，只在梯度的低秩子空间里存状态，或者干脆不存主参数，都是在这 12 字节上做文章。每一种都有代价：量化带来误差，低秩丢掉子空间以外的方向，没有主参数时太小的更新会被 BF16 舍掉。
keyPoints:
  - '混合精度的 AdamW 每个参数 16 字节：BF16 的参数、梯度各 2，FP32 的主参数、$m$、$v$ 各 4。Lion、Muon 只存一个动量，12 字节；不带动量的 SGD 只剩主参数，8 字节；8-bit AdamW 的两个矩各 1 字节，加上每 2048 个数一个缩放，约 10.004 字节；Adafactor 的二阶矩几乎不占。7B 的模型分别是 112、84、56、70.03 GB，激活值另算。'
  - '8-bit 优化器（2110.02861 v2）：按块量化，每 2048 个数一个缩放 $s_b = \max_i\lvert x_{b,i}\rvert$，异常值只影响本块，块里最大的数还原以后不差；动态树量化是非线性的，大的、小的二阶矩都表示得准；嵌入层用稳定嵌入层、保留 32 bit 的状态。不改超参，1.5B 的语言模型困惑度和 32 bit 的一样，省 8.5 GB。'
  - 'GaLore（2403.03507 v2）：权重满秩地更新，只把梯度投影到秩 $r$ 的子空间里存 Adam 的状态，每 $T$ 步用奇异值分解重算投影（实验里 $T = 200$）。$d_{\text{out}}\le d_{\text{in}}$ 时状态是 $d_{\text{out}}r + 2d_{\text{in}}r$ 个数，$4096\times4096$、$r = 1024$ 时是 AdamW 的 37.5%。它能换子空间、能从头预训练，LoRA 不能；7B 上 8-bit GaLore 的优化器状态比 8-bit Adam 降低 65.5%。'
  - 'BF16 有 8 位有效位，1 往上的下一个数是 $1 + 2^{-7}$、往下是 $1 - 2^{-8}$：往上的更新不超过 $2^{-8}\approx0.0039$、往下的不超过 $2^{-9}$ 就舍回 1。学习率 $10^{-3}$ 时 AdamW 对 1 附近的权重一步约 $10^{-3}$，两个方向都丢。所以要 FP32 的主参数（多 4 字节），或者先在 FP32 里算、再随机舍入成 BF16（2507.07101 v4 附录 A.3）。'
  - '2507.07101 v4：batch 很小时不带动量的 SGD 也能稳定地训语言模型，不存任何优化器状态；把 $\beta_2$ 的半衰期按 token 数固定，`GPT-2` 124M 的 batch 从 512 降到 1 时 $\beta_2$ 从 0.95 变成 0.9999。小 batch 配上 Adafactor 这样状态很小的优化器做全量微调，显存和 LoRA 相近。'
stats:
  - { value: "16 字节", label: "混合精度的 AdamW 每个参数占的显存：BF16 的参数、梯度各 2 字节，FP32 的主参数、m、v 各 4 字节" }
  - { value: "2048", label: "2110.02861 v2 按块量化时每块的个数，每块一个缩放，异常值只影响本块" }
  - { value: "37.5%", label: "4096 × 4096 的矩阵、r = 1024 时 GaLore 的状态（投影矩阵加投影以后的 m、v）占 AdamW 的 m、v 的比例（本页算的）" }
questions:
  - id: optmem-bytes
    type: 计算
    q: 7B 参数的模型用 BF16 混合精度训练，用 AdamW、Lion 或 Muon、8-bit AdamW、Adafactor、不带动量的 SGD 时，模型状态各占多少显存？不存 FP32 的主参数时呢？
    a: |
      - **AdamW 的 16 字节。** BF16 的参数、梯度各 2 字节，FP32 的主参数、$m$、$v$ 各 4 字节，合计 16 字节，和「ZeRO-1/2/3 与 FSDP」那一页一样。$N = 7\times10^9$、1 GB 按 $10^9$ 字节算，是 112 GB，一张 80 GB 的卡放不下。
      - **换优化器。** Lion 和 Muon 只存一个动量，$2 + 2 + 4 + 4 = 12$ 字节，84 GB。Adafactor（1804.04235）不存一阶矩，二阶矩只存每行、每列的均值，$4096\times4096$ 的矩阵每个参数 $4\cdot2\cdot4096/4096^2 = 1/512$ 字节，合计约 8.002 字节、56.01 GB；别的形状也一样小。不带动量的 SGD 不存任何状态，只剩主参数，8 字节、56 GB。Muon 只管隐藏层的二维矩阵，嵌入、输出层和一维的参数还用 AdamW（`torch` 的文档这样建议），这一部分按 16 字节算。
      - **8-bit AdamW。** 2110.02861 v2 §1.1 说，32 bit 的 Adam 每个参数的状态是 8 字节，换成 8 bit 是 2 字节。每 2048 个数还有一个缩放，论文没写它存成什么；按 FP32 算是每个参数 $2\cdot4/2048\approx0.004$ 字节（本页的取法），合计约 10.004 字节、70.03 GB。缩放只占 8-bit 状态的 0.2%。
      - **不存主参数。** 每一种都去掉 4 字节：AdamW 84 GB，Lion 和 Muon 56 GB，8-bit AdamW 42.03 GB，Adafactor 28.01 GB，SGD 28 GB。代价是更新直接写进 BF16，太小的更新会被舍掉，见本页的开放题。
      - **没算进去的。** 激活值不在里面，长序列时它往往最大；数据并行时 ZeRO 把这些状态切到多张卡上，每张卡只存一份分片。2507.07101 v4 §4.5 也说 Adam 每个参数 16 字节，它的基线用 FP32 的参数，算法不一样（本页的读法：参数、梯度各 4 字节，再加两个矩）；它说 LoRA 约 2 字节（BF16 的底座）。
  - id: optmem-8bit
    type: 概念
    q: 8-bit 优化器把 Adam 的两个矩存成 8 bit，为什么要按块量化、为什么用非线性的量化、为什么嵌入层要单独处理？效果怎样，局限在哪里？
    a: |
      - **按块量化。** 2110.02861 v2 §2.1 把状态张量切成每块 $B = 2048$ 个数，每块各算一个缩放 $s_b = \max_i\lvert x_{b,i}\rvert$，除以它以后落进 $[-1, 1]$ 再量化。好处有三个：每块独立归一化，GPU 的各个核之间不用同步；一个异常值只放大它那一块的缩放，别的块的精度不受影响；块里绝对值最大的数正好映到 $\pm1$，还原以后没有误差。本页的测试用线性的 8 bit（$-127$ 到 127）复现了后两点：每个数的误差不超过本块缩放的 1/254；一个 1000 的异常值只改变它那一块，整个张量只用一个缩放时，平均误差约是没有异常值时的 108 倍。
      - **动态量化。** §1.3 的动态树量化是非线性的：符号位之后，连续的 0 的个数表示指数，第一个 1 是指示位，后面的位是线性的小数，所以既能表示 $10^{-7}$ 那样小的数，精度也能到 1/63。§2.2 说语言模型训练时 Adam 的二阶矩跨 3 到 5 个数量级，动态树量化的范围有 7 个数量级；二阶矩没有负数，符号位改作一位固定的小数。线性的 8 bit 只有 255 个等距的值，小的二阶矩会量化成 0，除以 $\sqrt v$ 时更新就会爆掉（本页的读法）。
      - **稳定嵌入层。** §2.3 用 Xavier uniform 初始化，在加位置嵌入之前做 layer norm，嵌入层的优化器状态保留 32 bit，这是全模型唯一的 32 bit 状态。§3 说除了 `GLUE` 微调以外的语言任务都用了它。
      - **效果。** 论文只把 32 bit 的优化器换成 8 bit，不改任何超参（摘要和 §3）。表 1 里，`RoBERTa-Large` 的 `GLUE` 微调 88.6 对 88.7，`ImageNet` 上的 `ResNet-50` 77.1 对 77.2，`WMT` 翻译的 `BLEU` 29.0 对 29.1，1.5B 的语言模型困惑度 9.0 对 9.0，省 8.5 GB。表 2 里，24 GB 的卡上 32 bit 的 Adam 最大能微调 `GPT-2` medium（762M），8 bit 能到 large（1.5B）。表 3 的消融：209M 的模型用线性量化的 8-bit Adam 时 90% 的运行不稳定，三个改动都加上以后是 0%。
      - **局限。** §6 说它只减和参数个数成正比的显存，激活值占大头的模型（比如卷积网络）好处很少；语言任务要配稳定嵌入层才能达到 32 bit 的效果。分页优化器不在这篇论文里，是 QLoRA（2305.14314）用的，见「QLoRA：NF4、双重量化与微调的显存账」那一页。
      - **追问：状态能压到 4 bit 吗？** 2026 年的 2609.35392（7 位作者，只看了摘要）：摘要说，它研究两个衰减率相等时的 Adam，把二阶矩换成一个变换过的比值，这个比值的分布大致不随尺度变。摘要说，一个固定的 4 bit 码本不加缩放就够存这个状态，效果和全精度的 Adam 相当；摘要说，把这个比值换成常数就是 Signum。
  - id: optmem-galore
    type: 计算
    q: GaLore 怎样在全参数训练里只存低秩的优化器状态？一个 $4096\times4096$ 的矩阵、$r = 1024$ 时状态是 AdamW 的多少，和 $r$ 什么关系？它和 LoRA 有什么不同？
    a: |
      - **做法。** 2403.03507 v2 的算法 2：$d_{\text{out}}\le d_{\text{in}}$ 时每 $T$ 步对当前的梯度做一次奇异值分解，取左奇异向量的前 $r$ 列作投影矩阵 $P_t$；每步把梯度投影成 $r\times d_{\text{in}}$ 的 $P_t^\top G_t$，在它上面跑 Adam，算出的方向乘 $P_t$ 投回去、再乘缩放系数 $\alpha$ 更新权重。权重本身是满秩的，只有优化器状态是低秩的。§4.4 说只用一个投影矩阵，放在短的一边：$d_{\text{out}} > d_{\text{in}}$ 时改成投影成 $G_tQ_t$。
      - **状态。** 投影矩阵 $d_{\text{out}}r$ 个数，$m$、$v$ 各 $d_{\text{in}}r$ 个，合计 $d_{\text{out}}r + 2d_{\text{in}}r$（§4.4 和表 1），AdamW 是 $2d_{\text{out}}d_{\text{in}}$。$4096\times4096$、$r = 1024$ 时是 $3\times2^{22}$ 对 $2^{25}$，37.5%；和 $r$ 成正比，$r = 2048$ 时是 75%，$r = 128$ 时是 4.6875%（本页算的）。长方形的 $4096\times11008$、$r = 1024$ 时是 26,738,688 个数，是 AdamW 的 29.7%。
      - **和 LoRA 的不同。** 同一张表 1：LoRA 的权重多出 $(d_{\text{out}} + d_{\text{in}})r$ 个，状态是 $2(d_{\text{out}} + d_{\text{in}})r$，同一个 $r$ 时比 GaLore 多 $d_{\text{out}}r$。更要紧的是，LoRA 的更新一直在同一个秩 $r$ 的空间里，GaLore 每 $T$ 步换一个子空间，累积起来的更新可以是满秩的；表 1 里 GaLore 能换子空间、能预训练，LoRA 都不能，两者都能微调。
      - **超参。** §4.1 说 $T$ 在 50 到 1000 之间差别不大，奇异值分解的开销在 10% 以内；§5.1 的预训练对所有模型都取 $T = 200$、$\alpha = 0.25$，§4.4 说 $\alpha$ 不随 $r$ 变（LoRA 的缩放是 $\alpha/r$）。表 2 在 `C4` 上预训练 `LLaMA` 结构的模型，1B、$r = 512$ 时困惑度 15.64，满秩是 15.56，权重加状态的显存估计 4.38G 对 7.80G。
      - **7B。** §5.3 用 8-bit GaLore（GaLore 配 8-bit Adam）、$r = 1024$ 训 7B 的模型 15 万步、19.7B token，表 3 的困惑度 14.65，8-bit Adam 是 14.61（单次运行）。§5.5 说，和 8-bit Adam 比，低秩投影让优化器状态降低 9.6G（65.5%），按层更新权重又不用存完整的梯度，降低 13.5G；和 BF16 的 Adam 比总显存降低 63.3%，在 `RTX 4090` 这样 24 GB 的卡上、每张卡最多 500 个 token 时只要 22.0G。摘要里的「优化器显存降低 82.5%」正文没有推导，本页不用它。
      - **追问：投影的子空间稳定吗？** 2026 年的 2607.05872（1 位作者，只看了摘要）：摘要说，GaLore 默认子空间是缓慢漂移、可以追踪的东西，但除了一小部分可复现的方向以外并没有这样的东西。摘要说，在 `Pythia-160M`、$r = 128$ 时，同一步从不相交的两批数据估出来的子空间，差得和隔 $T$ 步估出来的一样多（最大弦距离的 0.73 对 0.74），128 个方向里只有约 39 个可以复现。摘要说，一阶矩可以随着子空间的旋转精确地带过去，`LDAdam` 用的就是这条规则；在 1B 上训 4 万步，`LDAdam` 的困惑度是 18.7，不把状态带过去的 GaLore 调好 $\beta_2$ 以后是 19.3。
  - id: optmem-compare
    type: 对比
    q: 对照本页「图示」一节，六种优化器每个参数的字节由哪几部分组成？关掉主参数、把 GaLore 的 $r$ 拖到 128 和 2048 时各变成多少？
    a: |
      - **在图上看。** 默认存 FP32 的主参数、$r = 1024$，六根条的合计是 AdamW 16、8-bit AdamW 10.004、GaLore 11、Lion / Muon 12、Adafactor 8.002、SGD 8 字节。每根条左边都是 BF16 的参数和梯度 4 字节、FP32 的主参数 4 字节，差别全在右边的优化器状态。
      - **状态。** AdamW 的 $m$、$v$ 各 4 字节；8-bit AdamW 的各 1 字节，每 2048 个数一个缩放，共 0.004 字节，图上看不见；GaLore 的 $m$、$v$ 和投影矩阵各 1 字节，状态是 AdamW 的 37.5%；Lion 和 Muon 只有一个 4 字节的动量；Adafactor 的二阶矩只有 0.002 字节，也看不见；SGD 什么都不存。
      - **关掉主参数。** 每根条都去掉 4 字节：AdamW 12、8-bit AdamW 6.004、GaLore 7、Lion / Muon 8、Adafactor 4.002、SGD 4。这时 8-bit AdamW 已经比带 FP32 主参数的 SGD 还小。
      - **拖动 $r$。** 只有 GaLore 那根条变：$r = 128$ 时 $m$、$v$、投影矩阵各 0.125 字节，合计 8.375，状态是 AdamW 的 4.6875%；$r = 2048$ 时各 2 字节，合计 14，是 75%。状态和 $r$ 成正比，在方阵上 $r$ 要到边长的 2/3 才和 AdamW 一样（本页算的）。
      - **怎样选。** 状态最小的是 SGD 和 Adafactor，但不带动量的 SGD 要 batch 很小才训得稳（2507.07101 v4）；8-bit AdamW 不改超参就能换上；GaLore 省得多，但多了 $r$、$T$、$\alpha$ 三个超参和定期的奇异值分解。图里没有激活值，GaLore 按层更新、不存完整梯度的那一部分也没有算。
  - id: optmem-master
    type: 开放
    q: 主参数一定要存 FP32 吗？直接在 BF16 的权重上更新为什么会丢更新、丢多少？有哪些办法补救？
    a: |
      - **BF16 的间隔。** BF16 有 8 位有效位（存 7 位，加上隐含的 1），指数和 FP32 一样是 8 位，范围够大、精度不够。$2^e\le\lvert w\rvert<2^{e+1}$ 时相邻两个数差 $2^{e-7}$：1 往上的下一个数是 $1 + 2^{-7}\approx1.0078$，往下是 $1 - 2^{-8}$。更新不到间隔的一半就舍回原来的数，正好一半时舍到偶数，也是 1；所以 1 往上的更新不超过 $2^{-8}\approx0.0039$、往下的不超过 $2^{-9}\approx0.0020$ 时一步也不动（本页算的，本页的测试和 `torch` 2.12.0、2.15.0 的转换逐位核对了）。
      - **丢掉的更新。** 学习率 $10^{-3}$ 时 AdamW 一步约 $10^{-3}$，初始化成 1 的归一化增益两个方向都丢；本页的测试里，在 BF16 里连加 1000 次 $10^{-3}$ 还是 1，在 FP32 里加到 2.000。间隔和数的大小成正比，$w$ 是 2 的幂时更新比 $w$ 小 256 倍就加不上；$w = 0.01$ 附近间隔是 $2^{-14}\approx6.1\times10^{-5}$，同样的更新留得下。所以最先出问题的是接近 1 的增益和大的权重。
      - **FP16 的老结论。** 1710.03740 v3 §3.1 说，FP16 里小于 $2^{-24}$ 的更新直接变成 0，权重比更新大 2048 倍时更新加上去也会被移位舍掉，所以要存一份 FP32 的主参数，在它上面更新，前向和反向用 FP16 的拷贝；它的普通话语音模型直接更新 FP16 的权重，相对准确率降低 80%。主参数让权重的显存增加 50%，但论文说对总显存的影响小得多。
      - **补救。** 最常见的是 FP32 的主参数，代价是每个参数 4 字节。2507.07101 v4 附录 A.3 写了另一种：更新在 FP32 里算，再随机舍入成 BF16 存下来，舍入的期望等于真实值，图 9 里即使 batch 最小也接近 FP32；它把优化器状态留在 FP32，因为它的状态很小。状态很小的优化器（Adafactor、不带动量的 SGD）配随机舍入时，每个参数可以只有几个字节（本页的读法）。
      - **追问：没有主参数时学习率怎么调？** 2026 年的 2611.31166（3 位作者，只看了摘要）：摘要说，后训练时最优学习率按可训练的 block 数缩放，有 FP32 主参数时约和它成反比，直接更新 BF16 的权重时约和它的平方根成反比，用一个计入更新舍入的模型解释了这两条规律。同年的 2611.31113（1 位作者，只看了摘要）：摘要说，没有主参数的纯 BF16 训练里，初始化成 1.0 的归一化增益上 AdamW（$\beta_2 = 0.95$）的一步，在峰值学习率低于 $1.7\times10^{-3}$ 时不到 BF16 间隔的一半，增益一直不动。
papers:
  - { title: "8-bit Optimizers via Block-wise Quantization", arxiv: "2110.02861", year: 2021 }
  - { title: "GaLore: Memory-Efficient LLM Training by Gradient Low-Rank Projection", arxiv: "2403.03507", year: 2024 }
  - { title: "Small Batch Size Training for Language Models: When Vanilla SGD Works, and Why Gradient Accumulation Is Wasteful", arxiv: "2507.07101", year: 2025 }
  - { title: "Mixed Precision Training", arxiv: "1710.03740", year: 2017 }
  - { title: "Adafactor: Adaptive Learning Rates with Sublinear Memory Cost", arxiv: "1804.04235", year: 2018 }
  - { title: "QLoRA: Efficient Finetuning of Quantized LLMs", arxiv: "2305.14314", year: 2023 }
  - { title: "No Subspace to Track: Non-Identifiability and Optimizer State in Low-Rank Training", arxiv: "2607.05872", year: 2026 }
  - { title: "The Hidden Ratio in Adam: Stable Structure, Compression, and Sign Dynamics", arxiv: "2609.35392", year: 2026 }
  - { title: "Precision-Aware Learning Rate Transfer Across Block Count in LLM Post-Training", arxiv: "2611.31166", year: 2026 }
  - { title: "Attention Temperature Confounds Zero-Shot Context Extension", arxiv: "2611.31113", year: 2026 }
related: [shampoo-soap, zero-fsdp, qlora]
reviewed: false
updated: 2026-12-21
---

import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import OptMemoryExplorer from '@/components/viz/OptMemoryExplorer';

## 直觉

训练时显存里除了激活值，每个参数还有一份「模型状态」。混合精度的 AdamW 每个参数 16 字节：BF16 的参数和梯度各 2 字节，给前向和反向用；FP32 的主参数、一阶矩 $m$、二阶矩 $v$ 各 4 字节，给优化器用。<mark>换优化器、把两个矩按块压到 8 bit、只在梯度的低秩子空间里存状态，或者不存 FP32 的主参数，都是在后面这 12 字节上做文章；每一种都要付出代价，量化带来误差，低秩丢掉子空间以外的方向，没有主参数时太小的更新会被 BF16 舍掉。</mark>

这几种做法各有道理。8-bit 优化器按块量化，每块一个缩放，一个异常值只影响它那一块；二阶矩跨好几个数量级，所以用非线性的码本。GaLore 利用梯度近似低秩：投影到秩 $r$ 的子空间里存状态，每隔一段时间换一个子空间，权重仍然满秩地更新。主参数要 FP32，是因为 BF16 只有 8 位有效位，1 附近两个数差 $2^{-7}$，学习率 $10^{-3}$ 的一步加上去会被舍掉。batch 很小时，连动量都可以不要。

16 字节是怎么来的、ZeRO 怎样把它们切到多张卡上，见「ZeRO-1/2/3 与 FSDP」那一页。分页优化器把状态在显存不够时换到 CPU 内存，见「QLoRA：NF4、双重量化与微调的显存账」那一页。冻结权重、只训练低秩的旁路时这笔账怎么变，见「LoRA：低秩更新、α/r 与合并回去」那一页。Adafactor 怎样只存每行、每列的二阶矩，见「Shampoo 与 Adafactor：Kronecker 预条件与分解的二阶矩」那一页。Muon 为什么只用于隐藏层的二维矩阵，见「Muon 与 MuonClip：Newton–Schulz 正交化」那一页。Adam 的 $m$、$v$ 本身，见「SGD、动量与 Adam：偏差修正、ε 与 β₂」那一页。

## 图示

<OptMemoryExplorer client:visible />

每种优化器一根横条，从左往右是 BF16 的参数和梯度、FP32 的主参数、一阶矩 $m$、二阶矩 $v$ 和其他（8-bit 的缩放、GaLore 的投影矩阵），条的右边是合计。默认存 FP32 的主参数、GaLore 的 $r = 1024$：AdamW 16、8-bit AdamW 10.004、GaLore 11、Lion / Muon 12、Adafactor 8.002、SGD 8 字节。关掉主参数，每根条都去掉 4 字节，AdamW 变成 12。把 $r$ 拖到 128，GaLore 的状态只有 AdamW 的 4.6875%；拖到 2048，是 75%。

<Callout type="warn">

图是示意：只算模型状态，不算激活值；GaLore 和 Adafactor 的状态和矩阵的形状有关，这里都按一个 $4096\times4096$ 的矩阵算；8-bit 的缩放按 FP32 算是本页的取法，2110.02861 没写缩放存成什么；GaLore 在论文里还按层更新权重、不存完整的梯度，图里的梯度仍按 2 字节算。

</Callout>

## 推导

**记号。** $N$ 是参数个数（7B 的模型 $N = 7\times10^9$），1 GB 按 $10^9$ 字节算。$W$ 是一个 $d_{\text{out}}\times d_{\text{in}}$ 的权重矩阵（$d_{\text{out}}$ 行、$d_{\text{in}}$ 列），$W_t$ 是第 $t$ 步以后的值，$G_t$ 是第 $t$ 步的梯度，$\eta$ 是学习率。$m$、$v$ 是 Adam 的一阶矩和二阶矩（$m_t$、$v_t$ 是第 $t$ 步的值），$\beta_2$ 是二阶矩的衰减率，$\epsilon$ 是分母里防止除以 0 的小数。按块量化时 $x$ 是一个状态张量摊平以后的数，$B$ 是块大小，$x_{b,i}$ 是第 $b$ 块的第 $i$ 个数，$s_b$ 是第 $b$ 块的缩放，$q_{b,i}$ 是量化以后的整数，$\operatorname{round}$ 是就近取整。GaLore 的 $r$ 是秩，$T$ 是重算投影的间隔，$\alpha$ 是缩放系数（和 LoRA 的 $\alpha$ 不是一回事），$U_t\Sigma_tV_t^\top$ 是 $G_t$ 的奇异值分解，$P_t$ 是 $d_{\text{out}}\times r$ 的投影矩阵，$Q_t$ 是长的一边投影时 $d_{\text{in}}\times r$ 的投影矩阵，$O_t$ 是 Adam 在投影以后的梯度上算出的方向。BF16 时 $w$ 是一个权重，$e$ 是它的二进制指数（$2^e\le\lvert w\rvert<2^{e+1}$），$\Delta$ 是一步更新的大小，$\operatorname{bf16}(\cdot)$ 是就近偶数舍入到 BF16。

**每个参数的字节。** 依次是 BF16 的参数、梯度，FP32 的主参数，再是优化器状态（8-bit 指 8-bit AdamW）：

$$
\begin{aligned}
\text{AdamW} &= 2 + 2 + 4 + 4 + 4 = 16 \\
\text{Lion、Muon} &= 2 + 2 + 4 + 4 = 12 \\
\text{8-bit} &= 2 + 2 + 4 + 1 + 1 + 8/B \\
\text{SGD} &= 2 + 2 + 4 = 8
\end{aligned}
$$

$B = 2048$ 时 8-bit AdamW 约 10.004；乘上 $N$ 就是模型状态的字节数，7B 的 AdamW 是 112 GB。不存主参数时每一行去掉 4。

**按块量化。** 第 $b$ 块的数除以 $s_b$ 以后落进 $[-1, 1]$，乘 127 再就近取整，还原时乘回 $s_b/127$：

$$
\begin{aligned}
s_b &= \max_i\lvert x_{b,i}\rvert \\
q_{b,i} &= \operatorname{round}(127\,x_{b,i}/s_b) \\
\lvert s_bq_{b,i}/127 - x_{b,i}\rvert &\le s_b/254
\end{aligned}
$$

取整的误差不超过半格，就是 $s_b/254$；绝对值最大的数映到 $\pm127$，还原以后不差。一个异常值只改变它那一块的 $s_b$。2110.02861 的动态树量化把等距的 255 个值换成非线性的码本，量化成离 $x_{b,i}/s_b$ 最近的那个码，小的数分得细、大的数分得粗。每块的缩放按 FP32 算，每个数多 $4/B$ 字节。

**GaLore 的状态。** 2403.03507 v2 的算法 2（$d_{\text{out}}\le d_{\text{in}}$；论文把 $G_t$ 记成负梯度、更新写成加号，这里统一写成减号），$m_t$、$v_t$ 是 Adam 在 $r\times d_{\text{in}}$ 的 $P_t^\top G_t$ 上的两个矩：

$$
\begin{aligned}
P_t &= U_t[:, {:}r]\quad(t \bmod T = 0) \\
O_t &= m_t/(\sqrt{v_t} + \epsilon) \\
W_t &= W_{t-1} - \eta\,\alpha\,P_tO_t
\end{aligned}
$$

不重算的步里 $P_t = P_{t-1}$。要存的是 $P_t$ 和 $m_t$、$v_t$：

$$
\underbrace{d_{\text{out}}r}_{P_t} + \underbrace{2d_{\text{in}}r}_{m_t,\ v_t}\quad\text{对}\quad 2d_{\text{out}}d_{\text{in}}
$$

$4096\times4096$、$r = 1024$ 时是 $3\times2^{22}$ 对 $2^{25}$，37.5%。LoRA 的权重多出 $(d_{\text{out}} + d_{\text{in}})r$ 个，状态是 $2(d_{\text{out}} + d_{\text{in}})r$。

**BF16 的间隔。** BF16 有 8 位有效位，$2^e\le\lvert w\rvert<2^{e+1}$ 时相邻两个数差 $2^{e-7}$。1 往上的下一个数是 $1 + 2^{-7}$，往下是 $1 - 2^{-8}$（1 下面那一段的指数小一），更新不到间隔的一半就舍回 1，正好一半时舍到偶数，也是 1：

$$
\begin{aligned}
\operatorname{bf16}(1 + \Delta) &= 1\quad(\Delta\le2^{-8}) \\
\operatorname{bf16}(1 - \Delta) &= 1\quad(\Delta\le2^{-9})
\end{aligned}
$$

$\eta = 10^{-3}$ 时 AdamW 一步约 $10^{-3}$，对 1 附近的权重两个方向都丢；$w$ 是 2 的幂时往上的门槛是 $w/256$。FP16 有 11 位有效位，所以 1710.03740 v3 写的是 2048 倍。

## 手撕

NumPy，本页可选的解法，没有手撕题。`blockwise_quantize` 按块做线性的量化，返回每个数的整数和每块的缩放；`dequantize` 还原；`bf16_round` 把 float32 就近偶数舍入到 BF16；`galore_state` 是 GaLore 在一个 `d_out` 行 `d_in` 列的矩阵上要存的状态个数。守卫用到文件开头的 `_check_quant`、`_check_values`、`_check_shape`（块大小是正整数，位数是 2 到 8 的整数，数组不能是空的、只收有限数，形状和秩是正整数、秩不超过短的那条边），默认的块大小是文件开头的 `BLOCK`（2048），只用 `numpy` 和 `math`。

<AnnotatedCode src="optimization/optimizer_memory.py" region="main" />

测试（`solutions/optimization/test_optimizer_memory.py`）核对：一万个尺度差 $10^7$ 的数按块量化以后，每个数的误差不超过本块缩放的 1/254，每块绝对值最大的数还原以后一点不差；一个 1000 的异常值只改变它所在的那一块，整个张量只用一个缩放时平均误差约是没有异常值时的 108 倍；全是 0 的块、4 bit、二维的输入，以及每个数 $1 + 4/2048$ 字节；`bf16_round` 和 `torch` 2.12.0、2.15.0 的 float32 到 bfloat16 的转换逐位一样（两万个随机数、两千个正好在中点的数和几个边界），1 附近往上、往下丢更新的门槛，$w$ 是 2 的幂时 $w/256$ 的门槛，1000 次 $+10^{-3}$ 在 BF16 里不动、在 FP32 里到 2.000；`galore_state` 的投影矩阵在短的一边、状态和 $r$ 成正比、同一个 $r$ 时 LoRA 的状态多 $d_{\text{out}}r$；图的字节账和 `src/lib/zero.ts` 的 16 字节、`src/lib/opt-memory.ts` 的读数逐个对上，守卫和错误信息一样；计算题里的数。
```

页面里有几处是本页自己算或读的，不挂到论文上：GaLore 在 $4096\times4096$ 上的 37.5%、4.6875%、75% 和「$r$ 到边长的 2/3 才和 AdamW 一样」（`galore_state` 的测试算过），8-bit 的缩放按 FP32 存（论文没写缩放存成什么，页面写了「本页的取法」，图下的警示框也说了），BF16 往上、往下丢更新的门槛和 1000 次 $+10^{-3}$（测试和 `torch` 逐位核对），线性的 8 bit 会把小的二阶矩量化成 0、状态很小的优化器配随机舍入时每个参数只要几个字节（页面写了「本页的读法」），以及 2507.07101 v4 §4.5 的 16 字节是 FP32 的参数和梯度（同上）。四篇 2026 年 6 月以后的论文只在追问里，都写了「只看了摘要」和作者数；2611.31113 的标题讲的是注意力的温度，页面只引它摘要里关于纯 BF16 训练的那一句。`GLUE`、`RoBERTa-Large`、`ResNet-50`、`ImageNet`、`WMT`、`BLEU`、`GPT-2`、`C4`、`RTX 4090`、`Pythia-160M`、`LDAdam` 不登记缩写，正文和答案里都放反引号；`LLaMA` 不触发缩写检查，照 qlora 页的写法也放反引号。哪些参数用 Muon 写的是「`torch` 的文档这样建议」。记号和 14a、Task 2、Task 3 的冲突在「记号」一段说了：本页的 $m$、$v$ 是 Adam 的两个矩（GaLore 论文的 $m\times n$ 写成 $d_{\text{out}}\times d_{\text{in}}$），$\beta_2$ 和 sgd-momentum-adam 一样（muon 那一页的 $\beta$ 是 Muon 的动量），GaLore 的 $\alpha$ 和 LoRA 的 $\alpha$ 不是一回事，$P_t$、$Q_t$ 是投影矩阵（不是 Shampoo 的 $L_t$、$R_t$），$O_t$ 是 Adam 在投影以后算出的方向，按块量化的缩放写成 $s_b$（论文的 $N_b$），$\Delta$ 是一步更新的大小。

- [ ] **Step 9: shampoo-soap、zero-fsdp、qlora、两个 spec、README**

先建页面再改三页的 `related`：`related` 要指向已有的页面，而且必须双向，构建才过。

`src/content/topics/distributed/zero-fsdp.mdx`，「用混合精度 Adam 时，每个参数要 16 字节」那一段的最后一句（指向 lora 的那句），后面接一句指向本页：

原文：

```markdown
只训练少量参数、其余冻结时这笔账怎么变，见「LoRA：低秩更新、α/r 与合并回去」那一页。
```

改成：

```markdown
只训练少量参数、其余冻结时这笔账怎么变，见「LoRA：低秩更新、α/r 与合并回去」那一页。换成别的优化器、或把状态压到 8 bit 时这笔账怎么变，见「优化器状态与显存：8-bit 优化器、GaLore 与主参数」那一页。
```

`src/content/topics/distributed/zero-fsdp.mdx`，头部的 related，末尾加上 optimizer-memory（4 → 5）：

原文：

```yaml
related: [ppo-dpo-grpo, mlp-backprop, rl-frameworks, lora]
```

改成：

```yaml
related: [ppo-dpo-grpo, mlp-backprop, rl-frameworks, lora, optimizer-memory]
```

`src/content/topics/sft-peft/qlora.mdx`，第一道题答案里「分页优化器」一条的最后一句，后面接一句指向本页：

原文：

```markdown
65B、batch 16 时和普通的优化器一样快，论文没有给更多的测量。
```

改成：

```markdown
65B、batch 16 时和普通的优化器一样快，论文没有给更多的测量。优化器状态本身有多大、怎样把它压到 8 bit 或只在低秩子空间里存，见「优化器状态与显存：8-bit 优化器、GaLore 与主参数」那一页。
```

`src/content/topics/sft-peft/qlora.mdx`，头部的 related，末尾加上 optimizer-memory（3 → 4）：

原文：

```yaml
related: [lora, peft-variants, weight-quantization]
```

改成：

```yaml
related: [lora, peft-variants, weight-quantization, optimizer-memory]
```

`src/content/topics/optimization/shampoo-soap.mdx`，「直觉」第三段的最后一句（Task 3 写的），后面接一句指向本页：

原文：

```markdown
Adam 的 $m$、$v$ 和偏差修正，见「SGD、动量与 Adam：偏差修正、ε 与 β₂」那一页。
```

改成：

```markdown
Adam 的 $m$、$v$ 和偏差修正，见「SGD、动量与 Adam：偏差修正、ε 与 β₂」那一页。Adafactor 和别的优化器每个参数各占几个字节、怎样把状态压到 8 bit，见「优化器状态与显存：8-bit 优化器、GaLore 与主参数」那一页。
```

`src/content/topics/optimization/shampoo-soap.mdx`，头部的 related（Task 3 写的），在两页之间加上 optimizer-memory：

原文：

```yaml
related: [muon, lion-sign-descent]
```

改成：

```yaml
related: [muon, optimizer-memory, lion-sign-descent]
```

`tests/e2e/shampoo-soap.spec.ts`，本页的 related 加上 optimizer-memory：

原文：

```ts
  expect(related).toEqual(['muon', 'lion-sign-descent']);
```

改成：

```ts
  expect(related).toEqual(['muon', 'optimizer-memory', 'lion-sign-descent']);
```

`tests/e2e/shampoo-soap.spec.ts`，首页卡片的数交给最新一页的测试：

原文：

```ts
  await expect(page.locator('article[data-topic="shampoo-soap"]')).toContainText('5 道面试题 · 含手撕');
  // 首页的「优化器与训练动态」卡片：5 个知识点、27 道题
  await page.goto('');
  await expect(page.locator('a[data-module="optimization"]')).toContainText('5 个知识点 · 27 题');
```

改成：

```ts
  await expect(page.locator('article[data-topic="shampoo-soap"]')).toContainText('5 道面试题 · 含手撕');
```

`tests/e2e/qlora.spec.ts`，本页的 related 加上 optimizer-memory：

原文：

```ts
  expect(related).toEqual(['lora', 'peft-variants', 'weight-quantization']);
```

改成：

```ts
  expect(related).toEqual(['lora', 'peft-variants', 'weight-quantization', 'optimizer-memory']);
```

`README.md`，手撕代码清单里 shampoo.py 那一条（Task 3 写的）的后面、position-encoding 的前面，插一条 optimizer_memory.py：

原文：

```markdown
、`position-encoding/absolute_position.py`（NumPy，absolute-pos
```

改成：

```markdown
、`optimization/optimizer_memory.py`（NumPy，可选，optimizer-memory 没有手撕题；按块的线性量化和还原（2110.02861 v2 的每块一个缩放，不做动态量化），float32 到 BF16 的就近偶数舍入，GaLore 一个矩阵的状态个数（2403.03507 v2 第 4.4 节，投影矩阵在短的一边），以及图的字节账。测试核对每个数的误差不超过本块缩放的 1/254、块里最大的数还原以后不差、一个异常值只影响本块，`bf16_round` 和 `torch` 2.12.0、2.15.0 的 float32 到 bfloat16 的转换逐位一样、1 附近丢更新的门槛，GaLore 的状态在方阵和长方形上的个数、投影的一侧、和 r 成正比，图的字节账和 `src/lib/zero.ts` 的 16 字节、`src/lib/opt-memory.ts` 的读数逐个对上，以及计算题里的数）、`position-encoding/absolute_position.py`（NumPy，absolute-pos
```

- [ ] **Step 10: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/optimizer-memory.spec.ts tests/e2e/shampoo-soap.spec.ts tests/e2e/zero-fsdp.spec.ts tests/e2e/qlora.spec.ts`
Expected：`134 page(s) built`；`45 passed`、`1 skipped`（本页 6 个测试 × 2 个项目，shampoo-soap 3 × 2，zero-fsdp、qlora 原有的测试；跳过的是 zero-fsdp 原有的一个只在手机上跑的测试），0 failed。

E2E 也要抓得住典型的错误。每次只做一处修改，`npm run build` 后跑 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/optimizer-memory.spec.ts`，看到失败后恢复（先 `cp` 到 `.superpowers/sdd/14b-logs/bak/`，看完 `cp` 回来，再 `cmp`）；最后一条改完恢复以后再 `npm run build` 一次：

- `<OptMemoryPlot master={w} r={OM_RANKS[r]} />` 改成 `<OptMemoryPlot master={1 - w} r={OM_RANKS[r]} />`（`src/components/viz/OptMemoryExplorer.tsx`，图里的主参数和开关相反）：`6 failed`
- `<OptMemoryPlot master={w} r={OM_RANKS[r]} />` 改成 `<OptMemoryPlot master={w} r={OM_RANKS[4 - r]} />`（`src/components/viz/OptMemoryExplorer.tsx`，r 的滑块方向反了）：`2 failed`
- `label: 'GaLore 的 r', min` 改成 `label: 'GaLore 的秩', min`（`src/components/viz/OptMemoryExplorer.tsx`，滑块的名字改了）：`4 failed`
- `format: (v: number) => OM_MASTER[v] },` 改成 `format: (v: number) => OM_MASTER[1 - v] },`（`src/components/viz/OptMemoryExplorer.tsx`，开关的两个取值写反）：`2 failed`
- `y={omxY(i)} width={s.w}` 改成 `y={omxY(5 - i)} width={s.w}`（`src/components/viz/OptMemoryExplorer.tsx`，条的上下顺序反了，名字和合计没动）：`2 failed`
- `['m', 158, '一阶矩 m'],` 改成 `['v', 158, '一阶矩 m'],`（`src/components/viz/OptMemoryExplorer.tsx`，图例「一阶矩 m」挂了 v 的色块）：`4 failed`
- `<b data-v="ratio">{rd.ratio}</b>` 改成 `<b data-v="ratio">{rd.each}</b>`（`src/components/viz/OptMemoryExplorer.tsx`，比例的位置放了每段的字节）：`2 failed`
- `<b data-v="int8">{rd.int8}</b>` 改成 `<b data-v="scale">{rd.int8}</b>`（`src/components/viz/OptMemoryExplorer.tsx`，两个读数的 key 一样）：`2 failed`
- `master === 0 ? 'FP32，4\u00a0字节' : '不存',` 改成 `master === 0 ? 'FP32，4 字节' : '不存',`（`src/lib/opt-memory.ts`，读数里数和单位之间是普通的空格）：`2 failed`
- `<g className="omx__moments" data-hl="moments">` 改成 `<g className="omx__moments" data-hl="galore">`（`src/components/viz/OptMemoryExplorer.tsx`，四根条的状态段挂了 GaLore 的 key）：`4 failed`
- `const MOMENT_BARS: readonly number[] = [0, 1, 3, 4];` 改成 `const MOMENT_BARS: readonly number[] = [0, 1, 3];`（`src/components/viz/OptMemoryExplorer.tsx`，Adafactor 的二阶矩不进 moments 组）：`4 failed`
- `{pick(all, ['master'])}` 改成 `{pick([0], ['master'])}`（`src/components/viz/OptMemoryExplorer.tsx`，只画 AdamW 的主参数）：`4 failed`
- `+ 4).toFixed(2))} y={omxY(i) + 10.5}>` 改成 `- 12).toFixed(2))} y={omxY(i) + 10.5}>`（`src/components/viz/OptMemoryExplorer.tsx`，合计压在条上）：`2 failed`
- `  LEGEND_Y: 189,` 改成 `  LEGEND_Y: 176,`（`src/lib/opt-memory.ts`，图例压住横轴的名字）：`2 failed`
- `.omx__seg--m { fill: var(--accent); }` 改成 `.omx__seg--m { fill: var(--viz-latent); }`（`src/styles/viz.css`，m 和 v 一样的颜色）：`2 failed`
- `.omx__seg--grad { fill: var(--viz-muted); fill-opacity: 0.6; }` 改成 `.omx__seg--grad { fill: var(--viz-muted); }`（`src/styles/viz.css`，梯度和参数分不开）：`2 failed`
- `.viz-svg [data-hl-on] .omx__seg { stroke: var(--link-hl); stroke-width: 2px; }` 改成 `.viz-svg [data-hl-on] .omx__seg { stroke: var(--accent); stroke-width: 2px; }`（`src/styles/viz.css`，点亮时段不换色）：`2 failed`
- `.omx__row-read[data-hl-on] { background:` 改成 `.omx__row-read[data-hl-off] { background:`（`src/styles/viz.css`，读数行点亮时没有底色）：`2 failed`
- `html[data-hl-active] .viz-svg .omx__pair--bf16 { opacity: 0.25; }` 改成 ``（`src/styles/viz.css`，「BF16 参数、梯度」一对不变淡）：`4 failed`
- `html[data-hl-active]:not(:has(.omx__master[data-hl-on] .omx__seg)) .viz-svg .omx__pair--master` 改成 `html[data-hl-active]:not(:has(.omx__master[data-hl-on])) .viz-svg .omx__pair--master`（`src/styles/viz.css`，不存主参数时点亮第一行，「主参数」一对不变淡）：`2 failed`
- `.viz-svg .omx__axis, .viz-svg .omx__swatch { pointer-events: none; }` 改成 `.viz-svg .omx__axis { pointer-events: none; }`（`src/styles/viz.css`，图例的色块接指针）：`2 failed`
- `.omx__note { margin: 6px 0 0;` 改成 `.viz-explorable:has(.omx) .viz-slider { grid-template-columns: auto minmax(100px, 1fr) 2em; } .omx__note { margin: 6px 0 0;`（`src/styles/viz.css`，取值列太窄：「2048」「FP32」伸出格子）：`1 failed`
- `    # @step:5 GaLore 只用一个投影矩阵` 改成 `    # GaLore 只用一个投影矩阵`（`solutions/optimization/optimizer_memory.py`，少了最后一步）：`2 failed`
- `    # 💡 一个异常值` 改成 `    # 一个异常值`（`solutions/optimization/optimizer_memory.py`，少了提示）：`2 failed`
- `    b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000` 改成 `    b = (b + 0x8000) & 0xFFFF0000`（`solutions/optimization/optimizer_memory.py`，代码里的舍入改了）：`2 failed`
- `合计 8.375，状态是 AdamW 的 4.6875%` 改成 `合计 8.385，状态是 AdamW 的 4.6875%`（`src/content/topics/optimization/optimizer-memory.mdx`，对比题的读数写错）：`2 failed`
- `$4\cdot2\cdot4096/4096^2 = 1/512$` 改成 `$4\cdot2\cdot4096/4096^2 = 1/256$`（`src/content/topics/optimization/optimizer-memory.mdx`，计算题的数写错）：`2 failed`
- `$2^{-9}\approx0.0020$ 时一步也不动` 改成 `$2^{-9}\approx0.0019$ 时一步也不动`（`src/content/topics/optimization/optimizer-memory.mdx`，开放题的门槛写错）：`2 failed`
- `{ value: "37.5%", label:` 改成 `{ value: "37.6%", label:`（`src/content/topics/optimization/optimizer-memory.mdx`，速览的数写错）：`2 failed`
- `这几种做法各有道理。` 改成 `这几种做法各有道理（2609.35392）。`（`src/content/topics/optimization/optimizer-memory.mdx`，2026 年 6 月以后的论文进了正文）：`2 failed`
- `related: [shampoo-soap, zero-fsdp, qlora]` 改成 `related: [zero-fsdp, shampoo-soap, qlora]`（`src/content/topics/optimization/optimizer-memory.mdx`，related 的顺序变了）：`2 failed`
- `Adafactor 和别的优化器每个参数各占几个字节、怎样把状态压到 8 bit，见` 改成 `Adafactor 和别的优化器每个参数各占几个字节，见`（`src/content/topics/optimization/shampoo-soap.mdx`，shampoo-soap 的指针句改了）：`2 failed`
- `换成别的优化器、或把状态压到 8 bit 时这笔账怎么变，见` 改成 `换成别的优化器时这笔账怎么变，见`（`src/content/topics/distributed/zero-fsdp.mdx`，zero-fsdp 的指针句改了）：`2 failed`
- `优化器状态本身有多大、怎样把它压到 8 bit 或只在低秩子空间里存，见` 改成 `优化器状态本身有多大，见`（`src/content/topics/sft-peft/qlora.mdx`，qlora 的指针句改了）：`2 failed`
- `<OptMemoryExplorer client:visible />` 改成 `<OptMemoryExplorer />`（`src/content/topics/optimization/optimizer-memory.mdx`，图不水合）：`8 failed`

35 条都在规划时跑过，失败数和上面一样。前五条是滑块：图里的主参数和开关相反、$r$ 的滑块方向反了、滑块的名字改了、开关的两个取值写反、条的上下顺序反了（名字和合计没动）。接着是图例、读数和组：「一阶矩 m」挂了 $v$ 的色块、读数的值和 key 写错、读数里数和「字节」之间换成普通的空格（Task 4 的单元测试也抓得住，这里确认 E2E 也查）、状态段挂了 GaLore 的 key、Adafactor 不进 `moments` 组、只画 AdamW 的主参数；合计压在条上、图例压住横轴的名字（第五个测试的 `stray()` 查出）。然后是 Task 4 的样式（$m$ 的颜色、梯度的透明度、点亮时段的描边、读数行的底色、「BF16 参数、梯度」一对不变淡、不存主参数时「主参数」一对不变淡、图例的色块接指针），只有真的用指针点亮、在两种主题下查计算样式才抓得住；取值列太窄（2em，「2048」「FP32」伸出格子）只在桌面上失败，390 下取值单独占一行。最后是解法的步骤、💡 和代码里的舍入，对比题、计算题、开放题和速览的数，2026 年 6 月以后的论文进了正文，`related` 的次序，三页指过来的句子和图的水合。去掉 shampoo-soap、zero-fsdp 或 qlora 的 `related` 里的本页不用试，`related` 不是双向的话构建就失败。

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  147 passed (147)`、`Tests  1458 passed (1458)`（和 Task 4 一样）；pytest `1288 passed`（多了 `test_optimizer_memory.py` 的 10 个）；`134 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（没有这个 venv 就跳过）
Expected：`1288 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1820 passed`、`12 skipped`（本页的 spec 6 个 × 2 个项目，`samples.spec.ts` 按知识点数多 2 个；shampoo-soap 的 spec 少了首页卡片的两行、测试数不变）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 199、对比 115、计算 106、开放 116、手撕 87，共 623 题（多了本页的 5 道）。

Run: `python3 -c 'import re;s=open("dist/index.html",encoding="utf-8").read();t=re.sub(r"<[^>]+>"," ",s);t=re.sub(r"\s+"," ",t);[print(m) for m in re.findall(r"(优化器与训练动态|位置编码|手撕代码) (\d+ 个知识点 · \d+ 题|待补充)",t)]'`
Expected：`('优化器与训练动态', '6 个知识点 · 32 题')`、`('位置编码', '7 个知识点 · 40 题')`、`('手撕代码', '109 个知识点 · 92 题')`（本页有「手撕」一节，没有手撕题）。

Run: `command grep -n "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少\|乘以\|单作者\|省.*倍\|慢.*倍" src/content/topics/optimization/optimizer-memory.mdx solutions/optimization/optimizer_memory.py solutions/optimization/test_optimizer_memory.py tests/e2e/optimizer-memory.spec.ts`
Expected：没有输出。

Run: `command grep -n '@step:[0-9]* .*：' solutions/optimization/optimizer_memory.py`
Expected：没有输出。

本页按 id 引用的论文都在 `papers` 里，`papers` 里的每一篇正文都引到了，2026 年 6 月以后的 id 只出现在答案里：

```bash
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))))' src/content/topics/optimization/optimizer-memory.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' src/content/topics/optimization/optimizer-memory.mdx
```

Expected：`optimizer-memory.mdx [] []`，第二行 `[]`。

每句话最多一个全角冒号：

Run: `python3 .superpowers/sdd/10c-logs/colons.py src/content/topics/optimization/optimizer-memory.mdx src/content/topics/optimization/shampoo-soap.mdx src/content/topics/sft-peft/qlora.mdx`
Expected：没有输出（zero-fsdp 不在这里查：它的一道题的答案里「相关参数：」那一句开始前就有两个全角冒号，本任务只在另一段末尾加一句、不改那一句；加的那句引了一个带冒号的标题，没有别的全角冒号）。

- [ ] **Step 12: 量公式、滑块和代码块**

起预览：`npx astro preview --port 4399 --host 127.0.0.1`（用 `lsof -nP -t -iTCP:4399 -sTCP:LISTEN` 找到监听的 PID，`ps -o command= -p <PID>` 确认是本仓库的 `astro preview`）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs optimization/optimizer-memory/ optimization/shampoo-soap/ distributed/zero-fsdp/ sft-peft/qlora/; done`
Expected：两种配色一样。本页 `tables=[] displays=5 cut=0 minDisplaySlack=426 pageOverflow=0`，390 下 `pageOverflow=0 scrollingDisplays=0`；shampoo-soap（`tables=[{"cw":760,"nat":522,"slack":238}] displays=5 cut=0 minDisplaySlack=450`）、qlora（`displays=6 cut=0 minDisplaySlack=433`）和以前一样，390 下 `pageOverflow=0 scrollingDisplays=0`；zero-fsdp 是 `tables=[{"cw":760,"nat":643,"slack":117}] displays=1 cut=0 minDisplaySlack=217`，390 下 `scrollingDisplays=1`（`over` 195，DDP 到 ZeRO-3 那一行，开始前就是这样，本任务只在「直觉」里加一句、不碰公式）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs optimization/optimizer-memory/ optimization/shampoo-soap/ distributed/zero-fsdp/ sft-peft/qlora/ optimization/`
Expected：1280 下本页、shampoo-soap、qlora 和模块页都是 `scrollingPre=[] scrollingAc=[]`；zero-fsdp 的 AnnotatedCode 多出 114px（开始前就是这样，不是本计划的代码）。390 下本页的 AnnotatedCode 在自己的框里多出 273px，没有别的代码块；shampoo-soap（208px）、zero-fsdp（235、452px）、qlora（222、208px）和以前一样，不算问题（D62）；模块页是 `scrollingPre=[] scrollingAc=[]`。

Run: `ORIGIN=http://127.0.0.1:4399/ ALL=1 node .superpowers/sdd/14b-logs/scripts/slack390all.mjs optimization/optimizer-memory/`
Expected：`displays=5 min390=16`，五个式子的余量是 16、36、103、121、110px（最窄的是「推导」一节开头每个参数的字节那几行），没有 `LOW` 行。那一行的标签写 `\text{8-bit}`（前面的句子说「8-bit 指 8-bit AdamW」）：写成 `\text{8-bit AdamW}` 时只余 7px。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/14b-logs/scripts/inlinew.mjs optimization/optimizer-memory/ optimization/shampoo-soap/ distributed/zero-fsdp/ sft-peft/qlora/`
Expected：四页都是 `overflowing=0`（展开所有答案以后，没有行内公式伸出它所在的段落）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/14b-logs/scripts/svgfit.mjs figure.viz-explorable optimization/optimizer-memory/`
Expected：`[1280] optimization/optimizer-memory/ texts=24 pageOverflow=0 svgWidth=704` 和 `[390] optimization/optimizer-memory/ texts=24 pageOverflow=0 svgWidth=294`，下面没有别的行（别的设定下有没有字出框、压住，由 spec 的第五个测试查）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/14b-logs/scripts/sliderw.mjs optimization/optimizer-memory/`
Expected：「主参数」「GaLore 的 r」390 和 480 下都是 320、410px，600 下 256px；601 下 409、379px，700 下 508、478px；800、900、1280、1600 下 234、204px；1024 下 222、192px（最窄）。两条的名字高度都是 23px（一行）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/14b-logs/scripts/valw.mjs optimization/optimizer-memory/`
Expected：两个滑块在两端的取值都在格子里、只占一行：「FP32」32.8px、「不存」27.2px、「128」24.6px、「2048」32.8px；601 和 1280 下取值列 61px（默认的 4.5em），390 下取值列跟着字走（33、27、25、33px），每一项都是 `over=0 lines=1.7`。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/14b-logs/scripts/acwide.mjs optimization/optimizer-memory/`
Expected：一个代码框，`"cw": 758`、`"sw": 758`（不滚动），`"wide": []`。`dequantize` 里报错的一行原来有 1033px，先把一半的话放进 `msg` 再 `raise`。

量完按 PID 停掉预览，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 人工看一遍**

1280 和 390、亮色和暗色各看一遍：「图示」一节有六根横条，从上到下是 AdamW、8-bit AdamW、GaLore、Lion / Muon、Adafactor、SGD，每根从左往右是灰的参数和淡灰的梯度、黄的主参数、主色的 $m$、紫的 $v$、绿的缩放和投影矩阵，条的右边是合计；8-bit 的缩放和 Adafactor 的二阶矩细得看不见，图下的读数和对比题的答案说了这一点。两个滑块的取值在两端都在自己的格子里；关掉主参数，每根条短 4 字节，图例的「主参数」一对在点亮第一行时变淡；指着 GaLore 的段只亮它那根条的三段。图下的警示框说图只算模型状态、矩阵按 $4096\times4096$ 算、8-bit 的缩放按 FP32 算是本页的取法。「推导」一节的四个式子在 390 下不滚动。「手撕」一节的代码从 `def blockwise_quantize` 开始、到 `galore_state` 的 `return` 结束，有 1 个 ⚠️ 和 1 个 💡。shampoo-soap 的「直觉」第三段、zero-fsdp 的「直觉」第二段、qlora 的 `qlora-train` 答案各多了一句指过来的话，`related` 里有本页。

- [ ] **Step 14: 提交**

```bash
git add solutions/optimization/optimizer_memory.py solutions/optimization/test_optimizer_memory.py src/content/topics/optimization/optimizer-memory.mdx tests/e2e/optimizer-memory.spec.ts src/content/topics/optimization/shampoo-soap.mdx src/content/topics/distributed/zero-fsdp.mdx src/content/topics/sft-peft/qlora.mdx tests/e2e/shampoo-soap.spec.ts tests/e2e/qlora.spec.ts README.md
git commit -m "feat: optimizer-memory topic, the sixth page of the optimization module, with mixed-precision AdamW's 16 bytes per parameter (BF16 parameter and gradient 2 + 2, FP32 master copy, m and v 4 each, as zero-fsdp's 112 GB at 7B), Lion and Muon at 12, SGD without momentum at 8, Adafactor's row and column at 8.002 and 8-bit AdamW at 10.004 (2110.02861 v2 section 1.1's 8 to 2 bytes of state, one scale per 2048 values counted as FP32 by the page since the paper does not say), each 4 less without the master copy; 2110.02861 v2's block-wise quantization (section 2.1's B = 2048 and s_b = max |x_b,i|, outliers confined to one block, the block maximum restored exactly), its dynamic tree quantization over 7 orders of magnitude against a second moment spanning 3 to 5 (section 2.2), the stable embedding layer with its 32-bit state, table 1's four tasks each on its own model with no hyperparameter changed, table 2's 762M against 1.5B on a 24 GB card, table 3's 90% unstable runs with linear 8-bit at 209M and section 6's limits, with paged optimizers placed in 2305.14314; GaLore as 2403.03507 v2's algorithm 2 writes it (d_out <= d_in, the SVD's first r left vectors every T steps, Adam on P^T G, alpha not scaled by r), its state d_out r + 2 d_in r against AdamW's 2 d_out d_in (37.5% at 4096 x 4096 and r = 1024, 4.6875% to 75% from 128 to 2048, 29.7% on 4096 x 11008), the difference from LoRA in table 1, T between 50 and 1000, table 2's 15.64 against 15.56 at 1B and table 3's 14.65 against 14.61 at 7B, section 5.5's 9.6G (65.5%), 13.5G and 63.3% with 22.0G on a 24 GB card and the abstract's 82.5% left out; BF16's 8 significant bits (1 + 2^-7 above 1, 1 - 2^-8 below, updates up to 2^-8 up and 2^-9 down rounded away, ties to even), 1710.03740 v3 section 3.1's FP32 master copy (2^-24, the 2048 ratio, the 80% relative accuracy loss, 50% more weight memory) and 2507.07101 v4's appendix A.3 stochastic rounding and small-batch SGD without momentum; four 2026 papers only in answers (2607.05872, 2609.35392, 2611.31166, 2611.31113); OptMemoryExplorer in the figure section with a warning that it counts model state only on a 4096 x 4096 matrix, the figure-anchored compare question (16, 10.004, 11, 12, 8.002, 8 at the default; 12, 6.004, 7, 8, 4.002, 4 without the master copy; 0.125 bytes, 8.375 and 4.6875% at r = 128, 2 bytes, 14 and 75% at 2048), and an optional NumPy solution blockwise_quantize, dequantize, bf16_round and galore_state tested for the half-step bound and the exact block maximum, an outlier's 108 times larger tensor-wide error, zero blocks under np.errstate, 4 bits and 2-D input, bf16_round bit for bit against torch 2.12.0 and 2.15.0's float32 to bfloat16 conversion (ties, edges, overflow), the thresholds near 1 and at powers of 2, 1000 additions of 1e-3, the projector on the short side and the state proportional to r, the bytes read from src/lib/zero.ts, the figure's readouts equal to src/lib/opt-memory.ts at every setting (none near a rounding midpoint) with the same guards, and the calc answer's numbers (55 mutations killed on both Pythons), and E2E checking both ends of both sliders with the values inside their columns, the readout rows and segments lighting each other with the legend pairs dimming by group (the master pair also when no master copy is drawn), the colours and lit strokes in both themes, no stray labels at any setting and the answers' numbers (through the KaTeX annotation where they are formulas; 35 E2E mutations killed); shampoo-soap's intuition, zero-fsdp's intuition and qlora's paged-optimizer item point here and list it as related, the module page lists six pages and the home tile reads 6 topics and 32 questions, README lists the solution (Vitest 147 files / 1458, pytest 1288, 134 pages)"
```

---

## 依赖已有页面的原文

下面 18 条原文在本计划开始以前就在分支上（重放的基线 `d27bbea`），一共用 21 次（第 1 条用两次，第 13 条用三次，见各条）；另外 11 处「原文」锚在本计划前面的任务写的行上（Task 3 改 muon 的「直觉」一句、`related` 和它的 spec 的两处断言，改 lion-sign-descent 的「直觉」一句、`related` 和它的 spec 的断言；Task 5 改 shampoo-soap 的「直觉」一句、`related` 和它的 spec 的两处断言），不在这里，执行时前面的任务被审核改过的话，按改过的样子复核。
- **9 条在 14a 写的行上**：lion-sign-descent 的「直觉」一句和 `related`（第 2、3 条），adamw-weight-decay 的「直觉」一句和 `related`（第 4、5 条），lion-sign-descent 的 spec 的测试名、`related` 和模块页、首页卡片的断言（第 8、9、10 条），adamw-weight-decay 的 spec 的 `related` 断言（第 11 条），README 联动 key 清单里 lion-sign-descent 的 `step`（第 12 条）。14a 已经在 `d27bbea` 合并；14a 的批次审核可能还会改这几页，改过的话按下面的「找不到时」处理。
- **2 条在 13b 写的行上**：README 的图组件清单（`AbsPosExplorer` 那一条，第 1 条）、手撕代码清单（`position-encoding/absolute_position.py` 那一条，第 13 条）。
- **其余 7 条在以前的批次写的文件上**：lora、deltanet-family 的一句（第 6、7 条），zero-fsdp 的一句和 `related`（第 14、15 条），qlora 的一句、`related` 和它的 spec 的断言（第 16、17、18 条），这几页都是 `reviewed: false`。

规划时在重放的基线（`d27bbea` 的副本）上逐条确认过，18 行都打印 `1`；也用只读的 `git show` 在真仓库的 `main` 上查过（规划结束时 `main` 还在 `d27bbea`），18 条都是 `1`。开始前在本分支上再跑一遍，每行都应该打印 `1`；有不是 `1` 的，按那一条的「找不到时」处理，处理完在那个任务的提交说明里不用另写。

1. Task 1、4，`README.md`，图组件清单里 `AbsPosExplorer` 那一条的开头（`  - \`AbsPosExplorer\`（absolute-position 的 Explorable，`，13b 写的）：Task 1 在它前面插 `NewtonSchulzExplorer`（14a 的 `SteepestExplorer` 那一条在它前面），Task 4 在它前面（`NewtonSchulzExplorer` 后面）插 `OptMemoryExplorer`。找不到时：这一条被别的计划改过：在同一个清单里找到 `AbsPosExplorer` 那一条，照「改成」把新条目插在它前面，别的条目不动；找不到 `AbsPosExplorer` 时停下来问控制方。
2. Task 2，`src/content/topics/optimization/lion-sign-descent.mdx`，「直觉」第三段的最后一句（指向 lora 的那句），后面接一句指向 muon。找不到时：这句被改写了：把「改成」里新加的一句接在「直觉」第三段的末尾；找不到这一段时停下来问控制方。Task 2 的 spec 钉着新加的那一句，Task 3 的「原文」锚在新加的那一句上。
3. Task 2，`src/content/topics/optimization/lion-sign-descent.mdx`，`related` 的末尾加 muon（共 3 个）。找不到时：这一行变了：在现有的列表末尾加上 `muon`，别的不动；加完超过 8 个时停下来问控制方。Task 3 的「原文」是加完以后的这一行。
4. Task 2，`src/content/topics/optimization/adamw-weight-decay.mdx`，「直觉」里指针那一段的最后一句（指向 lion-sign-descent 的那句），后面接一句指向 muon。找不到时：把「改成」里新加的一句接在指针那一段的末尾；找不到这一段时停下来问控制方。Task 2 的 spec 钉着新加的那一句。
5. Task 2，`src/content/topics/optimization/adamw-weight-decay.mdx`，`related` 的末尾加 muon（共 3 个）。找不到时：在现有的列表末尾加上 `muon`，别的不动；加完超过 8 个时停下来问控制方。
6. Task 2，`src/content/topics/sft-peft/lora.mdx`，「LoRA 一定要用 Adam 吗？」那个追问的最后一句，后面接一句指向 muon（`related` 不动）。找不到时：把「改成」里新加的一句接在这个追问的末尾；找不到这个追问时停下来问控制方。Task 2 的 spec 钉着新加的那一句。
7. Task 2，`src/content/topics/architectures/deltanet-family.mdx`，「几种变体怎么选？」那个追问的最后一句，后面接一句指向 muon（`related` 不动）。找不到时：同第 6 条。
8. Task 2，`tests/e2e/lion-sign-descent.spec.ts`，最后一个测试的名字。找不到时：这个测试被改过名：把名字里「the module lists the three pages in order」这一段换成「the module lists it third」（或照现在的名字改成同样的意思），别的不动。
9. Task 2，`tests/e2e/lion-sign-descent.spec.ts`，最后一个测试里 `related` 的断言。找不到时：照 lion-sign-descent 的 MDX 现在的 `related` 写断言（顺序和 MDX 一样）。
10. Task 2，`tests/e2e/lion-sign-descent.spec.ts`，最后一个测试里模块页的 `ids` 断言和首页卡片的三行。找不到时：模块页的断言改成只比 `ids.slice(0, 3)`，首页卡片的断言删掉（Task 2 的 spec 钉首页卡片）；找不到首页卡片的断言就只改模块页那一行。
11. Task 2，`tests/e2e/adamw-weight-decay.spec.ts`，`related` 的断言。找不到时：同第 9 条，照 adamw-weight-decay 的 MDX。
12. Task 2，`README.md`，「联动高亮」那一条里 lion-sign-descent 的 `step` 一项（14a 写的）的后面：插 muon 的三个 key。找不到时：这一条被别的计划改过：在同一个清单里找到 lion-sign-descent 的 key，照「改成」把新的一段接在它后面，别的条目不动。
13. Task 2、3、5，`README.md`，手撕代码清单里 `position-encoding/absolute_position.py`（NumPy）那一条前面：Task 2 插 `optimization/muon.py`（在 14a 的 `optimization/lion.py` 后面），Task 3 插 `optimization/shampoo.py`（接在 Task 2 那一条后面），Task 5 插 `optimization/optimizer_memory.py`（接在 Task 3 那一条后面）。找不到时：这一条被别的计划改过：在同一个清单里找到 `absolute_position.py` 那一条，照「改成」把新条目插在它前面，别的条目不动。
14. Task 5，`src/content/topics/distributed/zero-fsdp.mdx`，「直觉」第二段（「用混合精度 Adam 时，每个参数要 16 字节」）的最后一句（指向 lora 的那句），后面接一句指向 optimizer-memory。找不到时：这句被改写了：把「改成」里新加的一句接在这一段的末尾；找不到这一段时停下来问控制方。Task 5 的 spec 钉着新加的那一句。
15. Task 5，`src/content/topics/distributed/zero-fsdp.mdx`，`related` 的末尾加 optimizer-memory（共 5 个）。找不到时：在现有的列表末尾加上 `optimizer-memory`，别的不动；加完超过 8 个时停下来问控制方。zero-fsdp 的 spec 不查 `related`。
16. Task 5，`src/content/topics/sft-peft/qlora.mdx`，`qlora-train` 的答案里「**分页优化器。**」那一条的最后一句，后面接一句指向 optimizer-memory。找不到时：把「改成」里新加的一句接在「**分页优化器。**」那一条的末尾；找不到这一条时停下来问控制方。Task 5 的 spec 钉着新加的那一句。
17. Task 5，`src/content/topics/sft-peft/qlora.mdx`，`related` 的末尾加 optimizer-memory（共 4 个）。找不到时：同第 15 条。
18. Task 5，`tests/e2e/qlora.spec.ts`，最后一个测试里 `related` 的断言。找不到时：照 qlora 的 MDX 现在的 `related` 写断言（顺序和 MDX 一样）。

检查命令（在仓库根目录跑，每行都应该打印 `1`，顺序和上面的编号一样）：

```bash
command grep -cF '  - `AbsPosExplorer`（absolute-position 的 Explorable，' README.md
command grep -cF '用 LionW 做 LoRA 和全量微调时最好的学习率差多少，见「LoRA：低秩更新、α/r 与合并回去」那一页。' src/content/topics/optimization/lion-sign-descent.mdx
command grep -cxF 'related: [sgd-momentum-adam, adamw-weight-decay]' src/content/topics/optimization/lion-sign-descent.mdx
command grep -cF '换成 Lion 时学习率和 weight decay 怎样换算，见「Lion 与符号更新：signSGD、Lion 与最速下降的范数视角」那一页。' src/content/topics/optimization/adamw-weight-decay.mdx
command grep -cxF 'related: [sgd-momentum-adam, lion-sign-descent]' src/content/topics/optimization/adamw-weight-decay.mdx
command grep -cF '秩 32 的 LoRA-Muon 在多个种子平均的扫描里验证损失低于稠密的基线，摘要里只提到这一个实验。' src/content/topics/sft-peft/lora.mdx
command grep -cF '论文只测了训练吞吐和迭代时间，没有推理速度的基准。' src/content/topics/architectures/deltanet-family.mdx
command grep -cF "lora does not, and the module lists the three pages in order', async" tests/e2e/lion-sign-descent.spec.ts
command grep -cF "expect(related).toEqual(['sgd-momentum-adam', 'adamw-weight-decay']);" tests/e2e/lion-sign-descent.spec.ts
python3 -c 'print(open("tests/e2e/lion-sign-descent.spec.ts", encoding="utf-8").read().count("  expect(ids).toEqual([\x27sgd-momentum-adam\x27, \x27adamw-weight-decay\x27, \x27lion-sign-descent\x27]);\n  await expect(page.locator(\x27article[data-topic=\"lion-sign-descent\"]\x27)).toContainText(\x275 道面试题 · 含手撕\x27);\n  // 首页的「优化器与训练动态」卡片：3 个知识点、16 道题\n  await page.goto(\x27\x27);\n  await expect(page.locator(\x27a[data-module=\"optimization\"]\x27)).toContainText(\x273 个知识点 · 16 题\x27);\n"))'
command grep -cF "expect(related).toEqual(['sgd-momentum-adam', 'lion-sign-descent']);" tests/e2e/adamw-weight-decay.spec.ts
command grep -cF '`step`（左边的一步 Δθ 和第三行读数，对 `steepest_step` 的 return）；' README.md
command grep -cF '、`position-encoding/absolute_position.py`（NumPy，absolute-pos' README.md
command grep -cF '只训练少量参数、其余冻结时这笔账怎么变，见「LoRA：低秩更新、α/r 与合并回去」那一页。' src/content/topics/distributed/zero-fsdp.mdx
command grep -cxF 'related: [ppo-dpo-grpo, mlp-backprop, rl-frameworks, lora]' src/content/topics/distributed/zero-fsdp.mdx
command grep -cF '65B、batch 16 时和普通的优化器一样快，论文没有给更多的测量。' src/content/topics/sft-peft/qlora.mdx
command grep -cxF 'related: [lora, peft-variants, weight-quantization]' src/content/topics/sft-peft/qlora.mdx
command grep -cxF "  expect(related).toEqual(['lora', 'peft-variants', 'weight-quantization']);" tests/e2e/qlora.spec.ts
```

## Self-review

- **brief 的覆盖：** 三页新页（muon、shampoo-soap、optimizer-memory），order 4、5、6，新题 6 + 5 + 5 = 16 道，题目 id 前缀 `muon-`、`shampoo-`、`optmem-`，每页一道对比题，对着本页的图或表；两张 Explorable（`NewtonSchulzExplorer`、`OptMemoryExplorer`）的数都在 `src/lib/` 里精确算出，玩具的图注和提示框写「示意」；shampoo-soap 的图是 `Compare` 表（五行三列，1280 下余量 238px）；muon 的 NumPy 解法 `muon.py` 必做、有一道手撕题，测试逐步对 `torch` 2.12.0、2.15.0 的 `torch.optim.Muon`；`shampoo.py`、`optimizer_memory.py` 可选、没有手撕题；`related` 都是双向的，lora、deltanet-family 只加单向的指针，`reviewed: true` 的页面（qk-norm、attention-variants）不动；11 篇窗口以后的论文只在答案的「**追问」段落里；不登记新缩写，「Newton–Schulz」写全称；「14b 决定」接在 `batch1-conventions.md` 的末尾。brief 点名的典型错误（Newton–Schulz 的系数、五次换三次、不归一化、$XX^\top$ 和 $X^\top X$、不转置、步数；Muon 的 Nesterov、动量的写法、两种调学习率、`original` 不截到 1、衰减；Shampoo 的 $L_t$、$R_t$ 和幂；显存的主参数按 BF16、两个矩算成一个、8-bit 的缩放和块大小、GaLore 的投影边和 $r$、16 字节从 `zero.ts` 读）和图的每一类对调都在变异清单里。
- **14a 审核的教训：** 逐条对过（Design decision 8）：读数行的次序钉成数组；每个开关档位钉整组图元（三次和五次、存和不存主参数）；滑块的值在两端量过（「三次」「五次」27.2px、「0」「10」、「FP32」「不存」、「128」「2048」都在默认的 4.5em 里），E2E 在两端查不出栏、只占一行；读数里数和单位之间是 `\u00a0`，页面正文不用；答案、图注和提示框里引的图上的数 E2E 都钉，KaTeX 里的用 TeX 注释钉；论文的结果写在它真正出现的实验上（Shampoo 表 1 是每秒的步数，分页优化器在 2305.14314），论文的模型照它的简化写（GaLore 的算法 2 假设 $d_{\text{out}}\le d_{\text{in}}$）；「一直」「都」「第一步就」在每个设定上核对；页面说不改输入的函数测试查原地修改；守卫拒绝 `bool` 时也拒绝 `np.bool_`；一个符号一个意思（`galore_state` 的参数改成 `d_out`、`d_in`）；容差写理由和实测的误差；版本每一份都带。
- **变异检查：** 单元测试 Task 1、4 各 93、80 条，pytest Task 2、3、5 各 64、50、55 条（两种 Python 失败的个数一样），E2E Task 2、3、5 各 26、21、35 条，每条写了改哪一行、应该看到几个失败。每张清单都逐条跑过（改了测试以后整张重跑；Task 5 的 E2E 最后一遍前 7 条在演练树上，机器重启打断以后第 8 到 35 条在重放树上），失败的个数和清单一致；等价的变异规划时换掉了（`_num` 只去掉 `np.bool_` 的一半、Task 1 的 $1-\min$、Task 3 去掉中间的 `@step` 会让构建失败）。
- **没有占位：** 每一步的代码、命令和预期输出都写全了；三个新页面、三个解法和它们的测试、两个组件、两个库文件和单元测试、三个 spec、两段 CSS 都是演练树上的文件原样贴进来的。
- **名字一致：** Task 1、4 的 Interfaces 里的函数名、`data-v`、联动 key 和 Task 2、5 的 spec、页面、`@hl` 一致（演练时每个任务的 E2E 都过了）；两个 Python 孪生的读数和守卫和 TypeScript 的逐个相同（单元测试和 pytest 钉的是同一组数、同一句报错）。
- **演练时改过的地方（都已经在上面的文字里）：** muon 的记号改成 $\beta$、$d_{\text{out}}\times d_{\text{in}}$、$X_k$（Task 2 重做了一遍）；YAML 单引号里的 `\eta'` 改成 `\eta^\prime`；「Story II」改写（罗马数字被缩写检查拦）；390 下滚动的显示公式拆开（Newton–Schulz 的一步先写 $A$，Shampoo 不累积的一步、Adafactor 的 $S_t$）；Task 3 的 E2E 变异「去掉 `@step:4`」换成去掉最后的 `@step:5`；optimizer-memory 的 `galore_state(m, n, r)` 改成 `d_out`、`d_in`，报错的话一起改；全是 0 的块的测试放进 `np.errstate(all='raise')`；字节的式子里 `\text{8-bit AdamW}` 改成 `\text{8-bit}`；AnnotatedCode 里 1033px 的一行报错拆成两行；Task 4、5 的读数补上 `\u00a0` 和离中点远的检查（Task 4 的变异多了一条，80 条）；首页卡片的断言交给最新一页时，旧 spec 里那几行连同前面的空行删掉；qlora 的题目 id 是 `qlora-train`；zero-fsdp 原有一句带两个全角冒号，不进 Task 5 的冒号检查。
- **重放：** 计划写完以后，在真仓库 `main`（`d27bbea`）的一份新克隆（`/private/tmp/p14b-replay`，新建分支 `plan-14b-replay`，`node_modules` 从主仓库 `cp -Rc`，没有 `.astro`）上只按本计划的文字逐个任务重放（`.superpowers/sdd/14b-logs/scripts/replay.py`，每个任务后跑 `14b-logs/checks.sh`）：开始前的检查打印 `ready for plan 14b`，18 条原文的检查命令都打印 `1`；5 个任务都干净地提交（Task 1 到 5 依次是 `d892ac2`、`01c9dd3`、`c20b901`、`ce585cc`、`8fc8c5c`），每个任务的「原文」都正好用上、没有剩下的，Task 1–4 的树和演练树的提交（`9ede122`、`4e04fe0`、`d4ec243`、`092cd00`）一样，Task 5 的四个新文件和演练时记下的一样。每个任务后的检查都和「预期的数字」一致：typecheck 都是 0；Vitest 146/1443、146/1443、146/1443、147/1458、147/1458；pytest 1231、1261、1278、1278、1288（两种 Python 一样）；131、132、133、133、134 页；题库 607、613、618、618、623；卡片 优化器与训练动态 3 · 16、4 · 22、5 · 27、5 · 27、6 · 32，手撕代码 106 · 91、107 · 92、108 · 92、108 · 92、109 · 92。Task 5 以后的 E2E 是 1820 passed、12 skipped、0 failed（Task 1–4 的 E2E 数在演练树上逐个任务跑过，1784、1798、1806、1806）；Task 2、3、5 的禁用词、`@step`、冒号、论文 id、缩写的检查在重放树上都没有输出。演练树上 Task 5 的一次完整 E2E 有一个 rope-interpolation 的测试在手机上等水合超时（同时在跑别的构建），单独重跑 12 个都过，重放树上的完整 E2E 没有失败。重放的提交存成 `14b-logs/bundles/replay.bundle`（`d27bbea..plan-14b-replay`）。
