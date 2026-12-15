# Plan 4c：transformer 模块的残差与参数一组（residual-stream、hyper-connections-attnres、weight-tying、params-flops）Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 第二阶段第 1 批的第三份、也是最后一份计划。先让构建检查 `related` 是否双向，再写残差与参数一组的 4 个新知识点。同时补上 4b 欠下的反向链接：norm-placement 加 residual-stream 和 hyper-connections-attnres，glu-ffn、attention-variants、attention-basics 各加 params-flops。缩写新登记 `HC`、`KDA`、`MSAR`、`MFU`。做完以后 transformer 模块有 11 个知识点、56 道题。约定见 `.superpowers/sdd/batch1-conventions.md` 的「4a 终审」「4b 决定」两节，本计划的决定在执行完后追加为「4c 决定」一节。

| 知识点 | order | 图 | 手撕 | 题数 |
|---|---|---|---|---|
| `residual-stream`（残差流视角） | 8 | 静态图（`ResidualStream`）。上面是方框图：各子层经过 norm 读残差流、用 ⊕ 写回，另有 logit lens；下面是 64 个子层展开后的路径长度分布，分路径条数和按梯度加权两种 | 无 | 4 |
| `hyper-connections-attnres`（残差连接的扩展：HC / mHC / AttnRes） | 9 | `<Compare>` 三个面板（`DepthMix`）：标准残差和 AttnRes 各画 6 层的深度矩阵；mHC 画 4 条流的混合矩阵，一层的和连乘 6 次的各一个 | NumPy：Sinkhorn 投影、一层 mHC、Full AttnRes 的一层输入 | 5 |
| `weight-tying`（Weight Tying 与 Embedding 设计） | 10 | `<Compare>` 两个面板（`TieBlock`）：不共享、共享两种写法的方框图，加上按 Llama 3.2 1B 配置算的参数构成条 | 无 | 4 |
| `params-flops`（参数量与 FLOPs（6ND）） | 11 | Explorable（`ParamsFlopsExplorer`）：6 个滑块（d、L、V、KV head、FFN、T），显示参数分在哪里、每个 token 的训练 FLOPs 分在哪里 | 纯 Python：`count_params`、`train_flops`、`train_days`。参数量用 6 个公开模型的总数核对，FLOPs 用 PyTorch 的 `FlopCounterMode` 核对 | 6 |

**Architecture:**
- **Task 1 只改构建检查。** `src/lib/content-checks.ts` 的 `checkContent` 加一条规则：`related` 单向时构建失败。4b 的 `samples.spec.ts` 已经在 E2E 里查这件事，但 E2E 要先构建、再开浏览器。放进构建以后，改 `related` 时漏了对面那一页，`npm run build` 当场失败，错误信息写明该补哪一页。
- **Task 2、4、6、8 是四张图，各排在对应的知识点之前。**
  - 数据和几何放在 `src/lib/`，是纯函数，用 Vitest 测；组件用 `renderToStaticMarkup` 测。
  - `ResidualStream`、`DepthMix`、`TieBlock` 是静态组件。`ParamsFlopsExplorer` 是 Explorable，页面上写 `client:visible`。
  - Task 6 的 `src/lib/param-count.ts` 从模型配置数参数，weight-tying 的图和 params-flops 的可调图共用。
- **Task 3、5、7、9 各写一个知识点：** 内容（MDX）加 E2E。
  - hyper-connections-attnres 和 params-flops 另有解法和 pytest，放在 `solutions/transformer/`。代码里带 `@hl` 的行和图联动。
  - 四页都有「图示」。每道对比题比的都是图里画出来的东西。
- **缩写和 `related` 在用到的那个任务里登记、补齐。** Task 1 之后，单向的 `related` 过不了构建，所以每个任务要把两边一起改。

**Tech Stack:**
- Astro 7.5（static）+ MDX、React 19（`@astrojs/react`）
- Vitest 4（`react-dom/server` 的 `renderToStaticMarkup`）、Playwright
- Python 3.12+ / pytest 9、NumPy 2、PyTorch CPU。本地用 NumPy 2.4、torch 2.12 验证过；CI 是 Python 3.13 + torch 2.15.0。`torch.utils.flop_counter.FlopCounterMode` 在这两个版本里都有。
- 不新增依赖

**相关文档：**
- Spec：`docs/superpowers/specs/2026-12-14-llm-interview-review-site-design.md`。主要看 §5.2 头部字段、§5.3 手撕代码、§7.3 对比规则、§7.4 联动、§9 准确性、§10 质量检查。
- 前沿检索：`.superpowers/sdd/phase2-batch1-frontier.md`。相关的条目：
  - A 节：A8 residual-stream、A9 weight-tying、A10 params-flops；
  - B 节：B1 Kimi K3、B4 xHC、B5 DepthBench、B9 MSAR、B12 HiRes、B14 Depth-Attention、B15 stream collapse、B16 Birkhoff、B18 BoV；
  - 「新知识点定义：`hyper-connections-attnres`」一节。
- 第 1 批约定：`.superpowers/sdd/batch1-conventions.md`。
- 上一份计划：`docs/superpowers/plans/2026-12-15-plan-4b-transformer-norms-ffn.md`，格式和检查顺序与本计划一样。
- 内容范例：
  - `src/content/topics/transformer/glu-ffn.mdx`：Compare 面板、维度表、手撕；
  - `src/content/topics/transformer/rmsnorm-dyt.mdx`：Explorable。

**前置条件和分支：** Plan 4b 已经合并到 `main`，包括终审修复 2154916 和随后的 b4ebd9e（`quiz-random.spec.ts` 改成在页面里一次发完一轮题，题库变大以后不超时）。开始前确认：

```bash
git switch main
test -f solutions/transformer/glu_ffn.py && grep -q "related: \[rmsnorm-dyt, qk-norm\]" src/content/topics/transformer/norm-placement.mdx && grep -q "page.evaluate" tests/e2e/quiz-random.spec.ts && echo "plan 4b is on main"
git switch -c plan-4c-residual-params
```

Expected：先打印 `plan 4b is on main`，然后切到新分支 `plan-4c-residual-params`。没有打印就停下：缺 b4ebd9e 时，Task 3 之后的 `quiz-random.spec.ts` 会超时。

## Design decisions

1. **`related` 双向改成在构建时检查（Task 1，控制方给的可选项，本计划采用）。**
   - `checkContent` 对每条 `related` 多查一步：对面那页的 `related` 里也要有本页。缺的话报 `topic "A": related topic "B" does not link back — add "A" to its related`。
   - `samples.spec.ts` 的同一条检查保留，不改 E2E。
   - 现有的 20 页都满足这条规则，Task 1 Step 6 构建一遍确认。
   - 之后每个任务改 `related` 时，两边必须在同一个任务里改，否则这个任务的构建就过不了。
2. **每个知识点至少一张图（spec §1）；对比题只比图里画出来的东西，每道对比题下面都会出现「↑ 回看图示对比」。**
   - residual-stream 的图不是对比图，这一页不写对比题。E2E 断言对比题和「回看图示」链接都是 0 个。
   - hyper-connections-attnres 的对比题 `hc-attnres-compare` 比的是三个面板：深度矩阵和混合矩阵的形状、行和与列和、维度表的四列。
   - weight-tying 的对比题 `weight-tying-compare` 比的是两个面板：方框图、参数条、维度表的三列。
   - params-flops 的图是 Explorable，不是对比图，这一页也不写对比题。
3. **residual-stream 的图（Task 2）分上下两块。**
   - 上面是方框图，由下往上依次是 token 嵌入、第 1 层的 attention 和 FFN、⋮、第 L 层的 attention 和 FFN、最后的 norm、$W_U$。每个子层先过 norm 读残差流，再用 ⊕ 写回去。中间层引出一条虚线到「norm·W_U」，表示 logit lens。
   - 下面是 32 层（64 个子层，和 Llama 2 7B 一样）的路径长度分布。把 $\partial x_L/\partial x_0 = \prod(I + J_l)$ 展开，经过 $k$ 个子层的路径占 $\binom{64}{k}/2^{64}$，画成灰色柱。主色折线假设每经过一个子层梯度乘上 $g = 0.5$（示意），也就是 $p = g/(1+g) = 1/3$ 的二项分布。
   - 读数用单元测试锁定：峰值 32，28–36 占 74.0%；加权后峰值 21，14–28 占 95.3%。
   - 这张图不在 Compare 里，直接写在 MDX 的「图示」下面，也没有联动 key：这一页没有代码，也没有维度表。
4. **hyper-connections-attnres 的图（Task 4）用的都是玩具数字，单元测试锁定。**
   - 标准残差和 AttnRes 画 6×6 的深度矩阵。第 $l$ 行是第 $l$ 层的输入，第 $i$ 列是来源 $i$（$x_0$ 是嵌入）；还看不到的层画成虚线格，每个面板 21 个实格、15 个虚线格。
   - 标准残差每格都是 1，行和是 1 到 6。
   - AttnRes 的 logits 在最近一层加 2、在嵌入加 1.2，按行做 causal softmax（复用 4a 的 `causalSoftmax`），每行和为 1。
   - mHC 画两个 4×4 矩阵。左边是一层的 $H^{\text{res}}$：一组对角线约为 3 的玩具 logits，经过 20 轮 Sinkhorn（每轮先列后行，和 mHC 论文一样），行和、列和误差都在 $10^{-5}$ 以内。右边是同一个矩阵连乘 6 次，仍是双随机矩阵，第二奇异值 $\sigma_2$ 从 0.80 降到 0.26。
   - $\sigma_2$ 用幂迭代算 $\|M - J/n\|_2$。全 1 向量是双随机矩阵奇异值为 1 的奇异向量，所以减掉 $J/n$ 以后剩下的最大奇异值就是 $\sigma_2$。
   - 面板宽 200，在 390 宽下 `mobile="stack"` 上下排。
5. **weight-tying 的图（Task 6）用 Llama 3.2 1B 的配置。**
   - 这个模型本来就共享嵌入，总参数 12.36 亿，嵌入占 21.3%。把同一个配置改成不共享，总参数是 14.98 亿，两个矩阵合占 35.1%。
   - 方框图由下往上是 token id、$W_E$、$L$ 层、输出矩阵、logits。不共享时输出矩阵是实线的 `W_U（d×V）`；共享时是虚线的 `W_Eᵀ（d×V）`，右边一条连线标「同一个矩阵」。
   - 参数条按参数量分段：不共享三段（17.5%、17.5%、64.9%），共享两段（21.3%、78.7%）。
   - 参数量由 `countParams` 从配置算出。它和 Hugging Face 上 6 个公开模型的总数逐个相等：Llama 2 7B、Llama 3 8B、Llama 3.2 1B、Qwen2.5-0.5B、GPT-2、GPT-2 medium。GPT-2 有偏置、带 β 的 LayerNorm 和学出来的位置嵌入，Qwen2.5 只有 Q、K、V 带偏置，单元测试锁定这些总数。
6. **params-flops 的图（Task 8）和 FLOPs 的口径。**
   - 6 个滑块：
     - hidden 维度 $d$：1024、2048、4096、8192；
     - 层数 $L$：8–80，步长 8；
     - 词表 $V$：32000、50257、128256、151936、256128；
     - KV head：MQA 1 组、GQA 8 组、MHA；
     - FFN：`ReLU 4d`、`SwiGLU 8d/3`、`SwiGLU ×1.3`；
     - 序列长度：1K–128K，滑块值是 $\log_2 T$，10–17。
   - 每个 head 128 维。默认是 Llama 3 8B：80.30 亿参数，$d_{ff} = 14336$，8K 上下文时每个 token $5.79\times10^{10}$ FLOPs，attention 占 22.2%。改三个滑块（词表、KV head、FFN）再把序列长度调到 4K，就是 Llama 2 7B：67.38 亿参数，$4.61\times10^{10}$ FLOPs，attention 占 14.0%。
   - 口径：一次乘加算 2 FLOPs，训练是前向的 3 倍。每个 token 的训练 FLOPs 是 $6N_{\text{mm}} + 12LTq$：
     - $N_{\text{mm}}$ 是各层投影和 FFN 的权重，加上输出矩阵 $Vd$，不含偏置。共享嵌入时输出矩阵照样要乘；输入嵌入是查表，不算；
     - $q = H\cdot d_h$；
     - attention 按完整的 $T\times T$ 算，不按 causal 减半，和 attention-basics 每层每条序列 $4T^2d$ 的写法一致。
   - 这个口径和 PyTorch 的 `FlopCounterMode` 逐个相等：Task 9 的 pytest 搭一个 2 层的小 Llama，共享、不共享各数一次，都精确对上。
   - 行是 HTML，不是 SVG，所以 `[data-hl-on]` 的样式写在 `pfx__` 一节。
7. **两份参数计数，分别测。**
   - TS 的 `countParams`（图用）和 Python 的 `count_params`（手撕）是两份独立的实现，各自用同样的 6 个 Hugging Face 总数测试。
   - Python 那边还用 PyTorch 模块的 `parameters()` 核对；`swiglu_hidden` 从 glu-ffn 的解法里 import，不重写。
   - TS 的 `swigluHidden` 和它是同一条规则，单元测试锁定 11008、14336、28672（`multiple_of` 256 / 1024 / 4096）。
8. **联动 key**（见下表）：
   - hyper-connections-attnres：`ds` 连接 mHC 面板的两个矩阵和 Sinkhorn 的两行归一化，`depth` 连接 AttnRes 面板的矩阵和 softmax 那一行。标准残差的权重是写死的，不联动。
   - weight-tying：`emb` 只在图和维度表之间，这一页没有代码。
   - params-flops：`embed`、`attn`、`ffn`、`ctx` 连接可调图的行和 `params_flops.py` 的四行。
   - Compare 面板是静态的，和 glu-ffn 一样不加悬停提示。
9. **缩写。**
   - Task 5 登记 `HC`（topic `hyper-connections-attnres`）、`KDA`（没有 topic）和 `MSAR`（topic `hyper-connections-attnres`）。
   - Task 9 登记 `MFU`（topic `params-flops`）。
   - 都在第一次单独使用之前登记。`mHC`、`xHC`、`FLOPs`、`AttnRes`、`OLMoE`、`PaLM`、`A100` 不是全大写缩写，不用登记。`A100-80GB` 里的 `GB` 在 ignore 清单里。
   - 用到的、已经登记过的：`LN`、`FFN`、`RMS`、`KV`、`LLM`、`MLP`、`GLU`、`GPT`、`GPU`、`GQA`、`MHA`、`MLA`、`SDPA`。
   - 不要写的：`AV`（写「$QK^\top$ 和 $AV$」放进公式）、`QKV`、`TPU`、`HFU`（写「硬件 FLOPs 利用率」）、`BF16`、`DHC`、`VWN`、`TFLOP/s`。
10. **任务顺序和 `related`。** 顺序是：双向检查（Task 1）→ ResidualStream（2）→ residual-stream（3）→ DepthMix（4）→ hyper-connections-attnres（5）→ param-count 和 TieBlock（6）→ weight-tying（7）→ train-flops 和 ParamsFlopsExplorer（8）→ params-flops（9）。每个任务把两边一起改：
    - Task 3：residual-stream `[norm-placement]`；norm-placement 加 residual-stream。
    - Task 5：hyper-connections-attnres `[residual-stream, norm-placement]`；residual-stream 变成 `[norm-placement, hyper-connections-attnres]`，norm-placement 加 hyper-connections-attnres。
    - Task 7：weight-tying `[residual-stream]`；residual-stream 加 weight-tying。约定文件里 weight-tying 只连 params-flops，这里多连了 residual-stream：weight-tying 讲的直接路径 $W_E W_U$ 就是残差流视角里那条不经过任何层的路径。
    - Task 9：params-flops `[glu-ffn, weight-tying, attention-variants, attention-basics]`；这四页各加 params-flops。
11. **解法。**
    - `hyper_connections_attnres.py` 用 NumPy、float64；`params_flops.py` 不 import 任何东西，配置是普通的 dict。
    - `# @step` 分步，⚠️ / 💡 单独一行。`sigmoid`、`softmax` 放在 region 外，页面上看不到。
    - 和图联动的行在行尾写 `# @hl:<key>`，一行只写一个 key：
      - Sinkhorn 的两行归一化是 `ds`，AttnRes 的 softmax 是 `depth`；
      - `count_params` 的 `embed`、`attn`、`ffn` 三行，`train_flops` 的 `ctx` 一行。
12. **数字的来源和口径**（详见下面「核对过的数字」）。
    - 2026 年 6 月以后的论文只用摘要或前沿文件里的说法：2606.02780、2606.03483、2606.05014、2607.14530、2607.24653、2609.32534、2610.06653、2610.13630、2610.41711。
    - 2409.19606（HC）、2512.24880（mHC）、2603.15031（AttnRes）、2410.17897（ResFormer）读了 HTML 或 PDF 全文。
    - 2001.08361、2203.15556、2204.02311、2307.09288、2403.08295、2407.21783、2412.15115、1608.05859、1706.03762 读了 PDF。
    - 参数总数取自 Hugging Face 仓库的 `config.json` 和 safetensors 元数据。
    - 和 4b 页面共有的事实按页面上的写法重述，不照抄 4b 计划：$\sqrt{65} \approx 8.06$、12.5%、1/8，$4d^2 + 8d^2 = 12d^2$，Llama 3 8B 每层 $13d^2$。
    - 只在一篇论文、一个规模上看到的结论，正文都写明规模，例如 mHC「27B」、HC「1B 的 OLMo」、MSAR「18B、28B 的 MoE」、BoV「135M 和 780M」。
13. **E2E 端口：** 一律用 4399（README 和 `playwright.config.ts` 的默认值），绝不碰 4321。

**联动 key（同一页里一个 key 只表示一种东西）：**

| 页面 | key | 图里 | 维度表 | 代码里 |
|---|---|---|---|---|
| hyper-connections-attnres | `ds` | mHC 面板的两个 4×4 矩阵（32 格） | — | `M = M / M.sum(axis=0, keepdims=True)`、`M = M / M.sum(axis=1, keepdims=True)` |
| hyper-connections-attnres | `depth` | AttnRes 面板的 21 个实格 | — | `alpha = softmax(K @ w)` |
| weight-tying | `emb` | 两个面板里和词表一样大的矩阵（不共享：`W_U`、`W_E`；共享：`W_Eᵀ`、`W_E`），以及参数条里对应的段 | 「嵌入相关的参数」列（`key: true`） | — |
| params-flops | `embed` | W_E、W_U 两行 | — | `embed = V * d + …` |
| params-flops | `attn` | attention 那一行 | — | `attn = 2 * d * q + 2 * d * kv` |
| params-flops | `ffn` | FFN 那一行 | — | `ffn = mats * d * cfg["d_ff"]` |
| params-flops | `ctx` | FLOPs 里 QKᵀ 和 AV 那一行 | — | `ctx = 12 * L * seq_len * q` |


**核对过的数字：**

图的读数（单元测试和 E2E 锁定）：
- residual-stream（Task 2）：
  - $2^{64} \approx 1.8\times10^{19}$；
  - $\binom{64}{32}/2^{64} = 0.09935$，28–36 合计 0.7396（显示 74.0%），标准差 $\sqrt{64/4} = 4$；
  - 加权后 $p = 1/3$，均值 $64/3 = 21.33$，峰值在 $k = 21$，14–28 合计 0.9532（95.3%）；
  - 两种分布的最大值都在纵轴上限 0.12 以内。
- hyper-connections-attnres（Task 4）：
  - 标准残差的行和是 1 到 6；
  - mHC 一层的 $\sigma_2 = 0.80$，连乘 6 次以后 0.26；
  - 置换矩阵的 $\sigma_2 = 1$，均匀矩阵的 $\sigma_2 = 0$。
- weight-tying（Task 6），Llama 3.2 1B：
  - $Vd = 128256 \times 2048 = 262{,}668{,}288$；
  - 每层 attention $2\cdot2048\cdot2048 + 2\cdot2048\cdot512 = 10{,}485{,}760$，FFN $3\cdot2048\cdot8192 = 50{,}331{,}648$，两个 norm 4096，合计 60,821,504；
  - 共享时总参数 $262{,}668{,}288 + 16\times60{,}821{,}504 + 2048 = 1{,}235{,}814{,}400$，嵌入占 21.25%；
  - 不共享时 1,498,482,688，两个矩阵占 35.06%；
  - 参数条三段 17.5% / 17.5% / 64.9%，两段 21.3% / 78.7%。
- params-flops（Task 8），Llama 3 8B，$T = 8192$：
  - $N_{\text{mm}} = 32\times(2\cdot4096^2 + 2\cdot4096\cdot1024 + 3\cdot4096\cdot14336) + 128256\cdot4096 = 7{,}504{,}658{,}432$；
  - $6N_{\text{mm}} + 12\cdot32\cdot8192\cdot4096 = 5.79\times10^{10}$，attention 占 22.2%；
  - FFN $32\times176{,}160{,}768 = 5{,}637{,}144{,}576$（56.37 亿），占 70.2%；
  - 每个词表矩阵占 6.5%。
- params-flops，Llama 2 7B：
  - $N_{\text{mm}} = 6{,}607{,}077{,}376$，$6N_{\text{mm}} = 3.96\times10^{10}$；
  - $T = 4096$ 时 attention $6.44\times10^{9}$，总 $4.61\times10^{10}$，attention 占 14.0%，是矩阵乘的 16.3%（$1/6$ 的近似）；
  - $T = 32768$ 时占 56.5%，$T = 131072$ 时占 83.9%；
  - Llama 3 8B 在 $T = 131072$ 时占 82.1%；
  - 图里 norm 参数占比最大的情况（$d = 8192$、$L = 8$、$V = 256128$）是 $1.15\times10^{-4}$，所以图注写「不到总数的千分之一」。

手算（答案里用到）：
- $1.05^{60} = 18.68$，$0.95^{60} = 0.046$。
- mHC 的显存读写（论文表 2）：
  - 标准残差读 $2C$、写 $C$；
  - HC 读 $(5n+1)C + n^2 + 2n$、写 $(3n+1)C + n^2 + 2n$；
  - $n = 4$ 时合计 $34C + 48 \approx 34C$。
- Llama 3 8B 的参数：
  - 每层 attention $2\cdot16{,}777{,}216 + 2\cdot4{,}194{,}304 = 41{,}943{,}040 = 2.5d^2$，FFN $176{,}160{,}768 = 10.5d^2$，每层 $218{,}112{,}000 \approx 13d^2$；
  - $32\times218{,}112{,}000 + 2\times525{,}336{,}576 + 4096 = 8{,}030{,}261{,}248$；
  - 两个矩阵占 13.08%，共享只省 6.54%（页面写 13.1%、6.5%）。
- Llama 2 7B 的参数：
  - 每层 $4d^2 + 3\cdot4096\cdot11008 + 8192 = 202{,}383{,}360 \approx 12.06d^2$；
  - $32\times202{,}383{,}360 + 2\times32000\times4096 + 4096 = 6{,}738{,}415{,}616$。
- 其他模型的嵌入占比：
  - Qwen2.5-0.5B $151936\cdot896/494{,}032{,}768 = 27.56\%$；
  - Gemma 2B $524{,}550{,}144/2{,}506{,}172{,}416 = 20.9\%$；Gemma 7B $786{,}825{,}216/(786{,}825{,}216 + 7{,}751{,}248{,}896) = 9.2\%$。
- Llama 2 7B 的 MFU：
  - $6ND = 6\times6{,}738{,}415{,}616\times2.0\times10^{12} = 8.086\times10^{22}$；
  - $184{,}320\times3600 = 6.64\times10^{8}$ GPU 秒；
  - $8.086\times10^{22}/(6.64\times10^{8}\times312\times10^{12}) = 39.06\%$；
  - 加上 4096 上下文的 attention 是 44.52%；
  - 2048 张卡、MFU 40%：$8.086\times10^{22}/(2048\times312\times10^{12}\times0.4)/86400 = 3.66$ 天。
- 每个参数的 token 数：Llama 2 7B $2.0\times10^{12}/6.738\times10^{9} = 297$；Chinchilla 1B 配 20.2B，$6\times10^9\times20.2\times10^9 = 1.21\times10^{20}$。
- Llama 3 405B：$6\times405\times10^9\times15.6\times10^{12} = 3.79\times10^{25}$，论文写 $3.8\times10^{25}$。
- $\sqrt d$ 的缩放：
  - $1/\sqrt{512} = 0.0442$，$\sqrt{512} = 22.6$；
  - 正弦位置编码每维的 RMS 是 $1/\sqrt2 = 0.707$，$0.707/0.0442 = 16 = \sqrt{256}$。
- 和 norm-placement 页共有的数：64 个 RMS 为 1 的子层之后残差流的 RMS 是 $\sqrt{65} \approx 8.06$；最后一个子层加的量占 12.5%；它的雅可比那一项约是第 1 个子层的 1/8。

论文（标题都核对过 arXiv 摘要页）：
- 1605.06431（Veit et al.）：残差网络是许多路径的集合，路径之间依赖不强，损伤实验像集成；110 层的 ResNet 里，大部分梯度来自只有 10–34 层深的路径。
- Elhage et al. 2021（*A Mathematical Framework for Transformer Circuits*）：
  - 残差流、没有特权基、子空间；
  - 有些神经元和 head 像在做「内存管理」；
  - MLP 神经元通常是残差流维度的 4 倍，带宽紧张；
  - 直接路径 $W_U W_E$ 近似二元统计（Barack → Obama）；
  - $W_U$ 常叫「反嵌入」，但不应指望它是 $W_E$ 的逆。
- 2303.08112（tuned lens）：每个 block 训一个仿射探针，在 20B 以内的模型上比 logit lens 更准、偏差更小。
- 2403.17887：删掉多达一半的层，用 QLoRA 修复，问答基准下降很小；作者给出两种解释，没有下结论。
- 2502.05795：Llama、Mistral、DeepSeek、Qwen 都有近一半的层作用不如预期，归因于 Pre-LN。
- 2602.05970（摘要）：loss 与深度成反比；多半是功能相似的层集成平均，而不是组合出新计算，也不是离散化光滑的动力学；效率低但稳健。
- 2410.17897（ResFormer，全文）：
  - $V_n' = \lambda_{n,1}V_1 + \lambda_{n,2}V_n$，两者都取 0.5 叫 Identity-ResFormer；
  - 同样的验证 loss，少用 16.11% 参数、20.3% 训练数据；
  - 8 层模型的消融：只有第一层 value 的残差有明显收益，最后几层最需要；
  - SVFormer 的 KV cache 约减半。
- 2606.05014（Depth-Attention，摘要）：
  - 在同一个 token 位置上沿深度做 attention，复用 Q、K、V 投影和 KV cache 的槽位，没有新参数，推理时不增加常驻状态；
  - 1.5B、3B 的 Qwen3 式模型，下游最多高 2.3 分，额外 FLOPs 不到 0.01%。
- 2606.02780（BoV，摘要）：深层的 value 只要与上下文无关的、按 token 的向量；最后三分之一的层按 token 查表；135M、780M；780M 上 21 个基准的平均分与之前最好的方法持平。
- 2609.32534（DepthBench，摘要）：固定大小和训练配方，扫宽深比，比较 10 种结构；HC 和 Full AttnRes 在极深的形状下仍然变好。
- 2409.19606（HC，全文）：
  - 动机是 Pre-Norm 和 Post-Norm 在梯度消失和表示塌缩之间此消彼长；层可以重排成顺序或并行；
  - 1B 的 OLMo 训 500B token：$n = 1$ 不如基线，$n > 1$ 明显更好，$n = 4$ 最好，$n = 8$ 几乎不再提升；
  - OLMoE-1B-7B 换成动态 HC（$n = 4$）收敛快 1.8 倍。
- 2512.24880（mHC，全文）：
  - 27B 上 HC 复合映射的增益峰值 3000（图 3）；12k 步左右 loss 突增，和梯度范数的不稳定高度相关；
  - 双随机矩阵构成 Birkhoff 多面体，即置换矩阵的凸包；谱范数不超过 1；$n = 1$ 退化成标量 1；
  - Sinkhorn 先 exp、20 轮；$H^{\text{pre}} = \sigma$、$H^{\text{post}} = 2\sigma$，非负，避免抵消；
  - 借鉴 DeepSeek-V3 架构的 3B、9B、27B MoE；复合增益最大约 1.6；最终 loss 低 0.021；$n = 4$ 时训练只多 6.7%；
  - 降低开销靠 kernel 融合、混合精度、TileLang、选择性重算、DualPipe 里的通信重叠；
  - 系数要为反向存激活，流水线通信多 $n$ 倍。
- 2603.15031（AttnRes，全文）：
  - PreNorm 下 hidden state 的大小按 $O(L)$ 增长；
  - 伪 query $w_l$ 初始化为 0，原文说这样避免训练波动，并做实验验证过；
  - Full 版 $O(L^2d)$ 计算、$O(Ld)$ 显存，普通训练里不额外占显存；
  - Block 版 $N \approx 8$；loss 相当于 1.25 倍计算的基线；推理延迟多不到 2%；
  - 实验在 Kimi Linear 48B / 3B 激活上，训 1.4T token。
- 2607.24653（Kimi K3，摘要）：2.8T 总参数、104B 激活；KDA、AttnRes、Stable LatentMoE；scaling 效率约为 K2 的 2.5 倍。Kimi Linear 的 KDA:MLA 是 3:1（前沿文件）。
- 2606.03483（stream collapse，摘要）：
  - 流有排列对称性；早期播种之后，残差混合矩阵常停在单位矩阵附近，信号集中在一条主导流上；
  - 初始化时打破对称性能缓解，并提升各种 mHC 变体的效果。
- 2607.14530（xHC，摘要）：
  - 停在 $n = 4$ 的原因：写回不足，生成矩阵的成本随 $n$ 立方增长；
  - 16 条流每层只更新 4 条；18B 上比 mHC 高 4.0；
  - 同样 loss 时普通残差、mHC 分别需要 1.50 倍、1.19 倍计算；
  - xHC-Flash 的显存读写从 $73.5C$ 降到 $40C$。
- 2610.13630（MSAR，摘要）：
  - 多尺度因果卷积、多头沿深度检索、不持久保存多条流；
  - 18B、28B 的 MoE，12 个下游基准；
  - 计算加速 1.58 倍（AttnRes 1.35 倍、mHC 1.30 倍）。
- 2610.41711（HiRes，摘要）：
  - 块内 $d$ 维 PreNorm、块间 $D$ 维 PostNorm；FLOPs 效率 1.30 倍；
  - OLMoE-1B-7B 训 500B token，loss 低 0.0208、下游高 1.14 分；
  - 不需要专门的 kernel。
- 2610.06653（Birkhoff，摘要）：均值通道上 mHC 恰好是普通残差；差分通道每层至多乘上 $\sigma_2$，视野约 $1/(1-\sigma_2)$；非负矩阵里只有置换矩阵不会塌缩。
- 1608.05859（Press & Wolf，PDF）：
  - 输出矩阵是合格的词向量（Simlex999 等）；多种语言模型的 perplexity 明显下降；翻译模型缩到一半以下；
  - 更新规则：不共享的输入嵌入每步只更新当前 token 那一行，输出矩阵每行都更新；共享的矩阵更像输出矩阵。
- 1611.01462（Inan et al.，摘要）：one-hot 目标下输入、输出被孤立表示；提出的损失框架推出要把两者绑在一起；Penn Treebank 上取得当时最好的结果。
- 1706.03762：3.4 节，两个嵌入层和 softmax 前的线性层共享权重，嵌入层乘 $\sqrt{d_{\text{model}}}$，没有写理由。
- 2403.08295（Gemma）：表 2 的嵌入参数 2B 是 524,550,144、7B 是 786,825,216，非嵌入参数 7B 是 7,751,248,896；为了减小模型而共享；词表 256128。
- 2412.15115（Qwen2.5）：表 1，0.5B、1.5B、3B 共享，7B 到 72B 不共享。
- 2603.26663（摘要）：
  - 共享的矩阵更接近输出矩阵；原因是训练早期输出端的梯度占主导；
  - tuned lens 显示早期层的计算受损；放大输入端的梯度可以减小偏差；
  - 有助于解释大规模时共享的害处。
- 2001.08361（Kaplan）：
  - 式 2.1、2.2，$N \approx 2d_{\text{model}}n_{\text{layer}}(2d_{\text{attn}} + d_{ff})$；
  - 前向 $2N + 2n_{\text{layer}}n_{\text{ctx}}d_{\text{model}}$；$d_{\text{model}} > n_{\text{ctx}}/12$ 时取 $C \approx 6N$；
  - 表 1 中 attention 那一行是 $2n_{\text{layer}}n_{\text{ctx}}d_{\text{attn}}$；
  - 指数 0.73 / 0.27（Chinchilla 引用）。
- 2203.15556（Chinchilla）：
  - 400 多个模型，不到 70M 到 16B 以上的参数，5B 到 400B 以上的 token；
  - 三种方法的 $a$ 是 0.50 / 0.49 / 0.46，$b$ 是 0.50 / 0.51 / 0.54；
  - 表 3：1B 配 20.2B token、10B 配 205.1B、67B 配 1.5T，67B 那一行的算力是 $5.76\times10^{23}$；
  - 70B 训 1.4T token，Gopher 是 280B 参数、300B token；
  - 附录 F 表 A4：73M 到 6.8B，比值 0.99–1.10。不是 1.03–1.10：73M 那一行是 1.03，6.8B 那一行是 0.99。
- 2204.02311（PaLM）附录 B：
  - 每个 token $6N + 12LHQT$；
  - 540B 不含 attention 的 MFU 45.7%，含 attention 46.2%，硬件 FLOPs 利用率 57.8%；
  - A100 的峰值按 312 TFLOP/s（页面写「每秒 $312\times10^{12}$ FLOPs」）。
- 2307.09288（Llama 2）：7B 训 2.0T token，4k 上下文，184,320 个 A100-80GB 的 GPU 小时。
- 2407.21783（Llama 3）：FFN 14,336；论文写词表 128K，Hugging Face 的 `vocab_size` 是 128256；405B 训 15.6T token，$3.8\times10^{25}$ FLOPs。
- Hugging Face 的参数总数：
  - Llama 2 7B 是 6,738,415,616（F16）；safetensors 元数据里另有 2048 个 F32 的数，按配置推出来的参数量里没有它们，不计入；
  - Llama 3 / 3.1 8B 8,030,261,248；Llama 3.2 1B 1,235,814,400；Qwen2.5-0.5B 494,032,768；
  - GPT-2 是 137,022,720 减去 $12\times1024^2$ 的 attention mask 缓冲区，等于 124,439,808；GPT-2 medium 是 379,988,992 减去 $24\times1024^2$，等于 354,823,168；
  - gemma-2b 2,506,172,416。

凭记忆、但有把握的事实（页面里没有另标来源）：
- Llama 2 7B 有 32 层、$d = 4096$、FFN 11008、词表 32000。这些也在 Hugging Face 的 `config.json` 里，Task 6 的配置照抄了它。
- Llama 3.2 1B 共享嵌入（`tie_word_embeddings: true`）。
- 原始 Transformer 的正弦位置编码每一对维度是 $(\sin, \cos)$。
- PyTorch 的 `FlopCounterMode` 只数矩阵乘类的算子（`mm`、`bmm`、`addmm` 等），每次乘加算 2；`nn.Embedding` 的查表、softmax、RMSNorm 不算。Task 9 的 pytest 用一个 2 层的小 Llama 实测锁定了这一点（attention 写成显式的 `q @ k.transpose(-2, -1)`，不用 SDPA）。

页面上明确标了「推论」的两处：
- 共享后直接路径变成对称的 $W_E W_E^\top$；
- 乘 $\sqrt d$ 的解释。

另有一句「Kaplan 那一项相当于按 causal 只算一半的位置」，标了「这是推论，表里没写原因」。

## Global Constraints

- **端口：** 绝不使用、也不探测 4321 端口（本机另有一个无关的服务）。
  - E2E 只用这一种方式运行：`env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`。只跑某个文件时在后面加路径，例如 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/residual-stream.spec.ts`。
  - E2E 测的是 `dist/`，改了代码或内容要先 `npm run build`。
  - 跑完用 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 确认没有输出，也就是没有残留进程。
  - 不加 `--host`，不绑定 `0.0.0.0`：所有本地服务只监听本机。
- **每个任务的检查顺序：** `npm run typecheck` → `npx vitest run` → `npm run test:py` → `npm run build` → E2E 全量。每一步的预期输出写在任务里。每个任务结束时都跑 E2E 全量，只加单元测试的任务也一样：它的数字应该不变。
- **依赖：** 不新增任何 npm 或 Python 依赖。万一要改 npm 依赖，用 `npx -y npm@11.21.3 install …`（CI 的 Node 24 自带 npm 11.21.3）。
- **Python：** 用 `npm run test:py`，有 `.venv/` 就用里面的 Python。不要往全局 Python 里 `pip install`。
  - 做「确认测试抓得住错误」那几步时，如果结果和预期对不上，先执行 `find solutions -name __pycache__ -prune -exec rm -rf {} +` 再跑：同一秒内改了文件、文件大小又没变时，Python 会用旧的 `.pyc`。
- **import 路径：**
  - `src/lib/**` 和 `src/components/viz/**` 用相对路径（`../../lib/depth-mix`），因为 Vitest 没有 `@/` 别名；
  - MDX 和 `.astro` 用 `@/`；
  - 解法的测试按文件名 import 同目录或别的目录的解法：pytest 把每个测试目录放进 `sys.path`，所以 `from glu_ffn import swiglu_hidden` 能直接用。
- **内容规则：**
  - 界面和正文用中文，技术术语保留英文。只用公开资料，网站对整个互联网公开。使用包容性用语。
  - 头部：`reviewed: false`、`updated: 2026-12-15`；不用 YAML 锚点和 `<<:` 合并键。
  - `related` 只能指向已经存在的知识点，而且必须双向：A 列了 B，B 也要列 A。Task 1 之后由构建检查，`samples.spec.ts` 也查。每个任务结束时都要双向成立。
  - 正文的二级标题只有 `## 直觉`、`## 图示`、`## 推导`、`## 手撕`，按这个顺序。图示和手撕可以没有，直觉和推导必须有。「面试追问」和「论文」由页面自动生成。
  - 题目 `id` 用 kebab-case、全站唯一，前缀按约定文件：`resid-`、`hc-attnres-`、`weight-tying-`、`params-flops-`。
  - 题目 `type` ∈ 概念 / 对比 / 计算 / 开放 / 手撕。答案是 Markdown + KaTeX。正文和答案都**不用表格**，用列表。
  - 每个知识点至少一张图（spec §1）。「对比」题只写本页图示里真的画出来的对比：每道对比题都会出现「↑ 回看图示对比」。没有对比图的页面不写对比题。
  - 2026 年 6 月以后的论文，事实只能来自 `.superpowers/sdd/phase2-batch1-frontier.md` 或 arXiv 摘要。本计划里的内容已经按这个要求写好，照抄即可，不要自行增补数字。
  - 全大写缩写（至少两个大写字母）必须已经登记在 `src/data/glossary.ts`，否则构建失败。
    - 代码、公式、链接地址里的不算；头部的 `summary` 要算，glossary 自己的 `desc` 也按正文检查。
    - 本计划新登记的只有 `HC`、`KDA`、`MSAR`、`MFU`。
    - 正文里不要写 `AV`、`QKV`、`TPU`、`HFU`、`BF16`、`DHC`、`VWN`、`BBH`、`PTB`、`NNLM` 这类没登记的词。
  - 措辞（4a 终审）：
    - 乘一个小于 1 的数写「乘上 x」，不写「缩小 x 倍」；
    - 引用别的页面写「〈页面标题〉那一页」，引用本页写「本页「〈节名〉」一节」，不写「下一题」，也不用「一节」指别的页面；
    - 正文里的数学符号放进 `$…$`（$W_E$、$W_U$、$6ND$），代码标识符放进反引号（`count_params`、`multiple_of`）。
  - 引用的页面标题要和页面头部的 `title` 完全一致：「SDPA 与 causal mask」「norm 的位置：Post-LN、Pre-LN、Sandwich、Peri-LN」「FFN 与 GLU 变体（SwiGLU）」「Weight Tying 与 Embedding 设计」。
  - 手机上的行内代码：`global.css` 已经给正文和答案里的行内代码加了 `overflow-wrap: anywhere`，但仍然不要在正文里写很长的行内代码。`smoke.spec.ts` 在 390 宽下检查每一页有没有横向溢出（`scrollWidth - clientWidth`），不需要另写溢出测试。
  - MDX 里组件属性不能出现 `>`（例如 `=>`、`->`）。Compare 的单元格不要以 `+ ` 开头。正文里公式以外不要写 `{`、`}`。
  - 任何题目和答案都不能包含 `repeat_interleave`。
- **图：**
  - 颜色只用 `src/styles/tokens.css` 的变量。文字只用 `--text`、`--text-2`、`--accent`、`--warn-text`，都已在 `PAIRS` 里。
  - CSS 只追加到 `src/styles/viz.css` 末尾，不改已有规则。类名前缀：`rsf__`（Task 2）、`dm__`（Task 4）、`tbk__`（Task 6）、`pfx__`（Task 8）。
  - 组件单元测试用 `renderToStaticMarkup`。E2E 只用 `toHaveText` / `toContainText` / 计数 / 属性断言，不比较 HTML。
  - 每张图都要在 1280×800 和 390×844 下、亮色和暗色主题下各看一遍（Task 3、5、7、9 的「人工看一遍」）。
  - Explorable 的 E2E 先用 `hydrate(page, 'figure.viz-explorable')` 等岛水合完，再用 `getByRole('slider', { name, exact: true })` 加键盘拖动滑块。`exact: true` 是因为 SVG 和读数里常有同样的文字。
- **修改已有文件：** 每处修改都写成「原文 / 改成」两个代码块。
  - 原文在文件里恰好出现一次，可能只是一行里的一段（例如 README 的长段落）。
  - 代码块末尾的换行只是排版，不算在原文里。
  - 用编辑工具做精确替换，不要凭印象重写整段。
  - 「末尾追加（前面空一行）」是在文件末尾先加一个空行，再加代码块的内容和一个换行。
- **网址：** 线上地址是 `/llm-knowledge/<module>/<id>/`，本地 preview 的 base 是 `/`。E2E 里写相对路径（`transformer/residual-stream/`），断言链接时只比较结尾（`/\/transformer\/norm-placement\/$/`）。
- **分支与提交：** 在 `plan-4c-residual-params` 分支上工作，每个任务一个提交，提交信息逐字使用任务里给的。git 的用户名和 noreply 邮箱已经配好，不要改 git config。不要 push、不要合并，由控制方合并和部署。

---

## File Structure

| 文件 | 职责 | 任务 |
|---|---|---|
| `src/lib/content-checks.ts`（改）、`tests/unit/content-checks.test.ts`（改） | `related` 必须双向，构建时检查 | 1 |
| `src/lib/residual-stream.ts`（新） | 方框图的几何、路径长度分布 | 2 |
| `src/components/viz/ResidualStream.tsx`（新） | residual-stream 的图（静态） | 2 |
| `tests/unit/residual-stream.test.ts`、`tests/unit/residual-stream-figure.test.tsx`（新） | 纯函数和组件的单元测试 | 2 |
| `src/styles/viz.css`（末尾追加） | `rsf__`、`dm__`、`tbk__`、`pfx__` 各一节 | 2、4、6、8 |
| `src/content/topics/transformer/residual-stream.mdx`（新，Task 5、7 改 `related`） | 知识点内容 | 3、5、7 |
| `src/lib/depth-mix.ts`（新） | 深度矩阵、Sinkhorn、$\sigma_2$、几何 | 4 |
| `src/components/viz/DepthMix.tsx`（新） | hyper-connections-attnres 的 Compare 面板（静态） | 4 |
| `tests/unit/depth-mix.test.ts`、`tests/unit/depth-mix-figure.test.tsx`（新） | 纯函数和组件的单元测试 | 4 |
| `solutions/transformer/hyper_connections_attnres.py` + `test_hyper_connections_attnres.py`（新） | Sinkhorn、一层 mHC、Full AttnRes | 5 |
| `src/content/topics/transformer/hyper-connections-attnres.mdx`（新） | 知识点内容 | 5 |
| `src/lib/param-count.ts`（新） | 从模型配置数参数，6 个公开模型的配置 | 6 |
| `src/lib/tie-block.ts`、`src/components/viz/TieBlock.tsx`（新） | weight-tying 的 Compare 面板（静态） | 6 |
| `tests/unit/param-count.test.ts`、`tests/unit/tie-block.test.tsx`（新） | 单元测试 | 6 |
| `src/content/topics/transformer/weight-tying.mdx`（新，Task 9 改 `related`） | 知识点内容 | 7、9 |
| `src/lib/train-flops.ts`、`src/components/viz/ParamsFlopsExplorer.tsx`（新） | 每个 token 的训练 FLOPs、可调图 | 8 |
| `tests/unit/train-flops.test.ts`、`tests/unit/params-flops-explorer.test.tsx`（新） | 单元测试 | 8 |
| `solutions/transformer/params_flops.py` + `test_params_flops.py`（新） | `count_params`、`train_flops`、`train_days` | 9 |
| `src/content/topics/transformer/params-flops.mdx`（新） | 知识点内容 | 9 |
| `norm-placement.mdx`（改 `related`）、`attention-basics.mdx`、`attention-variants.mdx`、`glu-ffn.mdx`（改 `related`） | 反向链接 | 3、5、9 |
| `src/data/glossary.ts`（改） | `HC`、`KDA`、`MSAR`；`MFU` | 5、9 |
| `tests/e2e/residual-stream.spec.ts`、`hyper-connections-attnres.spec.ts`、`weight-tying.spec.ts`、`params-flops.spec.ts`（新） | 每个新知识点的 E2E | 3、5、7、9 |
| `README.md`（改） | 构建检查的说明、四个图组件、联动 key、现有的解法 | 1、2、4、5、6、7、8、9 |

**测试数量（用来核对每个任务的输出）：**

| 任务结束后 | Vitest | pytest | `npm run build` 的页面数 | E2E（passed / skipped） |
|---|---|---|---|---|
| 开始前（main，b4ebd9e） | 303 | 94 | 20 | 255 / 11 |
| Task 1 | 304 | 94 | 20 | 255 / 11 |
| Task 2 | 310 | 94 | 20 | 255 / 11 |
| Task 3 | 310 | 94 | 21 | 263 / 11 |
| Task 4 | 318 | 94 | 21 | 263 / 11 |
| Task 5 | 318 | 101 | 22 | 273 / 11 |
| Task 6 | 326 | 101 | 22 | 273 / 11 |
| Task 7 | 326 | 101 | 23 | 281 / 11 |
| Task 8 | 333 | 101 | 23 | 281 / 11 |
| Task 9 | 333 | 114 | 24 | 291 / 11 |

增量的来源：
- Vitest：Task 1 多 1 个（content-checks）；Task 2、4、6、8 分别加 6、8、8、7 个单元测试。
- pytest：Task 5 加 7 个，Task 9 加 13 个。
- E2E：每加一页，`samples.spec.ts` 多 2 个（desktop、mobile 各一个），再加上这一页自己的 spec，各乘 2。residual-stream 3 个、hyper-connections-attnres 4 个、weight-tying 3 个、params-flops 4 个，所以每页分别多 8、10、8、10 个。只加单元测试的任务 E2E 不变。

这张表是这样跑出来的：在 main 的 b4ebd9e 的副本上，逐个任务照本计划的文字执行，每个任务结束时都跑过全部检查。开始前的数字如果不一样，后面每一行按同样的差值调整。

---

### Task 1: 构建时检查 `related` 是否双向

**推荐模型：** cheap（改动两行，照抄；要看懂为什么现有内容都能通过）

**Files:**
- Modify: `src/lib/content-checks.ts`、`tests/unit/content-checks.test.ts`、`README.md`

**Interfaces:**
- Consumes：`checkContent({ modules, topics, today }): string[]`（`src/lib/content-checks.ts`）。`topics` 的每一项有 `id` 和 `related: string[]`；`src/pages` 构建时调用它，返回的错误非空就抛出「内容校验失败：」加上错误列表，构建失败。
- Produces：多一种错误 `topic "<A>": related topic "<B>" does not link back — add "<A>" to its related`。只在 B 存在、又不是 A 自己时检查，不存在和自引用的报错不变。之后每个任务改 `related` 时，都要在同一个任务里改两边。

- [ ] **Step 1: 写失败的单元测试**

`tests/unit/content-checks.test.ts`：

原文：

```ts
  it('rejects question ids reused across topics', () => {
```

改成：

```ts
  it('rejects related links that the other topic does not return', () => {
    const qs = (p: string) => [1, 2, 3].map((i) => makeQuestion({ id: `${p}-${i}` }));
    const a = makeTopic({ id: 'a', questions: qs('a'), related: ['b', 'c'] });
    const b = makeTopic({ id: 'b', questions: qs('b'), related: ['a'] });
    const c = makeTopic({ id: 'c', questions: qs('c'), related: [] });
    const errors = checkContent({ modules: [makeModule()], topics: [a, b, c], today });
    expect(errors).toEqual(['topic "a": related topic "c" does not link back — add "a" to its related']);
  });

  it('rejects question ids reused across topics', () => {
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/content-checks.test.ts`
Expected：`Tests  1 failed | 15 passed (16)`。失败的是新加的 `rejects related links that the other topic does not return`，因为现在 `errors` 是空的。

- [ ] **Step 3: 实现**

`src/lib/content-checks.ts`，两处修改。

（1）原文（`checkGlossary` 里也有一行一样的 `topicIds`，那一行不动，所以原文带上下一行）：

```ts
  const topicIds = new Set(topics.map((t) => t.id));
  const questionOwner = new Map<string, string>();
```

改成：

```ts
  const byId = new Map(topics.map((t) => [t.id, t]));
  const questionOwner = new Map<string, string>();
```

（2）原文：

```ts
      else if (!topicIds.has(r)) errors.push(`topic "${t.id}": related topic "${r}" does not exist`);
```

改成：

```ts
      else if (!byId.has(r)) errors.push(`topic "${t.id}": related topic "${r}" does not exist`);
      // 相关链接必须双向：A 列了 B，B 也要列 A
      else if (!byId.get(r)!.related.includes(t.id)) errors.push(`topic "${t.id}": related topic "${r}" does not link back — add "${t.id}" to its related`);
```

- [ ] **Step 4: 跑测试，确认通过**

Run: `npx vitest run tests/unit/content-checks.test.ts`
Expected：`Tests  16 passed (16)`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处改动（原文在文件里恰好出现一次），跑 `npx vitest run tests/unit/content-checks.test.ts`，看完改回去：

1. 查错了方向，在 B 的 `related` 里找 B 自己（`src/lib/content-checks.ts`）：把 `else if (!byId.get(r)!.related.includes(t.id))` 改成 `else if (!byId.get(r)!.related.includes(r))`。Expected：`1 failed | 15 passed`（新测试多报了一条 `topic "b": …`）。

恢复后再跑一次，`Tests  16 passed (16)`。

- [ ] **Step 6: 在现有内容上构建，确认单向链接会让构建失败**

Run: `npm run build`
Expected：`20 page(s) built`。现有的 20 页都是双向的（4b 的 `samples.spec.ts` 已经查过）。

再在内容上做一次改坏（`src/content/topics/transformer/norm-placement.mdx`）：把 `related: [rmsnorm-dyt, qk-norm]` 改成 `related: [rmsnorm-dyt]`，跑 `npm run build`，看完改回去。

Run: `npm run build`
Expected：构建失败，输出里有 `内容校验失败：` 和 `topic "qk-norm": related topic "norm-placement" does not link back — add "qk-norm" to its related`。

改回以后用 `git diff --stat` 确认 `norm-placement.mdx` 没有改动。

- [ ] **Step 7: README**

`README.md`，「构建时会校验」那一句：

原文：

```markdown
构建时会校验头部字段、`related` 是否存在、
```

改成：

```markdown
构建时会校验头部字段、`related` 是否存在并且双向（A 列了 B，B 也要列 A）、
```

- [ ] **Step 8: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  304 passed (304)`；pytest `94 passed`；`20 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`255 passed`、`11 skipped`（和开始前一样）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 9: 提交**

```bash
git add src/lib/content-checks.ts tests/unit/content-checks.test.ts README.md
git commit -m "test: the build rejects related links that are not two-way"
```

---
### Task 2: residual-stream 的图（`ResidualStream`）

**推荐模型：** cheap（代码完整，照抄；只需看懂测试为什么这样断言）

**Files:**
- Create: `src/lib/residual-stream.ts`、`src/components/viz/ResidualStream.tsx`
- Create: `tests/unit/residual-stream.test.ts`、`tests/unit/residual-stream-figure.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加）、`README.md`

**Interfaces:**
- Consumes：图元 `Arrow`、`Block`、`Board`（`src/components/viz/primitives/`）。`Block` 渲染 `g.viz-block.viz-tone-<tone>.<className>`，文字在 `text.viz-block__label`；`Arrow` 渲染 `g.viz-arrow`，`dashed` 时是虚线，`head={false}` 时没有箭头。
- Produces：
  - `src/lib/residual-stream.ts`：
    - 方框图：`RS`（几何）、`Sublayer`、`SUBLAYERS`（4 个子层：`Attn 1`、`FFN 1`、`Attn L`、`FFN L`）；
    - 路径分布：`PATH_N = 64`、`PATH_G = 0.5`、`pathShare(n): number[]`（$n+1$ 个数，$\binom nk/2^n$）、`pathGradShare(n, g): number[]`（归一化的 $\binom nk g^k$）、`shareIn(p, from, to)`、`peakOf(p)`；
    - 小图几何：`PH`（纵轴 0–0.12）、`phX(k, n)`、`phY(v)`（越界抛错）、`sharePath(p)`；
    - 格式化：`pct(v)`（1 位小数的百分数）。
  - `ResidualStream`（默认导出，没有 prop）：输出 `figure.rsf`，里面两个 `<Board>`。
    - 方框图：4 个 `g.rsf__sub`，每个里面有 `g.rsf__read`（箭头 + `g.rsf__ln` 方块 + 箭头）、`g.rsf__f` 方块和 `g.rsf__write`（含 ⊕ `g.rsf__add`）；logit lens 是 `g.rsf__lens`。
    - 路径小图：65 个 `rect.rsf__bar`、1 条 `path.rsf__grad`。
    - 读数在 `p.rsf__val`：`[data-v="peak"]` 32、`[data-v="mid"]` 74.0%、`[data-v="grad"]` 21、`[data-v="short"]` 95.3%。
    - 这张图没有 `data-hl`。

- [ ] **Step 1: 写失败的单元测试**

`tests/unit/residual-stream.test.ts`（新建）：

```ts
import { describe, expect, it } from 'vitest';
import { PATH_G, PATH_N, PH, pathGradShare, pathShare, peakOf, phY, RS, shareIn, sharePath, SUBLAYERS } from '../../src/lib/residual-stream';

describe('pathShare', () => {
  it('64 sublayers unroll into 2^64 paths whose lengths follow C(64, k) / 2^64', () => {
    const p = pathShare(PATH_N);
    expect(p).toHaveLength(65);
    expect(p.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
    expect(p[0]).toBe(2 ** -64);
    expect(peakOf(p)).toBe(32);
    expect(p[32]).toBeCloseTo(0.09935, 5);
    expect(shareIn(p, 28, 36)).toBeCloseTo(0.7396, 4);
  });
  it('weighting each path by g^k shifts the mass to short paths: a binomial with p = g / (1 + g)', () => {
    const q = pathGradShare(PATH_N, PATH_G);
    expect(q.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
    expect(peakOf(q)).toBe(21);
    expect(q.reduce((s, v, k) => s + k * v, 0)).toBeCloseTo(64 / 3, 10);
    expect(shareIn(q, 14, 28)).toBeCloseTo(0.9532, 4);
    // g = 1 时不加权，和路径条数的比例一样
    pathGradShare(PATH_N, 1).forEach((v, k) => expect(v).toBeCloseTo(pathShare(PATH_N)[k], 15));
  });
});

describe('geometry', () => {
  it('both distributions stay inside the plot, and the y scale rejects values above it', () => {
    for (const p of [pathShare(PATH_N), pathGradShare(PATH_N, PATH_G)]) expect(Math.max(...p)).toBeLessThan(PH.Y_MAX);
    expect(() => phY(0.13)).toThrow(/outside/);
    expect(sharePath(pathGradShare(PATH_N, PATH_G)).split(' ')).toHaveLength(65);
  });
  it('the sublayers stack without overlapping, and the logit lens fits on the left of the stream', () => {
    for (let i = 1; i < SUBLAYERS.length; i++) expect(SUBLAYERS[i].readY + RS.F_H / 2).toBeLessThan(SUBLAYERS[i - 1].writeY - RS.ADD_R);
    for (const s of SUBLAYERS) expect(s.writeY).toBeLessThan(s.readY - RS.F_H / 2);
    expect(SUBLAYERS[3].writeY - RS.ADD_R).toBeGreaterThan(RS.TOP_Y);
    expect(SUBLAYERS[0].readY + RS.F_H / 2).toBeLessThan(RS.EMB_Y);
    expect(RS.LENS_X - RS.LENS_W / 2).toBeGreaterThanOrEqual(0);
    expect(RS.F_X + RS.F_W / 2).toBeLessThanOrEqual(RS.W);
  });
});
```

`tests/unit/residual-stream-figure.test.tsx`（新建）：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import ResidualStream from '../../src/components/viz/ResidualStream';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('ResidualStream', () => {
  const out = renderToStaticMarkup(<ResidualStream />);
  it('draws four sublayers that read through a norm and write back with ⊕, plus a dashed logit lens', () => {
    expect(out).toContain('<figure class="rsf"');
    expect(count(out, /<g class="rsf__sub">/g)).toBe(4);
    expect(count(out, /<g class="rsf__read">/g)).toBe(4);
    expect(count(out, /class="viz-block viz-tone-muted rsf__ln"/g)).toBe(4);
    expect(count(out, /<g class="rsf__add">/g)).toBe(4);
    expect(out).toMatch(/>Attn 1<\/text>[\s\S]*>FFN 1<\/text>[\s\S]*>Attn L<\/text>[\s\S]*>FFN L<\/text>/);
    expect(count(out, /class="rsf__rw"/g)).toBe(2);
    expect(out).toContain('<g class="rsf__lens">');
    expect(out).toContain('>logit lens</text>');
  });
  it('plots 65 path-length bars and the weighted line, with the readings', () => {
    expect(count(out, /class="rsf__bar"/g)).toBe(65);
    expect(count(out, /class="rsf__grad"/g)).toBe(1);
    expect(out).toContain('最常见的长度 <b data-v="peak">32</b>（28–36 占 <b data-v="mid">74.0%</b>）');
    expect(out).toContain('按梯度加权后 <b data-v="grad">21</b>（14–28 占 <b data-v="short">95.3%</b>）');
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/residual-stream.test.ts tests/unit/residual-stream-figure.test.tsx`
Expected：两个文件都因为找不到 `../../src/lib/residual-stream`（和 `ResidualStream`）报错，`Test Files  2 failed (2)`。

- [ ] **Step 3: 实现数据和几何**

`src/lib/residual-stream.ts`（新建）：

```ts
/**
 * residual-stream「图示」：上面是各子层怎样读写残差流的方框图，下面是把 ∂x_L/∂x_0 = ∏(I + J_l) 展开后路径长度的分布。
 * 方框图是静态的；路径分布用二项式系数算，单元测试锁定读数。
 */

/** 方框图的几何（SVG 坐标，y 向下，输入在底部）。BX 是残差流（主路径）的 x，LN_X、F_X 是 norm 和子层方块的中心 */
export const RS = {
  W: 280,
  H: 280,
  BX: 100,
  LN_X: 150,
  LN_W: 30,
  LN_H: 14,
  F_X: 218,
  F_W: 64,
  F_H: 18,
  /** ⊕ 的半径 */
  ADD_R: 6,
  /** 嵌入方块的顶边 y、最后的 norm 方块的底边 y */
  EMB_Y: 258,
  TOP_Y: 58,
  /** 中间省略的那几层（⋮）和 logit lens 的 y */
  GAP_Y: 152,
  /** logit lens 方块的中心 x 和宽 */
  LENS_X: 32,
  LENS_W: 52,
} as const;

export interface Sublayer {
  /** 方块里的文字 */
  name: string;
  /** 读（norm 和子层方块所在）的 y；写回残差流（⊕）的 y */
  readY: number;
  writeY: number;
}

/** 画出来的 4 个子层：第 1 层和第 L 层的 attention、FFN，由下往上 */
export const SUBLAYERS: Sublayer[] = [
  { name: 'Attn 1', readY: 232, writeY: 212 },
  { name: 'FFN 1', readY: 192, writeY: 172 },
  { name: 'Attn L', readY: 130, writeY: 110 },
  { name: 'FFN L', readY: 90, writeY: 70 },
];

/** 展开的子层数：32 层（Llama 2 7B 的层数），每层 attention 和 FFN 两个子层 */
export const PATH_N = 64;
/** 示意：每经过一个子层，梯度乘上 g */
export const PATH_G = 0.5;

/** 经过 k 个子层的路径占全部 2^n 条的比例：C(n, k) / 2^n，k = 0..n（递推，不用大整数） */
export function pathShare(n: number): number[] {
  const out = [2 ** -n];
  for (let k = 0; k < n; k++) out.push((out[k] * (n - k)) / (k + 1));
  return out;
}

/** 每条长度为 k 的路径的梯度乘上 g^k 后，各长度占的比例：∝ C(n, k)·g^k，也就是参数为 g / (1 + g) 的二项分布 */
export function pathGradShare(n: number, g: number): number[] {
  const w = pathShare(n).map((p, k) => p * g ** k);
  const s = w.reduce((a, b) => a + b, 0);
  return w.map((x) => x / s);
}

/** 区间 [from, to] 里的比例之和 */
export const shareIn = (p: number[], from: number, to: number): number => p.slice(from, to + 1).reduce((a, b) => a + b, 0);

/** 比例最大的 k */
export const peakOf = (p: number[]): number => p.indexOf(Math.max(...p));

/** 路径分布小图：横轴 k = 0..n，纵轴 0..Y_MAX，画在 (X0..X1, Y1..Y0) 里 */
export const PH = { W: 280, H: 92, X0: 28, X1: 268, Y0: 72, Y1: 14, Y_MAX: 0.12 } as const;

export const phX = (k: number, n = PATH_N): number => PH.X0 + ((PH.X1 - PH.X0) * k) / n;
export const phY = (v: number): number => {
  if (!(v >= 0 && v <= PH.Y_MAX)) throw new Error(`phY: ${v} is outside [0, ${PH.Y_MAX}]`);
  return PH.Y0 - (v / PH.Y_MAX) * (PH.Y0 - PH.Y1);
};

/** 加权分布的折线：M x,y L x,y …（坐标保留 1 位小数） */
export function sharePath(p: number[]): string {
  return p.map((v, k) => `${k === 0 ? 'M' : 'L'}${phX(k, p.length - 1).toFixed(1)},${phY(v).toFixed(1)}`).join(' ');
}

/** 百分数，保留 1 位小数 */
export const pct = (v: number): string => `${(v * 100).toFixed(1)}%`;
```

- [ ] **Step 4: 实现组件**

`src/components/viz/ResidualStream.tsx`（新建）：

```tsx
import { PATH_G, PATH_N, PH, pathGradShare, pathShare, pct, peakOf, phX, phY, RS, shareIn, sharePath, SUBLAYERS } from '../../lib/residual-stream';
import { Arrow } from './primitives/Arrow';
import { Block } from './primitives/Block';
import { Board } from './primitives/Board';

/**
 * residual-stream 页「图示」（静态）：
 * 上面是残差流的读写方框图：每个子层从残差流里读（先过 norm 再进子层），把输出加回去（⊕）；虚线是 logit lens，从中间层直接读出预测。
 * 下面是把 ∂x_L/∂x_0 = ∏(I + J_l) 展开后、经过 k 个子层的路径的比例（灰色柱），以及每经过一个子层梯度乘上 g 之后的比例（主色折线，示意）。
 */
export default function ResidualStream() {
  const { BX, LN_X, LN_W, LN_H, F_X, F_W, F_H, ADD_R: r, EMB_Y, TOP_Y, GAP_Y, LENS_X, LENS_W } = RS;
  const count = pathShare(PATH_N);
  const grad = pathGradShare(PATH_N, PATH_G);
  const step = (PH.X1 - PH.X0) / PATH_N;
  return (
    <figure className="rsf" aria-label="残差流：各子层从同一条残差流里读、把输出加回去；展开后的路径长度分布">
      <Board width={RS.W} height={RS.H} label="残差流的读写：每个子层先过 norm 读残差流，输出加回残差流；logit lens 从中间层直接读出预测">
        <text className="rsf__io" x={BX} y={9} textAnchor="middle">logits</text>
        <Arrow x1={BX} y1={20} x2={BX} y2={13} />
        <Block x={BX - 22} y={20} w={44} h={14} label="W_U" className="rsf__out" />
        <Arrow x1={BX} y1={44} x2={BX} y2={34} />
        <Block x={BX - 22} y={44} w={44} h={14} label="norm" className="rsf__out" />
        {/* 残差流：从嵌入一直到最后的 norm */}
        <g className="rsf__bus">
          <Arrow x1={BX} y1={EMB_Y} x2={BX} y2={TOP_Y} tone="accent" />
        </g>
        <Block x={BX - 42} y={EMB_Y} w={84} h={16} label="token 嵌入 x₀" className="rsf__emb" />
        {SUBLAYERS.map((s, i) => (
          <g key={s.name} className="rsf__sub">
            <g className="rsf__read">
              <Arrow x1={BX} y1={s.readY} x2={LN_X - LN_W / 2} y2={s.readY} />
              <Block x={LN_X - LN_W / 2} y={s.readY - LN_H / 2} w={LN_W} h={LN_H} label="norm" className="rsf__ln" />
              <Arrow x1={LN_X + LN_W / 2} y1={s.readY} x2={F_X - F_W / 2} y2={s.readY} />
            </g>
            <Block x={F_X - F_W / 2} y={s.readY - F_H / 2} w={F_W} h={F_H} label={s.name} className="rsf__f" />
            <g className="rsf__write">
              <Arrow x1={F_X} y1={s.readY - F_H / 2} x2={F_X} y2={s.writeY} head={false} />
              <Arrow x1={F_X} y1={s.writeY} x2={BX + r} y2={s.writeY} />
              <g className="rsf__add">
                <circle cx={BX} cy={s.writeY} r={r} />
                <line x1={BX - r + 2} y1={s.writeY} x2={BX + r - 2} y2={s.writeY} />
                <line x1={BX} y1={s.writeY - r + 2} x2={BX} y2={s.writeY + r - 2} />
              </g>
            </g>
            {i === 0 && (
              <>
                <text className="rsf__rw" x={BX + 10} y={s.readY - 4}>读</text>
                <text className="rsf__rw" x={BX + 10} y={s.writeY - 4}>写</text>
              </>
            )}
          </g>
        ))}
        <text className="rsf__gap" x={F_X} y={GAP_Y + 4} textAnchor="middle">⋮</text>
        {/* logit lens：中间层的残差流直接过最后的 norm 和 W_U */}
        <g className="rsf__lens">
          <Arrow x1={BX} y1={GAP_Y} x2={LENS_X + LENS_W / 2} y2={GAP_Y} dashed />
          <Block x={LENS_X - LENS_W / 2} y={GAP_Y - 8} w={LENS_W} h={16} label="norm·W_U" dashed />
          <text className="rsf__io" x={LENS_X} y={GAP_Y - 13} textAnchor="middle">logit lens</text>
        </g>
      </Board>
      <Board width={PH.W} height={PH.H} label={`${PATH_N} 个子层展开后，经过 k 个子层的路径的比例，以及按每层乘上 ${PATH_G} 加权后的比例（示意）`}>
        <line className="rsf__axis" x1={PH.X0} y1={PH.Y0} x2={PH.X1} y2={PH.Y0} />
        {count.map((v, k) => (
          <rect key={k} className="rsf__bar" data-k={k} x={phX(k) - step * 0.35} y={phY(v)} width={step * 0.7} height={PH.Y0 - phY(v)} />
        ))}
        <path className="rsf__grad" d={sharePath(grad)} />
        <text className="rsf__tick" x={phX(0)} y={PH.Y0 + 10} textAnchor="middle">0</text>
        <text className="rsf__tick" x={phX(PATH_N / 2)} y={PH.Y0 + 10} textAnchor="middle">{PATH_N / 2}</text>
        <text className="rsf__tick" x={phX(PATH_N)} y={PH.Y0 + 10} textAnchor="middle">{PATH_N}</text>
        <text className="rsf__tick" x={phX(PATH_N * 0.75)} y={PH.Y0 + 10} textAnchor="middle">经过的子层数 k</text>
        <text className="rsf__tick" x={phX(peakOf(count)) + 8} y={phY(count[peakOf(count)]) + 4}>路径条数</text>
        <text className="rsf__own" x={phX(peakOf(grad)) - 8} y={phY(grad[peakOf(grad)]) + 10} textAnchor="end">梯度（g = {PATH_G}）</text>
      </Board>
      <p className="rsf__val mono">
        2<sup>{PATH_N}</sup> 条路径 · 最常见的长度 <b data-v="peak">{peakOf(count)}</b>（28–36 占 <b data-v="mid">{pct(shareIn(count, 28, 36))}</b>）· 按梯度加权后 <b data-v="grad">{peakOf(grad)}</b>（14–28 占 <b data-v="short">{pct(shareIn(grad, 14, 28))}</b>）
      </p>
      <p className="rsf__note">
        上图：每个子层（attention 或 FFN）先过 norm 读残差流，再把输出加回去，残差流本身不做任何计算。下图：32 层（64 个子层）的模型，把梯度的连乘 ∏(I + J_l) 展开，每一项对应一条路径（每个子层要么经过、要么走恒等路径）。灰色柱是路径条数的比例；主色线假设每经过一个子层梯度乘上 g = {PATH_G}（示意），把每条路径的梯度乘上路径条数。
      </p>
    </figure>
  );
}
```

Run: `npx vitest run tests/unit/residual-stream.test.ts tests/unit/residual-stream-figure.test.tsx`
Expected：`Tests  6 passed (6)`。

- [ ] **Step 5: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- residual-stream：残差流的读写方框图和路径长度分布（ResidualStream，静态） ---------- */
.rsf { margin: 1rem 0 1.25rem; border: 1px solid var(--border); border-radius: var(--radius); padding: 12px 14px; background: var(--surface); }
.rsf .viz-board { padding: 6px; }
.rsf .viz-svg { max-width: 340px; margin-inline: auto; }
.rsf .viz-board + .viz-board { margin-top: 8px; }
.viz-svg .rsf__io, .viz-svg .rsf__tick { font-size: 9px; fill: var(--text-2); }
.viz-svg .rsf__emb .viz-block__label, .viz-svg .rsf__ln .viz-block__label, .viz-svg .rsf__out .viz-block__label, .viz-svg .rsf__lens .viz-block__label { font-size: 9px; }
.viz-svg .rsf__f .viz-block__label { font-size: 10px; }
.rsf__bus .viz-arrow__line { stroke-width: 3; stroke-opacity: 0.85; }
.rsf__add circle { fill: var(--surface); stroke: var(--accent); stroke-width: 1.4; }
.rsf__add line { stroke: var(--accent); stroke-width: 1.4; }
.viz-svg .rsf__gap { font-size: 12px; fill: var(--text-2); }
.viz-svg .rsf__rw { font-size: 10px; fill: var(--text-2); }
.rsf__axis { stroke: var(--border); stroke-width: 1; }
.rsf__bar { fill: var(--viz-muted); fill-opacity: 0.7; }
.rsf__grad { fill: none; stroke: var(--accent); stroke-width: 1.6; stroke-linejoin: round; }
.viz-svg .rsf__own { font-size: 9px; font-weight: 600; fill: var(--accent); }
.rsf__val { margin: 8px 0 0; font-size: 0.75rem; text-align: center; line-height: 1.6; }
.rsf__val b { color: var(--accent); }
.rsf__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

- [ ] **Step 6: 确认测试抓得住典型的错误**

每次只做一处改动（原文在文件里恰好出现一次），跑 `npx vitest run tests/unit/residual-stream.test.ts tests/unit/residual-stream-figure.test.tsx`，看完改回去（文件还没提交，不能用 `git checkout` 恢复）：

1. 加权后忘了归一化（`src/lib/residual-stream.ts`）：把 `  return w.map((x) => x / s);` 改成 `  return w;`。Expected：`2 failed | 4 passed`（`weighting each path by g^k …` 和组件的读数测试）。
2. 权重乘反了方向，长路径的梯度反而大（`src/lib/residual-stream.ts`）：把 `const w = pathShare(n).map((p, k) => p * g ** k);` 改成 `const w = pathShare(n).map((p, k) => p * g ** (n - k));`。Expected：`2 failed | 4 passed`（同上两个）。

恢复后再跑一次，`Tests  6 passed (6)`。

- [ ] **Step 7: README**

`README.md`，「各知识点的图」那一组，在 `FfnBlock` 之后加一条：

原文：

```markdown
  - 主色方块（`tone="accent"` 的 `Block`）上的文字由
```

改成：

```markdown
  - `ResidualStream`（residual-stream 的图，静态，直接写在 MDX 里）：`<ResidualStream />`，上面是各子层读写残差流的方框图（norm、⊕ 和 logit lens），下面是 64 个子层展开后路径长度的分布，数据和几何在 `src/lib/residual-stream.ts`。
  - 主色方块（`tone="accent"` 的 `Block`）上的文字由
```

- [ ] **Step 8: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  310 passed (310)`；pytest `94 passed`；`20 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`255 passed`、`11 skipped`（组件还没有页面用到，E2E 不变）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 9: 提交**

```bash
git add src/lib/residual-stream.ts src/components/viz/ResidualStream.tsx tests/unit/residual-stream.test.ts tests/unit/residual-stream-figure.test.tsx src/styles/viz.css README.md
git commit -m "feat: residual-stream figure"
```

---
### Task 3: residual-stream 知识点（图 + E2E）

**推荐模型：** cheap（内容完整，照抄）

**Files:**
- Create: `tests/e2e/residual-stream.spec.ts`
- Create: `src/content/topics/transformer/residual-stream.mdx`
- Modify: `src/content/topics/transformer/norm-placement.mdx`（`related`）

**Interfaces:**
- Consumes：Task 2 的 `ResidualStream`（`@/components/viz/ResidualStream`）。
- Produces：
  - 页面 `/transformer/residual-stream/`，章节是 直觉 / 图示 / 推导，没有手撕。
  - 4 道题：`resid-read-write`（概念）、`resid-paths`（计算）、`resid-redundancy`（开放）、`resid-value-residual`（概念）。没有对比题。
  - 论文 11 篇（10 篇 arXiv，1 篇是 Elhage et al. 的网页）。
  - `related: [norm-placement]`。Task 5 改成 `[norm-placement, hyper-connections-attnres]`，Task 7 再加 weight-tying。
  - norm-placement 的 `related` 变成 `[rmsnorm-dyt, qk-norm, residual-stream]`。

- [ ] **Step 1: 写失败的 E2E**

`tests/e2e/residual-stream.spec.ts`（新建）：

```ts
import { expect, test } from '@playwright/test';
import { expectFiguresFit } from './viz-helpers';

const URL = 'transformer/residual-stream/';

test('the figure: four sublayers read the stream through a norm and add back, a logit lens, and the unrolled path lengths', async ({ page }) => {
  await page.goto(URL);
  const fig = page.locator('figure.rsf');
  await expect(fig.locator('.rsf__sub')).toHaveCount(4);
  await expect(fig.locator('.rsf__ln')).toHaveCount(4);
  await expect(fig.locator('.rsf__add')).toHaveCount(4);
  await expect(fig.locator('.rsf__f .viz-block__label')).toHaveText(['Attn 1', 'FFN 1', 'Attn L', 'FFN L']);
  await expect(fig.locator('.rsf__lens')).toContainText('logit lens');
  await expect(fig.locator('.rsf__bar')).toHaveCount(65);
  await expect(fig.locator('[data-v="peak"]')).toHaveText('32');
  await expect(fig.locator('[data-v="mid"]')).toHaveText('74.0%');
  await expect(fig.locator('[data-v="grad"]')).toHaveText('21');
  await expect(fig.locator('[data-v="short"]')).toHaveText('95.3%');
  // 这一页的图不是对比图，没有对比题
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(0);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(0);
});

test('LN points to the norm placement page', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('#gl-ln .gl-pop__link')).toHaveAttribute('href', /\/transformer\/norm-placement\/$/);
});

test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});
```

- [ ] **Step 2: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/residual-stream.spec.ts`
Expected：`20 page(s) built`；页面还不存在，`6 failed`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 3: 写页面**

`src/content/topics/transformer/residual-stream.mdx`（新建）：

```mdx
---
title: 残差流视角
module: transformer
order: 8
summary: 把残差流看成各层读写的共享通道：每个子层经过 norm 和投影把它读出来，再把结果加回去。残差流是线性可加的，所以能把最终的 logits 拆成各层的贡献；展开以后是很多条长短不一的路径，很多深层删掉影响也不大；value residual 让深层直接复用浅层的 value
keyPoints:
  - 读写视角（Elhage et al. 2021）：Pre-LN 下 $x_{l+1} = x_l + f_l(\mathrm{LN}(x_l))$，展开就是 $x_L = x_0 + \sum_l f_l$。残差流自己不做计算，各子层用线性投影从里面读，再把输出加回去；写进去的信息一直留着，除非后面的层主动把它删掉
  - 线性可加带来的工具：logit lens 把中间层的残差流直接过最后的 norm 和 $W_U$，看模型在这一层打算预测什么；tuned lens（2303.08112）给每层训一个仿射探针，比 logit lens 可靠。把最后那个 norm 的缩放当常数，最终 logits 就是各子层输出分别乘上 $W_U$ 之和（直接归因）
  - 恒等路径：$\partial x_L/\partial x_0 = \prod_l (I + J_l)$，64 个子层展开成 $2^{64}$ 条路径，总有一条是单位矩阵。Veit et al.（1605.06431）发现 110 层的 ResNet 里大部分梯度来自只有 10–34 层深的路径
  - 层冗余：2403.17887 在一些开源模型上删掉多达一半的层、再用 QLoRA 少量微调修复，问答基准下降很小；2602.05970 认为多数层功能相似、靠集成平均降低误差，loss 与深度成反比
  - value residual：ResFormer（2410.17897）在 attention 之前把第一层的 value 混进当前层的 value；Depth-Attention（2606.05014）在同一位置对之前各层做 attention、混入它们的 value，不增加推理状态；BoV（2606.02780）让最后三分之一的层直接按 token 查表取 value
stats:
  - { value: "2⁶⁴", label: "32 层（64 个子层）的 Pre-LN 模型，把梯度的连乘展开后的路径数" }
  - { value: "一半", label: "2403.17887 在一些开源模型上删掉、再少量微调后问答基准下降很小的层数（最多）" }
  - { value: "16.11%", label: "ResFormer 达到同样验证 loss 少用的参数（另外少用 20.3% 的训练数据）" }
questions:
  - id: resid-read-write
    type: 概念
    q: 什么是残差流？各层怎样「读」和「写」它？为什么说它是线性可加的，这能用来做什么？
    a: |
      **定义。** Pre-LN 的每个子层（attention 或 FFN）是 $x_{l+1} = x_l + f_l(\mathrm{LN}(x_l))$。把递推展开：

      $$x_L = x_0 + \sum_{l=0}^{L-1} f_l\big(\mathrm{LN}(x_l)\big)$$

      $x_0$ 是 token 嵌入。Elhage et al.（2021，*A Mathematical Framework for Transformer Circuits*）把这条贯穿所有层的向量叫残差流：它就是嵌入加上之前所有子层的输出，自己不做任何计算，各层通过它通信。

      **读和写。** 每个子层开头用线性投影从残差流里读（$W_Q$、$W_K$、$W_V$，FFN 的升维矩阵）；LN 除了一个标量缩放，是一个固定的仿射变换，可以并进这个投影。子层结尾再用线性投影写回去（$W_O$、FFN 的降维矩阵），写就是相加。由此有几个推论：
      - 没有特权基：把残差流整体旋转，同时旋转所有读写它的矩阵，模型的行为不变；
      - 子空间：残差流有几千维，一个 head 只在 64 或 128 维里工作，不同的层可以把信息放进不同的子空间，互不干扰；
      - 写进去的信息会一直留着，除非后面有层读出它、再写入相反的量把它删掉。Elhage et al. 看到一些 MLP 神经元和 head 像在做这种「内存管理」；
      - 带宽紧张：一层 FFN 的神经元通常是残差流维度的 4 倍，所有层都挤在同一条 $d$ 维通道里通信。

      **线性可加的用处。**
      - logit lens：把第 $l$ 层的残差流直接过最后的 norm 和 $W_U$，看模型在这一层打算预测什么；越往后，读出的分布越接近最终输出。它常常不稳定。tuned lens（2303.08112）给每个 block 训一个仿射探针再读，在 20B 以内的模型上更准、偏差更小。
      - 直接归因：$\mathrm{logits} = \mathrm{LN}(x_L)\,W_U$。把最后那个 norm 的缩放当作常数，logits 就拆成 $x_0$ 和每个子层输出各自乘上 $W_U$ 的贡献之和，可以直接看是哪个 head、哪层 FFN 把某个 token 的 logit 推高了。

      追问：attention 层的输出是所有 head 拼起来再乘 $W_O$，为什么也能说每个 head 各自写残差流？把 $W_O$ 按行切成每个 head 一块：$\mathrm{concat}(o_1, \dots, o_H)\,W_O = \sum_h o_h W_O^{(h)}$。拼接再乘只是为了算得快，数学上等价于每个 head 用自己那块 $W_O^{(h)}$ 独立地把结果加进残差流。
  - id: resid-paths
    type: 计算
    q: 残差连接为什么能让梯度传回去？一个 32 层（64 个子层）的 Pre-LN 模型，把 $\partial x_L/\partial x_0$ 展开有多少项，经过 $k$ 个子层的有多少项？如果每经过一个子层梯度乘上 $g = 0.5$，梯度主要来自多长的路径？
    a: |
      **展开。** 每个子层的雅可比是 $I + J_l$，$J_l$ 是分支（norm 加子层）的雅可比。所以

      $$\frac{\partial x_L}{\partial x_0} = \prod_{l} (I + J_l) = I + \sum_l J_l + \sum_{l < m} J_m J_l + \cdots$$

      乘积按层的顺序排，后面的层在左边。每一项对应一条路径：每个子层要么经过（乘 $J_l$），要么走恒等路径（乘 $I$）。不管 $J_l$ 多小，总有一项是 $I$，梯度可以原样传回 $x_0$。

      **数一数。** 64 个子层，每个两种选择，共 $2^{64} \approx 1.8\times10^{19}$ 项；恰好经过 $k$ 个子层的有 $\binom{64}{k}$ 项。路径长度服从 $n = 64$、$p = 1/2$ 的二项分布：均值 32，标准差 4，长度在 28 到 36 之间的占 74.0%（本页「图示」一节的灰色柱）。

      **加权。** 假设每经过一个子层，梯度的大小乘上 $g$（$g = 0.5$ 只是示意），长度为 $k$ 的路径一共贡献 $\binom{64}{k}g^k$。归一化以后是 $p = g/(1+g) = 1/3$ 的二项分布：均值 $64/3 \approx 21.3$，最常见的长度是 21，14 到 28 之间占 95.3%（图里的主色线）。路径的条数集中在中等长度，梯度却集中在更短的路径上。

      **实测。** Veit et al.（1605.06431）在 ResNet 上把残差网络改写成路径的集合：损伤实验显示这些路径像集成一样，彼此依赖不强；训练时只有短路径在起作用，更长的路径几乎不贡献梯度，110 层的网络里大部分梯度来自只有 10–34 层深的路径。Transformer 的残差结构和它一样，这个视角常被用来解释层冗余（本页「面试追问」一节里删层的那道题）。

      追问：恒等路径保证了梯度不消失，Pre-LN 还有什么问题？每个子层的输出都以权重 1 累加，残差流的范数随深度增长，后面的层被稀释。「norm 的位置：Post-LN、Pre-LN、Sandwich、Peri-LN」那一页算过：64 个 RMS 为 1 的子层之后，残差流的 RMS 是 $\sqrt{65} \approx 8.06$，最后一个子层加的量只占 12.5%，它的雅可比那一项也只有第 1 个子层的约 1/8。AttnRes（2603.15031）就是从这里出发，把固定的权重 1 换成沿深度的 softmax。
  - id: resid-redundancy
    type: 开放
    q: 为什么删掉很多深层，模型的效果下降不大？这说明了什么？继续加深还值得吗？
    a: |
      **现象。**
      - 2403.17887：按层间的相似度找出最该删的一段连续的层，删掉之后用 QLoRA 少量微调「修复」。在一些开源模型上，删掉多达一半的层，常见问答基准的下降都很小。作者的解释是二选一：要么现在的预训练没有用好深层的参数，要么知识主要存在浅层。
      - 2502.05795（curse of depth）：在 Llama、Mistral、DeepSeek、Qwen 上都看到近一半的层没有起到应有的作用，归因于 Pre-LN：输出方差随深度增长，深层子层的雅可比接近单位矩阵。

      **一种解释。** 2602.05970 分析了 LLM 和玩具残差网络，发现 loss 与深度成反比。作者认为这多半是因为功能相似的层通过集成平均降低误差，而不是逐层组合出新的计算，也不是在离散化一个光滑的动力学。这种用法效率低但稳健，可能来自残差网络的结构偏置；要更高效地用上深度，也许需要新的结构。

      **和残差流的关系。**
      - Pre-LN 下每层只往残差流里加一个相对越来越小的量，相邻层的输入几乎一样，删掉一层，后面的层看到的输入变化不大；
      - 从路径的角度看，删掉一层只去掉了经过它的那一半路径，其余路径照常工作（本页「推导」一节）。

      **继续加深还值得吗？** 取决于残差怎么连。DepthBench（2609.32534）固定模型大小和训练配方，把宽深比 $d_{\text{model}}/n_{\text{layer}}$ 从浅而宽扫到深而窄，比较了 10 种结构：标准 Pre-LN 和多数基于 norm、缩放的变体，越深越窄时收益很小、甚至变差；Hyper-Connections 和 Full AttnRes 在极深的形状下仍然持续变好，而且多出来的层确实被用上了。作者的结论是：深度能不能成为一条有意义的 scaling 轴，取决于残差连接的设计。

      追问：删层实验的结论能推广到所有任务吗？2403.17887 看的是常见的问答基准；在别的任务（比如需要多步推理的任务）上是否同样不敏感，这个实验没有回答。
  - id: resid-value-residual
    type: 概念
    q: 什么是 value residual？ResFormer、Depth-Attention、BoV 各做了什么，和普通的残差连接有什么不同？
    a: |
      **动机。** ResFormer（2410.17897）的出发点是：普通的 hidden state 残差往往不能把初始的 token 级信息很好地带到深层。

      **ResFormer。** 在 hidden state 残差之外，再在 value 上加一条残差：第 $n$ 层在做 attention 之前，把第一层的 value 混进来，

      $$V_n' = \lambda_{n,1}V_1 + \lambda_{n,2}V_n$$

      两部分共用第 $n$ 层的 attention 矩阵。$\lambda$ 可以是常数，也可以学；两者都取 0.5 的版本叫 Identity-ResFormer。同样的验证 loss，ResFormer 少用 16.11% 的参数、20.3% 的训练数据，显存和计算量相近。8 层模型上的消融显示：只有来自第一层 value 的残差有明显收益，最后几层最需要它。变体 SVFormer 让所有层共用第一层的 value，KV cache 差不多减半，效果只略差。

      **Depth-Attention（2606.05014）。** 在 attention 模块里先沿深度做一次选择：同一个 token 位置上，query 对之前各层的 key 做 attention，把那些层的 value 混进来，然后再做序列方向的 attention。它复用标准的 Q、K、V 投影和 KV cache 的槽位，不加参数，推理时也不增加 KV cache 以外的常驻状态。在 1.5B 和 3B 的 Qwen3 式模型上，下游最多高 2.3 分，额外的 FLOPs 不到 0.01%。

      **BoV（2606.02780）。** 更进一步：作者发现深层只要学一个与上下文无关的、按 token 的 value 向量，效果就明显变好，再加回依赖上下文的部分收益很小。于是最后三分之一的层直接按 token 查表取 value。这张表是稀疏参数，不用重算，也不用缓存。135M 和 780M 的模型上验证 loss 更低；780M 时 21 个基准的平均分和之前最好的方法持平，计算和显存更少。

      **和普通残差的区别。** 普通残差在 hidden state 上累加，深层读到的是之前所有输出的和，浅层的 token 信息已经被稀释；value residual 走 attention 内部的 value 通道，让深层直接拿到第一层（或者与上下文无关）的 token 信息。

      追问：它和 AttnRes 是什么关系？都是跨层复用前面的结果，作用的地方不同：AttnRes 在 hidden state 上沿深度做 softmax，决定每层的输入；value residual 和 Depth-Attention 只改 attention 用到的 value。
related: [norm-placement]
papers:
  - { title: "Residual Networks Behave Like Ensembles of Relatively Shallow Networks", arxiv: "1605.06431", year: 2016 }
  - { title: "A Mathematical Framework for Transformer Circuits", url: "https://transformer-circuits.pub/2021/framework/index.html", year: 2021 }
  - { title: "Eliciting Latent Predictions from Transformers with the Tuned Lens", arxiv: "2303.08112", year: 2023 }
  - { title: "The Unreasonable Ineffectiveness of the Deeper Layers", arxiv: "2403.17887", year: 2024 }
  - { title: "Value Residual Learning", arxiv: "2410.17897", year: 2024 }
  - { title: "The Curse of Depth in Large Language Models", arxiv: "2502.05795", year: 2025 }
  - { title: "Inverse Depth Scaling From Most Layers Being Similar", arxiv: "2602.05970", year: 2026 }
  - { title: "Attention Residuals", arxiv: "2603.15031", year: 2026 }
  - { title: "Do Value Vectors in Deep Layers Need Context from the Residual Stream?", arxiv: "2606.02780", year: 2026 }
  - { title: "Depth-Attention: Cross-Layer Value Mixing for Language Models", arxiv: "2606.05014", year: 2026 }
  - { title: "DepthBench: Measuring How Residual Connections Enable More Computational Depth", arxiv: "2609.32534", year: 2026 }
reviewed: false
updated: 2026-12-15
---
import ResidualStream from '@/components/viz/ResidualStream';

## 直觉

把 Transformer 想成一块共享的白板：token 嵌入先写在白板上，之后每个子层（attention 或 FFN）走过来，读一读白板（先过 norm，再做投影），算点东西，把结果加到白板上，然后走开。白板本身不做任何计算，所有层都通过它交流。

这块白板就是残差流。因为写就是相加，最后的结果是所有人写的东西之和：可以在任何时候拿起白板读出当时的预测（logit lens），也可以把最终的 logits 按「谁写的」拆开。

相加还意味着每一层都可以被绕过：梯度沿着「什么都不做」的那条路直接回到底层。代价是，层数一多，每层加的那一笔在总和里越来越不显眼。

<mark>残差流是各层共享的、线性可加的通道：每层读它、往里加东西，自己不做计算。</mark>

## 图示

<ResidualStream />

## 推导

**展开。** Pre-LN 的一个子层是 $x_{l+1} = x_l + f_l(\mathrm{LN}(x_l))$，所以

$$x_L = x_0 + \sum_{l=0}^{L-1} f_l\big(\mathrm{LN}(x_l)\big), \qquad \mathrm{logits} = \mathrm{LN}(x_L)\,W_U$$

**直接归因。** 以 RMSNorm 为例，最后那个 norm 是 $\gamma\odot x/r$，$r = \mathrm{RMS}(x_L)$。把这个 token 的 $r$ 当作常数，它就是线性的：

$$\mathrm{logits} = \frac{1}{r}\Big[\gamma\odot x_0 + \sum_l \gamma\odot f_l\Big]W_U$$

方括号里每一项单独乘上 $W_U$，就是嵌入和每个子层对 logits 的直接贡献。经过后面层的间接影响不在这一项里。

**梯度的路径。** 每个子层的雅可比是 $I + J_l$，于是

$$\frac{\partial x_L}{\partial x_0} = \prod_l (I + J_l) = \sum_{S} \prod_{l\in S} J_l$$

$S$ 取遍所有子层的子集（乘积按层的顺序排）。$S = \varnothing$ 那一项就是 $I$：不管分支的雅可比多小，梯度都能原样回到底层。$n$ 个子层一共 $2^n$ 项，经过 $k$ 个子层的有 $\binom{n}{k}$ 项。

**删层。** 在路径的视角下（忽略删层之后其他子层的输入跟着变），删掉第 $m$ 个子层，就是去掉所有 $m\in S$ 的项，正好一半；另一半路径不受影响。Pre-LN 下后面的层每层只加一个相对很小的量，所以很多深层删掉以后，模型还能工作。
```

- [ ] **Step 4: 把 residual-stream 加进 norm-placement 的 `related`**

`src/content/topics/transformer/norm-placement.mdx`：

原文：

```mdx
related: [rmsnorm-dyt, qk-norm]
```

改成：

```mdx
related: [rmsnorm-dyt, qk-norm, residual-stream]
```

- [ ] **Step 5: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/residual-stream.spec.ts`
Expected：`21 page(s) built`；`6 passed`。

- [ ] **Step 6: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  310 passed (310)`；pytest `94 passed`；`21 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`263 passed`、`11 skipped`（samples 多了 `transformer/residual-stream: …` 两个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 7: 人工看一遍**

`npm run preview`，打开 `http://localhost:4399/transformer/residual-stream/`：
- 1280 宽：
  - 方框图里残差流是一根主色的竖线；
  - 4 个子层由下往上依次是 `Attn 1`、`FFN 1`、`Attn L`、`FFN L`，每个都是「箭头 → norm → 箭头 → 子层方块」，再由子层方块往上、往左回到 ⊕；
  - 第一个子层旁边有「读」「写」两个字；
  - 中间的 ⋮ 不压在线上，logit lens 的虚线方块和文字都在框内。
- 路径小图：灰色柱的峰在 32，主色折线的峰在 21，「路径条数」「梯度（g = 0.5）」两段文字不压在柱子或线上；读数一行在 390 宽时可以换行，但不出框。
- 390 宽：两块图都缩放到屏幕宽度，没有横向滚动。
- 亮色和暗色：灰色柱和主色线分得清；读数里的 32、74.0%、21、95.3% 是主色文字。
- 推导里的 $\prod_l (I + J_l)$ 和直接归因的公式在 390 宽时在自己的框里横向滚动，页面本身不横向滚动。
- `LN` 第一次出现时有虚下划线，弹框指向 norm-placement 页；页面底部「相关知识点」有 norm-placement，norm-placement 页底部也链回本页。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 8: 提交**

```bash
git add tests/e2e/residual-stream.spec.ts src/content/topics/transformer/residual-stream.mdx src/content/topics/transformer/norm-placement.mdx
git commit -m "feat: residual-stream topic"
```

---

### Task 4: hyper-connections-attnres 的图（`DepthMix`）

**推荐模型：** cheap（代码完整，照抄；要看懂 Sinkhorn 和 $\sigma_2$ 的测试在断言什么）

**Files:**
- Create: `src/lib/depth-mix.ts`、`src/components/viz/DepthMix.tsx`
- Create: `tests/unit/depth-mix.test.ts`、`tests/unit/depth-mix-figure.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加）、`README.md`

**Interfaces:**
- Consumes：
  - 4a 的 `causalSoftmax(logits: number[][], scale = 1): AttnRow[]` 和 `type AttnRow = (number | null)[]`（`src/lib/attention.ts`）。
  - `Heatmap`（`src/components/viz/primitives/Heatmap.tsx`，具名导出）：`values`（0–1，`null` 是虚线格）、`x`、`y`、`cell`、`gap`、`hl?`、`rowLabels?`、`colLabels?`。它输出 `rect.viz-heat__cell`，`null` 的格子另有 `viz-heat__cell--masked`，标签是 `text.viz-heat__label`。
  - `Board`：`framed={false}` 时不画外框。
- Produces：
  - `src/lib/depth-mix.ts`：
    - 类型和名字：`type MixKind = 'residual' | 'mhc' | 'attnres'`、`MIX_NAME`（`标准残差`、`mHC`、`AttnRes`）、`DEPTH_L = 6`；
    - 深度矩阵：`residualMatrix(n)`、`attnResLogits(n)`、`attnResMatrix(n)`、`rowSum(row)`；
    - mHC：`MHC_LOGITS`（4×4）、`sinkhorn(logits, iters = 20)`、`matMul`、`matPow`、`colSums`、`sigma2(m, iters = 200)`、`MHC_POW = 6`、`mhcMatrix()`、`mhcProduct()`；
    - 几何和格式化：`DM`、`fmt2`。
  - `DepthMix`（默认导出）：`<DepthMix kind="residual|mhc|attnres" />`，输出 `div.dm[data-dm=<kind>]`。
    - 标准残差：36 格（21 个实格、15 个虚线格），没有 `data-hl`，读数 `[data-v="rows"]` 是 `1 2 3 4 5 6`。
    - AttnRes：同样的 36 格，21 个实格带 `data-hl="depth"`，读数 `[data-v="rows"]` 是 `都是 1`。
    - mHC：两个 4×4（32 格），都带 `data-hl="ds"`；读数 `[data-v="sums"]` 是 `都是 1`，`[data-v="s1"]` 是 `0.80`，`[data-v="s6"]` 是 `0.26`。
    - CSS 前缀 `dm__`。

- [ ] **Step 1: 写失败的单元测试**

`tests/unit/depth-mix.test.ts`（新建）：

```ts
import { describe, expect, it } from 'vitest';
import { attnResMatrix, colSums, MHC_LOGITS, matPow, mhcMatrix, mhcProduct, residualMatrix, rowSum, sigma2, sinkhorn } from '../../src/lib/depth-mix';

describe('depth matrices', () => {
  it('standard residual: every earlier output enters with weight 1, so row l sums to l', () => {
    const m = residualMatrix();
    expect(m.map(rowSum)).toEqual([1, 2, 3, 4, 5, 6]);
    expect(m[2]).toEqual([1, 1, 1, null, null, null]);
  });
  it('AttnRes: a softmax over the earlier outputs, so every row sums to 1', () => {
    const m = attnResMatrix();
    for (const row of m) expect(rowSum(row)).toBeCloseTo(1, 12);
    expect(m[0]).toEqual([1, null, null, null, null, null]);
    expect(m[5].map((v) => Number(v!.toFixed(3)))).toEqual([0.226, 0.068, 0.068, 0.068, 0.068, 0.502]);
  });
});

describe('sinkhorn', () => {
  it('20 rounds (columns, then rows) give a positive matrix whose rows sum to 1 and columns to 1 within 1e-5', () => {
    const h = mhcMatrix();
    for (const row of h) {
      expect(rowSum(row)).toBeCloseTo(1, 12);
      for (const v of row) expect(v).toBeGreaterThan(0);
    }
    for (const c of colSums(h)) expect(Math.abs(c - 1)).toBeLessThan(1e-5);
    expect(h.map((row, i) => Number(row[i].toFixed(3)))).toEqual([0.835, 0.808, 0.844, 0.839]);
    // logits 整体加一个常数，结果不变
    const shifted = sinkhorn(MHC_LOGITS.map((row) => row.map((v) => v + 5)));
    shifted.forEach((row, i) => row.forEach((v, j) => expect(v).toBeCloseTo(h[i][j], 12)));
  });
  it('a product of doubly stochastic matrices stays doubly stochastic, and its σ₂ shrinks', () => {
    const p = mhcProduct();
    for (const row of p) expect(rowSum(row)).toBeCloseTo(1, 4);
    for (const c of colSums(p)) expect(c).toBeCloseTo(1, 4);
    expect(sigma2(mhcMatrix())).toBeCloseTo(0.801, 3);
    expect(sigma2(p)).toBeCloseTo(0.264, 3);
  });
  it('σ₂ is 1 for a permutation (no mixing) and 0 for the uniform matrix (full mixing)', () => {
    const perm = [
      [0, 1, 0, 0],
      [0, 0, 1, 0],
      [1, 0, 0, 0],
      [0, 0, 0, 1],
    ];
    expect(sigma2(perm)).toBeCloseTo(1, 9);
    expect(sigma2(perm.map((row) => row.map(() => 0.25)))).toBeCloseTo(0, 9);
    expect(matPow(perm, 3)).toEqual([
      [1, 0, 0, 0],
      [0, 1, 0, 0],
      [0, 0, 1, 0],
      [0, 0, 0, 1],
    ]);
  });
});
```

`tests/unit/depth-mix-figure.test.tsx`（新建）：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import DepthMix from '../../src/components/viz/DepthMix';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('DepthMix', () => {
  it('standard residual: 21 cells of weight 1, 15 future layers masked, rows sum to 1…6, no link key', () => {
    const out = renderToStaticMarkup(<DepthMix kind="residual" />);
    expect(out).toContain('<div class="dm" data-dm="residual">');
    expect(count(out, /data-w="1"/g)).toBe(21);
    expect(count(out, /viz-heat__cell--masked/g)).toBe(15);
    expect(out).not.toContain('data-hl=');
    expect(out).toContain('每行之和 <b data-v="rows">1 2 3 4 5 6</b>');
  });
  it('mHC: two 4×4 mixing matrices linked to the Sinkhorn lines, doubly stochastic, σ₂ 0.80 → 0.26', () => {
    const out = renderToStaticMarkup(<DepthMix kind="mhc" />);
    expect(count(out, /class="viz-heat__cell" data-i/g)).toBe(32);
    expect(count(out, /data-hl="ds"/g)).toBe(32);
    expect(out).toContain('>一层的 H_res</text>');
    expect(out).toContain('行和、列和 <b data-v="sums">都是 1</b> · σ₂ <b data-v="s1">0.80</b> → 连乘后 <b data-v="s6">0.26</b>');
  });
  it('AttnRes: 21 softmax weights linked to the softmax line, every row sums to 1', () => {
    const out = renderToStaticMarkup(<DepthMix kind="attnres" />);
    expect(count(out, /data-hl="depth"/g)).toBe(21);
    expect(count(out, /viz-heat__cell--masked/g)).toBe(15);
    expect(out).toContain('每行之和 <b data-v="rows">都是 1</b>');
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/depth-mix.test.ts tests/unit/depth-mix-figure.test.tsx`
Expected：两个文件都因为找不到 `../../src/lib/depth-mix`（和 `DepthMix`）报错，`Test Files  2 failed (2)`。

- [ ] **Step 3: 实现数据和几何**

`src/lib/depth-mix.ts`（新建）：

```ts
/**
 * hyper-connections-attnres「图示」：三种残差连接的混合权重。
 * 标准残差和 AttnRes 画「第 l 层的输入里，第 i 个来源（0 是 token 嵌入，i ≥ 1 是第 i 层的输出）占多少」的深度矩阵；
 * mHC 画 n = 4 条残差流之间的混合矩阵 H_res（一层的，以及同一个矩阵连乘 6 次）。数字都是玩具设定，单元测试锁定。
 */
import { causalSoftmax, type AttnRow } from './attention';

export type MixKind = 'residual' | 'mhc' | 'attnres';

export const MIX_NAME: Record<MixKind, string> = { residual: '标准残差', mhc: 'mHC', attnres: 'AttnRes' };

/** 深度矩阵画 6 层：第 l 层（l = 1..6）能读的来源是 i = 0..l−1 */
export const DEPTH_L = 6;

/** 标准残差：每个来源的权重都是 1（第 r 行是第 r + 1 层，前 r + 1 格是 1，其余是还不存在的层） */
export function residualMatrix(n = DEPTH_L): AttnRow[] {
  return Array.from({ length: n }, (_, r) => Array.from({ length: n }, (_, j) => (j <= r ? 1 : null)));
}

/** AttnRes 的玩具 logits：嵌入（i = 0）加 1.2，最近一层（i = l − 1）加 2，其余为 0 */
export function attnResLogits(n = DEPTH_L): number[][] {
  return Array.from({ length: n }, (_, r) => Array.from({ length: n }, (_, j) => (j === r ? 2 : 0) + (j === 0 ? 1.2 : 0)));
}

/** AttnRes：每层的伪 query 对之前各层做 softmax（causalSoftmax 的第 r 行只用前 r + 1 个数） */
export const attnResMatrix = (n = DEPTH_L): AttnRow[] => causalSoftmax(attnResLogits(n));

/** 一行里非 null 的数之和 */
export const rowSum = (row: AttnRow): number => row.reduce<number>((s, v) => s + (v ?? 0), 0);

/** mHC 的玩具 logits（4 条流）：对角线约为 3，混合矩阵接近单位矩阵 */
export const MHC_LOGITS: number[][] = [
  [3.0, 0.6, 0.1, 0.0],
  [0.3, 2.8, 0.4, 0.2],
  [0.0, 0.5, 3.2, 0.3],
  [0.4, 0.1, 0.2, 2.9],
];

/** Sinkhorn-Knopp：先取 exp 变成正数，再交替做列归一化、行归一化（mHC 的写法，每轮先列后行，最后一步是行） */
export function sinkhorn(logits: number[][], iters = 20): number[][] {
  let m = logits.map((row) => row.map(Math.exp));
  for (let t = 0; t < iters; t++) {
    const col = m[0].map((_, j) => m.reduce((s, row) => s + row[j], 0));
    m = m.map((row) => row.map((v, j) => v / col[j]));
    m = m.map((row) => {
      const s = row.reduce((a, b) => a + b, 0);
      return row.map((v) => v / s);
    });
  }
  return m;
}

export function matMul(a: number[][], b: number[][]): number[][] {
  return a.map((row) => b[0].map((_, j) => row.reduce((s, v, k) => s + v * b[k][j], 0)));
}

export function matPow(a: number[][], p: number): number[][] {
  let out: number[][] = a.map((row, i) => row.map((_, j) => (i === j ? 1 : 0)));
  for (let t = 0; t < p; t++) out = matMul(out, a);
  return out;
}

export const colSums = (m: number[][]): number[] => m[0].map((_, j) => m.reduce((s, row) => s + row[j], 0));

/**
 * 双随机矩阵的第二大奇异值 σ₂：全 1 向量是它奇异值为 1 的奇异向量，所以 σ₂ = ‖M − J/n‖₂（J 是全 1 矩阵）。
 * 用幂迭代算 (M − J/n)ᵀ(M − J/n) 的最大特征值。
 */
export function sigma2(m: number[][], iters = 200): number {
  const n = m.length;
  const a = m.map((row) => row.map((v) => v - 1 / n));
  const at = a[0].map((_, j) => a.map((row) => row[j]));
  const ata = matMul(at, a);
  let v = Array.from({ length: n }, (_, i) => 1 + i * 0.37 - (i % 2) * 0.9);
  let lambda = 0;
  for (let t = 0; t < iters; t++) {
    const w = ata.map((row) => row.reduce((s, x, k) => s + x * v[k], 0));
    lambda = Math.hypot(...w);
    if (lambda === 0) return 0;
    v = w.map((x) => x / lambda);
  }
  return Math.sqrt(lambda);
}

/** 图里的 mHC：一层的 H_res，以及同一个矩阵连乘 MHC_POW 次 */
export const MHC_POW = 6;
export const mhcMatrix = (): number[][] => sinkhorn(MHC_LOGITS);
export const mhcProduct = (): number[][] => matPow(mhcMatrix(), MHC_POW);

/** 面板的几何：深度矩阵 6×6、mHC 两个 4×4 */
export const DM = { W: 200, H: 168, CELL: 17, GAP: 2, X: 52, Y: 30, MX1: 22, MX2: 118, MY: 44, MCELL: 17 } as const;

/** 读数：保留 2 位小数 */
export const fmt2 = (v: number): string => v.toFixed(2);
```

- [ ] **Step 4: 实现组件**

`src/components/viz/DepthMix.tsx`（新建）：

```tsx
import { DEPTH_L, DM, MHC_POW, MIX_NAME, attnResMatrix, colSums, fmt2, mhcMatrix, mhcProduct, residualMatrix, rowSum, sigma2, type MixKind } from '../../lib/depth-mix';
import { Board } from './primitives/Board';
import { Heatmap } from './primitives/Heatmap';

interface Props {
  kind: MixKind;
}

const DEPTH_ROWS = Array.from({ length: DEPTH_L }, (_, r) => String(r + 1));
const DEPTH_COLS = ['x₀', ...Array.from({ length: DEPTH_L - 1 }, (_, j) => String(j + 1))];
const STREAMS = ['1', '2', '3', '4'];

const WHAT: Record<MixKind, string> = {
  residual: '第 l 层的输入是嵌入和之前每层输出之和，权重都是 1',
  mhc: '4 条残差流之间的混合矩阵：行和、列和都是 1',
  attnres: '第 l 层的输入是之前各层输出的 softmax 加权和',
};

/**
 * 三种残差连接的混合权重（Compare 面板，静态）。颜色越深，权重越大。
 * 标准残差、AttnRes：6×6 的深度矩阵（行是第 l 层，列是来源 i，虚线格是还不存在的层）；mHC：一层的 H_res 和连乘 6 次的结果。
 * 联动 key：ds（mHC 的两个矩阵，对应 sinkhorn 的两行）、depth（AttnRes 的矩阵，对应 softmax 那一行）。
 */
export default function DepthMix({ kind }: Props) {
  if (kind === 'mhc') {
    const h = mhcMatrix();
    const p = mhcProduct();
    const s1 = sigma2(h);
    const s6 = sigma2(p);
    const sums = [...h.map((row) => rowSum(row)), ...colSums(h)];
    const sumOk = sums.every((v) => Math.abs(v - 1) < 5e-4);
    return (
      <div className="dm" data-dm={kind}>
        <Board width={DM.W} height={DM.H} label={`${MIX_NAME[kind]}：${WHAT[kind]}；连乘 ${MHC_POW} 次以后仍是双随机矩阵，更接近平均`} framed={false}>
          <text className="dm__title" x={DM.MX1 + 37} y={DM.MY - 18} textAnchor="middle">一层的 H_res</text>
          <text className="dm__title" x={DM.MX2 + 37} y={DM.MY - 18} textAnchor="middle">连乘 {MHC_POW} 层</text>
          <Heatmap values={h} x={DM.MX1} y={DM.MY} cell={DM.MCELL} gap={DM.GAP} hl="ds" colLabels={STREAMS} rowLabels={STREAMS} />
          <Heatmap values={p} x={DM.MX2} y={DM.MY} cell={DM.MCELL} gap={DM.GAP} hl="ds" colLabels={STREAMS} />
          <text className="dm__axis" x={DM.W / 2} y={DM.MY + 4 * (DM.MCELL + DM.GAP) + 14} textAnchor="middle">行、列都是 4 条残差流</text>
        </Board>
        <p className="dm__val mono">
          行和、列和 <b data-v="sums">{sumOk ? '都是 1' : '不是 1'}</b> · σ₂ <b data-v="s1">{fmt2(s1)}</b> → 连乘后 <b data-v="s6">{fmt2(s6)}</b>
        </p>
      </div>
    );
  }
  const m = kind === 'residual' ? residualMatrix() : attnResMatrix();
  const sums = m.map((row) => rowSum(row));
  const rows = kind === 'residual' ? sums.join(' ') : sums.every((v) => Math.abs(v - 1) < 1e-9) ? '都是 1' : sums.map(fmt2).join(' ');
  return (
    <div className="dm" data-dm={kind}>
      <Board width={DM.W} height={DM.H} label={`${MIX_NAME[kind]}：${WHAT[kind]}`} framed={false}>
        <text className="dm__axis" x={DM.X + (DEPTH_L * (DM.CELL + DM.GAP)) / 2} y={DM.Y - 16} textAnchor="middle">来源 i（x₀ 是 token 嵌入）</text>
        <text className="dm__axis" x={8} y={DM.Y + (DEPTH_L * (DM.CELL + DM.GAP)) / 2} textAnchor="middle" transform={`rotate(-90 8 ${DM.Y + (DEPTH_L * (DM.CELL + DM.GAP)) / 2})`}>
          第 l 层
        </text>
        <Heatmap values={m} x={DM.X} y={DM.Y} cell={DM.CELL} gap={DM.GAP} hl={kind === 'attnres' ? 'depth' : undefined} rowLabels={DEPTH_ROWS} colLabels={DEPTH_COLS} />
      </Board>
      <p className="dm__val mono">
        每行之和 <b data-v="rows">{rows}</b>
      </p>
    </div>
  );
}
```

Run: `npx vitest run tests/unit/depth-mix.test.ts tests/unit/depth-mix-figure.test.tsx`
Expected：`Tests  8 passed (8)`。

- [ ] **Step 5: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- hyper-connections-attnres：三种残差连接的混合权重（DepthMix，Compare 面板） ---------- */
.dm .viz-svg { max-width: 230px; margin: 4px auto; }
.viz-svg .dm__axis, .viz-svg .dm__title { font-size: 9px; fill: var(--text-2); }
.dm .viz-svg .viz-heat__label { font-size: 8px; }
.dm__val { margin: 0; font-size: 0.75rem; text-align: center; }
.dm__val b { color: var(--accent); }
```

- [ ] **Step 6: 确认测试抓得住典型的错误**

每次只做一处改动（原文在文件里恰好出现一次），跑 `npx vitest run tests/unit/depth-mix.test.ts tests/unit/depth-mix-figure.test.tsx`，看完改回去：

1. Sinkhorn 只做行归一化（`src/lib/depth-mix.ts`）：把 `    m = m.map((row) => row.map((v, j) => v / col[j]));` 改成 `    m = m.map((row) => row.map((v) => v));`。Expected：`3 failed | 5 passed`（sinkhorn 的前两个测试和组件的 mHC 测试：列和不再是 1）。
2. AttnRes 不做 softmax，把 logits 线性地缩到每行和为 1（`src/lib/depth-mix.ts`）：把 `export const attnResMatrix = (n = DEPTH_L): AttnRow[] => causalSoftmax(attnResLogits(n));` 改成 `export const attnResMatrix = (n = DEPTH_L): AttnRow[] => attnResLogits(n).map((row, r) => row.map((v, j) => (j <= r ? v / 3.2 : null)));`。Expected：`1 failed | 7 passed`（`AttnRes: a softmax over the earlier outputs …`）。行和仍然都是 1，只有第 6 行的具体数值 0.226 / 0.068 / 0.502 能抓到这个错误，所以测试要锁定数值，不能只查行和。

恢复后再跑一次，`Tests  8 passed (8)`。

- [ ] **Step 7: README**

`README.md`，「各知识点的图」那一组，在 `ResidualStream` 之后加一条：

原文：

```markdown
  - 主色方块（`tone="accent"` 的 `Block`）上的文字由
```

改成：

```markdown
  - `DepthMix`（hyper-connections-attnres 的 Compare 面板，静态）：`<DepthMix kind="residual|mhc|attnres" />`，标准残差和 AttnRes 画 6 层的深度矩阵（第 l 层的输入从每个来源拿多少），mHC 画 4 条残差流之间的混合矩阵（一层的，以及连乘 6 次的），数据和几何在 `src/lib/depth-mix.ts`。
  - 主色方块（`tone="accent"` 的 `Block`）上的文字由
```

- [ ] **Step 8: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  318 passed (318)`；pytest `94 passed`；`21 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`263 passed`、`11 skipped`（E2E 不变）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 9: 提交**

```bash
git add src/lib/depth-mix.ts src/components/viz/DepthMix.tsx tests/unit/depth-mix.test.ts tests/unit/depth-mix-figure.test.tsx src/styles/viz.css README.md
git commit -m "feat: depth-mix figure for the residual-connection variants"
```

---
### Task 5: hyper-connections-attnres 知识点（mHC 和 AttnRes 的 NumPy 解法 + 页面 + E2E）

**推荐模型：** mid（步骤多；要看懂 Sinkhorn、mHC 一层和 AttnRes 的测试，并确认改坏时它们真的失败）

**Files:**
- Create: `solutions/transformer/hyper_connections_attnres.py`、`solutions/transformer/test_hyper_connections_attnres.py`
- Create: `tests/e2e/hyper-connections-attnres.spec.ts`
- Create: `src/content/topics/transformer/hyper-connections-attnres.mdx`
- Modify: `src/data/glossary.ts`（`HC`、`KDA`、`MSAR`）
- Modify: `src/content/topics/transformer/norm-placement.mdx`、`src/content/topics/transformer/residual-stream.mdx`（`related`）
- Modify: `README.md`

**Interfaces:**
- Consumes：
  - Task 4 的 `DepthMix`（`@/components/viz/DepthMix`）；
  - `Compare`、`ComparePanel`（`@/components/compare/…`）、`Callout`（`@/components/content/Callout.astro`）、`AnnotatedCode`（`@/components/code/AnnotatedCode.astro`）；
  - E2E 的 `point(locator, mobile)`、`expectFiguresFit(page)`（`tests/e2e/viz-helpers.ts`）。
- Produces：
  - 解法 `hyper_connections_attnres.py`，region `main` 里有 3 步：
    - `sinkhorn(logits, iters=20)`；
    - `mhc_coeffs(a_pre, a_post, a_res)` 返回 `(sigmoid, 2·sigmoid, sinkhorn)`；
    - `mhc_layer(X, f, h_pre, h_post, H_res)`；
    - `attn_res(V, w, eps=1e-6)` 返回 `(alpha @ V, alpha)`。
    - region 外有 `sigmoid`、`softmax`。
    - `@hl:ds` 两行，`@hl:depth` 一行；⚠️ 两个，💡 一个。
  - 页面 `/transformer/hyper-connections-attnres/`，章节是 直觉 / 图示 / 推导 / 手撕。
  - 5 道题：`hc-attnres-mhc`（计算）、`hc-attnres-attnres`（概念）、`hc-attnres-compare`（对比）、`hc-attnres-open`（开放）、`hc-attnres-code`（手撕）。论文 11 篇，都是 arXiv。
  - Compare：
    - 面板名 `标准残差`、`mHC`、`AttnRes`，面板之间的箭头文字是 `加宽成 n 条流`、`沿深度做 softmax`；
    - 维度表 4 列，第 2 列「权重」是 `key: true`，没有 `hl`；
    - `mobile="stack"`。
  - `related: [residual-stream, norm-placement]`。residual-stream 变成 `[norm-placement, hyper-connections-attnres]`，norm-placement 变成 `[rmsnorm-dyt, qk-norm, residual-stream, hyper-connections-attnres]`。
  - 缩写：`HC`、`MSAR`（topic 都是 hyper-connections-attnres），`KDA`（没有 topic）。

- [ ] **Step 1: 写失败的 pytest**

`solutions/transformer/test_hyper_connections_attnres.py`（新建）：

```python
import numpy as np
import pytest
import torch

from hyper_connections_attnres import attn_res, mhc_coeffs, mhc_layer, sinkhorn

# 和 src/lib/depth-mix.ts 里画图用的玩具 logits 相同
MHC_LOGITS = np.array([[3.0, 0.6, 0.1, 0.0], [0.3, 2.8, 0.4, 0.2], [0.0, 0.5, 3.2, 0.3], [0.4, 0.1, 0.2, 2.9]])


def rand(*shape, seed=0):
    return np.random.default_rng(seed).standard_normal(shape)


def test_sinkhorn_gives_a_doubly_stochastic_matrix():
    H = sinkhorn(rand(4, 4, seed=1))
    assert (H > 0).all()
    np.testing.assert_allclose(H.sum(axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(H.sum(axis=0), 1.0, atol=1e-6)
    # 和图里的数一致：对角线约 0.83，接近单位矩阵
    np.testing.assert_allclose(np.diag(sinkhorn(MHC_LOGITS)), [0.835, 0.808, 0.844, 0.839], atol=5e-4)


def test_products_stay_doubly_stochastic_while_unconstrained_ones_blow_up():
    mats = [sinkhorn(rand(4, 4, seed=s)) for s in range(60)]
    P = np.linalg.multi_dot(mats)
    np.testing.assert_allclose(P.sum(axis=1), 1.0, atol=1e-9)
    np.testing.assert_allclose(P.sum(axis=0), 1.0, atol=1e-4)
    assert np.linalg.norm(P, 2) <= 1 + 1e-4
    # 行和只要每层大 5%，连乘 60 层就放大约 18.7 倍
    Q = np.linalg.multi_dot([1.05 * M for M in mats])
    np.testing.assert_allclose(Q.sum(axis=1), 1.05**60, rtol=1e-9)
    assert 1.05**60 == pytest.approx(18.68, abs=0.01)


def test_mixing_keeps_the_mean_of_the_streams():
    # 列和为 1：n 条流的平均值只受子层输出影响，就像一条普通的残差流
    n, d = 4, 8
    X = rand(n, d, seed=2)
    W = rand(d, d, seed=3) / np.sqrt(d)
    f = lambda x: np.tanh(x @ W)
    h_pre, h_post, H_res = mhc_coeffs(rand(n, seed=4), rand(n, seed=5), rand(n, n, seed=6))
    out = mhc_layer(X, f, h_pre, h_post, H_res)
    np.testing.assert_allclose(out.mean(axis=0), X.mean(axis=0) + h_post.mean() * f(h_pre @ X), atol=1e-6)
    assert ((h_pre > 0) & (h_pre < 1)).all() and ((h_post > 0) & (h_post < 2)).all()


def test_one_stream_is_a_plain_residual():
    x = rand(1, 8, seed=7)
    W = rand(8, 8, seed=8)
    f = lambda v: np.maximum(v @ W, 0.0)
    H_res = sinkhorn(np.array([[0.3]]))
    assert H_res[0, 0] == pytest.approx(1.0, abs=1e-15)
    np.testing.assert_allclose(mhc_layer(x, f, np.ones(1), np.ones(1), H_res), x + f(x[0]), atol=1e-12)


def test_attn_res_matches_a_torch_reference():
    V, w = rand(5, 16, seed=9), rand(16, seed=10)
    h, alpha = attn_res(V, w)
    tV, tw = torch.from_numpy(V), torch.from_numpy(w)
    K = tV / torch.sqrt((tV**2).mean(dim=-1, keepdim=True) + 1e-6)
    a = torch.softmax(K @ tw, dim=0)
    np.testing.assert_allclose(alpha, a.numpy(), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(h, (a @ tV).numpy(), rtol=1e-12, atol=1e-13)
    assert alpha.sum() == pytest.approx(1.0, abs=1e-12)


def test_attn_res_weights_ignore_how_large_an_output_is():
    # key 先过 RMSNorm：某一层的输出放大 10 倍，权重不变（输入里它那一项照样放大）
    V, w = rand(5, 16, seed=11), rand(16, seed=12)
    big = V.copy()
    big[2] *= 10.0
    np.testing.assert_allclose(attn_res(big, w)[1], attn_res(V, w)[1], rtol=1e-5)


def test_zero_query_averages_all_sources():
    V = rand(6, 16, seed=13)
    h, alpha = attn_res(V, np.zeros(16))
    np.testing.assert_allclose(alpha, np.full(6, 1 / 6), atol=1e-15)
    np.testing.assert_allclose(h, V.mean(axis=0), atol=1e-14)
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/transformer/test_hyper_connections_attnres.py`
Expected：收集时报 `ModuleNotFoundError: No module named 'hyper_connections_attnres'`，`1 error`。

- [ ] **Step 3: 实现**

`solutions/transformer/hyper_connections_attnres.py`（新建）：

```python
"""残差连接的两种扩展（NumPy）：mHC 的 Sinkhorn 投影和一层 mHC；Full AttnRes 算一层的输入。"""

import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


# @region:main
def sinkhorn(logits, iters=20):
    # @step:1 Sinkhorn-Knopp：先取 exp 变成正数，再交替做列归一化、行归一化，投到双随机矩阵（行和、列和都是 1）
    M = np.exp(logits - logits.max())  # 整体减一个常数不改变结果，只是防止溢出
    for _ in range(iters):
        M = M / M.sum(axis=0, keepdims=True)  # 列和为 1 @hl:ds
        M = M / M.sum(axis=1, keepdims=True)  # 行和为 1 @hl:ds
    # 💡 每轮最后一步是行归一化，所以行和精确为 1，列和只是近似为 1；mHC 取 20 轮
    return M


def mhc_coeffs(a_pre, a_post, a_res):
    # @step:2 一层 mHC：三组系数由未约束的参数得到（论文里还要加上由输入算出的动态部分），X 是 n 条残差流 (n, d)
    return sigmoid(a_pre), 2.0 * sigmoid(a_post), sinkhorn(a_res)


def mhc_layer(X, f, h_pre, h_post, H_res):
    y = f(h_pre @ X)  # 读：n 条流按 h_pre 加权合成子层的输入 (d,)
    # ⚠️ HC 的 H_res 不加约束，连乘几十层后信号会放大或消失；mHC 把它投到双随机矩阵。n = 1 时 H_res 就是 1，退化成普通残差
    return H_res @ X + np.outer(h_post, y)  # 流之间混合，再把子层的输出按 h_post 写回 n 条流


def attn_res(V, w, eps=1e-6):
    # @step:3 Full AttnRes：第 l 层的输入是之前各层输出 v_0..v_{l-1} 的 softmax 加权和（v_0 是 token 嵌入）
    K = V / np.sqrt((V**2).mean(axis=-1, keepdims=True) + eps)  # key = RMSNorm(v_i)：输出的大小不影响权重
    alpha = softmax(K @ w)  # (l,) w 是本层的伪 query，沿深度做 softmax @hl:depth
    # ⚠️ w 要初始化为 0：一开始所有来源的权重相同，等于取平均（AttnRes 论文的实验表明这样能避免训练初期的波动）
    return alpha @ V, alpha
# @endregion
```

Run: `npm run test:py -- solutions/transformer/test_hyper_connections_attnres.py`
Expected：`7 passed`。

- [ ] **Step 4: 确认测试抓得住典型的错误**

每次只做一处改动（原文在文件里恰好出现一次），跑 `npm run test:py -- solutions/transformer/test_hyper_connections_attnres.py`，看完改回去：

1. 只做行归一化（`solutions/transformer/hyper_connections_attnres.py`）：把 `M = M / M.sum(axis=0, keepdims=True)` 改成 `M = M`。Expected：`3 failed, 4 passed`（`test_sinkhorn_gives_a_doubly_stochastic_matrix`、`test_products_stay_doubly_stochastic_while_unconstrained_ones_blow_up`、`test_mixing_keeps_the_mean_of_the_streams`）。
2. 忘了 exp（`solutions/transformer/hyper_connections_attnres.py`）：把 `M = np.exp(logits - logits.max())` 改成 `M = logits - logits.max()`。Expected：`2 failed, 5 passed`（`test_sinkhorn_gives_a_doubly_stochastic_matrix`、`test_one_stream_is_a_plain_residual`）。
3. key 不过 RMSNorm（`solutions/transformer/hyper_connections_attnres.py`）：把 `K = V / np.sqrt((V**2).mean(axis=-1, keepdims=True) + eps)` 改成 `K = V`。Expected：`2 failed, 5 passed`（`test_attn_res_matches_a_torch_reference`、`test_attn_res_weights_ignore_how_large_an_output_is`）。

全部改回后再跑一次，`7 passed`。

- [ ] **Step 5: 写失败的 E2E**

`tests/e2e/hyper-connections-attnres.spec.ts`（新建）：

```ts
import { expect, test } from '@playwright/test';
import { expectFiguresFit, point } from './viz-helpers';

const URL = 'transformer/hyper-connections-attnres/';

test('standard residual rows sum to 1..6, AttnRes rows sum to 1, the mHC matrix stays doubly stochastic', async ({ page }) => {
  await page.goto(URL);
  const fig = page.locator('figure.cmp');
  await expect(fig.locator('.cmp__name')).toHaveText(['标准残差', 'mHC', 'AttnRes']);
  await expect(fig.locator('.cmp__from')).toHaveText(['加宽成 n 条流', '沿深度做 softmax']);
  await expect(fig.locator('thead th.cmp__key')).toHaveText('权重');
  const res = fig.locator('[data-cmp-panel="标准残差"]');
  const mhc = fig.locator('[data-cmp-panel="mHC"]');
  const attn = fig.locator('[data-cmp-panel="AttnRes"]');
  for (const panel of [res, attn]) {
    await expect(panel.locator('.viz-heat__cell:not(.viz-heat__cell--masked)')).toHaveCount(21);
    await expect(panel.locator('.viz-heat__cell--masked')).toHaveCount(15);
  }
  await expect(res.locator('[data-v="rows"]')).toHaveText('1 2 3 4 5 6');
  await expect(attn.locator('[data-v="rows"]')).toHaveText('都是 1');
  await expect(mhc.locator('.viz-heat__cell')).toHaveCount(32);
  await expect(mhc.locator('[data-v="sums"]')).toHaveText('都是 1');
  await expect(mhc.locator('[data-v="s1"]')).toHaveText('0.80');
  await expect(mhc.locator('[data-v="s6"]')).toHaveText('0.26');
  // 标准残差的权重写死，不和代码联动
  await expect(res.locator('[data-hl]')).toHaveCount(0);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
});

test('the implementation has three steps; the two Sinkhorn lines light up the mHC matrices, the softmax line the AttnRes matrix', async ({ page }, info) => {
  await page.goto(URL);
  const mobile = info.project.name === 'mobile';
  const code = page.locator('figure.ac');
  await expect(code.locator('.ac__file')).toHaveText('solutions/transformer/hyper_connections_attnres.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def sinkhorn(logits, iters=20):');
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__code')).not.toContainText('def sigmoid');
  await expect(code.locator('.ac__ln[data-hl="ds"]')).toHaveCount(2);
  await expect(code.locator('.ac__ln[data-hl="depth"]')).toHaveCount(1);

  const ds = code.locator('.ac__ln[data-hl="ds"]').first();
  await ds.scrollIntoViewIfNeeded();
  await point(ds.locator('span').first(), mobile);
  await expect(page.locator('[data-cmp-panel="mHC"] .viz-heat__cell[data-hl-on]')).toHaveCount(32);
  await expect(code.locator('.ac__ln[data-hl-on]')).toHaveCount(2);
  await expect(page.locator('[data-cmp-panel="AttnRes"] [data-hl-on]')).toHaveCount(0);

  const depth = code.locator('.ac__ln[data-hl="depth"]');
  await depth.scrollIntoViewIfNeeded();
  await point(depth.locator('span').first(), mobile);
  await expect(page.locator('[data-cmp-panel="AttnRes"] .viz-heat__cell[data-hl-on]')).toHaveCount(21);
  await expect(page.locator('[data-hl-on]')).toHaveCount(22);
});

test('HC and MSAR are explained on this page, KDA has no page of its own, LN points to the norm placement page', async ({ page }) => {
  await page.goto(URL);
  for (const id of ['#gl-hc', '#gl-msar', '#gl-kda']) {
    await expect(page.locator(id)).toHaveCount(1);
    await expect(page.locator(`${id} .gl-pop__link`)).toHaveCount(0);
  }
  await expect(page.locator('#gl-ln .gl-pop__link')).toHaveAttribute('href', /\/transformer\/norm-placement\/$/);
});

test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});
```

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/hyper-connections-attnres.spec.ts`
Expected：`21 page(s) built`；页面还不存在，`8 failed`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 6: 登记 `HC`、`KDA`、`MSAR`**

`src/data/glossary.ts`，加在 `JVP` 之后、`ignore` 之前：

原文：

```ts
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

改成：

```ts
    {
      term: 'HC',
      full: 'Hyper-Connections',
      zh: '超连接',
      desc: '把一条残差流扩成 n 条，每层学习怎样读、写这些流，以及流之间怎样混合；mHC 把流之间的混合矩阵约束成双随机矩阵。',
      topic: 'hyper-connections-attnres',
    },
    {
      term: 'KDA',
      full: 'Kimi Delta Attention',
      zh: 'Kimi 的 delta 线性注意力',
      desc: 'Kimi Linear 提出的线性注意力，在 Gated DeltaNet 的基础上用了更细粒度的门控；Kimi Linear 把 KDA 层和 MLA 层按 3:1 交替。',
    },
    {
      term: 'MSAR',
      full: 'Multi-Stream Attention Residuals',
      zh: '多流注意力残差',
      desc: '把 AttnRes 沿深度的单头 softmax 推广成多头：不同的头用多尺度因果卷积取不同的上下文视角，去检索之前各层的输出。',
      topic: 'hyper-connections-attnres',
    },
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

- [ ] **Step 7: 写页面**

`src/content/topics/transformer/hyper-connections-attnres.mdx`（新建）：

````mdx
---
title: 残差连接的扩展：HC / mHC / AttnRes
module: transformer
order: 9
summary: 标准残差把之前所有层的输出等权相加，权重写死为 1。HC 把残差流加宽成 n 条、学习流之间怎样混合，mHC 再把混合矩阵投到双随机矩阵，找回恒等映射的稳定性；AttnRes 沿深度做 softmax，让每层自己选读哪些之前的输出
keyPoints:
  - 标准残差：第 $l$ 层的输入是嵌入和之前所有输出的等权和，权重写死为 1；Pre-LN 下 hidden state 的大小随深度按 $O(L)$ 增长，每层的相对贡献被稀释
  - HC（2409.19606）把残差流扩成 $n$ 条，学习每层怎样读、写这些流和流之间怎样混合；不加约束的混合矩阵 $H^{\text{res}}$ 连乘几十层后偏离恒等映射，mHC 论文在 27B 模型上看到 HC 的复合映射增益峰值达到 3000
  - mHC（2512.24880）用 Sinkhorn-Knopp 把 $H^{\text{res}}$ 投到双随机矩阵：谱范数不超过 1，连乘仍是双随机矩阵，$n$ 条流的均值就像一条普通残差流；$n = 4$ 时训练时间只多 6.7%
  - AttnRes（2603.15031）：$h_l = \sum_{i<l}\alpha_{i\to l}v_i$，权重由每层一个伪 query 对 RMSNorm 之后的各层输出做 softmax 得到；Block AttnRes 把显存和通信从 $O(Ld)$ 降到 $O(Nd)$，$N \approx 8$；Kimi K3 用了它
  - 还没定论的：多条流常常塌缩成一条主导流（2606.03483）；xHC 把流数推到 16；DepthBench（2609.32534）发现只有 HC 和 Full AttnRes 在很深很窄的形状下仍持续变好
stats:
  - { value: "3000", label: "27B 模型里 HC 的复合残差映射的增益峰值（mHC 最大约 1.6）" }
  - { value: "6.7%", label: "mHC 在 n = 4 时额外的训练时间" }
  - { value: "1.25×", label: "Block AttnRes 的 loss 相当于多用这么多计算训练的基线" }
questions:
  - id: hc-attnres-mhc
    type: 计算
    q: HC 是什么？它为什么会破坏恒等映射？如果每层混合矩阵的行和都是 1.05，60 层之后信号放大多少倍？mHC 怎样修好它？
    a: |
      **HC（2409.19606）。** 把一条残差流扩成 $n$ 条（hidden state 复制 $n$ 份），每层学三组系数：怎样把 $n$ 条流合成子层的输入、怎样把子层的输出分回 $n$ 条流、$n$ 条流之间怎样混合。作者的动机是 Pre-Norm 和 Post-Norm 在梯度消失和表示塌缩之间此消彼长，而普通残差把连接强度写死了；HC 让网络自己学这些强度，还能把层重新排成顺序或并行。1B 的 OLMo 训 500B token：$n = 1$ 不如基线，$n > 1$ 明显更好，$n = 4$ 最好，$n = 8$ 几乎不再提升；OLMoE-1B-7B 换成动态 HC（$n = 4$）收敛快 1.8 倍。

      **为什么会破坏恒等映射。** 用 mHC 论文的记号，$x_l \in \mathbb R^{n\times C}$ 是 $n$ 条流：

      $$x_{l+1} = H^{\text{res}}_l x_l + H^{\text{post}\top}_l F\big(H^{\text{pre}}_l x_l\big)$$

      从第 $l$ 层到第 $L$ 层，恒等路径上乘的是这些 $H^{\text{res}}$ 的连乘。HC 不约束 $H^{\text{res}}$，连乘会偏离单位矩阵：mHC 论文在 27B 模型上量了复合映射的增益（行和、列和绝对值的最大值），HC 的峰值达到 3000；大规模实验里 HC 在 12k 步左右 loss 突然上升，和梯度范数的不稳定高度相关。

      **算一下。** 矩阵连乘时，行和逐层相乘。每层行和都是 1.05：$1.05^{60} \approx 18.7$；都是 0.95：$0.95^{60} \approx 0.046$。每层只大 5% 或小 5%，60 层后信号就放大约 19 倍，或者缩到不到 5%。

      **mHC（2512.24880）。** 把 $H^{\text{res}}$ 投到双随机矩阵（元素非负，行和、列和都是 1；这些矩阵构成 Birkhoff 多面体，也就是置换矩阵的凸包）：
      - 先取 exp 变成正数，再交替做列归一化、行归一化（Sinkhorn-Knopp），取 20 轮；
      - 谱范数不超过 1，不会放大；双随机矩阵相乘还是双随机矩阵，任意多层的连乘都稳定；$n = 1$ 时它就是标量 1，回到普通的恒等映射；
      - $H^{\text{pre}} = \sigma(\cdot)$、$H^{\text{post}} = 2\sigma(\cdot)$，都非负，避免正负系数互相抵消；
      - 实验用的是借鉴 DeepSeek-V3 架构的 3B、9B、27B MoE；27B 模型上复合映射的增益最大约 1.6（Sinkhorn 只迭代 20 轮，有一点偏差）；最终 loss 比基线低 0.021；$n = 4$ 时训练时间只多 6.7%。

      追问：为什么要双随机，只要行和为 1 不行吗？行和为 1 只管前向（每条流是其他流的凸组合）；列和为 1 才让反向的增益也是 1，并且让 $n$ 条流的平均值在混合时不变。2610.06653 把这一点讲得更清楚：在均值通道上，mHC 恰好就是普通的残差网络；差分通道每层至多乘上第二奇异值 $\sigma_2$，相当于一段视野约 $1/(1-\sigma_2)$ 层的衰减记忆；在非负的混合矩阵里，只有置换矩阵不会塌缩。
  - id: hc-attnres-attnres
    type: 概念
    q: AttnRes 怎么做？Full AttnRes 和 Block AttnRes 有什么区别，各要多少额外开销？
    a: |
      **出发点。** 标准残差让每层收到之前所有输出的等权和。AttnRes 的作者（2603.15031）指出，PreNorm 下 hidden state 的大小随深度按 $O(L)$ 增长，每层的相对贡献被逐步稀释。

      **Full AttnRes。** 把等权和换成沿深度的 softmax：

      $$h_l = \sum_{i=0}^{l-1}\alpha_{i\to l}\,v_i, \qquad \alpha_{i\to l} = \frac{\exp\big(w_l^\top\mathrm{RMSNorm}(v_i)\big)}{\sum_{j=0}^{l-1}\exp\big(w_l^\top\mathrm{RMSNorm}(v_j)\big)}$$

      - $v_0$ 是 token 嵌入，$v_i = f_i(h_i)$ 是第 $i$ 层的输出；
      - $w_l \in \mathbb R^d$ 是每层一个学出来的伪 query，不依赖输入；key 先过 RMSNorm，输出大的层不会因为大就占满权重；
      - $w_l$ 必须初始化为 0：一开始各来源的权重相同，等于取平均，作者的实验表明这样能避免训练初期的波动；
      - 每层只多一个 RMSNorm 和一个 $d$ 维向量，参数可以忽略。

      开销：每个 token 要 $O(L^2 d)$ 的计算和 $O(Ld)$ 的显存（存之前各层的输出）。深度远小于序列长度，计算量不大；普通训练里这些输出本来就要为反向保留，不额外占显存。但大规模训练会重算激活、做流水线并行：这些输出必须一直留着，还要跨流水线阶段传输，显存和通信都是 $O(Ld)$。

      **Block AttnRes。** 把 $L$ 层分成 $N$ 块：块内照常求和，块之间只对 $N$ 个块的表示和 token 嵌入做 attention，显存和通信降到 $O(Nd)$。$N = L$ 就是 Full AttnRes，$N = 1$ 退化成普通残差（嵌入单独作为一个来源）。$N \approx 8$ 就拿到大部分收益，每个 token 只存 8 个 hidden state。

      **效果。** Block AttnRes 的 loss 和多用 1.25 倍计算训练的基线相当。在 Kimi Linear（48B 总参数、3B 激活，训 1.4T token）上，各层输出的大小保持有界，梯度在各层之间分布更均匀；推理延迟的额外开销在典型负载上不到 2%。Kimi K3（2607.24653，2.8T 总参数、104B 激活）以 KDA 和 AttnRes 为基础，整体 scaling 效率约为 Kimi K2 的 2.5 倍（这是所有改进合在一起的结果，不只是 AttnRes）。

      追问：既然是「沿深度的 attention」，能不能也做成多头？MSAR（2610.13630）就是这样：用多尺度的因果卷积从序列上下文里取不同的视角，让不同的 head 检索不同的历史表示，再轻量地混合成单流的层输入，不需要持久保存多条流。18B、28B 的 MoE 上，12 个下游基准都超过标准残差、mHC 和 AttnRes；同样 loss 下，相对标准残差的计算加速是 1.58 倍（AttnRes 1.35 倍、mHC 1.30 倍）。MSAR 和 xHC 的作者高度重合，这些互相比较的数字要谨慎看。
  - id: hc-attnres-compare
    type: 对比
    q: HC / mHC 和 AttnRes 都在改残差连接，区别在哪里？各自的代价是什么？
    a: |
      **混合的方向不同。**
      - mHC 在宽度方向混合：残差流变成 $n$ 条（$n\cdot d$ 维的状态），每层在这 $n$ 条流之间重新分配信息；
      - AttnRes 在深度方向混合：残差流仍是 $d$ 维，第 $l$ 层直接从之前各层的输出里挑。

      **权重怎么来、受什么约束。**
      - mHC：系数由当前的 hidden state 算出（动态部分）再加可学的偏置；$H^{\text{res}}$ 投到双随机矩阵，行和、列和都是 1；
      - AttnRes：每层一个固定的伪 query，和各来源的 key（RMSNorm 之后的输出）做内积再 softmax，行和为 1，没有列的约束。

      **图里的样子。** 标准残差的深度矩阵是全 1 的下三角，行和 1、2、…、6 一直增长；AttnRes 每行和为 1，可以集中在嵌入和最近一层（图里是玩具 logits）；mHC 的混合矩阵接近单位矩阵，行和、列和都是 1，连乘 6 层后第二奇异值从 0.80 降到 0.26：流之间的差别逐渐被抹平，均值保持不变。

      **代价。**
      - mHC：每个子层残差部分的显存读写从 $3C$ 涨到约 $34C$（$n = 4$，$C$ 是 hidden 维度，不含子层内部的读写）；系数要为反向保存激活；流水线并行时通信多 $n$ 倍。DeepSeek 用 kernel 融合、混合精度、选择性重算和 DualPipe 里的通信重叠，把训练时间的额外开销压到 6.7%；
      - AttnRes：Full 版要保存并在流水线阶段之间传输所有 $L$ 个输出；Block 版降到 $N$ 个，推理延迟多不到 2%。
  - id: hc-attnres-open
    type: 开放
    q: HC 多出来的那些流真的被用上了吗？把残差流加宽、或者把模型加深，能成为新的 scaling 轴吗？
    a: |
      **多流会塌缩。** 2606.03483 指出 HC 的多条流有排列对称性。实际训练里，早期的「播种」阶段之后，残差混合矩阵常常停在单位矩阵附近，信号和可解释的特征都集中在一条主导流上，名义上的多流退化成接近单流。在初始化时打破对称性可以减轻这种主导现象，并提升各种 mHC 变体的效果。

      **加宽。**
      - xHC（2607.14530）：现有方法停在 $n = 4$，因为 mHC 再加流收益递减、训练成本快速上升：写回的信息不够，生成混合矩阵的成本随 $n$ 立方增长。xHC 用时间方向的特征增强来丰富写回，并且每层只更新 16 条流中的 4 条，同时保留对全部状态的读取。18B 的 MoE 上，下游平均分比 mHC 高 4.0；scaling law 实验里，达到同样的 loss，普通残差和 mHC 分别需要 xHC 的 1.50 倍和 1.19 倍计算。xHC-Flash 把每个子层的显存读写从 $73.5C$ 降到 $40C$，接近 mHC 在 $n = 4$ 时的 $34C$；
      - HiRes（2610.41711）只用标准算子：块内是普通的 $d$ 维 PreNorm 层，块之间是一条更宽的 $D$ 维 PostNorm 外层残差，块边界用学到的读写投影连接。拟合的 scaling law 显示 FLOPs 效率提高 1.30 倍；OLMoE-1B-7B 训 500B token，训练 loss 低 0.0208、下游准确率高 1.14 分；和 mHC、AttnRes 等残差改法效果相当，激活显存和读写开销更小，也不需要专门的 kernel。

      **加深。** DepthBench（2609.32534）固定模型大小和训练配方，把宽深比从浅而宽扫到深而窄，比较了 10 种结构：标准 Pre-LN 和多数基于 norm、缩放的变体越深越窄时收益很小，甚至变差；HC 和 Full AttnRes 在极深的形状下仍持续变好，而且多出来的层确实被用上了。作者的结论是：深度能不能成为有意义的 scaling 轴，取决于残差连接的设计。

      **怎么看这些证据。**
      - 规模：多数结果在 28B 以内的 MoE 上，由提出方法的团队自己报告；xHC 和 MSAR 的作者高度重合；
      - 真正上了前沿规模的：AttnRes 进了 Kimi K3（2.8T 总参数）；mHC 是 DeepSeek 在 27B 上做的内部实验；
      - 代价不只是 FLOPs：显存读写、流水线通信、kernel 支持往往才是能不能用的关键；
      - 塌缩问题提醒我们，「加宽」带来的收益可能有一部分来自别的因素（比如更好的信号传播），而不是真的多了 $n$ 倍的通道。
  - id: hc-attnres-code
    type: 手撕
    q: 手写 Sinkhorn 投影和 Full AttnRes 的一层输入，并说明要测哪些性质。
    a: |
      ```python
      def sinkhorn(logits, iters=20):
          M = np.exp(logits - logits.max())          # 先变成正数
          for _ in range(iters):
              M = M / M.sum(axis=0, keepdims=True)   # 列和为 1
              M = M / M.sum(axis=1, keepdims=True)   # 行和为 1
          return M

      def attn_res(V, w, eps=1e-6):
          # V: (l, d) 之前各层的输出，V[0] 是 token 嵌入；w: (d,) 本层的伪 query
          K = V / np.sqrt((V**2).mean(axis=-1, keepdims=True) + eps)   # RMSNorm
          alpha = softmax(K @ w)                     # 沿深度
          return alpha @ V, alpha
      ```

      **要测的性质。**
      - Sinkhorn：元素全为正，行和精确为 1，列和近似为 1；很多个这样的矩阵连乘，行和、列和仍是 1，谱范数不超过 1；
      - mHC 一层：$n$ 条流的平均值只受子层输出影响；$n = 1$、读写系数取 1 时就是 $x + f(x)$；
      - AttnRes：权重和为 1；某层输出整体放大，权重不变（key 过了 RMSNorm）；$w = 0$ 时就是平均；和 PyTorch 写的参考实现一致。

      **常见错误。**
      1. 只做行归一化：前向每条流是凸组合，但列和不是 1，反向的增益和流的均值都不再守恒；
      2. 忘了 exp：logits 有负数，归一化后不是双随机矩阵，正负还会互相抵消；
      3. key 不过 RMSNorm：输出大的层会因为大而占满权重；
      4. $w$ 随机初始化：一开始就偏向某几层，训练不稳。论文要求初始化为 0。
related: [residual-stream, norm-placement]
papers:
  - { title: "Hyper-Connections", arxiv: "2409.19606", year: 2024 }
  - { title: "Kimi Linear: An Expressive, Efficient Attention Architecture", arxiv: "2510.26692", year: 2025 }
  - { title: "mHC: Manifold-Constrained Hyper-Connections", arxiv: "2512.24880", year: 2025 }
  - { title: "Attention Residuals", arxiv: "2603.15031", year: 2026 }
  - { title: "Analyzing Stream Collapse in Hyper-Connections: From Diagnosis to Mitigation", arxiv: "2606.03483", year: 2026 }
  - { title: "xHC: Expanded Hyper-Connections", arxiv: "2607.14530", year: 2026 }
  - { title: "Kimi K3: Open Frontier Intelligence", arxiv: "2607.24653", year: 2026 }
  - { title: "DepthBench: Measuring How Residual Connections Enable More Computational Depth", arxiv: "2609.32534", year: 2026 }
  - { title: "The Birkhoff Geometry of Manifold-Constrained Hyper-Connections: Two Channels, Vertex Viscosity, and Sinkhorn as a Retraction", arxiv: "2610.06653", year: 2026 }
  - { title: "Multi-Stream Attention Residuals", arxiv: "2610.13630", year: 2026 }
  - { title: "Hierarchical Residuals: A Minimalist Decoupling of Residual Width from Compute Width", arxiv: "2610.41711", year: 2026 }
reviewed: false
updated: 2026-12-15
---
import Callout from '@/components/content/Callout.astro';
import Compare from '@/components/compare/Compare.astro';
import ComparePanel from '@/components/compare/ComparePanel.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import DepthMix from '@/components/viz/DepthMix';

## 直觉

标准残差像一个只会做加法的收件箱：每层把自己的结果丢进去，下一层收到的是到目前为止所有结果的总和，每份结果的权重都是 1。层一多，总和越来越大，新来的那一份越来越不显眼，而且谁也没法挑着读。

有两种改法：

- **加宽（HC / mHC）。** 开 $n$ 个收件箱，每层学着从哪几个箱子里取、往哪几个箱子里放，箱子之间还可以互相倒。倒的规则要守恒（每个箱子倒出去的和收进来的都是一份），不然层一多，箱子里的东西就会越倒越多或越倒越少。
- **按需读取（AttnRes）。** 只留一个收件箱，但不再只给总和：每层看一遍之前每层各自的结果，用 softmax 决定各取多少。

<mark>标准残差：权重写死为 1；mHC：在 n 条流之间混合，混合矩阵是双随机的；AttnRes：沿深度做 softmax，权重和为 1。</mark>

## 图示

<Compare
  label="标准残差、mHC 和 AttnRes 的混合权重"
  legend={[
    { tone: 'accent', label: '混合权重（颜色越深越大）' },
  ]}
  legendNote="虚线格是这一层还看不到的来源；mHC 面板的行和列是 4 条残差流"
  corner="结构"
  mobile="stack"
  columns={[
    { label: '混合什么' },
    { label: '权重', key: true },
    { label: '残差流的状态' },
    { label: '额外开销' },
  ]}
  rows={[
    { name: '标准残差', cells: ['之前各层的输出（深度）', '都是 1，行和随层数增长', '$d$', '无'] },
    { name: 'mHC', cells: ['$n$ 条流之间（宽度）', '双随机矩阵，行和、列和都是 1', '$n \\cdot d$', '$n = 4$ 时训练多 6.7%'] },
    { name: 'AttnRes', cells: ['之前各层的输出（深度）', '伪 query 做 softmax，行和为 1', '$d$，另存之前的输出', 'Block 版推理多不到 2%'] },
  ]}
>
  <ComparePanel name="标准残差" note="每层的输入：之前所有输出之和">
    <DepthMix kind="residual" />
  </ComparePanel>
  <ComparePanel name="mHC" note="4 条流，每层在流之间混合" from="加宽成 n 条流">
    <DepthMix kind="mhc" />
  </ComparePanel>
  <ComparePanel name="AttnRes" note="每层用 softmax 挑之前的输出" from="沿深度做 softmax">
    <DepthMix kind="attnres" />
  </ComparePanel>
  <Fragment slot="caption">

标准残差和 AttnRes 画的是深度矩阵：第 $l$ 行是第 $l$ 层的输入，第 $i$ 列是它从来源 $i$（$x_0$ 是 token 嵌入，$i \ge 1$ 是第 $i$ 层的输出）拿了多少。标准残差每格都是 1，第 $l$ 行的和就是 $l$；AttnRes 每行做一次 softmax，和为 1，图里用的是玩具 logits（偏向嵌入和最近一层）。mHC 画的是 4 条残差流之间的混合矩阵 $H^{\text{res}}$：左边是一层的，由 Sinkhorn 从一组玩具 logits 算出，接近单位矩阵；右边是同一个矩阵连乘 6 次，仍然是双随机矩阵，但更接近平均，第二奇异值从 0.80 降到 0.26。电脑上把鼠标移到「手撕」里带琥珀色竖线的代码行上（手机上点一下）：Sinkhorn 的两行归一化对应 mHC 的两个矩阵，softmax 那一行对应 AttnRes 的矩阵。

  </Fragment>
</Compare>

## 推导

**三种写法。** 记第 $i$ 层的输出为 $v_i$（$v_0$ 是 token 嵌入），第 $l$ 层的输入为 $h_l$：

$$
\begin{aligned}
\text{标准残差：}&\quad h_l = \textstyle\sum_{i=0}^{l-1} v_i\\
\text{AttnRes：}&\quad h_l = \textstyle\sum_{i=0}^{l-1} \alpha_{i\to l}\,v_i,\qquad \alpha_{\cdot\to l} = \mathrm{softmax}_i\big(w_l^\top \mathrm{RMSNorm}(v_i)\big)\\
\text{mHC：}&\quad x_{l+1} = H^{\text{res}}_l x_l + H^{\text{post}\top}_l F\big(H^{\text{pre}}_l x_l\big),\qquad x_l \in \mathbb R^{n\times C}
\end{aligned}
$$

**mHC 的恒等路径。** 从第 $l$ 层到第 $L$ 层，残差部分乘的是 $\prod H^{\text{res}}$。设 $\mathbf 1$ 是全 1 向量：

- 行和为 1：$H\mathbf 1 = \mathbf 1$，前向每条流是其他流的凸组合；
- 列和为 1：$\mathbf 1^\top H = \mathbf 1^\top$，于是 $\frac1n\mathbf 1^\top H x = \frac1n\mathbf 1^\top x$，混合不改变 $n$ 条流的平均值，反向的增益也是 1；
- 两者都满足的矩阵相乘还满足，谱范数不超过 1，所以任意多层的连乘都不会放大。

不加约束时，行和每层乘上 $r$，$L$ 层后就是 $r^L$：$1.05^{60} \approx 18.7$。

**Sinkhorn-Knopp。** 从 $M^{(0)} = \exp(\tilde H)$ 开始，交替归一化：

$$M^{(t)} = \mathcal T_r\big(\mathcal T_c(M^{(t-1)})\big)$$

$\mathcal T_c$ 让每列和为 1，$\mathcal T_r$ 让每行和为 1。正矩阵上它收敛到一个双随机矩阵；mHC 取 20 轮。最后一步是行归一化，所以行和精确、列和近似。

<Callout type="warn">
只做行归一化的 Sinkhorn，在一层上看不出问题：每行和为 1，输出的尺度正常。但列和不是 1，流的均值和反向的增益都不再守恒，连乘几十层后就会偏离。测试要检查列和，以及很多层连乘之后的行和、列和。
</Callout>

## 手撕

mHC 的 Sinkhorn 投影和一层 mHC，Full AttnRes 的一层输入，NumPy。测试（同目录的 `test_hyper_connections_attnres.py`）检查：

- Sinkhorn 的结果元素全为正，行和、列和都是 1；和图里用的是同一组玩具 logits；
- 60 个这样的矩阵连乘，行和、列和仍是 1，谱范数不超过 1；每层的行和只要大 5%，连乘 60 层就放大约 18.7 倍；
- mHC 一层：$n$ 条流的平均值只受子层输出影响；一条流、读写系数取 1 时就是 $x + f(x)$；
- AttnRes：和 PyTorch 写的参考实现一致；某层输出放大 10 倍，权重不变；$w = 0$ 时就是平均。

<AnnotatedCode src="transformer/hyper_connections_attnres.py" region="main" />
````

- [ ] **Step 8: 补两条反向链接**

`src/content/topics/transformer/norm-placement.mdx`：

原文：

```mdx
related: [rmsnorm-dyt, qk-norm, residual-stream]
```

改成：

```mdx
related: [rmsnorm-dyt, qk-norm, residual-stream, hyper-connections-attnres]
```

`src/content/topics/transformer/residual-stream.mdx`：

原文：

```mdx
related: [norm-placement]
```

改成：

```mdx
related: [norm-placement, hyper-connections-attnres]
```

- [ ] **Step 9: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/hyper-connections-attnres.spec.ts`
Expected：`22 page(s) built`；`8 passed`。

- [ ] **Step 10: README**

`README.md`，「联动高亮」那一条，在 glu-ffn 的 key 后面加上本页的：

原文：

```markdown
`down`（两种 FFN 的降维矩阵）。高亮是全页的
```

改成：

```markdown
`down`（两种 FFN 的降维矩阵）；hyper-connections-attnres 的 `ds`（mHC 的两个混合矩阵和 Sinkhorn 的两行归一化）、`depth`（AttnRes 的深度矩阵和 softmax 那一行）。高亮是全页的
```

`README.md`，「手撕代码」一节：

原文：

```markdown
`transformer/glu_ffn.py`（ReLU FFN、SwiGLU FFN 和 Llama 取隐藏维度的规则，NumPy）、
```

改成：

```markdown
`transformer/glu_ffn.py`（ReLU FFN、SwiGLU FFN 和 Llama 取隐藏维度的规则，NumPy）、`transformer/hyper_connections_attnres.py`（mHC 的 Sinkhorn 投影和一层 mHC、Full AttnRes 的一层输入，NumPy）、
```

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  318 passed (318)`；pytest `101 passed`；`22 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`273 passed`、`11 skipped`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 12: 人工看一遍**

`npm run preview`，打开 `http://localhost:4399/transformer/hyper-connections-attnres/`：
- 1280 宽：
  - 三个面板排成一行，箭头上的 `加宽成 n 条流`、`沿深度做 softmax` 各占一行；
  - 深度矩阵的「来源 i」「第 l 层」两个轴标题和 `x₀`、1–6 的标签不出框；
  - mHC 面板的「一层的 H_res」「连乘 6 层」两个标题分别在两个矩阵正上方；
  - 维度表 4 列都在框内，不出现横向滚动条。
- 390 宽：三个面板上下排（`mobile="stack"`），每个矩阵的格子看得清；维度表放不下时在自己的框里横向滚动，页面本身不横向滚动。
- 亮色和暗色：格子的深浅和权重一致；标准残差每格一样深；AttnRes 每行的对角线和第一列最深；mHC 左边的对角线明显，右边接近平均。读数 `1 2 3 4 5 6`、`都是 1`、`0.80`、`0.26` 是主色文字。
- 电脑上把鼠标移到「手撕」里 Sinkhorn 的两行代码上（手机上点一下），mHC 的两个矩阵一起高亮；移到 `alpha = softmax(K @ w)` 那一行，AttnRes 的矩阵高亮；标准残差面板始终不亮。
- 对比题下方有「↑ 回看图示对比」。`HC`、`MSAR`、`KDA` 第一次出现时有虚下划线，弹框里没有指向本页的链接；`LN` 的弹框指向 norm-placement 页。
- Callout 和推导里的公式在 390 宽时不出框，长公式在自己的框里横向滚动。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 提交**

```bash
git add solutions/transformer/hyper_connections_attnres.py solutions/transformer/test_hyper_connections_attnres.py tests/e2e/hyper-connections-attnres.spec.ts src/content/topics/transformer/hyper-connections-attnres.mdx src/data/glossary.ts src/content/topics/transformer/norm-placement.mdx src/content/topics/transformer/residual-stream.mdx README.md
git commit -m "feat: hyper-connections-attnres topic with an mHC and AttnRes solution, tests and E2E"
```

---

### Task 6: 从模型配置数参数（`param-count`）和 weight-tying 的图（`TieBlock`）

**推荐模型：** cheap（代码完整，照抄；要看懂为什么 6 个公开模型的总数能逐个对上）

**Files:**
- Create: `src/lib/param-count.ts`、`src/lib/tie-block.ts`、`src/components/viz/TieBlock.tsx`
- Create: `tests/unit/param-count.test.ts`、`tests/unit/tie-block.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加）、`README.md`

**Interfaces:**
- Consumes：图元 `Arrow`、`Block`（`tone="accent"`、`hl`、`dashed`、`className`）、`Board`。
- Produces：
  - `src/lib/param-count.ts`，Task 8 也用：
    - `interface ModelConfig { d, layers, vocab, heads, kvHeads, headDim, dFf, gated, tied, norm: 'ln' | 'rms', bias, qkvBias, positions }`；
    - `interface ParamCount { embed, attn, ffn, norm, head, total }`；
    - `attnParamsPerLayer(c)`、`ffnParamsPerLayer(c)`、`countParams(c): ParamCount`、`embedShare(c)`；
    - 6 个配置：`LLAMA2_7B`、`LLAMA3_8B`、`LLAMA32_1B`、`QWEN25_05B`、`GPT2`、`GPT2_MEDIUM`；
    - 格式化：`fmtYi(n)`（1,235,814,400 → `12.36 亿`）、`pct1(x)`（1 位小数的百分数）。
  - `src/lib/tie-block.ts`：`type TieKind = 'untied' | 'tied'`、`TIE_NAME`（`不共享`、`共享`）、`tieConfig(kind)`（Llama 3.2 1B，只改 `tied`）、`interface BarSeg { key: 'we' | 'wu' | 'layers'; label; params; x; w }`、`TB`（几何）、`barSegments(kind)`。
  - `TieBlock`（默认导出）：`<TieBlock kind="untied|tied" />`，输出 `div.tbk[data-tbk=<kind>]`。
    - 方框图：输出矩阵 `g.tbk__mat--wu`，文字是 `W_U（d×V）`，共享时是虚线的 `W_Eᵀ（d×V）`；`g.tbk__layers` 的文字是 `L 层 Transformer`；`g.tbk__mat--we` 的文字是 `W_E（V×d）`。两个矩阵都带 `data-hl="emb"`。共享时多一个 `g.tbk__tie`，标「同一个矩阵」。
    - 参数条：`rect.tbk__seg--we|wu|layers`，前两种带 `data-hl="emb"`；百分数在 `text.tbk__seg-pct`。
    - 读数 `p.tbk__val`：`[data-v="total"]` 是 `14.98 亿` / `12.36 亿`，`[data-v="share"]` 是 `35.1%` / `21.3%`。
    - CSS 前缀 `tbk__`。

- [ ] **Step 1: 写失败的单元测试**

`tests/unit/param-count.test.ts`（新建）：

```ts
import { describe, expect, it } from 'vitest';
import {
  GPT2,
  GPT2_MEDIUM,
  LLAMA2_7B,
  LLAMA32_1B,
  LLAMA3_8B,
  QWEN25_05B,
  attnParamsPerLayer,
  countParams,
  embedShare,
  ffnParamsPerLayer,
  fmtYi,
  pct1,
} from '../../src/lib/param-count';

describe('countParams', () => {
  it('matches the safetensors totals on Hugging Face for six public models', () => {
    // GPT-2 的 safetensors 总数里还有每层一个 1024×1024 的 attention mask 缓冲区，不是参数：137,022,720 − 12 × 1024² = 124,439,808
    expect(countParams(GPT2).total).toBe(124_439_808);
    expect(countParams(GPT2_MEDIUM).total).toBe(354_823_168);
    // Llama 2 7B 的 safetensors 另有 2048 个 F32 的 RoPE 缓冲区
    expect(countParams(LLAMA2_7B).total).toBe(6_738_415_616);
    expect(countParams(LLAMA3_8B).total).toBe(8_030_261_248);
    expect(countParams(LLAMA32_1B).total).toBe(1_235_814_400);
    expect(countParams(QWEN25_05B).total).toBe(494_032_768);
  });

  it('a Llama layer is about 12d² with MHA and 13d² with Llama 3 8B GQA and a 14336 FFN', () => {
    const d2 = 4096 ** 2;
    expect(attnParamsPerLayer(LLAMA2_7B) / d2).toBe(4);
    expect(attnParamsPerLayer(LLAMA3_8B) / d2).toBe(2.5);
    expect(ffnParamsPerLayer(LLAMA3_8B) / d2).toBe(10.5);
    expect((attnParamsPerLayer(LLAMA3_8B) + ffnParamsPerLayer(LLAMA3_8B)) / d2).toBe(13);
  });

  it('biases: GPT-2 has them on every linear layer, Qwen2.5 only on Q, K and V', () => {
    expect(attnParamsPerLayer(GPT2)).toBe(4 * 768 ** 2 + 4 * 768);
    expect(ffnParamsPerLayer(GPT2)).toBe(2 * 768 * 3072 + 3072 + 768);
    expect(attnParamsPerLayer(QWEN25_05B)).toBe(2 * 896 * 896 + 2 * 896 * 128 + 896 + 256);
  });

  it('tying removes exactly V·d parameters and the output head', () => {
    const untied = { ...LLAMA32_1B, tied: false };
    expect(countParams(LLAMA32_1B).head).toBe(0);
    expect(countParams(untied).head).toBe(128256 * 2048);
    expect(countParams(untied).total - countParams(LLAMA32_1B).total).toBe(262_668_288);
    expect(countParams(untied).total).toBe(1_498_482_688);
  });

  it('embedding shares: 21.3% tied and 35.1% untied for Llama 3.2 1B, 13.1% for Llama 3 8B, 27.6% for Qwen2.5-0.5B', () => {
    expect(pct1(embedShare(LLAMA32_1B))).toBe('21.3%');
    expect(pct1(embedShare({ ...LLAMA32_1B, tied: false }))).toBe('35.1%');
    expect(pct1(embedShare(LLAMA3_8B))).toBe('13.1%');
    expect(pct1(embedShare({ ...LLAMA3_8B, tied: true }))).toBe('7.0%');
    expect(pct1(embedShare(QWEN25_05B))).toBe('27.6%');
    expect(fmtYi(1_235_814_400)).toBe('12.36 亿');
  });
});
```

`tests/unit/tie-block.test.tsx`（新建）：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import TieBlock from '../../src/components/viz/TieBlock';
import { TB, barSegments } from '../../src/lib/tie-block';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('barSegments', () => {
  it('splits the bar in proportion to the parameters and fills it exactly', () => {
    for (const kind of ['untied', 'tied'] as const) {
      const segs = barSegments(kind);
      const last = segs[segs.length - 1];
      expect(last.x + last.w).toBeCloseTo(TB.BAR_X1, 1);
      for (let i = 1; i < segs.length; i++) expect(segs[i].x).toBeCloseTo(segs[i - 1].x + segs[i - 1].w, 1);
    }
    expect(barSegments('untied').map((s) => s.key)).toEqual(['we', 'wu', 'layers']);
    expect(barSegments('tied').map((s) => s.key)).toEqual(['we', 'layers']);
    // 不共享时 W_E、W_U 一样大
    const [we, wu] = barSegments('untied');
    expect(we.w).toBe(wu.w);
  });
});

describe('TieBlock', () => {
  it('untied: two separate matrices, 14.98 亿 parameters, 35.1% of them in the two matrices', () => {
    const out = renderToStaticMarkup(<TieBlock kind="untied" />);
    expect(out).toContain('<div class="tbk" data-tbk="untied">');
    expect(out).toContain('>W_U（d×V）</text>');
    expect(out).not.toContain('tbk__tie');
    expect(count(out, /data-hl="emb"/g)).toBe(4);
    expect(out).toContain('总参数 <b data-v="total">14.98 亿</b> · W_E、W_U 共占 <b data-v="share">35.1%</b>');
  });
  it('tied: the output matrix is W_Eᵀ drawn dashed, 12.36 亿 parameters, 21.3% in the embedding', () => {
    const out = renderToStaticMarkup(<TieBlock kind="tied" />);
    expect(out).toContain('>W_Eᵀ（d×V）</text>');
    expect(count(out, /stroke-dasharray="4 3"/g)).toBe(1);
    expect(out).toContain('class="tbk__tie"');
    expect(count(out, /data-hl="emb"/g)).toBe(3);
    expect(out).toContain('总参数 <b data-v="total">12.36 亿</b> · W_E 占 <b data-v="share">21.3%</b>');
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/param-count.test.ts tests/unit/tie-block.test.tsx`
Expected：两个文件都因为找不到 `../../src/lib/param-count`（和 `tie-block`、`TieBlock`）报错，`Test Files  2 failed (2)`。

- [ ] **Step 3: 实现参数计数**

`src/lib/param-count.ts`（新建）：

```ts
/**
 * 从模型配置数参数：weight-tying 的图和 params-flops 的可调图共用。
 * 和 Hugging Face 上的 safetensors 总数逐个对得上（见单元测试）；不含 GPT-2 里那种不是参数的 attention mask 缓冲区。
 */

export interface ModelConfig {
  /** hidden 维度 d */
  d: number;
  layers: number;
  vocab: number;
  heads: number;
  kvHeads: number;
  /** 每个 head 的维度，通常是 d / heads */
  headDim: number;
  /** FFN 的隐藏维度 */
  dFf: number;
  /** SwiGLU 这类门控 FFN（3 个矩阵）；否则是 2 个矩阵 */
  gated: boolean;
  /** 输出矩阵和输入嵌入共享（weight tying） */
  tied: boolean;
  /** 'ln' 是带 β 的 LayerNorm（每个 2d 个参数），'rms' 是 RMSNorm（d 个） */
  norm: 'ln' | 'rms';
  /** 所有线性层都带偏置（GPT-2） */
  bias: boolean;
  /** 只有 Q、K、V 投影带偏置（Qwen2.5） */
  qkvBias: boolean;
  /** 学出来的绝对位置嵌入有几个位置（GPT-2 是 1024）；用 RoPE 的模型是 0 */
  positions: number;
}

export interface ParamCount {
  /** token 嵌入（加上位置嵌入） */
  embed: number;
  /** 所有层的 attention：Q、K、V、O 投影（含偏置） */
  attn: number;
  /** 所有层的 FFN（含偏置） */
  ffn: number;
  /** 所有 norm 的 γ（和 β），包括最后一个 */
  norm: number;
  /** 输出矩阵 W_U；共享时是 0 */
  head: number;
  total: number;
}

/** 一层 attention 的参数：Q 和 O 是 d × (heads·headDim)，K、V 各是 d × (kvHeads·headDim) */
export function attnParamsPerLayer(c: ModelConfig): number {
  const q = c.heads * c.headDim;
  const kv = c.kvHeads * c.headDim;
  const weights = 2 * c.d * q + 2 * c.d * kv;
  const bias = c.bias ? q + 2 * kv + c.d : c.qkvBias ? q + 2 * kv : 0;
  return weights + bias;
}

/** 一层 FFN 的参数：门控是 3 个 d × dFf 的矩阵，否则 2 个 */
export function ffnParamsPerLayer(c: ModelConfig): number {
  const mats = c.gated ? 3 : 2;
  const bias = c.bias ? (mats - 1) * c.dFf + c.d : 0;
  return mats * c.d * c.dFf + bias;
}

export function countParams(c: ModelConfig): ParamCount {
  const normOne = c.norm === 'ln' ? 2 * c.d : c.d;
  const embed = c.vocab * c.d + c.positions * c.d;
  const attn = c.layers * attnParamsPerLayer(c);
  const ffn = c.layers * ffnParamsPerLayer(c);
  const norm = (2 * c.layers + 1) * normOne;
  const head = c.tied ? 0 : c.vocab * c.d;
  return { embed, attn, ffn, norm, head, total: embed + attn + ffn + norm + head };
}

/** 嵌入矩阵（共享时一个，不共享时两个）占总参数的比例 */
export function embedShare(c: ModelConfig): number {
  const p = countParams(c);
  return (c.vocab * c.d * (c.tied ? 1 : 2)) / p.total;
}

/** 公开模型的配置（来自各自 Hugging Face 仓库的 config.json） */
export const LLAMA2_7B: ModelConfig = { d: 4096, layers: 32, vocab: 32000, heads: 32, kvHeads: 32, headDim: 128, dFf: 11008, gated: true, tied: false, norm: 'rms', bias: false, qkvBias: false, positions: 0 };
export const LLAMA3_8B: ModelConfig = { d: 4096, layers: 32, vocab: 128256, heads: 32, kvHeads: 8, headDim: 128, dFf: 14336, gated: true, tied: false, norm: 'rms', bias: false, qkvBias: false, positions: 0 };
export const LLAMA32_1B: ModelConfig = { d: 2048, layers: 16, vocab: 128256, heads: 32, kvHeads: 8, headDim: 64, dFf: 8192, gated: true, tied: true, norm: 'rms', bias: false, qkvBias: false, positions: 0 };
export const QWEN25_05B: ModelConfig = { d: 896, layers: 24, vocab: 151936, heads: 14, kvHeads: 2, headDim: 64, dFf: 4864, gated: true, tied: true, norm: 'rms', bias: false, qkvBias: true, positions: 0 };
export const GPT2: ModelConfig = { d: 768, layers: 12, vocab: 50257, heads: 12, kvHeads: 12, headDim: 64, dFf: 3072, gated: false, tied: true, norm: 'ln', bias: true, qkvBias: false, positions: 1024 };
export const GPT2_MEDIUM: ModelConfig = { ...GPT2, d: 1024, layers: 24, heads: 16, kvHeads: 16, dFf: 4096 };

/** 参数个数写成「亿」，保留 2 位小数：1,235,814,400 → 12.36 亿 */
export const fmtYi = (n: number): string => `${(n / 1e8).toFixed(2)} 亿`;

/** 比例写成百分数，保留 1 位小数 */
export const pct1 = (x: number): string => `${(x * 100).toFixed(1)}%`;
```

- [ ] **Step 4: 实现图的数据和组件**

`src/lib/tie-block.ts`（新建）：

```ts
/**
 * weight-tying「图示」：不共享和共享两种写法的方框图，以及 Llama 3.2 1B 的参数构成条。
 * 共享时输出矩阵就是 W_Eᵀ，不再单独占参数；不共享时同一个配置多出 V·d 个参数。
 */
import { LLAMA32_1B, countParams, type ModelConfig } from './param-count';

export type TieKind = 'untied' | 'tied';

export const TIE_NAME: Record<TieKind, string> = { untied: '不共享', tied: '共享' };

/** 图里用的配置：Llama 3.2 1B 本来就是共享的；「不共享」是同一个配置把 tied 改成 false */
export const tieConfig = (kind: TieKind): ModelConfig => ({ ...LLAMA32_1B, tied: kind === 'tied' });

export interface BarSeg {
  key: 'we' | 'wu' | 'layers';
  label: string;
  params: number;
  /** 起点和宽度（像素） */
  x: number;
  w: number;
}

/** 方框图和参数条的几何（SVG 坐标，y 向下，输入在底部） */
export const TB = {
  W: 240,
  H: 196,
  CX: 110,
  BW: 116,
  /** 输出矩阵、各层、输入嵌入三个方块的顶边 y 和高 */
  WU_Y: 24,
  WU_H: 22,
  LAYERS_Y: 76,
  LAYERS_H: 36,
  WE_Y: 142,
  WE_H: 22,
  /** 共享时右边那条「同一个矩阵」的连线的 x */
  TIE_X: 186,
  /** 参数条 */
  BAR_W: 240,
  BAR_H: 58,
  BAR_X0: 8,
  BAR_X1: 232,
  BAR_Y: 20,
  BAR_T: 14,
} as const;

/** 参数条的三段：W_E、W_U（共享时没有）、其余所有层；宽度正比于参数量，保留 2 位小数 */
export function barSegments(kind: TieKind): BarSeg[] {
  const c = tieConfig(kind);
  const p = countParams(c);
  const vd = c.vocab * c.d;
  const parts: Omit<BarSeg, 'x' | 'w'>[] = [
    { key: 'we', label: 'W_E', params: vd },
    ...(kind === 'untied' ? [{ key: 'wu' as const, label: 'W_U', params: vd }] : []),
    { key: 'layers', label: '各层', params: p.total - vd * (kind === 'untied' ? 2 : 1) },
  ];
  const span = TB.BAR_X1 - TB.BAR_X0;
  let x = TB.BAR_X0;
  return parts.map((s) => {
    const w = Number(((s.params / p.total) * span).toFixed(2));
    const seg = { ...s, x: Number(x.toFixed(2)), w };
    x += w;
    return seg;
  });
}
```

`src/components/viz/TieBlock.tsx`（新建）：

```tsx
import { countParams, embedShare, fmtYi, pct1 } from '../../lib/param-count';
import { TB, TIE_NAME, barSegments, tieConfig, type TieKind } from '../../lib/tie-block';
import { Arrow } from './primitives/Arrow';
import { Block } from './primitives/Block';
import { Board } from './primitives/Board';

interface Props {
  kind: TieKind;
}

const WHERE: Record<TieKind, string> = {
  untied: '输入嵌入 W_E 和输出矩阵 W_U 是两个矩阵，各有 V×d 个参数',
  tied: '输出矩阵就是 W_E 的转置，只有一个 V×d 的矩阵',
};

/**
 * 不共享或共享的方框图（由下往上：token id → W_E → L 层 → W_U → logits），下面是 Llama 3.2 1B 配置的参数构成条。
 * 联动 key：emb（W_E、W_U 两个方块和参数条里的嵌入矩阵）。
 */
export default function TieBlock({ kind }: Props) {
  const c = tieConfig(kind);
  const total = countParams(c).total;
  const segs = barSegments(kind);
  const { CX, BW, WU_Y, WU_H, LAYERS_Y, LAYERS_H, WE_Y, WE_H, TIE_X, H } = TB;
  const left = CX - BW / 2;
  const right = CX + BW / 2;
  const tied = kind === 'tied';
  return (
    <div className="tbk" data-tbk={kind}>
      <Board width={TB.W} height={H} label={`${TIE_NAME[kind]}：${WHERE[kind]}`} framed={false}>
        <text className="tbk__io" x={CX} y={9} textAnchor="middle">logits（V 维）</text>
        <Arrow x1={CX} y1={WU_Y} x2={CX} y2={14} />
        <Block x={left} y={WU_Y} w={BW} h={WU_H} tone="accent" hl="emb" dashed={tied} label={tied ? 'W_Eᵀ（d×V）' : 'W_U（d×V）'} className="tbk__mat tbk__mat--wu" />
        <Arrow x1={CX} y1={LAYERS_Y} x2={CX} y2={WU_Y + WU_H} />
        <Block x={left} y={LAYERS_Y} w={BW} h={LAYERS_H} label="L 层 Transformer" className="tbk__layers" />
        <Arrow x1={CX} y1={WE_Y} x2={CX} y2={LAYERS_Y + LAYERS_H} />
        <Block x={left} y={WE_Y} w={BW} h={WE_H} tone="accent" hl="emb" label="W_E（V×d）" className="tbk__mat tbk__mat--we" />
        <Arrow x1={CX} y1={H - 14} x2={CX} y2={WE_Y + WE_H} />
        <text className="tbk__io" x={CX} y={H - 3} textAnchor="middle">token id（查表取一行）</text>
        {tied && (
          <g className="tbk__tie">
            <path d={`M ${right + 3} ${WE_Y + WE_H / 2} H ${TIE_X} V ${WU_Y + WU_H / 2} H ${right + 3}`} />
            <text className="tbk__tie-label" x={TIE_X + 5} y={(WU_Y + WE_Y + WE_H) / 2} dominantBaseline="central">
              <tspan x={TIE_X + 5} dy="-0.6em">同一个</tspan>
              <tspan x={TIE_X + 5} dy="1.2em">矩阵</tspan>
            </text>
          </g>
        )}
      </Board>
      <Board width={TB.BAR_W} height={TB.BAR_H} label={`Llama 3.2 1B 的配置${tied ? '' : '改成不共享'}：${segs.map((s) => `${s.label} ${pct1(s.params / total)}`).join('，')}`} framed={false}>
        {segs.map((s) => (
          <g key={s.key}>
            <text className="tbk__seg-name" x={s.x + s.w / 2} y={TB.BAR_Y - 5} textAnchor="middle">{s.label}</text>
            <rect className={`tbk__seg tbk__seg--${s.key}`} x={s.x} y={TB.BAR_Y} width={s.w} height={TB.BAR_T} data-hl={s.key === 'layers' ? undefined : 'emb'} />
            <text className="tbk__seg-pct" x={s.x + s.w / 2} y={TB.BAR_Y + TB.BAR_T + 11} textAnchor="middle">{pct1(s.params / total)}</text>
          </g>
        ))}
      </Board>
      <p className="tbk__val">
        总参数 <b data-v="total">{fmtYi(total)}</b> · {tied ? 'W_E 占' : 'W_E、W_U 共占'} <b data-v="share">{pct1(embedShare(c))}</b>
      </p>
    </div>
  );
}
```

Run: `npx vitest run tests/unit/param-count.test.ts tests/unit/tie-block.test.tsx`
Expected：`Tests  8 passed (8)`。

- [ ] **Step 5: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- weight-tying：不共享和共享的方框图与参数构成条（TieBlock，Compare 面板） ---------- */
.tbk .viz-svg { max-width: 260px; margin: 4px auto; }
.viz-svg .tbk__io, .viz-svg .tbk__seg-name, .viz-svg .tbk__seg-pct { font-size: 9px; fill: var(--text-2); }
.viz-svg .tbk__mat .viz-block__label, .viz-svg .tbk__layers .viz-block__label { font-size: 10px; }
.tbk__tie path { fill: none; stroke: var(--accent); stroke-width: 1.2; stroke-dasharray: 3 2; }
.viz-svg .tbk__tie-label { font-size: 9px; fill: var(--accent); }
.tbk__seg { fill: var(--viz-muted); fill-opacity: 0.6; }
.tbk__seg--we, .tbk__seg--wu { fill: var(--accent); fill-opacity: 0.85; }
.tbk__seg--wu { fill-opacity: 0.5; }
.tbk__val { margin: 0; font-size: 0.75rem; text-align: center; }
.tbk__val b { color: var(--accent); }
```

- [ ] **Step 6: 确认测试抓得住典型的错误**

每次只做一处改动（原文在文件里恰好出现一次），跑 `npx vitest run tests/unit/param-count.test.ts tests/unit/tie-block.test.tsx`，看完改回去：

1. 共享时还把输出矩阵算一遍（`src/lib/param-count.ts`）：把 `  const head = c.tied ? 0 : c.vocab * c.d;` 改成 `  const head = c.vocab * c.d;`。Expected：`4 failed | 4 passed`。
2. GQA 时 K、V 按 query head 数算（`src/lib/param-count.ts`）：把 `  const kv = c.kvHeads * c.headDim;` 改成 `  const kv = c.heads * c.headDim;`。Expected：`7 failed | 1 passed`。只有 Llama 2 7B 和 GPT-2 这种 MHA 模型不受影响，所以几乎每个测试都失败。
3. 每层只数一个 norm（`src/lib/param-count.ts`）：把 `  const norm = (2 * c.layers + 1) * normOne;` 改成 `  const norm = (c.layers + 1) * normOne;`。Expected：`2 failed | 6 passed`（`matches the safetensors totals …` 和 `tying removes exactly V·d …`）。norm 的参数只占总数的十万分之几，比例和图的读数都看不出来，只有精确的总数能抓到。

恢复后再跑一次，`Tests  8 passed (8)`。

- [ ] **Step 7: README**

`README.md`，「各知识点的图」那一组，在 `DepthMix` 之后加一条：

原文：

```markdown
  - 主色方块（`tone="accent"` 的 `Block`）上的文字由
```

改成：

```markdown
  - `TieBlock`（weight-tying 的 Compare 面板，静态）：`<TieBlock kind="untied|tied" />`，上面是 token id → W_E → 各层 → W_U → logits 的方框图（共享时输出矩阵画成虚线的 W_Eᵀ），下面是 Llama 3.2 1B 配置的参数构成条，几何在 `src/lib/tie-block.ts`。参数量由 `src/lib/param-count.ts` 的 `countParams` 从模型配置算出，和 Hugging Face 上 6 个公开模型的总数逐个对得上；params-flops 的可调图也用它。
  - 主色方块（`tone="accent"` 的 `Block`）上的文字由
```

- [ ] **Step 8: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  326 passed (326)`；pytest `101 passed`；`22 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`273 passed`、`11 skipped`（E2E 不变）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 9: 提交**

```bash
git add src/lib/param-count.ts src/lib/tie-block.ts src/components/viz/TieBlock.tsx tests/unit/param-count.test.ts tests/unit/tie-block.test.tsx src/styles/viz.css README.md
git commit -m "feat: parameter counting from a model config and the weight-tying figure"
```

---
### Task 7: weight-tying 知识点（两个 Compare 面板 + E2E）

**推荐模型：** cheap（内容完整，照抄）

**Files:**
- Create: `tests/e2e/weight-tying.spec.ts`
- Create: `src/content/topics/transformer/weight-tying.mdx`
- Modify: `src/content/topics/transformer/residual-stream.mdx`（`related`）、`README.md`

**Interfaces:**
- Consumes：Task 6 的 `TieBlock`（`@/components/viz/TieBlock`）；`Compare`、`ComparePanel`。
- Produces：
  - 页面 `/transformer/weight-tying/`，章节是 直觉 / 图示 / 推导，没有手撕。
  - 4 道题：`weight-tying-what`（概念）、`weight-tying-compare`（对比）、`weight-tying-scale`（计算）、`weight-tying-tradeoff`（开放）。论文 8 篇（7 篇 arXiv，1 篇是 Elhage et al. 的网页）。
  - Compare：
    - 面板名 `不共享`、`共享`，箭头文字 `W_U = W_Eᵀ`；
    - 维度表 3 列，第 1 列「嵌入相关的参数」是 `key: true`、`hl: 'emb'`；
    - `corner="写法"`、`mobile="stack"`。
  - `related: [residual-stream]`（Task 9 再加 params-flops）；residual-stream 变成 `[norm-placement, hyper-connections-attnres, weight-tying]`。

- [ ] **Step 1: 写失败的 E2E**

`tests/e2e/weight-tying.spec.ts`（新建）：

```ts
import { expect, test } from '@playwright/test';
import { expectFiguresFit, point } from './viz-helpers';

const URL = 'transformer/weight-tying/';

test('untied: W_E and W_U, 14.98 亿 parameters; tied: the output matrix is W_Eᵀ, 12.36 亿', async ({ page }) => {
  await page.goto(URL);
  const fig = page.locator('figure.cmp');
  await expect(fig.locator('.cmp__name')).toHaveText(['不共享', '共享']);
  await expect(fig.locator('.cmp__from')).toHaveText(['W_U = W_Eᵀ']);
  await expect(fig.locator('thead th.cmp__key')).toHaveText('嵌入相关的参数');
  const untied = fig.locator('[data-cmp-panel="不共享"]');
  const tied = fig.locator('[data-cmp-panel="共享"]');
  await expect(untied.locator('.tbk__mat .viz-block__label')).toHaveText(['W_U（d×V）', 'W_E（V×d）']);
  await expect(tied.locator('.tbk__mat .viz-block__label')).toHaveText(['W_Eᵀ（d×V）', 'W_E（V×d）']);
  await expect(untied.locator('.tbk__tie')).toHaveCount(0);
  await expect(tied.locator('.tbk__tie')).toContainText('同一个矩阵');
  await expect(untied.locator('.tbk__seg')).toHaveCount(3);
  await expect(tied.locator('.tbk__seg')).toHaveCount(2);
  await expect(untied.locator('.tbk__seg-pct')).toHaveText(['17.5%', '17.5%', '64.9%']);
  await expect(tied.locator('.tbk__seg-pct')).toHaveText(['21.3%', '78.7%']);
  await expect(untied.locator('[data-v="total"]')).toHaveText('14.98 亿');
  await expect(untied.locator('[data-v="share"]')).toHaveText('35.1%');
  await expect(tied.locator('[data-v="total"]')).toHaveText('12.36 亿');
  await expect(tied.locator('[data-v="share"]')).toHaveText('21.3%');
  // 这一页没有手撕；对比题链回图示
  await expect(page.locator('figure.ac')).toHaveCount(0);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
});

test('the embedding column lights up the vocabulary-sized matrices and their segments in both panels', async ({ page }, info) => {
  await page.goto(URL);
  await point(page.locator('figure.cmp tbody td[data-hl="emb"]').first(), info.project.name === 'mobile');
  await expect(page.locator('[data-cmp-panel="不共享"] [data-hl-on]')).toHaveCount(4);
  await expect(page.locator('[data-cmp-panel="共享"] [data-hl-on]')).toHaveCount(3);
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveCount(2);
  await expect(page.locator('.tbk__layers[data-hl-on], .tbk__seg--layers[data-hl-on]')).toHaveCount(0);
});

test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});
```

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/weight-tying.spec.ts`
Expected：`22 page(s) built`；页面还不存在，`6 failed`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 2: 写页面**

`src/content/topics/transformer/weight-tying.mdx`（新建）：

```mdx
---
title: Weight Tying 与 Embedding 设计
module: transformer
order: 10
summary: 输入嵌入 W_E 把 token 变成向量，输出矩阵 W_U 把最后的 hidden state 变成 logits，两者形状互为转置。weight tying 让它们共用一个矩阵，省下 V·d 个参数；小模型里这能占到总参数的一成以上，大模型多数不共享
keyPoints:
  - 输入嵌入 $W_E \in \mathbb R^{V\times d}$ 按 token id 取一行；输出矩阵 $W_U \in \mathbb R^{d\times V}$ 把最后的 hidden state 乘成 $V$ 个 logits。weight tying 取 $W_U = W_E^\top$，省下 $V\cdot d$ 个参数
  - Press & Wolf（1608.05859）：输出矩阵本身就是合格的词向量；他们建议共享，多种语言模型的 perplexity 明显下降，翻译模型能缩到原来的一半以下而效果不变。原始 Transformer 也共享，并在嵌入层把权重乘上 $\sqrt{d_{\text{model}}}$（论文没给理由）
  - 训练时，不共享的输入嵌入每步只更新本批出现的 token 那几行，输出矩阵每步每行都更新；共享后每行每步都更新，而且大多数行只收到输出端的梯度
  - 小模型的嵌入占比大，所以常共享：Llama 3.2 1B 共享后嵌入占 21.3%（不共享时两个矩阵要占 35.1%），Qwen2.5 的 0.5B、1.5B、3B 共享，7B 起不共享
  - 代价：2603.26663 发现共享的矩阵更像输出矩阵而不像输入嵌入，因为训练早期输出端的梯度占主导；早期层因此对残差流的贡献变差。这有助于解释为什么规模大了共享反而会伤效果
stats:
  - { value: "21.3%", label: "Llama 3.2 1B（共享）的嵌入矩阵占总参数的比例" }
  - { value: "35.1%", label: "同一个配置不共享时，两个矩阵合起来的占比" }
  - { value: "13.1%", label: "Llama 3 8B（不共享）两个矩阵合起来的占比" }
questions:
  - id: weight-tying-what
    type: 概念
    q: 什么是 weight tying？为什么输入嵌入和输出矩阵可以共用一个？
    a: |
      **两个矩阵。** 语言模型的两头各有一个和词表一样大的矩阵：
      - 输入嵌入 $W_E \in \mathbb R^{V\times d}$：token id 为 $t$ 时取第 $t$ 行，作为残差流的起点；
      - 输出矩阵 $W_U \in \mathbb R^{d\times V}$：最后一层（再过一个 norm）的 hidden state $h$ 乘上 $W_U$，得到 $V$ 个 logits，第 $v$ 个是 $h$ 和 $W_U$ 第 $v$ 列的内积。

      两者形状互为转置，每个 token 都对应一个 $d$ 维向量。weight tying 就是取 $W_U = W_E^\top$：token $v$ 的输入向量和输出向量是同一个。

      **为什么可以。** Press & Wolf（1608.05859）研究了输出矩阵，发现它本身就是合格的词向量（他们在 Simlex999 等词语相似度评测上检验过）。他们建议共享这两个矩阵：
      - 在多种神经网络语言模型上，他们的方法让 perplexity 明显下降；
      - 翻译模型能缩到原来的一半以下，效果不变；
      - 分析更新规则后发现，共享的矩阵演化得更像不共享时的输出矩阵，而不像输入嵌入。

      Inan et al.（1611.01462）从另一个角度推出同样的做法：按 one-hot 目标训练时，每个词作为输入和作为输出被孤立地表示，信息没用全、参数也多；他们提出的损失框架推导出应该把输入嵌入和输出投影绑在一起，在 Penn Treebank 上取得了当时最好的结果。原始 Transformer（1706.03762，3.4 节）沿用了这个做法：编码器、解码器的嵌入层和 softmax 前的线性层共用一个矩阵。

      追问：共享以后，「直接路径」有什么特别？token 嵌入不经过任何层、直接走到输出矩阵的那一项是 $W_E W_U$，Elhage et al. 指出它只能影响二元统计（当前 token 后面接什么），比如「Barack」后面常接「Obama」。共享后它变成 $W_E W_E^\top$（忽略最后的 norm），是对称矩阵：a 后面接 b 的打分和 b 后面接 a 一样，对角线 $\|e_a\|^2$ 还总是正的，偏向重复当前 token。真实的二元统计并不对称，同一个词也很少连着出现两次，所以这些都得靠各层去纠正。（这一段是推论，不是论文里的结论。）
  - id: weight-tying-compare
    type: 对比
    q: 共享和不共享，在参数量和训练时的更新上有什么区别？哪些模型共享？
    a: |
      **参数量。** 不共享：$W_E$、$W_U$ 各 $V\cdot d$，共 $2Vd$；共享：只有 $Vd$。以 Llama 3.2 1B 的配置为例（$V = 128256$、$d = 2048$，16 层）：
      - $Vd = 262{,}668{,}288$；
      - 共享（它本来的样子）：总参数 1,235,814,400，嵌入矩阵占 21.3%；
      - 改成不共享：总参数 1,498,482,688，两个矩阵合起来占 35.1%。

      **每步更新哪些行。** Press & Wolf 分析过更新规则：
      - 不共享：输入嵌入每步只更新当前输入的 token 那一行，罕见词的向量很少被更新；输出矩阵的 softmax 梯度每步都落到所有行上；
      - 共享：每一行每一步都更新。不是当前输入的那些行只收到输出端的梯度，和不共享时的输出矩阵一样；当前输入那一行收到两份，输出端那份很小，以输入端为主。所以整个矩阵更像输出矩阵。

      **谁在用。**
      - 共享：Llama 3.2 1B；Qwen2.5 的 0.5B、1.5B、3B；Gemma（技术报告说是为了减小模型），2B 的嵌入占 20.9%；
      - 不共享：Llama 2 7B、Llama 3 8B；Qwen2.5 的 7B 到 72B。

      规律是模型越小越倾向共享：嵌入的大小只取决于 $V$ 和 $d$，层数一多，它占的比例就小了。Llama 3 8B 不共享，两个矩阵合起来也只占 13.1%；共享的话只能把总参数减少 6.5%。
  - id: weight-tying-scale
    type: 计算
    q: 原始 Transformer 在嵌入层把共享的矩阵乘上 $\sqrt{d_{\text{model}}}$。设 $d = 512$，如果按「logits 的量级是 1」来初始化这个矩阵，嵌入向量多大？乘上 $\sqrt d$ 以后呢？为什么要乘？
    a: |
      **论文怎么说。** 1706.03762 的 3.4 节只写了「在嵌入层，把这些权重乘上 $\sqrt{d_{\text{model}}}$」，没有给理由。下面是常见的解释（推论，不是论文的说法）。

      **按输出端初始化。** 最后的 hidden state $h$ 经过 norm，每维的 RMS 约为 1。logit $z_v = \sum_{i=1}^{d} h_i w_{v,i}$；如果 $w_{v,i}$ 独立、标准差为 $\sigma$，那么 $\mathrm{Var}(z_v) \approx d\sigma^2$。要让 logits 的标准差约为 1，取
      $$\sigma = \frac{1}{\sqrt d} = \frac{1}{\sqrt{512}} \approx 0.0442$$

      **同一个矩阵当输入嵌入。** 嵌入向量每维的 RMS 也是 0.0442。原始 Transformer 把嵌入和正弦位置编码相加，位置编码每一对维度是 $(\sin\theta, \cos\theta)$，平方和为 1，所以每维的 RMS 是 $1/\sqrt2 \approx 0.707$。不缩放的话，位置编码是嵌入的 $0.707 / 0.0442 = 16$ 倍（正好是 $\sqrt{512/2}$），token 本身的信息几乎被淹没。

      **乘上 $\sqrt d \approx 22.6$。** 嵌入每维的 RMS 变成 $0.0442 \times 22.6 = 1$，和位置编码同一个量级。

      共享带来了这个矛盾：输出端希望元素小（logits 不能太大），输入端希望向量和残差流里其他东西一样大。乘一个常数就能同时满足两头。不共享时，两个矩阵各自初始化，就没有这个问题。
  - id: weight-tying-tradeoff
    type: 开放
    q: 为什么小模型常共享、大模型多数不共享？共享除了省参数，还有什么代价？
    a: |
      **省下的比例差很多。** 嵌入矩阵的大小只取决于 $V$ 和 $d$：
      - Qwen2.5-0.5B（$V = 151936$、$d = 896$，共享）：嵌入占 27.6%；
      - Gemma 2B（$V = 256128$、$d = 2048$，共享）：嵌入占 20.9%；
      - Llama 3.2 1B（共享）：21.3%，不共享时两个矩阵要占 35.1%；
      - Llama 3 8B（不共享）：两个矩阵合起来 13.1%，共享只能省 6.5%。

      词表越来越大（Llama 3 是 128256，Gemma 是 256128），小模型不共享的话，三分之一的参数都在两头。共享省下的参数可以拿去加层、加宽。

      **共享的代价。** 2603.26663 比较了共享和不共享的模型：
      - 共享的矩阵和不共享模型的输出矩阵更接近，而不是和输入嵌入接近：它主要是为预测输出而塑造的；
      - 原因是训练早期输出端的梯度占主导；
      - 用 tuned lens 分析，早期层的计算因此受损，对残差流的贡献变差；
      - 训练时把输入端的梯度放大，偏差就减小，说明原因确实在梯度不平衡上。

      作者认为这有助于解释为什么规模大了共享会伤效果，也提醒训练小模型时要注意：小模型里嵌入占的参数最多，正是最想共享的时候。

      **怎么选。**
      - 参数预算紧、词表大：共享，同时可以考虑放大输入端的梯度这类修正；
      - 参数预算宽：不共享，两头各自学，多出来的参数占比不大；
      - 输入和输出的需求本来就不一样：输入嵌入要给第一层提供好用的表示，输出矩阵要把最后的 hidden state 分到 $V$ 类。Elhage et al. 也提醒，虽然 $W_U$ 常被叫作「反嵌入」，但不应该指望它是 $W_E$ 的逆。
related: [residual-stream]
papers:
  - { title: "Using the Output Embedding to Improve Language Models", arxiv: "1608.05859", year: 2016 }
  - { title: "Tying Word Vectors and Word Classifiers: A Loss Framework for Language Modeling", arxiv: "1611.01462", year: 2016 }
  - { title: "Attention Is All You Need", arxiv: "1706.03762", year: 2017 }
  - { title: "A Mathematical Framework for Transformer Circuits", url: "https://transformer-circuits.pub/2021/framework/index.html", year: 2021 }
  - { title: "Gemma: Open Models Based on Gemini Research and Technology", arxiv: "2403.08295", year: 2024 }
  - { title: "The Llama 3 Herd of Models", arxiv: "2407.21783", year: 2024 }
  - { title: "Qwen2.5 Technical Report", arxiv: "2412.15115", year: 2024 }
  - { title: "Weight Tying Biases Token Embeddings Towards the Output Space", arxiv: "2603.26663", year: 2026 }
reviewed: false
updated: 2026-12-15
---
import Compare from '@/components/compare/Compare.astro';
import ComparePanel from '@/components/compare/ComparePanel.astro';
import TieBlock from '@/components/viz/TieBlock';

## 直觉

模型的入口和出口各有一本「词典」：入口那本按 token 查出一个向量，出口那本拿最后的 hidden state 和每个词条比相似度，越像的 token 概率越高。两本词典的词条一一对应，形状也一样。weight tying 的想法很直接：干脆用同一本。

好处是省一半的地方，而且出口那本每一步都被所有词条的梯度翻一遍，学得比入口那本充分，入口直接拿来用不吃亏。坏处是一本词典要同时服务两种用途：入口要的是「给下一层好用的表示」，出口要的是「方便分类」，两者不完全一样，共享以后出口的需求占了上风。

<mark>共享：$W_U = W_E^\top$，省 $V\cdot d$ 个参数；小模型里嵌入占比大，所以常共享，大模型多数不共享。</mark>

## 图示

<Compare
  label="不共享和共享：输出矩阵和参数构成"
  legend={[
    { tone: 'accent', label: '和词表一样大的矩阵' },
    { tone: 'muted', label: '其余各层' },
  ]}
  legendNote="参数条按 Llama 3.2 1B 的配置算"
  corner="写法"
  mobile="stack"
  columns={[
    { label: '嵌入相关的参数', key: true, hl: 'emb' },
    { label: '每步更新哪些行' },
    { label: '例子' },
  ]}
  rows={[
    { name: '不共享', cells: ['$2Vd$，占 35.1%', '$W_E$：本批出现的 token；$W_U$：每一行', 'Llama 3 8B、Qwen2.5 7B 起'] },
    { name: '共享', cells: ['$Vd$，占 21.3%', '每一行，大多只来自输出端', 'Llama 3.2 1B、Gemma'] },
  ]}
>
  <ComparePanel name="不共享" note="W_E、W_U 是两个矩阵">
    <TieBlock kind="untied" />
  </ComparePanel>
  <ComparePanel name="共享" note="输出矩阵就是 W_E 的转置" from="W_U = W_Eᵀ">
    <TieBlock kind="tied" />
  </ComparePanel>
  <Fragment slot="caption">

由下往上：token id 在 $W_E$ 里查出一行，经过 $L$ 层，最后乘上输出矩阵得到 $V$ 个 logits。共享时输出矩阵画成虚线，它就是 $W_E^\top$，不另占参数。下面的参数条都按 Llama 3.2 1B 的配置算（$V = 128256$、$d = 2048$、16 层）：它本来就共享，总参数 12.36 亿，嵌入占 21.3%；把同一个配置改成不共享，总参数变成 14.98 亿，两个矩阵合起来占 35.1%。电脑上把鼠标移到表格的「嵌入相关的参数」一列上（手机上点一下），两边的词表矩阵和参数条里对应的段会一起高亮。

  </Fragment>
</Compare>

## 推导

**参数量。** 每层的参数和词表无关；嵌入相关的参数是

$$
P_{\text{emb}} = \begin{cases} 2Vd & \text{不共享} \\ Vd & \text{共享} \end{cases}
$$

Llama 3.2 1B：$V = 128256$、$d = 2048$，$Vd = 262{,}668{,}288$。16 层每层 attention $10{,}485{,}760$（32 个 query head、8 个 KV head，每个 head 64 维）、FFN $3 \cdot 2048 \cdot 8192 = 50{,}331{,}648$、两个 RMSNorm $4096$，再加最后一个 norm：

$$1{,}235{,}814{,}400 = 262{,}668{,}288 + 16 \times 60{,}821{,}504 + 2048$$

和 Hugging Face 上的总数一致。嵌入占 $262{,}668{,}288 / 1{,}235{,}814{,}400 = 21.3\%$。

**梯度。** 设输入 token 是 $t$，目标是 $o$，softmax 输出 $p$。损失对输出矩阵第 $v$ 列的梯度是 $(p_v - \mathbb 1[v = o])\,h$：每一列都非零。对输入嵌入的梯度只落在第 $t$ 行。共享后第 $v$ 行的梯度是两者之和：

- $v \ne t$：只有输出端那一项；
- $v = t$：输出端那一项乘的是 $p_t$（模型给「重复当前 token」的概率），通常很小，以输入端为主。

所以共享的矩阵大部分时候在按输出矩阵的方式更新。2603.26663 进一步发现训练早期输出端的梯度占主导，共享的矩阵最终更像输出矩阵。

**为什么要乘 $\sqrt d$。** 输出端：$h$ 每维的 RMS 约为 1，元素标准差为 $\sigma$ 时 logit 的方差约 $d\sigma^2$，要它约为 1 就得 $\sigma = 1/\sqrt d$。同一个矩阵到了输入端，嵌入每维的 RMS 只有 $1/\sqrt d$，而正弦位置编码每维的 RMS 是 $1/\sqrt 2$，是嵌入的 $\sqrt{d/2}$ 倍（$d = 512$ 时是 16 倍）。乘上 $\sqrt d$ 正好拉回 1。这是常见的解释，原论文没有写理由。
```

- [ ] **Step 3: 把 weight-tying 加进 residual-stream 的 `related`**

`src/content/topics/transformer/residual-stream.mdx`：

原文：

```mdx
related: [norm-placement, hyper-connections-attnres]
```

改成：

```mdx
related: [norm-placement, hyper-connections-attnres, weight-tying]
```

- [ ] **Step 4: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/weight-tying.spec.ts`
Expected：`23 page(s) built`；`6 passed`。

- [ ] **Step 5: README**

`README.md`，「联动高亮」那一条，在 hyper-connections-attnres 的 key 后面加上本页的：

原文：

```markdown
`depth`（AttnRes 的深度矩阵和 softmax 那一行）。
```

改成：

```markdown
`depth`（AttnRes 的深度矩阵和 softmax 那一行）；weight-tying 的 `emb`（两种写法里和词表一样大的矩阵、参数条里对应的段和表格的「嵌入相关的参数」一列）。
```

- [ ] **Step 6: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  326 passed (326)`；pytest `101 passed`；`23 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`281 passed`、`11 skipped`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 7: 人工看一遍**

`npm run preview`，打开 `http://localhost:4399/transformer/weight-tying/`：
- 1280 宽：
  - 两个面板并排，箭头文字 `W_U = W_Eᵀ` 不换行；
  - 方框图由下往上依次是「token id（查表取一行）」、`W_E（V×d）`、`L 层 Transformer`、输出矩阵、「logits（V 维）」；
  - 共享面板的输出矩阵是虚线框，右边的连线和「同一个矩阵」不出框；
  - 参数条每段上方的名字和下方的百分数不互相压住；
  - 读数「总参数 14.98 亿 · W_E、W_U 共占 35.1%」各占一行，不换行；
  - 维度表 3 列都在框内。
- 390 宽：两个面板上下排（`mobile="stack"`），方框图里的文字清楚；维度表放不下时在自己的框里横向滚动，页面本身不横向滚动。
- 亮色和暗色：两个词表矩阵是主色，`L 层 Transformer` 是灰色；参数条里词表那几段是主色，其余是灰色；读数的数字是主色文字。
- 鼠标移到表格的「嵌入相关的参数」一列（手机上点一下），两个面板里的词表矩阵和参数条里对应的段一起高亮，`L 层 Transformer` 和「各层」那段不亮。
- 对比题下方有「↑ 回看图示对比」；推导里分情况的公式在 390 宽时不出框。
- 页面底部「相关知识点」有 residual-stream，residual-stream 页底部也链回本页。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 8: 提交**

```bash
git add tests/e2e/weight-tying.spec.ts src/content/topics/transformer/weight-tying.mdx src/content/topics/transformer/residual-stream.mdx README.md
git commit -m "feat: weight-tying topic with a tied versus untied figure and E2E"
```

---

### Task 8: 每个 token 的训练 FLOPs（`train-flops`）和 params-flops 的可调图（`ParamsFlopsExplorer`）

**推荐模型：** cheap（代码完整，照抄；要看懂 FLOPs 的口径）

**Files:**
- Create: `src/lib/train-flops.ts`、`src/components/viz/ParamsFlopsExplorer.tsx`
- Create: `tests/unit/train-flops.test.ts`、`tests/unit/params-flops-explorer.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加）、`README.md`

**Interfaces:**
- Consumes：
  - Task 6 的 `ModelConfig`、`countParams`、`LLAMA2_7B`、`LLAMA3_8B`、`LLAMA32_1B`、`fmtYi`、`pct1`（`src/lib/param-count.ts`）；
  - `Explorable`（`src/components/viz/Explorable.tsx`）：`params: { key, label, min, max, step?, initial, format? }[]`，子元素是 `(values) => ReactNode`。每个滑块渲染成 `input[type="range"]`，`aria-label` 是 `label`，`aria-valuetext` 是 `format(value)`；外层是 `figure.viz-explorable`，滑块在 `.viz-slider` 里。
- Produces：
  - `src/lib/train-flops.ts`：
    - `matmulParams(c)`；
    - `interface TokenFlops { dense; attn; total }`、`trainFlopsPerToken(c, T): TokenFlops`；
    - `swigluHidden(d, multipleOf = 256, multiplier = 1)`；
    - 滑块的选项 `PF_D`、`PF_V`、`PF_KV`、`PF_FFN`、`PF_HEAD_DIM = 128`，`interface PfValues { d; layers; v; kv; ffn }`、`pfConfig(values): ModelConfig`；
    - 格式化：`fmtSci(x)`（`4.61×10¹⁰`）、`fmtK(t)`（`8K`）。
  - `ParamsFlopsExplorer`（默认导出，没有 prop）：
    - 6 个滑块，名字依次是 `hidden 维度 d`、`层数 L`、`词表 V`、`KV head`、`FFN`、`序列长度 T`；
    - 读数 `[data-v="params|dff|flops|ctx"]`；
    - 6 行 `div.pfx__row[data-pfx="we|attn|ffn|wu|dense|ctx"]`，每行有 `.pfx__name`、`.pfx__bar`、`.pfx__val`。`we`、`wu` 带 `data-hl="embed"`，`attn`、`ffn`、`ctx` 带同名的 `data-hl`，`dense` 没有。
    - CSS 前缀 `pfx__`。另有一条 `.viz-explorable:has(.pfx) .viz-slider` 规则，把这张图的滑块读数那一列放宽，不改别的 Explorable。

- [ ] **Step 1: 写失败的单元测试**

`tests/unit/train-flops.test.ts`（新建）：

```ts
import { describe, expect, it } from 'vitest';
import { LLAMA2_7B, LLAMA32_1B, LLAMA3_8B, countParams } from '../../src/lib/param-count';
import { fmtK, fmtSci, matmulParams, pfConfig, swigluHidden, trainFlopsPerToken } from '../../src/lib/train-flops';

describe('trainFlopsPerToken', () => {
  it('Llama 2 7B at T = 4096: 6·N_mm = 3.96×10¹⁰ plus 12·L·T·d = 6.44×10⁹ for QKᵀ and AV', () => {
    expect(matmulParams(LLAMA2_7B)).toBe(6_607_077_376);
    const f = trainFlopsPerToken(LLAMA2_7B, 4096);
    expect(f.dense).toBe(39_642_464_256);
    expect(f.attn).toBe(6_442_450_944);
    expect(f.total).toBe(46_084_915_200);
    expect(f.attn / f.total).toBeCloseTo(0.1398, 4);
  });

  it('N_mm leaves out the input embedding but keeps the output matrix, tied or not', () => {
    const p = countParams(LLAMA3_8B);
    expect(matmulParams(LLAMA3_8B)).toBe(p.total - p.embed - p.norm);
    // 共享时输出矩阵不另占参数，但前向照样要乘
    expect(matmulParams(LLAMA32_1B)).toBe(countParams(LLAMA32_1B).total - countParams(LLAMA32_1B).norm);
  });

  it('the attention term over the dense term is about T/(6d) when N_mm ≈ 12Ld²', () => {
    const c = { ...LLAMA2_7B, vocab: 0, dFf: (8 * 4096) / 3 };
    for (const T of [1024, 4096, 32768]) {
      const f = trainFlopsPerToken(c, T);
      expect(f.attn / f.dense).toBeCloseTo(T / (6 * 4096), 10);
    }
  });
});

describe('swigluHidden and the explorer config', () => {
  it('reproduces the Llama hidden sizes: 11008, 14336, 28672', () => {
    expect(swigluHidden(4096, 256)).toBe(11008);
    expect(swigluHidden(4096, 1024, 1.3)).toBe(14336);
    expect(swigluHidden(8192, 4096, 1.3)).toBe(28672);
  });

  it('the default sliders are Llama 3 8B and moving three of them gives Llama 2 7B', () => {
    const l3 = pfConfig({ d: 2, layers: 32, v: 2, kv: 1, ffn: 2 });
    expect(countParams(l3).total).toBe(8_030_261_248);
    const l2 = pfConfig({ d: 2, layers: 32, v: 0, kv: 2, ffn: 1 });
    expect(countParams(l2).total).toBe(6_738_415_616);
    expect(pfConfig({ d: 0, layers: 8, v: 0, kv: 2, ffn: 0 })).toMatchObject({ heads: 8, kvHeads: 8, dFf: 4096, gated: false });
  });

  it('formats FLOPs and sequence lengths', () => {
    expect(fmtSci(46_084_915_200)).toBe('4.61×10¹⁰');
    expect(fmtSci(6_442_450_944)).toBe('6.44×10⁹');
    expect(fmtSci(9.996e9)).toBe('1.00×10¹⁰');
    expect(fmtK(13)).toBe('8K');
    expect(fmtK(17)).toBe('128K');
  });
});
```

`tests/unit/params-flops-explorer.test.tsx`（新建）：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import ParamsFlopsExplorer from '../../src/components/viz/ParamsFlopsExplorer';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('ParamsFlopsExplorer', () => {
  it('starts at Llama 3 8B with T = 8K: 80.30 亿 parameters, 5.79×10¹⁰ FLOPs per token, 22.2% in QKᵀ and AV', () => {
    const out = renderToStaticMarkup(<ParamsFlopsExplorer />);
    expect(out).toContain('参数 <b data-v="params">80.30 亿</b>');
    expect(out).toContain('FFN 隐藏维度 <b data-v="dff">14336</b>');
    expect(out).toContain('训练每个 token <b data-v="flops">5.79×10¹⁰</b> FLOPs');
    expect(out).toContain('占 <b data-v="ctx">22.2%</b>');
    expect(count(out, /class="pfx__row"/g)).toBe(6);
    // 联动 key：两个词表矩阵、attention、FFN 的参数，以及 QKᵀ 和 AV 的 FLOPs
    expect(count(out, /data-hl="embed"/g)).toBe(2);
    for (const key of ['attn', 'ffn', 'ctx']) expect(count(out, new RegExp(`data-hl="${key}"`, 'g'))).toBe(1);
    expect(count(out, /type="range"/g)).toBe(6);
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/train-flops.test.ts tests/unit/params-flops-explorer.test.tsx`
Expected：两个文件都因为找不到 `../../src/lib/train-flops`（和 `ParamsFlopsExplorer`）报错，`Test Files  2 failed (2)`。

- [ ] **Step 3: 实现 FLOPs 和配置**

`src/lib/train-flops.ts`（新建）：

```ts
/**
 * params-flops：每个 token 的训练 FLOPs，以及可调图用的配置。
 * 口径：一次乘加算 2 FLOPs；反向是前向的 2 倍，训练 = 3 × 前向。
 * 矩阵乘的参数 N_mm = 各层 attention 投影和 FFN 的权重（不含偏置）+ 输出矩阵 V·d；输入嵌入是查表，不算。
 * attention 的 QKᵀ 和 AV 按完整的 T×T 算（不按 causal 减半），和 attention-basics 每层每条序列 4T²d 的写法一致。
 */
import { type ModelConfig } from './param-count';

/** 参与矩阵乘的参数个数（共享时输出矩阵照样要乘） */
export function matmulParams(c: ModelConfig): number {
  const q = c.heads * c.headDim;
  const kv = c.kvHeads * c.headDim;
  const perLayer = 2 * c.d * q + 2 * c.d * kv + (c.gated ? 3 : 2) * c.d * c.dFf;
  return c.layers * perLayer + c.vocab * c.d;
}

export interface TokenFlops {
  /** 6·N_mm：所有矩阵乘 */
  dense: number;
  /** 12·L·T·d_attn：attention 的 QKᵀ 和 AV（和上下文长度 T 成正比） */
  attn: number;
  total: number;
}

/** 序列长度 T 时，每个 token 的训练 FLOPs（前向 2·N_mm + 4·L·T·d_attn，再乘 3） */
export function trainFlopsPerToken(c: ModelConfig, T: number): TokenFlops {
  const dense = 6 * matmulParams(c);
  const attn = 12 * c.layers * T * c.heads * c.headDim;
  return { dense, attn, total: dense + attn };
}

/** Llama 取 SwiGLU 隐藏维度的规则：⌊8d/3⌋，乘系数后截断，再向上取整到 multipleOf 的倍数（和 glu_ffn.py 的 swiglu_hidden 相同） */
export function swigluHidden(d: number, multipleOf = 256, multiplier = 1): number {
  const hidden = Math.trunc(multiplier * Math.trunc((2 * (4 * d)) / 3));
  return multipleOf * Math.ceil(hidden / multipleOf);
}

/** 可调图的选项：滑块的值是下标 */
export const PF_D = [1024, 2048, 4096, 8192] as const;
export const PF_V = [32000, 50257, 128256, 151936, 256128] as const;
export const PF_KV = ['MQA 1 组', 'GQA 8 组', 'MHA'] as const;
export const PF_FFN = ['ReLU 4d', 'SwiGLU 8d/3', 'SwiGLU ×1.3'] as const;
/** 每个 head 128 维 */
export const PF_HEAD_DIM = 128;

export interface PfValues {
  d: number;
  layers: number;
  v: number;
  kv: number;
  ffn: number;
}

/** 滑块的值 → 模型配置（RMSNorm、不共享、没有偏置，和 Llama 一样）；默认值就是 Llama 3 8B */
export function pfConfig({ d: di, layers, v, kv, ffn }: PfValues): ModelConfig {
  const d = PF_D[di];
  const heads = d / PF_HEAD_DIM;
  const kvHeads = kv === 0 ? 1 : kv === 1 ? 8 : heads;
  const dFf = ffn === 0 ? 4 * d : ffn === 1 ? swigluHidden(d, 256) : swigluHidden(d, 1024, 1.3);
  return { d, layers, vocab: PF_V[v], heads, kvHeads, headDim: PF_HEAD_DIM, dFf, gated: ffn !== 0, tied: false, norm: 'rms', bias: false, qkvBias: false, positions: 0 };
}

const SUP = '⁰¹²³⁴⁵⁶⁷⁸⁹';

/** 科学计数法，保留 2 位小数：46084915200 → 4.61×10¹⁰ */
export function fmtSci(x: number): string {
  const e = Math.floor(Math.log10(x));
  let m = x / 10 ** e;
  let exp = e;
  if (Number(m.toFixed(2)) >= 10) {
    m /= 10;
    exp += 1;
  }
  return `${m.toFixed(2)}×10${String(exp).split('').map((ch) => SUP[Number(ch)]).join('')}`;
}

/** 序列长度写成 1K、8K、128K */
export const fmtK = (t: number): string => `${2 ** (t - 10)}K`;
```

- [ ] **Step 4: 实现组件**

`src/components/viz/ParamsFlopsExplorer.tsx`（新建）：

```tsx
import { countParams, fmtYi, pct1 } from '../../lib/param-count';
import { PF_D, PF_FFN, PF_KV, PF_V, fmtK, fmtSci, pfConfig, trainFlopsPerToken } from '../../lib/train-flops';
import { Explorable } from './Explorable';

interface Row {
  key: string;
  name: string;
  value: number;
  /** 联动 key：和「手撕」里 params_flops.py 的代码行对应 */
  hl?: string;
}

function Bars({ rows, total, unit }: { rows: Row[]; total: number; unit: (v: number) => string }) {
  return (
    <>
      {rows.map((r) => (
        <div className="pfx__row" data-pfx={r.key} data-hl={r.hl} key={r.key}>
          <span className="pfx__name">{r.name}</span>
          <span className="pfx__bar">
            <span className="pfx__fill" style={{ width: `${(r.value / total) * 100}%` }} />
          </span>
          <span className="pfx__val mono">
            {unit(r.value)} · {pct1(r.value / total)}
          </span>
        </div>
      ))}
    </>
  );
}

/** 拖动模型配置和序列长度，看参数分在哪里、每个 token 的训练 FLOPs 里 attention 占多少；默认值是 Llama 3 8B */
export default function ParamsFlopsExplorer() {
  return (
    <Explorable
      label="参数量和每个 token 的训练 FLOPs 随模型配置和序列长度变化"
      params={[
        { key: 'd', label: 'hidden 维度 d', min: 0, max: PF_D.length - 1, initial: 2, format: (v) => String(PF_D[v]) },
        { key: 'layers', label: '层数 L', min: 8, max: 80, step: 8, initial: 32 },
        { key: 'v', label: '词表 V', min: 0, max: PF_V.length - 1, initial: 2, format: (v) => String(PF_V[v]) },
        { key: 'kv', label: 'KV head', min: 0, max: PF_KV.length - 1, initial: 1, format: (v) => PF_KV[v] },
        { key: 'ffn', label: 'FFN', min: 0, max: PF_FFN.length - 1, initial: 2, format: (v) => PF_FFN[v] },
        { key: 't', label: '序列长度 T', min: 10, max: 17, initial: 13, format: fmtK },
      ]}
    >
      {({ d, layers, v, kv, ffn, t }) => {
        const c = pfConfig({ d, layers, v, kv, ffn });
        const p = countParams(c);
        const f = trainFlopsPerToken(c, 2 ** t);
        const params: Row[] = [
          { key: 'we', name: '输入嵌入 W_E', value: p.embed, hl: 'embed' },
          { key: 'attn', name: 'attention', value: p.attn, hl: 'attn' },
          { key: 'ffn', name: 'FFN', value: p.ffn, hl: 'ffn' },
          { key: 'wu', name: '输出矩阵 W_U', value: p.head, hl: 'embed' },
        ];
        const flops: Row[] = [
          { key: 'dense', name: '矩阵乘 6N_mm', value: f.dense },
          { key: 'ctx', name: 'QKᵀ 和 AV', value: f.attn, hl: 'ctx' },
        ];
        return (
          <div className="pfx">
            <p className="pfx__head">
              参数 <b data-v="params">{fmtYi(p.total)}</b> · {c.heads} 个 head、{c.kvHeads} 组 KV · FFN 隐藏维度 <b data-v="dff">{c.dFf}</b>
            </p>
            <Bars rows={params} total={p.total} unit={fmtYi} />
            <p className="pfx__head">
              训练每个 token <b data-v="flops">{fmtSci(f.total)}</b> FLOPs · attention 的 QKᵀ 和 AV 占 <b data-v="ctx">{pct1(f.attn / f.total)}</b>
            </p>
            <Bars rows={flops} total={f.total} unit={fmtSci} />
            <p className="pfx__note">
              RMSNorm、不共享、没有偏置（和 Llama 一样），每个 head 128 维；norm 的参数不到总数的千分之一，不画。N_mm 是各层的投影和 FFN 加上输出矩阵，输入嵌入是查表，不算矩阵乘。QKᵀ 和 AV 按完整的 T×T 算，不按 causal 减半。
            </p>
          </div>
        );
      }}
    </Explorable>
  );
}
```

Run: `npx vitest run tests/unit/train-flops.test.ts tests/unit/params-flops-explorer.test.tsx`
Expected：`Tests  7 passed (7)`。

- [ ] **Step 5: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- params-flops：参数构成和每个 token 的训练 FLOPs（ParamsFlopsExplorer，可调） ---------- */
.pfx__head { margin: 4px 0 6px; font-size: 0.85rem; }
.pfx__head b { color: var(--accent); }
.pfx__head + .pfx__row { margin-top: 0; }
.pfx__row + .pfx__head { margin-top: 14px; }
.pfx__row { display: grid; grid-template-columns: 8.5em minmax(0, 1fr) 11.5em; gap: 10px; align-items: center; font-size: 0.85rem; margin: 6px 0; border-radius: 4px; }
.pfx__bar { height: 10px; border: 1px solid var(--border); border-radius: 3px; background: var(--surface-2); overflow: hidden; }
.pfx__fill { display: block; height: 100%; background: var(--viz-muted); transition: width 0.2s; }
.pfx__row[data-hl] .pfx__fill { background: var(--accent); }
.pfx__val { text-align: right; white-space: nowrap; }
/* 滑块的取值（如 SwiGLU ×1.3）比默认的 4.5em 宽 */
.viz-explorable:has(.pfx) .viz-slider { grid-template-columns: auto minmax(0, 1fr) 7em; }
.pfx__note { margin: 8px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
.pfx__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
html[data-hl-active] .pfx__row[data-hl]:not([data-hl-on]) .pfx__fill { opacity: 0.35; }
@media (max-width: 600px) {
  .pfx__row { grid-template-columns: minmax(0, 1fr) auto; }
  .pfx__bar { grid-column: 1 / -1; grid-row: 2; }
  .viz-explorable:has(.pfx) .viz-slider { grid-template-columns: minmax(0, 1fr) auto; }
}
@media (prefers-reduced-motion: reduce) {
  .pfx__fill { transition: none; }
}
```

- [ ] **Step 6: 确认测试抓得住典型的错误**

每次只做一处改动（原文在文件里恰好出现一次），跑 `npx vitest run tests/unit/train-flops.test.ts tests/unit/params-flops-explorer.test.tsx`，看完改回去：

1. 只算前向（`src/lib/train-flops.ts`）：把 `  const dense = 6 * matmulParams(c);` 改成 `  const dense = 2 * matmulParams(c);`。Expected：`3 failed | 4 passed`。
2. 把输入嵌入也当成矩阵乘（`src/lib/train-flops.ts`）：把 `  return c.layers * perLayer + c.vocab * c.d;` 改成 `  return c.layers * perLayer + 2 * c.vocab * c.d;`。Expected：`3 failed | 4 passed`。
3. attention 只算了 $QK^\top$（`src/lib/train-flops.ts`）：把 `  const attn = 12 * c.layers * T * c.heads * c.headDim;` 改成 `  const attn = 6 * c.layers * T * c.heads * c.headDim;`。Expected：`3 failed | 4 passed`。
4. 隐藏维度向下取整（`src/lib/train-flops.ts`）：把 `  return multipleOf * Math.ceil(hidden / multipleOf);` 改成 `  return multipleOf * Math.floor(hidden / multipleOf);`。Expected：`3 failed | 4 passed`（11008 变成 10752，默认配置的读数也跟着变）。

恢复后再跑一次，`Tests  7 passed (7)`。

- [ ] **Step 7: README**

`README.md`，「各知识点的图」那一组，在 `TieBlock` 之后加一条：

原文：

```markdown
  - 主色方块（`tone="accent"` 的 `Block`）上的文字由
```

改成：

```markdown
  - `ParamsFlopsExplorer`（params-flops 的可调图，水合）：`<ParamsFlopsExplorer client:visible />`，6 个滑块（d、L、V、KV head、FFN、T），默认是 Llama 3 8B；上面是参数分在哪里，下面是每个 token 的训练 FLOPs 里矩阵乘和 QKᵀ、AV 各占多少。FLOPs 的口径和配置在 `src/lib/train-flops.ts`。行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `pfx__` 一节。
  - 主色方块（`tone="accent"` 的 `Block`）上的文字由
```

- [ ] **Step 8: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  333 passed (333)`；pytest `101 passed`；`23 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`281 passed`、`11 skipped`（E2E 不变）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 9: 提交**

```bash
git add src/lib/train-flops.ts src/components/viz/ParamsFlopsExplorer.tsx tests/unit/train-flops.test.ts tests/unit/params-flops-explorer.test.tsx src/styles/viz.css README.md
git commit -m "feat: training FLOPs per token and the params-flops explorer"
```

---
### Task 9: params-flops 知识点（参数和 FLOPs 的解法 + 页面 + E2E）+ 反向链接 + 全站检查

**推荐模型：** mid（步骤多；要看懂 `FlopCounterMode` 那个测试为什么能精确相等，最后还有全站检查）

**Files:**
- Create: `solutions/transformer/params_flops.py`、`solutions/transformer/test_params_flops.py`
- Create: `tests/e2e/params-flops.spec.ts`
- Create: `src/content/topics/transformer/params-flops.mdx`
- Modify: `src/data/glossary.ts`（`MFU`）
- Modify: `src/content/topics/transformer/glu-ffn.mdx`、`weight-tying.mdx`、`attention-variants.mdx`、`attention-basics.mdx`（`related`）
- Modify: `README.md`

**Interfaces:**
- Consumes：
  - Task 8 的 `ParamsFlopsExplorer`（`@/components/viz/ParamsFlopsExplorer`）；`AnnotatedCode`；
  - glu-ffn 的 `swiglu_hidden(d, multiple_of=256, multiplier=1.0)`（`solutions/transformer/glu_ffn.py`）；
  - E2E 的 `hydrate`、`point`、`expectFiguresFit`。
- Produces：
  - 解法 `params_flops.py`，不 import 任何东西，region `main` 里有 3 步：
    - `count_params(cfg) -> int`；
    - `train_flops(cfg, tokens, seq_len) -> int`；
    - `train_days(flops, gpus, peak, mfu) -> float`。
    - `cfg` 是 dict，键有 `d`、`layers`、`vocab`、`heads`、`kv_heads`、`head_dim`、`d_ff`、`gated`、`tied`、`norm`（`"ln"` 或 `"rms"`），可选 `bias`、`qkv_bias`、`positions`。
    - `@hl` 四行：`embed`、`attn`、`ffn`、`ctx`；⚠️ 一个，💡 一个。
  - 页面 `/transformer/params-flops/`，章节是 直觉 / 图示 / 推导 / 手撕。
  - 6 道题：`params-flops-count`（计算）、`params-flops-6nd`（概念）、`params-flops-attn`（计算）、`params-flops-chinchilla`（概念）、`params-flops-time`（计算）、`params-flops-code`（手撕）。没有对比题。论文 5 篇。
  - `related: [glu-ffn, weight-tying, attention-variants, attention-basics]`。这四页各加 params-flops：
    - glu-ffn 变成 `[rmsnorm-dyt, gated-attention, params-flops]`；
    - weight-tying 变成 `[residual-stream, params-flops]`；
    - attention-variants 变成 `[rope, attention-basics, qk-norm, params-flops]`；
    - attention-basics 变成 `[qk-norm, gated-attention, attention-variants, rope, params-flops]`。
  - 缩写 `MFU`（topic params-flops）。

- [ ] **Step 1: 写失败的 pytest**

`solutions/transformer/test_params_flops.py`（新建）：

```python
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

from glu_ffn import swiglu_hidden
from params_flops import count_params, train_days, train_flops


def llama(d, layers, vocab, heads, kv_heads, d_ff, tied=False, head_dim=None):
    return dict(d=d, layers=layers, vocab=vocab, heads=heads, kv_heads=kv_heads, head_dim=head_dim or d // heads, d_ff=d_ff, gated=True, tied=tied, norm="rms")


# 配置来自各自 Hugging Face 仓库的 config.json；FFN 隐藏维度用 glu-ffn 那一页的 swiglu_hidden 算
LLAMA2_7B = llama(4096, 32, 32000, 32, 32, swiglu_hidden(4096, 256))
LLAMA3_8B = llama(4096, 32, 128256, 32, 8, swiglu_hidden(4096, 1024, 1.3))
LLAMA32_1B = llama(2048, 16, 128256, 32, 8, 8192, tied=True)
QWEN25_05B = dict(llama(896, 24, 151936, 14, 2, 4864, tied=True), qkv_bias=True)
GPT2 = dict(d=768, layers=12, vocab=50257, heads=12, kv_heads=12, head_dim=64, d_ff=3072, gated=False, tied=True, norm="ln", bias=True, positions=1024)
GPT2_MEDIUM = dict(GPT2, d=1024, layers=24, heads=16, kv_heads=16, d_ff=4096)


@pytest.mark.parametrize(
    "cfg, total",
    [
        # GPT-2 的 safetensors 里还有每层一个 1024×1024 的 attention mask 缓冲区，不是参数，已经减掉
        (GPT2, 124_439_808),
        (GPT2_MEDIUM, 354_823_168),
        (LLAMA2_7B, 6_738_415_616),
        (LLAMA3_8B, 8_030_261_248),
        (LLAMA32_1B, 1_235_814_400),
        (QWEN25_05B, 494_032_768),
    ],
    ids=["gpt2", "gpt2-medium", "llama2-7b", "llama3-8b", "llama3.2-1b", "qwen2.5-0.5b"],
)
def test_matches_the_totals_on_hugging_face(cfg, total):
    assert count_params(cfg) == total


def test_a_layer_is_12d2_and_llama3_8b_is_13d2():
    d = 512
    mha = dict(d=d, layers=1, vocab=0, heads=8, kv_heads=8, head_dim=64, d_ff=4 * d, gated=False, tied=True, norm="rms")
    assert count_params(mha) - 3 * d == 12 * d * d  # 去掉 3 个 norm
    assert LLAMA2_7B["d_ff"] == 11008 and LLAMA3_8B["d_ff"] == 14336
    per_layer = (count_params(dict(LLAMA3_8B, layers=1, vocab=0)) - 3 * 4096) / 4096**2
    assert per_layer == 13


class TinyLlama(nn.Module):
    """一个最小的 Llama 式模型，只用来数参数和 FLOPs：GQA、SwiGLU、RMSNorm，可选共享输出矩阵"""

    def __init__(self, cfg):
        super().__init__()
        d, q, kv = cfg["d"], cfg["heads"] * cfg["head_dim"], cfg["kv_heads"] * cfg["head_dim"]
        self.cfg = cfg
        self.emb = nn.Embedding(cfg["vocab"], d)
        self.layers = nn.ModuleList()
        for _ in range(cfg["layers"]):
            layer = nn.ModuleDict(
                dict(
                    wq=nn.Linear(d, q, bias=False), wk=nn.Linear(d, kv, bias=False), wv=nn.Linear(d, kv, bias=False), wo=nn.Linear(q, d, bias=False),
                    gate=nn.Linear(d, cfg["d_ff"], bias=False), up=nn.Linear(d, cfg["d_ff"], bias=False), down=nn.Linear(cfg["d_ff"], d, bias=False),
                    n1=nn.RMSNorm(d), n2=nn.RMSNorm(d),
                )
            )
            self.layers.append(layer)
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, cfg["vocab"], bias=False)
        if cfg["tied"]:
            self.head.weight = self.emb.weight

    def forward(self, ids):
        c = self.cfg
        B, T = ids.shape
        h = self.emb(ids)
        mask = torch.ones(T, T, dtype=torch.bool).tril()
        for m in self.layers:
            x = m["n1"](h)
            q = m["wq"](x).view(B, T, c["heads"], c["head_dim"]).transpose(1, 2)
            k = m["wk"](x).view(B, T, c["kv_heads"], c["head_dim"]).transpose(1, 2)
            v = m["wv"](x).view(B, T, c["kv_heads"], c["head_dim"]).transpose(1, 2)
            rep = c["heads"] // c["kv_heads"]
            k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
            s = (q @ k.transpose(-2, -1)) / c["head_dim"] ** 0.5  # 完整的 T×T，再 mask
            a = s.masked_fill(~mask, float("-inf")).softmax(-1) @ v
            h = h + m["wo"](a.transpose(1, 2).reshape(B, T, -1))
            x = m["n2"](h)
            h = h + m["down"](F.silu(m["gate"](x)) * m["up"](x))
        return self.head(self.norm(h))


TINY = llama(64, 2, 100, 4, 2, swiglu_hidden(64, 32))


@pytest.mark.parametrize("tied", [False, True])
def test_count_matches_a_pytorch_module(tied):
    cfg = dict(TINY, tied=tied)
    model = TinyLlama(cfg)
    # parameters() 只数一次共享的矩阵
    assert count_params(cfg) == sum(p.numel() for p in model.parameters())


@pytest.mark.parametrize("tied", [False, True])
def test_train_flops_match_pytorch_flop_counter(tied):
    # 一步前向加反向，FlopCounterMode 只数矩阵乘（一次乘加算 2），正好是 train_flops 的口径
    cfg, B, T = dict(TINY, tied=tied), 2, 16
    torch.manual_seed(0)
    model = TinyLlama(cfg)
    ids = torch.randint(0, cfg["vocab"], (B, T))
    with FlopCounterMode(display=False) as counter:
        logits = model(ids)
        F.cross_entropy(logits.flatten(0, 1), ids.flatten()).backward()
    assert counter.get_total_flops() == train_flops(cfg, tokens=B * T, seq_len=T)


def test_the_context_term_grows_with_the_sequence_length():
    D = 1_000_000
    extra = train_flops(LLAMA2_7B, D, 8192) - train_flops(LLAMA2_7B, D, 4096)
    assert extra == 12 * 32 * 4096 * 4096 * D


def test_llama2_7b_implies_about_39_percent_mfu():
    # Llama 2 论文：7B 训 2.0T token，184,320 个 A100-80GB GPU 小时；A100 的矩阵乘峰值按 312e12 FLOPs/s 算（PaLM 附录 B 用的数）
    N, D, gpu_hours, peak = count_params(LLAMA2_7B), 2.0e12, 184_320, 312e12
    six_nd = 6 * N * D
    assert six_nd == pytest.approx(8.086e22, rel=1e-3)
    mfu = six_nd / (gpu_hours * 3600 * peak)
    assert mfu == pytest.approx(0.3906, abs=1e-4)
    # 把 4096 上下文的 attention 也算上，同样的时间对应约 44.5%
    assert train_flops(LLAMA2_7B, D, 4096) / (gpu_hours * 3600 * peak) == pytest.approx(0.4452, abs=1e-4)
    # 反过来：知道 MFU，就能估出要多少卡天
    assert train_days(six_nd, 1, peak, mfu) * 24 == pytest.approx(gpu_hours)
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/transformer/test_params_flops.py`
Expected：收集时报 `ModuleNotFoundError: No module named 'params_flops'`，`1 error`。

- [ ] **Step 3: 实现**

`solutions/transformer/params_flops.py`（新建）：

```python
"""从模型配置数参数、估算训练 FLOPs 和训练时间（纯 Python）。配置的写法见同目录的 test_params_flops.py。"""


# @region:main
def count_params(cfg):
    # @step:1 参数量：每层 attention 的 4 个投影和 FFN，每个 norm 的 γ（LayerNorm 还有 β），加上嵌入；不共享时再加输出矩阵
    d, L, V = cfg["d"], cfg["layers"], cfg["vocab"]
    q, kv = cfg["heads"] * cfg["head_dim"], cfg["kv_heads"] * cfg["head_dim"]
    mats = 3 if cfg["gated"] else 2
    embed = V * d + cfg.get("positions", 0) * d  # token 嵌入（GPT-2 还有学出来的位置嵌入） @hl:embed
    attn = 2 * d * q + 2 * d * kv  # W_Q、W_O 是 d×q，W_K、W_V 是 d×kv @hl:attn
    ffn = mats * d * cfg["d_ff"]  # @hl:ffn
    if cfg.get("bias"):  # GPT-2：所有线性层都有偏置
        attn += q + 2 * kv + d
        ffn += (mats - 1) * cfg["d_ff"] + d
    elif cfg.get("qkv_bias"):  # Qwen2.5：只有 Q、K、V 投影有偏置
        attn += q + 2 * kv
    norm = (2 * L + 1) * (2 * d if cfg["norm"] == "ln" else d)  # 每层两个，最后再一个
    head = 0 if cfg["tied"] else V * d
    # ⚠️ 共享时输出矩阵不另占参数，但前向照样要乘：数参数不加 V·d，算 FLOPs 要加
    return embed + L * (attn + ffn) + norm + head


def train_flops(cfg, tokens, seq_len):
    # @step:2 训练 FLOPs：一次乘加算 2 FLOPs，前向每个 token 2·N_mm + 4·L·T·q，反向是前向的 2 倍
    d, L = cfg["d"], cfg["layers"]
    q, kv = cfg["heads"] * cfg["head_dim"], cfg["kv_heads"] * cfg["head_dim"]
    n_mm = L * (2 * d * q + 2 * d * kv + (3 if cfg["gated"] else 2) * d * cfg["d_ff"]) + cfg["vocab"] * d
    dense = 6 * n_mm  # 所有矩阵乘；输入嵌入是查表，不算
    ctx = 12 * L * seq_len * q  # QKᵀ 和 AV，和序列长度成正比（按完整的 T×T 算） @hl:ctx
    # 💡 每层矩阵乘约 12d² 个参数时，ctx ÷ dense ≈ 12LTd ÷ (6 · 12Ld²) = T/(6d)：d = 4096、T = 4096 时只多约 17%
    return (dense + ctx) * tokens


def train_days(flops, gpus, peak, mfu):
    # @step:3 训练时间：总 FLOPs ÷（卡数 × 每张卡的峰值 × MFU），换算成天
    return flops / (gpus * peak * mfu) / 86400
# @endregion
```

Run: `npm run test:py -- solutions/transformer/test_params_flops.py`
Expected：`13 passed`。

- [ ] **Step 4: 确认测试抓得住典型的错误**

每次只做一处改动（原文在文件里恰好出现一次），跑 `npm run test:py -- solutions/transformer/test_params_flops.py`，看完改回去：

1. 共享嵌入时把输出矩阵又数一遍（`solutions/transformer/params_flops.py`）：把 `    head = 0 if cfg["tied"] else V * d` 改成 `    head = V * d`。Expected：`5 failed, 8 passed`（4 个共享模型的总数和 PyTorch 模块 `tied=True` 那一组）。
2. 算 FLOPs 时漏掉输出矩阵（`solutions/transformer/params_flops.py`）：把 `(3 if cfg["gated"] else 2) * d * cfg["d_ff"]) + cfg["vocab"] * d` 改成 `(3 if cfg["gated"] else 2) * d * cfg["d_ff"])`。Expected：`3 failed, 10 passed`（`FlopCounterMode` 的两组和 MFU 那个测试）。
3. attention 那一项只算了 $QK^\top$（`solutions/transformer/params_flops.py`）：把 `ctx = 12 * L * seq_len * q` 改成 `ctx = 6 * L * seq_len * q`。Expected：`4 failed, 9 passed`（`FlopCounterMode` 的两组、序列长度那个测试和 MFU 那个测试）。

全部改回后再跑一次，`13 passed`。

- [ ] **Step 5: 写失败的 E2E**

`tests/e2e/params-flops.spec.ts`（新建）：

```ts
import { expect, test } from '@playwright/test';
import { expectFiguresFit, hydrate, point } from './viz-helpers';

const URL = 'transformer/params-flops/';

test('the explorer starts at Llama 3 8B and three sliders turn it into Llama 2 7B', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const v = (k: string) => fig.locator(`[data-v="${k}"]`);
  await expect(v('params')).toHaveText('80.30 亿');
  await expect(v('dff')).toHaveText('14336');
  await expect(v('flops')).toHaveText('5.79×10¹⁰');
  await expect(v('ctx')).toHaveText('22.2%');
  await expect(fig.locator('[data-pfx="ffn"] .pfx__val')).toHaveText('56.37 亿 · 70.2%');

  const slider = (name: string) => fig.getByRole('slider', { name, exact: true });
  await slider('词表 V').press('Home');
  await slider('KV head').press('End');
  await slider('FFN').press('ArrowLeft');
  await slider('序列长度 T').press('ArrowLeft');
  await expect(slider('FFN')).toHaveAttribute('aria-valuetext', 'SwiGLU 8d/3');
  await expect(v('params')).toHaveText('67.38 亿');
  await expect(v('dff')).toHaveText('11008');
  await expect(v('flops')).toHaveText('4.61×10¹⁰');
  await expect(v('ctx')).toHaveText('14.0%');
  // 只拉长上下文：参数不变，attention 那一项超过所有矩阵乘
  await slider('序列长度 T').press('End');
  await expect(v('params')).toHaveText('67.38 亿');
  await expect(v('ctx')).toHaveText('83.9%');
  expect(errors).toEqual([]);
});

test('the implementation has three steps and each explorer row lights up the line that counts it', async ({ page }, info) => {
  await page.goto(URL);
  const code = page.locator('figure.ac');
  await expect(code.locator('.ac__file')).toHaveText('solutions/transformer/params_flops.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def count_params(cfg):');
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  for (const key of ['embed', 'attn', 'ffn', 'ctx']) await expect(code.locator(`.ac__ln[data-hl="${key}"]`), key).toHaveCount(1);

  const fig = await hydrate(page, 'figure.viz-explorable');
  const mobile = info.project.name === 'mobile';
  await point(fig.locator('[data-pfx="ctx"] .pfx__name'), mobile);
  await expect(code.locator('.ac__ln[data-hl-on]')).toHaveText(/ctx = 12 \* L \* seq_len \* q/);
  await expect(page.locator('[data-hl-on]')).toHaveCount(2);
  // 两个词表矩阵共用一个 key，对应嵌入那一行
  await point(fig.locator('[data-pfx="we"] .pfx__name'), mobile);
  await expect(fig.locator('.pfx__row[data-hl-on]')).toHaveCount(2);
  await expect(code.locator('.ac__ln[data-hl-on]')).toHaveText(/embed = V \* d/);
});

test('MFU is explained on this page; GQA still points to the attention variants page', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('#gl-mfu')).toHaveCount(1);
  await expect(page.locator('#gl-mfu .gl-pop__link')).toHaveCount(0);
  await expect(page.locator('#gl-gqa .gl-pop__link')).toHaveAttribute('href', /\/transformer\/attention-variants\/$/);
});

test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});
```

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/params-flops.spec.ts`
Expected：`23 page(s) built`；页面还不存在，`8 failed`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 6: 登记 `MFU`**

`src/data/glossary.ts`，加在 `MSAR` 之后、`ignore` 之前：

原文：

```ts
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

改成：

```ts
    {
      term: 'MFU',
      full: 'Model FLOPs Utilization',
      zh: '模型 FLOPs 利用率',
      desc: '每秒训练的 token 数乘上每个 token 理论上需要的 FLOPs（6N，再加 attention 那一项），除以硬件的峰值算力；不算重算激活多做的 FLOPs。PaLM 提出。',
      topic: 'params-flops',
    },
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

- [ ] **Step 7: 写页面**

`src/content/topics/transformer/params-flops.mdx`（新建）：

````mdx
---
title: 参数量与 FLOPs（6ND）
module: transformer
order: 11
summary: 从模型配置数参数：每层约 12d²，再加 V·d 的嵌入；训练一个 token 约 6N FLOPs（前向 2N、反向 4N），总量 6ND。attention 里 token 之间的两次矩阵乘另加 12LTd，和 6N 之比约 T/(6d)。再加上 GPU 峰值和 MFU，就能估出训练要多久
keyPoints:
  - 每层参数：attention 的 4 个投影共 $4d^2$（GQA 时 K、V 投影变小），FFN 是 $8d^2$（$4d$ 的两个矩阵，或 SwiGLU 的 $8d/3$ 三个矩阵），合计约 $12d^2$；Llama 3 8B 是 $2.5d^2 + 10.5d^2 = 13d^2$。另有嵌入 $Vd$，不共享时输出矩阵再 $Vd$
  - 训练 FLOPs ≈ $6ND$：一次乘加算 2 FLOPs，每个参数对每个 token 前向 2、反向 4。Kaplan（2001.08361）的 $N$ 不含嵌入；输入嵌入是查表，不算 FLOPs，但输出矩阵那次矩阵乘要算
  - attention 的 $QK^\top$ 和 $AV$ 每个 token 另加 $12LTd$（PaLM 写成 $12LHQT$），和 $6N$ 之比约 $T/(6d)$：Llama 2 7B 在 4096 上下文时占总量的 14.0%，32K 时超过一半
  - Chinchilla（2203.15556）：算力固定时，参数和 token 数按同样的比例增长，约每个参数 20 个 token（1B 配 20.2B，10B 配 205.1B）；70B 的 Chinchilla 训了 1.4T token
  - MFU = 实际吞吐 × 每个 token 理论上需要的 FLOPs ÷ 峰值算力，不算重算激活的那部分。Llama 2 7B 按 $6ND$ 和公开的 184,320 个 A100 GPU 小时反推约 39.1%，算上 attention 约 44.5%
stats:
  - { value: "6ND", label: "训练总 FLOPs：每个参数对每个 token 前向 2、反向 4" }
  - { value: "8,030,261,248", label: "按配置算出的 Llama 3 8B 参数量，和 Hugging Face 上的总数一致" }
  - { value: "39.1%", label: "Llama 2 7B 按 6ND 和公开的 GPU 小时反推的 MFU" }
questions:
  - id: params-flops-count
    type: 计算
    q: Llama 3 8B：$d = 4096$、32 层、32 个 query head、8 个 KV head、FFN 隐藏维度 14336、词表 128256、不共享嵌入。算出总参数量，并说出每层大约是多少个 $d^2$。
    a: |
      **每层。** 每个 head 128 维，8 个 KV head 一共 1024 维：
      - attention：$W_Q$、$W_O$ 各 $4096 \times 4096 = 16{,}777{,}216$，$W_K$、$W_V$ 各 $4096 \times 1024 = 4{,}194{,}304$，合计 $41{,}943{,}040 = 2.5d^2$；
      - FFN（SwiGLU，3 个矩阵）：$3 \times 4096 \times 14336 = 176{,}160{,}768 = 10.5d^2$；
      - 两个 RMSNorm：$2 \times 4096 = 8192$；
      - 每层 $218{,}112{,}000 \approx 13d^2$，32 层共 $6{,}979{,}584{,}000$。

      **两头。** 嵌入和输出矩阵各 $128256 \times 4096 = 525{,}336{,}576$，最后一个 norm 4096：

      $$6{,}979{,}584{,}000 + 2 \times 525{,}336{,}576 + 4096 = 8{,}030{,}261{,}248$$

      和 Hugging Face 上的总数完全一致。两个矩阵占 13.1%。

      **经验公式。** 标准 MHA（$4d^2$）加 $4d$ 的 FFN（$8d^2$）是每层 $12d^2$，所以 $N \approx 12Ld^2$（Kaplan 的写法，不含嵌入）。Llama 3 8B 用 GQA 省掉 $1.5d^2$，又把 FFN 放大到 $10.5d^2$，每层成了 $13d^2$。

      追问：Llama 2 7B 呢？32 个 KV head（没有 GQA），FFN 隐藏维度 11008，词表 32000：每层 $4d^2 + 3 \times 4096 \times 11008 + 8192 = 202{,}383{,}360 \approx 12.06d^2$，总数 $32 \times 202{,}383{,}360 + 2 \times 32000 \times 4096 + 4096 = 6{,}738{,}415{,}616$。常见的错法：K、V 按 query head 数算（GQA 模型多算 $1.5d^2$ 一层）；SwiGLU 只算 2 个矩阵；共享嵌入的模型把输出矩阵又算一遍。
  - id: params-flops-6nd
    type: 概念
    q: 为什么训练一个 token 大约要 $6N$ FLOPs？这里的 $N$ 指什么，哪些计算没算进去？
    a: |
      **前向 $2N$。** 一个 $m\times n$ 的矩阵乘上一个向量，要做 $mn$ 次乘加，一次乘加算 2 FLOPs。每个权重对每个 token 恰好参与一次乘加，所以前向每个 token 约 $2N$ FLOPs。

      **反向 $4N$。** 前向的每次矩阵乘 $y = xW$，反向要做两次：对输入求梯度 $\partial x = \partial y\, W^\top$（传给前一层），对权重求梯度 $\partial W = x^\top \partial y$。两次各 $2N$，共 $4N$。训练一个 token 就是 $6N$，$D$ 个 token 共 $6ND$。

      **$N$ 指什么。** Kaplan et al.（2001.08361）的 $N$ 是不含嵌入的参数，$N \approx 2d_{\text{model}}n_{\text{layer}}(2d_{\text{attn}} + d_{ff}) = 12 n_{\text{layer}} d_{\text{model}}^2$；他们写出前向 $C_{\text{forward}} \approx 2N + 2n_{\text{layer}}n_{\text{ctx}}d_{\text{model}}$，认为 $d_{\text{model}} > n_{\text{ctx}}/12$ 时和上下文有关的那一项占比较小，于是取 $C \approx 6N$。精确地说，参与矩阵乘的参数是各层的投影和 FFN，再加输出矩阵 $Vd$；输入嵌入只是按 token id 取一行，没有乘法。

      **没算进去的。**
      - attention 里的 $QK^\top$ 和 $AV$：它们没有权重，FLOPs 和上下文长度成正比，PaLM 另加 $12LHQT$（见本页「面试追问」一节 attention 那道题）；
      - softmax、norm、激活函数、残差相加：每个 token 每层只有 $O(d)$ 次运算（softmax 是 $O(HT)$），比矩阵乘的 $O(d^2)$ 小得多；
      - 重算激活（activation checkpointing）多做的那次前向：MFU 不算它，硬件 FLOPs 利用率才算。

      Chinchilla（2203.15556，附录 F）连嵌入和 softmax 都算上，和 $6ND$ 之比在 73M 到 6.8B 的模型上是 0.99 到 1.10，差别很小。
  - id: params-flops-attn
    type: 计算
    q: attention 的 $QK^\top$ 和 $AV$ 每个 token 要多少训练 FLOPs？Llama 2 7B 在 4096 和 32768 的上下文下，它们各占总量的多少？
    a: |
      **每个 token。** 设每层 query 的总维度是 $q = H \cdot d_h$（通常等于 $d$）。一个 token 的 query 要和 $T$ 个 key 做内积，$qT$ 次乘加；再用 $T$ 个权重加权 $T$ 个 value，又是 $qT$ 次。前向每层 $4qT$ FLOPs，$L$ 层、再乘 3（反向是前向的 2 倍）：

      $$C_{\text{attn}} = 12\,L\,T\,q$$

      这就是 PaLM 附录 B 的 $6LH(2QT) = 12LHQT$。这里按完整的 $T\times T$ 算，不按 causal 减半，和「SDPA 与 causal mask」那一页每层每条序列 $4T^2d$ 的写法一致。GQA 不改变这一项：K、V 共享，但每个 query head 还是要和所有 key 做内积。

      **和 $6N$ 比。** 每层矩阵乘约 $12d^2$ 个参数时，$6N \approx 72Ld^2$：

      $$\frac{12LTd}{72Ld^2} = \frac{T}{6d}$$

      **Llama 2 7B。** 参与矩阵乘的参数 $N_{\text{mm}} = 6{,}607{,}077{,}376$（各层投影和 FFN 加上输出矩阵，不含输入嵌入），$6N_{\text{mm}} = 3.96\times10^{10}$：
      - $T = 4096$：$12 \times 32 \times 4096 \times 4096 = 6.44\times10^{9}$，是矩阵乘的 16.3%（$T/(6d) = 1/6$），占总量 14.0%；
      - $T = 32768$：$5.15\times10^{10}$，比所有矩阵乘加起来还多，占总量 56.5%。

      所以上下文到了几万，就不能再只用 $6ND$。Kaplan 表 1 里这一项是 $2n_{\text{layer}}n_{\text{ctx}}d_{\text{attn}}$，是这里前向 $4LTq$ 的一半，相当于按 causal 只算一半的位置（这是推论，表里没写原因）。
  - id: params-flops-chinchilla
    type: 概念
    q: Chinchilla 说的「每个参数大约 20 个 token」是怎么来的？算力给定时，参数和数据应该怎么分？
    a: |
      **问题。** 训练算力 $C \approx 6ND$ 固定，选 $N$ 和 $D$ 让最终的 loss 最低。Chinchilla（2203.15556）根据 400 多个模型（不到 70M 到 16B 以上的参数，5B 到 400B 以上的 token）的 loss，用三种方法拟合 $N_{\text{opt}} \propto C^a$、$D_{\text{opt}} \propto C^b$：
      - 三种方法得到的 $a$ 是 0.50、0.49、0.46，$b$ 是 0.50、0.51、0.54，都接近 0.5：参数和 token 数按同样的比例增长；
      - Kaplan et al. 的结果是 $a = 0.73$、$b = 0.27$，主张把多出来的算力主要用来加大模型。

      **20 是怎么来的。** 方法一给出的配比（表 3）：
      - 1B 参数配 20.2B token，$6 \times 10^9 \times 20.2\times10^{9} = 1.21\times10^{20}$ FLOPs；
      - 10B 配 205.1B token；
      - 67B 配 1.5T token，正好是 Gopher 的算力 $5.76\times10^{23}$。

      都是每个参数约 20 个 token。按这个结论，他们用 Gopher 的算力训练了 70B 参数、1.4T token 的 Chinchilla，而当时的大模型多数只训了约 300B token（Gopher 是 280B 参数、300B token）。

      **现在的模型为什么远超 20。** Chinchilla 只优化训练算力。模型训完要部署很久，推理成本和参数量成正比，所以宁可用更多 token 训一个小一点的模型：Llama 2 7B 训了 2.0T token，约每个参数 297 个；Llama 3 的 405B 训了 15.6T token，$6 \times 405\times10^9 \times 15.6\times10^{12} = 3.79\times10^{25}$，和论文写的 $3.8\times10^{25}$ FLOPs 对得上。
  - id: params-flops-time
    type: 计算
    q: Llama 2 7B 训了 2.0T token，论文报告用了 184,320 个 A100-80GB 的 GPU 小时。A100 的矩阵乘峰值按每秒 $312\times10^{12}$ FLOPs 算（PaLM 附录 B 用的数），反推 MFU 是多少？如果换成 2048 张卡、MFU 40%，要训几天？
    a: |
      **总 FLOPs。** $N = 6{,}738{,}415{,}616$，$D = 2.0\times10^{12}$：

      $$6ND = 6 \times 6.738\times10^{9} \times 2.0\times10^{12} = 8.09\times10^{22}$$

      **每张卡每秒做了多少。** $184{,}320$ GPU 小时是 $6.64\times10^{8}$ GPU 秒，平均每张卡每秒 $8.09\times10^{22} / 6.64\times10^{8} = 1.22\times10^{14}$ FLOPs：

      $$\text{MFU} = \frac{1.22\times10^{14}}{312\times10^{12}} = 39.1\%$$

      把 4096 上下文的 attention 也算上（每个 token $4.61\times10^{10}$ FLOPs，见本页 attention 那道题），同样的时间对应 44.5%。MFU 是按约定的公式算的「理论上需要的 FLOPs」，口径不同数字就不同；PaLM 540B 就同时报告了不含 attention 的 45.7% 和含 attention 的 46.2%，而把重算激活也算上的硬件 FLOPs 利用率是 57.8%。

      **反过来估时间。**

      $$\text{天数} = \frac{6ND}{\text{卡数} \times \text{峰值} \times \text{MFU}} \div 86400 = \frac{8.09\times10^{22}}{2048 \times 312\times10^{12} \times 0.4} \div 86400 \approx 3.7$$

      **MFU 是什么。** PaLM 提出的指标：实际吞吐（每秒训练多少 token）乘上每个 token 理论上需要的 FLOPs（$6N + 12LHQT$），除以硬件峰值。它不算重算激活多做的 FLOPs，所以不同的实现、不同的重算策略之间可以公平比较。
  - id: params-flops-code
    type: 手撕
    q: 手写两个函数：从模型配置数参数，估算训练 FLOPs。怎么验证它们是对的？
    a: |
      ```python
      def count_params(cfg):
          d, L, V = cfg["d"], cfg["layers"], cfg["vocab"]
          q, kv = cfg["heads"] * cfg["head_dim"], cfg["kv_heads"] * cfg["head_dim"]
          attn = 2 * d * q + 2 * d * kv                   # W_Q、W_O 和 W_K、W_V
          ffn = (3 if cfg["gated"] else 2) * d * cfg["d_ff"]
          norm = (2 * L + 1) * d                          # RMSNorm：每层两个，最后一个
          head = 0 if cfg["tied"] else V * d
          return V * d + L * (attn + ffn) + norm + head

      def train_flops(cfg, tokens, seq_len):
          d, L = cfg["d"], cfg["layers"]
          q, kv = cfg["heads"] * cfg["head_dim"], cfg["kv_heads"] * cfg["head_dim"]
          n_mm = L * (2 * d * q + 2 * d * kv + (3 if cfg["gated"] else 2) * d * cfg["d_ff"]) + cfg["vocab"] * d
          return (6 * n_mm + 12 * L * seq_len * q) * tokens
      ```

      **怎么验证。**
      - 公开模型：Llama 2 7B、Llama 3 8B、Llama 3.2 1B、Qwen2.5-0.5B、GPT-2 的参数量要和 Hugging Face 上的总数逐个相等（GPT-2 要加上偏置、LayerNorm 的 β 和位置嵌入）；
      - 用 PyTorch 搭一个小模型，`sum(p.numel() for p in model.parameters())` 要等于 `count_params`，共享时 `parameters()` 只数一次；
      - 用 `torch.utils.flop_counter.FlopCounterMode` 数一步前向加反向，结果要和 `train_flops` 精确相等：它只数矩阵乘，口径正好一样。

      **常见错误。**
      1. GQA 时 K、V 按 query head 数算；
      2. 共享嵌入时，数参数把输出矩阵算两遍，或者算 FLOPs 时把输出矩阵那次矩阵乘漏掉；
      3. 把输入嵌入也当成矩阵乘算 FLOPs；
      4. attention 那一项写成 $6LTq$（只算了 $QK^\top$，或按 causal 减了半却没说明口径）。
related: [glu-ffn, weight-tying, attention-variants, attention-basics]
papers:
  - { title: "Scaling Laws for Neural Language Models", arxiv: "2001.08361", year: 2020 }
  - { title: "Training Compute-Optimal Large Language Models", arxiv: "2203.15556", year: 2022 }
  - { title: "PaLM: Scaling Language Modeling with Pathways", arxiv: "2204.02311", year: 2022 }
  - { title: "Llama 2: Open Foundation and Fine-Tuned Chat Models", arxiv: "2307.09288", year: 2023 }
  - { title: "The Llama 3 Herd of Models", arxiv: "2407.21783", year: 2024 }
reviewed: false
updated: 2026-12-15
---
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import ParamsFlopsExplorer from '@/components/viz/ParamsFlopsExplorer';

## 直觉

参数量是一张清单：每层有几个矩阵、每个矩阵多大，加起来就是。现代 LLM 几乎全是矩阵，每层大约 $12d^2$ 个参数，两头再各挂一个 $V\times d$ 的词表矩阵。

算力是按「每个参数对每个 token 做几次乘加」来数的：前向一次乘加，反向两次（一次把梯度传给前一层，一次算权重的梯度），每次乘加算 2 FLOPs，合起来是 6。所以训练总量约 $6ND$，几乎只和参数量、token 数有关，和模型长什么样关系不大。唯一的例外是 attention 里 token 和 token 之间的那两次矩阵乘：它们没有参数，开销和上下文长度成正比，上下文长了就不能忽略。

<mark>每层约 $12d^2$；训练 FLOPs ≈ $6ND$；attention 的 $QK^\top$ 和 $AV$ 另加 $12LTd$，和 $6N$ 之比约 $T/(6d)$。</mark>

## 图示

<ParamsFlopsExplorer client:visible />

默认是 Llama 3 8B 的配置，参数量 80.30 亿，和 Hugging Face 上的总数一致。上面一组条是参数分在哪里：FFN 占七成，两个词表矩阵各 6.5%。下面一组是每个 token 的训练 FLOPs：8K 上下文时，attention 的 $QK^\top$ 和 $AV$ 占 22.2%。

- 词表 V 拖到 32000、KV head 拖到 MHA、FFN 拖到「SwiGLU 8d/3」、序列长度拖到 4K，就是 Llama 2 7B：67.38 亿参数，attention 占 14.0%；
- 只拖序列长度：参数不变，attention 的占比随 $T$ 上升，128K 时占了绝大部分；
- 把 d 拖小：词表矩阵的占比迅速变大，这正是小模型爱共享嵌入的原因（见「Weight Tying 与 Embedding 设计」那一页）。

电脑上把鼠标移到某一行上（手机上点一下），「手撕」里算这一项的代码行会一起高亮。

## 推导

**参数。** 设每个 head $d_h$ 维，$H$ 个 query head、$G$ 个 KV head，FFN 隐藏维度 $d_{ff}$，门控 FFN 有 3 个矩阵（否则 2 个）：

$$
N = \underbrace{Vd}_{\text{嵌入}} + L\big(\underbrace{2dHd_h + 2dGd_h}_{\text{attention}} + \underbrace{3\,d\,d_{ff}}_{\text{FFN}} + 2d\big) + d + \underbrace{Vd}_{\text{不共享时}}
$$

$H d_h = d$、$G = H$、$d_{ff} = 8d/3$ 时，括号里约 $4d^2 + 8d^2 = 12d^2$。

**FLOPs。** 参与矩阵乘的参数 $N_{\text{mm}}$ 是各层的投影和 FFN 加上输出矩阵（共享时它也要乘一次），不含输入嵌入。每个 token：

$$
C_{\text{fwd}} = 2N_{\text{mm}} + 4LTq, \qquad C_{\text{train}} = 3\,C_{\text{fwd}} = 6N_{\text{mm}} + 12LTq
$$

其中 $q = Hd_h$。$12LTq$ 和 $6N_{\text{mm}} \approx 72Ld^2$ 之比是 $T/(6d)$：$d = 4096$ 时，$T = 4096$ 只多约 17%，$T = 24576$ 时两者一样大。

**训练时间。**

$$
\text{时间} = \frac{D \cdot C_{\text{train}}}{\text{卡数} \times \text{每张卡的峰值} \times \text{MFU}}
$$

MFU 的分子只算模型本身需要的 FLOPs，所以重算激活越多，同样的时间对应的 MFU 越低。

## 手撕

纯 Python。测试（同目录的 `test_params_flops.py`）检查：

- 6 个公开模型的参数量和 Hugging Face 上的总数逐个相等，Llama 的 FFN 隐藏维度用「FFN 与 GLU 变体（SwiGLU）」那一页的 `swiglu_hidden` 算；
- 标准 MHA 加 $4d$ FFN 每层正好 $12d^2$，Llama 3 8B 每层 $13d^2$；
- 和一个 PyTorch 搭的小 Llama 比：参数个数相等（共享、不共享各一次），一步前向加反向的 FLOPs 和 `FlopCounterMode` 数出来的精确相等；
- 序列长度从 4096 加到 8192，多出来的正好是 attention 那一项；
- Llama 2 7B：$6ND = 8.09\times10^{22}$，按公开的 GPU 小时反推 MFU 39.1%，算上 attention 44.5%。

<AnnotatedCode src="transformer/params_flops.py" region="main" />
````

- [ ] **Step 8: 把 params-flops 加进另外四页的 `related`**

`src/content/topics/transformer/glu-ffn.mdx`：

原文：

```mdx
related: [rmsnorm-dyt, gated-attention]
```

改成：

```mdx
related: [rmsnorm-dyt, gated-attention, params-flops]
```

`src/content/topics/transformer/weight-tying.mdx`：

原文：

```mdx
related: [residual-stream]
```

改成：

```mdx
related: [residual-stream, params-flops]
```

`src/content/topics/transformer/attention-variants.mdx`：

原文：

```mdx
related: [rope, attention-basics, qk-norm]
```

改成：

```mdx
related: [rope, attention-basics, qk-norm, params-flops]
```

`src/content/topics/transformer/attention-basics.mdx`：

原文：

```mdx
related: [qk-norm, gated-attention, attention-variants, rope]
```

改成：

```mdx
related: [qk-norm, gated-attention, attention-variants, rope, params-flops]
```

- [ ] **Step 9: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/params-flops.spec.ts`
Expected：`24 page(s) built`；`8 passed`。

- [ ] **Step 10: README**

`README.md`，「联动高亮」那一条，在 weight-tying 的 key 后面加上本页的：

原文：

```markdown
「嵌入相关的参数」一列）。
```

改成：

```markdown
「嵌入相关的参数」一列）；params-flops 的 `embed`、`attn`、`ffn`（可调图里参数的三类行和 `count_params` 里对应的三行）、`ctx`（QKᵀ 和 AV 那一行 FLOPs 和 `train_flops` 里的 `ctx` 一行）。
```

`README.md`，「手撕代码」一节：

原文：

```markdown
`transformer/hyper_connections_attnres.py`（mHC 的 Sinkhorn 投影和一层 mHC、Full AttnRes 的一层输入，NumPy）、
```

改成：

```markdown
`transformer/hyper_connections_attnres.py`（mHC 的 Sinkhorn 投影和一层 mHC、Full AttnRes 的一层输入，NumPy）、`transformer/params_flops.py`（从模型配置数参数、估算训练 FLOPs 和训练时间，纯 Python；测试用 PyTorch 的 `FlopCounterMode` 核对 FLOPs）、
```

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  333 passed (333)`；pytest `114 passed`；`24 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`291 passed`、`11 skipped`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 12: 新页面和全站人工过一遍**

`npm run preview`，打开首页 `http://localhost:4399/`：
- transformer 卡片是「11 个知识点 · 56 题」，coding 卡片是「12 个知识点 · 16 题」。
- `/transformer/` 模块页的顺序是 SDPA 与 causal mask → QK-norm 与 attention logit 增长 → MHA / MQA / GQA / MLA → Gated attention 与 attention sink → norm 的位置 → LayerNorm、RMSNorm 与 DyT → FFN 与 GLU 变体（SwiGLU）→ 残差流视角 → 残差连接的扩展：HC / mHC / AttnRes → Weight Tying 与 Embedding 设计 → 参数量与 FLOPs（6ND）。hyper-connections-attnres、params-flops 标「含手撕」，residual-stream、weight-tying 不标。
- `/coding/` 的「其他模块中的手撕」里多了 hyper-connections-attnres、params-flops。
- 打开 params-flops 页，1280 宽和 390 宽、亮色和暗色各看一次：
  - 章节编号 01 到 06；
  - 6 个滑块的名字和读数各占一行，读数（例如「SwiGLU ×1.3」「GQA 8 组」）不换行；
  - 参数和 FLOPs 两组条的名字、条和数值三列对齐，数值（例如「56.37 亿 · 70.2%」）不换行；
  - 把序列长度拖到 128K，attention 那一行变长，参数不变；
  - 鼠标移到「QKᵀ 和 AV」那一行（手机上点一下），「手撕」里 `ctx = …` 那一行一起高亮；移到 W_E 或 W_U 那一行，两行一起亮，代码里 `embed = …` 那一行也亮；
  - 推导里的长公式在自己的框里横向滚动；
  - `MFU` 的弹框里没有指向本页的链接，`GQA` 的弹框指向 attention-variants 页。
- 四个新页面底部「相关知识点」的链接都能点通，而且对面的页面也链回来：
  - norm-placement ↔ residual-stream、norm-placement ↔ hyper-connections-attnres、residual-stream ↔ hyper-connections-attnres、residual-stream ↔ weight-tying；
  - params-flops ↔ glu-ffn、weight-tying、attention-variants、attention-basics。
- 题库页（`/quiz/`）：总数 82，概念 28、对比 14、计算 19、开放 10、手撕 11；按模块筛选 transformer 是 56 道。
- 搜索页（`/search/`）：搜 `logit lens`、`Sinkhorn`、`weight tying`、`6ND`，结果里分别有 residual-stream、hyper-connections-attnres、weight-tying、params-flops。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

发现问题时，回到对应的任务修，修完在这个任务里重新跑 Step 11。

- [ ] **Step 13: 提交**

```bash
git add solutions/transformer/params_flops.py solutions/transformer/test_params_flops.py tests/e2e/params-flops.spec.ts src/content/topics/transformer/params-flops.mdx src/data/glossary.ts src/content/topics/transformer/glu-ffn.mdx src/content/topics/transformer/weight-tying.mdx src/content/topics/transformer/attention-variants.mdx src/content/topics/transformer/attention-basics.mdx README.md
git commit -m "feat: params-flops topic with a parameter and FLOPs solution, tests and E2E; link it from the attention, FFN and weight-tying pages"
```

---
## Self-review

**1. 需求覆盖**

| 需求 | 在哪里 |
|---|---|
| residual-stream：order 8、4 题、静态图 | Task 2（`ResidualStream`）、Task 3 |
| hyper-connections-attnres：order 9、5 题、Compare 三个面板（标准残差、mHC、AttnRes）、手撕 | Task 4（`DepthMix`）、Task 5（Sinkhorn、一层 mHC、Full AttnRes，7 个 pytest） |
| weight-tying：order 10、4 题、必须有图 | Task 6（`TieBlock`）、Task 7 |
| params-flops：order 11、6 题、Explorable；`count_params` / `train_flops` 用公开配置测试 | Task 6（`countParams`）、Task 8（`ParamsFlopsExplorer`）、Task 9（6 个 Hugging Face 总数、PyTorch 模块的 `parameters()`、`FlopCounterMode` 精确相等） |
| 每个知识点至少 1 张图（spec §1） | Task 2、4、6、8；Design decision 2 |
| 对比题只比图里画的东西 | Design decision 2。residual-stream、hyper-connections-attnres、weight-tying 的 E2E 断言对比题和「回看图示」链接一样多（0、1、1）；params-flops 没有对比题 |
| 测试抓得住典型的错误 | 每个有代码的任务都有「确认测试抓得住典型的错误」一步，预期的失败数都实际跑过：Sinkhorn 只做行归一化、忘了 exp、key 不过 RMSNorm、共享时多数输出矩阵、GQA 按 query head 数 K/V、FLOPs 只算前向、漏掉输出矩阵、attention 只算一半、隐藏维度向下取整 |
| 反向链接：norm-placement 加 residual-stream 和 hyper-connections-attnres；glu-ffn、attention-variants、attention-basics 各加 params-flops | Task 3 Step 4、Task 5 Step 8；Task 9 Step 8 |
| 缩写 `HC`、`MFU`、`KDA`、`MSAR` 在单独使用之前登记 | Task 5 Step 6（页面在 Step 7）、Task 9 Step 6（页面在 Step 7） |
| `related` 双向，并且由检查保证（可选项） | Task 1：构建时检查；`samples.spec.ts` 继续在 E2E 里查 |
| 复用 `swiglu_hidden`，`multiple_of` 256 / 1024 / 4096 | Task 9 的 pytest 从 `glu_ffn` import；Task 8 的 `swigluHidden` 单元测试锁定 11008、14336、28672 |
| 共有的事实按页面上的写法：$\sqrt{65} = 8.06$、12.5%、1/8；$4d^2 + 8d^2 = 12d^2$；Llama 3 8B $13d^2$；$6ND$ 写成公式 | residual-stream 的 `resid-paths`；params-flops 的 keyPoints、`params-flops-count`；pytest `test_a_layer_is_12d2_and_llama3_8b_is_13d2` |
| 2026-06 以后的事实只来自前沿文件或摘要 | Design decision 12；「核对过的数字」里这些论文都标了「摘要」 |
| 文字颜色只用四种变量；CSS 只追加、带前缀 | 四节 CSS（`rsf__`、`dm__`、`tbk__`、`pfx__`）都只用 `--text`、`--text-2`、`--accent` 做文字颜色 |
| 单元测试用 `renderToStaticMarkup`；手机 390 宽不溢出 | 四个组件测试；每个页面的 E2E 都有 `expectFiguresFit`，`smoke.spec.ts` 查每一页 |
| 端口：计划里写 4399 | Global Constraints；每个 E2E 步骤 |

**2. 占位符检查：** 没有 TBD、TODO，也没有「同 Task N」。每个新文件都给了完整内容：MDX、解法、测试、spec 都是从演练副本里逐字拷出来的。每处修改都给了原文和替换后的文字，原文在执行到那一步时在文件里只出现一次。

**3. 名字和类型一致性：**
- 联动 key：
  - `DepthMix` 的 `hl="ds"`（mHC 的两个 Heatmap）和 `hl="depth"`（AttnRes 的 Heatmap），对应 `hyper_connections_attnres.py` 的两行 `@hl:ds` 和一行 `@hl:depth`，也对应 README 和 `hyper-connections-attnres.spec.ts`（32 格、21 格，代码行 2 和 1）。
  - `TieBlock` 的 `hl="emb"`（两个矩阵和参数条的词表段）对应维度表第 1 列的 `hl: 'emb'`，也对应 README 和 `weight-tying.spec.ts`（不共享 4 个、共享 3 个，表格 2 格）。
  - `ParamsFlopsExplorer` 的 `data-hl="embed|attn|ffn|ctx"` 对应 `params_flops.py` 的四行 `@hl`，也对应 README 和 `params-flops.spec.ts`。
- E2E 用到的类名和文字都来自同一份组件或内容：
  - `.rsf__sub`、`.rsf__ln`、`.rsf__add`、`.rsf__f .viz-block__label`、`.rsf__lens`、`.rsf__bar`；
  - `.cmp__name`、`.cmp__from`、`[data-cmp-panel]`、`thead th.cmp__key`；
  - `.viz-heat__cell--masked`、`.tbk__mat .viz-block__label`、`.tbk__tie`、`.tbk__seg`、`.tbk__seg-pct`；
  - `[data-pfx] .pfx__name`、`.pfx__val`、`[data-v=…]`；
  - `.ac__file`、`.ac__ln`、`.ac__mark--warn|ask`；
  - 缩写的 id 是 `#gl-hc`、`#gl-msar`、`#gl-kda`、`#gl-mfu`、`#gl-ln`、`#gl-gqa`，也就是缩写转小写。
- 解法函数名和测试的 import 一致：`sinkhorn`、`mhc_coeffs`、`mhc_layer`、`attn_res`、`sigmoid`、`softmax`；`count_params`、`train_flops`、`train_days`；`swiglu_hidden` 来自 `glu_ffn`。
- 页面引用的数字和测试锁定的一致：
  - 32、74.0%、21、95.3%；
  - 0.80、0.26、`1 2 3 4 5 6`；
  - 12.36 亿、14.98 亿、21.3%、35.1%、13.1%；
  - 80.30 亿、14336、5.79×10¹⁰、22.2%、67.38 亿、11008、4.61×10¹⁰、14.0%、83.9%；
  - 8,030,261,248、6,738,415,616、39.1%、44.5%。
- 测试数量逐任务累加，和 File Structure 里的表一致：Vitest 303 → 333，pytest 94 → 114，页面 20 → 24，E2E 255 → 291 passed，skipped 一直是 11。

**4. 已知的取舍：**
- residual-stream 路径图里的 $g = 0.5$ 是示意。真实模型每个子层的雅可比大小因层而异，这张图只表达「路径的条数集中在中等长度，梯度集中在更短的路径」。
- hyper-connections-attnres 的三个面板都是玩具数字：AttnRes 的 logits、mHC 的 logits 都是手写的。图注写明了「玩具」，读数只说明性质（行和、列和、$\sigma_2$ 变小），不对应真实模型。
- weight-tying 的「不共享」是把 Llama 3.2 1B 的配置改了一处，不是一个真实存在的模型。图注写明了。
- params-flops 的口径按完整的 $T\times T$ 算 attention，比按 causal 减半的写法（Kaplan 表 1）大一倍。页面在 `params-flops-attn` 里说明了两种口径，可调图和代码都用完整的，和 attention-basics 一致。
- params-flops 的可调图不画 norm 的参数（最多占万分之一点几），图注写「不到总数的千分之一」。
- 两份参数计数（TS 和 Python）是重复的代码。合并要么让页面依赖 Python，要么让解法依赖 TS，都不划算；两边都对着同样的 6 个公开总数测试，不会悄悄分叉。
- 构建时的双向检查和 `samples.spec.ts` 的双向检查是重复的。保留后者，是因为 E2E 还检查页面上实际渲染出来的链接；以后如果觉得重复，可以删掉 E2E 里读内容文件的那一半。
- `test_params_flops.py` 的小模型用 `repeat_interleave` 展开 K、V。这是测试代码，不是题目或答案，`quiz-bank.spec.ts` 只查题库，不受影响。
