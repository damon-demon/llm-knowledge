# Plan 7b：线性 attention、状态空间模型与混合架构 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 第二阶段第 4 批（architectures 模块，D24、D42）的第二份计划。7b 写线性 attention、状态空间模型、delta rule 家族和混合架构四个知识点，共 21 题，是 architectures 模块的第 4 到第 7 页。另外按前沿文件 D 节之后「7b」一条，从已审的 gated-attention 指过来，并补齐 `related`。

本计划登记四个缩写：`SSM`、`SSD`（指向 mamba-ssm）、`TTT`（指向 deltanet-family）、`SWA`（指向 hybrid-architectures）；已有的 `KDA` 加 `topic: 'deltanet-family'`。做完以后 architectures 模块有 7 个知识点、38 道题。约定见 `.superpowers/sdd/batch1-conventions.md`；本计划的决定追加在那里的「7b 决定」一节（计划作者已经先写好了一版，执行时按实际情况更新）。本计划写成后放在 `docs/superpowers/plans/2026-12-17-plan-7b-linear-ssm-hybrid.md`。

| 知识点 | order | 图 | 手撕 | 题数 |
|---|---|---|---|---|
| `linear-attention`（线性 attention：从核化到 RNN 形式） | 4 | Compare（`LinAttnPanel`，四个面板，示意）：8 个 token 的因果 attention，softmax、并行形式、recurrent 形式、chunkwise 形式（块长 4）各显式算哪些对（36、36、0、20 对）、哪些对经过状态 S（0、0、36、16 对）、解码时存什么（8 组 k、v / 改用 recurrent / 1 个 S / 1 个 S）；维度表 4 行 × 4 列 | 必做，PyTorch：`linear_attention.py`（`elu_feature`、`decay_mask`、`parallel_form`、`recurrent_form`、`chunkwise_form`，可选的标量衰减 $\gamma$） | 5 |
| `mamba-ssm`（状态空间模型与 Mamba：选择性扫描与 SSD） | 5 | Explorable（`SsmScanExplorer`，示意）：一个通道、状态维度 1 的选择性 SSM 在 8 个 token 上展开，用 `Heatmap` 画 1-semiseparable 的衰减 mask；两个滑块：$A$（−0.1 到 −2.0）和第 4 个 token 的 $\Delta$（0 到 4，其他 token 都是 0.5）；读数是 $a_4$、$\bar b_4$、$L_{81}$ 和一句说明（跳过 / 忘得越多 / 重新开始） | 必做，PyTorch：`selective_ssm.py`（`zoh_discretize`、`selective_scan`、`ssd_matrix_form`） | 5 |
| `deltanet-family`（Delta rule 家族：DeltaNet、Gated DeltaNet 与 KDA） | 6 | Compare（`DeltaRulePanel`，四个面板，示意）：同一串写入（$k_1 \to v_1$、$k_2 \to v_2$、$k_3 \to v_3$，再写 $k_1 \to v_1'$）之后，线性 attention、DeltaNet、Gated DeltaNet（门 0.5）、KDA（门 1、1、0.25）留下的 4 × 3 状态和读每个 key 得到的值；维度表 4 行 × 3 列 | 必做，PyTorch：`deltanet_family.py`（四种单步更新、按时间的递推、DeltaNet 用 `WY` 表示的 chunkwise 形式） | 6 |
| `hybrid-architectures`（混合架构：线性层与 attention 层怎么配比） | 7 | Explorable（`HybridMemoryExplorer`，示意）：24 层的玩具模型；三个滑块：配比（另一种层 : full attention 层，0 : 1、1 : 1、3 : 1、5 : 1、7 : 1 和没有 full attention 层）、上下文长度（4K 到 1M）、另一种层（线性层 / 窗口 4K 的 SWA 层）；画层条带和解码时的 KV cache（full attention 层复用 `kvCacheBytes`，线性层的状态是常数，SWA 层取 $\min(W, T)$） | 可选，不做（图里的数已经由 `hybrid-memory.test.tsx` 精确核对，见 Design decision 7） | 5 |

**Architecture:**
- **Task 1、3、5、7 是四张图，各排在用它的知识点之前。**
  - 数据和几何放在 `src/lib/`，是纯函数，用 Vitest 测；组件用 `renderToStaticMarkup` 测。
  - `LinAttnPanel`、`DeltaRulePanel` 是 Compare 面板里的静态组件（构建时渲染，不加 `client:` 指令），按 `kind` 画一个面板；`SsmScanExplorer`、`HybridMemoryExplorer` 是 Explorable（`client:visible`），画图的是命名导出的纯组件 `SsmScanPlot({ A, d4 })`、`HybridMemoryPlot({ r, mode, T })`。单元测试直接渲染纯组件，不经过滑块。
- **Task 2、4、6 各写一个带手撕的知识点：** 解法和 pytest（`solutions/architectures/`）、内容（MDX）、E2E，以及前面页面的指向和 `related`。代码里带 `@hl` 的行和图联动。**Task 8** 写 hybrid-architectures：没有手撕，联动只在图里。
- **已有页面只改指向和 `related`：** 一共 30 处「原文 / 改成」。18 处的原文在 7b 之前就有，锚在 8 个位置上：README 的三个固定位置（图组件清单、联动 key 清单、现有的解法）用了 11 次，`src/data/glossary.ts` 的词条列表末尾 3 次、`KDA` 一条 1 次，`tests/e2e/hyper-connections-attnres.spec.ts` 的一条测试 1 次，gated-attention 的两处各 1 次。另外 12 处的原文是本计划前面的任务写的（linear-attention、mamba-ssm、deltanet-family 的 `related` 和各一两句）。前一类在末尾「依赖已有页面的原文」一节逐条列出，每条都给了对不上时怎么办。
- **缩写和 `related` 在用到的那个任务里补齐。** 构建检查 `related` 必须双向，所以每个任务把两边一起改。

**Tech Stack:**
- Astro 7.5（static）+ MDX、React 19（`@astrojs/react`）
- Vitest 4（`react-dom/server` 的 `renderToStaticMarkup`）、Playwright
- Python 3.12+ / pytest 9。三个解法都用 PyTorch（已经是依赖）。`test_deltanet_family.py` 从同一个目录的 `linear_attention` 导入 `recurrent_form` 做对照（pytest 的 rootdir 导入方式把测试文件所在的目录放进 `sys.path`，`pytest.ini` 不用改）。
- 不新增依赖

**相关文档：**
- Spec：`docs/superpowers/specs/2026-12-14-llm-interview-review-site-design.md`。主要看 §3 第 6 行（architectures）、§5.2 头部字段、§5.3 手撕代码、§7.2 交互组件（Explorable）、§7.3 对比规则、§7.4 联动、§9 准确性、§10 质量检查。
- 前沿检索：`.superpowers/sdd/phase2-batch4-frontier.md`。相关的条目：
  - A 节：A4 linear-attention、A5 mamba-ssm、A6 deltanet-family、A7 hybrid-architectures，以及它们引用的 B、C 条目。
  - D 节：表格的第 4–7 行和表格之后的说明（7b 的反向链接、建议的 `related`、题目 id 前缀 `linattn-`、`mamba-`、`delta-`、`hyb-arch-`、解法文件名和跨文件的 import、要登记和不要写的缩写、可复用的组件、写作口径、要核对的 [记忆] 条目）。
  - E 节（全部按建议执行，D42）：E10（已审页面只做最小改动）、E11、E12（对比题）、E13（示意数据）、E15（2026 年 6 月以后的论文只放面试追问）。
- 第 1 批约定和 5a–7a 的决定：`.superpowers/sdd/batch1-conventions.md`（4a 终审的措辞、「5c 审核后确认的事实」里的公式宽度规则、「5d 审核后确认的事实」里 `torch.where` 和「推测」的写法、「6a」「6b」「6c」「7a 审核后确认的事实」，以及「7a 决定」里踩到的坑）。
- 上一份计划：`docs/superpowers/plans/2026-12-17-plan-7a-moe.md`，格式和检查顺序与本计划一样。
- 内容范例：`src/content/topics/architectures/moe-fine-grained-shared.mdx`（Compare + 维度表）、`src/content/topics/architectures/moe-basics.mdx`（Explorable）、`src/components/viz/KvCacheExplorer.tsx` 和 `src/lib/kv-cache.ts`（`kvCacheBytes`，Task 7 复用）、`src/components/viz/primitives/Heatmap.tsx`（Task 3 复用）、`src/components/compare/Compare.astro`。

**前置条件和分支：** 7a（`plan-7a-moe` 分支上的 6 个任务和审核修正 `517488c`、`63b0906`、`0f76e56`）已经合进 `main`（`0f76e56`）；本计划提交在 `plan-7b-linear-ssm-hybrid` 分支上（控制方从 `main` 建），执行也在这个分支上。开始前确认：

```bash
git switch plan-7b-linear-ssm-hybrid
test -f docs/superpowers/plans/2026-12-17-plan-7b-linear-ssm-hybrid.md && test -f docs/superpowers/plans/2026-12-17-plan-7a-moe.md && grep -q "^title: Gated attention 与 attention sink$" src/content/topics/transformer/gated-attention.mdx && grep -q "^title: MoE 细粒度专家与共享专家（DeepSeekMoE）$" src/content/topics/architectures/moe-fine-grained-shared.mdx && grep -q "^title: MHA / MQA / GQA / MLA$" src/content/topics/transformer/attention-variants.mdx && grep -q "^title: 残差连接的扩展：HC / mHC / AttnRes$" src/content/topics/transformer/hyper-connections-attnres.mdx && grep -q "^export function kvCacheBytes" src/lib/kv-cache.ts && grep -qF 'stats[${i}].value' src/lib/content-checks.ts && grep -q "^pythonpath = solutions/alignment-rl solutions/transformer$" pytest.ini && ! test -e src/content/topics/architectures/linear-attention.mdx && ! test -e solutions/architectures/linear_attention.py && echo "ready for plan 7b"
```

Expected：打印 `ready for plan 7b`。没有打印就停下，找控制方确认分支。然后按末尾「依赖已有页面的原文」一节的检查命令逐条确认；有对不上的，按那一节的说明处理。

## Design decisions

1. **任务顺序和 order。** `LinAttnPanel`（Task 1）→ linear-attention（2）→ `SsmScanExplorer`（3）→ mamba-ssm（4）→ `DeltaRulePanel`（5）→ deltanet-family（6）→ `HybridMemoryExplorer`（7）→ hybrid-architectures（8）。order 按前沿文件 D 表：4、5、6、7，排在 7a 的三页后面。后面的页面引用前面的页面，`related` 随页面出现两边一起补：linear-attention 在 Task 2 时 `related` 是空的，Task 4、6、8 依次加上后面三页。
2. **2026 年 6 月以后的论文（arXiv 编号 2606 起）严格只放进面试追问（D36、E11、E15）。**
   - 它们不出现在 keyPoints、stats、summary、正文的 `Callout`、「直觉」「推导」、图注和图里的文字里（D39）；只在题目答案里以「**追问：…**」开头的段落里出现，写成「2026 年的 2612.08728」，限定词照搬摘要（「摘要说」「在 X 上」「认为」），版本不同时标版本（2610.38255 v2、2608.12149 v4）。本计划用到的：linear-attention 的 2609.16183、2611.32969；mamba-ssm 的 2609.07681、2609.16183；deltanet-family 的 2607.07953、2607.24653、2608.07110、2609.24797、2610.38255、2612.08728；hybrid-architectures 的 2606.15007、2606.16429、2608.12149、2608.30320、2612.20573。
   - 2601.22156、2602.01763、2603.15569、2605.08738、2605.16640、2605.22791 早于 2026 年 6 月，可以进正文和 keyPoints；照年份规则写 `year: 2026`。
3. **对比题：四页各一道，照 6a–7a（E12）。** `linattn-compare`、`delta-compare` 是 Compare 页；`mamba-compare`（把第 4 个 token 的 $\Delta$ 从 0 拖到 4、再把 $A$ 拖到 −2.0，mask 和读数怎么变）、`hyb-arch-compare`（3 : 1 时线性混合和 SWA 混合在 4K、1M 上省下的 KV cache）是 Explorable 页。题干都以「对照本页「图示」一节，…」开头，只比图里画出来的东西（hybrid 那道只比显存，最后一句说明召回在图里看不出来）。**要用户在批次审核时确认**：不同意的话，两个 Explorable 页的那道改成「概念」题（id、题数不变），两个 spec 里「↑ 回看图示对比」的计数（`.qi__fig`）和 `data-type="对比"` 的计数改成 0。
4. **linear-attention 的图（Task 1，`LinAttnPanel`，示意）。** 8 × 8 的格子，行是 query、列是 key，上三角是看不见的（表面色、虚线描边）。softmax 和并行形式显式算下三角的 36 对；recurrent 形式的 36 对都经过状态 S（另一种颜色）；chunkwise 形式块长 4，块内的 20 对显式算、块间的 16 对经过 S。下面一行是解码时存的东西：softmax 是 8 组 k、v，recurrent 和 chunkwise 是一个 S。联动 key：`pair`、`state`、`chunk`。格子只表示每一对怎么算，不表示打分的大小。
5. **mamba-ssm 的图（Task 3，`SsmScanExplorer`，示意）。** 一个通道、状态维度 1，$a_t = \exp(\Delta_t A)$，$\bar b_t = (\exp(\Delta_t A) - 1)/A$（`ZOH`）；mask $L_{ij} = a_{j+1} \cdots a_i$（$j \le i$）用 `Heatmap` 画，值就是深浅。初始 $A = −0.5$、$\Delta_4 = 2$：$a_4 = 0.368$、$\bar b_4 = 1.264$、$L_{81} = 0.082$；$\Delta_4 = 0$ 时第 4 个 token 被跳过（$a_4 = 1$、$\bar b_4 = 0$）；$A = −2$、$\Delta_4 = 4$ 时 $a_4 \approx 0$，前 3 个 token 被清掉。外框是穿过第 4 个 token 的 15 格（`pointer-events: none`，靠读数和代码行点亮）。联动 key：`mask`、`scan`、`zoh`。
6. **deltanet-family 的图（Task 5，`DeltaRulePanel`，示意）。** 玩具和四个状态见 Task 5 开头；格子的 `fill-opacity` 就是值（CSS 不设 `fill-opacity`，免得盖掉属性）。key 是两两正交的单位向量、$\beta = 1$，只有最后一次写入带门，门的数是随手取的。联动 key：`erase`（四个面板 k₁ 那一列、四行读 k₁、维度表「同一个 key 再写一次」一列）、`decay`（Gated DeltaNet 的 k₂、k₃ 两列和读数、「衰减」一列）、`channel`（KDA 的 k₃ 一列和读数）。状态的记号照 DeltaNet、Gated DeltaNet：$S$ 是 $d_v \times d_k$、读出 $S q$；Kimi Linear 和 Gated DeltaNet-2 论文是转置的，页面的 `Callout` 和 `kda_step` 的注释都交代。
7. **hybrid-architectures 的图（Task 7，`HybridMemoryExplorer`，示意，E13）。** 玩具模型 24 层，形状是随手取的、不对应哪个模型：full attention 和 SWA 层每层每个 token 4 KiB（8 个 KV head、head 维度 128、BF16、batch 1，`kvCacheBytes` 算），SWA 窗口 4K，线性层每层的状态 1 MiB（16 个 128 × 128 的 FP32 矩阵）；每 $r + 1$ 层里最后一层是 full attention。显存按这些数精确算出（`src/lib/hybrid-memory.ts`），说明文字写「示意」。前沿文件建议的模型预设（Jamba、Kimi Linear、Gemma 3）没有做：各家的 KV 形状不同（MLA、GQA、窗口大小），放在同一个玩具上会让人误以为是真实显存；代表模型的配比写在 `hyb-arch-why` 的答案里。手撕是可选的、不做：显存的公式已经由 `hybrid-memory.test.tsx` 的 10 个测试锁定（3 : 1 时 75%、窗口不小于上下文时 SWA 不省、没有 full attention 层时和长度无关），再写一份 Python 只是重复。
8. **解法和测试。**
   - `linear_attention.py`（Task 2）：`elu_feature`、`decay_mask`（用 `torch.where`）、`parallel_form`、`recurrent_form`、`chunkwise_form`（块长不整除长度也行）。测试 16 个：mask 是因果的、按 $\gamma$ 的幂衰减；三种形式在 3 个 $\gamma$ 上一致；6 个块长（含不整除的）；不衰减时就是逐项求和的因果线性 attention；衰减按 $\gamma^{t-j}$ 加权；三种形式各自的因果性；`elu_feature` 为正。
   - `selective_ssm.py`（Task 4；不叫 `mamba_ssm.py`：PyPI 上的 `mamba_ssm` 包同名，装了的人会导入错）：`zoh_discretize`、`selective_scan`、`ssd_matrix_form`（mask 用 `torch.where` 把 $j > i$ 设成 $-\infty$ 再取 `exp`）。测试 11 个：`ZOH` 是一步的精确解、两个极限（$\Delta = 0$ 和一阶近似）、和 Task 3 的 TS 同样的数（$a_4$、$\bar b_4$、$L_{81}$）、扫描和矩阵形式在两个 $A$ 上一致、时不变时是卷积、大 $\Delta$ 重置、$\Delta = 0$ 跳过、长序列上矩阵形式没有 NaN、两种形式的因果性。
   - `deltanet_family.py`（Task 6）：`linear_step`、`delta_step`、`gated_delta_step`、`kda_step`、`recurrent`、`chunkwise_delta`（`torch.linalg.solve_triangular` 解 `WY` 的下三角方程组）。测试 15 个：单位 key 精确覆盖、不碰正交的 key；自动求导核对 delta rule 是一步梯度下降；闭式和 KDA 论文的转置写法；几种退化关系；门在写入之前；和 Task 5 的 TS 同样的四个状态；`delta-rule` 一题的数；$\beta = 2$ 反射、没归一化的 key 会发散；只叠加的递推等于 `linear_attention` 的 `recurrent_form`；5 个块长上 chunkwise 和递推一致；因果性。
   - 三组孪生实现（线性 attention 的三种形式和计数、SSM 的 mask、delta rule 的四种更新）两边都有能区分方案的测试：每个「确认测试抓得住典型的错误」一步写了另一边对应的那个错误。
9. **联动 key**（每页里一个 key 只表示一种东西，见下表）。
10. **缩写。** 登记 `SSM`、`SSD`（`topic: 'mamba-ssm'`，Task 4）、`TTT`（`topic: 'deltanet-family'`，Task 6）、`SWA`（`topic: 'hybrid-architectures'`，Task 8）；`KDA` 加 `topic: 'deltanet-family'`（Task 6）。`KDA` 有了 `topic` 以后，已审的 hyper-connections-attnres 页面上 `KDA` 的弹出框会出现「→ 详解」，那一页的 spec 原来断言「没有详解链接」，Task 6 改这一条断言（页面本身不改）。
    - 正文用到的全大写词都已登记（`KV`、`GQA`、`MLA`、`MHA`、`MQA`、`RNN`、`FFN`、`MLP`、`LLM`、`GPU`、`BF16`、`FP32`、`KL`、`RoPE`、`MoE`、`KDA` 等）。
    - 放进反引号的方法名、模型名和术语：`GLA`、`RWKV`、`WKV`、`JRT`、`MQAR`、`ZOH`、`MIMO`、`Mamba-3B`、`WY`、`UT`、`DPLR`、`GEMM`、`SDA`、`RULER`、`MAC`、`MAG`、`MAL`、`TTT-Linear`、`TTT-MLP`、`RWKV-6`、`RWKV-7`、`ParaTTT`、`Modular TTT`、`Kimi K3`、`HGRN`、`HGRN-2`、`NoPE`、`RADLADS`、`HALO`、`HypeNet`、`HyPE`、`CW-KDN`、`FK2R`、`QSA`、`Taylor-Calibrate`、`Nemotron 3 Ultra`、`Qwen3.8-Flash-Next`、`Mixtral`、`Llama-3.1-8B`、`Qwen2.5-3B-Instruct`、`Llama-3.2-3B-Instruct`、`Qwen3`、`Qwen3-4B`、`Qwen3.5-4B`、`Granite-4.0-H-Micro`。论文名和架构名直接写：DeltaNet、Gated DeltaNet、Gated DeltaNet-2、KDA、Kimi Linear、Titans、Mamba、Mamba-2、Mamba-3、RetNet、Based、Zoology、DeltaProduct、Jamba、MiniMax-01、Nemotron-H、Qwen3-Next、Gemma 3、xLSTM。
    - 正文里不写：`GDN`（写 Gated DeltaNet）、`HLA`、`LBL`、`EP`、`dLLM`、`MDLM`。完整检查里有一条 `grep -nwE` 核对（论文标题里的不算）。
    - 标题、`summary`、`stats` 的 `label` 和 `value`、词条的 `full` / `zh` / `desc` 是纯文字（D49，「7a 审核后确认的事实」）：没有 `$` 公式和反引号，也不能有没登记的全大写词。所以 deltanet-family 的标题不写 `RWKV-7`，`summary` 不写 `WY`；`HGRN-2` 只在 keyPoints 和答案里。
11. **写作口径（前沿文件 D 节）。**
    - 「线性」只指 token 混合的计算量随长度线性增长：linear-attention 的「线性」就是这个意思；hybrid-architectures 一开头说明「线性层」指线性 attention、Mamba、delta rule 这一类；KV cache 随长度的增长写「和长度成正比」。
    - Mamba 不叫线性 attention：mamba-ssm 写的是 Mamba-2 的递推「和带衰减 mask 的线性 attention 算的是同一个输出」（对偶）。
    - Kimi Linear 摘要的「KV cache 用量最多降低 75%」和「3 : 1 时只有 1/4 的层存 KV」是两件事：hybrid-architectures 的答案照摘要写前者，推导里单独一段说明两者不是同一个结论。
    - 总参数和激活参数都写出来（「48B 总参、3B 激活」「456B 总参、45.9B 激活」）；只在一个设置里测过的结论写明设置（模型规模、token 数、基准、输入输出长度），keyPoints 和 stats 的 label 也写。
12. **`related`（7b 做完以后）。**
    - 新页面：linear-attention `[mamba-ssm, deltanet-family, hybrid-architectures]`；mamba-ssm `[linear-attention, deltanet-family, hybrid-architectures]`；deltanet-family `[linear-attention, mamba-ssm, hybrid-architectures]`；hybrid-architectures `[linear-attention, mamba-ssm, deltanet-family, gated-attention]`。前沿文件建议的 `sparse-attention` 是 7c 才建的页面，先不放。
    - 已有页面：gated-attention 加 `hybrid-architectures`（3 → 4）。attention-basics、hyper-connections-attnres、attention-variants 不改，`related` 也不加它们：新页面只按页面标题在正文里指过去（linear-attention 指「SDPA 与 causal mask」那一页两次，deltanet-family 指「残差连接的扩展：HC / mHC / AttnRes」那一页一次，hybrid-architectures 指「MHA / MQA / GQA / MLA」那一页一次）。
13. **已审页面的最小改动（E10）。** gated-attention 是 `reviewed: true` 的页面：不改 `reviewed`、`updated`，也不动别的内容；改了什么列进「7b 决定」，让用户在批次审核时一起看。
    - gated-attention：2608.12149 那一条的结尾（「…平均下游准确率就相对下降 21.9% 到 63.6%」后面）加括号「（混合架构本身见「混合架构：线性层与 attention 层怎么配比」那一页）」；`related` 加 `hybrid-architectures`。第 46 行 Qwen3-Next 那一句可选的第二个链接不加。
    - hyper-connections-attnres（`reviewed: true`）：页面不改，只改它的 spec 里 `KDA` 那一条断言（Design decision 10）。
    - 只有新页面写 `updated: 2026-12-16`；被改的已有页面保留原来的 `updated`。
14. **指向还没有的页面和模块只写纯文字。** 7c 才建的页面（sparse-attention 等）、还不存在的模块（inference、hardware、long-context、position-encoding、pretraining、papers）都只写事实，不加链接；hybrid-architectures 只在一道追问里写「稀疏 attention 本身不在本页展开」。
15. **图里文字的宽度（D43）。** 有自己画的 SVG 标签的三个 spec 在「figures fit」一条里断言 `getComputedTextLength()`：linear-attention 两个 S 方块里的字不超过方块宽减 3，deltanet-family 的行标（`text-anchor="end"`）不超过左边留白 34 减 4 再减 3，hybrid-architectures 的四个标签不超过条宽 310 减 3、最上面两个加起来也不超过（在读数最长的 1M 时量）。mamba-ssm 的行列标签由已有的 `Heatmap` 画，spec 只数它们的个数（16），全站的 `expectFiguresFit` 查图不溢出。四张图都没有虚线的强调色块（D41 不涉及）：linear-attention 看不见的格子是表面色填充、`--viz-muted` 虚线描边；没有透明的命中线（D48 不涉及），mamba-ssm 的外框 `pointer-events: none`。
16. **只读了摘要的论文和 2026 年 6 月以后的论文。** 本计划读了原文核对的是 2026 年 6 月以前的论文（见「核对过的数字」）；2026 年 6 月以后的只用了 arXiv 摘要和前沿文件，措辞照摘要，限定词照搬。论文的推测写「认为」「推测」（Jamba 说 Mamba 层可能提供了隐式的位置信息，写「作者推测」）。

### 联动 key

| 页面 | key | 图里 | 代码里（`@hl` 行） |
|---|---|---|---|
| linear-attention | `pair` | softmax、并行形式和 chunkwise 形式面板里显式算的格子、四个面板读数的第一行 | `parallel_form` 里 `scores = (q @ k.T) * decay_mask(...)` |
| | `state` | recurrent 形式面板里经过 S 的格子、两个面板里的 S、它们读数的第二行 | `recurrent_form` 里 `S = gamma * S + torch.outer(v[t], k[t])` |
| | `chunk` | chunkwise 形式面板里块间经过 S 的格子 | `chunkwise_form` 里 `inter = (qc @ S.T) * ...` |
| mamba-ssm | `mask` | 衰减 mask 的 36 个格子 | `ssd_matrix_form` 里算 `L` 的一行 |
| | `scan` | 穿过第 4 个 token 的外框、读数里 $L_{81}$ 那一行 | `selective_scan` 里 `h = A_bar[t] * h + B_bar[t] * x[t][:, None]` |
| | `zoh` | 读数里 $a_4$、$\bar b_4$ 那一行 | `zoh_discretize` 里算 `B_bar` 的一行 |
| deltanet-family | `erase` | 四个面板 k₁ 那一列、四行读 k₁、维度表「同一个 key 再写一次」一列 | `delta_step` 的 return |
| | `decay` | Gated DeltaNet 的 k₂、k₃ 两列和两行读数、维度表「衰减」一列 | `gated_delta_step` 的 return |
| | `channel` | KDA 的 k₃ 一列和读 k₃ 那一行 | `kda_step` 的 return |
| hybrid-architectures | `full` | full attention 的层块、第二根条里主色的一段、第一行读数 | 没有代码 |
| | `state` | 线性层的层块、第二行读数 | 没有代码 |
| | `window` | SWA 层的层块、第二根条里绿色的一段、第二行读数 | 没有代码 |

### 核对过的数字

标「全文」的是计划作者（和三个核对 agent）从 arXiv 取原文（HTML 默认是最新版）、读了对应小节核对的，括号里是读的版本；标「摘要」的只读了 arXiv 摘要。前沿文件里标 [记忆] 的配置数字（Jamba 的 1 : 7、MiniMax-01 的 7 : 1、Kimi Linear 的 3 : 1、Qwen3-Next 的 3 : 1、Gemma 3 的 5 : 1 和窗口 1024）都在下面核对过。**事实核对时请重新读一遍标「全文」的小节**，尤其是「最需要核对的事实」（「7b 决定」里列出）。

**版本：** 几个版本之间数字或说法不同的，页面都标了版本或避开了那个数：2402.18668（Based 的召回提升 v1 摘要是 6.22 个点、v2 正文是 10.36，页面不写这个数）、2608.12149（「12 个公开 checkpoint」和 21.9% 到 63.6% 只在 v3、v4 里，页面写 v4）、2610.38255（页面写 v2）、2507.06457（v2 的 HTML 说「will open-source」，摘要页说「open-sourced」，页面只写「训练了」）。

- **linear-attention**
  - 2006.16236（全文 v3，§3.2、§3.3、§3.4、摘要）：$\phi(x) = \operatorname{elu}(x) + 1$；因果时 $S_i$、$Z_i$ 可以常数时间更新，有分母 $\phi(Q_i)^\top Z_i$；复杂度从 $O(N^2)$ 到 $O(N)$；自回归生成长序列「up to 4000x」更快；标题「Transformers are RNNs」。
  - 2307.08621（全文 v4）：retention 有并行、recurrent、chunkwise recurrent 三种表示，每个 head 一个固定的 $\gamma$。2312.06635（全文 v6）：门由输入算出、每个 key 维度一个，去掉了分母（输出做 LayerNorm），FlashLinearAttention 用 chunkwise 形式。2305.13048（全文 v2）：`WKV` 按通道指数衰减，可以写成 recurrent 形式，最大 14B。
  - 2312.04927（全文 v1）：17 个 70M 到 1.4B 的模型，gated convolution 类模型和 attention 在 Pile 上的平均质量差距 82% 能用联想召回解释。2402.18668（全文 v2）：Based 约 20% 线性 attention、20% 滑动窗口 attention、60% gated convolution。2407.05483（全文 v1）：`JRT` 把上下文读两遍。2501.12352（全文 v3）：测试时回归的统一框架。
  - 2026 年 6 月以后（摘要）：2609.16183、2611.32969。
- **mamba-ssm**
  - 2312.00752（全文 v2，§2 式 4、§3、摘要；也查了 v1 的 PDF）：`ZOH` 离散化；论文没写 $\bar B \approx \Delta B$，也没提 Euler（这一点来自 2603.15569 §3.1.1：Mamba-1/2 发布的实现另做了一步近似）；$\Delta$ 过 softplus；$N = 16$；摘要说推理吞吐 5 倍，正文 4 到 5 倍；`Mamba-3B` 超过同样大小的 Transformer、和两倍大小的相当。
  - 2405.21060（全文 v1）：SSD；2 到 8 倍是 SSD 层比 Mamba 的融合扫描（图 10，$N = 64$），不是整个模型；状态维度一般取 64 或 128 左右。2510.04944（全文 v2）：推广到一般的对角 SSM，给出充要条件，softmax attention 没有这样的对偶。
  - 2603.15569（全文 v1）：改离散化、复数状态、`MIMO`；「一半的状态」是 `MIMO` 变体（64 对 Mamba-2 的 128）；1.5B 上下游平均比 Gated DeltaNet 高 0.6 个百分点，`MIMO` 再高 1.2。2406.07887（全文 v1）：8B、最多 3.5T token；43% Mamba-2、7% attention、50% MLP，12 个任务平均高 2.65 分；预计生成时最多快 8 倍。2410.03810（全文 v3）：常数大小的 Mamba「may struggle」复制；规模随长度成正比增长是充分条件，没有证明必要。
  - 2026 年 6 月以后（摘要）：2609.07681（v2，和 v1 的摘要相同）、2609.16183。
- **deltanet-family**
  - 2406.06484（全文 v6，§2.2、§3.1–3.4、摘要）：递推和广义 Householder 的说法；`WY` 表示；在线梯度下降的看法；1.3B、100B token 超过 Mamba 和 `GLA`；两种混合（隔层滑动窗口 attention、两层 global attention）超过强的 Transformer 基线；$q$、$k$ 做 L2 归一化（§3.3）。2102.11174（全文 v3，§4.2 式 20–25）：按误差写入的规则、动态学习率 $\beta$。
  - 2412.06464（全文 v3，式 10、§1、§4、摘要）：$\alpha_t \in (0, 1)$、参数化沿用 Mamba-2；「gating enables rapid memory erasure while the delta rule facilitates targeted updates」；1.3B、100B FineWeb-Edu token。2510.26692（全文 v2，§3 式 1、§4、§5.4、§6.2、摘要）：转置的记号；通道级的门；受约束的 `DPLR`，$a_t = \beta_t k_t$、$b_t = k_t \odot \alpha_t$，64k 以内接近 2 倍；3 : 1；MLA 层用 `NoPE`；48B 总参、3B 激活；受控对比 1.4T token，发布的模型 5.7T。2605.22791（全文 v2，§3.1 式 8–12、摘要）：擦除门 $d_k$ 维、写入门 $d_v$ 维；两个门都等于同一个标量 $\beta_t$ 时是 KDA；1.3B、100B FineWeb-Edu token。
  - 2411.12537（全文 v5，摘要、§4.2、定理 4）：只有正特征值的有限精度线性 RNN 解不了 parity；特征值扩到 $[-1, 1]$；单位阵减外积矩阵的乘积能学会任何正则语言（多层）。2502.10297（全文 v7）：每个 token 走 $n_h$ 步。2503.14456（全文 v2，摘要、§3、表 2、脚注）：向量门、上下文学习率、放宽的值替换；状态追踪、所有正则语言、$\mathsf{TC}^0$；2.9B 的模型一共见过 5.6T token（从 `RWKV-6` 的 checkpoint 接着训，3.1T 是 World v3 语料的大小）；负特征值只放开了一部分。
  - 2407.04620（全文 v4，摘要、§2.4、§2.6 定理 1）：`TTT-Linear`、`TTT-MLP`；125M 到 1.3B；Mamba 过了 16k 不再下降；$b = 16$。2501.00663（全文 v1，§3.1 式 8–14、§4、摘要）：惊讶度是损失对记忆的梯度；动量；遗忘相当于权重衰减；`MAC`、`MAG`、`MAL`；超过 2M。2505.23884（全文 v1，摘要）：FLOPs 利用率常低于 5%（每 16 或 64 个 token 更新一次）；2K 到 1M token 的块；非线性状态最多到模型参数的 40%。
  - 2026 年 6 月以后（摘要）：2607.07953、2607.24653（v2）、2608.07110、2609.24797、2610.38255（v2）、2612.08728。
- **hybrid-architectures**
  - 2403.19887（全文 v2，§1、§2、§3.1、表 1、§6.5、摘要）：4 个 Jamba 块、每块 8 层，attention : Mamba = 1 : 7，每隔一层用 MoE（16 个 expert、top-2）；52B 总参、12B 激活；int8 权重时单张 80GB GPU；256K；表 1（256K、16 bit）KV cache 4GB，`Mixtral` 32GB；§6.5（1.3B、250B token）「Presumably」Mamba 层提供隐式的位置信息。2408.12570（全文 v1）：Large 398B 总参、94B 激活，1 : 7。
  - 2501.08313（全文 v1，§1、§2、摘要）：每 7 层 lightning attention 后面接 1 层 softmax attention，共 80 层；32 个 expert；456B 总参、45.9B 激活；训练时最长 1M、推理外推到 4M（「at an affordable cost」）。
  - 2504.03624（全文 v4，§2.1、§2.6、摘要）：attention 层约 8%（8B 52 层里 4 层，56B 118 层里 10 层），其余是 FFN 和 Mamba-2 各半；「up to 3× faster」；3 倍是 8B 对 `Llama-3.1-8B`，输入 65536、生成 1024 个 token。
  - 2510.26692（全文 v2）：见 deltanet-family；摘要「reducing KV cache usage by up to 75% and achieving up to 6 times decoding throughput for a 1M context」，正文 6.3 倍。2605.08738（全文 v2，§3.1、§4.1）：Qwen3-Next 80B 模型 48 层，12 层 full attention、36 层线性 attention（Gated DeltaNet），作者来自 Qwen 团队；Qwen3-Next 没有官方的 arXiv 技术报告。
  - 2507.06457（全文 v2，摘要、§3.3、§3.4、§4.1、§4.3、§4.4）：72 个模型（340M / 20B token、1.3B / 100B token 各 36 个）；6 种线性层；24 : 1 到 3 : 1 和纯线性；340M 时单独最好的是 Gated DeltaNet、混合以后 6 : 1 的 `HGRN-2` 超过它；召回在 3 : 1 左右饱和；RetNet 召回接近 0；推荐 3 : 1 到 6 : 1，1.3B 时 KV cache 降到 1/4 到 1/7；「necessarily observational」。
  - 2602.01763（全文 v1，摘要、定理 1.1、定义 2.3）：$L$ 步序列函数复合；$L+1$ 层 full attention 足够；$L-1$ 层 full attention、每层后面各跟 $2^{3L^2}$ 层线性 attention 做不到，条件 $H d p \le n^{2^{-4L-2}}$；「of a theoretical nature」。2605.16640（全文 v1，摘要、定理 4.2）：parity 条件检索；常数精度；混合只需常数长度的 scratchpad，纯 gated attention 要多项式长，纯 Gated DeltaNet 没有类似的解法；单作者。
  - 2503.19786（全文 v1，§1、§2、§5.2、摘要）：5 个局部层配 1 个全局层，第一层是局部层；窗口 1024；128K（1B 模型 32K）；目的是降低长上下文的 KV cache；改变配比对困惑度影响很小，Gemma 2 是 1 : 1。2509.24552（全文 v3，摘要、§4.1）：滑动窗口 attention 和 xLSTM 的混合；窗口更大反而伤长上下文；训练时以 0.5 的概率取 128 或 2048 的窗口。
  - 2512.20569（全文 v1，摘要、§3、§4.2）：只把一层换回 softmax、短暂蒸馏、看 KL；`RADLADS`；教师 `Qwen2.5-3B-Instruct`、`Llama-3.2-3B-Instruct`；选层只用 5B 到 6B token（2601.22156 的表 1 给它记 25B，算的不是同一样东西，页面只用前者）。2601.22156（全文 v1，摘要、§5.1）：`HALO`、`HypeNet`、`HyPE`（线性层 RoPE、attention 层 `NoPE`）；以前的方法要超过 10B token；`Qwen3` 系列只用 2.3B token，不到预训练数据的 0.01%。
  - 2026 年 6 月以后（摘要）：2606.15007（550B 总参、55B 激活，20T token，1M，「up to ~6x」）、2606.16429（「up to an 88x improvement in a representative ablation」，4.9x 到 9.2x fewer tokens）、2608.12149（v4）、2608.30320（`Qwen3.8-Flash-Next`：125B 总参、6B 激活，另有 51B 的 n-gram 表；每 4 层 1 层 full attention，继续预训练时换成 `QSA`）、2612.20573（8 个蒸馏的 75% 混合 `Qwen3-4B`、`Qwen3.5-4B`、`Granite-4.0-H-Micro`；遮掉 softmax 前缀 cache 后单独的精确召回都是 0）。
  - 计划作者自己算的（不是论文的数）：玩具模型的显存（12 GiB、3 GiB、18 MiB、288 MiB、72.7%、74.7%、96 GiB）；MiniMax-01 的 80 层里 70 层 lightning、10 层 softmax（页面只写「共 80 层」）。

### 维度表和公式的余量

计划作者在演练树（`main` 的 `0f76e56` 加 Task 1–8 的提交）上用 `npx astro preview --port 4396 --host 127.0.0.1` 量过（执行时换成 4399）；表格余量是 1280 宽时表格容器宽减去表格按 `max-content` 排开的宽度，公式余量是每个 `.katex-display` 的 `clientWidth` 减去 `.katex-html > .katex-base` 的总宽，答案全部展开：

| 页面 | 表格余量（1280） | display 公式 | 最小余量 1280 / 390 | 390 页面横向溢出 | 390 会滚动的公式 |
|---|---|---|---|---|---|
| linear-attention | 165px | 5 | 424 / 14px | 0 | 无 |
| mamba-ssm | 没有表格 | 5 | 493 / 83px | 0 | 无 |
| deltanet-family | 154px | 7 | 423 / 13px | 0 | 无 |
| hybrid-architectures | 没有表格 | 4 | 461 / 51px | 0 | 无 |
| gated-attention | 147px（本计划不动） | 3 | 512px（1280） | 0 | 无 |

1280 上没有被截断的公式；没有 `\qquad`。390 上最紧的两个：linear-attention 推导里的 recurrent 形式（14px）和 deltanet-family 推导里块内状态的一行（13px），都是正的、不滚动。演练时 mamba-ssm 的 `ZOH` 写成一行在 390 上是 −61px，改成 `gathered` 两行；deltanet-family 的 `WY` 连乘写成两个括号相乘时 390 上多出 28px，改用 $\prod$；`delta-gates` 答案里 KDA 的递推一行时只剩 3.6px，改用 `aligned` 两行。

## Global Constraints

- **端口：** 绝不使用、也不探测 4321 端口（本机另有一个无关的服务）。
  - E2E 只用这一种方式运行：`env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`。只跑某个文件时在后面加路径，例如 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/linear-attention.spec.ts`。4399 是 6a–7a 执行时用的端口；控制方指定别的端口时，全文的 4399 一起换（计划作者演练时用的是 4396）。
  - E2E 测的是 `dist/`，改了代码或内容要先 `npm run build`。
  - Playwright 的 `webServer` 会复用已经在这个端口上的服务：跑 E2E 前先停掉自己开的 preview，否则测到的是旧的 `dist`。同一个检查出口只占一个端口；端口上已经有别人的服务时换一个空端口，不要动别人的进程。
  - 跑完用 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 确认没有输出，也就是没有残留进程。停服务只停自己开的，按 `lsof` 查到的 PID 停（`astro preview` 在有的终端里会自己转到后台，`Ctrl+C` 停不掉时按 PID 停）。
  - 只监听本机：预览用 `npx astro preview --port 4399 --host 127.0.0.1`，不绑定 `0.0.0.0`。
- **每个任务的检查顺序：** `npm run typecheck` → `npx vitest run` → `npm run test:py` → `npm run build` → E2E 全量 → 题数和措辞的 `grep`、`papers` 的核对。每一步的预期输出写在任务里。只加单元测试的任务也跑 E2E 全量：它的数字应该不变。本地 E2E 全量大约 1.5–3 分钟。机器负载很高时，偶尔有和本计划无关的测试在 `page.goto` 或点击上超时；单独重跑那个 spec 能过的，不算失败。
- **依赖：** 不新增任何 npm 或 Python 依赖。
- **日志和备份：** 写进 `.superpowers/sdd/7b-logs/`（`.superpowers/` 已经 gitignore；开始前 `mkdir -p .superpowers/sdd/7b-logs`），不要只放在 `/tmp`。这个目录里已经有计划作者演练时的日志和快照（`rec/`、`tmpl/`、`t*-*.log`），不用管，备份文件的名字和它们不冲突。
- **测量和悬停工具就地运行：** `.superpowers/sdd/tools/measure.mjs`、`hover-probe.mjs` 在仓库根目录直接 `node .superpowers/sdd/tools/…` 运行，不要拷进仓库根目录。
- **Python：** 用 `npm run test:py`，有 `.venv/` 就用里面的 Python。不要往全局 Python 里 `pip install`。只跑一个文件时在后面加路径：`npm run test:py -- solutions/architectures/test_linear_attention.py`。
  - 做「确认测试抓得住典型的错误」那几步时，先执行 `find solutions -name __pycache__ -prune -exec rm -rf {} +`，并在命令前加 `PYTHONDONTWRITEBYTECODE=1`：同一秒内改了文件、文件大小又没变时，Python 会用旧的 `.pyc`。加 `-o addopts=` 能看到失败的测试名。
  - 这几步改的文件都还没提交：恢复要靠备份，**不要用 `git checkout` / `git restore`**，那会把同一任务里其他还没提交的修改也一起冲掉。改之前 `cp <文件> .superpowers/sdd/7b-logs/<文件名>.bak`，看完 `cp` 回来，再用 `cmp` 确认和备份一样。
  - PyTorch 里的 mask 用 `torch.where` 选，不乘布尔值（「5d 审核后确认的事实」）：`decay_mask` 和 `ssd_matrix_form` 都这样写。
- **import 路径：**
  - `src/lib/**` 和 `src/components/viz/**` 用相对路径（`../../lib/linear-attention`），因为 Vitest 没有 `@/` 别名；
  - MDX 和 `.astro` 用 `@/`；
  - 解法和测试按模块名 import 同目录的文件：`from linear_attention import recurrent_form`、`from deltanet_family import …`。
- **内容规则：**
  - 界面和正文用中文，技术术语保留英文。只用公开资料，网站对整个互联网公开。使用包容性用语。
  - 新页面的头部：`reviewed: false`、`updated: 2026-12-16`；不用 YAML 锚点和 `<<:` 合并键。被改的已有页面不改 `updated`，`reviewed: true` 的页面也不改 `reviewed`。
  - YAML 的普通标量（不加引号的字符串）里不能有「空格 + 冒号 + 空格」：hybrid-architectures 的 `summary`、keyPoints 和两道题干里有「3 : 1」这样的配比，用单引号括起来（页面已经这样写了）。keyPoints 不能以反引号开头，最多 5 条（schema 的上限）。
  - `related` 只能指向已经存在的知识点，而且必须双向，最多 8 个。构建检查，`samples.spec.ts` 也查。每个任务结束时都要双向成立。
  - 正文的二级标题只有 `## 直觉`、`## 图示`、`## 推导`、`## 手撕`，按这个顺序（hybrid-architectures 没有 `## 手撕`）。「面试追问」和「论文」由页面自动生成。
  - 题目 `id` 用 kebab-case、全站唯一，前缀：`linattn-`、`mamba-`、`delta-`、`hyb-arch-`（不用 `hybrid-`：6c 的 hybrid-thinking 已经用了）。
  - 题目 `type` ∈ 概念 / 对比 / 计算 / 开放 / 手撕。答案是 Markdown + KaTeX。正文和答案都**不用表格**，用列表。
  - 「对比」题只写本页图示里真的画出来的对比，题干以「对照本页「图示」一节，…」开头：每道对比题都会出现「↑ 回看图示对比」。
  - 论文的 `year` 用 arXiv 编号的年份（`2501.00663` 是 2025，`2605.22791` 是 2026）；没有 arXiv 编号的不进 `papers`。`papers` 按 arXiv id 排序，标题和别的页面已有的写法一致。页面里按 id 引用的论文都进 `papers`（每个页面任务的完整检查里有一条命令核对）。
  - **2026 年 6 月以后的论文（D36）：** 见 Design decision 2。本计划里的内容已经按这个要求写好，照抄即可，不要自行增补数字。
  - keyPoint 写单篇论文的结论时带上 arXiv 号。
  - 全大写缩写（至少两个大写字母）必须已经登记在 `src/data/glossary.ts`，否则构建失败。代码、公式、反引号、链接地址、MDX 组件的属性、论文标题里的不算；头部的 `title`、`summary`、`keyPoints`、`stats` 和题目都要算。本计划登记的见 Design decision 10。
  - **写作口径：** 见 Design decision 11。
  - 措辞（4a 终审）：
    - 乘一个小于 1 的数写「乘上 x」，不写「缩小 x 倍」「少 x 倍」；完整检查里的 `grep` 查「缩小」「少…倍」（同一行里先有「少」后有「倍」就会命中，所以同一段里写倍数时不用「少」：hybrid-architectures 写「需要的训练 token 是直接转换的 1/9.2 到 1/4.9」「KV cache 用量最多降低 75%」）；
    - 引用别的页面写「〈页面标题〉那一页」，引用本页写「本页「〈节名〉」一节」，不写「下一题」，也不用「一节」指别的页面；
    - 正文里的数学符号放进 `$…$`，代码标识符放进反引号（`recurrent_form`、`kda_step`）。
  - 「6a 审核后确认的事实」（6b 起照用）：给写作者看的话不要漏进页面（「窗口内」「带作者的限定」）；限定词要同步（答案里带了限定，keyPoints、summary、推导里的同一个说法也要带上）；注释跟着正文改。
  - 「6b 审核后确认的事实」（6c 起照用）：2026 年 6 月以后的论文 id 也不进图注和图里的字（D39）；多个版本时标版本；公式记号全页一致（四页的状态都是 $S$，$d_v \times d_k$，读出 $S q$；linear-attention 的衰减是 $\gamma$，mamba-ssm 的步长是 $\Delta$、衰减是 $a_t$，deltanet-family 的写入强度是 $\beta$、门是 $\alpha$，`WY` 的向量是 $w_i$、$u_i$、块内的严格下三角矩阵是 $M$；Gated DeltaNet-2、`RWKV-7`、Titans 的门用文字写，不另起符号）；孪生实现两边都有能区分方案的测试；人工看一遍要做全四种（1280 / 390 × 亮 / 暗）加悬停。
  - 「6c 审核后确认的事实」（7a 起照用）：事实核查改了一句，全页找同一说法的兄弟句；「它」紧跟在另一个主语后面时写出主语（本计划写完四页后逐个查过）；两种做法叠加时不要写「或者」；百分点和百分比分开写。
  - 「7a 审核后确认的事实」（7b 起照用）：标题、`summary`、`stats` 的 `label` 和 `value`、词条是纯文字（D49）；数值性质写清条件（「门在写入之前」「$\|k\| = 1$、$\beta = 1$ 时精确覆盖」「每层的 KV 一样大时」）；同一个模型的两种取整写明出处（Qwen3-Next 的激活参数名字是 A3B、表里是 3.8B，页面不写）；「设计目的」不写成「效果」（Gemma 3「为的是降低…」、混合架构「留少量 full attention 层负责精确召回」）。
  - 引用的页面标题要和页面头部的 `title` 完全一致：「线性 attention：从核化到 RNN 形式」「状态空间模型与 Mamba：选择性扫描与 SSD」「Delta rule 家族：DeltaNet、Gated DeltaNet 与 KDA」「混合架构：线性层与 attention 层怎么配比」「Gated attention 与 attention sink」「SDPA 与 causal mask」「MHA / MQA / GQA / MLA」「残差连接的扩展：HC / mHC / AttnRes」。
  - 指向还没有的页面和模块只写纯文字，不加链接（Design decision 14）。
  - 手机上的行内代码：正文里不要写很长的行内代码。`smoke.spec.ts` 在 390 宽下检查每一页有没有横向溢出，在 1280 宽下检查维度表。
  - 公式宽度（5c 的教训）：1280 宽下不能有被截断的公式；不要用 `\qquad` 把两个式子连成一行，拆开写（或用 `aligned` / `gathered` 一行一个）；答案里的公式要短；公式里的中文 `\text{…}` 也算宽度；量每个 display 的余量是不是负的，不要只看能不能滚动。
  - MDX 里组件属性不能出现 `>`（例如 `=>`、`->`）。正文里公式以外不要写 `{`、`}`。`ComparePanel` 的 `note`、`from` 是纯文字，反引号会原样显示，不要在里面写反引号；面板的说明一行在 1280 上最多约 10 个汉字。
- **图：**
  - 颜色只用 `src/styles/tokens.css` 的变量。文字只用 `--text`、`--text-2`、`--accent`、`--warn-text`；主色方块上的字用 `--on-accent`。本计划没有新的文字和背景组合，`tests/unit/contrast.test.ts` 不用改。
  - CSS 只追加到 `src/styles/viz.css` 末尾，不改已有规则。类名前缀：`lna__`（Task 1）、`ssx__`（Task 3）、`dnx__`（Task 5）、`hyx__`（Task 7）。
  - HTML 元素（读数的行）要能高亮，就在自己那一节里写 `[data-hl-on]` 的规则；SVG 元素用全站的通用规则（`--link-hl` 的描边）。
  - 虚线的强调色块（D41）、透明命中层（D48）：本计划没有，见 Design decision 15。
  - SVG 里的文字宽度要实测（D43）：见 Design decision 15。
  - React 组件里相邻的文字节点之间，`renderToStaticMarkup` 会插入 `<!-- -->`：一段文字里有变量时，用一个模板字符串写成一个文字节点（组件已经这样写了，单元测试都断言没有 `<!-- -->`）。
  - 组件单元测试用 `renderToStaticMarkup`。E2E 只用 `toHaveText` / `toContainText` / 计数 / 属性 / 计算样式断言，不比较 HTML。
  - 手机上的点击：E2E 在 390 的项目里用 `tap`，不用 `click`（`viz-helpers.ts` 的 `point()` 已经这样做）。滑块用 `focus()` 加 `press('Home' | 'End' | 'ArrowRight')`。
  - 测试要能区分方案：每个任务的「确认测试抓得住典型的错误」一步写了换一种实现时应该失败的测试。
  - 每张图都要在 1280×800 和 390×844 下、亮色和暗色主题下各看一遍（Task 2、4、6、8 的「人工看一遍」）。
- **修改已有文件：** 每处修改都写成「原文 / 改成」两个代码块。
  - 原文在文件里恰好出现一次，可能只是一行里的一段（例如 README 的长段落、答案里的一句）。
  - 代码块末尾的换行只是排版，不算在原文里；原文是一整句时，替换只换这一句。
  - 用编辑工具做精确替换，不要凭印象重写整段。
  - 「末尾追加（前面空一行）」是在文件末尾先加一个空行，再加代码块的内容和一个换行（代码块的第一行不是空行）。
  - 原文是 7b 之前就有的那些，对不上时按「依赖已有页面的原文」一节处理。
- **网址：** 线上地址是 `/llm-knowledge/<module>/<id>/`，本地 preview 的 base 是 `/`。E2E 里写相对路径（`architectures/linear-attention/`）。
- **分支与提交：** 在 `plan-7b-linear-ssm-hybrid` 分支上工作，每个任务一个提交，提交信息逐字使用任务里给的。`git add` 只加任务里列出的文件（不要 `git add -A`；`node_modules` 可能是符号链接）。git 的用户名和 noreply 邮箱已经配好，不要改 git config。不要 push、不要合并，由控制方合并和部署。
- **评审快照：** 评审要拷一份树时，`node_modules` 用 `cp -cR` 克隆，不要软链（「7a 审核后确认的事实」）；同时跑的两个评审用不同端口。

---

## File Structure

| 文件 | 职责 | 任务 |
|---|---|---|
| `src/lib/linear-attention.ts`、`src/components/viz/LinAttnPanel.tsx`、`tests/unit/linear-attention.test.tsx`（新） | linear-attention 的 Compare 面板 | 1 |
| `src/styles/viz.css`（末尾追加） | `lna__`、`ssx__`、`dnx__`、`hyx__` 各一节 | 1、3、5、7 |
| `solutions/architectures/linear_attention.py` + `test_linear_attention.py`（新） | 线性 attention 的并行、recurrent、chunkwise 形式（PyTorch） | 2 |
| `src/content/topics/architectures/linear-attention.mdx`（新；Task 4、6、8 改 `related` 和各一句） | 知识点内容 | 2 |
| `src/lib/ssm-scan.ts`、`src/components/viz/SsmScanExplorer.tsx`、`tests/unit/ssm-scan.test.tsx`（新） | mamba-ssm 的可调图 | 3 |
| `solutions/architectures/selective_ssm.py` + `test_selective_ssm.py`（新） | `ZOH`、选择性扫描、SSD 矩阵形式（PyTorch） | 4 |
| `src/content/topics/architectures/mamba-ssm.mdx`（新；Task 6、8 改 `related` 和各一句） | 知识点内容 | 4 |
| `src/data/glossary.ts`（改） | 登记 `SSM`、`SSD`（4）、`TTT` 和 `KDA` 的 `topic`（6）、`SWA`（8） | 4、6、8 |
| `src/lib/delta-toy.ts`、`src/components/viz/DeltaRulePanel.tsx`、`tests/unit/delta-toy.test.tsx`（新） | deltanet-family 的 Compare 面板 | 5 |
| `solutions/architectures/deltanet_family.py` + `test_deltanet_family.py`（新） | 四种单步更新、递推、`WY` chunkwise（PyTorch） | 6 |
| `src/content/topics/architectures/deltanet-family.mdx`（新；Task 8 改 `related` 和一句） | 知识点内容 | 6 |
| `tests/e2e/hyper-connections-attnres.spec.ts`（改，已审页面的 spec） | `KDA` 的弹出框现在有详解链接 | 6 |
| `src/lib/hybrid-memory.ts`、`src/components/viz/HybridMemoryExplorer.tsx`、`tests/unit/hybrid-memory.test.tsx`（新） | hybrid-architectures 的可调图 | 7 |
| `src/content/topics/architectures/hybrid-architectures.mdx`（新） | 知识点内容（没有手撕） | 8 |
| `src/content/topics/transformer/gated-attention.mdx`（改，`reviewed: true`） | 一句指向、`related` | 8 |
| `tests/e2e/linear-attention.spec.ts`、`mamba-ssm.spec.ts`、`deltanet-family.spec.ts`、`hybrid-architectures.spec.ts`（新） | 每个新知识点的 E2E，也查前面页面的指向 | 2、4、6、8 |
| `README.md`（改） | 图组件、联动 key、现有的解法 | 1–8 |

## 预期的数字

**基线：** 计划作者在 `main` 的 `0f76e56`（7a 合并、审核修正和终审修正都做完）的副本上逐个任务演练，又在另一份新副本上从头重放了一遍：Vitest 77 个文件 542 个测试、pytest 333、54 页、E2E `669 passed`、`11 skipped`、题库 227 道（概念 69、对比 41、计算 37、开放 46、手撕 34）。（「7a 决定」里写的 541 是 `0e18def` 加内容检查之前的数。）

> `main` 在 7b 开始前如果又有提交改了测试的个数，下表每一格按同样的差值平移；**增量**（最后一列）不变。开始前先跑一次完整检查，记下实际的基线。

每个任务结束时：

| 任务结束后 | Vitest（文件 / 测试） | pytest | 页面 | E2E passed / skipped | 题库 | 增量从哪来 |
|---|---|---|---|---|---|---|
| 开始前（7a 终态） | 77 / 542 | 333 | 54 | 669 / 11 | 227 | — |
| Task 1 | 78 / 550 | 333 | 54 | 669 / 11 | 227 | `linear-attention.test.tsx` 8 个 |
| Task 2 | 78 / 550 | 349 | 55 | 685 / 11 | 232 | `test_linear_attention.py` 16 个；`linear-attention.spec.ts` 7 个 × 2 个项目 + samples 2 个 |
| Task 3 | 79 / 558 | 349 | 55 | 685 / 11 | 232 | `ssm-scan.test.tsx` 8 个 |
| Task 4 | 79 / 558 | 360 | 56 | 701 / 11 | 237 | `test_selective_ssm.py` 11 个；`mamba-ssm.spec.ts` 7 × 2 + 2 |
| Task 5 | 80 / 569 | 360 | 56 | 701 / 11 | 237 | `delta-toy.test.tsx` 11 个 |
| Task 6 | 80 / 569 | 375 | 57 | 719 / 11 | 243 | `test_deltanet_family.py` 15 个；`deltanet-family.spec.ts` 8 × 2 + 2 |
| Task 7 | 81 / 579 | 375 | 57 | 719 / 11 | 243 | `hybrid-memory.test.tsx` 10 个 |
| Task 8 | 81 / 579 | 375 | 58 | 733 / 11 | 248 | `hybrid-architectures.spec.ts` 6 × 2 + 2 |

skipped 一直是 11：新的 spec 不写只在一个项目里跑的 `test.skip`。

**站点级的数字：**
- 题库：Task 2 后 232 道（概念 70、对比 42、计算 38、开放 47、手撕 35），Task 4 后 237 道（71、43、39、48、36），Task 6 后 243 道（73、44、40、49、37），Task 8 后 248 道（概念 75、对比 45、计算 41、开放 50、手撕 37）。7b 加了 21 道：linear-attention 5（概念、计算、对比、开放、手撕各 1）、mamba-ssm 5（同上）、deltanet-family 6（概念 2、计算、对比、开放、手撕各 1）、hybrid-architectures 5（概念 2、计算、对比、开放各 1）。
- 首页卡片：「新架构 / 替代架构」从「3 个知识点 · 17 题」到 Task 8 后「7 个知识点 · 38 题」；「手撕代码」从「37 个知识点 · 39 题」到 Task 6 后「40 个知识点 · 42 题」（Task 8 不变：hybrid-architectures 没有手撕）；其他模块不变。
- E2E 里的这些数字由 `tests/e2e/content.ts` 在测试时读 `src/content` 算出，不用手改测试；Task 2、4、6、8 的完整检查用 `grep` 核对一次题数。

---

## Tasks

### Task 1: linear-attention 的图（`LinAttnPanel`）

**推荐模型：** standard（格子按规则算；四个面板画的是同一组 36 个因果的对）

**Files:**
- Create: `src/lib/linear-attention.ts`、`src/components/viz/LinAttnPanel.tsx`、`tests/unit/linear-attention.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `lna__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`Board`、`Block`（`x`、`y`、`w`、`h`、`tone`、`hl`、`label`、`className`）；页面里放进 `Compare` / `ComparePanel`（Task 2）。
- Produces：
  - `src/lib/linear-attention.ts`：`LinKind = 'softmax' | 'parallel' | 'recurrent' | 'chunk'`、`LIN_KINDS`、`LIN_T = 8`、`LIN_C = 4`、`Via = 'pair' | 'state' | null`、`via(kind, i, j)`、`countVia(kind, how)`、`decodeMemory(kind)`；几何 `LN`、`cellX`、`cellY`、`GRID`、`chipX`、`S_X`。
  - `src/components/viz/LinAttnPanel.tsx`：默认导出 `LinAttnPanel({ kind })`，静态（不加 `client:` 指令）。可高亮的元素：`g.lna__pairs[data-hl="pair"]`（显式算的格子，recurrent 没有）、`g.lna__via`（经过 S 的格子：recurrent 是 `data-hl="state"`，chunkwise 是 `data-hl="chunk"`）、`g.lna__s[data-hl="state"]`（状态 S，recurrent 和 chunkwise 有）；softmax 另有 8 个 `rect.lna__chip`（解码时存的 k、v）。读数 `p.lna__row` 两行：第一行 `data-hl="pair"`、`b[data-v="pair"]` 是显式算的对数；第二行 `b[data-v="mem"]` 是解码时存什么，recurrent 和 chunkwise 的这一行是 `data-hl="state"`。每个格子是 `rect.lna__cell`，带 `data-i`、`data-j`（从 0 起）。
  - 联动 key：`pair`、`state`、`chunk`，Task 2 的 `linear_attention.py` 用同样的 key。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/linear-attention.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import LinAttnPanel from '../../src/components/viz/LinAttnPanel';
import { cellX, cellY, chipX, countVia, decodeMemory, GRID, LIN_C, LIN_KINDS, LIN_T, LN, S_X, via } from '../../src/lib/linear-attention';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('linear-attention data', () => {
  it('every form sees the same 36 causal pairs; only how each pair is computed differs', () => {
    for (const k of LIN_KINDS) expect(countVia(k, 'pair') + countVia(k, 'state')).toBe((LIN_T * (LIN_T + 1)) / 2);
    for (const k of LIN_KINDS) expect(countVia(k, null)).toBe((LIN_T * (LIN_T - 1)) / 2);
    expect(LIN_KINDS.map((k) => countVia(k, 'pair'))).toEqual([36, 36, 0, 20]);
    expect(LIN_KINDS.map((k) => countVia(k, 'state'))).toEqual([0, 0, 36, 16]);
  });
  it('chunkwise computes pairs inside a chunk explicitly and pairs across chunks through the state', () => {
    expect(LIN_C).toBe(4);
    expect(via('chunk', 3, 0)).toBe('pair');
    expect(via('chunk', 3, 3)).toBe('pair');
    expect(via('chunk', 4, 3)).toBe('state');
    expect(via('chunk', 4, 4)).toBe('pair');
    expect(via('chunk', 7, 0)).toBe('state');
    expect(via('chunk', 2, 3)).toBeNull();
    expect(via('recurrent', 5, 5)).toBe('state');
    expect(via('softmax', 0, 1)).toBeNull();
  });
  it('decode memory: all keys and values for softmax, one state for the recurrent forms', () => {
    expect(LIN_KINDS.map(decodeMemory)).toEqual(['8 组 k、v', '改用 recurrent', '1 个 S', '1 个 S']);
  });
  it('the grid, the chips and the state block fit in the board', () => {
    expect(GRID).toBe(87);
    expect(cellX(LIN_T - 1) + LN.CELL).toBe(LN.X0 + GRID);
    expect(LN.X0 + GRID).toBeLessThanOrEqual(LN.W - 4);
    expect(cellY(LIN_T - 1) + LN.CELL).toBeLessThan(LN.MEM_Y - LN.S_H / 2);
    expect(chipX(LIN_T - 1) + LN.CHIP).toBeLessThanOrEqual(LN.X0 + GRID);
    expect(S_X + LN.S_W / 2).toBe(LN.X0 + GRID / 2);
    expect(LN.MEM_Y + LN.S_H / 2).toBeLessThanOrEqual(LN.H - 4);
  });
});

describe('LinAttnPanel', () => {
  it('softmax: 36 explicit pairs, 28 masked cells, 8 key-value chips and no state', () => {
    const out = renderToStaticMarkup(<LinAttnPanel kind="softmax" />);
    expect(out).toContain('<div class="lna" data-lna="softmax">');
    expect(count(out, /class="lna__cell lna__cell--pair"/g)).toBe(36);
    expect(count(out, /class="lna__cell lna__cell--masked"/g)).toBe(28);
    expect(count(out, /class="lna__cell lna__cell--state"/g)).toBe(0);
    expect(count(out, /class="lna__chip"/g)).toBe(8);
    expect(out).not.toContain('lna__s');
    expect(out).toContain('<g class="lna__pairs" data-hl="pair">');
    expect(out).toContain('<p class="lna__row" data-hl="pair">显式算 <b data-v="pair">36</b> 对</p>');
    expect(out).toContain('<p class="lna__row">解码存 <b data-v="mem">8 组 k、v</b></p>');
    expect(out).not.toContain('<!-- -->');
  });
  it('parallel: the same 36 explicit pairs, nothing kept for decoding', () => {
    const out = renderToStaticMarkup(<LinAttnPanel kind="parallel" />);
    expect(count(out, /class="lna__cell lna__cell--pair"/g)).toBe(36);
    expect(count(out, /class="lna__chip"/g)).toBe(0);
    expect(out).not.toContain('lna__s');
    expect(out).toContain('<p class="lna__row">解码<b data-v="mem">改用 recurrent</b></p>');
    expect(out).not.toContain('<!-- -->');
  });
  it('recurrent: no explicit pair, all 36 pairs go through one state S', () => {
    const out = renderToStaticMarkup(<LinAttnPanel kind="recurrent" />);
    expect(count(out, /class="lna__cell lna__cell--pair"/g)).toBe(0);
    expect(out).not.toContain('data-hl="pair"><rect');
    expect(count(out, /class="lna__cell lna__cell--state"/g)).toBe(36);
    expect(out).toContain('<g class="lna__via" data-hl="state">');
    expect(out).toContain(`<g class="viz-block viz-tone-latent lna__s" data-hl="state"><rect class="viz-block__rect" x="${S_X}"`);
    expect(out).toContain('<b data-v="pair">0</b>');
    expect(out).toContain('<p class="lna__row" data-hl="state">解码存 <b data-v="mem">1 个 S</b></p>');
    expect(out).not.toContain('<!-- -->');
  });
  it('chunkwise: 20 pairs inside the two chunks, 16 across them through the state', () => {
    const out = renderToStaticMarkup(<LinAttnPanel kind="chunk" />);
    expect(count(out, /class="lna__cell lna__cell--pair"/g)).toBe(20);
    expect(count(out, /class="lna__cell lna__cell--state"/g)).toBe(16);
    expect(out).toContain('<g class="lna__via" data-hl="chunk">');
    expect(out).toContain(`<rect class="lna__cell lna__cell--state" data-i="4" data-j="0" x="${cellX(0)}" y="${cellY(4)}"`);
    expect(out).toContain('<b data-v="pair">20</b>');
    expect(out).toContain('data-hl="state"><rect');
    expect(out).not.toContain('<!-- -->');
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/linear-attention.test.tsx`
Expected：`Test Files  1 failed (1)`，`Error: Cannot find module '../../src/components/viz/LinAttnPanel'`。

- [ ] **Step 3: 数据和几何**

新建 `src/lib/linear-attention.ts`：

```ts
/**
 * linear-attention「图示」：8 个 token 的因果 attention，四种算法画在同一个 8 × 8 的格子里（行是 query，列是 key，从 0 起；j > i 看不见）。
 * softmax attention：36 对 (i, j) 都显式算出打分，按行做 softmax；解码时要存前面全部的 k、v。
 * 并行形式：同样 36 对显式算出 q_i · k_j，乘上因果 mask，不做 softmax；训练时用。
 * recurrent 形式：一对都不显式算，每个 token 把 v_t k_tᵀ 写进同一个状态 S，36 对都经过 S；解码时只存 S。
 * chunkwise 形式（块长 4）：块内 2 × 10 对显式算，块间 16 对经过前一块留下的 S。
 * 和 solutions/architectures/linear_attention.py 的三个函数一一对应（softmax attention 见 attention-basics）。
 * 示意：格子只表示每一对怎么算，不表示打分的大小。
 */

export type LinKind = 'softmax' | 'parallel' | 'recurrent' | 'chunk';
export const LIN_KINDS: readonly LinKind[] = ['softmax', 'parallel', 'recurrent', 'chunk'];

/** token 数和 chunkwise 的块长 */
export const LIN_T = 8;
export const LIN_C = 4;

/** 第 i 个 query 和第 j 个 key 这一对怎么算：'pair' 显式算出打分，'state' 经过状态 S，null 看不见（j > i） */
export type Via = 'pair' | 'state' | null;

export function via(kind: LinKind, i: number, j: number): Via {
  if (j > i) return null;
  if (kind === 'softmax' || kind === 'parallel') return 'pair';
  if (kind === 'recurrent') return 'state';
  return Math.floor(i / LIN_C) === Math.floor(j / LIN_C) ? 'pair' : 'state';
}

/** 8 × 8 里按某种方式算的对数 */
export function countVia(kind: LinKind, how: Via): number {
  let n = 0;
  for (let i = 0; i < LIN_T; i++) for (let j = 0; j < LIN_T; j++) if (via(kind, i, j) === how) n += 1;
  return n;
}

/** 解码时要存的东西：softmax 存前面全部 token 的 k、v；recurrent 和 chunkwise 只存一个 S；并行形式不用来解码 */
export function decodeMemory(kind: LinKind): string {
  if (kind === 'softmax') return `${LIN_T} 组 k、v`;
  if (kind === 'parallel') return '改用 recurrent';
  return '1 个 S';
}

/** 几何（SVG 坐标）：上面 8 × 8 的格子，下面一行是解码时存的东西（MEM_Y 是这一行的中线） */
export const LN = {
  W: 150,
  X0: 34,
  Y0: 4,
  CELL: 10,
  GAP: 1,
  MEM_Y: 106,
  CHIP: 8,
  CHIP_GAP: 3,
  S_W: 26,
  S_H: 14,
  H: 118,
} as const;
const STEP = LN.CELL + LN.GAP;
export const cellX = (j: number): number => LN.X0 + j * STEP;
export const cellY = (i: number): number => LN.Y0 + i * STEP;
/** 格子的边长（8 格加 7 个空隙） */
export const GRID = LIN_T * STEP - LN.GAP;
/** 解码时存的第 t 组 k、v 的小方块 */
export const chipX = (t: number): number => LN.X0 + t * (LN.CHIP + LN.CHIP_GAP);
/** 状态 S 的方块：在格子下面居中 */
export const S_X = LN.X0 + (GRID - LN.S_W) / 2;
```

- [ ] **Step 4: 组件**

新建 `src/components/viz/LinAttnPanel.tsx`：

```tsx
import { cellX, cellY, chipX, countVia, decodeMemory, LIN_C, LIN_T, LN, S_X, via, type LinKind } from '../../lib/linear-attention';
import { Block } from './primitives/Block';
import { Board } from './primitives/Board';

interface Props {
  kind: LinKind;
}

const LABEL: Record<LinKind, string> = {
  softmax: `softmax attention：${LIN_T} 个 token，${countVia('softmax', 'pair')} 对打分全部显式算出、按行 softmax；解码时存前面全部的 k、v`,
  parallel: `并行形式：${countVia('parallel', 'pair')} 对打分全部显式算出，乘上因果 mask，不做 softmax；训练时用，解码时改用 recurrent 形式`,
  recurrent: `recurrent 形式：一对都不显式算，每个 token 写进同一个状态 S，${countVia('recurrent', 'state')} 对都经过 S；解码时只存 S`,
  chunk: `chunkwise 形式，块长 ${LIN_C}：块内 ${countVia('chunk', 'pair')} 对显式算出，块间 ${countVia('chunk', 'state')} 对经过前一块留下的 S；解码时只存 S`,
};

/**
 * linear-attention 页 Compare 面板（静态）：8 × 8 的格子里，行是 query、列是 key，主色是显式算出打分的一对，另一种颜色是经过状态 S 的一对，虚线格看不见（j > i）。
 * 下面一行是解码时存的东西：softmax 存全部 k、v（每个 token 一个小方块），recurrent 和 chunkwise 只存一个 S。
 * 联动 key：pair（显式算的格子、读数的第一行 ↔ linear_attention.py 里算打分的一行）；
 * state（recurrent 里经过 S 的格子、S 方块、解码那一行读数 ↔ recurrent 形式更新 S 的一行）；
 * chunk（chunkwise 里块间经过 S 的格子 ↔ chunkwise 形式里加上前一块状态的一行）。
 */
export default function LinAttnPanel({ kind }: Props) {
  const cells = Array.from({ length: LIN_T * LIN_T }, (_, n) => ({ i: Math.floor(n / LIN_T), j: n % LIN_T }));
  const at = (how: ReturnType<typeof via>) => cells.filter((c) => via(kind, c.i, c.j) === how);
  const cell = (c: { i: number; j: number }, cls: string) => (
    <rect key={`${c.i}-${c.j}`} className={`lna__cell ${cls}`} data-i={c.i} data-j={c.j} x={cellX(c.j)} y={cellY(c.i)} width={LN.CELL} height={LN.CELL} />
  );
  const pairs = at('pair');
  const viaState = at('state');
  const hasState = kind === 'recurrent' || kind === 'chunk';
  return (
    <div className="lna" data-lna={kind}>
      <Board width={LN.W} height={LN.H} label={LABEL[kind]} framed={false}>
        <g className="lna__masked">{at(null).map((c) => cell(c, 'lna__cell--masked'))}</g>
        {pairs.length > 0 && (
          <g className="lna__pairs" data-hl="pair">
            {pairs.map((c) => cell(c, 'lna__cell--pair'))}
          </g>
        )}
        {viaState.length > 0 && (
          <g className="lna__via" data-hl={kind === 'chunk' ? 'chunk' : 'state'}>
            {viaState.map((c) => cell(c, 'lna__cell--state'))}
          </g>
        )}
        {kind === 'softmax' && (
          <g className="lna__kv">
            {Array.from({ length: LIN_T }, (_, t) => (
              <rect key={t} className="lna__chip" x={chipX(t)} y={LN.MEM_Y - LN.CHIP / 2} width={LN.CHIP} height={LN.CHIP} rx={1.5} />
            ))}
          </g>
        )}
        {hasState && <Block x={S_X} y={LN.MEM_Y - LN.S_H / 2} w={LN.S_W} h={LN.S_H} tone="latent" hl="state" label="S" className="lna__s" />}
      </Board>
      <div className="lna__read mono">
        <p className="lna__row" data-hl="pair">
          {'显式算 '}
          <b data-v="pair">{String(pairs.length)}</b>
          {' 对'}
        </p>
        <p className="lna__row" data-hl={hasState ? 'state' : undefined}>
          {kind === 'parallel' ? '解码' : '解码存 '}
          <b data-v="mem">{decodeMemory(kind)}</b>
        </p>
      </div>
    </div>
  );
}
```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/linear-attention.test.tsx`
Expected：`Tests  8 passed (8)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- LinAttnPanel（linear-attention 的 Compare 面板：softmax、并行、recurrent、chunkwise 怎么算每一对） ---------- */
/* 四个面板算的是同一组因果的对，彼此不是演变关系：这张图不画箭头，四个面板等宽 */
.cmp:has(.lna) .cmp__panels { grid-auto-columns: minmax(0, 1fr); gap: 8px; }
.cmp:has(.lna) .cmp__arrow { display: none; }
.lna .viz-svg { margin: 6px 0 8px; }
.lna__cell--pair { fill: var(--accent); fill-opacity: 0.8; }
.lna__cell--state { fill: var(--viz-latent); fill-opacity: 0.8; }
.lna__cell--masked { fill: var(--surface-2); stroke: var(--viz-muted); stroke-width: 0.5; stroke-dasharray: 2 2; }
.lna__chip { fill: var(--surface); stroke: var(--accent); stroke-width: 1.2; }
.lna__s .viz-block__rect { fill: var(--surface); stroke: var(--viz-latent); stroke-width: 1.5; }
.viz-svg .lna__s .viz-block__label { font-size: 9px; font-weight: 700; }
.lna__read { margin: 0; font-size: 0.78rem; line-height: 1.7; }
.lna__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.lna__read b { color: var(--accent); }
.lna__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
```

照 `GrpoVariantPanel` 的写法（`.cmp:has(.grv)`）：四个面板等宽、不画箭头。格子不写字；S 方块里只有一个「S」，Task 2 的 E2E 按实际渲染的字宽量它（D43）。没有虚线的 `tone="accent"` 方块（D41）：看不见的格子是 `--surface-2` 填充加 `--viz-muted` 的虚线描边。本计划不加新的文字和背景组合。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/linear-attention.test.tsx`，看到失败后恢复（先 `cp src/lib/linear-attention.ts .superpowers/sdd/7b-logs/linear-attention.ts.bak`，看完 `cp` 回来，再 `cmp` 确认一样）：
- chunkwise 画成滑动窗口：`return Math.floor(i / LIN_C) === Math.floor(j / LIN_C) ? 'pair' : 'state';` 改成 `return i - j < LIN_C ? 'pair' : 'state';`：`3 failed`。
- 对角线也遮住：`if (j > i) return null;` 改成 `if (j >= i) return null;`：`6 failed`。
- 并行形式不算显式的对：`if (kind === 'softmax' || kind === 'parallel') return 'pair';` 改成 `if (kind === 'softmax') return 'pair';`：`2 failed`。
- chunkwise 块内块间弄反：`? 'pair' : 'state';` 改成 `? 'state' : 'pair';`：`3 failed`。

第二个错误在 Task 2 的 Python 一侧对应 `decay_mask` 里的 `gap > 0`，那边也有测试抓住；其余三个是图的画法，Python 一侧对应的是三种形式一致、块长不整除长度的测试。

- [ ] **Step 8: README**

`README.md`，图组件清单，在 `MlpBackpropStepper` 那一条前面（7a 加的 `FineGrainedPanel` 那一条后面）：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `LinAttnPanel`（linear-attention 的 Compare 面板，静态）：`<LinAttnPanel kind="softmax|parallel|recurrent|chunk" />`，8 个 token 的因果 attention 画成 8 × 8 的格子（行是 query、列是 key）：主色是显式算出打分的一对，另一种颜色（`--viz-latent`）是经过状态 S 的一对，虚线格看不见。softmax attention 和并行形式显式算全部 36 对；recurrent 形式一对都不显式算，36 对都经过 S；chunkwise 形式（块长 4）块内 20 对显式算、块间 16 对经过 S。下面一行是解码时存的东西：softmax 存 8 组 k、v，recurrent 和 chunkwise 只存一个 S。读数是显式算的对数和解码时存什么。数据和几何在 `src/lib/linear-attention.ts`。四个面板不是演变关系，不画箭头（`viz.css` 的 `.cmp:has(.lna)`，照 `GrpoVariantPanel`）。读数的行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `lna__` 一节。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  78 passed (78)`、`Tests  550 passed (550)`；pytest `333 passed`；`54 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`669 passed`、`11 skipped`（这个任务只加单元测试）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/linear-attention.ts src/components/viz/LinAttnPanel.tsx tests/unit/linear-attention.test.tsx src/styles/viz.css README.md
git commit -m "feat: LinAttnPanel for linear-attention (softmax, parallel, recurrent and chunkwise forms: which pairs are computed explicitly, which go through the state, and what decoding keeps)"
```

---

### Task 2: linear-attention 知识点（并行、recurrent、chunkwise 三种形式的 PyTorch 解法 + 页面 + E2E），architectures 模块的第四页

**推荐模型：** standard（内容照抄；不改已有的页）

**Files:**
- Create: `solutions/architectures/linear_attention.py`、`solutions/architectures/test_linear_attention.py`、`tests/e2e/linear-attention.spec.ts`、`src/content/topics/architectures/linear-attention.mdx`
- Modify: `README.md`（联动 key、现有的解法）

**Interfaces:**
- Consumes：Task 1 的 `LinAttnPanel`（静态，`kind="softmax|parallel|recurrent|chunk"`）和它的联动 key `pair`、`state`、`chunk`。
- Produces：
  - `elu_feature(x)`、`decay_mask(T, gamma=1.0, dtype=torch.float64)`、`parallel_form(q, k, v, gamma=1.0)`、`recurrent_form(q, k, v, gamma=1.0)`、`chunkwise_form(q, k, v, chunk, gamma=1.0)`；`q`、`k`、`v` 的形状都是 `(T, d)`，是一个 head，特征映射已经作用过；状态 `S` 是 $d_v \times d_k$，$S_t = \gamma S_{t-1} + v_t k_t^\top$、$o_t = S_t q_t$（Task 4、Task 6 沿用这个记号）。
  - 页面 `architectures/linear-attention`（标题「线性 attention：从核化到 RNN 形式」），题目 id：`linattn-kernel`（概念）、`linattn-cost`（计算）、`linattn-compare`（对比）、`linattn-recall`（开放）、`linattn-impl`（手撕）。`related` 先是空的，Task 4、Task 6、Task 8 加上后面三页。
  - `@hl` 行：`pair`（`parallel_form` 里算打分的一行）、`state`（`recurrent_form` 里更新 S 的一行）、`chunk`（`chunkwise_form` 里读前一块状态的一行）。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/architectures/test_linear_attention.py`：

```python
import pytest
import torch

from linear_attention import chunkwise_form, decay_mask, elu_feature, parallel_form, recurrent_form


def make(T=10, d=4, dv=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = elu_feature(torch.randn(T, d, generator=g, dtype=torch.float64))
    k = elu_feature(torch.randn(T, d, generator=g, dtype=torch.float64))
    v = torch.randn(T, dv, generator=g, dtype=torch.float64)
    return q, k, v


def test_decay_mask_is_causal_and_geometric():
    D = decay_mask(4, 0.5)
    expected = torch.tensor([[1, 0, 0, 0], [0.5, 1, 0, 0], [0.25, 0.5, 1, 0], [0.125, 0.25, 0.5, 1]], dtype=torch.float64)
    assert torch.equal(D, expected)
    assert torch.equal(decay_mask(5), torch.tril(torch.ones(5, 5, dtype=torch.float64)))
    # γ 很小、序列很长时，看不见的位置也是精确的 0，不是 NaN（γ^(i−j) 在 j > i 时会溢出成 inf）
    D = decay_mask(200, 1e-3)
    assert not torch.isnan(D).any()
    assert torch.equal(torch.triu(D, 1), torch.zeros(200, 200, dtype=torch.float64))


@pytest.mark.parametrize("gamma", [1.0, 0.9, 0.5])
def test_the_three_forms_give_the_same_output(gamma):
    q, k, v = make()
    p = parallel_form(q, k, v, gamma)
    assert p.shape == (10, 3)
    torch.testing.assert_close(recurrent_form(q, k, v, gamma), p)
    torch.testing.assert_close(chunkwise_form(q, k, v, 4, gamma), p)


@pytest.mark.parametrize("chunk", [1, 3, 4, 7, 10, 16])
def test_chunk_sizes_that_do_not_divide_the_length(chunk):
    q, k, v = make(T=10)
    torch.testing.assert_close(chunkwise_form(q, k, v, chunk, 0.8), parallel_form(q, k, v, 0.8))


def test_no_decay_is_plain_causal_linear_attention():
    q, k, v = make(T=6)
    expected = torch.stack([sum((q[t] @ k[j]) * v[j] for j in range(t + 1)) for t in range(6)])
    torch.testing.assert_close(parallel_form(q, k, v), expected)
    torch.testing.assert_close(recurrent_form(q, k, v, 1.0), expected)


def test_a_decay_weights_older_tokens_by_powers_of_gamma():
    q, k, v = make(T=5)
    expected = torch.stack([sum(0.7 ** (t - j) * (q[t] @ k[j]) * v[j] for j in range(t + 1)) for t in range(5)])
    torch.testing.assert_close(chunkwise_form(q, k, v, 2, 0.7), expected)


@pytest.mark.parametrize("form", ["parallel", "recurrent", "chunkwise"])
def test_changing_future_tokens_does_not_change_past_outputs(form):
    run = {
        "parallel": lambda q, k, v: parallel_form(q, k, v, 0.9),
        "recurrent": lambda q, k, v: recurrent_form(q, k, v, 0.9),
        "chunkwise": lambda q, k, v: chunkwise_form(q, k, v, 3, 0.9),
    }[form]
    q, k, v = make(T=8)
    before = run(q, k, v)
    q2, k2, v2 = q.clone(), k.clone(), v.clone()
    q2[5:] += 1.0
    k2[5:] *= 3.0
    v2[5:] -= 2.0
    after = run(q2, k2, v2)
    torch.testing.assert_close(after[:5], before[:5])
    assert not torch.allclose(after[5:], before[5:])


def test_elu_feature_is_positive():
    x = torch.tensor([-20.0, -1.0, 0.0, 2.0], dtype=torch.float64)
    phi = elu_feature(x)
    assert torch.all(phi > 0)
    torch.testing.assert_close(phi, torch.tensor([torch.exp(torch.tensor(-20.0)).item(), torch.exp(torch.tensor(-1.0)).item(), 1.0, 3.0], dtype=torch.float64))
```

`decay_mask(200, 1e-3)` 那一条专门抓「把 $\gamma^{i-j}$ 乘上布尔 mask」：$j > i$ 时指数是负的，$10^{-3}$ 的 $-199$ 次方溢出成 inf，inf 乘 0 是 NaN；长度短时不溢出，测不出来。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/architectures/test_linear_attention.py`
Expected：`1 error`，收集时 `ModuleNotFoundError: No module named 'linear_attention'`。

- [ ] **Step 3: 实现**

新建 `solutions/architectures/linear_attention.py`：

```python
"""线性 attention 的三种等价算法：并行形式、recurrent 形式、chunkwise 形式，带可选的标量衰减 γ（RetNet 那样每个 head 一个常数），PyTorch。
q、k、v 的形状都是 (T, d)，是一个 head；特征映射 φ 已经作用在 q、k 上。三种形式算的是同一个输出，只是计算的顺序不同。"""
import torch
import torch.nn.functional as F


# @region:main
def elu_feature(x):
    # @step:1 2006.16236 的特征映射 φ(x) = elu(x) + 1：每一维都是正数，φ(q)·φ(k) 可以当成不归一化的相似度
    return F.elu(x) + 1


def decay_mask(T, gamma=1.0, dtype=torch.float64):
    # @step:2 因果的衰减 mask：D[i, j] = γ^(i−j)（j ≤ i），看不见的位置是 0；γ = 1 时就是普通的因果 mask
    i = torch.arange(T)
    gap = (i[:, None] - i[None, :]).to(dtype)
    # ⚠️ 用 torch.where 选，不要把 γ^(i−j) 乘上布尔 mask：j > i 时指数是负的，γ 很小时 γ^(i−j) 会溢出成 inf，inf · 0 = NaN
    return torch.where(gap >= 0, gamma ** gap.clamp(min=0), torch.zeros((), dtype=dtype))


def parallel_form(q, k, v, gamma=1.0):
    # @step:3 并行形式：O = (Q Kᵀ ⊙ D) V，T × T 个打分一次算完，训练时并行
    # 💡 没有 softmax、也不除以 Σ φ(q)·φ(k)：2006.16236 还有这个分母，RetNet、GLA 都去掉了
    scores = (q @ k.T) * decay_mask(q.shape[0], gamma, q.dtype)  # @hl:pair
    return scores @ v


def recurrent_form(q, k, v, gamma=1.0):
    # @step:4 recurrent 形式：S_t = γ S_{t−1} + v_t k_tᵀ，o_t = S_t q_t；状态 S 是 d_v × d_k，和长度无关
    S = q.new_zeros(v.shape[1], k.shape[1])
    out = []
    for t in range(q.shape[0]):
        S = gamma * S + torch.outer(v[t], k[t])  # @hl:state
        out.append(S @ q[t])
    return torch.stack(out)


def chunkwise_form(q, k, v, chunk, gamma=1.0):
    # @step:5 chunkwise 形式：块内用并行形式，块间只传状态 S（最后一块可以比 chunk 短）
    S = q.new_zeros(v.shape[1], k.shape[1])
    out = []
    for s in range(0, q.shape[0], chunk):
        qc, kc, vc = q[s:s + chunk], k[s:s + chunk], v[s:s + chunk]
        n = qc.shape[0]
        pos = torch.arange(1, n + 1, dtype=q.dtype)  # 块内的第 1 … n 个 token
        # ⚠️ 块里第 i 个 query 读到的前一块状态衰减了 γ^i 次（不是 γ^(i−1)）：S 里最晚的 token 也在这一块之前
        inter = (qc @ S.T) * (gamma ** pos)[:, None]  # @hl:chunk
        out.append(parallel_form(qc, kc, vc, gamma) + inter)
        S = gamma ** n * S + (vc * (gamma ** (n - pos))[:, None]).T @ kc
    return torch.cat(out)
# @endregion
```

不导入别的解法：softmax attention 在「SDPA 与 causal mask」那一页（NumPy 的 `attention_basics.py`），这里只写线性的三种形式。chunkwise 的块内部分直接调用 `parallel_form`。

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm run test:py -- solutions/architectures/test_linear_attention.py`
Expected：`16 passed`。

Run: `npm run test:py`
Expected：`349 passed`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

先执行 `find solutions -name __pycache__ -prune -exec rm -rf {} +`。改之前 `cp solutions/architectures/linear_attention.py .superpowers/sdd/7b-logs/linear_attention.py.bak`。每次只做一处改动（原文在文件里恰好出现一次），跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/architectures/test_linear_attention.py -o addopts=`，看完 `cp .superpowers/sdd/7b-logs/linear_attention.py.bak solutions/architectures/linear_attention.py` 改回去：
1. 块间的状态少衰减一次：把 `(gamma ** pos)[:, None]` 改成 `(gamma ** (pos - 1))[:, None]`。Expected：`7 failed, 9 passed`（`test_the_three_forms_give_the_same_output` 的两个 $\gamma < 1$、`test_chunk_sizes_that_do_not_divide_the_length` 的四个、`test_a_decay_weights_older_tokens_by_powers_of_gamma`）。
2. recurrent 形式忘了衰减：把 `S = gamma * S + torch.outer(v[t], k[t])` 改成 `S = S + torch.outer(v[t], k[t])`。Expected：`2 failed, 14 passed`（`test_the_three_forms_give_the_same_output` 的 $\gamma = 0.9$、0.5）。
3. 对角线也遮住：把 `torch.where(gap >= 0,` 改成 `torch.where(gap > 0,`。Expected：`6 failed, 10 passed`（`test_decay_mask_is_causal_and_geometric`、`test_the_three_forms_give_the_same_output` 的三个、`test_no_decay_is_plain_causal_linear_attention`、`test_a_decay_weights_older_tokens_by_powers_of_gamma`）。
4. 把 $\gamma^{i-j}$ 乘上布尔 mask：把 `return torch.where(gap >= 0, gamma ** gap.clamp(min=0), torch.zeros((), dtype=dtype))` 改成 `return (gamma ** gap) * (gap >= 0)`。Expected：`1 failed, 15 passed`（`test_decay_mask_is_causal_and_geometric`：长序列里出现 NaN）。
5. 块尾更新状态时多衰减一次：把 `(gamma ** (n - pos))` 改成 `(gamma ** (n - pos + 1))`。Expected：`7 failed, 9 passed`（和第 1 条同样的七个）。
6. 不要因果 mask：把 `return torch.where(gap >= 0, gamma ** gap.clamp(min=0), torch.zeros((), dtype=dtype))` 改成 `return gamma ** gap.clamp(min=0)`。Expected：`12 failed, 4 passed`（通过的只有 `test_elu_feature_is_positive`、`test_changing_future_tokens_does_not_change_past_outputs` 的 recurrent 一个，和 `test_chunk_sizes_that_do_not_divide_the_length` 里块长 10、16 这两个只有一块、和并行形式算法一样的）。
7. 块尾的状态只衰减一次：把 `S = gamma ** n * S +` 改成 `S = gamma * S +`。Expected：`5 failed, 11 passed`（`test_the_three_forms_give_the_same_output` 的两个 $\gamma < 1$、`test_chunk_sizes_that_do_not_divide_the_length` 里块长 3、4 的两个和 `test_a_decay_weights_older_tokens_by_powers_of_gamma`；块长 1 时 $\gamma^n = \gamma$，块长 7、10、16 时第二块以后不再更新状态，都测不出来）。

第 3 条和 Task 1 的 TS 一侧「对角线也遮住」（`j >= i`）对应，两边都抓得住；Task 1 的其余三条是图的画法，Python 一侧对应的是三种形式一致的测试。

恢复后 `cmp .superpowers/sdd/7b-logs/linear_attention.py.bak solutions/architectures/linear_attention.py` 没有输出，再跑一次，`16 passed`。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/linear-attention.spec.ts`：

```ts
import { expect, test, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'architectures/linear-attention/';
const CODE = 'figure.ac';
const NAMES = ['softmax', '并行形式', 'recurrent 形式', 'chunkwise 形式'];
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

test('the four panels compute the same 36 causal pairs four ways: 36, 36, none and 20 explicitly, the rest through S', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(NAMES);
  for (const [name, pair, state, chips, s, mem] of [
    ['softmax', 36, 0, 8, 0, '8 组 k、v'],
    ['并行形式', 36, 0, 0, 0, '改用 recurrent'],
    ['recurrent 形式', 0, 36, 0, 1, '1 个 S'],
    ['chunkwise 形式', 20, 16, 0, 1, '1 个 S'],
  ] as const) {
    const p = panel(page, name);
    await expect(p.locator('.lna__cell--pair'), name).toHaveCount(pair);
    await expect(p.locator('.lna__cell--state'), name).toHaveCount(state);
    await expect(p.locator('.lna__cell--masked'), name).toHaveCount(28);
    await expect(p.locator('.lna__chip'), name).toHaveCount(chips);
    await expect(p.locator('.lna__s'), name).toHaveCount(s);
    await expect(p.locator('[data-v="pair"]'), name).toHaveText(String(pair));
    await expect(p.locator('[data-v="mem"]'), name).toHaveText(mem);
  }
  // chunkwise 块内的对都在对角线上的两个 4 × 4 块里，块间的对都在左下角
  const chunk = panel(page, 'chunkwise 形式');
  const blockOf = (els: Element[]) => els.map((el) => `${Math.floor(Number(el.getAttribute('data-i')) / 4)}${Math.floor(Number(el.getAttribute('data-j')) / 4)}`);
  expect(new Set(await chunk.locator('.lna__cell--pair').evaluateAll(blockOf))).toEqual(new Set(['00', '11']));
  expect(new Set(await chunk.locator('.lna__cell--state').evaluateAll(blockOf))).toEqual(new Set(['10']));
  await expect(page.locator('figure.cmp thead th')).toHaveText(['形式', '训练时怎么算', '每生成一个 token', '解码时的显存', '精确召回']);
  await expect(page.locator('figure.cmp tbody th')).toHaveText(NAMES);
});

test('pointing at an explicit pair, the state S or a cross-chunk pair lights the same thing in every panel and its line of code', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  await point(panel(page, 'softmax').locator('.lna__cell--pair').first(), mobile);
  // 三个面板显式算的格子 + 四行读数 + 代码一行
  await expect(page.locator('.lna__pairs[data-hl-on]')).toHaveCount(3);
  await expect(page.locator('.lna__row[data-hl="pair"][data-hl-on]')).toHaveCount(4);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('scores = (q @ k.T) * decay_mask(q.shape[0], gamma, q.dtype)');
  await expect(page.locator('[data-hl-on]')).toHaveCount(8);
  await point(panel(page, 'chunkwise 形式').locator('.lna__s'), mobile);
  // recurrent 里经过 S 的格子 + 两个 S + 两行读数 + 代码一行
  await expect(page.locator('.lna__s[data-hl-on]')).toHaveCount(2);
  await expect(page.locator('.lna__via[data-hl="state"][data-hl-on]')).toHaveCount(1);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('S = gamma * S + torch.outer(v[t], k[t])');
  await expect(page.locator('[data-hl-on]')).toHaveCount(6);
  await point(panel(page, 'chunkwise 形式').locator('.lna__cell--state').first(), mobile);
  // chunkwise 块间的格子 + 代码一行
  await expect(page.locator('.lna__via[data-hl="chunk"][data-hl-on]')).toHaveCount(1);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('inter = (qc @ S.T) * (gamma ** pos)[:, None]');
  await expect(page.locator('[data-hl-on]')).toHaveCount(2);
});

test('each linked line of the code lights its cells and readouts', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const code = page.locator(CODE);
  for (const [key, text, n] of [
    ['pair', 'scores = (q @ k.T) * decay_mask(q.shape[0], gamma, q.dtype)', 8],
    ['state', 'S = gamma * S + torch.outer(v[t], k[t])', 6],
    ['chunk', 'inter = (qc @ S.T) * (gamma ** pos)[:, None]', 2],
  ] as const) {
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(text);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/architectures/linear_attention.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def elu_feature(x):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「SDPA 与 causal mask」那一页');
});

test('the explicit pairs keep the accent fill and the pairs through S the latent colour in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const accent = await tokenColor(page, '--accent');
  const latent = await tokenColor(page, '--viz-latent');
  for (const name of ['softmax', '并行形式', 'chunkwise 形式']) {
    expect(await panel(page, name).locator('.lna__cell--pair').first().evaluate((el) => getComputedStyle(el).fill), name).toBe(accent);
  }
  for (const name of ['recurrent 形式', 'chunkwise 形式']) {
    expect(await panel(page, name).locator('.lna__cell--state').first().evaluate((el) => getComputedStyle(el).fill), name).toBe(latent);
    expect(await panel(page, name).locator('.lna__s .viz-block__rect').evaluate((el) => getComputedStyle(el).stroke), name).toBe(latent);
  }
  expect(await panel(page, 'softmax').locator('.lna__chip').first().evaluate((el) => getComputedStyle(el).stroke)).toBe(accent);
  for (const name of NAMES) {
    expect(await panel(page, name).locator('[data-v="pair"]').evaluate((el) => getComputedStyle(el).color), name).toBe(accent);
  }
});

test('the panels sit side by side on desktop and two by two on mobile, with no arrows, and the figures and the S label fit', async ({ page }, info) => {
  await page.goto(URL);
  const a = (await panel(page, 'softmax').locator('.cmp__panel').boundingBox())!;
  const b = (await panel(page, '并行形式').locator('.cmp__panel').boundingBox())!;
  const d = (await panel(page, 'chunkwise 形式').locator('.cmp__panel').boundingBox())!;
  if (info.project.name === 'mobile') {
    expect(Math.abs(b.y - a.y)).toBeLessThan(1);
    expect(d.y).toBeGreaterThan(a.y + a.height - 1);
  } else expect(Math.abs(d.y - a.y)).toBeLessThan(1);
  expect(Math.abs(b.width - a.width)).toBeLessThan(1);
  await expect(page.locator('figure.cmp .cmp__arrow').first()).toBeHidden();
  await expectFiguresFit(page);
  const s = page.locator('.lna__s');
  await expect(s).toHaveCount(2);
  for (let i = 0; i < 2; i++) {
    const m = await s.nth(i).evaluate((g) => {
      const t = g.querySelector('text') as SVGTextContentElement;
      return { len: t.getComputedTextLength(), w: Number(g.querySelector('rect')!.getAttribute('width')) };
    });
    expect(m.len).toBeLessThanOrEqual(m.w - 3);
  }
});

test('the architectures module lists linear-attention after the three MoE pages', async ({ page }) => {
  await page.goto('architectures/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 4)).toEqual(['moe-basics', 'moe-load-balancing', 'moe-fine-grained-shared', 'linear-attention']);
  await expect(page.locator('article[data-topic="linear-attention"]')).toContainText('含手撕');
});
```

悬停状态 S 时对准 `g.lna__s` 本身：S 方块中间是「S」这个字，对准里面的 `rect` 会被字挡住，Playwright 一直等到超时。高亮的个数：`pair` 是三个面板的 `g.lna__pairs`、四行读数、代码一行，共 8；`state` 是 recurrent 的 `g.lna__via`、两个 S、两行读数、代码一行，共 6；`chunk` 是 chunkwise 的 `g.lna__via` 和代码一行，共 2。四个面板不画箭头，`.cmp__arrow` 都是隐藏的；手机上 2 × 2 排列（`Compare` 默认的 `mobile="grid"`）。

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/linear-attention.spec.ts`
Expected：`54 page(s) built`；`14 failed`（页面还不存在）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 8: 写页面**

新建 `src/content/topics/architectures/linear-attention.mdx`：

````mdx
---
title: 线性 attention：从核化到 RNN 形式
module: architectures
order: 4
summary: softmax attention 训练时每两个 token 之间都要算一个打分，解码时每一步都要读前面全部的 k、v。线性 attention 把 softmax 换成特征映射的内积，利用结合律把前面的 token 压成一个 d × d 的状态，于是同一个模型有三种等价的算法：并行形式适合训练，recurrent 形式解码时每一步的计算和显存都和长度无关，chunkwise 形式块内并行、块间传状态。代价是固定大小的状态存不下所有键值对，精确召回比 softmax attention 差
keyPoints:
  - 核化（2006.16236）：把 $\exp(q^\top k)$ 换成 $\phi(q)^\top \phi(k)$，$\phi(x) = \operatorname{elu}(x) + 1$；先算 $\sum_j v_j \phi(k_j)^\top$（$d \times d$），一层的计算从 $O(T^2 d)$ 变成 $O(T d^2)$，因果的情况可以写成 RNN，论文标题就叫「Transformers are RNNs」。原式还除以 $\phi(q_i)^\top \sum_j \phi(k_j)$，RetNet、`GLA` 去掉了这个分母
  - 三种形式算的是同一个输出：recurrent 形式 $S_t = S_{t-1} + v_t k_t^\top$、$o_t = S_t q_t$；并行形式 $(Q K^\top \odot M) V$，$M$ 是因果 mask；chunkwise 形式块内用并行形式、块间只传 $S$。训练用并行或 chunkwise，解码用 recurrent
  - 衰减：RetNet（2307.08621）用 $S_t = \gamma S_{t-1} + v_t k_t^\top$，每个 head 一个固定的 $\gamma$，论文给了并行、recurrent、chunkwise recurrent 三种表示；`GLA`（2312.06635）把 $\gamma$ 换成由输入算出、每个 key 维度一个的门，并用 chunkwise 形式写了硬件高效的 FlashLinearAttention
  - 还有一类按通道衰减的：`RWKV`（2305.13048）的 `WKV` 是对过去的 value 按通道指数衰减的加权平均，也能写成 recurrent 形式，论文把这种并行训练、RNN 式推理的模型做到 14B 参数
  - 召回差：所有历史都压在 $d \times d$ 的状态里，key 多于 $d$ 个时不可能两两正交，叠加写入会互相干扰。Zoology（2312.04927）在 17 个 70M 到 1.4B 的模型上发现，gated convolution 类模型和 attention 在 Pile 上的平均质量差距有 82% 能用联想召回解释；Based（2402.18668）在召回和吞吐之间取舍，`JRT`（2407.05483）把上下文读两遍
stats:
  - { value: "O(T²d) → O(Td²)", label: "训练时一层的计算：softmax attention 对线性 attention（T 是长度，d 是 head 的维度）" }
  - { value: "d × d", label: "线性 attention 解码时每个 head 存的状态，和长度无关" }
  - { value: "82%", label: "Zoology（2312.04927）：17 个 70M 到 1.4B 的模型里，gated convolution 类模型和 attention 在 Pile 上的平均质量差距能用联想召回解释的部分" }
questions:
  - id: linattn-kernel
    type: 概念
    q: 线性 attention 是怎样把 attention 的复杂度从长度的平方降到线性的？代价是什么？
    a: |
      softmax attention 的第 $i$ 个输出是

      $$
      o_i = \frac{\sum_{j \le i} \exp(q_i^\top k_j)\, v_j}{\sum_{j \le i} \exp(q_i^\top k_j)}
      $$

      （省略了缩放 $1/\sqrt{d}$。）$\exp(q_i^\top k_j)$ 拆不成「只和 $q_i$ 有关的量」乘「只和 $k_j$ 有关的量」，所以每一对 $(i, j)$ 的打分都要单独算，训练时是 $T \times T$ 个。

      **核化。** 2006.16236 把 $\exp(q^\top k)$ 换成特征映射的内积 $\phi(q)^\top \phi(k)$，用的是 $\phi(x) = \operatorname{elu}(x) + 1$（每一维都是正数，相似度也是正的）。这样求和里只剩 $\phi(q_i)$ 一个和 $i$ 有关的因子，可以提到求和外面：

      - 分子是 $\big(\sum_{j \le i} v_j \phi(k_j)^\top\big) \phi(q_i)$，括号里是一个 $d \times d$ 的矩阵，对 $i$ 做前缀和就行，不用再看每一对；
      - 分母是 $\phi(q_i)^\top \sum_{j \le i} \phi(k_j)$，同样是前缀和。

      一层的计算从 $O(T^2 d)$ 变成 $O(T d^2)$；因果的情况下，前缀和就是一个按 token 更新的状态，模型变成一个 RNN，论文的标题就叫「Transformers are RNNs」。摘要说在很长序列的自回归预测上最多快 4000 倍。

      **代价：**

      - 不再是 softmax：$\phi(q)^\top \phi(k)$ 不会像 $\exp$ 那样把权重集中到少数几个 token 上；
      - 所有历史压进一个 $d \times d$ 的状态，能精确记住的键值对有限，召回比 softmax attention 差（见本页「面试追问」一节的 `linattn-recall`）；
      - 长度不比 $d$ 大多少时，$T d^2$ 并不比 $T^2 d$ 省。

      RetNet（2307.08621）没有分母；`GLA`（2312.06635）引用 RetNet 的经验，说 $\phi$ 取恒等映射、不带分母实际效果就很好，在输出上另加每个 head 的归一化和 Swish 输出门。Based（2402.18668）的线性 attention 保留了分母。本页的公式和代码都不带分母，并把 $\phi$ 作用过的 $q$、$k$ 直接记作 $q$、$k$。

      **追问：`GLA` 的门是什么样的？** RetNet 每个 head 的衰减 $\gamma$ 是固定的常数。`GLA` 的门 $\alpha_t$ 由当前输入算出，每个 key 维度一个，按本页的记号是 $S_t = S_{t-1} \operatorname{Diag}(\alpha_t) + v_t k_t^\top$。论文的主要实验是 340M、1.3B 参数，训练 15B、100B token；摘要说 FlashLinearAttention 作为单独的一层，即使在 1K 这样的短序列上也比 FlashAttention-2 快，在 2K 长度上训练的模型能用到 20K 以上，困惑度没有明显变差。
  - id: linattn-cost
    type: 计算
    q: 一个 head 的维度 $d = 128$，上下文已有 $T = 32{,}768$ 个 token。解码下一个 token 时，softmax attention 和（不带分母的）线性 attention 这个 head 各要存多少个数、做多少次乘加？上下文多长时两者存的一样多？
    a: |
      - **softmax attention**：KV cache 存 $2Td = 2 \times 32{,}768 \times 128 = 8{,}388{,}608$ 个数。新 token 的 $q$ 和每个 $k$ 做内积是 $Td$ 次乘加，按权重加权求和 $v$ 又是 $Td$ 次，一共约 $2Td \approx 8.4\text{M}$ 次，随长度线性增长。
      - **线性 attention**：只存状态 $S$，$d^2 = 16{,}384$ 个数。更新 $S \leftarrow S + v k^\top$ 是 $d^2$ 次乘加，读出 $S q$ 又是 $d^2$ 次，一共 $2d^2 = 32{,}768$ 次，和长度无关。
      - 两者之比是 $2Td / d^2 = 2T/d = 512$。$2Td = d^2$ 时 $T = d/2 = 64$：上下文超过 64 个 token，线性 attention 存的就更少。

      这里只算了一个 head、一层。带衰减时更新多一次乘法（$S \leftarrow \gamma S + v k^\top$），数量级不变；特征映射把 $q$、$k$ 的维度扩大时（Based 的泰勒展开就是这样），状态跟着变大。训练时的账不同：并行形式要算 $T \times T$ 的打分，chunkwise 形式块长为 $C$ 时约 $O(T C d + T d^2)$，见本页「推导」一节。
  - id: linattn-compare
    type: 对比
    q: 对照本页「图示」一节，比较四个面板：训练时各显式算了哪些对、哪些对经过状态 $S$，解码时各要存什么？后三个面板的输出为什么完全一样，召回能力却和第一个不同？
    a: |
      四个面板画的都是 8 个 token 的因果 attention，看得见的都是 $j \le i$ 的 36 对：

      - **softmax attention**：36 对都显式算出打分，再按行做 softmax；解码时要存前面全部 8 组 k、v，存的东西随长度增长。
      - **并行形式**：同样 36 对显式算出 $q_i^\top k_j$，乘上因果 mask，不做 softmax；适合训练，解码时改用 recurrent 形式。
      - **recurrent 形式**：一对都不显式算，每个 token 把 $v_t k_t^\top$ 写进同一个 $S$，36 对都经过 $S$；训练时要串行走 8 步，解码时只存一个 $d \times d$ 的 $S$。
      - **chunkwise 形式**（块长 4）：块内 $2 \times 10 = 20$ 对显式算，块间的 16 对经过前一块留下的 $S$；串行的只有 2 块。

      后三个面板是同一个函数 $o_i = \sum_{j \le i} (q_i^\top k_j) v_j$ 的三种算法：乘法对加法有结合律，先算 $q_i^\top k_j$ 再加权求和（并行形式），还是先把 $v_j k_j^\top$ 加起来再乘 $q_i$（recurrent 形式），结果一样，只是算的顺序和能不能并行不同。本页的手撕代码用 `torch.testing.assert_close` 检查三者一致。

      softmax attention 是另一个函数：$\exp(q_i^\top k_j)$ 没法先对 $j$ 求和，所以每一对都要显式算，代价是存全部 k、v；好处也在这里，任何一个旧的 k、v 都原样留着，新 token 想取哪个就能精确地取出来。线性 attention 的三种形式把所有历史叠进一个 $d \times d$ 的 $S$，key 一多就互相干扰，取不准。
  - id: linattn-recall
    type: 开放
    q: 线性 attention 的召回为什么比 softmax attention 差？有哪些补救办法？
    a: |
      **原因：状态是固定大小的。** 写入 $n$ 对以后 $S = \sum_j v_j k_j^\top$，用某个旧的 key $k_i$ 去读：

      $$
      S k_i = (k_i^\top k_i)\, v_i + \sum_{j \ne i} (k_j^\top k_i)\, v_j
      $$

      第二项是串扰。key 两两正交时串扰为 0，但 $d$ 维里最多只有 $d$ 个两两正交的向量，key 多于 $d$ 个时一定互相干扰；而且同一个 key 写两次时，两次的 value 会加在一起，旧值擦不掉。softmax attention 把每个 k、v 原样存着，没有这个上限。

      **证据。** Zoology（2312.04927）训了 17 个 70M 到 1.4B 的模型，gated convolution 类模型（H3、Hyena、`RWKV`）在 Pile 上比 attention 差最多 2.1 个困惑度；联想召回（前文出现过的「键 → 值」再被问到）只占 6.4% 的 token，却解释了平均 82% 的差距；70M 的 attention 模型在联想召回上就比 1.4B 的 gated convolution 模型好。论文据此设计了多查询的联想召回合成任务 `MQAR`。

      **补救：**

      - **用状态大小换召回**：Based（2402.18668）用泰勒展开的特征映射，配上很小的滑动窗口 attention（论文 v2 正文：约 20% 线性 attention 层、20% 滑动窗口 attention 层、60% gated convolution 层），通过特征维度调状态大小，在召回和吞吐之间取舍；摘要说 1.3B 的模型生成 1024 个 token 时吞吐是 FlashAttention-2 的 24 倍。
      - **读两遍**：`JRT`（2407.05483）把上下文在提示里重复一遍，recurrent 模型看过问题以后还能再读一次上下文，决定该记什么；摘要说在 16 个 recurrent 模型、6 个上下文学习任务上平均提高 11.0 ± 1.3 分。
      - **改写入规则**：线性 attention 只会叠加；先读出旧值、按误差改写的 delta rule 可以覆盖同一个 key 的旧值。
      - **和少量 full attention 混合**：大部分层用线性 attention 层，留几层 full attention 负责精确召回。

      2501.12352 给了一个统一的看法：线性 attention、状态空间模型、fast-weight programmer、在线学习器乃至 softmax attention，都是「测试时回归」的特例，状态是在线拟合「key → value」映射的结果，区别在三个选择：回归的权重、回归器的函数类、测试时的优化算法。换一个回归目标或优化器，就得到不同的层。

      **追问：召回差是容量不够，还是没训出来？** 2026 年的 2611.32969 在合成任务上发现，可召回的条目数随状态大小的 scaling 在测试的几种线性 attention 架构之间相似，规模够大时单层也能学会跨长距离检索上千个关联；但标准的语言模型训练不能可靠地教会线性模型从上下文复制。作者在训练时做上下文内的句子重复、按上下文敏感度重新加权损失，摘要说能提高召回密集的基准、拉近长距离召回和 softmax 基线的差距，不改架构、token 预算和步数，代价是通用的语言建模略差。

      **追问：短卷积有什么用？** 2026 年的 2609.16183 在固定状态预算的多查询召回上，沿三个单一旋钮拆解：短的因果卷积、转移矩阵的结构、衰减。摘要说卷积的作用最大，在同样的训练下两类模型里都是约 +0.5 的召回；拿不带卷积的单元和带卷积的 Mamba 比，测到的其实是缺了卷积，而不是递推本身。
  - id: linattn-impl
    type: 手撕
    q: 用 PyTorch 写出线性 attention 的并行形式、recurrent 形式和 chunkwise 形式（带可选的标量衰减 $\gamma$），并说明怎样测试三者等价。
    a: |
      完整代码和测试见本页「手撕」一节。关键几行：

      ```python
      scores = (q @ k.T) * decay_mask(T, gamma, q.dtype)       # 并行形式
      S = gamma * S + torch.outer(v[t], k[t])                   # recurrent 形式
      inter = (qc @ S.T) * (gamma ** pos)[:, None]              # chunkwise：前一块的状态
      S = gamma ** n * S + (vc * (gamma ** (n - pos))[:, None]).T @ kc
      ```

      要点：

      - **衰减 mask**：$D_{ij} = \gamma^{i-j}$（$j \le i$），用 `torch.where` 选，不要乘布尔 mask：$j > i$ 时指数是负的，$\gamma$ 很小时会溢出成 inf，inf 乘 0 得 NaN。
      - **chunkwise**：块里第 $i$ 个（从 1 数起）query 读前一块的状态时乘上 $\gamma^i$，块内部分直接调用并行形式；块尾更新状态时，块里第 $j$ 个 token 的写入乘上 $\gamma^{n-j}$。最后一块可以不满。
      - **测试**：三种形式 `assert_close`（$\gamma = 1$、0.9、0.5）；块长不整除长度；不带衰减时等于逐项求和的定义；带衰减时每个旧 token 乘上 $\gamma^{t-j}$；改未来的 token 不影响过去的输出；$\gamma$ 很小、序列很长时 mask 里没有 NaN。
related: []
papers:
  - { title: "Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention", arxiv: "2006.16236", year: 2020 }
  - { title: "RWKV: Reinventing RNNs for the Transformer Era", arxiv: "2305.13048", year: 2023 }
  - { title: "Retentive Network: A Successor to Transformer for Large Language Models", arxiv: "2307.08621", year: 2023 }
  - { title: "Zoology: Measuring and Improving Recall in Efficient Language Models", arxiv: "2312.04927", year: 2023 }
  - { title: "Gated Linear Attention Transformers with Hardware-Efficient Training", arxiv: "2312.06635", year: 2023 }
  - { title: "Simple linear attention language models balance the recall-throughput tradeoff", arxiv: "2402.18668", year: 2024 }
  - { title: "Just read twice: closing the recall gap for recurrent language models", arxiv: "2407.05483", year: 2024 }
  - { title: "Test-time regression: a unifying framework for designing sequence models with associative memory", arxiv: "2501.12352", year: 2025 }
  - { title: "Anatomy of Associative Recall in Fixed-State Recurrences: A Matched-State Decomposition, an Interference Wall, and a Curriculum That Breaks It", arxiv: "2609.16183", year: 2026 }
  - { title: "Eliciting the Recall Capacity of Linear Attention", arxiv: "2611.32969", year: 2026 }
reviewed: false
updated: 2026-12-16
---
import Callout from '@/components/content/Callout.astro';
import Compare from '@/components/compare/Compare.astro';
import ComparePanel from '@/components/compare/ComparePanel.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import LinAttnPanel from '@/components/viz/LinAttnPanel';

## 直觉

softmax attention（见「SDPA 与 causal mask」那一页）让每个 token 和前面所有 token 两两打分：训练时一层要算 $T \times T$ 个打分，解码时每生成一个 token 都要读一遍前面全部的 k、v，KV cache 随长度一直涨。

线性 attention 把 $\exp(q^\top k)$ 换成特征映射的内积。少了 softmax 的归一化，乘法对加法的结合律就能用上：先把前面每个 token 的 $v_j k_j^\top$ 加成一个 $d \times d$ 的矩阵 $S$，新 token 拿自己的 $q$ 乘一下就是输出。$S$ 可以一个 token 一个 token 地更新，模型就成了 RNN：解码时只存 $S$，每一步的计算和显存都和长度无关。训练时又可以把 $T \times T$ 的打分一次算完，或者分块算。

<mark>线性 attention 的并行、recurrent、chunkwise 三种形式算的是同一个输出：并行形式适合训练，recurrent 形式适合解码，chunkwise 形式在两者之间折中；共同的代价是所有历史都压进一个 $d \times d$ 的状态。</mark>

## 图示

<Compare
  label="8 个 token 的因果 attention：四种算法各显式算哪些对、哪些对经过状态 S，解码时存什么"
  legend={[
    { tone: 'accent', label: '显式算出打分的一对' },
    { tone: 'latent', label: '经过状态 S 的一对' },
    { tone: 'muted', label: '看不见（j > i）' },
  ]}
  legendNote="每个面板的格子：行是 query，列是 key；下面一行是解码时存的东西"
  corner="形式"
  columns={[
    { label: '训练时怎么算' },
    { label: '每生成一个 token' },
    { label: '解码时的显存' },
    { label: '精确召回', key: true },
  ]}
  rows={[
    { name: 'softmax', cells: ['约 $T^2/2$ 对，并行', '$O(td)$', '随 $T$ 增长', '能'] },
    { name: '并行形式', cells: ['约 $T^2/2$ 对，并行', '不用来解码', '不用来解码', '受限于状态'] },
    { name: 'recurrent 形式', cells: ['串行 $T$ 步', '$O(d^2)$', '$d \\times d$', '受限于状态'] },
    { name: 'chunkwise 形式', cells: ['块内并行，串行 $T/C$ 块', '$O(d^2)$', '$d \\times d$', '受限于状态'] },
  ]}
>
  <ComparePanel name="softmax" note="按行 softmax，存全部 k、v">
    <LinAttnPanel kind="softmax" />
  </ComparePanel>
  <ComparePanel name="并行形式" note="乘上因果 mask，不做 softmax">
    <LinAttnPanel kind="parallel" />
  </ComparePanel>
  <ComparePanel name="recurrent 形式" note="每个 token 写进同一个 S">
    <LinAttnPanel kind="recurrent" />
  </ComparePanel>
  <ComparePanel name="chunkwise 形式" note="块内并行，块间传 S">
    <LinAttnPanel kind="chunk" />
  </ComparePanel>
  <Fragment slot="caption">

电脑上把鼠标移到格子、状态 S 或下面的读数上（手机上点一下），四个面板里同一种东西和「手撕」里算它的一行一起高亮。

示意：格子只表示每一对怎么算，不表示打分的大小；chunkwise 形式的块长是 4。后三个面板算的是同一个输出（本页「推导」一节）；表格里 $t$ 是已经生成的 token 数，$d$ 是 head 的维度，$C$ 是块长。

  </Fragment>
</Compare>

## 推导

**并行形式等于 recurrent 形式。** 不带分母、$\phi$ 已经作用在 $q$、$k$ 上时，第 $i$ 个输出是

$$
o_i = \sum_{j \le i} (q_i^\top k_j)\, v_j = \Big( \sum_{j \le i} v_j k_j^\top \Big) q_i = S_i q_i
$$

括号里就是 recurrent 形式的状态：$S_i = S_{i-1} + v_i k_i^\top$。把所有 $i$ 写成矩阵，左边是 $(Q K^\top \odot M) V$，$M$ 是下三角全 1 的因果 mask：先算 $T \times T$ 的打分，可以一次并行算完；右边一个 token 一步，每步 $O(d^2)$。

**衰减。** RetNet（2307.08621）给状态加一个每个 head 固定的衰减 $\gamma$：$S_i = \gamma S_{i-1} + v_i k_i^\top$。展开以后第 $j$ 个 token 的写入在第 $i$ 步时衰减了 $i - j$ 次：

$$
o_i = \sum_{j \le i} \gamma^{\,i-j} (q_i^\top k_j)\, v_j
$$

并行形式里的 $M$ 换成 $D_{ij} = \gamma^{\,i-j}$（$j \le i$，其余为 0）。`GLA`（2312.06635）把 $\gamma$ 换成随输入变化、每个 key 维度一个的门：$S_i = S_{i-1} \operatorname{Diag}(\alpha_i) + v_i k_i^\top$。`RWKV`（2305.13048）的 `WKV` 也是按通道指数衰减，再除以同样衰减的权重之和，当前 token 另有一个加成。

**chunkwise 形式。** 把序列切成长为 $C$ 的块。前一块结束时的状态是 $S_s$，块里的第 $i$ 个 token（$s < i \le s + C$）：

$$
o_i = \underbrace{\gamma^{\,i-s} S_s q_i}_{\text{块间}} + \underbrace{\sum_{s < j \le i} \gamma^{\,i-j} (q_i^\top k_j)\, v_j}_{\text{块内}}
$$

块内一项就是块上的并行形式；块间一项只用到前一块留下的 $S_s$。块尾更新状态：$S_{s+C} = \gamma^C S_s + \sum_{s < j \le s + C} \gamma^{\,s+C-j} v_j k_j^\top$。块内的打分每块 $C^2$ 个，一共约 $T C d$ 次乘加；块间每个 token 一次 $d \times d$ 的乘法，约 $T d^2$；只有 $T / C$ 块要串行。$C$ 取 64 这一类数时，块内是矩阵乘，适合 GPU；FlashLinearAttention（2312.06635）就是按这个思路写的 kernel。

<Callout type="warn">
本页的公式和代码都不带分母（RetNet、`GLA` 的写法），没有输出的归一化和门。2006.16236 的原式还除以 $\phi(q_i)^\top \sum_{j \le i} \phi(k_j)$；`GLA` 去掉分母以后，在输出上加了每个 head 的归一化和 Swish 输出门。三种形式在数学上相等，浮点下计算顺序不同，结果只差舍入误差。
</Callout>

## 手撕

下面用 PyTorch 写线性 attention 的三种形式，带可选的标量衰减 $\gamma$；softmax attention 见「SDPA 与 causal mask」那一页的 `sdpa`。测试检查：衰减 mask 的值，$\gamma$ 很小、序列很长时没有 NaN；三种形式在 $\gamma = 1$、0.9、0.5 时一致；块长不整除长度；不带衰减时等于逐项求和的定义；带衰减时每个旧 token 乘上 $\gamma^{t-j}$；改未来的 token 不影响过去的输出；$\operatorname{elu}(x) + 1$ 每一维都是正数。带琥珀色竖线的行和上面的图联动。

<AnnotatedCode src="architectures/linear_attention.py" region="main" />
````

写法上的几点（Global Constraints 之外的）：
- `title`、`summary`、`stats` 的 `label` 是纯文字（D49），不用 `$` 和反引号：summary 里的状态写成「d × d」，stats 的 label 里写「T 是长度，d 是 head 的维度」。
- 「线性」只指 token 混合的复杂度。本页不提 Mamba 以外的状态空间模型细节，Mamba 只在 2609.16183 的追问里出现（那里说的是「带卷积的 Mamba」）。
- 2006.16236 原式的分母只在 `linattn-kernel` 和推导的 Callout 里说；公式、代码、图都不带分母，`GLA` 的门写成本页记号 $S_t = S_{t-1} \operatorname{Diag}(\alpha_t) + v_t k_t^\top$（`GLA` 论文的 $S$ 是 $d_k \times d_v$，写作 $\operatorname{Diag}(\alpha_t) S_{t-1} + k_t^\top v_t$）。
- Zoology 的 82% 是「平均」差距里能用联想召回解释的部分（§3.1 原话 “82% of the average quality gap”），keyPoints、stats 的 label 和 `linattn-recall` 都带「平均」和「17 个 70M 到 1.4B 的模型」。
- Based 只写架构的组成（v2 正文 §6 的约 20% / 20% / 60%）和摘要的 24 倍吞吐（带「1.3B」「生成 1024 个 token」），不写召回的数字：v1 摘要页和 v2 正文的数字不一样（核对过的数字一节）。
- 2026 年 6 月以后的两篇（2611.32969、2609.16183）只在 `linattn-recall` 的两条追问里，带「合成任务」「固定状态预算」「在同样的训练下」这些限定。
- 滑动窗口 attention 写中文，不写缩写（`SWA` 在 Task 8 才登记）；delta rule 和混合架构这里只写纯文字，Task 6、Task 8 写好那两页以后在 `linattn-recall` 里补上指向。

- [ ] **Step 9: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/linear-attention.spec.ts`
Expected：`55 page(s) built`；`14 passed`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: README**

`README.md`，联动 key 清单，在 mlp-backprop 那一段前面（7a 加的 moe-fine-grained-shared 一段后面）：

原文：

```markdown
mlp-backprop 的计算图节点
```

改成：

```markdown
linear-attention 的 `pair`（softmax、并行形式和 chunkwise 形式面板里显式算的格子、四个面板读数的第一行，以及 `linear_attention.py` 里 `parallel_form` 算打分的一行）、`state`（recurrent 形式面板里经过 S 的格子、两个面板里的 S、它们读数的第二行和 `recurrent_form` 更新 S 的一行）、`chunk`（chunkwise 形式面板里块间经过 S 的格子和 `chunkwise_form` 里读前一块状态的一行）；mlp-backprop 的计算图节点
```

`README.md`，「现有的解法」那一句，在 `coding/mlp_backprop.py` 前面（7a 加的 `architectures/moe_fine_grained_shared.py` 后面）：

原文：

```markdown
、`coding/mlp_backprop.py`（NumPy
```

改成：

```markdown
、`architectures/linear_attention.py`（线性 attention 的并行、recurrent、chunkwise 三种形式，带可选的标量衰减和 elu + 1 的特征映射，PyTorch；测试检查三种形式一致、衰减 mask 里没有 NaN）、`coding/mlp_backprop.py`（NumPy
```

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  78 passed (78)`、`Tests  550 passed (550)`（本任务不加单元测试）；pytest `349 passed`；`55 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`685 passed`、`11 skipped`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 70、对比 42、计算 38、开放 47、手撕 35，共 232 题。

Run: `grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色" src/content/topics/architectures solutions/architectures | grep -v "/moe"`
Expected：没有输出（7a 的三页不在本计划的检查范围里）。

Run: `grep -nwE "LBL|EP|SAE|GDN|HLA|dLLM|MDLM" src/content/topics/architectures/linear-attention.mdx | grep -v "{ title:"`
Expected：没有输出。

本页按 id 引用的论文都在 `papers` 里、`papers` 按 id 排好序，2026 年 6 月以后的 id 只出现在答案里：

```bash
f=src/content/topics/architectures/linear-attention.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
```

Expected：`linear-attention.mdx [] [] True` 和 `[]`。

- [ ] **Step 12: 量表格和公式**

`npm run build && npx astro preview --port 4399 --host 127.0.0.1`（另开一个终端），然后在仓库根目录就地运行（不要把脚本拷进仓库根目录）：

```bash
for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs architectures/linear-attention/; done
```

Expected：1280 一行 `tables=[{"cw":760,"nat":595,"slack":165}]`（至少要 30），`displays=5 cut=0 minDisplaySlack=424`；390 一行 `pageOverflow=0 scrollingDisplays=0`。演练时量到的每个公式的余量（`clientWidth` 减去 `.katex-html > .katex-base` 的宽度）：推导里的三个 1280 上 424、579、475px，390 上 14、169、65px；答案里的两个 1280 上 547、495px，390 上 137、85px。390 上最紧的是「并行形式等于 recurrent 形式」那一个，14px，不要再往里加东西。数字差几个像素没关系，余量是负的、表格余量不到 30 才要改。

- [ ] **Step 13: 人工看一遍**

预览还开着，打开 `http://127.0.0.1:4399/architectures/linear-attention/`。四种组合都看一遍（1280 亮、1280 暗、390 亮、390 暗），每种都悬停一次：
- 1280 宽：四个面板并排、等宽，之间没有箭头。每个面板是 8 × 8 的格子，右上的 28 格是虚线；softmax、并行形式下三角 36 格全是主色；recurrent 形式全是另一种颜色（`latent`），下面一个写着「S」的方块；chunkwise 形式对角线上两个 4 × 4 的三角是主色、左下 4 × 4 的方块是另一种颜色，下面也是 S。softmax 下面是 8 个主色描边的小方块。读数两行，不折行：`显式算 36 对` / `36` / `0` / `20`，`解码存 8 组 k、v` / `解码改用 recurrent` / `解码存 1 个 S` / `解码存 1 个 S`。下面的维度表「精确召回」一列有底色。
- 鼠标移到 softmax 的一个主色格子上：三个面板的主色格子、四个面板读数的第一行和「手撕」里 `scores = …` 一行一起高亮；移到 S 上：recurrent 的格子、两个 S、两行读数和 `S = gamma * S + torch.outer(v[t], k[t])` 一行高亮；移到 chunkwise 左下的格子上：只有这些格子和 `inter = …` 一行高亮。
- `linattn-compare` 的题干以「对照本页「图示」一节，」开头，下面有「↑ 回看图示对比」。推导一节的三个公式没有被截断。
- 390 宽：四个面板 2 × 2 排列，读数不折行；维度表在自己的框里横向滚动；展开所有答案，页面没有横向滚动；代码块在自己的框里横向滚动。
- 暗色主题：主色格子、另一种颜色的格子、S 的描边和读数里的数字都看得清，虚线格看得出来但不抢眼。
- 模块页 `/architectures/` 有四张卡片，本页排第四，写「5 道面试题 · 含手撕」。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出（没停掉就按查到的 PID 停）。

- [ ] **Step 14: 提交**

```bash
git add solutions/architectures/linear_attention.py solutions/architectures/test_linear_attention.py tests/e2e/linear-attention.spec.ts src/content/topics/architectures/linear-attention.mdx README.md
git commit -m "feat: linear-attention topic, the fourth page of the architectures module, with the parallel, recurrent and chunkwise forms of linear attention (optional scalar decay), tests and E2E"
```

---

### Task 3: mamba-ssm 的图（`SsmScanExplorer`）

**推荐模型：** standard（衰减 mask 和 ZOH 按公式算；只有两个滑块）

**Files:**
- Create: `src/lib/ssm-scan.ts`、`src/components/viz/SsmScanExplorer.tsx`、`tests/unit/ssm-scan.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `ssx__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`Explorable`（`params` 的每一项是 `{ key, label, min, max, step?, initial, format? }`，值是整数）、`Board`、`Heatmap`（`values` 取 0 到 1 或 `null`，`hl`、`rowLabels`、`colLabels`）。
- Produces：
  - `src/lib/ssm-scan.ts`：`SS_T = 8`、`SS_DELTA = 0.5`、`SS_PICK = 3`（第 4 个 token 的下标）、`SS_A`、`SS_D`（滑块的范围）、`aOf(v) = −v/10`、`dOf(v) = v/4`、`deltas(d4)`、`zoh(delta, A)` 返回 `{ a, b }`、`ssMask(A, d4)`（8 × 8，`j > i` 是 `null`）、`crosses(i, j)`、`ssMode(d4, a4)`；几何 `SS`、`GRID`、`cellX`、`cellY`、`crossBox()`。
  - `src/components/viz/SsmScanExplorer.tsx`：默认导出 `SsmScanExplorer`（放进页面时加 `client:visible`），具名导出不带滑块的 `SsmScanPlot({ A, d4 })`。滑块的名字是「状态矩阵 A」（显示 `−0.5` 这样的值）和「第 4 个 token 的 Δ」（显示 `2.00` 这样的值）。可高亮的元素：36 个 `rect.viz-heat__cell[data-hl="mask"]`、`rect.ssx__cross[data-hl="scan"]`（不接鼠标）；读数 `p.ssx__row` 两行：`data-hl="zoh"`（`b[data-v="a4"]`、`b[data-v="b4"]`）和 `data-hl="scan"`（`b[data-v="far"]`）；`p.ssx__mode[data-v="mode"]` 是一句说明。
  - 联动 key：`mask`、`scan`、`zoh`，Task 4 的 `selective_ssm.py` 用同样的 key。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/ssm-scan.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { SsmScanPlot } from '../../src/components/viz/SsmScanExplorer';
import { aOf, cellX, cellY, crossBox, crosses, deltas, dOf, GRID, SS, SS_A, SS_D, SS_T, ssMask, ssMode, zoh } from '../../src/lib/ssm-scan';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('ssm-scan data', () => {
  it('the sliders start at A = −0.5 and Δ₄ = 2; every other token has Δ = 0.5', () => {
    expect([aOf(SS_A.initial), dOf(SS_D.initial)]).toEqual([-0.5, 2]);
    expect([aOf(SS_A.min), aOf(SS_A.max), dOf(SS_D.min), dOf(SS_D.max)]).toEqual([-0.1, -2, 0, 4]);
    expect(deltas(2)).toEqual([0.5, 0.5, 0.5, 2, 0.5, 0.5, 0.5, 0.5]);
  });
  it('ZOH: a = exp(ΔA) and b̄ = (exp(ΔA) − 1) / A; Δ = 0 skips the token, a small Δ gives b̄ ≈ Δ', () => {
    const z = zoh(2, -0.5);
    expect(z.a).toBeCloseTo(Math.exp(-1), 12);
    expect(z.b).toBeCloseTo((1 - Math.exp(-1)) / 0.5, 12);
    expect(z.b.toFixed(3)).toBe('1.264');
    expect(zoh(0, -0.5).a).toBe(1);
    expect(Math.abs(zoh(0, -0.5).b)).toBe(0);
    // 一阶近似 b̄ ≈ ΔB 只在 Δ 很小时成立；Δ = 2 时差得很远
    expect(zoh(1e-4, -0.5).b).toBeCloseTo(1e-4, 8);
    expect(Math.abs(zoh(2, -0.5).b - 2)).toBeGreaterThan(0.5);
  });
  it('the mask is lower triangular, 1 on the diagonal, and 1-semiseparable: L[i][j] = L[i][k] · L[k][j]', () => {
    const L = ssMask(-0.5, 2);
    for (let i = 0; i < SS_T; i++) {
      expect(L[i][i]).toBe(1);
      for (let j = i + 1; j < SS_T; j++) expect(L[i][j]).toBeNull();
      for (let j = 0; j <= i; j++) for (let k = j; k <= i; k++) expect(L[i][j]!).toBeCloseTo(L[i][k]! * L[k][j]!, 12);
    }
    expect(L[1][0]).toBeCloseTo(Math.exp(-0.25), 12);
    expect(L[3][2]).toBeCloseTo(Math.exp(-1), 12); // 只乘上 a₄
    expect(L[7][0]!.toFixed(3)).toBe('0.082'); // exp(−0.5 × (6 × 0.5 + 2))
  });
  it('Δ₄ = 0 lets the state pass token 4 unchanged; a large Δ₄ with A = −2 clears the first three tokens', () => {
    const skip = ssMask(-0.5, 0);
    expect(skip[3][2]).toBe(1);
    expect(skip[7][0]!).toBeCloseTo(Math.exp(-0.5 * 3), 12);
    const reset = ssMask(-2, 4);
    for (let i = 0; i < SS_T; i++) for (let j = 0; j <= i; j++) if (crosses(i, j)) expect(reset[i][j]!).toBeLessThan(1e-3);
    expect(reset[7][3]!).toBeCloseTo(Math.exp(-2 * 2), 12); // 第 4 列不乘 a₄
  });
  it('the cells through token 4 are rows 4–8 by columns 1–3, and the mode text follows Δ₄', () => {
    let n = 0;
    for (let i = 0; i < SS_T; i++) for (let j = 0; j <= i; j++) if (crosses(i, j)) n += 1;
    expect(n).toBe(15);
    expect(crosses(3, 2)).toBe(true);
    expect(crosses(3, 3)).toBe(false);
    expect(crosses(2, 0)).toBe(false);
    expect(ssMode(0, 1)).toContain('被跳过');
    expect(ssMode(4, zoh(4, -2).a)).toContain('重新开始');
    expect(ssMode(2, zoh(2, -0.5).a)).toContain('忘得越多');
  });
  it('the grid and its outline fit in the board', () => {
    expect(GRID).toBe(158);
    expect(cellX(SS_T - 1) + SS.CELL).toBe(SS.X0 + GRID);
    expect(SS.W - (SS.X0 + GRID)).toBe(SS.X0);
    expect(cellY(SS_T - 1) + SS.CELL).toBeLessThanOrEqual(SS.H - 4);
    const b = crossBox();
    expect(b).toEqual({ x: cellX(0) - 2, y: cellY(3) - 2, w: 62, h: 102 });
    expect(b.y + b.h).toBe(SS.Y0 + GRID + 2);
  });
});

describe('SsmScanPlot', () => {
  it('draws 36 cells of the mask, 28 masked cells, the outline and the readouts at the initial setting', () => {
    const out = renderToStaticMarkup(<SsmScanPlot A={-0.5} d4={2} />);
    expect(out).toContain('<div class="ssx" data-a="-0.5" data-d4="2">');
    expect(count(out, /class="viz-heat__cell" /g)).toBe(36);
    expect(count(out, /class="viz-heat__cell viz-heat__cell--masked"/g)).toBe(28);
    expect(count(out, /data-hl="mask"/g)).toBe(36);
    expect(out).toContain('data-i="7" data-j="0" data-w="0.082"');
    expect(out).toContain('<rect class="ssx__cross" data-hl="scan" x="38" y="80" width="62" height="102" rx="3"></rect>');
    expect(out).toContain('<p class="ssx__row" data-hl="zoh">a₄ = exp(Δ₄·A) = <b data-v="a4">0.368</b>，b̄₄ = <b data-v="b4">1.264</b></p>');
    expect(out).toContain('<p class="ssx__row" data-hl="scan">第 8 个状态里第 1 个输入还剩 L₈₁ = <b data-v="far">0.082</b></p>');
    expect(out).toContain('<p class="ssx__mode" data-v="mode">Δ₄ 越大，前 3 个 token 忘得越多，第 4 个 token 的输入权重 b̄₄ 越大</p>');
    expect(out).not.toContain('<!-- -->');
  });
  it('Δ₄ = 0: a₄ = 1.000, b̄₄ = 0.000 and token 4 is skipped', () => {
    const out = renderToStaticMarkup(<SsmScanPlot A={-0.5} d4={0} />);
    expect(out).toContain('<b data-v="a4">1.000</b>');
    expect(out).toContain('<b data-v="b4">0.000</b>');
    expect(out).toContain('<b data-v="far">0.223</b>');
    expect(out).toContain('被跳过');
  });
});
```

初始设置下的三个读数：$a_4 = e^{-1} = 0.368$，$\bar b_4 = (1 - e^{-1}) / 0.5 = 1.264$，$L_{81} = e^{-0.5 \times (6 \times 0.5 + 2)} = e^{-2.5} = 0.082$。Task 4 的 Python 测试核对同样的三个数。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/ssm-scan.test.tsx`
Expected：`Test Files  1 failed (1)`，`Error: Cannot find module '../../src/components/viz/SsmScanExplorer'`。

- [ ] **Step 3: 数据和几何**

新建 `src/lib/ssm-scan.ts`：

```ts
/**
 * mamba-ssm「图示」：一个通道、状态维度 1 的选择性 SSM 在 8 个 token 上展开（token 从 1 数起，数组下标从 0 起）。
 * 离散化用 ZOH（2312.00752 式 4 的标量情形，B = 1）：a_t = exp(Δ_t A)，b̄_t = (exp(Δ_t A) − 1) / A。
 * h_t = a_t h_{t−1} + b̄_t x_t，展开以后 h_i = Σ_{j ≤ i} L_ij b̄_j x_j，L_ij = a_{j+1} ⋯ a_i（j = i 时是 1，j > i 时没有）：
 * L 是 1-semiseparable 的下三角矩阵，也就是 SSD（2405.21060）里的衰减 mask。和 solutions/architectures/selective_ssm.py 对应。
 * 示意：除第 4 个 token 以外 Δ 都取 0.5；A 和第 4 个 token 的 Δ 由滑块给出；数按公式精确算出。
 */

export const SS_T = 8;
/** 其他 token 的步长 Δ */
export const SS_DELTA = 0.5;
/** 可调的是第 4 个 token（下标 3） */
export const SS_PICK = 3;

/** 滑块是整数：A = −v / 10（−0.1 到 −2.0），Δ₄ = v / 4（0 到 4） */
export const SS_A = { min: 1, max: 20, initial: 5 } as const;
export const SS_D = { min: 0, max: 16, initial: 8 } as const;
export const aOf = (v: number): number => -v / 10;
export const dOf = (v: number): number => v / 4;

export function deltas(d4: number): number[] {
  return Array.from({ length: SS_T }, (_, t) => (t === SS_PICK ? d4 : SS_DELTA));
}

/** ZOH：a = exp(ΔA)，b̄ = (exp(ΔA) − 1) / A（B = 1）；Δ = 0 时 a = 1、b̄ = 0 */
export function zoh(delta: number, A: number): { a: number; b: number } {
  const a = Math.exp(delta * A);
  return { a, b: (a - 1) / A };
}

/** 衰减 mask：L[i][j] = exp(A · (Δ_{j+1} + … + Δ_i))，j > i 是 null */
export function ssMask(A: number, d4: number): (number | null)[][] {
  const ds = deltas(d4);
  return Array.from({ length: SS_T }, (_, i) =>
    Array.from({ length: SS_T }, (_, j) => {
      if (j > i) return null;
      let s = 0;
      for (let k = j + 1; k <= i; k++) s += ds[k];
      return Math.exp(A * s);
    }),
  );
}

/** 穿过第 4 个 token 的格子（第 4 到 8 行、第 1 到 3 列）：这些格子都乘上了 a₄ */
export const crosses = (i: number, j: number): boolean => j < SS_PICK && i >= SS_PICK;

export function ssMode(d4: number, a4: number): string {
  if (d4 === 0) return 'Δ₄ = 0：a₄ = 1、b̄₄ = 0，第 4 个 token 被跳过，状态原样传下去';
  if (a4 < 0.05) return 'Δ₄ 很大：a₄ ≈ 0，前 3 个 token 几乎被清掉，状态从第 4 个 token 重新开始';
  return 'Δ₄ 越大，前 3 个 token 忘得越多，第 4 个 token 的输入权重 b̄₄ 越大';
}

/** 几何（SVG 坐标）：8 × 8 的格子，左边和上面是 1 到 8 的编号 */
export const SS = { W: 238, H: 186, X0: 40, Y0: 22, CELL: 18, GAP: 2 } as const;
const STEP = SS.CELL + SS.GAP;
export const GRID = SS_T * STEP - SS.GAP;
export const cellX = (j: number): number => SS.X0 + j * STEP;
export const cellY = (i: number): number => SS.Y0 + i * STEP;
/** 穿过第 4 个 token 的那一块的外框，每边留 2 */
export function crossBox(): { x: number; y: number; w: number; h: number } {
  return { x: cellX(0) - 2, y: cellY(SS_PICK) - 2, w: SS_PICK * STEP - SS.GAP + 4, h: (SS_T - SS_PICK) * STEP - SS.GAP + 4 };
}
```

- [ ] **Step 4: 组件**

新建 `src/components/viz/SsmScanExplorer.tsx`：

```tsx
import { aOf, crossBox, dOf, SS, SS_A, SS_D, SS_T, ssMask, ssMode, zoh } from '../../lib/ssm-scan';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';
import { Heatmap } from './primitives/Heatmap';

const LABELS = Array.from({ length: SS_T }, (_, t) => String(t + 1));
const f3 = (v: number) => v.toFixed(3);

interface Props {
  /** 状态矩阵 A（标量，负数） */
  A: number;
  /** 第 4 个 token 的步长 Δ */
  d4: number;
}

/**
 * 一个通道的选择性 SSM 的衰减 mask L（行是第几个状态 h_i，列是第几个输入 x_j），颜色越深越接近 1；框住的是穿过第 4 个 token 的格子。
 * 联动 key：mask（L 的格子 ↔ selective_ssm.py 里算 L 的一行）、scan（外框和 L₈₁ 那一行读数 ↔ 递推的一行）、zoh（a₄、b̄₄ 那一行读数 ↔ ZOH 的一行）。
 * 外框不接鼠标（pointer-events: none），格子照常悬停；外框靠读数和代码行点亮。
 */
export function SsmScanPlot({ A, d4 }: Props) {
  const L = ssMask(A, d4);
  const { a, b } = zoh(d4, A);
  const box = crossBox();
  return (
    <div className="ssx" data-a={A} data-d4={d4}>
      <Board width={SS.W} height={SS.H} label={`A = ${A}、第 4 个 token 的 Δ = ${d4} 时的衰减 mask：第 i 行第 j 列是第 j 个输入在第 i 个状态里还剩多少，颜色越深越接近 1`}>
        <Heatmap values={L} x={SS.X0} y={SS.Y0} cell={SS.CELL} gap={SS.GAP} hl="mask" rowLabels={LABELS} colLabels={LABELS} />
        <rect className="ssx__cross" data-hl="scan" x={box.x} y={box.y} width={box.w} height={box.h} rx={3} />
      </Board>
      <div className="ssx__read mono">
        <p className="ssx__row" data-hl="zoh">
          {'a₄ = exp(Δ₄·A) = '}
          <b data-v="a4">{f3(a)}</b>
          {'，b̄₄ = '}
          <b data-v="b4">{f3(b)}</b>
        </p>
        <p className="ssx__row" data-hl="scan">
          {'第 8 个状态里第 1 个输入还剩 L₈₁ = '}
          <b data-v="far">{f3(L[SS_T - 1][0]!)}</b>
        </p>
      </div>
      <p className="ssx__mode" data-v="mode">
        {ssMode(d4, a)}
      </p>
    </div>
  );
}

/** 拖动 A 和第 4 个 token 的 Δ，看选择性的步长怎样让状态记住、跳过或清掉（mamba-ssm 页「图示」） */
export default function SsmScanExplorer() {
  return (
    <Explorable
      label="一个通道的选择性 SSM：拖动 A 和第 4 个 token 的步长 Δ，看衰减 mask 和第 4 个 token 的输入权重怎么变"
      params={[
        { key: 'A', label: '状态矩阵 A', min: SS_A.min, max: SS_A.max, initial: SS_A.initial, format: (v) => `−${(v / 10).toFixed(1)}` },
        { key: 'd', label: '第 4 个 token 的 Δ', min: SS_D.min, max: SS_D.max, initial: SS_D.initial, format: (v) => (v / 4).toFixed(2) },
      ]}
    >
      {({ A, d }) => (
        <>
          <SsmScanPlot A={aOf(A)} d4={dOf(d)} />
          <p className="ssx__note">
            {`一个通道、状态维度 1，B = C = 1；除第 4 个 token 以外，每个 token 的 Δ 都是 0.5。第 i 行第 j 列是第 j 个输入在第 i 个状态里还剩多少（不算输入权重 b̄），等于第 j+1 到第 i 个 token 的 a 连乘，所以格子越往左下越浅；框里是穿过第 4 个 token 的格子，都乘上了 a₄。示意：数按 ZOH 的公式精确算出。`}
          </p>
        </>
      )}
    </Explorable>
  );
}
```

文字都用模板字符串或单独的 `{'…'}` 写，`SsmScanPlot` 的静态输出里没有 `<!-- -->`（单元测试检查）。外框 `ssx__cross` 不接鼠标：它盖在 15 个格子上面，接了鼠标格子就悬停不到了；它由 `scan` 那一行读数和代码里递推的一行点亮。

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/ssm-scan.test.tsx`
Expected：`Tests  8 passed (8)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- SsmScanExplorer（mamba-ssm 的可调图：一个通道的选择性 SSM 和它的衰减 mask） ---------- */
.ssx .viz-svg { max-width: 340px; margin: 4px auto 8px; }
.ssx__cross { fill: none; stroke: var(--text); stroke-width: 1.5; pointer-events: none; }
.ssx__read { margin: 0; font-size: 0.8rem; line-height: 1.7; }
.ssx__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.ssx__read b { color: var(--accent); }
.ssx__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
.ssx__mode { margin: 4px 0 0; padding: 0 4px; font-size: 0.8rem; line-height: 1.6; color: var(--text); }
.ssx__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

格子用 `Heatmap` 的通用样式（主色，深浅是值）；外框用 `--text` 描边，不用主色：外框压在主色的格子上，主色描边看不出来。本计划不加新的文字和背景组合。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/ssm-scan.test.tsx`，看到失败后恢复（先 `cp src/lib/ssm-scan.ts .superpowers/sdd/7b-logs/ssm-scan.ts.bak`，看完 `cp` 回来，再 `cmp` 确认一样）：
- 用一阶近似代替 ZOH：`return { a, b: (a - 1) / A };` 改成 `return { a, b: delta };`：`2 failed`。
- 连乘多乘了第 j 个 token：`for (let k = j + 1; k <= i; k++) s += ds[k];` 改成 `for (let k = j; k <= i; k++) s += ds[k];`：`4 failed`。
- 连乘少乘了第 i 个 token：`for (let k = j + 1; k <= i; k++) s += ds[k];` 改成 `for (let k = j + 1; k < i; k++) s += ds[k];`：`4 failed`。
- 第 4 列也算成穿过第 4 个 token：`j < SS_PICK && i >= SS_PICK` 改成 `j <= SS_PICK && i >= SS_PICK`：`2 failed`。
- 对角线也遮住：`if (j > i) return null;` 改成 `if (j >= i) return null;`：`2 failed`。

前三个错误在 Task 4 的 Python 一侧也各有测试抓住（`zoh_discretize` 写成 $\bar B = \Delta B$、`ssd_matrix_form` 的累加差一位）。

- [ ] **Step 8: README**

`README.md`，图组件清单，在 `MlpBackpropStepper` 那一条前面（Task 1 加的 `LinAttnPanel` 那一条后面）：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `SsmScanExplorer`（mamba-ssm 的可调图）：`<SsmScanExplorer client:visible />`，一个通道、状态维度 1 的选择性 SSM 在 8 个 token 上展开，用 `Heatmap` 画衰减 mask L（第 i 行第 j 列是第 j+1 到第 i 个 token 的 a = exp(ΔA) 的连乘，下三角、1-semiseparable）。两个滑块：A（−0.1 到 −2.0）和第 4 个 token 的 Δ（0 到 4，其他 token 都是 0.5）。外框是穿过第 4 个 token 的 15 格（不接鼠标，靠读数和代码行点亮）；读数是 a₄、ZOH 的 b̄₄、L₈₁ 和一句说明（Δ₄ = 0 时跳过这个 token，Δ₄ 很大时状态清零）。数据和几何在 `src/lib/ssm-scan.ts`，`SsmScanPlot` 是不带滑块的那一部分（单元测试用）。读数的行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `ssx__` 一节。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  79 passed (79)`、`Tests  558 passed (558)`；pytest `349 passed`；`55 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`685 passed`、`11 skipped`（这个任务只加单元测试）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/ssm-scan.ts src/components/viz/SsmScanExplorer.tsx tests/unit/ssm-scan.test.tsx src/styles/viz.css README.md
git commit -m "feat: SsmScanExplorer figure for mamba-ssm (a one-channel selective SSM: the ZOH step, the 1-semiseparable decay mask, and skipping or resetting with the step size)"
```

---

### Task 4: mamba-ssm 知识点（ZOH、选择性扫描和 SSD 矩阵形式的 PyTorch 解法 + 页面 + E2E）；登记 `SSM`、`SSD`；从 linear-attention 指过来

**推荐模型：** standard（内容照抄；只改本计划 Task 2 写的一页）

**Files:**
- Create: `solutions/architectures/selective_ssm.py`、`solutions/architectures/test_selective_ssm.py`、`tests/e2e/mamba-ssm.spec.ts`、`src/content/topics/architectures/mamba-ssm.mdx`
- Modify: `src/data/glossary.ts`（登记 `SSM`、`SSD`）、`src/content/topics/architectures/linear-attention.mdx`（`related`、推导里加一句）、`README.md`（联动 key、现有的解法）

**Interfaces:**
- Consumes：Task 3 的 `SsmScanExplorer`（`client:visible`）和它的联动 key `mask`、`scan`、`zoh`；Task 2 的页面（标题「线性 attention：从核化到 RNN 形式」）。
- Produces：
  - `zoh_discretize(delta, A, B)` 返回 `(A_bar, B_bar)`，形状都是 `(T, D, N)`；`selective_scan(x, delta, A, B, C)`，`x`、`delta` 是 `(T, D)`，`A` 是 `(D, N)`，`B`、`C` 是 `(T, N)`；`ssd_matrix_form(x, delta, a, B, C)`，一个 head：`x` 是 `(T, P)`，`delta` 是 `(T,)`，`a` 是负的标量。
  - 页面 `architectures/mamba-ssm`（标题「状态空间模型与 Mamba：选择性扫描与 SSD」），题目 id：`mamba-selective`（概念）、`mamba-ssd`（计算）、`mamba-compare`（对比）、`mamba-limits`（开放）、`mamba-impl`（手撕）。
  - `@hl` 行：`zoh`（`zoh_discretize` 里算 `B_bar` 的一行）、`scan`（`selective_scan` 里递推的一行）、`mask`（`ssd_matrix_form` 里算 `L` 的一行）。
  - 词表：`SSM`、`SSD`，`topic: 'mamba-ssm'`。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/architectures/test_selective_ssm.py`：

```python
import math

import pytest
import torch

from selective_ssm import selective_scan, ssd_matrix_form, zoh_discretize


def make(T=12, D=3, N=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(T, D, generator=g, dtype=torch.float64)
    delta = torch.nn.functional.softplus(torch.randn(T, D, generator=g, dtype=torch.float64))
    A = -torch.rand(D, N, generator=g, dtype=torch.float64) * 2 - 0.1
    B = torch.randn(T, N, generator=g, dtype=torch.float64)
    C = torch.randn(T, N, generator=g, dtype=torch.float64)
    return x, delta, A, B, C


def test_zoh_is_the_exact_solution_over_one_step():
    # 连续系统 h' = a h + b x、x 在一步内不变时，走 Δ 时间的精确解是 [[ΔA, ΔB], [0, 0]] 的矩阵指数的第一行
    _, delta, A, B, _ = make(T=3, D=2, N=2)
    A_bar, B_bar = zoh_discretize(delta, A, B)
    for t in range(3):
        for d in range(2):
            for n in range(2):
                m = torch.tensor([[delta[t, d] * A[d, n], delta[t, d] * B[t, n]], [0.0, 0.0]], dtype=torch.float64)
                e = torch.linalg.matrix_exp(m)
                assert torch.isclose(A_bar[t, d, n], e[0, 0])
                assert torch.isclose(B_bar[t, d, n], e[0, 1])


def test_zoh_limits_skip_and_first_order():
    A = torch.tensor([[-0.5]], dtype=torch.float64)
    B = torch.tensor([[1.0]], dtype=torch.float64)
    A_bar, B_bar = zoh_discretize(torch.tensor([[0.0]], dtype=torch.float64), A, B)
    assert A_bar.item() == 1.0 and B_bar.item() == 0.0  # Δ = 0：跳过
    _, B_small = zoh_discretize(torch.tensor([[1e-4]], dtype=torch.float64), A, B)
    assert B_small.item() == pytest.approx(1e-4, rel=1e-4)  # Δ 很小时 B̄ ≈ ΔB
    _, B_big = zoh_discretize(torch.tensor([[2.0]], dtype=torch.float64), A, B)
    assert abs(B_big.item() - 2.0) > 0.5  # Δ = 2 时一阶近似差得很远


def test_the_figure_numbers():
    # 本页「图示」的初始设置：A = −0.5，第 4 个 token 的 Δ = 2，其他都是 0.5，B = C = 1
    delta = torch.full((8,), 0.5, dtype=torch.float64)
    delta[3] = 2.0
    A_bar, B_bar = zoh_discretize(delta[:, None], torch.tensor([[-0.5]], dtype=torch.float64), torch.ones(8, 1, dtype=torch.float64))
    assert round(A_bar[3, 0, 0].item(), 3) == 0.368
    assert round(B_bar[3, 0, 0].item(), 3) == 1.264
    # 只在第 1 个 token 输入 1：第 8 个输出除以第 1 个 token 的 b̄，就是 L[8, 1]
    x = torch.zeros(8, 1, dtype=torch.float64)
    x[0] = 1.0
    y = ssd_matrix_form(x, delta, -0.5, torch.ones(8, 1, dtype=torch.float64), torch.ones(8, 1, dtype=torch.float64))
    assert round((y[7, 0] / B_bar[0, 0, 0]).item(), 3) == 0.082
    assert y[7, 0] / B_bar[0, 0, 0] == pytest.approx(math.exp(-2.5))


@pytest.mark.parametrize("a", [-0.3, -1.5])
def test_scan_and_ssd_matrix_form_give_the_same_output(a):
    x, delta, _, B, C = make(T=12, D=3, N=4)
    head_delta = delta[:, 0]  # 一个 head 的所有通道共用 Δ_t
    A = torch.full((3, 4), a, dtype=torch.float64)  # A = a·I：每个通道、每个状态维度都是同一个 a
    scan = selective_scan(x, head_delta[:, None].expand(12, 3), A, B, C)
    torch.testing.assert_close(ssd_matrix_form(x, head_delta, a, B, C), scan)


def test_time_invariant_ssm_is_a_convolution():
    # Δ、B、C 不随时间变（S4 这类）时，y_t = Σ_k K_k x_{t−k}，K_k = Σ_n C_n Ā_n^k B̄_n
    T, D, N = 10, 2, 3
    x, delta, A, B, C = make(T=T, D=D, N=N)
    delta, B, C = delta[:1].expand(T, D), B[:1].expand(T, N), C[:1].expand(T, N)
    y = selective_scan(x, delta, A, B, C)
    A_bar, B_bar = zoh_discretize(delta, A, B)
    K = torch.stack([(A_bar[0] ** k * B_bar[0]) @ C[0] for k in range(T)])  # (T, D)
    conv = torch.stack([sum(K[k] * x[t - k] for k in range(t + 1)) for t in range(T)])
    torch.testing.assert_close(y, conv)


def test_a_large_step_resets_the_state():
    x, delta, A, B, C = make(T=10, D=2, N=3)
    delta = delta.clone()
    delta[5] = 1000.0  # A 最大是 −0.1：Ā = exp(1000·A) ≤ exp(−100) ≈ 0
    before = selective_scan(x, delta, A, B, C)
    x2 = x.clone()
    x2[:5] = torch.randn(5, 2, dtype=torch.float64)
    after = selective_scan(x2, delta, A, B, C)
    torch.testing.assert_close(after[5:], before[5:], atol=1e-12, rtol=0)
    assert not torch.allclose(after[:5], before[:5])


def test_a_zero_step_skips_the_token():
    x, delta, A, B, C = make(T=10, D=2, N=3)
    delta = delta.clone()
    delta[4] = 0.0  # Ā = 1、B̄ = 0
    before = selective_scan(x, delta, A, B, C)
    x2 = x.clone()
    x2[4] = 100.0
    torch.testing.assert_close(selective_scan(x2, delta, A, B, C), before)


def test_the_matrix_form_has_no_nan_on_a_long_sequence():
    T = 300
    x = torch.randn(T, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    delta = torch.full((T,), 5.0, dtype=torch.float64)
    B = torch.ones(T, 1, dtype=torch.float64)
    y = ssd_matrix_form(x, delta, -2.0, B, B)
    assert torch.isfinite(y).all()
    # 每一步衰减成 exp(−10)，输出几乎只剩当前 token：y_t ≈ b̄ x_t
    torch.testing.assert_close(y, (1 - math.exp(-10)) / 2 * x, atol=1e-3, rtol=0)


@pytest.mark.parametrize("form", ["scan", "ssd"])
def test_changing_future_tokens_does_not_change_past_outputs(form):
    x, delta, _, B, C = make(T=10, D=3, N=4)
    head_delta = delta[:, 0]
    run = {
        "scan": lambda x: selective_scan(x, head_delta[:, None].expand(10, 3), torch.full((3, 4), -0.7, dtype=torch.float64), B, C),
        "ssd": lambda x: ssd_matrix_form(x, head_delta, -0.7, B, C),
    }[form]
    before = run(x)
    x2 = x.clone()
    x2[6:] = torch.randn(4, 3, dtype=torch.float64)
    torch.testing.assert_close(run(x2)[:6], before[:6])
```

文件名不叫 `mamba_ssm.py`：那是 Mamba 官方 pip 包的模块名，README 要求解法的文件名不和已安装的包重名。`test_the_figure_numbers` 核对 Task 3 图里初始设置下的 0.368、1.264、0.082。`test_a_large_step_resets_the_state` 把一个 token 的 $\Delta$ 设成 1000：`make` 里 $A$ 最大是 $-0.1$，$\exp(1000 A) \le e^{-100}$；设成 50 时 $e^{-5} \approx 0.007$ 清不干净。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/architectures/test_selective_ssm.py`
Expected：`1 error`，收集时 `ModuleNotFoundError: No module named 'selective_ssm'`。

- [ ] **Step 3: 实现**

新建 `solutions/architectures/selective_ssm.py`：

```python
"""选择性状态空间模型：ZOH 离散化、Mamba 的选择性扫描（逐步递推），以及 Mamba-2 的 SSD 矩阵形式，PyTorch。
selective_scan 里 x 的形状是 (T, D)：D 个通道各自过一个状态维度为 N 的对角 SSM，A 是 (D, N)，Δ 是 (T, D)，B、C 是 (T, N)（所有通道共用）。
ssd_matrix_form 里是一个 head：P 个通道共用每个 token 的 Δ_t 和一个标量 a（A = a·I），x 是 (T, P)。"""
import torch


# @region:main
def zoh_discretize(delta, A, B):
    # @step:1 ZOH（2312.00752 式 4）：Ā = exp(ΔA)，B̄ = (ΔA)⁻¹(exp(ΔA) − I)·ΔB；A 是对角的，逐元素就是 (exp(ΔA) − 1) / A · B
    dA = delta[:, :, None] * A[None]  # (T, D, N)
    A_bar = torch.exp(dA)
    B_bar = (A_bar - 1) / A[None] * B[:, None, :]  # @hl:zoh
    # 💡 Δ → 0 时 Ā → 1、B̄ → 0：这个 token 被跳过；ΔA 很小时 B̄ ≈ ΔB
    return A_bar, B_bar


def selective_scan(x, delta, A, B, C):
    # @step:2 选择性扫描：Δ、B、C 随 token 变，A 不变；h_t = Ā_t h_{t−1} + B̄_t x_t，y_t = C_t · h_t
    A_bar, B_bar = zoh_discretize(delta, A, B)
    h = x.new_zeros(A.shape)  # (D, N)
    ys = []
    for t in range(x.shape[0]):
        h = A_bar[t] * h + B_bar[t] * x[t][:, None]  # @hl:scan
        ys.append(h @ C[t])
    # ⚠️ 参数随时间变，不能再写成一个卷积核，只能按时间扫；Mamba 用 kernel fusion、并行扫描和重算把这一步做快
    return torch.stack(ys)


def ssd_matrix_form(x, delta, a, B, C):
    # @step:3 SSD（2405.21060）：A = a·I 时 y = (L ∘ C Bᵀ)(b̄ ∘ x)，L[i, j] = a_{j+1} ⋯ a_i 是 1-semiseparable 的衰减 mask
    seg = torch.cumsum(delta * a, 0)  # seg[i] = (Δ_1 + … + Δ_i)·a
    i = torch.arange(x.shape[0])
    # ⚠️ j > i 的位置先换成 −inf 再取 exp：直接取 exp 的话，那里的差是正数，序列一长就溢出成 inf，乘上 0 是 NaN
    L = torch.exp(torch.where(i[:, None] >= i[None, :], seg[:, None] - seg[None, :], -torch.inf))  # @hl:mask
    b_bar = (torch.exp(delta * a) - 1) / a  # ZOH 的 B̄ = b̄·B
    return (L * (C @ B.T)) @ (b_bar[:, None] * x)
# @endregion
```

按论文写 ZOH（2312.00752 式 4），不写 $\bar B = \Delta B$：Mamba-3（2603.15569 §3.1.1）说 Mamba-1、Mamba-2 公开的实现用的是后者，页面的 Callout 交代这一点。`ssd_matrix_form` 用和扫描同一个 ZOH，所以两者在浮点误差内一致。

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm run test:py -- solutions/architectures/test_selective_ssm.py`
Expected：`11 passed`。

Run: `npm run test:py`
Expected：`360 passed`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

先执行 `find solutions -name __pycache__ -prune -exec rm -rf {} +`。改之前 `cp solutions/architectures/selective_ssm.py .superpowers/sdd/7b-logs/selective_ssm.py.bak`。每次只做一处改动（原文在文件里恰好出现一次），跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/architectures/test_selective_ssm.py -o addopts=`，看完 `cp .superpowers/sdd/7b-logs/selective_ssm.py.bak solutions/architectures/selective_ssm.py` 改回去：
1. 扫描用一阶近似代替 ZOH：把 `B_bar = (A_bar - 1) / A[None] * B[:, None, :]` 改成 `B_bar = dA / A[None] * B[:, None, :]`。Expected：`5 failed, 6 passed`（`test_zoh_is_the_exact_solution_over_one_step`、`test_zoh_limits_skip_and_first_order`、`test_the_figure_numbers`、`test_scan_and_ssd_matrix_form_give_the_same_output` 的两个）。
2. 衰减多乘了第 j 个 token：把 `seg[:, None] - seg[None, :], -torch.inf` 改成 `seg[:, None] - seg[None, :] + (delta * a)[None, :], -torch.inf`。Expected：`4 failed, 7 passed`（`test_the_figure_numbers`、`test_scan_and_ssd_matrix_form_give_the_same_output` 的两个、`test_the_matrix_form_has_no_nan_on_a_long_sequence`）。
3. 衰减少乘了第 i 个 token：把 `seg[:, None] - seg[None, :], -torch.inf` 改成 `seg[:, None] - seg[None, :] - (delta * a)[:, None], -torch.inf`。Expected：`4 failed, 7 passed`（和第 2 条同样的四个）。
4. 先取 exp 再乘上布尔 mask：把 `L = torch.exp(torch.where(i[:, None] >= i[None, :], seg[:, None] - seg[None, :], -torch.inf))` 改成 `L = torch.exp(seg[:, None] - seg[None, :]) * (i[:, None] >= i[None, :])`。Expected：`1 failed, 10 passed`（`test_the_matrix_form_has_no_nan_on_a_long_sequence`：$e^{3000}$ 溢出成 inf，乘上 0 是 NaN）。
5. 扫描忘了衰减：把 `h = A_bar[t] * h + B_bar[t] * x[t][:, None]` 改成 `h = h + B_bar[t] * x[t][:, None]`。Expected：`4 failed, 7 passed`（`test_scan_and_ssd_matrix_form_give_the_same_output` 的两个、`test_time_invariant_ssm_is_a_convolution`、`test_a_large_step_resets_the_state`）。
6. 矩阵形式漏了输入权重：把 `@ (b_bar[:, None] * x)` 改成 `@ x`。Expected：`4 failed, 7 passed`（和第 2 条同样的四个）。
7. 对角线也遮住：把 `i[:, None] >= i[None, :]` 改成 `i[:, None] > i[None, :]`。Expected：`3 failed, 8 passed`（`test_scan_and_ssd_matrix_form_give_the_same_output` 的两个、`test_the_matrix_form_has_no_nan_on_a_long_sequence`）。
8. 矩阵形式用一阶近似：把 `b_bar = (torch.exp(delta * a) - 1) / a` 改成 `b_bar = delta`。Expected：`4 failed, 7 passed`（和第 2 条同样的四个）。

第 1、2、3 条和 Task 3 的 TS 一侧（`zoh` 写成 `b: delta`、连乘从 `k = j` 起、连乘到 `k < i` 止）一一对应，两边都抓得住。

恢复后 `cmp .superpowers/sdd/7b-logs/selective_ssm.py.bak solutions/architectures/selective_ssm.py` 没有输出，再跑一次，`11 passed`。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/mamba-ssm.spec.ts`：

```ts
import { expect, test } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'architectures/mamba-ssm/';
const CODE = 'figure.ac';
const TITLE = '「状态空间模型与 Mamba：选择性扫描与 SSD」那一页';

test('the scan explorer: the step of token 4 skips it at 0, forgets more as it grows, and clears the state with A = −2', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  const w = (i: number, j: number) => fig.locator(`.viz-heat__cell[data-i="${i}"][data-j="${j}"]`);
  const slider = (name: string) => fig.getByRole('slider', { name, exact: true });
  await expect(fig.locator('.viz-heat__cell:not(.viz-heat__cell--masked)')).toHaveCount(36);
  await expect(fig.locator('.viz-heat__cell--masked')).toHaveCount(28);
  await expect(fig.locator('.viz-heat__label')).toHaveCount(16);
  await expect(slider('状态矩阵 A')).toHaveAttribute('aria-valuetext', '−0.5');
  await expect(slider('第 4 个 token 的 Δ')).toHaveAttribute('aria-valuetext', '2.00');
  await expect(v('a4')).toHaveText('0.368');
  await expect(v('b4')).toHaveText('1.264');
  await expect(v('far')).toHaveText('0.082');
  await expect(w(3, 2)).toHaveAttribute('data-w', '0.368'); // 只乘上 a₄
  await expect(w(7, 3)).toHaveAttribute('data-w', '0.368'); // 第 4 列不含 a₄：exp(−0.5 × 4 × 0.5)
  await expect(v('mode')).toContainText('忘得越多');
  await slider('第 4 个 token 的 Δ').focus();
  await slider('第 4 个 token 的 Δ').press('Home');
  await expect(slider('第 4 个 token 的 Δ')).toHaveAttribute('aria-valuetext', '0.00');
  await expect(v('a4')).toHaveText('1.000');
  await expect(v('b4')).toHaveText('0.000');
  await expect(v('far')).toHaveText('0.223');
  await expect(w(3, 2)).toHaveAttribute('data-w', '1');
  await expect(w(7, 3)).toHaveAttribute('data-w', '0.368');
  await expect(v('mode')).toContainText('被跳过');
  await slider('第 4 个 token 的 Δ').press('End');
  await expect(slider('第 4 个 token 的 Δ')).toHaveAttribute('aria-valuetext', '4.00');
  await expect(v('a4')).toHaveText('0.135');
  await expect(v('b4')).toHaveText('1.729');
  await expect(v('far')).toHaveText('0.030');
  await slider('状态矩阵 A').focus();
  await slider('状态矩阵 A').press('End');
  await expect(slider('状态矩阵 A')).toHaveAttribute('aria-valuetext', '−2.0');
  await expect(v('a4')).toHaveText('0.000');
  await expect(v('b4')).toHaveText('0.500');
  await expect(v('far')).toHaveText('0.000');
  await expect(v('mode')).toContainText('重新开始');
  expect(errors).toEqual([]);
});

test('pointing at a cell or a readout lights the mask, the outline or the readout and its line of code', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  await point(fig.locator('.viz-heat__cell[data-i="5"][data-j="1"]'), mobile);
  // 36 个格子 + 代码一行
  await expect(fig.locator('.viz-heat__cell[data-hl-on]')).toHaveCount(36);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('L = torch.exp(torch.where(i[:, None] >= i[None, :], seg[:, None] - seg[None, :], -torch.inf))');
  await expect(page.locator('[data-hl-on]')).toHaveCount(37);
  await point(fig.locator('.ssx__row[data-hl="scan"]'), mobile);
  // 读数一行 + 外框 + 代码一行
  await expect(fig.locator('.ssx__cross[data-hl-on]')).toHaveCount(1);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('h = A_bar[t] * h + B_bar[t] * x[t][:, None]');
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  await point(fig.locator('.ssx__row[data-hl="zoh"]'), mobile);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('B_bar = (A_bar - 1) / A[None] * B[:, None, :]');
  await expect(page.locator('[data-hl-on]')).toHaveCount(2);
});

test('each linked line of the code lights its part of the figure', async ({ page }, info) => {
  await page.goto(URL);
  await hydrate(page, 'figure.viz-explorable');
  const code = page.locator(CODE);
  for (const [key, text, n] of [
    ['zoh', 'B_bar = (A_bar - 1) / A[None] * B[:, None, :]', 2],
    ['scan', 'h = A_bar[t] * h + B_bar[t] * x[t][:, None]', 3],
    ['mask', 'L = torch.exp(torch.where(', 37],
  ] as const) {
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(text);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), info.project.name === 'mobile');
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/architectures/selective_ssm.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def zoh_discretize(delta, A, B):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(4); // 3 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「线性 attention：从核化到 RNN 形式」那一页');
});

test('the mask keeps the accent fill, the outline the text colour, and the readouts the accent colour in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const accent = await tokenColor(page, '--accent');
  expect(await fig.locator('.viz-heat__cell:not(.viz-heat__cell--masked)').first().evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await fig.locator('.ssx__cross').evaluate((el) => getComputedStyle(el).stroke)).toBe(await tokenColor(page, '--text'));
  expect(await fig.locator('.ssx__cross').evaluate((el) => getComputedStyle(el).pointerEvents)).toBe('none');
  expect(await fig.locator('[data-v="far"]').evaluate((el) => getComputedStyle(el).color)).toBe(accent);
});

test('the figures fit, linear-attention points here, and the glossary sends SSM and SSD here', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
  for (const id of ['#gl-ssm', '#gl-ssd']) {
    await expect(page.locator(id), id).toHaveCount(1);
    await expect(page.locator(`${id} .gl-pop__link`), id).toHaveCount(0); // 当前页就是详解
  }
  await expect(page.locator('#related a[href$="architectures/linear-attention/"]')).toHaveCount(1);
  await page.goto('architectures/linear-attention/');
  await expect(page.locator('#related a[href$="architectures/mamba-ssm/"]')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText(TITLE);
});

test('the architectures module lists mamba-ssm fifth, with code', async ({ page }) => {
  await page.goto('architectures/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 5)).toEqual(['moe-basics', 'moe-load-balancing', 'moe-fine-grained-shared', 'linear-attention', 'mamba-ssm']);
  await expect(page.locator('article[data-topic="mamba-ssm"]')).toContainText('含手撕');
});
```

高亮的个数：`mask` 是 36 个格子和代码一行，共 37；`scan` 是读数一行、外框和代码一行，共 3；`zoh` 是读数一行和代码一行，共 2。外框不接鼠标，所以 `scan` 从读数那一行点亮。滑块用键盘的 Home、End 拖到两头（7a 的写法）。

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/mamba-ssm.spec.ts`
Expected：`55 page(s) built`；`14 failed`（页面还不存在）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 8: 写页面**

新建 `src/content/topics/architectures/mamba-ssm.mdx`：

````mdx
---
title: 状态空间模型与 Mamba：选择性扫描与 SSD
module: architectures
order: 5
summary: 状态空间模型（SSM）用一个固定大小的状态逐个 token 地读序列，离散化以后既能按时间递推，参数不随时间变时也能写成一个长卷积。Mamba 让步长和输入、输出投影随 token 变化，模型可以按内容决定记住、跳过还是清掉状态，代价是失去卷积形式，只能按时间扫描，论文为此写了硬件友好的扫描。Mamba-2 把状态矩阵限制成标量乘单位阵，递推就和一个带衰减 mask 的线性 attention 算的是同一个输出，可以用矩阵乘分块来算。固定大小的状态在复制和上下文召回上不如 attention，实际的大模型多和少量 attention 层混合
keyPoints:
  - 连续的 SSM 是 $h'(\tau) = A h(\tau) + B x(\tau)$、$y = C h$；Mamba（2312.00752）用 `ZOH` 离散化，$\bar A = \exp(\Delta A)$、$\bar B = (\Delta A)^{-1}(\exp(\Delta A) - I) \Delta B$，得到 $h_t = \bar A h_{t-1} + \bar B x_t$。$\Delta$、$A$、$B$、$C$ 不随时间变时（S4 这一类），整个模型等于一个长卷积，训练时可以并行
  - 选择性（2312.00752）：$\Delta$、$B$、$C$ 由当前 token 算出（$\Delta$ 过 softplus），$A$ 不随输入变。论文的解释是大的 $\Delta$ 清掉状态、只看当前输入，小的 $\Delta$ 保留状态、忽略当前输入。参数随时间变就不再是卷积，论文用 kernel fusion、并行扫描和反传时重算写了一个按时间扫的 kernel；每个通道的状态维度 $N = 16$
  - 结果（2312.00752）：摘要说推理吞吐是 Transformer 的 5 倍（正文说 4 到 5 倍，因为没有 KV cache，batch 可以开得大得多），`Mamba-3B` 超过同样大小的 Transformer、和两倍大小的 Transformer 相当
  - SSD（2405.21060）：$A$ 是标量乘单位阵时，输出可以写成 $y = (L \circ C B^\top)(\bar b \circ x)$，$L_{ij} = a_{j+1} \cdots a_i$ 是下三角的 1-semiseparable 矩阵，和带衰减 mask 的线性 attention 算的是同一个输出；按块算时块内用矩阵乘、块间传状态。论文说 SSD 层比 Mamba 的融合扫描快 2 到 8 倍，状态维度一般取 64 或 128 左右。2510.04944 把对偶推广到一般的对角 SSM，给出能写成 1-semiseparable masked attention 的充要条件，并说明 softmax attention 没有这样的对偶
  - 局限：2410.03810 说常数大小的 Mamba 可能难以完成复制，规模随长度成正比增长时可以，但那时就不再省开销；2406.07887 在 8B、最多 3.5T token 上比较，纯 Mamba、Mamba-2 在需要强复制或上下文学习的任务（5-shot MMLU、Phonebook）和长上下文推理上落后 Transformer，43% Mamba-2、7% attention、50% MLP 层的混合模型在 12 个任务上平均高 2.65 分。Mamba-3（2603.15569）改了离散化、用复数状态、加了 `MIMO`，1.5B 上下游平均比 Gated DeltaNet 高 0.6 个百分点，`MIMO` 再高 1.2
stats:
  - { value: "N = 16", label: "Mamba（2312.00752）每个通道的状态维度；Mamba-2 一般取 64 或 128 左右" }
  - { value: "2–8×", label: "Mamba-2（2405.21060）的 SSD 层比 Mamba 的融合扫描快的倍数（状态维度较大时，如 64）" }
  - { value: "+2.65", label: "2406.07887：8B、3.5T token 的 Mamba-2 混合模型（43% Mamba-2、7% attention、50% MLP 层）比同样设置的 Transformer 在 12 个任务上平均高的分数" }
questions:
  - id: mamba-selective
    type: 概念
    q: Mamba 的「选择性」指什么？为什么要让参数随输入变，代价是什么？
    a: |
      **之前的 SSM。** S4 这一类模型的 $\Delta$、$A$、$B$、$C$ 对所有 token 都一样（时不变）。离散化以后 $h_t = \bar A h_{t-1} + \bar B x_t$、$y_t = C h_t$，展开就是一个卷积：

      $$
      y_t = \sum_{k \ge 0} C \bar A^{k} \bar B \, x_{t-k}
      $$

      训练时先算出卷积核 $(C\bar B, C\bar A\bar B, C\bar A^2\bar B, \dots)$，整个序列一次卷完，可以并行；推理时按递推走，每一步的计算和显存都和长度无关。问题是动态是固定的：每个 token 都按同样的比例写进状态、按同样的比例衰减，模型没法按内容决定该记住什么、该丢掉什么。

      **选择性。** Mamba（2312.00752 §3.2）让 $\Delta$、$B$、$C$ 由当前 token 算出：$B$、$C$ 是当前 token 的表示乘上一个矩阵，$\Delta$ 是乘上一个矩阵、加上一个可学的偏置，再过 softplus（保证是正数）；$A$ 仍是参数，不随输入变。$\Delta$ 通过 $\bar A = \exp(\Delta A)$、$\bar B$ 同时管遗忘和写入。论文的解释（§3.5.2）：大的 $\Delta$ 清掉状态、只看当前输入，小的 $\Delta$ 保留状态、忽略当前输入。$A$ 只通过 $\Delta A$ 起作用，论文推测让 $A$ 也随输入变效果差不多，为了简单没有做。

      和门控 RNN 的联系（§3.5.1 定理 1）：状态维度 1、$A = -1$、$B = 1$、$\Delta = \operatorname{softplus}(z_t)$ 时，`ZOH` 给出 $\bar A = e^{-\Delta} = 1 - \sigma(z_t)$、$\bar B = 1 - e^{-\Delta} = \sigma(z_t)$，记 $g_t = \sigma(z_t)$，递推就是 $h_t = (1 - g_t) h_{t-1} + g_t x_t$。

      **代价。** 参数随时间变，就没有统一的卷积核了，论文说这「失去了和卷积的等价」，只能按时间扫。论文的做法：

      - **kernel fusion**：把 $\Delta$、$A$、$B$、$C$ 读进片上缓存，在那里离散化、递推，只把输出写回显存，不把 $T \times D \times N$ 的状态写出去；
      - **并行扫描**：递推 $h_t = \bar A_t h_{t-1} + \bar B_t x_t$ 是可结合的，可以用并行前缀扫描在 $O(\log T)$ 步里算完；
      - **重算**：中间状态不存，反传时重算。

      论文说这样融合后的扫描层和用了 FlashAttention 的 attention 层显存需求相同；摘要说推理吞吐是 Transformer 的 5 倍（§4.5 写的是 4 到 5 倍，原因是没有 KV cache，batch 可以开得大得多）。

      **追问：Mamba-2 改了什么？** 把 $A$ 从对角矩阵进一步限制成标量乘单位阵，每个 head 的状态矩阵只有一个数 $a_t$，head 的维度也从 1 增大到 64、128 这样。这样递推就能写成矩阵乘的形式（SSD），见本页「推导」一节。
  - id: mamba-ssd
    type: 计算
    q: 一个通道、状态维度 1、$B = C = 1$ 的 SSM，离散化以后 $a_2 = 0.8$、$a_3 = 0.25$，每个 token 的输入权重 $\bar b_t$ 都是 1，$h_0 = 0$。输入 $x = (1, 2, 4)$。（1）按递推算 $y$；（2）写出衰减 mask $L$，用 $y = L x$ 再算一遍；（3）如果所有 $a_t$ 都等于同一个数 $\gamma$，$L$ 是什么？
    a: |
      （1）递推 $h_t = a_t h_{t-1} + x_t$、$y_t = h_t$：

      - $h_1 = x_1 = 1$（$h_0 = 0$，$a_1$ 用不到）；
      - $h_2 = 0.8 \times 1 + 2 = 2.8$；
      - $h_3 = 0.25 \times 2.8 + 4 = 4.7$。

      $y = (1, 2.8, 4.7)$。

      （2）$L_{ij} = a_{j+1} \cdots a_i$（$j = i$ 时是 1，$j > i$ 时是 0）：$L_{21} = a_2 = 0.8$，$L_{32} = a_3 = 0.25$，$L_{31} = a_3 a_2 = 0.2$。

      $$
      L = \begin{pmatrix} 1 & 0 & 0 \\ 0.8 & 1 & 0 \\ 0.2 & 0.25 & 1 \end{pmatrix}
      $$

      $y = L x = (1,\ 0.8 + 2,\ 0.2 + 0.5 + 4) = (1, 2.8, 4.7)$，和递推一样。$L$ 的下三角部分（含对角线）里任何一个子块的秩都不超过 1（比如左下的 $2 \times 2$ 块 $\begin{pmatrix} 0.8 & 1 \\ 0.2 & 0.25 \end{pmatrix}$ 两行成比例），这就是「1-semiseparable」；状态维度为 $N$ 时，$L \circ C B^\top$ 的这种子块秩不超过 $N$。

      （3）$L_{ij} = \gamma^{\,i-j}$：就是带衰减的线性 attention（RetNet）的衰减 mask，见「线性 attention：从核化到 RNN 形式」那一页。$C_i$ 对应 query，$B_j$ 对应 key，$\bar b_j x_j$ 对应 value；不同的是这里每个 token 的衰减 $a_t$ 由输入算出。

      两种算法的代价：递推每步 $O(N)$，一共 $O(TN)$，但要串行 $T$ 步；矩阵形式要算 $T \times T$ 的矩阵，$O(T^2 N)$，但都是矩阵乘。SSD 按块折中，块内用矩阵形式、块间传状态，和线性 attention 的 chunkwise 形式一样。
  - id: mamba-compare
    type: 对比
    q: 对照本页「图示」一节，$A = -0.5$ 时把第 4 个 token 的 $\Delta$ 分别拖到 0、2、4：$a_4$、$\bar b_4$ 和 $L_{81}$ 各是多少，衰减 mask 里哪些格子变了？再把 $A$ 拖到 $-2.0$、第 4 个 token 的 $\Delta$ 拖到 4，又会怎样？
    a: |
      图里除第 4 个 token 以外 $\Delta$ 都是 0.5，$a_t = \exp(\Delta_t A)$，$\bar b_t = (a_t - 1)/A$：

      - $A = -0.5$，$\Delta_4 = 0$：$a_4 = 1.000$，$\bar b_4 = 0.000$，$L_{81} = 0.223$；
      - $A = -0.5$，$\Delta_4 = 2$（初始设置）：$a_4 = 0.368$，$\bar b_4 = 1.264$，$L_{81} = 0.082$；
      - $A = -0.5$，$\Delta_4 = 4$：$a_4 = 0.135$，$\bar b_4 = 1.729$，$L_{81} = 0.030$；
      - $A = -2$，$\Delta_4 = 4$：$a_4 = 0.000$，$\bar b_4 = 0.500$，$L_{81} = 0.000$。

      **哪些格子变了。** $L_{ij} = a_{j+1} \cdots a_i$ 里含 $a_4$ 的，只有 $j < 4 \le i$ 的格子，也就是框住的第 4 到 8 行、第 1 到 3 列，一共 15 格。其余格子（包括第 4 列：$L_{i4} = a_5 \cdots a_i$ 不含 $a_4$）都不变。

      - **$\Delta_4 = 0$：跳过。** $a_4 = 1$，框里的格子和没有第 4 个 token 时一样，状态原样穿过去；$\bar b_4 = 0$，第 4 个输入一点也没写进去。$L_{81} = e^{-0.5 \times 3} = 0.223$ 只来自其他 6 个 token 的衰减。
      - **$\Delta_4$ 变大：越来越多地忘掉前面、写入当前。** 框里的格子整体乘上 $a_4$，颜色变浅；$\bar b_4$ 变大，但不会超过 $1/|A|$（$\Delta \to \infty$ 时 $\bar b \to 1/|A|$，这里是 2）。
      - **$A = -2$、$\Delta_4 = 4$：清零。** $a_4 = e^{-8} \approx 0.0003$，框里的格子几乎全白，前 3 个 token 从状态里被清掉，第 4 个 token 以后的状态从头开始；$\bar b_4 = 0.500 = 1/|A|$。这就是论文说的「大的 $\Delta$ 清掉状态、只看当前输入，小的 $\Delta$ 保留状态、忽略当前输入」。

      **为什么不再是卷积。** 如果 8 个 token 的 $\Delta$ 都一样，$L_{ij}$ 只取决于 $i - j$（每条对角线上的格子一样深），模型就是一个卷积；第 4 个 token 的 $\Delta$ 一不一样，框里的格子就和同一条对角线上框外的格子不一样深了，卷积核不再存在。
  - id: mamba-limits
    type: 开放
    q: 和 Transformer 比，Mamba 这类固定大小状态的模型有什么局限？实际模型怎么处理？
    a: |
      **复制和召回。** 状态大小固定，前文的细节只能压缩着存。

      - 2410.03810 从理论上分析：常数大小的 Mamba 可能难以完成复制（论文给的充分条件要求打分随距离指数增长，很难满足），而规模随长度成正比增长的 Mamba 可以准确复制，但那时每一步的代价和 attention 一样，不再省开销。对动态规划问题，带 CoT 的 Mamba 总代价和 Transformer 相当；问题有局部性时才省。
      - 2406.07887 在同样的数据上训练 8B 的 Mamba、Mamba-2 和 Transformer（最多 3.5T token）：纯 SSM 在需要强复制或上下文学习的任务（如 5-shot MMLU、Phonebook）和长上下文推理上落后；训到 3.5T token 时 Mamba-2 的 MMLU 接近 Transformer。
      - 召回差的原因和线性 attention 一样：所有历史压在一个固定大小的状态里，见「线性 attention：从核化到 RNN 形式」那一页的 `linattn-recall`。

      **处理办法：**

      - **混合**：2406.07887 的混合模型在 56 层里放 24 层 Mamba-2、4 层 attention、28 层 MLP（43%、7%、50%），在 12 个任务上平均比 Transformer 高 2.65 分，论文预计生成时最多快 8 倍。用多少 attention、放在哪里，是混合架构要回答的问题。
      - **更大、更好用的状态**：Mamba-2 的 SSD 让状态维度可以从 16 增大到 64、128 左右而不明显变慢；Mamba-3（2603.15569）用 exponential-trapezoidal 离散化、复数状态（论文说等价于数据相关的 rotary embedding）和 `MIMO`，摘要说 1.5B 上下游平均比 Gated DeltaNet 高 0.6 个百分点，`MIMO` 版再高 1.2，共 1.8；正文说 `MIMO` 版状态维度 64 时困惑度和状态维度 128 的 Mamba-2 相当。
      - **改写入规则**：delta rule 按误差改写状态，而不是只叠加和衰减。

      **追问：Mamba 是怎么做召回的？** 2026 年的 2609.07681 从机制可解释性的角度分析联想召回，认为 Mamba 隐式地学了一组哈希函数，并找出了实现这一行为的电路；据此给出「召回 scaling law」，在给定词表大小和上下文里的事实数时，预测完美召回需要的嵌入维度和状态维度。

      **追问：比较 Mamba 和别的递推单元时要注意什么？** 2026 年的 2609.16183 在固定状态预算的合成多查询召回任务上拆解：短的因果卷积作用最大（在同样的训练下两类模型都是约 +0.5 的召回），所以拿不带卷积的单元和带卷积的 Mamba 比，测到的其实是缺了卷积；状态大小匹配时，Mamba-2 和不带卷积的 rank-1（delta rule）单元打平。
  - id: mamba-impl
    type: 手撕
    q: 用 PyTorch 写出 `ZOH` 离散化、Mamba 的选择性扫描（逐步递推）和 Mamba-2 的 SSD 矩阵形式，并说明怎样测试两者一致。
    a: |
      完整代码和测试见本页「手撕」一节。关键几行：

      ```python
      A_bar = torch.exp(delta[:, :, None] * A[None])                     # ZOH
      B_bar = (A_bar - 1) / A[None] * B[:, None, :]
      h = A_bar[t] * h + B_bar[t] * x[t][:, None]                        # 选择性扫描
      L = torch.exp(torch.where(i[:, None] >= i[None, :], seg[:, None] - seg[None, :], -torch.inf))
      y = (L * (C @ B.T)) @ (b_bar[:, None] * x)                         # SSD
      ```

      要点：

      - **形状**：扫描里 $A$ 是 $(D, N)$，每个通道一个对角 SSM；$\Delta$ 是 $(T, D)$，$B$、$C$ 是 $(T, N)$。SSD 是一个 head：$P$ 个通道共用 $\Delta_t$ 和一个标量 $a$。
      - **衰减 mask**：`seg` 是 $\Delta_t a$ 的前缀和，$L_{ij} = \exp(\text{seg}_i - \text{seg}_j)$。$j > i$ 的位置先换成 $-\infty$ 再取 exp：那里的差是正数，直接取 exp 会溢出成 inf，乘上 0 得 NaN。
      - **测试**：`ZOH` 等于 $\begin{pmatrix} \Delta A & \Delta B \\ 0 & 0 \end{pmatrix}$ 的矩阵指数的第一行；$\Delta = 0$ 时 $\bar A = 1$、$\bar B = 0$，$\Delta$ 很小时 $\bar B \approx \Delta B$；$A = a I$ 时扫描和 SSD 一致；参数不随时间变时扫描等于卷积；大的 $\Delta$ 让之前的输入不再影响之后的输出，$\Delta = 0$ 的 token 怎么改都不影响输出；长序列上 SSD 没有 NaN；改未来的 token 不影响过去的输出；本页图里的 0.368、1.264、0.082。
related: [linear-attention]
papers:
  - { title: "Mamba: Linear-Time Sequence Modeling with Selective State Spaces", arxiv: "2312.00752", year: 2023 }
  - { title: "Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality", arxiv: "2405.21060", year: 2024 }
  - { title: "An Empirical Study of Mamba-based Language Models", arxiv: "2406.07887", year: 2024 }
  - { title: "Exploring the Limitations of Mamba in COPY and CoT Reasoning", arxiv: "2410.03810", year: 2024 }
  - { title: "On Structured State-Space Duality", arxiv: "2510.04944", year: 2025 }
  - { title: "Mamba-3: Improved Sequence Modeling using State Space Principles", arxiv: "2603.15569", year: 2026 }
  - { title: "On the Recall Scaling Laws in Mamba: A Theoretical and Mechanistic Study via Hashing", arxiv: "2609.07681", year: 2026 }
  - { title: "Anatomy of Associative Recall in Fixed-State Recurrences: A Matched-State Decomposition, an Interference Wall, and a Curriculum That Breaks It", arxiv: "2609.16183", year: 2026 }
reviewed: false
updated: 2026-12-16
---
import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import SsmScanExplorer from '@/components/viz/SsmScanExplorer';

## 直觉

线性 attention（见「线性 attention：从核化到 RNN 形式」那一页）把前面的 token 压进一个固定大小的状态。状态空间模型从另一头出发：把序列看成一个动态系统的输入，状态按一个微分方程演化，离散化以后每读一个 token 更新一次状态。

参数不随时间变时，这个系统既能按时间递推（推理时每一步的计算和显存都和长度无关），也能写成一个长卷积（训练时并行）。Mamba 让步长 $\Delta$ 随 token 变：$\Delta$ 大，状态被清掉、只看当前 token；$\Delta$ 小，状态保留、当前 token 被跳过。模型能按内容决定记什么，代价是卷积形式没有了。Mamba-2 发现，状态矩阵是标量乘单位阵时，这个递推和带衰减 mask 的线性 attention 算的是同一个输出，于是又能用矩阵乘来训练。

<mark>Mamba 的选择性是让步长 $\Delta$ 和 $B$、$C$ 随输入变化，从而按内容决定记住、跳过还是清掉状态；Mamba-2 的 SSD 把这个递推写成带 1-semiseparable 衰减 mask 的矩阵乘，和带衰减的线性 attention 对偶。</mark>

## 图示

<SsmScanExplorer client:visible />

电脑上把鼠标移到格子或下面的读数上（手机上点一下），同一样东西和「手撕」里算它的一行一起高亮。把第 4 个 token 的 $\Delta$ 拖到 0：$a_4 = 1$、$\bar b_4 = 0$，框里的格子变深，第 4 个 token 被跳过。把 $A$ 拖到 $-2.0$、$\Delta$ 拖到 4：框里的格子几乎全白，前 3 个 token 被清掉。

## 推导

**离散化。** 连续的 SSM 是

$$
\begin{gathered}
h'(\tau) = A\,h(\tau) + B\,x(\tau) \\
y(\tau) = C\,h(\tau)
\end{gathered}
$$

假设输入在一步之内不变，从 $\tau$ 走到 $\tau + \Delta$ 的精确解给出 `ZOH`（2312.00752 式 4）：

$$
\begin{gathered}
\bar A = \exp(\Delta A) \\
\bar B = (\Delta A)^{-1} \big( \exp(\Delta A) - I \big) \Delta B
\end{gathered}
$$

于是 $h_t = \bar A_t h_{t-1} + \bar B_t x_t$、$y_t = C_t^\top h_t$。Mamba 的 $A$ 是对角的，每个状态维度单独算：$\bar a = e^{\Delta a}$，$\bar b = (e^{\Delta a} - 1)/a \cdot b$。$\Delta \to 0$ 时 $\bar a \to 1$、$\bar b \to 0$（跳过这个 token）；$\Delta a$ 很小时 $\bar b \approx \Delta b$（一阶近似）；$a < 0$、$\Delta \to \infty$ 时 $\bar a \to 0$、$\bar b \to -b/a$（清掉状态，只剩当前输入）。

**展开成矩阵。** 只看一个通道、$A = a I$（Mamba-2 的设定），记 $a_t = e^{\Delta_t a}$、$\bar b_t = (a_t - 1)/a$，递推展开以后第 $j$ 个输入在第 $i$ 个状态里衰减了 $a_{j+1} \cdots a_i$：

$$
y_i = \sum_{j \le i} L_{ij} \, (C_i^\top B_j) \, \bar b_j x_j
$$

其中 $L_{ij} = a_{j+1} \cdots a_i$（$j = i$ 时是 1）。写成矩阵就是 $y = (L \circ C B^\top)(\bar b \circ x)$。$L$ 是下三角的 1-semiseparable 矩阵：下三角部分（含对角线）里任何子块的秩都不超过 1。对照线性 attention 的并行形式 $O = (Q K^\top \odot D) V$：$C$ 对应 $Q$，$B$ 对应 $K$，$\bar b \circ x$ 对应 $V$，$L$ 对应衰减 mask $D$；所有 $a_t$ 都相等时 $L$ 就是 RetNet 的 $D_{ij} = \gamma^{\,i-j}$。Mamba-2（2405.21060）把这叫做结构化状态空间对偶（SSD）：同一个模型，递推是 $O(T N)$ 的串行算法，矩阵形式是 $O(T^2 N)$ 的矩阵乘。

**分块。** 实际按块算：$L \circ C B^\top$ 切成块长为 $Q$ 的方块，对角线上的块用矩阵形式（块内的 $Q \times Q$ 个对），对角线以下的块是低秩的，通过每块结尾的状态传过去，块间是一个短得多的递推。这和线性 attention 的 chunkwise 形式是同一个思路；论文说这样的 SSD 层比 Mamba 的融合扫描快 2 到 8 倍（状态维度较大时，如 64），状态维度可以取到 64、128 左右。

<Callout type="warn">
本页的代码按论文写的 `ZOH` 离散化，$\bar B = (\Delta A)^{-1}(\exp(\Delta A) - I)\Delta B$。Mamba-3（2603.15569 §3.1.1）指出，Mamba-1、Mamba-2 公开的实现其实用了额外的近似 $h_t \approx e^{\Delta_t A} h_{t-1} + \Delta_t B_t x_t$（论文叫 exponential-Euler），Mamba-3 换成更一般的 exponential-trapezoidal。2510.04944 证明对角 SSM 一般是 $N$ 个 1-semiseparable masked attention 之和，只有满足论文给出的充要条件时才等价于单个 1-semiseparable masked attention。
</Callout>

## 手撕

下面用 PyTorch 写 `ZOH` 离散化、选择性扫描和 SSD 矩阵形式，带衰减的线性 attention 见「线性 attention：从核化到 RNN 形式」那一页的 `linear_attention.py`。测试检查：`ZOH` 等于一步的矩阵指数；$\Delta = 0$ 时跳过、$\Delta$ 很小时 $\bar B \approx \Delta B$；本页图里的 0.368、1.264、0.082；$A = a I$ 时扫描和矩阵形式一致；参数不随时间变时扫描等于卷积；大的 $\Delta$ 清掉之前的输入，$\Delta = 0$ 的 token 不影响输出；长序列上矩阵形式没有 NaN；改未来的 token 不影响过去的输出。带琥珀色竖线的行和上面的图联动。

<AnnotatedCode src="architectures/selective_ssm.py" region="main" />
````

写法上的几点（Global Constraints 之外的）：
- 不把 Mamba 叫线性 attention：只说它和带衰减 mask 的线性 attention「算的是同一个输出」「对偶」。「线性」只指 token 混合的复杂度，所以「线性时不变」写「时不变」，「线性投影」写「乘上一个矩阵」，2609.07681 的 linear hash functions 写「一组哈希函数」。
- `ZOH`、`MIMO` 没有登记，正文里放进反引号；数学里的不算。
- [记忆] 的「$\bar B \approx \Delta B$ 是 Mamba 原文的简化写法」不对：原文只写了 ZOH（§2 式 4），一阶近似是 Mamba-3（2603.15569 §3.1.1）说的公开实现的做法，页面照这个写。
- 2410.03810 只说常数大小的 Mamba「可能难以」复制（定理 1 是充分条件），规模随长度成正比增长「可以」复制（定理 3 是充分性），不写成「不能」「必须」。
- Mamba 的 5 倍吞吐写明是摘要，正文 §4.5 是 4 到 5 倍；SSD 的 2 到 8 倍是 SSD 层对 Mamba 的融合扫描（状态维度较大时，如 64），不是整个模型；Mamba-3「状态减半」是 `MIMO` 版（64 对 Mamba-2 的 128）。
- 2026 年 6 月以后的两篇（2609.07681、2609.16183）只在 `mamba-limits` 的两条追问里。
- 公式在 390 宽时也不能横向滚动：连续 SSM 和 ZOH 两个公式用 `gathered` 写成两行，展开式里的 $L_{ij}$ 定义放到正文。

- [ ] **Step 9: 词表**

`src/data/glossary.ts`，在词表最后一条（7a 加的 `MoE`）后面：

原文：

```ts
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

改成：

```ts
    {
      term: 'SSM',
      full: 'State Space Model',
      zh: '状态空间模型',
      desc: '用一个固定大小的隐状态描述序列的动态系统：连续形式是 h′ = Ah + Bx、y = Ch，离散化以后逐个 token 递推；参数不随时间变时也能写成一个长卷积。Mamba 让步长和 B、C 随输入变化。',
      topic: 'mamba-ssm',
    },
    {
      term: 'SSD',
      full: 'Structured State Space Duality',
      zh: '结构化状态空间对偶',
      desc: 'Mamba-2 提出：状态矩阵是标量乘单位阵时，SSM 的递推和一个带 1-semiseparable 衰减 mask 的线性 attention 算的是同一个输出，可以分块用矩阵乘来算。',
      topic: 'mamba-ssm',
    },
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

`desc` 是纯文字（D49），不用 `$` 和反引号。

- [ ] **Step 10: linear-attention 的指向和 `related`**

`src/content/topics/architectures/linear-attention.mdx`，说明：

原文：

```mdx
related: []
```

改成：

```mdx
related: [mamba-ssm]
```

`src/content/topics/architectures/linear-attention.mdx`，「推导」一节「衰减」那一段的最后一句：

原文：

```mdx
当前 token 另有一个加成。
```

改成：

```mdx
当前 token 另有一个加成。每个 token 的衰减由输入算出、写成矩阵就是带衰减 mask 的并行形式，这一类和状态空间模型的关系见「状态空间模型与 Mamba：选择性扫描与 SSD」那一页。
```

- [ ] **Step 11: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/mamba-ssm.spec.ts tests/e2e/linear-attention.spec.ts`
Expected：`56 page(s) built`；`28 passed`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 12: README**

`README.md`，联动 key 清单，在 mlp-backprop 那一段前面（Task 2 加的 linear-attention 一段后面）：

原文：

```markdown
mlp-backprop 的计算图节点
```

改成：

```markdown
mamba-ssm 的 `mask`（可调图里衰减 mask 的 36 个格子和 `selective_ssm.py` 里 `ssd_matrix_form` 算 L 的一行）、`scan`（穿过第 4 个 token 的外框、读数里 L₈₁ 那一行和 `selective_scan` 里递推的一行）、`zoh`（读数里 a₄、b̄₄ 那一行和 `zoh_discretize` 里算 B̄ 的一行）；mlp-backprop 的计算图节点
```

`README.md`，「现有的解法」那一句，在 `coding/mlp_backprop.py` 前面（Task 2 加的 `architectures/linear_attention.py` 后面）：

原文：

```markdown
、`coding/mlp_backprop.py`（NumPy
```

改成：

```markdown
、`architectures/selective_ssm.py`（ZOH 离散化、Mamba 的选择性扫描和 Mamba-2 的 SSD 矩阵形式，PyTorch；测试检查 ZOH 等于一步的矩阵指数、扫描和矩阵形式一致、参数不随时间变时等于卷积。文件名不叫 `mamba_ssm.py`：那是 Mamba 官方的 pip 包名）、`coding/mlp_backprop.py`（NumPy
```

- [ ] **Step 13: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  79 passed (79)`、`Tests  558 passed (558)`（本任务不加单元测试）；pytest `360 passed`；`56 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`701 passed`、`11 skipped`（本页的 spec 14 个，`samples.spec.ts` 按页面数多 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 71、对比 43、计算 39、开放 48、手撕 36，共 237 题。

Run: `grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色" src/content/topics/architectures solutions/architectures | grep -v "/moe"`
Expected：没有输出。

Run: `grep -nwE "LBL|EP|SAE|GDN|HLA|dLLM|MDLM" src/content/topics/architectures/linear-attention.mdx src/content/topics/architectures/mamba-ssm.mdx | grep -v "{ title:"`
Expected：没有输出。

两页按 id 引用的论文都在 `papers` 里、`papers` 按 id 排好序，2026 年 6 月以后的 id 只出现在答案里（命令同 Task 2 Step 11，`f` 依次取两页）：

```bash
for f in src/content/topics/architectures/linear-attention.mdx src/content/topics/architectures/mamba-ssm.mdx; do
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
done
```

Expected：每页两行，`<文件名> [] [] True` 和 `[]`。

- [ ] **Step 14: 量公式**

`npm run build && npx astro preview --port 4399 --host 127.0.0.1`（另开一个终端），然后在仓库根目录就地运行：

```bash
for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs architectures/mamba-ssm/ architectures/linear-attention/; done
```

Expected：mamba-ssm 一行 `tables=[] displays=5 cut=0 minDisplaySlack=493`（这一页没有维度表）；linear-attention 和 Task 2 一样；390 的两行都是 `pageOverflow=0 scrollingDisplays=0`。演练时量到的每个公式的余量：推导里的三个 1280 上 559、493、558px，390 上 149、83、148px；答案里的两个 1280 上 576、560px，390 上 166、150px。演练时 ZOH 一行写的公式在 390 上是 $-61$px（横向滚动），所以改成了两行；不要再合回去。

- [ ] **Step 15: 人工看一遍**

预览还开着，打开 `http://127.0.0.1:4399/architectures/mamba-ssm/`。四种组合都看一遍（1280 亮、1280 暗、390 亮、390 暗）：
- 8 × 8 的格子，上面和左边是 1 到 8；对角线最深，往左下越来越浅；右上 28 格是虚线；第 4 到 8 行、第 1 到 3 列有一个 `--text` 色的外框。下面两行读数：`a₄ = exp(Δ₄·A) = 0.368，b̄₄ = 1.264`、`第 8 个状态里第 1 个输入还剩 L₈₁ = 0.082`，再下面一句说明和灰色的图注；两个滑块写 `−0.5` 和 `2.00`。
- 把第 4 个 token 的 Δ 拖到 0：框里的格子变深，说明变成「第 4 个 token 被跳过」；拖到 4、再把 A 拖到 −2.0：框里几乎全白，说明变成「状态从第 4 个 token 重新开始」。
- 鼠标移到一个格子上：36 个格子描边，「手撕」里 `L = torch.exp(…)` 一行高亮；移到第二行读数上：外框和 `h = A_bar[t] * h + …` 一行高亮；移到第一行读数上：`B_bar = …` 一行高亮。
- `mamba-compare` 的题干以「对照本页「图示」一节，」开头，下面有「↑ 回看图示对比」；推导一节的公式没有被截断，390 宽时也不横向滚动。
- 正文里的 SSM、SSD 有词表的弹出说明，弹出框里没有「详解」链接（当前页就是详解）。
- 模块页 `/architectures/` 有五张卡片，本页排第五，写「5 道面试题 · 含手撕」；linear-attention 的「相关知识点」有本页，推导一节有指向本页的一句。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出（没停掉就按查到的 PID 停：在 AI 编码助手的终端里，`astro preview` 会自己转到后台，`Ctrl+C` 停不掉）。

- [ ] **Step 16: 提交**

```bash
git add solutions/architectures/selective_ssm.py solutions/architectures/test_selective_ssm.py tests/e2e/mamba-ssm.spec.ts src/content/topics/architectures/mamba-ssm.mdx src/content/topics/architectures/linear-attention.mdx src/data/glossary.ts README.md
git commit -m "feat: mamba-ssm topic with ZOH discretization, the selective scan and the SSD matrix form in PyTorch, tests and E2E; register SSM and SSD; link it from linear-attention"
```

---

### Task 5: deltanet-family 的图（`DeltaRulePanel`）

**推荐模型：** standard（四种写入规则在同一个 4 × 3 的玩具上精确算出；没有滑块）

**Files:**
- Create: `src/lib/delta-toy.ts`、`src/components/viz/DeltaRulePanel.tsx`、`tests/unit/delta-toy.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `dnx__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`Board`；页面里放进 `Compare` / `ComparePanel`（Task 6）。
- Produces：
  - `src/lib/delta-toy.ts`：`DeltaKind = 'linear' | 'delta' | 'gated' | 'kda'`、`DN_KINDS`、`DK = 3`、`DV = 4`、`WRITES`、`GATE_SCALAR = 0.5`、`GATE_CHANNEL = [1, 1, 0.25]`、`KEY_LABELS`、`VALUE_LABELS`、`read(S, k)`、`deltaStep(S, k, v, beta)`、`step(kind, S, k, v, beta = 1, gate = 1)`（`gate` 对 gated 是一个数，对 kda 是每个 key 通道一个数）、`deltaState(kind)`、`combo(col)`、`readouts(kind)`（读 k₁、k₂、k₃ 的三个字符串）、`columnHl(kind, j)`；几何 `DN`、`cellX`、`cellY`、`GRID_W`、`GRID_H`。
  - `src/components/viz/DeltaRulePanel.tsx`：默认导出 `DeltaRulePanel({ kind })`，静态（不加 `client:` 指令）。状态 S 画成 4 行（value）× 3 列（key）的 `rect.dnx__cell`（带 `data-i`、`data-j`、`data-w`，`fill-opacity` 就是值），每一列包在 `g.dnx__col[data-j]` 里；7 个 `text.dnx__label`（上面 k₁、k₂、k₃，左边 v₁、v₂、v₃、v₁′）。读数 `p.dnx__row` 三行，`b[data-v="k1|k2|k3"]` 是读这个 key 得到什么。
  - 联动 key（列和对应的读数行带同一个 key）：`erase`（四个面板的 k₁）、`decay`（Gated DeltaNet 的 k₂、k₃）、`channel`（KDA 的 k₃）。Task 6 的 `deltanet_family.py` 用同样的 key。

玩具：key 是 3 维单位向量 $k_1, k_2, k_3$，value 是 4 维单位向量 $v_1, v_2, v_3, v_1'$；依次写 $k_1 \to v_1$、$k_2 \to v_2$、$k_3 \to v_3$，再写 $k_1 \to v_1'$，$\beta$ 都是 1。只有最后一步带门：Gated DeltaNet 先把整个状态乘上 0.5，KDA 的门按 key 通道是 1、1、0.25（乘在 S 的列上，$S\,\mathrm{Diag}(\alpha)$）。门的数是随手取的，状态按规则精确算出。四次写入以后：

| | 读 $k_1$ | 读 $k_2$ | 读 $k_3$ |
|---|---|---|---|
| 线性 attention | $v_1 + v_1'$ | $v_2$ | $v_3$ |
| DeltaNet | $v_1'$ | $v_2$ | $v_3$ |
| Gated DeltaNet | $v_1'$ | $0.5\,v_2$ | $0.5\,v_3$ |
| KDA | $v_1'$ | $v_2$ | $0.25\,v_3$ |

门作用在写入之前，所以新写的 $v_1'$ 不衰减（`the gate acts before the write` 一条测试）。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/delta-toy.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import DeltaRulePanel from '../../src/components/viz/DeltaRulePanel';
import { cellX, cellY, columnHl, combo, DK, DN, DN_KINDS, deltaState, deltaStep, DV, GRID_H, GRID_W, read, readouts, step } from '../../src/lib/delta-toy';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const close = (a: number[][], b: number[][]) => a.forEach((row, i) => row.forEach((x, j) => expect(x).toBeCloseTo(b[i][j], 12)));
const S0 = [
  [1, 2, 3],
  [4, 5, 6],
  [7, 8, 9],
  [1, 0, 1],
];
const v = [2, -1, 0, 3];
const k = [0.6, 0.8, 0];

describe('delta-toy data', () => {
  it('after the same four writes, the four rules leave these states', () => {
    expect(DN_KINDS.map(deltaState)).toEqual([
      [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 0, 0],
      ],
      [
        [0, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 0, 0],
      ],
      [
        [0, 0, 0],
        [0, 0.5, 0],
        [0, 0, 0.5],
        [1, 0, 0],
      ],
      [
        [0, 0, 0],
        [0, 1, 0],
        [0, 0, 0.25],
        [1, 0, 0],
      ],
    ]);
  });
  it('reading the three keys: linear attention keeps the old value under k₁, the delta rules keep only the new one', () => {
    expect(DN_KINDS.map(readouts)).toEqual([
      ['v₁ + v₁′', 'v₂', 'v₃'],
      ['v₁′', 'v₂', 'v₃'],
      ['v₁′', '0.5 v₂', '0.5 v₃'],
      ['v₁′', 'v₂', '0.25 v₃'],
    ]);
    expect(combo([0, 0, 0, 0])).toBe('0');
  });
  it('a delta step with a unit-norm key and β = 1 makes that key read exactly v; β = 0.5 moves the read halfway', () => {
    read(deltaStep(S0, k, v, 1), k).forEach((x, i) => expect(x).toBeCloseTo(v[i], 12));
    const old = read(S0, k);
    read(deltaStep(S0, k, v, 0.5), k).forEach((x, i) => expect(x).toBeCloseTo(old[i] + 0.5 * (v[i] - old[i]), 12));
    // 和 k 正交的方向不受影响
    const kp = [0.8, -0.6, 0];
    read(deltaStep(S0, k, v, 1), kp).forEach((x, i) => expect(x).toBeCloseTo(read(S0, kp)[i], 12));
  });
  it('reductions: gate 1 is DeltaNet, equal channel gates are Gated DeltaNet, β = 0 leaves only the decay', () => {
    close(step('gated', S0, k, v, 0.7, 1), step('delta', S0, k, v, 0.7));
    close(step('kda', S0, k, v, 0.7, [0.3, 0.3, 0.3]), step('gated', S0, k, v, 0.7, 0.3));
    close(step('delta', S0, k, v, 0), S0);
    close(step('gated', S0, k, v, 0, 0.3), S0.map((r) => r.map((x) => 0.3 * x)));
    close(step('kda', S0, k, v, 0, [1, 1, 0.25]), S0.map((r) => [r[0], r[1], 0.25 * r[2]]));
    close(step('linear', S0, k, v), S0.map((r, i) => r.map((x, j) => x + v[i] * k[j])));
  });
  it('the gate acts before the write: the new value under k₁ is not decayed', () => {
    for (const kind of ['gated', 'kda'] as const) expect(deltaState(kind).map((r) => r[0])).toEqual([0, 0, 0, 1]);
  });
  it('link keys: k₁ is erase everywhere, Gated DeltaNet decays k₂ and k₃, KDA only k₃', () => {
    expect(DN_KINDS.map((kind) => [0, 1, 2].map((j) => columnHl(kind, j)))).toEqual([
      ['erase', undefined, undefined],
      ['erase', undefined, undefined],
      ['erase', 'decay', 'decay'],
      ['erase', undefined, 'channel'],
    ]);
  });
  it('the grid and the labels fit in the board', () => {
    expect(GRID_W).toBe(52);
    expect(GRID_H).toBe(70);
    expect(cellX(DK - 1) + DN.CELL).toBe(DN.X0 + GRID_W);
    expect(DN.X0 + GRID_W).toBeLessThanOrEqual(DN.W - 4);
    expect(cellY(DV - 1) + DN.CELL).toBe(DN.Y0 + GRID_H);
    expect(DN.Y0 + GRID_H).toBeLessThanOrEqual(DN.H - 4);
    expect(DN.Y0).toBeGreaterThanOrEqual(14);
  });
});

describe('DeltaRulePanel', () => {
  it('linear: 12 cells, column k₁ holds both v₁ and v₁′', () => {
    const out = renderToStaticMarkup(<DeltaRulePanel kind="linear" />);
    expect(out).toContain('<div class="dnx" data-dnx="linear">');
    expect(count(out, /class="dnx__cell"/g)).toBe(12);
    expect(count(out, /class="dnx__label"/g)).toBe(7);
    expect(count(out, /data-w="1"/g)).toBe(4);
    expect(out).toContain('<g class="dnx__col" data-j="0" data-hl="erase">');
    expect(out).toContain('<g class="dnx__col" data-j="1">');
    expect(out).toContain(`<rect class="dnx__cell" data-i="0" data-j="0" data-w="1" x="${cellX(0)}" y="${cellY(0)}" width="${DN.CELL}" height="${DN.CELL}" fill-opacity="1"></rect>`);
    expect(out).toContain('<p class="dnx__row" data-hl="erase">读 k₁：<b data-v="k1">v₁ + v₁′</b></p>');
    expect(out).toContain('<p class="dnx__row">读 k₂：<b data-v="k2">v₂</b></p>');
    expect(out).not.toContain('<!-- -->');
  });
  it('delta: the old v₁ under k₁ is erased', () => {
    const out = renderToStaticMarkup(<DeltaRulePanel kind="delta" />);
    expect(count(out, /data-w="1"/g)).toBe(3);
    expect(out).toContain(`<rect class="dnx__cell" data-i="0" data-j="0" data-w="0" x="${cellX(0)}" y="${cellY(0)}" width="${DN.CELL}" height="${DN.CELL}" fill-opacity="0"></rect>`);
    expect(out).toContain('<b data-v="k1">v₁′</b>');
    expect(count(out, /data-hl=/g)).toBe(2);
    expect(out).not.toContain('<!-- -->');
  });
  it('gated: one scalar gate halves k₂ and k₃', () => {
    const out = renderToStaticMarkup(<DeltaRulePanel kind="gated" />);
    expect(count(out, /data-w="0.5"/g)).toBe(2);
    expect(out).toContain('<g class="dnx__col" data-j="1" data-hl="decay">');
    expect(out).toContain('<g class="dnx__col" data-j="2" data-hl="decay">');
    expect(out).toContain('<p class="dnx__row" data-hl="decay">读 k₃：<b data-v="k3">0.5 v₃</b></p>');
    expect(out).not.toContain('<!-- -->');
  });
  it('kda: the channel gate decays only k₃', () => {
    const out = renderToStaticMarkup(<DeltaRulePanel kind="kda" />);
    expect(count(out, /data-w="0.25"/g)).toBe(1);
    expect(out).toContain('<g class="dnx__col" data-j="1">');
    expect(out).toContain('<g class="dnx__col" data-j="2" data-hl="channel">');
    expect(out).toContain('<p class="dnx__row">读 k₂：<b data-v="k2">v₂</b></p>');
    expect(out).toContain('<p class="dnx__row" data-hl="channel">读 k₃：<b data-v="k3">0.25 v₃</b></p>');
    expect(out).not.toContain('<!-- -->');
  });
});
```

`reductions` 一条用的是非对角的 `S0` 和非单位方向的 `k`：玩具里写入前的 S 是对角的，门乘在行上还是列上结果一样，只有这一条分得出来。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/delta-toy.test.tsx`
Expected：`Test Files  1 failed (1)`，`Error: Cannot find module '../../src/components/viz/DeltaRulePanel'`。

- [ ] **Step 3: 数据和几何**

新建 `src/lib/delta-toy.ts`：

```ts
/**
 * deltanet-family「图示」：同一个「覆盖写」玩具，四种写入规则各留下什么状态。
 * key 是 3 维的单位向量 k₁、k₂、k₃，value 是 4 维的单位向量 v₁、v₂、v₃、v₁′；依次写 k₁→v₁、k₂→v₂、k₃→v₃，再写 k₁→v₁′，β 都是 1。
 * 状态 S 是 4 × 3（d_v × d_k，和「线性 attention」那一页一样），第 j 列就是读 k_j 得到的值 S k_j。
 * 只有最后一步带门：Gated DeltaNet 的标量门 α = 0.5，KDA 的通道门 α = (1, 1, 0.25)。
 * 和 solutions/architectures/deltanet_family.py 的四个单步函数一一对应。示意：门的数是随手取的，状态按规则精确算出。
 */

export type DeltaKind = 'linear' | 'delta' | 'gated' | 'kda';
export const DN_KINDS: readonly DeltaKind[] = ['linear', 'delta', 'gated', 'kda'];
export const DK = 3;
export const DV = 4;

/** 写入的顺序：key 的下标和 value 的下标（value 的第 4 个是 v₁′） */
export const WRITES: readonly { k: number; v: number }[] = [
  { k: 0, v: 0 },
  { k: 1, v: 1 },
  { k: 2, v: 2 },
  { k: 0, v: 3 },
];
export const GATE_SCALAR = 0.5;
export const GATE_CHANNEL: readonly number[] = [1, 1, 0.25];
export const KEY_LABELS = ['k₁', 'k₂', 'k₃'];
export const VALUE_LABELS = ['v₁', 'v₂', 'v₃', 'v₁′'];

export type Mat = number[][];
const zeros = (): Mat => Array.from({ length: DV }, () => Array<number>(DK).fill(0));
const unit = (n: number, i: number): number[] => Array.from({ length: n }, (_, j) => (j === i ? 1 : 0));

/** S k */
export function read(S: Mat, k: readonly number[]): number[] {
  return S.map((row) => row.reduce((s, x, j) => s + x * k[j], 0));
}

/** delta rule：S − β (S k − v) kᵀ */
export function deltaStep(S: Mat, k: readonly number[], v: readonly number[], beta: number): Mat {
  const err = read(S, k).map((x, i) => x - v[i]);
  return S.map((row, i) => row.map((x, j) => x - beta * err[i] * k[j]));
}

/**
 * 一步更新。linear 只往上加，不用 β 和门；delta 先擦后写；gated 先把整个状态乘上一个数 gate 再做 delta；
 * kda 的 gate 是每个 key 通道一个数，乘在状态的列上（S Diag(α)）。
 */
export function step(kind: DeltaKind, S: Mat, k: readonly number[], v: readonly number[], beta = 1, gate: number | readonly number[] = 1): Mat {
  if (kind === 'linear') return S.map((row, i) => row.map((x, j) => x + v[i] * k[j]));
  const g = (j: number): number => (typeof gate === 'number' ? gate : gate[j]);
  const decayed = kind === 'delta' ? S : S.map((row) => row.map((x, j) => x * g(j)));
  return deltaStep(decayed, k, v, beta);
}

/** 四次写入以后的状态：β 都是 1，只有最后一步带门 */
export function deltaState(kind: DeltaKind): Mat {
  let S = zeros();
  WRITES.forEach((w, t) => {
    const last = t === WRITES.length - 1;
    const gate = !last ? 1 : kind === 'kda' ? GATE_CHANNEL : GATE_SCALAR;
    S = step(kind, S, unit(DK, w.k), unit(DV, w.v), 1, gate);
  });
  return S;
}

/** 把一个 value 向量写成 v₁、v₂、v₃、v₁′ 的组合，系数是 1 时省掉 */
export function combo(col: readonly number[]): string {
  const terms = col.flatMap((c, i) => (Math.abs(c) < 1e-12 ? [] : [`${Math.abs(c - 1) < 1e-12 ? '' : `${Number(c.toFixed(3))} `}${VALUE_LABELS[i]}`]));
  return terms.length ? terms.join(' + ') : '0';
}

/** 读 k₁、k₂、k₃ 各得到什么 */
export function readouts(kind: DeltaKind): string[] {
  const S = deltaState(kind);
  return KEY_LABELS.map((_, j) => combo(read(S, unit(DK, j))));
}

/** 第 j 列（和读 k_j 那一行）的联动 key：第 1 列是被覆盖的 k₁；Gated DeltaNet 衰减了 k₂、k₃，KDA 只衰减了 k₃ */
export function columnHl(kind: DeltaKind, j: number): string | undefined {
  if (j === 0) return 'erase';
  if (kind === 'gated') return 'decay';
  if (kind === 'kda' && GATE_CHANNEL[j] < 1) return 'channel';
  return undefined;
}

/** 几何（SVG 坐标）：4 行 × 3 列的格子，左边是 value 的编号，上面是 key 的编号 */
export const DN = { W: 100, H: 90, X0: 34, Y0: 16, CELL: 16, GAP: 2 } as const;
const STEP = DN.CELL + DN.GAP;
export const cellX = (j: number): number => DN.X0 + j * STEP;
export const cellY = (i: number): number => DN.Y0 + i * STEP;
export const GRID_W = DK * STEP - DN.GAP;
export const GRID_H = DV * STEP - DN.GAP;
```

- [ ] **Step 4: 组件**

新建 `src/components/viz/DeltaRulePanel.tsx`：

```tsx
import { cellX, cellY, columnHl, DK, DN, deltaState, DV, KEY_LABELS, readouts, VALUE_LABELS, type DeltaKind } from '../../lib/delta-toy';
import { Board } from './primitives/Board';

interface Props {
  kind: DeltaKind;
}

const LABEL: Record<DeltaKind, string> = {
  linear: '线性 attention：第二次写 k₁ 时新值叠加在旧值上，读 k₁ 得到 v₁ + v₁′',
  delta: 'DeltaNet：先擦掉 k₁ 处的旧值再写，读 k₁ 只得到 v₁′，k₂、k₃ 不受影响',
  gated: 'Gated DeltaNet：最后一步先把整个状态乘上 0.5 再做 delta rule，k₁ 处是 v₁′，k₂、k₃ 各剩一半',
  kda: 'KDA：最后一步的门按 key 通道是 1、1、0.25，只有 k₃ 衰减成 0.25，k₁ 处是 v₁′',
};

/**
 * deltanet-family 页 Compare 面板（静态）：同一个覆盖写玩具之后的状态 S（4 行 value × 3 列 key），格子的深浅是值。
 * 下面三行是读 k₁、k₂、k₃ 各得到什么（就是 S 的三列）。
 * 联动 key：erase（第 1 列和读 k₁ 那一行 ↔ deltanet_family.py 里 delta rule 先擦后写的一行）、decay（Gated DeltaNet 衰减的两列和对应的两行读数 ↔ 标量门的一行）、
 * channel（KDA 衰减的第 3 列和读 k₃ 那一行 ↔ 通道门的一行）。
 */
export default function DeltaRulePanel({ kind }: Props) {
  const S = deltaState(kind);
  const r = readouts(kind);
  return (
    <div className="dnx" data-dnx={kind}>
      <Board width={DN.W} height={DN.H} label={LABEL[kind]} framed={false}>
        {KEY_LABELS.map((l, j) => (
          <text key={`k${j}`} className="dnx__label" x={cellX(j) + DN.CELL / 2} y={DN.Y0 - 4} textAnchor="middle">
            {l}
          </text>
        ))}
        {VALUE_LABELS.map((l, i) => (
          <text key={`v${i}`} className="dnx__label" x={DN.X0 - 4} y={cellY(i) + DN.CELL / 2} textAnchor="end" dominantBaseline="central">
            {l}
          </text>
        ))}
        {Array.from({ length: DK }, (_, j) => (
          <g key={j} className="dnx__col" data-j={j} data-hl={columnHl(kind, j)}>
            {Array.from({ length: DV }, (_, i) => (
              <rect key={i} className="dnx__cell" data-i={i} data-j={j} data-w={Number(S[i][j].toFixed(3))} x={cellX(j)} y={cellY(i)} width={DN.CELL} height={DN.CELL} fillOpacity={Number(S[i][j].toFixed(3))} />
            ))}
          </g>
        ))}
      </Board>
      <div className="dnx__read mono">
        {r.map((v, j) => (
          <p key={j} className="dnx__row" data-hl={columnHl(kind, j)}>
            {`读 ${KEY_LABELS[j]}：`}
            <b data-v={`k${j + 1}`}>{v}</b>
          </p>
        ))}
      </div>
    </div>
  );
}
```

格子里不写字（标签在格子外面）；文字都用模板字符串或单独的 `{'…'}` 写，静态输出里没有 `<!-- -->`（单元测试检查）。

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/delta-toy.test.tsx`
Expected：`Tests  11 passed (11)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- DeltaRulePanel（deltanet-family 的 Compare 面板：同一个覆盖写玩具，四种写入规则留下的状态 S） ---------- */
/* 格子的深浅（fill-opacity 属性）就是值，这里不能再写 fill-opacity，否则会盖过属性 */
.dnx .viz-svg { max-width: 150px; margin: 6px auto 8px; }
.dnx__cell { fill: var(--accent); stroke: var(--viz-muted); stroke-width: 0.5; stroke-opacity: 0.6; }
.viz-svg .dnx__label { font-size: 9px; fill: var(--text-2); }
.dnx__read { margin: 0; font-size: 0.78rem; line-height: 1.7; }
.dnx__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.dnx__read b { color: var(--accent); }
.dnx__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
```

四个面板是一条演变链（先擦后写 → 加标量门 → 门细到每个通道），Compare 的箭头照常显示，不加 `.cmp:has(.dnx)` 的覆盖。本计划不加新的文字和背景组合。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/delta-toy.test.tsx`，看到失败后恢复（先 `cp src/lib/delta-toy.ts .superpowers/sdd/7b-logs/delta-toy.ts.bak`，看完 `cp` 回来，再 `cmp` 确认一样）：
- delta rule 不擦旧值：`const err = read(S, k).map((x, i) => x - v[i]);` 改成 `const err = read(S, k).map((x, i) => 0 * x - v[i]);`：`6 failed`。
- 不乘 β：`x - beta * err[i] * k[j]` 改成 `x - err[i] * k[j]`：`2 failed`。
- 门放在写入之后：`step` 的最后两行改成 `const w = deltaStep(S, k, v, beta);` 和 `return kind === 'delta' ? w : w.map((row) => row.map((x, j) => x * g(j)));`：`4 failed`。
- KDA 的门乘在行上：`S.map((row) => row.map((x, j) => x * g(j)))` 改成 `S.map((row, i) => row.map((x) => x * g(Math.min(i, 2))))`：`1 failed`（`reductions`）。
- 每一步都带门：`const gate = !last ? 1 : kind` 改成 `const gate = kind`：`3 failed`。
- KDA 用标量门：`kind === 'kda' ? GATE_CHANNEL : GATE_SCALAR` 改成 `GATE_SCALAR`：`3 failed`。
- KDA 的三列都标成 `channel`：`if (kind === 'kda' && GATE_CHANNEL[j] < 1) return 'channel';` 改成 `if (kind === 'kda') return 'channel';`：`2 failed`。
- 线性 attention 只写一半：`x + v[i] * k[j]));` 改成 `x + v[i] * k[j] * 0.5));`：`4 failed`。

前四个错误在 Task 6 的 Python 一侧也各有测试抓住。

- [ ] **Step 8: README**

`README.md`，图组件清单，在 `MlpBackpropStepper` 那一条前面（Task 3 加的 `SsmScanExplorer` 那一条后面）：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `DeltaRulePanel`（deltanet-family 的 Compare 面板，静态）：`<DeltaRulePanel kind="linear|delta|gated|kda" />`，同一个覆盖写玩具（3 维单位 key、4 维单位 value，依次写 k₁→v₁、k₂→v₂、k₃→v₃，再写 k₁→v₁′，β 都是 1；只有最后一步带门，Gated DeltaNet 的标量门 0.5，KDA 的通道门 1、1、0.25）之后的状态 S，画成 4 行（value）× 3 列（key）的格子，深浅是值。下面三行读数是读 k₁、k₂、k₃ 各得到什么。联动 key：`erase`（k₁ 那一列和读 k₁ 那一行）、`decay`（Gated DeltaNet 衰减的 k₂、k₃）、`channel`（KDA 衰减的 k₃）。数据在 `src/lib/delta-toy.ts`，和 `solutions/architectures/deltanet_family.py` 的单步函数一一对应；读数的行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `dnx__` 一节。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  80 passed (80)`、`Tests  569 passed (569)`；pytest `360 passed`；`56 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`701 passed`、`11 skipped`（这个任务只加单元测试）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/delta-toy.ts src/components/viz/DeltaRulePanel.tsx tests/unit/delta-toy.test.tsx src/styles/viz.css README.md
git commit -m "feat: DeltaRulePanel for deltanet-family (one overwrite toy under linear attention, DeltaNet, Gated DeltaNet and KDA: what each key reads after k₁ is written twice)"
```

---

### Task 6: deltanet-family 知识点（四种单步更新和 DeltaNet chunkwise 形式的 PyTorch 解法 + 页面 + E2E）；登记 `TTT`，`KDA` 指过来；从 linear-attention、mamba-ssm 指过来

**推荐模型：** standard（内容照抄；改本计划 Task 2、Task 4 写的两页，和一个已审页面的 spec）

**Files:**
- Create: `solutions/architectures/deltanet_family.py`、`solutions/architectures/test_deltanet_family.py`、`tests/e2e/deltanet-family.spec.ts`、`src/content/topics/architectures/deltanet-family.mdx`
- Modify: `src/data/glossary.ts`（登记 `TTT`，`KDA` 加 `topic`）、`src/content/topics/architectures/linear-attention.mdx`、`src/content/topics/architectures/mamba-ssm.mdx`（`related` 和各一句指向）、`tests/e2e/hyper-connections-attnres.spec.ts`（`KDA` 的弹出框现在有详解链接）、`README.md`（联动 key、现有的解法）

**Interfaces:**
- Consumes：Task 5 的 `DeltaRulePanel`（静态）和它的联动 key `erase`、`decay`、`channel`；Task 2 的 `linear_attention.recurrent_form(q, k, v, gamma=1.0)`（测试里做对照）；Task 2、Task 4 的页面。
- Produces：
  - `linear_step(S, k, v)`、`delta_step(S, k, v, beta)`、`gated_delta_step(S, k, v, beta, alpha)`（`alpha` 是一个数）、`kda_step(S, k, v, beta, alpha)`（`alpha` 是 `(d_k,)`），`S` 是 `(d_v, d_k)`；`recurrent(step, q, k, v, *gates)` 返回 `(输出 (T, d_v), 最后的 S)`，`gates` 是每个 token 的 `beta`（和 `alpha`）；`chunkwise_delta(q, k, v, beta, chunk)` 返回同样的两项。
  - 页面 `architectures/deltanet-family`（标题「Delta rule 家族：DeltaNet、Gated DeltaNet 与 KDA」，order 6），题目 id：`delta-rule`（计算）、`delta-compare`（对比）、`delta-gates`（概念）、`delta-state`（概念）、`delta-ttt`（开放）、`delta-impl`（手撕）。
  - `@hl` 行：`erase`（`delta_step` 的 `return`）、`decay`（`gated_delta_step` 的 `return`）、`channel`（`kda_step` 的 `return`）。
  - 词表：`TTT`（`topic: 'deltanet-family'`）；`KDA` 加 `topic: 'deltanet-family'`。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/architectures/test_deltanet_family.py`：

```python
import pytest
import torch

from deltanet_family import chunkwise_delta, delta_step, gated_delta_step, kda_step, linear_step, recurrent
from linear_attention import recurrent_form


def f64(*x):
    return torch.tensor(x, dtype=torch.float64)


def unit(x):
    return x / x.norm(dim=-1, keepdim=True)


def make(T=10, dk=3, dv=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = unit(torch.randn(T, dk, generator=g, dtype=torch.float64))
    k = unit(torch.randn(T, dk, generator=g, dtype=torch.float64))
    v = torch.randn(T, dv, generator=g, dtype=torch.float64)
    beta = torch.rand(T, generator=g, dtype=torch.float64)
    alpha = torch.rand(T, dk, generator=g, dtype=torch.float64) * 0.5 + 0.5
    return q, k, v, beta, alpha


def state(dk=3, dv=4, seed=1):
    return torch.randn(dv, dk, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


K1 = unit(f64(1.0, 2.0, 2.0))
V1 = f64(1.0, -2.0, 0.5, 3.0)
EYE = torch.eye(3, dtype=torch.float64)


def test_delta_overwrites_a_unit_key_and_leaves_orthogonal_keys_alone():
    S = state()
    new = delta_step(S, K1, V1, 1.0)
    torch.testing.assert_close(new @ K1, V1)
    ortho = f64(2.0, -1.0, 0.0)  # 和 K1 正交
    torch.testing.assert_close(new @ ortho, S @ ortho)
    # β = 0.5：读出的值从旧值往 v 走一半
    torch.testing.assert_close(delta_step(S, K1, V1, 0.5) @ K1, S @ K1 + 0.5 * (V1 - S @ K1))


def test_delta_is_one_gradient_step_on_the_regression_loss():
    S = state().requires_grad_()
    loss = 0.5 * ((S @ K1 - V1) ** 2).sum()
    (grad,) = torch.autograd.grad(loss, S)
    torch.testing.assert_close(delta_step(S.detach(), K1, V1, 0.3), S.detach() - 0.3 * grad)


def test_the_closed_forms_and_the_transposed_kda_paper_form():
    S, beta, alpha = state(), 0.7, f64(0.9, 0.5, 0.2)
    house = EYE - beta * torch.outer(K1, K1)
    write = beta * torch.outer(V1, K1)
    torch.testing.assert_close(delta_step(S, K1, V1, beta), S @ house + write)
    torch.testing.assert_close(gated_delta_step(S, K1, V1, beta, 0.6), 0.6 * S @ house + write)
    torch.testing.assert_close(kda_step(S, K1, V1, beta, alpha), S @ torch.diag(alpha) @ house + write)
    # 2510.26692 的写法：状态是 d_k × d_v，S_t = (I − β k kᵀ) Diag(α) S_{t−1} + β k vᵀ
    paper = house @ torch.diag(alpha) @ S.T + beta * torch.outer(K1, V1)
    torch.testing.assert_close(kda_step(S, K1, V1, beta, alpha), paper.T)


def test_reductions():
    S, alpha = state(), f64(1.0, 1.0, 0.25)
    # 门为 1 时 Gated DeltaNet 就是 DeltaNet；通道门都相同时 KDA 就是 Gated DeltaNet
    torch.testing.assert_close(gated_delta_step(S, K1, V1, 0.7, 1.0), delta_step(S, K1, V1, 0.7))
    torch.testing.assert_close(kda_step(S, K1, V1, 0.7, f64(0.4, 0.4, 0.4)), gated_delta_step(S, K1, V1, 0.7, 0.4))
    # β = 0 时只剩衰减
    torch.testing.assert_close(delta_step(S, K1, V1, 0.0), S)
    torch.testing.assert_close(gated_delta_step(S, K1, V1, 0.0, 0.4), 0.4 * S)
    torch.testing.assert_close(kda_step(S, K1, V1, 0.0, alpha), S * alpha)
    # 门为 0：整个状态清空，只剩这一次写入
    torch.testing.assert_close(gated_delta_step(S, K1, V1, 0.7, 0.0), 0.7 * torch.outer(V1, K1))


def test_the_gate_acts_before_the_write():
    S = state()
    torch.testing.assert_close(gated_delta_step(S, K1, V1, 1.0, 0.5) @ K1, V1)
    torch.testing.assert_close(kda_step(S, K1, V1, 1.0, f64(0.3, 0.6, 0.9)) @ K1, V1)


def test_the_figure_toy():
    # 本页图里的玩具（src/lib/delta-toy.ts 也算了一遍）：依次写 k₁→v₁、k₂→v₂、k₃→v₃，再写 k₁→v₁′，β 都是 1；只有最后一步带门
    K, V = torch.eye(3, dtype=torch.float64), torch.eye(4, dtype=torch.float64)
    ch = f64(1.0, 1.0, 0.25)
    rules = {
        'linear': lambda S, k, v, last: linear_step(S, k, v),
        'delta': lambda S, k, v, last: delta_step(S, k, v, 1.0),
        'gated': lambda S, k, v, last: gated_delta_step(S, k, v, 1.0, 0.5 if last else 1.0),
        'kda': lambda S, k, v, last: kda_step(S, k, v, 1.0, ch if last else torch.ones(3, dtype=torch.float64)),
    }
    expected = {
        'linear': [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]],
        'delta': [[0, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]],
        'gated': [[0, 0, 0], [0, 0.5, 0], [0, 0, 0.5], [1, 0, 0]],
        'kda': [[0, 0, 0], [0, 1, 0], [0, 0, 0.25], [1, 0, 0]],
    }
    for name, step in rules.items():
        S = torch.zeros(4, 3, dtype=torch.float64)
        for t, (i, j) in enumerate([(0, 0), (1, 1), (2, 2), (0, 3)]):
            S = step(S, K[i], V[j], t == 3)
        assert torch.equal(S, torch.tensor(expected[name], dtype=torch.float64)), name


def test_the_worked_example():
    # delta-rule 一题：S = diag(2, 1)，k = (0.6, 0.8)，v = (1, 1)，β = 0.5
    S, k, v, u = torch.diag(f64(2.0, 1.0)), f64(0.6, 0.8), f64(1.0, 1.0), f64(0.8, -0.6)
    new = delta_step(S, k, v, 0.5)
    torch.testing.assert_close(new, f64(1.94, -0.08, 0.06, 1.08).reshape(2, 2))
    torch.testing.assert_close(new @ k, f64(1.1, 0.9))
    torch.testing.assert_close(new @ u, S @ u)
    torch.testing.assert_close(S @ u, f64(1.6, -0.6))
    torch.testing.assert_close(delta_step(S, k, v, 1.0) @ k, v)
    torch.testing.assert_close(linear_step(S, k, v) @ k, f64(2.2, 1.8))


def test_beta_two_reflects_and_unnormalized_keys_blow_up():
    S, zero = state(), torch.zeros(4, dtype=torch.float64)
    # β = 2：转移 I − 2 k kᵀ 是一个反射，沿 k 的特征值是 −1（2411.12537 把特征值的范围从 [0, 1] 扩到 [−1, 1]）
    torch.testing.assert_close(delta_step(S, K1, zero, 2.0) @ K1, -(S @ K1))
    # 不做 L2 归一化：‖k‖² = 3、β = 1 时沿 k 的特征值是 1 − 3 = −2，同一个 key 反复写 0，读出的值每步乘上 −2
    k3, x = torch.ones(3, dtype=torch.float64), S
    for _ in range(10):
        x = delta_step(x, k3, zero, 1.0)
    torch.testing.assert_close(x @ k3, 1024.0 * (S @ k3))


def test_the_linear_recurrence_matches_linear_attention():
    q, k, v, _, _ = make()
    out, S = recurrent(linear_step, q, k, v)
    torch.testing.assert_close(out, recurrent_form(q, k, v))
    torch.testing.assert_close(S, v.T @ k)


@pytest.mark.parametrize("chunk", [1, 3, 4, 10, 16])
def test_chunkwise_matches_the_recurrence(chunk):
    q, k, v, beta, _ = make(T=10)
    o_r, S_r = recurrent(delta_step, q, k, v, beta)
    o_c, S_c = chunkwise_delta(q, k, v, beta, chunk)
    assert o_c.shape == (10, 4)
    torch.testing.assert_close(o_c, o_r)
    torch.testing.assert_close(S_c, S_r)


def test_changing_future_tokens_does_not_change_past_outputs():
    q, k, v, beta, alpha = make()
    k2, v2 = k.clone(), v.clone()
    k2[6:] = unit(k2[6:] + 1.0)
    v2[6:] += 5.0
    for run in (lambda k, v: recurrent(kda_step, q, k, v, beta, alpha)[0], lambda k, v: chunkwise_delta(q, k, v, beta, 4)[0]):
        a, b = run(k, v), run(k2, v2)
        torch.testing.assert_close(a[:6], b[:6])
        assert not torch.allclose(a[6:], b[6:])
```

`test_the_figure_toy` 和 Task 5 的 `after the same four writes` 核对同样的四个矩阵；`test_the_worked_example` 核对 `delta-rule` 一题的数（$S' = \begin{pmatrix} 1.94 & -0.08 \\ 0.06 & 1.08 \end{pmatrix}$，读 $k$ 得 $(1.1, 0.9)$，读 $u$ 不变，线性 attention 读 $k$ 得 $(2.2, 1.8)$）。`test_beta_two_reflects_and_unnormalized_keys_blow_up` 里 $\|k\|^2 = 3$、$\beta = 1$，沿 $k$ 的特征值是 $-2$，写 10 次是 $(-2)^{10} = 1024$。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/architectures/test_deltanet_family.py`
Expected：`1 error`，收集时 `ModuleNotFoundError: No module named 'deltanet_family'`。

- [ ] **Step 3: 实现**

新建 `solutions/architectures/deltanet_family.py`：

```python
"""Delta rule 家族的单步更新和整段计算：线性 attention、DeltaNet、Gated DeltaNet、KDA，以及 DeltaNet 的 chunkwise 形式，PyTorch。
状态 S 的形状是 (d_v, d_k)，读出是 S q（和 linear_attention.py 一样）；q、k 是 (d_k,)，v 是 (d_v,)，一个 head。
q、k 要先做 L2 归一化（2406.06484 §3.3）；β ∈ (0, 1) 是写入强度；α 是衰减门：Gated DeltaNet 是一个数，KDA 是每个 key 通道一个数。"""
import torch


# @region:main
def linear_step(S, k, v):
    # @step:1 线性 attention：S_t = S_{t−1} + v_t k_tᵀ，只往上叠加；同一个 key 写两次，两次的 value 加在一起
    return S + torch.outer(v, k)


def delta_step(S, k, v, beta):
    # @step:2 delta rule：先读出 k 处的旧值 S k，再把误差 v − S k 乘上 β 写回去，S_t = S_{t−1}(I − β k kᵀ) + β v kᵀ
    # 💡 这就是损失 ½‖S k − v‖² 上学习率为 β 的一步梯度下降：梯度是 (S k − v) kᵀ
    return S - beta * torch.outer(S @ k - v, k)  # @hl:erase


def gated_delta_step(S, k, v, beta, alpha):
    # @step:3 Gated DeltaNet（2412.06464 式 10）：S_t = α_t S_{t−1}(I − β k kᵀ) + β v kᵀ，先把整个状态乘上一个数 α，再做 delta rule
    return delta_step(alpha * S, k, v, beta)  # @hl:decay


def kda_step(S, k, v, beta, alpha):
    # @step:4 KDA（2510.26692）：α 是 (d_k,)，每个 key 通道一个衰减率，S_t = S_{t−1} Diag(α_t)(I − β k kᵀ) + β v kᵀ
    # ⚠️ 门乘在 S 的列上（key 那一维）。论文的 S 是 d_k × d_v，写成 (I − β k kᵀ) Diag(α) S + β k vᵀ，是同一件事的转置
    return delta_step(S * alpha[None, :], k, v, beta)  # @hl:channel


def recurrent(step, q, k, v, *gates):
    # @step:5 整段按时间递推，o_t = S_t q_t；gates 是每个 token 的 β（和 α），比如 recurrent(kda_step, q, k, v, beta, alpha)
    S = q.new_zeros(v.shape[1], k.shape[1])
    out = []
    for t in range(q.shape[0]):
        S = step(S, k[t], v[t], *(g[t] for g in gates))
        out.append(S @ q[t])
    return torch.stack(out), S


def chunkwise_delta(q, k, v, beta, chunk):
    # @step:6 DeltaNet 的 chunkwise 形式（2406.06484 §3.2 的 WY 表示）：块里 r 步的连乘是 I − Σ w_i k_iᵀ，S_r = S_0 + Σ (u_i − S_0 w_i) k_iᵀ
    S = q.new_zeros(v.shape[1], k.shape[1])
    out = []
    for s in range(0, q.shape[0], chunk):
        qc, kc, vc, bc = q[s:s + chunk], k[s:s + chunk], v[s:s + chunk], beta[s:s + chunk]
        n = qc.shape[0]
        # w_r = β_r (k_r − Σ_{i<r} (k_iᵀ k_r) w_i) 叠成矩阵就是 (I + M) W = diag(β) K，M 是 diag(β) K Kᵀ 的严格下三角部分
        M = torch.tril(bc[:, None] * (kc @ kc.T), -1)
        ut = torch.linalg.solve_triangular(torch.eye(n, dtype=q.dtype) + M, torch.diag(bc), upper=False)
        W, U = ut @ kc, ut @ vc
        new = U - W @ S.T  # 每个 token 真正写进去的值 u_i − S_0 w_i
        # ⚠️ 块内的 tril 包含对角线：第 r 个 token 读的 S_r 已经写进了它自己
        out.append(qc @ S.T + torch.tril(qc @ kc.T) @ new)
        S = S + new.T @ kc
    return torch.cat(out), S
# @endregion
```

`chunkwise_delta` 只写不带门的 DeltaNet：Gated DeltaNet、KDA 的 chunkwise 算法还要把衰减乘进去，页面只用文字交代。下三角方程组用 `torch.linalg.solve_triangular`，不求逆。变量名 `M`、`W`、`U` 和页面「推导」一节的符号一致；页面上 $w_i$ 只指 `WY` 表示里的向量，所以 Gated DeltaNet-2 的两个门、`RWKV-7` 的递推、Titans 的遗忘都用文字写，不写符号。

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm run test:py -- solutions/architectures/test_deltanet_family.py`
Expected：`15 passed`。

Run: `npm run test:py`
Expected：`375 passed`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

先执行 `find solutions -name __pycache__ -prune -exec rm -rf {} +`。改之前 `cp solutions/architectures/deltanet_family.py .superpowers/sdd/7b-logs/deltanet_family.py.bak`。每次只做一处改动（原文在文件里恰好出现一次），跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/architectures/test_deltanet_family.py -o addopts=`，看完 `cp .superpowers/sdd/7b-logs/deltanet_family.py.bak solutions/architectures/deltanet_family.py` 改回去：
1. delta rule 不擦旧值：把 `torch.outer(S @ k - v, k)` 改成 `torch.outer(0 * (S @ k) - v, k)`。Expected：`12 failed, 3 passed`。
2. 不乘 β：把 `return S - beta * torch.outer` 改成 `return S - torch.outer`。Expected：`11 failed, 4 passed`。
3. 门放在写入之后：把 `return delta_step(alpha * S, k, v, beta)` 改成 `return alpha * delta_step(S, k, v, beta)`。Expected：`4 failed, 11 passed`（`test_the_closed_forms_and_the_transposed_kda_paper_form`、`test_reductions`、`test_the_gate_acts_before_the_write`、`test_the_figure_toy`）。
4. KDA 的门乘在行上：把 `S * alpha[None, :]` 改成 `S * alpha[:, None]`。Expected：`5 failed, 10 passed`（形状对不上，用到 `kda_step` 的五个都失败）。
5. 块内的 tril 不含对角线：把 `torch.tril(qc @ kc.T) @ new` 改成 `torch.tril(qc @ kc.T, -1) @ new`。Expected：`5 failed, 10 passed`（`test_chunkwise_matches_the_recurrence` 的五个块长）。
6. 方程组的矩阵含对角线：把 `M = torch.tril(bc[:, None] * (kc @ kc.T), -1)` 改成 `M = torch.tril(bc[:, None] * (kc @ kc.T))`。Expected：`5 failed, 10 passed`（同上）。
7. 块内不读前一块的状态：把 `out.append(qc @ S.T + torch.tril` 改成 `out.append(torch.tril`。Expected：`3 failed, 12 passed`（块长 3、4、1；块长 10、16 只有一块，前一块的状态是 0）。
8. 写进去的值没减掉旧值：把 `new = U - W @ S.T` 改成 `new = U`。Expected：`3 failed, 12 passed`（同上）。
9. β 乘在列上：把 `M = torch.tril(bc[:, None] * (kc @ kc.T), -1)` 改成 `M = torch.tril(bc[None, :] * (kc @ kc.T), -1)`。Expected：`4 failed, 11 passed`（块长 3、4、10、16；块长 1 时 $M = 0$）。

第 1 到 4 条和 Task 5 的 TS 一侧（不擦旧值、不乘 β、门放在写入之后、KDA 的门乘在行上）一一对应，两边都抓得住。

恢复后 `cmp .superpowers/sdd/7b-logs/deltanet_family.py.bak solutions/architectures/deltanet_family.py` 没有输出，再跑一次，`15 passed`。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/deltanet-family.spec.ts`：

```ts
import { expect, test, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'architectures/deltanet-family/';
const TITLE = '「Delta rule 家族：DeltaNet、Gated DeltaNet 与 KDA」那一页';
const CODE = 'figure.ac';
const NAMES = ['线性 attention', 'DeltaNet', 'Gated DeltaNet', 'KDA'];
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

test('after the same four writes the four rules leave four states: k₁ reads v₁ + v₁′ or v₁′, and the gates fade k₂ and k₃', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(NAMES);
  for (const [name, w, reads] of [
    ['线性 attention', ['1', '0', '0', '0', '1', '0', '0', '0', '1', '1', '0', '0'], ['v₁ + v₁′', 'v₂', 'v₃']],
    ['DeltaNet', ['0', '0', '0', '0', '1', '0', '0', '0', '1', '1', '0', '0'], ['v₁′', 'v₂', 'v₃']],
    ['Gated DeltaNet', ['0', '0', '0', '0', '0.5', '0', '0', '0', '0.5', '1', '0', '0'], ['v₁′', '0.5 v₂', '0.5 v₃']],
    ['KDA', ['0', '0', '0', '0', '1', '0', '0', '0', '0.25', '1', '0', '0'], ['v₁′', 'v₂', '0.25 v₃']],
  ] as const) {
    const p = panel(page, name);
    const cells = await p.locator('.dnx__cell').evaluateAll((els) =>
      els
        .map((el) => [Number(el.getAttribute('data-i')), Number(el.getAttribute('data-j')), el.getAttribute('data-w')] as const)
        .sort((a, b) => a[0] - b[0] || a[1] - b[1])
        .map((c) => c[2]),
    );
    expect(cells, name).toEqual(w);
    await expect(p.locator('.dnx__read b'), name).toHaveText(reads);
  }
  await expect(page.locator('figure.cmp thead th')).toHaveText(['规则', '同一个 key 再写一次', '衰减', '训练时的并行算法']);
  await expect(page.locator('figure.cmp tbody th')).toHaveText(NAMES);
});

test('pointing at the overwritten column, a scalar-gated column or the channel-gated column lights the same thing everywhere and its line of code', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  await point(panel(page, 'KDA').locator('.dnx__col[data-j="0"] .dnx__cell').first(), mobile);
  // 四个面板的第 1 列 + 四行读 k₁ + 表头和四个单元格 + 代码一行
  await expect(page.locator('.dnx__col[data-hl-on]')).toHaveCount(4);
  await expect(page.locator('.dnx__row[data-hl-on]')).toHaveCount(4);
  await expect(page.locator('figure.cmp [data-hl="erase"][data-hl-on]:is(th, td)')).toHaveCount(5);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('return S - beta * torch.outer(S @ k - v, k)');
  await expect(page.locator('[data-hl-on]')).toHaveCount(14);
  await point(panel(page, 'Gated DeltaNet').locator('.dnx__col[data-j="2"] .dnx__cell').first(), mobile);
  // Gated DeltaNet 的第 2、3 列 + 两行读数 + 表头和四个单元格 + 代码一行
  await expect(page.locator('.dnx__col[data-hl="decay"][data-hl-on]')).toHaveCount(2);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('return delta_step(alpha * S, k, v, beta)');
  await expect(page.locator('[data-hl-on]')).toHaveCount(10);
  await point(panel(page, 'KDA').locator('.dnx__col[data-j="2"] .dnx__cell').first(), mobile);
  // KDA 的第 3 列 + 读 k₃ 那一行 + 代码一行
  await expect(panel(page, 'KDA').locator('.dnx__row[data-hl-on] b')).toHaveText('0.25 v₃');
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('return delta_step(S * alpha[None, :], k, v, beta)');
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
});

test('each linked line of the code lights its columns, readouts and table column', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const code = page.locator(CODE);
  for (const [key, text, n] of [
    ['erase', 'return S - beta * torch.outer(S @ k - v, k)', 14],
    ['decay', 'return delta_step(alpha * S, k, v, beta)', 10],
    ['channel', 'return delta_step(S * alpha[None, :], k, v, beta)', 3],
  ] as const) {
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(text);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/architectures/deltanet_family.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def linear_step(S, k, v):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 6 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「线性 attention：从核化到 RNN 形式」那一页');
});

test('the cells keep the accent fill and the readouts the accent colour in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const accent = await tokenColor(page, '--accent');
  for (const name of NAMES) {
    expect(await panel(page, name).locator('.dnx__cell').first().evaluate((el) => getComputedStyle(el).fill), name).toBe(accent);
    expect(await panel(page, name).locator('[data-v="k1"]').evaluate((el) => getComputedStyle(el).color), name).toBe(accent);
  }
  // 深浅就是值：CSS 没有盖掉 fill-opacity 属性
  expect(await panel(page, 'KDA').locator('.dnx__cell[data-i="2"][data-j="2"]').evaluate((el) => getComputedStyle(el).fillOpacity)).toBe('0.25');
});

test('the panels sit in a row with three arrows on desktop and two by two on mobile, and the labels stay inside the board', async ({ page }, info) => {
  await page.goto(URL);
  const a = (await panel(page, '线性 attention').locator('.cmp__panel').boundingBox())!;
  const b = (await panel(page, 'DeltaNet').locator('.cmp__panel').boundingBox())!;
  const d = (await panel(page, 'KDA').locator('.cmp__panel').boundingBox())!;
  if (info.project.name === 'mobile') {
    expect(Math.abs(b.y - a.y)).toBeLessThan(1);
    expect(d.y).toBeGreaterThan(a.y + a.height - 1);
    await expect(page.locator('figure.cmp .cmp__arrow:visible')).toHaveCount(0);
  } else {
    expect(Math.abs(d.y - a.y)).toBeLessThan(1);
    await expect(page.locator('figure.cmp .cmp__arrow:visible')).toHaveCount(3);
  }
  expect(Math.abs(b.width - a.width)).toBeLessThan(1);
  await expectFiguresFit(page);
  // 左边的 v₁、v₂、v₃、v₁′ 右对齐在格子左边 4 个单位处，宽度不超过 X0 − 4 − 3
  const widths = await page.locator('.dnx__label[text-anchor="end"]').evaluateAll((els) => els.map((el) => (el as SVGTextContentElement).getComputedTextLength()));
  expect(widths).toHaveLength(16);
  for (const w of widths) expect(w).toBeLessThanOrEqual(34 - 4 - 3);
});

test('linear-attention and mamba-ssm point here, and the glossary sends TTT and KDA here', async ({ page }) => {
  await page.goto(URL);
  for (const id of ['#gl-ttt', '#gl-kda']) {
    await expect(page.locator(id), id).toHaveCount(1);
    await expect(page.locator(`${id} .gl-pop__link`), id).toHaveCount(0); // 当前页就是详解
  }
  for (const other of ['linear-attention', 'mamba-ssm']) {
    await expect(page.locator(`#related a[href$="architectures/${other}/"]`), other).toHaveCount(1);
    await page.goto(`architectures/${other}/`);
    await expect(page.locator('#related a[href$="architectures/deltanet-family/"]'), other).toHaveCount(1);
    await expect(page.locator('.article'), other).toContainText(TITLE);
    await page.goto(URL);
  }
});

test('the architectures module lists deltanet-family sixth, with code', async ({ page }) => {
  await page.goto('architectures/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 6)).toEqual(['moe-basics', 'moe-load-balancing', 'moe-fine-grained-shared', 'linear-attention', 'mamba-ssm', 'deltanet-family']);
  await expect(page.locator('article[data-topic="deltanet-family"]')).toContainText('含手撕');
});
```

高亮的个数：`erase` 是四个面板的第 1 列、四行读 k₁、维度表的表头和四个单元格、代码一行，共 14；`decay` 是 Gated DeltaNet 的两列、两行读数、维度表的表头和四个单元格、代码一行，共 10；`channel` 是 KDA 的一列、一行读数、代码一行，共 3（维度表没有 `channel` 列：一列只能有一个 key，「衰减」一列用 `decay`）。左边的行标右对齐在 $x = 30$，宽度不超过 $34 - 4 - 3 = 27$（D43 的同一种检查）。

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/deltanet-family.spec.ts`
Expected：`56 page(s) built`；`16 failed`（页面还不存在）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 8: 写页面**

新建 `src/content/topics/architectures/deltanet-family.mdx`：

````mdx
---
title: Delta rule 家族：DeltaNet、Gated DeltaNet 与 KDA
module: architectures
order: 6
summary: 线性 attention 只会往状态里叠加，同一个 key 写两次，新旧两个值会加在一起。delta rule 写之前先读出这个 key 处的旧值，只把误差写进去，相当于在「key → value」的回归损失上走一步梯度下降，因此能覆盖旧值。DeltaNet 把块内的连乘写成单位阵减一个低秩矩阵，可以按块并行训练；Gated DeltaNet 再加一个整体衰减的门，KDA 把门细到每个 key 通道。允许转移矩阵有负特征值以后，这类模型能做 parity 这样的状态追踪；把线性的状态换成在线训练的小网络，就是 TTT 和 Titans 这一类
keyPoints:
  - delta rule（2406.06484）：$S_t = S_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$，先读出 $k_t$ 处的旧值 $S_{t-1} k_t$，再把误差 $v_t - S_{t-1} k_t$ 乘上 $\beta_t$ 写回去；这个更新是损失 $\tfrac12 \|S k_t - v_t\|^2$ 上学习率为 $\beta_t$ 的一步梯度下降。$\|k_t\| = 1$、$\beta_t = 1$ 时旧值被精确换掉，和 $k_t$ 正交的方向不变。把 delta rule 引进线性 Transformer 的是 2102.11174
  - 训练（2406.06484）：转移矩阵 $I - \beta_t k_t k_t^\top$ 是广义 Householder 矩阵，块内的连乘用 `WY` 表示写成单位阵减一个低秩矩阵，于是块内是矩阵乘、块间只传状态。论文训的 1.3B 模型（100B token）在困惑度和零样本下游任务上超过 Mamba 和 `GLA`；和滑动窗口 attention 隔层交替、或者加两层 global attention 的混合模型超过了强的 Transformer 基线
  - 门：Gated DeltaNet（2412.06464）写入前把整个状态乘上 $\alpha_t \in (0, 1)$，每个 head 一个数；摘要说门负责快速擦除记忆、delta rule 负责定点更新，1.3B、100B FineWeb-Edu token 的主实验里超过 Mamba-2 和 DeltaNet。KDA（2510.26692）把门细到每个 key 通道一个数，$S_t = S_{t-1} \operatorname{Diag}(\alpha_t)(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$，chunkwise 算法用一种受约束的 `DPLR` 转移，论文说序列长度到 64k 时速度接近一般 `DPLR` 的 2 倍。Gated DeltaNet-2（2605.22791）把 $\beta_t$ 拆成通道级的擦除门和写入门，两个门都等于同一个标量 $\beta_t$ 时就是 KDA
  - 表达能力：$\|k\| = 1$、$\beta \in [0, 1]$ 时转移矩阵沿 $k$ 的特征值 $1 - \beta$ 不是负数。2411.12537 证明转移矩阵只有正特征值的有限精度线性 RNN 解不了 parity，把特征值的范围扩到 $[-1, 1]$（DeltaNet 是让 $\beta$ 取到 $[0, 2]$）以后，实验里 Mamba 和 DeltaNet 都能解；`RWKV-7`（2503.14456）用向量门和上下文学习率推广 delta rule，摘要说能做状态追踪、识别所有正则语言
  - 把状态换成网络：TTT（2407.04620）的隐状态本身是一个模型，每个 token 做一步自监督学习，为了并行用 mini-batch 梯度下降（$b = 16$）；Titans（2501.00663）的长期记忆是一个 MLP，用梯度当「惊讶度」，带动量和遗忘；2501.12352 把这些和线性 attention、DeltaNet 都看成测试时回归。2505.23884 用 2K 到 1M token 的大块更新，提高硬件利用率
stats:
  - { value: "1.3B / 100B", label: "DeltaNet（2406.06484）、Gated DeltaNet（2412.06464）和 Gated DeltaNet-2（2605.22791）主实验的模型参数和训练 token 数" }
  - { value: "≈2×", label: "KDA（2510.26692）受约束的对角加低秩转移比一般的对角加低秩转移快的倍数（序列长度到 64k）" }
  - { value: "16", label: "TTT（2407.04620）的 mini-batch 大小：一个 mini-batch 里所有 token 的梯度都在上一个 mini-batch 结束时的权重上算" }
questions:
  - id: delta-rule
    type: 计算
    q: （1）把状态 $S$（$d_v \times d_k$）看成把 key 映射到 value 的线性回归器，从损失 $\tfrac12 \|S k - v\|^2$ 推出 delta rule 的更新。（2）$S = \operatorname{diag}(2, 1)$，$k = (0.6, 0.8)$，$v = (1, 1)$，$\beta = 0.5$：算更新后的 $S'$，以及更新前后读 $k$ 和读 $u = (0.8, -0.6)$ 得到的值。（3）$\beta = 1$ 时读 $k$ 得到什么？换成线性 attention 的更新 $S + v k^\top$ 又是什么？
    a: |
      （1）梯度是 $\nabla_S \tfrac12 \|S k - v\|^2 = (S k - v) k^\top$。学习率 $\beta$ 走一步：

      $$
      S' = S - \beta (S k - v) k^\top
      $$

      也就是 $S' = S (I - \beta k k^\top) + \beta v k^\top$：先读出旧值 $S k$，再把误差 $v - S k$ 乘上 $\beta$、沿 $k$ 的方向写回去。

      （2）$S k = (1.2, 0.8)$，$S k - v = (0.2, -0.2)$，$(S k - v) k^\top = \begin{pmatrix} 0.12 & 0.16 \\ -0.12 & -0.16 \end{pmatrix}$，乘上 0.5 再减掉：

      $$
      S' = \begin{pmatrix} 1.94 & -0.08 \\ 0.06 & 1.08 \end{pmatrix}
      $$

      - 读 $k$：更新前 $(1.2, 0.8)$，更新后 $S' k = (1.1, 0.9)$，正好是 $S k + 0.5\,(v - S k)$，从旧值往 $v$ 走了一半。
      - 读 $u$：更新前后都是 $(1.6, -0.6)$。$S' u = S u - \beta (S k - v)(k^\top u)$，而 $k^\top u = 0$。

      （3）$\beta = 1$：$S' k = S k + (v - S k) = v = (1, 1)$，旧值被整个换掉。这要求 $\|k\| = 1$，一般是 $S' k = S k + \beta \|k\|^2 (v - S k)$。线性 attention：$(S + v k^\top) k = S k + v = (2.2, 1.8)$，旧值 $(1.2, 0.8)$ 还在，新值只是加了上去。

      线性 attention 的更新是内积损失 $-\langle S k, v \rangle$ 上学习率为 1 的一步：梯度 $-v k^\top$ 和 $S$ 无关，所以不管 $S$ 里存了什么都照样加。

      **追问：为什么要把 $k$ 归一化？** 转移矩阵 $I - \beta k k^\top$ 和 $k$ 正交的方向特征值是 1，沿 $k$ 的特征值是 $1 - \beta \|k\|^2$。$\beta \|k\|^2 > 2$ 时这个特征值的绝对值大于 1，同一个方向反复写，状态会越来越大。DeltaNet（2406.06484 §3.3）把 $q$、$k$ 做 L2 归一化，$\beta$ 过 sigmoid 落在 $(0, 1)$，特征值就在 $(0, 1)$ 里。
  - id: delta-compare
    type: 对比
    q: 对照本页「图示」一节，四个面板都依次写了 $k_1 \to v_1$、$k_2 \to v_2$、$k_3 \to v_3$，最后再写 $k_1 \to v_1'$。读 $k_1$、$k_2$、$k_3$ 各得到什么？哪些格子不一样，为什么？
    a: |
      图里 key 是两两正交的单位向量，$\beta = 1$；只有最后一次写入带门：Gated DeltaNet 的 $\alpha = 0.5$，KDA 的 $\alpha = (1, 1, 0.25)$。状态 $S$ 的第 $j$ 列就是读 $k_j$ 得到的值。

      - **线性 attention**：读 $k_1$ 得 $v_1 + v_1'$，读 $k_2$、$k_3$ 得 $v_2$、$v_3$。第 1 列有两个深格子：第二次写 $k_1$ 时 $v_1' k_1^\top$ 直接加上去，旧的 $v_1$ 还在。
      - **DeltaNet**：读 $k_1$ 只得 $v_1'$。写之前先读出旧值 $S k_1 = v_1$，写进去的是误差 $v_1' - v_1$，第 1 列 $v_1$ 那一格变成 0。$k_2$、$k_3$ 和 $k_1$ 正交，那两列不受影响。
      - **Gated DeltaNet**：读 $k_1$ 得 $v_1'$，读 $k_2$、$k_3$ 只剩 $0.5\,v_2$、$0.5\,v_3$。写之前整个状态先乘上 0.5，第 2、3 列一起变浅；第 1 列的旧值也乘上了 0.5，但随后被 delta rule 整个换掉，新写的 $v_1'$ 不衰减。
      - **KDA**：读 $k_1$ 得 $v_1'$，读 $k_2$ 还是 $v_2$，读 $k_3$ 只剩 $0.25\,v_3$。门按 key 通道是 1、1、0.25，只有第 3 列变浅。

      **差别在哪。** 线性 attention 和后三个的差别在第 1 列：只会叠加的状态擦不掉同一个 key 的旧值。DeltaNet 和两个带门的规则的差别在第 2、3 列：delta rule 只改 $k_1$ 的方向，别的 key 原样保留，要忘掉别的内容得靠门。标量门对所有 key 一样，通道门可以只忘掉某些 key 通道里的内容。
  - id: delta-gates
    type: 概念
    q: Gated DeltaNet 和 KDA 的门有什么不同？Gated DeltaNet-2 又改了什么？
    a: |
      **Gated DeltaNet（2412.06464）。** $S_t = \alpha_t S_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$，$\alpha_t \in (0, 1)$ 由当前 token 算出，每个 head 一个数（参数化沿用 Mamba-2）。摘要说两种机制互补：门负责快速擦除记忆，delta rule 负责定点更新。论文的解释是 $\alpha_t \to 0$ 时迅速清空记忆，$\alpha_t \to 1$ 时就是纯 delta rule，只改特定的内容、不影响别的信息。主实验是 1.3B 参数、100B FineWeb-Edu token，摘要说在语言建模、常识推理、上下文检索、长度外推和长上下文理解上都超过 Mamba-2 和 DeltaNet。

      **KDA（2510.26692）。** 把 $\alpha_t$ 换成 $d_k$ 维的向量，每个 key 通道一个衰减率：

      $$
      \begin{aligned}
      S_t &= S_{t-1} \operatorname{Diag}(\alpha_t)(I - \beta_t k_t k_t^\top) \\
      &\quad + \beta_t v_t k_t^\top
      \end{aligned}
      $$

      论文说这像 `GLA` 那样每个特征维度有自己的遗忘速率，可以更细地控制记忆衰减和位置感知。效率上，转移矩阵是对角加低秩（`DPLR`）的；一般的 `DPLR` 里低秩部分的两个向量是独立的，KDA 把它们都和 $k_t$ 绑在一起（论文 §6.2：$a_t = \beta_t k_t$，$b_t = k_t \odot \alpha_t$），省掉了两步额外的分块计算，论文说序列长度到 64k 时速度接近一般 `DPLR` 的 2 倍。

      **Gated DeltaNet-2（2605.22791）。** 在 KDA 里，一个 $\beta_t$ 同时决定擦掉多少旧值、写入多少新值。Gated DeltaNet-2 把 $\beta_t$ 拆成通道级的擦除门（$d_k$ 维）和写入门（$d_v$ 维），由各自的投影算出。两个门都等于同一个标量 $\beta_t$ 时就是 KDA，衰减也变成标量时就是 Gated DeltaNet。摘要说在 1.3B、100B FineWeb-Edu token 上，Gated DeltaNet-2 在语言建模、常识推理和检索上综合最好（对比 Mamba-2、Gated DeltaNet、KDA 和 Mamba-3），长上下文的 `RULER` 大海捞针上优势最明显。

      **追问：通道级的衰减为什么难做成矩阵乘？** 2026 年的 2612.08728 说：每个 head 一个门时（Gated DeltaNet），块内 attention 矩阵里 $q$、$k$ 的内积可以直接用 `GEMM` 算，衰减对所有通道都一样，单独乘上；KDA 每个 key 通道一个门，用 `GEMM` 就得先把衰减乘进输入，这一步可能溢出，现有实现只好把一部分逐元素算；`Kimi K3` 给每一步的衰减设了下界来规避。这篇论文的 `SDA` 让每 16 个 key 通道共用一个门，每组像 Gated DeltaNet 那样算、再求和。1.3B 模型在三个种子里训练 loss 都和 KDA 相差 0.1% 以内，35B 的混合模型（每个模型一个种子）训练 loss 和 WikiText 困惑度也接近；论文的 Blackwell kernel 在 8k 序列上前向加反向约快 3 倍（对比 Flash Linear Attention 库里 KDA 的参考 kernel）。

      **追问：KDA 已经用到多大规模？** 2026 年的 2607.24653（`Kimi K3`）是 2.8T 总参、104B 激活的 MoE，摘要说这个模型建在 KDA 和 Attention Residuals 之上（Attention Residuals 见「残差连接的扩展：HC / mHC / AttnRes」那一页）；摘要没有写 KDA 层和 full attention 层的配比。

      **追问：几种变体怎么选？** 2026 年的 2607.07953 用统一的递推记号比较 DeltaNet、Gated DeltaNet、KDA 和 Gated DeltaNet-2，实验以 350M 参数、15B token 为主：在这组设置里 KDA 配 Muon 的最终验证 loss 最低，纯 Gated DeltaNet 配 AdamW 的归一化训练吞吐最高，混合堆叠一般 loss 更好、吞吐更低。论文只测了训练吞吐和迭代时间，没有推理速度的基准。
  - id: delta-state
    type: 概念
    q: 转移矩阵的特征值为什么影响状态追踪？DeltaProduct 和 `RWKV-7` 各做了什么？
    a: |
      **转移矩阵。** delta rule 每一步把状态右乘 $I - \beta_t k_t k_t^\top$。$\|k_t\| = 1$ 时这个矩阵和 $k_t$ 正交的方向特征值是 1，沿 $k_t$ 的是 $1 - \beta_t$；$\beta_t \in (0, 1)$ 时特征值都在 $[0, 1]$ 里。Mamba 的对角转移 $\exp(\Delta A)$ 也在 $(0, 1)$ 里。

      **parity。** 状态追踪是跟着一串操作更新一个离散的状态，最简单的是 parity（数一串 0、1 里 1 的个数是奇是偶）：每读到一个 1，状态要翻一次号。2411.12537 证明，转移矩阵只有正特征值的有限精度线性 RNN 解不了 parity；实验里把 Mamba 和 DeltaNet 的特征值范围从 $[0, 1]$ 扩到 $[-1, 1]$（DeltaNet 是让 $\beta$ 取到 $[0, 2]$，$\beta = 2$ 时转移矩阵是一个反射，沿 $k$ 的特征值是 $-1$）以后，两者不但能解 parity，在状态追踪任务上也一致变好。论文还证明，转移矩阵是若干个「单位阵减外积」矩阵的乘积、每个的特征值都在 $[-1, 1]$ 里时，线性 RNN（多层）能学会任何正则语言。

      **DeltaProduct（2502.10297）。** 接着「一步 delta rule 是一步在线梯度下降」的看法，每个 token 走 $n_h$ 步，每步用自己的 key、value 和 $\beta$。转移矩阵变成 $n_h$ 个广义 Householder 矩阵的乘积，也就是对角加秩 $n_h$ 的矩阵；$n_h = 1$ 就是 DeltaNet。

      **`RWKV-7`（2503.14456）。** 摘要说它用向量门和上下文学习率推广了 delta rule，并放宽了值替换的规则；正文的递推仍是对角加秩一的转移，擦除用的 key 和写入用的 key 分开了。摘要说 `RWKV-7` 能做状态追踪、识别所有正则语言，同时训练仍可并行；在标准的复杂度猜想下 Transformer 限于 $\mathsf{TC}^0$，做不到这一点。2.9B 的模型在多语言任务上刷新了 3B 规模的最好成绩，英文下游任务和当时 3B 规模的最好成绩相当；这个模型是从 `RWKV-6` 的 checkpoint 接着训的，一共见过 5.6T token。论文的脚注说，因为实验里观察到训练不稳定，预训练的大模型只放开了一部分负特征值的范围。

      **追问：门和 $\beta$ 的取值范围还能怎样影响表达能力？** 2026 年的 2609.24797 说，已有工作要在一步递推里组合两个 delta rule 转移才能表示二维旋转；KDA 用一个 delta rule 变换加上通道门提供的第二个反射就能做到，前提是同时放开两种范围：门取到 $[-1, 1]$，$\beta$ 取到 $[0, 2]$（论文叫 Complex KDA）。转移仍是对角加秩一、非扩张的，状态追踪的表达能力达到 $\text{DeltaProduct}_2$，单层能追踪任何同构于 $\mathrm{SO}(3)$ 子群的有限群；语言建模上和 KDA 基线结果相近。
  - id: delta-ttt
    type: 开放
    q: 把线性的状态换成一个在线训练的小网络（TTT、Titans）会怎样？好处和难处各是什么？
    a: |
      **统一的看法。** 本页「推导」一节说明 delta rule 是回归损失上的一步梯度下降，状态 $S$ 是一个线性的回归器。2501.12352 把线性 attention、状态空间模型、在线学习器乃至 softmax attention 都看成「测试时回归」，区别在回归的权重、回归器的函数类和测试时的优化算法。把回归器从线性的 $S$ 换成一个小网络，就是 TTT 和 Titans 这一类。

      **TTT（2407.04620）。** 隐状态本身是一个模型，更新规则是一步自监督学习；因为在测试序列上也在训练，所以叫测试时训练层。`TTT-Linear` 的内层模型是线性的，`TTT-MLP` 是两层 MLP。论文在 125M 到 1.3B 参数上和 Transformer、Mamba 比较，摘要说和 Transformer 一样，`TTT-Linear`、`TTT-MLP` 看到更多 token 时困惑度能继续下降，Mamba 过了 16k 上下文就不行了；`TTT-MLP` 在显存读写上还有困难，但在长上下文上潜力更大。逐 token 的梯度下降没法并行，论文改用 mini-batch：一个 mini-batch 里所有 token 的梯度都在上一个 mini-batch 结束时的权重上算，实验都取 $b = 16$。论文的定理 1 说，内层模型是线性的、用 batch 梯度下降、学习率 1/2、初始为 0 时，TTT 的输出和线性 attention 一样。

      **Titans（2501.00663）。** 长期记忆是一个 MLP，在测试时学着记住历史。论文把损失对记忆的梯度当成「惊讶度」：梯度越大，说明这个输入和以前的差得越多。更新带动量（「过去的惊讶」加上「当前的惊讶」）；遗忘是把旧记忆乘上一个由输入算出、0 到 1 之间的系数，论文说这相当于权重衰减，和现代 RNN 的门控密切相关。记忆接到 attention 上有三种方式：当作上下文（`MAC`）、当作门（`MAG`）、当作一层（`MAL`）。摘要说能扩到超过 2M 的上下文，在大海捞针任务上比基线准。

      **难处：并行和硬件利用率。** 线性的状态可以精确地按块并行（本页「推导」一节）；内层是非线性网络时，后一个 token 的梯度依赖前一步更新后的权重，没法写成块内的矩阵乘。2505.23884 指出，很多 TTT 层刻意用很小的 mini-batch（比如每 16 或 64 个 token 更新一次快权重），FLOPs 利用率往往低于 5%；这篇论文反过来用很大的块（随任务从 2K 到 1M token）更新，硬件利用率提高了几个数量级，也让非线性状态可以做到模型参数的 40%。

      **好处。** 回归器的函数类更大，存「key → value」映射的方式不再限于一个矩阵；代价是每一步更贵、更难并行，效果也更依赖内层的学习率、初始化这些细节。

      **追问：TTT 的非线性记忆为什么难并行？** 2026 年的 2610.38255（`ParaTTT`，v2）说，非线性记忆比 Gated DeltaNet、Mamba-2 的线性记忆表达力更强，但 `TTT-MLP` 这类实现靠串行的逐块更新，比按块并行的线性递推慢好几倍，而且逐块执行只是近似逐 token 的在线递推。论文迭代地修正内层梯度轨迹的估计，每次修正是三遍按块并行的计算；精确的在线梯度下降是迭代的不动点，训练和 prefill 用有限次迭代近似，解码时做精确的逐 token 更新。摘要说 4K 上下文、两步修正时，算内层轨迹比 `TTT-MLP` 的逐块近似快 32 倍（误差相同），340M 的整个模型训练快 4.9 倍。

      **追问：内层学习器的哪些设计重要？** 2026 年的 2608.07110（`Modular TTT`）把内层学习器表示成一个有向无环图，逐个消融：较小的初始学习率、weight decay 和单层非线性有帮助，均方误差和内积两种损失差不多；更深的快权重网络和归一化往往有害，因为会产生过大的激活。最好的变体在 410M 和 1.45B、100B token 上，训练 loss 和基准表现与 Gated DeltaNet 相当。
  - id: delta-impl
    type: 手撕
    q: 用 PyTorch 写出线性 attention、DeltaNet、Gated DeltaNet 和 KDA 的单步更新，再写 DeltaNet 的 chunkwise 形式，并说明怎样测试。
    a: |
      完整代码和测试见本页「手撕」一节。关键几行：

      ```python
      S + torch.outer(v, k)                           # 线性 attention
      S - beta * torch.outer(S @ k - v, k)            # delta rule
      delta_step(alpha * S, k, v, beta)               # Gated DeltaNet：标量门
      delta_step(S * alpha[None, :], k, v, beta)      # KDA：门乘在 key 那一维
      M = torch.tril(bc[:, None] * (kc @ kc.T), -1)   # chunkwise：WY 的下三角方程组
      ```

      要点：

      - **形状**：$S$ 是 $(d_v, d_k)$，读出 $S q$。KDA 的 $\alpha$ 是 $(d_k,)$，乘在 $S$ 的列上；论文的 $S$ 是 $d_k \times d_v$，门写在左边，是同一件事的转置。
      - **门在写入之前**：先把状态乘上门，再做 delta rule，新写的值不衰减。
      - **chunkwise**：块里的 $W$、$U$ 满足 $(I + M) W = \operatorname{diag}(\beta) K$、$(I + M) U = \operatorname{diag}(\beta) V$，$M$ 是 $\operatorname{diag}(\beta) K K^\top$ 的严格下三角部分；块内的输出是 $Q S_0^\top + \operatorname{tril}(Q K^\top)(U - W S_0^\top)$，这里的 tril 包含对角线。
      - **测试**：单位 key、$\beta = 1$ 时精确覆盖，正交方向不变；delta rule 等于回归损失上的一步梯度下降（用自动求导核对）；闭式的 Householder 写法和 KDA 论文的转置写法；门为 1 时退化成 DeltaNet，通道门都相同时退化成 Gated DeltaNet，$\beta = 0$ 时只剩衰减；本页图里的四个状态；chunkwise 形式和逐步递推一致（块长不整除长度也行）；改未来的 token 不影响过去的输出。
related: [linear-attention, mamba-ssm]
papers:
  - { title: "Linear Transformers Are Secretly Fast Weight Programmers", arxiv: "2102.11174", year: 2021 }
  - { title: "Parallelizing Linear Transformers with the Delta Rule over Sequence Length", arxiv: "2406.06484", year: 2024 }
  - { title: "Learning to (Learn at Test Time): RNNs with Expressive Hidden States", arxiv: "2407.04620", year: 2024 }
  - { title: "Unlocking State-Tracking in Linear RNNs Through Negative Eigenvalues", arxiv: "2411.12537", year: 2024 }
  - { title: "Gated Delta Networks: Improving Mamba2 with Delta Rule", arxiv: "2412.06464", year: 2024 }
  - { title: "Titans: Learning to Memorize at Test Time", arxiv: "2501.00663", year: 2025 }
  - { title: "Test-time regression: a unifying framework for designing sequence models with associative memory", arxiv: "2501.12352", year: 2025 }
  - { title: "DeltaProduct: Improving State-Tracking in Linear RNNs via Householder Products", arxiv: "2502.10297", year: 2025 }
  - { title: "RWKV-7 \"Goose\" with Expressive Dynamic State Evolution", arxiv: "2503.14456", year: 2025 }
  - { title: "Test-Time Training Done Right", arxiv: "2505.23884", year: 2025 }
  - { title: "Kimi Linear: An Expressive, Efficient Attention Architecture", arxiv: "2510.26692", year: 2025 }
  - { title: "Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention", arxiv: "2605.22791", year: 2026 }
  - { title: "Linear Attention Architectures: Mechanisms, Trade-offs, and Cross-Layer Routing", arxiv: "2607.07953", year: 2026 }
  - { title: "Kimi K3: Open Frontier Intelligence", arxiv: "2607.24653", year: 2026 }
  - { title: "Modular TTT: Rethinking Test-Time Training as Composable Modules", arxiv: "2608.07110", year: 2026 }
  - { title: "Complex KDA: Understanding and Enhancing the Expressivity of Kimi Delta Attention", arxiv: "2609.24797", year: 2026 }
  - { title: "ParaTTT: Parallelizing Test-Time Training Layers with Deep Memories", arxiv: "2610.38255", year: 2026 }
  - { title: "Solar Delta Attention: Channel-Grouped Decay Gates for Chunkwise Delta-Rule Linear Attention", arxiv: "2612.08728", year: 2026 }
reviewed: false
updated: 2026-12-16
---
import Callout from '@/components/content/Callout.astro';
import Compare from '@/components/compare/Compare.astro';
import ComparePanel from '@/components/compare/ComparePanel.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import DeltaRulePanel from '@/components/viz/DeltaRulePanel';

## 直觉

线性 attention（见「线性 attention：从核化到 RNN 形式」那一页）的状态是 $S = \sum_j v_j k_j^\top$：每来一个 token 就往上加一个外积。用 key 去读时，得到所有写过的 value 按 key 的相似度加权的和；同一个 key 写两次，两次的 value 加在一起，旧的那个擦不掉。

delta rule 的想法是写之前先读一下：这个 key 现在存的是什么，只把差的那一部分写进去。key 是单位向量、写入强度 $\beta = 1$ 时，新值正好替换旧值，和这个 key 正交的方向不受影响，这就是 DeltaNet。Gated DeltaNet 在写之前先把整个状态乘上一个门 $\alpha_t$，一下子就能忘掉很多；KDA 把这个门细到每个 key 通道一个数。

<mark>delta rule 先读出 key 处的旧值、再按误差写入，相当于在「key → value」的回归损失上走一步梯度下降，所以能覆盖旧值；Gated DeltaNet 加一个整体衰减的门，KDA 把门细到每个 key 通道。</mark>

## 图示

<Compare
  label="同一串写入（k₁→v₁、k₂→v₂、k₃→v₃，再写 k₁→v₁′）之后，四种写入规则留下的状态 S"
  legend={[{ tone: 'accent', label: '状态 S 的一格，颜色越深值越大' }]}
  legendNote="每个面板是写完以后的 S：第 j 列就是读第 j 个 key 得到的值，行标的是这个值里 v₁、v₂、v₃、v₁′ 各占多少"
  corner="规则"
  columns={[
    { label: '同一个 key 再写一次', key: true, hl: 'erase' },
    { label: '衰减', hl: 'decay' },
    { label: '训练时的并行算法' },
  ]}
  rows={[
    { name: '线性 attention', cells: ['叠加：$v_1 + v_1\'$', '无', 'chunkwise'] },
    { name: 'DeltaNet', cells: ['覆盖：$v_1\'$', '无', 'chunkwise + `WY` 表示'] },
    { name: 'Gated DeltaNet', cells: ['覆盖：$v_1\'$', '每个 head 一个数', 'chunkwise + `WY` 表示'] },
    { name: 'KDA', cells: ['覆盖：$v_1\'$', '每个 key 通道一个数', 'chunkwise，受约束的 `DPLR`'] },
  ]}
>
  <ComparePanel name="线性 attention" note="只往上叠加">
    <DeltaRulePanel kind="linear" />
  </ComparePanel>
  <ComparePanel name="DeltaNet" note="读出旧值，写入误差" from="先擦后写">
    <DeltaRulePanel kind="delta" />
  </ComparePanel>
  <ComparePanel name="Gated DeltaNet" note="写入前整个状态乘上 0.5" from="加一个标量门">
    <DeltaRulePanel kind="gated" />
  </ComparePanel>
  <ComparePanel name="KDA" note="写入前按 key 通道乘上 1、1、0.25" from="门细到每个通道">
    <DeltaRulePanel kind="kda" />
  </ComparePanel>
  <Fragment slot="caption">

电脑上把鼠标移到格子或下面的读数上（手机上点一下），四个面板里同一样东西、表格里对应的一列和「手撕」里算它的一行一起高亮。

示意：key、value 都是单位向量，$\beta = 1$；只有最后一次写入带门，0.5 和 1、1、0.25 是随手取的。四个状态按各自的规则精确算出，本页「手撕」一节的测试核对同样的四个矩阵。

  </Fragment>
</Compare>

## 推导

**delta rule 是一步梯度下降。** 把状态 $S$ 看成一个把 key 映射到 value 的线性回归器。第 $t$ 个 token 给出一对 $(k_t, v_t)$，损失是 $\tfrac12 \|S k_t - v_t\|^2$，梯度是 $(S k_t - v_t) k_t^\top$。从 $S_{t-1}$ 出发、学习率为 $\beta_t$ 走一步：

$$
S_t = S_{t-1} - \beta_t (S_{t-1} k_t - v_t) k_t^\top
$$

整理一下就是 DeltaNet（2406.06484）的递推 $S_t = S_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$，读出 $o_t = S_t q_t$。线性 attention 对应的是内积损失 $-\langle S k_t, v_t \rangle$：梯度 $-v_t k_t^\top$ 和 $S$ 无关，一步下降得到 $S_t = S_{t-1} + v_t k_t^\top$，不管 $S_{t-1}$ 里已经存了什么都照样加。2102.11174 把这种按误差写入的规则引进了线性 Transformer。

**旧值换成新值。** $\|k_t\| = 1$ 时，读 $k_t$ 得到 $S_t k_t = S_{t-1} k_t + \beta_t (v_t - S_{t-1} k_t)$：$\beta_t = 1$ 时正好是 $v_t$。对和 $k_t$ 正交的 $u$，$S_t u = S_{t-1} u$，不受影响。转移矩阵 $I - \beta_t k_t k_t^\top$ 是广义 Householder 矩阵：和 $k_t$ 正交的方向特征值是 1，沿 $k_t$ 的特征值是 $1 - \beta_t \|k_t\|^2$。DeltaNet 把 $q$、$k$ 做 L2 归一化（2406.06484 §3.3），$\beta_t$ 过 sigmoid 落在 $(0, 1)$，这个特征值就在 $(0, 1)$ 里。

**按块并行。** 线性 attention 的 chunkwise 形式能用，是因为块内的写入只是相加。delta rule 每一步都右乘一个 $I - \beta_i k_i k_i^\top$，块里走了 $r$ 步以后是这些矩阵的连乘。2406.06484 用 Householder 矩阵连乘的 `WY` 表示把它写成单位阵减一个低秩矩阵：

$$
\prod_{i=1}^{r} (I - \beta_i k_i k_i^\top) = I - \sum_{i \le r} w_i k_i^\top
$$

连乘按 $i$ 从 1 到 $r$ 从左往右乘，其中 $w_r = \beta_r \big( k_r - \sum_{i < r} (k_i^\top k_r)\, w_i \big)$。从块首的状态 $S_0$ 出发，块里第 $r$ 步的状态是

$$
S_r = S_0 + \sum_{i \le r} (u_i - S_0 w_i)\, k_i^\top
$$

$u_i$ 的递推和 $w_i$ 一样，只是把 $k_r$ 换成 $v_r$。把 $w_i$、$u_i$ 叠成矩阵 $W$、$U$，递推就是下三角方程组 $(I + M) W = \operatorname{diag}(\beta) K$、$(I + M) U = \operatorname{diag}(\beta) V$，$M$ 是 $\operatorname{diag}(\beta) K K^\top$ 的严格下三角部分（论文附录叫 `UT` 变换）。于是块内全是矩阵乘，块间只传 $S_0$，训练时不用把每一步的 $d_v \times d_k$ 状态都存下来。

**门。** Gated DeltaNet（2412.06464 式 10）在写入前把整个状态乘上 $\alpha_t$：$S_t = \alpha_t S_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$。KDA（2510.26692）把 $\alpha_t$ 换成每个 key 通道一个数，状态的第 $j$ 列乘上 $\alpha_{t,j}$：

$$
S_t = S_{t-1} \operatorname{Diag}(\alpha_t)(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top
$$

门作用在写入之前，所以本页图里新写的 $v_1'$ 不衰减。KDA 的 chunkwise 算法把这个转移看成一种受约束的 `DPLR`（对角加低秩）矩阵（2510.26692 §6.2）。

<Callout type="warn">
几篇论文的状态是转置的：DeltaNet、Gated DeltaNet 和本页一样把 $S$ 写成 $d_v \times d_k$、读出 $S q$；Kimi Linear 和 Gated DeltaNet-2 写成 $d_k \times d_v$、读出 $S^\top q$，门写在左边，KDA 就是 $S_t = (I - \beta_t k_t k_t^\top) \operatorname{Diag}(\alpha_t) S_{t-1} + \beta_t k_t v_t^\top$。读论文时先看清状态的形状。本页的代码只写递推本身，没有短卷积、输出门和归一化。
</Callout>

## 手撕

下面用 PyTorch 写线性 attention、DeltaNet、Gated DeltaNet、KDA 的单步更新，按时间的递推，以及 DeltaNet 的 chunkwise 形式；线性 attention 的三种形式见「线性 attention：从核化到 RNN 形式」那一页的 `linear_attention.py`。测试检查：单位 key、$\beta = 1$ 时精确覆盖，正交方向不变；delta rule 等于回归损失上的一步梯度下降（用自动求导核对）；闭式的 Householder 写法和 KDA 论文的转置写法；门为 1 时退化成 DeltaNet，通道门都相同时退化成 Gated DeltaNet，$\beta = 0$ 时只剩衰减，门为 0 时只剩这一次写入；门在写入之前；本页图里的四个状态和 `delta-rule` 一题的数；$\beta = 2$ 时沿 $k$ 的特征值是 $-1$，key 不归一化时状态会发散；线性的递推和 `linear_attention.py` 一致；chunkwise 形式和逐步递推一致（块长不整除长度也行）；改未来的 token 不影响过去的输出。带琥珀色竖线的行和上面的图联动。

<AnnotatedCode src="architectures/deltanet_family.py" region="main" />
````

写法上的几点（Global Constraints 之外的）：
- 标题和 `summary` 是纯文字（D49），里面不能有 `RWKV`（没有登记的缩写，又不能放反引号）和 `WY`，所以标题不写 `RWKV-7`，`summary` 把 `WY` 表示写成「把块内的连乘写成单位阵减一个低秩矩阵」。`keyPoints` 不超过 5 条（schema 的上限；演练时写了 6 条，构建失败）。
- 状态按 DeltaNet、Gated DeltaNet 的写法是 $d_v \times d_k$、读出 $S q$，和 linear-attention 一页一致；Kimi Linear 和 Gated DeltaNet-2 论文是转置的，`Callout` 和 `kda_step` 的注释都交代。`Diag` 用 `\operatorname{Diag}`，和 linear-attention 一页的 `GLA` 一致。
- 「Mamba2」只在论文标题里，正文都写 Mamba-2。
- 2411.12537 对 DeltaNet 的扩展正文写的是 $2\phi(x)$，「$\beta$ 取到 $[0, 2]$」是等价的说法，页面写成「DeltaNet 是让 $\beta$ 取到 $[0, 2]$」。`RWKV-7` 的 2.9B 模型一共见过 5.6T token（从 `RWKV-6` 的 checkpoint 接着训），3.1T 是 World v3 语料的大小，不要写成训练量。Titans 的「惊讶度」照公式写成损失对记忆的梯度。2607.07953 只有「把下层的误差转给上层」那一种跨层路由没有提升，`CLVR` 有小幅提升，页面不提跨层路由。
- 2026 年 6 月以后的六篇（2607.07953、2607.24653、2608.07110、2609.24797、2610.38255、2612.08728）只在 `delta-gates`、`delta-state`、`delta-ttt` 的追问里；`Kimi K3` 也只在追问里。
- 面板的说明一行最多约 10 个汉字（1280 宽时），「先读出旧值，按误差写入」会把「入」挤到第二行，所以写「读出旧值，写入误差」。
- 公式：`WY` 的连乘用 $\prod$ 写（演练时写成两个括号相乘，390 宽时多出 28px，横向滚动）；`delta-gates` 答案里 KDA 的递推用 `aligned` 写成两行（写成一行时 390 宽只剩 3.6px）。

- [ ] **Step 9: 词表**

`src/data/glossary.ts`，`KDA` 那一条：

原文：

```ts
      desc: 'Kimi Linear 提出的线性注意力，在 Gated DeltaNet 的基础上用了更细粒度的门控；Kimi Linear 把 KDA 层和 MLA 层按 3:1 交替。',
```

改成：

```ts
      desc: 'Kimi Linear 提出的线性注意力，在 Gated DeltaNet 的基础上用了更细粒度的门控；Kimi Linear 把 KDA 层和 MLA 层按 3:1 交替。',
      topic: 'deltanet-family',
```

`src/data/glossary.ts`，在词表最后一条（Task 4 加的 `SSD`）后面：

原文：

```ts
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

改成：

```ts
    {
      term: 'TTT',
      full: 'Test-Time Training',
      zh: '测试时训练',
      desc: '把序列层的隐状态换成一个小模型（比如线性模型或两层 MLP），每读到一个 token 就用自监督损失对它做一步梯度下降，所以在测试时也在训练。',
      topic: 'deltanet-family',
    },
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

- [ ] **Step 10: linear-attention、mamba-ssm 的指向和 `related`**

`src/content/topics/architectures/linear-attention.mdx`：

原文：

```mdx
related: [mamba-ssm]
```

改成：

```mdx
related: [mamba-ssm, deltanet-family]
```

`src/content/topics/architectures/linear-attention.mdx`，`linattn-recall` 的补救办法：

原文：

```mdx
      - **改写入规则**：线性 attention 只会叠加；先读出旧值、按误差改写的 delta rule 可以覆盖同一个 key 的旧值。
```

改成：

```mdx
      - **改写入规则**：线性 attention 只会叠加；先读出旧值、按误差改写的 delta rule 可以覆盖同一个 key 的旧值，见「Delta rule 家族：DeltaNet、Gated DeltaNet 与 KDA」那一页。
```

`src/content/topics/architectures/mamba-ssm.mdx`：

原文：

```mdx
related: [linear-attention]
```

改成：

```mdx
related: [linear-attention, deltanet-family]
```

`src/content/topics/architectures/mamba-ssm.mdx`，`mamba-limits` 的处理办法：

原文：

```mdx
      - **改写入规则**：delta rule 按误差改写状态，而不是只叠加和衰减。
```

改成：

```mdx
      - **改写入规则**：delta rule 按误差改写状态，而不是只叠加和衰减，见「Delta rule 家族：DeltaNet、Gated DeltaNet 与 KDA」那一页。
```

- [ ] **Step 11: hyper-connections-attnres 的 spec**

`KDA` 有了 `topic`，残差连接那一页（已审）上 `KDA` 的弹出框会出现「详解」链接，原来的断言要改。页面本身不改。

`tests/e2e/hyper-connections-attnres.spec.ts`：

原文：

```ts
test('HC and MSAR are explained on this page, KDA has no page of its own, LN points to the norm placement page', async ({ page }) => {
  await page.goto(URL);
  for (const id of ['#gl-hc', '#gl-msar', '#gl-kda']) {
    await expect(page.locator(id)).toHaveCount(1);
    await expect(page.locator(`${id} .gl-pop__link`)).toHaveCount(0);
  }
```

改成：

```ts
test('HC and MSAR are explained on this page, KDA points to the deltanet-family page, LN points to the norm placement page', async ({ page }) => {
  await page.goto(URL);
  for (const id of ['#gl-hc', '#gl-msar']) {
    await expect(page.locator(id)).toHaveCount(1);
    await expect(page.locator(`${id} .gl-pop__link`)).toHaveCount(0);
  }
  await expect(page.locator('#gl-kda')).toHaveCount(1);
  await expect(page.locator('#gl-kda .gl-pop__link')).toHaveAttribute('href', /\/architectures\/deltanet-family\/$/);
```

- [ ] **Step 12: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/deltanet-family.spec.ts tests/e2e/hyper-connections-attnres.spec.ts`
Expected：`57 page(s) built`；`24 passed`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: README**

`README.md`，联动 key 清单，在 mlp-backprop 那一段前面（Task 4 加的 mamba-ssm 一段后面）：

原文：

```markdown
mlp-backprop 的计算图节点
```

改成：

```markdown
deltanet-family 的 `erase`（四个面板 k₁ 那一列、读 k₁ 那一行读数、维度表「同一个 key 再写一次」一列和 `deltanet_family.py` 里 `delta_step` 的一行）、`decay`（Gated DeltaNet 面板衰减的两列和对应的读数、维度表「衰减」一列和 `gated_delta_step` 的一行）、`channel`（KDA 面板衰减的一列和读 k₃ 那一行读数、`kda_step` 的一行）；mlp-backprop 的计算图节点
```

`README.md`，「现有的解法」那一句，在 `coding/mlp_backprop.py` 前面（Task 4 加的 `architectures/selective_ssm.py` 后面）：

原文：

```markdown
、`coding/mlp_backprop.py`（NumPy
```

改成：

```markdown
、`architectures/deltanet_family.py`（线性 attention、DeltaNet、Gated DeltaNet、KDA 的单步更新，按时间的递推，DeltaNet 用 WY 表示的 chunkwise 形式，PyTorch；测试用自动求导核对 delta rule 是一步梯度下降，检查几种退化关系、chunkwise 形式和递推一致，并从 `linear_attention` 导入 `recurrent_form` 做对照）、`coding/mlp_backprop.py`（NumPy
```

- [ ] **Step 14: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  80 passed (80)`、`Tests  569 passed (569)`（本任务不加单元测试）；pytest `375 passed`；`57 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`719 passed`、`11 skipped`（本页的 spec 16 个，`samples.spec.ts` 按页面数多 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 73、对比 44、计算 40、开放 49、手撕 37，共 243 题。

Run: `grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色" src/content/topics/architectures solutions/architectures | grep -v "/moe"`
Expected：没有输出。

Run: `grep -nwE "LBL|EP|SAE|GDN|HLA|dLLM|MDLM" src/content/topics/architectures/deltanet-family.mdx src/content/topics/architectures/linear-attention.mdx src/content/topics/architectures/mamba-ssm.mdx | grep -v "{ title:"`
Expected：没有输出。

三页按 id 引用的论文都在 `papers` 里、`papers` 按 id 排好序，2026 年 6 月以后的 id 只出现在答案里（命令同 Task 2 Step 11，`f` 依次取三页）：

```bash
for f in src/content/topics/architectures/deltanet-family.mdx src/content/topics/architectures/linear-attention.mdx src/content/topics/architectures/mamba-ssm.mdx; do
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
done
```

Expected：每页两行，`<文件名> [] [] True` 和 `[]`。答案里 2026 年 6 月以后的 id 都在以「**追问」开头的段落里（人工看一遍 `delta-gates`、`delta-state`、`delta-ttt`）。

- [ ] **Step 15: 量维度表和公式**

`npm run build && npx astro preview --port 4399 --host 127.0.0.1`（另开一个终端），然后在仓库根目录就地运行：

```bash
for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs architectures/deltanet-family/; done
```

Expected：1280 一行 `tables=[{"cw":760,"nat":606,"slack":154}] displays=7 cut=0 minDisplaySlack=423`；390 一行 `pageOverflow=0 scrollingDisplays=0`（390 宽时维度表在自己的框里横向滚动，整页不溢出）。演练时量到的每个公式的余量：推导里的四个 1280 上 514、500、524、423px，390 上 104、90、114、13px；答案里的三个 1280 上 555、565、487px，390 上 145、155、77px。

- [ ] **Step 16: 人工看一遍**

预览还开着，打开 `http://127.0.0.1:4399/architectures/deltanet-family/`。四种组合都看一遍（1280 亮、1280 暗、390 亮、390 暗）：
- 1280 宽时四个面板排成一行，中间三个箭头写「先擦后写」「加一个标量门」「门细到每个通道」；390 宽时两行两列，没有箭头。
- 每个面板 4 行 × 3 列的格子，上面是 k₁、k₂、k₃，左边是 v₁、v₂、v₃、v₁′。线性 attention 的第 1 列有两个深格子（v₁ 和 v₁′）；DeltaNet 第 1 列只有 v₁′；Gated DeltaNet 的 v₂、v₃ 两格是一半的深浅；KDA 只有 v₃ 那一格很浅。下面三行读数 `读 k₁：…`，值是主色。
- 鼠标移到任一面板第 1 列的格子上：四个面板的第 1 列描边、四行「读 k₁」和维度表第一列高亮，「手撕」里 `return S - beta * …` 一行高亮；移到 Gated DeltaNet 的第 3 列：它的第 2、3 列、两行读数、维度表「衰减」一列和 `gated_delta_step` 的一行；移到 KDA 的第 3 列：只有这一列、「读 k₃」一行和 `kda_step` 的一行。
- `delta-compare` 的题干以「对照本页「图示」一节，」开头，下面有「↑ 回看图示对比」；推导一节的公式没有被截断，390 宽时也不横向滚动。
- 正文里的 TTT、KDA 有词表的弹出说明，弹出框里没有「详解」链接；打开 `/transformer/hyper-connections-attnres/`，KDA 的弹出框有指向本页的「详解」链接。
- 模块页 `/architectures/` 有六张卡片，本页排第六，写「6 道面试题 · 含手撕」；linear-attention、mamba-ssm 的「相关知识点」有本页，各有一句指向本页。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出（没停掉就按查到的 PID 停）。

- [ ] **Step 17: 提交**

```bash
git add solutions/architectures/deltanet_family.py solutions/architectures/test_deltanet_family.py tests/e2e/deltanet-family.spec.ts src/content/topics/architectures/deltanet-family.mdx src/content/topics/architectures/linear-attention.mdx src/content/topics/architectures/mamba-ssm.mdx src/data/glossary.ts tests/e2e/hyper-connections-attnres.spec.ts README.md
git commit -m "feat: deltanet-family topic with the delta rule as one step of online regression, the Gated DeltaNet and KDA gates and the WY chunkwise form in PyTorch, tests and E2E; register TTT and point KDA here; link it from linear-attention and mamba-ssm"
```

---

### Task 7: hybrid-architectures 的图（`HybridMemoryExplorer`）

**推荐模型：** standard（显存按公式算；三个滑块，没有模型预设）

**Files:**
- Create: `src/lib/hybrid-memory.ts`、`src/components/viz/HybridMemoryExplorer.tsx`、`tests/unit/hybrid-memory.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `hyx__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`Explorable`、`Board`、`src/lib/kv-cache.ts` 的 `kvCacheBytes({ layers, kvHeads, headDim, tokens, batch, bytesPerValue })`。文件名不叫 `hybrid-panels.ts`：6c 的 hybrid-thinking 已经用了。
- Produces：
  - `src/lib/hybrid-memory.ts`：`HY_LAYERS = 24`、`RATIOS = [0, 1, 3, 5, 7, null]`（`null` 是没有 full attention 层）、`HY_R`、`HY_T`（滑块范围：配比的下标 0 到 5，初始 2；log₂ T 从 12 到 20，初始 17）、`HybridMode = 'linear' | 'swa'`、`HY_MODES`、`WINDOW = 4096`、`KV`、`STATE`、`LayerKind = 'full' | 'linear' | 'swa'`、`layerKinds(r, mode)`、`stateBytes()`、`layerBytes(kind, T)`、`decodeMemory(r, mode, T)` 返回 `{ nFull, nOther, full, swa, linear, kv, baseline }`（字节）、`kvSaving(m)`、`tokensOf`、`fmtT`、`fmtRatio`、`fmtMode`、`fmtBytes`、`fmtPct`；几何 `HX`、`layerX`、`STRIP_W`。
  - `src/components/viz/HybridMemoryExplorer.tsx`：默认导出 `HybridMemoryExplorer`（放进页面时加 `client:visible`），具名导出不带滑块的 `HybridMemoryPlot({ r, mode, T })`。滑块的名字是「配比」（显示 `3 : 1`、`没有 full`）、「上下文长度」（显示 `128K`、`1M`）、「另一种层」（显示 `线性层`、`SWA 层`）。可高亮的元素：`g.hyx__layers[data-hl="full|state|window"]`（三种层块）、`rect.hyx__seg[data-hl="full|window"]`（第二根条里的两段）；读数 `p.hyx__row` 三行：第一行 `data-hl="full"`（`b[data-v="nfull"]`、`b[data-v="full"]`），第二行线性层时 `data-hl="state"`、SWA 层时 `data-hl="window"`（`b[data-v="nother"]`、`b[data-v="other"]`），第三行 `b[data-v="saving"]` 没有 key。
  - 联动 key：`full`、`state`、`window`，只在图里联动（这一页不写手撕，见 Task 8）。

玩具模型：24 层；full attention 和 SWA 层的 KV 按 8 个 KV head、head 维度 128、BF16、batch 1 算，每层每个 token 4 KiB；SWA 的窗口 4K 个 token；线性层每层的状态是 16 个 128 × 128 的 FP32 矩阵，1 MiB。每 $r + 1$ 层一组，full attention 放在每组的最后一层。初始设置（3 : 1、128K、线性层）：6 层 full attention，KV cache 3.00 GiB；18 层线性层，状态 18 MiB；全 full attention 时 12.00 GiB，少 75.0%。换成 SWA 层：18 层 SWA 的 KV cache 288 MiB，一共少 72.7%（$1 - (6 + 18/32)/24$）。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/hybrid-memory.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { HybridMemoryPlot } from '../../src/components/viz/HybridMemoryExplorer';
import { kvCacheBytes } from '../../src/lib/kv-cache';
import { decodeMemory, fmtBytes, fmtMode, fmtRatio, fmtT, HX, HY_LAYERS, HY_R, HY_T, kvSaving, layerBytes, layerKinds, layerX, RATIOS, stateBytes, STRIP_W, tokensOf, WINDOW } from '../../src/lib/hybrid-memory';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const GiB = 2 ** 30;
const MiB = 2 ** 20;
const LENGTHS = [12, 14, 17, 20].map(tokensOf);

describe('hybrid-memory data', () => {
  it('the six ratios give 24, 12, 6, 4, 3 and 0 full attention layers, the last layer of each group', () => {
    expect(RATIOS.map((r) => layerKinds(r, 'linear').filter((k) => k === 'full').length)).toEqual([24, 12, 6, 4, 3, 0]);
    expect(layerKinds(3, 'linear').flatMap((k, l) => (k === 'full' ? [l + 1] : []))).toEqual([4, 8, 12, 16, 20, 24]);
    expect(new Set(layerKinds(3, 'swa'))).toEqual(new Set(['full', 'swa']));
    expect(new Set(layerKinds(null, 'linear'))).toEqual(new Set(['linear']));
  });
  it('one full layer keeps 4 KiB per token; a linear layer keeps 1 MiB whatever the length; a SWA layer keeps at most the window', () => {
    expect(layerBytes('full', 1)).toBe(4096);
    expect(stateBytes()).toBe(MiB);
    for (const T of LENGTHS) expect(layerBytes('linear', T)).toBe(MiB);
    expect(layerBytes('swa', tokensOf(17))).toBe(layerBytes('full', WINDOW));
    expect(decodeMemory(0, 'linear', tokensOf(17)).baseline).toBe(kvCacheBytes({ layers: 24, kvHeads: 8, headDim: 128, tokens: 2 ** 17, batch: 1, bytesPerValue: 2 }));
    expect(decodeMemory(0, 'linear', tokensOf(17)).baseline).toBe(12 * GiB);
    expect(decodeMemory(0, 'linear', tokensOf(20)).baseline).toBe(96 * GiB);
  });
  it('with linear layers the KV cache shrinks by exactly r / (r + 1): 3 : 1 is 75% at every length', () => {
    for (const T of LENGTHS) {
      expect(RATIOS.map((r) => kvSaving(decodeMemory(r, 'linear', T)))).toEqual([0, 1 / 2, 3 / 4, 5 / 6, 7 / 8, 1]);
    }
    const m = decodeMemory(3, 'linear', tokensOf(17));
    expect(m).toMatchObject({ nFull: 6, nOther: 18, full: 3 * GiB, swa: 0, linear: 18 * MiB, kv: 3 * GiB });
  });
  it('with no full attention layer the memory does not depend on the length', () => {
    for (const T of LENGTHS) expect(decodeMemory(null, 'linear', T)).toMatchObject({ kv: 0, linear: 24 * MiB });
    for (const T of LENGTHS) expect(decodeMemory(null, 'swa', T).kv).toBe(24 * 16 * MiB);
  });
  it('SWA saves nothing while the window covers the context, and less than linear layers once it does not', () => {
    for (const r of RATIOS) expect(kvSaving(decodeMemory(r, 'swa', WINDOW))).toBe(0);
    const m = decodeMemory(3, 'swa', tokensOf(17));
    expect(m).toMatchObject({ full: 3 * GiB, swa: 18 * 16 * MiB, linear: 0 });
    expect(kvSaving(m)).toBe(1 - (6 + 18 / 32) / 24);
    expect(kvSaving(m)).toBeLessThan(kvSaving(decodeMemory(3, 'linear', tokensOf(17))));
  });
  it('formats the slider values and the sizes', () => {
    expect([12, 13, 17, 19, 20].map(fmtT)).toEqual(['4K', '8K', '128K', '512K', '1M']);
    expect(RATIOS.map((_, i) => fmtRatio(i))).toEqual(['0 : 1', '1 : 1', '3 : 1', '5 : 1', '7 : 1', '没有 full']);
    expect([0, 1].map(fmtMode)).toEqual(['线性层', 'SWA 层']);
    expect([3 * GiB, 288 * MiB, MiB, 1.5 * MiB].map(fmtBytes)).toEqual(['3.00 GiB', '288 MiB', '1 MiB', '1.5 MiB']);
    expect(HY_R.initial).toBe(2);
    expect(fmtT(HY_T.initial)).toBe('128K');
  });
  it('the layer strip and the bars fit in the board', () => {
    expect(STRIP_W).toBe(310);
    expect(layerX(HY_LAYERS - 1) + HX.CELL).toBe(HX.X0 + STRIP_W);
    expect(HX.X0 + HX.BAR_W).toBe(HX.X0 + STRIP_W);
    expect(HX.X0 + STRIP_W).toBeLessThanOrEqual(HX.W - 4);
    expect(HX.Y0 + HX.LAYER_H).toBeLessThan(HX.BAR1_Y - 14);
    expect(HX.BAR1_Y + HX.BAR_H).toBeLessThan(HX.BAR2_Y - 14);
    expect(HX.BAR2_Y + HX.BAR_H).toBeLessThanOrEqual(HX.H - 4);
  });
});

describe('HybridMemoryPlot', () => {
  it('3 : 1 with linear layers at 128K: 6 full layers, 18 linear layers, a quarter of the KV cache', () => {
    const out = renderToStaticMarkup(<HybridMemoryPlot r={3} mode="linear" T={2 ** 17} />);
    expect(out).toContain('<div class="hyx" data-r="3" data-mode="linear" data-t="131072">');
    expect(count(out, /class="hyx__layer hyx__layer--full"/g)).toBe(6);
    expect(count(out, /class="hyx__layer hyx__layer--linear"/g)).toBe(18);
    expect(out).toContain('<g class="hyx__layers hyx__layers--full" data-hl="full">');
    expect(out).toContain('<g class="hyx__layers hyx__layers--linear" data-hl="state">');
    expect(out).toContain(`<rect class="hyx__seg hyx__seg--full" data-hl="full" data-w="0.25" x="${HX.X0}" y="${HX.BAR2_Y}" width="77.5"`);
    expect(out).not.toContain('hyx__seg--swa');
    expect(out).toContain('全 full attention 的 KV cache：12.00 GiB');
    expect(out).toContain('<p class="hyx__row" data-hl="full">full attention：<b data-v="nfull">6</b> 层，KV cache <b data-v="full">3.00 GiB</b></p>');
    expect(out).toContain('<p class="hyx__row" data-hl="state">线性层：<b data-v="nother">18</b> 层，状态 <b data-v="other">18 MiB</b>，和长度无关</p>');
    expect(out).toContain('<b data-v="saving">75.0%</b>');
    expect(out).not.toContain('<!-- -->');
  });
  it('3 : 1 with SWA layers at 128K: the SWA part of the bar is the window, not the context', () => {
    const out = renderToStaticMarkup(<HybridMemoryPlot r={3} mode="swa" T={2 ** 17} />);
    expect(count(out, /class="hyx__layer hyx__layer--swa"/g)).toBe(18);
    expect(out).toContain('<g class="hyx__layers hyx__layers--swa" data-hl="window">');
    expect(out).toContain('<rect class="hyx__seg hyx__seg--swa" data-hl="window" data-w="0.023" x="82.5"');
    expect(out).toContain('<p class="hyx__row" data-hl="window">SWA 层：<b data-v="nother">18</b> 层，KV cache <b data-v="other">288 MiB</b>，每层最多存 4K 个 token</p>');
    expect(out).toContain('<b data-v="saving">72.7%</b>');
    expect(out).not.toContain('<!-- -->');
  });
  it('all full attention and no full attention are the two ends', () => {
    const full = renderToStaticMarkup(<HybridMemoryPlot r={0} mode="linear" T={2 ** 12} />);
    expect(count(full, /class="hyx__layer hyx__layer--full"/g)).toBe(24);
    expect(full).not.toContain('hyx__layers--linear');
    expect(full).toContain('<b data-v="saving">0.0%</b>');
    const none = renderToStaticMarkup(<HybridMemoryPlot r={null} mode="linear" T={2 ** 20} />);
    expect(none).toContain('data-r="none"');
    expect(none).not.toContain('hyx__seg');
    expect(none).not.toContain('hyx__layers--full');
    expect(none).toContain('<b data-v="other">24 MiB</b>');
    expect(none).toContain('<b data-v="saving">100.0%</b>');
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/hybrid-memory.test.tsx`
Expected：`Test Files  1 failed (1)`，`Error: Cannot find module '../../src/components/viz/HybridMemoryExplorer'`。

- [ ] **Step 3: 数据和几何**

新建 `src/lib/hybrid-memory.ts`：

```ts
import { kvCacheBytes } from './kv-cache';

/**
 * hybrid-architectures「图示」：24 层的玩具模型，另一种层（线性层或 SWA 层）和 full attention 层按 r : 1 交替，解码时要存多少。
 * full attention 层的 KV 随上下文长度 T 增长；SWA 层只存最近 W 个 token，取 min(W, T)；线性层的状态大小和 T 无关。
 * 示意：模型的形状是随手取的，不对应哪个模型；显存按这些数精确算出。
 */
export const HY_LAYERS = 24;
/** 配比滑块的 6 档：另一种层 : full attention 层；null 是没有 full attention 层 */
export const RATIOS: readonly (number | null)[] = [0, 1, 3, 5, 7, null];
export const HY_R = { min: 0, max: RATIOS.length - 1, initial: 2 } as const;
/** 上下文长度滑块：log₂ T，4K 到 1M */
export const HY_T = { min: 12, max: 20, initial: 17 } as const;
export type HybridMode = 'linear' | 'swa';
export const HY_MODES: readonly HybridMode[] = ['linear', 'swa'];
/** SWA 的窗口 */
export const WINDOW = 4096;
/** full attention 和 SWA 层的 KV：GQA 8 个 KV head，head 维度 128，BF16，batch 1（每层每个 token 4 KiB） */
export const KV = { kvHeads: 8, headDim: 128, bytesPerValue: 2, batch: 1 } as const;
/** 线性层每层的状态：16 个 head，每个 d_k × d_v = 128 × 128，FP32（1 MiB） */
export const STATE = { heads: 16, dk: 128, dv: 128, bytes: 4 } as const;

export type LayerKind = 'full' | 'linear' | 'swa';

/** 每一层是什么：每 r + 1 层一组，full attention 放在每组的最后一层 */
export function layerKinds(r: number | null, mode: HybridMode): LayerKind[] {
  const other: LayerKind = mode === 'linear' ? 'linear' : 'swa';
  return Array.from({ length: HY_LAYERS }, (_, l) => (r !== null && (l + 1) % (r + 1) === 0 ? 'full' : other));
}

export const stateBytes = (): number => STATE.heads * STATE.dk * STATE.dv * STATE.bytes;

/** 一层解码时存的字节数 */
export function layerBytes(kind: LayerKind, T: number): number {
  if (kind === 'linear') return stateBytes();
  return kvCacheBytes({ layers: 1, ...KV, tokens: kind === 'swa' ? Math.min(WINDOW, T) : T });
}

export interface Memory {
  nFull: number;
  nOther: number;
  /** full attention 层的 KV */
  full: number;
  /** SWA 层的 KV */
  swa: number;
  /** 线性层的状态（不是 KV cache） */
  linear: number;
  /** KV cache = full + swa */
  kv: number;
  /** 24 层都是 full attention 时的 KV cache */
  baseline: number;
}

export function decodeMemory(r: number | null, mode: HybridMode, T: number): Memory {
  const kinds = layerKinds(r, mode);
  const sum = (k: LayerKind) => kinds.filter((x) => x === k).reduce((s, x) => s + layerBytes(x, T), 0);
  const full = sum('full');
  const swa = sum('swa');
  const nFull = kinds.filter((k) => k === 'full').length;
  return { nFull, nOther: HY_LAYERS - nFull, full, swa, linear: sum('linear'), kv: full + swa, baseline: kvCacheBytes({ layers: HY_LAYERS, ...KV, tokens: T }) };
}

/** KV cache 比全 full attention 少的比例；线性混合时就是 r / (r + 1) */
export const kvSaving = (m: Memory): number => 1 - m.kv / m.baseline;

export const tokensOf = (v: number): number => 2 ** v;
export const fmtT = (v: number): string => (v >= 20 ? `${2 ** (v - 20)}M` : `${2 ** (v - 10)}K`);
export const fmtRatio = (i: number): string => {
  const r = RATIOS[i];
  return r === null ? '没有 full' : `${r} : 1`;
};
export const fmtMode = (i: number): string => (HY_MODES[i] === 'linear' ? '线性层' : 'SWA 层');
export function fmtBytes(b: number): string {
  if (b >= 2 ** 30) return `${(b / 2 ** 30).toFixed(2)} GiB`;
  const m = b / 2 ** 20;
  return `${Number.isInteger(m) ? m : m.toFixed(1)} MiB`;
}
export const fmtPct = (x: number): string => `${(100 * x).toFixed(1)}%`;

/** 几何（SVG 坐标）：上面一行 24 个层块，下面两根条（全 full attention 的 KV cache 和这一组设置的 KV cache，长度按前者归一） */
export const HX = { W: 320, H: 108, X0: 5, Y0: 14, CELL: 11, GAP: 2, LAYER_H: 24, BAR_W: 310, BAR_H: 10, BAR1_Y: 61, BAR2_Y: 93 } as const;
export const layerX = (l: number): number => HX.X0 + l * (HX.CELL + HX.GAP);
export const STRIP_W = HY_LAYERS * (HX.CELL + HX.GAP) - HX.GAP;
```

- [ ] **Step 4: 组件**

新建 `src/components/viz/HybridMemoryExplorer.tsx`：

```tsx
import { decodeMemory, fmtBytes, fmtMode, fmtPct, fmtRatio, fmtT, HX, HY_LAYERS, HY_MODES, HY_R, HY_T, kvSaving, layerKinds, layerX, RATIOS, tokensOf, type HybridMode, type LayerKind } from '../../lib/hybrid-memory';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  /** 另一种层 : full attention 层；null 是没有 full attention 层 */
  r: number | null;
  mode: HybridMode;
  /** 上下文长度（token 数） */
  T: number;
}

const HL: Record<LayerKind, string> = { full: 'full', linear: 'state', swa: 'window' };
const r3 = (x: number) => Number(x.toFixed(3));

/**
 * 24 层的玩具模型解码时存什么：上面一行是每一层（主色 full attention、另一种颜色线性层、绿色 SWA 层），下面两根条是全 full attention 和这一组设置的 KV cache，
 * 长度按前者归一。联动 key：full（full attention 的层块、条里主色的一段和第一行读数）、state（线性层的层块和第二行读数）、window（SWA 的层块、条里绿色的一段和第二行读数）。
 */
export function HybridMemoryPlot({ r, mode, T }: Props) {
  const kinds = layerKinds(r, mode);
  const m = decodeMemory(r, mode, T);
  const fullW = (m.full / m.baseline) * HX.BAR_W;
  const swaW = (m.swa / m.baseline) * HX.BAR_W;
  const ratio = r === null ? '没有 full attention 层' : `${r} : 1`;
  const otherName = mode === 'linear' ? '线性层' : 'SWA 层';
  return (
    <div className="hyx" data-r={r === null ? 'none' : r} data-mode={mode} data-t={T}>
      <Board width={HX.W} height={HX.H} label={`24 层的模型，${otherName}和 full attention 层 ${ratio}，上下文 ${T} 个 token：KV cache 是全 full attention 的 ${fmtPct(1 - kvSaving(m))}`} framed={false}>
        <text className="hyx__label" x={HX.X0} y={HX.Y0 - 4}>
          {'第 1 层'}
        </text>
        <text className="hyx__label" x={layerX(HY_LAYERS - 1) + HX.CELL} y={HX.Y0 - 4} textAnchor="end">
          {`第 ${HY_LAYERS} 层`}
        </text>
        {(['full', 'linear', 'swa'] as const).map((k) => {
          const ls = kinds.flatMap((x, l) => (x === k ? [l] : []));
          return ls.length === 0 ? null : (
            <g key={k} className={`hyx__layers hyx__layers--${k}`} data-hl={HL[k]}>
              {ls.map((l) => (
                <rect key={l} className={`hyx__layer hyx__layer--${k}`} data-l={l} x={layerX(l)} y={HX.Y0} width={HX.CELL} height={HX.LAYER_H} rx={2} />
              ))}
            </g>
          );
        })}
        <text className="hyx__label" x={HX.X0} y={HX.BAR1_Y - 5}>
          {`全 full attention 的 KV cache：${fmtBytes(m.baseline)}`}
        </text>
        <rect className="hyx__base" x={HX.X0} y={HX.BAR1_Y} width={HX.BAR_W} height={HX.BAR_H} rx={2} />
        <text className="hyx__label" x={HX.X0} y={HX.BAR2_Y - 5}>
          {`这一组设置的 KV cache：${fmtBytes(m.kv)}`}
        </text>
        <rect className="hyx__track" x={HX.X0} y={HX.BAR2_Y} width={HX.BAR_W} height={HX.BAR_H} rx={2} />
        {m.full > 0 && <rect className="hyx__seg hyx__seg--full" data-hl="full" data-w={r3(m.full / m.baseline)} x={HX.X0} y={HX.BAR2_Y} width={fullW} height={HX.BAR_H} />}
        {m.swa > 0 && <rect className="hyx__seg hyx__seg--swa" data-hl="window" data-w={r3(m.swa / m.baseline)} x={HX.X0 + fullW} y={HX.BAR2_Y} width={swaW} height={HX.BAR_H} />}
      </Board>
      <div className="hyx__read mono">
        <p className="hyx__row" data-hl="full">
          {'full attention：'}
          <b data-v="nfull">{String(m.nFull)}</b>
          {' 层，KV cache '}
          <b data-v="full">{fmtBytes(m.full)}</b>
        </p>
        {mode === 'linear' ? (
          <p className="hyx__row" data-hl="state">
            {'线性层：'}
            <b data-v="nother">{String(m.nOther)}</b>
            {' 层，状态 '}
            <b data-v="other">{fmtBytes(m.linear)}</b>
            {'，和长度无关'}
          </p>
        ) : (
          <p className="hyx__row" data-hl="window">
            {'SWA 层：'}
            <b data-v="nother">{String(m.nOther)}</b>
            {' 层，KV cache '}
            <b data-v="other">{fmtBytes(m.swa)}</b>
            {'，每层最多存 4K 个 token'}
          </p>
        )}
        <p className="hyx__row">
          {'KV cache 比全 full attention 少 '}
          <b data-v="saving">{fmtPct(kvSaving(m))}</b>
        </p>
      </div>
    </div>
  );
}

/** 拖动配比、上下文长度，切换另一种层是线性层还是 SWA 层，看解码时要存多少（hybrid-architectures 页「图示」） */
export default function HybridMemoryExplorer() {
  return (
    <Explorable
      label="24 层的混合模型：拖动配比和上下文长度，切换另一种层是线性层还是 SWA 层，看解码时的 KV cache 和状态"
      params={[
        { key: 'r', label: '配比', min: HY_R.min, max: HY_R.max, initial: HY_R.initial, format: fmtRatio },
        { key: 't', label: '上下文长度', min: HY_T.min, max: HY_T.max, initial: HY_T.initial, format: fmtT },
        { key: 'mode', label: '另一种层', min: 0, max: HY_MODES.length - 1, initial: 0, format: fmtMode },
      ]}
    >
      {({ r, t, mode }) => (
        <>
          <HybridMemoryPlot r={RATIOS[r] ?? null} mode={HY_MODES[mode]} T={tokensOf(t)} />
          <p className="hyx__note">
            {`配比是另一种层 : full attention 层，每 r + 1 层里最后一层是 full attention。示意：24 层的玩具模型，不对应哪个模型；full attention 和 SWA 层的 KV 按 8 个 KV head、head 维度 128、BF16、batch 1 算（每层每个 token 4 KiB），SWA 的窗口是 4K 个 token；线性层每层的状态是 16 个 128 × 128 的矩阵、FP32（1 MiB）。显存按这些数精确算出。`}
          </p>
        </>
      )}
    </Explorable>
  );
}
```

层块和条里不写字；文字都用模板字符串或单独的 `{'…'}` 写，`HybridMemoryPlot` 的静态输出里没有 `<!-- -->`（单元测试检查）。图注写「示意」和模型的形状，不放任何真实模型的预设（配比和窗口都是随手取的档位）。

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/hybrid-memory.test.tsx`
Expected：`Tests  10 passed (10)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- HybridMemoryExplorer（hybrid-architectures 的可调图：层的配比、上下文长度和解码时的 KV cache） ---------- */
.hyx .viz-svg { max-width: 460px; margin: 4px auto 8px; }
.viz-svg .hyx__label { font-size: 9px; fill: var(--text-2); }
.hyx__layer--full, .hyx__seg--full { fill: var(--accent); }
.hyx__layer--linear { fill: var(--viz-latent); }
.hyx__layer--swa, .hyx__seg--swa { fill: var(--ok); }
.hyx__base { fill: var(--viz-muted); fill-opacity: 0.5; }
.hyx__track { fill: var(--surface-2); stroke: var(--viz-muted); stroke-width: 0.5; }
.hyx__read { margin: 0; font-size: 0.8rem; line-height: 1.7; }
.hyx__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.hyx__read b { color: var(--accent); }
.hyx__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
.hyx__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
/* 滑块的取值（如「没有 full」「SWA 层」）比默认的 4.5em 宽 */
.viz-explorable:has(.hyx) .viz-slider { grid-template-columns: auto minmax(0, 1fr) 6em; }
@media (max-width: 600px) {
  .viz-explorable:has(.hyx) .viz-slider { grid-template-columns: minmax(0, 1fr) auto; }
}
```

文字只用 `--text-2` 和 `--accent`；`--ok` 只用作 SWA 层块和条的填充色，不用作文字色。本计划不加新的文字和背景组合。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/hybrid-memory.test.tsx`，看到失败后恢复（先把要改的文件 `cp` 到 `.superpowers/sdd/7b-logs/` 下，看完 `cp` 回来，再 `cmp` 确认一样）：
- full attention 放在每组的第一层：`(l + 1) % (r + 1) === 0` 改成 `l % (r + 1) === 0`：`1 failed`。
- SWA 层也存整个上下文：`tokens: kind === 'swa' ? Math.min(WINDOW, T) : T` 改成 `tokens: T`：`4 failed`。
- 把线性层的状态也算进 KV cache：`1 - m.kv / m.baseline` 改成 `1 - (m.kv + m.linear) / m.baseline`：`2 failed`。
- 线性层的状态随长度增长：`if (kind === 'linear') return stateBytes();` 改成 `if (kind === 'linear') return (stateBytes() * T) / 4096;`：`5 failed`。
- 基线的长度封顶：`baseline: kvCacheBytes({ layers: HY_LAYERS, ...KV, tokens: T })` 改成 `baseline: kvCacheBytes({ layers: HY_LAYERS, ...KV, tokens: Math.min(T, 2 ** 19) })`：`2 failed`。
- 长度的显示差一位：`` `${2 ** (v - 10)}K` `` 改成 `` `${2 ** (v - 9)}K` ``：`1 failed`。
- 条里 SWA 那一段不接在 full 那一段后面（`src/components/viz/HybridMemoryExplorer.tsx`）：`x={HX.X0 + fullW} y={HX.BAR2_Y}` 改成 `x={HX.X0} y={HX.BAR2_Y}`：`1 failed`。

- [ ] **Step 8: README**

`README.md`，图组件清单，在 `MlpBackpropStepper` 那一条前面（Task 5 加的 `DeltaRulePanel` 那一条后面）：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `HybridMemoryExplorer`（hybrid-architectures 的可调图）：`<HybridMemoryExplorer client:visible />`，24 层的玩具模型解码时存什么。三个滑块：配比（另一种层 : full attention 层，0 : 1、1 : 1、3 : 1、5 : 1、7 : 1 和没有 full attention 层；每 r + 1 层里最后一层是 full attention）、上下文长度（4K 到 1M，按 2 的幂）、另一种层（线性层或 SWA 层，SWA 的窗口是 4K）。上面一行是 24 个层块（主色 full attention、`--viz-latent` 线性层、`--ok` SWA 层），下面两根条是全 full attention 和这一组设置的 KV cache（长度按前者归一）；读数是 full attention 层数和 KV cache、另一种层的层数和状态或 KV cache、KV cache 少了多少。KV 用 `src/lib/kv-cache.ts` 的 `kvCacheBytes` 算（8 个 KV head、head 维度 128、BF16、batch 1），线性层每层的状态是 16 个 128 × 128 的 FP32 矩阵；数据和几何在 `src/lib/hybrid-memory.ts`，`HybridMemoryPlot` 是不带滑块的那一部分（单元测试用）。联动 key：`full`、`state`、`window`。读数的行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `hyx__` 一节。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  81 passed (81)`、`Tests  579 passed (579)`；pytest `375 passed`；`57 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`719 passed`、`11 skipped`（这个任务只加单元测试）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/hybrid-memory.ts src/components/viz/HybridMemoryExplorer.tsx tests/unit/hybrid-memory.test.tsx src/styles/viz.css README.md
git commit -m "feat: HybridMemoryExplorer figure for hybrid-architectures (24 toy layers: the ratio of linear or SWA layers to full attention layers, the context length, and the KV cache and state kept for decoding)"
```

---

### Task 8: hybrid-architectures 知识点（页面 + E2E，没有手撕）；登记 `SWA`；从 linear-attention、mamba-ssm、deltanet-family 和 gated-attention 指过来

**推荐模型：** standard（内容照抄；改本计划 Task 2、4、6 写的三页，和一个已审页面上的一句话、一行 `related`）

**Files:**
- Create: `tests/e2e/hybrid-architectures.spec.ts`、`src/content/topics/architectures/hybrid-architectures.mdx`
- Modify: `src/data/glossary.ts`（登记 `SWA`）、`src/content/topics/architectures/linear-attention.mdx`、`src/content/topics/architectures/mamba-ssm.mdx`、`src/content/topics/architectures/deltanet-family.mdx`（`related` 和各一句指向）、`src/content/topics/transformer/gated-attention.mdx`（已审：一句指向和 `related`，`reviewed`、`updated` 不动）、`README.md`（联动 key）

**Interfaces:**
- Consumes：Task 7 的 `HybridMemoryExplorer`（`client:visible`）、滑块「配比」「上下文长度」「另一种层」、读数 `b[data-v="nfull|full|nother|other|saving"]` 和联动 key `full`、`state`、`window`；Task 2、4、6 的页面；已审的 `gated-attention`（标题「Gated attention 与 attention sink」）。
- Produces：
  - 页面 `architectures/hybrid-architectures`（标题「混合架构：线性层与 attention 层怎么配比」，order 7），题目 id：`hyb-arch-why`（概念）、`hyb-arch-ratio`（概念）、`hyb-arch-kv`（计算）、`hyb-arch-compare`（对比）、`hyb-arch-convert`（开放）。没有 `手撕` 题，也没有 Python 解法（frontier 里这一页的手撕是可选的，图里的数已经由 Task 7 的单元测试精确核对）。
  - 词表：`SWA`（`topic: 'hybrid-architectures'`）。
  - 7c 的 `sparse-attention` 页还不存在：本页只在一道追问里写「稀疏 attention 本身不在本页展开」，不链接，`related` 里也先不放。

- [ ] **Step 1: 写失败的 E2E**

新建 `tests/e2e/hybrid-architectures.spec.ts`：

```ts
import { expect, test, type Locator } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'architectures/hybrid-architectures/';
const TITLE = '「混合架构：线性层与 attention 层怎么配比」那一页';
const FIG = 'figure.viz-explorable';

const readouts = async (fig: Locator, want: Record<string, string>) => {
  for (const [key, text] of Object.entries(want)) await expect(fig.locator(`[data-v="${key}"]`), key).toHaveText(text);
};

test('the explorable: 3 : 1 keeps a quarter of the KV cache with linear layers at any length, and SWA layers keep at most the window', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  const slider = (name: string) => fig.getByRole('slider', { name, exact: true });
  const plot = fig.locator('.hyx');
  await expect(slider('配比')).toHaveAttribute('aria-valuetext', '3 : 1');
  await expect(slider('上下文长度')).toHaveAttribute('aria-valuetext', '128K');
  await expect(slider('另一种层')).toHaveAttribute('aria-valuetext', '线性层');
  await expect(plot).toHaveAttribute('data-t', '131072');
  await expect(fig.locator('.hyx__layer--full')).toHaveCount(6);
  await expect(fig.locator('.hyx__layer--linear')).toHaveCount(18);
  await expect(fig.locator('.hyx__layer--full').last()).toHaveAttribute('data-l', '23'); // 每 4 层里最后一层是 full attention
  await readouts(fig, { nfull: '6', full: '3.00 GiB', nother: '18', other: '18 MiB', saving: '75.0%' });
  await expect(fig.locator('.hyx__label').nth(2)).toHaveText('全 full attention 的 KV cache：12.00 GiB');
  await expect(fig.locator('.hyx__seg--full')).toHaveAttribute('data-w', '0.25');
  // 切到 SWA 层：18 层各存 4K 个 token
  await slider('另一种层').focus();
  await slider('另一种层').press('End');
  await expect(slider('另一种层')).toHaveAttribute('aria-valuetext', 'SWA 层');
  await expect(fig.locator('.hyx__layer--swa')).toHaveCount(18);
  await readouts(fig, { full: '3.00 GiB', other: '288 MiB', saving: '72.7%' });
  // 上下文 4K：窗口盖住整个上下文，SWA 层和 full attention 层存的一样多
  await slider('上下文长度').focus();
  await slider('上下文长度').press('Home');
  await expect(slider('上下文长度')).toHaveAttribute('aria-valuetext', '4K');
  await readouts(fig, { full: '96 MiB', other: '288 MiB', saving: '0.0%' });
  // 上下文 1M：SWA 混合接近线性混合
  await slider('上下文长度').press('End');
  await expect(slider('上下文长度')).toHaveAttribute('aria-valuetext', '1M');
  await readouts(fig, { full: '24.00 GiB', other: '288 MiB', saving: '74.7%' });
  await expect(fig.locator('.hyx__label').nth(2)).toHaveText('全 full attention 的 KV cache：96.00 GiB');
  await slider('另一种层').focus();
  await slider('另一种层').press('Home');
  await readouts(fig, { full: '24.00 GiB', other: '18 MiB', saving: '75.0%' });
  // 配比：5 : 1 是 4 层 full attention，两头是全 full attention 和没有 full attention
  await slider('配比').focus();
  await slider('配比').press('ArrowRight');
  await expect(slider('配比')).toHaveAttribute('aria-valuetext', '5 : 1');
  await readouts(fig, { nfull: '4', nother: '20', saving: '83.3%' });
  await slider('配比').press('End');
  await expect(slider('配比')).toHaveAttribute('aria-valuetext', '没有 full');
  await expect(plot).toHaveAttribute('data-r', 'none');
  await expect(fig.locator('.hyx__layer--full')).toHaveCount(0);
  await readouts(fig, { nfull: '0', nother: '24', other: '24 MiB', saving: '100.0%' });
  await slider('配比').press('Home');
  await expect(slider('配比')).toHaveAttribute('aria-valuetext', '0 : 1');
  await readouts(fig, { nfull: '24', full: '96.00 GiB', saving: '0.0%' });
  expect(errors).toEqual([]);
});

test('pointing at a layer, a bar segment or a readout lights the same kind of layer everywhere in the figure', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  await point(fig.locator('.hyx__layer--full').first(), mobile);
  // full attention 的层块 + 条里主色的一段 + 第一行读数
  await expect(fig.locator('.hyx__layers--full[data-hl-on]')).toHaveCount(1);
  await expect(fig.locator('.hyx__seg--full[data-hl-on]')).toHaveCount(1);
  await expect(fig.locator('.hyx__row[data-hl-on] [data-v="full"]')).toHaveText('3.00 GiB');
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  await point(fig.locator('.hyx__row[data-hl="state"]'), mobile);
  // 线性层的层块 + 第二行读数
  await expect(fig.locator('.hyx__layers--linear[data-hl-on]')).toHaveCount(1);
  await expect(page.locator('[data-hl-on]')).toHaveCount(2);
  await fig.getByRole('slider', { name: '另一种层', exact: true }).focus();
  await fig.getByRole('slider', { name: '另一种层', exact: true }).press('End');
  await point(fig.locator('.hyx__seg--swa'), mobile);
  // SWA 的层块 + 条里绿色的一段 + 第二行读数
  await expect(fig.locator('.hyx__layers--swa[data-hl-on]')).toHaveCount(1);
  await expect(fig.locator('.hyx__row[data-hl-on] [data-v="other"]')).toHaveText('288 MiB');
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
});

test('full attention keeps the accent fill, linear and SWA layers their own colours, and the readouts the accent colour in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  const accent = await tokenColor(page, '--accent');
  const fill = (sel: string) => fig.locator(sel).first().evaluate((el) => getComputedStyle(el).fill);
  expect(await fill('.hyx__layer--full')).toBe(accent);
  expect(await fill('.hyx__seg--full')).toBe(accent);
  expect(await fill('.hyx__layer--linear')).toBe(await tokenColor(page, '--viz-latent'));
  expect(await fig.locator('[data-v="saving"]').evaluate((el) => getComputedStyle(el).color)).toBe(accent);
  await fig.getByRole('slider', { name: '另一种层', exact: true }).focus();
  await fig.getByRole('slider', { name: '另一种层', exact: true }).press('End');
  expect(await fill('.hyx__layer--swa')).toBe(await tokenColor(page, '--ok'));
  expect(await fill('.hyx__seg--swa')).toBe(await tokenColor(page, '--ok'));
});

test('the figure fits, the labels stay inside the strip, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  await expectFiguresFit(page);
  const slider = fig.getByRole('slider', { name: '上下文长度', exact: true });
  await slider.focus();
  await slider.press('End'); // 1M：读数最长
  // 条和层块一样宽（310）；左对齐的标签不超过 310 − 3，上面两个标签加起来也不超过
  const widths = await fig.locator('.hyx__label').evaluateAll((els) => els.map((el) => (el as SVGTextContentElement).getComputedTextLength()));
  expect(widths).toHaveLength(4);
  for (const w of widths) expect(w).toBeLessThanOrEqual(310 - 3);
  expect(widths[0] + widths[1]).toBeLessThanOrEqual(310 - 3);
  await expect(page.locator('figure.ac')).toHaveCount(0); // 本页没有手撕
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「线性 attention：从核化到 RNN 形式」那一页');
  await expect(page.locator('.article')).toContainText('「Gated attention 与 attention sink」那一页');
});

test('the glossary sends SWA here, and the three linear pages and gated-attention point here', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('#gl-swa')).toHaveCount(1);
  await expect(page.locator('#gl-swa .gl-pop__link')).toHaveCount(0); // 当前页就是详解
  const others = ['architectures/linear-attention', 'architectures/mamba-ssm', 'architectures/deltanet-family', 'transformer/gated-attention'];
  await expect(page.locator('#related a')).toHaveCount(others.length);
  for (const other of others) {
    await expect(page.locator(`#related a[href$="${other}/"]`), other).toHaveCount(1);
    await page.goto(`${other}/`);
    await expect(page.locator('#related a[href$="architectures/hybrid-architectures/"]'), other).toHaveCount(1);
    await expect(page.locator('.article'), other).toContainText(TITLE);
    await page.goto(URL);
  }
});

test('the architectures module lists hybrid-architectures seventh, without code', async ({ page }) => {
  await page.goto('architectures/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 7)).toEqual(['moe-basics', 'moe-load-balancing', 'moe-fine-grained-shared', 'linear-attention', 'mamba-ssm', 'deltanet-family', 'hybrid-architectures']);
  const card = page.locator('article[data-topic="hybrid-architectures"]');
  await expect(card).toContainText('5 道面试题');
  await expect(card).not.toContainText('含手撕');
});
```

滑块按 Task 7 的范围：配比的下标 0 到 5（`0 : 1`、`1 : 1`、`3 : 1`、`5 : 1`、`7 : 1`、`没有 full`），初始 `3 : 1`；上下文 4K 到 1M，初始 128K；另一种层 `线性层` / `SWA 层`。读数：3 : 1、128K、线性层时 6 层 full attention 3.00 GiB、18 层线性层的状态 18 MiB、少 75.0%；换成 SWA 层 288 MiB、72.7%；4K 时 96 MiB、0.0%；1M 时 24.00 GiB、74.7%；5 : 1 是 4 层 full attention、83.3%。高亮的个数：`full` 是层块的 `g`、条里主色的一段和第一行读数，共 3；`state` 是线性层的 `g` 和第二行读数，共 2；`window` 是 SWA 层的 `g`、条里绿色的一段和第二行读数，共 3（这一页没有代码，联动只在图里）。四个标签的宽度不超过条宽 310 减 3，上面「第 1 层」「第 24 层」两个加起来也不超过（D43 的同一种检查，在读数最长的 1M 时量）。

- [ ] **Step 2: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/hybrid-architectures.spec.ts`
Expected：`57 page(s) built`；`12 failed`（页面还不存在）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 3: 写页面**

新建 `src/content/topics/architectures/hybrid-architectures.mdx`：

```mdx
---
title: 混合架构：线性层与 attention 层怎么配比
module: architectures
order: 7
summary: '本页的线性层指 token 混合的计算量随长度线性增长的层，比如线性 attention、Mamba 和 delta rule 这一类。这些层解码时只存一个固定大小的状态，长上下文时省显存，但精确召回不如 full attention。混合架构把两种层交替堆叠，每几层线性层配一层 full attention：线性 : full 是 r : 1 时，只有 1/(r+1) 的层存随长度增长的 KV cache。2507.06457 在两个规模上训练了 72 个模型比较配比，语言建模基本不随配比变，召回随 full attention 层变多而上升，作者推荐线性 : full 在 3 : 1 到 6 : 1 之间。另一类是滑动窗口 attention 和 global attention 交替，比如 Gemma 3 的 5 : 1。混合模型也可以从已有的 Transformer 转换过来'
keyPoints:
  - '为什么混合：线性层（线性 attention、Mamba、delta rule 这一类）解码时每层只存一个固定大小的状态；full attention 层的 KV cache 随上下文长度 $T$ 增长，但能精确召回。线性 : full 是 $r : 1$ 时只有 $1/(r+1)$ 的层存 KV，KV cache 是全 full attention 的 $1/(r+1)$，3 : 1 时是 1/4（假设每层的 KV 一样大，线性层的状态另算）'
  - '配比（2507.06457）：在 340M 参数、20B token 和 1.3B 参数、100B token 上各训练 36 个模型，6 种线性层，线性 : full 为 24 : 1、12 : 1、6 : 1、3 : 1 和纯线性。单独最好的线性层在混合里不一定最好；语言建模基本不随配比变，召回随 full attention 层变多而上升、在 3 : 1 左右饱和。作者推荐 `HGRN-2` 或 Gated DeltaNet 这样的线性层、每 3 到 6 层线性层配 1 层 full attention'
  - '代表模型：Jamba（2403.19887）attention : Mamba 是 1 : 7，52B 总参、12B 激活；MiniMax-01（2501.08313）每 7 层 lightning attention 配 1 层 softmax attention，456B 总参、45.9B 激活；Nemotron-H（2504.03624）约 8% 的层是 attention；Kimi Linear（2510.26692）KDA : MLA 是 3 : 1，48B 总参、3B 激活；据 2605.08738，Qwen3-Next 的 48 层是 36 层 Gated DeltaNet 和 12 层带输出门的 full attention'
  - '局部 + 全局：Gemma 3（2503.19786）每 5 层局部 attention（滑动窗口 1024 个 token）配 1 层 global attention，为的是降低长上下文的 KV cache；上下文 128K（1B 模型是 32K）。2509.24552 在滑动窗口 attention 和 xLSTM 的混合上发现，窗口更大反而伤长上下文表现；训练时随机换窗口大小，短上下文和长上下文的任务都明显好于固定窗口'
  - '理论和转换：2602.01763 证明，$L$ 步的序列函数复合用 $L+1$ 层 full attention 就够，而 $L-1$ 层 full attention、每层后面各跟 $2^{3L^2}$ 层线性 attention 的混合做不到（头数、维度和精度满足一定条件时）。2512.20569 用 KL 引导选出保留哪些 full attention 层，2601.22156 只用 2.3B token 就把 `Qwen3` 系列转成了混合模型'
stats:
  - { value: "3 : 1 → 75%", label: "线性层和 full attention 层 3 : 1、每层的 KV 一样大时，KV cache 比全 full attention 省下的比例：只有 1/4 的层存 KV（线性层的状态另算）" }
  - { value: "72", label: "2507.06457 为比较配比训练的模型数：340M 参数、20B token 和 1.3B 参数、100B token 各 36 个" }
  - { value: "5 : 1", label: "Gemma 3（2503.19786）局部 attention 层和 global attention 层的配比，局部层的滑动窗口是 1024 个 token" }
questions:
  - id: hyb-arch-why
    type: 概念
    q: 为什么要把线性层和 full attention 层混合？举几个代表模型，说说它们怎么配比。
    a: |
      **各管什么。** 线性层（线性 attention、Mamba、delta rule 这一类）把前文压进一个固定大小的状态：解码时每一步的计算和显存都和上下文长度无关，但状态装不下所有细节，要精确地找回很久以前的某个 token 就难（见「线性 attention：从核化到 RNN 形式」那一页）。full attention 留着每个 token 的 K、V，召回精确，但 KV cache 和长度成正比，prefill 的计算和长度的平方成正比。混合架构用大部分线性层省显存和算力，留少量 full attention 层负责精确召回。

      **代表模型。**

      - **Jamba（2403.19887 v2）**：Transformer 层和 Mamba 层交错，attention : Mamba 是 1 : 7，每隔一层用 MoE（16 个 expert，每个 token 用 2 个）。52B 总参、12B 激活，用 int8 权重时单张 80GB GPU 放得下；摘要说最长 256K token 的上下文上结果都很好。论文的表 1 按 256K 上下文、16 bit 算，KV cache 是 4GB，`Mixtral` 是 32GB。Jamba-1.5（2408.12570）的 Large 也是 1 : 7，398B 总参、94B 激活。
      - **MiniMax-01（2501.08313）**：每 7 层 lightning attention（一种线性 attention）后面接 1 层 softmax attention，共 80 层；32 个 expert，456B 总参、45.9B 激活。摘要说训练时上下文最长到 1M token，推理时能以可承受的代价外推到 4M。
      - **Nemotron-H（2504.03624 v4）**：attention 层约占全部层的 8%，均匀地分散开：8B 模型 52 层里 4 层，56B 模型 118 层里 10 层，其余是数量相当的 FFN 层和 Mamba-2 层。摘要说准确率和同规模的开源 Transformer 相当或更好，推理速度最多是它们的 3 倍；3 倍是 8B 和 `Llama-3.1-8B` 比，输入 65536 个 token、生成 1024 个 token。
      - **Kimi Linear（2510.26692 v2）**：3 层 KDA 配 1 层 MLA，所有 MLA 层都不加位置编码（`NoPE`），位置信息交给 KDA 层；48B 总参、3B 激活。摘要说 KV cache 用量最多降低 75%，1M 上下文时解码吞吐最多到 6 倍（正文和全 MLA 比是 6.3 倍）。KDA 本身见「Delta rule 家族：DeltaNet、Gated DeltaNet 与 KDA」那一页。
      - **Qwen3-Next**：2605.08738（作者来自 Qwen 团队）介绍的 80B 模型是 48 层，36 层 Gated DeltaNet、12 层带输出门的 full attention，也是 3 : 1。输出门见「Gated attention 与 attention sink」那一页。

      full attention 层占的比例从 1/4（Kimi Linear、Qwen3-Next）到约 8%（Nemotron-H）不等。

      **追问：Mamba 混合模型做到了多大？** 2026 年的 2606.15007（`Nemotron 3 Ultra`）是 550B 总参、55B 激活的 MoE 混合 Mamba-Attention 模型，在 20T token 上预训练，再把上下文扩到 1M；摘要说推理吞吐最多是当前公开的最好的 LLM 的约 6 倍，准确率相当。
  - id: hyb-arch-ratio
    type: 概念
    q: 线性层和 full attention 层的配比怎么选？有哪些理论上的结论？
    a: |
      **系统的比较（2507.06457 v2）。** 作者在 340M 参数（20B token）和 1.3B 参数（100B token）两个规模上各训练 36 个模型，覆盖 6 种线性层（`HGRN`、RetNet、`GLA`、`HGRN-2`、DeltaNet、Gated DeltaNet）和线性 : full 为 24 : 1、12 : 1、6 : 1、3 : 1 与纯线性这几种配置。结论：

      - **单独最好不等于混合最好**：340M 时单独用 Gated DeltaNet 最好，混合以后，6 : 1 的 `HGRN-2` 超过了 Gated DeltaNet。
      - **召回靠 full attention**：语言建模基本不随配比变；召回随 full attention 层变多稳步上升，在 3 : 1 左右饱和。衰减固定的 RetNet 加了 full attention 层召回也接近 0。
      - **推荐**：论文强调选择性的门、分层的递推和受控的遗忘是混合模型好用的关键，推荐 `HGRN-2` 或 Gated DeltaNet、每 3 到 6 层线性层配 1 层 full attention；在 1.3B 的设置里召回接近 Transformer，KV cache 降到原来的 1/4 到 1/7。
      - **限定**：论文说对召回的这部分分析只能是观察性的，消融留给以后做。

      **理论。**

      - **2602.01763**：$L$ 步的序列函数复合是一种必须在一次前向里完成的多步推理任务。$L+1$ 层 full attention 就能做；而 $L-1$ 层 full attention、每层后面各跟 $2^{3L^2}$ 层线性 attention 的混合做不到，条件是头数、head 维度和精度的乘积不超过提示长度的一个很小的幂（定理 1.1）。论文说理论适用于所有能写成递推的线性层，举的例子有 Mamba 和 DeltaNet，也说这个任务是理论性的。
      - **2605.16640**：在一个合成的检索任务（按 parity 决定取哪个值）上，假设精度是常数，Gated DeltaNet 和 gated attention 的混合（Qwen3-Next 那一类）只需常数长度的 scratchpad，相当于 $O(1)$ 步思维链；纯 gated attention 至少要多项式长的 scratchpad，纯 Gated DeltaNet 没有类似的解法。

      两篇都只针对特定的合成任务：2602.01763 说明 full attention 层太少时，加很多线性层也补不上；2605.16640 说明混合模型可以比两种纯模型都强。两篇都没有给出实际该用多少层。

      **追问：3 : 1 以后 full attention 层还能怎样省？** 2026 年的 2608.30320 介绍的 `Qwen3.8-Flash-Next` 是 125B 总参、6B 激活的 MoE（另有 51B 参数的 n-gram 嵌入表放在加速器之外）。token 混合用 Gated DeltaNet 和 global attention 的层间混合，每 4 层里 1 层 full attention；继续预训练时，这些 full attention 层换成了稀疏 attention（`QSA`）。稀疏 attention 本身不在本页展开。

      **追问：混合模型的 massive activation 为什么集中在 full attention 层前面？** 2026 年的 2608.12149（v4）在 5 种线性 attention 架构、6 种混合配置上发现两种形态：紧挨在 full attention 层前面的尖峰，和穿过中间线性层的平台；v4 还说 12 个 1.2B 到 397B 参数的公开 checkpoint 里都有这种组织（v1 没有这一条）。full attention 越密，两种形态连得越紧，越接近普通 Transformer 的 massive activation。full attention 层输出门的那一面见「Gated attention 与 attention sink」那一页。
  - id: hyb-arch-kv
    type: 计算
    q: '24 层的模型，每层 8 个 KV head、head 维度 128、BF16、batch 1。（1）全 full attention、上下文 128K 时 KV cache 多大？（2）线性层和 full attention 层 3 : 1，线性层每层的状态是 16 个 $128 \times 128$ 的 FP32 矩阵：KV cache 和状态各多大，KV cache 省下多少？（3）把线性层换成窗口 4K 的 SWA 层呢？上下文到 1M 时三种设置又各是多少？'
    a: |
      （1）每层每个 token 存 K、V 各 $8 \times 128$ 个数，BF16 每个 2 字节，一共 $2 \times 8 \times 128 \times 2 = 4096$ 字节，也就是 4 KiB。128K 是 $2^{17}$ 个 token：

      $$
      24 \times 2^{17} \times 4\,\mathrm{KiB} = 12\,\mathrm{GiB}
      $$

      （2）每 4 层里最后一层是 full attention，24 层里有 6 层：KV cache 是 $6 \times 2^{17} \times 4\,\mathrm{KiB} = 3\,\mathrm{GiB}$，全 full attention 的 1/4，省下 75%。线性层 18 层，每层的状态 $16 \times 128 \times 128 \times 4$ 字节，也就是 1 MiB，一共 18 MiB，和上下文长度无关。

      （3）SWA 层只存最近 4K（$2^{12}$）个 token 的 KV，每层 $2^{12} \times 4\,\mathrm{KiB} = 16\,\mathrm{MiB}$，18 层 288 MiB。KV cache 是 3 GiB 加 288 MiB，约 3.28 GiB：

      $$
      1 - \frac{6 + 18/32}{24} \approx 72.7\%
      $$

      上下文到 1M（$2^{20}$）时，全 full attention 是 96 GiB；线性混合的 KV cache 是 24 GiB，省下的还是 75%，状态还是 18 MiB；SWA 混合是 24 GiB 加 288 MiB，约 24.28 GiB，省下约 74.7%。反过来，上下文不超过 4K 时，SWA 层和 full attention 层存的一样多，SWA 混合一点也不省。

      本页「图示」一节的读数就是这几个数。实际模型的 full attention 层可能用 MLA，线性层的状态大小也各不相同，要按各自的形状算。
  - id: hyb-arch-compare
    type: 对比
    q: '对照本页「图示」一节，配比都是 3 : 1：上下文 4K 时，线性混合和 SWA 混合的 KV cache 各省下多少？上下文拖到 1M 呢？差别从哪来？'
    a: |
      - **4K**：线性混合的 6 层 full attention 一共 96 MiB，全 full attention 是 384 MiB，省下 75.0%，另外 18 层线性层的状态是 18 MiB；SWA 混合的 KV cache 是 384 MiB，省下 0.0%：窗口 4K 盖住了整个上下文，SWA 层和 full attention 层存的一样多。
      - **1M**：线性混合是 24.00 GiB，省下 75.0%，状态还是 18 MiB；SWA 混合是 24.28 GiB，省下 74.7%，条里绿色的那一段（288 MiB）几乎看不见。

      **差别从哪来。** 两种混合的 full attention 层一样多、存的一样多（条里主色的那一段一样长），差别全在另一种层：线性层的状态大小固定，和长度无关；SWA 层存 $\min(W, T)$ 个 token 的 KV，上下文不超过窗口时和 full attention 一样，超过以后不再增长。所以线性混合在任何长度都省下 $r/(r+1)$，SWA 混合从 0 开始，随上下文变长趋近 $r/(r+1)$。

      图里只画了解码时的显存；两种混合在召回上谁好，图里看不出来。
  - id: hyb-arch-convert
    type: 开放
    q: 不从头训练，怎样把一个已有的 Transformer 转成混合模型？要决定哪些事？
    a: |
      **要决定的事。** 换成哪种线性层，保留多少层、哪几层 full attention，线性层的参数怎么初始化，用多少数据蒸馏，位置编码怎么处理。

      **保留哪几层（2512.20569）。** 最简单的做法是按固定配比均匀地留。这篇论文给每一层打分：在一个全是线性层的学生里只把这一层换回 softmax attention，短暂蒸馏，看和教师的 KL 降了多少；按分数选好层以后，再用 `RADLADS` 流程（attention 权重迁移、隐状态对齐、按 KL 的分布匹配，最后少量微调）蒸馏。摘要说这比按固定配比均匀插入线性层的启发式、以及依赖专门诊断数据集的方法都更有效。实验的教师是 `Qwen2.5-3B-Instruct` 和 `Llama-3.2-3B-Instruct`，选层的流程只用 5B 到 6B token。

      **数据量和位置编码（2601.22156）。** 论文说以前的转换方法要用很多数据（超过 10B token），转出来的混合模型长上下文表现也差。这篇论文的 `HALO` 流程把 `Qwen3` 系列转成 `HypeNet` 架构，只用 2.3B token，不到原来预训练数据的 0.01%；摘要说效果和原来的 Transformer 相当，长上下文表现和效率更好。`HypeNet` 的位置编码 `HyPE` 在线性层用 RoPE，在 attention 层不加位置编码（`NoPE`）。

      **位置信息。** Kimi Linear 的 MLA 层也不加位置编码，论文说位置信息和近因偏好都交给 KDA 层。Jamba 在 1.3B 模型、250B token 的消融里发现混合架构可能不需要显式的位置信息，作者推测是 Mamba 层提供了隐式的位置信息。

      **追问：混合模型里的线性层真的负责召回吗？** 2026 年的 2612.20573 测了 8 个蒸馏出来的 75% 混合 `Qwen3-4B`，以及预训练的 `Qwen3.5-4B` 和 `Granite-4.0-H-Micro`：把 softmax 层前缀的 KV cache 遮掉以后，所有模型单独的精确召回都降到 0，尽管 cache 完整时准确率很高。作者把这一现象归因于 75% 线性的混合模型里线性层「搭 softmax 的便车」（softmax free-riding），90% 线性的 Granite 还有耦合的路径依赖，另外还有相关 key 之间的串扰；论文为此提出了 `CW-KDN` 架构和 `FK2R` 蒸馏方法。

      **追问：转换时线性层的门怎么初始化？** 2026 年的 2606.16429（`Taylor-Calibrate`）说，直接把教师的 attention 投影拷进 Gated DeltaNet 学生，并没有给出新的衰减、写入和输出门的动态，转出来的模型常常起点很差，要花很多蒸馏 token 修初始化。这篇论文用教师 attention 的统计量（由 Taylor 展开引导）设定 value 投影、记忆的时间尺度、写入门和输出门，再逐层做一小步对齐。摘要说在 4 种教师设置和 3 种保留层的策略上，零样本的学生都强得多，一个代表性的消融里最多好 88 倍；达到同样的恢复目标，需要的训练 token 是直接转换的 1/9.2 到 1/4.9。
related: [linear-attention, mamba-ssm, deltanet-family, gated-attention]
papers:
  - { title: "Jamba: A Hybrid Transformer-Mamba Language Model", arxiv: "2403.19887", year: 2024 }
  - { title: "Jamba-1.5: Hybrid Transformer-Mamba Models at Scale", arxiv: "2408.12570", year: 2024 }
  - { title: "MiniMax-01: Scaling Foundation Models with Lightning Attention", arxiv: "2501.08313", year: 2025 }
  - { title: "Gemma 3 Technical Report", arxiv: "2503.19786", year: 2025 }
  - { title: "Nemotron-H: A Family of Accurate and Efficient Hybrid Mamba-Transformer Models", arxiv: "2504.03624", year: 2025 }
  - { title: "A Systematic Analysis of Hybrid Linear Attention", arxiv: "2507.06457", year: 2025 }
  - { title: "Short window attention enables long-term memorization", arxiv: "2509.24552", year: 2025 }
  - { title: "Kimi Linear: An Expressive, Efficient Attention Architecture", arxiv: "2510.26692", year: 2025 }
  - { title: "Distilling to Hybrid Attention Models via KL-Guided Layer Selection", arxiv: "2512.20569", year: 2025 }
  - { title: "Hybrid Linear Attention Done Right: Efficient Distillation and Effective Architectures for Extremely Long Contexts", arxiv: "2601.22156", year: 2026 }
  - { title: "A Provable Expressiveness Hierarchy in Hybrid Linear-Full Attention", arxiv: "2602.01763", year: 2026 }
  - { title: "SlimQwen: Exploring the Pruning and Distillation in Large MoE Model Pre-training", arxiv: "2605.08738", year: 2026 }
  - { title: "Provably Shorter Scratchpads in Hybrid DeltaNet-Attention Decoders", arxiv: "2605.16640", year: 2026 }
  - { title: "Nemotron 3 Ultra: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning", arxiv: "2606.15007", year: 2026 }
  - { title: "Taylor-Calibrate: Principled Initialization for Hybrid Linear Attention Distillation", arxiv: "2606.16429", year: 2026 }
  - { title: "Massive Activations in Hybrid Linear Attention Large Language Models: Pre-Attention Spikes and Inter-Spike Plateaus", arxiv: "2608.12149", year: 2026 }
  - { title: "On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability", arxiv: "2608.30320", year: 2026 }
  - { title: "Do Linear Layers Really Remember? Disentangling Recurrent Memory from Softmax Free-Riding in Hybrid LLMs", arxiv: "2612.20573", year: 2026 }
reviewed: false
updated: 2026-12-16
---
import Callout from '@/components/content/Callout.astro';
import HybridMemoryExplorer from '@/components/viz/HybridMemoryExplorer';

## 直觉

线性 attention、Mamba 和 delta rule 这一类层（本页统称线性层：token 混合的计算量随长度线性增长）把前文压进一个固定大小的状态，解码时每一步的计算和显存都和上下文长度无关；代价是状态装不下所有细节，要精确地找回很久以前的某个 token 就难。full attention 正好反过来：每个 token 的 K、V 都留着，召回精确，但 KV cache 和长度成正比。

混合架构把两种层交替堆叠：大部分层是线性层，每隔几层放一层 full attention。配比决定了有多少层要存随长度增长的 KV cache：线性 : full 是 3 : 1 时只有 1/4 的层要存。另一种「局部 + 全局」的混合把线性层换成只看最近 $W$ 个 token 的滑动窗口 attention（SWA），这种层的 KV cache 以窗口为上限。

<mark>线性 : full 是 $r : 1$ 时只有 $1/(r+1)$ 的层存随长度增长的 KV cache，KV cache 是全 full attention 的 $1/(r+1)$；SWA 层的 KV 以窗口为上限，上下文不超过窗口时一点也不省。召回要靠留下的 full attention 层，2507.06457 的实验里召回在 3 : 1 左右饱和。</mark>

## 图示

<HybridMemoryExplorer client:visible />

电脑上把鼠标移到层块、条或下面的读数上（手机上点一下），同一种层的层块、条里的一段和读数一起高亮。配比停在 3 : 1、上下文拖到 4K，再把另一种层切到 SWA 层：KV cache 和全 full attention 一样大；上下文拖到 1M，SWA 混合省下的比例接近线性混合。

## 推导

**配比和 KV cache。** $N$ 层的模型，线性 : full 是 $r : 1$，每 $r + 1$ 层里有一层 full attention（$N$ 是 $r + 1$ 的整数倍）。上下文是 $T$ 个 token 时，解码要存的是

$$
M = \frac{N}{r+1}\, T\, b + \frac{r N}{r+1}\, s
$$

$b$ 是一层 full attention 每个 token 的 K、V 字节数（GQA 时是 2 乘上 KV head 数、head 维度和每个数的字节数，见「MHA / MQA / GQA / MLA」那一页），$s$ 是一层线性层的状态字节数。全 full attention 是 $N T b$，第一项正好是 $N T b$ 的 $1/(r+1)$，所以 KV cache 省下 $r/(r+1)$：1 : 1 是 50%，3 : 1 是 75%，7 : 1 是 87.5%。第二项和 $T$ 无关，上下文越长，$M$ 越由第一项决定。

这是假设每层的 KV 一样大时的算术。Kimi Linear 也是 3 : 1，但它的 full attention 层是 MLA；摘要里「KV cache 用量最多降低 75%」是论文报告的结果，和这里按层数算出的 75% 不是同一个结论。

**SWA + global。** 把线性层换成只看最近 $W$ 个 token 的 SWA 层，这一层解码时只存这些 token 的 KV：

$$
M = \frac{N}{r+1}\, T\, b + \frac{r N}{r+1} \min(W, T)\, b
$$

$T \le W$ 时 SWA 层和 full attention 层存的一样多，KV cache 一点也不省；$T$ 远大于 $W$ 时第二项不再增长，省下的比例趋近 $r/(r+1)$，但始终达不到同样配比的线性混合（只算 KV cache）。Gemma 3（2503.19786）是这一类：每 5 层局部 attention（滑动窗口 1024 个 token）配 1 层 global attention，第一层是局部层。摘要说这样做是为了降低长上下文时会暴涨的 KV cache 显存；§5.2 的消融说改变这个配比对困惑度影响很小（Gemma 2 用的是 1 : 1）。

<Callout type="warn">
本页的图和计算都假设每层 full attention 的 KV 一样大、每层线性层的状态也一样大。实际模型的 full attention 层可能用 GQA 或 MLA，线性层的状态大小随 head 数和维度变，混合模型往往还带 MoE；算具体模型的显存要按各自的形状算。
</Callout>
```

写法上的几点（Global Constraints 之外的）：
- YAML 的普通标量里不能有「空格 + 冒号 + 空格」：`summary`、五条 `keyPoints` 和 `hyb-arch-kv`、`hyb-arch-compare` 的题干都含「3 : 1」这样的配比，所以用单引号括起来（单引号里的反斜杠原样保留，`\times` 不用转义）。演练时 `hyb-arch-kv` 的题干没加引号，构建报 YAML 错误。
- 标题、`summary`、`stats` 的标签是纯文字（D49），不能有未登记的全大写缩写，也不能用反引号，所以 `HGRN-2` 只在 `keyPoints` 和答案里（反引号）；xLSTM、RetNet 是大小写混写的架构名，照常写。
- 「线性」只指 token 混合的计算量：本页一开头说明「线性层」指线性 attention、Mamba、delta rule 这一类；KV cache 随长度的增长写成「和长度成正比」，不写「线性增长」。Mamba 不叫线性 attention，2602.01763 的「all linear attention variants … including Mamba」写成「论文说理论适用于所有能写成递推的线性层，举的例子有 Mamba 和 DeltaNet」。
- Kimi Linear 摘要的「KV cache 用量最多降低 75%」和本页按层数算的 3 : 1 → 75% 分开写：答案里照摘要写，推导里单独一段说明「不是同一个结论」（frontier 写作口径）。
- 2507.06457 的召回结论用正文 §4.3 的「在 3 : 1 左右饱和」，不用摘要里「particularly below a 3:1 ratio」那半句（和 §4.3 读起来相反）。论文自己说召回分析只能是观察性的，答案照写。
- Qwen3-Next 没有官方的 arXiv 技术报告：48 层 = 36 层 Gated DeltaNet + 12 层带输出门的 full attention 引自 2605.08738（作者来自 Qwen 团队，§4.1），不写激活参数（名字是 A3B，表 6 写的是 3.8B）。
- 2512.20569 的「选层只用 5B 到 6B token」是这篇论文自己的说法；2601.22156 的表 1 给它记的是 25B，两篇算的不是同一样东西，页面只用前者。
- 单一设置的数带设置：Nemotron-H 的 3 倍是 8B 对 `Llama-3.1-8B`、输入 65536 生成 1024；Jamba 的 4GB 对 32GB 是 256K 上下文、16 bit；Kimi Linear 的 6 倍是 1M 上下文（正文 6.3 倍）；2507.06457 的「召回接近 Transformer、KV cache 降到 1/4 到 1/7」是 1.3B 的设置。
- 2608.12149 的「12 个公开 checkpoint」只在 v3、v4 里，答案写明 v4、v1 没有这一条。
- 2026 年 6 月以后的五篇只在追问里：2606.15007（`hyb-arch-why`）、2608.30320 和 2608.12149（`hyb-arch-ratio`）、2612.20573 和 2606.16429（`hyb-arch-convert`）。`Qwen3.8-Flash-Next`、`Nemotron 3 Ultra` 不进图、图注和正文。
- `hyb-arch-compare` 只比图里画的显存（读数、条的长短），最后一句说明召回在图里看不出来。

- [ ] **Step 4: 词表**

`src/data/glossary.ts`，在词表最后一条（Task 6 加的 `TTT`）后面：

原文：

```ts
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

改成：

```ts
    {
      term: 'SWA',
      full: 'Sliding Window Attention',
      zh: '滑动窗口注意力',
      desc: '每个 token 只和最近的 W 个 token 做 attention，解码时每层只存这 W 个 token 的 KV，显存有上限；常和看全部上下文的 global attention 层交替，比如 Gemma 3。',
      topic: 'hybrid-architectures',
    },
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

- [ ] **Step 5: linear-attention、mamba-ssm、deltanet-family 的指向和 `related`**

`src/content/topics/architectures/linear-attention.mdx`：

原文：

```mdx
related: [mamba-ssm, deltanet-family]
```

改成：

```mdx
related: [mamba-ssm, deltanet-family, hybrid-architectures]
```

`src/content/topics/architectures/linear-attention.mdx`，`linattn-recall` 的补救办法：

原文：

```mdx
      - **和少量 full attention 混合**：大部分层用线性 attention 层，留几层 full attention 负责精确召回。
```

改成：

```mdx
      - **和少量 full attention 混合**：大部分层用线性 attention 层，留几层 full attention 负责精确召回，配比怎么选见「混合架构：线性层与 attention 层怎么配比」那一页。
```

`src/content/topics/architectures/mamba-ssm.mdx`：

原文：

```mdx
related: [linear-attention, deltanet-family]
```

改成：

```mdx
related: [linear-attention, deltanet-family, hybrid-architectures]
```

`src/content/topics/architectures/mamba-ssm.mdx`，`mamba-limits` 里「混合」那一条的结尾（这一行里只出现一次）：

原文：

```mdx
用多少 attention、放在哪里，是混合架构要回答的问题。
```

改成：

```mdx
用多少 attention、放在哪里，是混合架构要回答的问题，见「混合架构：线性层与 attention 层怎么配比」那一页。
```

`src/content/topics/architectures/deltanet-family.mdx`：

原文：

```mdx
related: [linear-attention, mamba-ssm]
```

改成：

```mdx
related: [linear-attention, mamba-ssm, hybrid-architectures]
```

`src/content/topics/architectures/deltanet-family.mdx`，推导「门」一段的最后一行：

原文：

```mdx
门作用在写入之前，所以本页图里新写的 $v_1'$ 不衰减。KDA 的 chunkwise 算法把这个转移看成一种受约束的 `DPLR`（对角加低秩）矩阵（2510.26692 §6.2）。
```

改成：

```mdx
门作用在写入之前，所以本页图里新写的 $v_1'$ 不衰减。KDA 的 chunkwise 算法把这个转移看成一种受约束的 `DPLR`（对角加低秩）矩阵（2510.26692 §6.2）。Kimi Linear 怎样把 KDA 层和 MLA 层按 3 : 1 混合，见「混合架构：线性层与 attention 层怎么配比」那一页。
```

- [ ] **Step 6: gated-attention（已审）的指向和 `related`**

只加一个括号和一项 `related`，`reviewed: true`、`updated: 2026-12-15` 不动；`gated-attention` 第 46 行 Qwen3-Next 那一句不加链接（已审页面改得越少越好）。

`src/content/topics/transformer/gated-attention.mdx`，2608.12149 那一条的结尾（这一行里只出现一次）：

原文：

```mdx
平均下游准确率就相对下降 21.9% 到 63.6%；
```

改成：

```mdx
平均下游准确率就相对下降 21.9% 到 63.6%（混合架构本身见「混合架构：线性层与 attention 层怎么配比」那一页）；
```

`src/content/topics/transformer/gated-attention.mdx`：

原文：

```mdx
related: [attention-basics, qk-norm, glu-ffn]
```

改成：

```mdx
related: [attention-basics, qk-norm, glu-ffn, hybrid-architectures]
```

`tests/e2e/gated-attention.spec.ts` 没有断言 `related`，不用改。

- [ ] **Step 7: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/hybrid-architectures.spec.ts tests/e2e/linear-attention.spec.ts tests/e2e/mamba-ssm.spec.ts tests/e2e/deltanet-family.spec.ts tests/e2e/gated-attention.spec.ts tests/e2e/glossary.spec.ts`
Expected：`58 page(s) built`；`74 passed`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 8: README**

`README.md`，联动 key 清单，在 mlp-backprop 那一段前面（Task 6 加的 deltanet-family 一段后面）：

原文：

```markdown
mlp-backprop 的计算图节点
```

改成：

```markdown
hybrid-architectures 的 `full`（可调图里 full attention 的层块、条里主色的一段和第一行读数）、`state`（线性层的层块和第二行读数）、`window`（SWA 层的层块、条里绿色的一段和第二行读数），这一页没有手撕，联动只在图里；mlp-backprop 的计算图节点
```

「现有的解法」那一句不改（这一页没有 Python）。

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  81 passed (81)`、`Tests  579 passed (579)`（本任务不加单元测试）；pytest `375 passed`；`58 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`733 passed`、`11 skipped`（本页的 spec 12 个，`samples.spec.ts` 按页面数多 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 75、对比 45、计算 41、开放 50、手撕 37，共 248 题。

Run: `grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色" src/content/topics/architectures solutions/architectures | grep -v "/moe"`
Expected：没有输出。

Run: `grep -nwE "LBL|EP|SAE|GDN|HLA|dLLM|MDLM" src/content/topics/architectures/hybrid-architectures.mdx src/content/topics/architectures/deltanet-family.mdx src/content/topics/architectures/linear-attention.mdx src/content/topics/architectures/mamba-ssm.mdx | grep -v "{ title:"`
Expected：没有输出。

四页按 id 引用的论文都在 `papers` 里、`papers` 按 id 排好序，2026 年 6 月以后的 id 只出现在答案里（命令同 Task 2 Step 11，`f` 依次取四页）：

```bash
for f in src/content/topics/architectures/hybrid-architectures.mdx src/content/topics/architectures/deltanet-family.mdx src/content/topics/architectures/linear-attention.mdx src/content/topics/architectures/mamba-ssm.mdx; do
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
done
```

Expected：每页两行，`<文件名> [] [] True` 和 `[]`。本页答案里 2026 年 6 月以后的 id 都在以「**追问」开头的段落里（人工看一遍 `hyb-arch-why`、`hyb-arch-ratio`、`hyb-arch-convert`）。

- [ ] **Step 10: 量公式**

`npm run build && npx astro preview --port 4399 --host 127.0.0.1`（另开一个终端），然后在仓库根目录就地运行：

```bash
for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs architectures/hybrid-architectures/; done
```

Expected：1280 一行 `tables=[] displays=4 cut=0 minDisplaySlack=461`；390 一行 `pageOverflow=0 scrollingDisplays=0`。本页没有维度表。演练时量到的每个公式的余量：推导里的两个 1280 上 554、461px，390 上 144、51px；答案里的两个 1280 上 523、546px，390 上 113、136px。

- [ ] **Step 11: 人工看一遍**

预览还开着，打开 `http://127.0.0.1:4399/architectures/hybrid-architectures/`。四种组合都看一遍（1280 亮、1280 暗、390 亮、390 暗）：
- 图的上面一行是 24 个层块：3 : 1 时每 4 块里第 4 块是主色（full attention），其余是紫色（线性层）；下面两根条，第一根是全 full attention 的 KV cache（12.00 GiB），第二根只有左边四分之一是主色。三行读数的数是主色；滑块下面的说明写着「示意」。
- 把另一种层切到 SWA 层：层块变成绿色和主色，第二根条在主色后面多出一小段绿色；上下文拖到 4K，第二根条变满，读数 0.0%；拖到 1M，读数 74.7%，绿色那一段几乎看不见。
- 鼠标移到主色的层块上：所有 full attention 层块、第二根条主色的一段和第一行读数一起高亮；移到第二行读数上：线性层（或 SWA 层）的层块一起高亮。
- `hyb-arch-compare` 的题干以「对照本页「图示」一节，」开头，下面有「↑ 回看图示对比」；推导的两个公式没有被截断，390 宽时也不横向滚动。
- 正文里的 SWA 有词表的弹出说明，弹出框里没有「详解」链接。
- 模块页 `/architectures/` 有七张卡片，本页排第七，写「5 道面试题」，没有「含手撕」；linear-attention、mamba-ssm、deltanet-family 和 `/transformer/gated-attention/` 的「相关知识点」有本页，各有一句指向本页。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出（没停掉就按查到的 PID 停）。

- [ ] **Step 12: 提交**

```bash
git add tests/e2e/hybrid-architectures.spec.ts src/content/topics/architectures/hybrid-architectures.mdx src/content/topics/architectures/linear-attention.mdx src/content/topics/architectures/mamba-ssm.mdx src/content/topics/architectures/deltanet-family.mdx src/content/topics/transformer/gated-attention.mdx src/data/glossary.ts README.md
git commit -m "feat: hybrid-architectures topic with the ratio of linear to full attention layers, local and global attention, the decode memory arithmetic and converting a Transformer into a hybrid, E2E; register SWA; link it from linear-attention, mamba-ssm, deltanet-family and gated-attention"
```

---

## 依赖已有页面的原文

下面 8 条原文在 7b 开始以前就在仓库里（第 1 批、5d、6a–6c、7a 写的），一共用了 18 次：README 里 11 次，`src/data/glossary.ts` 里 4 次，`tests/e2e/hyper-connections-attnres.spec.ts` 里 1 次，gated-attention 里 2 次。计划作者在 `main` 的 `0f76e56`（7a 合并、审核修正和终审修正都做完）上逐条确认过，每条都恰好出现一次。同一条原文用了几次的（README 的三条、词条列表的末尾），每次插入以后原文还是恰好一次、位置不变，后面的任务照样对得上。

`main` 在 7b 开始前还可能有只改措辞的提交。开始前在本分支上跑一遍，每行都应该打印 `1`：

```bash
grep -cF '  - `MlpBackpropStepper`（' README.md
grep -cF 'mlp-backprop 的计算图节点' README.md
grep -cF '、`coding/mlp_backprop.py`（NumPy' README.md
python3 -c 'print(open("src/data/glossary.ts", encoding="utf-8").read().count("  ],\n  ignore: [\x27KB\x27, \x27MB\x27, \x27GB\x27, \x27TB\x27],"))'
grep -cF "      desc: 'Kimi Linear 提出的线性注意力，在 Gated DeltaNet 的基础上用了更细粒度的门控；Kimi Linear 把 KDA 层和 MLA 层按 3:1 交替。'," src/data/glossary.ts
python3 -c 'print(open("tests/e2e/hyper-connections-attnres.spec.ts", encoding="utf-8").read().count("test(\x27HC and MSAR are explained on this page, KDA has no page of its own, LN points to the norm placement page\x27, async ({ page }) => {\n  await page.goto(URL);\n  for (const id of [\x27#gl-hc\x27, \x27#gl-msar\x27, \x27#gl-kda\x27]) {\n    await expect(page.locator(id)).toHaveCount(1);\n    await expect(page.locator(`${id} .gl-pop__link`)).toHaveCount(0);\n  }\n"))'
grep -cF '平均下游准确率就相对下降 21.9% 到 63.6%；' src/content/topics/transformer/gated-attention.mdx
grep -cF 'related: [attention-basics, qk-norm, glu-ffn]' src/content/topics/transformer/gated-attention.mdx
```

有一条打印 `0`（或大于 `1`）时，按下面对应的一条处理：意思不变、位置不变，只把原文换成文件里现在的写法；改了什么记进「7b 决定」。`related` 一行对不上时（别的提交加了知识点），在当时的列表末尾加上本计划要加的知识点，并确认不超过 8 个。

1. **README 图组件清单**（Task 1、3、5、7）：四条新的组件说明都加在 `MlpBackpropStepper` 那一条前面（清单里最后一个图组件），按 Task 1、3、5、7 的顺序。对不上时，加在清单最后一条图组件的前面。
2. **README 联动 key 清单**（Task 2、4、6、8）：都加在「mlp-backprop 的计算图节点」前面（清单里最后一个页面），按 Task 2、4、6、8 的顺序。对不上时，加在清单最后一个页面的前面，句号不动。
3. **README「现有的解法」**（Task 2、4、6）：都加在 `、`coding/mlp_backprop.py`（NumPy` 前面（7a 加的 `architectures/moe_fine_grained_shared.py` 后面）。对不上时，加在最后一个 `architectures/` 解法的后面。
4. **`src/data/glossary.ts` 词条列表的末尾**（Task 4、6、8）：`SSM`、`SSD`（Task 4）、`TTT`（Task 6）、`SWA`（Task 8）依次加在词条数组的最后一条后面、`],` 之前。`ignore` 那一行变了时，同样加在数组的 `],` 前面；某个缩写已经登记时不重复加，只确认它的 `topic` 是本计划写的那一页。
5. **`src/data/glossary.ts` 的 `KDA` 一条**（Task 6，7a 之前登记的）：在 `desc` 那一行后面加 `      topic: 'deltanet-family',`。`desc` 被改写时，同样加在这一条的 `desc` 后面（只要求 `KDA` 有这个 `topic`）。
6. **hyper-connections-attnres 的 spec 里 `KDA` 的断言**（Task 6，6a 写的，页面 `reviewed: true`）：换成 Task 6 Step 11 的「改成」。测试名或循环被改写时，只做两件事：把 `#gl-kda` 从「没有详解链接」的列表里拿出来，另加一条断言 `#gl-kda .gl-pop__link` 的 `href` 以 `/architectures/deltanet-family/` 结尾。页面本身不改。
7. **gated-attention 2608.12149 那一条**（Task 8，`reviewed: true`）：在「相对下降 21.9% 到 63.6%」后面、分号前面加括号「（混合架构本身见「混合架构：线性层与 attention 层怎么配比」那一页）」。这一句被改写时，加在讲 2608.12149 的那一句的句末（`hybrid-architectures.spec.ts` 只查 gated-attention 页面里有这个标题）。
8. **gated-attention 的 `related`**（Task 8，`reviewed: true`）：末尾加 `hybrid-architectures`。

另外 12 处原文是本计划前面的任务写的，照抄前面的任务就一定对得上：linear-attention 的 `related`（Task 4、6、8）和 Task 4、6、8 各一句，mamba-ssm 的 `related`（Task 6、8）和 Task 6、8 各一句，deltanet-family 的 `related` 和一句（Task 8）。

## 已知的取舍

- **对比题（Design decision 3，E12）。** mamba-ssm、hybrid-architectures（都是 Explorable）也各写了一道对比题，照 6a–7a 的做法。用户不同意时，把 `mamba-compare`、`hyb-arch-compare` 的 `type` 改成「概念」、题干去掉「对照本页「图示」一节，」，两个 spec 里 `.qi__fig` 和 `data-type="对比"` 的计数改成 0；题库变成概念 77、对比 43。
- **hybrid-architectures 没有手撕（Design decision 7）。** D 表里手撕是可选的；图的显存公式已经由 10 个单元测试精确锁定，再写一份 Python 只是重复。模块页的卡片不写「含手撕」，首页「手撕代码」的卡片 Task 8 不变。用户想要的话，可以另开一个任务写 `hybrid_memory.py`（公式和 `src/lib/hybrid-memory.ts` 一样）。
- **改了已审页面的 spec。** `KDA` 有了 `topic` 以后，hyper-connections-attnres（`reviewed: true`）上 `KDA` 的弹出框出现「→ 详解」；页面不改，只改 spec 里原来断言「没有详解链接」的一条（Design decision 10）。
- **Qwen3-Next 的配比来自 2605.08738。** Qwen3-Next 没有官方的 arXiv 技术报告；hybrid-architectures 的 keyPoints 和 `hyb-arch-why` 写「据 2605.08738」，并注明作者来自 Qwen 团队。gated-attention 第 46 行讲 Qwen3-Next 的那一句不加链接（前沿文件说是可选的）。
- **2507.06457 的「3 : 1」两种说法。** 摘要说召回「particularly below a 3:1 ratio」时明显上升，§4.3 说召回「saturates around 3:1」；页面用 §4.3 的说法，并照 §4.3 写明作者说这些分析「只能是观察性的」。
- **KDA 论文的记号是转置的。** 四页的状态都是 $d_v \times d_k$、读出 $S q$；2510.26692 和 2605.22791 写的是 $d_k \times d_v$。deltanet-family 的 `Callout`、`kda_step` 的注释和 `test_the_closed_forms_and_the_transposed_kda_paper_form` 都交代了这一点。
- **四张图都是示意（E13）。** linear-attention、deltanet-family 的玩具是 8 个 token、3 个正交的 key，门的数是随手取的；mamba-ssm 是一个通道、状态维度 1；hybrid-architectures 是 24 层的玩具模型，形状不对应哪个真实模型，没有做前沿文件建议的模型预设（Design decision 7）。图里的数都按公式精确算出（`src/lib/`），图注写「示意」。
- **2026 年 6 月以后的论文只读了摘要（Design decision 16）。** 15 篇都只在面试追问里，措辞照摘要；Kimi Linear 的「最多降低 75%」是摘要的话，页面另外用一段说明它和「3 : 1 时 1/4 的层存 KV」不是同一个结论。
- **推理部署（inference）、长上下文（long-context）、位置编码等模块和 7c 的稀疏 attention 页面还不存在。** 本计划的新页面只写事实，不指向它们（Design decision 14）。
- **演练的日志和本计划的备份在同一个目录。** `.superpowers/sdd/7b-logs/` 里已经有计划作者的日志和快照；执行时的备份文件名（`*.py.bak`、`*.ts.bak`）和它们不冲突。

## Self-review

- **覆盖：** 前沿文件 D 表第 4–7 行的知识点、order、图、手撕、题数都有对应的任务（Task 1–8）；D 节之后「7b」一条的反向链接（gated-attention）和建议的 `related` 都在 Task 8 的「已有页面的指向和 `related`」一步里（`sparse-attention` 是 7c 的页面，先不放）；缩写（登记 `SSM`、`SSD`、`TTT`、`SWA`，`KDA` 加 `topic`；不写 `GDN`、`HLA`、`LBL`、`EP`、`dLLM`、`MDLM`）在 Task 4、6、8 和每个页面任务的完整检查里；写作口径（「线性」的意思、Mamba 和线性 attention 是对偶、Kimi Linear 的 75% 和 1/4 分开、总参和激活参数都写、单一设置写明设置）在 Design decision 11 和四页的内容里；[记忆] 的配置数字都在「核对过的数字」里。
- **占位：** 计划里没有「TBD」「待补」；每个新文件都给了完整内容，每处修改都有原文和改成。
- **一致性：** 联动 key 在图（`src/lib/`、组件）、单元测试、解法的 `@hl`、MDX 的维度表和图注、E2E、README 里写法一致（`pair`、`state`、`chunk`；`mask`、`scan`、`zoh`；`erase`、`decay`、`channel`；`full`、`state`、`window`）。TS 和 Python 是同一组规则，测试锁定的数字相同：36 / 36 / 0 / 20 对和 0 / 0 / 36 / 16 对；$a_4 = 0.368$、$\bar b_4 = 1.264$、$L_{81} = 0.082$；四个 4 × 3 的状态（读 $k_1$ 得到 $v_1 + v_1'$、$v_1'$、$v_1'$、$v_1'$）。hybrid-architectures 的读数只在 TS 里（12 GiB、3 GiB、18 MiB、288 MiB、75.0%、72.7%、74.7%）。
- **数字：** 每个任务的 Vitest、pytest、页面、E2E、题库数字和「预期的数字」一节一致，增量逐个任务对过（8 + 8 + 11 + 10 个单元测试，16 + 11 + 15 个 pytest，linear-attention、mamba-ssm 各 16 个 E2E、deltanet-family 18 个、hybrid-architectures 14 个，5 + 5 + 6 + 5 道题）。
- **重放：** 计划的文字在 `0f76e56` 的一份新副本上从 Task 1 重放到 Task 8，最后的 tree 和演练树逐字节相同（见「7b 决定」）。
