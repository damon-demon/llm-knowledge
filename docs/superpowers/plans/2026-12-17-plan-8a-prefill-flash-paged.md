# Plan 8a：Prefill 与 decode、FlashAttention、PagedAttention Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 第二阶段第 5 批（inference 模块，D61）的第一份计划。inference 模块在 `src/content/modules.yaml` 里已经有了，但还没有知识点；8a 写它的前三页：prefill 与 decode、FlashAttention、PagedAttention，共 17 题。另外按前沿文件 D 节之后「8a」一条，从已审的 attention-variants、attention-basics 和第 3 批的 test-time-scaling 各加一句指过来（D61：`rope` 不改）。

本计划登记五个缩写：`TTFT`、`TPOT`、`SLO`（`topic: 'prefill-decode'`，Task 2）、`HBM`、`SRAM`（`topic: 'flash-attention'`，Task 4），并给已有的 `KV` 加上 `topic: 'prefill-decode'`。做完以后 inference 模块有 3 个知识点、17 道题。约定见 `.superpowers/sdd/batch1-conventions.md`；本计划的决定追加在那里的「8a 决定」一节（计划作者已经先写好了一版，执行时按实际情况更新）。本计划写成后放在 `docs/superpowers/plans/2026-12-17-plan-8a-prefill-flash-paged.md`。

| 知识点 | order | 图 | 手撕 | 题数 |
|---|---|---|---|---|
| `prefill-decode`（Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT） | 1 | Explorable（`PrefillDecodeExplorer`，示意，硬件数字是假设）：一个 8B 级的稠密 GQA 模型（32 层、8 个 KV head、head 维度 128、BF16）在一张假设的 GPU（带宽 4 TB/s、算力 600 TFLOPs/s、显存 80 GiB，拐点 150 FLOPs/字节）上，滑块是 batch（1 到 256）和上下文长度（1K 到 128K）。上面四根条是 decode 一步里线性层和 attention 各自的读写和计算，下面两根是一个请求单独 prefill 的读写和计算；读数是算术强度、TPOT、吞吐、KV 总量（`kvCacheBytes`）和装不装得下、TTFT | 必做，NumPy：`prefill_decode.py`（`prefill`、`decode_step`、`incremental_decode`、`kv_cache_bytes`、`decode_arithmetic_intensity`、`decode_step_time`） | 6 |
| `flash-attention`（FlashAttention 1/2/3：分块、online softmax 与 split-KV） | 2 | Stepper（`FlashAttentionStepper`，6 步，示意）：8 个 token、块长 2、head 维度 2。① 标准实现把 S、P 写进 HBM（读写 320 个数）；② 一个 Q 块和一个 K、V 块在 SRAM 里，每行的 $m$、$\ell$；③ $m$ 变大时 rescale；④ causal 时跳过对角线以上的 6 块（读写 120 个数）；⑤ FlashAttention 和 FlashAttention-2 的循环顺序（O 写回 16 次对 4 次）；⑥ decode 的 split-KV，4 段按 logsumexp 合并 | 必做，NumPy：`flash_attention.py`（`kv_block_count`、`flash_attention_forward`、`merge_partials`） | 6 |
| `paged-attention`（PagedAttention：分页的 KV cache、块表与写时复制） | 3 | Compare（`PagedKvPanel`，三个面板，示意）：同样三个 7 个 token 的序列放进 8 块 × 4 槽的显存。连续按最大长度 10 预留（存了 KV 的 21 个槽，内部碎片 9、外部碎片 2）、分页（21 个，每个序列最后一块空 1 个槽，空闲 2 块）、分页加写时复制（C 从 B fork，17 个，复制 1 次，空闲 3 块）；维度表 3 行 × 4 列 | 必做，NumPy：`paged_attention.py`（`BlockAllocator` 的 `allocate`、`append_token`、`fork`、`free`，`paged_attention`） | 5 |

**Architecture:**
- **Task 1、3、5 是三张图，各排在用它的知识点之前。**
  - 数据和几何放在 `src/lib/`，是纯函数，用 Vitest 测；组件用 `renderToStaticMarkup` 测。
  - `PrefillDecodeExplorer` 是 Explorable（`client:visible`），画图的是命名导出的 `PrefillDecodePlot({ B, T })`；`FlashAttentionStepper` 是 Stepper（`client:visible`），画图的是命名导出的 `FlashFigure({ step })`；单元测试直接渲染这两个，不经过滑块和按钮。`PagedKvPanel` 是 Compare 面板里的静态组件（构建时渲染，不加 `client:` 指令），按 `kind` 画一个面板。
- **Task 2、4、6 各写一个知识点：** 解法和 pytest（`solutions/inference/`，Task 2 新建这个目录）、内容（MDX，`src/content/topics/inference/`，Task 2 新建）、E2E，以及已有页面的指向和 `related`。代码里带 `@hl` 的行和图联动。
- **模块从 0 页变成 3 页：** Task 2 写完第一页以后，构建多出模块页 `inference/`（61 → 63 页），首页「推理优化」的卡片从灰色的「待补充」变成链接；模块页、首页、`samples.spec.ts`、`smoke.spec.ts` 都按 `src/content` 自动算，不用改。`solutions/inference/` 的解法从 `solutions/transformer/attention_basics.py` 导入 `causal_mask`、`sdpa`：`pytest.ini` 的 `pythonpath` 已经有 `solutions/transformer`，只改注释。
- **已有页面只加指向、改 `related`：** 一共 27 处「原文 / 改成」。18 处的原文在 8a 之前就有，锚在 11 个位置上：README 的三个固定位置（图组件清单、联动 key 清单、现有的解法）各用 3 次，`src/data/glossary.ts` 的词条列表末尾用 2 次，README 的 `pythonpath` 一句、`KV` 词条、attention-variants 的一句、test-time-scaling 的一句、`tests/e2e/glossary.spec.ts` 的 `TERMS`、`pytest.ini` 的注释、attention-basics 的一句各用 1 次。另外 9 处的原文是本计划 Task 2、4 写的（prefill-decode、flash-attention 的 `related` 和一句，两页 spec 里 `#related` 的断言）。前一类在末尾「依赖已有页面的原文」一节逐条列出，每条都给了对不上时怎么办；不锚在 7c 的页面上。`src/styles/viz.css` 另有 3 处「末尾追加」（Task 1、3、5），不用原文。
- **缩写和 `related` 在用到的那个任务里补齐。** 构建检查 `related` 必须双向、指向的知识点必须存在，所以每个任务把两边一起改；反向链接排在新页面写好以后（Task 4 的 Step 10、Task 6 的 Step 9 都在写页面那一步之后），否则构建会因为 `related` 指向不存在的页面而失败。

**Tech Stack:**
- Astro 7.5（static）+ MDX、React 19（`@astrojs/react`）
- Vitest 4（`react-dom/server` 的 `renderToStaticMarkup`）、Playwright
- Python 3.12+ / pytest 9。三个解法都用 NumPy（已经是依赖）；`prefill_decode.py`、`flash_attention.py`、`paged_attention.py` 都从 `attention_basics` 导入 `sdpa`（前两个还导入 `causal_mask`）做 attention 或对照。
- 不新增依赖

**相关文档：**
- Spec：`docs/superpowers/specs/2026-12-14-llm-interview-review-site-design.md`。主要看 §3 里 inference 那一行、§5.2 头部字段、§5.3 手撕代码、§7.2 交互组件（Explorable、Stepper）、§7.3 对比规则、§7.4 联动、§9 准确性、§10 质量检查。
- 前沿检索：`.superpowers/sdd/phase2-batch5-frontier.md`。相关的条目：
  - A 节：A1 prefill-decode、A2 flash-attention、A3 paged-attention，以及它们引用的 B、C 条目（B8 AbridgeKV、B10 MpFA、B18 Gemma 4 的 K = V、B19 Elastic KV、B26 P-Cast、B29 KVSeal）。
  - D 节：表格的第 1–3 行和表格之后的说明（E11 可建性核对里三页的论文清单、8a 的反向链接、建议的 `related`、题目 id 前缀 `prefill-`、`flash-attn-`、`paged-`、解法文件名和跨目录的导入、要登记和不要写的缩写、可复用的图元、写作口径、要核对的 [记忆] 条目）。
  - E 节（D61：全部按建议执行，下面三条除外）：E2（KV cache 基础并入 prefill-decode）、E3（和 long-context、hardware 的边界）、E4、E10（已审页面只加一句）、E5（缩写）、E11、E15（2026 年 6 月以后的论文只放面试追问）、E12（对比题）、E13（示意数据和假设的硬件数字）。D61 的偏离：`rope` 不改；`EP` 由 8d 登记，8a 不登记；激活稀疏留给 8d 的 weight-quantization 做追问。
- 第 1 批约定和 5a–7c 的决定：`.superpowers/sdd/batch1-conventions.md`（4a 终审的措辞、「5c 审核后确认的事实」里的公式宽度规则、「6a」「6b」「6c」「7a」「7b 审核后确认的事实」、「7c 决定」，以及控制方在 7c 合并时追加的「7c 审核后确认的事实」）。
- 上一份计划：`docs/superpowers/plans/2026-12-17-plan-7c-sparse-diffusion-looped.md`，格式和检查顺序与本计划一样。
- 内容范例：`src/content/topics/architectures/looped-transformers.mdx`（Compare + 维度表）、`src/components/viz/KvCacheExplorer.tsx` 和 `src/lib/kv-cache.ts`（Explorable 的写法、`kvCacheBytes`）、`src/components/viz/Stepper.tsx` 和 `src/components/viz/RemaskStepper.tsx`（Stepper 的写法）、`src/components/compare/Compare.astro`、`solutions/transformer/attention_basics.py`（三个解法的对照）、`src/content/topics/transformer/attention-variants.mdx`（KV cache 的计算题，Task 2 的测试用同一个数）。

**前置条件和分支：** 7c（`plan-7c-sparse-diffusion-looped` 分支上的 6 个任务和审核修正）已经合进 `main`（`3769f43`）；本计划提交在 `plan-8a-prefill-flash-paged` 分支上（控制方从 `main` 建），执行也在这个分支上。开始前确认：

```bash
git switch plan-8a-prefill-flash-paged
test -f docs/superpowers/plans/2026-12-17-plan-8a-prefill-flash-paged.md && test -f docs/superpowers/plans/2026-12-17-plan-7c-sparse-diffusion-looped.md && test ! -e src/content/topics/inference && test ! -e solutions/inference && grep -q "^- id: inference$" src/content/modules.yaml && grep -q "^title: SDPA 与 causal mask$" src/content/topics/transformer/attention-basics.mdx && grep -q "^title: MHA / MQA / GQA / MLA$" src/content/topics/transformer/attention-variants.mdx && grep -q "^title: Test-time compute scaling：顺序、并行与搜索$" src/content/topics/reasoning/test-time-scaling.mdx && grep -q "^def causal_mask" solutions/transformer/attention_basics.py && grep -q "^def sdpa" solutions/transformer/attention_basics.py && grep -q "^pythonpath = solutions/alignment-rl solutions/transformer$" pytest.ini && grep -q "^export function kvCacheBytes" src/lib/kv-cache.ts && ! grep -q "term: 'TTFT'\|term: 'TPOT'\|term: 'SLO'\|term: 'HBM'\|term: 'SRAM'" src/data/glossary.ts && echo "ready for plan 8a"
```

Expected：打印 `ready for plan 8a`。没有打印就停下，找控制方确认分支。然后按末尾「依赖已有页面的原文」一节的检查命令逐条确认；有对不上的，按那一节的说明处理。

## Design decisions

1. **任务顺序和 order。** `PrefillDecodeExplorer`（Task 1）→ prefill-decode（2）→ `FlashAttentionStepper`（3）→ flash-attention（4）→ `PagedKvPanel`（5）→ paged-attention（6）。order 按前沿文件 D 表：1、2、3（E6：prefill-decode 定义 TTFT / TPOT、算术强度和「decode 受带宽限制」，后面每一页都引用）。prefill-decode 在 Task 2 时 `related` 是空的，Task 4、6 各加一页；flash-attention 在 Task 4 时 `related: [prefill-decode]`，Task 6 加 paged-attention。
2. **2026 年 6 月以后的论文（arXiv 编号 2606 起）严格只放进面试追问（D36、E11、E15）。**
   - 它们不出现在 keyPoints、stats、summary、正文的 `Callout`、「直觉」「推导」、图注和图里的文字里（D39）；只在题目答案里以「**追问：…**」开头的段落里出现，写成「2026 年的 2608.23658」，限定词照搬摘要（「摘要说」「认为」），单作者写明「单作者」，摘要没写的设置写明「没写」。本计划用到的：prefill-decode 的 2608.23658（单作者）、2610.20641；flash-attention 的 2606.06521（单作者）、2609.33135（v2）；paged-attention 的 2611.23035（单作者）、2611.40469。
   - 2603.05451（FlashAttention-4）早于 2026 年 6 月，读了全文，可以进正文；照年份规则写 `year: 2026`。Flash-Decoding 是博客（2023 年 10 月），按 `url` 条目放进 `papers`（不算 arXiv id）。
3. **对比题：三页各一道（E12）。** `paged-compare` 是 Compare 页的；`prefill-compare`（Explorable：同一个模型在 decode 一步和 prefill 一个请求时，读写和计算各多大、受什么限制）和 `flash-attn-compare`（Stepper：标准实现、分块、causal 跳块、两种循环顺序的读写和写回次数）是 Explorable 和 Stepper 页的，照 6a–7c 的做法。题干都以「对照本页「图示」一节，」开头，只比图里画出来的东西。**要用户在批次审核时确认 `prefill-compare` 和 `flash-attn-compare`**：不同意的话改成「概念」题（id、题数不变），对应 spec 里「↑ 回看图示对比」的计数（`.qi__fig`）和 `data-type="对比"` 的计数改成 0。vAttention 不进 `paged-compare`（图里没有画），只在 `paged-waste` 的追问里。
4. **prefill-decode 的图（Task 1，`PrefillDecodeExplorer`，示意，E13）。** 模型 `MODEL`：80 亿参数、32 层、隐藏维度 4096、8 个 KV head、head 维度 128、BF16；GPU `HW`：带宽 4 TB/s、算力 600 TFLOPs/s、显存 80 GiB，都是假设值，不对应哪一款 GPU，图注和读数写「假设」。时间模型：线性层和 attention 各算一次「读写的时间」和「计算的时间」，各取较大的那个，再把两部分加起来（不是整步取一次大者）。decode 一步：线性层读一遍权重、FLOPs 是 $2NB$；attention 读这一批所有请求的 KV（`kvCacheBytes`），FLOPs 是每层 $QK^\top$ 和 $PV$ 各 $2 \cdot d \cdot T$（32 个 query head 都要算），算术强度一直是 4（GQA 每 4 个 query head 共用一组 K、V，BF16）。prefill 一个请求：线性层 FLOPs 是 $2NT$，attention 按因果 mask 算 $T(T+1)/2$ 对，读写只算读一遍权重、写一遍 KV。拐点 $600 / 4 = 150$ FLOPs/字节是两个假设值的比。滑块按 2 的幂取值（batch $2^0$ 到 $2^8$、上下文 $2^{10}$ 到 $2^{17}$），初值 batch 16、上下文 4K。联动 key：`weight`、`kv`、`ttft`。Task 2 的 `decode_step_time` 用同一套算法，测试锁定同样的四个时间。
5. **flash-attention 的图（Task 3，`FlashAttentionStepper`，示意，E13）。** HBM 读写按「数」计，不按字节：标准实现照 2205.14135 的 Algorithm 0，读 Q、K，写 S；读 S，写 P；读 P、V，写 O，合计 $4Nd + 4N^2$，$N = 8$、$d = 2$ 时 320 个数。分块照 2307.08691 的 Algorithm 1（外层 Q 块）：读一遍 Q，每算一对块读一遍这个 K、V 块，写 O 和每行一个 logsumexp，合计 168；causal 时只算 10 对，合计 120。分数是一张固定的 8 × 8 的表（`FA_S`），第 3 步看第 6、7 行；第 6 步看第 7 行切成 4 段。两种循环顺序只数 O 写回几次（16 对 4，已知的取舍 2）。图里的数都在 `src/lib/flash-attention.ts` 里精确算出，图注写「示意」。联动 key：`tile`、`rescale`、`skip`、`order`、`merge`。Task 4 的 `flash_attention_forward`、`merge_partials` 用同一张分数表，测试锁定同样的 logsumexp。
6. **paged-attention 的图（Task 5，`PagedKvPanel`，示意，E13）。** 8 块 × 4 槽；请求 A 的提示 4 个 token、生成 3 个；请求 2 的提示 6 个 token，并行采样出 B、C，各生成 1 个；三个序列都停在 7 个 token。事件顺序：prefill A、prefill B、C 从 B fork（或自己 prefill 一份）、A、B、C、A、A 各追加一个 token。空闲块按编号从小到大取。连续做法每个序列按最大长度 10 预留。块长、最大长度和槽数都取得很小（vLLM 默认块长 16，图注写明）。浪费的槽用 `--warn-bg` 填充、`--warn-text` 虚线描边，不是 `fill: none`（D48）。联动 key：`waste`（没有代码）、`table`、`shared`、`cow`。Task 6 的 `BlockAllocator` 走同一串事件，测试锁定同样的块表和引用计数。
7. **解法和测试（NumPy，单头，都和 `attention_basics.sdpa` 对照）。**
   - `prefill_decode.py`（Task 2）：一层单头的增量解码，`decode_step` 先把新的 K、V 拼进 cache 再算 attention（新 token 也看自己）；KV 字节数、decode 线性层的算术强度、decode 一步的时间。测试 9 个：增量解码每一步都和整段重算（带因果 mask）一致、cache 每一步长 1；KV 字节数和 attention-variants 计算题的 512 MiB 一致；算术强度趋近 batch；decode 一步的时间和 Task 1 的图一样；小 batch 几乎不加时间、读 KV 不随 batch 摊薄。
   - `flash_attention.py`（Task 4）：按 FlashAttention-2 的循环顺序分块的前向，返回输出和每行的 logsumexp；`kv_block_count` 按右下角对齐算 causal 时要算几个 K、V 块；`merge_partials` 按 logsumexp 合并 split-KV 的各段。测试 17 个：输出和 `sdpa`、logsumexp 和整行算的一致（块长不整除长度、块长取 1、Q 块比 K、V 块长、query 比 key 少、块长等于整段，带不带 causal）；causal 时 16 对块只算 10 对；把用不到的 K、V 放成 nan 照样对；分数加上 1000 不溢出；split-KV 合并后和整段一样；和 Task 3 用同一张分数表。
   - `paged_attention.py`（Task 6）：`BlockAllocator` 的分配、追加、fork、写时复制和按引用计数释放；`paged_attention` 按块表取出 K、V、截到 `seq_len`、再用 `sdpa`。测试 16 个：见 Task 6 的 Step 1。
   - 三组孪生实现（decode 一步的时间、online softmax 和 split-KV 合并、块分配）两边都有能区分方案的测试：每个「确认测试抓得住典型的错误」一步写了另一边对应的那个错误。
8. **联动 key**（每页里一个 key 只表示一种东西，见下表）。
9. **缩写（E5，D61）。**
   - 登记 `TTFT`、`TPOT`、`SLO`（`topic: 'prefill-decode'`，Task 2）、`HBM`、`SRAM`（`topic: 'flash-attention'`，Task 4；等 hardware 模块建成后再改指向）；已有的 `KV` 加 `topic: 'prefill-decode'`（Task 2）。不登记 `EP`（8d 登记）、`PD`。
   - 正文里不写：`FA2`、`FA3`（写 FlashAttention-2、FlashAttention-3）、`IO`（写「HBM 读写」「显存读写」，2205.14135 论文标题里的 IO-Awareness 照原文，`papers` 的标题不查缩写）、`GEMM`、`GEMV`（写矩阵乘、矩阵–向量乘）、`COW`（写「写时复制」）、`DRAM`（写「主机内存」）、`SM`（写「流式多处理器」，`SM100` 是硬件型号，放反引号）、`TBT`、`ITL`（写「相邻两个 token 的间隔」）。每个页面任务的完整检查里有一条 `grep -nwE` 核对（论文标题里的不算）。
   - 正文用到的其他全大写词都已登记（`GPU`、`CPU`、`CUDA`、`GQA`、`MHA`、`MQA`、`MLA`、`BF16`、`FP16`、`FP32`、`FP8`、`LLM`、`AIME`、`MFU` 等）。新登记的五个在正文第一次出现时写出中文全称：prefill-decode 的 keyPoints 写「TTFT（首 token 延迟）」「TPOT（每个输出 token 的时间）」「SLO（服务等级目标）」，flash-attention 的「直觉」写「**HBM**（高带宽显存）」「**SRAM**（片上缓存）」；flash-attention 唯一一处 `MFU` 写「MFU（模型 FLOPs 利用率）」。放进反引号的模型名和术语：prefill-decode 的 `LLaMA-13B`、`Llama-2-7b`、`HMMT`、`AMC`、`BRUMO`、`CMIMC`、`SMT`；flash-attention 的 `BERT-large`、`GPT-2`、`Megatron-LM`、`GPT3-2.7B`、`CodeLlama-34B`、`Llama2-7B`、`Llama-3.1-8B`、`Qwen3-14B`、`OPT-6.7B`、`TMA`、`FMA`、`2-CTA`、`E4M3`、`FP4`、`NVFP4`、`SM100`、`QK4PV8`；paged-attention 的 `OPT-13B`、`LLaMA-13B`、`Llama-3-8B`、`Gemma 4`、`WMT16`，答案里的 `CPU`、`CUDA`（已登记，放反引号也可以；`paged-preempt` 的题干里的 CPU 没加）。
   - 论文名、方法名和系统名直接写：FlashAttention、FlashAttention-2/-3/-4、Flash-Decoding、FlashInfer、FlashDecoding++、PagedAttention、vLLM、vAttention、Orca、FasterTransformer、DistServe、Splitwise、Sarathi、Kinetics、AbridgeKV、KVSeal。
   - 标题、`summary`、`stats` 的 `label` 和 `value`、词条的 `full` / `zh` / `desc` 是纯文字（D49）：没有 `$` 公式和反引号，也不能有没登记的全大写词。所以 flash-attention 的 stats 写「4N²」，prefill-decode 的 stats 里 LLaMA-13B 不加反引号。
10. **写作口径（前沿文件 D 节）。**
    - **decode 受带宽限制只是小 batch 的结论：** batch 小于拐点时线性层受显存带宽限制，加大 batch 几乎不增加每一步的时间；batch 大到线性层受算力限制以后，attention 读 KV 仍然受带宽限制（每个请求读自己的 KV，算术强度不随 batch 提高）。两层意思在 keyPoints、summary、「直觉」的 `<mark>`、推导和 `Callout` 里都分开写。prefill 写「大多数算子受算力限制」（2402.16363 的表 1），提示很短时 prefill 也受带宽限制。
    - FlashAttention 是精确的 attention，浮点运算不少（反向重算还更多），省的是 S、P 进出 HBM 的读写和 $O(N^2)$ 的显存；块稀疏 FlashAttention 才是近似。
    - PagedAttention 提高吞吐靠的是同样的显存放下更多请求、batch 开得更大，按块表读的 attention kernel 本身更慢（2309.06180 图 18a：20% 到 26%）。
    - 加速比都带「相对谁、在什么硬件、什么 batch 和负载」；摘要和正文的数不同时两个都写（vLLM 摘要的 2 到 4 倍和正文按请求率比的 1.7 到 2.7 倍，Flash-Decoding 正文的 50 倍和表里最大约 43 倍）；系统论文的「up to」写「最多」；作者自己实现的基线写明（vLLM 的 Orca 是作者自己实现的）。
    - 硬件数字只在两种地方出现：图里的假设值（写「假设」），和论文的设置（照论文写型号和张数，比如「两张 A100-80GB」「8 张 A100」）。
11. **`related`（8a 做完以后）。** prefill-decode `[flash-attention, paged-attention]`；flash-attention `[prefill-decode, paged-attention]`；paged-attention `[prefill-decode, flash-attention]`：三页两两互链。已有页面的 `related` 都不改：attention-variants（已经 5 个）、attention-basics（已经 5 个）、test-time-scaling（已经 5 个）。
12. **已审页面和第 3 批页面的最小改动（E4、E10）。**
    - attention-variants（`reviewed: true`、`updated: 2026-12-15`）：`attn-variants-decode-bound` 答案里「属于 **memory-bound**（算术强度低）。」后面加一句指向 prefill-decode（Task 2）。标题里的 `TTFT`、`TPOT` 让这一页的「本页缩写」多两个，`tests/e2e/glossary.spec.ts` 的 `TERMS` 跟着改。
    - attention-basics（`reviewed: true`、`updated: 2026-12-15`）：`attn-basics-stable-softmax` 答案里「FlashAttention 就是用这个递推……」那一段末尾加一句指向 flash-attention（Task 4）。
    - test-time-scaling（第 3 批，`reviewed: false`、`updated: 2026-12-16`，等用户审）：Kinetics 那一条末尾加一句指向 prefill-decode（Task 2）。
    - `KV` 词条加了 `topic` 以后，全站每一页 `KV` 的弹出框都多一个「详解」链接指向 prefill-decode（本页除外）；已有的 spec 都不断言 `#gl-kv` 的链接。
    - `rope` 不改（D61）。
    - 只有新页面写 `updated: 2026-12-16`、`reviewed: false`；被改的已有页面保留原来的值。改了什么都列进「8a 决定」，让用户在批次审核时一起看。
13. **指向还没有的页面和模块只写纯文字。** inference 模块里 8b–8d 才写的页面（continuous batching、prefix caching、KV 分层缓存、PD 分离、投机解码、量化等），以及 hardware、long-context、distributed 等还不存在的模块，都只写事实，不加链接、不按标题指。已有的页面按标题指过去（见 Global Constraints 的标题列表）。
14. **图里文字的宽度和命中（D43、D41、D48）。** 三张图里每类 SVG 文字都由各自的 spec 用 `getComputedTextLength()` 量过，不超过格子、行或列的宽度减 3（每边至少 1.5）。没有虚线的强调色块（D41 不涉及）：flash-attention 第 4 步跳过的块是表面色填充加虚线描边，paged-attention 的碎片格子是 `--warn-bg` 填充加虚线描边。要接鼠标的格子都有填充色（D48），没有透明的命中层。Compare 面板的说明（`note`）在 1280 和 390 上都是一行。
15. **只读了摘要的论文。** 本计划读了原文核对的是 2026 年 6 月以前的论文（见「核对过的数字」）；2026 年 6 月以后的 6 篇只用了 arXiv 摘要和前沿文件，措辞照摘要，限定词照搬。论文的推测写「推测」「认为」（Kinetics 的「论文认为」，vAttention「认为」PagedAttention 要重写 kernel）。

### 联动 key

| 页面 | key | 图里 | 代码里（`@hl` 行） |
|---|---|---|---|
| prefill-decode | `weight` | 读权重的条、线性层那一行读数 | `decode_step_time` 里 `linear = max(params * bytes_per_value / bandwidth, 2 * params * batch / peak)` |
| | `kv` | 读 KV 的条、attention 和显存两行读数 | `decode_step` 里 `k_cache = np.concatenate([k_cache, k])` |
| | `ttft` | prefill 的两根条、TTFT 那一行读数 | `prefill` 里 `out = sdpa(q, k, v, causal_mask(len(x)))` |
| flash-attention | `tile` | 第 2 步 SRAM 里的 4 格、第一行读数 | `flash_attention_forward` 里 `s = q[rows] @ k[cols].T / np.sqrt(d)` |
| | `rescale` | 第 3 步让 $m$ 变大的 3 格、rescale 那一行读数 | `scale = np.exp(m - m_new)` |
| | `skip` | 第 4 步跳过的 6 块、第一行读数 | `kv_block_count` 里 `return min(last // block_k + 1, n_kv)` |
| | `order` | 第 5 步 FlashAttention-2 的小图、那一行读数 | `for i in range(-(-T // block_q)):` |
| | `merge` | 第 6 步的分段和合并框、权重那一行读数 | `merge_partials` 里 `w = np.exp(lses - lse)` |
| paged-attention | `waste` | 三个面板浪费的槽、读数里碎片的几行、维度表的「浪费来源」一列 | 没有代码 |
| | `shared` | 共用的块、它的说明、引用计数那一行、「能否共享」一列 | `fork` 里 `self.ref[b] += 1` |
| | `cow` | 复制出来的块、它的说明、写时复制那一行 | `append_token` 里 `self.k_pool[new], self.v_pool[new] = self.k_pool[table[-1]], self.v_pool[table[-1]]` |
| | `table` | 两个分页面板的块表那一行、「kernel 是否要改」一列 | `paged_attention` 里 `k = k_pool[block_table].reshape(-1, k_pool.shape[-1])[:seq_len]` |

### 核对过的数字

标「全文」的是计划作者和三个核对 agent 从 arXiv 取原文（HTML 默认是最新版，图里的数从 PDF 读）、读了对应小节核对的，括号里是读的版本；标「摘要」的只读了 arXiv 摘要页。前沿文件里标 [记忆] 的条目（FlashAttention-2 的倍数和利用率、vLLM 旧系统的 KV 利用率、vLLM 的两种抢占方式）都在下面核对过。**事实核对时请重新读一遍标「全文」的小节**，尤其是「最需要核对的事实」（「8a 决定」里列出）。

**版本：** 几个版本之间数字或说法不同的，页面都标了版本或避开了那个数：
- 2401.09670（DistServe）v1、v2 的摘要是 4.48 倍、10.2 倍（只和 vLLM 比），v3 是 7.4 倍、12.6 倍，7.4 倍的基线是 `DeepSpeed-MII`；页面不写这几个数，只写 §1 图 1 的 13B 例子（v1 到 v3 一样）。
- 2407.08608（FlashAttention-3）v1、v2 都没有 840 TFLOPs/s；摘要写最高 740（75%），图 5 里 head 维度 256、16K 时是 756；页面写 740。
- 2311.01282（FlashDecoding++）AMD 上的倍数 v1 和摘要页是 2.18 倍、v4 的 PDF 是 3.93 倍；页面不写 AMD 的数，只写统一参考值 $\phi$ 的做法。
- 2501.01005（FlashInfer）v1 还和 TensorRT-LLM 比过，v2 去掉了；页面只写 attention state 和 $\oplus$ 的合并、段长上限和按长度分配（v2 §3.3.1、附录 D.2）。
- 2405.04437（vAttention）三个版本的标题一样、数不同（v1 decode 比 vLLM 快 1.97 倍，v2 1.99 倍、端到端 1.22 / 1.29 倍）；页面写 v3 的端到端最多 1.23 倍（比分页的 FlashInfer）和 1.18 倍（比分页的 FlashAttention-2）。
- 2609.33135（MpFA）摘要 v1 是「B200」、v2 是「一张 Nvidia `SM100` GPU」，标题写 QK4V8、摘要写 `QK4PV8`；页面写 v2。2311.18677（Splitwise）v2 的摘要把「do not require」改成「does not need」，页面不引这句。

**各页的数：**
- **prefill-decode**
  - 2308.16369（Sarathi，全文 v1，只有一个版本，§1、§3.1、图 3）：`LLaMA-13B`、一张 A6000、序列长度 1024 时 decode 每个 token 的耗时是 prefill 的 200 倍（batch 1）、100 倍（batch 2）、16.7 倍（batch 18）；batch 变大时线性层每个 token 的增量几乎为零，attention 的耗时不随 batch 摊薄（图 3 的说明：「it is memory-bound」）；论文没写精度。Sarathi-Serve 是另一篇（2403.02310），不引。
  - 2311.18677（Splitwise，全文 v2，v1 抽查）：用的是相邻两个 token 的间隔（不是 TPOT），SLO 按 P50、P90、P99 分别定；页面只用这一句。
  - 2401.09670（DistServe，全文 v3，v1、v2 核对数字）：TTFT 是 prefill 阶段的时长（排队模型和评测里算上了排队）；TPOT 是一个请求除第一个 token 外每个输出 token 的平均耗时；goodput 是在 SLO 达标率的目标下（「比如 90%」）每张 GPU 能服务的最大请求率，同时满足 TTFT 和 TPOT 才算达标；§1 图 1：13B、输入 512、输出 64、一张 A100-80GB，单卡 goodput 约 1.6 rps，prefill 5.6、decode 10，2 张做 prefill、1 张做 decode 时每卡 3.3 rps，是 2.1 倍；附录 A：A100 上算术强度超过 156 时受算力限制。
  - 2402.16363（综述，全文 v6，v1 抽查表 1）：`Llama-2-7b`、A6000、FP16、序列 2048、batch 1 时 prefill 的大多数算子受算力限制（$QK^\top$、$PV$、softmax、norm 受带宽限制），decode 的全部算子受带宽限制；提示很短时 prefill 也受带宽限制（图 9），batch 很大时 decode 也会受算力限制。拐点没有直接给数（图 5 约 200，只在图里），页面不写。
  - 2506.05333（Kinetics，全文 v3，v1 的摘要相同）：eFLOPs 是计算量加上读写量乘上硬件的算术强度（以 B200 为参照）；大 batch 时读权重被分摊、不计，只算读 KV；生成超过 4096 个 token 时 attention 的代价是参数计算的 10 到 1000 倍。
  - 2309.06180：见 paged-attention。
  - 2026 年 6 月以后（摘要）：2608.23658（单作者；回收为 prefill 激活值预留的显存借给 KV 池，旋钮是 `max_num_batched_tokens`，结论是 chunked prefill 已经补上了差距）、2610.20641（AbridgeKV；六个来源 AIME、`HMMT`、`AMC`、`BRUMO`、`CMIMC`、`SMT`，比的是同样训练的全 KV 模型，摘要没写模型和 batch）。
- **flash-attention**
  - 2205.14135（FlashAttention，全文 v2，§2.2 Algorithm 0、§3.1、§3.2 定理 2、命题 3、§4、表 2、图 1）：标准实现 $\Theta(Nd + N^2)$ 次 HBM 访问，FlashAttention $\Theta(N^2 d^2 / M)$（$d \le M \le Nd$）；命题 3 只说「对 $[d, Nd]$ 里所有的 $M$」做不到 $o(N^2 d^2 / M)$；外层循环 K、V 块，每一步写回 $O_i$、$\ell_i$、$m_i$；反向存 $O$、$m$、$\ell$ 和随机数发生器的状态；`BERT-large` 比 Nvidia 提交给 MLPerf 1.1 的成绩快 15%（8 张 A100-80GB、FP16）；`GPT-2` 比 HuggingFace 快 3 倍（表 2：small 3.5 倍、medium 3.0 倍），比 `Megatron-LM` 快 1.7 倍（§4.1；§4 开头的列表写 1.8 倍）；long-range arena 的 2.4 倍是 5 个任务的几何平均、没写 GPU；7.6 倍只是 attention 算子（图 1）。
  - 2307.08691（FlashAttention-2，全文 v1，只有一个版本，§3.1、§3.2、§4）：外层循环换成 Q 块（论文说来自 Phil Tillet 的 Triton kernel），循环里不再除以 $\ell$，只存 logsumexp；A100 80GB SXM4 上前向最高 73%、反向最高 63%，FlashAttention 前向 30% 到 50%、反向 25% 到 35%；端到端训练 225 TFLOPs/s（72% MFU，`GPT3-2.7B`、8K、8 张 A100），FLOPs 的算法没有把 causal 减半；causal 跳块快 1.7 到 1.8 倍（没写测试设置）；Algorithm 1 第 10 行 rescale 系数上多出来的 $^{-1}$ 是笔误。
  - 2407.08608（FlashAttention-3，全文 v2，v1 对照，§3、§4.1、表 3）：warp specialization、两组 warp 交替做 softmax 和矩阵乘；FP16 前向比 FlashAttention-2 快 1.5 到 2.0 倍、反向 1.5 到 1.75 倍，最高 740 TFLOPs/s；FP8 接近 1.2 PFLOPs/s（1171，head 维度 256、不带 causal）；FP8 的误差低 2.6 倍是在注入离群值的合成 Q、K、V 上、对比按整个张量缩放的 FP8，几乎全部来自随机正交变换。
  - 2603.05451（FlashAttention-4，全文 v1，§3、§5.1、图 4）：tensor core 吞吐 2.25 对 1 PFLOPs/s；条件 rescale 的阈值 $\tau = \log_2 256 = 8$；比 cuDNN 9.13 最多快 1.3 倍（图里的比是 1.04 到 1.25 倍），图 4 的说明里较新的 cuDNN 9.19.1.2 速度差不多；正文和图写 B200，附录 A.1 写 `B100 180GB SXM6`（论文自相矛盾，页面两个都写）。
  - 2501.01005（FlashInfer，全文 v2，§2.2、§3.3.1、附录 D.2）：attention state $[O(I); \mathrm{LSE}(I)]$ 和 $\oplus$，满足结合律和交换律；只把 KV 长的请求切段，段长上限是各个 query 块要读的 KV 总长除以线程块数，按长度从大到小分给最空的线程块；不用原子加，输出确定；分页的 KV cache 统一成块稀疏格式。
  - 2311.01282（FlashDecoding++，全文 v4，v1 和 v1–v3 的摘要页对照，§4）：统一参考值 $\phi$ 来自离线统计（`Llama2-7B` 超过 99.99% 的 softmax 输入在 $-16.8$ 到 $6.5$ 之间），超出范围的行改用同步的做法重算，`OPT-6.7B` 不用这个技巧。
  - Flash-Decoding 博客（2023-10-12，Dao、Haziza、Massa、Sizov）：`CodeLlama-34B`、batch 1、序列 512 到 64K，生成最多快 8 倍，比的是 2.2 版以前的 FlashAttention-2，端到端没写 GPU；attention 单项测试（A100、FP16，比 FlashAttention v2.0.9）正文说最多 50 倍，表里最大约 43 倍（128K）；博客说的「不到 1%」没有测量，页面不写。
  - 2026 年 6 月以后（摘要）：2606.06521（P-Cast，单作者；倒着遍历再配上 256 时保证不下溢，保证只对两者合起来，448 的覆盖略大；摘要说 FlashAttention-3/-4「出于工程考虑」已经在用）、2609.33135（MpFA v2；一张 `SM100` GPU，没写 2.81 倍是平均还是最高）。
- **paged-attention**
  - 2309.06180（vLLM，全文 v1，图的数从 v1 的 PDF 读；§3、§3.1、图 2、§4.2–§4.5、§5.1、§6.2–§6.4、§7.2、§7.3、§8、表 1、图 15、图 18a、图 19）：每个 token 800 KB（K、V × 5120 × 40 层 × 2 字节），一个请求最多 1.6 GB；三类浪费（预留、内部碎片、外部碎片）；20.4% 到 38.2% 是作者自己实现的三种 Orca（Max、Pow2、Oracle）上测的（图 2，模型和数据集没写，「§6.2 的实验」）；表 1：`OPT-13B`、一张 A100-40GB、KV cache 12 GB、15.7K 个槽；块表每项是物理块号和填了几个；默认块长 16，ShareGPT 上 16 到 128 最好、Alpaca 上 16 和 32；每层、每个 head 的 K、V 各有自己的块和块表（脚注 1）；prefill 用普通的 attention kernel，PagedAttention 用在 decode；kernel 一个 warp 读一块（§5.1）；attention kernel 比 FasterTransformer 慢 20% 到 26%（上下文 64 到 256，图 18a）；`OPT-13B`、Alpaca 上并行采样省 6.1% 到 9.8%、beam search 省 37.6% 到 55.2%（ShareGPT 上 16.2% 到 30.5%、44.3% 到 66.3%，图 15）；共享前缀 `LLaMA-13B`、`WMT16` 英译德 1 个示例 1.67 倍、5 个示例 3.58 倍（§6.4，没有显存的百分比）；§6.2：同时处理的请求数是 Orca (Oracle) 的 2.2 倍、Orca (Max) 的 4.3 倍；按请求率比，ShareGPT 上是 Orca (Oracle) 的 1.7 到 2.7 倍、FasterTransformer 的最多 22 倍，Alpaca 基本采样只有 1.3 倍；摘要的 2 到 4 倍；抢占先来先服务、整组换出或重算，换出期间不接新请求（§4.5）；块小时换出差、重算和块长无关，16 到 64 时两者差不多（§7.3）；§8 说显存不是瓶颈时分页可能更慢。页面不写「浪费不到 4%」（论文没有这句）和 96.3%（只在图里）。
  - 2405.04437（vAttention，全文 v3，v1、v2 的摘要和相关段落对照，§1、§5、§7.3）：每个请求的 KV 在虚拟地址上连续，物理页用 `CUDA` 的虚拟内存接口按需映射，接口只支持 2MB，改了驱动里开源的统一内存那部分以分配 64KB；端到端见「版本」（`Llama-3-8B`、两张 A100-80GB、张量并行 2、64K 到 192K 的离线负载）；decode 时只和最好的分页 kernel 一样快，收益来自 prefill 和省掉块表的 `CPU` 开销。
  - 2026 年 6 月以后（摘要）：2611.23035（单作者；`Gemma 4` 31B 的全局层存一行 640 个数代替 1024 个，每个请求稳定的 decode KV 显存降到原来的 1/1.34 到 1/1.40，逐位一致是和在原来的 cache 上模拟同样运算比，432 个最终答案里 2 个和原版不同，每一步慢 4% 到 9%）、2611.40469（KVSeal，两位作者；约压缩到 1/1.3，decode attention 最多比 FlashAttention-2 快 1.27 倍，端到端 decode 最多比原版 vLLM 快 1.19 倍，摘要没写模型、GPU、上下文长度和 batch）。
- **计划作者自己算的（不是论文的数）：** 三张图的玩具（Design decision 4–6 的全部读数）；`prefill-intensity`、`prefill-estimate` 的强度、时间和吞吐；`prefill-kv-cache` 的 128 KiB、8 GiB；`flash-attn-io` 的读写数；`paged-block-table` 的 800 KiB、15,728 个槽、7 和 15 个请求、7336 个槽约 5.6 GiB、63 块；`paged-compare` 的槽数；推导里的 $N_{\text{share}}$。

### 维度表和公式的余量

计划作者在演练树（`main` 的 `3769f43` 加 Task 1–6 的提交）上用 `npx astro preview --port 4396 --host 127.0.0.1` 量过（执行时换成 4399）；表格余量是 1280 宽时表格容器宽减去表格按 `max-content` 排开的宽度，公式余量是每个 `.katex-display` 的 `clientWidth` 减去 `.katex-html > .katex-base` 的总宽，答案全部展开；代码块是每个 `pre` 的 `scrollWidth − clientWidth`：

| 页面 | 表格余量（1280） | display 公式 | 最小余量 1280 / 390 | 390 页面横向溢出 | 390 会滚动的公式 | 1280 会滚动的代码块 |
|---|---|---|---|---|---|---|
| prefill-decode | 没有表格 | 7 | 492 / 82px | 0 | 无 | 无 |
| flash-attention | 没有表格 | 10 | 419 / 9px | 0 | 无 | 无 |
| paged-attention | 82px（760 − 678） | 4 | 449 / 39px | 0 | 无 | 无 |

每个公式的余量（1280 / 390）：prefill-decode 推导里 $I_{\text{lin}}$ 492 / 82、$I_{\text{attn}}$ 564 / 154、$M_{KV}$ 558 / 148、$t_{\text{lin}}$ 555 / 145、$t_{\text{attn}}$ 508 / 98、$t_{\text{prefill}}$ 505 / 95，`prefill-intensity` 答案里的一个 493 / 83；flash-attention 推导里 $\text{HBM}_{\text{std}}$ 573 / 163、$m^{(j)}$ 479 / 69、$\ell^{(j)}$ 419 / 9、$\tilde O^{(j)}$ 451 / 41、$\text{HBM}_{\text{tiled}}$ 424 / 14、合并的 $\mathrm{lse}$ 623 / 213 和 $o$ 617 / 207，`flash-attn-online` 答案里的 $\ell$ 546 / 136，`flash-attn-split-kv` 答案里的两个 601 / 191、596 / 186；paged-attention 推导里 $n_{\text{blk}}$ 662 / 252、$s_{ij}$ 618 / 208、$o_i$ 603 / 193、$N_{\text{share}}$ 449 / 39，答案里没有 display 公式。1280 上没有被截断的公式；没有 `\qquad`。三页答案里的代码块（`prefill-code`、`flash-attn-code`、`paged-code`）在 1280 上都不横向滚动，390 上在自己的框里滚动。attention-variants、test-time-scaling 在 1280 上没有会滚动的代码块；attention-basics 正文里有一个（`mask = torch.ones(T, S, dtype=torch.bool, device=scores.device).tril(diagonal=S - T)` 那一行，超出 24px），改动之前就是这样，不在答案里，本计划不碰。演练时 paged-attention 的维度表第一版写长了（余量 −54px），格子改短到现在的写法。

## Global Constraints

- **端口：** 绝不使用、也不探测 4321 端口（本机另有一个无关的服务）。
  - E2E 只用这一种方式运行：`env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`。只跑某个文件时在后面加路径，例如 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/prefill-decode.spec.ts`。4399 是 6a–7c 执行时用的端口；控制方指定别的端口时，全文的 4399 一起换（计划作者演练时用的是 4396）。
  - E2E 测的是 `dist/`，改了代码或内容要先 `npm run build`。
  - Playwright 的 `webServer` 会复用已经在这个端口上的服务：跑 E2E 前先停掉自己开的 preview，否则测到的是旧的 `dist`。同一个检查出口只占一个端口；端口上已经有别人的服务时换一个空端口，不要动别人的进程。
  - 跑完用 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 确认没有输出，也就是没有残留进程。停服务只停自己开的，按 `lsof` 查到的 PID 停（`astro preview` 在有的终端里会自己转到后台，`Ctrl+C` 停不掉时按 PID 停；进程名显示成 `node …/astro.mjs preview`）。跑完也查一下有没有自己留下的无头 Chromium。
  - 只监听本机：预览用 `npx astro preview --port 4399 --host 127.0.0.1`，不绑定 `0.0.0.0`。
- **每个任务的检查顺序：** `npm run typecheck` → `npx vitest run` → `npm run test:py` → `npm run build` → E2E 全量 → 题数和措辞的 `grep`、`papers` 的核对。每一步的预期输出写在任务里。只加单元测试的任务也跑 E2E 全量：它的数字应该不变。本地 E2E 全量大约 2 分钟。机器负载很高时，偶尔有和本计划无关的测试在 `page.goto` 或点击上超时；单独重跑那个 spec 能过的，不算失败。
- **依赖：** 不新增任何 npm 或 Python 依赖。
- **日志和备份：** 写进 `.superpowers/sdd/8a-logs/`（`.superpowers/` 已经 gitignore；开始前 `mkdir -p .superpowers/sdd/8a-logs`），不要只放在 `/tmp`。这个目录里已经有计划作者演练时的日志和快照（`rec/`、`tmpl/`、`wip/`、`t*-*.log`、几个脚本），不用管，备份文件的名字和它们不冲突。
- **测量工具就地运行：** `.superpowers/sdd/tools/measure.mjs`、`pre-scroll.mjs` 在仓库根目录直接 `node .superpowers/sdd/tools/…` 运行，不要拷进仓库根目录。
- **Python：** 用 `npm run test:py`，有 `.venv/` 就用里面的 Python。不要往全局 Python 里 `pip install`。只跑一个文件时在后面加路径：`npm run test:py -- solutions/inference/test_prefill_decode.py`。
  - 做「确认测试抓得住典型的错误」那几步时，先执行 `find solutions -name __pycache__ -prune -exec rm -rf {} +`，并在命令前加 `PYTHONDONTWRITEBYTECODE=1`：同一秒内改了文件、文件大小又没变时，Python 会用旧的 `.pyc`。加 `-o addopts=` 能看到失败的测试名。
  - 这几步改的文件都还没提交：恢复要靠备份，**不要用 git 的检出或还原命令恢复文件**，那会把同一任务里其他还没提交的修改也一起冲掉。改之前 `cp <文件> .superpowers/sdd/8a-logs/<文件名>.bak`，看完 `cp` 回来，再用 `cmp` 确认和备份一样。
- **import 路径：**
  - `src/lib/**` 和 `src/components/viz/**` 用相对路径（`../../lib/prefill-decode`），因为 Vitest 没有 `@/` 别名；
  - MDX 和 `.astro` 用 `@/`；
  - 解法和测试按模块名 import：`from attention_basics import causal_mask, sdpa`、`from prefill_decode import decode_step_time`、`from flash_attention import merge_partials`、`from paged_attention import BlockAllocator, paged_attention`。
- **内容规则：**
  - 界面和正文用中文，技术术语保留英文。只用公开资料，网站对整个互联网公开。使用包容性用语。
  - 新页面的头部：`reviewed: false`、`updated: 2026-12-16`；不用 YAML 锚点和 `<<:` 合并键。被改的已有页面不改 `updated`，`reviewed: true` 的页面也不改 `reviewed`。
  - YAML 的普通标量（不加引号的字符串）里不能有「空格 + 冒号 + 空格」。keyPoints 不能以反引号开头，最多 5 条（schema 的上限）。
  - `related` 只能指向已经存在的知识点，而且必须双向，最多 8 个。构建检查，`samples.spec.ts` 也查。每个任务结束时都要双向成立。
  - 正文的二级标题只有 `## 直觉`、`## 图示`、`## 推导`、`## 手撕`，按这个顺序。「面试追问」和「论文」由页面自动生成。
  - 题目 `id` 用 kebab-case、全站唯一，前缀：`prefill-`、`flash-attn-`、`paged-`（`attn-` 开头的已有 `attn-basics-`、`attn-variants-`）。
  - 题目 `type` ∈ 概念 / 对比 / 计算 / 开放 / 手撕。答案是 Markdown + KaTeX。正文和答案都**不用表格**，用列表。
  - 「对比」题只写本页图示里真的画出来的对比，题干以「对照本页「图示」一节，」开头：每道对比题都会出现「↑ 回看图示对比」。
  - 论文的 `year` 用 arXiv 编号的年份（`2309.06180` 是 2023，`2603.05451` 是 2026）；没有 arXiv 编号的只有 Flash-Decoding 的博客，按 `url` 条目放进 `papers`。`papers` 按 arXiv id 排序（`url` 条目按日期插进去），标题和别的页面已有的写法一致（2309.06180 在 prefill-decode、paged-attention 两页写法相同）。页面里按 id 引用的论文都进 `papers`（每个页面任务的完整检查里有一条命令核对）。
  - **2026 年 6 月以后的论文（D36）：** 见 Design decision 2。本计划里的内容已经按这个要求写好，照抄即可，不要自行增补数字。
  - keyPoint 写单篇论文的结论时带上 arXiv 号。
  - 全大写缩写（至少两个大写字母）必须已经登记在 `src/data/glossary.ts`，否则构建失败。代码、公式、反引号、链接地址、MDX 组件的属性、论文标题里的不算；头部的 `title`、`summary`、`keyPoints`、`stats` 的 `label` 和题目都要算。本计划登记的见 Design decision 9。每个缩写在正文里第一次出现时写出全称或中文（词表的弹出说明不算）。
  - **写作口径：** 见 Design decision 10。加速比和利用率都带「相对谁、在什么硬件（型号和张数）、什么模型、batch 和负载」，论文没写的写「没写」；同一个说法在 keyPoints、summary、`stats`、推导和答案里限定词一致。
  - 措辞（4a 终审）：
    - 乘一个小于 1 的数写「乘上 x」或「降到原来的 1/x」，不写「缩小 x 倍」「少 x 倍」；完整检查里的 `grep` 查「缩小」「少…倍」（同一行里先有「少」后有「倍」就会命中，所以同一段里写倍数时不用「少」）；
    - 引用别的页面写「〈页面标题〉那一页」，引用本页写「本页「〈节名〉」一节」，不写「下一题」，也不用「一节」指别的页面；
    - 正文里的数学符号放进 `$…$`，代码标识符放进反引号（`decode_step`、`merge_partials`）；
    - 一句话里不出现两个全角冒号。
  - 「6a 审核后确认的事实」（6b 起照用）：给写作者看的话不要漏进页面（「窗口内」「带作者的限定」）；限定词要同步（答案里带了限定，keyPoints、summary、推导里的同一个说法也要带上）；注释跟着正文改。
  - 「6b 审核后确认的事实」（6c 起照用）：2026 年 6 月以后的论文 id 也不进图注和图里的字（D39）；多个版本时标版本；公式记号全页一致；孪生实现两边都有能区分方案的测试；人工看一遍要做全四种（1280 / 390 × 亮 / 暗）加悬停。
  - 「6c 审核后确认的事实」（7a 起照用）：事实核查改了一句，全页找同一说法的兄弟句；「它」紧跟在另一个主语后面时写出主语；两种做法叠加时不要写「或者」；百分点和百分比分开写。
  - 「7a 审核后确认的事实」（7b 起照用）：标题、`summary`、`stats` 的 `label` 和 `value`、词条是纯文字（D49）；数值性质写清条件；同一个模型的两种取整写明出处；「设计目的」不写成「效果」。
  - 「7b 审核后确认的事实」（7c 起照用）：颜色词两个主题都成立（写「颜色淡」、主色、紫色、警示色，不写「越深 / 越浅」「浅紫」「全白」；图注、`aria-label`、`legendNote`、页面正文一起查）；论文自相矛盾时两个都写（2205.14135 的 1.7 倍和 1.8 倍）；比较的对象照论文（FlashAttention-4 对 cuDNN 9.13、vAttention 对分页的 FlashInfer）；每页自己定义符号；面板的说明在 1280 上一行放下。
  - 「7c 审核后确认的事实」（8a 起照用）：控制方在 7c 合并时追加，开始前读一遍，和本节冲突时以它为准。
  - 引用的页面标题要和页面头部的 `title` 完全一致：「SDPA 与 causal mask」「MHA / MQA / GQA / MLA」「RoPE 旋转位置编码」「Test-time compute scaling：顺序、并行与搜索」，以及本计划的三页「Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT」「FlashAttention 1/2/3：分块、online softmax 与 split-KV」「PagedAttention：分页的 KV cache、块表与写时复制」。
  - 指向还没有的页面和模块只写纯文字，不加链接（Design decision 13）。
  - 手机上的行内代码：正文里不要写很长的行内代码。`smoke.spec.ts` 在 390 宽下检查每一页有没有横向溢出，在 1280 宽下检查维度表。
  - 公式宽度（5c 的教训）：1280 宽下不能有被截断的公式；不要用 `\qquad` 把两个式子连成一行，拆开写（或用 `aligned` / `gathered` 一行一个，或用 `\quad`）；答案里的公式要短；公式里的中文 `\text{…}` 也算宽度；量每个 display 的余量是不是负的，不要只看能不能滚动。
  - 代码块宽度（7c 的教训）：答案里的代码块在 1280 上不能横向滚动（`scrollWidth − clientWidth ≤ 0`），注释写短、不要对齐注释；每个页面任务的量宽度一步用 `pre-scroll.mjs` 核对。
  - 表格余量：维度表在 1280 上的余量至少 30px（CI 的 Linux 字体约宽 1.2%）。
  - MDX 里组件属性不能出现 `>`（例如 `=>`、`->`）。正文里公式以外不要写 `{`、`}`。`ComparePanel` 的 `note`、`from` 是纯文字，反引号会原样显示，不要在里面写反引号；面板的说明一行在 1280 上最多约 10 个汉字。
- **图：**
  - 颜色只用 `src/styles/tokens.css` 的变量。文字只用 `--text`、`--text-2`、`--accent`、`--warn-text`；主色方块上的字用 `--on-accent`。本计划没有新的文字和背景组合，`tests/unit/contrast.test.ts` 不用改。
  - CSS 只追加到 `src/styles/viz.css` 末尾，不改已有规则。类名前缀：`pdx__`（Task 1）、`fax__`（Task 3）、`pkv__`（Task 5）。
  - HTML 元素（读数的行）要能高亮，就在自己那一节里写 `[data-hl-on]` 的规则；SVG 元素用全站的通用规则（`--link-hl` 的描边）。
  - 要接鼠标的 SVG 方块不要 `fill: none`（接不到指针事件）：用表面色或警示色的底填充（Design decision 6、14）。
  - SVG 里的文字宽度要实测（D43）：见 Design decision 14。
  - React 组件里相邻的文字节点之间，`renderToStaticMarkup` 会插入 `<!-- -->`：一段文字里有变量时，用一个模板字符串写成一个文字节点（组件已经这样写了，单元测试都断言没有 `<!-- -->`）。
  - 组件单元测试用 `renderToStaticMarkup`。E2E 只用 `toHaveText` / `toContainText` / 计数 / 属性 / 计算样式断言，不比较 HTML。
  - 手机上的点击：E2E 在 390 的项目里用 `tap`，不用 `click`（`viz-helpers.ts` 的 `point()` 已经这样做）。Stepper 的按钮、Explorable 的滑块用 `hydrate()` 等水合以后再操作。
  - 测试要能区分方案：每个任务的「确认测试抓得住典型的错误」一步写了换一种实现时应该失败的测试。
  - 每张图都要在 1280×800 和 390×844 下、亮色和暗色主题下各看一遍（Task 2、4、6 的「人工看一遍」）。
- **修改已有文件：** 每处修改都写成「原文 / 改成」两个代码块。
  - 原文在文件里恰好出现一次，可能只是一行里的一段（例如 README 的长段落、答案里的一句）。
  - 代码块末尾的换行只是排版，不算在原文里；原文是一整句时，替换只换这一句。
  - 用编辑工具做精确替换，不要凭印象重写整段。
  - 「末尾追加（前面空一行）」是在文件末尾先加一个空行，再加代码块的内容和一个换行（代码块的第一行不是空行）。
  - 原文是 8a 之前就有的那些，对不上时按「依赖已有页面的原文」一节处理。
- **网址：** 线上地址是 `/llm-knowledge/<module>/<id>/`，本地 preview 的 base 是 `/`。E2E 里写相对路径（`inference/prefill-decode/`）。
- **分支与提交：** 在 `plan-8a-prefill-flash-paged` 分支上工作，每个任务一个提交，提交信息逐字使用任务里给的。`git add` 只加任务里列出的文件（不要 `git add -A`；`node_modules` 可能是符号链接）。git 的用户名和 noreply 邮箱已经配好，不要改 git config。不要 push、不要合并，由控制方合并和部署。
- **评审快照：** 评审要拷一份树时，`node_modules` 用 `cp -cR` 克隆，不要软链（「7a 审核后确认的事实」）；同时跑的两个评审用不同端口。

---

## File Structure

| 文件 | 职责 | 任务 |
|---|---|---|
| `src/lib/prefill-decode.ts`、`src/components/viz/PrefillDecodeExplorer.tsx`、`tests/unit/prefill-decode.test.tsx`（新） | prefill-decode 的 Explorable | 1 |
| `src/styles/viz.css`（末尾追加） | `pdx__`、`fax__`、`pkv__` 各一节 | 1、3、5 |
| `solutions/inference/prefill_decode.py` + `test_prefill_decode.py`（新，新目录） | 增量解码、KV 字节数、算术强度、decode 一步的时间（NumPy） | 2 |
| `src/content/topics/inference/prefill-decode.mdx`（新，新目录；Task 4、6 改 `related` 和一句） | 知识点内容 | 2 |
| `src/data/glossary.ts`（改） | 登记 `TTFT`、`TPOT`、`SLO`，`KV` 加 `topic`（Task 2）；登记 `HBM`、`SRAM`（Task 4） | 2、4 |
| `src/content/topics/transformer/attention-variants.mdx`（改，`reviewed: true`）、`tests/e2e/glossary.spec.ts`（改） | 一句指向；这一页「本页缩写」的列表 | 2 |
| `src/content/topics/reasoning/test-time-scaling.mdx`（改） | 一句指向 | 2 |
| `pytest.ini`（改） | 注释 | 2 |
| `tests/e2e/prefill-decode.spec.ts`、`flash-attention.spec.ts`、`paged-attention.spec.ts`（新；前两个在 Task 4、6 改 `#related` 的断言） | 每个新知识点的 E2E，也查别的页面指过来 | 2、4、6 |
| `src/lib/flash-attention.ts`、`src/components/viz/FlashAttentionStepper.tsx`、`tests/unit/flash-attention.test.tsx`（新） | flash-attention 的 Stepper | 3 |
| `solutions/inference/flash_attention.py` + `test_flash_attention.py`（新） | 分块前向、causal 块数、split-KV 合并（NumPy） | 4 |
| `src/content/topics/inference/flash-attention.mdx`（新；Task 6 改 `related` 和一句） | 知识点内容 | 4 |
| `src/content/topics/transformer/attention-basics.mdx`（改，`reviewed: true`） | 一句指向 | 4 |
| `src/lib/paged-attention.ts`、`src/components/viz/PagedKvPanel.tsx`、`tests/unit/paged-attention.test.tsx`（新） | paged-attention 的 Compare 面板 | 5 |
| `solutions/inference/paged_attention.py` + `test_paged_attention.py`（新） | 块分配器、按块表读 K、V 的 decode attention（NumPy） | 6 |
| `src/content/topics/inference/paged-attention.mdx`（新） | 知识点内容 | 6 |
| `README.md`（改） | 图组件、联动 key、现有的解法、`pythonpath` 那一句 | 1–6 |

## 预期的数字

**基线：** 计划作者在 `main` 的 `3769f43`（7c 合并、审核修正和终审修正都做完）的副本上跑了一遍完整检查，又在上面逐个任务演练、再在另一份新副本上从头重放了一遍：Vitest 84 个文件 607 个测试、pytest 408、61 页、E2E `785 passed`、`11 skipped`、题库 263 道（概念 79、对比 48、计算 44、开放 53、手撕 39），首页「新架构 / 替代架构」的卡片是「10 个知识点 · 53 题」。和「7c 决定」里的终态一样（7c 的审核修正只在已有的测试里加了断言）。

> `main` 在 8a 开始前如果又有提交改了测试的个数，下表每一格按同样的差值平移；**增量**（最后一列）不变。开始前先跑一次完整检查，记下实际的基线。

每个任务结束时：

| 任务结束后 | Vitest（文件 / 测试） | pytest | 页面 | E2E passed / skipped | 题库 | 增量从哪来 |
|---|---|---|---|---|---|---|
| 开始前（7c 终态） | 84 / 607 | 408 | 61 | 785 / 11 | 263 | — |
| Task 1 | 85 / 618 | 408 | 61 | 785 / 11 | 263 | `prefill-decode.test.tsx` 11 个 |
| Task 2 | 85 / 618 | 417 | 63 | 803 / 11 | 269 | `test_prefill_decode.py` 9 个；本页和模块页 2 页；`prefill-decode.spec.ts` 8 个 × 2 个项目 + samples 2 个 |
| Task 3 | 86 / 633 | 417 | 63 | 803 / 11 | 269 | `flash-attention.test.tsx` 15 个 |
| Task 4 | 86 / 633 | 434 | 64 | 821 / 11 | 275 | `test_flash_attention.py` 17 个；`flash-attention.spec.ts` 8 × 2 + 2 |
| Task 5 | 87 / 642 | 434 | 64 | 821 / 11 | 275 | `paged-attention.test.tsx` 9 个 |
| Task 6 | 87 / 642 | 450 | 65 | 839 / 11 | 280 | `test_paged_attention.py` 16 个；`paged-attention.spec.ts` 8 × 2 + 2 |

skipped 一直是 11：新的 spec 不写只在一个项目里跑的 `test.skip`。

**站点级的数字：**
- 题库：Task 2 后 269 道（概念 81、对比 49、计算 46、开放 53、手撕 40），Task 4 后 275 道（84、50、47、53、41），Task 6 后 280 道（概念 85、对比 51、计算 48、开放 54、手撕 42）。8a 加了 17 道：prefill-decode 6（概念 2、计算 2、对比、手撕各 1）、flash-attention 6（概念 3、计算、对比、手撕各 1）、paged-attention 5（概念、计算、对比、开放、手撕各 1）。
- 首页卡片：「推理优化」从灰色的「待补充」到 Task 2 后「1 个知识点 · 6 题」、Task 4 后「2 个知识点 · 12 题」、Task 6 后「3 个知识点 · 17 题」；「手撕代码」从「43 个知识点 · 44 题」到 Task 2 后「44 个知识点 · 45 题」、Task 4 后「45 个知识点 · 46 题」、Task 6 后「46 个知识点 · 47 题」；其他模块不变。
- 模块页 `/inference/`：Task 2 后 1 张卡片，Task 6 后 3 张，依次写「6 道面试题 · 含手撕」「6 道面试题 · 含手撕」「5 道面试题 · 含手撕」。
- E2E 里的这些数字由 `tests/e2e/content.ts` 在测试时读 `src/content` 算出，不用手改测试；Task 2、4、6 的完整检查用 `grep` 核对一次题数。

---

## Tasks

### Task 1: prefill-decode 的图（`PrefillDecodeExplorer`）

**推荐模型：** standard（时间按公式算；只有一个配置）

**Files:**
- Create: `src/lib/prefill-decode.ts`、`src/components/viz/PrefillDecodeExplorer.tsx`、`tests/unit/prefill-decode.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `pdx__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`src/lib/kv-cache.ts` 的 `kvCacheBytes({ layers, kvHeads, headDim, tokens, batch, bytesPerValue })`；`Explorable`（`label`、`params`：`key`、`label`、`min`、`max`、`initial`、`format`，children 是 `(values) => ReactNode`）；`Board`（`width`、`height`、`label`、`framed`）。页面里用 `<PrefillDecodeExplorer client:visible />`（Task 2）。
- Produces：
  - `src/lib/prefill-decode.ts`：`MODEL`（`params: 8e9`、`layers: 32`、`hidden: 4096`、`kvHeads: 8`、`headDim: 128`、`bytesPerValue: 2`）、`HW`（`bandwidth: 4e12`、`peak: 600e12`、`memory: 80 * 2 ** 30`）、`RIDGE`（150）、滑块 `PD_B`（log₂ batch，0–8，初值 4）和 `PD_T`（log₂ 上下文，10–17，初值 12）、`weightBytes()`、`kvBytes(B, T)`、`attnFlops(t)`、`Part`（`mem`、`compute`，秒）、`partTime(p)`、`memoryBound(p)`、`decodeStep(B, T)`（`linear`、`attn`、`step`、`throughput`、`kv`、`total`、`fits`、`linearIntensity`、`attnIntensity`）、`prefillOne(T)`（`linear`、`attn`、`ttft`、`linearIntensity`）、`batchOf`、`tokensOf`、格式化 `fmtB`、`fmtT`、`fmtTime`、`fmtBytes`、`fmtRate`、`fmtIntensity`；几何 `PX`、`decodeRowY(i)`、`prefillRowY(i)`。
  - `src/components/viz/PrefillDecodeExplorer.tsx`：默认导出 `PrefillDecodeExplorer()`（Explorable，两个滑块的 `label` 是「batch」「上下文长度」，`aria-valuetext` 是「16」「4K」这样的写法）；命名导出 `PrefillDecodePlot({ B, T })`：`div.pdx[data-b][data-t]`，SVG 里两行组标题 `text.pdx__head`、六根条 `rect.pdx__bar.pdx__bar--mem|--compute`（较短的那根加 `pdx__bar--slack`，`data-bar` 是行名，`data-w` 是相对组里最长一根的比例，保留 3 位小数），行名 `text.pdx__label`；读数 `div.pdx__read` 里五行 `p.pdx__row`，`b[data-v]` 是 `lin`、`linbound`、`lint`、`kv`、`attn`、`attnt`、`tpot`、`rate`、`total`、`fit`（装不下时加 `pdx__over`）、`ttft`、`plin`。
  - 联动 key：`weight`（读权重的条、线性层那一行读数）、`kv`（读 KV 的条、attention 和显存两行读数）、`ttft`（prefill 的两根条、TTFT 那一行读数）。Task 2 的 `prefill_decode.py` 三个都用。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/prefill-decode.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { PrefillDecodePlot } from '../../src/components/viz/PrefillDecodeExplorer';
import { batchOf, decodeRowY, decodeStep, fmtB, fmtBytes, fmtT, fmtTime, HW, kvBytes, memoryBound, PD_B, PD_T, prefillOne, prefillRowY, PX, RIDGE, tokensOf, weightBytes } from '../../src/lib/prefill-decode';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const GiB = 2 ** 30;
const MiB = 2 ** 20;
const BS = Array.from({ length: PD_B.max - PD_B.min + 1 }, (_, i) => batchOf(PD_B.min + i));
const TS = Array.from({ length: PD_T.max - PD_T.min + 1 }, (_, i) => tokensOf(PD_T.min + i));
const ms = (s: number) => Number((s * 1e3).toFixed(4));

describe('prefill-decode data', () => {
  it('the weights are 16 GB, the KV is 128 KiB per token and 512 MiB at 4K for one request (the attention-variants example), the ridge is 150', () => {
    expect(weightBytes()).toBe(16e9);
    expect(kvBytes(1, 1)).toBe(128 * 1024);
    expect(kvBytes(1, 4096)).toBe(512 * MiB);
    expect(kvBytes(16, 32768)).toBe(64 * GiB);
    expect(RIDGE).toBe(150);
  });
  it('the linear layers do B FLOPs per byte, attention does 4 whatever the batch and the length', () => {
    for (const B of BS) for (const T of TS) {
      const d = decodeStep(B, T);
      expect(d.linearIntensity).toBe(B);
      expect(d.attnIntensity).toBe(4);
      expect(memoryBound(d.attn)).toBe(true);
    }
  });
  it('one decode step at batch 16 and 4K is the weight read plus the KV read: 4.00 + 2.15 ms', () => {
    const d = decodeStep(16, 4096);
    expect(ms(d.linear.mem)).toBe(4);
    expect(ms(d.linear.compute)).toBe(0.4267);
    expect(ms(d.attn.mem)).toBe(2.1475);
    expect(ms(d.attn.compute)).toBe(0.0573);
    expect(ms(d.step)).toBe(6.1475);
    expect(Math.round(d.throughput)).toBe(2603);
  });
  it('at small batch the step hardly grows, so throughput grows almost with B; past the ridge the linear layers become compute-bound', () => {
    expect(ms(decodeStep(1, 1024).step)).toBe(4.0336);
    expect(ms(decodeStep(8, 1024).step)).toBe(4.2684);
    expect(decodeStep(8, 1024).throughput / decodeStep(1, 1024).throughput).toBeGreaterThan(7.5);
    for (const B of BS) expect(memoryBound(decodeStep(B, 1024).linear), String(B)).toBe(B < RIDGE);
    expect(ms(decodeStep(256, 1024).step)).toBe(15.4166);
    expect(Math.round(decodeStep(256, 1024).throughput)).toBe(16605);
  });
  it('the KV read grows with B × T and does not amortise: doubling the batch doubles the attention time', () => {
    for (const T of TS) for (const B of BS.slice(0, -1)) expect(decodeStep(2 * B, T).attn.mem).toBe(2 * decodeStep(B, T).attn.mem);
    expect(ms(decodeStep(1, 131072).step)).toBe(8.295);
    expect(decodeStep(16, 32768).attn.mem).toBeGreaterThan(4 * decodeStep(16, 32768).linear.mem);
  });
  it('the weights plus the KV must fit in 80 GiB: batch 16 fits at 32K, 32 does not; 256 fits at 1K, not at 4K', () => {
    expect(HW.memory).toBe(80 * GiB);
    expect(decodeStep(16, 32768)).toMatchObject({ fits: true });
    expect(decodeStep(16, 32768).total).toBe(16e9 + 64 * GiB);
    expect(decodeStep(32, 32768).fits).toBe(false);
    expect(decodeStep(256, 1024).fits).toBe(true);
    expect(decodeStep(256, 4096).fits).toBe(false);
  });
  it('prefill is compute-bound at every length; its attention grows with T² and passes the linear layers at 128K', () => {
    for (const T of TS) {
      const p = prefillOne(T);
      expect(memoryBound(p.linear)).toBe(false);
      expect(memoryBound(p.attn)).toBe(false);
      expect(p.linearIntensity).toBe(T);
      expect(p.ttft).toBe(p.linear.compute + p.attn.compute);
    }
    expect(ms(prefillOne(1024).ttft)).toBe(27.7652);
    expect(ms(prefillOne(4096).ttft)).toBe(116.5585);
    expect(ms(prefillOne(4096).attn.compute)).toBe(7.3319);
    expect(prefillOne(131072).attn.compute).toBeGreaterThan(2 * prefillOne(131072).linear.compute);
  });
  it('formats the slider values, times and sizes', () => {
    expect(BS.map((_, i) => fmtB(i))).toEqual(['1', '2', '4', '8', '16', '32', '64', '128', '256']);
    expect([10, 12, 15, 17].map(fmtT)).toEqual(['1K', '4K', '32K', '128K']);
    expect([0.0061475, 0.0154166, 0.1165585, 11.00131].map(fmtTime)).toEqual(['6.15 ms', '15.4 ms', '116.6 ms', '11.00 s']);
    expect([512 * MiB, 64 * GiB + 16e9, 80 * GiB].map(fmtBytes)).toEqual(['512 MiB', '78.90 GiB', '80.00 GiB']);
    expect([batchOf(PD_B.initial), tokensOf(PD_T.initial)]).toEqual([16, 4096]);
  });
  it('the rows fit in the board', () => {
    expect(PX.X0 + PX.BAR_W).toBeLessThanOrEqual(PX.W - 4);
    expect(PX.LABEL_W).toBeLessThan(PX.X0);
    expect(decodeRowY(0)).toBeGreaterThan(PX.HEAD1 + 2);
    expect(decodeRowY(3) + PX.BAR_H).toBeLessThan(PX.HEAD2 - 9);
    expect(prefillRowY(0)).toBeGreaterThan(PX.HEAD2 + 2);
    expect(prefillRowY(1) + PX.BAR_H).toBeLessThanOrEqual(PX.H - 4);
  });
});

describe('PrefillDecodePlot', () => {
  it('batch 16 at 4K: reading the weights and the KV decides the step, computing decides the prefill', () => {
    const out = renderToStaticMarkup(<PrefillDecodePlot B={16} T={4096} />);
    expect(out).toContain('<div class="pdx" data-b="16" data-t="4096">');
    expect(count(out, /class="pdx__bar /g)).toBe(6);
    expect(out).toContain('<rect class="pdx__bar pdx__bar--mem" data-hl="weight" data-bar="读权重" data-w="1"');
    expect(out).toContain('<rect class="pdx__bar pdx__bar--compute pdx__bar--slack" data-bar="线性层计算" data-w="0.107"');
    expect(out).toContain('<rect class="pdx__bar pdx__bar--mem" data-hl="kv" data-bar="读 KV" data-w="0.537"');
    expect(out).toContain('<rect class="pdx__bar pdx__bar--compute pdx__bar--slack" data-bar="attention 计算" data-w="0.014"');
    expect(out).toContain('<rect class="pdx__bar pdx__bar--mem pdx__bar--slack" data-hl="ttft" data-bar="读写" data-w="0.035"');
    expect(out).toContain('<rect class="pdx__bar pdx__bar--compute" data-hl="ttft" data-bar="计算" data-w="1"');
    expect(out).toContain('decode 一步（batch 16，每个请求出 1 个 token）');
    expect(out).toContain('prefill 一个请求（4K 个 token）');
    expect(out).toContain('<p class="pdx__row" data-hl="weight">线性层：算术强度 <b data-v="lin">16</b> FLOPs/字节（拐点 150），<b data-v="linbound">受带宽限制</b>，<b data-v="lint">4.00 ms</b></p>');
    expect(out).toContain('<p class="pdx__row" data-hl="kv">attention：读 KV <b data-v="kv">8.00 GiB</b>，算术强度 <b data-v="attn">4</b>，受带宽限制，<b data-v="attnt">2.15 ms</b></p>');
    expect(out).toContain('TPOT <b data-v="tpot">6.15 ms</b>，每秒输出 <b data-v="rate">2603</b> 个 token');
    expect(out).toContain('显存：权重 14.90 GiB + KV = <b data-v="total">22.90 GiB</b>，<b data-v="fit">装得下</b>（假设显存 80.00 GiB）');
    expect(out).toContain('<b data-v="ttft">116.6 ms</b>，线性层每字节权重做 <b data-v="plin">4096</b> FLOPs</p>');
    expect(out).not.toContain('<!-- -->');
  });
  it('batch 256: the linear layers turn compute-bound at 1K, and at 4K the KV no longer fits', () => {
    const a = renderToStaticMarkup(<PrefillDecodePlot B={256} T={1024} />);
    expect(a).toContain('<rect class="pdx__bar pdx__bar--mem pdx__bar--slack" data-hl="weight" data-bar="读权重"');
    expect(a).toContain('<rect class="pdx__bar pdx__bar--compute" data-bar="线性层计算"');
    expect(a).toContain('<b data-v="linbound">受算力限制</b>');
    expect(a).toContain('<b data-v="tpot">15.4 ms</b>');
    expect(a).toContain('<b data-v="fit">装得下</b>');
    const b = renderToStaticMarkup(<PrefillDecodePlot B={256} T={4096} />);
    expect(b).toContain('<b data-v="total">142.90 GiB</b>');
    expect(b).toContain('<b data-v="fit" class="pdx__over">装不下</b>');
    expect(count(b, /data-hl="kv"/g)).toBe(3);
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/prefill-decode.test.tsx`
Expected：`Test Files  1 failed (1)`，`Error: Cannot find module '../../src/components/viz/PrefillDecodeExplorer'`（或 `../../src/lib/prefill-decode`）。

- [ ] **Step 3: 数据和几何**

新建 `src/lib/prefill-decode.ts`：

```ts
import { kvCacheBytes } from './kv-cache';

/**
 * prefill-decode「图示」：一个 8B 级的稠密 GQA 模型在一张假设的 GPU 上，decode 一步和 prefill 一个请求各花多少时间。
 * 模型的形状照「MHA / MQA / GQA / MLA」那一页的计算题（32 层、hidden 4096、32 个 query head、8 个 KV head、head 维度 128、BF16），参数按 80 亿算；
 * GPU 是假设的：显存带宽 4 TB/s、BF16 稠密算力 600 TFLOPs/s、显存 80 GiB，不对应哪一款。示意，时间按这些数精确算出。
 * 每一部分（线性层、attention）的时间取「读写」和「计算」两者中较大的那个，再把两部分加起来；不算调度、采样和 kernel 启动的开销。
 */
export const MODEL = { params: 8e9, layers: 32, hidden: 4096, kvHeads: 8, headDim: 128, bytesPerValue: 2 } as const;
export const HW = { bandwidth: 4e12, peak: 600e12, memory: 80 * 2 ** 30 } as const;
/** 拐点：算术强度高于它时受算力限制（FLOPs / 字节） */
export const RIDGE = HW.peak / HW.bandwidth;

/** batch 滑块：log₂ B，1 到 256 */
export const PD_B = { min: 0, max: 8, initial: 4 } as const;
/** 上下文滑块：log₂ T，1K 到 128K */
export const PD_T = { min: 10, max: 17, initial: 12 } as const;

/** 权重的字节数（BF16） */
export const weightBytes = (): number => MODEL.params * MODEL.bytesPerValue;
/** batch 里 B 个请求、每个 T 个 token 的 KV cache（复用 kvCacheBytes） */
export const kvBytes = (B: number, T: number): number =>
  kvCacheBytes({ layers: MODEL.layers, kvHeads: MODEL.kvHeads, headDim: MODEL.headDim, tokens: T, batch: B, bytesPerValue: MODEL.bytesPerValue });
/** 一个 query 对 t 个 key 做 attention 的 FLOPs，所有层加起来：每层 QKᵀ 和 PV 各 2·hidden·t（32 个 query head 都要算） */
export const attnFlops = (t: number): number => 4 * MODEL.hidden * MODEL.layers * t;

export interface Part {
  /** 读写的时间（秒） */
  mem: number;
  /** 计算的时间（秒） */
  compute: number;
}
/** 一部分的时间：读写和计算取大者 */
export const partTime = (p: Part): number => Math.max(p.mem, p.compute);
export const memoryBound = (p: Part): boolean => p.mem >= p.compute;

export interface Decode {
  /** 线性层：读一遍权重；每个请求一个新 token，FLOPs 是 2 乘上参数量再乘上 B */
  linear: Part;
  /** attention：每个请求读自己的 KV（T 个 token），FLOPs 是 attnFlops(T) 乘上 B */
  attn: Part;
  /** decode 一步的时间，示意里也就是 TPOT（秒） */
  step: number;
  /** 每秒输出的 token 数 */
  throughput: number;
  kv: number;
  /** 权重加 KV 的字节数 */
  total: number;
  fits: boolean;
  /** 线性层的算术强度（FLOPs / 字节），等于 B */
  linearIntensity: number;
  /** attention 的算术强度，和 B、T 无关 */
  attnIntensity: number;
}

export function decodeStep(B: number, T: number): Decode {
  const w = weightBytes();
  const kv = kvBytes(B, T);
  const linFlops = 2 * MODEL.params * B;
  const aFlops = attnFlops(T) * B;
  const linear = { mem: w / HW.bandwidth, compute: linFlops / HW.peak };
  const attn = { mem: kv / HW.bandwidth, compute: aFlops / HW.peak };
  const step = partTime(linear) + partTime(attn);
  return { linear, attn, step, throughput: B / step, kv, total: w + kv, fits: w + kv <= HW.memory, linearIntensity: linFlops / w, attnIntensity: aFlops / kv };
}

export interface Prefill {
  /** 线性层：读一遍权重，T 个 token 一起算 */
  linear: Part;
  /** attention：写一遍这 T 个 token 的 KV；因果 mask 下第 i 个 token 看 i 个 key */
  attn: Part;
  /** 一个请求单独 prefill 的时间，示意里也就是 TTFT（秒，不算排队） */
  ttft: number;
  /** 线性层每字节权重做的 FLOPs，等于 T（只数读权重；输入、输出也算上时，T 远小于 hidden 才约等于 T） */
  linearIntensity: number;
}

export function prefillOne(T: number): Prefill {
  const w = weightBytes();
  const linFlops = 2 * MODEL.params * T;
  const linear = { mem: w / HW.bandwidth, compute: linFlops / HW.peak };
  const attn = { mem: kvBytes(1, T) / HW.bandwidth, compute: (attnFlops(1) * T * (T + 1)) / 2 / HW.peak };
  return { linear, attn, ttft: partTime(linear) + partTime(attn), linearIntensity: linFlops / w };
}

export const batchOf = (v: number): number => 2 ** v;
export const tokensOf = (v: number): number => 2 ** v;
export const fmtB = (v: number): string => String(2 ** v);
export const fmtT = (v: number): string => `${2 ** (v - 10)}K`;
export function fmtTime(s: number): string {
  if (s >= 1) return `${s.toFixed(2)} s`;
  const ms = s * 1e3;
  return ms >= 10 ? `${ms.toFixed(1)} ms` : `${ms.toFixed(2)} ms`;
}
export function fmtBytes(b: number): string {
  if (b >= 2 ** 30) return `${(b / 2 ** 30).toFixed(2)} GiB`;
  return `${Math.round(b / 2 ** 20)} MiB`;
}
export const fmtRate = (x: number): string => `${Math.round(x)}`;
export const fmtIntensity = (x: number): string => (Number.isInteger(x) ? String(x) : x.toFixed(1));

/** 几何（SVG 坐标）：左边一列行名，右边是条；decode 四根条一组、prefill 两根条一组，各按组里最长的一根归一 */
export const PX = { W: 320, H: 150, LABEL_W: 84, X0: 88, BAR_W: 226, BAR_H: 9, ROW: 16, HEAD1: 12, Y1: 20, HEAD2: 98, Y2: 106 } as const;
export const decodeRowY = (i: number): number => PX.Y1 + i * PX.ROW;
export const prefillRowY = (i: number): number => PX.Y2 + i * PX.ROW;
```

时间模型（Design decision 4）：线性层和 attention 各算一次「读写的时间」和「计算的时间」，各取较大的那个，再把两部分加起来。线性层读一遍权重（$2 \times 8 \times 10^9$ 字节），FLOPs 是 $2NB$；attention 读这一批所有请求的 KV（复用 `kvCacheBytes`），FLOPs 是每层 $QK^\top$ 和 $PV$ 各 $2 \cdot d \cdot T$（32 个 query head 都要算），所以算术强度一直是 $4$（GQA 每 4 个 query head 共用一组 K、V，BF16）。prefill 一个请求：线性层 FLOPs 是 $2NT$，attention 按因果 mask 算 $T(T+1)/2$ 对，读写只算读一遍权重、写一遍 KV。拐点 $600 / 4 = 150$ FLOPs/字节是两个假设值的比，不对应哪一款 GPU（E13）。

- [ ] **Step 4: 组件**

新建 `src/components/viz/PrefillDecodeExplorer.tsx`：

```tsx
import { batchOf, decodeRowY, decodeStep, fmtB, fmtBytes, fmtIntensity, fmtRate, fmtT, fmtTime, HW, memoryBound, MODEL, PD_B, PD_T, prefillOne, prefillRowY, PX, RIDGE, tokensOf, weightBytes } from '../../lib/prefill-decode';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  /** batch 里的请求数 */
  B: number;
  /** 每个请求的上下文长度（token 数） */
  T: number;
}

interface Bar {
  name: string;
  /** 秒 */
  t: number;
  kind: 'mem' | 'compute';
  /** 这一部分的时间是不是由这根条决定（读写和计算里较大的那个） */
  binding: boolean;
  hl?: string;
}

const r3 = (x: number) => Number(x.toFixed(3));

function Bars({ bars, y }: { bars: Bar[]; y: (i: number) => number }) {
  const max = Math.max(...bars.map((b) => b.t));
  return bars.map((b, i) => {
    const w = b.t / max;
    return (
      <g key={b.name}>
        <text className="pdx__label" x={PX.LABEL_W} y={y(i) + PX.BAR_H - 1} textAnchor="end">
          {b.name}
        </text>
        <rect
          className={`pdx__bar pdx__bar--${b.kind}${b.binding ? '' : ' pdx__bar--slack'}`}
          data-hl={b.hl}
          data-bar={b.name}
          data-w={r3(w)}
          x={PX.X0}
          y={y(i)}
          width={Math.max(0.5, w * PX.BAR_W)}
          height={PX.BAR_H}
          rx={1.5}
        />
      </g>
    );
  });
}

/**
 * decode 一步和 prefill 一个请求的时间：上面四根条是 decode 一步里线性层和 attention 各自的读写和计算，下面两根是一个请求单独 prefill 的读写和计算；
 * 每组按组里最长的一根归一。主色是读写，紫色是计算；每一部分里较短的那根颜色淡，这一部分的时间由较长的那根决定。
 * 联动 key：weight（读权重的条和线性层那一行读数）、kv（读 KV 的条和 attention、显存两行读数）、ttft（prefill 的两根条和 TTFT 那一行读数）。
 */
export function PrefillDecodePlot({ B, T }: Props) {
  const d = decodeStep(B, T);
  const p = prefillOne(T);
  const linMem = memoryBound(d.linear);
  const decodeBars: Bar[] = [
    { name: '读权重', t: d.linear.mem, kind: 'mem', binding: linMem, hl: 'weight' },
    { name: '线性层计算', t: d.linear.compute, kind: 'compute', binding: !linMem },
    { name: '读 KV', t: d.attn.mem, kind: 'mem', binding: memoryBound(d.attn), hl: 'kv' },
    { name: 'attention 计算', t: d.attn.compute, kind: 'compute', binding: !memoryBound(d.attn) },
  ];
  const pMem = p.linear.mem + p.attn.mem;
  const pCompute = p.linear.compute + p.attn.compute;
  const prefillBars: Bar[] = [
    { name: '读写', t: pMem, kind: 'mem', binding: pMem >= pCompute, hl: 'ttft' },
    { name: '计算', t: pCompute, kind: 'compute', binding: pCompute > pMem, hl: 'ttft' },
  ];
  return (
    <div className="pdx" data-b={B} data-t={T}>
      <Board width={PX.W} height={PX.H} label={`batch ${B}、上下文 ${T} 个 token：decode 一步 ${fmtTime(d.step)}，一个请求单独 prefill ${fmtTime(p.ttft)}`} framed={false}>
        <text className="pdx__head" x={4} y={PX.HEAD1}>
          {`decode 一步（batch ${B}，每个请求出 1 个 token）`}
        </text>
        <Bars bars={decodeBars} y={decodeRowY} />
        <text className="pdx__head" x={4} y={PX.HEAD2}>
          {`prefill 一个请求（${T / 1024}K 个 token）`}
        </text>
        <Bars bars={prefillBars} y={prefillRowY} />
      </Board>
      <div className="pdx__read mono">
        <p className="pdx__row" data-hl="weight">
          {'线性层：算术强度 '}
          <b data-v="lin">{fmtIntensity(d.linearIntensity)}</b>
          {` FLOPs/字节（拐点 ${RIDGE}），`}
          <b data-v="linbound">{linMem ? '受带宽限制' : '受算力限制'}</b>
          {'，'}
          <b data-v="lint">{fmtTime(Math.max(d.linear.mem, d.linear.compute))}</b>
        </p>
        <p className="pdx__row" data-hl="kv">
          {'attention：读 KV '}
          <b data-v="kv">{fmtBytes(d.kv)}</b>
          {'，算术强度 '}
          <b data-v="attn">{fmtIntensity(d.attnIntensity)}</b>
          {'，受带宽限制，'}
          <b data-v="attnt">{fmtTime(Math.max(d.attn.mem, d.attn.compute))}</b>
        </p>
        <p className="pdx__row">
          {'TPOT '}
          <b data-v="tpot">{fmtTime(d.step)}</b>
          {'，每秒输出 '}
          <b data-v="rate">{fmtRate(d.throughput)}</b>
          {' 个 token'}
        </p>
        <p className="pdx__row" data-hl="kv">
          {`显存：权重 ${fmtBytes(weightBytes())} + KV = `}
          <b data-v="total">{fmtBytes(d.total)}</b>
          {'，'}
          <b data-v="fit" className={d.fits ? undefined : 'pdx__over'}>
            {d.fits ? '装得下' : '装不下'}
          </b>
          {`（假设显存 ${fmtBytes(HW.memory)}）`}
        </p>
        <p className="pdx__row" data-hl="ttft">
          {'TTFT（单独 prefill，不算排队）'}
          <b data-v="ttft">{fmtTime(p.ttft)}</b>
          {'，线性层每字节权重做 '}
          <b data-v="plin">{fmtIntensity(p.linearIntensity)}</b>
          {' FLOPs'}
        </p>
      </div>
    </div>
  );
}

/** 拖动 batch 和上下文长度，看 decode 一步、prefill 一个请求各被什么限制（prefill-decode 页「图示」） */
export default function PrefillDecodeExplorer() {
  return (
    <Explorable
      label="8B 级的稠密模型：拖动 batch 和上下文长度，看 decode 一步和一个请求单独 prefill 的读写、计算时间"
      params={[
        { key: 'b', label: 'batch', min: PD_B.min, max: PD_B.max, initial: PD_B.initial, format: fmtB },
        { key: 't', label: '上下文长度', min: PD_T.min, max: PD_T.max, initial: PD_T.initial, format: fmtT },
      ]}
    >
      {({ b, t }) => (
        <>
          <PrefillDecodePlot B={batchOf(b)} T={tokensOf(t)} />
          <p className="pdx__note">
            {`示意：8B 级的稠密 GQA 模型（${MODEL.layers} 层、${MODEL.kvHeads} 个 KV head、head 维度 ${MODEL.headDim}、BF16，参数按 80 亿算），假设的 GPU 显存带宽 4 TB/s、BF16 算力 600 TFLOPs/s，不对应哪一款。每一部分取读写和计算中较大的那个，不算调度、采样和 kernel 启动的开销；prefill 的读写只算读一遍权重、写一遍 KV。时间按这些数精确算出。`}
          </p>
        </>
      )}
    </Explorable>
  );
}
```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/prefill-decode.test.tsx`
Expected：`Tests  11 passed (11)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- PrefillDecodeExplorer（prefill-decode 的可调图：decode 一步和 prefill 一个请求的读写与计算） ---------- */
.pdx .viz-svg { max-width: 460px; margin: 4px auto 8px; }
.viz-svg .pdx__head { font-size: 9px; font-weight: 600; fill: var(--text); }
.viz-svg .pdx__label { font-size: 9px; fill: var(--text-2); }
.pdx__bar--mem { fill: var(--accent); }
.pdx__bar--compute { fill: var(--viz-latent); }
/* 一部分里较短的那根：颜色淡，这一部分的时间由另一根决定 */
.pdx__bar--slack { fill-opacity: 0.3; }
.pdx__read { margin: 0; font-size: 0.8rem; line-height: 1.7; }
.pdx__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.pdx__read b { color: var(--accent); }
.pdx__read b.pdx__over { color: var(--warn-text); }
.pdx__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
.pdx__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

条是实心的 `rect`，没有虚线色块（D41）、没有透明的命中层（D48）。较短的那根只是 `fill-opacity: 0.3`，颜色词写「颜色淡」，两个主题都成立。读数里装不下时的「装不下」用 `--warn-text`，其余数字用 `--accent`；本计划不加新的文字和背景组合，`tests/unit/contrast.test.ts` 不用改。SVG 里的文字在 Task 2 的 E2E 里用 `getComputedTextLength()` 量（D43）。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/prefill-decode.test.tsx`，看到失败后恢复（先 `cp src/lib/prefill-decode.ts .superpowers/sdd/8a-logs/prefill-decode.ts.bak`，看完 `cp` 回来，再 `cmp` 确认一样）：
1. 整步取一次大者（读写全加起来和计算全加起来比）：`const step = partTime(linear) + partTime(attn);` 改成 `const step = Math.max(linear.mem + attn.mem, linear.compute + attn.compute);`：`2 failed`。
2. prefill 的 attention 不按因果减半：`(attnFlops(1) * T * (T + 1)) / 2 / HW.peak` 改成 `(attnFlops(1) * T * T) / HW.peak`：`2 failed`。
3. attention 的 FLOPs 只按 KV head 算（忘了 32 个 query head 都要算）：`4 * MODEL.hidden * MODEL.layers * t` 改成 `4 * MODEL.kvHeads * MODEL.headDim * MODEL.layers * t`：`4 failed`。
4. 线性层的算术强度把 KV 也算进分母：`linearIntensity: linFlops / w, attnIntensity` 改成 `linearIntensity: linFlops / (w + kv), attnIntensity`：`2 failed`。
5. 显存按 80 GB 而不是 80 GiB：`memory: 80 * 2 ** 30 }` 改成 `memory: 80e9 }`：`2 failed`。
6. 永远当成受带宽限制：`export const memoryBound = (p: Part): boolean => p.mem >= p.compute;` 改成 `export const memoryBound = (p: Part): boolean => true;`：`3 failed`。

第 1 条在 Task 2 的 Python 一侧有对应的错误（`decode_step_time` 整步取一次大者），那边的测试也抓得住；第 3 条对应 Python 测试里 `attn_flops` 的写法（`4 * HIDDEN * L * T * B`），两边用同一组数。

- [ ] **Step 8: README**

`README.md`，图组件清单，在 `MlpBackpropStepper` 那一条前面（7c 加的 `LoopDepthPanel` 那一条后面）：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `PrefillDecodeExplorer`（prefill-decode，`client:visible`）：Explorable，滑块是 batch（1 到 256，按 2 的幂）和上下文长度（1K 到 128K，按 2 的幂）。一个 8B 级的稠密 GQA 模型（32 层、8 个 KV head、head 维度 128、BF16）在一张假设的 GPU（显存带宽 4 TB/s、BF16 算力 600 TFLOPs/s、显存 80 GiB，拐点 150 FLOPs/字节，不对应哪一款）上：上面四根条是 decode 一步里线性层和 attention 各自的读写和计算，下面两根是一个请求单独 prefill 的读写和计算，每组按组里最长的一根归一；主色是读写，紫色是计算，每一部分里较短的那根颜色淡。读数是线性层的算术强度（等于 batch）和受什么限制、attention 读多少 KV（算术强度一直是 4，受带宽限制）、TPOT 和每秒输出的 token 数、权重加 KV 装不装得下（装不下用警示色）、TTFT（单独 prefill，不算排队）。联动 key：`weight`（读权重的条和线性层那一行）、`kv`（读 KV 的条和 attention、显存两行）、`ttft`（prefill 的两根条和 TTFT 那一行）。数据和几何在 `src/lib/prefill-decode.ts`（KV 用 `kvCacheBytes` 算），和 `solutions/inference/prefill_decode.py` 的 `decode_step_time` 用同一套算法、算出同样的时间。读数的行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `pdx__` 一节。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  85 passed (85)`、`Tests  618 passed (618)`；pytest `408 passed`；`61 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`785 passed`、`11 skipped`（这个任务只加单元测试）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/prefill-decode.ts src/components/viz/PrefillDecodeExplorer.tsx tests/unit/prefill-decode.test.tsx src/styles/viz.css README.md
git commit -m "feat: PrefillDecodeExplorer for prefill-decode (an 8B-class dense GQA model on an assumed GPU: one decode step split into the weight read, the KV read and their compute, and one request's prefill; batch and context sliders, arithmetic intensity, TPOT, throughput, KV total and whether it fits, TTFT)"
```

---

### Task 2: prefill-decode 知识点（增量解码、算术强度和 decode 一步时间的 NumPy 解法 + 页面 + E2E），inference 模块的第一页；登记 `TTFT`、`TPOT`、`SLO`，`KV` 指向本页；从 attention-variants、test-time-scaling 指过来

**推荐模型：** standard（内容照抄；已有的页只加一句）

**Files:**
- Create: `solutions/inference/prefill_decode.py`、`solutions/inference/test_prefill_decode.py`、`tests/e2e/prefill-decode.spec.ts`、`src/content/topics/inference/prefill-decode.mdx`
- Modify: `src/data/glossary.ts`（`TTFT`、`TPOT`、`SLO`，`KV` 加 `topic`）、`src/content/topics/transformer/attention-variants.mdx`（一句，已审）、`src/content/topics/reasoning/test-time-scaling.mdx`（一句）、`tests/e2e/glossary.spec.ts`（attention-variants 的缩写列表）、`pytest.ini`（注释）、`README.md`（联动 key、现有的解法、`pythonpath` 那一句）

**Interfaces:**
- Consumes：Task 1 的 `PrefillDecodeExplorer`（`client:visible`）和它的联动 key `weight`、`kv`、`ttft`；`solutions/transformer/attention_basics.py` 的 `causal_mask(T, S=None)`、`sdpa(q, k, v, mask=None)`（NumPy；`pytest.ini` 的 `pythonpath` 已经有 `solutions/transformer`）。
- Produces：
  - `prefill(x, wq, wk, wv)` → `(out, (k, v))`；`decode_step(x_t, cache, wq, wk, wv)` → `(out, cache)`（`x_t` 是 `(1, d)`）；`incremental_decode(x, wq, wk, wv, n_prompt)` → `(out, cache)`；`kv_cache_bytes(layers, kv_heads, head_dim, tokens, batch, bytes_per_value)`；`decode_arithmetic_intensity(B, d_in, d_out, bytes_per_value=2)`；`decode_step_time(params, batch, kv_bytes, attn_flops, bandwidth, peak, bytes_per_value=2)`（秒）。
  - 页面 `inference/prefill-decode`（标题「Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT」），题目 id：`prefill-compare`（对比）、`prefill-intensity`（计算）、`prefill-metrics`（概念）、`prefill-kv-cache`（概念）、`prefill-estimate`（计算）、`prefill-code`（手撕）。`related: []`（Task 4、6 补）。
  - `@hl` 行：`ttft`（`prefill` 里带因果 mask 的 attention）、`kv`（`decode_step` 里把新的 K 拼进 cache）、`weight`（`decode_step_time` 里线性层取大者）。
  - 词表：`TTFT`、`TPOT`、`SLO` 和 `KV` 的 `topic` 都是 `prefill-decode`。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/inference/test_prefill_decode.py`：

```python
import numpy as np
import pytest

from attention_basics import causal_mask, sdpa
from prefill_decode import decode_arithmetic_intensity, decode_step, decode_step_time, incremental_decode, kv_cache_bytes, prefill

# 和 src/lib/prefill-decode.ts 同一个配置：8B 级的稠密 GQA 模型（32 层、hidden 4096、8 个 KV head、head 维度 128、BF16），假设的 GPU 4 TB/s、600 TFLOPs/s
P, L, HIDDEN, KVH, DH = 8e9, 32, 4096, 8, 128
BW, PEAK = 4e12, 600e12


def make(T=10, d=8, dh=6, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((T, d))
    wq, wk, wv = (rng.standard_normal((d, dh)) / np.sqrt(d) for _ in range(3))
    return x, wq, wk, wv


def full(x, wq, wk, wv):
    return sdpa(x @ wq, x @ wk, x @ wv, causal_mask(len(x)))


@pytest.mark.parametrize("n_prompt", [1, 4, 10])
def test_incremental_decode_equals_recomputing_the_whole_sequence(n_prompt):
    x, wq, wk, wv = make()
    out, (k, v) = incremental_decode(x, wq, wk, wv, n_prompt)
    assert out.shape == (10, 6)
    np.testing.assert_allclose(out, full(x, wq, wk, wv), atol=1e-12)
    np.testing.assert_allclose(k, x @ wk, atol=1e-12)
    np.testing.assert_allclose(v, x @ wv, atol=1e-12)


def test_the_cache_grows_by_one_token_per_decode_step():
    x, wq, wk, wv = make()
    _, cache = prefill(x[:4], wq, wk, wv)
    assert cache[0].shape == (4, 6)
    for t in range(4, 10):
        o, cache = decode_step(x[t:t + 1], cache, wq, wk, wv)
        assert o.shape == (1, 6)
        assert cache[0].shape == cache[1].shape == (t + 1, 6)


def test_a_decode_step_does_not_see_later_tokens_and_does_not_redo_the_prompt():
    x, wq, wk, wv = make()
    out, _ = incremental_decode(x, wq, wk, wv, 4)
    y = x.copy()
    y[7:] += 5.0
    out2, _ = incremental_decode(y, wq, wk, wv, 4)
    np.testing.assert_allclose(out2[:7], out[:7], atol=1e-12)
    # decode 只用 cache 里的 K、V：把 cache 换掉，输出跟着变
    _, cache = prefill(x[:4], wq, wk, wv)
    o1, _ = decode_step(x[4:5], cache, wq, wk, wv)
    o2, _ = decode_step(x[4:5], (cache[0], cache[1] * 0), wq, wk, wv)
    assert not np.allclose(o1, o2)


def test_kv_bytes_match_the_attention_variants_example():
    # 「MHA / MQA / GQA / MLA」那一页的计算题：32 层、8 个 KV head、head 维度 128、BF16、4096 个 token、batch 1
    assert kv_cache_bytes(32, 8, 128, 4096, 1, 2) == 512 * 2**20
    assert kv_cache_bytes(32, 32, 128, 4096, 1, 2) == 2 * 2**30
    assert kv_cache_bytes(32, 8, 128, 1, 1, 2) == 128 * 1024


def test_decode_arithmetic_intensity_tends_to_the_batch_size():
    for B in [1, 8, 64]:
        assert abs(decode_arithmetic_intensity(B, 2**16, 2**16) - B) / B < 0.01
        # 方阵时正好是 B·d / (d + 2B)
        assert decode_arithmetic_intensity(B, 128, 128) == pytest.approx(B * 128 / (128 + 2 * B))
    assert decode_arithmetic_intensity(64, 128, 128) == pytest.approx(32)
    # FP32 的权重多一倍字节，强度减半
    assert decode_arithmetic_intensity(8, 2**16, 2**16, 4) == pytest.approx(decode_arithmetic_intensity(8, 2**16, 2**16, 2) / 2)


def step(B, T):
    return decode_step_time(P, B, kv_cache_bytes(L, KVH, DH, T, B, 2), 4 * HIDDEN * L * T * B, BW, PEAK)


def test_decode_step_time_matches_the_figure():
    # 和 tests/unit/prefill-decode.test.tsx 的数一样（毫秒）
    assert round(step(16, 4096) * 1e3, 4) == 6.1475
    assert round(step(1, 1024) * 1e3, 4) == 4.0336
    assert round(step(256, 1024) * 1e3, 4) == 15.4166
    assert round(step(1, 131072) * 1e3, 4) == 8.295


def test_small_batches_are_almost_free_but_the_kv_read_never_amortises():
    assert step(8, 1024) / step(1, 1024) < 1.06
    # 线性层的时间：读权重的 4 ms，batch 128 以内不变；过了拐点（150）随 batch 增长
    assert decode_step_time(P, 128, 0, 0, BW, PEAK) == decode_step_time(P, 1, 0, 0, BW, PEAK) == pytest.approx(4e-3)
    assert decode_step_time(P, 256, 0, 0, BW, PEAK) == pytest.approx(2 * P * 256 / PEAK)
    for T in [1024, 32768]:
        # attention 的时间：batch 翻倍就翻倍
        a1 = step(16, T) - decode_step_time(P, 16, 0, 0, BW, PEAK)
        a2 = step(32, T) - decode_step_time(P, 32, 0, 0, BW, PEAK)
        assert a2 == pytest.approx(2 * a1)
```

`test_decode_step_time_matches_the_figure` 和 Task 1 的单元测试用同一组数（同一个模型、同一张假设的 GPU、同一种取大者的算法），四个时间和图里一样。`attn_flops` 写成 `4 * HIDDEN * L * T * B`：32 个 query head 都要算，和 TS 一侧的 `attnFlops` 一样。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/inference/test_prefill_decode.py`
Expected：`1 error`，收集时 `ModuleNotFoundError: No module named 'prefill_decode'`。

- [ ] **Step 3: 实现**

`solutions/inference/` 是新目录（Step 1 的测试文件已经建了它）。

新建 `solutions/inference/prefill_decode.py`：

```python
"""Prefill 与 decode：带 KV cache 的增量解码、decode 时线性层的算术强度和 decode 一步的时间，NumPy。
一层单头 attention 的玩具：prefill 一次算完整个提示，把 K、V 存进 cache；decode 每一步只算新 token 的 Q、K、V，
把 K、V 拼到 cache 末尾，再让这一个 query 看全部 cache。decode_step_time 和 prefill-decode 页图里的算法一样。"""
import numpy as np

from attention_basics import causal_mask, sdpa


# @region:main
def prefill(x, wq, wk, wv):
    # @step:1 prefill：提示的 T 个 token 一次算完，矩阵乘的输入是 (T, d)，K、V 存进 cache
    q, k, v = x @ wq, x @ wk, x @ wv
    out = sdpa(q, k, v, causal_mask(len(x)))  # @hl:ttft
    return out, (k, v)


def decode_step(x_t, cache, wq, wk, wv):
    # @step:2 decode 一步：x_t 是 (1, d)，只算这个新 token 的 Q、K、V
    k_cache, v_cache = cache
    q, k, v = x_t @ wq, x_t @ wk, x_t @ wv
    # ⚠️ 新的 K、V 先拼进 cache 再做 attention：新 token 也要看自己
    k_cache = np.concatenate([k_cache, k])  # @hl:kv
    v_cache = np.concatenate([v_cache, v])
    # 💡 新 token 排在最后，cache 里的每个 token 它都看得见，不用 mask
    return sdpa(q, k_cache, v_cache), (k_cache, v_cache)


def incremental_decode(x, wq, wk, wv, n_prompt):
    # @step:3 前 n_prompt 个 token 是提示，一次 prefill；后面的 token 一个一个 decode
    out, cache = prefill(x[:n_prompt], wq, wk, wv)
    outs = [out]
    for t in range(n_prompt, len(x)):
        o, cache = decode_step(x[t:t + 1], cache, wq, wk, wv)
        outs.append(o)
    return np.concatenate(outs), cache


def kv_cache_bytes(layers, kv_heads, head_dim, tokens, batch, bytes_per_value):
    # @step:4 KV cache 的字节数：每层、每个 KV head、每个 token 存 K 和 V 两个 head_dim 维的向量
    return 2 * layers * kv_heads * head_dim * tokens * batch * bytes_per_value


def decode_arithmetic_intensity(B, d_in, d_out, bytes_per_value=2):
    # @step:5 decode 时 B 个请求各有 1 个新 token，过一个 d_in × d_out 的线性层：(B, d_in) 乘 (d_in, d_out)
    flops = 2 * B * d_in * d_out
    # 💡 权重只读一遍，B 个请求共用；输入、输出每个请求各一份。d 远大于 B 时强度趋近 B
    moved = bytes_per_value * (d_in * d_out + B * d_in + B * d_out)
    return flops / moved


def decode_step_time(params, batch, kv_bytes, attn_flops, bandwidth, peak, bytes_per_value=2):
    # @step:6 decode 一步的时间：线性层和 attention 各取读写和计算中较大的那个，再加起来
    linear = max(params * bytes_per_value / bandwidth, 2 * params * batch / peak)  # @hl:weight
    # ⚠️ attention 每个请求读自己的 KV，batch 变大时读的字节跟着变多，算术强度不随 batch 提高
    attention = max(kv_bytes / bandwidth, attn_flops / peak)
    return linear + attention
# @endregion
```

一层单头的玩具：真实模型每一层都有自己的 cache，多头时每个 head 一份，道理一样。`decode_step` 里新 token 排在最后，cache 里的每个 token 它都看得见，所以不传 mask；`attention_basics` 的 `causal_mask(T, S)` 按右下角对齐，传 `causal_mask(1, S)` 结果也一样。

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm run test:py -- solutions/inference/test_prefill_decode.py`
Expected：`9 passed`。

Run: `npm run test:py`
Expected：`417 passed`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

先执行 `find solutions -name __pycache__ -prune -exec rm -rf {} +`。改之前 `cp solutions/inference/prefill_decode.py .superpowers/sdd/8a-logs/prefill_decode.py.bak`。每次只做一处改动（原文在文件里恰好出现一次），跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/inference/test_prefill_decode.py -o addopts=`，看完 `cp .superpowers/sdd/8a-logs/prefill_decode.py.bak solutions/inference/prefill_decode.py` 改回去：
1. 整步取一次大者：把 `    return linear + attention` 改成 `    return max(params * bytes_per_value / bandwidth + kv_bytes / bandwidth, 2 * params * batch / peak + attn_flops / peak)`。Expected：`1 failed, 8 passed`（`test_decode_step_time_matches_the_figure`）。
2. 新 token 不看自己（先算再拼）：把 `    return sdpa(q, k_cache, v_cache), (k_cache, v_cache)` 改成 `    return sdpa(q, cache[0], cache[1]), (k_cache, v_cache)`。Expected：`2 failed, 7 passed`（`test_incremental_decode_equals_recomputing_the_whole_sequence[1]`、`[4]`；`[10]` 没有 decode 步）。
3. KV 只算 K：把 `    return 2 * layers * kv_heads` 改成 `    return layers * kv_heads`。Expected：`2 failed, 7 passed`（`test_decode_step_time_matches_the_figure`、`test_kv_bytes_match_the_attention_variants_example`）。
4. 算术强度只数权重：把 `    moved = bytes_per_value * (d_in * d_out + B * d_in + B * d_out)` 改成 `    moved = bytes_per_value * d_in * d_out`。Expected：`1 failed, 8 passed`（`test_decode_arithmetic_intensity_tends_to_the_batch_size`）。
5. prefill 忘了因果 mask：把 `    out = sdpa(q, k, v, causal_mask(len(x)))  # @hl:ttft` 改成 `    out = sdpa(q, k, v)  # @hl:ttft`。Expected：`2 failed, 7 passed`（`test_incremental_decode_equals_recomputing_the_whole_sequence[4]`、`[10]`；只有 1 个提示 token 时 mask 不起作用）。
6. 线性层的计算不乘 batch：把 `2 * params * batch / peak)  # @hl:weight` 改成 `2 * params / peak)  # @hl:weight`。Expected：`2 failed, 7 passed`（`test_decode_step_time_matches_the_figure`、`test_small_batches_are_almost_free_but_the_kv_read_never_amortises`）。

第 1 条和 Task 1 的 TS 一侧第 1 条（整步取一次大者）是同一个错误，两边都抓得住；第 6 条对应 TS 一侧「batch 256 时线性层受算力限制」的那几条断言。

恢复后 `cmp .superpowers/sdd/8a-logs/prefill_decode.py.bak solutions/inference/prefill_decode.py` 没有输出，再跑一次，`9 passed`。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/prefill-decode.spec.ts`：

```ts
import { expect, test, type Locator } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'inference/prefill-decode/';
const TITLE = '「Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT」那一页';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';

const readouts = async (fig: Locator, want: Record<string, string>) => {
  for (const [key, text] of Object.entries(want)) await expect(fig.locator(`[data-v="${key}"]`), key).toHaveText(text);
};

test('the explorable: small batches share one weight read, the KV read grows with batch and context, and the KV decides what fits', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  const slider = (name: string) => fig.getByRole('slider', { name, exact: true });
  const plot = fig.locator('.pdx');
  await expect(slider('batch')).toHaveAttribute('aria-valuetext', '16');
  await expect(slider('上下文长度')).toHaveAttribute('aria-valuetext', '4K');
  await expect(fig.locator('.pdx__bar')).toHaveCount(6);
  await readouts(fig, { lin: '16', linbound: '受带宽限制', lint: '4.00 ms', kv: '8.00 GiB', attn: '4', attnt: '2.15 ms', tpot: '6.15 ms', rate: '2603', total: '22.90 GiB', fit: '装得下', ttft: '116.6 ms', plin: '4096' });
  // batch 1、上下文 1K：几乎只剩读权重
  await slider('batch').focus();
  await slider('batch').press('Home');
  await slider('上下文长度').focus();
  await slider('上下文长度').press('Home');
  await expect(plot).toHaveAttribute('data-b', '1');
  await expect(plot).toHaveAttribute('data-t', '1024');
  await readouts(fig, { lin: '1', lint: '4.00 ms', kv: '128 MiB', tpot: '4.03 ms', rate: '248', ttft: '27.8 ms', plin: '1024' });
  // batch 8：一步只多了约 6%，吞吐接近 8 倍
  await slider('batch').focus();
  for (let i = 0; i < 3; i++) await slider('batch').press('ArrowRight');
  await expect(slider('batch')).toHaveAttribute('aria-valuetext', '8');
  await readouts(fig, { tpot: '4.27 ms', rate: '1874' });
  // batch 256：线性层受算力限制，读 KV 仍受带宽限制
  await slider('batch').press('End');
  await expect(slider('batch')).toHaveAttribute('aria-valuetext', '256');
  await readouts(fig, { lin: '256', linbound: '受算力限制', lint: '6.83 ms', kv: '32.00 GiB', attn: '4', attnt: '8.59 ms', tpot: '15.4 ms', rate: '16605', total: '46.90 GiB', fit: '装得下' });
  await expect(fig.locator('.pdx__bar--slack[data-bar="读权重"]')).toHaveCount(1);
  // 上下文 4K：装不下
  await slider('上下文长度').focus();
  await slider('上下文长度').press('ArrowRight');
  await slider('上下文长度').press('ArrowRight');
  await expect(slider('上下文长度')).toHaveAttribute('aria-valuetext', '4K');
  await readouts(fig, { total: '142.90 GiB', fit: '装不下' });
  await expect(fig.locator('[data-v="fit"]')).toHaveClass(/pdx__over/);
  // batch 16、上下文 32K：读 KV 压过读权重
  await slider('batch').focus();
  for (let i = 0; i < 4; i++) await slider('batch').press('ArrowLeft');
  await slider('上下文长度').focus();
  for (let i = 0; i < 3; i++) await slider('上下文长度').press('ArrowRight');
  await expect(plot).toHaveAttribute('data-b', '16');
  await expect(plot).toHaveAttribute('data-t', '32768');
  await readouts(fig, { kv: '64.00 GiB', attnt: '17.2 ms', tpot: '21.2 ms', rate: '755', total: '78.90 GiB', fit: '装得下' });
  await expect(fig.locator('[data-bar="读 KV"]')).toHaveAttribute('data-w', '1');
  expect(errors).toEqual([]);
});

test('pointing at a bar or a readout lights the same thing in the figure and its line of code', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  await point(fig.locator('[data-bar="读权重"]'), mobile);
  // 读权重的条 + 线性层那一行读数 + 代码一行
  await expect(fig.locator('.pdx__row[data-hl-on] [data-v="lin"]')).toHaveText('16');
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('linear = max(params * bytes_per_value / bandwidth, 2 * params * batch / peak)');
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  await point(fig.locator('[data-bar="读 KV"]'), mobile);
  // 读 KV 的条 + attention、显存两行读数 + 代码一行
  await expect(fig.locator('.pdx__row[data-hl-on]')).toHaveCount(2);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('k_cache = np.concatenate([k_cache, k])');
  await expect(page.locator('[data-hl-on]')).toHaveCount(4);
  await point(fig.locator('.pdx__row[data-hl="ttft"]'), mobile);
  // prefill 的两根条 + TTFT 那一行 + 代码一行
  await expect(fig.locator('.pdx__bar[data-hl-on]')).toHaveCount(2);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('out = sdpa(q, k, v, causal_mask(len(x)))');
  await expect(page.locator('[data-hl-on]')).toHaveCount(4);
});

test('each linked line of the code lights its bars and readouts', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  await hydrate(page, FIG);
  const code = page.locator(CODE);
  for (const [key, text, n] of [
    ['weight', 'linear = max(params * bytes_per_value / bandwidth, 2 * params * batch / peak)', 3],
    ['kv', 'k_cache = np.concatenate([k_cache, k])', 4],
    ['ttft', 'out = sdpa(q, k, v, causal_mask(len(x)))', 4],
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
  await expect(code.locator('.ac__file')).toHaveText('solutions/inference/prefill_decode.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def prefill(x, wq, wk, wv):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 6 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(2);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  for (const title of ['MHA / MQA / GQA / MLA', 'SDPA 与 causal mask', 'RoPE 旋转位置编码', 'Test-time compute scaling：顺序、并行与搜索', '混合架构：线性层与 attention 层怎么配比']) {
    await expect(page.locator('.article'), title).toContainText(`「${title}」那一页`);
  }
});

test('read bars keep the accent fill, compute bars the latent colour, and a KV that does not fit the warning colour in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  const accent = await tokenColor(page, '--accent');
  const fill = (bar: string) => fig.locator(`[data-bar="${bar}"]`).evaluate((el) => getComputedStyle(el).fill);
  expect(await fill('读权重')).toBe(accent);
  expect(await fill('读 KV')).toBe(accent);
  expect(await fill('线性层计算')).toBe(await tokenColor(page, '--viz-latent'));
  expect(await fill('计算')).toBe(await tokenColor(page, '--viz-latent'));
  expect(await fig.locator('[data-v="tpot"]').evaluate((el) => getComputedStyle(el).color)).toBe(accent);
  await fig.getByRole('slider', { name: 'batch', exact: true }).focus();
  await fig.getByRole('slider', { name: 'batch', exact: true }).press('End');
  expect(await fig.locator('[data-v="fit"]').evaluate((el) => getComputedStyle(el).color)).toBe(await tokenColor(page, '--warn-text'));
});

test('the figure fits and its labels stay inside their columns at the longest values', async ({ page }) => {
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  await expectFiguresFit(page);
  for (const name of ['batch', '上下文长度']) {
    await fig.getByRole('slider', { name, exact: true }).focus();
    await fig.getByRole('slider', { name, exact: true }).press('End'); // batch 256、128K：组标题最长
  }
  await expectFiguresFit(page);
  // 行名右对齐在 x = 84，左边留 3；组标题从 x = 4 起，右边留 3（viewBox 宽 320）
  const labels = await fig.locator('.pdx__label').evaluateAll((els) => els.map((el) => (el as SVGTextContentElement).getComputedTextLength()));
  expect(labels).toHaveLength(6);
  for (const w of labels) expect(w).toBeLessThanOrEqual(84 - 3);
  const heads = await fig.locator('.pdx__head').evaluateAll((els) => els.map((el) => (el as SVGTextContentElement).getComputedTextLength()));
  expect(heads).toHaveLength(2);
  for (const w of heads) expect(w).toBeLessThanOrEqual(320 - 4 - 3);
});

test('the glossary sends TTFT, TPOT, SLO and KV here, and attention-variants and test-time-scaling point here', async ({ page }) => {
  await page.goto(URL);
  for (const id of ['#gl-ttft', '#gl-tpot', '#gl-slo', '#gl-kv']) {
    await expect(page.locator(id), id).toHaveCount(1);
    await expect(page.locator(`${id} .gl-pop__link`), id).toHaveCount(0); // 当前页就是详解
  }
  await expect(page.locator('#related a')).toHaveCount(0);
  for (const other of ['transformer/attention-variants', 'reasoning/test-time-scaling']) {
    await page.goto(`${other}/`);
    await expect(page.locator('.article'), other).toContainText(TITLE);
    await expect(page.locator('#gl-ttft .gl-pop__link'), other).toHaveAttribute('href', /inference\/prefill-decode\/$/);
  }
});

test('the inference module lists prefill-decode first, with code, and the home page links the module', async ({ page }) => {
  await page.goto('inference/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids[0]).toBe('prefill-decode');
  const card = page.locator('article[data-topic="prefill-decode"]');
  await expect(card).toContainText('6 道面试题 · 含手撕');
  await page.goto('./');
  await expect(page.locator('a[data-module="inference"]')).toHaveAttribute('href', /inference\/$/);
});
```

高亮的个数：`weight` 是读权重的条、线性层那一行读数和代码一行，共 3；`kv` 是读 KV 的条、attention 和显存两行读数和代码一行，共 4；`ttft` 是 prefill 的两根条、TTFT 那一行读数和代码一行，共 4。滑块用键盘操作（`Home`、`End`、方向键），读数和单元测试里的同一组数一致。最后两条测试查词表的弹出框（本页的 4 个词条没有「详解」链接，attention-variants、test-time-scaling 上 `TTFT` 的「详解」指向本页）、模块页和首页。

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/prefill-decode.spec.ts`
Expected：`61 page(s) built`；`16 failed`（页面还不存在）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 8: 写页面**

`src/content/topics/inference/` 是新目录。

新建 `src/content/topics/inference/prefill-decode.mdx`：

````mdx
---
title: Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT
module: inference
order: 1
summary: 'LLM 推理分两个阶段。prefill 一次并行处理整个提示，写入 KV cache，产出第一个 token；decode 每一步每个请求只算一个新 token，却要读一遍全部权重和这个请求的全部 KV。decode 时线性层的算术强度约等于 batch 大小，batch 小于 GPU 的拐点时受显存带宽限制，加大 batch 几乎不增加每一步的时间，吞吐近似线性上升；attention 部分每个请求读自己的 KV，算术强度不随 batch 提高，batch 再大也受带宽限制。指标上，TTFT 由排队和 prefill 决定，TPOT 由 decode 一步的时间决定，goodput 是在 SLO 达标率的目标下（一个请求要同时满足 TTFT 和 TPOT 的 SLO 才算达标）每张卡能服务的最大请求率。KV cache 随 batch 和上下文线性增长，显存装不下就限制了 batch'
keyPoints:
  - '两个阶段：prefill 一次算完提示的 $T$ 个 token，矩阵乘的输入是 $T$ 行，写入 KV cache 并产出第一个 token；decode 每一步每个请求只有 1 个新 token，却要读一遍全部权重和这个请求的 KV。Sarathi（2308.16369）在 `LLaMA-13B`、A6000、序列长度 1024 上测到，batch 1 时 decode 每个 token 的耗时多达 prefill 的 200 倍'
  - '算术强度：batch 为 $B$ 的 decode 过一个 $d_{in} \times d_{out}$ 的 BF16 线性层，FLOPs 约 $2Bd_{in}d_{out}$、读权重 $2d_{in}d_{out}$ 字节，强度约为 $B$ FLOPs / 字节；低于 GPU 的拐点（算力除以带宽）时受显存带宽限制，加大 batch 几乎不增加每一步的时间。attention 每个请求读自己的 KV，强度和 batch 无关（BF16、GQA 每组 $g$ 个 query head 时约为 $g$），batch 大到线性层受算力限制以后，读 KV 仍然受带宽限制'
  - '指标：TTFT（首 token 延迟）是从请求到达到第一个 token 的时间，包括排队和 prefill；DistServe（2401.09670）把 TPOT（每个输出 token 的时间）定义为一个请求除第一个 token 外每个输出 token 的平均耗时，把 goodput 定义为在 SLO（服务等级目标）达标率的目标下（论文举的例子是 90%，一个请求要同时满足 TTFT 和 TPOT 才算达标）每张 GPU 能服务的最大请求率。batch 变大时吞吐上升、TPOT 变差'
  - 'KV cache：每层每个 token 存 K、V 各 $h_{kv} d_h$ 个数（$h_{kv}$ 个 KV head、head 维度 $d_h$），本页的示意模型（32 层、8 个 KV head、head 维度 128、BF16）是每个 token 128 KiB。KV cache 随 batch 和上下文线性增长，权重之外的显存装不下时就限制了 batch，也就限制了 decode 的吞吐；vLLM（2309.06180）的出发点就是每个请求的 KV cache 很大，而且动态增减'
  - '长输出：Kinetics（2506.05333）的代价模型把读 KV 算进去（大 batch 时读权重被分摊、不算）；按这个模型，生成超过 4096 个 token 的长 CoT 里 attention 的代价是参数计算的 10 到 1000 倍，只数参数的 FLOPs 会明显高估小模型的效果'
stats:
  - { value: "约 B", label: "decode 时线性层的算术强度（FLOPs 每字节，BF16 权重、隐藏维度远大于 batch 大小 B）：低于 GPU 的拐点时受显存带宽限制" }
  - { value: "200 倍", label: "Sarathi（2308.16369）在 LLaMA-13B、A6000、序列长度 1024、batch 1 时测到的 decode 每个 token 的耗时相对 prefill 的倍数（多达）" }
  - { value: "128 KiB", label: "本页示意模型（32 层、8 个 KV head、head 维度 128、BF16）每个 token 的 KV cache；batch 16、上下文 4K 时一共 8 GiB" }
questions:
  - id: prefill-compare
    type: 对比
    q: 对照本页「图示」一节，batch 16、上下文 4K 时，decode 一步和一个请求单独 prefill 各被什么限制？batch 拖到 256 呢？
    a: |
      **batch 16、上下文 4K。**

      - **decode 一步**：读权重 4.00 ms，线性层的计算只要 0.43 ms（颜色淡的那根），线性层的算术强度是 16，远低于拐点 150，受带宽限制；读 KV（16 个请求一共 8.00 GiB）2.15 ms，attention 的计算 0.06 ms。一步 6.15 ms，也就是 TPOT，每秒输出约 2603 个 token。
      - **prefill 一个请求**：线性层每字节权重做 4096 FLOPs，远高于拐点，计算（116.6 ms）远长于读写，TTFT 116.6 ms，受算力限制。

      **batch 256。** 上下文 1K 时，线性层的计算 6.83 ms 超过读权重的 4.00 ms，线性层变成受算力限制；读 KV 变成 32.00 GiB、8.59 ms，attention 的算术强度还是 4，仍然受带宽限制。一步 15.4 ms，每秒约 16605 个 token。上下文拖到 4K，KV 是 128 GiB，加上权重 142.90 GiB，装不下（假设显存 80 GiB）。

      **差别从哪来。** 线性层的权重是 batch 里所有请求共用的：读一遍，算 $B$ 个 token，强度随 $B$ 增长；prefill 一次算 $T$ 个 token，强度随 $T$ 增长。attention 的 KV 是每个请求自己的：batch 翻倍，要读的 KV 也翻倍，强度不变。所以 batch 能把线性层推过拐点，推不动读 KV 那一部分；上下文越长，读 KV 占一步的比例越大。
  - id: prefill-intensity
    type: 计算
    q: decode 时 batch 为 $B$，每个请求 1 个新 token，过一个 $d_{in} \times d_{out}$ 的 BF16 线性层，算术强度是多少？在本页假设的 GPU 上（显存带宽 4 TB/s、BF16 算力 600 TFLOPs/s），batch 多大以前受带宽限制？上下文 1K 时 batch 从 1 加到 8，TPOT 和吞吐怎么变？
    a: |
      输入是 $B \times d_{in}$，权重 $d_{in} \times d_{out}$，FLOPs 是 $2Bd_{in}d_{out}$；要搬的字节是权重、输入和输出，每个数 2 字节：

      $$
      I = \frac{2Bd_{in}d_{out}}{2(d_{in}d_{out} + Bd_{in} + Bd_{out})}
      $$

      $d_{in}, d_{out} \gg B$ 时 $I \approx B$。例如 $d_{in} = d_{out} = 4096$、$B = 16$ 时 $I = 16 \times 4096 / (4096 + 32) \approx 15.9$。权重换成 1 字节的 FP8，强度约为 $2B$。

      拐点是算力除以带宽：$600 / 4 = 150$ FLOPs/字节。$B$ 小于约 150 时，读权重的时间比计算长，线性层受带宽限制（本页的图忽略输入、输出，把强度算成正好是 $B$）。

      上下文 1K 时：batch 1 一步 4.03 ms（读权重 4.00 ms，读 KV 0.03 ms），每秒 248 个 token；batch 8 一步 4.27 ms，每秒 1874 个 token。TPOT 只多了约 6%，吞吐是 7.6 倍。读权重的 4 ms 被 8 个请求分摊，多出来的只是每个请求自己的 KV。

      batch 超过 150 以后线性层变成受算力限制，每一步的时间随 batch 线性增长；batch 256 时线性层 6.83 ms，一步 15.4 ms。attention 那一部分在任何 batch 下都受带宽限制：本页的模型每 4 个 query head 共用一组 K、V，每读 1 字节的 KV 只做 4 次浮点运算。
  - id: prefill-metrics
    type: 概念
    q: TTFT、TPOT、端到端延迟、吞吐和 goodput 各是什么？分别受什么影响？
    a: |
      **定义**（DistServe，2401.09670）：

      - **TTFT**（首 token 延迟）：从请求到达到输出第一个 token。DistServe 把 TTFT 定义成 prefill 阶段的时长，论文的排队模型和评测里也算上了排队。
      - **TPOT**（每个输出 token 的时间）：一个请求除第一个 token 外，每个输出 token 的平均耗时。Splitwise（2311.18677）看的是相邻两个 token 的间隔，SLO 按 P50、P90、P99 分别定。
      - **端到端延迟**：TTFT 加上 TPOT 乘上 decode 阶段生成的 token 数。
      - **吞吐**：每秒输出的 token 数（或完成的请求数），看的是整台机器。
      - **goodput**：在 SLO 达标率的目标下（论文举的例子是 90%），每张 GPU 能服务的最大请求率；一个请求要同时满足 TTFT 和 TPOT 才算达标。

      **受什么影响。**

      - TTFT：提示越长，prefill 的计算越多（线性层和 $T$ 成正比，attention 和 $T^2$ 成正比）；前面排队的请求、同一批里别的 prefill 也会让 TTFT 变长。
      - TPOT：decode 一步的时间。batch 越大、batch 里的上下文越长，每一步要读的 KV 越多；一个长 prefill 插进正在 decode 的 batch，这一步就被拖长。DistServe 的 13B 模型实验里，往一批 decode 请求里加一个 prefill，TTFT 和 TPOT 都明显变长，prefill 越长越明显。
      - 吞吐和 TPOT 是一对取舍：batch 变大，读权重被更多请求分摊，吞吐上升；但每一步也变长（尤其是 KV 读得多时），TPOT 变差。goodput 把两头都卡住：吞吐再高，超出 SLO 的请求也不算。
      - 场景决定 SLO 怎么定：DistServe 说聊天机器人的 TPOT 只要快过人的阅读速度（每分钟 250 个词）就够了；DistServe 的评测给聊天、代码补全、摘要三种负载各定了一组 TTFT 和 TPOT 的 SLO。

      **例子。** DistServe 在一张 80GB 的 A100 上跑 13B 模型（输入 512、输出 64 个 token）：要 90% 的请求达标，prefill 和 decode 放在一起时 goodput 约 1.6 个请求每秒；单独测，prefill 能做到 5.6、decode 能做到 10。理想情况下用 2 张卡做 prefill、1 张卡做 decode，一共 10 个请求每秒，相当于每张卡 3.3，是放在一起的 2.1 倍。这就是把 prefill 和 decode 放到不同 GPU 上的出发点。

      **追问：chunked prefill 把 prefill 切小，会不会拖慢 TTFT？** 2026 年的 2608.23658（单作者）先做了一个回收显存的机制：引擎启动时为最坏情况的 prefill 激活值预留的显存，在 decode 为主的阶段借给 KV 池，prefill 之前还回来。然后检验这个机制的前提，报告了一个负面结果：往正在 decode 的负载里插入长提示，chunk 大小从 8192 换到 32768 个 token，TTFT 的中位数只差约 1%，论文给的原因是 prefill 受算力限制，decode 每个序列每一步只消耗约一个 token；直接调小每一步的 token 上限（`max_num_batched_tokens`）回收的 KV 比这个机制还多，延迟几乎一样。摘要没有写模型和 GPU。
  - id: prefill-kv-cache
    type: 概念
    q: KV cache 省了什么、花了什么？为什么说 KV cache 决定了最大 batch？输出很长时又怎样？
    a: |
      **省了什么。** 第 $t$ 个 token 的 attention 要用前面所有 token 在每一层的 K、V，而这些 K、V 取决于前面各层的隐状态。不存下来，每生成一个 token 都要把整段重新过一遍模型，生成 $T$ 个 token 的线性层计算和 $T^2$ 成正比；存下来以后，每一步只让新 token 过一遍线性层，attention 读 cache 里的 K、V。

      **花了什么。** 显存：每层每个 token 存 K、V 各 $h_{kv} d_h$ 个数。本页的示意模型（32 层、8 个 KV head、head 维度 128、BF16）每个 token 128 KiB，4K 上下文一个请求 512 MiB（「MHA / MQA / GQA / MLA」那一页的计算题算的就是这个配置）。还有带宽：每一步都要把这些 KV 读一遍。

      **为什么决定最大 batch。** KV 随 batch 乘上上下文长度线性增长。示意模型的权重 14.90 GiB，假设显存 80 GiB，剩下约 65 GiB 给 KV：上下文 32K 时每个请求 4 GiB，batch 最多 16；上下文 4K 时最多 130。decode 的吞吐靠 batch 分摊读权重，batch 上不去，吞吐就上不去。vLLM（2309.06180）的出发点就是每个请求的 KV cache 很大、而且随生成动态增减，管理不好时碎片和重复的副本会浪费大量显存，限制 batch。GQA、MLA 从模型结构上压小每个 token 的 KV（见「MHA / MQA / GQA / MLA」那一页）；混合架构让大部分层不存 KV（见「混合架构：线性层与 attention 层怎么配比」那一页）。

      **输出很长时。** 生成的 token 也进 KV cache：长 CoT 里 KV 越来越大，每一步读 KV 的时间超过读权重。Kinetics（2506.05333）把这件事放进 test-time scaling 的代价里：代价模型 eFLOPs 是计算量加上读写量乘上硬件的算术强度（以 B200 为参照），大 batch 时读权重被分摊、不计，只算读 KV。按这个代价模型，生成超过 4096 个 token 的长 CoT 里，attention 的代价是参数计算的 10 到 1000 倍；论文的结论是只数参数的 FLOPs 会明显高估小模型的效果（见「Test-time compute scaling：顺序、并行与搜索」那一页）。

      **追问：长 CoT 的 KV 能不能让模型自己压缩？** 2026 年的 2610.20641（AbridgeKV）说，直接驱逐 cache 里的条目不行：没在缺条目的 cache 上训练过的模型会写得更长，常常写到长度上限。AbridgeKV 训练模型把每个写完的块压进几个学出来的 pause token 的 KV，之后释放这个块原来的 cache，后面的 token 改看 pause token 的 KV。摘要说在来自 AIME、`HMMT`、`AMC`、`BRUMO`、`CMIMC`、`SMT` 的 446 道竞赛题上（生成 32K 个 token），留下四分之一的生成部分的 cache，准确率和输出长度与同样训练的全 KV 模型相当；放进 vLLM 以后每个序列的 cache 是全 KV 的 1/3.5，一张跑满的 H100 做完一道题快 3.2 倍（相对全 KV）；摘要没有写模型和 batch。
  - id: prefill-estimate
    type: 计算
    q: 用本页的示意模型和假设的 GPU（权重 16 GB、每个 token 的 KV 128 KiB、显存带宽 4 TB/s、BF16 算力 600 TFLOPs/s、显存 80 GiB），上下文 32K 时 batch 最多多大？这时 decode 一步多长、每秒输出多少 token？和 batch 1 比呢？如果要求 TPOT 不超过 20 ms 呢？
    a: |
      **最大 batch。** 每个请求的 KV 是 $32768 \times 128\,\mathrm{KiB} = 4\,\mathrm{GiB}$。权重 $1.6 \times 10^{10}$ 字节约 14.90 GiB，剩下约 65.10 GiB，batch 最多 16（KV 64 GiB，加上权重 78.90 GiB）。

      **batch 16 的一步。**

      - 线性层：读权重 $1.6 \times 10^{10} / (4 \times 10^{12}) = 4\,\mathrm{ms}$；计算 $2 \times 8 \times 10^9 \times 16 / (6 \times 10^{14}) \approx 0.43\,\mathrm{ms}$，受带宽限制，取 4 ms。
      - attention：读 64 GiB 的 KV，$6.87 \times 10^{10} / (4 \times 10^{12}) \approx 17.18\,\mathrm{ms}$；计算约 0.46 ms，取 17.18 ms。

      一步约 21.18 ms，这就是 TPOT；每秒输出 $16 / 0.02118 \approx 755$ 个 token。

      **batch 1。** 4 ms 加上读 4 GiB 的 KV 1.07 ms，一步约 5.07 ms，每秒约 197 个 token。batch 是 16 倍，吞吐只有约 3.8 倍：一步里 17.18 ms 在读 KV，这部分不能分摊。

      **TPOT 不超过 20 ms。** 一步是 $4 + 1.074B$ 毫秒：$B = 14$ 时约 19.03 ms，$B = 15$ 时约 20.11 ms，所以 batch 最多 14，每秒约 736 个 token。SLO 比显存更早卡住了 batch。

      本页「图示」一节拖到 batch 16、上下文 32K，读数是一步 21.2 ms、每秒 755 个 token（图里超过 10 ms 的时间保留一位小数）。实际的 kernel 达不到峰值带宽，还有调度、采样的开销，真实的数会更大；这里只为了看清每一部分的量级。
  - id: prefill-code
    type: 手撕
    q: 写带 KV cache 的增量解码：prefill 一次算完提示，之后每一步只算新 token 的 Q、K、V，输出要和整段重算一致。哪些地方容易写错？
    a: |
      单头、一层的写法（`sdpa`、`causal_mask` 用「SDPA 与 causal mask」那一页的）：

      ```python
      def decode_step(x_t, cache, wq, wk, wv):
          k_cache, v_cache = cache
          q, k, v = x_t @ wq, x_t @ wk, x_t @ wv
          k_cache = np.concatenate([k_cache, k])
          v_cache = np.concatenate([v_cache, v])
          return sdpa(q, k_cache, v_cache), (k_cache, v_cache)
      ```

      完整的解法和测试见本页「手撕」一节。容易错的地方：

      - **先拼再算**：新 token 的 K、V 要先拼进 cache，再做 attention，新 token 也要看自己；先算再拼，这一步就少看了一个 token。
      - **mask**：prefill 的 $T$ 个 query 要用因果 mask；decode 的一个 query 排在最后，cache 里的每个 token 都看得见，不用 mask。一次 decode 多个 token 时（比如投机解码的验证），mask 要按右下角对齐，见「SDPA 与 causal mask」那一页。
      - **位置**：真实模型用 RoPE 时，新 token 的位置是它在整段里的下标（等于 cache 的长度），不是 0（见「RoPE 旋转位置编码」那一页）。
      - **batch 里长短不一**：每个请求的 cache 长度不同，要么补齐加 mask，要么像分页的做法那样按块存、按每个请求的长度读。
      - **怎么测**：对随机输入，增量解码每一步的输出和整段重算（带因果 mask）`allclose`；cache 每一步长 1；改动后面的 token 不影响前面的输出。
related: []
papers:
  - { title: "SARATHI: Efficient LLM Inference by Piggybacking Decodes with Chunked Prefills", arxiv: "2308.16369", year: 2023 }
  - { title: "Efficient Memory Management for Large Language Model Serving with PagedAttention", arxiv: "2309.06180", year: 2023 }
  - { title: "Splitwise: Efficient generative LLM inference using phase splitting", arxiv: "2311.18677", year: 2023 }
  - { title: "DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving", arxiv: "2401.09670", year: 2024 }
  - { title: "LLM Inference Unveiled: Survey and Roofline Model Insights", arxiv: "2402.16363", year: 2024 }
  - { title: "Kinetics: Rethinking Test-Time Scaling Laws", arxiv: "2506.05333", year: 2025 }
  - { title: "Elastic KV Cache for LLM Serving: A Working Reclamation Mechanism, and Why Chunked Prefill Already Closes the Gap", arxiv: "2608.23658", year: 2026 }
  - { title: "AbridgeKV: Compressing Long Reasoning into the KV Cache of Learned Pause Tokens", arxiv: "2610.20641", year: 2026 }
reviewed: false
updated: 2026-12-16
---
import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import PrefillDecodeExplorer from '@/components/viz/PrefillDecodeExplorer';

## 直觉

自回归生成分两个阶段。**prefill**：把整个提示一次送进模型，$T$ 个 token 并行地过每一层，算出每个 token 在每一层的 K、V 存进 KV cache，最后一个位置的输出就是第一个生成的 token。**decode**：之后每一步，每个请求只把上一步生成的 1 个 token 送进模型，它的 Q 去看 cache 里全部的 K、V，新的 K、V 拼到 cache 末尾。

两个阶段的瓶颈不同。prefill 的矩阵乘一次处理 $T$ 行，读一遍权重能做很多计算，GPU 的算力用得满。decode 每一步每个请求只有 1 行，读一遍全部权重只做一点点计算；batch 里有 $B$ 个请求时，这一遍读被 $B$ 个请求共用，所以 batch 越大越划算。但 attention 读的 KV 是每个请求自己的，batch 再大也分摊不了。

<mark>decode 时线性层的算术强度约等于 batch 大小，batch 小于 GPU 的拐点时受显存带宽限制，每一步的时间几乎不随 batch 增加；attention 读 KV 的部分和 batch 无关，一直受带宽限制。prefill 的强度随提示长度增长（提示比隐藏维度短时约等于提示长度），提示不太短时受算力限制。</mark>

## 图示

<PrefillDecodeExplorer client:visible />

上面四根条是 decode 一步：线性层读权重和计算，attention 读 KV 和计算；下面两根是一个请求单独 prefill 的读写和计算（不算排队）。每组按组里最长的一根归一，主色是读写，紫色是计算；每一部分里较短的那根颜色淡，这一部分的时间由较长的那根决定。电脑上把鼠标移到条或读数上（手机上点一下），同一种东西和「手撕」里算它的一行一起高亮。

batch 从 1 拖到 8，decode 一步几乎不变，每秒输出的 token 数接近 8 倍；batch 拖到 256，线性层的计算（紫色）超过了读权重，attention 那一组还是读 KV 更长；上下文 4K 时这一批已经装不下。batch 拖回 16、上下文拖到 32K，读 KV 压过读权重。

## 推导

**记号。** 模型有 $N$ 个参数、$L$ 层、隐藏维度 $d$，$h_q$ 个 query head、$h_{kv}$ 个 KV head、head 维度 $d_h$（$d = h_q d_h$），每 $g = h_q / h_{kv}$ 个 query head 共用一组 K、V；每个数 $b$ 字节。batch 里有 $B$ 个请求，每个请求的上下文是 $T$ 个 token。GPU 的显存带宽是 $W$ 字节每秒，算力是 $F$ FLOPs 每秒。

**算术强度和拐点。** 算术强度 $I$ 是浮点运算次数除以要搬的字节数。一个算子的时间至少是「计算」和「读写」两者中较大的那个：$I$ 高于拐点 $I^* = F / W$ 时受算力限制，低于时受带宽限制。decode 时 $B$ 个新 token 过一个 $d_{in} \times d_{out}$ 的线性层：

$$
I_{\text{lin}} = \frac{2Bd_{in}d_{out}}{b\,(d_{in}d_{out} + Bd_{in} + Bd_{out})}
$$

$d_{in}, d_{out} \gg B$ 时 $I_{\text{lin}} \approx 2B / b$，BF16 时约为 $B$。prefill 一次过 $T$ 个 token，把上式的 $B$ 换成 $T$：$T$ 远小于 $d$ 时强度约为 $T$，$T$ 更大时趋近 $d / 2$（BF16，方阵），都远高于拐点；本页的图只数读权重，读数就是 $T$。2402.16363 用 roofline 分析 `Llama-2-7b`（A6000、FP16、序列 2048、batch 1）时也是这个结论：prefill 的大多数算子受算力限制，decode 的全部算子受带宽限制；论文也指出，提示很短时 prefill 也受带宽限制，batch 很大时 decode 也会受算力限制。

**attention 的强度。** decode 一步里，一个请求每一层要读自己的 $2 h_{kv} d_h T$ 个数，做 $QK^\top$ 和 $PV$ 两次乘法，一共 $4 h_q d_h T$ 次浮点运算：

$$
I_{\text{attn}} = \frac{4 h_q d_h T}{2 h_{kv} d_h T\, b} = \frac{2g}{b}
$$

$I_{\text{attn}}$ 和 $B$、$T$ 都无关。BF16、$g = 4$ 时是 4，远低于 GPU 的拐点（DistServe 给的 A100-80GB 是 156）。Sarathi（2308.16369）在 `LLaMA-13B`、A6000、序列长度 1024 上的测量也是这样：batch 变大时线性层每个 token 的增量几乎为零，attention 的耗时不随 batch 摊薄，因为它受带宽限制。

**decode 一步的时间。** KV cache 一共

$$
M_{KV} = 2\,L\,h_{kv}\,d_h\,b \cdot BT
$$

字节。线性层和 attention 各取读写和计算中较大的那个，再加起来：

$$
t_{\text{lin}} = \max\!\left(\frac{bN}{W},\ \frac{2NB}{F}\right)
$$

$$
t_{\text{attn}} = \max\!\left(\frac{M_{KV}}{W},\ \frac{4dLTB}{F}\right)
$$

每个请求每一步出一个 token，所以 TPOT 约为 $t_{\text{lin}} + t_{\text{attn}}$，吞吐约为 $B / (t_{\text{lin}} + t_{\text{attn}})$。$B < I^*$ 时 $t_{\text{lin}} = bN / W$ 不随 $B$ 变，吞吐近似随 $B$ 线性增长；只要拐点高于 $2g / b$，$t_{\text{attn}}$ 就是 $M_{KV} / W$，和 $BT$ 成正比。上下文长时，读 KV 压过读权重：本页的示意模型在上下文 32K、batch 16 时，读 KV 约 17.2 ms，读权重 4 ms。

**prefill 的时间。** 一个 $T$ 个 token 的请求，因果 mask 下第 $i$ 个 token 看 $i$ 个 key：

$$
t_{\text{prefill}} \approx \frac{2NT}{F} + \frac{2dL\,T(T+1)}{F}
$$

第一项和 $T$ 成正比，第二项和 $T^2$ 成正比；示意模型在 128K 时第二项已经比第一项大。DistServe（2401.09670）说提示不太短时 prefill 受算力限制，13B 模型一个 512 个 token 的提示就让 A100 接近算力上限；这时再往一批里加请求，总时间按比例变长。

<Callout type="warn">
「decode 受显存带宽限制」是 batch 小于拐点时的结论。batch 大到线性层的强度超过拐点以后，线性层变成受算力限制，但 attention 读 KV 的部分仍然受带宽限制，这两层意思要分开说。图和上面的式子都是示意：带宽和算力是假设值，读写和计算不重叠、kernel 都跑到峰值，也不算调度、采样和 kernel 启动的开销。
</Callout>

## 手撕

一层单头 attention 的玩具：prefill 一次算完提示，decode 每一步只算新 token 的 Q、K、V，拼进 cache；另外三个函数算 KV 的字节数、decode 时线性层的算术强度和 decode 一步的时间（和图里的算法一样）。测试检查增量解码每一步都和整段重算一致。

<AnnotatedCode src="inference/prefill_decode.py" region="main" />
````

写法上的几点（Global Constraints 之外的）：
- 本页是 inference 模块的第一页，构建会多出模块页 `inference/`：Task 2 之后是 63 页（61 + 本页 + 模块页），首页「推理优化」的卡片从灰色的「待补充」变成链接。
- `title`、`summary`、`stats` 是纯文字（D49）：stats 写「约 B」「200 倍」「128 KiB」，summary 里没有公式。本页登记的三个缩写在 keyPoints 里第一次带上中文全称：「TTFT（首 token 延迟）」「TPOT（每个输出 token 的时间）」「SLO（服务等级目标）」。
- 「decode 受显存带宽限制」只说 batch 小于拐点时；batch 大到线性层受算力限制以后，attention 读 KV 仍然受带宽限制，两层意思在 keyPoints、summary、「直觉」的 `<mark>`、推导和 `Callout` 里都分开写（前沿文件的写作口径）。prefill 的强度写「随提示长度增长（提示比隐藏维度短时约等于提示长度）」：只数读权重时是 $T$，图里的读数写成「每字节权重做 $T$ FLOPs」。
- 硬件数字（4 TB/s、600 TFLOPs/s、80 GiB）都写「假设」，不对应哪一款 GPU（E13）；论文里的硬件数字带着论文的设置写（DistServe 的 A100-80GB 拐点 156，Sarathi 的 `LLaMA-13B`、A6000、序列 1024）。
- DistServe 的 TTFT 定义写原文（prefill 阶段的时长），另说它的排队模型和评测里算上了排队；TPOT 写「除第一个 token 外」；goodput 写「SLO 达标率的目标下」「同时满足 TTFT 和 TPOT」。DistServe 摘要的 7.4 倍、12.6 倍不写（v1、v2 是 4.48 倍、10.2 倍，7.4 倍的基线是 `DeepSpeed-MII`，见「核对过的数字」）；只写 §1 图 1 的 13B 例子（v1 到 v3 一样）。
- Splitwise 用相邻两个 token 的间隔，不写它的缩写（`TBT` 不登记，前沿文件 E5）。
- Kinetics 写「代价模型」「按这个模型」「认为」：10 到 1000 倍是 eFLOPs 模型在生成超过 4096 个 token 时的结论，模型里不计读权重（大 batch 分摊）。
- 2026 年 6 月以后的两篇（2608.23658 单作者、2610.20641）只在 `prefill-metrics`、`prefill-kv-cache` 以「**追问」开头的段落里；2610.20641 的六个来源写全（`HMMT`、`AMC`、`BRUMO`、`CMIMC`、`SMT` 放进反引号），比较对象写「同样训练的全 KV 模型」，并写明摘要没有给模型和 batch。
- 指向 FlashAttention 和 PagedAttention 的两页在 Task 4、6 补：本任务里那两页还不存在，正文只写纯文字（「分页的做法」）。

- [ ] **Step 9: 词表**

`src/data/glossary.ts`，`KV` 那一条加 `topic`：

原文：

```ts
desc: '注意力里的键和值；KV cache 指解码时缓存下来的历史 token 的 K、V。' },
```

改成：

```ts
desc: '注意力里的键和值；KV cache 指解码时缓存下来的历史 token 的 K、V。', topic: 'prefill-decode' },
```

`src/data/glossary.ts`，在词表最后一条（7c 加的 `DSA`）后面：

原文：

```ts
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

改成：

```ts
    {
      term: 'TTFT',
      full: 'Time To First Token',
      zh: '首 token 延迟',
      desc: '从请求到达到输出第一个 token 的时间，包括排队和 prefill；提示越长、前面排队的请求越多，TTFT 越长。',
      topic: 'prefill-decode',
    },
    {
      term: 'TPOT',
      full: 'Time Per Output Token',
      zh: '每个输出 token 的时间',
      desc: '一个请求除第一个 token 外，每个输出 token 的平均耗时，大致就是 decode 一步的时间；batch 越大、上下文越长，TPOT 越长。',
      topic: 'prefill-decode',
    },
    {
      term: 'SLO',
      full: 'Service Level Objective',
      zh: '服务等级目标',
      desc: '服务对延迟的承诺，比如要求 90% 的请求 TTFT 和 TPOT 都不超过各自的上限；满足 SLO 时每张 GPU 能服务的最大请求率叫 goodput。',
      topic: 'prefill-decode',
    },
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

`KV` 加了 `topic` 以后，全站每一页 `KV` 的弹出框都多一个「→ 详解：Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT」的链接（本页除外）；已有的 spec 都不断言 `#gl-kv` 的链接，不用改。

- [ ] **Step 10: attention-variants（已审）、test-time-scaling 的一句，和 glossary 的 spec**

只加一句正文指向，`related` 不改（两页都已经有 5 个）；attention-variants 的 `reviewed: true`、`updated: 2026-12-15` 不动，test-time-scaling 的 `reviewed`、`updated` 也不动。

`src/content/topics/transformer/attention-variants.mdx`，`attn-variants-decode-bound` 的答案：

原文：

```mdx
属于 **memory-bound**（算术强度低）。
```

改成：

```mdx
属于 **memory-bound**（算术强度低）。decode 的算术强度怎么推、batch 怎么取舍，见「Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT」那一页。
```

`src/content/topics/reasoning/test-time-scaling.mdx`，Kinetics 那一条的末尾：

原文：

```mdx
论文认为原因是这个系列的 7B 模型 KV cache 特别省。
```

改成：

```mdx
论文认为原因是这个系列的 7B 模型 KV cache 特别省。decode 时读 KV 为什么受显存带宽限制，见「Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT」那一页。
```

页面标题里有 `TTFT`、`TPOT`，attention-variants 的「本页缩写」因此多两个，排在 `TP` 和 `QK` 之间（`attn-variants-decode-bound` 在 `attn-variants-why-gqa` 和 `attn-variants-mla-qk-norm` 之间）。`tests/e2e/glossary.spec.ts` 逐个断言这一页的缩写。

`tests/e2e/glossary.spec.ts`：

原文：

```ts
// 最后两个来自最后一道题（attn-variants-mla-qk-norm）
const TERMS = ['MHA', 'MQA', 'GQA', 'MLA', 'KV', 'RoPE', 'BF16', 'TP', 'QK', 'RMS'];
```

改成：

```ts
// TTFT、TPOT 来自 attn-variants-decode-bound 答案里指向 prefill-decode 的一句；最后两个来自最后一道题（attn-variants-mla-qk-norm）
const TERMS = ['MHA', 'MQA', 'GQA', 'MLA', 'KV', 'RoPE', 'BF16', 'TP', 'TTFT', 'TPOT', 'QK', 'RMS'];
```

test-time-scaling 的 spec 不断言缩写和 `related`，不用改。

- [ ] **Step 11: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/prefill-decode.spec.ts tests/e2e/glossary.spec.ts tests/e2e/samples.spec.ts tests/e2e/home.spec.ts tests/e2e/test-time-scaling.spec.ts`
Expected：`63 page(s) built`；`154 passed`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 12: README 和 `pytest.ini`**

`README.md`，联动 key 清单，在 mlp-backprop 那一段前面（7c 加的 looped-transformers 一段后面）：

原文：

```markdown
mlp-backprop 的计算图节点
```

改成：

```markdown
prefill-decode 的 `weight`（读权重的条、线性层那一行读数和 `decode_step_time` 里线性层取大者的一行）、`kv`（读 KV 的条、attention 和显存两行读数和 `decode_step` 里把新的 K 拼进 cache 的一行）、`ttft`（prefill 的两根条、TTFT 那一行读数和 `prefill` 里带因果 mask 的 attention 一行）；mlp-backprop 的计算图节点
```

`README.md`，「现有的解法」那一句，在 `coding/mlp_backprop.py` 前面（7c 加的 `architectures/looped_transformers.py` 后面）：

原文：

```markdown
、`coding/mlp_backprop.py`（NumPy
```

改成：

```markdown
、`inference/prefill_decode.py`（prefill 一次算完提示、decode 每一步只算新 token 并拼进 KV cache 的增量解码，KV 的字节数、decode 时线性层的算术强度和 decode 一步的时间，NumPy；测试检查增量解码每一步都和整段重算一致、cache 每一步长 1，KV 的字节数和 attention-variants 计算题的 512 MiB 一致，算术强度趋近 batch 大小，decode 一步的时间和 prefill-decode 的图算出的一样）、`coding/mlp_backprop.py`（NumPy
```

`README.md`，同一段前面 `pythonpath` 那一句：

原文：

```markdown
sparse-attention 的测试从后者导入 `attention_basics`，单独跑 `npm run test:py -- solutions/reasoning` 或 `solutions/architectures` 也找得到。
```

改成：

```markdown
sparse-attention 的测试和 inference 的解法从后者导入 `attention_basics`，单独跑 `npm run test:py -- solutions/reasoning`、`solutions/architectures` 或 `solutions/inference` 也找得到。
```

`pytest.ini`，注释（`pythonpath` 那一行不用改，已经有 `solutions/transformer`）：

原文：

```ini
# reasoning 的解法从 alignment-rl 导入 rlvr、prm_orm，architectures 的解法从 transformer 导入 glu_ffn：单独跑一个目录时也找得到
```

改成：

```ini
# reasoning 的解法从 alignment-rl 导入 rlvr、prm_orm，architectures 的解法从 transformer 导入 glu_ffn，inference 的解法从 transformer 导入 attention_basics：单独跑一个目录时也找得到
```

Run: `npm run test:py -- solutions/inference`
Expected：`9 passed`（只跑这个目录也找得到 `attention_basics`）。

- [ ] **Step 13: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  85 passed (85)`、`Tests  618 passed (618)`（本任务不加单元测试）；pytest `417 passed`；`63 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`803 passed`、`11 skipped`（本页的 spec 8 × 2 个，`samples.spec.ts` 按页面数多 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 81、对比 49、计算 46、开放 53、手撕 40，共 269 题。

Run: `grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色" src/content/topics/inference solutions/inference`
Expected：没有输出。

Run: `grep -nwE "FA2|FA3|IO|GEMM|GEMV|COW|DRAM|SM|TBT|ITL|EP|PD" src/content/topics/inference/prefill-decode.mdx | grep -v "{ title:"`
Expected：没有输出。

本页按 id 引用的论文都在 `papers` 里、`papers` 按 id 排好序，2026 年 6 月以后的 id 只出现在答案里：

```bash
f=src/content/topics/inference/prefill-decode.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
```

Expected：`prefill-decode.mdx [] [] True` 和 `[]`。本页答案里 2026 年 6 月以后的 id 都在以「**追问」开头的段落里（人工看一遍 `prefill-metrics`、`prefill-kv-cache`）。

- [ ] **Step 14: 量公式和代码块**

`npm run build && npx astro preview --port 4399 --host 127.0.0.1`（另开一个终端），然后在仓库根目录就地运行（不要把脚本拷进仓库根目录）：

```bash
for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs inference/prefill-decode/; done
ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs inference/prefill-decode/ transformer/attention-variants/ reasoning/test-time-scaling/
```

Expected：1280 一行 `tables=[] displays=7 cut=0 minDisplaySlack=492`（本页没有维度表）；390 一行 `pageOverflow=0 scrollingDisplays=0`；`pre-scroll` 的三个 `[1280]` 行都是 `scrollingPre=[]`（`prefill-code` 答案里的代码块在 1280 上不横向滚动；390 上在自己的框里滚动可以接受）。演练时量到的每个公式的余量（1280 / 390）：推导里 $I_{\text{lin}}$ 492 / 82、$I_{\text{attn}}$ 564 / 154、$M_{KV}$ 558 / 148、$t_{\text{lin}}$ 555 / 145、$t_{\text{attn}}$ 508 / 98、$t_{\text{prefill}}$ 505 / 95，`prefill-intensity` 答案里的一个 493 / 83。数字差几个像素没关系，余量是负的才要改。

- [ ] **Step 15: 人工看一遍**

预览还开着，打开 `http://127.0.0.1:4399/inference/prefill-decode/`。四种组合都看一遍（1280 亮、1280 暗、390 亮、390 暗），每种都悬停或点一次：
- 1280 宽：图在框里居中，上面一组四根条（读权重最长、主色；线性层计算很短、紫色、颜色淡；读 KV 约一半长、主色；attention 计算几乎看不见），下面一组两根（读写很短、颜色淡；计算最长、紫色）。行名右对齐、不和条重叠；两行组标题不出框。读数五行：线性层、attention、TPOT、显存、TTFT。
- 鼠标移到读 KV 的条上：attention、显存两行读数和「手撕」里 `k_cache = np.concatenate([k_cache, k])` 一行一起高亮，其余变淡；移到 TTFT 那一行上：prefill 的两根条和 `prefill` 里的 attention 一行。
- batch 拖到 256：线性层那一行变成「受算力限制」，读权重的条变淡；上下文再拖到 4K 以上，显存那一行的「装不下」是警示色。
- `prefill-compare` 的题干以「对照本页「图示」一节，」开头，下面有「↑ 回看图示对比」。正文里 TTFT、TPOT、SLO、KV 有词表的弹出说明，弹出框里没有「详解」链接；attention-variants 的 `attn-variants-decode-bound` 答案里有一句指向本页，那一页的 `TTFT` 弹出框有「详解」链接指向本页。
- 390 宽：图缩到屏幕宽，读数按词折行；展开所有答案，页面没有横向滚动；`prefill-code` 的代码块在自己的框里横向滚动。
- 暗色主题：主色和紫色的条、颜色淡的条和读数里的数字都看得清。
- 模块页 `/inference/` 有一张卡片，写「6 道面试题 · 含手撕」；首页「推理优化」的卡片是链接，写「1 个知识点 · 6 题」。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出（没停掉就按查到的 PID 停）。

- [ ] **Step 16: 提交**

```bash
git add solutions/inference/prefill_decode.py solutions/inference/test_prefill_decode.py tests/e2e/prefill-decode.spec.ts src/content/topics/inference/prefill-decode.mdx src/data/glossary.ts src/content/topics/transformer/attention-variants.mdx src/content/topics/reasoning/test-time-scaling.mdx tests/e2e/glossary.spec.ts pytest.ini README.md
git commit -m "feat: prefill-decode topic, the first page of the inference module, with incremental decoding against a KV cache, the decode arithmetic intensity and a decode step time model in NumPy, tests and E2E; register TTFT, TPOT and SLO and send KV here; link it from attention-variants and test-time-scaling"
```

---

### Task 3: flash-attention 的图（`FlashAttentionStepper`）

**推荐模型：** standard（数都是精确算出来的；6 步各自一种画法）

**Files:**
- Create: `src/lib/flash-attention.ts`、`src/components/viz/FlashAttentionStepper.tsx`、`tests/unit/flash-attention.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `fax__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`Stepper`（`label`、`steps: StepDef[]`（`title`、`caption`），children 是 `(step) => ReactNode`）；`Board`（`width`、`height`、`label`）。页面里用 `<FlashAttentionStepper client:visible />`（Task 4）。
- Produces：
  - `src/lib/flash-attention.ts`：`FA_N`（8）、`FA_BLOCK`（2）、`FA_D`（2）、分数表 `FA_S`（8 × 8）、`FA_Q_BLOCK`（3）、`FA_DECODE_ROW`（7）、`nBlocks(n, b)`、`blockLen(j, n, b)`、`standardTraffic(n, d)`（`qkvo`、`sp`、`total`）、`kvBlocks(i, n, bq, bk, causal)`、`pairCount(n, bq, bk, causal)`、`tiledTraffic(n, d, bq, bk, causal)`（`q`、`kv`、`o`、`lse`、`total`）、`logsumexp(xs)`、`onlineRow(scores, bk)`（`steps`：每块的 `j`、`blockMax`、`argmax`、`m`、`l`、`scale`；`lse`）、`rescales(steps)`、`splitKv(scores, bk)`（`parts`、`lse`、`weights`）、`loopTrace('fa1' | 'fa2', t)`（`visit[i][j]` 是访问的先后，从 1 起；`oWrites`）、`FaCell`、`FaLayout`、`frameAt(step)`（`layout`、`cells[r][c]`、`numbered`）、`FA_STEP_COUNT`（6）；几何 `FX`、`faX(c)`、`faY(r)`、`FA_BW`、`FA_GRID`、`mX(g, j)`、`mY(i)`、`FA_MINI`；格式化 `f1`、`f3`。
  - `src/components/viz/FlashAttentionStepper.tsx`：默认导出 `FlashAttentionStepper()`；命名导出 `FA_STEP_DEFS` 和 `FlashFigure({ step })`：`div.fax[data-step]`；格子 `g.fax__cell.fax__cell--<kind>[data-rc="r-c"]`（`kind` 是 `hbm`、`idle`、`todo`、`tile`、`done`、`max`、`mask`）、跳过的块 `g.fax__skip[data-ij="i-j"]`、标签 `text.fax__head`、`text.fax__label`、两种循环顺序的小图 `g.fax__mini.fax__mini--fa1|--fa2` 里的 `g.fax__mc[data-ij]`、decode 的分段 `g.fax__seg`、每段的 `text.fax__lse`、合并框 `text.fax__boxtext`；读数 `div.fax__read` 里的 `p.fax__row`，`b[data-v]` 是第 1 步 `hbm`、`sp`、`qkvo`，第 2 步 `m6`、`l6`、`m7`、`l7`、`hbm`、`kv`，第 3 步 `m6`、`m7`、`rescales`、`f6`、`f7`、`lse6`、`lse7`，第 4 步 `blocks`、`skip`、`masked`、`hbm`，第 5 步 `o1`、`o2`、`par`，第 6 步 `parts`、`weights`、`lse`、`full`。
  - 联动 key：`tile`（第 2 步 SRAM 里的 4 格和第一行读数）、`rescale`（第 3 步让 m 变大的 3 格和 rescale 那一行）、`skip`（第 4 步跳过的 6 块和第一行读数）、`order`（第 5 步 FlashAttention-2 的小图和那一行）、`merge`（第 6 步的分段和合并框、权重那一行）。Task 4 的 `flash_attention.py` 五个都用。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/flash-attention.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { FA_STEP_DEFS, FlashFigure } from '../../src/components/viz/FlashAttentionStepper';
import {
  FA_BLOCK,
  FA_BW,
  FA_GRID,
  FA_MINI,
  FA_N,
  FA_S,
  FA_STEP_COUNT,
  faX,
  faY,
  frameAt,
  FX,
  kvBlocks,
  logsumexp,
  loopTrace,
  mX,
  mY,
  onlineRow,
  pairCount,
  rescales,
  splitKv,
  standardTraffic,
  tiledTraffic,
} from '../../src/lib/flash-attention';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const r4 = (x: number) => Number(x.toFixed(4));
const v = (html: string, key: string) => html.match(new RegExp(`data-v="${key}">([^<]*)<`))?.[1];

describe('flash-attention data', () => {
  it('standard attention reads and writes 4Nd + 4N² numbers: 320 for 8 tokens and d = 2, 256 of them S and P', () => {
    expect(standardTraffic(8, 2)).toEqual({ qkvo: 64, sp: 256, total: 320 });
    expect(standardTraffic(1024, 64).sp / standardTraffic(1024, 64).qkvo).toBe(16);
  });
  it('causal: Q block i needs K/V blocks 0..i, 10 of 16 pairs; with a block size that does not divide the length, 9 of 12', () => {
    expect([0, 1, 2, 3].map((i) => kvBlocks(i, 8, 2, 2, true))).toEqual([1, 2, 3, 4]);
    expect([0, 1, 2, 3].map((i) => kvBlocks(i, 8, 2, 2, false))).toEqual([4, 4, 4, 4]);
    expect(pairCount(8, 2, 2, true)).toBe(10);
    expect(pairCount(8, 2, 2, false)).toBe(16);
    // 7 个 token、Q 块长 3、K/V 块长 2：Q 块的最后一行是 2、5、6，要算 2、3、4 个 K/V 块
    expect([0, 1, 2].map((i) => kvBlocks(i, 7, 3, 2, true))).toEqual([2, 3, 4]);
    expect(pairCount(7, 3, 2, true)).toBe(9);
  });
  it('the tiled forward reads Q once, K and V once per pair, writes O and one logsumexp per row: 168, causal 120', () => {
    expect(tiledTraffic(8, 2, 2, 2, false)).toEqual({ q: 16, kv: 128, o: 16, lse: 8, total: 168 });
    expect(tiledTraffic(8, 2, 2, 2, true)).toEqual({ q: 16, kv: 80, o: 16, lse: 8, total: 120 });
    // 最后一块不满时只读它实际的 1 个位置
    expect(tiledTraffic(7, 2, 3, 2, true)).toEqual({ q: 14, kv: 68, o: 14, lse: 7, total: 103 });
    expect(tiledTraffic(7, 2, 3, 2, false).kv).toBe(84);
  });
  it('online softmax over rows 6 and 7: m, ℓ after each block, three rescales, and the logsumexp of the whole row', () => {
    const [a, b] = [6, 7].map((r) => onlineRow(FA_S[r], FA_BLOCK));
    expect(a.steps.map((s) => s.m)).toEqual([1, 1, 2.5, 2.5]);
    expect(b.steps.map((s) => s.m)).toEqual([1, 2, 2, 3]);
    expect(r4(a.steps[0].l)).toBe(1.6065);
    expect(r4(b.steps[0].l)).toBe(1.3679);
    expect(a.steps[0].scale).toBe(0);
    expect(rescales(a.steps).map((s) => [s.j, s.argmax, r4(s.scale)])).toEqual([[2, 4, 0.2231]]);
    expect(rescales(b.steps).map((s) => [s.j, s.argmax, r4(s.scale)])).toEqual([
      [1, 2, 0.3679],
      [3, 6, 0.3679],
    ]);
    expect(r4(a.lse)).toBe(3.3339);
    expect(r4(b.lse)).toBe(3.7303);
    for (const r of [6, 7]) expect(r4(onlineRow(FA_S[r], FA_BLOCK).lse)).toBe(r4(logsumexp(FA_S[r])));
    // 分数整体加上一个很大的数也不溢出，logsumexp 跟着加上同一个数
    expect(r4(onlineRow(FA_S[7].map((s) => s + 1000), FA_BLOCK).lse)).toBe(r4(b.lse + 1000));
  });
  it('split-KV: four partial logsumexps merge into the full row, the weights add up to 1', () => {
    const s = splitKv(FA_S[7], FA_BLOCK);
    expect(s.parts.map(r4)).toEqual([1.3133, 2.2014, 1.4741, 3.2014]);
    expect(r4(s.lse)).toBe(3.7303);
    expect(s.weights.map((w) => Number(w.toFixed(3)))).toEqual([0.089, 0.217, 0.105, 0.589]);
    expect(r4(s.weights.reduce((x, y) => x + y, 0))).toBe(1);
    // 每段的 logsumexp 和合并都先减最大值：分数加上 1000 也不溢出
    expect(r4(splitKv(FA_S[7].map((x) => x + 1000), FA_BLOCK).lse)).toBe(r4(s.lse + 1000));
  });
  it('loop order: FlashAttention visits K/V blocks in the outer loop and writes O back 16 times, FlashAttention-2 the other way round, 4 times', () => {
    const fa1 = loopTrace('fa1', 4);
    const fa2 = loopTrace('fa2', 4);
    expect(fa1.visit[0]).toEqual([1, 5, 9, 13]);
    expect(fa1.visit.map((row) => row[0])).toEqual([1, 2, 3, 4]);
    expect(fa2.visit[0]).toEqual([1, 2, 3, 4]);
    expect(fa2.visit[3]).toEqual([13, 14, 15, 16]);
    expect(fa1.oWrites).toBe(16);
    expect(fa2.oWrites).toBe(4);
  });
  it('the six frames: layouts, which cells are in SRAM, which raise m, which are masked or skipped', () => {
    const frames = Array.from({ length: FA_STEP_COUNT }, (_, i) => frameAt(i));
    expect(frames.map((f) => f.layout)).toEqual(['grid', 'grid', 'grid', 'grid', 'order', 'decode']);
    expect(frames[0].cells.flat().every((k) => k === 'hbm')).toBe(true);
    expect(frames[1].cells[6]).toEqual(['tile', 'tile', 'todo', 'todo', 'todo', 'todo', 'todo', 'todo']);
    expect(frames[1].cells.slice(0, 6).flat().every((k) => k === 'idle')).toBe(true);
    expect(frames[2].cells[6].map((k, c) => (k === 'max' ? c : -1)).filter((c) => c >= 0)).toEqual([4]);
    expect(frames[2].cells[7].map((k, c) => (k === 'max' ? c : -1)).filter((c) => c >= 0)).toEqual([2, 6]);
    const causal = frames[3].cells;
    expect(causal.flat().filter((k) => k === 'skip').length).toBe(24);
    expect(causal.flat().filter((k) => k === 'mask').length).toBe(4);
    expect(causal.map((row) => row.map((k) => k[0]).join(''))).toEqual(['dmssssss', 'ddssssss', 'dddmssss', 'ddddssss', 'dddddmss', 'ddddddss', 'dddddddm', 'dddddddd']);
    expect(frames.map((f) => f.numbered)).toEqual([[], [6, 7], [6, 7], [], [], [7]]);
    expect(() => frameAt(FA_STEP_COUNT)).toThrow();
    expect(FA_STEP_DEFS).toHaveLength(FA_STEP_COUNT);
  });
  it('the geometry fits: the 8 × 8 grid, the two loop-order grids and the decode box are inside the board', () => {
    expect(FA_BW).toBe(46);
    expect(FA_GRID).toBe(202);
    expect(faX(FA_N - 1) + FX.CELL).toBeLessThanOrEqual(FX.W);
    expect(faY(FA_N - 1) + FX.CELL).toBeLessThanOrEqual(FX.H - 4);
    expect(faX(FA_BLOCK) - faX(FA_BLOCK - 1) - FX.CELL).toBe(FX.BGAP);
    expect(FX.M_X[0] + FA_MINI).toBeLessThan(FX.M_X[1] - 34);
    expect(mX(1, 3) + FX.M_CELL).toBeLessThanOrEqual(FX.W - 8);
    expect(mY(3) + FX.M_CELL + 13).toBeLessThanOrEqual(FX.H);
    expect(FX.D_BOX_Y + FX.D_BOX_H).toBeLessThanOrEqual(FX.H);
  });
});

describe('FlashFigure', () => {
  it('step 1: 64 cells in HBM and the standard traffic', () => {
    const html = renderToStaticMarkup(<FlashFigure step={0} />);
    expect(count(html, /class="fax__cell fax__cell--hbm"/g)).toBe(64);
    expect(v(html, 'hbm')).toBe('320');
    expect(v(html, 'sp')).toBe('256');
    expect(v(html, 'qkvo')).toBe('64');
    expect(count(html, /fax__head"[^>]*>K、V 块</g)).toBe(1);
    expect(count(html, /fax__head"[^>]*>\d</g)).toBe(4);
    expect(count(html, /fax__label"[^>]*>Q 块 \d</g)).toBe(4);
    expect(html).toContain('示意：');
  });
  it('step 2: the tile in SRAM is linked to the code, rows 6 and 7 show their scores', () => {
    const html = renderToStaticMarkup(<FlashFigure step={1} />);
    expect(count(html, /class="fax__cell fax__cell--tile" data-rc="\d-\d" data-hl="tile"/g)).toBe(4);
    expect(count(html, /class="fax__cell fax__cell--todo"/g)).toBe(12);
    expect(count(html, /<p class="fax__row" data-hl="tile">/g)).toBe(1);
    expect([v(html, 'm6'), v(html, 'l6'), v(html, 'm7'), v(html, 'l7')]).toEqual(['1.0', '1.607', '1.0', '1.368']);
    expect([v(html, 'hbm'), v(html, 'kv')]).toEqual(['168', '128']);
    expect(html).toContain('data-rc="6-4"><rect');
    expect(html).toMatch(/data-rc="7-6"><rect[^>]*><\/rect><text[^>]*>3\.0<\/text>/);
  });
  it('step 3: the three cells that raise m and the rescale row are linked, logsumexp of rows 6 and 7', () => {
    const html = renderToStaticMarkup(<FlashFigure step={2} />);
    expect([...html.matchAll(/fax__cell--max" data-rc="(\d-\d)" data-hl="rescale"/g)].map((m) => m[1])).toEqual(['6-4', '7-2', '7-6']);
    expect(count(html, /<p class="fax__row" data-hl="rescale">/g)).toBe(1);
    expect([v(html, 'm6'), v(html, 'm7')]).toEqual(['1.0 → 1.0 → 2.5 → 2.5', '1.0 → 2.0 → 2.0 → 3.0']);
    expect([v(html, 'rescales'), v(html, 'f6'), v(html, 'f7')]).toEqual(['3', '0.223', '0.368、0.368']);
    expect([v(html, 'lse6'), v(html, 'lse7')]).toEqual(['3.334', '3.730']);
  });
  it('step 4: six skipped blocks linked to the code, four masked cells, the causal traffic', () => {
    const html = renderToStaticMarkup(<FlashFigure step={3} />);
    expect([...html.matchAll(/class="fax__skip" data-hl="skip" data-ij="(\d-\d)"/g)].map((m) => m[1])).toEqual(['0-1', '0-2', '0-3', '1-2', '1-3', '2-3']);
    expect(count(html, /class="fax__cell fax__cell--mask"/g)).toBe(4);
    expect(count(html, /class="fax__cell fax__cell--done"/g)).toBe(36);
    expect(count(html, />跳过</g)).toBe(6);
    expect([v(html, 'blocks'), v(html, 'skip'), v(html, 'masked'), v(html, 'hbm')]).toEqual(['10 / 16', '6', '4', '120']);
    expect(html).toContain('（不带 causal 是 168，标准实现是 320）');
  });
  it('step 5: the two loop orders, FlashAttention-2 linked to the code', () => {
    const html = renderToStaticMarkup(<FlashFigure step={4} />);
    expect(count(html, /class="fax__mc"/g)).toBe(32);
    expect(count(html, /<g class="fax__mini fax__mini--fa2" data-hl="order">/g)).toBe(1);
    expect(count(html, /<p class="fax__row" data-hl="order">/g)).toBe(1);
    expect([v(html, 'o1'), v(html, 'o2'), v(html, 'par')]).toEqual(['16', '4', '4']);
    // 左图第 0 行是 1、5、9、13，右图第 0 行是 1、2、3、4
    const rows = [...html.matchAll(/data-ij="0-\d"><rect[^>]*><\/rect><text[^>]*>(\d+)</g)].map((m) => m[1]);
    expect(rows).toEqual(['1', '5', '9', '13', '1', '2', '3', '4']);
    expect(html).toContain('>FlashAttention-2</text>');
  });
  it('step 6: one decode row in four segments, each with its logsumexp, merged into the full row', () => {
    const html = renderToStaticMarkup(<FlashFigure step={5} />);
    expect(count(html, /class="fax__cell fax__cell--done" data-rc="7-\d"/g)).toBe(8);
    expect(count(html, /class="fax__seg"/g)).toBe(4);
    expect(count(html, /<g class="fax__merge" data-hl="merge">/g)).toBe(1);
    expect(count(html, /<p class="fax__row" data-hl="merge">/g)).toBe(1);
    expect([...html.matchAll(/class="fax__lse"[^>]*>([^<]*)</g)].map((m) => m[1])).toEqual(['1.313', '2.201', '1.474', '3.201']);
    expect(v(html, 'parts')).toBe('1.313、2.201、1.474、3.201');
    expect(v(html, 'weights')).toBe('0.089、0.217、0.105、0.589');
    expect([v(html, 'lse'), v(html, 'full')]).toEqual(['3.730', '3.730']);
    expect(html).toContain('按 logsumexp 合并：3.730');
  });
  it('every step has its own data-hl keys and no step links a key it does not draw', () => {
    const keys = Array.from({ length: FA_STEP_COUNT }, (_, i) => [...new Set([...renderToStaticMarkup(<FlashFigure step={i} />).matchAll(/data-hl="(\w+)"/g)].map((m) => m[1]))]);
    expect(keys).toEqual([[], ['tile'], ['rescale'], ['skip'], ['order'], ['merge']]);
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/flash-attention.test.tsx`
Expected：`Test Files  1 failed (1)`，`Error: Cannot find module '../../src/components/viz/FlashAttentionStepper'`（或 `../../src/lib/flash-attention`）。

- [ ] **Step 3: 数据和几何**

新建 `src/lib/flash-attention.ts`：

```ts
/**
 * flash-attention「图示」：8 个 token、块长 2、head 维度 d = 2 的玩具 attention，分 6 步看 FlashAttention 怎样少读写 HBM。
 * 分数表 FA_S 是随手取的（示意）：FA_S[r][c] 就是第 r 个 query 对第 c 个 key 的 qᵀk / √d。
 * HBM 读写按「数」计、不乘每个数的字节数。标准实现照 2205.14135 的 Algorithm 0（S、P 各写一遍、读一遍）；
 * 分块实现照 2307.08691 的 Algorithm 1（外层循环 Q 块，每个 Q 块把要算的 K、V 块各读一遍，O 和每行的 logsumexp 各写一次）。
 * 和 solutions/inference/flash_attention.py 配同一张分数表时，第 6、7 行的 logsumexp、split-KV 每段的 logsumexp
 * 和 causal 时算的块数都一样（test_flash_attention.py）。
 */
export const FA_N = 8;
export const FA_BLOCK = 2;
export const FA_D = 2;
export const FA_S: readonly (readonly number[])[] = [
  [0.5, 1.0, 0.0, 1.5, 0.5, 2.0, 1.0, 0.0],
  [1.5, 0.0, 1.0, 0.5, 0.0, 1.0, 2.5, 0.5],
  [0.0, 0.5, 2.0, 1.0, 1.5, 0.0, 0.5, 1.0],
  [1.0, 2.0, 0.5, 0.0, 1.0, 0.5, 0.0, 2.0],
  [2.0, 0.5, 1.0, 1.5, 0.0, 1.0, 0.5, 1.5],
  [0.5, 1.5, 0.0, 1.0, 2.0, 0.5, 1.0, 0.0],
  [1.0, 0.5, 0.5, 0.0, 2.5, 1.0, 1.5, 0.5],
  [0.0, 1.0, 2.0, 0.5, 1.0, 0.5, 3.0, 1.5],
];
/** 第 ②③ 步画的 Q 块（第 6、7 行）；第 ⑥ 步拿第 7 行当 decode 的新 token */
export const FA_Q_BLOCK = 3;
export const FA_DECODE_ROW = 7;

/** n 个位置按块长 b 切成几块（最后一块可以不满） */
export const nBlocks = (n: number, b: number): number => Math.ceil(n / b);
/** 第 j 块有几个位置 */
export const blockLen = (j: number, n: number, b: number): number => Math.min((j + 1) * b, n) - j * b;

export interface StandardTraffic {
  /** 读 Q、K、V 和写 O：4Nd */
  qkvo: number;
  /** S、P 各写一遍、读一遍：4N² */
  sp: number;
  total: number;
}
/** 标准实现的 HBM 读写：读 Q、K 算 S、写 S；读 S 算 P、写 P；读 P、V 算 O、写 O */
export function standardTraffic(n: number, d: number): StandardTraffic {
  const qkvo = 4 * n * d;
  const sp = 4 * n * n;
  return { qkvo, sp, total: qkvo + sp };
}

/** Q 块 i 要算几个 K、V 块：causal 时算到这个 Q 块最后一行能看到的最后一个 key 所在的块为止，后面的整块跳过 */
export function kvBlocks(i: number, n: number, bq: number, bk: number, causal: boolean): number {
  const all = nBlocks(n, bk);
  if (!causal) return all;
  // 这个 Q 块最后一行的位置（最后一个 Q 块不满时会超过 n − 1，外面的 min 截到全部 K、V 块）
  const last = (i + 1) * bq - 1;
  return Math.min(Math.floor(last / bk) + 1, all);
}

/** 一共算几对（Q 块，K/V 块） */
export function pairCount(n: number, bq: number, bk: number, causal: boolean): number {
  let pairs = 0;
  for (let i = 0; i < nBlocks(n, bq); i++) pairs += kvBlocks(i, n, bq, bk, causal);
  return pairs;
}

export interface TiledTraffic {
  q: number;
  /** 每算一对块读一遍这个 K、V 块 */
  kv: number;
  o: number;
  /** 每行一个 logsumexp */
  lse: number;
  total: number;
}
/** FlashAttention-2 循环顺序下的 HBM 读写：Q 读一遍，K、V 每算一对块读一遍，O 写一遍，每行写一个 logsumexp */
export function tiledTraffic(n: number, d: number, bq: number, bk: number, causal: boolean): TiledTraffic {
  let kv = 0;
  for (let i = 0; i < nBlocks(n, bq); i++) for (let j = 0; j < kvBlocks(i, n, bq, bk, causal); j++) kv += 2 * blockLen(j, n, bk) * d;
  const q = n * d;
  const o = n * d;
  return { q, kv, o, lse: n, total: q + kv + o + n };
}

export const logsumexp = (xs: readonly number[]): number => {
  const m = Math.max(...xs);
  return m + Math.log(xs.reduce((a, x) => a + Math.exp(x - m), 0));
};

export interface OnlineStep {
  /** 读的是第几个 K、V 块 */
  j: number;
  /** 这一块里最大的分数和它的位置 */
  blockMax: number;
  argmax: number;
  /** 读完这一块以后的 m、ℓ */
  m: number;
  l: number;
  /** 读这一块时旧的 ℓ 和 O 乘上的 exp(m_旧 − m_新)；第一块之前 m = −∞，系数是 0 */
  scale: number;
}
/** 一行分数一块一块读进来的在线 softmax：每块之后的 m、ℓ，最后每行存下的 logsumexp = m + log ℓ */
export function onlineRow(scores: readonly number[], bk: number): { steps: OnlineStep[]; lse: number } {
  let m = -Infinity;
  let l = 0;
  const steps: OnlineStep[] = [];
  for (let j = 0; j < nBlocks(scores.length, bk); j++) {
    const blk = scores.slice(j * bk, (j + 1) * bk);
    const blockMax = Math.max(...blk);
    const mNew = Math.max(m, blockMax);
    const scale = Math.exp(m - mNew);
    l = scale * l + blk.reduce((a, s) => a + Math.exp(s - mNew), 0);
    m = mNew;
    steps.push({ j, blockMax, argmax: j * bk + blk.indexOf(blockMax), m, l, scale });
  }
  return { steps, lse: m + Math.log(l) };
}
/** 真正发生的 rescale：第一块以后 m 变大的那几步 */
export const rescales = (steps: readonly OnlineStep[]): OnlineStep[] => steps.filter((s) => s.j > 0 && s.scale < 1);

export interface SplitKv {
  /** 每段自己的 logsumexp */
  parts: number[];
  /** 合并后的 logsumexp：各段 logsumexp 再取一次 logsumexp */
  lse: number;
  /** 每段输出的权重 exp(lse_段 − lse)，加起来是 1 */
  weights: number[];
}
/** decode 的 split-KV：一个 query 的分数切成长 bk 的段，每段各算 logsumexp，再按 logsumexp 合并 */
export function splitKv(scores: readonly number[], bk: number): SplitKv {
  const parts = Array.from({ length: nBlocks(scores.length, bk) }, (_, j) => logsumexp(scores.slice(j * bk, (j + 1) * bk)));
  const lse = logsumexp(parts);
  return { parts, lse, weights: parts.map((p) => Math.exp(p - lse)) };
}

export type LoopOrder = 'fa1' | 'fa2';
/** 两种循环顺序：fa1 外层 K、V 块、内层 Q 块（2205.14135 Algorithm 1），fa2 外层 Q 块、内层 K、V 块（2307.08691 Algorithm 1） */
export function loopTrace(order: LoopOrder, t: number): { visit: number[][]; oWrites: number } {
  const visit = Array.from({ length: t }, () => Array<number>(t).fill(0));
  let k = 0;
  let oWrites = 0;
  for (let a = 0; a < t; a++) {
    for (let b = 0; b < t; b++) {
      const [i, j] = order === 'fa1' ? [b, a] : [a, b];
      visit[i][j] = ++k;
      // FlashAttention：每算一对块，这个 Q 块的 O（还有 ℓ、m）都写回 HBM
      if (order === 'fa1') oWrites++;
    }
    // FlashAttention-2：一个 Q 块读完所有 K、V 块才写一次 O
    if (order === 'fa2') oWrites++;
  }
  return { visit, oWrites };
}

/**
 * 一个格子怎么画：hbm 整个写进 HBM、idle 这一步不看、todo 还没读到、tile 正在 SRAM 里算、
 * done 算过了、max 让 m 变大的那个分数（触发 rescale）、mask causal 遮掉的格子、skip 整块跳过的块里的格子
 */
export type FaCell = 'hbm' | 'idle' | 'todo' | 'tile' | 'done' | 'max' | 'mask' | 'skip';
export type FaLayout = 'grid' | 'order' | 'decode';

export interface FaFrame {
  layout: FaLayout;
  /** grid 布局时 8 × 8 个格子，cells[r][c]：第 r 个 query、第 c 个 key */
  cells: FaCell[][];
  /** 格子里写出分数的行 */
  numbered: number[];
}

export const FA_STEP_COUNT = 6;

const fill = (kind: FaCell): FaCell[][] => Array.from({ length: FA_N }, () => Array<FaCell>(FA_N).fill(kind));
const qRows = (i: number): number[] => Array.from({ length: blockLen(i, FA_N, FA_BLOCK) }, (_, k) => i * FA_BLOCK + k);

/** 第 step 步（从 0 起）怎么画 */
export function frameAt(step: number): FaFrame {
  if (!(Number.isInteger(step) && step >= 0 && step < FA_STEP_COUNT)) throw new Error(`step ${step} out of range`);
  const rows = qRows(FA_Q_BLOCK);
  if (step === 0) return { layout: 'grid', cells: fill('hbm'), numbered: [] };
  if (step === 1) {
    const cells = fill('idle');
    for (const r of rows) for (let c = 0; c < FA_N; c++) cells[r][c] = c < FA_BLOCK ? 'tile' : 'todo';
    return { layout: 'grid', cells, numbered: rows };
  }
  if (step === 2) {
    const cells = fill('idle');
    for (const r of rows) {
      for (let c = 0; c < FA_N; c++) cells[r][c] = 'done';
      for (const s of rescales(onlineRow(FA_S[r], FA_BLOCK).steps)) cells[r][s.argmax] = 'max';
    }
    return { layout: 'grid', cells, numbered: rows };
  }
  if (step === 3) {
    const cells = fill('done');
    for (let r = 0; r < FA_N; r++) {
      const i = Math.floor(r / FA_BLOCK);
      for (let c = 0; c < FA_N; c++) {
        if (Math.floor(c / FA_BLOCK) >= kvBlocks(i, FA_N, FA_BLOCK, FA_BLOCK, true)) cells[r][c] = 'skip';
        else if (c > r) cells[r][c] = 'mask';
      }
    }
    return { layout: 'grid', cells, numbered: [] };
  }
  return { layout: step === 4 ? 'order' : 'decode', cells: fill('idle'), numbered: step === 5 ? [FA_DECODE_ROW] : [] };
}

/**
 * 几何（SVG 坐标）。grid：左边一列是 Q 块的标签，上面是「K、V 块」和每块的编号，8 × 8 个格子，块和块之间空得宽一些。
 * order：左右两个 4 × 4 的小格子图，上面两行标题。decode：只画第 7 行，下面是每段的括号、logsumexp 和合并。
 */
export const FX = {
  W: 300,
  H: 236,
  X0: 56,
  Y0: 28,
  HEAD_T: 10,
  HEAD_Y: 22,
  CELL: 22,
  GAP: 2,
  BGAP: 6,
  M_CELL: 20,
  M_GAP: 3,
  M_X: [46, 196],
  M_Y: 78,
  M_T1: 44,
  M_T2: 58,
  D_HEAD_Y: 52,
  D_Y: 62,
  D_LSE_Y: 106,
  D_BOX_Y: 154,
  D_BOX_W: 132,
  D_BOX_H: 22,
} as const;
export const faX = (c: number): number => FX.X0 + c * (FX.CELL + FX.GAP) + Math.floor(c / FA_BLOCK) * (FX.BGAP - FX.GAP);
export const faY = (r: number): number => FX.Y0 + r * (FX.CELL + FX.GAP) + Math.floor(r / FA_BLOCK) * (FX.BGAP - FX.GAP);
/** 一个块的宽（2 个格子加中间的缝） */
export const FA_BW = FA_BLOCK * FX.CELL + (FA_BLOCK - 1) * FX.GAP;
/** 8 个格子的总宽 */
export const FA_GRID = faX(FA_N - 1) + FX.CELL - FX.X0;
/** 小格子图第 k 格的左上角（左图 g = 0，右图 g = 1） */
export const mX = (g: number, j: number): number => FX.M_X[g] + j * (FX.M_CELL + FX.M_GAP);
export const mY = (i: number): number => FX.M_Y + i * (FX.M_CELL + FX.M_GAP);
export const FA_MINI = nBlocks(FA_N, FA_BLOCK) * FX.M_CELL + (nBlocks(FA_N, FA_BLOCK) - 1) * FX.M_GAP;

/** 读数：分数一位小数，m、ℓ、logsumexp、系数和权重三位 */
export const f1 = (x: number): string => x.toFixed(1);
export const f3 = (x: number): string => x.toFixed(3);
```

HBM 读写按「数」计（Design decision 5）。标准实现照 2205.14135 的 Algorithm 0：读 Q、K，写 S；读 S，写 P；读 P、V，写 O，合计 $4Nd + 4N^2$，$N = 8$、$d = 2$ 时是 $64 + 256 = 320$。分块照 2307.08691 的 Algorithm 1（外层 Q 块）：读一遍 Q（16），每算一对块读一遍这个 K、V 块（16 对 × 8 = 128），写 O（16）和每行一个 logsumexp（8），合计 168；causal 时只算 10 对，K、V 读 80，合计 120。原版 FlashAttention 的循环顺序（外层 K、V 块）在玩具里只数 O 写回几次：每算一对块写回一次，16 次；FlashAttention-2 每个 Q 块写一次，4 次。玩具的 $d$ 和块长都只有 2，按原版顺序数全部读写会比标准实现还多，那是玩具尺寸的假象，所以图里不画这个总数（已知的取舍 2）。`kvBlocks` 里先不截到 $n - 1$：最后一个 Q 块不满时 `last` 会超出，外面的 `min` 截到全部 K、V 块，结果一样。

- [ ] **Step 4: 组件**

新建 `src/components/viz/FlashAttentionStepper.tsx`：

```tsx
import {
  f1,
  f3,
  FA_BLOCK,
  FA_BW,
  FA_D,
  FA_DECODE_ROW,
  FA_GRID,
  FA_MINI,
  FA_N,
  FA_Q_BLOCK,
  FA_S,
  FA_STEP_COUNT,
  faX,
  faY,
  frameAt,
  FX,
  kvBlocks,
  loopTrace,
  mX,
  mY,
  nBlocks,
  onlineRow,
  pairCount,
  rescales,
  splitKv,
  standardTraffic,
  tiledTraffic,
  type FaCell,
} from '../../lib/flash-attention';
import { Board } from './primitives/Board';
import { Stepper, type StepDef } from './Stepper';

/** 6 步的标题和说明：机制照 2205.14135、2307.08691 和 Flash-Decoding 的博客（2023 年 10 月） */
export const FA_STEP_DEFS: StepDef[] = [
  {
    title: '① 标准 attention：S 和 P 整个进出 HBM',
    caption:
      '8 个 token，head 维度 d = 2，每格是一个 query 对一个 key 的分数。标准实现分三步：读 Q、K 算 S = QKᵀ / √d，写进 HBM；读出 S 算 softmax，得到的 P 写回 HBM；读 P 和 V 算 O，写回 HBM。S、P 都是 N × N（N 是 token 数），这两个矩阵各写一遍、读一遍就是 4N² = 256 个数，读 Q、K、V 和写 O 只有 4Nd = 64 个。N 越长，N² 这一项越占大头。',
  },
  {
    title: '② 分块：Q 块留在 SRAM，K、V 块依次读进来',
    caption:
      'FlashAttention 把 Q、K、V 沿序列切成块（这里块长 2），一次只把几块读进片上的 SRAM 算。图里按 FlashAttention-2 的循环顺序画：Q 块 3（第 6、7 行）留在 SRAM，K、V 块 0 到 3 依次读进来，每读一块只算这一块的 2 × 2 个分数，用完就丢。每行只记三样：到目前为止的最大分数 m、exp(s − m) 的和 ℓ、还没除以 ℓ 的输出 O。S、P 一个数也不写进 HBM：整个前向读一遍 Q，每个 Q 块各读一遍 K、V，最后写 O 和每行一个 logsumexp。',
  },
  {
    title: '③ rescale：m 变大时，旧的 ℓ 和 O 先乘上 exp(m_旧 − m_新)',
    caption:
      '第 6 行读到 K、V 块 2 时出现 2.5，比原来的 m = 1.0 大：之前攒的 ℓ 和 O 都是按 exp(s − 1.0) 算的，乘上 exp(1.0 − 2.5) ≈ 0.223 就换成按新的 m 算，再加上这一块。第 7 行在块 1、块 3 各换一次。读完所有块，O 除以 ℓ 就是这一行 softmax 加权的结果，数学上和一次算整行相等。每行还存下 logsumexp = m + log ℓ：反向传播靠它重算 P，第 ⑥ 步合并也要用它。',
  },
  {
    title: '④ causal：对角线以上的块整块跳过',
    caption:
      'causal attention 里第 r 行只看位置不超过 r 的 key，所以 Q 块 i 只用到 K、V 块 0 到 i：16 个块里算 10 个，对角线以上的 6 个整块不读、不算。只有对角线上的 4 个块要逐格遮，每块遮掉 1 格。HBM 读写从 168 个数降到 120 个，省下的是那 6 个块的 K、V；标准实现照样把整个 S、P 写进 HBM，带不带 causal 都是 320。块数多时，要算的块接近一半。',
  },
  {
    title: '⑤ FlashAttention-2：外层循环换成 Q 块',
    caption:
      'FlashAttention（2205.14135）外层循环 K、V 块、内层循环 Q 块：每算一对块，都要把这个 Q 块的 O、ℓ、m 从 HBM 读出来、更新、写回，O 每一步都除好 ℓ。FlashAttention-2（2307.08691）把两层循环对调：一个 Q 块的 O、ℓ、m 一直留在片上，O 在循环里不除以 ℓ，读完所有 K、V 块才除一次，再写回 O 和 logsumexp。外层的 Q 块互不依赖，可以交给不同的线程块同时算：除了 batch 和 head，序列长度这一维也能并行，序列长、batch 小的时候更能用满 GPU。',
  },
  {
    title: '⑥ decode：split-KV，各段算完按 logsumexp 合并',
    caption:
      'decode 时每个请求一步只有 1 个 query（这里拿第 7 行当新 token，它看全部 8 个 key）。Flash-Decoding 的博客指出，FlashAttention 按 batch 和 query 的块并行，batch 比 GPU 上流式多处理器的个数（A100 是 108 个）还少时只用得上 GPU 的一小部分。它把 K、V 沿序列切成几段（这里 4 段），各段并行算出自己归一化好的输出和 logsumexp；最后按 exp(lse_段 − lse) 加权相加，lse 是 4 段的 logsumexp 再取一次 logsumexp。合并出的 lse 和第 ③ 步整行算的一样。',
  },
];

if (FA_STEP_DEFS.length !== FA_STEP_COUNT) throw new Error('FA_STEP_DEFS must match FA_STEP_COUNT');

const T = nBlocks(FA_N, FA_BLOCK);
const STD = standardTraffic(FA_N, FA_D);
const TILED = tiledTraffic(FA_N, FA_D, FA_BLOCK, FA_BLOCK, false);
const CAUSAL = tiledTraffic(FA_N, FA_D, FA_BLOCK, FA_BLOCK, true);
const ROWS = [FA_Q_BLOCK * FA_BLOCK, FA_Q_BLOCK * FA_BLOCK + 1];
const ONLINE = ROWS.map((r) => onlineRow(FA_S[r], FA_BLOCK));
const SPLIT = splitKv(FA_S[FA_DECODE_ROW], FA_BLOCK);
const FA1 = loopTrace('fa1', T);
const FA2 = loopTrace('fa2', T);
const SKIPPED = Array.from({ length: T }, (_, i) =>
  Array.from({ length: T }, (_, j) => j).filter((j) => j >= kvBlocks(i, FA_N, FA_BLOCK, FA_BLOCK, true)).map((j) => [i, j] as const),
).flat();

function Cell({ r, c, kind, numbered }: { r: number; c: number; kind: FaCell; numbered: boolean }) {
  return (
    <g className={`fax__cell fax__cell--${kind}`} data-rc={`${r}-${c}`} data-hl={kind === 'tile' ? 'tile' : kind === 'max' ? 'rescale' : undefined}>
      <rect x={faX(c)} y={faY(r)} width={FX.CELL} height={FX.CELL} rx={2} />
      {numbered && (
        <text x={faX(c) + FX.CELL / 2} y={faY(r) + FX.CELL / 2} textAnchor="middle" dominantBaseline="central">
          {f1(FA_S[r][c])}
        </text>
      )}
    </g>
  );
}

function Grid({ step }: { step: number }) {
  const f = frameAt(step);
  return (
    <>
      <text className="fax__head" x={FX.X0 + FA_GRID / 2} y={FX.HEAD_T} textAnchor="middle">
        K、V 块
      </text>
      {Array.from({ length: T }, (_, j) => (
        <text key={j} className="fax__head" x={faX(j * FA_BLOCK) + FA_BW / 2} y={FX.HEAD_Y} textAnchor="middle">
          {String(j)}
        </text>
      ))}
      {Array.from({ length: T }, (_, i) => (
        <text key={i} className="fax__label" x={FX.X0 - 6} y={faY(i * FA_BLOCK) + FA_BW / 2} textAnchor="end" dominantBaseline="central">
          {`Q 块 ${i}`}
        </text>
      ))}
      {f.cells.map((row, r) =>
        row.map((kind, c) => (kind === 'skip' ? null : <Cell key={`${r}-${c}`} r={r} c={c} kind={kind} numbered={f.numbered.includes(r)} />)),
      )}
      {step === 3 &&
        SKIPPED.map(([i, j]) => (
          <g key={`${i}-${j}`} className="fax__skip" data-hl="skip" data-ij={`${i}-${j}`}>
            <rect x={faX(j * FA_BLOCK)} y={faY(i * FA_BLOCK)} width={FA_BW} height={FA_BW} rx={3} />
            <text x={faX(j * FA_BLOCK) + FA_BW / 2} y={faY(i * FA_BLOCK) + FA_BW / 2} textAnchor="middle" dominantBaseline="central">
              跳过
            </text>
          </g>
        ))}
    </>
  );
}

const ORDER_TITLES = [
  ['FlashAttention', '外层循环：K、V 块'],
  ['FlashAttention-2', '外层循环：Q 块'],
];

function Order() {
  return (
    <>
      {[FA1, FA2].map((tr, g) => (
        <g key={g} className={`fax__mini fax__mini--${g === 0 ? 'fa1' : 'fa2'}`} data-hl={g === 1 ? 'order' : undefined}>
          <text className="fax__title" x={FX.M_X[g] + FA_MINI / 2} y={FX.M_T1} textAnchor="middle">
            {ORDER_TITLES[g][0]}
          </text>
          <text className="fax__head" x={FX.M_X[g] + FA_MINI / 2} y={FX.M_T2} textAnchor="middle">
            {ORDER_TITLES[g][1]}
          </text>
          <text className="fax__head" x={FX.M_X[g] - 4} y={mY(0) + FX.M_CELL / 2} textAnchor="end" dominantBaseline="central">
            Q 块 ↓
          </text>
          <text className="fax__head" x={FX.M_X[g] + FA_MINI / 2} y={mY(T - 1) + FX.M_CELL + 13} textAnchor="middle">
            K、V 块 →
          </text>
          {tr.visit.map((row, i) =>
            row.map((k, j) => (
              <g key={`${i}-${j}`} className="fax__mc" data-ij={`${i}-${j}`}>
                <rect x={mX(g, j)} y={mY(i)} width={FX.M_CELL} height={FX.M_CELL} rx={2} />
                <text x={mX(g, j) + FX.M_CELL / 2} y={mY(i) + FX.M_CELL / 2} textAnchor="middle" dominantBaseline="central">
                  {String(k)}
                </text>
              </g>
            )),
          )}
        </g>
      ))}
    </>
  );
}

function Decode() {
  const r = FA_DECODE_ROW;
  const cx = FX.X0 + FA_GRID / 2;
  return (
    <>
      {Array.from({ length: T }, (_, j) => (
        <text key={j} className="fax__head" x={faX(j * FA_BLOCK) + FA_BW / 2} y={FX.D_HEAD_Y} textAnchor="middle">
          {`段 ${j}`}
        </text>
      ))}
      <text className="fax__label" x={FX.X0 - 6} y={FX.D_Y + FX.CELL / 2} textAnchor="end" dominantBaseline="central">
        新 token
      </text>
      {FA_S[r].map((s, c) => (
        <g key={c} className="fax__cell fax__cell--done" data-rc={`${r}-${c}`}>
          <rect x={faX(c)} y={FX.D_Y} width={FX.CELL} height={FX.CELL} rx={2} />
          <text x={faX(c) + FX.CELL / 2} y={FX.D_Y + FX.CELL / 2} textAnchor="middle" dominantBaseline="central">
            {f1(s)}
          </text>
        </g>
      ))}
      <g className="fax__merge" data-hl="merge">
        {SPLIT.parts.map((p, j) => {
          const x0 = faX(j * FA_BLOCK);
          const x1 = x0 + FA_BW;
          const y = FX.D_Y + FX.CELL + 4;
          return (
            <g key={j} className="fax__seg" data-j={j}>
              <path className="fax__brace" d={`M${x0} ${y} V${y + 4} H${x1} V${y}`} />
              <text className="fax__lse" x={(x0 + x1) / 2} y={FX.D_LSE_Y} textAnchor="middle">
                {f3(p)}
              </text>
              <line x1={(x0 + x1) / 2} y1={FX.D_LSE_Y + 6} x2={cx} y2={FX.D_BOX_Y} />
            </g>
          );
        })}
        <rect className="fax__box" x={cx - FX.D_BOX_W / 2} y={FX.D_BOX_Y} width={FX.D_BOX_W} height={FX.D_BOX_H} rx={4} />
        <text className="fax__boxtext" x={cx} y={FX.D_BOX_Y + FX.D_BOX_H / 2} textAnchor="middle" dominantBaseline="central">
          {`按 logsumexp 合并：${f3(SPLIT.lse)}`}
        </text>
      </g>
      <text className="fax__head" x={FX.X0 - 6} y={FX.D_LSE_Y} textAnchor="end">
        lse
      </text>
    </>
  );
}

/** 每一步图下面的读数（HTML，data-v 是读数，data-hl 和代码联动） */
function Readouts({ step }: { step: number }) {
  if (step === 0)
    return (
      <>
        <p className="fax__row">
          {'HBM 读写 '}
          <b data-v="hbm">{String(STD.total)}</b>
          {' 个数'}
        </p>
        <p className="fax__row">
          {'S、P 各写一遍、读一遍 '}
          <b data-v="sp">{String(STD.sp)}</b>
          {'，读 Q、K、V 和写 O '}
          <b data-v="qkvo">{String(STD.qkvo)}</b>
        </p>
      </>
    );
  if (step === 1) {
    const [a, b] = ONLINE.map((o) => o.steps[0]);
    return (
      <>
        <p className="fax__row" data-hl="tile">
          {`读完 K、V 块 0：第 ${ROWS[0]} 行 m = `}
          <b data-v="m6">{f1(a.m)}</b>
          {'、ℓ = '}
          <b data-v="l6">{f3(a.l)}</b>
          {`，第 ${ROWS[1]} 行 m = `}
          <b data-v="m7">{f1(b.m)}</b>
          {'、ℓ = '}
          <b data-v="l7">{f3(b.l)}</b>
        </p>
        <p className="fax__row">
          {'整个前向 HBM 读写 '}
          <b data-v="hbm">{String(TILED.total)}</b>
          {` 个数：读 Q ${TILED.q}，读 K、V `}
          <b data-v="kv">{String(TILED.kv)}</b>
          {`（每个 Q 块各读一遍），写 O ${TILED.o}、logsumexp ${TILED.lse}`}
        </p>
      </>
    );
  }
  if (step === 2) {
    const [a, b] = ONLINE.map((o) => rescales(o.steps));
    return (
      <>
        {ONLINE.map((o, k) => (
          <p key={k} className="fax__row">
            {`第 ${ROWS[k]} 行的 m：`}
            <b data-v={`m${ROWS[k]}`}>{o.steps.map((s) => f1(s.m)).join(' → ')}</b>
          </p>
        ))}
        <p className="fax__row" data-hl="rescale">
          {'rescale '}
          <b data-v="rescales">{String(a.length + b.length)}</b>
          {` 次：第 ${ROWS[0]} 行乘上 `}
          <b data-v="f6">{a.map((s) => f3(s.scale)).join('、')}</b>
          {`，第 ${ROWS[1]} 行乘上 `}
          <b data-v="f7">{b.map((s) => f3(s.scale)).join('、')}</b>
        </p>
        <p className="fax__row">
          {`每行存下的 logsumexp：第 ${ROWS[0]} 行 `}
          <b data-v="lse6">{f3(ONLINE[0].lse)}</b>
          {`，第 ${ROWS[1]} 行 `}
          <b data-v="lse7">{f3(ONLINE[1].lse)}</b>
        </p>
      </>
    );
  }
  if (step === 3) {
    const pairs = pairCount(FA_N, FA_BLOCK, FA_BLOCK, true);
    return (
      <>
        <p className="fax__row" data-hl="skip">
          {'算的块 '}
          <b data-v="blocks">{`${pairs} / ${T * T}`}</b>
          {'，整块跳过 '}
          <b data-v="skip">{String(SKIPPED.length)}</b>
          {' 个'}
        </p>
        <p className="fax__row">
          {'对角线上的块里遮掉的格子 '}
          <b data-v="masked">{String(frameAt(3).cells.flat().filter((k) => k === 'mask').length)}</b>
          {' 个'}
        </p>
        <p className="fax__row">
          {'HBM 读写 '}
          <b data-v="hbm">{String(CAUSAL.total)}</b>
          {` 个数（不带 causal 是 ${TILED.total}，标准实现是 ${STD.total}）`}
        </p>
      </>
    );
  }
  if (step === 4)
    return (
      <>
        <p className="fax__row">
          {'FlashAttention：每算一对块写回一次这个 Q 块的 O、ℓ、m，O 写回 '}
          <b data-v="o1">{String(FA1.oWrites)}</b>
          {' 次'}
        </p>
        <p className="fax__row" data-hl="order">
          {'FlashAttention-2：每个 Q 块读完所有 K、V 块才写一次 O 和 logsumexp，O 写回 '}
          <b data-v="o2">{String(FA2.oWrites)}</b>
          {' 次，'}
          <b data-v="par">{String(T)}</b>
          {' 个 Q 块可以同时算'}
        </p>
      </>
    );
  return (
    <>
      <p className="fax__row">
        {'4 段各自的 logsumexp：'}
        <b data-v="parts">{SPLIT.parts.map(f3).join('、')}</b>
      </p>
      <p className="fax__row" data-hl="merge">
        {'合并的权重 exp(lse_段 − lse)：'}
        <b data-v="weights">{SPLIT.weights.map(f3).join('、')}</b>
      </p>
      <p className="fax__row">
        {'合并后 lse = '}
        <b data-v="lse">{f3(SPLIT.lse)}</b>
        {`，和第 ③ 步第 ${FA_DECODE_ROW} 行整行算的 `}
        <b data-v="full">{f3(ONLINE[1].lse)}</b>
        {' 一样'}
      </p>
    </>
  );
}

/** 第 step 步：上面是分数格子（第 ⑤ 步换成两种循环顺序，第 ⑥ 步只画 decode 的一行），下面是读数 */
export function FlashFigure({ step }: { step: number }) {
  const { layout } = frameAt(step);
  return (
    <div className="fax" data-step={step}>
      <Board width={FX.W} height={FX.H} label={`FlashAttention 第 ${step + 1} 步：${FA_STEP_DEFS[step].title}`}>
        {layout === 'grid' && <Grid step={step} />}
        {layout === 'order' && <Order />}
        {layout === 'decode' && <Decode />}
      </Board>
      <div className="fax__read mono">
        <Readouts step={step} />
      </div>
      <p className="fax__note">示意：分数是随手取的一张 8 × 8 表；head 维度 d 取 2、块长取 2（FlashAttention-2 的论文里块常取 64 或 128）；HBM 读写按「数」计，不乘每个数的字节数。</p>
    </div>
  );
}

/** flash-attention 页「图示」的分步动画：标准实现 → 分块 → rescale → causal 跳块 → FlashAttention-2 的循环顺序 → decode 的 split-KV */
export default function FlashAttentionStepper() {
  return (
    <Stepper
      label="FlashAttention 怎样少读写 HBM：8 个 token、块长 2，从标准实现把 S、P 整个写进 HBM，到分块和在线 softmax、rescale、causal 整块跳过、FlashAttention-2 的循环顺序和 decode 时的 split-KV"
      steps={FA_STEP_DEFS}
    >
      {(step) => <FlashFigure step={step} />}
    </Stepper>
  );
}
```

6 步的说明照 Design decision 5 和「核对过的数字」：FlashAttention-1 每一步都把 O 除好 ℓ，存 O、$m$、$\ell$ 给反向；只存 logsumexp、O 在循环里不除以 ℓ、外层换成 Q 块、按序列长度并行，都是 FlashAttention-2 的改动。Flash-Decoding 的博客说 FlashAttention 按 batch 和 query 的块并行（博客原话是「batch size and query length dimensions」），batch 比流式多处理器的个数（A100 是 108 个）还少时只用得上 GPU 的一小部分；这里只转述博客，不写它没给出测量的「不到 1%」。

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/flash-attention.test.tsx`
Expected：`Tests  15 passed (15)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- FlashAttentionStepper（flash-attention 的「图示」：标准实现、分块、rescale、causal 跳块、两种循环顺序、split-KV） ---------- */
.fax .viz-svg { max-width: 460px; margin-inline: auto; }
.viz-svg .fax__head, .viz-svg .fax__label { font-size: 9px; fill: var(--text-2); }
.viz-svg .fax__title { font-size: 9.5px; font-weight: 600; fill: var(--text); }
.fax__cell rect { fill: color-mix(in srgb, var(--accent) 16%, var(--surface)); stroke: var(--accent); stroke-width: 1; }
.viz-svg .fax__cell text { font-size: 8.5px; fill: var(--text); }
/* 整个写进 HBM 的 S、P */
.fax__cell--hbm rect { fill: var(--warn-bg); stroke: var(--warn-text); }
.fax__cell--idle rect { fill: var(--surface-2); stroke: var(--viz-muted); stroke-opacity: 0.5; }
.fax__cell--todo rect { fill: var(--surface); stroke-dasharray: 2 2; }
.fax__cell--tile rect, .fax__cell--max rect { fill: var(--accent); }
.viz-svg .fax__cell--tile text, .viz-svg .fax__cell--max text { fill: var(--on-accent); font-weight: 700; }
.fax__cell--mask rect { fill: var(--surface-2); stroke: var(--viz-muted); stroke-dasharray: 2 2; }
.fax__skip rect { fill: var(--surface); stroke: var(--viz-muted); stroke-dasharray: 3 2; }
.viz-svg .fax__skip text { font-size: 9px; fill: var(--text-2); }
.fax__mc rect { fill: var(--surface); stroke: var(--accent); stroke-width: 1; }
.viz-svg .fax__mc text { font-size: 8.5px; fill: var(--text); }
.fax__mini--fa2 .fax__mc rect { fill: color-mix(in srgb, var(--accent) 16%, var(--surface)); }
.fax__brace { fill: none; stroke: var(--text-2); stroke-width: 1; }
.fax__merge line { stroke: var(--viz-muted); stroke-width: 1; }
.viz-svg .fax__lse { font-size: 8.5px; fill: var(--accent); font-weight: 700; }
.fax__box { fill: var(--surface); stroke: var(--accent); stroke-width: 1.5; }
.viz-svg .fax__boxtext { font-size: 9px; fill: var(--text); }
.fax__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.fax__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.fax__read b { color: var(--accent); }
.fax__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
.fax__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

跳过的块画成一个虚线框、写「跳过」，填的是 `--surface`，不是 `fill: none`：联动高亮靠指针落在图元上（D48）。整个写进 HBM 的格子用 `--warn-bg` 填、`--warn-text` 描边；SVG 里的文字只用 `--text`、`--text-2`、`--accent`、`--on-accent`（`--on-accent` 只放在主色实心的格子上），本计划不加新的文字和背景组合，`tests/unit/contrast.test.ts` 不用改。SVG 里的标签在 Task 4 的 E2E 里用 `getComputedTextLength()` 量（D43）。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/flash-attention.test.tsx`，看到失败后恢复（先 `cp src/lib/flash-attention.ts .superpowers/sdd/8a-logs/flash-attention.ts.bak`，看完 `cp` 回来，再 `cmp` 确认一样）：
1. S、P 只算写一遍：`  const sp = 4 * n * n;` 改成 `  const sp = 2 * n * n;`：`3 failed`。
2. causal 少算对角块：`  return Math.min(Math.floor(last / bk) + 1, all);` 改成 `  return Math.min(Math.floor(last / bk), all);`：`4 failed`。
3. 最后一块不满时也按满块读：`kv += 2 * blockLen(j, n, bk) * d;` 改成 `kv += 2 * bk * d;`：`1 failed`。
4. 不 rescale：`    const scale = Math.exp(m - mNew);` 改成 `    const scale = 1;`：`4 failed`。
5. logsumexp 忘了加回 m：`  return { steps, lse: m + Math.log(l) };` 改成 `  return { steps, lse: Math.log(l) };`：`3 failed`。
6. split-KV 各段平均：`  return { parts, lse, weights: parts.map((p) => Math.exp(p - lse)) };` 改成 `  return { parts, lse, weights: parts.map(() => 1 / parts.length) };`：`2 failed`。
7. FlashAttention-2 也每对块写回 O：`    if (order === 'fa2') oWrites++;` 改成 `    if (order === 'fa2') oWrites += t;`：`2 failed`。
8. 对角线上的格子也遮掉：`        else if (c > r) cells[r][c] = 'mask';` 改成 `        else if (c >= r) cells[r][c] = 'mask';`：`2 failed`。
9. logsumexp 不先减最大值（`src/lib/flash-attention.ts` 里 `logsumexp` 的两行函数体改成一行 `  return Math.log(xs.reduce((a, x) => a + Math.exp(x), 0));`）：`1 failed`（分数加上 1000 的那条断言）。
10. 组件里让 m 变大的格子不联动：`src/components/viz/FlashAttentionStepper.tsx` 的 `data-hl={kind === 'tile' ? 'tile' : kind === 'max' ? 'rescale' : undefined}` 改成 `data-hl={kind === 'tile' ? 'tile' : undefined}`：`1 failed`。

第 2、4、5、6 条在 Task 4 的 Python 一侧有对应的错误，那边的测试也抓得住。

- [ ] **Step 8: README**

`README.md`，图组件清单，在 `MlpBackpropStepper` 那一条前面（Task 1 加的 `PrefillDecodeExplorer` 那一条后面）：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `FlashAttentionStepper`（flash-attention，`client:visible`）：Stepper，8 个 token、块长 2、head 维度 2 的玩具 attention（分数是一张随手取的 8 × 8 表，示意），走 6 步：标准实现把 S、P 整个写进 HBM（64 格用警示色，HBM 读写 320 个数，其中 S、P 占 256）、分块（Q 块 3 即第 6、7 行留在 SRAM，K、V 块 0 的 4 格主色实心，读完以后两行的 m、ℓ；整个前向 168 个数）、rescale（让 m 变大的 3 格主色实心，两行 m 的变化、乘上的系数和 logsumexp 3.334、3.730）、causal（16 块里算 10 块，对角线以上 6 块画成虚线框、写「跳过」，对角块各遮掉 1 格，120 个数）、两种循环顺序（左右两个 4 × 4 小图标出访问的先后：FlashAttention 外层 K、V 块，O 写回 16 次；FlashAttention-2 外层 Q 块，4 次）、decode 的 split-KV（第 7 行分 4 段，每段的 logsumexp 1.313、2.201、1.474、3.201，权重和合并后的 3.730）；画图的是 `FlashFigure`（`step`）。HBM 读写按「数」计、不乘字节数；数据和几何在 `src/lib/flash-attention.ts`，和 `solutions/inference/flash_attention.py` 配同一张分数表时 logsumexp 和 causal 算的块数一样。联动 key：`tile`（第 2 步 SRAM 里的块和那一行读数）、`rescale`（第 3 步让 m 变大的格子和 rescale 那一行）、`skip`（第 4 步跳过的块和那一行）、`order`（第 5 步 FlashAttention-2 的小图和那一行）、`merge`（第 6 步的分段、合并框和权重那一行）。读数的行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `fax__` 一节。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  86 passed (86)`、`Tests  633 passed (633)`；pytest `417 passed`；`63 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`803 passed`、`11 skipped`（这个任务只加单元测试）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/flash-attention.ts src/components/viz/FlashAttentionStepper.tsx tests/unit/flash-attention.test.tsx src/styles/viz.css README.md
git commit -m "feat: FlashAttentionStepper for flash-attention (8 tokens, block 2, head dim 2: standard attention's HBM traffic, a Q block in SRAM with running m and ℓ, rescale when the max grows, causal block skipping, the FlashAttention and FlashAttention-2 loop orders and their O writes, decode split-KV merged by logsumexp)"
```

---

### Task 4: flash-attention 知识点（按 FlashAttention-2 的循环顺序分块的前向、causal 跳块和 split-KV 合并的 NumPy 解法 + 页面 + E2E），inference 模块的第二页；登记 `HBM`、`SRAM`；从 attention-basics（已审）、prefill-decode 指过来

**推荐模型：** standard（内容照抄；已有的页只加一句）

**Files:**
- Create: `solutions/inference/flash_attention.py`、`solutions/inference/test_flash_attention.py`、`tests/e2e/flash-attention.spec.ts`、`src/content/topics/inference/flash-attention.mdx`
- Modify: `src/data/glossary.ts`（`HBM`、`SRAM`）、`src/content/topics/transformer/attention-basics.mdx`（一句，已审）、`src/content/topics/inference/prefill-decode.mdx`（`related` 和一句）、`tests/e2e/prefill-decode.spec.ts`（`#related` 的断言）、`README.md`（联动 key、现有的解法）

**Interfaces:**
- Consumes：Task 3 的 `FlashAttentionStepper`（`client:visible`）、它的联动 key `tile`、`rescale`、`skip`、`order`、`merge` 和读数 `b[data-v]`、类名（见 Task 3 的 Produces）；`solutions/transformer/attention_basics.py` 的 `causal_mask(T, S=None)`（右下角对齐）、`sdpa(q, k, v, mask=None)`；Task 2 的页面 `inference/prefill-decode`（`related: []`）。
- Produces：
  - `kv_block_count(i, T, S, block_q, block_k, causal)` → `int`；`flash_attention_forward(q, k, v, block_q, block_k, causal=False)` → `(out, lse)`（`out` 是 `(T, d_v)`，`lse` 是每行的 logsumexp，`(T,)`）；`merge_partials(outs, lses)` → `(out, lse)`（`outs` 是每段归一化好的输出，`lses` 是每段每行的 logsumexp）。
  - 页面 `inference/flash-attention`（标题「FlashAttention 1/2/3：分块、online softmax 与 split-KV」），题目 id：`flash-attn-io`（计算）、`flash-attn-online`（概念）、`flash-attn-versions`（概念）、`flash-attn-split-kv`（概念）、`flash-attn-compare`（对比）、`flash-attn-code`（手撕）。`related: [prefill-decode]`（Task 6 加 paged-attention）。
  - `@hl` 行：`skip`（`kv_block_count` 的返回）、`order`（外层循环 Q 块）、`tile`（算一块分数）、`rescale`（rescale 系数）、`merge`（合并的权重）。
  - 词表：`HBM`、`SRAM`，`topic` 都是 `flash-attention`。
  - prefill-decode 的 `related` 变成 `[flash-attention]`（Task 6 再加 paged-attention）。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/inference/test_flash_attention.py`：

```python
import numpy as np
import pytest

from attention_basics import causal_mask, sdpa
from flash_attention import flash_attention_forward, kv_block_count, merge_partials

# flash-attention 页图里的分数表（src/lib/flash-attention.ts 的 FA_S）：q 取这张表、k 取 √8 乘单位阵，q kᵀ / √8 就是这张表
FA_S = np.array([
    [0.5, 1.0, 0.0, 1.5, 0.5, 2.0, 1.0, 0.0],
    [1.5, 0.0, 1.0, 0.5, 0.0, 1.0, 2.5, 0.5],
    [0.0, 0.5, 2.0, 1.0, 1.5, 0.0, 0.5, 1.0],
    [1.0, 2.0, 0.5, 0.0, 1.0, 0.5, 0.0, 2.0],
    [2.0, 0.5, 1.0, 1.5, 0.0, 1.0, 0.5, 1.5],
    [0.5, 1.5, 0.0, 1.0, 2.0, 0.5, 1.0, 0.0],
    [1.0, 0.5, 0.5, 0.0, 2.5, 1.0, 1.5, 0.5],
    [0.0, 1.0, 2.0, 0.5, 1.0, 0.5, 3.0, 1.5],
])


def make(T, S, d=4, dv=3, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((T, d)), rng.standard_normal((S, d)), rng.standard_normal((S, dv))


def full_lse(q, k, mask=None):
    s = q @ k.T / np.sqrt(q.shape[1])
    if mask is not None:
        s = np.where(mask, s, -np.inf)
    m = s.max(axis=1)
    return m + np.log(np.exp(s - m[:, None]).sum(axis=1))


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("T, S, block_q, block_k", [(8, 8, 2, 2), (7, 7, 3, 2), (6, 6, 4, 1), (5, 9, 2, 4), (8, 8, 8, 8)])
def test_equals_sdpa_and_the_logsumexp_of_the_whole_row(T, S, block_q, block_k, causal):
    # 块长不整除长度、Q 块里有的行整块被遮住（block_k = 1）、query 比 key 少（chunked prefill，右下角对齐）、一块装下全部
    q, k, v = make(T, S)
    mask = causal_mask(T, S) if causal else None
    out, lse = flash_attention_forward(q, k, v, block_q, block_k, causal)
    assert out.shape == (T, 3)
    np.testing.assert_allclose(out, sdpa(q, k, v, mask), atol=1e-12)
    np.testing.assert_allclose(lse, full_lse(q, k, mask), atol=1e-12)


def test_causal_computes_10_of_16_block_pairs_like_the_figure():
    assert [kv_block_count(i, 8, 8, 2, 2, True) for i in range(4)] == [1, 2, 3, 4]
    assert [kv_block_count(i, 8, 8, 2, 2, False) for i in range(4)] == [4, 4, 4, 4]
    # 7 个 token、Q 块长 3、K/V 块长 2：2 + 3 + 4 = 9 对，和 src/lib/flash-attention.ts 的 pairCount 一样
    assert [kv_block_count(i, 7, 7, 3, 2, True) for i in range(3)] == [2, 3, 4]
    # 5 个 query 排在 9 个 key 的最后：第 0 个 query 已经看得见前 5 个 key
    assert [kv_block_count(i, 5, 9, 2, 4, True) for i in range(3)] == [2, 2, 3]


def test_causal_never_reads_the_skipped_blocks():
    # Q 块 0、1、2（前 6 行）用不到 K、V 块 3（第 6、7 个 key）：把它们放成 nan，这几行要是读了被跳过的块就会变成 nan
    q, k, v = make(8, 8)
    k_nan, v_nan = k.copy(), v.copy()
    k_nan[6:], v_nan[6:] = np.nan, np.nan
    out, lse = flash_attention_forward(q, k_nan, v_nan, 2, 2, causal=True)
    np.testing.assert_allclose(out[:6], sdpa(q, k, v, causal_mask(8))[:6], atol=1e-12)
    np.testing.assert_allclose(lse[:6], full_lse(q, k, causal_mask(8))[:6], atol=1e-12)


def test_the_figure_rows_and_its_split_kv():
    q, k = FA_S, np.sqrt(8) * np.eye(8)
    v = np.random.default_rng(1).standard_normal((8, 3))
    out, lse = flash_attention_forward(q, k, v, 2, 2)
    assert np.round(lse[6:], 4).tolist() == [3.3339, 3.7303]
    # decode：第 7 行当新 token，K、V 切成 4 段，每段 2 个 key
    parts = [flash_attention_forward(q[7:], k[2 * s:2 * s + 2], v[2 * s:2 * s + 2], 1, 2) for s in range(4)]
    assert np.round([lse_s[0] for _, lse_s in parts], 4).tolist() == [1.3133, 2.2014, 1.4741, 3.2014]
    merged, merged_lse = merge_partials([o for o, _ in parts], [lse_s for _, lse_s in parts])
    assert round(float(merged_lse[0]), 4) == 3.7303
    np.testing.assert_allclose(merged, out[7:], atol=1e-12)


@pytest.mark.parametrize("cuts", [[0, 3, 8, 13], [0, 13], [0, 1, 2, 13]])
def test_split_kv_merge_equals_the_whole_attention(cuts):
    # 段长不一样：合并要按每段的 logsumexp 加权，不能按段数或段长平均
    q, k, v = make(2, 13)
    parts = [flash_attention_forward(q, k[a:b], v[a:b], 2, 4) for a, b in zip(cuts, cuts[1:])]
    out, lse = merge_partials([o for o, _ in parts], [lse_s for _, lse_s in parts])
    np.testing.assert_allclose(out, sdpa(q, k, v), atol=1e-12)
    np.testing.assert_allclose(lse, full_lse(q, k), atol=1e-12)


def test_a_large_constant_offset_does_not_overflow():
    # q、k 各添一维常数 a：每个分数都加上 a² / √5 = 1000，exp(1000) 会溢出成 inf
    q, k, v = make(6, 6)
    a = np.sqrt(1000 * np.sqrt(5))
    q2, k2 = np.hstack([q, np.full((6, 1), a)]), np.hstack([k, np.full((6, 1), a)])
    out, lse = flash_attention_forward(q2, k2, v, 2, 2)
    np.testing.assert_allclose(out, sdpa(q2, k2, v), atol=1e-9)
    np.testing.assert_allclose(lse - 1000, full_lse(q2, k2) - 1000, atol=1e-9)
    parts = [flash_attention_forward(q2, k2[a_:a_ + 3], v[a_:a_ + 3], 2, 2) for a_ in (0, 3)]
    merged, merged_lse = merge_partials([o for o, _ in parts], [lse_s for _, lse_s in parts])
    np.testing.assert_allclose(merged, out, atol=1e-9)
    assert np.all(np.isfinite(merged_lse)) and np.all(merged_lse > 999)
```

测试为什么这样写：
- 和 `sdpa` 比的那条参数化了 5 组形状 × 带不带 causal：块长整除和不整除长度（7 个 token、块长 3 和 2）、K、V 的块长取 1、Q 的块长大于 K、V 的块长（4 和 1）、query 比 key 少（5 个 query、9 个 key，chunked prefill，mask 按右下角对齐）、块长等于整段（退化成一次算整行）。logsumexp 也要和整行算的一样：反向传播靠它重算 $P$。
- 「把 causal 时用不到的 K、V 放成 nan」那条：被跳过的块只要读了一个数，nan 就会传进前面的行；只靠和 `sdpa` 比抓不住「多读了却被 mask 掉」的实现。
- 分数整体加上 1000（多出来的一维把每个分数抬高 1000）：不先减最大值的 `exp` 会溢出。
- 第 6、7 行的 logsumexp 和 split-KV 每段的 logsumexp 用 Task 3 的同一张分数表 `FA_S`（q 取这张表、k 取 $\sqrt{8}$ 乘单位阵，$qk^\top / \sqrt{8}$ 就是这张表），和图里的读数一致；整段算的第 7 行和 4 段合并的结果也要一样。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/inference/test_flash_attention.py`
Expected：`1 error`，收集时 `ModuleNotFoundError: No module named 'flash_attention'`。

- [ ] **Step 3: 实现**

新建 `solutions/inference/flash_attention.py`：

```python
"""FlashAttention 的前向和 decode 的 split-KV 合并，单头，NumPy。
按 FlashAttention-2 的循环顺序：外层循环 Q 块、内层循环 K、V 块，每行记到目前为止的最大分数 m、exp(s − m) 的和 l
和还没除以 l 的输出 acc，不存 T × S 的分数矩阵；causal 时对角线以后的 K、V 块整块跳过。
merge_partials 把 K、V 切成几段各算一遍的结果按每段的 logsumexp 合并。分数表和 flash-attention 页的图一样时，logsumexp 也和图里一样。"""
import numpy as np


# @region:main
def kv_block_count(i, T, S, block_q, block_k, causal):
    # @step:1 Q 块 i 要算几个 K、V 块：causal 时只算到这个 Q 块最后一行看得见的最后一个 key 所在的块
    n_kv = -(-S // block_k)
    if not causal:
        return n_kv
    # 和 causal_mask(T, S) 一样按右下角对齐：第 r 个 query 在整段里的位置是 r + S − T
    last = (i + 1) * block_q - 1 + (S - T)
    return min(last // block_k + 1, n_kv)  # @hl:skip


def flash_attention_forward(q, k, v, block_q, block_k, causal=False):
    # @step:2 外层循环 Q 块：q 是 (T, d)，k、v 是 (S, d) 和 (S, d_v)；这个 Q 块的 m、l、acc 一直留在片上
    T, d = q.shape
    S = len(k)
    out = np.empty((T, v.shape[1]))
    lse = np.empty(T)
    for i in range(-(-T // block_q)):  # @hl:order
        rows = np.arange(i * block_q, min((i + 1) * block_q, T))
        m = np.full(len(rows), -np.inf)
        l = np.zeros(len(rows))
        acc = np.zeros((len(rows), v.shape[1]))
        for j in range(kv_block_count(i, T, S, block_q, block_k, causal)):
            # @step:3 内层循环 K、V 块：只算这一块的分数，用完就丢
            cols = np.arange(j * block_k, min((j + 1) * block_k, S))
            s = q[rows] @ k[cols].T / np.sqrt(d)  # @hl:tile
            if causal:
                s = np.where(cols[None, :] <= rows[:, None] + (S - T), s, -np.inf)
            # @step:4 m 变大时，旧的 l 和 acc 先乘上 exp(m_旧 − m_新)，再加上这一块
            # ⚠️ m 从 −∞ 开始，要和这一块的最大值取大者：第 0 块里每行都看得见 key 0，读完它 m 就是有限的数；之后某一块整行被遮住时这一行的 s.max 是 −∞，m 不变，p 是 0
            m_new = np.maximum(m, s.max(axis=1))
            scale = np.exp(m - m_new)  # @hl:rescale
            p = np.exp(s - m_new[:, None])
            l = scale * l + p.sum(axis=1)
            acc = scale[:, None] * acc + p @ v[cols]
            m = m_new
        # @step:5 读完所有 K、V 块才除一次 l，写回输出和每行的 logsumexp = m + log l
        out[rows] = acc / l[:, None]
        lse[rows] = m + np.log(l)
    return out, lse


def merge_partials(outs, lses):
    # @step:6 split-KV：每段归一化好的输出按 exp(lse_段 − lse) 加权相加，lse 是各段 logsumexp 的 logsumexp
    lses = np.stack(lses)
    m = lses.max(axis=0)
    lse = m + np.log(np.exp(lses - m).sum(axis=0))
    # 💡 段和段之间只传输出和每行一个 logsumexp，不传分数；每段的权重按行加起来是 1
    w = np.exp(lses - lse)  # @hl:merge
    return np.einsum("st,std->td", w, np.stack(outs)), lse
# @endregion
```

`kv_block_count` 和 `causal_mask(T, S)` 一样按右下角对齐：第 $r$ 个 query 在整段里的位置是 $r + S - T$。`m` 从 $-\infty$ 开始，和这一块的最大值取大者；第 0 块里每一行都看得见 key 0（$S \ge T$ 时），读完第 0 块 `m` 就是有限的数，之后某一块整行被遮住时 `s.max` 是 $-\infty$，`m` 不变、`p` 是 0。区域里 6 个 `@step`、1 个 ⚠️、1 个 💡、5 个 `@hl`，E2E 逐个数。

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm run test:py -- solutions/inference/test_flash_attention.py`
Expected：`17 passed`。

Run: `npm run test:py`
Expected：`434 passed`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

先执行 `find solutions -name __pycache__ -prune -exec rm -rf {} +`。改之前 `cp solutions/inference/flash_attention.py .superpowers/sdd/8a-logs/flash_attention.py.bak`。每次只做一处改动（原文在文件里恰好出现一次），跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/inference/test_flash_attention.py -o addopts=`，看完 `cp .superpowers/sdd/8a-logs/flash_attention.py.bak solutions/inference/flash_attention.py` 改回去：
1. causal 也算全部 K、V 块：把 `    return min(last // block_k + 1, n_kv)  # @hl:skip` 改成 `    return n_kv  # @hl:skip`。Expected：`2 failed, 15 passed`（`test_causal_computes_10_of_16_block_pairs_like_the_figure`、`test_causal_never_reads_the_skipped_blocks`；多算的块全被 mask 掉，只和 `sdpa` 比抓不住）。
2. causal 少算和对角线相交的块：把 `    return min(last // block_k + 1, n_kv)  # @hl:skip` 改成 `    return min(last // block_k, n_kv)  # @hl:skip`。Expected：`7 failed, 10 passed`（上面两条，加上 5 组带 causal 的 `test_equals_sdpa_and_the_logsumexp_of_the_whole_row`）。
3. 块数不按右下角对齐：把 `    last = (i + 1) * block_q - 1 + (S - T)` 改成 `    last = (i + 1) * block_q - 1`。Expected：`2 failed, 15 passed`（`test_causal_computes_10_of_16_block_pairs_like_the_figure` 里 5 个 query、9 个 key 的那组块数，和 `test_equals_sdpa_and_the_logsumexp_of_the_whole_row[5-9-2-4-True]`）。
4. 不 rescale：把 `            scale = np.exp(m - m_new)  # @hl:rescale` 改成 `            scale = np.ones_like(m)  # @hl:rescale`。Expected：`14 failed, 3 passed`。
5. 只用这一块的最大值：把 `            m_new = np.maximum(m, s.max(axis=1))` 改成 `            m_new = s.max(axis=1)`。Expected：`2 failed, 15 passed`（`test_equals_sdpa_and_the_logsumexp_of_the_whole_row[6-6-4-1-True]`、`[7-7-3-2-True]`：Q 块比 K、V 块长时，有的块里某一行整行被遮住，得到 nan；换一个参考值数学上本来也对，所以别的形状抓不住，这正是 ⚠️ 那一行说的情形）。
6. 输出不 rescale：把 `            acc = scale[:, None] * acc + p @ v[cols]` 改成 `            acc = acc + p @ v[cols]`。Expected：`14 failed, 3 passed`。
7. logsumexp 忘了加回 m：把 `        lse[rows] = m + np.log(l)` 改成 `        lse[rows] = np.log(l)`。Expected：`16 failed, 1 passed`。
8. split-KV 各段平均：把 `    w = np.exp(lses - lse)  # @hl:merge` 改成 `    w = np.full_like(lses, 1 / len(lses))  # @hl:merge`。Expected：`4 failed, 13 passed`（`test_split_kv_merge_equals_the_whole_attention[cuts0]`、`[cuts2]`、`test_the_figure_rows_and_its_split_kv`、`test_a_large_constant_offset_does_not_overflow`；只有一段的 `[cuts1]` 抓不住）。
9. 合并时不先减最大值：把 `    lse = m + np.log(np.exp(lses - m).sum(axis=0))` 改成 `    lse = np.log(np.exp(lses).sum(axis=0))`。Expected：`1 failed, 16 passed`（`test_a_large_constant_offset_does_not_overflow`）。
10. 取指数前不减最大值：把 `            p = np.exp(s - m_new[:, None])` 改成 `            p = np.exp(s)`。Expected：`16 failed, 1 passed`。
11. mask 不按右下角对齐：把 `                s = np.where(cols[None, :] <= rows[:, None] + (S - T), s, -np.inf)` 改成 `                s = np.where(cols[None, :] <= rows[:, None], s, -np.inf)`。Expected：`1 failed, 16 passed`（`test_equals_sdpa_and_the_logsumexp_of_the_whole_row[5-9-2-4-True]`）。
12. 忘了除以 l：把 `        out[rows] = acc / l[:, None]` 改成 `        out[rows] = acc`。Expected：`16 failed, 1 passed`。
13. 分数忘了除以 √d：把 `            s = q[rows] @ k[cols].T / np.sqrt(d)  # @hl:tile` 改成 `            s = q[rows] @ k[cols].T  # @hl:tile`。Expected：`16 failed, 1 passed`。

第 2、4、7、8、9 条和 Task 3 的 TS 一侧第 2、4、5、6、9 条是同一个错误，两边都抓得住。

恢复后 `cmp .superpowers/sdd/8a-logs/flash_attention.py.bak solutions/inference/flash_attention.py` 没有输出，再跑一次，`17 passed`。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/flash-attention.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'inference/flash-attention/';
const TITLE = '「FlashAttention 1/2/3：分块、online softmax 与 split-KV」那一页';
const FIG = 'figure.viz-stepper';
const CODE = 'figure.ac';

/** 按按钮：触屏上点按（照 diffusion-lm.spec.ts：click 会把鼠标移过去，可能正好停在带 data-hl 的元素上） */
async function press(button: Locator, mobile: boolean) {
  if (mobile) await button.tap();
  else await button.click();
}

/** 从第 1 步往后走 n 步 */
async function stepTo(page: Page, n: number, mobile = false) {
  const fig = await hydrate(page, FIG);
  const next = fig.getByRole('button', { name: '下一步 →' });
  for (let i = 0; i < n; i++) await press(next, mobile);
  await expect(fig.locator('.viz-stepper__count')).toHaveText(`${n + 1} / 6`);
  return fig;
}

const readouts = async (fig: Locator, want: Record<string, string>) => {
  for (const [key, text] of Object.entries(want)) await expect(fig.locator(`[data-v="${key}"]`), key).toHaveText(text);
};

/**
 * 按实际渲染的字宽量（viewBox 宽 300）：格子里的字每边至少留 1.5；Q 块的标签右对齐在 x = 50，左边留 3；
 * 块上面的编号、「段 j」、每段的 logsumexp 和「跳过」放得进一个块（宽 46）；小图的格子宽 20；
 * 小图左边的「Q 块 ↓」右对齐在 x = 42，左边留 3；小图的标题和上下两行说明居中，不超过半块板子。
 */
async function expectLabelsFit(fig: Locator) {
  const m = await fig.evaluate((root) => {
    const len = (t: Element) => (t as SVGTextContentElement).getComputedTextLength();
    const all = (sel: string, room: (t: Element) => number) => [...root.querySelectorAll(sel)].map((t) => ({ label: t.textContent, len: len(t), room: room(t) }));
    return [
      ...all('.fax__cell text', () => 22 - 3),
      ...all('.fax__label', () => 50 - 3),
      ...all('.fax__head', (t) => (!t.closest('.fax__mini') ? 46 - 3 : t.textContent === 'Q 块 ↓' ? 42 - 3 : 150 - 3)),
      ...all('.fax__skip text', () => 46 - 3),
      ...all('.fax__lse', () => 46 - 3),
      ...all('.fax__mc text', () => 20 - 3),
      ...all('.fax__title', () => 150 - 3),
      ...all('.fax__boxtext', () => 132 - 6),
    ];
  });
  expect(m.length).toBeGreaterThan(0);
  for (const x of m) expect(x.len, `"${x.label}" fits`).toBeLessThanOrEqual(x.room);
}

test('the stepper goes from the standard HBM traffic to split-KV with exact counts', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  const next = fig.getByRole('button', { name: '下一步 →' });

  await expect(fig.locator('.viz-stepper__count')).toHaveText('1 / 6');
  await expect(fig.locator('.fax__cell--hbm')).toHaveCount(64);
  await readouts(fig, { hbm: '320', sp: '256', qkvo: '64' });

  await next.click();
  await expect(fig.locator('.fax__cell--tile')).toHaveCount(4);
  await expect(fig.locator('.fax__cell--tile text')).toHaveText(['1.0', '0.5', '0.0', '1.0']);
  await readouts(fig, { m6: '1.0', l6: '1.607', m7: '1.0', l7: '1.368', hbm: '168', kv: '128' });

  await next.click();
  await expect(fig.locator('.fax__cell--max text')).toHaveText(['2.5', '2.0', '3.0']);
  await readouts(fig, { m6: '1.0 → 1.0 → 2.5 → 2.5', m7: '1.0 → 2.0 → 2.0 → 3.0', rescales: '3', f6: '0.223', f7: '0.368、0.368', lse6: '3.334', lse7: '3.730' });

  await next.click();
  await expect(fig.locator('.fax__skip')).toHaveCount(6);
  await expect(fig.locator('.fax__cell--mask')).toHaveCount(4);
  await readouts(fig, { blocks: '10 / 16', skip: '6', masked: '4', hbm: '120' });

  await next.click();
  await expect(fig.locator('.fax__mini--fa1 .fax__mc text')).toHaveText(['1', '5', '9', '13', '2', '6', '10', '14', '3', '7', '11', '15', '4', '8', '12', '16']);
  await expect(fig.locator('.fax__mini--fa2 .fax__mc text')).toHaveText(Array.from({ length: 16 }, (_, i) => String(i + 1)));
  await readouts(fig, { o1: '16', o2: '4', par: '4' });

  await next.click();
  await expect(fig.locator('.fax__cell')).toHaveCount(8);
  await expect(fig.locator('.fax__lse')).toHaveText(['1.313', '2.201', '1.474', '3.201']);
  await readouts(fig, { parts: '1.313、2.201、1.474、3.201', weights: '0.089、0.217、0.105、0.589', lse: '3.730', full: '3.730' });
  await expect(next).toHaveAttribute('aria-disabled', 'true');
  expect(errors).toEqual([]);
});

test('each linked line of the code lights its part of the figure and its readout', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  const code = page.locator(CODE);
  const light = async (key: string, text: string) => {
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(text);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
  };
  for (const [step, key, text, n] of [
    // SRAM 里的 4 格 + 第一行读数 + 代码一行
    [1, 'tile', 's = q[rows] @ k[cols].T / np.sqrt(d)', 6],
    // 让 m 变大的 3 格 + rescale 那一行 + 代码一行
    [2, 'rescale', 'scale = np.exp(m - m_new)', 5],
    // 跳过的 6 块 + 第一行读数 + 代码一行
    [3, 'skip', 'return min(last // block_k + 1, n_kv)', 8],
    // FlashAttention-2 的小图 + 那一行读数 + 代码一行
    [4, 'order', 'for i in range(-(-T // block_q)):', 3],
    // 分段和合并框（一个 g）+ 权重那一行 + 代码一行
    [5, 'merge', 'w = np.exp(lses - lse)', 3],
  ] as const) {
    await page.goto(URL);
    await stepTo(page, step, mobile);
    await light(key, text);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
  // 第 1 步没有 SRAM 里的块：只亮代码那一行
  await page.goto(URL);
  await stepTo(page, 0, mobile);
  await light('tile', 's = q[rows] @ k[cols].T / np.sqrt(d)');
  await expect(page.locator('[data-hl-on]')).toHaveCount(1);
});

test('pointing at a skipped block lights all six, their readout and the line that decides how many blocks to compute', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const fig = await stepTo(page, 3, mobile);
  await point(fig.locator('.fax__skip').first(), mobile);
  await expect(fig.locator('.fax__skip[data-hl-on]')).toHaveCount(6);
  await expect(fig.locator('.fax__row[data-hl="skip"][data-hl-on] [data-v="blocks"]')).toHaveText('10 / 16');
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('return min(last // block_k + 1, n_kv)');
  await expect(page.locator('[data-hl-on]')).toHaveCount(8);
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/inference/flash_attention.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def kv_block_count(i, T, S, block_q, block_k, causal):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 6 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(5);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  for (const title of ['SDPA 与 causal mask', 'Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT']) {
    await expect(page.locator('.article'), title).toContainText(`「${title}」那一页`);
  }
});

test('the tile in SRAM keeps the accent fill, its scores the on-accent colour, and the S and P in HBM the warning stroke in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  let fig = await hydrate(page, FIG);
  const accent = await tokenColor(page, '--accent');
  expect(await fig.locator('.fax__cell--hbm rect').first().evaluate((el) => getComputedStyle(el).stroke)).toBe(await tokenColor(page, '--warn-text'));
  expect(await fig.locator('[data-v="hbm"]').evaluate((el) => getComputedStyle(el).color)).toBe(accent);
  fig = await stepTo(page, 1);
  expect(await fig.locator('.fax__cell--tile rect').first().evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await fig.locator('.fax__cell--tile text').first().evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--on-accent'));
  await fig.getByRole('button', { name: '下一步 →' }).click();
  await fig.getByRole('button', { name: '下一步 →' }).click();
  // 跳过的块有填充色（不是 none），指针落得上去
  expect(await fig.locator('.fax__skip rect').first().evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--surface'));
});

test('the figure fits, and every label fits its cell, its column or its block at every step', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  await expectFiguresFit(page);
  const fig = await hydrate(page, FIG);
  const next = fig.getByRole('button', { name: '下一步 →' });
  for (let i = 0; i < 6; i++) {
    await expect(fig.locator('.viz-stepper__count')).toHaveText(`${i + 1} / 6`);
    await expectLabelsFit(fig);
    if (i < 5) await press(next, mobile);
  }
  await expectFiguresFit(page);
});

test('the glossary sends HBM and SRAM here; attention-basics and prefill-decode point here, and the two pages link each other', async ({ page }) => {
  await page.goto(URL);
  for (const id of ['#gl-hbm', '#gl-sram']) {
    await expect(page.locator(id), id).toHaveCount(1);
    await expect(page.locator(`${id} .gl-pop__link`), id).toHaveCount(0); // 当前页就是详解
  }
  await expect(page.locator('#related a')).toHaveCount(1);
  await expect(page.locator('#related a')).toHaveAttribute('href', /inference\/prefill-decode\/$/);
  for (const other of ['transformer/attention-basics', 'inference/prefill-decode']) {
    await page.goto(`${other}/`);
    await expect(page.locator('.article'), other).toContainText(TITLE);
  }
  await expect(page.locator('#related a[href$="inference/flash-attention/"]')).toHaveCount(1);
});

test('the inference module lists flash-attention second, with code', async ({ page }) => {
  await page.goto('inference/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 2)).toEqual(['prefill-decode', 'flash-attention']);
  await expect(page.locator('article[data-topic="flash-attention"]')).toContainText('6 道面试题 · 含手撕');
});
```

读数断言写全每一步的数（照 7c 的「双份读数」：同一个数在图上和读数里各断言一次）；联动高亮断言每个 key 亮几个元素（图元、读数的行和代码行加起来）；`expectLabelsFit` 按每类标签的实际空间量 `getComputedTextLength()`（D43）；跳过的块用 `point` 指上去也要联动，说明它不是 `fill: none`（D48）。

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/flash-attention.spec.ts`
Expected：`63 page(s) built`；`16 failed`（页面还不存在）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 8: 写页面**

新建 `src/content/topics/inference/flash-attention.mdx`：

````mdx
---
title: FlashAttention 1/2/3：分块、online softmax 与 split-KV
module: inference
order: 2
summary: 'FlashAttention 把 Q、K、V 切成块，一次只把几块读进 GPU 片上的 SRAM 算，用 online softmax 一边读一边更新每行的最大值、指数和与输出，S、P 这两个 N × N 的矩阵不写进 HBM，结果和标准 attention 精确相等，浮点运算并没有变少。FlashAttention-2 把外层循环换成 Q 块，循环里不再除以指数和，只存 logsumexp，并按序列长度并行；causal 时对角线以上的块整块跳过。FlashAttention-3 在 H100 上让数据搬运、矩阵乘和 softmax 异步重叠，并支持 FP8。decode 时一个请求一步只有 1 个 query，Flash-Decoding 把 K、V 切成几段并行算，再按每段的 logsumexp 合并'
keyPoints:
  - 'HBM 读写：标准实现把 $S = QK^\top / \sqrt{d}$ 和 $P = \operatorname{softmax}(S)$ 各写进 GPU 显存（HBM）一遍、读出来一遍，$N$ 个 token 时是 $4N^2$ 个数；FlashAttention（2205.14135）分块算，S、P 不出片上的 SRAM。论文的定理 2：SRAM 能放 $M$ 个数、$d \le M \le Nd$ 时，标准实现要 $\Theta(Nd + N^2)$ 次 HBM 访问，FlashAttention 是 $\Theta(N^2 d^2 / M)$。省的是显存和显存读写，浮点运算不少：反向要重算 S、P，还略多一些'
  - 'online softmax：每行记到目前为止的最大分数 $m$ 和 $e^{s - m}$ 的和 $\ell$；读到新的一块、$m$ 变大时，旧的 $\ell$ 和输出先乘上 $e^{m_\text{旧} - m_\text{新}}$，再加上这一块。读完所有块，输出除以 $\ell$，和一次算整行数学上相等；每行存下 logsumexp $m + \log \ell$，反向传播靠它按块重算 $P$'
  - 'FlashAttention-2（2307.08691）：外层循环换成 Q 块，一个 Q 块的输出和统计量一直留在片上，最后写一次；循环里不再每步除以 $\ell$，只存 logsumexp；除了 batch 和 head，按序列长度并行；causal 时对角线以上的块整块跳过。论文在 A100 上测到前向最高达到理论算力的 73%，FlashAttention 是 30% 到 50%'
  - 'FlashAttention-3（2407.08608）针对 H100：一部分 warp 专门搬数据，和做矩阵乘的 warp 异步重叠；两组 warp 交替做 softmax 和矩阵乘；支持 FP8（Q、K、V 按块量化，Q、K 先乘一个随机正交矩阵压平离群值）。论文说 FP16 前向比 FlashAttention-2 快 1.5 到 2.0 倍，最高 740 TFLOPs/s（理论算力的 75%），FP8 接近 1.2 PFLOPs/s'
  - 'decode 的 split-KV：decode 时每个请求一步只有 1 个 query，按 query 的块并行占不满 GPU。Flash-Decoding（2023 年的博客）把 K、V 沿序列切成几段并行算，每段多写每行一个 logsumexp，最后按 $e^{\mathrm{lse}_s - \mathrm{lse}}$ 加权合并；FlashInfer（2501.01005）把（输出，logsumexp）这一对叫作 attention state，合并满足结合律和交换律'
stats:
  - { value: "4N²", label: "标准 attention 进出 HBM 的中间结果：S、P 两个 N × N 矩阵各写一遍、读一遍；FlashAttention 一个也不写" }
  - { value: "73%", label: "FlashAttention-2（2307.08691）在 A100 上前向最高达到的理论算力比例；FlashAttention 是 30% 到 50%" }
  - { value: "740 TFLOPs/s", label: "FlashAttention-3（2407.08608）在 H100 上 FP16 前向的最高速度，理论算力的 75%" }
questions:
  - id: flash-attn-io
    type: 计算
    q: 一个 head、序列长 $N = 8192$、head 维度 $d = 64$，标准 attention 的前向要读写 HBM 多少个数？按 FlashAttention-2 的循环顺序、Q 的块长 $B_r = 128$ 时呢？FlashAttention 的浮点运算并不少，为什么快？
    a: |
      **标准实现。** $S$、$P$ 都是 $N \times N$，写 $S$、读 $S$、写 $P$、读 $P$ 一共 $4N^2 = 268{,}435{,}456$ 个数；读 $Q$、$K$、$V$ 和写 $O$ 一共 $4Nd = 2{,}097{,}152$ 个。合计约 $2.71 \times 10^8$ 个数，BF16 约 516 MiB，这只是一个 head、一层的前向。

      **FlashAttention-2 的顺序。** 读一遍 $Q$（$Nd$）；每个 Q 块各读一遍 $K$、$V$，一共 $N / B_r = 64$ 遍，$2Nd \times 64 = 67{,}108{,}864$ 个；写 $O$（$Nd$）和每行一个 logsumexp（$N$）。合计 $68{,}165{,}632$ 个，约是标准实现的四分之一。两者都随 $N^2$ 增长：标准实现是 $4N^2$，分块约是 $2N^2 d / B_r$，比值约 $d / (2B_r) = 1/4$，不随 $N$ 变。块越大，K、V 重复读的遍数越少；块的大小受 SRAM 限制，FlashAttention-2 的论文里块常取 64 或 128。

      **理论上。** 2205.14135 的定理 2：SRAM 能放 $M$ 个数、$d \le M \le Nd$ 时，标准实现要 $\Theta(Nd + N^2)$ 次 HBM 访问，FlashAttention 是 $\Theta(N^2 d^2 / M)$。论文说典型的 $d$（64 到 128）和 $M$（约 100KB）下，$d^2$ 比 $M$ 小很多倍。命题 3 的下界只是说，没有哪个精确算法能对 $[d, Nd]$ 里所有的 $M$ 都做到 $o(N^2 d^2 / M)$，不是说对每个 SRAM 大小都最优。

      **为什么快。** softmax、mask、dropout 这些逐元素的运算几乎不怎么算，标准实现的时间主要花在把 $S$、$P$ 搬进搬出 HBM 上。FlashAttention 把矩阵乘、softmax、mask 融合进一个 kernel，中间结果留在片上。2205.14135 §2.1 举的 A100：HBM 40 到 80 GB、带宽 1.5 到 2.0 TB/s；108 个流式多处理器各有 192 KB 的片上 SRAM，带宽估计约 19 TB/s。论文图 2 里的小表（`GPT-2` medium，序列 1024、head 维度 64、16 个 head、batch 64，A100，前向加反向）：FlashAttention 的浮点运算是 75.2 GFLOPs，比标准实现的 66.6 GFLOPs 还多（反向要重算），HBM 读写却从 40.3 GB 降到 4.4 GB，耗时从 41.7 ms 降到 7.3 ms。

      **追问：矩阵乘换成更低的精度以后，瓶颈在哪？** 2026 年的 2609.33135（MpFA）摘要说，在 Blackwell 的 `FP4` Tensor Core 上，整个 attention 都用 `FP4` 往往换不来端到端的加速，原因在矩阵乘以外：softmax 之后的在线量化、tensor memory 和共享内存之间的数据搬运、softmax 那一段的资源争用。它的做法是 $QK^\top$ 用 `NVFP4`、$PV$ 用 FP8（摘要写作 `QK4PV8`），再加一个实现成额外一次 Tensor Core 矩阵乘的秩一平滑补偿来找回精度。摘要（v2）说在一张 Nvidia `SM100` GPU 上（v1 写的是 B200）、16K 到 128K 的上下文、`Llama-3.1-8B` 和 `Qwen3-14B` 上，端到端的输出吞吐是 BF16 FlashAttention-4 的 2.81 倍，没写这是平均还是最高，也没写 batch；在 5 组基准、两个模型上，补偿找回了 62.5% 的精度损失，kernel 多花约 2.0% 的时间。
  - id: flash-attn-online
    type: 概念
    q: online softmax 怎样做到分块算、结果仍和整行 softmax 精确相等？为什么数值上稳定？反向传播存什么、怎么算？
    a: |
      **两块的情形。** 一行分数切成两块 $x^{(1)}$、$x^{(2)}$，各自的最大值是 $m_1$、$m_2$，指数和是 $\ell_1 = \sum e^{x^{(1)} - m_1}$、$\ell_2 = \sum e^{x^{(2)} - m_2}$。整行的最大值 $m = \max(m_1, m_2)$，指数和

      $$
      \ell = e^{m_1 - m}\,\ell_1 + e^{m_2 - m}\,\ell_2
      $$

      这是恒等式：$e^{x - m} = e^{m_1 - m}\,e^{x - m_1}$。输出也一样：记没除以指数和的输出 $\tilde o_k = \sum e^{x^{(k)} - m_k} v$，整行的 $\tilde o = e^{m_1 - m}\tilde o_1 + e^{m_2 - m}\tilde o_2$，最后 $o = \tilde o / \ell$。块再多也是这样一块一块往前推：每读一块，$m$ 变大就把旧的 $\ell$ 和 $\tilde o$ 乘上 $e^{m_\text{旧} - m_\text{新}}$，再加上这一块。所以分块的结果和一次算整行在数学上相等，差别只来自浮点舍入的顺序。

      **数值稳定。** 每次取指数的都是 $x - m \le 0$，$e^{x - m} \le 1$，不会溢出；乘上的系数 $e^{m_\text{旧} - m_\text{新}}$ 也不超过 1。$m$ 从 $-\infty$ 开始，读第一块时系数是 0。整行的分数都加上一个很大的常数（比如 1000），输出不变，也不会溢出，logsumexp 跟着加上同一个数。

      **反向传播。** 不存 $N \times N$ 的 $P$。FlashAttention（2205.14135）存输出 $O$ 和每行的 $m$、$\ell$（用 dropout 时再存随机数发生器的状态），反向时按块从 $Q$、$K$、$V$ 重算 $S$ 和 $P$；FlashAttention-2（2307.08691）只存每行一个 logsumexp $L = m + \log \ell$，重算时 $P = e^{S - L}$。softmax 的梯度要用每行的 $D_i = \sum_j P_{ij}\,dP_{ij}$，2205.14135 把它改写成 $D_i = do_i^\top o_i$，只要两个长 $d$ 的向量做内积，不用在一整行上求和。重算多了浮点运算，HBM 读写却少了：论文的定理 5 给出反向的 HBM 访问也是 $\Theta(N^2 d^2 / M)$。

      **追问：参考值一定要是最大值吗？** 数学上取任何常数都行，取最大值是为了不溢出。FlashDecoding++（2311.01282）给每个模型事先定一个统一的参考值 $\phi$，来自离线统计（`Llama2-7B` 超过 99.99% 的 softmax 输入落在 $-16.8$ 到 $6.5$ 之间），各段之间就不用同步最大值、互相 rescale；有分数超出预设的范围时，这一行改用普通的同步做法重算；`OPT-6.7B` 的范围太大，不用这个技巧。FlashAttention-4（2603.05451）只在最大值涨得超过阈值 $\tau$ 时才 rescale（论文取 $\tau = \log_2 256 = 8$，指数以 2 为底，相当于 256 倍），记下累计的缩放，最后照样得到正确的分母。
  - id: flash-attn-versions
    type: 概念
    q: FlashAttention、FlashAttention-2、FlashAttention-3、FlashAttention-4 各改了什么？各自针对什么硬件、和谁比快了多少？
    a: |
      **FlashAttention（2205.14135，2022）。** 分块、online softmax、反向重算，矩阵乘、softmax、mask、dropout 融合进一个 CUDA kernel；外层循环 K、V 块，内层循环 Q 块，每算一对块就把这个 Q 块的 $O$、$\ell$、$m$ 写回 HBM。论文报告的端到端训练速度：`BERT-large`（序列 512）比 MLPerf 1.1 的训练速度纪录快 15%（纪录是 Nvidia 提交的成绩；论文在 8 张 A100 上训练）；`GPT-2`（序列 1K，8 张 A100）比 HuggingFace 的实现快 3 倍（表 2 里 small 是 3.5 倍、medium 是 3.0 倍），比 `Megatron-LM` 快 1.7 倍（第 4 节开头的列表里写的是 1.8 倍）；long-range arena（序列 1K 到 4K）比标准 attention 快 2.4 倍，这是 5 个任务的几何平均，没写 GPU。

      **FlashAttention-2（2307.08691，2023）。** 论文说 FlashAttention 在 A100 上前向只到理论算力的 30% 到 50%，反向 25% 到 35%，原因是线程块和 warp 之间的分工不好。三处改动：

      - **矩阵乘以外的运算能省就省。** A100 的 FP16/BF16 矩阵乘是 312 TFLOPs/s，FP32 的非矩阵乘运算只有 19.5 TFLOPs/s，论文说每个非矩阵乘的浮点运算贵 16 倍。所以循环里不再每步除以 $\ell$，读完才除一次；反向只存 logsumexp。
      - **外层循环换成 Q 块。** 不同的 Q 块交给不同的线程块，除了 batch 和 head，序列长度这一维也能并行，序列长、batch 或 head 数少时更能用满 GPU。论文说这个循环顺序和按序列长度并行最早是 Phil Tillet 在 Triton 实现里提出的。
      - **线程块里 warp 的分工。** FlashAttention 把 K、V 分给 4 个 warp（论文叫「split-K」），各 warp 的中间结果要写进共享内存、同步、再加起来；FlashAttention-2 改成把 Q 分给各个 warp，warp 之间不用通信。

      causal 时对角线以上的块整块跳过，论文说比不带 causal mask 快约 1.7 到 1.8 倍，没写这个数的测试设置。在 A100（80GB）上，前向最高到理论算力的 73%、反向最高 63%，论文说约是 FlashAttention 的 2 倍；端到端训练 `GPT3-2.7B`（8K 上下文，8 张 A100）时每张卡 225 TFLOPs/s，是 72% 的 MFU（模型 FLOPs 利用率），算 FLOPs 时 causal 的 attention 没有减半。

      **FlashAttention-3（2407.08608，2024）。** 论文说 FlashAttention-2 在 H100 上只到 35% 的利用率。H100 上矩阵乘（FP16 989 TFLOPs/s）和指数这类特殊函数（3.9 TFLOPs/s）差得更远：head 维度 128 的 FP16 前向里，矩阵乘的浮点运算是指数的 512 倍，指数的吞吐却低 256 倍，指数能占到矩阵乘一半的时间。办法有三个：

      - **warp specialization。** 一部分 warp 专门用 `TMA` 搬数据，其余的做矩阵乘，两者异步重叠。
      - **softmax 和矩阵乘错开。** 两组 warp 交替（pingpong），一组做 softmax 时另一组做矩阵乘；论文举的例子是 head 维度 128、序列 8192 的 FP16 前向，从 570 升到 620 到 640 TFLOPs/s。同一组 warp 里也跨迭代把 softmax 和矩阵乘错开。
      - **FP8。** Q、K、V 按块各自量化，Q、K 先乘一个随机正交矩阵（随机 ±1 的对角阵乘 Hadamard 矩阵），把离群值摊平。

      论文说在 H100 上 FP16 前向比 FlashAttention-2 快 1.5 到 2.0 倍（反向 1.5 到 1.75 倍），最高 740 TFLOPs/s（75%）；FP8 接近 1.2 PFLOPs/s。在注入了离群值的合成输入上，FP8 的误差比按整个张量缩放的 FP8 标准实现小 2.6 倍；表 3 里去掉按块量化误差几乎不变，去掉正交变换就回到基线的误差。

      **FlashAttention-4（2603.05451，2026）。** 针对 Blackwell（B200）。论文说 B200 的 Tensor Core 吞吐翻了一倍（FP16/BF16 是 2.25 对 H100 的 1 PFLOPs/s），指数单元和共享内存带宽没变，瓶颈变成共享内存的读写和指数。办法：更大的块、完全异步的矩阵乘流水线；每行一部分指数（10% 到 25%）用 `FMA` 单元上的多项式模拟，和硬件的指数单元同时算；只在最大值涨得足够多时才 rescale；反向用 tensor memory 和 `2-CTA` 的矩阵乘模式，降低共享内存的读写，全局原子加的次数减半。论文正文说在 B200、BF16 上比 cuDNN 9.13 最多快 1.3 倍、比 Triton 最多快 2.7 倍，最高 1613 TFLOPs/s（71%），附录 A.1 的测试环境却写的是 `B100 180GB SXM6`；图 4 的说明也写了，较新版本的 cuDNN 吸收了这些技术以后，速度和 FlashAttention-4 差不多。

      **追问：FP8 attention 里 P 转成 FP8 会出什么问题？** 2026 年的 2606.06521（单作者）只看一件事：softmax 得到的 $P$ 在乘 $V$ 之前转成 FP8（`E4M3`，3 位尾数）。摘要说有 attention sink 时，按正向顺序遍历 K、V 块，会让一部分非 sink 的概率下溢成 0（论文叫 P-collapse）；倒着遍历就没有这个问题，倒着遍历再配上静态缩放系数 256 时保证不下溢。256 是同时满足三个条件的静态缩放：2 的整数次幂，按位精确；`E4M3` 上最坏的量化步长最小；在 2 的整数次幂里正规数的覆盖范围最大（不是 2 的幂的 448 覆盖还略大一点）。摘要说这两种做法 FlashAttention-3 和 FlashAttention-4 出于工程考虑已经在用，论文给的是为什么好的定量解释和一个预测精度损失的阈值；只隔离 $P$ 的转换的实验里（Q、K、V 用 FP32），中等强度的 sink 下均方误差小 3 到 10 倍。
  - id: flash-attn-split-kv
    type: 概念
    q: decode 时 FlashAttention 为什么用不满 GPU？split-KV（Flash-Decoding）怎么做？各段的结果怎么合并，为什么这样合并是对的？
    a: |
      **为什么用不满。** decode 时每个请求一步只有 1 个 query（prefill 和 decode 各自的瓶颈见「Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT」那一页）。Flash-Decoding 的博客（Dao 等，2023 年 10 月）指出，FlashAttention 按 batch 和 query 长度这两维并行，query 长度是 1 时，batch 比 GPU 上流式多处理器的个数（A100 是 108 个）还少，就只用得上 GPU 的一小部分；上下文越长，显存装得下的 batch 越小，这个问题越明显。不用 FlashAttention、改用普通的矩阵乘也能占满 GPU，但要启动很多个 kernel，中间结果写进写出显存。

      **split-KV。** 博客把做法分成三步：

      1. 把 K、V 沿序列切成几段，这些段只是原张量的视图，不用搬数据。
      2. 每段和 query 各自用 FlashAttention 并行算出这一段归一化好的输出 $o_s$，每行另写一个数：这一段分数的 logsumexp $\mathrm{lse}_s$。
      3. 再用一个 kernel 把各段合并：

      $$
      \mathrm{lse} = \log \sum_s e^{\mathrm{lse}_s}
      $$

      $$
      o = \sum_s e^{\mathrm{lse}_s - \mathrm{lse}}\, o_s
      $$

      **为什么对。** $e^{\mathrm{lse}_s}$ 就是第 $s$ 段的 $\sum e^{x}$，$o_s$ 是这一段按段内归一化的加权平均。乘上 $e^{\mathrm{lse}_s}$ 还原成没归一化的和，各段加起来再除以总的 $e^{\mathrm{lse}}$，就是整行的 softmax 加权。实现时先减去各段 $\mathrm{lse}_s$ 的最大值再取指数，不会溢出。博客说 online softmax 在 Flash-Decoding 里用了两层：段内像 FlashAttention 那样分块，段间做最后的合并。

      **效果。** 博客说在 `CodeLlama-34B` 上、batch 1、序列 512 到 64K，生成最多快 8 倍，比较的是 2.2 版以前的 FlashAttention-2；正文没写这组端到端测试用的 GPU。博客的 attention 单项测试（A100、FP16，比的是 FlashAttention v2.0.9）正文说最多快 50 倍，但它发布的表里最大约 43 倍（序列 128K）。

      **FlashInfer 的写法。** FlashInfer（2501.01005）把一对 $[o; \mathrm{lse}]$ 叫作 attention state，两段的合并记作 $\oplus$；$\oplus$ 满足结合律和交换律，几段可以按任意顺序、任意分组合并，attention 的输出和这个合并就像矩阵乘里的部分和与加法。它只把 KV 长的请求切段，按长度把各段分给线程块做负载均衡；为了输出确定，不用原子加来合并。

      **追问：切几段合适？** 段越多并行越多，但每段都要多写一份输出和 logsumexp、多一次合并；段太短时每段算的量太少。FlashInfer 的调度先用各个 query 块要读的 KV 总长除以线程块数，定一个段长上限，再把切出来的段按长度从大到小、每次分给当前最空的线程块。
  - id: flash-attn-compare
    type: 对比
    q: 对照本页「图示」一节，8 个 token、块长 2、head 维度 2 时，标准实现、分块、分块加 causal 的 HBM 读写各是多少个数？FlashAttention 和 FlashAttention-2 的 $O$ 各写回 HBM 几次？差别从哪来？
    a: |
      **读写多少。**

      - **标准实现**：320 个数。$S$、$P$ 各写一遍、读一遍占 256，读 $Q$、$K$、$V$ 和写 $O$ 只有 64。
      - **分块**（FlashAttention-2 的顺序）：168 个。读 $Q$ 16，每个 Q 块各读一遍 K、V，4 个 Q 块一共 128，写 $O$ 16、logsumexp 8；$S$、$P$ 一个数也不写。
      - **分块加 causal**：120 个。16 对块里只算 10 对，对角线以上的 6 块整块不读，K、V 一共只读 80 个；标准实现带不带 causal 都是 320。

      **$O$ 写回几次。** FlashAttention 外层循环 K、V 块：每算一对块，就把这个 Q 块的 $O$、$\ell$、$m$ 读出来、更新、写回，16 对块写回 16 次。FlashAttention-2 外层循环 Q 块，$O$、$\ell$、$m$ 留在片上，读完 4 个 K、V 块才写一次，一共 4 次；4 个 Q 块互不依赖，可以交给 4 个线程块同时算。

      **差别从哪来。**

      - 标准实现多出来的全是 $S$、$P$：$4N^2$ 随 $N$ 平方增长，是 $4Nd$ 的 $N / d$ 倍。
      - 分块的代价是 K、V 被每个 Q 块各读一遍：图里这一项是 128，只比 $S$、$P$ 的 256 省一半，因为块长和 $d$ 都只有 2。按本页「推导」一节的式子，这一项和 $4N^2$ 之比约 $d / (2B_r)$，真实的块长取 64 或 128。
      - 图里不画原版循环顺序的读写总数：每算一对块都要读写这个 Q 块的 $Q$、$O$ 和 $\ell$、$m$，主要的一项约 $(3d + 4)N^2 / B_c$，玩具里连同读 K、V 和开头的初始化一共 384 个数，比标准实现还多，因为 $B_c = 2$ 太小。2205.14135 按 SRAM 大小取 $B_c = \lceil M / 4d \rceil$，典型的 $M$ 比 $d^2$ 大很多倍，$B_c$ 远大于 $d$，这一项就远小于 $4N^2$。
  - id: flash-attn-code
    type: 手撕
    q: 手写 FlashAttention 的前向（NumPy、单头）：分块、online softmax、causal 时整块跳过，输出要和 `sdpa` 一致，还要返回每行的 logsumexp。哪些地方容易写错？
    a: |
      一个 Q 块（`qi` 是它的几行，`n_kv` 是要算的 K、V 块数）的内层循环：

      ```python
      m = np.full(len(qi), -np.inf)
      l = np.zeros(len(qi))
      acc = np.zeros((len(qi), v.shape[1]))
      for j in range(n_kv):
          kj, vj = k[j * bk:(j + 1) * bk], v[j * bk:(j + 1) * bk]
          s = qi @ kj.T / np.sqrt(d)
          m_new = np.maximum(m, s.max(axis=1))
          scale = np.exp(m - m_new)
          p = np.exp(s - m_new[:, None])
          l = scale * l + p.sum(axis=1)
          acc = scale[:, None] * acc + p @ vj
          m = m_new
      out_i, lse_i = acc / l[:, None], m + np.log(l)
      ```

      完整的解法和测试见本页「手撕」一节。容易错的地方：

      - **rescale 两样都要乘**：$\ell$ 和 `acc` 都要乘上 `scale`；只乘一个，最大值变过的行就错了。
      - **最大值要和旧的取大者**：只用这一块的最大值，数学上也对，但一块里某一行整行被 mask 掉时它是 $-\infty$，$-\infty - (-\infty)$ 得到 nan；旧的最大值比这一块的大很多时，rescale 系数还会溢出。
      - **最后才除以 $\ell$**：循环里只累加，读完所有块除一次；logsumexp 是 `m + log(l)`，忘了加 `m` 就差了一个常数。
      - **causal**：Q 块只算到它最后一行看得见的最后一个 key 所在的块，后面的整块跳过；和对角线相交的块要逐格加 mask。query 比 key 少时（chunked prefill），mask 按右下角对齐（见「SDPA 与 causal mask」那一页）。
      - **块长不整除长度**：最后一块不满，切片自然变短；按满块算下标会多算或越界。
      - **怎么测**：输出和 `sdpa`、logsumexp 和整行的 logsumexp 都要 `allclose`，块长取不整除长度的、取 1、取整段；把 causal 时用不到的 K、V 放成 nan，前面那些行照样对，说明被跳过的块没读；分数整体加上 1000 也不溢出；split-KV 合并后和整段算的一样。
related:
  - prefill-decode
papers:
  - { title: "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness", arxiv: "2205.14135", year: 2022 }
  - { title: "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning", arxiv: "2307.08691", year: 2023 }
  - { title: "Flash-Decoding for long-context inference", url: "https://crfm.stanford.edu/2023/10/12/flashdecoding.html", year: 2023 }
  - { title: "FlashDecoding++: Faster Large Language Model Inference on GPUs", arxiv: "2311.01282", year: 2023 }
  - { title: "FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision", arxiv: "2407.08608", year: 2024 }
  - { title: "FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving", arxiv: "2501.01005", year: 2025 }
  - { title: "FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling", arxiv: "2603.05451", year: 2026 }
  - { title: "P-Cast Precision in FP8 Attention: Sink-Induced Collapse and the Optimality of S=2^8", arxiv: "2606.06521", year: 2026 }
  - { title: "MpFA: Hardware-Efficient Train-Free QK4V8 FlashAttention Kernels on Blackwell GPUs", arxiv: "2609.33135", year: 2026 }
reviewed: false
updated: 2026-12-16
---
import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import FlashAttentionStepper from '@/components/viz/FlashAttentionStepper';

## 直觉

GPU 上有两种存储。**HBM**（高带宽显存）容量大，A100 上是 40 到 80 GB，带宽 1.5 到 2.0 TB/s；**SRAM**（片上缓存）在每个流式多处理器上，A100 每个只有 192 KB，带宽估计约 19 TB/s（2205.14135 §2.1 的数）。标准 attention 先算出 $S = QK^\top / \sqrt{d}$ 写进 HBM，再读出来算 softmax，得到的 $P$ 写回 HBM，再读出来乘 $V$。$S$、$P$ 都是 $N \times N$：序列一长，搬这两个矩阵的时间远超过矩阵乘本身；softmax、mask 这些逐元素的运算几乎不怎么算，时间全花在读写上。

FlashAttention 不把 $S$、$P$ 写出去。它把 $Q$、$K$、$V$ 切成块，一次只把一个 Q 块和一个 K、V 块读进 SRAM，算出这一小块分数，用 online softmax 更新每行的最大值 $m$、指数和 $\ell$ 和输出，然后丢掉这一块分数，读下一块。整行读完，输出除以 $\ell$，结果和标准实现精确相等。

<mark>FlashAttention 是精确的 attention：浮点运算一点没少（反向要重算，还更多），省的是 $S$、$P$ 进出 HBM 的读写和 $O(N^2)$ 的显存。FlashAttention-2 把外层循环换成 Q 块，按序列长度并行；decode 时 query 只有一个，就改成把 K、V 切段并行，再按 logsumexp 合并。</mark>

## 图示

<FlashAttentionStepper client:visible />

8 个 token、块长 2，每格是一个 query 对一个 key 的分数。第 ① 步是标准实现；第 ②、③ 步跟着 Q 块 3（第 6、7 行）把 K、V 块一块一块读进来，看 $m$、$\ell$ 怎么更新、什么时候 rescale；第 ④ 步换成 causal，对角线以上的块整块跳过；第 ⑤ 步比较两种循环顺序；第 ⑥ 步是 decode 的 split-KV。电脑上把鼠标移到 SRAM 里的块、让 $m$ 变大的格子、跳过的块、FlashAttention-2 的小图、合并框或它们的读数上（手机上点一下），「手撕」里对应的一行一起高亮。

标准实现读写 320 个数，其中 $S$、$P$ 占 256；分块以后是 168 个，causal 再降到 120 个。省下的不是计算：每一格分数照样要算一次，K、V 还要被每个 Q 块各读一遍。

## 推导

**记号。** 序列长 $N$，head 维度 $d$，SRAM 能放 $M$ 个数；Q 的块长 $B_r$，K、V 的块长 $B_c$，Q 切成 $T_r = \lceil N / B_r \rceil$ 块，K、V 切成 $T_c = \lceil N / B_c \rceil$ 块。HBM 读写按「数」计。

**标准实现。** 读 $Q$、$K$ 写 $S$，读 $S$ 写 $P$，读 $P$、$V$ 写 $O$：

$$
\text{HBM}_{\text{std}} = 4Nd + 4N^2
$$

**online softmax。** 对 Q 块 $i$，依次读入 K、V 块 $j = 1, \dots, T_c$，算 $S^{(j)} = Q_i K_j^\top / \sqrt{d}$。下面的 max、rowsum 和乘法都按行：

$$
m^{(j)} = \max\!\big(m^{(j-1)},\ \operatorname{rowmax} S^{(j)}\big)
$$

$$
\ell^{(j)} = e^{m^{(j-1)} - m^{(j)}}\,\ell^{(j-1)} + \operatorname{rowsum} e^{S^{(j)} - m^{(j)}}
$$

$$
\tilde O^{(j)} = e^{m^{(j-1)} - m^{(j)}}\,\tilde O^{(j-1)} + e^{S^{(j)} - m^{(j)}}\,V_j
$$

起点是 $m^{(0)} = -\infty$、$\ell^{(0)} = 0$、$\tilde O^{(0)} = 0$。读完所有块，$O_i = \tilde O^{(T_c)} / \ell^{(T_c)}$，每行存下 $L_i = m^{(T_c)} + \log \ell^{(T_c)}$。这是 FlashAttention-2（2307.08691）的写法，循环里 $\tilde O$ 不除以 $\ell$；论文 Algorithm 1 第 10 行把 rescale 系数写成了带 $^{-1}$ 的形式，因为 $m^{(j)} \ge m^{(j-1)}$，正确的系数是 $e^{m^{(j-1)} - m^{(j)}} \le 1$。

**分块以后的读写。** 按 FlashAttention-2 的顺序，$Q$ 读一遍，每个 Q 块各读一遍 K、V，$O$ 写一遍，每行写一个 $L$：

$$
\text{HBM}_{\text{tiled}} = 2Nd + 2Nd\,T_r + N \approx \frac{2N^2 d}{B_r}
$$

和 $4N^2$ 之比约 $d / (2B_r)$。2205.14135 的定理 2 按 SRAM 大小给出：$d \le M \le Nd$ 时，标准实现要 $\Theta(Nd + N^2)$ 次 HBM 访问，FlashAttention 是 $\Theta(N^2 d^2 / M)$，块长按 SRAM 取（$B_c = \lceil M / 4d \rceil$）。论文说典型的 $d$（64 到 128）和 $M$（约 100KB）下，$d^2$ 比 $M$ 小很多倍。

**causal。** 第 $r$ 行只看位置不超过 $r$ 的 key。Q 块 $i$（从 1 数）只需要 K、V 块 $1$ 到 $\min(\lceil iB_r / B_c \rceil, T_c)$，后面的块整块不读、不算，只有和对角线相交的块要逐格加 mask。$B_r = B_c$ 时要算 $T_r(T_r + 1)/2$ 对块，块数多时接近一半。FlashAttention-2 的论文说这让 causal 比不带 mask 快约 1.7 到 1.8 倍。

**反向。** 2205.14135 存 $O$ 和每行的 $m$、$\ell$，FlashAttention-2 只存 $L$；反向按块从 $Q$、$K$、$V$ 重算 $S$，$P = e^{S - L}$，不用存 $N \times N$ 的 $P$。重算多了浮点运算，HBM 访问仍是 $\Theta(N^2 d^2 / M)$（2205.14135 的定理 5）。

**split-KV 的合并。** K、V 切成几段，第 $s$ 段算出归一化好的输出 $o_s$ 和每行的 $\mathrm{lse}_s = \log \sum_{k \in s} e^{x_k}$（$x_k$ 是这个 query 对第 $k$ 个 key 的分数）。合并：

$$
\mathrm{lse} = \log \sum_s e^{\mathrm{lse}_s}
$$

$$
o = \sum_s e^{\mathrm{lse}_s - \mathrm{lse}}\, o_s
$$

FlashInfer（2501.01005）把一对 $[o; \mathrm{lse}]$ 叫作 attention state，两段的合并记作 $\oplus$；$\oplus$ 满足结合律和交换律，几段可以按任意顺序、任意分组合并。

<Callout type="warn">
「FlashAttention 把 attention 变成了线性复杂度」是误解。额外的显存是 $O(N)$，计算仍是 $O(N^2 d)$，HBM 读写也仍随 $N^2$ 增长，只是常数小得多（K、V 重复读的遍数由块长、也就是 SRAM 大小决定）。它是精确的 attention，和标准实现只差浮点舍入的顺序；块稀疏 FlashAttention 按事先给定的块级稀疏图样跳过整块，那才是近似。
</Callout>

## 手撕

NumPy 写的单头前向，按 FlashAttention-2 的循环顺序：外层 Q 块、内层 K、V 块，causal 时对角线以后的块整块跳过；`merge_partials` 是 decode 的 split-KV 合并。测试检查输出和 `sdpa` 一致、logsumexp 和整行算的一致，块长不整除长度、query 比 key 少时也对，被跳过的块一个数也不读，分数加上 1000 也不溢出，第 6、7 行的 logsumexp 和 split-KV 每段的 logsumexp 和图里一样。

<AnnotatedCode src="inference/flash_attention.py" region="main" />
````

写法上的几点（Global Constraints 之外的）：
- `title`、`summary`、`stats` 是纯文字（D49）：stats 写「4N²」「73%」「740 TFLOPs/s」，summary 里没有公式。
- 「精确」和「近似」分开写：FlashAttention 是精确的 attention，浮点运算不少（反向重算还更多），省的是 $S$、$P$ 进出 HBM 的读写和 $O(N^2)$ 的显存；块稀疏 FlashAttention 才是近似。`Callout` 写「线性复杂度」是误解：额外显存 $O(N)$，HBM 读写仍随 $N^2$ 增长。
- 2205.14135 的结论按原文的条件写：定理 2 写 $d \le M \le Nd$；命题 3 只说「对 $[d, Nd]$ 里所有的 $M$」做不到 $o(N^2 d^2 / M)$，不写「对每个 SRAM 大小都最优」；反向存 $O$ 和 $m$、$\ell$（加随机数发生器的状态），只存 logsumexp 是 FlashAttention-2 的改动；原版外层循环 K、V 块、每一步写回 $O_i$、$\ell_i$、$m_i$。FlashAttention-2 Algorithm 1 第 10 行 rescale 系数上多出来的 $^{-1}$ 不照抄，推导里写明正确的系数 $e^{m^{(j-1)} - m^{(j)}} \le 1$。
- 加速比都带基线、硬件和负载（Global Constraints）：`BERT-large` 的 15% 比的是 Nvidia 提交给 MLPerf 1.1 的成绩（8 张 A100）；`GPT-2` 的 3 倍比的是 HuggingFace（表 2 里 small 3.5 倍、medium 3.0 倍），比 `Megatron-LM` 的 1.7 倍另写，并注明第 4 节开头的列表写的是 1.8 倍；long-range arena 的 2.4 倍是 5 个任务的几何平均、没写 GPU；FlashAttention-2 的 73% / 63% 是 A100 80GB 上的最高值，225 TFLOPs/s（72% MFU）是 `GPT3-2.7B` 的端到端训练、causal 的 FLOPs 没减半；causal 跳块的 1.7 到 1.8 倍注明没写测试设置；FlashAttention-3 的 1.5 到 2.0 倍是前向、反向另写 1.5 到 1.75 倍，740 TFLOPs/s（不是 840），FP8 的 2.6 倍是注入离群值的合成输入、对比按整个张量缩放的 FP8；FlashAttention-4 的 1.3 倍比的是 cuDNN 9.13，并写图 4 的说明里较新的 cuDNN 速度差不多；正文和图都写 B200，附录 A.1 的测试环境写的是 `B100 180GB SXM6`，论文自相矛盾，两个都写（「7b 审核后确认的事实」）。`MFU` 第一次出现写「MFU（模型 FLOPs 利用率）」。
- Flash-Decoding 的博客按 `url` 条目放进 `papers`，按日期排在 2307.08691 和 2311.01282 之间；8 倍写明比的是 2.2 版以前的 FlashAttention-2、正文没写端到端测试的 GPU；单项测试正文的 50 倍和表里最大约 43 倍并列写。博客说的「不到 1%」没有给测量，不写。
- 2026 年 6 月以后的两篇（2606.06521 单作者、2609.33135）只在 `flash-attn-versions`、`flash-attn-io` 以「**追问」开头的段落里：2609.33135 写明摘要 v2 是「一张 Nvidia `SM100` GPU」（v1 是 B200）、没写 2.81 倍是平均还是最高；2606.06521 写「倒着遍历再配上 256 时保证不下溢」（保证只对两者合起来）、448 覆盖略大，以及摘要说 FlashAttention-3/-4「出于工程考虑」已经在用。
- 不写 `FA2`、`FA3`、`IO`、`GEMM`、`SM` 这类缩写：版本号写全（FlashAttention-2、FlashAttention-3），流式多处理器写中文；2205.14135 论文标题里的「IO-Awareness」照原文（`papers` 的标题不查缩写）。`TMA`、`FMA`、`2-CTA`、`E4M3`、`FP4`、`NVFP4`、`SM100`、`QK4PV8` 放进反引号。
- 指向本页之外的推理页只写 prefill-decode（已有）和「SDPA 与 causal mask」；PagedAttention 那一页 Task 6 才有，本页不提。

- [ ] **Step 9: 词表**

`src/data/glossary.ts`，在词表最后一条（Task 2 加的 `SLO`）后面：

原文：

```ts
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

改成：

```ts
    {
      term: 'HBM',
      full: 'High Bandwidth Memory',
      zh: '高带宽显存',
      desc: 'GPU 的显存，容量大但比片上的 SRAM 慢一个数量级：A100 上是 40 到 80 GB、带宽 1.5 到 2.0 TB/s。标准 attention 把 N × N 的分数矩阵写进 HBM 再读出来，FlashAttention 不写。',
      topic: 'flash-attention',
    },
    {
      term: 'SRAM',
      full: 'Static Random-Access Memory',
      zh: '片上缓存',
      desc: 'GPU 每个流式多处理器上的片上存储，快但很小：A100 每个只有 192 KB。FlashAttention 一次只把 Q、K、V 的几块读进 SRAM，算完一块分数就丢掉。',
      topic: 'flash-attention',
    },
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

在这之前全站没有一页在正文里写 `HBM`、`SRAM`（不然内容检查会报未登记的缩写），所以只有本页多出两个弹出说明；`tests/e2e/glossary.spec.ts` 不用改。

- [ ] **Step 10: attention-basics（已审）、prefill-decode 的一句，和 prefill-decode 的 spec**

attention-basics 只加一句正文指向，`related`、`reviewed: true`、`updated` 都不动；rope 不改。

`src/content/topics/transformer/attention-basics.mdx`，online softmax 那道题答案里讲 FlashAttention 的一句末尾：

原文：

```mdx
causal 时跳过整块被遮住的部分另算）。
```

改成：

```mdx
causal 时跳过整块被遮住的部分另算）。分块、反向和 split-KV 见「FlashAttention 1/2/3：分块、online softmax 与 split-KV」那一页。
```

`src/content/topics/inference/prefill-decode.mdx`：

原文：

```mdx
related: []
```

改成：

```mdx
related:
  - flash-attention
```

`src/content/topics/inference/prefill-decode.mdx`，「推导」里 Sarathi 的测量那一句：

原文：

```mdx
attention 的耗时不随 batch 摊薄，因为它受带宽限制。
```

改成：

```mdx
attention 的耗时不随 batch 摊薄，因为它受带宽限制。decode 时 attention 的 kernel 怎样把 K、V 切段才能用满 GPU（split-KV），见「FlashAttention 1/2/3：分块、online softmax 与 split-KV」那一页。
```

`related` 要双向（内容检查），本页的 `related: [prefill-decode]` 和这里对上。

`tests/e2e/prefill-decode.spec.ts`：

原文：

```ts
  await expect(page.locator('#related a')).toHaveCount(0);
```

改成：

```ts
  await expect(page.locator('#related a')).toHaveCount(1);
  await expect(page.locator('#related a')).toHaveAttribute('href', /inference\/flash-attention\/$/);
```

- [ ] **Step 11: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/flash-attention.spec.ts tests/e2e/prefill-decode.spec.ts tests/e2e/attention-basics.spec.ts tests/e2e/glossary.spec.ts tests/e2e/samples.spec.ts tests/e2e/home.spec.ts tests/e2e/module.spec.ts`
Expected：`64 page(s) built`；`174 passed`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 12: README**

`README.md`，「联动高亮」一条里各页用到的 key，在 mlp-backprop 前面：

原文：

```markdown
mlp-backprop 的计算图节点
```

改成：

```markdown
flash-attention 的 `tile`（第 2 步 SRAM 里的块、那一行读数和 `flash_attention_forward` 里算一块分数的一行）、`rescale`（第 3 步让 m 变大的格子、rescale 那一行读数和算 rescale 系数的一行）、`skip`（第 4 步跳过的块、那一行读数和 `kv_block_count` 里取块数的一行）、`order`（第 5 步 FlashAttention-2 的小图、那一行读数和外层循环 Q 块的一行）、`merge`（第 6 步的分段和合并框、权重那一行读数和 `merge_partials` 里算权重的一行）；mlp-backprop 的计算图节点
```

`README.md`，现有的解法清单，在 `coding/mlp_backprop.py` 前面：

原文：

```markdown
、`coding/mlp_backprop.py`（NumPy
```

改成：

```markdown
、`inference/flash_attention.py`（按 FlashAttention-2 的循环顺序分块的前向：外层 Q 块、内层 K、V 块，online softmax，causal 时整块跳过，返回输出和每行的 logsumexp，以及 split-KV 按 logsumexp 合并，NumPy；测试检查输出和 `sdpa`、logsumexp 和整行算的一致，块长不整除长度、query 比 key 少时也对，把 causal 时用不到的 K、V 放成 nan 前面的行照样对，分数加上 1000 不溢出，并和 flash-attention 图里的玩具用同一张分数表）、`coding/mlp_backprop.py`（NumPy
```

- [ ] **Step 13: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  86 passed (86)`、`Tests  633 passed (633)`（本任务不加单元测试）；pytest `434 passed`；`64 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`821 passed`、`11 skipped`（本页的 spec 8 × 2 个，`samples.spec.ts` 按页面数多 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 84、对比 50、计算 47、开放 53、手撕 41，共 275 题。

Run: `grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色" src/content/topics/inference solutions/inference`
Expected：没有输出。

Run: `grep -nwE "FA2|FA3|IO|GEMM|GEMV|COW|DRAM|SM|TBT|ITL|EP|PD" src/content/topics/inference/flash-attention.mdx | grep -v "{ title:"`
Expected：没有输出。

本页按 id 引用的论文都在 `papers` 里、`papers` 按 id 排好序（`url` 条目不算 id），2026 年 6 月以后的 id 只出现在答案里：

```bash
f=src/content/topics/inference/flash-attention.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
```

Expected：`flash-attention.mdx [] [] True` 和 `[]`。本页答案里 2026 年 6 月以后的 id 都在以「**追问」开头的段落里（人工看一遍 `flash-attn-io`、`flash-attn-versions`）。

- [ ] **Step 14: 量公式、代码块和图里的字**

`npm run build && npx astro preview --port 4399 --host 127.0.0.1`（另开一个终端），然后在仓库根目录就地运行（不要把脚本拷进仓库根目录）：

```bash
for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs inference/flash-attention/; done
ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs inference/flash-attention/ inference/prefill-decode/ transformer/attention-basics/
```

Expected：1280 两行都是 `tables=[] displays=10 cut=0 minDisplaySlack=419 pageOverflow=0`（本页没有维度表）；390 两行都是 `pageOverflow=0 scrollingDisplays=0`；`pre-scroll` 的 `[1280]` 行里 flash-attention、prefill-decode 是 `scrollingPre=[]`（`flash-attn-code` 答案里的代码块在 1280 上不横向滚动），attention-basics 是 `scrollingPre=[{"i":0,"over":24}]`：那是正文里 `mask = torch.ones(T, S, dtype=torch.bool, device=scores.device).tril(diagonal=S - T)` 那一行，改动之前就是这样，不在答案里，本任务也不碰它。390 上代码块在自己的框里滚动可以接受。演练时量到的每个公式的余量（1280 / 390）：推导里 $\text{HBM}_{\text{std}}$ 573 / 163、$m^{(j)}$ 479 / 69、$\ell^{(j)}$ 419 / 9、$\tilde O^{(j)}$ 451 / 41、$\text{HBM}_{\text{tiled}}$ 424 / 14、合并的 $\mathrm{lse}$ 623 / 213 和 $o$ 617 / 207，`flash-attn-online` 答案里的 $\ell$ 546 / 136，`flash-attn-split-kv` 答案里的两个 601 / 191、596 / 186。公式用 KaTeX 自带的字体，宽度不随机器变；数字差几个像素没关系，余量是负的才要改。图里每个标签放不放得下由 Step 11 的 `expectLabelsFit` 量过（D43）。

- [ ] **Step 15: 人工看一遍**

预览还开着，打开 `http://127.0.0.1:4399/inference/flash-attention/`。四种组合都看一遍（1280 亮、1280 暗、390 亮、390 暗），每种都悬停或点一次：
- 第 1 步：8 × 8 的格子全是警示色描边，读数「HBM 读写 320 个数」「S、P 占 256」。
- 第 2 步：第 6、7 行和 K、V 块 0 的 4 格主色实心、字是反色，其余格子淡；读数里两行的 m、ℓ 和「168 个数」。鼠标移到主色的格子上，读数第一行和「手撕」里 `s = q[rows] @ k[cols].T / np.sqrt(d)` 一起高亮，其余变淡。
- 第 3 步：让 m 变大的 3 格主色实心；移上去，rescale 那一行读数和 `scale = np.exp(m - m_new)` 一起高亮。
- 第 4 步：对角线以上 6 块是虚线框、写「跳过」，对角块各有 1 格遮掉；指到虚线框里（不是只有边框能指），跳过那一行读数和 `return min(last // block_k + 1, n_kv)` 一起高亮；读数写 120 个数。
- 第 5 步：左右两个 4 × 4 小图，格子里是访问的先后；右边的小图（FlashAttention-2）移上去，读数里「O 写回 4 次」那一行和 `for i in range(-(-T // block_q)):` 一起高亮。
- 第 6 步：第 7 行分 4 段，每段下面是 logsumexp，合并框写「按 logsumexp 合并：3.730」；移到合并框上，权重那一行和 `w = np.exp(lses - lse)` 一起高亮。
- `flash-attn-compare` 的题干以「对照本页「图示」一节，」开头，下面有「↑ 回看图示对比」。正文里 HBM、SRAM 有词表的弹出说明，弹出框里没有「详解」链接；attention-basics 那道 online softmax 的题、prefill-decode 的「推导」里各有一句指向本页，两页的「相关知识点」互相链接。
- 390 宽：图缩到屏幕宽，标签不出格；读数按词折行；展开所有答案，页面没有横向滚动；`flash-attn-code` 答案里的代码块在自己的框里横向滚动可以接受。
- 暗色主题：主色实心的格子、反色的字、警示色描边和虚线框都看得清。
- 模块页 `/inference/` 第二张卡片是本页，写「6 道面试题 · 含手撕」；首页「推理优化」的卡片写「2 个知识点 · 12 题」，「手撕代码」的卡片写「45 个知识点 · 46 题」。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出（没停掉就按查到的 PID 停）。

- [ ] **Step 16: 提交**

```bash
git add solutions/inference/flash_attention.py solutions/inference/test_flash_attention.py tests/e2e/flash-attention.spec.ts src/content/topics/inference/flash-attention.mdx src/data/glossary.ts src/content/topics/transformer/attention-basics.mdx src/content/topics/inference/prefill-decode.mdx tests/e2e/prefill-decode.spec.ts README.md
git commit -m "feat: flash-attention topic, the second page of the inference module, with a tiled forward pass in the FlashAttention-2 loop order, online softmax, causal block skipping and the split-KV merge in NumPy, tests and E2E; register HBM and SRAM; link it from attention-basics and prefill-decode"
```

---

### Task 5: paged-attention 的图（`PagedKvPanel`，Compare 的三个面板）

**推荐模型：** standard（块表是按事件模拟出来的；三个面板共用一套画法）

**Files:**
- Create: `src/lib/paged-attention.ts`、`src/components/viz/PagedKvPanel.tsx`、`tests/unit/paged-attention.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `pkv__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`Board`（`width`、`height`、`label`、`framed`）。页面里放进 `Compare` 的三个 `ComparePanel`：`<PagedKvPanel kind="contiguous" />`、`kind="paged"`、`kind="cow"`（Task 6）。
- Produces：
  - `src/lib/paged-attention.ts`：`PkvKind`（`'contiguous' | 'paged' | 'cow'`）、`PKV_KINDS`、`PKV_BLOCK`（4）、`PKV_BLOCKS`（8）、`PKV_MAX_LEN`（10）、`PKV_PROMPT_A`（4）、`PKV_PROMPT_2`（6）、`PKV_LEN`（7）、`allocate(share)`（`tables`、`lens`、`ref`、`copies`）、`PkvCell`、`pkvCells(kind)`（8 行 × 4 列，每格 `kind`、`text`）、`kvSlots(kind)`、`wasted(kind)`（`internal`、`external`）、`freeBlocks(kind)`、`promptSlots(kind)`、`blockNotes(kind)`、`rowLabel(kind, r)`；几何 `PKV`、`pkvX(o)`、`pkvY(r)`。
  - `src/components/viz/PagedKvPanel.tsx`：默认导出 `PagedKvPanel({ kind })`：`div.pkv[data-pkv]`；格子 `g.pkv__cell.pkv__cell--<kind>[data-bo="块-槽"]`（`kind` 是 `a`、`r2`、`shared`、`copy`、`waste`、`ext`、`free`），按类放在 `g.pkv__g--<kind>` 里；行名 `text.pkv__rowlabel`、表头 `g.pkv__head`、右边的说明 `text.pkv__note`；读数 `div.pkv__read` 里的 `p.pkv__row`，`b[data-v]` 是 `kv`、`internal`、`external`（连续）、`free`、`prompt`、`copies`、`ref`（写时复制）、`ta`、`tb`、`tc`（块表）。
  - 联动 key：`waste`（浪费的槽和读数里碎片的几行；Task 6 的维度表「浪费来源」一列也用它，没有代码）、`table`（块表那一行）、`shared`（共用的块、它的说明和引用计数那一行）、`cow`（复制出来的块、它的说明和写时复制那一行）。Task 6 的 `paged_attention.py` 用 `table`、`shared`、`cow`。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/paged-attention.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import PagedKvPanel from '../../src/components/viz/PagedKvPanel';
import {
  allocate,
  blockNotes,
  kvSlots,
  PKV,
  PKV_BLOCK,
  PKV_BLOCKS,
  PKV_KINDS,
  PKV_MAX_LEN,
  pkvCells,
  pkvX,
  pkvY,
  promptSlots,
  rowLabel,
  wasted,
} from '../../src/lib/paged-attention';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const kinds = (k: (typeof PKV_KINDS)[number]) => pkvCells(k).map((row) => row.map((c) => c.kind).join(' '));

describe('paged-attention data', () => {
  it('paged without sharing: blocks are taken one at a time from the free list, B and C each keep a copy of the prompt', () => {
    const a = allocate(false);
    expect(a.tables).toEqual({ A: [0, 5], B: [1, 2], C: [3, 4] });
    expect(a.lens).toEqual({ A: 7, B: 7, C: 7 });
    expect(a.ref).toEqual([1, 1, 1, 1, 1, 1, 0, 0]);
    expect(a.copies).toEqual([]);
    // 每个序列 ⌈7 / 4⌉ = 2 块
    for (const s of ['A', 'B', 'C'] as const) expect(a.tables[s]).toHaveLength(Math.ceil(a.lens[s] / PKV_BLOCK));
  });
  it('copy-on-write: C forks B, the full prompt block stays shared and only the partial block is copied, by the first writer', () => {
    const a = allocate(true);
    expect(a.tables).toEqual({ A: [0, 3], B: [1, 4], C: [1, 2] });
    expect(a.ref).toEqual([1, 2, 1, 1, 1, 0, 0, 0]);
    expect(a.copies).toEqual([[2, 4]]);
  });
  it('cells: the contiguous layout reserves 10 slots per sequence; paging leaves one empty slot per sequence', () => {
    expect(PKV_MAX_LEN).toBe(10);
    expect(kinds('contiguous')).toEqual([
      'a a a a',
      'a a a waste',
      'waste waste r2 r2',
      'r2 r2 r2 r2',
      'r2 waste waste waste',
      'r2 r2 r2 r2',
      'r2 r2 r2 waste',
      'waste waste ext ext',
    ]);
    expect(kinds('paged')).toEqual(['a a a a', 'r2 r2 r2 r2', 'r2 r2 r2 waste', 'r2 r2 r2 r2', 'r2 r2 r2 waste', 'a a a waste', 'free free free free', 'free free free free']);
    expect(kinds('cow')).toEqual(['a a a a', 'shared shared shared shared', 'r2 r2 r2 waste', 'a a a waste', 'copy copy copy waste', 'free free free free', 'free free free free', 'free free free free']);
    // 格子里写的是这个 token 在自己序列里的位置
    expect(pkvCells('cow')[4].map((c) => c.text)).toEqual(['4', '5', '6', '']);
    expect(pkvCells('contiguous')[2].map((c) => c.text)).toEqual(['', '', '0', '1']);
  });
  it('readouts: KV slots, wasted slots, prompt slots', () => {
    expect(PKV_KINDS.map(kvSlots)).toEqual([21, 21, 17]);
    expect(PKV_KINDS.map((k) => wasted(k).internal)).toEqual([9, 3, 3]);
    expect(PKV_KINDS.map((k) => wasted(k).external)).toEqual([2, 0, 0]);
    expect(PKV_KINDS.map(promptSlots)).toEqual([12, 12, 8]);
    // 槽数对得上：存了 KV 的 + 浪费的 + 空闲块的槽 = 32
    expect(kvSlots('cow') + wasted('cow').internal + 3 * PKV_BLOCK).toBe(PKV_BLOCKS * PKV_BLOCK);
  });
  it('notes on the right say what each physical block holds', () => {
    expect(blockNotes('paged')).toEqual(['A 块 0', 'B 块 0', 'B 块 1', 'C 块 0', 'C 块 1', 'A 块 1', '空闲', '空闲']);
    expect(blockNotes('cow')).toEqual(['A 块 0', 'B、C 块 0 ×2', 'C 块 1', 'A 块 1', 'B 块 1（复制）', '空闲', '空闲', '空闲']);
    expect(blockNotes('contiguous')).toEqual(['A 预留 10 槽', '', 'B 预留 10 槽', '', '', 'C 预留 10 槽', '', '剩 2 槽']);
    expect([0, 7].map((r) => rowLabel('paged', r))).toEqual(['块 0', '块 7']);
    expect([0, 7].map((r) => rowLabel('contiguous', r))).toEqual(['槽 0', '槽 28']);
  });
  it('the geometry fits: header, 8 rows of 4 slots and the notes inside the board', () => {
    expect(pkvX(3) + PKV.CW).toBeLessThanOrEqual(PKV.NOTE_X - 4);
    expect(PKV.HEAD_Y).toBeLessThan(PKV.Y0);
    expect(pkvY(PKV_BLOCKS - 1) + PKV.CH).toBeLessThanOrEqual(PKV.H - 4);
  });
});

describe('PagedKvPanel', () => {
  it('contiguous: 21 token slots, 9 internal and 2 external fragments under waste, no block table', () => {
    const out = renderToStaticMarkup(<PagedKvPanel kind="contiguous" />);
    expect(out).toContain('<div class="pkv" data-pkv="contiguous">');
    expect(count(out, /class="pkv__cell pkv__cell--(a|r2)"/g)).toBe(21);
    expect(count(out, /class="pkv__cell pkv__cell--waste"/g)).toBe(9);
    expect(count(out, /class="pkv__cell pkv__cell--ext"/g)).toBe(2);
    expect(out).toContain('<g class="pkv__g pkv__g--waste" data-hl="waste">');
    expect(out).toContain('<g class="pkv__g pkv__g--ext" data-hl="waste">');
    expect(out).toContain(`<g class="pkv__cell pkv__cell--ext" data-bo="7-3"><rect x="${pkvX(3)}" y="${pkvY(7)}"`);
    expect(out).not.toContain('data-hl="table"');
    expect(out).toContain('<p class="pkv__row">存了 KV 的槽 <b data-v="kv">21</b> / 32</p>');
    expect(out).toContain('<p class="pkv__row" data-hl="waste">按最大长度 10 预留，没用上的 <b data-v="internal">9</b> 个槽是内部碎片</p>');
    expect(out).toContain('<p class="pkv__row" data-hl="waste">最后剩 <b data-v="external">2</b> 个槽，放不下下一个要 10 个槽的请求（外部碎片）</p>');
    expect(out).toContain('<b data-v="prompt">12</b>');
    expect(out).not.toContain('<!-- -->');
  });
  it('paged: 6 blocks in use, one empty slot at the end of each sequence, two free blocks and the block tables', () => {
    const out = renderToStaticMarkup(<PagedKvPanel kind="paged" />);
    expect(count(out, /class="pkv__cell pkv__cell--waste"/g)).toBe(3);
    expect(count(out, /class="pkv__cell pkv__cell--free"/g)).toBe(8);
    expect(out).not.toContain('data-hl="cow"');
    expect(out).not.toContain('data-hl="shared"');
    expect(out).toContain('<p class="pkv__row" data-hl="waste">每个序列最后一块没填满，空着 <b data-v="internal">3</b> 个槽</p>');
    expect(out).toContain('<p class="pkv__row">空闲 <b data-v="free">2</b> 块，哪个序列都能接着用</p>');
    expect(out).toContain('<p class="pkv__row" data-hl="table">块表 A <b data-v="ta">0、5</b> · B <b data-v="tb">1、2</b> · C <b data-v="tc">3、4</b></p>');
    expect(count(out, /class="pkv__note"/g)).toBe(8);
    expect(out).not.toContain('<!-- -->');
  });
  it('copy-on-write: the shared block and its note under shared, the copied block and its note under cow', () => {
    const out = renderToStaticMarkup(<PagedKvPanel kind="cow" />);
    expect(out).toContain('<g class="pkv__g pkv__g--shared" data-hl="shared">');
    expect(out).toContain('<g class="pkv__g pkv__g--copy" data-hl="cow">');
    expect(count(out, /class="pkv__cell pkv__cell--shared"/g)).toBe(4);
    expect(count(out, /class="pkv__cell pkv__cell--copy"/g)).toBe(3);
    expect(out).toContain('<text class="pkv__note" data-hl="shared"');
    expect(out).toContain('<text class="pkv__note" data-hl="cow"');
    expect(out).toContain('<b data-v="kv">17</b>');
    expect(out).toContain('<b data-v="prompt">8</b>');
    expect(out).toContain('<p class="pkv__row" data-hl="cow">写时复制 <b data-v="copies">1</b> 次：B 写新 token 之前，先把共用的块 2 复制成块 4</p>');
    expect(out).toContain('<p class="pkv__row" data-hl="shared">块 1 由 B、C 共用，引用计数 <b data-v="ref">2</b></p>');
    expect(out).toContain('块表 A <b data-v="ta">0、3</b> · B <b data-v="tb">1、4</b> · C <b data-v="tc">1、2</b>');
    expect(out).not.toContain('<!-- -->');
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/paged-attention.test.tsx`
Expected：`Test Files  1 failed (1)`，`Error: Cannot find module '../../src/components/viz/PagedKvPanel'`（或 `../../src/lib/paged-attention`）。

- [ ] **Step 3: 数据和几何**

新建 `src/lib/paged-attention.ts`：

```ts
/**
 * paged-attention「图示」：同一批序列的 KV cache 放进 32 个槽（8 块 × 4 槽）的三种做法。
 * 请求 A：提示 4 个 token，生成 3 个；请求 2：提示 6 个 token，并行采样出两个序列 B、C，各生成 1 个。三个序列都停在 7 个 token。
 * 连续：每个序列按最大长度 10 预留一段连续的槽（B、C 各存一份提示），没用上的是内部碎片，最后剩下的 2 个槽放不下下一个请求，是外部碎片。
 * 分页：块长 4，按需一块一块地分（空闲块按编号从小到大取），B、C 各存一份提示。
 * 分页 + 写时复制：C 从 B fork 出来，共用 B 的块、引用计数加 1；谁先往引用计数大于 1、还没填满的块里写，谁就先复制一份再写。
 * 和 solutions/inference/paged_attention.py 的 BlockAllocator 走同一串事件，块表一样。示意：块长、最大长度和槽数都取得很小。
 */

export type PkvKind = 'contiguous' | 'paged' | 'cow';
export const PKV_KINDS: readonly PkvKind[] = ['contiguous', 'paged', 'cow'];
export type Seq = 'A' | 'B' | 'C';
const SEQS: readonly Seq[] = ['A', 'B', 'C'];

/** 块长（每块几个 token）、物理块数、连续做法里每个序列预留的最大长度 */
export const PKV_BLOCK = 4;
export const PKV_BLOCKS = 8;
export const PKV_MAX_LEN = 10;
/** 两个请求的提示长度；三个序列最后都是 7 个 token */
export const PKV_PROMPT_A = 4;
export const PKV_PROMPT_2 = 6;
export const PKV_LEN = 7;

export interface Allocation {
  /** 每个序列的块表：第 j 个逻辑块放在哪个物理块 */
  tables: Record<Seq, number[]>;
  lens: Record<Seq, number>;
  /** 每个物理块的引用计数，0 是空闲 */
  ref: number[];
  /** 写时复制：[从哪个物理块, 复制到哪个物理块] */
  copies: [number, number][];
}

/**
 * 按 paged_attention.py 的顺序走一遍：先 prefill A，再 prefill B；share 时 C 从 B fork，否则 C 自己 prefill 一份同样的提示；
 * 然后 decode：A、B、C 各生成 1 个 token，A 再生成 2 个。
 */
export function allocate(share: boolean): Allocation {
  const free = Array.from({ length: PKV_BLOCKS }, (_, b) => b);
  const ref = new Array<number>(PKV_BLOCKS).fill(0);
  const tables = {} as Record<Seq, number[]>;
  const lens = {} as Record<Seq, number>;
  const copies: [number, number][] = [];
  const take = (): number => {
    const b = free.shift();
    if (b === undefined) throw new Error('out of blocks');
    ref[b] = 1;
    return b;
  };
  const prefill = (s: Seq, n: number) => {
    tables[s] = Array.from({ length: Math.ceil(n / PKV_BLOCK) }, take);
    lens[s] = n;
  };
  const fork = (parent: Seq, child: Seq) => {
    tables[child] = [...tables[parent]];
    lens[child] = lens[parent];
    for (const b of tables[child]) ref[b] += 1;
  };
  const append = (s: Seq) => {
    const t = tables[s];
    if (lens[s] % PKV_BLOCK === 0) t.push(take());
    else {
      const last = t[t.length - 1];
      if (ref[last] > 1) {
        const b = take();
        ref[last] -= 1;
        copies.push([last, b]);
        t[t.length - 1] = b;
      }
    }
    lens[s] += 1;
  };
  prefill('A', PKV_PROMPT_A);
  prefill('B', PKV_PROMPT_2);
  if (share) fork('B', 'C');
  else prefill('C', PKV_PROMPT_2);
  for (const s of SEQS) append(s);
  append('A');
  append('A');
  return { tables, lens, ref, copies };
}

/** 一个槽：a 请求 A 的 token、r2 请求 2（B 或 C）的 token、shared 多个序列共用的块、copy 写时复制出来的块、waste 内部碎片、ext 外部碎片、free 空闲块 */
export type PkvCell = 'a' | 'r2' | 'shared' | 'copy' | 'waste' | 'ext' | 'free';
export interface Slot {
  kind: PkvCell;
  /** 格子里写的数：这个 token 在自己序列里的位置；空槽是空串 */
  text: string;
}

/** 8 行 × 4 列：第 r 行是物理块 r（连续做法里是槽 4r 到 4r + 3） */
export function pkvCells(kind: PkvKind): Slot[][] {
  const rows: Slot[][] = Array.from({ length: PKV_BLOCKS }, () => Array.from({ length: PKV_BLOCK }, () => ({ kind: 'free' as PkvCell, text: '' })));
  if (kind === 'contiguous') {
    SEQS.forEach((s, n) => {
      for (let p = 0; p < PKV_MAX_LEN; p++) {
        const i = n * PKV_MAX_LEN + p;
        rows[Math.floor(i / PKV_BLOCK)][i % PKV_BLOCK] = p < PKV_LEN ? { kind: s === 'A' ? 'a' : 'r2', text: String(p) } : { kind: 'waste', text: '' };
      }
    });
    for (let i = SEQS.length * PKV_MAX_LEN; i < PKV_BLOCKS * PKV_BLOCK; i++) rows[Math.floor(i / PKV_BLOCK)][i % PKV_BLOCK] = { kind: 'ext', text: '' };
    return rows;
  }
  const a = allocate(kind === 'cow');
  const copied = new Set(a.copies.map(([, to]) => to));
  for (const s of SEQS) {
    a.tables[s].forEach((b, j) => {
      const own: PkvCell = a.ref[b] > 1 ? 'shared' : copied.has(b) ? 'copy' : s === 'A' ? 'a' : 'r2';
      for (let o = 0; o < PKV_BLOCK; o++) {
        const p = j * PKV_BLOCK + o;
        rows[b][o] = p < a.lens[s] ? { kind: own, text: String(p) } : { kind: 'waste', text: '' };
      }
    });
  }
  return rows;
}

const tally = (kind: PkvKind, pick: (c: Slot) => boolean) => pkvCells(kind).flat().filter(pick).length;

/** 存了 KV 的槽（共用的块只算一次） */
export const kvSlots = (kind: PkvKind): number => tally(kind, (c) => c.text !== '');
/** 浪费的槽：internal 是分给了序列却没用上的，external 是谁都用不上的空隙 */
export const wasted = (kind: PkvKind) => ({ internal: tally(kind, (c) => c.kind === 'waste'), external: tally(kind, (c) => c.kind === 'ext') });
export const freeBlocks = (kind: PkvKind): number => pkvCells(kind).filter((row) => row.every((c) => c.kind === 'free')).length;

/** 请求 2 的提示（6 个 token）占了几个槽：B、C 各存一份是 12，共用整块以后少掉共用的那块 */
export function promptSlots(kind: PkvKind): number {
  if (kind === 'contiguous') return 2 * PKV_PROMPT_2;
  const a = allocate(kind === 'cow');
  const slots = new Set<string>();
  for (const s of ['B', 'C'] as const) for (let p = 0; p < PKV_PROMPT_2; p++) slots.add(`${a.tables[s][Math.floor(p / PKV_BLOCK)]}-${p % PKV_BLOCK}`);
  return slots.size;
}

/** 右边每一行的说明：分页时是这个物理块放的是谁的第几个逻辑块 */
export function blockNotes(kind: PkvKind): string[] {
  if (kind === 'contiguous') {
    const notes = new Array<string>(PKV_BLOCKS).fill('');
    SEQS.forEach((s, n) => {
      notes[Math.floor((n * PKV_MAX_LEN) / PKV_BLOCK)] = `${s} 预留 ${PKV_MAX_LEN} 槽`;
    });
    notes[PKV_BLOCKS - 1] = `剩 ${PKV_BLOCKS * PKV_BLOCK - SEQS.length * PKV_MAX_LEN} 槽`;
    return notes;
  }
  const a = allocate(kind === 'cow');
  const copied = new Set(a.copies.map(([, to]) => to));
  return Array.from({ length: PKV_BLOCKS }, (_, b) => {
    const owners = SEQS.filter((s) => a.tables[s].includes(b));
    if (owners.length === 0) return '空闲';
    const j = a.tables[owners[0]].indexOf(b);
    return `${owners.join('、')} 块 ${j}${a.ref[b] > 1 ? ` ×${a.ref[b]}` : ''}${copied.has(b) ? '（复制）' : ''}`;
  });
}

/** 行左边的名字：分页时是物理块号，连续时是这一行第一个槽的编号 */
export const rowLabel = (kind: PkvKind, r: number): string => (kind === 'contiguous' ? `槽 ${r * PKV_BLOCK}` : `块 ${r}`);

/** 几何（viewBox 200 × 170）：左边行名右对齐在 X0 − 4，4 列格子，右边从 NOTE_X 起写这一行放的是什么 */
export const PKV = {
  W: 200,
  H: 170,
  X0: 36,
  Y0: 24,
  CW: 20,
  CH: 15,
  G: 2,
  RG: 3,
  HEAD_Y: 16,
  NOTE_X: 128,
} as const;
export const pkvX = (o: number): number => PKV.X0 + o * (PKV.CW + PKV.G);
export const pkvY = (r: number): number => PKV.Y0 + r * (PKV.CH + PKV.RG);
```

场景（Design decision 6）：请求 A 的提示 4 个 token、生成 3 个；请求 2 的提示 6 个 token，并行采样出 B、C 两个序列，各生成 1 个；三个序列都停在 7 个 token，图是它们都生成完的那一刻。连续做法照 2309.06180 §3.1 的预分配：每个序列按最大长度（玩具里取 10）预留一段连续的槽，论文把浪费分成三类，为以后的 token 预留的槽、按最大长度多留而永远用不上的内部碎片、分配器留下的外部碎片；图里序列已经停了，没有「以后会用上」的预留，只剩后两类。分页照 §4.2：块长 4（论文默认 16，Fig. 6 的例子用 4），块表记每个逻辑块放在哪个物理块，最后一块没填满的槽留给以后的 token。写时复制照 §4.4 和 Fig. 8：fork 以后共用的物理块引用计数加 1；第一个往引用计数大于 1 的块里写的序列先分一个新块、把原来的内容复制过去、原块的引用计数减 1，第二个序列再写时引用计数已经是 1，直接写。只复制没填满的那一块，前面填满的块一直共用。

- [ ] **Step 4: 组件**

新建 `src/components/viz/PagedKvPanel.tsx`：

```tsx
import { allocate, blockNotes, freeBlocks, kvSlots, PKV, PKV_BLOCK, PKV_BLOCKS, PKV_MAX_LEN, pkvCells, pkvX, pkvY, promptSlots, rowLabel, wasted, type PkvCell, type PkvKind } from '../../lib/paged-attention';
import { Board } from './primitives/Board';

interface Props {
  kind: PkvKind;
}

const LABEL: Record<PkvKind, string> = {
  contiguous: `连续：A、B、C 三个序列各按最大长度 ${PKV_MAX_LEN} 预留一段连续的槽，各用了 7 个，没用上的 ${wasted('contiguous').internal} 个是内部碎片，最后剩下的 ${wasted('contiguous').external} 个槽放不下下一个请求`,
  paged: `分页：块长 ${PKV_BLOCK}，三个序列各占 2 块，块在显存里不连续，靠块表找到；只有每个序列最后一块空着 1 个槽，还剩 ${freeBlocks('paged')} 块空闲`,
  cow: `分页加写时复制：C 从 B fork，提示的第一块由 B、C 共用，引用计数 2；B 往没填满的共用块里写之前先复制了一份；一共占 5 块，还剩 ${freeBlocks('cow')} 块空闲`,
};

/** 每一类格子画在自己的 g 里；能联动的写上 data-hl（碎片两类都连 waste） */
const GROUPS: { cell: PkvCell; hl?: string }[] = [
  { cell: 'a' },
  { cell: 'r2' },
  { cell: 'shared', hl: 'shared' },
  { cell: 'copy', hl: 'cow' },
  { cell: 'waste', hl: 'waste' },
  { cell: 'ext', hl: 'waste' },
  { cell: 'free' },
];

const noteHl = (note: string): string | undefined => (note.includes('×') ? 'shared' : note.includes('复制') ? 'cow' : undefined);

/**
 * paged-attention 页 Compare 面板（静态）：8 行是 8 个物理块（连续做法里每行是 4 个相邻的槽），每行 4 个槽；
 * 格子里的数是这个 token 在自己序列里的位置，主色是请求 A，紫色是请求 2 的两个采样 B、C，警示色虚线是浪费的槽。
 * 联动 key：waste（浪费的槽、读数里的碎片那几行 ↔ 维度表的「浪费来源」一列，没有代码）；table（块表那一行 ↔ paged_attention.py 里按块表取块的一行）；
 * shared（共用的块和它的说明、引用计数那一行 ↔ fork 里引用计数加 1 的一行）；cow（复制出来的块和它的说明、写时复制那一行 ↔ append_token 里复制块的一行）。
 */
export default function PagedKvPanel({ kind }: Props) {
  const rows = pkvCells(kind);
  const notes = blockNotes(kind);
  const w = wasted(kind);
  const a = kind === 'contiguous' ? undefined : allocate(kind === 'cow');
  const table = (s: 'A' | 'B' | 'C') => (a ? a.tables[s].join('、') : '');
  return (
    <div className="pkv" data-pkv={kind}>
      <Board width={PKV.W} height={PKV.H} label={LABEL[kind]} framed={false}>
        <g className="pkv__head">
          <text x={PKV.X0 - 4} y={PKV.HEAD_Y} textAnchor="end">
            槽
          </text>
          {Array.from({ length: PKV_BLOCK }, (_, o) => (
            <text key={o} x={pkvX(o) + PKV.CW / 2} y={PKV.HEAD_Y} textAnchor="middle">
              {String(o)}
            </text>
          ))}
          <text x={PKV.NOTE_X} y={PKV.HEAD_Y}>
            存的是
          </text>
        </g>
        {Array.from({ length: PKV_BLOCKS }, (_, r) => (
          <text key={r} className="pkv__rowlabel" x={PKV.X0 - 4} y={pkvY(r) + PKV.CH - 4} textAnchor="end">
            {rowLabel(kind, r)}
          </text>
        ))}
        {GROUPS.map(({ cell, hl }) => {
          const own = rows.flatMap((row, r) => row.map((c, o) => ({ ...c, r, o }))).filter((c) => c.kind === cell);
          if (own.length === 0) return null;
          return (
            <g key={cell} className={`pkv__g pkv__g--${cell}`} data-hl={hl}>
              {own.map((c) => (
                <g key={`${c.r}-${c.o}`} className={`pkv__cell pkv__cell--${cell}`} data-bo={`${c.r}-${c.o}`}>
                  <rect x={pkvX(c.o)} y={pkvY(c.r)} width={PKV.CW} height={PKV.CH} rx={2} />
                  {c.text ? (
                    <text x={pkvX(c.o) + PKV.CW / 2} y={pkvY(c.r) + PKV.CH - 4} textAnchor="middle">
                      {c.text}
                    </text>
                  ) : null}
                </g>
              ))}
            </g>
          );
        })}
        {notes.map((note, r) =>
          note ? (
            <text key={r} className="pkv__note" data-hl={noteHl(note)} x={PKV.NOTE_X} y={pkvY(r) + PKV.CH - 4}>
              {note}
            </text>
          ) : null,
        )}
      </Board>
      <div className="pkv__read mono">
        <p className="pkv__row">
          {'存了 KV 的槽 '}
          <b data-v="kv">{String(kvSlots(kind))}</b>
          {` / ${PKV_BLOCKS * PKV_BLOCK}`}
        </p>
        {kind === 'contiguous' ? (
          <>
            <p className="pkv__row" data-hl="waste">
              {`按最大长度 ${PKV_MAX_LEN} 预留，没用上的 `}
              <b data-v="internal">{String(w.internal)}</b>
              {' 个槽是内部碎片'}
            </p>
            <p className="pkv__row" data-hl="waste">
              {'最后剩 '}
              <b data-v="external">{String(w.external)}</b>
              {` 个槽，放不下下一个要 ${PKV_MAX_LEN} 个槽的请求（外部碎片）`}
            </p>
          </>
        ) : (
          <>
            <p className="pkv__row" data-hl="waste">
              {'每个序列最后一块没填满，空着 '}
              <b data-v="internal">{String(w.internal)}</b>
              {' 个槽'}
            </p>
            <p className="pkv__row">
              {'空闲 '}
              <b data-v="free">{String(freeBlocks(kind))}</b>
              {' 块，哪个序列都能接着用'}
            </p>
          </>
        )}
        <p className="pkv__row">
          {'请求 2 的提示占 '}
          <b data-v="prompt">{String(promptSlots(kind))}</b>
          {' 个槽'}
        </p>
        {kind === 'cow' && a ? (
          <>
            <p className="pkv__row" data-hl="cow">
              {'写时复制 '}
              <b data-v="copies">{String(a.copies.length)}</b>
              {` 次：B 写新 token 之前，先把共用的块 ${a.copies[0][0]} 复制成块 ${a.copies[0][1]}`}
            </p>
            <p className="pkv__row" data-hl="shared">
              {`块 ${a.tables.C[0]} 由 B、C 共用，引用计数 `}
              <b data-v="ref">{String(a.ref[a.tables.C[0]])}</b>
            </p>
          </>
        ) : null}
        {a ? (
          <p className="pkv__row" data-hl="table">
            {'块表 A '}
            <b data-v="ta">{table('A')}</b>
            {' · B '}
            <b data-v="tb">{table('B')}</b>
            {' · C '}
            <b data-v="tc">{table('C')}</b>
          </p>
        ) : null}
      </div>
    </div>
  );
}
```

格子里的数是 token 在自己序列里的位置（0 到 6），所以共用的块 1 里写的是 B、C 共同的提示位置 0 到 3；右边说明每个物理块放的是谁的第几个逻辑块（「B、C 块 0 ×2」是 B 和 C 的逻辑块 0 都指向它、引用计数 2）。请求 A 用主色、请求 2 的 B、C 都用紫色，靠右边的说明和块表区分；共用的块描粗边，复制出来的块用虚线边。

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/paged-attention.test.tsx`
Expected：`Tests  9 passed (9)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- PagedKvPanel（paged-attention 的「图示」：同一批序列的 KV 连续存、分页存、分页加写时复制） ---------- */
.cmp:has(.pkv) .cmp__panels { grid-auto-columns: minmax(0, 1fr); gap: 8px; }
.cmp:has(.pkv) .cmp__arrow { display: none; }
.pkv .viz-svg { max-width: 240px; margin: 6px auto 8px; }
.viz-svg .pkv__head text, .viz-svg .pkv__rowlabel, .viz-svg .pkv__note { font-size: 8.5px; fill: var(--text-2); }
.pkv__cell rect { stroke-width: 1; }
.pkv__cell--a rect { fill: color-mix(in srgb, var(--accent) 22%, var(--surface)); stroke: var(--accent); }
.pkv__cell--r2 rect, .pkv__cell--shared rect, .pkv__cell--copy rect { fill: color-mix(in srgb, var(--viz-latent) 22%, var(--surface)); stroke: var(--viz-latent); }
/* 共用的块描粗边，写时复制出来的块用虚线边 */
.pkv__cell--shared rect { stroke-width: 2; }
.pkv__cell--copy rect { stroke-width: 1.5; stroke-dasharray: 3 1.5; }
.viz-svg .pkv__cell text { font-size: 8.5px; fill: var(--text); }
/* 浪费的槽：分给了序列却没用上的（内部碎片）和谁都用不上的空隙（外部碎片），都要有填充色，指针才落得上去 */
.pkv__cell--waste rect, .pkv__cell--ext rect { fill: var(--warn-bg); stroke: var(--warn-text); stroke-dasharray: 2 1.5; }
.pkv__cell--free rect { fill: var(--surface); stroke: var(--viz-muted); stroke-opacity: 0.6; }
.viz-svg .pkv__note[data-hl-on] { fill: var(--accent); font-weight: 700; }
.pkv__read { margin: 0; font-size: 0.78rem; line-height: 1.7; }
.pkv__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.pkv__read b { color: var(--accent); }
.pkv__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
```

浪费的槽（两类碎片）用 `--warn-bg` 填、`--warn-text` 虚线描边，不是 `fill: none`：联动高亮靠指针落在图元上（D48）。SVG 里的文字只用 `--text`（格子里）、`--text-2`（行名、表头、说明）和 `--accent`（高亮的说明）；格子的底色是主色或紫色和 `--surface` 按 22% 混出来的浅色，字是 `--text`，本计划不加新的文字和背景组合，`tests/unit/contrast.test.ts` 不用改。SVG 里的标签在 Task 6 的 E2E 里用 `getComputedTextLength()` 量（D43）。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/paged-attention.test.tsx`，看到失败后恢复（先把要改的文件 `cp` 到 `.superpowers/sdd/8a-logs/`，看完 `cp` 回来，再 `cmp` 确认一样）：
1. 不做写时复制：`src/lib/paged-attention.ts` 的 `      if (ref[last] > 1) {` 改成 `      if (ref[last] < 1) {`：`5 failed`（B 直接写进共用的块 2，C 的那一份被改掉）。
2. 复制以后原块的引用计数不减：`        ref[last] -= 1;` 改成 `        ref[last] -= 0;`：`4 failed`（块 2 还是 2，C 写的时候又复制了一次）。
3. fork 不加引用计数：`    for (const b of tables[child]) ref[b] += 1;` 改成 `    for (const b of tables[child]) ref[b] += 0;`：`5 failed`。
4. 分块按 $\lfloor L/B \rfloor + 1$：`    tables[s] = Array.from({ length: Math.ceil(n / PKV_BLOCK) }, take);` 改成 `    tables[s] = Array.from({ length: Math.floor(n / PKV_BLOCK) + 1 }, take);`：`7 failed`（A 的 4 个 token 占了 2 块）。
5. 新块分早了一个 token：`    if (lens[s] % PKV_BLOCK === 0) t.push(take());` 改成 `    if (lens[s] % PKV_BLOCK === PKV_BLOCK - 1) t.push(take());`：`7 failed`。
6. 提示占的槽不算共用：`  return slots.size;` 改成 `  return 2 * PKV_PROMPT_2;`：`2 failed`。
7. 连续做法每个序列多算一个 token：`p < PKV_LEN ? { kind: s === 'A' ? 'a' : 'r2', text: String(p) }` 改成 `p <= PKV_LEN ? { kind: s === 'A' ? 'a' : 'r2', text: String(p) }`：`3 failed`。
8. 复制出来的块不单独标出：`      const own: PkvCell = a.ref[b] > 1 ? 'shared' : copied.has(b) ? 'copy' : s === 'A' ? 'a' : 'r2';` 改成 `      const own: PkvCell = a.ref[b] > 1 ? 'shared' : s === 'A' ? 'a' : 'r2';`：`2 failed`。
9. 复制出来的块不联动：`src/components/viz/PagedKvPanel.tsx` 的 `  { cell: 'copy', hl: 'cow' },` 改成 `  { cell: 'copy' },`：`1 failed`。
10. 外部碎片不联动：`  { cell: 'ext', hl: 'waste' },` 改成 `  { cell: 'ext' },`：`1 failed`。
11. 复制块的说明不联动：`const noteHl = (note: string): string | undefined => (note.includes('×') ? 'shared' : note.includes('复制') ? 'cow' : undefined);` 改成 `const noteHl = (note: string): string | undefined => (note.includes('×') ? 'shared' : undefined);`：`1 failed`。

第 1、2、3、4、5 条和 Task 6 的 Python 一侧第 3、5、6、1、2 条是同一个错误，两边都抓得住。

- [ ] **Step 8: README**

`README.md`，图组件清单，在 `MlpBackpropStepper` 那一条前面（Task 3 加的 `FlashAttentionStepper` 那一条后面）：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `PagedKvPanel`（paged-attention，`kind`：`contiguous` / `paged` / `cow`，静态）：Compare 面板，同一批序列的 KV cache 放进 8 块 × 4 槽的显存（示意）：请求 A（提示 4 个 token，生成 3 个）和请求 2 并行采样出的两个序列 B、C（提示 6 个 token，各生成 1 个），三个序列都停在 7 个 token。连续做法每个序列按最大长度 10 预留，没用上的 9 个槽是内部碎片、最后剩的 2 个槽是外部碎片；分页按需一块一块地分，只有每个序列最后一块空着 1 个槽，块表 A 0、5 · B 1、2 · C 3、4；分页加写时复制时 C 从 B fork，块 1 由 B、C 共用（引用计数 2），B 写新 token 之前把共用的块 2 复制成块 4，块表 A 0、3 · B 1、4 · C 1、2，请求 2 的提示从 12 个槽降到 8 个。格子里的数是 token 在自己序列里的位置，右边写每个物理块放的是谁的第几个逻辑块；数据和几何在 `src/lib/paged-attention.ts`，和 `solutions/inference/paged_attention.py` 的 `BlockAllocator` 走同一串事件时块表一样。联动 key：`waste`（浪费的槽和读数里碎片的几行，连维度表的「浪费来源」一列，没有代码）、`table`（块表那一行）、`shared`（共用的块、它的说明和引用计数那一行）、`cow`（复制出来的块、它的说明和写时复制那一行）。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  87 passed (87)`、`Tests  642 passed (642)`；pytest `434 passed`；`64 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`821 passed`、`11 skipped`（这个任务只加单元测试）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/paged-attention.ts src/components/viz/PagedKvPanel.tsx tests/unit/paged-attention.test.tsx src/styles/viz.css README.md
git commit -m "feat: PagedKvPanel for paged-attention (the same three 7-token sequences in 8 blocks of 4 slots: contiguous reservation by the maximum length with internal and external fragments, paging with one free slot per sequence and its block tables, and paging with copy-on-write where a forked sample shares the full prompt block and the first writer copies the partial one)"
```

---

### Task 6: paged-attention 知识点（KV 块分配器和按块表读 K、V 的 decode attention 的 NumPy 解法 + 页面 + E2E），inference 模块的第三页；从 prefill-decode、flash-attention 指过来

**推荐模型：** standard（内容照抄；两页各加一句和 `related`）

**Files:**
- Create: `solutions/inference/paged_attention.py`、`solutions/inference/test_paged_attention.py`、`tests/e2e/paged-attention.spec.ts`、`src/content/topics/inference/paged-attention.mdx`
- Modify: `src/content/topics/inference/prefill-decode.mdx`（`related` 和一句）、`src/content/topics/inference/flash-attention.mdx`（`related` 和一句）、`tests/e2e/prefill-decode.spec.ts`、`tests/e2e/flash-attention.spec.ts`（`#related` 的断言）、`README.md`（联动 key、现有的解法）

**Interfaces:**
- Consumes：Task 5 的 `PagedKvPanel`（静态，不加 `client:` 指令）、它的联动 key `waste`、`table`、`shared`、`cow`、读数 `b[data-v]` 和类名（见 Task 5 的 Produces）；`solutions/transformer/attention_basics.py` 的 `sdpa(q, k, v, mask=None)`；Task 2 的页面 `inference/prefill-decode`（`related: [flash-attention]`）、Task 4 的页面 `inference/flash-attention`（`related: [prefill-decode]`）。
- Produces：
  - `BlockAllocator(num_blocks, block_size, d)`：`allocate(seq, k, v)`（prefill，`k`、`v` 是 `(L, d)`）、`append_token(seq, k_t, v_t)`（decode，`k_t`、`v_t` 是 `(d,)`）、`fork(parent, child)`、`free(seq)`；属性 `k_pool`、`v_pool`（`(num_blocks, block_size, d)`）、`free_blocks`（空闲块号的列表，从前往后取）、`ref`（每个物理块的引用计数）、`tables`（序列名 → 块表）、`lens`（序列名 → token 数）；块用完时 `_take` 抛 `MemoryError`。
  - `paged_attention(q, k_pool, v_pool, block_table, seq_len)` → 和 `sdpa(q, k, v)` 一样形状的输出（`q` 是 `(T, d)`，decode 时 `T = 1`）。
  - 页面 `inference/paged-attention`（标题「PagedAttention：分页的 KV cache、块表与写时复制」），题目 id：`paged-waste`（概念）、`paged-block-table`（计算）、`paged-compare`（对比）、`paged-preempt`（开放）、`paged-code`（手撕）。`related: [prefill-decode, flash-attention]`。
  - `@hl` 行：`cow`（`append_token` 里复制块的一行）、`shared`（`fork` 里引用计数加 1 的一行）、`table`（`paged_attention` 里按块表取 K 的一行）。`waste` 没有代码行。
  - prefill-decode 的 `related` 变成 `[flash-attention, paged-attention]`，flash-attention 的变成 `[prefill-decode, paged-attention]`：三页两两互链。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/inference/test_paged_attention.py`：

```python
import numpy as np
import pytest

from attention_basics import sdpa
from paged_attention import BlockAllocator, paged_attention

D = 3


def kv(n, seed):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, D)), rng.standard_normal((n, D))


@pytest.mark.parametrize("L", range(1, 10))
def test_a_prompt_of_L_tokens_takes_ceil_L_over_B_blocks(L):
    a = BlockAllocator(8, 4, D)
    a.allocate("s", *kv(L, 0))
    assert len(a.tables["s"]) == -(-L // 4)
    assert len(a.free_blocks) == 8 - -(-L // 4)
    # 再生成到 9 个 token：块数一直是 ⌈长度 / B⌉
    for t in range(L, 9):
        a.append_token("s", *kv(1, t))
        assert len(a.tables["s"]) == -(-(t + 1) // 4)


def test_fork_shares_every_block_and_only_bumps_the_refcounts():
    a = BlockAllocator(8, 4, D)
    a.allocate("B", *kv(6, 0))
    pool = a.k_pool.copy()
    a.fork("B", "C")
    assert a.tables["C"] == a.tables["B"] == [0, 1]
    assert a.tables["C"] is not a.tables["B"]
    assert a.ref[:2] == [2, 2] and a.lens["C"] == 6
    assert len(a.free_blocks) == 6
    np.testing.assert_array_equal(a.k_pool, pool)


def test_a_write_copies_only_the_last_partial_block_and_the_second_writer_writes_in_place():
    a = BlockAllocator(8, 4, D)
    k, v = kv(6, 0)
    a.allocate("B", k, v)
    a.fork("B", "C")
    kb, vb = kv(1, 1)
    a.append_token("B", kb[0], vb[0])
    # B 的最后一块是复制出来的块 2：前两个槽是提示的第 4、5 个 token，第 3 个槽是新 token
    assert a.tables["B"] == [0, 2] and a.tables["C"] == [0, 1]
    assert a.ref[:3] == [2, 1, 1]
    np.testing.assert_array_equal(a.k_pool[2, :2], k[4:6])
    np.testing.assert_array_equal(a.k_pool[2, 2], kb[0])
    # C 那一份没被改：块 1 的第 3 个槽还是空的
    np.testing.assert_array_equal(a.k_pool[1, :2], k[4:6])
    np.testing.assert_array_equal(a.k_pool[1, 2], np.zeros(D))
    kc, vc = kv(1, 2)
    a.append_token("C", kc[0], vc[0])
    assert a.tables["C"] == [0, 1] and len(a.free_blocks) == 5
    np.testing.assert_array_equal(a.k_pool[1, 2], kc[0])


def test_a_full_last_block_is_never_copied():
    a = BlockAllocator(8, 4, D)
    a.allocate("B", *kv(8, 0))
    a.fork("B", "C")
    a.append_token("B", *[x[0] for x in kv(1, 1)])
    a.append_token("C", *[x[0] for x in kv(1, 2)])
    # 两个序列各分一个新块，前两块一直共用
    assert a.tables["B"] == [0, 1, 2] and a.tables["C"] == [0, 1, 3]
    assert a.ref[:4] == [2, 2, 1, 1]


def test_freeing_returns_a_block_only_when_its_refcount_reaches_zero():
    a = BlockAllocator(8, 4, D)
    a.allocate("B", *kv(6, 0))
    a.fork("B", "C")
    a.append_token("B", *[x[0] for x in kv(1, 1)])
    a.free("C")
    assert a.ref[:3] == [1, 0, 1]
    assert sorted(a.free_blocks) == [1, 3, 4, 5, 6, 7]
    a.free("B")
    assert a.ref == [0] * 8 and sorted(a.free_blocks) == list(range(8))
    assert a.tables == {} and a.lens == {}


def test_running_out_of_blocks_raises():
    a = BlockAllocator(2, 4, D)
    a.allocate("s", *kv(8, 0))
    with pytest.raises(MemoryError):
        a.append_token("s", *[x[0] for x in kv(1, 1)])


def test_paged_attention_equals_attention_over_the_contiguous_cache():
    # 两个请求交错地 prefill、fork、decode，另一个序列 X 中途结束，空出来的块后来又分出去，块表里的块号不按顺序；
    # 每个序列另外按顺序记一份连续的 K、V
    a = BlockAllocator(10, 4, D)
    a.allocate("X", *kv(8, 9))
    seqs = {"A": kv(5, 0), "B": kv(6, 1)}
    for s, (k, v) in seqs.items():
        a.allocate(s, k, v)
    a.fork("B", "C")
    seqs["C"] = tuple(x.copy() for x in seqs["B"])
    for step in range(7):
        for s in "ABC":
            k_t, v_t = kv(1, 100 + 10 * step + ord(s))
            a.append_token(s, k_t[0], v_t[0])
            seqs[s] = (np.vstack([seqs[s][0], k_t]), np.vstack([seqs[s][1], v_t]))
        if step == 0:
            a.free("X")
    assert a.tables == {"A": [2, 3, 9], "B": [4, 6, 7, 0], "C": [4, 5, 8, 1]}
    q = np.random.default_rng(7).standard_normal((1, D))
    for s, (k, v) in seqs.items():
        out = paged_attention(q, a.k_pool, a.v_pool, a.tables[s], a.lens[s])
        np.testing.assert_allclose(out, sdpa(q, k, v), atol=1e-12)


def figure_events(share):
    # paged-attention 页的图：A 提示 4 个 token、B 提示 6 个；C 从 B fork（share）或自己 prefill 一份；A、B、C 各生成 1 个，A 再生成 2 个
    a = BlockAllocator(8, 4, D)
    a.allocate("A", *kv(4, 0))
    a.allocate("B", *kv(6, 1))
    if share:
        a.fork("B", "C")
    else:
        a.allocate("C", *kv(6, 1))
    for s in "ABCAA":
        a.append_token(s, *[x[0] for x in kv(1, 2)])
    return a


def test_the_figure_block_tables():
    a = figure_events(False)
    assert a.tables == {"A": [0, 5], "B": [1, 2], "C": [3, 4]}
    a = figure_events(True)
    assert a.tables == {"A": [0, 3], "B": [1, 4], "C": [1, 2]}
    assert a.ref == [1, 2, 1, 1, 1, 0, 0, 0]
    assert a.lens == {"A": 7, "B": 7, "C": 7}
```

测试为什么这样写：
- 块数参数化了 $L = 1$ 到 9（块长 4）：$L = 4$、8 正好是块长的倍数，写成 $\lfloor L/B \rfloor + 1$ 只在这两个长度上多分一块。
- 写时复制那条分两步断言：B 先写，只复制没填满的那一块、原块引用计数从 2 减到 1、B 的数据进了新块而 C 的那一份没变；C 再写，直接写进原块、不再复制。另一条让提示正好填满 2 块，fork 以后两个序列各自分新块，一块都不复制。
- 「分页的 attention 和连续的一样」那条：每个序列另外按顺序记一份连续的 K、V，和 `sdpa` 比。只有两三个序列、从空池开始分时，块号总是从小到大，「按块号排序再取」的错误实现也能对；所以先让一个 8 个 token 的序列 X 占住 2 块、第一步 decode 之后释放，空出来的块 0、1 后来分给 B、C，块表变成 `[4, 6, 7, 0]` 这样不按顺序的。
- 图里的块表用 Task 5 的同一串事件（A 提示 4 个、B 提示 6 个；C 从 B fork 或自己 prefill；然后 A、B、C、A、A 各追加一个 token），得到和图一样的块表和引用计数。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/inference/test_paged_attention.py`
Expected：`1 error`，收集时 `ModuleNotFoundError: No module named 'paged_attention'`。

- [ ] **Step 3: 实现**

新建 `solutions/inference/paged_attention.py`：

```python
"""PagedAttention 的 KV 块分配器和按块表读 K、V 的 decode attention，单头，NumPy。
显存切成大小相同的物理块，每块放 block_size 个 token 的 K、V；每个序列有一张块表，第 j 项是它第 j 个逻辑块所在的物理块。
fork 让子序列照抄块表、引用计数加 1；往引用计数大于 1 的块里写之前先复制一份（写时复制）。
paged-attention 页的图走的是同一串事件，块表和图里一样。"""
import numpy as np

from attention_basics import sdpa


# @region:main
class BlockAllocator:
    def __init__(self, num_blocks, block_size, d):
        # @step:1 显存切成 num_blocks 个物理块，K、V 各一个池；空闲块按编号从小到大取
        self.block_size = block_size
        self.k_pool = np.zeros((num_blocks, block_size, d))
        self.v_pool = np.zeros((num_blocks, block_size, d))
        self.free_blocks = list(range(num_blocks))
        self.ref = [0] * num_blocks
        self.tables = {}
        self.lens = {}

    def _take(self):
        if not self.free_blocks:
            raise MemoryError("out of KV blocks")  # 真实系统在这里抢占：换出到 CPU 或丢掉以后重算
        b = self.free_blocks.pop(0)
        self.ref[b] = 1
        return b

    def _write(self, seq, k_t, v_t):
        b = self.tables[seq][self.lens[seq] // self.block_size]
        o = self.lens[seq] % self.block_size
        self.k_pool[b, o], self.v_pool[b, o] = k_t, v_t
        self.lens[seq] += 1

    def allocate(self, seq, k, v):
        # @step:2 prefill：提示的 L 个 token 占 ⌈L / B⌉ 块，最后一块没填满的槽留给以后的 token
        self.tables[seq] = [self._take() for _ in range(-(-len(k) // self.block_size))]
        self.lens[seq] = 0
        for k_t, v_t in zip(k, v):
            self._write(seq, k_t, v_t)

    def append_token(self, seq, k_t, v_t):
        # @step:3 decode：最后一块满了才分新块；最后一块还被别的序列共用时，先复制一份再写
        table = self.tables[seq]
        if self.lens[seq] % self.block_size == 0:
            table.append(self._take())
        elif self.ref[table[-1]] > 1:
            # ⚠️ 只复制这一块：前面填满的块以后不会再写，一直共用；原来的块引用计数减 1，另一个序列再写时直接写
            new = self._take()
            self.k_pool[new], self.v_pool[new] = self.k_pool[table[-1]], self.v_pool[table[-1]]  # @hl:cow
            self.ref[table[-1]] -= 1
            table[-1] = new
        self._write(seq, k_t, v_t)

    def fork(self, parent, child):
        # @step:4 并行采样、beam search：子序列照抄父序列的块表，块不复制，引用计数加 1
        self.tables[child] = list(self.tables[parent])
        self.lens[child] = self.lens[parent]
        for b in self.tables[child]:
            self.ref[b] += 1  # @hl:shared

    def free(self, seq):
        # @step:5 序列结束：每块引用计数减 1，减到 0 的块回到空闲列表
        for b in self.tables.pop(seq):
            self.ref[b] -= 1
            if self.ref[b] == 0:
                self.free_blocks.append(b)
        del self.lens[seq]


def paged_attention(q, k_pool, v_pool, block_table, seq_len):
    # @step:6 decode：按块表把这个序列的 K、V 一块一块取出来，只要前 seq_len 个 token，结果和连续存放时一样
    k = k_pool[block_table].reshape(-1, k_pool.shape[-1])[:seq_len]  # @hl:table
    v = v_pool[block_table].reshape(-1, v_pool.shape[-1])[:seq_len]
    # 💡 真实的 kernel 不拼出连续的 K、V，而是按块表直接去读每一块（2309.06180 §5.1 让一个 warp 读一块）
    return sdpa(q, k, v)
# @endregion
```

`append_token` 先判断最后一块满没满（长度是块长的倍数），满了就分新块；没满时才看它是不是还被别的序列共用，所以填满的共用块永远不会被复制。`free_blocks.pop(0)` 让空闲块按编号从小到大取，和图里的块号一致。区域里 6 个 `@step`、1 个 ⚠️、1 个 💡、3 个 `@hl`，E2E 逐个数。

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm run test:py -- solutions/inference/test_paged_attention.py`
Expected：`16 passed`。

Run: `npm run test:py`
Expected：`450 passed`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

先执行 `find solutions -name __pycache__ -prune -exec rm -rf {} +`。改之前 `cp solutions/inference/paged_attention.py .superpowers/sdd/8a-logs/paged_attention.py.bak`。每次只做一处改动（原文在文件里恰好出现一次），跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/inference/test_paged_attention.py -o addopts=`，看完 `cp .superpowers/sdd/8a-logs/paged_attention.py.bak solutions/inference/paged_attention.py` 改回去：
1. 块数按 $\lfloor L/B \rfloor + 1$：把 `        self.tables[seq] = [self._take() for _ in range(-(-len(k) // self.block_size))]` 改成 `        self.tables[seq] = [self._take() for _ in range(len(k) // self.block_size + 1)]`。Expected：`6 failed, 10 passed`（块数的 `[4]`、`[8]`，满块不复制、块用完报错、和连续的一样、图里的块表）。
2. 新块分早了一个 token：把 `        if self.lens[seq] % self.block_size == 0:` 改成 `        if self.lens[seq] % self.block_size == self.block_size - 1:`。Expected：`12 failed, 4 passed`。
3. 引用计数是 2 时不复制：把 `        elif self.ref[table[-1]] > 1:` 改成 `        elif self.ref[table[-1]] > 2:`。Expected：`4 failed, 12 passed`（写时复制、释放、和连续的一样、图里的块表；B 直接写进共用的块，C 的那一份被改掉）。
4. 换了块却没复制数据：把 `            self.k_pool[new], self.v_pool[new] = self.k_pool[table[-1]], self.v_pool[table[-1]]  # @hl:cow` 改成 `            pass  # @hl:cow`。Expected：`2 failed, 14 passed`（写时复制那条比了新块里的数据，和连续的一样那条比了 attention 的输出；块表都对，只数块号抓不住）。
5. 复制以后原块的引用计数不减：把 `            self.ref[table[-1]] -= 1` 那一行改成 `            pass`。Expected：`4 failed, 12 passed`（C 再写时又复制了一次）。
6. fork 不加引用计数：把 `            self.ref[b] += 1  # @hl:shared` 改成 `            pass  # @hl:shared`。Expected：`6 failed, 10 passed`。
7. fork 和父序列共用同一个块表列表：把 `        self.tables[child] = list(self.tables[parent])` 改成 `        self.tables[child] = self.tables[parent]`。Expected：`6 failed, 10 passed`（一个序列追加块，另一个也跟着变）。
8. 释放时不看引用计数：把 `            if self.ref[b] == 0:` 改成 `            if True:`。Expected：`1 failed, 15 passed`（`test_freeing_returns_a_block_only_when_its_refcount_reaches_zero`）。
9. 不截到 `seq_len`：把 `    k = k_pool[block_table].reshape(-1, k_pool.shape[-1])[:seq_len]  # @hl:table` 改成 `    k = k_pool[block_table].reshape(-1, k_pool.shape[-1])  # @hl:table`。Expected：`1 failed, 15 passed`（`test_paged_attention_equals_attention_over_the_contiguous_cache`；最后一块没填满的槽是 0，混进了 softmax）。
10. 按块号排序再取：把 `    k = k_pool[block_table].reshape(-1, k_pool.shape[-1])[:seq_len]  # @hl:table` 改成 `    k = k_pool[sorted(block_table)].reshape(-1, k_pool.shape[-1])[:seq_len]  # @hl:table`。Expected：`1 failed, 15 passed`（同上一条；靠中途释放的序列 X 让块号不按顺序）。

第 1、2、3、5、6 条和 Task 5 的 TS 一侧第 4、5、1、2、3 条是同一个错误，两边都抓得住。

恢复后 `cmp .superpowers/sdd/8a-logs/paged_attention.py.bak solutions/inference/paged_attention.py` 没有输出，再跑一次，`16 passed`。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/paged-attention.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'inference/paged-attention/';
const TITLE = 'PagedAttention：分页的 KV cache、块表与写时复制';
const CODE = 'figure.ac';
const NAMES = ['连续', '分页', '分页 + 写时复制'];
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

/**
 * D43：按实际渲染的字宽量（viewBox 宽 200）。格子宽 20，格子里的数和表头的数每边至少留 1.5；
 * 行名右对齐在 x = 32，左边留 3；右边的说明从 x = 128 起，到画布右边留 3。
 */
async function expectLabelsFit(fig: Locator) {
  const m = await fig.evaluate((root) => {
    const len = (t: Element) => (t as SVGTextContentElement).getComputedTextLength();
    const all = (sel: string, room: (t: Element) => number) => [...root.querySelectorAll(sel)].map((t) => ({ label: t.textContent, len: len(t), room: room(t) }));
    return [
      ...all('.pkv__cell text', () => 20 - 3),
      ...all('.pkv__rowlabel', () => 32 - 3),
      ...all('.pkv__head text', (t) => (t.textContent === '槽' ? 32 - 3 : t.textContent === '存的是' ? 200 - 128 - 3 : 20 - 3)),
      ...all('.pkv__note', () => 200 - 128 - 3),
    ];
  });
  expect(m.length).toBe(39 + 43 + 39);
  for (const x of m) expect(x.len, `"${x.label}"`).toBeLessThanOrEqual(x.room);
}

test('the three panels: 21, 21 and 17 slots hold KV; 11, 3 and 3 slots wasted; the block tables and what each block holds', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(NAMES);
  for (const [name, a, r2, shared, copy, waste, ext, free, kv, prompt] of [
    ['连续', 7, 14, 0, 0, 9, 2, 0, '21', '12'],
    ['分页', 7, 14, 0, 0, 3, 0, 8, '21', '12'],
    ['分页 + 写时复制', 7, 3, 4, 3, 3, 0, 12, '17', '8'],
  ] as const) {
    const p = panel(page, name);
    for (const [cls, n] of [['a', a], ['r2', r2], ['shared', shared], ['copy', copy], ['waste', waste], ['ext', ext], ['free', free]] as const) {
      await expect(p.locator(`.pkv__cell--${cls}`), `${name} ${cls}`).toHaveCount(n);
    }
    await expect(p.locator('.pkv__rowlabel'), name).toHaveCount(8);
    await expect(p.locator('[data-v="kv"]'), name).toHaveText(kv);
    await expect(p.locator('[data-v="prompt"]'), name).toHaveText(prompt);
  }
  const c = panel(page, '连续');
  await expect(c.locator('[data-v="internal"]')).toHaveText('9');
  await expect(c.locator('[data-v="external"]')).toHaveText('2');
  await expect(c.locator('.pkv__rowlabel')).toHaveText(['槽 0', '槽 4', '槽 8', '槽 12', '槽 16', '槽 20', '槽 24', '槽 28']);
  await expect(c.locator('.pkv__note')).toHaveText(['A 预留 10 槽', 'B 预留 10 槽', 'C 预留 10 槽', '剩 2 槽']);
  await expect(c.locator('[data-hl="table"]')).toHaveCount(0);
  const p = panel(page, '分页');
  await expect(p.locator('[data-v="internal"]')).toHaveText('3');
  await expect(p.locator('[data-v="free"]')).toHaveText('2');
  await expect(p.locator('[data-v="ta"], [data-v="tb"], [data-v="tc"]')).toHaveText(['0、5', '1、2', '3、4']);
  await expect(p.locator('.pkv__note')).toHaveText(['A 块 0', 'B 块 0', 'B 块 1', 'C 块 0', 'C 块 1', 'A 块 1', '空闲', '空闲']);
  const w = panel(page, '分页 + 写时复制');
  await expect(w.locator('[data-v="free"]')).toHaveText('3');
  await expect(w.locator('[data-v="copies"]')).toHaveText('1');
  await expect(w.locator('[data-v="ref"]')).toHaveText('2');
  await expect(w.locator('[data-v="ta"], [data-v="tb"], [data-v="tc"]')).toHaveText(['0、3', '1、4', '1、2']);
  await expect(w.locator('.pkv__note')).toHaveText(['A 块 0', 'B、C 块 0 ×2', 'C 块 1', 'A 块 1', 'B 块 1（复制）', '空闲', '空闲', '空闲']);
  // 共用的块 1 里是 B、C 共同的提示位置 0 到 3；复制出来的块 4 是 B 的位置 4 到 6
  await expect(w.locator('.pkv__cell--shared text')).toHaveText(['0', '1', '2', '3']);
  await expect(w.locator('.pkv__cell--copy text')).toHaveText(['4', '5', '6']);
  const blocks = (cls: string) => w.locator(`.pkv__cell--${cls}`).evaluateAll((els) => [...new Set(els.map((el) => el.getAttribute('data-bo')!.split('-')[0]))]);
  expect(await blocks('shared')).toEqual(['1']);
  expect(await blocks('copy')).toEqual(['4']);
  await expect(page.locator('figure.cmp thead th')).toHaveText(['做法', '浪费来源', '能否共享', 'kernel 是否要改', '分配粒度']);
  await expect(page.locator('figure.cmp tbody th')).toHaveText(NAMES);
});

test('pointing at a wasted slot, the shared block, the copied block or a block table lights the same thing, its column and its line of code', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  await point(panel(page, '连续').locator('.pkv__cell--ext').first(), mobile);
  // 三个面板的碎片格子和读数（4 + 2 + 2），维度表的「浪费来源」一列（表头和三格），没有代码
  await expect(page.locator('.pkv__g[data-hl-on]')).toHaveCount(4);
  await expect(page.locator('.pkv__row[data-hl-on]')).toHaveCount(4);
  await expect(page.locator('figure.cmp .cmp__table [data-hl-on]')).toHaveCount(4);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toHaveCount(0);
  await expect(page.locator('[data-hl-on]')).toHaveCount(12);
  await point(panel(page, '分页 + 写时复制').locator('.pkv__cell--shared').first(), mobile);
  // 共用的块、它的说明、引用计数那一行、「能否共享」一列和 fork 里引用计数加 1 的一行
  await expect(page.locator('.pkv__note[data-hl-on]')).toHaveText(['B、C 块 0 ×2']);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('self.ref[b] += 1');
  await expect(page.locator('[data-hl-on]')).toHaveCount(8);
  await point(panel(page, '分页 + 写时复制').locator('.pkv__cell--copy').first(), mobile);
  await expect(page.locator('.pkv__note[data-hl-on]')).toHaveText(['B 块 1（复制）']);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('self.k_pool[new], self.v_pool[new] = self.k_pool[table[-1]], self.v_pool[table[-1]]');
  await expect(page.locator('[data-hl-on]')).toHaveCount(4);
  await point(panel(page, '分页').locator('.pkv__row[data-hl="table"]'), mobile);
  // 两个分页面板的块表、「kernel 是否要改」一列和按块表取 K 的一行
  await expect(page.locator('.pkv__row[data-hl-on]')).toHaveCount(2);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('k = k_pool[block_table]');
  await expect(page.locator('[data-hl-on]')).toHaveCount(7);
});

test('each linked line of the code lights its blocks, readouts and column', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const code = page.locator(CODE);
  for (const [key, text, n] of [
    ['cow', 'self.k_pool[new], self.v_pool[new] = self.k_pool[table[-1]], self.v_pool[table[-1]]', 4],
    ['shared', 'self.ref[b] += 1', 8],
    ['table', 'k = k_pool[block_table].reshape(-1, k_pool.shape[-1])[:seq_len]', 7],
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
  await expect(code.locator('.ac__file')).toHaveText('solutions/inference/paged_attention.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('class BlockAllocator:');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 6 个 @step，加上第 1 步之前的 class 和 __init__ 两行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  for (const title of ['Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT', 'FlashAttention 1/2/3：分块、online softmax 与 split-KV']) {
    await expect(page.locator('.article'), title).toContainText(`「${title}」那一页`);
  }
});

test('the wasted slots keep the warning fill and stroke, the free blocks the surface, and the readouts the accent in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const rect = (name: string, cls: string, prop: 'fill' | 'stroke') =>
    panel(page, name).locator(`.pkv__cell--${cls} rect`).first().evaluate((el, p) => getComputedStyle(el)[p], prop);
  const warnBg = await tokenColor(page, '--warn-bg');
  const warnText = await tokenColor(page, '--warn-text');
  for (const [name, cls] of [['连续', 'waste'], ['连续', 'ext'], ['分页', 'waste']] as const) {
    expect(await rect(name, cls, 'fill'), `${name} ${cls}`).toBe(warnBg);
    expect(await rect(name, cls, 'stroke'), `${name} ${cls}`).toBe(warnText);
  }
  expect(await rect('分页', 'free', 'fill')).toBe(await tokenColor(page, '--surface'));
  const accent = await tokenColor(page, '--accent');
  for (const name of NAMES) {
    expect(await panel(page, name).locator('[data-v="kv"]').evaluate((el) => getComputedStyle(el).color), name).toBe(accent);
  }
  expect(await panel(page, '分页').locator('.pkv__cell--a text').first().evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--text'));
});

test('the panels sit side by side on desktop and stack on mobile, with no arrows, and the labels and figures fit', async ({ page }, info) => {
  await page.goto(URL);
  const boxes = [];
  for (const name of NAMES) boxes.push((await panel(page, name).locator('.cmp__panel').boundingBox())!);
  const [a, b, c] = boxes;
  if (info.project.name === 'mobile') {
    expect(b.y).toBeGreaterThan(a.y + a.height - 1);
    expect(c.y).toBeGreaterThan(b.y + b.height - 1);
  } else {
    expect(Math.abs(b.y - a.y)).toBeLessThan(1);
    expect(Math.abs(c.y - a.y)).toBeLessThan(1);
  }
  expect(Math.abs(b.width - a.width)).toBeLessThan(1);
  expect(Math.abs(c.width - a.width)).toBeLessThan(1);
  for (const arrow of await page.locator('figure.cmp .cmp__arrow').all()) await expect(arrow).toBeHidden();
  await expectLabelsFit(page.locator('figure.cmp'));
  await expectFiguresFit(page);
});

test('prefill-decode and flash-attention point here, and the three inference pages link each other', async ({ page }) => {
  await page.goto(URL);
  const others = ['inference/prefill-decode', 'inference/flash-attention'];
  await expect(page.locator('#related a')).toHaveCount(others.length);
  for (const other of others) {
    await expect(page.locator(`#related a[href$="${other}/"]`), other).toHaveCount(1);
    await page.goto(`${other}/`);
    await expect(page.locator('#related a[href$="inference/paged-attention/"]'), other).toHaveCount(1);
    await expect(page.locator('.article'), other).toContainText(`「${TITLE}」那一页`);
    await page.goto(URL);
  }
});

test('the inference module lists paged-attention third, with code', async ({ page }) => {
  await page.goto('inference/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids).toEqual(['prefill-decode', 'flash-attention', 'paged-attention']);
  await expect(page.locator('article[data-topic="paged-attention"]')).toContainText('5 道面试题 · 含手撕');
});
```

三个面板的格子按类数、读数和块表按值断言（和 Task 5 的单元测试是同一组数，这里断言的是页面上渲染出来的）；联动高亮断言每个 key 亮几个元素：`waste` 12 个（三个面板的碎片格子 4 组、读数 4 行、维度表的一列 4 格，没有代码）、`shared` 8 个、`cow` 4 个、`table` 7 个，从图上指和从代码行指各断言一次。`expectLabelsFit` 按每类标签的实际空间量 `getComputedTextLength()`（D43）；碎片的格子用 `point` 指上去也要联动，说明它不是 `fill: none`（D48）。

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/paged-attention.spec.ts`
Expected：`64 page(s) built`；`16 failed`（页面还不存在）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 8: 写页面**

新建 `src/content/topics/inference/paged-attention.mdx`：

````mdx
---
title: PagedAttention：分页的 KV cache、块表与写时复制
module: inference
order: 3
summary: '以前的推理系统给每个请求按最大长度预留一段连续的显存放 KV cache，没用上的槽和请求之间的空隙都浪费了，batch 因此开不大。PagedAttention 把 KV cache 切成固定大小的块，按需一块一块地分，块在显存里不用连续，每个序列靠一张块表找到自己的块；每个请求最多浪费一块。块可以被多个序列共用，靠引用计数管理，往共用的块里写之前先复制一份。代价是 attention 的 kernel 要改成按块表读 K、V'
keyPoints:
  - '连续预分配的浪费：vLLM 的论文（2309.06180）把它分成三类，为以后的 token 预留的槽、按最大长度多留而永远用不上的内部碎片、请求之间放不下新请求的外部碎片。论文在作者自己实现的三种 Orca 预分配做法上测到，KV cache 的显存只有 20.4% 到 38.2% 真正存着 token 的状态'
  - '分页：每块放 $B$ 个 token 的 K、V（vLLM 默认 $B = 16$），长 $L$ 的序列占 $\lceil L / B \rceil$ 块，前面的块都满了才分新块，所以每个序列最多浪费最后一块里的 $B - 1$ 个槽；块大小都一样，外部碎片没有了。块表记每个逻辑块放在哪个物理块、填了几个'
  - 'kernel 要改：2309.06180 把 FasterTransformer 的 attention kernel 改成按块表读 K、V，一个 warp 读一块；论文测到 attention kernel 的延迟比 FasterTransformer 高 20% 到 26%（上下文 64 到 256）。论文的实现里 prefill 仍用普通的 attention kernel，PagedAttention 用在 decode'
  - '共享和写时复制：并行采样、beam search 的多个序列可以共用提示的块，每个物理块记引用计数；往引用计数大于 1 的块里写之前先复制这一块，前面填满的块一直共用。2309.06180 在 `OPT-13B`、Alpaca 上测到并行采样省 6.1% 到 9.8% 的块、beam search 省 37.6% 到 55.2%'
  - '吞吐：2309.06180 的摘要说在同样的延迟下吞吐是当时最好的系统（FasterTransformer 和 Orca）的 2 到 4 倍；正文按相近的归一化延迟下能撑住的请求率比，ShareGPT 上是作者实现的 Orca (Oracle) 的 1.7 到 2.7 倍、FasterTransformer 的最多 22 倍，Alpaca 上基本采样只有 1.3 倍'
stats:
  - { value: "20.4% 到 38.2%", label: "2309.06180 测的三种预分配做法（作者自己实现的 Orca）里，KV cache 显存真正存着 token 状态的比例" }
  - { value: "1 块", label: "vLLM 每个请求最多浪费一块：块从左往右填，前面的块都满了才分新块" }
  - { value: "16", label: "vLLM 默认的块长（每块几个 token）；论文在 ShareGPT 上测到 16 到 128 最好，Alpaca 上 16 和 32 最好" }
questions:
  - id: paged-waste
    type: 概念
    q: 以前的推理系统怎样给 KV cache 分显存，浪费在哪？PagedAttention 怎么解决，为什么能提高吞吐？
    a: |
      **连续预分配。** KV cache 随生成一个 token 长一格，长到多少事先不知道。以前的系统（论文举的是 FasterTransformer 和 Orca）给每个请求按最大长度（比如 2048 个 token）预留一段连续的显存。2309.06180 §3.1 把浪费分成三类：

      - **预留**：为这个请求以后的 token 留着的槽，最终会用上，但在请求的整个生命周期里别的请求都用不了。
      - **内部碎片**：按最大长度多留、请求结束时也没用上的槽。
      - **外部碎片**：分配器在请求之间留下的空隙，每个请求预留的长度不同，空隙放不下新请求。

      后两类是纯粹的浪费。论文图 2 测的是作者自己实现的三种 Orca（按模型的最大长度预留、最多多留一倍、事先知道输出长度），KV cache 的显存只有 20.4% 到 38.2% 存着 token 的状态。

      **分页。** 借用操作系统的虚拟内存：KV cache 切成固定大小的块，每块放 $B$ 个 token 的 K、V；每个序列有一张块表，第 $j$ 项是它第 $j$ 个逻辑块所在的物理块和填了几个。块按需分配，前面的块都满了才分新块，所以每个序列最多浪费最后一块里没填满的槽；所有块一样大，任何空闲块谁都能用，外部碎片没有了。

      **为什么能提高吞吐。** decode 每一步都要读一遍权重，batch 越大，权重读一次分摊到的 token 越多（见「Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT」那一页）；显存里能装下几个请求的 KV，限制了 batch。浪费的槽几乎没了、提示的块还能共用，同样的显存能同时跑更多请求。2309.06180 §6.2 说 `OPT-13B` 在 ShareGPT 上 vLLM 同时处理的请求数是作者实现的 Orca (Oracle) 的 2.2 倍、Orca (Max) 的 4.3 倍。

      **追问：不改 attention kernel 能不能按需分配？** vAttention（2405.04437）认为 PagedAttention 改变了 KV cache 在虚拟内存里的布局，kernel 要重写、服务框架要自己管块表。它的做法是每个请求的 KV 在虚拟地址上仍然连续，物理页用 `CUDA` 的虚拟内存接口按需映射上去；接口只支持 2MB 的大页，作者改了驱动里开源的统一内存那部分，加上 64KB 的页。v3 在 64K 到 192K 的长上下文离线负载上测端到端吞吐，最多是分页的 FlashInfer 的 1.23 倍（`Llama-3-8B`、两张 A100-80GB），比分页的 FlashAttention-2 最多快 1.18 倍；decode 时它只和最好的分页 kernel 一样快，收益主要来自 prefill 和省掉准备块表的 `CPU` 开销。
  - id: paged-block-table
    type: 计算
    q: '`OPT-13B`（40 层、隐藏维度 5120、FP16）在一张 A100-40GB 上，权重 26 GB，留给 KV cache 12 GiB。每个 token 的 KV 占多少？假设每个请求最后都是 1000 个 token，按最大长度 2048 预留时最多同时放几个请求？分页、块长 16 时呢？'
    a: |
      **每个 token。** 2309.06180 §3 的算法：K、V 两份 × 隐藏维度 5120 × 40 层 × 2 字节，$2 \times 5120 \times 40 \times 2 = 819{,}200$ 字节，也就是 800 KiB；一个请求长到 2048 个 token 是 1600 MiB。

      **能放几个请求。** 12 GiB 除以 800 KiB 是 15,728 个 token 的槽（论文表 1 写 15.7K）。

      - **连续预留 2048**：$\lfloor 15728 / 2048 \rfloor = 7$ 个请求。每个请求只用 1000 个槽，1048 个是内部碎片，7 个请求一共浪费 7336 个槽，约 5.6 GiB。
      - **分页，块长 16**：每个请求 $\lceil 1000 / 16 \rceil = 63$ 块、1008 个槽，只浪费 8 个；$\lfloor 15728 / 1008 \rfloor = 15$ 个请求，剩下的槽还能给新请求用。

      batch 从 7 变成 15，decode 读一遍权重摊到的 token 多了一倍多。真实的负载里请求长短不一、长度事先不知道，按最大长度预留浪费得更多。

      **块表多大。** 每个请求 63 项，每项是物理块号和填了几个，比 KV 本身小得多。2309.06180 的实现里每层、每个 head 的 K、V 各有自己的块和块表（脚注 1：放在一起还是分开性能没有差别，分开好实现）；张量并行时各个 GPU 用同样的块号，各自只存自己那些 head 的 K、V。

      **追问：K 和 V 能不能只存一份？** 2026 年的 2611.23035（单作者）摘要说，`Gemma 4` 31B 的全局 attention 层里，V 是归一化以后的 key 投影，K 是 V 乘上一个固定的权重、再在四分之一的维度上加 RoPE；它检查过的开源推理引擎仍然每个 KV head、每个 token 存 1024 个数（完整的 K 和 V）。它只存一行 640 个数，不改分页的 attention kernel，让 kernel 通过两个互相重叠的跨步视图把这一行当 K 和 V 来读，摘要说这在实数运算下是精确的。640 / 1024 是 62.5%，全局层省 37.5%；在一个 vLLM 原型、16 位的 31B 模型上，32K 到 64K 个 token 时每个请求稳定的 decode KV 显存降到原来的 1/1.34 到 1/1.40。输出和在原来的 cache 上模拟同样运算的结果逐位一致，和原版引擎相比 432 个最终答案里有 2 个不同（在原版自己的运行间波动之内）；同样的 batch 下，每一步慢 4% 到 9%。
  - id: paged-compare
    type: 对比
    q: 对照本页「图示」一节，同样三个 7 个 token 的序列，连续、分页、分页加写时复制各用了多少个槽、浪费多少？写时复制为什么只复制一块，什么时候不用复制？
    a: |
      **槽。** 32 个槽（8 块 × 4 槽）：

      - **连续**：每个序列按最大长度 10 预留，存了 KV 的 21 个，没用上的 9 个是内部碎片，最后剩的 2 个放不下下一个要 10 个槽的请求，是外部碎片；请求 2 的两个采样 B、C 各存一份提示，提示占 12 个槽。
      - **分页**：每个序列 $\lceil 7 / 4 \rceil = 2$ 块，6 块、24 个槽里存了 21 个，每个序列最后一块空着 1 个槽，一共浪费 3 个；剩 2 块空闲，谁都能用。B、C 仍各存一份提示，12 个槽。
      - **分页加写时复制**：C 从 B fork，照抄 B 的块表、块 1 和块 2 的引用计数变成 2。最后只用 5 块，存了 KV 的 17 个槽，浪费 3 个，剩 3 块空闲；提示占 8 个槽。

      **为什么只复制一块。** fork 时 B、C 的块表都是 [1, 2]：块 1 放提示的前 4 个 token，已经满了，以后谁也不会再往里写，一直共用；块 2 放提示的第 5、6 个 token，还有空槽。B 先生成新 token，要写进块 2，块 2 的引用计数是 2，于是分一个新块 4，把块 2 里的 2 个 token 复制过去，块 2 的引用计数减成 1，B 的块表变成 [1, 4]，新 token 写进块 4。C 接着写时块 2 的引用计数已经是 1，直接写进去，不用复制。

      **什么时候不用复制。** 提示正好填满整数块时，第一个新 token 本来就要分新块，fork 出来的序列一块都不用复制。beam search 里没被选中的候选序列结束时，它的块引用计数减 1，减到 0 才回到空闲列表；2309.06180 §4.4 说写时复制只发生在新 token 落进还在共用的旧块时，只复制一块。
  - id: paged-preempt
    type: 开放
    q: 显存里的块用完了，新的 token 没地方放，vLLM 怎么办？换出到 CPU 和丢掉以后重算各有什么代价？块长怎么选？
    a: |
      **抢占谁。** 2309.06180 §4.5 先来先服务：最早到的请求先服务，要抢占时先抢最晚到的。一个序列的块总是一起用，所以要么全部换出、要么一块都不动；一个请求里的多个序列（比如 beam search 的候选）可能共用块，作为一组一起抢占、一起恢复。

      **换出到 CPU。** 把被抢占序列的块复制到 `CPU` 内存，vLLM 另有一个 `CPU` 的块分配器管这些块；换出期间不接新请求，直到被抢占的序列都跑完。换出到 `CPU` 的块不会比 GPU 上的块多，所以 `CPU` 上要留的空间以 GPU 上给 KV cache 的显存为上限。

      **重算。** 直接丢掉这些块，重新调度时把已经生成的 token 接在提示后面当成新的提示，一次 prefill 就算出所有位置的 KV，比当初一个一个生成快得多。

      **哪个好。** §7.3：块小时换出要传很多小块，PCIe 的带宽用不满，开销很大；重算不用块，开销和块长无关。所以块小时重算好、块大时换出好，块长 16 到 64 时两者端到端差不多。

      **块长。** 块大，kernel 一次能并行读更多位置；块太大，最后一块的浪费变多，能共用整块的机会也少。§7.2 测到 ShareGPT 上块长 16 到 128 最好，Alpaca 的序列短，16 和 32 好、更大的块明显变差；vLLM 默认取 16。

      **我会怎么做。** 显存紧时先看请求的长短：短请求多、延迟要求高，就抢占后重算，`CPU` 和 PCIe 不受影响；长上下文的请求重算一次 prefill 很贵，块长取大一些时换出更合适。监控上要看抢占的次数和被抢占请求的延迟，太频繁说明 batch 开得太大。

      **追问：不丢精度地压缩显存里的 KV 呢？** 2026 年的 2611.40469（KVSeal，两位作者）的摘要说，丢掉一些 token、稀疏 attention 和低比特量化都改变了 attention 看到的 K、V，短提示上的精度到长上下文可能崩掉。它利用 BF16 的 KV 指数位高度集中，设计了定长编码、越界值另存且有上限的无损页格式，每一页可以单独存、逐位还原、单独被 attention 读；cache 增长时原始页和压缩页并存，decode 时 attention 边读边还原。摘要说显存里的 KV 约压缩到 1/1.3，decode attention 最多比 FlashAttention-2 快 1.27 倍、端到端 decode 最多比原版 vLLM 快 1.19 倍，没写模型、GPU、上下文长度和 batch。
  - id: paged-code
    type: 手撕
    q: 手写一个 KV 块分配器（NumPy）：prefill 时按提示长度分块，decode 时追加 token，支持 fork 共用块、写时复制和释放；再写按块表读 K、V 的 decode attention，结果要和连续存放时一样。哪些地方容易写错？
    a: |
      decode 时追加一个 token（`table` 是这个序列的块表，`ref` 是每个物理块的引用计数）：

      ```python
      def append_token(self, seq, k_t, v_t):
          table = self.tables[seq]
          if self.lens[seq] % self.block_size == 0:
              table.append(self._take())
          elif self.ref[table[-1]] > 1:
              new = self._take()
              self.k_pool[new] = self.k_pool[table[-1]]
              self.v_pool[new] = self.v_pool[table[-1]]
              self.ref[table[-1]] -= 1
              table[-1] = new
          self._write(seq, k_t, v_t)
      ```

      完整的解法和测试见本页「手撕」一节。容易错的地方：

      - **块数**：长 $L$ 的提示占 $\lceil L / B \rceil$ 块；写成 $\lfloor L / B \rfloor + 1$ 时 $L$ 正好是 $B$ 的倍数就多分一块。
      - **什么时候分新块**：最后一块满了（长度是 $B$ 的倍数）才分。先判断满没满，再判断是否共用；满了就分新块，共用的满块不用复制。
      - **fork**：块表要复制一份列表，不能和父序列共用同一个列表对象，否则一个序列追加块，另一个也跟着变；每一块的引用计数加 1。
      - **写时复制**：复制数据、原块引用计数减 1、块表换成新块，三件事缺一不可；只复制最后一块。
      - **释放**：引用计数减到 0 才放回空闲列表，共用的块不能因为一个序列结束就释放。
      - **读 K、V**：按块表的顺序取块（块号本身不一定从小到大），只取前 `seq_len` 个，最后一块没填满的槽是旧数据或 0，不能参与 softmax。
      - **怎么测**：每个序列另外按顺序记一份连续的 K、V，分页的 attention 和 `sdpa` 在上面的结果 `allclose`；让一个序列中途释放、空出来的块再被别的序列用上，块表里的块号就不按顺序了。
related:
  - prefill-decode
  - flash-attention
papers:
  - { title: "Efficient Memory Management for Large Language Model Serving with PagedAttention", arxiv: "2309.06180", year: 2023 }
  - { title: "vAttention: Dynamic Memory Management for Serving LLMs without PagedAttention", arxiv: "2405.04437", year: 2024 }
  - { title: "Storing the Gemma 4 K=V Cache Once: Exact Global-KV Memory Savings in a Paged Serving Engine with Unchanged Attention Kernels", arxiv: "2611.23035", year: 2026 }
  - { title: "KVSeal: Serving Long-Context LLMs with Losslessly Compressed KV Caches", arxiv: "2611.40469", year: 2026 }
reviewed: false
updated: 2026-12-16
---
import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import Compare from '@/components/compare/Compare.astro';
import ComparePanel from '@/components/compare/ComparePanel.astro';
import PagedKvPanel from '@/components/viz/PagedKvPanel';

## 直觉

KV cache 一个请求一个请求地长：每生成一个 token，每层多存一份 K、V，长到多少事先不知道。2309.06180 §3 举的 `OPT-13B` 每个 token 的 KV 是 800 KiB，一个请求长到 2048 个 token 就是 1.6 GB，一张 40 GB 的卡放完权重只剩十几 GB。以前的系统给每个请求按最大长度预留一段连续的显存：请求只生成了几百个 token，剩下的槽一直空着；各个请求预留的长度不同，请求之间还会留下放不下新请求的空隙。

PagedAttention 照搬操作系统的分页：KV cache 切成同样大小的块，块在显存里放在哪都行，每个序列用一张块表记住自己的第几个逻辑块在哪个物理块。块按需分配，前面的块满了才分下一块。

<mark>分页以后每个序列最多浪费最后一块，外部碎片没有了；块可以被多个序列共用，写之前才复制。省下的显存让 batch 开得更大，吞吐因此提高；attention 的 kernel 要改成按块表去读 K、V。</mark>

## 图示

<Compare
  label="同样三个 7 个 token 的序列放进 8 块 × 4 槽的显存：连续按最大长度预留、分页按需分块、分页加写时复制共用提示的块，各存了多少 KV、浪费多少、块表是什么"
  legend={[
    { tone: 'accent', label: '请求 A 的 token' },
    { tone: 'latent', label: '请求 2 的两个采样 B、C' },
    { tone: 'warn', label: '浪费的槽' },
    { tone: 'muted', label: '空闲的块' },
  ]}
  legendNote="每个面板：8 行是 8 个物理块（连续的做法里每行是相邻的 4 个槽），格子里的数是 token 在自己序列里的位置，右边写这一块放的是什么"
  corner="做法"
  columns={[
    { label: '浪费来源', key: true, hl: 'waste' },
    { label: '能否共享', hl: 'shared' },
    { label: 'kernel 是否要改', hl: 'table' },
    { label: '分配粒度' },
  ]}
  rows={[
    { name: '连续', cells: ['内部碎片和外部碎片', '不能，各存一份', '不用，K、V 连续', '一次分最大长度'] },
    { name: '分页', cells: ['每个序列最后一块', '能，图里没用上', '要改，按块表读', '一块（$B$ 个 token）'] },
    { name: '分页 + 写时复制', cells: ['同分页', '共用整块，写时复制', '同分页', '一块，复制也按块'] },
  ]}
  mobile="stack"
>
  <ComparePanel name="连续" note="按最大长度 10 预留">
    <PagedKvPanel kind="contiguous" />
  </ComparePanel>
  <ComparePanel name="分页" note="块长 4，按需分">
    <PagedKvPanel kind="paged" />
  </ComparePanel>
  <ComparePanel name="分页 + 写时复制" note="C 从 B fork">
    <PagedKvPanel kind="cow" />
  </ComparePanel>
  <Fragment slot="caption">

电脑上把鼠标移到浪费的槽、共用的块、复制出来的块或块表那一行读数上（手机上点一下），同一种东西、维度表里对应的一列和「手撕」里对应的一行一起高亮。

示意：请求 A 的提示 4 个 token、生成 3 个；请求 2 的提示 6 个 token，并行采样出 B、C，各生成 1 个；三个序列都停在 7 个 token。块长、最大长度和槽数都取得很小（vLLM 默认块长 16）。分页时空闲块按编号从小到大取，所以 A 的第二块排在 B、C 的提示后面；写时复制里 B 先写，所以是 B 拿到复制出来的块 4。

  </Fragment>
</Compare>

## 推导

**块数和浪费。** 块长 $B$，长 $L$ 的序列占

$$
n_{\text{blk}} = \Big\lceil \frac{L}{B} \Big\rceil
$$

块，浪费 $B\,n_{\text{blk}} - L \le B - 1$ 个槽，只在最后一块。按最大长度 $L_{\max}$ 连续预留时，这个序列浪费 $L_{\max} - L$ 个槽，另外还有请求之间的外部碎片。

**块表和 attention。** 序列的块表 $\text{table}$ 第 $j$ 项是第 $j$ 个逻辑块所在的物理块；记 $K_j, V_j \in \mathbb{R}^{B \times d}$ 是这一块的 K、V。第 $i$ 个 token 的 query $q_i$ 看前 $\lceil i / B \rceil$ 块（2309.06180 的式 4，最后一块只算填了的位置）：

$$
s_{ij} = \frac{K_j\, q_i}{\sqrt{d}} \in \mathbb{R}^{B}
$$

$$
o_i = \frac{\sum_{j=1}^{\lceil i/B \rceil} V_j^\top e^{s_{ij}}}{\sum_{j=1}^{\lceil i/B \rceil} \mathbf{1}^\top e^{s_{ij}}}
$$

结果和 K、V 连续存放时一样，只是 kernel 每读一块先查块表。2309.06180 §5.1 的 kernel 让一个 warp 读一块；按块读的 attention 怎样一块一块地合并 softmax，见「FlashAttention 1/2/3：分块、online softmax 与 split-KV」那一页。

**共享省多少块。** $n$ 个采样共用一个 $P$ 个 token 的提示，各生成 $g$ 个 token。不共享时一共 $n \lceil (P + g) / B \rceil$ 块；共享时提示里填满的 $\lfloor P / B \rfloor$ 块只存一份，每个采样只有自己那几块：

$$
N_{\text{share}} = \Big\lfloor \frac{P}{B} \Big\rfloor + n \Big( \Big\lceil \frac{P + g}{B} \Big\rceil - \Big\lfloor \frac{P}{B} \Big\rfloor \Big)
$$

图里 $P = 6$、$g = 1$、$B = 4$、$n = 2$：不共享 4 块，共享 3 块。提示越长、采样越多，省得越多；2309.06180 图 15 在 `OPT-13B`、Alpaca 上测到并行采样（2 到 6 个序列）省 6.1% 到 9.8% 的块，beam search（宽度 2 到 6）省 37.6% 到 55.2%，同样的实验在 ShareGPT 上是 16.2% 到 30.5% 和 44.3% 到 66.3%。§4.4 说 beam search 的候选之间共用的不只是提示的块，还有生成出来的一部分块，所以省得更多。

**共用的前缀。** §4.4 还提到服务方可以为一组事先定好的共享前缀（比如系统提示）预留一些物理块，用户的提示带这段前缀时直接把逻辑块指向这些块，最后一块标成写时复制。§6.4 在 `LLaMA-13B`、`WMT16` 英译德上，共享 1 个示例（80 个 token）的前缀时吞吐是作者实现的 Orca (Oracle) 的 1.67 倍，5 个示例（341 个 token）时 3.58 倍。

<Callout type="warn">
分页让同样的显存放下更多请求，吞吐的提高来自更大的 batch，attention 本身并没有变快：2309.06180 测到按块表读 K、V 的 attention kernel 比 FasterTransformer 的慢 20% 到 26%（上下文 64 到 256）。论文 §8 也说，显存不是瓶颈的场景里，多一层查表和不连续的内存反而可能更慢。块也不是越小越好：块小，kernel 并行读的位置少，换出到 `CPU` 时要传很多小块。
</Callout>

## 手撕

NumPy 写的块分配器和按块表读 K、V 的 decode attention，单头。测试检查提示占 $\lceil L / B \rceil$ 块，fork 只共用块、加引用计数，写到共用的块时只复制最后一块、第二个序列直接写，满了的块不复制，引用计数减到 0 才释放，块用完时报错，分页的 attention 和在连续的 K、V 上的 `sdpa` 一样（块号不按顺序时也一样），并和图里的场景用同一串事件、得到同样的块表。

<AnnotatedCode src="inference/paged_attention.py" region="main" />
````

写法上的几点（Global Constraints 之外的）：
- `title`、`summary`、`stats` 是纯文字（D49）：stats 写「20.4% 到 38.2%」「1 块」「16」，summary 里没有公式。
- 2309.06180 的数字按原文的条件写：20.4% 到 38.2% 是作者自己实现的三种 Orca 预分配做法（图 2；Orca 没有开源）；`OPT-13B` 每个 token 800 KiB 是 §3 的算法（K、V × 5120 × 40 层 × 2 字节），15,728 个槽对上表 1 的 15.7K；attention kernel 慢 20% 到 26% 是图 18a、上下文 64 到 256，比的是 FasterTransformer；并行采样和 beam search 省的块写明 `OPT-13B`、Alpaca（ShareGPT 的另写）；吞吐的 2 到 4 倍是摘要的说法，正文按请求率比的 1.7 到 2.7 倍、最多 22 倍分开写；§6.2 的 2.2 倍、4.3 倍是同时处理的请求数；块长 16 到 128 最好是 §7.2 的 ShareGPT，Alpaca 是 16 和 32。
- 论文的实现里 prefill 仍用普通的 attention kernel、PagedAttention 用在 decode；§4.4 说写时复制只发生在新 token 落进还在共用的旧块时，beam search 的候选之间共用的不只是提示的块。
- 「吞吐变高」和「attention 变快」分开写：省的是显存，batch 开得更大；按块表读的 kernel 本身更慢（`Callout`），§8 说显存不是瓶颈时分页可能更慢。
- vAttention（2405.04437）只在 `paged-waste` 的「**追问」里，按 v3 写（1.23 倍比的是分页的 FlashInfer、64K 到 192K 的离线负载、`Llama-3-8B`、两张 A100-80GB；1.18 倍比的是分页的 FlashAttention-2），并写明 decode 时只和最好的分页 kernel 一样快。它不进 `paged-compare`（那道题只对照本页的图）。
- 2026 年 6 月以后的两篇（2611.23035 单作者、2611.40469 两位作者）只在 `paged-block-table`、`paged-preempt` 以「**追问」开头的段落里，按摘要写：2611.23035 是 `Gemma 4` 31B 的全局层、在一个 vLLM 原型上测，KV 显存降到原来的 1/1.34 到 1/1.40、每一步慢 4% 到 9%；2611.40469 写明摘要没写模型、GPU、上下文长度和 batch。
- `paged-compare` 的槽数和 Task 5 的图、单元测试一致（21、21、17 个槽存了 KV，浪费 11、3、3 个，提示占 12、12、8 个槽）；题干以「对照本页「图示」一节，」开头。
- 维度表的四列各 1 个联动 key 或没有（`waste`、`shared`、`table`、无），格子写短：1280 上表格的余量要至少 30px（演练时第一版写长了，余量 −54px）。
- 不写 `COW`、`PD`、`EP` 这类缩写：写时复制写中文。`CPU`、`CUDA`、`OPT-13B`、`LLaMA-13B`、`Llama-3-8B`、`Gemma 4`、`WMT16` 放进反引号；`GPU`、`FP16`、`BF16`、`KV` 已经登记过。

- [ ] **Step 9: prefill-decode、flash-attention 的一句和 `related`，以及两页的 spec**

`related` 要双向（内容检查），本页的 `related: [prefill-decode, flash-attention]` 和这里对上；三页两两互链。

`src/content/topics/inference/prefill-decode.mdx`：

原文：

```mdx
related:
  - flash-attention
```

改成：

```mdx
related:
  - flash-attention
  - paged-attention
```

`src/content/topics/inference/prefill-decode.mdx`，`prefill-code` 答案里「batch 里长短不一」那一条：

原文：

```mdx
要么像分页的做法那样按块存、按每个请求的长度读。
```

改成：

```mdx
要么按块存、按每个请求的长度读（见「PagedAttention：分页的 KV cache、块表与写时复制」那一页）。
```

`src/content/topics/inference/flash-attention.mdx`：

原文：

```mdx
related:
  - prefill-decode
```

改成：

```mdx
related:
  - prefill-decode
  - paged-attention
```

`src/content/topics/inference/flash-attention.mdx`，`flash-attn-split-kv` 答案里「FlashInfer 的写法」一段末尾：

原文：

```mdx
为了输出确定，不用原子加来合并。
```

改成：

```mdx
为了输出确定，不用原子加来合并。按块存放的 KV cache（见「PagedAttention：分页的 KV cache、块表与写时复制」那一页）在 FlashInfer 里也统一成一种块稀疏的格式来读。
```

`tests/e2e/prefill-decode.spec.ts`：

原文：

```ts
  await expect(page.locator('#related a')).toHaveCount(1);
  await expect(page.locator('#related a')).toHaveAttribute('href', /inference\/flash-attention\/$/);
```

改成：

```ts
  await expect(page.locator('#related a')).toHaveCount(2);
  for (const other of ['flash-attention', 'paged-attention']) await expect(page.locator(`#related a[href$="inference/${other}/"]`), other).toHaveCount(1);
```

`tests/e2e/flash-attention.spec.ts`：

原文：

```ts
  await expect(page.locator('#related a')).toHaveCount(1);
  await expect(page.locator('#related a')).toHaveAttribute('href', /inference\/prefill-decode\/$/);
```

改成：

```ts
  await expect(page.locator('#related a')).toHaveCount(2);
  for (const other of ['prefill-decode', 'paged-attention']) await expect(page.locator(`#related a[href$="inference/${other}/"]`), other).toHaveCount(1);
```

- [ ] **Step 10: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/paged-attention.spec.ts tests/e2e/prefill-decode.spec.ts tests/e2e/flash-attention.spec.ts tests/e2e/glossary.spec.ts tests/e2e/samples.spec.ts tests/e2e/home.spec.ts tests/e2e/module.spec.ts`
Expected：`65 page(s) built`；`186 passed`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 11: README**

`README.md`，「联动高亮」一条里各页用到的 key，在 mlp-backprop 前面（Task 4 加的 flash-attention 后面）：

原文：

```markdown
mlp-backprop 的计算图节点
```

改成：

```markdown
paged-attention 的 `waste`（三个面板浪费的槽、读数里碎片的几行和维度表的「浪费来源」一列，没有代码）、`shared`（共用的块、它的说明、引用计数那一行、维度表的「能否共享」一列和 `fork` 里引用计数加 1 的一行）、`cow`（复制出来的块、它的说明、写时复制那一行和 `append_token` 里复制块的一行）、`table`（两个分页面板的块表、维度表的「kernel 是否要改」一列和 `paged_attention` 里按块表取 K 的一行）；mlp-backprop 的计算图节点
```

`README.md`，现有的解法清单，在 `coding/mlp_backprop.py` 前面（Task 4 加的 `inference/flash_attention.py` 后面）：

原文：

```markdown
、`coding/mlp_backprop.py`（NumPy
```

改成：

```markdown
、`inference/paged_attention.py`（KV 块分配器：prefill 按提示长度分块，decode 追加 token，fork 共用块并加引用计数，写到共用的块时只复制最后一块，引用计数减到 0 才释放；以及按块表读 K、V 的 decode attention，NumPy；测试检查提示占 ⌈L / B⌉ 块，fork 只加引用计数，写时复制只复制最后一块、第二个序列直接写，满了的块不复制，引用计数减到 0 才释放，块用完时报错，分页的 attention 和连续 K、V 上的 `sdpa` 一样（块号不按顺序时也一样），并和 paged-attention 图里的场景用同一串事件、得到同样的块表）、`coding/mlp_backprop.py`（NumPy
```

- [ ] **Step 12: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  87 passed (87)`、`Tests  642 passed (642)`（本任务不加单元测试）；pytest `450 passed`；`65 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`839 passed`、`11 skipped`（本页的 spec 8 × 2 个，`samples.spec.ts` 按页面数多 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 85、对比 51、计算 48、开放 54、手撕 42，共 280 题。

Run: `grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色" src/content/topics/inference solutions/inference`
Expected：没有输出。

Run: `grep -nwE "FA2|FA3|IO|GEMM|GEMV|COW|DRAM|SM|TBT|ITL|EP|PD" src/content/topics/inference/paged-attention.mdx | grep -v "{ title:"`
Expected：没有输出。

本页按 id 引用的论文都在 `papers` 里、`papers` 按 id 排好序，2026 年 6 月以后的 id 只出现在答案里：

```bash
f=src/content/topics/inference/paged-attention.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
```

Expected：`paged-attention.mdx [] [] True` 和 `[]`。本页答案里 2026 年 6 月以后的 id 都在以「**追问」开头的段落里（人工看一遍 `paged-block-table`、`paged-preempt`）。

- [ ] **Step 13: 量表格、公式、代码块和图里的字**

`npm run build && npx astro preview --port 4399 --host 127.0.0.1`（另开一个终端），然后在仓库根目录就地运行（不要把脚本拷进仓库根目录）：

```bash
for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs inference/paged-attention/; done
ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs inference/paged-attention/ inference/flash-attention/ inference/prefill-decode/
```

Expected：1280 两行都是 `tables=[{"cw":760,"nat":678,"slack":82}] displays=4 cut=0 minDisplaySlack=449 pageOverflow=0`（表格余量至少要 30）；390 两行都是 `pageOverflow=0 scrollingDisplays=0`；`pre-scroll` 的 `[1280]` 行里三页都是 `scrollingPre=[]`（`paged-code` 答案里的代码块在 1280 上不横向滚动）。390 上代码块在自己的框里滚动可以接受。演练时量到的每个公式的余量（1280 / 390）：推导里 $n_{\text{blk}}$ 662 / 252、$s_{ij}$ 618 / 208、$o_i$ 603 / 193、$N_{\text{share}}$ 449 / 39；答案里没有 display 公式。数字差几个像素没关系，余量是负的、表格余量不到 30 才要改。图里每个标签放不放得下由 Step 10 的 `expectLabelsFit` 量过（D43）。

- [ ] **Step 14: 人工看一遍**

预览还开着，打开 `http://127.0.0.1:4399/inference/paged-attention/`。四种组合都看一遍（1280 亮、1280 暗、390 亮、390 暗），每种都悬停或点一次：
- 「图示」：1280 上三个面板并排、等宽，中间没有箭头；390 上上下排。每个面板 8 行 × 4 格，左边是行名（连续的面板写「槽 0」到「槽 28」，两个分页面板写「块 0」到「块 7」），右边写这一块放的是什么。
- 连续：A、B、C 各占 10 个槽，每段最后 3 个是警示色的虚线格子（内部碎片），最后 2 个也是（外部碎片，说明写「剩 2 槽」）；读数「存了 KV 的槽 21 / 32」「没用上的 9 个槽是内部碎片」「最后剩 2 个槽，放不下下一个要 10 个槽的请求（外部碎片）」。
- 分页：读数「块表 A 0、5 · B 1、2 · C 3、4」「空闲 2 块」；每个序列最后一块空 1 格（警示色），块 6、7 空闲。
- 分页 + 写时复制：块 1 描粗边、说明「B、C 块 0 ×2」；块 4 是虚线边、说明「B 块 1（复制）」；读数写「写时复制 1 次：B 写新 token 之前，先把共用的块 2 复制成块 4」「块 1 由 B、C 共用，引用计数 2」「存了 KV 的槽 17 / 32」「空闲 3 块」。
- 鼠标移到任意一个警示色的格子上：三个面板的碎片格子、读数里碎片的几行和维度表的「浪费来源」一列一起高亮，其余变淡。移到块 1 上：它的说明、引用计数那一行、「能否共享」一列和「手撕」里 `self.ref[b] += 1` 一起高亮。移到块 4 上：它的说明、写时复制那一行和复制块的那一行代码一起高亮。移到块表那一行读数上：两个分页面板的块表、「kernel 是否要改」一列和 `k = k_pool[block_table]…` 一起高亮。
- `paged-compare` 的题干以「对照本页「图示」一节，」开头，下面有「↑ 回看图示对比」。prefill-decode 的 `prefill-code` 答案、flash-attention 的 `flash-attn-split-kv` 答案里各有一句指向本页，三页的「相关知识点」两两互链。
- 390 宽：图缩到屏幕宽，标签不出格；读数按词折行；展开所有答案，页面没有横向滚动；`paged-code` 答案里的代码块在自己的框里横向滚动可以接受。
- 暗色主题：警示色的格子、主色和紫色的格子、粗边和虚线边、高亮的说明都看得清。
- 模块页 `/inference/` 第三张卡片是本页，写「5 道面试题 · 含手撕」；首页「推理优化」的卡片写「3 个知识点 · 17 题」，「手撕代码」的卡片写「46 个知识点 · 47 题」。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出（没停掉就按查到的 PID 停）。

- [ ] **Step 15: 提交**

```bash
git add solutions/inference/paged_attention.py solutions/inference/test_paged_attention.py tests/e2e/paged-attention.spec.ts src/content/topics/inference/paged-attention.mdx src/content/topics/inference/prefill-decode.mdx src/content/topics/inference/flash-attention.mdx tests/e2e/prefill-decode.spec.ts tests/e2e/flash-attention.spec.ts README.md
git commit -m "feat: paged-attention topic, the third page of the inference module, with a KV block allocator (allocate, append, fork, copy-on-write, free by refcount) and decode attention through a block table in NumPy, tests and E2E; link it from prefill-decode and flash-attention"
```

---

## 依赖已有页面的原文

下面 11 条原文在 8a 开始以前就在仓库里（第 1 批以来的各份计划写的），一共用了 18 次：README 里 10 次（图组件清单、联动 key 清单、现有的解法三条各 3 次，`pythonpath` 那一句 1 次），`src/data/glossary.ts` 里 3 次（`KV` 词条 1 次，词条列表末尾 2 次），attention-variants、test-time-scaling、`tests/e2e/glossary.spec.ts`、`pytest.ini`、attention-basics 里各 1 次。没有一条锚在 7c 的三页上（README 的 `pythonpath` 一句是 7c 写的，但在 README 里，7c 的审核修正没有改它）。计划作者在 `main` 的 `3769f43`（7c 合并、审核修正和终审修正都做完）上逐条确认过，每条都恰好出现一次。同一条原文用了几次的（README 的三条、词条列表末尾），每次插入以后原文还是恰好一次、位置不变，后面的任务照样对得上。

`main` 在 8a 开始前还可能有只改措辞的提交。开始前在本分支上跑一遍，每行都应该打印 `1`：

```bash
grep -cF '  - `MlpBackpropStepper`（' README.md
grep -cF 'mlp-backprop 的计算图节点' README.md
grep -cF '、`coding/mlp_backprop.py`（NumPy' README.md
grep -cF 'sparse-attention 的测试从后者导入 `attention_basics`，单独跑 `npm run test:py -- solutions/reasoning` 或 `solutions/architectures` 也找得到。' README.md
grep -cF "desc: '注意力里的键和值；KV cache 指解码时缓存下来的历史 token 的 K、V。' }," src/data/glossary.ts
python3 -c 'print(open("src/data/glossary.ts", encoding="utf-8").read().count("  ],\n  ignore: [\x27KB\x27, \x27MB\x27, \x27GB\x27, \x27TB\x27],"))'
grep -cF '属于 **memory-bound**（算术强度低）。' src/content/topics/transformer/attention-variants.mdx
grep -cF '论文认为原因是这个系列的 7B 模型 KV cache 特别省。' src/content/topics/reasoning/test-time-scaling.mdx
python3 -c 'print(open("tests/e2e/glossary.spec.ts", encoding="utf-8").read().count("// 最后两个来自最后一道题（attn-variants-mla-qk-norm）\nconst TERMS = [\x27MHA\x27, \x27MQA\x27, \x27GQA\x27, \x27MLA\x27, \x27KV\x27, \x27RoPE\x27, \x27BF16\x27, \x27TP\x27, \x27QK\x27, \x27RMS\x27];"))'
grep -cF '# reasoning 的解法从 alignment-rl 导入 rlvr、prm_orm，architectures 的解法从 transformer 导入 glu_ffn：单独跑一个目录时也找得到' pytest.ini
grep -cF 'causal 时跳过整块被遮住的部分另算）。' src/content/topics/transformer/attention-basics.mdx
```

有一条打印 `0`（或大于 `1`）时，按下面对应的一条处理：意思不变、位置不变，只把原文换成文件里现在的写法；改了什么记进「8a 决定」。

1. **README 图组件清单**（Task 1、3、5）：三条新的组件说明都加在 `MlpBackpropStepper` 那一条前面（清单里最后一个图组件，7c 加的 `LoopDepthPanel` 那一条后面），按 Task 1、3、5 的顺序。对不上时，加在清单最后一条图组件的前面。
2. **README 联动 key 清单**（Task 2、4、6）：都加在「mlp-backprop 的计算图节点」前面（清单里最后一个页面，7c 加的 looped-transformers 一段后面），按 Task 2、4、6 的顺序。对不上时，加在清单最后一个页面的前面，句号不动。
3. **README「现有的解法」**（Task 2、4、6）：都加在 `、`coding/mlp_backprop.py`（NumPy` 前面（7c 加的 `architectures/looped_transformers.py` 后面）。对不上时，加在最后一个 `architectures/` 解法的后面。
4. **README 的 `pythonpath` 一句**（Task 2）：要表达的是「inference 的解法也从 `solutions/transformer` 导入 `attention_basics`，单独跑 `solutions/inference` 也找得到」。这一句被改写时，在讲 `pythonpath` 的那一句里补上这两点。
5. **`KV` 词条**（Task 2）：在 `KV` 那一条的 `desc` 后面加 `, topic: 'prefill-decode'`。`desc` 被改写时，照样只加 `topic`，不改 `desc`；已经有 `topic` 时找控制方确认指向哪一页。
6. **`src/data/glossary.ts` 词条列表的末尾**（Task 2、4）：`TTFT`、`TPOT`、`SLO`（Task 2）和 `HBM`、`SRAM`（Task 4）依次加在词条数组的最后一条（7c 加的 `DSA`）后面、`],` 之前。`ignore` 那一行变了时，同样加在数组的 `],` 前面；某个缩写已经登记时不重复加，只确认它的 `topic` 是本计划写的那一页（开始前的 readiness 检查已经确认这五个都没登记）。
7. **attention-variants 的一句**（Task 2，`reviewed: true`）：在 `attn-variants-decode-bound` 答案里讲 decode「属于 memory-bound」的那一句后面加指向 prefill-decode 的一句。`reviewed`、`updated`、`related` 不动。这一句被改写时，加在这道题答案里说 decode 受带宽限制的那一句末尾。
8. **test-time-scaling 的一句**（Task 2）：Kinetics 那一条的末尾加指向 prefill-decode 的一句。这一句被改写时，加在讲 Kinetics（2506.05333）的那一条末尾；`reviewed`、`updated`、`related` 不动。
9. **`tests/e2e/glossary.spec.ts` 的 `TERMS`**（Task 2）：attention-variants 这一页的「本页缩写」多了 `TTFT`、`TPOT`（来自第 7 条那一句里的页面标题），排在 `attn-variants-decode-bound` 之前那道题的最后一个缩写之后、之后那道题的第一个缩写之前（现在是 `TP` 和 `QK` 之间）。`TERMS` 被改写时，按 E2E 失败时打印的实际顺序把这两个插进去，注释说明它们来自哪一句。
10. **`pytest.ini` 的注释**（Task 2）：注释末尾补「inference 的解法从 transformer 导入 attention_basics」。`pythonpath` 那一行不用改；那一行如果不再有 `solutions/transformer`，停下来找控制方（readiness 检查也会失败）。
11. **attention-basics 的一句**（Task 4，`reviewed: true`）：在 `attn-basics-stable-softmax` 答案里「FlashAttention 就是用这个递推……」那一段末尾加指向 flash-attention 的一句。`reviewed`、`updated`、`related` 不动。这一句被改写时，加在那一段的最后一句后面。

另外 9 处原文是本计划写的，照抄前面的任务就一定对得上：prefill-decode 的 `related: []`、「attention 的耗时不随 batch 摊薄，因为它受带宽限制。」一句和 `tests/e2e/prefill-decode.spec.ts` 里 `#related a` 计数为 0 的一行（Task 2 写，Task 4 改）；prefill-decode 的 `related`（两行）、「要么像分页的做法那样按块存、按每个请求的长度读。」一句、flash-attention 的 `related`（两行）、「为了输出确定，不用原子加来合并。」一句，以及两页 spec 里 `#related a` 的两行（Task 2、4 写，Task 6 改）。

## 已知的取舍

- **对比题（Design decision 3，E12）。** prefill-decode 是 Explorable 页、flash-attention 是 Stepper 页，也各写了一道对比题（`prefill-compare`、`flash-attn-compare`），照 6a–7c 的做法。用户不同意时，把它们的 `type` 改成「概念」、题干去掉「对照本页「图示」一节，」，对应 spec 里 `.qi__fig` 和 `data-type="对比"` 的计数改成 0；两道都改时题库变成概念 87、对比 49。
- **flash-attention 的图不画原版循环顺序的读写总数（Design decision 5）。** 第 5 步只比 O 写回几次（16 对 4）。玩具的 $d$ 和块长都只有 2，按原版顺序数全部读写会比标准实现还多，那是玩具尺寸的假象，画出来会误导；图注和 `flash-attn-compare` 的答案都只比写回次数。
- **硬件数字是假设的（Design decision 4，E13）。** 4 TB/s、600 TFLOPs/s、80 GiB 不对应哪一款 GPU，拐点 150 只是两者的比；论文里的拐点（DistServe 附录 A 的 A100-80GB 是 156）照论文写在推导里。时间模型只是「每部分取读写和计算的大者再相加」：没有两部分之间的重叠、kernel 启动的开销和通信，TTFT 的读数只算单独 prefill 一个请求、不算排队，图注写明。
- **玩具的尺寸取得很小（E13）。** flash-attention 是 8 个 token、块长 2、head 维度 2，paged-attention 是块长 4、最大长度 10、8 块；读写和槽的数都精确算出，图注写「示意」，并写出真实的配置（vLLM 默认块长 16）。
- **`KV` 的弹出框全站都指向 prefill-decode（E5）。** 给 `KV` 加了 `topic` 以后，每一页（包括已审的页）`KV` 的弹出框都多一个「详解」链接；这改的是词表，不是那些页面的文件，已有的 spec 都不断言这个链接。列进「8a 决定」让用户一起看。
- **attention-variants 的「本页缩写」多了 `TTFT`、`TPOT`。** 指向 prefill-decode 的一句里有那一页的标题，标题里有这两个缩写；`tests/e2e/glossary.spec.ts` 的 `TERMS` 跟着改（依赖已有页面的原文第 9 条）。不想让已审页面多两个缩写的话，那一句改成「见 inference 模块的第一页」这类不带标题的说法，但全站的约定是按标题指，没有这样做。
- **`HBM`、`SRAM` 暂时指向 flash-attention。** 前沿文件 E5 说等 hardware 模块建成后再改指向；8a 不做。
- **vAttention 只在追问里。** 它和 PagedAttention 的对照（虚拟内存连续、按需映射物理页）图里没有画，所以不进 `paged-compare`，只在 `paged-waste` 的追问里按 v3 写。
- **只读了摘要的论文（Design decision 15）。** 2026 年 6 月以后的 6 篇都只在面试追问里，措辞照摘要。
- **论文标题里的 IO。** 2205.14135 的标题「…with IO-Awareness」照原文放在 `papers` 里（`papers` 的标题不查缩写）；正文和答案里不写 `IO`，写「HBM 读写」「显存读写」。
- **两处窄的余量。** flash-attention 推导里 $\ell^{(j)}$ 那一个公式在 390 上只有 9px 的余量（1280 上 419px），不是负的，没有拆；字体或 KaTeX 版本变了时先量这一个。attention-basics 正文里有一个代码块在 1280 上超出 24px，是改动之前就有的，不在答案里，本计划不碰。
- **paged-attention 里 `CPU` 的写法不完全一致。** `paged-preempt` 的题干里直接写 CPU，答案里放在反引号里；`CPU` 已经登记，两种写法都能过构建，没有统一。
- **改了第 3 批页面的一句。** test-time-scaling（`reviewed: false`，等用户审）的 Kinetics 一条加了一句指向；用户审第 3 批时会看到这句新加的话。
- **inference 模块里还没有的页面、hardware 等模块还不存在。** 本计划的新页面只写事实，不指向它们（Design decision 13）；8b–8d 写对应的页面时，再把这三页里的纯文字换成指向（「7c 审核后确认的事实」：新页建成后，旧页上的这类句子换成指向）。
- **演练的日志和本计划的备份在同一个目录。** `.superpowers/sdd/8a-logs/` 里已经有计划作者的日志和快照；执行时的备份文件名（`*.py.bak`、`*.ts.bak`）和它们不冲突。

## Self-review

- **覆盖：** 前沿文件 D 表第 1–3 行的知识点、order、图、手撕、题数都有对应的任务（Task 1–6）；D 节之后「8a」一条的反向链接（attention-variants、attention-basics、test-time-scaling）在 Task 2 和 Task 4，`rope` 按 D61 不改；建议的 `related`（三页两两互链）在 Task 4、6；缩写（登记 `TTFT`、`TPOT`、`SLO`、`HBM`、`SRAM`，`KV` 加 `topic`；不登记 `EP`、`PD`；不写 `FA2`、`FA3`、`IO`、`GEMM`、`GEMV`、`COW`、`DRAM`、`SM`、`TBT`、`ITL`）在 Task 2、4 和每个页面任务的完整检查里；模块从 0 页到 3 页要的东西（模块页、首页卡片、`solutions/inference/`、`pytest.ini`、README）在 Task 2；写作口径（decode 受带宽限制的两层意思、FlashAttention 是精确的、分页提高吞吐不是 kernel 变快、加速比带设置）在 Design decision 10 和三页的内容里；[记忆] 的条目都在「核对过的数字」里；E2–E5、E10–E13、E15 都在 Design decisions 里有对应的一条；「7b」「7c 审核后确认的事实」（颜色词、自相矛盾的数、比较对象、符号定义、面板说明一行、缩写的全称、指向的目标页真的讲到、代码块不滚动、测试让看似合理的错误实现失败、一句一个全角冒号）在 Global Constraints 里，三页按它查过。
- **占位：** 计划里没有「TBD」「待补」；每个新文件都给了完整内容，每处修改都有原文和改成。
- **一致性：** 联动 key 在图（`src/lib/`、组件）、单元测试、解法的 `@hl`、MDX 的维度表和图注、E2E、README 里写法一致（`weight`、`kv`、`ttft`；`tile`、`rescale`、`skip`、`order`、`merge`；`waste`、`shared`、`cow`、`table`）。TS 和 Python 是同一组规则，测试锁定的数相同：同一个模型和假设的 GPU 算出的 decode 一步和 prefill 的时间；同一张 8 × 8 的分数表（`FA_S`）算出的第 6、7 行的 logsumexp 和 split-KV 每段的 logsumexp；同一串分配事件得到的块表（分页 A [0, 5]、B [1, 2]、C [3, 4]；写时复制 A [0, 3]、B [1, 4]、C [1, 2]）和引用计数。
- **数字：** 每个任务的 Vitest、pytest、页面、E2E、题库数字和「预期的数字」一节一致，增量逐个任务对过（11 + 15 + 9 个单元测试，9 + 17 + 16 个 pytest，三页的 spec 各 8 个 × 2 个项目，6 + 6 + 5 道题）。
- **重放：** 计划的文字在 `3769f43` 的一份新副本上从 Task 1 重放到 Task 6，每个任务的提交信息和演练树一样，最后的 tree 和演练树逐字节相同（见「8a 决定」）。
