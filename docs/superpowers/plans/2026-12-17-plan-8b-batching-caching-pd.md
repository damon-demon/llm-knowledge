# Plan 8b：Continuous batching、prefix caching、KV 分层缓存、PD 分离 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 第二阶段第 5 批（inference 模块，D61）的第二份计划。8a 写了 inference 模块的前三页（prefill-decode、flash-attention、paged-attention）；8b 接着写 order 4–7 的四页：continuous batching、prefix caching、KV 分层缓存与卸载、PD 分离，共 20 题。另外按前沿文件 D 节之后「8b」一条，从第 2 批的 train-inference-mismatch、第 3 批的 parallel-thinking、第 4 批的 hybrid-architectures 和 8a 的 prefill-decode、paged-attention 各加一句指过来（没有 `reviewed: true` 的页面被改）。

本计划登记三个缩写：`LRU`（`topic: 'prefix-caching'`，Task 4）、`RDMA`（`topic: 'kv-tiered-cache'`，Task 6）、`PD`（`topic: 'pd-disaggregation'`，Task 8）。做完以后 inference 模块有 7 个知识点、37 道题。约定见 `.superpowers/sdd/batch1-conventions.md`；本计划的决定追加在那里的「8b 决定」一节（计划作者已经先写好了一版，执行时按实际情况更新）。本计划写成后放在 `docs/superpowers/plans/2026-12-17-plan-8b-batching-caching-pd.md`。

| 知识点 | order | 图 | 手撕 | 题数 |
|---|---|---|---|---|
| `continuous-batching`（Continuous batching：迭代级调度与 chunked prefill） | 4 | Compare（`BatchTimelinePanel`，三个面板，示意）：一张 GPU 最多同时跑 3 个请求，4 个请求（A、B、C 在 0 毫秒到达，prompt 64、32、48，输出 7、3、9 个 token；D 在 8 毫秒到达，prompt 256，输出 5 个）在静态 batch、迭代级调度、chunked prefill（预算 96 个 token）下的时间线；一步的时间按假设的 $2 + n/16$ 毫秒算；读数是每个请求的 TTFT 和相邻两个 token 的最大间隔、全部做完的时间和步数；维度表 3 行 × 4 列 | 选做，纯 Python：`continuous_batching.py`（`simulate`、`ttft`、`max_gap`，没有手撕题） | 5 |
| `prefix-caching`（Prefix caching：radix tree、前缀命中与驱逐） | 5 | Stepper（`RadixCacheStepper`，5 步，示意）：容量 12 个 token 的 radix tree，请求都以 4 个 token 的系统提示开头。① A 全部新算；② B 命中 4 个，A 的边从中间切开；③ C 命中 6 个；④ D 要腾地方，删掉最久没用过、没被锁住的叶子，更旧但被锁住的留着；⑤ 混合模型每 4 个 token 存一份状态，E 命中 6 个只能用 4 个 | 必做，纯 Python：`prefix_caching.py`（`RadixCache` 的 `match`、`split`、`request`、`release`、`evict`，`usable_prefix`） | 5 |
| `kv-tiered-cache`（KV 分层缓存与卸载：显存、主机内存与固态硬盘） | 6 | Explorable（`KvTierExplorer`，示意，带宽和算力是假设）：滑块是前缀长度（1K 到 128K）、KV 存在哪一层（主机内存 32 GB/s、经 RDMA 从别的机器 12.5 GB/s、本地固态硬盘 4 GB/s）和模型（GQA 8 个 KV head、MHA 32 个，都按 prefill-decode 的 8B 模型）；对数轴上是读回和重新 prefill 的时间和两条线的交点 | 选做，纯 Python：`kv_tiered_cache.py`（`kv_bytes_per_token`、`load_time`、`recompute_time`、`crossover`、`TieredCache`，没有手撕题） | 5 |
| `pd-disaggregation`（PD 分离：prefill 与 decode 分到不同的 GPU） | 7 | Compare（`PdTimelinePanel`，两个面板，示意）：同样 4 个请求（A、B 在 0 毫秒到达，prompt 32，输出 12；C、D 在 6、10 毫秒到达，prompt 192，输出 4）、同样两张卡，放在一起（每张卡 chunked prefill，预算 64）和分开（一张 prefill 卡、一张 decode 卡，KV 每个 token 传 1/32 毫秒）的时间线，调度用 Task 1 的模拟器；维度表 2 行 × 5 列（间隔、KV 传输、并行方式、利用率、负载） | 选做，纯 Python：`pd_disaggregation.py`（`kv_transfer_time`、`prefill_ttft`、`pd_ratio`） | 5 |

**Architecture:**
- **Task 1、3、5、7 是四张图，各排在用它的知识点之前。**
  - 数据和几何放在 `src/lib/`，是纯函数，用 Vitest 测；组件用 `renderToStaticMarkup` 测。
  - `BatchTimelinePanel`、`PdTimelinePanel` 是 Compare 面板里的静态组件（构建时渲染，不加 `client:` 指令），按 `kind` 画一个面板；`PdTimelinePanel` 的调度直接调用 Task 1 的 `simulate`，不另写一套。`RadixCacheStepper` 是 Stepper（`client:visible`），画图的是命名导出的 `RadixFigure({ step })`；`KvTierExplorer` 是 Explorable（`client:visible`），画图的是命名导出的 `KvTierPlot({ T, link, model })`，重算的时间直接用 8a 的 `src/lib/prefill-decode.ts`。单元测试直接渲染这两个，不经过滑块和按钮。
- **Task 2、4、6、8 各写一个知识点：** 解法和 pytest（`solutions/inference/`，8a 已经建了这个目录）、内容（MDX，`src/content/topics/inference/`）、E2E，以及已有页面的指向和 `related`。代码里带 `@hl` 的行和图联动。四个解法都是纯 Python（`kv_tiered_cache.py` 用标准库的 `OrderedDict`、`pd_disaggregation.py` 用 `math`），不导入别的解法。
- **模块从 3 页变成 7 页：** 模块页、首页、`samples.spec.ts`、`smoke.spec.ts` 都按 `src/content` 自动算，不用改；8a 的两个 spec 里断言「模块页只有三张卡片」和「`related` 有几个」的几行跟着改（Task 2、4、6、8）。
- **已有页面只加指向、改 `related`：** 一共 45 处「原文 / 改成」。
  - 20 处的原文在 8a 之前就有，锚在 9 个位置上：README 的三个固定位置（图组件清单、联动 key 清单、现有的解法）各用 4 次，`src/data/glossary.ts` 的词条列表末尾用 3 次，train-inference-mismatch 的一句和 `related`、parallel-thinking 的一句和 `related`、hybrid-architectures 的一句各用 1 次。
  - 9 处的原文在 8a 的页面和 spec 里（prefill-decode 的两句和 `related`、paged-attention 的两句和 `related`、`prefill-decode.spec.ts` 一行、`paged-attention.spec.ts` 两行），各用 1 次。
  - 另外 16 处的原文是本计划前面的任务写的（Task 2、4、6 写的页面、spec 和 8a 页面的 `related`，Task 6、8 改）。
  - 前两类在末尾「依赖已有页面的原文」一节逐条列出，每条都给了对不上时怎么办；8a 页面上的四句只锚一小段，标「8a 页面，执行前要复核」。`src/styles/viz.css` 另有 4 处「末尾追加」（Task 1、3、5、7），不用原文。
- **缩写和 `related` 在用到的那个任务里补齐。** 构建检查 `related` 必须双向、指向的知识点必须存在，所以每个任务把两边一起改；反向链接排在新页面写好以后，否则构建会因为 `related` 指向不存在的页面而失败。前面的页面指向后面的页面（prefix-caching → kv-tiered-cache、continuous-batching 和 kv-tiered-cache → pd-disaggregation）在后面那一页的任务里加。

**Tech Stack:**
- Astro 7.5（static）+ MDX、React 19（`@astrojs/react`）
- Vitest 4（`react-dom/server` 的 `renderToStaticMarkup`）、Playwright
- Python 3.12+ / pytest 9。四个解法都是纯 Python。
- 不新增依赖

**相关文档：**
- Spec：`docs/superpowers/specs/2026-12-14-llm-interview-review-site-design.md`。主要看 §3 里 inference 那一行、§5.2 头部字段、§5.3 手撕代码、§7.2 交互组件（Explorable、Stepper）、§7.3 对比规则、§7.4 联动、§9 准确性、§10 质量检查。
- 前沿检索：`.superpowers/sdd/phase2-batch5-frontier.md`。相关的条目：
  - A 节：A4 continuous-batching、A5 prefix-caching、A6 kv-tiered-cache、A7 pd-disaggregation，以及它们引用的 B、C 条目（B3、B4 混合模型的 prefix caching、B9、B19、B20、B21、B27、B28）。
  - D 节：表格的第 4–7 行和表格之后的说明（8b 的反向链接、建议的 `related`、题目 id 前缀 `batching-`、`prefix-cache-`、`kv-tier-`、`pd-disagg-`、解法文件名、要登记和不要写的缩写、可复用的图元、写作口径、要核对的 [记忆] 条目）。TraCT 只引 2612.13607（D61）。
  - E 节（D61：全部按建议执行，D61 的偏离见「8a 决定」）：E3（batch 不变性在 continuous-batching 只写服务端的原因，RL 一侧的修正留在 train-inference-mismatch）、E4、E10（已有页面只加一句）、E5（缩写）、E11、E15（2026 年 6 月以后的论文只放面试追问）、E12（对比题）、E13（示意数据和假设的硬件数字）。
- 第 1 批约定和 5a–8a 的决定：`.superpowers/sdd/batch1-conventions.md`（4a 终审的措辞、「5c 审核后确认的事实」里的公式宽度规则、「6a」到「7c 审核后确认的事实」、「8a 决定」，以及控制方在 8a 合并时追加的「8a 审核后确认的事实（8b 起照用）」）。
- 上一份计划：`docs/superpowers/plans/2026-12-17-plan-8a-prefill-flash-paged.md`，格式和检查顺序与本计划一样。
- 内容范例：`src/content/topics/inference/paged-attention.mdx`（Compare + 维度表）、`src/content/topics/inference/prefill-decode.mdx`（Explorable）、`src/components/viz/FlashAttentionStepper.tsx`（Stepper 的写法）、`src/components/viz/PrefillDecodeExplorer.tsx` 和 `src/lib/prefill-decode.ts`（Explorable 的写法；Task 5 复用 `MODEL`、`HW`、`weightBytes`、`attnFlops`）、`src/components/compare/Compare.astro`。

**前置条件和分支：** 8a（`plan-8a-prefill-flash-paged` 分支上的 6 个任务、审核修正和终审修正）已经合进 `main`（`f8cb535`）；本计划提交在 `plan-8b-batching-caching-pd` 分支上（控制方从 `main` 建），执行也在这个分支上。计划作者演练和重放用的 base 就是 `f8cb535`。开始前确认：

```bash
git switch plan-8b-batching-caching-pd
test -f docs/superpowers/plans/2026-12-17-plan-8b-batching-caching-pd.md && test -f docs/superpowers/plans/2026-12-17-plan-8a-prefill-flash-paged.md && test ! -e src/content/topics/inference/continuous-batching.mdx && test ! -e src/content/topics/inference/prefix-caching.mdx && test ! -e src/content/topics/inference/kv-tiered-cache.mdx && test ! -e src/content/topics/inference/pd-disaggregation.mdx && test ! -e solutions/inference/continuous_batching.py && grep -q "^title: Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT$" src/content/topics/inference/prefill-decode.mdx && grep -q "^title: FlashAttention 1/2/3：分块、online softmax 与 split-KV$" src/content/topics/inference/flash-attention.mdx && grep -q "^title: PagedAttention：分页的 KV cache、块表与写时复制$" src/content/topics/inference/paged-attention.mdx && grep -q "^title: 训推不一致与修正$" src/content/topics/alignment-rl/train-inference-mismatch.mdx && grep -q "^title: 并行思考：从独立采样到原生并行推理$" src/content/topics/reasoning/parallel-thinking.mdx && grep -q "^title: 混合架构：线性层与 attention 层怎么配比$" src/content/topics/architectures/hybrid-architectures.mdx && grep -q "^title: MHA / MQA / GQA / MLA$" src/content/topics/transformer/attention-variants.mdx && grep -q "^export function prefillOne" src/lib/prefill-decode.ts && grep -q "^export const attnFlops" src/lib/prefill-decode.ts && ! grep -q "term: 'LRU'\|term: 'RDMA'\|term: 'PD'" src/data/glossary.ts && echo "ready for plan 8b"
```

Expected：打印 `ready for plan 8b`。没有打印就停下，找控制方确认分支。然后按末尾「依赖已有页面的原文」一节的检查命令逐条确认；有对不上的，按那一节的说明处理。

## Design decisions

1. **任务顺序和 order。** `BatchTimelinePanel`（Task 1）→ continuous-batching（2）→ `RadixCacheStepper`（3）→ prefix-caching（4）→ `KvTierExplorer`（5）→ kv-tiered-cache（6）→ `PdTimelinePanel`（7）→ pd-disaggregation（8）。order 按前沿文件 D 表：4、5、6、7，接在 8a 的三页后面。PD 分离的图用 continuous-batching 的模拟器，KV 分层缓存的图用 prefill-decode 的模型和假设的 GPU，所以这两页排在后面。
2. **2026 年 6 月以后的论文（arXiv 编号 2606 起）严格只放进面试追问（D36、E11、E15）。**
   - 它们不出现在 keyPoints、stats、summary、正文的 `Callout`、「直觉」「推导」、图注和图里的文字里（D39）；只在题目答案里以「**追问：…**」开头的段落里出现，写成「2026 年的 2609.07883」，限定词照搬摘要（「摘要说」「认为」），摘要没写的设置写明「没写」。本计划用到的：continuous-batching 的 2608.14376（CoRun）、2609.07883、2611.06977（BlockLock）、2612.08824；prefix-caching 的 2608.30310（Tail-Replay）、2612.07603（StateTier）；kv-tiered-cache 的 2609.16215、2610.30791（Gandalf）、2610.41508（HiState）；pd-disaggregation 的 2606.16264（Tropical）、2607.02043、2612.13607（TraCT，D61：只引这一篇，不引 2512.18194）。
   - 2601.17768（LLM-42）、2603.20397（综述）早于 2026 年 6 月。LLM-42 读了相关小节，进了 continuous-batching 的答案；综述只作检索的索引，页面不引、不进 `papers`。Orca 不在 arXiv 上，Thinking Machines Lab 的博客、vLLM 的设计文档也不是论文，按 `url` 条目放进 `papers`（年份照发表的年份：Orca 2022、博客 2025、设计文档 2026）。
3. **对比题：四页各一道（E12）。** `batching-compare`、`pd-disagg-compare` 是 Compare 页的；`prefix-cache-compare`（Stepper：五个请求各命中几个、新算几个，删掉哪个叶子、为什么更旧的那个留着，混合模型为什么只能用 4 个）和 `kv-tier-compare`（Explorable：GQA、16K 时从固态硬盘和主机内存读回和重算各要多久，换成 MHA、经 RDMA 呢，为什么有的组合没有交点）是 Stepper 和 Explorable 页的，照 6a–8a 的做法。题干都以「对照本页「图示」一节，」开头，只比图里画出来的东西。**要用户在批次审核时确认 `prefix-cache-compare` 和 `kv-tier-compare`**：不同意的话改成「概念」题（id、题数不变），对应 spec 里「↑ 回看图示对比」的计数（`.qi__fig`）和 `data-type="对比"` 的计数改成 0。
4. **四张图的示意和假设（E13）。** 图里的数都在 `src/lib/` 里按公式或模拟器精确算出，图注都有「示意」二字；带宽和算力都是假设值，图注、读数和正文都写「假设」，不当作哪一款 GPU 或哪一种链路的规格。
   - **一步的时间（Task 1、7）：** $c_0 + c_1 n$ 毫秒，$c_0 = 2$、$c_1 = 1/16$，$n$ 是这一步处理的 token 数（decode 每个请求 1 个，prefill 的块按块长）。prompt 长度都是 16 的倍数，KV 每个 token 传 1/32 毫秒，每个时刻都是二进制里精确的小数，TS 和 Python 算出的读数逐位相同。这个模型只表示「一步的时间随 token 数线性增长、有一个固定开销」，不代表哪个模型和 GPU；没有 attention 随上下文变长的那一项、没有显存上限，图注写明。
   - **KV 读回和重算（Task 5）：** 重算照 8a 的 `prefillOne`（8B 稠密模型、假设的 GPU 4 TB/s、600 TFLOPs/s，线性层和 attention 各取读写和计算的较大者）；读回是字节数除以假设的带宽（主机内存 32 GB/s、经 RDMA 12.5 GB/s、本地固态硬盘 4 GB/s），不算延迟、不和计算重叠，图注写明。MHA 只把 KV head 从 8 改成 32，参数量不变（只为了看 KV 字节数的影响）。
   - **radix tree（Task 3）：** 容量 12 个 token、状态每 4 个 token 存一份，都取得很小，图注写「示意」；真实系统按显存里放得下的 token 数（SGLang）或按块（vLLM 默认块长 16）算。
5. **continuous-batching 的图（Task 1，`BatchTimelinePanel`）。** 三种策略只在三处不同：static 只在 batch 空了才收新请求、做完的请求等整批结束才一起离开；static 和 iteration 的 prefill 一步做完整段；chunked 每一步先放 decode，再按到达顺序用 prefill 块把 96 个 token 的预算填满，没做完的 prefill 不出 token。读数：静态 batch 整批 28 毫秒才结束，D 的 TTFT 38.0 毫秒；迭代级调度里 D 的整段 prompt 和 A、C 的 decode 放在同一步，A、C 最长隔 18.1 毫秒；chunked prefill 里 D 的 prompt 分 94、94、68 三块，A、C 最长隔 8.0 毫秒，C 的 TTFT 推迟到 13.1 毫秒、D 的是 29.7 毫秒。联动 key：`join`、`chunk`、`gap`。Task 2 的 `simulate` 用同一个算法，测试锁定同样的读数。
6. **prefix-caching 的图（Task 3，`RadixCacheStepper`）。** A、C 做完就放掉，B、D 一直在跑（引用计数 1）。① A 全部新算 6 个；② B 命中 4 个，A 的节点切成 S1–S4 和 a1 a2，只算 b1 b2 b3；③ C 沿 S1–S4、a1 a2 命中 6 个，只算 c1 c2，缓存 11 个；④ D 要新算 3 个，11 + 3 超过 12，删掉最久没用过的叶子 c1 c2（t3），更旧的 b1 b2 b3（t2）因为 B 还在跑留下；⑤ 换成混合模型，E 的 KV 命中 6 个，状态每 4 个 token 存一份，只能用 4 个，重算 3 个。联动 key：`match`、`split`、`lock`、`evict`、`ckpt`。Task 4 的 `RadixCache` 走同一串请求，测试锁定同样的命中、切开和删掉的节点。
7. **kv-tiered-cache 的图（Task 5，`KvTierExplorer`）。** 滑块按 2 的幂取前缀长度（$2^{10}$ 到 $2^{17}$，初值 16K），层的初值是固态硬盘，模型的初值是 GQA。读回和重算的线性项都和长度成正比，只有 attention 的平方项让长前缀更该读回：每个 token 读回比重算的线性层还快时没有交点（主机内存，以及 GQA 经 RDMA），否则交点是 $T^{*} = 2F(m/B - 2P/F)/a - 1$（GQA 从固态硬盘约 13.6K，MHA 经 RDMA 约 34.1K、从固态硬盘约 233.4K，最后一个在图外）。联动 key：`recompute`、`load`、`cross`（没有交点时那一行不带 key）。Task 6 的 `load_time`、`recompute_time`、`crossover` 用同一套公式，测试锁定同样的时间和交点。
8. **pd-disaggregation 的图（Task 7，`PdTimelinePanel`）。** 放在一起：A、C 在第 1 张卡、B、D 在第 2 张卡（按到达顺序轮流分），每张卡最多同时跑 4 个请求，chunked prefill 预算 64。分开：prefill 卡只做 prompt、出第一个 token（迭代级调度，整段 prefill），KV 传完以后按传完的先后进 decode 卡排队，decode 卡只做 decode。读数：放在一起 A、B 最长隔 6.0 毫秒，C、D 的 TTFT 20.3、20.4 毫秒，全部做完 38.9 毫秒；分开时 TTFT 6.0、6.0、14.0、24.0 毫秒，最长的间隔 3.1、3.1、8.3、8.1 毫秒（都是第一个间隔，KV 传输加一步），全部做完 46.2 毫秒，prefill 卡跑了 34.0、decode 卡跑了 31.8 毫秒。这组请求故意让 prompt 的计算多、输出少：一比一的卡数对它不合适，D 在 prefill 卡上排队，`pd-disagg-compare` 的答案照实说。联动 key：`gap`、`transfer`、`queue`。
9. **解法和测试（纯 Python）。**
   - `continuous_batching.py`（Task 2）：离散时间的调度器 `simulate(requests, policy, slots, budget, c0, c1)`、`ttft`、`max_gap`。测试 8 个：static 整批一起结束、先做完的占着位置；static 一批开跑以后有空位也不收；迭代级调度在 B 离开的下一步收进 D，D 的整段 prompt 拉长 A、C 的间隔；chunked 先放 decode 再填满 96 个 token 的预算；三种策略每一步都是 $2 + n/16$ 毫秒、每个 token 只处理一次（参数化成 3 个）；预算大，TTFT 短、间隔长。读数都和 Task 1 的图一样。
   - `prefix_caching.py`（Task 4）：`RadixCache` 的 `match`、`split`、`request`、`release`、`evict` 和 `usable_prefix`。测试 5 个：图里五个请求的命中、新算和删掉的叶子；从边的中间切开；切开时正在跑的请求的引用计数两半都留着；删最久没用过的、没锁住的叶子；混合模型的命中截到存了状态的位置。
   - `kv_tiered_cache.py`（Task 6）：`kv_bytes_per_token`、`load_time`、`recompute_time`（线性层和 attention 各取读写和计算的较大者）、`crossover`、按 token 数算容量、按最近使用往下一层挤的 `TieredCache`。测试 9 个：KV 字节数；读回是字节数除以带宽；重算的两个 `max(...)` 两边都走到；重算和读回之比随前缀长度变大；交点和没有交点；`TieredCache` 挤出最久没用的往下一层、命中以后放回第一层、容量按 token 数算、再放一次更新顺序。
   - `pd_disaggregation.py`（Task 8）：`kv_transfer_time`（整段传和按层传）、`prefill_ttft`（M/D/1）、`pd_ratio`。测试 7 个：整段传等整段；按层传每层传得比算得快时只露出一层、慢时排起队；按层传不比整段差、不比一层好；M/D/1 的平均 TTFT 和负载到 1 时的无穷大；DistServe 的 2 张 prefill 卡、1 张 decode 卡；卡数向上取整、跟着 prompt 和输出的比例走。
   - 三组孪生实现（continuous-batching 的调度、prefix-caching 的 radix tree、kv-tiered-cache 的读回和重算）两边都有能区分方案的测试：每个「确认测试抓得住典型的错误」一步写了另一边对应的那个错误。PD 的图直接调用 Task 1 的 `simulate`，没有另一份实现；`pd_disaggregation.py` 算的是图里没画的传输、排队和配比。
10. **写作口径（前沿文件 D 节、「8a 审核后确认的事实」）。**
    - **论文的数带测试设置：** 加速比和利用率都带「相对谁、在什么硬件（型号和张数）、什么模型、batch 和负载」，论文没写的写「没写」（「论文没写模型」「摘要没写模型和 GPU」）；系统论文的「up to」写「最多」；摘要和正文的数不同、几个版本不同时写明用的是哪个（Sarathi-Serve 写 v3 的摘要，Mooncake 写 v5 的 trace）。同一个数在一页里只有一种写法；同一个说法在 keyPoints、summary、`stats`、推导和答案里限定词一致。
    - **continuous batching：** 迭代级调度是 Orca 提出的（Orca 的叫法是 iteration-level scheduling，后来常叫 continuous batching）；Orca 也把新请求的整段 prompt 和正在 decode 的请求放进同一步（Sarathi-Serve 叫 hybrid batch），间隔照样被拉长，chunked prefill 才给它设上限。batch 不变性只写服务端为什么会变（batch 大小随负载变，chunked prefill 和 prefix caching 改变一个请求被切成几段），RL 一侧的修正留在 train-inference-mismatch（E3）。
    - **prefix caching：** 前缀命中是精确的，不改变输出（同样的 token、同样的位置，KV 一样）；CacheBlend 这类复用不在开头的片段才是近似的。混合模型里 SSM 层的状态原地更新、退不回前缀，命中只能截到存了状态的位置。SGLang 的「先删最久没用过的叶子」和引用计数照 v2 §3 的写法（v1 是「递归地删叶子」）；饿死只写论文说的「可能」，不写哪些请求。
    - **KV 分层缓存：** 读回的时间和前缀长度成正比，重新 prefill 的线性层也和长度成正比，只有 attention 的平方项让长前缀更该读回；每个 token 读回比重算的线性层还快时，前缀多长都是读回快。图里的带宽是假设值，CachedAttention 测到的主机内存带宽（PCIe 4.0 约 26 GB/s）照论文写。
    - **PD 分离：** 分开消掉的是 prefill 对 decode 间隔的干扰和两段共用并行方式的限制，代价是 KV 要传、两边的卡数要配比；chunked prefill 能给间隔设上限，但 prefill 的块还是和 decode 挤在同一步里（DistServe §2.2 说是拿 TTFT 换 TPOT）。DistServe 的 13B 例子是理想情况下的估算；KV 传输不到 0.1% 是 KV 走机器内的 NVLink 时测的，不说明跨机器的网络传得便宜。Splitwise、Mooncake 和 2607.02043 用的是相邻两个 token 的间隔，DistServe、Tropical 用 TPOT，页面照各自的定义写。goodput 在用到的地方定义（满足 SLO 的前提下能服务的最大请求率，写出达标率的目标）。
    - 硬件数字只在两种地方出现：图里的假设值（写「假设」），和论文的设置（照论文写型号和张数，比如「16 张 A100-40GB」「4 张 A100-80GB」）。
11. **联动 key**（每页里一个 key 只表示一种东西，见下表）。
12. **缩写（E5，D61）。**
    - 登记 `LRU`（`topic: 'prefix-caching'`，Task 4）、`RDMA`（`topic: 'kv-tiered-cache'`，Task 6）、`PD`（`topic: 'pd-disaggregation'`，Task 8）。新登记的缩写第一次出现时写出全称或中文：prefix-caching 唯一一处 `LRU` 写「LRU（Least Recently Used，先删最久没用过的）」（写「最近最少使用」会和同一行后面的「倍」一起命中「少…倍」的 `grep`）；kv-tiered-cache 第一处 `RDMA` 写「RDMA（远程直接内存访问）」；pd-disaggregation 的标题就是「PD 分离：prefill 与 decode 分到不同的 GPU」。
    - 正文里不写：`SSD`（这个缩写在本站是 Structured State Space Duality，写「固态硬盘」）、`DRAM`（写「主机内存」）、`COW`（写「写时复制」）、`FIFO`、`LFU`（写「先进先出」「按使用频率」）、`TBT`、`ITL`（写「相邻两个 token 的间隔」）、`AFD`（写「attention 和 FFN 分开部署」）、`DP`、`EP`、`PP`、`FA2`、`FA3`、`IO`、`GEMM`、`GEMV`、`SM`。每个页面任务的完整检查里有一条 `grep -nwE` 核对（论文标题里的不算）。
    - 正文用到的其他全大写词都已登记（`GPU`、`CPU`、`KV`、`GQA`、`MHA`、`MLA`、`TTFT`、`TPOT`、`SLO`、`HBM`、`LLM`、`MoE`、`TP`、`FP16`、`FP32`、`BF16`、`FFN` 等）。放进反引号的模型名和术语：continuous-batching 的 `GPT-3`、`Qwen3-235B-A22B-Instruct-2507`、`Qwen3-8B`、`Llama-3.1-8B-Instruct`、`LLaMA-13B`、`Yi-34B`；prefix-caching 的 `Jamba-1.5-Mini`；kv-tiered-cache 的 `OPT-175B`、`LLaMA-65B`、`LLaMA-13B`、`PF-B15`；pd-disaggregation 的 `OPT-66B`、`OPT-175B`、`CXL`。`stats` 的 `label` 里的模型名不加反引号（D49：纯文字），`OPT` 这类会被当成缩写的名字不进 `stats`。
    - 论文名、方法名和系统名直接写：Orca、SARATHI、Sarathi-Serve、vLLM、SGLang、RadixAttention、Marconi、CacheBlend、CachedAttention、FlexGen、Mooncake、DistServe、Splitwise、LMCache、CoRun、BlockLock、Tail-Replay、StateTier、Gandalf、HiState、Tropical、TraCT、LLM-42。
    - 标题、`summary`、`stats` 的 `label` 和 `value`、词条的 `full` / `zh` / `desc` 是纯文字（D49）：没有 `$` 公式和反引号，也不能有没登记的全大写词。
13. **`related`（8b 做完以后）。** continuous-batching `[prefill-decode, train-inference-mismatch, pd-disaggregation]`；prefix-caching `[paged-attention, parallel-thinking, kv-tiered-cache]`；kv-tiered-cache `[paged-attention, prefix-caching, pd-disaggregation]`；pd-disaggregation `[prefill-decode, continuous-batching, kv-tiered-cache]`。已有页面：prefill-decode 加 continuous-batching（Task 2）、pd-disaggregation（Task 8），变成 4 个；paged-attention 加 prefix-caching（Task 4）、kv-tiered-cache（Task 6），变成 4 个；train-inference-mismatch 加 continuous-batching（Task 2）；parallel-thinking 加 prefix-caching（Task 4）；hybrid-architectures 已经 5 个，不改；flash-attention 不改。
14. **已有页面的最小改动（E4、E10）。** 被改的页面都不改 `reviewed`、`updated`；没有 `reviewed: true` 的页面被改。
    - train-inference-mismatch（第 2 批，等用户审）：`mismatch-sources` 答案里「batch 不变性」那一条末尾加一句指向 continuous-batching（Task 2），`related` 加 continuous-batching。
    - parallel-thinking（第 3 批，等用户审）：「原生并行」一节「共用前缀的 KV cache」后面加一个括号指向 prefix-caching（Task 4），`related` 加 prefix-caching。
    - hybrid-architectures（第 4 批，等用户审）：`hyb-arch-kv` 答案的最后一句后面加一句指向 prefix-caching（Task 4），`related` 不改。
    - prefill-decode（8a）：`prefill-metrics` 答案里 TPOT 那一条加一个括号指向 continuous-batching（Task 2）、「例子」一段末尾加一句指向 pd-disaggregation（Task 8），`related` 加两页。
    - paged-attention（8a）：「共用的前缀」一段末尾加一句指向 prefix-caching（Task 4）、`paged-preempt` 答案「换出到 CPU」一段末尾加一句指向 kv-tiered-cache（Task 6），`related` 加两页。
    - 8a 的页面上把纯文字换成指向，这四句只锚最短的一小段（「依赖已有页面的原文」一节标了「8a 页面，执行前要复核」）。改了什么都列进「8b 决定」，让用户在批次审核时一起看。
15. **指向还没有的页面和模块只写纯文字。** inference 模块里 8c–8d 才写的页面（投机解码、量化、长上下文的 KV 压缩等），以及 hardware、long-context、distributed 等还不存在的模块，都只写事实，不加链接、不按标题指。已有的页面按标题指过去（见 Global Constraints 的标题列表）。
16. **图里文字的宽度和命中（D43、D41、D48）。** 四张图里每类 SVG 文字都由各自的 spec 用 `getComputedTextLength()` 量过，不超过格子、行或列的宽度减 3（每边至少 1.5）。细线（排队的虚线、最长间隔的线、读回和重算的曲线）都有一条透明的命中线或命中路径（`__hit`），E2E 对准细线外面、命中线里面的一点悬停，确认联动；radix tree 里 token 上的字 `pointer-events: none`，不挡住格子。要接鼠标的格子都有填充色（D48）。面板的说明（`note`）在 1280 上一行放下。
17. **只读了摘要的论文。** 本计划读了原文核对的是 2026 年 6 月以前的论文和两篇非论文资料（见「核对过的数字」）；2026 年 6 月以后的 12 篇只用了 arXiv 摘要，措辞照摘要，限定词照搬。论文的推测写「推测」「认为」，结论写「说」「测到」。

### 联动 key

| 页面 | key | 图里 | 代码里（`@hl` 行） |
|---|---|---|---|
| continuous-batching | `join` | 排队的虚线、TTFT 那一列、维度表「新请求何时加入」一列 | `simulate` 里 `r = waiting.pop(0)` |
| | `chunk` | prefill 的块、维度表「prefill 怎么放」一列 | `take = left if policy != "chunked" else min(left, budget - used)` |
| | `gap` | 最长间隔的线、最大间隔那一列、维度表「token 间隔」一列 | `max_gap` 里 `return max(b - a for a, b in zip(r["out"], r["out"][1:]))` |
| prefix-caching | `match` | 命中的节点、命中那一行 | `match` 里 `k = common_len(child.tokens, tokens[n:])` |
| | `split` | 第 ② 步切出来的下半段、切开那一行 | `split` 里 `node.tokens = node.tokens[k:]` |
| | `lock` | 引用计数大于 0 的节点下面的小字 | `request` 里 `x.ref += 1` |
| | `evict` | 删掉的叶子、删掉那一行 | `evict` 里 `leaf = min(leaves, key=lambda x: x.last)` |
| | `ckpt` | 第 ⑤ 步状态没存的节点、存了状态的位置、那一步的读数 | `usable_prefix` 里 `return hit // interval * interval` |
| kv-tiered-cache | `recompute` | 重算的线和它上面的点、重算那一行 | `recompute_time` 里 `attn = max(tokens * kv_per_token / hbm_bw, 4 * hidden * layers * pairs / peak)` |
| | `load` | 读回的线和它上面的点、读回那一行 | `load_time` 里 `return tokens * kv_per_token / bandwidth` |
| | `cross` | 交点、交点那一行 | `crossover` 里 `return 2 * peak * per_token / (4 * hidden * layers) - 1` |
| pd-disaggregation | `gap` | 最长间隔的线、最大间隔那一列、维度表「decode 的间隔」一列 | 没有代码 |
| | `transfer` | KV 传输的横条、维度表「KV 传输」一列 | `kv_transfer_time` 里 `return x + (layers - 1) * max(0.0, x - c)` |
| | `queue` | 排队的虚线、TTFT 那一列、维度表「负载」一列 | `prefill_ttft` 里 `return service + rate * service * service / (2 * (1 - load))` |

### 核对过的数字

计划作者和三个核对 agent 从 arXiv 取原文（HTML 默认是最新版，图里的数从 PDF 读）、读了对应小节核对，括号里是读的版本；标「摘要」的只读了 arXiv 摘要页。前沿文件里标 [记忆] 的条目（Orca 的迭代级调度、SGLang 的按缓存调度和饿死、vLLM 自动 prefix caching 的块哈希、CachedAttention、Mooncake 的数、DistServe 和 Splitwise 的 goodput）都在下面核对过。**事实核对时请重新读一遍这些小节**，尤其是「最需要核对的事实」（「8b 决定」里列出）。

**版本：** 几个版本之间数字或说法不同的，页面都标了版本或避开了那个数：
- 2403.02310（Sarathi-Serve）v1 的摘要是 `Falcon-180B` 最多 6.9 倍、Yi-34B 最多 2.8 倍；v2、v3 是 Mistral-7B 2.6 倍（没有「最多」，基线 vLLM）、Yi-34B 最多 3.7 倍。页面写 v3。
- 2312.07104（SGLang）v1 写「递归地删叶子」、摘要最多 5 倍；v2 写「先删最久没用过的叶子」和引用计数、最多 6.4 倍，定理 3.1 和饿死那一句只在 v2。页面写 v2，不写 6.4 倍（它同时算上了程序内的并行和压缩的有限状态机，不只是 RadixAttention）。
- 2407.00079（Mooncake）v1 的标题是「Mooncake: Kimi's KVCache-centric Architecture for LLM Serving」，v2–v5 是现在的标题；v5（2026 年 10 月）改了 trace 的数：平均输入 8,590 个 token（v3、v4 是 7,590），KV 池从 1,000 块加到 50,000 块时命中率 34% → 55%（v3、v4 是 30% → 50%）。页面写 v5。
- 2403.19708（CachedAttention）v1、v2 的标题是 AttentionStore，摘要的数也不同（v1 88%、8.2 倍、56%）；页面写 v3。
- 2401.09670（DistServe）v1、v2 的摘要是 4.48 倍、10.2 倍，v3 是 7.4 倍（对 `DeepSpeed-MII`、聊天）和 12.6 倍（对 vLLM、摘要）；页面不写这几个数，只写 §1 的 13B 例子。
- 2311.18677（Splitwise）v2 论文 PDF 的摘要和 arXiv 摘要页的措辞不同（「same cost and power budgets」）；页面不写 Splitwise 的吞吐倍数，只写按层传和实测露出的时间。
- TraCT 有两篇不同的论文：2512.18194（「Rack-Scale」，5 位作者，Dynamo）和 2612.13607（「Rack Scale」，6 位作者，vLLM 的插件）；页面只引后者（D61）。

**各页的数：**
- **continuous-batching**
  - Orca（OSDI 2022，USENIX 的论文 PDF，§3、§4、§6）：请求级 batch 的两个问题（先做完的出不去、新来的进不来）；迭代级调度和 selective batching（attention 不合批：它没有参数，合批省不了读权重）；新请求的整段 prompt 和正在 decode 的请求放在同一步；第一次调度时按这个请求的 `max_tokens` 预留 KV；36.9 倍是同一中位延迟（每个生成 token 190 毫秒）下的一个点：`GPT-3` 175B、16 张 A100-40GB、合成负载（prompt 32 到 512、输出 1 到 128、不出结束符），每秒 6.81 对 0.185 个请求，对 FasterTransformer。论文不用 continuous batching 这个词。
  - 2308.16369（SARATHI，全文 v1，§5.4）：`LLaMA-13B`、一张 A6000，chunk 256 和 512 时 prefill 的损失在 20% 和 10% 以内，chunk 64 时 prefill 的总时间约是原来的 5 倍；基线是只做 prefill 或只做 decode 的调度，不是 Orca。
  - 2403.02310（Sarathi-Serve，全文 v3，摘要、§3.2、§4.2、§4.3、§5.4.1）：stall-free 的顺序是先放所有 decode、再放没做完的 prefill、再把新请求切块填满预算；预算由相邻 token 间隔的 SLO 和 chunked prefill 的开销决定，严格和宽松的 SLO 下 512 和 2048（一次 profiling 选）；第 1 块的 K、V 被后面的块读 $N - 1$ 次；块很小时 prefill 的 attention 仍然受算力限制；chunk 512 时 prefill 最多慢约 25%、2048 时几乎没有开销（Yi-34B、两张 A100、张量并行）；257 对 256 多 32% 是「某些情况下」；§3.2 说 Orca 建议用更小的 batch 压住尖峰。论文用相邻 token 间隔（P99）和 TTFT 的中位数，不用 TPOT。
  - Thinking Machines Lab 的博客（2025 年 9 月）：`Qwen3-235B-A22B-Instruct-2507`、temperature 0、同一个 prompt 采样 1000 次、每次 1000 个 token，得到 80 种结果，最多的一种出现 78 次，第 103 个 token 开始分叉；变的是 batch 大小（随服务器负载变）；attention 还要对「一个请求被切成几段」不变（先写 KV 和页表再算，split-KV 固定段长、不固定段数）；`Qwen3-8B`、一张 GPU（型号没写）、1000 个请求：vLLM 默认 26 秒、未优化的确定性版本 55 秒、改进 attention 以后 42 秒。
  - 2601.17768（LLM-42，相关小节）：SGLang 打开确定性模式以后离线吞吐降 24% 到 36%（`Llama-3.1-8B-Instruct`、H100 PCIe、SGLang 0.5.3rc0）。
  - 2026 年 6 月以后（摘要）：2608.14376（CoRun；batch 不变的 kernel 延迟高出 2 倍多、吞吐最多降 74%）、2609.07883（方法叫 SLOWeave，不在标题里；基线是「最好的固定 chunk」，没写模型、GPU，也没说是模拟还是实测）、2611.06977（BlockLock；延迟降 53.5% 到 55.0%、吞吐高 115.2% 到 122.2%，对 vLLM 的 batch 不变模式、同样的工作量，摘要没写这个范围对应哪个模型和 GPU）、2612.08824（最多高 50%，基线没写是哪一种）。
- **prefix-caching**
  - 2312.07104（SGLang，全文 v2，v1 对照，§3、§6.2、§6.3、附录 A.1）：radix tree 放在 CPU 上；先删最久没用过的叶子，正在用的（引用计数大于 0）不删；缓存和正在跑的请求共用一个池；离线批处理时按命中的前缀长度排序（「最长共享前缀优先」等价于深度优先，定理 3.1 要求缓存不小于最长的请求），可能饿死，留作以后的工作；ShareGPT 上 100 个没有可复用前缀的请求跑 74.3 秒、管理树 0.2 秒（没写模型和 GPU）；Chatbot Arena 一个月，`LLaVA-Next-34B` 和 `Vicuna-33B` 的命中率 52.4% 和 74.1%；图像用哈希做键。
  - vLLM 的自动 prefix caching 设计文档（2026 年 6 月 23 日修订的版本）：块的哈希由父块的哈希、这一块的 token 和额外的哈希（LoRA、多模态、cache salt）算出，cache salt 只进第一块；只缓存满块；引用计数为 0 的块按最久没用的顺序排在空闲队列里，一个请求的块倒着放回队尾（最后一块最先被删）；空闲块就是缓存，分配新块时才真正删掉。没有「同样最后使用时间时怎么排」的规则。
  - 2309.06180（vLLM，全文 v1，§4.4、§6.5）：共享前缀是服务方事先预留的物理块；§6.5 不在两轮对话之间留 KV。
  - 2411.19379（Marconi，全文 v3，v1 对照，§3、§5.1、评测）：SSM 状态大小固定、原地更新、不能截短；状态通常是一个 token 的 KV 的 10 到 100 倍，7B 混合模型 10K token 的序列要 17.4 GB，是同样大小的 Transformer 的 3.3 倍；vLLM+ 每 32 个 token 的块存一份状态，25.0% 的块的 KV 被用上、状态只有 0.4%；只在分叉点和最后一个 decode 出来的 token 处存，每个序列最多两份；删的时候按 $S(n) = \mathrm{recency}(n) + \alpha \cdot \mathrm{flop\_efficiency}(n)$；SWEBench 上命中率平均是 vLLM+ 的 34.4 倍（LMSys 4.5 倍、ShareGPT 7.3 倍，7B 混合模型）；P95 TTFT 在 ShareGPT 上最多降 71.1%（103.3 毫秒）、在 SWEBench 上最多降 617.0 毫秒（46.8%），`Jamba-1.5-Mini`、四张 A100-40GB。Marconi 没有给现有系统的存状态间隔。
  - 2405.16444（CacheBlend，全文 v3，v1 对照）：复用不在开头的片段，改正位置编码、挑出约 15%（默认的重算比例）的 token 重算，是近似的。
  - 2026 年 6 月以后（摘要）：2608.30310（Tail-Replay；近似重建状态；5% 到 10% 的重放预算保住 92.8% 到 99.9% 的质量，32K 前缀上 TTFT 比整段 prefill 快 9.1 到 14.3 倍，比的是整段 prefill，不是存状态的缓存）、2612.07603（StateTier；运行中的状态 FP32、缓存的副本 int8，吞吐最多是 SGLang 最好的精确配置的 2.2 倍）。
- **kv-tiered-cache**
  - 2403.19708（CachedAttention，全文 v3，§2.4、§3.2.1、§3.2.2、§3.3、§4.3.2、§4.3.3、§4.3.7）：ShareGPT 73% 的对话有多轮，多轮的 prefill 里最多 99% 在重算历史；`LLaMA-65B`、4 张 A100 上 prefill 2K 个 token 约 360 毫秒、从主机内存读回这 2K 个 token 的 KV（5 GB）约 192 毫秒；按层读（算第 $l$ 层时读第 $l+1$ 层）和读缓冲区；`LLaMA-13B`、一张 GPU、batch 16、1K 历史加 100 个新 token：只按层读短 35%，加读缓冲区短 61%；异步写回让 prefill 的时间短 13% 到 15%；往前看的窗口提前把会话从硬盘读到主机内存，命中率 86%，最久没用先删 58%、先进先出 48%（128 GB 主机内存、10 TB 固态硬盘）；只用显存缓存时命中率几乎是 0，加主机内存 1.7% 到 19.1%，再加固态硬盘 71% 到 90%（四个模型，4 张 A100-80GB）；PCIe 4.0、16 条通道实际约 26 GB/s；固态硬盘带宽不到 5 GB/s。
  - 2407.00079（Mooncake，全文 v5，§5.2、§6、§8.1.3、trace 一节）：KV 池用集群里的 CPU、主机内存和固态硬盘，经 RDMA 搬；测试机每台网卡最多 800 Gbps（8 张 A800-SXM4-80GB，不是 H800）；prefill 按层读写、和计算重叠；trace 的数见「版本」；只有 §6.2 的规则（估计的额外 prefill 时间比传输短时重算），没有带宽的门槛。
  - 2303.06865（FlexGen，全文 v2，表 2）：`OPT-175B`、一张 16 GB 的 T4（208 GB 主机内存、1.5 TB 固态硬盘），提示 512、生成 32，权重和 KV 压到 4 bit、等效 batch 144 时每秒 1.12 个 token，不压缩 0.69 个；是吞吐导向的批处理，不是复用。摘要里没有「最多 100 倍」。
  - 2026 年 6 月以后（摘要）：2609.16215（模拟；三层容量 1、8、64；73.02 倍、62.04 倍来自容量，不来自放置策略；batch 1 的 decode 在它的设置里受算力限制）、2610.30791（Gandalf；寿命平均延长 7.3 倍）、2610.41508（HiState；p99 TTFT 比 vLLM-Marconi 和 SGLang-HiCache 最多快 5.73 倍和 5.44 倍，两个公开的 coding agent trace，没写模型和 GPU）。
- **pd-disaggregation**
  - 2401.09670（DistServe，全文 v3，v1、v2 核对数字，§1、§2.2、§2.3、§3.1、§3.3、§4、§6.1、§6.3、§7）：§1 的 13B 例子（A100-80GB、输入 512、输出 64，90% 达标；放在一起约 1.6 rps，单独 prefill 5.6、decode 10，2 张 prefill、1 张 decode 每卡 3.3，2.1 倍，理想情况下的估算）；§2.2、§2.3 互相干扰和共用并行方式，chunked prefill 拿 TTFT 换 TPOT，每块都重读前面的 KV；§3.1 把一张 prefill 卡看成 M/D/1 队列；§3.3 `OPT-66B` 一个 512 token 的请求 KV 1.13 GB，每秒 10 个要 11.3 GB/s（约 90 Gbps），所以用机器内的 NVLink；§4 为两段分别搜并行方式和副本数、decode 从 prefill 拉 KV；§6.1 测试机之间只有 25 Gbps；§6.3 `OPT-175B`、ShareGPT 上传输不到所有请求总时间的 0.1%（KV 走 NVLink）；§7 离线、不看延迟的任务可能更适合 chunked prefill，卡很少时不分开更简单。
  - 2311.18677（Splitwise，全文 v2，第 IV-C、VI-A、IV 节）：按层传和计算重叠，prompt 很短时整段传；实测露出约 8 毫秒（A100、200 Gbps）和 5 毫秒（H100、400 Gbps），论文没写模型；混合池、prefill 用新卡、decode 用旧卡或限功率的卡。页面不写节号（罗马数字的节号会被构建当成缩写）。
  - 2407.00079（Mooncake，全文 v5，§5.2、§6.1、§7.2、§7.3、§8.1.3）：调度器按命中的前缀长度和排队估 TTFT；decode 忙不过来时在 prefill 之前就拒绝（early rejection），prefill 和 decode 的负载会此起彼伏；约 75% 是重放的 trace、10 个 prefill 加 10 个 decode 实例对 20 个 vLLM 实例（TTFT 上限 30 秒、相邻 token 间隔 0.1 秒），模型是仿 LLaMA2-70B 结构的模型，不是生产环境的测量。
  - 2605.28302（摘要、引言，§2、§4–§5 略读）：只看 MoE，`DeepSeek-V3.2`、128 张 B200，按模型估算；吞吐上放在一起用 chunked prefill 赢下多数比较，attention 和 FFN 分开部署赢在延迟。
  - 2026 年 6 月以后（摘要）：2607.02043（A100 集群、2 个 prefill 加 2 个 decode 节点；P95 TTFT 里 prefill 只占 2% 到 23%；`DeepSeek-V2-Lite`、vLLM，P95 TTFT 最多降 81%、SLO 达标率最多提高 79%）、2606.16264（Tropical；「up to 2.09 more requests」，没有「倍」字，没写模型和 GPU）、2612.13607（TraCT；1 个 prefill、1 个 decode 实例、ShareGPT、100 个并发会话，平均 TTFT 是 LMCache 的 1/2.6、P99 的 1/3.0、goodput 1.9 倍，摘要没写「最多」，也没写模型和 GPU）。
- **计划作者自己算的（不是论文的数）：** 四张图的全部读数（Design decision 5–8）；`batching-budget`、「推导」里的 54.25、44.25、46.25、18.125、22.375、35.125 毫秒；`prefix-cache-calc` 的 131072 字节、$7.93 \times 10^{13}$ 和 $9.36 \times 10^{12}$ FLOPs、132.2 和 15.6 毫秒、约 79%；`kv-tier-compare`、`kv-tier-calc` 和「推导」的读回、重算、交点、门槛（4.9 GB/s、19.7 GB/s）、会话数和藏得住藏不住的新 token 数；`pd-disagg-transfer`、`pd-disagg-ratio` 的 256 MiB、56.4 毫秒、5.37 和 0.17 毫秒、85.9 和 31.2 毫秒、4.76 GB/s、43 Gbps 和 172 Gbps、M/D/1 的 93 和 320 毫秒、上限 17.7 个。

### 维度表和公式的余量

计划作者在演练树（`main` 的 `f8cb535` 加 Task 1–8 的提交）上用 `npx astro preview --port 4396 --host 127.0.0.1` 量过（执行时换成 4399）；表格余量是 1280 宽时表格容器宽减去表格按 `max-content` 排开的宽度，公式余量是每个 `.katex-display` 的 `clientWidth` 减去 `.katex-html > .katex-base` 的总宽，答案全部展开；代码块是每个 `pre` 和 AnnotatedCode 的 `.ac__code` 的 `scrollWidth − clientWidth`：

| 页面 | 表格余量（1280） | display 公式 | 最小余量 1280 / 390 | 390 页面横向溢出 | 390 会滚动的公式 | 1280 会滚动的代码块 |
|---|---|---|---|---|---|---|
| continuous-batching | 88px（760 − 672） | 5 | 497 / 87px | 0 | 无 | 无 |
| prefix-caching | 没有表格 | 4 | 524 / 114px | 0 | 无 | 无 |
| kv-tiered-cache | 没有表格 | 4 | 513 / 103px | 0 | 无 | 无 |
| pd-disaggregation | 171px（760 − 589） | 4 | 488 / 78px | 0 | 无 | 无 |

每个公式的余量（1280 / 390）：continuous-batching 推导里 $t_{\text{step}}$ 631 / 221、$T$ 630 / 220、$g$ 598 / 188、$g \le$ 657 / 247、$R$ 497 / 87；prefix-caching 推导里 $h$ 676 / 266、$F$ 524 / 114、$M$ 624 / 214、$p'$ 671 / 261；kv-tiered-cache 推导里 $t_{load}$ 666 / 256、$t_{re}$ 552 / 142、两者之比 513 / 103、$T^{*}$ 543 / 133；pd-disaggregation 推导里 $t_{tx}$ 678 / 268、$t_{exp}$ 488 / 78、$\bar{t}_{\text{TTFT}}$ 525 / 115、$n_p$ 和 $n_d$ 528 / 118。四页的答案里都没有 display 公式。

被改的已有页面在 1280 上：prefill-decode、paged-attention、parallel-thinking、hybrid-architectures 的 `pre` 和 AnnotatedCode 都不滚动；train-inference-mismatch 的 AnnotatedCode 超出 112px，是改动之前就有的（D62 的全站清单），本计划不碰。390 上各页的 `pre` 和 AnnotatedCode 在自己的框里滚动、两个维度表在 `cmp__table-wrap` 里横向滚动（8a 的 paged-attention 也是这样），页面没有横向溢出。

## Global Constraints

- **端口：** 绝不使用、也不探测 4321 端口（本机另有一个无关的服务）。
  - E2E 只用这一种方式运行：`env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`。只跑某个文件时在后面加路径，例如 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/continuous-batching.spec.ts`。4399 是 6a–8a 执行时用的端口；控制方指定别的端口时，全文的 4399 一起换（计划作者演练时用的是 4396）。
  - E2E 测的是 `dist/`，改了代码或内容要先 `npm run build`。
  - Playwright 的 `webServer` 会复用已经在这个端口上的服务：跑 E2E 前先停掉自己开的 preview，否则测到的是旧的 `dist`。同一个检查出口只占一个端口；端口上已经有别人的服务时换一个空端口，不要动别人的进程。
  - 跑完用 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 确认没有输出，也就是没有残留进程。停服务只停自己开的，按 `lsof` 查到的 PID 停（`astro preview` 在有的终端里会自己转到后台，`Ctrl+C` 停不掉时按 PID 停；进程名显示成 `node …/astro.mjs preview`）。跑完也查一下有没有自己留下的无头 Chromium。
  - 只监听本机：预览用 `npx astro preview --port 4399 --host 127.0.0.1`，不绑定 `0.0.0.0`。
- **每个任务的检查顺序：** `npm run typecheck` → `npx vitest run` → `npm run test:py` → `npm run build` → E2E 全量 → 题数和措辞的 `grep`、`papers` 的核对。每一步的预期输出写在任务里。只加单元测试的任务也跑 E2E 全量：它的数字应该不变。本地 E2E 全量大约 2 分钟。机器负载很高时，偶尔有和本计划无关的测试在 `page.goto` 或点击上超时；单独重跑那个 spec 能过的，不算失败。
- **依赖：** 不新增任何 npm 或 Python 依赖。
- **日志和备份：** 写进 `.superpowers/sdd/8b-logs/`（`.superpowers/` 已经 gitignore；开始前 `mkdir -p .superpowers/sdd/8b-logs`），不要只放在 `/tmp`。这个目录里已经有计划作者演练时的日志和快照（`rec/`、`tmpl/`、`wip/`、`t*-*.log`、几个脚本），不用管，备份文件的名字和它们不冲突。
- **测量工具就地运行：** `.superpowers/sdd/tools/measure.mjs`、`pre-scroll.mjs` 在仓库根目录直接 `node .superpowers/sdd/tools/…` 运行，不要拷进仓库根目录。
- **Python：** 用 `npm run test:py`，有 `.venv/` 就用里面的 Python。不要往全局 Python 里 `pip install`。只跑一个文件时在后面加路径：`npm run test:py -- solutions/inference/test_continuous_batching.py`。
  - 做「确认测试抓得住典型的错误」那几步时，先执行 `find solutions -name __pycache__ -prune -exec rm -rf {} +`，并在命令前加 `PYTHONDONTWRITEBYTECODE=1`：同一秒内改了文件、文件大小又没变时，Python 会用旧的 `.pyc`。加 `-o addopts=` 能看到失败的测试名。
  - 这几步改的文件都还没提交：恢复要靠备份，**不要用 git 的检出或还原命令恢复文件**，那会把同一任务里其他还没提交的修改也一起冲掉。改之前 `cp <文件> .superpowers/sdd/8b-logs/<文件名>.bak`，看完 `cp` 回来，再用 `cmp` 确认和备份一样。
- **import 路径：**
  - `src/lib/**` 和 `src/components/viz/**` 用相对路径（`../../lib/continuous-batching`），因为 Vitest 没有 `@/` 别名；
  - MDX 和 `.astro` 用 `@/`；
  - 解法和测试按模块名 import：`from continuous_batching import simulate, ttft, max_gap`、`from prefix_caching import RadixCache, usable_prefix`、`from kv_tiered_cache import TieredCache, crossover, kv_bytes_per_token, load_time, recompute_time`、`from pd_disaggregation import kv_transfer_time, pd_ratio, prefill_ttft`。`pytest.ini` 不用改。
- **内容规则：**
  - 界面和正文用中文，技术术语保留英文。只用公开资料，网站对整个互联网公开。使用包容性用语。
  - 新页面的头部：`reviewed: false`、`updated: 2026-12-17`；不用 YAML 锚点和 `<<:` 合并键。被改的已有页面不改 `updated`，也不改 `reviewed`。
  - YAML 的普通标量（不加引号的字符串）里不能有「空格 + 冒号 + 空格」。keyPoints 不能以反引号开头，最多 5 条（schema 的上限）。
  - `related` 只能指向已经存在的知识点，而且必须双向，最多 8 个。构建检查，`samples.spec.ts` 也查。每个任务结束时都要双向成立。
  - 正文的二级标题只有 `## 直觉`、`## 图示`、`## 推导`、`## 手撕`，按这个顺序。「面试追问」和「论文」由页面自动生成。
  - 题目 `id` 用 kebab-case、全站唯一，前缀：`batching-`、`prefix-cache-`、`kv-tier-`、`pd-disagg-`。
  - 题目 `type` ∈ 概念 / 对比 / 计算 / 开放 / 手撕。答案是 Markdown + KaTeX。正文和答案都**不用表格**，用列表。
  - 「对比」题只写本页图示里真的画出来的对比，题干以「对照本页「图示」一节，」开头：每道对比题都会出现「↑ 回看图示对比」。
  - 论文的 `year` 用 arXiv 编号的年份（`2403.02310` 是 2024，`2601.17768` 是 2026）；没有 arXiv 编号的按 `url` 条目放进 `papers`（Orca 的 USENIX 论文页、Thinking Machines Lab 的博客、vLLM 的设计文档）。`papers` 按 arXiv id 排序（`url` 条目按日期插进去），标题和别的页面已有的写法一致（2309.06180 在 prefill-decode、paged-attention、prefix-caching 三页写法相同；2407.00079 在 kv-tiered-cache、pd-disaggregation 两页写法相同）。页面里按 id 引用的论文都进 `papers`（每个页面任务的完整检查里有一条命令核对），没引用的不进。
  - **2026 年 6 月以后的论文（D36）：** 见 Design decision 2。本计划里的内容已经按这个要求写好，照抄即可，不要自行增补数字。
  - keyPoint 写单篇论文的结论时带上 arXiv 号。
  - 全大写缩写（至少两个大写字母）必须已经登记在 `src/data/glossary.ts`，否则构建失败。代码、公式、反引号、链接地址、MDX 组件的属性、论文标题里的不算；头部的 `title`、`summary`、`keyPoints`、`stats` 的 `label` 和题目都要算。本计划登记的见 Design decision 12。每个新登记的缩写在正文里第一次出现时写出全称或中文（词表的弹出说明不算）。
  - **写作口径：** 见 Design decision 10。
  - 措辞（4a 终审）：
    - 乘一个小于 1 的数写「乘上 x」或「降到原来的 1/x」（TraCT 的 TTFT 写「是 LMCache 的 1/2.6」），不写「缩小 x 倍」「少 x 倍」；完整检查里的 `grep` 查「缩小」「少…倍」（同一行里先有「少」后有「倍」就会命中，所以同一段里写倍数时不用「少」，也不写「最近最少使用」）；
    - 引用别的页面写「〈页面标题〉那一页」，引用本页写「本页「〈节名〉」一节」，不写「下一题」，也不用「一节」指别的页面；
    - 正文里的数学符号放进 `$…$`，代码标识符放进反引号（`simulate`、`usable_prefix`）；
    - 一句话里不出现两个全角冒号（页面标题里的冒号不算）。
  - 「6a」到「7c 审核后确认的事实」照用：给写作者看的话不要漏进页面（「窗口内」「带作者的限定」）；限定词要同步；注释跟着正文改；2026 年 6 月以后的论文 id 也不进图注和图里的字（D39）；多个版本时标版本；公式记号全页一致；孪生实现两边都有能区分方案的测试；人工看一遍要做全四种（1280 / 390 × 亮 / 暗）加悬停；事实核查改了一句，全页找同一说法的兄弟句；「它」紧跟在另一个主语后面时写出主语；两种做法叠加时不要写「或者」；百分点和百分比分开写；标题、`summary`、`stats`、词条是纯文字（D49）；数值性质写清条件；颜色词两个主题都成立（写「颜色淡」、主色、警示色，不写「越深 / 越浅」「浅紫」「全白」）；论文自相矛盾时两个都写；比较的对象照论文；每页自己定义符号；面板的说明在 1280 上一行放下；结论还是推测看论文自己怎么说；只对部分情形成立的说法写条件；理由归给说这句话的论文；指向别页时目标页要真的讲到；答案里的代码块在 1280 不横向滚。
  - **「8a 审核后确认的事实」（8b 起照用）：** 基准测试的数带测试设置（没写的写「论文没写模型和 GPU」）；只对部分结构成立的话带条件，兄弟句一起改；同一个数在一页里只有一种写法；罗马数字的表号和节号不写（Splitwise 的第 IV-C 节在页面上不写节号）；评审给的替换文字也要过缩写和禁用词检查；统计口径写清楚（按每个间隔还是按每个请求）；一页里一个符号只有一个意思（pd-disaggregation 的带宽写 $b$，不和图里的请求 B 混）；「它」紧跟在另一个主语后面时写出主语；测试里每个 `max(...)` 两边都走到、非默认参数也测、引用计数至少三个序列共用、argmax 类的断言让最大值不在第一个位置、组件测试每一步断言没有 `<!-- -->`；新页的 AnnotatedCode 在 1280 上也不横向滚动（`pre-scroll.mjs` 的 `scrollingAc`）；red E2E 在构建时就失败时，另外证明 spec 不是空的。
  - 引用的页面标题要和页面头部的 `title` 完全一致：「Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT」「FlashAttention 1/2/3：分块、online softmax 与 split-KV」「PagedAttention：分页的 KV cache、块表与写时复制」「MHA / MQA / GQA / MLA」「训推不一致与修正」，以及本计划的四页「Continuous batching：迭代级调度与 chunked prefill」「Prefix caching：radix tree、前缀命中与驱逐」「KV 分层缓存与卸载：显存、主机内存与固态硬盘」「PD 分离：prefill 与 decode 分到不同的 GPU」。
  - 指向还没有的页面和模块只写纯文字，不加链接（Design decision 15）。
  - 手机上的行内代码：正文里不要写很长的行内代码。`smoke.spec.ts` 在 390 宽下检查每一页有没有横向溢出，在 1280 宽下检查维度表。
  - 公式宽度（5c 的教训）：1280 宽下不能有被截断的公式；不要用 `\qquad` 把两个式子连成一行（pd-disaggregation 的 $n_p$、$n_d$ 用 `\quad`）；答案里的公式要短；公式里的中文 `\text{…}` 也算宽度；量每个 display 的余量是不是负的，不要只看能不能滚动。
  - 代码块宽度（7c、8a 的教训）：答案里的代码块和 AnnotatedCode 在 1280 上不能横向滚动（`scrollWidth − clientWidth ≤ 0`），注释写短、不要对齐注释，长的 `def` 一行拆成两行；每个页面任务的量宽度一步用 `pre-scroll.mjs` 核对。
  - 表格余量：维度表在 1280 上的余量至少 30px（CI 的 Linux 字体约宽 1.2%）。格子写短，要说的放进答案和图下的说明。
  - MDX 里组件属性不能出现 `>`（例如 `=>`、`->`）。正文里公式以外不要写 `{`、`}`。`ComparePanel` 的 `note`、`from` 是纯文字，反引号会原样显示，不要在里面写反引号。
- **图：**
  - 颜色只用 `src/styles/tokens.css` 的变量。文字只用 `--text`、`--text-2`、`--accent`、`--warn-text`；主色方块上的字用 `--on-accent`。本计划没有新的文字和背景组合，`tests/unit/contrast.test.ts` 不用改。
  - CSS 只追加到 `src/styles/viz.css` 末尾，不改已有规则。类名前缀：`cbt__`（Task 1）、`rdx__`（Task 3）、`kvt__`（Task 5）、`pdt__`（Task 7）。
  - HTML 元素（读数的行）要能高亮，就在自己那一节里写 `[data-hl-on]` 的规则；SVG 元素用全站的通用规则（`--link-hl` 的描边）。
  - 要接鼠标的 SVG 方块不要 `fill: none`（接不到指针事件）：用表面色或警示色的底填充；细线加透明的命中线（Design decision 16）。
  - SVG 里的文字宽度要实测（D43）：见 Design decision 16。
  - React 组件里相邻的文字节点之间，`renderToStaticMarkup` 会插入 `<!-- -->`：一段文字里有变量时，用一个模板字符串写成一个文字节点（组件已经这样写了，单元测试都断言没有 `<!-- -->`）。
  - 组件单元测试用 `renderToStaticMarkup`。E2E 只用 `toHaveText` / `toContainText` / 计数 / 属性 / 计算样式断言，不比较 HTML。
  - 手机上的点击：E2E 在 390 的项目里用 `tap`，不用 `click`（`viz-helpers.ts` 的 `point()` 已经这样做）。Stepper 的按钮、Explorable 的滑块用 `hydrate()` 等水合以后再操作。
  - 测试要能区分方案：每个任务的「确认测试抓得住典型的错误」一步写了换一种实现时应该失败的测试。
  - 每张图都要在 1280×800 和 390×844 下、亮色和暗色主题下各看一遍（Task 2、4、6、8 的「人工看一遍」）。
- **修改已有文件：** 每处修改都写成「原文 / 改成」两个代码块。
  - 原文在文件里恰好出现一次，可能只是一行里的一段（例如 README 的长段落、答案里的一句）。
  - 代码块末尾的换行只是排版，不算在原文里；原文是一整句时，替换只换这一句。
  - 用编辑工具做精确替换，不要凭印象重写整段。
  - 「末尾追加（前面空一行）」是在文件末尾先加一个空行，再加代码块的内容和一个换行（代码块的第一行不是空行）。
  - 原文是 8b 之前就有的那些，对不上时按「依赖已有页面的原文」一节处理。
- **网址：** 线上地址是 `/llm-knowledge/<module>/<id>/`，本地 preview 的 base 是 `/`。E2E 里写相对路径（`inference/continuous-batching/`）。
- **分支与提交：** 在 `plan-8b-batching-caching-pd` 分支上工作，每个任务一个提交，提交信息逐字使用任务里给的。`git add` 只加任务里列出的文件（不要 `git add -A`；`node_modules` 可能是符号链接）。git 的用户名和 noreply 邮箱已经配好，不要改 git config。不要 push、不要合并，由控制方合并和部署。
- **评审快照：** 评审要拷一份树时，`node_modules` 用 `cp -cR` 克隆，不要软链（「7a 审核后确认的事实」）；同时跑的两个评审用不同端口。

---

## File Structure

| 文件 | 职责 | 任务 |
|---|---|---|
| `src/lib/continuous-batching.ts`、`src/components/viz/BatchTimelinePanel.tsx`、`tests/unit/continuous-batching.test.tsx`（新） | 离散时间的调度模拟器和 continuous-batching 的 Compare 面板；PD 分离的图也用这个模拟器 | 1 |
| `src/styles/viz.css`（末尾追加） | `cbt__`、`rdx__`、`kvt__`、`pdt__` 各一节 | 1、3、5、7 |
| `solutions/inference/continuous_batching.py` + `test_continuous_batching.py`（新） | 调度器、TTFT、最大间隔（纯 Python） | 2 |
| `src/content/topics/inference/continuous-batching.mdx`（新；Task 8 改 `related` 和一句） | 知识点内容 | 2 |
| `src/content/topics/alignment-rl/train-inference-mismatch.mdx`（改） | 一句指向、`related` | 2 |
| `src/content/topics/inference/prefill-decode.mdx`（改，8a；Task 2、8） | 两句指向、`related` | 2、8 |
| `tests/e2e/continuous-batching.spec.ts`、`prefix-caching.spec.ts`、`kv-tiered-cache.spec.ts`、`pd-disaggregation.spec.ts`（新；前三个在后面的任务里改「指过来的页」那个测试） | 每个新知识点的 E2E，也查别的页面指过来 | 2、4、6、8 |
| `tests/e2e/prefill-decode.spec.ts`、`tests/e2e/paged-attention.spec.ts`（改，8a） | `#related` 的个数、模块页的卡片 | 2、4、6、8 |
| `src/lib/prefix-caching.ts`、`src/components/viz/RadixCacheStepper.tsx`、`tests/unit/prefix-caching.test.tsx`（新） | radix tree 和 prefix-caching 的 Stepper | 3 |
| `solutions/inference/prefix_caching.py` + `test_prefix_caching.py`（新） | radix tree：插入、匹配、切边、锁、驱逐，混合模型的可用前缀（纯 Python） | 4 |
| `src/content/topics/inference/prefix-caching.mdx`（新；Task 6 改 `related` 和一句） | 知识点内容 | 4 |
| `src/data/glossary.ts`（改） | 登记 `LRU`（Task 4）、`RDMA`（Task 6）、`PD`（Task 8） | 4、6、8 |
| `src/content/topics/inference/paged-attention.mdx`（改，8a；Task 4、6） | 两句指向、`related` | 4、6 |
| `src/content/topics/reasoning/parallel-thinking.mdx`、`src/content/topics/architectures/hybrid-architectures.mdx`（改） | 一句指向；parallel-thinking 的 `related` | 4 |
| `src/lib/kv-tiered-cache.ts`、`src/components/viz/KvTierExplorer.tsx`、`tests/unit/kv-tiered-cache.test.tsx`（新） | 读回和重算的曲线、交点，kv-tiered-cache 的 Explorable | 5 |
| `solutions/inference/kv_tiered_cache.py` + `test_kv_tiered_cache.py`（新） | 读回、重算、交点、按最近使用往下挤的分层缓存（纯 Python） | 6 |
| `src/content/topics/inference/kv-tiered-cache.mdx`（新；Task 8 改 `related` 和一句） | 知识点内容 | 6 |
| `src/lib/pd-disaggregation.ts`、`src/components/viz/PdTimelinePanel.tsx`、`tests/unit/pd-disaggregation.test.tsx`（新） | 放在一起和分开的时间线（用 Task 1 的模拟器），pd-disaggregation 的 Compare 面板 | 7 |
| `solutions/inference/pd_disaggregation.py` + `test_pd_disaggregation.py`（新） | KV 传输时间、M/D/1 的 TTFT、卡数配比（纯 Python） | 8 |
| `src/content/topics/inference/pd-disaggregation.mdx`（新） | 知识点内容 | 8 |
| `README.md`（改） | 图组件、联动 key、现有的解法 | 1–8 |

## 预期的数字

**基线：** 计划作者在 `main` 的 `f8cb535`（8a 合并、审核修正和终审修正都做完）的副本上跑了一遍完整检查，又在上面逐个任务演练、再在另一份新副本上从头重放了一遍：Vitest 87 个文件 642 个测试、pytest 451、65 页、E2E `839 passed`、`11 skipped`、题库 280 道（概念 85、对比 51、计算 48、开放 54、手撕 42），首页「推理优化」的卡片是「3 个知识点 · 17 题」，「手撕代码」是「46 个知识点 · 47 题」。和「8a 决定」里的终态相比只有 pytest 多 1 个（8a 的终审修正加的）。

> `main` 在 8b 开始前如果又有提交改了测试的个数，下表每一格按同样的差值平移；**增量**（最后一列）不变。开始前先跑一次完整检查，记下实际的基线。

每个任务结束时：

| 任务结束后 | Vitest（文件 / 测试） | pytest | 页面 | E2E passed / skipped | 题库 | 增量从哪来 |
|---|---|---|---|---|---|---|
| 开始前（8a 终态） | 87 / 642 | 451 | 65 | 839 / 11 | 280 | — |
| Task 1 | 88 / 652 | 451 | 65 | 839 / 11 | 280 | `continuous-batching.test.tsx` 10 个 |
| Task 2 | 88 / 652 | 459 | 66 | 857 / 11 | 285 | `test_continuous_batching.py` 8 个；本页 1 页；`continuous-batching.spec.ts` 8 个 × 2 个项目 + samples 2 个 |
| Task 3 | 89 / 669 | 459 | 66 | 857 / 11 | 285 | `prefix-caching.test.tsx` 17 个 |
| Task 4 | 89 / 669 | 464 | 67 | 875 / 11 | 290 | `test_prefix_caching.py` 5 个；`prefix-caching.spec.ts` 8 × 2 + 2 |
| Task 5 | 90 / 682 | 464 | 67 | 875 / 11 | 290 | `kv-tiered-cache.test.tsx` 13 个 |
| Task 6 | 90 / 682 | 473 | 68 | 893 / 11 | 295 | `test_kv_tiered_cache.py` 9 个；`kv-tiered-cache.spec.ts` 8 × 2 + 2 |
| Task 7 | 91 / 690 | 473 | 68 | 893 / 11 | 295 | `pd-disaggregation.test.tsx` 8 个 |
| Task 8 | 91 / 690 | 480 | 69 | 911 / 11 | 300 | `test_pd_disaggregation.py` 7 个；`pd-disaggregation.spec.ts` 8 × 2 + 2 |

skipped 一直是 11：新的 spec 不写只在一个项目里跑的 `test.skip`。

**站点级的数字：**
- 题库：Task 2 后 285 道（概念 87、对比 52、计算 49、开放 55、手撕 42），Task 4 后 290 道（89、53、50、55、43），Task 6 后 295 道（91、54、51、56、43），Task 8 后 300 道（概念 92、对比 55、计算 52、开放 57、手撕 44）。8b 加了 20 道：continuous-batching 5（概念 2、对比、计算、开放各 1）、prefix-caching 5（概念 2、对比、计算、手撕各 1）、kv-tiered-cache 5（概念 2、对比、计算、开放各 1）、pd-disaggregation 5（概念、对比、计算、开放、手撕各 1）。
- 首页卡片：「推理优化」从「3 个知识点 · 17 题」到 Task 2 后「4 个知识点 · 22 题」、Task 4 后「5 个知识点 · 27 题」、Task 6 后「6 个知识点 · 32 题」、Task 8 后「7 个知识点 · 37 题」；「手撕代码」从「46 个知识点 · 47 题」到 Task 2 后「47 个知识点 · 47 题」、Task 4 后「48 个知识点 · 48 题」、Task 6 后「49 个知识点 · 48 题」、Task 8 后「50 个知识点 · 49 题」（四页都有 `## 手撕` 一节，continuous-batching、kv-tiered-cache 没有手撕题）；其他模块不变。
- 模块页 `/inference/`：Task 8 后 7 张卡片，新的四张都写「5 道面试题 · 含手撕」。
- E2E 里的这些数字由 `tests/e2e/content.ts` 在测试时读 `src/content` 算出，不用手改测试；Task 2、4、6、8 的完整检查用 `grep` 核对一次题数。

---

## Tasks

### Task 1: continuous-batching 的图（`BatchTimelinePanel`）

**推荐模型：** standard（离散时间的调度模拟器；时间常数取二进制精确的数）

**Files:**
- Create: `src/lib/continuous-batching.ts`、`src/components/viz/BatchTimelinePanel.tsx`、`tests/unit/continuous-batching.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `cbt__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`Board`（`width`、`height`、`label`、`framed`）。页面里在 Compare 里用 `<BatchTimelinePanel kind="static|iteration|chunked" />`，不加 `client:` 指令（Task 2）。
- Produces：
  - `src/lib/continuous-batching.ts`：`CbPolicy`（`'static' | 'iteration' | 'chunked'`）、`CB_POLICIES`、`CbRequest`（`name`、`arrival`、`prompt`、`output`）、`CB_REQUESTS`（A 0/64/7、B 0/32/3、C 0/48/9、D 8/256/5：到达毫秒 / prompt 长度 / 输出 token 数，输出含 prefill 产出的第一个）、`CB_SLOTS`（3）、`CB_BUDGET`（96）、`CB_C0`（2）、`CB_C1`（0.0625）、`CbOptions`（`slots`、`budget`、`c0`、`c1`）、`CbWork`（`name`、`kind: 'prefill' | 'decode'`、`tokens`）、`CbStep`（`start`、`end`、`tokens`、`work`）、`CbResult`（`name`、`arrival`、`prompt`、`output`、`admit`、`out`、`release`）、`simulate(requests, policy, opts)` → `{ reqs, steps }`、`ttft(r)`、`maxGap(r)`、`maxGapAt(r)`、`cbRun(policy)`（图里那一组请求的结果，缓存）、`prefillSpans(policy, name)` → `[开始, 结束, token 数][]`、`fmtMs`（一位小数）；几何 `CB`（`W` 240、`H` 126、`X0` 18、`X1` 234、`TMAX` 56、`Y0` 8、`ROW` 24、`BAR` 10、`AXIS_Y` 106）、`cbX(t)`、`cbY(i)`、`CB_TICKS`。
  - `src/components/viz/BatchTimelinePanel.tsx`：默认导出 `BatchTimelinePanel({ kind })`：`div.cbt[data-cbt]`，SVG 里每一步结束处一条竖线（`g.cbt__steps`）、行名 `text.cbt__name`、排队 `g.cbt__wait[data-hl="join"]`（透明命中线 `line.cbt__hit` 加虚线 `line.cbt__dash`）、做完了还占着位置 `rect.cbt__held`（只在 static）、prefill 的块 `g.cbt__pre[data-hl="chunk"]` 里的 `rect[data-req][data-n]`、输出 token `g.cbt__toks` 里的 `circle[data-req]`、每个请求最长的一段间隔 `g.cbt__gap[data-hl="gap"][data-req]`（`line.cbt__hit` 加 `line.cbt__gapline`）、时间轴 `g.cbt__axis`；读数 `div.cbt__read` 里一个三列的 `div.cbt__grid`（请求、TTFT、最大间隔；后两列的格子是 `span.cbt__cell[data-hl="join"]`、`[data-hl="gap"]`，数字在 `b[data-v="ttft-A"]`、`b[data-v="gap-A"]` …）和一行 `p.cbt__row`（`b[data-v="end"]`、步数）。
  - 联动 key：`join`（排队的虚线、TTFT 那一列）、`chunk`（prefill 的块）、`gap`（最长间隔的线、最大间隔那一列）。Task 2 的 `continuous_batching.py` 三个都用，维度表三列各连一个。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/continuous-batching.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import BatchTimelinePanel from '../../src/components/viz/BatchTimelinePanel';
import {
  CB,
  CB_BUDGET,
  CB_POLICIES,
  CB_REQUESTS,
  CB_TICKS,
  cbRun,
  cbX,
  cbY,
  fmtMs,
  maxGap,
  maxGapAt,
  prefillSpans,
  simulate,
  ttft,
} from '../../src/lib/continuous-batching';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const col = (policy: (typeof CB_POLICIES)[number], f: (r: ReturnType<typeof cbRun>['reqs'][number]) => number) => cbRun(policy).reqs.map(f);

describe('continuous-batching simulator', () => {
  it('static: A, B, C prefill together in one 144-token step and leave together at 28 ms; D waits for the whole batch', () => {
    const { reqs, steps } = cbRun('static');
    expect(steps).toHaveLength(14);
    expect(steps[0]).toMatchObject({ start: 0, end: 11, tokens: 144 });
    expect(reqs.map((r) => r.release)).toEqual([28, 28, 28, 54.25]);
    expect(reqs[3].admit).toBe(28);
    expect(col('static', ttft)).toEqual([11, 11, 11, 38]);
    expect(col('static', maxGap)).toEqual([2.1875, 2.1875, 2.1875, 2.0625]);
    // B 在 15.375 毫秒、A 在 23.875 毫秒就出完了，位置一直占到 28 毫秒
    expect(reqs.map((r) => r.out[r.out.length - 1])).toEqual([23.875, 15.375, 28, 54.25]);
    // 一批开跑以后就不再收人：给 4 个位置，8 毫秒到达的 D 也要等到 28 毫秒
    expect(simulate(CB_REQUESTS, 'static', { slots: 4 }).reqs[3].admit).toBe(28);
  });
  it('iteration-level: D joins the step after B leaves, and its whole prompt shares a 258-token step with the decodes of A and C', () => {
    const { reqs, steps } = cbRun('iteration');
    expect(steps).toHaveLength(9);
    expect(reqs[3].admit).toBe(15.375);
    expect(steps[3]).toMatchObject({ start: 15.375, end: 33.5, tokens: 258 });
    expect(steps[3].work).toEqual([
      { name: 'A', kind: 'decode', tokens: 1 },
      { name: 'C', kind: 'decode', tokens: 1 },
      { name: 'D', kind: 'prefill', tokens: 256 },
    ]);
    expect(col('iteration', ttft)).toEqual([11, 11, 11, 25.5]);
    expect(col('iteration', maxGap)).toEqual([18.125, 2.1875, 18.125, 2.1875]);
    expect(steps[steps.length - 1].end).toBe(44.25);
  });
  it('chunked prefill: decodes first, then prefill chunks fill the 96-token budget; D is prefilled in chunks of 94, 94 and 68', () => {
    const { reqs, steps } = cbRun('chunked');
    expect(steps).toHaveLength(10);
    expect(Math.max(...steps.map((s) => s.tokens))).toBe(CB_BUDGET);
    expect(prefillSpans('chunked', 'D')).toEqual([
      [15.3125, 23.3125, 94],
      [23.3125, 31.3125, 94],
      [31.3125, 37.6875, 68],
    ]);
    // 第一步预算全给了 A、B，C 的 prompt 要等第二步
    expect(prefillSpans('chunked', 'C')).toEqual([[8, 13.125, 48]]);
    expect(col('chunked', ttft)).toEqual([8, 8, 13.125, 29.6875]);
    expect(col('chunked', maxGap)).toEqual([8, 5.125, 8, 2.1875]);
    expect(steps[steps.length - 1].end).toBe(46.25);
    expect(reqs.map((r) => r.out.length)).toEqual(CB_REQUESTS.map((r) => r.output));
  });
  it('every step: time is 2 + tokens / 16 ms, each running request decodes at most one token, prefill tokens add up to the prompt', () => {
    for (const p of CB_POLICIES) {
      const { reqs, steps } = cbRun(p);
      for (const s of steps) {
        expect(s.end - s.start).toBe(2 + s.tokens / 16);
        expect(s.work.reduce((a, w) => a + w.tokens, 0)).toBe(s.tokens);
        expect(new Set(s.work.map((w) => w.name)).size).toBe(s.work.length);
      }
      for (const r of reqs) expect(prefillSpans(p, r.name).reduce((a, x) => a + x[2], 0)).toBe(r.prompt);
    }
  });
  it('the chunk budget trades the first token against the gaps: a larger budget never raises D’s TTFT and never shrinks A’s longest gap', () => {
    const budgets = [32, 48, 64, 96, 128, 160, 192, 256, 288];
    const runs = budgets.map((budget) => simulate(CB_REQUESTS, 'chunked', { budget }).reqs);
    const dTtft = runs.map((r) => ttft(r[3]));
    const aGap = runs.map((r) => maxGap(r[0]));
    expect(dTtft).toEqual([48, 37.875, 35.875, 29.6875, 29.6875, 27.625, 27.625, 27.625, 25.5]);
    expect(aGap).toEqual([4, 5, 6, 8, 10, 12, 14, 18, 18.125]);
    for (let i = 1; i < budgets.length; i++) {
      expect(dTtft[i]).toBeLessThanOrEqual(dTtft[i - 1]);
      expect(aGap[i]).toBeGreaterThan(aGap[i - 1]);
    }
    // 预算放得下 D 的整段 prompt 加上 decode（256 + 2），chunked 就和迭代级调度一样
    expect(simulate(CB_REQUESTS, 'chunked', { budget: 258 })).toEqual(cbRun('iteration'));
  });
  it('readouts: one decimal; the longest gap is found at the step that holds someone else’s prefill', () => {
    expect([54.25, 13.125, 29.6875, 2.1875, 18.125].map(fmtMs)).toEqual(['54.3', '13.1', '29.7', '2.2', '18.1']);
    expect(maxGapAt(cbRun('iteration').reqs[0])).toBe(2);
    expect(maxGapAt(cbRun('chunked').reqs[0])).toBe(2);
    expect(maxGapAt(cbRun('chunked').reqs[1])).toBe(0);
  });
  it('the geometry fits: 4 rows and their gap lines above the axis, the axis labels inside the board', () => {
    expect(cbX(CB.TMAX)).toBe(CB.X1);
    expect(cbX(cbRun('static').steps.at(-1)!.end)).toBeLessThanOrEqual(CB.X1);
    expect(cbY(3) + CB.BAR + 4).toBeLessThan(CB.AXIS_Y - 4);
    expect(CB.AXIS_Y + 12).toBeLessThanOrEqual(CB.H - 3);
    expect(cbX(CB_TICKS[CB_TICKS.length - 1]) + 6).toBeLessThan(CB.W - 2 - 17);
  });
});

describe('BatchTimelinePanel', () => {
  it('static: one prefill block per request, the idle tails of A and B, D’s wait, readouts', () => {
    const out = renderToStaticMarkup(<BatchTimelinePanel kind="static" />);
    expect(out).toContain('<div class="cbt" data-cbt="static">');
    expect(count(out, /<rect data-req=/g)).toBe(4);
    expect(count(out, /class="cbt__held"/g)).toBe(2);
    expect(count(out, /class="cbt__wait" data-hl="join"/g)).toBe(1);
    expect(count(out, /<circle data-req=/g)).toBe(24);
    expect(count(out, /class="cbt__gap" data-hl="gap"/g)).toBe(4);
    expect(count(out, /class="cbt__hit"/g)).toBe(5);
    expect(count(out, /<line x1="[\d.]+" x2="[\d.]+" y1="5" y2="106"><\/line>/g)).toBe(14);
    expect(out).toContain('<g class="cbt__pre" data-hl="chunk">');
    expect(out).toContain('<b data-v="ttft-D">38.0</b>');
    expect(out).toContain('<b data-v="gap-D">2.1</b>');
    expect(out).toContain('<p class="cbt__row">全部做完 <b data-v="end">54.3</b> 毫秒，共 14 步</p>');
    expect(out).not.toContain('<!-- -->');
  });
  it('iteration-level: D waits only until B leaves; A and C have the 18.1 ms gap', () => {
    const out = renderToStaticMarkup(<BatchTimelinePanel kind="iteration" />);
    expect(count(out, /<rect data-req=/g)).toBe(4);
    expect(count(out, /class="cbt__held"/g)).toBe(0);
    expect(out).toContain(`<line class="cbt__dash" x1="${cbX(8)}" x2="${cbX(15.375)}"`);
    expect(out).toContain('<b data-v="ttft-D">25.5</b>');
    expect(out).toContain('<b data-v="gap-A">18.1</b>');
    expect(out).toContain('<b data-v="gap-C">18.1</b>');
    // 最长的间隔画在 D 整段 prefill 的那一步下面
    expect(out).toContain(`<g class="cbt__gap" data-hl="gap" data-req="A"><line class="cbt__hit" x1="${cbX(15.375)}" x2="${cbX(33.5)}"`);
    expect(out).toContain('<span class="cbt__cell" data-hl="gap"><b data-v="gap-B">2.2</b></span>');
    expect(out).toContain('<span class="cbt__cell" data-hl="join"><b data-v="ttft-A">11.0</b></span>');
    expect(out).toContain('全部做完 <b data-v="end">44.3</b> 毫秒，共 9 步');
    expect(out).not.toContain('<!-- -->');
  });
  it('chunked prefill: D’s prompt in three blocks, shorter gaps for A and C, a later first token for C', () => {
    const out = renderToStaticMarkup(<BatchTimelinePanel kind="chunked" />);
    expect(count(out, /<rect data-req=/g)).toBe(6);
    expect(count(out, /<rect data-req="D" data-n="(94|68)"/g)).toBe(3);
    expect(out).toContain('<b data-v="ttft-C">13.1</b>');
    expect(out).toContain('<b data-v="ttft-D">29.7</b>');
    expect(out).toContain('<b data-v="gap-A">8.0</b>');
    expect(out).toContain('<b data-v="gap-B">5.1</b>');
    expect(out).toContain('全部做完 <b data-v="end">46.3</b> 毫秒，共 10 步');
    expect(out).not.toContain('<!-- -->');
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/continuous-batching.test.tsx`
Expected：`Test Files  1 failed (1)`，`Error: Cannot find module '../../src/components/viz/BatchTimelinePanel'`（或 `../../src/lib/continuous-batching`）。

- [ ] **Step 3: 模拟器和几何**

新建 `src/lib/continuous-batching.ts`：

```ts
/**
 * continuous-batching「图示」：一张 GPU、最多同时跑 3 个请求，4 个请求在三种调度下的时间线。
 * 每一步的时间 = 2 + 0.0625 × 这一步处理的 token 数（毫秒，假设的线性模型；0.0625 = 1/16，和 2 一样在二进制里是精确的，加起来没有舍入误差）；prefill 产出第一个 token，之后每一步 decode 一个。
 * static：请求级的静态 batch，整批结束才收下一批，先做完的请求占着位置；iteration：迭代级调度，空出位置的下一步就收新请求，
 * 新请求的整段 prompt 和正在 decode 的请求放在同一步（Orca 的做法）；chunked：chunked prefill，每一步先放 decode，
 * 再按到达顺序用 prefill 块把 96 个 token 的预算填满（Sarathi-Serve 的 stall-free 的做法）。
 * 和 solutions/inference/continuous_batching.py 的 simulate 是同一个算法，读数一样。示意：请求和时间常数都是随手取的。
 */

export type CbPolicy = 'static' | 'iteration' | 'chunked';
export const CB_POLICIES: readonly CbPolicy[] = ['static', 'iteration', 'chunked'];

export interface CbRequest {
  name: string;
  /** 到达时间（毫秒） */
  arrival: number;
  prompt: number;
  /** 输出 token 数，含 prefill 产出的第一个 */
  output: number;
}

/** 图里的 4 个请求：A、B、C 一开始就在，D 在 8 毫秒到达，prompt 最长 */
export const CB_REQUESTS: readonly CbRequest[] = [
  { name: 'A', arrival: 0, prompt: 64, output: 7 },
  { name: 'B', arrival: 0, prompt: 32, output: 3 },
  { name: 'C', arrival: 0, prompt: 48, output: 9 },
  { name: 'D', arrival: 8, prompt: 256, output: 5 },
];
export const CB_SLOTS = 3;
export const CB_BUDGET = 96;
/** 每一步的固定开销（毫秒）和每个 token 的开销（毫秒），假设 */
export const CB_C0 = 2;
export const CB_C1 = 0.0625;

export interface CbOptions {
  slots?: number;
  budget?: number;
  c0?: number;
  c1?: number;
}

/** 一步里一个请求做了什么：prefill 了几个 token，或者 decode 了 1 个 */
export interface CbWork {
  name: string;
  kind: 'prefill' | 'decode';
  tokens: number;
}
export interface CbStep {
  start: number;
  end: number;
  tokens: number;
  work: CbWork[];
}
export interface CbResult {
  name: string;
  arrival: number;
  prompt: number;
  output: number;
  /** 进入 batch 的时间 */
  admit: number;
  /** 每个输出 token 的时间 */
  out: number[];
  /** 离开 batch、空出位置的时间（static 里是整批结束的时间） */
  release: number;
}

interface State extends CbResult {
  done: number;
}

export function simulate(requests: readonly CbRequest[], policy: CbPolicy, opts: CbOptions = {}): { reqs: CbResult[]; steps: CbStep[] } {
  const { slots = CB_SLOTS, budget = CB_BUDGET, c0 = CB_C0, c1 = CB_C1 } = opts;
  const reqs: State[] = requests.map((r) => ({ ...r, done: 0, out: [], admit: NaN, release: NaN }));
  const waiting = [...reqs];
  const running: State[] = [];
  const steps: CbStep[] = [];
  let t = 0;
  while (waiting.length > 0 || running.length > 0) {
    if (policy !== 'static' || running.length === 0) {
      while (waiting.length > 0 && running.length < slots && waiting[0].arrival <= t) {
        const r = waiting.shift()!;
        r.admit = t;
        running.push(r);
      }
    }
    if (running.length === 0) {
      t = waiting[0].arrival;
      continue;
    }
    const work: { r: State; n: number }[] = running.filter((r) => r.done === r.prompt && r.out.length < r.output).map((r) => ({ r, n: 1 }));
    let used = work.length;
    for (const r of running) {
      const left = r.prompt - r.done;
      if (left === 0) continue;
      const take = policy !== 'chunked' ? left : Math.min(left, budget - used);
      if (take > 0) {
        work.push({ r, n: take });
        used += take;
      }
    }
    const end = t + c0 + c1 * used;
    const parts: CbWork[] = [];
    for (const { r, n } of work) {
      if (r.done < r.prompt) {
        parts.push({ name: r.name, kind: 'prefill', tokens: n });
        r.done += n;
        if (r.done < r.prompt) continue;
      } else {
        parts.push({ name: r.name, kind: 'decode', tokens: 1 });
      }
      r.out.push(end);
    }
    steps.push({ start: t, end, tokens: used, work: parts });
    t = end;
    let finished = running.filter((r) => r.out.length === r.output);
    if (policy === 'static') finished = finished.length === running.length ? [...running] : [];
    for (const r of finished) {
      r.release = t;
      running.splice(running.indexOf(r), 1);
    }
  }
  return { reqs: reqs.map(({ name, arrival, prompt, output, admit, out, release }) => ({ name, arrival, prompt, output, admit, out, release })), steps };
}

export const ttft = (r: CbResult): number => r.out[0] - r.arrival;
export const maxGap = (r: CbResult): number => Math.max(...r.out.slice(1).map((x, i) => x - r.out[i]));
/** 最长的那段间隔在第几个 token 之后（取第一个最长的） */
export const maxGapAt = (r: CbResult): number => {
  const g = maxGap(r);
  return r.out.slice(1).findIndex((x, i) => x - r.out[i] === g);
};

const RUNS = new Map<CbPolicy, { reqs: CbResult[]; steps: CbStep[] }>();
/** 图里那一组请求在某种策略下的结果（缓存） */
export function cbRun(policy: CbPolicy): { reqs: CbResult[]; steps: CbStep[] } {
  if (!RUNS.has(policy)) RUNS.set(policy, simulate(CB_REQUESTS, policy));
  return RUNS.get(policy)!;
}

/** 一个请求的 prefill 落在哪几步：[开始, 结束, token 数] */
export function prefillSpans(policy: CbPolicy, name: string): [number, number, number][] {
  return cbRun(policy)
    .steps.flatMap((s) => s.work.filter((w) => w.name === name && w.kind === 'prefill').map((w): [number, number, number] => [s.start, s.end, w.tokens]));
}

/** 读数：一位小数 */
export const fmtMs = (x: number): string => x.toFixed(1);

/** 几何（viewBox 240 × 126）：左边一列是请求名，时间轴 0 到 56 毫秒；4 行，每行 24；单位「毫秒」写在刻度那一行的最右边 */
export const CB = {
  W: 240,
  H: 126,
  X0: 18,
  X1: 234,
  TMAX: 56,
  Y0: 8,
  ROW: 24,
  BAR: 10,
  AXIS_Y: 106,
} as const;
export const cbX = (t: number): number => CB.X0 + ((CB.X1 - CB.X0) * t) / CB.TMAX;
export const cbY = (i: number): number => CB.Y0 + i * CB.ROW;
/** 时间轴的刻度 */
export const CB_TICKS = [0, 10, 20, 30, 40, 50] as const;
```

时间模型（Design decision 4）：一步的时间是 $c_0 + c_1 \times$ 这一步处理的 token 数，$c_0 = 2$ 毫秒、$c_1 = 1/16$ 毫秒，都是假设值；prompt 长度都是 16 的倍数，所以每个时刻都是二进制里精确的小数，TS 和 Python 算出的读数逐位相同，不用比较容差。三种策略只在三处不同：static 只在 batch 空了才收新请求、做完的请求等整批结束才一起离开；static 和 iteration 的 prefill 一步做完整段；chunked 每一步先放 decode（每个 1 个 token），再按到达顺序用 prefill 块把 96 个 token 的预算填满，没做完的 prefill 不出 token。

- [ ] **Step 4: 组件**

新建 `src/components/viz/BatchTimelinePanel.tsx`：

```tsx
import { CB, CB_BUDGET, CB_TICKS, cbRun, cbX, cbY, fmtMs, maxGap, maxGapAt, prefillSpans, ttft, type CbPolicy } from '../../lib/continuous-batching';
import { Board } from './primitives/Board';

interface Props {
  kind: CbPolicy;
}

const LABEL: Record<CbPolicy, string> = {
  static: '静态 batch：A、B、C 一起 prefill、一起 decode，先做完的 B、A 占着位置等 C 做完；8 毫秒到达的 D 一直排队，整批结束以后才开始',
  iteration: '迭代级调度：B 做完的下一步 D 就加入，它 256 个 token 的整段 prompt 和 A、C 的 decode 放在同一步，A、C 这两个 token 之间隔得最长',
  chunked: `chunked prefill：每一步先放 decode，再用 prefill 块把 ${CB_BUDGET} 个 token 的预算填满，D 的 prompt 分三步做完，A、C 的间隔不再被整段 prefill 拉长`,
};

/**
 * continuous-batching 页 Compare 面板（静态）：4 行是 4 个请求，横轴是时间（0 到 56 毫秒）。
 * 主色的块是 prefill（chunked 里一块是一步的那一份），点是输出的 token，虚线是排队，表面色的虚线框是做完了还占着位置（只在 static 里）；
 * 每个请求最长的那段间隔在下面画一条警示色的线。
 * 联动 key：join（排队的虚线、TTFT 那一列读数 ↔ 维度表「新请求何时加入」↔ simulate 里收进新请求的一行）；
 * chunk（prefill 的块 ↔「prefill 怎么放」↔ 算这一步放多少 prefill 的一行）；gap（最长间隔的线、最大间隔那一列读数 ↔「token 间隔」↔ max_gap 的 return）。
 */
export default function BatchTimelinePanel({ kind }: Props) {
  const { reqs, steps } = cbRun(kind);
  const last = steps[steps.length - 1].end;
  const mid = (i: number) => cbY(i) + CB.BAR / 2;
  return (
    <div className="cbt" data-cbt={kind}>
      <Board width={CB.W} height={CB.H} label={LABEL[kind]} framed={false}>
        <g className="cbt__steps">
          {steps.map((s, k) => (
            <line key={k} x1={cbX(s.end)} x2={cbX(s.end)} y1={CB.Y0 - 3} y2={CB.AXIS_Y} />
          ))}
        </g>
        {reqs.map((r, i) => (
          <text key={r.name} className="cbt__name" x={CB.X0 - 5} y={mid(i) + 3} textAnchor="end">
            {r.name}
          </text>
        ))}
        {reqs.map((r, i) =>
          r.admit > r.arrival ? (
            <g key={r.name} className="cbt__wait" data-hl="join">
              <line className="cbt__hit" x1={cbX(r.arrival)} x2={cbX(r.admit)} y1={mid(i)} y2={mid(i)} />
              <line className="cbt__dash" x1={cbX(r.arrival)} x2={cbX(r.admit)} y1={mid(i)} y2={mid(i)} />
            </g>
          ) : null,
        )}
        {reqs.map((r, i) =>
          r.release - r.out[r.out.length - 1] > 1e-9 ? (
            <rect key={r.name} className="cbt__held" x={cbX(r.out[r.out.length - 1])} y={cbY(i)} width={cbX(r.release) - cbX(r.out[r.out.length - 1])} height={CB.BAR} rx={1.5} />
          ) : null,
        )}
        <g className="cbt__pre" data-hl="chunk">
          {reqs.flatMap((r, i) =>
            prefillSpans(kind, r.name).map(([a, b, n]) => (
              <rect key={`${r.name}-${a}`} data-req={r.name} data-n={n} x={cbX(a) + 0.4} y={cbY(i)} width={cbX(b) - cbX(a) - 0.8} height={CB.BAR} rx={1.5} />
            )),
          )}
        </g>
        <g className="cbt__toks">
          {reqs.flatMap((r, i) => r.out.map((t, k) => <circle key={`${r.name}-${k}`} data-req={r.name} cx={cbX(t)} cy={mid(i)} r={1.7} />))}
        </g>
        {reqs.map((r, i) => {
          const k = maxGapAt(r);
          const y = cbY(i) + CB.BAR + 4;
          return (
            <g key={r.name} className="cbt__gap" data-hl="gap" data-req={r.name}>
              <line className="cbt__hit" x1={cbX(r.out[k])} x2={cbX(r.out[k + 1])} y1={y} y2={y} />
              <line className="cbt__gapline" x1={cbX(r.out[k])} x2={cbX(r.out[k + 1])} y1={y} y2={y} />
            </g>
          );
        })}
        <g className="cbt__axis">
          <line x1={CB.X0} x2={CB.X1} y1={CB.AXIS_Y} y2={CB.AXIS_Y} />
          {CB_TICKS.map((t) => (
            <g key={t}>
              <line x1={cbX(t)} x2={cbX(t)} y1={CB.AXIS_Y} y2={CB.AXIS_Y + 3} />
              <text x={cbX(t)} y={CB.AXIS_Y + 12} textAnchor="middle">
                {String(t)}
              </text>
            </g>
          ))}
          <text x={CB.W - 2} y={CB.AXIS_Y + 12} textAnchor="end">
            毫秒
          </text>
        </g>
      </Board>
      <div className="cbt__read mono">
        <div className="cbt__grid">
          <span className="cbt__h">请求</span>
          <span className="cbt__h">TTFT</span>
          <span className="cbt__h">最大间隔</span>
          {reqs.map((r) => [
            <span key={`${r.name}-n`}>{r.name}</span>,
            <span key={`${r.name}-t`} className="cbt__cell" data-hl="join">
              <b data-v={`ttft-${r.name}`}>{fmtMs(ttft(r))}</b>
            </span>,
            <span key={`${r.name}-g`} className="cbt__cell" data-hl="gap">
              <b data-v={`gap-${r.name}`}>{fmtMs(maxGap(r))}</b>
            </span>,
          ])}
        </div>
        <p className="cbt__row">
          {'全部做完 '}
          <b data-v="end">{fmtMs(last)}</b>
          {` 毫秒，共 ${steps.length} 步`}
        </p>
      </div>
    </div>
  );
}
```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/continuous-batching.test.tsx`
Expected：`Tests  10 passed (10)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- BatchTimelinePanel（continuous-batching 的「图示」：4 个请求在静态 batch、迭代级调度、chunked prefill 下的时间线） ---------- */
.cmp:has(.cbt) .cmp__panels { grid-auto-columns: minmax(0, 1fr); gap: 8px; }
.cmp:has(.cbt) .cmp__arrow { display: none; }
.cbt .viz-svg { max-width: 260px; margin: 6px auto 8px; }
.viz-svg .cbt__name { font-size: 9px; font-weight: 600; fill: var(--text); }
.viz-svg .cbt__axis text { font-size: 8.5px; fill: var(--text-2); }
.cbt__axis line { stroke: var(--viz-muted); stroke-width: 0.8; }
/* 每一步的边界：很淡的竖线 */
.cbt__steps line { stroke: var(--viz-muted); stroke-opacity: 0.35; stroke-width: 0.6; }
.cbt__pre rect { fill: color-mix(in srgb, var(--accent) 28%, var(--surface)); stroke: var(--accent); stroke-width: 1; }
.cbt__toks circle { fill: var(--accent); }
/* 排队：虚线；做完了还占着位置：表面色的虚线框 */
.cbt__dash { stroke: var(--text-2); stroke-width: 1; stroke-dasharray: 2 2; }
.cbt__held { fill: var(--surface-2); stroke: var(--viz-muted); stroke-width: 0.8; stroke-dasharray: 2 1.5; }
.cbt__gapline { stroke: var(--warn-text); stroke-width: 1.5; }
/* 细线外面的透明命中层，指针落得上去 */
.viz-svg .cbt__hit, .viz-svg [data-hl-on] .cbt__hit { fill: none; stroke: transparent; stroke-width: 10px; }
.cbt__read { margin: 0; font-size: 0.78rem; line-height: 1.7; }
.cbt__grid { display: grid; grid-template-columns: auto minmax(0, 1fr) minmax(0, 1fr); gap: 0 6px; }
.cbt__h { color: var(--text-2); }
.cbt__cell { padding: 0 4px; border-radius: 4px; }
.cbt__read b { color: var(--accent); }
.cbt__cell[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
.cbt__row { margin: 4px 0 0; }
```

排队的虚线和最长间隔的线都很细，外面各套一条 10px 宽的透明命中线（`cbt__hit`，D48 的做法：7b 的 `pkx__hit`、`lat__hit`），E2E 用 `point()` 指上去也联动；高亮时命中线保持透明。prefill 的块是主色的浅底加主色描边，做完了还占着位置的框是表面色加虚线（D41 不涉及：没有虚线的强调色块）。读数里的数字用 `--accent`，表头用 `--text-2`；本计划不加新的文字和背景组合，`tests/unit/contrast.test.ts` 不用改。SVG 里的文字在 Task 2 的 E2E 里用 `getComputedTextLength()` 量（D43）。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/continuous-batching.test.tsx`，看到失败后恢复（先 `cp src/lib/continuous-batching.ts .superpowers/sdd/8b-logs/continuous-batching.ts.bak`、`cp src/components/viz/BatchTimelinePanel.tsx .superpowers/sdd/8b-logs/BatchTimelinePanel.tsx.bak`，看完 `cp` 回来，再 `cmp` 确认一样）：
1. static 一批开跑以后还收新请求：`if (policy !== 'static' || running.length === 0) {` 改成 `if (true) {`：`1 failed`。
2. chunked 的预算没扣掉 decode：`Math.min(left, budget - used)` 改成 `Math.min(left, budget)`：`3 failed`。
3. decode 的 token 不算进这一步：`    let used = work.length;` 改成 `    let used = 0;`：`8 failed`。
4. static 里做完的请求马上离开（变成迭代级调度的释放）：删掉 `    if (policy === 'static') finished = finished.length === running.length ? [...running] : [];` 这一行：`2 failed`。
5. prefill 只做了一块也出 token：删掉 `        if (r.done < r.prompt) continue;` 这一行：`3 failed`。
6. TTFT 从进入 batch 算起，不算排队：`r.out[0] - r.arrival` 改成 `r.out[0] - r.admit`：`7 failed`。
7. （组件）没排队的请求也画排队的虚线：`r.admit > r.arrival ? (` 改成 `r.admit >= r.arrival ? (`：`1 failed`。
8. （组件）最长间隔的线总画在第一段：`const k = maxGapAt(r);` 改成 `const k = 0;`：`1 failed`。

第 1、2、5、6 条在 Task 2 的 Python 一侧有对应的错误，那边的测试也抓得住（两边用同一组请求、同样的读数）。

- [ ] **Step 8: README**

`README.md`，图组件清单，在 `MlpBackpropStepper` 那一条前面（8a 加的 `PagedKvPanel` 那一条后面）：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `BatchTimelinePanel`（continuous-batching，`kind`：`static` / `iteration` / `chunked`，静态）：Compare 面板，一张 GPU 最多同时跑 3 个请求，4 个请求（A、B、C 一开始就在，prompt 64、32、48，输出 7、3、9 个 token；D 在 8 毫秒到达，prompt 256，输出 5 个）在三种调度下的时间线；每一步的时间按假设的 2 + 0.0625 × token 数毫秒算（示意）。静态 batch 整批一起 prefill、一起结束（28 毫秒），先做完的 A、B 占着位置，D 的 TTFT 38.0 毫秒；迭代级调度在 B 离开的下一步收进 D，D 的整段 prompt 和 A、C 的 decode 放在同一步，A、C 最长隔 18.1 毫秒；chunked prefill 每一步先放 decode，再用 prefill 块把 96 个 token 的预算填满，D 的 prompt 分 94、94、68 三块，A、C 最长隔 8.0 毫秒，C 的 TTFT 推迟到 13.1 毫秒、D 的是 29.7 毫秒。主色的块是 prefill，点是输出的 token，虚线是排队，虚线框是做完了还占着位置，每个请求最长的一段间隔在下面画一条警示色的线；下面的读数是每个请求的 TTFT 和最大间隔、全部做完的时间和步数。数据和几何在 `src/lib/continuous-batching.ts`，和 `solutions/inference/continuous_batching.py` 的 `simulate` 是同一个算法、读数一样。联动 key：`join`（排队的虚线和 TTFT 那一列）、`chunk`（prefill 的块）、`gap`（最长间隔的线和最大间隔那一列）。读数是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `cbt__` 一节。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  88 passed (88)`、`Tests  652 passed (652)`；pytest `451 passed`；`65 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`839 passed`、`11 skipped`（这个任务只加单元测试）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/continuous-batching.ts src/components/viz/BatchTimelinePanel.tsx tests/unit/continuous-batching.test.tsx src/styles/viz.css README.md
git commit -m "feat: BatchTimelinePanel for continuous-batching (one GPU, three slots, four requests under static batching, iteration-level scheduling and chunked prefill on an assumed linear step-time model: prefill blocks, output tokens, queueing, idle slots held to the end of a static batch, the longest gap per request, TTFT and max-gap readouts)"
```

---

### Task 2: continuous-batching 知识点（离散时间调度模拟器的纯 Python 解法 + 页面 + E2E），inference 模块的第四页；从 prefill-decode、train-inference-mismatch 指过来

**推荐模型：** standard（内容照抄；已有的页只加一句和 `related`）

**Files:**
- Create: `solutions/inference/continuous_batching.py`、`solutions/inference/test_continuous_batching.py`、`tests/e2e/continuous-batching.spec.ts`、`src/content/topics/inference/continuous-batching.mdx`
- Modify: `src/content/topics/inference/prefill-decode.mdx`（一句和 `related`，8a 的页）、`src/content/topics/alignment-rl/train-inference-mismatch.mdx`（一句和 `related`）、`tests/e2e/prefill-decode.spec.ts`、`tests/e2e/paged-attention.spec.ts`（8a 的 spec：`#related a` 的个数、模块页的顺序）、`README.md`（联动 key、现有的解法）

**Interfaces:**
- Consumes：Task 1 的 `BatchTimelinePanel`（`kind="static|iteration|chunked"`，静态）和它的联动 key `join`、`chunk`、`gap`；`Compare`、`ComparePanel`、`AnnotatedCode`、`Callout`。
- Produces：
  - `simulate(requests, policy, slots=3, budget=96, c0=2.0, c1=0.0625)` → `(reqs, steps)`：`reqs` 是请求的副本，多了 `done_prefill`、`out`（每个输出 token 的时间）、`admit`、`release`；`steps` 是 `(开始, 结束, token 数)` 的列表。`ttft(r)`、`max_gap(r)`。纯 Python，不 import 别的解法。
  - 页面 `inference/continuous-batching`（标题「Continuous batching：迭代级调度与 chunked prefill」），题目 id：`batching-why`（概念）、`batching-compare`（对比）、`batching-budget`（计算）、`batching-invariance`（概念）、`batching-conflict`（开放）。没有手撕题，正文有 `## 手撕` 一节（7a、7c 的做法：解法是选做的）。`related: [prefill-decode, train-inference-mismatch]`（Task 8 加 pd-disaggregation）。
  - `@hl` 行：`join`（`simulate` 里收进新请求的 `r = waiting.pop(0)`）、`chunk`（算这一步放多少 prefill 的一行）、`gap`（`max_gap` 的 return）。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/inference/test_continuous_batching.py`：

```python
import pytest

from continuous_batching import max_gap, simulate, ttft

REQUESTS = [
    dict(name="A", arrival=0, prompt=64, output=7),
    dict(name="B", arrival=0, prompt=32, output=3),
    dict(name="C", arrival=0, prompt=48, output=9),
    dict(name="D", arrival=8, prompt=256, output=5),
]


def run(policy, **kw):
    return simulate(REQUESTS, policy, **kw)


def test_static_batch_waits_for_the_whole_batch_and_holds_finished_requests():
    reqs, steps = run("static")
    assert len(steps) == 14
    assert steps[0] == (0, 11, 144)
    assert [ttft(r) for r in reqs] == [11, 11, 11, 38]
    assert [max_gap(r) for r in reqs] == [2.1875, 2.1875, 2.1875, 2.0625]
    # B 在 15.375 毫秒、A 在 23.875 毫秒就出完了，位置一直占到 28 毫秒
    assert [r["out"][-1] for r in reqs] == [23.875, 15.375, 28, 54.25]
    assert [r["release"] for r in reqs] == [28, 28, 28, 54.25]
    assert reqs[3]["admit"] == 28


def test_static_batch_takes_no_one_mid_batch_even_with_a_free_slot():
    reqs, _ = run("static", slots=4)
    assert reqs[3]["admit"] == 28


def test_iteration_level_scheduling_admits_d_after_b_leaves_and_its_prompt_stalls_a_and_c():
    reqs, steps = run("iteration")
    assert len(steps) == 9
    assert reqs[3]["admit"] == 15.375
    assert steps[3] == (15.375, 33.5, 258)
    assert [ttft(r) for r in reqs] == [11, 11, 11, 25.5]
    assert [max_gap(r) for r in reqs] == [18.125, 2.1875, 18.125, 2.1875]
    assert steps[-1][1] == 44.25


def test_chunked_prefill_fills_a_96_token_budget_after_the_decodes():
    reqs, steps = run("chunked")
    # D 的 256 个 token 分三步：2 个 decode 加 94、94、68
    assert [s[2] for s in steps] == [96, 50, 3, 96, 96, 70, 3, 2, 2, 2]
    assert [ttft(r) for r in reqs] == [8, 8, 13.125, 29.6875]
    assert [max_gap(r) for r in reqs] == [8, 5.125, 8, 2.1875]
    assert steps[-1][1] == 46.25


@pytest.mark.parametrize("policy", ["static", "iteration", "chunked"])
def test_every_step_costs_2_plus_tokens_over_16_and_every_token_is_processed_once(policy):
    reqs, steps = run(policy)
    for start, end, tokens in steps:
        assert end - start == 2 + tokens / 16
    # prompt 的每个 token 算一次，第一个输出 token 之后每个 token decode 一次
    assert sum(s[2] for s in steps) == sum(r["prompt"] + r["output"] - 1 for r in REQUESTS)
    assert [len(r["out"]) for r in reqs] == [r["output"] for r in REQUESTS]
    # 输入的请求没有被改
    assert all(set(r) == {"name", "arrival", "prompt", "output"} for r in REQUESTS)


def test_a_larger_budget_trades_shorter_ttft_for_longer_gaps():
    budgets = [32, 48, 64, 96, 128, 160, 192, 256, 288]
    runs = [run("chunked", budget=b)[0] for b in budgets]
    d_ttft = [ttft(r[3]) for r in runs]
    a_gap = [max_gap(r[0]) for r in runs]
    assert d_ttft == [48, 37.875, 35.875, 29.6875, 29.6875, 27.625, 27.625, 27.625, 25.5]
    assert a_gap == [4, 5, 6, 8, 10, 12, 14, 18, 18.125]
    assert all(x >= y for x, y in zip(d_ttft, d_ttft[1:]))
    assert all(x < y for x, y in zip(a_gap, a_gap[1:]))
    # 预算放得下 D 的整段 prompt 加上两个 decode（258），chunked 就和迭代级调度一样
    assert run("chunked", budget=258) == run("iteration")
```

请求、时间常数和 Task 1 的 `CB_REQUESTS`、`CB_C0`、`CB_C1` 一样；时间都是二进制里精确的小数，测试直接用 `==` 比较。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/inference/test_continuous_batching.py`
Expected：`1 error`，收集时 `ModuleNotFoundError: No module named 'continuous_batching'`。

- [ ] **Step 3: 实现**

新建 `solutions/inference/continuous_batching.py`：

```python
"""离散时间的调度模拟器：一张 GPU，一步一步跑，每一步的时间 = c0 + c1 × 这一步处理的 token 数（假设的线性模型）。
三种策略：static（请求级的静态 batch）、iteration（迭代级调度，新请求的整段 prompt 插进正在 decode 的那一步）、
chunked（chunked prefill：每一步先放 decode，再用 prefill 块把 token 预算填满）。纯 Python。
continuous-batching 页的图用的是同一个模拟器、同一组请求，读数和图里一样。"""


# @region:main
def simulate(requests, policy, slots=3, budget=96, c0=2.0, c1=0.0625):
    # @step:1 每个请求：到达时间、prompt 长度、输出长度（含 prefill 产出的第一个 token）；按到达顺序排队
    reqs = [dict(r, done_prefill=0, out=[], admit=None, release=None) for r in requests]
    waiting, running, steps, t = list(reqs), [], [], 0.0
    while waiting or running:
        # @step:2 加入：static 等整批都结束才收下一批；另外两种每一步开始前都把空位补满
        if policy != "static" or not running:
            while waiting and len(running) < slots and waiting[0]["arrival"] <= t:
                r = waiting.pop(0)  # @hl:join
                r["admit"] = t
                running.append(r)
        if not running:
            t = waiting[0]["arrival"]
            continue
        # @step:3 这一步做什么：decode 每个请求 1 个 token；prefill 整段（static、iteration）或按预算切块（chunked）
        work = [(r, 1) for r in running
                if r["done_prefill"] == r["prompt"] and len(r["out"]) < r["output"]]
        used = len(work)
        for r in running:
            left = r["prompt"] - r["done_prefill"]
            if left == 0:
                continue
            take = left if policy != "chunked" else min(left, budget - used)  # @hl:chunk
            if take > 0:
                work.append((r, take))
                used += take
        # @step:4 这一步的时间只看 token 数；做完 prompt 的请求在这一步末尾出第一个 token
        end = t + c0 + c1 * used
        for r, n in work:
            if r["done_prefill"] < r["prompt"]:
                r["done_prefill"] += n
                if r["done_prefill"] < r["prompt"]:
                    continue
            r["out"].append(end)
        steps.append((t, end, used))
        t = end
        # @step:5 出完最后一个 token 的请求离开；static 里先做完的请求占着位置，等整批结束才一起释放
        # ⚠️ 不要一边遍历 running 一边删：先收集要离开的，再逐个删，static 里也要复制一份再删
        finished = [r for r in running if len(r["out"]) == r["output"]]
        if policy == "static":
            finished = list(running) if len(finished) == len(running) else []
        for r in finished:
            r["release"] = t
            running.remove(r)
    return reqs, steps


def ttft(r):
    return r["out"][0] - r["arrival"]


def max_gap(r):
    # 💡 相邻两个输出 token 的最大间隔：被别人的 prefill 卡住的那一步会让它变大
    return max(b - a for a, b in zip(r["out"], r["out"][1:]))  # @hl:gap
# @endregion
```

和 Task 1 的 `simulate` 逐行对应：static 只在 batch 空了才收新请求、整批做完才一起离开；chunked 每一步先放 decode（每个 1 个 token），再按到达顺序用 prefill 块把预算填满。`max_gap` 是相邻两个输出 token 的最大间隔，不是 TPOT（TPOT 是平均）。

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm run test:py -- solutions/inference/test_continuous_batching.py`
Expected：`8 passed`。

Run: `npm run test:py`
Expected：`459 passed`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

先执行 `find solutions -name __pycache__ -prune -exec rm -rf {} +`。改之前 `cp solutions/inference/continuous_batching.py .superpowers/sdd/8b-logs/continuous_batching.py.bak`。每次只做一处改动（原文在文件里恰好出现一次），跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/inference/test_continuous_batching.py -o addopts=`，看完 `cp .superpowers/sdd/8b-logs/continuous_batching.py.bak solutions/inference/continuous_batching.py` 改回去：
1. static 一批开跑以后还收新请求：把 `        if policy != "static" or not running:` 改成 `        if True:`。Expected：`1 failed, 7 passed`（`test_static_batch_takes_no_one_mid_batch_even_with_a_free_slot`）。
2. chunked 的预算没扣掉 decode：把 `min(left, budget - used)` 改成 `min(left, budget)`。Expected：`2 failed, 6 passed`（`test_chunked_prefill_fills_a_96_token_budget_after_the_decodes`、`test_a_larger_budget_trades_shorter_ttft_for_longer_gaps`）。
3. decode 的 token 不算进这一步：把 `        used = len(work)` 改成 `        used = 0`。Expected：`8 failed`。
4. static 里直接把 `running` 当成要离开的列表（一边遍历一边删，会跳过下一个）：把 `            finished = list(running) if len(finished) == len(running) else []` 改成 `            finished = running if len(finished) == len(running) else []`。Expected：`2 failed, 6 passed`（两个 static 的测试）。
5. prefill 只做了一块也出 token：删掉 `                if r["done_prefill"] < r["prompt"]:` 和下一行 `                    continue` 这两行。Expected：`3 failed, 5 passed`（chunked、预算和 `[chunked]` 的那一个）。
6. TTFT 从进入 batch 算起，不算排队：把 `    return r["out"][0] - r["arrival"]` 改成 `    return r["out"][0] - r["admit"]`。Expected：`4 failed, 4 passed`。

第 1、2、5、6 条和 Task 1 的 TS 一侧第 1、2、5、6 条是同一个错误，两边都抓得住；第 4 条就是 ⚠️ 注释说的那个错误。

恢复后 `cmp .superpowers/sdd/8b-logs/continuous_batching.py.bak solutions/inference/continuous_batching.py` 没有输出，再跑一次，`8 passed`。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/continuous-batching.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'inference/continuous-batching/';
const TITLE = 'Continuous batching：迭代级调度与 chunked prefill';
const CODE = 'figure.ac';
const NAMES = ['静态 batch', '迭代级调度', 'chunked prefill'];
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

/**
 * D43：按实际渲染的字宽量（viewBox 宽 240）。行名右对齐在 x = 13，左边留 1.5；
 * 刻度的数居中在刻度上，相邻刻度隔 38.6，每个数不超过 17；单位「毫秒」右对齐在 x = 238，左边到「50」的右边（约 x = 218）为止。
 */
async function expectLabelsFit(fig: Locator) {
  const m = await fig.evaluate((root) => {
    const len = (t: Element) => (t as SVGTextContentElement).getComputedTextLength();
    const all = (sel: string, room: (t: Element) => number) => [...root.querySelectorAll(sel)].map((t) => ({ label: t.textContent, len: len(t), room: room(t) }));
    return [...all('.cbt__name', () => 13 - 1.5), ...all('.cbt__axis text', (t) => (t.textContent === '毫秒' ? 238 - 218 : 17))];
  });
  expect(m.length).toBe(12 + 21);
  for (const x of m) expect(x.len, `"${x.label}"`).toBeLessThanOrEqual(x.room);
}

/** 对准细线外面的透明命中线：线的中点往下 3px，在细线外面，还在 10px 宽的命中线里 */
async function pointAtHit(page: Page, hit: Locator, mobile: boolean) {
  await hit.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  const xy = await hit.evaluate((el) => {
    const l = el as SVGLineElement;
    const x = (l.x1.baseVal.value + l.x2.baseVal.value) / 2;
    const y = l.y1.baseVal.value;
    const m = l.getScreenCTM()!;
    return { x: m.a * x + m.c * y + m.e, y: m.b * x + m.d * y + m.f + 3 };
  });
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy)).toBe('cbt__hit');
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}

test('the three panels: prefill blocks, held slots, D waiting, and the TTFT and longest gap of every request', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(NAMES);
  for (const [name, pre, held, steps, ttft, gap, end] of [
    ['静态 batch', 4, 2, 14, ['11.0', '11.0', '11.0', '38.0'], ['2.2', '2.2', '2.2', '2.1'], '54.3'],
    ['迭代级调度', 4, 0, 9, ['11.0', '11.0', '11.0', '25.5'], ['18.1', '2.2', '18.1', '2.2'], '44.3'],
    ['chunked prefill', 6, 0, 10, ['8.0', '8.0', '13.1', '29.7'], ['8.0', '5.1', '8.0', '2.2'], '46.3'],
  ] as const) {
    const p = panel(page, name);
    await expect(p.locator('.cbt__pre rect'), name).toHaveCount(pre);
    await expect(p.locator('.cbt__held'), name).toHaveCount(held);
    await expect(p.locator('.cbt__steps line'), name).toHaveCount(steps);
    await expect(p.locator('.cbt__toks circle'), name).toHaveCount(24);
    await expect(p.locator('.cbt__wait'), name).toHaveCount(1);
    await expect(p.locator('.cbt__gap'), name).toHaveCount(4);
    await expect(p.locator('.cbt__name'), name).toHaveText(['A', 'B', 'C', 'D']);
    await expect(p.locator('[data-v^="ttft-"]'), name).toHaveText([...ttft]);
    await expect(p.locator('[data-v^="gap-"]'), name).toHaveText([...gap]);
    await expect(p.locator('[data-v="end"]'), name).toHaveText(end);
    await expect(p.locator('.cbt__row'), name).toContainText(`共 ${steps} 步`);
  }
  // chunked prefill 里 D 的 prompt 分三块
  await expect(panel(page, 'chunked prefill').locator('.cbt__pre rect[data-req="D"]')).toHaveCount(3);
  await expect(page.locator('figure.cmp thead th')).toHaveText(['做法', '新请求何时加入', 'prefill 怎么放', 'token 间隔', '代价']);
  await expect(page.locator('figure.cmp tbody th')).toHaveText(NAMES);
});

test('pointing at the queue, a prefill block or the longest gap lights the same thing in every panel, its readouts, its column and its line of code', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  await pointAtHit(page, panel(page, '静态 batch').locator('.cbt__wait .cbt__hit'), mobile);
  // 三个面板里 D 的排队、三个面板的 TTFT 一列（4 × 3）、维度表「新请求何时加入」一列（表头和三格）、simulate 里收进新请求的一行
  await expect(page.locator('.cbt__wait[data-hl-on]')).toHaveCount(3);
  await expect(page.locator('.cbt__cell[data-hl-on]')).toHaveCount(12);
  await expect(page.locator('figure.cmp .cmp__table [data-hl-on]')).toHaveCount(4);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('r = waiting.pop(0)');
  await expect(page.locator('[data-hl-on]')).toHaveCount(20);
  await point(panel(page, 'chunked prefill').locator('.cbt__pre rect[data-req="D"]').first(), mobile);
  await expect(page.locator('.cbt__pre[data-hl-on]')).toHaveCount(3);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('take = left if policy != "chunked" else min(left, budget - used)');
  await expect(page.locator('[data-hl-on]')).toHaveCount(8);
  await pointAtHit(page, panel(page, '迭代级调度').locator('.cbt__gap[data-req="A"] .cbt__hit'), mobile);
  // 12 条最长间隔的线、三个面板的最大间隔一列（4 × 3）、维度表「token 间隔」一列和 max_gap 的 return
  await expect(page.locator('.cbt__gap[data-hl-on]')).toHaveCount(12);
  await expect(page.locator('.cbt__cell[data-hl-on]')).toHaveCount(12);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('return max(b - a for a, b in zip(r["out"], r["out"][1:]))');
  await expect(page.locator('[data-hl-on]')).toHaveCount(29);
});

test('each linked line of the code lights its marks, readouts and column', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const code = page.locator(CODE);
  for (const [key, text, n] of [
    ['join', 'r = waiting.pop(0)', 20],
    ['chunk', 'take = left if policy != "chunked" else min(left, budget - used)', 8],
    ['gap', 'return max(b - a for a, b in zip(r["out"], r["out"][1:]))', 29],
  ] as const) {
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(text);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('the code is the scheduler of the figure, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/inference/continuous_batching.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def simulate(requests, policy, slots=3, budget=96, c0=2.0, c1=0.0625):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(0);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  for (const title of ['Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT', 'PagedAttention：分页的 KV cache、块表与写时复制', 'FlashAttention 1/2/3：分块、online softmax 与 split-KV', '训推不一致与修正']) {
    await expect(page.locator('.article'), title).toContainText(`「${title}」那一页`);
  }
});

test('the longest gaps keep the warning stroke, the prefill blocks the accent and the held slots the surface in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const accent = await tokenColor(page, '--accent');
  for (const name of NAMES) {
    const p = panel(page, name);
    expect(await style(p.locator('.cbt__gapline').first(), 'stroke'), name).toBe(await tokenColor(page, '--warn-text'));
    expect(await style(p.locator('.cbt__pre rect').first(), 'stroke'), name).toBe(accent);
    expect(await style(p.locator('.cbt__toks circle').first(), 'fill'), name).toBe(accent);
    expect(await style(p.locator('[data-v="ttft-D"]'), 'color'), name).toBe(accent);
  }
  expect(await style(panel(page, '静态 batch').locator('.cbt__held').first(), 'fill')).toBe(await tokenColor(page, '--surface-2'));
  expect(await style(panel(page, '静态 batch').locator('.cbt__name').first(), 'fill')).toBe(await tokenColor(page, '--text'));
});

test('the panels sit side by side on desktop and stack on mobile, with no arrows, and the timelines and labels fit', async ({ page }, info) => {
  await page.goto(URL);
  const boxes: { x: number; y: number; width: number; height: number }[] = [];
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
  // 时间线整个在自己的面板里
  for (const [name, box] of NAMES.map((n, i) => [n, boxes[i]] as const)) {
    const svg = (await panel(page, name).locator('.viz-svg').boundingBox())!;
    expect(svg.x, name).toBeGreaterThanOrEqual(box.x - 0.5);
    expect(svg.x + svg.width, name).toBeLessThanOrEqual(box.x + box.width + 0.5);
  }
  await expectLabelsFit(page.locator('figure.cmp'));
  await expectFiguresFit(page);
});

test('prefill-decode and train-inference-mismatch point here', async ({ page }) => {
  await page.goto(URL);
  const others = ['inference/prefill-decode', 'alignment-rl/train-inference-mismatch'];
  await expect(page.locator('#related a')).toHaveCount(others.length);
  for (const other of others) {
    await expect(page.locator(`#related a[href$="${other}/"]`), other).toHaveCount(1);
    await page.goto(`${other}/`);
    await expect(page.locator('#related a[href$="inference/continuous-batching/"]'), other).toHaveCount(1);
    await expect(page.locator('.article'), other).toContainText(`「${TITLE}」那一页`);
    await page.goto(URL);
  }
});

test('the inference module lists continuous-batching fourth, with code', async ({ page }) => {
  await page.goto('inference/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 4)).toEqual(['prefill-decode', 'flash-attention', 'paged-attention', 'continuous-batching']);
  await expect(page.locator('article[data-topic="continuous-batching"]')).toContainText('5 道面试题 · 含手撕');
});
```

排队的虚线和最长间隔的线很细，`pointAtHit` 对准它们外面透明的命中线（线的中点往下 3px），先用 `elementFromPoint` 确认指到的是 `cbt__hit`（overthinking、moe-basics 的 spec 也这样做）；直接 `hover()` 一条水平线时 Playwright 会认为它不可见。读数的格子是 HTML，`[data-hl-on]` 的个数里算进去了。

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/continuous-batching.spec.ts`
Expected：`65 page(s) built`；`16 failed`（页面还不存在）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 8: 写页面**

新建 `src/content/topics/inference/continuous-batching.mdx`：

```mdx
---
title: Continuous batching：迭代级调度与 chunked prefill
module: inference
order: 4
summary: '请求级的静态 batch 要等整批做完才收新请求：先做完的请求占着位置，新请求只能排队。迭代级调度（Orca 提出，后来常叫 continuous batching）每跑完一步模型就重新决定下一步跑哪些请求，做完的马上离开，新请求下一步就能加入。新请求的 prompt 整段放进正在 decode 的那一步时，这一步变得很长，别的请求两个 token 之间隔得很久；chunked prefill 把 prompt 切成块，每一步先放 decode，再用 prefill 块把 token 预算填满，间隔短而稳定，代价是长 prompt 的首 token 晚一点、每一块都要重读前面的 KV'
keyPoints:
  - '请求级的静态 batch 有两个问题（Orca，2022，§3）：先做完的请求要等整批结束才能返回，还继续占着计算；新到的请求要等当前这一批全部做完才开始。迭代级调度让引擎每次只跑一个 iteration（模型的全部层跑一遍），每一步都重新选这一步跑哪些请求'
  - 'Orca 的 selective batching：线性层、LayerNorm 这些不区分请求的算子，把这一步所有请求的 token 摊平成 $[\sum L, H]$ 的矩阵一起算，attention 按请求拆开各算各的，所以新请求的整段 prompt 能和别的请求的 decode 放进同一步。Orca 在请求第一次被调度时按它的 `max_tokens` 预留 KV 的槽'
  - 'generation stall：一个长 prompt 整段放进来的那一步很长，正在 decode 的请求这两个 token 之间隔得很久。Sarathi-Serve（2403.02310）说 Orca 的混合 batch 照样会这样；Sarathi-Serve 描述的 vLLM 一步只跑全是 prefill 或全是 decode 的 batch，有显存就先跑新请求的 prefill'
  - 'chunked prefill（Sarathi-Serve 的 stall-free batching）：每一步先放所有正在 decode 的请求，再放没做完的 prefill，最后用新请求的 prefill 块把 token 预算填满。预算按 P99 的相邻 token 间隔的 SLO（服务等级目标）用一次 profiling 选，论文在严格和宽松的 SLO 下用 512 和 2048。2403.02310 v3 的摘要说 Mistral-7B 在一张 A100 上的服务容量是 vLLM 的 2.6 倍，Yi-34B 在两张 A100 上最多 3.7 倍'
  - '预算的取舍：预算越小，每一步越短、间隔越稳，但 prefill 被切得越碎，GPU 利用率低，每一块的 attention 还要重读前面几块的 KV；2403.02310 v3 在 Yi-34B（两张 A100，张量并行）上测到 chunk 512 时 prefill 最多慢约 25%，chunk 2048 时几乎没有开销'
stats:
  - { value: "36.9 倍", label: "Orca 在 GPT-3 175B（16 张 A100-40GB，合成负载）上，每个生成 token 的中位延迟同为 190 毫秒时，吞吐相对 FasterTransformer 的倍数" }
  - { value: "512 / 2048", label: "Sarathi-Serve 在严格和宽松的 SLO 下用的 token 预算，也就是每一步最多处理的 token 数" }
  - { value: "约 25%", label: "Sarathi-Serve v3 在 Yi-34B、两张 A100 上测到的 chunk 512 时 prefill 最多慢的比例；chunk 2048 时几乎没有开销" }
questions:
  - id: batching-why
    type: 概念
    q: LLM 服务为什么要按迭代调度（continuous batching）？请求级的静态 batch 浪费在哪？Orca 怎么让长度、阶段都不同的请求放进同一步？
    a: |
      **静态 batch 的两个问题。** 生成一个回答要跑很多步，每个请求要跑的步数不同，事先也不知道。以前的服务系统（Orca 对比的是 FasterTransformer）按请求调度：一批请求一起开始，等这一批全部做完才换下一批。Orca（2022）§3 指出两个问题：

      - **先做完的请求出不去**：它要等整批结束才能返回给用户，这期间还留在 batch 里占着计算。
      - **新请求进不来**：当前这一批没做完，新到的请求只能排队，哪怕 batch 里已经有请求做完了。

      训练没有这个问题：teacher forcing 一次前向就处理完整个 batch。

      **迭代级调度。** 调度器每次只让引擎跑一个 iteration（模型的全部层跑一遍，每个请求往前走一个 token），拿到结果就重新决定下一步跑哪些请求：做完的请求马上返回、离开 batch，新请求在下一步就能加入。Orca 自己的说法是 iteration-level scheduling；continuous batching 是后来的系统和文章常用的叫法。

      **长度、阶段都不同怎么放进同一步（selective batching）。** 同一步里有的请求在 prefill（Orca 叫 initiation phase，一次处理整段 prompt），有的在 decode（increment phase，每步 1 个 token），长度也都不同，拼不成一个规整的三维张量。Orca 的做法是线性层、LayerNorm、残差相加这些不区分请求的算子，把这一步所有请求的 token 摊平成一个 $[\sum L, H]$ 的矩阵一起算；attention 要区分请求，就按请求拆开各算各的，算完再拼回去。Orca 认为 attention 不合批损失不大：attention 没有参数，合批省不了读权重（读权重为什么是 decode 的大头，见「Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT」那一页）。

      **KV 的显存。** Orca 在请求第一次被调度时按它的 `max_tokens`（这个请求最多有多少个 token）预留 KV 的槽，保证生成到一半不会因为显存不够停下来；没用上的槽就浪费了。按需分块的做法见「PagedAttention：分页的 KV cache、块表与写时复制」那一页。

      **效果。** Orca 在 `GPT-3` 175B（16 张 A100-40GB，合成负载：prompt 32 到 512 个 token、输出 1 到 128 个）上，每个生成 token 的中位延迟同为 190 毫秒时，吞吐是 FasterTransformer 的 36.9 倍（每秒 6.81 个请求对 0.185 个）。这是同一延迟下的一个点，不是两者峰值吞吐的比。
  - id: batching-compare
    type: 对比
    q: 对照本页「图示」一节，同样 4 个请求，静态 batch、迭代级调度、chunked prefill 三种做法里，D 的 TTFT、A 的最大间隔、全部做完的时间各是多少？差别从哪来？
    a: |
      数都按图里的假设算：一步 $2 + n/16$ 毫秒，$n$ 是这一步处理的 token 数；读数保留一位小数。

      - **静态 batch**：A、B、C 一起 prefill（144 个 token，11 毫秒），之后每步 decode。B 在 15.4 毫秒、A 在 23.9 毫秒就出完了，但要等 C 在 28 毫秒做完，整批才一起离开；8 毫秒到达的 D 一直排到 28 毫秒，再单独 prefill 256 个 token（18 毫秒），TTFT 38.0 毫秒。decode 的步都很短，A 的最大间隔只有 2.2 毫秒。全部做完 54.3 毫秒，14 步。
      - **迭代级调度**：B 在 15.4 毫秒离开，下一步 D 就加入，TTFT 降到 25.5 毫秒。这一步要算 D 的 256 个 token 加 A、C 各 1 个 decode，一共 258 个 token、18.1 毫秒，A、C 的这两个 token 之间就隔了 18.1 毫秒。全部做完 44.3 毫秒，9 步：位置一空出来就有人用。
      - **chunked prefill**：每一步先放 decode，再用 prefill 填满 96 个 token 的预算，一步最长 8 毫秒。D 的 prompt 分 94、94、68 三块，和 A、C 的 decode 一起跑，A、C 的最大间隔降到 8.0 毫秒；D 的 TTFT 是 29.7 毫秒，比迭代级调度晚 4.2 毫秒。第一步的预算被 A、B 的 prompt（64 + 32）用完，C 的 prompt 推到第二步，C 的 TTFT 从 11.0 变成 13.1 毫秒。全部做完 46.3 毫秒，10 步。

      **差别从哪来。** 三种做法只有两处不同：新请求什么时候能加入（静态 batch 要等整批做完，另外两种有空位的下一步就行），prefill 怎么放（整段放进一步，还是切成块和 decode 一起放）。一步的时间随 token 数增长，整段 prefill 放进来的那一步，所有正在 decode 的请求都被这段 prefill 拖住；切成块以后每一步的长度有了上限，代价是 prefill 拖成几步。三种做法处理的 token 一样多，做完的时间只差在步数上：每多一步，多付一次 2 毫秒的固定开销（见本页「推导」一节）。
  - id: batching-budget
    type: 计算
    q: 按本页「图示」的时间模型（一步 $2 + n/16$ 毫秒），A、C 两个请求一直在 decode，D 的 256 个 token 用 chunked prefill 做。要相邻两个 token 的间隔不超过 8 毫秒，token 预算最多多大？D 的 prefill 要几步、一共多久？预算取 32 呢？真实系统里预算怎么定？
    a: |
      **预算上限。** 每一步的时间 $2 + n/16 \le 8$，所以 $n \le 96$，预算最多 96 个 token。A、C 各占 1 个，每步留给 D 的 prefill 94 个。

      **预算 96。** D 要 $\lceil 256 / 94 \rceil = 3$ 步：94、94、68。前两步都是满预算，各 8 毫秒；第三步 $68 + 2 = 70$ 个 token，$2 + 70/16 = 6.375$ 毫秒。prefill 一共 22.375 毫秒。本页图里的 chunked prefill 面板就是这个数：D 在 15.3125 毫秒加入，TTFT $= (15.3125 - 8) + 22.375 = 29.6875$ 毫秒，读数写 29.7。

      **预算 32。** 每步留给 D 30 个，要 $\lceil 256 / 30 \rceil = 9$ 步：8 步各 30 个，最后一步 16 个。前 8 步各 $2 + 32/16 = 4$ 毫秒，最后一步 $2 + 18/16 = 3.125$ 毫秒，一共 35.125 毫秒。间隔降到 4 毫秒，prefill 却慢了 12.75 毫秒：每一步 2 毫秒的固定开销付了 9 次。

      **不切。** 256 个 token 一步做完：$2 + 258/16 = 18.125$ 毫秒，prefill 最快，A、C 的这一次间隔也是 18.125 毫秒。

      **真实系统里怎么定。** Sarathi-Serve（2403.02310 v3 §4.3）说预算由两件事决定：相邻 token 间隔的 SLO 要小的预算，chunked prefill 的开销（GPU 利用率低、每一块都要重读前面的 KV）要大的预算。Sarathi-Serve 用一次 profiling（论文用的是推理模拟器 Vidur）找出不违反 SLO 的最大 token 数；§5 在严格和宽松的 SLO 下用 512 和 2048。还要照顾矩阵乘的分块：§4.3 说某些情况下 chunk 取 257 比取 256 的 prefill 时间多 32%，所以预算要取分块大小的整数倍。
  - id: batching-invariance
    type: 概念
    q: 同一个 prompt、temperature 设成 0，发给同一个推理服务两次，输出可能不一样。原因是什么，和 continuous batching 有什么关系？怎样做到每次一样，代价是什么？
    a: |
      **不只是「并发加浮点」。** 常见的解释是浮点加法不满足结合律，GPU 上的线程谁先算完不确定，所以结果不确定。Thinking Machines Lab 2025 年的博客（Horace He 等）说这不是全部：LLM 的前向里通常一次原子加也没有，同样的输入、同样的 batch 跑两次，结果逐位相同。

      **真正的原因是缺少 batch 不变性。** 多数 kernel 按输入的形状选并行和归约的方式：batch 小时矩阵乘沿归约维度切开（split-K），RMSNorm 把一行拆给几个线程再合并，decode 的 attention 沿 KV 切段再合并（split-KV）。归约的顺序变了，浮点结果就差一点。一个请求和多少别的请求一起算，由服务器当时的负载决定；continuous batching 每一步都重新组 batch，同一个请求每一步遇到的 batch 大小都可能不同。博客的说法是，几乎所有推理服务不确定的主要原因，是负载（因而 batch 大小）在变。LLM-42（2601.17768）的说法一致：动态 batching 加上随 batch 大小改变归约顺序的 kernel。在 batch 里排第几通常不影响结果，2601.17768 把这叫 position-invariant，例外是环形的 AllReduce。

      **chunked prefill 和 prefix caching 也会改变结果。** 同一个 token 的 attention，可能在一次完整的 prefill 里算，也可能在 chunked prefill 的某一块里算、前面的 K、V 从 cache 里读。博客说归约顺序不能依赖这个请求这一步处理了多少个 token：先把新的 K、V 写进 cache 和页表，再算 attention；split-KV 固定每一段的长度，不固定段数（split-KV 见「FlashAttention 1/2/3：分块、online softmax 与 split-KV」那一页）。

      **有多大。** 博客用 `Qwen3-235B-A22B-Instruct-2507`、temperature 0、同一个 prompt 采样 1000 次、每次 1000 个 token：得到 80 种不同的结果，最多的一种出现 78 次；前 102 个 token 全都一样，第 103 个开始分叉。换成 batch 不变的 kernel 以后 1000 次完全一样。

      **代价。** 博客在一张 GPU 上用 `Qwen3-8B` 跑 1000 个请求（输出 90 到 110 个 token）：vLLM 默认 26 秒，未优化的确定性版本 55 秒，改进 attention kernel 以后 42 秒。LLM-42 在 `Llama-3.1-8B-Instruct`、H100 PCIe 上测到，按这个模型前馈层下投影的形状，batch 不变的矩阵乘 kernel 最高 194 TFLOPs/s，cuBLAS 是 527；SGLang 打开确定性模式以后离线吞吐降 24% 到 36%。LLM-42 平时照常走快的非确定路径，再用固定形状的验证把生成的 token 重放一遍，一致的才交给用户，不一致的回滚，只有要求确定性的请求付这个代价；LLM-42 的局限是 prefill 和 decode 用不同的归约方式，不支持跨请求共用 prefix cache。

      **为什么 RL 要关心。** RL 训练用推理引擎采样、训练端重算概率；推理端为了吞吐不用 batch 不变的 kernel，同一个输入两边算出的概率不同。这对训练的影响和修正见「训推不一致与修正」那一页。

      **追问：不改 kernel 能不能确定？** 2026 年的 2608.14376（CoRun）的摘要说，batch 不变的 kernel 限制了分块和拆分归约，延迟高出 2 倍多、吞吐最多降 74%；CoRun 利用多数 kernel 对位置不变的性质，单独做 prefill、decode 用固定形状的 batch，摘要说吞吐比 batch 不变的做法高 15% 到 324%，TTFT 平均降 51.8%，没写 GPU。2026 年的 2611.06977（BlockLock）只固定被保护的那个请求看到的 batch 形状，摘要说在同样的工作量下，延迟比 vLLM 的 batch 不变模式降 53.5% 到 55.0%、吞吐高 115.2% 到 122.2%（测了五个稠密模型和 A6000、A100、H100 三种单卡，摘要没写这个范围对应哪个设置）。
  - id: batching-conflict
    type: 开放
    q: 线上服务既要 TTFT 低，又要相邻 token 的间隔稳定，两个要求冲突时，你怎么调 continuous batching？
    a: |
      **冲突在哪。** TTFT 想让新请求的 prefill 尽快做完，最好整段一步做完；相邻 token 的间隔想让每一步都短，最好别让长 prefill 插进来。Sarathi-Serve（2403.02310）把调度分成两类：prefill 优先（Orca、vLLM，有显存就先跑新请求的 prefill，TTFT 低，正在 decode 的请求会卡住，论文叫 generation stall）和 decode 优先（FasterTransformer 一类请求级的 batch，不卡，但 batch 小、吞吐低，新请求等得久）。

      **看什么指标。** 间隔要看分位数，不能只看平均：TPOT（每个输出 token 的时间）是一个请求里的平均，偶尔一次很长的间隔会被摊薄。Sarathi-Serve 的 SLO 定在 P99 的相邻 token 间隔上，TTFT 看中位数。

      **能调的旋钮。**

      - **token 预算（chunk 大小）**：最直接。预算小，每一步短、间隔稳，但长 prompt 的 TTFT 变长、chunk 的开销变大；预算大则反过来。Sarathi-Serve 按 SLO 用一次 profiling 选，严格和宽松的 SLO 下分别用 512 和 2048。
      - **最大 batch**：batch 大，吞吐高，但每一步读的 KV 多、步长变长（见「Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT」那一页）。Sarathi-Serve §3.2 说 Orca 建议用更小的 batch 压住延迟的尖峰，但这会伤吞吐。
      - **准入和排序**：排队太长时限制新请求进来，或者按离 SLO 还剩多少时间排先后。
      - **分开部署**：把 prefill 和 decode 放到不同的 GPU 上，两边互不干扰；代价是要把 KV 传过去，两边的卡数还要配比。

      **我会怎么做。** 先按业务定两个 SLO（聊天看 P99 的间隔，代码补全更看 TTFT），用压测找出预算和最大 batch 的组合：间隔不超标的前提下取最大的预算，吞吐最高。prompt 普遍很长、两个 SLO 都很紧时，再考虑分开部署。

      **追问：chunk 大小能不能每一步自己定？** 2026 年的 2609.07883 的摘要说固定的 chunk 大小两头不讨好：块小，每一块都付启动的开销；块大，间隔出现尖峰。这篇的方法 SLOWeave 每一步选预计能在最早的 decode 截止时间之前做完的最大 chunk，在单调的步长模型上做对数时间的搜索；在 25 毫秒的 TPOT 目标下，goodput（满足 SLO 的前提下能服务的最大请求率，摘要没写达标率的目标）比最好的固定 chunk 基线高 39%（混合请求）和 38%（长上下文），10 毫秒的目标下是 3.3 倍和 2.4 倍；摘要没写模型和 GPU，也没说这些数来自模拟器还是 GPU 上的运行。2026 年的 2612.08824 用线性规划算每一步 prefill 和 decode 各放多少 token，摘要说吞吐比基线调度最多高 50%，没写基线是哪一种。
related:
  - prefill-decode
  - train-inference-mismatch
papers:
  - { title: "Orca: A Distributed Serving System for Transformer-Based Generative Models", url: "https://www.usenix.org/conference/osdi22/presentation/yu", year: 2022 }
  - { title: "SARATHI: Efficient LLM Inference by Piggybacking Decodes with Chunked Prefills", arxiv: "2308.16369", year: 2023 }
  - { title: "Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve", arxiv: "2403.02310", year: 2024 }
  - { title: "Defeating Nondeterminism in LLM Inference", url: "https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/", year: 2025 }
  - { title: "LLM-42: Enabling Determinism in LLM Inference with Verified Speculation", arxiv: "2601.17768", year: 2026 }
  - { title: "CoRun: Padding is Simple and Efficient for Deterministic LLM Inference", arxiv: "2608.14376", year: 2026 }
  - { title: "Deadline-Aware Adaptive Prefill Chunking for Efficient Large Language Model Serving", arxiv: "2609.07883", year: 2026 }
  - { title: "BlockLock: Reproducible LLM Inference with Fixed Batch Geometry", arxiv: "2611.06977", year: 2026 }
  - { title: "Throughput optimal batching of tokens for LLM Inference", arxiv: "2612.08824", year: 2026 }
reviewed: false
updated: 2026-12-17
---
import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import Compare from '@/components/compare/Compare.astro';
import ComparePanel from '@/components/compare/ComparePanel.astro';
import BatchTimelinePanel from '@/components/viz/BatchTimelinePanel';

## 直觉

生成一个回答要跑很多步，每一步每个请求往前走一个 token；各个请求的 prompt 长短不同，要生成多少个 token 也不同，事先不知道。把请求凑成 batch 一起算，是为了让读一遍权重摊到更多的 token 上（decode 为什么受读权重的限制，见「Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT」那一页）。问题是怎么凑。

请求级的静态 batch 像一辆坐满才发车、所有人都到站才回来的班车：先到站的人下不了车，路上招手的人上不来。迭代级调度把调度的单位从「一个请求」换成「一步」：每跑完一步就看一眼，谁做完了就让他走，有空位就让排队的人上来。

<mark>迭代级调度（continuous batching）让 batch 每一步都尽量满着；新请求的长 prompt 整段放进来时，这一步变得很长，正在 decode 的请求被卡住。chunked prefill 把 prompt 切成块、和 decode 一起放，每一步的 token 数有上限，间隔稳定，代价是长 prompt 的首 token 晚一点。</mark>

## 图示

<Compare
  label="同样 4 个请求在一张最多同时跑 3 个请求的 GPU 上，按静态 batch、迭代级调度、chunked prefill 三种做法调度的时间线，每个请求的 TTFT 和相邻两个 token 的最大间隔"
  legend={[
    { tone: 'accent', label: 'prefill（块）和输出的 token（点）' },
    { tone: 'muted', label: '排队（虚线）、做完了还占着位置（虚线框）' },
    { tone: 'warn', label: '每个请求最长的一段间隔' },
  ]}
  legendNote="每个面板：4 行是 4 个请求，横轴是时间（毫秒），竖的细线是每一步的边界；下面是每个请求的 TTFT（首 token 延迟）和相邻两个 token 的最大间隔（毫秒）"
  corner="做法"
  columns={[
    { label: '新请求何时加入', key: true, hl: 'join' },
    { label: 'prefill 怎么放', hl: 'chunk' },
    { label: 'token 间隔', hl: 'gap' },
    { label: '代价' },
  ]}
  rows={[
    { name: '静态 batch', cells: ['整批做完以后', '整批一起，一步做完', '稳，但要先排队', '做完的占着位置'] },
    { name: '迭代级调度', cells: ['有空位的下一步', '整段放进一步', '被整段 prefill 拉长', '长 prompt 卡住别人'] },
    { name: 'chunked prefill', cells: ['有空位的下一步', '按预算切成块', '有上限', '首 token 晚一点'] },
  ]}
  mobile="stack"
>
  <ComparePanel name="静态 batch" note="整批进、整批出">
    <BatchTimelinePanel kind="static" />
  </ComparePanel>
  <ComparePanel name="迭代级调度" note="空位下一步就收">
    <BatchTimelinePanel kind="iteration" />
  </ComparePanel>
  <ComparePanel name="chunked prefill" note="预算 96 个 token">
    <BatchTimelinePanel kind="chunked" />
  </ComparePanel>
  <Fragment slot="caption">

电脑上把鼠标移到排队的虚线、prefill 的块或最长间隔的线上（手机上点一下），三个面板里同一种东西、读数里对应的一列、维度表里对应的一列和「手撕」里对应的一行一起高亮。

示意：一张 GPU 最多同时跑 3 个请求；A、B、C 一开始就在（prompt 64、32、48 个 token，输出 7、3、9 个），D 在 8 毫秒到达（prompt 256 个，输出 5 个），输出的个数含 prefill 产出的第一个 token。每一步的时间按假设的 $2 + n/16$ 毫秒算（$n$ 是这一步处理的 token 数），不对应哪一款 GPU，也不算 attention 读 KV 随上下文变长；请求和预算都取得很小（Sarathi-Serve 用的预算是 512 和 2048）。

  </Fragment>
</Compare>

## 推导

**一步的时间。** 本页的图假设一步的时间只看这一步处理了多少个 token：

$$
t_{\text{step}} = c_0 + c_1\, n
$$

$c_0$ 是每一步的固定开销，$c_1$ 是每个 token 的开销；图里 $c_0 = 2$ 毫秒、$c_1 = 1/16$ 毫秒，都是假设的。小 batch 的 decode 受读权重的限制，一步主要是 $c_0$；prefill 受算力限制，主要是 $c_1 n$。真实的步长还和每个请求的上下文长度有关（attention 要读 KV），这里不算。

**做完的时间只差在步数上。** 每个请求的 prompt 都要算一遍，每个输出 token（第一个除外）都要 decode 一次，所以三种做法处理的 token 一样多，图里是 $N = 400 + 20 = 420$ 个。GPU 一直没有空着的时候，做完的时间是

$$
T = S\, c_0 + N c_1
$$

$S$ 是步数。静态 batch 14 步、迭代级调度 9 步、chunked prefill 10 步，所以是 54.25、44.25、46.25 毫秒。静态 batch 慢在 A、B 做完以后，C 一个人 decode 的那几步空着两个位置，D 用不上；chunked prefill 比迭代级调度多一步，多付一次 $c_0$。

**间隔的上界。** 一个正在 decode 的请求，相邻两个 token 的间隔就是中间那一步的时间。迭代级调度里，一个 $P$ 个 token 的 prompt 和 $m$ 个 decode 放进同一步：

$$
g = c_0 + c_1 (P + m)
$$

图里 $P = 256$、$m = 2$，$g = 18.125$ 毫秒，prompt 越长卡得越久。chunked prefill 每一步最多 $b$ 个 token：

$$
g \le c_0 + c_1\, b
$$

$b = 96$ 时不超过 8 毫秒，和 prompt 多长无关。

**代价：重读前面的 KV。** prompt 切成 $N$ 块、每块 $c$ 个 token 时，第 $j$ 块的 attention 要读前面 $(j - 1)c$ 个 token 的 K、V。整段 prefill 时这些 K、V 和 query 在同一个 kernel 里算出来就用；切块以后，后面的块要从显存里重读它们，一共

$$
R = \sum_{j=1}^{N} (j - 1)\, c = \frac{c\, N (N - 1)}{2}
$$

个 token 的 K、V，约 $P^2 / (2c)$：块越小，重读得越多。第 1 块的 K、V 被后面的块读 $N - 1$ 次（2403.02310 v3 §4.3 的数法）。浮点运算不变：因果 mask 下每个 query 要看的 key 和整段 prefill 时一样。Sarathi-Serve v3 §4.3 说即使块很小，prefill 的 attention 仍然受算力限制，剩下的开销主要是启动 kernel 这类固定开销；§5.4.1 在 `Yi-34B`（两张 A100，张量并行）上测到 chunk 512 时 prefill 最多慢约 25%，2048 时几乎没有开销。更早的 Sarathi（2308.16369 §5.4）在 `LLaMA-13B`、一张 A6000 上测到 chunk 256 和 512 时 prefill 的损失分别在 20% 和 10% 以内，chunk 64 时 prefill 的总时间约是原来的 5 倍。

<Callout type="warn">
迭代级调度不等于 chunked prefill。Orca 的混合 batch 已经能把新请求的 prompt 和别人的 decode 放进同一步，但 prompt 是整段放进去的，长 prompt 的那一步照样很长；Sarathi-Serve 说 Orca 的混合 batch 也会卡住 decode。chunked prefill 也不是白来的：prefill 拖成几步，每一块都要重读前面的 KV、多付一次每一步的固定开销，块太小时 prefill 明显变慢；块长还要取矩阵乘分块大小的整数倍，Sarathi-Serve 说某些情况下 chunk 从 256 改成 257，prefill 多花 32% 的时间。
</Callout>

## 手撕

纯 Python 的离散时间调度模拟器，和本页的图是同一个算法：一张 GPU、最多同时跑 `slots` 个请求，每一步的时间按 $c_0 + c_1 n$ 算。测试检查三种做法的 TTFT、最大间隔和步数和图里一样，静态 batch 一批开跑以后有空位也不收人，chunked prefill 每一步不超过预算、prefill 没做完不出 token，每个 token 只算一次，预算越大 D 的 TTFT 不增、A 的最大间隔越长，预算放得下整段 prompt 时和迭代级调度一样。

<AnnotatedCode src="inference/continuous_batching.py" region="main" />
```

页面里的数（Design decision 4、10）：图的读数和 `batching-compare`、`batching-budget`、「推导」里的 54.25、44.25、46.25 毫秒、18.125 毫秒、22.375 毫秒、35.125 毫秒都按 $2 + n/16$ 精确算出（计划作者算的，不是论文的数）。论文的数见「核对过的数字」：Orca 的 36.9 倍是同一延迟下的一个点；Sarathi-Serve 写 v3 的摘要（Mistral-7B 的 2.6 倍没有「最多」、Yi-34B 的 3.7 倍有）；chunk 512 的「最多约 25%」和 2048 的「几乎没有开销」是 v3 §5.4.1；257 对 256 的 32% 是 v3 §4.3 的「某些情况下」；SARATHI 的 20% / 10% 和约 5 倍是 2308.16369 §5.4（`LLaMA-13B`、一张 A6000）。Thinking Machines Lab 的博客写日期（2025 年 9 月），按 `url` 条目放进 `papers`；Orca 不在 arXiv 上，也按 `url` 条目放进 `papers`（USENIX 的论文页）。2026 年 6 月以后的 4 篇（2608.14376、2609.07883、2611.06977、2612.08824）只在以「**追问」开头的段落里（D36）。

- [ ] **Step 9: prefill-decode、train-inference-mismatch 的一句和 `related`，两个 8a 的 spec**

`src/content/topics/inference/prefill-decode.mdx`，8a 的页（执行前要复核），`prefill-metrics` 答案里 TPOT 那一条：

原文：

```markdown
这一步就被拖长。
```

改成：

```markdown
这一步就被拖长（迭代级调度和 chunked prefill 怎么处理这件事，见「Continuous batching：迭代级调度与 chunked prefill」那一页）。
```

`src/content/topics/inference/prefill-decode.mdx`，`related`：

原文：

```yaml
  - flash-attention
  - paged-attention
papers:
```

改成：

```yaml
  - flash-attention
  - paged-attention
  - continuous-batching
papers:
```

`src/content/topics/alignment-rl/train-inference-mismatch.mdx`，`mismatch-sources` 答案里「batch 不变性」那一条的末尾：

原文：

```markdown
引 Thinking Machines Lab 2025 的博客）。
```

改成：

```markdown
引 Thinking Machines Lab 2025 的博客）。服务端的 batch 为什么一直在变、怎样做到每次一样，见「Continuous batching：迭代级调度与 chunked prefill」那一页。
```

`src/content/topics/alignment-rl/train-inference-mismatch.mdx`，`related`：

原文：

```yaml
related: [grpo-variants, kl-estimators, moe-basics]
```

改成：

```yaml
related: [grpo-variants, kl-estimators, moe-basics, continuous-batching]
```

`tests/e2e/prefill-decode.spec.ts`，8a 的 spec（执行前要复核），`related` 多了一页：

原文：

```ts
  await expect(page.locator('#related a')).toHaveCount(2);
```

改成：

```ts
  await expect(page.locator('#related a')).toHaveCount(3);
```

`tests/e2e/paged-attention.spec.ts`，8a 的 spec（执行前要复核），模块页上 paged-attention 后面多了页：

原文：

```ts
expect(ids).toEqual(['prefill-decode', 'flash-attention', 'paged-attention']);
```

改成：

```ts
expect(ids.slice(0, 3)).toEqual(['prefill-decode', 'flash-attention', 'paged-attention']);
```

train-inference-mismatch 是第 2 批的页（`reviewed: false`、`updated: 2026-12-16`，等用户审），只加这一句，`updated` 不改。它的 E2E 不数 `#related a`，不用改。

- [ ] **Step 10: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/continuous-batching.spec.ts tests/e2e/prefill-decode.spec.ts tests/e2e/paged-attention.spec.ts tests/e2e/train-inference-mismatch.spec.ts tests/e2e/samples.spec.ts tests/e2e/home.spec.ts`
Expected：`66 page(s) built`；`180 passed`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 11: README**

`README.md`，联动 key 清单，在「mlp-backprop 的计算图节点」前面（8a 加的 paged-attention 一段后面）：

原文：

```markdown
mlp-backprop 的计算图节点
```

改成：

```markdown
continuous-batching 的 `join`（三个面板里 D 排队的虚线、TTFT 一列、维度表的「新请求何时加入」一列和 `simulate` 里收进新请求的一行）、`chunk`（prefill 的块、维度表的「prefill 怎么放」一列和算这一步放多少 prefill 的一行）、`gap`（每个请求最长间隔的线、最大间隔一列、维度表的「token 间隔」一列和 `max_gap` 的 return）；mlp-backprop 的计算图节点
```

`README.md`，「现有的解法」，在 `coding/mlp_backprop.py` 前面（8a 加的 `inference/paged_attention.py` 后面）：

原文：

```markdown
、`coding/mlp_backprop.py`（NumPy
```

改成：

```markdown
、`inference/continuous_batching.py`（一张 GPU 上的离散时间调度模拟器：静态 batch、迭代级调度、chunked prefill 三种做法，每一步的时间按假设的固定开销加每个 token 的开销算，纯 Python；测试检查三种做法的 TTFT、相邻 token 的最大间隔和步数和 continuous-batching 的图一样，静态 batch 一批开跑以后有空位也不收人，chunked prefill 每一步不超过预算、prefill 没做完不出 token，预算越大 D 的首 token 不会更晚、A 的间隔越长）、`coding/mlp_backprop.py`（NumPy
```

`pytest.ini` 不用改：这个解法不 import 别的目录。

- [ ] **Step 12: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  88 passed (88)`、`Tests  652 passed (652)`（本任务不加单元测试）；pytest `459 passed`；`66 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`857 passed`、`11 skipped`（本页的 spec 8 × 2 个，`samples.spec.ts` 按页面数多 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 87、对比 52、计算 49、开放 55、手撕 42，共 285 题。

Run: `grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色" src/content/topics/inference solutions/inference`
Expected：没有输出。

Run: `grep -nwE "FA2|FA3|IO|GEMM|GEMV|COW|DRAM|SM|TBT|ITL|EP|PD|SSD|LRU|RDMA|AFD|DP|PP" src/content/topics/inference/continuous-batching.mdx | grep -v "{ title:"`
Expected：没有输出。

本页按 id 引用的论文都在 `papers` 里、`papers` 按 id 排好序，2026 年 6 月以后的 id 只出现在答案里：

```bash
f=src/content/topics/inference/continuous-batching.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
```

Expected：`continuous-batching.mdx [] [] True` 和 `[]`。本页答案里 2026 年 6 月以后的 id 都在以「**追问」开头的段落里（人工看一遍 `batching-invariance`、`batching-conflict`）。

- [ ] **Step 13: 量表格、公式和代码块**

`npm run build && npx astro preview --port 4399 --host 127.0.0.1`（另开一个终端），然后在仓库根目录就地运行（不要把脚本拷进仓库根目录）：

```bash
for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs inference/continuous-batching/; done
ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs inference/continuous-batching/ inference/prefill-decode/ alignment-rl/train-inference-mismatch/
```

Expected：1280 一行 `tables=[{"cw":760,"nat":672,"slack":88}] displays=5 cut=0 minDisplaySlack=497`；390 一行 `pageOverflow=0 scrollingDisplays=0`；`pre-scroll` 的三个 `[1280]` 行都是 `scrollingPre=[]`；continuous-batching、prefill-decode 的 `[1280]` 行 `scrollingAc=[]`（本页最长的一行代码拆成了两行），train-inference-mismatch 是 `scrollingAc=[{"i":0,"over":112}]`（旧页，在 D62 的全站清单里，本计划不改）。390 上 prefill-decode、train-inference-mismatch 的 `pre` 和三页的 AnnotatedCode 在自己的框里滚动，可以接受。演练时量到的每个公式的余量（1280 / 390）：推导里 $t_{\text{step}}$ 631 / 221、$T$ 630 / 220、$g$ 598 / 188、$g \le$ 657 / 247、$R$ 497 / 87；答案里没有 display 公式。数字差几个像素没关系，余量是负的才要改。

- [ ] **Step 14: 人工看一遍**

预览还开着，打开 `http://127.0.0.1:4399/inference/continuous-batching/`。四种组合都看一遍（1280 亮、1280 暗、390 亮、390 暗），每种都悬停或点一次：
- 1280 宽：三个面板并排、一样宽，没有箭头；每个面板 4 行（A、B、C、D），主色的 prefill 块、点是输出的 token，竖的细线是每一步的边界，时间轴 0 到 50 加「毫秒」。静态 batch 里 A、B 后面有虚线框（做完了还占着位置），D 在 28 毫秒才开始；迭代级调度里 D 的 prefill 是一整块长条，A、C 下面最长间隔的警示色线横跨这一块；chunked prefill 里 D 的 prompt 是三块，C 的 prompt 在第二步。
- 鼠标移到 chunked prefill 里 D 的一块上：三个面板所有 prefill 的块、维度表「prefill 怎么放」一列和「手撕」里 `take = …` 一行一起高亮，其余变淡；移到迭代级调度 A 下面的警示色线上（线的下沿一点）：12 条最长间隔的线、三个面板的最大间隔一列和 `max_gap` 的 return。
- `batching-compare` 的题干以「对照本页「图示」一节，」开头，下面有「↑ 回看图示对比」。正文里 TTFT、TPOT、SLO、KV 有词表的弹出说明，「详解」指向 prefill-decode。
- 390 宽：三个面板上下排，时间线缩到面板宽，读数的三列不折行；维度表在自己的框里横向滚动，页面没有横向滚动；展开所有答案也没有。
- 暗色主题：prefill 的块、token 的点、警示色的线、虚线框和读数里的数字都看得清。
- 模块页 `/inference/` 第四张卡片写「5 道面试题 · 含手撕」；首页「推理优化」写「4 个知识点 · 22 题」，「手撕代码」写「47 个知识点 · 47 题」（本页有 `## 手撕` 一节、没有手撕题）。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出（没停掉就按查到的 PID 停）。

- [ ] **Step 15: 提交**

```bash
git add solutions/inference/continuous_batching.py solutions/inference/test_continuous_batching.py tests/e2e/continuous-batching.spec.ts src/content/topics/inference/continuous-batching.mdx src/content/topics/inference/prefill-decode.mdx src/content/topics/alignment-rl/train-inference-mismatch.mdx tests/e2e/prefill-decode.spec.ts tests/e2e/paged-attention.spec.ts README.md
git commit -m "feat: continuous-batching topic, the fourth page of the inference module, with static batching, iteration-level scheduling and chunked prefill compared on one timeline, the chunk budget, batch invariance and a discrete-time scheduler in pure Python, tests and E2E; link it from prefill-decode and train-inference-mismatch"
```

---

### Task 3: prefix-caching 的图（`RadixCacheStepper`）

**推荐模型：** standard（一棵 radix tree 的插入、切边、匹配、按引用计数和最后使用时间删叶子；5 帧都由同一份代码算出来）

**Files:**
- Create: `src/lib/prefix-caching.ts`、`src/components/viz/RadixCacheStepper.tsx`、`tests/unit/prefix-caching.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `rdx__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`Board`（`width`、`height`、`label`）、`Stepper`（`label`、`steps`、children 是 `(step) => ReactNode`）、`StepDef`。页面里用 `<RadixCacheStepper client:visible />`（Task 4）。
- Produces：
  - `src/lib/prefix-caching.ts`：`PcNode`（`tokens`、`parent`、`children: Map<string, PcNode>`、`ref`、`last`）、`RadixCache(capacity)`（`root`、`size`、`clock`、`evicted`、`lastLeaf`、`lastSplit`；`match(tokens)` → `{ hit, path }`、`split(node, k)` → 上半段、`request(tokens)` → 命中的 token 数、`release(tokens)`、`evict(need)`（没有可删的叶子时抛错）、`nodes()`（按层列出））、`usablePrefix(hit, interval)`、`PC_CAPACITY`（12）、`PC_INTERVAL`（4）、`PC_REQUESTS`（A 到 E）、`PcName`、`PcStatus`（`'hit' | 'new' | 'old' | 'evicted' | 'stale'`）、`PcView`（`label`、`tokens`、`status`、`ref`、`last`、`row`、`depth`、`col`、`parent`）、`PcFrame`（`name`、`hit`、`usable`、`computed`、`before`、`size`、`evicted`、`locked`、`split`、`nodes`）、`pcFrames()`（5 帧，缓存）；几何 `PC`（`W` 208、`H` 106、`ROOT_X` 7、`X0` 16、`CW` 20、`CH` 14、`GAP` 12、`Y0` 22、`ROW` 30、`META` 9）、`pcX(v)`、`pcY(row)`、`pcMeta(v)`（`t4 ×2`）。
  - `src/components/viz/RadixCacheStepper.tsx`：`RADIX_STEP_DEFS`（5 步的标题和说明）、`RadixFigure({ step })`（`div.rdx[data-step]`：SVG 里入边 `path.rdx__edge`（删掉的叶子是 `rdx__edge rdx__edge--gone`）、根 `circle.rdx__root`、每个节点一个 `g.rdx__node.rdx__node--{status}`，里面每个 token 一个 `rect.rdx__tok` 和 `text.rdx__lbl`，节点下面 `text.rdx__meta`；第 ⑤ 步存了状态的位置 `g.rdx__ckpt`；下面 `div.rdx__read` 里的 `p.rdx__row`，数字在 `b[data-v="hit-toks"]`、`hit`、`computed`、`size`、`usable`、`split`、`evicted`；再下面 `p.rdx__note`）、默认导出 `RadixCacheStepper`。
  - 联动 key：`match`（命中的节点和命中那一行）、`split`（第 ② 步切出来的下半段和切开那一行）、`lock`（引用计数大于 0 的节点下面的小字）、`evict`（删掉的叶子和删掉那一行）、`ckpt`（第 ⑤ 步状态没存的节点、存了状态的位置和那一步的读数）。Task 4 的 `prefix_caching.py` 五个都用。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/prefix-caching.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { RADIX_STEP_DEFS, RadixFigure } from '../../src/components/viz/RadixCacheStepper';
import { PC, PC_CAPACITY, PC_INTERVAL, PC_REQUESTS, pcFrames, pcMeta, pcX, pcY, RadixCache, usablePrefix } from '../../src/lib/prefix-caching';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => html.match(new RegExp(`data-v="${key}">([^<]*)<`))?.[1];
const row = (f: ReturnType<typeof pcFrames>[number]) => f.nodes.map((n) => [n.label, n.status, n.ref, n.last, n.row, n.depth, n.col]);

describe('prefix-caching data', () => {
  it('the radix tree: a hit in the middle of an edge splits it, the shared part keeps the KV, the rest becomes a new leaf', () => {
    const c = new RadixCache(12);
    expect(c.request(['x', 'y', 'z', 'w'])).toBe(0);
    c.release(['x', 'y', 'z', 'w']);
    expect(c.request(['x', 'y', 'q'])).toBe(2);
    expect(c.nodes().map((n) => [n.tokens.join(''), n.ref])).toEqual([
      ['xy', 1],
      ['zw', 0],
      ['q', 1],
    ]);
    expect(c.size).toBe(5);
    expect(c.match(['x', 'y', 'z', 'w', 'u'])).toMatchObject({ hit: 4 });
    expect(c.match(['x', 'q'])).toMatchObject({ hit: 1 });
  });
  it('splitting an edge that a running request holds keeps its count on both halves, and release brings every count back to 0', () => {
    const c = new RadixCache(12);
    c.request(['x', 'y', 'z', 'w']);
    c.request(['x', 'y', 'q']);
    expect(c.nodes().map((n) => n.ref)).toEqual([2, 1, 1]);
    c.release(['x', 'y', 'z', 'w']);
    c.release(['x', 'y', 'q']);
    expect(c.nodes().map((n) => n.ref)).toEqual([0, 0, 0]);
  });
  it('eviction takes the least recently used unlocked leaf and throws when every leaf is in use', () => {
    const c = new RadixCache(4);
    c.request(['a', 'b']);
    c.request(['c', 'd']);
    c.release(['a', 'b']);
    c.release(['c', 'd']);
    c.request(['c', 'd']);
    c.release(['c', 'd']);
    c.request(['e', 'f']);
    expect(c.evicted.map((n) => n.tokens.join(''))).toEqual(['ab']);
    expect(() => c.request(['g', 'h', 'i'])).toThrow();
  });
  it('a hybrid model can only use the prefix up to the last stored state', () => {
    expect([0, 3, 4, 6, 7, 8, 9].map((h) => usablePrefix(h, 4))).toEqual([0, 0, 4, 4, 4, 8, 8]);
  });
  it('the five frames: hits, tokens computed, cache size, the split edge and the evicted leaf', () => {
    const f = pcFrames();
    expect(f.map((x) => x.name)).toEqual(['A', 'B', 'C', 'D', 'E']);
    expect(f.map((x) => x.hit)).toEqual([0, 4, 6, 4, 6]);
    expect(f.map((x) => x.usable)).toEqual([null, null, null, null, 4]);
    expect(f.map((x) => x.computed)).toEqual([6, 3, 2, 3, 3]);
    expect(f.map((x) => x.before)).toEqual([0, 6, 9, 11, 12]);
    expect(f.map((x) => x.size)).toEqual([6, 9, 11, 12, 12]);
    expect(f.map((x) => x.locked)).toEqual([[], [], [], ['b1 b2 b3'], []]);
    expect(f.map((x) => x.split)).toEqual([null, 'a1 a2', null, null, null]);
    expect(f.map((x) => x.evicted)).toEqual([[], [], [], ['c1 c2'], []]);
    expect(f.every((x) => x.size <= PC_CAPACITY)).toBe(true);
    expect(PC_REQUESTS.E.length - usablePrefix(f[4].hit, PC_INTERVAL)).toBe(f[4].computed);
  });
  it('nodes of each frame in preorder: status, reference count, last use, row, depth and column', () => {
    const f = pcFrames();
    expect(row(f[0])).toEqual([['S1 S2 S3 S4 a1 a2', 'new', 1, 1, 0, 0, 0]]);
    expect(row(f[1])).toEqual([
      ['S1 S2 S3 S4', 'hit', 1, 2, 0, 0, 0],
      ['a1 a2', 'old', 0, 1, 0, 1, 4],
      ['b1 b2 b3', 'new', 1, 2, 1, 1, 4],
    ]);
    expect(row(f[2])).toEqual([
      ['S1 S2 S3 S4', 'hit', 2, 3, 0, 0, 0],
      ['a1 a2', 'hit', 1, 3, 0, 1, 4],
      ['c1 c2', 'new', 1, 3, 0, 2, 6],
      ['b1 b2 b3', 'old', 1, 2, 1, 1, 4],
    ]);
    expect(row(f[3])).toEqual([
      ['S1 S2 S3 S4', 'hit', 2, 4, 0, 0, 0],
      ['a1 a2', 'old', 0, 3, 0, 1, 4],
      ['c1 c2', 'evicted', 0, 3, 0, 2, 6],
      ['b1 b2 b3', 'old', 1, 2, 1, 1, 4],
      ['d1 d2 d3', 'new', 1, 4, 2, 1, 4],
    ]);
    expect(row(f[4])).toEqual([
      ['S1 S2 S3 S4', 'hit', 2, 4, 0, 0, 0],
      ['a1 a2', 'stale', 0, 3, 0, 1, 4],
      ['b1 b2 b3', 'old', 1, 2, 1, 1, 4],
      ['d1 d2 d3', 'old', 1, 4, 2, 1, 4],
    ]);
    expect(f[3].nodes.map((n) => n.parent)).toEqual([null, 'S1 S2 S3 S4', 'a1 a2', 'S1 S2 S3 S4', 'S1 S2 S3 S4']);
  });
  it('the locked leaf b1 b2 b3 is older than the evicted one: eviction skips leaves in use', () => {
    const d = pcFrames()[3].nodes;
    const b = d.find((n) => n.label === 'b1 b2 b3')!;
    const c = d.find((n) => n.label === 'c1 c2')!;
    expect(b.last).toBeLessThan(c.last);
    expect([b.ref, c.ref]).toEqual([1, 0]);
  });
  it('labels under the nodes: last use, and the reference count when it is not 0', () => {
    expect(pcFrames()[3].nodes.map(pcMeta)).toEqual(['t4 ×2', 't3', 't3', 't2 ×1', 't4 ×1']);
  });
  it('the geometry fits: every node, its label and the root are inside the board', () => {
    for (const f of pcFrames())
      for (const n of f.nodes) {
        expect(pcX(n)).toBeGreaterThan(PC.ROOT_X);
        expect(pcX(n) + n.tokens.length * PC.CW).toBeLessThanOrEqual(PC.W - 4);
        expect(pcY(n.row) - PC.CH / 2).toBeGreaterThanOrEqual(PC.Y0 - PC.CH / 2);
        expect(pcY(n.row) + PC.CH / 2 + PC.META).toBeLessThanOrEqual(PC.H - 2);
      }
    expect(pcY(0) - PC.CH / 2 - 7).toBeGreaterThan(0);
  });
});

describe('RadixFigure', () => {
  const html = [0, 1, 2, 3, 4].map((step) => renderToStaticMarkup(<RadixFigure step={step} />));
  it('five steps with titles', () => {
    expect(RADIX_STEP_DEFS).toHaveLength(5);
    expect(RADIX_STEP_DEFS.map((s) => s.title.slice(0, 1))).toEqual(['①', '②', '③', '④', '⑤']);
  });
  it('step 1: one new node of six tokens, locked by A', () => {
    expect(count(html[0], /class="rdx__node rdx__node--new"/g)).toBe(1);
    expect(count(html[0], /class="rdx__tok"/g)).toBe(6);
    expect([v(html[0], 'hit'), v(html[0], 'computed'), v(html[0], 'size')]).toEqual(['0', '6', '6']);
    expect(count(html[0], /data-hl="lock"/g)).toBe(1);
  });
  it('step 2: the split half is linked to the code, the shared prefix is a hit', () => {
    expect(count(html[1], /data-hl="split"/g)).toBe(2);
    expect(v(html[1], 'split')).toBe('a1 a2');
    expect(html[1]).toContain('class="rdx__node rdx__node--hit" data-hl="match"');
    expect([v(html[1], 'hit'), v(html[1], 'computed'), v(html[1], 'size')]).toEqual(['4', '3', '9']);
    expect(v(html[1], 'hit-toks')).toBe('S1 S2 S3 S4');
  });
  it('step 3: two hit nodes and the match row, four locked nodes', () => {
    expect(count(html[2], /rdx__node--hit" data-hl="match"/g)).toBe(2);
    expect(count(html[2], /data-hl="match"/g)).toBe(3);
    expect(count(html[2], /data-hl="lock"/g)).toBe(4);
    expect(v(html[2], 'hit-toks')).toBe('S1 S2 S3 S4 a1 a2');
  });
  it('step 4: the evicted leaf and its row under evict, the locked older leaf under lock', () => {
    expect(count(html[3], /data-hl="evict"/g)).toBe(2);
    expect(html[3]).toContain('class="rdx__node rdx__node--evicted" data-hl="evict"');
    expect(v(html[3], 'evicted')).toBe('c1 c2');
    expect(v(html[3], 'size')).toBe('12');
    expect(html[3]).toContain('11 + 3 &gt; 12：删掉 ');
    expect(html[3]).toContain('，更旧的 b1 b2 b3 锁着');
    expect(count(html[3], /data-hl="lock"/g)).toBe(3);
    expect(html[3]).toContain('>t2 ×1<');
  });
  it('step 5: the stale node, the checkpoint marker and the row under ckpt', () => {
    expect(count(html[4], /data-hl="ckpt"/g)).toBe(3);
    expect(html[4]).toContain('class="rdx__node rdx__node--stale" data-hl="ckpt"');
    expect([v(html[4], 'hit'), v(html[4], 'usable'), v(html[4], 'computed')]).toEqual(['6', '4', '3']);
    expect(count(html[4], /class="rdx__ckpt"/g)).toBe(1);
  });
  it('edges: one from the root, one per child; the board has the right size', () => {
    expect(html.map((h) => count(h, /class="rdx__edge( rdx__edge--gone)?"/g))).toEqual([1, 3, 4, 5, 4]);
    for (const h of html) expect(h).toContain(`viewBox="0 0 ${PC.W} ${PC.H}"`);
  });
  it('every step has its own data-hl keys and no step links a key it does not draw', () => {
    const keys = html.map((h) => [...new Set([...h.matchAll(/data-hl="([^"]+)"/g)].map((m) => m[1]))].sort());
    expect(keys).toEqual([['lock'], ['lock', 'match', 'split'], ['lock', 'match'], ['evict', 'lock', 'match'], ['ckpt', 'lock', 'match']]);
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/prefix-caching.test.tsx`
Expected：`Test Files  1 failed (1)`，`Error: Cannot find module '../../src/components/viz/RadixCacheStepper'`（或 `../../src/lib/prefix-caching`）。

- [ ] **Step 3: radix tree 和 5 帧**

新建 `src/lib/prefix-caching.ts`：

```ts
/**
 * prefix-caching「图示」：SGLang 式的 radix tree，容量 12 个 token 的 KV，5 个请求一步一步来（示意）。
 * 每条边上是一段 token，节点存这段 token 的 KV；新请求从根往下找最长的公共前缀，命中的部分不用再算，没命中的部分插成新的叶子，
 * 插在一条边中间时把这条边切成两段。显存不够时删最久没用过的叶子，引用计数大于 0（正在被请求用着）的节点不删。
 * 和 solutions/inference/prefix_caching.py 的 RadixCache 是同一个算法：同一串请求得到同样的树、命中长度和被删的节点。
 * 第 5 步换成混合模型：SSM 层的状态只在每 4 个 token 存一份，命中的前缀只能用到最近的那一份。
 */

export class PcNode {
  children = new Map<string, PcNode>();
  ref = 0;
  last = 0;
  constructor(
    public tokens: string[],
    public parent: PcNode | null,
  ) {}
}

const commonLen = (a: readonly string[], b: readonly string[]): number => {
  let n = 0;
  while (n < a.length && n < b.length && a[n] === b[n]) n++;
  return n;
};

export class RadixCache {
  root = new PcNode([], null);
  size = 0;
  clock = 0;
  /** 被删掉的叶子（图里画成虚线框），记着删掉时挂在谁下面 */
  evicted: PcNode[] = [];
  /** 画图用：上一次 request 新挂的叶子、上一次 split 切出来的下半段（Python 一侧没有这两个字段） */
  lastLeaf: PcNode | null = null;
  lastSplit: PcNode | null = null;
  constructor(public capacity: number) {}

  match(tokens: readonly string[]): { hit: number; path: PcNode[] } {
    let node = this.root;
    let n = 0;
    const path: PcNode[] = [];
    while (n < tokens.length && node.children.has(tokens[n])) {
      const child = node.children.get(tokens[n])!;
      const k = commonLen(child.tokens, tokens.slice(n));
      path.push(child);
      n += k;
      if (k < child.tokens.length) break;
      node = child;
    }
    return { hit: n, path };
  }

  split(node: PcNode, k: number): PcNode {
    const parent = node.parent!;
    const top = new PcNode(node.tokens.slice(0, k), parent);
    top.ref = node.ref;
    top.last = node.last;
    parent.children.set(top.tokens[0], top);
    node.tokens = node.tokens.slice(k);
    node.parent = top;
    top.children.set(node.tokens[0], node);
    this.lastSplit = node;
    return top;
  }

  /** 新请求：返回命中的 token 数；命中的路径和新叶子都锁住（请求结束时 release） */
  request(tokens: readonly string[]): number {
    this.clock += 1;
    this.lastLeaf = null;
    this.lastSplit = null;
    const { hit, path } = this.match(tokens);
    if (path.length > 0) {
      const k = hit - path.slice(0, -1).reduce((s, x) => s + x.tokens.length, 0);
      if (k < path[path.length - 1].tokens.length) path[path.length - 1] = this.split(path[path.length - 1], k);
    }
    for (const x of path) {
      x.ref += 1;
      x.last = this.clock;
    }
    const rest = tokens.slice(hit);
    if (rest.length > 0) {
      this.evict(rest.length);
      const parent = path.length > 0 ? path[path.length - 1] : this.root;
      const leaf = new PcNode([...rest], parent);
      leaf.ref = 1;
      leaf.last = this.clock;
      parent.children.set(rest[0], leaf);
      this.size += rest.length;
      this.lastLeaf = leaf;
    }
    return hit;
  }

  release(tokens: readonly string[]): void {
    for (const x of this.match(tokens).path) x.ref -= 1;
  }

  evict(need: number): void {
    while (this.size + need > this.capacity) {
      const leaves = this.nodes().filter((x) => x.children.size === 0 && x.ref === 0);
      if (leaves.length === 0) throw new Error('every leaf is in use');
      const leaf = leaves.reduce((m, x) => (x.last < m.last ? x : m));
      leaf.parent!.children.delete(leaf.tokens[0]);
      this.size -= leaf.tokens.length;
      this.evicted.push(leaf);
    }
  }

  /** 按层（广度优先）列出所有节点，和 Python 的 nodes() 顺序一样 */
  nodes(): PcNode[] {
    const out: PcNode[] = [];
    const todo = [...this.root.children.values()];
    while (todo.length > 0) {
      const x = todo.shift()!;
      out.push(x);
      todo.push(...x.children.values());
    }
    return out;
  }
}

export const usablePrefix = (hit: number, interval: number): number => Math.floor(hit / interval) * interval;

/** 图里的 token：系统提示 S1–S4，后面是各个请求自己的 token */
const SYS = ['S1', 'S2', 'S3', 'S4'];
export const PC_CAPACITY = 12;
/** 第 5 步：SSM 层的状态每隔几个 token 存一份 */
export const PC_INTERVAL = 4;
export const PC_REQUESTS = {
  A: [...SYS, 'a1', 'a2'],
  B: [...SYS, 'b1', 'b2', 'b3'],
  C: [...SYS, 'a1', 'a2', 'c1', 'c2'],
  D: [...SYS, 'd1', 'd2', 'd3'],
  E: [...SYS, 'a1', 'a2', 'e1'],
} as const;
export type PcName = keyof typeof PC_REQUESTS;

/** 一个节点在某一步的样子：hit 命中（直接复用），new 这一步新算的，old 没碰到的，evicted 这一步删掉的，stale 第 5 步 KV 在、状态没存的那一段 */
export type PcStatus = 'hit' | 'new' | 'old' | 'evicted' | 'stale';
export interface PcView {
  label: string;
  tokens: string[];
  status: PcStatus;
  ref: number;
  last: number;
  /** 第几行；从根往下第几个节点（depth）；从第几个 token 的位置开始（col） */
  row: number;
  depth: number;
  col: number;
  parent: string | null;
}
export interface PcFrame {
  name: PcName;
  hit: number;
  /** 混合模型能用的前缀（只有第 5 步） */
  usable: number | null;
  computed: number;
  /** 这个请求来之前、来之后缓存里的 token 数 */
  before: number;
  size: number;
  evicted: string[];
  /** 比删掉的叶子还旧、却因为引用计数大于 0 没删的叶子 */
  locked: string[];
  /** 第 2 步切开的那一条边的下半段 */
  split: string | null;
  nodes: PcView[];
}

const labelOf = (x: PcNode) => x.tokens.join(' ');

/** 先序遍历排版：第一个子节点接在父节点右边、同一行，其余的子节点各起一行；这一步删掉的叶子画在原来的位置 */
function layout(cache: RadixCache, gone: readonly PcNode[], status: (x: PcNode) => PcStatus): PcView[] {
  const out: PcView[] = [];
  let rows = 0;
  const kids = (x: PcNode) => [...x.children.values(), ...gone.filter((e) => e.parent === x)];
  const walk = (x: PcNode, row: number, depth: number, col: number, parent: string | null) => {
    out.push({ label: labelOf(x), tokens: [...x.tokens], status: status(x), ref: x.ref, last: x.last, row, depth, col, parent });
    kids(x).forEach((c, i) => walk(c, i === 0 ? row : ++rows, depth + 1, col + x.tokens.length, labelOf(x)));
  };
  kids(cache.root).forEach((c, i) => walk(c, i === 0 ? 0 : ++rows, 0, 0, null));
  return out;
}

let FRAMES: PcFrame[] | null = null;
/** 5 步：A、B、C、D 依次来，A、C 做完就 release（下一个请求来之前），B、D 一直在跑；第 5 步在混合模型上查 E，只查不插。读的是 request 之后、release 之前的树 */
export function pcFrames(): PcFrame[] {
  if (FRAMES) return FRAMES;
  const cache = new RadixCache(PC_CAPACITY);
  const frames: PcFrame[] = [];
  for (const name of ['A', 'B', 'C', 'D'] as const) {
    const tokens = PC_REQUESTS[name];
    const before = cache.size;
    const n = cache.evicted.length;
    const hit = cache.request(tokens);
    const path = new Set(cache.match(tokens).path);
    const gone = cache.evicted.slice(n);
    const oldest = Math.min(...gone.map((x) => x.last));
    const locked = gone.length === 0 ? [] : cache.nodes().filter((x) => x.children.size === 0 && x.ref > 0 && x.last < oldest);
    const status = (x: PcNode): PcStatus => (gone.includes(x) ? 'evicted' : x === cache.lastLeaf ? 'new' : path.has(x) ? 'hit' : 'old');
    frames.push({
      name,
      hit,
      usable: null,
      computed: tokens.length - hit,
      before,
      size: cache.size,
      evicted: gone.map(labelOf),
      locked: locked.map(labelOf),
      split: cache.lastSplit ? labelOf(cache.lastSplit) : null,
      nodes: layout(cache, gone, status),
    });
    if (name === 'A' || name === 'C') cache.release(tokens);
  }
  const tokens = PC_REQUESTS.E;
  const { hit, path } = cache.match(tokens);
  const usable = usablePrefix(hit, PC_INTERVAL);
  const reuse = new Set<PcNode>();
  const stale = new Set<PcNode>();
  let end = 0;
  for (const x of path) {
    end += x.tokens.length;
    (end <= usable ? reuse : stale).add(x);
  }
  frames.push({
    name: 'E',
    hit,
    usable,
    computed: tokens.length - usable,
    before: cache.size,
    size: cache.size,
    evicted: [],
    locked: [],
    split: null,
    nodes: layout(cache, [], (x) => (reuse.has(x) ? 'hit' : stale.has(x) ? 'stale' : 'old')),
  });
  FRAMES = frames;
  return frames;
}

/** 几何（viewBox 208 × 106）：根是左边的一个点，每个 token 一格（宽 20、高 14），父子节点隔 12；Y0 是第一行的中线，META 是格子下沿到小字基线的距离 */
export const PC = {
  W: 208,
  H: 106,
  ROOT_X: 7,
  X0: 16,
  CW: 20,
  CH: 14,
  GAP: 12,
  Y0: 22,
  ROW: 30,
  META: 9,
} as const;
export const pcX = (v: Pick<PcView, 'col' | 'depth'>): number => PC.X0 + v.col * PC.CW + v.depth * PC.GAP;
export const pcY = (row: number): number => PC.Y0 + row * PC.ROW;
/** 节点下面的一行小字：最后一次被用到的时间，引用计数大于 0 时加上 ×n */
export const pcMeta = (v: PcView): string => (v.ref > 0 ? `t${v.last} ×${v.ref}` : `t${v.last}`);
```

算法照 SGLang（2312.07104 §3）：每条边是一段 token，子节点按下一个 token 索引；匹配停在一条边中间时把边切成两段，上半段继承引用计数和最后使用时间（正在跑的请求还握着它）；只删引用计数为 0 的叶子，按最后使用时间从旧到新删，删到放得下为止。5 帧：A、B、C、D 依次 `request`，A、C 在下一个请求来之前 `release`，B、D 一直在跑；帧里是 `request` 之后、`release` 之前的树。第 ⑤ 帧只 `match` 不插入，命中长度按每 4 个 token 一份状态截断（`usablePrefix`）。`lastLeaf`、`lastSplit` 只用来给图里的节点定颜色，Task 4 的 Python 一侧没有。

- [ ] **Step 4: 组件**

新建 `src/components/viz/RadixCacheStepper.tsx`：

```tsx
import { PC, PC_CAPACITY, PC_INTERVAL, PC_REQUESTS, pcFrames, pcMeta, pcX, pcY, type PcFrame, type PcView } from '../../lib/prefix-caching';
import { Board } from './primitives/Board';
import { Stepper, type StepDef } from './Stepper';

/** 5 步的标题和说明：radix tree 的插入、切边、最长前缀命中和删叶子照 SGLang（2312.07104 §3），第 ⑤ 步的混合模型照 Marconi（2411.19379）的问题设定 */
export const RADIX_STEP_DEFS: StepDef[] = [
  {
    title: '① 第一个请求：树是空的，6 个 token 全部新算',
    caption:
      '每个格子是一个 token，一个节点存一段 token 的 KV，左边的点是根。A 是 4 个 token 的系统提示 S1–S4 加上自己的 a1、a2，树是空的，6 个 token 都要算，算完挂在根下面。A 还在跑，引用计数是 1（节点下面的 ×1），引用计数大于 0 的节点不能删；A 做完减回 0，KV 留在树里给后来的请求用。',
  },
  {
    title: '② 匹配停在一条边的中间：把它切成两段',
    caption:
      'B 也以 S1–S4 开头，后面是 b1 b2 b3。从根往下比，A 的节点只有前 4 个 token 相同，匹配停在节点中间：把它切成 S1–S4 和 a1 a2 两个节点，前 4 个 token 的 KV 直接复用，只算 b1 b2 b3，挂成 S1–S4 下面的新叶子。切开不复制 KV，只是把一段 token 分给两个节点。',
  },
  {
    title: '③ 从根往下找最长的公共前缀',
    caption:
      'C 是 S1–S4 a1 a2 c1 c2：从根往下，每一层按下一个 token 找子节点，沿 S1–S4、a1 a2 走到底，命中 6 个，只算 c1 c2。路上的节点引用计数加 1、最后一次用到的时间改成 t3。B 和 C 同时在跑，共用 S1–S4 这一份 KV。',
  },
  {
    title: '④ 显存不够：删最久没用过的叶子，锁着的不删',
    caption:
      'D 要新算 d1 d2 d3，缓存里已有 11 个 token，加起来超过容量 12。只删叶子：删了中间的节点，它下面的节点就接不上根了。没锁的叶子里 c1 c2 最久没用（t3），删掉；b1 b2 b3 是 t2，比它还旧，可 B 还在跑，引用计数是 1，不能删。删掉 c1 c2 以后 a1 a2 成了叶子，下次不够时轮到它。',
  },
  {
    title: '⑤ 混合模型：命中截到最近一份状态',
    caption:
      '换成 attention 层和 SSM 层混合的模型。KV 每个 token 一份，从哪个位置都能接着用；SSM 层只有一个往前滚的状态，从第 n 个 token 接着算，就得有第 n 个 token 处的状态，而状态很大，不能每个 token 都存（这里每 4 个 token 存一份）。E 是 S1–S4 a1 a2 e1，KV 命中 6 个，第 6 个 token 处没有状态，只能从第 4 个接着算：a1 a2 白命中，连同 e1 重算 3 个。',
  },
];

const NAMES = ['A', 'B', 'C', 'D', 'E'] as const;

/** 节点的入边：根到第一层是从根点出发，其余从父节点的右端出发；不在同一行时先横、再竖、再横 */
function edgePath(v: PcView, parent: PcView | undefined): string {
  const x = pcX(v);
  const y = pcY(v.row);
  const px = parent ? pcX(parent) + parent.tokens.length * PC.CW : PC.ROOT_X;
  const py = parent ? pcY(parent.row) : pcY(0);
  if (py === y) return `M${px},${y} H${x}`;
  const mx = parent ? px + PC.GAP / 2 : PC.ROOT_X;
  return `M${px},${py} H${mx} V${y} H${x}`;
}

/** 每个状态的节点各链到代码的哪一行：命中的链 match，第 ② 步切出来的下半段链 split，删掉的链 evict，第 ⑤ 步状态没存的链 ckpt */
function keyOf(f: PcFrame, v: PcView): string | undefined {
  if (v.status === 'hit') return 'match';
  if (v.status === 'evicted') return 'evict';
  if (v.status === 'stale') return 'ckpt';
  if (f.split === v.label) return 'split';
  return undefined;
}

function Node({ f, v }: { f: PcFrame; v: PcView }) {
  const x = pcX(v);
  const y = pcY(v.row) - PC.CH / 2;
  const meta = v.status === 'evicted' ? `${pcMeta(v)} 删掉` : pcMeta(v);
  return (
    <>
      <g className={`rdx__node rdx__node--${v.status}`} data-hl={keyOf(f, v)}>
        {v.tokens.map((t, i) => (
          <g key={t}>
            <rect className="rdx__tok" x={x + i * PC.CW} y={y} width={PC.CW} height={PC.CH} rx={2} />
            <text className="rdx__lbl" x={x + i * PC.CW + PC.CW / 2} y={y + PC.CH / 2 + 3} textAnchor="middle">
              {t}
            </text>
          </g>
        ))}
      </g>
      <text className="rdx__meta" x={x + 1} y={y + PC.CH + PC.META} data-hl={v.ref > 0 ? 'lock' : undefined}>
        {meta}
      </text>
    </>
  );
}

function Readouts({ f }: { f: PcFrame }) {
  const toks = PC_REQUESTS[f.name];
  const hitToks = toks.slice(0, f.hit).join(' ');
  const rest = toks.slice(f.hit).join(' ');
  return (
    <>
      <p className="rdx__row">
        {`请求 ${f.name}：`}
        {f.hit > 0 && <b data-v="hit-toks">{hitToks}</b>}
        {f.hit > 0 && rest ? ` ${rest}` : rest}
      </p>
      {f.usable === null ? (
        <p className="rdx__row" data-hl={f.hit > 0 ? 'match' : undefined}>
          {'命中 '}
          <b data-v="hit">{String(f.hit)}</b>
          {' 个 token，新算 '}
          <b data-v="computed">{String(f.computed)}</b>
          {' 个，缓存里 '}
          <b data-v="size">{String(f.size)}</b>
          {` / ${PC_CAPACITY} 个`}
        </p>
      ) : (
        <p className="rdx__row" data-hl="ckpt">
          {'KV 命中 '}
          <b data-v="hit">{String(f.hit)}</b>
          {` 个，状态每 ${PC_INTERVAL} 个 token 存一份：能用 `}
          <b data-v="usable">{String(f.usable)}</b>
          {' 个，重算 '}
          <b data-v="computed">{String(f.computed)}</b>
          {' 个'}
        </p>
      )}
      {f.split && (
        <p className="rdx__row" data-hl="split">
          {`切开一个节点：${hitToks} 留在上面，`}
          <b data-v="split">{f.split}</b>
          {' 挂到下面'}
        </p>
      )}
      {f.evicted.length > 0 && (
        <p className="rdx__row" data-hl="evict">
          {`${f.before} + ${f.computed} > ${PC_CAPACITY}：删掉 `}
          <b data-v="evicted">{f.evicted.join('、')}</b>
          {f.locked.length > 0 && `，更旧的 ${f.locked.join('、')} 锁着`}
        </p>
      )}
    </>
  );
}

/** 第 step 步：上面是 radix tree，下面是读数 */
export function RadixFigure({ step }: { step: number }) {
  const f = pcFrames()[step];
  const byLabel = new Map(f.nodes.map((n) => [n.label, n]));
  const ckpt = f.usable !== null ? f.nodes.find((n) => n.col + n.tokens.length === f.usable) : undefined;
  return (
    <div className="rdx" data-step={step}>
      <Board width={PC.W} height={PC.H} label={`Prefix caching 第 ${step + 1} 步：${RADIX_STEP_DEFS[step].title}`}>
        <g className="rdx__edges">
          {f.nodes.map((n) => (
            <path
              key={n.label}
              className={n.status === 'evicted' ? 'rdx__edge rdx__edge--gone' : 'rdx__edge'}
              d={edgePath(n, n.parent === null ? undefined : byLabel.get(n.parent))}
            />
          ))}
        </g>
        <circle className="rdx__root" cx={PC.ROOT_X} cy={pcY(0)} r={2.5} />
        <text className="rdx__meta" x={PC.ROOT_X} y={pcY(0) - 6} textAnchor="middle">
          根
        </text>
        {f.nodes.map((n) => (
          <Node key={n.label} f={f} v={n} />
        ))}
        {ckpt && (
          <g className="rdx__ckpt" data-hl="ckpt">
            <polygon
              points={`${pcX(ckpt) + ckpt.tokens.length * PC.CW},${pcY(0) - PC.CH / 2 - 4} ${pcX(ckpt) + ckpt.tokens.length * PC.CW + 4},${pcY(0) - PC.CH / 2} ${pcX(ckpt) + ckpt.tokens.length * PC.CW},${pcY(0) - PC.CH / 2 + 4} ${pcX(ckpt) + ckpt.tokens.length * PC.CW - 4},${pcY(0) - PC.CH / 2}`}
            />
            <text x={pcX(ckpt) + ckpt.tokens.length * PC.CW + 7} y={pcY(0) - PC.CH / 2 - 3}>
              {`第 ${f.usable} 个 token 处存了状态`}
            </text>
          </g>
        )}
      </Board>
      <div className="rdx__read mono">
        <Readouts f={f} />
      </div>
      <p className="rdx__note">
        {`示意：容量取 ${PC_CAPACITY} 个 token，一格一个 token。节点下面的 t 是最后一次用到的时间，×n 是引用计数（没写就是 0）。实心的格子是这一步命中、直接复用的，只有主色描边、没有填色的是新算的，灰的是这一步没用到的，虚线框是删掉的叶子，第 ⑤ 步换色的是 KV 在、状态没存的部分。`}
      </p>
    </div>
  );
}

/** prefix-caching 页「图示」的分步动画：A、B、C、D 四个请求依次进 radix tree（插入、切边、最长前缀命中、删最久没用过的叶子），第 ⑤ 步换成混合模型 */
export default function RadixCacheStepper() {
  return (
    <Stepper
      label={`Prefix caching 的 radix tree：容量 ${PC_CAPACITY} 个 token，请求 ${NAMES.slice(0, 4).join('、')} 共用 4 个 token 的系统提示，依次插入、切开一条边、命中最长前缀、删最久没用过的叶子；最后在混合模型上查请求 E，命中截到最近一份状态`}
      steps={RADIX_STEP_DEFS}
    >
      {(step) => <RadixFigure step={step} />}
    </Stepper>
  );
}
```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/prefix-caching.test.tsx`
Expected：`Tests  17 passed (17)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- RadixCacheStepper（prefix-caching 的「图示」：5 个请求依次进 radix tree，命中、切边、删叶子，最后一步是混合模型） ---------- */
.rdx .viz-svg { max-width: 520px; margin-inline: auto; }
.rdx__edge { fill: none; stroke: var(--viz-muted); stroke-width: 1; }
.rdx__edge--gone { stroke-dasharray: 2 2; }
.rdx__root { fill: var(--text-2); }
.rdx__tok { stroke-width: 1; }
/* 格子里的字不接指针，指针落在格子上 */
.viz-svg .rdx__lbl { font-size: 8px; fill: var(--text); pointer-events: none; }
.viz-svg .rdx__meta { font-size: 7px; fill: var(--text-2); }
.viz-svg .rdx__meta[data-hl-on] { fill: var(--accent); font-weight: 700; }
/* 命中：实心；新算：主色描边；没用到：灰；删掉：虚线框；第 ⑤ 步 KV 在、状态没存：警示色 */
.rdx__node--hit .rdx__tok { fill: var(--accent); stroke: var(--accent); }
.viz-svg .rdx__node--hit .rdx__lbl { fill: var(--on-accent); font-weight: 700; }
.rdx__node--new .rdx__tok { fill: var(--surface); stroke: var(--accent); stroke-width: 1.5; }
.rdx__node--old .rdx__tok { fill: var(--surface-2); stroke: var(--viz-muted); }
.rdx__node--evicted .rdx__tok { fill: var(--surface); stroke: var(--viz-muted); stroke-dasharray: 2 1.5; }
.viz-svg .rdx__node--evicted .rdx__lbl { fill: var(--text-2); text-decoration: line-through; }
.rdx__node--stale .rdx__tok { fill: var(--warn-bg); stroke: var(--warn-text); }
.rdx__ckpt polygon { fill: var(--warn-text); stroke: var(--surface); stroke-width: 1; }
.viz-svg .rdx__ckpt text { font-size: 7px; fill: var(--warn-text); }
.rdx__read { margin: 8px 0 0; font-size: 0.78rem; line-height: 1.7; }
.rdx__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.rdx__read b { color: var(--accent); }
.rdx__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
.rdx__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

图里没有细线要指：节点是 20 × 14 的格子，存了状态的位置是一个菱形，都有填充色，指针落得上去，不用透明命中线；格子里的字设成 `pointer-events: none`，不然 Playwright 指格子的中心时会说被字挡住。命中的格子是主色实心、白字（`--on-accent`，和 flash-attention 的 `fax__cell--tile` 同一组颜色），状态没存的格子用警示色的底和边（`--warn-bg`、`--warn-text`，和 paged-attention 的浪费槽同一组）；节点下面引用计数大于 0 的小字高亮时换成主色加粗（D48 里 `sts__mc` 的做法）。本计划不加新的文字和背景组合，`tests/unit/contrast.test.ts` 不用改。SVG 里的文字在 Task 4 的 E2E 里用 `getComputedTextLength()` 量（D43）。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/prefix-caching.test.tsx`，看到失败后恢复（先 `cp src/lib/prefix-caching.ts .superpowers/sdd/8b-logs/prefix-caching.ts.bak`、`cp src/components/viz/RadixCacheStepper.tsx .superpowers/sdd/8b-logs/RadixCacheStepper.tsx.bak`，看完 `cp` 回来，再 `cmp` 确认一样）：
1. 引用计数大于 0 的叶子也删：`x.children.size === 0 && x.ref === 0` 改成 `x.children.size === 0`：`5 failed`。
2. 删最近用过的叶子：`(x.last < m.last ? x : m)` 改成 `(x.last > m.last ? x : m)`：`1 failed`。
3. 切开时上半段不继承引用计数：`top.ref = node.ref;` 改成 `top.ref = 0;`：`1 failed`。
4. 匹配停在一条边中间以后还往下走：删掉 `      if (k < child.tokens.length) break;` 这一行：`1 failed`。
5. 命中时不更新最后使用时间：删掉 `      x.last = this.clock;` 这一行：`2 failed`。
6. 混合模型的命中四舍五入到最近的一份状态：`Math.floor(hit / interval)` 改成 `Math.round(hit / interval)`：`4 failed`。
7. （组件）第 ② 步切出来的下半段不链到代码：删掉 `  if (f.split === v.label) return 'split';` 这一行：`1 failed`。
8. （组件）每个节点下面的小字都链 `lock`：`data-hl={v.ref > 0 ? 'lock' : undefined}` 改成 `data-hl="lock"`：`1 failed`。

第 1 到 4 条和第 6 条在 Task 4 的 Python 一侧有对应的错误，那边的测试也抓得住（两边是同一棵树、同一串请求）。

- [ ] **Step 8: README**

`README.md`，图组件清单，在 `MlpBackpropStepper` 那一条前面（Task 1 加的 `BatchTimelinePanel` 那一条后面）：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `RadixCacheStepper`（prefix-caching，`client:visible`）：Stepper，SGLang 式的 radix tree，容量 12 个 token（示意），请求 A、B、C、D 都以 4 个 token 的系统提示 S1–S4 开头，A、C 做完就放掉，B、D 一直在跑：A 全部新算（6 个）；B 命中 4 个，A 的节点从中间切成 S1–S4 和 a1 a2，只算 b1 b2 b3；C 沿 S1–S4、a1 a2 命中 6 个，只算 c1 c2，缓存 11 个；D 要新算 3 个，11 + 3 超过 12，删掉最久没用过的叶子 c1 c2（t3），更旧的 b1 b2 b3（t2）因为 B 还在跑、引用计数是 1，留下；第 ⑤ 步换成混合模型，E = S1–S4 a1 a2 e1 的 KV 命中 6 个，状态每 4 个 token 存一份，只能用 4 个，重算 3 个。主色实心是命中，只有主色描边的是新算，灰的没用到，虚线框是删掉的叶子，警示色是 KV 在、状态没存；节点下面是最后一次用到的时间 t 和引用计数 ×n。数据和几何在 `src/lib/prefix-caching.ts`，和 `solutions/inference/prefix_caching.py` 的 `RadixCache` 是同一个算法、命中和删掉的节点一样。联动 key：`match`（命中的节点和命中那一行）、`split`（切出来的下半段和切开那一行）、`lock`（引用计数大于 0 的节点下面的小字）、`evict`（删掉的叶子和删掉那一行）、`ckpt`（状态没存的节点、存了状态的位置和第 ⑤ 步的读数）。读数是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `rdx__` 一节。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  89 passed (89)`、`Tests  669 passed (669)`；pytest `459 passed`；`66 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`857 passed`、`11 skipped`（这个任务只加单元测试）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/prefix-caching.ts src/components/viz/RadixCacheStepper.tsx tests/unit/prefix-caching.test.tsx src/styles/viz.css README.md
git commit -m "feat: RadixCacheStepper for prefix-caching (a radix tree of 12 token slots and five requests sharing a four-token system prompt: a cold insert, a hit that splits an edge, the longest-prefix hit, eviction of the least recently used unlocked leaf while an older locked leaf stays, and on a hybrid model a hit cut back to the last stored state)"
```

---

### Task 4: prefix-caching 知识点（radix tree 的纯 Python 解法 + 页面 + E2E），inference 模块的第五页；登记 `LRU`；从 paged-attention、parallel-thinking、hybrid-architectures 指过来

**推荐模型：** standard（内容照抄；已有的页只加一句和 `related`）

**Files:**
- Create: `solutions/inference/prefix_caching.py`、`solutions/inference/test_prefix_caching.py`、`tests/e2e/prefix-caching.spec.ts`、`src/content/topics/inference/prefix-caching.mdx`
- Modify: `src/data/glossary.ts`（`LRU`）、`src/content/topics/inference/paged-attention.mdx`（一句和 `related`，8a 的页）、`src/content/topics/reasoning/parallel-thinking.mdx`（一句和 `related`）、`src/content/topics/architectures/hybrid-architectures.mdx`（一句，`related` 不变）、`tests/e2e/paged-attention.spec.ts`（8a 的 spec：指过来的页多了一个）、`README.md`（联动 key、现有的解法）

**Interfaces:**
- Consumes：Task 3 的 `RadixCacheStepper`（`client:visible`）和它的联动 key `match`、`split`、`lock`、`evict`、`ckpt`；`AnnotatedCode`、`Callout`。
- Produces：
  - `Node(tokens, parent)`（`tokens`、`parent`、`children`、`ref`、`last`）、`common_len(a, b)`、`RadixCache(capacity)`（`match(tokens)` → `(命中的 token 数, 经过的节点)`、`split(node, k)` → 上半段、`request(tokens)` → 命中的 token 数、`release(tokens)`、`evict(need)`（没有可删的叶子时抛 `MemoryError`）、`nodes()`）、`usable_prefix(hit, interval)`。纯 Python，不 import 别的解法。
  - 页面 `inference/prefix-caching`（标题「Prefix caching：radix tree、前缀命中与驱逐」），题目 id：`prefix-cache-why`（概念）、`prefix-cache-compare`（对比）、`prefix-cache-hash`（概念）、`prefix-cache-calc`（计算）、`prefix-cache-code`（手撕）。`related: [paged-attention, parallel-thinking]`（Task 6 加 kv-tiered-cache）。
  - 缩写表的 `LRU`（`topic: 'prefix-caching'`）。
  - `@hl` 行：`match`（`match` 里比一条边的一行）、`split`（`split` 里截短原节点的一行）、`lock`（`request` 里引用计数加 1 的一行）、`evict`（`evict` 里挑最久没用过的叶子的一行）、`ckpt`（`usable_prefix` 的 return）。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/inference/test_prefix_caching.py`：

```python
import pytest

from prefix_caching import RadixCache, usable_prefix

SYS = ["S1", "S2", "S3", "S4"]
A = SYS + ["a1", "a2"]
B = SYS + ["b1", "b2", "b3"]
C = SYS + ["a1", "a2", "c1", "c2"]
D = SYS + ["d1", "d2", "d3"]
E = SYS + ["a1", "a2", "e1"]


def tree(cache):
    return [(" ".join(x.tokens), x.ref, x.last) for x in cache.nodes()]


def test_split_in_the_middle_of_an_edge():
    c = RadixCache(12)
    assert c.request(list("xyzw")) == 0
    c.release(list("xyzw"))
    assert c.request(list("xyq")) == 2
    assert [(" ".join(x.tokens), x.ref) for x in c.nodes()] == [("x y", 1), ("z w", 0), ("q", 1)]
    assert c.size == 5
    assert c.match(list("xyzwu"))[0] == 4
    assert c.match(list("xq"))[0] == 1


def test_split_keeps_the_count_of_a_running_request():
    c = RadixCache(12)
    c.request(list("xyzw"))
    c.request(list("xyq"))
    assert [x.ref for x in c.nodes()] == [2, 1, 1]
    c.release(list("xyzw"))
    c.release(list("xyq"))
    assert [x.ref for x in c.nodes()] == [0, 0, 0]


def test_evicts_the_least_recently_used_unlocked_leaf():
    c = RadixCache(4)
    c.request(list("ab"))
    c.request(list("cd"))
    c.release(list("ab"))
    c.release(list("cd"))
    c.request(list("cd"))
    c.release(list("cd"))
    c.request(list("ef"))
    assert [" ".join(x.tokens) for x in c.nodes()] == ["c d", "e f"]
    with pytest.raises(MemoryError):
        c.request(list("ghi"))


def test_usable_prefix_on_a_hybrid_model():
    assert [usable_prefix(h, 4) for h in [0, 3, 4, 6, 7, 8, 9]] == [0, 0, 4, 4, 4, 8, 8]


def test_the_requests_on_the_page():
    c = RadixCache(12)
    hits, sizes = [], []
    for name, toks in [("A", A), ("B", B), ("C", C), ("D", D)]:
        hits.append(c.request(toks))
        sizes.append(c.size)
        if name == "B":
            assert tree(c) == [("S1 S2 S3 S4", 1, 2), ("a1 a2", 0, 1), ("b1 b2 b3", 1, 2)]
        if name == "C":
            assert tree(c) == [("S1 S2 S3 S4", 2, 3), ("a1 a2", 1, 3), ("b1 b2 b3", 1, 2), ("c1 c2", 1, 3)]
        if name in ("A", "C"):
            c.release(toks)
    assert hits == [0, 4, 6, 4]
    assert sizes == [6, 9, 11, 12]
    # D 删掉的是 c1 c2（t3）；b1 b2 b3 更旧（t2），但 B 还在跑
    assert tree(c) == [("S1 S2 S3 S4", 2, 4), ("a1 a2", 0, 3), ("b1 b2 b3", 1, 2), ("d1 d2 d3", 1, 4)]
    hit, path = c.match(E)
    assert hit == 6 and len(path) == 2
    assert usable_prefix(hit, 4) == 4
    assert len(E) - usable_prefix(hit, 4) == 3
```

请求和 Task 3 的 `PC_REQUESTS` 一样（A 到 E），容量 12、状态每 4 个 token 一份；`tree(c)` 按层列出每个节点的 token、引用计数和最后一次用到的时间，和 Task 3 的单元测试比的是同一组数。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/inference/test_prefix_caching.py`
Expected：`1 error`，收集时 `ModuleNotFoundError: No module named 'prefix_caching'`。

- [ ] **Step 3: 实现**

新建 `solutions/inference/prefix_caching.py`：

```python
"""SGLang 式的 prefix cache：一棵 radix tree，每条边上是一段 token，节点存这段 token 的 KV（这里只记长度）。
新请求从根往下找最长的公共前缀，命中的部分不用再算；没命中的部分算完插进树里，插在一条边的中间时把这条边切成两段。
显存不够时删最久没用过的叶子，正在被请求用着（引用计数大于 0）的节点不删。纯 Python。
prefix-caching 页的图走的是同一串请求，树、命中的长度和删掉的节点都和图里一样。"""


# @region:main
class Node:
    def __init__(self, tokens, parent):
        self.tokens = tokens
        self.parent = parent
        self.children = {}
        self.ref = 0
        self.last = 0


def common_len(a, b):
    n = 0
    while n < len(a) and n < len(b) and a[n] == b[n]:
        n += 1
    return n


class RadixCache:
    def __init__(self, capacity):
        self.root = Node([], None)
        self.capacity = capacity
        self.size = 0
        self.clock = 0

    def match(self, tokens):
        # @step:1 从根往下走：按下一个 token 找子节点，比到第一个不同的 token 为止
        node, n, path = self.root, 0, []
        while n < len(tokens) and tokens[n] in node.children:
            child = node.children[tokens[n]]
            k = common_len(child.tokens, tokens[n:])  # @hl:match
            path.append(child)
            n += k
            if k < len(child.tokens):
                break
            node = child
        return n, path

    def split(self, node, k):
        # @step:2 只命中一条边的前 k 个 token：切成两段，前一段是新的父节点，原来的节点挂在它下面
        top = Node(node.tokens[:k], node.parent)
        top.ref, top.last = node.ref, node.last
        node.parent.children[top.tokens[0]] = top
        node.tokens = node.tokens[k:]  # @hl:split
        node.parent = top
        top.children[node.tokens[0]] = node
        return top

    def request(self, tokens):
        # @step:3 新请求：命中的前缀锁住（引用计数加 1），时间戳更新为现在
        self.clock += 1
        hit, path = self.match(tokens)
        if path:
            k = hit - sum(len(x.tokens) for x in path[:-1])
            if k < len(path[-1].tokens):
                path[-1] = self.split(path[-1], k)
        for x in path:
            x.ref += 1  # @hl:lock
            x.last = self.clock
        # @step:4 剩下的 token 要新算：先腾出地方，再挂成一个新的叶子
        rest = tokens[hit:]
        if rest:
            self.evict(len(rest))
            parent = path[-1] if path else self.root
            leaf = Node(rest, parent)
            leaf.ref, leaf.last = 1, self.clock
            parent.children[rest[0]] = leaf
            self.size += len(rest)
        return hit

    def release(self, tokens):
        # 请求结束：路径上的引用计数减 1，KV 留在树里给以后的请求用
        for x in self.match(tokens)[1]:
            x.ref -= 1

    def evict(self, need):
        # @step:5 删最久没用过的叶子；被锁住的跳过，删完父节点可能变成新的叶子
        while self.size + need > self.capacity:
            leaves = [x for x in self.nodes() if not x.children and x.ref == 0]
            if not leaves:
                raise MemoryError("every leaf is in use")
            # ⚠️ 只能删叶子：删中间的节点，它下面的子节点就接不上前缀了
            leaf = min(leaves, key=lambda x: x.last)  # @hl:evict
            del leaf.parent.children[leaf.tokens[0]]
            self.size -= len(leaf.tokens)

    def nodes(self):
        out, todo = [], list(self.root.children.values())
        while todo:
            x = todo.pop(0)
            out.append(x)
            todo.extend(x.children.values())
        return out


def usable_prefix(hit, interval):
    # 💡 混合模型：SSM 层的状态只在每 interval 个 token 存一份，命中的前缀只能用到最近的那一份
    return hit // interval * interval  # @hl:ckpt
# @endregion
```

和 Task 3 的 `RadixCache` 逐行对应（Python 一侧没有画图用的 `evicted`、`lastLeaf`、`lastSplit`）。`# @region:main` 从 `Node` 开始：第 1 步之前的 `Node` 和 `common_len` 在自测模式下也一直显示，读者从 `RadixCache` 写起。子节点用 `dict` 按第一个 token 索引；`split` 里 `node.parent.children[top.tokens[0]] = top` 覆盖原来的键，`dict` 保留原来的位置，所以 `nodes()` 的顺序和 TS 的 `Map` 一样。

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm run test:py -- solutions/inference/test_prefix_caching.py`
Expected：`5 passed`。

Run: `npm run test:py`
Expected：`464 passed`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

先执行 `find solutions -name __pycache__ -prune -exec rm -rf {} +`。改之前 `cp solutions/inference/prefix_caching.py .superpowers/sdd/8b-logs/prefix_caching.py.bak`。每次只做一处改动（原文在文件里恰好出现一次），跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/inference/test_prefix_caching.py -o addopts=`，看完 `cp .superpowers/sdd/8b-logs/prefix_caching.py.bak solutions/inference/prefix_caching.py` 改回去：
1. 引用计数大于 0 的叶子也删：把 `if not x.children and x.ref == 0]` 改成 `if not x.children]`。Expected：`2 failed, 3 passed`（`test_evicts_the_least_recently_used_unlocked_leaf`、`test_the_requests_on_the_page`）。
2. 删最近用过的叶子：把 `leaf = min(leaves, key=lambda x: x.last)` 改成 `leaf = max(leaves, key=lambda x: x.last)`。Expected：`1 failed, 4 passed`（`test_evicts_the_least_recently_used_unlocked_leaf`）。
3. 切开时上半段不继承引用计数：把 `top.ref, top.last = node.ref, node.last` 改成 `top.ref, top.last = 0, node.last`。Expected：`1 failed, 4 passed`（`test_split_keeps_the_count_of_a_running_request`）。
4. 匹配停在一条边中间以后还往下走：删掉 `            if k < len(child.tokens):` 和下一行 `                break` 这两行。Expected：`1 failed, 4 passed`（`test_split_in_the_middle_of_an_edge`）。
5. 命中时不更新最后一次用到的时间：删掉 `            x.last = self.clock` 这一行。Expected：`1 failed, 4 passed`（`test_the_requests_on_the_page`）。
6. 混合模型的命中四舍五入：把 `return hit // interval * interval` 改成 `return round(hit / interval) * interval`。Expected：`2 failed, 3 passed`（`test_the_requests_on_the_page`、`test_usable_prefix_on_a_hybrid_model`）。
7. 中间的节点也能删：把 `if not x.children and x.ref == 0]` 改成 `if x.ref == 0]`。Expected：`1 failed, 4 passed`（`test_the_requests_on_the_page`：第 ④ 步 a1 a2 和 c1 c2 同样是 t3，按层先遇到 a1 a2，删掉它连 c1 c2 一起断开）。

第 1 到 6 条和 Task 3 的 TS 一侧第 1 到 6 条是同一个错误，两边都抓得住；第 7 条就是 ⚠️ 注释说的那个错误。

恢复后 `cmp .superpowers/sdd/8b-logs/prefix_caching.py.bak solutions/inference/prefix_caching.py` 没有输出，再跑一次，`5 passed`。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/prefix-caching.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'inference/prefix-caching/';
const TITLE = 'Prefix caching：radix tree、前缀命中与驱逐';
const FIG = 'figure.viz-stepper';
const CODE = 'figure.ac';

/** 按按钮：触屏上点按（照 flash-attention.spec.ts：click 会把鼠标移过去，可能正好停在带 data-hl 的元素上） */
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

const readouts = async (fig: Locator, want: Record<string, string>) => {
  for (const [key, text] of Object.entries(want)) await expect(fig.locator(`[data-v="${key}"]`), key).toHaveText(text);
};

/**
 * D43：按实际渲染的字宽量（viewBox 宽 208）。格子里的 token 每边至少留 1.5（格子宽 20）；
 * 节点下面的小字从格子左边 1 开始，不超过最短的节点（2 个 token，宽 40）；「根」居中在 x = 7，左右各留 1；
 * 第 ⑤ 步存了状态的说明从 x = 103 开始，右边留 2。
 */
async function expectLabelsFit(fig: Locator) {
  const m = await fig.evaluate((root) => {
    const len = (t: Element) => (t as SVGTextContentElement).getComputedTextLength();
    const all = (sel: string, room: (t: Element) => number) => [...root.querySelectorAll(sel)].map((t) => ({ label: t.textContent, len: len(t), room: room(t) }));
    return [...all('.rdx__lbl', () => 20 - 3), ...all('.rdx__meta', (t) => (t.textContent === '根' ? 12 : 40 - 2)), ...all('.rdx__ckpt text', () => 208 - 2 - 103)];
  });
  expect(m.length).toBeGreaterThan(0);
  for (const x of m) expect(x.len, `"${x.label}" fits`).toBeLessThanOrEqual(x.room);
}

test('the stepper walks the requests through the radix tree with exact hits, cache sizes and the evicted leaf', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  const next = fig.getByRole('button', { name: '下一步 →' });

  await expect(fig.locator('.viz-stepper__count')).toHaveText('1 / 5');
  await expect(fig.locator('.rdx__node')).toHaveCount(1);
  await expect(fig.locator('.rdx__node--new .rdx__lbl')).toHaveText(['S1', 'S2', 'S3', 'S4', 'a1', 'a2']);
  await readouts(fig, { hit: '0', computed: '6', size: '6' });

  await next.click();
  await expect(fig.locator('.rdx__node')).toHaveCount(3);
  await expect(fig.locator('.rdx__node--hit .rdx__lbl')).toHaveText(['S1', 'S2', 'S3', 'S4']);
  await expect(fig.locator('.rdx__node--new .rdx__lbl')).toHaveText(['b1', 'b2', 'b3']);
  await readouts(fig, { 'hit-toks': 'S1 S2 S3 S4', hit: '4', computed: '3', size: '9', split: 'a1 a2' });

  await next.click();
  await expect(fig.locator('.rdx__node')).toHaveCount(4);
  await expect(fig.locator('.rdx__node--hit')).toHaveCount(2);
  await readouts(fig, { 'hit-toks': 'S1 S2 S3 S4 a1 a2', hit: '6', computed: '2', size: '11' });

  await next.click();
  await expect(fig.locator('.rdx__node')).toHaveCount(5);
  await expect(fig.locator('.rdx__node--evicted .rdx__lbl')).toHaveText(['c1', 'c2']);
  await expect(fig.locator('.rdx__meta')).toHaveText(['根', 't4 ×2', 't3', 't3 删掉', 't2 ×1', 't4 ×1']);
  await readouts(fig, { hit: '4', computed: '3', size: '12', evicted: 'c1 c2' });
  await expect(fig.locator('.rdx__row[data-hl="evict"]')).toHaveText('11 + 3 > 12：删掉 c1 c2，更旧的 b1 b2 b3 锁着');

  await next.click();
  await expect(fig.locator('.rdx__node')).toHaveCount(4);
  await expect(fig.locator('.rdx__node--stale .rdx__lbl')).toHaveText(['a1', 'a2']);
  await expect(fig.locator('.rdx__ckpt')).toHaveCount(1);
  await readouts(fig, { hit: '6', usable: '4', computed: '3' });
  await expect(next).toHaveAttribute('aria-disabled', 'true');
  expect(errors).toEqual([]);
});

test('each linked line of the code lights its part of the tree and its readout', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  const code = page.locator(CODE);
  for (const [step, key, text, n] of [
    // 切出来的下半段 + 切开那一行 + 代码一行
    [1, 'split', 'node.tokens = node.tokens[k:]', 3],
    // 命中的两个节点 + 命中那一行 + 代码一行
    [2, 'match', 'k = common_len(child.tokens, tokens[n:])', 4],
    // 删掉的叶子 + 删掉那一行 + 代码一行
    [3, 'evict', 'leaf = min(leaves, key=lambda x: x.last)', 3],
    // 引用计数大于 0 的 3 个节点下面的小字 + 代码一行
    [3, 'lock', 'x.ref += 1', 4],
    // 状态没存的节点 + 存了状态的位置 + 那一步的读数 + 代码一行
    [4, 'ckpt', 'return hit // interval * interval', 4],
  ] as const) {
    await page.goto(URL);
    await stepTo(page, step, mobile);
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(text);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('pointing at the evicted leaf or the stored state lights its row and its line of code', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  let fig = await stepTo(page, 3, mobile);
  await point(fig.locator('.rdx__node--evicted .rdx__tok').first(), mobile);
  await expect(fig.locator('.rdx__row[data-hl-on] [data-v="evicted"]')).toHaveText('c1 c2');
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('leaf = min(leaves, key=lambda x: x.last)');
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  await page.goto(URL);
  fig = await stepTo(page, 4, mobile);
  await point(fig.locator('.rdx__ckpt polygon'), mobile);
  await expect(fig.locator('.rdx__node--stale[data-hl-on]')).toHaveCount(1);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('return hit // interval * interval');
  await expect(page.locator('[data-hl-on]')).toHaveCount(4);
});

test('the code is the radix tree of the figure, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/inference/prefix_caching.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('class Node:');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前的 Node 和 common_len
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(5);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  for (const title of ['PagedAttention：分页的 KV cache、块表与写时复制', 'Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT', 'Continuous batching：迭代级调度与 chunked prefill']) {
    await expect(page.locator('.article'), title).toContainText(`「${title}」那一页`);
  }
});

test('hits keep the accent fill and on-accent labels, and the stale node and the stored state the warning colours in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const accent = await tokenColor(page, '--accent');
  let fig = await stepTo(page, 1);
  expect(await style(fig.locator('.rdx__node--hit .rdx__tok').first(), 'fill')).toBe(accent);
  expect(await style(fig.locator('.rdx__node--hit .rdx__lbl').first(), 'fill')).toBe(await tokenColor(page, '--on-accent'));
  expect(await style(fig.locator('.rdx__node--new .rdx__tok').first(), 'stroke')).toBe(accent);
  expect(await style(fig.locator('[data-v="hit"]'), 'color')).toBe(accent);
  await page.goto(URL);
  fig = await stepTo(page, 4);
  const warn = await tokenColor(page, '--warn-text');
  expect(await style(fig.locator('.rdx__node--stale .rdx__tok').first(), 'stroke')).toBe(warn);
  expect(await style(fig.locator('.rdx__ckpt polygon'), 'fill')).toBe(warn);
  expect(await style(fig.locator('.rdx__node--old .rdx__tok').first(), 'fill')).toBe(await tokenColor(page, '--surface-2'));
});

test('the figure fits, and every label fits its cell or its node at every step', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  await expectFiguresFit(page);
  const fig = await hydrate(page, FIG);
  const next = fig.getByRole('button', { name: '下一步 →' });
  for (let i = 0; i < 5; i++) {
    await expect(fig.locator('.viz-stepper__count')).toHaveText(`${i + 1} / 5`);
    await expectLabelsFit(fig);
    if (i < 4) await press(next, mobile);
  }
  await expectFiguresFit(page);
});

test('the glossary sends LRU here; paged-attention, parallel-thinking and hybrid-architectures point here', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('#gl-lru')).toHaveCount(1);
  await expect(page.locator('#gl-lru .gl-pop__link')).toHaveCount(0); // 当前页就是详解
  const others = ['inference/paged-attention', 'reasoning/parallel-thinking'];
  await expect(page.locator('#related a')).toHaveCount(others.length);
  for (const other of others) {
    await expect(page.locator(`#related a[href$="${other}/"]`), other).toHaveCount(1);
    await page.goto(`${other}/`);
    await expect(page.locator('#related a[href$="inference/prefix-caching/"]'), other).toHaveCount(1);
    await expect(page.locator('.article'), other).toContainText(`「${TITLE}」那一页`);
    await page.goto(URL);
  }
  await page.goto('architectures/hybrid-architectures/');
  await expect(page.locator('.article')).toContainText(`「${TITLE}」那一页`);
});

test('the inference module lists prefix-caching fifth, with code', async ({ page }) => {
  await page.goto('inference/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 5)).toEqual(['prefill-decode', 'flash-attention', 'paged-attention', 'continuous-batching', 'prefix-caching']);
  await expect(page.locator('article[data-topic="prefix-caching"]')).toContainText('5 道面试题 · 含手撕');
});
```

图里没有细线（节点是格子，存了状态的位置是菱形），`point()` 直接指上去。按按钮时触屏上用 `tap()`（照 flash-attention 的 spec）。

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/prefix-caching.spec.ts`
Expected：`66 page(s) built`；`16 failed`（页面还不存在）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 8: 写页面**

新建 `src/content/topics/inference/prefix-caching.mdx`：

```mdx
---
title: Prefix caching：radix tree、前缀命中与驱逐
module: inference
order: 5
summary: '很多请求的开头一样：系统提示、few-shot 的例子、多轮对话的历史、同一个问题采样多次。一个 token 的 KV 只由它和它前面的 token 决定，开头一样，这一段的 KV 就一样，可以留下来给后来的请求直接用，只算没命中的部分，结果不变。SGLang 的 RadixAttention 用一棵 radix tree 从根往下找最长的公共前缀，显存不够时先删最久没用过的叶子，正在被请求用着的节点靠引用计数留下；vLLM 给每个满了的块算一个包含前面所有 token 的哈希，按哈希查表。混合模型里 SSM 层的状态原地更新、退不回前缀，命中只能截到存了状态的位置'
keyPoints:
  - '能复用的前提：一个 token 的 KV 只依赖它和它前面的 token（SGLang，2312.07104 附录 A.1），开头相同的请求这一段的 KV 一模一样，命中的部分跳过 prefill，结果不变。只能是前缀：同样的文字前面接的东西不同，KV 就不同；CacheBlend（2405.16444）复用不在开头的片段，要重算一部分 token，是近似的'
  - 'RadixAttention（SGLang）：radix tree 的每条边是一段 token，对应这些 token 的 KV（分页存放，一页一个 token）；新请求从根往下比，命中最长的公共前缀；匹配停在一条边的中间时，把这条边切成两段。树放在 CPU 上，ShareGPT 上 100 个没有可复用前缀的请求跑了 74.3 秒，管理树只花 0.2 秒（§6.3，这一句没写模型和 GPU）'
  - '驱逐（2312.07104 v2 §3）：先删最久没用过的叶子，公共的祖先等到自己变成叶子才删；每个节点有一个引用计数，正在跑的请求用着的节点不删。缓存和正在跑的请求共用一个显存池，等着的请求够多时，缓存全部让给更大的 batch'
  - 'vLLM 的自动 prefix caching（设计文档 2026 年 6 月修订的版本）：每个满了的块的哈希由父块的哈希、这一块的 token 和额外的哈希（LoRA、图像、cache salt）算出，按哈希查表；只缓存满块。引用计数为 0 的块按最久没用的顺序排在空闲队列里，一个请求的块倒着放回队尾，最后一块最先被删'
  - '混合模型（Marconi，2411.19379）：SSM 层的状态原地更新，退不回前缀，只有存了状态的位置才能命中；状态通常是一个 token 的 KV 的 10 到 100 倍，不能处处都存。Marconi 只在分叉点和最后一个 decode 出来的 token 处存状态，删的时候把最近用过的程度和「省下的计算 / 占的字节」加权相加'
stats:
  - { value: "52.4% / 74.1%", label: "SGLang 部署在 Chatbot Arena 一个月，LLaVA-Next-34B 和 Vicuna-33B 的命中率（命中的 prompt token 数除以 prompt token 数）" }
  - { value: "0.2 / 74.3 秒", label: "ShareGPT 上 100 个没有可复用前缀的请求，SGLang 管理 radix tree 的时间和总时间，开销不到 0.3%（没写模型和 GPU）" }
  - { value: "34.4 倍", label: "Marconi 在 SWEBench 上的 token 命中率相对它扩展的 vLLM+ 的平均倍数（7B 的 attention 与 SSM 混合模型）" }
questions:
  - id: prefix-cache-why
    type: 概念
    q: 什么是 prefix caching？为什么前缀的 KV 能直接复用，复用以后结果变不变？为什么只能是前缀？prefix caching 和 PagedAttention 论文里的共享前缀有什么不同？
    a: |
      **能复用的前提。** 一个 token 在每一层的 K、V 由这个 token 和它前面的 token 决定，因果 mask 下看不到后面。两个请求开头的 $p$ 个 token 一样，这 $p$ 个 token 在每一层的 K、V 就一模一样。SGLang（2312.07104）附录 A.1 的说法是 KV cache 只依赖前面的全部 token，所以开头相同的序列可以复用这一段的 KV。prefix caching 把算过的 KV 留在显存里，新请求先找出和已有 KV 相同的最长前缀，这一段跳过 prefill，只算后面没命中的 token。

      **结果不变。** 复用的是同样的输入算出的同样的 KV，不是近似；Marconi（2411.19379）§5.1 也说前缀复用是精确的、不改变输出，所以不评下游指标。严格说，命中和不命中时这段 KV 是在不同的 batch、不同的 kernel 形状下算的，浮点结果可能差最后几位（见「Continuous batching：迭代级调度与 chunked prefill」那一页讲 batch 不变性的那道题）。

      **省下什么。** 命中的 $p$ 个 token 不用再过线性层，它们之间的 attention 也不用再算：TTFT 降下来，GPU 腾出算力给别的请求；同一份 KV 多个请求共用，显存也省了。没命中的 token 照样要看整个前缀，attention 的这一部分省不掉（见本页「推导」一节）。

      **常见的共用前缀。** SGLang 附录 A.1 的图 9 列了四种：few-shot 的例子、self-consistency 同一个问题的多次采样、多轮对话的历史、tree-of-thought 的搜索历史。系统提示是最常见的一种。

      **为什么只能是前缀。** 同样一段文字放在不同的位置、前面接的内容不同，每一层的 K、V 都不同：位置编码不同，前面的 token 也通过 attention 混进了这段文字的表示。CacheBlend（2405.16444）复用不在开头的文档片段，要先改正每个片段的位置编码，再挑出约 15% 的 token 重算 KV，补上片段之间的 attention，是近似的；§3.3 的例子里，不重算、直接把各片段的 KV 拼起来，模型就答错了。

      **和 PagedAttention 论文里的共享前缀。** vLLM 的论文（2309.06180 §4.4）说服务方可以为一组事先定好的共享前缀预留物理块，用户的提示带这段前缀时把逻辑块指向这些块，最后一块标成写时复制（见「PagedAttention：分页的 KV cache、块表与写时复制」那一页）。这要服务方事先指定前缀；§6.5 的多轮对话也不在两轮之间保留 KV。prefix caching 是自动的：不用事先登记，任何请求算过的 KV 都可能被后来的请求命中，请求结束以后 KV 还留着，直到显存不够被删掉。

      **追问：调度能帮上什么忙？** SGLang v2 §3 在离线批处理时按命中的前缀长度排序，命中越长越先跑，不按先来后到。论文证明：缓存不小于最长的请求时，按深度优先的顺序访问这些请求组成的 radix tree，命中率最高，「最长共享前缀优先」就等价于深度优先。代价是可能饿死一些请求，论文把和公平调度的结合留作以后的工作。在线服务时新请求不断到来，这个顺序会被打乱；对延迟敏感时，只能有限度地调整顺序。
  - id: prefix-cache-compare
    type: 对比
    q: 对照本页「图示」一节，第 ③ 步的 C 和第 ⑤ 步的 E 都和 A 共用前 6 个 token。两步各命中多少、各要新算几个 token？混合模型差在哪？状态改成每 2 个 token 存一份呢？
    a: |
      - **第 ③ 步（只有 attention 层）**：C 是 S1–S4 a1 a2 c1 c2，沿 S1–S4、a1 a2 两个节点走到底，命中 6 个，只算 c1 c2 两个。KV 每个 token 一份，命中到哪就从哪接着算。
      - **第 ⑤ 步（混合模型）**：E 是 S1–S4 a1 a2 e1，KV 一样命中 6 个；但 SSM 层要接着算，得有第 6 个 token 处的状态，图里状态每 4 个 token 才存一份，最近的一份在第 4 个 token 处。只能从第 4 个 token 接着算：a1 a2 的 KV 白命中，a1 a2 e1 重算 3 个。同样的 E 在只有 attention 层的模型上只用算 e1 一个。

      **差别从哪来。** Marconi（2411.19379）§3 总结了 SSM 状态的三个性质：大小固定，和它代表多少个 token 无关；原地更新，一个序列的状态退不回它的前缀；比一个 token 的 KV 大几个数量级。KV 可以沿序列维度切出任意前缀的那一段，状态不行：要从第 $n$ 个 token 接着算，就得有恰好是第 $n$ 个 token 处的状态。每一层都要接得上，能复用多少由复用机会最少的那一层决定，attention 层的 KV 命中再多，也只能用到最近的那一份状态。

      **每 2 个 token 存一份。** 命中 6 个，第 6 个 token 处就有状态，能用 6 个，只算 e1，和只有 attention 层时一样。代价是存的状态多一倍：每份状态的大小固定，存得越密，占的显存越多。Marconi §3 说状态通常是一个 token 的 KV 的 10 到 100 倍，7B 的混合模型一个 10K token 的序列要 17.4 GB，是同样大小的 Transformer 的 3.3 倍；Marconi 把 vLLM 扩展成每个 32 token 的块存一份状态，测到 25.0% 的块的 KV 被后来的请求用上，状态只有 0.4%。

      **Marconi 怎么取舍。** 不按固定间隔存。纯输入的前缀（系统提示、few-shot 的例子），prefill 之前先试着把输入插进树里，看会不会多出一个分叉点，会的话在分叉点存状态；多轮对话和 agent 的历史只存最后一个 decode 出来的 token 处的状态。每个序列最多存两份。删的时候按 $S(n) = \mathrm{recency}(n) + \alpha \cdot \mathrm{flop\_efficiency}(n)$ 打分，后一项是省下的计算除以占的字节，$\alpha$ 在线做网格搜索，$\alpha = 0$ 就是 LRU（Least Recently Used，先删最久没用过的）。Marconi 在 SWEBench 上的 token 命中率平均是它扩展的 vLLM+ 的 34.4 倍（LMSys 4.5 倍、ShareGPT 7.3 倍，7B 的混合模型）；P95 TTFT 相对 vLLM+ 在 ShareGPT 上最多降 71.1%（103.3 毫秒），在 SWEBench 上最多降 617.0 毫秒（46.8%），这两个数来自 `Jamba-1.5-Mini`、四张 A100-40GB。

      **追问：能不能不存状态，或者把状态存小一点？** 2026 年的两篇只看了摘要。Tail-Replay（2608.30310）只存 full attention 层的 KV，不存线性 attention 层的状态，命中时用前缀最后一小段重放出近似的状态，命中的边界就不受存状态的位置限制；摘要说 5% 到 10% 的重放预算保住整段 prefill 92.8% 到 99.9% 的质量，32K 的前缀上 TTFT 比整段 prefill 快 9.1 到 14.3 倍（三个基于 Gated DeltaNet 的混合模型，摘要没写名字和 GPU）。StateTier（2612.07603）给正在跑的请求留一份 FP32 的状态，缓存里的副本都存成 int8，摘要说在两类架构的混合模型上，吞吐最多是 SGLang 最好的精确配置的 2.2 倍。
  - id: prefix-cache-hash
    type: 概念
    q: vLLM 的自动 prefix caching 不用 radix tree，怎么找出命中的前缀？和 SGLang 的 radix tree 比，各有什么取舍？
    a: |
      **块哈希。** vLLM 的 KV 本来就按块存（默认 16 个 token 一块）。设计文档（2026 年 6 月修订的版本）给每个满了的块算一个哈希，输入有三样：父块的哈希、这一块的 token、额外的哈希（LoRA 的编号、图像的哈希、多租户时用来隔离的 cache salt）。父块的哈希又包含了它前面的所有 token，所以两个块的哈希相同，就是从开头到这一块的 token 都相同。新请求进来，把 prompt 逐块算哈希，依次查「哈希 → 块」的表，查到第一个没有的块为止，前面的块直接用。从 v0.11 起默认的哈希函数是 `sha256`，避免碰撞。

      **只缓存满块。** 没填满的最后一块不进表：文档的例子里块长 4，新请求和旧请求前 10 个 token 相同，只命中前 2 块的 8 个 token，第 3 块只对上 4 个里的 2 个。prompt 的块一分配就是满的，马上进表，同一个 batch 里的别的请求就能用上；decode 时一块填满了才进表。

      **驱逐。** 每块有引用计数，计数为 0 的块放进一个双向链表的空闲队列，它们的 KV 还在，还能被命中；命中时把块从队列里拿出来、计数加 1。分配新块时从队头取，队头的块要是还缓存着内容，就在这时删掉，所以队头就是最久没用过的块。一个请求结束时，它的块倒着放回队尾：文档说最后一块包含的 token 最多，最不容易被别的请求用上，应该最先被删。这和 radix tree 先删叶子是一个意思：后缀先走，公共的前缀留到最后。

      **两种做法的取舍。**

      - **命中的粒度**：SGLang 一页一个 token，前缀有多长就命中多长；vLLM 只按满块命中，前缀不是块长的整数倍时，最后不满的那一块要重算（块长 16 时最多 15 个 token）。
      - **查找**：radix tree 从根往下逐段比 token，匹配停在一条边中间就切开；块哈希不用树，每块查一次表，父块的哈希已经编码了前面的 token。
      - **删除的单位**：radix tree 删叶子，一个叶子可能是很长的一段；vLLM 一块一块地删。
      - **隔离**：vLLM 把 LoRA、图像和 cache salt 放进哈希；cache salt 只进第一块的哈希，没有同样 salt 的请求连第一块都命中不了，文档说这是为了防止有人从延迟的差别推测别人缓存了什么。SGLang 用图像的哈希做树里的键（2312.07104 §6.2）。

      两家都不单独划一块显存给缓存：SGLang v2 §3 说缓存和正在跑的请求共用一个池，等着的请求够多时，缓存全部让给更大的 batch；vLLM 的空闲块就是缓存，分配新块时才真正删掉。
  - id: prefix-cache-calc
    type: 计算
    q: 按「Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT」那一页的设定：8B 的稠密 GQA 模型（32 层、8 个 KV head、head 维度 128、BF16），假设的 GPU 算力 600 TFLOPs/s、带宽 4 TB/s。所有请求共用 4096 个 token 的系统提示，每个请求自己再带 512 个 token。（1）系统提示的 KV 多大？100 个并发请求各存一份和共用一份，KV 一共各多大？（2）一个请求的 prefill 在命中前后各要多少 FLOPs、TTFT 约多少？命中率是多少？（3）系统提示是 4100 个 token、vLLM 按 16 个 token 一块时，能命中多少个？
    a: |
      （1）每个 token 每层存 K、V 各 $8 \times 128$ 个数，BF16 每个 2 字节，32 层一共 $2 \times 32 \times 8 \times 128 \times 2 = 131072$ 字节，也就是 128 KiB。系统提示 4096 个 token 是 $4096 \times 128\,\mathrm{KiB} = 512\,\mathrm{MiB}$，每个请求自己的 512 个 token 是 64 MiB。

      - **各存一份**：$100 \times (512 + 64)\,\mathrm{MiB} = 56.25\,\mathrm{GiB}$。
      - **共用一份**：$512\,\mathrm{MiB} + 100 \times 64\,\mathrm{MiB} = 6.75\,\mathrm{GiB}$，省下 88%。

      （2）线性层每个 token $2 \times 8 \times 10^9 = 1.6 \times 10^{10}$ FLOPs。attention 里一个 query 对一个 key，每层 $QK^\top$ 和 $PV$ 各 $2 \times 4096$ 次浮点运算（32 个 query head 乘 128），32 层一共 $4 \times 4096 \times 32 = 524288$。因果 mask 下第 $i$ 个 token 看 $i$ 个 key。

      - **不命中**：4608 个 token 全算。线性层 $4608 \times 1.6 \times 10^{10} \approx 7.37 \times 10^{13}$，attention $524288 \times 4608 \times 4609 / 2 \approx 5.57 \times 10^{12}$，一共约 $7.93 \times 10^{13}$ FLOPs。按 600 TFLOPs/s 是 $122.9 + 9.3 \approx 132.2$ 毫秒；读一遍权重只要 4 毫秒，受算力限制。
      - **命中 4096 个**：只算后 512 个。线性层 $512 \times 1.6 \times 10^{10} \approx 8.19 \times 10^{12}$；第 4097 到第 4608 个 token 各看 4097 到 4608 个 key，attention $524288 \times 2228480 \approx 1.17 \times 10^{12}$；一共约 $9.36 \times 10^{12}$ FLOPs，$13.7 + 1.9 \approx 15.6$ 毫秒，约是不命中时的 1/8.5。

      命中率按 SGLang 的定义（命中的 prompt token 数除以 prompt token 数）是 $4096 / 4608 \approx 88.9\%$。线性层省下的正好是这个比例；attention 只省下约 79%：没命中的 512 个 token 照样要看整个前缀。

      （3）只缓存满块：$\lfloor 4100 / 16 \rfloor = 256$ 块，命中 4096 个 token。剩下的 4 个系统提示 token 和这个请求自己的前 12 个 token 在同一块里，这一块每个请求都不一样，要重算。SGLang 一页一个 token，4100 个都能命中。

      这些数都按假设的 GPU 算，不对应哪一款；没算排队，也没算别的请求抢算力。
  - id: prefix-cache-code
    type: 手撕
    q: 手写一个 radix tree 的 prefix cache：`request` 返回命中的 token 数，把没命中的部分插进树里；匹配停在一条边中间时要切开；显存不够时删最久没用过、没有被正在跑的请求用着的叶子。再写一个函数：混合模型的状态每 `interval` 个 token 存一份时，命中的前缀能用多少。
    a: |
      参考本页「手撕」一节的 `prefix_caching.py`，要点：

      - **节点**：每个节点存一段 token（边上的标签）、父节点、按第一个 token 索引的子节点、引用计数 `ref` 和最后一次用到的时间 `last`。真实系统里 KV 在显存里的位置也挂在节点上，这里只记长度。
      - **匹配**：从根往下，按下一个 token 找子节点，比出这条边和剩下的 token 有几个相同；比完整条边才往下走，停在中间就结束。返回命中的 token 数和经过的节点。
      - **切开**：只命中一条边的前 $k$ 个 token 时，新建一个节点放前 $k$ 个 token，原来的节点留下后面的 token、挂到新节点下面。新节点要继承原节点的引用计数和时间：正在跑的请求还用着这段前缀，切开以后不能变成没人用。
      - **请求**：命中的路径上引用计数加 1、时间改成现在；剩下的 token 先腾地方，再挂成一个新叶子，引用计数是 1。请求结束时 `release` 沿同一条路径减 1。
      - **驱逐**：只在没有子节点、引用计数为 0 的叶子里挑 `last` 最小的删，删到放得下为止；没有能删的就报错（真实系统里这时新请求只能等，或者抢占正在跑的请求）。删了叶子，它的父节点可能变成新的叶子，下一轮就能删。
      - **混合模型**：命中长度向下取到 `interval` 的整数倍。

      **复杂度。** 匹配的时间和请求的长度成正比，和树里存了多少请求无关：每一层按第一个 token 查一次字典。这里的驱逐每删一个叶子都遍历整棵树找最旧的，节点多时要换成按时间排好的堆或链表，vLLM 用的就是按最久没用排好的空闲队列。

      **测试检查** 切开一条边以后两段的 token 和引用计数；正在跑的请求握着的边被切开，两个请求都结束以后引用计数都回到 0；容量满时删最久没用的、没上锁的叶子，全都锁着时报错；混合模型的命中截到 4 的整数倍；本页图里前 4 个请求得到同样的命中长度、缓存大小和树，第 ④ 步删的是 c1 c2，不是更旧的 b1 b2 b3；第 5 个请求在混合模型上只能用 4 个、重算 3 个。

      **追问：一页不止一个 token 怎么办？** 一页 $B$ 个 token 时只能按整页匹配，最后不满的一页不共享，和 vLLM 只缓存满块是同一个取舍；切开一条边也只能切在页的边界上。
related:
  - paged-attention
  - parallel-thinking
papers:
  - { title: "Efficient Memory Management for Large Language Model Serving with PagedAttention", arxiv: "2309.06180", year: 2023 }
  - { title: "SGLang: Efficient Execution of Structured Language Model Programs", arxiv: "2312.07104", year: 2023 }
  - { title: "CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion", arxiv: "2405.16444", year: 2024 }
  - { title: "Marconi: Prefix Caching for the Era of Hybrid LLMs", arxiv: "2411.19379", year: 2024 }
  - { title: "Automatic Prefix Caching (vLLM design document)", url: "https://docs.vllm.ai/en/latest/design/prefix_caching/", year: 2026 }
  - { title: "Tail-Replay: Escaping the Curse of Linear Attention in Prefix Caching for Hybrid LLMs", arxiv: "2608.30310", year: 2026 }
  - { title: "Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving", arxiv: "2612.07603", year: 2026 }
reviewed: false
updated: 2026-12-17
---
import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import RadixCacheStepper from '@/components/viz/RadixCacheStepper';

## 直觉

聊天服务的每个请求前面都带着同一段系统提示；agent 每一步把之前的对话和工具的输出整个再发一遍；同一个问题采样几十次，前面的题目一字不差。这些开头每个请求都要 prefill 一遍，算出来的 KV 也一模一样：一个 token 的 K、V 只由它和它前面的 token 决定，开头相同，这一段的 KV 就相同。

prefix caching 把算过的 KV 留在显存里，新请求先找出和已有的 KV 相同的最长前缀：命中的部分直接用，只算剩下的。要按前缀查得快，SGLang 用一棵 radix tree（每条边是一段 token 的前缀树），vLLM 给每个满了的块算一个包含前面所有 token 的哈希。显存总会满，删谁是另一个问题：正在被请求用着的不能删，大家共用的前缀比各自的后缀更值得留。

<mark>开头相同的请求共用同一份 KV，命中的前缀不用再 prefill，结果不变。只能是前缀：同样的文字前面接的东西不同，KV 就不同。混合模型里 SSM 层的状态退不回前缀，只有存了状态的位置才能命中。</mark>

## 图示

<RadixCacheStepper client:visible />

容量 12 个 token 的 radix tree，5 个请求依次进来，都以同一段 4 个 token 的系统提示开头：第 ① 步树是空的；第 ② 步匹配停在一个节点的中间，把它切开；第 ③ 步沿两个节点命中最长的公共前缀；第 ④ 步显存不够，删最久没用过的叶子，正在跑的请求用着的、更旧的叶子留下；第 ⑤ 步换成混合模型，命中截到最近的一份状态。电脑上把鼠标移到命中的节点、切出来的半段、引用计数、删掉的叶子、存了状态的位置或它们的读数上（手机上点一下），「手撕」里对应的一行一起高亮。

SGLang 的论文（2312.07104 §3 的图 3）用一串例子画同样的过程：一个节点从中间切开，让两个对话共用系统提示；few-shot 的例子相同的请求也这样共用。

## 推导

**命中率。** SGLang 把命中率定义成命中的 prompt token 数除以 prompt token 数。一个请求的 prompt 有 $p + q$ 个 token，命中前 $p$ 个：

$$
h = \frac{p}{p + q}
$$

**prefill 省下多少计算。** 设线性层的参数量是 $N$，attention 里一个 query 对一个 key 的浮点运算（所有层加起来）是 $a$，「Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT」那一页的设定里 $a = 4dL$（$d$ 是隐藏维度，$L$ 是层数）。命中以后只算后 $q$ 个 token，第 $p + i$ 个 token 要看 $p + i$ 个 key：

$$
F = 2Nq + a\,q\left(p + \frac{q + 1}{2}\right)
$$

不命中时把 $p$ 换成 0、$q$ 换成 $p + q$。线性层那一项变成原来的 $1 - h$；attention 那一项省得少，没命中的 token 照样要看整个前缀。前缀越长、自己的部分越短，越接近只剩线性层的 $2Nq$。本页面试题里那道计算题（4096 + 512 个 token），FLOPs 降到约 1/8.5。

**显存。** $n$ 个请求共用 $p$ 个 token 的前缀，各自再有 $q$ 个 token，每个 token 的 KV 占 $m$ 字节：

$$
M = (p + nq)\, m
$$

各存一份是 $n (p + q) m$。$n$ 越大省得越多，最多省下前缀所占的比例 $p / (p + q)$。

**按块命中、按状态命中。** vLLM 只缓存满块，块长 $B$ 时 $p$ 个 token 的前缀能命中 $B \lfloor p / B \rfloor$ 个。混合模型的状态每 $I$ 个 token 存一份时，KV 命中 $p$ 个，能用的是

$$
p' = I \left\lfloor \frac{p}{I} \right\rfloor
$$

$I$ 越小，能用的越多，存的状态也越多：一个 $T$ 个 token 的序列要存 $\lfloor T / I \rfloor$ 份状态，每份的大小和它代表多少个 token 无关。

<Callout type="warn">
命中要求从第一个 token 起逐个相同。系统提示里放了当前时间、用户名这类每次都变的内容，后面的 token 再相同也命中不了，常变的内容要放到提示的后面。vLLM 还把 LoRA 和 cache salt 算进块的哈希：用了不同的 LoRA 或者不同的 salt，同样的文字也不共用。
</Callout>

## 手撕

纯 Python 的 radix tree，和本页的图是同一个算法：`request` 返回命中的 token 数，把剩下的部分插进树里；`release` 在请求结束时解锁；`evict` 删最久没用过的、没上锁的叶子；`usable_prefix` 是混合模型能用的前缀。测试检查切边、引用计数、按最后一次用到的时间删叶子、全都锁着时报错，以及本页图里那几个请求的命中长度、缓存大小和树。

<AnnotatedCode src="inference/prefix_caching.py" region="main" />
```

页面里的数（Design decision 4、10）：图的读数和 `prefix-cache-compare` 里的命中、新算的个数都由 Task 3 的 `pcFrames()` 算出；`prefix-cache-calc` 的数按 prefill-decode 的模型和假设的 GPU 算（计划作者算的：每个 token 的 KV 131072 字节，不命中 $7.93 \times 10^{13}$ FLOPs、132.2 毫秒，命中 4096 个以后 $9.36 \times 10^{12}$ FLOPs、15.6 毫秒，attention 省下约 79%）。论文的数见「核对过的数字」：SGLang 写 v2（2024 年 6 月）的说法，「先删最久没用过的叶子」和引用计数是 v2 §3，74.3 秒里 0.2 秒是 §6.3（ShareGPT、没有可复用的前缀），Chatbot Arena 的 52.4% 和 74.1% 是 §6.2；vLLM 的块哈希、只缓存满块、倒着放回空闲队列和 cache salt 只进第一块都照设计文档 2026 年 6 月 23 日修订的版本，按 `url` 条目放进 `papers`；vLLM 论文里的共享前缀是服务方事先预留的（2309.06180 §4.4），§6.5 不在两轮之间留 KV；Marconi 写 v3，34.4 倍是 SWEBench 上相对 vLLM+ 的平均，71.1% 和 617.0 毫秒是两个不同的数据集；CacheBlend 的 15% 是默认的重算比例。2026 年 6 月以后的 2 篇（2608.30310、2612.07603）只在以「**追问」开头的段落里（D36）。

本页的对比题 `prefix-cache-compare` 比的是图里第 ③ 步和第 ⑤ 步（同样命中 6 个 token，只有 attention 层的模型和混合模型），是 Stepper 页的对比题，交给用户在这一批里一起看（E12）。

- [ ] **Step 9: 登记 `LRU`**

`src/data/glossary.ts`，`entries` 的最后：

原文：

```ts
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

改成：

```ts
    {
      term: 'LRU',
      full: 'Least Recently Used',
      zh: '最近最少使用',
      desc: '缓存满了先删最久没被用到的条目。SGLang 的 prefix cache 按最后一次被用到的时间删 radix tree 的叶子，正在被请求用着（引用计数大于 0）的不删。',
      topic: 'prefix-caching',
    },
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

本页之前没有页面写 `LRU`（`grep -rlw LRU src/content` 只有本页）；continuous-batching 的禁用词检查里有 `LRU`，那一页确实没写。

- [ ] **Step 10: paged-attention、parallel-thinking、hybrid-architectures 的一句和 `related`，8a 的 spec**

`src/content/topics/inference/paged-attention.mdx`，8a 的页（执行前要复核），「共用的前缀」那一段的末尾：

原文：

```markdown
时 3.58 倍。
```

改成：

```markdown
时 3.58 倍。这要服务方事先指定前缀；不用指定、自动找出共用前缀的做法见「Prefix caching：radix tree、前缀命中与驱逐」那一页。
```

`src/content/topics/inference/paged-attention.mdx`，`related`：

原文：

```yaml
related:
  - prefill-decode
  - flash-attention
```

改成：

```yaml
related:
  - prefill-decode
  - flash-attention
  - prefix-caching
```

`src/content/topics/reasoning/parallel-thinking.mdx`，「原生并行」一节讲推理时共用 KV cache 的那一句：

原文：

```markdown
共用前缀的 KV cache；
```

改成：

```markdown
共用前缀的 KV cache（推理引擎怎样自动找出共用的前缀、什么时候删掉，见「Prefix caching：radix tree、前缀命中与驱逐」那一页）；
```

`src/content/topics/reasoning/parallel-thinking.mdx`，`related`：

原文：

```yaml
related: [self-consistency, test-time-scaling]
```

改成：

```yaml
related: [self-consistency, test-time-scaling, prefix-caching]
```

`src/content/topics/architectures/hybrid-architectures.mdx`，`hyb-arch-kv` 答案的最后一句：

原文：

```markdown
线性层的状态大小也各不相同，要按各自的形状算。
```

改成：

```markdown
线性层的状态大小也各不相同，要按各自的形状算。状态大小固定也有代价：它原地更新、退不回前缀，prefix caching 只能在存了状态的位置命中，见「Prefix caching：radix tree、前缀命中与驱逐」那一页。
```

hybrid-architectures 的 `related` 已经有 5 个，不加；它的 E2E 数 `#related a`，`related` 不变就不用改。parallel-thinking 的 E2E 不数 `#related a`，不用改。两页都是第 3、4 批的页（`reviewed: false`，等用户审），只加这一句，`updated` 不改。

`tests/e2e/paged-attention.spec.ts`，8a 的 spec（执行前要复核），指过来的页多了一个：

原文：

```ts
  const others = ['inference/prefill-decode', 'inference/flash-attention'];
```

改成：

```ts
  const others = ['inference/prefill-decode', 'inference/flash-attention', 'inference/prefix-caching'];
```

这个测试对每一页都检查它有指回 paged-attention 的 `related`、正文里写了「PagedAttention：分页的 KV cache、块表与写时复制」那一页；本页的 `prefix-cache-why` 写了。

- [ ] **Step 11: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/prefix-caching.spec.ts tests/e2e/paged-attention.spec.ts tests/e2e/parallel-thinking.spec.ts tests/e2e/hybrid-architectures.spec.ts tests/e2e/samples.spec.ts tests/e2e/home.spec.ts tests/e2e/glossary.spec.ts`
Expected：`67 page(s) built`；`192 passed`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 12: README**

`README.md`，联动 key 清单，在「mlp-backprop 的计算图节点」前面（Task 2 加的 continuous-batching 一段后面）：

原文：

```markdown
mlp-backprop 的计算图节点
```

改成：

```markdown
prefix-caching 的 `match`（命中的节点、命中那一行和 `match` 里比一条边的一行）、`split`（第 ② 步切出来的下半段、切开那一行和 `split` 里截短原节点的一行）、`lock`（引用计数大于 0 的节点下面的小字和 `request` 里引用计数加 1 的一行）、`evict`（删掉的叶子、删掉那一行和 `evict` 里挑最久没用过的叶子的一行）、`ckpt`（第 ⑤ 步状态没存的节点、存了状态的位置、那一步的读数和 `usable_prefix` 的 return）；mlp-backprop 的计算图节点
```

`README.md`，「现有的解法」，在 `coding/mlp_backprop.py` 前面（Task 2 加的 `inference/continuous_batching.py` 后面）：

原文：

```markdown
、`coding/mlp_backprop.py`（NumPy
```

改成：

```markdown
、`inference/prefix_caching.py`（SGLang 式的 radix tree：从根往下找最长的公共前缀，匹配停在一条边中间时切开，命中的路径加引用计数，显存不够时删最久没用过、引用计数为 0 的叶子；混合模型的命中截到最近一份状态，纯 Python；测试检查切边以后两段的引用计数、全都锁着时报错，以及 prefix-caching 的图里那几个请求的命中长度、缓存大小和树）、`coding/mlp_backprop.py`（NumPy
```

`pytest.ini` 不用改：这个解法不 import 别的目录。

- [ ] **Step 13: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  89 passed (89)`、`Tests  669 passed (669)`（本任务不加单元测试）；pytest `464 passed`；`67 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`875 passed`、`11 skipped`（本页的 spec 8 × 2 个，`samples.spec.ts` 按页面数多 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 89、对比 53、计算 50、开放 55、手撕 43，共 290 题。

Run: `grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色" src/content/topics/inference solutions/inference`
Expected：没有输出。

Run: `grep -nwE "FA2|FA3|IO|GEMM|GEMV|COW|DRAM|SM|TBT|ITL|EP|PD|SSD|RDMA|AFD|DP|PP" src/content/topics/inference/prefix-caching.mdx | grep -v "{ title:"`
Expected：没有输出（`LRU` 本任务登记了，不在这张单子里）。

本页按 id 引用的论文都在 `papers` 里、`papers` 按 id 排好序，2026 年 6 月以后的 id 只出现在答案里：

```bash
f=src/content/topics/inference/prefix-caching.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
```

Expected：`prefix-caching.mdx [] [] True` 和 `[]`。本页答案里 2026 年 6 月以后的 id（2608.30310、2612.07603）都在以「**追问」开头的段落里（人工看一遍 `prefix-cache-compare`）。

- [ ] **Step 14: 量公式和代码块**

`npm run build && npx astro preview --port 4399 --host 127.0.0.1`（另开一个终端），然后在仓库根目录就地运行（不要把脚本拷进仓库根目录）：

```bash
for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs inference/prefix-caching/; done
ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs inference/prefix-caching/ inference/paged-attention/ reasoning/parallel-thinking/ architectures/hybrid-architectures/
```

Expected：1280 一行 `tables=[] displays=4 cut=0 minDisplaySlack=524`；390 一行 `pageOverflow=0 scrollingDisplays=0`；`pre-scroll` 的四个 `[1280]` 行都是 `scrollingPre=[] scrollingAc=[]`。390 上 paged-attention、parallel-thinking 的 `pre` 和四页里三页的 AnnotatedCode 在自己的框里滚动，可以接受（hybrid-architectures 没有）。本页没有表格。演练时量到的每个公式的余量（1280 / 390）：推导里 $h$ 676 / 266、$F$ 524 / 114、$M$ 624 / 214、$p'$ 671 / 261；答案里没有 display 公式。数字差几个像素没关系，余量是负的才要改。

- [ ] **Step 15: 人工看一遍**

预览还开着，打开 `http://127.0.0.1:4399/inference/prefix-caching/`。四种组合都看一遍（1280 亮、1280 暗、390 亮、390 暗），每种都悬停或点一次：
- 第 ① 步：根后面一个节点 S1 S2 S3 S4 a1 a2，6 个格子都只有主色描边、没有填色（新算的），下面写 `t1 ×1`；读数「请求 A：S1 S2 S3 S4 a1 a2」、「命中 0 个 token，新算 6 个，缓存里 6 / 12 个」。
- 第 ②、③ 步：B 进来，S1 S2 S3 S4 和 a1 a2 之间切开，「切开一个节点：S1 S2 S3 S4 留在上面，a1 a2 挂到下面」一行；C 沿两个节点命中 6 个，命中的格子是实心的主色。
- 第 ④ 步：「11 + 3 > 12：删掉 c1 c2，更旧的 b1 b2 b3 锁着」，c1 c2 是虚线框、划掉，下面写 `t3 删掉`；b1 b2 b3 下面是 `t2 ×1`。
- 第 ⑤ 步：S4 和 a1 之间有一个菱形，旁边写「第 4 个 token 处存了状态」；a1 a2 换成警示色（KV 在、状态没存）；读数「KV 命中 6 个，状态每 4 个 token 存一份：能用 4 个，重算 3 个」。
- 鼠标移到第 ④ 步删掉的 c1 c2 上：删掉的叶子、删掉那一行和「手撕」里 `leaf = min(leaves, key=lambda x: x.last)` 一行一起高亮，其余变淡；移到第 ⑤ 步的菱形上：菱形、a1 a2、那一步的读数和 `usable_prefix` 的 return。格子里的字、节点下面的小字都在格子和图的范围里。
- `prefix-cache-compare` 的题干以「对照本页「图示」一节，」开头，下面有「↑ 回看图示对比」。KV、SSM、TTFT 和答案里的 LRU（`prefix-cache-compare` 讲 Marconi 打分的一段）有词表的弹出说明；LRU 的弹出说明里没有「详解」链接（当前页就是详解），速览下面的「本页缩写」里有 LRU 一行。
- paged-attention 的 `paged-share` 一段末尾、parallel-thinking 讲「共用前缀的 KV cache」的一句、hybrid-architectures 讲状态大小的一段末尾都指向本页；paged-attention 和 parallel-thinking 的「相关知识点」有本页，hybrid-architectures 的没有。
- 390 宽：图缩到屏幕宽，格子里的字还看得清；页面没有横向滚动，展开所有答案也没有。
- 暗色主题：命中的实心格子、删掉的虚线框、警示色的格子、菱形和读数里的数字都看得清。
- 模块页 `/inference/` 第五张卡片写「5 道面试题 · 含手撕」；首页「推理优化」写「5 个知识点 · 27 题」，「手撕代码」写「48 个知识点 · 48 题」。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出（没停掉就按查到的 PID 停）。

- [ ] **Step 16: 提交**

```bash
git add solutions/inference/prefix_caching.py solutions/inference/test_prefix_caching.py tests/e2e/prefix-caching.spec.ts src/content/topics/inference/prefix-caching.mdx src/data/glossary.ts src/content/topics/inference/paged-attention.mdx src/content/topics/reasoning/parallel-thinking.mdx src/content/topics/architectures/hybrid-architectures.mdx tests/e2e/paged-attention.spec.ts README.md
git commit -m "feat: prefix-caching topic, the fifth page of the inference module, with a radix tree stepped through insert, edge split, longest-prefix hit, LRU eviction of unlocked leaves and a hybrid model's hit cut back to the last stored state, block hashing, the saved prefill compute and a radix tree in pure Python, tests and E2E; register LRU; link it from paged-attention, parallel-thinking and hybrid-architectures"
```

---

### Task 5: kv-tiered-cache 的图（`KvTierExplorer`）

**推荐模型：** standard（两条按公式算的曲线和它们的交点；三个离散的滑块）

**Files:**
- Create: `src/lib/kv-tiered-cache.ts`、`src/components/viz/KvTierExplorer.tsx`、`tests/unit/kv-tiered-cache.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `kvt__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`src/lib/prefill-decode.ts` 的 `MODEL`、`HW`、`weightBytes`、`attnFlops`（8a，不改）；`Explorable`（`label`、`params`、children 是 `(values) => ReactNode`，滑块的 `format` 显示取值）、`Board`。页面里用 `<KvTierExplorer client:visible />`（Task 6）。
- Produces：
  - `src/lib/kv-tiered-cache.ts`：`KtLink`（`key: 'host' | 'rdma' | 'disk'`、`label`、`bw` 字节 / 秒）、`KT_LINKS`（32e9、12.5e9、4e9）、`KtModel`（`key: 'gqa' | 'mha'`、`label`、`kvHeads`）、`KT_MODELS`（8、32）、`kvPerToken(m)`、`loadTime(T, link, m)`、`recomputeTime(T, m)`（GQA 时等于 `prefillOne(T).ttft`）、`crossover(link, m)`（`number | null`）、`KT_T`（10 到 17，初始 14）、`KT_L`（0 到 2，初始 2）、`KT_M`（0 到 1，初始 0）、`fmtTokens`、`fmtDur`、`KT`（viewBox 300 × 168）、`ktX`、`ktY`、`KT_X_TICKS`、`KT_Y_TICKS`、`ktPath(f)`。
  - `src/components/viz/KvTierExplorer.tsx`：`KvTierPlot({ T, link, model })`（`div.kvt[data-link][data-model]`：SVG 里的网格和刻度、另外两层的读回 `path.kvt__other`、当前前缀长度的竖线 `line.kvt__now`、重算 `g.kvt__re[data-hl="recompute"]`、读回 `g.kvt__load[data-hl="load"]`（各有透明的 `path.kvt__hit`、`path.kvt__curve` 和 `circle.kvt__dot`）、交点在 1K 到 128K 之间时 `g.kvt__cross[data-hl="cross"]`；下面 `div.kvt__read` 的三个 `p.kvt__row`，数字在 `b[data-v="load"]`、`b[data-v="re"]`、`b[data-v="faster"]`、`b[data-v="cross"]`），默认导出 `KvTierExplorer`（三个滑块：前缀长度、KV 存在、模型）。
  - 联动 key：`recompute`（重算的线、它上面的点和重算那一行）、`load`（读回的线、它上面的点和读回那一行）、`cross`（交点和交点那一行；没有交点时这一行不带 key）。Task 6 的 `kv_tiered_cache.py` 三个都用。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/kv-tiered-cache.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { KvTierPlot } from '../../src/components/viz/KvTierExplorer';
import { prefillOne } from '../../src/lib/prefill-decode';
import { crossover, fmtDur, fmtTokens, KT, KT_LINKS, KT_MODELS, KT_X_TICKS, KT_Y_TICKS, ktX, ktY, kvPerToken, loadTime, recomputeTime } from '../../src/lib/kv-tiered-cache';

const [HOST, RDMA, DISK] = KT_LINKS;
const [GQA, MHA] = KT_MODELS;
const v = (html: string, key: string) => html.match(new RegExp(`data-v="${key}">([^<]*)<`))?.[1];
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('kv-tiered-cache data', () => {
  it('KV per token: 128 KiB with 8 KV heads, 512 KiB with 32', () => {
    expect(KT_MODELS.map(kvPerToken)).toEqual([131072, 524288]);
  });
  it('loading is bytes over bandwidth: 16K tokens of the GQA model from the disk take 0.537 s, from host memory 67.1 ms', () => {
    expect(loadTime(16384, DISK, GQA)).toBeCloseTo(0.536870912, 9);
    expect(loadTime(16384, HOST, GQA)).toBeCloseTo(0.067108864, 9);
    expect(loadTime(16384, RDMA, MHA)).toBeCloseTo(0.687194767, 8);
  });
  it('recomputing the GQA model is the TTFT of prefill-decode; the MHA model only writes more KV and stays compute bound', () => {
    for (const T of [1024, 16384, 131072]) {
      expect(recomputeTime(T, GQA)).toBe(prefillOne(T).ttft);
      expect(recomputeTime(T, MHA)).toBe(recomputeTime(T, GQA));
    }
    expect(recomputeTime(16384, GQA)).toBeCloseTo(0.55421, 4);
  });
  it('a short prefix recomputes at the weight read and the KV write, so there the MHA model takes longer', () => {
    expect(recomputeTime(16, GQA)).toBeCloseTo(16e9 / 4e12 + (16 * 131072) / 4e12, 12);
    expect(recomputeTime(16, MHA) - recomputeTime(16, GQA)).toBeCloseTo((16 * (524288 - 131072)) / 4e12, 12);
  });
  it('recompute over load grows with the prefix length for every model and link', () => {
    for (const m of KT_MODELS)
      for (const l of KT_LINKS) {
        const r = KT_X_TICKS.map((T) => recomputeTime(T, m) / loadTime(T, l, m));
        for (let i = 1; i < r.length; i++) expect(r[i]).toBeGreaterThan(r[i - 1]);
      }
  });
  it('crossover: only the disk for GQA (about 13,964 tokens) and RDMA and the disk for MHA; host memory always loads faster', () => {
    expect(KT_MODELS.map((m) => KT_LINKS.map((l) => crossover(l, m)?.toFixed(1) ?? null))).toEqual([
      [null, null, '13963.8'],
      [null, '34963.8', '238963.8'],
    ]);
    // 交点上两边一样快，往两边各走一点，快慢就换过来
    for (const [l, m] of [[DISK, GQA], [RDMA, MHA]] as const) {
      const x = crossover(l, m)!;
      expect(loadTime(x, l, m)).toBeCloseTo(recomputeTime(x, m), 9);
      expect(loadTime(x * 0.9, l, m)).toBeGreaterThan(recomputeTime(x * 0.9, m));
      expect(loadTime(x * 1.1, l, m)).toBeLessThan(recomputeTime(x * 1.1, m));
    }
  });
  it('formats: tokens in K, durations in 毫秒 below a second', () => {
    expect([1024, 16384, 13963.8, 131072].map(fmtTokens)).toEqual(['1K', '16K', '13.6K', '128K']);
    expect([0.0042, 0.5369, 2.5].map(fmtDur)).toEqual(['4.2 毫秒', '536.9 毫秒', '2.50 秒']);
  });
  it('the geometry fits: every curve inside the plot for every model and link, the ticks on the axes', () => {
    for (const m of KT_MODELS)
      for (const T of KT_X_TICKS) {
        for (const s of [recomputeTime(T, m), ...KT_LINKS.map((l) => loadTime(T, l, m))]) {
          expect(ktY(s)).toBeGreaterThanOrEqual(KT.Y1);
          expect(ktY(s)).toBeLessThanOrEqual(KT.Y0);
        }
      }
    expect(ktX(KT_X_TICKS[0])).toBe(KT.X0);
    expect(ktX(KT_X_TICKS[7])).toBe(KT.X1);
    expect(ktY(KT_Y_TICKS[0])).toBeCloseTo(KT.Y0, 9);
    expect(ktY(KT_Y_TICKS[5])).toBeCloseTo(KT.Y1, 9);
  });
});

describe('KvTierPlot', () => {
  it('the default: 16K tokens of the GQA model from the disk load faster than they recompute, past the crossover', () => {
    const html = renderToStaticMarkup(<KvTierPlot T={16384} link={DISK} model={GQA} />);
    expect([v(html, 'load'), v(html, 're'), v(html, 'faster'), v(html, 'cross')]).toEqual(['536.9 毫秒', '554.2 毫秒', '读回更快', '13.6K']);
    expect(count(html, /class="kvt__cross"/g)).toBe(1);
    expect(count(html, /class="kvt__other"/g)).toBe(2);
    expect(count(html, /data-hl="cross"/g)).toBe(2);
    expect(html).toContain('读回：16K × 128 KiB ÷ 4 GB/s = ');
    expect(html).not.toContain('<!-- -->');
  });
  it('a short prefix from the disk recomputes faster', () => {
    const html = renderToStaticMarkup(<KvTierPlot T={4096} link={DISK} model={GQA} />);
    expect([v(html, 'load'), v(html, 're'), v(html, 'faster')]).toEqual(['134.2 毫秒', '116.6 毫秒', '重算更快']);
  });
  it('host memory has no crossover: no marker, no cross key, and the readout says loading always wins', () => {
    const html = renderToStaticMarkup(<KvTierPlot T={131072} link={HOST} model={MHA} />);
    expect(count(html, /class="kvt__cross"/g)).toBe(0);
    expect(count(html, /data-hl="cross"/g)).toBe(0);
    expect(v(html, 'cross')).toBe('多长都是读回快');
    expect(v(html, 'faster')).toBe('读回更快');
  });
  it('a crossover beyond 128K is named in the readout but not drawn', () => {
    const html = renderToStaticMarkup(<KvTierPlot T={131072} link={DISK} model={MHA} />);
    expect(v(html, 'cross')).toBe('233.4K');
    expect(count(html, /class="kvt__cross"/g)).toBe(0);
    expect(v(html, 'faster')).toBe('重算更快');
    expect(html).not.toContain('<!-- -->');
  });
  it('links: the recompute curve and its readout under recompute, the load curve and its readout under load', () => {
    const html = renderToStaticMarkup(<KvTierPlot T={16384} link={RDMA} model={MHA} />);
    expect(count(html, /data-hl="recompute"/g)).toBe(2);
    expect(count(html, /data-hl="load"/g)).toBe(2);
    expect(html).toContain(`viewBox="0 0 ${KT.W} ${KT.H}"`);
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/kv-tiered-cache.test.tsx`
Expected：`Test Files  1 failed (1)`，`Error: Cannot find module '../../src/components/viz/KvTierExplorer'`（或 `../../src/lib/kv-tiered-cache`）。

- [ ] **Step 3: 两条曲线和交点**

新建 `src/lib/kv-tiered-cache.ts`：

```ts
/**
 * kv-tiered-cache「图示」：一段已经算过的前缀，KV 存在显存之外的一层里；再来的请求是把它读回显存，还是重新 prefill？（示意）
 * 重算的时间照 prefill-decode 的模型和假设的 GPU（4 TB/s、600 TFLOPs/s）：线性层和 attention 各取读写和计算的较大者；
 * 读回的时间 = 前缀的 token 数 × 每个 token 的 KV 字节数 ÷ 这一层到显存的带宽。三种带宽都是假设的。
 */
import { attnFlops, HW, MODEL, weightBytes } from './prefill-decode';

export interface KtLink {
  key: 'host' | 'rdma' | 'disk';
  label: string;
  /** 字节 / 秒 */
  bw: number;
}
export const KT_LINKS: readonly KtLink[] = [
  { key: 'host', label: '主机内存（PCIe）', bw: 32e9 },
  { key: 'rdma', label: '别的机器（RDMA）', bw: 12.5e9 },
  { key: 'disk', label: '本地固态硬盘', bw: 4e9 },
];

export interface KtModel {
  key: 'gqa' | 'mha';
  label: string;
  kvHeads: number;
}
export const KT_MODELS: readonly KtModel[] = [
  { key: 'gqa', label: 'GQA，8 个 KV head', kvHeads: 8 },
  { key: 'mha', label: 'MHA，32 个 KV head', kvHeads: 32 },
];

/** 每个 token 的 KV 字节数：K、V 两份 × 层数 × KV head 数 × head 维度 × 每个数的字节数 */
export const kvPerToken = (m: KtModel): number => 2 * MODEL.layers * m.kvHeads * MODEL.headDim * MODEL.bytesPerValue;

/** 把 T 个 token 的 KV 从这一层读回显存（秒） */
export const loadTime = (T: number, link: KtLink, m: KtModel): number => (T * kvPerToken(m)) / link.bw;

/** 重新 prefill 这 T 个 token（秒）：和 prefill-decode 的 prefillOne 一样，只是 KV 的字节数按这个模型算 */
export function recomputeTime(T: number, m: KtModel): number {
  const linear = Math.max(weightBytes() / HW.bandwidth, (2 * MODEL.params * T) / HW.peak);
  const attn = Math.max((T * kvPerToken(m)) / HW.bandwidth, (attnFlops(1) * T * (T + 1)) / 2 / HW.peak);
  return linear + attn;
}

/**
 * 读回和重算一样快的前缀长度（token 数，可以不是整数）；读回每个 token 都比重算的线性层快时没有交点，返回 null。
 * 前缀超过几百个 token 时两部分都受算力限制：T·m/B = 2PT/F + a·T(T+1)/(2F)，解出 T = 2F(m/B − 2P/F)/a − 1。
 */
export function crossover(link: KtLink, m: KtModel): number | null {
  const perToken = kvPerToken(m) / link.bw - (2 * MODEL.params) / HW.peak;
  if (perToken <= 0) return null;
  return (2 * HW.peak * perToken) / attnFlops(1) - 1;
}

/** 滑块：前缀长度 1K 到 128K（2 的幂）、三种带宽、两种模型 */
export const KT_T = { min: 10, max: 17, initial: 14 } as const;
export const KT_L = { min: 0, max: 2, initial: 2 } as const;
export const KT_M = { min: 0, max: 1, initial: 0 } as const;

/** 读数里的 token 数：1024 的整数倍写成 16K，否则保留一位小数 */
export const fmtTokens = (T: number): string => (T % 1024 === 0 ? `${T / 1024}K` : `${(T / 1024).toFixed(1)}K`);
/** 读数里的时间：不到 1 秒写毫秒（一位小数），否则写秒（两位小数） */
export const fmtDur = (s: number): string => (s >= 1 ? `${s.toFixed(2)} 秒` : `${(s * 1e3).toFixed(1)} 毫秒`);

/** 几何（viewBox 300 × 168）：横轴 log₂ T 从 10 到 17，纵轴 log₁₀ 秒从 −3（1 毫秒）到 2（100 秒）；Y0 是横轴所在的 y，Y1 是图的顶；X1 右边留 14，放得下居中的「128K」 */
export const KT = { W: 300, H: 168, X0: 46, X1: 286, Y0: 140, Y1: 8, LOG_T0: 10, LOG_T1: 17, LOG_S0: -3, LOG_S1: 2 } as const;
export const ktX = (T: number): number => KT.X0 + ((Math.log2(T) - KT.LOG_T0) / (KT.LOG_T1 - KT.LOG_T0)) * (KT.X1 - KT.X0);
export const ktY = (s: number): number => KT.Y0 - ((Math.log10(s) - KT.LOG_S0) / (KT.LOG_S1 - KT.LOG_S0)) * (KT.Y0 - KT.Y1);
export const KT_X_TICKS = [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072];
export const KT_Y_TICKS = [0.001, 0.01, 0.1, 1, 10, 100];
/** 一条曲线：横轴上取 57 个点（log₂ T 每步 1/8） */
export function ktPath(f: (T: number) => number): string {
  const pts: string[] = [];
  for (let i = 0; i <= 56; i++) {
    const T = 2 ** (KT.LOG_T0 + i / 8);
    pts.push(`${i === 0 ? 'M' : 'L'}${ktX(T).toFixed(2)},${ktY(f(T)).toFixed(2)}`);
  }
  return pts.join(' ');
}
```

重算直接用 prefill-decode 的模型（8a 的 `prefillOne`）：线性层和 attention 各取读写和计算的较大者，只是 attention 写 KV 的字节数按这个模型的 KV head 数算。两个模型都按 80 亿参数、32 层、hidden 4096、head 维度 128、BF16，只有 KV head 的个数不同（MHA 那个是假设的，不对应哪一款）；KV head 多了，attention 的计算不变（query head 还是 32 个），所以 1K 以上两个模型重算一样快，只有不到 75 个 token 时写 KV 才比算 attention 慢。读回只算字节数除以带宽，不算延迟，也不和计算重叠（重叠在 Task 6 的正文讲）。三个带宽都是假设的：主机内存经 PCIe 32 GB/s、经 RDMA 从别的机器 12.5 GB/s、本地固态硬盘 4 GB/s。

前缀超过几百个 token 时，重算的线性层和 attention 都受算力限制：$T m / B = 2PT/F + aT(T+1)/(2F)$，两边除以 $T$ 解出 $T = 2F(m/B - 2P/F)/a - 1$（$m$ 是每个 token 的 KV 字节数，$B$ 是这一层的带宽，$P$ 是参数量，$F$ 是算力，$a$ 是 `attnFlops(1)`）。$m/B \le 2P/F$ 时每个 token 读回都比重算的线性层快，没有交点：GQA 从主机内存（每个 token 4.1 微秒对 26.7 微秒）和经 RDMA（10.5 微秒）、MHA 从主机内存（16.4 微秒）。有交点的三格：GQA 从固态硬盘 13963.8 个 token，MHA 经 RDMA 34963.8、从固态硬盘 238963.8（在图外，读数里照写）。

- [ ] **Step 4: 组件**

新建 `src/components/viz/KvTierExplorer.tsx`：

```tsx
import {
  crossover,
  fmtDur,
  fmtTokens,
  KT,
  KT_L,
  KT_LINKS,
  KT_M,
  KT_MODELS,
  KT_T,
  KT_X_TICKS,
  KT_Y_TICKS,
  ktPath,
  ktX,
  ktY,
  kvPerToken,
  loadTime,
  recomputeTime,
  type KtLink,
  type KtModel,
} from '../../lib/kv-tiered-cache';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  /** 前缀的 token 数 */
  T: number;
  link: KtLink;
  model: KtModel;
}

const fmtTick = (s: number): string => (s >= 1 ? `${s} 秒` : `${s * 1e3} 毫秒`);

/**
 * 横轴是前缀长度（对数轴，1K 到 128K），纵轴是时间（对数轴）。主色实线是重新 prefill；警示色虚线是从选中的那一层读回，
 * 另外两层的读回画成淡色的细线。竖线和两个圆点标出当前的前缀长度；空心圆是读回和重算一样快的交点（在横轴范围里才画）。
 * 联动 key：recompute（重算的曲线、它上面的点和重算那一行读数）、load（读回的曲线、它上面的点和读回那一行读数）、cross（交点和交点那一行读数）。
 */
export function KvTierPlot({ T, link, model }: Props) {
  const load = loadTime(T, link, model);
  const re = recomputeTime(T, model);
  const cross = crossover(link, model);
  const inRange = cross !== null && cross >= 2 ** KT_T.min && cross <= 2 ** KT_T.max;
  const x = ktX(T);
  const faster = load < re ? '读回更快' : '重算更快';
  return (
    <div className="kvt" data-link={link.key} data-model={model.key}>
      <Board width={KT.W} height={KT.H} label={`${model.label}，前缀 ${fmtTokens(T)} 个 token，从${link.label}读回 ${fmtDur(load)}，重算 ${fmtDur(re)}，${faster}`}>
        {KT_Y_TICKS.map((t) => (
          <g key={`y${t}`}>
            <line className="kvt__grid" x1={KT.X0} y1={ktY(t)} x2={KT.X1} y2={ktY(t)} />
            <text className="kvt__tick" x={KT.X0 - 3} y={ktY(t) + 3} textAnchor="end">
              {fmtTick(t)}
            </text>
          </g>
        ))}
        {KT_X_TICKS.map((t) => (
          <text key={`x${t}`} className="kvt__tick" x={ktX(t)} y={KT.Y0 + 11} textAnchor="middle">
            {fmtTokens(t)}
          </text>
        ))}
        <line className="kvt__axis" x1={KT.X0} y1={KT.Y0} x2={KT.X1} y2={KT.Y0} />
        <line className="kvt__axis" x1={KT.X0} y1={KT.Y0} x2={KT.X0} y2={KT.Y1} />
        <text className="kvt__tick" x={KT.X1} y={KT.Y0 + 22} textAnchor="end">
          前缀长度（token，对数轴）
        </text>
        {KT_LINKS.filter((l) => l.key !== link.key).map((l) => (
          <path key={l.key} className="kvt__other" data-link={l.key} d={ktPath((t) => loadTime(t, l, model))} />
        ))}
        <line className="kvt__now" x1={x} y1={KT.Y0} x2={x} y2={KT.Y1} />
        <g className="kvt__re" data-hl="recompute">
          <path className="kvt__hit" d={ktPath((t) => recomputeTime(t, model))} />
          <path className="kvt__curve" d={ktPath((t) => recomputeTime(t, model))} />
          <circle className="kvt__dot" cx={x} cy={ktY(re)} r={3} />
        </g>
        <g className="kvt__load" data-hl="load">
          <path className="kvt__hit" d={ktPath((t) => loadTime(t, link, model))} />
          <path className="kvt__curve" d={ktPath((t) => loadTime(t, link, model))} />
          <circle className="kvt__dot" cx={x} cy={ktY(load)} r={3} />
        </g>
        {inRange && (
          <g className="kvt__cross" data-hl="cross">
            <circle cx={ktX(cross)} cy={ktY(loadTime(cross, link, model))} r={4} />
          </g>
        )}
      </Board>
      <div className="kvt__read mono">
        <p className="kvt__row" data-hl="load">
          {`读回：${fmtTokens(T)} × ${kvPerToken(model) / 1024} KiB ÷ ${link.bw / 1e9} GB/s = `}
          <b data-v="load">{fmtDur(load)}</b>
        </p>
        <p className="kvt__row" data-hl="recompute">
          {'重算：'}
          <b data-v="re">{fmtDur(re)}</b>
          {'，'}
          <b data-v="faster">{faster}</b>
        </p>
        <p className="kvt__row" data-hl={cross === null ? undefined : 'cross'}>
          {cross === null ? (
            <>
              {'没有交点：'}
              <b data-v="cross">多长都是读回快</b>
            </>
          ) : (
            <>
              {'交点约 '}
              <b data-v="cross">{fmtTokens(cross)}</b>
              {' token：短的重算快，长的读回快'}
            </>
          )}
        </p>
      </div>
    </div>
  );
}

/** 拖动前缀长度、选 KV 存在哪一层、选模型，看读回和重算哪个快（kv-tiered-cache 页「图示」） */
export default function KvTierExplorer() {
  return (
    <Explorable
      label="一段算过的前缀，KV 存在显存之外：拖动前缀长度、选存在哪一层和哪个模型，看读回显存和重新 prefill 各要多久"
      params={[
        { key: 't', label: '前缀长度', min: KT_T.min, max: KT_T.max, initial: KT_T.initial, format: (v) => fmtTokens(2 ** v) },
        { key: 'l', label: 'KV 存在', min: KT_L.min, max: KT_L.max, initial: KT_L.initial, format: (v) => KT_LINKS[v].label },
        { key: 'm', label: '模型', min: KT_M.min, max: KT_M.max, initial: KT_M.initial, format: (v) => KT_MODELS[v].label },
      ]}
    >
      {({ t, l, m }) => (
        <>
          <KvTierPlot T={2 ** t} link={KT_LINKS[l]} model={KT_MODELS[m]} />
          <p className="kvt__note">
            {'主色实线是重新 prefill，警示色虚线是从选中的那一层读回，灰色细虚线是另外两层，竖的点线是当前的前缀长度，空心圆是两条线的交点。示意：重算按「Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT」那一页的模型和假设的 GPU（显存带宽 4 TB/s、BF16 算力 600 TFLOPs/s）算，两个模型都按 80 亿参数、32 层、head 维度 128、BF16，只有 KV head 的个数不同；三种读回的带宽都是假设的（主机内存经 PCIe 32 GB/s、经 RDMA 从别的机器 12.5 GB/s、本地固态硬盘 4 GB/s），不算延迟、不和计算重叠。'}
          </p>
        </>
      )}
    </Explorable>
  );
}
```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/kv-tiered-cache.test.tsx`
Expected：`Tests  13 passed (13)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- KvTierExplorer（kv-tiered-cache 的「图示」：前缀的 KV 从显存之外读回，还是重新 prefill） ---------- */
.kvt .viz-svg { max-width: 520px; margin-inline: auto; }
.kvt__grid { stroke: var(--border); stroke-width: 1; }
.kvt__axis { stroke: var(--viz-muted); stroke-width: 1; }
.viz-svg .kvt__tick { font-size: 8.5px; fill: var(--text-2); }
.kvt__now { stroke: var(--viz-muted); stroke-width: 1; stroke-dasharray: 1 3; }
.kvt__curve { fill: none; stroke-width: 2; }
.kvt__re .kvt__curve { stroke: var(--accent); }
.kvt__load .kvt__curve { stroke: var(--warn-text); stroke-dasharray: 5 3; }
/* 另外两层的读回：淡色细线，只作参照 */
.kvt__other { fill: none; stroke: var(--viz-muted); stroke-width: 1; stroke-opacity: 0.6; stroke-dasharray: 2 2; }
.kvt__dot { stroke: var(--surface); stroke-width: 1.2; }
.kvt__re .kvt__dot { fill: var(--accent); }
.kvt__load .kvt__dot { fill: var(--warn-text); }
.kvt__cross circle { fill: var(--surface); stroke: var(--text); stroke-width: 1.5; }
/* 曲线外面的透明命中层，指针落得上去 */
.viz-svg .kvt__hit, .viz-svg [data-hl-on] .kvt__hit { fill: none; stroke: transparent; stroke-width: 10px; }
.kvt__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.kvt__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.kvt__read b { color: var(--accent); }
.kvt__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
.kvt__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
/* 「KV 存在」「模型」两个滑块的取值是一段文字，比默认的 4.5em 宽 */
.viz-explorable:has(.kvt) .viz-slider { grid-template-columns: auto minmax(0, 1fr) 11em; }
@media (max-width: 600px) {
  .viz-explorable:has(.kvt) .viz-slider { grid-template-columns: minmax(0, 1fr) auto; }
}
```

读回的线用警示色虚线（`--warn-text`），和主色实线的重算一眼分得开；另外两层是灰色细虚线，只作参照，不链代码。两条主线外面各有一条 10px 宽的透明命中线（`kvt__hit`，照 paged-attention 的 `pkx__hit`），线只有 2px 宽，鼠标落在线旁边也算指着它。「KV 存在」「模型」两个滑块的取值是一段文字（最长的是「MHA，32 个 KV head」），默认的 4.5em 放不下，照 prefill-decode 的 `pfx` 改成 11em（取值用的是等宽粗体，一个汉字 1em、一个字母约 0.6em，「MHA，32 个 KV head」约 10.4em）；手机上取值换到标签那一行（`.viz-slider` 在 600px 以下的默认布局）。本计划不加新的文字和背景组合，`tests/unit/contrast.test.ts` 不用改。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/kv-tiered-cache.test.tsx`，看到失败后恢复（先 `cp src/lib/kv-tiered-cache.ts .superpowers/sdd/8b-logs/kv-tiered-cache.ts.bak`、`cp src/components/viz/KvTierExplorer.tsx .superpowers/sdd/8b-logs/KvTierExplorer.tsx.bak`，看完 `cp` 回来，再 `cmp` 确认一样）：
1. 每个 token 的 KV 少算了 K、V 两份：`2 * MODEL.layers * m.kvHeads` 改成 `MODEL.layers * m.kvHeads`：`7 failed`。
2. 重算的线性层只看计算：`Math.max(weightBytes() / HW.bandwidth, (2 * MODEL.params * T) / HW.peak)` 改成 `(2 * MODEL.params * T) / HW.peak`：`1 failed`。
3. 重算的 attention 只看计算：`Math.max((T * kvPerToken(m)) / HW.bandwidth, (attnFlops(1) * T * (T + 1)) / 2 / HW.peak)` 改成 `(attnFlops(1) * T * (T + 1)) / 2 / HW.peak`：`1 failed`。
4. 没有交点时也算出一个（负的）交点：删掉 `  if (perToken <= 0) return null;` 这一行：`2 failed`。
5. 交点少减 1：`/ attnFlops(1) - 1;` 改成 `/ attnFlops(1);`：`1 failed`。
6. 半秒以上就写成秒：`s >= 1 ?` 改成 `s > 0.5 ?`：`2 failed`。
7. （组件）交点在 128K 以外也画：`{inRange && (` 改成 `{cross !== null && (`：`1 failed`。
8. （组件）没有交点时那一行也链 `cross`：`data-hl={cross === null ? undefined : 'cross'}` 改成 `data-hl="cross"`：`1 failed`。
9. （组件）快慢判反：`load < re ? '读回更快' : '重算更快'` 改成 `load > re ? '读回更快' : '重算更快'`：`4 failed`。

第 1 到 5 条在 Task 6 的 Python 一侧有对应的错误，那边的测试也抓得住（两边是同一套公式、同样的数）。

- [ ] **Step 8: README**

`README.md`，图组件清单，在 `MlpBackpropStepper` 那一条前面（Task 3 加的 `RadixCacheStepper` 那一条后面）：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `KvTierExplorer`（kv-tiered-cache，`client:visible`）：Explorable，滑块是前缀长度（1K 到 128K，按 2 的幂）、KV 存在哪一层（主机内存经 PCIe 32 GB/s、经 RDMA 从别的机器 12.5 GB/s、本地固态硬盘 4 GB/s，都是假设的带宽）和模型（GQA 8 个 KV head、MHA 32 个 KV head，都按 prefill-decode 的 8B 模型算，每个 token 的 KV 是 128 KiB 和 512 KiB）。对数轴上画两条线：主色实线是重新 prefill 这段前缀的时间（照 prefill-decode 的 `prefillOne`：线性层和 attention 各取读写和计算的较大者，假设的 GPU 4 TB/s、600 TFLOPs/s），警示色虚线是从选中的那一层读回的时间（字节数 ÷ 带宽，不算延迟、不和计算重叠），另外两层画成灰色细虚线；交点在 1K 到 128K 之间时画一个空心圆。重算的线性项和读回都和长度成正比，只有 attention 的平方项让长前缀更该读回：每个 token 读回比重算的线性层还快时没有交点（主机内存，以及 GQA 经 RDMA），否则交点是 T = 2F(m/B − 2P/F)/a − 1（GQA 从固态硬盘约 13.6K，MHA 经 RDMA 约 34.1K、从固态硬盘约 233.4K，最后一个在图外）。读数是读回的算式和时间、重算的时间和哪个快、交点。联动 key：`recompute`（重算的线和它上面的点、重算那一行）、`load`（读回的线和它上面的点、读回那一行）、`cross`（交点和交点那一行）。数据和几何在 `src/lib/kv-tiered-cache.ts`，和 `solutions/inference/kv_tiered_cache.py` 的 `load_time`、`recompute_time`、`crossover` 是同一套公式
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  90 passed (90)`、`Tests  682 passed (682)`；pytest `464 passed`；`67 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`875 passed`、`11 skipped`（这个任务只加单元测试）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/kv-tiered-cache.ts src/components/viz/KvTierExplorer.tsx tests/unit/kv-tiered-cache.test.tsx src/styles/viz.css README.md
git commit -m "feat: KvTierExplorer for kv-tiered-cache (a prefix whose KV sits outside GPU memory, on the prefill-decode model and an assumed GPU: the time to load it back from host memory, another machine over RDMA or a local solid-state drive at assumed bandwidths against the time to prefill it again, for a GQA and an MHA preset, on log axes with the crossover where recomputing stops being faster)"
```

---

### Task 6: kv-tiered-cache 知识点（读回还是重算的代价模型和分层缓存的纯 Python 解法 + 页面 + E2E），inference 模块的第六页；登记 `RDMA`；从 paged-attention、prefix-caching 指过来

**推荐模型：** standard（内容照抄；已有的页只加一句和 `related`）

**Files:**
- Create: `solutions/inference/kv_tiered_cache.py`、`solutions/inference/test_kv_tiered_cache.py`、`tests/e2e/kv-tiered-cache.spec.ts`、`src/content/topics/inference/kv-tiered-cache.mdx`
- Modify: `src/data/glossary.ts`（`RDMA`）、`src/content/topics/inference/paged-attention.mdx`（一句和 `related`，8a 的页）、`src/content/topics/inference/prefix-caching.mdx`（一句和 `related`，Task 4 的页）、`tests/e2e/paged-attention.spec.ts`（8a 的 spec）、`tests/e2e/prefix-caching.spec.ts`（Task 4 的 spec）、`README.md`（联动 key、现有的解法）

**Interfaces:**
- Consumes：Task 5 的 `KvTierExplorer`（`client:visible`）和它的联动 key `recompute`、`load`、`cross`；`AnnotatedCode`、`Callout`；Task 4 的 prefix-caching 页和它的 spec。
- Produces：
  - `kv_bytes_per_token(layers, kv_heads, head_dim, bytes_per_value=2)`、`load_time(tokens, kv_per_token, bandwidth)`、`recompute_time(tokens, params, hidden, layers, kv_per_token, peak, hbm_bw, bytes_per_value=2)`、`crossover(kv_per_token, bandwidth, params, hidden, layers, peak)`（没有交点时 `None`）、`TieredCache(capacities)`（`put(key, tokens, tier=0)`、`get(key)` → 在第几层或 `None`、`tiers` 是每层一个 `OrderedDict`）。纯 Python，不 import 别的解法。
  - 页面 `inference/kv-tiered-cache`（标题「KV 分层缓存与卸载：显存、主机内存与固态硬盘」），题目 id：`kv-tier-why`（概念）、`kv-tier-compare`（对比）、`kv-tier-overlap`（概念）、`kv-tier-policy`（开放）、`kv-tier-calc`（计算）。`related: [paged-attention, prefix-caching]`（Task 8 加 pd-disaggregation）。
  - 缩写表的 `RDMA`（`topic: 'kv-tiered-cache'`；Task 8 的 pd-disaggregation 也用）。
  - `@hl` 行：`load`（`load_time` 的 return）、`recompute`（`recompute_time` 里 attention 那一项）、`cross`（`crossover` 的 return）。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/inference/test_kv_tiered_cache.py`：

```python
import pytest

from kv_tiered_cache import TieredCache, crossover, kv_bytes_per_token, load_time, recompute_time

# kv-tiered-cache 页的图：8B 的稠密模型（32 层、hidden 4096、head 维度 128、BF16），假设的 GPU 4 TB/s、600 TFLOPs/s
P, H, L, F, HBM = 8e9, 4096, 32, 600e12, 4e12
GQA, MHA = kv_bytes_per_token(32, 8, 128), kv_bytes_per_token(32, 32, 128)
HOST, RDMA, DISK = 32e9, 12.5e9, 4e9


def re(T, m=GQA):
    return recompute_time(T, P, H, L, m, F, HBM)


def test_kv_bytes_per_token():
    assert (GQA, MHA) == (131072, 524288)
    assert kv_bytes_per_token(32, 8, 128, bytes_per_value=1) == 65536


def test_load_is_bytes_over_bandwidth():
    assert load_time(16384, GQA, DISK) == pytest.approx(0.536870912)
    assert load_time(16384, GQA, HOST) == pytest.approx(0.067108864)


def test_recompute_takes_the_larger_of_memory_and_compute_on_both_sides():
    # 16 个 token：线性层受读权重限制（4 毫秒），attention 受写 KV 限制，MHA 的 KV 多 4 倍
    assert re(16) == pytest.approx(16e9 / HBM + 16 * GQA / HBM, rel=1e-12)
    assert re(16, MHA) - re(16) == pytest.approx(16 * (MHA - GQA) / HBM, rel=1e-9)
    # 16K 个 token：两部分都受算力限制，MHA 和 GQA 一样
    assert re(16384) == pytest.approx(2 * P * 16384 / F + 4 * H * L * 16384 * 16385 / 2 / F, rel=1e-12)
    assert re(16384) == pytest.approx(0.554195, rel=1e-6)
    assert re(16384, MHA) == re(16384)
    # 权重换成 1 字节：小前缀读权重的时间减半
    assert recompute_time(16, P, H, L, GQA, F, HBM, bytes_per_value=1) == pytest.approx(8e9 / HBM + 16 * GQA / HBM, rel=1e-12)



def test_recompute_over_load_grows_with_the_prefix_length():
    # 线性层两边都和长度成正比，只有 attention 的平方项让比值变大：前缀越长越该读回
    for m in (GQA, MHA):
        for b in (HOST, RDMA, DISK):
            r = [re(T, m) / load_time(T, m, b) for T in (1024, 4096, 16384, 65536, 131072)]
            assert all(x < y for x, y in zip(r, r[1:]))


def test_crossover():
    cross = {(m, b): crossover(m, b, P, H, L, F) for m in (GQA, MHA) for b in (HOST, RDMA, DISK)}
    assert [None if x is None else round(x, 1) for x in cross.values()] == [None, None, 13963.8, None, 34963.8, 238963.8]
    for m, b in [(GQA, DISK), (MHA, RDMA)]:
        x = cross[(m, b)]
        assert load_time(x, m, b) == pytest.approx(re(x, m), rel=1e-9)
        assert load_time(0.9 * x, m, b) > re(0.9 * x, m)
        assert load_time(1.1 * x, m, b) < re(1.1 * x, m)
    # 没有交点的一格：多长都是读回快
    assert all(load_time(T, GQA, HOST) < re(T) for T in (1024, 16384, 131072))


def test_full_tiers_push_the_least_recently_used_down_and_the_last_tier_drops():
    c = TieredCache([4, 4, 4])
    for k in "abcdef":
        c.put(k, 2)
    assert [list(t) for t in c.tiers] == [["e", "f"], ["c", "d"], ["a", "b"]]
    c.put("g", 2)
    assert [list(t) for t in c.tiers] == [["f", "g"], ["d", "e"], ["b", "c"]]
    assert c.get("a") is None


def test_a_hit_returns_its_tier_and_moves_back_to_the_first():
    c = TieredCache([4, 4, 4])
    for k in "abcdef":
        c.put(k, 2)
    assert c.get("b") == 2
    # b 回到第 0 层，挤下 e；第 1 层满了，挤下 c；第 2 层只剩 a，接住 c
    assert [list(t) for t in c.tiers] == [["f", "b"], ["d", "e"], ["a", "c"]]
    assert c.get("f") == 0
    assert [list(t) for t in c.tiers] == [["b", "f"], ["d", "e"], ["a", "c"]]


def test_sizes_count_tokens_not_entries():
    c = TieredCache([4, 8])
    c.put("long", 3)
    c.put("short", 1)
    c.put("x", 2)
    assert [list(t) for t in c.tiers] == [["short", "x"], ["long"]]


def test_putting_a_key_again_makes_it_the_most_recent():
    c = TieredCache([4, 4])
    c.put("a", 2)
    c.put("b", 2)
    c.put("a", 2)
    c.put("c", 2)
    assert [list(t) for t in c.tiers] == [["a", "c"], ["b"]]
```

模型、GPU 和三个带宽和 Task 5 的 `KT_LINKS`、`KT_MODELS`、`prefill-decode.ts` 的 `MODEL`、`HW` 一样；默认读数（16K、GQA、固态硬盘）0.536871 秒和 0.554195 秒、三个交点和 Task 5 的单元测试比的是同一组数。重算的两个 `max` 两边都走到：16 个 token 时线性层受读权重限制、attention 受写 KV 限制，1K 以上两边都受算力限制；1 字节权重只在读权重的一边起作用。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/inference/test_kv_tiered_cache.py`
Expected：`1 error`，收集时 `ModuleNotFoundError: No module named 'kv_tiered_cache'`。

- [ ] **Step 3: 实现**

新建 `solutions/inference/kv_tiered_cache.py`：

```python
"""KV 分层缓存：一段算过的前缀，KV 存在显存之外的一层里，再来的请求是把它读回显存还是重新 prefill；
再加一个三层的缓存（比如显存、主机内存、固态硬盘），每层按最近使用排序，满了把最久没用的挪到下一层。纯 Python。
时间模型和 kv-tiered-cache 页的图一样：重算照 prefill-decode，线性层和 attention 各取读写和计算的较大者；
读回 = 字节数 ÷ 带宽，不算延迟，也不和计算重叠。"""
from collections import OrderedDict


# @region:main
def kv_bytes_per_token(layers, kv_heads, head_dim, bytes_per_value=2):
    # @step:1 每个 token 每层存 K、V 两个向量，各 kv_heads × head_dim 个数
    return 2 * layers * kv_heads * head_dim * bytes_per_value


def load_time(tokens, kv_per_token, bandwidth):
    # @step:2 读回：这段前缀的 KV 字节数除以这一层到显存的带宽
    return tokens * kv_per_token / bandwidth  # @hl:load


def recompute_time(tokens, params, hidden, layers, kv_per_token, peak, hbm_bw,
                   bytes_per_value=2):
    # @step:3 重算：线性层读一遍权重、每个 token 算 2·params 次；attention 里第 i 个 token 看 i 个 key
    linear = max(params * bytes_per_value / hbm_bw, 2 * params * tokens / peak)
    pairs = tokens * (tokens + 1) / 2
    attn = max(tokens * kv_per_token / hbm_bw, 4 * hidden * layers * pairs / peak)  # @hl:recompute
    return linear + attn


def crossover(kv_per_token, bandwidth, params, hidden, layers, peak):
    # @step:4 前缀超过几百个 token 时两部分都受算力限制：T·m/B = 2PT/F + a·T(T+1)/(2F)，解出 T
    per_token = kv_per_token / bandwidth - 2 * params / peak
    # ⚠️ 每个 token 读回都比重算的线性层快时，前缀多长都是读回快，没有交点
    if per_token <= 0:
        return None
    return 2 * peak * per_token / (4 * hidden * layers) - 1  # @hl:cross


class TieredCache:
    def __init__(self, capacities):
        # @step:5 每层的容量按 token 数算，排在前面的层更快；层内按最近使用排序，最久没用的在最前面
        self.capacities = list(capacities)
        self.tiers = [OrderedDict() for _ in self.capacities]

    def put(self, key, tokens, tier=0):
        self.tiers[tier][key] = tokens
        self.tiers[tier].move_to_end(key)
        while sum(self.tiers[tier].values()) > self.capacities[tier]:
            old, n = self.tiers[tier].popitem(last=False)
            # 💡 挤出来的前缀不丢，挪到下一层；最后一层也满了才真正丢掉
            if tier + 1 < len(self.tiers):
                self.put(old, n, tier + 1)

    def get(self, key):
        # @step:6 从快到慢逐层找；找到就返回在第几层，再放回第 0 层（刚用过，最热）；都没有返回 None
        for i, tier in enumerate(self.tiers):
            if key in tier:
                self.put(key, tier.pop(key))
                return i
        return None
# @endregion
```

前四个函数和 Task 5 的 `kvPerToken`、`loadTime`、`recomputeTime`、`crossover` 是同一套公式（TS 一侧重算直接用 8a 的 `prefillOne`）。`recompute_time` 的签名折成两行，1280 宽时 AnnotatedCode 不滚动（最长的一行 98 列会滚动 44px）。`TieredCache` 的每一层是一个 `OrderedDict`，最久没用的在最前面：`put` 放进一层后挤出最前面的，挪到下一层（递归地再挤），最后一层挤出来的就丢掉；`get` 从快到慢找，找到就从那一层拿出来放回第 0 层。

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm run test:py -- solutions/inference/test_kv_tiered_cache.py`
Expected：`9 passed`。

Run: `npm run test:py`
Expected：`473 passed`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

先执行 `find solutions -name __pycache__ -prune -exec rm -rf {} +`。改之前 `cp solutions/inference/kv_tiered_cache.py .superpowers/sdd/8b-logs/kv_tiered_cache.py.bak`。每次只做一处改动（原文在文件里恰好出现一次），跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/inference/test_kv_tiered_cache.py -o addopts=`，看完 `cp .superpowers/sdd/8b-logs/kv_tiered_cache.py.bak solutions/inference/kv_tiered_cache.py` 改回去：
1. KV 只算一份：把 `return 2 * layers * kv_heads * head_dim * bytes_per_value` 改成 `return layers * kv_heads * head_dim * bytes_per_value`。Expected：`3 failed, 6 passed`（`test_kv_bytes_per_token`、`test_load_is_bytes_over_bandwidth`、`test_crossover`）。
2. 线性层只算计算：把 `linear = max(params * bytes_per_value / hbm_bw, 2 * params * tokens / peak)` 改成 `linear = 2 * params * tokens / peak`。Expected：`1 failed, 8 passed`（`test_recompute_takes_the_larger_of_memory_and_compute_on_both_sides`）。
3. attention 只算计算：把 `attn = max(tokens * kv_per_token / hbm_bw, 4 * hidden * layers * pairs / peak)` 改成 `attn = 4 * hidden * layers * pairs / peak`。Expected：`1 failed, 8 passed`（同上）。
4. causal 的对数少算对角线：把 `pairs = tokens * (tokens + 1) / 2` 改成 `pairs = tokens * tokens / 2`。Expected：`2 failed, 7 passed`（`test_recompute_takes_the_larger_of_memory_and_compute_on_both_sides`、`test_crossover`）。
5. 交点忘了减 1：把 `(4 * hidden * layers) - 1` 改成 `(4 * hidden * layers)`。Expected：`1 failed, 8 passed`（`test_crossover`）。
6. 不判断有没有交点：删掉 `    if per_token <= 0:` 和下一行 `        return None` 这两行。Expected：`1 failed, 8 passed`（`test_crossover`）。
7. 挤出最近用过的：把 `popitem(last=False)` 改成 `popitem(last=True)`。Expected：`4 failed, 5 passed`（`test_full_tiers_push_the_least_recently_used_down_and_the_last_tier_drops`、`test_a_hit_returns_its_tier_and_moves_back_to_the_first`、`test_sizes_count_tokens_not_entries`、`test_putting_a_key_again_makes_it_the_most_recent`）。
8. 挤出来的直接丢掉、不挪到下一层：删掉 `            if tier + 1 < len(self.tiers):` 和下一行 `                self.put(old, n, tier + 1)` 这两行。Expected：`4 failed, 5 passed`（同第 7 条）。
9. 命中以后留在原来那一层：把 `self.put(key, tier.pop(key))` 改成 `self.put(key, tier.pop(key), i)`。Expected：`1 failed, 8 passed`（`test_a_hit_returns_its_tier_and_moves_back_to_the_first`）。
10. 容量按条数算：把 `while sum(self.tiers[tier].values()) > self.capacities[tier]:` 改成 `while len(self.tiers[tier]) > self.capacities[tier]:`。Expected：`4 failed, 5 passed`（同第 7 条）。
11. 再放一次不更新顺序：删掉 `        self.tiers[tier].move_to_end(key)` 这一行。Expected：`1 failed, 8 passed`（`test_putting_a_key_again_makes_it_the_most_recent`）。

第 1、2、3、5、6 条和 Task 5 的 TS 一侧是同一个错误，两边都抓得住；第 6 条就是 ⚠️ 注释说的那个错误，第 8 条是 💡 注释说的那一步。

恢复后 `cmp .superpowers/sdd/8b-logs/kv_tiered_cache.py.bak solutions/inference/kv_tiered_cache.py` 没有输出，再跑一次，`9 passed`。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/kv-tiered-cache.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'inference/kv-tiered-cache/';
const TITLE = 'KV 分层缓存与卸载：显存、主机内存与固态硬盘';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';

const readouts = async (fig: Locator, want: Record<string, string>) => {
  for (const [key, text] of Object.entries(want)) await expect(fig.locator(`[data-v="${key}"]`), key).toHaveText(text);
};
const press = async (fig: Locator, name: string, key: string, times = 1) => {
  const s = fig.getByRole('slider', { name, exact: true });
  await s.focus();
  for (let i = 0; i < times; i++) await s.press(key);
};

/** 指一条曲线：取曲线上靠左的一点（两条线在右边靠得近），往下挪 3px，落在 2px 宽的线外、10px 宽的透明命中线里；先确认这一点上最上面的是这条线的命中线 */
async function pointAtCurve(page: Page, hit: Locator, mobile: boolean, at = 0.12) {
  await hit.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  const xy = await hit.evaluate((el, f) => {
    const p = el as SVGPathElement;
    const q = p.getPointAtLength(p.getTotalLength() * f);
    const m = p.getScreenCTM()!;
    return { x: m.a * q.x + m.c * q.y + m.e, y: m.b * q.x + m.d * q.y + m.f + 3 };
  }, at);
  const top = await page.evaluate(({ x, y }) => {
    const el = document.elementFromPoint(x, y);
    return `${el?.getAttribute('class')} ${el?.closest('[data-hl]')?.getAttribute('data-hl')}`;
  }, xy);
  expect(top).toBe(`kvt__hit ${await hit.evaluate((el) => el.closest('[data-hl]')!.getAttribute('data-hl'))}`);
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}

test('the explorable: from the disk 16K tokens of the GQA model just load faster, host memory always does, and MHA moves the crossover right', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  const plot = fig.locator('.kvt');
  await expect(fig.getByRole('slider', { name: '前缀长度', exact: true })).toHaveAttribute('aria-valuetext', '16K');
  await expect(fig.getByRole('slider', { name: 'KV 存在', exact: true })).toHaveAttribute('aria-valuetext', '本地固态硬盘');
  await expect(fig.getByRole('slider', { name: '模型', exact: true })).toHaveAttribute('aria-valuetext', 'GQA，8 个 KV head');
  await expect(fig.locator('.kvt__other')).toHaveCount(2);
  await readouts(fig, { load: '536.9 毫秒', re: '554.2 毫秒', faster: '读回更快', cross: '13.6K' });
  await expect(fig.locator('.kvt__row[data-hl="load"]')).toHaveText('读回：16K × 128 KiB ÷ 4 GB/s = 536.9 毫秒');
  await expect(fig.locator('.kvt__cross')).toHaveCount(1);
  // 主机内存：每个 token 读回都比重算的线性层快，没有交点
  await press(fig, 'KV 存在', 'Home');
  await expect(plot).toHaveAttribute('data-link', 'host');
  await readouts(fig, { load: '67.1 毫秒', re: '554.2 毫秒', faster: '读回更快', cross: '多长都是读回快' });
  await expect(fig.locator('.kvt__cross')).toHaveCount(0);
  await press(fig, 'KV 存在', 'ArrowRight');
  await readouts(fig, { load: '171.8 毫秒', cross: '多长都是读回快' });
  // MHA：每个 token 的 KV 是 GQA 的 4 倍，经 RDMA 有了交点，16K 时重算快
  await press(fig, '模型', 'End');
  await expect(plot).toHaveAttribute('data-model', 'mha');
  await readouts(fig, { load: '687.2 毫秒', re: '554.2 毫秒', faster: '重算更快', cross: '34.1K' });
  await expect(fig.locator('.kvt__cross')).toHaveCount(1);
  await press(fig, '前缀长度', 'End');
  await expect(fig.getByRole('slider', { name: '前缀长度', exact: true })).toHaveAttribute('aria-valuetext', '128K');
  await readouts(fig, { load: '5.50 秒', re: '11.00 秒', faster: '读回更快' });
  // 固态硬盘上的 MHA：交点在 128K 以外，读数照写，图上不画
  await press(fig, 'KV 存在', 'End');
  await readouts(fig, { load: '17.18 秒', faster: '重算更快', cross: '233.4K' });
  await expect(fig.locator('.kvt__cross')).toHaveCount(0);
  await press(fig, '前缀长度', 'Home');
  await readouts(fig, { load: '134.2 毫秒', re: '27.8 毫秒', faster: '重算更快' });
  expect(errors).toEqual([]);
});

test('pointing at a curve, the crossover or a readout lights the same thing and its line of code', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  // 交点：空心圆 + 交点那一行 + crossover 的 return
  await point(fig.locator('.kvt__cross circle'), mobile);
  await expect(fig.locator('.kvt__row[data-hl-on] [data-v="cross"]')).toHaveText('13.6K');
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('return 2 * peak * per_token / (4 * hidden * layers) - 1');
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  // 换到主机内存，两条线离得远
  await press(fig, 'KV 存在', 'Home');
  await pointAtCurve(page, fig.locator('.kvt__re .kvt__hit'), mobile);
  await expect(fig.locator('.kvt__row[data-hl-on] [data-v="re"]')).toHaveText('554.2 毫秒');
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('attn = max(tokens * kv_per_token / hbm_bw, 4 * hidden * layers * pairs / peak)');
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  await pointAtCurve(page, fig.locator('.kvt__load .kvt__hit'), mobile);
  await expect(fig.locator('.kvt__row[data-hl-on] [data-v="load"]')).toHaveText('67.1 毫秒');
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('return tokens * kv_per_token / bandwidth');
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  // 没有交点时那一行不链代码
  await point(fig.locator('.kvt__row').nth(2), mobile);
  await expect(page.locator('[data-hl-on]')).toHaveCount(0);
  await point(fig.locator('.kvt__row[data-hl="load"]'), mobile);
  await expect(fig.locator('.kvt__load[data-hl-on]')).toHaveCount(1);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
});

test('each linked line of the code lights its curve and readout', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  await hydrate(page, FIG);
  const code = page.locator(CODE);
  for (const [key, text, n] of [
    ['load', 'return tokens * kv_per_token / bandwidth', 3],
    ['recompute', 'attn = max(tokens * kv_per_token / hbm_bw, 4 * hidden * layers * pairs / peak)', 3],
    ['cross', 'return 2 * peak * per_token / (4 * hidden * layers) - 1', 3],
  ] as const) {
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(text);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('the code is the cost model of the figure plus a tiered cache, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/inference/kv_tiered_cache.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def kv_bytes_per_token(layers, kv_heads, head_dim, bytes_per_value=2):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 6 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(0);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  for (const title of ['Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT', 'Prefix caching：radix tree、前缀命中与驱逐', 'PagedAttention：分页的 KV cache、块表与写时复制', 'MHA / MQA / GQA / MLA']) {
    await expect(page.locator('.article'), title).toContainText(`「${title}」那一页`);
  }
});

test('the recompute curve keeps the accent colour and the load curve the warning colour in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  const stroke = (sel: string) => fig.locator(sel).evaluate((el) => getComputedStyle(el).stroke);
  const accent = await tokenColor(page, '--accent');
  expect(await stroke('.kvt__re .kvt__curve')).toBe(accent);
  expect(await stroke('.kvt__load .kvt__curve')).toBe(await tokenColor(page, '--warn-text'));
  expect(await fig.locator('[data-v="load"]').evaluate((el) => getComputedStyle(el).color)).toBe(accent);
  expect(await fig.locator('.kvt__re .kvt__dot').evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
});

test('the figure fits, the ticks stay inside the plot, and the slider values stay on one line', async ({ page }) => {
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  await expectFiguresFit(page);
  for (const [name, key] of [['模型', 'End'], ['KV 存在', 'Home']] as const) await press(fig, name, key); // 取值最长的两个：「MHA，32 个 KV head」「主机内存（PCIe）」
  await expectFiguresFit(page);
  const boxes = await fig.locator('.kvt__tick').evaluateAll((els) => els.map((el) => (el as SVGGraphicsElement).getBBox()).map((b) => [b.x, b.x + b.width, b.y, b.y + b.height]));
  expect(boxes).toHaveLength(6 + 8 + 1);
  for (const [x0, x1, y0, y1] of boxes) {
    expect(x0).toBeGreaterThanOrEqual(0);
    expect(x1).toBeLessThanOrEqual(300);
    expect(y0).toBeGreaterThanOrEqual(0);
    expect(y1).toBeLessThanOrEqual(168);
  }
  const values = await fig.locator('.viz-slider__value').evaluateAll((els) => els.map((el) => el.getBoundingClientRect().height / parseFloat(getComputedStyle(el).fontSize)));
  expect(values).toHaveLength(3);
  for (const h of values) expect(h).toBeLessThan(2);
});

test('the glossary sends RDMA here; paged-attention and prefix-caching point here', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('#gl-rdma')).toHaveCount(1);
  await expect(page.locator('#gl-rdma .gl-pop__link')).toHaveCount(0); // 当前页就是详解
  const others = ['inference/paged-attention', 'inference/prefix-caching'];
  await expect(page.locator('#related a')).toHaveCount(others.length);
  for (const other of others) {
    await expect(page.locator(`#related a[href$="${other}/"]`), other).toHaveCount(1);
    await page.goto(`${other}/`);
    await expect(page.locator('#related a[href$="inference/kv-tiered-cache/"]'), other).toHaveCount(1);
    await expect(page.locator('.article'), other).toContainText(`「${TITLE}」那一页`);
    await page.goto(URL);
  }
});

test('the inference module lists kv-tiered-cache sixth, with code', async ({ page }) => {
  await page.goto('inference/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 6)).toEqual(['prefill-decode', 'flash-attention', 'paged-attention', 'continuous-batching', 'prefix-caching', 'kv-tiered-cache']);
  await expect(page.locator('article[data-topic="kv-tiered-cache"]')).toContainText('5 道面试题 · 含手撕');
});
```

两条主线只有 2px 宽，`pointAtCurve()` 取线上靠左的一点往下挪 3px，先用 `elementFromPoint` 确认最上面的是这条线的透明命中线（`kvt__hit`）再指上去；交点是一个圆，`point()` 直接指。滑块用键盘一格一格地按（照 prefill-decode 的 spec）。

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/kv-tiered-cache.spec.ts`
Expected：`67 page(s) built`；`16 failed`（页面还不存在）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 8: 写页面**

新建 `src/content/topics/inference/kv-tiered-cache.mdx`：

```mdx
---
title: KV 分层缓存与卸载：显存、主机内存与固态硬盘
module: inference
order: 6
summary: '多轮对话、agent 和长文档反复用到同一段前缀，算过的 KV 远远超出显存，prefix caching 留不住，命中率受容量限制。分层缓存把 KV 存到更大、更慢的层：主机内存、本地固态硬盘、别的机器上的内存池，用到时读回显存。读回的时间是字节数除以链路带宽，和前缀长度成正比；重新 prefill 的线性层也和长度成正比，attention 却随长度平方增长，所以前缀越长越该读回，每个 token 的 KV 越小（GQA、MLA）越划算。读回可以按层和计算重叠；放在哪一层、先删谁、什么时候提前读，要看负载'
keyPoints:
  - '为什么分层：显存只有几十 GB，主机内存大一个数量级，固态硬盘再大一两个数量级，带宽依次降低（CachedAttention 说主机内存几十 GB/s、硬盘几 GB/s）。CachedAttention（2403.19708 v3，4 张 A100-80GB、128 GB 主机内存、10 TB 固态硬盘，ShareGPT）测到只用显存缓存时命中率几乎是 0，加上主机内存是 1.7% 到 19.1%，再加上固态硬盘是 71% 到 90%（四个模型）'
  - '读回还是重算：读回 $T$ 个 token 的时间是 $Tm/B$（每个 token 的 KV 字节数 $m$、链路带宽 $B$）；重算的线性层约 $2PT/F$，attention 约 $aT^2/(2F)$。线性项都和 $T$ 成正比，$m/B$ 小于 $2P/F$ 时多长都是读回快；否则短前缀重算快，过了交点读回快。GQA、MLA 让 $m$ 变小，读回更划算'
  - '把读回藏到计算后面：CachedAttention 一边算第 $l$ 层一边读第 $l+1$ 层的 KV，再在显存里留一块读缓冲区，在上一个请求还在跑时就开始读；写回也按层异步做。Mooncake 的 prefill 在每一层的 attention 之前等这一层的 KV 读完、算完就异步存下，读写和计算重叠'
  - '放在哪、删谁：CachedAttention 按请求队列往前看，把快要轮到的会话提前从硬盘读到主机内存，删的时候跳过快要用到的会话（2403.19708 v3 §4.3.3，128 GB 主机内存、10 TB 固态硬盘时命中率 86%，最久没用先删是 58%，先进先出是 48%）。Mooncake（2407.00079）把 GPU 集群里没用满的 CPU、主机内存和固态硬盘组成一个 KV 池，每块带一个包含前缀的哈希去重，调度时按 KV 在哪、各实例的负载选 prefill 实例'
  - '早期的卸载是为了吞吐，不是复用：FlexGen（2303.06865）把权重、激活和 KV 放到 CPU 内存和硬盘上，用很大的 batch 摊薄读写。单张 16 GB 的 T4（208 GB 主机内存、1.5 TB 固态硬盘）上跑 `OPT-175B`，提示 512、生成 32 个 token：权重和 KV 压到 4 bit、等效 batch 144 时每秒 1.12 个 token，不压缩是 0.69 个，一批要跑几千秒'
stats:
  - { value: "192 / 360 毫秒", label: "CachedAttention 在 LLaMA-65B、4 张 A100 上：从主机内存读回 2K 个 token 的 KV（5 GB，PCIe 4.0 约 26 GB/s）和重新 prefill 这 2K 个 token 的时间" }
  - { value: "约 0% → 86%", label: "CachedAttention 的 LLaMA-13B：只用 10 GB 显存做缓存和再加上主机内存、固态硬盘时的命中率（4 张 A100-80GB，ShareGPT）" }
  - { value: "34% → 55%", label: "Mooncake v5 的 trace：KV 池从 1,000 块加到 50,000 块（每块 512 个 token），按最久没用先删时的命中率" }
questions:
  - id: kv-tier-why
    type: 概念
    q: 为什么要把 KV 存到显存之外？有哪几层，容量和带宽大概差多少？什么负载最需要？
    a: |
      **显存装不下。** 按「Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT」那一页的 8B 模型，每个 token 的 KV 是 128 KiB，一个 32K token 的会话就是 4 GiB；一张 80 GiB 的卡放下权重以后只剩几十 GiB，存不了几个会话。prefix caching 能复用的前提是 KV 还在（见「Prefix caching：radix tree、前缀命中与驱逐」那一页），显存满了只能删，下次再来就得重算。

      **多轮对话和 agent 最需要。** 这类负载每一轮都把整段历史重新发一遍。CachedAttention（2403.19708 v3）统计 ShareGPT：73% 的对话有多轮，多轮对话的 prefill 里最多 99% 是在重算历史的 KV；`LLaMA-65B` 在 4 张 A100 上每秒约产生 13.9 GB 的 KV，14 秒就填满显存。agent 的历史更长，每一步只多一小段工具输出。长文档问答也是同一份文档被反复问。

      **有哪几层。**

      - **显存**：几十 GiB，带宽每秒几 TB，KV 在这里才能参与 attention。
      - **主机内存**：一台机器几百 GB 到几 TB，经 PCIe 读回；CachedAttention 说是每秒几十 GB，它的机器（PCIe 4.0、16 条通道）实际约 26 GB/s。
      - **本地固态硬盘**：几 TB 到几十 TB，CachedAttention 说带宽不到 5 GB/s。
      - **别的机器**：Mooncake（2407.00079）把集群里各台机器的 CPU、主机内存和固态硬盘组成一个 KV 池，经 RDMA（远程直接内存访问）在机器之间搬，Mooncake 的测试机每台的网卡最多 800 Gbps。

      **分层值不值。** CachedAttention 在 4 张 A100-80GB、128 GB 主机内存、10 TB 固态硬盘上（ShareGPT，四个模型）测到：只用 10 GB 显存做缓存，命中率几乎是 0；加上主机内存是 3.4%、1.7%、7.7%、19.1%；再加上固态硬盘是 86%、71%、89%、90%。容量上去了，命中率才上得去。

      **和 vLLM 的换出不一样。** vLLM 显存不够时把被抢占的序列换出到 CPU 内存（见「PagedAttention：分页的 KV cache、块表与写时复制」那一页），是为了腾地方，序列跑完 KV 就丢了；分层缓存存的是已经结束的请求的 KV，等后来的请求复用。

      **追问：固态硬盘是免费的层吗？** 不是，它会写坏。2026 年的 Gandalf（2610.30791）的摘要说，多轮对话和 agent 的负载里 KV 的总写入量远超硬盘容量，硬盘的寿命从几年缩到几个月；按以往的访问模式挑哪些写进去会拉低命中率，因为不同 attention 类型的 KV 过去的访问模式一样、以后的不一样。Gandalf 优先把 full attention 层的 KV 写进硬盘，摘要说寿命平均延长 7.3 倍，命中率几乎不变。
  - id: kv-tier-compare
    type: 对比
    q: 对照本页「图示」一节，前缀 16K、GQA 的模型：KV 在本地固态硬盘上和在主机内存里，读回各要多久，和重算比哪个快？换成 MHA、从别的机器经 RDMA 读回呢？为什么有的组合没有交点？
    a: |
      数都按图里的假设算：重算照「Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT」那一页的模型和假设的 GPU（4 TB/s、600 TFLOPs/s），读回只算字节数除以带宽。

      - **GQA、16K**：每个 token 的 KV 128 KiB，一共 2 GiB。从本地固态硬盘（4 GB/s）读回 536.9 毫秒，重算 554.2 毫秒，读回略快：交点在 13.6K，16K 刚过交点。从主机内存（32 GB/s）读回 67.1 毫秒，约是重算的 1/8；经 RDMA（12.5 GB/s）171.8 毫秒。
      - **MHA、16K**：KV head 从 8 个变成 32 个，每个 token 512 KiB，一共 8 GiB。重算还是 554.2 毫秒：KV head 多了，attention 的计算不变（query head 还是 32 个）；写 KV 的时间变长了，1K 以上还是比 attention 的计算短，两者取较大的，重算的时间不变。经 RDMA 读回 687.2 毫秒，重算快；交点在 34.1K。从固态硬盘读回 2.15 秒，交点 233.4K，在图外。

      **交点从哪来。** 读回和重算的线性层都和前缀长度成正比，每个 token 分别是 $m/B$ 和 $2P/F$：这台假设的 GPU 上重算的线性层每个 token 26.7 微秒；GQA 读回每个 token，从主机内存 4.1 微秒、经 RDMA 10.5 微秒、从固态硬盘 32.8 微秒，MHA 是它们的 4 倍。$m/B$ 比 $2P/F$ 小的组合（GQA 的主机内存和 RDMA、MHA 的主机内存），从第一个 token 起就是读回快，没有交点；比 $2P/F$ 大的组合，短前缀重算快，前缀越长，attention 的平方项越重，过了交点读回快（见本页「推导」一节）。

      **图没画的。** 读回的延迟、链路被别的请求占着、小块读写用不满带宽，都会让读回比图上慢；按层重叠又能把读回藏到计算后面。CachedAttention（2403.19708 v3 §2.4）在 `LLaMA-65B`、4 张 A100 上实测：prefill 2K 个 token 约 360 毫秒，从主机内存读回这 2K 个 token 的 KV（5 GB）约 192 毫秒。读回快一些，论文却说这段等待和重算相比「不可忽略」，所以要和计算重叠。
  - id: kv-tier-overlap
    type: 概念
    q: 读回 KV 要时间，怎样把它藏到计算后面？藏不住的时候怎么办？写回呢？
    a: |
      **按层读。** 每一层的 attention 只用这一层的 KV。CachedAttention（2403.19708 v3 §3.2.1）在 GPU 算第 $l$ 层时，同时把第 $l+1$ 层的 KV 从主机内存读进显存，等算到第 $l+1$ 层的 attention，这一层的 KV 已经在了。Mooncake（2407.00079 §5.2）的 prefill 也是这样：每一层的 attention 开始前等这一层的 KV 读完，同时发出下一层的读；算完这一层就异步存下这一层新算的 KV。

      **藏得住的条件。** 读回的是历史的 $L_{hist}$ 个 token，和它重叠的是新输入的 $L_{new}$ 个 token 的 prefill。设每个 token 读回要 $t_{load}$、prefill 要 $t_{pref}$，$t_{load} L_{hist} > t_{pref} L_{new}$ 时藏不住。CachedAttention 在显存里留一块读缓冲区，上一个请求还在跑时就开始把下一个请求前几层的 KV 读进来，大小按 PCIe 带宽乘上差出来的时间定：$S_{buf} = B(t_{load} L_{hist} - t_{pref} L_{new})$。

      **数量级。** 历史长、新输入短时最难藏。按本页计算题的设定，32K 的历史从主机内存读回要 134.2 毫秒，而新输入 512 个 token 的 prefill 只要 28.4 毫秒，按层重叠也只藏住一小部分，剩下的要靠提前读。

      **实测。** CachedAttention §4.3.2 在 `LLaMA-13B`、一张 GPU、batch 16、1K 的历史加 100 个新 token 上：只按层读、不留缓冲区，prefill 时间比不重叠短 35%；再加上读缓冲区（论文里的 `PF-B15`）以后完全藏住，短 61%。

      **写回。** decode 一步一步产生 KV，CachedAttention 一层一层地异步写回主机内存，也在显存里留一块写缓冲区；在 1K 到 1.6K 的提示、20 步 decode 上，总时间短 13% 到 15%。写回不着急：KV 在显存里还有一份，写完之前这个请求照样能跑。

      **Mooncake 为什么也按层做。** 除了藏延迟，它还看显存占用：一个请求的 KV 大小 $S$ 乘上它在显存里待的时间 $T$ 才是占用的代价；按层读写以后，prefill 调度可以不考虑显存够不够，只要放得下一个请求。
  - id: kv-tier-policy
    type: 开放
    q: KV 放在哪一层、显存和主机内存满了先删谁、要不要提前读？聊天、agent、长文档的负载有什么不同？
    a: |
      **按队列提前读。** CachedAttention（2403.19708 v3 §3.3）知道接下来要跑哪些请求：在请求队列上开一个往前看的窗口，窗口里的会话要是在硬盘上，提前读到主机内存，窗口长度是主机内存能放下的会话数。删的时候也往前看：窗口里的会话不删；从主机内存挪到硬盘时，先挪窗口尾部（最晚才会用到）的。删和读的单位是一整个会话的 KV。

      **比按时间删好多少。** CachedAttention §4.3.3 在 128 GB 主机内存、10 TB 固态硬盘上测到，这样做的命中率是 86%，最久没用先删是 58%，先进先出是 48%；命中的 99.6% 以上落在主机内存里，不用等硬盘。前提是调度器知道接下来要跑谁：离线批处理和排着队的服务成立，请求刚到就要跑时就退化成按时间删。

      **一个池、按块去重。** Mooncake（2407.00079）把 KV 存成分页的块，每块的哈希由它自己的 token 和前缀决定，同一段前缀只存一份；删的时候可以按最久没用、按使用频率或按请求的特点。论文的 trace（v5）上，KV 池从 1,000 块加到 50,000 块，按最久没用先删的命中率从 34% 升到 55%，容量再大也只到 55%。调度器按每个 prefill 实例能命中多长、排队多久估出 TTFT，派给最短的那个；远端的命中只比本地长一点时宁可重算（阈值是手调的），因为传输的时间很难估，不只看数据量，还看发送的机器有没有拥塞。最热的块复制到多台机器上，免得都挤到一台去读。

      **不同负载。**

      - **聊天**：一个会话隔几十秒回来一次，最近用过的最可能再用，按时间删就不错。
      - **agent**：一个任务的历史很长、每一步只多一小段，前面的系统提示和工具说明所有会话共用，删的时候要知道哪些是共用的前缀（见「Prefix caching：radix tree、前缀命中与驱逐」那一页的引用计数）。
      - **长文档问答**：同一份文档被很多人问，按使用频率留更好。

      **追问：放置策略到底有多重要？** 2026 年的 2609.16215 只看了摘要。它用离散事件模拟器（按随机森林预测的执行时间校准）模拟显存、主机内存、固态硬盘三层：分层让每张卡能同时服务的会话数变成 73.02 倍、每个会话的成本降到 1/62.04（摘要没写和哪种部署比），但收益来自三层的容量（1、8、64），不来自放置策略；聊天负载上按最近使用迁移的流量只有按使用频率的 1/2.3，agent 和文档问答上按使用频率最好；提前读的带宽开销不值得，连知道未来请求的「先知」在迁移流量上也从没赢过不提前读。这是模拟，这篇的设置里 batch 1 的 decode 受算力限制，和通常的结论相反。

      **追问：混合模型的状态放哪？** 2026 年的 HiState（2610.41508）的摘要说，混合模型复用前缀时要读全部匹配的 KV，但只读一份线性层的状态，所以把历史上存过的状态放到固态硬盘上，快的层留给 KV；在两个公开的 coding agent trace 上，p99 TTFT 比 vLLM-Marconi 和 SGLang-HiCache 最多快 5.73 倍和 5.44 倍（摘要没写模型和 GPU）。
  - id: kv-tier-calc
    type: 计算
    q: 按「Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT」那一页的 8B GQA 模型和假设的 GPU（4 TB/s、600 TFLOPs/s）。（1）一个 32K token 的会话历史的 KV 多大？显存给 KV 留 40 GiB、主机内存 1 TiB、固态硬盘 8 TB 时，各能存几个这样的会话？（2）假设主机内存经 PCIe 32 GB/s、固态硬盘 4 GB/s，读回这段历史各要多久？重算呢？（3）新输入 512 个 token 时，按层重叠能把从主机内存读回的时间藏住吗？新输入要多长才藏得住？
    a: |
      （1）每个 token 128 KiB（32 层 × 8 个 KV head × 128 维 × K、V 两份 × 2 字节），32768 个 token 是 4 GiB。

      - **显存 40 GiB**：10 个。
      - **主机内存 1 TiB**：256 个。
      - **固态硬盘 8 TB**：$8 \times 10^{12} / (4 \times 2^{30}) \approx 1862$ 个。

      （2）4 GiB 是 $4.29 \times 10^9$ 字节。

      - **从主机内存读回**：$4.29 \times 10^9 / (32 \times 10^9) \approx 134.2$ 毫秒。
      - **从固态硬盘读回**：约 1.07 秒。
      - **重算**：线性层 $2 \times 8 \times 10^9 \times 32768 / (6 \times 10^{14}) \approx 873.8$ 毫秒；attention 每个 query 对一个 key 是 $4 \times 4096 \times 32 = 524288$ 次浮点运算，$524288 \times 32768 \times 32769 / 2 / (6 \times 10^{14}) \approx 469.1$ 毫秒；一共约 1.34 秒。从主机内存读回比重算快约 10 倍，从固态硬盘读回只省约 20% 的时间。

      （3）512 个新 token 的 prefill：线性层 $2 \times 8 \times 10^9 \times 512 / (6 \times 10^{14}) \approx 13.7$ 毫秒；attention 里每个新 token 看 32K 的历史加前面的新 token，约 14.8 毫秒；一共约 28.4 毫秒。按层重叠时每一层读 4.19 毫秒、算 0.89 毫秒，只藏住约 1/5，剩下约 106 毫秒要提前读（比如上一个请求还在跑时就开始读）。新输入每多一个 token，prefill 多约 55 微秒（线性层 26.7 微秒，看 32K 历史的 attention 约 28.6 微秒），要 2383 个新 token 才能把 134.2 毫秒全部藏住。

      这些数都按假设的 GPU 和带宽算，不对应哪一款；没算延迟、排队，也没算读回和别的请求抢 PCIe。
related:
  - paged-attention
  - prefix-caching
papers:
  - { title: "FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU", arxiv: "2303.06865", year: 2023 }
  - { title: "Cost-Efficient Large Language Model Serving for Multi-turn Conversations with CachedAttention", arxiv: "2403.19708", year: 2024 }
  - { title: "Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving", arxiv: "2407.00079", year: 2024 }
  - { title: "Where Should the KV Cache Live? Placement Policies Across GPU, CPU, and SSD for Long-Lived Sessions", arxiv: "2609.16215", year: 2026 }
  - { title: "Gandalf: Flash Shall Not Die! Increasing Flash Storage Lifetime for KV Cache Offloading in LLM Serving", arxiv: "2610.30791", year: 2026 }
  - { title: "HiState: Hierarchical Prefix Cache Management for Hybrid LLM Serving in Agentic Workloads", arxiv: "2610.41508", year: 2026 }
reviewed: false
updated: 2026-12-17
---
import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import KvTierExplorer from '@/components/viz/KvTierExplorer';

## 直觉

prefix caching 让后来的请求直接用算过的 KV，前提是 KV 还留着。显存只有几十 GiB，多轮对话、agent 每一轮都带着越来越长的历史，几十个会话就把显存占满，删掉的下次只能重算。显存外面还有更大的地方：主机内存大一个数量级，固态硬盘再大一两个数量级，别的机器上还有空着的内存。代价是慢：KV 要先读回显存才能参与 attention。

读回还是重算，看哪个快。读回的时间和 KV 的字节数成正比；重算要把这段前缀重新 prefill 一遍，线性层的计算也和长度成正比，attention 却随长度平方增长。所以前缀越长越该读回；每个 token 的 KV 越小（GQA、MLA），同样的带宽搬得越快，读回越划算。读回还可以一层一层地和计算重叠，藏到计算后面。

<mark>分层缓存用容量换命中率：KV 存到主机内存、固态硬盘、别的机器上，用到时读回显存。读回和重算的线性层都和前缀长度成正比，attention 让重算随长度平方增长，所以前缀越长、每个 token 的 KV 越小，越该读回。</mark>

## 图示

<KvTierExplorer client:visible />

一段算过的前缀，KV 存在显存之外的一层里，再来的请求是读回还是重算。主色实线是重新 prefill 这段前缀的时间，警示色虚线是从选中的那一层读回的时间，灰色细虚线是另外两层；两条线都画在对数轴上。默认是 GQA 的模型、KV 在本地固态硬盘上、前缀 16K：刚过交点（13.6K），读回略快。拖到主机内存，两条线不再相交：每个 token 读回都比重算的线性层快。换成 MHA，每个 token 的 KV 是 GQA 的 4 倍，读回的线整条往上移，交点往右移。电脑上把鼠标移到线、交点或读数上（手机上点一下），「手撕」里对应的一行一起高亮。

## 推导

**读回。** 前缀 $T$ 个 token，每个 token 的 KV $m$ 字节，链路带宽 $B$：

$$
t_{load} = \frac{T m}{B}
$$

**重算。** 参数量 $P$、算力 $F$，attention 里一个 query 对一个 key 的浮点运算（所有层加起来）是 $a$（「Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT」那一页的设定里 $a = 4dL$）。前缀超过几百个 token 时线性层和 attention 都受算力限制：

$$
t_{re} = \frac{2PT}{F} + \frac{a\,T(T+1)}{2F}
$$

两者之比

$$
\frac{t_{re}}{t_{load}} = \frac{B}{m}\left(\frac{2P}{F} + \frac{a(T+1)}{2F}\right)
$$

随 $T$ 单调增大：前缀越长越该读回。只看线性层（不算 attention）时，这个比和 $T$ 无关，读回还是重算只看 $m/B$ 和 $2P/F$ 谁大。

**交点。** 令 $t_{load} = t_{re}$，两边除以 $T$：

$$
T^{*} = \frac{2F}{a}\left(\frac{m}{B} - \frac{2P}{F}\right) - 1
$$

$m/B \le 2P/F$，也就是 $B \ge mF/(2P)$ 时没有交点，多长都是读回快。按本页的假设，GQA（$m$ = 128 KiB）只要链路比 4.9 GB/s 快，MHA（512 KiB）只要比 19.7 GB/s 快。GQA 把 KV 降到 MHA 的 1/4，这个门槛也跟着降到 1/4；MLA 每个 token 的 KV 通常更小（见「MHA / MQA / GQA / MLA」那一页），门槛更低。

<Callout type="warn">
图和公式只算了字节数除以带宽。真实的读回还有每次请求的延迟、小块读写用不满带宽、链路被别的请求占着；Mooncake 说跨机传输的时间很难估，要看发送的机器有没有拥塞。上下文太长、要截掉开头时，后面 token 的位置变了，存下来的 K 却带着旧位置的 RoPE；CachedAttention 存加位置编码之前的 K，读回时按新的位置重新加。
</Callout>

## 手撕

纯 Python：读回和重算的时间、交点，和本页的图是同一套公式；再加一个三层的缓存（比如显存、主机内存、固态硬盘），每层按最近使用排序，满了把最久没用的挪到下一层，最后一层也满了才丢掉，命中时挪回第一层。测试检查读回和重算的两个 `max` 两边都走到、交点上两边相等、前缀越长重算和读回的比越大，以及三层之间挪动的顺序。

<AnnotatedCode src="inference/kv_tiered_cache.py" region="main" />
```

页面里的数（Design decision 4、10）：图的读数和 `kv-tier-compare` 里的数都由 Task 5 的 `loadTime`、`recomputeTime`、`crossover` 算出（536.9 / 554.2 毫秒、交点 13.6K；主机内存 67.1 毫秒、RDMA 171.8 毫秒；MHA 经 RDMA 687.2 毫秒、交点 34.1K，从固态硬盘 2.15 秒、交点 233.4K；每个 token 重算的线性层 26.7 微秒，GQA 读回 4.1 / 10.5 / 32.8 微秒）；「推导」里没有交点的门槛 $mF/(2P)$ 是 GQA 4.9 GB/s、MHA 19.7 GB/s。`kv-tier-calc` 按 prefill-decode 的模型和假设的 GPU 算（计划作者算的：32K 是 4 GiB，显存、主机内存、固态硬盘各存 10、256、1862 个会话；读回 134.2 毫秒和约 1.07 秒，重算 873.8 + 469.1 毫秒约 1.34 秒；512 个新 token 的 prefill 13.7 + 14.8 约 28.4 毫秒，每一层读 4.19 毫秒、算 0.89 毫秒，约 106 毫秒藏不住，每个新 token 约 55 微秒，要 2383 个新 token）。论文的数见「核对过的数字」：CachedAttention 写 v3（ATC 2024），命中率的四组数是 §4.3.7 的四个模型，86% / 58% / 48% 是 §4.3.3，192 / 360 毫秒是 §2.4，按层读和读缓冲区是 §3.2.1、§3.2.2，35% 和 61% 是 §4.3.2，13% 到 15% 是写回（§3.2.2 的设计、§4.3.2 的测试）；Mooncake 的 trace 和 34% → 55% 照 v5，按层读写是 §5.2，800 Gbps 是测试机的网卡；FlexGen 的 1.12 / 0.69 个 token 每秒是 v2 的 `OPT-175B`、提示 512、生成 32、单张 T4。综述 2603.20397 只作索引，本页不引。2026 年 6 月以后的 3 篇（2609.16215、2610.30791、2610.41508）只在以「**追问」开头的段落里（D36），都只看了摘要。

本页的对比题 `kv-tier-compare` 比的是图里的几组设置（同一个前缀长度，换存的那一层、换模型），是 Explorable 页的对比题，交给用户在这一批里一起看（E12）。

- [ ] **Step 9: 登记 `RDMA`**

`src/data/glossary.ts`，`entries` 的最后（Task 4 加的 `LRU` 后面）：

原文：

```ts
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

改成：

```ts
    {
      term: 'RDMA',
      full: 'Remote Direct Memory Access',
      zh: '远程直接内存访问',
      desc: '网卡直接读写另一台机器的内存，不经过对方的 CPU 和操作系统。Mooncake 用它在机器之间搬 KV cache。',
      topic: 'kv-tiered-cache',
    },
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

本页之前没有页面写 `RDMA`（`grep -rlw RDMA src/content` 只有本页）；Task 2、Task 4 的禁用词检查里有 `RDMA`，那两页确实没写。

- [ ] **Step 10: paged-attention、prefix-caching 的一句和 `related`，两个 spec**

`src/content/topics/inference/paged-attention.mdx`，8a 的页（执行前要复核），`paged-preempt` 答案「换出到 CPU」一段的末尾：

原文：

```markdown
的显存为上限。
```

改成：

```markdown
的显存为上限。把已经结束的请求的 KV 存到显存之外、等后来的请求复用的做法，见「KV 分层缓存与卸载：显存、主机内存与固态硬盘」那一页。
```

`src/content/topics/inference/paged-attention.mdx`，`related`（Task 4 加了 prefix-caching）：

原文：

```yaml
  - flash-attention
  - prefix-caching
```

改成：

```yaml
  - flash-attention
  - prefix-caching
  - kv-tiered-cache
```

`src/content/topics/inference/prefix-caching.mdx`，Task 4 的页，`prefix-cache-hash` 答案的最后一句：

原文：

```markdown
vLLM 的空闲块就是缓存，分配新块时才真正删掉。
```

改成：

```markdown
vLLM 的空闲块就是缓存，分配新块时才真正删掉。删掉的 KV 也可以先挪到主机内存或固态硬盘，见「KV 分层缓存与卸载：显存、主机内存与固态硬盘」那一页。
```

`src/content/topics/inference/prefix-caching.mdx`，`related`：

原文：

```yaml
related:
  - paged-attention
  - parallel-thinking
```

改成：

```yaml
related:
  - paged-attention
  - parallel-thinking
  - kv-tiered-cache
```

两页都是这一批的新页（`reviewed: false`），`updated` 已经是 2026-12-17，不用改。

`tests/e2e/paged-attention.spec.ts`，8a 的 spec（执行前要复核），指过来的页多了一个：

原文：

```ts
  const others = ['inference/prefill-decode', 'inference/flash-attention', 'inference/prefix-caching'];
```

改成：

```ts
  const others = ['inference/prefill-decode', 'inference/flash-attention', 'inference/prefix-caching', 'inference/kv-tiered-cache'];
```

`tests/e2e/prefix-caching.spec.ts`，Task 4 的 spec，测试名：

原文：

```ts
test('the glossary sends LRU here; paged-attention, parallel-thinking and hybrid-architectures point here', async ({ page }) => {
```

改成：

```ts
test('the glossary sends LRU here; paged-attention, parallel-thinking, kv-tiered-cache and hybrid-architectures point here', async ({ page }) => {
```

`tests/e2e/prefix-caching.spec.ts`，同一个测试的 `others`：

原文：

```ts
  const others = ['inference/paged-attention', 'reasoning/parallel-thinking'];
```

改成：

```ts
  const others = ['inference/paged-attention', 'reasoning/parallel-thinking', 'inference/kv-tiered-cache'];
```

这两个测试对每一页都检查它有指回来的 `related`、正文里写了对方那一页的完整标题；本页的 `kv-tier-why` 两页都写了。

- [ ] **Step 11: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/kv-tiered-cache.spec.ts tests/e2e/prefix-caching.spec.ts tests/e2e/paged-attention.spec.ts tests/e2e/samples.spec.ts tests/e2e/home.spec.ts tests/e2e/glossary.spec.ts`
Expected：`68 page(s) built`；`186 passed`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 12: README**

`README.md`，联动 key 清单，在「mlp-backprop 的计算图节点」前面（Task 4 加的 prefix-caching 一段后面）：

原文：

```markdown
mlp-backprop 的计算图节点
```

改成：

```markdown
kv-tiered-cache 的 `recompute`（重算的曲线、重算那一行读数和 `recompute_time` 里 attention 那一项）、`load`（读回的曲线、读回那一行读数和 `load_time` 的 return）、`cross`（交点、交点那一行读数和 `crossover` 的 return）；mlp-backprop 的计算图节点
```

`README.md`，「现有的解法」，在 `coding/mlp_backprop.py` 前面（Task 4 加的 `inference/prefix_caching.py` 后面）：

原文：

```markdown
、`coding/mlp_backprop.py`（NumPy
```

改成：

```markdown
、`inference/kv_tiered_cache.py`（KV 读回还是重算的代价模型：每个 token 的 KV 字节数、按带宽算的读回时间、按 roofline 算的重算时间和两者的交点，加一个按最久没用往下一层挪的分层缓存，纯 Python；测试检查重算的两项 `max` 两边都取到过、1 字节权重、和 kv-tiered-cache 的图一样的读数、交点，以及分层缓存挪层、删掉、命中以后回到第一层）、`coding/mlp_backprop.py`（NumPy
```

`pytest.ini` 不用改：这个解法不 import 别的目录。

- [ ] **Step 13: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  90 passed (90)`、`Tests  682 passed (682)`（本任务不加单元测试）；pytest `473 passed`；`68 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`893 passed`、`11 skipped`（本页的 spec 8 × 2 个，`samples.spec.ts` 按页面数多 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 91、对比 54、计算 51、开放 56、手撕 43，共 295 题。

Run: `grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色" src/content/topics/inference solutions/inference`
Expected：没有输出。

Run: `grep -nwE "FA2|FA3|IO|GEMM|GEMV|COW|DRAM|SM|TBT|ITL|EP|PD|SSD|AFD|DP|PP" src/content/topics/inference/kv-tiered-cache.mdx src/components/viz/KvTierExplorer.tsx | grep -v "{ title:"`
Expected：没有输出（`RDMA` 本任务登记了，不在这张单子里；固态硬盘、主机内存都写中文）。

本页按 id 引用的论文都在 `papers` 里、`papers` 按 id 排好序，2026 年 6 月以后的 id 只出现在答案里：

```bash
f=src/content/topics/inference/kv-tiered-cache.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
```

Expected：`kv-tiered-cache.mdx [] [] True` 和 `[]`。本页答案里 2026 年 6 月以后的 id 都在以「**追问」开头的段落里（人工看一遍 `kv-tier-why`、`kv-tier-policy`）。

- [ ] **Step 14: 量公式和代码块**

`npm run build && npx astro preview --port 4399 --host 127.0.0.1`（另开一个终端），然后在仓库根目录就地运行（不要把脚本拷进仓库根目录）：

```bash
for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs inference/kv-tiered-cache/; done
ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs inference/kv-tiered-cache/ inference/paged-attention/ inference/prefix-caching/
```

Expected：1280 一行 `tables=[] displays=4 cut=0 minDisplaySlack=513`；390 一行 `pageOverflow=0 scrollingDisplays=0`；`pre-scroll` 的三个 `[1280]` 行都是 `scrollingPre=[] scrollingAc=[]`。390 上三页的 AnnotatedCode 和 paged-attention 的 `pre` 在自己的框里滚动，可以接受。本页没有表格。演练时量到的每个公式的余量（1280 / 390）：推导里 $t_{load}$ 666 / 256、$t_{re}$ 552 / 142、两者之比 513 / 103、$T^{*}$ 543 / 133；答案里没有 display 公式。数字差几个像素没关系，余量是负的才要改。

- [ ] **Step 15: 人工看一遍**

预览还开着，打开 `http://127.0.0.1:4399/inference/kv-tiered-cache/`。四种组合都看一遍（1280 亮、1280 暗、390 亮、390 暗），每种都悬停或点一次：
- 默认（16K、本地固态硬盘、GQA）：主色实线和警示色虚线在 13.6K 附近相交，交点是一个空心圆，竖的点线在 16K；读数「读回：16K × 128 KiB ÷ 4 GB/s = 536.9 毫秒」、「重算：554.2 毫秒，读回更快」、「交点约 13.6K token：短的重算快，长的读回快」。
- 「KV 存在」拖到主机内存：交点和交点的圆消失，读数「没有交点：多长都是读回快」，这一行不再跟着高亮；「模型」拖到 MHA、前缀拖到 128K、存在拖回本地固态硬盘：读数「交点约 233.4K token」，图里没有交点的圆（在图外）。
- 鼠标移到交点上：交点、交点那一行和「手撕」里 `crossover` 的 return 一起高亮，其余变淡；移到重算的线上（线旁边几个像素也算）：重算的线和点、重算那一行和 `recompute_time` 里 attention 那一行；读回的线同理。刻度的字都在图的范围里，`128K` 不出右边。
- 三个滑块的取值都在一行里（最长的「MHA，32 个 KV head」也不折行），390 宽时也是。
- `kv-tier-compare` 的题干以「对照本页「图示」一节，」开头，下面有「↑ 回看图示对比」。KV、GQA、MHA、MLA、CPU、TTFT 和正文里的 RDMA 有词表的弹出说明；RDMA 的弹出说明里没有「详解」链接（当前页就是详解），速览下面的「本页缩写」里有 RDMA 一行。
- paged-attention 的 `paged-preempt` 答案「换出到 CPU」一段末尾、prefix-caching 的 `prefix-cache-hash` 答案末尾都指向本页；两页的「相关知识点」都有本页。
- 390 宽：图缩到屏幕宽，读数不在半句话中间折行；页面没有横向滚动，展开所有答案也没有。
- 暗色主题：主色实线、警示色虚线、灰色细虚线、交点的圆和读数里的数字都看得清。
- 模块页 `/inference/` 第六张卡片写「5 道面试题 · 含手撕」；首页「推理优化」写「6 个知识点 · 32 题」，「手撕代码」写「49 个知识点 · 48 题」（本页有「手撕」一节、没有手撕题）。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出（没停掉就按查到的 PID 停）。

- [ ] **Step 16: 提交**

```bash
git add solutions/inference/kv_tiered_cache.py solutions/inference/test_kv_tiered_cache.py tests/e2e/kv-tiered-cache.spec.ts src/content/topics/inference/kv-tiered-cache.mdx src/data/glossary.ts src/content/topics/inference/paged-attention.mdx src/content/topics/inference/prefix-caching.mdx tests/e2e/paged-attention.spec.ts tests/e2e/prefix-caching.spec.ts README.md
git commit -m "feat: kv-tiered-cache topic, the sixth page of the inference module, with the load-or-recompute curves of a prefix whose KV sits in host memory, on another machine or on a local solid-state drive, layer-wise overlap of loading with compute, placement and eviction across tiers, and a load/recompute cost model and a tiered cache that demotes the least recently used prefix in pure Python, tests and E2E; register RDMA; link it from paged-attention and prefix-caching"
```

### Task 7: pd-disaggregation 的图（`PdTimelinePanel`，Compare 的两个面板）

**推荐模型：** standard（调度直接用 Task 1 的 `simulate`，这里只是把请求分到两张卡上、在两张卡之间接上 KV 传输）

**Files:**
- Create: `src/lib/pd-disaggregation.ts`、`src/components/viz/PdTimelinePanel.tsx`、`tests/unit/pd-disaggregation.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `pdt__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：Task 1 的 `src/lib/continuous-batching.ts`：`simulate(requests, policy, { slots, budget })`（`'chunked'` 和 `'iteration'`）、`CbRequest`、`CbResult`、`CbStep`、`ttft`、`maxGap`、`maxGapAt`、`fmtMs`（不改）；`Board`。页面里用 `<PdTimelinePanel kind="colocated" />` 和 `kind="disagg"`，放进 `Compare`（Task 8）。
- Produces：
  - `src/lib/pd-disaggregation.ts`：`PdKind`（`'colocated' | 'disagg'`）、`PD_KINDS`、`PD_REQUESTS`（A、B 在 0 毫秒到达、prompt 32、输出 12；C、D 在 6、10 毫秒到达、prompt 192、输出 4）、`PD_SLOTS`（4）、`PD_BUDGET`（64）、`PD_TX`（每个 token 1/32 毫秒）、`PdOptions`（`slots`、`budget`、`tx`）、`PdRow`（`CbResult` 加上 `gpu: number | null`、`prefill: [开始, 结束, token 数][]`、`tx: [开始, 结束] | null`）、`PdRun`（`rows`、`end`、`busy: [number, number]`）、`pdSimulate(requests, kind, opts)`、`pdRun(kind)`（缓存）、`PD`（viewBox 260 × 126）、`pdX`、`pdY`、`PD_TICKS`。
  - `src/components/viz/PdTimelinePanel.tsx`：默认导出 `PdTimelinePanel({ kind })`（`div.pdt[data-pdt]`：每行的请求名 `text.pdt__name`，放在一起时后面跟着卡号 `text.pdt__gpu`；排队 `g.pdt__wait[data-hl="queue"]`；prefill 的块 `g.pdt__pre` 里的 `rect[data-req][data-n]`；KV 传输 `rect.pdt__tx[data-hl="transfer"][data-req]`；输出的 token `g.pdt__toks` 里的点；最长的一段间隔 `g.pdt__gap[data-hl="gap"][data-req]`；排队和间隔都有透明的 `line.pdt__hit`；下面 `div.pdt__read` 的读数：`b[data-v="ttft-A"]` 到 `ttft-D`（在 `span.pdt__cell[data-hl="queue"]` 里）、`gap-A` 到 `gap-D`（在 `span.pdt__cell[data-hl="gap"]` 里）、`end`、`busy0`、`busy1`）。
  - 联动 key：`gap`（最长间隔的线和最大间隔那一列）、`transfer`（KV 传输的横条）、`queue`（排队的虚线和 TTFT 那一列）。Task 8 的维度表和 `pd_disaggregation.py` 用 `transfer`、`queue`（`gap` 只连到维度表）。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/pd-disaggregation.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import PdTimelinePanel from '../../src/components/viz/PdTimelinePanel';
import { fmtMs, maxGap, maxGapAt, ttft } from '../../src/lib/continuous-batching';
import { PD, PD_KINDS, PD_REQUESTS, PD_TICKS, PD_TX, pdRun, pdSimulate, pdX, pdY } from '../../src/lib/pd-disaggregation';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const col = (kind: (typeof PD_KINDS)[number], f: (r: ReturnType<typeof pdRun>['rows'][number]) => number) => pdRun(kind).rows.map(f);

describe('pd-disaggregation timelines', () => {
  it('co-located: A, C share the first GPU and B, D the second; C and D are prefilled in chunks of 63, 63, 63 and 3 next to the decodes of A and B', () => {
    const { rows, end, busy } = pdRun('colocated');
    expect(rows.map((r) => r.gpu)).toEqual([0, 1, 0, 1]);
    expect(rows[0].prefill).toEqual([[0, 4, 32]]);
    expect(rows[2].prefill).toEqual([
      [6.0625, 12.0625, 63],
      [12.0625, 18.0625, 63],
      [18.0625, 24.0625, 63],
      [24.0625, 26.3125, 3],
    ]);
    expect(rows[3].prefill.map((s) => s[0])).toEqual([10.1875, 16.1875, 22.1875, 28.1875]);
    expect(col('colocated', ttft)).toEqual([4, 4, 20.3125, 20.4375]);
    expect(col('colocated', maxGap)).toEqual([6, 6, 2.125, 2.125]);
    // A 最长的一段间隔是 C 的第一块 prefill 那一步（第 2、3 个 token 之间）
    expect(maxGapAt(rows[0])).toBe(1);
    expect(rows.every((r) => r.tx === null)).toBe(true);
    expect(end).toBe(38.875);
    expect(busy).toEqual([38.875, 38.875]);
  });
  it('disaggregated: the prefill GPU runs whole prompts, D waits 10 ms behind C, the KV goes over in prompt / 32 ms, and the decode GPU only decodes', () => {
    const { rows, end, busy } = pdRun('disagg');
    expect(rows.map((r) => r.prefill)).toEqual([[[0, 6, 32]], [[0, 6, 32]], [[6, 20, 192]], [[20, 34, 192]]]);
    expect(rows.map((r) => r.admit)).toEqual([0, 0, 6, 20]);
    expect(rows.map((r) => r.tx)).toEqual([
      [6, 7],
      [6, 7],
      [20, 26],
      [34, 40],
    ]);
    expect(col('disagg', ttft)).toEqual([6, 6, 14, 24]);
    expect(col('disagg', maxGap)).toEqual([3.125, 3.125, 8.3125, 8.0625]);
    // 最长的一段都是第一个间隔：KV 传输加 decode 卡的一步；之后的间隔只有 decode，2.0625 到 2.1875 毫秒
    expect(rows.map(maxGapAt)).toEqual([0, 0, 0, 0]);
    expect(rows[0].out[1] - rows[0].out[0]).toBe(32 * PD_TX + 2 + 2 / 16);
    for (const r of rows) for (let k = 2; k < r.out.length; k++) expect(r.out[k] - r.out[k - 1]).toBeLessThanOrEqual(2 + 3 / 16);
    expect(rows.map((r) => r.gpu)).toEqual([null, null, null, null]);
    expect(end).toBe(46.1875);
    expect(busy).toEqual([34, 31.75]);
  });
  it('every row has all its tokens and its whole prompt prefilled', () => {
    for (const kind of PD_KINDS) {
      for (const [i, r] of pdRun(kind).rows.entries()) {
        expect(r.out).toHaveLength(PD_REQUESTS[i].output);
        expect(r.prefill.reduce((a, s) => a + s[2], 0)).toBe(PD_REQUESTS[i].prompt);
        expect(r.out[0]).toBe(r.prefill[r.prefill.length - 1][1]);
        expect(r.release).toBe(r.out[r.out.length - 1]);
      }
    }
  });
  it('the options: no transfer time leaves one decode step as the first gap, a larger budget lengthens the co-located gaps, one prefill slot serialises A and B', () => {
    const free = pdSimulate(PD_REQUESTS, 'disagg', { tx: 0 }).rows;
    expect(free[0].tx).toEqual([6, 6]);
    expect(free[0].out[1] - free[0].out[0]).toBe(2 + 2 / 16);
    const big = pdSimulate(PD_REQUESTS, 'colocated', { budget: 128 }).rows;
    expect(big[2].prefill.map((s) => s[2])).toEqual([127, 65]);
    expect(maxGap(big[0])).toBe(10);
    const one = pdSimulate(PD_REQUESTS, 'disagg', { slots: 1 }).rows;
    expect(one.map(ttft)).toEqual([4, 8, 16, 26]);
  });
  it('the decode GPU queues requests by the time their KV arrives, not by their original order', () => {
    const rows = pdSimulate(
      [
        { name: 'C', arrival: 0, prompt: 192, output: 4 },
        { name: 'A', arrival: 1, prompt: 32, output: 3 },
      ],
      'disagg',
    ).rows;
    expect(rows.map((r) => r.tx)).toEqual([
      [14, 20],
      [18, 19],
    ]);
    // A 的 KV 19 毫秒到，C 的 20 毫秒到：A 先在 decode 卡上跑一步
    expect(rows[1].out[1]).toBe(19 + 2 + 1 / 16);
  });
  it('readouts: one decimal; the geometry fits: every token inside the axis, the labels inside the board', () => {
    expect([20.3125, 8.0625, 31.75, 46.1875].map(fmtMs)).toEqual(['20.3', '8.1', '31.8', '46.2']);
    expect(pdX(PD.TMAX)).toBe(PD.X1);
    for (const kind of PD_KINDS) expect(pdRun(kind).end).toBeLessThan(PD.TMAX);
    expect(pdY(3) + PD.BAR + 4).toBeLessThan(PD.AXIS_Y - 4);
    expect(PD.AXIS_Y + 12).toBeLessThanOrEqual(PD.H - 3);
    expect(pdX(PD_TICKS[PD_TICKS.length - 1]) + 6).toBeLessThan(PD.W - 2 - 17);
  });
});

describe('PdTimelinePanel', () => {
  it('co-located: prefill chunks, GPU tags, the short waits of C and D for a step boundary, no transfer, readouts', () => {
    const out = renderToStaticMarkup(<PdTimelinePanel kind="colocated" />);
    expect(out).toContain('<div class="pdt" data-pdt="colocated">');
    expect(count(out, /<rect data-req=/g)).toBe(10);
    expect(count(out, /class="pdt__tx"/g)).toBe(0);
    expect(count(out, />卡1</g)).toBe(2);
    expect(count(out, />卡2</g)).toBe(2);
    expect(count(out, /class="pdt__wait" data-hl="queue"/g)).toBe(2);
    expect(count(out, /<circle data-req=/g)).toBe(32);
    expect(count(out, /class="pdt__gap" data-hl="gap"/g)).toBe(4);
    expect(count(out, /class="pdt__hit"/g)).toBe(6);
    // A 最长的一段间隔画在第 2、3 个 token 之间（C 的第一块 prefill 那一步），不是第一个间隔
    expect(out).toContain(`<line class="pdt__gapline" x1="${pdX(6.0625)}" x2="${pdX(12.0625)}" y1="${pdY(0) + PD.BAR + 4}"`);
    expect(out).toContain('<b data-v="ttft-C">20.3</b>');
    expect(out).toContain('<b data-v="gap-A">6.0</b>');
    expect(out).toContain('<b data-v="end">38.9</b>');
    expect(out).toContain('<b data-v="busy0">38.9</b>');
    expect(out).toContain('<b data-v="busy1">38.9</b>');
    expect(out).toContain('两张卡各跑了 ');
    expect(out).not.toContain('<!-- -->');
  });
  it('disaggregated: one prefill block and one transfer bar per request, D’s wait, no GPU tags, readouts', () => {
    const out = renderToStaticMarkup(<PdTimelinePanel kind="disagg" />);
    expect(out).toContain('<div class="pdt" data-pdt="disagg">');
    expect(count(out, /<rect data-req=/g)).toBe(4);
    expect(count(out, /<rect class="pdt__tx" data-hl="transfer" data-req="[A-D]"/g)).toBe(4);
    expect(count(out, />卡[12]</g)).toBe(0);
    expect(count(out, /class="pdt__wait" data-hl="queue"/g)).toBe(1);
    expect(count(out, /<circle data-req=/g)).toBe(32);
    expect(out).toContain('<b data-v="ttft-D">24.0</b>');
    expect(out).toContain('<b data-v="gap-C">8.3</b>');
    expect(out).toContain('<b data-v="gap-A">3.1</b>');
    expect(out).toContain('<b data-v="end">46.2</b>');
    expect(out).toContain('prefill 卡跑了 <b data-v="busy0">34.0</b>，decode 卡跑了 <b data-v="busy1">31.8</b> 毫秒');
    expect(count(out, /class="pdt__cell" data-hl="queue"/g)).toBe(4);
    expect(count(out, /class="pdt__cell" data-hl="gap"/g)).toBe(4);
    expect(out).not.toContain('<!-- -->');
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/pd-disaggregation.test.tsx`
Expected：`Test Files  1 failed (1)`，`Error: Cannot find module '../../src/components/viz/PdTimelinePanel'`（或 `../../src/lib/pd-disaggregation`）。

- [ ] **Step 3: 两种部署的时间线**

新建 `src/lib/pd-disaggregation.ts`：

```ts
/**
 * pd-disaggregation「图示」：同样 4 个请求、同样两张 GPU，prefill 和 decode 放在一起和分开的时间线。
 * 一步的时间和 continuous-batching 的图一样是 2 + 0.0625 × 这一步处理的 token 数（毫秒，假设），调度直接用 continuous-batching 的 simulate：
 * 放在一起：请求按到达顺序轮流分到两张卡（A、C 在第 1 张，B、D 在第 2 张），每张卡最多同时跑 4 个请求，用 chunked prefill，每一步最多 64 个 token；
 * 分开：prefill 卡用迭代级调度，整段 prompt 放进一步，每个请求只出第一个 token；KV 按每个 token 1/32 毫秒（假设）传给 decode 卡，
 * 传完才进 decode 卡的队列；decode 卡也用迭代级调度，只做 decode（prompt 记为 0、输出少一个）。
 * 示意：请求、预算和传输速度都是随手取的，1/32 和 1/16 一样在二进制里是精确的，读数没有舍入误差。
 */
import { simulate, type CbRequest, type CbResult, type CbStep } from './continuous-batching';

export type PdKind = 'colocated' | 'disagg';
export const PD_KINDS: readonly PdKind[] = ['colocated', 'disagg'];

/** 图里的 4 个请求：A、B 的 prompt 短、输出长，一开始就在；C、D 的 prompt 长、输出短，6 毫秒和 10 毫秒到达 */
export const PD_REQUESTS: readonly CbRequest[] = [
  { name: 'A', arrival: 0, prompt: 32, output: 12 },
  { name: 'B', arrival: 0, prompt: 32, output: 12 },
  { name: 'C', arrival: 6, prompt: 192, output: 4 },
  { name: 'D', arrival: 10, prompt: 192, output: 4 },
];
export const PD_SLOTS = 4;
export const PD_BUDGET = 64;
/** KV 传输：每个 token 的时间（毫秒，假设） */
export const PD_TX = 1 / 32;

export interface PdOptions {
  slots?: number;
  budget?: number;
  /** 每个 token 的 KV 传输时间（毫秒） */
  tx?: number;
}

/** 一个请求在图里的一行；release 是离开最后那张卡的时间，所以 continuous-batching 的 ttft、maxGap 也能用 */
export interface PdRow extends CbResult {
  /** 放在一起时在第几张卡上（0、1）；分开时 prefill 都在 prefill 卡上，记为 null */
  gpu: number | null;
  /** prefill 落在哪几步：[开始, 结束, token 数] */
  prefill: [number, number, number][];
  /** KV 传输：[开始, 结束]；放在一起时没有 */
  tx: [number, number] | null;
}
export interface PdRun {
  rows: PdRow[];
  /** 最后一个 token 的时间 */
  end: number;
  /** 两张卡各自在跑的时间（毫秒）：放在一起时是第 1、2 张卡，分开时是 prefill 卡、decode 卡 */
  busy: [number, number];
}

const spans = (steps: CbStep[], name: string): [number, number, number][] =>
  steps.flatMap((s) => s.work.filter((w) => w.name === name && w.kind === 'prefill').map((w): [number, number, number] => [s.start, s.end, w.tokens]));
const busyOf = (steps: CbStep[]): number => steps.reduce((a, s) => a + (s.end - s.start), 0);

export function pdSimulate(requests: readonly CbRequest[], kind: PdKind, opts: PdOptions = {}): PdRun {
  const { slots = PD_SLOTS, budget = PD_BUDGET, tx = PD_TX } = opts;
  if (kind === 'colocated') {
    const byName = new Map<string, PdRow>();
    const busy: [number, number] = [0, 0];
    for (const gpu of [0, 1]) {
      const { reqs, steps } = simulate(
        requests.filter((_, i) => i % 2 === gpu),
        'chunked',
        { slots, budget },
      );
      busy[gpu] = busyOf(steps);
      for (const r of reqs) byName.set(r.name, { ...r, gpu, prefill: spans(steps, r.name), tx: null });
    }
    const rows = requests.map((r) => byName.get(r.name)!);
    return { rows, end: Math.max(...rows.map((r) => r.out[r.out.length - 1])), busy };
  }
  const pre = simulate(
    requests.map((r) => ({ ...r, output: 1 })),
    'iteration',
    { slots },
  );
  const ready = requests.map((r, i) => ({ name: r.name, arrival: pre.reqs[i].out[0] + r.prompt * tx, prompt: 0, output: r.output - 1 }));
  // decode 卡按 KV 传完的先后排队，不按请求原来的到达顺序
  const dec = simulate(
    [...ready].sort((a, b) => a.arrival - b.arrival),
    'iteration',
    { slots },
  );
  const rows = requests.map((r, i): PdRow => {
    const p = pre.reqs[i];
    const d = dec.reqs.find((x) => x.name === r.name)!;
    return { ...r, admit: p.admit, out: [p.out[0], ...d.out], release: d.release, gpu: null, prefill: spans(pre.steps, r.name), tx: [p.out[0], ready[i].arrival] };
  });
  return { rows, end: Math.max(...rows.map((r) => r.release)), busy: [busyOf(pre.steps), busyOf(dec.steps)] };
}

const RUNS = new Map<PdKind, PdRun>();
/** 图里那一组请求的结果（缓存） */
export function pdRun(kind: PdKind): PdRun {
  if (!RUNS.has(kind)) RUNS.set(kind, pdSimulate(PD_REQUESTS, kind));
  return RUNS.get(kind)!;
}

/** 几何（viewBox 260 × 126）：左边一列是请求名（放在一起时后面跟着第几张卡），时间轴 0 到 48 毫秒；4 行，每行 24；单位「毫秒」写在刻度那一行的最右边 */
export const PD = {
  W: 260,
  H: 126,
  X0: 34,
  X1: 254,
  TMAX: 48,
  Y0: 8,
  ROW: 24,
  BAR: 10,
  AXIS_Y: 106,
} as const;
export const pdX = (t: number): number => PD.X0 + ((PD.X1 - PD.X0) * t) / PD.TMAX;
export const pdY = (i: number): number => PD.Y0 + i * PD.ROW;
/** 时间轴的刻度 */
export const PD_TICKS = [0, 10, 20, 30, 40] as const;
```

两种部署都用 continuous-batching 的 `simulate`，一步的时间还是 $2 + n/16$ 毫秒（Design decision 4），所以读数是二进制里精确的小数，单元测试直接比 `toEqual`。放在一起：请求按到达顺序轮流分到两张卡（A、C 在第 1 张，B、D 在第 2 张），每张卡各跑一次 `'chunked'`，预算 64：C、D 的 prompt 分 63、63、63、3 四块，和同一张卡上 A、B 的 decode 挤在同一步，这几步各 6 毫秒，A、B 最长隔 6 毫秒。分开：prefill 卡跑 `'iteration'`，每个请求的输出记为 1 个（只出第一个 token），整段 prompt 放进一步；KV 在 prefill 做完以后整段传，按每个 token 1/32 毫秒；decode 卡也跑 `'iteration'`，prompt 记为 0、输出少一个，按 KV 传完的先后排队（不排序的话，后到的请求的 KV 先传完也要排在后面）。D 在 10 毫秒到达时 prefill 卡在做 C，等到 20 毫秒，TTFT 24 毫秒；每个请求最长的一段都是第一个间隔（KV 传输加 decode 卡的一步）。`PdRow` 直接扩展 `CbResult`（`release` 是离开最后那张卡的时间），continuous-batching 的 `ttft`、`maxGap`、`maxGapAt` 拿来就能用。

- [ ] **Step 4: 组件**

新建 `src/components/viz/PdTimelinePanel.tsx`：

```tsx
import { fmtMs, maxGap, maxGapAt, ttft } from '../../lib/continuous-batching';
import { PD, PD_BUDGET, PD_TICKS, pdRun, pdX, pdY, type PdKind } from '../../lib/pd-disaggregation';
import { Board } from './primitives/Board';

interface Props {
  kind: PdKind;
}

const LABEL: Record<PdKind, string> = {
  colocated: `放在一起：A、C 在第 1 张卡上，B、D 在第 2 张卡上，每张卡既做 prefill 又做 decode，用 chunked prefill，每一步最多 ${PD_BUDGET} 个 token；C、D 的 prompt 分块做的那几步，同一张卡上 A、B 的 decode 也跟着变慢`,
  disagg: '分开：一张卡只做 prefill，一张卡只做 decode；prefill 卡做完一个请求的 prompt 就出第一个 token，把 KV 传给 decode 卡，decode 卡每一步只有 decode；10 毫秒到达的 D 要等 prefill 卡做完 C',
};

/**
 * pd-disaggregation 页 Compare 面板（静态）：4 行是 4 个请求，横轴是时间（0 到 48 毫秒）。
 * 主色的块是 prefill（放在一起时一块是一步的那一份），点是输出的 token，虚线是排队，警示色的横条是 KV 传输（只在分开时有）；
 * 每个请求最长的那段间隔在下面画一条警示色的线。
 * 联动 key：gap（最长间隔的线、最大间隔那一列读数 ↔ 维度表「decode 的间隔」）；transfer（KV 传输的横条 ↔「KV 传输」↔ kv_transfer_time 的 return）；
 * queue（排队的虚线、TTFT 那一列读数 ↔「负载」↔ pd_ratio 的 return）。
 */
export default function PdTimelinePanel({ kind }: Props) {
  const { rows, end, busy } = pdRun(kind);
  const mid = (i: number) => pdY(i) + PD.BAR / 2;
  return (
    <div className="pdt" data-pdt={kind}>
      <Board width={PD.W} height={PD.H} label={LABEL[kind]} framed={false}>
        {rows.map((r, i) => (
          <g key={r.name}>
            <text className="pdt__name" x={r.gpu === null ? PD.X0 - 5 : PD.X0 - 19} y={mid(i) + 3} textAnchor="end">
              {r.name}
            </text>
            {r.gpu === null ? null : (
              <text className="pdt__gpu" x={PD.X0 - 3} y={mid(i) + 3} textAnchor="end">
                {`卡${r.gpu + 1}`}
              </text>
            )}
          </g>
        ))}
        {rows.map((r, i) =>
          r.admit > r.arrival ? (
            <g key={r.name} className="pdt__wait" data-hl="queue">
              <line className="pdt__hit" x1={pdX(r.arrival)} x2={pdX(r.admit)} y1={mid(i)} y2={mid(i)} />
              <line className="pdt__dash" x1={pdX(r.arrival)} x2={pdX(r.admit)} y1={mid(i)} y2={mid(i)} />
            </g>
          ) : null,
        )}
        <g className="pdt__pre">
          {rows.flatMap((r, i) =>
            r.prefill.map(([a, b, n]) => (
              <rect key={`${r.name}-${a}`} data-req={r.name} data-n={n} x={pdX(a) + 0.4} y={pdY(i)} width={pdX(b) - pdX(a) - 0.8} height={PD.BAR} rx={1.5} />
            )),
          )}
        </g>
        {rows.map((r, i) =>
          r.tx === null ? null : (
            <rect key={r.name} className="pdt__tx" data-hl="transfer" data-req={r.name} x={pdX(r.tx[0]) + 0.4} y={pdY(i) + 2} width={pdX(r.tx[1]) - pdX(r.tx[0]) - 0.8} height={PD.BAR - 4} rx={1} />
          ),
        )}
        <g className="pdt__toks">
          {rows.flatMap((r, i) => r.out.map((t, k) => <circle key={`${r.name}-${k}`} data-req={r.name} cx={pdX(t)} cy={mid(i)} r={1.7} />))}
        </g>
        {rows.map((r, i) => {
          const k = maxGapAt(r);
          const y = pdY(i) + PD.BAR + 4;
          return (
            <g key={r.name} className="pdt__gap" data-hl="gap" data-req={r.name}>
              <line className="pdt__hit" x1={pdX(r.out[k])} x2={pdX(r.out[k + 1])} y1={y} y2={y} />
              <line className="pdt__gapline" x1={pdX(r.out[k])} x2={pdX(r.out[k + 1])} y1={y} y2={y} />
            </g>
          );
        })}
        <g className="pdt__axis">
          <line x1={PD.X0} x2={PD.X1} y1={PD.AXIS_Y} y2={PD.AXIS_Y} />
          {PD_TICKS.map((t) => (
            <g key={t}>
              <line x1={pdX(t)} x2={pdX(t)} y1={PD.AXIS_Y} y2={PD.AXIS_Y + 3} />
              <text x={pdX(t)} y={PD.AXIS_Y + 12} textAnchor="middle">
                {String(t)}
              </text>
            </g>
          ))}
          <text x={PD.W - 2} y={PD.AXIS_Y + 12} textAnchor="end">
            毫秒
          </text>
        </g>
      </Board>
      <div className="pdt__read mono">
        <div className="pdt__grid">
          <span className="pdt__h">请求</span>
          <span className="pdt__h">TTFT</span>
          <span className="pdt__h">最大间隔</span>
          {rows.map((r) => [
            <span key={`${r.name}-n`}>{r.name}</span>,
            <span key={`${r.name}-t`} className="pdt__cell" data-hl="queue">
              <b data-v={`ttft-${r.name}`}>{fmtMs(ttft(r))}</b>
            </span>,
            <span key={`${r.name}-g`} className="pdt__cell" data-hl="gap">
              <b data-v={`gap-${r.name}`}>{fmtMs(maxGap(r))}</b>
            </span>,
          ])}
        </div>
        <p className="pdt__row">
          {'全部做完 '}
          <b data-v="end">{fmtMs(end)}</b>
          {kind === 'colocated' ? ' 毫秒；两张卡各跑了 ' : ' 毫秒；prefill 卡跑了 '}
          <b data-v="busy0">{fmtMs(busy[0])}</b>
          {kind === 'colocated' ? '、' : '，decode 卡跑了 '}
          <b data-v="busy1">{fmtMs(busy[1])}</b>
          {' 毫秒'}
        </p>
      </div>
    </div>
  );
}
```

照 Task 1 的 `BatchTimelinePanel`：没有每一步的竖线（两张卡的步不对齐），多了 KV 传输的横条和放在一起时的卡号。排队的虚线只要 `admit > arrival` 就画：放在一起时 C、D 只等到这张卡的下一步开始（0.0625 和 0.1875 毫秒，看不出来），分开时 D 在 prefill 卡上等了 10 毫秒。

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/pd-disaggregation.test.tsx`
Expected：`Tests  8 passed (8)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- PdTimelinePanel（pd-disaggregation 的「图示」：4 个请求在两张卡上，prefill 和 decode 放在一起和分开的时间线） ---------- */
.cmp:has(.pdt) .cmp__panels { grid-auto-columns: minmax(0, 1fr); gap: 12px; }
.cmp:has(.pdt) .cmp__arrow { display: none; }
.pdt .viz-svg { max-width: 360px; margin: 6px auto 8px; }
.viz-svg .pdt__name { font-size: 9px; font-weight: 600; fill: var(--text); }
.viz-svg .pdt__gpu { font-size: 7.5px; fill: var(--text-2); }
.viz-svg .pdt__axis text { font-size: 8.5px; fill: var(--text-2); }
.pdt__axis line { stroke: var(--viz-muted); stroke-width: 0.8; }
.pdt__pre rect { fill: color-mix(in srgb, var(--accent) 28%, var(--surface)); stroke: var(--accent); stroke-width: 1; }
.pdt__toks circle { fill: var(--accent); }
/* 排队：虚线；KV 传输：警示色的横条 */
.pdt__dash { stroke: var(--text-2); stroke-width: 1; stroke-dasharray: 2 2; }
.pdt__tx { fill: var(--warn-bg); stroke: var(--warn-text); stroke-width: 1; }
.pdt__gapline { stroke: var(--warn-text); stroke-width: 1.5; }
/* 细线外面的透明命中层，指针落得上去 */
.viz-svg .pdt__hit, .viz-svg [data-hl-on] .pdt__hit { fill: none; stroke: transparent; stroke-width: 10px; }
.pdt__read { margin: 0; font-size: 0.78rem; line-height: 1.7; }
.pdt__grid { display: grid; grid-template-columns: auto minmax(0, 1fr) minmax(0, 1fr); gap: 0 6px; }
.pdt__h { color: var(--text-2); }
.pdt__cell { padding: 0 4px; border-radius: 4px; }
.pdt__read b { color: var(--accent); }
.pdt__cell[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
.pdt__row { margin: 4px 0 0; }
```

两个面板并排，比 continuous-batching 的三个面板宽，SVG 最宽 360px。KV 传输的横条用 `--warn-bg` 填充、`--warn-text` 描边（和 paged-attention 的浪费的槽同一组颜色）。本计划不加新的文字和背景组合，`tests/unit/contrast.test.ts` 不用改。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/pd-disaggregation.test.tsx`，看到失败后恢复（先 `cp src/lib/pd-disaggregation.ts .superpowers/sdd/8b-logs/pd-disaggregation.ts.bak`、`cp src/components/viz/PdTimelinePanel.tsx .superpowers/sdd/8b-logs/PdTimelinePanel.tsx.bak`，看完 `cp` 回来，再 `cmp` 确认一样）：
1. decode 卡不按 KV 传完的先后排队：`[...ready].sort((a, b) => a.arrival - b.arrival)` 改成 `[...ready]`：`1 failed`。
2. 放在一起时前两个请求分到同一张卡：`requests.filter((_, i) => i % 2 === gpu)` 改成 `requests.filter((_, i) => Math.floor(i / 2) === gpu)`：`4 failed`。
3. 忘了 KV 传输：`pre.reqs[i].out[0] + r.prompt * tx` 改成 `pre.reqs[i].out[0]`：`3 failed`。
4. decode 卡多出一个 token：`output: r.output - 1` 改成 `output: r.output`：`4 failed`。
5. 放在一起时不切块：`'chunked',`（`requests.filter` 那一次 `simulate` 的第二个参数）改成 `'iteration',`：`3 failed`。
6. prefill 卡也切块：`requests.map((r) => ({ ...r, output: 1 })),` 下一行的 `'iteration',` 改成 `'chunked',`：`5 failed`。
7. decode 卡的时间用错：`busy: [busyOf(pre.steps), busyOf(dec.steps)]` 改成 `busy: [busyOf(pre.steps), busyOf(pre.steps)]`：`2 failed`。
8. （组件）卡号从 0 数：`` {`卡${r.gpu + 1}`} `` 改成 `` {`卡${r.gpu}`} ``：`1 failed`。
9. （组件）没等也画排队：`r.admit > r.arrival ?` 改成 `r.admit >= r.arrival ?`：`2 failed`。
10. （组件）decode 卡的读数写成 prefill 卡的：`<b data-v="busy1">{fmtMs(busy[1])}</b>` 改成 `<b data-v="busy1">{fmtMs(busy[0])}</b>`：`1 failed`。
11. （组件）最长的间隔总画在第一个：`const k = maxGapAt(r);` 改成 `const k = 0;`：`1 failed`（放在一起时 A 最长的一段在第 2、3 个 token 之间）。

- [ ] **Step 8: README**

`README.md`，图组件清单，在 `MlpBackpropStepper` 那一条前面（Task 5 加的 `KvTierExplorer` 那一条后面）：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `PdTimelinePanel`（pd-disaggregation，`kind`：`colocated` / `disagg`，静态）：Compare 面板，同样 4 个请求（A、B 一开始就在，prompt 32，输出 12 个 token；C、D 在 6 毫秒和 10 毫秒到达，prompt 192，输出 4 个）、同样两张卡，prefill 和 decode 放在一起和分开的时间线；一步的时间和 `BatchTimelinePanel` 一样按假设的 2 + 0.0625 × token 数毫秒算（示意），调度直接用 `src/lib/continuous-batching.ts` 的 `simulate`。放在一起：A、C 在第 1 张卡、B、D 在第 2 张卡，每张卡最多同时跑 4 个请求，chunked prefill 每一步最多 64 个 token，C、D 的 prompt 分 63、63、63、3 四块，同一张卡上 A、B 最长隔 6.0 毫秒，C、D 的 TTFT 20.3、20.4 毫秒。分开：一张 prefill 卡整段做 prompt、只出第一个 token，KV 按每个 token 1/32 毫秒（假设）传给 decode 卡，decode 卡只做 decode、按 KV 传完的先后排队；A、B 之后的间隔只有 2.1 毫秒左右，最长的一段是第一个间隔（KV 传输加一步），C 的 TTFT 14.0 毫秒，D 在 prefill 卡上等 C 等了 10 毫秒、TTFT 24.0 毫秒，全部做完 46.2 毫秒（放在一起是 38.9）。主色的块是 prefill，点是输出的 token，虚线是排队，警示色的横条是 KV 传输，每个请求最长的一段间隔在下面画一条警示色的线；放在一起时请求名后面写第几张卡。下面的读数是每个请求的 TTFT 和最大间隔、全部做完的时间和两张卡各自在跑的时间。联动 key：`gap`（最长间隔的线和最大间隔那一列）、`transfer`（KV 传输的横条）、`queue`（排队的虚线和 TTFT 那一列）。数据和几何在 `src/lib/pd-disaggregation.ts`；读数是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `pdt__` 一节。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  91 passed (91)`、`Tests  690 passed (690)`；pytest `473 passed`；`68 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`893 passed`、`11 skipped`（这个任务只加单元测试）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/pd-disaggregation.ts src/components/viz/PdTimelinePanel.tsx tests/unit/pd-disaggregation.test.tsx src/styles/viz.css README.md
git commit -m "feat: PdTimelinePanel for pd-disaggregation (the same four requests on the same two GPUs, prefill and decode co-located with chunked prefill on each GPU against one prefill-only and one decode-only GPU with the KV sent between them, built on the continuous-batching simulator: steadier decode gaps, a queue on the prefill GPU and the transfer in the first gap)"
```

---

### Task 8: pd-disaggregation 知识点（KV 传输、prefill 排队和卡数配比的纯 Python 解法 + 页面 + E2E），inference 模块的第七页；登记 `PD`；从 prefill-decode、continuous-batching、kv-tiered-cache 指过来

**推荐模型：** standard（内容照抄；已有的页只加一句和 `related`）

**Files:**
- Create: `solutions/inference/pd_disaggregation.py`、`solutions/inference/test_pd_disaggregation.py`、`tests/e2e/pd-disaggregation.spec.ts`、`src/content/topics/inference/pd-disaggregation.mdx`
- Modify: `src/data/glossary.ts`（`PD`）、`src/content/topics/inference/prefill-decode.mdx`（一句和 `related`，8a 的页）、`src/content/topics/inference/continuous-batching.mdx`（一句和 `related`，Task 2 的页）、`src/content/topics/inference/kv-tiered-cache.mdx`（一句和 `related`，Task 6 的页）、`tests/e2e/prefill-decode.spec.ts`（8a 的 spec）、`tests/e2e/continuous-batching.spec.ts`（Task 2 的 spec）、`tests/e2e/kv-tiered-cache.spec.ts`（Task 6 的 spec）、`README.md`（联动 key、现有的解法）

**Interfaces:**
- Consumes：Task 7 的 `PdTimelinePanel`（`kind="colocated"`、`kind="disagg"`，静态）和它的联动 key `gap`、`transfer`、`queue`；`Compare`、`ComparePanel`、`AnnotatedCode`、`Callout`；Task 6 登记的 `RDMA`（本页没用到）。
- Produces：
  - `kv_transfer_time(tokens, kv_per_token, bandwidth, layers, prefill_time, layerwise=True)`（prefill 做完以后还要等的秒数）、`prefill_ttft(rate, service)`（M/D/1 的平均 TTFT，负载到 1 时 `math.inf`）、`pd_ratio(rate, prompt, output, prefill_tokens_per_s, decode_tokens_per_s)` → `(prefill 卡数, decode 卡数)`。纯 Python，不 import 别的解法。
  - 页面 `inference/pd-disaggregation`（标题「PD 分离：prefill 与 decode 分到不同的 GPU」），题目 id：`pd-disagg-why`（概念）、`pd-disagg-compare`（对比）、`pd-disagg-transfer`（计算）、`pd-disagg-ratio`（开放）、`pd-disagg-code`（手撕）。`related: [prefill-decode, continuous-batching, kv-tiered-cache]`，三页都指回来。
  - 缩写表的 `PD`（`topic: 'pd-disaggregation'`）。
  - `@hl` 行：`transfer`（`kv_transfer_time` 的 return）、`queue`（`prefill_ttft` 的 return）。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/inference/test_pd_disaggregation.py`：

```python
import math

import pytest

from pd_disaggregation import kv_transfer_time, pd_ratio, prefill_ttft

# pd-disaggregation 页的计算题：8B 的 GQA 模型（32 层，每个 token 的 KV 128 KiB），prompt 2048 个 token，
# 假设的 GPU 600 TFLOPs/s 上 prefill 约 56.4 毫秒
KV, L, T = 131072, 32, 2048
PREFILL = (2 * 8e9 * T + 4 * 4096 * 32 * T * (T + 1) / 2) / 600e12


def test_whole_transfer_waits_for_the_whole_kv():
    assert kv_transfer_time(T, KV, 50e9, L, PREFILL, layerwise=False) == pytest.approx(T * KV / 50e9)
    assert kv_transfer_time(T, KV, 50e9, L, PREFILL, layerwise=False) == pytest.approx(5.369e-3, rel=1e-3)


def test_layerwise_transfer_hides_behind_compute_when_each_layer_sends_faster_than_it_computes():
    # 400 Gbps：每层传 0.168 毫秒、算 1.76 毫秒，只露出最后一层
    x = T * KV / 50e9 / L
    assert x < PREFILL / L
    assert kv_transfer_time(T, KV, 50e9, L, PREFILL) == pytest.approx(x)


def test_layerwise_transfer_queues_up_when_each_layer_sends_slower_than_it_computes():
    # 25 Gbps：每层传 2.68 毫秒，比算一层的 1.76 毫秒慢，每层多出来的都攒到最后
    bw = 25e9 / 8
    total, c = T * KV / bw, PREFILL / L
    x = total / L
    assert x > c
    assert kv_transfer_time(T, KV, bw, L, PREFILL) == pytest.approx(x + (L - 1) * (x - c))
    assert kv_transfer_time(T, KV, bw, L, PREFILL) == pytest.approx(31.3e-3, rel=1e-2)
    assert kv_transfer_time(T, KV, bw, L, PREFILL, layerwise=False) == pytest.approx(85.9e-3, rel=1e-2)


def test_layerwise_is_never_worse_than_whole_and_never_better_than_one_layer():
    for bw in [1e9, 3.125e9, 12.5e9, 50e9, 400e9]:
        whole = kv_transfer_time(T, KV, bw, L, PREFILL, layerwise=False)
        layered = kv_transfer_time(T, KV, bw, L, PREFILL)
        assert whole / L <= layered + 1e-15
        assert layered <= whole + 1e-15


def test_prefill_ttft_is_the_md1_queue_plus_the_prefill():
    d = 0.1
    assert prefill_ttft(0, d) == d
    assert prefill_ttft(5, d) == pytest.approx(d + 5 * d * d / (2 * (1 - 5 * d)))
    assert prefill_ttft(5, d) == pytest.approx(0.15)
    waits = [prefill_ttft(r, d) for r in [0, 2, 4, 6, 8, 9, 9.9]]
    assert waits == sorted(waits)
    assert prefill_ttft(10, d) == math.inf
    assert prefill_ttft(12, d) == math.inf


def test_pd_ratio_matches_distserve_two_prefill_and_one_decode():
    # DistServe 的例子：13B 模型，输入 512、输出 64；一张卡单独做 prefill 能到 5.6 个请求每秒，单独做 decode 能到 10
    assert pd_ratio(10, 512, 64, 5.6 * 512, 10 * 64) == (2, 1)


def test_pd_ratio_rounds_up_and_follows_the_prompt_to_output_ratio():
    assert pd_ratio(1, 1000, 100, 1000, 100) == (1, 1)
    assert pd_ratio(1.01, 1000, 100, 1000, 100) == (2, 2)
    # 长 prompt、短输出要更多 prefill 卡；反过来要更多 decode 卡
    assert pd_ratio(20, 8000, 200, 40000, 2000) == (4, 2)
    assert pd_ratio(20, 500, 2000, 40000, 2000) == (1, 20)
```

模型和 GPU 照 prefill-decode 的 8B GQA 模型和假设的 600 TFLOPs/s（和本页的计算题一样）：prompt 2048 个 token 的 KV 256 MiB，prefill 约 56.4 毫秒、每层 1.76 毫秒。400 Gbps 时每层传 0.168 毫秒，比算得快；25 Gbps 时每层 2.68 毫秒，比算得慢：按层传的 `max` 两边都走到。`pd_ratio` 的第一组数是 DistServe 的例子（2401.09670 v3 §1，13B、输入 512、输出 64，一张卡做 prefill 每秒 5.6 个请求、做 decode 每秒 10 个），配出 2 张 prefill 卡、1 张 decode 卡。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/inference/test_pd_disaggregation.py`
Expected：`1 error`，收集时 `ModuleNotFoundError: No module named 'pd_disaggregation'`。

- [ ] **Step 3: 实现**

新建 `solutions/inference/pd_disaggregation.py`：

```python
"""PD 分离的三笔账：KV 从 prefill 卡传到 decode 卡，整段传和按层边算边传各露出多少时间；
prefill 卡排队以后 TTFT 是多少（DistServe 用的 M/D/1 排队模型）；按请求率配多少张 prefill 卡、多少张 decode 卡。
纯 Python；时间的单位是秒，带宽是字节 / 秒。"""
import math


# @region:main
def kv_transfer_time(tokens, kv_per_token, bandwidth, layers, prefill_time,
                     layerwise=True):
    # @step:1 一共要传 tokens × kv_per_token 个字节；整段传时 prefill 做完才开始，这段时间全部露在外面
    total = tokens * kv_per_token / bandwidth
    if not layerwise:
        return total
    # @step:2 按层传：第 l 层算完就传这一层，每层传 x、算 c；x ≤ c 时只露出最后一层的 x
    x, c = total / layers, prefill_time / layers
    # ⚠️ x > c 时传输排起队，每层多出 x − c，露出来的是 x + (L − 1)(x − c)，不是 x
    return x + (layers - 1) * max(0.0, x - c)  # @hl:transfer


def prefill_ttft(rate, service):
    # @step:3 请求按泊松过程到达、每个 prefill 固定要 service 秒：M/D/1 队列，平均排队 R·D² / (2(1 − R·D))
    load = rate * service
    if load >= 1:
        return math.inf
    return service + rate * service * service / (2 * (1 - load))  # @hl:queue


def pd_ratio(rate, prompt, output, prefill_tokens_per_s, decode_tokens_per_s):
    # @step:4 每秒要 prefill rate × prompt 个 token、decode rate × output 个 token，各除以一张卡在 SLO 内的吞吐
    n_prefill = math.ceil(rate * prompt / prefill_tokens_per_s)
    n_decode = math.ceil(rate * output / decode_tokens_per_s)
    # 💡 两个数一般不相等：prompt 长、输出短的负载要更多 prefill 卡，反过来要更多 decode 卡
    return n_prefill, n_decode
# @endregion
```

按层传是一条两段的流水线：第 $l$ 层的传输要等这一层算完，也要等上一层传完。每层传 $x$、算 $c$ 时，最后一层传完比 prefill 做完晚 $x + (L-1)\max(0, x-c)$。M/D/1 的平均等待是 $R D^2 / (2(1 - RD))$（DistServe §3.1 用的排队模型）。`kv_transfer_time` 的签名折成两行，1280 宽时 AnnotatedCode 不滚动。

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm run test:py -- solutions/inference/test_pd_disaggregation.py`
Expected：`7 passed`。

Run: `npm run test:py`
Expected：`480 passed`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

先执行 `find solutions -name __pycache__ -prune -exec rm -rf {} +`。改之前 `cp solutions/inference/pd_disaggregation.py .superpowers/sdd/8b-logs/pd_disaggregation.py.bak`。每次只做一处改动（原文在文件里恰好出现一次），跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/inference/test_pd_disaggregation.py -o addopts=`，看完 `cp .superpowers/sdd/8b-logs/pd_disaggregation.py.bak solutions/inference/pd_disaggregation.py` 改回去：
1. 按层传只露出最后一层：把 `return x + (layers - 1) * max(0.0, x - c)` 改成 `return x`。Expected：`1 failed, 6 passed`（`test_layerwise_transfer_queues_up_when_each_layer_sends_slower_than_it_computes`）。这就是 ⚠️ 注释说的那个错误。
2. 传得比算得快时也减：把 `max(0.0, x - c)` 改成 `(x - c)`。Expected：`2 failed, 5 passed`（`test_layerwise_transfer_hides_behind_compute_when_each_layer_sends_faster_than_it_computes`、`test_layerwise_is_never_worse_than_whole_and_never_better_than_one_layer`）。
3. 多算了一层：把 `(layers - 1) * max` 改成 `layers * max`。Expected：`1 failed, 6 passed`（`test_layerwise_transfer_queues_up_when_each_layer_sends_slower_than_it_computes`）。
4. 不分整段传和按层传：删掉 `    if not layerwise:` 和下一行 `        return total` 这两行。Expected：`2 failed, 5 passed`（`test_whole_transfer_waits_for_the_whole_kv`、`test_layerwise_transfer_queues_up_when_each_layer_sends_slower_than_it_computes`）。
5. 每层的计算时间没除以层数：把 `x, c = total / layers, prefill_time / layers` 改成 `x, c = total / layers, prefill_time`。Expected：`1 failed, 6 passed`（`test_layerwise_transfer_queues_up_when_each_layer_sends_slower_than_it_computes`）。
6. M/D/1 的等待少除以 2：把 `(2 * (1 - load))` 改成 `(1 - load)`。Expected：`1 failed, 6 passed`（`test_prefill_ttft_is_the_md1_queue_plus_the_prefill`）。
7. 负载正好是 1 时不返回无穷大：把 `if load >= 1:` 改成 `if load > 1:`。Expected：`1 failed, 6 passed`（同上，除以 0）。
8. TTFT 忘了加上 prefill 本身：把 `return service + rate * service * service` 改成 `return rate * service * service`。Expected：`1 failed, 6 passed`（同上）。
9. 卡数四舍五入：把 `n_prefill = math.ceil(rate * prompt / prefill_tokens_per_s)` 改成 `n_prefill = round(rate * prompt / prefill_tokens_per_s)`。Expected：`1 failed, 6 passed`（`test_pd_ratio_rounds_up_and_follows_the_prompt_to_output_ratio`；DistServe 的例子 1.79 张四舍五入也是 2，抓不住）。
10. decode 卡按 prompt 长度配：把 `n_decode = math.ceil(rate * output / decode_tokens_per_s)` 改成 `n_decode = math.ceil(rate * prompt / decode_tokens_per_s)`。Expected：`2 failed, 5 passed`（`test_pd_ratio_matches_distserve_two_prefill_and_one_decode`、`test_pd_ratio_rounds_up_and_follows_the_prompt_to_output_ratio`）。

恢复后 `cmp .superpowers/sdd/8b-logs/pd_disaggregation.py.bak solutions/inference/pd_disaggregation.py` 没有输出，再跑一次，`7 passed`。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/pd-disaggregation.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'inference/pd-disaggregation/';
const TITLE = 'PD 分离：prefill 与 decode 分到不同的 GPU';
const CODE = 'figure.ac';
const NAMES = ['放在一起', '分开'];
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

/**
 * D43：按实际渲染的字宽量（viewBox 宽 260）。放在一起时请求名右对齐在 x = 15、卡号右对齐在 x = 31，分开时请求名右对齐在 x = 29，左边都留 1.5；
 * 卡号的左边到请求名的右边为止；刻度的数居中在刻度上，相邻刻度隔 45.8，每个数不超过 17；单位「毫秒」右对齐在 x = 258，左边到「40」的右边（约 x = 222）为止。
 */
async function expectLabelsFit(fig: Locator) {
  const m = await fig.evaluate((root) => {
    const len = (t: Element) => (t as SVGTextContentElement).getComputedTextLength();
    const all = (sel: string, room: (t: Element) => number) => [...root.querySelectorAll(sel)].map((t) => ({ label: t.textContent, len: len(t), room: room(t) }));
    return [
      ...all('[data-pdt="colocated"] .pdt__name', () => 15 - 1.5),
      ...all('[data-pdt="disagg"] .pdt__name', () => 29 - 1.5),
      ...all('.pdt__gpu', () => 31 - 15 - 1),
      ...all('.pdt__axis text', (t) => (t.textContent === '毫秒' ? 258 - 222 : 17)),
    ];
  });
  expect(m.length).toBe(8 + 4 + 12);
  for (const x of m) expect(x.len, `"${x.label}"`).toBeLessThanOrEqual(x.room);
}

/** 对准细线外面的透明命中线：线的中点往下 3px，在细线外面，还在 10px 宽的命中线里 */
async function pointAtHit(page: Page, hit: Locator, mobile: boolean) {
  await hit.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  const xy = await hit.evaluate((el) => {
    const l = el as SVGLineElement;
    const x = (l.x1.baseVal.value + l.x2.baseVal.value) / 2;
    const y = l.y1.baseVal.value;
    const m = l.getScreenCTM()!;
    return { x: m.a * x + m.c * y + m.e, y: m.b * x + m.d * y + m.f + 3 };
  });
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy)).toBe('pdt__hit');
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}

test('the two panels: prefill blocks, transfer bars, waits, GPU tags, and the TTFT and longest gap of every request', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(NAMES);
  for (const [name, pre, tx, waits, ttft, gap, end, busy] of [
    ['放在一起', 10, 0, 2, ['4.0', '4.0', '20.3', '20.4'], ['6.0', '6.0', '2.1', '2.1'], '38.9', ['38.9', '38.9']],
    ['分开', 4, 4, 1, ['6.0', '6.0', '14.0', '24.0'], ['3.1', '3.1', '8.3', '8.1'], '46.2', ['34.0', '31.8']],
  ] as const) {
    const p = panel(page, name);
    await expect(p.locator('.pdt__pre rect'), name).toHaveCount(pre);
    await expect(p.locator('.pdt__tx'), name).toHaveCount(tx);
    await expect(p.locator('.pdt__wait'), name).toHaveCount(waits);
    await expect(p.locator('.pdt__toks circle'), name).toHaveCount(32);
    await expect(p.locator('.pdt__gap'), name).toHaveCount(4);
    await expect(p.locator('.pdt__name'), name).toHaveText(['A', 'B', 'C', 'D']);
    await expect(p.locator('[data-v^="ttft-"]'), name).toHaveText([...ttft]);
    await expect(p.locator('[data-v^="gap-"]'), name).toHaveText([...gap]);
    await expect(p.locator('[data-v="end"]'), name).toHaveText(end);
    await expect(p.locator('[data-v^="busy"]'), name).toHaveText([...busy]);
  }
  await expect(panel(page, '放在一起').locator('.pdt__gpu')).toHaveText(['卡1', '卡2', '卡1', '卡2']);
  await expect(panel(page, '分开').locator('.pdt__gpu')).toHaveCount(0);
  // 放在一起时 C 的 prompt 分四块；分开时 D 的排队从 10 毫秒到 20 毫秒
  await expect(panel(page, '放在一起').locator('.pdt__pre rect[data-req="C"]')).toHaveCount(4);
  await expect(panel(page, '分开').locator('.pdt__row')).toContainText('prefill 卡跑了 34.0，decode 卡跑了 31.8 毫秒');
  await expect(page.locator('figure.cmp thead th')).toHaveText(['做法', 'decode 的间隔', 'KV 传输', '并行方式', '利用率', '负载']);
  await expect(page.locator('figure.cmp tbody th')).toHaveText(NAMES);
});

test('pointing at a wait, a transfer bar or the longest gap lights the same thing in both panels, its readouts, its column and its line of code', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  await pointAtHit(page, panel(page, '分开').locator('.pdt__wait .pdt__hit'), mobile);
  // 两个面板里的 3 段排队、两个面板的 TTFT 一列（4 × 2）、维度表「负载」一列（表头和两格）、prefill_ttft 的 return
  await expect(page.locator('.pdt__wait[data-hl-on]')).toHaveCount(3);
  await expect(page.locator('.pdt__cell[data-hl-on]')).toHaveCount(8);
  await expect(page.locator('figure.cmp .cmp__table [data-hl-on]')).toHaveCount(3);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('return service + rate * service * service / (2 * (1 - load))');
  await expect(page.locator('[data-hl-on]')).toHaveCount(15);
  await point(panel(page, '分开').locator('.pdt__tx[data-req="C"]'), mobile);
  await expect(page.locator('.pdt__tx[data-hl-on]')).toHaveCount(4);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('return x + (layers - 1) * max(0.0, x - c)');
  await expect(page.locator('[data-hl-on]')).toHaveCount(8);
  await pointAtHit(page, panel(page, '放在一起').locator('.pdt__gap[data-req="A"] .pdt__hit'), mobile);
  // 8 条最长间隔的线、两个面板的最大间隔一列（4 × 2）、维度表「decode 的间隔」一列；代码里没有这一行
  await expect(page.locator('.pdt__gap[data-hl-on]')).toHaveCount(8);
  await expect(page.locator('.pdt__cell[data-hl-on]')).toHaveCount(8);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toHaveCount(0);
  await expect(page.locator('[data-hl-on]')).toHaveCount(19);
});

test('each linked line of the code lights its marks, readouts and column', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const code = page.locator(CODE);
  for (const [key, text, n] of [
    ['transfer', 'return x + (layers - 1) * max(0.0, x - c)', 8],
    ['queue', 'return service + rate * service * service / (2 * (1 - load))', 15],
  ] as const) {
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(text);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('the code is the cost model of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/inference/pd_disaggregation.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def kv_transfer_time(tokens, kv_per_token, bandwidth, layers, prefill_time,');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(5); // 4 个 @step，加上第 1 步之前的 def 两行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(2);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  for (const title of ['Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT', 'Continuous batching：迭代级调度与 chunked prefill', 'KV 分层缓存与卸载：显存、主机内存与固态硬盘', 'PagedAttention：分页的 KV cache、块表与写时复制']) {
    await expect(page.locator('.article'), title).toContainText(`「${title}」那一页`);
  }
});

test('the transfer bars and the longest gaps keep the warning stroke, the prefill blocks the accent in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const accent = await tokenColor(page, '--accent');
  const warn = await tokenColor(page, '--warn-text');
  for (const name of NAMES) {
    const p = panel(page, name);
    expect(await style(p.locator('.pdt__gapline').first(), 'stroke'), name).toBe(warn);
    expect(await style(p.locator('.pdt__pre rect').first(), 'stroke'), name).toBe(accent);
    expect(await style(p.locator('.pdt__toks circle').first(), 'fill'), name).toBe(accent);
    expect(await style(p.locator('[data-v="ttft-D"]'), 'color'), name).toBe(accent);
    expect(await style(p.locator('.pdt__name').first(), 'fill'), name).toBe(await tokenColor(page, '--text'));
  }
  expect(await style(panel(page, '分开').locator('.pdt__tx').first(), 'stroke')).toBe(warn);
  expect(await style(panel(page, '放在一起').locator('.pdt__gpu').first(), 'fill')).toBe(await tokenColor(page, '--text-2'));
});

test('the panels sit side by side on desktop and stack on mobile, with no arrows, and the timelines and labels fit', async ({ page }, info) => {
  await page.goto(URL);
  const [a, b] = await Promise.all(NAMES.map(async (n) => (await panel(page, n).locator('.cmp__panel').boundingBox())!));
  if (info.project.name === 'mobile') expect(b.y).toBeGreaterThan(a.y + a.height - 1);
  else expect(Math.abs(b.y - a.y)).toBeLessThan(1);
  expect(Math.abs(b.width - a.width)).toBeLessThan(1);
  for (const arrow of await page.locator('figure.cmp .cmp__arrow').all()) await expect(arrow).toBeHidden();
  for (const [name, box] of [
    [NAMES[0], a],
    [NAMES[1], b],
  ] as const) {
    const svg = (await panel(page, name).locator('.viz-svg').boundingBox())!;
    expect(svg.x, name).toBeGreaterThanOrEqual(box.x - 0.5);
    expect(svg.x + svg.width, name).toBeLessThanOrEqual(box.x + box.width + 0.5);
  }
  await expectLabelsFit(page.locator('figure.cmp'));
  await expectFiguresFit(page);
});

test('the glossary sends PD here; prefill-decode, continuous-batching and kv-tiered-cache point here', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('#gl-pd')).toHaveCount(1);
  await expect(page.locator('#gl-pd .gl-pop__link')).toHaveCount(0); // 当前页就是详解
  const others = ['inference/prefill-decode', 'inference/continuous-batching', 'inference/kv-tiered-cache'];
  await expect(page.locator('#related a')).toHaveCount(others.length);
  for (const other of others) {
    await expect(page.locator(`#related a[href$="${other}/"]`), other).toHaveCount(1);
    await page.goto(`${other}/`);
    await expect(page.locator('#related a[href$="inference/pd-disaggregation/"]'), other).toHaveCount(1);
    await expect(page.locator('.article'), other).toContainText(`「${TITLE}」那一页`);
    await expect(page.locator('#gl-pd .gl-pop__link'), other).toHaveAttribute('href', /inference\/pd-disaggregation\/$/);
    await page.goto(URL);
  }
});

test('the inference module lists pd-disaggregation seventh, with code', async ({ page }) => {
  await page.goto('inference/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 7)).toEqual(['prefill-decode', 'flash-attention', 'paged-attention', 'continuous-batching', 'prefix-caching', 'kv-tiered-cache', 'pd-disaggregation']);
  await expect(page.locator('article[data-topic="pd-disaggregation"]')).toContainText('5 道面试题 · 含手撕');
});
```

排队和最长间隔是细线，`pointAtHit()` 照 continuous-batching 的 spec 指它外面的透明命中线；KV 传输的横条是矩形，`point()` 直接指。`expectLabelsFit()` 照 continuous-batching 的 spec 按实际渲染的字宽量请求名、卡号和刻度。

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/pd-disaggregation.spec.ts`
Expected：`68 page(s) built`；`16 failed`（页面还不存在）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 8: 写页面**

新建 `src/content/topics/inference/pd-disaggregation.mdx`：

```mdx
---
title: PD 分离：prefill 与 decode 分到不同的 GPU
module: inference
order: 7
summary: 'prefill 一次算完整段 prompt，受算力限制，决定 TTFT；decode 每一步每个请求只出一个 token，受带宽限制，决定 TPOT。两段放在同一批卡上，新请求的 prefill 会拉长正在 decode 的请求的间隔，chunked prefill 能给它设上限，但消不掉；两段还只能共用一套并行方式和同一批卡。PD 分离把两段放到不同的 GPU 上：prefill 卡做完 prompt、出第一个 token，把 KV 传给 decode 卡，两边各按自己的 SLO 选并行方式和卡数。代价是 KV 要传，两边的卡数要配比，配得不对就一边排队、一边闲着'
keyPoints:
  - '为什么分：DistServe（2401.09670 v3）在一张 A100-80GB 上跑 13B 模型（输入 512、输出 64 个 token），90% 的请求同时满足两个 SLO 的前提下，放在一起时每秒约 1.6 个请求，单独做 prefill 能到 5.6、单独做 decode 能到 10；理想情况下 2 张卡做 prefill、1 张做 decode，每张卡 3.3，是放在一起的 2.1 倍。放在一起时两段还共用一套并行方式，资源要按两个 SLO 里更严的那个配'
  - 'KV 要传：DistServe 估算 `OPT-66B` 一个 512 token 的请求的 KV 约 1.13 GB，每秒 10 个请求就要 11.3 GB/s（约 90 Gbps）。它的测试机之间只有 25 Gbps，于是把 prefill 和 decode 的同一段层放在同一台机器上，KV 走机器内的 NVLink；`OPT-175B` 在 ShareGPT 上，传输不到所有请求总时间的 0.1%'
  - '按层传：Splitwise（2311.18677）和 Mooncake（2407.00079）在 prefill 算完每一层时就发出这一层的 KV，和后面层的计算重叠。每层传 $x$、算 $c$：$x \le c$ 时只露出最后一层，$x > c$ 时露出 $x + (L-1)(x-c)$。Splitwise 实测露出来的约 8 毫秒（A100，200 Gbps）和 5 毫秒（H100，400 Gbps），论文没写模型'
  - '卡数要配：prefill 卡按 $R\bar{p}$ 除以一张卡的 prefill 吞吐、decode 卡按 $R\bar{o}$ 除以一张卡的 decode 吞吐取整（$R$ 是请求率，$\bar{p}$、$\bar{o}$ 是平均 prompt 和输出长度）。DistServe 先用 M/D/1 排队模型分析，再用模拟器为两段分别搜并行方式和副本数；Mooncake 按 KV 命中和排队估 TTFT 选 prefill 实例，按负载选 decode 实例，decode 忙不过来时在 prefill 之前就拒绝请求'
  - '不总是更好：2605.28302（MoE 模型，128 张 B200，按模型估算，不是实测）比较放在一起用 chunked prefill、PD 分离、再把 attention 和 FFN 也分开三种做法，吞吐上多数情况是放在一起的最好，延迟上是 attention 和 FFN 也分开的那种最好。DistServe 自己也说，离线、不看延迟的任务和只有一两张卡的部署，不分开更简单'
stats:
  - { value: "2.1 倍", label: "DistServe 的例子（13B 模型、A100-80GB，输入 512、输出 64）：2 张卡做 prefill、1 张做 decode 时每张卡的 goodput 和放在一起时之比，理想情况下的估算" }
  - { value: "不到 0.1%", label: "DistServe：175B 的模型在 ShareGPT 上，KV 传输占所有请求总时间的比例（4 台 8 卡 A100-80GB，KV 走同一台机器里的 NVLink）" }
  - { value: "约 75%", label: "Mooncake：重放真实请求的 trace，10 个 prefill 实例加 10 个 decode 实例比 20 个 vLLM 实例多服务的请求（仿 LLaMA2-70B 结构的模型，TTFT 上限 30 秒）" }
questions:
  - id: pd-disagg-why
    type: 概念
    q: 为什么要把 prefill 和 decode 放到不同的 GPU 上？放在一起有哪些问题？chunked prefill 解决了哪些、没解决哪些？
    a: |
      **两段的性质不同。** prefill 一次算完整段 prompt，受算力限制，决定 TTFT；decode 每一步每个请求只出一个 token，要读一遍权重和这个请求的 KV，受显存带宽限制，决定 TPOT（见「Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT」那一页）。两段要的东西不一样，SLO 也不一样：聊天要首 token 快，也要后面的 token 匀。

      **放在一起的三个问题。** DistServe（2401.09670 v3 §2）：

      - **互相干扰**：新请求的 prefill 和正在 decode 的请求挤在同一步里，这一步变长，decode 的间隔被拉长；只先做 prefill，decode 就得停下来等（见「Continuous batching：迭代级调度与 chunked prefill」那一页）。
      - **并行方式绑在一起**：prefill 受算力限制，TTFT 的 SLO 紧时适合把一层切到更多卡上（张量并行）把它做快；decode 适合哪种并行要看 batch 多大。放在一起只能用同一套。
      - **资源按更严的配**：同一批卡要同时满足 TTFT 和 TPOT 两个 SLO，只能按更严的那个配，另一个常常配多了。

      **chunked prefill 解决了一半。** 每一步的 token 数有上限，decode 的间隔不会被整段 prompt 拉得很长；但 prefill 的块还是和 decode 挤在同一步里，DistServe §2.2 说这是拿 TTFT 换 TPOT，干扰消不掉。§2.3 还指出，把一段 prompt 切成 $N$ 块，第 $k$ 块要读前面 $k-1$ 块的 KV，一共读 $O(N^2)$ 块，不切只读 $O(N)$ 块，上下文越长越吃亏。

      **分开以后。** prefill 卡只做 prefill，decode 卡只做 decode，两边按各自的 SLO 选并行方式和卡数。DistServe 的例子：一张 A100-80GB、13B 模型、输入 512、输出 64，要求 90% 的请求两个 SLO 都达标，放在一起时 goodput（这个达标率下能服务的最大请求率）约每秒 1.6 个请求；单独测，一张卡做 prefill 能到 5.6，做 decode 能到 10。理想情况下 2 张卡做 prefill、1 张做 decode，一共每秒 10 个，每张卡 3.3，是放在一起的 2.1 倍。

      **代价。** KV 要从 prefill 卡传到 decode 卡；两边的卡数要按负载配，配得不对一边排队、一边闲着；系统多了一层调度。
  - id: pd-disagg-compare
    type: 对比
    q: 对照本页「图示」一节：同样 4 个请求、同样两张卡，放在一起和分开时，A、B 的间隔和 C、D 的 TTFT 各是多少？分开以后 D 为什么反而更慢？每个请求最长的那段间隔落在哪？
    a: |
      数都由图里的假设算出：一步的时间是 $2 + n/16$ 毫秒（$n$ 是这一步处理的 token 数），KV 每个 token 传 1/32 毫秒。

      - **放在一起**：A、C 在第 1 张卡上，B、D 在第 2 张卡上。C、D 的 prompt 各 192 个 token，按每一步 64 个 token 的预算分 63、63、63、3 四块，和 A、B 的 decode 挤在同一步里；这几步各 6 毫秒，A、B 最长隔 6.0 毫秒（只有 decode 时一步约 2.1 毫秒）。C、D 的 TTFT 是 20.3 和 20.4 毫秒。
      - **分开**：prefill 卡上 A、B 一起做（6 毫秒），C 一整段 14 毫秒，TTFT 14.0 毫秒，比放在一起快，因为不用切块，也不用和 decode 挤。decode 卡上每一步只有两三个 decode，A、B 之后的间隔都在 2.1 到 2.2 毫秒，干扰没了。
      - **D 更慢**：D 在 10 毫秒到达，prefill 卡正在做 C，D 要等到 20 毫秒，TTFT 24.0 毫秒，比放在一起的 20.4 毫秒慢。这组请求里 prompt 的计算多、输出少：prefill 卡一直在跑（34.0 毫秒），decode 卡只跑了 31.8 毫秒，中间还空着等 D 的 KV。一比一的卡数对这个负载不合适，要多配 prefill 卡。
      - **最长的间隔**：分开时每个请求最长的一段都是第一个间隔，因为 KV 传完才能进 decode 卡的下一步。A、B 的 KV 传 1 毫秒，第一个间隔 3.1 毫秒；C、D 传 6 毫秒，第一个间隔 8.3 和 8.1 毫秒。图里是 prefill 做完才整段传；按层传能把大部分藏到 prefill 后面（见本页「推导」一节）。

      全部做完：放在一起 38.9 毫秒，分开 46.2 毫秒。图里的请求很少、时间常数是随手取的，只用来看机制：分开换来稳定的间隔，代价是传输和两边卡数的配比。
  - id: pd-disagg-transfer
    type: 计算
    q: 按「Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT」那一页的 8B GQA 模型和假设的 GPU（600 TFLOPs/s）：（1）prompt 2048 个 token 的请求，KV 多大？prefill 要多久，平均每层多久？（2）prefill 卡和 decode 卡之间是 400 Gbps 和 25 Gbps 的网络时，整段传和按层传各露出多少时间？带宽至少要多大，按层传才只露出最后一层？（3）每秒 20 个这样的请求，传 KV 一共要多大的带宽？换成 MHA（32 个 KV head）呢？
    a: |
      （1）每个 token 的 KV 是 128 KiB（32 层 × 8 个 KV head × 128 维 × K、V 两份 × 2 字节），2048 个 token 是 256 MiB，约 0.268 GB。prefill 的线性层 $2 \times 8 \times 10^9 \times 2048 / (6 \times 10^{14}) \approx 54.6$ 毫秒，attention 约 1.8 毫秒，一共约 56.4 毫秒，平均每层 1.76 毫秒。

      （2）

      - **400 Gbps（50 GB/s）**：整段传 $0.268 / 50 \approx 5.37$ 毫秒；按层传每层 0.168 毫秒，比算一层的 1.76 毫秒快，只露出最后一层，约 0.17 毫秒。
      - **25 Gbps（3.125 GB/s）**：整段传约 85.9 毫秒，比 prefill 本身还长；按层传每层 2.68 毫秒，比算一层慢 0.92 毫秒，每层慢的都攒到最后，露出 $2.68 + 31 \times 0.92 \approx 31.2$ 毫秒。
      - **只露出最后一层**：每层传得不比算得慢，$b \ge Tm / t_{pre} = 0.268\ \text{GB} / 56.4\ \text{ms} \approx 4.76$ GB/s，约 38 Gbps。

      （3）每秒 20 个请求要传 $20 \times 0.268 \approx 5.37$ GB/s，约 43 Gbps；MHA 每个 token 的 KV 是 4 倍，约 172 Gbps。作为对照，DistServe 估算 `OPT-66B`（MHA、FP16）一个 512 token 的请求是 1.13 GB，每秒 10 个就要约 90 Gbps，所以它用机器内的 NVLink 传。

      这些数都按假设的 GPU 和带宽算，不对应哪一款；没算每次传输的启动延迟，也没算链路被别的请求占着。
  - id: pd-disagg-ratio
    type: 开放
    q: prefill 卡和 decode 卡各配多少？负载变了怎么办？要不要分开，怎么判断？
    a: |
      **先按吞吐配。** 每秒 $R$ 个请求、平均 prompt $\bar{p}$、输出 $\bar{o}$ 个 token，一张卡在 SLO 内每秒能做 $\theta_p$ 个 prefill token、$\theta_d$ 个 decode token，就要 $\lceil R\bar{p}/\theta_p \rceil$ 张 prefill 卡和 $\lceil R\bar{o}/\theta_d \rceil$ 张 decode 卡。DistServe 的例子（13B、输入 512、输出 64）里一张卡做 prefill 每秒 5.6 个请求、做 decode 每秒 10 个，每秒 10 个请求就配 2 张 prefill 卡、1 张 decode 卡。$\theta_d$ 本身受 decode 卡能放多大的 batch 限制，batch 又受 KV 的显存限制（见「PagedAttention：分页的 KV cache、块表与写时复制」那一页）。

      **再留排队的余量。** DistServe §3.1 把一张 prefill 卡看成 M/D/1 队列（请求按泊松过程到达、每个 prefill 时间固定），平均 TTFT 是 prefill 时间加排队，负载接近 1 时排队急剧变长（公式见本页「推导」一节）。按本页计算题的设定（prefill 56.4 毫秒），一张卡每秒 10 个请求时平均 TTFT 约 93 毫秒，16 个时约 320 毫秒，超过 17.7 个就排不完。

      **系统怎么做。**

      - **DistServe**（§4）：为 prefill 和 decode 分别搜并行方式和副本数，用拟合的请求分布和模拟器估达标率；机器之间是 InfiniBand 时随便放，只有机器内的 NVLink 快时，把 prefill 和 decode 的同一段层放在同一台机器上（它的测试机之间只有 25 Gbps）。新请求派给队列最短的 prefill 实例，做完再派给负载最轻的 decode 实例；decode 实例要用时从 prefill 实例拉 KV，prefill 实例的显存当缓冲区。
      - **Mooncake**（2407.00079 §6、§7）：调度器按每个 prefill 实例能命中多长的前缀、排队多久估 TTFT，派给最短的；decode 实例按负载选。decode 忙不过来时在 prefill 开始之前就拒绝请求，免得白做 prefill；论文还观察到 prefill 和 decode 机器的负载此起彼伏。prefill 实例要用的前缀 KV 从集群的主机内存和固态硬盘组成的池里读（见「KV 分层缓存与卸载：显存、主机内存与固态硬盘」那一页）。
      - **Splitwise**（2311.18677）：除了 prefill 池和 decode 池，还有一个混合池，按负载伸缩；decode 不需要最新的 GPU，可以用旧卡或者限功率的卡，同样的钱和电换更多吞吐。

      **我会怎么判断要不要分。** prompt 长、两个 SLO 都紧、机器之间带宽够（或者 prefill 和 decode 能放进同一台机器）时值得分；卡少、离线的批处理时，先用 chunked prefill 放在一起（DistServe §7 也这样说）；负载变化大、不好预测时，固定的配比也容易失衡。

      **追问：分开以后排队变长怎么办？** 2026 年的 2607.02043 的摘要说，在 2 个 prefill 节点、2 个 decode 节点的 A100 集群（按生产环境搭的）上，P95 的 TTFT 里 prefill 本身只占 2% 到 23%，其余是排队和节点之间传 KV。它让 decode 节点在不超出 token 间隔的 SLO 的前提下，用 chunked prefill 顺手做一部分请求的 prefill，这些请求就不用传 KV；在 vLLM 上用 DeepSeek-V2-Lite，P95 的 TTFT 最多降 81%，SLO 达标率最多提高 79%。2026 年的 Tropical（2606.16264）的摘要也说，分开时 prefill 不干扰 decode 但排队长，放在一起时排队短但干扰大，没有一种在 TTFT 和 TPOT 上都最好；它按 SLO 把两种混着用，90% 达标时最多多服务 2.09 的请求（摘要原文没写「倍」，也没写模型和 GPU）。

      **追问：KV 一定要经网络传吗？** 2026 年的 TraCT（2612.13607）的摘要说，一个机柜里的机器共用一块 `CXL` 内存，prefill 把 KV 写进去，decode 直接读，同一块内存还用来做跨机器的 prefix cache，不再经网卡传。作为 vLLM 的插件，在 1 个 prefill、1 个 decode 实例、ShareGPT、100 个并发会话上，平均 TTFT 是 LMCache 的 1/2.6、P99 的 TTFT 是 LMCache 的 1/3.0，goodput 是 LMCache 的 1.9 倍；摘要没写模型和 GPU。
  - id: pd-disagg-code
    type: 手撕
    q: 手写三个函数：KV 整段传和按层边算边传时，prefill 做完以后还要等多久；一张 prefill 卡按 M/D/1 排队时的平均 TTFT；按请求率和平均长度配多少张 prefill 卡、多少张 decode 卡。
    a: |
      参考本页「手撕」一节的 `pd_disaggregation.py`，要点：

      - **整段传**：$Tm/b$，prefill 做完才开始，全部露在外面。
      - **按层传**：每层传 $x = Tm/(bL)$、算 $c = t_{pre}/L$。第 $l$ 层的传输要等这一层算完，也要等上一层传完，是一条两段的流水线。$x \le c$ 时传得比算得快，每层算完时上一层早就传完了，只露出最后一层的 $x$；$x > c$ 时传输排起队，每层多出 $x - c$，露出 $x + (L-1)(x-c)$。容易写错成只露出 $x$。结果介于 $Tm/(bL)$ 和整段传之间。
      - **排队**：负载 $R\,t_{pre} \ge 1$ 时队列越排越长，返回无穷大；否则是 prefill 时间加 M/D/1 的平均等待 $R\,t_{pre}^2 / (2(1 - R\,t_{pre}))$。
      - **配比**：两边各自按每秒要处理的 token 数除以一张卡的吞吐，向上取整。两个数一般不相等：prompt 长、输出短的负载要更多 prefill 卡，反过来要更多 decode 卡。
related:
  - prefill-decode
  - continuous-batching
  - kv-tiered-cache
papers:
  - { title: "Splitwise: Efficient generative LLM inference using phase splitting", arxiv: "2311.18677", year: 2023 }
  - { title: "DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving", arxiv: "2401.09670", year: 2024 }
  - { title: "Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving", arxiv: "2407.00079", year: 2024 }
  - { title: "How Far Can Disaggregation Go? A Design-Space Exploration of Attention-FFN Disaggregation for Efficient MoE LLM Serving", arxiv: "2605.28302", year: 2026 }
  - { title: "Tropical: Enhancing SLO Attainment in Disaggregated LLM Serving via SLO-Aware Multiplexing", arxiv: "2606.16264", year: 2026 }
  - { title: "Towards Load-Aware Prefill Deflection for Disaggregated LLM Serving", arxiv: "2607.02043", year: 2026 }
  - { title: "TraCT: Disaggregated LLM Serving with CXL Shared Memory KV Cache at Rack Scale", arxiv: "2612.13607", year: 2026 }
reviewed: false
updated: 2026-12-17
---
import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import Compare from '@/components/compare/Compare.astro';
import ComparePanel from '@/components/compare/ComparePanel.astro';
import PdTimelinePanel from '@/components/viz/PdTimelinePanel';

## 直觉

一个请求分两段：prefill 一口气算完整段 prompt，算力吃满，决定首 token 多快出来；decode 一步出一个 token，每一步都要把权重和 KV 读一遍，显存带宽吃满、算力闲着，决定后面的 token 出得匀不匀。两段放在同一批卡上，新请求的长 prompt 一进来，正在 decode 的请求就被卡住；chunked prefill 把 prompt 切碎了和 decode 一起放，卡得没那么狠，但每一步还是两段挤在一起。

PD 分离干脆把两段分到不同的卡上：prefill 卡只做 prefill，做完出第一个 token，把 KV 交给 decode 卡；decode 卡只做 decode。两边互不打扰，还能各选各的并行方式、各配各的卡数。交接要把 KV 传过去，两边的卡数还得跟着负载配。

<mark>PD 分离让 prefill 和 decode 不再挤在同一步里：decode 的间隔稳了，两边可以各按自己的 SLO 选并行方式和卡数。代价是 KV 要从 prefill 卡传到 decode 卡（按层传可以藏到计算后面），两边的卡数要配比，配得不对一边排队、一边闲着。</mark>

## 图示

<Compare
  label="同样 4 个请求、同样两张 GPU，prefill 和 decode 放在一起（每张卡都用 chunked prefill）和分开（一张卡只做 prefill、一张只做 decode）的时间线，每个请求的 TTFT 和相邻两个 token 的最大间隔"
  legend={[
    { tone: 'accent', label: 'prefill（块）和输出的 token（点）' },
    { tone: 'muted', label: '排队（虚线）' },
    { tone: 'warn', label: 'KV 传输（横条）、每个请求最长的一段间隔（线）' },
  ]}
  legendNote="每个面板：4 行是 4 个请求，横轴是时间（毫秒），放在一起时请求名后面是它在第几张卡上；下面是每个请求的 TTFT 和相邻两个 token 的最大间隔（毫秒）、全部做完的时间和两张卡各自在跑的时间"
  corner="做法"
  columns={[
    { label: 'decode 的间隔', key: true, hl: 'gap' },
    { label: 'KV 传输', hl: 'transfer' },
    { label: '并行方式' },
    { label: '利用率' },
    { label: '负载', hl: 'queue' },
  ]}
  rows={[
    { name: '放在一起', cells: ['被 prefill 拉长', '不用传', '两段共用一套', '混合的步更满', '随便分卡'] },
    { name: '分开', cells: ['只有 decode，稳', '要传一次', '各选各的', 'decode 算力闲着', '卡数要配比'] },
  ]}
  mobile="stack"
>
  <ComparePanel name="放在一起" note="两张卡都做 prefill 和 decode">
    <PdTimelinePanel kind="colocated" />
  </ComparePanel>
  <ComparePanel name="分开" note="一张 prefill 卡、一张 decode 卡">
    <PdTimelinePanel kind="disagg" />
  </ComparePanel>
  <Fragment slot="caption">

电脑上把鼠标移到排队的虚线、KV 传输的横条或最长间隔的线上（手机上点一下），两个面板里同一种东西、读数里对应的一列、维度表里对应的一列一起高亮；排队和传输还连着「手撕」里对应的一行。

示意：A、B 一开始就在（prompt 32 个 token，输出 12 个），C、D 在 6 毫秒和 10 毫秒到达（prompt 192 个，输出 4 个），输出的个数含 prefill 产出的第一个 token。放在一起时请求按到达顺序轮流分到两张卡上，每张卡用 chunked prefill，每一步最多 64 个 token；分开时 prefill 卡整段做 prompt，KV 做完才整段传，每个 token 1/32 毫秒，传完才进 decode 卡的队列。一步的时间按假设的 $2 + n/16$ 毫秒算（和「Continuous batching：迭代级调度与 chunked prefill」那一页的图一样，$n$ 是这一步处理的 token 数），不对应哪一款 GPU。

  </Fragment>
</Compare>

## 推导

**KV 传输露出多少。** prompt $T$ 个 token，每个 token 的 KV $m$ 字节，链路带宽 $b$，模型 $L$ 层，prefill 要 $t_{pre}$。整段传要等 prefill 做完才开始：

$$
t_{tx} = \frac{T m}{b}
$$

按层传时第 $l$ 层算完就传这一层。每层传 $x = Tm/(bL)$、算 $c = t_{pre}/L$，传输是一条跟在计算后面的流水线，prefill 做完以后还要等

$$
t_{exp} = x + (L - 1)\max(0,\ x - c)
$$

$x \le c$ 时只露出最后一层；$x > c$ 时每层多出的 $x - c$ 攒到最后。只露出最后一层的条件是 $b \ge Tm / t_{pre}$：prefill 的计算随 $T$ 增长得比 KV 快（attention 是平方项），prompt 越长越容易藏住。

**排队。** 请求按泊松过程每秒到达 $R$ 个、每个 prefill 固定要 $t_{pre}$ 时，一张 prefill 卡是一个 M/D/1 队列，平均 TTFT 是

$$
\bar{t}_{\text{TTFT}} = t_{pre} + \frac{R\,t_{pre}^2}{2\,(1 - R\,t_{pre})}
$$

负载 $R\,t_{pre}$ 接近 1 时第二项急剧变大，所以卡不能配到刚好够用。DistServe §3.1 用的就是这个模型。

**配比。** 两边按每秒要处理的 token 数各自配卡：

$$
n_{p} = \left\lceil \frac{R\,\bar{p}}{\theta_p} \right\rceil, \quad n_{d} = \left\lceil \frac{R\,\bar{o}}{\theta_d} \right\rceil
$$

$\bar{p}$、$\bar{o}$ 是平均 prompt 和输出长度，$\theta_p$、$\theta_d$ 是一张卡在 SLO 内每秒能做的 prefill token 和 decode token。

<Callout type="warn">
这几个公式都只是估算。传输还有每次的启动延迟，链路可能被别的请求占着；Splitwise 说按层传要每层同步一次，短 prompt 时反而拖慢 TTFT，所以 prompt 短时它整段传。真实的请求不是泊松到达，prefill 的时间也随 prompt 长度变；decode 的吞吐要看 batch，batch 又受 KV 的显存限制。DistServe 是用模拟器在请求分布上搜出来的。
</Callout>

## 手撕

纯 Python：KV 整段传和按层传时 prefill 做完以后还要等多久，一张 prefill 卡按 M/D/1 排队时的平均 TTFT，以及按请求率配多少张 prefill 卡、多少张 decode 卡。测试检查按层传的两种情况（传得比算得快、比算得慢）、按层传不比整段传慢、负载到 1 时 TTFT 是无穷大，以及 DistServe 的例子配出 2 张 prefill 卡、1 张 decode 卡。

<AnnotatedCode src="inference/pd_disaggregation.py" region="main" />
```

页面里的数（Design decision 4、10）：图的读数和 `pd-disagg-compare` 里的数都由 Task 7 的 `pdRun()` 算出（放在一起 A、B 最长隔 6.0 毫秒，C、D 的 TTFT 20.3、20.4 毫秒，全部做完 38.9 毫秒；分开时 TTFT 6.0、6.0、14.0、24.0 毫秒，最长的间隔 3.1、3.1、8.3、8.1 毫秒，全部做完 46.2 毫秒，prefill 卡跑了 34.0、decode 卡跑了 31.8 毫秒）。`pd-disagg-transfer` 和 `pd-disagg-ratio` 的数按 prefill-decode 的模型和假设的 GPU 算（计划作者算的：KV 256 MiB、约 0.268 GB；prefill 54.6 + 1.8 约 56.4 毫秒，每层 1.76 毫秒；400 Gbps 整段 5.37 毫秒、按层 0.17 毫秒，25 Gbps 整段 85.9 毫秒、按层 31.2 毫秒；只露出最后一层要 4.76 GB/s，约 38 Gbps；每秒 20 个请求约 43 Gbps，MHA 约 172 Gbps；M/D/1 下每秒 10 个请求平均 TTFT 约 93 毫秒，16 个约 320 毫秒，上限 17.7 个）。论文的数见「核对过的数字」：DistServe 写 v3，13B 的例子是 §1（理想情况下的估算），1.13 GB、11.3 GB/s、90 Gbps 是 §3.3 的估算，0.1% 是 §6.3（`OPT-175B`、ShareGPT，KV 走机器内的 NVLink，测试机之间只有 25 Gbps），并行方式是 §2.3、§3，部署和调度是 §4，拿 TTFT 换 TPOT 和 $O(N^2)$ 是 §2.2、§2.3，离线和卡少时不分开是 §7；Splitwise 写 v2，按层传和短 prompt 整段传是第 IV-C 节，8 毫秒和 5 毫秒是第 VI-A 节（论文没写模型），混合池和用旧卡、限功率的卡是第 IV 节；页面不写 Splitwise 的节号（罗马数字）；Mooncake 的 75% 是 §8.1.3（重放的 trace，仿 LLaMA2-70B 结构的模型），调度和提前拒绝是 §6、§7；2605.28302 只看 MoE、按模型估算。2026 年 6 月以后的 3 篇（2606.16264、2607.02043、2612.13607）只在以「**追问」开头的段落里（D36），都只看了摘要；Tropical 的摘要写的是「up to 2.09 more requests」，没有「倍」字，页面照实说。

本页的对比题 `pd-disagg-compare` 比的是图里的两个面板，是 Compare 页的对比题。

- [ ] **Step 9: 登记 `PD`**

`src/data/glossary.ts`，`entries` 的最后（Task 6 加的 `RDMA` 后面）：

原文：

```ts
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

改成：

```ts
    {
      term: 'PD',
      full: 'Prefill / Decode',
      zh: 'prefill 与 decode',
      desc: 'PD 分离：把 prefill 和 decode 放到不同的 GPU 上，prefill 卡做完 prompt、出第一个 token，把 KV 传给 decode 卡，decode 卡只做逐个 token 的生成。',
      topic: 'pd-disaggregation',
    },
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

本页之前只有 `src/content/modules.yaml` 的模块说明写了「PD 分离」（`grep -rlw PD src/content` 只有它和本页），模块说明不查缩写。Task 2、Task 4、Task 6 的禁用词检查里有 `PD`，那几页在本任务之前确实没写。

- [ ] **Step 10: prefill-decode、continuous-batching、kv-tiered-cache 的一句和 `related`，三个 spec**

`src/content/topics/inference/prefill-decode.mdx`，8a 的页（执行前要复核），`prefill-metrics` 答案「例子」一段的最后一句：

原文：

```markdown
放到不同 GPU 上的出发点。
```

改成：

```markdown
放到不同 GPU 上的出发点。怎么分、KV 怎么传、两边的卡数怎么配，见「PD 分离：prefill 与 decode 分到不同的 GPU」那一页。
```

`src/content/topics/inference/prefill-decode.mdx`，8a 的页，`related`（Task 2 加了 continuous-batching）：

原文：

```yaml
  - paged-attention
  - continuous-batching
```

改成：

```yaml
  - paged-attention
  - continuous-batching
  - pd-disaggregation
```

`src/content/topics/inference/continuous-batching.mdx`，Task 2 的页，`batching-conflict` 答案「分开部署」一条的末尾：

原文：

```markdown
两边的卡数还要配比。
```

改成：

```markdown
两边的卡数还要配比，见「PD 分离：prefill 与 decode 分到不同的 GPU」那一页。
```

`src/content/topics/inference/continuous-batching.mdx`，`related`：

原文：

```yaml
related:
  - prefill-decode
  - train-inference-mismatch
```

改成：

```yaml
related:
  - prefill-decode
  - train-inference-mismatch
  - pd-disaggregation
```

`src/content/topics/inference/kv-tiered-cache.mdx`，Task 6 的页，`kv-tier-policy` 答案「一个池、按块去重」一段的末尾：

原文：

```markdown
免得都挤到一台去读。
```

改成：

```markdown
免得都挤到一台去读。Mooncake 的 prefill 和 decode 跑在不同的机器上，KV 怎么从 prefill 卡交给 decode 卡，见「PD 分离：prefill 与 decode 分到不同的 GPU」那一页。
```

`src/content/topics/inference/kv-tiered-cache.mdx`，`related`：

原文：

```yaml
related:
  - paged-attention
  - prefix-caching
```

改成：

```yaml
related:
  - paged-attention
  - prefix-caching
  - pd-disaggregation
```

三页的 `updated` 不改：prefill-decode 是 8a 的页（等用户审，本任务只加一句），另外两页是这一批的新页，已经是 2026-12-17。

`tests/e2e/prefill-decode.spec.ts`，8a 的 spec（执行前要复核），`related` 多了一个：

原文：

```ts
  await expect(page.locator('#related a')).toHaveCount(3);
```

改成：

```ts
  await expect(page.locator('#related a')).toHaveCount(4);
```

`tests/e2e/continuous-batching.spec.ts`，Task 2 的 spec，测试名：

原文：

```ts
test('prefill-decode and train-inference-mismatch point here', async ({ page }) => {
```

改成：

```ts
test('prefill-decode, train-inference-mismatch and pd-disaggregation point here', async ({ page }) => {
```

`tests/e2e/continuous-batching.spec.ts`，同一个测试的 `others`：

原文：

```ts
  const others = ['inference/prefill-decode', 'alignment-rl/train-inference-mismatch'];
```

改成：

```ts
  const others = ['inference/prefill-decode', 'alignment-rl/train-inference-mismatch', 'inference/pd-disaggregation'];
```

`tests/e2e/kv-tiered-cache.spec.ts`，Task 6 的 spec，测试名：

原文：

```ts
test('the glossary sends RDMA here; paged-attention and prefix-caching point here', async ({ page }) => {
```

改成：

```ts
test('the glossary sends RDMA here; paged-attention, prefix-caching and pd-disaggregation point here', async ({ page }) => {
```

`tests/e2e/kv-tiered-cache.spec.ts`，同一个测试的 `others`：

原文：

```ts
  const others = ['inference/paged-attention', 'inference/prefix-caching'];
```

改成：

```ts
  const others = ['inference/paged-attention', 'inference/prefix-caching', 'inference/pd-disaggregation'];
```

continuous-batching 和 kv-tiered-cache 的这两个测试对每一页都检查它有指回来的 `related`、正文里写了对方那一页的完整标题；本页的 `pd-disagg-why` 写了 continuous-batching 的，`pd-disagg-ratio` 写了 kv-tiered-cache 的。

- [ ] **Step 11: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/pd-disaggregation.spec.ts tests/e2e/prefill-decode.spec.ts tests/e2e/continuous-batching.spec.ts tests/e2e/kv-tiered-cache.spec.ts tests/e2e/samples.spec.ts tests/e2e/home.spec.ts tests/e2e/glossary.spec.ts`
Expected：`69 page(s) built`；`204 passed`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 12: README**

`README.md`，联动 key 清单，在「mlp-backprop 的计算图节点」前面（Task 6 加的 kv-tiered-cache 一段后面）：

原文：

```markdown
mlp-backprop 的计算图节点
```

改成：

```markdown
pd-disaggregation 的 `gap`（两个面板里最长间隔的线、最大间隔一列和维度表的「decode 的间隔」一列）、`transfer`（KV 传输的横条、维度表的「KV 传输」一列和 `kv_transfer_time` 的 return）、`queue`（排队的虚线、TTFT 一列、维度表的「负载」一列和 `prefill_ttft` 的 return）；mlp-backprop 的计算图节点
```

`README.md`，「现有的解法」，在 `coding/mlp_backprop.py` 前面（Task 6 加的 `inference/kv_tiered_cache.py` 后面）：

原文：

```markdown
、`coding/mlp_backprop.py`（NumPy
```

改成：

```markdown
、`inference/pd_disaggregation.py`（PD 分离的三笔账：KV 整段传和按层边算边传时 prefill 做完以后还要等多久、一张 prefill 卡按 M/D/1 排队时的平均 TTFT、按请求率配多少张 prefill 卡和 decode 卡，纯 Python；测试检查按层传的两种情况、按层传不比整段传慢、负载到 1 时 TTFT 是无穷大，以及 DistServe 的例子配出 2 张 prefill 卡、1 张 decode 卡）、`coding/mlp_backprop.py`（NumPy
```

`pytest.ini` 不用改：这个解法不 import 别的目录。

- [ ] **Step 13: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  91 passed (91)`、`Tests  690 passed (690)`（本任务不加单元测试）；pytest `480 passed`；`69 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`911 passed`、`11 skipped`（本页的 spec 8 × 2 个，`samples.spec.ts` 按页面数多 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 92、对比 55、计算 52、开放 57、手撕 44，共 300 题。

Run: `grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色" src/content/topics/inference solutions/inference`
Expected：没有输出。

Run: `grep -nwE "FA2|FA3|IO|GEMM|GEMV|COW|DRAM|SM|TBT|ITL|EP|SSD|AFD|DP|PP|LRU|RDMA" src/content/topics/inference/pd-disaggregation.mdx src/components/viz/PdTimelinePanel.tsx | grep -v "{ title:"`
Expected：没有输出（`PD` 本任务登记了，不在这张单子里；Splitwise、Mooncake、Prefill Deflection 用的 TBT 在页面上写「token 间隔」，attention 和 FFN 分开的做法不写缩写）。

本页按 id 引用的论文都在 `papers` 里、`papers` 按 id 排好序，2026 年 6 月以后的 id 只出现在答案里：

```bash
f=src/content/topics/inference/pd-disaggregation.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
```

Expected：`pd-disaggregation.mdx [] [] True` 和 `[]`。本页答案里 2026 年 6 月以后的 id 都在 `pd-disagg-ratio` 的两个以「**追问」开头的段落里（人工看一遍）。

- [ ] **Step 14: 量表格、公式和代码块**

`npm run build && npx astro preview --port 4399 --host 127.0.0.1`（另开一个终端），然后在仓库根目录就地运行（不要把脚本拷进仓库根目录）：

```bash
for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs inference/pd-disaggregation/; done
ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs inference/pd-disaggregation/ inference/prefill-decode/ inference/continuous-batching/ inference/kv-tiered-cache/
```

Expected：1280 一行 `tables=[{"cw":760,"nat":589,"slack":171}] displays=4 cut=0 minDisplaySlack=488`；390 一行 `pageOverflow=0 scrollingDisplays=0`；`pre-scroll` 的四个 `[1280]` 行都是 `scrollingPre=[] scrollingAc=[]`。390 上四页的 AnnotatedCode 和 prefill-decode 的 `pre` 在自己的框里滚动，维度表在 `cmp__table-wrap` 里横向滚动（continuous-batching、paged-attention 的维度表也是这样），可以接受。演练时量到的每个公式的余量（1280 / 390）：推导里 $t_{tx}$ 678 / 268、$t_{exp}$ 488 / 78、$\bar{t}_{\text{TTFT}}$ 525 / 115、$n_p$ 和 $n_d$ 528 / 118；答案里没有 display 公式。维度表的格子都很短（最长的是「decode 算力闲着」）：演练时第一版写了「传一次，落在第一个间隔」这样的长格子，余量只有 21px；不要往格子里加字，要说的放进答案和图下的说明。数字差几个像素没关系，余量是负的、或者表格的余量小于 30 才要改。

- [ ] **Step 15: 人工看一遍**

预览还开着，打开 `http://127.0.0.1:4399/inference/pd-disaggregation/`。四种组合都看一遍（1280 亮、1280 暗、390 亮、390 暗），每种都悬停或点一次：
- 「放在一起」面板：A、C 后面写「卡1」，B、D 后面写「卡2」；C、D 的 prompt 各是四块（第四块很窄），A、B 在这几步里的点隔得最远，最长间隔的线画在 A 的第 2、3 个点之间；读数 TTFT 4.0、4.0、20.3、20.4，最大间隔 6.0、6.0、2.1、2.1，「全部做完 38.9 毫秒；两张卡各跑了 38.9、38.9 毫秒」。
- 「分开」面板：每个请求一块 prefill，后面紧跟一段警示色的 KV 传输横条（A、B 的很短，C、D 的约 6 毫秒），D 前面有一段 10 毫秒到 20 毫秒的排队虚线；读数 TTFT 6.0、6.0、14.0、24.0，最大间隔 3.1、3.1、8.3、8.1，「全部做完 46.2 毫秒；prefill 卡跑了 34.0，decode 卡跑了 31.8 毫秒」。
- 鼠标移到 D 的排队虚线上：三段排队（放在一起时 C、D 只等了不到 0.2 毫秒，看不出来）、两个面板的 TTFT 一列、维度表「负载」一列和「手撕」里 `prefill_ttft` 的 return 一起高亮；移到一段 KV 传输上：四段传输、「KV 传输」一列和 `kv_transfer_time` 的 return；移到最长间隔的线上：8 条线、两个面板的最大间隔一列和「decode 的间隔」一列，代码里没有行亮。
- `pd-disagg-compare` 的题干以「对照本页「图示」一节，」开头，下面有「↑ 回看图示对比」。PD、KV、TTFT、TPOT、SLO、GQA、MHA、FP16 有词表的弹出说明；PD 的弹出说明里没有「详解」链接（当前页就是详解），速览下面的「本页缩写」里有 PD 一行。`pd-disagg-ratio` 的两段「**追问」里是 2026 年的三篇。
- prefill-decode 的 `prefill-metrics` 答案「例子」一段末尾、continuous-batching 的 `batching-conflict` 答案「分开部署」一条、kv-tiered-cache 的 `kv-tier-policy` 答案「一个池、按块去重」一段末尾都指向本页，三页的「PD」都有弹出说明、「详解」链接到本页；三页的「相关知识点」都有本页。
- 390 宽：两个面板上下堆叠，没有箭头；时间线缩到屏幕宽，请求名、卡号和刻度都看得清、不重叠；页面没有横向滚动，展开所有答案也没有。
- 暗色主题：prefill 的块、输出的点、警示色的传输横条和最长间隔的线、读数里的数字都看得清。
- 模块页 `/inference/` 第七张卡片写「5 道面试题 · 含手撕」；首页「推理优化」写「7 个知识点 · 37 题」，「手撕代码」写「50 个知识点 · 49 题」。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出（没停掉就按查到的 PID 停）。

- [ ] **Step 16: 提交**

```bash
git add solutions/inference/pd_disaggregation.py solutions/inference/test_pd_disaggregation.py tests/e2e/pd-disaggregation.spec.ts src/content/topics/inference/pd-disaggregation.mdx src/data/glossary.ts src/content/topics/inference/prefill-decode.mdx src/content/topics/inference/continuous-batching.mdx src/content/topics/inference/kv-tiered-cache.mdx tests/e2e/prefill-decode.spec.ts tests/e2e/continuous-batching.spec.ts tests/e2e/kv-tiered-cache.spec.ts README.md
git commit -m "feat: pd-disaggregation topic, the seventh page of the inference module, with co-located and disaggregated timelines of the same requests, why prefill and decode interfere, the KV transfer whole or layer by layer, M/D/1 queueing on the prefill GPU and the prefill-to-decode GPU ratio, and a transfer, queueing and ratio cost model in pure Python, tests and E2E; register PD; link it from prefill-decode, continuous-batching and kv-tiered-cache"
```

## 依赖已有页面的原文

下面 18 条原文在 8b 开始以前就在仓库里，一共用了 29 次：
- 9 条在 8a 之前就有（第 1 批以来的各份计划写的），用了 20 次：README 里 12 次（图组件清单、联动 key 清单、现有的解法三条各 4 次），`src/data/glossary.ts` 的词条列表末尾 3 次，train-inference-mismatch 的一句和 `related`、parallel-thinking 的一句和 `related`、hybrid-architectures 的一句各 1 次。
- 9 条在 8a 的页面和 spec 里，各用 1 次：prefill-decode 的两句和 `related`、paged-attention 的两句和 `related`、`tests/e2e/prefill-decode.spec.ts` 的一行、`tests/e2e/paged-attention.spec.ts` 的两行。四句正文（下面第 7–10 条）都只锚一小段，标了「8a 页面，执行前要复核」。

计划作者在 `main` 的 `f8cb535`（8a 合并、审核修正和终审修正都做完）上逐条确认过，每条都恰好出现一次。同一条原文用了几次的（README 的三条、词条列表末尾），每次插入以后原文还是恰好一次、位置不变，后面的任务照样对得上。

`main` 在 8b 开始前还可能有只改措辞的提交。开始前在本分支上跑一遍，每行都应该打印 `1`：

```bash
grep -cF '  - `MlpBackpropStepper`（' README.md
grep -cF 'mlp-backprop 的计算图节点' README.md
grep -cF '、`coding/mlp_backprop.py`（NumPy' README.md
python3 -c 'print(open("src/data/glossary.ts", encoding="utf-8").read().count("  ],\n  ignore: [\x27KB\x27, \x27MB\x27, \x27GB\x27, \x27TB\x27],"))'
grep -cF '引 Thinking Machines Lab 2025 的博客）。' src/content/topics/alignment-rl/train-inference-mismatch.mdx
grep -cxF 'related: [grpo-variants, kl-estimators, moe-basics]' src/content/topics/alignment-rl/train-inference-mismatch.mdx
grep -cF '共用前缀的 KV cache；' src/content/topics/reasoning/parallel-thinking.mdx
grep -cxF 'related: [self-consistency, test-time-scaling]' src/content/topics/reasoning/parallel-thinking.mdx
grep -cF '线性层的状态大小也各不相同，要按各自的形状算。' src/content/topics/architectures/hybrid-architectures.mdx
grep -cF '这一步就被拖长。' src/content/topics/inference/prefill-decode.mdx
grep -cF '放到不同 GPU 上的出发点。' src/content/topics/inference/prefill-decode.mdx
python3 -c 'print(open("src/content/topics/inference/prefill-decode.mdx", encoding="utf-8").read().count("  - flash-attention\n  - paged-attention\npapers:"))'
grep -cF '时 3.58 倍。' src/content/topics/inference/paged-attention.mdx
grep -cF '的显存为上限。' src/content/topics/inference/paged-attention.mdx
python3 -c 'print(open("src/content/topics/inference/paged-attention.mdx", encoding="utf-8").read().count("related:\n  - prefill-decode\n  - flash-attention\n"))'
grep -cF "  await expect(page.locator('#related a')).toHaveCount(2);" tests/e2e/prefill-decode.spec.ts
grep -cF "expect(ids).toEqual(['prefill-decode', 'flash-attention', 'paged-attention']);" tests/e2e/paged-attention.spec.ts
grep -cF "  const others = ['inference/prefill-decode', 'inference/flash-attention'];" tests/e2e/paged-attention.spec.ts
```

有一条打印 `0`（或大于 `1`）时，按下面对应的一条处理：意思不变、位置不变，只把原文换成文件里现在的写法；改了什么记进「8b 决定」。

1. **README 图组件清单**（Task 1、3、5、7）：四条新的组件说明都加在 `MlpBackpropStepper` 那一条前面（清单里最后一个图组件，8a 加的 `PagedKvPanel` 那一条后面），按 Task 1、3、5、7 的顺序。对不上时，加在清单最后一条图组件的前面。
2. **README 联动 key 清单**（Task 2、4、6、8）：都加在「mlp-backprop 的计算图节点」前面（清单里最后一个页面，8a 加的 paged-attention 一段后面），按 Task 2、4、6、8 的顺序。对不上时，加在清单最后一个页面的前面，句号不动。
3. **README「现有的解法」**（Task 2、4、6、8）：都加在 `、`coding/mlp_backprop.py`（NumPy` 前面（8a 加的 `inference/paged_attention.py` 后面）。对不上时，加在最后一个 `inference/` 解法的后面。
4. **`src/data/glossary.ts` 词条列表的末尾**（Task 4、6、8）：`LRU`、`RDMA`、`PD` 依次加在词条数组的最后一条（8a 加的 `SRAM`）后面、`],` 之前。`ignore` 那一行变了时，同样加在数组的 `],` 前面；某个缩写已经登记时不重复加，只确认它的 `topic` 是本计划写的那一页（开始前的 readiness 检查已经确认这三个都没登记）。
5. **train-inference-mismatch 的一句和 `related`**（Task 2，第 2 批，等用户审）：在 `mismatch-sources` 答案里「batch 不变性」那一条的末尾加指向 continuous-batching 的一句，`related` 的最后加 `continuous-batching`。这一句被改写时，加在讲 batch 不变性（引 Thinking Machines Lab 的博客）的那一条末尾；`related` 被改写时，在现有的列表最后加一项。`reviewed`、`updated` 不动。
6. **parallel-thinking 的一句和 `related`**（Task 4，第 3 批，等用户审）：「原生并行」一节「推理时每个分支是同一个 batch 里的一条，共用前缀的 KV cache」后面加一个括号指向 prefix-caching，`related` 的最后加 `prefix-caching`。这一句被改写时，加在讲推理时各分支共用前缀的 KV cache 的那一句里；`reviewed`、`updated` 不动。
7. **prefill-decode 的「这一步就被拖长。」**（Task 2，8a 页面，执行前要复核）：在 `prefill-metrics` 答案里 TPOT 那一条「一个长 prefill 插进正在 decode 的 batch，这一步就被拖长」后面加一个括号指向 continuous-batching。这一句被 8a 的修正改写时，括号加在 TPOT 那一条里讲长 prefill 拖长 decode 一步的那一句末尾。
8. **prefill-decode 的「放到不同 GPU 上的出发点。」**（Task 8，8a 页面，执行前要复核）：在 `prefill-metrics` 答案「例子」一段（DistServe 的 13B 例子）的最后一句后面加指向 pd-disaggregation 的一句。这一句被改写时，加在那一段的末尾。
9. **paged-attention 的「时 3.58 倍。」**（Task 4，8a 页面，执行前要复核）：「推导」里「共用的前缀」一段（§6.4 的 1.67 倍、3.58 倍）的末尾加指向 prefix-caching 的一句。这一句被改写时，加在那一段的末尾、`<Callout type="warn">` 之前。
10. **paged-attention 的「的显存为上限。」**（Task 6，8a 页面，执行前要复核）：`paged-preempt` 答案「换出到 CPU」一段的末尾加指向 kv-tiered-cache 的一句。这一句被改写时，加在那一段的末尾、「重算」一段之前。
11. **prefill-decode 的 `related`**（Task 2，8a 页面）：在 `  - paged-attention` 和 `papers:` 之间加 `  - continuous-batching`；Task 8 再在它后面加 `  - pd-disaggregation`。`related` 被改写时，在现有的列表最后加这两项。
12. **paged-attention 的 `related`**（Task 4，8a 页面）：在 `  - flash-attention` 后面加 `  - prefix-caching`；Task 6 再在它后面加 `  - kv-tiered-cache`。`related` 被改写时，在现有的列表最后加这两项。
13. **8a 的两个 spec**（Task 2、4，执行前要复核）：`tests/e2e/prefill-decode.spec.ts` 里 `#related a` 的个数从 2 改成 3（Task 2），Task 8 再改成 4；`tests/e2e/paged-attention.spec.ts` 的模块页断言改成只看前三张（Task 2），「指过来的页」那个测试的 `others` 加 prefix-caching（Task 4）、kv-tiered-cache（Task 6）。这几行被 8a 的修正改写时，按同样的意思改：`#related a` 的个数等于 `related` 的项数，模块页的断言只看前三张卡片，`others` 等于 paged-attention 的 `related`。
14. **hybrid-architectures 的一句**（Task 4，第 4 批，等用户审）：`hyb-arch-kv` 答案的最后一句「实际模型的 full attention 层可能用 MLA，线性层的状态大小也各不相同，要按各自的形状算。」后面加指向 prefix-caching 的一句。这一句被改写时，加在这道题答案的最后。`related` 已经 5 个，不改。

另外 16 处原文是本计划写的，照抄前面的任务就一定对得上：
- Task 6 改 Task 4 写的：paged-attention 的 `related`（`  - flash-attention` 和 `  - prefix-caching` 两行）、`tests/e2e/paged-attention.spec.ts` 的 `others`（Task 4 改过的那一行）、prefix-caching 的「vLLM 的空闲块就是缓存，分配新块时才真正删掉。」一句和 `related`、`tests/e2e/prefix-caching.spec.ts` 的测试名和 `others`。
- Task 8 改 Task 2、6 写的：prefill-decode 的 `related`（`  - paged-attention` 和 `  - continuous-batching` 两行）、`tests/e2e/prefill-decode.spec.ts` 里 `toHaveCount(3)` 那一行、continuous-batching 的「两边的卡数还要配比。」一句和 `related`、`tests/e2e/continuous-batching.spec.ts` 的测试名和 `others`、kv-tiered-cache 的「免得都挤到一台去读。」一句和 `related`、`tests/e2e/kv-tiered-cache.spec.ts` 的测试名和 `others`。

## 已知的取舍

- **对比题（Design decision 3，E12）。** prefix-caching 是 Stepper 页、kv-tiered-cache 是 Explorable 页，也各写了一道对比题（`prefix-cache-compare`、`kv-tier-compare`），照 6a–8a 的做法。用户不同意时，把它们的 `type` 改成「概念」、题干去掉「对照本页「图示」一节，」，对应 spec 里 `.qi__fig` 和 `data-type="对比"` 的计数改成 0；两道都改时题库变成概念 94、对比 53。
- **一步的时间是一条直线（Design decision 4，E13）。** $2 + n/16$ 毫秒没有 attention 随上下文变长的那一项，也没有显存上限；它只为了让三种调度、两种部署的差别看得清、读数精确。真实的步长随模型、GPU 和上下文变，图注写「示意」「假设」。
- **PD 分离的图让分开显得更慢。** 这组请求 prompt 的计算多、输出少，一比一的卡数不合适：分开时 D 在 prefill 卡上排队，全部做完 46.2 毫秒，比放在一起的 38.9 毫秒慢；图想说明的是间隔更稳、要传 KV、卡数要配比，`pd-disagg-compare` 的答案照实说「对这个负载不合适，要多配 prefill 卡」。放在一起那个面板里 A、B 一开始就在、没有排队，排队的虚线只有 C、D 很短的两段（各自等下一步开始），几乎看不见。
- **读回不和计算重叠（Design decision 4）。** `KvTierExplorer` 的读回时间是字节数除以带宽，按层读能把大部分藏到计算后面（`kv-tier-overlap` 讲），图里不画；交点因此偏保守（读回显得更慢）。
- **MHA 只换 KV head 数。** kv-tiered-cache 的 MHA 预设只把 KV head 从 8 改成 32，参数量和重算的时间不变；真实的 MHA 模型参数更多，图注写明是同一个模型换 KV head 数。
- **prefix-caching 的玩具很小。** 容量 12 个 token、状态每 4 个 token 一份；SGLang 按 token 管理容量、vLLM 按块（默认块长 16），图注写明。`hybrid-architectures` 的 `related` 已经 5 个，没有加 prefix-caching，只在答案里加了一句。
- **continuous-batching 和 kv-tiered-cache 有 `## 手撕` 一节、没有手撕题。** 前沿文件 D 表里这两页的手撕是「选做」；代码放进「手撕」一节和图联动，题目里不再出一道手撕题，所以首页「手撕代码」的知识点数加 4、题数只加 2。
- **只读了摘要的论文（Design decision 17）。** 2026 年 6 月以后的 12 篇都只在面试追问里，措辞照摘要；Tropical 的摘要写「up to 2.09 more requests」，没有「倍」字，页面照实写「最多多服务 2.09 的请求（摘要原文没写「倍」）」，用户审核时可以决定要不要删掉这个数。
- **综述 2603.20397 不进 `papers`。** 它只是检索时的索引，页面没有引用；`papers` 只放页面里按 id 引用的论文。
- **Splitwise 的节号不写。** 第 IV-C、VI-A 节这类罗马数字的节号构建会当成缩写，页面只写「Splitwise（2311.18677）」和测试设置，节号只在本计划的「核对过的数字」里。
- **train-inference-mismatch 的 AnnotatedCode 在 1280 上滚动 112px。** 这是改动之前就有的（D62 的全站清单），本计划只在答案里加一句，不碰代码。
- **8a 页面上的四句。** prefill-decode、paged-attention 的四处纯文字换成指向，锚只取最短的一小段；8a 的修正如果改了这几句，按「依赖已有页面的原文」第 7–10 条处理。
- **inference 模块里还没有的页面、hardware 等模块还不存在。** 本计划的新页面只写事实，不指向它们（Design decision 15）；8c–8d 写对应的页面时，再把这四页里的纯文字换成指向。
- **演练的日志和本计划的备份在同一个目录。** `.superpowers/sdd/8b-logs/` 里已经有计划作者的日志和快照；执行时的备份文件名（`*.py.bak`、`*.ts.bak`、`*.tsx.bak`）和它们不冲突。

## Self-review

- **覆盖：** 前沿文件 D 表第 4–7 行的知识点、order、图、手撕、题数都有对应的任务（Task 1–8）；D 节之后「8b」一条的反向链接（train-inference-mismatch、parallel-thinking、hybrid-architectures）在 Task 2 和 Task 4；建议的 `related`（prefill-decode 加 continuous-batching、pd-disaggregation，paged-attention 加 prefix-caching、kv-tiered-cache，parallel-thinking、train-inference-mismatch 各加一页）在 Task 2、4、6、8；8a 页面上的纯文字换成指向在同样的任务里；缩写（登记 `LRU`、`RDMA`、`PD`；不写 `SSD`、`DRAM`、`COW`、`FIFO`、`LFU`、`TBT`、`ITL`、`AFD`、`DP`、`EP`、`PP` 和 8a 列的那些）在 Task 4、6、8 和每个页面任务的完整检查里；写作口径（Orca 的叫法和 hybrid batch、batch 不变性只写服务端、前缀命中是精确的、混合模型的命中截到存状态的位置、读回和重算的交点、PD 分离消掉的是什么、DistServe 的例子是估算、0.1% 是 NVLink 上测的）在 Design decision 10 和四页的内容里；[记忆] 的条目都在「核对过的数字」里；E3–E5、E10–E13、E15 都在 Design decisions 里有对应的一条；「8a 审核后确认的事实」（测试设置、带条件的说法、一个数一种写法、罗马数字、统计口径、一个符号一个意思、「它」、`max` 两边、三个共用者、argmax、`<!-- -->`、AnnotatedCode 不滚动）在 Global Constraints 和各任务里。
- **占位：** 计划里没有「TBD」「待补」；每个新文件都给了完整内容，每处修改都有原文和改成。
- **一致性：** 联动 key 在图（`src/lib/`、组件）、单元测试、解法的 `@hl`、MDX 的维度表和图注、E2E、README 里写法一致（`join`、`chunk`、`gap`；`match`、`split`、`lock`、`evict`、`ckpt`；`recompute`、`load`、`cross`；`gap`、`transfer`、`queue`）。TS 和 Python 是同一组规则，测试锁定的数相同：同一组 4 个请求在三种调度下的 TTFT 和最大间隔；同一串 5 个请求在 radix tree 里的命中、切开和删掉的叶子；同一个模型和假设的 GPU、同样三种带宽下的读回、重算和交点。
- **数字：** 每个任务的 Vitest、pytest、页面、E2E、题库数字和「预期的数字」一节一致，增量逐个任务对过（10 + 17 + 13 + 8 个单元测试，8 + 5 + 9 + 7 个 pytest，四页的 spec 各 8 个 × 2 个项目加 samples 2 个，5 × 4 道题）。
- **重放：** 计划的文字在 `f8cb535` 的一份新副本上从 Task 1 重放到 Task 8，每个任务的提交信息和演练树一样，最后的 tree 和演练树逐字节相同（见「8b 决定」）。
