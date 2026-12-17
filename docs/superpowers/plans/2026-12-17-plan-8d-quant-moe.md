# Plan 8d：权重量化、激活量化与低精度格式、MoE 推理 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 第二阶段第 5 批（inference 模块，D61）的第四份、也是最后一份计划。8a 写了 order 1–3，8b 写了 order 4–7，8c 写了 order 8–11；8d 接着写 order 12–14 的三页：权重量化、激活量化与低精度格式、MoE 推理，共 16 题。另外按前沿文件 D 节之后「8d」一条，从 prefill-decode、flash-attention（8a 的页）、train-inference-mismatch（第 2 批）、moe-basics（第 4 批）各加一句指过来，flash-attention、train-inference-mismatch、moe-basics、moe-load-balancing、pd-disaggregation（8b 的页）的 `related` 加上新页（没有 `reviewed: true` 的页面被改）。

本计划登记九个缩写：`RTN`、`GPTQ`、`AWQ`（`topic: 'weight-quantization'`，Task 2）、`INT8`、`INT4`、`FP4`、`MXFP4`、`NVFP4`（`topic: 'activation-fp8-fp4'`，Task 4，已有的 `FP8` 加上同一个 `topic`）、`EP`（`topic: 'moe-inference'`，Task 6）。做完以后 inference 模块有 14 个知识点、74 道题。约定见 `.superpowers/sdd/batch1-conventions.md`；本计划的决定追加在那里的「8d 决定」一节（计划作者已经先写好了一版，执行时按实际情况更新）。本计划写成后放在 `docs/superpowers/plans/2026-12-17-plan-8d-quant-moe.md`。

| 知识点 | order | 图 | 手撕 | 题数 |
|---|---|---|---|---|
| `weight-quantization`（权重量化：GPTQ、AWQ 与 4 bit 权重） | 12 | Explorable（`WeightQuantExplorer`，示意）：8 × 32 的玩具权重（输入通道 21 那一列大 4 倍）和 64 个玩具 token 的激活（输入通道 6 大 8 倍）；滑块是比特数（2 到 8）、scale 的分组（整个张量、每个输出通道、每 8 个）、方法（RTN、GPTQ、AWQ）；激活的柱、`|W|` 和误差的热力图、分组的框；读数是有效比特数、scale 个数、权重的均方误差、输出的相对误差，GPTQ、AWQ 各一行 | 必做，NumPy：`weight_quantization.py`（`group_scales`、`quantize_rtn`、`dequantize`、`effective_bits`、`gptq_quantize`、`output_error`、`awq_search_scale`） | 5 |
| `activation-fp8-fp4`（激活量化与低精度格式：SmoothQuant、FP8、FP4 与 KV 量化） | 13 | Compare（`LowBitPanel`，四个面板，示意）：同一个 token 的 32 个激活（第 10 个是离群值 23）分别量化成 INT8（这个 token 共用一个 scale）、FP8 `E4M3`（整个张量一个 scale）、MXFP4（每 32 个一个 2 的幂的 scale）、NVFP4（每 16 个一个 `E4M3` 的 scale，另有整个张量一个 FP32 的 scale）；量化后的值、变成 0 的值、共用的 scale 和每个值的误差；维度表 4 行 × 6 列（格式、平均比特数、元素的范围、scale 的粒度和格式、硬件、用途） | 必做，PyTorch CPU：`activation_fp8_fp4.py`（`smooth_quant_scales`、`quant_int8`、`fake_quant_fp8`、`e2m1`、`fake_quant_mx`、`fake_quant_nvfp4`、`avg_bits`、`quant_asym`、`kivi_quant`） | 6 |
| `moe-inference`（MoE 推理：大规模专家并行、负载均衡与 attention–FFN 分离） | 14 | Explorable（`MoeInferenceExplorer`，示意）：一层 MoE 在 decode 的一步里；滑块是 expert 数 E（8 到 256）、每个 token 选的 k（1 到 8）、batch（1 到 4096）、专家并行的卡数（1 到 64）、路由（均匀、偏斜）；每个 expert 的 token（对数轴，拐点 150 的虚线）、每张卡的 token；读数是每个 expert 的 token、被选中的 expert、算术强度、每张卡的 expert 数、最忙的卡比平均、all-to-all 的字节数 | 选做（本计划做了），纯 Python：`moe_inference.py`（`select_probs`、`tokens_per_expert`、`active_experts`、`intensity`、`gpu_loads`、`imbalance`、`a2a_bytes_per_token`、`replicate_hot_experts`） | 5 |

**Architecture:**
- **Task 1、3、5 是三张图，各排在用它的知识点之前。**
  - 数据和几何放在 `src/lib/`，是纯函数，用 Vitest 测；组件用 `renderToStaticMarkup` 测。
  - `WeightQuantExplorer`、`MoeInferenceExplorer` 是 Explorable（`client:visible`），画图的是命名导出的 `WeightQuantPlot({ bits, group, method })`、`MoeInferencePlot({ e, k, b, g, skew })`；单元测试直接渲染这两个，不经过滑块。`LowBitPanel` 是 Compare 面板里的静态组件（构建时渲染，不加 `client:` 指令），按 `kind` 画一个面板。
  - `src/lib/low-bit.ts` 用 Task 1 的 `roundHalfEven`（`src/lib/weight-quantization.ts`）；`src/lib/moe-inference.ts` 用 `src/lib/prefill-decode.ts` 的 `RIDGE`（8a 的文件，只 import 不改），拐点和 prefill-decode 那一页的图一样是 150。热力图用已有的 `src/components/viz/primitives/Heatmap.tsx`。
- **Task 2、4、6 各写一个知识点：** 解法和 pytest（`solutions/inference/`）、内容（MDX，`src/content/topics/inference/`）、E2E，以及已有页面的指向和 `related`。代码里带 `@hl` 的行和图联动。三个解法互不 import，`pytest.ini` 不用改：`weight_quantization.py` 用 NumPy，`activation_fp8_fp4.py` 用 PyTorch（CPU，是 inference 模块第一个 import `torch` 的解法；别的模块早有），`moe_inference.py` 是纯 Python。
- **模块从 11 页变成 14 页：** 模块页、首页、`samples.spec.ts`、`smoke.spec.ts` 都按 `src/content` 自动算，不用改；要跟着改的只有写死了 `#related a` 个数或清单的 spec：`tests/e2e/flash-attention.spec.ts`（Task 4）、`tests/e2e/pd-disaggregation.spec.ts`（Task 6），以及 Task 2 写的 `tests/e2e/weight-quantization.spec.ts`（Task 4 改）。
- **已有页面只加指向、改 `related`：** 一共 30 处「原文 / 改成」。
  - 26 处的原文在 8d 开始以前就在 `main` 上，锚在 18 个位置上：README 的三个固定位置（图组件清单、联动 key 清单、现有的解法）各用 3 次，`src/data/glossary.ts` 的词条列表末尾用 3 次、`FP8` 那一条用 1 次，prefill-decode 的一句（8a 的页）、flash-attention 的一句和 `related`（8a 的页）、`tests/e2e/flash-attention.spec.ts` 的两行（8a 的行）、train-inference-mismatch 的一句和 `related`（`related` 是 8b 改过的行）、moe-basics 的一条和 `related`、moe-load-balancing 的 `related`、pd-disaggregation 的 `related`（8b 的页）、`tests/e2e/pd-disaggregation.spec.ts` 的两行（8b 的行）各用 1 次。
  - 另外 4 处的原文是 Task 2 写的（weight-quantization 的页和 spec，Task 4 改）。
  - 前一类在末尾「依赖已有页面的原文」一节逐条列出，每条都给了对不上时怎么办；8a、8b 页面上的锚只取最短的一小段，标「8a 页面，执行前要复核」「8b 页面，执行前要复核」。8c 的四页一处都不改。`src/styles/viz.css` 另有 3 处「末尾追加」（Task 1、3、5），不用原文。
- **缩写和 `related` 在用到的那个任务里补齐。** 构建检查 `related` 必须双向、指向的知识点必须存在，所以每个任务把两边一起改；反向链接排在新页面写好以后。weight-quantization 指向 activation-fp8-fp4 在 Task 4 里加。

**Tech Stack:**
- Astro 7.5（static）+ MDX、React 19（`@astrojs/react`）
- Vitest 4（`react-dom/server` 的 `renderToStaticMarkup`）、Playwright
- Python 3.12+ / pytest 9、NumPy、PyTorch CPU（都是已有的依赖；计划作者本机是 torch 2.12，CI 是 2.15.0，两边都有 `torch.float8_e4m3fn`；`E2M1` 不用 PyTorch 的 FP4 类型，自己按中点舍入）。`moe_inference.py` 是纯 Python。
- 不新增依赖

**相关文档：**
- Spec：`docs/superpowers/specs/2026-12-14-llm-interview-review-site-design.md`。主要看 §3 里 inference 那一行、§5.2 头部字段、§5.3 手撕代码、§7.2 交互组件（Explorable、Compare）、§7.3 对比规则、§7.4 联动、§9 准确性、§10 质量检查。
- 前沿检索：`.superpowers/sdd/phase2-batch5-frontier.md`。相关的条目：
  - A 节：A12 weight-quantization、A13 activation-fp8-fp4、A14 moe-inference，以及它们引用的 B、C 条目（SGA-Sparse、Prox、ExpertScaler、RIVET、2609.04453 等）。
  - D 节：表格的第 12–14 行和表格之后的说明（8d 的反向链接、建议的 `related`、题目 id 前缀 `wquant-`、`lowbit-`、`moe-inf-`、解法文件名、要核对的 [记忆] 条目）。
  - E 节（D61：全部按建议执行）：E4、E10（已有页面只加一句）、E5（缩写）、E11、E15（2026 年 6 月以后的论文只放面试追问）、E12（对比题）、E13（示意数据）。
- 第 1 批约定和 5a–8c 的决定：`.superpowers/sdd/batch1-conventions.md`（4a 终审的措辞、「5c 审核后确认的事实」里的公式宽度规则、「6a」到「7c 审核后确认的事实」、「8a 决定」到「8c 决定」，以及控制方在 8c 合并时追加的「8c 审核后确认的事实（8d 起照用）」）。
- 上一份计划：`docs/superpowers/plans/2026-12-17-plan-8c-sampling-constrained-spec.md`，格式和检查顺序与本计划一样。
- 内容范例：`src/content/topics/inference/prefill-decode.mdx`（Explorable）、`src/content/topics/inference/pd-disaggregation.mdx`（Compare + 维度表）、`src/content/topics/inference/medusa-eagle-mtp.mdx`（Compare 面板放进 `ComparePanel`）、`src/components/viz/PrefillDecodeExplorer.tsx`（Explorable 的写法）、`src/components/viz/DraftHeadsPanel.tsx`（Compare 面板的写法）、`src/components/compare/Compare.astro`。

**前置条件和分支：** 8c（`plan-8c-sampling-constrained-spec` 分支上的 8 个任务和审核修正）已经合进 `main`（`1e76619`）；本计划提交在 `plan-8d-quant-moe` 分支上（控制方从 `main` 建），执行也在这个分支上。计划作者演练和重放用的 base 就是 `1e76619`（计划开始写时 `main` 在 `78af3a2`，8c 合并以后换到 `1e76619` 重新演练了全部任务，数字没有变）。开始前确认：

```bash
git switch plan-8d-quant-moe
test -f docs/superpowers/plans/2026-12-17-plan-8d-quant-moe.md && test -f docs/superpowers/plans/2026-12-17-plan-8c-sampling-constrained-spec.md && test ! -e src/content/topics/inference/weight-quantization.mdx && test ! -e src/content/topics/inference/activation-fp8-fp4.mdx && test ! -e src/content/topics/inference/moe-inference.mdx && test ! -e solutions/inference/weight_quantization.py && test ! -e src/lib/weight-quantization.ts && grep -q "^title: Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT$" src/content/topics/inference/prefill-decode.mdx && grep -q "^title: FlashAttention 1/2/3：分块、online softmax 与 split-KV$" src/content/topics/inference/flash-attention.mdx && grep -q "^title: 训推不一致与修正$" src/content/topics/alignment-rl/train-inference-mismatch.mdx && grep -q "^title: MoE 基础：稀疏 FFN、top-k 路由与容量$" src/content/topics/architectures/moe-basics.mdx && grep -q "^title: MoE 负载均衡：辅助损失、z-loss 与 aux-loss-free$" src/content/topics/architectures/moe-load-balancing.mdx && grep -q "^title: PD 分离：prefill 与 decode 分到不同的 GPU$" src/content/topics/inference/pd-disaggregation.mdx && grep -q "^export const RIDGE" src/lib/prefill-decode.ts && test -f src/components/viz/primitives/Heatmap.tsx && grep -q "term: 'FP8'" src/data/glossary.ts && ! grep -q "term: 'RTN'\|term: 'GPTQ'\|term: 'AWQ'\|term: 'INT8'\|term: 'INT4'\|term: 'FP4'\|term: 'MXFP4'\|term: 'NVFP4'\|term: 'EP'" src/data/glossary.ts && [ "$(grep -c 'wqx__\|lbp__\|mie__' src/styles/viz.css)" = 0 ] && echo "ready for plan 8d"
```

Expected：打印 `ready for plan 8d`。没有打印就停下，找控制方确认分支。然后按末尾「依赖已有页面的原文」一节的检查命令逐条确认；有对不上的，按那一节的说明处理。

## Design decisions

1. **对比题：三页各一道（E12）。** `lowbit-compare` 是 Compare 页的，比的是图里四个面板和维度表；`wquant-compare`（Explorable：4 bit、每个输出通道一个 scale 时 RTN、GPTQ、AWQ 的读数，再加每 8 个一组、整个张量一个和 3 bit）、`moe-inf-compare`（Explorable：8 张卡、batch 512 和 64 张卡、batch 4096 两组设置在均匀和偏斜路由下的读数，再比大规模专家并行和 attention 与 FFN 分离）是 Explorable 页的，照 6a–8c 的做法。题干都以「对照本页「图示」一节，」开头，只比图里画出来、拖得出来的东西。**要用户在批次审核时确认 `wquant-compare` 和 `moe-inf-compare`**：不同意的话改成「概念」题（id、题数不变），对应 spec 里「↑ 回看图示对比」的计数（`.qi__fig`）和 `data-type="对比"` 的计数改成 0。
2. **任务顺序、order 和前缀。** `WeightQuantExplorer`（Task 1）→ weight-quantization（2）→ `LowBitPanel`（3）→ activation-fp8-fp4（4）→ `MoeInferenceExplorer`（5）→ moe-inference（6）。order 按前沿文件 D 表：12、13、14。权重量化在激活量化之前（激活量化的页引用 weight-only 和 `W8A8` 的区别，`LowBitPanel` 用 Task 1 的 `roundHalfEven`）。题目 id 前缀 `wquant-`、`lowbit-`、`moe-inf-`；CSS 前缀 `wqx__`、`lbp__`、`mie__`（开始前的检查确认 `viz.css` 里没有这三个前缀；`lbx` 已经被 load-balance 的图用了，不要用）。
3. **三张图的类型照前沿文件 D 表。** 权重量化和 MoE 推理是 Explorable（要拖比特数、分组、batch、卡数看读数怎么变），激活量化是 Compare（四种格式是并列的，Compare 在电脑上排成 2 × 2、手机上一列，不画演变箭头）。activation-fp8-fp4 的维度表只写最细的一级 scale，其余写进图注，1280 上余量 89px。
4. **weight-quantization 的玩具数据（Task 1）。** 权重是 (−0.5, 0.5) 里按黄金分割取的数，输入通道 21 那一列乘 4，8 行里有 6 行的 scale 由它决定；激活是各通道自己的分量加一个所有通道共有的分量（通道之间相关，GPTQ 才有可补偿的方向），输入通道 6 乘 8。三种方法都是对称量化、不截断（AWQ 论文另外为权重搜截断的范围，图里没有，图注和页面写明，所以 $\alpha = 0$ 时图里的 AWQ 就是 RTN、论文里的不是）。输出误差在校准用的同一批激活上算。`np.round` 是正好一半取偶数，`roundHalfEven` 照它写。
5. **玩具数据和孪生实现（E13）。** 三张图的数都在 `src/lib/` 里按公式精确算出，图注都有「示意」二字；玩具的权重、激活、路由都是编的，不对应哪个模型。每一页的解法和图用同一套规则（`wqRun` 和 `weight_quantization.py`，`lbRun` 和 `activation_fp8_fp4.py`，`miRun` 和 `moe_inference.run`），测试锁定同样的读数；每个「确认测试抓得住典型的错误」一步写了另一边对应的那个错误。图里的 GPU 是 prefill-decode 那一页「假设」的那一张（600 TFLOPs/s、4 TB/s、拐点 150），不是哪一款真卡。
6. **`LowBitPanel` 的 INT8 用每个 token 一个 scale。** SmoothQuant 表 1 里按通道给激活定 scale 精度最好，但和 INT8 矩阵乘的 kernel 对不上（scale 要能提到求和外面，见 activation-fp8-fp4「推导」）；页面写明这一点，维度表也写「每个 token」。
7. **格式的定义照规范。** FP8 `E4M3` 最大 448、最小次正规数 $2^{-9}$、没有无穷（2209.05433 表 1；超过 448 截到 448 是 `OCP` 的饱和模式，PyTorch 的 `float8_e4m3fn` 直接转会得 NaN，所以先 `clamp`）；MXFP4 按 `OCP` `MX` v1.0（每 32 个元素一个 `E8M0` 的 scale，§6.3 的取法是不超过 amax 的最大的 2 的幂再除以 4，是建议、不是强制，缩放后超过 6 的截到 6）；NVFP4 按 2509.25149 附录 B（每 16 个一个 `E4M3` 的块 scale，整个张量一个 FP32 的 scale，块 scale 转 `E4M3` 用就近舍入）。硬件照 Nvidia 的两篇博客（Hopper 2022 年 3 月、NVFP4 2025 年 6 月）：FP8 从 Hopper 起，MXFP4 和 NVFP4 都是 Blackwell 的 Tensor Core 支持；INT8 的 Tensor Core A100、H100 都有。
8. **moe-inference 的模型（Task 5、6）。** 路由按期望算，不抽样：每个 token 独立地以概率 $q_e$ 选中 expert $e$，$\sum_e q_e = k$；均匀时 $q_e = k/E$，偏斜时正比于 $1/(名次 + 1)$（玩具的 Zipf 分布，名次用固定种子的线性同余数列洗牌，热门 expert 散在各卡），超过 1 的截到 1、其余按比例放大。被选中的 expert 是 $\sum_e 1 - (1 - q_e)^B$，算术强度只算读 BF16 的权重，等于被选中的 expert 平均分到的 token；expert 按编号连续地分给各卡，卡比 expert 多时只用到 $E$ 张；all-to-all 是 dispatch 加 combine、每份 $d = 7168$ 个 BF16、平均 $(G-1)/G$ 在别的卡上，是上界（不合并发往同一张卡或同一个节点的几份）。`replicate_hot_experts` 是计划作者写的增量的最小化最大值（Task 6），挪的量 $\min(x, (L_s - L_t)/2)$ 保证最忙的卡不变忙；`EPLB` 把负载平均分给副本，没有这个保证（$(10, 9.5)$ 的反例），页面把两种都写了，并写明 token 数不等于时间。
9. **论文的数都核对过（E13）。** 前沿文件标 [记忆] 的条目都读了原文；论文的数都带测试设置和版本，见「核对过的数字」。计划作者按公式算的数（图的读数、计算题的字节数和强度、对比题的平均误差、手算的例子）在任务里写明「计划作者算的」，不当成论文的数。页面里不写核对不了的数。
10. **缩写（E5，D61）。**
    - 登记 `RTN`、`GPTQ`、`AWQ`（Task 2）、`INT8`、`INT4`、`FP4`、`MXFP4`、`NVFP4`（Task 4，`FP8` 加 `topic`）、`EP`（Task 6）。新登记的缩写第一次出现时写出全称或中文：weight-quantization「直觉」里写「RTN（Round-To-Nearest）」「GPTQ（2210.17323，论文没有给这个名字的全称）」「AWQ（Activation-aware Weight Quantization，2306.00978）」；activation-fp8-fp4「直觉」里写「INT8（8 位整数）」「FP8（8 位浮点）」「FP4（4 位浮点）」「MXFP4（Microscaling FP4，`OCP` 的 `MX` 规范里的 4 位格式）」「NVFP4（Nvidia 的 4 位浮点格式）」「INT4（4 位整数）」；moe-inference「直觉」里写「大规模专家并行（EP，Expert Parallelism）」。
    - 正文里不写：`FA2`、`FA3`、`IO`、`GEMM`、`GEMV`、`COW`、`DRAM`、`SM`、`TBT`、`ITL`、`AFD`、`DP`、`SSD`、`CFG`、`FSM`、`DFA`、`PDA`、`RAG`（矩阵乘写「矩阵乘」，attention 与 FFN 分离写中文，数据并行写中文）。每个页面任务的完整检查里有一条 `grep -nwE` 核对（论文标题里的不算）。
    - 只在反引号里写：`E4M3`、`E5M2`、`E2M1`、`E8M0`、`W4A16`、`W8A8`、`MXFP6`、`INT2`、`OCP`、`MX`、`KIVI`、`FOSCAR`、`EPLB`、`CRAFT`、`HOBBIT`、`RIVET`、`FastAFD`、`TCP`、`README`、`TMA`、`CXL`、`GB200`、`GB200 NVL72`、`QK4PV8`、`wide EP`，以及模型名和硬件型号（`OPT-175B`、`DeepSeek-V3`、`Kimi-K2`、`L40S`、`RTX 4090`、`Jetson AGX Orin` 等）。keyPoints 里的模型名也加反引号；`stats` 的 `label` 是纯文字，不加（D49）。
    - 论文名、方法名和系统名直接写：GPTQ、AWQ、SpQR、OBC、LLM.int8()、SmoothQuant、QuaRot、SpinQuant、SageAttention、MegaScale-Infer、ExpertFlow、AcceptMoE、FastEEP、TensorRT-LLM、vLLM、SGLang。
    - 标题、`summary`、`stats` 的 `label` 和 `value`、词条的 `full` / `zh` / `desc` 是纯文字（D49）：没有 `$` 公式和反引号，也不能有没登记的全大写词；九条词条的 `zh`、`desc` 都过了禁用词。
11. **指向和 `related`（8d 做完以后）。** weight-quantization `[activation-fp8-fp4]`；activation-fp8-fp4 `[weight-quantization, flash-attention, train-inference-mismatch]`；moe-inference `[moe-basics, moe-load-balancing, pd-disaggregation]`（和前沿文件 D 节末尾建议的一致）。已有页面：flash-attention 加 activation-fp8-fp4（Task 4），变成 3 个；train-inference-mismatch 加 activation-fp8-fp4（Task 4），变成 5 个；moe-basics 加 moe-inference（Task 6），变成 5 个；moe-load-balancing 加 moe-inference（Task 6），变成 3 个；pd-disaggregation 加 moe-inference（Task 6），变成 4 个。prefill-decode 只加半句指向 weight-quantization（Task 2），`related` 不改（已经 5 个，前沿文件没有建议加）。train-inference-mismatch 不进 moe-inference 的 `related`（它讲 RL 里两端走不同的 expert，本页不讲）。指向 hardware、long-context 这些还不存在的模块只写纯文字。8a–8c 的页面上没有留作纯文字、等 8d 换成链接的指向（计划作者 grep 过）；pd-disaggregation 的 keyPoint 提到 attention 和 FFN 分开，只加 `related`。
12. **2026 年 6 月以后的论文（arXiv 编号 2606 起）严格只放进面试追问（D36、E11、E15）。**
    - 它们不出现在 keyPoints、stats、summary、正文的 `Callout`、「直觉」「推导」、图注和图里的文字里（D39）；只在题目答案里以「**追问：…**」开头的段落里出现，写成「2026 年的 2611.15842」，限定词照搬摘要，摘要没写的设置写明「没写」，单作者的写明，都只看了摘要。本计划用到的：weight-quantization 的 2607.27591（Prox）、2610.28537（以 v2 的摘要为准）、2611.11223（SGA-Sparse）；activation-fp8-fp4 的 2611.09722（`FOSCAR`，5 位作者）、2611.30027（单作者，以 v3 为准）、2611.32873；moe-inference 的 2608.02989（AcceptMoE，以 v2 为准）、2609.04453、2610.18451（FastEEP）、2611.07149（`FastAFD`）、2611.15842、2612.01990（`RIVET`）、2612.06435。
    - 2026 年 6 月以前的 2026 年论文可以进正文：2603.08747、2602.09721、2603.28768（`CRAFT`，以 v2 为准）、2605.28302。pd-disaggregation 上 TraCT 的追问（2612.13607）不动。
13. **解法的语言。** weight-quantization 用 NumPy（GPTQ 的 Cholesky 用 `np.linalg.cholesky`）；activation-fp8-fp4 用 PyTorch CPU（FP8 的转换要 `torch.float8_e4m3fn`，float64 的张量）；moe-inference 用纯 Python（都是加减乘除和排序）。三个文件互不 import，后面的任务也不 import 它们。
14. **加速和精度的写法。** 每个倍数都带「相对谁、什么模型、什么硬件（型号和张数）、batch、负载或序列长度」，论文没写的写「没写」；论文的「up to」写「最多」；同一篇几个版本的数不同时写明用的是哪个版本。量化的精度写明模型、比特数、分组、校准数据、任务或指标和对照（例如 GPTQ 的 `OPT-175B` WikiText2 困惑度 4 bit RTN 10.54 对 FP16 8.34）。解析模型和按模型估算的结果（2602.09721、2605.28302）写「不是实测」。
15. **已有页面的最小改动（E4、E10）。** 被改的页面都不改 `reviewed`、`updated`；没有 `reviewed: true` 的页面被改（`glu-ffn` 已审，激活稀疏放进 weight-quantization 的追问，不改它）。
    - prefill-decode（8a 的页，8c 改过别的句子）：推导里「对长提示的 prefill 帮助不大。」后面加半句指向 weight-quantization（Task 2）。
    - flash-attention（8a 的页）：FlashAttention-3 那一题「把离群值摊平。」后加一句指向 activation-fp8-fp4，`related` 加 activation-fp8-fp4，spec 的 `#related a` 2 → 3、清单加一项（Task 4）。
    - train-inference-mismatch（第 2 批，等用户审）：第一题「精度」那一条「2512.01374 把这个组合当作压力测试。」后加一句指向 activation-fp8-fp4，`related` 加 activation-fp8-fp4（Task 4）。
    - moe-basics（第 4 批，等用户审）：`moe-basics-tradeoffs` 的「代价」第 5 条后加一句指向 moe-inference，`related` 加 moe-inference（Task 6）。
    - moe-load-balancing（第 4 批）：只加 `related`（Task 6）。
    - pd-disaggregation（8b 的页）：只加 `related`，spec 的测试名和清单加 moe-inference（Task 6）。
    - 8a、8b 页面上的一句只锚最短的一小段（「依赖已有页面的原文」一节标了「执行前要复核」）。改了什么都列进「8d 决定」，让用户在批次审核时一起看。
16. **图里文字的宽度和命中（D43、D41、D48）。** 三张图里每类 SVG 文字都由各自的 spec 用 `getComputedTextLength()` 量过，不超过格子、行或框的宽度减 3（每边至少 1.5）。细线（`LowBitPanel` 的短横和括号、`MoeInferenceExplorer` 的拐点和平均线）都有一条透明的命中线（`__hit`，`stroke: transparent`），E2E 对准细线外面、命中线里面的一点悬停，先用 `elementFromPoint` 确认那一点最上面的就是命中线。要接鼠标的格子和柱都有填充色（D48）；`WeightQuantExplorer` 的分组框不接指针（`pointer-events: none`），联动交给读数和误差热力图。
17. **只读了摘要的论文。** 2026 年 6 月以后的 13 篇和 AcceptMoE 的 v2 只用了 arXiv 摘要，措辞照摘要，限定词照搬。其余论文读了原文的相关小节（见「核对过的数字」）。论文的推测写「推测」「认为」「论文的看法是」，结论写「说」「测到」；计划作者自己推的写「这是推算」「计划作者推的」。

### 联动 key

| 页面 | key | 图里 | 代码里（`@hl` 行） |
|---|---|---|---|
| weight-quantization | `bits` | 有效比特数那一行读数 | `effective_bits` 里 `return bits + scale_bits / group` |
| | `scale` | 分组的框、scale 个数那一行读数 | `group_scales` 里 `g = np.abs(w).reshape(-1, group).max(axis=1, keepdims=True) / qmax` |
| | `round` | 误差的热力图、均方误差那一行读数 | `quantize_rtn` 里 `q = np.clip(np.round(w / scale), -qmax, qmax)` |
| | `out` | 输出误差那一行读数 | `output_error` 的 return |
| | `gptq` | GPTQ 那一行读数 | `gptq_quantize` 里 `w[:, j + 1:] -= np.outer(err, U[j, j + 1:])` |
| | `awq` | 激活的柱、AWQ 那一行读数 | `awq_search_scale` 里 `s = x_mean ** alpha` |
| activation-fp8-fp4 | `int8` | INT8 面板的短横、离群值的标注和那一行读数 | `quant_int8` 的 return |
| | `e4m3` | FP8 面板的短横、离群值的标注和那一行读数 | `fake_quant_fp8` 里转成 `float8_e4m3fn` 的一行 |
| | `e2m1` | MXFP4 和 NVFP4 面板的短横、离群值的标注和那一行读数 | `e2m1` 里 `i = i + (tie & (i % 2 == 1)).long()` |
| | `scale` | 四个面板的括号、scale 那一行读数、维度表「scale 的粒度和格式」一列 | 四个量化函数里算 scale 的 4 行 |
| | `err` | 误差柱、误差那一行读数 | 没有代码 |
| | `bits` | 平均比特数那一行读数、维度表「平均比特数」一列 | `avg_bits` 的 return |
| moe-inference | `tpe` | 每个 expert 的柱、第一行读数 | `tokens_per_expert` 里 `return [batch * p for p in q]` |
| | `ridge` | 拐点的虚线、第二行读数 | `intensity` 里 `return batch * k / active` |
| | `gpu` | 每张卡的柱、第三行读数 | `gpu_loads` 里 `return [sum(tokens[g * per:(g + 1) * per]) for g in range(gpus)]` |
| | `a2a` | 第四行读数（图里没有） | `a2a_bytes_per_token` 里 `return 2 * k * hidden * nbytes * (gpus - 1) / gpus` |

### 核对过的数字

计划作者和四个核对 agent 从 arXiv 取原文（HTML 默认是最新版，图里的数从 PDF 读）、读了对应小节核对，括号里是读的版本；标「摘要」的只读了 arXiv 摘要页。规范和博客读的是 2026-12-17 能取到的版本；`EPLB` 读的是 GitHub 主分支（2026-12-17）上的 `README` 和 `eplb.py`，只当文本读，没有运行。前沿文件里标 [记忆] 的条目都在下面核对过。**事实核对时请重新读一遍这些小节**，尤其是「最需要核对的事实」（「8d 决定」里列出）。

**版本：** 几个版本之间数字或说法不同的，页面都标了版本或避开了那个数：
- 2210.17323（GPTQ）v1 的速度是「约 2 倍」「4 倍」（表里 1.90 倍、4.46 倍）；页面写 v2（表 6 的 3.24 倍、4.5 倍是 3 bit、batch 1、生成 128 个 token，1 张 A100 对 5 张 A100、2 张 A6000 对 8 张 A6000）。
- 2306.00978（AWQ）v1 的缩放是 $s = s_X^\alpha \cdot s_W^{-\beta}$、标题数是「比 GPTQ 快 1.45 倍」；页面写 v6。
- 2404.00456（QuaRot）v1 的摘要是 0.29 个困惑度点，v2 是 0.47（`Llama-2-70B` 3.32 到 3.79，`W4A4KV4`，权重用 GPTQ）；页面写 v2。v2 的结论一节还留着 2.16 倍、3.39 倍，页面不用。
- 2405.16406（SpinQuant）v4 的「比 QuaRot 好 45.1%」（v1 是 30.2%、34.1%）从表 5 算不出来，页面写点数（8 个任务 64.0 对 66.9，差 2.9 个点）。
- 2603.28768（`CRAFT`）v1 的标题是「Cost-aware Expert Replica Allocation with Fine-Grained Layerwise Estimations」；页面写 v2 的标题和数。
- 2410.17954（ExpertFlow）v1 的标题和「2 到 10 倍」是另一版；页面写 v2。
- 2504.02263（MegaScale-Infer）页面写 v4（§8 的稳定性观察、端到端 1.18 倍都是 v4 才有）。
- 2608.02989（AcceptMoE）、2610.28537、2611.30027 的摘要各版不同，页面写注明的那一版（v2、v2、v3）。
- 2412.19437（`DeepSeek-V3`）§3.4 在 v1、v2 里一样。

**各页的数：**
- **weight-quantization**
  - 2210.17323（GPTQ，v2，§3–§5、表 3、表 5、表 6、表 7）：逐列更新用式 (2)（来自 OBQ），阻尼是平均对角线的 1%，块大小 128，校准是 C4 里 128 段、每段 2048 个 token；「同样的顺序也行」论文说的是「通常差别很小」、理由带「Most likely」；act-order 不在论文里（是仓库的 reorder）。`OPT-175B` WikiText2 上 4 bit RTN 10.54、FP16 8.34，`OPT-66B` 上 RTN 崩到 110；主表是每行非对称的 min-max、不分组，分组 128 约多 0.15 bit。
  - 2306.00978（AWQ，v6，§3、§4.1、§5.3、表 1、表 2、表 4、表 9）：校准集的条数论文没写（只说 Pile 里的一小部分），数据效率的「10 倍」是 `OPT-6.7B` `INT3`-g128 上 16 条对 192 条；$\alpha$ 在 [0, 1] 上搜 20 个点；$\alpha = 0$ 不等于 RTN（AWQ 另外按均方误差搜权重的截断）；「大幅值的输入通道更重要」是假设（「We hypothesize」）；§4.1 的 10 ms 对 310 ms 是 `LLaMA-7B`、`RTX 4090`、batch 1、200 个 token 的提示对生成 20 个 token，正文没写「prefill 受算力限制」；TinyChat 的「3 倍以上」相对 HuggingFace FP16、batch 1、提示 4 个 token、生成 200 个，各模型的数只在图里。
  - 2306.03078（SpQR）：「接近无损」（相对困惑度差不到 1%）要 4.63 到 4.71 bit（`LLaMA` 7B 到 65B）、4.44 到 4.46 bit（`Falcon`）；离群权重不到 1%（最好 0.2% 到 0.5%），按 OBS 的敏感度挑；3.4 倍是显存的压缩比。
  - 2208.11580（OBC）：逐列更新的式 7 和 GPTQ 的式 (2) 是同一个；OBC 没给阻尼的取值。
  - 2026 年 6 月以后（摘要）：2607.27591（Prox，「最多 1.99 倍」端到端解码、FFN 稀疏 70%，摘要没写 GPU、batch 和对照）、2610.28537（v2：保留 63% 到 68% 对 BF16 的 71% 到 73%，约是完整模型 QAT 一半的算力）、2611.11223（SGA-Sparse，要约 300 亿 token 的训练，摘要没给实际的加速）。
- **activation-fp8-fp4**
  - 2208.07339（LLM.int8()，§3、§4、表 5、附录 D.2）：阈值 6.0、离群的是约 0.1% 的特征维；6.7B 处的「突变」只在按参数量看时成立，按困惑度看是渐变（§4，论文说「We hypothesize」）；矩阵乘的「约 2 倍」是 175B 形状的 FFN，带分解时 1.81 倍、13B 时 1.22 倍、更小时更慢，GPU 没写；端到端 `BLOOM-176B` 在 8 张 A100-80GB、batch 1 时 253 对 239 ms 每 token，反而稍慢。
  - 2211.10438（SmoothQuant，v7，表 1、表 2、表 8、§5）：O1–O3 的权重都是每个张量一个 scale；$\alpha$ 对 OPT、BLOOM 是 0.5，`GLM-130B` 0.75，Llama 系列 0.8 到 0.9；校准是 Pile 里随机 512 句；「最多 1.56 倍」是 O3、FasterTransformer、一张 A100-80GB 上 `OPT-13B` 和 `OPT-30B` 的 prefill（论文没写 batch），解码最多 1.42 倍（表 8）；「2 倍显存」是 1.96 倍。
  - 2209.05433（FP8 Formats，表 1）：`E4M3` 最大 448、没有无穷、两个 NaN 编码；超出时饱和还是 NaN 是转换的模式。
  - `OCP` `MX` v1.0（§5、§6.3、表 3）：块 32、`E8M0` 的 scale；scale 的取法是建议；缩放后落在 (6, 8) 的值会被截掉（2502.20586 §3.1 说约 3%）。2310.10537（MX 论文）：LLM 上只有直接转换的结果（`LLaMA-7B` WikiText 困惑度 FP32 9.488、MXFP4 权重 + `MXFP6` 激活 11.147、全 MXFP4 27.201），没有微调过的 MXFP4 LLM。
  - 2509.25149（NVFP4 预训练，附录 B、§4）：12B 模型是 Mamba 和 Transformer 的混合（`Nemotron-H` 架构），16% 的线性层留 BF16；Hadamard 只用在 Wgrad，2D 的 16 × 16 scale 只用在权重，随机舍入只用在梯度；论文没测训练的加速（表 1 的 4 倍、6 倍是峰值算力）。
  - NVFP4 博客（2025 年 6 月）：「1% 或更少的下降」只在图里、是取整的百分点（`DeepSeek-R1-0528`），PTQ 的设置没写；Blackwell 的 Tensor Core 也加速 MXFP4。Hopper 博客（2022 年 3 月）的 FP8 峰值标的是「preliminary」。
  - 2404.00456（QuaRot，v2，§4、表 1、表 16）：在线的 Hadamard 在 down_proj 之前（FP32）、out_proj 之前（跨 head 的部分）、RoPE 之后的 Q 和 K 上；「最多 3.33 倍」是一个 transformer 块、一张 `RTX 3090`、序列 2048、batch 32（表 16；引言写 batch 64）。
  - 2405.16406（SpinQuant，v4，§3、表 1）：只学 R1、R2（Cayley SGD，WikiText-2 的 800 条、100 步），R3、R4 是固定的 Hadamard；8 个任务上比 QuaRot 高 2.9 个点。
  - 2402.02750（`KIVI`，§3、表 2、表 3）：value 按 token 量化的理由是 attention 的稀疏性（论文叫「intuition」）加上测到的约 15 倍输出误差；key 每 32 个 token 一组；保留 FP16 的窗口 R = 128；速度只在 `Llama-2-7B`、一张 A100-80GB、ShareGPT 上测，2.35 到 3.47 倍跨 R = 128 和 32，2.6 倍只在图里。
  - 2410.02367、2411.10958、2505.11594（SageAttention 1–3）：v1 默认的 kernel 里 $\tilde P$ 和 V 留 FP16；v2 是每个线程（不是每个 warp）的 INT4 Q、K，$\tilde P$ 用 `E4M3`，V 按通道；v3 用 NVFP4（1 × 16、`E4M3` 的 scale），`RTX 5090` 上 1038 TOPS 对 FlashAttention-2 的 214。
  - 2502.20586（Training LLMs with MXFP4，§3、§5）：MXFP4 只用在反向；「比 FP8 快 1.3 倍以上」是用 A100 上的 INT4、INT8 代替估算的反向时间，作者没有 FP4 硬件。
  - 2603.08747：fake quantization、只看 WikiText-2 困惑度、`Qwen2.5`；论文把 NVFP4 的 scale 写成 4 位（是错的），页面只用「MLP 的 up 和 down 最敏感、attention 最不敏感、MXFP4 比 NVFP4 敏感」。
  - 2026 年 6 月以后（摘要）：2611.09722（`FOSCAR`：整数的 `INT2`、`INT4` KV，`B200` 上 `INT4` 对 TensorRT-LLM 的 NVFP4 只是 1.00 倍）、2611.30027（v3：1.10 到 1.48 倍要每个形状取最好的切分，固定切分时 1.00 到 1.47 倍；v1 的服务端加速在 v2 撤回；120K 上下文比 BF16 的 KV 掉 15 个点）、2611.32873（NVFP4 从旋转里得到的好处更少；按张量加一个大 scale 救不了 MXFP4）。
- **moe-inference**
  - 2412.19437（`DeepSeek-V3`，§3.2、§3.3.3、§3.4、§4.2、§4.5.3、§6）：prefill 的最小单元 4 个节点 32 张卡、attention 4 路张量并行加序列并行、8 路数据并行、MoE 32 路专家并行；decode 40 个节点 320 张卡、80 路数据并行、320 路专家并行、每张卡一个 expert，另外 64 张卡放冗余 expert 和共享 expert（各几张没写）；decode 把共享 expert 当成总被选中的 routed expert（每个 token 9 个）；decode 时每个 expert 的 batch「通常在 256 个 token 以内」、瓶颈是访存；prefill 的两个 micro-batch 重叠是部署了的，decode 的重叠是「还在探索」；冗余 expert「例如每 10 分钟」按统计重选，prefill 每张卡 8 个原来的加 1 个冗余；动态冗余（放 16 个、激活 9 个）是还在探索的；训练时每个 token 最多送到 4 个节点，dispatch 用 FP8、combine 用 BF16；共 61 层、前 3 层稠密，$d = 7168$，每层 1 个共享 expert 加 256 个 routed expert、中间维度 2048。
  - `EPLB`（`README`、`eplb.py`）：负载是输入，怎么估计不在仓库的范围里（滑动平均只是「常见的做法」）；按节点数能不能整除 expert 的组数选分层还是全局，prefill、decode 只是「可以用」；`eplb.py` 把一个 expert 的负载平均分给它的副本，每张卡的副本数一样。
  - 2504.02263（MegaScale-Infer，v4，§2.3、§4.1、§6、§7、§8）：只测 decode，「最多 1.90 倍」是 `Scaled-MoE`（317B，自有模型）上每张卡的吞吐、相对 TensorRT-LLM（对 vLLM 是 7.11 倍），80 GB 的 Ampere GPU、BF16、生产的请求（输入和输出的中位数 571 和 159）、token 间隔不超过 150 ms；带 prefill 的端到端最多 1.18 倍；H20 加 `L40S` 单位成本 1.86 倍（引言写 1.7 倍）；至少 3 个 micro-batch；§6 的放置允许把一个 expert 的 token 按比例分给副本；§2.3 的 156 个 token（A100 的 312 TFLOPs/s 除以 2 TB/s）。
  - 2602.09721（v1，§1、§3–§5）：解析模型（只实测了分组的矩阵乘），H800 上分离的硬件算力利用率上限 33.1%、大规模专家并行约 60%（按 DeepSeek 公开的数估计）；多数配置下不如大规模专家并行；超节点、粗粒度的 expert（`Step3` 5120 对 `DeepSeek-V3` 2048）更可能受益。论文也说 PD 分离下 MLA 的 attention 受算力限制，所以本页写 attention 受带宽限制时带「MHA、GQA 时」。
  - 2605.28302：128 张 B200、按模型估算（AIConfigurator 加 AstraSim）、TensorRT-LLM 后端；吞吐上多数是 16 个单节点 8 张卡的副本最好，分离只在 `GPT-OSS-120B` 的对话负载上吞吐最好，延迟上分离都最好；没有单列跨节点的大规模专家并行基线。
  - 2603.28768（`CRAFT`，v2，§2.3、§3.2、§5.2、§5.3、附录 C）：goodput 相对 `EPLB` 平均 1.14 倍、最多 1.2 倍（`DeepSeek-R1` 1.15 倍、`Kimi-K2` 1.12 倍），8 个节点 64 张 A100-80GB、BF16、SGLang v0.4.8、输入 4096 输出 256；`EPLB` 基线每层每张卡一个副本，KV cache 降 19%、75%、24%；收益来自 prefill 和 TTFT，decode 的 token 间隔不变（附录 C 说 decode 时 token 少、attention 占的时间更多）；卡越多越不均衡（§3.2）。
  - 2410.17954（ExpertFlow，v2）：一张 A40；9.99 倍是 `Switch-128` 只缓存 4 个 expert 时相对 `SE-MoE`；`Mixtral-8x7B`、`Qwen1.5`、`DeepSeek-MoE` 上相对 LRU 的 Cache-MoE 1.99、2.12、1.94 倍；预测器 7.21 MB。
  - 2411.01433（`HOBBIT`）：PCIe 4.0 拷一层约 80 ms、`RTX 4090` 算约 3 ms；拷贝占 85.5%（`RTX 4090`）、94.5%（`Jetson AGX Orin`）；`Mixtral-8x7B` 67% 高精度、30% 低精度、3% 跳过；「最多 9.93 倍」是 `Phi-MoE` 在 `Jetson AGX Orin` 上相对 MoE-Infinity 的平均（8 位模型、2 位替代、batch 1），`Mixtral-8x7B` 3.64 倍，`RTX 4090` 上 2.30、3.92 倍；单独预取 1.01 倍。
  - 2026 年 6 月以后（摘要）：2610.18451（FastEEP 的 4.5 到 11.7 倍是扩缩容的速度）、2611.07149（`FastAFD`：`GB200 NVL72` 上相对 vLLM 的大规模专家并行 `Qwen3` 1.17 倍、`Qwen3.5` 1.16 倍、`MiniMax-M2.5` 持平）、2611.15842（`OLMoE-1B-7B`、`L40S`；Belady 式换出的拷贝是 LRU 的 1/2.1）、2608.02989（v2：90.63% 对 90.90%，1.290 倍、卸载时 2.06 倍）、2612.01990（`RIVET` 最多 1.55 倍，摘要没写设置）、2612.06435（路由是 router 直接作用在 token 的 embedding 上得到的，10 个 routed expert 层叠起来、两个 8 张 H100 的节点，1.16 倍和 1.89 倍）、2609.04453（router 的重要性信号在过度均衡时失效，没说剪枝没用）。
- **计划作者自己算的（不是论文的数）：** 三张图的全部读数；`wquant-calc` 的字节数、`wquant-decode` 的强度、`wquant-compare` 每列的平均误差；`lowbit-kv` 的字节数、`lowbit-smooth` 里 $s_j = 10$ 的例子；`moe-inf-calc` 的 2 个 token、约 222 个被选中的 expert、强度 2.3、4800 个 token、229,376 和 200,704 字节、约 88 MB、2.8 GB、163 GB、5.1 GB（按 BF16 推算）；`moe-inf-replicate` 手算的 $(4, 4, 3.75, 4.25)$ 和平均分的反例 14.5。

### 维度表和公式的余量

计划作者在演练树（`main` 的 `1e76619` 加 Task 1–6 的提交）上用 `npx astro preview --port 4393 --host 127.0.0.1` 量过（执行时换成 4399）；表格余量是 1280 宽时表格容器宽减去表格按 `max-content` 排开的宽度，公式余量是每个 `.katex-display` 的 `clientWidth` 减去 `.katex-html > .katex-base` 的总宽，答案全部展开；代码块是每个 `pre` 和 AnnotatedCode 的 `.ac__code` 的 `scrollWidth − clientWidth`：

| 页面 | 表格余量（1280） | display 公式 | 最小余量 1280 / 390 | 390 页面横向溢出 | 390 会滚动的公式 | 1280 会滚动的代码块 |
|---|---|---|---|---|---|---|
| weight-quantization | 没有表格 | 6 | 429 / 19px | 0 | 无 | 无 |
| activation-fp8-fp4 | 89px（760 − 671），亮暗一样 | 6 | 419 / 9px | 0 | 无 | 无 |
| moe-inference | 没有表格 | 6 | 546 / 136px | 0 | 无 | 无 |

每个公式的余量（1280 / 390）：weight-quantization 626 / 216、573 / 163、536 / 126、555 / 145、429 / 19、484 / 74；activation-fp8-fp4 推导里 scale 提到求和外面 461 / 51、SmoothQuant 的 $Y$ 497 / 87、$s_j$ 595 / 185、浮点数的值 530 / 120、NVFP4 的 $s_{enc}$ 和 $s_b$ 419 / 9、NVFP4 的 $\hat x$ 558 / 148；moe-inference 推导里 $n = Bk/E$ 692 / 282、$2ndf/2df$ 675 / 265、$E_{act}$ 546 / 136、all-to-all 的字节数 625 / 215、最忙的卡比平均 687 / 277、$y$ 576 / 166。三页的答案里都没有 display 公式，没有 `\qquad`。演练时 activation-fp8-fp4 的维度表第一次是负的（硬件写全了），缩短单元格以后是 89px；它的第一个公式在 390 上溢出，改写了；`activation_fp8_fp4.py` 和 `moe_inference.py` 各有一行在 1280 上超出（40px、36px），都拆成了两行。

被改的已有页面在 1280 上：prefill-decode、flash-attention、pd-disaggregation 的 `pre` 和 AnnotatedCode 都不滚动；train-inference-mismatch（112px）、moe-basics（165px）、moe-load-balancing（13px）的 AnnotatedCode 超出，是改动之前就有的（D62 的全站清单），本计划只改这几页的文字和 `related`，不碰代码。390 上各页的 `pre` 和 AnnotatedCode 在自己的框里滚动、activation-fp8-fp4 的维度表按 `stack` 排成卡片，页面没有横向溢出。

## Global Constraints

- **端口：** 绝不使用、也不探测 4321 端口（本机另有一个无关的服务）。
  - E2E 只用这一种方式运行：`env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`。只跑某个文件时在后面加路径，例如 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/moe-inference.spec.ts`。4399 是 6a–8c 执行时用的端口；控制方指定别的端口时，全文的 4399 一起换（计划作者演练时用的是 4393）。
  - E2E 测的是 `dist/`，改了代码或内容要先 `npm run build`。
  - Playwright 的 `webServer` 会复用已经在这个端口上的服务：跑 E2E 前先停掉自己开的 preview，否则测到的是旧的 `dist`。同一个检查出口只占一个端口；端口上已经有别人的服务时换一个空端口，不要动别人的进程。
  - 跑完用 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 确认没有输出，也就是没有残留进程。停服务只停自己开的，按自己启动时记下的、或 `lsof` 查到的自己那个进程的 PID 停（`astro preview` 在有的终端里会自己转到后台，`Ctrl+C` 停不掉时按 PID 停；进程名显示成 `node …/astro.mjs preview`）。别的代理可能同时在 4394–4398 上跑服务，那些进程一律不碰（「8b 审核后确认的事实」）。跑完也查一下有没有自己留下的无头 Chromium。
  - 只监听本机：预览用 `npx astro preview --port 4399 --host 127.0.0.1`，不绑定 `0.0.0.0`。
- **每个任务的检查顺序：** `npm run typecheck` → `npx vitest run` → `npm run test:py` → `npm run build` → E2E 全量 → 题数和措辞的 `grep`、`papers` 的核对。每一步的预期输出写在任务里。只加单元测试的任务也跑 E2E 全量：它的数字应该不变。本地 E2E 全量大约 2.6 分钟。机器负载很高时，偶尔有和本计划无关的测试在 `page.goto` 或点击上超时；单独重跑那个 spec 能过的，不算失败。
- **依赖：** 不新增任何 npm 或 Python 依赖。
- **日志和备份：** 写进 `.superpowers/sdd/8d-logs/`（`.superpowers/` 已经 gitignore；开始前 `mkdir -p .superpowers/sdd/8d-logs`），不要只放在 `/tmp`。这个目录里已经有计划作者演练时的日志和快照（`rec/`、`tmpl/`、`work/`、`bak/`、`t*-*.log`、几个脚本），不用管，备份文件的名字和它们不冲突。
- **测量工具就地运行：** `.superpowers/sdd/tools/measure.mjs`、`pre-scroll.mjs` 在仓库根目录直接 `node .superpowers/sdd/tools/…` 运行，不要拷进仓库根目录。
- **Python：** 用 `npm run test:py`，有 `.venv/` 就用里面的 Python。不要往全局 Python 里 `pip install`。只跑一个文件时在后面加路径：`npm run test:py -- solutions/inference/test_moe_inference.py`。
  - 做「确认测试抓得住典型的错误」那几步时，先执行 `find solutions -name __pycache__ -prune -exec rm -rf {} +`，并在命令前加 `PYTHONDONTWRITEBYTECODE=1`：同一秒内改了文件、文件大小又没变时，Python 会用旧的 `.pyc`。加 `-o addopts=` 能看到失败的测试名。
  - 这几步改的文件都还没提交：恢复要靠备份，**不要用 git 的检出或还原命令恢复文件**，那会把同一任务里其他还没提交的修改也一起冲掉。改之前 `cp <文件> .superpowers/sdd/8d-logs/<文件名>.bak`，看完 `cp` 回来，再用 `cmp` 确认和备份一样。
  - 变异检查里不要试会让循环走不出去的改动（例如 Task 6 的 `select_probs` 里删掉 `capped |= over`，截到 1 的 expert 永远加不进已截的集合）：测试会卡住，任务里列出的变异都试过、不会卡住。`replicate_hot_experts` 原样时每一步用掉一个槽，一定会停；不在清单里的改动（例如删掉 `share[dst][e] = y`）可能不停，不要试。
- **import 路径：**
  - `src/lib/**` 和 `src/components/viz/**` 用相对路径（`../../lib/moe-inference`），因为 Vitest 没有 `@/` 别名；
  - MDX 和 `.astro` 用 `@/`；
  - 解法和测试按模块名 import：`from weight_quantization import …`、`from activation_fp8_fp4 import …`、`from moe_inference import …`。三个解法互不 import，`pytest.ini` 不用改。
- **内容规则：**
  - 界面和正文用中文，技术术语保留英文。只用公开资料，网站对整个互联网公开。使用包容性用语。
  - 新页面的头部：`reviewed: false`、`updated: 2026-12-17`；不用 YAML 锚点和 `<<:` 合并键。被改的已有页面不改 `updated`，也不改 `reviewed`。
  - YAML 的普通标量（不加引号的字符串）里不能有「空格 + 冒号 + 空格」。keyPoints 不能以反引号开头，最多 5 条（schema 的上限）。
  - `related` 只能指向已经存在的知识点，而且必须双向，最多 8 个。构建检查，`samples.spec.ts` 也查。每个任务结束时都要双向成立。
  - 正文的二级标题只有 `## 直觉`、`## 图示`、`## 推导`、`## 手撕`，按这个顺序（`samples.spec.ts` 查）。「面试追问」和「论文」由页面自动生成。
  - 题目 `id` 用 kebab-case、全站唯一，前缀：`wquant-`、`lowbit-`、`moe-inf-`。
  - 题目 `type` ∈ 概念 / 对比 / 计算 / 开放 / 手撕。答案是 Markdown + KaTeX。正文和答案都**不用表格**，用列表（维度表只在 `Compare` 里）。
  - 「对比」题只写本页图示里真的画出来的对比，题干以「对照本页「图示」一节，」开头（用「，」不用「：」）：每道对比题都会出现「↑ 回看图示对比」。
  - 论文的 `year` 用 arXiv 编号的年份（`2210.17323` 是 2022，`2603.28768` 是 2026）；没有 arXiv 编号的规范和博客写 `url` 和发表的年份，按年月放在 arXiv 的条目中间。`papers` 按 arXiv id 排序，标题和别的页面已有的写法一致（2412.19437 在 `DeepSeek-V3` 相关的几页写法相同，2605.28302 在 pd-disaggregation、moe-inference 两页写法相同）。页面里按 id 引用的论文都进 `papers`（每个页面任务的完整检查里有一条命令核对），没引用的不进。
  - **2026 年 6 月以后的论文（D36）：** 见 Design decision 12。本计划里的内容已经按这个要求写好，照抄即可，不要自行增补数字。
  - keyPoint 写单篇论文的结论时带上 arXiv 号。
  - 全大写缩写（至少两个大写字母）必须已经登记在 `src/data/glossary.ts`，否则构建失败。代码、公式、反引号、链接地址、MDX 组件的属性、论文标题里的不算；头部的 `title`、`summary`、`keyPoints`、`stats` 的 `label` 和题目都要算。本计划登记的见 Design decision 10。每个新登记的缩写在正文里第一次出现时写出全称或中文（词表的弹出说明不算）。演练时 moe-inference 正文里裸写的 `README` 让构建失败过一次，已经放进反引号。
  - **写作口径：** 见 Design decision 8、14。
  - 措辞（4a 终审）：
    - 乘一个小于 1 的数写「乘上 x」或「降到原来的 1/x」，不写「缩小 x 倍」「少 x 倍」；完整检查里的 `grep` 查「缩小」「少…倍」（同一行里先有「少」后有「倍」就会命中，所以同一段里写倍数时不用「少」，「至少」也算）；
    - 引用别的页面写「〈页面标题〉那一页」，引用本页写「本页「〈节名〉」一节」，不写「下一题」，也不用「一节」指别的页面；
    - 正文里的数学符号放进 `$…$`，代码标识符放进反引号（`group_scales`、`replicate_hot_experts`）；
    - 一句话里不出现两个全角冒号（页面标题里的冒号也算，所以 keyPoints 里不按标题指别的页面）。
  - 「6a」到「7c 审核后确认的事实」照用：给写作者看的话不要漏进页面（「窗口内」「带作者的限定」）；限定词要同步；注释跟着正文改；2026 年 6 月以后的论文 id 也不进图注和图里的字（D39）；多个版本时标版本；公式记号全页一致；孪生实现两边都有能区分方案的测试；人工看一遍要做全四种（1280 / 390 × 亮 / 暗）加悬停；事实核查改了一句，全页找同一说法的兄弟句；「它」紧跟在另一个主语后面时写出主语；两种做法叠加时不要写「或者」；百分点和百分比分开写；标题、`summary`、`stats`、词条是纯文字（D49）；数值性质写清条件；颜色词两个主题都成立（写「颜色淡」、主色、警示色，不写「越深 / 越浅」「浅色」「全白」）；论文自相矛盾时两个都写；比较的对象照论文；每页自己定义符号；面板的说明在 1280 上一行放下；结论还是推测看论文自己怎么说；只对部分情形成立的说法写条件；理由归给说这句话的论文；指向别页时目标页要真的讲到；答案里的代码块在 1280 不横向滚。
  - 「8a 审核后确认的事实」照用：基准测试的数带测试设置（没写的写「论文没写模型和 GPU」）；只对部分结构成立的话带条件（「MHA、GQA 时」），兄弟句一起改；同一个数在一页里只有一种写法；罗马数字的表号和节号不写；评审给的替换文字也要过缩写和禁用词检查；统计口径写清楚；一页里一个符号只有一个意思；测试里每个 `max(...)` 两边都走到、非默认参数也测、argmax 类的断言让最大值不在第一个位置、组件测试每一步断言没有 `<!-- -->`；新页的 AnnotatedCode 在 1280 上也不横向滚动（`pre-scroll.mjs` 的 `scrollingAc`）；red E2E 在构建时就失败时，另外证明 spec 不是空的。
  - 「8b 审核后确认的事实」照用：事实核查改了一句，核查者同时列出页面上说同一件事的其他句子；词条的 `zh`、`desc` 也过禁用词检查；「实测」只用于论文说测了的数，解析模型和按模型估算的写「不是实测」；图的假设写全（moe-inference 的图注写了按期望算、按编号连续地放、all-to-all 平均地分在各卡上）；对比题题干用「，」不用「：」；模型名在 keyPoints 里也加反引号，`stats` 的 `label` 不加；孪生实现一起修；测试要分得出顺序类的错误实现（GPTQ 补偿的方向、`E2M1` 的中点取偶、expert 交错地分卡、副本放到最忙的卡，各任务的变异清单里都有）；修复让某行代码变成多余时删掉它，变异清单里对应的一条随之作废；命中层（D48）沿细线取点统计；代理只按自己启动时记下的 PID 结束进程；red E2E 的变体写明用的是哪种（本计划三个页面任务都把 red E2E 排在登记缩写和改别的页面之前，构建不会失败，直接是 spec 的 16 个测试各自失败）。
  - **「8c 审核后确认的事实」（8d 起照用）：** 见 `.superpowers/sdd/batch1-conventions.md` 里那一节；本计划写页面时对过一遍：「无损」「不变差」这类说法带条件（`replicate_hot_experts` 只保证按 token 数的最大值不升，不是最优，也不是时间）；「大 batch 才过拐点」带例外（attention 读 KV 的部分 batch 再大也省不了，长上下文时更明显）；单方向的证明写明是单方向的；设置里没写的写「没写」；版本号跟着数；卡写「张」；一个符号一个意思；并列和边界两边的实现都钉住（`replicate_hot_experts` 份额一样时取编号小的 expert、一样闲时取编号小的卡，测试里有）；可以指的 SVG 圈用 `fill: transparent`。
  - 引用的页面标题要和页面头部的 `title` 完全一致：「Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT」「FlashAttention 1/2/3：分块、online softmax 与 split-KV」「训推不一致与修正」「MoE 基础：稀疏 FFN、top-k 路由与容量」「MoE 负载均衡：辅助损失、z-loss 与 aux-loss-free」「PD 分离：prefill 与 decode 分到不同的 GPU」，以及本计划的三页「权重量化：GPTQ、AWQ 与 4 bit 权重」「激活量化与低精度格式：SmoothQuant、FP8、FP4 与 KV 量化」「MoE 推理：大规模专家并行、负载均衡与 attention–FFN 分离」。
  - 指向还没有的页面和模块只写纯文字，不加链接（Design decision 11）。
  - 手机上的行内代码：正文里不要写很长的行内代码。`smoke.spec.ts` 在 390 宽下检查每一页有没有横向溢出，在 1280 宽下检查维度表。
  - 公式宽度（5c 的教训）：1280 宽下不能有被截断的公式；不要用 `\qquad` 把两个式子连成一行；答案里的公式要短；公式里的中文 `\text{…}` 也算宽度；量每个 display 的余量是不是负的，不要只看能不能滚动。
  - 代码块宽度（7c、8a 的教训）：答案里的代码块和 AnnotatedCode 在 1280 上不能横向滚动（`scrollWidth − clientWidth ≤ 0`），注释写短、不要对齐注释，长的一行拆成两行；每个页面任务的量宽度一步用 `pre-scroll.mjs` 核对。
  - 表格余量：维度表在 1280 上的余量至少 30px（CI 的 Linux 字体约宽 1.2%）。格子写短，要说的放进答案和图下的说明。
  - MDX 里组件属性不能出现 `>`（例如 `=>`、`->`）。正文里公式以外不要写 `{`、`}`。`ComparePanel` 的 `note`、`from` 是纯文字，反引号会原样显示，不要在里面写反引号。
- **图：**
  - 颜色只用 `src/styles/tokens.css` 的变量。文字只用 `--text`、`--text-2`、`--accent`、`--warn-text`；主色方块上的字用 `--on-accent`。本计划没有新的文字和背景组合，`tests/unit/contrast.test.ts` 不用改。
  - CSS 只追加到 `src/styles/viz.css` 末尾，不改已有规则。类名前缀：`wqx__`（Task 1）、`lbp__`（Task 3）、`mie__`（Task 5）。
  - HTML 元素（读数的行）要能高亮，就在自己那一节里写 `[data-hl-on]` 的规则；SVG 元素用全站的通用规则（`--link-hl` 的描边）。
  - 要接鼠标的 SVG 方块不要 `fill: none`（接不到指针事件）：用表面色或警示色的底填充；细线加透明的命中线（Design decision 16）。
  - SVG 里的文字宽度要实测（D43）：见 Design decision 16。
  - React 组件里相邻的文字节点之间，`renderToStaticMarkup` 会插入 `<!-- -->`：一段文字里有变量时，用一个模板字符串写成一个文字节点，或者把变量放进自己的元素（组件已经这样写了）。
  - 组件单元测试用 `renderToStaticMarkup`。E2E 只用 `toHaveText` / `toContainText` / 计数 / 属性 / 计算样式断言，不比较 HTML。
  - 手机上的点击：E2E 在 390 的项目里用 `tap`，不用 `click`（`viz-helpers.ts` 的 `point()` 已经这样做）。Explorable 的滑块用 `hydrate()` 等水合以后再操作。
  - 测试要能区分方案：每个任务的「确认测试抓得住典型的错误」一步写了换一种实现时应该失败的测试。
  - 每张图都要在 1280×800 和 390×844 下、亮色和暗色主题下各看一遍（Task 2、4、6 的「人工看一遍」）。
- **修改已有文件：** 每处修改都写成「原文 / 改成」两个代码块。
  - 原文在文件里恰好出现一次，可能只是一行里的一段（例如 README 的长段落、答案里的一句）。
  - 代码块末尾的换行只是排版，不算在原文里；原文是一整句时，替换只换这一句。
  - 用编辑工具做精确替换，不要凭印象重写整段。
  - 「末尾追加（前面空一行）」是在文件末尾先加一个空行，再加代码块的内容和一个换行（代码块的第一行不是空行）。
  - 原文是 8d 之前就有的那些，对不上时按「依赖已有页面的原文」一节处理。
- **网址：** 线上地址是 `/llm-knowledge/<module>/<id>/`，本地 preview 的 base 是 `/`。E2E 里写相对路径（`inference/moe-inference/`）。
- **分支与提交：** 在 `plan-8d-quant-moe` 分支上工作，每个任务一个提交，提交信息逐字使用任务里给的。`git add` 只加任务里列出的文件（不要 `git add -A`；`node_modules` 可能是符号链接）。git 的用户名和 noreply 邮箱已经配好，不要改 git config。不要 push、不要合并，由控制方合并和部署。
- **评审快照：** 评审要拷一份树时，`node_modules` 用 `cp -cR` 克隆，不要软链（「7a 审核后确认的事实」）；同时跑的两个评审用不同端口。

---

## File Structure

| 文件 | 职责 | 任务 |
|---|---|---|
| `src/lib/weight-quantization.ts`、`src/components/viz/WeightQuantExplorer.tsx`、`tests/unit/weight-quantization.test.tsx`（新） | 玩具权重和激活、RTN、GPTQ、AWQ，weight-quantization 的 Explorable | 1 |
| `src/styles/viz.css`（末尾追加） | `wqx__`、`lbp__`、`mie__` 各一节 | 1、3、5 |
| `solutions/inference/weight_quantization.py` + `test_weight_quantization.py`（新） | 分组的 scale、RTN、有效比特数、GPTQ、输出误差、AWQ 的缩放搜索（NumPy） | 2 |
| `src/content/topics/inference/weight-quantization.mdx`、`tests/e2e/weight-quantization.spec.ts`（新；Task 4 改 `related`、半句和 spec） | 知识点内容和 E2E | 2 |
| `src/content/topics/inference/prefill-decode.mdx`（改，8a 的页） | 半句指向 | 2 |
| `src/data/glossary.ts`（改） | 登记 `RTN`、`GPTQ`、`AWQ`（Task 2），`INT8`、`INT4`、`FP4`、`MXFP4`、`NVFP4`、`FP8` 的 `topic`（Task 4），`EP`（Task 6） | 2、4、6 |
| `src/lib/low-bit.ts`、`src/components/viz/LowBitPanel.tsx`、`tests/unit/low-bit.test.tsx`（新） | INT8、FP8、MXFP4、NVFP4 的面板，activation-fp8-fp4 的 Compare 面板 | 3 |
| `solutions/inference/activation_fp8_fp4.py` + `test_activation_fp8_fp4.py`（新） | SmoothQuant、INT8、FP8、MXFP4、NVFP4 的伪量化、平均比特数、`KIVI`（PyTorch CPU） | 4 |
| `src/content/topics/inference/activation-fp8-fp4.mdx`、`tests/e2e/activation-fp8-fp4.spec.ts`（新） | 知识点内容和 E2E | 4 |
| `src/content/topics/inference/flash-attention.mdx`、`tests/e2e/flash-attention.spec.ts`（改，8a 的页） | 一句指向、`related`、`#related a` 的个数和清单 | 4 |
| `src/content/topics/alignment-rl/train-inference-mismatch.mdx`（改） | 一句指向、`related` | 4 |
| `src/lib/moe-inference.ts`、`src/components/viz/MoeInferenceExplorer.tsx`、`tests/unit/moe-inference.test.tsx`（新） | 路由、每个 expert 和每张卡的 token、强度、all-to-all，moe-inference 的 Explorable | 5 |
| `solutions/inference/moe_inference.py` + `test_moe_inference.py`（新） | 同一套规则加 `replicate_hot_experts`（纯 Python） | 6 |
| `src/content/topics/inference/moe-inference.mdx`、`tests/e2e/moe-inference.spec.ts`（新） | 知识点内容和 E2E | 6 |
| `src/content/topics/architectures/moe-basics.mdx`、`moe-load-balancing.mdx`（改） | 一句指向（moe-basics）、`related` | 6 |
| `src/content/topics/inference/pd-disaggregation.mdx`、`tests/e2e/pd-disaggregation.spec.ts`（改，8b 的页） | `related`、spec 的测试名和清单 | 6 |
| `README.md`（改） | 图组件、联动 key、现有的解法 | 1–6 |

## 预期的数字

**基线：** 计划作者在 `main` 的 `1e76619`（8c 合并、审核修正都做完）的副本上跑了一遍完整检查，又在上面逐个任务演练、再在另一份新副本上从头重放了一遍：Vitest 95 个文件 737 个测试、pytest 523、73 页、E2E `983 passed`、`11 skipped`、题库 321 道（概念 98、对比 59、计算 54、开放 62、手撕 48），首页「推理优化」的卡片是「11 个知识点 · 58 题」，「手撕代码」是「54 个知识点 · 53 题」。和「8c 决定」里的终态一样（计划开始写时的 `78af3a2` 加 8c 的八个任务也是这组数）。

> `main` 在 8d 开始前如果又有提交改了测试的个数，下表每一格按同样的差值平移；**增量**（最后一列）不变。开始前先跑一次完整检查，记下实际的基线。

每个任务结束时：

| 任务结束后 | Vitest（文件 / 测试） | pytest | 页面 | E2E passed / skipped | 题库 | 增量从哪来 |
|---|---|---|---|---|---|---|
| 开始前（8c 终态） | 95 / 737 | 523 | 73 | 983 / 11 | 321 | — |
| Task 1 | 96 / 753 | 523 | 73 | 983 / 11 | 321 | `weight-quantization.test.tsx` 16 个 |
| Task 2 | 96 / 753 | 534 | 74 | 1001 / 11 | 326 | `test_weight_quantization.py` 11 个；本页 1 页；`weight-quantization.spec.ts` 8 个 × 2 个项目 + samples 2 个 |
| Task 3 | 97 / 770 | 534 | 74 | 1001 / 11 | 326 | `low-bit.test.tsx` 17 个 |
| Task 4 | 97 / 770 | 546 | 75 | 1019 / 11 | 332 | `test_activation_fp8_fp4.py` 12 个；`activation-fp8-fp4.spec.ts` 8 × 2 + 2 |
| Task 5 | 98 / 786 | 546 | 75 | 1019 / 11 | 332 | `moe-inference.test.tsx` 16 个 |
| Task 6 | 98 / 786 | 557 | 76 | 1037 / 11 | 337 | `test_moe_inference.py` 11 个；`moe-inference.spec.ts` 8 × 2 + 2 |

skipped 一直是 11：新的 spec 不写只在一个项目里跑的 `test.skip`。

**站点级的数字：**
- 题库：Task 2 后 326 道（概念 99、对比 60、计算 55、开放 63、手撕 49），Task 4 后 332 道（101、61、56、64、50），Task 6 后 337 道（概念 102、对比 62、计算 57、开放 65、手撕 51）。8d 加了 16 道：weight-quantization 5（概念、对比、计算、开放、手撕各 1）、activation-fp8-fp4 6（概念 2，对比、计算、开放、手撕各 1）、moe-inference 5（概念、对比、计算、开放、手撕各 1）。
- 首页卡片：「推理优化」从「11 个知识点 · 58 题」到 Task 2 后「12 个知识点 · 63 题」、Task 4 后「13 个知识点 · 69 题」、Task 6 后「14 个知识点 · 74 题」；「手撕代码」从「54 个知识点 · 53 题」到 Task 2 后「55 个知识点 · 54 题」、Task 4 后「56 个知识点 · 55 题」、Task 6 后「57 个知识点 · 56 题」（三页都有 `## 手撕` 一节和一道手撕题）；其他模块不变。
- 模块页 `/inference/`：Task 6 后 14 张卡片，weight-quantization、moe-inference 写「5 道面试题 · 含手撕」，activation-fp8-fp4 写「6 道面试题 · 含手撕」。
- E2E 里的这些数字由 `tests/e2e/content.ts` 在测试时读 `src/content` 算出，不用手改测试；Task 2、4、6 的完整检查用 `grep` 核对一次题数。

---

## Tasks

### Task 1: weight-quantization 的图（`WeightQuantExplorer`）

**推荐模型：** standard（对称量化、GPTQ 的 Cholesky 更新和 AWQ 的网格搜索；数都按规则精确算，和 Task 2 的 Python 逐位相同）

**Files:**
- Create: `src/lib/weight-quantization.ts`、`src/components/viz/WeightQuantExplorer.tsx`、`tests/unit/weight-quantization.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `wqx__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`Explorable`（`params` 里的 `format`）、`Board`、`Heatmap`（`values` 在 [0, 1]，`tone`，格子是 `rect.viz-heat__cell`）。页面里用 `<WeightQuantExplorer client:visible />`（Task 2）。
- Produces：
  - `src/lib/weight-quantization.ts`：玩具数据 `WQ_R`（8 个输出通道）、`WQ_C`（32 个输入通道）、`WQ_T`（64 个 token）、`WQ_COL_W`（21，权重乘 4 的输入通道）、`WQ_COL_X`（6，激活乘 8 的输入通道）、`toyWeights()`、`toyActivations()`（每行一个 token，各通道另有一个共同的分量）；规则 `roundHalfEven(x)`（正好一半取偶数，和 `np.round` 一样）、`groupScales(w, bits, group)`（按行展开、每 `group` 个连续的权重一组，scale = 组里绝对值最大的 / `qmax`，`qmax = 2^(bits−1) − 1`；不整除时抛 `does not divide`）、`quantizeRtn(w, bits, group)`（返回反量化以后的权重）、`effectiveBits(bits, group)`（`bits + 16/group`）、`cholesky(a)`（下三角）、`invSpd(a)`、`hessian(x, damp = 0.01)`（`2XᵀX` 加平均对角线 1%）、`gptqQuantize(w, u, bits, group)`（`u` 是 `H⁻¹` 的上三角 Cholesky 因子，scale 按原始权重先定好）、`outputError(w, wHat, x)`（`‖X(W − Ŵ)ᵀ‖ / ‖XWᵀ‖`）、`awqSearch(w, x, bits, group, grid = 20)`（`s = mean|x|^α`，`α = k/grid`，一样小时取先搜到的）；滑块 `WQ_METHODS`（`RTN`、`GPTQ`、`AWQ`）、`WQ_GROUPS`（`{ size: 256, name: '整个张量' }`、`{ size: 32, name: '每个输出通道' }`、`{ size: 8, name: '每 8 个' }`）、`WQ_BITS`（2 到 8）、`WQ_INIT`（4 bit、每个输出通道、RTN）；`WQ_XMEAN`、`WQ_WABS_MAX`、`WqResult`、`wqRun(bits, groupIdx, methodIdx)`（`w`、`wHat`、`err`、`mse`、`out`、`bits`、`group`、`effBits`、`nScales`、`method`、`alpha`、`sBig`）、`WQ_ERR_REF`（0.25）；几何 `WQ`（`W` 360、`H` 272、`X0` 30、`CELL` 9、`GAP` 1、柱 `BAR_TOP` 16 到 `BAR_BASE` 50、`|W|` 从 `W_Y` 69、误差从 `E_Y` 165、列号 `COL_Y` 253、轴名 `AXIS_Y` 266）、`wqX(j)`、`wqHeatH`、`wqHeatW`、`wqBarH(j)`；格式 `fmtSci`（`2.28 × 10⁻³`）、`fmtPct`、`fmt2`。
  - `src/components/viz/WeightQuantExplorer.tsx`：`WeightQuantPlot({ bits, group, method })`（单元测试用，`group`、`method` 是下标）和默认导出 `WeightQuantExplorer`。`div.wqx[data-method]`；SVG 里激活的柱 `g.wqx__bars[data-hl="awq"]`（32 个 `rect.wqx__bar`，输入通道 6 再加 `wqx__bar--big`）、`|W|` 的热力图（灰色，不联动）、误差的热力图 `g.wqx__err[data-hl="round"]`（警示色）、分组的框 `g.wqx__groups[data-hl="scale"]`（`rect.wqx__group`：整个张量 1 个、每个输出通道 8 个、每 8 个 32 个；不接指针）、列号 `text.wqx__col`（0、6、21、31，6 和 21 加 `wqx__col--on`）、三行标题 `text.wqx__title`、轴名 `text.wqx__axis`；读数 `div.wqx__read`：`p.wqx__row[data-hl="bits"]`（`b[data-v="eff"]`）、`[data-hl="scale"]`（`b[data-v="nscale"]`、`b[data-v="g"]`）、`[data-hl="round"]`（`b[data-v="mse"]`）、`[data-hl="out"]`（`b[data-v="out"]`），方法那一行：RTN 不联动，GPTQ `[data-hl="gptq"]`，AWQ `[data-hl="awq"]`（`b[data-v="alpha"]`、`b[data-v="s"]`）。滑块名：「比特数」（`4 bit`）、「scale 的分组」（`WQ_GROUPS` 的 `name`）、「方法」。
  - 联动 key：`bits`、`scale`、`round`、`out`、`gptq`、`awq`。Task 2 的 `weight_quantization.py` 六个都用。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/weight-quantization.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { WeightQuantPlot } from '../../src/components/viz/WeightQuantExplorer';
import {
  awqSearch,
  cholesky,
  effectiveBits,
  fmtSci,
  gptqQuantize,
  groupScales,
  hessian,
  invSpd,
  outputError,
  quantizeRtn,
  roundHalfEven,
  toyActivations,
  toyWeights,
  WQ,
  WQ_C,
  WQ_COL_W,
  WQ_COL_X,
  WQ_R,
  WQ_XMEAN,
  wqHeatH,
  wqHeatW,
  wqRun,
  wqX,
} from '../../src/lib/weight-quantization';

const v = (html: string, key: string) => html.match(new RegExp(`data-v="${key}">([^<]*)<`))?.[1];
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const upper = (l: number[][]) => l[0].map((_, i) => l.map((row) => row[i]));

describe('weight-quantization toy data and rules', () => {
  it('the toy: 8 × 32 weights with input channel 21 four times larger, 64 tokens with input channel 6 about ten times larger', () => {
    const w = toyWeights();
    expect([w.length, w[0].length]).toEqual([WQ_R, WQ_C]);
    expect(w[0][0]).toBeCloseTo(0.5 * (2 * (0.6180339887498949 % 1) - 1), 15);
    const colMax = (j: number) => Math.max(...w.map((row) => Math.abs(row[j])));
    expect(colMax(WQ_COL_W)).toBeGreaterThan(1.5);
    for (let j = 0; j < WQ_C; j++) if (j !== WQ_COL_W) expect(colMax(j)).toBeLessThan(0.5);
    expect(toyActivations()).toHaveLength(64);
    expect(WQ_XMEAN[WQ_COL_X]).toBeCloseTo(6.021, 3);
    for (let j = 0; j < WQ_C; j++) if (j !== WQ_COL_X) expect(WQ_XMEAN[j]).toBeLessThan(0.9);
  });
  it('rounds half to even like np.round', () => {
    expect([0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 2.4, 2.6, -2.6].map(roundHalfEven)).toEqual([0, 2, 2, 0, -2, -2, 2, 3, -3]);
  });
  it('one scale per group: the largest magnitude of the group maps to qmax = 2^(b−1) − 1, and the group must divide the tensor', () => {
    const w = [
      [1, -3, 0.5, 2],
      [0.1, 0.2, -0.4, 0.3],
    ];
    expect(groupScales(w, 3, 2).scale).toEqual([
      [1, 1, 2 / 3, 2 / 3],
      [0.2 / 3, 0.2 / 3, 0.4 / 3, 0.4 / 3],
    ]);
    expect(groupScales(w, 4, 8).qmax).toBe(7);
    expect(groupScales(w, 4, 8).scale[1][3]).toBeCloseTo(3 / 7, 15);
    expect(() => groupScales(w, 4, 3)).toThrow(/does not divide/);
  });
  it('RTN: no weight moves by more than half its step, and the largest of each group lands exactly on ±qmax', () => {
    const w = toyWeights();
    for (const [bits, group] of [[2, 256], [4, 32], [3, 8]] as const) {
      const { scale, qmax } = groupScales(w, bits, group);
      const q = quantizeRtn(w, bits, group);
      const levels = q.flat().map((x, k) => Math.abs(x / scale.flat()[k]));
      for (let k = 0; k < levels.length; k++) {
        expect(Math.abs(w.flat()[k] - q.flat()[k])).toBeLessThanOrEqual(scale.flat()[k] / 2 + 1e-12);
        expect(Math.abs(levels[k] - Math.round(levels[k]))).toBeLessThan(1e-9);
      }
      for (let k = 0; k < levels.length; k += group) expect(Math.max(...levels.slice(k, k + group)), `${bits} ${group} ${k}`).toBeCloseTo(qmax, 9);
    }
  });
  it('effective bits: b + 16/g', () => {
    expect(effectiveBits(4, 128)).toBe(4.125);
    expect(effectiveBits(4, 256)).toBe(4.0625);
    expect(effectiveBits(3, 8)).toBe(5);
  });
  it('Cholesky and the inverse of a symmetric positive definite matrix', () => {
    const a = [
      [4, 2, 0.4],
      [2, 3, 0.5],
      [0.4, 0.5, 2],
    ];
    const l = cholesky(a);
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) expect(l[i].reduce((s, x, k) => s + x * l[j][k], 0)).toBeCloseTo(a[i][j], 12);
    const ai = invSpd(a);
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) expect(ai[i].reduce((s, x, k) => s + x * a[k][j], 0)).toBeCloseTo(i === j ? 1 : 0, 12);
  });
  it('GPTQ with a diagonal H propagates nothing and gives RTN; with the toy activations it lowers the output error', () => {
    const w = toyWeights();
    const diag = Array.from({ length: WQ_C }, (_, i) => Array.from({ length: WQ_C }, (_, j) => (i === j ? 1 + i / 10 : 0)));
    expect(gptqQuantize(w, upper(cholesky(invSpd(diag))), 4, 32)).toEqual(quantizeRtn(w, 4, 32));
    const x = toyActivations();
    const u = upper(cholesky(invSpd(hessian(x))));
    expect(outputError(w, gptqQuantize(w, u, 4, 32), x)).toBeLessThan(outputError(w, quantizeRtn(w, 4, 32), x));
  });
  it('AWQ with only α = 0 in the grid is RTN', () => {
    const w = toyWeights();
    const x = toyActivations();
    const a = awqSearch(w, x, 4, 32, 1);
    expect(a.alpha).toBe(0);
    expect(a.wHat).toEqual(quantizeRtn(w, 4, 32));
  });
  it('the readouts are the same as solutions/inference/test_weight_quantization.py', () => {
    const rtn = wqRun(4, 1, 0);
    expect(rtn.mse).toBeCloseTo(2.2849e-3, 7);
    expect(rtn.out).toBeCloseTo(0.1168, 4);
    const gptq = wqRun(4, 1, 1);
    expect(gptq.mse).toBeCloseTo(6.8421e-3, 7);
    expect(gptq.out).toBeCloseTo(0.0396, 4);
    const awq = wqRun(4, 1, 2);
    expect([awq.alpha, Number(awq.sBig!.toFixed(3))]).toEqual([0.45, 2.243]);
    expect(awq.mse).toBeCloseTo(3.0708e-3, 7);
    expect(awq.out).toBeCloseTo(0.0658, 4);
    expect(wqRun(3, 0, 0).out).toBeCloseTo(0.6888, 4);
    expect(wqRun(3, 2, 1).out).toBeCloseTo(0.0485, 4);
  });
  it('more bits never raise the output error, for every method and grouping', () => {
    for (let m = 0; m < 3; m++) {
      for (let g = 0; g < 3; g++) {
        for (let b = 2; b < 8; b++) expect(wqRun(b + 1, g, m).out, `${b} ${g} ${m}`).toBeLessThan(wqRun(b, g, m).out);
      }
    }
  });
  it('scientific readouts', () => {
    expect(fmtSci(2.2849e-3)).toBe('2.28 × 10⁻³');
    expect(fmtSci(0.088718)).toBe('8.87 × 10⁻²');
    expect(fmtSci(9.996e-3)).toBe('1.00 × 10⁻²');
  });
  it('the geometry fits: the heatmaps inside the board, the column labels under the error heatmap', () => {
    expect(wqX(0)).toBe(WQ.X0);
    expect(WQ.X0 + wqHeatW).toBeLessThan(WQ.W - 6);
    expect(WQ.W_Y + wqHeatH).toBeLessThan(WQ.E_TITLE_Y - 8);
    expect(WQ.E_Y + wqHeatH).toBeLessThan(WQ.COL_Y - 8);
    expect(WQ.AXIS_Y).toBeLessThan(WQ.H);
  });
});

describe('WeightQuantPlot', () => {
  it('the default (4 bit, one scale per output channel, RTN): 4.50 bits, 8 scales, 2.28 × 10⁻³ and 11.7%', () => {
    const html = renderToStaticMarkup(<WeightQuantPlot bits={4} group={1} method={0} />);
    expect([v(html, 'eff'), v(html, 'nscale'), v(html, 'g'), v(html, 'mse'), v(html, 'out')]).toEqual(['4.50', '8', '32', '2.28 × 10⁻³', '11.7%']);
    expect(count(html, /class="viz-heat__cell"/g)).toBe(2 * WQ_R * WQ_C);
    expect(count(html, /class="wqx__bar( wqx__bar--big)?"/g)).toBe(WQ_C);
    expect(count(html, /class="wqx__bar wqx__bar--big"/g)).toBe(1);
    expect(count(html, /class="wqx__group"/g)).toBe(8);
    expect(html).toContain('RTN：每个权重直接四舍五入');
    expect(html).not.toContain('data-hl="gptq"');
    expect(html).not.toContain('<!-- -->');
  });
  it('one element per key in the figure, one readout row per key', () => {
    const html = renderToStaticMarkup(<WeightQuantPlot bits={4} group={1} method={2} />);
    for (const key of ['round', 'scale', 'awq']) expect(count(html, new RegExp(`data-hl="${key}"`, 'g')), key).toBe(2);
    for (const key of ['bits', 'out']) expect(count(html, new RegExp(`data-hl="${key}"`, 'g')), key).toBe(1);
    expect([v(html, 'alpha'), v(html, 's'), v(html, 'mse'), v(html, 'out')]).toEqual(['0.45', '2.24', '3.07 × 10⁻³', '6.6%']);
  });
  it('GPTQ: its own readout row; the weight error goes up and the output error down', () => {
    const html = renderToStaticMarkup(<WeightQuantPlot bits={4} group={1} method={1} />);
    expect(count(html, /data-hl="gptq"/g)).toBe(1);
    expect([v(html, 'mse'), v(html, 'out')]).toEqual(['6.84 × 10⁻³', '4.0%']);
  });
  it('the grouping draws one box for the whole tensor, eight for one per output channel, 32 for groups of 8', () => {
    for (const [group, n, eff, nscale] of [[0, 1, '4.06', '1'], [1, 8, '4.50', '8'], [2, 32, '6.00', '32']] as const) {
      const html = renderToStaticMarkup(<WeightQuantPlot bits={4} group={group} method={0} />);
      expect(count(html, /class="wqx__group"/g), String(group)).toBe(n);
      expect([v(html, 'eff'), v(html, 'nscale')]).toEqual([eff, nscale]);
    }
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/weight-quantization.test.tsx`
Expected：`Test Files  1 failed (1)`，`Error: Cannot find module '../../src/components/viz/WeightQuantExplorer'`（或 `../../src/lib/weight-quantization`）。

- [ ] **Step 3: 数据、规则和几何**

新建 `src/lib/weight-quantization.ts`：

```ts
/**
 * weight-quantization「图示」：8 个输出通道 × 32 个输入通道的玩具权重，输入通道 21 的那一列放大 4 倍（离群的一列）；
 * 64 个 token 的玩具激活，输入通道 6 放大 8 倍（激活大的通道），通道之间有一个共同的分量（相关）。
 * 对称量化：每 group 个权重（按行展开、沿输入维度连续）共用一个 scale = 组里绝对值的最大值 / qmax，qmax = 2^(b−1) − 1，
 * 四舍五入（正好一半时取偶数，和 NumPy 的 np.round 一样）再截断到 [−qmax, qmax]。
 * GPTQ（2210.17323 算法 1，不做 lazy batch）：H = 2XᵀX 加平均对角线 1% 的阻尼，取 H⁻¹ 的上三角 Cholesky 因子 U，
 * 按列的顺序逐列量化，这一列的误差除以 U[j][j]、按 U 的第 j 行补偿到后面的列；scale 按原始权重先定好。
 * AWQ（2306.00978）：输入通道 j 放大 s_j = mean|x_j|^α，量化 w·s 再除以 s，α 取 0, 0.05, …, 0.95 里输出误差最小的（论文还搜截断，这里不做）。
 * 和 solutions/inference/weight_quantization.py 是同一套规则。示意：数据按公式生成，不是真实模型的权重和激活。
 */

export const WQ_R = 8;
export const WQ_C = 32;
export const WQ_T = 64;
/** 权重放大 4 倍的输入通道、激活放大 8 倍的输入通道 */
export const WQ_COL_W = 21;
export const WQ_COL_X = 6;

const PHI = 0.6180339887498949;
const PLASTIC = 0.7548776662466927;
const SQRT2M1 = 0.4142135623730951;
const frac = (x: number): number => x - Math.floor(x);

/** 玩具权重：(−0.5, 0.5) 里按黄金分割取的数，输入通道 21 乘 4 */
export function toyWeights(): number[][] {
  return Array.from({ length: WQ_R }, (_, i) =>
    Array.from({ length: WQ_C }, (_, j) => 0.5 * (2 * frac((i * WQ_C + j + 1) * PHI) - 1) * (j === WQ_COL_W ? 4 : 1)),
  );
}

/** 玩具激活（每行一个 token）：各自的分量 u 加上所有通道共有的 1.5·v·m，输入通道 6 乘 8 */
export function toyActivations(): number[][] {
  return Array.from({ length: WQ_T }, (_, t) =>
    Array.from({ length: WQ_C }, (_, j) => {
      const u = 2 * frac((t * WQ_C + j + 1) * PLASTIC) - 1;
      const v = 2 * frac((t + 1) * PHI) - 1;
      const m = 2 * frac((j + 1) * SQRT2M1) - 1;
      return (u + 1.5 * v * m) * (j === WQ_COL_X ? 8 : 1);
    }),
  );
}

/** 四舍五入，正好一半时取偶数（np.round 的规则） */
export function roundHalfEven(x: number): number {
  const f = Math.floor(x);
  const d = x - f;
  if (d > 0.5) return f + 1;
  if (d < 0.5) return f;
  return f % 2 === 0 ? f : f + 1;
}

/** 每个权重所在组的 scale（和 w 同形状）：按行展开、每 group 个连续的权重一组；group 必须整除 w 的元素个数 */
export function groupScales(w: number[][], bits: number, group: number): { scale: number[][]; qmax: number } {
  const qmax = 2 ** (bits - 1) - 1;
  const flat = w.flat();
  if (flat.length % group !== 0) throw new Error(`groupScales: group ${group} does not divide ${flat.length}`);
  const g = Array.from({ length: flat.length / group }, (_, k) => Math.max(...flat.slice(k * group, (k + 1) * group).map(Math.abs)) / qmax);
  const cols = w[0].length;
  return { scale: w.map((row, i) => row.map((_, j) => g[Math.floor((i * cols + j) / group)])), qmax };
}

const quant1 = (v: number, s: number, qmax: number): number => Math.min(qmax, Math.max(-qmax, roundHalfEven(v / s))) * s;

/** RTN：每个权重除以组的 scale 四舍五入、截断，再乘回 scale（返回反量化以后的权重） */
export function quantizeRtn(w: number[][], bits: number, group: number): number[][] {
  const { scale, qmax } = groupScales(w, bits, group);
  return w.map((row, i) => row.map((v, j) => quant1(v, scale[i][j], qmax)));
}

/** 每个权重平均占的比特数：b 位整数加上 group 个权重分摊一个 16 位的 scale */
export const effectiveBits = (bits: number, group: number): number => bits + 16 / group;

/** 下三角 Cholesky 因子 L，L Lᵀ = A（A 对称正定） */
export function cholesky(a: number[][]): number[][] {
  const n = a.length;
  const l = Array.from({ length: n }, () => Array.from({ length: n }, () => 0));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let s = a[i][j];
      for (let k = 0; k < j; k++) s -= l[i][k] * l[j][k];
      l[i][j] = i === j ? Math.sqrt(s) : s / l[j][j];
    }
  }
  return l;
}

/** 对称正定矩阵的逆：A⁻¹ = L⁻ᵀ L⁻¹ */
export function invSpd(a: number[][]): number[][] {
  const n = a.length;
  const l = cholesky(a);
  const li = Array.from({ length: n }, () => Array.from({ length: n }, () => 0));
  for (let c = 0; c < n; c++) {
    for (let i = c; i < n; i++) {
      let s = i === c ? 1 : 0;
      for (let k = c; k < i; k++) s -= l[i][k] * li[k][c];
      li[i][c] = s / l[i][i];
    }
  }
  return Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => {
      let s = 0;
      for (let k = Math.max(i, j); k < n; k++) s += li[k][i] * li[k][j];
      return s;
    }),
  );
}

/** H = 2XᵀX（X 每行一个 token），加平均对角线 damp 倍的阻尼 */
export function hessian(x: number[][], damp = 0.01): number[][] {
  const n = x[0].length;
  const h = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => 2 * x.reduce((s, row) => s + row[i] * row[j], 0)));
  const d = (damp * h.reduce((s, row, i) => s + row[i], 0)) / n;
  return h.map((row, i) => row.map((v, j) => (i === j ? v + d : v)));
}

/** GPTQ：U 是 (H + 阻尼)⁻¹ 的上三角 Cholesky 因子；按列的顺序逐列量化，误差按 U 的第 j 行补偿到后面的列 */
export function gptqQuantize(w: number[][], u: number[][], bits: number, group: number): number[][] {
  const { scale, qmax } = groupScales(w, bits, group);
  const cur = w.map((row) => row.slice());
  const out = w.map((row) => row.map(() => 0));
  const n = w[0].length;
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < w.length; i++) {
      out[i][j] = quant1(cur[i][j], scale[i][j], qmax);
      const err = (cur[i][j] - out[i][j]) / u[j][j];
      for (let k = j + 1; k < n; k++) cur[i][k] -= err * u[j][k];
    }
  }
  return out;
}

/** 输出的相对误差 ‖X(W − Ŵ)ᵀ‖ / ‖XWᵀ‖（Frobenius 范数，同一批激活） */
export function outputError(w: number[][], wHat: number[][], x: number[][]): number {
  let num = 0;
  let den = 0;
  for (const row of x) {
    for (let i = 0; i < w.length; i++) {
      let y = 0;
      let dy = 0;
      for (let j = 0; j < row.length; j++) {
        y += row[j] * w[i][j];
        dy += row[j] * (w[i][j] - wHat[i][j]);
      }
      num += dy * dy;
      den += y * y;
    }
  }
  return Math.sqrt(num / den);
}

/** AWQ 的搜索：α = 0, 1/grid, …，s_j = mean|x_j|^α，量化 w·s 再除以 s，取输出误差最小的 α（一样小时取先搜到的） */
export function awqSearch(w: number[][], x: number[][], bits: number, group: number, grid = 20): { alpha: number; s: number[]; wHat: number[][] } {
  const mean = w[0].map((_, j) => x.reduce((acc, row) => acc + Math.abs(row[j]), 0) / x.length);
  let best: { err: number; alpha: number; s: number[]; wHat: number[][] } | null = null;
  for (let k = 0; k < grid; k++) {
    const alpha = k / grid;
    const s = mean.map((m) => m ** alpha);
    const q = quantizeRtn(
      w.map((row) => row.map((v, j) => v * s[j])),
      bits,
      group,
    );
    const wHat = q.map((row) => row.map((v, j) => v / s[j]));
    const err = outputError(w, wHat, x);
    if (best === null || err < best.err) best = { err, alpha, s, wHat };
  }
  return { alpha: best!.alpha, s: best!.s, wHat: best!.wHat };
}

export const WQ_METHODS = ['RTN', 'GPTQ', 'AWQ'] as const;
export type WqMethod = (typeof WQ_METHODS)[number];
/** 分组：整个张量一个 scale、每个输出通道（一行 32 个）一个、每 8 个一组 */
export const WQ_GROUPS = [
  { size: WQ_R * WQ_C, name: '整个张量' },
  { size: WQ_C, name: '每个输出通道' },
  { size: 8, name: '每 8 个' },
] as const;
export const WQ_BITS = { min: 2, max: 8, initial: 4 } as const;
/** 初始值（滑块的位置）：4 bit、每个输出通道一个 scale、RTN */
export const WQ_INIT = { bits: 4, group: 1, method: 0 } as const;

const W0 = toyWeights();
const X0 = toyActivations();
const U0 = (() => {
  const l = cholesky(invSpd(hessian(X0)));
  return l[0].map((_, i) => l.map((row) => row[i]));
})();
/** 每个输入通道的激活平均大小 mean|x_j| */
export const WQ_XMEAN = W0[0].map((_, j) => X0.reduce((acc, row) => acc + Math.abs(row[j]), 0) / X0.length);
export const WQ_WABS_MAX = Math.max(...W0.flat().map(Math.abs));

export interface WqResult {
  w: number[][];
  wHat: number[][];
  /** |W − Ŵ| */
  err: number[][];
  mse: number;
  out: number;
  bits: number;
  group: number;
  effBits: number;
  /** scale 的个数 */
  nScales: number;
  method: WqMethod;
  /** AWQ 搜到的 α 和激活大的那个通道的放大倍数（别的方法是 null） */
  alpha: number | null;
  sBig: number | null;
}

/** 按滑块的设置算一次：bits 2–8，group 是 WQ_GROUPS 的下标，method 是 WQ_METHODS 的下标 */
export function wqRun(bits: number, groupIdx: number, methodIdx: number): WqResult {
  const group = WQ_GROUPS[groupIdx].size;
  const method = WQ_METHODS[methodIdx];
  let wHat: number[][];
  let alpha: number | null = null;
  let sBig: number | null = null;
  if (method === 'RTN') wHat = quantizeRtn(W0, bits, group);
  else if (method === 'GPTQ') wHat = gptqQuantize(W0, U0, bits, group);
  else {
    const a = awqSearch(W0, X0, bits, group);
    wHat = a.wHat;
    alpha = a.alpha;
    sBig = a.s[WQ_COL_X];
  }
  const err = W0.map((row, i) => row.map((v, j) => Math.abs(v - wHat[i][j])));
  const mse = err.flat().reduce((s, e) => s + e * e, 0) / (WQ_R * WQ_C);
  return { w: W0, wHat, err, mse, out: outputError(W0, wHat, X0), bits, group, effBits: effectiveBits(bits, group), nScales: (WQ_R * WQ_C) / group, method, alpha, sBig };
}

/** 误差画成颜色时的上限：|W − Ŵ| 到 WQ_ERR_REF 就是最深 */
export const WQ_ERR_REF = 0.25;

/** 几何（viewBox 360 × 272）：上面一排是每个输入通道的激活大小，中间是 |W|，下面是 |W − Ŵ|，每格 9、间隔 1 */
export const WQ = {
  W: 360,
  H: 272,
  X0: 30,
  CELL: 9,
  GAP: 1,
  BAR_TITLE_Y: 10,
  BAR_TOP: 16,
  BAR_BASE: 50,
  W_TITLE_Y: 64,
  W_Y: 69,
  E_TITLE_Y: 160,
  E_Y: 165,
  COL_Y: 253,
  AXIS_Y: 266,
} as const;
export const wqX = (j: number): number => WQ.X0 + j * (WQ.CELL + WQ.GAP);
export const wqHeatH = WQ_R * (WQ.CELL + WQ.GAP) - WQ.GAP;
export const wqHeatW = WQ_C * (WQ.CELL + WQ.GAP) - WQ.GAP;
/** 第 j 根激活柱的高度（按最大的那根归一） */
export const wqBarH = (j: number): number => ((WQ.BAR_BASE - WQ.BAR_TOP) * WQ_XMEAN[j]) / Math.max(...WQ_XMEAN);

/** 科学计数法的读数：2.28 × 10⁻³ */
export function fmtSci(x: number): string {
  if (x === 0) return '0';
  let e = Math.floor(Math.log10(x));
  if (Number((x / 10 ** e).toFixed(2)) >= 10) e += 1;
  const m = x / 10 ** e;
  const sup = String(e).replace('-', '⁻').replace(/\d/g, (d) => '⁰¹²³⁴⁵⁶⁷⁸⁹'[Number(d)]);
  return `${m.toFixed(2)} × 10${sup}`;
}
export const fmtPct = (x: number): string => `${(x * 100).toFixed(1)}%`;
export const fmt2 = (x: number): string => x.toFixed(2);
```

玩具数据（Design decision 4）：权重是 (−0.5, 0.5) 里按黄金分割取的数，输入通道 21 那一列乘 4，8 行里有 6 行的 scale 由它决定；激活是各通道自己的分量加一个所有通道共有的 $1.5 v m$（通道之间相关，GPTQ 才有可补偿的方向），输入通道 6 乘 8，平均大小 6.02，别的通道平均 0.62。三种方法都是对称量化、不截断（AWQ 论文另外为权重搜截断的范围，图里没有，图注和页面写明）。输出误差在校准用的同一批激活上算。`np.round` 是正好一半取偶数，`roundHalfEven` 照它写，否则两边在 `.5` 上会差一格。

- [ ] **Step 4: 组件**

新建 `src/components/viz/WeightQuantExplorer.tsx`：

```tsx
import {
  fmt2,
  fmtPct,
  fmtSci,
  WQ,
  WQ_BITS,
  WQ_C,
  WQ_COL_W,
  WQ_COL_X,
  WQ_ERR_REF,
  WQ_GROUPS,
  WQ_INIT,
  WQ_METHODS,
  WQ_R,
  WQ_WABS_MAX,
  wqBarH,
  wqHeatH,
  wqHeatW,
  wqRun,
  wqX,
} from '../../lib/weight-quantization';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';
import { Heatmap } from './primitives/Heatmap';

interface Props {
  bits: number;
  /** WQ_GROUPS 的下标：整个张量、每个输出通道、每 8 个 */
  group: number;
  /** WQ_METHODS 的下标：RTN、GPTQ、AWQ */
  method: number;
}

const STEP = WQ.CELL + WQ.GAP;
const COLS = Array.from({ length: WQ_C }, (_, j) => j);
const GROUP_TEXT = ['整个张量一个 scale', '每个输出通道一个 scale', '每 8 个权重一个 scale'] as const;

/** 共用一个 scale 的范围：整个张量一个框，每个输出通道每行一个，每 8 个一组每行四个 */
function groupBoxes(groupIdx: number): { x: number; y: number; w: number; h: number }[] {
  const size = WQ_GROUPS[groupIdx].size;
  if (size === WQ_R * WQ_C) return [{ x: wqX(0), y: WQ.E_Y, w: wqHeatW, h: wqHeatH }];
  const per = WQ_C / size;
  return Array.from({ length: WQ_R * per }, (_, k) => {
    const i = Math.floor(k / per);
    const j = (k % per) * size;
    return { x: wqX(j), y: WQ.E_Y + i * STEP, w: size * STEP - WQ.GAP, h: WQ.CELL };
  });
}

/**
 * 上面一排柱是每个输入通道的激活平均大小（输入通道 6 用主色），中间是权重的绝对值（灰色，按最大的归一），
 * 下面是量化误差 |W − Ŵ|（警示色，WQ_ERR_REF 以上最深），框是共用一个 scale 的范围。
 * 联动 key：awq（激活的柱、AWQ 那一行读数）、round（误差热力图、均方误差那一行）、scale（分组的框、scale 个数那一行）、
 * bits（有效比特数那一行）、out（输出误差那一行）、gptq（GPTQ 那一行读数）。分组的框不接指针（画在误差格子上面，会挡住 round），靠读数那一行点亮。
 */
export function WeightQuantPlot({ bits, group, method }: Props) {
  const r = wqRun(bits, group, method);
  const g = WQ_GROUPS[group].size;
  const absW = r.w.map((row) => row.map((v) => Math.abs(v) / WQ_WABS_MAX));
  const errV = r.err.map((row) => row.map((e) => Math.min(1, e / WQ_ERR_REF)));
  return (
    <div className="wqx" data-method={r.method}>
      <Board
        width={WQ.W}
        height={WQ.H}
        label={`${bits} bit、${GROUP_TEXT[group]}、${r.method}：权重的均方误差 ${fmtSci(r.mse)}，输出的相对误差 ${fmtPct(r.out)}，有效比特数 ${fmt2(r.effBits)}`}
      >
        <text className="wqx__title" x={WQ.X0} y={WQ.BAR_TITLE_Y}>
          每个输入通道的激活平均大小
        </text>
        <g className="wqx__bars" data-hl="awq">
          {COLS.map((j) => (
            <rect key={j} className={j === WQ_COL_X ? 'wqx__bar wqx__bar--big' : 'wqx__bar'} x={wqX(j)} y={WQ.BAR_BASE - wqBarH(j)} width={WQ.CELL} height={wqBarH(j)} />
          ))}
        </g>
        <line className="wqx__base" x1={wqX(0)} y1={WQ.BAR_BASE} x2={wqX(0) + wqHeatW} y2={WQ.BAR_BASE} />
        <text className="wqx__title" x={WQ.X0} y={WQ.W_TITLE_Y}>
          权重的绝对值：8 个输出通道 × 32 个输入通道
        </text>
        <Heatmap values={absW} x={WQ.X0} y={WQ.W_Y} cell={WQ.CELL} gap={WQ.GAP} tone="muted" />
        <text className="wqx__title" x={WQ.X0} y={WQ.E_TITLE_Y}>
          {`量化误差 |W − Ŵ|，${WQ_ERR_REF} 以上最深`}
        </text>
        <g className="wqx__err" data-hl="round">
          <Heatmap values={errV} x={WQ.X0} y={WQ.E_Y} cell={WQ.CELL} gap={WQ.GAP} tone="warn" />
        </g>
        <g className="wqx__groups" data-hl="scale">
          {groupBoxes(group).map((b, k) => (
            <rect key={k} className="wqx__group" x={b.x - 0.5} y={b.y - 0.5} width={b.w + 1} height={b.h + 1} />
          ))}
        </g>
        {[0, WQ_COL_X, WQ_COL_W, WQ_C - 1].map((j) => (
          <text key={j} className={j === WQ_COL_X || j === WQ_COL_W ? 'wqx__col wqx__col--on' : 'wqx__col'} x={wqX(j) + WQ.CELL / 2} y={WQ.COL_Y} textAnchor="middle">
            {String(j)}
          </text>
        ))}
        <text className="wqx__axis" x={WQ.X0 + wqHeatW / 2} y={WQ.AXIS_Y} textAnchor="middle">
          输入通道
        </text>
      </Board>
      <div className="wqx__read mono">
        <p className="wqx__row" data-hl="bits">
          {`${bits} bit，${GROUP_TEXT[group]}：有效比特数 ${bits} + 16/${g} = `}
          <b data-v="eff">{fmt2(r.effBits)}</b>
        </p>
        <p className="wqx__row" data-hl="scale">
          {'scale 一共 '}
          <b data-v="nscale">{String(r.nScales)}</b>
          {' 个，每个管 '}
          <b data-v="g">{String(g)}</b>
          {' 个权重'}
        </p>
        <p className="wqx__row" data-hl="round">
          {'权重的均方误差 '}
          <b data-v="mse">{fmtSci(r.mse)}</b>
        </p>
        <p className="wqx__row" data-hl="out">
          {'输出的相对误差 '}
          <b data-v="out">{fmtPct(r.out)}</b>
        </p>
        {r.method === 'RTN' && <p className="wqx__row">RTN：每个权重直接四舍五入</p>}
        {r.method === 'GPTQ' && (
          <p className="wqx__row" data-hl="gptq">
            GPTQ：逐列量化，误差按 H⁻¹ 补到后面的列
          </p>
        )}
        {r.method === 'AWQ' && (
          <p className="wqx__row" data-hl="awq">
            {'AWQ：搜到 α = '}
            <b data-v="alpha">{fmt2(r.alpha!)}</b>
            {'，输入通道 6 放大 '}
            <b data-v="s">{fmt2(r.sBig!)}</b>
            {' 倍'}
          </p>
        )}
      </div>
    </div>
  );
}

/** weight-quantization 页「图示」：拖动比特数、scale 的分组和方法，看量化误差落在哪、权重误差和输出误差各是多少 */
export default function WeightQuantExplorer() {
  return (
    <Explorable
      label="权重量化：拖动比特数、scale 的分组（整个张量、每个输出通道、每 8 个）和方法（RTN、GPTQ、AWQ），看量化误差的热力图、权重的均方误差、输出的相对误差和有效比特数"
      params={[
        { key: 'bits', label: '比特数', min: WQ_BITS.min, max: WQ_BITS.max, initial: WQ_INIT.bits, format: (v) => `${v} bit` },
        { key: 'group', label: 'scale 的分组', min: 0, max: WQ_GROUPS.length - 1, initial: WQ_INIT.group, format: (v) => WQ_GROUPS[v].name },
        { key: 'method', label: '方法', min: 0, max: WQ_METHODS.length - 1, initial: WQ_INIT.method, format: (v) => WQ_METHODS[v] },
      ]}
    >
      {({ bits, group, method }) => (
        <>
          <WeightQuantPlot bits={bits} group={group} method={method} />
          <p className="wqx__note">
            {`上面一排是 64 个玩具 token 在每个输入通道上的激活平均大小，输入通道 6 大约是别的通道的 10 倍（主色）；中间是权重的绝对值，输入通道 21 那一列放大了 4 倍；下面是量化误差，${WQ_ERR_REF} 以上画成最深，框是共用一个 scale 的范围。三种方法都是对称量化，scale 取组里绝对值最大的那个除以 2^(b−1) − 1。GPTQ 用这批激活算 H = 2XᵀX、按列补偿误差；AWQ 给每个输入通道乘 mean|x|^α，α 在 0 到 0.95 里按 0.05 搜，取输出误差最小的。输出误差也在这批激活上算，GPTQ 和 AWQ 校准用的就是它，所以图只说明两种方法各改了什么，不代表真实模型上谁更好。示意：权重和激活按公式生成，误差按规则精确算出。`}
          </p>
        </>
      )}
    </Explorable>
  );
}
```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/weight-quantization.test.tsx`
Expected：`Tests  16 passed (16)`。

- [ ] **Step 6: 样式**

先确认前缀没人用过。Run: `grep -c 'wqx' src/styles/viz.css`，Expected：`0`。

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- WeightQuantExplorer（weight-quantization 的「图示」：比特数、scale 的分组和方法，量化误差落在哪、权重误差和输出误差） ---------- */
.wqx .viz-svg { max-width: 620px; margin-inline: auto; }
.viz-svg .wqx__title, .viz-svg .wqx__col, .viz-svg .wqx__axis { font-size: 8.5px; fill: var(--text-2); }
.viz-svg .wqx__col--on { fill: var(--accent); font-weight: 700; }
/* 激活的柱：灰色，激活大的输入通道 6 用主色 */
.wqx__bar { fill: var(--viz-muted); }
.wqx__bar--big { fill: var(--accent); }
.wqx__base { stroke: var(--border); stroke-width: 1; }
/* 误差格子点亮时描边细一点，免得盖住颜色 */
.viz-svg .wqx__err[data-hl-on] .viz-heat__cell { stroke-width: 1px; }
/* 共用一个 scale 的框：画在误差格子上面，不接指针（否则挡住误差热力图），靠读数那一行点亮 */
.wqx__groups, .wqx__group { pointer-events: none; }
.wqx__group { fill: none; stroke: var(--text); stroke-width: 0.8; }
.wqx__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.wqx__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.wqx__read b { color: var(--accent); }
.wqx__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
.wqx__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
/* 三个滑块的名字一栏固定 6.5em（最长的「scale 的分组」约 5.6em），值一栏 7em（最长的「每个输出通道」6em），三条滑条的左端对齐 */
.viz-explorable:has(.wqx) .viz-slider { grid-template-columns: 6.5em minmax(0, 1fr) 7em; }
@media (max-width: 600px) {
  .viz-explorable:has(.wqx) .viz-slider { grid-template-columns: minmax(0, 1fr) auto; }
}
```

激活的柱用 `--viz-muted`，激活大的输入通道 6 用 `--accent`；`|W|` 用灰色、误差用 `Heatmap` 的 `warn`，分组的框用 `--text` 的细线。分组的框画在误差格子上面，`pointer-events: none`，否则会挡住误差格子的联动；框只从读数那一行点亮（Task 2 的 E2E 查）。误差格子点亮时描边改成 1px，免得 2.5px 的高亮描边盖住颜色。读数是 HTML，`[data-hl-on]` 的背景照 `smp__` 一节。本计划不加新的文字和背景组合，`tests/unit/contrast.test.ts` 不用改。三个滑块的名字一栏固定 6.5em、值一栏 7em（最长的「每个输出通道」），电脑上排在同一栏的滑条左端对齐；手机上换回两列。SVG 里的文字在 Task 2 的 E2E 里用 `getComputedTextLength()` 量（D43）。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/weight-quantization.test.tsx`，看到失败后恢复（先 `cp src/lib/weight-quantization.ts .superpowers/sdd/8d-logs/weight-quantization.ts.bak`，看完 `cp` 回来，再 `cmp` 确认一样）：
1. qmax 按无符号算：`const qmax = 2 ** (bits - 1) - 1;` 改成 `const qmax = 2 ** bits - 1;`：`5 failed`。
2. 正好一半总是进位：`return f % 2 === 0 ? f : f + 1;` 改成 `return f + 1;`：`1 failed`。
3. scale 用组里绝对值的平均：`Math.max(...flat.slice(k * group, (k + 1) * group).map(Math.abs)) / qmax` 改成 `flat.slice(k * group, (k + 1) * group).reduce((a, v) => a + Math.abs(v), 0) / group / qmax`：`7 failed`。
4. 有效比特数乘错：`bits + 16 / group` 改成 `bits + 16 * group`：`3 failed`。
5. GPTQ 的误差不除以 $U_{jj}$：`const err = (cur[i][j] - out[i][j]) / u[j][j];` 改成 `const err = cur[i][j] - out[i][j];`：`2 failed`。
6. 用 $U$ 的列补偿：`cur[i][k] -= err * u[j][k];` 改成 `cur[i][k] -= err * u[k][j];`：`3 failed`。
7. 用下三角因子：`return l[0].map((_, i) => l.map((row) => row[i]));` 改成 `return l;`：`2 failed`。
8. AWQ 的指数写反：`const s = mean.map((m) => m ** alpha);` 改成 `const s = mean.map((m) => m ** (1 - alpha));`：`3 failed`。
9. AWQ 按权重误差搜：`const err = outputError(w, wHat, x);` 改成 `const err = w.flat().reduce((a, v, i) => a + (v - wHat.flat()[i]) ** 2, 0);`：`3 failed`。
10. AWQ 忘了除回 $s$：`const wHat = q.map((row) => row.map((v, j) => v / s[j]));` 改成 `const wHat = q;`：`2 failed`。
11. 输出误差不除以原输出：`return Math.sqrt(num / den);` 改成 `return Math.sqrt(num);`：`4 failed`。

第 1、3、4、5、6、7、9、10、11 条在 Task 2 的 Python 一侧有对应的错误，那边的测试也抓得住（两边用同样的玩具数据和同样的读数）。

- [ ] **Step 8: README**

`README.md`，图组件清单，在 `MlpBackpropStepper` 那一条前面（8c 加的 `DraftHeadsPanel` 那一条后面）：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `WeightQuantExplorer`（weight-quantization，`client:visible`）：Explorable，8 × 32 的玩具权重（输入通道 21 那一列放大 4 倍）和 64 个 token 的玩具激活（输入通道 6 放大 8 倍，各通道另有一个共同的分量，彼此相关）；滑块是比特数（2 到 8）、scale 的分组（整个张量一个、每个输出通道一个、每 8 个权重一个）和方法（RTN、GPTQ、AWQ）。三种方法都是对称量化，scale 取组里绝对值最大的除以 2^(b−1) − 1，四舍五入时正好一半取偶数；GPTQ 用这批激活的 H = 2XᵀX 加平均对角线 1% 的阻尼，所有行按同一个列的顺序逐列量化，误差按 H⁻¹ 的上三角 Cholesky 因子补到后面的列；AWQ 给输入通道 j 乘 mean|x_j|^α，量化以后再除回去，α 在 0 到 0.95 里按 0.05 搜输出误差最小的。上面一排柱是每个输入通道的激活平均大小（输入通道 6 用主色），中间是 |W|（灰色），下面是 |W − Ŵ|（警示色，0.25 以上最深），黑框是共用一个 scale 的范围（不接指针）。默认（4 bit、每个输出通道一个 scale、RTN）有效比特数 4.50、8 个 scale、权重的均方误差 2.28 × 10⁻³、输出的相对误差 11.7%；换成 GPTQ 均方误差升到 6.84 × 10⁻³、输出误差降到 4.0%；换成 AWQ 搜到 α = 0.45、输入通道 6 放大 2.24 倍，输出误差 6.6%。输出误差也在校准用的这批激活上算，图只说明两种方法各改了什么。联动 key：`bits`（有效比特数那一行）、`scale`（分组的框和 scale 个数那一行）、`round`（误差热力图和均方误差那一行）、`out`（输出误差那一行）、`gptq`（GPTQ 那一行）、`awq`（激活的柱和 AWQ 那一行）。数据和几何在 `src/lib/weight-quantization.ts`，和 `solutions/inference/weight_quantization.py` 是同一套规则；读数是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `wqx__` 一节。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  96 passed (96)`、`Tests  753 passed (753)`；pytest `523 passed`；`73 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`983 passed`、`11 skipped`（这个任务只加单元测试）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/weight-quantization.ts src/components/viz/WeightQuantExplorer.tsx tests/unit/weight-quantization.test.tsx src/styles/viz.css README.md
git commit -m "feat: WeightQuantExplorer for weight-quantization (an eight-by-thirty-two toy weight with one large input column and sixty-four toy tokens with one large activation channel; symmetric round-to-nearest with one scale for the tensor, per output channel or per eight weights, GPTQ column by column with the inverse-Hessian Cholesky update, and AWQ with the activation-aware scale searched on a grid: activation bars, weight and error heatmaps, the group boxes, effective bits, weight MSE and relative output error)"
```

---

### Task 2: weight-quantization 知识点（RTN、GPTQ 和 AWQ 的 NumPy 解法 + 页面 + E2E），inference 模块的第十二页；登记 `RTN`、`GPTQ`、`AWQ`；从 prefill-decode 指过来

**推荐模型：** standard（内容照抄；已有的页只加半句）

**Files:**
- Create: `solutions/inference/weight_quantization.py`、`solutions/inference/test_weight_quantization.py`、`tests/e2e/weight-quantization.spec.ts`、`src/content/topics/inference/weight-quantization.mdx`
- Modify: `src/data/glossary.ts`（`RTN`、`GPTQ`、`AWQ`）、`src/content/topics/inference/prefill-decode.mdx`（半句，8a 的页，`related` 不改）、`README.md`（联动 key、现有的解法）

**Interfaces:**
- Consumes：Task 1 的 `WeightQuantExplorer`（`client:visible`）和它的联动 key `bits`、`scale`、`round`、`out`、`gptq`、`awq`，玩具数据和 `wqRun` 的读数；`AnnotatedCode`、`Callout`。
- Produces：
  - `group_scales(w, bits, group)`（返回和 `w` 同形状的 scale 和 `qmax`；`w.size` 不能被 `group` 整除时 `reshape` 抛 `ValueError`）、`quantize_rtn(w, bits, group)`（返回整数 `q` 和 `scale`）、`dequantize(q, scale)`、`effective_bits(bits, group, scale_bits=16)`、`gptq_quantize(w, H, bits, group, damp=0.01)`（返回 `q`、`scale`）、`output_error(w, w_hat, x)`、`awq_search_scale(w, x, bits, group, grid=20)`（返回 `alpha`、`s`）。`w` 的形状是（输出通道, 输入通道），`x` 每行一个 token。NumPy，不 import 别的解法；后面的任务也不 import 这个文件。
  - 页面 `inference/weight-quantization`（标题「权重量化：GPTQ、AWQ 与 4 bit 权重」），题目 id：`wquant-calc`（计算）、`wquant-decode`（概念）、`wquant-gptq`（手撕）、`wquant-compare`（对比）、`wquant-below4`（开放）。`related: []`（Task 4 加 activation-fp8-fp4）。
  - `@hl` 行：`scale`（`group_scales` 里算 scale 的一行）、`round`（`quantize_rtn` 里四舍五入的一行）、`bits`（`effective_bits` 的 return）、`gptq`（`gptq_quantize` 里补偿后面的列的一行）、`out`（`output_error` 的 return）、`awq`（`awq_search_scale` 里算放大倍数的一行）。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/inference/test_weight_quantization.py`：

```python
import numpy as np
import pytest

from weight_quantization import (awq_search_scale, dequantize, effective_bits, gptq_quantize, group_scales, output_error,
                                 quantize_rtn)

PHI, PLASTIC, SQRT2M1 = 0.6180339887498949, 0.7548776662466927, 0.4142135623730951


def frac(x):
    return x - np.floor(x)


def toy():
    """weight-quantization 页的图：8 × 32 的权重（输入通道 21 乘 4），64 个 token 的激活（输入通道 6 乘 8，通道之间相关）"""
    i, j = np.meshgrid(np.arange(8), np.arange(32), indexing='ij')
    w = 0.5 * (2 * frac((i * 32 + j + 1) * PHI) - 1)
    w[:, 21] *= 4
    t, j = np.meshgrid(np.arange(64), np.arange(32), indexing='ij')
    x = (2 * frac((t * 32 + j + 1) * PLASTIC) - 1) + 1.5 * (2 * frac((t + 1) * PHI) - 1) * (2 * frac((j + 1) * SQRT2M1) - 1)
    x[:, 6] *= 8
    return w, x


def correlated(seed, n=256, d=24, rows=6):
    """相关的输入（一个共同的分量）和随机权重"""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d)) + 1.5 * rng.normal(size=(n, 1)) * rng.normal(size=(1, d))
    return rng.normal(size=(rows, d)), x


def rtn_hat(w, bits, group):
    return dequantize(*quantize_rtn(w, bits, group))


def gptq_explicit(w, H, bits, group, damp=0.01):
    """GPTQ 式 (2)、(3) 的直接写法：显式的 H⁻¹，每量化一列做一次高斯消元，按同一个列的顺序"""
    scale, qmax = group_scales(w, bits, group)
    w = w.astype(float).copy()
    n = w.shape[1]
    Hinv = np.linalg.inv(H + damp * np.mean(np.diag(H)) * np.eye(n))
    q = np.zeros_like(w)
    for j in range(n):
        q[:, j] = np.clip(np.round(w[:, j] / scale[:, j]), -qmax, qmax)
        w -= np.outer((w[:, j] - q[:, j] * scale[:, j]) / Hinv[j, j], Hinv[:, j])
        Hinv -= np.outer(Hinv[:, j], Hinv[j, :]) / Hinv[j, j]
    return q, scale


def test_one_scale_per_group_along_the_input_dimension():
    w = np.array([[1.0, -3.0, 0.5, 2.0], [0.1, 0.2, -0.4, 0.3]])
    scale, qmax = group_scales(w, 3, 2)
    assert qmax == 3
    np.testing.assert_allclose(scale, [[1, 1, 2 / 3, 2 / 3], [0.2 / 3, 0.2 / 3, 0.4 / 3, 0.4 / 3]])
    assert group_scales(w, 4, 8)[0].shape == w.shape
    assert np.unique(group_scales(w, 4, 8)[0]).size == 1
    assert np.unique(group_scales(w, 4, 4)[0]).size == 2
    with pytest.raises(ValueError):
        group_scales(w, 4, 3)


def test_rtn_lands_on_integers_within_qmax_and_moves_no_weight_by_more_than_half_a_step():
    w, _ = toy()
    for bits, group in [(2, 256), (3, 8), (4, 32), (8, 32)]:
        q, scale = quantize_rtn(w, bits, group)
        qmax = 2 ** (bits - 1) - 1
        assert np.array_equal(q, np.round(q)) and np.abs(q).max() == qmax
        assert (np.abs(q).reshape(-1, group).max(axis=1) == qmax).all()
        assert (np.abs(w - dequantize(q, scale)) <= scale / 2 + 1e-12).all()


def test_more_bits_and_smaller_groups_lower_the_error():
    w = np.random.default_rng(0).normal(size=(16, 64))
    for group in (w.size, 64, 16):
        errs = [np.mean((w - rtn_hat(w, b, group)) ** 2) for b in range(2, 9)]
        assert all(a > b for a, b in zip(errs, errs[1:]))
    for bits in (3, 4):
        errs = [np.mean((w - rtn_hat(w, bits, g)) ** 2) for g in (w.size, 64, 16)]
        assert errs[0] > errs[1] > errs[2]


def test_effective_bits_is_b_plus_the_scale_shared_by_the_group():
    assert effective_bits(4, 128) == 4.125
    assert effective_bits(4, 256) == 4.0625
    assert effective_bits(3, 8) == 5.0
    assert effective_bits(4, 128, scale_bits=32) == 4.25


def test_gptq_with_a_diagonal_hessian_propagates_nothing_and_is_rtn():
    w, _ = toy()
    H = np.diag(np.arange(1.0, 33.0))
    for bits, group in [(3, 256), (4, 32), (4, 8)]:
        q, scale = gptq_quantize(w, H, bits, group)
        q0, scale0 = quantize_rtn(w, bits, group)
        assert np.array_equal(q, q0) and np.array_equal(scale, scale0)


def test_gptq_cholesky_form_matches_the_explicit_inverse_hessian_updates():
    for seed in range(3):
        w, x = correlated(seed)
        H = 2 * x.T @ x
        for bits, group in [(3, w.size), (4, w.shape[1]), (4, 8)]:
            q, scale = gptq_quantize(w, H, bits, group)
            q1, scale1 = gptq_explicit(w, H, bits, group)
            assert np.array_equal(q, q1)
            np.testing.assert_allclose(scale, scale1)


def test_gptq_lowers_the_output_error_on_correlated_inputs():
    for seed in range(3):
        w, x = correlated(seed)
        for bits in (3, 4):
            g = dequantize(*gptq_quantize(w, 2 * x.T @ x, bits, w.shape[1]))
            assert output_error(w, g, x) < output_error(w, rtn_hat(w, bits, w.shape[1]), x)


def test_awq_scaling_keeps_the_product_and_alpha_zero_is_rtn():
    w, x = toy()
    s = np.abs(x).mean(axis=0) ** 0.5
    np.testing.assert_allclose((x / s) @ (w * s).T, x @ w.T)
    alpha, s0 = awq_search_scale(w, x, 4, 32, grid=1)
    assert alpha == 0 and (s0 == 1).all()


def test_awq_returns_the_alpha_with_the_smallest_output_error_on_its_grid():
    w, x = toy()
    for bits, group, grid in [(4, 32, 20), (3, 8, 20), (4, 256, 10)]:
        alpha, s = awq_search_scale(w, x, bits, group, grid)
        errs = []
        for k in range(grid):
            sk = np.abs(x).mean(axis=0) ** (k / grid)
            errs.append(output_error(w, rtn_hat(w * sk, bits, group) / sk, x))
        assert alpha == int(np.argmin(errs)) / grid
        np.testing.assert_allclose(s, np.abs(x).mean(axis=0) ** alpha)


def test_output_error_is_relative():
    w, x = toy()
    assert output_error(w, w, x) == 0
    assert output_error(w, np.zeros_like(w), x) == pytest.approx(1.0)
    assert output_error(w, 2 * w, x) == pytest.approx(1.0)


def test_the_readouts_of_the_figure():
    w, x = toy()
    H = 2 * x.T @ x
    r = rtn_hat(w, 4, 32)
    assert np.mean((w - r) ** 2) == pytest.approx(2.2849e-3, abs=1e-7)
    assert output_error(w, r, x) == pytest.approx(0.1168, abs=1e-4)
    g = dequantize(*gptq_quantize(w, H, 4, 32))
    assert np.mean((w - g) ** 2) == pytest.approx(6.8421e-3, abs=1e-7)
    assert output_error(w, g, x) == pytest.approx(0.0396, abs=1e-4)
    alpha, s = awq_search_scale(w, x, 4, 32)
    a = rtn_hat(w * s, 4, 32) / s
    assert alpha == 0.45 and s[6] == pytest.approx(2.243, abs=1e-3)
    assert np.mean((w - a) ** 2) == pytest.approx(3.0708e-3, abs=1e-7)
    assert output_error(w, a, x) == pytest.approx(0.0658, abs=1e-4)
    assert output_error(w, rtn_hat(w, 3, 256), x) == pytest.approx(0.6888, abs=1e-4)
    assert output_error(w, dequantize(*gptq_quantize(w, H, 3, 8)), x) == pytest.approx(0.0485, abs=1e-4)
```

`toy()` 和 Task 1 的 `toyWeights`、`toyActivations` 是同一个公式，`test_the_readouts_of_the_figure` 的读数和单元测试里的一一对应。`gptq_explicit` 是论文式 (2)、(3) 的直接写法（显式的 $H^{-1}$，每量化一列做一次高斯消元），用来检查 Cholesky 的写法；`correlated` 给三组带共同分量的随机输入。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/inference/test_weight_quantization.py`
Expected：`1 error`，收集时 `ModuleNotFoundError: No module named 'weight_quantization'`。

- [ ] **Step 3: 实现**

新建 `solutions/inference/weight_quantization.py`：

```python
"""权重量化：对称的四舍五入（RTN），每 group 个权重共用一个 scale；GPTQ 逐列量化，用 H⁻¹ 把误差补偿到还没量化的列；
AWQ 按激活的平均大小给每个输入通道一个放大倍数 s，量化 w·s、推理时激活除以 s，搜指数 α。NumPy。
w 的形状是（输出通道, 输入通道），x 是校准激活（每行一个 token）。和 weight-quantization 页的图是同一套规则。"""
import numpy as np


# @region:main
def group_scales(w, bits, group):
    # @step:1 每 group 个权重（按行展开、沿输入维度连续）共用一个 scale：组里绝对值最大的映到 qmax
    qmax = 2 ** (bits - 1) - 1
    g = np.abs(w).reshape(-1, group).max(axis=1, keepdims=True) / qmax  # @hl:scale
    return np.repeat(g, group, axis=1).reshape(w.shape), qmax


def quantize_rtn(w, bits, group):
    # @step:2 RTN：除以 scale 四舍五入、截断到 ±qmax；group = w.size 是整个张量一个 scale，= 一行的长度是每个输出通道一个
    scale, qmax = group_scales(w, bits, group)
    # ⚠️ 一组里只要有一个离群值，scale 就被它撑大，同组其余权重只分到很少几个整数
    q = np.clip(np.round(w / scale), -qmax, qmax)  # @hl:round
    return q, scale


def dequantize(q, scale):
    # @step:3 反量化：整数乘回 scale（kernel 里读进来以后再做，矩阵乘仍用 16 bit）
    return q * scale


def effective_bits(bits, group, scale_bits=16):
    # @step:4 每个权重平均占的比特数：b 位整数，加上 group 个权重分摊一个 16 位的 scale
    return bits + scale_bits / group  # @hl:bits


def gptq_quantize(w, H, bits, group, damp=0.01):
    # @step:5 GPTQ：H = 2 xᵀx，加平均对角线 1% 的阻尼，取 H⁻¹ 的上三角 Cholesky 因子 U；scale 按原始权重先定好
    scale, qmax = group_scales(w, bits, group)
    w = w.astype(float).copy()
    n = w.shape[1]
    H = H + damp * np.mean(np.diag(H)) * np.eye(n)
    U = np.linalg.cholesky(np.linalg.inv(H)).T
    q = np.zeros_like(w)
    for j in range(n):
        # @step:6 所有行按同一个列的顺序逐列量化；这一列的误差除以 U[j, j]，按 U 的第 j 行补到后面还没量化的列
        q[:, j] = np.clip(np.round(w[:, j] / scale[:, j]), -qmax, qmax)
        err = (w[:, j] - q[:, j] * scale[:, j]) / U[j, j]
        w[:, j + 1:] -= np.outer(err, U[j, j + 1:])  # @hl:gptq
    return q, scale


def output_error(w, w_hat, x):
    # @step:7 输出的相对误差：同一批激活乘原来的和量化后的权重，差的范数除以原输出的范数
    return np.linalg.norm(x @ (w - w_hat).T) / np.linalg.norm(x @ w.T)  # @hl:out


def awq_search_scale(w, x, bits, group, grid=20):
    # @step:8 AWQ：输入通道 j 放大 s_j = mean|x_j|^α，量化 w·s、激活除以 s，乘积不变；α 取 0, 1/grid, … 里输出误差最小的
    x_mean = np.abs(x).mean(axis=0)
    best = None
    for k in range(grid):
        alpha = k / grid
        s = x_mean ** alpha  # @hl:awq
        q, scale = quantize_rtn(w * s, bits, group)
        err = output_error(w, dequantize(q, scale) / s, x)
        # 💡 α = 0 时 s 全是 1，就是 RTN；搜的是输出误差，权重本身的误差可能反而变大
        if best is None or err < best[0]:
            best = (err, alpha, s)
    return best[1], best[2]
# @endregion
```

和 Task 1 的 TS 一一对应：scale 按原始权重先定好（GPTQ 论文分组时用更新过的权重定每组的参数，页面的手撕题写明）；`np.linalg.cholesky` 给下三角因子，转置成上三角的 $U$；AWQ 的 $\alpha$ 取 $0, 1/20, \dots, 0.95$，一样小时取先搜到的。

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm run test:py -- solutions/inference/test_weight_quantization.py`
Expected：`11 passed`。

Run: `npm run test:py`
Expected：`534 passed`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

先执行 `find solutions -name __pycache__ -prune -exec rm -rf {} +`。改之前 `cp solutions/inference/weight_quantization.py .superpowers/sdd/8d-logs/weight_quantization.py.bak`。每次只做一处改动（原文在文件里恰好出现一次），跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/inference/test_weight_quantization.py -o addopts=`，看完 `cp .superpowers/sdd/8d-logs/weight_quantization.py.bak solutions/inference/weight_quantization.py` 改回去：
1. qmax 按无符号算：把 `qmax = 2 ** (bits - 1) - 1` 改成 `qmax = 2 ** bits - 1`。Expected：`3 failed, 8 passed`（`test_one_scale_per_group_along_the_input_dimension`、`test_rtn_lands_on_integers_within_qmax_and_moves_no_weight_by_more_than_half_a_step`、`test_the_readouts_of_the_figure`）。
2. 向下取整：把 `q = np.clip(np.round(w / scale), -qmax, qmax)` 改成 `q = np.clip(np.floor(w / scale), -qmax, qmax)`。Expected：`3 failed, 8 passed`。
3. scale 用组里绝对值的平均：把 `reshape(-1, group).max(axis=1` 改成 `reshape(-1, group).mean(axis=1`。Expected：`3 failed, 8 passed`。
4. 不管 scale 的位数：把 `bits + scale_bits / group` 改成 `bits + 16 / group`。Expected：`1 failed, 10 passed`（`test_effective_bits_is_b_plus_the_scale_shared_by_the_group`）。
5. GPTQ 的误差不除以 $U_{jj}$：把 `err = (w[:, j] - q[:, j] * scale[:, j]) / U[j, j]` 改成 `err = w[:, j] - q[:, j] * scale[:, j]`。Expected：`3 failed, 8 passed`（Cholesky 和显式消元对不上、输出误差、读数）。
6. 用下三角因子：把 `np.linalg.cholesky(np.linalg.inv(H)).T` 改成 `np.linalg.cholesky(np.linalg.inv(H))`。Expected：`3 failed, 8 passed`。
7. 用 $U$ 的列补偿：把 `np.outer(err, U[j, j + 1:])` 改成 `np.outer(err, U[j + 1:, j])`。Expected：`3 failed, 8 passed`。
8. 不加阻尼：把 `H = H + damp * np.mean(np.diag(H)) * np.eye(n)` 改成 `H = H + 0 * np.eye(n)`。Expected：`2 failed, 9 passed`（显式消元带阻尼、读数）。
9. AWQ 的网格不从 0 开始：把 `alpha = k / grid` 改成 `alpha = (k + 1) / grid`。Expected：`1 failed, 10 passed`（`test_awq_scaling_keeps_the_product_and_alpha_zero_is_rtn`）。
10. AWQ 按权重误差搜：把 `err = output_error(w, dequantize(q, scale) / s, x)` 改成 `err = np.mean((w - dequantize(q, scale) / s) ** 2)`。Expected：`2 failed, 9 passed`。
11. AWQ 忘了除回 $s$：把 `dequantize(q, scale) / s, x)` 改成 `dequantize(q, scale), x)`。Expected：`2 failed, 9 passed`。
12. 输出误差不除以原输出：把 ` / np.linalg.norm(x @ w.T)` 改成空。Expected：`2 failed, 9 passed`（`test_output_error_is_relative`、读数）。
13. AWQ 用激活的最大值：把 `x_mean = np.abs(x).mean(axis=0)` 改成 `x_mean = np.abs(x).max(axis=0)`。Expected：`2 failed, 9 passed`。

第 1、3、4、5、6、7、10、11、12 条和 Task 1 的 TS 一侧第 1、3、4、5、7、6、9、10、11 条是同一个错误，两边都抓得住。

恢复后 `cmp .superpowers/sdd/8d-logs/weight_quantization.py.bak solutions/inference/weight_quantization.py` 没有输出，再跑一次，`11 passed`。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/weight-quantization.spec.ts`：

```ts
import { expect, test, type Locator } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'inference/weight-quantization/';
const TITLE = '权重量化：GPTQ、AWQ 与 4 bit 权重';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const LINES = {
  scale: 'g = np.abs(w).reshape(-1, group).max(axis=1, keepdims=True) / qmax',
  round: 'q = np.clip(np.round(w / scale), -qmax, qmax)',
  bits: 'return bits + scale_bits / group',
  gptq: 'w[:, j + 1:] -= np.outer(err, U[j, j + 1:])',
  out: 'return np.linalg.norm(x @ (w - w_hat).T) / np.linalg.norm(x @ w.T)',
  awq: 's = x_mean ** alpha',
} as const;

const readouts = async (fig: Locator, want: Record<string, string>) => {
  for (const [key, text] of Object.entries(want)) await expect(fig.locator(`[data-v="${key}"]`), key).toHaveText(text);
};
const slider = (fig: Locator, name: string) => fig.getByRole('slider', { name, exact: true });
const press = async (fig: Locator, name: string, key: string, times = 1) => {
  const s = slider(fig, name);
  await s.focus();
  for (let i = 0; i < times; i++) await s.press(key);
};

test('the explorable: the default RTN, GPTQ and AWQ per output channel, groups of eight, three bits and one scale for the tensor', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  for (const [name, text] of [['比特数', '4 bit'], ['scale 的分组', '每个输出通道'], ['方法', 'RTN']] as const) {
    await expect(slider(fig, name), name).toHaveAttribute('aria-valuetext', text);
  }
  await readouts(fig, { eff: '4.50', nscale: '8', g: '32', mse: '2.28 × 10⁻³', out: '11.7%' });
  await expect(fig.locator('.wqx__bar')).toHaveCount(32);
  await expect(fig.locator('.wqx__bar--big')).toHaveCount(1);
  await expect(fig.locator('.wqx__err .viz-heat__cell')).toHaveCount(256);
  await expect(fig.locator('.wqx__group')).toHaveCount(8);
  await expect(fig.locator('.wqx__read')).toContainText('RTN：每个权重直接四舍五入');
  // wquant-compare：4 bit、每个输出通道一个 scale 时的 GPTQ 和 AWQ
  await press(fig, '方法', 'ArrowRight');
  await readouts(fig, { mse: '6.84 × 10⁻³', out: '4.0%' });
  await expect(fig.locator('.wqx__row[data-hl="gptq"]')).toHaveCount(1);
  await press(fig, '方法', 'ArrowRight');
  await readouts(fig, { alpha: '0.45', s: '2.24', mse: '3.07 × 10⁻³', out: '6.6%' });
  await expect(fig.locator('.wqx__row[data-hl="gptq"]')).toHaveCount(0);
  // 每 8 个一组
  await press(fig, 'scale 的分组', 'ArrowRight');
  await readouts(fig, { eff: '6.00', nscale: '32', g: '8', alpha: '0.30', s: '1.71', out: '3.7%' });
  await expect(fig.locator('.wqx__group')).toHaveCount(32);
  // wquant-below4：3 bit、每 8 个一组的 GPTQ，和 3 bit、整个张量一个 scale 的 RTN
  await press(fig, '比特数', 'ArrowLeft');
  await press(fig, '方法', 'ArrowLeft');
  await readouts(fig, { eff: '5.00', out: '4.9%' });
  await press(fig, 'scale 的分组', 'Home');
  await press(fig, '方法', 'Home');
  await readouts(fig, { eff: '3.06', nscale: '1', g: '256', out: '68.9%' });
  await expect(fig.locator('.wqx__group')).toHaveCount(1);
  expect(errors).toEqual([]);
});

test('pointing at the bars, an error cell or a readout lights the same thing and its line of code', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  // 默认是 RTN，没有 AWQ 那一行：柱和代码一行
  await point(fig.locator('.wqx__bar--big'), mobile);
  await expect(fig.locator('.wqx__bars[data-hl-on]')).toHaveCount(1);
  await expect(lit).toContainText(LINES.awq);
  await expect(page.locator('[data-hl-on]')).toHaveCount(2);
  // 误差的格子在分组的框下面，框不接指针
  await point(fig.locator('.wqx__err .viz-heat__cell').nth(70), mobile);
  await expect(fig.locator('.wqx__row[data-hl-on] [data-v="mse"]')).toHaveText('2.28 × 10⁻³');
  await expect(lit).toContainText(LINES.round);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  // 分组的框只能从读数那一行点亮
  await point(fig.locator('.wqx__row[data-hl="scale"]'), mobile);
  await expect(fig.locator('.wqx__groups[data-hl-on]')).toHaveCount(1);
  await expect(lit).toContainText(LINES.scale);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  for (const key of ['bits', 'out'] as const) {
    await point(fig.locator(`.wqx__row[data-hl="${key}"]`), mobile);
    await expect(lit, key).toContainText(LINES[key]);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(2);
  }
  // GPTQ 那一行
  await press(fig, '方法', 'ArrowRight');
  await point(fig.locator('.wqx__row[data-hl="gptq"]'), mobile);
  await expect(lit).toContainText(LINES.gptq);
  await expect(page.locator('[data-hl-on]')).toHaveCount(2);
  // AWQ 那一行也点亮激活的柱
  await press(fig, '方法', 'ArrowRight');
  await point(fig.locator('.wqx__row[data-hl="awq"]'), mobile);
  await expect(fig.locator('.wqx__bars[data-hl-on]')).toHaveCount(1);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
});

test('each linked line of the code lights its part of the figure', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  await hydrate(page, FIG);
  const code = page.locator(CODE);
  for (const [key, n] of [['scale', 3], ['round', 3], ['bits', 2], ['gptq', 1], ['out', 2], ['awq', 2]] as const) {
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('the code is the algorithm of the figure, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/inference/weight_quantization.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def group_scales(w, bits, group):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(9); // 8 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(6);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT」那一页');
});

test('the large channel keeps the accent colour, the errors the warning colour and the group boxes the text colour in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  const accent = await tokenColor(page, '--accent');
  expect(await fig.locator('.wqx__bar--big').evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await fig.locator('.wqx__bar').first().evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--viz-muted'));
  expect(await fig.locator('.wqx__err .viz-heat__cell').first().evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--warn'));
  expect(await fig.locator('.wqx__group').first().evaluate((el) => getComputedStyle(el).stroke)).toBe(await tokenColor(page, '--text'));
  expect(await fig.locator('[data-v="out"]').evaluate((el) => getComputedStyle(el).color)).toBe(accent);
});

test('the figure fits, the labels fit their slots, and the sliders line up', async ({ page }) => {
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  await expectFiguresFit(page);
  // 三行标题从 x = 30 起，留在 360 宽的图里（右边留 1.5）；列号居中在相邻两格（20 宽）里；轴名在热力图的宽度 319 里
  const m = await fig.evaluate((root) => {
    const len = (t: Element) => (t as SVGTextContentElement).getComputedTextLength();
    const all = (sel: string, room: number) => [...root.querySelectorAll(sel)].map((t) => ({ label: t.textContent, len: len(t), room }));
    return [...all('.wqx__title', 360 - 30 - 1.5), ...all('.wqx__col', 20 - 3), ...all('.wqx__axis', 319)];
  });
  expect(m.length).toBe(3 + 4 + 1);
  for (const x of m) expect(x.len, `"${x.label}"`).toBeLessThanOrEqual(x.room);
  const rows = await fig.locator('.viz-slider').evaluateAll((els) =>
    els.map((el) => {
      const name = el.querySelector('.viz-slider__label span')!;
      const range = el.querySelector('input[type="range"]')!;
      return { name: name.getBoundingClientRect().height / parseFloat(getComputedStyle(name).fontSize), box: el.getBoundingClientRect().left, left: range.getBoundingClientRect().left };
    }),
  );
  expect(rows).toHaveLength(3);
  for (const r of rows) expect(r.name).toBeLessThan(2);
  const sameColumn = rows.filter((r) => Math.abs(r.box - rows[0].box) < 1);
  expect(sameColumn.length).toBeGreaterThan(1);
  for (const r of sameColumn) expect(Math.abs(r.left - rows[0].left)).toBeLessThan(1);
});

test('prefill-decode points here in its derivation', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('#related a')).toHaveCount(0);
  await page.goto('inference/prefill-decode/');
  await expect(page.locator('.article')).toContainText(`「${TITLE}」那一页`);
});

test('the inference module lists weight-quantization twelfth, with code', async ({ page }) => {
  await page.goto('inference/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(10, 12)).toEqual(['medusa-eagle-mtp', 'weight-quantization']);
  await expect(page.locator('article[data-topic="weight-quantization"]')).toContainText('5 道面试题 · 含手撕');
});
```

误差的格子在分组的框下面，框 `pointer-events: none`，所以指误差的格子点亮的是 `round`，分组的框只能从读数那一行点亮。默认是 RTN，没有 GPTQ、AWQ 那一行，所以 `awq` 只有柱和代码一行（2 个），`gptq` 只有代码一行（1 个）。

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/weight-quantization.spec.ts`
Expected：`73 page(s) built`；`16 failed`（页面还不存在；词表还没登记，构建不会因为 `topic` 不存在而失败）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 8: 写页面**

新建 `src/content/topics/inference/weight-quantization.mdx`：

```mdx
---
title: 权重量化：GPTQ、AWQ 与 4 bit 权重
module: inference
order: 12
summary: 'decode 时 batch 小，线性层的时间几乎都花在读权重上，权重从 16 bit 压到 4 bit，读的字节约为原来的四分之一。RTN 给每组权重一个 scale 直接四舍五入，一个离群值就撑大整组的 scale；GPTQ 用校准数据的 Hessian 逐列量化，把舍入误差补到还没量化的列；AWQ 按激活的平均大小放大重要的输入通道再量化。4 bit、每 128 个权重一组时三者的差距已经很小，3 bit 以下 RTN 崩掉，要靠分组、误差补偿和保留少量敏感的权重'
keyPoints:
  - '为什么能快：decode 时 batch 小，线性层受显存带宽限制，时间由读权重的字节数决定。4 bit 权重加每 128 个一个 16 位的 scale，平均 4.125 bit，读的字节约是 BF16 的 26%；激活和矩阵乘还是 16 位，GPU 没有 4 位整数乘 16 位浮点的指令，kernel 读进来以后先反量化（2306.00978 §4.2）。batch 大到受算力限制时，只量化权重不再加速'
  - 'RTN（四舍五入到最近的格点）：每 $g$ 个权重共用一个 scale，对称量化时组里绝对值最大的映到 $2^{b-1} - 1$；非对称量化用组里的最小、最大值定 scale 和 zero point。一个离群值会撑大整组的 scale；组越小误差越小，scale 占的比特越多，有效比特数是 $b + 16/g$'
  - 'GPTQ（2210.17323）：目标是这一层输出的误差 $\lVert XW^\top - X\hat W^\top \rVert^2$，Hessian $H = 2X^\top X$ 来自一小批校准数据。所有行按同一个列的顺序逐列量化，每量化一列，把它的误差按 $H^{-1}$ 补到还没量化的列；用 $H^{-1}$ 的 Cholesky 因子和 1% 的阻尼保证数值稳定。论文在一张 A100 上量化 `OPT-175B` 用了 4.2 小时'
  - 'AWQ（2306.00978）：论文假设激活大的输入通道更重要，只把 1% 的这类通道留在 16 位就能明显降低误差；为了不混用精度，改成把这些通道的权重乘 $s$、激活除以 $s$，乘积不变，$s = \overline{|x|}^{\alpha}$，$\alpha$ 在 [0, 1] 里取 20 个点搜。只统计激活的平均大小，不做重建，论文测得它对校准数据的分布不太敏感（§5.3）'
  - '4 bit、每 128 个一组时差距已经很小：`Llama-2-7B` 的 WikiText-2 困惑度 FP16 5.47、RTN 5.73、GPTQ 5.69、AWQ 5.60（2306.00978 表 4）。3 bit、每行一个 scale 时 RTN 崩掉（`OPT-175B` 7.3 × 10³，GPTQ 8.68）；更低的比特数要分组、补偿误差，或像 SpQR（2306.03078）那样把不到 1% 的敏感权重留在 16 位'
stats:
  - { value: "4.125 bit", label: "4 bit 权重、每 128 个权重一个 16 位的 scale 时，平均每个权重占的比特数，是 BF16 的 26%" }
  - { value: "8.34 → 8.37", label: "GPTQ 论文表 3：1750 亿参数的模型 4 bit、每行一个 scale，WikiText2 困惑度从 16 位的 8.34 到 8.37，同样设置的 RTN 是 10.54" }
  - { value: "3.24 倍", label: "GPTQ 论文 v2 表 6：3 bit 的 1750 亿参数模型放在 1 张 A100 上，batch 1、生成 128 个 token，16 位的模型放在 5 张 A100 上每个 token 的平均时间是它的 3.24 倍" }
questions:
  - id: wquant-calc
    type: 计算
    q: 一个 $4096 \times 4096$ 的线性层，权重量化到 4 bit，每 128 个权重（沿输入维度连续）共用一个 16 位的 scale，对称量化、没有 zero point。这一层要存多少字节，是 BF16 的几分之几，平均每个权重几 bit？每组再加一个 16 位的 zero point，或者 group 改成 32 呢？一组 4 个权重 $(0.1, -0.3, 0.05, 2.0)$ 用 4 bit 对称量化，scale 和反量化以后的值是多少？
    a: |
      **字节数。** 权重 $4096^2 = 16{,}777{,}216$ 个，4 bit 是 8,388,608 字节；scale 有 $16{,}777{,}216 / 128 = 131{,}072$ 个，每个 2 字节，共 262,144 字节。合计 8,650,752 字节，约 8.65 MB。BF16 是 33,554,432 字节（约 33.6 MB），量化以后是它的 $8{,}650{,}752 / 33{,}554{,}432 \approx 0.258$，约 1/3.9。平均每个权重 $4 + 16/128 = 4.125$ bit，$4.125/16$ 也是 0.258。

      **zero point 和更小的组。** 非对称量化每组多一个 zero point，16 位时是 $4 + 32/128 = 4.25$ bit。group 改成 32：对称 $4 + 16/32 = 4.5$ bit，带 16 位的 zero point 是 5 bit。zero point 也可以存成和权重一样的位数：GPTQ 论文说 3 bit、每 128 个一组大约多花 0.15 bit（§5），和「16 位的 scale 加 3 位的 zero point」的 $19/128 \approx 0.148$ 对得上（这是推算）；2 bit 时它写明每组是 16 位的 scale 加 2 位的 zero point，每 128 个一组约 2.2 bit。

      **一组的例子。** 4 bit 对称量化 $q_{\max} = 2^3 - 1 = 7$，scale $s = 2.0/7 \approx 0.286$。$w/s$ 是 $(0.35, -1.05, 0.175, 7)$，四舍五入得 $(0, -1, 0, 7)$，反量化是 $(0, -0.286, 0, 2.0)$，误差 $(0.1, 0.014, 0.05, 0)$。一个 2.0 把格点拉开到 0.286 一格，0.1 和 0.05 都变成了 0。同样 4 个数分成两组 $(0.1, -0.3)$、$(0.05, 2.0)$：第一组 $s = 0.3/7 \approx 0.043$，0.1 变成 $2s \approx 0.086$（误差 0.014），$-0.3$ 正好落在格点上；代价是多存一个 scale。本页的图里把分组从「每个输出通道」换成「每 8 个」，看的就是这件事。

      **追问：整个模型呢？** 7B 参数的模型全按 4.125 bit 算，约 $7 \times 10^9 \times 4.125 / 8 \approx 3.6 \times 10^9$ 字节，BF16 是 $14 \times 10^9$ 字节。KV cache 不随权重量化变小：以 `Llama-2-7B` 为例（32 层、隐藏维度 4096、每层 32 个 KV head），BF16 的 K、V 每个 token 约 $2 \times 32 \times 4096 \times 2 \approx 0.52$ MB，batch 里合计约 6900 个 token 就超过 4 bit 的权重（这是推算）。
  - id: wquant-decode
    type: 概念
    q: 为什么只量化权重（激活和矩阵乘还是 16 位）能让 decode 变快？为什么到不了 4 倍？batch 变大以后还快吗，prefill 呢？
    a: |
      **decode 受显存带宽限制。** batch 里 $B$ 个请求各写一个 token，一个 $d_{in} \times d_{out}$ 的线性层做 $2Bd_{in}d_{out}$ 次浮点运算，要读 $d_{in}d_{out}$ 个权重。BF16 时算术强度约为 $B$（推导见「Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT」那一页），batch 小时远低于 GPU 的拐点，时间由读权重的字节数决定。权重换成 4.125 bit 以后，读的字节是原来的 $4.125/16 \approx 0.26$，强度约为 $2B/(4.125/8) \approx 3.9B$，读权重的时间最多降到约 1/3.9。AWQ 论文（2306.00978 §4.1）在 `RTX 4090` 上（165 TFLOPs/s、1 TB/s，拐点约 165）分析 `LLaMA-7B`、batch 1：生成 20 个 token 用 310 ms，处理 200 个 token 的提示只用 10 ms；它说 16 位时生成阶段的算术强度约为 1，4 bit 权重把它提到约 4。

      **为什么到不了 4 倍。**

      - **乘法还是 16 位。** GPU 没有 4 位整数乘 16 位浮点的指令，kernel 把权重读进来以后先反量化成 16 位再乘（2306.00978 §4.2），反量化本身要额外的指令；GPTQ 论文（§1）也说它的方法不加速乘法本身。
      - **别的读写不变。** scale 要读；attention 读的 KV cache 不变，上下文越长，它占的时间越多。

      GPTQ 论文的数（v2 表 6，平均每个 token 的时间，batch 1，生成 128 个 token）：3 bit 的 `OPT-175B` 在 1 张 A100 上 71 ms，16 位的模型要按连续的层分到 5 张 A100 上，230 ms，是它的 3.24 倍；2 张 `A6000` 对 8 张，130 ms 对 589 ms，4.53 倍。两边用的 GPU 数不同，比的是「放得下以后」的延迟。v1 的数是 1.90 倍和 4.46 倍，引用时要写版本。

      **batch 变大。** 强度随 $B$ 线性增长，过了拐点以后线性层受算力限制，时间由 16 位的矩阵乘决定，只量化权重不再加速，反量化反而多花时间。GPTQ 论文附录 A.2.2 说它的 kernel 只针对 batch 1 这种接近矩阵乘向量的情形；batch 大时可以先把整个矩阵解压成 16 位再做矩阵乘，在 A100 上解压不到 1.5 ms，而 `OPT-175B` 的 `FC2` 层在 16 × 1024 个 token 上要算 76 ms。大 batch 也想快，就要把激活也量化，用 8 位或 4 位的矩阵乘。

      **prefill。** 一次过 $T$ 个 token，强度约为 $T$，提示一长就受算力限制，只量化权重帮助不大。所以只量化权重主要改善 TPOT，TTFT 基本不变；省下的显存可以放更大的 batch 或更长的 KV cache，吞吐也可能提高。
  - id: wquant-gptq
    type: 手撕
    q: 用 NumPy 实现 GPTQ 量化一层：给定权重 $W$（$d_{out} \times d_{in}$）和校准输入 $X$（每行一个 token），逐列量化、把误差补到还没量化的列。先推导量化一个权重以后其余权重该怎么调，再说为什么所有行可以用同一个顺序、为什么要用 Cholesky 和阻尼。怎样测试？
    a: |
      **推导。** 对一行权重 $w$，量化带来的变化 $\delta = \hat w - w$ 让输出误差变成 $\lVert X\delta \rVert^2 = \tfrac{1}{2}\delta^\top H \delta$，$H = 2X^\top X$。把第 $q$ 个权重定成 $\mathrm{quant}(w_q)$，其余还没量化的权重可以调；在约束 $\delta_q = \mathrm{quant}(w_q) - w_q$ 下最小化，拉格朗日乘子给出 $\delta = -\frac{w_q - \mathrm{quant}(w_q)}{[H^{-1}]_{qq}} H^{-1}_{:,q}$，误差增加 $(w_q - \mathrm{quant}(w_q))^2 / (2[H^{-1}]_{qq})$。这是 `OBS`（Optimal Brain Surgeon）剪枝公式的量化版，GPTQ 从 `OBQ`（Optimal Brain Quantizer，2208.11580）继承来（2210.17323 式 (2)）。

      **实现（本页「手撕」一节的代码）。**

      1. `group_scales` 按原始权重定好每组的 scale。
      2. $H$ 加平均对角线 1% 的阻尼，求逆，取上三角的 Cholesky 因子 $U$（$H^{-1} = U^\top U$；`np.linalg.cholesky` 给的是下三角，转置一下）。
      3. 从左到右每一列：所有行一起四舍五入，误差除以 $U_{jj}$，乘 $U$ 的第 $j$ 行从 $j+1$ 起的部分，从后面的列里减掉。

      **为什么同一个顺序。** `OBQ` 每行贪心地挑当前误差最小的权重，每行的顺序不同，每行都要维护自己的 $H^{-1}$。GPTQ 发现按任意固定的顺序量化，误差和贪心的差别通常很小，大层上尤其如此（§4）。于是所有行共用一份 $H^{-1}$，代价从 $O(d_{out}d_{in}^3)$ 降到 $O(\max(d_{out}d_{in}^2, d_{in}^3))$。论文还一次处理 128 列，块内先更新、块做完再一次更新后面的列，计算量不变，读写少了很多，大模型上实际快一个数量级。

      **为什么 Cholesky 和阻尼。** 每量化一列，$H^{-1}$ 要做一步高斯消元去掉这一列；反复消元会累积数值误差，论文说几十亿参数以上的模型几乎总有几层的 $H^{-1}$ 会变得不定。第 $j$ 步只用到消元以后第 $j$ 行从对角线起的部分，它正好是 $U$ 的第 $j$ 行乘 $U_{jj}$，所以一开始做一次 Cholesky 就把每一步要的行都算好了。阻尼让 $H$ 离奇异远一点（比如某个输入通道在校准数据里总是 0，$X^\top X$ 就不可逆）。校准数据是 128 段、每段 2048 个 token 的 C4 文本。

      **容易错的地方。**

      - 转置：论文的 $X$ 每列一个 token，写的是 $WX$ 和 $H = 2XX^\top$；本页的 $X$ 每行一个 token，是 $XW^\top$ 和 $2X^\top X$。
      - 用了 $U$ 的列而不是行，或者用了下三角因子：误差补到了错的方向，和显式消元的结果对不上。
      - 误差忘了除以 $U_{jj}$。
      - 分组时 scale 的取法：本页的代码按原始权重先定好，和图一致；GPTQ 论文说分组时每组的参数在量化过程中用已经更新过的权重来定，和误差补偿配合得很好（§5）。

      **怎么测。**

      - $H$ 是对角阵时没有可以补偿的方向，结果和 RTN 一模一样。
      - Cholesky 的写法和「显式的 $H^{-1}$、每列做一次高斯消元」给出同样的整数（三组随机的相关输入、三种分组）。
      - 相关的输入上，GPTQ 的输出误差比 RTN 小；权重本身的误差反而可能更大（本页的图里 4 bit、每个输出通道一个 scale 时，均方误差 $6.84 \times 10^{-3}$ 对 RTN 的 $2.28 \times 10^{-3}$）。
      - 图里的读数和图的 TypeScript 实现逐位相同。

      **追问：量化的顺序有影响吗？** GPTQ 论文用从左到右的固定顺序。它的代码库后来加了先量化重要通道的顺序（act-order），AWQ 论文的对比里叫 GPTQ-R：`LLaMA-7B` 3 bit、每 128 个一组时，WikiText-2 困惑度 GPTQ 8.81、GPTQ-R 6.53（FP16 5.68，2306.00978 表 4）。AWQ 论文认为重排以后访存不规则，硬件效率差。
  - id: wquant-compare
    type: 对比
    q: 对照本页「图示」一节，在 4 bit、每个输出通道一个 scale 时比较 RTN、GPTQ 和 AWQ：权重的均方误差和输出的相对误差各是多少，为什么 GPTQ 的权重误差最大、输出误差却最小？AWQ 搜到的 $\alpha$ 是多少，激活大的通道得到了什么？分组变细、比特数降到 3 时差距怎样变？真实模型上的结论是什么？
    a: |
      **图上的数（玩具权重和激活，示意）。**

      - **RTN。** 均方误差 $2.28 \times 10^{-3}$，输出误差 11.7%。第 21 列的权重大 4 倍，8 行里有 6 行的 scale 由它决定；输入通道 6 的激活大，它那一列的舍入误差在输出里被放大得最多，输出误差几乎都来自这一列。
      - **GPTQ。** 均方误差升到 $6.84 \times 10^{-3}$，输出误差降到 4.0%。它最小化的是输出误差，不是权重误差：量化一列时按 $H^{-1}$ 把误差补到后面的列，后面的权重被有意地挪开。玩具激活的各通道相关，挪开的权重正好抵消了第 6 列在输出上的误差，代价是第 6 列以外的权重平均误差从 0.036 升到 0.052（这是计划作者按图的数据算的）。
      - **AWQ。** 搜到 $\alpha = 0.45$，输入通道 6 的权重放大 2.24 倍，格点相对它变细，它那一列的平均误差从 0.037 降到 0.011；别的通道的激活平均不到 1，$s < 1$，平均误差从 0.036 升到 0.044。均方误差 $3.07 \times 10^{-3}$，输出误差 6.6%。

      **分组和比特数。** 每 8 个一组：RTN 4.8%、GPTQ 2.1%、AWQ 3.7%（$\alpha = 0.30$），三者都降了，差距也变小。整个张量一个 scale：RTN 23.2%、GPTQ 6.9%、AWQ 9.1%。3 bit、每个输出通道一个 scale：RTN 43.4%、GPTQ 10.2%、AWQ 21.5%，比特数越低，误差补偿的作用越大。

      **图的局限。** 输出误差在校准用的同一批激活上算，GPTQ 正是按这批激活拟合的，所以图里它总是最小。图里的 AWQ 也没有论文的权重截断；论文的 AWQ 还要为权重搜截断的范围，$\alpha = 0$ 时也不等于 RTN。

      **真实模型（2306.00978 v6 表 4，WikiText-2 困惑度，每 128 个一组）。** `Llama-2-7B` 4 bit 时 FP16 5.47、RTN 5.73、GPTQ 5.69、GPTQ-R 5.63、AWQ 5.60；3 bit 时 RTN 6.66、GPTQ 6.43、GPTQ-R 6.42、AWQ 6.24。4 bit 时差距已经很小，论文自己也说组小到 128 时 RTN「相当强」。校准数据：AWQ 用 Pile 里的一小份（论文没写多少条），这张表里 GPTQ 用的校准数据没写。

      **对校准数据的依赖。** AWQ 只统计每个通道激活的平均大小；GPTQ 按校准数据重建输出，论文认为它可能过拟合校准集。`OPT-6.7B`、3 bit、每 128 个一组时（§5.3）：校准和评测换成不同的分布（PubMed 和 Enron 邮件互换），AWQ 的困惑度只升 0.5 到 0.6，GPTQ 升 2.3 到 4.9；只用 16 条校准序列时 AWQ 就比用 192 条的 GPTQ 好。两者也可以叠加：2 bit、每 64 个一组时 AWQ 加 GPTQ 比单用 GPTQ 好（`OPT-6.7B` 16.65 降到 15.71，表 9）。
  - id: wquant-below4
    type: 开放
    q: 4 bit 以下还能只做训练后量化吗？3 bit、2 bit 时 RTN 和 GPTQ 会怎样，还有哪些办法，各自的代价是什么？
    a: |
      **RTN 先崩。** GPTQ 论文表 3（WikiText2 困惑度，每行一个 scale，非对称）：`OPT-175B` 16 位 8.34，4 bit 时 RTN 10.54、GPTQ 8.37；3 bit 时 RTN 7.3 × 10³，完全崩掉，GPTQ 8.68。`OPT-66B` 4 bit 的 RTN 就到 110（论文脚注说这个模型前几层有大量死掉的单元，更难压缩）。本页的图里 3 bit、整个张量一个 scale 时，RTN 的输出误差 68.9%。

      **分组。** 每组一个 scale 多花一点比特，误差明显下降。GPTQ 3 bit、每 128 个一组时 `OPT-175B` 是 8.45（表 5）；2 bit 时每 128 个一组 9.58、每 32 个一组 8.94（表 7，约 2.2 bit 和 2.6 bit）；每 8 个一组时可以用三值（−1、0、+1），9.20。图里 3 bit、每 8 个一组的 GPTQ 输出误差 4.9%。

      **把少量敏感的权重留在 16 位。** SpQR（2306.03078）在 GPTQ 的基础上，按 `OBS` 的敏感度挑出一部分权重（论文要求不到 1%，最优约 0.2% 到 0.5%），存成 16 位、按行稀疏存储；其余权重用 8 到 32 个一组的小组量化，每组的 scale 和 zero point 自己也量化成 3 bit。它的「接近无损」按 MLCommons 的定义，困惑度相对 16 位不超过 1%：`LLaMA` 7B 到 65B 平均要 4.63 到 4.71 bit；约 3.9 bit 的配置不在 1% 以内（7B 是 5.87 对 5.68）。代价是稀疏的离群值要专门的 kernel，论文测的速度来自 A100、batch 1。

      **改格式或训练。** 也可以换成向量量化（几个权重一起查码本），或者做量化感知训练、在量化以后再训练一小段，代价是要训练数据和算力。

      **追问：2 bit 时训练后量化还有救吗？** 2026 年的 2610.28537（只看了摘要，以 v2 为准）说，4 bit 以内的训练后量化已经接近无损，4 bit 以下它测试的标量量化配置都退到接近随机。它的做法是 2 bit 的向量码本、一小份和任务对齐的校准数据，再只训练码本做一小段蒸馏：七个问答任务平均 63% 到 68%（BF16 是 71% 到 73%，那些标量配置是 29%），算力约为全模型量化感知训练的一半。同样的数据下，训练过的标量方法 `EfficientQAT` 不会崩，但同样的比特数下生成任务在每个模型上都落后（`Qwen3-MoE` 上在噪声以内）。v1 的摘要数字不同。

      **追问：不降比特，跳过一部分权重呢？** decode 时 FFN 的很多中间通道接近 0，跳过它们对应的权重也能省读的字节。下面两篇是 2026 年的，只看了摘要。`SGA-Sparse`（2611.11223，两位作者）把 SwiGLU 的 gate 训练成 top-k 路由，约 300 亿 token 以后，1B 到 8B 的 `LLaMA` 每个 token 有 75% 到 85% 的 FFN 通道不算，零样本平均准确率比原模型低 0.2 到 2.7 个百分点；它把省下的读取折算成等效比特数，2.5 bit 等效的模型和 3 bit 量化感知训练的稠密模型一样准，摘要没有给墙钟时间。Prox（2607.27591）不用训练，摘要说 FFN 稀疏度 70% 时端到端的 decode 最多快 1.99 倍，没写模型、GPU 和 batch。
related: []
papers:
  - { title: "Optimal Brain Compression: A Framework for Accurate Post-Training Quantization and Pruning", arxiv: "2208.11580", year: 2022 }
  - { title: "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers", arxiv: "2210.17323", year: 2022 }
  - { title: "AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration", arxiv: "2306.00978", year: 2023 }
  - { title: "SpQR: A Sparse-Quantized Representation for Near-Lossless LLM Weight Compression", arxiv: "2306.03078", year: 2023 }
  - { title: "Prox: Training-Free FFN Activation Sparsity via Approximate Intermediate-Channel Salience in LLMs", arxiv: "2607.27591", year: 2026 }
  - { title: "Beyond 4 bits: Data-Centric Post-training Quantization and Recovery", arxiv: "2610.28537", year: 2026 }
  - { title: "SGA-Sparse: Training Native SwiGLU Gates for Activation-Sparse and Low-Bit LLMs", arxiv: "2611.11223", year: 2026 }
reviewed: false
updated: 2026-12-17
---

import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import WeightQuantExplorer from '@/components/viz/WeightQuantExplorer';

## 直觉

decode 时一步只写一个 token，batch 小的时候，线性层几乎所有时间都花在把权重从显存读进来。把权重存成 4 bit，读的字节约为原来的四分之一，这一步就快了；矩阵乘仍然用 16 位，kernel 读进来以后先乘回 scale。

难点是 4 bit 只有 16 个格点。最简单的 RTN（Round-To-Nearest）给每组权重一个 scale，直接四舍五入；组里有一个特别大的权重时，scale 被它撑大，其余权重都挤在 0 附近的几个格点上。GPTQ（2210.17323，论文没有给这个名字的全称）和 AWQ（Activation-aware Weight Quantization，2306.00978）都用一小批校准数据，看的是这一层的输出，不是权重本身。GPTQ 把每一列的舍入误差补到还没量化的列上，AWQ 把激活大的输入通道的权重放大以后再量化。

<mark>只量化权重省的是读权重的时间，batch 小、受显存带宽限制时才变快。RTN 每组一个 scale 直接四舍五入；GPTQ 按 Hessian 逐列补偿误差，AWQ 按激活大小放大重要的通道，两者都只要一小批校准数据。4 bit、每 128 个一组时三者差距很小，3 bit 以下才拉开。</mark>

## 图示

<WeightQuantExplorer client:visible />

三个滑块是比特数、scale 的分组和方法。图里是一个 8 × 32 的玩具权重（8 个输出通道、32 个输入通道，第 21 列放大了 4 倍）和 64 个玩具 token 的激活（输入通道 6 的激活平均约是别的通道的 10 倍，通道之间相关）。上面一排柱是每个输入通道的激活平均大小，中间是权重的绝对值，下面是量化误差，黑框是共用一个 scale 的范围。读数是有效比特数、scale 的个数、权重的均方误差和这一层输出的相对误差。电脑上把鼠标移到柱、误差的格子或读数上（手机上点一下），「手撕」里对应的一行一起高亮。

## 推导

**记号。** 一个线性层 $Y = XW^\top$：$X$ 每行是一个 token 的输入（$d_{in}$ 维），$W$ 是 $d_{out} \times d_{in}$，第 $r$ 行是一个输出通道的权重。GPTQ 论文把 token 放在列上，写 $WX$ 和 $H = 2XX^\top$，和这里差一个转置。

**对称的 RTN。** 一组 $g$ 个权重 $G$ 共用一个 scale：

$$
s = \frac{\max_{i \in G} |w_i|}{2^{b-1} - 1}
$$

每个权重存一个整数 $q_i = \mathrm{clip}(\mathrm{round}(w_i/s), -q_{\max}, q_{\max})$，$q_{\max} = 2^{b-1} - 1$，用的时候乘回 $s$。每个权重的误差不超过 $s/2$，组里的最大值决定了整组的精度。非对称量化用组里的最小、最大值定 scale 和 zero point（GPTQ 论文的主实验是每行一组的非对称量化）。每组一个 16 位的 scale 时，平均每个权重 $b + 16/g$ bit。常见的分法：整个张量一个、每个输出通道一个（$g = d_{in}$）、每 128 个连续的权重一个。

**GPTQ 的目标。** 格点先固定，让这一层的输出变化最小：

$$
\min_{\hat W} \lVert XW^\top - X\hat W^\top \rVert_F^2
$$

各行互不影响。一行的变化记作 $\delta = \hat w - w$，误差是 $\lVert X\delta \rVert^2 = \tfrac{1}{2}\delta^\top H\delta$，$H = 2X^\top X$ 只和校准数据有关，所有行共用。

**量化一个权重、补偿其余的。** 第 $q$ 个权重定成 $\mathrm{quant}(w_q)$，其余还没量化的可以调，在 $\delta_q = \mathrm{quant}(w_q) - w_q$ 的约束下让 $\tfrac{1}{2}\delta^\top H\delta$ 最小（2210.17323 式 (2)，来自 `OBQ`，2208.11580）：

$$
\delta = -\frac{w_q - \mathrm{quant}(w_q)}{[H^{-1}]_{qq}}\, H^{-1}_{:,q}
$$

输出误差增加 $(w_q - \mathrm{quant}(w_q))^2 / (2[H^{-1}]_{qq})$。$H$ 是对角阵时 $H^{-1}_{:,q}$ 只有第 $q$ 个分量不是 0，别的权重不动，就是 RTN。量化完第 $q$ 个，把它从剩下的问题里去掉，$H^{-1}$ 做一步高斯消元（式 (3)），再删掉第 $q$ 行和第 $q$ 列：

$$
H^{-1} \leftarrow H^{-1} - \frac{H^{-1}_{:,q}\, H^{-1}_{q,:}}{[H^{-1}]_{qq}}
$$

**GPTQ 的三处改动（§4）。**

1. **所有行用同一个顺序。** `OBQ` 每行贪心地挑误差最小的权重先量化，每行的 $H^{-1}$ 都不一样。GPTQ 发现任意固定的顺序和贪心的差别通常很小，所有行按同一个列的顺序走，$H^{-1}$ 只要一份。
2. **分块延迟更新。** 一次处理 128 列，更新先落在块里，块做完再一起更新后面的列；计算量不变，读写少了很多。
3. **Cholesky。** 反复消元会累积数值误差。量化第 $j$ 列只用到消元以后第 $j$ 行从对角线起的部分，它等于 $H^{-1}$ 的上三角 Cholesky 因子 $U$（$H^{-1} = U^\top U$）的第 $j$ 行乘 $U_{jj}$。所以先算一次 $U$，第 $j$ 列的更新（所有行一起）是

$$
w_{j+1:} \leftarrow w_{j+1:} - \frac{w_j - \mathrm{quant}(w_j)}{U_{jj}}\, U_{j,\,j+1:}
$$

$H$ 的对角线另加平均值的 1% 作阻尼。校准数据是 128 段、每段 2048 个 token 的 C4 文本，按层的顺序量化，每层的输入取已经量化过的前几层的输出（§5）。论文在一张 A100（80 GB）上量化 `OPT-175B` 用 4.2 小时、`BLOOM-176B` 用 3.8 小时（表 2）。

**AWQ。** 输入通道 $j$ 的权重乘 $s_j$、激活除以 $s_j$，乘积不变：$(X \operatorname{diag}(s)^{-1})(W \operatorname{diag}(s))^\top = XW^\top$。论文的分析（§3.2）：放大一个权重通常不改变组里的最大值，scale 不变，舍入误差的期望也不变，除回 $s_j$ 以后这个通道的误差约为原来的 $1/s_j$；$s$ 太大时组里的最大值变了，别的通道的误差被放大（`OPT-6.7B` 上 $s = 2$ 最好，$s = 4$ 时有 21.2% 的通道 scale 变了，表 2）。所以按激活的平均大小 $\overline{|x_j|}$ 定 $s_j = \overline{|x_j|}^{\alpha}$，记 $\hat W(s) = Q(W \operatorname{diag}(s)) \operatorname{diag}(s)^{-1}$，搜一个指数：

$$
\alpha^\ast = \arg\min_{\alpha} \lVert XW^\top - X\hat W(s)^\top \rVert
$$

$\alpha$ 在 [0, 1] 里取 20 个点（§5.1）。$\operatorname{diag}(s)^{-1}$ 可以并进前一个算子，推理时不多花时间。论文还为权重搜截断的范围，所以它的 $\alpha = 0$ 不等于 RTN；本页的图和代码没有截断。AWQ 不做反向传播、不做重建，只统计激活的平均大小，论文据此说它对校准数据的分布不太敏感（§5.3）。哪些通道重要是论文的假设（「We hypothesize」）：激活大的输入通道更重要，实验里把按激活挑出的 1% 的通道留在 16 位，3 bit 的困惑度明显下降，按权重大小挑的和随机挑的差不多（表 1）。

<Callout type="warn">
图里的输出误差在校准用的同一批激活上算，GPTQ 正是按这批激活拟合的，所以图里它总是最小；换一批数据、换一个分布时不一定（见对比题里 AWQ 论文 §5.3 的实验）。只量化权重不减少乘法的计算量，batch 大、受算力限制时不加速，KV cache 也不变。
</Callout>

## 手撕

NumPy：`group_scales` 和 `quantize_rtn` 是对称的分组 RTN，`effective_bits` 算平均比特数，`gptq_quantize` 用 $H^{-1}$ 的上三角 Cholesky 因子逐列量化、补偿后面的列，`output_error` 算输出的相对误差，`awq_search_scale` 在网格上搜 $\alpha$；和本页的图是同一套规则。测试检查 RTN 的误差不超过半个 scale、每组最大的权重落在 $\pm q_{\max}$、比特数越多和组越小误差越小，$H$ 是对角阵时 GPTQ 就是 RTN、Cholesky 的写法和显式的 $H^{-1}$ 逐步消元结果相同、相关的输入上 GPTQ 的输出误差比 RTN 小，AWQ 的缩放不改变乘积、网格只有 $\alpha = 0$ 时就是 RTN、返回的是网格上输出误差最小的 $\alpha$，以及图里的读数。

<AnnotatedCode src="inference/weight_quantization.py" region="main" />
```

页面里的数（Design decision 5、9）：图的读数、`wquant-calc` 的字节数、`wquant-decode` 的强度 $3.9B$、`wquant-compare` 里每列的平均误差（0.036、0.052、0.037、0.011、0.044）按公式精确算出（计划作者算的，不是论文的数）。论文的数见「核对过的数字」：GPTQ 写 v2（表 3、表 5、表 6、表 7，3.24 倍是 3 bit、batch 1、1 张对 5 张 A100；v1 是 1.90 倍），RTN 在 `OPT-175B` 4 bit 上并不「还行」（10.54 对 8.34）；AWQ 写 v6（表 1、表 2、表 4、表 9，§4.1 的 310 ms 和 10 ms，§5.3 的 0.5 到 0.6 对 2.3 到 4.9），校准数据的条数论文没写，$\alpha = 0$ 因为截断不等于 RTN；SpQR 的「接近无损」要 4.63 到 4.71 bit。2026 年的 2607.27591、2610.28537、2611.11223 只在以「**追问」开头的段落里（D36），只看了摘要，2610.28537 以 v2 的摘要为准。

本页的对比题 `wquant-compare` 比的是图里拖得出来的设置（4 bit、每个输出通道一个 scale 时三种方法的读数，再加每 8 个一组、整个张量一个和 3 bit），是 Explorable 页的对比题，交给用户在这一批里一起看（Design decision 1、E12）。

- [ ] **Step 9: 词条**

`src/data/glossary.ts`，词条列表的末尾：

原文：

```ts
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

改成：

```ts
    {
      term: 'RTN',
      full: 'Round-To-Nearest',
      zh: '四舍五入量化',
      desc: '最简单的训练后量化：每组权重定一个 scale（非对称时再加一个 zero point），除以 scale 后四舍五入到最近的整数。不用校准数据；组里一个离群值就会把整组的 scale 撑大。',
      topic: 'weight-quantization',
    },
    {
      term: 'GPTQ',
      full: 'Accurate Post-Training Quantization for Generative Pre-trained Transformers',
      zh: '逐列补偿误差的权重量化',
      desc: '训练后的权重量化：用一小批校准数据算 Hessian H = 2XᵀX，所有行按同一个列的顺序逐列量化，每量化一列就按 H 的逆把误差补到还没量化的列上。全称取自论文标题，名字本身没有展开。',
      topic: 'weight-quantization',
    },
    {
      term: 'AWQ',
      full: 'Activation-aware Weight Quantization',
      zh: '按激活大小的权重量化',
      desc: '训练后的权重量化：统计校准数据里每个输入通道激活的平均大小，把激活大的通道的权重放大以后再量化、激活除以同样的倍数，乘积不变；放大的指数在网格上搜。',
      topic: 'weight-quantization',
    },
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

三个词条的 `zh`、`desc` 过了禁用词（「少…倍」等）。`GPTQ` 论文没有展开这个名字，`full` 写论文标题的后半句，`desc` 写明。

- [ ] **Step 10: prefill-decode 的半句**

`src/content/topics/inference/prefill-decode.mdx`，「推导」里引 2402.16363 的那一句的末尾（8a 页面，执行前要复核）：

原文：

```markdown
对长提示的 prefill 帮助不大。
```

改成：

```markdown
对长提示的 prefill 帮助不大（权重怎样压到 4 bit、为什么省的是读权重的时间，见「权重量化：GPTQ、AWQ 与 4 bit 权重」那一页）。
```

prefill-decode 的 `related` 不改：`tests/e2e/prefill-decode.spec.ts` 的 `#related a` 个数是 8c 改过的一行（D61 只锚 8c 页面的 `related:` 行和 README 清单），`updated` 不改。

- [ ] **Step 11: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/weight-quantization.spec.ts tests/e2e/prefill-decode.spec.ts tests/e2e/samples.spec.ts tests/e2e/home.spec.ts`
Expected：`74 page(s) built`；`170 passed`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 12: README**

`README.md`，联动 key 清单，在「mlp-backprop 的计算图节点」前面（8c 加的 medusa-eagle-mtp 一段后面）：

原文：

```markdown
mlp-backprop 的计算图节点
```

改成：

```markdown
weight-quantization 的 `bits`（有效比特数那一行和 `effective_bits` 的 return）、`scale`（分组的框、scale 个数那一行和 `group_scales` 里算 scale 的一行）、`round`（误差热力图、均方误差那一行和 `quantize_rtn` 里四舍五入的一行）、`out`（输出误差那一行和 `output_error` 的 return）、`gptq`（GPTQ 那一行和 `gptq_quantize` 里补偿后面的列的一行）、`awq`（激活的柱、AWQ 那一行和 `awq_search_scale` 里算放大倍数的一行）；mlp-backprop 的计算图节点
```

`README.md`，「现有的解法」，在 `coding/mlp_backprop.py` 前面（8c 加的 `inference/medusa_eagle_mtp.py` 后面）：

原文：

```markdown
、`coding/mlp_backprop.py`（NumPy
```

改成：

```markdown
、`inference/weight_quantization.py`（对称的分组 RTN、有效比特数、用 H⁻¹ 的上三角 Cholesky 因子逐列补偿误差的 GPTQ、输出的相对误差和在网格上搜指数的 AWQ，NumPy；测试检查每组的 scale 和整除的要求、RTN 的误差不超过半个 scale 且每组最大的权重落在 ±qmax、比特数越多和组越小误差越小、有效比特数、H 是对角阵时 GPTQ 就是 RTN、Cholesky 的写法和显式的 H⁻¹ 逐步消元给出同样的整数、相关的输入上 GPTQ 的输出误差比 RTN 小、AWQ 的缩放不改变乘积且网格只有 α = 0 时就是 RTN、AWQ 返回网格上输出误差最小的 α，以及 weight-quantization 的图的读数）、`coding/mlp_backprop.py`（NumPy
```

`pytest.ini` 不用改：这个解法不 import 别的目录。

- [ ] **Step 13: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  96 passed (96)`、`Tests  753 passed (753)`（本任务不加单元测试）；pytest `534 passed`；`74 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1001 passed`、`11 skipped`（本页的 spec 8 × 2 个，`samples.spec.ts` 按页面数多 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 99、对比 60、计算 55、开放 63、手撕 49，共 326 题。

Run: `grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色" src/content/topics/inference solutions/inference`
Expected：没有输出。

Run: `grep -nwE "FA2|FA3|IO|GEMM|GEMV|COW|DRAM|SM|TBT|ITL|EP|PD|SSD|LRU|RDMA|AFD|DP|PP|FSM|DFA|PDA|CFG|EOS|RAG|INT2|INT3|INT4|INT8|FP4|MXFP4|NVFP4|QAT|PTQ|MSE|TS" src/content/topics/inference/weight-quantization.mdx | grep -v "{ title:"`
Expected：没有输出（`INT4`、`INT8`、`FP4` 这几个 Task 4 才登记，本页不写；`TS` 写成 TypeScript）。

本页按 id 引用的论文都在 `papers` 里、`papers` 按 id 排好序，2026 年 6 月以后的 id 只出现在答案里：

```bash
f=src/content/topics/inference/weight-quantization.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
```

Expected：`weight-quantization.mdx [] [] True` 和 `[]`。本页答案里 2026 年 6 月以后的 id 只有 `wquant-below4` 两段追问里的 2610.28537、2611.11223、2607.27591（人工看一遍）。

- [ ] **Step 14: 量表格、公式和代码块**

`npm run build && npx astro preview --port 4399 --host 127.0.0.1`（另开一个终端），然后在仓库根目录就地运行（不要把脚本拷进仓库根目录）：

```bash
for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs inference/weight-quantization/; done
ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs inference/weight-quantization/ inference/prefill-decode/
```

Expected：1280 一行 `tables=[] displays=6 cut=0 minDisplaySlack=429`；390 一行 `pageOverflow=0 scrollingDisplays=0`；`pre-scroll` 的两个 `[1280]` 行都是 `scrollingPre=[] scrollingAc=[]`。390 上本页的 AnnotatedCode 和 prefill-decode 的 `pre`、AnnotatedCode 在自己的框里滚动，可以接受。演练时量到的六个公式的余量（1280 / 390，展开所有答案）：scale 626 / 216、GPTQ 的目标 573 / 163、补偿 $\delta$ 536 / 126、高斯消元 555 / 145、Cholesky 的更新 429 / 19、AWQ 的 $\alpha^\ast$ 484 / 74；答案里没有 display 公式。数字差几个像素没关系，余量是负的才要改。

- [ ] **Step 15: 人工看一遍**

预览还开着，打开 `http://127.0.0.1:4399/inference/weight-quantization/`。四种组合都看一遍（1280 亮、1280 暗、390 亮、390 暗），每种都悬停或点一次：
- 1280 宽：上面一排 32 根灰色的柱，第 6 根是主色、高出别的约 10 倍；中间 8 × 32 的灰色格子，第 21 列最深；下面的误差格子是警示色，每行一个黑框，从上往下第 3、4、8 行（scale 被第 21 列撑大的几行）颜色更深。列号 0、6、21、31 不压到格子，6 和 21 是主色。
- 把方法拖到 GPTQ：读数变成 $6.84 \times 10^{-3}$、4.0%，多出 GPTQ 那一行；拖到 AWQ：$\alpha = 0.45$、放大 2.24 倍，第 6 列的误差格子明显变淡。分组拖到「每 8 个」：每行 4 个黑框、读数 6.00、32 个 scale。
- 鼠标移到第 6 根柱上：柱子一起高亮，「手撕」里 `s = x_mean ** alpha` 一行也亮；移到误差格子上：误差热力图、均方误差那一行和 `q = np.clip(np.round(w / scale), -qmax, qmax)` 一起亮；移到「scale 一共 8 个」那一行：黑框加粗、代码里算 scale 的一行亮。
- `wquant-compare` 的题干以「对照本页「图示」一节，」开头，下面有「↑ 回看图示对比」。正文里 RTN、GPTQ、AWQ、TTFT、TPOT、BF16 之类有词表的弹出说明。
- 390 宽：图缩到屏宽，列号和标题不挤；滑块上下排；页面没有横向滚动，展开所有答案也没有。
- 暗色主题：主色的柱、警示色的误差格子、白色的黑框和读数里的数字都看得清。
- 模块页 `/inference/` 第十二张卡片写「5 道面试题 · 含手撕」；首页「推理优化」写「12 个知识点 · 63 题」，「手撕代码」写「55 个知识点 · 54 题」。prefill-decode 页「推导」里那一句后面多了指向本页的括号。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出（没停掉就按查到的 PID 停）。

- [ ] **Step 16: 提交**

```bash
git add solutions/inference/weight_quantization.py solutions/inference/test_weight_quantization.py tests/e2e/weight-quantization.spec.ts src/content/topics/inference/weight-quantization.mdx src/content/topics/inference/prefill-decode.mdx src/data/glossary.ts README.md
git commit -m "feat: weight-quantization topic, the twelfth page of the inference module, with symmetric group-wise round-to-nearest and its effective bits, why weight-only quantization speeds up small-batch decode and not prefill, GPTQ's column-by-column update from the inverse Hessian with its Cholesky form, GPTQ against AWQ on the figure and on real models, and below four bits, and RTN, GPTQ and AWQ in NumPy, tests and E2E; register RTN, GPTQ and AWQ; link it from prefill-decode"
```

---

### Task 3: activation-fp8-fp4 的对比图（`LowBitPanel`）

**推荐模型：** standard（E4M3、E2M1 的就近舍入要精确到恰在中间的情况；数和 Task 4 的 PyTorch 逐位相同）

**Files:**
- Create: `src/lib/low-bit.ts`、`src/components/viz/LowBitPanel.tsx`、`tests/unit/low-bit.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `lbp__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：Task 1 的 `roundHalfEven`（`src/lib/weight-quantization.ts`，正好一半取偶数）、`Board`（`framed={false}`）。页面里四个 `<LowBitPanel kind="int8|fp8|mxfp4|nvfp4" />` 放进 `Compare` 的 `ComparePanel`（Task 4），不带 `client:` 指令，静态渲染。
- Produces：
  - `src/lib/low-bit.ts`：玩具激活 `LB_N`（32）、`LB_OUT`（9，第 10 个）、`LB_OUT_VAL`（23）、`lbToy()`（$x_j = 1.2\,(2\,\mathrm{frac}((j+1)\varphi) - 1)$，第 10 个换成 23）；格式 `E4M3_MAX`（448）、`e4m3(v)`（就近舍入、尾数偶，次正规数间隔 $2^{-9}$，超过 448 截到 448）、`E2M1_GRID`（`[0, 0.5, 1, 1.5, 2, 3, 4, 6]`）、`e2m1(v)`（就近舍入、编码偶，超过 6 截到 6）、`avgBits(elemBits, scaleBits, block)`；量化 `quantInt8(x)`（scale = amax / 127）、`quantFp8(x)`（scale = amax / 448）、`quantMx(x, block = 32)`（$X = 2^{\lfloor \log_2 \mathrm{amax} \rfloor - 2}$）、`quantNv(x, block = 16)`（$s_{enc} = 6 \cdot 448 / \mathrm{amax}$，块 scale `e4m3(amax_b / 6 · s_enc)`），都返回 `LbQuant`（`xh`、`scales`：每块实际乘上去的 scale、`block`）；`LbKind`、`LB_KINDS`（`int8`、`fp8`、`mxfp4`、`nvfp4`）、`LB_SPEC`（`name`、`elem`：`int8` / `e4m3` / `e2m1`、`bits`：8、8、4.25、4.5、`share`：「这个 token 共用」「整个张量共用」「32 个共用」「16 个共用」、`quant`）、`LbResult`、`lbRun(kind)`（另有 `x`、`err`、`restErr`：离群值以外 31 个的平均误差、`zeros`：离群值以外变成 0 的个数、`outHat`）、`fmt3`（三位有效数字、去掉末尾的 0）；几何 `LB`（`W` 300、`H` 152、`X0` 30、`CELL` 8.25、`BAR_W` 5.5、零线 `ZERO_Y` 48、`UNIT` 17、截断 `CLIP` 2.3、离群值的柱在 `BREAK` 19 到 23 断开、括号 `BR_Y` 94、scale `SCALE_Y` 105、误差的底 `ERR_BASE` 146、`ERR_UNIT` 28、截断 `ERR_CLIP` 1.05）、`lbX(j)`、`lbY(v)`、`lbErrH(e)`。
  - `src/components/viz/LowBitPanel.tsx`：默认导出 `LowBitPanel({ kind })`。`div.lbp[data-lbp]`；SVG 里两条格线 `line.lbp__grid`（±2）、两条零线 `line.lbp__zero`、6 个轴上的字 `text.lbp__ax`（2、0、−2、1、0、「误差」）、31 根 `rect.lbp__bar` 加离群值断开的两段 `rect.lbp__bar.lbp__bar--out`、离群值的标注 `text.lbp__out[data-hl=elem]`（「23 → 24」）、短横 `g.lbp__q[data-hl=elem]`（31 条 `line.lbp__tick`，变成 0 的再加 `lbp__tick--zero`，各套一条 `line.lbp__hit`）、括号 `g.lbp__scale[data-hl="scale"]`（每块一条 `line.lbp__hit`、一条 `path.lbp__br` 和「16 个共用 scale 3.83」这样的字）、误差 `g.lbp__errs[data-hl="err"]`（一个 `rect.lbp__errhit` 和 32 个 `rect.lbp__err`）；读数 `div.lbp__read`：`p.lbp__row[data-hl="bits"]`（`b[data-v="bits"]`）、`[data-hl="scale"]`（`b[data-v="scale"]`，NVFP4 是「3.83、0.188」）、`[data-hl=elem]`（`b[data-v="out"]`）、`[data-hl="err"]`（`b[data-v="err"]`、`b[data-v="zeros"]`）。读屏的说明由读数拼成。
  - 联动 key：`int8`、`e4m3`、`e2m1`、`scale`、`err`、`bits`。Task 4 的维度表用 `bits`（「平均比特数」一列）和 `scale`（「scale 的粒度和格式」一列，关键列），`activation_fp8_fp4.py` 用 `int8`、`e4m3`、`e2m1`、`scale`、`bits`；`err` 只在图里。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/low-bit.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import LowBitPanel from '../../src/components/viz/LowBitPanel';
import {
  avgBits,
  e2m1,
  E2M1_GRID,
  e4m3,
  fmt3,
  LB,
  LB_KINDS,
  LB_OUT,
  LB_SPEC,
  lbErrH,
  lbRun,
  lbToy,
  lbY,
  quantMx,
  quantNv,
} from '../../src/lib/low-bit';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const html = (k: (typeof LB_KINDS)[number]) => renderToStaticMarkup(<LowBitPanel kind={k} />);
const v = (h: string, key: string) => h.match(new RegExp(`data-v="${key}">([^<]*)<`))?.[1];

describe('low-bit formats', () => {
  it('E4M3: three mantissa bits, ties to the even mantissa, the largest value 448, subnormals spaced 2^-9, saturating', () => {
    expect(e4m3(1.3)).toBe(1.25);
    expect(e4m3(0.3)).toBe(0.3125);
    // [16, 32) 的间隔是 2：17 恰在 16 和 18 中间取 16（尾数偶），19 恰在 18 和 20 中间取 20
    expect(e4m3(17)).toBe(16);
    expect(e4m3(19)).toBe(20);
    expect(e4m3(-22.38)).toBe(-22);
    expect(e4m3(448)).toBe(448);
    expect(e4m3(449)).toBe(448);
    // 464 恰在 448 和（表示不了的）480 中间，取尾数偶的 448；再大的截到 448
    expect(e4m3(464)).toBe(448);
    expect(e4m3(500)).toBe(448);
    expect(e4m3(-1e6)).toBe(-448);
    expect(e4m3(2 ** -9)).toBe(2 ** -9);
    expect(e4m3(3 * 2 ** -11)).toBe(2 ** -9);
    expect(e4m3(2 ** -10)).toBe(0);
    expect(e4m3(2 ** -6 - 2 ** -12)).toBe(2 ** -6);
    expect(e4m3(0)).toBe(0);
  });
  it('E2M1: the eight magnitudes 0 to 6, ties to the even code, saturating at 6', () => {
    expect(E2M1_GRID).toEqual([0, 0.5, 1, 1.5, 2, 3, 4, 6]);
    for (const g of E2M1_GRID) expect(e2m1(g)).toBe(g);
    expect([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5].map(e2m1)).toEqual([0, 1, 1, 2, 2, 4, 4]);
    expect([0.26, 0.74, 2.51, 4.9, 5.01, 5.75, 7, 100].map(e2m1)).toEqual([0.5, 0.5, 3, 4, 6, 6, 6, 6]);
    expect(e2m1(-2.6)).toBe(-3);
  });
  it('average bits: MXFP4 4.25, NVFP4 4.5; INT8 and FP8 count their scale as spread over the whole token or tensor', () => {
    expect(avgBits(4, 8, 32)).toBe(4.25);
    expect(avgBits(4, 8, 16)).toBe(4.5);
    expect(LB_KINDS.map((k) => LB_SPEC[k].bits)).toEqual([8, 8, 4.25, 4.5]);
  });
  it('MX scale is the largest power of two not above amax, divided by 4; scaled values above 6 clamp (OCP MX 6.3)', () => {
    // amax 7：X = 4 / 4 = 1，7 截到 6
    const r = quantMx([7, 1, 0.3, -0.2], 4);
    // −0.2 舍成 −0，加 0 变成 +0 再比
    expect({ ...r, xh: r.xh.map((x) => x + 0) }).toEqual({ xh: [6, 1, 0.5, 0], scales: [1], block: 4 });
    expect(quantMx([23, 1], 2).scales).toEqual([4]);
    expect(quantMx([4, 0.1], 2).scales).toEqual([1]);
    expect(quantMx([0.9, 0.1], 2).scales).toEqual([0.125]);
  });
  it('NVFP4: the block whose amax is the tensor amax gets block scale 448, and its amax comes back exactly', () => {
    const r = quantNv([12, 1, 0.5, -3, 0.6, 0.2, -0.1, 0.05], 4);
    const sEnc = (6 * 448) / 12;
    expect(r.scales[0]).toBeCloseTo(448 / sEnc, 12);
    expect(r.xh[0]).toBeCloseTo(12, 12);
    // 第二块 amax 0.6：0.1·224 = 22.4 转成 E4M3 是 22，scale = 22 / 224
    expect(r.scales[1]).toBeCloseTo(22 / sEnc, 12);
    expect(r.block).toBe(4);
  });
});

describe('low-bit toy', () => {
  it('the toy is 32 values within 1.2 except the tenth, 23', () => {
    const x = lbToy();
    expect(x).toHaveLength(32);
    expect(LB_OUT).toBe(9);
    expect(x[9]).toBe(23);
    expect(Math.max(...x.filter((_, i) => i !== 9).map(Math.abs))).toBeCloseTo(1.1489, 4);
    expect(x[0]).toBeCloseTo(0.28328, 5);
    expect(x[1]).toBeCloseTo(-0.63344, 5);
  });
  it('INT8 and FP8 keep the outlier; FP8 keeps the small values better because its steps grow with the value', () => {
    const a = lbRun('int8');
    expect(a.scales[0]).toBeCloseTo(23 / 127, 12);
    expect(a.outHat).toBeCloseTo(23, 12);
    expect(a.restErr).toBeCloseTo(0.04868, 5);
    expect(a.zeros).toBe(2);
    const b = lbRun('fp8');
    expect(b.scales[0]).toBeCloseTo(23 / 448, 12);
    expect(b.outHat).toBeCloseTo(23, 12);
    expect(b.restErr).toBeCloseTo(0.011494, 6);
    expect(b.zeros).toBe(0);
  });
  it('MXFP4: one power-of-two scale 4 for all 32, the outlier becomes 24 and 26 of the other 31 become 0', () => {
    const r = lbRun('mxfp4');
    expect(r.scales).toEqual([4]);
    expect(r.outHat).toBe(24);
    expect(r.restErr).toBeCloseTo(0.56233, 5);
    expect(r.zeros).toBe(26);
    expect(r.xh.filter((x, i) => i !== 9 && x !== 0).map(Math.abs)).toEqual([2, 2, 2, 2, 2]);
  });
  it('NVFP4: the block with the outlier gets scale 3.83 and loses its small values, the other block keeps them with scale 0.188', () => {
    const r = lbRun('nvfp4');
    expect(r.scales[0]).toBeCloseTo(23 / 6, 12);
    expect(r.scales[1]).toBeCloseTo((22 * 23) / 2688, 12);
    expect(r.outHat).toBeCloseTo(23, 12);
    expect(r.restErr).toBeCloseTo(0.2969, 4);
    expect(r.zeros).toBe(13);
    expect(r.xh.slice(16).filter((x) => x === 0)).toHaveLength(1);
    expect(r.restErr).toBeLessThan(lbRun('mxfp4').restErr);
  });
  it('three significant digits without trailing zeros', () => {
    expect([4, 23 / 127, 23 / 448, 23 / 6, (22 * 23) / 2688, 0.56233, 24].map(fmt3)).toEqual([
      '4',
      '0.181',
      '0.0513',
      '3.83',
      '0.188',
      '0.562',
      '24',
    ]);
  });
});

describe('LowBitPanel', () => {
  it('every panel: 32 value bars (the outlier drawn in two pieces), 31 ticks, 32 error bars, the axis, the readouts', () => {
    for (const k of LB_KINDS) {
      const h = html(k);
      expect(h).toContain(`data-lbp="${k}"`);
      expect(count(h, /class="lbp__bar"/g)).toBe(31);
      expect(count(h, /class="lbp__bar lbp__bar--out"/g)).toBe(2);
      expect(count(h, /class="lbp__tick( lbp__tick--zero)?"/g)).toBe(31);
      expect(count(h, /class="lbp__hit"/g)).toBe(31 + LB_SPEC[k].quant(lbToy()).scales.length);
      expect(count(h, /class="lbp__err"/g)).toBe(32);
      expect(count(h, /class="lbp__ax"/g)).toBe(6);
      expect(count(h, /data-hl="scale"/g)).toBe(2);
      expect(count(h, /data-hl="err"/g)).toBe(2);
      expect(count(h, /data-hl="bits"/g)).toBe(1);
      expect(count(h, new RegExp(`data-hl="${LB_SPEC[k].elem}"`, 'g'))).toBe(3);
      expect(h).toContain('误差');
    }
  });
  it('the elementwise key differs by format: INT8, E4M3, and E2M1 for both FP4 formats', () => {
    expect(LB_KINDS.map((k) => LB_SPEC[k].elem)).toEqual(['int8', 'e4m3', 'e2m1', 'e2m1']);
    expect(html('int8')).not.toContain('data-hl="e2m1"');
    expect(html('mxfp4')).not.toContain('data-hl="e4m3"');
  });
  it('ticks that became 0 are drawn in the warning colour: 2, 0, 26 and 13', () => {
    expect(LB_KINDS.map((k) => count(html(k), /lbp__tick--zero/g))).toEqual([2, 0, 26, 13]);
  });
  it('brackets: one for INT8, FP8 and MXFP4, two for NVFP4, each with what shares the scale', () => {
    expect(LB_KINDS.map((k) => count(html(k), /class="lbp__br"/g))).toEqual([1, 1, 1, 2]);
    expect(html('int8')).toContain('这个 token 共用 scale 0.181');
    expect(html('fp8')).toContain('整个张量共用 scale 0.0513');
    expect(html('mxfp4')).toContain('32 个共用 scale 4<');
    expect(html('nvfp4')).toContain('16 个共用 scale 3.83');
    expect(html('nvfp4')).toContain('16 个共用 scale 0.188');
  });
  it('readouts: average bits, scale, the outlier, the mean error of the other 31 and how many became 0', () => {
    const read = (k: (typeof LB_KINDS)[number]) => {
      const h = html(k);
      return ['bits', 'scale', 'out', 'err', 'zeros'].map((key) => v(h, key));
    };
    expect(read('int8')).toEqual(['8', '0.181', '23', '0.0487', '2']);
    expect(read('fp8')).toEqual(['8', '0.0513', '23', '0.0115', '0']);
    expect(read('mxfp4')).toEqual(['4.25', '4', '24', '0.562', '26']);
    expect(read('nvfp4')).toEqual(['4.5', '3.83、0.188', '23', '0.297', '13']);
    expect(html('mxfp4')).toContain('23 → 24');
    expect(html('nvfp4')).toContain('23 → 23');
  });
  it('error bars are clipped at 1.05, the largest error 1.0 is 28 high, and value bars stay inside the board', () => {
    const h = html('mxfp4');
    const hs = [...h.matchAll(/class="lbp__err" x="[^"]+" y="[^"]+" width="[^"]+" height="([^"]+)"/g)].map((m) => Number(m[1]));
    expect(hs).toHaveLength(32);
    expect(Math.max(...hs)).toBeCloseTo(28, 6);
    const ys = [...h.matchAll(/class="lbp__bar[^"]*" x="[^"]+" y="([^"]+)"/g)].map((m) => Number(m[1]));
    expect(Math.min(...ys)).toBeGreaterThanOrEqual(8);
    // 截断：误差 2 画成 1.05 高，值 23 画在 2.3 处
    expect(lbErrH(2)).toBeCloseTo(1.05 * 28, 9);
    expect(lbY(23)).toBeCloseTo(LB.ZERO_Y - 2.3 * 17, 9);
    expect(lbY(-23)).toBeCloseTo(LB.ZERO_Y + 2.3 * 17, 9);
  });
  it('the screen-reader label names the format, the shared scale, the outlier and the error', () => {
    expect(html('nvfp4')).toContain('aria-label="NVFP4：16 个共用 scale 3.83 和 0.188；离群值 23 量化成 23，其余 31 个值的平均误差 0.297，13 个变成 0"');
  });
});
```

期望的读数是计划作者用 NumPy 和 PyTorch 2.12 的 `torch.float8_e4m3fn` 另算的（Task 4 的 pytest 再对一遍）：INT8 scale 0.181、其余 31 个的平均误差 0.0487、2 个变成 0；FP8 0.0513、0.0115、0 个；MXFP4 4、离群值变成 24、0.562、26 个；NVFP4 3.83 和 0.188、离群值还是 23、0.297、13 个。玩具数据在 32 个值上离任何一个「恰在中间」都至少差 0.0023 个间隔（INT8 最近），float32 和 float64 算出来一样。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/low-bit.test.tsx`
Expected：`Test Files  1 failed (1)`，`Error: Cannot find module '../../src/components/viz/LowBitPanel'`（或 `../../src/lib/low-bit`）。

- [ ] **Step 3: 数据、格式和几何**

新建 `src/lib/low-bit.ts`：

```ts
/**
 * activation-fp8-fp4 页 Compare 面板的数据和几何（示意）：同一个 token 的 32 个激活值（第 10 个是离群值 23），
 * 分别量化成 INT8（这个 token 共用一个 scale）、FP8 E4M3（整个张量共用一个 scale）、MXFP4（32 个共用一个 2 的幂的 scale）
 * 和 NVFP4（16 个共用一个 E4M3 的 scale，再乘整个张量的一个 FP32 scale）。格式按 OCP MX v1.0、OCP FP8 和 2509.25149 附录 B。
 */
import { roundHalfEven } from './weight-quantization';

export const LB_N = 32;
/** 离群值的下标（第 10 个）和大小 */
export const LB_OUT = 9;
export const LB_OUT_VAL = 23;

/** 玩具激活：x_j = 1.2·(2·frac((j+1)·φ) − 1)，落在 ±1.2 以内、正负交错；第 10 个换成 23 */
export function lbToy(): number[] {
  const phi = (Math.sqrt(5) - 1) / 2;
  const x = Array.from({ length: LB_N }, (_, j) => {
    const t = (j + 1) * phi;
    return 1.2 * (2 * (t - Math.floor(t)) - 1);
  });
  x[LB_OUT] = LB_OUT_VAL;
  return x;
}

/** E4M3 的最大值、最小正规数和次正规数的间隔 */
export const E4M3_MAX = 448;
const E4M3_MIN_NORMAL = 2 ** -6;
const E4M3_SUB_STEP = 2 ** -9;

/**
 * 转成 FP8 E4M3 再转回来：就近舍入、恰在中间取尾数为偶数的一边；超过 448 的截到 448（OCP 的 SAT 模式）。
 * 正规数 [2^e, 2^(e+1)) 里间隔是 2^(e−3)（3 位尾数），比 2^-6 小的是次正规数，间隔固定 2^-9。
 */
export function e4m3(v: number): number {
  const a = Math.abs(v);
  if (a === 0) return 0;
  let step = E4M3_SUB_STEP;
  if (a >= E4M3_MIN_NORMAL) {
    let e = Math.floor(Math.log2(a));
    if (2 ** e > a) e -= 1;
    if (2 ** (e + 1) <= a) e += 1;
    step = 2 ** (e - 3);
  }
  const q = Math.min(roundHalfEven(a / step) * step, E4M3_MAX);
  return Math.sign(v) * q;
}

/** FP4 E2M1 能表示的非负值（1 位符号、2 位指数、1 位尾数）；下标就是去掉符号位的编码 */
export const E2M1_GRID = [0, 0.5, 1, 1.5, 2, 3, 4, 6];

/** 转成 FP4 E2M1 再转回来：就近舍入，恰在两个值中间取编码为偶数的那个（尾数位为 0），超过 6 的截到 6 */
export function e2m1(v: number): number {
  const a = Math.min(Math.abs(v), 6);
  let i = 0;
  while (i < E2M1_GRID.length - 1) {
    const mid = (E2M1_GRID[i] + E2M1_GRID[i + 1]) / 2;
    if (a < mid) break;
    if (a === mid) {
      if (i % 2 === 1) i += 1;
      break;
    }
    i += 1;
  }
  return Math.sign(v) * E2M1_GRID[i];
}

/** 平均每个值的比特数：元素的比特数加上 scale 的比特数摊到一个块的 block 个值上 */
export const avgBits = (elemBits: number, scaleBits: number, block: number): number => elemBits + scaleBits / block;

export type LbKind = 'int8' | 'fp8' | 'mxfp4' | 'nvfp4';
export const LB_KINDS: LbKind[] = ['int8', 'fp8', 'mxfp4', 'nvfp4'];

export interface LbQuant {
  /** 量化后再还原的值 */
  xh: number[];
  /** 每块一个实际乘上去的 scale（NVFP4 是 E4M3 的块 scale 除以整个张量的 s_enc） */
  scales: number[];
  /** 每块几个值 */
  block: number;
}

const amaxOf = (x: number[]): number => Math.max(...x.map(Math.abs));

/** INT8：这个 token 共用一个 scale = amax / 127，对称、就近舍入 */
export function quantInt8(x: number[]): LbQuant {
  const s = amaxOf(x) / 127;
  return { xh: x.map((v) => Math.max(-127, Math.min(127, roundHalfEven(v / s))) * s), scales: [s], block: x.length };
}

/** FP8 E4M3：整个张量共用一个 scale = amax / 448，把最大的值放到 448 */
export function quantFp8(x: number[]): LbQuant {
  const s = amaxOf(x) / E4M3_MAX;
  return { xh: x.map((v) => e4m3(v / s) * s), scales: [s], block: x.length };
}

/** MXFP4：每 block 个值一个 E8M0 scale X = 2^(⌊log2 amax⌋ − 2)（OCP MX §6.3，2 是 E2M1 最大值 6 的指数），元素 E2M1 */
export function quantMx(x: number[], block = 32): LbQuant {
  const xh: number[] = [];
  const scales: number[] = [];
  for (let b = 0; b < x.length; b += block) {
    const blk = x.slice(b, b + block);
    const amax = amaxOf(blk);
    const X = amax > 0 ? 2 ** (Math.floor(Math.log2(amax)) - 2) : 1;
    scales.push(X);
    for (const v of blk) xh.push(e2m1(v / X) * X);
  }
  return { xh, scales, block };
}

/**
 * NVFP4（2509.25149 附录 B）：整个张量的 s_enc = 6·448 / amax；每 block 个值的块 scale 先算 amax_b / 6，
 * 乘 s_enc 后转成 E4M3（就近舍入）；元素 q = e2m1(x·s_enc / s_b)，还原成 q·s_b / s_enc。
 */
export function quantNv(x: number[], block = 16): LbQuant {
  const sEnc = (6 * E4M3_MAX) / amaxOf(x);
  const xh: number[] = [];
  const scales: number[] = [];
  for (let b = 0; b < x.length; b += block) {
    const blk = x.slice(b, b + block);
    const sb = e4m3((amaxOf(blk) / 6) * sEnc);
    scales.push(sb / sEnc);
    for (const v of blk) xh.push((e2m1((v * sEnc) / sb) * sb) / sEnc);
  }
  return { xh, scales, block };
}

export interface LbSpec {
  /** 面板上的名字 */
  name: string;
  /** 元素舍入那一步的联动 key（和 activation_fp8_fp4.py 里对应的一行） */
  elem: 'int8' | 'e4m3' | 'e2m1';
  /** 平均每个值的比特数 */
  bits: number;
  /** 块的说明，画在括号下面 */
  share: string;
  quant: (x: number[]) => LbQuant;
}

export const LB_SPEC: Record<LbKind, LbSpec> = {
  int8: { name: 'INT8', elem: 'int8', bits: 8, share: '这个 token 共用', quant: quantInt8 },
  fp8: { name: 'FP8 E4M3', elem: 'e4m3', bits: 8, share: '整个张量共用', quant: quantFp8 },
  mxfp4: { name: 'MXFP4', elem: 'e2m1', bits: avgBits(4, 8, 32), share: '32 个共用', quant: (x) => quantMx(x, 32) },
  nvfp4: { name: 'NVFP4', elem: 'e2m1', bits: avgBits(4, 8, 16), share: '16 个共用', quant: (x) => quantNv(x, 16) },
};

export interface LbResult extends LbQuant {
  x: number[];
  /** 每个值的误差 |x − x̂| */
  err: number[];
  /** 离群值以外 31 个值的平均误差 */
  restErr: number;
  /** 离群值以外被量化成 0 的个数 */
  zeros: number;
  /** 离群值量化后的值 */
  outHat: number;
}

export function lbRun(kind: LbKind): LbResult {
  const x = lbToy();
  const q = LB_SPEC[kind].quant(x);
  const err = x.map((v, i) => Math.abs(v - q.xh[i]));
  const rest = err.filter((_, i) => i !== LB_OUT);
  return {
    ...q,
    x,
    err,
    restErr: rest.reduce((a, b) => a + b, 0) / rest.length,
    zeros: q.xh.filter((v, i) => i !== LB_OUT && v === 0).length,
    outHat: q.xh[LB_OUT],
  };
}

/** 三位有效数字，去掉末尾的 0：4 → '4'，0.18824 → '0.188' */
export const fmt3 = (v: number): string => String(Number(v.toPrecision(3)));

/** 面板几何（SVG 坐标） */
export const LB = {
  W: 300,
  H: 152,
  /** 第一个值的左边、每个值占的宽度、柱宽 */
  X0: 30,
  CELL: 8.25,
  BAR_W: 5.5,
  /** 值的零线、每 1.0 的高度、柱截断处的值 */
  ZERO_Y: 48,
  UNIT: 17,
  CLIP: 2.3,
  /** 离群值的柱在这两个 y 之间断开 */
  BREAK: [19, 23] as [number, number],
  /** 块的括号和它下面的 scale */
  BR_Y: 94,
  SCALE_Y: 105,
  /** 误差柱的底、每 1.0 误差的高度、截断处的误差 */
  ERR_BASE: 146,
  ERR_UNIT: 28,
  ERR_CLIP: 1.05,
};

/** 第 j 个值的柱的中心 x */
export const lbX = (j: number): number => LB.X0 + (j + 0.5) * LB.CELL;
/** 值 v 的 y（超过 ±CLIP 的截在 ±CLIP） */
export const lbY = (v: number): number => LB.ZERO_Y - Math.max(-LB.CLIP, Math.min(LB.CLIP, v)) * LB.UNIT;
/** 误差 e 的柱高（超过 ERR_CLIP 的截在 ERR_CLIP） */
export const lbErrH = (e: number): number => Math.min(e, LB.ERR_CLIP) * LB.ERR_UNIT;
```

格式按 OCP FP8（E4M3 最大 448、最小次正规数 $2^{-9}$、没有无穷）、OCP MX v1.0（块 32 个、E8M0 的 scale；E2M1 最大 6；§6.3 的 scale 取不超过 amax 的最大的 2 的幂再除以 4，缩放后超过 6 的截到 6）和 2509.25149 附录 B（NVFP4 的两级 scale，块 scale 转 E4M3 用就近舍入）。INT8 用这个 token 的一个 scale（Design decision 6：SmoothQuant 表 1 里按通道给激活定 scale 精度最好，但和 INT8 矩阵乘的 kernel 对不上）。E4M3 超过 448 截到 448 是 OCP 的 SAT 模式；PyTorch 的 `float8_e4m3fn` 直接转 500 得 NaN（OVF 模式），Task 4 的 Python 先 `clamp` 再转。

- [ ] **Step 4: 组件**

新建 `src/components/viz/LowBitPanel.tsx`：

```tsx
import { fmt3, LB, LB_N, LB_OUT, LB_OUT_VAL, LB_SPEC, lbErrH, lbRun, lbX, lbY, type LbKind } from '../../lib/low-bit';
import { Board } from './primitives/Board';

interface Props {
  kind: LbKind;
}

/**
 * activation-fp8-fp4 页 Compare 面板（静态）：同一个 token 的 32 个激活值（第 10 个是离群值 23，柱在中间断开）。
 * 上半是原来的值（灰柱）和量化后的值（主色短横，被量化成 0 的用警示色），中间是共用一个 scale 的块，下半是每个值的误差。
 * 联动 key：int8 / e4m3 / e2m1（量化后的短横、离群值的标注和读数 ↔ activation_fp8_fp4.py 里对元素舍入的一行）；
 * scale（块的括号和 scale ↔ 维度表「scale 的粒度和格式」一列）；err（误差柱和读数）；bits（读数 ↔「平均比特数」一列）。
 */
export default function LowBitPanel({ kind }: Props) {
  const s = LB_SPEC[kind];
  const r = lbRun(kind);
  const scales = r.scales.map(fmt3);
  const half = LB.BAR_W / 2;
  const right = LB.X0 + LB_N * LB.CELL;
  const xOut = lbX(LB_OUT);
  const errTop = LB.ERR_BASE - LB.ERR_CLIP * LB.ERR_UNIT;
  const label = `${s.name}：${s.share} scale ${scales.join(' 和 ')}；离群值 ${LB_OUT_VAL} 量化成 ${fmt3(r.outHat)}，其余 ${LB_N - 1} 个值的平均误差 ${fmt3(r.restErr)}，${r.zeros} 个变成 0`;
  return (
    <div className="lbp" data-lbp={kind}>
      <Board width={LB.W} height={LB.H} label={label} framed={false}>
        {[2, -2].map((g) => (
          <line key={g} className="lbp__grid" x1={LB.X0} y1={lbY(g)} x2={right} y2={lbY(g)} />
        ))}
        <line className="lbp__zero" x1={LB.X0} y1={LB.ZERO_Y} x2={right} y2={LB.ZERO_Y} />
        <line className="lbp__zero" x1={LB.X0} y1={LB.ERR_BASE} x2={right} y2={LB.ERR_BASE} />
        {[
          ['2', lbY(2)],
          ['0', LB.ZERO_Y],
          ['−2', lbY(-2)],
          ['1', LB.ERR_BASE - LB.ERR_UNIT],
          ['0', LB.ERR_BASE],
        ].map(([t, y], i) => (
          <text key={i} className="lbp__ax" x={LB.X0 - 4} y={Number(y) + 2.5} textAnchor="end">
            {t}
          </text>
        ))}
        <text className="lbp__ax" x={LB.X0 - 4} y={LB.ERR_BASE - LB.ERR_UNIT / 2 + 2.5} textAnchor="end">
          误差
        </text>
        {r.x.map((x, j) =>
          j === LB_OUT ? null : (
            <rect
              key={j}
              className="lbp__bar"
              x={lbX(j) - half}
              y={Math.min(lbY(x), LB.ZERO_Y)}
              width={LB.BAR_W}
              height={Math.abs(lbY(x) - LB.ZERO_Y)}
            />
          ),
        )}
        <rect className="lbp__bar lbp__bar--out" x={xOut - half} y={LB.BREAK[1]} width={LB.BAR_W} height={LB.ZERO_Y - LB.BREAK[1]} />
        <rect className="lbp__bar lbp__bar--out" x={xOut - half} y={lbY(LB_OUT_VAL)} width={LB.BAR_W} height={LB.BREAK[0] - lbY(LB_OUT_VAL)} />
        <text className="lbp__out" x={xOut + half + 3} y={lbY(LB_OUT_VAL) + 7} data-hl={s.elem}>
          {`${LB_OUT_VAL} → ${fmt3(r.outHat)}`}
        </text>
        <g className="lbp__q" data-hl={s.elem}>
          {r.xh.map((q, j) =>
            j === LB_OUT ? null : (
              <g key={j}>
                <line className="lbp__hit" x1={lbX(j) - 3.5} y1={lbY(q)} x2={lbX(j) + 3.5} y2={lbY(q)} />
                <line
                  className={q === 0 && r.x[j] !== 0 ? 'lbp__tick lbp__tick--zero' : 'lbp__tick'}
                  x1={lbX(j) - 3.5}
                  y1={lbY(q)}
                  x2={lbX(j) + 3.5}
                  y2={lbY(q)}
                />
              </g>
            ),
          )}
        </g>
        <g className="lbp__scale" data-hl="scale">
          {r.scales.map((sc, b) => {
            const x0 = LB.X0 + b * r.block * LB.CELL + 1;
            const x1 = LB.X0 + (b + 1) * r.block * LB.CELL - 1;
            return (
              <g key={b}>
                <line className="lbp__hit" x1={x0} y1={LB.BR_Y} x2={x1} y2={LB.BR_Y} />
                <path className="lbp__br" d={`M ${x0} ${LB.BR_Y - 3} V ${LB.BR_Y} H ${x1} V ${LB.BR_Y - 3}`} />
                <text x={(x0 + x1) / 2} y={LB.SCALE_Y} textAnchor="middle">
                  {`${s.share} scale ${fmt3(sc)}`}
                </text>
              </g>
            );
          })}
        </g>
        <g className="lbp__errs" data-hl="err">
          <rect className="lbp__errhit" x={LB.X0} y={errTop} width={right - LB.X0} height={LB.ERR_BASE - errTop} />
          {r.err.map((e, j) => (
            <rect key={j} className="lbp__err" x={lbX(j) - half} y={LB.ERR_BASE - lbErrH(e)} width={LB.BAR_W} height={lbErrH(e)} />
          ))}
        </g>
      </Board>
      <div className="lbp__read mono">
        <p className="lbp__row" data-hl="bits">
          {'平均每个值 '}
          <b data-v="bits">{String(s.bits)}</b>
          {' bit'}
        </p>
        <p className="lbp__row" data-hl="scale">
          {'scale '}
          <b data-v="scale">{scales.join('、')}</b>
        </p>
        <p className="lbp__row" data-hl={s.elem}>
          {`离群值 ${LB_OUT_VAL} → `}
          <b data-v="out">{fmt3(r.outHat)}</b>
        </p>
        <p className="lbp__row" data-hl="err">
          {`其余 ${LB_N - 1} 个的平均误差 `}
          <b data-v="err">{fmt3(r.restErr)}</b>
          {'，'}
          <b data-v="zeros">{String(r.zeros)}</b>
          {' 个变成 0'}
        </p>
      </div>
    </div>
  );
}
```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/low-bit.test.tsx`
Expected：`Tests  17 passed (17)`。

- [ ] **Step 6: 样式**

先确认前缀没人用过。Run: `grep -c 'lbp' src/styles/viz.css`，Expected：`0`（`lbx` 已经被 load-balance 的图用了）。

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- LowBitPanel（activation-fp8-fp4 的「图示」：同一个 token 的 32 个激活值量化成 INT8、FP8 E4M3、MXFP4、NVFP4） ---------- */
/* 四个面板排成 2 × 2，手机上一个一列；面板之间没有演变关系，不画箭头 */
.cmp:has(.lbp) .cmp__panels { grid-auto-flow: row; grid-template-columns: repeat(2, minmax(0, 1fr)); grid-auto-columns: auto; gap: 8px; }
.cmp:has(.lbp) .cmp__arrow { display: none; }
.lbp .viz-svg { max-width: 380px; margin: 4px auto 6px; }
.viz-svg .lbp__ax { font-size: 7.5px; fill: var(--text-2); }
.lbp__grid { stroke: var(--border); stroke-width: 0.6; }
.lbp__zero { stroke: var(--viz-muted); stroke-width: 0.8; }
/* 原来的值是灰柱，量化后的值是主色短横；被量化成 0 的短横和误差柱用警示色 */
.lbp__bar { fill: var(--viz-muted); }
.viz-svg .lbp__out { font-size: 8px; font-weight: 700; fill: var(--accent); }
.lbp__tick { stroke: var(--accent); stroke-width: 1.6; }
.lbp__tick--zero { stroke: var(--warn); }
.lbp__br { fill: none; stroke: var(--text-2); stroke-width: 1; }
.viz-svg .lbp__scale text { font-size: 8px; fill: var(--text); }
.lbp__err { fill: var(--warn); }
/* 短横和括号细，外面套一条 8px 的透明线接指针；误差一栏整条接指针。全局的 [data-hl-on] 规则会改描边，所以带上它再写一遍 */
.viz-svg .lbp__hit, .viz-svg [data-hl-on] .lbp__hit { fill: none; stroke: transparent; stroke-width: 8px; }
.viz-svg .lbp__errhit, .viz-svg [data-hl-on] .lbp__errhit { fill: transparent; stroke: none; }
/* 误差柱点亮时描边细一点，免得 FP8 那几根很矮的柱看起来变高 */
.viz-svg .lbp__errs[data-hl-on] .lbp__err { stroke-width: 1px; }
.lbp__read { margin: 2px 0 0; font-size: 0.75rem; line-height: 1.7; }
.lbp__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.lbp__read b { color: var(--accent); }
.lbp__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
@media (max-width: 600px) {
  .cmp:has(.lbp) .cmp__panels { grid-template-columns: minmax(0, 1fr); }
}
```

四个面板排法照 `dhx__` 一节（电脑上 2 × 2、手机上一列、不画箭头）。原来的值用 `--viz-muted`，量化后的短横用 `--accent`，变成 0 的短横和误差柱用 `--warn`；短横和括号细，套 8px 的透明线接指针，误差一栏整条接指针。本计划不加新的文字和背景组合，`tests/unit/contrast.test.ts` 不用改。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/low-bit.test.tsx`，看到失败后恢复（先 `cp src/lib/low-bit.ts .superpowers/sdd/8d-logs/low-bit.ts.bak`，看完 `cp` 回来，再 `cmp` 确认一样；第 14 条改的是 `LowBitPanel.tsx`，同样备份）：
1. E4M3 恰在中间总是进位：`const q = Math.min(roundHalfEven(a / step) * step, E4M3_MAX);` 改成 `const q = Math.min(Math.round(a / step) * step, E4M3_MAX);`：`1 failed`。
2. E4M3 不截到 448：同一行改成 `const q = roundHalfEven(a / step) * step;`：`1 failed`。
3. 尾数当成 2 位：`step = 2 ** (e - 3);` 改成 `step = 2 ** (e - 2);`：`7 failed`。
4. 次正规数的间隔写错：`const E4M3_SUB_STEP = 2 ** -9;` 改成 `const E4M3_SUB_STEP = 2 ** -10;`：`1 failed`。
5. E2M1 恰在中间总是进位：`      if (i % 2 === 1) i += 1;` 改成 `      i += 1;`：`1 failed`。
6. MX 的 scale 往上取（NVIDIA 的做法，不是 OCP §6.3）：`Math.floor(Math.log2(amax)) - 2` 改成 `Math.ceil(Math.log2(amax)) - 2`：`6 failed`。
7. MX 的 scale 少除一个 2：`Math.floor(Math.log2(amax)) - 2` 改成 `Math.floor(Math.log2(amax)) - 1`：`6 failed`。
8. NVFP4 的块 scale 不转 E4M3：`const sb = e4m3((amaxOf(blk) / 6) * sEnc);` 改成 `const sb = (amaxOf(blk) / 6) * sEnc;`：`5 failed`。
9. NVFP4 的块当成 32 个：`quant: (x) => quantNv(x, 16)` 改成 `quant: (x) => quantNv(x, 32)`：`5 failed`。
10. NVFP4 没有整个张量的 scale：`const sEnc = (6 * E4M3_MAX) / amaxOf(x);` 改成 `const sEnc = 1;`：`5 failed`。
11. INT8 除以 128：`const s = amaxOf(x) / 127;` 改成 `const s = amaxOf(x) / 128;`：`3 failed`。
12. 平均误差把离群值也算进去：`const rest = err.filter((_, i) => i !== LB_OUT);` 改成 `const rest = err;`：`5 failed`。
13. 平均比特数少算一半 scale：`elemBits + scaleBits / block;` 改成 `elemBits + scaleBits / block / 2;`：`2 failed`。
14. 变成 0 的短横按大小判断：`className={q === 0 && r.x[j] !== 0 ? 'lbp__tick lbp__tick--zero' : 'lbp__tick'}` 改成 `className={Math.abs(q) < 0.5 ? 'lbp__tick lbp__tick--zero' : 'lbp__tick'}`：`1 failed`。
15. 误差柱不截断：`Math.min(e, LB.ERR_CLIP) * LB.ERR_UNIT` 改成 `e * LB.ERR_UNIT`：`1 failed`。
16. 值只截上面：`Math.max(-LB.CLIP, Math.min(LB.CLIP, v)) * LB.UNIT` 改成 `Math.min(LB.CLIP, v) * LB.UNIT`：`1 failed`。

第 2、3、5、6、7、8、9、10、11、13 条在 Task 4 的 Python 一侧有对应的错误（Task 4 Step 5 的第 2、3、4、5、6、7、15、8、1、14 条），那边的测试也抓得住。

- [ ] **Step 8: README**

`README.md`，图组件清单，在 `MlpBackpropStepper` 那一条前面（Task 1 加的 `WeightQuantExplorer` 那一条后面）：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `LowBitPanel`（activation-fp8-fp4 的 Compare 面板，静态）：`<LowBitPanel kind="int8|fp8|mxfp4|nvfp4" />`，同一个 token 的 32 个激活值（x_j = 1.2·(2·frac((j+1)·φ) − 1)，第 10 个换成离群值 23，示意）分别量化成 INT8（这个 token 共用一个 scale = amax / 127）、FP8 E4M3（整个张量共用一个 scale = amax / 448，就近舍入、尾数偶，超过 448 的截到 448）、MXFP4（32 个共用一个 2 的幂的 scale 2^(⌊log2 amax⌋ − 2)，按 OCP MX v1.0 §6.3；元素 E2M1，恰在中间取编码偶的一边，超过 6 的截到 6）和 NVFP4（按 2509.25149 附录 B：整个张量的 s_enc = 6·448 / amax，每 16 个的块 scale 是 amax_b / 6 乘 s_enc 再转成 E4M3）。上半是原来的值（灰柱，离群值的柱在中间断开、截在 2.3）和量化后的值（主色短横，被量化成 0 的用警示色），中间是共用一个 scale 的块和 scale，下半是每个值的误差 |x − x̂|（警示色，截在 1.05）。读数：INT8 scale 0.181、其余 31 个的平均误差 0.0487、2 个变成 0；FP8 scale 0.0513、0.0115、0 个；MXFP4 scale 4、离群值变成 24、0.562、26 个；NVFP4 scale 3.83 和 0.188、0.297、13 个。联动 key：`int8` / `e4m3` / `e2m1`（量化后的短横、离群值的标注和那一行读数）、`scale`（块的括号和 scale、维度表「scale 的粒度和格式」一列）、`err`（误差柱和平均误差那一行）、`bits`（平均比特数那一行、维度表「平均比特数」一列）。数据和几何在 `src/lib/low-bit.ts`，和 `solutions/inference/activation_fp8_fp4.py` 是同一套规则；读数是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `lbp__` 一节。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  97 passed (97)`、`Tests  770 passed (770)`；pytest `534 passed`；`74 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1001 passed`、`11 skipped`（这个任务只加单元测试）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/low-bit.ts src/components/viz/LowBitPanel.tsx tests/unit/low-bit.test.tsx src/styles/viz.css README.md
git commit -m "feat: LowBitPanel for activation-fp8-fp4 (one token's thirty-two activations with one outlier of 23 quantized four ways: INT8 with one scale for the token, FP8 E4M3 with one scale for the tensor, MXFP4 with one power-of-two scale for the thirty-two and NVFP4 with an E4M3 scale for each sixteen and an FP32 scale for the tensor; the values, the quantized values with those that became zero, the shared scales and the error of each value, after OCP MX v1.0 and 2509.25149 appendix B)"
```

---

### Task 4: activation-fp8-fp4 知识点（PyTorch CPU 解法 + 页面 + E2E），inference 模块的第十三页；登记 `INT8`、`INT4`、`FP4`、`MXFP4`、`NVFP4`，`FP8` 指向本页；weight-quantization、flash-attention、train-inference-mismatch 指过来

**推荐模型：** standard（内容照抄；已有的页各加一句，`related` 各加一项）

**Files:**
- Create: `solutions/inference/activation_fp8_fp4.py`、`solutions/inference/test_activation_fp8_fp4.py`、`tests/e2e/activation-fp8-fp4.spec.ts`、`src/content/topics/inference/activation-fp8-fp4.mdx`
- Modify: `src/data/glossary.ts`（`FP8` 加 `topic`；`INT8`、`INT4`、`FP4`、`MXFP4`、`NVFP4`）、`src/content/topics/inference/weight-quantization.mdx`（Task 2 的页：`related`、半句）、`tests/e2e/weight-quantization.spec.ts`（`related` 的个数）、`src/content/topics/inference/flash-attention.mdx`（8a 的页：一句、`related`）、`tests/e2e/flash-attention.spec.ts`（`related` 的个数和清单，8a 的行）、`src/content/topics/alignment-rl/train-inference-mismatch.mdx`（一句、`related`，`related` 那一行是 8b 改过的）、`README.md`（联动 key、现有的解法）

**Interfaces:**
- Consumes：Task 3 的 `LowBitPanel`（`<LowBitPanel kind="int8|fp8|mxfp4|nvfp4" />`，不带 `client:` 指令，放进 `ComparePanel`）、它的联动 key `int8`、`e4m3`、`e2m1`、`scale`、`err`、`bits` 和读数；Task 2 的 weight-quantization 页（标题「权重量化：GPTQ、AWQ 与 4 bit 权重」、`related: []`、`wquant-decode` 里「大 batch 也想快」那一句）和它的 spec；`Compare`、`ComparePanel`、`AnnotatedCode`、`Callout`。
- Produces：
  - `smooth_quant_scales(x_absmax, w_absmax, alpha=0.5)`、`quant_int8(x, dim=-1)`、`fake_quant_fp8(x, scale=None)`、`e2m1(v)`、`fake_quant_mx(x, block=32)`、`fake_quant_nvfp4(x, block=16)`、`avg_bits(elem_bits, scale_bits, block)`、`quant_asym(x, bits, dim)`、`kivi_quant(k, v, bits=2, group=32)`（返回 `k_hat`、`v_hat`；`k`、`v` 的形状是（token 数, 维度），token 数要能被 `group` 整除），常量 `E4M3_MAX`、`E2M1_GRID`、`E2M1_MID`。只 import `torch`（CPU，float64 的张量），是 inference 模块第一个 import `torch` 的解法；后面的任务不 import 这个文件。
  - 页面 `inference/activation-fp8-fp4`（标题「激活量化与低精度格式：SmoothQuant、FP8、FP4 与 KV 量化」，`order: 13`），题目 id：`lowbit-why`（概念）、`lowbit-smooth`（手撕）、`lowbit-rotate`（概念）、`lowbit-compare`（对比）、`lowbit-kv`（计算）、`lowbit-kernel`（开放）。`related: [weight-quantization, flash-attention, train-inference-mismatch]`。
  - `@hl` 行：`scale`（`quant_int8`、`fake_quant_fp8`、`fake_quant_mx`、`fake_quant_nvfp4` 里算 scale 的 4 行）、`int8`（`quant_int8` 的 return）、`e4m3`（`fake_quant_fp8` 里转成 `float8_e4m3fn` 的一行）、`e2m1`（`e2m1` 里恰在中点取偶数的一行）、`bits`（`avg_bits` 的 return）。
  - 词条 `INT8`、`INT4`、`FP4`、`MXFP4`、`NVFP4` 的 `topic` 是 `activation-fp8-fp4`，`FP8` 也指向本页。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/inference/test_activation_fp8_fp4.py`：

```python
import math

import pytest
import torch

from activation_fp8_fp4 import (avg_bits, e2m1, fake_quant_fp8, fake_quant_mx, fake_quant_nvfp4, kivi_quant, quant_asym,
                                quant_int8, smooth_quant_scales)

PHI = (math.sqrt(5) - 1) / 2


def toy():
    """activation-fp8-fp4 页的图：一个 token 的 32 个激活值，x_j = 1.2·(2·frac((j+1)φ) − 1)，第 10 个换成 23"""
    t = (torch.arange(32, dtype=torch.float64) + 1) * PHI
    x = 1.2 * (2 * (t - torch.floor(t)) - 1)
    x[9] = 23.0
    return x


def outlier_layer(seed=0):
    """64 个 token、16 个输入通道（通道 5 的激活大 20 倍）、8 个输出通道"""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(64, 16, generator=g, dtype=torch.float64)
    x[:, 5] *= 20
    w = torch.randn(16, 8, generator=g, dtype=torch.float64) * 0.1
    return x, w


def rel(a, b):
    return (torch.linalg.norm(a - b) / torch.linalg.norm(b)).item()


def test_smoothing_keeps_the_product():
    x, w = outlier_layer()
    for alpha in (0.3, 0.5, 0.8):
        s = smooth_quant_scales(x.abs().amax(dim=0), w.abs().amax(dim=1), alpha)
        assert s.shape == (16,)
        # X 的第 j 列除以 s_j、W 的第 j 行乘 s_j
        torch.testing.assert_close((x / s) @ (s[:, None] * w), x @ w, rtol=1e-12, atol=1e-12)


def test_alpha_half_gives_both_sides_the_same_channel_max():
    x, w = outlier_layer()
    xa, wa = x.abs().amax(dim=0), w.abs().amax(dim=1)
    s = smooth_quant_scales(xa, wa, 0.5)
    torch.testing.assert_close((x / s).abs().amax(dim=0), (s[:, None] * w).abs().amax(dim=1), rtol=1e-12, atol=0)
    torch.testing.assert_close((x / s).abs().amax(dim=0), torch.sqrt(xa * wa), rtol=1e-12, atol=0)
    # α = 0 时 s = 1 / max|W_j|，权重每行的最大值都变成 1
    torch.testing.assert_close((smooth_quant_scales(xa, wa, 0.0)[:, None] * w).abs().amax(dim=1), torch.ones(16, dtype=torch.float64))


def test_smoothing_lowers_the_w8a8_error_with_an_outlier_channel():
    # W8A8：激活每个 token 一个 scale，权重每个输出通道（W 的每一列）一个 scale
    x, w = outlier_layer()
    plain = quant_int8(x, dim=-1) @ quant_int8(w, dim=0)
    s = smooth_quant_scales(x.abs().amax(dim=0), w.abs().amax(dim=1), 0.5)
    smooth = quant_int8(x / s, dim=-1) @ quant_int8(s[:, None] * w, dim=0)
    assert rel(smooth, x @ w) < 0.5 * rel(plain, x @ w)


def test_int8_error_is_at_most_half_a_step():
    x, _ = outlier_layer(3)
    for dim in (-1, 0):
        step = x.abs().amax(dim=dim, keepdim=True) / 127
        assert ((quant_int8(x, dim=dim) - x).abs() <= step / 2 + 1e-12).all()
    # 每行最大的那个值正好落在 ±127 格上
    torch.testing.assert_close(quant_int8(x, dim=-1).abs().amax(dim=-1), x.abs().amax(dim=-1), rtol=1e-12, atol=0)


def test_e4m3_rounding_and_saturation():
    one = torch.tensor(1.0, dtype=torch.float64)
    q = lambda v: fake_quant_fp8(torch.tensor([v], dtype=torch.float64), scale=one).item()
    assert [q(v) for v in (1.3, 0.3, 17.0, 19.0, 448.0, 449.0, 464.0, 500.0, -1e6)] == [1.25, 0.3125, 16.0, 20.0, 448.0, 448.0,
                                                                                          448.0, 448.0, -448.0]
    assert [q(v) for v in (2.0 ** -9, 3 * 2.0 ** -11, 2.0 ** -10)] == [2.0 ** -9, 2.0 ** -9, 0.0]
    # 不先截断：float8_e4m3fn 没有无穷，500 直接转成 NaN
    assert torch.tensor([500.0]).to(torch.float8_e4m3fn).float().isnan().all()
    # 默认的 scale 把最大的值放到 448，最大的值原样回来
    x = toy()
    assert fake_quant_fp8(x)[9].item() == pytest.approx(23.0, abs=1e-12)


def test_e2m1_ties_and_saturation():
    t = lambda vs: e2m1(torch.tensor(vs, dtype=torch.float64)).tolist()
    assert t([0, 0.5, 1, 1.5, 2, 3, 4, 6]) == [0, 0.5, 1, 1.5, 2, 3, 4, 6]
    assert t([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5]) == [0, 1, 1, 2, 2, 4, 4]
    assert t([0.26, 0.74, 2.51, 4.9, 5.01, 5.75, 7, 100]) == [0.5, 0.5, 3, 4, 6, 6, 6, 6]
    assert t([-2.6, -0.1]) == [-3, 0]


def test_mx_scale_is_a_power_of_two_and_clamps_above_six():
    # amax 7：X = 4 / 4 = 1，7 截到 6（OCP MX v1.0 §6.3）
    assert fake_quant_mx(torch.tensor([7.0, 1.0, 0.3, -0.2], dtype=torch.float64), block=4).tolist() == [6, 1, 0.5, 0]
    # 第一块 amax 23：X = 4，23 变成 24，1 / 4 恰在 0 和 0.5 中间取 0；第二块 amax 0.9：X = 1/8，0.9 缩放后 7.2，截到 6 变成 0.75
    x = torch.tensor([23.0, 1.0, 0.9, 0.1], dtype=torch.float64)
    assert fake_quant_mx(x, block=2).tolist() == [24, 0, 0.75, 0.125]


def test_nvfp4_block_with_the_tensor_amax_comes_back_exactly():
    x = torch.tensor([12, 1, 0.5, -3, 0.6, 0.2, -0.1, 0.05], dtype=torch.float64)
    xh = fake_quant_nvfp4(x, block=4)
    assert xh[0].item() == pytest.approx(12, abs=1e-12)
    # 第二块：0.6 / 6 · 224 = 22.4 转成 E4M3 是 22，scale = 22 / 224；0.6 缩放后是 6.11，截到 6
    assert xh[4].item() == pytest.approx(6 * 22 / 224, abs=1e-12)
    assert xh[5].item() == pytest.approx(2 * 22 / 224, abs=1e-12)


def test_average_bits():
    assert avg_bits(4, 8, 32) == 4.25
    assert avg_bits(4, 8, 16) == 4.5
    assert avg_bits(8, 32, 4096) == pytest.approx(8.0078125)


def test_the_readouts_of_the_figure():
    x = toy()
    rest = torch.ones(32, dtype=torch.bool)
    rest[9] = False

    def read(xh):
        e = (x - xh).abs()
        return round(xh[9].item(), 9), e[rest].mean().item(), int((xh[rest] == 0).sum())

    int8 = read(quant_int8(x[None, :], dim=-1)[0])
    fp8 = read(fake_quant_fp8(x))
    mx = read(fake_quant_mx(x))  # 默认每 32 个值一块
    nv = read(fake_quant_nvfp4(x))  # 默认每 16 个值一块
    assert int8[0] == 23 and int8[1] == pytest.approx(0.04868, abs=5e-6) and int8[2] == 2
    assert fp8[0] == 23 and fp8[1] == pytest.approx(0.011494, abs=5e-7) and fp8[2] == 0
    assert mx[0] == 24 and mx[1] == pytest.approx(0.56233, abs=5e-6) and mx[2] == 26
    assert nv[0] == 23 and nv[1] == pytest.approx(0.2969, abs=5e-5) and nv[2] == 13
    # 块小、scale 精细的 NVFP4 比 MXFP4 误差小
    assert nv[1] < mx[1]


def channel_outlier_keys(seed=1):
    """64 个 token、16 维的 key：通道 3 整体偏移 8，通道 11 大 10 倍；value 没有离群的通道"""
    g = torch.Generator().manual_seed(seed)
    k = torch.randn(64, 16, generator=g, dtype=torch.float64)
    k[:, 3] += 8
    k[:, 11] *= 10
    return k, torch.randn(64, 16, generator=g, dtype=torch.float64)


def test_kivi_per_channel_keys_beat_per_token_on_channel_outliers():
    k, v = channel_outlier_keys()
    normal = torch.ones(16, dtype=torch.bool)
    normal[3] = normal[11] = False
    for bits in (2, 4):
        k_hat, _ = kivi_quant(k, v, bits=bits, group=32)
        per_token = quant_asym(k, bits, dim=-1)
        assert rel(k_hat, k) < rel(per_token, k)
        # 按 token 量化时，每个 token 的范围由两个离群的通道撑大，其余 14 个通道几乎都落在同一格里
        assert rel(k_hat[:, normal], k[:, normal]) < 0.5 * rel(per_token[:, normal], k[:, normal])


def test_kivi_groups_and_error_bounds():
    k, v = channel_outlier_keys(2)
    k_hat, v_hat = kivi_quant(k, v, bits=2, group=32)
    assert k_hat.shape == k.shape and v_hat.shape == v.shape
    # K：每个通道里每 32 个 token 一组，组内的最小、最大值原样回来，误差不超过半格
    kg = k.reshape(2, 32, 16)
    step = (kg.amax(dim=1, keepdim=True) - kg.amin(dim=1, keepdim=True)) / 3
    assert ((k_hat.reshape(2, 32, 16) - kg).abs() <= step / 2 + 1e-12).all()
    torch.testing.assert_close(k_hat.reshape(2, 32, 16).amax(dim=1), kg.amax(dim=1), rtol=1e-12, atol=1e-12)
    # 2 bit 只有 4 个格点：每组最多 4 个不同的值
    for g in range(2):
        for c in range(16):
            assert len(set(k_hat.reshape(2, 32, 16)[g, :, c].round(decimals=9).tolist())) <= 4
    # V：每个 token 一组
    vstep = (v.amax(dim=-1, keepdim=True) - v.amin(dim=-1, keepdim=True)) / 3
    assert ((v_hat - v).abs() <= vstep / 2 + 1e-12).all()
    torch.testing.assert_close(v_hat.amin(dim=-1), v.amin(dim=-1), rtol=1e-12, atol=1e-12)
```

`toy()` 和 Task 3 的 `lbToy()` 是同一个公式，`test_the_readouts_of_the_figure` 的读数和 `tests/unit/low-bit.test.tsx` 里的一一对应（MXFP4、NVFP4 用默认的块大小，默认值写错也抓得住）。`outlier_layer` 是 64 个 token、16 个输入通道的激活（通道 5 大 20 倍）和 16 × 8 的权重；`channel_outlier_keys` 是 64 个 token、16 维的 key（通道 3 整体偏移 8、通道 11 大 10 倍）和没有离群通道的 value。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/inference/test_activation_fp8_fp4.py`
Expected：`1 error`，收集时 `ModuleNotFoundError: No module named 'activation_fp8_fp4'`。

- [ ] **Step 3: 实现**

新建 `solutions/inference/activation_fp8_fp4.py`：

```python
"""激活量化：SmoothQuant 的平滑因子、INT8 对称量化，FP8 E4M3、MXFP4、NVFP4 的模拟量化（量化再还原），KIVI 的 KV cache 量化。CPU 上的 PyTorch。"""

import torch

E4M3_MAX = 448.0
# FP4 E2M1 能表示的非负值，下标就是去掉符号位的编码；相邻两个值的中点
E2M1_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float64)
E2M1_MID = (E2M1_GRID[1:] + E2M1_GRID[:-1]) / 2


# @region:main
def smooth_quant_scales(x_absmax, w_absmax, alpha=0.5):
    # x_absmax[j]：校准集上激活第 j 列的最大绝对值；w_absmax[j]：权重第 j 行的最大绝对值
    # @step:1 SmoothQuant：X 的第 j 列除以 s_j、W 的第 j 行乘 s_j，XW 不变；α = 0.5 时这个通道两边的最大值相同
    return x_absmax ** alpha / w_absmax ** (1 - alpha)


def quant_int8(x, dim=-1):
    # @step:2 INT8 对称量化：dim=-1 时每个 token（每行）一个 scale，dim=0 时每列一个
    scale = x.abs().amax(dim=dim, keepdim=True) / 127  # @hl:scale
    return torch.clamp(torch.round(x / scale), -127, 127) * scale  # @hl:int8


def fake_quant_fp8(x, scale=None):
    # @step:3 FP8 E4M3：默认整个张量一个 scale，把最大的值放到 448；转成 float8_e4m3fn 再转回来
    if scale is None:
        scale = x.abs().max() / E4M3_MAX  # @hl:scale
    # ⚠️ float8_e4m3fn 没有无穷，超过 464 的数直接转成 NaN；scale 来自校准集时新的激活可能更大，先截到 ±448
    q = torch.clamp(x / scale, -E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)  # @hl:e4m3
    return q.to(x.dtype) * scale


def e2m1(v):
    # @step:4 FP4 E2M1 只有 8 个非负值：就近舍入，恰在两个值中间取编码为偶数的那个，超过 6 截到 6
    a = v.abs().clamp(max=6.0)
    mid = E2M1_MID.to(v.dtype)
    i = torch.searchsorted(mid, a)  # 比 a 小的中点个数
    tie = (i < 7) & (a == mid[i.clamp(max=6)])
    i = i + (tie & (i % 2 == 1)).long()  # @hl:e2m1
    return torch.sign(v) * E2M1_GRID.to(v.dtype)[i]


def fake_quant_mx(x, block=32):
    # @step:5 MXFP4：每 block 个值一个 E8M0（2 的幂）的 scale，X = 2^(⌊log2 amax⌋ − 2)，2 是 E2M1 最大值 6 的指数
    xb = x.reshape(-1, block)
    amax = xb.abs().amax(dim=1, keepdim=True)
    scale = torch.exp2(torch.floor(torch.log2(amax)) - 2)  # @hl:scale
    # 💡 OCP MX 没有规定 scale 怎么取，这是 §6.3 建议的做法；缩放后落在 6 和 8 之间的值截到 6，有的实现把 scale 往上取
    return (e2m1(xb / scale) * scale).reshape(x.shape)


def fake_quant_nvfp4(x, block=16):
    # @step:6 NVFP4：整个张量一个 FP32 的 s_enc = 6·448 / amax，让每块的 scale 落进 E4M3 的范围
    s_enc = 6 * E4M3_MAX / x.abs().max()
    xb = x.reshape(-1, block)
    # 每 block 个值一个 E4M3 的 scale：amax_b / 6 乘 s_enc，就近舍入成 E4M3
    amax_b = xb.abs().amax(dim=1, keepdim=True)
    s_b = (amax_b / 6 * s_enc).to(torch.float8_e4m3fn).to(x.dtype)  # @hl:scale
    return (e2m1(xb * s_enc / s_b) * s_b / s_enc).reshape(x.shape)


def avg_bits(elem_bits, scale_bits, block):
    # @step:7 平均每个值的比特数：MXFP4 是 4 + 8/32 = 4.25，NVFP4 是 4 + 8/16 = 4.5（另有整个张量一个 FP32）
    return elem_bits + scale_bits / block  # @hl:bits


def quant_asym(x, bits, dim):
    # 非对称量化：沿 dim 取最小、最大值，中间等分成 2^bits − 1 格
    lo = x.amin(dim=dim, keepdim=True)
    scale = (x.amax(dim=dim, keepdim=True) - lo) / (2 ** bits - 1)
    return torch.round((x - lo) / scale) * scale + lo


def kivi_quant(k, v, bits=2, group=32):
    # @step:8 KIVI：K 按通道量化（每个通道里每 group 个 token 一组），V 按 token 量化；k、v 的形状是（token 数，维度）
    T, d = k.shape
    k_hat = quant_asym(k.reshape(T // group, group, d), bits, dim=1).reshape(T, d)
    v_hat = quant_asym(v, bits, dim=-1)
    return k_hat, v_hat
# @endregion
```

和 Task 3 的 TS 一一对应。`torch.float8_e4m3fn` 的转换本身是就近舍入、尾数偶，超过 464 变成 NaN（计划作者在 PyTorch 2.12 的 CPU 上试过；CI 是 2.15.0），所以先 `clamp` 到 ±448，等于 `OCP` FP8 规范的饱和模式。`float4_e2m1fn_x2` 在 2.12 的 CPU 上不能从浮点数转过去，`E2M1` 用中点和 `torch.searchsorted` 自己写。

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm run test:py -- solutions/inference/test_activation_fp8_fp4.py`
Expected：`12 passed`。

Run: `npm run test:py`
Expected：`546 passed`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

先执行 `find solutions -name __pycache__ -prune -exec rm -rf {} +`。改之前 `cp solutions/inference/activation_fp8_fp4.py .superpowers/sdd/8d-logs/activation_fp8_fp4.py.bak`。每次只做一处改动（原文在文件里恰好出现一次），跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/inference/test_activation_fp8_fp4.py -o addopts=`，看完 `cp .superpowers/sdd/8d-logs/activation_fp8_fp4.py.bak solutions/inference/activation_fp8_fp4.py` 改回去：
1. INT8 除以 128：把 `keepdim=True) / 127  # @hl:scale` 改成 `keepdim=True) / 128  # @hl:scale`。Expected：`3 failed, 9 passed`（`test_int8_error_is_at_most_half_a_step`、`test_smoothing_lowers_the_w8a8_error_with_an_outlier_channel`、`test_the_readouts_of_the_figure`）。
2. FP8 转换前不截断：把 `q = torch.clamp(x / scale, -E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)` 改成 `q = (x / scale).to(torch.float8_e4m3fn)`。Expected：`1 failed, 11 passed`（`test_e4m3_rounding_and_saturation`）。
3. 用成 `E5M2`：把 `.to(torch.float8_e4m3fn)  # @hl:e4m3` 改成 `.to(torch.float8_e5m2)  # @hl:e4m3`。Expected：`2 failed, 10 passed`（`E4M3` 的舍入、读数）。
4. `E2M1` 恰在中点总是进位：把 `i = i + (tie & (i % 2 == 1)).long()` 改成 `i = i + tie.long()`。Expected：`2 failed, 10 passed`（`test_e2m1_ties_and_saturation`、`test_mx_scale_is_a_power_of_two_and_clamps_above_six`）。
5. MX 的 scale 往上取：把 `torch.exp2(torch.floor(torch.log2(amax)) - 2)` 改成 `torch.exp2(torch.ceil(torch.log2(amax)) - 2)`。Expected：`2 failed, 10 passed`（MX 的 scale、读数）。
6. MX 的 scale 少除一个 2：同一处改成 `torch.exp2(torch.floor(torch.log2(amax)) - 1)`。Expected：`2 failed, 10 passed`。
7. NVFP4 的块 scale 不转 `E4M3`：把 `s_b = (amax_b / 6 * s_enc).to(torch.float8_e4m3fn).to(x.dtype)` 改成 `s_b = amax_b / 6 * s_enc`。Expected：`2 failed, 10 passed`（`test_nvfp4_block_with_the_tensor_amax_comes_back_exactly`、读数）。
8. NVFP4 没有整个张量的 scale：把 `s_enc = 6 * E4M3_MAX / x.abs().max()` 改成 `s_enc = 1.0`。Expected：`2 failed, 10 passed`。
9. 平滑因子的分母用 $\alpha$：把 `return x_absmax ** alpha / w_absmax ** (1 - alpha)` 改成 `return x_absmax ** alpha / w_absmax ** alpha`。Expected：`1 failed, 11 passed`（`test_alpha_half_gives_both_sides_the_same_channel_max`）。
10. 平滑因子倒过来：同一处改成 `return w_absmax ** (1 - alpha) / x_absmax ** alpha`。Expected：`2 failed, 10 passed`（两边的最大值、`W8A8` 的误差）。
11. key 按 token 量化：把 `k_hat = quant_asym(k.reshape(T // group, group, d), bits, dim=1).reshape(T, d)` 改成 `k_hat = quant_asym(k, bits, dim=-1)`。Expected：`2 failed, 10 passed`（两个 `KIVI` 的测试）。
12. value 按通道量化：把 `v_hat = quant_asym(v, bits, dim=-1)` 改成 `v_hat = quant_asym(v, bits, dim=0)`。Expected：`1 failed, 11 passed`（`test_kivi_groups_and_error_bounds`）。
13. 非对称量化分成 $2^b$ 格：把 `/ (2 ** bits - 1)` 改成 `/ (2 ** bits)`。Expected：`1 failed, 11 passed`（`test_kivi_groups_and_error_bounds`：每组最多 4 个不同的值、误差不超过半格）。
14. 平均比特数少算一半 scale：把 `return elem_bits + scale_bits / block  # @hl:bits` 改成 `return elem_bits + scale_bits / block / 2  # @hl:bits`。Expected：`1 failed, 11 passed`（`test_average_bits`）。
15. NVFP4 的块默认 32 个：把 `def fake_quant_nvfp4(x, block=16):` 改成 `def fake_quant_nvfp4(x, block=32):`。Expected：`1 failed, 11 passed`（读数）。
16. MX 的块默认 16 个：把 `def fake_quant_mx(x, block=32):` 改成 `def fake_quant_mx(x, block=16):`。Expected：`1 failed, 11 passed`（读数）。

第 1、2、3、4、5、6、7、8、14、15 条和 Task 3 的 TS 一侧第 11、2、3、5、6、7、8、10、13、9 条是同一个错误，两边都抓得住。

恢复后 `cmp .superpowers/sdd/8d-logs/activation_fp8_fp4.py.bak solutions/inference/activation_fp8_fp4.py` 没有输出，再跑一次，`12 passed`。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/activation-fp8-fp4.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'inference/activation-fp8-fp4/';
const TITLE = '激活量化与低精度格式：SmoothQuant、FP8、FP4 与 KV 量化';
const CODE = 'figure.ac';
const NAMES = ['INT8', 'FP8 E4M3', 'MXFP4', 'NVFP4'];
const E2M1_LINE = 'i = i + (tie & (i % 2 == 1)).long()';
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

/**
 * 对准细线外面的透明命中线：取线段上 at 处的一点，往下挪 dy 个单位（在 1 到 1.6 宽的细线外、8 宽的命中线里）。
 * 先确认这一点上最上面的元素就是命中线，再悬停或点一下。
 */
async function pointAtHit(page: Page, hit: Locator, mobile: boolean, at: number, dy: number) {
  await hit.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  const xy = await hit.evaluate(
    (el, [t, d]) => {
      const l = el as SVGLineElement;
      const [x1, y1, x2, y2] = [l.x1.baseVal.value, l.y1.baseVal.value, l.x2.baseVal.value, l.y2.baseVal.value];
      const [x, y] = [x1 + (x2 - x1) * t, y1 + (y2 - y1) * t + d];
      const m = l.getScreenCTM()!;
      return { x: m.a * x + m.c * y + m.e, y: m.b * x + m.d * y + m.f };
    },
    [at, dy],
  );
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy)).toBe('lbp__hit');
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}

test('the four panels: the shared scales, the outlier, the values that became zero and the readouts', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const names = await page.locator('figure.cmp [data-cmp-panel]').evaluateAll((els) => els.map((el) => el.getAttribute('data-cmp-panel')));
  expect(names).toEqual(NAMES);
  const want = [
    // 平均比特数、scale、离群值量化成、其余 31 个的平均误差、变成 0 的个数、括号（共用一个 scale 的块）
    ['8', '0.181', '23', '0.0487', '2', 1],
    ['8', '0.0513', '23', '0.0115', '0', 1],
    ['4.25', '4', '24', '0.562', '26', 1],
    ['4.5', '3.83、0.188', '23', '0.297', '13', 2],
  ] as const;
  for (const [i, name] of NAMES.entries()) {
    const p = panel(page, name);
    const [bits, scale, out, err, zeros, blocks] = want[i];
    for (const [key, text] of Object.entries({ bits, scale, out, err, zeros })) await expect(p.locator(`[data-v="${key}"]`), `${name} ${key}`).toHaveText(text);
    await expect(p.locator('.lbp__tick'), name).toHaveCount(31);
    await expect(p.locator('.lbp__tick--zero'), name).toHaveCount(Number(zeros));
    await expect(p.locator('.lbp__err'), name).toHaveCount(32);
    await expect(p.locator('.lbp__bar--out'), name).toHaveCount(2);
    await expect(p.locator('.lbp__br'), name).toHaveCount(blocks);
    await expect(p.locator('.lbp__out'), name).toHaveText(`23 → ${out}`);
  }
  await expect(panel(page, 'INT8').locator('.lbp__scale text')).toHaveText(['这个 token 共用 scale 0.181']);
  await expect(panel(page, 'NVFP4').locator('.lbp__scale text')).toHaveText(['16 个共用 scale 3.83', '16 个共用 scale 0.188']);
  const table = page.locator('figure.cmp .cmp__table');
  await expect(table.locator('thead th')).toHaveText(['格式', '平均比特数', '元素的范围', 'scale 的粒度和格式', '硬件', '用途']);
  await expect(table.locator('tbody th')).toHaveText(NAMES);
  await expect(table.locator('tbody tr td:nth-of-type(1)')).toHaveText(['约 8', '约 8', '4.25', '4.5']);
  await expect(table.locator('tbody tr td:nth-of-type(4)')).toHaveText(['A100、H100', 'H100、B200', 'B200', 'B200']);
  expect(errors).toEqual([]);
});

test('pointing at a quantized value, a bracket, the errors or a readout lights the same thing in every panel, its column and its line of code', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  const cells = page.locator('figure.cmp .cmp__table [data-hl-on]');
  // MXFP4 量化后的短横：MXFP4 和 NVFP4 的短横、离群值的标注、读数，和 e2m1 舍入的那一行
  await pointAtHit(page, panel(page, 'MXFP4').locator('.lbp__q .lbp__hit').first(), mobile, 0.5, 3);
  await expect(page.locator('.lbp__q[data-hl-on]')).toHaveCount(2);
  await expect(page.locator('.lbp__out[data-hl-on]')).toHaveText(['23 → 24', '23 → 23']);
  await expect(page.locator('.lbp__row[data-hl-on] [data-v="out"]')).toHaveText(['24', '23']);
  await expect(lit).toContainText(E2M1_LINE);
  await expect(page.locator('[data-hl-on]')).toHaveCount(7);
  // 括号：4 个面板的 scale、4 行读数、维度表「scale 的粒度和格式」一列（表头和 4 格）、代码里算 scale 的 4 行
  await pointAtHit(page, panel(page, 'NVFP4').locator('.lbp__scale .lbp__hit').first(), mobile, 0.25, -3);
  await expect(page.locator('.lbp__scale[data-hl-on]')).toHaveCount(4);
  await expect(page.locator('.lbp__row[data-hl-on] [data-v="scale"]')).toHaveText(['0.181', '0.0513', '4', '3.83、0.188']);
  await expect(cells).toHaveCount(5);
  await expect(lit).toHaveCount(4);
  await expect(page.locator('[data-hl-on]')).toHaveCount(17);
  // 误差柱：4 个面板的误差、4 行读数；维度表和代码里没有
  await point(panel(page, 'INT8').locator('.lbp__errhit'), mobile);
  await expect(page.locator('.lbp__errs[data-hl-on]')).toHaveCount(4);
  await expect(page.locator('.lbp__row[data-hl-on] [data-v="err"]')).toHaveText(['0.0487', '0.0115', '0.562', '0.297']);
  await expect(cells).toHaveCount(0);
  await expect(page.locator('[data-hl-on]')).toHaveCount(8);
  // 平均比特数那一行读数：4 行读数、维度表「平均比特数」一列、avg_bits 的一行
  await point(panel(page, 'NVFP4').locator('.lbp__row[data-hl="bits"]'), mobile);
  await expect(page.locator('.lbp__row[data-hl-on] [data-v="bits"]')).toHaveText(['8', '8', '4.25', '4.5']);
  await expect(cells).toHaveCount(5);
  await expect(page.locator('[data-hl-on]')).toHaveCount(10);
  // INT8 和 FP8 的短横各自只点亮自己的面板、读数和代码里的一行
  for (const name of ['INT8', 'FP8 E4M3']) {
    await pointAtHit(page, panel(page, name).locator('.lbp__q .lbp__hit').first(), mobile, 0.5, 3);
    await expect(panel(page, name).locator('.lbp__q[data-hl-on]'), name).toHaveCount(1);
    await expect(lit, name).toHaveCount(1);
    await expect(page.locator('[data-hl-on]'), name).toHaveCount(4);
  }
});

test('the e2m1 line of the code lights the MXFP4 and NVFP4 values and nothing else', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const line = page.locator(`${CODE} .ac__ln[data-hl="e2m1"]`);
  await expect(line).toHaveCount(1);
  await expect(line).toContainText(E2M1_LINE);
  await line.scrollIntoViewIfNeeded();
  await point(line.locator('span').first(), mobile);
  await expect(page.locator('[data-lbp="mxfp4"] .lbp__q[data-hl-on], [data-lbp="nvfp4"] .lbp__q[data-hl-on]')).toHaveCount(2);
  await expect(page.locator('[data-hl-on]')).toHaveCount(7);
});

test('the code is SmoothQuant, the four formats and KIVI, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/inference/activation_fp8_fp4.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def smooth_quant_scales(x_absmax, w_absmax, alpha=0.5):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(9); // 8 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(8);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  for (const title of ['权重量化：GPTQ、AWQ 与 4 bit 权重', 'FlashAttention 1/2/3：分块、online softmax 与 split-KV', '训推不一致与修正']) {
    await expect(page.locator('.article'), title).toContainText(`「${title}」那一页`);
  }
});

test('the quantized values and the readouts keep the accent, the zeros and the errors the warning colour in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const accent = await tokenColor(page, '--accent');
  const warn = await tokenColor(page, '--warn');
  const p = panel(page, 'MXFP4');
  expect(await p.locator('.lbp__tick:not(.lbp__tick--zero)').first().evaluate((el) => getComputedStyle(el).stroke)).toBe(accent);
  expect(await p.locator('.lbp__tick--zero').first().evaluate((el) => getComputedStyle(el).stroke)).toBe(warn);
  expect(await p.locator('.lbp__err').first().evaluate((el) => getComputedStyle(el).fill)).toBe(warn);
  expect(await p.locator('.lbp__bar').first().evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--viz-muted'));
  expect(await p.locator('[data-v="err"]').evaluate((el) => getComputedStyle(el).color)).toBe(accent);
});

test('two by two on desktop and one column on mobile, with no arrows, and the labels fit their room', async ({ page }, info) => {
  await page.goto(URL);
  const b = await Promise.all(NAMES.map(async (n) => (await panel(page, n).locator('.cmp__panel').boundingBox())!));
  if (info.project.name === 'mobile') {
    for (let i = 1; i < 4; i++) expect(b[i].y, NAMES[i]).toBeGreaterThan(b[i - 1].y + b[i - 1].height - 1);
  } else {
    expect(Math.abs(b[1].y - b[0].y)).toBeLessThan(1);
    expect(Math.abs(b[3].y - b[2].y)).toBeLessThan(1);
    expect(Math.abs(b[2].x - b[0].x)).toBeLessThan(1);
    expect(b[2].y).toBeGreaterThan(b[0].y + b[0].height - 1);
  }
  for (const x of b) expect(Math.abs(x.width - b[0].width)).toBeLessThan(1);
  for (const arrow of await page.locator('figure.cmp .cmp__arrow').all()) await expect(arrow).toBeHidden();
  // 按实际渲染的字宽量（viewBox 宽 300）：scale 写在括号下面，左右各留 2；坐标轴的字在 x = 26 左边；离群值的标注到右边框为止
  const m = await page.locator('figure.cmp .cmp__panels').evaluate((root) => {
    const len = (t: Element) => (t as SVGTextContentElement).getComputedTextLength();
    const out: { label: string | null; len: number; room: number }[] = [];
    for (const p of root.querySelectorAll('[data-lbp]')) {
      const texts = [...p.querySelectorAll('.lbp__scale text')];
      for (const t of texts) out.push({ label: t.textContent, len: len(t), room: (32 / texts.length) * 8.25 - 2 - 4 });
      for (const t of p.querySelectorAll('.lbp__ax')) out.push({ label: t.textContent, len: len(t), room: 26 });
      for (const t of p.querySelectorAll('.lbp__out')) out.push({ label: t.textContent, len: len(t), room: 300 - Number(t.getAttribute('x')) });
    }
    return out;
  });
  expect(m.length).toBe(5 + 4 * 6 + 4);
  for (const x of m) expect(x.len, `"${x.label}"`).toBeLessThanOrEqual(x.room);
  await expectFiguresFit(page);
});

test('the glossary sends INT8, INT4, FP4, MXFP4, NVFP4 and FP8 here; weight-quantization, flash-attention and train-inference-mismatch point here and back', async ({ page }) => {
  await page.goto(URL);
  for (const id of ['#gl-int8', '#gl-int4', '#gl-fp4', '#gl-mxfp4', '#gl-nvfp4', '#gl-fp8']) {
    await expect(page.locator(id), id).toHaveCount(1);
    await expect(page.locator(`${id} .gl-pop__link`), id).toHaveCount(0); // 当前页就是详解
  }
  const others = ['inference/weight-quantization', 'inference/flash-attention', 'alignment-rl/train-inference-mismatch'];
  await expect(page.locator('#related a')).toHaveCount(others.length);
  for (const other of others) {
    await expect(page.locator(`#related a[href$="${other}/"]`), other).toHaveCount(1);
    await page.goto(`${other}/`);
    await expect(page.locator('#related a[href$="inference/activation-fp8-fp4/"]'), other).toHaveCount(1);
    await expect(page.locator('.article'), other).toContainText(`「${TITLE}」那一页`);
    if (other !== 'inference/weight-quantization') {
      await expect(page.locator('#gl-fp8 .gl-pop__link'), other).toHaveAttribute('href', /inference\/activation-fp8-fp4\/$/);
    }
    await page.goto(URL);
  }
});

test('the inference module lists activation-fp8-fp4 thirteenth, with code', async ({ page }) => {
  await page.goto('inference/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(11, 13)).toEqual(['weight-quantization', 'activation-fp8-fp4']);
  await expect(page.locator('article[data-topic="activation-fp8-fp4"]')).toContainText('6 道面试题 · 含手撕');
});
```

短横和括号外面各有一条 8 宽的透明命中线（Task 3），`pointAtHit` 对准命中线里、细线外的一点（短横往下 3 个单位，括号往上 3 个单位，在括号的 1/4 处），先确认这一点上最上面的元素是命中线。MXFP4 和 NVFP4 的元素都是 `E2M1`，共用 `e2m1`，所以指 MXFP4 的短横时两个面板一起亮；INT8、FP8 各自只亮自己。误差柱没有对应的列和代码行。

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/activation-fp8-fp4.spec.ts`
Expected：`74 page(s) built`；`16 failed`（页面还不存在；词表还没登记，构建不会因为 `topic` 不存在而失败）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 8: 写页面**

新建 `src/content/topics/inference/activation-fp8-fp4.mdx`：

```mdx
---
title: 激活量化与低精度格式：SmoothQuant、FP8、FP4 与 KV 量化
module: inference
order: 13
summary: '只量化权重省的是读权重的时间；prefill 和大 batch 时线性层受算力限制，要把激活也量化，让矩阵乘本身用低精度。激活难量化，是因为个别通道比别的大一个数量级：LLM.int8() 把这些通道留在 16 位算，SmoothQuant 把难度挪一部分给权重，做权重和激活都是 8 位整数的矩阵乘，QuaRot 用 Hadamard 旋转把离群值摊开，做到 4 bit。浮点格式的格点随数值变疏：FP8 整个张量一个 scale 就够；4 位的 MXFP4 每 32 个值共用一个 2 的幂的 scale，NVFP4 每 16 个值共用一个 FP8 的 scale，更准。KV cache 也能量化：key 按通道、value 按 token，可以压到 2 bit'
keyPoints:
  - '为什么要量化激活：只量化权重省的是读权重的时间，prefill 和大 batch 时线性层受算力限制，要让矩阵乘本身用 8 位或 4 位，权重和激活都得量化。难在离群值：模型到几十亿参数以后，个别隐藏维度在几乎所有层、大部分 token 上都比别的维度大 3 到 20 倍，而且总是那几个维度（LLM.int8()，2208.07339）'
  - 'scale 只能放在外面两维：$Y = XW$ 的整数矩阵乘里，scale 只能按 token（$X$ 的行）和输出通道（$W$ 的列）给，才能提到求和外面；按输入通道给激活定 scale 精度最好，却提不出来（2211.10438 §3）。LLM.int8() 把含离群值的维度拆出来用 16 位算；SmoothQuant 把输入通道 $j$ 的激活除以 $s_j$、权重乘 $s_j$，$s_j = \max|X_j|^{\alpha} / \max|W_j|^{1-\alpha}$，乘积不变，权重和激活都量化成 8 位整数'
  - '旋转：对任何正交矩阵 $Q$，$XW = (XQ)(Q^\top W)$。乘 Hadamard 矩阵把一个很大的分量摊到所有维度上，最大值降下来。QuaRot（2404.00456）把能并进权重的旋转并进去、其余几个在线算，权重、激活和 KV cache 都是 4 bit 时 `Llama-2-70B` 的 WikiText-2 困惑度从 3.32 升到 3.79；SpinQuant（2405.16406）把并进权重的两个旋转换成学出来的'
  - '浮点格式：FP8 的 `E4M3`（4 位指数、3 位尾数，最大 448，最小的次正规数 $2^{-9}$）给权重和激活，`E5M2`（最大 57344）范围大、精度低，原本给梯度（2209.05433）。FP4 的 `E2M1` 非负值只有 0、0.5、1、1.5、2、3、4、6，要配块 scale：MXFP4 每 32 个值共用一个 2 的幂，平均 4.25 bit；NVFP4 每 16 个值共用一个 `E4M3`，整个张量再乘一个 FP32，平均 4.5 bit。Hopper 和 Blackwell 有 FP8 的 Tensor Core，FP4 要 Blackwell'
  - 'KV cache：`KIVI`（2402.02750）测得 key 里个别通道一直很大，按通道量化（每个通道里每 32 个 token 一组）；value 没有离群的通道，按 token 量化；最近的最多 128 个 token 留在 16 位，做到 2 bit。按通道量化的 key 只能先反量化再算；比特数减半也不等于 decode 快一倍，每个值都要解包、乘 scale，指令数可能先成为瓶颈'
stats:
  - { value: "4.25 / 4.5 bit", label: "MXFP4 每 32 个值、NVFP4 每 16 个值共用一个 8 位的 scale，平均每个值占的比特数；NVFP4 另有整个张量一个 32 位的 scale" }
  - { value: "448", label: "FP8 里 4 位指数、3 位尾数的格式能表示的最大值；超过的数转换时截到 448，或者变成 NaN，看转换的模式" }
  - { value: "1.56 倍", label: "SmoothQuant 论文：权重和激活都是 8 位整数（每个张量一个静态的 scale），在 FasterTransformer 里用一张 A100 跑 130 亿、300 亿参数模型的 prefill，最多比它的 16 位实现快 1.56 倍；论文没写 batch" }
questions:
  - id: lowbit-why
    type: 概念
    q: 为什么激活比权重难量化？离群值有什么特点？为什么不直接给激活的每个通道一个 scale？只量化权重在什么时候不够？
    a: |
      **只量化权重什么时候不够。** decode、batch 小时线性层受显存带宽限制，4 bit 权重省下读权重的时间就够了（见「权重量化：GPTQ、AWQ 与 4 bit 权重」那一页）。prefill 一次过很多 token，decode 的 batch 大时也一样，线性层受算力限制，时间由矩阵乘本身决定；要更快，矩阵乘就得用 8 位或 4 位的 Tensor Core，权重和激活都要量化（`W8A8`、`W4A4`）。

      **离群值。** LLM.int8()（2208.07339）发现，模型变大以后，个别隐藏维度上的激活比别的维度大 3 到 20 倍（表 4 的说明；别的维度大多在 ±3.5 以内）。它们很有规律：67 亿参数的模型里，每段 2048 个 token 约有 15 万个离群值，却只落在 6 个隐藏维度上。按参数量看，它们在 60 亿到 67 亿参数之间突然出现在所有层、约 75% 的 token 上；按困惑度看是逐渐出现的，论文认为参数量只是因素之一。这几个维度不能丢：去掉它们，困惑度上升 600% 到 1000%，随机去掉 7 个维度只升 0.1%。

      **scale 被撑大。** 每个 token 一个 scale 时，scale 由离群值决定，其余维度只剩很粗的格点。本页的图里一个 token 的 32 个值有一个 23，其余都在 ±1.2 以内：INT8 的 scale 是 $23/127 \approx 0.181$，其余 31 个值的平均误差 0.0487，有 2 个变成了 0。

      **为什么不按通道给激活定 scale。** 精度上这是对的：SmoothQuant 论文表 1（`OPT-175B`，模拟量化，四个零样本任务的平均准确率）里 16 位 71.6%，激活每个张量一个 scale 32.3%、每个 token 一个 31.7%、每个通道一个 71.4%。但整数矩阵乘 $Y_{tk} = \sum_j X_{tj}W_{jk}$ 里，scale 只有按 $t$（token）和 $k$（输出通道）给时才能提到求和外面，乘在整数的结果上；按输入通道 $j$ 给的 scale 在求和里面，每一项都要先乘回去，整数矩阵乘就用不上了（2211.10438 §3）。权重可以每个输出通道一个 scale，所以难的是激活。

      **激活还是动态的。** 权重离线量化，可以慢慢搜；激活随输入变，scale 要么在线算（每个 token 多一次求最大值），要么在校准集上离线定好（静态），新的输入超出范围时只能截断。

      **追问：换成浮点格式能解决吗？** 部分能。浮点的格点按 2 的幂分段，相对精度在很宽的范围里大致不变：图里 FP8 `E4M3` 整个张量一个 scale，其余 31 个值的平均误差 0.0115，没有值变成 0。4 位时格点太少，还要靠小块的 scale（见本页的对比题）。
  - id: lowbit-smooth
    type: 手撕
    q: 用 PyTorch（CPU）实现 SmoothQuant 的平滑因子并验证 $XW$ 不变；再实现 INT8 对称量化，FP8 `E4M3`、MXFP4、NVFP4 的模拟量化（量化再还原），和 `KIVI` 式的 KV cache 量化。$\alpha$ 怎么选？怎样测试？
    a: |
      **平滑。** 输入通道 $j$ 的激活（$X$ 的第 $j$ 列）除以 $s_j$、权重的第 $j$ 行乘 $s_j$，$Y = (X\operatorname{diag}(s)^{-1})(\operatorname{diag}(s)W) = XW$，$s_j = \max|X_j|^{\alpha} / \max|W_j|^{1-\alpha}$（2211.10438 式 (4)，$\max|X_j|$ 在校准集上统计）。平滑以后这个通道激活的最大值是 $\max|X_j|^{1-\alpha}\max|W_j|^{1-\alpha}$，权重那一行的最大值是 $\max|X_j|^{\alpha}\max|W_j|^{\alpha}$；$\alpha = 0.5$ 时两边相同，都是 $\sqrt{\max|X_j|\max|W_j|}$。例如激活最大 100、权重最大 1 的通道，$s_j = 10$，两边的最大值都变成 10。$\operatorname{diag}(s)^{-1}$ 可以并进前一层（LayerNorm 或上一个线性层）的参数，推理时不多花时间。

      **$\alpha$ 怎么选。** $\alpha$ 越大，越多的难度挪到权重上。论文说 `OPT` 和 `BLOOM` 全系用 0.5，离群值多（约 30%）的 `GLM-130B` 用 0.75（§5.1）；`LLaMA` 和 `Llama-2` 用 0.8 到 0.9，`Mistral-7B`、`Mixtral-8x7B` 用 0.8（表 6、表 7），在 Pile 验证集的一小份上做网格搜索。`OPT-175B` 上 $\alpha$ 小于 0.4 时激活难量化，大于 0.6 时权重难量化（§5.5）。平滑因子和静态的 scale 用 Pile 里随机的 512 句校准。

      **实现（本页「手撕」一节的代码）。**

      - `quant_int8`：scale 是最大的绝对值除以 127，`torch.round` 四舍五入（恰在中间取偶数），截到 ±127 再乘回去；`dim=-1` 时每个 token 一个 scale。
      - `fake_quant_fp8`：除以 scale 以后先截到 ±448，再转成 `torch.float8_e4m3fn`、转回来。不截断时，这个类型没有无穷，超过 464 的数直接变成 NaN；先截断等于规范里饱和的转换。
      - `e2m1`：`E2M1` 的 8 个非负值两两之间取中点，用 `torch.searchsorted` 找落在哪一段；恰在中点时取编码为偶数（尾数位为 0）的那个，超过 6 截到 6。PyTorch 有 `float4_e2m1fn_x2` 这个类型，计划作者在 PyTorch 2.12 的 CPU 上试过，不能直接从浮点数转过去，所以自己写。
      - `fake_quant_mx`：每 32 个值一个 scale $X = 2^{\lfloor \log_2 \mathrm{amax} \rfloor - 2}$（2 是 `E2M1` 最大值 6 的指数）。
      - `fake_quant_nvfp4`：整个张量 $s_{enc} = 6 \cdot 448 / \mathrm{amax}$，每 16 个值的块 scale 是 $\mathrm{amax}_b / 6 \cdot s_{enc}$ 转成 `E4M3`（就近舍入），元素是 $\mathrm{e2m1}(x\, s_{enc} / s_b)$，还原时乘 $s_b / s_{enc}$（2509.25149 附录 B）。
      - `kivi_quant`：非对称量化，每组的最小值和最大值之间等分成 $2^b - 1$ 格；key 在每个通道里每 32 个 token 一组，value 每个 token 一组。

      **容易错的地方。**

      - 方向：激活除以 $s$、权重乘 $s$；$s$ 按输入通道，是 $X$ 的列、$W$ 的行。
      - FP8 转换前忘了截断，得到 NaN；scale 来自校准集时尤其容易超出。
      - `E2M1` 的中点不等距（0.25、0.75、1.25、1.75、2.5、3.5、5），恰在中点时 2.5 取 2、3.5 取 4、5 取 4。
      - MXFP4 的 scale 往下取 2 的幂，缩放后块里最大的值落在 4 到 8 之间，超过 6 的截到 6；也有实现往上取，避免截断（2509.25149 附录 B.4），两种的误差不一样。
      - NVFP4 的块 scale 转 `E4M3` 时可能往下舍入，块里最大的值缩放后略超过 6，要截断：本页的图里第二块就是这样，$1.149 / 0.188 \approx 6.10$。

      **怎么测。**

      - 平滑前后 $XW$ 在 float64 下相同（取三个 $\alpha$）；$\alpha = 0.5$ 时每个通道两边的最大值相同，都等于 $\sqrt{\max|X_j|\max|W_j|}$。
      - 有一个通道大 20 倍时，平滑后 `W8A8` 的输出误差不到平滑前的一半。
      - INT8 的误差不超过半格。FP8：1.3 变成 1.25，17 变成 16、19 变成 20（恰在中间取尾数为偶数的），448、449、464 都变成 448，500 截到 448，不截断直接转是 NaN。
      - `E2M1` 恰在中点的 7 个值；MXFP4 的块最大值是 7 时 scale 是 1，7 截到 6。
      - 图里的读数和图的 TypeScript 实现一致：NVFP4 其余 31 个值的平均误差 0.297，MXFP4 是 0.562。平均比特数 4.25、4.5。
      - 通道 3 整体偏移、通道 11 大 10 倍的玩具 key 上，按通道量化比按 token 准，其余 14 个通道上误差不到一半；2 bit 时每组最多 4 个不同的值。
  - id: lowbit-rotate
    type: 概念
    q: 为什么乘一个正交矩阵能消除激活的离群值？QuaRot 把旋转放在哪里，哪些能并进权重、哪些要在线算？SpinQuant 改了什么？代价是什么？
    a: |
      **为什么能。** 对任何正交矩阵 $Q$（$QQ^\top = I$），$XW = (XQ)(Q^\top W)$，结果不变。旋转保持每个 token 的长度 $\lVert xQ \rVert_2 = \lVert x \rVert_2$，但把它重新分到各个维度上。$n$ 维的 Hadamard 矩阵除以 $\sqrt n$ 是正交的，元素都是 $\pm 1/\sqrt n$；一个 token 只有第 $j$ 维很大时，乘它以后每一维都约为 $\pm x_j/\sqrt n$ 加上其余分量的混合，最大值约为原来的 $1/\sqrt n$。量化看的是最大值，最大值降下来，scale 就小了。Hadamard 矩阵还能用快速变换在 $O(n \log n)$ 里乘。

      **QuaRot（2404.00456）把旋转放在哪。**

      - **残差流上**：随机化的 Hadamard（大小等于隐藏维度），写进残差流的权重右乘 $Q$、读残差流的权重左乘 $Q^\top$，离线并进权重。RMSNorm 的缩放先并进后面的权重，剩下的归一化只除以长度，和旋转可以交换。
      - **在线做**：`down_proj` 的输入（SwiGLU 的输出不经过残差流，没有可以并进去的前一层）做一次 FP32 的 Hadamard；attention 的 `out_proj` 的输入只在线做跨 head 的那一部分，head 内的部分并进 $W_v$；RoPE 以后 Q、K 上再按 head 做一次，为了把 KV cache 也量化成 4 bit。论文说每层只要一次半 Hadamard 变换，另加 Q、K 上的那一次。
      - **量化**：权重用 GPTQ（每个输出通道一个 scale，对称），激活每个 token 一个 scale（对称，在线四舍五入，截到最大值的 0.9），KV cache 非对称、每 128 个一组。`Llama-2-70B` 的 WikiText-2 困惑度从 3.32 升到 3.79（v2 表 1；v1 摘要写的 0.29 和它自己的表对不上），6 个零样本任务的平均从 77.07 降到 75.98；权重和激活每 128 个一组时是 3.61。

      **代价。** 在线的 Hadamard 要额外的 kernel；残差流本身还是 16 位，只量化矩阵乘的输入。速度：`Llama-2-70B` 的一个 transformer 块在一张 `RTX 3090` 上、序列 2048 时，prefill 最多比 16 位快 3.33 倍（表 16，batch 32）。

      **SpinQuant（2405.16406）。** 随机的 Hadamard 效果因模型差别很大：`Mistral-7B` 上权重、激活和 KV 都 4 bit 时，换成学出来的旋转，零样本平均从 52.4 升到 68.6（表 2）。SpinQuant 把残差流上的 $R_1$ 和 head 内的 $R_2$ 当参数，在正交矩阵的流形上用 Cayley 方法做梯度下降（800 条 WikiText-2 样本、100 步，目标是激活量化以后、权重还是 16 位的网络的交叉熵），学完再用 GPTQ 量化权重；在线的两个仍然是固定的 Hadamard。`LLaMA-2 7B` 权重、激活和 KV 都 4 bit 时，8 个零样本任务平均 64.0，16 位是 66.9，差 2.9 个点（表 1）。只用并进权重的 $R_1$、$R_2$、不做在线旋转的版本完全不用改 kernel。
  - id: lowbit-compare
    type: 对比
    q: 对照本页「图示」一节，比较同一个 token 的 32 个激活值量化成 INT8、FP8 `E4M3`、MXFP4、NVFP4 时的 scale、离群值、其余 31 个值的平均误差和变成 0 的个数。为什么 FP8 比 INT8 准，NVFP4 比 MXFP4 准？平均比特数、硬件和用途各是什么？
    a: |
      **图上的数（玩具激活，示意）。**

      - **INT8。** 这个 token 共用 scale $23/127 \approx 0.181$，格点等距；离群值正好落在 127 上，其余 31 个值的平均误差 0.0487，绝对值不到半格（约 0.09）的 2 个变成 0。
      - **FP8 `E4M3`。** 整个张量共用 scale $23/448 \approx 0.0513$；缩放后落在 $[2^e, 2^{e+1})$ 里的值间隔是 $2^{e-3}$，正规数的相对误差不超过 $2^{-4}$。平均误差 0.0115，没有值变成 0。小的值落在格点更密的区间，所以比等距的 INT8 准；离群值越大，差别越明显。
      - **MXFP4。** 32 个值共用一个 2 的幂 $X = 2^{\lfloor \log_2 23 \rfloor - 2} = 4$，`E2M1` 的格点乘 4 以后是 0、2、4、6、8、12、16、24。23 缩放后是 5.75，取最近的 6，变成 24；其余值缩放后都不到 0.29，只有 5 个超过中点 0.25、变成 ±2，26 个变成 0，平均误差 0.562。
      - **NVFP4。** 两块各 16 个值。离群值在第一块：块 scale $23/6 \cdot s_{enc} = 448$ 正好能用 `E4M3` 表示，实际乘上去的是 $23/6 \approx 3.83$，23 原样回来；这一块其余 15 个值缩放后都不到 0.3，12 个变成 0。第二块的最大值 1.149，块 scale 22.38 舍入成 `E4M3` 的 22，实际是 $0.188$，这一块的值基本保住了，只有 0.016 变成 0。平均误差 0.297，共 13 个变成 0。

      **为什么 NVFP4 比 MXFP4 准。** 2509.25149 §2 列了三处：块小（16 对 32），离群值只影响它所在的一块；块 scale 是 `E4M3`，不必是 2 的幂，块里最大的值能正好放到 6；整个张量再乘一个 FP32 的 scale，块 scale 的范围才放得进 `E4M3`。MXFP4 的 scale 往下取 2 的幂时，缩放后块里最大的值在 4 到 8 之间，超过 6 的截掉（图里 23 变成 24 是往上舍入，误差 1）；往上取时最大的值落在 3 到 6 之间，最坏时 ±4、±6 都用不上（附录 B.4）。图里的差别主要来自第一条：第二块不受离群值影响。

      **平均比特数。** MXFP4 $4 + 8/32 = 4.25$；NVFP4 $4 + 8/16 = 4.5$，整个张量的 FP32 可以忽略。INT8、FP8 的 scale 摊到一整行或整个张量上，接近 8 bit。

      **硬件。** INT8 的 Tensor Core A100、H100 都有；FP8 的 Tensor Core Hopper 和 Blackwell 有；FP4、MXFP4、NVFP4 要 Blackwell 的第五代 Tensor Core，硬件按块处理 scale（Nvidia 2025 年 6 月介绍 NVFP4 的博客）。Hopper 上的 FP4 只能用来存，读进来以后转成更高的精度再算。

      **用途。** INT8：`W8A8` 的线性层（SmoothQuant）。FP8：`E4M3` 给权重和激活，训练和推理的矩阵乘都用，也用来存 KV cache；`E5M2` 原本给梯度（2209.05433 §3）。MXFP4、NVFP4：4 位的权重和激活；NVFP4 也用来预训练，2509.25149 用它训练了一个 120 亿参数的 Mamba 和 Transformer 混合模型、10 万亿 token，约 16% 的线性层留在 BF16。

      **真实模型上的精度。** 微缩放格式的论文（2310.10537）在 `LLaMA-7B` 上直接转换、不校准：WikiText-2 困惑度 FP32 是 9.49，权重 MXFP4、激活 `MXFP8` 时 11.48，权重和激活都是 MXFP4 时 27.20。Nvidia 的博客说 `DeepSeek-R1-0528` 从 FP8 训练后量化成 NVFP4，图里各项评测的分数（取整的百分点）变化在 1 个点左右，没写量化的设置。2603.08747 只用模拟量化、只看 WikiText-2 困惑度（`Qwen2.5` 的 0.5B、7B、14B）：MLP 的 up 和 down 投影对 FP4 最敏感，attention 的投影最不敏感，MXFP4 比 NVFP4 敏感。

      **追问：MXFP4 和 NVFP4 选哪个，旋转对两者一样有用吗？** 2026 年 11 月的 2611.32873（只看了摘要）在六个模型和 `MXFP6`、MXFP4、NVFP4 三种格式上系统地改 Hadamard 旋转的粒度、量化算法和 scale 的取法，结论是有效的做法依赖格式：MXFP4 从旋转和误差修正的量化算法里获益很多，NVFP4 从旋转里获益较小，作者认为这和它更细的 scale 已经吸收了块内的变化相符；给 MXFP4 加一个整个张量的 scale 并不提高平均准确率，作者据此认为问题在 2 的幂的块 scale；`MXFP6` 的激活配 MXFP4 的权重找回了 4 bit 的大部分损失，在 `Llama-3.1-8B` 上达到或超过他们自己的 BF16 基线。
  - id: lowbit-kv
    type: 计算
    q: '`Llama-2-7B`（32 层、隐藏维度 4096、32 个 KV head）一个 token 的 KV cache 用 16 位、FP8 和 2 bit（每 32 个值一组，每组一个 16 位的 scale 和一个 16 位的 zero point）各占多少字节？batch 64、每个请求 4096 个 token 时一共多少？`KIVI` 为什么 key 按通道量化、value 按 token 量化？'
    a: |
      **一个 token。** 每层的 K、V 各 4096 个值，32 层共 $2 \times 32 \times 4096 = 262{,}144$ 个。16 位是 524,288 字节（512 KiB）。FP8 是 262,144 字节，scale 每层每个张量一个，可以忽略。2 bit：值本身 65,536 字节；每 32 个值一组共 8192 组，每组 4 字节的 scale 和 zero point，共 32,768 字节；合计 98,304 字节，平均每个值 $2 + 32/32 = 3$ bit，是 16 位的 3/16。

      **batch 64、每个 4096 个 token。** 一共 262,144 个 token：16 位 $2^{19} \times 2^{18} = 2^{37}$ 字节，即 128 GiB；FP8 64 GiB；2 bit 24 GiB。`Llama-2-7B` 的权重 16 位约 13.5 GB，这时 KV cache 远大于权重，decode 每一步都要把它读一遍（这是推算）。

      **为什么 key 按通道。** `KIVI`（2402.02750）测得 key 里个别通道一直很大，和激活的离群值一样固定在通道上；value 没有明显的离群通道。按通道量化，离群通道的误差只留在它自己的通道里；按 token 量化时，每个 token 的范围都被这几个通道撑大。`Llama-2-13B`、2 bit、每 32 个一组时，key 按通道量化的相对误差 4.55，按 token 13.67；attention 分数的误差 9.60 对 47.00（表 2）。

      **为什么 value 按 token。** 论文的解释是 attention 很稀疏，输出主要是几个重要 token 的 value 的组合；按 token 量化把误差限制在每个 token 内，别的 token 的误差不影响重要的 token。value 按通道量化时自身的重建误差反而更小（3.73 对 4.57），但 attention 输出的误差大得多（49.89 对 3.55）。这是实测的结果，不是定理；计算用的 kernel（SageAttention 系列）因为矩阵乘的轴，把 value 按通道量化。

      **最近的 token 留在 16 位。** key 按通道分组要凑够 32 个 token，最近的最多 128 个 token 留在 16 位，凑满一批再量化；论文说这个窗口对数学推理这类难的生成任务很重要：`Llama-2-7B` 的 `GSM8K`，16 位 13.50，全部量化成 2 bit 5.76，`KIVI` 12.74（表 3）。效率只在 `Llama-2-7B`、一张 A100 上测：同样的显存下 batch 最多大 4 倍，吞吐高 2.35 到 3.47 倍（ShareGPT 合成的负载，平均提示 161、输出 338 个 token）。

      **追问：比特数减半，decode 的 kernel 就快一倍吗？** 不一定。2 bit、4 bit 的 KV 读的字节是 16 位的几分之一，但每个值都要解包、乘 scale、加 zero point 才能进 Tensor Core，指令发射可能先成为瓶颈。2026 年 11 月的 `FOSCAR`（2611.09722，只看了摘要）说现有的 2 bit 融合 kernel 在 H100、B200 上只用到显存峰值带宽的 31%、15% 以下；它把 scale 和 zero point 折到另一个操作数或输出上，H100 上 `INT2`、INT4 比 TensorRT-LLM 的 FP8 kernel 快 2.03、1.71 倍（kernel 的几何平均），B200 上 INT4 和 TensorRT-LLM 的 NVFP4 一样快（1.00 倍）。2611.30027（单作者，只看了摘要，以 v3 为准）说 H200 满带宽时每字节只能发射约 7 条线程指令，vLLM 的 4 bit kernel 用了 2 到 6 倍；把指令数压到预算附近以后，比找到的最快的 FP8 kernel 快 1.10 到 1.48 倍（11 个形状，每个形状取最好的切分数），增益只在 decode 为主的服务里；12 万 token 时它的 4 bit cache 比 BF16 的 KV 低 15 个点，和 vLLM 默认的 FP8 差不多。
  - id: lowbit-kernel
    type: 开放
    q: attention 里的两个矩阵乘也能用低精度吗？SageAttention 系列各量化了什么，为什么 K 要先减去均值？FP4 用来训练时又要注意什么？
    a: |
      **scale 放在哪。** $S = QK^\top$ 求和的是 head 维，Q、K 都只能按 token（或按几个 token 一块）给 scale；$O = \tilde P V$ 求和的是 key 的位置，$\tilde P$ 按行、V 按通道给 scale。所以 `KIVI` 那种按通道量化的 key 只是存储格式，算之前要先反量化。FlashAttention-3 的 FP8 做法见「FlashAttention 1/2/3：分块、online softmax 与 split-KV」那一页。

      **SageAttention（2410.02367）。** $QK^\top$ 用 INT8（Q、K 按块量化），$\tilde PV$ 默认留在 FP16，用 FP16 累加。K 的每个通道上有一个所有 token 共有的大偏移，先减去 K 在 token 方向的均值 $\bar k$：$q(k_i - \bar k)^\top = qk_i^\top - q\bar k^\top$，后一项对同一行的所有 key 一样，softmax 以后不变，减完以后 K 的范围小得多。论文说在 `RTX 4090` 上平均比 FlashAttention-2 快约 2 倍（摘要写 2.1 倍）。不用 SmoothQuant，是因为 Q 也有离群值，没法把难度挪过去。

      **SageAttention2（2411.10958）。** Q、K 降到 INT4，按线程的粒度给 scale（和 Tensor Core 指令里每个线程拿到的数对齐），Q 也减去块内的均值，差的那一项用一次矩阵乘向量补回来；$\tilde P$ 和 V 用 FP8 `E4M3`（$\tilde P$ 用静态的 scale 1/448，V 按通道），FP8 矩阵乘的累加精度不够，分两级累加。`RTX 4090` 上约是 FlashAttention-2 的 3 倍。

      **SageAttention3（2505.11594）。** Blackwell 上 $QK^\top$ 和 $\tilde PV$ 都用 NVFP4（每 16 个值一个 `E4M3` 的 scale）；论文选它而不用 MXFP4，因为 attention 里 NVFP4 准得多。`RTX 5090` 上每秒约 1038 万亿次运算，FlashAttention-2 是 214，约 4.85 倍。它还做了 8 位的训练用 attention，微调时和 BF16 一样，预训练时收敛变慢。

      **FP4 训练。** 2509.25149（Nvidia）用 NVFP4 预训练 120 亿参数的 Mamba 和 Transformer 混合模型、10 万亿 token，损失和下游任务接近 FP8 的基线。它的配方：约 16% 的线性层留在 BF16（大多在网络的最后）；只对 wgrad 矩阵乘的输入做 16 × 16 的随机 Hadamard 变换；权重按 16 × 16 的二维块定 scale，前向和反向用同一份量化的权重；梯度用随机舍入，权重和激活用就近舍入。8B 的模型、1 万亿 token 时，MXFP4 要多训 36% 的 token 才赶上 NVFP4 的损失。论文只讲方法，没有测训练的速度。2502.20586 用 MXFP4 训练时只在反向传播里用（前向是 BF16），靠随机舍入得到无偏的梯度、随机 Hadamard 变换压住方差；它当时没有 FP4 的硬件，报的反向传播加速（比 FP8 快 30% 以上）是用 A100 上的 INT4 kernel 估的。RL 的 rollout 用 FP8 或 FP4、训练用 BF16 时，两边给同一个 token 的概率差得更多，见「训推不一致与修正」那一页。
related: [weight-quantization, flash-attention, train-inference-mismatch]
papers:
  - { title: "NVIDIA Hopper Architecture In-Depth", url: "https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/", year: 2022 }
  - { title: "LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale", arxiv: "2208.07339", year: 2022 }
  - { title: "FP8 Formats for Deep Learning", arxiv: "2209.05433", year: 2022 }
  - { title: "SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models", arxiv: "2211.10438", year: 2022 }
  - { title: "OCP Microscaling Formats (MX) Specification Version 1.0", url: "https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf", year: 2023 }
  - { title: "Microscaling Data Formats for Deep Learning", arxiv: "2310.10537", year: 2023 }
  - { title: "KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache", arxiv: "2402.02750", year: 2024 }
  - { title: "QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs", arxiv: "2404.00456", year: 2024 }
  - { title: "SpinQuant: LLM quantization with learned rotations", arxiv: "2405.16406", year: 2024 }
  - { title: "SageAttention: Accurate 8-Bit Attention for Plug-and-play Inference Acceleration", arxiv: "2410.02367", year: 2024 }
  - { title: "SageAttention2: Efficient Attention with Thorough Outlier Smoothing and Per-thread INT4 Quantization", arxiv: "2411.10958", year: 2024 }
  - { title: "Training LLMs with MXFP4", arxiv: "2502.20586", year: 2025 }
  - { title: "SageAttention3: Microscaling FP4 Attention for Inference and An Exploration of 8-Bit Training", arxiv: "2505.11594", year: 2025 }
  - { title: "Introducing NVFP4 for Efficient and Accurate Low-Precision Inference", url: "https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/", year: 2025 }
  - { title: "Pretraining Large Language Models with NVFP4", arxiv: "2509.25149", year: 2025 }
  - { title: "Diagnosing FP4 inference: a layer-wise and block-wise sensitivity analysis of NVFP4 and MXFP4", arxiv: "2603.08747", year: 2026 }
  - { title: "FOSCAR: Accelerating Decode Attention over 2- and 4-Bit KV Caches through Affine Folding", arxiv: "2611.09722", year: 2026 }
  - { title: "Faster than FP8 Without FP4 Hardware: 4-bit KV-Cache Decoding on Hopper GPUs", arxiv: "2611.30027", year: 2026 }
  - { title: "MXFP4 for LLM Inference: Complementary Post-Training Quantization Techniques and Their Interactions", arxiv: "2611.32873", year: 2026 }
reviewed: false
updated: 2026-12-17
---

import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import Compare from '@/components/compare/Compare.astro';
import ComparePanel from '@/components/compare/ComparePanel.astro';
import LowBitPanel from '@/components/viz/LowBitPanel';

## 直觉

只量化权重（见「权重量化：GPTQ、AWQ 与 4 bit 权重」那一页）省的是读权重的时间。prefill 一次过很多 token，decode 的 batch 大时也一样，线性层受算力限制，要更快就得让矩阵乘本身用低精度：权重和激活都量化成 INT8（8 位整数）或更低，用整数或低精度浮点的 Tensor Core。

激活难量化，是因为个别通道（隐藏维度）比别的大一个数量级，而且总在同样的几个通道。一个 token 共用一个 scale 时，scale 被这几个通道撑大，其余的值只剩很粗的格点。办法有三类：把这几个通道拿出来用 16 位算（LLM.int8()）；把激活的一部分难度挪给权重（SmoothQuant）；乘一个正交矩阵，把离群值摊到所有通道（QuaRot、SpinQuant）。

另一条路是换格式。浮点的格点随数值变疏，相对精度在很宽的范围里差不多，FP8（8 位浮点）整个张量一个 scale 就够用。FP4（4 位浮点）只有 16 个编码，要每 16 或 32 个值配一个 scale：MXFP4（Microscaling FP4，`OCP` 的 `MX` 规范里的 4 位格式）每 32 个值共用一个 2 的幂，NVFP4（Nvidia 的 4 位浮点格式）每 16 个值共用一个 FP8 的 scale。INT4（4 位整数）也常用来存权重。

<mark>激活的离群值集中在几个固定的通道，每个 token 一个 scale 会被它们撑大；整数矩阵乘里 scale 只能按 token 和输出通道给。SmoothQuant 把难度挪一部分给权重，做 8 位整数的矩阵乘；旋转把离群值摊开，能做到 4 bit。FP8 每个张量一个 scale；4 位要小块的 scale，NVFP4 块更小、scale 是 FP8，比 MXFP4 准。</mark>

## 图示

<Compare
  label="同一个 token 的 32 个激活值（第 10 个是离群值 23）量化成 INT8、FP8 E4M3、MXFP4、NVFP4：共用一个 scale 的范围、量化后的值、哪些变成了 0、每个值的误差"
  legend={[
    { tone: 'muted', label: '原来的值（离群值 23 的柱截断了）' },
    { tone: 'accent', label: '量化后的值' },
    { tone: 'warn', label: '变成 0 的值，和每个值的误差' },
  ]}
  legendNote="括号是共用一个 scale 的值，下面写着 scale"
  corner="格式"
  columns={[
    { label: '平均比特数', hl: 'bits' },
    { label: '元素的范围' },
    { label: 'scale 的粒度和格式', key: true, hl: 'scale' },
    { label: '硬件' },
    { label: '用途' },
  ]}
  rows={[
    { name: 'INT8', cells: ['约 8', '±127，等距', '每个 token 一个', 'A100、H100', '`W8A8` 线性层'] },
    { name: 'FP8 E4M3', cells: ['约 8', '±448，最小 $2^{-9}$', '每个张量一个', 'H100、B200', '权重、激活、KV'] },
    { name: 'MXFP4', cells: ['4.25', '±6，最小 0.5', '每 32 个一个 `E8M0`', 'B200', '权重、激活'] },
    { name: 'NVFP4', cells: ['4.5', '±6，最小 0.5', '每 16 个一个 `E4M3`', 'B200', '权重、激活、预训练'] },
  ]}
  mobile="stack"
>
  <ComparePanel name="INT8" note="这个 token 的 32 个值共用一个 scale，格点等距">
    <LowBitPanel kind="int8" />
  </ComparePanel>
  <ComparePanel name="FP8 E4M3" note="整个张量共用一个 scale，格点随数值变疏">
    <LowBitPanel kind="fp8" />
  </ComparePanel>
  <ComparePanel name="MXFP4" note="32 个值共用一个 2 的幂，元素是 E2M1">
    <LowBitPanel kind="mxfp4" />
  </ComparePanel>
  <ComparePanel name="NVFP4" note="每 16 个值一个 E4M3 的 scale，再乘整个张量一个 FP32">
    <LowBitPanel kind="nvfp4" />
  </ComparePanel>
  <Fragment slot="caption">

电脑上把鼠标移到量化后的短横、括号、误差柱或下面的读数上（手机上点一下），四个面板里同一种东西、读数、维度表里对应的一列和「手撕」里对应的一行（有的话）一起高亮。

示意：玩具激活 $x_j = 1.2\,(2\,\mathrm{frac}((j+1)\varphi) - 1)$，$\varphi \approx 0.618$，第 10 个换成 23，约是别的值的 20 倍。INT8 用这个 token 的一个 scale（真实模型里一个 token 有几千维，scale 摊下来几乎不占比特）；FP8 用整个张量的一个 scale，这里张量就是这 32 个值；MXFP4 的 scale 按 `OCP` `MX` 规范 v1.0 §6.3，取不超过最大值的 2 的幂再除以 4；NVFP4 按 2509.25149 附录 B。「元素的范围」是缩放以前格式本身能表示的。「scale 的粒度和格式」一列只写最细的那一级：INT8 的激活每个 token 一个、权重每个输出通道一个 scale；MXFP4 的 `E8M0` 就是一个 2 的幂；FP8 的 scale 是 FP32，也有每 128 个值一个的做法；NVFP4 另有整个张量一个 FP32。「硬件」举的是有对应格式的 Tensor Core 的 GPU（A100 是 Ampere，H100 是 Hopper，B200 是 Blackwell），FP8 和 FP4 照 Nvidia 介绍 Hopper（2022 年 3 月）和 NVFP4（2025 年 6 月）的博客。「用途」里的 KV 指 KV cache。

  </Fragment>
</Compare>

## 推导

**scale 能放在哪一维。** 一个线性层 $Y = XW$：$X$ 是 $T \times C_{in}$，每行一个 token；$W$ 是 $C_{in} \times C_{out}$。激活和权重都量化成整数以后，$Y_{tk}$ 约等于

$$
\sum_j s^X_t\, q^X_{tj}\; s^W_k\, q^W_{jk} = s^X_t\, s^W_k \sum_j q^X_{tj}\, q^W_{jk}
$$

只有和 $j$ 无关的 scale 才能提到求和外面、乘在整数结果上：激活按 token（$t$），权重按输出通道（$k$）。按输入通道 $j$ 给激活定 scale，每一项都要先乘回去，整数矩阵乘就用不上了（2211.10438 §3）。

**LLM.int8()（2208.07339）。** 把含离群值的维度拆出来：某个维度上只要有一个值的绝对值超过 6.0，这一维的激活和对应的权重行就用 16 位算；其余维度激活每个 token、权重每个输出通道一个 scale，用 8 位整数算，两部分的结果相加。130 亿参数以内这样的维度不超过 7 个，约占全部维度的 0.1%。代价是速度：拆分和合并要额外的时间，`BLOOM-176B` 在 8 张 A100 上、batch 1 时每个 token 253 ms，16 位是 239 ms（附录 D.2，Hugging Face 的实现）。

**SmoothQuant（2211.10438）。** 激活的第 $j$ 列除以 $s_j$、权重的第 $j$ 行乘 $s_j$，乘积不变：

$$
Y = \big(X \operatorname{diag}(s)^{-1}\big)\big(\operatorname{diag}(s)\, W\big)
$$

$$
s_j = \frac{\max_t |X_{tj}|^{\alpha}}{\max_k |W_{jk}|^{1-\alpha}}
$$

$\alpha = 0.5$ 时，平滑以后这个通道激活的最大值和权重那一行的最大值相同。$s$ 在校准集上离线统计，$\operatorname{diag}(s)^{-1}$ 并进前一层的参数，推理时激活已经是平滑的。论文的三档里权重都是每个张量一个 scale，激活 O1 每个 token 动态算，O2 每个张量动态算，O3 每个张量静态。速度都是 O3 测的：FasterTransformer 里一张 A100 上 `OPT-13B`、`OPT-30B` 的 prefill 最多比 16 位快 1.56 倍；decode 时 `OPT-30B`、batch 16、序列 512 快 1.42 倍（表 8）。

**旋转。** 对正交矩阵 $Q$，$XW = (XQ)(Q^\top W)$。$n$ 维的 Hadamard 矩阵除以 $\sqrt n$ 是正交的，一个 token 只有一维很大时，乘它以后这个值被摊到所有 $n$ 维，每一维约为原来的 $1/\sqrt n$。QuaRot（2404.00456）把残差流上的旋转并进权重，在 `down_proj` 的输入、attention 的 `out_proj` 的输入和 RoPE 以后的 Q、K 上在线做 Hadamard，权重、激活和 KV cache 都量化成 4 bit。SpinQuant（2405.16406）把并进权重的两个旋转换成学出来的。

**浮点格式。** 1 位符号、$E$ 位指数、$M$ 位尾数的正规数是

$$
v = (-1)^{\sigma}\, 2^{\,e - b}\, \big(1 + m / 2^{M}\big)
$$

$\sigma$ 是符号位，$e$ 是指数的编码，$b$ 是偏置，$m$ 是尾数的编码。`E4M3`（$b = 7$）的最大值是 $1.75 \times 2^8 = 448$，最小的正规数 $2^{-6}$，再往下是间隔 $2^{-9}$ 的次正规数；没有无穷，指数和尾数全是 1 的两个编码是 NaN（2209.05433 表 1）。$[2^e, 2^{e+1})$ 里的间隔是 $2^{e-3}$，正规数的相对误差不超过 $2^{-4}$；INT8 的格点等距，小的值相对误差大。`E5M2`（$b = 15$）最大 57344，范围大、精度低。论文建议权重和激活用 `E4M3`、梯度用 `E5M2`，先乘 scale 把张量里最大的值放到格式的最大值附近再转换，超出的截到最大值。

`E2M1`（$b = 1$）只有 0、0.5、1、1.5、2、3、4、6 八个非负值，没有无穷和 NaN，一定要配块 scale：

- **MXFP4。** 每 32 个值一个 `E8M0` 的 scale（8 位指数、没有尾数，就是一个 2 的幂），$X = 2^{\lfloor \log_2 \mathrm{amax} \rfloor - 2}$，2 是 6 的指数。这是 `OCP` `MX` v1.0 §6.3 建议的做法，规范没有强制。缩放后块里最大的值落在 [4, 8)，超过 6 的截到 6。
- **NVFP4。** 每 16 个值一个 `E4M3` 的 scale，另有整个张量一个 FP32 的 $s_{enc}$（2509.25149 附录 B）：

$$
s_{enc} = \frac{6 \cdot 448}{\mathrm{amax}}, \quad s_b = \mathrm{e4m3}\Big(\frac{\mathrm{amax}_b}{6}\, s_{enc}\Big)
$$

$$
\hat x = \mathrm{e2m1}\Big(\frac{x\, s_{enc}}{s_b}\Big) \cdot \frac{s_b}{s_{enc}}
$$

$s_{enc}$ 让块 scale 落进 `E4M3` 的范围，最大的块 scale 正好是 448。平均每个值的比特数，MXFP4 是 $4 + 8/32 = 4.25$，NVFP4 是 $4 + 8/16 = 4.5$。

**KV cache。** decode 每一步都要读一遍 KV cache，长上下文、大 batch 时它比权重还大，量化它省的也是读的字节。`KIVI`（2402.02750）把 key 按通道量化（每个通道里每 32 个 token 一组）、value 按 token 量化，都是非对称的 2 bit，最近的最多 128 个 token 留在 16 位；为什么这样分，见本页的计算题。

<Callout type="warn">
模拟量化（量化再还原、用高精度算）只说明精度，不说明速度：要变快，硬件要有对应格式的 Tensor Core，kernel 还要把反量化的开销压下去，Hopper 就没有 FP4 的 Tensor Core。KV cache 的比特数减半，读的字节减半，但每个值都要解包、乘 scale，decode 的 kernel 不一定快一倍。按通道量化的 key 只能先反量化再算，是存储格式，不是计算格式。
</Callout>

## 手撕

CPU 上的 PyTorch：`smooth_quant_scales` 算 SmoothQuant 的平滑因子，`quant_int8` 是对称的 INT8，`fake_quant_fp8` 先截到 ±448 再转成 `torch.float8_e4m3fn`，`e2m1` 按中点舍入到 `E2M1`（恰在中点时取编码为偶数的），`fake_quant_mx` 和 `fake_quant_nvfp4` 是两种块 scale，`avg_bits` 算平均比特数，`quant_asym` 和 `kivi_quant` 是 `KIVI` 式的 KV 量化；和本页的图是同一套规则。测试检查平滑前后 $XW$ 不变、$\alpha = 0.5$ 时两边的最大值相同、有离群通道时平滑后 `W8A8` 的误差不到一半，INT8 的误差不超过半格，`E4M3` 和 `E2M1` 的舍入和截断，MXFP4 的 scale，NVFP4 里含张量最大值的块原样回来，平均比特数，图里的读数，以及带离群通道的玩具 key 上按通道量化比按 token 准。

<AnnotatedCode src="inference/activation_fp8_fp4.py" region="main" />
```

页面里的数（Design decision 5、9）：图的读数、`lowbit-kv` 的字节数（262,144 个值、98,304 字节、128 / 64 / 24 GiB）、`lowbit-smooth` 里 $s_j = 10$ 的例子按公式精确算出（计划作者算的）。格式按 Design decision 7：`E4M3` 的最大值 448、次正规数 $2^{-9}$、没有无穷（2209.05433 表 1），MX 的 scale 按 `OCP` `MX` v1.0 §6.3（建议，不是强制），NVFP4 按 2509.25149 附录 B；硬件照 Nvidia 的两篇博客（Hopper 2022 年 3 月、NVFP4 2025 年 6 月），INT8 的 Tensor Core 是 A100、H100 都有。论文的数见「核对过的数字」：LLM.int8() 的 3 到 20 倍出自表 4 的说明，6.7B 那里的突变是按参数量看、按困惑度看是渐变（§4），253 对 239 ms 是附录 D.2；SmoothQuant 的 1.56 倍是 O3（每个张量静态的 scale）、FasterTransformer、一张 A100、`OPT-13B` 和 `OPT-30B` 的 prefill，论文没写 batch，1.42 倍是表 8；表 1 的四个准确率是 `OPT-175B` 模拟量化；QuaRot 写 v2（表 1 的 3.32 到 3.79，v1 摘要的 0.29 和表对不上；表 16 的 3.33 倍是一个 transformer 块、`RTX 3090`、序列 2048、batch 32）；SpinQuant 的 2.9 个点是 8 个任务（表 1）；`KIVI` 的表 2、表 3 和 2.35 到 3.47 倍只在 `Llama-2-7B`、一张 A100 上测。2026 年的 2611.09722（`FOSCAR`，5 位作者）、2611.30027（单作者，以 v3 为准）、2611.32873 只在以「**追问」开头的段落里（D36），只看了摘要。

本页的对比题 `lowbit-compare` 比的是图里四个面板的读数和维度表，是 Compare 页的对比题，题干以「对照本页「图示」一节，」开头。

- [ ] **Step 9: 词条**

`src/data/glossary.ts`，`FP8` 那一条：

原文：

```ts
      desc: '常用两种格式：4 位指数加 3 位尾数，5 位指数加 2 位尾数（都另有 1 位符号）。动态范围很窄，用来训练时对激活里的离群值格外敏感。',
```

改成：

```ts
      desc: '常用两种格式：4 位指数加 3 位尾数，5 位指数加 2 位尾数（都另有 1 位符号）。动态范围很窄，用来训练时对激活里的离群值格外敏感。',
      topic: 'activation-fp8-fp4',
```

`src/data/glossary.ts`，词条列表的末尾（Task 2 加的 `AWQ` 后面）：

原文：

```ts
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

改成：

```ts
    {
      term: 'INT8',
      full: '8-bit integer',
      zh: '8 位整数',
      desc: '量化时通常用 −127 到 127 的整数，配一个 scale 还原成实数。权重和激活都量化成 INT8 时，矩阵乘可以用整数的 Tensor Core，结果再乘两边的 scale。',
      topic: 'activation-fp8-fp4',
    },
    {
      term: 'INT4',
      full: '4-bit integer',
      zh: '4 位整数',
      desc: '−8 到 7 的整数。常用来存权重，一组权重共用一个 scale（组大小常取 128），算之前反量化成 16 位。',
      topic: 'activation-fp8-fp4',
    },
    {
      term: 'FP4',
      full: '4-bit floating point',
      zh: '4 位浮点数',
      desc: '一般指 1 位符号、2 位指数、1 位尾数的格式，非负值只有 0、0.5、1、1.5、2、3、4、6 八个，没有无穷和 NaN，要和块 scale 一起用，例如 MXFP4、NVFP4。',
      topic: 'activation-fp8-fp4',
    },
    {
      term: 'MXFP4',
      full: 'Microscaling FP4',
      zh: '微缩放 4 位浮点',
      desc: '微缩放（Microscaling）规范里的 4 位格式：每 32 个 FP4 值共用一个 8 位的 scale，scale 只能是 2 的幂，平均每个值 4.25 bit。Blackwell 的 Tensor Core 支持。',
      topic: 'activation-fp8-fp4',
    },
    {
      term: 'NVFP4',
      full: 'NVIDIA FP4',
      zh: 'Nvidia 的 4 位浮点格式',
      desc: '每 16 个 FP4 值共用一个 FP8（4 位指数、3 位尾数）的 scale，整个张量再乘一个 FP32 的 scale，平均每个值 4.5 bit，比 MXFP4 准。Blackwell 的 Tensor Core 支持。',
      topic: 'activation-fp8-fp4',
    },
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

五个词条的 `zh`、`desc` 过了禁用词，不写 `E4M3`、`E2M1`、`OCP` 这些没登记的缩写（`desc` 不经过缩写检查，但弹出框里照样显示），公司名写 Nvidia；`NVFP4` 的 `full` 是英文全称，写 `NVIDIA FP4`。`FP8` 原来没有 `topic`，现在 flash-attention、train-inference-mismatch 等页上 FP8 的弹出框多一个指向本页的链接。

- [ ] **Step 10: weight-quantization 的 `related` 和半句（Task 2 的页）**

`src/content/topics/inference/weight-quantization.mdx`：

原文：

```markdown
related: []
```

改成：

```markdown
related: [activation-fp8-fp4]
```

`src/content/topics/inference/weight-quantization.mdx`，`wquant-decode` 的答案里「batch 变大」那一段的最后一句：

原文：

```markdown
用 8 位或 4 位的矩阵乘。
```

改成：

```markdown
用 8 位或 4 位的矩阵乘（见「激活量化与低精度格式：SmoothQuant、FP8、FP4 与 KV 量化」那一页）。
```

`tests/e2e/weight-quantization.spec.ts`：

原文：

```ts
test('prefill-decode points here in its derivation', async
```

改成：

```ts
test('prefill-decode points here in its derivation; activation-fp8-fp4 is related both ways', async
```

`tests/e2e/weight-quantization.spec.ts`，同一个测试里：

原文：

```ts
  await expect(page.locator('#related a')).toHaveCount(0);
```

改成：

```ts
  await expect(page.locator('#related a')).toHaveCount(1);
  await expect(page.locator('#related a[href$="inference/activation-fp8-fp4/"]')).toHaveCount(1);
```

- [ ] **Step 11: flash-attention 的一句和 `related`（8a 页面，执行前要复核）**

`src/content/topics/inference/flash-attention.mdx`，FlashAttention-3 那一题里三条办法的最后一条（「**FP8。** Q、K、V 按块各自量化……」）的末尾：

原文：

```markdown
把离群值摊平。
```

改成：

```markdown
把离群值摊平。FP8 格式本身和别的低精度做法见「激活量化与低精度格式：SmoothQuant、FP8、FP4 与 KV 量化」那一页。
```

`src/content/topics/inference/flash-attention.mdx`，`related` 的最后一项后面：

原文：

```markdown
  - paged-attention
```

改成：

```markdown
  - paged-attention
  - activation-fp8-fp4
```

`tests/e2e/flash-attention.spec.ts`，「the glossary sends HBM and SRAM here」那个测试（8a 页面，执行前要复核）：

原文：

```ts
  await expect(page.locator('#related a')).toHaveCount(2);
```

改成：

```ts
  await expect(page.locator('#related a')).toHaveCount(3);
```

`tests/e2e/flash-attention.spec.ts`，同一个测试里：

原文：

```ts
for (const other of ['prefill-decode', 'paged-attention'])
```

改成：

```ts
for (const other of ['prefill-decode', 'paged-attention', 'activation-fp8-fp4'])
```

flash-attention 的 `updated` 不改。

- [ ] **Step 12: train-inference-mismatch 的一句和 `related`**

`src/content/topics/alignment-rl/train-inference-mismatch.mdx`，第一题「来源」里「**精度**」那一条的末尾：

原文：

```markdown
2512.01374 把这个组合当作压力测试。
```

改成：

```markdown
2512.01374 把这个组合当作压力测试。FP8、FP4 这些低精度格式本身见「激活量化与低精度格式：SmoothQuant、FP8、FP4 与 KV 量化」那一页。
```

`src/content/topics/alignment-rl/train-inference-mismatch.mdx`，`related`（8b 页面改过的一行，执行前要复核）：

原文：

```markdown
related: [grpo-variants, kl-estimators, moe-basics, continuous-batching]
```

改成：

```markdown
related: [grpo-variants, kl-estimators, moe-basics, continuous-batching, activation-fp8-fp4]
```

train-inference-mismatch 的 spec 没有数 `related`，不用改；`updated` 不改。

- [ ] **Step 13: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/activation-fp8-fp4.spec.ts tests/e2e/weight-quantization.spec.ts tests/e2e/flash-attention.spec.ts tests/e2e/train-inference-mismatch.spec.ts tests/e2e/samples.spec.ts tests/e2e/home.spec.ts`
Expected：`75 page(s) built`；`198 passed`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 14: README**

`README.md`，联动 key 清单，在「mlp-backprop 的计算图节点」前面（Task 2 加的 weight-quantization 一段后面）：

原文：

```markdown
mlp-backprop 的计算图节点
```

改成：

```markdown
activation-fp8-fp4 的 `int8`、`e4m3`、`e2m1`（各面板量化后的短横、离群值的标注和离群值那一行读数，和 `quant_int8`、`fake_quant_fp8`、`e2m1` 里对元素舍入的一行；MXFP4 和 NVFP4 共用 `e2m1`）、`scale`（共用一个 scale 的括号、scale 那一行读数、维度表「scale 的粒度和格式」一列和代码里算 scale 的 4 行）、`err`（误差柱和误差那一行读数）、`bits`（平均比特数那一行读数、维度表「平均比特数」一列和 `avg_bits` 的 return）；mlp-backprop 的计算图节点
```

`README.md`，「现有的解法」，在 `coding/mlp_backprop.py` 前面（Task 2 加的 `inference/weight_quantization.py` 后面）：

原文：

```markdown
、`coding/mlp_backprop.py`（NumPy
```

改成：

```markdown
、`inference/activation_fp8_fp4.py`（SmoothQuant 的平滑因子、对称的 INT8、先截到 ±448 再转换的 FP8 `E4M3`、按中点舍入的 `E2M1`、MXFP4 和 NVFP4 的块 scale、平均比特数和 `KIVI` 式的 KV 量化，PyTorch CPU；测试检查平滑前后 XW 不变且 α = 0.5 时两边的最大值相同、有离群通道时平滑后 `W8A8` 的误差不到一半、INT8 的误差不超过半格、`E4M3` 和 `E2M1` 的舍入和截断、MXFP4 的 scale、NVFP4 里含张量最大值的块原样回来、平均比特数、activation-fp8-fp4 的图的读数，以及带离群通道的玩具 key 上按通道量化比按 token 准）、`coding/mlp_backprop.py`（NumPy
```

`pytest.ini` 不用改：这个解法不 import 别的目录。

- [ ] **Step 15: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  97 passed (97)`、`Tests  770 passed (770)`（本任务不加单元测试）；pytest `546 passed`；`75 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1019 passed`、`11 skipped`（本页的 spec 8 × 2 个，`samples.spec.ts` 按页面数多 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 101、对比 61、计算 56、开放 64、手撕 50，共 332 题。

Run: `grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色" src/content/topics/inference solutions/inference`
Expected：没有输出。train-inference-mismatch 不在这个范围里：它的「推导」一题原来就有「并不独立」（batch 2 的文字），本任务只加一句，加的那一句用 `grep -n "激活量化与低精度格式" src/content/topics/alignment-rl/train-inference-mismatch.mdx | grep "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色"` 查，没有输出。

Run: `grep -nwE "FA2|FA3|IO|GEMM|GEMV|COW|DRAM|SM|TBT|ITL|EP|SSD|LRU|RDMA|AFD|DP|PP|FSM|DFA|PDA|CFG|EOS|RAG|INT3|QAT|PTQ|MSE|TS|NVIDIA" src/content/topics/inference/activation-fp8-fp4.mdx | grep -v "{ title:"`
Expected：没有输出（`EP` Task 6 才登记；`OCP`、`MX`、`E4M3`、`E2M1`、`E8M0`、`INT2`、`KIVI`、`FOSCAR` 只在反引号里，裸写时构建会报错）。

本页按 id 引用的论文都在 `papers` 里、`papers` 按 id 排好序，2026 年 6 月以后的 id 只出现在答案里：

```bash
f=src/content/topics/inference/activation-fp8-fp4.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
```

Expected：`activation-fp8-fp4.mdx [] [] True` 和 `[]`。`papers` 里的三条 `url`（Hopper 的博客、`OCP` `MX` 规范、NVFP4 的博客）按发表的年月放在 arXiv 的条目中间，不参与 id 的排序检查。本页答案里 2026 年 6 月以后的 id 只有 `lowbit-compare` 的追问里的 2611.32873、`lowbit-kv` 的追问里的 2611.09722 和 2611.30027（人工看一遍）。

- [ ] **Step 16: 量表格、公式和代码块**

`npm run build && npx astro preview --port 4399 --host 127.0.0.1`（另开一个终端），然后在仓库根目录就地运行（不要把脚本拷进仓库根目录）：

```bash
for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs inference/activation-fp8-fp4/; done
ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs inference/activation-fp8-fp4/ inference/weight-quantization/ inference/flash-attention/ alignment-rl/train-inference-mismatch/
```

Expected：1280 一行 `tables=[{"cw":760,"nat":671,"slack":89}] displays=6 cut=0 minDisplaySlack=419`（两种主题一样）；390 一行 `pageOverflow=0 scrollingDisplays=0`。`pre-scroll` 的 `[1280]` 行：本页、weight-quantization、flash-attention 都是 `scrollingPre=[] scrollingAc=[]`；train-inference-mismatch 是 `scrollingPre=[] scrollingAc=[{"i":0,"over":112}]`，是旧页原来就有的 AnnotatedCode 滚动（在 D62 的全站清单里，本任务不改）。390 上各页的 AnnotatedCode 和答案里的 `pre` 在自己的框里滚动，可以接受。演练时量到的六个公式的余量（1280 / 390，展开所有答案）：scale 提到求和外面 461 / 51、SmoothQuant 的 $Y$ 497 / 87、$s_j$ 595 / 185、浮点数的值 530 / 120、NVFP4 的 $s_{enc}$ 和 $s_b$ 419 / 9、NVFP4 的 $\hat x$ 558 / 148；答案里没有 display 公式。维度表的余量 89 是缩短单元格以后的（「scale 的粒度和格式」只写最细的一级，其余写进图注）。数字差几个像素没关系，余量是负的才要改。

- [ ] **Step 17: 人工看一遍**

预览还开着，打开 `http://127.0.0.1:4399/inference/activation-fp8-fp4/`。四种组合都看一遍（1280 亮、1280 暗、390 亮、390 暗），每种都悬停或点一次：
- 1280 宽：四个面板两两一排（INT8、FP8 E4M3 在上，MXFP4、NVFP4 在下），没有箭头。每个面板上半是 32 根灰色的柱，第 10 根（离群值 23）在中间断开，旁边主色的「23 → 23」（MXFP4 是「23 → 24」）；主色的短横是量化后的值，变成 0 的短横是警示色（INT8 2 个、FP8 没有、MXFP4 26 个、NVFP4 13 个）；中间的括号下面写着「这个 token 共用 scale 0.181」这样的字，NVFP4 有两个括号（3.83 和 0.188）；下半是警示色的误差柱，MXFP4 的最高。下面四行读数，数字是主色。
- 鼠标移到 MXFP4 的一根短横上：MXFP4 和 NVFP4 的短横、离群值的标注、「离群值」那一行读数一起亮，「手撕」里 `i = i + (tie & (i % 2 == 1)).long()` 一行也亮；移到括号上：四个面板的括号、scale 那一行、维度表「scale 的粒度和格式」一列和代码里算 scale 的 4 行一起亮；移到误差柱上：四个面板的误差柱和误差那一行亮。
- 维度表六列（格式、平均比特数、元素的范围、scale 的粒度和格式、硬件、用途），不横向滚动；图注里写明 scale 只写最细的一级、硬件举的是 A100、H100、B200。
- `lowbit-compare` 的题干以「对照本页「图示」一节，」开头，下面有「↑ 回看图示对比」。正文里 INT8、FP8、FP4、MXFP4、NVFP4、INT4、BF16 之类有词表的弹出说明，FP8 的弹出框没有链接（当前页就是详解）。
- 390 宽：四个面板一个一列，维度表按行堆叠；页面没有横向滚动，展开所有答案也没有。
- 暗色主题：主色的短横和读数、警示色的变成 0 的短横和误差柱、灰色的柱都看得清。
- 模块页 `/inference/` 第十三张卡片写「6 道面试题 · 含手撕」；首页「推理优化」写「13 个知识点 · 69 题」，「手撕代码」写「56 个知识点 · 55 题」。weight-quantization 页 `wquant-decode` 的答案、flash-attention 页 FlashAttention-3 那一题、train-inference-mismatch 页第一题各多了一句指向本页的话，三页的「相关」里都有本页；flash-attention 页上 FP8 的弹出框链接到本页。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出（没停掉就按查到的 PID 停）。

- [ ] **Step 18: 提交**

```bash
git add solutions/inference/activation_fp8_fp4.py solutions/inference/test_activation_fp8_fp4.py tests/e2e/activation-fp8-fp4.spec.ts src/content/topics/inference/activation-fp8-fp4.mdx src/data/glossary.ts src/content/topics/inference/weight-quantization.mdx tests/e2e/weight-quantization.spec.ts src/content/topics/inference/flash-attention.mdx tests/e2e/flash-attention.spec.ts src/content/topics/alignment-rl/train-inference-mismatch.mdx README.md
git commit -m "feat: activation-fp8-fp4 topic, the thirteenth page of the inference module, with why activations are harder to quantize than weights and where a scale can sit in an integer matrix multiply, LLM.int8(), SmoothQuant's migration and the rotations of QuaRot and SpinQuant, FP8 E4M3 and E5M2, MXFP4 against NVFP4 on the figure, KV cache quantization after KIVI and low-precision attention, and the SmoothQuant scales, INT8, the FP8, MXFP4 and NVFP4 fake quantizers and KIVI in CPU PyTorch, tests and E2E; register INT8, INT4, FP4, MXFP4 and NVFP4 and send FP8 here; link it from weight-quantization, flash-attention and train-inference-mismatch"
```

---

### Task 5: moe-inference 的可交互图（`MoeInferenceExplorer`）

**推荐模型：** standard（偏斜路由的截断要逐步重分；读数和 Task 6 的纯 Python 逐位相同）

**Files:**
- Create: `src/lib/moe-inference.ts`、`src/components/viz/MoeInferenceExplorer.tsx`、`tests/unit/moe-inference.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `mie__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`src/lib/prefill-decode.ts` 的 `RIDGE`（假设的 GPU 600 TFLOPs/s、4 TB/s，拐点 150 FLOPs/字节；8a 的文件，只 import 不改）；`Explorable`（`params` 里每个滑块 `key`、`label`、`min`、`max`、`initial`、`format`）、`Board`。
- Produces：
  - `src/lib/moe-inference.ts`：`MI_HIDDEN`（7168）、`MI_BYTES`（2）、`MI_RIDGE`（= `RIDGE`）；滑块 `MI_E`（`[8, 16, 32, 64, 128, 256]`）、`MI_K`（1 到 8）、`MI_B`（log₂ batch，0 到 12）、`MI_G`（log₂ 卡数，0 到 6）、`MI_ROUTING`（「均匀」「偏斜」）、`MI_INIT`（`e` 5、`k` 8、`b` 6、`g` 3、`skew` 0）；`skewRanks(experts)`（0 到 E − 1 的固定洗牌：x ← (75x + 74) mod 65537、种子 1 的 Fisher–Yates）、`selectProbs(experts, k, skew)`（每个 expert 被一个 token 选中的概率，Σ = k，偏斜时正比于 1 / (名次 + 1)、超过 1 的截到 1 再重分）、`tokensPerExpert(q, batch)`、`activeExperts(q, batch)`（Σ 1 − (1 − q_e)^B）、`epGpus(experts, gpus)`（min）、`gpuLoads(tokens, gpus)`（按编号连续分）、`a2aBytesPerToken(k, gpus)`（2·k·7168·2·(G − 1) / G）、`MiResult`、`miRun(eIdx, k, bLog, gLog, skew)`（`meanTokens`、`active`、`intensity` = Bk / active、`maxTokens`、`loads`、`imbalance`、`a2aToken`、`a2aStep` 等）、`fmtNum`（100 以上取整，其余三位有效数字）、`MI_SEP_MAX`（16）；几何 `MI`（`W` 300、`H` 166、`X0` 36、`X1` 292、对数轴 `TOP` 14 到 `BASE` 94、`LOG_MIN` −4、`OCT` 5，卡的柱 `G_TOP` 116 到 `G_BASE` 152）、`MI_TICKS`（1、16、256、4096）、`miY`、`miBarW`、`miX`、`miGpuH`。
  - `src/components/viz/MoeInferenceExplorer.tsx`：默认导出 `MoeInferenceExplorer()`（页面里 `client:visible`），具名导出 `MoeInferencePlot({ e, k, b, g, skew })`。`div.mie[data-routing]`；SVG 里两行标题 `text.mie__title`（第一行带「虚线是拐点 150」）、4 条格线 `line.mie__grid` 和刻度 `text.mie__ax`、两条底线 `line.mie__base`、卡与卡的分隔 `line.mie__sep`（卡不多于 16 张时 G − 1 条）、expert 的柱 `g.mie__bars[data-hl="tpe"]`（E 个 `rect.mie__bar`，过了拐点的加 `mie__bar--hot`）、拐点 `g.mie__ridge[data-hl="ridge"]`（`line.mie__hit` 和虚线 `line.mie__ridge-l`）、每张卡的柱 `g.mie__gpus[data-hl="gpu"]`（G 个 `rect.mie__gpu`，平均线 `line.mie__mean` 和它的 `line.mie__hit`）、底下一行 `text.mie__axis`；读数 `div.mie__read`：`p.mie__row[data-hl="tpe"]`（`b[data-v="mean"]`、`active`、`per`）、`[data-hl="ridge"]`（`ai`、`max`、`bound`）、`[data-hl="gpu"]`（`epg`、`imb`，卡比 expert 多时加「（卡比 expert 多，只用到 E 张）」）、`[data-hl="a2a"]`（`a2a` KiB、`step` MiB）；`p.mie__note` 是图下的说明。五个滑块的名字：「expert 数 E」「每个 token 选 k 个」「batch（token 数）」「专家并行的卡数」「路由」。
  - 联动 key：`tpe`、`ridge`、`gpu`、`a2a`。Task 6 的 `moe_inference.py` 用同样的四个 key（`tokens_per_expert` 的 return、`intensity` 的 return、`gpu_loads` 里按卡求和的一行、`a2a_bytes_per_token` 的 return）。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/moe-inference.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { MoeInferencePlot } from '../../src/components/viz/MoeInferenceExplorer';
import {
  a2aBytesPerToken,
  activeExperts,
  epGpus,
  fmtNum,
  gpuLoads,
  MI,
  MI_E,
  MI_RIDGE,
  MI_SEP_MAX,
  MI_TICKS,
  miBarW,
  miGpuH,
  miRun,
  miX,
  miY,
  selectProbs,
  skewRanks,
  tokensPerExpert,
} from '../../src/lib/moe-inference';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (h: string, key: string) => h.match(new RegExp(`data-v="${key}">([^<]*)<`))?.[1];
const sum = (xs: readonly number[]) => xs.reduce((s, x) => s + x, 0);
const plot = (e: number, k: number, b: number, g: number, skew: number) => renderToStaticMarkup(<MoeInferencePlot e={e} k={k} b={b} g={g} skew={skew} />);

describe('moe-inference routing', () => {
  it('uniform routing: every expert is picked with probability k / E, so it gets Bk / E tokens', () => {
    expect(selectProbs(256, 8, false)).toEqual(new Array(256).fill(1 / 32));
    expect(tokensPerExpert(selectProbs(256, 8, false), 64)).toEqual(new Array(256).fill(2));
    expect(tokensPerExpert(selectProbs(8, 1, false), 1)).toEqual(new Array(8).fill(0.125));
  });

  it('the ranks of the skewed routing are a fixed shuffle of 0 to E − 1', () => {
    for (const E of MI_E) expect([...skewRanks(E)].sort((a, b) => a - b)).toEqual(Array.from({ length: E }, (_, e) => e));
    expect(skewRanks(8)).toEqual([2, 1, 6, 3, 4, 7, 0, 5]);
    expect(skewRanks(16)).toEqual([2, 12, 8, 7, 1, 4, 9, 0, 15, 10, 11, 13, 6, 3, 14, 5]);
  });

  it('skewed routing: the probabilities add up to k, none above 1, hotter ranks get more, and k = E picks everything', () => {
    for (const E of MI_E) {
      for (const k of [1, 2, 8]) {
        const q = selectProbs(E, k, true);
        expect(sum(q)).toBeCloseTo(k, 9);
        expect(Math.max(...q)).toBeLessThanOrEqual(1);
        const rank = skewRanks(E);
        const byRank = [...q.keys()].sort((a, b) => rank[a] - rank[b]).map((e) => q[e]);
        for (let r = 1; r < E; r++) expect(byRank[r]).toBeLessThanOrEqual(byRank[r - 1]);
      }
    }
    expect(selectProbs(8, 8, true)).toEqual(new Array(8).fill(1));
    // E = 256、k = 8：名次 0 的 8 / H_256 · 1 > 1 截到 1，剩下的 7 按 1 / (名次 + 1) 分
    const q = selectProbs(256, 8, true);
    const rank = skewRanks(256);
    expect(q[rank.indexOf(0)]).toBe(1);
    expect(q.filter((p) => p === 1)).toHaveLength(1);
    expect(q[rank.indexOf(1)]).toBeCloseTo(0.683014, 6);
    expect(q[rank.indexOf(2)]).toBeCloseTo(0.455343, 6);
  });

  it('active experts: k at batch 1, all of them at a large batch, E(1 − (1 − k/E)^B) when uniform', () => {
    expect(activeExperts(selectProbs(256, 8, false), 1)).toBeCloseTo(8, 9);
    expect(activeExperts(selectProbs(256, 8, true), 1)).toBeCloseTo(8, 9);
    expect(activeExperts(selectProbs(256, 8, false), 64)).toBeCloseTo(256 * (1 - (31 / 32) ** 64), 9);
    expect(activeExperts(selectProbs(256, 8, false), 64)).toBeCloseTo(222.4425, 4);
    expect(activeExperts(selectProbs(256, 8, true), 4096)).toBeCloseTo(256, 6);
  });

  it('expert parallelism: experts go to the GPUs in contiguous runs of E / G, at most one GPU per expert', () => {
    expect(epGpus(8, 64)).toBe(8);
    expect(epGpus(256, 8)).toBe(8);
    expect(gpuLoads([1, 2, 3, 4, 5, 6, 7, 8], 4)).toEqual([3, 7, 11, 15]);
    expect(gpuLoads([1, 2, 3, 4], 1)).toEqual([10]);
  });

  it('all-to-all: dispatch and combine send k hidden vectors in BF16, (G − 1) / G of them to other GPUs', () => {
    expect(a2aBytesPerToken(8, 1)).toBe(0);
    expect(a2aBytesPerToken(8, 8)).toBe(200704);
    expect(a2aBytesPerToken(8, 64)).toBe(2 * 8 * 7168 * 2 * (63 / 64));
    expect(a2aBytesPerToken(4, 8)).toBe(a2aBytesPerToken(8, 8) / 2);
  });

  it('the default (E = 256, k = 8, batch 64, 8 GPUs, uniform): 2 tokens per expert, about 222 active, intensity 2.3, 196 KiB per token', () => {
    const r = miRun(5, 8, 6, 3, 0);
    expect(r.meanTokens).toBe(2);
    expect(r.active).toBeCloseTo(222.4425, 4);
    expect(r.intensity).toBeCloseTo(2.30172, 5);
    expect(r.maxTokens).toBe(2);
    expect(r.loads).toEqual(new Array(8).fill(64));
    expect(r.imbalance).toBe(1);
    expect(r.a2aToken / 1024).toBe(196);
    expect(r.a2aStep / 2 ** 20).toBe(12.25);
  });

  it('skewed: the hottest expert gets the whole batch, fewer experts are active, the busiest GPU is 1.62 times the mean', () => {
    const r = miRun(5, 8, 6, 3, 1);
    expect(r.meanTokens).toBe(2);
    expect(r.maxTokens).toBe(64);
    expect(r.active).toBeCloseTo(145.1478, 4);
    expect(r.intensity).toBeCloseTo(3.52744, 5);
    expect(sum(r.loads)).toBeCloseTo(512, 9);
    expect(r.imbalance).toBeCloseTo(1.623622, 6);
    // 64 张卡、batch 4096：每张卡 4 个 expert，最热的 expert 分到全部 4096 个 token，它所在的卡最忙
    const wide = miRun(5, 8, 12, 6, 1);
    expect(wide.imbalance).toBeCloseTo(8.16582, 5);
    expect(wide.intensity).toBeCloseTo(128, 6);
  });

  it('more GPUs than experts: one expert per GPU, only E GPUs used; batch 4096 on 8 experts is past the ridge', () => {
    const r = miRun(0, 8, 12, 6, 0);
    expect(r.gpus).toBe(8);
    expect(r.intensity).toBe(4096);
    expect(r.intensity).toBeGreaterThan(MI_RIDGE);
    expect(r.a2aToken / 1024).toBe(196);
    expect(miRun(5, 8, 12, 6, 0).intensity).toBeCloseTo(128, 6);
  });

  it('readouts: whole numbers from 100 up, three significant digits below', () => {
    expect(fmtNum(222.4425)).toBe('222');
    expect(fmtNum(4096)).toBe('4096');
    expect(fmtNum(128.0000000017)).toBe('128');
    expect(fmtNum(2.301718)).toBe('2.3');
    expect(fmtNum(0.00390625)).toBe('0.00391');
    expect(fmtNum(12.25)).toBe('12.3');
    expect(fmtNum(99.96)).toBe('100');
  });

  it('the geometry: 16 octaves from 1/16 to 4096 between the top and the base, bars that tile the width, GPU bars scaled to the busiest', () => {
    expect(miY(4096)).toBeCloseTo(MI.TOP, 9);
    expect(miY(1 / 16)).toBeCloseTo(MI.BASE, 9);
    expect(miY(1 / 1024)).toBe(MI.BASE);
    expect(MI_TICKS.map(miY)).toEqual([74, 54, 34, 14]);
    for (const E of MI_E) expect(miX(E, E)).toBeCloseTo(MI.X1, 9);
    expect(miBarW(256)).toBe(1);
    expect(miGpuH(5, 10)).toBe((MI.G_BASE - MI.G_TOP) / 2);
    expect(MI_RIDGE).toBe(150);
  });
});

describe('MoeInferencePlot', () => {
  it('the default: one bar per expert, a separator between GPUs, one bar per GPU, and the four readouts', () => {
    const h = plot(5, 8, 6, 3, 0);
    expect(count(h, /class="mie__bar( mie__bar--hot)?"/g)).toBe(256);
    expect(count(h, /mie__bar--hot/g)).toBe(0);
    expect(count(h, /class="mie__sep"/g)).toBe(7);
    expect(count(h, /class="mie__gpu"/g)).toBe(8);
    expect(count(h, /class="mie__hit"/g)).toBe(2);
    expect([v(h, 'mean'), v(h, 'active'), v(h, 'per')]).toEqual(['2', '222', '2.3']);
    expect([v(h, 'ai'), v(h, 'max'), v(h, 'bound')]).toEqual(['2.3', '2', '受显存带宽限制']);
    expect([v(h, 'epg'), v(h, 'imb')]).toEqual(['32', '1']);
    expect([v(h, 'a2a'), v(h, 'step')]).toEqual(['196', '12.3']);
    expect(h).toContain('虚线是拐点 150');
    expect(h).toContain('data-routing="均匀"');
  });

  it('one group per key in the figure and one readout row per key', () => {
    const h = plot(5, 8, 6, 3, 1);
    for (const key of ['tpe', 'ridge', 'gpu']) expect(count(h, new RegExp(`<g class="mie__[a-z]+" data-hl="${key}"`, 'g')), key).toBe(1);
    for (const key of ['tpe', 'ridge', 'gpu', 'a2a']) expect(count(h, new RegExp(`<p class="mie__row" data-hl="${key}"`, 'g')), key).toBe(1);
    expect([v(h, 'max'), v(h, 'imb')]).toEqual(['64', '1.62']);
  });

  it('past the ridge the bars take the accent and the readout says compute-bound; extra GPUs are noted', () => {
    const h = plot(0, 8, 12, 6, 0);
    expect(count(h, /mie__bar--hot/g)).toBe(8);
    expect([v(h, 'ai'), v(h, 'max'), v(h, 'bound')]).toEqual(['4096', '4096', '受算力限制']);
    expect(v(h, 'epg')).toBe('1');
    expect(h).toContain('（卡比 expert 多，只用到 8 张）');
    expect(count(h, /class="mie__gpu"/g)).toBe(8);
    expect(plot(5, 8, 6, 3, 0)).not.toContain('只用到');
    expect(plot(0, 8, 6, 3, 0)).not.toContain('只用到');
  });

  it('more than 16 GPUs: no separators, one bar per GPU', () => {
    const h = plot(5, 8, 12, 6, 1);
    expect(MI_SEP_MAX).toBe(16);
    expect(count(h, /class="mie__sep"/g)).toBe(0);
    expect(count(h, /class="mie__gpu"/g)).toBe(64);
    expect(count(plot(5, 8, 12, 4, 1), /class="mie__sep"/g)).toBe(15);
    expect([v(h, 'imb'), v(h, 'a2a'), v(h, 'step')]).toEqual(['8.17', '221', '882']);
    // 热门的 expert 过了拐点，整层的强度（被选中的 expert 平均 128 个 token）还没过
    expect(count(h, /mie__bar--hot/g)).toBe(37);
    expect([v(h, 'ai'), v(h, 'max'), v(h, 'bound')]).toEqual(['128', '4096', '受显存带宽限制']);
  });

  it('one GPU: no separator and no all-to-all', () => {
    const h = plot(5, 1, 0, 0, 0);
    expect(count(h, /class="mie__sep"/g)).toBe(0);
    expect(count(h, /class="mie__gpu"/g)).toBe(1);
    expect([v(h, 'mean'), v(h, 'active'), v(h, 'ai')]).toEqual(['0.00391', '1', '1']);
    expect([v(h, 'a2a'), v(h, 'step')]).toEqual(['0', '0']);
  });
});
```

期望的数是计划作者用 Python 另写一遍算的（Task 6 的 pytest 再对一遍）：默认（E = 256、k = 8、batch 64、8 张卡、均匀）每个 expert 2 个 token、被选中的 $256\,(1 - (31/32)^{64}) \approx 222.44$ 个、强度 2.30、每个 token 每层跨卡 196 KiB、这一步 12.25 MiB；偏斜时最热的 expert 分到全部 64 个 token、被选中的约 145.15 个、强度 3.53、最忙的卡是平均的 1.6236 倍；64 张卡、batch 4096、偏斜时 8.1658 倍，37 个 expert 过了拐点，整层的强度 128 还没过。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/moe-inference.test.tsx`
Expected：`Test Files  1 failed (1)`，`Error: Cannot find module '../../src/components/viz/MoeInferenceExplorer'`（或 `../../src/lib/moe-inference`）。

- [ ] **Step 3: 数据、路由和几何**

新建 `src/lib/moe-inference.ts`：

```ts
import { RIDGE } from './prefill-decode';

/**
 * moe-inference「图示」：一层 MoE 在 decode 的一步里，E 个 routed expert、每个 token 选 k 个、batch B 个 token、
 * 专家并行（EP）G 张卡时，每个 expert 分到多少 token、expert 矩阵乘的算术强度、每张卡的 expert 数和负载、all-to-all 的字节数。
 * 权重和送出去的激活都是 BF16；all-to-all 的 hidden 维度按 DeepSeek-V3 取 7168。
 * 路由是期望值，不抽样：每个 token 独立地以概率 q_e 选中 expert e，Σ q_e = k。均匀时 q_e = k / E；
 * 偏斜时 q_e 正比于 1 / (名次 + 1)（玩具的 Zipf 分布，名次用固定种子洗过牌，热门 expert 散在各处），超过 1 的截到 1、其余按比例放大。
 * 示意：按这些假设精确算出；拐点用 prefill-decode 那一页假设的 GPU（600 TFLOPs/s、4 TB/s，150 FLOPs/字节）。
 */
export const MI_HIDDEN = 7168;
export const MI_BYTES = 2;
export const MI_RIDGE = RIDGE;

/** 滑块：E = 8·2^i（8 到 256）、k（1 到 8）、batch = 2^i（1 到 4096）、EP 的卡数 = 2^i（1 到 64）、路由（均匀 / 偏斜） */
export const MI_E = [8, 16, 32, 64, 128, 256] as const;
export const MI_K = { min: 1, max: 8 } as const;
export const MI_B = { min: 0, max: 12 } as const;
export const MI_G = { min: 0, max: 6 } as const;
export const MI_ROUTING = ['均匀', '偏斜'] as const;
export const MI_INIT = { e: 5, k: 8, b: 6, g: 3, skew: 0 } as const;

/** 偏斜路由里每个 expert 的名次（0 最热）：0 到 E − 1 用线性同余数列 x ← (75x + 74) mod 65537（种子 1）做 Fisher–Yates 洗牌 */
export function skewRanks(experts: number): number[] {
  const r = Array.from({ length: experts }, (_, e) => e);
  let x = 1;
  for (let i = experts - 1; i > 0; i--) {
    x = (75 * x + 74) % 65537;
    const j = x % (i + 1);
    [r[i], r[j]] = [r[j], r[i]];
  }
  return r;
}

/**
 * 每个 expert 被一个 token 选中的概率 q_e，Σ q_e = k，每个不超过 1。
 * 偏斜时先按 w_e = 1 / (名次 + 1) 分，超过 1 的截到 1，剩下的 k 按 w 重新分给没截的，直到都不超过 1。
 */
export function selectProbs(experts: number, k: number, skew: boolean): number[] {
  if (!skew) return Array.from({ length: experts }, () => k / experts);
  const rank = skewRanks(experts);
  const w = rank.map((r) => 1 / (r + 1));
  const q = new Array<number>(experts).fill(0);
  const capped = new Set<number>();
  for (;;) {
    const free = w.reduce((s, x, e) => (capped.has(e) ? s : s + x), 0);
    const c = free > 0 ? (k - capped.size) / free : 0;
    let changed = false;
    for (let e = 0; e < experts; e++) {
      if (capped.has(e)) continue;
      if (c * w[e] > 1) {
        capped.add(e);
        changed = true;
      }
    }
    if (!changed) {
      for (let e = 0; e < experts; e++) q[e] = capped.has(e) ? 1 : c * w[e];
      return q;
    }
  }
}

/** 每个 expert 分到的 token（期望）：B · q_e */
export const tokensPerExpert = (q: readonly number[], batch: number): number[] => q.map((p) => batch * p);

/** 至少被一个 token 选中的 expert 个数（期望）：Σ 1 − (1 − q_e)^B */
export const activeExperts = (q: readonly number[], batch: number): number => q.reduce((s, p) => s + 1 - (1 - p) ** batch, 0);

/** EP 实际用到的卡数：卡比 expert 多时，每张卡放 1 个，只用到 E 张 */
export const epGpus = (experts: number, gpus: number): number => Math.min(experts, gpus);

/** 每张卡上的 token：expert 按编号连续地分给各卡，每张 E / G 个 */
export function gpuLoads(tokens: readonly number[], gpus: number): number[] {
  const per = tokens.length / gpus;
  return Array.from({ length: gpus }, (_, g) => tokens.slice(g * per, (g + 1) * per).reduce((s, x) => s + x, 0));
}

/** 每个 token 每层跨卡的 all-to-all 字节：dispatch 和 combine 各送 k 份 hidden 维的向量，(G − 1) / G 落在别的卡上 */
export const a2aBytesPerToken = (k: number, gpus: number): number => (2 * k * MI_HIDDEN * MI_BYTES * (gpus - 1)) / gpus;

export interface MiResult {
  experts: number;
  k: number;
  batch: number;
  /** 实际用到的卡数 */
  gpus: number;
  q: number[];
  tokens: number[];
  /** Bk / E */
  meanTokens: number;
  active: number;
  /** 被选中的 expert 平均分到的 token = Bk / active，也是这一层 expert 矩阵乘的算术强度（BF16，只算读权重） */
  intensity: number;
  maxTokens: number;
  loads: number[];
  /** 最忙的卡 / 平均 */
  imbalance: number;
  /** 每个 token 每层跨卡的字节、这一步一共的字节 */
  a2aToken: number;
  a2aStep: number;
}

export function miRun(eIdx: number, k: number, bLog: number, gLog: number, skew: number): MiResult {
  const experts = MI_E[eIdx];
  const batch = 2 ** bLog;
  const gpus = epGpus(experts, 2 ** gLog);
  const q = selectProbs(experts, k, skew === 1);
  const tokens = tokensPerExpert(q, batch);
  const active = activeExperts(q, batch);
  const loads = gpuLoads(tokens, gpus);
  const mean = (batch * k) / gpus;
  const a2aToken = a2aBytesPerToken(k, gpus);
  return {
    experts,
    k,
    batch,
    gpus,
    q,
    tokens,
    meanTokens: (batch * k) / experts,
    active,
    intensity: (batch * k) / active,
    maxTokens: Math.max(...tokens),
    loads,
    imbalance: Math.max(...loads) / mean,
    a2aToken,
    a2aStep: a2aToken * batch,
  };
}

/** 读数：100 以上四舍五入到整数（4096 不写成 4100），其余三位有效数字、去掉末尾的 0 */
export const fmtNum = (v: number): string => (Math.abs(v) >= 100 ? String(Math.round(v)) : String(Number(v.toPrecision(3))));
/** 卡多于 16 张时不画卡与卡之间的分隔线（太密），只看下面每张卡的柱 */
export const MI_SEP_MAX = 16;

/** 几何（viewBox 300 × 166）：上面是每个 expert 的 token（对数轴，1/16 到 4096），下面是每张卡的 token（按最忙的卡归一） */
export const MI = {
  W: 300,
  H: 166,
  X0: 36,
  X1: 292,
  TITLE_Y: 8,
  TOP: 14,
  BASE: 94,
  LOG_MIN: -4,
  OCT: 5,
  G_TITLE_Y: 110,
  G_TOP: 116,
  G_BASE: 152,
  AXIS_Y: 162,
} as const;
export const MI_TICKS = [1, 16, 256, 4096] as const;
/** 对数轴上的 y：低于 1/16 的贴在底线 */
export const miY = (v: number): number => MI.BASE - Math.max(0, Math.log2(v) - MI.LOG_MIN) * MI.OCT;
export const miBarW = (experts: number): number => (MI.X1 - MI.X0) / experts;
export const miX = (e: number, experts: number): number => MI.X0 + e * miBarW(experts);
/** 每张卡那一根柱的高度：按最忙的卡归一 */
export const miGpuH = (load: number, max: number): number => (load / max) * (MI.G_BASE - MI.G_TOP);
```

路由是期望值（Design decision 8）：每个 token 独立地以概率 $q_e$ 选中 expert $e$，不是真正的「不放回地选 k 个」，但 $\sum_e q_e = k$、每个 expert 分到 $Bq_e$ 个 token、被选中的 expert 个数 $\sum_e 1 - (1 - q_e)^B$ 都能精确算出，不抽样，读数不随刷新变。`src/lib/moe-routing.ts` 里没有 Zipf 分布，偏斜路由在这里另写：权重 $1/(名次 + 1)$，名次用固定种子洗牌（不洗牌时最热的 expert 全挤在卡 0 上，是最坏的情形，不像真实的路由）。算术强度只算读权重（BF16），和 prefill-decode 那一页的图一样，所以等于被选中的 expert 平均分到的 token 数。

- [ ] **Step 4: 组件**

新建 `src/components/viz/MoeInferenceExplorer.tsx`：

```tsx
import { fmtNum, MI, MI_B, MI_E, MI_G, MI_INIT, MI_K, MI_RIDGE, MI_ROUTING, MI_SEP_MAX, MI_TICKS, miBarW, miGpuH, miRun, miX, miY } from '../../lib/moe-inference';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  /** MI_E 的下标 */
  e: number;
  k: number;
  /** log₂ batch */
  b: number;
  /** log₂ 专家并行的卡数 */
  g: number;
  /** 0 均匀，1 偏斜 */
  skew: number;
}

/**
 * 上面每根柱是一个 expert 分到的 token（期望，对数轴），到拐点以上的用主色；警示色的虚线是拐点（写在标题里，不和柱子挤在一起），卡不多于 16 张时画出卡与卡的分隔。
 * 下面每根柱是一张卡上所有 expert 的 token 加起来，按最忙的卡归一，虚线是平均。
 * 联动 key：tpe（expert 的柱、第一行读数 ↔ tokens_per_expert 的 return）、ridge（拐点、第二行 ↔ intensity 的 return）、
 * gpu（每张卡的柱和平均线、第三行 ↔ gpu_loads 里按卡求和的一行）、a2a（第四行 ↔ a2a_bytes_per_token 的 return）。
 */
export function MoeInferencePlot({ e, k, b, g, skew }: Props) {
  const r = miRun(e, k, b, g, skew);
  const bw = miBarW(r.experts);
  const per = r.experts / r.gpus;
  const gw = per * bw;
  const maxLoad = Math.max(...r.loads);
  const meanY = MI.G_BASE - miGpuH((r.batch * r.k) / r.gpus, maxLoad);
  const ridgeY = miY(MI_RIDGE);
  const bound = r.intensity >= MI_RIDGE ? '受算力限制' : '受显存带宽限制';
  const clamped = 2 ** g > r.experts;
  return (
    <div className="mie" data-routing={MI_ROUTING[skew]}>
      <Board
        width={MI.W}
        height={MI.H}
        label={`E = ${r.experts}、k = ${r.k}、batch ${r.batch}、${r.gpus} 张卡、${MI_ROUTING[skew]}路由：每个 expert 平均 ${fmtNum(r.meanTokens)} 个 token，算术强度约 ${fmtNum(r.intensity)}，最忙的卡是平均的 ${fmtNum(r.imbalance)} 倍，每个 token 每层跨卡 ${fmtNum(r.a2aToken / 1024)} KiB`}
      >
        <text className="mie__title" x={MI.X0} y={MI.TITLE_Y}>
          {`每个 expert 分到的 token（期望，对数轴；虚线是拐点 ${fmtNum(MI_RIDGE)}）`}
        </text>
        {MI_TICKS.map((t) => (
          <g key={t}>
            <line className="mie__grid" x1={MI.X0} y1={miY(t)} x2={MI.X1} y2={miY(t)} />
            <text className="mie__ax" x={MI.X0 - 3} y={miY(t) + 2.5} textAnchor="end">
              {String(t)}
            </text>
          </g>
        ))}
        <line className="mie__base" x1={MI.X0} y1={MI.BASE} x2={MI.X1} y2={MI.BASE} />
        {Array.from({ length: r.gpus <= MI_SEP_MAX ? r.gpus - 1 : 0 }, (_, i) => (
          <line key={i} className="mie__sep" x1={miX((i + 1) * per, r.experts)} y1={MI.TOP} x2={miX((i + 1) * per, r.experts)} y2={MI.BASE} />
        ))}
        <g className="mie__bars" data-hl="tpe">
          {r.tokens.map((n, j) => (
            <rect
              key={j}
              className={n >= MI_RIDGE ? 'mie__bar mie__bar--hot' : 'mie__bar'}
              x={miX(j, r.experts) + (bw > 2 ? 0.5 : 0)}
              y={miY(n)}
              width={bw > 2 ? bw - 1 : bw}
              height={MI.BASE - miY(n)}
            />
          ))}
        </g>
        <g className="mie__ridge" data-hl="ridge">
          <line className="mie__hit" x1={MI.X0} y1={ridgeY} x2={MI.X1} y2={ridgeY} />
          <line className="mie__ridge-l" x1={MI.X0} y1={ridgeY} x2={MI.X1} y2={ridgeY} />
        </g>
        <text className="mie__title" x={MI.X0} y={MI.G_TITLE_Y}>
          每张卡上的 token（按最忙的卡归一，虚线是平均）
        </text>
        <line className="mie__base" x1={MI.X0} y1={MI.G_BASE} x2={MI.X1} y2={MI.G_BASE} />
        <g className="mie__gpus" data-hl="gpu">
          {r.loads.map((load, i) => (
            <rect
              key={i}
              className="mie__gpu"
              x={MI.X0 + i * gw + (gw > 2 ? 0.5 : 0)}
              y={MI.G_BASE - miGpuH(load, maxLoad)}
              width={gw > 2 ? gw - 1 : gw}
              height={miGpuH(load, maxLoad)}
            />
          ))}
          <line className="mie__hit" x1={MI.X0} y1={meanY} x2={MI.X1} y2={meanY} />
          <line className="mie__mean" x1={MI.X0} y1={meanY} x2={MI.X1} y2={meanY} />
        </g>
        <text className="mie__axis" x={(MI.X0 + MI.X1) / 2} y={MI.AXIS_Y} textAnchor="middle">
          {`expert 0 到 ${r.experts - 1}，按编号连续地分给 ${r.gpus} 张卡`}
        </text>
      </Board>
      <div className="mie__read mono">
        <p className="mie__row" data-hl="tpe">
          {'每个 expert 平均 '}
          <b data-v="mean">{fmtNum(r.meanTokens)}</b>
          {' 个 token；被选中的约 '}
          <b data-v="active">{fmtNum(r.active)}</b>
          {' 个，各 '}
          <b data-v="per">{fmtNum(r.intensity)}</b>
          {' 个'}
        </p>
        <p className="mie__row" data-hl="ridge">
          {'算术强度约 '}
          <b data-v="ai">{fmtNum(r.intensity)}</b>
          {'，最忙的 expert '}
          <b data-v="max">{fmtNum(r.maxTokens)}</b>
          {`；拐点 ${fmtNum(MI_RIDGE)}，`}
          <b data-v="bound">{bound}</b>
        </p>
        <p className="mie__row" data-hl="gpu">
          {'每张卡 '}
          <b data-v="epg">{String(per)}</b>
          {' 个 expert；最忙的卡是平均的 '}
          <b data-v="imb">{fmtNum(r.imbalance)}</b>
          {' 倍'}
          {clamped && `（卡比 expert 多，只用到 ${r.experts} 张）`}
        </p>
        <p className="mie__row" data-hl="a2a">
          {'all-to-all：每个 token 每层跨卡 '}
          <b data-v="a2a">{fmtNum(r.a2aToken / 1024)}</b>
          {' KiB，这一步共 '}
          <b data-v="step">{fmtNum(r.a2aStep / 2 ** 20)}</b>
          {' MiB'}
        </p>
      </div>
    </div>
  );
}

/** moe-inference 页「图示」：拖动 expert 数、k、batch、专家并行的卡数和路由，看每个 expert 分到的 token、算术强度、每张卡的负载和 all-to-all 的字节 */
export default function MoeInferenceExplorer() {
  return (
    <Explorable
      label="MoE 推理：拖动 expert 数 E、每个 token 选的 k、batch、专家并行的卡数和路由（均匀或偏斜），看每个 expert 分到的 token、expert 矩阵乘的算术强度、每张卡上的 expert 数和负载、all-to-all 的字节数"
      params={[
        { key: 'e', label: 'expert 数 E', min: 0, max: MI_E.length - 1, initial: MI_INIT.e, format: (v) => String(MI_E[v]) },
        { key: 'k', label: '每个 token 选 k 个', min: MI_K.min, max: MI_K.max, initial: MI_INIT.k },
        { key: 'b', label: 'batch（token 数）', min: MI_B.min, max: MI_B.max, initial: MI_INIT.b, format: (v) => String(2 ** v) },
        { key: 'g', label: '专家并行的卡数', min: MI_G.min, max: MI_G.max, initial: MI_INIT.g, format: (v) => `${2 ** v} 张` },
        { key: 'skew', label: '路由', min: 0, max: 1, initial: MI_INIT.skew, format: (v) => MI_ROUTING[v] },
      ]}
    >
      {({ e, k, b, g, skew }) => (
        <>
          <MoeInferencePlot e={e} k={k} b={b} g={g} skew={skew} />
          <p className="mie__note">
            {`一层 MoE 在 decode 的一步里：batch 里的每个 token 选 k 个 routed expert。路由按期望算，不抽样：均匀时每个 token 以 k/E 的概率选中每个 expert；偏斜时概率正比于 1/(名次 + 1)（玩具的 Zipf 分布，名次用固定的种子洗过牌，热门 expert 散在各处），超过 1 的截到 1、其余按比例放大。expert 按编号连续地分给各卡，每张卡 E/G 个，不复制。算术强度只算读权重（BF16），等于被选中的 expert 平均分到的 token 数；拐点 ${fmtNum(MI_RIDGE)} 是 prefill-decode 那一页假设的 GPU。all-to-all 的 hidden 维度取 7168（DeepSeek-V3），dispatch 和 combine 都送 BF16，一个 token 选中的 k 个 expert 各送一份，token 平均地分在各卡上。示意：按这些假设精确算出。`}
          </p>
        </>
      )}
    </Explorable>
  );
}
```

拐点的「150」写在第一行标题里，不写在虚线旁边（过了拐点的柱会压住字）。256 根柱每根只有 1 个单位宽，卡多于 16 张时分隔线太密，不画，看下面每张卡的柱。

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/moe-inference.test.tsx`
Expected：`Tests  16 passed (16)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- MoeInferenceExplorer（moe-inference 的「图示」：expert 数、k、batch、专家并行的卡数和路由，每个 expert 的 token、算术强度、每张卡的负载、all-to-all） ---------- */
.mie .viz-svg { max-width: 620px; margin-inline: auto; }
.viz-svg .mie__title, .viz-svg .mie__axis { font-size: 7.5px; fill: var(--text-2); }
.viz-svg .mie__ax { font-size: 7px; fill: var(--text-2); }
.mie__grid { stroke: var(--border); stroke-width: 0.5; }
.mie__base { stroke: var(--viz-muted); stroke-width: 0.8; }
/* 卡与卡之间的分隔：只是背景，不接指针 */
.mie__sep { stroke: var(--border); stroke-width: 0.6; stroke-dasharray: 1.5 1.5; pointer-events: none; }
/* 每个 expert 的柱：灰色，到拐点以上的用主色 */
.mie__bar { fill: var(--viz-muted); }
.mie__bar--hot { fill: var(--accent); }
.mie__ridge-l { stroke: var(--warn); stroke-width: 1; stroke-dasharray: 3 2; }
.mie__gpu { fill: var(--viz-latent); }
.mie__mean { stroke: var(--text); stroke-width: 0.8; stroke-dasharray: 3 2; }
/* 两条虚线外面的透明命中线 */
.viz-svg .mie__hit, .viz-svg [data-hl-on] .mie__hit { fill: none; stroke: transparent; stroke-width: 8px; }
/* 柱很窄，点亮时描边细一点，免得糊成一片 */
.viz-svg .mie__bars[data-hl-on] .mie__bar, .viz-svg .mie__gpus[data-hl-on] .mie__gpu { stroke-width: 0.5px; }
.mie__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.mie__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.mie__read b { color: var(--accent); }
.mie__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
.mie__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
/* 五个滑块的名字一栏固定 8.5em（最长的「每个 token 选 k 个」约 8em），值一栏 4em（最长的「4096」「64 张」），滑条左端对齐 */
.viz-explorable:has(.mie) .viz-slider { grid-template-columns: 8.5em minmax(0, 1fr) 4em; }
@media (max-width: 600px) {
  .viz-explorable:has(.mie) .viz-slider { grid-template-columns: minmax(0, 1fr) auto; }
}
```

expert 的柱灰色、过了拐点的主色，拐点是警示色的虚线，每张卡的柱用 `--viz-latent`（紫色），平均线是正文色的虚线；两条虚线外面各有一条 8 宽的透明命中线。柱很窄，点亮时描边只有 0.5，免得糊成一片。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/moe-inference.test.tsx`，看到失败后恢复（先 `cp src/lib/moe-inference.ts .superpowers/sdd/8d-logs/moe-inference.ts.bak`，看完 `cp` 回来，再 `cmp` 确认一样；第 14、15、16、18 条改的是 `MoeInferenceExplorer.tsx`，同样备份）：
1. 均匀路由忘了乘 k：`if (!skew) return Array.from({ length: experts }, () => k / experts);` 改成 `if (!skew) return Array.from({ length: experts }, () => 1 / experts);`：`6 failed`。
2. 偏斜时不截到 1：`if (c * w[e] > 1) {` 改成 `if (c * w[e] > 1e9) {`：`4 failed`。
3. 权重换成名次平方的倒数：`rank.map((r) => 1 / (r + 1))` 改成 `rank.map((r) => 1 / (r + 1) ** 2)`：`5 failed`。
4. 不洗牌：`    [r[i], r[j]] = [r[j], r[i]];` 改成 `    void j;`：`4 failed`。
5. 换一个数列：`x = (75 * x + 74) % 65537;` 改成 `x = (75 * x + 73) % 65537;`：`4 failed`。
6. 被选中的 expert 数当成 Bk：`q.reduce((s, p) => s + 1 - (1 - p) ** batch, 0)` 改成 `q.reduce((s, p) => s + batch * p, 0)`：`7 failed`。
7. 卡比 expert 多时不截：`=> Math.min(experts, gpus);` 改成 `=> gpus;`：`3 failed`。
8. expert 交错地分给各卡：`tokens.slice(g * per, (g + 1) * per).reduce` 改成 `tokens.filter((_, e) => e % gpus === g).reduce`：`4 failed`。
9. all-to-all 不扣掉本卡的：`* (gpus - 1)) / gpus;` 改成 `* gpus) / gpus;`：`6 failed`。
10. all-to-all 只算 dispatch：`(2 * k * MI_HIDDEN` 改成 `(k * MI_HIDDEN`：`5 failed`。
11. 强度按 Bk / E 算：`intensity: (batch * k) / active,` 改成 `intensity: (batch * k) / experts,`：`4 failed`。
12. 卡的平均负载忘了乘 k：`const mean = (batch * k) / gpus;` 改成 `const mean = batch / gpus;`：`5 failed`。
13. 对数轴不截 1/16 以下：`Math.max(0, Math.log2(v) - MI.LOG_MIN)` 改成 `(Math.log2(v) - MI.LOG_MIN)`：`1 failed`。
14. 主色的柱按 1 个 token 判断：`className={n >= MI_RIDGE ? 'mie__bar mie__bar--hot' : 'mie__bar'}` 改成 `className={n >= 1 ? 'mie__bar mie__bar--hot' : 'mie__bar'}`：`2 failed`。
15. 是否过拐点看最忙的 expert：`const bound = r.intensity >= MI_RIDGE ?` 改成 `const bound = r.maxTokens >= MI_RIDGE ?`：`1 failed`。
16. 卡再多也画分隔线：`length: r.gpus <= MI_SEP_MAX ? r.gpus - 1 : 0` 改成 `length: r.gpus - 1`：`1 failed`。
17. 读数一律三位有效数字：`(Math.abs(v) >= 100 ?` 改成 `(Math.abs(v) >= 1e4 ?`：`3 failed`（4096 显示成 4100）。
18. 卡和 expert 一样多时也提示：`const clamped = 2 ** g > r.experts;` 改成 `const clamped = 2 ** g >= r.experts;`：`1 failed`。

第 1、2、3、4、5、6、7、8、9、10、11、12 条在 Task 6 的 Python 一侧有对应的错误，那边的测试也抓得住。

- [ ] **Step 8: README**

`README.md`，图组件清单，在 `MlpBackpropStepper` 那一条前面（Task 3 加的 `LowBitPanel` 那一条后面）：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `MoeInferenceExplorer`（moe-inference，`client:visible`）：Explorable，一层 MoE 在 decode 的一步里；滑块是 expert 数 E（8 到 256）、每个 token 选的 k（1 到 8）、batch（1 到 4096，按 2 的幂）、专家并行的卡数（1 到 64，按 2 的幂）和路由（均匀、偏斜）。路由按期望算、不抽样：每个 token 独立地以概率 q_e 选中 expert e，Σ q_e = k；均匀时 q_e = k / E，偏斜时正比于 1 / (名次 + 1)（玩具的 Zipf 分布，名次用 x ← (75x + 74) mod 65537 做 Fisher–Yates 洗牌），超过 1 的截到 1、其余按比例放大。上面每根柱是一个 expert 分到的 token B·q_e（对数轴，1/16 到 4096，过了拐点的用主色，警示色的虚线是拐点 150，卡不多于 16 张时画出卡与卡的分隔），下面每根柱是一张卡上的 token（expert 按编号连续地分给各卡，按最忙的卡归一，虚线是平均）。读数：每个 expert 平均 Bk / E 个 token、被选中的 expert 约 Σ 1 − (1 − q_e)^B 个；算术强度（只算读 BF16 权重）= Bk / 被选中的个数、最忙的 expert 的 token、是否过了拐点（用 prefill-decode 那一页假设的 GPU，600 TFLOPs/s、4 TB/s）；每张卡的 expert 数、最忙的卡和平均的比值（卡多于 expert 时只用到 E 张）；每个 token 每层跨卡的 all-to-all 字节 2·k·7168·2·(G − 1) / G 和这一步一共的字节。默认 E = 256、k = 8、batch 64、8 张卡、均匀：每个 expert 2 个 token、被选中的约 222 个、强度 2.3、每张卡 32 个、196 KiB、12.3 MiB。联动 key：`tpe`（expert 的柱、第一行读数）、`ridge`（拐点的虚线、第二行）、`gpu`（每张卡的柱和平均线、第三行）、`a2a`（第四行）。数据和几何在 `src/lib/moe-inference.ts`（拐点复用 `src/lib/prefill-decode.ts` 的 `RIDGE`），和 `solutions/inference/moe_inference.py` 是同一套规则；`[data-hl-on]` 的样式在 `viz.css` 的 `mie__` 一节。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  98 passed (98)`、`Tests  786 passed (786)`；pytest `546 passed`；`75 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1019 passed`、`11 skipped`（这个任务只加单元测试）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/moe-inference.ts src/components/viz/MoeInferenceExplorer.tsx tests/unit/moe-inference.test.tsx src/styles/viz.css README.md
git commit -m "feat: MoeInferenceExplorer for moe-inference (one MoE layer in a decode step with E experts, k per token, a batch and expert parallelism over G GPUs, routed uniformly or by a shuffled toy Zipf law, in expectation: the tokens each expert gets on a log axis against the ridge, the tokens on each GPU against the mean, the active experts, the arithmetic intensity of the expert matmuls, the experts per GPU with the busiest GPU over the mean, and the all-to-all bytes per token and per step)"
```

---

### Task 6: moe-inference 知识点（纯 Python 解法 + 页面 + E2E），inference 模块的第十四页；登记 `EP`；moe-basics、moe-load-balancing、pd-disaggregation 指过来

**推荐模型：** standard（内容照抄；`replicate_hot_experts` 的几条过滤条件和并列规则要逐字照抄，测试按这些规则写）

**Files:**
- Create: `solutions/inference/moe_inference.py`、`solutions/inference/test_moe_inference.py`、`tests/e2e/moe-inference.spec.ts`、`src/content/topics/inference/moe-inference.mdx`
- Modify: `src/data/glossary.ts`（`EP`）、`src/content/topics/architectures/moe-basics.mdx`（一句、`related`）、`src/content/topics/architectures/moe-load-balancing.mdx`（`related`）、`src/content/topics/inference/pd-disaggregation.mdx`（8b 的页：`related`）、`tests/e2e/pd-disaggregation.spec.ts`（8b 的行：测试名和 `related` 的清单）、`README.md`（联动 key、现有的解法）

**Interfaces:**
- Consumes：Task 5 的 `MoeInferenceExplorer`（默认导出，页面里 `client:visible`）、它的联动 key `tpe`、`ridge`、`gpu`、`a2a`，读数 `b[data-v]`（`mean`、`active`、`per`、`ai`、`max`、`bound`、`epg`、`imb`、`a2a`、`step`），类名 `mie__bar`、`mie__bar--hot`、`mie__gpu`、`mie__sep`、`mie__ridge`、`mie__ridge-l`、`mie__mean`、`mie__hit`、`mie__title`、`mie__ax`、`mie__axis`、`mie__row`，五个滑块的名字，`fmtNum`（100 以上取整，其余三位有效数字：12.25 MiB 显示 12.3，220.5 KiB 显示 221）；pd-disaggregation 的标题「PD 分离：prefill 与 decode 分到不同的 GPU」，moe-load-balancing 的标题「MoE 负载均衡：辅助损失、z-loss 与 aux-loss-free」；`AnnotatedCode`、`Callout`。
- Produces：
  - `solutions/inference/moe_inference.py`：`HIDDEN`（7168）、`BYTES`（2）、`skew_ranks(experts)`、`select_probs(experts, k, skew=False)`、`tokens_per_expert(q, batch)`、`active_experts(q, batch)`、`intensity(batch, k, active)`、`gpu_loads(tokens, gpus)`、`imbalance(loads, batch, k)`、`a2a_bytes_per_token(k, gpus, hidden=HIDDEN, nbytes=BYTES)`、`replicate_hot_experts(loads, num_gpus, slots_per_gpu)`（返回 `(gpu, share)`：每张卡的 token 数，和每张卡一个 `{expert: 替它算的 token 数}` 的 dict；`len(loads)` 要能被 `num_gpus` 整除，`slots_per_gpu` 不少于 `len(loads) // num_gpus`）、`run(experts, k, batch, gpus, skew=False)`（图的一组设置，返回 dict）。纯 Python，不 import 别的文件。`# @region:main` 从 `select_probs` 到 `replicate_hot_experts`，`skew_ranks` 在 region 前面，`run` 在后面。
  - `@hl` 行：`tpe`（`tokens_per_expert` 的 return）、`ridge`（`intensity` 的 return）、`gpu`（`gpu_loads` 里按卡求和的 return）、`a2a`（`a2a_bytes_per_token` 的 return）；`@step:1` 到 `@step:8`，⚠️ 和 💡 各一个。
  - 页面 `inference/moe-inference`（标题「MoE 推理：大规模专家并行、负载均衡与 attention–FFN 分离」，`order: 14`），题目 id：`moe-inf-calc`（计算）、`moe-inf-wide-ep`（概念）、`moe-inf-replicate`（手撕）、`moe-inf-compare`（对比）、`moe-inf-offload`（开放）。`related: [moe-basics, moe-load-balancing, pd-disaggregation]`。
  - 词条 `EP` 的 `topic` 是 `moe-inference`。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/inference/test_moe_inference.py`：

```python
import random

import pytest

from moe_inference import (a2a_bytes_per_token, active_experts, gpu_loads, imbalance, intensity, replicate_hot_experts,
                           run, select_probs, skew_ranks, tokens_per_expert)


def test_uniform_routing_gives_every_expert_bk_over_e_tokens():
    assert select_probs(256, 8) == [1 / 32] * 256
    assert tokens_per_expert(select_probs(256, 8), 64) == [2.0] * 256
    assert tokens_per_expert(select_probs(64, 4), 512) == [32.0] * 64
    assert tokens_per_expert(select_probs(8, 1), 1) == [0.125] * 8


def test_skewed_routing_adds_up_to_k_caps_at_one_and_follows_the_ranks():
    assert skew_ranks(8) == [2, 1, 6, 3, 4, 7, 0, 5]
    assert skew_ranks(16) == [2, 12, 8, 7, 1, 4, 9, 0, 15, 10, 11, 13, 6, 3, 14, 5]
    for E in (8, 16, 32, 64, 128, 256):
        assert sorted(skew_ranks(E)) == list(range(E))
        for k in (1, 2, 8):
            q = select_probs(E, k, skew=True)
            assert sum(q) == pytest.approx(k, abs=1e-9)
            assert max(q) <= 1
            by_rank = [q[e] for e in sorted(range(E), key=lambda e: skew_ranks(E)[e])]
            assert all(a >= b for a, b in zip(by_rank, by_rank[1:]))
    assert select_probs(8, 8, skew=True) == [1.0] * 8
    # E = 256、k = 8：名次 0 的 8 / H_256 > 1 截到 1，剩下的 7 按 1 / (名次 + 1) 分给其余 255 个
    q, rank = select_probs(256, 8, skew=True), skew_ranks(256)
    assert q[rank.index(0)] == 1 and q.count(1.0) == 1
    assert q[rank.index(1)] == pytest.approx(0.683014, abs=1e-6)
    assert q[rank.index(2)] == pytest.approx(0.455343, abs=1e-6)


def test_active_experts_and_intensity():
    q = select_probs(256, 8)
    assert active_experts(q, 1) == pytest.approx(8)
    assert active_experts(select_probs(256, 8, skew=True), 1) == pytest.approx(8)
    assert active_experts(q, 64) == pytest.approx(256 * (1 - (31 / 32) ** 64))
    assert active_experts(select_probs(256, 8, skew=True), 4096) == pytest.approx(256, abs=1e-6)
    # 被选中的 expert 平均分到的 token：batch 1 时每个被选中的只有 1 个 token
    assert intensity(1, 8, active_experts(q, 1)) == pytest.approx(1)
    assert intensity(64, 8, active_experts(q, 64)) == pytest.approx(2.30172, abs=1e-5)
    assert intensity(4096, 8, 8) == 4096


def test_expert_parallelism_places_contiguous_runs_and_uses_at_most_e_gpus():
    assert gpu_loads([1, 2, 3, 4, 5, 6, 7, 8], 4) == [3, 7, 11, 15]
    assert gpu_loads([1, 2, 3, 4], 1) == [10]
    assert gpu_loads([1, 2, 3, 4], 8) == [1, 2, 3, 4]
    assert imbalance([3, 7, 11, 15], 9, 4) == 15 / 9
    assert imbalance([64] * 8, 64, 8) == 1


def test_all_to_all_bytes():
    assert a2a_bytes_per_token(8, 1) == 0
    assert a2a_bytes_per_token(8, 8) == 200704
    assert a2a_bytes_per_token(8, 64) == 2 * 8 * 7168 * 2 * 63 / 64
    assert a2a_bytes_per_token(4, 8) == a2a_bytes_per_token(8, 8) / 2
    assert a2a_bytes_per_token(8, 8, hidden=4096, nbytes=1) == 2 * 8 * 4096 * 7 / 8


def test_the_readouts_of_the_figure():
    r = run(256, 8, 64, 8)
    assert (r['gpus'], r['max_tokens'], r['loads'], r['imbalance']) == (8, 2, [64.0] * 8, 1)
    assert r['active'] == pytest.approx(222.4425, abs=1e-4)
    assert (r['a2a_token'] / 1024, r['a2a_step'] / 2 ** 20) == (196, 12.25)
    s = run(256, 8, 64, 8, skew=True)
    assert s['max_tokens'] == 64
    assert s['active'] == pytest.approx(145.1478, abs=1e-4)
    assert s['intensity'] == pytest.approx(3.52744, abs=1e-5)
    assert s['imbalance'] == pytest.approx(1.623622, abs=1e-6)
    wide = run(256, 8, 4096, 64, skew=True)
    assert wide['imbalance'] == pytest.approx(8.16582, abs=1e-5)
    assert wide['intensity'] == pytest.approx(128, abs=1e-6)
    few = run(8, 8, 4096, 64)
    assert (few['gpus'], few['intensity'], few['a2a_token'] / 1024) == (8, 4096, 196)
    one = run(256, 1, 1, 1)
    assert (one['max_tokens'], one['intensity'], one['a2a_token']) == (1 / 256, 1, 0)


def check_placement(loads, gpu, share, slots):
    assert sum(gpu) == pytest.approx(sum(loads))
    for g, s in enumerate(share):
        assert len(s) <= slots
        assert sum(s.values()) == pytest.approx(gpu[g])
    for e, x in enumerate(loads):
        assert sum(s.get(e, 0) for s in share) == pytest.approx(x)


def test_replication_by_hand():
    loads = [8, 1, 1, 1, 1, 1, 1, 2]
    assert gpu_loads(loads, 4) == [9, 2, 2, 3]
    gpu, share = replicate_hot_experts(loads, 4, 3)
    # expert 0 先分给卡 1（3.5）、卡 2（1.75）、卡 3（1.25）；卡 1 再把 expert 2 的 0.25 分给卡 0；之后没有空槽能用
    assert gpu == [4, 4, 3.75, 4.25]
    assert [sorted(s) for s in share] == [[0, 1, 2], [0, 2, 3], [0, 4, 5], [0, 6, 7]]
    assert share[1][0] == 2.25 and share[0][2] == 0.25
    check_placement(loads, gpu, share, 3)


def test_the_min_max_split_never_raises_the_busiest_gpu_where_an_even_split_does():
    # 卡 0 放 expert A（10 个 token），卡 1 放 B（9.5）和一个空槽：A 的副本放到卡 1
    gpu, share = replicate_hot_experts([10, 9.5], 2, 2)
    assert gpu == [9.75, 9.75] and share[1] == {1: 9.5, 0: 0.25}
    even = [10 / 2, 9.5 + 10 / 2]  # 平均分给两个副本时卡 1 变成 14.5，比原来最忙的 10 还忙
    assert max(even) > 10 >= max(gpu)


def test_replication_conserves_tokens_respects_slots_and_never_raises_the_max():
    rng = random.Random(0)
    for _ in range(200):
        G = rng.choice([2, 4, 8])
        E = G * rng.choice([1, 2, 4])
        slots = E // G + rng.choice([0, 1, 2, 3])
        loads = [rng.choice([0, 1, 2, 3, 5, 8, 20, 64]) * rng.random() for _ in range(E)]
        gpu, share = replicate_hot_experts(loads, G, slots)
        check_placement(loads, gpu, share, slots)
        assert max(gpu) <= max(gpu_loads(loads, G)) + 1e-9
    # 没有空槽就不动
    assert replicate_hot_experts([5, 1, 1, 1], 2, 2)[0] == [6, 2]


def test_greedy_only_promises_no_worse():
    # 卡 1 上的 expert 0 在卡 0、卡 2 都有副本，副本之间不再挪 token；没有 token 的 expert 不占新的槽
    gpu, share = replicate_hot_experts([6, 0, 0, 0, 0, 0], 3, 3)
    assert gpu == [1.5, 3, 1.5]
    assert share == [{0: 1.5, 1: 0}, {2: 0, 3: 0, 0: 3}, {4: 0, 5: 0, 0: 1.5}]


def test_ties_pick_the_lowest_index():
    # 最忙的卡并列时先挪编号小的卡 0；卡 2、卡 3 一样闲时放到卡 2；四张卡一样忙以后不再挪
    gpu, share = replicate_hot_experts([4, 4, 0, 0], 4, 2)
    assert gpu == [2, 2, 2, 2] and share == [{0: 2}, {1: 2}, {2: 0, 0: 2}, {3: 0, 1: 2}]
    # 同一张卡上两个 expert 一样热时先挪编号小的；挪完的 expert 在原来的卡上留下一个 0 个 token 的位置
    gpu, share = replicate_hot_experts([3, 3, 0, 0], 2, 3)
    assert gpu == [3, 3] and share[0] == {0: 0, 1: 3} and share[1] == {2: 0, 3: 0, 0: 3}
```

`test_the_readouts_of_the_figure` 的数和 Task 5 的 `tests/unit/moe-inference.test.tsx` 一一对应（Python 一侧不取整，比到小数点后几位）。`replicate_hot_experts` 的几个例子是计划作者手算再用代码对过的：负载 $(8, 1, 1, 1, 1, 1, 1, 2)$、4 张卡、每张 3 个槽，按编号放是 $(9, 2, 2, 3)$，五步以后是 $(4, 4, 3.75, 4.25)$（不是最优的 $(4, 4, 4, 4)$）；$(10, 9.5)$、2 张卡、每张 2 个槽，两张卡都是 9.75，平均分给副本时是 5 和 14.5；$(6, 0, 0, 0, 0, 0)$、3 张卡、每张 3 个槽，最后是 $(1.5, 3, 1.5)$，份额是 0 的 expert 不挪；200 组随机的负载、卡数和槽位（`random.Random(0)`）检查总数不变、槽位不超、最忙的卡不比按编号放时更忙。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/inference/test_moe_inference.py`
Expected：`1 error`，收集时 `ModuleNotFoundError: No module named 'moe_inference'`。

- [ ] **Step 3: 实现**

新建 `solutions/inference/moe_inference.py`：

```python
"""MoE 推理：一层 MoE 在 decode 的一步里，batch 个 token、每个选 k 个、E 个 routed expert、专家并行 G 张卡时，
每个 expert 分到多少 token、expert 矩阵乘的算术强度、每张卡的负载和 all-to-all 的字节数；再按负载给热门 expert 加副本。
路由按期望算、不抽样，和 moe-inference 页的图是同一套规则。hidden 维度按 DeepSeek-V3 取 7168，激活是 BF16。纯 Python。"""
HIDDEN, BYTES = 7168, 2


def skew_ranks(experts):
    """偏斜路由里每个 expert 的名次（0 最热）：0 到 E − 1 用 x ← (75x + 74) mod 65537（种子 1）做 Fisher–Yates 洗牌"""
    r = list(range(experts))
    x = 1
    for i in range(experts - 1, 0, -1):
        x = (75 * x + 74) % 65537
        j = x % (i + 1)
        r[i], r[j] = r[j], r[i]
    return r


# @region:main
def select_probs(experts, k, skew=False):
    # @step:1 每个 expert 被一个 token 选中的概率 q_e，Σ q_e = k：均匀时是 k / E，偏斜时正比于 1 / (名次 + 1)
    if not skew:
        return [k / experts] * experts
    w = [1 / (r + 1) for r in skew_ranks(experts)]
    # ⚠️ 一个 token 不会两次选同一个 expert，q_e 不能超过 1：超过的截到 1，剩下的按 w 分给其余的，直到都不超过 1
    capped = set()
    while True:
        free = sum(x for e, x in enumerate(w) if e not in capped)
        c = (k - len(capped)) / free if free > 0 else 0
        over = {e for e in range(experts) if e not in capped and c * w[e] > 1}
        if not over:
            return [1.0 if e in capped else c * w[e] for e in range(experts)]
        capped |= over


def tokens_per_expert(q, batch):
    # @step:2 每个 expert 分到的 token（期望）是 B·q_e，均匀时都是 Bk / E
    return [batch * p for p in q]  # @hl:tpe


def active_experts(q, batch):
    # @step:3 至少被一个 token 选中的 expert（期望）：Σ 1 − (1 − q_e)^B，batch 小时远少于 E，它们的权重都要读
    return sum(1 - (1 - p) ** batch for p in q)


def intensity(batch, k, active):
    # @step:4 expert 矩阵乘的算术强度：n 个 token 乘一个 BF16 的 d × f 矩阵，2ndf 次运算、读 2df 字节，正好是 n
    return batch * k / active  # @hl:ridge


def gpu_loads(tokens, gpus):
    # @step:5 专家并行：expert 按编号连续地分给 G 张卡（卡比 expert 多时只用到 E 张），这一层要等最忙的卡
    gpus = min(gpus, len(tokens))
    per = len(tokens) // gpus
    return [sum(tokens[g * per:(g + 1) * per]) for g in range(gpus)]  # @hl:gpu


def imbalance(loads, batch, k):
    # 最忙的卡和平均的比值：平均每张卡 Bk / G 个 token
    return max(loads) / (batch * k / len(loads))


def a2a_bytes_per_token(k, gpus, hidden=HIDDEN, nbytes=BYTES):
    # @step:6 all-to-all：dispatch 把 token 的激活送给它的 k 个 expert，combine 再收回 k 份，(G − 1) / G 在别的卡上
    return 2 * k * hidden * nbytes * (gpus - 1) / gpus  # @hl:a2a


def replicate_hot_experts(loads, num_gpus, slots_per_gpu):
    # @step:7 冗余专家：先按编号连续地放，每张卡多出 slots_per_gpu − E / G 个槽；share[g][e] 是卡 g 替 expert e 算的 token
    per = len(loads) // num_gpus
    share = [{e: loads[e] for e in range(g * per, (g + 1) * per)} for g in range(num_gpus)]
    gpu = [sum(s.values()) for s in share]
    while True:
        # @step:8 最忙的卡上从最热的 expert 起，找一张还有空槽、还没有它、比最忙的卡闲的卡，取最闲的一张
        src = max(range(num_gpus), key=lambda g: gpu[g])
        move = None
        for e in sorted(share[src], key=lambda e: (-share[src][e], e)):
            free = [g for g in range(num_gpus)
                    if len(share[g]) < slots_per_gpu and e not in share[g]
                    and gpu[g] < gpu[src]]
            if free and share[src][e] > 0:
                move = e, min(free, key=lambda g: gpu[g])
                break
        if move is None:
            return gpu, share
        e, dst = move
        # 💡 挪过去的 token 不超过两张卡差距的一半，两张卡都不超过原来最忙的那张；平均分给副本做不到这一点
        y = min(share[src][e], (gpu[src] - gpu[dst]) / 2)
        share[src][e] -= y
        share[dst][e] = y
        gpu[src] -= y
        gpu[dst] += y
# @endregion


def run(experts, k, batch, gpus, skew=False):
    """图里的一组设置：E、k、batch、卡数、是否偏斜，返回各个读数"""
    g = min(experts, gpus)
    q = select_probs(experts, k, skew)
    tokens = tokens_per_expert(q, batch)
    active = active_experts(q, batch)
    loads = gpu_loads(tokens, g)
    a2a = a2a_bytes_per_token(k, g)
    return {'gpus': g, 'tokens': tokens, 'active': active, 'intensity': intensity(batch, k, active),
            'max_tokens': max(tokens), 'loads': loads, 'imbalance': imbalance(loads, batch, k),
            'a2a_token': a2a, 'a2a_step': a2a * batch}
```

前六个函数和 Task 5 的 `src/lib/moe-inference.ts` 是同一套规则（Design decision 8），`replicate_hot_experts` 只在 Python 一侧（图不复制 expert）。`replicate_hot_experts` 是增量的最小化最大值（Design decision 8）：每一步从最忙的卡上份额最大的 expert 起（份额一样时取编号小的），找还有空槽、还没有这个 expert、比最忙的卡闲的卡，取其中最闲的一张（一样闲时取编号小的），挪过去 $\min(x, (L_s - L_t)/2)$ 个 token；份额已经是 0 的 expert 不挪。每一步用掉一个槽，所以最多走 $GS - E$ 步就停。

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm run test:py -- solutions/inference/test_moe_inference.py`
Expected：`11 passed`。

Run: `npm run test:py`
Expected：`557 passed`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

先执行 `find solutions -name __pycache__ -prune -exec rm -rf {} +`。改之前 `cp solutions/inference/moe_inference.py .superpowers/sdd/8d-logs/moe_inference.py.bak`。每次只做一处改动（原文在文件里恰好出现一次），跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/inference/test_moe_inference.py -o addopts=`，看完 `cp .superpowers/sdd/8d-logs/moe_inference.py.bak solutions/inference/moe_inference.py` 改回去：
1. 均匀路由忘了乘 k：把 `return [k / experts] * experts` 改成 `return [1 / experts] * experts`。Expected：`3 failed, 8 passed`（均匀路由、被选中的 expert、读数）。
2. 偏斜时不截到 1：把 `c * w[e] > 1}` 改成 `c * w[e] > 1e9}`。Expected：`2 failed, 9 passed`（`test_skewed_routing_adds_up_to_k_caps_at_one_and_follows_the_ranks`、读数）。
3. 权重换成名次平方的倒数：把 `w = [1 / (r + 1) for r in skew_ranks(experts)]` 改成 `w = [1 / (r + 1) ** 2 for r in skew_ranks(experts)]`。Expected：`3 failed, 8 passed`（偏斜路由、被选中的 expert、读数）。
4. 不洗牌：把 `        r[i], r[j] = r[j], r[i]` 改成 `        r[i], r[j] = r[i], r[j]`。Expected：`2 failed, 9 passed`（偏斜路由、读数）。
5. 换一个数列：把 `x = (75 * x + 74) % 65537` 改成 `x = (75 * x + 73) % 65537`。Expected：`2 failed, 9 passed`（偏斜路由、读数）。
6. 被选中的 expert 数当成 Bk：把 `return sum(1 - (1 - p) ** batch for p in q)` 改成 `return sum(batch * p for p in q)`。Expected：`2 failed, 9 passed`（`test_active_experts_and_intensity`、读数）。
7. 卡比 expert 多时不截：把 `    gpus = min(gpus, len(tokens))` 改成 `    gpus = gpus`。Expected：`1 failed, 10 passed`（`test_expert_parallelism_places_contiguous_runs_and_uses_at_most_e_gpus`）。
8. expert 交错地分给各卡：把 `return [sum(tokens[g * per:(g + 1) * per]) for g in range(gpus)]` 改成 `return [sum(tokens[g::gpus]) for g in range(gpus)]`。Expected：`3 failed, 8 passed`（专家并行、`test_replication_conserves_tokens_respects_slots_and_never_raises_the_max`、读数）。
9. all-to-all 不扣掉本卡的：把 `* (gpus - 1) / gpus  # @hl:a2a` 改成 `* gpus / gpus  # @hl:a2a`。Expected：`2 failed, 9 passed`（`test_all_to_all_bytes`、读数）。
10. all-to-all 只算 dispatch：把 `return 2 * k * hidden` 改成 `return k * hidden`。Expected：`2 failed, 9 passed`（同上）。
11. 强度按 Bk / E 算：把 `'intensity': intensity(batch, k, active)` 改成 `'intensity': intensity(batch, k, experts)`。Expected：`1 failed, 10 passed`（读数）。
12. 卡的平均负载忘了乘 k：把 `return max(loads) / (batch * k / len(loads))` 改成 `return max(loads) / (batch / len(loads))`。Expected：`2 failed, 9 passed`（专家并行、读数）。
13. 强度忘了乘 k：把 `return batch * k / active  # @hl:ridge` 改成 `return batch / active  # @hl:ridge`。Expected：`2 failed, 9 passed`（被选中的 expert、读数）。
14. 挪的量不除以 2：把 `y = min(share[src][e], (gpu[src] - gpu[dst]) / 2)` 改成 `y = min(share[src][e], gpu[src] - gpu[dst])`。Expected：`4 failed, 7 passed`（`test_greedy_only_promises_no_worse`、`test_replication_by_hand`、`test_the_min_max_split_never_raises_the_busiest_gpu_where_an_even_split_does`、`test_ties_pick_the_lowest_index`）。
15. 平均分给副本：把 `y = min(share[src][e], (gpu[src] - gpu[dst]) / 2)` 改成 `y = share[src][e] / 2`。Expected：`3 failed, 8 passed`（手算的例子、平均分的反例、并列）。
16. 同一张卡可以放两个同样的副本：把 `slots_per_gpu and e not in share[g]` 改成 `slots_per_gpu`。Expected：`3 failed, 8 passed`（贪心只保证不变差、手算的例子、随机的守恒和槽位）。
17. 不看槽位：把 `if len(share[g]) < slots_per_gpu and e not in share[g]` 改成 `if e not in share[g]`。Expected：`2 failed, 9 passed`（手算的例子、随机的守恒和槽位）。
18. 副本放到最忙的那张：把 `move = e, min(free, key=lambda g: gpu[g])` 改成 `move = e, max(free, key=lambda g: gpu[g])`。Expected：`2 failed, 9 passed`（手算的例子、并列）。
19. 最热的 expert 没处放就停下：在 `                break` 这一行后面加一行 `            break`（缩进 12 个空格，跳出 `for e` 的循环以后接着跳出 `while`）。Expected：`1 failed, 10 passed`（`test_replication_by_hand`）。
20. 从最冷的 expert 起：把 `key=lambda e: (-share[src][e], e)` 改成 `key=lambda e: (share[src][e], e)`。Expected：`1 failed, 10 passed`（手算的例子）。
21. 份额一样时取编号大的 expert：把 `key=lambda e: (-share[src][e], e)` 改成 `key=lambda e: (-share[src][e], -e)`。Expected：`2 failed, 9 passed`（手算的例子、并列）。
22. 不要求目标比最忙的卡闲：把 `and gpu[g] < gpu[src]]` 改成 `]`（这一行只剩缩进和 `]`）。Expected：`1 failed, 10 passed`（`test_ties_pick_the_lowest_index`）。
23. 份额是 0 的 expert 也挪：把 `if free and share[src][e] > 0:` 改成 `if free:`。Expected：`1 failed, 10 passed`（`test_greedy_only_promises_no_worse`）。
24. 副本拿到的是剩下的份额：把 `share[dst][e] = y` 改成 `share[dst][e] = share[src][e]`。Expected：`4 failed, 7 passed`（手算的例子、随机的守恒、平均分的反例、并列）。

第 1 到 12 条和 Task 5 的 TS 一侧第 1 到 12 条是同一个错误，两边都抓得住。第 19 条的 `                break` 在文件里只有一处（16 个空格）。

恢复后 `cmp .superpowers/sdd/8d-logs/moe_inference.py.bak solutions/inference/moe_inference.py` 没有输出，再跑一次，`11 passed`。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/moe-inference.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'inference/moe-inference/';
const TITLE = 'MoE 推理：大规模专家并行、负载均衡与 attention–FFN 分离';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const LINES = {
  tpe: 'return [batch * p for p in q]',
  ridge: 'return batch * k / active',
  gpu: 'return [sum(tokens[g * per:(g + 1) * per]) for g in range(gpus)]',
  a2a: 'return 2 * k * hidden * nbytes * (gpus - 1) / gpus',
} as const;

const readouts = async (fig: Locator, want: Record<string, string>) => {
  for (const [key, text] of Object.entries(want)) await expect(fig.locator(`[data-v="${key}"]`), key).toHaveText(text);
};
const slider = (fig: Locator, name: string) => fig.getByRole('slider', { name, exact: true });
const press = async (fig: Locator, name: string, key: string, times = 1) => {
  const s = slider(fig, name);
  await s.focus();
  for (let i = 0; i < times; i++) await s.press(key);
};
const bars = async (fig: Locator, experts: number, hot: number, gpus: number, seps: number) => {
  await expect(fig.locator('.mie__bar')).toHaveCount(experts);
  await expect(fig.locator('.mie__bar--hot')).toHaveCount(hot);
  await expect(fig.locator('.mie__gpu')).toHaveCount(gpus);
  await expect(fig.locator('.mie__sep')).toHaveCount(seps);
};

/** 对准虚线外面的透明命中线：取线段上 at 处的一点，往下挪 dy 个单位（在 1 宽的虚线外、8 宽的命中线里），先确认这一点上最上面的是命中线 */
async function pointAtHit(page: Page, hit: Locator, mobile: boolean, at: number, dy: number) {
  await hit.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  const xy = await hit.evaluate(
    (el, [t, d]) => {
      const l = el as SVGLineElement;
      const [x1, y1, x2, y2] = [l.x1.baseVal.value, l.y1.baseVal.value, l.x2.baseVal.value, l.y2.baseVal.value];
      const [x, y] = [x1 + (x2 - x1) * t, y1 + (y2 - y1) * t + d];
      const m = l.getScreenCTM()!;
      return { x: m.a * x + m.c * y + m.e, y: m.b * x + m.d * y + m.f };
    },
    [at, dy],
  );
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy)).toBe('mie__hit');
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}

test('the explorable: the default, eight and sixty-four GPUs with the batch they gather, skewed routing, and more GPUs than experts', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  for (const [name, text] of [['expert 数 E', '256'], ['每个 token 选 k 个', '8'], ['batch（token 数）', '64'], ['专家并行的卡数', '8 张'], ['路由', '均匀']] as const) {
    await expect(slider(fig, name), name).toHaveAttribute('aria-valuetext', text);
  }
  await readouts(fig, { mean: '2', active: '222', per: '2.3', ai: '2.3', max: '2', bound: '受显存带宽限制', epg: '32', imb: '1', a2a: '196', step: '12.3' });
  await bars(fig, 256, 0, 8, 7);
  await expect(fig.locator('.mie')).toHaveAttribute('data-routing', '均匀');
  await press(fig, '路由', 'ArrowRight');
  await readouts(fig, { active: '145', ai: '3.53', max: '64', imb: '1.62' });
  await expect(fig.locator('.mie')).toHaveAttribute('data-routing', '偏斜');
  // moe-inf-compare：8 张卡、一步 512 个 token，均匀和偏斜
  await press(fig, '路由', 'Home');
  await press(fig, 'batch（token 数）', 'ArrowRight', 3);
  await readouts(fig, { mean: '16', active: '256', ai: '16', max: '16', imb: '1', step: '98' });
  await press(fig, '路由', 'ArrowRight');
  await readouts(fig, { active: '252', ai: '16.2', max: '512', imb: '1.62' });
  await bars(fig, 256, 4, 8, 7);
  // 64 张卡、一步 4096 个 token：卡多于 16 张时不画分隔线
  await press(fig, 'batch（token 数）', 'End');
  await press(fig, '专家并行的卡数', 'End');
  await readouts(fig, { mean: '128', ai: '128', max: '4096', bound: '受显存带宽限制', epg: '4', imb: '8.17', a2a: '221', step: '882' });
  await bars(fig, 256, 37, 64, 0);
  await press(fig, '路由', 'Home');
  await readouts(fig, { max: '128', imb: '1' });
  await bars(fig, 256, 0, 64, 0);
  // 8 个 expert、64 张卡：只用到 8 张，每个 token 选中全部 8 个，过了拐点
  await press(fig, 'expert 数 E', 'Home');
  await readouts(fig, { mean: '4096', active: '8', ai: '4096', bound: '受算力限制', epg: '1', a2a: '196', step: '784' });
  await bars(fig, 8, 8, 8, 7);
  await expect(fig.locator('.mie__row[data-hl="gpu"]')).toContainText('（卡比 expert 多，只用到 8 张）');
  await press(fig, '每个 token 选 k 个', 'Home');
  await readouts(fig, { mean: '512', ai: '512', a2a: '24.5', step: '98' });
  await press(fig, '专家并行的卡数', 'Home');
  await readouts(fig, { epg: '8', imb: '1', a2a: '0', step: '0' });
  await bars(fig, 8, 8, 1, 0);
  await expect(fig.locator('.mie__row[data-hl="gpu"]')).not.toContainText('只用到');
  expect(errors).toEqual([]);
});

test('pointing at the bars, the ridge, a GPU or a readout lights the same thing and its line of code', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  await point(fig.locator('.mie__bar').nth(100), mobile);
  await expect(fig.locator('.mie__bars[data-hl-on]')).toHaveCount(1);
  await expect(fig.locator('.mie__row[data-hl-on] [data-v="mean"]')).toHaveText('2');
  await expect(lit).toContainText(LINES.tpe);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  // 拐点的虚线外面有一条透明的命中线
  await pointAtHit(page, fig.locator('.mie__ridge .mie__hit'), mobile, 0.5, 3);
  await expect(fig.locator('.mie__ridge[data-hl-on]')).toHaveCount(1);
  await expect(fig.locator('.mie__row[data-hl-on] [data-v="bound"]')).toHaveText('受显存带宽限制');
  await expect(lit).toContainText(LINES.ridge);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  await point(fig.locator('.mie__gpu').nth(2), mobile);
  await expect(fig.locator('.mie__gpus[data-hl-on]')).toHaveCount(1);
  await expect(fig.locator('.mie__row[data-hl-on] [data-v="epg"]')).toHaveText('32');
  await expect(lit).toContainText(LINES.gpu);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  // all-to-all 只有读数和代码
  await point(fig.locator('.mie__row[data-hl="a2a"]'), mobile);
  await expect(lit).toContainText(LINES.a2a);
  await expect(page.locator('[data-hl-on]')).toHaveCount(2);
});

test('each linked line of the code lights its part of the figure', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  await hydrate(page, FIG);
  const code = page.locator(CODE);
  for (const [key, n] of [['tpe', 3], ['ridge', 3], ['gpu', 3], ['a2a', 2]] as const) {
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('the code is the model of the figure plus the replication, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/inference/moe_inference.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def select_probs(experts, k, skew=False):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(9); // 8 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(4);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「PD 分离：prefill 与 decode 分到不同的 GPU」那一页');
});

test('the hot experts keep the accent colour, the ridge the warning colour and the GPUs the latent colour in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  await press(fig, '路由', 'ArrowRight');
  await press(fig, 'batch（token 数）', 'End');
  await expect(fig.locator('.mie__bar--hot')).toHaveCount(37);
  const accent = await tokenColor(page, '--accent');
  const fill = (l: Locator) => l.evaluate((el) => getComputedStyle(el).fill);
  const stroke = (l: Locator) => l.evaluate((el) => getComputedStyle(el).stroke);
  expect(await fill(fig.locator('.mie__bar--hot').first())).toBe(accent);
  expect(await fill(fig.locator('.mie__bar:not(.mie__bar--hot)').first())).toBe(await tokenColor(page, '--viz-muted'));
  expect(await stroke(fig.locator('.mie__ridge-l'))).toBe(await tokenColor(page, '--warn'));
  expect(await fill(fig.locator('.mie__gpu').first())).toBe(await tokenColor(page, '--viz-latent'));
  expect(await stroke(fig.locator('.mie__mean'))).toBe(await tokenColor(page, '--text'));
  expect(await fig.locator('[data-v="imb"]').evaluate((el) => getComputedStyle(el).color)).toBe(accent);
});

test('the figure fits, the labels fit their slots, and the sliders line up', async ({ page }) => {
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  await expectFiguresFit(page);
  // 两行标题从 x = 36 起，留在 300 宽的图里（右边留 1.5）；刻度右对齐在 x = 33；轴名居中在柱的宽度 256 里。64 张卡时轴名最长
  await press(fig, '专家并行的卡数', 'End');
  await expect(fig.locator('.mie__axis')).toHaveText('expert 0 到 255，按编号连续地分给 64 张卡');
  const m = await fig.evaluate((root) => {
    const len = (t: Element) => (t as SVGTextContentElement).getComputedTextLength();
    const all = (sel: string, room: number) => [...root.querySelectorAll(sel)].map((t) => ({ label: t.textContent, len: len(t), room }));
    return [...all('.mie__title', 300 - 36 - 1.5), ...all('.mie__ax', 33 - 1), ...all('.mie__axis', 292 - 36)];
  });
  expect(m.length).toBe(2 + 4 + 1);
  for (const x of m) expect(x.len, `"${x.label}"`).toBeLessThanOrEqual(x.room);
  await expectFiguresFit(page);
  const rows = await fig.locator('.viz-slider').evaluateAll((els) =>
    els.map((el) => {
      const name = el.querySelector('.viz-slider__label span')!;
      const range = el.querySelector('input[type="range"]')!;
      return { name: name.getBoundingClientRect().height / parseFloat(getComputedStyle(name).fontSize), box: el.getBoundingClientRect().left, left: range.getBoundingClientRect().left };
    }),
  );
  expect(rows).toHaveLength(5);
  for (const r of rows) expect(r.name).toBeLessThan(2);
  const sameColumn = rows.filter((r) => Math.abs(r.box - rows[0].box) < 1);
  expect(sameColumn.length).toBeGreaterThan(1);
  for (const r of sameColumn) expect(Math.abs(r.left - rows[0].left)).toBeLessThan(1);
});

test('the glossary sends EP here; moe-basics points here in its trade-offs, and moe-basics, moe-load-balancing and pd-disaggregation are related both ways', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('#gl-ep')).toHaveCount(1);
  await expect(page.locator('#gl-ep .gl-pop__link')).toHaveCount(0); // 当前页就是详解
  const others = ['architectures/moe-basics', 'architectures/moe-load-balancing', 'inference/pd-disaggregation'];
  await expect(page.locator('#related a')).toHaveCount(others.length);
  for (const other of others) {
    await expect(page.locator(`#related a[href$="${other}/"]`), other).toHaveCount(1);
    await page.goto(`${other}/`);
    await expect(page.locator('#related a[href$="inference/moe-inference/"]'), other).toHaveCount(1);
    await page.goto(URL);
  }
  await page.goto('architectures/moe-basics/');
  await expect(page.locator('#interview .qi[data-qid="moe-basics-tradeoffs"]')).toContainText(`「${TITLE}」那一页`);
});

test('the inference module lists moe-inference fourteenth, with code', async ({ page }) => {
  await page.goto('inference/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(12, 14)).toEqual(['activation-fp8-fp4', 'moe-inference']);
  await expect(page.locator('article[data-topic="moe-inference"]')).toContainText('5 道面试题 · 含手撕');
});
```

拐点的虚线外面有一条 8 宽的透明命中线（Task 5），`pointAtHit` 对准命中线里、虚线外的一点（线段的中点往下 3 个单位），先确认这一点上最上面的元素是命中线。all-to-all 只有读数和代码一行，所以点亮的元素是 2 个，其余三个 key 是 3 个（图里的一组元素、一行读数、一行代码）。读数是 Task 5 的 `fmtNum` 取过的：默认这一步 12.3 MiB（精确值 12.25），64 张卡时每个 token 221 KiB（精确值 220.5）。

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/moe-inference.spec.ts`
Expected：`75 page(s) built`；`16 failed`（页面还不存在）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 8: 写页面**

新建 `src/content/topics/inference/moe-inference.mdx`：

```mdx
---
title: MoE 推理：大规模专家并行、负载均衡与 attention–FFN 分离
module: inference
order: 14
summary: 'decode 时每个 token 只经过 k 个 expert，一步进来 B 个 token 时每个 expert 平均只分到 Bk/E 个，expert 的矩阵乘受显存带宽限制。大规模专家并行把 expert 分到几十上百张卡上，汇集很多个 attention 实例的 token，让每个 expert 分到更多 token，每张卡也只放几个 expert、腾出显存给 KV cache；代价是每层两次 all-to-all，卡越多越难均衡，推理时按统计的负载复制热门 expert。attention 与 FFN 分离把两种模块放到不同的 GPU 上各自扩展，比大规模专家并行好不好要看硬件和模型。显存放不下时还可以把 expert 放在主机内存里按需拷贝'
keyPoints:
  - '为什么强度低：一层有 $E$ 个 expert、每个 token 选 $k$ 个、这一步一共进来 $B$ 个 token，均匀路由时每个 expert 平均分到 $Bk/E$ 个。$n$ 个 token 乘一个 BF16 的 expert 矩阵，每读 1 字节权重做 $n$ 次运算，强度约为 $n$（本页的推导）。`DeepSeek-V3` 的 $E = 256$、$k = 8$，$B = 64$ 时每个 expert 平均只有 2 个 token；它的报告说 decode 时每个 expert 的 batch 通常在 256 个 token 以内，瓶颈是访存（2412.19437 §3.4.2）'
  - '大规模专家并行（EP）：attention 复制成很多个数据并行的实例，各自管自己那批请求的 KV cache；每个 MoE 层前后各做一次 all-to-all，把所有实例的 token 送到 expert 所在的卡、再收回来，$B$ 是所有实例加起来的 token 数。`DeepSeek-V3` 在 H800 集群上先分开 prefill 和 decode，prefill 的最小单元是 4 个节点 32 张卡、32 路专家并行，decode 是 40 个节点 320 张卡、320 路专家并行，每张卡只放一个 expert，另外 64 张卡放冗余 expert 和共享 expert（§3.4）'
  - '推理时的负载均衡：训练时的均衡管不到推理时换了领域的输入（2412.19437 §4.5.3），`DeepSeek-V3` 按线上统计的负载周期性地（例如每 10 分钟）选出热门 expert 复制，prefill 每张卡放 8 个原来的加 1 个冗余的，只在节点内重排、不增加跨节点的 all-to-all。开源的 `EPLB` 按给定的负载决定复制谁、怎么装到卡上，每个 expert 的负载平均分给它的副本；2603.28768 发现这样常常复制过多，副本占的显存挤掉 KV cache，吞吐反而下降'
  - 'attention 与 FFN 分离：decode 时 attention 要读每个请求自己的 KV cache（MHA、GQA 时受显存带宽限制），FFN 的权重是所有 token 共用的。MegaScale-Infer（2504.02263）在每一层把两者放到不同的 GPU 上，attention 用数据并行复制、expert 用专家并行，各自扩展，用 3 个或更多 micro-batch 的乒乓流水线把通信也藏起来。它只测 decode，`Scaled-MoE`（317B）上每张卡的吞吐最多是 TensorRT-LLM 的 1.90 倍（80 GB 的 Ampere GPU、BF16、生产的请求、token 间隔不超过 150 毫秒）'
  - '分离不一定更好：2602.09721 用解析模型算出（不是实测），在 H800 这类普通集群上增加 FFN 实例，硬件算力利用率被跨节点带宽卡住，按节点为单位扩展也更怕负载不均，多数配置下不如大规模专家并行；带宽充足的超节点、粗粒度的 expert、稀疏度低的模型才更可能受益。2605.28302 在 128 张 B200 上按模型估算，吞吐上多数情况是单节点 8 张卡的副本最好，延迟上分离都最好。显存放不下全部 expert 时把它们放在主机内存、按需拷到 GPU，用预测、缓存和低精度的副本减轻拷贝（2410.17954、2411.01433）'
stats:
  - { value: "2 个", label: "E = 256、每个 token 选 8 个、这一步 64 个 token 时，每个 expert 平均分到的 token（Bk/E）" }
  - { value: "320 张卡", label: "DeepSeek-V3 decode 的最小部署单元：40 个节点，MoE 用 320 路专家并行，每张卡放一个 expert（H800，技术报告 3.4.2 节）" }
  - { value: "1.14 倍", label: "按层、按收益在显存预算内复制 expert（2603.28768）相对 DeepSeek 开源的负载均衡器的平均 goodput，最多 1.2 倍。8 个节点 64 张 A100、DeepSeek-R1 和 Kimi-K2（BF16）、SGLang v0.4.8、输入 4096 输出 256" }
questions:
  - id: moe-inf-calc
    type: 计算
    q: 一层 MoE 有 256 个 routed expert，每个 token 选 8 个，hidden 维度 $d = 7168$，每个 expert 是 SwiGLU、中间维度 $f = 2048$，权重和激活都是 BF16。decode 的一步一共有 64 个 token 进这一层（专家并行组里所有 attention 实例加起来），均匀路由时每个 expert 平均分到几个 token，expert 矩阵乘的算术强度约多少？要过本页假设的 GPU 的拐点 150，一步要多少个 token？专家并行 8 张卡时，每个 token 每层的 all-to-all 是多少字节？一个 expert 的权重多大，8 张卡和 320 张卡时每张卡要放多少？
    a: |
      **每个 expert 的 token。** 每个 token 选 8 个，一共 $64 \times 8 = 512$ 次分配，平均分到 256 个 expert，每个 $512/256 = 2$ 个。这是平均：一步只有 64 个 token 时，有的 expert 一个都没分到，被选中的约 $256\,(1 - (31/32)^{64}) \approx 222$ 个，平均各分到 $512/222 \approx 2.3$ 个，本页的图默认就是这个设置。

      **算术强度。** 一个 expert 的一个矩阵是 $d \times f$，$n$ 个 token 乘它要 $2ndf$ 次运算，读 $2df$ 字节的权重，强度是 $n$；SwiGLU 的三个矩阵都一样（$6ndf / 6df$）。所以强度约 2.3，离拐点 150 很远，这一步 expert 的时间几乎都在读权重。激活的读写 $2n(d + f)$ 字节，$n$ 小时可以不计。

      **过拐点要多少 token。** 每个 expert 要分到约 150 个，$B \ge 150 \times 256 / 8 = 4800$。一个 attention 实例的 batch 受它的 KV cache 显存限制，单靠一个实例很难凑到这么多，所以要把很多个实例的 token 汇到同一组 expert 上，这就是大规模专家并行。`DeepSeek-V3` 的报告说它 decode 时每个 expert 的 batch 通常在 256 个 token 以内，瓶颈是访存（2412.19437 §3.4.2）。

      **all-to-all。** dispatch 把每个 token 的激活（$d$ 个 BF16，14,336 字节）送给它的 8 个 expert，combine 再把 8 份结果送回来，一共 $2 \times 8 \times 14{,}336 = 229{,}376$ 字节；8 张卡时平均 $7/8$ 落在别的卡上，200,704 字节，即 196 KiB，一步 64 个 token 是 12.25 MiB（图的读数取三位有效数字，写 12.3）。这是上界：实现里一个 token 送到同一张卡（或同一个节点）的几个 expert 时只送一份；`DeepSeek-V3` 训练时让每个 token 最多送到 4 个节点（§3.2.2），dispatch 用 FP8、combine 用 BF16（§3.3.3），推理时的精度报告没写。

      **权重和显存。** 一个 expert 有 $3df = 44{,}040{,}192$ 个参数，BF16 约 88 MB。8 张卡时每张卡每层放 32 个，约 2.8 GB，58 个 MoE 层就是约 163 GB，一张 80 GB 的卡放不下；320 张卡、每张卡每层一个时约 5.1 GB（按 BF16 推算的；`DeepSeek-V3` 共 61 层，前 3 层是稠密的 FFN，§4.2）。每张卡放的 expert 越少，留给 KV cache 的显存越多，每个 attention 实例的 batch 也能更大。
  - id: moe-inf-wide-ep
    type: 概念
    q: 大规模专家并行是怎么做的？它解决什么问题，代价是什么？以 `DeepSeek-V3` 的部署为例。
    a: |
      **做法。** decode 时一个 attention 实例的 batch 受它的 KV cache 显存限制，一步进来的 token 有限。大规模专家并行（业界叫 `wide EP`）把 attention 复制成很多个数据并行的实例，每个实例管自己那批请求；expert 分散到很多张卡上，每张卡只放几个。每个 MoE 层前后各做一次 all-to-all：dispatch 把所有实例的 token 送到它们选中的 expert 所在的卡，combine 再把结果送回去。每个 expert 收到的是所有实例的 token，$Bk/E$ 里的 $B$ 是所有实例加起来的数；2602.09721 的说法是把多个数据并行域的 batch 汇成一个专家并行的 batch（§1）。每张卡放的 expert 少了，权重占的显存也少，KV cache 能放得更多。

      **`DeepSeek-V3` 的部署（2412.19437 §3.4，H800 集群，节点内 NVLink、节点间 InfiniBand）。** 先把 prefill 和 decode 分开（见「PD 分离：prefill 与 decode 分到不同的 GPU」那一页），两边各自定并行方式。

      - **prefill。** 最小单元 4 个节点 32 张卡。attention 用 4 路张量并行加序列并行、8 路数据并行，张量并行只开 4 路，通信开销不大；MoE 用 32 路专家并行，报告说这样能保证每个 expert 处理的 batch 足够大。all-to-all 和训练时一样，先经 InfiniBand 跨节点，再在节点内经 NVLink 转发。
      - **decode。** 最小单元 40 个节点 320 张卡。attention 用 4 路张量并行加序列并行、80 路数据并行，MoE 用 320 路专家并行，每张卡只放一个 expert，另外 64 张卡放冗余 expert 和共享 expert（报告没说两者各占几张）。dispatch 和 combine 直接点对点地走 InfiniBand，为了延迟低。decode 时把共享 expert 当成一个总会被选中的 routed expert，每个 token 选 9 个。
      - 训练时是 64 路专家并行、跨 8 个节点（§3.2），和推理时的 32 路、320 路不是一回事。

      **代价。**

      - **通信。** 每层两次 all-to-all，都在 decode 的关键路径上。卡越多，一个 token 的激活越多地落在别的卡上（图里 8 张卡 196 KiB、64 张卡 221 KiB），而且要跨节点。`DeepSeek-V3` 用两个计算量相近的 micro-batch 交错：prefill 里一个的 attention 和 MoE 与另一个的 dispatch、combine 重叠，这是部署了的；decode 里让一个的 attention 和另一个的 dispatch、MoE、combine 重叠，报告写的是「还在探索」（§3.4.2）。
      - **负载不均。** 这一层要等最忙的卡。每张卡只放几个 expert 时，热门和冷门的 expert 很难在同一张卡上互相抵消：图里偏斜路由时，8 张卡（每张 32 个 expert）最忙的是平均的 1.62 倍，64 张卡（每张 4 个）是 8.17 倍。2603.28768（§3.2）在 `DeepSeek-R1` 和 `Kimi-K2` 上也观察到卡越多越不均衡。attention 一侧也不均：各实例的序列长度不同，同样的 batch 用时也不同，而所有实例每层都要同步（2602.09721 叫它数据并行的不均衡，MegaScale-Infer 的 v4 §8 也讲了这个现象）。
      - **部署单元大。** 报告在局限里自己说，推荐的部署单元比较大，对小团队是负担（§6）。

      **追问：卡数能随负载伸缩吗？** 2026 年的 FastEEP（2610.18451，只看了摘要）开头就说，大规模专家并行已经是 MoE 生产部署的标准配置。它要解决的是扩缩容：加减整个服务实例不够灵活，往往要在一个实例里改专家并行组的大小。摘要说它的扩缩容比现有的基于 vLLM 的做法快 4.5 到 11.7 倍，比的是改配置的速度，不是服务的吞吐；摘要没写模型和 GPU。
  - id: moe-inf-replicate
    type: 手撕
    q: 推理时怎样按负载复制热门 expert？用纯 Python 写 `replicate_hot_experts(loads, num_gpus, slots_per_gpu)`，输入每个 expert 统计到的 token 数、卡数和每张卡的槽位，输出每张卡的负载和每张卡替各个 expert 算多少 token。怎样保证复制以后最忙的卡不会更忙？`EPLB` 是怎么做的，复制多了为什么反而变慢？怎样测试？
    a: |
      **做法（本页「手撕」一节的代码）。** 记 $S$ 为每张卡的槽位数。

      1. 先按编号连续地放：卡 $g$ 放第 $gE/G$ 到 $(g+1)E/G - 1$ 个 expert，每张卡还空 $S - E/G$ 个槽。`share[g][e]` 记卡 $g$ 替 expert $e$ 算多少 token。
      2. 每一步找最忙的卡，从它上面最热的 expert 起（份额已经是 0 的跳过），找还有空槽、还没有这个 expert、比最忙的卡闲的卡，取其中最闲的一张，在那里放一个副本。
      3. 挪过去 $y = \min(x, (L_s - L_t)/2)$ 个 token，$x$ 是这个 expert 在最忙的卡 $s$ 上的份额，$L_s$、$L_t$ 是两张卡的负载。总数不变。
      4. 最忙的卡上的 expert 都没处放（别的卡没有空槽，或者有空槽的卡上已经有它、或者不比最忙的卡闲）时停下。每一步用掉一个槽，最多走 $GS - E$ 步。

      **为什么最忙的卡不会更忙。** 每一步只从最忙的卡挪到一张比它闲的卡，挪的量不超过差距的一半：$L_s - y \ge L_t + y$，两张卡都不超过原来的 $L_s$，别的卡不变，所以每一步以后最大值都不增。这是按统计的 token 数说的，不是时间，见下面「容易错的地方」。

      **`EPLB` 怎么做（DeepSeek 开源的负载均衡器，看了 `README` 和 `eplb.py`）。** 负载是输入，怎么估计不在这个仓库的范围里，`README` 说常见的做法是历史统计的滑动平均。它先定每个 expert 几个副本：每次给「每个副本分到的负载」最大的 expert 加一个，让副本的最大负载尽量小；每个 expert 的负载平均分给它的副本。再把副本从重到轻装到卡上，每个放进还有空位的、最轻的卡，每张卡的个数一样。节点数能整除 expert 的组数时先按组分到节点、再在节点内复制和装卡（`README` 说专家并行规模较小的 prefill 可以用），否则全局地复制和装卡（规模较大的 decode 可以用）。

      **平均分的反例。** 卡 0 放 expert A（10 个 token），卡 1 放 B（9.5 个）和一个空槽，给 A 在卡 1 上加一个副本。平均分时卡 0 是 5、卡 1 是 $9.5 + 5 = 14.5$，比原来最忙的 10 还忙；按上面的规则只挪 0.25，两张卡都是 9.75。不平均地分要 dispatch 按比例送 token；MegaScale-Infer 的放置（§6）就把一个 expert 的 token 按比例分给它的副本，目标是让每张卡的代价的最大值最小。

      **复制多了为什么变慢。** 副本占显存。2603.28768（`CRAFT`，以 v2 为准，标题和 v1 不同）里的 `EPLB` 基线每层给每张卡一个副本，层数多的大模型上这很占显存：KV cache 的容量降了 19%、75%、24%（`DeepSeek-R1` 8 个节点、`Kimi-K2` 6 个节点和 12 个节点），能同时跑的请求随之下降，`Kimi-K2` 6 个节点时 `EPLB` 的 goodput 比不复制还低（§5.3）。`CRAFT` 按层估计复制的收益，在显存预算内用动态规划分配每层的副本数，相对 `EPLB` 的 goodput 平均 1.14 倍、最多 1.2 倍（8 个节点 64 张 A100-80GB，`DeepSeek-R1` 和 `Kimi-K2`，BF16，SGLang v0.4.8，输入 4096、输出 256；goodput 是排队变长以前能持续的最大吞吐）。收益来自 prefill 和 TTFT，decode 的 token 间隔不变（附录 C）：decode 时 token 不多，attention 占的时间更多。

      **容易错的地方。**

      - 副本要放到最闲的、有空槽的、还没有这个 expert 的卡上；同一张卡放两个同样的副本没有用。
      - 最热的 expert 在别的卡上都有副本、没处放时，要接着看这张卡上的下一个 expert，不要直接停下（下面手算的例子第 4 步就是这样）。
      - token 数不等于时间：decode 时 expert 的矩阵乘受显存带宽限制，副本要在新的卡上再读一遍整个 expert 的权重，原来那张卡也照样要读。MegaScale-Infer 的代价函数里，每个 expert 的代价不低于一个下限（§6）。
      - 副本放到别的节点会增加跨节点的通信：`DeepSeek-V3` 只在节点内重排（§3.4.1），`EPLB` 的分层策略也只在节点内复制。

      **怎么测。**

      - 均匀路由时每个 expert 正好 $Bk/E$。
      - 复制前后总 token 数不变，每个 expert 在各卡上的份额加起来等于它的负载，每张卡的 expert 数不超过槽位。
      - 随机的负载、卡数和槽位下，最忙的卡不超过按编号连续放时最忙的卡。
      - 手算的例子：负载 $(8, 1, 1, 1, 1, 1, 1, 2)$、4 张卡、每张 3 个槽。按编号放是 $(9, 2, 2, 3)$；卡 0 上的 expert 0 先分 3.5 给卡 1、1.75 给卡 2，卡 1 再从它分到的 3.5 里分 1.25 给卡 3；第 4 步卡 1 上的 expert 0 没处放了，改把 expert 2 的 0.25 分给卡 0；最后是 $(4, 4, 3.75, 4.25)$，不是最优的 $(4, 4, 4, 4)$，贪心只保证不变差。
      - 上面的反例：按这里的规则两张卡都是 9.75，平均分是 14.5。
      - 并列时取编号小的卡和 expert。

      **追问：负载会变，副本要跟着变吗？** `DeepSeek-V3` 按统计周期性地重选；它还在探索动态冗余，每张卡放更多的 expert（例如 16 个）、每一步只激活 9 个，在每层的 all-to-all 之前现算全局最优的路由（§3.4.1）。MegaScale-Infer 观察到 decode 时 expert 的负载在 batch 之间比较稳定、prefill 时波动更大，所以 decode 用静态或定期的均衡、prefill 调得更勤（v4 §8，一层、一小段时间里的四个 batch）。2026 年的 2612.06435（只看了摘要，标题是「Exploiting Learned Routing Patterns for Efficient Mixture-of-Experts Inference」）的 ExpertScaler 用指数滑动平均跟踪每层的负载，在显存预算内复制持续热门的 expert，把 token 送到本地的副本。它的路由是把每层的 router 直接作用在 token 的 embedding 上得到的，不是真的跑过整个模型。两个 8 张 H100 的节点上、副本按 profiling 选好以后固定，真实文本上 `DeepSeek-V3` 的跨节点传输降了 48% 到 72%，10 个 routed expert 层叠起来最多快 1.16 倍（相对 `GPUDirect-TCPXO` 传输）和 1.89 倍（相对 `TCP` 传输）；副本每张卡占 10 到 11 GB，85 到 187 个 batch 就能收回拷贝的成本。
  - id: moe-inf-compare
    type: 对比
    q: 对照本页「图示」一节，$E = 256$、$k = 8$，比较两种部署：8 张卡、每张卡上的 attention 一步 64 个 token（这一步一共 512 个），和 64 张卡、同样每张 64 个（一共 4096 个）。均匀和偏斜路由下，每个 expert 的 token、算术强度、每张卡的 expert 数、最忙的卡和 all-to-all 各是多少？再比较大规模专家并行和 attention 与 FFN 分离，各自怎样让 expert 分到更多 token，代价是什么，什么时候哪种好？
    a: |
      **图上的数（示意）。** batch 512、8 张卡、均匀路由：每个 expert 16 个 token，256 个都被选中，强度 16，每张卡 32 个 expert，最忙的卡就是平均，每个 token 每层跨卡 196 KiB，这一步 98 MiB。batch 4096、64 张卡：每个 expert 128 个，强度 128，仍然受显存带宽限制（拐点 150），每张卡 4 个 expert，221 KiB、882 MiB。卡多了 8 倍，进来的 token 也多了 8 倍，每个 expert 的 batch 和强度都是原来的 8 倍，每张卡每层要读的 expert 权重却从 32 个降到 4 个。

      **切到偏斜。** 最热的 expert 的概率截到 1，每个 token 都选它：512 个 token 时它分到 512 个，4096 个时分到 4096 个；过了拐点的 expert 分别有 4 个和 37 个（图里主色的柱）。强度（被选中的 expert 平均的 token）几乎不变，16.2 和 128。最忙的卡差别很大：8 张卡时是平均的 1.62 倍，64 张卡时 8.17 倍。每张卡 32 个 expert 时热门和冷门的落在同一张卡上互相抵消，每张卡 4 个时最热的那个 expert 几乎占满一张卡的负载。所以卡越多越需要冗余 expert。

      **图没有算的。** 图只算 token 数，不算时间：没有 attention 和通信的时间，all-to-all 按 token 平均地分在各卡上算，也没有按卡或按节点合并发送；expert 按编号连续地放，不复制。

      **attention 与 FFN 分离（MegaScale-Infer，2504.02263，以 v4 为准）。** 思路同样是把很多 attention 的 token 汇到 expert 上，但 attention 和 expert 放在不同的 GPU 上：attention 节点用数据并行复制，存 KV cache；expert 节点每个放一个 expert，节点内用张量并行。两边的资源需求不同：decode 时 attention 要读每个请求自己的 KV cache（论文假设 GQA），batch 再大也省不了这部分读取；expert 的权重所有 token 共用，token 一多就受算力限制。分开以后两边可以各自选卡的数量和型号，比如 attention 用 H20、expert 用 `L40S`（论文给 attention 挑单位价格的显存带宽和容量高的卡）。为了把 attention 和 expert 之间的通信也藏起来，至少要 3 个 micro-batch 乒乓地在两边流转（§4.1），`DeepSeek-V3` 那种两个 micro-batch 的重叠不够；论文也说这样不降低单个 micro-batch 的延迟。通信变成 M 个发送方对 N 个接收方，不再是对称的 all-to-all，它为此写了专门的通信库。

      **它的数（只测 decode）。** 每张卡的 decode 吞吐最多是 TensorRT-LLM 的 1.90 倍、vLLM 的 7.11 倍，都在 `Scaled-MoE` 上（317B，论文把 expert 加多的自有模型），对手在两个节点上跑、主要靠张量并行（TensorRT-LLM 的 expert 层也支持专家并行）；80 GB 的 Ampere GPU、BF16、生产的请求（输入和输出的中位数 571 和 159 个 token）、token 间隔不超过 150 毫秒。v4 加了带 prefill 的端到端结果，最多 1.18 倍。H20 加 `L40S` 的异构部署，单位成本的 decode 吞吐最多是 H20 上 TensorRT-LLM 的 1.86 倍（引言写的是 1.7 倍）。它的对手不是大规模专家并行。

      **和大规模专家并行比（2602.09721、2605.28302）。** 2602.09721 是解析的（只实测了分组的矩阵乘）：在 H800 这类不是超节点的集群上，FFN 实例数达到每个 token 选的 expert 数以后，每张卡能收到的 token 被跨节点带宽封顶，再加 FFN 实例硬件算力利用率也不升（它叫「dead zone」）；它算出这时分离的利用率上限是 33.1%，而按 DeepSeek 公开的数据估计大规模专家并行约 60%。分离按节点为单位扩展，数据并行和专家并行的不均衡都更难补，多数配置下比大规模专家并行吃亏。带宽充足的超节点（`GB200`、`GB300`）、粗粒度的 expert（`Step3` 的 expert 维度 5120 对 `DeepSeek-V3` 的 2048）、稀疏度低的模型才更可能受益。2605.28302 在 128 张 B200 上按模型估算（不是实测）：吞吐上多数情况是 16 个单节点 8 张卡的副本最好（节点内专家并行），分离只在 `GPT-OSS-120B` 的对话负载上吞吐最好；延迟上分离在每个设置里都最好。它没有单列一个跨节点的大规模专家并行基线。

      **怎么选。** 大规模专家并行靠很多个 attention 实例凑 batch，attention 和 expert 在同一张卡上，代价是 all-to-all 和不均衡；分离让两边各自选规模和卡型，代价是按节点凑整、要更多 micro-batch 和专门的通信，两边的时间还要配平。在普通集群、细粒度 expert 的模型上，上面的分析和估算多半站在大规模专家并行一边；看重延迟、上下文很长（不分离时一张卡的显存放不下）、用异构硬件或超节点时，分离更有机会。

      **追问：在 `GB200 NVL72` 这种机柜级的 NVLink 上呢？** 2026 年的 `FastAFD`（2611.07149，只看了摘要）说，以前的结果用的是别的硬件、更窄的共置基线或解析模型，而生产引擎在这类系统上用的是大规模专家并行。它在 `GB200 NVL72` 上让一个 micro-batch 的 MoE 和另一个的 attention 重叠，和调到最好的 vLLM 大规模专家并行比，`Qwen3` 上吞吐最多高 1.17 倍、`Qwen3.5` 上 1.16 倍，`MiniMax-M2.5` 上持平（摘要没写模型大小、卡数和延迟要求）。它的解析模型只用共置时的 profile 就能把吞吐预测到 3% 以内，把加速拆成 batch 增益（attention 的卡不放 expert 权重，batch 更大）、重叠增益和分离代价（分给 expert 的卡）；投机解码对 expert 较轻的模型最有利，再多 8%。
  - id: moe-inf-offload
    type: 开放
    q: 显存放不下全部 expert 时（比如一张消费级显卡跑 `Mixtral-8x7B`），可以把 expert 放在主机内存里按需拷到 GPU。瓶颈在哪里？有哪些办法减轻拷贝，各自的代价是什么？
    a: |
      **瓶颈是拷贝。** `HOBBIT`（2411.01433）的测量：`Mixtral-8x7B` 的一层经 PCIe 4.0（32 GB/s）从主机内存拷到 GPU 约 80 毫秒，在 `RTX 4090` 上算这一层只要约 3 毫秒；expert 卸载以后，拷贝占一层总时间的约 85.5%（`RTX 4090`）和 94.5%（`Jetson AGX Orin`）。batch 1 时 decode 一步只算一个 token，拷进来的 expert 很快又要换掉。

      **几种办法。**

      - **缓存热门的 expert。** GPU 上留一部分 expert，按 LRU 之类的规则换；命中率取决于路由的局部性。
      - **预测、预取。** 提前猜后面几层要用哪些 expert，让计算和拷贝重叠。ExpertFlow（2410.17954，以 v2 为准，标题和 v1 不同）用一个 7.21 MB 的 T5 式小模型一次预测所有 MoE 层的路由（不改模型自己的路由，猜错了运行时纠正），再把路由相近的 token 在相邻两个 batch 之间重新分组，让每个 batch 用到的 expert 更集中。它在一张 A40（48 GB）上测：「最多快 10 倍」是 `Switch-128`（128 个 expert 的 Switch Transformer）只缓存 4 个 expert 时相对 `SE-MoE` 的 9.99 倍；在 `Mixtral-8x7B`、`Qwen1.5` 和 `DeepSeek-MoE` 上，相对按 LRU 缓存的 Cache-MoE 最多是 1.99 倍、2.12 倍和 1.94 倍（论文没写权重的精度和序列长度）。`HOBBIT` 用当前层的门输入和后面几层的门预测下一层的 expert，`Mixtral-8x7B` 上平均猜中 96%；但单独用预取时 decode 几乎不加速（1.01 倍），因为拷贝一旦开始就不能打断，猜错的代价是一次完整的拷贝。
      - **低精度的副本、跳过不重要的 expert。** `HOBBIT` 在缓存不命中、门权重又不大时拷一份低精度的 expert（16 位的模型换成 4 位整数，8 位的换成 2 位），门权重很小的直接跳过：`Mixtral-8x7B` 上 67% 的选择用高精度、30% 用低精度、3% 跳过。两个数据集上准确率下降不超过 1%（GSM8K 0.52 到 0.51）。摘要的「最多 9.93 倍」其实是 `Phi-MoE` 在 `Jetson AGX Orin` 上（8 位整数的模型、2 位的替代、batch 1）相对 MoE-Infinity 的平均 decode 加速，`Mixtral-8x7B` 在同一设置下是 3.64 倍；`RTX 4090`（16 位加 4 位）上相对 MoE-Infinity 是 2.30 倍和 3.92 倍。代价是输出不再和原模型完全一样。

      **怎么取舍。** 拷贝的带宽是硬约束，一步要拷的 expert 越多越慢。batch 一大，被选中的 expert 就多（本页的图里 batch 64 时 256 个 expert 有约 222 个被选中），预测和缓存能省的就有限；上面两篇测的都是一张卡，`HOBBIT` 是 batch 1。

      **追问：缓存满了换掉哪一个？** 2026 年的 2611.15842（只看了摘要）在真的做 CPU 到 GPU 拷贝的测试里（`OLMoE-1B-7B`、`L40S`）发现，让 router 在几个 token 里尽量用同一组 expert、因而比 LRU 缓存解码得快的那些策略，下一个 token 的 loss 都至少升 0.067 nats。不改路由、只改换出的规则更好：换掉下一次使用最远的那个（Belady 式），拷贝次数是 LRU 的 1/2.1、质量不降，离理论上最省的拷贝次数只差 3.5%。这要知道未来的请求：看后面 16 个 token 的需求能拿到 96% 的减幅，只看过去的计数只有 27%。

      **追问：投机解码碰上 MoE 呢？** 一次验证一棵草稿树时，各个节点选的 expert 的并集都要算，真正被接受的只是其中一小部分节点。2026 年的 AcceptMoE（2608.02989，以 v2 为准）在验证一侧按 router 的分数和离线估计的「会被接受」的概率挑 expert，自动定每个验证块用几个；这改变了模型的分布，不是无损的。12 组模型和任务上，全部 expert 都在显存里时平均准确率 90.63%，自然路由的 `EAGLE-3` 投机解码是 90.90%；SGLang、batch 1 时吞吐是后者的 1.290 倍，卸载 expert 时 2.06 倍（摘要没写模型和 GPU）。`RIVET`（2612.01990）的摘要说它不训练、无损：草稿走一条稀疏的路径（跳过一些 FFN 层、每层按 router 的统计定 expert 的个数、按分数挑 expert），再由完整的模型按标准的接受规则验证，相对不投机的 MoE 解码最多快 1.55 倍（摘要没写模型、硬件和 batch）。两篇都只看了摘要。

      **追问：能不能干脆剪掉一些 expert？** 负载均衡做得过头时，router 的概率不再能当 expert 重要性的信号（2609.04453），见「MoE 负载均衡：辅助损失、z-loss 与 aux-loss-free」那一页的追问。
related: [moe-basics, moe-load-balancing, pd-disaggregation]
papers:
  - { title: "ExpertFlow: Efficient Mixture-of-Experts Inference via Predictive Expert Caching and Token Scheduling", arxiv: "2410.17954", year: 2024 }
  - { title: "HOBBIT: A Mixed Precision Expert Offloading System for Fast MoE Inference", arxiv: "2411.01433", year: 2024 }
  - { title: "DeepSeek-V3 Technical Report", arxiv: "2412.19437", year: 2024 }
  - { title: "MegaScale-Infer: Serving Mixture-of-Experts at Scale with Disaggregated Expert Parallelism", arxiv: "2504.02263", year: 2025 }
  - { title: "Revealing the Challenges of Attention-FFN Disaggregation for Modern MoE Models and Hardware Systems", arxiv: "2602.09721", year: 2026 }
  - { title: "CRAFT: Fine-Grained Cost-Aware Expert Replication For Efficient Mixture-of-Experts Serving", arxiv: "2603.28768", year: 2026 }
  - { title: "How Far Can Disaggregation Go? A Design-Space Exploration of Attention-FFN Disaggregation for Efficient MoE LLM Serving", arxiv: "2605.28302", year: 2026 }
  - { title: "AcceptMoE: Commitment-Weighted Self-Sizing Verifier Expert Sets for Efficient MoE Speculative Decoding", arxiv: "2608.02989", year: 2026 }
  - { title: "When Load-Balancing Goes Too Far: Expert Pruning in Over-Dispersed Mixture-of-Experts Models", arxiv: "2609.04453", year: 2026 }
  - { title: "FastEEP: Fast Intra-Instance Elastic Scaling for Expert-Parallel MoE Serving", arxiv: "2610.18451", year: 2026 }
  - { title: "FastAFD: When Does Attention-FFN Disaggregation Pay on Rack-Scale NVLink?", arxiv: "2611.07149", year: 2026 }
  - { title: "Fewer Expert Transfers Without Changing Routing: Expert Eviction for MoE Offloading", arxiv: "2611.15842", year: 2026 }
  - { title: "RIVET: Router-Informed, Verifier-Guided Expert Tailoring for MoE Self-Speculative Decoding", arxiv: "2612.01990", year: 2026 }
  - { title: "Exploiting Learned Routing Patterns for Efficient Mixture-of-Experts Inference", arxiv: "2612.06435", year: 2026 }
reviewed: false
updated: 2026-12-17
---

import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import MoeInferenceExplorer from '@/components/viz/MoeInferenceExplorer';

## 直觉

MoE 每个 token 只经过 $k$ 个 expert，算得省；推理时的麻烦也出在这里。decode 的一步里，进来的 $B$ 个 token 各选 $k$ 个，分到 $E$ 个 expert 上，每个 expert 平均只有 $Bk/E$ 个 token。`DeepSeek-V3` 有 256 个 expert、每个 token 选 8 个，一步 64 个 token 时每个 expert 只分到 2 个：为了乘两个向量，要把这个 expert 的整个权重从显存读一遍，时间几乎都花在读权重上。

想让每个 expert 分到更多 token，就要让更多 token 同时进这一层。大规模专家并行（EP，Expert Parallelism）把 attention 复制成很多个实例，expert 分散到很多张卡上，每层用 all-to-all 把所有实例的 token 汇到 expert 那里；每张卡只放几个 expert，省下的显存给 KV cache。代价是通信和卡与卡之间的负载不均，推理时要复制热门的 expert 来补。另一条路是把 attention 和 FFN 放到不同的 GPU 上各自扩展。

<mark>MoE 的 decode 一步里每个 expert 平均只分到 $Bk/E$ 个 token，expert 的矩阵乘受显存带宽限制。大规模专家并行汇集很多个 attention 实例的 token，让 $B$ 变大、每张卡放的 expert 变少；代价是每层两次 all-to-all，卡越多负载越难均衡，要靠冗余 expert。attention 与 FFN 分离是另一种汇集的办法，在普通集群上不一定更好。</mark>

## 图示

<MoeInferenceExplorer client:visible />

五个滑块是 expert 数 $E$、每个 token 选的 $k$、这一步进这一层的 token 数（专家并行组里所有 attention 实例加起来）、专家并行的卡数和路由。上面每根柱是一个 expert 分到的 token（对数轴，主色的已经过了拐点），下面每根柱是一张卡上的 token。读数是每个 expert 平均分到的和被选中的 expert 分到的 token、算术强度和它在拐点的哪一边、每张卡的 expert 数和最忙的卡、all-to-all 的字节数。路由按期望算，偏斜的那种是玩具的 Zipf 分布，数都是示意。电脑上把鼠标移到柱、虚线或读数上（手机上点一下），「手撕」里对应的一行一起高亮。

## 推导

**记号。** 一层 MoE 有 $E$ 个 routed expert，每个 token 选 $k$ 个；这一步一共有 $B$ 个 token 进这一层，$B$ 是专家并行组里所有 attention 实例加起来的数。每个 expert 的矩阵是 $d \times f$（SwiGLU 有三个），权重是 BF16。expert $e$ 被一个 token 选中的概率记作 $q_e$，$\sum_e q_e = k$，每个 $q_e \le 1$。专家并行用 $G$ 张卡。

**每个 expert 的 token 和算术强度。** expert $e$ 平均分到 $n_e = Bq_e$ 个 token，均匀路由时都是

$$
n = \frac{Bk}{E}
$$

$n$ 个 token 乘一个 $d \times f$ 的矩阵要 $2ndf$ 次运算，读 $2df$ 字节的权重；激活的读写 $2n(d + f)$ 字节，$n$ 小时可以不计：

$$
\frac{2ndf}{2df} = n
$$

所以 expert 矩阵乘的算术强度就是它分到的 token 数（权重是 FP8 时是 $2n$）。要过拐点，每个 expert 要分到拐点那么多个 token：本页的图用 prefill-decode 那一页假设的 GPU，拐点 150，$B \ge 150E/k$，$E = 256$、$k = 8$ 时是 4800。MegaScale-Infer 在 A100 上算过同样的账（2504.02263 §2.3）：312 TFLOPs/s 除以 2 TB/s，至少要 156 个 token，而 batch 156 时，8 个 expert 选 2 个的模型每个 expert 只分到 39 个。

**被选中的 expert。** $B$ 小时很多 expert 一个 token 都没分到，要读权重的只有被选中的那些。各个 token 独立地选时，expert $e$ 至少被选中一次的概率是 $1 - (1 - q_e)^B$：

$$
E_{act} = \sum_e \bigl(1 - (1 - q_e)^B\bigr)
$$

这一层读的权重正比于 $E_{act}$，被选中的 expert 平均分到 $Bk/E_{act}$ 个 token，这是图里的「算术强度」。$B = 1$ 时 $E_{act} = k$，强度是 1；$B$ 很大时 $E_{act}$ 趋于 $E$。

**专家并行和 all-to-all。** $G$ 张卡各放 $E/G$ 个 expert（图里按编号连续地放）。每个 MoE 层，dispatch 把每个 token 的激活送给它的 $k$ 个 expert，combine 再把 $k$ 份结果送回来，每份 $d$ 个 BF16。expert 均匀地分在各卡上时，平均 $(G - 1)/G$ 份在别的卡上，每个 token 每层跨卡的字节数是

$$
2 \cdot k \cdot 2d \cdot \frac{G - 1}{G}
$$

$k = 8$、$d = 7168$、$G = 8$ 时是 196 KiB。这是上界：一个 token 送到同一张卡（或同一个节点）的几个 expert 时，实现可以只送一份，dispatch 也可以用 FP8。

**负载不均。** 卡 $g$ 上的 token $L_g$ 是它那几个 expert 的 $n_e$ 之和，平均是 $Bk/G$，这一层要等最忙的卡：

$$
\frac{\max_g L_g}{Bk/G}
$$

$q_e$ 偏斜时，每张卡上的 expert 越少，这个比值越大：图里偏斜路由下 8 张卡是 1.62，64 张卡是 8.17。

**冗余 expert。** 每张卡多留几个槽，给热门的 expert 加副本，把它的 token 分一部分给副本。本页的代码每一步从最忙的卡 $s$ 上挑一个 expert（它在这张卡上的份额是 $x$），在一张还有空槽、还没有它的、最闲的卡 $t$ 上加副本，挪过去

$$
y = \min\Bigl(x,\ \frac{L_s - L_t}{2}\Bigr)
$$

个 token。$L_s - y \ge L_t + y$，两张卡都不超过原来的 $L_s$，最忙的卡不会更忙。`EPLB` 把一个 expert 的负载平均分给它的副本，没有这个保证（反例见面试题里手撕的那一道）。

<Callout type="warn">
图里的数只是 token 数，不是时间。decode 时 expert 的矩阵乘受显存带宽限制，一个副本要在另一张卡上再读一遍整个 expert 的权重，原来那张卡也照样要读；副本还占显存、挤掉 KV cache（2603.28768 §5.3），放到别的节点还会增加跨节点的通信。偏斜路由是玩具的分布，真实的负载要按线上统计，换了领域还会变。
</Callout>

## 手撕

纯 Python：`select_probs` 是每个 expert 被选中的概率（均匀或偏斜，超过 1 的截到 1），`tokens_per_expert`、`active_experts`、`intensity` 算每个 expert 的 token、被选中的 expert 和算术强度，`gpu_loads`、`imbalance` 算每张卡的负载和最忙的卡，`a2a_bytes_per_token` 算 all-to-all 的字节，`replicate_hot_experts` 按负载给热门 expert 加副本；前六个和本页的图是同一套规则。测试检查均匀路由时每个 expert 正好 $Bk/E$、偏斜的概率加起来是 $k$ 且都不超过 1、batch 1 时正好 $k$ 个 expert 被选中、卡比 expert 多时只用到 $E$ 张、all-to-all 的字节数；复制以后总 token 数不变、每张卡不超过槽位、最忙的卡不比按编号连续地放时更忙，手算的例子、平均分的反例、并列时取编号小的，以及图里的读数。

<AnnotatedCode src="inference/moe_inference.py" region="main" />
```

页面里的数（Design decision 5、9）：图的读数和 `moe-inf-calc` 的算式（2 个 token、约 222 个被选中的 expert、强度 2.3、4800 个 token、229,376 和 200,704 字节、44,040,192 个参数、约 88 MB、2.8 GB、163 GB、5.1 GB）都是按公式精确算的（计划作者算的），图和题里的「示意」「本页假设的 GPU」照 Task 5 的拐点 150。论文的数见「核对过的数字」：`DeepSeek-V3` 的部署按 2412.19437 §3.4（v1、v2 这一节一样），decode 时两个 micro-batch 的重叠写的是「还在探索」，64 张卡里冗余 expert 和共享 expert 各占几张报告没说；`EPLB` 只看了仓库的 `README` 和 `eplb.py`（2026-12-17 的 main，没有运行），负载是输入、按整除关系选分层还是全局；MegaScale-Infer 以 v4 为准（1.90 倍、7.11 倍是 `Scaled-MoE` 上每张卡的 decode 吞吐，端到端 1.18 倍是 v4 加的）；2602.09721、2605.28302 是解析模型和按模型估算，不是实测；`CRAFT` 以 v2 为准（标题和 v1 不同），1.14 倍是 goodput；ExpertFlow 以 v2 为准；`HOBBIT` 的 9.93 倍是 `Phi-MoE`、`Jetson AGX Orin` 上的平均。2026 年 6 月以后的 2608.02989、2609.04453、2610.18451、2611.07149、2611.15842、2612.01990、2612.06435 只在以「**追问」开头的段落里（D36），都只看了摘要。

本页的对比题 `moe-inf-compare` 比的是图在两组设置下的读数，再比大规模专家并行和 attention 与 FFN 分离；是 Explorable 页的对比题（E12，请用户审核时看一眼），题干以「对照本页「图示」一节，」开头。`train-inference-mismatch` 不放进 `related`：它讲的是 RL 里训练端和推理端走不同 expert，本页不讲。

- [ ] **Step 9: 词条**

`src/data/glossary.ts`，词条列表的末尾（Task 4 加的 `NVFP4` 后面）：

原文：

```ts
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

改成：

```ts
    {
      term: 'EP',
      full: 'Expert Parallelism',
      zh: '专家并行',
      desc: '把一层 MoE 的 expert 分到多张卡上，每张卡只放其中几个；每个 MoE 层前后各做一次 all-to-all，把 token 送到它选的 expert 所在的卡，再把结果收回来。',
      topic: 'moe-inference',
    },
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

`desc` 过了禁用词，不写 `EPLB`、`wide EP` 这些没登记的写法。本页的「直觉」和 `moe-inf-wide-ep` 那条要点里都有裸写的 EP，正文里 EP 的弹出框没有链接（当前页就是详解）。moe-basics 讲专家并行的地方写的是中文，不出现 EP。

- [ ] **Step 10: moe-basics 的一句和 `related`，moe-load-balancing 的 `related`**

`src/content/topics/architectures/moe-basics.mdx`，`moe-basics-tradeoffs` 的「代价」里第 5 条：

原文：

```markdown
      5. **小 batch 推理**：每个 expert 分到的 token 少，矩阵乘的算术强度低。
```

改成：

```markdown
      5. **小 batch 推理**：每个 expert 分到的 token 少，矩阵乘的算术强度低。推理时怎样把 batch 凑大、怎样均衡各卡的负载，见「MoE 推理：大规模专家并行、负载均衡与 attention–FFN 分离」那一页。
```

`src/content/topics/architectures/moe-basics.mdx`：

原文：

```markdown
related: [glu-ffn, moe-load-balancing, moe-fine-grained-shared, train-inference-mismatch]
```

改成：

```markdown
related: [glu-ffn, moe-load-balancing, moe-fine-grained-shared, train-inference-mismatch, moe-inference]
```

`src/content/topics/architectures/moe-load-balancing.mdx`：

原文：

```markdown
related: [moe-basics, moe-fine-grained-shared]
```

改成：

```markdown
related: [moe-basics, moe-fine-grained-shared, moe-inference]
```

两页的 spec 只检查本页在对方的「相关」里（`toHaveCount(1)`），不数个数，不用改；两页的 `updated` 不改。

- [ ] **Step 11: pd-disaggregation 的 `related` 和它的 spec（8b 页面，执行前要复核）**

`src/content/topics/inference/pd-disaggregation.mdx`，`related` 的最后一项后面：

原文：

```markdown
  - kv-tiered-cache
papers:
```

改成：

```markdown
  - kv-tiered-cache
  - moe-inference
papers:
```

`tests/e2e/pd-disaggregation.spec.ts`，「the glossary sends PD here」那个测试（8b 页面，执行前要复核）：

原文：

```ts
test('the glossary sends PD here; prefill-decode, continuous-batching and kv-tiered-cache point here', async ({ page }) => {
```

改成：

```ts
test('the glossary sends PD here; prefill-decode, continuous-batching, kv-tiered-cache and moe-inference point here', async ({ page }) => {
```

`tests/e2e/pd-disaggregation.spec.ts`，同一个测试里：

原文：

```ts
  const others = ['inference/prefill-decode', 'inference/continuous-batching', 'inference/kv-tiered-cache'];
```

改成：

```ts
  const others = ['inference/prefill-decode', 'inference/continuous-batching', 'inference/kv-tiered-cache', 'inference/moe-inference'];
```

这个循环还在对方的页上检查「PD 分离：prefill 与 decode 分到不同的 GPU」那一页的引用和 PD 的弹出框链接：本页 `moe-inf-wide-ep` 的答案里有这句引用，PD 也就出现在本页。pd-disaggregation 的 `updated` 不改。

- [ ] **Step 12: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/moe-inference.spec.ts tests/e2e/moe-basics.spec.ts tests/e2e/moe-load-balancing.spec.ts tests/e2e/pd-disaggregation.spec.ts tests/e2e/samples.spec.ts tests/e2e/home.spec.ts`
Expected：`76 page(s) built`；`202 passed`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: README**

`README.md`，联动 key 清单，在「mlp-backprop 的计算图节点」前面（Task 4 加的 activation-fp8-fp4 一段后面）：

原文：

```markdown
mlp-backprop 的计算图节点
```

改成：

```markdown
moe-inference 的 `tpe`（每个 expert 的柱、每个 expert 平均分到的 token 那一行和 `tokens_per_expert` 的 return）、`ridge`（拐点的虚线、算术强度那一行和 `intensity` 的 return）、`gpu`（每张卡的柱、每张卡的 expert 数那一行和 `gpu_loads` 的 return）、`a2a`（all-to-all 那一行和 `a2a_bytes_per_token` 的 return）；mlp-backprop 的计算图节点
```

`README.md`，「现有的解法」，在 `coding/mlp_backprop.py` 前面（Task 4 加的 `inference/activation_fp8_fp4.py` 后面）：

原文：

```markdown
、`coding/mlp_backprop.py`（NumPy
```

改成：

```markdown
、`inference/moe_inference.py`（每个 expert 被选中的概率、每个 expert 的 token、被选中的 expert 和算术强度、按编号连续地放时每张卡的负载和最忙的卡、all-to-all 的字节数，偏斜的路由是玩具的 Zipf 分布、超过 1 的截到 1，以及按负载给热门 expert 加副本的 `replicate_hot_experts`，纯 Python；测试检查均匀路由时每个 expert 正好 Bk/E、偏斜的概率加起来是 k 且都不超过 1、batch 1 时正好 k 个 expert 被选中、卡比 expert 多时只用到 E 张、all-to-all 的字节数，复制以后总 token 数不变、每张卡不超过槽位、最忙的卡不比复制前更忙，手算的例子、平均分的反例、贪心只保证不变差的例子、并列时取编号小的，以及 moe-inference 的图的读数）、`coding/mlp_backprop.py`（NumPy
```

`pytest.ini` 不用改：这个解法不 import 别的目录。

- [ ] **Step 14: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  98 passed (98)`、`Tests  786 passed (786)`（本任务不加单元测试）；pytest `557 passed`；`76 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1037 passed`、`11 skipped`（本页的 spec 8 × 2 个，`samples.spec.ts` 按页面数多 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 102、对比 62、计算 57、开放 65、手撕 51，共 337 题。

Run: `grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色" src/content/topics/inference solutions/inference`
Expected：没有输出。moe-basics 加的一句用 `grep -n "MoE 推理：大规模专家并行" src/content/topics/architectures/moe-basics.mdx | grep "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色"` 查，没有输出。

Run: `grep -nwE "SSD|CFG|FSM|DFA|PDA|DRAM|AFD|TBT|ITL|GEMM|GEMV|COW|RAG|DP|IO|SM|FA2|FA3|TS|NVIDIA" src/content/topics/inference/moe-inference.mdx | grep -v "{ title:"`
Expected：没有输出（`EPLB`、`TCP`、`README`、`CRAFT`、`HOBBIT`、`RIVET`、`FastAFD`、`GB200`、`L40S`、`RTX 4090`、`Jetson AGX Orin`、`wide EP` 只在反引号里，裸写时构建会报错）。

本页按 id 引用的论文都在 `papers` 里、`papers` 按 id 排好序，2026 年 6 月以后的 id 只出现在答案里：

```bash
f=src/content/topics/inference/moe-inference.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
```

Expected：`moe-inference.mdx [] [] True` 和 `[]`。本页答案里 2026 年 6 月以后的 id 在 `moe-inf-wide-ep` 的追问（2610.18451）、`moe-inf-replicate` 的追问（2612.06435）、`moe-inf-compare` 的追问（2611.07149）和 `moe-inf-offload` 的三个追问（2611.15842、2608.02989、2612.01990、2609.04453）里（人工看一遍）。

- [ ] **Step 15: 量公式和代码块**

`npm run build && npx astro preview --port 4399 --host 127.0.0.1`（另开一个终端），然后在仓库根目录就地运行（不要把脚本拷进仓库根目录）：

```bash
for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs inference/moe-inference/; done
ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs inference/moe-inference/ architectures/moe-basics/ architectures/moe-load-balancing/ inference/pd-disaggregation/
```

Expected：1280 一行 `tables=[] displays=6 cut=0 minDisplaySlack=546`（两种主题一样）；390 一行 `pageOverflow=0 scrollingDisplays=0`。`pre-scroll` 的 `[1280]` 行：本页和 pd-disaggregation 是 `scrollingPre=[] scrollingAc=[]`；moe-basics 是 `scrollingPre=[] scrollingAc=[{"i":0,"over":165}]`，moe-load-balancing 是 `scrollingPre=[] scrollingAc=[{"i":0,"over":13}]`，都是旧页原来就有的 AnnotatedCode 滚动（D62 的全站清单，本任务只改这两页的文字）。390 上各页的 AnnotatedCode 和答案里的 `pre` 在自己的框里滚动，可以接受。演练时量到的六个公式的余量（1280 / 390，展开所有答案）：$n = Bk/E$ 692 / 282、$2ndf/2df$ 675 / 265、$E_{act}$ 546 / 136、all-to-all 的字节数 625 / 215、最忙的卡比平均 687 / 277、$y$ 576 / 166；答案里没有 display 公式，本页没有表格。`replicate_hot_experts` 里 `free` 的条件分两行写，是为了 1280 上 AnnotatedCode 不滚动（写成一行时超出 36px）。数字差几个像素没关系，余量是负的才要改。

- [ ] **Step 16: 人工看一遍**

预览还开着，打开 `http://127.0.0.1:4399/inference/moe-inference/`。四种组合都看一遍（1280 亮、1280 暗、390 亮、390 暗），每种都悬停或点一次：
- 1280 宽，默认设置：上半是 256 根灰色的细柱（每个 expert 2 个 token，对数轴的刻度 1、16、256、4096），警示色的虚线在 150；下半是 8 根紫色的柱（每张卡一根），一样高，正文色的虚线是平均，卡与卡之间 7 条分隔线；底下一行「expert 0 到 255，按编号连续地分给 8 张卡」。四行读数：每个 expert 平均 2 个 token、被选中的约 222 个、各 2.3 个；算术强度约 2.3、最忙的 expert 2、受显存带宽限制；每张卡 32 个 expert、最忙的卡是平均的 1 倍；all-to-all 每个 token 196 KiB、这一步 12.3 MiB。
- 路由拖到「偏斜」：柱高低不齐，最热的 expert 分到 64 个（还没过虚线，没有主色的柱），最忙的卡是平均的 1.62 倍。再把 batch 和卡数都拖到最右（4096、64 张）：37 根主色的柱过了虚线，下面 64 根卡的柱高低悬殊、不画分隔线，最忙的卡 8.17 倍，all-to-all 221 KiB、882 MiB。路由拖回「均匀」，再把 expert 数拖到最左（8 个）：8 根柱都过了虚线，强度 4096、受算力限制，第三行写「（卡比 expert 多，只用到 8 张）」。
- 鼠标移到一根 expert 的柱上：全部的柱、第一行读数和「手撕」里 `return [batch * p for p in q]` 一起亮；移到虚线上：虚线、第二行读数和 `return batch * k / active` 亮；移到卡的柱上：卡的柱、第三行读数和 `gpu_loads` 的 return 亮；移到第四行读数上：它和 `a2a_bytes_per_token` 的 return 亮。
- 「手撕」的代码在 1280 上不横向滚动。`moe-inf-compare` 的题干以「对照本页「图示」一节，」开头，下面有「↑ 回看图示对比」。正文里 EP、MoE、PD、BF16、FP8、TTFT 之类有词表的弹出说明，EP 的弹出框没有链接（当前页就是详解）。
- 390 宽：图缩到屏幕宽，五个滑块一个一行；页面没有横向滚动，展开所有答案也没有。
- 暗色主题：主色的柱、警示色的虚线、紫色的卡和正文色的平均线都看得清。
- 模块页 `/inference/` 第十四张卡片写「5 道面试题 · 含手撕」；首页「推理优化」写「14 个知识点 · 74 题」，「手撕代码」写「57 个知识点 · 56 题」。moe-basics 页 `moe-basics-tradeoffs` 的第 5 条代价多了一句指向本页的话；moe-basics、moe-load-balancing、pd-disaggregation 的「相关」里都有本页。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出（没停掉就按查到的 PID 停）。

- [ ] **Step 17: 提交**

```bash
git add solutions/inference/moe_inference.py solutions/inference/test_moe_inference.py tests/e2e/moe-inference.spec.ts src/content/topics/inference/moe-inference.mdx src/data/glossary.ts src/content/topics/architectures/moe-basics.mdx src/content/topics/architectures/moe-load-balancing.mdx src/content/topics/inference/pd-disaggregation.mdx tests/e2e/pd-disaggregation.spec.ts README.md
git commit -m "feat: moe-inference topic, the fourteenth page of the inference module, with why the expert matmuls of a decode step are memory-bound at Bk/E tokens per expert, wide expert parallelism and DeepSeek-V3's deployment, the all-to-all bytes, load imbalance as the GPUs grow and redundant experts after EPLB and CRAFT, attention-FFN disaggregation after MegaScale-Infer and when it pays, eight against sixty-four GPUs on the figure, and expert offloading, and the routing, the per-GPU loads, the all-to-all bytes and a min-max replication of hot experts in pure Python, tests and E2E; register EP; link it from moe-basics, moe-load-balancing and pd-disaggregation"
```

---

## 依赖已有页面的原文

下面 18 条原文在 8d 开始以前就在仓库里，一共用了 26 次：
- 5 条在 8a 之前就有（第 1 批以来的各份计划写的），用了 13 次：README 里 9 次（图组件清单、联动 key 清单、现有的解法三条各 3 次），`src/data/glossary.ts` 的词条列表末尾 3 次、`FP8` 那一条 1 次。
- 5 条在 8a 的页面上，各用 1 次，标了「8a 页面，执行前要复核」：prefill-decode 的「对长提示的 prefill 帮助不大。」（8c 改过这一页别的句子，没动这一句）、flash-attention 的「把离群值摊平。」和 `related` 里的 `  - paged-attention`、`tests/e2e/flash-attention.spec.ts` 里 `#related a` 的个数和 `for (const other of …)` 的清单。
- 4 条在 8b 的页面或 8b 改过的行上，各用 1 次，标了「8b 页面，执行前要复核」：train-inference-mismatch 的 `related`（8b 加了 continuous-batching）、pd-disaggregation 的 `related` 末尾、`tests/e2e/pd-disaggregation.spec.ts` 的测试名和 `others`。
- 4 条在第 2 批、第 4 批的页面上，各用 1 次：train-inference-mismatch 的「2512.01374 把这个组合当作压力测试。」、moe-basics 的第 5 条代价和 `related`、moe-load-balancing 的 `related`。
- 8c 的四页（sampling-strategies、constrained-decoding、speculative-decoding、medusa-eagle-mtp）一处都不改；8c 改过的 README 清单只当插入的位置用（清单里最后一条的前面或后面），不锚 8c 写的条目。

计划作者在 `main` 的 `1e76619`（8c 合并、审核修正都做完）上逐条确认过，每条都恰好出现一次。同一条原文用了几次的（README 的三条、词条列表末尾），每次插入以后原文还是恰好一次、位置不变，后面的任务照样对得上。

`main` 在 8d 开始前还可能有只改措辞的提交。开始前在本分支上跑一遍，每行都应该打印 `1`：

```bash
grep -cF '  - `MlpBackpropStepper`（' README.md
grep -cF 'mlp-backprop 的计算图节点' README.md
grep -cF '、`coding/mlp_backprop.py`（NumPy' README.md
python3 -c 'print(open("src/data/glossary.ts", encoding="utf-8").read().count("  ],\n  ignore: [\x27KB\x27, \x27MB\x27, \x27GB\x27, \x27TB\x27],"))'
grep -cF "      desc: '常用两种格式：4 位指数加 3 位尾数，5 位指数加 2 位尾数（都另有 1 位符号）。动态范围很窄，用来训练时对激活里的离群值格外敏感。'," src/data/glossary.ts
grep -cF '对长提示的 prefill 帮助不大。' src/content/topics/inference/prefill-decode.mdx
grep -cF '把离群值摊平。' src/content/topics/inference/flash-attention.mdx
grep -cF '  - paged-attention' src/content/topics/inference/flash-attention.mdx
grep -cF "  await expect(page.locator('#related a')).toHaveCount(2);" tests/e2e/flash-attention.spec.ts
grep -cF "for (const other of ['prefill-decode', 'paged-attention'])" tests/e2e/flash-attention.spec.ts
grep -cF '2512.01374 把这个组合当作压力测试。' src/content/topics/alignment-rl/train-inference-mismatch.mdx
grep -cxF 'related: [grpo-variants, kl-estimators, moe-basics, continuous-batching]' src/content/topics/alignment-rl/train-inference-mismatch.mdx
grep -cF '      5. **小 batch 推理**：每个 expert 分到的 token 少，矩阵乘的算术强度低。' src/content/topics/architectures/moe-basics.mdx
grep -cxF 'related: [glu-ffn, moe-load-balancing, moe-fine-grained-shared, train-inference-mismatch]' src/content/topics/architectures/moe-basics.mdx
grep -cxF 'related: [moe-basics, moe-fine-grained-shared]' src/content/topics/architectures/moe-load-balancing.mdx
python3 -c 'print(open("src/content/topics/inference/pd-disaggregation.mdx", encoding="utf-8").read().count("  - kv-tiered-cache\npapers:"))'
grep -cF "test('the glossary sends PD here; prefill-decode, continuous-batching and kv-tiered-cache point here', async ({ page }) => {" tests/e2e/pd-disaggregation.spec.ts
grep -cF "  const others = ['inference/prefill-decode', 'inference/continuous-batching', 'inference/kv-tiered-cache'];" tests/e2e/pd-disaggregation.spec.ts
```

有一条打印 `0`（或大于 `1`）时，按下面对应的一条处理：意思不变、位置不变，只把原文换成文件里现在的写法；改了什么记进「8d 决定」。

1. **README 图组件清单**（Task 1、3、5）：三条新的组件说明都加在 `MlpBackpropStepper` 那一条前面（清单里最后一个图组件，8c 加的 `DraftHeadsPanel` 那一条后面），按 Task 1、3、5 的顺序。对不上时，加在清单最后一条图组件的前面。
2. **README 联动 key 清单**（Task 2、4、6）：都加在「mlp-backprop 的计算图节点」前面（清单里最后一个页面，8c 加的 medusa-eagle-mtp 一段后面），按 Task 2、4、6 的顺序。对不上时，加在清单最后一个页面的前面，句号不动。
3. **README「现有的解法」**（Task 2、4、6）：都加在 `、`coding/mlp_backprop.py`（NumPy` 前面（8c 加的 `inference/medusa_eagle_mtp.py` 后面）。对不上时，加在最后一个 `inference/` 解法的后面。
4. **`src/data/glossary.ts` 词条列表的末尾**（Task 2、4、6）：`RTN`、`GPTQ`、`AWQ`，`INT8`、`INT4`、`FP4`、`MXFP4`、`NVFP4`，`EP` 依次加在词条数组的最后一条（8c 加的 `EAGLE`）后面、`],` 之前。`ignore` 那一行变了时，同样加在数组的 `],` 前面；某个缩写已经登记时不重复加，只确认它的 `topic` 是本计划写的那一页（开始前的检查已经确认这九个都没登记）。
5. **`FP8` 那一条的 `desc`**（Task 4）：在 `FP8` 词条的 `desc` 后面加一行 `      topic: 'activation-fp8-fp4',`。`desc` 被改写时，照样加在 `FP8` 词条的最后一个字段后面；`FP8` 已经有 `topic` 时，改成指向 activation-fp8-fp4，并把这件事写进「8d 决定」（原来指向的那一页上 FP8 的弹出框会换链接）。
6. **prefill-decode 的「对长提示的 prefill 帮助不大。」**（Task 2，8a 页面，执行前要复核）：「推导」里讲线性层强度、引 2402.16363 的那一段，这一句后面加半句指向 weight-quantization（Task 2 里的原文和改成）。这句被改写时，加在讲「量化对长提示的 prefill 帮助不大」的那一句后面；`related` 不改。
7. **flash-attention 的「把离群值摊平。」**（Task 4，8a 页面，执行前要复核）：FlashAttention-3 那一题三条办法的最后一条（「**FP8。** Q、K、V 按块各自量化……」）的末尾加一句指向 activation-fp8-fp4。这一条被改写时，加在讲 FP8 的那一条末尾。
8. **flash-attention 的 `related`**（Task 4，8a 页面，执行前要复核）：在 `  - paged-attention` 后面加 `  - activation-fp8-fp4`（加完是 3 个）。`related` 被改写时，在现有的列表最后加这一项。
9. **`tests/e2e/flash-attention.spec.ts` 的两行**（Task 4，8a 页面，执行前要复核）：「the glossary sends HBM and SRAM here」那个测试里 `#related a` 的个数从 2 改成 3、`for (const other of …)` 的清单加 `'activation-fp8-fp4'`。这两行被改写时，按同样的意思改：个数等于 flash-attention 的 `related` 的项数，清单里有 activation-fp8-fp4。
10. **train-inference-mismatch 的「2512.01374 把这个组合当作压力测试。」**（Task 4，第 2 批，等用户审）：第一题「来源」里「**精度**」那一条（讲推理端用 FP8）的末尾加一句指向 activation-fp8-fp4。这一条被改写时，加在讲 FP8 rollout 的那一句后面。`reviewed`、`updated` 不动。
11. **train-inference-mismatch 的 `related`**（Task 4，8b 页面，执行前要复核）：在现有的列表最后加 `activation-fp8-fp4`（加完是 5 个）。
12. **moe-basics 的第 5 条代价**（Task 6，第 4 批，等用户审）：`moe-basics-tradeoffs` 的「代价」列表第 5 条「小 batch 推理」的末尾加一句指向 moe-inference。这一条被改写时，加在讲小 batch 时 expert 强度低的那一条末尾。`reviewed`、`updated` 不动。
13. **moe-basics 的 `related`**（Task 6）：在现有的列表最后加 `moe-inference`（加完是 5 个）。
14. **moe-load-balancing 的 `related`**（Task 6）：在现有的列表最后加 `moe-inference`（加完是 3 个）。
15. **pd-disaggregation 的 `related`**（Task 6，8b 页面，执行前要复核）：在 `  - kv-tiered-cache` 和 `papers:` 之间加 `  - moe-inference`。`related` 被改写时，在现有的列表最后加这一项（加完是 4 个）。
16. **`tests/e2e/pd-disaggregation.spec.ts` 的测试名**（Task 6，8b 页面，执行前要复核）：「the glossary sends PD here」那个测试的名字里加上 moe-inference。名字被改写时，照同样的意思加。
17. **`tests/e2e/pd-disaggregation.spec.ts` 的 `others`**（Task 6，8b 页面，执行前要复核）：清单的最后加 `'inference/moe-inference'`。这一行被改写时，按同样的意思改：清单就是 pd-disaggregation 的 `related`。循环里还检查对方页上「PD 分离：prefill 与 decode 分到不同的 GPU」那一页的引用和 PD 的弹出框链接，moe-inference 的 `moe-inf-wide-ep` 答案里有这句引用。

另外 4 处原文是本计划写的，照抄前面的任务就一定对得上：Task 4 改 Task 2 写的 weight-quantization 的 `related: []`、`wquant-decode` 里「用 8 位或 4 位的矩阵乘。」一句，以及 `tests/e2e/weight-quantization.spec.ts` 的测试名和 `#related a` 的个数。

## 已知的取舍

- **对比题（Design decision 1，E12）。** weight-quantization、moe-inference 是 Explorable 页，也各写了一道对比题（`wquant-compare`、`moe-inf-compare`），照 6a–8c 的做法。用户不同意时，把它们的 `type` 改成「概念」、题干去掉「对照本页「图示」一节，」，对应 spec 里 `.qi__fig` 和 `data-type="对比"` 的计数改成 0；两道都改时题库变成概念 104、对比 60。
- **玩具数据是示意（Design decision 4、5、8）。** 权重量化的图只有 8 × 32 个权重、64 个 token；激活量化只看一个 token 的 32 个值；MoE 推理的偏斜路由是玩具的 Zipf 分布，路由按期望算。真实模型的离群值、路由的偏斜程度都随模型和数据变，图注都写「示意」。
- **AWQ 的图不搜截断（Design decision 4）。** 论文的 AWQ 还为权重搜截断的范围，所以论文里 $\alpha = 0$ 不等于 RTN；图和 `awq_search_scale` 只搜缩放，页面写明。
- **GPTQ 的手撕是简化版。** `gptq_quantize` 不做分块的延迟更新（论文的 B = 128）、不做 act-order，scale 按原始权重先定好；页面写明它和论文的区别。
- **`LowBitPanel` 的 INT8 是每个 token 一个 scale（Design decision 6）。** 前沿文件 D 表写的是「INT8 per-channel」；按通道给激活定 scale 和整数矩阵乘对不上（scale 提不到求和外面），页面按 token 画，并在「推导」和 SmoothQuant 那一题里讲为什么按通道最准却不能直接用。
- **FP4 的类型不用 PyTorch 的。** `float4_e2m1fn_x2` 在 2.12 的 CPU 上不能从浮点数转过去，`E2M1` 自己按中点舍入（和 TS 一侧逐位相同）；FP8 用 `float8_e4m3fn`，先截到 ±448 再转（`OCP` 的饱和模式）。
- **`replicate_hot_experts` 不是 `EPLB` 的算法（Design decision 8）。** 本页的手撕是计划作者写的增量最小化最大值（不平均地分给副本，需要 dispatch 按比例送 token），只保证按 token 数的最忙的卡不变忙，不保证最优（手算的例子 $(4, 4, 3.75, 4.25)$ 不是 $(4, 4, 4, 4)$），也不算时间；`EPLB` 平均分给副本，有平均分的反例。页面两种都写，`EPLB` 只看了 `README` 和 `eplb.py`，没有运行。
- **all-to-all 的字节数是上界。** 图和 `moe-inf-calc` 按每个 expert 一份、平均地分在各卡上算，不合并发往同一张卡或同一个节点的几份，dispatch 也按 BF16；`DeepSeek-V3` 实际 dispatch 用 FP8、每个 token 最多送到 4 个节点，页面写明。
- **2602.09721、2605.28302 不是实测。** 两篇的结论来自解析模型和按模型估算，页面每处都写了；它们和大规模专家并行比的结论不能当成测量结果。
- **只读了摘要的论文（Design decision 17）。** 2026 年 6 月以后的 13 篇都只在面试追问里，措辞照摘要；单作者的（2611.30027）、作者数要写的（`FOSCAR` 5 位）写明。
- **旧页的 AnnotatedCode 在 1280 上滚动。** train-inference-mismatch 112px、moe-basics 165px、moe-load-balancing 13px，都是改动之前就有的（D62 的全站清单），本计划只改这几页的文字和 `related`，不碰代码。
- **activation-fp8-fp4 的一个公式在 390 上只剩 9px。** NVFP4 的 $s_{enc}$ 和 $s_b$ 那一行；CI 的字体宽约 1.2%，390 宽时约 4px，仍然不是负的。要是 CI 上滚动，把那一行拆成两个 display。
- **8a、8b 页面上的改动。** prefill-decode、flash-attention 的一句只锚最短的一小段；train-inference-mismatch 的 `related`、pd-disaggregation 的 `related` 和 spec 的两行是 8b 写过的，按「依赖已有页面的原文」第 6–11、15–17 条处理。
- **hardware 等模块还不存在。** 三页里讲 Tensor Core、`TMA`、`CXL` 的地方只写事实，不指向它们（Design decision 11）。
- **演练的日志和本计划的备份在同一个目录。** `.superpowers/sdd/8d-logs/` 里已经有计划作者的日志和快照；执行时的备份文件名（`*.py.bak`、`*.ts.bak`、`*.tsx.bak`）和它们不冲突。

## Self-review

- **覆盖：** 前沿文件 D 表第 12–14 行的知识点、order、图、手撕、题数都有对应的任务（Task 1–6）；D 节之后「8d」一条的反向链接（moe-basics、moe-load-balancing、train-inference-mismatch）在 Task 4 和 Task 6；建议的 `related`（weight-quantization 和 activation-fp8-fp4 互指，activation-fp8-fp4 和 flash-attention、train-inference-mismatch 互指，moe-inference 和 moe-basics、moe-load-balancing、pd-disaggregation 互指）在 Task 4、6；prefill-decode 的半句指向在 Task 2；缩写（登记九个，`FP8` 改 `topic`，不写 8a–8c 列的那些）在 Task 2、4、6 和每个页面任务的完整检查里；写作口径（加速和精度带设置、格式照规范、解析模型不是实测、token 数不等于时间）在 Design decision 7、8、14 和三页的内容里；[记忆] 的条目都在「核对过的数字」里；E4、E5、E10–E13、E15 都在 Design decisions 里有对应的一条；「8a」到「8c 审核后确认的事实」在 Global Constraints 和各任务里。
- **占位：** 计划里没有「TBD」「待补」；每个新文件都给了完整内容，每处修改都有原文和改成。
- **一致性：** 联动 key 在图（`src/lib/`、组件）、单元测试、解法的 `@hl`、MDX 的维度表和图注、E2E、README 里写法一致（`bits`、`scale`、`round`、`out`、`gptq`、`awq`；`int8`、`e4m3`、`e2m1`、`scale`、`err`、`bits`；`tpe`、`ridge`、`gpu`、`a2a`）。TS 和 Python 是同一组规则，测试锁定的数相同：同一个玩具权重在同样设置下的误差和 AWQ 的 $\alpha$；同一个玩具激活在四种格式下的量化值、scale 和误差；同样的 E、k、batch、卡数下的每个 expert 的 token、强度、最忙的卡和 all-to-all。
- **数字：** 每个任务的 Vitest、pytest、页面、E2E、题库数字和「预期的数字」一节一致，增量逐个任务对过（16 + 17 + 16 个单元测试，11 + 12 + 11 个 pytest，三页的 spec 各 8 个 × 2 个项目加 samples 2 个，5 + 6 + 5 道题）。
- **重放：** 计划的文字在 `1e76619` 的一份新副本上从 Task 1 重放到 Task 6，每个任务的提交信息和演练树一样，最后的 tree 和演练树逐字节相同（见「8d 决定」）。
