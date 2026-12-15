# Plan 4b：transformer 模块的 norm 与 FFN 一组（norm-placement、rmsnorm-dyt、glu-ffn）Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 第二阶段第 1 批的第二份计划。先按 4a 终审的结论加固 `samples.spec.ts`（每个知识点一个测试，加章节顺序和双向链接的检查），再写 norm 与 FFN 一组的 3 个新知识点，并补上 4a 欠下的反向链接和 `RMS` 的 topic。4c（residual-stream、hyper-connections-attnres、weight-tying、params-flops）沿用这里的约定，见 `.superpowers/sdd/batch1-conventions.md` 的「4a 终审」「4b 决定」两节。

| 知识点 | order | 图 | 手撕 | 题数 |
|---|---|---|---|---|
| `norm-placement`（norm 的位置：Post-LN、Pre-LN、Sandwich、Peri-LN） | 5 | `<Compare>` 四个面板：一个子层的方框图（LN 在哪）+ 残差流 RMS 随深度的示意小图 | 无 | 5 |
| `rmsnorm-dyt`（LayerNorm、RMSNorm 与 DyT） | 6 | Explorable（`NormDytExplorer`）：同一个带离群值的 8 维向量分别过 LayerNorm、RMSNorm、DyT，可拖动离群值和 DyT 的 $\alpha$ | NumPy 的 LayerNorm 前向 + 反向、RMSNorm、DyT，中心差分梯度检查 | 5 |
| `glu-ffn`（FFN 与 GLU 变体（SwiGLU）） | 7 | `<Compare>` 两个面板（`FfnBlock`）：ReLU FFN 和 SwiGLU FFN 的方框图（方块面积正比于参数量）+ 激活函数小图 | NumPy 的 ReLU FFN、SwiGLU FFN（隐藏维度 $8d/3$）和 Llama 的取整规则，测试参数量等于 4d 的标准 FFN | 4 |

**Architecture:**
- Task 1 只动测试：`tests/e2e/content.ts` 多导出每页的正文二级标题和论文总数；`samples.spec.ts` 为每个知识点生成一个 `test()`，在原有检查之外加两条：章节按「直觉 / 图示 / 推导 / 手撕 / 面试追问 / 论文」的顺序出现（图示、手撕可以没有），`related` 双向。后面的任务加页面时不用改它，每加一页 E2E 自动多 2 个测试（desktop、mobile 各一）。
- Task 2、4、6 是三个知识点的图，各自排在知识点之前：数据和几何放在 `src/lib/`（纯函数，Vitest 测），组件用 `renderToStaticMarkup` 测。norm-placement 的 `NormBlock`、glu-ffn 的 `FfnBlock` 是静态组件，放进 Compare 面板，不用 `client:` 指令；rmsnorm-dyt 的 `NormDytExplorer` 是 Explorable，页面上写 `client:visible`。
- Task 3、5、7 各是一个知识点：内容（MDX）+ E2E；rmsnorm-dyt、glu-ffn 另有 `solutions/transformer/` 里的 NumPy 解法和 pytest，代码里各有三行 `@hl` 和图联动。三页都有「图示」，每道对比题都比图里画出来的东西。
- 缩写和 `related` 在用到的那个任务里登记、补齐，每个任务结束时链接都是双向的。

**Tech Stack:**
- Astro 7.5（static）+ MDX、React 19（`@astrojs/react`）
- Vitest 4（`react-dom/server` 的 `renderToStaticMarkup`）、Playwright
- Python 3.12+ / pytest 9、NumPy 2、PyTorch CPU（本地 NumPy 2.4、torch 2.12 验证过；CI：Python 3.13 + torch 2.15.0）
- `yaml` 2.x：已经在 `node_modules` 里（Astro 的依赖），不新增依赖

**相关文档：**
- Spec：`docs/superpowers/specs/2026-12-14-llm-interview-review-site-design.md`（§5.2 头部字段、§5.3 手撕代码、§7.3 对比规则、§7.4 联动、§9 准确性、§10 质量检查）。
- 前沿检索：`.superpowers/sdd/phase2-batch1-frontier.md`（A5–A7、B10、B17，「看过但跳过」一节）。
- 第 1 批约定：`.superpowers/sdd/batch1-conventions.md`（知识点 id、order、题目前缀、缩写、CSS 前缀，以及「4a 终审」「4b 决定」两节）。
- 上一份计划：`docs/superpowers/plans/2026-12-15-plan-4a-transformer-attention.md`（格式和检查顺序一样）。
- 内容范例：`src/content/topics/transformer/gated-attention.mdx`（Compare 面板 + 维度表）、`src/content/topics/coding/mlp-backprop.mdx`（梯度检查）。

**前置条件和分支：** Plan 4a（含终审修复 8ae798f）已经合并到 `main`。开始前确认：

```bash
git switch main
grep -q "clientWidth" tests/e2e/viz-helpers.ts && test -f solutions/transformer/gated_attention.py && grep -q "gated-attention, attention-variants\]" src/content/topics/transformer/qk-norm.mdx && echo "plan 4a is on main"
git switch -c plan-4b-norms-ffn
```

Expected：打印 `plan 4a is on main`，然后切到新分支 `plan-4b-norms-ffn`。没有打印就停下。

## Design decisions

1. **`samples.spec.ts` 每个知识点一个测试（Task 1，来自 4a 终审）。** 原来一个测试循环所有页面，第一页失败后面就不跑了，报告里也看不出是哪一页。改成 `for (const t of TOPICS) test(...)`，测试名带 `module/id`。每个测试另外检查：
   - 章节顺序：页面上 `h2[data-n]` 的文字等于「直觉、图示、推导、手撕、面试追问、论文」里实际出现的那些，顺序不变；正文只能有前四种二级标题，「直觉」「推导」必须有；
   - 双向链接（D17）：A 的 `related` 里有 B，B 的 `related` 里也要有 A。只读内容文件，不用另开页面。
   4a 之后的 8 个知识点都满足这两条（Task 1 Step 3 跑一遍确认）。
2. **Sandwich-LN 和 Peri-LN 画成两个面板，图完全一样。** Peri-LN（2502.02732）§3 的定义是 $x + \mathrm{Norm}(F(\mathrm{Norm}(x)))$，外加可选的嵌入层 norm，并注明这种放法来自 CogView（2105.13290）的 Sandwich-LN。约定文件定了四个面板，所以保留四个；区别（谁提出、Peri-LN 可再给嵌入层加 norm、面向 LLM 的分析）写在面板注释、维度表和 `norm-place-sandwich-peri` 这道题里。两个面板的方框图和曲线相同，这是事实，不是 bug。
3. **深度曲线是示意，按三条简化规则计算**（单元测试锁定数字，图注和维度表都写「示意」）：嵌入的 RMS 为 1，子层输出和残差流不相关；Post-LN 每次加完归一化回 1；Sandwich / Peri-LN 每层方差加 1，RMS $=\sqrt{1+l}$；Pre-LN 假设子层输出的方差除了 1 还有一部分和残差流成正比（$\rho^2 = 0.1$），$v_{l+1} = 1.1\,v_l + 1$。24 个子层后分别是 1.00、5.00、9.92。指数增长的依据：2502.05795 的分析说 Pre-LN 的输出方差随深度指数增长；Peri-LN 论文看到 Pre-LN 的方差在训练早期偏离初始化时的线性趋势。初始化时 Pre-LN 其实更接近 $\sqrt{1+l}$，图注写明了这一点。
4. **联动 key**（见下表）：norm-placement 的 `ln`、`skip`、`depth` 只在图和维度表之间（这一页没有代码）；rmsnorm-dyt 的 `mean`、`rms`、`tanh` 连接图和代码行；glu-ffn 的 `gate` 连接图、维度表的「门」一列和代码行，`up`、`down` 连接图和代码行。Compare 面板是静态的，和 zero-fsdp、gated-attention 一样不加悬停提示。
5. **每个知识点至少一张图（spec §1「每个知识点至少 1 张图」），对比题只比图里画出来的东西（来自 4a 终审）。** 每道「对比」题下面都会出现「↑ 回看图示对比」，链接到本页的图。norm-placement 的两道对比题（Pre / Post-LN、Sandwich / Peri-LN）比的是图里的结构；「LayerNorm 和 RMSNorm 的区别」（`rmsnorm-ln-vs-rms`）比的是 Task 4 那张图里 LayerNorm、RMSNorm 两排（减不减均值）；「SwiGLU 和 ReLU FFN」（`glu-ffn-swiglu-vs-relu`）比的是 Task 6 的两个面板。所以这两题标「对比」，三个新页面的 E2E 都断言对比题和「回看图示」链接一样多。
6. **缩写：** Task 3 登记 `LN`（topic `norm-placement`）和 `FFN`（先不填 topic，glu-ffn 还不存在）；Task 5 给 `RMS` 补 `topic: 'rmsnorm-dyt'`；Task 7 给 `FFN` 补 `topic: 'glu-ffn'`，登记 `GLU`（topic `glu-ffn`）和 `FP8`（无 topic）。正文写 `GeGLU`，不写原论文的 `GEGLU`（全大写要登记）。`VJP`、`RNN`、`MLA`、`GQA`、`MHA`、`LLM`、`GPT`、`FP16`、`KV` 已经登记，可以直接用。图里的文字（`LayerNorm`、`RMSNorm`、`DyT`、`ReLU`、`SiLU`、`SwiGLU`、`W_gate`）都不是全大写缩写；用到的 `RMS`、`GELU`、`FFN` 已经登记。
7. **任务顺序和 `related`：** samples（Task 1）→ NormBlock（Task 2）→ norm-placement（Task 3）→ NormDytExplorer（Task 4）→ rmsnorm-dyt（Task 5）→ FfnBlock（Task 6）→ glu-ffn（Task 7）。`related` 只能指向已经存在的页面，又必须双向，所以每个任务把两边一起改：
   - Task 3：norm-placement `[qk-norm]`；qk-norm 加 norm-placement。
   - Task 5：rmsnorm-dyt `[norm-placement]`；norm-placement 变成 `[rmsnorm-dyt, qk-norm]`。
   - Task 7：glu-ffn `[rmsnorm-dyt, gated-attention]`；rmsnorm-dyt 变成 `[norm-placement, glu-ffn]`；gated-attention 加 glu-ffn。
   留给 4c：norm-placement 加 hyper-connections-attnres（约定文件原来写的是 residual-stream，以 4c 计划为准）；glu-ffn 加 params-flops；attention-variants 加 params-flops。每加一条，对面那页也要加。
8. **解法：** 都用 NumPy、float64，`# @step` 分步，⚠️ / 💡 单独一行。rmsnorm-dyt 的参数梯度用 region 里的 `sum_rows`（放在 region 外，页面上就看不到）；DyT 的 $\alpha$ 是 0 维数组，方便和其他参数一起做中心差分。glu-ffn 的 `init_ffn`、`init_swiglu`、`n_params` 只给测试用，放在 region 外。和图联动的行在行尾写 `# @hl:<key>`（一行只能写一个 key）：rmsnorm-dyt 的 `mu`、`r`、`t` 三行；glu-ffn 的 `swiglu_ffn` 为此拆成 `gate = silu(x @ W_gate)`、`up = x @ W_up`、`return (gate * up) @ W_down` 三行，和原来的一行写法等价（`glu-ffn-code` 答案里的一行写法不改）。
9. **数字的来源和口径**（详见下面「核对过的数字」）：2026 年的论文（2602.08064、2604.23434、2608.13156、2611.12729、2601.09719）只用摘要里的说法；2502.02732（Peri-LN）、2408.00118（Gemma 2）、2501.00656（OLMo 2）、2503.10622（DyT）、2302.13971（LLaMA）读了 HTML 版；2002.04745、2203.00555、2105.13290、2002.05202、2307.09288 读了 PDF。凡是只在一篇论文、一个规模上看到的结论，正文都写明规模（例如 KiteNorm「1.3B 以内」、2608.13156「9 层的 student」、2604.23434「$T/P < 1.84$」）。
10. **E2E 端口：** 一律 4399（README 和 `playwright.config.ts` 的默认值），绝不碰 4321。
11. **rmsnorm-dyt 的图（Task 4）是一个玩具向量。** 8 维，$[0.6, -0.4, 0.9, -0.7, 0.3, x_6, -0.5, 0.2]$，第 6 个数是离群值（滑块 1–8，初始 6）；$\gamma = 1$、$\beta = 0$、不带 $\varepsilon$，标准差用有偏估计（和 `layer_norm` 一致）。四排柱子（输入、LayerNorm、RMSNorm、DyT）共用一个纵轴比例尺，输入的离群值超过 3 时截断，上方写出数值；输入那一排画均值 $\mu$ 和 RMS 两条虚线。读数给出统计量、第 3 个数 0.9 变成多少、离群值变成多少。要让读者看到：离群值变大时，LayerNorm 和 RMSNorm 的统计量跟着变大，其他 7 个数一起变小（RMSNorm 后的 0.9 从 1.42 降到 0.31）；LayerNorm 还要减去被拉高的均值，其他数大多变成负数；DyT 逐元素计算，其他 7 个数完全不变（$\alpha = 1$ 时 0.9 一直变成 0.72），只有离群值被压扁。$\alpha$ 的滑块是 0.1–2.0（初始 1.0），拖大时小的数也开始饱和。
12. **glu-ffn 的图（Task 6）用面积表示参数量。** 矩阵画成方块，宽度正比于隐藏维度（$4d$ 是 96 像素，$8d/3$ 是 64 像素），高度正比于 $d$（24 像素），所以 ReLU FFN 的两个方块和 SwiGLU FFN 的三个方块总面积相同（$8d^2$，单元测试锁定）。SwiGLU 的 gate、up 两路并排，gate 那一路（$W_{\text{gate}}$ 和 SiLU）用主色，是「门」；ReLU 面板的 $W_1$、$W_2$ 和 SwiGLU 的 $W_{\text{up}}$、$W_{\text{down}}$ 共用 `up`、`down` 两个 key。下方小图画 ReLU、GELU、SiLU 三条曲线，本结构的用主色；GELU 用 tanh 近似，只是示意。

**联动 key（同一页里一个 key 只表示一种东西）：**

| 页面 | key | 图里 | 维度表 | 代码里 |
|---|---|---|---|---|
| norm-placement | `ln` | 四个面板里的 6 个 LN 方块 | 「norm 的位置」列 | — |
| norm-placement | `skip` | 主路径上的 9 根箭头（Post-LN 3 根，其余各 2 根） | 「恒等路径上」列（`key: true`，整列底色） | — |
| norm-placement | `depth` | 四张小图里本结构的那条曲线（主色） | 「‖h‖ 随深度（示意）」列 | — |
| rmsnorm-dyt | `mean` | 输入那一排的 $\mu$ 虚线 + LayerNorm 那一排的 8 根柱子 | — | `mu = x.mean(axis=-1, keepdims=True)` |
| rmsnorm-dyt | `rms` | 输入那一排的 RMS 虚线 + RMSNorm 那一排的 8 根柱子 | — | `r = np.sqrt(…)` |
| rmsnorm-dyt | `tanh` | DyT 那一排的 8 根柱子 | — | `t = np.tanh(alpha * x)` |
| glu-ffn | `gate` | SwiGLU 面板的 $W_{\text{gate}}$ 和 SiLU 两个方块 | 「门」列 | `gate = silu(x @ W_gate)` |
| glu-ffn | `up` | 两个面板的升维矩阵（$W_1$、$W_{\text{up}}$） | — | `up = x @ W_up` |
| glu-ffn | `down` | 两个面板的降维矩阵（$W_2$、$W_{\text{down}}$） | — | `return (gate * up) @ W_down` |

**核对过的数字：**
- rmsnorm-dyt 的图（Task 4 的单元测试和 Task 5 的 E2E 锁定）：离群值为 6 时 $\mu = 0.80$、$\sigma = 2.03$、RMS $= 2.19$；离群值从 1 到 8，RMS 从 0.63 到 2.88，$1/\mathrm{RMS}$ 从 1.58 到 0.35，RMSNorm 之后的 0.9 从 1.42 到 0.31；离群值为 6 时 LayerNorm 之后其他 7 个数里 6 个是负数；$\tanh(0.9) = 0.72$、$\tanh(1.8) = 0.95$、$\tanh(6) = 1.00$。glu-ffn 的小图：SiLU 的最小值约 −0.278（$x \approx -1.278$），GELU 约 −0.17（$x \approx -0.75$）。
- norm-placement 的图（Task 2 的单元测试锁定）：Pre-LN 的递推有闭式解 $v_l = 11\cdot1.1^l - 10$，$l = 24$ 时 $\sqrt{98.35} = 9.917$；$\sqrt{25} = 5.00$；Post-LN 1.00。纵轴 0–10，所以 Pre-LN 的曲线刚好在框内。
- 手算（答案里用到）：
  - Pre-LN 64 个 RMS 为 1 的子层：$\sqrt{65} = 8.06$；最后一个子层加的量占残差流的 $1/\sqrt{64} = 12.5\%$；LN 雅可比的 $1/\sigma$ 让第 64 个子层的那一项只有第 1 个的约 1/8。
  - DeepNorm（只有编码器或只有解码器）：$\alpha = (2N)^{1/4}$、$\beta = (8N)^{-1/4}$；$N = 1000$ 时 $2000^{1/4} = 6.69$、$8000^{-1/4} = 0.106$。1000 层 = 2500 个子层（原文）。
  - FFN 参数：attention $4d^2$、FFN $8d^2$。Llama 2 7B（$d = 4096$）：attention $4\times4096^2 = 67{,}108{,}864$，FFN $3\times4096\times11008 = 135{,}266{,}304$，FFN 占 66.8%；$3\times11008/(8\times4096) = 1.0078$。Llama 3 8B（8 个 KV head）：attention $2.5d^2 = 41{,}943{,}040$，FFN $3\times4096\times14336 = 176{,}160{,}768 = 10.5d^2$，占 80.8%；$13d^2/12d^2 = 1.083$；$3\times14336/(8\times4096) = 1.3125$。
  - 隐藏维度：$\lfloor 8\times4096/3\rfloor = 10922$，向上取整到 256 的倍数 11008（向下是 10752）；$\lfloor 10922\times1.3\rfloor = 14198$，向上取整到 1024 的倍数 14336；$\lfloor 8\times8192/3\rfloor = 21845$，$\lfloor 21845\times1.3\rfloor = 28398$，向上取整到 4096 的倍数 28672；$d = 768$ 时 2048（GLU Variants 论文的 $d_{ff}$）。隐藏维度直接用 $4d$ 时参数 $12d^2$（1.5 倍）。
  - 反向要存的激活：ReLU FFN 一份 $4d$；SwiGLU 两份 $8d/3$，共 $16d/3$，多三分之一。
  - LLaMA 7B 在 200B token 上训练：$T/P = 200/6.7 \approx 30$。
  - DyT 漏掉 $dx$ 里的 $\alpha$：梯度多乘 $1/\alpha$，$\alpha = 0.5$ 时大一倍。无偏方差：$\hat x$ 整体乘上 $\sqrt{(d-1)/d}$。
- 论文（标题都核对过 arXiv 摘要页）：
  - 2002.04745（Xiong et al.）：Post-LN 最后一层 FFN 参数的梯度 $O(d\sqrt{\ln d})$、与 $L$ 无关，Pre-LN 是 $O(d\sqrt{\ln d/L})$；Lemma 2：Pre-LN $(1+l/2)d \le \mathbb E\|x_l\|^2 \le (1+3l/2)d$；Pre-LN 去掉 warmup 能达到相当的效果、训练时间和调参都少得多。
  - 2004.08249（Admin）：梯度不平衡不是根本原因，是放大效应。
  - 2105.13290（CogView，4B 参数）：Sandwich-LN 在每个残差分支末尾加 LayerNorm，防止主路径的值爆炸。
  - 2203.00555（DeepNet）：上面的 $\alpha$、$\beta$；$\beta$ 用于 `ffn`、`v_proj`、`out_proj` 的初始化，`q_proj`、`k_proj` 用 1；1000 层；7482 个翻译方向，200 层 3.2B 的模型明显好于 48 层 12B 的此前最好模型（正文不写评测指标的缩写）。
  - 2403.17887：删掉多达一半的层，经 QLoRA 修复后问答基准下降很小。
  - 2408.00118（Gemma 2）：对每个子层的输入和输出都做 RMSNorm。2501.00656（OLMo 2）：reordered norm，$h = x + \mathrm{RMSNorm}(\mathrm{Attention}(x))$，另加 QK-norm。
  - 2412.13795（Mix-LN）：浅层 Post-LN、深层 Pre-LN，70M–7B。
  - 2502.02732（Peri-LN）：400M、1.5B、3.2B（不含嵌入），30B token，5 个种子；式 (4) $\mathrm{Var}(x_{l+1}) \approx \mathrm{Var}(x_l) + \beta_0$；初始化时 Pre-LN、Peri-LN 都线性增长，训练后分开；3.2B Pre-LN 在 0.5B token 时最大激活超过 FP16 上限；梯度范数 Post ≫ Pre ≫ Peri；Gemma 2 / 3、OLMo 2 已在用输出 norm；RMSNorm 和 LayerNorm 互换没有明显差别。
  - 2502.05795（Curse of depth）：Llama、Mistral、DeepSeek、Qwen 近一半的层作用不如预期；LayerNorm Scaling 把第 $l$ 层 LN 的输出乘 $1/\sqrt l$，130M–7B。
  - 2602.08064（SiameseNorm）：两条流共享残差块，400M、1.3B 稠密、15B MoE、ViT、DiT，沿用 Pre-Norm 配方。
  - 2608.13156：Qwen3-8B 当 teacher、9 层 student；联合训练差 0.0004，课程式加深时 Post-LN 好 0.0328；按活跃层 token 数对齐的对照仍然更差；Pre-LN 有结构性 token 的尺度漂移，加深前最后一个 block 近似恒等。
  - 2611.12729（KiteNorm）：decoder-only、1.3B 以内；LayerNorm 雅可比上界、秩塌缩；残差缩放、方差正则、标量化的双重归一化；已有 Post-LN 方法赢不了强的 Pre-LN 基线；在各自最优学习率下超过主流基线，scaling law 在深度、宽度、batch、训练预算上都对它有利。
  - 1910.07467（RMSNorm）：假设 re-centering 不变性可有可无；效果与 LN 相当，运行时间少 7%–64%（不同模型）；pRMSNorm。
  - 2503.10622（DyT）：LayerNorm 常呈 tanh 形的 S 曲线；LLaMA 7B–70B、200B token 与 RMSNorm 持平；非 LLM 默认 $\alpha_0 = 0.5$；LLM 上 7B 为 0.8 / 0.2、13B 为 0.6 / 0.15（attention 里 / 其他），越宽越小；嵌入层后加一个可学习标量。
  - 2512.10938（Derf）：$\mathrm{erf}(\alpha x + s)$；先研究逐点函数的性质再大规模搜索；视觉识别与生成、语音、基因序列上超过 LN、RMSNorm、DyT；收益主要来自泛化。
  - 2601.09719（BHyT）：tanh 加数据决定的输入界；每个 block 只精确算一次统计量；相对 RMSNorm 训练快 1.6%、生成吞吐高 1.77%。
  - 2604.23434：GPT-2 系列 64M–3.78B、1M–118M token，Llama 和 ViT 交叉验证；64M/1M 好 27.3%，64M/118M 差 18.8%；3.78B 时 1M 的好处变成差 1.7%；118M 的劣势可达 27.9%；饱和 49% 对 23%；12 组标定上 500 步的饱和启发式样本内 75%（AUC 0.75），留一个规模时 50%；HardTanh、调大 $\alpha$、dropout 0.5 三个干预；Llama-DyT 的崩溃定位到 SwiGLU 的门（3 个种子，$r = 0.94$）；$T/P < 1.84$。
  - 1612.08083（GLU）、2002.05202（GLU Variants，表 1 的 16 个数、C4 上的 span-filling、65,536 步训 4 次、下游「有噪声，多数任务上 GLU 变体最好」、"divine benevolence" 原话）、2012.14913（FFN 占 2/3 参数；key-value 记忆；浅层表层模式、深层语义；value 集中在模式之后的 token 上）、2302.13971（"$\frac23 4d$ instead of $4d$ as in PaLM"）、2307.09288（附录 A.2.1：30B、150B token 上比较注意力变体，FFN 维度 MQA 乘 1.33、GQA 乘 1.3 来补偿参数）、2407.21783（表 3：Llama 3 8B 的 FFN 维度 14,336、32 个 head、8 个 KV head）、2409.12517（FP8 训练到 2T token，SwiGLU 在长时间训练后放大离群值，和权重对齐有关，Smooth-SwiGLU）。
- 凭记忆、但有把握的事实（页面里没有另标来源）：原始 Transformer $d = 512$、$d_{ff} = 2048$；Llama 2 7B `multiple_of` 256、Llama 3 8B `multiple_of` 1024 和 `ffn_dim_multiplier` 1.3、Llama 2 70B `multiple_of` 4096 和 1.3（Meta 公开的 `params.json` 和 `model.py`）；Meta 的 Llama 代码里 `w1` 是 gate、`w3` 是 up、`w2` 是 down，Hugging Face 叫 `gate_proj`、`up_proj`、`down_proj`；PyTorch 的 LayerNorm 反向保存输入、均值和 $1/\sigma$；FP16 的最大值 65504。

## Global Constraints

- **端口：** 绝不使用、也不探测 4321 端口（本机另有一个无关的服务）。
  - E2E 只用这一种方式运行：`env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`。只跑某个文件时在后面加路径，例如 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/norm-placement.spec.ts`。
  - E2E 测的是 `dist/`，改了代码或内容要先 `npm run build`。
  - 跑完用 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 确认没有输出，也就是没有残留进程。
  - 不加 `--host`，不绑定 `0.0.0.0`：所有本地服务只监听本机。
- **每个任务的检查顺序：** `npm run typecheck` → `npx vitest run` → `npm run test:py`（有新解法时）→ `npm run build` → E2E。每一步的预期输出写在任务里。
- **依赖：** 不新增任何 npm 或 Python 依赖。万一要改 npm 依赖，用 `npx -y npm@11.21.3 install …`（CI 的 Node 24 自带 npm 11.21.3）。
- **Python：** 用 `npm run test:py`（有 `.venv/` 就用里面的 Python）。不要往全局 Python 里 `pip install`。
  - 做「确认测试抓得住错误」那几步时，如果结果和预期对不上，先执行 `find solutions -name __pycache__ -prune -exec rm -rf {} +` 再跑：同一秒内改了文件、文件大小又没变时，Python 会用旧的 `.pyc`。
- **import 路径：** `src/lib/**` 和 `src/components/viz/**` 用相对路径（`../../lib/norm-placement`），因为 Vitest 没有 `@/` 别名；MDX 和 `.astro` 用 `@/`。`tests/e2e/content.ts` 也用相对路径。
- **内容规则：**
  - 界面和正文用中文，技术术语保留英文。只用公开资料，网站对整个互联网公开。使用包容性用语。
  - 头部：`reviewed: false`、`updated: 2026-12-15`；不用 YAML 锚点和 `<<:` 合并键。
  - `related` 只能指向已经存在的知识点，而且必须双向：A 列了 B，B 也要列 A（Task 1 之后由 `samples.spec.ts` 检查）。每个任务结束时都要双向成立。
  - 正文的二级标题只有 `## 直觉`、`## 图示`、`## 推导`、`## 手撕`，按这个顺序；图示和手撕可以没有，直觉和推导必须有。「面试追问」和「论文」由页面自动生成。
  - 题目 `id` 用 kebab-case、全站唯一，前缀 `norm-place-`、`rmsnorm-`、`glu-ffn-`；`type` ∈ 概念 / 对比 / 计算 / 开放 / 手撕。答案是 Markdown + KaTeX，正文和答案都**不用表格**，用列表。
  - 每个知识点至少一张图（spec §1）。「对比」题只写本页图示里真的画出来的对比：每道对比题都会出现「↑ 回看图示对比」。没有图示的页面不写对比题。
  - 2026 年 6 月以后的论文，事实只能来自 `.superpowers/sdd/phase2-batch1-frontier.md` 或 arXiv 摘要；本计划里的内容已经按这个要求写好，照抄即可，不要自行增补数字。
  - 全大写缩写（至少两个大写字母）必须已经登记在 `src/data/glossary.ts`，否则构建失败；代码、公式、链接地址里的不算，glossary 自己的 `desc` 也按正文检查。本计划新登记的只有 `LN`、`FFN`、`GLU`、`FP8`。正文里不要写 `BERT`、`CE`、`BLEU`、`GLUE`、`SQuAD`、`DNA`、`AUC`、`LNS`、`BN`、`GEGLU`、`E4M3` 这类没登记的词。
  - 措辞（4a 终审）：乘一个小于 1 的数写「乘上 x」，不写「缩小 x 倍」；logit 的尺度越大，温度越低（尺度本身是「逆温度」）；引用别的页面写「〈页面标题〉那一页」，引用本页写「本页「〈节名〉」一节」，不写「下一题」，也不用「一节」指别的页面；正文里的数学符号放进 `$…$`（$W_O$、$q$、$k$），代码标识符放进反引号（`q_proj`、`multiple_of`）。
  - 手机上的行内代码：`global.css` 已经给正文和答案里的行内代码加了 `overflow-wrap: anywhere`，但仍然不要在正文里写很长的行内代码。`smoke.spec.ts` 在 390 宽下检查每一页有没有横向溢出（`scrollWidth - clientWidth`），不需要另写溢出测试。
  - MDX 里组件属性不能出现 `>`（例如 `=>`、`->`）；Compare 的单元格不要以 `+ ` 开头；正文里公式以外不要写 `{`、`}`；KaTeX 里 `\max` 做下标要加花括号。
  - 任何题目和答案都不能包含 `repeat_interleave`。
- **图：**
  - 颜色只用 `src/styles/tokens.css` 的变量。文字只用 `--text`、`--text-2`、`--accent`、`--warn-text`（都已在 `PAIRS` 里）。CSS 只追加到 `src/styles/viz.css` 末尾，类名前缀 `nb__`（Task 2）、`ndx__`（Task 4）、`ffb__`（Task 6），不改已有规则。
  - 组件单元测试用 `renderToStaticMarkup`，E2E 只用 `toHaveText` / `toContainText` / 计数 / 属性断言，不比较 HTML。
  - 每张图都要在 1280×800 和 390×844 下、亮色和暗色主题下各看一遍（Task 3、5、7 的「人工看一遍」）。
  - Explorable 的 E2E 先用 `hydrate(page, 'figure.viz-explorable')` 等岛水合完，再用 `getByRole('slider', { name })` 加键盘（`End`、`Home`）拖动滑块。
- **修改已有文件：** 每处修改都写成「原文 / 改成」两个代码块。原文在文件里恰好出现一次，可能只是一行里的一段（例如 README 的长段落）；代码块末尾的换行只是排版，不算在原文里。用编辑工具做精确替换，不要凭印象重写整段。
- **网址：** 线上地址是 `/llm-knowledge/<module>/<id>/`，本地 preview 的 base 是 `/`；E2E 里写相对路径（`transformer/norm-placement/`），断言链接时只比较结尾（`/\/transformer\/norm-placement\/$/`）。
- **分支与提交：** 在 `plan-4b-norms-ffn` 分支上工作，每个任务一个提交，提交信息逐字使用任务里给的。git 的用户名和 noreply 邮箱已经配好，不要改 git config。不要 push、不要合并，由控制方合并和部署。

---

## File Structure

| 文件 | 职责 | 任务 |
|---|---|---|
| `tests/e2e/content.ts`（改） | 多导出每页的 `sections`（正文二级标题）和 `papers`（论文总数） | 1 |
| `tests/e2e/samples.spec.ts`（整文件替换） | 每个知识点一个测试：题数、论文、徽标、相关链接（双向）、章节顺序 | 1 |
| `src/lib/norm-placement.ts`（新） | 四种结构的方框位置、深度曲线、SVG 几何 | 2 |
| `src/components/viz/NormBlock.tsx`（新） | norm-placement 的 Compare 面板（静态） | 2 |
| `src/styles/viz.css`（末尾追加） | `nb__*`、`ndx__*`、`ffb__*` 各一节 | 2、4、6 |
| `tests/unit/norm-placement.test.ts`、`tests/unit/norm-block.test.tsx`（新） | 纯函数和组件的单元测试 | 2 |
| `src/content/topics/transformer/norm-placement.mdx`（新，Task 5 改 `related`） | 知识点内容 | 3、5 |
| `src/lib/norm-dyt-demo.ts`（新） | rmsnorm-dyt 的玩具向量、三种 norm、SVG 几何 | 4 |
| `src/components/viz/NormDytExplorer.tsx`（新） | rmsnorm-dyt 的 Explorable（`NormDytBars` + 两个滑块） | 4 |
| `tests/unit/norm-dyt-demo.test.ts`、`tests/unit/norm-dyt-figure.test.tsx`（新） | 纯函数和组件的单元测试 | 4 |
| `solutions/transformer/rmsnorm_dyt.py` + `test_rmsnorm_dyt.py`（新） | LayerNorm / RMSNorm / DyT 的前向和反向 | 5 |
| `src/content/topics/transformer/rmsnorm-dyt.mdx`（新，Task 7 改 `related`） | 知识点内容 | 5、7 |
| `src/lib/ffn-blocks.ts`（新） | 两种 FFN 的矩阵、激活函数曲线、SVG 几何 | 6 |
| `src/components/viz/FfnBlock.tsx`（新） | glu-ffn 的 Compare 面板（静态） | 6 |
| `tests/unit/ffn-blocks.test.ts`、`tests/unit/ffn-block.test.tsx`（新） | 纯函数和组件的单元测试 | 6 |
| `solutions/transformer/glu_ffn.py` + `test_glu_ffn.py`（新） | ReLU FFN、SwiGLU FFN、隐藏维度 | 7 |
| `src/content/topics/transformer/glu-ffn.mdx`（新） | 知识点内容 | 7 |
| `src/content/topics/transformer/qk-norm.mdx`、`gated-attention.mdx`（改 `related`） | 反向链接 | 3、7 |
| `src/data/glossary.ts`（改） | `LN`、`FFN`；`RMS` 的 topic；`FFN` 的 topic、`GLU`、`FP8` | 3、5、7 |
| `tests/e2e/norm-placement.spec.ts`、`rmsnorm-dyt.spec.ts`、`glu-ffn.spec.ts`（新） | 每个新知识点的 E2E | 3、5、7 |
| `README.md`（改） | samples 的说明、三个图组件、联动 key、现有的解法 | 1–7 |

**测试数量（用来核对每个任务的输出）：**

| 任务结束后 | Vitest | pytest | `npm run build` 的页面数 | E2E（passed / skipped） |
|---|---|---|---|---|
| 开始前（main，8ae798f） | 272 | 68 | 17 | 205 / 11 |
| Task 1 | 272 | 68 | 17 | 219 / 11 |
| Task 2 | 284 | 68 | 17 | 219 / 11 |
| Task 3 | 284 | 68 | 18 | 227 / 11 |
| Task 4 | 296 | 68 | 18 | 227 / 11 |
| Task 5 | 296 | 84 | 19 | 241 / 11 |
| Task 6 | 303 | 84 | 19 | 241 / 11 |
| Task 7 | 303 | 94 | 20 | 255 / 11 |

E2E 的增量：Task 1 把一个循环 8 页的测试拆成 8 个，每个 project 多 7 个（+14）；之后每加一页，samples 多 2 个，再加上这一页自己的 spec（norm-placement 3 个、rmsnorm-dyt 6 个、glu-ffn 6 个，各乘 2）。Task 2、4、6 只加单元测试（12、12、7 个），E2E 不变。这张表是在本计划所在的提交（1bd7a1c，代码和 `main` 的 8ae798f 相同）的副本上逐个任务执行本计划时跑出来的，每个任务结束时的状态都跑过全部检查。开始前的数字如果不一样，后面每一行按同样的差值调整。

---
### Task 1: `samples.spec.ts` 每个知识点一个测试，加章节顺序和双向链接

**推荐模型：** mid（改动不大，但要理解派生的检查为什么在现有内容上成立，并确认改坏内容时它真的失败）

**Files:**
- Modify: `tests/e2e/content.ts`
- Replace: `tests/e2e/samples.spec.ts`
- Modify: `README.md`

**Interfaces:**
- Consumes：`tests/e2e/content.ts` 现有的 `TOPICS`、`topic(id)`、`TopicInfo`。
- Produces：
  - `TopicInfo` 新增 `papers: number`（论文总数）和 `sections: string[]`（正文里 `## ` 开头的标题，按出现顺序，例如 `['直觉', '推导', '手撕']`）。
  - `samples.spec.ts` 里每个知识点一个测试，名字是 `` `${module}/${id}: questions, arXiv papers, review badge, related links and section order` ``。后面的任务加页面时不改这个文件。

- [ ] **Step 1: 给 `content.ts` 加两个字段**

`tests/e2e/content.ts`，四处修改。

（1）原文：

```ts
  /** 有 arXiv 编号的论文数（页面上渲染成 https://arxiv.org/abs/… 链接） */
  arxivPapers: number;
```

改成：

```ts
  /** 论文总数（大于 0 时页面上有「论文」一节） */
  papers: number;
  /** 有 arXiv 编号的论文数（页面上渲染成 https://arxiv.org/abs/… 链接） */
  arxivPapers: number;
```

（2）原文：

```ts
  coding: boolean;
}
```

改成：

```ts
  coding: boolean;
  /** 正文里的二级标题，按出现顺序，例如 ['直觉', '图示', '推导', '手撕'] */
  sections: string[];
}
```

（3）原文：

```ts
    arxivPapers: (fm.papers ?? []).filter((p) => p.arxiv).length,
```

改成：

```ts
    papers: (fm.papers ?? []).length,
    arxivPapers: (fm.papers ?? []).filter((p) => p.arxiv).length,
```

（4）原文：

```ts
    coding: questions.some((q) => q.type === '手撕') || /^##[ \t]+手撕[ \t]*$/m.test(m[2]),
```

改成：

```ts
    coding: questions.some((q) => q.type === '手撕') || /^##[ \t]+手撕[ \t]*$/m.test(m[2]),
    sections: [...m[2].matchAll(/^##[ \t]+(.+?)[ \t]*$/gm)].map((h) => h[1]),
```

- [ ] **Step 2: 替换 `samples.spec.ts`**

整个文件替换成：

```ts
import { expect, test } from '@playwright/test';
import { ALL_QUESTIONS, CLICKABLE_MODULES, moduleStats, tileText, topic, TOPICS, TYPE_COUNTS } from './content';

// 站点级的数字都从 src/content 里算（见 ./content.ts），增删知识点和题目不用改这里。
// 每个知识点一个 test：哪一页出错，报告里直接是那一页的名字。
// 只有第一阶段的 5 个样例还有写死的结构要求：六节编号、一份带标注的手撕代码、原有的相关链接。
const PHASE1 = [
  { module: 'transformer', topic: 'attention-variants', related: ['position-encoding/rope/'] },
  { module: 'position-encoding', topic: 'rope', related: ['transformer/attention-variants/'] },
  { module: 'distributed', topic: 'zero-fsdp', related: ['alignment-rl/ppo-dpo-grpo/', 'coding/mlp-backprop/'] },
  { module: 'alignment-rl', topic: 'ppo-dpo-grpo', related: ['distributed/zero-fsdp/'] },
  { module: 'coding', topic: 'mlp-backprop', related: ['distributed/zero-fsdp/'] },
];

test('the home page links exactly the modules that have content, with their counts', async ({ page }) => {
  await page.goto('./');
  await expect(page.locator('a[data-module]')).toHaveCount(CLICKABLE_MODULES.length);
  for (const id of CLICKABLE_MODULES) await expect(page.locator(`a[data-module="${id}"]`)).toContainText(tileText(id));
});

test('the quiz bank holds every question in the content files, grouped by type', async ({ page }) => {
  await page.goto('quiz/');
  await expect(page.locator('[data-bank-count]')).toHaveText(String(ALL_QUESTIONS.length));
  await expect(page.locator('[data-bank-group]')).toHaveCount(TYPE_COUNTS.length);
  for (const [type, n] of TYPE_COUNTS) await expect(page.locator(`#bank-root .qi[data-type="${type}"]`)).toHaveCount(n);
});

// 知识点页上 h2[data-n] 的固定顺序：正文四节（图示、手撕可以没有），然后是面试追问和论文
const BODY_SECTIONS = ['直觉', '图示', '推导', '手撕'];
const BODY_REQUIRED = ['直觉', '推导'];
const SECTION_ORDER = [...BODY_SECTIONS, '面试追问', '论文'];

for (const t of TOPICS) {
  test(`${t.module}/${t.id}: questions, arXiv papers, review badge, related links and section order`, async ({ page }) => {
    await page.goto(`${t.module}/${t.id}/`);
    await expect(page.locator('#interview .qi')).toHaveCount(t.questions.length);
    await expect(page.locator('#references a[href^="https://arxiv.org/abs/"]')).toHaveCount(t.arxivPapers);
    await expect(page.locator('.badge--warn')).toHaveCount(t.reviewed ? 0 : 1);
    if (!t.reviewed) await expect(page.locator('.badge--warn')).toHaveText('未审核');
    await expect(page.locator('#related a')).toHaveCount(t.related.length);
    for (const r of t.related) {
      const target = topic(r);
      await expect(page.locator(`#related a[href$="/${target.module}/${target.id}/"]`), `→ ${r}`).toHaveCount(1);
      // 相关链接是双向的：A 列了 B，B 也要列 A
      expect(target.related, `${r} 的 related 里没有 ${t.id}`).toContain(t.id);
    }

    for (const s of t.sections) expect(BODY_SECTIONS, `正文里多了一节「${s}」`).toContain(s);
    for (const s of BODY_REQUIRED) expect(t.sections, `正文里缺「${s}」一节`).toContain(s);
    const present = [...t.sections, '面试追问', ...(t.papers > 0 ? ['论文'] : [])];
    await expect(page.locator('h2[data-n]')).toHaveText(SECTION_ORDER.filter((s) => present.includes(s)));
  });
}

test('the five phase-1 samples keep the six numbered sections, one annotated solution and their links', async ({ page }) => {
  for (const s of PHASE1) {
    await page.goto(`${s.module}/${s.topic}/`);
    await expect(page.locator('h2[data-n]')).toHaveText(['直觉', '图示', '推导', '手撕', '面试追问', '论文']);
    await expect(page.locator('figure.ac')).toHaveCount(1);
    for (const r of s.related) await expect(page.locator(`#related a[href$="/${r}"]`), `${s.topic} → ${r}`).toHaveCount(1);
  }
});

test('the coding module lists its own topics first, then 手撕 from the other modules', async ({ page }) => {
  await page.goto('coding/');
  const own = TOPICS.filter((t) => t.module === 'coding');
  const others = TOPICS.filter((t) => t.module !== 'coding' && t.coding);
  expect(own.length + others.length).toBe(moduleStats('coding').topics);
  const first = page.locator('.cards').first();
  await expect(first.locator('article[data-topic]')).toHaveCount(own.length);
  for (const t of own) await expect(first.locator(`article[data-topic="${t.id}"]`)).toBeVisible();
  const section = page.locator('section', { has: page.getByRole('heading', { name: '其他模块中的手撕' }) });
  await expect(section.locator('article[data-topic]')).toHaveCount(others.length);
  for (const t of others) await expect(section.locator(`article[data-topic="${t.id}"]`)).toHaveCount(1);
});
```

- [ ] **Step 3: 在现有内容上跑一遍**

Run: `npm run typecheck && npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/samples.spec.ts`
Expected：typecheck 退出码 0；`17 page(s) built`；`24 passed`（每个 project 12 个：首页、题库、coding 模块、第一阶段样例各 1 个，8 个知识点各 1 个）。这一步不会先失败：它是把原来的检查拆开、再加两条现有内容已经满足的检查。

- [ ] **Step 4: 确认测试抓得住典型的错误**

临时做两处改动（不要提交）：
- `src/content/topics/position-encoding/rope.mdx`：把 `## 直觉` 和 `## 图示` 两行的文字互换（两节的内容不动），章节顺序就错了；
- `src/content/topics/transformer/qk-norm.mdx`：把 `related: [attention-basics, gated-attention, attention-variants]` 改成 `related: [attention-basics, attention-variants]`，gated-attention 指向 qk-norm、qk-norm 却不指回去。

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/samples.spec.ts --project=desktop`
Expected：`3 failed`、`9 passed`。失败的是 `position-encoding/rope: …`（`h2[data-n]` 的顺序）、`transformer/gated-attention: …`（报错信息是 `qk-norm 的 related 里没有 gated-attention`）和 `the five phase-1 samples keep the six numbered sections, …`（rope 是第一阶段的样例）。qk-norm 自己的测试通过：它列出的页面都指回它。

恢复：`git checkout -- src/content/topics/position-encoding/rope.mdx src/content/topics/transformer/qk-norm.mdx`，再 `npm run build`。

- [ ] **Step 5: README**

原文：

```markdown
`samples.spec.ts` 只对第一阶段的 5 个样例保留写死的结构要求（六节编号、一份带标注的代码、原有的相关链接）。
```

改成：

```markdown
`samples.spec.ts` 给每个知识点生成一个测试，检查题数、论文数、徽标、相关链接（链接必须双向：A 的 `related` 里有 B，B 的也要有 A）和章节顺序（直觉 / 图示 / 推导 / 手撕 / 面试追问 / 论文，图示和手撕可以没有）；第一阶段的 5 个样例另外保留写死的结构要求（六节编号、一份带标注的代码、原有的相关链接）。
```

- [ ] **Step 6: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  272 passed (272)`；`17 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`219 passed`、`11 skipped`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 7: 提交**

```bash
git add tests/e2e/content.ts tests/e2e/samples.spec.ts README.md
git commit -m "test: one samples test per topic, with section order and two-way related links"
```

---
### Task 2: norm-placement 的方框图和深度小图（`NormBlock`）

**推荐模型：** cheap（代码完整，照抄；只需看懂测试为什么这样断言）

**Files:**
- Create: `src/lib/norm-placement.ts`、`src/components/viz/NormBlock.tsx`
- Create: `tests/unit/norm-placement.test.ts`、`tests/unit/norm-block.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加）、`README.md`

**Interfaces:**
- Consumes：图元 `Arrow`、`Block`、`Board`（`src/components/viz/primitives/`）：`Block` 渲染 `g.viz-block.viz-tone-<tone>.<className>[data-hl]`，`Arrow` 渲染 `g.viz-arrow[data-hl]`（线 + 箭头）。
- Produces：
  - `src/lib/norm-placement.ts`：`type NormKind = 'post' | 'pre' | 'sandwich' | 'peri'`；`type DepthRule = 'post' | 'pre' | 'peri'`；`NORM_KINDS`、`DEPTH_RULES`、`RULE_OF`（sandwich 和 peri 都映射到 `'peri'`）、`KIND_NAME`（`Post-LN`、`Pre-LN`、`Sandwich-LN`、`Peri-LN`）；`DEPTH = { L: 24, BETA: 1, RHO2: 0.1 }`；`depthCurve(rule, L = 24): number[]`（L + 1 个数，L 不是非负整数时抛错）；`NB`（方框图几何）、`normBoxes(kind): NormBox[]`；`NC`（小图几何，纵轴 0–10）、`curvePath(values): string`（越界或少于两个点时抛错）。4c 画别的深度曲线时可以复用 `depthCurve`、`curvePath`。
  - `NormBlock`（`src/components/viz/NormBlock.tsx` 的默认导出）：`<NormBlock kind="post|pre|sandwich|peri" />`。输出 `div.nb[data-nb=<kind>]`，里面两个 `<Board>`：方框图（LN 方块 `g.nb__ln[data-hl="ln"]`、子层方块 `g.nb__f`、主路径箭头 `g.viz-arrow[data-hl="skip"]`）和深度小图（3 条 `path.nb__curve`，本结构那条另有 `nb__curve--own`、`nb__curve--<rule>` 和 `data-hl="depth"`）；下面是读数 `div.nb__val`，里面 `<b data-v="end">` 是第 24 个子层之后的值（`1.00`、`9.92`、`5.00`）。

- [ ] **Step 1: 写失败的单元测试**

`tests/unit/norm-placement.test.ts`：

```ts
import { describe, expect, it } from 'vitest';
import { curvePath, DEPTH, depthCurve, NB, NC, NORM_KINDS, normBoxes, RULE_OF } from '../../src/lib/norm-placement';

describe('depthCurve', () => {
  it('Post-LN stays at 1, Sandwich / Peri-LN grow as √(1 + l), Pre-LN grows exponentially', () => {
    const post = depthCurve('post');
    const peri = depthCurve('peri');
    const pre = depthCurve('pre');
    for (const c of [post, peri, pre]) expect(c).toHaveLength(DEPTH.L + 1);
    expect(new Set(post)).toEqual(new Set([1]));
    peri.forEach((v, l) => expect(v).toBeCloseTo(Math.sqrt(1 + l), 12));
    // v_l = (1 + β/ρ²)(1 + ρ²)^l − β/ρ²，β = 1、ρ² = 0.1 时就是 11·1.1^l − 10
    pre.forEach((v, l) => expect(v).toBeCloseTo(Math.sqrt(11 * 1.1 ** l - 10), 10));
  });
  it('gives the end values shown under the panels', () => {
    expect(depthCurve('post')[DEPTH.L].toFixed(2)).toBe('1.00');
    expect(depthCurve('peri')[DEPTH.L].toFixed(2)).toBe('5.00');
    expect(depthCurve('pre')[DEPTH.L].toFixed(2)).toBe('9.92');
  });
  it('starts together, and Pre-LN is never below Sandwich / Peri-LN', () => {
    const peri = depthCurve('peri');
    const pre = depthCurve('pre');
    expect(pre[0]).toBe(1);
    expect(peri[0]).toBe(1);
    pre.forEach((v, l) => expect(v).toBeGreaterThanOrEqual(peri[l]));
    // 指数增长：相邻两层的方差之比越来越接近 1 + ρ²，而 √(1 + l) 的方差之比趋于 1
    const ratio = (c: number[], l: number) => (c[l + 1] / c[l]) ** 2;
    expect(ratio(pre, DEPTH.L - 1)).toBeGreaterThan(1.1);
    expect(ratio(peri, DEPTH.L - 1)).toBeLessThan(1.05);
  });
  it('rejects a negative or fractional depth', () => {
    expect(() => depthCurve('pre', -1)).toThrow(/non-negative integer/);
    expect(() => depthCurve('pre', 2.5)).toThrow(/non-negative integer/);
  });
});

describe('normBoxes', () => {
  it('puts the norms where each placement puts them', () => {
    const sig = (k: (typeof NORM_KINDS)[number]) => normBoxes(k).map((b) => `${b.label}${b.main ? '@main' : ''}`);
    expect(sig('post')).toEqual(['F', 'LN@main']);
    expect(sig('pre')).toEqual(['LN', 'F']);
    expect(sig('sandwich')).toEqual(['LN', 'F', 'LN']);
    expect(sig('peri')).toEqual(sig('sandwich'));
  });
  it('stacks the branch boxes bottom-up between the split and the add, with room for an arrowhead', () => {
    for (const k of NORM_KINDS) {
      const ys = normBoxes(k).filter((b) => !b.main).map((b) => b.y);
      const stops = [NB.SPLIT_Y, ...ys.flatMap((y) => [y + NB.BOX_H / 2, y - NB.BOX_H / 2]), NB.ADD_Y];
      for (let i = 0; i + 1 < stops.length; i += 2) expect(stops[i] - stops[i + 1], `${k} segment ${i / 2}`).toBeGreaterThanOrEqual(8);
    }
    const main = normBoxes('post').find((b) => b.main)!;
    expect(NB.ADD_Y - NB.ADD_R - (main.y + NB.BOX_H / 2)).toBeGreaterThanOrEqual(8);
    expect(main.y - NB.BOX_H / 2 - NB.OUT_Y).toBeGreaterThanOrEqual(8);
  });
  it('maps Sandwich and Peri-LN to the same depth rule', () => {
    expect(RULE_OF).toEqual({ post: 'post', pre: 'pre', sandwich: 'peri', peri: 'peri' });
  });
});

describe('curvePath', () => {
  it('maps l = 0…L across the plot and the value onto a shared scale', () => {
    const d = curvePath([0, NC.Y_MAX / 2, NC.Y_MAX]);
    expect(d).toBe(`M${NC.X0.toFixed(1)},${NC.Y0.toFixed(1)} L66.0,32.0 L${NC.X1.toFixed(1)},${NC.Y1.toFixed(1)}`);
  });
  it('rejects values outside the shared scale and too-short curves', () => {
    expect(() => curvePath([1, NC.Y_MAX + 0.1])).toThrow(/outside/);
    expect(() => curvePath([1])).toThrow(/two points/);
  });
});
```

`tests/unit/norm-block.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import NormBlock from '../../src/components/viz/NormBlock';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('NormBlock', () => {
  it('Post-LN: one norm on the main path after the add, and a flat curve', () => {
    const out = renderToStaticMarkup(<NormBlock kind="post" />);
    expect(out).toContain('<div class="nb" data-nb="post">');
    expect(out).toContain('aria-label="Post-LN：加完残差之后归一化，norm 在主路径上"');
    expect(count(out, /class="viz-block viz-tone-accent nb__ln" data-hl="ln"/g)).toBe(1);
    expect(count(out, /class="viz-block viz-tone-muted nb__f"/g)).toBe(1);
    // 主路径在 ⊕ 下面一段、⊕ 和 norm 之间一段、norm 和输出之间一段
    expect(count(out, /data-hl="skip"/g)).toBe(3);
    expect(out).toContain('class="nb__curve nb__curve--post nb__curve--own" d="M18.0,51.2');
    expect(out).toContain('第 24 个子层后 <b data-v="end">1.00</b>');
  });
  it('Pre-LN: the norm sits before F, the main path has no norm, and the own curve is the exponential one', () => {
    const out = renderToStaticMarkup(<NormBlock kind="pre" />);
    expect(count(out, /nb__ln/g)).toBe(1);
    expect(count(out, /data-hl="skip"/g)).toBe(2);
    expect(count(out, /class="nb__curve /g)).toBe(3);
    expect(count(out, /data-hl="depth"/g)).toBe(1);
    expect(out).toContain('nb__curve--pre nb__curve--own');
    expect(out).toContain('aria-label="Pre-LN：第 24 个子层之后 ‖h‖/√d 约为 9.92（示意）"');
    expect(out).toContain('<b data-v="end">9.92</b>');
  });
  it('Sandwich-LN and Peri-LN: a norm before and after F, with the same √(1 + l) curve', () => {
    for (const kind of ['sandwich', 'peri'] as const) {
      const out = renderToStaticMarkup(<NormBlock kind={kind} />);
      expect(count(out, /nb__ln/g)).toBe(2);
      expect(out).toContain('nb__curve--peri nb__curve--own');
      expect(out).toContain('<b data-v="end">5.00</b>');
    }
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/norm-placement.test.ts tests/unit/norm-block.test.tsx`
Expected：两个文件都因为找不到 `../../src/lib/norm-placement`（和 `NormBlock`）报错，`Test Files  2 failed (2)`。

- [ ] **Step 3: 实现数据和几何**

`src/lib/norm-placement.ts`：

```ts
/** norm-placement「图示」：四种 block 结构的方框位置，以及 ‖h‖/√d 随深度变化的示意曲线（不是真实模型的测量） */

export type NormKind = 'post' | 'pre' | 'sandwich' | 'peri';
/** 示意曲线的三种规则：Sandwich 和 Peri-LN 的块内结构相同，用同一条 */
export type DepthRule = 'post' | 'pre' | 'peri';

export const NORM_KINDS: readonly NormKind[] = ['post', 'pre', 'sandwich', 'peri'];
export const DEPTH_RULES: readonly DepthRule[] = ['post', 'pre', 'peri'];
export const RULE_OF: Record<NormKind, DepthRule> = { post: 'post', pre: 'pre', sandwich: 'peri', peri: 'peri' };
export const KIND_NAME: Record<NormKind, string> = { post: 'Post-LN', pre: 'Pre-LN', sandwich: 'Sandwich-LN', peri: 'Peri-LN' };

/**
 * 示意的设定：嵌入的 RMS 为 1，共 L 个子层，子层输出和残差流互不相关（方差直接相加）。
 * - post：每个子层加完残差再归一化，RMS 恒为 1（γ = 1）。
 * - peri：子层输出先过 norm，每次加上方差 BETA 的一项：v ← v + BETA，RMS = √(1 + l)。
 * - pre：子层输出不受约束；假设除了 BETA，还有一部分和当前残差流成正比：v ← (1 + RHO2)·v + BETA，指数增长。
 */
export const DEPTH = { L: 24, BETA: 1, RHO2: 0.1 } as const;

/** 第 0 到 L 个子层之后的 ‖h‖/√d（也就是残差流的 RMS） */
export function depthCurve(rule: DepthRule, L: number = DEPTH.L): number[] {
  if (!Number.isInteger(L) || L < 0) throw new Error(`depthCurve: L must be a non-negative integer, got ${L}`);
  const out: number[] = [];
  let v = 1;
  for (let l = 0; l <= L; l++) {
    out.push(rule === 'post' ? 1 : Math.sqrt(v));
    v = rule === 'pre' ? (1 + DEPTH.RHO2) * v + DEPTH.BETA : v + DEPTH.BETA;
  }
  return out;
}

/** 方框图的几何（SVG 坐标）：主路径（恒等路径）在 MAIN_X，子层分支在 BR_X；残差在 ADD_Y 相加 */
export const NB = { W: 120, H: 160, MAIN_X: 28, BR_X: 82, BOX_W: 44, BOX_H: 16, SPLIT_Y: 142, ADD_Y: 56, ADD_R: 6, OUT_Y: 14 } as const;

export interface NormBox {
  /** 方框中心的 y */
  y: number;
  label: 'LN' | 'F';
  /** true：放在主路径上（只有 Post-LN 的 norm）；false：放在子层分支上 */
  main: boolean;
}

/** 每种结构的方框，分支上的按从下到上（数据流动的方向）排列 */
export function normBoxes(kind: NormKind): NormBox[] {
  const ln = (y: number, main = false): NormBox => ({ y, label: 'LN', main });
  const f = (y: number): NormBox => ({ y, label: 'F', main: false });
  switch (kind) {
    case 'post':
      return [f(99), ln(32, true)];
    case 'pre':
      return [ln(120), f(90)];
    case 'sandwich':
    case 'peri':
      return [ln(124), f(98), ln(72)];
  }
}

/** 小图的几何：横轴 l = 0…L，纵轴 ‖h‖/√d = 0…Y_MAX，四张图同一比例尺 */
export const NC = { W: 120, H: 70, X0: 18, X1: 114, Y0: 56, Y1: 8, Y_MAX: 10 } as const;

/** 曲线的 SVG path：M x,y L x,y …（坐标保留 1 位小数） */
export function curvePath(values: number[]): string {
  if (values.length < 2) throw new Error('curvePath: need at least two points');
  const n = values.length - 1;
  return values
    .map((v, i) => {
      if (!(v >= 0 && v <= NC.Y_MAX)) throw new Error(`curvePath: value ${v} is outside [0, ${NC.Y_MAX}]`);
      const x = NC.X0 + ((NC.X1 - NC.X0) * i) / n;
      const y = NC.Y0 - ((NC.Y0 - NC.Y1) * v) / NC.Y_MAX;
      return `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');
}
```

Run: `npx vitest run tests/unit/norm-placement.test.ts`
Expected：`Tests  9 passed (9)`。

- [ ] **Step 4: 实现组件**

`src/components/viz/NormBlock.tsx`：

```tsx
import { curvePath, DEPTH, DEPTH_RULES, depthCurve, KIND_NAME, NB, NC, normBoxes, RULE_OF, type NormKind } from '../../lib/norm-placement';
import { Arrow } from './primitives/Arrow';
import { Block } from './primitives/Block';
import { Board } from './primitives/Board';

interface Props {
  kind: NormKind;
}

const WHERE: Record<NormKind, string> = {
  post: '加完残差之后归一化，norm 在主路径上',
  pre: '只归一化子层的输入，主路径直通',
  sandwich: '子层的输入和输出各一个 norm，主路径直通',
  peri: '子层的输入和输出各一个 norm，主路径直通',
};

/**
 * 一种 norm 位置：上面是一个子层的方框图（左边竖线是主路径，也就是恒等路径；右边是子层分支 F，在 ⊕ 处加回主路径），
 * 下面是 ‖h‖/√d 随子层数 l 变化的示意小图：本结构的曲线用主色，另外两种规则用灰色作对照。
 * 联动 key：ln（所有 LN 方框）、skip（主路径）、depth（本结构的曲线）。
 */
export default function NormBlock({ kind }: Props) {
  const boxes = normBoxes(kind);
  const branch = boxes.filter((b) => !b.main);
  const top = boxes.find((b) => b.main);
  const own = RULE_OF[kind];
  const ownCurve = depthCurve(own);
  const end = ownCurve[DEPTH.L].toFixed(2);
  const half = NB.BOX_H / 2;
  const { MAIN_X: mx, BR_X: bx, ADD_Y: ay, ADD_R: r } = NB;
  // 分支：从主路径分出 → 依次穿过方框 → 回到 ⊕
  const stops = [NB.SPLIT_Y, ...branch.flatMap((b) => [b.y + half, b.y - half]), ay];
  const segs: [number, number][] = [];
  for (let i = 0; i < stops.length; i += 2) segs.push([stops[i], stops[i + 1]]);
  return (
    <div className="nb" data-nb={kind}>
      <Board width={NB.W} height={NB.H} label={`${KIND_NAME[kind]}：${WHERE[kind]}`} framed={false}>
        <text className="nb__io" x={mx} y={NB.H - 2} textAnchor="middle">输入</text>
        <text className="nb__io" x={mx} y={8} textAnchor="middle">输出</text>
        <Arrow x1={mx} y1={NB.H - 12} x2={mx} y2={ay + r} hl="skip" />
        <Arrow x1={mx} y1={ay - r} x2={mx} y2={top ? top.y + half : NB.OUT_Y} hl="skip" />
        {top && <Arrow x1={mx} y1={top.y - half} x2={mx} y2={NB.OUT_Y} hl="skip" />}
        <Arrow x1={mx} y1={NB.SPLIT_Y} x2={bx} y2={NB.SPLIT_Y} head={false} />
        {segs.map(([from, to], i) => (
          <Arrow key={i} x1={bx} y1={from} x2={bx} y2={to} head={i < segs.length - 1} />
        ))}
        <Arrow x1={bx} y1={ay} x2={mx + r} y2={ay} />
        <g className="nb__add">
          <circle cx={mx} cy={ay} r={r} />
          <line x1={mx - r + 2} y1={ay} x2={mx + r - 2} y2={ay} />
          <line x1={mx} y1={ay - r + 2} x2={mx} y2={ay + r - 2} />
        </g>
        {boxes.map((b, i) => (
          <Block
            key={i}
            x={(b.main ? mx : bx) - NB.BOX_W / 2}
            y={b.y - half}
            w={NB.BOX_W}
            h={NB.BOX_H}
            tone={b.label === 'LN' ? 'accent' : 'muted'}
            hl={b.label === 'LN' ? 'ln' : undefined}
            label={b.label}
            className={b.label === 'LN' ? 'nb__ln' : 'nb__f'}
          />
        ))}
      </Board>
      <Board width={NC.W} height={NC.H} label={`${KIND_NAME[kind]}：第 ${DEPTH.L} 个子层之后 ‖h‖/√d 约为 ${end}（示意）`} framed={false}>
        <line className="nb__axis" x1={NC.X0} y1={NC.Y0} x2={NC.X1} y2={NC.Y0} />
        <line className="nb__axis" x1={NC.X0} y1={NC.Y0} x2={NC.X0} y2={NC.Y1} />
        <text className="nb__tick" x={NC.X0 - 3} y={NC.Y1 + 3} textAnchor="end">{NC.Y_MAX}</text>
        <text className="nb__tick" x={NC.X0 - 3} y={NC.Y0 - ((NC.Y0 - NC.Y1) * 1) / NC.Y_MAX + 3} textAnchor="end">1</text>
        <text className="nb__tick" x={NC.X0} y={NC.Y0 + 10} textAnchor="middle">0</text>
        <text className="nb__tick" x={NC.X1} y={NC.Y0 + 10} textAnchor="middle">{DEPTH.L}</text>
        <text className="nb__tick" x={(NC.X0 + NC.X1) / 2} y={NC.Y0 + 10} textAnchor="middle">子层 l</text>
        <text className="nb__tick" x={NC.X0 + 4} y={NC.Y1 + 3}>‖h‖/√d</text>
        {DEPTH_RULES.filter((rule) => rule !== own).map((rule) => (
          <path key={rule} className={`nb__curve nb__curve--${rule}`} d={curvePath(depthCurve(rule))} />
        ))}
        <path className={`nb__curve nb__curve--${own} nb__curve--own`} d={curvePath(ownCurve)} data-hl="depth" />
      </Board>
      <div className="nb__val mono">
        第 {DEPTH.L} 个子层后 <b data-v="end">{end}</b>
      </div>
    </div>
  );
}
```

Run: `npx vitest run tests/unit/norm-placement.test.ts tests/unit/norm-block.test.tsx`
Expected：`Tests  12 passed (12)`。

- [ ] **Step 5: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- norm-placement：四种 norm 位置的方框图和 ‖h‖ 随深度的示意小图（NormBlock，Compare 面板） ---------- */
.nb .viz-svg { max-width: 200px; margin: 6px auto 4px; }
.viz-svg .nb__io, .viz-svg .nb__tick { font-size: 9px; fill: var(--text-2); }
.nb__add circle { fill: var(--surface); stroke: var(--viz-muted); stroke-width: 1.2; }
.nb__add line { stroke: var(--text-2); stroke-width: 1.2; }
.nb__axis { stroke: var(--border); stroke-width: 1; }
.nb__curve { fill: none; stroke: var(--viz-muted); stroke-width: 1; stroke-opacity: 0.7; stroke-linejoin: round; stroke-linecap: round; }
.nb__curve--own { stroke: var(--accent); stroke-width: 2; stroke-opacity: 1; }
.nb__val { font-size: 0.75rem; text-align: center; }
.nb__val b { color: var(--accent); }
```

- [ ] **Step 6: 确认测试抓得住典型的错误**

每次只做一处改动（`src/lib/norm-placement.ts` 里，原文恰好出现一次），跑 `npx vitest run tests/unit/norm-placement.test.ts tests/unit/norm-block.test.tsx`，看完改回去（文件还没提交，不能用 `git checkout` 恢复）：

1. Pre-LN 的曲线写成和 Peri 一样的线性：把 `v = rule === 'pre' ? (1 + DEPTH.RHO2) * v + DEPTH.BETA : v + DEPTH.BETA;` 改成 `v = rule === 'pre' ? v + DEPTH.BETA : v + DEPTH.BETA;`。Expected：`4 failed | 8 passed`（depthCurve 的前三个测试和组件的 Pre-LN 测试）。
2. Sandwich 用错曲线：把 `sandwich: 'peri'` 改成 `sandwich: 'pre'`。Expected：`2 failed | 10 passed`（`maps Sandwich and Peri-LN to the same depth rule` 和组件的 Sandwich / Peri-LN 测试）。

恢复后再跑一次，`Tests  12 passed (12)`。

- [ ] **Step 7: README**

「各知识点的图」那一组，在 `GateHeatmap` 之后加一条：

原文：

```markdown
  - 主色方块（`tone="accent"` 的 `Block`）上的文字由
```

改成：

```markdown
  - `NormBlock`（norm-placement 的 Compare 面板，静态）：`<NormBlock kind="post|pre|sandwich|peri" />`，上面是一个子层的方框图（主路径、子层分支、LN 的位置），下面是残差流的 RMS 随深度变化的示意小图，数据和几何在 `src/lib/norm-placement.ts`。
  - 主色方块（`tone="accent"` 的 `Block`）上的文字由
```

- [ ] **Step 8: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  284 passed (284)`；`17 page(s) built`（组件还没有页面用到，E2E 不变，这个任务不用跑）。

- [ ] **Step 9: 提交**

```bash
git add src/lib/norm-placement.ts src/components/viz/NormBlock.tsx tests/unit/norm-placement.test.ts tests/unit/norm-block.test.tsx src/styles/viz.css README.md
git commit -m "feat: norm-placement block diagrams with a residual RMS depth chart"
```

---
### Task 3: norm-placement 知识点（四个 Compare 面板 + E2E）

**推荐模型：** cheap（内容完整，照抄）

**Files:**
- Create: `tests/e2e/norm-placement.spec.ts`
- Create: `src/content/topics/transformer/norm-placement.mdx`
- Modify: `src/data/glossary.ts`（`LN`、`FFN`）、`src/content/topics/transformer/qk-norm.mdx`（`related`）、`README.md`

**Interfaces:**
- Consumes：Task 2 的 `NormBlock`（`@/components/viz/NormBlock`）；`Compare`、`ComparePanel`（`@/components/compare/…`）、`Callout`（`@/components/content/Callout.astro`）。
- Produces：
  - 页面 `/transformer/norm-placement/`，章节 直觉 / 图示 / 推导（没有手撕），5 道题：`norm-place-pre-vs-post`（对比）、`norm-place-depth-growth`（计算）、`norm-place-sandwich-peri`（对比）、`norm-place-deepnorm`（概念）、`norm-place-coupled`（开放）；15 篇 arXiv 论文；`related: [qk-norm]`（Task 4 改成 `[rmsnorm-dyt, qk-norm]`）。
  - Compare 面板名 `Post-LN`、`Pre-LN`、`Sandwich-LN`、`Peri-LN`（也是 `data-cmp-panel` 的值）；面板之间的箭头文字 `norm 移进分支`、`子层输出也归一化`、`2025 年命名`；维度表 4 列，前三列的 `hl` 依次是 `skip`（`key: true`）、`ln`、`depth`。
  - 缩写 `LN`（topic `norm-placement`）、`FFN`（暂无 topic）。qk-norm 的 `related` 变成 `[attention-basics, gated-attention, attention-variants, norm-placement]`。

- [ ] **Step 1: 写失败的 E2E**

`tests/e2e/norm-placement.spec.ts`：

```ts
import { expect, test } from '@playwright/test';
import { expectFiguresFit, point } from './viz-helpers';

const URL = 'transformer/norm-placement/';

test('four block diagrams: where the LN sits, and how the residual RMS grows with depth', async ({ page }) => {
  await page.goto(URL);
  const fig = page.locator('figure.cmp');
  await expect(fig.locator('.cmp__name')).toHaveText(['Post-LN', 'Pre-LN', 'Sandwich-LN', 'Peri-LN']);
  await expect(fig.locator('.cmp__from')).toHaveText(['norm 移进分支', '子层输出也归一化', '2025 年命名']);
  await expect(fig.locator('thead th.cmp__key')).toHaveText('恒等路径上');
  const cases = [
    { name: 'Post-LN', ln: 1, skip: 3, own: 'post', end: '1.00' },
    { name: 'Pre-LN', ln: 1, skip: 2, own: 'pre', end: '9.92' },
    { name: 'Sandwich-LN', ln: 2, skip: 2, own: 'peri', end: '5.00' },
    { name: 'Peri-LN', ln: 2, skip: 2, own: 'peri', end: '5.00' },
  ];
  for (const c of cases) {
    const panel = fig.locator(`[data-cmp-panel="${c.name}"]`);
    await expect(panel.locator('.nb__ln[data-hl="ln"]'), c.name).toHaveCount(c.ln);
    await expect(panel.locator('.nb__f'), c.name).toHaveCount(1);
    await expect(panel.locator('.viz-arrow[data-hl="skip"]'), c.name).toHaveCount(c.skip);
    await expect(panel.locator('.nb__curve'), c.name).toHaveCount(3);
    await expect(panel.locator(`.nb__curve--own.nb__curve--${c.own}[data-hl="depth"]`), c.name).toHaveCount(1);
    await expect(panel.locator('[data-v="end"]'), c.name).toHaveText(c.end);
  }
  // 两道对比题都链回这张图
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(2);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(2);
});

test('pointing at a table column lights up the matching part of all four diagrams', async ({ page }, info) => {
  await page.goto(URL);
  const mobile = info.project.name === 'mobile';
  const table = page.locator('figure.cmp tbody');
  await point(table.locator('td[data-hl="ln"]').first(), mobile);
  await expect(page.locator('.nb__ln[data-hl-on]')).toHaveCount(6);
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveCount(4);
  await expect(page.locator('.nb .viz-arrow[data-hl-on]')).toHaveCount(0);

  await point(table.locator('td[data-hl="skip"]').first(), mobile);
  await expect(page.locator('.nb .viz-arrow[data-hl-on]')).toHaveCount(9);
  await expect(page.locator('.nb__ln[data-hl-on]')).toHaveCount(0);

  await point(table.locator('td[data-hl="depth"]').first(), mobile);
  await expect(page.locator('.nb__curve--own[data-hl-on]')).toHaveCount(4);
  await expect(page.locator('.nb__curve[data-hl-on]')).toHaveCount(4);
});

test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});
```

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/norm-placement.spec.ts`
Expected：`6 failed`（页面还不存在）。

- [ ] **Step 2: 登记 `LN` 和 `FFN`**

`src/data/glossary.ts`，在 `RMS` 那一条之后插入：

原文：

```ts
      desc: '√(mean(x²))：各分量平方的平均再开方。RMSNorm 只除以 RMS、再乘可学习的 scale，不减均值。',
    },
```

改成：

```ts
      desc: '√(mean(x²))：各分量平方的平均再开方。RMSNorm 只除以 RMS、再乘可学习的 scale，不减均值。',
    },
    {
      term: 'LN',
      full: 'Layer Normalization',
      zh: '层归一化',
      desc: '对每个 token 的特征向量减均值、除以标准差，再乘可学习的 γ、加 β。Pre-LN、Post-LN 说的是它放在残差块的什么位置。',
      topic: 'norm-placement',
    },
    {
      term: 'FFN',
      full: 'Feed-Forward Network',
      zh: '前馈网络',
      desc: 'Transformer 每层里逐 token 计算的两层 MLP：升维、过激活函数、再降维；现在多用 SwiGLU 这类门控变体。',
    },
```

`FFN` 的 topic 等 Task 7 写好 glu-ffn 再补：topic 必须指向已经存在的页面。

- [ ] **Step 3: 写页面**

`src/content/topics/transformer/norm-placement.mdx`：

````mdx
---
title: norm 的位置：Post-LN、Pre-LN、Sandwich、Peri-LN
module: transformer
order: 5
summary: norm 放在残差块的哪里，决定了梯度怎么回传、残差流的尺度怎么随深度变化：Post-LN 管住了尺度但难训，Pre-LN 好训但 ‖h‖ 随深度增长、深层被稀释，Sandwich / Peri-LN 再给子层输出加一个 norm
keyPoints:
  - Post-LN：$x_{l+1} = \mathrm{LN}(x_l + F(x_l))$，原始 Transformer 的写法。恒等路径上每层都要过一次 LN；初始化时最后一层 FFN 参数的梯度是 $O(d\sqrt{\ln d})$、与层数无关（2002.04745），一上来就用大学习率会不稳，离不开 warmup
  - Pre-LN：$x_{l+1} = x_l + F(\mathrm{LN}(x_l))$，GPT-2 以来的默认。恒等路径直通，好训；代价是主路径没人归一化，$\|h\|$ 随深度增长，深层对残差流的改变被稀释，越来越接近恒等映射（curse of depth）
  - Sandwich-LN（CogView，2021）和 Peri-LN（2502.02732）的块结构相同：$x_{l+1} = x_l + \mathrm{LN}(F(\mathrm{LN}(x_l)))$。每层加进主路径的量被固定住，方差每层只加一个常数；Gemma 2 / 3 这样放 norm，OLMo 2 只保留输出的 norm、另加 QK-norm
  - 让 Post-LN 训得深：DeepNorm 放大恒等路径（$\alpha = (2N)^{1/4}$）、缩小初始化（$\beta = (8N)^{-1/4}$），训到 1000 层；KiteNorm（2611.12729）用方差正则和残差缩放，在 1.3B 以内的 decoder-only 模型上、各自的最优学习率下超过主流基线
  - norm 的位置和训练方式耦合：一个逐层加深的蒸馏实验里 Post-LN 明显好于 Pre-LN，所有层一起训时两者几乎没有差别（2608.13156）
stats:
  - { value: "O(d√ln d)", label: "初始化时 Post-LN 最后一层 FFN 参数的梯度尺度，与层数无关（Pre-LN 还要再除以 √L）" }
  - { value: "1000 层", label: "DeepNorm 训到的深度（共 2500 个 attention 和前馈子层）" }
  - { value: "0.5B token", label: "3.2B 的 Pre-LN 模型最大的激活超过 FP16 上限时的训练量；同设置的 Peri-LN 一直没超过" }
questions:
  - id: norm-place-pre-vs-post
    type: 对比
    q: Post-LN 和 Pre-LN 有什么区别？为什么现在的大模型几乎都用 Pre-LN？Post-LN 有什么是 Pre-LN 没有的？
    a: |
      **结构。** $F_l$ 是 attention 或 FFN 子层：

      $$\text{Post-LN: } x_{l+1} = \mathrm{LN}\big(x_l + F_l(x_l)\big), \qquad \text{Pre-LN: } x_{l+1} = x_l + F_l\big(\mathrm{LN}(x_l)\big)$$

      Pre-LN 的主路径从头到尾没有 norm，所以最后一层之后还要再接一个 LN，再进输出层。

      **梯度。** 把 Pre-LN 展开，$x_L = x_l + \sum_{k=l}^{L-1} F_k(\mathrm{LN}(x_k))$，于是

      $$\frac{\partial x_L}{\partial x_l} = I + \sum_{k=l}^{L-1} \frac{\partial F_k(\mathrm{LN}(x_k))}{\partial x_l}$$

      不管中间的子层怎样，总有一个单位矩阵把梯度原样送回去。Post-LN 没有这条路：主路径上每层都要乘一次 LN 的雅可比，它的尺度是 $1/\sigma$，$\sigma$ 是 $x_l + F_l(x_l)$ 的标准差。

      Xiong et al.（2002.04745）用平均场理论算了初始化时的梯度：Post-LN 最后一层 FFN 参数的梯度是 $O(d\sqrt{\ln d})$，与层数 $L$ 无关；Pre-LN 是 $O(d\sqrt{\ln d / L})$。靠近输出的梯度大，一开始就用大学习率会不稳，所以 Post-LN 离不开 warmup；Pre-LN 去掉 warmup 也能训到相当的效果，训练时间和调参都少得多。

      **Post-LN 的长处。** 主路径每层都被归一化，残差流的尺度不随深度增长，深层子层对输出的影响不会被稀释（见本页「面试追问」一节里算 Pre-LN 残差流范数的那道题）。Mix-LN（2412.13795）的观察是：Pre-LN 深层的梯度范数偏小、作用变弱，Post-LN 则是浅层梯度消失；它把 Post-LN 用在浅层、Pre-LN 用在深层，在 70M 到 7B 的模型上都好于两者。

      **为什么还是 Pre-LN。** 大模型最怕训练中途发散，一次失败的代价远大于最终 loss 的一点差距。Pre-LN 不依赖精细的 warmup 和初始化，对学习率更宽容，这是 GPT-2 以来几乎所有 decoder-only 大模型都选它（或它的变体）的原因。

      追问：Post-LN 不稳的根源只是梯度大吗？Liu et al.（2004.08249）认为梯度不平衡不是根本原因，真正的问题是「放大效应」：每层都重度依赖残差分支时，参数的一点小更新会被逐层放大，模型输出剧烈变化；依赖太轻又限制了模型能力。他们的 Admin 初始化在训练早期压低这种依赖，后期再放开。
  - id: norm-place-depth-growth
    type: 计算
    q: Pre-LN 的残差流范数为什么随深度增长？设嵌入的 RMS 为 1，每个子层输出的 RMS 也为 1、彼此不相关，64 个子层之后残差流的 RMS 是多少？最后一个子层还能改变它多少？
    a: |
      **为什么会长。** Pre-LN 的主路径上没有任何归一化：

      $$x_L = x_0 + \sum_{l=0}^{L-1} F_l\big(\mathrm{LN}(x_l)\big)$$

      每个子层的输出都直接加进去。它们和残差流不相关时，方差逐项相加：$\mathrm{Var}(x_L) = \mathrm{Var}(x_0) + \sum_l \mathrm{Var}(F_l)$。Xiong et al. 在初始化时证明了 $(1 + l/2)\,d \le \mathbb E\|x_l\|^2 \le (1 + 3l/2)\,d$（2002.04745 的 Lemma 2），平方范数随层数线性增长。

      **代入数字。** $\mathrm{RMS}(x_{64}) = \sqrt{1 + 64 \times 1} = \sqrt{65} \approx 8.06$。第一个子层加的是 RMS 为 1 的向量，和当时的残差流一样大（100%）；最后一个子层加的仍是 RMS 为 1 的向量，残差流已经是 $\sqrt{64} = 8$，只占 $1/8 = 12.5\%$。

      **反向也被稀释。** LN 不看输入的整体尺度，$\mathrm{LN}(cx) = \mathrm{LN}(x)$，所以它的雅可比带着 $1/\sigma(x)$：

      $$\frac{\partial\,\mathrm{LN}(x)}{\partial x} = \frac{1}{\sigma(x)}\Big(I - \frac1d\mathbf 1\mathbf 1^\top - \frac1d\hat x\hat x^\top\Big) \quad (\gamma = 1)$$

      每个子层对 $x_l$ 的雅可比是 $I + J_{F_l} J_{\mathrm{LN}}(x_l)$，第二项随 $\sigma(x_l)$ 缩小：第 64 个子层的这一项只有第 1 个的约 1/8。越深越接近单位矩阵，这就是 curse of depth（2502.05795）：作者在 Llama、Mistral、DeepSeek、Qwen 上都看到近一半的层没有起到应有的作用。删层实验是旁证：2403.17887 在一些开源模型上删掉多达一半的层、再做少量微调修复，问答基准几乎不掉。

      **训练之后通常更糟。** 上面是子层输出尺度固定的情形。训练中子层的输出不受约束，要想继续改变 $\mathrm{LN}(x)$ 的方向，输出就得跟着 $\|x_l\|$ 变大，增长会超过线性：2502.05795 的分析认为 Pre-LN 的输出方差随深度指数增长；Peri-LN 的论文（2502.02732）也看到 Pre-LN 的方差在训练早期突然飙升，偏离初始化时的线性趋势。

      **缓解。** LayerNorm Scaling（2502.05795）把第 $l$ 层 LN 的输出乘 $1/\sqrt l$；Peri-LN 给子层输出再加一个 norm；或者换回改进过的 Post-LN（DeepNorm、KiteNorm）。
  - id: norm-place-sandwich-peri
    type: 对比
    q: Sandwich-LN 和 Peri-LN 有什么区别？给子层输出再加一个 norm 为什么能稳住训练？OLMo 2 的做法和它们一样吗？
    a: |
      **块结构没有区别。** 两者都给子层的输入和输出各加一个 norm：

      $$x_{l+1} = x_l + \mathrm{Norm}\big(F_l(\mathrm{Norm}(x_l))\big)$$

      - Sandwich-LN 出自 CogView（2105.13290，40 亿参数的文生图 Transformer）。他们发现 Pre-LN 的主路径会溢出：LN 输出里少数特别大的维度经过残差分支被放大、加回主路径，到下一层又被放大，越往深越大。在每个残差分支的末尾再加一个 LayerNorm，就限制住了每层送回主路径的尺度。
      - Peri-LN（2502.02732）是 2025 年对同一放置方式的命名和分析，面向 LLM。论文指出 Gemma 2、Gemma 3、OLMo 2 都已经在用子层输出的 norm，只是没有解释为什么；Peri-LN 的定义还可选地对嵌入层的输出也做一次 norm。

      **为什么稳。** 输出的 norm 把每层加进主路径的那一项固定在 $\gamma$ 决定的尺度上。设 $\mathrm{Norm}(F_l(\cdot))$ 的方差近似为常数 $\beta_0$：

      $$\mathrm{Var}(x_{l+1}) \approx \mathrm{Var}(x_l) + \beta_0$$

      方差只线性增长，子层内部出现再大的激活，也先被 norm 压回来。Peri-LN 论文在 400M、1.5B、3.2B 模型（不含嵌入参数，各训 30B token，每种设置 5 个随机种子）上看到：
      - 初始化时 Pre-LN 和 Peri-LN 的方差都大致线性增长，一开始训练就分开了；
      - Pre-LN 在训练早期常出现梯度尖峰、loss 突刺，偶尔发散，Peri-LN 稳定得多；
      - 3.2B 的 Pre-LN 模型训到 0.5B token 时，最大的那些激活就超过了 FP16 的上限 65504，Peri-LN 一直在上限以下。

      **OLMo 2 不一样。** OLMo 2 只在子层输出上做 norm（论文叫 reordered norm）：$x_{l+1} = x_l + \mathrm{RMSNorm}(F_l(x_l))$，子层的输入不归一化，attention 里另对 $q$、$k$ 做 QK-norm。Gemma 2 则是子层的输入和输出都做 RMSNorm，和 Peri-LN 一致。Peri-LN 论文把 OLMo 2 的做法当作一个变体来比较：QK-norm 相当于把输入的 norm 挪进了 attention 里面。

      追问：主路径仍然没有归一化，Peri-LN 的 $\|h\|$ 还会长吗？会，按 $\sqrt l$ 增长（方差线性）。而且 Peri-LN 论文指出，Pre-LN 和 Peri-LN 的主路径都不归一化，前面层里出现的大值会一直带到后面层。
  - id: norm-place-deepnorm
    type: 概念
    q: Post-LN 怎么才能训得很深？DeepNorm 做了什么？近两年还有哪些让 Post-LN 复兴的工作？
    a: |
      **Warmup 只是权宜之计。** 它让优化器在梯度最大的那段时间里步子小一点（2002.04745），但深到几十层以上，Post-LN 仍然难训。

      **DeepNorm（2203.00555）。**

      $$x_{l+1} = \mathrm{LN}\big(\alpha\,x_l + G_l(x_l)\big)$$

      - 放大恒等路径：$\alpha > 1$，进 LN 之前主路径的占比更大；
      - 缩小初始化：FFN、$V$ 投影和输出投影的权重初始化时乘 $\beta < 1$，$q$、$k$ 的投影不变；
      - 只有编码器或只有解码器的 $N$ 层模型取 $\alpha = (2N)^{1/4}$、$\beta = (8N)^{-1/4}$。$N = 1000$ 时 $\alpha \approx 6.69$、$\beta \approx 0.106$。

      作者的理论是：这样能把每一步更新对模型输出的改变量限制在与深度无关的常数以内。他们训到了 1000 层（2500 个 attention 和前馈子层）；在 7482 个翻译方向的多语言基准上，200 层、3.2B 参数的模型明显好于 48 层、12B 参数的此前最好模型。

      **2026 年的两条路线。**
      - KiteNorm（2611.12729）：动机是 LayerNorm 雅可比的一个上界，说明 hidden state 的方差增长会导致梯度消失，并且和秩塌缩有关。方法有三部分：残差缩放、hidden state 的方差正则、给恒等支路和残差支路各一个可学习标量的双重归一化。作者指出，在他们研究的 decoder-only 设置里，已有的 Post-LN 方法都赢不了强的 Pre-LN 基线；KiteNorm 在 1.3B 以内的模型上、各方法都取自己的最优学习率时超过了主流基线，深度、宽度、batch 和训练预算方向上的 scaling law 都对它有利。
      - SiameseNorm（2602.08064）：认为单条残差流没法同时兼顾 Pre-LN 稳定的恒等梯度和 Post-LN 对主路径的归一化，于是用两条流，一条像 Pre-LN、一条像 Post-LN，共享同一组残差块，每个块同时收到两条路径的梯度。在 400M、1.3B 稠密模型、15B 的 MoE、ViT 和 DiT 上都有提升，额外开销可以忽略，训练配方沿用 Pre-LN 的。

      追问：这些证据的规模都不大，KiteNorm 在 1.3B 以内，SiameseNorm 的稠密模型最大 1.3B、另有一个 15B 的 MoE。更大规模上是否成立，还没有定论。
  - id: norm-place-coupled
    type: 开放
    q: 如果让你给一个新的 LLM 选 norm 的位置，你会怎么选？有没有 Pre-LN 反而不如 Post-LN 的情形？
    a: |
      **默认选择。** Pre-LN（RMSNorm）加 QK-norm 是最稳妥的起点：好训、对学习率宽容，配方和 kernel 都现成。如果更在意稳定性、或者担心激活值超出 FP16 的范围，再给子层输出加 norm：Peri-LN（Gemma 2 / 3 的做法），或者 OLMo 2 的「输出 norm + QK-norm」。

      **Pre-LN 不如 Post-LN 的例子。** 2608.13156 在一个蒸馏设定里（Qwen3-8B 当 teacher，9 层的 student）比较了两种训练方式：
      - 所有层一起训：Pre-LN 和 Post-LN 几乎没有差别，验证集交叉熵只差 0.0004；
      - 课程式逐层加深（先训浅的，再一个个追加新的 block）：Post-LN 好 0.0328，差距大了一个数量级；一个按 student 活跃层的 token 数对齐的 Post-LN 联合训练对照仍然不如它，所以差距不只来自计算量；
      - 诊断：新追加的 block 接收的是已训练前缀在边界上的表示。Post-LN 的残差尺度稳定，Pre-LN 出现了结构性 token 的尺度漂移；加深之前 Pre-LN 的最后一个 block 几乎是恒等映射。

      作者的结论是：至少在这个蒸馏设定里，norm 的位置和训练课程是耦合的设计选择。

      **怎么权衡。**
      - 浅层和深层的问题不同：Pre-LN 深层被稀释，Post-LN 浅层梯度小，所以有 Mix-LN 这种混合放置；
      - 训练方式会改变结论：逐层加深、蒸馏、从已有模型扩展时，要重新比较；
      - 看证据的规模：KiteNorm、SiameseNorm 的稠密模型都在 1.3B 以内，2608.13156 的 student 只有 9 层；
      - 决定性的是能不能稳定训完：公开的前沿模型配置里，主流仍是 Pre-LN 及其变体（含 Peri-LN 和 OLMo 2 的输出 norm）。
related: [qk-norm]
papers:
  - { title: "Layer Normalization", arxiv: "1607.06450", year: 2016 }
  - { title: "Attention Is All You Need", arxiv: "1706.03762", year: 2017 }
  - { title: "On Layer Normalization in the Transformer Architecture", arxiv: "2002.04745", year: 2020 }
  - { title: "Understanding the Difficulty of Training Transformers", arxiv: "2004.08249", year: 2020 }
  - { title: "CogView: Mastering Text-to-Image Generation via Transformers", arxiv: "2105.13290", year: 2021 }
  - { title: "DeepNet: Scaling Transformers to 1,000 Layers", arxiv: "2203.00555", year: 2022 }
  - { title: "The Unreasonable Ineffectiveness of the Deeper Layers", arxiv: "2403.17887", year: 2024 }
  - { title: "Gemma 2: Improving Open Language Models at a Practical Size", arxiv: "2408.00118", year: 2024 }
  - { title: "Mix-LN: Unleashing the Power of Deeper Layers by Combining Pre-LN and Post-LN", arxiv: "2412.13795", year: 2024 }
  - { title: "2 OLMo 2 Furious", arxiv: "2501.00656", year: 2025 }
  - { title: "Peri-LN: Revisiting Normalization Layer in the Transformer Architecture", arxiv: "2502.02732", year: 2025 }
  - { title: "The Curse of Depth in Large Language Models", arxiv: "2502.05795", year: 2025 }
  - { title: "SiameseNorm: Breaking the Barrier to Reconciling Pre/Post-Norm", arxiv: "2602.08064", year: 2026 }
  - { title: "Rethinking Normalization Placement for LLMs: Post-Norm under Curriculum Depth Growing", arxiv: "2608.13156", year: 2026 }
  - { title: "KiteNorm: Variance Regularisation for Stable and Scalable Post-LN Transformers", arxiv: "2611.12729", year: 2026 }
reviewed: false
updated: 2026-12-15
---
import Callout from '@/components/content/Callout.astro';
import Compare from '@/components/compare/Compare.astro';
import ComparePanel from '@/components/compare/ComparePanel.astro';
import NormBlock from '@/components/viz/NormBlock';

## 直觉

Transformer 的每个子层（attention 或 FFN）都写成「主路径 + 分支」：$x_{l+1} = x_l + F_l(x_l)$。LayerNorm 可以放在三个地方：分支的入口、分支的出口、加完残差之后的主路径上。放在哪里，决定了两件事：

- **梯度能不能原样回传。** 主路径上没有 norm 时，$\partial x_{l+1}/\partial x_l$ 里总有一个单位矩阵，梯度可以沿恒等路径直达任何一层。
- **残差流的尺度由谁管。** norm 在主路径上，每层的输出都被拉回固定尺度；norm 只在分支里，主路径就没人管了，每层加进去的东西会一直累积。

Post-LN 管住了尺度，丢了恒等路径；Pre-LN 保住了恒等路径，尺度随深度增长，越深的层对残差流的改变越小。Sandwich-LN 和 Peri-LN 仍然不碰主路径，但在分支出口再加一个 norm，限制每层加进去的量。

<mark>norm 在主路径上：尺度稳定，梯度难传；norm 只在分支里：梯度好传，尺度要另想办法管。</mark>

## 图示

<Compare
  label="四种 norm 位置：一个子层的结构，以及残差流的 RMS 随深度怎么变"
  legend={[
    { tone: 'accent', label: 'LN' },
    { tone: 'muted', label: '子层 F（attention 或 FFN）' },
  ]}
  legendNote="下方小图：主色是本结构的 ‖h‖/√d，灰色是另外两种规则；四张图同一比例尺，曲线是示意"
  corner="结构"
  columns={[
    { label: '恒等路径上', key: true, hl: 'skip' },
    { label: 'norm 的位置', hl: 'ln' },
    { label: '‖h‖ 随深度（示意）', hl: 'depth' },
    { label: '代表' },
  ]}
  rows={[
    { name: 'Post-LN', cells: ['每层过一次 LN', '加完残差之后', '恒为 1', '原始 Transformer'] },
    { name: 'Pre-LN', cells: ['直通', '子层之前', '训练后可能指数增长', 'GPT-2、Llama'] },
    { name: 'Sandwich-LN', cells: ['直通', '子层前、后各一个', '$\\sqrt{1 + l}$', 'CogView'] },
    { name: 'Peri-LN', cells: ['直通', '同 Sandwich，嵌入后可再加一个', '$\\sqrt{1 + l}$', 'Gemma 2 / 3'] },
  ]}
>
  <ComparePanel name="Post-LN" note="加完残差再归一化">
    <NormBlock kind="post" />
  </ComparePanel>
  <ComparePanel name="Pre-LN" note="只归一化子层的输入" from="norm 移进分支">
    <NormBlock kind="pre" />
  </ComparePanel>
  <ComparePanel name="Sandwich-LN" note="子层的输入、输出各一个 norm" from="子层输出也归一化">
    <NormBlock kind="sandwich" />
  </ComparePanel>
  <ComparePanel name="Peri-LN" note="块内同 Sandwich；嵌入后可再加一个" from="2025 年命名">
    <NormBlock kind="peri" />
  </ComparePanel>
  <Fragment slot="caption">

每张图上面是一个子层：左边的竖线是主路径（恒等路径），右边是子层分支 $F$，在 ⊕ 处加回主路径；主色方块是 LN。下面的小图是残差流的 RMS（$\|h\|/\sqrt d$）随子层数 $l$ 的变化，主色是本结构，灰色是另外两种规则作对照。曲线按三条简化规则计算，是示意，不是测量：嵌入的 RMS 为 1，子层输出和残差流不相关；Post-LN 每次加完都归一化回 1；Sandwich / Peri-LN 的子层输出被 norm 固定，方差每层加 1，RMS 为 $\sqrt{1 + l}$；Pre-LN 的子层输出不受约束，假设它的方差除了 1 还有一部分和残差流成正比（$\rho^2 = 0.1$），递推为 $v_{l+1} = 1.1\,v_l + 1$，指数增长。初始化时的 Pre-LN 更接近 $\sqrt{1 + l}$ 那条灰线，指数增长是训练之后的情形（见本页「推导」一节）。电脑上把鼠标移到表格的前三列（手机上点一下），四张图里对应的部分会一起高亮。

  </Fragment>
</Compare>

## 推导

**三种写法。** 记子层为 $F_l$：

$$
\begin{aligned}
\text{Post-LN:}&\quad x_{l+1} = \mathrm{LN}\big(x_l + F_l(x_l)\big)\\
\text{Pre-LN:}&\quad x_{l+1} = x_l + F_l\big(\mathrm{LN}(x_l)\big)\\
\text{Sandwich / Peri-LN:}&\quad x_{l+1} = x_l + \mathrm{LN}\big(F_l(\mathrm{LN}(x_l))\big)
\end{aligned}
$$

Pre-LN 和 Peri-LN 在最后一层之后还要再接一个 LN；Peri-LN 还可以选择对嵌入层的输出也做一次。

**LN 的雅可比。** 取 $\gamma = 1$、忽略 $\varepsilon$，$\mathrm{LN}(x) = \hat x = (x - \mu)/\sigma$：

$$
\frac{\partial \hat x}{\partial x} = \frac{1}{\sigma}\Big(I - \frac1d\mathbf 1\mathbf 1^\top - \frac1d\hat x\hat x^\top\Big)
$$

括号里是一个投影，去掉了全 1 方向和 $\hat x$ 方向。关键是前面的 $1/\sigma$：输入整体乘上 $c$，输出不变，雅可比乘上 $1/c$。

**Pre-LN：尺度为什么长，长了有什么后果。** 子层输出和残差流不相关时，方差逐层相加：

$$
\mathrm{Var}(x_{l+1}) = \mathrm{Var}(x_l) + \mathrm{Var}\big(F_l(\mathrm{LN}(x_l))\big)
$$

初始化时每一项大致是常数，方差线性增长（2002.04745 的 Lemma 2）。第 $l$ 个子层对 $x_l$ 的雅可比是 $I + J_{F_l} J_{\mathrm{LN}}(x_l)$，第二项带着 $1/\sigma(x_l) \propto 1/\sqrt l$：越深越接近单位矩阵，深层还在计算，却几乎改变不了残差流。

训练中，子层要维持对 $\mathrm{LN}(x_{l+1})$ 的影响，输出就得跟着 $\|x_l\|$ 变大。设子层输出的方差是 $\beta + \rho^2\,\mathrm{Var}(x_l)$：

$$
\mathrm{Var}(x_{l+1}) = (1 + \rho^2)\,\mathrm{Var}(x_l) + \beta
$$

增长变成指数的。本页「图示」一节里 Pre-LN 的曲线就是 $\beta = 1$、$\rho^2 = 0.1$ 时的这个递推，24 个子层之后 RMS 约为 9.92，同样条件下 $\sqrt{1 + l}$ 是 5。

**Peri-LN：把每一项固定住。** 子层输出先过 norm，加进主路径的那一项方差约为常数 $\beta_0$（由输出 norm 的 $\gamma$ 决定），不管子层内部出现多大的激活：

$$
\mathrm{Var}(x_{l+1}) \approx \mathrm{Var}(x_l) + \beta_0
$$

这是 Peri-LN 论文的式 (4)。主路径仍然不归一化，所以 $\|h\|$ 还是按 $\sqrt l$ 增长，但不会指数式地失控。

**Post-LN：尺度固定，恒等路径没了。** 每层的输出都是 LN 的结果，$\gamma = 1$ 时 $\|x_l\| = \sqrt d$。代价在反向：记 $z_k = x_k + F_k(x_k)$，

$$
\frac{\partial x_L}{\partial x_l} = \prod_{k = l}^{L-1} J_{\mathrm{LN}}(z_k)\,\big(I + J_{F_k}\big)
$$

（从后往前相乘）每一项都夹着一个 LN 的雅可比，没有一项是单纯的单位矩阵。初始化时 Post-LN 最后一层 FFN 参数的梯度是 $O(d\sqrt{\ln d})$，与层数无关，Pre-LN 是 $O(d\sqrt{\ln d / L})$（2002.04745）。所以 Post-LN 需要 warmup，深了还要 DeepNorm 这类专门的缩放和初始化。

<Callout type="warn">
本页「图示」一节的曲线只是三条简化规则的示意：真实模型里子层输出和残差流相关，各层的输出尺度也不一样。能下结论的是趋势：Post-LN 恒定，Sandwich / Peri-LN 的方差线性累积，Pre-LN 在训练中可能指数增长。
</Callout>
````

- [ ] **Step 4: 把 norm-placement 加进 qk-norm 的 `related`**

`src/content/topics/transformer/qk-norm.mdx`：

原文：

```mdx
related: [attention-basics, gated-attention, attention-variants]
```

改成：

```mdx
related: [attention-basics, gated-attention, attention-variants, norm-placement]
```

- [ ] **Step 5: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/norm-placement.spec.ts`
Expected：`18 page(s) built`；`6 passed`。

- [ ] **Step 6: README**

「联动高亮」那一条的末尾：

原文：

```markdown
；gated-attention 的 `gate`（门值）、`sink`（首 token 那一列）。高亮是全页的
```

改成：

```markdown
；gated-attention 的 `gate`（门值）、`sink`（首 token 那一列）；norm-placement 的 `ln`（LN 方块）、`skip`（主路径上的箭头）、`depth`（本结构的 ‖h‖ 曲线）。高亮是全页的
```

- [ ] **Step 7: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  284 passed (284)`；pytest `68 passed`；`18 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`227 passed`、`11 skipped`（samples 多了 `transformer/norm-placement: …` 两个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 8: 人工看一遍**

`npm run preview`，打开 `http://localhost:4399/transformer/norm-placement/`：
- 1280 宽：四个面板排成一行，箭头上的三段文字各占一行（`2025 年命名` 不换行）；每个面板里方框图的箭头头部不压在方框上，⊕ 在主路径上；维度表 4 列都在框内。
- 390 宽：面板排成 2×2；维度表放不下时在自己的框里横向滚动（`.cmp__table-wrap`），页面本身不横向滚动；小图的刻度文字清楚。
- 亮色和暗色：LN 方块是主色、子层方块是灰色；主色曲线和两条灰线分得清；`1.00`、`9.92`、`5.00` 是主色文字。
- 鼠标移到表格的「恒等路径上」「norm 的位置」「‖h‖ 随深度（示意）」三列（手机上点一下），四个面板里对应的箭头、LN 方块、主色曲线一起高亮。
- 两道对比题下方都有「↑ 回看图示对比」；`LN` 第一次出现时有虚下划线，弹框里没有指向本页的链接；`FFN` 的弹框也没有链接（Task 7 才补）。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 9: 提交**

```bash
git add tests/e2e/norm-placement.spec.ts src/content/topics/transformer/norm-placement.mdx src/data/glossary.ts src/content/topics/transformer/qk-norm.mdx README.md
git commit -m "feat: norm-placement topic with four Compare panels, glossary LN and FFN, and E2E"
```

---
### Task 4: rmsnorm-dyt 的图（`NormDytExplorer`）

**推荐模型：** cheap（代码完整，照抄；只需看懂测试为什么这样断言）

**Files:**
- Create: `src/lib/norm-dyt-demo.ts`、`src/components/viz/NormDytExplorer.tsx`
- Create: `tests/unit/norm-dyt-demo.test.ts`、`tests/unit/norm-dyt-figure.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加）、`README.md`

**Interfaces:**
- Consumes：`Explorable`（`src/components/viz/Explorable.tsx`）：`params` 每项是 `{ key, label, min, max, step?, initial, format? }`，`children` 是 `(values) => ReactNode`；渲染成 `figure.viz-explorable`，每个参数一个 `input[type=range]`，无障碍名称是 `label`，`aria-valuetext` 是 `format` 的结果。图元 `Board`。写法照 `QkNormExplorer`：具名导出画图的组件，默认导出套上 Explorable 的外壳。
- Produces（图要表达什么见 Design decision 11）：
  - `src/lib/norm-dyt-demo.ts`：`ND_BASE`（8 个数，下标 5 放离群值）、`ND_OUT = 5`、`ND_PROBE = 2`（读数里的 0.9）；`ndInput(outlier)`、`ndStats(x) → { mean, sigma, rms }`（有偏方差）、`layerNorm(x)`、`rmsNorm(x)`、`dyt(x, alpha)`、`ndDemo(outlier, alpha) → { x, stats, ln, rms, dyt }`；`ndFmt(v)`（两位小数，负号用 −）；几何 `ND`、`ND_ROWS`、`ND_H`、`ND_AXIS`、`ndBase(r)`、`ndY(v, r)`、`ndBar(v, r) → { y, h, clipped }`（高于 3 截断，低于 −1.6 抛错）。
  - `NormDytExplorer`（`src/components/viz/NormDytExplorer.tsx` 的默认导出）：两个滑块，「离群值」（1–8，初始 6）和「DyT 的 α」（滑块 1–20，显示为除以 10 的值，初始 1.0）。具名导出 `NormDytBars({ outlier, alpha })`：`div.ndx[data-out][data-alpha]` 里一个 `<Board>`，四排 `g.ndx__row--x|ln|rms|dyt`，每排 8 个 `rect.ndx__bar`（离群值那根另有 `ndx__bar--out`）；LayerNorm、RMSNorm、DyT 三排的柱子分别带 `data-hl="mean"`、`"rms"`、`"tanh"`；输入那一排有 `g.ndx__stat--mean[data-hl="mean"]`、`g.ndx__stat--rms[data-hl="rms"]` 两条虚线，离群值超过 3 时柱子上方有 `text.ndx__clip`。下面是读数 `div.ndx__read`：`p[data-ndx="ln|rms|dyt"]`，里面是 `<b data-v="mean|sigma|rms|alpha|probe|out">`。

- [ ] **Step 1: 写失败的单元测试**

`tests/unit/norm-dyt-demo.test.ts`：

```ts
import { describe, expect, it } from 'vitest';
import { ND, ND_BASE, ND_OUT, ndBar, ndDemo, ndFmt, ndInput, ndStats } from '../../src/lib/norm-dyt-demo';

const OUTLIERS = [1, 2, 3, 4, 5, 6, 7, 8];
const mean = (v: number[]) => v.reduce((s, x) => s + x, 0) / v.length;
const others = (v: number[]) => v.filter((_, j) => j !== ND_OUT);

describe('ndStats', () => {
  it('uses the biased variance, and RMS ≥ σ because the outlier pulls the mean up', () => {
    const s = ndStats(ndInput(6));
    expect(s.mean).toBeCloseTo(0.8, 10);
    expect(s.sigma).toBeCloseTo(2.0335, 4);
    expect(s.rms).toBeCloseTo(2.1852, 4);
    expect(s.rms ** 2).toBeCloseTo(s.sigma ** 2 + s.mean ** 2, 10);
  });
});

describe('ndDemo', () => {
  it('LayerNorm outputs have mean 0 and variance 1; RMSNorm outputs have mean square 1', () => {
    for (const o of OUTLIERS) {
      const d = ndDemo(o, 1);
      expect(mean(d.ln)).toBeCloseTo(0, 10);
      expect(mean(d.ln.map((v) => v * v))).toBeCloseTo(1, 10);
      expect(mean(d.rms.map((v) => v * v))).toBeCloseTo(1, 10);
    }
  });
  it('the bigger the outlier, the smaller the factor LayerNorm and RMSNorm multiply every entry by', () => {
    const gains = OUTLIERS.map((o) => ndStats(ndInput(o)));
    for (let i = 1; i < gains.length; i++) {
      expect(gains[i].sigma).toBeGreaterThan(gains[i - 1].sigma);
      expect(gains[i].rms).toBeGreaterThan(gains[i - 1].rms);
    }
    expect(ndDemo(1, 1).rms[2]).toBeCloseTo(0.9 / 0.6325, 3);
    expect(ndDemo(8, 1).rms[2]).toBeCloseTo(0.9 / 2.8766, 3);
  });
  it('DyT works entry by entry: the other 7 outputs do not depend on the outlier', () => {
    for (const a of [0.1, 0.5, 1, 2]) {
      const ref = others(ndDemo(1, a).dyt);
      for (const o of OUTLIERS) expect(others(ndDemo(o, a).dyt)).toEqual(ref);
      expect(ref).toEqual(others(ND_BASE.map((v) => Math.tanh(a * v))));
    }
  });
  it('DyT squashes only the outlier: small entries stay close to αx, the outlier ends up near 1', () => {
    const d = ndDemo(6, 0.5);
    // |αx| ≤ 0.45 时 tanh(αx) 和 αx 差不到 7%
    for (const j of [0, 1, 2, 3, 4, 6, 7]) {
      expect(d.dyt[j] / (0.5 * d.x[j])).toBeGreaterThan(0.93);
      expect(d.dyt[j] / (0.5 * d.x[j])).toBeLessThanOrEqual(1);
    }
    expect(d.dyt[ND_OUT]).toBeCloseTo(0.995, 3);
  });
});

describe('ndBar', () => {
  it('clips values above the top of the scale and keeps everything else to scale', () => {
    expect(ndBar(6, 0)).toEqual({ y: ND.TOP, h: ND.UP * ND.U, clipped: true });
    expect(ndBar(1, 1)).toEqual({ y: ND.TOP + ND.UP * ND.U + ND.ROW - ND.U, h: ND.U, clipped: false });
    expect(ndBar(-0.5, 0)).toEqual({ y: ND.TOP + ND.UP * ND.U, h: 6, clipped: false });
  });
  it('every value the sliders can reach fits the scale', () => {
    for (const o of OUTLIERS)
      for (let a = 1; a <= 20; a++) {
        const d = ndDemo(o, a / 10);
        for (const [r, row] of [d.x, d.ln, d.rms, d.dyt].entries()) {
          for (const v of row) expect(() => ndBar(v, r)).not.toThrow();
          if (r > 0) expect(Math.max(...row)).toBeLessThanOrEqual(ND.UP);
        }
      }
    expect(() => ndBar(-2, 1)).toThrow(/below/);
  });
});

describe('ndFmt', () => {
  it('prints two decimals with a real minus sign, and no minus on zero', () => {
    expect(ndFmt(2.5572)).toBe('2.56');
    expect(ndFmt(-0.0561)).toBe('−0.06');
    expect(ndFmt(-0.001)).toBe('0.00');
  });
});
```

`tests/unit/norm-dyt-figure.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import NormDytExplorer, { NormDytBars } from '../../src/components/viz/NormDytExplorer';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('NormDytBars', () => {
  it('draws 4 rows of 8 bars, linked to the mean, rms and tanh lines of the code', () => {
    const out = renderToStaticMarkup(<NormDytBars outlier={6} alpha={1} />);
    expect(out).toContain('aria-label="离群值为 6、α = 1.0 时，同一个 8 维向量经过 LayerNorm、RMSNorm 和 DyT 的输出"');
    expect(count(out, /class="ndx__bar( ndx__bar--out)?"/g)).toBe(32);
    expect(count(out, /class="ndx__bar ndx__bar--out"/g)).toBe(4);
    // μ 线 + LayerNorm 的 8 根柱子；RMS 线 + RMSNorm 的 8 根；DyT 的 8 根
    expect(count(out, /data-hl="mean"/g)).toBe(9);
    expect(count(out, /data-hl="rms"/g)).toBe(9);
    expect(count(out, /data-hl="tanh"/g)).toBe(8);
    expect(out).toContain('<g class="ndx__stat ndx__stat--mean" data-hl="mean">');
    expect(out).toContain('<g class="ndx__row ndx__row--x">');
  });
  it('writes the clipped outlier above its input bar only when it is off the scale', () => {
    expect(renderToStaticMarkup(<NormDytBars outlier={6} alpha={1} />)).toContain('class="ndx__clip"');
    expect(renderToStaticMarkup(<NormDytBars outlier={3} alpha={1} />)).not.toContain('class="ndx__clip"');
  });
  it('reports the statistics, what 0.9 becomes and what the outlier becomes', () => {
    const out = renderToStaticMarkup(<NormDytBars outlier={6} alpha={1} />);
    expect(out).toContain('LayerNorm：μ = <b data-v="mean">0.80</b> · σ = <b data-v="sigma">2.03</b> · 0.9 → <b data-v="probe">0.05</b> · 离群值 → <b data-v="out">2.56</b>');
    expect(out).toContain('RMSNorm：RMS = <b data-v="rms">2.19</b> · 0.9 → <b data-v="probe">0.41</b> · 离群值 → <b data-v="out">2.75</b>');
    expect(out).toContain('DyT：α = <b data-v="alpha">1.0</b> · 0.9 → <b data-v="probe">0.72</b> · 离群值 → <b data-v="out">1.00</b>');
  });
});

describe('NormDytExplorer', () => {
  it('starts with outlier 6 and α = 1.0', () => {
    const out = renderToStaticMarkup(<NormDytExplorer />);
    expect(out).toContain('<div class="ndx" data-out="6" data-alpha="1.0">');
    expect(out).toContain('aria-valuetext="6"');
    expect(out).toContain('aria-valuetext="1.0"');
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/norm-dyt-demo.test.ts tests/unit/norm-dyt-figure.test.tsx`
Expected：两个文件都因为找不到 `../../src/lib/norm-dyt-demo`（和 `NormDytExplorer`）报错，`Test Files  2 failed (2)`。

- [ ] **Step 3: 实现数据和几何**

`src/lib/norm-dyt-demo.ts`：

```ts
/**
 * rmsnorm-dyt「图示」：一个 token 的 8 维特征，第 6 个数（下标 5）是离群值，分别过 LayerNorm、RMSNorm 和 DyT。
 * 都取 γ = 1、β = 0，不带 ε（ε 只防止除以 0，不改变这里要看的东西）。
 */

/** 下标 ND_OUT 的位置放离群值，其余 7 个数固定 */
export const ND_BASE: readonly number[] = [0.6, -0.4, 0.9, -0.7, 0.3, 1, -0.5, 0.2];
export const ND_OUT = 5;
/** 读数里拿来对比的那个「小的数」：下标 2，值 0.9 */
export const ND_PROBE = 2;

export function ndInput(outlier: number): number[] {
  return ND_BASE.map((v, i) => (i === ND_OUT ? outlier : v));
}

export interface NdStats {
  mean: number;
  /** 标准差（有偏，除以 d） */
  sigma: number;
  /** 均方根 √mean(x²) */
  rms: number;
}

export function ndStats(x: number[]): NdStats {
  const d = x.length;
  const mean = x.reduce((s, v) => s + v, 0) / d;
  const ms = x.reduce((s, v) => s + v * v, 0) / d;
  return { mean, sigma: Math.sqrt(ms - mean * mean), rms: Math.sqrt(ms) };
}

export function layerNorm(x: number[]): number[] {
  const { mean, sigma } = ndStats(x);
  return x.map((v) => (v - mean) / sigma);
}

export function rmsNorm(x: number[]): number[] {
  const { rms } = ndStats(x);
  return x.map((v) => v / rms);
}

export const dyt = (x: number[], alpha: number): number[] => x.map((v) => Math.tanh(alpha * v));

export interface NdDemo {
  x: number[];
  stats: NdStats;
  ln: number[];
  rms: number[];
  dyt: number[];
}

export function ndDemo(outlier: number, alpha: number): NdDemo {
  const x = ndInput(outlier);
  return { x, stats: ndStats(x), ln: layerNorm(x), rms: rmsNorm(x), dyt: dyt(x, alpha) };
}

/** 两位小数，负号用 −；四舍五入成 0 的不带负号 */
export function ndFmt(v: number): string {
  const s = v.toFixed(2);
  return Number(s) === 0 ? '0.00' : s.replace('-', '−');
}

/**
 * 图的几何（SVG 坐标）：四排柱子（输入、LayerNorm、RMSNorm、DyT）共用一个纵轴比例尺，1.0 = U 像素，
 * 每排的范围是 [−DOWN, UP]；右边留出 μ、RMS 标签的位置。
 */
export const ND = { W: 262, X0: 66, STEP: 22, BAR: 14, U: 12, UP: 3, DOWN: 1.6, ROW: 64, TOP: 14 } as const;
export const ND_ROWS = 4;
export const ND_H = Math.ceil(ND.TOP + ND.UP * ND.U + (ND_ROWS - 1) * ND.ROW + ND.DOWN * ND.U + 6);
/** 每排零线的左右端点，和右边标签的 x */
export const ND_AXIS = { x1: ND.X0 - 4, x2: ND.X0 + 7 * ND.STEP + ND.BAR + 4, label: ND.X0 + 7 * ND.STEP + ND.BAR + 7 } as const;

/** 第 r 排（0 是输入）的零线 y */
export const ndBase = (r: number): number => ND.TOP + ND.UP * ND.U + r * ND.ROW;

/** 值 v 在第 r 排的 y */
export const ndY = (v: number, r: number): number => Number((ndBase(r) - v * ND.U).toFixed(2));

/** 一根柱子：高于 UP 的截断到 UP（clipped）；低于 −DOWN 说明图的范围设错了，直接报错 */
export function ndBar(v: number, r: number): { y: number; h: number; clipped: boolean } {
  if (v < -ND.DOWN) throw new Error(`ndBar: value ${v} is below −${ND.DOWN}`);
  const clipped = v > ND.UP;
  const h = Number((Math.abs(Math.min(v, ND.UP)) * ND.U).toFixed(2));
  return { y: Number((v >= 0 ? ndBase(r) - h : ndBase(r)).toFixed(2)), h, clipped };
}
```

Run: `npx vitest run tests/unit/norm-dyt-demo.test.ts`
Expected：`Tests  8 passed (8)`。

- [ ] **Step 4: 实现组件**

`src/components/viz/NormDytExplorer.tsx`：

```tsx
import { ND, ND_AXIS, ND_H, ND_OUT, ND_PROBE, ndBar, ndBase, ndDemo, ndFmt, ndY } from '../../lib/norm-dyt-demo';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

const ROWS = [
  { key: 'x', name: '输入 x', hl: undefined },
  { key: 'ln', name: 'LayerNorm', hl: 'mean' },
  { key: 'rms', name: 'RMSNorm', hl: 'rms' },
  { key: 'dyt', name: 'DyT', hl: 'tanh' },
] as const;

interface Props {
  /** 第 6 个数（离群值）的大小 */
  outlier: number;
  /** DyT 的 α */
  alpha: number;
}

/**
 * 同一个 8 维向量（第 6 个数是离群值）过 LayerNorm、RMSNorm 和 DyT：四排柱子共用一个纵轴比例尺。
 * 输入那一排画出均值 μ 和均方根 RMS 两条虚线。
 * 联动 key：mean（μ 线和 LayerNorm 那一排）、rms（RMS 线和 RMSNorm 那一排）、tanh（DyT 那一排）。
 */
export function NormDytBars({ outlier, alpha }: Props) {
  const d = ndDemo(outlier, alpha);
  const values = { x: d.x, ln: d.ln, rms: d.rms, dyt: d.dyt };
  const { mean, sigma, rms } = d.stats;
  const a = alpha.toFixed(1);
  const stat = (key: 'mean' | 'rms', v: number, name: string, below: boolean) => {
    const y = ndY(v, 0);
    return (
      <g className={`ndx__stat ndx__stat--${key}`} data-hl={key}>
        <line x1={ND_AXIS.x1} y1={y} x2={ND_AXIS.x2} y2={y} />
        <text x={ND_AXIS.label} y={below ? y + 8 : y - 2}>
          {name}
        </text>
      </g>
    );
  };
  return (
    <div className="ndx" data-out={outlier} data-alpha={a}>
      <Board width={ND.W} height={ND_H} label={`离群值为 ${outlier}、α = ${a} 时，同一个 8 维向量经过 LayerNorm、RMSNorm 和 DyT 的输出`}>
        {ROWS.map((row, r) => (
          <g key={row.key} className={`ndx__row ndx__row--${row.key}`}>
            <text className="ndx__name" x={ND.X0 - 8} y={ndBase(r) - (ND.UP * ND.U) / 2} textAnchor="end" dominantBaseline="central">
              {row.name}
            </text>
            <line className="ndx__axis" x1={ND_AXIS.x1} y1={ndBase(r)} x2={ND_AXIS.x2} y2={ndBase(r)} />
            {values[row.key].map((v, j) => {
              const b = ndBar(v, r);
              return (
                <rect
                  key={j}
                  className={j === ND_OUT ? 'ndx__bar ndx__bar--out' : 'ndx__bar'}
                  data-j={j}
                  data-val={Number(v.toFixed(3))}
                  x={ND.X0 + j * ND.STEP}
                  y={b.y}
                  width={ND.BAR}
                  height={b.h}
                  data-hl={row.hl}
                />
              );
            })}
          </g>
        ))}
        {d.x[ND_OUT] > ND.UP && (
          <text className="ndx__clip" x={ND.X0 + ND_OUT * ND.STEP + ND.BAR / 2} y={ndBase(0) - ND.UP * ND.U - 3} textAnchor="middle">
            {outlier}
          </text>
        )}
        {stat('rms', rms, 'RMS', false)}
        {stat('mean', mean, 'μ', true)}
        <line className="ndx__bound" x1={ND_AXIS.x1} y1={ndY(1, 3)} x2={ND_AXIS.x2} y2={ndY(1, 3)} />
        <text className="ndx__tick" x={ND_AXIS.label} y={ndY(1, 3)} dominantBaseline="central">
          1
        </text>
      </Board>
      <div className="ndx__read mono">
        <p data-ndx="ln">
          LayerNorm：μ = <b data-v="mean">{ndFmt(mean)}</b> · σ = <b data-v="sigma">{ndFmt(sigma)}</b> · 0.9 → <b data-v="probe">{ndFmt(d.ln[ND_PROBE])}</b> · 离群值 → <b data-v="out">{ndFmt(d.ln[ND_OUT])}</b>
        </p>
        <p data-ndx="rms">
          RMSNorm：RMS = <b data-v="rms">{ndFmt(rms)}</b> · 0.9 → <b data-v="probe">{ndFmt(d.rms[ND_PROBE])}</b> · 离群值 → <b data-v="out">{ndFmt(d.rms[ND_OUT])}</b>
        </p>
        <p data-ndx="dyt">
          DyT：α = <b data-v="alpha">{a}</b> · 0.9 → <b data-v="probe">{ndFmt(d.dyt[ND_PROBE])}</b> · 离群值 → <b data-v="out">{ndFmt(d.dyt[ND_OUT])}</b>
        </p>
      </div>
    </div>
  );
}

/** 拖动离群值和 DyT 的 α，比较三种 norm 怎么处理同一个向量（rmsnorm-dyt 页「图示」） */
export default function NormDytExplorer() {
  return (
    <Explorable
      label="LayerNorm、RMSNorm 和 DyT：拖动离群值的大小和 DyT 的 α，比较三种 norm 对同一个向量的输出"
      params={[
        { key: 'out', label: '离群值', min: 1, max: 8, initial: 6 },
        { key: 'a', label: 'DyT 的 α', min: 1, max: 20, initial: 10, format: (v) => (v / 10).toFixed(1) },
      ]}
    >
      {({ out, a }) => (
        <>
          <NormDytBars outlier={out} alpha={a / 10} />
          <p className="ndx__note">
            玩具设定：一个 token 的 8 维特征，第 6 个数是离群值，其余 7 个数固定；γ = 1、β = 0，不带 ε。四排共用一个纵轴比例尺，输入的离群值超过 3 的部分截掉了，上方写着它的值。读数里的 0.9 是第 3 个数。
          </p>
        </>
      )}
    </Explorable>
  );
}
```

Run: `npx vitest run tests/unit/norm-dyt-demo.test.ts tests/unit/norm-dyt-figure.test.tsx`
Expected：`Tests  12 passed (12)`。

- [ ] **Step 5: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- NormDytExplorer（rmsnorm-dyt 页「图示」） ---------- */
.ndx .viz-svg { max-width: 400px; margin-inline: auto; }
.ndx__bar { fill: var(--accent); }
.ndx__row--x .ndx__bar { fill: var(--viz-muted); }
.ndx__row .ndx__bar--out { fill: var(--warn); }
.ndx__axis { stroke: var(--border); stroke-width: 1; }
.ndx__stat line { stroke: var(--text-2); stroke-width: 1; stroke-dasharray: 3 2; }
.ndx__bound { stroke: var(--viz-muted); stroke-width: 1; stroke-dasharray: 2 2; }
.viz-svg .ndx__name { font-size: 10px; font-weight: 600; }
.viz-svg .ndx__stat text, .viz-svg .ndx__tick { font-size: 9px; fill: var(--text-2); }
.viz-svg .ndx__clip { font-size: 9px; font-weight: 600; fill: var(--warn-text); }
.ndx__read { margin: 10px 0 0; font-size: 0.82rem; line-height: 1.7; }
.ndx__read p { margin: 0; }
.ndx__read b { color: var(--accent); }
.ndx__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

- [ ] **Step 6: 确认测试抓得住典型的错误**

每次只做一处改动（`src/lib/norm-dyt-demo.ts` 里，原文恰好出现一次），跑 `npx vitest run tests/unit/norm-dyt-demo.test.ts tests/unit/norm-dyt-figure.test.tsx`，看完改回去（文件还没提交，不能用 `git checkout` 恢复）：

1. 标准差用了无偏估计：`  return { mean, sigma: Math.sqrt(ms - mean * mean), rms: Math.sqrt(ms) };` 改成 `  return { mean, sigma: Math.sqrt(((ms - mean * mean) * d) / (d - 1)), rms: Math.sqrt(ms) };`。Expected：`3 failed | 9 passed`（`ndStats` 的测试、LayerNorm 方差为 1 的那一条、组件的读数）。
2. LayerNorm 忘了减均值：`  return x.map((v) => (v - mean) / sigma);` 改成 `  return x.map((v) => v / sigma);`。Expected：`2 failed | 10 passed`（均值为 0 的那一条、组件的读数）。
3. DyT 偷偷用了统计量（先除以 RMS）：`x.map((v) => Math.tanh(alpha * v));` 改成 `x.map((v) => Math.tanh((alpha * v) / ndStats(x).rms));`。Expected：`3 failed | 9 passed`（DyT 的两条和组件的读数）。

恢复后再跑一次，`Tests  12 passed (12)`。

- [ ] **Step 7: README**

「各知识点的图」那一组，在 `NormBlock` 之后加一条：

原文：

```markdown
  - 主色方块（`tone="accent"` 的 `Block`）上的文字由
```

改成：

```markdown
  - `NormDytExplorer`（rmsnorm-dyt）：Explorable，拖动离群值和 DyT 的 α；画图的是 `NormDytBars`（`outlier`、`alpha`），同一个 8 维向量过 LayerNorm、RMSNorm、DyT 的四排柱子，数据和几何在 `src/lib/norm-dyt-demo.ts`。
  - 主色方块（`tone="accent"` 的 `Block`）上的文字由
```

- [ ] **Step 8: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  296 passed (296)`；`18 page(s) built`（组件还没有页面用到，E2E 不变，这个任务不用跑）。

- [ ] **Step 9: 提交**

```bash
git add src/lib/norm-dyt-demo.ts src/components/viz/NormDytExplorer.tsx tests/unit/norm-dyt-demo.test.ts tests/unit/norm-dyt-figure.test.tsx src/styles/viz.css README.md
git commit -m "feat: rmsnorm-dyt explorer comparing LayerNorm, RMSNorm and DyT on a vector with an outlier"
```

---
### Task 5: rmsnorm-dyt 知识点（LayerNorm / RMSNorm / DyT 的 NumPy 解法 + 页面 + E2E）

**推荐模型：** cheap（内容完整，照抄；改动测试那一步要逐条核对失败的用例名）

**Files:**
- Create: `solutions/transformer/rmsnorm_dyt.py`、`solutions/transformer/test_rmsnorm_dyt.py`
- Create: `tests/e2e/rmsnorm-dyt.spec.ts`
- Create: `src/content/topics/transformer/rmsnorm-dyt.mdx`
- Modify: `src/data/glossary.ts`（`RMS` 的 topic）、`src/content/topics/transformer/norm-placement.mdx`（`related`）、`README.md`

**Interfaces:**
- Consumes：Task 3 的 norm-placement 页（`related` 指向它，`LN` 的弹框链接到它）；Task 4 的 `NormDytExplorer`（联动 key `mean`、`rms`、`tanh`）。
- Produces：
  - `solutions/transformer/rmsnorm_dyt.py`：`sum_rows(a)`；`layer_norm(x, gamma, beta, eps=1e-5) → (y, cache)`、`layer_norm_backward(dy, cache) → (dx, dgamma, dbeta)`；`rms_norm(x, gamma, eps=1e-6) → (y, cache)`、`rms_norm_backward(dy, cache) → (dx, dgamma)`；`dyt(x, alpha, gamma, beta) → (y, cache)`、`dyt_backward(dy, cache) → (dx, dalpha, dgamma, dbeta)`。都沿最后一维计算，`gamma`、`beta` 的形状是 `(d,)`，`alpha` 是标量。region `main`，`@step:1`–`@step:4`，3 个 ⚠️、2 个 💡；`mu`、`r`、`t` 三行的行尾分别是 `# @hl:mean`、`# @hl:rms`、`# @hl:tanh`。
  - 页面 `/transformer/rmsnorm-dyt/`，章节 直觉 / 图示 / 推导 / 手撕，5 道题：`rmsnorm-ln-vs-rms`（对比）、`rmsnorm-ln-backward`（计算）、`rmsnorm-dyt-what`（概念）、`rmsnorm-dyt-regime`（开放）、`rmsnorm-code`（手撕）；7 篇 arXiv 论文；`related: [norm-placement]`（Task 5 改成 `[norm-placement, glu-ffn]`）。
  - `RMS` 的 `topic: 'rmsnorm-dyt'`；norm-placement 的 `related` 变成 `[rmsnorm-dyt, qk-norm]`。

- [ ] **Step 1: 写失败的 pytest**

`solutions/transformer/test_rmsnorm_dyt.py`：

```python
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from rmsnorm_dyt import dyt, dyt_backward, layer_norm, layer_norm_backward, rms_norm, rms_norm_backward

D = 8


def rand(*shape, seed=0, scale=1.0):
    return np.random.default_rng(seed).standard_normal(shape) * scale


def setup(seed=0, scale=1.0):
    """输入 (2, 3, D)，参数都不是 1 / 0，免得 γ、β、α 的错误被恰好抵消"""
    x = rand(2, 3, D, seed=seed, scale=scale) + 0.3 * scale
    p = {"gamma": 1.0 + 0.5 * rand(D, seed=seed + 1), "beta": 0.5 * rand(D, seed=seed + 2), "alpha": np.array(0.6)}
    return x, p


def forward(name, x, p, eps=None):
    kw = {} if eps is None else {"eps": eps}
    if name == "layer_norm":
        return layer_norm(x, p["gamma"], p["beta"], **kw)
    if name == "rms_norm":
        return rms_norm(x, p["gamma"], **kw)
    return dyt(x, p["alpha"], p["gamma"], p["beta"])


def backward(name, dy, cache):
    grads = {"layer_norm": layer_norm_backward, "rms_norm": rms_norm_backward, "dyt": dyt_backward}[name](dy, cache)
    keys = {"layer_norm": ["x", "gamma", "beta"], "rms_norm": ["x", "gamma"], "dyt": ["x", "alpha", "gamma", "beta"]}[name]
    return dict(zip(keys, grads))


@pytest.mark.parametrize("scale", [1.0, 1e-3], ids=["unit", "tiny"])
@pytest.mark.parametrize("name", ["layer_norm", "rms_norm"])
def test_forward_matches_pytorch(name, scale):
    # tiny：输入的方差和 ε 同一量级，ε 放在根号外面时和 PyTorch 差得很远
    x, p = setup(scale=scale)
    t = torch.from_numpy
    if name == "layer_norm":
        ref = F.layer_norm(t(x), (D,), t(p["gamma"]), t(p["beta"]), eps=1e-5)
        y, _ = layer_norm(x, p["gamma"], p["beta"], eps=1e-5)
    else:
        ref = F.rms_norm(t(x), (D,), t(p["gamma"]), eps=1e-6)
        y, _ = rms_norm(x, p["gamma"], eps=1e-6)
    np.testing.assert_allclose(y, ref.numpy(), rtol=1e-10, atol=1e-12)


def numerical_grad(name, x, p, wrt, w, eps=1e-6):
    """中心差分：L = Σ y ⊙ w 对某个输入或参数的梯度，逐个元素扰动"""
    target = x if wrt == "x" else p[wrt]
    grad = np.zeros_like(target)
    for idx in np.ndindex(target.shape):
        old = target[idx]
        target[idx] = old + eps
        up = np.sum(forward(name, x, p)[0] * w)
        target[idx] = old - eps
        down = np.sum(forward(name, x, p)[0] * w)
        target[idx] = old
        grad[idx] = (up - down) / (2 * eps)
    return grad


CASES = [
    ("layer_norm", "x"), ("layer_norm", "gamma"), ("layer_norm", "beta"),
    ("rms_norm", "x"), ("rms_norm", "gamma"),
    ("dyt", "x"), ("dyt", "alpha"), ("dyt", "gamma"), ("dyt", "beta"),
]


@pytest.mark.parametrize("name,wrt", CASES, ids=[f"{n}-{w}" for n, w in CASES])
def test_backward_matches_finite_differences(name, wrt):
    x, p = setup(seed=3)
    w = rand(*x.shape, seed=9)  # L = Σ y ⊙ w，所以传进 backward 的 dy 就是 w
    _, cache = forward(name, x, p)
    analytic = backward(name, w, cache)[wrt]
    numeric = numerical_grad(name, x, p, wrt, w)
    assert np.shape(analytic) == np.shape(numeric)
    rel = np.abs(analytic - numeric).max() / max(np.abs(analytic).max() + np.abs(numeric).max(), 1e-12)
    assert rel < 1e-6


def test_layer_norm_input_gradient_ignores_shifts_and_scales():
    # LN(x + c·1) = LN(x)，ε = 0 时还有 LN(c·x) = LN(x)：dx 和 1、和 x̂ 都正交
    x, p = setup(seed=5)
    _, cache = layer_norm(x, p["gamma"], p["beta"], eps=0.0)
    dx = layer_norm_backward(rand(*x.shape, seed=6), cache)[0]
    np.testing.assert_allclose(dx.sum(axis=-1), 0.0, atol=1e-12)
    np.testing.assert_allclose((dx * cache["xhat"]).sum(axis=-1), 0.0, atol=1e-12)


def test_rms_norm_input_gradient_ignores_scales_only():
    # ε = 0 时 RMSNorm(c·x) = RMSNorm(x)：dx 和 x 正交；但它不减均值，所以 dx 的和一般不为 0
    x, p = setup(seed=7)
    _, cache = rms_norm(x, p["gamma"], eps=0.0)
    dx = rms_norm_backward(rand(*x.shape, seed=8), cache)[0]
    np.testing.assert_allclose((dx * x).sum(axis=-1), 0.0, atol=1e-12)
    assert np.abs(dx.sum(axis=-1)).min() > 1e-3


def test_dyt_saturates_instead_of_normalizing():
    x, p = setup(seed=11)
    x = np.sign(x) * (0.1 + np.abs(x))  # 每个元素离 0 至少 0.1
    big = 1000.0 * x
    # LN 不看整体尺度：放大 1000 倍，输出不变（ε = 0 时严格成立）
    np.testing.assert_allclose(layer_norm(big, p["gamma"], p["beta"], eps=0.0)[0], layer_norm(x, p["gamma"], p["beta"], eps=0.0)[0], atol=1e-12)
    # DyT 逐元素压进 (β − |γ|, β + |γ|)，大输入全部饱和，梯度几乎为 0
    y, cache = dyt(big, p["alpha"], p["gamma"], p["beta"])
    assert np.all(np.abs(y - p["beta"]) <= np.abs(p["gamma"]) + 1e-12)
    np.testing.assert_allclose(np.abs(y - p["beta"]), np.broadcast_to(np.abs(p["gamma"]), y.shape), rtol=1e-6)
    assert np.abs(dyt_backward(np.ones_like(big), cache)[0]).max() < 1e-12
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/transformer/test_rmsnorm_dyt.py`
Expected：收集阶段报错 `ModuleNotFoundError: No module named 'rmsnorm_dyt'`（`1 error`）。

- [ ] **Step 3: 实现**

`solutions/transformer/rmsnorm_dyt.py`：

```python
"""LayerNorm、RMSNorm 和 DyT：手写前向和反向（NumPy），都沿最后一维（特征维）计算。"""

import numpy as np


# @region:main
def sum_rows(a):
    # 参数梯度：forward 里 γ、β 广播到了每个 token，backward 里要把前面的维度全部加起来
    return a.reshape(-1, a.shape[-1]).sum(axis=0)


def layer_norm(x, gamma, beta, eps=1e-5):
    # x: (..., d)；gamma, beta: (d,)
    # @step:1 LayerNorm 前向：减均值，除以标准差，再做逐维的缩放和平移
    mu = x.mean(axis=-1, keepdims=True)  # @hl:mean
    var = ((x - mu) ** 2).mean(axis=-1, keepdims=True)
    # ⚠️ ε 加在根号里面，方差用有偏估计（除以 d，不是 d − 1）；这两点和 PyTorch 的 F.layer_norm 一致
    sigma = np.sqrt(var + eps)
    xhat = (x - mu) / sigma
    return gamma * xhat + beta, {"xhat": xhat, "sigma": sigma, "gamma": gamma}


def layer_norm_backward(dy, cache):
    xhat, sigma, gamma = cache["xhat"], cache["sigma"], cache["gamma"]
    # @step:2 LayerNorm 反向：x 同时出现在分子、均值和方差里，三条路径的梯度都要算上
    dgamma, dbeta = sum_rows(dy * xhat), sum_rows(dy)
    g = dy * gamma  # 对 x̂ 的梯度
    # ⚠️ 减掉 mean(g) 来自均值那条路径，减掉 x̂·mean(g ⊙ x̂) 来自方差那条路径；漏掉任何一项，梯度检查都会失败
    dx = (g - g.mean(axis=-1, keepdims=True) - xhat * (g * xhat).mean(axis=-1, keepdims=True)) / sigma
    # 💡 dx 的各分量加起来为 0：输入整体平移，LN 的输出不变，所以梯度和全 1 向量正交
    return dx, dgamma, dbeta


def rms_norm(x, gamma, eps=1e-6):
    # @step:3 RMSNorm：不减均值、没有 β，只除以均方根；反向少了均值那一项
    r = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)  # @hl:rms
    xhat = x / r
    return gamma * xhat, {"xhat": xhat, "r": r, "gamma": gamma}


def rms_norm_backward(dy, cache):
    xhat, r, gamma = cache["xhat"], cache["r"], cache["gamma"]
    g = dy * gamma
    dx = (g - xhat * (g * xhat).mean(axis=-1, keepdims=True)) / r
    return dx, sum_rows(dy * xhat)


def dyt(x, alpha, gamma, beta):
    # @step:4 DyT：γ ⊙ tanh(αx) + β，逐元素计算，不需要任何统计量；α 是一个可学习的标量
    t = np.tanh(alpha * x)  # @hl:tanh
    return gamma * t + beta, {"x": x, "t": t, "alpha": alpha, "gamma": gamma}


def dyt_backward(dy, cache):
    x, t, alpha, gamma = cache["x"], cache["t"], cache["alpha"], cache["gamma"]
    du = dy * gamma * (1.0 - t * t)  # 对 u = αx 的梯度：tanh′(u) = 1 − tanh²(u)
    # ⚠️ 链式法则别漏了 α：∂u/∂x = α，∂u/∂α = x；α 是标量，它的梯度要把所有元素加起来
    dx = alpha * du
    dalpha = np.sum(du * x)
    # 💡 |αx| 很大时 tanh 饱和，1 − t² ≈ 0，梯度几乎传不回去；归一化层没有这个问题
    return dx, dalpha, sum_rows(dy * t), sum_rows(dy)
# @endregion
```

Run: `npm run test:py -- solutions/transformer/test_rmsnorm_dyt.py`
Expected：`16 passed`。

- [ ] **Step 4: 确认测试抓得住典型的错误**

每次只做一处改动（原文在文件里恰好出现一次），跑 `npm run test:py -- solutions/transformer/test_rmsnorm_dyt.py`，看完改回去：

1. LayerNorm 反向漏掉均值那一项：`    dx = (g - g.mean(axis=-1, keepdims=True) - xhat` 改成 `    dx = (g - xhat`。Expected：`2 failed, 14 passed`（`test_backward_matches_finite_differences[layer_norm-x]`、`test_layer_norm_input_gradient_ignores_shifts_and_scales`）。
2. RMSNorm 的 ε 放到根号外：`    r = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)` 改成 `    r = np.sqrt(np.mean(x * x, axis=-1, keepdims=True)) + eps`。Expected：`2 failed, 14 passed`（`test_forward_matches_pytorch[rms_norm-unit]`、`[rms_norm-tiny]`）。
3. DyT 的 $dx$ 漏掉 $\alpha$：`    dx = alpha * du` 改成 `    dx = du`。Expected：`1 failed, 15 passed`（`test_backward_matches_finite_differences[dyt-x]`）。
4. LayerNorm 用无偏方差：`    var = ((x - mu) ** 2).mean(axis=-1, keepdims=True)` 改成 `    var = ((x - mu) ** 2).sum(axis=-1, keepdims=True) / (x.shape[-1] - 1)`。Expected：`4 failed, 12 passed`（LayerNorm 的两个前向、`[layer_norm-x]`、`test_layer_norm_input_gradient_ignores_shifts_and_scales`）。
5. RMSNorm 反向照抄 LayerNorm、多减了均值：`    dx = (g - xhat * (g * xhat).mean(axis=-1, keepdims=True)) / r` 改成 `    dx = (g - g.mean(axis=-1, keepdims=True) - xhat * (g * xhat).mean(axis=-1, keepdims=True)) / r`。Expected：`2 failed, 14 passed`（`[rms_norm-x]`、`test_rms_norm_input_gradient_ignores_scales_only`）。

全部改回后再跑一次，`16 passed`。

- [ ] **Step 5: 写失败的 E2E**

`tests/e2e/rmsnorm-dyt.spec.ts`：

```ts
import { expect, test } from '@playwright/test';
import { expectFiguresFit, hydrate, point } from './viz-helpers';

const URL = 'transformer/rmsnorm-dyt/';
const CODE = 'figure.ac';

test('the implementation shows LayerNorm, RMSNorm and DyT in four steps with five notes', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/transformer/rmsnorm_dyt.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def sum_rows(a):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(5);
  await expect(code.locator('.ac__mark--warn')).toHaveCount(3);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(2);
  // 均值、均方根、tanh 三行和图示联动；对比题链回图示
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
});

test('the norm explorer: a bigger outlier shrinks every entry under LayerNorm and RMSNorm, DyT only squashes the outlier', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const v = (row: string, key: string) => fig.locator(`[data-ndx="${row}"] [data-v="${key}"]`);
  // 初始：离群值 6，α = 1.0
  await expect(fig.locator('.ndx')).toHaveAttribute('data-out', '6');
  await expect(fig.locator('.ndx__bar')).toHaveCount(32);
  await expect(fig.locator('.ndx__clip')).toHaveText('6');
  await expect(v('ln', 'mean')).toHaveText('0.80');
  await expect(v('rms', 'rms')).toHaveText('2.19');
  await expect(v('rms', 'probe')).toHaveText('0.41');
  await expect(v('dyt', 'probe')).toHaveText('0.72');
  await expect(v('dyt', 'out')).toHaveText('1.00');

  const out = fig.getByRole('slider', { name: '离群值' });
  await out.focus();
  await out.press('End'); // 8
  await expect(out).toHaveAttribute('aria-valuetext', '8');
  await expect(v('rms', 'rms')).toHaveText('2.88');
  await expect(v('rms', 'probe')).toHaveText('0.31');
  await expect(v('ln', 'probe')).toHaveText('−0.06');
  await expect(v('dyt', 'probe')).toHaveText('0.72'); // DyT 逐元素计算，不受离群值影响
  await out.press('Home'); // 1：没有离群值
  await expect(v('rms', 'probe')).toHaveText('1.42');
  await expect(v('dyt', 'probe')).toHaveText('0.72');
  await expect(fig.locator('.ndx__clip')).toHaveCount(0);

  const alpha = fig.getByRole('slider', { name: 'DyT 的 α' });
  await alpha.focus();
  await alpha.press('End'); // 2.0：小的数也开始饱和
  await expect(alpha).toHaveAttribute('aria-valuetext', '2.0');
  await expect(v('dyt', 'probe')).toHaveText('0.95');
  await expect(v('rms', 'probe')).toHaveText('1.42');
  expect(errors).toEqual([]);
});

test('the mean, RMS and tanh lines of the code light up their rows of the figure', async ({ page }, info) => {
  await page.goto(URL);
  await hydrate(page, 'figure.viz-explorable');
  const code = page.locator('figure.ac');
  const cases = [
    { key: 'mean', row: 'ln', stat: 1 },
    { key: 'rms', row: 'rms', stat: 1 },
    { key: 'tanh', row: 'dyt', stat: 0 },
  ];
  for (const c of cases) {
    const line = code.locator(`.ac__ln[data-hl="${c.key}"]`);
    await expect(line, c.key).toHaveCount(1);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), info.project.name === 'mobile');
    await expect(page.locator(`.ndx__row--${c.row} .ndx__bar[data-hl-on]`), c.key).toHaveCount(8);
    await expect(page.locator(`.ndx__stat--${c.key}[data-hl-on]`), c.key).toHaveCount(c.stat);
    // 8 根柱子 + 统计量的虚线（tanh 没有）+ 代码行
    await expect(page.locator('[data-hl-on]'), c.key).toHaveCount(9 + c.stat);
  }
});

test('test mode hides the LayerNorm backward step until revealed', async ({ page }) => {
  await page.goto(URL);
  const step2 = page.locator(`${CODE} .ac__seg[data-step="2"]`);
  const reveal2 = page.locator(`${CODE} [data-ac-reveal][aria-controls$="-s2"]`);
  await page.getByRole('button', { name: '自测' }).click();
  await expect(step2).toBeHidden();
  await expect(reveal2).toHaveText('第 2 步：LayerNorm 反向：x 同时出现在分子、均值和方差里，三条路径的梯度都要算上 · 点击显示');
  await reveal2.click();
  await expect(step2).toBeVisible();
  await expect(step2).toContainText('g.mean(axis=-1, keepdims=True)');
});

test('the glossary links LN to the norm-placement page and RMS to this page', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('#gl-ln .gl-pop__link')).toHaveAttribute('href', /\/transformer\/norm-placement\/$/);
  await page.goto('transformer/norm-placement/');
  await expect(page.locator('#gl-rms .gl-pop__link')).toHaveAttribute('href', /\/transformer\/rmsnorm-dyt\/$/);
});

test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});
```

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/rmsnorm-dyt.spec.ts`
Expected：`12 failed`（页面还不存在，`RMS` 也还没有 topic）。

- [ ] **Step 6: 写页面**

`src/content/topics/transformer/rmsnorm-dyt.mdx`：

````mdx
---
title: LayerNorm、RMSNorm 与 DyT
module: transformer
order: 6
summary: LayerNorm 减均值、除标准差；RMSNorm 只除以均方根，省掉均值和 β，效果相当、算得更快；DyT 用逐元素的 γ·tanh(αx) + β 取代归一化，不用任何统计量，但收益取决于数据量和规模
keyPoints:
  - LayerNorm：$y = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} + \beta$，沿特征维、对每个 token 单独算，训练和推理完全一样；不像 BatchNorm 那样依赖 batch 里的其他样本，也不会在 causal 模型里用到未来 token
  - RMSNorm：$y = \gamma \odot x / \sqrt{\mathrm{mean}(x^2) + \varepsilon}$，只保留缩放不变性。1910.07467 的假设是减均值可有可无，实验里效果与 LN 相当、运行时间少 7% 到 64%；Llama、Mistral、Qwen、DeepSeek 都用它
  - LN 的反向要经过均值和方差两条路径：$dx = \frac1\sigma\big(g - \mathrm{mean}(g) - \hat x \odot \mathrm{mean}(g \odot \hat x)\big)$，$g = dy \odot \gamma$；RMSNorm 少了 $\mathrm{mean}(g)$ 那一项
  - DyT（2503.10622）：$\gamma \odot \tanh(\alpha x) + \beta$，$\alpha$ 是每层一个可学习的标量，动机是 LN 的输入输出关系常呈 tanh 形的 S 曲线；LLaMA 7B 到 70B（200B token）上与 RMSNorm 持平，但 $\alpha$ 的初值要按模型宽度调
  - DyT 不是处处更好：2604.23434 发现它是依赖 regime 的隐式正则，64M 参数、1M token 时验证 loss 好 27.3%，118M token 时差 18.8%；后继有 Derf（2512.10938）和 BHyT（2601.09719）
stats:
  - { value: "7%–64%", label: "RMSNorm 比 LayerNorm 少的运行时间（原论文，不同模型）" }
  - { value: "−27.3% / +18.8%", label: "DyT 相对 LN 的验证 loss 变化：64M 参数，1M / 118M token（2604.23434）" }
  - { value: "0.8 / 0.2", label: "LLaMA 7B 上 DyT 的 α 初值：attention 里 / 其他位置（原论文调出来的）" }
questions:
  - id: rmsnorm-ln-vs-rms
    type: 对比
    q: LayerNorm 和 RMSNorm 有什么区别？为什么大模型几乎都换成了 RMSNorm？
    a: |
      $$\mathrm{LN}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} + \beta, \qquad \mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\frac1d\sum_i x_i^2 + \varepsilon}}$$

      - **不变性。** LN 对输入的整体平移和整体缩放都不变（re-centering 和 re-scaling）；RMSNorm 只对缩放不变。RMSNorm 论文（1910.07467）的假设是：LN 起作用主要靠缩放不变性，减均值可有可无。
      - **参数和计算。** RMSNorm 没有 $\beta$，少算一次均值、少一次减法和一次规约。原论文报告效果与 LN 相当，运行时间少 7% 到 64%（不同模型和任务，2019 年的实现）。在今天的大模型里 norm 只占很小一部分 FLOPs，但它是访存密集的逐元素加规约操作，少一次规约在 kernel 层面仍然有用。
      - **实际效果。** Peri-LN 论文（2502.02732）在自己的设置里把 RMSNorm 和 LayerNorm 互换，没有看到明显差别。

      所以大模型用 RMSNorm：效果不差，更简单也更快。T5 之后，Llama、Mistral、Qwen、DeepSeek 都用它。

      追问 1：$\gamma$ 能并进下一层的权重吗？能。$\mathrm{RMSNorm}(x)\,W = \frac{x}{\mathrm{rms}(x)}\,\big(\mathrm{diag}(\gamma)\,W\big)$，推理时可以把 $\gamma$ 乘进 $W$ 的行里；QK-Normed MLA 就是这样把 key 一侧的 $\gamma$ 吸收进 query 一侧投影的（见「MHA / MQA / GQA / MLA」那一页）。LN 的 $\beta$ 同理可以并成下一层的偏置。

      追问 2：为什么不用 BatchNorm？BatchNorm 沿 batch 统计均值和方差：结果依赖同一个 batch 里的其他样本，训练和推理要用两套统计量；如果在序列上统计，causal 模型还会用到未来 token 的信息。LN 和 RMSNorm 对每个 token 单独算，没有这些问题。
  - id: rmsnorm-ln-backward
    type: 计算
    q: 推导 LayerNorm 对输入的梯度。为什么 $dx$ 的各分量加起来等于 0？RMSNorm 的梯度有什么不同？
    a: |
      记 $v = \frac1d\sum_j (x_j - \mu)^2$，$\sigma = \sqrt{v + \varepsilon}$，$\hat x = (x - \mu)/\sigma$，$g = dy \odot \gamma$ 是对 $\hat x$ 的梯度。$x_j$ 通过三条路径影响 $\hat x_i$：分子里的 $x_i$、均值 $\mu$、方差 $v$。

      $$\frac{\partial \mu}{\partial x_j} = \frac1d, \qquad \frac{\partial v}{\partial x_j} = \frac2d(x_j - \mu), \qquad \frac{\partial \sigma}{\partial x_j} = \frac{x_j - \mu}{d\,\sigma} = \frac{\hat x_j}{d}$$

      于是

      $$\frac{\partial \hat x_i}{\partial x_j} = \frac1\sigma\Big(\delta_{ij} - \frac1d - \frac{\hat x_i\hat x_j}{d}\Big)$$

      乘上 $g_i$ 再对 $i$ 求和（这一步就是一次 VJP）：

      $$dx_j = \frac1\sigma\Big(g_j - \frac1d\sum_i g_i - \hat x_j \cdot \frac1d\sum_i g_i\hat x_i\Big)$$

      中间一项来自均值，最后一项来自方差。参数的梯度：$d\gamma = \sum_{\text{token}} dy \odot \hat x$，$d\beta = \sum_{\text{token}} dy$。

      **为什么加起来是 0。** $\sum_j \hat x_j = 0$，所以 $\sum_j dx_j = \frac1\sigma\big(\sum_j g_j - \sum_i g_i - 0\big) = 0$。直观上：输入整体加一个常数，LN 的输出不变，梯度必然和全 1 方向正交。同理，$\varepsilon = 0$ 时输入整体放大、输出也不变，$dx$ 还和 $\hat x$ 正交（此时 $\sum_j \hat x_j^2 = d$）。这两条都可以写成测试，漏掉某一项时比梯度检查更快暴露。

      **RMSNorm。** $\hat x = x/r$，$r = \sqrt{\frac1d\sum_j x_j^2 + \varepsilon}$，$\partial r/\partial x_j = x_j/(d\,r)$：

      $$dx_j = \frac1r\Big(g_j - \hat x_j \cdot \frac1d\sum_i g_i\hat x_i\Big)$$

      没有均值那一项。RMSNorm 对平移不是不变的，$\sum_j dx_j$ 一般不为 0；$\varepsilon = 0$ 时 $dx$ 和 $x$ 正交。

      追问：反向需要缓存什么？每个 token 的 $1/\sigma$（或 $1/r$），以及 $\hat x$ 或者能重算出它的东西。PyTorch 的 LayerNorm 保存的是输入、每个 token 的均值和 $1/\sigma$，反向时重算 $\hat x$。
  - id: rmsnorm-dyt-what
    type: 概念
    q: DyT 是什么？它凭什么能替代 LayerNorm？它丢掉了归一化的哪些性质？
    a: |
      $$\mathrm{DyT}(x) = \gamma \odot \tanh(\alpha x) + \beta$$

      $\alpha$ 是每层一个可学习的标量；$\gamma$、$\beta$ 是逐维的向量，和 LN 的一样，初始化为全 1 和全 0。

      **动机。** 2503.10622 观察到，训练好的 Transformer 里 LN 的输入输出关系常常像一条 tanh 形的 S 曲线：大部分输入落在近似线性的中段，少数极端值被压扁。DyT 直接用 $\tanh(\alpha x)$ 做这件事，不需要算均值和方差。论文在视觉和语言模型、有监督和自监督等多种设置上报告与归一化相当或更好；LLaMA 7B、13B、34B、70B 在 200B token 上的训练 loss 和零样本基准与 RMSNorm 持平。

      **它丢掉了什么。**
      - **尺度不变性。** $\mathrm{LN}(cx) = \mathrm{LN}(x)$，DyT 却对输入尺度敏感：输入整体变大，更多元素进入饱和区。
      - **按 token 自适应。** LN 每个 token 用自己的统计量；DyT 对所有 token 用同一个 $\alpha$，相当于一个固定的缩放系数：$\alpha$ 越大，越多元素进入饱和区。
      - **梯度。** 饱和区里 $\tanh' = 1 - \tanh^2 \approx 0$，梯度传不回去（本页「手撕」一节的测试里有这个例子）。

      **实践中的细节。** 非 LLM 模型对 $\alpha$ 的初值不敏感，默认 0.5；LLM 要调：模型越宽，$\alpha_0$ 越小；attention 里的 DyT 用更大的初值（LLaMA 7B 上是 0.8，其他位置 0.2，13B 上是 0.6 和 0.15）。LLaMA 上作者还在嵌入层之后加了一个可学习的标量。

      **后继。**
      - Derf（2512.10938）：$\mathrm{erf}(\alpha x + s)$。作者先研究逐点函数的哪些性质影响训练，再做大规模搜索，报告它在图像识别与生成、语音表示、基因序列建模上超过 LN、RMSNorm 和 DyT，收益主要来自泛化，而不是更强的拟合能力。摘要里没有 LLM 预训练的结果。
      - BHyT（2601.09719）：tanh 加上显式的、由数据决定的输入界，让激活停在不饱和的范围，并给出理论上的稳定性保证；每个 block 只精确算一次统计量，第二个 norm 换成轻量的方差近似。作为 Pre-LN 的直接替换，相对 RMSNorm 平均训练快 1.6%、生成吞吐高 1.77%。
  - id: rmsnorm-dyt-regime
    type: 开放
    q: DyT 能在大模型上替代 RMSNorm 吗？你会怎么评估？
    a: |
      **证据并不一致。**

      - 原论文（2503.10622）：LLaMA 7B 到 70B、200B token，DyT 与 RMSNorm 持平；前提是按宽度调好 $\alpha$ 的初值，并在嵌入层后加一个可学习的标量。
      - 2604.23434 认为 DyT 是一种依赖 regime 的隐式正则，不是处处有益的替代。实验覆盖 GPT-2 系列 64M 到 3.78B 参数、1M 到 118M token，另用 Llama 和 ViT 交叉验证：
        - 64M 参数、1M token 时验证 loss 好 27.3%；同样 64M、118M token 时差 18.8%；
        - 数据少时的好处随容量消失（3.78B、1M token 时反而差 1.7%），118M token 时的劣势可以达到 27.9%；
        - 机制可以测量：1M token 时 49% 的 DyT 激活处于饱和，118M 时是 23%。三个干预支持「有界化」的解释：换成 HardTanh 出现同样的模式；118M 时调大 $\alpha$，DyT 的劣势单调减小；普通模型加上 $p = 0.5$ 的 dropout，在数据多时的 loss 和 DyT 一样；
        - Llama 上 DyT 的崩溃可以定位到 SwiGLU 的门：在 3 个随机种子的组件消融里，饱和程度能区分崩溃和收敛（$r = 0.94$）；
        - 范围：所有实验都受算力限制，token 数和参数量之比 $T/P < 1.84$，低于 Chinchilla 最优（大约 20）。

      **两者并不直接矛盾。** 2604.23434 的实验都在 $T/P < 1.84$；原论文的 LLaMA 7B 是 200B token，$T/P$ 约为 30。前者说明 DyT 的效果取决于数据和容量之比，后者说明在一个具体的大规模配方里调好 $\alpha$ 可以持平。两者都没有覆盖「前沿规模、充分训练」这个区域。

      **我会怎么评估。**
      1. 在目标的 token / 参数比附近做对照，不只在小数据上比，多跑几个种子；
      2. 盯饱和比例：2604.23434 用训练前 500 步的饱和程度预测 DyT 的好坏，在 12 组 GPT-2 标定实验上样本内准确率 75%，留一个规模做验证时只有 50%，所以小规模的结论不能直接外推；
      3. 检查门控 FFN（SwiGLU 的门）里的饱和，以及 $\alpha$ 的初值和学习率；
      4. 算清楚收益：DyT 省掉的是规约操作，吞吐要实测（BHyT 报告相对 RMSNorm 训练快 1.6%）。

      目前的合理结论：RMSNorm 仍是默认；DyT 一族是值得在特定 regime 下尝试、但需要自己验证的替代。
  - id: rmsnorm-code
    type: 手撕
    q: 手写 LayerNorm 的前向和反向，并说明你会怎么测它。
    a: |
      ```python
      def layer_norm(x, gamma, beta, eps=1e-5):
          mu = x.mean(-1, keepdims=True)
          var = ((x - mu) ** 2).mean(-1, keepdims=True)   # 有偏方差
          sigma = np.sqrt(var + eps)                        # ε 在根号里
          xhat = (x - mu) / sigma
          return gamma * xhat + beta, (xhat, sigma)

      def layer_norm_backward(dy, gamma, xhat, sigma):
          g = dy * gamma
          dx = (g - g.mean(-1, keepdims=True)
                - xhat * (g * xhat).mean(-1, keepdims=True)) / sigma
          d = xhat.shape[-1]
          dgamma = (dy * xhat).reshape(-1, d).sum(0)
          dbeta = dy.reshape(-1, d).sum(0)
          return dx, dgamma, dbeta
      ```

      **常见错误和抓它的测试：**
      1. 漏掉 $\mathrm{mean}(g)$ 或 $\hat x \odot \mathrm{mean}(g \odot \hat x)$：中心差分的梯度检查会失败；更快的检查是 $\sum_j dx_j = 0$。
      2. $\varepsilon$ 放在根号外面：和 `F.layer_norm` 对不上，输入的方差和 $\varepsilon$ 同一量级时差得最多；用了无偏方差（除以 $d - 1$）：输出整体乘上了 $\sqrt{(d-1)/d}$，$d$ 小时很明显。
      3. 沿错的维度归一化（batch 维而不是特征维）：和 PyTorch 对不上，而且一个 token 的输出会依赖别的 token。
      4. $d\gamma$、$d\beta$ 没有对 batch 和序列维求和：形状就不对。

      梯度检查要用 float64：中心差分的截断误差约为 $h^2$，舍入误差约为机器精度除以 $h$，float32 下两者没法同时压小。本页「手撕」一节的实现和测试覆盖了 LayerNorm、RMSNorm 和 DyT。
related: [norm-placement]
papers:
  - { title: "Layer Normalization", arxiv: "1607.06450", year: 2016 }
  - { title: "Root Mean Square Layer Normalization", arxiv: "1910.07467", year: 2019 }
  - { title: "Peri-LN: Revisiting Normalization Layer in the Transformer Architecture", arxiv: "2502.02732", year: 2025 }
  - { title: "Transformers without Normalization", arxiv: "2503.10622", year: 2025 }
  - { title: "Stronger Normalization-Free Transformers", arxiv: "2512.10938", year: 2025 }
  - { title: "Bounded Hyperbolic Tangent: A Stable and Efficient Alternative to Pre-Layer Normalization in Large Language Models", arxiv: "2601.09719", year: 2026 }
  - { title: "When Does Removing LayerNorm Help? Activation Bounding as a Regime-Dependent Implicit Regularizer", arxiv: "2604.23434", year: 2026 }
reviewed: false
updated: 2026-12-15
---
import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import NormDytExplorer from '@/components/viz/NormDytExplorer';

## 直觉

归一化层做的事很简单：把每个 token 的特征向量拉回固定的尺度，再交给可学习的 $\gamma$（和 $\beta$）决定最终的尺度。下一层看到的输入分布稳定了，学习率也更好设。

LayerNorm 做两件事：减均值（re-centering），除标准差（re-scaling）。RMSNorm 只做后一件，直接除以均方根。实践表明前一件可有可无，省掉它更快，效果相当。

DyT 走得更远：不算任何统计量，用逐元素的 $\tanh(\alpha x)$ 把输入压进有界的范围。它保留了「压住极端值」这一面，丢掉了「不随输入尺度变化」这一面。

<mark>LN 和 RMSNorm 对输入的整体缩放不敏感；DyT 逐个元素做饱和，输入一变大就更饱和。</mark>

## 图示

<NormDytExplorer client:visible />

同一个 8 维向量分别过三种 norm，第 6 根柱子是离群值。拖动「离群值」：

- LayerNorm 除以 $\sigma$，RMSNorm 除以 RMS，这两个数都是对整个向量算的，都被离群值撑大。离群值从 1 涨到 8，RMS 从 0.63 涨到 2.88，其他 7 个数一起乘上越来越小的 $1/\mathrm{RMS}$（从 1.58 降到 0.35）；
- LayerNorm 还要先减均值，而均值也被离群值拉高了：离群值为 6 时，其他 7 个数里有 6 个变成负数；
- DyT 逐个元素算 $\tanh(\alpha x)$，其他 7 个数的输出完全不变，只有离群值本身被压扁：$\alpha = 1$ 时，6 变成 1.00。

拖动「DyT 的 α」：$|\alpha x|$ 小时 $\tanh(\alpha x) \approx \alpha x$，$\alpha$ 就是线性段的斜率；$\alpha$ 越大，越多的数进入饱和区。

电脑上把鼠标移到「手撕」里带琥珀色竖线的代码行上（手机上点一下），图里对应的部分会一起高亮：算均值的那一行对应输入那一排的 $\mu$ 线和 LayerNorm 那一排，算均方根的那一行对应 RMS 线和 RMSNorm 那一排，tanh 那一行对应 DyT 那一排。

## 推导

**前向。** 对每个 token 的 $x \in \mathbb R^d$：

$$
\mu = \frac1d\sum_i x_i,\qquad \sigma = \sqrt{\frac1d\sum_i (x_i - \mu)^2 + \varepsilon},\qquad \hat x = \frac{x - \mu}{\sigma},\qquad y = \gamma \odot \hat x + \beta
$$

RMSNorm 去掉 $\mu$ 和 $\beta$：$r = \sqrt{\frac1d\sum_i x_i^2 + \varepsilon}$，$y = \gamma \odot x / r$。DyT：$y = \gamma \odot \tanh(\alpha x) + \beta$。

**LayerNorm 的反向。** 记 $g = dy \odot \gamma$。$x_j$ 通过分子、$\mu$、$\sigma$ 三条路径影响 $\hat x$：

$$
\frac{\partial \hat x_i}{\partial x_j} = \frac1\sigma\Big(\delta_{ij} - \frac1d - \frac{\hat x_i \hat x_j}{d}\Big)
\quad\Rightarrow\quad
dx = \frac1\sigma\big(g - \mathrm{mean}(g) - \hat x \odot \mathrm{mean}(g \odot \hat x)\big)
$$

$d\gamma$、$d\beta$ 把 $dy \odot \hat x$、$dy$ 对所有 token 求和：forward 里它们被广播到了每个 token。

**RMSNorm 的反向。** 少了 $\mu$ 那条路径：

$$
dx = \frac1r\big(g - \hat x \odot \mathrm{mean}(g \odot \hat x)\big)
$$

**DyT 的反向。** 记 $u = \alpha x$，$t = \tanh(u)$，$du = dy \odot \gamma \odot (1 - t^2)$：

$$
dx = \alpha\, du, \qquad d\alpha = \sum du \odot x, \qquad d\gamma = \sum_{\text{token}} dy \odot t, \qquad d\beta = \sum_{\text{token}} dy
$$

$\alpha$ 是标量，它的梯度把所有 token、所有维度都加起来。

**不变性给出的检查。** LN 的输出对输入平移不变，所以 $\sum_j dx_j = 0$；$\varepsilon = 0$ 时对缩放也不变，所以 $dx$ 和 $\hat x$ 正交。RMSNorm 只有后一条。DyT 两条都没有：输入放大 1000 倍，它几乎全部饱和。

<Callout type="warn">
DyT 的 $\alpha$ 出现在两处：$\partial u/\partial x = \alpha$ 和 $\partial u/\partial \alpha = x$。手写反向时最容易漏掉 $dx$ 里的 $\alpha$：传给前面各层的梯度整体多乘了 $1/\alpha$（$\alpha = 0.5$ 时大了一倍），不报错，只有梯度检查能发现。
</Callout>

## 手撕

三种 norm 的前向和反向，NumPy，沿最后一维计算。测试（同目录的 `test_rmsnorm_dyt.py`）检查：

- LayerNorm、RMSNorm 的前向和 `F.layer_norm`、`F.rms_norm` 一致，包括输入方差和 $\varepsilon$ 同一量级的情形（$\varepsilon$ 放错位置时这里差得最多）；
- 三种 norm 对输入和每个参数的梯度都和 float64 的中心差分一致（共 9 组）；
- LayerNorm 的输入梯度和全 1 向量、和 $\hat x$ 都正交，RMSNorm 的只和 $x$ 正交；
- 输入放大 1000 倍时 LayerNorm 的输出不变，DyT 则全部饱和，梯度几乎为 0。

<AnnotatedCode src="transformer/rmsnorm_dyt.py" region="main" />
````

- [ ] **Step 7: 给 `RMS` 补 topic，把 rmsnorm-dyt 加进 norm-placement 的 `related`**

`src/data/glossary.ts`：

原文：

```ts
      desc: '√(mean(x²))：各分量平方的平均再开方。RMSNorm 只除以 RMS、再乘可学习的 scale，不减均值。',
    },
```

改成：

```ts
      desc: '√(mean(x²))：各分量平方的平均再开方。RMSNorm 只除以 RMS、再乘可学习的 scale，不减均值。',
      topic: 'rmsnorm-dyt',
    },
```

`src/content/topics/transformer/norm-placement.mdx`：

原文：

```mdx
related: [qk-norm]
```

改成：

```mdx
related: [rmsnorm-dyt, qk-norm]
```

- [ ] **Step 8: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/rmsnorm-dyt.spec.ts`
Expected：`19 page(s) built`；`12 passed`。

- [ ] **Step 9: README**

「手撕代码」一节：

原文：

```markdown
`transformer/gated_attention.py`（head-wise 输出门，NumPy）、
```

改成：

```markdown
`transformer/gated_attention.py`（head-wise 输出门，NumPy）、`transformer/rmsnorm_dyt.py`（LayerNorm、RMSNorm、DyT 的前向和反向，NumPy，测试里有中心差分的梯度检查）、
```

「联动高亮」那一条，在 norm-placement 的 key 后面加上本页的：

原文：

```markdown
`depth`（本结构的 ‖h‖ 曲线）。
```

改成：

```markdown
`depth`（本结构的 ‖h‖ 曲线）；rmsnorm-dyt 的 `mean`（μ 线和 LayerNorm 那一排）、`rms`（RMS 线和 RMSNorm 那一排）、`tanh`（DyT 那一排）。
```

- [ ] **Step 10: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  296 passed (296)`；pytest `84 passed`；`19 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`241 passed`、`11 skipped`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 11: 人工看一遍**

`npm run preview`，打开 `http://localhost:4399/transformer/rmsnorm-dyt/`：
- 章节标签是 01 直觉、02 图示、03 推导、04 手撕、05 面试追问、06 论文。
- 图示：1280 宽和 390 宽下四排柱子、右边的 μ、RMS 标签和读数都在框内；拖动「离群值」到 8，RMSNorm 那一行的 `0.9 →` 从 0.41 降到 0.31，DyT 那一行一直是 0.72；拖到 1，输入的离群值不再截断、上方的数字消失。把鼠标移到「手撕」里 `mu = …`、`r = …`、`t = …` 三行（手机上点一下），μ 虚线和 LayerNorm 那一排、RMS 虚线和 RMSNorm 那一排、DyT 那一排分别高亮，其余的柱子变淡；对比题「LayerNorm 和 RMSNorm 有什么区别」下方有「↑ 回看图示对比」。
- 1280 宽和 390 宽：推导里的长公式在自己的框里横向滚动，页面本身不横向滚动；答案里的 Python 代码块能横向滚动。
- 「自测」模式下代码按 4 步揭示；3 个 ⚠️、2 个 💡 能点开。
- `LN` 的弹框里有「→ 详解：norm 的位置：…」链接；回到 norm-placement 页，`RMS` 的弹框指向本页。
- 亮色和暗色各看一次（离群值的柱子是警示色，三排输出是主色，输入是灰色）；看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 12: 提交**

```bash
git add solutions/transformer/rmsnorm_dyt.py solutions/transformer/test_rmsnorm_dyt.py tests/e2e/rmsnorm-dyt.spec.ts src/content/topics/transformer/rmsnorm-dyt.mdx src/data/glossary.ts src/content/topics/transformer/norm-placement.mdx README.md
git commit -m "feat: rmsnorm-dyt topic with LayerNorm, RMSNorm and DyT backward in NumPy, tests and E2E"
```

---
### Task 6: glu-ffn 的图（`FfnBlock`）

**推荐模型：** cheap（代码完整，照抄；只需看懂测试为什么这样断言）

**Files:**
- Create: `src/lib/ffn-blocks.ts`、`src/components/viz/FfnBlock.tsx`
- Create: `tests/unit/ffn-blocks.test.ts`、`tests/unit/ffn-block.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加）、`README.md`

**Interfaces:**
- Consumes：图元 `Arrow`、`Block`、`Board`（同 Task 2）。主色 `Block` 的标签由已有的 `.viz-block.viz-tone-accent .viz-block__label` 规则改成 `--on-accent`，这里不另写文字颜色。
- Produces（图要表达什么见 Design decision 12）：
  - `src/lib/ffn-blocks.ts`：`type FfnKind = 'relu' | 'swiglu'`、`type FfnHl = 'gate' | 'up' | 'down'`；`FFN_NAME`；`ffnMatrices(kind): FfnMatrix[]`（`{ name, shape, hidden, hl }`，`hidden` 以 $d$ 为单位：ReLU 两个 4，SwiGLU 三个 8/3）；`ffnParams(kind)`（以 $d^2$ 为单位，两种都是 8）；`FB`（方框图几何）、`ffnWidth(m)`；`ACTS`、`ACT_NAME`、`ACT_OF`、`activation(a, x)`（GELU 用 tanh 近似）；`AC`（小图几何）、`acX`、`acY`、`actPath(a)`（曲线出了框就抛错）。
  - `FfnBlock`（`src/components/viz/FfnBlock.tsx` 的默认导出）：`<FfnBlock kind="relu|swiglu" />`。输出 `div.ffb[data-ffb=<kind>]`，里面两个 `<Board>`：方框图（矩阵方块 `g.ffb__mat.ffb__mat--<hl>[data-hl=<hl>]`，SwiGLU 的 `W_gate` 是主色；激活函数方块 `g.ffb__act`，SwiGLU 的 SiLU 是主色、带 `data-hl="gate"`；SwiGLU 另有 ⊙ `g.ffb__mul`）和激活函数小图（3 条 `path.ffb__curve`，本结构那条另有 `ffb__curve--own`、`ffb__curve--<act>`）；下面是读数 `p.ffb__val`，里面 `<b data-v="hidden">`（`4d`、`8d/3`）和 `<b data-v="params">`（都是 `8d²`）。

- [ ] **Step 1: 写失败的单元测试**

`tests/unit/ffn-blocks.test.ts`：

```ts
import { describe, expect, it } from 'vitest';
import { AC, activation, actPath, FB, ffnMatrices, ffnParams, ffnWidth } from '../../src/lib/ffn-blocks';

describe('ffnMatrices', () => {
  it('ReLU FFN: two matrices with a 4d hidden size; SwiGLU FFN: three with 8d/3', () => {
    expect(ffnMatrices('relu').map((m) => [m.name, m.shape, m.hl])).toEqual([
      ['W₁', 'd×4d', 'up'],
      ['W₂', '4d×d', 'down'],
    ]);
    expect(ffnMatrices('swiglu').map((m) => [m.name, m.shape, m.hl])).toEqual([
      ['W_gate', 'd×8d/3', 'gate'],
      ['W_up', 'd×8d/3', 'up'],
      ['W_down', '8d/3×d', 'down'],
    ]);
  });
  it('both have 8d² parameters, so the blocks cover the same area', () => {
    expect(ffnParams('relu')).toBe(8);
    expect(ffnParams('swiglu')).toBeCloseTo(8, 12);
    const area = (k: 'relu' | 'swiglu') => ffnMatrices(k).reduce((s, m) => s + ffnWidth(m) * FB.D, 0);
    expect(ffnMatrices('relu').map(ffnWidth)).toEqual([96, 96]);
    expect(ffnMatrices('swiglu').map(ffnWidth)).toEqual([64, 64, 64]);
    expect(area('relu')).toBe(area('swiglu'));
  });
  it('the gate and up blocks of SwiGLU sit side by side inside the board without touching', () => {
    const w = ffnWidth(ffnMatrices('swiglu')[0]);
    expect(FB.GX - w / 2).toBeGreaterThan(0);
    expect(FB.GX + w / 2).toBeLessThan(FB.UX - w / 2);
    expect(FB.UX + w / 2).toBeLessThan(FB.W);
  });
});

describe('activation', () => {
  it('ReLU is flat at 0 for negative inputs; SiLU dips to about −0.278; GELU sits in between', () => {
    expect(activation('relu', -1)).toBe(0);
    expect(activation('relu', 1.2)).toBe(1.2);
    expect(activation('silu', -1.278)).toBeCloseTo(-0.2785, 4);
    expect(activation('gelu', 1)).toBeCloseTo(0.8412, 4);
    expect(activation('gelu', -0.75)).toBeCloseTo(-0.17, 2);
  });
  it('every curve stays inside the plot', () => {
    for (const a of ['relu', 'gelu', 'silu'] as const) {
      const pts = actPath(a).split(' ');
      expect(pts).toHaveLength(AC.N + 1);
      expect(pts[0]).toMatch(/^M44\.0,/);
      for (const p of pts) {
        const [x, y] = p.slice(1).split(',').map(Number);
        expect(x).toBeGreaterThanOrEqual(AC.X0);
        expect(x).toBeLessThanOrEqual(AC.X1);
        expect(y).toBeGreaterThanOrEqual(AC.Y1);
        expect(y).toBeLessThanOrEqual(AC.Y0);
      }
    }
  });
});
```

`tests/unit/ffn-block.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import FfnBlock from '../../src/components/viz/FfnBlock';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('FfnBlock', () => {
  it('ReLU FFN: W₁ up to 4d, ReLU, W₂ back down to d, no gate', () => {
    const out = renderToStaticMarkup(<FfnBlock kind="relu" />);
    expect(out).toContain('<div class="ffb" data-ffb="relu">');
    expect(out).toContain('aria-label="ReLU FFN：升到 4d，过 ReLU，再降回 d，共 2 个矩阵"');
    expect(count(out, /class="viz-block viz-tone-muted ffb__mat ffb__mat--(up|down)"/g)).toBe(2);
    expect(count(out, /data-hl="up"/g)).toBe(1);
    expect(count(out, /data-hl="down"/g)).toBe(1);
    expect(count(out, /data-hl="gate"/g)).toBe(0);
    expect(out).toContain('>ReLU</text>');
    expect(out).not.toContain('ffb__mul');
    expect(count(out, /class="ffb__curve /g)).toBe(3);
    expect(out).toContain('ffb__curve--relu ffb__curve--own');
    expect(out).toContain('2 个矩阵 · 隐藏维度 <b data-v="hidden">4d</b> · 参数 2 × 4d² = <b data-v="params">8d²</b>');
  });
  it('SwiGLU FFN: gate and up side by side, SiLU on the gate only, multiplied, then W_down', () => {
    const out = renderToStaticMarkup(<FfnBlock kind="swiglu" />);
    expect(out).toContain('aria-label="SwiGLU FFN：两路升到 8d/3，gate 那一路过 SiLU，逐元素相乘后降回 d，共 3 个矩阵"');
    expect(count(out, /ffb__mat ffb__mat--/g)).toBe(3);
    // W_gate 和 SiLU 都是门（主色）
    expect(count(out, /class="viz-block viz-tone-accent ffb__(mat ffb__mat--gate|act)" data-hl="gate"/g)).toBe(2);
    expect(count(out, /data-hl="up"/g)).toBe(1);
    expect(count(out, /data-hl="down"/g)).toBe(1);
    expect(out).toContain('<g class="ffb__mul">');
    expect(out).toContain('ffb__curve--silu ffb__curve--own');
    expect(out).toContain('3 个矩阵 · 隐藏维度 <b data-v="hidden">8d/3</b> · 参数 3 × 8d²/3 = <b data-v="params">8d²</b>');
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/ffn-blocks.test.ts tests/unit/ffn-block.test.tsx`
Expected：两个文件都因为找不到 `../../src/lib/ffn-blocks`（和 `FfnBlock`）报错，`Test Files  2 failed (2)`。

- [ ] **Step 3: 实现数据和几何**

`src/lib/ffn-blocks.ts`：

```ts
/**
 * glu-ffn「图示」：ReLU FFN 和 SwiGLU FFN 的方框图，以及激活函数的小图。
 * 矩阵画成方块：宽度正比于隐藏维度、高度正比于 d，所以面积正比于参数量，两种结构的总面积相同（8d²）。
 */

export type FfnKind = 'relu' | 'swiglu';
/** 联动 key，对应 glu_ffn.py 里 swiglu_ffn 的三行 */
export type FfnHl = 'gate' | 'up' | 'down';

export interface FfnMatrix {
  name: string;
  /** 形状，例如 d×4d */
  shape: string;
  /** 隐藏维度，以 d 为单位（4 或 8/3）；矩阵的参数量是 hidden · d² */
  hidden: number;
  hl: FfnHl;
}

export const FFN_NAME: Record<FfnKind, string> = { relu: 'ReLU FFN', swiglu: 'SwiGLU FFN' };

/** 由下往上的顺序：先升维（ReLU 的 W₁；SwiGLU 的 gate、up 两路），最后降维 */
export function ffnMatrices(kind: FfnKind): FfnMatrix[] {
  if (kind === 'relu') {
    return [
      { name: 'W₁', shape: 'd×4d', hidden: 4, hl: 'up' },
      { name: 'W₂', shape: '4d×d', hidden: 4, hl: 'down' },
    ];
  }
  return [
    { name: 'W_gate', shape: 'd×8d/3', hidden: 8 / 3, hl: 'gate' },
    { name: 'W_up', shape: 'd×8d/3', hidden: 8 / 3, hl: 'up' },
    { name: 'W_down', shape: '8d/3×d', hidden: 8 / 3, hl: 'down' },
  ];
}

/** 参数量，以 d² 为单位（不含偏置） */
export const ffnParams = (kind: FfnKind): number => ffnMatrices(kind).reduce((s, m) => s + m.hidden, 0);

/**
 * 方框图的几何（SVG 坐标，y 向下，输入在底部）：每个 d 画 D 像素，矩阵方块宽 hidden·D、高 D。
 * SwiGLU 的 gate、up 两路的中心在 GX、UX；ReLU 只有中间一路（CX）。
 */
export const FB = {
  W: 260,
  H: 184,
  CX: 130,
  GX: 80,
  UX: 180,
  D: 24,
  /** 降维矩阵（上）和升维矩阵（下）的顶边 y */
  DOWN_Y: 24,
  UP_Y: 118,
  /** 激活函数方块的中心 y、宽、高 */
  ACT_Y: 94,
  ACT_W: 40,
  ACT_H: 16,
  /** ⊙ 的中心 y 和半径 */
  MUL_Y: 68,
  MUL_R: 7,
  /** 输入分成两路的位置 */
  SPLIT_Y: 162,
} as const;

/** 矩阵方块的宽（像素） */
export const ffnWidth = (m: FfnMatrix): number => Number((m.hidden * FB.D).toFixed(2));

/** 激活函数：ReLU、GELU（tanh 近似）、SiLU */
export const ACTS = ['relu', 'gelu', 'silu'] as const;
export type Act = (typeof ACTS)[number];
export const ACT_NAME: Record<Act, string> = { relu: 'ReLU', gelu: 'GELU', silu: 'SiLU' };
export const ACT_OF: Record<FfnKind, Act> = { relu: 'relu', swiglu: 'silu' };

export function activation(a: Act, x: number): number {
  if (a === 'relu') return Math.max(0, x);
  if (a === 'silu') return x / (1 + Math.exp(-x));
  return 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x ** 3)));
}

/** 激活函数小图：横轴 x ∈ [X_MIN, X_MAX]，纵轴 [Y_MIN, Y_MAX]，画在 (X0..X1, Y1..Y0) 里 */
export const AC = { W: 260, H: 66, X0: 44, X1: 216, Y0: 58, Y1: 8, X_MIN: -4, X_MAX: 1.5, Y_MIN: -0.5, Y_MAX: 1.5, N: 56 } as const;

export const acX = (x: number): number => AC.X0 + ((x - AC.X_MIN) / (AC.X_MAX - AC.X_MIN)) * (AC.X1 - AC.X0);
export const acY = (y: number): number => AC.Y0 - ((y - AC.Y_MIN) / (AC.Y_MAX - AC.Y_MIN)) * (AC.Y0 - AC.Y1);

/** 一条激活函数曲线的 SVG path：M x,y L x,y …（坐标保留 1 位小数） */
export function actPath(a: Act): string {
  return Array.from({ length: AC.N + 1 }, (_, i) => {
    const x = AC.X_MIN + ((AC.X_MAX - AC.X_MIN) * i) / AC.N;
    const y = activation(a, x);
    if (!(y >= AC.Y_MIN && y <= AC.Y_MAX)) throw new Error(`actPath: ${a}(${x}) = ${y} is outside [${AC.Y_MIN}, ${AC.Y_MAX}]`);
    return `${i === 0 ? 'M' : 'L'}${acX(x).toFixed(1)},${acY(y).toFixed(1)}`;
  }).join(' ');
}
```

Run: `npx vitest run tests/unit/ffn-blocks.test.ts`
Expected：`Tests  5 passed (5)`。

- [ ] **Step 4: 实现组件**

`src/components/viz/FfnBlock.tsx`：

```tsx
import { AC, ACT_NAME, ACT_OF, ACTS, acX, acY, actPath, FB, FFN_NAME, ffnMatrices, ffnParams, ffnWidth, type FfnKind, type FfnMatrix } from '../../lib/ffn-blocks';
import { Arrow } from './primitives/Arrow';
import { Block } from './primitives/Block';
import { Board } from './primitives/Board';

interface Props {
  kind: FfnKind;
}

const WHERE: Record<FfnKind, string> = {
  relu: '升到 4d，过 ReLU，再降回 d，共 2 个矩阵',
  swiglu: '两路升到 8d/3，gate 那一路过 SiLU，逐元素相乘后降回 d，共 3 个矩阵',
};
const HIDDEN: Record<FfnKind, string> = { relu: '4d', swiglu: '8d/3' };
const SUM: Record<FfnKind, string> = { relu: '2 × 4d²', swiglu: '3 × 8d²/3' };

/** 一个矩阵方块，形状写在旁边：side 是 'left' 时写在左边（gate 那一路），否则写在右边 */
function Matrix({ m, cx, y, side = 'right' }: { m: FfnMatrix; cx: number; y: number; side?: 'left' | 'right' }) {
  const w = ffnWidth(m);
  return (
    <>
      <Block x={cx - w / 2} y={y} w={w} h={FB.D} tone={m.hl === 'gate' ? 'accent' : 'muted'} hl={m.hl} label={m.name} className={`ffb__mat ffb__mat--${m.hl}`} />
      <text className="ffb__shape" x={side === 'left' ? cx - w / 2 - 4 : cx + w / 2 + 4} y={y + FB.D / 2} textAnchor={side === 'left' ? 'end' : 'start'} dominantBaseline="central">
        {m.shape}
      </text>
    </>
  );
}

/**
 * ReLU FFN 或 SwiGLU FFN 的方框图（由下往上：输入 → 升维 → 激活 → 降维 → 输出），下面是激活函数的小图（本结构的主色，另外两种灰色）。
 * 方块的宽度正比于隐藏维度、高度正比于 d，面积正比于参数量。
 * 联动 key：gate（W_gate 和 SiLU）、up（升维矩阵）、down（降维矩阵）。
 */
export default function FfnBlock({ kind }: Props) {
  const mats = ffnMatrices(kind);
  const down = mats[mats.length - 1];
  const { CX, GX, UX, D, DOWN_Y, UP_Y, ACT_Y, ACT_W, ACT_H, MUL_Y, MUL_R, SPLIT_Y, H } = FB;
  const actTop = ACT_Y - ACT_H / 2;
  const actBottom = ACT_Y + ACT_H / 2;
  const own = ACT_OF[kind];
  return (
    <div className="ffb" data-ffb={kind}>
      <Board width={FB.W} height={H} label={`${FFN_NAME[kind]}：${WHERE[kind]}`} framed={false}>
        <text className="ffb__io" x={CX} y={8} textAnchor="middle">输出</text>
        <text className="ffb__io" x={CX} y={H - 2} textAnchor="middle">输入 x</text>
        <Arrow x1={CX} y1={DOWN_Y} x2={CX} y2={12} />
        <Matrix m={down} cx={CX} y={DOWN_Y} />
        {kind === 'relu' ? (
          <>
            <Arrow x1={CX} y1={actTop} x2={CX} y2={DOWN_Y + D} />
            <Block x={CX - ACT_W / 2} y={actTop} w={ACT_W} h={ACT_H} label="ReLU" className="ffb__act" />
            <Arrow x1={CX} y1={UP_Y} x2={CX} y2={actBottom} />
            <Matrix m={mats[0]} cx={CX} y={UP_Y} />
            <Arrow x1={CX} y1={H - 12} x2={CX} y2={UP_Y + D} />
          </>
        ) : (
          <>
            <Arrow x1={CX} y1={MUL_Y - MUL_R} x2={CX} y2={DOWN_Y + D} />
            <g className="ffb__mul">
              <circle cx={CX} cy={MUL_Y} r={MUL_R} />
              <circle className="ffb__dot" cx={CX} cy={MUL_Y} r={1.6} />
            </g>
            {/* gate 那一路：W_gate → SiLU → ⊙ */}
            <Arrow x1={GX} y1={actTop} x2={GX} y2={MUL_Y} head={false} />
            <Arrow x1={GX} y1={MUL_Y} x2={CX - MUL_R} y2={MUL_Y} />
            <Block x={GX - ACT_W / 2} y={actTop} w={ACT_W} h={ACT_H} tone="accent" hl="gate" label="SiLU" className="ffb__act" />
            <Arrow x1={GX} y1={UP_Y} x2={GX} y2={actBottom} />
            <Matrix m={mats[0]} cx={GX} y={UP_Y} side="left" />
            {/* up 那一路：W_up → ⊙ */}
            <Arrow x1={UX} y1={UP_Y} x2={UX} y2={MUL_Y} head={false} />
            <Arrow x1={UX} y1={MUL_Y} x2={CX + MUL_R} y2={MUL_Y} />
            <Matrix m={mats[1]} cx={UX} y={UP_Y} />
            {/* 输入分成两路 */}
            <Arrow x1={CX} y1={H - 12} x2={CX} y2={SPLIT_Y} head={false} />
            <Arrow x1={GX} y1={SPLIT_Y} x2={UX} y2={SPLIT_Y} head={false} />
            <Arrow x1={GX} y1={SPLIT_Y} x2={GX} y2={UP_Y + D} />
            <Arrow x1={UX} y1={SPLIT_Y} x2={UX} y2={UP_Y + D} />
          </>
        )}
      </Board>
      <Board width={AC.W} height={AC.H} label={`激活函数：${ACT_NAME[own]}（主色），以及另外两种（灰色）`} framed={false}>
        <text className="ffb__tick" x={4} y={AC.Y1 + 6}>激活函数</text>
        <line className="ffb__axis" x1={AC.X0} y1={acY(0)} x2={AC.X1} y2={acY(0)} />
        <line className="ffb__axis" x1={acX(0)} y1={AC.Y0} x2={acX(0)} y2={AC.Y1} />
        <text className="ffb__tick" x={AC.X0} y={acY(0) + 10} textAnchor="middle">−4</text>
        <text className="ffb__tick" x={acX(0) + 3} y={acY(0) + 10}>0</text>
        {ACTS.filter((a) => a !== own).map((a) => (
          <path key={a} className={`ffb__curve ffb__curve--${a}`} d={actPath(a)} />
        ))}
        <path className={`ffb__curve ffb__curve--${own} ffb__curve--own`} d={actPath(own)} />
        <text className="ffb__own" x={AC.X1 + 4} y={acY(1.2)} dominantBaseline="central">
          {ACT_NAME[own]}
        </text>
      </Board>
      <p className="ffb__val">
        {mats.length} 个矩阵 · 隐藏维度 <b data-v="hidden">{HIDDEN[kind]}</b> · 参数 {SUM[kind]} = <b data-v="params">{Number(ffnParams(kind).toFixed(6))}d²</b>
      </p>
    </div>
  );
}
```

Run: `npx vitest run tests/unit/ffn-blocks.test.ts tests/unit/ffn-block.test.tsx`
Expected：`Tests  7 passed (7)`。

- [ ] **Step 5: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- glu-ffn：ReLU FFN 和 SwiGLU FFN 的方框图和激活函数小图（FfnBlock，Compare 面板） ---------- */
.ffb .viz-svg { max-width: 280px; margin: 6px auto 4px; }
.viz-svg .ffb__io, .viz-svg .ffb__shape, .viz-svg .ffb__tick { font-size: 9px; fill: var(--text-2); }
.viz-svg .ffb__act .viz-block__label { font-size: 10px; }
.ffb__mul circle { fill: var(--surface); stroke: var(--viz-muted); stroke-width: 1.2; }
.ffb__mul .ffb__dot { fill: var(--text-2); stroke: none; }
.ffb__axis { stroke: var(--border); stroke-width: 1; }
.ffb__curve { fill: none; stroke: var(--viz-muted); stroke-width: 1; stroke-opacity: 0.7; stroke-linejoin: round; stroke-linecap: round; }
.ffb__curve--own { stroke: var(--accent); stroke-width: 2; stroke-opacity: 1; }
.viz-svg .ffb__own { font-size: 9px; font-weight: 600; fill: var(--accent); }
.ffb__val { margin: 0; font-size: 0.75rem; text-align: center; }
.ffb__val b { color: var(--accent); }
```

- [ ] **Step 6: 确认测试抓得住典型的错误**

每次只做一处改动（`src/lib/ffn-blocks.ts` 里，原文恰好出现一次），跑 `npx vitest run tests/unit/ffn-blocks.test.ts tests/unit/ffn-block.test.tsx`，看完改回去（文件还没提交，不能用 `git checkout` 恢复）：

1. SwiGLU 的 up 那一路还按 $4d$ 算：`{ name: 'W_up', shape: 'd×8d/3', hidden: 8 / 3, hl: 'up' }` 改成 `{ name: 'W_up', shape: 'd×8d/3', hidden: 4, hl: 'up' }`。Expected：`2 failed | 5 passed`（参数量和面积那一条、组件的 SwiGLU 测试）。
2. SiLU 写成了 sigmoid：`  if (a === 'silu') return x / (1 + Math.exp(-x));` 改成 `  if (a === 'silu') return 1 / (1 + Math.exp(-x));`。Expected：`1 failed | 6 passed`（`activation` 的第一条）。

恢复后再跑一次，`Tests  7 passed (7)`。

- [ ] **Step 7: README**

「各知识点的图」那一组，在 `NormDytExplorer` 之后加一条：

原文：

```markdown
  - 主色方块（`tone="accent"` 的 `Block`）上的文字由
```

改成：

```markdown
  - `FfnBlock`（glu-ffn 的 Compare 面板，静态）：`<FfnBlock kind="relu|swiglu" />`，上面是 FFN 的方框图（矩阵方块的面积正比于参数量），下面是 ReLU、GELU、SiLU 的小图，数据和几何在 `src/lib/ffn-blocks.ts`。
  - 主色方块（`tone="accent"` 的 `Block`）上的文字由
```

- [ ] **Step 8: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  303 passed (303)`；`19 page(s) built`（组件还没有页面用到，E2E 不变，这个任务不用跑）。

- [ ] **Step 9: 提交**

```bash
git add src/lib/ffn-blocks.ts src/components/viz/FfnBlock.tsx tests/unit/ffn-blocks.test.ts tests/unit/ffn-block.test.tsx src/styles/viz.css README.md
git commit -m "feat: glu-ffn block diagrams for the ReLU and SwiGLU FFN, with an activation inset"
```

---
### Task 7: glu-ffn 知识点（SwiGLU FFN 解法 + 页面 + E2E）+ 全站检查

**推荐模型：** mid（内容照抄，但最后要跑完整检查、把三个新页面和首页、题库过一遍，并判断问题出在哪个任务）

**Files:**
- Create: `solutions/transformer/glu_ffn.py`、`solutions/transformer/test_glu_ffn.py`
- Create: `tests/e2e/glu-ffn.spec.ts`
- Create: `src/content/topics/transformer/glu-ffn.mdx`
- Modify: `src/data/glossary.ts`（`FFN` 的 topic、`GLU`、`FP8`）、`src/content/topics/transformer/rmsnorm-dyt.mdx`、`gated-attention.mdx`（`related`）、`README.md`

**Interfaces:**
- Consumes：Task 5 的 rmsnorm-dyt 页；4a 的 gated-attention 页（`related` 指向它们）；Task 3 登记的 `FFN`；Task 6 的 `FfnBlock`（联动 key `gate`、`up`、`down`）。
- Produces：
  - `solutions/transformer/glu_ffn.py`：`n_params(params)`、`init_ffn(d, hidden, seed=0) → {W1, W2}`、`init_swiglu(d, hidden, seed=0) → {W_gate, W_up, W_down}`（这三个在 region 外，只给测试用）；`silu(x)`、`ffn(x, W1, W2)`、`swiglu_ffn(x, W_gate, W_up, W_down)`、`swiglu_hidden(d, multiple_of=256, multiplier=1.0) → int`。region `main`，`@step:1`–`@step:3`，1 个 ⚠️、1 个 💡；`swiglu_ffn` 写成 gate、up、down 三行，行尾分别是 `# @hl:gate`、`# @hl:up`、`# @hl:down`（ReLU FFN 那一行同时用到 $W_1$、$W_2$，不写 `@hl`）。
  - 页面 `/transformer/glu-ffn/`，章节 直觉 / 图示 / 推导 / 手撕，4 道题：`glu-ffn-role`（概念）、`glu-ffn-swiglu-vs-relu`（对比）、`glu-ffn-hidden-dim`（计算）、`glu-ffn-code`（手撕）；10 篇 arXiv 论文；`related: [rmsnorm-dyt, gated-attention]`。
  - 最终状态：首页 transformer 卡片「7 个知识点 · 37 题」，coding 卡片「10 个知识点 · 14 题」；题库 63 道题：概念 22、对比 12、计算 13、开放 7、手撕 9（都由 `samples.spec.ts` 从内容文件算出来检查）。

- [ ] **Step 1: 写失败的 pytest**

`solutions/transformer/test_glu_ffn.py`：

```python
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from glu_ffn import ffn, init_ffn, init_swiglu, n_params, silu, swiglu_ffn, swiglu_hidden


def rand(*shape, seed=0):
    return np.random.default_rng(seed).standard_normal(shape)


def test_silu_is_x_times_sigmoid():
    x = np.linspace(-6.0, 6.0, 25)
    np.testing.assert_allclose(silu(x), F.silu(torch.from_numpy(x)).numpy(), rtol=1e-12, atol=1e-15)
    # 不是单调的：最小值约 −0.278，在 x ≈ −1.278 处
    assert silu(np.array(-1.278)) == pytest.approx(-0.2785, abs=1e-4)


def test_relu_ffn_matches_pytorch():
    p = init_ffn(16, 64, seed=5)
    x = rand(3, 16, seed=6)
    t = torch.from_numpy
    np.testing.assert_allclose(ffn(x, **p), (F.relu(t(x) @ t(p["W1"])) @ t(p["W2"])).numpy(), rtol=1e-12, atol=1e-14)


def test_swiglu_matches_a_pytorch_reference_with_named_weights():
    # 参考实现照 Hugging Face 的 LlamaMLP 写：down(silu(gate(x)) * up(x))。gate 和 up 换位置，结果就不一样
    d, h = 16, 48
    p = init_swiglu(d, h, seed=1)
    x = rand(2, 5, d, seed=2)
    t = torch.from_numpy
    ref = (F.silu(t(x) @ t(p["W_gate"])) * (t(x) @ t(p["W_up"]))) @ t(p["W_down"])
    np.testing.assert_allclose(swiglu_ffn(x, **p), ref.numpy(), rtol=1e-10, atol=1e-12)
    swapped = (F.silu(t(x) @ t(p["W_up"])) * (t(x) @ t(p["W_gate"]))) @ t(p["W_down"])
    assert not np.allclose(swapped.numpy(), ref.numpy(), atol=1e-3)


@pytest.mark.parametrize("kind", ["relu", "swiglu"])
def test_each_token_is_processed_independently(kind):
    # FFN 逐 token 计算，不在 token 之间混合信息：单独算某一行，结果一样
    p = init_swiglu(16, 48, seed=3) if kind == "swiglu" else init_ffn(16, 64, seed=3)
    f = swiglu_ffn if kind == "swiglu" else ffn
    x = rand(6, 16, seed=4)
    y = f(x, **p)
    for i in range(len(x)):
        np.testing.assert_allclose(f(x[i : i + 1], **p)[0], y[i], rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize(
    "d,multiple_of,multiplier,expected",
    [
        (768, 1, 1.0, 2048),  # 8·768/3 正好是整数：GLU Variants 论文里 T5 base 的 d_ff 从 3072 改成 2048
        (4096, 256, 1.0, 11008),  # Llama 2 7B
        (4096, 1024, 1.3, 14336),  # Llama 3 8B
        (8192, 4096, 1.3, 28672),  # Llama 2 70B
    ],
)
def test_hidden_dim_follows_the_llama_recipe(d, multiple_of, multiplier, expected):
    assert swiglu_hidden(d, multiple_of, multiplier) == expected


def test_two_thirds_hidden_matches_a_4d_ffn_in_params_and_flops():
    # 3 个 d × 8d/3 的矩阵 = 2 个 d × 4d 的矩阵 = 8d² 个参数；每个 token 的矩阵乘 FLOPs 都是 2 × 参数量，所以也相等
    d = 768
    glu, plain = init_swiglu(d, swiglu_hidden(d, multiple_of=1)), init_ffn(d, 4 * d)
    assert n_params(glu) == n_params(plain) == 8 * d * d
    # Llama 2 7B 取整到 256 的倍数：3 × 4096 × 11008 比 8 × 4096² 只多 0.78%
    assert 3 * 4096 * swiglu_hidden(4096) / (8 * 4096 * 4096) == pytest.approx(1.0078, abs=1e-4)
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/transformer/test_glu_ffn.py`
Expected：收集阶段报错 `ModuleNotFoundError: No module named 'glu_ffn'`（`1 error`）。

- [ ] **Step 3: 实现**

`solutions/transformer/glu_ffn.py`：

```python
"""Transformer 的 FFN：标准的两层 FFN 和 SwiGLU FFN（NumPy），以及 Llama 取隐藏维度的规则。"""

import numpy as np


def n_params(params):
    return sum(w.size for w in params.values())


def init_ffn(d, hidden, seed=0):
    rng = np.random.default_rng(seed)
    return {"W1": rng.standard_normal((d, hidden)) / np.sqrt(d), "W2": rng.standard_normal((hidden, d)) / np.sqrt(hidden)}


def init_swiglu(d, hidden, seed=0):
    rng = np.random.default_rng(seed)
    w = lambda m, n: rng.standard_normal((m, n)) / np.sqrt(m)
    return {"W_gate": w(d, hidden), "W_up": w(d, hidden), "W_down": w(hidden, d)}


# @region:main
def silu(x):
    # SiLU（也叫 Swish）：x · σ(x)
    return x / (1.0 + np.exp(-x))


def ffn(x, W1, W2):
    # @step:1 标准 FFN：升到 4d，过激活函数，再降回 d；每个 token 单独算
    return np.maximum(x @ W1, 0.0) @ W2  # W1: (d, 4d)，W2: (4d, d)


def swiglu_ffn(x, W_gate, W_up, W_down):
    # @step:2 SwiGLU：两路投影，一路过 SiLU 当「门」，逐元素相乘后再降维
    # ⚠️ SiLU 只作用在 gate 那一路。从零训练时两路对称，写反了只是换个名字；加载 Llama 的权重时就全错了，测试也会失败
    gate = silu(x @ W_gate)  # (..., hidden) @hl:gate
    up = x @ W_up  # (..., hidden) @hl:up
    return (gate * up) @ W_down  # W_gate, W_up: (d, hidden)，W_down: (hidden, d) @hl:down


def swiglu_hidden(d, multiple_of=256, multiplier=1.0):
    # @step:3 隐藏维度：先取 4d 的 2/3，让 3 个矩阵的参数量等于标准 FFN 的 2 个，再向上取整到 multiple_of 的倍数
    # 💡 Llama 2 7B：8 × 4096 / 3 = 10922.7，截断成 10922，再向上取整到 256 的倍数是 11008；Llama 3 8B 再乘 1.3、取整到 1024 的倍数，得到 14336
    hidden = int(2 * (4 * d) / 3)
    hidden = int(multiplier * hidden)
    return multiple_of * ((hidden + multiple_of - 1) // multiple_of)
# @endregion
```

Run: `npm run test:py -- solutions/transformer/test_glu_ffn.py`
Expected：`10 passed`。

- [ ] **Step 4: 确认测试抓得住典型的错误**

每次只做一处改动，跑 `npm run test:py -- solutions/transformer/test_glu_ffn.py`，看完改回去：

1. gate 和 up 写反（SiLU 放到了 up 那一路；这一条要改两行）：`    gate = silu(x @ W_gate)` 改成 `    gate = x @ W_gate`，`    up = x @ W_up` 改成 `    up = silu(x @ W_up)`。Expected：`1 failed, 9 passed`（`test_swiglu_matches_a_pytorch_reference_with_named_weights`）。逐 token 的测试仍然通过：写反的 SwiGLU 也是逐 token 的，只有带名字的参考实现能发现。
2. 隐藏维度直接用 $4d$：`    hidden = int(2 * (4 * d) / 3)` 改成 `    hidden = 4 * d`。Expected：`5 failed, 5 passed`（4 组隐藏维度和参数量那一条）。
3. 向下取整：`    return multiple_of * ((hidden + multiple_of - 1) // multiple_of)` 改成 `    return multiple_of * (hidden // multiple_of)`。Expected：`4 failed, 6 passed`（Llama 的 3 组和参数量那一条；$d = 768$、`multiple_of = 1` 那组不受影响）。
4. SiLU 写成 sigmoid：`    return x / (1.0 + np.exp(-x))` 改成 `    return 1.0 / (1.0 + np.exp(-x))`。Expected：`2 failed, 8 passed`（`test_silu_is_x_times_sigmoid`、`test_swiglu_matches_a_pytorch_reference_with_named_weights`）。

全部改回后再跑一次，`10 passed`。

- [ ] **Step 5: 写失败的 E2E**

`tests/e2e/glu-ffn.spec.ts`：

```ts
import { expect, test } from '@playwright/test';
import { expectFiguresFit, point } from './viz-helpers';

const URL = 'transformer/glu-ffn/';
const CODE = 'figure.ac';

test('the implementation shows the ReLU FFN, the SwiGLU FFN and the hidden-size rule in three steps', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/transformer/glu_ffn.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def silu(x):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(4);
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__code')).not.toContainText('init_swiglu');
  // gate、up、down 三行和图示联动；对比题链回图示
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
});

test('ReLU FFN and SwiGLU FFN: hidden size 4d versus 8d/3, both 8d² parameters', async ({ page }) => {
  await page.goto(URL);
  const fig = page.locator('figure.cmp');
  await expect(fig.locator('.cmp__name')).toHaveText(['ReLU FFN', 'SwiGLU FFN']);
  await expect(fig.locator('.cmp__from')).toHaveText(['加一路门']);
  await expect(fig.locator('thead th.cmp__key')).toHaveText('隐藏维度');
  const relu = fig.locator('[data-cmp-panel="ReLU FFN"]');
  const glu = fig.locator('[data-cmp-panel="SwiGLU FFN"]');
  await expect(relu.locator('.ffb__mat')).toHaveCount(2);
  await expect(glu.locator('.ffb__mat')).toHaveCount(3);
  await expect(relu.locator('[data-v="hidden"]')).toHaveText('4d');
  await expect(glu.locator('[data-v="hidden"]')).toHaveText('8d/3');
  for (const panel of [relu, glu]) await expect(panel.locator('[data-v="params"]')).toHaveText('8d²');
  // 只有 SwiGLU 有门：W_gate 和 SiLU
  await expect(relu.locator('[data-hl="gate"]')).toHaveCount(0);
  await expect(glu.locator('[data-hl="gate"]')).toHaveCount(2);
  await expect(relu.locator('.ffb__curve--own.ffb__curve--relu')).toHaveCount(1);
  await expect(glu.locator('.ffb__curve--own.ffb__curve--silu')).toHaveCount(1);
});

test('the gate column and the gate, up and down lines of the code light up the matching blocks', async ({ page }, info) => {
  await page.goto(URL);
  const mobile = info.project.name === 'mobile';
  const code = page.locator('figure.ac');
  await point(page.locator('figure.cmp tbody td[data-hl="gate"]').first(), mobile);
  await expect(page.locator('.ffb [data-hl-on]')).toHaveCount(2);
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveCount(2);
  await expect(code.locator('.ac__ln[data-hl-on]')).toHaveCount(1);
  // up、down：两边的升维矩阵、降维矩阵各一个，加上代码行
  for (const key of ['up', 'down']) {
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator(`.ffb__mat--${key}[data-hl-on]`), key).toHaveCount(2);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(3);
  }
});

test('test mode hides the hidden-size rule until revealed', async ({ page }) => {
  await page.goto(URL);
  const step3 = page.locator(`${CODE} .ac__seg[data-step="3"]`);
  const reveal3 = page.locator(`${CODE} [data-ac-reveal][aria-controls$="-s3"]`);
  await page.getByRole('button', { name: '自测' }).click();
  await expect(step3).toBeHidden();
  await expect(reveal3).toHaveText('第 3 步：隐藏维度：先取 4d 的 2/3，让 3 个矩阵的参数量等于标准 FFN 的 2 个，再向上取整到 multiple_of 的倍数 · 点击显示');
  await reveal3.click();
  await expect(step3).toBeVisible();
  await expect(step3).toContainText('multiple_of * ((hidden + multiple_of - 1) // multiple_of)');
});

test('FFN and GLU point to this page from elsewhere, but not from here', async ({ page }) => {
  await page.goto(URL);
  for (const id of ['#gl-ffn', '#gl-glu']) {
    await expect(page.locator(id)).toHaveCount(1);
    await expect(page.locator(`${id} .gl-pop__link`)).toHaveCount(0);
  }
  await page.goto('transformer/norm-placement/');
  await expect(page.locator('#gl-ffn .gl-pop__link')).toHaveAttribute('href', /\/transformer\/glu-ffn\/$/);
});

test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});
```

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/glu-ffn.spec.ts`
Expected：`12 failed`。

- [ ] **Step 6: 缩写：`FFN` 的 topic、`GLU`、`FP8`**

`src/data/glossary.ts`，两处。

（1）原文：

```ts
      desc: 'Transformer 每层里逐 token 计算的两层 MLP：升维、过激活函数、再降维；现在多用 SwiGLU 这类门控变体。',
    },
```

改成：

```ts
      desc: 'Transformer 每层里逐 token 计算的两层 MLP：升维、过激活函数、再降维；现在多用 SwiGLU 这类门控变体。',
      topic: 'glu-ffn',
    },
    {
      term: 'GLU',
      full: 'Gated Linear Unit',
      zh: '门控线性单元',
      desc: '两路线性投影逐元素相乘，其中一路先过 sigmoid 当门。SwiGLU、GeGLU 把 sigmoid 换成 SiLU、GELU，用在 FFN 里。',
      topic: 'glu-ffn',
    },
```

（2）原文：

```ts
      desc: '1 位符号、5 位指数、10 位尾数。动态范围比 BF16 小，混合精度训练时通常要配合 loss scaling。',
    },
```

改成：

```ts
      desc: '1 位符号、5 位指数、10 位尾数。动态范围比 BF16 小，混合精度训练时通常要配合 loss scaling。',
    },
    {
      term: 'FP8',
      full: '8-bit floating point',
      zh: '8 位浮点数',
      desc: '常用两种格式：4 位指数加 3 位尾数，5 位指数加 2 位尾数（都另有 1 位符号）。动态范围很窄，用来训练时对激活里的离群值格外敏感。',
    },
```

- [ ] **Step 7: 写页面**

`src/content/topics/transformer/glu-ffn.mdx`：

````mdx
---
title: FFN 与 GLU 变体（SwiGLU）
module: transformer
order: 7
summary: FFN 是每层里逐 token 计算的两层 MLP，占了每层大部分参数；SwiGLU 把激活函数换成门：一路过 SiLU 当门，和另一路逐元素相乘。它多一个矩阵，隐藏维度取 8d/3，参数量和计算量都不变，质量更好
keyPoints:
  - 标准 FFN：$\mathrm{FFN}(x) = \max(0, xW_1)\,W_2$，$W_1 \in \mathbb R^{d\times 4d}$；每个 token 单独算，位置之间不交互。attention 的 4 个投影共 $4d^2$，FFN 是 $8d^2$，占每层参数的 2/3
  - GLU（1612.08083）：$(xW)\odot\sigma(xV)$，一路是内容，一路过 sigmoid 当门；SwiGLU 把 sigmoid 换成 SiLU：$\big(\mathrm{SiLU}(xW_{\text{gate}})\odot xW_{\text{up}}\big)\,W_{\text{down}}$
  - 三个矩阵，所以隐藏维度取 $\frac23\cdot 4d = \frac{8d}{3}$：参数量 $3\cdot d\cdot\frac{8d}{3} = 8d^2$，和 $4d$ 的标准 FFN 一样，每个 token 的矩阵乘法 FLOPs 也一样
  - 2002.05202（T5 base，$d = 768$，隐藏维度 3072 → 2048）：524,288 步后 log-perplexity ReLU 1.677、GELU 1.679、SwiGLU 1.636、GeGLU 1.633；两路都不加非线性的 Bilinear 也有 1.648。论文不给解释
  - Llama 的取整：先取 $\lfloor 8d/3\rfloor$，可选地乘一个系数，再向上取整到 256、1024 这类整数的倍数。Llama 2 7B 得到 11008；Llama 3 8B 乘 1.3（用 GQA 省下的参数补给 FFN），得到 14336，FFN 参数是 $4d$ 标准 FFN 的 1.31 倍
stats:
  - { value: "1.677 → 1.636", label: "T5 base 上 ReLU FFN 换成 SwiGLU FFN 的 log-perplexity（524,288 步，参数和计算量相同）" }
  - { value: "8d²", label: "隐藏维度取 8d/3 时 SwiGLU FFN 的参数量，等于 4d 的标准 FFN" }
  - { value: "11008 / 14336", label: "Llama 2 7B / Llama 3 8B 的 FFN 隐藏维度（d = 4096）" }
questions:
  - id: glu-ffn-role
    type: 概念
    q: Transformer 里的 FFN 做什么？为什么说它占了大部分参数？
    a: |
      **结构。** $\mathrm{FFN}(x) = \phi(xW_1 + b_1)\,W_2 + b_2$。原始 Transformer 用 ReLU，$d = 512$、隐藏维度 2048（4 倍）。同一组权重作用在每个位置上，位置之间不交互：token 之间的信息交换全靠 attention，FFN 只对每个 token 自己的向量做变换。

      **参数。** attention 的 $W_Q$、$W_K$、$W_V$、$W_O$ 共 $4d^2$；FFN 是 $2\cdot d\cdot 4d = 8d^2$，忽略偏置和 norm 时占每层的 2/3。
      - Llama 2 7B（$d = 4096$，32 个 head，没有 GQA）：每层 attention 67.1M、FFN 135.3M，FFN 占 66.8%；
      - Llama 3 8B（$d = 4096$，8 个 KV head，FFN 隐藏维度 14336）：attention 只有 $2.5d^2 \approx 41.9$M，FFN 是 $10.5d^2 \approx 176.2$M，占约 80.8%。

      **它在做什么。** Geva et al.（2012.14913）把 FFN 看成 key-value 记忆：$W_1$ 的每一列是一个 key，和输入的内积决定这个单元激活多少；$W_2$ 对应的那一行是 value，按激活加权写回残差流。他们发现 key 对应训练文本里人能看懂的模式，浅层多是表层模式，深层更偏语义；value 投到词表上时，概率集中在这些模式之后最可能出现的 token 上（深层尤其明显）。一层 FFN 的输出是许多记忆的组合，再经残差连接在后面各层逐步修正。

      追问：MoE 换掉的是哪一部分？就是 FFN：把一个 FFN 换成多个 expert（现在一般也是 SwiGLU），每个 token 只路由到其中几个，总参数变大，每个 token 的计算量基本不变。
  - id: glu-ffn-swiglu-vs-relu
    type: 对比
    q: GLU、SwiGLU 是什么？和 ReLU FFN 相比好在哪里，证据有多强？
    a: |
      **定义。** GLU 出自门控卷积语言模型（1612.08083）：$\mathrm{GLU}(x) = (xW + b)\odot\sigma(xV + c)$，一路是内容，另一路过 sigmoid 当门，逐元素相乘。Shazeer（2002.05202）把它放进 FFN，并试了不同的门函数：

      $$\mathrm{FFN}_{\mathrm{SwiGLU}}(x) = \big(\mathrm{Swish}_1(xW)\odot xV\big)\,W_2, \qquad \mathrm{Swish}_1(z) = z\,\sigma(z) = \mathrm{SiLU}(z)$$

      门函数换成 sigmoid、ReLU、GELU、恒等，分别叫 GLU、ReGLU、GeGLU、Bilinear。

      **比较是公平的。** GLU 变体有三个矩阵，隐藏维度从 3072 降到 2048，参数量和计算量与 ReLU FFN 相同。T5 base（编码器、解码器各 12 层，$d = 768$），在 C4 上做 span-filling 预训练，留出集上的 log-perplexity（越低越好）：
      - 524,288 步：ReLU 1.677，GELU 1.679，Swish 1.683，GLU 1.663，Bilinear 1.648，ReGLU 1.645，SwiGLU 1.636，GeGLU 1.633；
      - 65,536 步（每种结构训 4 次）：ReLU 1.997，SwiGLU 1.944，GeGLU 1.942，跨运行的标准差在 0.003 到 0.010 之间。所以 SwiGLU 和 GeGLU 分不出高下，但都明显好于 ReLU；
      - 下游微调：作者说结果有噪声，多数任务上 GLU 变体最好。

      **为什么好。** 论文的原话是 "We offer no explanation as to why these architectures seem to work; we attribute their success, as all else, to divine benevolence." 下面几点是常见的解释，不是定论：
      - **相乘本身。** 两路线性投影逐元素相乘，输出含 $x$ 的二次项，一个隐藏单元能表达「两个特征同时出现」。证据：完全不加非线性的 Bilinear（1.648）也好于 ReLU（1.677）；ReLU、GELU、Swish 换成门控形式之后都有提升（1.645、1.633、1.636）；
      - **门随输入变化。** 每个 token 自己决定每个隐藏单元放多少，类似 gated attention 在 head 上做的事（见「Gated attention 与 attention sink」那一页）；
      - **平滑。** SiLU 在负半轴有小的非零值和梯度，ReLU 在那里梯度恒为 0。

      **代价。** 多一个矩阵乘法的 kernel 调用（总 FLOPs 不变）；不重算的话，反向要存 gate、up 两路的投影（各 $8d/3$ 维），比 ReLU FFN 的一份 $4d$ 多三分之一。稳定性上也有新问题：Fishman et al.（2409.12517）在长达 2T token 的 FP8 训练里发现，SwiGLU 会在长时间训练后放大离群值，作者把它和训练中 SwiGLU 权重逐渐对齐的过程联系起来，提出了不改变函数的 Smooth-SwiGLU；2604.23434 把 Llama 上 DyT 训练的崩溃定位到 SwiGLU 的门。
  - id: glu-ffn-hidden-dim
    type: 计算
    q: SwiGLU FFN 的隐藏维度为什么取 $8d/3$？算出 Llama 2 7B 和 Llama 3 8B 的 FFN 隐藏维度，以及每层 FFN 的参数量。
    a: |
      **参数相等。** 标准 FFN 有两个矩阵，$2\cdot d\cdot 4d = 8d^2$；SwiGLU 有三个，$3\cdot d\cdot h$。令两者相等，$h = 8d/3$。每个 token 的矩阵乘法 FLOPs 是参数量的 2 倍，所以计算量也相等；SiLU 和逐元素乘法只有 $O(h)$，相对 $O(dh)$ 可以忽略。

      **Llama 的取整规则**（Meta 公开的 Llama 代码，隐藏维度先按 $4d$ 传入）：
      1. $h = \lfloor 2\cdot 4d / 3\rfloor$；
      2. 如果配置了 `ffn_dim_multiplier`，$h = \lfloor m\cdot h\rfloor$；
      3. 向上取整到 `multiple_of` 的倍数，让矩阵的形状对硬件友好。

      **Llama 2 7B**（$d = 4096$，`multiple_of` 为 256）：$8\times4096/3 = 10922.7$，取整得 10922；$10922/256 = 42.7$，向上取整到 43，$43\times256 = 11008$。每层 FFN 的参数 $3\times4096\times11008 \approx 135.3$M，是 $8d^2 \approx 134.2$M 的 1.0078 倍。

      **Llama 3 8B**（$d = 4096$，`multiple_of` 为 1024，系数 1.3）：$10922\times1.3 = 14198.6$，取整得 14198；$14198/1024 = 13.9$，向上取整到 14，$14\times1024 = 14336$。FFN 参数 $3\times4096\times14336 \approx 176.2$M，是 $8d^2$ 的 1.3125 倍。

      **Llama 2 70B**（$d = 8192$，`multiple_of` 为 4096，系数 1.3）：$\lfloor 8\times8192/3\rfloor = 21845$，乘 1.3 取整得 28398，向上取整到 4096 的倍数是 $7\times4096 = 28672$。

      追问 1：向下取整会怎样？Llama 2 7B 会得到 $42\times256 = 10752$，和发布的权重形状对不上，加载时直接报错。

      追问 2：为什么 Llama 3 8B 的 FFN 比「参数相等」的 $8d/3$ 宽？1.3 来自 GQA。Llama 2 论文（2307.09288）的附录 A.2.1 在 30B 模型、150B token 上比较 MHA、MQA 和 GQA：为了让总参数量接近，用加宽 FFN 来补偿 attention 少掉的参数，MQA 乘 1.33，GQA 乘 1.3。Llama 2 70B，以及 Llama 3 的 8B 和 70B，配置里都是 GQA 加系数 1.3。具体到 Llama 3 8B（32 个 query head、8 个 KV head），K、V 投影各只有 $d\times d/4$，每层 attention 从 $4d^2$ 降到 $2.5d^2$，FFN 是 $3\times3.5\,d^2 = 10.5d^2$，每层共 $13d^2$，比 MHA 加 $8d^2$ FFN 的 $12d^2$ 还多约 8%：系数加上向上取整，补得略多。

      追问 3：PaLM 也用 SwiGLU，为什么 LLaMA 特意说取 $\frac23\cdot 4d$？LLaMA 论文（2302.13971）的原话是 "a dimension of $\frac23 4d$ instead of $4d$ as in PaLM"。PaLM 用了 SwiGLU 但隐藏维度保留 $4d$，FFN 的参数是 $12d^2$，比标准 FFN 多一半；LLaMA 回到参数相等的取法。
  - id: glu-ffn-code
    type: 手撕
    q: 手写 SwiGLU FFN，并说明怎样确认你没有把 gate 和 up 写反。
    a: |
      ```python
      def silu(x):
          return x / (1.0 + np.exp(-x))        # x · sigmoid(x)

      def swiglu_ffn(x, W_gate, W_up, W_down):
          # W_gate, W_up: (d, h)；W_down: (h, d)
          return (silu(x @ W_gate) * (x @ W_up)) @ W_down
      ```

      **gate 和 up 写反。** 从零训练时其实没关系：两路是对称的，写反只是换了名字。但加载别人的权重就全错了：Meta 的 Llama 代码里 `w1` 是 gate、`w3` 是 up、`w2` 是 down，Hugging Face 的实现叫 `gate_proj`、`up_proj`、`down_proj`。随机权重上跑一遍看不出问题（输出的形状、尺度都正常），所以测试要用带名字的权重，和独立写的参考实现逐元素比，并确认两路换位置后输出确实不同。

      **其他常见错误：**
      1. 隐藏维度直接用 $4d$：参数量变成 $12d^2$，是标准 FFN 的 1.5 倍，再和 ReLU FFN 比就不公平了；
      2. 取整方向错：向下取整到 `multiple_of` 的倍数，权重形状对不上；
      3. 把 SiLU 写成 sigmoid：就成了原始的 GLU，函数变了，在 2002.05202 的比较里也更差（1.663 对 1.636）。

      本页「手撕」一节的实现和测试覆盖了这些情形，还检查了隐藏维度为 $8d/3$ 时参数量恰好等于 $4d$ 的标准 FFN。
related: [rmsnorm-dyt, gated-attention]
papers:
  - { title: "Language Modeling with Gated Convolutional Networks", arxiv: "1612.08083", year: 2016 }
  - { title: "Attention Is All You Need", arxiv: "1706.03762", year: 2017 }
  - { title: "GLU Variants Improve Transformer", arxiv: "2002.05202", year: 2020 }
  - { title: "Transformer Feed-Forward Layers Are Key-Value Memories", arxiv: "2012.14913", year: 2020 }
  - { title: "PaLM: Scaling Language Modeling with Pathways", arxiv: "2204.02311", year: 2022 }
  - { title: "LLaMA: Open and Efficient Foundation Language Models", arxiv: "2302.13971", year: 2023 }
  - { title: "Llama 2: Open Foundation and Fine-Tuned Chat Models", arxiv: "2307.09288", year: 2023 }
  - { title: "The Llama 3 Herd of Models", arxiv: "2407.21783", year: 2024 }
  - { title: "Scaling FP8 training to trillion-token LLMs", arxiv: "2409.12517", year: 2024 }
  - { title: "When Does Removing LayerNorm Help? Activation Bounding as a Regime-Dependent Implicit Regularizer", arxiv: "2604.23434", year: 2026 }
reviewed: false
updated: 2026-12-15
---
import Callout from '@/components/content/Callout.astro';
import Compare from '@/components/compare/Compare.astro';
import ComparePanel from '@/components/compare/ComparePanel.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import FfnBlock from '@/components/viz/FfnBlock';

## 直觉

FFN 可以看成一大排「探测器」：$W_1$ 的每一列和当前 token 的向量做内积，看某个模式有没有出现；激活函数决定这个探测器亮多少；$W_2$ 的对应行是它要写回残差流的内容。

GLU 把「亮多少」交给另一路投影来决定：一路算内容（up），一路过 SiLU 算门（gate），两者逐元素相乘。门由输入决定，每个 token、每个隐藏单元各不相同。

多了一路投影，就多一个 $d\times h$ 的矩阵。把隐藏维度从 $4d$ 缩到 $8d/3$，三个矩阵的总参数和原来两个一样。

<mark>SwiGLU 的收益不来自更多参数：隐藏维度缩到 $8d/3$ 之后，参数量和计算量都和 $4d$ 的 ReLU FFN 一样。</mark>

## 图示

<Compare
  label="ReLU FFN 和 SwiGLU FFN：矩阵的形状和参数量"
  legend={[
    { tone: 'accent', label: '门（gate）' },
    { tone: 'muted', label: '线性投影' },
  ]}
  legendNote="方块的宽度正比于隐藏维度、高度正比于 d，面积就正比于参数量；下方小图里主色是本结构的激活函数，灰色是另外两种"
  corner="结构"
  mobile="stack"
  columns={[
    { label: '隐藏维度', key: true },
    { label: '矩阵' },
    { label: '参数量' },
    { label: '门', hl: 'gate' },
    { label: '代表' },
  ]}
  rows={[
    { name: 'ReLU FFN', cells: ['$4d$', '$W_1$、$W_2$', '$2 \\cdot 4d^2 = 8d^2$', '无', '原始 Transformer、T5'] },
    { name: 'SwiGLU FFN', cells: ['$8d/3$', '$W_{\\text{gate}}$、$W_{\\text{up}}$、$W_{\\text{down}}$', '$3 \\cdot 8d^2/3 = 8d^2$', '$\\mathrm{SiLU}(xW_{\\text{gate}})$', 'Llama、Mistral、Qwen'] },
  ]}
>
  <ComparePanel name="ReLU FFN" note="升维、过 ReLU、再降维">
    <FfnBlock kind="relu" />
  </ComparePanel>
  <ComparePanel name="SwiGLU FFN" note="一路过 SiLU 当门，和另一路逐元素相乘" from="加一路门">
    <FfnBlock kind="swiglu" />
  </ComparePanel>
  <Fragment slot="caption">

每个矩阵画成一个方块：宽度正比于隐藏维度，高度正比于 $d$，面积就正比于参数量。ReLU FFN 是两个 $d \times 4d$ 大小的方块；SwiGLU FFN 多一路门，三个方块各缩到 $d \times 8d/3$，总面积不变，都是 $8d^2$。gate 那一路过 SiLU，再和 up 那一路逐元素相乘（⊙），最后由 $W_{\text{down}}$ 降回 $d$ 维。下面的小图是激活函数：ReLU 在负半轴恒为 0；SiLU 在那里有一段小的负值，最低约 −0.28（在 $x \approx -1.28$ 处）；GELU 的负值更浅。电脑上把鼠标移到表格的「门」一列或「手撕」里带琥珀色竖线的代码行上（手机上点一下），图里对应的方块会一起高亮：gate 那一行对应 $W_{\text{gate}}$ 和 SiLU，up 那一行对应两边的升维矩阵（$W_1$ 和 $W_{\text{up}}$），最后一行对应两边的降维矩阵（$W_2$ 和 $W_{\text{down}}$）。

  </Fragment>
</Compare>

## 推导

**几种 FFN。** 省略偏置：

$$
\begin{aligned}
\text{ReLU FFN:}&\quad y = \max(0,\, xW_1)\,W_2\\
\text{GLU 家族:}&\quad y = \big(\phi(xW_{\text{gate}})\odot xW_{\text{up}}\big)\,W_{\text{down}}
\end{aligned}
$$

$\phi$ 取 sigmoid、ReLU、GELU、SiLU、恒等，分别是 GLU、ReGLU、GeGLU、SwiGLU、Bilinear。

**参数量和计算量。** 标准 FFN $2\cdot d\cdot 4d = 8d^2$；GLU 家族 $3\cdot d\cdot h$。取 $h = 8d/3$ 两者相等。每个 token 的前向矩阵乘法 FLOPs 是 $2\times$ 参数量，也相等。

**SwiGLU 的反向。** 记 $a = xW_{\text{gate}}$，$b = xW_{\text{up}}$，$h = \mathrm{SiLU}(a)\odot b$，$y = hW_{\text{down}}$。$\mathrm{SiLU}(a) = a\,\sigma(a)$ 的导数是

$$
\mathrm{SiLU}'(a) = \sigma(a) + a\,\sigma(a)\big(1 - \sigma(a)\big) = \sigma(a)\big(1 + a(1 - \sigma(a))\big)
$$

于是

$$
dh = dy\,W_{\text{down}}^\top, \qquad db = dh\odot\mathrm{SiLU}(a), \qquad da = dh\odot b\odot\mathrm{SiLU}'(a)
$$

两路互相给对方当梯度的系数：门接近 0 的单元，up 那一路几乎收不到梯度；up 为 0 的单元，门也学不到东西。

**Llama 的隐藏维度。** 先取 $\lfloor 8d/3\rfloor$，乘可选的系数 $m$，再向上取整到 `multiple_of` 的倍数：

$$
h = \text{multiple\_of}\cdot\Big\lceil \frac{\lfloor m\cdot\lfloor 8d/3\rfloor\rfloor}{\text{multiple\_of}} \Big\rceil
$$

$d = 4096$ 时，`multiple_of` 取 256、$m = 1$ 得 11008（Llama 2 7B）；`multiple_of` 取 1024、$m = 1.3$ 得 14336（Llama 3 8B）。

<Callout type="warn">
gate 和 up 写反，在随机权重上看不出任何问题，从零训练也照样收敛（两路对称，只是名字换了）；加载 Llama 的权重时输出就全错了。测试要用带名字的权重和独立写的参考实现比，而不是只检查形状。
</Callout>

## 手撕

标准 FFN、SwiGLU FFN 和 Llama 取隐藏维度的规则，NumPy。测试（同目录的 `test_glu_ffn.py`）检查：

- SiLU、ReLU FFN、SwiGLU FFN 都和 PyTorch 的参考实现一致，gate 和 up 换位置后输出不同；
- 每个 token 单独计算：改一个 token 的输入，别的 token 的输出不变；
- 隐藏维度和公开的配置一致：$d = 768$ 得 2048，Llama 2 7B 得 11008，Llama 3 8B 得 14336，Llama 2 70B 得 28672；
- 隐藏维度取 $8d/3$ 时参数量恰好是 $8d^2$，和 $4d$ 的标准 FFN 相同。

<AnnotatedCode src="transformer/glu_ffn.py" region="main" />
````

- [ ] **Step 8: 把 glu-ffn 加进另外两页的 `related`**

`src/content/topics/transformer/rmsnorm-dyt.mdx`：

原文：

```mdx
related: [norm-placement]
```

改成：

```mdx
related: [norm-placement, glu-ffn]
```

`src/content/topics/transformer/gated-attention.mdx`：

原文：

```mdx
related: [attention-basics, qk-norm]
```

改成：

```mdx
related: [attention-basics, qk-norm, glu-ffn]
```

- [ ] **Step 9: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/glu-ffn.spec.ts`
Expected：`20 page(s) built`；`12 passed`。

- [ ] **Step 10: README**

「手撕代码」一节：

原文：

```markdown
`transformer/rmsnorm_dyt.py`（LayerNorm、RMSNorm、DyT 的前向和反向，NumPy，测试里有中心差分的梯度检查）、
```

改成：

```markdown
`transformer/rmsnorm_dyt.py`（LayerNorm、RMSNorm、DyT 的前向和反向，NumPy，测试里有中心差分的梯度检查）、`transformer/glu_ffn.py`（ReLU FFN、SwiGLU FFN 和 Llama 取隐藏维度的规则，NumPy）、
```

「联动高亮」那一条，在 rmsnorm-dyt 的 key 后面加上本页的：

原文：

```markdown
`tanh`（DyT 那一排）。
```

改成：

```markdown
`tanh`（DyT 那一排）；glu-ffn 的 `gate`（W_gate 和 SiLU）、`up`（两种 FFN 的升维矩阵）、`down`（两种 FFN 的降维矩阵）。
```

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  303 passed (303)`；pytest `94 passed`；`20 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`255 passed`、`11 skipped`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 12: 三个新页面和全站人工过一遍**

`npm run preview`，打开首页 `http://localhost:4399/`：
- transformer 卡片是「7 个知识点 · 37 题」，coding 卡片是「10 个知识点 · 14 题」。
- `/transformer/` 模块页的顺序是 SDPA 与 causal mask → QK-norm 与 attention logit 增长 → MHA / MQA / GQA / MLA → Gated attention 与 attention sink → norm 的位置 → LayerNorm、RMSNorm 与 DyT → FFN 与 GLU 变体（SwiGLU）；rmsnorm-dyt、glu-ffn 标「含手撕」，norm-placement 不标。
- `/coding/` 的「其他模块中的手撕」里多了 rmsnorm-dyt、glu-ffn。
- 打开 glu-ffn 页，1280 宽和 390 宽、亮色和暗色各看一次：章节 01 到 06；图示里 ReLU FFN 是两个宽方块，SwiGLU FFN 是三个窄方块（gate 那一路的 $W_{\text{gate}}$ 和 SiLU 是主色），方块旁边的形状文字、⊙ 和激活函数小图都不出框，390 宽时两个面板上下排；鼠标移到表格的「门」一列（手机上点一下），$W_{\text{gate}}$、SiLU 和 gate 那行代码一起高亮；移到 up、down 两行代码，两个面板的升维、降维矩阵一起高亮；对比题「GLU、SwiGLU 是什么」下方有「↑ 回看图示对比」；推导里带 `multiple_of` 的取整公式在自己的框里横向滚动；`FFN`、`GLU` 的弹框里没有指向本页的链接；norm-placement 页 `FFN` 的弹框现在指向本页。
- 三个新页面底部「相关知识点」的链接都能点通，而且对面的页面也链回来（qk-norm ↔ norm-placement、norm-placement ↔ rmsnorm-dyt、rmsnorm-dyt ↔ glu-ffn、glu-ffn ↔ gated-attention）。
- 题库页（`/quiz/`）：总数 63；按模块筛选 transformer 是 37 道。
- 搜索页（`/search/`）：搜 `Pre-LN`、`RMSNorm`、`SwiGLU`，结果里分别有 norm-placement、rmsnorm-dyt、glu-ffn。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

发现问题时，回到对应的任务修，修完在这个任务里重新跑 Step 11。

- [ ] **Step 13: 提交**

```bash
git add solutions/transformer/glu_ffn.py solutions/transformer/test_glu_ffn.py tests/e2e/glu-ffn.spec.ts src/content/topics/transformer/glu-ffn.mdx src/data/glossary.ts src/content/topics/transformer/rmsnorm-dyt.mdx src/content/topics/transformer/gated-attention.mdx README.md
git commit -m "feat: glu-ffn topic with a SwiGLU FFN solution, tests and E2E; link the norm and FFN topics"
```

---
## Self-review

**1. 需求覆盖**

| 需求 | 在哪里 |
|---|---|
| norm-placement：5 题、`<Compare>` 四种结构（Post-LN、Pre-LN、Sandwich、Peri-LN）、‖h‖ 随深度的示意图、没有手撕 | Task 2（`NormBlock`）、Task 3 |
| rmsnorm-dyt：5 题、一张 Explorable（同一个带离群值的向量过 LayerNorm、RMSNorm、DyT）、手撕 LayerNorm 前向 + 反向、RMSNorm、DyT，按 mlp-backprop 的中心差分做梯度检查 | Task 4（`NormDytExplorer`）、Task 5（`test_backward_matches_finite_differences` 9 组，`rel < 1e-6`） |
| glu-ffn：4 题、`<Compare>` 两个面板（ReLU FFN 和 SwiGLU FFN，面积正比于参数量）、手撕 SwiGLU（隐藏维度 $8d/3$），测试参数量等于 4d FFN | Task 6（`FfnBlock`）、Task 7（`test_two_thirds_hidden_matches_a_4d_ffn_in_params_and_flops`） |
| 每个知识点至少 1 张图（spec §1） | Task 2、4、6；Design decision 5 |
| 测试抓得住：LN 反向漏均值项、ε 在根号外、DyT 梯度漏 α、SwiGLU gate / up 写反 | Task 5 Step 4 的 1、2、3（另有无偏方差、RMS 反向多减均值）；Task 7 Step 4 的 1（另有 4d、向下取整、sigmoid）；图的数据也一样（Task 2、4、6 的 Step 6）；预期的失败数都实际跑过 |
| 反向链接：qk-norm 加 norm-placement；gated-attention 加 glu-ffn；`RMS` 的 topic 是 rmsnorm-dyt | Task 3 Step 4；Task 7 Step 8；Task 5 Step 7 |
| `related` 双向（D17），并且由测试检查 | Design decision 7；Task 1 的 samples 测试 |
| `samples.spec.ts` 每个知识点一个测试 + 章节顺序 | Task 1 |
| 注释标注：`# @step`、⚠️ / 💡 单独一行；有图的页面用 `data-hl` 联动 | 两个解法文件，各有三行 `@hl`；norm-placement 的联动只在图和维度表之间（这一页没有代码），见「联动 key」 |
| 手机上不要有很长的行内代码 | Global Constraints；`smoke.spec.ts` 在每个 Task 的 E2E 全量里检查 390 宽的溢出 |
| 对比题只比图里画的东西 | Design decision 5；三个新页面的 E2E 断言对比题和「回看图示」链接一样多（2、1、1） |
| 研究员面试的深度：推导、追问、具体数字和 arXiv 编号、证据薄时写明规模 | 三个 MDX；「核对过的数字」 |
| 2026-06 以后的事实只来自前沿文件或 arXiv 摘要 | Design decision 9；「核对过的数字」里 2026 年的 5 篇只用摘要 |
| 端口：计划里写 4399 | Global Constraints；每个 E2E 步骤 |

**2. 占位符检查：** 没有 TBD / TODO / 「同 Task N」；每个新文件都给了完整内容（MDX、解法、测试、spec 都是从演练副本里逐字拷出来的），每处修改都给了原文和替换后的文字，原文在执行到那一步时在文件里只出现一次。

**3. 名字和类型一致性：**
- 联动 key：`NormBlock` 的 `Block hl="ln"`、`Arrow hl="skip"`、本结构曲线的 `data-hl="depth"` ↔ 维度表三列的 `hl: 'ln'`、`'skip'`、`'depth'` ↔ README 和 `norm-placement.spec.ts`（`.nb__ln[data-hl-on]` 6 个、`.nb .viz-arrow[data-hl-on]` 9 个、`.nb__curve--own[data-hl-on]` 4 个，表格每列 4 格）。
- 联动 key：`NormDytBars` 的 `data-hl="mean|rms|tanh"` ↔ `rmsnorm_dyt.py` 的三行 `@hl` ↔ README 和 `rmsnorm-dyt.spec.ts`（每个 key 8 根柱子，`mean`、`rms` 另有一条虚线）；`FfnBlock` 的 `hl="gate|up|down"` ↔ `glu_ffn.py` 的三行 `@hl` ↔ 维度表「门」列的 `hl: 'gate'` ↔ README 和 `glu-ffn.spec.ts`（gate 2 个方块，up、down 各 2 个）。
- E2E 用到的类名和文字都来自同一份组件或内容：`.cmp__name`、`.cmp__from`、`[data-cmp-panel]`、`thead th.cmp__key`、`.nb__ln`、`.nb__f`、`.nb__curve--<rule>`、`[data-v="end"]`；`.ac__file`、`.ac__seg[data-step]`、`.ac__mark--warn|ask`、`[data-ac-reveal][aria-controls$="-sN"]` 的文字和解法里 `@step:2`、`@step:3` 的说明逐字一致；`#gl-ln`、`#gl-rms`、`#gl-ffn`、`#gl-glu` 是缩写转小写。
- 解法函数名和测试的 import 一致：`layer_norm`、`layer_norm_backward`、`rms_norm`、`rms_norm_backward`、`dyt`、`dyt_backward`；`ffn`、`silu`、`swiglu_ffn`、`swiglu_hidden`、`init_ffn`、`init_swiglu`、`n_params`。
- 页面引用的数字和单元测试、pytest 锁定的一致：1.00 / 5.00 / 9.92；0.63 / 2.88、1.58 / 0.35、0.72、1.00；2048 / 11008 / 14336 / 28672；$8d^2$ 和 1.0078。
- 测试数量逐任务累加，和 File Structure 里的表一致（Vitest 272 → 303，pytest 68 → 94，页面 17 → 20，E2E 205 → 255 passed，skipped 一直是 11）。

**4. 已知的取舍：**
- Sandwich-LN 和 Peri-LN 两个面板的图完全一样（Design decision 2）。如果以后觉得重复，可以合并成三个面板，但要同时改约定文件、维度表、`norm-placement.spec.ts` 和那道对比题。
- Pre-LN 的指数曲线依赖 $\rho^2 = 0.1$ 这个假设，只表达「训练后可能指数增长」的趋势；真实的增长速度因模型而异。
- rmsnorm-dyt 的图是一个向量的玩具例子，省掉了 $\gamma$、$\beta$、$\varepsilon$；读数（0.41、0.72 等）只说明趋势，不对应真实模型的激活。
- glu-ffn 小图里的 GELU 用 tanh 近似；方块的像素宽度只表达比例（$4d : 8d/3 = 3 : 2$）。
- `swiglu_ffn` 为了三个 `@hl` 从一行拆成三行；`glu-ffn-code` 答案里仍是一行写法，两者等价。
- 章节顺序的检查只看二级标题的文字；正文里如果写了四种以外的 `## ` 标题，测试会报「正文里多了一节」。
- `samples.spec.ts` 的双向检查只读内容文件；页面上实际渲染了哪些链接由同一个测试的另一条断言检查。
