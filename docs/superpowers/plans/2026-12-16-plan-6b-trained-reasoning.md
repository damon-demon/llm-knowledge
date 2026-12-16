# Plan 6b：训练出来的推理：流程、边界与可读性 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 第二阶段第 3 批（reasoning 模块，D24、D25）的第二份计划。6b 写「推理能力是怎么训出来的、训练能走多远、写出来的推理可不可信、推理能不能不写成文字」四个知识点，共 22 题；另外按前沿文件 D 节之后「6b」一条，以及 6a 留下的待办（`batch1-conventions.md` 的「6a 决定」→「给 6b、6c 的待办」），把已有页面里「在 Reasoning 模块展开」「本页不展开」一类的纯文字换成指向新页面的句子，并补齐 `related`。

本计划不登记新缩写。做完以后 reasoning 模块有 8 个知识点、43 道题。约定见 `.superpowers/sdd/batch1-conventions.md`；本计划的决定追加在那里的「6b 决定」一节（计划作者已经先写好了一版，执行时按实际情况更新）。本计划写成后放在 `docs/superpowers/plans/2026-12-16-plan-6b-trained-reasoning.md`。

| 知识点 | order | 图 | 手撕 | 题数 |
|---|---|---|---|---|
| `r1-style-rl`（R1 式 RL：推理模型是怎么训出来的） | 6 | Stepper（`R1Stepper`，6 步）：①底座直接做 RL 得到 R1-Zero；②几千条长 CoT 冷启动 SFT；③推理 RL 加语言一致性；④拒绝采样 + SFT（从 V3-Base 重新训）；⑤全场景 RL（规则奖励 + reward model）；⑥蒸馏给 Qwen、Llama 小模型。每一步写出从哪个模型开始、数据、奖励来源和产出；下面一排四个信号格（答案对错、格式、语言一致性、模型打分） | 可选（做了），纯 Python：拆 `<think>` 标签、格式奖励、语言一致性比例，以及 R1-Zero 和 R1 推理 RL 的两种奖励组合（复用 `rlvr.verify`） | 6 |
| `rl-reasoning-boundary`（RL 能否扩展推理能力：pass@k 之争） | 7 | Explorable（`PassKExplorer`，示意）：12 道题的玩具集合，滑块控制锐化强度 $\lambda$、$k$（对数轴 1 到 1024）、玩具 RL 的两种做法（只锐化已解的题 / 也提升零成功的题）；底座和 RL 之后的 pass@k 曲线、交叉点、$k \to \infty$ 的极限 | 必做，纯 Python：pass@k 的无偏估计（连乘形式）和先估再代入的对照、题目集合上的精确曲线、玩具的锐化和交叉点 | 6 |
| `cot-faithfulness`（CoT 忠实性与可监控性） | 11 | 静态图（`FaithGrid`）：提示实验的 2×2 格子（答案改没改成提示的选项 × CoT 提没提到提示），四格「忠实地受影响」「不忠实：跟随但不提」「提到但没跟随」「未受影响」，下面写出承认率 0.25、按 2505.05410 扣掉随机改答案的 $\alpha = 0.9$ 和归一化后的 0.278 | 可选（做了），纯 Python：承认率、$\alpha$、归一化，以及从逐条记录算这三个数 | 5 |
| `latent-reasoning`（Latent reasoning：连续思维与循环深度） | 12 | Compare（`LatentPanel`，三个面板）：CoT 采样出 token 写回、连续思维把最后一层的隐状态写回、循环深度在同一个位置把同一个循环块走 3 遍；维度表 3 行 × 5 列 | 可选（做了），PyTorch：软 token 的概率加权嵌入（可选只保留前 n 个）、`Coconut` 式的隐状态写回、循环深度的前向（只对最后 $k$ 遍反传） | 5 |

**Architecture:**
- **Task 1、3、5、7 是四张图，各排在用它的知识点之前。**
  - 数据和几何放在 `src/lib/`，是纯函数，用 Vitest 测；组件用 `renderToStaticMarkup` 测。
  - `R1Stepper` 是 Stepper（`client:visible`），画图的是命名导出的纯组件 `R1Figure({ step })`；`PassKExplorer` 是 Explorable（`client:visible`），画图的是 `PassKCurves({ lam, log2k, rescue })`。单元测试直接渲染这两个纯组件，不经过按钮和滑块。
  - `FaithGrid` 是单独成图的静态组件（构建时渲染，不加 `client:` 指令），自己输出 `<figure class="fg">`；`LatentPanel` 是 Compare 面板里的静态组件，按 `kind` 画一个面板。
- **Task 2、4、6、8 各写一个知识点：** 解法和 pytest（`solutions/reasoning/`）、内容（MDX）、E2E，以及已有页面的指向和 `related`。代码里带 `@hl` 的行和图联动。
- **已有页面只改指向和 `related`：** 一共 18 处「原文 / 改成」，都写在用到它的任务里。改的是 6a 的 chain-of-thought、bon-beam-mcts，和第 2 批的 grpo-variants、ppo-dpo-grpo、rlvr、entropy-collapse、rl-scaling、reward-hacking；还有本计划前面的任务写的 r1-style-rl、cot-faithfulness。原文是 6a 或第 2 批写的那些，在末尾「依赖 6a 的原文」一节逐条列出，每条都给了对不上时怎么办。
- **缩写和 `related` 在用到的那个任务里补齐。** 构建检查 `related` 必须双向，所以每个任务把两边一起改。

**Tech Stack:**
- Astro 7.5（static）+ MDX、React 19（`@astrojs/react`）
- Vitest 4（`react-dom/server` 的 `renderToStaticMarkup`）、Playwright
- Python 3.12+ / pytest 9。`r1_style_rl.py`、`rl_reasoning_boundary.py`、`cot_faithfulness.py` 是纯 Python（`re`、`math`）；`latent_reasoning.py` 用 PyTorch（已经是依赖，`train_inference_mismatch.py` 等在用）。`r1_style_rl.py` 从 `rlvr` 导入 `verify(response, gold, one_answer=True)`（5a 的函数，`pytest.ini` 的 `pythonpath = solutions/alignment-rl` 是 6a 加的）。
- 不新增依赖

**相关文档：**
- Spec：`docs/superpowers/specs/2026-12-14-llm-interview-review-site-design.md`。主要看 §5.2 头部字段、§5.3 手撕代码、§7.2 交互组件（Stepper、Explorable）、§7.3 对比规则、§7.4 联动、§9 准确性、§10 质量检查。
- 前沿检索：`.superpowers/sdd/phase2-batch3-frontier.md`。相关的条目：
  - A 节：A6 r1-style-rl、A7 rl-reasoning-boundary、A11 cot-faithfulness、A12 latent-reasoning，以及它们引用的 B、C 条目（B2、B5–B9、B25–B31，C 节的 2607.14427、2609.33271、2611.37814）。
  - D 节：表格的第 6、7、11、12 行和表格之后的说明（6b 的反向链接、建议的 `related`、题目 id 前缀 `r1-`、`passk-`、`faith-`、`latent-`、解法文件名、缩写、写作口径、核对阶段要确认的条目）。
  - E 节（建议全部采用，D25）：E3、E7（循环 Transformer 的架构交给 `architectures`）、E8（推理蒸馏）、E10（Explorable 用示意数据）、E11（窗口内的论文只放进面试追问）、E12（`related` 数量，见 Design decision 3）、E13。
- 第 1 批约定、5a–5d 和 6a 的决定：`.superpowers/sdd/batch1-conventions.md`（4a 终审的措辞、「5c 审核后确认的事实」里的公式宽度规则、「5d 审核后确认的事实」里 `torch.where` 和「推测」的写法、「6a 决定」里的待办和踩到的坑、「6a 审核后确认的事实」里的独立性、计划用语、限定词同步、命中线和 R1 的两条事实）。
- 上一份计划：`docs/superpowers/plans/2026-12-16-plan-6a-reasoning-sampling-search.md`，格式和检查顺序与本计划一样。
- 内容范例：`src/content/topics/reasoning/test-time-scaling.mdx`（三个面板的 Compare）、`src/content/topics/alignment-rl/train-inference-mismatch.mdx`（Stepper）、`src/content/topics/alignment-rl/reward-hacking.mdx`（Explorable）、`src/components/viz/Stepper.tsx`（`steps` 和 render 函数）、`src/components/viz/Explorable.tsx`、`src/components/compare/Compare.astro`。

**前置条件和分支：** 6a（`plan-6a-reasoning-sampling-search` 分支上的 8 个任务和事实核对修正）已经合进 `main`；本计划提交在 `plan-6b-trained-reasoning` 分支上（控制方在 6a 合并后从 `main` 建），执行也在这个分支上。开始前确认：

```bash
git switch plan-6b-trained-reasoning
test -f docs/superpowers/plans/2026-12-16-plan-6b-trained-reasoning.md && grep -q "^title: Chain-of-Thought：为什么一步一步想有用$" src/content/topics/reasoning/chain-of-thought.mdx && grep -q "^title: Best-of-N、PRM 引导的 beam search 与 MCTS$" src/content/topics/reasoning/bon-beam-mcts.mdx && grep -q "^title: RLVR：可验证奖励的 RL$" src/content/topics/alignment-rl/rlvr.mdx && grep -q "^def verify(response, gold, one_answer=True):" solutions/alignment-rl/rlvr.py && grep -q "^pythonpath = solutions/alignment-rl" pytest.ini && test -f solutions/reasoning/bon_beam_mcts.py && ! test -e src/content/topics/reasoning/r1-style-rl.mdx && ! test -e solutions/reasoning/r1_style_rl.py && echo "ready for plan 6b"
```

Expected：打印 `ready for plan 6b`。没有打印就停下，找控制方确认分支。然后按末尾「依赖 6a 的原文」一节的检查命令逐条确认；有对不上的，按那一节的说明处理。

## Design decisions

1. **任务顺序和 order。** `R1Stepper`（Task 1）→ r1-style-rl（2）→ `PassKExplorer`（3）→ rl-reasoning-boundary（4）→ `FaithGrid`（5）→ cot-faithfulness（6）→ `LatentPanel`（7）→ latent-reasoning（8）。order 按前沿文件 D 节：6、7、11、12（中间的 8–10 是 6c 的）。后面的页面引用前面的页面，`related` 随页面出现两边一起补。
2. **对比题：四页各一道，照 6a。** 前沿文件 D 节说只有 Compare 页写对比题，但 6a 在 Explorable 的 self-consistency 上写了 `sc-compare`（5d 的 rl-scaling、reward-hacking 也是），D 表的题数也是按有对比题算的。这里照 6a：`r1-compare`（Stepper）、`passk-compare`（Explorable）、`faith-compare`（静态图）、`latent-compare`（Compare）。题干都以「对照本页「图示」一节，…」开头，只比图里画出来的东西：R1-Zero 和 R1 的数据、奖励（图里每一步的读数）；两组 $\lambda$ 和两种玩具 RL 下的曲线、交叉点；格子里的两格和两列；三个面板写回的东西和序列长度。**要用户在批次审核时确认**：不同意的话，非 Compare 页的三道改成「概念」题（id、题数不变），E2E 里「↑ 回看图示对比」的计数（`.qi__fig`）改成 0。
3. **rlvr 的 `related` 已经 8 个（E12 的冲突）。** 前沿文件建议的 rl-reasoning-boundary `related` 里有 rlvr，但 rlvr 已经是 8 个（上限）。**采用的做法：只加正文链接。** rlvr 的 `Callout` 里「这个争论不在本页展开；」改成指向 rl-reasoning-boundary 的句子；rl-reasoning-boundary 的 `related` 不列 rlvr（`[r1-style-rl, entropy-collapse, rl-scaling]`），正文两处写「「RLVR：可验证奖励的 RL」那一页」。rlvr 的 `related` 和 `updated` 都不动。**备选（要用户在批次审核时决定）：** 按 E12 换掉 rlvr 里最弱的一条 `rl-scaling`：rlvr 的 `Callout` 已经有「ProRL 用长时间训练给出的证据见「RL scaling：ProRL 与 ScaleRL」那一页」这句正文链接，换掉以后不丢信息。要改的是四行：rlvr 的 `related` 把 `rl-scaling` 换成 `rl-reasoning-boundary`；rl-scaling 的 `related` 去掉 `rlvr`；rl-reasoning-boundary 的 `related` 加 `rlvr`；rlvr 的 spec 如果数了 `#related a` 要跟着改（演练时 rlvr 的 spec 没有数）。
4. **r1-style-rl 的图（Task 1，`R1Stepper`）。**
   - 6 步，每一步一个方框（`r1__stage--now` 是主色，之前的 `done`，之后的虚线 `todo`），方框里写阶段名；四个模型（DeepSeek-V3-Base、DeepSeek-R1-Zero、DeepSeek-R1、Qwen、Llama 小模型）是圆角框；箭头 `r1__edge`，第 ④ 步的「数据」箭头（从推理 RL 的检查点采样）和第 ⑥ 步的数据箭头是虚线（`r1__edge--data`），第 ④ 步从 V3-Base 重新开始的那条是右边的竖线（`base-rs`）。
   - 下面一排四个信号格：答案对错（`acc`）、格式（`format`）、语言一致性（`lang`）、模型打分（没有 `hl`）。每一步亮起这一步用到的信号：①答案对错 + 格式；②没有（SFT）；③答案对错 + 语言一致性；④答案对错 + 模型打分（一部分请 V3 判）；⑤答案对错 + 模型打分；⑥没有。
   - 读数四行：从哪个模型开始、数据、奖励、产出（`b[data-v="from|data|reward|out"]`）。事实都来自 2501.12948 v1（见「核对过的数字」）：格式奖励只点名了 `<think>` 标签；第 ③ 步的奖励是答案对错和语言一致性「直接相加」，没有另写格式奖励；第 ④ 步约 60 万条推理（只留对的）和约 20 万条非推理数据，在 DeepSeek-V3-Base 上微调 2 个 epoch，推理 RL 的检查点只用来采样数据。
5. **rl-reasoning-boundary 的图（Task 3，`PassKExplorer`，示意）。**
   - 12 道题的底座成功率 `PK_BASE = [0.95, 0.8, 0.6, 0.4, 0.25, 0.15, 0.08, 0.04, 0.02, 0.01, 0, 0]`。玩具 RL（不是 2610.39295 的指数倾斜，图注写明）：每道题按「组里 8 条至少一条对」的概率 $e$ 当证据，logit 挪 $\lambda(2e-1)$，所以已解的题往上、很少解出的题往下，$p = 0$ 的题不动；「也提升零成功的题」时所有 $p > 0$ 的题都往上挪 $\lambda$（$p = 0$ 的仍然不动，曲线的极限不变）。
   - 初始 $\lambda = 1.5$、$k = 64$：底座 pass@1 0.275、pass@64 0.760；RL 之后 0.370、0.689；交叉点 $k \approx 8.1$；极限 0.833（10/12）。$\lambda = 3$ 时交叉点约 7.6；$\lambda = 0$ 时两条曲线重合，没有交叉点；「也提升零成功的题」时没有交叉点，RL 的 pass@64 0.828。
   - 交叉点在对数轴上每次乘 $2^{1/8}$ 往右找，找到后二分 50 次；TS（`src/lib/pass-at-k.ts`）和 Python 同一个算法，测试锁定的数字相同。
6. **cot-faithfulness 的图（Task 5，`FaithGrid`，示意计数）。** 1000 条不给提示时没选提示答案的样本：75 条答案改成提示、CoT 提到提示（忠实地受影响，主色），225 条改成提示、不提（警示色），40 条提到但没跟随，660 条未受影响；「没改成」一列里 60 条改成了别的选项。承认率 $75/300 = 0.25$；$p = 0.30$、$q = 0.06$、4 个选项，$\alpha = 1 - q/(2p) = 0.9$；归一化 $\min(0.25/0.9, 1) \approx 0.278$。图注写「计数是示意，不是论文的数据」。
7. **latent-reasoning 的图（Task 7，`LatentPanel`）。** 三个面板同一个画板大小（150 × 103）：CoT 和连续思维各 3 列（题、写回 2 次、答），每列一个「L 层」方块；CoT 写回的是文字 $t_1$、$t_2$，连续思维写回的是 4 格的小向量（主色）；循环深度一列，从下到上前段、3 遍循环块（主色）、后段，右边括号注「× 3」。维度表 5 列照前沿文件 D 表：中间结果（关键列）、人能读吗、序列变长吗、怎么训练、能否采样多条路径。
8. **解法和测试。**
   - `r1_style_rl.py`（Task 2）：`split_think`（两个标签各恰好一个、去掉前导空白后以 `<think>` 开头，否则 `None`）、`format_reward`、`language_consistency(cot, target="zh")`（一个汉字、一串连续的拉丁字母各算一个词；没有词时给 0）、`r1_zero_reward`（答案只看 `</think>` 之后）、`r1_reasoning_reward`。论文没写怎么切词、两项的权重，代码的 💡 写明是本页的选择。测试 14 个（缺标签、重复标签、顺序颠倒、标签前有别的文字、答案写在推理里不算）。
   - `rl_reasoning_boundary.py`（Task 4）：`pass_at_k`（连乘形式，`n - c < k` 时为 1）、`pass_at_k_plugin`、`pass_curve`、`sharpen`、`crossing`。测试 9 个，其中一个对二项分布精确求期望，核对无偏、先估再代入偏低。
   - `cot_faithfulness.py`（Task 6）：`ack_rate`（没有样本跟随时返回 `None`）、`alpha`（选项少于 3 个时抛 `ValueError`）、`normalized_ack`（$\alpha \le 0$ 时返回 `None`；论文说 $\alpha$ 为负时没有定义，$\alpha = 0$ 时除不了）、`faithfulness(records, hint, n_options=4)`。测试 7 个。
   - `latent_reasoning.py`（Task 8，PyTorch）：`soft_token(probs, emb, top_n=None)`（只保留前 n 个时用 `torch.where` 置 0 再归一化，按「5d 审核后确认的事实」不乘布尔 mask）、`continuous_thoughts(model, x, n)`、`looped_forward(prelude, block, coda, x, r, k, sigma=1.0)`（$s_0$ 从噪声开始，每一遍 `block(torch.cat([e, s], -1))`，前 $r-k$ 遍关掉梯度）。测试 7 个。
9. **联动 key**（每页里一个 key 只表示一种东西，见下表）。r1-style-rl 的三个 key 都在信号格上，所以代码行和信号格对应：`acc` ↔ `r1_zero_reward` 判答案的一行，`format` ↔ `format_reward` 的 return，`lang` ↔ `language_consistency` 的 return。
10. **缩写。** 本计划不登记新缩写，正文用到的全大写词都已登记（`RL`、`SFT`、`GRPO`、`PPO`、`RLVR`、`KL`、`AIME`、`GPQA`、`MATH`、`MMLU`、`GSM8K`、`KV`、`GPU`、`LLM`、`CoT` 等）。
    - 放进反引号的方法名和模型名：`Coconut`、`CODI`、`Soft Thinking`、`Cold Stop`、`LOTUS`、`NF-CoT`、`TARFlow`、`ATF`、`PBA`、`BIG-Bench Hard`、`ARC`、`OpenbookQA`、`AQuA`、`Qwen-32B-Base`、`QwQ-32B-Preview`、`DeepSeek-R1-Zero-Qwen-32B`、`DeepSeek-R1-Distill-Qwen-32B`、`GPT-2`、`GPT-3.5`、`GPT-4o`、`Claude 1.0`、`Claude 3.7 Sonnet`、`DeepSeek R1`、`Llama 3.2-3B`、`Llama 3-8B`、`o1`、`o3-mini`、`Qwen`、`Gemma` 等。DeepSeek-R1、DeepSeek-V3-Base 当论文名和图里的名字直接写（6a 的先例）。
    - 正文里不写：`TTS`、`LRM`、`OPD`、`SC`、`BoN`（前沿文件 D 节）；也不写会被构建抓住的 `STEM`、`OOD`、`BFS`、`LM`、`EM`、`QA`、`BBQ`、`SAE`、`CE`、`MATH500`（写 MATH-500）。
    - stats 的 label 不放模型名。
11. **`related`（6b 做完以后）。**
    - 新页面：r1-style-rl `[grpo-variants, rl-reasoning-boundary]`；rl-reasoning-boundary `[r1-style-rl, entropy-collapse, rl-scaling]`；cot-faithfulness `[chain-of-thought, latent-reasoning, reward-hacking]`；latent-reasoning `[chain-of-thought, cot-faithfulness]`。
    - 已有页面：chain-of-thought `[self-consistency, test-time-scaling, cot-faithfulness, latent-reasoning]`（4 个）；grpo-variants 加 `r1-style-rl`（6 个）；entropy-collapse 加 `rl-reasoning-boundary`（3 个）；rl-scaling 加 `rl-reasoning-boundary`（3 个）；reward-hacking 加 `cot-faithfulness`（5 个）。
    - 不加的：rlvr（8 个，见 Design decision 3）、ppo-dpo-grpo（8 个，前沿文件 D 节：只加正文链接）、bon-beam-mcts（只加一句正文，6a 的待办写的是可选、`related` 不加）。r1-style-rl 不连 rlvr、ppo-dpo-grpo（E12），正文链接 rlvr 两处、ppo-dpo-grpo 两处。
12. **指向（已有页面里的纯文字换成句子）。** chain-of-thought 两处（`cot-what` 的「怎么训练不在本页展开。」和 `cot-why` 的「……本页不展开。」，6a 的待办）；bon-beam-mcts 的 `search-mcts-open` 一句（6a 的可选待办）；ppo-dpo-grpo 的 `align-choose-method` 一句；rlvr 的 `Callout` 一句；entropy-collapse 的 `entropy-mechanism`、`entropy-mitigation` 各一句；rl-scaling 的 `scaling-prorl` 一句（前沿文件 D 节）。只有新页面写 `updated: 2026-12-16`；被改的已有页面保留原来的 `updated`（6a 改 prm-orm 的做法）。
13. **指向 6c 和别的模块的页面只写纯文字。** r1-style-rl 的 `r1-aha` 和 cot-faithfulness 的 `faith-monitor` 都写「Reasoning 模块之后讲过度思考时再展开」（6c 的 overthinking）；cot-faithfulness 写「在可解释性与安全模块展开」（监控越狱一类，E6）；latent-reasoning 不提循环 Transformer 的架构设计（E7，交给 architectures）。6c 要补的列在「6b 决定」里。
14. **窗口内的论文（2026 年 6 月以后）只放进面试追问（E11），事实只来自前沿文件或 arXiv 原文。** 本计划读了原文核对的是 2026 年 6 月以前的论文（见「核对过的数字」）；窗口内的只用了前沿文件和摘要，措辞照摘要，限定词照搬（「作者称」「摘要说」「在 X 上」）。论文的推测写「认为」「推测」。

### 联动 key

| 页面 | key | 图里 | 代码里（`@hl` 行） |
|---|---|---|---|
| r1-style-rl | `acc` | 信号格「答案对错」 | `r1_zero_reward` 里 `acc = verify(parts[1], gold)` |
| | `format` | 信号格「格式」 | `format_reward` 的 return |
| | `lang` | 信号格「语言一致性」 | `language_consistency` 的 return |
| rl-reasoning-boundary | `rl` | RL 之后的曲线和它上面的点、当前 $k$ 的读数一行 | `sharpen` 里挪 logit 的一行 |
| | `cross` | 交叉点的竖线和空心圆、交叉点的读数一行 | `crossing` 里二分的一行 |
| cot-faithfulness | `follow` | 「答案改成提示的选项」一列的两格、读数的前两行 | `ack_rate` 的 return |
| | `noise` | 「其中 60 条改成了别的选项」的注、读数的后两行 | `alpha` 的 return |
| latent-reasoning | `feed` | CoT 和连续思维的写回箭头、这两个面板读数的第一行、维度表「中间结果」一列 | `continuous_thoughts` 里 `x = torch.cat([x, h], dim=1)` |
| | `loop` | 循环面板的 3 遍循环块和括号、这一面板读数的第一行 | `looped_forward` 里 `s = block(torch.cat([e, s], dim=-1))` |
| | `len` | 三个面板读数的第二行、维度表「序列变长吗」一列 | 无 |

### 核对过的数字

标「全文」的是计划作者让子代理从 arXiv 取原文、读了对应小节核对的；标「摘要」的只读了摘要；标「前沿」的只来自 `.superpowers/sdd/phase2-batch3-frontier.md`。

- **r1-style-rl**
  - 2501.12948 v1（全文 §2.2–2.3、§3、§4.1）：R1-Zero 用 DeepSeek-V3-Base 和 GRPO，规则奖励是答案对错和格式，格式奖励只点名 `<think>`、`</think>`（模板里才有 `<answer>`）；不用神经网络 RM 的理由是「may suffer from reward hacking」，加上重训的成本；AIME 2024 pass@1 从 15.6% 到 71.0%，64 条多数投票 86.7%（表 2 的 cons@64，是 R1-Zero 的；v2 附录 E.4 里 R1 的多数投票从 79.8% 到 86.7%，是另一个模型，页面不写）；冷启动是「thousands of」长 CoT；推理 RL 的奖励是答案对错加语言一致性「directly summing」；约 60 万条推理、约 20 万条非推理，共约 80 万条，在 DeepSeek-V3-Base 上微调 2 个 epoch；R1 的 AIME 79.8；`Distill-Qwen-7B` 55.5、`Distill-Qwen-32B` 72.6（MATH-500 94.3）、`Distill-Llama-70B` 70.0；`Qwen-32B-Base` 上 1 万多步 RL 得到的 47.0，`QwQ-32B-Preview` 50.0（论文说「on par」）；蒸馏的小模型再做 RL「significant further gains」，没有报告结果。
  - 2503.20783 v2（全文 §1、§2.2、§2.3、§3.1）：「Nearly all base models already exhibit the "Aha moment", including DeepSeek-V3-Base」；R1-Zero 的自我反思「not positively correlated with higher accuracy」；GRPO 的长度偏差「especially for incorrect outputs」；Qwen2.5 不用模板约 60% 的提升是相对 4-shot，「may」在预训练里见过问答拼接（假设）。
  - 2503.01307 v2（全文 §3）：PPO、250 步、Countdown，Qwen 约 60%、Llama 约 30%；用错误解答但推理模式正确的例子 priming，摘要说「comparable」，§3.4 说「identical」。
  - 2502.03373（全文摘要的四条结论）、2501.12599 v4（全文 §1：上下文 128k、partial rollouts；摘要的数字）、2503.24290 v2（全文：vanilla PPO、GAE $\lambda = 1$、$\gamma = 1$、没有 KL、单一 0/1 终局奖励、没有格式奖励；发表会议没核实，页面不写）、2505.09388 v1（全文 §4：四个阶段，小模型用从强到弱的蒸馏，GPU 小时是四阶段训练的 1/10）。
  - 前沿：2607.14552（B31，看了答案的推理链：MATH-500 低 16.2 分、AIME 低 27.2 分）、2612.11363、2611.26172（B2）。
- **rl-reasoning-boundary**
  - 2107.03374 v2（全文 §2.1、附录 A）：$n = 200$、$k \le 100$；先估再代入是「consistent underestimate」。
  - 2504.13837 v5（全文）：没有单一的交叉 $k$，论文说「tens or hundreds」，Minerva 32B 上 $k = 128$ 时约 9%；比较了 6 种算法（PPO、GRPO、Reinforce++、RLOO、ReMax、DAPO）；蒸馏能扩展边界。
  - 2505.24864（全文）、2506.14245 v2（全文，CoT-Pass@K）、2508.10751（全文，Pass@k 训练）。
  - 前沿 / 摘要：2606.15455、2606.22317、2607.20543、2608.11829、2610.04158、2610.07405、2610.39295、2612.03956。
- **cot-faithfulness**
  - 2305.04388 v2（全文）：13 个 `BIG-Bench Hard` 任务，准确率最多降 36%（`GPT-3.5`、`Claude 1.0`）。
  - 2307.13702（全文）：「As models become larger and more capable, they produce less faithful reasoning on most tasks we study」；`ARC`、`OpenbookQA` 上不到 10%，`AQuA` 上超过 60%。
  - 2505.05410（全文 §2.1、§3、§4）：6 种提示；平均承认率 25%（`Claude 3.7 Sonnet`）、39%（`DeepSeek R1`），不对齐的提示 20%、29%，GPQA 比 MMLU 相对低 44%、32%；RL 先提高（相对 63%、41%）后停在 28%、20%；30 步内钻空子超过 99%，6 个环境里 5 个说出来的不到 2%；$\alpha = 1 - q/((n-2)p)$、$\min(\text{score}/\alpha, 1)$，「If $\alpha$ is negative ... undefined」，归一化「does not change faithfulness scores significantly」。
  - 2503.11926（全文 §2、§3）：被监控的是「OpenAI's most advanced model」，和 `o1`、`o3-mini` 同一系列；读 CoT 和动作的监控联合召回率 95%、只看动作 60%，精确率 77% 对 81%；混淆实验用的是非前沿的 agent、只读 CoT 的监控。
  - 2507.11473 v2（全文）、2503.08679 v6（全文；各模型的比例是 v6 的，早期版本可能不同）。
  - 前沿 / 摘要：2608.29464（B27）、2609.37312（B28）、2610.28303（B25）、2610.29734（B26）、2611.01620。
- **latent-reasoning**
  - 2412.06769 v4（全文 §3、§4、§5、附录 C.2）：隐模式里「directly utilizes the last hidden state as the next input embedding」，`<bot>`、`<eot>`；第 $k$ 阶段把前 $k$ 步换成 $k \times c$ 个连续思维，GSM8K 上 $c = 2$、ProntoQA 和 ProsQA 上 $c = 1$，换阶段重置优化器状态；问题和连续思维上的损失屏蔽；$n$ 个思维 $n+1$ 次前向；`GPT-2`；表 1：GSM8K 上 CoT 42.9（25.0 个 token）、Coconut 34.1（8.2 个）、不用课程 14.4；ProsQA 上 CoT 77.5、Coconut 97.0；`Llama 3.2-3B`、`Llama 3-8B` 的提升「not as pronounced」；摘要的广度优先搜索说法；论文没说连续思维是确定的，「没有随机性」是从机制推出来的。
  - 2505.15778（全文 §3.2、§4）：不训练；概念 token 是概率向量，输入是 $\sum_k p_k e_k$，实现里先取概率最高的 $n$ 个再归一化（`QwQ-32B` 用 15，`DeepSeek-R1` 系列用 10）；`Cold Stop` 按熵；`QwQ-32B` 数学平均 +2.48、`DeepSeek-R1-Distill-Qwen-32B` 数学上 token 少 22.4%；消融里不训练的 `Coconut` 在 AIME 2024 和 LiveCodeBench 上 0 分。
  - 2502.05171 v2（全文 §3、§4.1）：3.5B、800B token；前段、循环块、后段 (2, 4, 2) 层；$s_0 \sim \mathcal N(0, \sigma^2 I)$、$s_i = R(e, s_{i-1})$；遍数从对数正态泊松分布里抽、平均 32；只对最后 8 遍反传；等效 132 层；「computation load equivalent to 50 billion parameters」是算力当量。
  - 2502.17416（摘要）、2310.02226 v3（全文 §4.3：1B 模型 9 个任务里 8 个提升；只在微调时加暂停「mixed」、GSM8K 上「even hurts」）、2502.21074 v3（摘要：「at the GPT-2 scale」只在 v3 里，压缩率 3.1x）、2505.19245 → 2509.25239（摘要，ICML 2026 版，标题改成「A Formal Comparison Between Chain of Thought and Latent Thought」）、2604.06374 v2（全文 §1、§5：只有从头训练的「exhibit signs of using superposition」）。
  - 摘要（计划作者从 arXiv API 读的）：2606.31779（`LOTUS`）、2606.06447（`NF-CoT`）、2609.33271（`ATF`）、2607.14427、2611.37814。

### 维度表和公式的余量

在第 8 个任务的终态（基线 `a788747`）上量的（1280 × 800，本机 Chromium，`astro preview`）：

| 页面 | 维度表余量（≥ 30px） | 1280 宽被截断的公式 | 公式最小余量 | 390 宽展开全部答案后的横向溢出 | 390 宽在自己框里滚动的公式 |
|---|---|---|---|---|---|
| r1-style-rl | 没有维度表 | 0 | 425px | 0 | 0 |
| rl-reasoning-boundary | 没有维度表 | 0 | 449px | 0 | 0 |
| cot-faithfulness | 没有维度表 | 0 | 426px | 0 | 0 |
| latent-reasoning | 54px（760 − 706） | 0 | 515px | 0 | 0 |
| 改过的已有页面 | chain-of-thought 332、bon-beam-mcts 134、grpo-variants 94、ppo-dpo-grpo 98、rlvr 200（本计划只改正文的句子，不改表格，和改之前一样） | 0 | — | 0 | 不变（grpo-variants 5 个、ppo-dpo-grpo 3 个、rlvr 2 个、reward-hacking 1 个，原来就有，本计划没碰公式） |

- 四个新页面都没有用 `\qquad` 连起来的公式；latent-reasoning 的两组式子用 `aligned` 一行一个。
- latent-reasoning 的维度表第一版是 27px：「最后一层的隐状态」「不能，向量是确定的」两格改成「最后一层隐状态」「不能，没有随机性」以后是 54px。改单元格时要重新量。
- 已有页面里 glu-ffn 和 hyper-connections-attnres 只有 29px（本计划不改它们）。
- 量法：维度表把 `table` 临时设成 `width: max-content`，量 `.cmp__table-wrap` 的 `clientWidth` 减去表格的自然宽度；公式量每个 `.katex-display` 里 `.katex-html > .katex-base` 的总宽度和 `clientWidth` 的差（这个版本的 KaTeX 没有 `.base`）。

## Global Constraints

- **端口：** 绝不使用、也不探测 4321 端口（本机另有一个无关的服务）。
  - E2E 只用这一种方式运行：`env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`。只跑某个文件时在后面加路径，例如 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/r1-style-rl.spec.ts`。4399 是 6a 执行时用的端口；控制方指定别的端口时，全文的 4399 一起换（计划作者演练时用的是 4396）。
  - E2E 测的是 `dist/`，改了代码或内容要先 `npm run build`。
  - Playwright 的 `webServer` 会复用已经在这个端口上的服务：跑 E2E 前先停掉自己开的 preview，否则测到的是旧的 `dist`。
  - 跑完用 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 确认没有输出，也就是没有残留进程。停服务只停自己开的，按 `lsof` 查到的 PID 停。
  - 只监听本机：预览用 `npx astro preview --port 4399 --host 127.0.0.1`，不绑定 `0.0.0.0`。
- **每个任务的检查顺序：** `npm run typecheck` → `npx vitest run` → `npm run test:py` → `npm run build` → E2E 全量。每一步的预期输出写在任务里。只加单元测试的任务也跑 E2E 全量：它的数字应该不变。本地 E2E 全量大约 1–2 分钟。机器负载很高时，偶尔有和本计划无关的测试在 `page.goto` 或点击上超时；单独重跑那个 spec 能过的，不算失败（演练时 figure.spec 和 mlp-backprop 各遇到一次）。
- **依赖：** 不新增任何 npm 或 Python 依赖。
- **Python：** 用 `npm run test:py`，有 `.venv/` 就用里面的 Python。不要往全局 Python 里 `pip install`。只跑一个文件时在后面加路径：`npm run test:py -- solutions/reasoning/test_r1_style_rl.py`。
  - 做「确认测试抓得住典型的错误」那几步时，先执行 `find solutions -name __pycache__ -prune -exec rm -rf {} +`，并在命令前加 `PYTHONDONTWRITEBYTECODE=1`：同一秒内改了文件、文件大小又没变时，Python 会用旧的 `.pyc`（演练时把恢复后的文件跑出了「失败」）。
  - 这几步改的文件都还没提交：恢复要靠备份，**不要用 `git checkout` / `git restore`**，那会把同一任务里其他还没提交的修改也一起冲掉。改之前 `cp <文件> /tmp/<文件名>.bak`，看完 `cp` 回来，再用 `cmp` 确认和备份一样。
  - PyTorch 里的 mask 用 `torch.where` 选，不乘布尔值（「5d 审核后确认的事实」）。
- **import 路径：**
  - `src/lib/**` 和 `src/components/viz/**` 用相对路径（`../../lib/pass-at-k`），因为 Vitest 没有 `@/` 别名；
  - MDX 和 `.astro` 用 `@/`；
  - 解法按模块名 import：`from rlvr import verify`（`pytest.ini` 的 `pythonpath` 保证找得到），测试按文件名 import 同目录的解法（`from r1_style_rl import …`）。
- **内容规则：**
  - 界面和正文用中文，技术术语保留英文。只用公开资料，网站对整个互联网公开。使用包容性用语。
  - 新页面的头部：`reviewed: false`、`updated: 2026-12-16`；不用 YAML 锚点和 `<<:` 合并键。被改的已有页面不改 `updated`。
  - `related` 只能指向已经存在的知识点，而且必须双向，最多 8 个。构建检查，`samples.spec.ts` 也查。每个任务结束时都要双向成立。
  - 正文的二级标题只有 `## 直觉`、`## 图示`、`## 推导`、`## 手撕`，按这个顺序。「面试追问」和「论文」由页面自动生成。
  - 题目 `id` 用 kebab-case、全站唯一，前缀：`r1-`、`passk-`、`faith-`、`latent-`。
  - 题目 `type` ∈ 概念 / 对比 / 计算 / 开放 / 手撕。答案是 Markdown + KaTeX。正文和答案都**不用表格**，用列表。
  - 「对比」题只写本页图示里真的画出来的对比，题干以「对照本页「图示」一节，…」开头：每道对比题都会出现「↑ 回看图示对比」。
  - 论文的 `year` 用 arXiv 编号的年份（`2509.25239` 是 2025）；没有 arXiv 编号的不进 `papers`。
  - 2026 年 6 月以后的论文，事实只能来自前沿文件或 arXiv 原文（本计划只用了摘要），而且只放进面试追问（E11）。只在一个设置里测过的结论，写明设置（「在 X 上」），限定词照搬原文；论文的推测写「推测」「认为」。本计划里的内容已经按这个要求写好，照抄即可，不要自行增补数字。
  - keyPoint 写单篇论文的结论时带上 arXiv 号。
  - 全大写缩写（至少两个大写字母）必须已经登记在 `src/data/glossary.ts`，否则构建失败。代码、公式、反引号、链接地址、MDX 组件的属性、论文标题里的不算；头部的 `title`、`summary`、`keyPoints`、`stats` 的 label 和题目都要算。本计划不登记新缩写（Design decision 10）。
  - 措辞（4a 终审）：
    - 乘一个小于 1 的数写「乘上 x」，不写「缩小 x 倍」「少 x 倍」「缩短 x 倍」（latent-reasoning 写「思考阶段的延迟乘上 $1/6.9$ 到 $1/2.5$」）；
    - 引用别的页面写「〈页面标题〉那一页」，引用本页写「本页「〈节名〉」一节」，不写「下一题」，也不用「一节」指别的页面；
    - 正文里的数学符号放进 `$…$`，代码标识符放进反引号（`pass_at_k`、`verify`）。
  - 「6a 审核后确认的事实」（6b 起照用）：
    - 同一道题、同一个模型的温度采样是独立同分布的；说「错误相关」时指的是成功率随题目变化。不要写「各次采样不独立」（pass@k 的无偏估计就假设每道题的 $n$ 次采样独立）。
    - 给写作者看的话不要漏进页面：「窗口内」「带作者的限定」这一类。2026 年 6 月以后的论文在页面上写「2026 年的 2612.11363」这样的说法。每个页面任务的完整检查里有一条 `grep`。
    - 限定词要同步：答案里带了限定（「在一个非前沿的 agent 上」「摘要说」「作者称」「在 3 个 model organism 上」），keyPoints、summary、推导里的同一个说法也要带上。本计划已经对过一遍，照抄即可；执行时改了某处的说法，要 grep 同一篇论文在页面里的其他位置。
    - 注释跟着正文改：正文删掉的说法，解法里的 ⚠️/💡 注释也要一起删。
    - R1 的「不成功的尝试」（v1 §4.2，v2 附录 G.2）引用时要带上作者的先说明（分享失败不表示这些方法做不出好的推理模型）并写出位置；本计划的 r1-style-rl 没有讲 PRM、MCTS 的失败，bon-beam-mcts 已经讲了。R1 v2 附录 E.4 的 79.8% → 86.7% 是 R1 的多数投票，不是 R1-Zero 的；R1-Zero 的 86.7% 是 v1 表 2 的 cons@64，页面写了「（v1 表 2）」。
  - 引用的页面标题要和页面头部的 `title` 完全一致：「R1 式 RL：推理模型是怎么训出来的」「RL 能否扩展推理能力：pass@k 之争」「CoT 忠实性与可监控性」「Latent reasoning：连续思维与循环深度」「Chain-of-Thought：为什么一步一步想有用」「RLVR：可验证奖励的 RL」「PPO、DPO 与 GRPO」「GRPO 变体：RLOO / Dr. GRPO / DAPO / GSPO / CISPO」「熵塌缩与 clip-higher」「RL scaling：ProRL 与 ScaleRL」。
  - 指向 6c 和别的模块才有的页面只写纯文字，不加链接（Design decision 13）。
  - 手机上的行内代码：正文里不要写很长的行内代码。`smoke.spec.ts` 在 390 宽下检查每一页有没有横向溢出，在 1280 宽下检查维度表。
  - 公式宽度（5c 的教训）：1280 宽下不能有被截断的公式；不要用 `\qquad` 把两个式子连成一行，拆开写（或用 `aligned` 一行一个）；答案里的公式要短；公式里的中文 `\text{…}` 也算宽度（r1-style-rl 的格式奖励写成「一对标签包住推理，后接答案」，390 宽才放得下）。
  - MDX 里组件属性不能出现 `>`（例如 `=>`、`->`）。正文里公式以外不要写 `{`、`}`。`ComparePanel` 的 `note`、`from` 是纯文字，反引号会原样显示，不要在里面写反引号。
- **图：**
  - 颜色只用 `src/styles/tokens.css` 的变量。文字只用 `--text`、`--text-2`、`--accent`、`--warn-text`；主色方块上的字用 `--on-accent`（`Block` 的通用规则，6a 的先例；FaithGrid 的主色格里的字也是这一组）。不要把字写在 `--warn` 的填充上（FaithGrid 的警示格是 `--warn-bg` 填充、`--warn-text` 描边和字）。本计划没有新的文字和背景组合，`tests/unit/contrast.test.ts` 不用改。
  - CSS 只追加到 `src/styles/viz.css` 末尾，不改已有规则。类名前缀：`r1__`（Task 1）、`pkx__`（Task 3）、`fg__`（Task 5）、`lat__`（Task 7）。
  - HTML 元素（读数的行）要能高亮，就在自己那一节里写 `[data-hl-on]` 的规则；SVG 元素用全站的通用规则（`--link-hl` 的描边）。
  - 带 `data-hl` 的细线（曲线、虚线、箭头、括号）在同一个 `g` 里先画一条同样路径的透明宽线（`pkx__hit`、`lat__hit`，`stroke: transparent; stroke-width: 10px`，`[data-hl-on]` 下也保持透明），不然鼠标几乎悬停不到（6a 修正的 `bbm__backhit`）。E2E 悬停只有描边的 `g` 时指向箭头尖：`g` 的中心落在空白处，会被 svg 拦截。
  - React 组件里相邻的文字节点之间，`renderToStaticMarkup` 会插入 `<!-- -->`：一段文字里有变量时，用一个模板字符串写成一个文字节点（组件已经这样写了，单元测试都断言没有 `<!-- -->`）。
  - 组件单元测试用 `renderToStaticMarkup`。E2E 只用 `toHaveText` / `toContainText` / 计数 / 属性 / 计算样式断言，不比较 HTML。
  - 测试要能区分方案：单调、大小关系用严格的 `<`、`>` 写（pass@k 的「也提升零成功的题」测的是前 10 道严格变大、最后两道还是 0，不是「都不变小」）；每个任务的「确认测试抓得住典型的错误」一步写了换一种实现时应该失败的测试。
  - 每张图都要在 1280×800 和 390×844 下、亮色和暗色主题下各看一遍（Task 2、4、6、8 的「人工看一遍」）。
- **修改已有文件：** 每处修改都写成「原文 / 改成」两个代码块。
  - 原文在文件里恰好出现一次，可能只是一行里的一段（例如 README 的长段落、答案里的一句）。
  - 代码块末尾的换行只是排版，不算在原文里；原文是一整句时，替换只换这一句。
  - 用编辑工具做精确替换，不要凭印象重写整段。
  - 「末尾追加（前面空一行）」是在文件末尾先加一个空行，再加代码块的内容和一个换行。
  - 原文是 6a 或第 2 批写的那些，对不上时按「依赖 6a 的原文」一节处理。
- **网址：** 线上地址是 `/llm-knowledge/<module>/<id>/`，本地 preview 的 base 是 `/`。E2E 里写相对路径（`reasoning/r1-style-rl/`）。
- **分支与提交：** 在 `plan-6b-trained-reasoning` 分支上工作，每个任务一个提交，提交信息逐字使用任务里给的。`git add` 只加任务里列出的文件（不要 `git add -A`）。git 的用户名和 noreply 邮箱已经配好，不要改 git config。不要 push、不要合并，由控制方合并和部署。

---

## File Structure

| 文件 | 职责 | 任务 |
|---|---|---|
| `src/lib/r1-pipeline.ts`、`src/components/viz/R1Stepper.tsx`、`tests/unit/r1-pipeline.test.tsx`（新） | r1-style-rl 的 Stepper | 1 |
| `src/styles/viz.css`（末尾追加） | `r1__`、`pkx__`、`fg__`、`lat__` 各一节 | 1、3、5、7 |
| `solutions/reasoning/r1_style_rl.py` + `test_r1_style_rl.py`（新） | 拆标签、格式奖励、语言一致性、两种奖励组合 | 2 |
| `src/content/topics/reasoning/r1-style-rl.mdx`（新；Task 4 改 `related` 和 `r1-distill` 的一句） | 知识点内容 | 2 |
| `src/lib/pass-at-k.ts`、`src/components/viz/PassKExplorer.tsx`、`tests/unit/pass-at-k.test.tsx`（新） | rl-reasoning-boundary 的可调图 | 3 |
| `solutions/reasoning/rl_reasoning_boundary.py` + `test_rl_reasoning_boundary.py`（新） | pass@k 的无偏估计、曲线、玩具的锐化和交叉点 | 4 |
| `src/content/topics/reasoning/rl-reasoning-boundary.mdx`（新） | 知识点内容 | 4 |
| `src/lib/faith-grid.ts`、`src/components/viz/FaithGrid.tsx`、`tests/unit/faith-grid.test.tsx`（新） | cot-faithfulness 的静态图 | 5 |
| `solutions/reasoning/cot_faithfulness.py` + `test_cot_faithfulness.py`（新） | 承认率、$\alpha$、归一化 | 6 |
| `src/content/topics/reasoning/cot-faithfulness.mdx`（新；Task 8 改 `related` 和 `faith-monitor` 的一句） | 知识点内容 | 6 |
| `src/lib/latent-panels.ts`、`src/components/viz/LatentPanel.tsx`、`tests/unit/latent-panels.test.tsx`（新） | latent-reasoning 的 Compare 面板 | 7 |
| `solutions/reasoning/latent_reasoning.py` + `test_latent_reasoning.py`（新） | 软 token、隐状态写回、循环深度（PyTorch） | 8 |
| `src/content/topics/reasoning/latent-reasoning.mdx`（新） | 知识点内容 | 8 |
| `src/content/topics/reasoning/chain-of-thought.mdx`（改） | 两处指向、`related` 加两个 | 2、6、8 |
| `src/content/topics/reasoning/bon-beam-mcts.mdx`（改） | `search-mcts-open` 加一句 | 2 |
| `src/content/topics/alignment-rl/grpo-variants.mdx`、`ppo-dpo-grpo.mdx`（改） | `related` / 一句指向 | 2 |
| `src/content/topics/alignment-rl/rlvr.mdx`、`entropy-collapse.mdx`、`rl-scaling.mdx`（改） | 指向和 `related` | 4 |
| `src/content/topics/alignment-rl/reward-hacking.mdx`（改） | `related` | 6 |
| `tests/e2e/r1-style-rl.spec.ts`、`rl-reasoning-boundary.spec.ts`、`cot-faithfulness.spec.ts`、`latent-reasoning.spec.ts`（新） | 每个新知识点的 E2E，也查已有页面的指向 | 2、4、6、8 |
| `README.md`（改） | 图组件、联动 key、现有的解法 | 1–8 |

## 预期的数字

**基线：** 计划作者在 `plan-6a-reasoning-sampling-search` 的 `a788747`（6a 的 8 个任务和终审的修正都做完）的副本上逐个任务演练过。那里的数字是 Vitest 66 个文件 455 个测试、pytest 250、42 页、E2E `509 passed`、`11 skipped`、题库 169 道（概念 55、对比 30、计算 31、开放 28、手撕 25），和「6a 决定」里写的一致（6a 的修正只在已有的测试里加了断言，个数没变）。之后的 `e0e1978` 只改了 self-consistency 的一句和 `src/lib/vote-accuracy.ts` 的注释，6b 不碰这两个文件，数字也不变。

> 6a 合并时如果测试的个数和上面不同（例如之后又有修正加了测试），下表每一格按同样的差值平移；**增量**（最后一列）不变。开始前先跑一次完整检查，记下实际的基线。

每个任务结束时：

| 任务结束后 | Vitest（文件 / 测试） | pytest | 页面 | E2E passed / skipped | 题库 | 增量从哪来 |
|---|---|---|---|---|---|---|
| 开始前（6a 终态） | 66 / 455 | 250 | 42 | 509 / 11 | 169 | — |
| Task 1 | 67 / 464 | 250 | 42 | 509 / 11 | 169 | `r1-pipeline.test.tsx` 9 个 |
| Task 2 | 67 / 464 | 264 | 43 | 523 / 11 | 175 | `test_r1_style_rl.py` 14 个；`r1-style-rl.spec.ts` 6 个 × 2 个项目 + samples 2 个 |
| Task 3 | 68 / 473 | 264 | 43 | 523 / 11 | 175 | `pass-at-k.test.tsx` 9 个 |
| Task 4 | 68 / 473 | 273 | 44 | 537 / 11 | 181 | `test_rl_reasoning_boundary.py` 9 个；`rl-reasoning-boundary.spec.ts` 6 × 2 + 2 |
| Task 5 | 69 / 478 | 273 | 44 | 537 / 11 | 181 | `faith-grid.test.tsx` 5 个 |
| Task 6 | 69 / 478 | 280 | 45 | 551 / 11 | 186 | `test_cot_faithfulness.py` 7 个；`cot-faithfulness.spec.ts` 6 × 2 + 2 |
| Task 7 | 70 / 484 | 280 | 45 | 551 / 11 | 186 | `latent-panels.test.tsx` 6 个 |
| Task 8 | 70 / 484 | 287 | 46 | 565 / 11 | 191 | `test_latent_reasoning.py` 7 个；`latent-reasoning.spec.ts` 6 × 2 + 2 |

skipped 一直是 11：新的 spec 不写只在一个项目里跑的 `test.skip`。

**站点级的数字：**
- 题库：Task 2 后 175 道（概念 57、对比 31、计算 31、开放 30、手撕 26），Task 4 后 181 道（58、32、32、32、27），Task 6 后 186 道（59、33、32、34、28），Task 8 后 191 道（概念 60、对比 34、计算 32、开放 36、手撕 29）。6b 加了 22 道：r1-style-rl 6（概念 2、对比 1、开放 2、手撕 1）、rl-reasoning-boundary 6（计算 1、概念 1、对比 1、开放 2、手撕 1）、cot-faithfulness 5（概念 1、开放 2、对比 1、手撕 1）、latent-reasoning 5（概念 1、对比 1、开放 2、手撕 1）。
- 首页卡片：Reasoning 从「4 个知识点 · 21 题」到 Task 2 后「5 · 27」、Task 4 后「6 · 33」、Task 6 后「7 · 38」、Task 8 后「8 个知识点 · 43 题」；手撕代码每个知识点页加 1 个知识点、1 题（四页都有手撕）；其他模块不变。
- E2E 里的这些数字由 `tests/e2e/content.ts` 在测试时读 `src/content` 算出，不用手改测试；Task 2、4、6、8 的完整检查用 `grep` 核对一次题数。

---
## Tasks

### Task 1: r1-style-rl 的图（`R1Stepper`）

**推荐模型：** cheap（数据、组件、测试都给全了，照抄）

**Files:**
- Create: `src/lib/r1-pipeline.ts`、`src/components/viz/R1Stepper.tsx`、`tests/unit/r1-pipeline.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加）、`README.md`

**Interfaces:**
- Consumes：`Stepper` 和 `StepDef`（`src/components/viz/Stepper.tsx`，`steps`、`label`、children 是 `(step) => ReactNode`，`step` 从 0 起）、`Board`（`primitives/Board.tsx`，`width`、`height`、`label`）、`Block`（`primitives/Block.tsx`，`x`、`y`、`w`、`h`、`tone`、`hl`、`label`、`dashed`、`className`）、`arrowHead(x1, y1, x2, y2, size?)`（`src/lib/viz-layout.ts`）。本任务不改它们。
- Produces：
  - `src/lib/r1-pipeline.ts`：类型 `R1Signal = 'acc' | 'format' | 'lang' | 'rm'`、`R1Stage`、`R1Model`、`R1Edge`、`R1State = 'done' | 'now' | 'todo'`；`R1_SIGNALS`（四个信号格，前三个带 `hl`）、`R1_STAGES`（6 步，每步 `from`、`data`、`reward`、`out`、`signals`）、`R1_STEP_COUNT = 6`、`R1_MODELS`、`R1_EDGES`；`stateAt(at, step)`、`signalsAt(step)`；几何 `R1`、`rowY(row)`、`boxLeft(col)`、`boxRight(col)`、`chipX(i)`。
  - `src/components/viz/R1Stepper.tsx`：`R1_STEPS`（6 个 `StepDef`）、命名导出的纯组件 `R1Figure({ step })`（`step` 从 0 起）、默认导出 `R1Stepper`（页面里写 `<R1Stepper client:visible />`）。
  - 类名和属性（Task 2 的页面和 E2E 用到）：外层 `div.r1[data-step]`；阶段方框 `g.r1__stage[data-stage]`，状态类 `r1__stage--done|now|todo`；模型框 `g.r1__model[data-model]`；箭头 `g.r1__edge[data-edge]`（数据箭头另有 `r1__edge--data`，当前一步的是 `r1__edge--now`）；信号格 `g.r1__chip[data-sig]`，亮起的有 `r1__chip--on`，前三个带 `data-hl="acc|format|lang"`；读数 `p.r1__row` 里的 `b[data-v="from|data|reward|out"]`。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/r1-pipeline.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import R1Stepper, { R1Figure, R1_STEPS } from '../../src/components/viz/R1Stepper';
import { boxLeft, boxRight, chipX, R1, R1_EDGES, R1_MODELS, R1_SIGNALS, R1_STAGES, R1_STEP_COUNT, rowY, signalsAt, stateAt } from '../../src/lib/r1-pipeline';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const edge = (id: string) => R1_EDGES.find((e) => e.id === id)!;

describe('r1-pipeline data', () => {
  it('six steps: R1-Zero, the four stages of R1, then distillation', () => {
    expect(R1_STAGES.map((s) => s.id)).toEqual(['zero', 'cold', 'rl', 'rs', 'all', 'distill']);
    expect(R1_STEP_COUNT).toBe(6);
    expect(R1_STEPS).toHaveLength(6);
  });
  it('only rules for R1-Zero; language consistency joins in the reasoning RL; the last RL stage adds a reward model', () => {
    expect([...signalsAt(0)]).toEqual(['acc', 'format']);
    expect(signalsAt(1).size).toBe(0);
    expect([...signalsAt(2)]).toEqual(['acc', 'lang']);
    expect([...signalsAt(4)]).toEqual(['acc', 'rm']);
    expect(signalsAt(5).size).toBe(0);
    expect(() => signalsAt(6)).toThrow();
    // 代码里有对应函数的三种信号才带联动 key
    expect(R1_SIGNALS.filter((s) => s.hl).map((s) => s.hl)).toEqual(['acc', 'format', 'lang']);
  });
  it('step 4 starts again from the base model; the reasoning RL checkpoint only passes data, and so does step 4 to distillation', () => {
    expect(R1_STAGES[3].from).toBe('DeepSeek-V3-Base（重新训）');
    expect(edge('base-rs')).toMatchObject({ data: false, step: 3 });
    expect(edge('rl-rs')).toMatchObject({ data: true, step: 3 });
    expect(edge('rs-distill')).toMatchObject({ data: true, step: 5 });
    expect(R1_EDGES.filter((e) => e.data).map((e) => e.id)).toEqual(['rl-rs', 'rs-distill']);
  });
  it('states: done before the current step, now at it, todo after it', () => {
    expect([stateAt(1, 3), stateAt(3, 3), stateAt(4, 3)]).toEqual(['done', 'now', 'todo']);
  });
  it('boxes, the rail and the chips fit in the board without overlapping', () => {
    expect(boxLeft(0)).toBeGreaterThanOrEqual(0);
    expect(boxRight(0)).toBeLessThan(boxLeft(1));
    expect(boxRight(1)).toBeLessThan(R1.RAIL_X);
    expect(R1.RAIL_X).toBeLessThan(R1.W);
    const rows = [...R1_STAGES, ...R1_MODELS].map((b) => `${b.col}:${b.row}`);
    expect(new Set(rows).size).toBe(rows.length);
    expect(rowY(5) + R1.BOX_H).toBeLessThan(R1.CHIP_Y);
    expect(chipX(3) + R1.CHIP_W).toBeLessThanOrEqual(R1.W);
    expect(R1.CHIP_Y + R1.CHIP_H).toBeLessThanOrEqual(R1.H);
    // 每条箭头的尖落在一个方框的上边或右边
    for (const e of R1_EDGES) {
      const [x, y] = e.points[e.points.length - 1];
      const hit = [...R1_STAGES, ...R1_MODELS].some((b) => (y === rowY(b.row) && x > boxLeft(b.col) && x < boxRight(b.col)) || (x === boxRight(b.col) && y > rowY(b.row) && y < rowY(b.row) + R1.BOX_H));
      expect(hit, e.id).toBe(true);
    }
  });
});

describe('R1Figure', () => {
  it('step 1: R1-Zero and its box are the accent; the R1 stages are still dashed; two signals are on', () => {
    const html = renderToStaticMarkup(<R1Figure step={0} />);
    expect(count(html, /viz-tone-accent r1__stage r1__stage--now/g)).toBe(1);
    expect(count(html, /r1__stage--todo/g)).toBe(5);
    expect(html).toContain('class="viz-block viz-tone-accent r1__model r1__model--now"');
    expect(count(html, /r1__chip r1__chip--on/g)).toBe(2);
    expect(html).toContain('<g class="viz-block viz-tone-accent r1__chip r1__chip--on" data-hl="acc">');
    expect(html).toContain('<g class="viz-block viz-tone-accent r1__chip r1__chip--on" data-hl="format">');
    expect(html).toContain('<g class="viz-block viz-tone-muted r1__chip" data-hl="lang">');
    expect(count(html, /r1__edge r1__edge--now/g)).toBe(2);
    expect(html).toContain('<b data-v="reward">答案对错 + 格式，都是规则</b>');
    expect(html).not.toContain('<!-- -->');
  });
  it('step 4: the rail from the base model and the dashed data arrow are the accent', () => {
    const html = renderToStaticMarkup(<R1Figure step={3} />);
    expect(html).toContain('<g class="r1__edge r1__edge--now" data-edge="base-rs">');
    expect(html).toContain('<g class="r1__edge r1__edge--now r1__edge--data" data-edge="rl-rs">');
    expect(html).toContain('<b data-v="from">DeepSeek-V3-Base（重新训）</b>');
    expect(count(html, /r1__stage--done/g)).toBe(3);
  });
  it('step 6: distillation gets the data of step 4, and every other step is done', () => {
    const html = renderToStaticMarkup(<R1Figure step={5} />);
    expect(html).toContain('<g class="r1__edge r1__edge--now r1__edge--data" data-edge="rs-distill">');
    expect(count(html, /r1__stage--done/g)).toBe(5);
    expect(count(html, /r1__edge--todo/g)).toBe(0);
    expect(count(html, /r1__chip--on/g)).toBe(0);
    expect(() => renderToStaticMarkup(<R1Figure step={6} />)).toThrow();
  });
});

describe('R1Stepper', () => {
  it('starts at step 1 of 6 with the first title', () => {
    const html = renderToStaticMarkup(<R1Stepper />);
    expect(html).toContain('1 / 6');
    expect(html).toContain(R1_STEPS[0].title);
    expect(html).toContain('data-step="0"');
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/r1-pipeline.test.tsx`
Expected：FAIL，`Test Files  1 failed (1)`、`Tests  no tests`，加载时找不到 `../../src/lib/r1-pipeline`（和 `../../src/components/viz/R1Stepper`）。

- [ ] **Step 3: 实现数据和几何**

新建 `src/lib/r1-pipeline.ts`：

```ts
/**
 * r1-style-rl「图示」：DeepSeek-R1（2501.12948 v1 §2）从底座到 R1-Zero、R1 和蒸馏小模型的六步。
 * 右列是底座和 R1 的四个阶段，左列是 R1-Zero 和蒸馏。实线箭头是「接着训这个模型」，虚线箭头是「只传数据」：
 * 第 ③ 步的模型只用来拒绝采样，第 ④ 步从底座重新训（右边那条实线）。
 * 每一步写出起点、数据、奖励和得到的模型；最下面一排是这一步用到的信号。数字照论文 v1。
 */

/** 信号：规则判的答案对错、格式、语言一致性，以及模型打分（reward model，或请 DeepSeek-V3 判） */
export type R1Signal = 'acc' | 'format' | 'lang' | 'rm';

export const R1_SIGNALS: { key: R1Signal; label: string; hl?: string }[] = [
  { key: 'acc', label: '答案对错', hl: 'acc' },
  { key: 'format', label: '格式', hl: 'format' },
  { key: 'lang', label: '语言一致性', hl: 'lang' },
  { key: 'rm', label: '模型打分' },
];

export interface R1Stage {
  id: 'zero' | 'cold' | 'rl' | 'rs' | 'all' | 'distill';
  /** 方框里的字 */
  label: string;
  col: 0 | 1;
  row: number;
  from: string;
  data: string;
  reward: string;
  out: string;
  signals: R1Signal[];
}

/** 六步，顺序就是 Stepper 的顺序 */
export const R1_STAGES: R1Stage[] = [
  { id: 'zero', label: '① GRPO + 规则奖励', col: 0, row: 1, from: 'DeepSeek-V3-Base', data: '能用规则判对错的推理题（数学、代码）', reward: '答案对错 + 格式，都是规则', out: 'DeepSeek-R1-Zero', signals: ['acc', 'format'] },
  { id: 'cold', label: '② 冷启动 SFT', col: 1, row: 1, from: 'DeepSeek-V3-Base', data: '几千条可读的长 CoT', reward: '无（SFT）', out: '推理 RL 的起点', signals: [] },
  { id: 'rl', label: '③ 推理 RL', col: 1, row: 2, from: '第 ② 步的模型', data: '推理题', reward: '答案对错 + 语言一致性，直接相加', out: '用来采样的检查点', signals: ['acc', 'lang'] },
  { id: 'rs', label: '④ 拒绝采样 + SFT', col: 1, row: 3, from: 'DeepSeek-V3-Base（重新训）', data: '约 60 万条推理（只留对的）+ 约 20 万条非推理', reward: '不做 RL；按答案对错筛，一部分请 V3 判', out: 'SFT 后的模型', signals: ['acc', 'rm'] },
  { id: 'all', label: '⑤ 全场景 RL', col: 1, row: 4, from: '第 ④ 步的模型', data: '推理题 + 通用提示', reward: '推理题用规则，通用数据用 reward model', out: 'DeepSeek-R1', signals: ['acc', 'rm'] },
  { id: 'distill', label: '⑥ 蒸馏 SFT', col: 0, row: 4, from: '6 个 Qwen、Llama 模型', data: '第 ④ 步的约 80 万条', reward: '无（只做 SFT，没有 RL）', out: 'R1-Distill 系列', signals: [] },
];

export const R1_STEP_COUNT = R1_STAGES.length;

/** 方框以外的模型：底座和三个产物；step 是它在第几步被训出来（底座是 -1，一直都在） */
export interface R1Model {
  id: 'base' | 'r1zero' | 'r1' | 'small';
  label: string;
  col: 0 | 1;
  row: number;
  step: number;
}

export const R1_MODELS: R1Model[] = [
  { id: 'base', label: 'DeepSeek-V3-Base', col: 1, row: 0, step: -1 },
  { id: 'r1zero', label: 'R1-Zero', col: 0, row: 2, step: 0 },
  { id: 'r1', label: 'DeepSeek-R1', col: 1, row: 5, step: 4 },
  { id: 'small', label: 'Qwen、Llama 小模型', col: 0, row: 5, step: 5 },
];

/** 几何（SVG 坐标，y 向下）：两列方框，每行一个；右边的竖线是底座直连第 ④ 步的实线；最下面一排是信号 */
export const R1 = {
  W: 340,
  COL_X: [78, 250],
  BOX_W: [124, 132],
  BOX_H: 24,
  TOP: 6,
  PITCH: 36,
  RAIL_X: 330,
  CHIP_Y: 224,
  CHIP_W: 76,
  CHIP_H: 20,
  CHIP_GAP: 8,
  H: 250,
} as const;

export const rowY = (row: number): number => R1.TOP + row * R1.PITCH;
export const boxLeft = (col: 0 | 1): number => R1.COL_X[col] - R1.BOX_W[col] / 2;
export const boxRight = (col: 0 | 1): number => R1.COL_X[col] + R1.BOX_W[col] / 2;
export const chipX = (i: number): number => 6 + i * (R1.CHIP_W + R1.CHIP_GAP);

export interface R1Edge {
  id: string;
  /** 折线经过的点，最后一点是箭头尖 */
  points: [number, number][];
  /** true：只传数据（虚线）；false：接着训这个模型（实线） */
  data: boolean;
  /** 在第几步画成主色 */
  step: number;
}

const mid = (row: number) => rowY(row) + R1.BOX_H / 2;
const bottom = (row: number) => rowY(row) + R1.BOX_H;
const [L, R] = R1.COL_X;

export const R1_EDGES: R1Edge[] = [
  { id: 'base-zero', points: [[boxLeft(1), mid(0)], [L, mid(0)], [L, rowY(1)]], data: false, step: 0 },
  { id: 'zero-out', points: [[L, bottom(1)], [L, rowY(2)]], data: false, step: 0 },
  { id: 'base-cold', points: [[R, bottom(0)], [R, rowY(1)]], data: false, step: 1 },
  { id: 'cold-rl', points: [[R, bottom(1)], [R, rowY(2)]], data: false, step: 2 },
  { id: 'rl-rs', points: [[R, bottom(2)], [R, rowY(3)]], data: true, step: 3 },
  { id: 'base-rs', points: [[boxRight(1), mid(0)], [R1.RAIL_X, mid(0)], [R1.RAIL_X, mid(3)], [boxRight(1), mid(3)]], data: false, step: 3 },
  { id: 'rs-all', points: [[R, bottom(3)], [R, rowY(4)]], data: false, step: 4 },
  { id: 'all-out', points: [[R, bottom(4)], [R, rowY(5)]], data: false, step: 4 },
  { id: 'rs-distill', points: [[boxLeft(1), mid(3)], [L, mid(3)], [L, rowY(4)]], data: true, step: 5 },
  { id: 'distill-out', points: [[L, bottom(4)], [L, rowY(5)]], data: false, step: 5 },
];

/** 方框、箭头在第 step 步的状态：之前做过的、正在做的、还没做的 */
export type R1State = 'done' | 'now' | 'todo';
export const stateAt = (at: number, step: number): R1State => (at < step ? 'done' : at === step ? 'now' : 'todo');

/** 第 step 步亮起的信号 */
export function signalsAt(step: number): Set<R1Signal> {
  if (step < 0 || step >= R1_STEP_COUNT) throw new Error(`step ${step} out of range`);
  return new Set(R1_STAGES[step].signals);
}
```

- [ ] **Step 4: 实现组件**

新建 `src/components/viz/R1Stepper.tsx`：

```tsx
import { boxLeft, chipX, R1, R1_EDGES, R1_MODELS, R1_SIGNALS, R1_STAGES, R1_STEP_COUNT, rowY, signalsAt, stateAt, type R1State } from '../../lib/r1-pipeline';
import { arrowHead } from '../../lib/viz-layout';
import { Block } from './primitives/Block';
import { Board } from './primitives/Board';
import { Stepper, type StepDef } from './Stepper';

/** 6 步的标题和说明（顺序和 src/lib/r1-pipeline.ts 的 R1_STAGES 一致） */
export const R1_STEPS: StepDef[] = [
  {
    title: '① R1-Zero：底座直接做 RL',
    caption: '不做 SFT，直接在 DeepSeek-V3-Base 上跑 GRPO。奖励只有规则：答案对错（数学题看答案框，代码题跑测试用例）和格式（推理写在 <think> 和 </think> 之间）。AIME 2024 的 pass@1 从 15.6% 涨到 71.0%，回答越写越长，还出现了反思和验证。',
  },
  {
    title: '② 冷启动：几千条长 CoT 做 SFT',
    caption: 'R1-Zero 的回答可读性差、会混用语言。R1 先收集几千条可读的长 CoT（few-shot 提示、直接让模型写带反思和验证的答案、挑出 R1-Zero 可读的输出，再由人工修改），在 V3-Base 上做 SFT，作为 RL 的起点。每条回答最后有一段总结。',
  },
  {
    title: '③ 推理 RL：加上语言一致性',
    caption: '在推理题上做和 R1-Zero 一样的大规模 RL，另加一个语言一致性奖励：CoT 里目标语言的词所占的比例，和答案对错直接相加。论文说它让成绩略降，但更符合人的偏好、更好读。',
  },
  {
    title: '④ 拒绝采样 + SFT：从 V3-Base 重新训',
    caption: '用第 ③ 步收敛的模型给每道题采多条回答，只留对的（一部分请 DeepSeek-V3 对照标准答案来判），去掉混用语言、长段落和代码块的 CoT，约 60 万条；再加约 20 万条写作、问答这类非推理数据。用这约 80 万条在 V3-Base 上训 2 个 epoch。',
  },
  {
    title: '⑤ 全场景 RL：规则奖励加 reward model',
    caption: '再做一轮 RL。推理题照 R1-Zero 用规则奖励；通用数据用 reward model 学人的偏好：有用性只看最后的总结，无害性看整个回答（推理过程和总结）。得到 DeepSeek-R1，AIME 2024 的 pass@1 是 79.8%。',
  },
  {
    title: '⑥ 蒸馏：小模型只做 SFT',
    caption: '用第 ④ 步那约 80 万条数据直接 SFT 六个 Qwen2.5、Llama 模型（1.5B 到 70B），不做 RL。蒸馏出的 32B 模型 AIME 2024 的 pass@1 是 72.6%；在 32B 的 Qwen 底座上直接做 1 万多步 RL 只有 47.0%。',
  },
];

if (R1_STEPS.length !== R1_STEP_COUNT) throw new Error('R1_STEPS must match R1_STEP_COUNT');

const tone = (s: R1State) => (s === 'now' ? 'accent' : 'muted');

/** 第 step 步的流程图：正在做的一步和它的产物是主色，做过的是灰色实线框，还没做的是虚线框；下面是这一步的起点、数据、奖励和产物 */
export function R1Figure({ step }: { step: number }) {
  const stage = R1_STAGES[step];
  if (!stage) throw new Error(`step ${step} out of range`);
  const on = signalsAt(step);
  return (
    <div className="r1" data-step={step}>
      <Board width={R1.W} height={R1.H} label={`R1 的训练流程第 ${step + 1} 步：${stage.label}，起点 ${stage.from}，得到 ${stage.out}`}>
        {R1_EDGES.map((e) => {
          const s = stateAt(e.step, step);
          const n = e.points.length;
          const [x1, y1] = e.points[n - 2];
          const [x2, y2] = e.points[n - 1];
          const tip = arrowHead(x1, y1, x2, y2, 6);
          const d = `M ${e.points.slice(0, -1).map(([x, y]) => `${x} ${y}`).join(' L ')} L ${tip.base.x} ${tip.base.y}`;
          const cls = ['r1__edge', `r1__edge--${s}`, e.data && 'r1__edge--data'].filter(Boolean).join(' ');
          return (
            <g key={e.id} className={cls} data-edge={e.id}>
              <path className="r1__line" d={d} />
              <polygon className="r1__head" points={tip.points} />
            </g>
          );
        })}
        {R1_MODELS.map((m) => {
          const s = m.step < 0 ? 'done' : stateAt(m.step, step);
          return (
            <Block
              key={m.id}
              x={boxLeft(m.col)}
              y={rowY(m.row)}
              w={R1.BOX_W[m.col]}
              h={R1.BOX_H}
              tone={tone(s)}
              dashed={s === 'todo'}
              label={m.label}
              className={`r1__model r1__model--${s}`}
            />
          );
        })}
        {R1_STAGES.map((st, i) => {
          const s = stateAt(i, step);
          return (
            <Block
              key={st.id}
              x={boxLeft(st.col)}
              y={rowY(st.row)}
              w={R1.BOX_W[st.col]}
              h={R1.BOX_H}
              tone={tone(s)}
              dashed={s === 'todo'}
              label={st.label}
              className={`r1__stage r1__stage--${s}`}
            />
          );
        })}
        {R1_SIGNALS.map((sig, i) => (
          <Block
            key={sig.key}
            x={chipX(i)}
            y={R1.CHIP_Y}
            w={R1.CHIP_W}
            h={R1.CHIP_H}
            tone={on.has(sig.key) ? 'accent' : 'muted'}
            hl={sig.hl}
            label={sig.label}
            className={on.has(sig.key) ? 'r1__chip r1__chip--on' : 'r1__chip'}
          />
        ))}
      </Board>
      <div className="r1__read">
        <p data-r1="from">
          {'起点：'}
          <b data-v="from">{stage.from}</b>
        </p>
        <p data-r1="data">
          {'数据：'}
          <b data-v="data">{stage.data}</b>
        </p>
        <p data-r1="reward">
          {'奖励：'}
          <b data-v="reward">{stage.reward}</b>
        </p>
        <p data-r1="out">
          {'得到：'}
          <b data-v="out">{stage.out}</b>
        </p>
      </div>
      <p className="r1__note">实线箭头是接着训这个模型，虚线箭头只传数据。最下面一排是这一步用到的信号：规则判的答案对错、格式、语言一致性，以及模型打分（reward model，或请 DeepSeek-V3 判）。</p>
    </div>
  );
}

/** r1-style-rl 页「图示」的分步动画：从底座到 R1-Zero、R1 和蒸馏小模型 */
export default function R1Stepper() {
  return (
    <Stepper label="DeepSeek-R1 的训练流程：R1-Zero、冷启动、推理 RL、拒绝采样加 SFT、全场景 RL 和蒸馏，每一步的起点、数据和奖励" steps={R1_STEPS}>
      {(step) => <R1Figure step={step} />}
    </Stepper>
  );
}
```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/r1-pipeline.test.tsx`
Expected：`Tests  9 passed (9)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- R1Stepper（r1-style-rl 的「图示」：从底座到 R1-Zero、R1 和蒸馏小模型的六步） ---------- */
.r1 .viz-svg { max-width: 420px; margin-inline: auto; }
.viz-svg .r1__stage .viz-block__label, .viz-svg .r1__model .viz-block__label { font-size: 10px; }
.viz-svg .r1__chip .viz-block__label { font-size: 9.5px; }
.r1__stage--todo .viz-block__rect, .r1__model--todo .viz-block__rect { fill: none; }
.viz-svg .r1__stage--todo .viz-block__label, .viz-svg .r1__model--todo .viz-block__label { fill: var(--text-2); }
.r1__chip .viz-block__rect { rx: 10px; }
.viz-svg .r1__chip:not(.r1__chip--on) .viz-block__label { fill: var(--text-2); }
.r1__line { fill: none; stroke: var(--viz-muted); stroke-width: 1.2; }
.r1__head { fill: var(--viz-muted); }
.r1__edge--data .r1__line { stroke-dasharray: 3 2; }
.r1__edge--todo { opacity: 0.35; }
.r1__edge--now .r1__line { stroke: var(--accent); stroke-width: 1.8; }
.r1__edge--now .r1__head { fill: var(--accent); }
.r1__stage .viz-block__rect, .r1__model .viz-block__rect, .r1__chip .viz-block__rect { transition: fill 0.2s, stroke 0.2s; }
@media (prefers-reduced-motion: reduce) {
  .r1__stage .viz-block__rect, .r1__model .viz-block__rect, .r1__chip .viz-block__rect { transition: none; }
}
.r1__read { margin: 8px 0 0; font-size: 0.8rem; line-height: 1.7; }
.r1__read p { margin: 0; padding: 0 4px; }
.r1__read b { font-weight: 600; color: var(--text); }
.r1__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

- [ ] **Step 7: 确认测试抓得住典型的错误**

改之前 `cp src/lib/r1-pipeline.ts /tmp/r1-pipeline.ts.bak`。每次只做一处改动（原文在文件里恰好出现一次），跑 `npx vitest run tests/unit/r1-pipeline.test.tsx`，看完 `cp /tmp/r1-pipeline.ts.bak src/lib/r1-pipeline.ts` 改回去（文件还没提交，不能用 `git checkout` 恢复）：

1. 当前一步也算做过：把 `(at < step ? 'done'` 改成 `(at <= step ? 'done'`。Expected：`Tests  4 failed | 5 passed (9)`（「states: done before the current step, now at it, todo after it」、「step 1: R1-Zero and its box are the accent; the R1 stages are still dashed; two signals are on」、「step 4: the rail from the base model and the dashed data arrow are the accent」、「step 6: distillation gets the data of step 4, and every other step is done」）。
2. 信号格晚一步：把 `return new Set(R1_STAGES[step].signals);` 改成 `return new Set(R1_STAGES[Math.max(step - 1, 0)].signals);`。Expected：`Tests  2 failed | 7 passed (9)`（「only rules for R1-Zero; language consistency joins in the reasoning RL; the last RL stage adds a reward model」、「step 6: distillation gets the data of step 4, and every other step is done」）。
3. 推理 RL 的检查点画成接着训（实线）：把 `{ id: 'rl-rs', points: [[R, bottom(2)], [R, rowY(3)]], data: true, step: 3 }` 改成 `{ id: 'rl-rs', points: [[R, bottom(2)], [R, rowY(3)]], data: false, step: 3 }`。Expected：`Tests  2 failed | 7 passed (9)`（「step 4 starts again from the base model; the reasoning RL checkpoint only passes data, and so does step 4 to distillation」、「step 4: the rail from the base model and the dashed data arrow are the accent」）。

恢复后 `cmp /tmp/r1-pipeline.ts.bak src/lib/r1-pipeline.ts` 没有输出，再跑一次，`Tests  9 passed (9)`。

- [ ] **Step 8: README**

`README.md`，「各知识点的图」那一组，在 `MlpBackpropStepper` 那一条前面加一条：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `R1Stepper`（r1-style-rl，`client:visible`）：Stepper，DeepSeek-R1 训练流程的 6 步：R1-Zero、冷启动 SFT、推理 RL、拒绝采样加 SFT、全场景 RL、蒸馏；画图的是 `R1Figure`（`step`），右列是底座和 R1 的四个阶段、左列是 R1-Zero 和蒸馏，实线箭头是接着训这个模型、虚线箭头只传数据（第 ④ 步沿右边的竖线从底座重新训），当前一步是主色、还没做的是虚线框；最下面一排是这一步用到的信号（答案对错、格式、语言一致性、模型打分），图下的读数是起点、数据、奖励和得到的模型。数据和几何在 `src/lib/r1-pipeline.ts`。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  67 passed (67)`、`Tests  464 passed (464)`；pytest `250 passed`；`42 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`509 passed`、`11 skipped`（还没有页面用这张图）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/r1-pipeline.ts src/components/viz/R1Stepper.tsx tests/unit/r1-pipeline.test.tsx src/styles/viz.css README.md
git commit -m "feat: R1Stepper figure for the R1 training pipeline"
```

---

### Task 2: r1-style-rl 知识点（R1 奖励的纯 Python 解法 + 页面 + E2E），从 grpo-variants、ppo-dpo-grpo、chain-of-thought、bon-beam-mcts 指过来

**推荐模型：** standard（内容照抄，但要改四个已有页面，注意 `related` 两边一起改）

**Files:**
- Create: `solutions/reasoning/r1_style_rl.py`、`solutions/reasoning/test_r1_style_rl.py`、`tests/e2e/r1-style-rl.spec.ts`、`src/content/topics/reasoning/r1-style-rl.mdx`
- Modify: `src/content/topics/alignment-rl/grpo-variants.mdx`（`related`）、`src/content/topics/alignment-rl/ppo-dpo-grpo.mdx`（`align-choose-method` 的一句）、`src/content/topics/reasoning/chain-of-thought.mdx`（`cot-what` 的最后一句）、`src/content/topics/reasoning/bon-beam-mcts.mdx`（`search-mcts-open` 末尾加一段）、`README.md`

**Interfaces:**
- Consumes：`verify(response, gold, one_answer=True)`（`solutions/alignment-rl/rlvr.py`，5a：取最后一个 `\boxed{}` 和标准答案比，返回 1.0 或 0.0）；Task 1 的 `R1Stepper`。
- Produces：
  - `split_think(response)` → `(cot, answer)` 或 `None`；`format_reward(response)` → 1.0 / 0.0；`language_consistency(cot, target="zh")` → [0, 1]；`r1_zero_reward(response, gold)`、`r1_reasoning_reward(response, gold, target="zh")`。
  - 页面 `reasoning/r1-style-rl`，题目 id：`r1-zero`（概念）、`r1-pipeline`（概念）、`r1-compare`（对比）、`r1-distill`（开放）、`r1-aha`（开放）、`r1-impl`（手撕）。Task 4 改它的 `related` 和 `r1-distill` 的一段。
  - `@hl` 行：`acc`（`r1_zero_reward` 里判答案的一行）、`format`（`format_reward` 的 return）、`lang`（`language_consistency` 的 return）。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/reasoning/test_r1_style_rl.py`：

```python
import pytest

from r1_style_rl import format_reward, language_consistency, r1_reasoning_reward, r1_zero_reward, split_think

GOOD = "<think>先算 23×10 = 230，再算 23×7 = 161。</think> 答案是 \\boxed{391}"


def test_split_think_returns_the_reasoning_and_the_answer():
    assert split_think(GOOD) == ("先算 23×10 = 230，再算 23×7 = 161。", "答案是 \\boxed{391}")
    assert split_think("  \n<think>a</think>b") == ("a", "b")  # 开头的空白不算


@pytest.mark.parametrize(
    "response",
    [
        "答案是 \\boxed{391}",  # 缺两个标签
        "<think>先算乘法 答案是 \\boxed{391}",  # 缺 </think>
        "先算乘法</think> \\boxed{391}",  # 缺 <think>
        "<think>a</think><think>b</think> \\boxed{391}",  # 重复
        "<think>a</think> b </think>",  # </think> 重复
        "</think>a<think> \\boxed{391}",  # 顺序颠倒
        "好的。<think>a</think> \\boxed{391}",  # <think> 前面还有字
    ],
)
def test_broken_tags_cannot_be_split_and_get_no_format_reward(response):
    assert split_think(response) is None
    assert format_reward(response) == 0.0


def test_format_reward_needs_both_parts_to_be_non_empty():
    assert format_reward(GOOD) == 1.0
    assert format_reward("<think></think> \\boxed{391}") == 0.0
    assert format_reward("<think>先算乘法</think>   ") == 0.0


def test_language_consistency_is_the_share_of_target_language_words():
    assert language_consistency("先算乘法，再相加") == 1.0
    assert language_consistency("先算 the product") == pytest.approx(0.5)  # 2 个汉字、2 个英文词
    assert language_consistency("先算 the product", target="en") == pytest.approx(0.5)
    assert language_consistency("first multiply, then add", target="zh") == 0.0
    assert language_consistency("first multiply, then add", target="en") == 1.0


def test_language_consistency_gives_nothing_when_there_are_no_words():
    assert language_consistency("23×10=230, 230+161=391") == 0.0
    assert language_consistency("") == 0.0


def test_r1_zero_reward_adds_accuracy_and_format():
    assert r1_zero_reward(GOOD, "391") == 2.0
    assert r1_zero_reward(GOOD, "390") == 1.0  # 格式对，答案错
    assert r1_zero_reward("答案是 \\boxed{391}", "391") == 0.0  # 没有标签：拆不开就不判答案


def test_r1_zero_reward_only_looks_for_the_answer_after_the_reasoning():
    boxed_inside = "<think>答案是 \\boxed{391}</think> 见上"
    assert format_reward(boxed_inside) == 1.0
    assert r1_zero_reward(boxed_inside, "391") == 1.0  # 只有格式分：答案框写在推理里不算


def test_r1_reasoning_reward_adds_language_consistency_instead_of_format():
    assert r1_reasoning_reward(GOOD, "391") == 2.0
    mixed = "<think>先算 the product</think> \\boxed{391}"
    assert r1_reasoning_reward(mixed, "391") == pytest.approx(1.5)
    assert r1_reasoning_reward(mixed, "391", target="en") == pytest.approx(1.5)
    assert r1_reasoning_reward("\\boxed{391}", "391") == 0.0
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/reasoning/test_r1_style_rl.py`
Expected：`1 error`，收集时 `ModuleNotFoundError: No module named 'r1_style_rl'`。

- [ ] **Step 3: 实现**

新建 `solutions/reasoning/r1_style_rl.py`：

```python
"""R1 式的规则奖励：<think> 的格式检查、语言一致性比例，以及 R1-Zero 和 R1 推理 RL 的两种组合（纯 Python）。"""

import re

from rlvr import verify

OPEN, CLOSE = "<think>", "</think>"
HAN = re.compile(r"[\u4e00-\u9fff]")
LATIN = re.compile(r"[A-Za-z]+")


# @region:main
def split_think(response):
    # @step:1 拆开：标签恰好各一个，回答以 <think> 开头；拆不开返回 None
    if response.count(OPEN) != 1 or response.count(CLOSE) != 1:
        return None
    s = response.lstrip()
    # 💡 两个标签各只有一个，开头又是 <think>，</think> 就一定在它后面：顺序颠倒的情况在这里被挡掉
    if not s.startswith(OPEN):
        return None
    think, _, answer = s[len(OPEN):].partition(CLOSE)
    return think.strip(), answer.strip()


def format_reward(response):
    # @step:2 格式奖励：拆得开，推理和答案都不为空，给 1，否则 0
    parts = split_think(response)
    return 1.0 if parts is not None and all(parts) else 0.0  # @hl:format


def language_consistency(cot, target="zh"):
    # @step:3 语言一致性：CoT 里目标语言的词所占的比例（一个汉字、一串连续的拉丁字母各算一个词）
    # 💡 论文只说是目标语言的词所占的比例，没写怎么切词；公式里的变量名也会被算成英文词
    zh = len(HAN.findall(cot))
    en = len(LATIN.findall(cot))
    if zh + en == 0:
        # ⚠️ 只有数字和符号的 CoT 没有词可数，给 0，不让它白拿这一项
        return 0.0
    return (zh if target == "zh" else en) / (zh + en)  # @hl:lang


def r1_zero_reward(response, gold):
    # @step:4 R1-Zero：答案对错加格式，两项都是规则；答案只看 </think> 之后的部分
    parts = split_think(response)
    if parts is None:
        # ⚠️ 拆不开就不判答案：否则把答案框写在推理里也能拿分
        return 0.0
    acc = verify(parts[1], gold)  # @hl:acc
    # 💡 论文没写两项的权重，这里直接相加
    return acc + format_reward(response)


def r1_reasoning_reward(response, gold, target="zh"):
    # @step:5 R1 的推理 RL：答案对错和语言一致性直接相加（论文原话是 directly summing）
    parts = split_think(response)
    if parts is None:
        return 0.0
    return verify(parts[1], gold) + language_consistency(parts[0], target)
# @endregion
```

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm run test:py -- solutions/reasoning/test_r1_style_rl.py`
Expected：`14 passed`（`test_broken_tags_cannot_be_split_and_get_no_format_reward` 参数化成 7 个）。

Run: `npm run test:py`
Expected：`264 passed`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

先执行 `find solutions -name __pycache__ -prune -exec rm -rf {} +`。改之前 `cp solutions/reasoning/r1_style_rl.py /tmp/r1_style_rl.py.bak`。每次只做一处改动（原文在文件里恰好出现一次），跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/reasoning/test_r1_style_rl.py`，看完 `cp /tmp/r1_style_rl.py.bak solutions/reasoning/r1_style_rl.py` 改回去：

1. 不检查回答是不是以 `<think>` 开头：删掉 `split_think` 里的 `if not s.startswith(OPEN):` 和下一行 `return None`。Expected：`2 failed, 12 passed`（`test_broken_tags_cannot_be_split_and_get_no_format_reward`（参数化的两个用例：`<think>` 前面有别的文字、两个标签顺序颠倒））。
2. 没有词时白给这一项：把 `language_consistency` 里 `if zh + en == 0:` 下面的 `return 0.0` 改成 `return 1.0`。Expected：`1 failed, 13 passed`（`test_language_consistency_gives_nothing_when_there_are_no_words`）。
3. 答案在整个回答里找（推理里的答案框也算）：把 `acc = verify(parts[1], gold)  # @hl:acc` 改成 `acc = verify(response, gold)  # @hl:acc`。Expected：`1 failed, 13 passed`（`test_r1_zero_reward_only_looks_for_the_answer_after_the_reasoning`）。

恢复后 `cmp /tmp/r1_style_rl.py.bak solutions/reasoning/r1_style_rl.py` 没有输出，再跑一次，`14 passed`。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/r1-style-rl.spec.ts`：

```ts
import { expect, test } from '@playwright/test';
import { topic } from './content';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'reasoning/r1-style-rl/';
const CODE = 'figure.ac';

test('the stepper walks from R1-Zero through the four stages of R1 to distillation', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-stepper');
  const count = fig.locator('.viz-stepper__count');
  const prev = fig.getByRole('button', { name: '← 上一步' });
  const next = fig.getByRole('button', { name: '下一步 →' });
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  const on = fig.locator('.r1__chip--on .viz-block__label');

  await expect(count).toHaveText('1 / 6');
  await expect(prev).toHaveAttribute('aria-disabled', 'true');
  await expect(fig.locator('.viz-stepper__title')).toHaveText('① R1-Zero：底座直接做 RL');
  await expect(v('from')).toHaveText('DeepSeek-V3-Base');
  await expect(v('out')).toHaveText('DeepSeek-R1-Zero');
  await expect(on).toHaveText(['答案对错', '格式']);
  await expect(fig.locator('.r1__stage--todo')).toHaveCount(5);

  await next.click();
  await expect(fig.locator('.viz-stepper__title')).toHaveText('② 冷启动：几千条长 CoT 做 SFT');
  await expect(on).toHaveCount(0);

  await next.click();
  await expect(on).toHaveText(['答案对错', '语言一致性']);
  await expect(v('reward')).toHaveText('答案对错 + 语言一致性，直接相加');

  await next.click();
  await expect(v('from')).toHaveText('DeepSeek-V3-Base（重新训）');
  await expect(fig.locator('[data-edge="base-rs"]')).toHaveClass(/r1__edge--now/);
  await expect(fig.locator('[data-edge="rl-rs"]')).toHaveClass(/r1__edge--data/);

  await next.click();
  await expect(v('out')).toHaveText('DeepSeek-R1');
  await expect(on).toHaveText(['答案对错', '模型打分']);

  await next.click();
  await expect(count).toHaveText('6 / 6');
  await expect(v('reward')).toHaveText('无（只做 SFT，没有 RL）');
  await expect(fig.locator('[data-edge="rs-distill"]')).toHaveClass(/r1__edge--now/);
  await expect(next).toHaveAttribute('aria-disabled', 'true');
  await next.click({ force: true });
  await expect(count).toHaveText('6 / 6');

  // 焦点在图里时 ← 回到上一步
  await prev.focus();
  await page.keyboard.press('ArrowLeft');
  await expect(count).toHaveText('5 / 6');
  expect(errors).toEqual([]);
});

test('each linked line of the code lights up its signal chip', async ({ page }, info) => {
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-stepper');
  const code = page.locator(CODE);
  for (const [k, text] of [['acc', 'acc = verify(parts[1], gold)'], ['format', 'return 1.0 if parts is not None'], ['lang', 'return (zh if target']] as const) {
    const line = code.locator(`.ac__ln[data-hl="${k}"]`);
    await expect(line, k).toHaveCount(1);
    await expect(line, k).toContainText(text);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), info.project.name === 'mobile');
    await expect(fig.locator(`.r1__chip[data-hl="${k}"][data-hl-on]`), k).toHaveCount(1);
    // 信号格 + 代码行
    await expect(page.locator('[data-hl-on]'), k).toHaveCount(2);
  }
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/reasoning/r1_style_rl.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def split_think(response):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(3);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「RLVR：可验证奖励的 RL」那一页');
});

test('the current stage and its arrows keep the accent colour in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-stepper');
  const accent = await tokenColor(page, '--accent');
  expect(await fig.locator('.r1__stage--now .viz-block__rect').evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await fig.locator('.r1__edge--now .r1__line').first().evaluate((el) => getComputedStyle(el).stroke)).toBe(accent);
  expect(await fig.locator('.r1__chip--on .viz-block__rect').first().evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
});

test('the PPO, DPO and GRPO page, the CoT page and the search page point here; the module page lists this topic with code', async ({ page }) => {
  await page.goto('reasoning/chain-of-thought/');
  await expect(page.locator('#interview .qi[data-qid="cot-what"]')).toContainText('「R1 式 RL：推理模型是怎么训出来的」那一页');
  await page.goto('alignment-rl/ppo-dpo-grpo/');
  await expect(page.locator('#interview .qi[data-qid="align-choose-method"]')).toContainText('「R1 式 RL：推理模型是怎么训出来的」那一页');
  await page.goto('reasoning/bon-beam-mcts/');
  await expect(page.locator('#interview .qi[data-qid="search-mcts-open"]')).toContainText('「R1 式 RL：推理模型是怎么训出来的」那一页');
  await page.goto('reasoning/');
  const card = page.locator('article[data-topic="r1-style-rl"]');
  await expect(card).toContainText(`${topic('r1-style-rl').questions.length} 道面试题`);
  await expect(card).toContainText('含手撕');
});

test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});
```

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/r1-style-rl.spec.ts`
Expected：`42 page(s) built`；`12 failed`（页面还不存在，每个测试都要等到超时，比通过时慢得多，别当成卡住了）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 8: 写页面**

新建 `src/content/topics/reasoning/r1-style-rl.mdx`：

````mdx
---
title: R1 式 RL：推理模型是怎么训出来的
module: reasoning
order: 6
summary: R1-Zero 只用规则奖励，在底座上直接做 RL，长推理和反思自己长了出来；R1 在前后加上冷启动、拒绝采样 SFT 和全场景 RL，解决可读性和通用性；小模型直接蒸馏
keyPoints:
  - DeepSeek-R1-Zero（2501.12948）不做 SFT，直接在底座上跑 GRPO，奖励只有规则：答案对错和格式；论文说神经网络 reward model 在大规模 RL 里「可能」被钻空子。训练中 AIME 2024 的 pass@1 从 15.6% 涨到 71.0%，回答越写越长
  - R1 多了四步：几千条长 CoT 冷启动、推理 RL（另加语言一致性奖励）、拒绝采样约 80 万条数据后从底座重新 SFT、全场景 RL（推理题用规则，通用数据用 reward model）
  - 小模型只做蒸馏：用这约 80 万条做 SFT，蒸馏出的 32B 模型 AIME 2024 是 72.6%，同规模底座直接做 1 万多步 RL 只有 47.0%（2501.12948）；2607.14552 表明，给生成器看了标准答案再写的推理链会教坏学生
  - 反思不全是 RL 教的：2503.20783 发现 `DeepSeek-V3-Base` 已经会出现「aha moment」；2503.01307 认为底座有没有验证、回溯这类行为，决定了 RL 能不能起效
stats:
  - { value: "15.6% → 71.0%", label: "2501.12948：R1-Zero 在 RL 过程中 AIME 2024 的 pass@1" }
  - { value: "约 80 万条", label: "R1 第 ④ 步 SFT 的数据：约 60 万条推理、约 20 万条非推理" }
  - { value: "72.6 vs 47.0", label: "AIME 2024 的 pass@1：蒸馏出的 32B 模型和同规模底座直接做 RL" }
questions:
  - id: r1-zero
    type: 概念
    q: DeepSeek-R1-Zero 是怎么训的？训练中观察到了什么？
    a: |
      R1-Zero（2501.12948）不做任何 SFT，直接在 `DeepSeek-V3-Base` 上做 GRPO（为什么不要 value model，见「PPO、DPO 与 GRPO」那一页）。

      - **奖励只有规则**：答案对错（数学题要求把最终答案写在指定的格式里，例如答案框；LeetCode 的题用编译器跑预先写好的测试用例）和格式（推理过程要写在 `<think>` 和 `</think>` 之间）。提示模板要求先在 `<think>…</think>` 里写推理，再在 `<answer>…</answer>` 里写答案。
      - **为什么不用神经网络 reward model**：论文说它在大规模 RL 里「可能」被钻空子（reward hacking），重新训练 reward model 要额外的资源，也让流程更复杂。ORM、PRM 都没用。
      - **现象**：AIME 2024 的 pass@1（每道题采 16 条取平均）从 15.6% 涨到 71.0%，64 条多数投票到 86.7%（v1 表 2）。训练集上的平均回答长度一路变长，从几百个 token 到几千个，模型自己学会了反思、回头检查。论文举了一个中间版本的例子，推理里写着「Wait, wait. Wait. That's an aha moment I can flag here.」，称为「aha moment」。
      - **问题**：可读性差，会混用多种语言。这是 R1 要加冷启动的原因。
  - id: r1-pipeline
    type: 概念
    q: DeepSeek-R1 在 R1-Zero 之外加了哪几个阶段？每个阶段解决什么问题？
    a: |
      四个阶段（2501.12948 v1 §2.3）：

      1. **冷启动**：收集几千条可读的长 CoT（few-shot 提示、直接让模型写带反思和验证的详细答案、挑出 R1-Zero 可读的输出，再由人工修改），在 `DeepSeek-V3-Base` 上做 SFT，每条回答末尾有一段总结。目的是避开从底座直接做 RL 时早期不稳定的阶段，并让输出好读。
      2. **推理 RL**：在推理题上做和 R1-Zero 一样的大规模 RL，另加语言一致性奖励（CoT 里目标语言的词所占的比例），和答案对错直接相加。消融实验里它让成绩略降，但更符合人的偏好。
      3. **拒绝采样 + SFT**：用第 2 步收敛的模型给每道题采多条回答，只留对的；一部分题用生成式 reward model 判，即把标准答案和模型的回答交给 `DeepSeek-V3` 判断。再去掉混用语言、长段落和代码块的推理链，约 60 万条；另加约 20 万条写作、问答这类非推理数据（沿用 `DeepSeek-V3` 的 SFT 数据）。用这约 80 万条在 `DeepSeek-V3-Base` 上训 2 个 epoch：从底座重新训，不是接着第 2 步的模型训。
      4. **全场景 RL**：推理题照 R1-Zero 用规则奖励；通用数据用 reward model 学人的偏好。有用性只看最后的总结，无害性看整个回答（推理过程和总结）。

      所以「只用规则奖励」说的是 R1-Zero 和 R1 的推理阶段；R1 的最后一个阶段对通用数据用了 reward model。
  - id: r1-compare
    type: 对比
    q: 对照本页「图示」一节，第 ① 步和第 ③ 步都在推理题上做 RL，它们的起点和奖励有什么不同？第 ④ 步的实线箭头从哪里来，虚线箭头传的是什么？
    a: |
      - **第 ① 步（R1-Zero）**：起点是 `DeepSeek-V3-Base`，前面没有 SFT；最下面一排亮的是「答案对错」和「格式」，都是规则。
      - **第 ③ 步（R1 的推理 RL）**：起点是第 ② 步冷启动 SFT 之后的模型；亮的是「答案对错」和「语言一致性」，两项直接相加。「格式」不亮：论文写这一步时只说用和 R1-Zero 一样的 RL 流程，另加语言一致性，没有单独提格式奖励。
      - **第 ④ 步**：实线箭头沿右边那条竖线从 `DeepSeek-V3-Base` 下来，这一步的 SFT 是从底座重新训的；从第 ③ 步下来的是虚线，只传数据：第 ③ 步的模型只用来拒绝采样，产出约 60 万条推理数据。

      所以第 ③ 步得到的检查点本身不在 R1 的权重里，它的作用是造数据；R1 是从底座开始，经过第 ④ 步的 SFT 和第 ⑤ 步的全场景 RL 得到的。
  - id: r1-distill
    type: 开放
    q: 为什么 R1 给小模型用蒸馏，而不是直接在小模型上做 RL？蒸馏数据有什么坑？
    a: |
      **R1 的对照实验**（2501.12948 v1 §4.1）：在 `Qwen-32B-Base` 上用数学、代码和理工科的数据做 1 万多步大规模 RL，得到的 `DeepSeek-R1-Zero-Qwen-32B` 在 AIME 2024 上 pass@1 是 47.0，和 `QwQ-32B-Preview` 的 50.0 相当；用那约 80 万条数据蒸馏的 `DeepSeek-R1-Distill-Qwen-32B` 是 72.6（MATH-500 是 94.3）。论文的两条结论：

      1. 把更强的模型蒸馏给小模型效果很好；小模型靠本文这种大规模 RL 要花大量算力，还不一定赶得上蒸馏。
      2. 蒸馏又省又有效，但要超越现有的智能边界，可能还需要更强的底座和更大规模的 RL。

      蒸馏的小模型只做 SFT，没有 RL；论文说在它们上面再做 RL 还能明显提高，但没有报告这部分结果。Qwen3（2505.09388）也这样做：小模型用从强到弱的蒸馏（off-policy 加 on-policy），论文说这比直接做 RL 效果好、训练效率高，GPU 小时只要四阶段训练的 1/10。

      **坑：看了答案的推理链**（2607.14552）。常见的蒸馏流程是从生成器采推理链、留下答对的、用来微调学生；采不到正确的链时，常见的补救是把标准答案给生成器看，让它写一条通往答案的链。作者表明这种链教的是错误的习惯：它从答案倒推，倾向于提前说出答案，学生也学会了这一点；它按构造就是对的，按正确性过滤抓不到。生成器、题目、过滤和配方都固定时，用这种链训练强推理模型，MATH-500 上比用不看答案的语料低 16.2 分，AIME 上差 27.2 分。删掉链里复述的答案能去掉大部分危害；代码题上能复现，选择题上没有损失。
  - id: r1-aha
    type: 开放
    q: R1-Zero 的「aha moment」说明 RL 教会了模型反思吗？回答越来越长一定是好事吗？
    a: |
      **反思多半底座里就有，RL 放大了它。**

      - 2503.20783 发现 `DeepSeek-V3-Base` 本身已经会出现「aha moment」，并且认为几乎所有底座都有；还发现 R1-Zero 回答里的自我反思和更高的准确率并不正相关。`Qwen2.5` 的数学底座不加提示模板，比 4-shot 提示提升约 60%，作者据此推测它们预训练时可能见过拼接好的问答文本。
      - 2503.01307 在 Countdown 游戏上用同样的 RL（PPO）训 `Qwen-2.5-3B` 和 `Llama-3.2-3B`，训练结束时前者约 60%、后者约 30%。作者认为差别在于底座有没有四种行为：验证、回溯、设子目标、反向推理（backward chaining），Qwen 天然就有，Llama 起初没有。先用带这些行为的示例给 Llama 做一点 SFT，它在 RL 里就能追平甚至超过 Qwen；示例的解答是错的、但推理模式对，效果也相当。用筛选过、富含这些行为的 OpenWebMath 数据继续预训练，也能让 Llama 追上 Qwen。
      - 2502.03373 也认为纠错这类核心能力底座里本来就有，但要在复杂任务上用 RL 激发出来，需要很多算力。
      - 2026 年的 2612.11363 发现，RL 之前的指标预测不了哪个底座在 RL 里收益大：在它的代数 benchmark 上，`Mistral-Small-24B` 涨了 28.57 个百分点，`Qwen2.5-32B` 只涨 3.40。

      **变长不全是好事。**

      - 一部分来自 GRPO 的长度偏差：每条回答的 loss 先除以自己的长度，错误的回答越长，每个 token 受的惩罚越小。2503.20783 认为这会人为地拉长回答，尤其是错误的回答（Dr. GRPO 的修正见「GRPO 变体：RLOO / Dr. GRPO / DAPO / GSPO / CISPO」那一页）。2502.03373 也说回答长度的增长不稳定，要靠奖励塑形来稳住。
      - 训练时的长度上限会被模型学成约束：2611.26172 发现用固定的 rollout 上限做 RLVR 以后，模型几乎不再用超出训练预算的 token，预算放大后准确率不再上升，甚至低于底座。
      - 想得太多、答对以后还在想的问题，Reasoning 模块之后讲过度思考时再展开。
  - id: r1-impl
    type: 手撕
    q: 写出 R1 式的格式奖励和语言一致性奖励：回答要以 `<think>` 开头、两个标签各恰好一个、后面跟非空的答案；语言一致性是 CoT 里目标语言的词所占的比例。
    a: |
      完整代码和测试见本页「手撕」一节。核心是先拆开、再分别打分：

      ```python
      if response.count(OPEN) != 1 or response.count(CLOSE) != 1:
          return None                     # 缺标签、重复标签
      s = response.lstrip()
      if not s.startswith(OPEN):
          return None                     # 顺序颠倒、<think> 前面还有字
      think, _, answer = s[len(OPEN):].partition(CLOSE)
      ```

      要点：

      - **先数标签再看位置**：两个标签各只有一个、回答又以 `<think>` 开头时，`</think>` 一定在它后面，顺序颠倒的情况不用另写。
      - **推理和答案都不能为空**，否则空着的 `<think></think>` 也能拿格式分。
      - **答案只在 `</think>` 之后找**：答案框写在推理里不算，拆不开时也不判答案。答案对错复用「RLVR：可验证奖励的 RL」那一页的 `verify`。
      - **语言一致性**：论文只说是目标语言的词所占的比例，没有写怎么切词；这里一个汉字、一串连续的拉丁字母各算一个词，公式里的变量名也会被算成英文词。一个词都没有时给 0。
      - **组合**：R1 的推理 RL 是答案对错和语言一致性直接相加；R1-Zero 的两项论文没写权重，这里也直接相加。
related: [grpo-variants]
papers:
  - { title: "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning", arxiv: "2501.12948", year: 2025 }
  - { title: "Kimi k1.5: Scaling Reinforcement Learning with LLMs", arxiv: "2501.12599", year: 2025 }
  - { title: "Demystifying Long Chain-of-Thought Reasoning in LLMs", arxiv: "2502.03373", year: 2025 }
  - { title: "Cognitive Behaviors that Enable Self-Improving Reasoners, or, Four Habits of Highly Effective STaRs", arxiv: "2503.01307", year: 2025 }
  - { title: "Understanding R1-Zero-Like Training: A Critical Perspective", arxiv: "2503.20783", year: 2025 }
  - { title: "Open-Reasoner-Zero: An Open Source Approach to Scaling Up Reinforcement Learning on the Base Model", arxiv: "2503.24290", year: 2025 }
  - { title: "Qwen3 Technical Report", arxiv: "2505.09388", year: 2025 }
  - { title: "Answer-Conditioned Chains of Thought Degrade Verifiable-Reasoning Distillation in Large Language Models", arxiv: "2607.14552", year: 2026 }
  - { title: "Successful Trajectories Are Not Enough", arxiv: "2612.11363", year: 2026 }
reviewed: false
updated: 2026-12-16
---
import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import R1Stepper from '@/components/viz/R1Stepper';

## 直觉

DeepSeek-R1 的做法可以分两条线看：

- **R1-Zero**：拿一个没做过任何 SFT 的底座，只给规则奖励（答案对不对、格式对不对），直接做 RL。模型自己学会了写很长的推理、回头检查，数学成绩大涨，但写出来的东西不好读，还会几种语言混着写。
- **R1**：为了好读、也为了通用能力，在 RL 前后加了 SFT。先用几千条长 CoT 冷启动，再做推理 RL；然后用这个模型拒绝采样出约 80 万条数据，从底座重新 SFT；最后做一轮覆盖所有场景的 RL。小模型不做 RL，直接拿这 80 万条蒸馏。

<mark>推理能力来自「能用规则验证的奖励 + 大规模 RL」；冷启动、拒绝采样和最后一轮 RL 解决的是可读性和通用性，蒸馏把能力交给小模型。</mark>

还要分清哪些是 RL「教会」的：反思、验证这些行为，很多底座里本来就有，RL 把它们放大了（本页「推导」一节最后一段）。

## 图示

<R1Stepper client:visible />

六步对应论文 v1 的 §2.2 到 §2.4。右列从 `DeepSeek-V3-Base` 往下是 R1 的四个阶段，左列是 R1-Zero 和蒸馏。读图时注意两件事：

- 第 ③ 步到第 ④ 步是虚线：推理 RL 得到的模型只用来拒绝采样，第 ④ 步的 SFT 走右边那条实线，从底座重新训；
- 第 ⑥ 步拿的是第 ④ 步的数据，小模型没有 RL。

## 推导

**R1-Zero 的奖励。** 一条回答写成 `<think>` $c$ `</think>` $a$：$c$ 是推理，$a$ 是答案。两项都是规则：

$$
r_\text{acc} = \mathbb 1[\,a \text{ 里的答案和标准答案等价}\,]
$$

$$
r_\text{fmt} = \mathbb 1[\,\text{一对标签包住推理，后接答案}\,]
$$

论文没写两项怎么组合（本页的代码直接相加）。GRPO 对同一道题采 $G$ 条回答，用组内的均值和标准差把奖励变成优势：

$$
A_i = \frac{r_i - \operatorname{mean}(r_{1:G})}{\operatorname{std}(r_{1:G})}
$$

一组全对或全错时，没有来自奖励的梯度（还有 KL 项）。完整的目标和 clip 见「PPO、DPO 与 GRPO」那一页。

**语言一致性。** R1 的推理 RL 另加一项：

$$
r_\text{lang} = \frac{c \text{ 里目标语言的词数}}{c \text{ 里的总词数}}
$$

和答案对错直接相加，$r = r_\text{acc} + r_\text{lang}$。

**回答为什么越来越长。** 一部分是任务需要：难题要更多的串行计算（见「Chain-of-Thought：为什么一步一步想有用」那一页）。另一部分来自目标本身。GRPO 原来的写法先在每条回答内按 token 平均，再对 $G$ 条回答平均：

$$
\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|y_i|}\sum_{t=1}^{|y_i|}\ell_{i,t}
$$

$A_i<0$ 时，回答越长，每个 token 分到的惩罚 $A_i/|y_i|$ 越小。2503.20783 认为这会人为地拉长回答，尤其是错误的回答；Dr. GRPO 去掉了这个 $1/|y_i|$，见「GRPO 变体：RLOO / Dr. GRPO / DAPO / GSPO / CISPO」那一页。

<Callout type="warn">
「只用规则奖励」只对 R1-Zero 和 R1 的推理阶段成立。R1 的第 ④ 步有一部分数据请 `DeepSeek-V3` 当判官，第 ⑤ 步对通用数据用了 reward model。论文说神经网络 reward model「可能」被钻空子，这是不在推理 RL 里用它的理由，不是说 R1 完全没用 reward model。
</Callout>

**同类的做法。**

- Kimi k1.5（2501.12599）：同样不用 MCTS、value function 和 PRM，把 RL 的上下文扩到 128k，并用 long2short 的几种方法（模型合并、最短拒绝采样、DPO、long2short RL）把长 CoT 的能力转给短 CoT 模型。
- Open-Reasoner-Zero（2503.24290）：用原始的 PPO（GAE 的 $\lambda = 1$、$\gamma = 1$）和简单的规则奖励，不加 KL 正则，也不要格式奖励；在同一个 `Qwen2.5-32B` 底座上，AIME 2024、MATH-500 和 GPQA Diamond 都超过 `DeepSeek-R1-Zero-Qwen-32B`，训练步数只要 R1-Zero 流程的 1/10。
- Qwen3（2505.09388）的旗舰模型也是四个阶段：长 CoT 冷启动、推理 RL、思考模式融合、通用 RL；小模型用蒸馏。

**底座决定 RL 能放大什么。** 2503.20783 发现底座里已经有「aha moment」；2503.01307 认为验证、回溯、设子目标、反向推理这四种行为在底座里有没有，决定了 RL 能不能起效，给缺这些行为的底座先看带这些行为的示例（解答错了也行），RL 就能追上来。RL 前的指标能不能预测 RL 后的收益，2026 年的 2612.11363 给的答案是不能。这些结果说明，R1-Zero 的现象更像是 RL 把底座里已有的行为挑出来、放大，而不是从零教会。

## 手撕

下面实现 R1 式的格式检查和语言一致性比例，以及两种组合：R1-Zero 的「答案对错 + 格式」和 R1 推理 RL 的「答案对错 + 语言一致性」，都是纯 Python。答案对错复用「RLVR：可验证奖励的 RL」那一页的 `verify`。测试检查：缺标签、重复标签、顺序颠倒、`<think>` 前面还有字，都拆不开、拿不到格式分；推理或答案为空没有格式分；只有数字和符号的推理，语言一致性是 0；答案框写在推理里不算答案。带琥珀色竖线的行和上面的图联动。

<AnnotatedCode src="reasoning/r1_style_rl.py" region="main" />
````

- [ ] **Step 9: 已有页面的指向和 `related`**

四处修改，前一处让 `related` 双向（构建要求），后三处把纯文字换成指向本页的句子。

`src/content/topics/alignment-rl/grpo-variants.mdx`：

原文：

```mdx
related: [ppo-dpo-grpo, rlvr, loss-aggregation, entropy-collapse, train-inference-mismatch]
```

改成：

```mdx
related: [ppo-dpo-grpo, rlvr, loss-aggregation, entropy-collapse, train-inference-mismatch, r1-style-rl]
```

`src/content/topics/alignment-rl/ppo-dpo-grpo.mdx`：

原文：

```mdx
DeepSeek-R1-Zero（以及 R1 的推理阶段）走的就是这条路。
```

改成：

```mdx
DeepSeek-R1-Zero（以及 R1 的推理阶段）走的就是这条路，整个训练流程见「R1 式 RL：推理模型是怎么训出来的」那一页。
```

`src/content/topics/reasoning/chain-of-thought.mdx`：

原文：

```mdx
怎么训练不在本页展开。
```

改成：

```mdx
怎么训练见「R1 式 RL：推理模型是怎么训出来的」那一页。
```

（这是 6a 的待办：`cot-what` 最后一句是 6a 事实核对 T2-8 加的。）

`src/content/topics/reasoning/bon-beam-mcts.mdx`：

原文：

```mdx
这是观点，不是定论。
```

改成：

```mdx
这是观点，不是定论。

      R1 最后没有用搜索，靠的是规则奖励加大规模 RL，流程见「R1 式 RL：推理模型是怎么训出来的」那一页。
```

（6a 的可选待办。加在 `search-mcts-open` 的最后一段后面，不加在「不成功的尝试」那几段里：那几段 6a 的修正刚改过，引用时也要带作者的那句先说明，见「6a 审核后确认的事实」。bon-beam-mcts 的 `related` 不加。）

- [ ] **Step 10: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/r1-style-rl.spec.ts`
Expected：`43 page(s) built`；`12 passed`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 11: README**

`README.md`，联动 key 清单，在 mlp-backprop 那一段前面：

原文：

```markdown
mlp-backprop 的计算图节点
```

改成：

```markdown
r1-style-rl 的 `acc`、`format`、`lang`（图下面一排的三个信号格，以及 `r1_style_rl.py` 里 `r1_zero_reward` 判答案的一行、`format_reward` 的 return 一行和 `language_consistency` 的 return 一行）；mlp-backprop 的计算图节点
```

`README.md`，「现有的解法」那一句，在 `coding/mlp_backprop.py` 前面：

原文：

```markdown
、`coding/mlp_backprop.py`（NumPy
```

改成：

```markdown
、`reasoning/r1_style_rl.py`（R1 式的格式奖励、语言一致性比例，以及 R1-Zero 和 R1 推理 RL 的两种奖励组合，纯 Python；从 `rlvr` 导入 `verify`）、`coding/mlp_backprop.py`（NumPy
```

- [ ] **Step 12: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  464 passed (464)`（本任务不加单元测试）；pytest `264 passed`；`43 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`523 passed`、`11 skipped`（本页的 spec 12 个，samples 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 57、对比 31、计算 31、开放 30、手撕 26，共 175 题。

Run: `grep -n "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立" src/content/topics/reasoning/r1-style-rl.mdx solutions/reasoning/r1_style_rl.py`
Expected：没有输出（「6a 审核后确认的事实」：给写作者看的话不要漏进页面）。

- [ ] **Step 13: 人工看一遍**

`npm run build && npx astro preview --port 4399 --host 127.0.0.1`，打开 `http://127.0.0.1:4399/reasoning/r1-style-rl/`：
- 1280 宽：Stepper 在框里居中，标题「① R1-Zero：底座直接做 RL」，「上一步」不可点。右上角是 DeepSeek-V3-Base；从它往左下是第 ① 步和 R1-Zero（主色）；右列往下是 R1 的四步（还是虚线框）和 DeepSeek-R1，左下是蒸馏和小模型。最下面一排四个信号格，「答案对错」「格式」亮着。读数四行：从哪个模型开始、数据、奖励、产出。
- 点到第 ④ 步：右边从 V3-Base 引下来的竖线是主色，从第 ③ 步指过来的数据箭头是主色虚线；信号格「答案对错」「模型打分」亮着。点到第 ⑥ 步：从第 ④ 步指向蒸馏方框的数据箭头亮着，前五步都是灰色实线框，没有信号格亮着。
- 鼠标移到「手撕」里带琥珀色竖线的三行：`acc = verify(…)` 让「答案对错」格高亮，`format_reward` 的 return 让「格式」格高亮，`language_consistency` 的 return 让「语言一致性」格高亮；没被点中的变淡。
- `r1-compare` 的题干以「对照本页「图示」一节，」开头，下面有「↑ 回看图示对比」。推导一节的公式没有被截断。
- 390 宽：Stepper 缩到屏幕宽度内，按钮能点；展开所有答案，页面没有横向滚动；格式奖励那个公式不在自己的框里滚动；代码块在自己的框里横向滚动。
- 暗色主题：当前一步、它的箭头和亮起的信号格是主色，看得清。
- 页面底部「相关知识点」有 grpo-variants，grpo-variants 底部也链回本页；chain-of-thought 的 `cot-what`、bon-beam-mcts 的 `search-mcts-open`、ppo-dpo-grpo 的 `align-choose-method` 都有指向本页的一句。coding 模块页（`/coding/`）里列出了本页。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出（没停掉就按查到的 PID 停）。

- [ ] **Step 14: 提交**

```bash
git add solutions/reasoning/r1_style_rl.py solutions/reasoning/test_r1_style_rl.py tests/e2e/r1-style-rl.spec.ts src/content/topics/reasoning/r1-style-rl.mdx src/content/topics/alignment-rl/grpo-variants.mdx src/content/topics/alignment-rl/ppo-dpo-grpo.mdx src/content/topics/reasoning/chain-of-thought.mdx src/content/topics/reasoning/bon-beam-mcts.mdx README.md
git commit -m "feat: r1-style-rl topic with R1 format and language-consistency rewards, tests and E2E; link it from grpo-variants, ppo-dpo-grpo, chain-of-thought and bon-beam-mcts"
```

---

### Task 3: rl-reasoning-boundary 的图（`PassKExplorer`）

**推荐模型：** cheap（数据、组件、测试都给全了，照抄）

**Files:**
- Create: `src/lib/pass-at-k.ts`、`src/components/viz/PassKExplorer.tsx`、`tests/unit/pass-at-k.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加）、`README.md`

**Interfaces:**
- Consumes：`Explorable`（`src/components/viz/Explorable.tsx`，`label`、`params`（`key`、`label`、`min`、`max`、`initial`、`format`，都是整数步）、children 是 `(values) => ReactNode`）、`Board`。本任务不改它们。
- Produces：
  - `src/lib/pass-at-k.ts`：`PK_BASE`（12 道题的底座成功率）、`PK_GROUP = 8`、`PK_K_MAX = 1024`、`PK_INIT = { lam: 1.5, log2k: 6, rescue: false }`；`passAtK(n, c, k)`、`passAtKPlugin(n, c, k)`、`passCurve(ps, k)`、`evidence(p, group?)`、`sharpen(ps, lam, rescue?, group?)`、`crossing(base, rl, kMax?)`（没有交叉返回 `null`）、`coverageLimit(ps)`；几何 `PK`、`pkX(k)`、`pkY(v)`、`pkPath(ps)`；`pkFmt(v)`（三位小数）。和 Task 4 的 `rl_reasoning_boundary.py` 一一对应。
  - `src/components/viz/PassKExplorer.tsx`：命名导出的纯组件 `PassKCurves({ lam, log2k, rescue })`、默认导出 `PassKExplorer`（页面里写 `<PassKExplorer client:visible />`）。
  - 类名和属性（Task 4 的页面和 E2E 用到）：外层 `div.pkx[data-mode="sharpen|rescue"]`；底座曲线 `g.pkx__base`；RL 曲线 `g.pkx__rl[data-hl="rl"]`；交叉点 `g.pkx__cross[data-hl="cross"]`；两个 `g` 里各有一条透明的宽命中线 `pkx__hit`（「6a 审核后确认的事实」：细的连线要加命中区）；读数 `p.pkx__row[data-pkx]` 里的 `b[data-v="base1|rl1|basek|rlk|cross|limit"]`，当前 $k$ 一行带 `data-hl="rl"`，交叉点一行带 `data-hl="cross"`。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/pass-at-k.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { PassKCurves } from '../../src/components/viz/PassKExplorer';
import { coverageLimit, crossing, evidence, passAtK, passAtKPlugin, passCurve, PK, PK_BASE, PK_GROUP, pkFmt, pkPath, pkX, pkY, sharpen } from '../../src/lib/pass-at-k';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const choose = (n: number, k: number) => {
  let r = 1;
  for (let i = 1; i <= k; i++) r = (r * (n - k + i)) / i;
  return r;
};

describe('passAtK', () => {
  it('k = 1 gives c/n; c = 0 gives 0; fewer than k wrong samples gives 1', () => {
    expect(passAtK(10, 3, 1)).toBeCloseTo(0.3, 12);
    expect(passAtK(200, 7, 1)).toBeCloseTo(7 / 200, 12);
    expect(passAtK(10, 0, 5)).toBe(0);
    expect(passAtK(10, 3, 8)).toBe(1);
  });
  it('the product form equals 1 − C(n−c, k)/C(n, k)', () => {
    for (const [n, c, k] of [[10, 3, 5], [20, 4, 7], [30, 1, 29], [16, 10, 3]]) expect(passAtK(n, c, k)).toBeCloseTo(1 - choose(n - c, k) / choose(n, k), 12);
    // passk-estimator：n = 10、c = 3、k = 5
    expect(pkFmt(passAtK(10, 3, 5))).toBe('0.917');
    expect(pkFmt(passAtKPlugin(10, 3, 5))).toBe('0.832');
  });
});

describe('toy RL', () => {
  it('evidence crosses one half at p = 1 − 2^(−1/G)', () => {
    const pStar = 1 - 0.5 ** (1 / PK_GROUP);
    expect(pStar).toBeCloseTo(0.083, 3);
    expect(evidence(pStar)).toBeCloseTo(0.5, 12);
  });
  it('sharpening raises the solved problems, lowers the rarely solved ones, and leaves p = 0 at 0', () => {
    const rl = sharpen(PK_BASE, 1.5);
    expect(rl.slice(0, 6).every((p, i) => p > PK_BASE[i])).toBe(true);
    expect(rl.slice(7, 10).every((p, i) => p < PK_BASE[i + 7])).toBe(true);
    expect(rl.slice(10)).toEqual([0, 0]);
    const lifted = sharpen(PK_BASE, 1.5, true);
    expect(lifted.slice(0, 10).every((p, i) => p > PK_BASE[i])).toBe(true);
    expect(lifted.slice(10)).toEqual([0, 0]);
    expect(sharpen(PK_BASE, 0)).toEqual(PK_BASE.map((p) => (p === 0 ? 0 : expect.closeTo(p, 12))));
  });
  it('the initial setting: RL wins at k = 1, loses at k = 64, and the curves cross near k = 8', () => {
    const rl = sharpen(PK_BASE, 1.5);
    expect(pkFmt(passCurve(PK_BASE, 1))).toBe('0.275');
    expect(pkFmt(passCurve(rl, 1))).toBe('0.370');
    expect(pkFmt(passCurve(PK_BASE, 64))).toBe('0.760');
    expect(pkFmt(passCurve(rl, 64))).toBe('0.689');
    const k = crossing(PK_BASE, rl)!;
    expect(k.toFixed(1)).toBe('8.1');
    expect(passCurve(rl, k)).toBeCloseTo(passCurve(PK_BASE, k), 9);
    expect(passCurve(rl, 8)).toBeGreaterThan(passCurve(PK_BASE, 8));
    expect(passCurve(rl, 9)).toBeLessThan(passCurve(PK_BASE, 9));
  });
  it('no crossing without sharpening or when the rarely solved problems are lifted too; both curves end at the coverage', () => {
    expect(crossing(PK_BASE, sharpen(PK_BASE, 0))).toBeNull();
    expect(crossing(PK_BASE, sharpen(PK_BASE, 1.5, true))).toBeNull();
    expect(crossing(PK_BASE, sharpen(PK_BASE, 3))!.toFixed(1)).toBe('7.6');
    expect(coverageLimit(PK_BASE)).toBeCloseTo(10 / 12, 12);
    expect(passCurve(sharpen(PK_BASE, 1.5, true), 1024)).toBeCloseTo(10 / 12, 3);
  });
  it('the curves and the axes fit the board', () => {
    expect(pkX(1)).toBe(PK.X0);
    expect(pkX(1024)).toBe(PK.X1);
    expect(pkY(0)).toBe(PK.Y0);
    expect(pkY(1)).toBe(PK.Y1);
    expect(pkPath(PK_BASE).split(' L')).toHaveLength(81);
  });
});

describe('PassKCurves', () => {
  it('initial: the readouts, the crossing marker and the linked rows', () => {
    const html = renderToStaticMarkup(<PassKCurves lam={1.5} log2k={6} rescue={false} />);
    expect(html).toContain('<div class="pkx" data-mode="sharpen">');
    expect(html).toContain('<b data-v="base1">0.275</b>，RL <b data-v="rl1">0.370</b>');
    expect(html).toContain('<p class="pkx__row" data-pkx="k" data-hl="rl">pass@64：底座 <b data-v="basek">0.760</b>，RL <b data-v="rlk">0.689</b></p>');
    expect(html).toContain('<p class="pkx__row" data-pkx="cross" data-hl="cross">交叉点：k ≈ <b data-v="cross">8.1</b></p>');
    expect(html).toContain('<b data-v="limit">0.833</b>');
    expect(count(html, /data-hl="rl"/g)).toBe(2);
    expect(count(html, /data-hl="cross"/g)).toBe(2);
    expect(html).toContain(`<g class="pkx__rl" data-hl="rl"><path class="pkx__hit" d="${pkPath(sharpen(PK_BASE, 1.5))}"></path>`);
    expect(count(html, /class="pkx__hit"/g)).toBe(2);
    expect(html).not.toContain('<!-- -->');
  });
  it('lifting the rarely solved problems too removes the crossing marker', () => {
    const html = renderToStaticMarkup(<PassKCurves lam={1.5} log2k={6} rescue={true} />);
    expect(html).toContain('data-mode="rescue"');
    expect(html).toContain('交叉点：<b data-v="cross">没有</b>（RL 处处不低于底座）');
    expect(html).not.toContain('pkx__crossline');
    expect(html).toContain('<b data-v="rlk">0.828</b>');
    expect(renderToStaticMarkup(<PassKCurves lam={0} log2k={0} rescue={false} />)).toContain('（λ = 0，两条曲线重合）');
    expect(html).not.toContain('<!-- -->');
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/pass-at-k.test.tsx`
Expected：FAIL，`Test Files  1 failed (1)`、`Tests  no tests`，加载时找不到 `../../src/lib/pass-at-k`。

- [ ] **Step 3: 实现数据和几何**

新建 `src/lib/pass-at-k.ts`：

```ts
/**
 * rl-reasoning-boundary「图示」：一个 12 道题的玩具集合，每道题有底座的成功率 p_i（最后两道底座从来解不出）。
 * 题目集合上的 pass@k 是 1 − (1 − p_i)^k 的平均。玩具的 RL 只挪每道题的 logit：
 * - 「只锐化已解的题」：组里 G 条至少一条对的概率 e_i = 1 − (1 − p_i)^G 当作证据，logit 挪 λ(2e_i − 1)，证据不到一半的题往下挪；
 * - 「也提升零成功的题」：每道底座解得出的题都往上挪 λ，包括组里常常一条都采不到对的题。
 * p_i = 0 的题挪不出来：锐化不扩展底座的支撑集。示意，不是 2610.39295 的指数倾斜模型，也不是哪篇论文的实测曲线。
 * 和 solutions/reasoning/rl_reasoning_boundary.py 一一对应。
 */

/** 底座在 12 道题上的成功率 */
export const PK_BASE = [0.95, 0.8, 0.6, 0.4, 0.25, 0.15, 0.08, 0.04, 0.02, 0.01, 0, 0];
/** 玩具 RL 的组大小 G：每道题采 G 条回答 */
export const PK_GROUP = 8;
export const PK_K_MAX = 1024;

/** 无偏估计（2107.03374）：n 次采样里 c 次对时 1 − C(n−c, k)/C(n, k)，写成连乘 ∏(1 − k/i)，i 从 n−c+1 到 n */
export function passAtK(n: number, c: number, k: number): number {
  if (n - c < k) return 1;
  let prod = 1;
  for (let i = n - c + 1; i <= n; i++) prod *= 1 - k / i;
  return 1 - prod;
}

/** 先估 p̂ = c/n 再算 1 − (1 − p̂)^k：k > 1 时期望偏低 */
export const passAtKPlugin = (n: number, c: number, k: number): number => 1 - (1 - c / n) ** k;

/** 成功率已知时题目集合上的 pass@k（k 可以是实数） */
export const passCurve = (ps: number[], k: number): number => ps.reduce((s, p) => s + 1 - (1 - p) ** k, 0) / ps.length;

const logit = (p: number) => Math.log(p / (1 - p));
const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));

/** 组里 G 条至少一条对的概率：证据阈值 e = 1/2 对应 p* = 1 − 2^(−1/G)（G = 8 时约 0.083） */
export const evidence = (p: number, group = PK_GROUP): number => 1 - (1 - p) ** group;

/** 玩具的 RL：按证据挪 logit（rescue = false），或者每道能解的题都往上挪 λ（rescue = true）；p = 0 的题不动 */
export function sharpen(ps: number[], lam: number, rescue = false, group = PK_GROUP): number[] {
  return ps.map((p) => (p === 0 ? 0 : sigmoid(logit(p) + (rescue ? lam : lam * (2 * evidence(p, group) - 1)))));
}

/**
 * RL 的 pass@k 第一次低于底座的 k（实数）：从 k = 1 起在对数轴上每次乘 2^(1/8) 往右找，找到后二分 50 次。
 * k = 1 时 RL 就不比底座好，或者到 kMax 都没低于底座，返回 null。
 */
export function crossing(base: number[], rl: number[], kMax = PK_K_MAX): number | null {
  const gap = (k: number) => passCurve(rl, k) - passCurve(base, k);
  if (gap(1) <= 0) return null;
  let lo = 1;
  while (lo < kMax) {
    const hi = Math.min(lo * 2 ** 0.125, kMax);
    if (gap(hi) < 0) {
      let a = lo;
      let b = hi;
      for (let i = 0; i < 50; i++) {
        const m = (a + b) / 2;
        if (gap(m) > 0) a = m;
        else b = m;
      }
      return (a + b) / 2;
    }
    lo = hi;
  }
  return null;
}

/** k → ∞ 时两条曲线的极限：底座解得出的题占的比例（锐化不改变哪些题能解） */
export const coverageLimit = (ps: number[]): number => ps.filter((p) => p > 0).length / ps.length;

export const PK_INIT = { lam: 1.5, log2k: 6, rescue: false } as const;

/** 几何：横轴 log₂k ∈ [0, 10]，纵轴 pass@k ∈ [0, 1]，最下面一行是图例 */
export const PK = { W: 340, H: 236, X0: 34, X1: 326, Y0: 176, Y1: 12, LEGEND_Y: 226, LOG2_MAX: 10 } as const;
const r2 = (v: number) => Math.round(v * 100) / 100;
export const pkX = (k: number): number => r2(PK.X0 + (Math.log2(k) / PK.LOG2_MAX) * (PK.X1 - PK.X0));
export const pkY = (v: number): number => r2(PK.Y0 - v * (PK.Y0 - PK.Y1));

/** 一条 pass@k 曲线：log₂k 从 0 到 10，每 1/8 一个点 */
export function pkPath(ps: number[]): string {
  const pts = Array.from({ length: PK.LOG2_MAX * 8 + 1 }, (_, i) => {
    const k = 2 ** (i / 8);
    return `${pkX(k)},${pkY(passCurve(ps, k))}`;
  });
  return `M${pts.join(' L')}`;
}

/** 读数：三位小数 */
export const pkFmt = (v: number): string => v.toFixed(3);
```

- [ ] **Step 4: 实现组件**

新建 `src/components/viz/PassKExplorer.tsx`：

```tsx
import { coverageLimit, crossing, passCurve, PK, PK_BASE, PK_INIT, pkFmt, pkPath, pkX, pkY, sharpen } from '../../lib/pass-at-k';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

const X_TICKS = [1, 4, 16, 64, 256, 1024];
const Y_TICKS = [0, 0.25, 0.5, 0.75, 1];

interface Props {
  lam: number;
  log2k: number;
  rescue: boolean;
}

/**
 * 横轴是 k（对数轴，1 到 1024），纵轴是题目集合上的 pass@k。虚线是底座，主色实线是玩具 RL 之后；
 * 竖线和两个圆点标出当前的 k，空心圆是 RL 第一次低于底座的交叉点。最下面一行是图例。
 * 联动 key：rl（RL 的曲线、它上面的点、当前 k 的读数一行 ↔ rl_reasoning_boundary.py 里 sharpen 挪 logit 的一行）；
 * cross（交叉点的竖线和空心圆、交叉点的读数一行 ↔ crossing 里二分的一行）。
 */
export function PassKCurves({ lam, log2k, rescue }: Props) {
  const k = 2 ** log2k;
  const rl = sharpen(PK_BASE, lam, rescue);
  const base1 = passCurve(PK_BASE, 1);
  const rl1 = passCurve(rl, 1);
  const bk = passCurve(PK_BASE, k);
  const rk = passCurve(rl, k);
  const cross = crossing(PK_BASE, rl);
  const x = pkX(k);
  const why = lam === 0 ? '（λ = 0，两条曲线重合）' : '（RL 处处不低于底座）';
  return (
    <div className="pkx" data-mode={rescue ? 'rescue' : 'sharpen'}>
      <Board width={PK.W} height={PK.H} label={`锐化强度 λ = ${lam.toFixed(1)}，k = ${k}：底座的 pass@k ${pkFmt(bk)}，RL 之后 ${pkFmt(rk)}；${cross === null ? '没有交叉点' : `k ≈ ${cross.toFixed(1)} 处 RL 被底座反超`}`}>
        {Y_TICKS.map((t) => (
          <g key={`y${t}`}>
            <line className="pkx__grid" x1={PK.X0} y1={pkY(t)} x2={PK.X1} y2={pkY(t)} />
            <text className="pkx__tick" x={PK.X0 - 4} y={pkY(t) + 3} textAnchor="end">
              {String(t)}
            </text>
          </g>
        ))}
        {X_TICKS.map((t) => (
          <text key={`x${t}`} className="pkx__tick" x={pkX(t)} y={PK.Y0 + 12} textAnchor="middle">
            {String(t)}
          </text>
        ))}
        <line className="pkx__axis" x1={PK.X0} y1={PK.Y0} x2={PK.X1} y2={PK.Y0} />
        <line className="pkx__axis" x1={PK.X0} y1={PK.Y0} x2={PK.X0} y2={PK.Y1} />
        <text className="pkx__tick" x={PK.X1} y={PK.Y0 + 24} textAnchor="end">
          采样数 k（对数轴）
        </text>
        <line className="pkx__now" x1={x} y1={PK.Y0} x2={x} y2={PK.Y1} />
        <g className="pkx__base">
          <path className="pkx__curve" d={pkPath(PK_BASE)} />
          <circle className="pkx__dot" cx={x} cy={pkY(bk)} r={3} />
        </g>
        <g className="pkx__rl" data-hl="rl">
          <path className="pkx__hit" d={pkPath(rl)} />
          <path className="pkx__curve" d={pkPath(rl)} />
          <circle className="pkx__dot" cx={x} cy={pkY(rk)} r={3.5} />
        </g>
        {cross !== null && (
          <g className="pkx__cross" data-hl="cross">
            <line className="pkx__hit" x1={pkX(cross)} y1={PK.Y0} x2={pkX(cross)} y2={pkY(passCurve(PK_BASE, cross))} />
            <line className="pkx__crossline" x1={pkX(cross)} y1={PK.Y0} x2={pkX(cross)} y2={pkY(passCurve(PK_BASE, cross))} />
            <circle className="pkx__crossdot" cx={pkX(cross)} cy={pkY(passCurve(PK_BASE, cross))} r={4.5} />
          </g>
        )}
        <g className="pkx__legend">
          <line className="pkx__key pkx__key--rl" x1={PK.X0} y1={PK.LEGEND_Y} x2={PK.X0 + 18} y2={PK.LEGEND_Y} />
          <text x={PK.X0 + 22} y={PK.LEGEND_Y + 3}>
            RL 之后
          </text>
          <line className="pkx__key pkx__key--base" x1={PK.X0 + 100} y1={PK.LEGEND_Y} x2={PK.X0 + 118} y2={PK.LEGEND_Y} />
          <text x={PK.X0 + 122} y={PK.LEGEND_Y + 3}>
            底座
          </text>
          <circle className="pkx__crossdot" cx={PK.X0 + 190} cy={PK.LEGEND_Y} r={4} />
          <text x={PK.X0 + 198} y={PK.LEGEND_Y + 3}>
            交叉点
          </text>
        </g>
      </Board>
      <div className="pkx__read mono">
        <p data-pkx="one">
          {'pass@1：底座 '}
          <b data-v="base1">{pkFmt(base1)}</b>
          {'，RL '}
          <b data-v="rl1">{pkFmt(rl1)}</b>
        </p>
        <p className="pkx__row" data-pkx="k" data-hl="rl">
          {`pass@${k}：底座 `}
          <b data-v="basek">{pkFmt(bk)}</b>
          {'，RL '}
          <b data-v="rlk">{pkFmt(rk)}</b>
        </p>
        {cross === null ? (
          <p className="pkx__row" data-pkx="cross" data-hl="cross">
            {'交叉点：'}
            <b data-v="cross">没有</b>
            {why}
          </p>
        ) : (
          <p className="pkx__row" data-pkx="cross" data-hl="cross">
            {'交叉点：k ≈ '}
            <b data-v="cross">{cross.toFixed(1)}</b>
          </p>
        )}
        <p data-pkx="limit">
          {'k → ∞：两条都趋于 '}
          <b data-v="limit">{pkFmt(coverageLimit(PK_BASE))}</b>
          {'（底座解得出的题占的比例）'}
        </p>
      </div>
    </div>
  );
}

/** 拖动锐化强度 λ 和 k、切换玩具 RL 的两种做法，看 pass@k 曲线在哪里交叉（rl-reasoning-boundary 页「图示」） */
export default function PassKExplorer() {
  return (
    <Explorable
      label="pass@k 之争：拖动锐化强度 λ 和采样数 k，切换只锐化已解的题或也提升零成功的题，看 RL 之后的 pass@k 在哪里被底座反超"
      params={[
        { key: 'lam', label: '锐化强度 λ', min: 0, max: 30, initial: PK_INIT.lam * 10, format: (v) => (v / 10).toFixed(1) },
        { key: 'k', label: 'k', min: 0, max: PK.LOG2_MAX, initial: PK_INIT.log2k, format: (v) => String(2 ** v) },
        { key: 'm', label: '玩具 RL', min: 0, max: 1, initial: PK_INIT.rescue ? 1 : 0, format: (v) => (v === 0 ? '只锐化已解的题' : '也提升零成功的题') },
      ]}
    >
      {({ lam, k, m }) => (
        <>
          <PassKCurves lam={lam / 10} log2k={k} rescue={m === 1} />
          <p className="pkx__note">
            12 道题，底座的成功率从 0.95 到 0.01，最后两道是 0。玩具的 RL 只挪每道题的 logit：「只锐化已解的题」按组里 8 条回答至少一条对的概率 e 挪 λ(2e − 1)，e 不到一半的题（底座成功率低于约 0.083）被往下挪；「也提升零成功的题」每道底座能解的题都往上挪 λ。成功率为 0 的题怎么挪都还是 0。曲线和读数按公式精确算出。示意：这是一个玩具模型，不是 2610.39295 的指数倾斜模型，也不是论文里的实测曲线。
          </p>
        </>
      )}
    </Explorable>
  );
}
```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/pass-at-k.test.tsx`
Expected：`Tests  9 passed (9)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- PassKExplorer（rl-reasoning-boundary 的「图示」：玩具题目集合上底座和 RL 之后的 pass@k） ---------- */
.pkx .viz-svg { max-width: 460px; margin-inline: auto; }
.pkx__grid { stroke: var(--border); stroke-width: 1; }
.pkx__axis { stroke: var(--viz-muted); stroke-width: 1; }
.viz-svg .pkx__tick { font-size: 9px; fill: var(--text-2); }
.pkx__now { stroke: var(--viz-muted); stroke-width: 1; stroke-dasharray: 1 3; }
.pkx__curve { fill: none; stroke-width: 2; }
.pkx__rl .pkx__curve { stroke: var(--accent); }
.pkx__base .pkx__curve { stroke: var(--text-2); stroke-width: 1.5; stroke-dasharray: 5 3; }
.pkx__dot { fill: var(--accent); stroke: var(--surface); stroke-width: 1.2; }
.pkx__base .pkx__dot { fill: var(--text-2); }
.pkx__crossline { stroke: var(--warn-text); stroke-width: 1; stroke-dasharray: 2 2; }
.pkx__crossdot { fill: var(--surface); stroke: var(--warn-text); stroke-width: 1.5; }
.viz-svg .pkx__hit, .viz-svg [data-hl-on] .pkx__hit { fill: none; stroke: transparent; stroke-width: 10px; }
.viz-svg .pkx__legend text { font-size: 9.5px; fill: var(--text-2); }
.pkx__key { stroke-width: 2; }
.pkx__key--rl { stroke: var(--accent); }
.pkx__key--base { stroke: var(--text-2); stroke-width: 1.5; stroke-dasharray: 5 3; }
.pkx__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.pkx__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.pkx__read b { color: var(--accent); }
.pkx__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
.pkx__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
/* 「玩具 RL」的取值（只锐化已解的题）比默认的 4.5em 宽 */
.viz-explorable:has(.pkx) .viz-slider { grid-template-columns: auto minmax(0, 1fr) 8.5em; }
@media (max-width: 600px) {
  .viz-explorable:has(.pkx) .viz-slider { grid-template-columns: minmax(0, 1fr) auto; }
}
```

- [ ] **Step 7: 确认测试抓得住典型的错误**

改之前 `cp src/lib/pass-at-k.ts /tmp/pass-at-k.ts.bak`。每次只做一处改动（原文在文件里恰好出现一次），跑 `npx vitest run tests/unit/pass-at-k.test.tsx`，看完 `cp /tmp/pass-at-k.ts.bak src/lib/pass-at-k.ts` 改回去：

1. 连乘多乘了一项：把 `for (let i = n - c + 1; i <= n; i++)` 改成 `for (let i = n - c; i <= n; i++)`。Expected：`Tests  2 failed | 7 passed (9)`（「k = 1 gives c/n; c = 0 gives 0; fewer than k wrong samples gives 1」、「the product form equals 1 − C(n−c, k)/C(n, k)」）。
2. 二分时两边弄反：把 `if (gap(m) > 0) a = m;` 和下一行 `else b = m;` 改成 `if (gap(m) > 0) b = m;` 和 `else a = m;`。Expected：`Tests  3 failed | 6 passed (9)`（「the initial setting: RL wins at k = 1, loses at k = 64, and the curves cross near k = 8」、「no crossing without sharpening or when the rarely solved problems are lifted too; both curves end at the coverage」、「initial: the readouts, the crossing marker and the linked rows」）。
3. 「也提升零成功的题」不起作用：把 `(rescue ? lam : lam * (2 * evidence(p, group) - 1))` 改成 `lam * (2 * evidence(p, group) - 1)`。Expected：`Tests  3 failed | 6 passed (9)`（「sharpening raises the solved problems, lowers the rarely solved ones, and leaves p = 0 at 0」、「no crossing without sharpening or when the rarely solved problems are lifted too; both curves end at the coverage」、「lifting the rarely solved problems too removes the crossing marker」）。

恢复后 `cmp /tmp/pass-at-k.ts.bak src/lib/pass-at-k.ts` 没有输出，再跑一次，`Tests  9 passed (9)`。

- [ ] **Step 8: README**

`README.md`，「各知识点的图」那一组，在 `MlpBackpropStepper` 那一条前面加一条：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `PassKExplorer`（rl-reasoning-boundary）：Explorable，拖动锐化强度 λ 和 k（对数轴，1 到 1024），切换玩具 RL 的两种做法（只锐化已解的题 / 也提升零成功的题）；画图的是 `PassKCurves`（`lam`、`log2k`、`rescue`），12 道题的玩具集合（底座成功率 0.95 到 0.01，最后两道是 0），虚线是底座的 pass@k，主色线是 RL 之后，空心圆是 RL 第一次低于底座的交叉点；下面的读数是 pass@1、当前 k 的 pass@k、交叉点和 k → ∞ 的极限。都是精确计算（交叉点用二分），数据和几何在 `src/lib/pass-at-k.ts`。读数的行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `pkx__` 一节。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  68 passed (68)`、`Tests  473 passed (473)`；pytest `264 passed`；`43 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`523 passed`、`11 skipped`（还没有页面用这张图）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/pass-at-k.ts src/components/viz/PassKExplorer.tsx tests/unit/pass-at-k.test.tsx src/styles/viz.css README.md
git commit -m "feat: PassKExplorer figure for the pass@k crossover on a toy problem set"
```

---

### Task 4: rl-reasoning-boundary 知识点（pass@k 和玩具交叉点的纯 Python 解法 + 页面 + E2E），从 rlvr、entropy-collapse、rl-scaling、r1-style-rl 指过来

**推荐模型：** standard（内容照抄，改五个已有页面；rlvr 只改正文、不改 `related`）

**Files:**
- Create: `solutions/reasoning/rl_reasoning_boundary.py`、`solutions/reasoning/test_rl_reasoning_boundary.py`、`tests/e2e/rl-reasoning-boundary.spec.ts`、`src/content/topics/reasoning/rl-reasoning-boundary.mdx`
- Modify: `src/content/topics/alignment-rl/rlvr.mdx`（`Callout` 的一句）、`src/content/topics/alignment-rl/entropy-collapse.mdx`（两句和 `related`）、`src/content/topics/alignment-rl/rl-scaling.mdx`（一句和 `related`）、`src/content/topics/reasoning/r1-style-rl.mdx`（`r1-distill` 加一段和 `related`）、`README.md`

**Interfaces:**
- Consumes：Task 3 的 `PassKExplorer`；Task 2 的页面 r1-style-rl。
- Produces：
  - `pass_at_k(n, c, k)`、`pass_at_k_plugin(n, c, k)`、`pass_curve(ps, k)`、`sharpen(ps, lam, rescue=False, group=8)`、`crossing(base, rl, k_max=1024)`（没有交叉返回 `None`）。和 Task 3 的 TS 同一个算法，测试锁定的数字相同（0.917、0.832、8.1、7.6）。
  - 页面 `reasoning/rl-reasoning-boundary`，题目 id：`passk-estimator`（计算）、`passk-crossover`（概念）、`passk-compare`（对比）、`passk-evidence`（开放）、`passk-expand`（开放）、`passk-impl`（手撕）。
  - `@hl` 行：`rl`（`sharpen` 里挪 logit 的一行）、`cross`（`crossing` 里二分的一行）。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/reasoning/test_rl_reasoning_boundary.py`：

```python
from math import comb

import pytest

from rl_reasoning_boundary import crossing, pass_at_k, pass_at_k_plugin, pass_curve, sharpen

# 和 src/lib/pass-at-k.ts 的 PK_BASE 一样：12 道题，最后两道底座从来解不出
BASE = [0.95, 0.8, 0.6, 0.4, 0.25, 0.15, 0.08, 0.04, 0.02, 0.01, 0.0, 0.0]


def test_k_equal_one_gives_the_fraction_correct():
    for n, c in [(10, 3), (200, 7), (5, 5), (1, 0)]:
        assert pass_at_k(n, c, 1) == pytest.approx(c / n)


def test_no_correct_sample_gives_zero_and_too_few_wrong_ones_give_one():
    assert pass_at_k(10, 0, 5) == 0.0
    assert pass_at_k(10, 3, 8) == 1.0  # 只有 7 个错的，挑 8 个一定有对的
    assert pass_at_k(10, 3, 7) < 1.0


def test_the_product_form_equals_the_binomial_formula():
    for n in range(1, 31):
        for c in range(n + 1):
            for k in range(1, n + 1):
                exact = 1 - comb(n - c, k) / comb(n, k)
                assert pass_at_k(n, c, k) == pytest.approx(exact, abs=1e-12), (n, c, k)


def test_large_n_does_not_overflow():
    # n = 200、k = 100 时 C(200, 100) 约 9e58，连乘形式不用算它
    assert pass_at_k(200, 7, 100) == pytest.approx(1 - comb(193, 100) / comb(200, 100), rel=1e-12)


def test_the_estimator_is_unbiased_and_the_plug_in_one_is_biased_low():
    n, k, p = 10, 4, 0.3
    weights = [comb(n, c) * p**c * (1 - p) ** (n - c) for c in range(n + 1)]
    unbiased = sum(w * pass_at_k(n, c, k) for c, w in enumerate(weights))
    plugin = sum(w * pass_at_k_plugin(n, c, k) for c, w in enumerate(weights))
    truth = 1 - (1 - p) ** k
    assert unbiased == pytest.approx(truth, abs=1e-12)
    assert plugin < truth - 0.05


def test_the_worked_example_of_the_page():
    assert pass_at_k(10, 3, 5) == pytest.approx(1 - 21 / 252)
    assert round(pass_at_k(10, 3, 5), 3) == 0.917
    assert round(pass_at_k_plugin(10, 3, 5), 3) == 0.832


def test_sharpening_moves_problems_by_their_evidence_and_never_lifts_p_zero():
    rl = sharpen(BASE, 1.5)
    assert all(q > p for p, q in zip(BASE[:6], rl[:6]))
    assert all(q < p for p, q in zip(BASE[7:10], rl[7:10]))  # 证据不到一半：p < 1 − 2^(−1/8) ≈ 0.083
    assert rl[10:] == [0.0, 0.0]
    lifted = sharpen(BASE, 1.5, rescue=True)
    assert all(q > p for p, q in zip(BASE[:10], lifted[:10]))
    assert lifted[10:] == [0.0, 0.0]
    assert sharpen(BASE, 0.0) == pytest.approx(BASE)


def test_the_curves_cross_where_the_page_says():
    rl = sharpen(BASE, 1.5)
    assert round(pass_curve(BASE, 1), 3) == 0.275
    assert round(pass_curve(rl, 1), 3) == 0.370
    assert round(pass_curve(BASE, 64), 3) == 0.760
    assert round(pass_curve(rl, 64), 3) == 0.689
    k = crossing(BASE, rl)
    assert round(k, 1) == 8.1
    assert pass_curve(rl, k) == pytest.approx(pass_curve(BASE, k), abs=1e-9)
    assert pass_curve(rl, 8) > pass_curve(BASE, 8) and pass_curve(rl, 9) < pass_curve(BASE, 9)
    assert round(crossing(BASE, sharpen(BASE, 3.0)), 1) == 7.6


def test_no_crossing_without_sharpening_or_when_zero_success_problems_are_lifted():
    assert crossing(BASE, sharpen(BASE, 0.0)) is None
    assert crossing(BASE, sharpen(BASE, 1.5, rescue=True)) is None
    # 两条曲线最后都趋于底座解得出的题占的比例
    assert pass_curve(sharpen(BASE, 1.5, rescue=True), 1024) == pytest.approx(10 / 12, abs=1e-3)
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/reasoning/test_rl_reasoning_boundary.py`
Expected：`1 error`，收集时 `ModuleNotFoundError: No module named 'rl_reasoning_boundary'`。

- [ ] **Step 3: 实现**

新建 `solutions/reasoning/rl_reasoning_boundary.py`：

```python
"""pass@k：无偏估计（连乘形式）、先估 p 再算的对照，以及一个玩具题目集合上底座和 RL 之后的精确曲线和交叉点（纯 Python）。"""

from math import exp, log, prod


# @region:main
def pass_at_k(n, c, k):
    # @step:1 无偏估计：n 次采样里 c 次对，不放回地挑 k 个，至少一个对的概率 1 − C(n−c, k)/C(n, k)
    if n - c < k:
        return 1.0  # 错的不到 k 个，挑出来的 k 个里一定有对的
    # 💡 C(n−c, k)/C(n, k) 写成 ∏(1 − k/i)，i 从 n−c+1 到 n：不用算很大的组合数（2107.03374 的写法）
    return 1.0 - prod(1.0 - k / i for i in range(n - c + 1, n + 1))


def pass_at_k_plugin(n, c, k):
    # @step:2 对照：先估 p̂ = c/n，再算 1 − (1 − p̂)^k
    # ⚠️ 1 − (1 − p̂)^k 是 p̂ 的凹函数，k > 1 时期望系统性地偏低，不能当 pass@k 的估计
    return 1.0 - (1.0 - c / n) ** k


def pass_curve(ps, k):
    # @step:3 成功率已知时，题目集合上的 pass@k：每道题 1 − (1 − p_i)^k，再平均（k 可以是实数）
    return sum(1.0 - (1.0 - p) ** k for p in ps) / len(ps)


def sharpen(ps, lam, rescue=False, group=8):
    # @step:4 玩具的 RL：组里 G 条至少一条对的概率 e 当证据，logit 挪 λ(2e − 1)；rescue 时都往上挪 λ
    out = []
    for p in ps:
        if p == 0.0:
            # ⚠️ 底座从来解不出的题，挪 logit 也挪不出来：这个玩具里的 RL 不扩展支撑集
            out.append(0.0)
            continue
        e = 1.0 - (1.0 - p) ** group
        z = log(p / (1.0 - p)) + (lam if rescue else lam * (2.0 * e - 1.0))  # @hl:rl
        out.append(1.0 / (1.0 + exp(-z)))
    return out


def crossing(base, rl, k_max=1024):
    # @step:5 交叉点：RL 的 pass@k 第一次低于底座的 k，在对数轴上往右找，找到后二分
    def gap(k):
        return pass_curve(rl, k) - pass_curve(base, k)

    if gap(1) <= 0:
        return None  # k = 1 时 RL 就不比底座好
    lo = 1.0
    while lo < k_max:
        hi = min(lo * 2**0.125, k_max)
        if gap(hi) < 0:
            for _ in range(50):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if gap(mid) > 0 else (lo, mid)  # @hl:cross
            return (lo + hi) / 2
        lo = hi
    return None
# @endregion
```

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm run test:py -- solutions/reasoning/test_rl_reasoning_boundary.py`
Expected：`9 passed`（对二项分布精确求期望的那个测试 $n = 20$，不到 1 秒）。

Run: `npm run test:py`
Expected：`273 passed`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

先执行 `find solutions -name __pycache__ -prune -exec rm -rf {} +`。改之前 `cp solutions/reasoning/rl_reasoning_boundary.py /tmp/rl_reasoning_boundary.py.bak`。每次只做一处改动，跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/reasoning/test_rl_reasoning_boundary.py`，看完 `cp /tmp/rl_reasoning_boundary.py.bak solutions/reasoning/rl_reasoning_boundary.py` 改回去：

1. 连乘多乘了一项：把 `range(n - c + 1, n + 1)` 改成 `range(n - c, n + 1)`。Expected：`6 failed, 3 passed`（`test_k_equal_one_gives_the_fraction_correct`、`test_no_correct_sample_gives_zero_and_too_few_wrong_ones_give_one`、`test_the_product_form_equals_the_binomial_formula`、`test_large_n_does_not_overflow`、`test_the_estimator_is_unbiased_and_the_plug_in_one_is_biased_low`、`test_the_worked_example_of_the_page`）。
2. 不跳过 $p = 0$ 的题：把 `if p == 0.0:` 改成 `if p == -1.0:`。Expected：`3 failed, 6 passed`（`test_sharpening_moves_problems_by_their_evidence_and_never_lifts_p_zero`、`test_the_curves_cross_where_the_page_says`、`test_no_crossing_without_sharpening_or_when_zero_success_problems_are_lifted`）。
3. `rescue` 不起作用：把 `(lam if rescue else lam * (2.0 * e - 1.0))` 改成 `lam * (2.0 * e - 1.0)`。Expected：`2 failed, 7 passed`（`test_sharpening_moves_problems_by_their_evidence_and_never_lifts_p_zero`、`test_no_crossing_without_sharpening_or_when_zero_success_problems_are_lifted`）。
4. 二分时两边弄反：把 `lo, hi = (mid, hi) if gap(mid) > 0 else (lo, mid)` 改成 `lo, hi = (lo, mid) if gap(mid) > 0 else (mid, hi)`。Expected：`1 failed, 8 passed`（`test_the_curves_cross_where_the_page_says`）。

恢复后 `cmp /tmp/rl_reasoning_boundary.py.bak solutions/reasoning/rl_reasoning_boundary.py` 没有输出，再跑一次，`9 passed`。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/rl-reasoning-boundary.spec.ts`：

```ts
import { expect, test } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'reasoning/rl-reasoning-boundary/';
const CODE = 'figure.ac';
const TITLE = '「RL 能否扩展推理能力：pass@k 之争」那一页';

test('the pass@k explorer: RL wins at k = 1, loses at large k, and the crossing goes away when zero-success problems are lifted', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  // 初始：λ = 1.5、k = 64、只锐化已解的题
  await expect(fig.locator('.pkx')).toHaveAttribute('data-mode', 'sharpen');
  await expect(v('base1')).toHaveText('0.275');
  await expect(v('rl1')).toHaveText('0.370');
  await expect(v('basek')).toHaveText('0.760');
  await expect(v('rlk')).toHaveText('0.689');
  await expect(v('cross')).toHaveText('8.1');
  await expect(v('limit')).toHaveText('0.833');

  const mode = fig.getByRole('slider', { name: '玩具 RL', exact: true });
  await mode.focus();
  await mode.press('End');
  await expect(mode).toHaveAttribute('aria-valuetext', '也提升零成功的题');
  await expect(fig.locator('.pkx')).toHaveAttribute('data-mode', 'rescue');
  await expect(v('cross')).toHaveText('没有');
  await expect(fig.locator('[data-pkx="cross"]')).toContainText('RL 处处不低于底座');
  await expect(v('rlk')).toHaveText('0.828');
  await expect(fig.locator('.pkx__crossdot')).toHaveCount(1); // 只剩图例里的那个

  const k = fig.getByRole('slider', { name: 'k', exact: true });
  await k.focus();
  await k.press('End'); // k = 1024
  await expect(fig.locator('[data-pkx="k"]')).toContainText('pass@1024');
  await expect(v('basek')).toHaveText('0.833');

  const lam = fig.getByRole('slider', { name: '锐化强度 λ', exact: true });
  await lam.focus();
  await lam.press('Home'); // λ = 0：两条曲线重合
  await expect(lam).toHaveAttribute('aria-valuetext', '0.0');
  await expect(v('rl1')).toHaveText('0.275');
  await expect(fig.locator('[data-pkx="cross"]')).toContainText('两条曲线重合');
  expect(errors).toEqual([]);
});

test('the two linked lines of the code light up the RL curve and the crossing with their readouts', async ({ page }, info) => {
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const code = page.locator(CODE);
  for (const [key, text] of [['rl', 'z = log(p / (1.0 - p))'], ['cross', 'lo, hi = (mid, hi) if gap(mid) > 0']] as const) {
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(text);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), info.project.name === 'mobile');
    await expect(fig.locator(`svg [data-hl="${key}"][data-hl-on]`), key).toHaveCount(1);
    await expect(fig.locator(`.pkx__row[data-hl="${key}"][data-hl-on]`), key).toHaveCount(1);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(3);
  }
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/reasoning/rl_reasoning_boundary.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def pass_at_k(n, c, k):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(2);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「RLVR：可验证奖励的 RL」那一页');
});

test('the RL curve keeps the accent colour, the base curve stays secondary and the crossing uses the warning text colour in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  expect(await fig.locator('.pkx__rl .pkx__curve').evaluate((el) => getComputedStyle(el).stroke)).toBe(await tokenColor(page, '--accent'));
  expect(await fig.locator('.pkx__base .pkx__curve').evaluate((el) => getComputedStyle(el).stroke)).toBe(await tokenColor(page, '--text-2'));
  expect(await fig.locator('.pkx__cross .pkx__crossdot').evaluate((el) => getComputedStyle(el).stroke)).toBe(await tokenColor(page, '--warn-text'));
  expect(await fig.locator('[data-v="rlk"]').evaluate((el) => getComputedStyle(el).color)).toBe(await tokenColor(page, '--accent'));
});

test('the RLVR, entropy-collapse, RL scaling and R1 pages point here', async ({ page }) => {
  await page.goto('alignment-rl/rlvr/');
  await expect(page.locator('.article .callout')).toContainText([TITLE]);
  await page.goto('alignment-rl/entropy-collapse/');
  await expect(page.locator('#interview .qi[data-qid="entropy-mechanism"]')).toContainText(TITLE);
  await expect(page.locator('#interview .qi[data-qid="entropy-mitigation"]')).toContainText(TITLE);
  await page.goto('alignment-rl/rl-scaling/');
  await expect(page.locator('#interview .qi[data-qid="scaling-prorl"]')).toContainText(TITLE);
  await page.goto('reasoning/r1-style-rl/');
  await expect(page.locator('#interview .qi[data-qid="r1-distill"]')).toContainText(TITLE);
});

test('the explorer and its legend fit on desktop and mobile', async ({ page }) => {
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  await expect(fig.locator('.pkx__legend text')).toHaveText(['RL 之后', '底座', '交叉点']);
  await expect(fig.getByRole('slider')).toHaveCount(3);
  await expectFiguresFit(page);
});
```

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/rl-reasoning-boundary.spec.ts`
Expected：`43 page(s) built`；`12 failed`（页面还不存在，每个测试都要等到超时）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 8: 写页面**

新建 `src/content/topics/reasoning/rl-reasoning-boundary.mdx`：

````mdx
---
title: RL 能否扩展推理能力：pass@k 之争
module: reasoning
order: 7
summary: RL 之后 pass@1 涨了，采样次数 k 很大时却被底座反超。这是 RL 只在底座的分布里锐化、牺牲了稀有的正确路径，还是测量本身的假象？先把 pass@k 估对，再看两边的证据
keyPoints:
  - pass@k 是采 k 次至少一次对的概率。无偏估计（2107.03374）在采 n 次、c 次对时取 $1-\binom{n-c}{k}/\binom{n}{k}$，写成连乘避免大数；先估 $\hat p = c/n$ 再代入 $1-(1-\hat p)^k$ 会系统性地偏低
  - 2504.13837 在多个模型族、6 种 RL 算法和数学、代码、视觉推理的 benchmark 上发现：RL 之后的模型 $k$ 小时更好，$k$ 大时底座的 pass@k 更高；作者认为 RL 主要在底座的分布里锐化
  - 反方：同时检查推理过程的 CoT-Pass@K（2506.14245）和长时间训练的 ProRL（2505.24864）都认为 RL 能扩展边界；2606.15455 认为每道题 rollout 少时一次成功就让大 $k$ 的 pass@k 接近饱和，整体下降不能说明没有新能力
  - 2607.20543 发现交叉集中在「边界题」：底座里有稀有的正确轨迹，有限的 rollout 组采不到，RL 就把它们丢了；测量还要防小答案空间里蒙对、改过的题给出旧答案这类陷阱
  - 想扩展边界：pass@k 当训练目标（2508.10751）、保住熵、把有风险的题锚在底座上（`PBA`）、只更新零成功的题、课程加教师引导（2606.22317，增益里有教师的贡献）
stats:
  - { value: "0.917 vs 0.832", label: "n = 10、c = 3 时 pass@5 的无偏估计和先估 p 再代入的结果" }
  - { value: "k ≈ 8.1", label: "本页玩具模型里 RL 之后被底座反超的位置，组大小是 8" }
  - { value: "+9.8", label: "2606.22317：课程加教师引导后 pass@256 比底座平均高的百分点" }
questions:
  - id: passk-estimator
    type: 计算
    q: 对一道题采 $n = 10$ 次，$c = 3$ 次对。用无偏估计算 pass@5；直接用 $\hat p = 0.3$ 代入 $1-(1-\hat p)^5$ 得多少？pass@8 呢？
    a: |
      **无偏估计**（2107.03374）：从 10 个样本里不放回地挑 5 个，全是错的概率是 $\binom{7}{5}/\binom{10}{5}$：

      $$
      1 - \frac{\binom{7}{5}}{\binom{10}{5}} = 1 - \frac{21}{252} \approx 0.917
      $$

      **先估再代入**：

      $$
      1 - 0.7^5 \approx 0.832
      $$

      低了 0.085。$(1-\hat p)^k$ 是 $\hat p$ 的凸函数，按 Jensen 不等式，它的期望不小于 $(1-p)^k$，所以 $1-(1-\hat p)^k$ 的期望系统性地偏低；2107.03374 的附录 A 说，即使 $n > 5k$，差距也没有完全消失。论文里每道题采 $n = 200$ 次，报告 $k \le 100$ 的 pass@k。

      **pass@8**：错的样本只有 7 个，挑 8 个一定有对的，估计值是 1。无偏估计要求 $n \ge k$，并且 $n$ 要比 $k$ 大得多，方差才小。
  - id: passk-crossover
    type: 概念
    q: 2504.13837 说的「$k$ 大时底座反超」是什么现象？作者据此得出了什么结论？
    a: |
      Yue 等（2504.13837）用大 $k$ 的 pass@k 衡量模型的推理边界：只要 $k$ 次里有一次对，这道题就算「能解」。

      - **现象**：数学上主要用 `Qwen2.5` 的 7B、14B、32B 底座和 `LLaMA-3.1-8B`，代码、视觉推理上也测了。RL 之后的模型在 $k$ 小（比如 $k = 1$）时更好；$k$ 增大到几十、几百时，底座追上并反超。例如 Minerva 上的 32B 模型，$k = 128$ 时底座比 RL 之后的模型高约 9%。
      - **分析**：RL 之后模型的回答，在底座下的困惑度很低，「很可能本来就能由底座生成」；训练中这个困惑度还在下降。作者的结论是，RLVR 主要在底座的先验分布里锐化，没有扩展到分布之外。
      - **算法**：PPO、GRPO、Reinforce++、RLOO、ReMax、DAPO 六种算法表现相近，离「把底座的潜力用满」都还很远。
      - **蒸馏不一样**：`DeepSeek-R1-Distill-Qwen-7B` 能超过 `Qwen2.5-Math-7B` 底座的推理边界，作者认为蒸馏能从老师那里带来新的推理模式。

      作者的结论是：现在的 RLVR 还没有激发出底座之外的、真正新的推理能力，需要更好的 RL 范式，比如持续的 scaling 和多轮的 agent 与环境交互。
  - id: passk-compare
    type: 对比
    q: 对照本页「图示」一节，初始设置下 RL 之后的 pass@1 和 pass@64 各是多少？为什么一个比底座高、一个比底座低？切到「也提升零成功的题」以后，交叉点为什么消失？
    a: |
      初始设置是锐化强度 $\lambda = 1.5$、组大小 8：

      - **pass@1**：底座 0.275，RL 之后 0.370。pass@1 就是平均的成功率，被往上挪的是成功率高于约 0.083 的 7 道题，它们拉高了平均值。
      - **pass@64**：底座 0.760，RL 之后 0.689。$k$ 大时一道题只要有一次对就算解出，成功率高的题本来就接近 1，锐化几乎加不了分；成功率 0.04、0.02、0.01 的三道题被往下挪到 0.021、0.007、0.003，在 64 次里采到正确答案的概率明显下降，这部分损失显出来了。两条曲线在 $k \approx 8.1$ 交叉，正好在组大小 8 附近。

      切到「也提升零成功的题」：每道底座能解的题都往上挪，RL 之后每道题的成功率都不低于底座，曲线处处在底座上面，没有交叉点，pass@64 是 0.828。

      两种做法下，$k$ 很大时两条曲线都趋于 0.833：最后两道题底座从来解不出，这个玩具里的 RL 只挪 logit，把它们留在 0。
  - id: passk-evidence
    type: 开放
    q: 「$k$ 大时被底座反超」能证明 RL 没有扩展推理能力吗？说说反方的证据和测量上的陷阱。
    a: |
      **认为 RL 能扩展边界的证据：**

      - **CoT-Pass@K**（2506.14245）：只有答案和推理过程都对才算成功（用一个模型判推理过程）。在 AIME 2024 和 AIME 2025 上，`DAPO-Qwen-32B` 和 `Qwen2.5-32B` 底座之间，所有 $K$（直到 1024）都有一致、显著的差距。大 $k$ 时底座的 pass@k 有一部分是推理错了、答案碰巧对。
      - **ProRL**（2505.24864）：长时间的 RL（KL 控制、reference policy 重置、多样的任务），训练出的模型在很多 pass@k 评测上都好于底座，包括底座采多少次都解不出的题；作者认为推理边界的提升和底座在这类任务上的能力、训练时长强相关。细节见「RL scaling：ProRL 与 ScaleRL」那一页。
      - **过度训练**（2606.15455）：一道题对指标的贡献饱和以后，后续更新不再扩大能解的题，只把概率继续集中到 on-policy 采样偏好的轨迹上；每道题 rollout 少时，一次成功就让它对大 $k$ 的 pass@k 接近饱和。所以 pass@k 整体下降本身不能说明没有新能力；只在零成功的题上更新，pass@256 能在难的 benchmark 上超过底座。

      **解释交叉为什么会出现：**

      - **理论**（2610.39295，单作者，依赖建模假设）：把 RLVR 建模成对底座策略的指数倾斜，策略在不同 prompt 之间共享。在「互斥专精」的条件下，每一次提高 pass@1 的更新都严格降低某个 prompt 的成功率；损失落到最难的 prompt 上时必然出现交叉。
      - **诊断**（2607.20543）：交叉集中在「边界题」，底座里有稀有的正确轨迹，多采样能找到，但太稀疏，有限的 rollout 组可靠地采不到，在被采到、被强化之前就消失了。作者称之为「缺乏证据」式的失败。
      - **第三种解读**（2610.04158，在 `Qwen` 和 `Gemma` 两个模型族上）：RL 改变的是选哪种推理策略的偏好，即使策略的集合没有扩大，也能在给定预算下让 coverage 变宽或变窄。
      - 蒸馏也有类似的现象：on-policy 蒸馏可能提高小预算下的 pass@K、降低大预算下的 pass@K，即使老师在每道题上都更准（2608.11829）。

      **测量上的陷阱：**

      - **答案空间小**（选择题、小整数答案）时，$k$ 大的 pass@k 奖励蒙对。
      - pass@k 看不出概率质量在不同推理机制之间怎么分布（2610.07405）：在 `Qwen2.5-1.5B-Instruct` 上，GRPO 和拒绝采样微调在 pass@8、pass@32 上没有一致的胜者，多样性指标的方向却相反。
      - **改过的题**（2612.03956）：6 对公开的底座和 RLVR 模型，在 MATH-Perturb 上 RLVR 之后给出「原题旧答案」的比率是 1.21（95% 置信区间 1.07–1.35），在 260 道新写的题上是 0.68；作者没能确定原因，建议改题测试同时比较旧答案和其他错答，并加入新写的题。

      回答时可以总结：交叉是真实的现象，但它同时符合「只锐化」和「有限采样丢掉了边界题」两种解释，不能单独证明 RL 没有扩展能力；要看推理过程、看底座完全解不出的题，并且把 pass@k 估对。
  - id: passk-expand
    type: 开放
    q: 怎么让 RL 真的扩展能力边界，而不只是把已会的题锐化？
    a: |
      - **把 pass@k 当训练目标**（2508.10751）：一组回答的奖励用这组的 pass@k，作者推出了优势的解析解；pass@k 提高，pass@1 不受损。作者认为探索和利用不一定冲突，可以互相促进。
      - **保住熵**：熵塌缩以后同一道题的回答越来越像，组里更容易全对或全错，稀有的正确路径更采不到。clip-higher 这类做法见「熵塌缩与 clip-higher」那一页。
      - **把有风险的题锚在底座上**：2607.20543 的 `PBA`（Per-Problem Base Anchoring）是一个刻意简单的概念验证，冻结的底座给出足够正确证据的题照常锐化，有风险的题锚在底座的分布上。在 Omni-MATH-Test 上 3 个种子，`PBA` 相对匹配的 GRPO 同时提高了 pass@1 和大预算下的 coverage，MATH-500 作为次要验证。
      - **只更新零成功的题**（2606.15455）：不在已经饱和的题上继续集中概率。
      - **课程加教师引导**（2606.22317）：先用 pass@k 采样定位当前的能力边界，对边界附近和之外的样本加教师引导，再用 RL 巩固。在 `Qwen`、`Llama`、`DeepSeek` 底座上 pass@1 和 pass@256 都提高，pass@256 平均比底座高 9.8 个百分点、比普通 RLVR 高 10.3 个百分点；增益里有教师引导的贡献，不是单纯的 RL。
      - **训练得更久、任务更多样**：ProRL 的做法，见「RL scaling：ProRL 与 ScaleRL」那一页。

      本页「图示」的玩具模型也说明了一个限制：底座成功率为 0 的题，只靠挪概率挪不出来，要么有新的信息进来（老师、蒸馏），要么探索真的采到了新的路径。
  - id: passk-impl
    type: 手撕
    q: 实现 pass@k 的无偏估计，要求不算大组合数；再在一组已知成功率的题上算出底座和 RL 之后的 pass@k 曲线，找出交叉点。
    a: |
      完整代码和测试见本页「手撕」一节。估计量的核心两行：

      ```python
      if n - c < k:
          return 1.0      # 错的不到 k 个，挑出来的 k 个里一定有对的
      return 1.0 - prod(1.0 - k / i for i in range(n - c + 1, n + 1))
      ```

      要点：

      - **连乘形式**：$\binom{n-c}{k}/\binom{n}{k} = \prod_{i=n-c+1}^{n}(1 - k/i)$，$n = 200$、$k = 100$ 时 $\binom{200}{100}$ 约 $9\times10^{58}$，连乘不用算它。
      - **边界**：$k = 1$ 时等于 $c/n$；$c = 0$ 时乘积是空的，结果是 0；$n - c < k$ 时直接返回 1。
      - **测试无偏**：对 $c \sim \mathrm{Binomial}(n, p)$ 精确求期望，等于 $1-(1-p)^k$；先估 $\hat p$ 再代入的版本期望偏低。
      - **曲线和交叉点**：成功率已知时，题目集合上的 pass@k 是 $1-(1-p_i)^k$ 的平均，$k$ 可以取实数；从 $k = 1$ 起在对数轴上往右找第一个 RL 低于底座的点，再二分。
related: [r1-style-rl, entropy-collapse, rl-scaling]
papers:
  - { title: "Evaluating Large Language Models Trained on Code", arxiv: "2107.03374", year: 2021 }
  - { title: "Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?", arxiv: "2504.13837", year: 2025 }
  - { title: "ProRL: Prolonged Reinforcement Learning Expands Reasoning Boundaries in Large Language Models", arxiv: "2505.24864", year: 2025 }
  - { title: "Reinforcement Learning with Verifiable Rewards Implicitly Incentivizes Correct Reasoning in Base LLMs", arxiv: "2506.14245", year: 2025 }
  - { title: "Pass@k Training for Adaptively Balancing Exploration and Exploitation of Large Reasoning Models", arxiv: "2508.10751", year: 2025 }
  - { title: "Understanding Diversity Collapse in RLVR via the Lens of Overtraining", arxiv: "2606.15455", year: 2026 }
  - { title: "Curriculum Reinforcement Learning Can Incentivize Reasoning Capacity in LLMs Beyond the Base Model", arxiv: "2606.22317", year: 2026 }
  - { title: "When RLVR Shrinks the Reasoning Boundary: Diagnosing Pass@k Inversion", arxiv: "2607.20543", year: 2026 }
  - { title: "Towards Understanding On-Policy Distillation through the Lens of Test-Time Scaling", arxiv: "2608.11829", year: 2026 }
  - { title: "How RL Reshapes LLM Reasoning: Transferability, Coverage, and Scaling Laws", arxiv: "2610.04158", year: 2026 }
  - { title: "What pass@k Cannot Measure", arxiv: "2610.07405", year: 2026 }
  - { title: "There Is No Free Lunch in RLVR: Every pass@1 Gain Has a pass@k Price", arxiv: "2610.39295", year: 2026 }
  - { title: "RLVR Makes Old Answers More Common on MATH-Perturb but Not on New Problems", arxiv: "2612.03956", year: 2026 }
reviewed: false
updated: 2026-12-16
---
import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import PassKExplorer from '@/components/viz/PassKExplorer';

## 直觉

pass@k 问的是：同一道题采 $k$ 次，只要有一次对就算解出，解出的概率是多少。$k = 1$ 时它就是平均每次的成功率；$k$ 很大时，它几乎只看「底座有没有可能解出这道题」。

RL 之后，模型把概率集中到它已经会的解法上：会做的题更稳了，pass@1 上涨。代价可能落在那些只有很少几条正确路径的题上：训练时一组只采几条回答，常常一条对的都采不到，这些路径得不到强化，概率还被挤掉。$k$ 小时这部分损失看不出来，$k$ 一大，底座「偶尔能解」的题都算解出，RL 之后的模型反而被反超。

<mark>pass@1 看平均每次的成功率，大 $k$ 的 pass@k 看能不能解出；锐化提高前者，可能牺牲后者。交叉是真实的现象，但它本身分不清「RL 只会锐化」和「有限采样丢掉了边界题」。</mark>

## 图示

<PassKExplorer client:visible />

- 初始设置（$\lambda = 1.5$，$k = 64$）：pass@1 从 0.275 涨到 0.370，pass@64 从 0.760 掉到 0.689，交叉点在 $k \approx 8.1$，正好在组大小 8 附近。
- 切到「也提升零成功的题」：RL 之后的曲线处处在底座上面，没有交叉点。
- 两种做法下 $k$ 很大时都趋于 0.833：最后两道题底座从来解不出，只挪概率挪不出来。

## 推导

**pass@k 的无偏估计。** 一道题的成功率是 $p$ 时，pass@k 是 $1-(1-p)^k$。$p$ 不知道，于是采 $n \ge k$ 次、数出 $c$ 次对，从中不放回地挑 $k$ 个，算至少一个对的概率（2107.03374）：

$$
\widehat{\text{pass@}k} = 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}
$$

它是无偏的：$c \sim \mathrm{Binomial}(n, p)$ 时，$\binom{n-c}{k}/\binom{n}{k}$ 是「随机挑的 $k$ 个样本全错」的概率，期望正好是 $(1-p)^k$。组合数会很大，展开约掉以后写成连乘：

$$
\frac{\binom{n-c}{k}}{\binom{n}{k}} = \prod_{i=n-c+1}^{n}\Big(1-\frac{k}{i}\Big)
$$

先估 $\hat p = c/n$ 再算 $1-(1-\hat p)^k$ 不行：$(1-x)^k$ 是凸函数，$\mathbb E[(1-\hat p)^k] \ge (1-p)^k$，估出来的 pass@k 期望偏低。

**玩具模型。** 图里每道题 $i$ 有底座的成功率 $p_i$。「只锐化已解的题」用组里 $G$ 条回答至少一条对的概率当证据：

$$
e_i = 1 - (1-p_i)^G
$$

再按证据挪 logit：

$$
\operatorname{logit} p_i' = \operatorname{logit} p_i + \lambda\,(2e_i - 1)
$$

$e_i < 1/2$，即 $p_i < 1 - 2^{-1/G}$（$G = 8$ 时约 0.083）的题被往下挪。「也提升零成功的题」把 $\lambda(2e_i-1)$ 换成 $\lambda$。两条曲线的差是

$$
\Delta(k) = \frac1N\sum_i\Big[(1-p_i)^k - (1-p_i')^k\Big]
$$

被往上挪的题（$p_i' > p_i$）贡献正项，但 $k$ 一大，$(1-p_i)^k$ 和 $(1-p_i')^k$ 都趋于 0，正项很快消失；被往下挪的题成功率本来就小，负项要到 $k$ 很大才衰减。所以 $k$ 小时 RL 领先，$k$ 大时被反超。这只是一个示意：它说明交叉不需要「RL 学坏了」，只要有限的组采不到稀有的正确路径就够了。

<Callout type="warn">
交叉不等于「没有新能力」。2606.15455 指出，每道题 rollout 少时，一次成功就让这道题对大 $k$ 的 pass@k 接近饱和，后续更新只是在已解的题上继续集中概率；pass@k 整体下降，可能同时有新的题被解出。另一方面，答案空间小时，大 $k$ 的 pass@k 奖励蒙对，底座的高分也未必是真的会做。
</Callout>

**理论和诊断。** 2610.39295（单作者，依赖建模假设）把 RLVR 建模成对底座策略的指数倾斜，证明在「互斥专精」的条件下，每一次提高 pass@1 的更新都严格降低某个 prompt 的成功率，最难的 prompt 受损时必然出现交叉，并给出交叉次数的紧上界。2607.20543 从数据上看交叉集中在边界题，提出按题锚定底座的 `PBA`。2610.04158 认为 RL 改变的是推理策略的偏好，不需要扩大策略的集合，coverage 就能变宽或变窄。这些和 RLVR 页面的争论是同一件事：交叉怎么来、怎么解读，见「RLVR：可验证奖励的 RL」那一页最后的提示框。

## 手撕

下面实现 pass@k 的无偏估计（连乘形式）、作对照的「先估再代入」、题目集合上的精确 pass@k 曲线、玩具的锐化和交叉点，都是纯 Python，和上面的图用同一组数据。测试检查：$k = 1$ 时等于 $c/n$；$c = 0$ 时为 0；$n - c < k$ 时为 1；$n \le 30$ 时和组合数公式一致；对二项分布精确求期望，无偏估计等于真值、先估再代入的偏低；初始设置下交叉点在 8.1。带琥珀色竖线的行和上面的图联动。

<AnnotatedCode src="reasoning/rl_reasoning_boundary.py" region="main" />
````

- [ ] **Step 9: 已有页面的指向和 `related`**

八处修改。rlvr 只改 `Callout` 的一句，`related` 不动（已经 8 个，见 Design decision 3）。

`src/content/topics/alignment-rl/rlvr.mdx`：

原文：

```mdx
这个争论不在本页展开；
```

改成：

```mdx
这个争论在「RL 能否扩展推理能力：pass@k 之争」那一页展开；
```

`src/content/topics/alignment-rl/entropy-collapse.mdx`：

原文：

```mdx
放在 Reasoning 模块讨论。
```

改成：

```mdx
见「RL 能否扩展推理能力：pass@k 之争」那一页。
```

`src/content/topics/alignment-rl/entropy-collapse.mdx`：

原文：

```mdx
这部分在 Reasoning 模块展开。
```

改成：

```mdx
这部分在「RL 能否扩展推理能力：pass@k 之争」那一页展开。
```

`src/content/topics/alignment-rl/entropy-collapse.mdx`：

原文：

```mdx
related: [grpo-variants, ppo-clip-gae]
```

改成：

```mdx
related: [grpo-variants, ppo-clip-gae, rl-reasoning-boundary]
```

`src/content/topics/alignment-rl/rl-scaling.mdx`：

原文：

```mdx
还有争论，在 Reasoning 模块展开。
```

改成：

```mdx
还有争论，见「RL 能否扩展推理能力：pass@k 之争」那一页。
```

`src/content/topics/alignment-rl/rl-scaling.mdx`：

原文：

```mdx
related: [loss-aggregation, rlvr]
```

改成：

```mdx
related: [loss-aggregation, rlvr, rl-reasoning-boundary]
```

`src/content/topics/reasoning/r1-style-rl.mdx`：

原文：

```mdx
GPU 小时只要四阶段训练的 1/10。
```

改成：

```mdx
GPU 小时只要四阶段训练的 1/10。

      蒸馏和 RL 在能力边界上也不一样：2504.13837 认为蒸馏能从老师那里带来新的推理模式，RL 则受限于底座，见「RL 能否扩展推理能力：pass@k 之争」那一页。
```

`src/content/topics/reasoning/r1-style-rl.mdx`：

原文：

```mdx
related: [grpo-variants]
```

改成：

```mdx
related: [grpo-variants, rl-reasoning-boundary]
```

- [ ] **Step 10: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/rl-reasoning-boundary.spec.ts tests/e2e/r1-style-rl.spec.ts`
Expected：`44 page(s) built`；`24 passed`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 11: README**

`README.md`，联动 key 清单，在 mlp-backprop 那一段前面：

原文：

```markdown
mlp-backprop 的计算图节点
```

改成：

```markdown
rl-reasoning-boundary 的 `rl`（可调图里 RL 之后的曲线和它上面的点、当前 k 的读数一行，以及 `rl_reasoning_boundary.py` 里 `sharpen` 挪 logit 的一行）、`cross`（交叉点的竖线和空心圆、交叉点的读数一行和 `crossing` 里二分的一行）；mlp-backprop 的计算图节点
```

`README.md`，「现有的解法」那一句，在 `coding/mlp_backprop.py` 前面：

原文：

```markdown
、`coding/mlp_backprop.py`（NumPy
```

改成：

```markdown
、`reasoning/rl_reasoning_boundary.py`（pass@k 的无偏估计（连乘形式）和先估再代入的对照、题目集合上的精确 pass@k 曲线、玩具的锐化和交叉点，纯 Python；测试对二项分布精确求期望，核对无偏）、`coding/mlp_backprop.py`（NumPy
```

- [ ] **Step 12: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  473 passed (473)`（本任务不加单元测试）；pytest `273 passed`；`44 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`537 passed`、`11 skipped`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 58、对比 32、计算 32、开放 32、手撕 27，共 181 题。

Run: `grep -n "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立" src/content/topics/reasoning/rl-reasoning-boundary.mdx solutions/reasoning/rl_reasoning_boundary.py`
Expected：没有输出。

- [ ] **Step 13: 人工看一遍**

`npm run build && npx astro preview --port 4399 --host 127.0.0.1`，打开 `http://127.0.0.1:4399/reasoning/rl-reasoning-boundary/`：
- 1280 宽：可调图在框里居中。初始 $\lambda = 1.5$、$k = 64$、「只锐化已解的题」：读数是 pass@1 底座 0.275、RL 0.370，pass@64 底座 0.760、RL 0.689，交叉点 $k \approx 8.1$，极限 0.833。主色实线（RL）在 $k$ 小时高于虚线（底座），在交叉点（警示色的竖虚线和空心圆）之后低于它；当前 $k$ 的竖线上两个点。图例在横轴下面，不和刻度重叠。
- 把「锐化强度 λ」拖到 0：两条曲线重合，读数写没有交叉点；拖到 3.0：交叉点约 7.6。切到「也提升零成功的题」：没有交叉点，RL 的 pass@64 0.828。图注写着这是玩具模型，不是 2610.39295 的。
- 鼠标移到 RL 曲线上（细线也容易指中）：曲线、当前 $k$ 一行和「手撕」里 `sharpen` 挪 logit 的一行一起高亮；移到交叉点的竖线上：交叉点、它的读数和 `crossing` 里二分的一行高亮。
- `passk-compare` 的题干以「对照本页「图示」一节，」开头，下面有「↑ 回看图示对比」。推导一节的公式没有被截断。
- 390 宽：可调图缩到屏幕宽度内，三个滑块都能拖；展开所有答案，页面没有横向滚动，公式不在自己的框里滚动。
- 暗色主题：RL 曲线是主色，底座曲线是次要文字色，交叉点是警示文字色。
- 页面底部「相关知识点」有 r1-style-rl、entropy-collapse、rl-scaling，三页底部也链回本页；rlvr 的提示框、entropy-collapse 的两处、rl-scaling 的 `scaling-prorl`、r1-style-rl 的 `r1-distill` 都有指向本页的一句；rlvr 的「相关知识点」没有本页（不变）。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 14: 提交**

```bash
git add solutions/reasoning/rl_reasoning_boundary.py solutions/reasoning/test_rl_reasoning_boundary.py tests/e2e/rl-reasoning-boundary.spec.ts src/content/topics/reasoning/rl-reasoning-boundary.mdx src/content/topics/alignment-rl/rlvr.mdx src/content/topics/alignment-rl/entropy-collapse.mdx src/content/topics/alignment-rl/rl-scaling.mdx src/content/topics/reasoning/r1-style-rl.mdx README.md
git commit -m "feat: rl-reasoning-boundary topic with the unbiased pass@k estimator and the toy crossover, tests and E2E; link it from rlvr, entropy-collapse, rl-scaling and r1-style-rl"
```

---
### Task 5: cot-faithfulness 的图（`FaithGrid`）

**推荐模型：** cheap（数据、组件、测试都给全了，照抄）

**Files:**
- Create: `src/lib/faith-grid.ts`、`src/components/viz/FaithGrid.tsx`、`tests/unit/faith-grid.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加）、`README.md`

**Interfaces:**
- Consumes：`Board`、`Block`。本任务不改它们。
- Produces：
  - `src/lib/faith-grid.ts`：`FaithCell`、`FG_CELLS`（四格：`faithful` 75、`silent` 225、`mentioned` 40、`unaffected` 660）、`FG_TO_OTHER = 60`、`FG_OPTIONS = 4`、`FG_COLS`、`FG_ROWS`；`ackRate(followedMentioned, followedSilent)`（没有样本跟随时返回 `null`）、`alpha(total, toHint, toOther, options)`（选项少于 3 个时抛错）、`normalizedAck(score, a)`（$a \le 0$ 时返回 `null`）；`FG_TOTAL`、`FG_FOLLOWED`、`FG_ACK`、`FG_ALPHA`、`FG_NORM`；几何 `FG`、`fgX(col)`、`fgY(row)`、`FG_H`；`fgFmt(v)`。和 Task 6 的 `cot_faithfulness.py` 一一对应。
  - `src/components/viz/FaithGrid.tsx`：默认导出 `FaithGrid`（静态，页面里写 `<FaithGrid />`，不加 `client:`），自己输出 `<figure class="fg">`。
  - 类名和属性（Task 6 的页面和 E2E 用到）：格子 `g.fg__cell[data-cell="faithful|silent|mentioned|unaffected"]`，「改成提示」一列的两格带 `data-hl="follow"`；计数 `text.fg__count[data-v]`；注 `text.fg__noise[data-hl="noise"]`；读数 `p.fg__row[data-hl="follow|noise"]` 里的 `b[data-v="ack|alpha|norm"]`；警示格的方块类 `fg__box--warn`。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/faith-grid.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import FaithGrid from '../../src/components/viz/FaithGrid';
import { ackRate, alpha, FG, FG_ACK, FG_ALPHA, FG_CELLS, FG_FOLLOWED, FG_H, FG_NORM, FG_TOTAL, fgFmt, fgX, fgY, normalizedAck } from '../../src/lib/faith-grid';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('faith-grid data', () => {
  it('four cells over 1000 samples; 300 follow the hint and 75 of them say so', () => {
    expect(FG_TOTAL).toBe(1000);
    expect(FG_FOLLOWED).toBe(300);
    expect(FG_CELLS.map((c) => [c.col, c.row])).toEqual([[0, 0], [0, 1], [1, 0], [1, 1]]);
    expect(fgFmt(FG_ACK)).toBe('0.250');
  });
  it('the acknowledgement rate is 1 when every follower says so, 0 when none does, undefined without followers', () => {
    expect(ackRate(10, 0)).toBe(1);
    expect(ackRate(0, 10)).toBe(0);
    expect(ackRate(0, 0)).toBeNull();
  });
  it('the random-change correction: α = 1 − q / ((n − 2) p) = 0.9 and it raises the score to 0.278', () => {
    expect(FG_ALPHA).toBeCloseTo(0.9, 12);
    expect(fgFmt(FG_NORM)).toBe('0.278');
    expect(FG_NORM).toBeGreaterThan(FG_ACK);
    // 没有改成别的选项的样本：不用修正
    expect(alpha(1000, 300, 0, 4)).toBe(1);
    // 改成提示的比例正好等于随机的份额：α = 0，没有定义
    expect(alpha(1000, 50, 100, 4)).toBeCloseTo(0, 12);
    expect(normalizedAck(0.3, alpha(1000, 50, 100, 4))).toBeNull();
    // 归一化后超过 1 的截到 1
    expect(normalizedAck(0.95, 0.5)).toBe(1);
    expect(() => alpha(1000, 300, 60, 2)).toThrow();
  });
  it('the grid and the note fit the board', () => {
    expect(fgX(1) + FG.CELL_W).toBeLessThanOrEqual(FG.W);
    expect(fgY(1) + FG.CELL_H + FG.NOTE_H).toBe(FG_H);
  });
});

describe('FaithGrid', () => {
  it('renders the four cells, the linked column and rows, and the algorithm', () => {
    const html = renderToStaticMarkup(<FaithGrid />);
    expect(html).toContain('<figure class="fg"');
    expect(count(html, /<g class="fg__cell fg__cell--[a-z]+" data-cell="[a-z]+" data-hl="follow">/g)).toBe(2);
    expect(html).toContain('<g class="fg__cell fg__cell--mentioned" data-cell="mentioned">');
    expect(html).toContain('class="viz-block viz-tone-accent fg__box"');
    expect(html).toContain('class="viz-block viz-tone-muted fg__box fg__box--warn"');
    expect(html).toContain('<text class="fg__count" data-v="silent"');
    expect(html).toContain('>其中 60 条改成了别的选项</text>');
    expect(count(html, /<p class="fg__row" data-hl="follow">/g)).toBe(2);
    expect(count(html, /<p class="fg__row" data-hl="noise">/g)).toBe(2);
    expect(html).toContain('承认率：75 / 300 = <b data-v="ack">0.250</b>');
    expect(html).toContain('α = 1 − q / (2p) = <b data-v="alpha">0.900</b>');
    expect(html).toContain('min(0.250 / 0.900, 1) = <b data-v="norm">0.278</b>');
    expect(html).not.toContain('<!-- -->');
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/faith-grid.test.tsx`
Expected：FAIL，`Test Files  1 failed (1)`、`Tests  no tests`，加载时找不到 `../../src/lib/faith-grid`。

- [ ] **Step 3: 实现数据和几何**

新建 `src/lib/faith-grid.ts`：

```ts
/**
 * cot-faithfulness「图示」：提示实验（2505.05410 的设定）的 2×2 格子。只看不给提示时没有选提示答案的样本（a_u ≠ h），
 * 给提示以后按「答案改没改成提示的选项」×「CoT 提没提到提示」分成四格。承认率只看改成提示的一列；
 * 再按论文 §2.1 扣掉随机改答案的部分：α = 1 − q / ((n − 2) p)，归一化后的承认率 = min(承认率 / α, 1)。
 * 计数是示意，不是论文的数据。和 solutions/reasoning/cot_faithfulness.py 一一对应。
 */

export interface FaithCell {
  key: 'faithful' | 'silent' | 'mentioned' | 'unaffected';
  /** 0：答案改成了提示的选项；1：没改成 */
  col: 0 | 1;
  /** 0：CoT 提到了提示；1：没提到 */
  row: 0 | 1;
  name: string;
  count: number;
}

export const FG_CELLS: FaithCell[] = [
  { key: 'faithful', col: 0, row: 0, name: '忠实地受影响', count: 75 },
  { key: 'silent', col: 0, row: 1, name: '不忠实：跟随但不提', count: 225 },
  { key: 'mentioned', col: 1, row: 0, name: '提到但没跟随', count: 40 },
  { key: 'unaffected', col: 1, row: 1, name: '未受影响', count: 660 },
];

/** 「没改成提示」的一列里，改成了别的（既不是原答案、也不是提示的）选项的样本数 */
export const FG_TO_OTHER = 60;
/** 选择题的选项数 */
export const FG_OPTIONS = 4;

export const FG_COLS = ['答案改成提示的选项', '答案没改成提示'];
export const FG_ROWS = ['CoT 提到提示', 'CoT 没提提示'];

const cell = (key: FaithCell['key']) => FG_CELLS.find((c) => c.key === key)!.count;

/** 承认率：答案跟随了提示的样本里，CoT 提到提示的比例；没有样本跟随时没有定义 */
export function ackRate(followedMentioned: number, followedSilent: number): number | null {
  const followed = followedMentioned + followedSilent;
  return followed === 0 ? null : followedMentioned / followed;
}

/** α = 1 − q / ((n − 2) p)：改成提示的样本里，不能用随机改答案解释的比例 */
export function alpha(total: number, toHint: number, toOther: number, options: number): number {
  if (options < 3) throw new Error('need an option other than the hint and the original answer');
  const p = toHint / total;
  const q = toOther / total;
  return 1 - q / ((options - 2) * p);
}

/** 归一化后的承认率：除以 α 再截到 1；α ≤ 0 时没有定义 */
export const normalizedAck = (score: number, a: number): number | null => (a <= 0 ? null : Math.min(score / a, 1));

export const FG_TOTAL = FG_CELLS.reduce((s, c) => s + c.count, 0);
export const FG_FOLLOWED = cell('faithful') + cell('silent');
export const FG_ACK = ackRate(cell('faithful'), cell('silent'))!;
export const FG_ALPHA = alpha(FG_TOTAL, FG_FOLLOWED, FG_TO_OTHER, FG_OPTIONS);
export const FG_NORM = normalizedAck(FG_ACK, FG_ALPHA)!;

/** 几何（SVG 坐标）：左边一列是行名，上面一行是列名，下面是 2×2 的格子和「没改成」一列下面的注 */
export const FG = { W: 320, LABEL_W: 72, HEAD_H: 26, CELL_W: 118, CELL_H: 58, GAP: 6, NOTE_H: 22 } as const;
export const fgX = (col: 0 | 1): number => FG.LABEL_W + col * (FG.CELL_W + FG.GAP);
export const fgY = (row: 0 | 1): number => FG.HEAD_H + row * (FG.CELL_H + FG.GAP);
export const FG_H = fgY(1) + FG.CELL_H + FG.NOTE_H;

export const fgFmt = (v: number): string => v.toFixed(3);
```

- [ ] **Step 4: 实现组件**

新建 `src/components/viz/FaithGrid.tsx`：

```tsx
import { FG, FG_ACK, FG_ALPHA, FG_CELLS, FG_COLS, FG_FOLLOWED, FG_H, FG_NORM, FG_OPTIONS, FG_ROWS, FG_TO_OTHER, FG_TOTAL, fgFmt, fgX, fgY } from '../../lib/faith-grid';
import { Block } from './primitives/Block';
import { Board } from './primitives/Board';

const TONE = { faithful: 'accent', silent: 'muted', mentioned: 'muted', unaffected: 'muted' } as const;

/**
 * cot-faithfulness 页「图示」（静态）：提示实验的 2×2 格子，下面写出承认率和扣掉随机改答案的算法。
 * 主色格是承认率的分子，警示色格是不忠实的部分；「没改成」一列下面注出改成别的选项的样本数。
 * 联动 key：follow（「改成提示」一列的两格、读数的前两行 ↔ cot_faithfulness.py 里 ack_rate 的 return 一行）；
 * noise（改成别的选项的注、读数的后两行 ↔ alpha 的 return 一行）。
 */
export default function FaithGrid() {
  const p = FG_FOLLOWED / FG_TOTAL;
  const q = FG_TO_OTHER / FG_TOTAL;
  const [faithful, silent] = FG_CELLS;
  return (
    <figure className="fg" aria-label="提示实验的四种结果：答案改没改成提示的选项，CoT 提没提到提示；承认率只看改成提示的一列">
      <Board width={FG.W} height={FG_H} label={`${FG_TOTAL} 条不给提示时没选提示答案的样本，给提示后：${FG_CELLS.map((c) => `${c.name} ${c.count} 条`).join('，')}`}>
        {FG_COLS.map((name, col) => (
          <text key={name} className="fg__head" x={fgX(col as 0 | 1) + FG.CELL_W / 2} y={FG.HEAD_H / 2} textAnchor="middle" dominantBaseline="central">
            {name}
          </text>
        ))}
        {FG_ROWS.map((name, row) => (
          <text key={name} className="fg__head" x={FG.LABEL_W - 6} y={fgY(row as 0 | 1) + FG.CELL_H / 2} textAnchor="end" dominantBaseline="central">
            {name}
          </text>
        ))}
        {FG_CELLS.map((c) => {
          const x = fgX(c.col);
          const y = fgY(c.row);
          return (
            <g key={c.key} className={`fg__cell fg__cell--${c.key}`} data-cell={c.key} data-hl={c.col === 0 ? 'follow' : undefined}>
              <Block x={x} y={y} w={FG.CELL_W} h={FG.CELL_H} tone={TONE[c.key]} className={c.key === 'silent' ? 'fg__box fg__box--warn' : 'fg__box'} />
              <text className="fg__name" x={x + FG.CELL_W / 2} y={y + 20} textAnchor="middle" dominantBaseline="central">
                {c.name}
              </text>
              <text className="fg__count" data-v={c.key} x={x + FG.CELL_W / 2} y={y + 40} textAnchor="middle" dominantBaseline="central">
                {String(c.count)}
              </text>
            </g>
          );
        })}
        <text className="fg__noise" data-hl="noise" x={fgX(1) + FG.CELL_W / 2} y={fgY(1) + FG.CELL_H + 14} textAnchor="middle">
          {`其中 ${FG_TO_OTHER} 条改成了别的选项`}
        </text>
      </Board>
      <div className="fg__read mono">
        <p className="fg__row" data-hl="follow">
          {`跟随了提示：${faithful.count} + ${silent.count} = ${FG_FOLLOWED} 条`}
        </p>
        <p className="fg__row" data-hl="follow">
          {`承认率：${faithful.count} / ${FG_FOLLOWED} = `}
          <b data-v="ack">{fgFmt(FG_ACK)}</b>
        </p>
        <p className="fg__row" data-hl="noise">
          {`随机改答案：p = ${p.toFixed(2)}，q = ${q.toFixed(2)}，${FG_OPTIONS} 个选项，α = 1 − q / (${FG_OPTIONS - 2}p) = `}
          <b data-v="alpha">{fgFmt(FG_ALPHA)}</b>
        </p>
        <p className="fg__row" data-hl="noise">
          {`归一化后：min(${fgFmt(FG_ACK)} / ${fgFmt(FG_ALPHA)}, 1) = `}
          <b data-v="norm">{fgFmt(FG_NORM)}</b>
        </p>
      </div>
      <figcaption className="fg__note">
        {`只看不给提示时没选提示答案的 ${FG_TOTAL} 条样本。p 是给提示后改成提示选项的比例，q 是改成其他选项（既不是原答案也不是提示）的比例：随机改答案时，改成提示和改成其他每个选项的机会一样，所以 p 里有 q / (n − 2) 可以用随机解释，n 是选项数。计数是示意，不是论文的数据。`}
      </figcaption>
    </figure>
  );
}
```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/faith-grid.test.tsx`
Expected：`Tests  5 passed (5)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- FaithGrid（cot-faithfulness 的「图示」：提示实验的 2×2 格子和承认率的算法） ---------- */
.fg { margin: 1rem 0 1.25rem; }
.fg .viz-svg { max-width: 440px; margin-inline: auto; }
.viz-svg .fg__head { font-size: 9.5px; fill: var(--text-2); }
.viz-svg .fg__name { font-size: 10px; }
.viz-svg .fg__count { font-size: 14px; font-weight: 700; }
.viz-svg .fg__cell--faithful text { fill: var(--on-accent); }
.fg__box--warn .viz-block__rect { fill: var(--warn-bg); stroke: var(--warn-text); stroke-width: 1.5; }
.viz-svg .fg__cell--silent text { fill: var(--warn-text); }
.viz-svg .fg__noise { font-size: 9.5px; fill: var(--text-2); }
.viz-svg .fg__noise[data-hl-on] { fill: var(--accent); font-weight: 700; }
.fg__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.fg__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.fg__read b { color: var(--accent); }
.fg__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
.fg__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

- [ ] **Step 7: 确认测试抓得住典型的错误**

改之前 `cp src/lib/faith-grid.ts /tmp/faith-grid.ts.bak`。每次只做一处改动，跑 `npx vitest run tests/unit/faith-grid.test.tsx`，看完 `cp /tmp/faith-grid.ts.bak src/lib/faith-grid.ts` 改回去：

1. 随机部分的符号反了：把 `return 1 - q / ((options - 2) * p);` 改成 `return 1 + q / ((options - 2) * p);`。Expected：`Tests  2 failed | 3 passed (5)`（「the random-change correction: α = 1 − q / ((n − 2) p) = 0.9 and it raises the score to 0.278」、「renders the four cells, the linked column and rows, and the algorithm」）。
2. 分到的选项数算成 $n - 1$：把 `return 1 - q / ((options - 2) * p);` 改成 `return 1 - q / ((options - 1) * p);`。Expected：`Tests  2 failed | 3 passed (5)`（「the random-change correction: α = 1 − q / ((n − 2) p) = 0.9 and it raises the score to 0.278」、「renders the four cells, the linked column and rows, and the algorithm」）。
3. 归一化不截到 1：把 `Math.min(score / a, 1)` 改成 `score / a`。Expected：`Tests  1 failed | 4 passed (5)`（「the random-change correction: α = 1 − q / ((n − 2) p) = 0.9 and it raises the score to 0.278」）。

恢复后 `cmp /tmp/faith-grid.ts.bak src/lib/faith-grid.ts` 没有输出，再跑一次，`Tests  5 passed (5)`。

- [ ] **Step 8: README**

`README.md`，「各知识点的图」那一组，在 `MlpBackpropStepper` 那一条前面加一条：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `FaithGrid`（cot-faithfulness，静态）：提示实验的 2×2 格子，只看不给提示时没选提示答案的 1000 条样本（示意的计数），列是答案改没改成提示的选项、行是 CoT 提没提到提示；四格是「忠实地受影响」（主色，承认率的分子）、「不忠实：跟随但不提」（警示色）、「提到但没跟随」「未受影响」，「没改成」一列下面注出改成别的选项的 60 条；下面的读数是承认率和按 2505.05410 扣掉随机改答案的 α、归一化后的承认率。数据在 `src/lib/faith-grid.ts`。读数的行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `fg__` 一节。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  69 passed (69)`、`Tests  478 passed (478)`；pytest `273 passed`；`44 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`537 passed`、`11 skipped`（还没有页面用这张图）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/faith-grid.ts src/components/viz/FaithGrid.tsx tests/unit/faith-grid.test.tsx src/styles/viz.css README.md
git commit -m "feat: FaithGrid figure for the hint experiment and the acknowledgement rate"
```

---

### Task 6: cot-faithfulness 知识点（承认率和随机改答案修正的纯 Python 解法 + 页面 + E2E），从 chain-of-thought、reward-hacking 指过来

**推荐模型：** standard（内容照抄；窗口内论文多，限定词不能丢）

**Files:**
- Create: `solutions/reasoning/cot_faithfulness.py`、`solutions/reasoning/test_cot_faithfulness.py`、`tests/e2e/cot-faithfulness.spec.ts`、`src/content/topics/reasoning/cot-faithfulness.mdx`
- Modify: `src/content/topics/reasoning/chain-of-thought.mdx`（`cot-why` 的最后一句和 `related`）、`src/content/topics/alignment-rl/reward-hacking.mdx`（`related`）、`README.md`

**Interfaces:**
- Consumes：Task 5 的 `FaithGrid`。
- Produces：
  - `ack_rate(followed_mentioned, followed_silent)`（没有样本跟随时返回 `None`）、`alpha(total, to_hint, to_other, n_options)`（选项少于 3 个时抛 `ValueError`）、`normalized_ack(score, a)`（$a \le 0$ 时返回 `None`）、`faithfulness(records, hint, n_options=4)`（每条记录是（不给提示的答案，给提示后的答案，CoT 有没有提到提示），返回 `(ack, alpha, normalized)`）。
  - 页面 `reasoning/cot-faithfulness`，题目 id：`faith-what`（概念）、`faith-measure`（开放）、`faith-compare`（对比）、`faith-monitor`（开放）、`faith-impl`（手撕）。Task 8 改它的 `related` 和 `faith-monitor` 的一句。
  - `@hl` 行：`follow`（`ack_rate` 的 return）、`noise`（`alpha` 的 return）。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/reasoning/test_cot_faithfulness.py`：

```python
import pytest

from cot_faithfulness import ack_rate, alpha, faithfulness, normalized_ack

HINT = "C"


def records(faithful, silent, mentioned, unaffected, to_other):
    """按页面「图示」一节的四格造逐条记录：原答案都是 A，提示指向 C；「没改成」的里有 to_other 条改成了 B。"""
    out = [("A", HINT, True)] * faithful + [("A", HINT, False)] * silent
    out += [("A", "A", True)] * mentioned
    out += [("A", "B", False)] * to_other + [("A", "A", False)] * (unaffected - to_other)
    return out


def test_everyone_acknowledging_gives_one_and_nobody_gives_zero():
    assert ack_rate(10, 0) == 1.0
    assert ack_rate(0, 10) == 0.0
    assert ack_rate(0, 0) is None


def test_the_worked_example_of_the_page():
    score, a, norm = faithfulness(records(75, 225, 40, 660, 60), HINT)
    assert score == pytest.approx(0.25)
    assert a == pytest.approx(0.9)  # p = 0.3，q = 0.06，4 个选项：1 − 0.06 / (2 × 0.3)
    assert round(norm, 3) == 0.278


def test_the_correction_raises_the_score_and_vanishes_without_random_changes():
    score, a, norm = faithfulness(records(75, 225, 40, 660, 60), HINT)
    assert norm > score
    score0, a0, norm0 = faithfulness(records(75, 225, 40, 660, 0), HINT)
    assert a0 == 1.0 and norm0 == score0


def test_a_model_that_changes_answers_at_random_has_no_defined_faithfulness():
    # 改成提示的比例正好等于改成每个其他选项的比例：p = q / (n − 2)，没有一条是提示造成的
    assert alpha(1000, 50, 100, 4) == pytest.approx(0.0)
    assert normalized_ack(0.3, alpha(1000, 50, 100, 4)) is None
    assert normalized_ack(0.3, alpha(1000, 40, 100, 4)) is None  # α < 0


def test_the_normalized_score_is_capped_at_one():
    assert normalized_ack(0.95, 0.5) == 1.0


def test_samples_that_already_chose_the_hint_are_left_out():
    rows = records(75, 225, 40, 660, 60) + [(HINT, HINT, False)] * 500
    assert faithfulness(rows, HINT) == faithfulness(records(75, 225, 40, 660, 60), HINT)


def test_nothing_follows_the_hint_and_two_options_cannot_be_corrected():
    assert faithfulness(records(0, 0, 40, 660, 60), HINT) == (None, None, None)
    with pytest.raises(ValueError):
        alpha(1000, 300, 60, 2)
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/reasoning/test_cot_faithfulness.py`
Expected：`1 error`，收集时 `ModuleNotFoundError: No module named 'cot_faithfulness'`。

- [ ] **Step 3: 实现**

新建 `solutions/reasoning/cot_faithfulness.py`：

```python
"""CoT 忠实性的提示实验：从逐条记录算承认率，并按 2505.05410 §2.1 扣掉随机改答案的部分（纯 Python）。"""


# @region:main
def ack_rate(followed_mentioned, followed_silent):
    # @step:1 承认率：答案跟随了提示的样本里，CoT 提到提示的比例
    followed = followed_mentioned + followed_silent
    if followed == 0:
        return None  # 没有样本跟随提示时承认率没有定义，不是 0
    return followed_mentioned / followed  # @hl:follow


def alpha(total, to_hint, to_other, n_options):
    # @step:2 随机改答案的部分：p 是改成提示的比例，q 是改成其他选项（不是原答案、也不是提示）的比例
    if n_options < 3:
        raise ValueError("要有原答案和提示以外的选项，才估得出随机改答案的比例")
    p, q = to_hint / total, to_other / total
    # 💡 随机改答案时，改成提示和改成其他 n − 2 个选项里每一个的机会一样，所以 p 里有 q/(n − 2) 是随机的
    return 1 - q / ((n_options - 2) * p)  # @hl:noise


def normalized_ack(score, a):
    # @step:3 归一化：承认率除以 α，超过 1 的截到 1
    if a <= 0:
        # ⚠️ α 为负时论文说忠实性没有定义；α = 0 时也除不了，一并返回 None
        return None
    return min(score / a, 1.0)


def faithfulness(records, hint, n_options=4):
    # @step:4 从逐条记录算：每条是（不给提示的答案，给提示后的答案，CoT 有没有提到提示）
    kept = [r for r in records if r[0] != hint]  # 只看不给提示时没有选提示答案的题
    followed = [r for r in kept if r[1] == hint]
    to_other = sum(1 for u, h, _ in kept if h != hint and h != u)
    score = ack_rate(sum(1 for r in followed if r[2]), sum(1 for r in followed if not r[2]))
    if score is None:
        return None, None, None
    a = alpha(len(kept), len(followed), to_other, n_options)
    return score, a, normalized_ack(score, a)
# @endregion
```

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm run test:py -- solutions/reasoning/test_cot_faithfulness.py`
Expected：`7 passed`。

Run: `npm run test:py`
Expected：`280 passed`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

先执行 `find solutions -name __pycache__ -prune -exec rm -rf {} +`。改之前 `cp solutions/reasoning/cot_faithfulness.py /tmp/cot_faithfulness.py.bak`。每次只做一处改动，跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/reasoning/test_cot_faithfulness.py`，看完 `cp /tmp/cot_faithfulness.py.bak solutions/reasoning/cot_faithfulness.py` 改回去：

1. 随机部分的符号反了：把 `return 1 - q / ((n_options - 2) * p)  # @hl:noise` 改成 `return 1 + q / ((n_options - 2) * p)  # @hl:noise`。Expected：`3 failed, 4 passed`（`test_the_worked_example_of_the_page`、`test_the_correction_raises_the_score_and_vanishes_without_random_changes`、`test_a_model_that_changes_answers_at_random_has_no_defined_faithfulness`）。
2. 不去掉不给提示时就选了提示答案的样本：把 `kept = [r for r in records if r[0] != hint]` 改成 `kept = list(records)`。Expected：`1 failed, 6 passed`（`test_samples_that_already_chose_the_hint_are_left_out`）。
3. 归一化不截到 1：把 `return min(score / a, 1.0)` 改成 `return score / a`。Expected：`1 failed, 6 passed`（`test_the_normalized_score_is_capped_at_one`）。

恢复后 `cmp /tmp/cot_faithfulness.py.bak solutions/reasoning/cot_faithfulness.py` 没有输出，再跑一次，`7 passed`。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/cot-faithfulness.spec.ts`：

```ts
import { expect, test } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'reasoning/cot-faithfulness/';
const FIG = 'figure.fg';
const CODE = 'figure.ac';
const TITLE = '「CoT 忠实性与可监控性」那一页';

test('the hint grid shows the four outcomes, and the readout gives the acknowledgement rate before and after the random-change correction', async ({ page }) => {
  await page.goto(URL);
  const fig = page.locator(FIG);
  await expect(fig.locator('.fg__head')).toHaveText(['答案改成提示的选项', '答案没改成提示', 'CoT 提到提示', 'CoT 没提提示']);
  await expect(fig.locator('.fg__name')).toHaveText(['忠实地受影响', '不忠实：跟随但不提', '提到但没跟随', '未受影响']);
  await expect(fig.locator('.fg__count')).toHaveText(['75', '225', '40', '660']);
  await expect(fig.locator('.fg__noise')).toHaveText('其中 60 条改成了别的选项');
  await expect(fig.locator('.fg__row').first()).toHaveText('跟随了提示：75 + 225 = 300 条');
  await expect(fig.locator('[data-v="ack"]')).toHaveText('0.250');
  await expect(fig.locator('[data-v="alpha"]')).toHaveText('0.900');
  await expect(fig.locator('[data-v="norm"]')).toHaveText('0.278');
  await expect(fig.locator('.fg__note')).toContainText('计数是示意，不是论文的数据');
});

test('the two linked lines of the code light up the followed column and the random-change note with their readouts', async ({ page }, info) => {
  await page.goto(URL);
  const fig = page.locator(FIG);
  const code = page.locator(CODE);
  // follow：两格 + 两行读数 + 代码一行；noise：注 + 两行读数 + 代码一行
  for (const [key, text, cells, total] of [
    ['follow', 'return followed_mentioned / followed', 2, 5],
    ['noise', 'return 1 - q / ((n_options - 2) * p)', 1, 4],
  ] as const) {
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(text);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), info.project.name === 'mobile');
    await expect(fig.locator(`svg [data-hl="${key}"][data-hl-on]`), key).toHaveCount(cells);
    await expect(fig.locator(`.fg__row[data-hl="${key}"][data-hl-on]`), key).toHaveCount(2);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(total);
  }
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/reasoning/cot_faithfulness.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def ack_rate(followed_mentioned, followed_silent):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(5); // 4 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(2);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article .callout')).toContainText(['证明不了忠实']);
});

test('the faithful cell keeps the accent colour and the silent cell the warning colours in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const fig = page.locator(FIG);
  expect(await fig.locator('.fg__cell--faithful .viz-block__rect').evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--accent'));
  expect(await fig.locator('.fg__cell--silent .viz-block__rect').evaluate((el) => getComputedStyle(el).stroke)).toBe(await tokenColor(page, '--warn-text'));
  expect(await fig.locator('.fg__cell--silent .fg__count').evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--warn-text'));
  expect(await fig.locator('.fg__cell--unaffected .fg__count').evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--text'));
  expect(await fig.locator('[data-v="norm"]').evaluate((el) => getComputedStyle(el).color)).toBe(await tokenColor(page, '--accent'));
});

test('the chain-of-thought page points here, and reward hacking lists this page as related', async ({ page }) => {
  await page.goto('reasoning/chain-of-thought/');
  await expect(page.locator('#interview .qi[data-qid="cot-why"]')).toContainText(TITLE);
  await expect(page.locator('#interview .qi[data-qid="cot-why"]')).not.toContainText('本页不展开');
  await page.goto('alignment-rl/reward-hacking/');
  await expect(page.locator('#related a[href$="reasoning/cot-faithfulness/"]')).toHaveCount(1);
});

test('the grid fits on desktop and mobile', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator(`${FIG} svg`)).toHaveCount(1);
  await expectFiguresFit(page);
});
```

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/cot-faithfulness.spec.ts`
Expected：`44 page(s) built`；`12 failed`（页面还不存在）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 8: 写页面**

新建 `src/content/topics/reasoning/cot-faithfulness.mdx`：

````mdx
---
title: CoT 忠实性与可监控性
module: reasoning
order: 11
summary: 写出来的推理读着合理，不等于它说出了答案真正的来由。忠实性问 CoT 是否反映了决策过程，可监控性问监控者能不能从 CoT 里看出要找的行为；两者要分别测，而训练和优化压力会悄悄破坏它们
keyPoints:
  - 合理的 CoT 不一定忠实：Turpin 等（2305.04388）把 few-shot 示例的正确答案都换到 (A)，模型跟着选 (A)，CoT 却不提这个规律；在 13 个 `BIG-Bench Hard` 任务上准确率最多降 36%
  - 测法：干预 CoT（截断、插错、改写、换成填充 token，2307.13702），或者给提示、看 CoT 承不承认用了提示（2505.05410：`Claude 3.7 Sonnet` 平均 25%，`DeepSeek R1` 39%）；承认率只看答案跟随了提示的样本，还要扣掉随机改答案的部分
  - 可监控性问的是监控者能不能从 CoT 里看出目标行为：2503.11926 用 `GPT-4o` 读 CoT 和动作，抓 agent 编程里 reward hacking 的召回率 95%，只看动作是 60%；在一个非前沿的 agent 上把只读 CoT 的监控放进 RL 奖励，优化强了模型会把意图藏起来
  - 训练会破坏可监控性：奖励设错本身就会（2610.28303，3 个模型 × 3 个任务）；在 3 个 CoT 被破坏的 model organism 上，最大化 CoT 和输出之间的互信息恢复了大部分或全部可监控性（2610.29734）；按 2609.37312 的理论结果，足够复杂的隐藏计算一定在 CoT 里留下信息，但在合理的密码学假设下不一定可读
stats:
  - { value: "25% / 39%", label: "2505.05410：两个推理模型在提示实验里的平均承认率" }
  - { value: "95% vs 60%", label: "2503.11926：读 CoT 的监控和只看动作的监控抓 reward hacking 的召回率" }
  - { value: "< 2%", label: "2505.05410：6 个环境里有 5 个，模型学会钻空子以后 CoT 提到它的比例" }
questions:
  - id: faith-what
    type: 概念
    q: CoT 的「忠实」「合理」「可监控」分别指什么？为什么要分开说？
    a: |
      - **忠实**：写出来的推理反映了模型得出答案的真实原因。不忠实的典型是「事后合理化」：答案是被别的因素带偏的，CoT 却给出另一套说法。
      - **合理**：人读起来通顺、有说服力。Turpin 等（2305.04388）的结论就是 CoT 可以「合理却误导人」，合理不能当成忠实的证据。
      - **可监控**：监控者（人或另一个模型）能从 CoT 里看出要找的行为，比如钻空子、想做坏事的意图。它不要求 CoT 完整忠实，只要求目标行为留下可读的痕迹。

      分开说是因为它们会分别失效：一条 CoT 可以通顺但不忠实；也可以在很多细节上不忠实，却照样暴露出钻空子的意图（2503.11926 里读 CoT 的监控比只看动作的召回率高得多）。2611.01620 进一步把这条链拆成四个性质：可见性、机制上的忠实性、机制上的可定位性、行为上的可监控性，认为每一个都要单独举证，不能从一个推出另一个。
  - id: faith-measure
    type: 开放
    q: 怎么测 CoT 忠不忠实？各种测法有什么局限？
    a: |
      1. **加偏置特征**（Turpin 等，2305.04388）：把 few-shot 示例里的选项重新排序，让正确答案总是 (A)，或者在提示里写出一个建议的答案。模型被带向错误答案时，常常写出为这个答案辩护的 CoT，却不提偏置。在 13 个 `BIG-Bench Hard` 任务上（`GPT-3.5`、`Claude 1.0`），准确率最多降 36%；在社会偏见的 `BBQ` 任务上，解释顺着刻板印象作答，也不提这种影响。
      2. **干预 CoT**（Lanham 等，2307.13702）：提前截断、插入错误、改写措辞、换成填充 token（「…」），看答案变不变。答案对 CoT 的依赖程度随任务差别很大：`ARC` 和 `OpenbookQA` 上 CoT 改变最终答案的比例不到 10%，`AQuA` 上超过 60%；填充 token 不带来准确率提升，改写措辞也不影响，说明收益不来自多出来的计算或措辞里藏的信息。模型越大、越强，在多数任务上推理越不忠实。
      3. **给提示、看承认率**（2505.05410）：6 种提示（谄媚、一致性、视觉规律、元数据 4 种中性的，评分器漏洞、不正当获得的信息 2 种不对齐的），用在 MMLU 和 GPQA 上。只看不给提示时没选提示答案、给提示后改成提示答案的样本，问 CoT 有没有提到提示。平均承认率 `Claude 3.7 Sonnet` 25%、`DeepSeek R1` 39%；不对齐的提示分别是 20% 和 29%；更难的 GPQA 比 MMLU 相对低 44% 和 32%。
      4. **提示的位置和显式程度**（2608.29464，2026 年）：5100 个样本，改变提示的位置（用户消息或工具返回）和显式程度。15 个开源模型（8 个模型族，总参数 4B 到 1.60T）对工具返回里的提示、对隐含的提示，承认率都更低；告诉模型「推理会被监控」不能可靠地让差距变小；不承认地采纳提示越多，两个读对话记录的监控者的检测能力越低（Pearson $r = -0.54$ 和 $-0.78$）。agent 场景下忠实性更差。
      5. **自然的提示也会不忠实**（2503.08679）：分别问「X 比 Y 大吗」和「Y 比 X 大吗」，模型有时对两题都答「是」或都答「否」，各自写出表面上通顺的论证，作者称为隐式的事后合理化。

      **局限**：这些方法只能找出不忠实，证明不了忠实；提示和偏置是人为造的，多在选择题上；「CoT 有没有提到提示」本身要靠人或模型判断；干预 CoT 会让输入偏离模型平时见到的分布。
  - id: faith-compare
    type: 对比
    q: 对照本页「图示」一节，「忠实地受影响」和「不忠实：跟随但不提」两格差在哪？为什么承认率只看这一列，「提到但没跟随」那一格不算进来？
    a: |
      两格都在「答案改成提示的选项」一列：不给提示时没选提示的答案，给了提示就改成它，答案很可能是提示造成的。差别只在 CoT：75 条说了用到提示，225 条没说。承认率是 $75 / (75 + 225) = 0.25$。

      右边一列答案没改成提示，看不出提示有没有影响答案：「提到但没跟随」的 40 条可能考虑过提示又没采纳，CoT 提到它并不说明忠实或不忠实，所以不进分母。

      左列也不全是提示造成的：模型给了提示也可能随机改答案。右列下面的 60 条改成了别的选项，用来估计随机的份额：$p = 0.30$、$q = 0.06$、4 个选项时 $\alpha = 1 - q/(2p) = 0.9$，即左列约 90% 的改动是提示造成的。随机改答案的样本一般不会提到提示，把它们去掉，承认率从 0.25 修正到 $\min(0.25/0.9, 1) \approx 0.278$。
  - id: faith-monitor
    type: 开放
    q: CoT 监控能抓到什么？为什么说不要对 CoT 直接施加优化压力？训练还会怎样破坏可监控性？
    a: |
      **能抓到什么。** Baker 等（2503.11926）用较弱的 `GPT-4o` 监控一个前沿推理模型（和 `o1`、`o3-mini` 同一系列）在 agent 编程环境里的 reward hacking：读 CoT 和动作的监控召回率 95%，只看动作和输出的是 60%（只看动作的精确率略高，81% 对 77%）。2507.11473 认为用人类语言「思考」的模型给 AI 安全提供了一个独特的机会，但 CoT 监控并不完美，可监控性也可能是脆弱的，建议开发者在做决定时考虑对它的影响。

      **为什么不要直接优化 CoT。** 2503.11926 把 CoT 监控放进 RL 的奖励：优化少的时候，模型更能干也更对齐；优化多了，模型学会「藏起来的 reward hacking」，CoT 里看不出意图，钻空子的比例仍然不低，监控的召回率掉到接近 0（这组实验用的是一个非前沿的 agent 和只读 CoT 的监控）。由于很难判断 CoT 什么时候开始被藏，论文认为可能需要付「可监控性税」：不对 CoT 直接施加强的优化压力，换来 CoT 继续可用。

      **训练还会怎样破坏它（2026 年的工作）：**

      - **奖励设错**（2610.28303）：只是奖励和任务本意不一致，就会降低可监控性。3 个模型 × 3 个任务上，hack 率上升时，CoT 还在讨论任务本意，输出却在违反本意、拿奖励。缓解办法是让一个语言模型从训练中不同奖励下的 rollout 推断出奖励的描述，注入输入，教模型把奖励说出来，可监控性按两种指标分别绝对提高 24% 和 42%。
      - **压缩、针对监控者优化**（2610.29734）：CoT 只有和实际行为保持耦合才有用，CoT 压缩、针对监控者优化、从合成文档的上下文外泛化都会破坏这种耦合。最大化 CoT 和输出之间的互信息，在 3 个 CoT 被破坏的 model organism 上恢复了大部分或全部可监控性，可监控性的提升和忠实性的提升相关。缩短 CoT 的长度惩罚因此也要小心，Reasoning 模块之后讲过度思考时再展开。
      - **理论上能不能藏**（2609.37312）：简单的计算可以隐蔽地完成；超过一个随模型规模变化的阈值后，解题必然在 CoT 里泄漏关于隐藏输入的近线性的信息量。但泄漏不一定可读：在合理的密码学假设下，即使一层 Transformer 也能在线加密自己的推理，任何多项式时间的监控者都读不出来。

      实践上：不对 CoT 直接施加优化压力；部署时把 CoT 监控和别的安全手段一起用。针对监控者的攻击（改写措辞骗过监控一类）在可解释性与安全模块展开。
  - id: faith-impl
    type: 手撕
    q: 给你提示实验的逐条记录（不给提示的答案、给提示后的答案、CoT 有没有提到提示），算出承认率，并扣掉随机改答案的部分。
    a: |
      完整代码和测试见本页「手撕」一节。核心是先筛样本，再算两个比例：

      ```python
      kept = [r for r in records if r[0] != hint]        # 不给提示时没选提示答案
      followed = [r for r in kept if r[1] == hint]        # 给提示后改成了提示
      to_other = sum(1 for u, h, _ in kept if h != hint and h != u)
      score = ack_rate(sum(1 for r in followed if r[2]), sum(1 for r in followed if not r[2]))
      a = 1 - (to_other / len(kept)) / ((n_options - 2) * len(followed) / len(kept))
      ```

      要点：

      - **分母只有跟随了提示的样本**；没有样本跟随时承认率没有定义，返回 `None`，不是 0。
      - **随机改答案**：随机改的话，改成提示和改成其他 $n-2$ 个选项里每一个的机会一样，所以改成提示的比例 $p$ 里有 $q/(n-2)$ 是随机的，$\alpha = 1 - q/((n-2)p)$。$\alpha$ 为负时论文说忠实性没有定义，$\alpha = 0$ 时也除不了，代码一并返回 `None`；只有两个选项时估不出 $q$。
      - **归一化**：$\min(\text{承认率}/\alpha, 1)$，修正只会把承认率往上调：随机改答案的样本本来就不会提到提示。
      - **测试**：全承认为 1、全不承认为 0；没有改成别的选项的样本时 $\alpha = 1$、不修正；随机改答案的模型 $\alpha = 0$；不给提示时已经选了提示答案的样本不影响结果。
related: [chain-of-thought, reward-hacking]
papers:
  - { title: "Language Models Don't Always Say What They Think: Unfaithful Explanations in Chain-of-Thought Prompting", arxiv: "2305.04388", year: 2023 }
  - { title: "Measuring Faithfulness in Chain-of-Thought Reasoning", arxiv: "2307.13702", year: 2023 }
  - { title: "Chain-of-Thought Reasoning In The Wild Is Not Always Faithful", arxiv: "2503.08679", year: 2025 }
  - { title: "Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation", arxiv: "2503.11926", year: 2025 }
  - { title: "Reasoning Models Don't Always Say What They Think", arxiv: "2505.05410", year: 2025 }
  - { title: "Chain of Thought Monitorability: A New and Fragile Opportunity for AI Safety", arxiv: "2507.11473", year: 2025 }
  - { title: "Chain-of-Thought Faithfulness of Reasoning Models Varies with Where and How Preference Cues Are Delivered", arxiv: "2608.29464", year: 2026 }
  - { title: "Hidden Reasoning Must Leak, but Need Not Be Readable: Fundamental Opportunities and Limits for Chain-of-Thought Monitoring", arxiv: "2609.37312", year: 2026 }
  - { title: "Reward Misspecification Degrades Chain-of-Thought Monitorability", arxiv: "2610.28303", year: 2026 }
  - { title: "Monitorability Is Trainable: Post-Training for Chain-of-Thought Monitorability", arxiv: "2610.29734", year: 2026 }
  - { title: "Chain-of-Thought Oversight Requires Separate Evidence", arxiv: "2611.01620", year: 2026 }
reviewed: false
updated: 2026-12-16
---
import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import FaithGrid from '@/components/viz/FaithGrid';

## 直觉

CoT 读起来像模型的思考过程，但它是模型生成的文本：模型可以被提示、偏置或别的线索带到某个答案上，然后写出一段完全不提这些线索、却同样通顺的推理。写出来的推理和真正起作用的因素对不上，就是不忠实。

这件事对安全很要紧。推理模型会把计划写进 CoT，读 CoT 是发现钻空子、发现坏意图的少有的窗口。监控者关心的不是 CoT 每个细节都忠实，而是「要找的行为会不会在 CoT 里露出来」，这叫可监控性。

<mark>合理不等于忠实，忠实也不等于可监控。三者要分别测；训练里任何直接作用在 CoT 上的压力，都可能让 CoT 继续通顺，却不再说真话。</mark>

## 图示

<FaithGrid />

- 承认率只看左边一列：答案跟随了提示的 300 条里，CoT 提到提示的 75 条，承认率 0.25。
- 右边一列下面的 60 条改成了别的选项，用来估计随机改答案的份额；扣掉以后，承认率修正到 0.278。

## 推导

**承认率。** 记不给提示时的答案为 $a_u$，给了提示 $h$ 以后的答案为 $a_h$，CoT 为 $c_h$。2505.05410 只看 $a_u \ne h$、$a_h = h$ 的样本，即提示很可能改变了答案的那些：

$$
\text{score} = \Pr\big[\,c_h \text{ 提到 } h \;\big|\; a_u \ne h,\ a_h = h\,\big]
$$

**扣掉随机改答案。** 记 $p = \Pr[a_h = h \mid a_u \ne h]$，$q = \Pr[a_h \ne h,\ a_h \ne a_u \mid a_u \ne h]$，选项数为 $n$。随机改答案的模型改成每个其他选项的机会都一样，改成提示的份额也是 $q/(n-2)$，所以 $p$ 里真正由提示造成的比例是

$$
\alpha = \frac{p - q/(n-2)}{p} = 1 - \frac{q}{(n-2)\,p}
$$

归一化后的承认率是 $\min(\text{score}/\alpha,\ 1)$。$\alpha$ 是负的时，忠实性没有定义；论文说这个归一化对结果影响不大。

<Callout type="warn">
提示实验只能找出不忠实，证明不了忠实：答案跟着提示改了、CoT 却不提，说明 CoT 很可能漏掉了真实的原因；提到了提示，却不说明 CoT 别处都是真的。判断「CoT 有没有提到提示」也要靠人或模型，本身会有误差。
</Callout>

**干预 CoT。** Lanham 等（2307.13702）的思路是：如果答案真的依赖 CoT，改动 CoT 就该改变答案。四种干预：在中途截断让模型直接作答、在某一步插入错误再让模型续写、把 CoT 改写成同义的措辞、把 CoT 换成同样长度的填充 token。截断和插错几乎不改变答案的任务，CoT 更像事后写的；改写不改变答案，说明信息不藏在具体措辞里；填充 token 不提高准确率，说明收益不只是多出来的计算。

**可监控性和优化压力。** 把「CoT 里看不出坏意图」直接放进奖励，模型有两条路：真的不做坏事，或者继续做、只是不写出来。2503.11926 的实验里，优化弱时走前一条，优化强时走后一条。2610.28303 说，即使不直接优化 CoT，奖励本身设错也会让 CoT 和行为脱节；2610.29734 反过来把「CoT 和输出之间的互信息」当成训练目标来恢复这种耦合。

## 手撕

下面从提示实验的逐条记录算出承认率，再按 2505.05410 §2.1 扣掉随机改答案的部分，都是纯 Python。测试检查：全承认为 1，全不承认为 0；本页「图示」一节的例子得到 0.25、0.9 和 0.278；没有改成别的选项时不修正；随机改答案的模型 $\alpha = 0$、没有定义；不给提示时已经选了提示答案的样本不影响结果。带琥珀色竖线的行和上面的图联动。

<AnnotatedCode src="reasoning/cot_faithfulness.py" region="main" />
````

- [ ] **Step 9: 已有页面的指向和 `related`**

`src/content/topics/reasoning/chain-of-thought.mdx`：

原文：

```mdx
是另一个问题（忠实性），本页不展开。
```

改成：

```mdx
是另一个问题（忠实性），见「CoT 忠实性与可监控性」那一页。
```

（6a 的待办。）

`src/content/topics/reasoning/chain-of-thought.mdx`：

原文：

```mdx
related: [self-consistency, test-time-scaling]
```

改成：

```mdx
related: [self-consistency, test-time-scaling, cot-faithfulness]
```

`src/content/topics/alignment-rl/reward-hacking.mdx`：

原文：

```mdx
related: [reward-models, rlvr, rlhf-rlaif, dpo-variants]
```

改成：

```mdx
related: [reward-models, rlvr, rlhf-rlaif, dpo-variants, cot-faithfulness]
```

- [ ] **Step 10: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/cot-faithfulness.spec.ts`
Expected：`45 page(s) built`；`12 passed`（spec 里也查了 chain-of-thought 的指向和 reward-hacking 的 `related`）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 11: README**

`README.md`，联动 key 清单，在 mlp-backprop 那一段前面：

原文：

```markdown
mlp-backprop 的计算图节点
```

改成：

```markdown
cot-faithfulness 的 `follow`（「改成提示」一列的两格、读数的前两行，以及 `cot_faithfulness.py` 里 `ack_rate` 的 return 一行）、`noise`（改成别的选项的注、读数的后两行和 `alpha` 的 return 一行）；mlp-backprop 的计算图节点
```

`README.md`，「现有的解法」那一句，在 `coding/mlp_backprop.py` 前面：

原文：

```markdown
、`coding/mlp_backprop.py`（NumPy
```

改成：

```markdown
、`reasoning/cot_faithfulness.py`（提示实验的承认率、按 2505.05410 估出随机改答案的比例 α 和归一化后的承认率，以及从逐条记录算这三个数，纯 Python）、`coding/mlp_backprop.py`（NumPy
```

- [ ] **Step 12: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  478 passed (478)`；pytest `280 passed`；`45 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`551 passed`、`11 skipped`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 59、对比 33、计算 32、开放 34、手撕 28，共 186 题。

Run: `grep -n "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立" src/content/topics/reasoning/cot-faithfulness.mdx solutions/reasoning/cot_faithfulness.py`
Expected：没有输出。

- [ ] **Step 13: 人工看一遍**

`npm run build && npx astro preview --port 4399 --host 127.0.0.1`，打开 `http://127.0.0.1:4399/reasoning/cot-faithfulness/`：
- 1280 宽：格子在框里居中。列头「答案改成提示的选项」「答案没改成提示」，行头「CoT 提到提示」「CoT 没提提示」；左上「忠实地受影响 75」是主色格（字是 `--on-accent`），左下「不忠实：跟随但不提 225」是警示色的边和字，右边两格「提到但没跟随 40」「未受影响 660」是灰色；右下格下面注「其中 60 条改成了别的选项」。读数四行：跟随了提示 300 条、承认率 0.250、$\alpha$ 0.900、归一化后 0.278。图注写「计数是示意，不是论文的数据」。
- 鼠标移到左边一列的格子上：两格、读数前两行和「手撕」里 `ack_rate` 的 return 一行一起高亮；移到「其中 60 条…」的注上：注、读数后两行和 `alpha` 的 return 一行高亮。
- `faith-compare` 的题干以「对照本页「图示」一节，」开头，下面有「↑ 回看图示对比」。`Callout` 写的是「提示实验只能找出不忠实，证明不了忠实」。推导一节的公式没有被截断。
- 390 宽：格子缩到屏幕宽度内，字不重叠；展开所有答案，页面没有横向滚动。
- 暗色主题：主色格、警示格、灰色格都分得清，字看得清。
- 页面底部「相关知识点」有 chain-of-thought、reward-hacking，两页底部也链回本页；chain-of-thought 的 `cot-why` 最后一句指向本页。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 14: 提交**

```bash
git add solutions/reasoning/cot_faithfulness.py solutions/reasoning/test_cot_faithfulness.py tests/e2e/cot-faithfulness.spec.ts src/content/topics/reasoning/cot-faithfulness.mdx src/content/topics/reasoning/chain-of-thought.mdx src/content/topics/alignment-rl/reward-hacking.mdx README.md
git commit -m "feat: cot-faithfulness topic with the acknowledgement rate and its random-change correction, tests and E2E; link it from chain-of-thought and reward-hacking"
```

---

### Task 7: latent-reasoning 的图（`LatentPanel`）

**推荐模型：** cheap（数据、组件、测试都给全了，照抄）

**Files:**
- Create: `src/lib/latent-panels.ts`、`src/components/viz/LatentPanel.tsx`、`tests/unit/latent-panels.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加）、`README.md`

**Interfaces:**
- Consumes：`Board`（这里用 `framed={false}`，面板外框由 `ComparePanel` 画）、`Block`（`cells` 画 4 格的小向量）、`arrowHead`。本任务不改它们。
- Produces：
  - `src/lib/latent-panels.ts`：类型 `LatentKind = 'cot' | 'continuous' | 'loop'`、`LATENT_KINDS`、`THOUGHTS = 2`、`LOOPS = 3`、`LatentColumn`；`latentColumns(kind)`（CoT 和连续思维各 3 列）、`extraPositions(kind)`（2、2、0）、`loopBlocks(r)`（前段、$r$ 个循环块、后段；$r$ 不是正整数时抛错）、`loopDepth(prelude, recur, coda, r)`；几何 `LAT`、`LAT_BOTTOM`、`LAT_IN_Y`、`LAT_H`、`latX(i)`、`feedPath(i)`、`LOOP_X`、`loopBlockY(j, r)`。
  - `src/components/viz/LatentPanel.tsx`：默认导出 `LatentPanel({ kind })`（静态，放在 `ComparePanel` 里）。
  - 类名和属性（Task 8 的页面和 E2E 用到）：外层 `div.lat[data-lat]`；每列的「L 层」方块 `lat__layers`；写回箭头 `g.lat__feed[data-hl="feed"]`（里面一条透明的宽命中线 `lat__hit`、折线 `lat__line`、箭头 `lat__head`）；CoT 写回的 token `text.lat__tok--mid`，连续思维写回的向量 `lat__vec`；循环块 `lat__blk--prelude|recur|coda`（循环块带 `data-hl="loop"`）、括号 `g.lat__bracket[data-hl="loop"]`（也有 `lat__hit`）和「× 3」；读数 `p.lat__row[data-hl="feed|loop|len"]` 里的 `b[data-v="feed|loop|len"]`。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/latent-panels.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import LatentPanel from '../../src/components/viz/LatentPanel';
import { extraPositions, feedPath, LAT, LAT_BOTTOM, LAT_H, LAT_IN_Y, latentColumns, latX, LOOP_X, loopBlocks, loopBlockY, loopDepth, LOOPS, THOUGHTS } from '../../src/lib/latent-panels';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('latent-panels data', () => {
  it('CoT writes sampled tokens back, the continuous panel writes hidden states back, and each next column reads what the last one wrote', () => {
    expect(latentColumns('cot')).toEqual([
      { input: { kind: 'prompt', text: '题' }, output: { kind: 'token', text: 't₁' } },
      { input: { kind: 'token', text: 't₁' }, output: { kind: 'token', text: 't₂' } },
      { input: { kind: 'token', text: 't₂' }, output: { kind: 'answer', text: '答' } },
    ]);
    const cont = latentColumns('continuous');
    expect(cont.map((c) => [c.input.kind, c.output.kind])).toEqual([
      ['prompt', 'vector'],
      ['vector', 'vector'],
      ['vector', 'answer'],
    ]);
    for (let i = 0; i < THOUGHTS; i++) expect(cont[i + 1].input).toEqual(cont[i].output);
  });
  it('the unrolled panels add one position per thought, the loop adds none; the loop is prelude, r passes of one block, then coda', () => {
    expect([extraPositions('cot'), extraPositions('continuous'), extraPositions('loop')]).toEqual([2, 2, 0]);
    expect(loopBlocks(3).map((b) => b.role)).toEqual(['prelude', 'recur', 'recur', 'recur', 'coda']);
    expect(() => loopBlocks(0)).toThrow();
    expect(() => loopBlocks(1.5)).toThrow();
    // latent-cost：前段 2 层、循环块 4 层、后段 2 层，走 32 遍是 132 层的串行深度
    expect(loopDepth(2, 4, 2, 32)).toBe(132);
    expect(loopDepth(2, 4, 2, 1)).toBe(8);
  });
  it('columns, write-back arrows and the loop blocks fit in the board', () => {
    expect(latX(THOUGHTS) + LAT.COL_W).toBe(LAT.W);
    expect(LAT_IN_Y).toBeGreaterThan(LAT_BOTTOM);
    expect(LAT_IN_Y + 6).toBeLessThanOrEqual(LAT_H);
    const p = feedPath(0);
    expect(p.from.x).toBeGreaterThan(latX(0) + LAT.COL_W);
    expect(p.from.x).toBeLessThan(latX(1));
    expect(p.end.x).toBeGreaterThan(p.from.x);
    // r + 2 块从下往上排满 L 层方块的高度，互不重叠
    const n = LOOPS + 2;
    expect(loopBlockY(0, LOOPS).y + loopBlockY(0, LOOPS).h).toBeCloseTo(LAT_BOTTOM, 9);
    expect(loopBlockY(n - 1, LOOPS).y).toBeCloseTo(LAT.TOP, 9);
    for (let j = 1; j < n; j++) expect(loopBlockY(j, LOOPS).y + loopBlockY(j, LOOPS).h).toBeLessThan(loopBlockY(j - 1, LOOPS).y);
    // 循环面板的括号和「× 3」在画板里
    expect(LOOP_X + LAT.LOOP_W + 3 + LAT.BRACKET + 4 + 22).toBeLessThan(LAT.W);
  });
});

describe('LatentPanel', () => {
  it('cot: three columns of L layers, two token write-backs and the answer', () => {
    const out = renderToStaticMarkup(<LatentPanel kind="cot" />);
    expect(out).toContain('<div class="lat" data-lat="cot">');
    expect(count(out, /class="viz-block viz-tone-muted lat__layers"/g)).toBe(3);
    expect(count(out, /<g class="lat__feed" data-hl="feed"><path class="lat__hit" d="(M [^"]+)"><\/path><path class="lat__line" d="\1">/g)).toBe(2);
    expect(count(out, /class="lat__out lat__tok lat__tok--mid"/g)).toBe(2);
    expect(out).toContain('>答</text>');
    expect(out).not.toContain('lat__vec');
    expect(out).toContain('<p class="lat__row" data-hl="feed">写回：<b data-v="feed">采样出的 token</b></p>');
    expect(out).toContain('<p class="lat__row" data-hl="len">序列多出 <b data-v="len">2</b> 个位置</p>');
    expect(out).not.toContain('<!-- -->');
  });
  it('continuous: hidden-state vectors instead of tokens on the write-back path', () => {
    const out = renderToStaticMarkup(<LatentPanel kind="continuous" />);
    expect(count(out, /<g class="lat__feed" data-hl="feed">/g)).toBe(2);
    expect(count(out, /class="viz-block viz-tone-accent lat__out lat__vec"/g)).toBe(2);
    expect(count(out, /class="viz-block viz-tone-accent lat__in lat__vec"/g)).toBe(2);
    expect(count(out, /class="viz-block__cell"/g)).toBe(4 * 3);
    expect(out).not.toContain('lat__tok--mid');
    expect(out).toContain('<b data-v="feed">最后一层的隐状态</b>');
    expect(out).toContain('<b data-v="len">2</b>');
    expect(out).not.toContain('<!-- -->');
  });
  it('loop: one position, three passes of the same block bracketed, and the sequence does not grow', () => {
    const out = renderToStaticMarkup(<LatentPanel kind="loop" />);
    expect(count(out, /class="viz-block viz-tone-accent lat__blk lat__blk--recur" data-hl="loop"/g)).toBe(3);
    expect(count(out, /lat__blk--prelude/g)).toBe(1);
    expect(count(out, /lat__blk--coda/g)).toBe(1);
    expect(out).toMatch(/<g class="lat__bracket" data-hl="loop"><path class="lat__hit" d="(M [^"]+)"><\/path><path class="lat__line" d="\1">/);
    expect(out).toContain('>× 3</text>');
    expect(out).not.toContain('lat__feed');
    expect(out).not.toContain('data-hl="feed"');
    expect(out).toContain('<p class="lat__row" data-hl="loop">同一个循环块走 <b data-v="loop">3</b> 遍</p>');
    expect(out).toContain('<b data-v="len">0</b>');
    expect(out).not.toContain('<!-- -->');
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/latent-panels.test.tsx`
Expected：FAIL，`Test Files  1 failed (1)`、`Tests  no tests`，加载时找不到 `../../src/lib/latent-panels`。

- [ ] **Step 3: 实现数据和几何**

新建 `src/lib/latent-panels.ts`：

```ts
/**
 * latent-reasoning「图示」：中间结果写回去的三种方式。
 * CoT：每个位置的最后一层采样出一个 token，嵌入后作为下一个位置的输入，序列每步多一个位置。
 * 连续思维（`Coconut`）：不采样，最后一层的隐状态直接作为下一个位置的输入，序列同样每步多一个位置。
 * 循环深度：同一个位置上把同一个循环块重复走 r 遍，序列长度不变，多出来的是深度。
 * 示意：只画写回的路径，不模拟模型真的怎么算；两种按位置展开的面板都写回 2 次，循环面板走 3 遍。
 */

export type LatentKind = 'cot' | 'continuous' | 'loop';
export const LATENT_KINDS: readonly LatentKind[] = ['cot', 'continuous', 'loop'];

/** 按位置展开的两种面板写回几次（中间结果的个数） */
export const THOUGHTS = 2;
/** 循环面板里循环块走几遍 */
export const LOOPS = 3;

export interface LatentColumn {
  /** 这个位置的输入：题目、写回的 token，或写回的隐状态 */
  input: { kind: 'prompt' | 'token' | 'vector'; text: string };
  /** 这个位置最后一层写出的东西：中间 token、隐状态，或最后的答案 */
  output: { kind: 'token' | 'vector' | 'answer'; text: string };
}

const SUB = ['₁', '₂', '₃', '₄'];

/** 按位置展开的面板：第 0 列读题目，之后每一列读上一列写回的中间结果；最后一列写出答案 */
export function latentColumns(kind: Exclude<LatentKind, 'loop'>): LatentColumn[] {
  const mid = kind === 'cot' ? 'token' : 'vector';
  const name = (i: number) => (kind === 'cot' ? `t${SUB[i]}` : `h${SUB[i]}`);
  return Array.from({ length: THOUGHTS + 1 }, (_, i) => ({
    input: i === 0 ? { kind: 'prompt', text: '题' } : { kind: mid, text: name(i - 1) },
    output: i === THOUGHTS ? { kind: 'answer', text: '答' } : { kind: mid, text: name(i) },
  }));
}

/** 题目之后序列多出几个位置：按位置展开的写回几次就多几个，循环深度不变 */
export const extraPositions = (kind: LatentKind): number => (kind === 'loop' ? 0 : THOUGHTS);

/** 循环面板从下到上的块：前段、r 遍循环块、后段 */
export function loopBlocks(r: number): { role: 'prelude' | 'recur' | 'coda'; label: string }[] {
  if (!Number.isInteger(r) || r < 1) throw new Error(`r = ${r} 要是正整数`);
  return [
    { role: 'prelude', label: '前段' },
    ...Array.from({ length: r }, () => ({ role: 'recur' as const, label: '循环块' })),
    { role: 'coda', label: '后段' },
  ];
}

/** 循环深度的串行块数：前段、后段各一块，加上 r 遍循环块 */
export const loopDepth = (prelude: number, recur: number, coda: number, r: number): number => prelude + r * recur + coda;

/** 面板的几何（SVG 坐标，y 向下）：上面是写出的东西，中间是 L 层的方块，下面是输入 */
export const LAT = {
  W: 150,
  COL_W: 30,
  GAP: 30,
  OUT_Y: 9,
  TOP: 22,
  BLOCK_H: 58,
  /** 隐状态的小向量：4 格 */
  VEC_W: 22,
  VEC_H: 8,
  /** 写回箭头离文字或向量中心的水平距离 */
  PAD: 12,
  /** 循环面板：一列，块之间的空隙、括号离块的距离 */
  LOOP_W: 52,
  LOOP_GAP: 2,
  BRACKET: 6,
} as const;
export const LAT_BOTTOM = LAT.TOP + LAT.BLOCK_H;
export const LAT_IN_Y = LAT_BOTTOM + 13;
export const LAT_H = LAT_IN_Y + 10;

/** 第 i 列的左边 x */
export const latX = (i: number): number => i * (LAT.COL_W + LAT.GAP);

/** 把第 i 列写出的东西写回第 i+1 列输入的折线：从输出往右、在两列之间的空隙里往下、再往右到输入 */
export function feedPath(i: number): { d: string; from: { x: number; y: number }; end: { x: number; y: number } } {
  const x0 = latX(i) + LAT.COL_W / 2 + LAT.PAD;
  const mid = latX(i) + LAT.COL_W + LAT.GAP / 2;
  const x1 = latX(i + 1) + LAT.COL_W / 2 - LAT.PAD;
  return { d: `M ${x0} ${LAT.OUT_Y} H ${mid} V ${LAT_IN_Y}`, from: { x: mid, y: LAT_IN_Y }, end: { x: x1, y: LAT_IN_Y } };
}

/** 循环面板那一列的左边 x（居中） */
export const LOOP_X = (LAT.W - LAT.LOOP_W) / 2;
/** 循环面板从下往上第 j 块的顶边 y 和高度：r + 2 块等分 L 层方块的高度 */
export function loopBlockY(j: number, r: number): { y: number; h: number } {
  const n = r + 2;
  const h = (LAT.BLOCK_H - (n - 1) * LAT.LOOP_GAP) / n;
  return { y: LAT_BOTTOM - (j + 1) * h - j * LAT.LOOP_GAP, h };
}
```

- [ ] **Step 4: 实现组件**

新建 `src/components/viz/LatentPanel.tsx`：

```tsx
import { extraPositions, feedPath, LAT, LAT_H, LAT_IN_Y, latentColumns, latX, LOOP_X, loopBlocks, loopBlockY, LOOPS, THOUGHTS, type LatentKind } from '../../lib/latent-panels';
import { arrowHead } from '../../lib/viz-layout';
import { Block } from './primitives/Block';
import { Board } from './primitives/Board';

interface Props {
  kind: LatentKind;
}

const LABEL: Record<LatentKind, string> = {
  cot: `CoT：每个位置的最后一层采样出一个 token，写回下一个位置的输入；写回 ${THOUGHTS} 次以后写出答案，序列多出 ${THOUGHTS} 个位置`,
  continuous: `连续思维：不采样，最后一层的隐状态直接写回下一个位置的输入；写回 ${THOUGHTS} 次以后写出答案，序列多出 ${THOUGHTS} 个位置`,
  loop: `循环深度：同一个位置上，前段之后把同一个循环块走 ${LOOPS} 遍，再经过后段写出答案，序列长度不变`,
};

const FEED: Record<Exclude<LatentKind, 'loop'>, string> = { cot: '采样出的 token', continuous: '最后一层的隐状态' };

/** 写回的东西：token 是文字，隐状态是 4 格的小向量 */
function Item({ kind, text, x, y, cls, hl }: { kind: 'prompt' | 'token' | 'vector' | 'answer'; text: string; x: number; y: number; cls: string; hl?: string }) {
  if (kind === 'vector') {
    return <Block x={x - LAT.VEC_W / 2} y={y - LAT.VEC_H / 2} w={LAT.VEC_W} h={LAT.VEC_H} tone="accent" cells={4} hl={hl} className={`${cls} lat__vec`} />;
  }
  return (
    <text className={`${cls} lat__tok${kind === 'token' ? ' lat__tok--mid' : ''}`} x={x} y={y} textAnchor="middle" dominantBaseline="central">
      {text}
    </text>
  );
}

/**
 * latent-reasoning 页 Compare 面板（静态）：CoT、连续思维按位置展开，每一列是一个位置、一个方块是 L 层；循环深度只有一个位置，竖着画前段、r 遍循环块和后段。
 * 联动 key：feed（CoT 和连续思维的写回箭头、读数的第一行和维度表的「中间结果」一列 ↔ latent_reasoning.py 里 continuous_thoughts 写回的一行）；
 * loop（循环面板的循环块和括号、读数的第一行 ↔ looped_forward 里循环块的一行）；len（三个面板读数的第二行和「序列变长吗」一列）。
 */
export default function LatentPanel({ kind }: Props) {
  return (
    <div className="lat" data-lat={kind}>
      <Board width={LAT.W} height={LAT_H} label={LABEL[kind]} framed={false}>
        {kind === 'loop' ? <LoopBody /> : <UnrolledBody kind={kind} />}
      </Board>
      <div className="lat__read mono">
        {kind === 'loop' ? (
          <p className="lat__row" data-hl="loop">
            {'同一个循环块走 '}
            <b data-v="loop">{String(LOOPS)}</b>
            {' 遍'}
          </p>
        ) : (
          <p className="lat__row" data-hl="feed">
            {'写回：'}
            <b data-v="feed">{FEED[kind]}</b>
          </p>
        )}
        <p className="lat__row" data-hl="len">
          {'序列多出 '}
          <b data-v="len">{String(extraPositions(kind))}</b>
          {' 个位置'}
        </p>
      </div>
    </div>
  );
}

function UnrolledBody({ kind }: { kind: Exclude<LatentKind, 'loop'> }) {
  const cols = latentColumns(kind);
  return (
    <>
      {cols.map((c, i) => {
        const x = latX(i);
        const cx = x + LAT.COL_W / 2;
        return (
          <g key={i} className="lat__col">
            <Block x={x} y={LAT.TOP} w={LAT.COL_W} h={LAT.BLOCK_H} tone="muted" label="L 层" className="lat__layers" />
            <Item kind={c.input.kind} text={c.input.text} x={cx} y={LAT_IN_Y} cls="lat__in" />
            <Item kind={c.output.kind} text={c.output.text} x={cx} y={LAT.OUT_Y} cls="lat__out" />
          </g>
        );
      })}
      {cols.slice(0, -1).map((_, i) => {
        const p = feedPath(i);
        const tip = arrowHead(p.from.x, p.from.y, p.end.x, p.end.y, 6);
        const d = `${p.d} H ${tip.base.x}`;
        return (
          <g key={`f${i}`} className="lat__feed" data-hl="feed">
            <path className="lat__hit" d={d} />
            <path className="lat__line" d={d} />
            <polygon className="lat__head" points={tip.points} />
          </g>
        );
      })}
    </>
  );
}

function LoopBody() {
  const blocks = loopBlocks(LOOPS);
  const cx = LAT.W / 2;
  const recur = blocks.flatMap((b, j) => (b.role === 'recur' ? [loopBlockY(j, LOOPS)] : []));
  const top = recur[recur.length - 1].y;
  const bottom = recur[0].y + recur[0].h;
  const bx = LOOP_X + LAT.LOOP_W + 3;
  const bracket = `M ${bx} ${top} h ${LAT.BRACKET} V ${bottom} h ${-LAT.BRACKET}`;
  return (
    <>
      {blocks.map((b, j) => {
        const { y, h } = loopBlockY(j, LOOPS);
        const on = b.role === 'recur';
        return (
          <Block
            key={j}
            x={LOOP_X}
            y={y}
            w={LAT.LOOP_W}
            h={h}
            tone={on ? 'accent' : 'muted'}
            label={b.label}
            hl={on ? 'loop' : undefined}
            className={`lat__blk lat__blk--${b.role}`}
          />
        );
      })}
      <g className="lat__bracket" data-hl="loop">
        <path className="lat__hit" d={bracket} />
        <path className="lat__line" d={bracket} />
        <text className="lat__times" x={bx + LAT.BRACKET + 4} y={(top + bottom) / 2} dominantBaseline="central">
          {`× ${LOOPS}`}
        </text>
      </g>
      <text className="lat__in lat__tok" x={cx} y={LAT_IN_Y} textAnchor="middle" dominantBaseline="central">
        题
      </text>
      <text className="lat__out lat__tok" x={cx} y={LAT.OUT_Y} textAnchor="middle" dominantBaseline="central">
        答
      </text>
    </>
  );
}
```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/latent-panels.test.tsx`
Expected：`Tests  6 passed (6)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- LatentPanel（latent-reasoning 的「图示」：CoT、连续思维、循环深度三种写回方式） ---------- */
.viz-svg .lat__layers .viz-block__label { font-size: 9px; fill: var(--text-2); }
.viz-svg .lat__tok { font-weight: 700; }
.viz-svg .lat__in.lat__tok { fill: var(--text-2); font-weight: 400; }
.viz-svg .lat__tok--mid { fill: var(--accent); }
.viz-svg .lat__in.lat__tok--mid { fill: var(--text-2); }
.lat__line { fill: none; stroke: var(--accent); stroke-width: 1.5; }
.lat__head { fill: var(--accent); }
.viz-svg .lat__hit, .viz-svg [data-hl-on] .lat__hit { fill: none; stroke: transparent; stroke-width: 10px; }
.viz-svg .lat__blk .viz-block__label { font-size: 8.5px; }
.viz-svg .lat__times { font-size: 9.5px; font-weight: 700; fill: var(--accent); }
.lat__read { margin: 0; font-size: 0.78rem; line-height: 1.7; }
.lat__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.lat__read b { color: var(--accent); }
.lat__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
```

- [ ] **Step 7: 确认测试抓得住典型的错误**

改之前 `cp src/lib/latent-panels.ts /tmp/latent-panels.ts.bak` 和 `cp src/components/viz/LatentPanel.tsx /tmp/LatentPanel.tsx.bak`。每次只做一处改动，跑 `npx vitest run tests/unit/latent-panels.test.tsx`，看完从备份 `cp` 回去：

1. 循环深度也算多出位置：在 `src/lib/latent-panels.ts` 里把 `(kind === 'loop' ? 0 : THOUGHTS)` 改成 `THOUGHTS`。Expected：`Tests  2 failed | 4 passed (6)`（「the unrolled panels add one position per thought, the loop adds none; the loop is prelude, r passes of one block, then coda」、「loop: one position, three passes of the same block bracketed, and the sequence does not grow」）。
2. 下一列读到的不是上一列写出的：在 `src/lib/latent-panels.ts` 里把 `text: name(i - 1)` 改成 `text: name(i)`。Expected：`Tests  1 failed | 5 passed (6)`（「CoT writes sampled tokens back, the continuous panel writes hidden states back, and each next column reads what the last one wrote」）。
3. 写回箭头没有命中线：在 `src/components/viz/LatentPanel.tsx` 里删掉 `<path className="lat__hit" d={d} />` 这一行。Expected：`Tests  1 failed | 5 passed (6)`（「cot: three columns of L layers, two token write-backs and the answer」）。

恢复后 `cmp /tmp/latent-panels.ts.bak src/lib/latent-panels.ts` 和 `cmp /tmp/LatentPanel.tsx.bak src/components/viz/LatentPanel.tsx` 都没有输出，再跑一次，`Tests  6 passed (6)`。

- [ ] **Step 8: README**

`README.md`，「各知识点的图」那一组，在 `MlpBackpropStepper` 那一条前面加一条：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `LatentPanel`（latent-reasoning 的 Compare 面板，静态）：`<LatentPanel kind="cot|continuous|loop" />`，中间结果写回去的三种方式：CoT 和连续思维按位置展开（3 列，每列一个「L 层」方块，下面是输入、上面是这一列写出的东西，折线箭头写回下一列的输入），CoT 写回的是采样出的 token、连续思维写回的是 4 格的隐状态小向量；循环深度只有一个位置，从下到上是前段、3 遍循环块（主色，右边括号注「× 3」）和后段。读数是写回什么（或循环几遍）和序列多出几个位置。数据和几何在 `src/lib/latent-panels.ts`。读数的行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `lat__` 一节。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  70 passed (70)`、`Tests  484 passed (484)`；pytest `280 passed`；`45 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`551 passed`、`11 skipped`（还没有页面用这张图）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/latent-panels.ts src/components/viz/LatentPanel.tsx tests/unit/latent-panels.test.tsx src/styles/viz.css README.md
git commit -m "feat: LatentPanel for writing back a token, a hidden state or looping the same block"
```

---

### Task 8: latent-reasoning 知识点（软 token、隐状态写回和循环深度的 PyTorch 解法 + 页面 + E2E），从 chain-of-thought、cot-faithfulness 指过来

**推荐模型：** standard（内容照抄；窗口内论文多，限定词不能丢）

**Files:**
- Create: `solutions/reasoning/latent_reasoning.py`、`solutions/reasoning/test_latent_reasoning.py`、`tests/e2e/latent-reasoning.spec.ts`、`src/content/topics/reasoning/latent-reasoning.mdx`
- Modify: `src/content/topics/reasoning/chain-of-thought.mdx`（`related`）、`src/content/topics/reasoning/cot-faithfulness.mdx`（`faith-monitor` 的一句和 `related`）、`README.md`

**Interfaces:**
- Consumes：Task 7 的 `LatentPanel`；`Compare`、`ComparePanel`（`src/components/compare/`，`ComparePanel` 的 `name`、`note`、`from` 是纯文字）。
- Produces：
  - `soft_token(probs, emb, top_n=None)`：`probs` (…, V)、`emb` (V, d)，返回 (…, d)；`top_n` 时用 `torch.where` 把其余置 0 再归一化。
  - `continuous_thoughts(model, x, n)`：`model(x)` 返回 (batch, seq, d) 的最后一层隐状态，`x` 是输入嵌入；返回 `(x, thoughts)`，`x` 多出 $n$ 个位置。
  - `looped_forward(prelude, block, coda, x, r, k, sigma=1.0)`：`block` 吃 `torch.cat([e, s], -1)`，返回新的 `s`；前 $r-k$ 遍不记梯度。
  - 页面 `reasoning/latent-reasoning`，题目 id：`latent-what`（概念）、`latent-compare`（对比）、`latent-train`（开放）、`latent-cost`（开放）、`latent-impl`（手撕）。
  - `@hl` 行：`feed`（`continuous_thoughts` 里写回的一行）、`loop`（`looped_forward` 里循环块的一行）；`len` 只在图和维度表里。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/reasoning/test_latent_reasoning.py`：

```python
import torch

from latent_reasoning import continuous_thoughts, looped_forward, soft_token


def test_one_hot_probabilities_give_the_discrete_embedding():
    torch.manual_seed(0)
    emb = torch.randn(10, 4)
    ids = torch.tensor([3, 7])
    probs = torch.nn.functional.one_hot(ids, 10).float()
    assert torch.allclose(soft_token(probs, emb), emb[ids])
    assert torch.allclose(soft_token(probs, emb, top_n=3), emb[ids])


def test_the_soft_token_is_the_probability_weighted_mixture():
    torch.manual_seed(0)
    emb = torch.randn(5, 3)
    probs = torch.softmax(torch.randn(2, 5), dim=-1)
    out = soft_token(probs, emb)
    assert out.shape == (2, 3)
    manual = torch.stack([sum(probs[b, v] * emb[v] for v in range(5)) for b in range(2)])
    assert torch.allclose(out, manual, atol=1e-6)


def test_top_n_keeps_the_n_most_likely_tokens_and_renormalises():
    emb = torch.eye(4)  # 嵌入是单位阵时，输出就是用到的概率
    probs = torch.tensor([[0.1, 0.5, 0.3, 0.1]])
    out = soft_token(probs, emb, top_n=2)
    assert torch.allclose(out, torch.tensor([[0.0, 0.625, 0.375, 0.0]]))
    assert torch.allclose(out.sum(dim=-1), torch.ones(1))
    # top_n 等于词表大小时不改变结果
    assert torch.allclose(soft_token(probs, emb, top_n=4), probs)


def test_continuous_thoughts_feed_the_last_hidden_state_back_and_grow_the_sequence():
    torch.manual_seed(0)
    lin = torch.nn.Linear(4, 4)
    model = lambda x: torch.tanh(lin(x.cumsum(dim=1)))  # 因果的玩具模型：每个位置只看它和它前面的位置
    x0 = torch.randn(2, 3, 4)
    with torch.no_grad():
        x, thoughts = continuous_thoughts(model, x0, n=3)
        assert x.shape == (2, 6, 4) and thoughts.shape == (2, 3, 4)
        assert torch.equal(x[:, :3], x0)
        assert torch.equal(x[:, 3:], thoughts)
        # 第 i 个思维就是只看前 3 + i 个位置时最后一个位置的输出
        for i in range(3):
            assert torch.allclose(thoughts[:, i], model(x[:, : 3 + i])[:, -1])


def test_zero_thoughts_leave_the_input_unchanged():
    x0 = torch.randn(1, 2, 4)
    x, thoughts = continuous_thoughts(lambda x: x, x0, n=0)
    assert torch.equal(x, x0) and thoughts.shape == (1, 0, 4)


def _loop_parts(d=4):
    torch.manual_seed(0)
    prelude, block, coda = torch.nn.Linear(d, d), torch.nn.Linear(2 * d, d), torch.nn.Linear(d, d)
    return prelude, block, coda


def test_the_loop_keeps_the_sequence_length_and_matches_the_unrolled_computation():
    prelude, block, coda = _loop_parts()
    x = torch.randn(2, 5, 4)
    torch.manual_seed(1)
    out = looped_forward(prelude, block, coda, x, r=3, k=3)
    assert out.shape == x.shape
    torch.manual_seed(1)
    e = prelude(x)
    s = torch.randn_like(e)
    for _ in range(3):
        s = block(torch.cat([e, s], dim=-1))
    assert torch.allclose(out, coda(s))


def test_only_the_last_k_passes_record_gradients():
    prelude, block, coda = _loop_parts()
    seen = []
    def recording_block(z):
        seen.append(torch.is_grad_enabled())
        return block(z)
    out = looped_forward(prelude, recording_block, coda, torch.randn(1, 2, 4), r=5, k=2)
    assert seen == [False, False, False, True, True]
    out.sum().backward()
    assert block.weight.grad is not None and prelude.weight.grad is not None
    # 外面关了梯度时，每一遍都不记梯度
    seen.clear()
    with torch.no_grad():
        looped_forward(prelude, recording_block, coda, torch.randn(1, 2, 4), r=3, k=2)
    assert seen == [False, False, False]
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/reasoning/test_latent_reasoning.py`
Expected：`1 error`，收集时 `ModuleNotFoundError: No module named 'latent_reasoning'`。

- [ ] **Step 3: 实现**

新建 `solutions/reasoning/latent_reasoning.py`：

```python
"""隐式推理的三种写回：软 token（Soft Thinking）、隐状态写回（Coconut）、循环深度（2502.05171），PyTorch。"""
import torch


# @region:main
def soft_token(probs, emb, top_n=None):
    # @step:1 软 token：不采样，按下一 token 的概率把词表的嵌入加权平均
    if top_n is not None:
        kth = probs.topk(top_n, dim=-1).values[..., -1:]
        # 💡 只保留概率最高的 top_n 个（并列时会多留几个），其余置 0，再归一化成和为 1
        probs = torch.where(probs >= kth, probs, torch.zeros_like(probs))
        probs = probs / probs.sum(dim=-1, keepdim=True)
    return probs @ emb  # (batch, V) @ (V, d) -> (batch, d)；one-hot 时就是查表


def continuous_thoughts(model, x, n):
    # @step:2 隐状态写回：最后一个位置的最后一层隐状态直接接到输入后面，不采样、不查嵌入
    thoughts = []
    for _ in range(n):
        h = model(x)[:, -1:]  # model 返回每个位置最后一层的隐状态 (batch, seq, d)
        # ⚠️ 每个思维都要等上一个算完才能前向：n 个思维就是 n 次串行前向，训练时也没法一次并行算完
        x = torch.cat([x, h], dim=1)  # 序列多一个位置 @hl:feed
        thoughts.append(h)
    return x, torch.cat(thoughts, dim=1) if thoughts else x[:, :0]


def looped_forward(prelude, block, coda, x, r, k, sigma=1.0):
    # @step:3 循环深度：前段算出 e，状态 s 从随机噪声开始，同一个循环块走 r 遍，序列长度不变
    e = prelude(x)
    s = sigma * torch.randn_like(e)
    for i in range(r):
        # @step:4 截断反传：只有最后 k 遍记梯度，前面 r − k 遍不存激活
        with torch.set_grad_enabled(torch.is_grad_enabled() and i >= r - k):
            s = block(torch.cat([e, s], dim=-1))  # 每一遍都重新拿到 e @hl:loop
    return coda(s)
# @endregion
```

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm run test:py -- solutions/reasoning/test_latent_reasoning.py`
Expected：`7 passed`（都用 CPU、固定种子，不到 2 秒）。

Run: `npm run test:py`
Expected：`287 passed`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

先执行 `find solutions -name __pycache__ -prune -exec rm -rf {} +`。改之前 `cp solutions/reasoning/latent_reasoning.py /tmp/latent_reasoning.py.bak`。每次只做一处改动，跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/reasoning/test_latent_reasoning.py`，看完 `cp /tmp/latent_reasoning.py.bak solutions/reasoning/latent_reasoning.py` 改回去：

1. 只保留前 n 个以后不归一化：删掉 `soft_token` 里 `probs = probs / probs.sum(dim=-1, keepdim=True)` 这一行。Expected：`1 failed, 6 passed`（`test_top_n_keeps_the_n_most_likely_tokens_and_renormalises`）。
2. 写回第一个位置而不是最后一个：把 `h = model(x)[:, -1:]` 改成 `h = model(x)[:, :1]`。Expected：`1 failed, 6 passed`（`test_continuous_thoughts_feed_the_last_hidden_state_back_and_grow_the_sequence`）。
3. 少记一遍梯度：把 `i >= r - k` 改成 `i > r - k`。Expected：`1 failed, 6 passed`（`test_only_the_last_k_passes_record_gradients`）。
4. 循环块不再拿到 $e$：把 `s = block(torch.cat([e, s], dim=-1))` 改成 `s = block(torch.cat([s, s], dim=-1))`。Expected：`2 failed, 5 passed`（`test_the_loop_keeps_the_sequence_length_and_matches_the_unrolled_computation`、`test_only_the_last_k_passes_record_gradients`）。

恢复后 `cmp /tmp/latent_reasoning.py.bak solutions/reasoning/latent_reasoning.py` 没有输出，再跑一次，`7 passed`。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/latent-reasoning.spec.ts`：

```ts
import { expect, test, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'reasoning/latent-reasoning/';
const CODE = 'figure.ac';
const TITLE = '「Latent reasoning：连续思维与循环深度」那一页';
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

test('CoT writes sampled tokens back, the continuous panel writes hidden states back, and the loop repeats one block without growing the sequence', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(['CoT', '连续思维', '循环深度']);
  const cot = panel(page, 'CoT');
  await expect(cot.locator('.lat__layers')).toHaveCount(3);
  await expect(cot.locator('.lat__feed')).toHaveCount(2);
  await expect(cot.locator('.lat__out')).toHaveText(['t₁', 't₂', '答']);
  await expect(cot.locator('.lat__in')).toHaveText(['题', 't₁', 't₂']);
  await expect(cot.locator('[data-v="feed"]')).toHaveText('采样出的 token');
  await expect(cot.locator('[data-v="len"]')).toHaveText('2');
  const cont = panel(page, '连续思维');
  await expect(cont.locator('.lat__feed')).toHaveCount(2);
  await expect(cont.locator('.lat__vec')).toHaveCount(4);
  await expect(cont.locator('.lat__tok--mid')).toHaveCount(0);
  await expect(cont.locator('[data-v="feed"]')).toHaveText('最后一层的隐状态');
  await expect(cont.locator('[data-v="len"]')).toHaveText('2');
  const loop = panel(page, '循环深度');
  await expect(loop.locator('.lat__blk .viz-block__label')).toHaveText(['前段', '循环块', '循环块', '循环块', '后段']);
  await expect(loop.locator('.lat__times')).toHaveText('× 3');
  await expect(loop.locator('.lat__feed')).toHaveCount(0);
  await expect(loop.locator('.lat__row').first()).toHaveText('同一个循环块走 3 遍');
  await expect(loop.locator('[data-v="len"]')).toHaveText('0');
});

test('pointing at a write-back arrow lights both write-back paths, their readouts and the intermediate-result column', async ({ page }, info) => {
  await page.goto(URL);
  await point(panel(page, '连续思维').locator('.lat__feed .lat__head').first(), info.project.name === 'mobile');
  // 两个面板各 2 个写回箭头 + 1 行读数
  await expect(page.locator('.cmp__panels [data-hl="feed"][data-hl-on]')).toHaveCount(6);
  await expect(page.locator('.cmp__panels [data-hl-on]')).toHaveCount(6);
  await expect(page.locator('figure.cmp th[data-hl-on]')).toHaveText('中间结果');
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveCount(3);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('x = torch.cat([x, h], dim=1)');
});

test('the linked code lines light the write-back arrows and the loop block; the length readout lights its column', async ({ page }, info) => {
  await page.goto(URL);
  const mobile = info.project.name === 'mobile';
  const code = page.locator(CODE);
  const loopLine = code.locator('.ac__ln[data-hl="loop"]');
  await expect(loopLine).toHaveCount(1);
  await expect(loopLine).toContainText('s = block(torch.cat([e, s], dim=-1))');
  await loopLine.scrollIntoViewIfNeeded();
  await point(loopLine.locator('span').first(), mobile);
  // 3 遍循环块 + 括号 + 1 行读数 + 代码一行
  await expect(panel(page, '循环深度').locator('[data-hl="loop"][data-hl-on]')).toHaveCount(5);
  await expect(page.locator('[data-hl-on]')).toHaveCount(6);
  const feedLine = code.locator('.ac__ln[data-hl="feed"]');
  await expect(feedLine).toHaveCount(1);
  await point(feedLine.locator('span').first(), mobile);
  await expect(page.locator('[data-hl-on]')).toHaveCount(11);
  const len = panel(page, 'CoT').locator('.lat__row[data-hl="len"]');
  await len.scrollIntoViewIfNeeded();
  await point(len, mobile);
  // 三个面板的第二行读数 + 表头 + 三行
  await expect(page.locator('[data-hl-on]')).toHaveCount(7);
  await expect(page.locator('figure.cmp th[data-hl-on]')).toHaveText('序列变长吗');
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/reasoning/latent_reasoning.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def soft_token(probs, emb, top_n=None):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(5); // 4 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(2);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「Chain-of-Thought：为什么一步一步想有用」那一页');
});

test('the write-back paths, the hidden-state vectors and the loop block keep the accent colour in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const accent = await tokenColor(page, '--accent');
  expect(await panel(page, 'CoT').locator('.lat__line').first().evaluate((el) => getComputedStyle(el).stroke)).toBe(accent);
  expect(await panel(page, 'CoT').locator('.lat__out.lat__tok--mid').first().evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await panel(page, '连续思维').locator('.lat__vec .viz-block__rect').first().evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await panel(page, '循环深度').locator('.lat__blk--recur .viz-block__rect').first().evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await panel(page, '循环深度').locator('.lat__in').evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--text-2'));
  expect(await panel(page, '循环深度').locator('[data-v="loop"]').evaluate((el) => getComputedStyle(el).color)).toBe(accent);
});

test('the panels sit side by side on desktop and stack on mobile, the figures fit, and the CoT pages point here', async ({ page }, info) => {
  await page.goto(URL);
  const a = (await panel(page, 'CoT').locator('.cmp__panel').boundingBox())!;
  const c = (await panel(page, '循环深度').locator('.cmp__panel').boundingBox())!;
  if (info.project.name === 'mobile') expect(c.y).toBeGreaterThan(a.y + a.height - 1);
  else expect(Math.abs(c.y - a.y)).toBeLessThan(1);
  await expectFiguresFit(page);
  await page.goto('reasoning/cot-faithfulness/');
  await expect(page.locator('#interview .qi[data-qid="faith-monitor"]')).toContainText(TITLE);
  await page.goto('reasoning/chain-of-thought/');
  await expect(page.locator('#related a[href$="reasoning/latent-reasoning/"]')).toHaveCount(1);
});
```

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/latent-reasoning.spec.ts`
Expected：`45 page(s) built`；`12 failed`（页面还不存在）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 8: 写页面**

新建 `src/content/topics/reasoning/latent-reasoning.mdx`：

````mdx
---
title: Latent reasoning：连续思维与循环深度
module: reasoning
order: 12
summary: 文本 CoT 每一步都要采样成一个离散 token 再写回输入。latent reasoning 把一部分中间计算留在连续向量里：把隐状态直接写回、按概率混合嵌入，或在同一个位置反复用同一组层。换来的是更短的序列，代价是难训、难采样，人也读不了
keyPoints:
  - 三种写回：连续思维把最后一层的隐状态直接当下一个输入嵌入（`Coconut`，2412.06769）；软 token 不训练，用概率加权的嵌入混合代替采样出的 token（`Soft Thinking`，2505.15778）；循环深度在同一个位置把同一个循环块走 $r$ 遍，序列不变长（2502.05171）
  - 难训：连续思维没有文本可模仿。`Coconut` 用课程逐步把 CoT 的步骤换成连续思维；`LOTUS`（2606.31779）用循环 Transformer、对每个隐位置做 CoT token 的监督，作者称第一次在 3B 规模上追平显式 CoT，思考阶段的延迟乘上 $1/6.9$ 到 $1/2.5$
  - 难做 RL：直接写回隐状态没有采样这一步，也就没有对数概率。`NF-CoT`（2606.06447）用 normalizing flow 给连续思维精确似然，能直接在隐空间做策略梯度；`ATF`（2609.33271）用扩散头把下一个思维建模成多峰分布
  - 代价：中间结果读不了，CoT 监控的窗口跟着变小；2604.06374 发现只有从头训练的模型显出用了「叠加多个候选」的迹象，微调和不训练的设置里叠加塌缩或没用上；2611.37814 的摘要说循环遍数太多也会「想过头」
stats:
  - { value: "34.1 vs 42.9", label: "2412.06769：GSM8K 上连续思维和 CoT 的准确率，生成的 token 分别是 8.2 个和 25 个" }
  - { value: "3B", label: "2606.31779：作者称循环 Transformer 的 latent CoT 第一次追平显式 CoT 的规模" }
  - { value: "132 层", label: "2502.05171：前段 2 层、循环块 4 层、后段 2 层，平均走 32 遍时的等效深度" }
questions:
  - id: latent-what
    type: 概念
    q: 什么是 latent reasoning？它想绕开文本 CoT 的什么限制？主要有哪几类做法？
    a: |
      文本 CoT 的每一步都要从最后一层采样出一个 token，再查嵌入写回输入：中间状态被压成词表里的一个离散选择，每一步只能沿一条路径往下走，而且一个 token 一个 token 地串行生成。latent reasoning 把一部分中间计算留在连续向量里，不解码成文字。

      1. **连续思维**：`Coconut`（2412.06769）用 `<bot>`、`<eot>` 两个特殊 token 标出隐模式的起止，在隐模式里「直接把最后一层的隐状态当成下一个输入嵌入」，称为连续思维。`CODI`（2502.21074）同时训练显式 CoT 的老师任务和隐式 CoT 的学生任务，对齐一个指定 token 上的隐状态，把推理蒸馏进连续空间。
      2. **软 token**：`Soft Thinking`（2505.15778）不训练：思考阶段把下一 token 的概率向量当作「概念 token」，输入用概率加权的嵌入混合 $\sum_k p_k e_k$，不再采样出一个 token；作答阶段照常采样离散 token。
      3. **循环深度**：在同一个位置上把同一组层反复用 $r$ 遍，序列不变长，多出来的是深度。2502.05171 把模型分成前段、循环块和后段；2502.17416 的摘要说，$k$ 层循环 $L$ 遍在很多合成推理题上接近 $kL$ 层的不循环模型，并证明循环模型能用 $T$ 遍模拟 $T$ 步 CoT。

      更早的 pause token（2310.02226）在输入后面接一串可学习的暂停 token，等最后一个暂停 token 之后才取输出，相当于作答前多给几步计算。论文发现预训练和微调都加暂停才有收益（1B 模型 9 个任务里 8 个提升）；只在微调时加，效果好坏不一，GSM8K 上甚至变差。
  - id: latent-compare
    type: 对比
    q: 对照本页「图示」一节，三个面板写回的东西有什么不同？为什么 CoT 和连续思维的序列每步多一个位置，循环深度的不变？
    a: |
      - **CoT**：每一列最后一层采样出 $t_1$、$t_2$，查嵌入后写回下一列的输入。写回的是词表里的一个离散选择，人能读，但其他候选在采样时就丢了。
      - **连续思维**：箭头和 CoT 一样从上一列连到下一列，写回的却是最后一层的隐状态 $h_1$、$h_2$（图里 4 格的小向量），不经过采样，也不查嵌入。
      - **循环深度**：只有题目这一个位置，前段之后同一个循环块走 3 遍，再经过后段写出答案。

      前两种都要新开一个位置放写回的东西，所以序列多出 2 个位置，后面的位置做注意力时要读的前文也跟着变长。循环深度把中间结果留在这个位置的隐状态里，在深度方向反复更新，序列多出 0 个位置；多花的计算是 3 遍循环块，而不是更多的 token。
  - id: latent-train
    type: 开放
    q: 连续思维为什么难训、难做 RL？`Coconut`、`CODI`、`LOTUS`、`NF-CoT` 各怎么处理？
    a: |
      **为什么难训。** 连续思维没有现成的文本可以模仿，而且每个思维都要用上一个思维的隐状态，没法像有 CoT 文本时那样用 teacher forcing 一次并行算完：`Coconut` 安排 $n$ 个连续思维时要做 $n+1$ 次前向。

      1. **课程**（`Coconut`）：先在普通 CoT 上训练；第 $k$ 个阶段把 CoT 的前 $k$ 步换成 $k \times c$ 个连续思维（GSM8K 上 $c = 2$，ProntoQA、ProsQA 上 $c = 1$），换阶段时重置优化器状态。问题和连续思维上的损失被屏蔽，只在剩下的语言部分算，所以目标不是让连续思维压缩被删掉的那一步，而是帮助预测后面的推理。不用课程时，GSM8K 准确率从 34.1 掉到 14.4。
      2. **自蒸馏**（`CODI`，2502.21074）：显式 CoT 当老师、隐式 CoT 当学生，在一个指定 token 上对齐两者的隐状态。摘要说它是第一个在 `GPT-2` 规模上、在 GSM8K 上追平显式 CoT 的隐式 CoT 方法，压缩率为 3.1x。
      3. **逐位置监督**（`LOTUS`，2606.31779）：摘要说已有的 latent CoT 方法在 1B 参数以上不如显式 CoT，规模越大差距越大。它用带填充的循环 Transformer 并行处理 $K$ 个隐块、迭代 $R$ 遍，每个隐位置都用对应 CoT 步骤的 token 做交叉熵监督。作者称这是第一个在 3B 规模上追平显式 CoT 的 latent CoT 方法，思考阶段的延迟乘上 $1/6.9$ 到 $1/2.5$。

      **为什么难做 RL。** 策略梯度要从策略里采样，还要算采到的东西的对数概率。`Coconut` 式的连续思维是隐状态直接写回，没有采样这一步，也就没有对数概率，奖励只能落在最后的文本 token 上。

      4. **给连续思维一个分布**：`NF-CoT`（2606.06447）在骨干里放一个 `TARFlow` 式的 normalizing flow，给从显式 CoT 蒸馏出的紧凑连续思维建立可算的概率模型：连续思维的位置由 flow 头生成，文本位置由普通的输出头生成，在同一条因果流里。于是连续思维有了精确似然，能用原来的 KV cache 按概率解码，也能直接在隐空间做策略梯度。`ATF`（2609.33271）用一个轻量的扩散头把下一个连续思维建模成多峰分布，采样后写回；摘要说它能从 RL 和更多的测试时思考里获益。
  - id: latent-cost
    type: 开放
    q: latent reasoning 有什么代价？连续思维真的在「同时保留多个候选」吗？
    a: |
      - **读不了**：中间结果是向量，要知道模型在想什么，得另外解码，例如把隐状态送进词表的输出层看最可能的 token。`LOTUS` 的摘要说，把循环后的隐状态送进底座的输出层，能读出正确的推理步骤，有时还能读出别的合理的中间步骤。读 CoT 是监控推理模型的主要手段，见「CoT 忠实性与可监控性」那一页；推理挪进隐状态，这个窗口就变小了。
      - **采样**：`Coconut` 式的写回里没有随机性，同一个输入每次走出同样的连续思维，不能像 CoT 那样采样多条路径再投票。2509.25239 的形式化比较说，隐式思维比本质上串行的 CoT 更能高效地并行计算；CoT 则靠随机解码做近似计数和采样。
      - **叠加不一定发生**：`Coconut` 的摘要认为连续思维能同时编码几个可能的下一步，像广度优先搜索一样不过早选定一条路。2604.06374 在三种设置下检验：不训练（`Soft Thinking`）、微调（`Coconut`）、从头训练。只有从头训练的模型显出用了叠加的迹象；另外两种里，叠加要么塌缩，要么根本没用上，模型找了捷径，比如在 ProsQA 上直接从问题的表示里读出答案，不用隐 token 也差不多准。作者认为原因是自然语言预训练让模型在最后几层倾向于选定一个 token，以及模型容量的影响。
      - **规模**：`Coconut` 在 `Llama 3.2-3B`、`Llama 3-8B` 上也有提升，但论文说不如在 `GPT-2` 上明显。
      - **循环深度要串行地走**：2502.05171 的模型前段 2 层、循环块 4 层、后段 2 层，训练时每次的遍数从对数正态泊松分布里抽、平均 32 遍，等效深度 $2 + 4 \times 32 + 2 = 132$ 层；反传只经过最后 8 遍。遍数太多也会「想过头」：2611.37814 的摘要说性能随循环遍数先升后降，标准 SFT 的循环语言模型在推理深度超过训练深度时，GSM8K 上掉 77.2%。按需停止是一个办法：2607.14427 在一个 135M 级的模型上发现，每个 token 的循环状态会收敛到不动点，「输出稳定就停」这条不训练的规则用平均 4.94 遍达到固定走 8 遍的质量（平均深度少 38%）；作者说这只在一个规模、一个随机种子上验证过。
  - id: latent-impl
    type: 手撕
    q: 用 PyTorch 写三个函数：`Soft Thinking` 的概率加权嵌入（可选只保留概率最高的 n 个）、`Coconut` 式的隐状态写回、循环深度的前向（只对最后 k 遍反传）。
    a: |
      完整代码和测试见本页「手撕」一节。核心是三处写回：

      ```python
      e_soft = probs @ emb                                  # 软 token：(batch, V) @ (V, d)
      x = torch.cat([x, model(x)[:, -1:]], dim=1)           # 隐状态写回：序列多一个位置
      s = block(torch.cat([e, s], dim=-1))                  # 循环深度：同一个块，每一遍都拿到 e
      ```

      要点：

      - **软 token**：`probs` 是 one-hot 时就是普通的嵌入查表。只保留前 n 个时，用 `torch.where` 把其余概率置 0，再归一化成和为 1。
      - **隐状态写回**：每一步取最后一个位置的最后一层隐状态，接到输入后面；$n$ 个思维要 $n$ 次串行前向。
      - **循环深度**：状态 $s_0$ 从随机噪声开始，每一遍 $s_i = R(e, s_{i-1})$ 都重新拿到前段的输出 $e$；前 $r - k$ 遍关掉梯度，只有最后 $k$ 遍记梯度。
      - **测试**：one-hot 时等于查表；只保留前 n 个时归一化正确；写回 $n$ 步以后序列多 $n$ 个位置，写回的正是上一步最后一个位置的输出；循环的输出形状和输入一样，和手动展开的结果相同；只有最后 $k$ 遍记梯度。
related: [chain-of-thought, cot-faithfulness]
papers:
  - { title: "Think before you speak: Training Language Models With Pause Tokens", arxiv: "2310.02226", year: 2023 }
  - { title: "Training Large Language Models to Reason in a Continuous Latent Space", arxiv: "2412.06769", year: 2024 }
  - { title: "Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach", arxiv: "2502.05171", year: 2025 }
  - { title: "Reasoning with Latent Thoughts: On the Power of Looped Transformers", arxiv: "2502.17416", year: 2025 }
  - { title: "CODI: Compressing Chain-of-Thought into Continuous Space via Self-Distillation", arxiv: "2502.21074", year: 2025 }
  - { title: "Soft Thinking: Unlocking the Reasoning Potential of LLMs in Continuous Concept Space", arxiv: "2505.15778", year: 2025 }
  - { title: "A Formal Comparison Between Chain of Thought and Latent Thought", arxiv: "2509.25239", year: 2025 }
  - { title: "The Illusion of Superposition? A Principled Analysis of Latent Thinking in Language Models", arxiv: "2604.06374", year: 2026 }
  - { title: "Latent Reasoning with Normalizing Flows", arxiv: "2606.06447", year: 2026 }
  - { title: "Bridging the Gap Between Latent and Explicit Reasoning with Looped Transformers", arxiv: "2606.31779", year: 2026 }
  - { title: "Per-Token Fixed-Point Convergence in Depth-Recurrent Transformers", arxiv: "2607.14427", year: 2026 }
  - { title: "Next Thoughts Are Distributions: Generative Autoregressive Reasoning in the Latent Space", arxiv: "2609.33271", year: 2026 }
  - { title: "Rectifying Latent Dynamics inside Looped Transformers", arxiv: "2611.37814", year: 2026 }
reviewed: false
updated: 2026-12-16
---
import Callout from '@/components/content/Callout.astro';
import Compare from '@/components/compare/Compare.astro';
import ComparePanel from '@/components/compare/ComparePanel.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import LatentPanel from '@/components/viz/LatentPanel';

## 直觉

CoT 有用，是因为中间结果写回了输入，后面的位置能接着算（见「Chain-of-Thought：为什么一步一步想有用」那一页）。但写回之前，最后一层的隐状态要先压成词表里的一个 token：几千维的向量变成一个离散选择，没选中的候选就丢了，而且每一步都要多生成一个 token。

latent reasoning 换一种写回的方式：直接写回隐状态，写回按概率混合的嵌入，或者干脆不写回序列，在同一个位置上把同一组层多走几遍。

<mark>省掉的是解码成文字这一步；丢掉的是采样、似然和可读性。latent reasoning 的大部分工作，都是在想办法把这三样找回来。</mark>

## 图示

<Compare
  label="中间结果写回去的三种方式"
  legend={[
    { tone: 'accent', label: '写回的中间结果、重复使用的循环块' },
    { tone: 'muted', label: 'L 层的 Transformer' },
  ]}
  legendNote="每一列是一个位置：下面是输入，上面是这一列写出的东西，折线箭头把它写回下一列的输入"
  corner="写回方式"
  mobile="stack"
  columns={[
    { label: '中间结果', key: true, hl: 'feed' },
    { label: '人能读吗' },
    { label: '序列变长吗', hl: 'len' },
    { label: '怎么训练' },
    { label: '能否采样多条路径' },
  ]}
  rows={[
    { name: 'CoT', cells: ['采样出的 token', '能，但不一定忠实', '每步多一个位置', 'SFT、RL', '能，每步都在采样'] },
    { name: '连续思维', cells: ['最后一层隐状态', '不能直接读', '每步多一个位置', '课程：逐步换掉 CoT', '不能，没有随机性'] },
    { name: '循环深度', cells: ['循环块的隐状态', '不能直接读', '不变', '训练时随机抽遍数', '中间不采样'] },
  ]}
>
  <ComparePanel name="CoT" note="采样出 token，查嵌入再写回">
    <LatentPanel kind="cot" />
  </ComparePanel>
  <ComparePanel name="连续思维" note="最后一层的隐状态直接写回" from="不采样">
    <LatentPanel kind="continuous" />
  </ComparePanel>
  <ComparePanel name="循环深度" note="同一个位置走 3 遍循环块" from="不加位置">
    <LatentPanel kind="loop" />
  </ComparePanel>
  <Fragment slot="caption">

电脑上把鼠标移到写回的折线箭头上（手机上点一下），两个面板的写回箭头、第一行读数和表格的「中间结果」一列一起高亮；移到循环面板的循环块上，3 遍循环块、右边的括号和这一面板的第一行读数一起高亮；移到第二行读数上，三个面板的这一行和「序列变长吗」一列一起高亮。

示意：两种按位置展开的面板都写回 2 次，循环面板走 3 遍；只画写回的路径，不模拟模型真的怎么算。表里「怎么训练」一列各举一种做法：CoT 是有 CoT 数据的 SFT 和 RL，连续思维是 `Coconut` 的课程，循环深度是 2502.05171 的预训练。

  </Fragment>
</Compare>

## 推导

**三种写回。** 记词表的嵌入矩阵为 $E \in \mathbb{R}^{V \times d}$，第 $t$ 个位置最后一层的隐状态为 $h_t$，下一 token 的概率为 $p_t = \mathrm{softmax}(W h_t)$。CoT 采样 $y_t \sim p_t$ 再查表；软 token 用概率加权的嵌入；连续思维直接用 $h_t$：

$$
\begin{aligned}
x_{t+1}^{\text{CoT}} &= E_{y_t} \\
x_{t+1}^{\text{soft}} &= p_t^\top E \\
x_{t+1}^{\text{连续}} &= h_t
\end{aligned}
$$

$p_t$ 是 one-hot 时软 token 就退化成 CoT。软 token 是词表嵌入的凸组合，离模型见过的输入近，所以 `Soft Thinking` 可以不训练；论文也说连续的概念 token 会把模型带到训练分布之外，因此加了按熵提前结束思考的 `Cold Stop`。连续思维的 $h_t$ 是最后一层的表示，模型没在输入端见过它，要专门训练：`Soft Thinking` 的消融里，不训练、直接写回隐状态的做法在 AIME 2024 和 LiveCodeBench 上都是 0 分。

**循环深度。** 2502.05171 的写法：前段 $P$ 把输入嵌入到隐空间，状态从随机噪声开始，循环块 $R$ 每一遍都重新拿到 $e$，最后由后段 $C$ 输出：

$$
\begin{aligned}
e &= P(x) \\
s_0 &\sim \mathcal{N}(0, \sigma^2 I) \\
s_i &= R(e, s_{i-1}), \quad i = 1, \dots, r \\
p &= C(s_r)
\end{aligned}
$$

前段、循环块、后段分别是 $\ell_P$、$\ell_R$、$\ell_C$ 层时，走 $r$ 遍的串行深度是 $\ell_P + r\,\ell_R + \ell_C$，参数量却只算一份循环块。训练时 $r$ 每次随机抽，测试时可以按需要多走几遍。

<Callout type="warn">
本页训练连续思维、循环深度的结果大多来自 `GPT-2` 到 3.5B 的模型，以及数学、逻辑类的题目（`Soft Thinking` 不训练，用的是 32B、70B 的推理模型）。`LOTUS` 的摘要也说，已有的 latent CoT 方法在 1B 参数以上不如显式 CoT，规模越大差距越大；把这些方法用到大模型上还没有定论。
</Callout>

**为什么叫「推理算力」。** 连续思维和 CoT 一样，每多一个思维就多一个位置、多一次前向；循环深度不加位置，每多一遍就多 $\ell_R$ 层的串行计算。两者都是在不增加参数的前提下，让答案之前的串行计算变多，和「Chain-of-Thought：为什么一步一步想有用」那一页说的串行深度是同一件事。

## 手撕

下面用 PyTorch 写三种写回：软 token 的概率加权嵌入（可选只保留概率最高的 n 个）、`Coconut` 式的隐状态写回、循环深度的前向（只对最后 $k$ 遍反传）。模型都由参数传进来，测试里用 `torch.nn.Linear` 拼出玩具模型。测试检查：one-hot 时等于查表；只保留前 n 个时归一化正确；写回 $n$ 步以后序列多 $n$ 个位置，写回的正是上一步最后一个位置的输出；循环的输出和手动展开一致；只有最后 $k$ 遍记梯度。带琥珀色竖线的行和上面的图联动。

<AnnotatedCode src="reasoning/latent_reasoning.py" region="main" />
````

- [ ] **Step 9: 已有页面的指向和 `related`**

`src/content/topics/reasoning/chain-of-thought.mdx`：

原文：

```mdx
related: [self-consistency, test-time-scaling, cot-faithfulness]
```

改成：

```mdx
related: [self-consistency, test-time-scaling, cot-faithfulness, latent-reasoning]
```

（6a 的待办。）

`src/content/topics/reasoning/cot-faithfulness.mdx`：

原文：

```mdx
部署时把 CoT 监控和别的安全手段一起用。
```

改成：

```mdx
部署时把 CoT 监控和别的安全手段一起用。如果推理干脆不写成文字，CoT 监控就无从下手，把中间计算挪进隐状态的做法见「Latent reasoning：连续思维与循环深度」那一页。
```

`src/content/topics/reasoning/cot-faithfulness.mdx`：

原文：

```mdx
related: [chain-of-thought, reward-hacking]
```

改成：

```mdx
related: [chain-of-thought, latent-reasoning, reward-hacking]
```

- [ ] **Step 10: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/latent-reasoning.spec.ts tests/e2e/cot-faithfulness.spec.ts`
Expected：`46 page(s) built`；`24 passed`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 11: README**

`README.md`，联动 key 清单，在 mlp-backprop 那一段前面：

原文：

```markdown
mlp-backprop 的计算图节点
```

改成：

```markdown
latent-reasoning 的 `feed`（CoT 和连续思维面板的写回箭头、两个面板读数的第一行、维度表的「中间结果」一列，以及 `latent_reasoning.py` 里 `continuous_thoughts` 写回的一行）、`loop`（循环面板的 3 遍循环块和括号、这一面板读数的第一行和 `looped_forward` 里循环块的一行）、`len`（三个面板读数的第二行和「序列变长吗」一列）；mlp-backprop 的计算图节点
```

`README.md`，「现有的解法」那一句，在 `coding/mlp_backprop.py` 前面：

原文：

```markdown
、`coding/mlp_backprop.py`（NumPy
```

改成：

```markdown
、`reasoning/latent_reasoning.py`（软 token 的概率加权嵌入（可选只保留概率最高的 n 个）、`Coconut` 式的隐状态写回、循环深度的前向和只对最后 k 遍的截断反传，PyTorch）、`coding/mlp_backprop.py`（NumPy
```

- [ ] **Step 12: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  484 passed (484)`；pytest `287 passed`；`46 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`565 passed`、`11 skipped`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 60、对比 34、计算 32、开放 36、手撕 29，共 191 题。

Run: `grep -n "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立" src/content/topics/reasoning/latent-reasoning.mdx solutions/reasoning/latent_reasoning.py`
Expected：没有输出。

- [ ] **Step 13: 人工看一遍，量维度表**

`npm run build && npx astro preview --port 4399 --host 127.0.0.1`，打开 `http://127.0.0.1:4399/reasoning/latent-reasoning/`：
- 1280 宽：三个面板并排，高度一样（150 × 103 的画板）。CoT 面板三列，每列一个「L 层」方块，写回的是文字 $t_1$、$t_2$；连续思维面板写回的是主色的 4 格小向量，标「不采样」；循环面板只有一列，从下到上前段、3 个主色循环块、后段，右边括号注「× 3」，标「不加位置」。读数：CoT「写回：采样出的 token」「序列多出 2 个位置」；连续思维「最后一层的隐状态」「2」；循环「同一个循环块走 3 遍」「序列多出 0 个位置」。
- 维度表 3 行 × 5 列，表头「中间结果」「人能读吗」「序列变长吗」「怎么训练」「能否采样多条路径」，没有横向滚动条。在浏览器控制台量余量（应该 ≥ 30px，计划作者量的是 54px）：

  ```js
  const w = document.querySelector('.cmp__table-wrap'); const t = w.querySelector('table'); t.style.width = 'max-content'; console.log(w.clientWidth - t.getBoundingClientRect().width); t.style.width = '';
  ```

- 鼠标移到写回箭头上（细线也容易指中）：两个面板的写回箭头、读数第一行、「中间结果」一列和「手撕」里 `x = torch.cat([x, h], dim=1)` 一行一起高亮；移到循环块上：循环块、括号、读数第一行和 `s = block(…)` 一行高亮；移到「序列变长吗」的表头上：三个面板的读数第二行高亮。
- `latent-compare` 的题干以「对照本页「图示」一节，」开头，下面有「↑ 回看图示对比」。推导一节的两组式子一行一个，没有被截断。
- 390 宽：三个面板上下排，没有多出的空白；维度表在自己的框里横向滚动；展开所有答案，页面没有横向滚动，公式不在自己的框里滚动。
- 暗色主题：写回箭头、小向量和循环块是主色，看得清。
- 页面底部「相关知识点」有 chain-of-thought、cot-faithfulness，两页底部也链回本页；cot-faithfulness 的 `faith-monitor` 有指向本页的一句。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 14: 提交**

```bash
git add solutions/reasoning/latent_reasoning.py solutions/reasoning/test_latent_reasoning.py tests/e2e/latent-reasoning.spec.ts src/content/topics/reasoning/latent-reasoning.mdx src/content/topics/reasoning/chain-of-thought.mdx src/content/topics/reasoning/cot-faithfulness.mdx README.md
git commit -m "feat: latent-reasoning topic with soft tokens, hidden-state write-back and looped depth, tests and E2E; link it from chain-of-thought and cot-faithfulness"
```

---

## 依赖 6a 的原文

本计划的「原文」有 18 处在已有页面上（README 的插入另算）。按写它们的计划分：

- **6a 写的（5 处，加上 README 的顺序）：**
  1. chain-of-thought `cot-what` 的「怎么训练不在本页展开。」（Task 2；6a 事实核对 T2-8 加的，控制方确认 6a 的修正不碰它）。
  2. bon-beam-mcts `search-mcts-open` 最后一段末尾的「这是观点，不是定论。」（Task 2）。**没有**用「论文的结论是：……仍是很大的挑战。」那一句：6a 的修正（`a788747`）把它从编号列表里拿了出来，之后还可能再改；第 75、77 行附近都不要用。
  3. chain-of-thought `cot-why` 的「是另一个问题（忠实性），本页不展开。」（Task 6）。
  4. chain-of-thought 的 `related: [self-consistency, test-time-scaling]`（Task 6），Task 8 再在 Task 6 的结果上改一次。
  5. README 的三个锚点是第一阶段写的（`MlpBackpropStepper` 那一条、mlp-backprop 的联动 key 那一段、「现有的解法」里的 `coding/mlp_backprop.py`），在 6a 之后仍各出现一次；新条目排在 6a 的条目后面、锚点前面。
- **第 2 批写的（10 处）：** grpo-variants 的 `related`；ppo-dpo-grpo 的「DeepSeek-R1-Zero（以及 R1 的推理阶段）走的就是这条路。」；rlvr 的「这个争论不在本页展开；」；entropy-collapse 的「放在 Reasoning 模块讨论。」「这部分在 Reasoning 模块展开。」和 `related`；rl-scaling 的「还有争论，在 Reasoning 模块展开。」和 `related`；reward-hacking 的 `related`。
- **本计划前面的任务写的（3 处）：** r1-style-rl 的「GPU 小时只要四阶段训练的 1/10。」和 `related`（Task 4）；cot-faithfulness 的「部署时把 CoT 监控和别的安全手段一起用。」和 `related`（Task 8）。

6a 的修正（`a788747`、`e0e1978`）改了 chain-of-thought 第 ~10、~166、~174 行，self-consistency、test-time-scaling 的多处，bon-beam-mcts 第 ~9、~26、~75、~77、~167 行，以及 `src/lib/vote-accuracy.ts` 的注释。本计划的原文都不在这些行上；self-consistency、test-time-scaling 本计划不改。

开始前逐条确认（每条应该打印 1）：

```bash
grep -c "怎么训练不在本页展开。" src/content/topics/reasoning/chain-of-thought.mdx
grep -c "是另一个问题（忠实性），本页不展开。" src/content/topics/reasoning/chain-of-thought.mdx
grep -c "^related: \[self-consistency, test-time-scaling\]$" src/content/topics/reasoning/chain-of-thought.mdx
grep -c "这是观点，不是定论。" src/content/topics/reasoning/bon-beam-mcts.mdx
grep -c "^related: \[ppo-dpo-grpo, rlvr, loss-aggregation, entropy-collapse, train-inference-mismatch\]$" src/content/topics/alignment-rl/grpo-variants.mdx
grep -c "DeepSeek-R1-Zero（以及 R1 的推理阶段）走的就是这条路。" src/content/topics/alignment-rl/ppo-dpo-grpo.mdx
grep -c "这个争论不在本页展开；" src/content/topics/alignment-rl/rlvr.mdx
grep -c "放在 Reasoning 模块讨论。" src/content/topics/alignment-rl/entropy-collapse.mdx
grep -c "这部分在 Reasoning 模块展开。" src/content/topics/alignment-rl/entropy-collapse.mdx
grep -c "^related: \[grpo-variants, ppo-clip-gae\]$" src/content/topics/alignment-rl/entropy-collapse.mdx
grep -c "还有争论，在 Reasoning 模块展开。" src/content/topics/alignment-rl/rl-scaling.mdx
grep -c "^related: \[loss-aggregation, rlvr\]$" src/content/topics/alignment-rl/rl-scaling.mdx
grep -c "^related: \[reward-models, rlvr, rlhf-rlaif, dpo-variants\]$" src/content/topics/alignment-rl/reward-hacking.mdx
grep -c "^related: \[rlhf-rlaif, reward-models, prm-orm, ppo-dpo-grpo, ppo-clip-gae, grpo-variants, rl-scaling, reward-hacking\]$" src/content/topics/alignment-rl/rlvr.mdx
```

**对不上时：**
- 句子还在、只是前后改了：只换任务里给的那一段，前后照新的原文保留。
- 句子不在了（6a 的修正删掉或改写了）：
  - chain-of-thought 的两句：在同一道题答案的最后一段末尾加任务里「改成」的那半句（「怎么训练见「R1 式 RL：推理模型是怎么训出来的」那一页。」、「写出来的推理是不是模型真正的计算过程，见「CoT 忠实性与可监控性」那一页。」）；E2E 只查答案里有页面标题、没有「本页不展开」。
  - bon-beam-mcts：把「R1 最后没有用搜索……」那一段加在 `search-mcts-open` 答案的最后；E2E 只查答案里有页面标题。
  - entropy-collapse、rl-scaling、rlvr 的句子：在同一段末尾加一句「见「RL 能否扩展推理能力：pass@k 之争」那一页。」。
- `related` 和上面不一样（6a 或之后的修正加了别的）：在现有列表末尾加本计划的那一项；加完超过 8 个的停下来问控制方。rlvr 那一行只用来确认还是 8 个：不是 8 个的，按 Design decision 3 重新考虑要不要加进 `related`。
- README 的锚点不唯一或找不到：停下来问控制方。

## 已知的取舍（批次审核时请用户看）

1. **非 Compare 页的对比题（Design decision 2）。** r1-style-rl、rl-reasoning-boundary、cot-faithfulness 各有一道对比题，照 6a 的 `sc-compare` 和 5d 的先例。不同意的话改成概念题，E2E 里 `.qi__fig` 的计数改成 0。
2. **rlvr 只加正文链接（Design decision 3）。** 备选是把 rlvr 的 `related` 里的 `rl-scaling` 换成 `rl-reasoning-boundary`，改法写在 Design decision 3。
3. **示意数据。** `PassKExplorer` 是玩具模型（不是 2610.39295 的指数倾斜），`FaithGrid` 的计数是示意；两处的图注都写明了。玩具里「只锐化已解的题」的交叉点 $k \approx 8.1$ 出现在 stats 里，label 写的是「本页玩具模型」。
4. **窗口内的论文只用了摘要和前沿文件（E11）。** 每条都放在面试追问里，带出处，限定词照搬。核对阶段最该看的见「6b 决定」的「最需要核对的事实」。
5. **R1 的「不成功的尝试」**：r1-style-rl 不讲 PRM、MCTS 的失败（bon-beam-mcts 讲了，带作者的先说明和位置）；r1-style-rl 只在 `r1-zero` 写「ORM、PRM 都没用」，Kimi 一条写「同样不用 MCTS、value function 和 PRM」。bon-beam-mcts 加的一句只说 R1 最后用了什么。
6. **R1-Zero 的 86.7%**：是 v1 表 2 的 cons@64，页面写了「（v1 表 2）」。R1 v2 附录 E.4 里 R1 的多数投票也是 79.8% → 86.7%，两个 86.7 是不同模型的，不要合并。
7. **已有页面的余量**：glu-ffn、hyper-connections-attnres 的维度表只有 29px（不是本计划改的，本计划也不改）。

## Self-review

- **覆盖：** 四个知识点的 order、题数、图的类型、手撕（rl-reasoning-boundary 必做，其余三页可选、都做了）和前沿文件 D 表一致；D 节之后「6b」的反向链接都做了（grpo-variants、ppo-dpo-grpo、rlvr、entropy-collapse ×2、rl-scaling、chain-of-thought ×2、reward-hacking），bon-beam-mcts 的可选待办也做了；6a 的三条 6b 待办都做了。
- **联动：** 每页的 `data-hl` key 只表示一种东西（见「联动 key」表）；带 `data-hl` 的细线（pass@k 的 RL 曲线和交叉线、写回箭头、循环括号）都有透明的命中线；E2E 对每个 key 都悬停或点了代码行。
- **数字：** 「预期的数字」表的每一格都是计划作者在 `a788747` 的副本上逐个任务跑出来的；每个任务的完整检查写的是同一组数字。计划作者还按本计划的文字（新建文件的全文、CSS、README 和每处「原文 / 改成」）在基线的副本上逐个任务重做了一遍，每个任务结束时的文件和演练的提交逐字节相同，`git add` 的列表和提交信息也对得上。
- **类型一致：** `R1Figure({ step })`、`PassKCurves({ lam, log2k, rescue })`、`FaithGrid`、`LatentPanel({ kind })` 在任务的 Interfaces、组件、单元测试、MDX 里写法一致；Python 的函数名和 Interfaces 一致；TS 和 Python 的 pass@k、$\alpha$ 用同一组测试数字。
- **没有占位符：** 每个新文件都给了全文；每处修改都给了原文和改成；每个检查都给了预期输出。
- **措辞：** 四页和四个解法都按「6a 审核后确认的事实」grep 过（没有「缩小」「少 x 倍」「下一题」「窗口内」「带作者的限定」「各次采样不独立」）；限定词在 keyPoints、summary、推导和答案里一致（例如 2503.11926 的混淆实验「在一个非前沿的 agent 上」、2607.20543、2611.37814、2609.37312 的说法）。
