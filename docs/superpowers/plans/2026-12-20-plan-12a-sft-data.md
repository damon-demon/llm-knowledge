# Plan 12a：SFT 与 PEFT（一）指令微调、对话模板、SFT 数据的挑选和合成 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 第二阶段第 7 批 `sft-peft`（「SFT 与 PEFT」）三份计划（12a、12b、12c，D186）的第一份。12a 写 order 1–4 的四页，指令微调在学什么、一条对话怎样变成训练样本、SFT 数据怎样挑、怎样合成，共 22 题（前沿文件 `.superpowers/sdd/phase2-batch7-sft-peft-frontier.md` 的 A1–A4 和 D 节表格的第 1–4 行）。第一页建出 `src/content/topics/sft-peft/` 和 `solutions/sft-peft/`，首页「SFT 与 PEFT」的卡片从「待补充」变成链接。已有页面只加指向和 `related`。

本计划登记两个新的缩写 `BOS`、`EOS`（Task 3，`topic` 是 chat-template），把缩写表里 `SFT` 的 `desc` 从「人工写好的」改成「人写或模型生成的」、加上 `topic: 'instruction-tuning'`（Task 1）。做完以后 sft-peft 模块有 4 个知识点、22 道题，首页「SFT 与 PEFT」的卡片是「4 个知识点 · 22 题」，「手撕代码」是「91 个知识点 · 81 题」。约定见 `.superpowers/sdd/batch1-conventions.md`；本计划的决定追加在那里的「12a 决定」一节（规划时已经先写好了一版，执行时按实际情况更新）。本计划写成后放在 `docs/superpowers/plans/2026-12-20-plan-12a-sft-data.md`。

| 知识点 | order | 图 | 手撕 | 题数 |
|---|---|---|---|---|
| `instruction-tuning`（指令微调：SFT 在学什么） | 1 | Compare（只有维度表，没有面板）：预训练、多任务指令微调、对话式 SFT 在数据和规模、输入的格式、算损失的 token、学到什么、评测五个维度上的对比，算损失的 token 是突出的一列 | 没有 | 5 |
| `chat-template`（对话模板、loss mask 与 packing） | 2 | Stepper（`ChatTemplateStepper`，`client:visible`，示意）：一段两轮的对话上五步，消息列表；套上示意的模板（23 个 token）；token 和角色；标签（6 个有标签、17 个是 -100）；打包（4 条长 5、3、6、2 的样本各补到 8 是 32 格里 16 格 padding，打包是 2 行；第 1 行的块对角掩码 21 格、普通的因果掩码多放 15 格；位置编号 0 1 2 3 4 0 1 2） | 必做，CPU PyTorch：`chat_template.py`（`render`、`build_labels`、`pack`、`block_causal_mask`、`token_nll`、`sft_loss`、`accumulate`） | 6 |
| `sft-data-selection`（SFT 数据：质量、数量与怎样挑） | 3 | Compare（只有维度表，没有面板）：随机、强模型打分、`IFD`、`LESS`、多样性采样在需要什么、挑一次的成本、偏向、论文报告的比例、已知的失败情形五个维度上的对比 | 可选（D186 E 节），NumPy：`sft_data_selection.py`（`bigram_counts`、`answer_nll`、`ifd`、`select_by_ifd`、`kcenter_greedy`）；有「手撕」一节，没有手撕题（Design decision 5） | 5 |
| `sft-data-synthesis`（SFT 数据合成：Self-Instruct、Evol-Instruct、Magpie 与拒绝采样） | 4 | Explorable（`RejectionExplorer`，`client:visible`，示意）：20 道编的通过率从 0.9 降到 0.02（易、中、难 5、7、8 道），滑块是「采样数 k」（每道题采几个，1 到 64，初值 8）、「最多留几条」（每道题，1、2、4、8、不限）和开关「补采 2k 个」（一条都没留下的题再采 $2k$ 个）；20 根柱是留下样本的概率 $1-(1-p)^k$，补采多留下的一截画成虚线，两根堆叠柱是三档在题目里和在保留的样本里的占比；读数的初值 12.9 道、其中难题 2.3 道、42.9 条、难题占 6.3%、采 160 次 | 必做，纯 Python：`sft_data_synthesis.py`（`keep_prob`、`capped_mean`、`prompt_stats`、`totals`、`rouge_l`、`grow_pool`），也是图的孪生 | 6 |

**Architecture:**
- **Task 1、3、4、6 是四个知识点，Task 2、5 是两张图，各排在用它的知识点之前。**
  - instruction-tuning 和 sft-data-selection 的图是只有维度表的 Compare（前沿文件 A1、A3 写的是「纯文字的维度表」），不需要 `src/lib/`；Task 1 在 `viz.css` 末尾加一条规则，没有面板、也没有图例时不画维度表上面的点阵框。
  - Stepper 和 Explorable 的数据和公式放在 `src/lib/`（`chat-template.ts`、`rejection-sampling.ts`），是纯函数，用 Vitest 测；组件用 `renderToStaticMarkup` 测。画图部分是命名导出的 `ChatTemplateFigure({ step })`、`RejectionPlot({ k, cap, resample })`，单元测试直接渲染它们，不经过按钮和滑块。
  - 每张图在 `solutions/sft-peft/` 里有一个 Python 孪生（Task 3、6 的解法），读数逐个对上，守卫也对等（TypeScript 拒绝的坏值，Python 一样拒绝）。
- **图里的数都是确定的。** 对话模板的图是计数，拒绝采样的图是二项分布上的闭式期望（按循环乘出来，不采样）。没有随机数。
- **页数：** 110 → 112（Task 1，知识点一页加模块页 `/sft-peft/`）→ 113（Task 3）→ 114（Task 4）→ 115（Task 6）。模块页、首页、`samples.spec.ts`、`smoke.spec.ts` 都按 `src/content` 自动算。
- **已有页面只加指向、改 `related`：** 一共 52 处「原文 / 改成」。其中 35 条原文在本计划开始以前就在分支上，逐条列在末尾「依赖已有页面的原文」，其中 10 条在 11c 的页面上（和 11b 的 synthetic-data 上）、执行前要复核；其余的锚在本计划前面的任务写的行上（README 的组件、联动 key 和解法清单接在已有的条目前面，`related` 和 spec 的断言在后面的任务里再改）。`src/styles/viz.css` 有 3 处「末尾追加」（Task 1、2、5），都不用原文以外的定位。
- **`related` 在用到的那个任务里补齐。** 构建检查 `related` 必须双向、指向的知识点必须存在，所以每个任务把两边一起改：instruction-tuning 的 `related` 在 Task 1 是 `[mid-training-annealing]`，Task 3、4、6 各加一页。

**Tech Stack:**
- Astro 7.5（static）+ MDX、React 19（`@astrojs/react`）
- Vitest 4（`react-dom/server` 的 `renderToStaticMarkup`）、Playwright
- Python 3.12+ / pytest 9、NumPy、CPU 上的 PyTorch（都是已有的依赖）。`chat_template.py` 用 PyTorch，`sft_data_selection.py` 用 NumPy，`sft_data_synthesis.py` 只用标准库（`math`、`itertools`）。规划时本机的 Python 是 3.14.6（numpy 2.4.6、pytest 9.0.3、torch 2.12.0），CI 版本的 venv `/private/tmp/p8d-t215` 是 Python 3.14.6、numpy 2.5.5、pytest 9.2.0、torch 2.15.0，两边的结果一样。测试不依赖哪个版本的库才有的行为、不依赖时钟和 libm 的最后一位：精确值的比较写 `rtol=0`（`math.isclose` 写 `rel_tol=0`）和明确的绝对误差，理由写在注释里；读数在比较前格式化成固定的位数；没有用 SciPy。
- 不新增依赖

**相关文档：**
- Spec：`docs/superpowers/specs/2026-12-14-llm-interview-review-site-design.md`。主要看 §3 里 sft-peft 那一行、§5.2 头部字段、§5.3 手撕代码、§7.2 交互组件（Compare、Stepper、Explorable）、§7.4 联动、§9 准确性、§10 质量检查。
- 前沿检索：`.superpowers/sdd/phase2-batch7-sft-peft-frontier.md`。相关的条目：A1 instruction-tuning、A2 chat-template、A3 sft-data-selection、A4 sft-data-synthesis，以及它们引用的 B、C 条目（2026 年 6 月以后的只进追问）；D 节表格的第 1–4 行和表格之后的说明；E 节（控制方按每条「建议」执行，D186）。`.superpowers/sdd/progress.md` 的 D186。
- 第 1 批约定和 5a–11c 的决定：`.superpowers/sdd/batch1-conventions.md`，尤其是「11b 审核后确认的事实（11c 起照用）」「11c 决定」和「11c 审核后确认的事实（12a 起照用）」（本计划的设计决定 10 逐条落实了）。
- 上一份计划：`docs/superpowers/plans/2026-12-20-plan-11c-objectives-stages.md`，格式、检查顺序和 Stepper、Explorable 的写法都和本计划一样；只有维度表的 Compare 的写法见本计划 Task 1，Stepper 的写法见 `src/components/viz/MtpStepper.tsx`，Explorable 的写法见 `src/components/viz/RlExposureExplorer.tsx`。
- 内容范例：`src/content/topics/pretraining/mtp-objective.mdx`（Stepper 加手撕）、`src/content/topics/rl-basics/policy-gradient.mdx`（策略梯度的记号）。

**前置条件和分支：** 11c 的八个任务和审核、终审的修改（到 D189）都已提交在 `plan-11c-objectives-stages` 上，合进了 `main`（`421b1e9`）；D190 的滑块轨道修正（`fix-slider-track`，`.viz-slider` 的轨道一栏至少 100px、601px 以上控件的格子至少 320px、新的 `tests/e2e/slider-track.spec.ts`）也快进合进了 `main`（`7d0af87`）。控制方从 `main`（`7d0af87` 或之后）建 `plan-12a-sft-data` 分支，把本计划作为一个只加这一个文件的文档提交放上去；执行也在这个分支上。规划时在 11c 的一份重放（`.superpowers/sdd/11c-logs/bundles/p11c-replay3.bundle`，tip `f2cd403`，加一个把 11c 四页的 `updated` 写成 2026-12-19 的提交 `36ee4c5`，和真仓库一样）的拷贝上演练了 Task 1 到 Task 6，又在 `main` 的 `7d0af87` 的 `git archive` 上照本计划的文字重放了一遍（见末尾的「Self-review」）。

```bash
git switch plan-12a-sft-data
test -f docs/superpowers/plans/2026-12-20-plan-12a-sft-data.md && test -f src/content/topics/pretraining/mid-training-annealing.mdx && test -f src/content/topics/pretraining/synthetic-data.mdx && test -f src/content/topics/rl-gym/rl-env-interface.mdx && test -f src/content/topics/alignment-rl/loss-aggregation.mdx && test -f src/components/viz/MtpStepper.tsx && test -f tests/e2e/slider-track.spec.ts && test ! -e src/content/topics/sft-peft && test ! -e solutions/sft-peft && test ! -e src/lib/chat-template.ts && echo 'ready for plan 12a'
```

Expected：打印 `ready for plan 12a`。没有打印就停下，找控制方确认分支。然后按末尾「依赖已有页面的原文」一节的检查命令逐条确认；有对不上的，按那一节的说明处理。

## Design decisions

1. **对比题：四页各一道（E12），题干都以「对照本页「图示」一节，」开头，答案里各有一条「在图上看」。** `ift-compare`（三种训练）和 `sftsel-compare`（五种挑法）比的是维度表的列。chat-template 和 sft-data-synthesis 的图是 Stepper 和 Explorable，没有维度表：`chattpl-compare` 比五步各决定了什么、做错了会怎样，`sftsynth-compare` 比 Self-Instruct、Evol-Instruct、Magpie、拒绝采样和 STaR 在谁出题、谁写回答、怎样过滤上的不同，「在图上看」一条写明只有按对错过滤的两种会出现图里偏向容易的题（不设上限时难题只占保留样本的 6.3%，题目里占 40%）。**这两道是文字的对比题，要用户在批次审核时确认**；不同意的改成概念题（id、题数不变，题库的对比和概念各差 1）。
2. **任务顺序、order、前缀和标题。** instruction-tuning（Task 1）→ `ChatTemplateStepper`（2）→ chat-template（3）→ sft-data-selection（4）→ `RejectionExplorer`（5）→ sft-data-synthesis（6）。order 照前沿文件 D 表：1、2、3、4。题目 id 前缀 `ift-`、`chattpl-`、`sftsel-`、`sftsynth-`。CSS 前缀 `ctx__`（对话模板）、`rsx__`（拒绝采样）；只有维度表的 Compare 不用新前缀。
3. **记号（前沿文件 E10）：** 策略写 $\pi_\theta$，SFT 开始时的底座 $\pi_0$，老师 $\pi_T$（12a 用不到），损失 $\mathcal L$，指令 $x$、回答 $y$；只在回答上算损失写成「只在回答上算损失」（response-only loss），对话模板写成「对话模板」（chat template）。每页一个符号只有一个意思。正文（「直觉」到「手撕」）和 keyPoints 用到的每个符号都在「推导」开头的「记号」一段里定义，包括只在「推导」后面某一段出现的（chat-template 的 $N$、$M_i$、$S_i$、$K$、$S^{(k)}$，sft-data-selection 的 `LESS` 和 k-center 的符号，sft-data-synthesis 的 $X_i$ 和 `ROUGE-L` 的 $a$、$b$、$L$）；只在某道题的答案里出现的符号在那道题里第一次出现时定义。sft-data-selection 的 `IFD` 对 token 求和用 $t$，`LESS` 的 $i$ 是预热的第几个 epoch，k-center 的点用 $u$、$v$，一个下标在一页里只有一个意思。sft-data-synthesis 的通过率写 $p$，引用 policy-gradient 的 $1/J$ 时写成 $1/p$ 并说明那一页记作 $J$。第一次出现写「SFT（Supervised Fine-Tuning，监督微调）」；「拒绝采样微调」写中文，不写 `RFT`。
4. **缩写表（D186 (5)）：** Task 1 改 `SFT` 的 `desc` 和 `topic`；Task 3 登记 `BOS`、`EOS`（`topic` 是 chat-template）。不写 `RFT`、`KD`、`ICL`、`IFT`、`LR`、`OOD`、`API`（写「接口」）、`NLP`（写「自然语言处理」）、`EOT`（写「回合结束 token」）、`TRL`、`BERT`、`IPU`、`IFD`、`LESS` 以外的全大写词（`TRL`、`BERT`、`IPU`、`FLAN`、`LIMA`、`DFT`、`URIAL`、`LESS`、`IFD` 这类方法、库、模型的名字在正文和答案里放反引号）；标题、`summary`、`stats` 里不写没有登记的全大写词。
5. **可选的手撕（sft-data-selection）：** **写了解法、不出手撕题，要用户在批次审核时确认。** `sft_data_selection.py`（NumPy，8 个 pytest）用二元语法把 `IFD`（2308.12032 式 5）落到能手算的数上，验算计算题的 0.4、0.9、1.1，再写一个贪心的 k-center；页面的「手撕」一节显示它，但 5 道题里没有手撕题（前沿文件 D 表这一页是 5 题、手撕可选）。`src/lib/site-model.ts` 的 `hasCoding` 按「手撕」一节算，所以 Task 4 以后知识点卡片上写「含手撕」，首页「手撕代码」多 1 个知识点、题数不变（11c 的 mid-training-annealing、mid-training-for-rl 是先例）。不同意时删掉解法、测试、「手撕」一节和 README 的那一条，首页「手撕代码」少 1 个知识点（Task 6 后是「90 个知识点 · 81 题」），这一页的卡片不再写「含手撕」，其余不变。
6. **「示意」。** 两张图的图注都有「示意」：对话模板是本页编的，不是哪个模型的，内容按空格切成 token；拒绝采样的 20 道题的通过率是编的。图里的数在 `src/lib/` 里精确算出。
7. **2026 年 6 月以后的论文（D36、E11 的严格读法，D186 (8)）：** 7 篇，只在「**追问」开头的段落里，第一次出现写「2026 年的 xxxx（N 位作者，只看了摘要）：摘要说，…」，同一段里接着的写「同年的 xxxx（N 位作者，只看了摘要）：摘要说，…」，每一句都以「摘要说」开头。正文、图注和图里的字不出现它们的 id。
8. **写作口径（前沿文件 E 节和 11a–11c 的教训）：**
   - SFT 的结论写明模型、大小、数据条数、和什么比、在哪个基准上（`FLAN` 的 137B 和零样本的 175B GPT-3、`LIMA` 的 65B 和 1,000 条、2501.17161 的 `Llama-3.2-Vision-11B` 和它的两个任务）。
   - 表面对齐假说写成 `LIMA` 作者提出的假说，不写成定论；它的反例和限定（模仿闭源模型学不到事实性、`URIAL` 在 `Llama-2-7b` 上低于 SFT 和 RLHF 的版本）一起写。
   - 挑选数据的比例写明从哪个池子挑、挑给哪个目标、用哪个模型（`IFD` 的 10%、`LESS` 的 5%、deita 的 6K 条）。
   - 2501.17161 写明它的设定（两个任务、一个 11B 的视觉语言模型）和反面的证据（2611.14912 的数据一侧的说法只在追问里）。
   - -100 写成 PyTorch 的 `cross_entropy` 的默认值，不是损失本身的规定；打包写明用哪种掩码、哪种位置编号。
   - `TRL`、transformers、PyTorch、FlashAttention、Meta 和 Qwen 的文档写明版本或日期；DeepSeek 接口文档的规则随时间变过，写日期。
   - 引用本页的题写「本页「面试追问」一节里讲…的那道题」，不写题目 id。
   - 具体的 checkpoint、模型和基准放反引号（`LLaMa 65B`、`Llama-2-7B`、`ChatGPT`、`GPT-4`、`PaLM-2`、`AlpacaEval`、`Arena-Hard`、`RedPajama-V2`），登记过的缩写不放（MMLU、GSM8K、MATH 这样写），只指一个模型家族或一篇报告的名字不放（Llama 3、Qwen3、Qwen2.5、Tulu 3、InstructGPT）；GPT-3 照全站多数页面不放。同一个名字在四页上写法一致（规划时用 `.superpowers/sdd/12a-logs/work/bticks.py` 和 `plainnames.py` 对过；全站更早的页面里 GSM8K、MMLU、HumanEval 有的放有的不放，本计划不改它们）。`title`、`summary`、`stats` 里不放反引号。
9. **11a–11c 审核后确认的事实（照用）：** 命中路径写 `.viz-svg .xx__hit, .viz-svg [data-hl-on] .xx__hit { … }`，点亮时要赢的规则加 `.viz-svg` 前缀，E2E 在点亮状态下查计算出的样式；颜色测试在暗色和亮色下各打开一次页面；每个参数都有测试证明它被用到了，严格不等号两边各钉一个点；页面上写出的数在两个孪生的测试里都钉到页面的位数；E2E 查正文的指针用 `.prose`，查答案里的指针用那道题；⚠️、💡 的注释紧贴在它解释的那一行上面，守卫放在 `@step` 那一行下面、⚠️ / 💡 注释上面；孪生的守卫对等；页面显示的代码用到没显示的辅助函数或常量时，「手撕」那一段写一句它是什么、在哪个文件里；keyPoint 里只讲一篇论文的结论写 arXiv 编号；lib 的开头注释写的是孪生里真有的函数名；数字相同时的先后顺序写明并测试。
10. **11c 审核后确认的事实（12a 起照用，batch1-conventions.md 末尾那一节），本计划这样落实：**
   - 滑块的名字写短：RejectionExplorer 的名字是「采样数 k」「最多留几条」「补采 2k 个」，「每道题」和补采的规则写进图注。D190 以后（main 7d0af87）`.viz-slider` 的轨道一栏至少 100px、名字放不下时换行，601px 以上控件的格子至少 320px，所以本图不另写滑块的版式；`tests/e2e/slider-track.spec.ts` 逐页量滑块，也会量到本页的三个。Task 6 的 spec 第一个测试查三个滑块的 `boundingBox().width > 100`，并查名字只占一行。规划时在 main 7d0af87 上从 390 到 1600 像素宽量过（Task 5 Step 6 后面的数，Task 6 Step 12 再量一次）。chat-template 的 Stepper 没有滑块。
   - 点亮的颜色和元素本来的颜色一样时加细的正文色边：`--link-hl` 和 `--warn` 是同一个颜色，chat-template 第 5 步跨样本的格子是警示色虚线，所以点亮的块对角格子改成 0.6px 的 `--text` 边（Task 2 的样式，Task 3 的 E2E 在两种配色下查点亮以后的样式）。RejectionExplorer 的填充是主色、补采一截的描边是 `--text-2`，没有和 `--link-hl` 一样的颜色，点亮照全站的规则。
   - 守卫两边都钉：两个孪生里拒绝的一侧（下界、上界、NaN、非整数）和接受的一侧（`k = 0`、`n = 1`、`max_len = 1`、一个 token 的样本和回答、k-center 的 `k = 1` 和 `first` 的两端）都有断言，变异清单里各有一条「不查下界」或「收得太紧」。
   - 公式的每个参数在测试里都变一次：chat-template 的 `maxLen` 换成 10 和 6 各算一次。
   - 「图里看得到什么」的句子按像素核对：sft-data-synthesis 写「从左到右不升、最右两根最矮（初值 $k = 8$ 时约 15%）」「容易的 5 道题这一截薄得几乎看不出来」，单元测试在 70 个设定下查柱不升，E2E 查初值和 $k = 64$ 时最后一根柱的高度。
   - `aria-label` 带上可见读数的限定：画板的标签写「留下样本的题（期望）」。
   - 「正比」写出范围：sft-data-synthesis 的「不设上限时期望条数 $kp$ 也和 $p$ 成正比」，keyPoint 写「期望答对 $kp$ 个。不设上限时答对的都留下，…」。
   - 新页面的 `updated` 写实施当天（见 Global Constraints 的「日期」）；读者看到的文字里不写题目 id；解法里没有自测打印。
11. **每页加了什么（和已有页面的分工）：** rlhf-rlaif 讲 SFT 作为 RLHF 的第一步，policy-gradient 讲只在对的回答上做 SFT 和策略梯度的关系，on-off-policy 讲 offline 和行为克隆，mid-training-annealing 讲指令数据混进预训练的最后阶段，instruction-tuning 讲 SFT 的目标、数据的几种来源和表面对齐假说；rl-env-interface 和 tool-use-rl 讲 RL 里观测的掩码，loss-aggregation 讲 RL 的 loss 聚合，hybrid-thinking 讲思考开关，chat-template 讲 SFT 的样本怎样渲染、打标签、打包和平均；thinking-budget 讲 s1 的预算强制，sft-data-selection 讲 SFT 数据怎样挑；synthetic-data 讲预训练的合成数据，sft-data-synthesis 讲 SFT 的指令和回答怎样生成、拒绝采样留下什么。

### 联动 key

| 页面 | key | 图里 | 代码里 |
|---|---|---|---|
| chat-template | `header`、`eot`、`label`、`pad`、`mask`、`pos` | 角色头和 `<eot>` 的格子和读数；有标签的小框和读数；padding 的格子和读数；第 1 行的掩码和读数；位置编号和读数 | `render` 加角色头和加 `<eot>` 的两行、`build_labels` 的 return、`block_causal_mask` 的 return、`pack` 里接上位置编号的一行（`pad` 只在图里） |
| sft-data-synthesis | `keep`、`cap`、`resample`、`budget`、`hard` | 20 根柱和第一行读数；第二行读数；补采多留下的一截和图例（打开补采时）；第四行读数；两根堆叠柱的难题一段和第三行读数 | `keep_prob` 的 return、`capped_mean` 里累加尾概率的一行、`prompt_stats` 里算保留条数的一行和算采样数的一行、`totals` 里难题占比的一行 |

每页的 key 不重复；两页之间可以重复（联动只在一页之内）。

### 核对过的数字

规划时按 2026-12-19 能取到的版本读了原文的相关小节（核对笔记在 `.superpowers/sdd/12a-logs/facts-ift.md`、`facts-chattpl.md`、`facts-sel.md`、`facts-synth.md`），页面里的数都写了出处（节、式、表、图、版本）。图里的数、「推导」里代入的数和计算题的数由本计划的代码算出，测试逐个核对；「12a 决定」列出最需要再核对的事实。

### 维度表和公式的余量

1280 下量维度表的余量（表的自然宽度比内容栏 760px 窄多少）和 display 公式的最小余量，390 下量 display 的最小余量（展开全部答案）；代码块 1280 下都不横向滚动，390 下在自己的框里滚。亮色和暗色量出来一样（`.superpowers/sdd/tools/measure.mjs`、`pre-scroll.mjs` 和 `.superpowers/sdd/12a-logs/slack390.mjs`）。

| 页面 | 维度表（1280） | display 最小余量（1280 / 390） | 代码块在 390 下多出的宽度 |
|---|---|---|---|
| instruction-tuning | 自然宽度 705px，余 55px | 427px / 17px | 没有代码块 |
| chat-template | 没有表 | 593px / 183px | AnnotatedCode 323px、答案里的代码块 324px |
| sft-data-selection | 自然宽度 644px，余 116px | 454px / 44px | AnnotatedCode 330px |
| sft-data-synthesis | 没有表 | 515px / 105px | AnnotatedCode 244px、答案里的代码块 341px |

两张维度表的余量都不小于 30px。改到的已有页面 1280 下都是 `cut=0`、`pageOverflow=0`，390 下都是 `scrollingDisplays=0`；有表的几页的余量本计划没有改变（on-off-policy 49px、env-scaling 100px）。规划时 sft-data-selection 的 `LESS` 式子第一版在 390 下只余 7px，chat-template 的代码块第一版在 1280 下多出 52px，都改过了（见 Task 3、Task 4）。

## Global Constraints

- **端口：** 绝不使用、也不探测 4321 端口（本机另有一个无关的服务）。
  - E2E 只用这一种方式运行：`env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test`。只跑某个文件时在后面加路径，例如 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/chat-template.spec.ts`。4397 是规划时演练用的端口，本计划的命令都写 4397；控制方指定别的端口时，全文的 4397 一起换。
  - E2E 测的是 `dist/`，改了代码或内容要先 `npm run build`。
  - Playwright 的 `webServer` 会复用已经在这个端口上的服务：跑 E2E 前先停掉自己开的 preview，否则测到的是旧的 `dist`。端口上已经有别人的服务时换一个空端口，不要动别人的进程。
  - 跑完用 `lsof -nP -iTCP:4397 -sTCP:LISTEN` 确认没有输出。停服务只停自己开的，按自己记下的、或 `lsof` 查到的自己那个进程的 PID 停（`astro preview` 会自己转到后台，PID 在它打印的那一行里）。别的代理可能同时在 4393–4396、4398、4399 上跑服务，那些进程一律不碰。跑完也查一下有没有自己留下的无头 Chromium。
  - 只监听本机：预览用 `npx astro preview --port 4397 --host 127.0.0.1`，不绑定 `0.0.0.0`。
- **shell：** 命令都写 `command grep`、`command find`。macOS 的 `sed -i` 要写成 `sed -i ''`。不带引号的 heredoc 里不要写反引号。zsh 里变量后面紧跟冒号时写成 `"${rev}:path"`。不要用 `git stash`。
- **每个任务的检查顺序：** `npm run typecheck` → `npx vitest run` → `npm run test:py`（和 CI 版本的 Python，见下） → `npm run build` → E2E 全量 → 题数和措辞的 `command grep`、`papers` 的核对、全角冒号的检查。每一步的预期输出写在任务里。只加单元测试的任务也跑 E2E 全量：它的数字应该不变。本地 E2E 全量大约 5 到 8 分钟。机器负载很高时，偶尔有和本计划无关的测试在 `page.goto`、点击或水合上超时（规划时见过 code-env-hacking 的电脑项目超时 90 秒）；单独重跑那个 spec 能过的，不算失败。
- **日期：** 新页面的 `updated` 写实施当天的日期（控制方给出，或者 `date +%F`）。下面四个新页面的文件里写的 `updated: 2026-12-20` 只是占位，建页面时就换成实施当天；构建拒绝晚于本地当天的日期（D183），不要用 `TZ` 之类的办法绕过。规划时在 2026-12-19 演练，为了让占位的日期能构建，演练的构建和检查都在 `TZ=Pacific/Kiritimati` 下跑；执行时不要这样做。被改的已有页面的 `updated`、`reviewed` 都不动。
- **依赖：** 不新增任何 npm 或 Python 依赖。
- **日志和备份：** 写进 `.superpowers/sdd/12a-logs/`（`.superpowers/` 已经 gitignore；开始前 `mkdir -p .superpowers/sdd/12a-logs/bak`），不要只放在 `/tmp`。这个目录里已经有规划时演练的日志和快照（`rec/`、`tmpl/`、`work/`、`bak/`、`bundles/`、`shots/`、`dl-*/`、`*.out`、`*.log`、几个脚本和四份核对笔记 `facts-*.md`），不用管；备份文件的名字是文件名加 `.bak`。
- **测量工具就地运行：** `.superpowers/sdd/tools/measure.mjs`、`pre-scroll.mjs` 和 `.superpowers/sdd/12a-logs/slack390.mjs`、`svgfit.mjs` 在仓库根目录直接 `node …` 运行，不要拷进仓库根目录。`measure.mjs` 加 `SHOTS=0` 不存截图。量的时候开一个 preview：`npx astro preview --port 4399 --host 127.0.0.1`（量完按 PID 停掉；4399 被别人占着时换一个空端口，`ORIGIN` 和 `slack390.mjs`、`svgfit.mjs` 里的端口一起换）。
- **Python：** 用 `npm run test:py`，有 `.venv/` 就用里面的 Python。不要往全局 Python 里 `pip install`。只跑一个文件时在后面加路径：`npm run test:py -- solutions/sft-peft/test_chat_template.py`。`pytest.ini` 的 `addopts` 已经有 `-q`，命令里不要再加 `-q`，变异检查时用 `-q -o addopts=` 换掉它。`pytest.ini` 不用改（`solutions/sft-peft` 的测试只从同一个目录导入）。
  - CI 版本的 venv：规划时用的是 `/private/tmp/p8d-t215`，它是指向 `.superpowers/sdd/ci-venv` 的符号链接；不在时用 `ln -sfn "$PWD/.superpowers/sdd/ci-venv" /private/tmp/p8d-t215` 重建，不要改这个 venv。每个任务的完整检查也用它跑一遍 `python -m pytest`；没有就跳过，在报告里说。
  - 做「确认测试抓得住典型的错误」那几步时，先执行 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`，并在命令前加 `PYTHONDONTWRITEBYTECODE=1`。
  - 这几步改的文件都还没提交：恢复要靠备份，**不要用 git 的检出或还原命令恢复文件**，那会把同一任务里其他还没提交的修改也一起冲掉。改之前 `cp <文件> .superpowers/sdd/12a-logs/bak/<文件名>.bak`，看完 `cp` 回来，再用 `cmp` 确认和备份一样。
  - 变异检查和完整检查不要同时跑（AnnotatedCode 在构建时读解法文件）。提交前再清一次 `__pycache__`。
- **import 路径：** `src/lib/**` 和 `src/components/viz/**` 用相对路径（Vitest 没有 `@/` 别名）；MDX 和 `.astro` 用 `@/`；解法和测试按模块名 import（`from chat_template import …`）。
- **内容规则：**
  - 界面和正文用中文，技术术语保留英文。只用公开资料，网站对整个互联网公开。使用包容性用语。
  - 新页面的头部：`reviewed: false`，`updated` 写实施当天（见上面的「日期」）。不用 YAML 锚点和 `<<:` 合并键。被改的已有页面不改 `updated`，也不改 `reviewed`。`reviewed: true` 的页面一页都不改（本计划改的 mid-training-annealing、on-off-policy、policy-gradient、rlhf-rlaif、rl-env-interface、loss-aggregation、tool-use-rl、hybrid-thinking、thinking-budget、synthetic-data、data-curation、difficulty-curriculum、data-constrained-scaling、r1-style-rl、env-scaling 都是 `reviewed: false`）。
  - YAML 的普通标量里不能有「空格 + 冒号 + 空格」，也不能以反引号开头（这样的行整行加单引号）。keyPoints 最多 5 条，单引号里的 `'` 写成 `''`。
  - `related` 只能指向已经存在的知识点，而且必须双向，最多 8 个。构建检查，`samples.spec.ts` 也查。每个任务结束时都要双向成立。已有页面的 `related` 少于 5 个的，加一句指针和双向的 `related`；有 5 到 6 个的只加一句。
  - 正文的二级标题只有 `## 直觉`、`## 图示`、`## 推导`、`## 手撕`，按这个顺序。
  - 题目 `id` 用 kebab-case、全站唯一，前缀见 Design decision 2。题目 `type` ∈ 概念 / 对比 / 计算 / 开放 / 手撕。答案是 Markdown + KaTeX。正文和答案都**不用表格**，用列表（Compare 的维度表是组件，不算）。
  - 「对比」题题干以「对照本页「图示」一节，」开头；答案里有一条「**在图上看。**」对着图说。
  - 论文的 `year` 用 arXiv 编号的年份，没有 arXiv 号的用 `url` 和发表的年份（文档用读到的那一版的年份）。`papers` 按年份排，同一年里 arXiv 条目按 id 排在前面。页面里按 id 引用的论文都进 `papers`，没引用的不进。
  - **2026 年 6 月以后的论文：** 见 Design decision 7。本计划里的内容已经按这个要求写好，照抄即可，不要自行增补数字。
  - keyPoint 写单篇论文的结论时带上 arXiv 号。
  - 全大写缩写（至少两个大写字母）必须已经登记在 `src/data/glossary.ts`，否则构建失败。代码、公式、反引号、链接地址、MDX 组件的属性、论文标题里的不算；头部的 `title`、`summary`、`keyPoints`、`stats` 的 `label` 和题目都要算。标题、`summary`、`stats` 是纯文字，不放反引号，所以那里不写没有登记的全大写词。Compare 的单元格在组件属性里，构建不查，也照这条写。
  - **写作口径：** 见 Design decision 8。第一次出现的术语写全称；名字放反引号。
  - 措辞（4a 终审）：完整检查里的 `command grep` 查的那几种说法都不要写（同一行里先有「少」后有「倍」也会命中，「多少」也算；「至少」也算）；倍数写「是它的 x 倍」；引用别的页面写「「〈页面标题〉」那一页」，引用本页写「本页「〈节名〉」一节」；不写题目 id；不写「下一题」；正文里的数学符号放进 `$…$`，代码标识符放进反引号；一句话里最多一个全角冒号（页面标题里的冒号也算：一句只引一个带冒号的标题，引用它的那一句里不能再有别的全角冒号；`python3 .superpowers/sdd/10c-logs/colons.py <文件>` 检查）；不写给写作者看的话（规划、作者、计划这类词）；颜色的说法两种主题都成立（写主色、警示色、灰色、绿色，不写深浅）。
  - 指向还没有的页面和模块（12b、12c 的 `lora`、`qlora`、`peft-variants`、`model-merging`、`catastrophic-forgetting`、`post-training-distillation`，以及 `evaluation`、`tokenization`、`optimization`、`agent-rag`）只写纯文字，不加链接。
  - 公式宽度：1280 宽下不能有被截断的公式；不要用 `\qquad` 把两个式子连成一行，放不下的拆成两个 `$$` 或用 `aligned`；新页面在 390 上不能有滚动的公式，答案里的显示公式要短。
  - 代码块宽度：答案里的代码块和 AnnotatedCode 在 1280 上不能横向滚动（`pre-scroll.mjs` 报 0），注释写短、不要对齐注释，长的一行拆成两行。
  - MDX 里组件属性不能出现 `>`。正文里 `$…$` 以外不要写 `{`、`}`。`Callout` 的 `type` 只有 `warn`、`ask`、`ok`。
- **代码：**
  - 手撕代码用 `# @step:n 说明`（单独一行，说明里不写全角冒号，它显示成「第 n 步：说明」）、`# @hl:key`、`# @region:main` / `# @endregion` 标记；⚠️ 和 💡 的注释各占一行，放在它解释的那一行代码正上方（AnnotatedCode 把它挂到下一行代码上），守卫放在注释上面。
  - 一个页面里的 `data-hl` key 不重复（见「联动 key」）。
  - PyTorch 只在 CPU 上跑；随机初始化的测试固定 `torch.manual_seed`，精确值用 float64 比较。
- **图：**
  - 颜色只用 `src/styles/tokens.css` 的变量。文字只用 `--text`、`--text-2`、`--accent`、`--warn-text`。条形、圆点上不写字。`tests/unit/contrast.test.ts` 不用改。
  - CSS 只追加到 `src/styles/viz.css` 末尾，不改已有规则。类名前缀见 Design decision 2。
  - 命中路径写成 `.viz-svg .xx__hit, .viz-svg [data-hl-on] .xx__hit { … }`（D166）：全站的点亮规则 `.viz-svg [data-hl-on] :is(circle, rect, line, polygon, path)`（权重 0,2,1）会压过只写 `.xx__hit` 的规则。点亮时要赢的规则也加 `.viz-svg` 前缀。看起来能点、其实没有响应的元素（文字、没有 key 的格子、参照的条）设 `pointer-events: none`。
  - 带 `data-hl` 的 `g` 不要嵌套：没点亮的 key 的透明度是 0.25，嵌套时会乘起来。
  - SVG 里的文字宽度要实测：Explorable 和 Stepper 的 spec 用 `getBBox` 查文字不出画板。
  - React 组件里相邻的文字节点之间，`renderToStaticMarkup` 会插入 `<!-- -->`：一段文字里有变量时用一个模板字符串写成一个文字节点（单元测试查没有注释节点）。
  - E2E 只用 `toHaveText` / `toContainText` / 计数 / 属性 / 计算样式断言，不比较 HTML。手机上用 `tap`（`viz-helpers.ts` 的 `point()`）。Explorable 和 Stepper 用 `hydrate()` 等水合以后再操作。
  - 测试要能区分方案：每个任务的「确认测试抓得住典型的错误」一步写了换一种实现时应该失败的测试（前沿文件和 brief 点名的几种都在：对话模板的提示也算损失、`<eot>` 没有标签或角色头有标签、打包不重置位置或用普通的因果掩码、按 token 和按样本平均对调、丢掉系统提示；拒绝采样的 $1-(1-p)^k$ 写成 $p^k$ 或 $1-p^k$、忽略每题的上限、补采按错的预算、难题的占比按题算而不是按保留的样本算；挑选的 `IFD` 倒过来、k-center 挑最近的点、平局时下标大的在前；图里每一行、每个面板、每一步、每个读数的对调和滑块标签的改动）。
  - 每张图都要在 1280×800 和 390×844 下、亮色和暗色主题下各看一遍（Task 3、6 的「人工看一遍」）。
- **修改已有文件：** 每处修改都写成「原文 / 改成」两个代码块。原文在文件里恰好出现一次，可能只是一行里的一段；代码块末尾的换行只是排版，不算在原文里。用编辑工具做精确替换，不要凭印象重写整段。「末尾追加（前面空一行）」是在文件末尾先加一个空行，再加代码块的内容和一个换行。本计划开始以前就有的原文对不上时，按「依赖已有页面的原文」一节处理。
- **网址：** 线上地址是 `/llm-knowledge/<module>/<id>/`，本地 preview 的 base 是 `/`。E2E 里写相对路径（`sft-peft/chat-template/`）。
- **分支与提交：** 在 `plan-12a-sft-data` 分支上工作，每个任务一个提交，提交信息逐字使用任务里给的。`git add` 只加任务里列出的文件（不要 `git add -A`）。git 的用户名和 noreply 邮箱已经配好，不要改 git config。不要 push、不要合并，由控制方合并和部署。
- **评审快照：** 评审要拷一份树时，`node_modules` 用 `cp -cR` 克隆，不要软链，并删掉 `node_modules/.astro`；同时跑的两个评审用不同端口。

---

## File Structure

| 文件 | 职责 | 任务 |
|---|---|---|
| `src/content/topics/sft-peft/instruction-tuning.mdx`、`tests/e2e/instruction-tuning.spec.ts`（新；Task 3、4、6 改 `related`、一句和断言） | 知识点内容和 E2E | 1 |
| `src/data/glossary.ts`（改） | `SFT` 的 `desc` 和 `topic`（Task 1）、`BOS`、`EOS`（Task 3） | 1、3 |
| mid-training-annealing、on-off-policy、policy-gradient、rlhf-rlaif 的 MDX，以及 mid-training-annealing 的 spec（改） | 各一句指针，mid-training-annealing 的 `related` 加 instruction-tuning | 1 |
| `src/styles/viz.css`（末尾追加） | 只有维度表的 Compare 一条、`ctx__`、`rsx__` 各一节 | 1、2、5 |
| `src/lib/chat-template.ts`、`src/components/viz/ChatTemplateStepper.tsx`、`tests/unit/chat-template.test.tsx`（新） | 渲染、标签、打包、掩码和位置，chat-template 的 Stepper | 2 |
| `solutions/sft-peft/chat_template.py` + `test_chat_template.py`（新） | 渲染、标签、打包、块对角掩码、两种平均、梯度累积（CPU PyTorch） | 3 |
| `src/content/topics/sft-peft/chat-template.mdx`、`tests/e2e/chat-template.spec.ts`（新） | 知识点内容和 E2E | 3 |
| rl-env-interface、loss-aggregation、tool-use-rl、hybrid-thinking 的 MDX 和 spec（改） | 各一句指针，`related` 加 chat-template | 3 |
| `solutions/sft-peft/sft_data_selection.py` + `test_sft_data_selection.py`（新） | 二元语法的 `IFD`、按 `IFD` 挑、贪心的 k-center（NumPy，可选的解法） | 4 |
| `src/content/topics/sft-peft/sft-data-selection.mdx`、`tests/e2e/sft-data-selection.spec.ts`（新；Task 6 改 `related`、一句和断言） | 知识点内容和 E2E | 4 |
| thinking-budget、data-curation、difficulty-curriculum、data-constrained-scaling 的 MDX，data-curation、difficulty-curriculum 的 spec（改） | 各一句指针，前三页的 `related` 加 sft-data-selection | 4 |
| `src/lib/rejection-sampling.ts`、`src/components/viz/RejectionExplorer.tsx`、`tests/unit/rejection-sampling.test.tsx`（新） | 留下样本的概率、有上限时的期望、补采、难题的占比，sft-data-synthesis 的 Explorable | 5 |
| `solutions/sft-peft/sft_data_synthesis.py` + `test_sft_data_synthesis.py`（新） | 图的孪生、`ROUGE-L`、Self-Instruct 的去重（纯 Python） | 6 |
| `src/content/topics/sft-peft/sft-data-synthesis.mdx`、`tests/e2e/sft-data-synthesis.spec.ts`（新） | 知识点内容和 E2E | 6 |
| synthetic-data、policy-gradient、on-off-policy、r1-style-rl、env-scaling 的 MDX，synthetic-data 的 spec（改） | 各一句指针，synthetic-data 的 `related` 加 sft-data-synthesis、纯文字的占位换成标题 | 6 |
| `README.md`（改） | 只有维度表的 Compare、图组件、联动 key、现有的解法 | 1–6 |

## 预期的数字

**基线：** 规划时在 `main` 的 `7d0af87` 上跑了一遍完整检查：typecheck 退出码 0、Vitest 130 个文件 1176 个测试、pytest 1018（本机的 Python 和 CI 版本的 venv 一样）、110 页（109 个 `index.html` 加 404）、E2E `1538 passed`、`12 skipped`、题库 503 道（概念 155、对比 93、计算 83、开放 98、手撕 74），首页「SFT 与 PEFT」是「待补充」，「手撕代码」是「88 个知识点 · 79 题」，「预训练」是「11 个知识点 · 60 题」，「RL 基础」「RL Gym / 环境」都是「10 个知识点 · 53 题」。演练树（`36ee4c5`）上只有 E2E 不同（`1537 passed`、`11 skipped`，没有 D190 的 `slider-track.spec.ts`）。

> 分支在 12a 开始前如果又有提交改了测试的个数，下表每一格按同样的差值平移；**增量**（最后一列）不变。开始前先跑一次完整检查，记下实际的基线。

每个任务结束时：

| 任务结束后 | Vitest（文件 / 测试） | pytest | 页面 | E2E passed / skipped | 题库 | 增量从哪来 |
|---|---|---|---|---|---|---|
| 开始前 | 130 / 1176 | 1018 | 110 | 1538 / 12 | 503 | — |
| Task 1 | 130 / 1176 | 1018 | 112 | 1546 / 12 | 508 | `instruction-tuning.spec.ts` 3 个 × 2 个项目 + samples 2 个；知识点 1 页和模块页 1 页 |
| Task 2 | 131 / 1192 | 1018 | 112 | 1546 / 12 | 508 | `chat-template.test.tsx` 16 个 |
| Task 3 | 131 / 1192 | 1026 | 113 | 1560 / 12 | 514 | `test_chat_template.py` 8 个；`chat-template.spec.ts` 6 个 × 2 个项目 + samples 2 个；知识点 1 页 |
| Task 4 | 131 / 1192 | 1034 | 114 | 1568 / 12 | 519 | `test_sft_data_selection.py` 8 个；`sft-data-selection.spec.ts` 3 个 × 2 个项目 + samples 2 个；知识点 1 页 |
| Task 5 | 132 / 1204 | 1034 | 114 | 1568 / 12 | 519 | `rejection-sampling.test.tsx` 12 个 |
| Task 6 | 132 / 1204 | 1041 | 115 | 1582 / 12 | 525 | `test_sft_data_synthesis.py` 7 个；`sft-data-synthesis.spec.ts` 6 个 × 2 个项目 + samples 2 个；知识点 1 页 |

表里的数这样来：每个任务的增量是在演练树（11c 的重放加 `36ee4c5`）上逐个任务跑完整检查得到的；然后在 `main` 的 `7d0af87` 上照本计划的文字重放了六个任务，开始前和 Task 6 以后各跑一次完整检查（两种 Python 的 pytest 都跑了），和这张表一样。演练树上没有 D190 的 `slider-track.spec.ts`，E2E 每一行少 1 个 passed、1 个 skipped，增量一样。skipped 一直是 12（其中 1 个是 `slider-track.spec.ts` 在手机项目里跳过）：新的 spec 不写只在一个项目里跑的 `test.skip`。被改的已有 spec 只改断言，个数不变。

**站点级的数字：**
- 题库：Task 1 后 508 道（概念 158、对比 94、计算 83、开放 99、手撕 74）、Task 3 后 514 道（概念 161、对比 95、计算 84、开放 99、手撕 75）、Task 4 后 519 道（概念 162、对比 96、计算 85、开放 101、手撕 75）、Task 6 后 525 道（概念 163、对比 97、计算 86、开放 103、手撕 76）。12a 加了 22 道：instruction-tuning 5（概念 3，对比、开放各 1）、chat-template 6（概念 3，对比、计算、手撕各 1）、sft-data-selection 5（概念、对比、计算各 1，开放 2）、sft-data-synthesis 6（概念、对比、计算、手撕各 1，开放 2）。
- 首页卡片：「SFT 与 PEFT」从「待补充」到 Task 1 后「1 个知识点 · 5 题」、Task 3 后「2 · 11」、Task 4 后「3 · 16」、Task 6 后「4 个知识点 · 22 题」；「手撕代码」从「88 个知识点 · 79 题」到 Task 3 后「89 个知识点 · 80 题」、Task 4 后「90 个知识点 · 80 题」（sft-data-selection 有「手撕」一节、没有手撕题）、Task 6 后「91 个知识点 · 81 题」；其他模块不变。
- 模块页 `/sft-peft/`：Task 6 后 4 张卡片，按 order 排；instruction-tuning「5 道面试题」，chat-template「6 道面试题 · 含手撕」，sft-data-selection「5 道面试题 · 含手撕」（有「手撕」一节、没有手撕题），sft-data-synthesis「6 道面试题 · 含手撕」。
- E2E 里的这些数字由 `tests/e2e/content.ts` 在测试时读 `src/content` 算出，不用手改测试；每个页面任务的完整检查用 `command grep` 核对一次题数。

---

## Tasks

### Task 1: instruction-tuning 知识点（只有维度表的 Compare，没有解法），缩写表的 `SFT` 和四页指过来

**推荐模型：** standard（内容照抄；四页各一句、mid-training-annealing 的 `related` 和它的 spec、缩写表、README 各按原文替换）

**Files:**
- Create: `src/content/topics/sft-peft/instruction-tuning.mdx`、`tests/e2e/instruction-tuning.spec.ts`
- Modify: `src/data/glossary.ts`（`SFT`）、`src/content/topics/pretraining/mid-training-annealing.mdx`（一句、`related`）、`src/content/topics/rl-basics/on-off-policy.mdx`、`src/content/topics/rl-basics/policy-gradient.mdx`、`src/content/topics/alignment-rl/rlhf-rlaif.mdx`（各一句）、`tests/e2e/mid-training-annealing.spec.ts`（`related` 的断言）、`src/styles/viz.css`（末尾追加一条规则）、`README.md`（Compare 的说明）

**Interfaces:**
- Consumes：`Compare`（`corner`、`columns` 的 `key`、`rows`、`caption` 插槽）、`Callout`；rlhf-rlaif、policy-gradient、on-off-policy、r1-style-rl、mid-training-annealing 的页面标题（mid-training-annealing 是 11c 写的页面，policy-gradient、r1-style-rl 是 11c 改过的页面，执行前要复核，见「依赖已有页面的原文」）。
- Produces：
  - 页面 `sft-peft/instruction-tuning`：标题「指令微调：SFT 在学什么」，`order: 1`，5 道题 `ift-loss`（概念）、`ift-compare`（对比）、`ift-lima`（概念）、`ift-imitation`（概念）、`ift-sft-vs-rl`（开放）；`related: [mid-training-annealing]`（Task 3 加 chat-template，Task 4 加 sft-data-selection，Task 6 加 sft-data-synthesis）。
  - 「直觉」最后一段以「…SFT 的学习率和调度留给以后讲优化的模块。」结尾，Task 3、4、6 在它前面各加一句指向。
  - 模块 `sft-peft` 有了第一页：模块页 `/sft-peft/` 开始构建，首页的卡片 `a[data-module="sft-peft"]` 变成链接。
  - `viz.css` 的 `.cmp__board:not(:has(.cmp__panel, .cmp__legend)) { display: none; }`：没有 `ComparePanel`、也没有 `legend` 的 Compare 只剩维度表和图注（Task 4 也用）。

- [ ] **Step 1: 写失败的 E2E**

新建 `tests/e2e/instruction-tuning.spec.ts`：

```ts
import { expect, test } from '@playwright/test';
import { expectFiguresFit } from './viz-helpers';

const URL = 'sft-peft/instruction-tuning/';
const TITLE = '「指令微调：SFT 在学什么」那一页';
/** 维度表第 i 列（不算行名）的三格 */
const column = (page: import('@playwright/test').Page, i: number) =>
  page.locator('figure.cmp tbody tr').evaluateAll((rs, j) => rs.map((r) => r.querySelectorAll('td')[j]?.textContent?.trim()), i);

test('the table compares pretraining, multi-task instruction tuning and chat SFT on five dimensions, with the loss tokens as the key column and no empty board', async ({ page }) => {
  await page.goto(URL);
  const fig = page.locator('figure.cmp');
  await expect(fig.locator('thead th')).toHaveText(['做法', '数据和规模', '输入的格式', '算损失的 token', '学到什么', '评测']);
  await expect(fig.locator('tbody th')).toHaveText(['预训练', '多任务指令微调', '对话式 SFT']);
  await expect(fig.locator('thead th.cmp__key')).toHaveText(['算损失的 token']);
  await expect(fig.locator('tbody td.cmp__key')).toHaveCount(3);
  expect(await column(page, 0)).toEqual(['原始文本，万亿 token', '62 个数据集改写', '千到百万条回答']);
  expect(await column(page, 1)).toEqual(['纯文本', '指令模板', '多轮对话模板']);
  expect(await column(page, 2)).toEqual(['全部', '目标那一段', '助手的回答']);
  expect(await column(page, 3)).toEqual(['知识和语言', '照指令做新任务', '格式和风格']);
  expect(await column(page, 4)).toEqual(['困惑度、少样本', '留出的任务类型', '人或模型的偏好']);
  // 没有面板、也没有图例：上面的点阵框不画，维度表下面直接是图注
  await expect(fig.locator('.cmp__panel')).toHaveCount(0);
  await expect(fig.locator('.cmp__board')).toBeHidden();
  await expect(fig.locator('.cmp__table')).toBeVisible();
  await expect(fig.locator('figcaption')).toContainText('2.49T 个 token（2109.01652 v5 §2.4）');
  await expect(fig.locator('figcaption')).toContainText('到 Tulu 3 约 94 万个 prompt（2411.15124 v5 表 7）');
  await expectFiguresFit(page);
});

test('the page has five questions without a 手撕, the comparison question opens on the figure, and window papers stay out of the text', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导']);
  await expect(page.locator('figure.ac')).toHaveCount(0);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  for (const [type, n] of [['概念', 3], ['对比', 1], ['开放', 1], ['计算', 0], ['手撕', 0]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  const cmp = page.locator('#interview .qi[data-qid="ift-compare"]');
  await expect(cmp).toContainText('对照本页「图示」一节，');
  await expect(cmp).toContainText('在图上看。');
  // 正文的指针在 .prose 里找（.article 也包含面试题）
  const prose = page.locator('.prose');
  for (const t of [
    'SFT 作为 RLHF 的第一步、后面两步怎样做，见「RLHF 流程、RLAIF 与 Constitutional AI」那一页。',
    '只在对的回答上做 SFT 和策略梯度是什么关系，见「策略梯度定理与 REINFORCE」那一页。',
    '指令和问答格式的数据混进预训练的最后阶段，见「Mid-training 与退火：最后阶段喂什么数据」那一页。',
    '所以是 offline 的（「on-policy、off-policy 与 offline RL」那一页）。',
  ])
    await expect(prose).toContainText(t);
  // 2026 年 6 月以后的论文只在答案里
  for (const id of ['2608.26661', '2611.14912', '2611.38365']) {
    await expect(prose, id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
  await expect(page.locator('#interview .qi[data-qid="ift-sft-vs-rl"]')).toContainText('（「R1 式 RL：推理模型是怎么训出来的」那一页）');
});

test('four pages point here, mid-training-annealing lists it as related both ways, the glossary sends SFT here, and it opens the sft-peft module', async ({ page }) => {
  test.slow();
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['mid-training-annealing']);
  await expect(page.locator('#gl-sft .gl-pop__link')).toHaveCount(0); // 当前页就是详解
  for (const [p, where, text] of [
    ['pretraining/mid-training-annealing/', '#interview .qi[data-qid="midtrain-what"]', `SFT 的目标和数据见${TITLE}。`],
    ['rl-basics/on-off-policy/', '#interview .qi[data-qid="onoff-offline"]', `SFT 的数据和目标见${TITLE}。`],
    ['rl-basics/policy-gradient/', '.prose', `SFT 本身在学什么，见${TITLE}。`],
    ['alignment-rl/rlhf-rlaif/', '#interview .qi[data-qid="rlhf-stages"]', `SFT 学到什么、数据还能从哪来，见${TITLE}。`],
  ] as const) {
    await page.goto(p);
    await expect(page.locator(where), p).toContainText(text);
  }
  // 还在 rlhf-rlaif：缩写表里 SFT 的说明改了，弹出框有「详解」链接
  await expect(page.locator('#gl-sft .gl-pop__desc')).toHaveText('在人写或模型生成的「指令 → 回答」数据上继续用下一个 token 的交叉熵训练；RLHF 一般从 SFT 模型出发。');
  await expect(page.locator('#gl-sft .gl-pop__link')).toHaveAttribute('href', /\/sft-peft\/instruction-tuning\/$/);
  await page.goto('pretraining/mid-training-annealing/');
  await expect(page.locator('#related a[href$="sft-peft/instruction-tuning/"]')).toHaveCount(1);
  await page.goto('sft-peft/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids[0]).toBe('instruction-tuning');
  await expect(page.locator('article[data-topic="instruction-tuning"]')).toContainText('5 道面试题');
  await expect(page.locator('article[data-topic="instruction-tuning"]')).not.toContainText('含手撕');
  await page.goto('./');
  await expect(page.locator('a[data-module="sft-peft"]')).toHaveAttribute('href', /sft-peft\/$/);
});
```

- [ ] **Step 2: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/instruction-tuning.spec.ts`
Expected：`110 page(s) built`；`6 failed`（3 个测试 × 2 个项目，页面还不存在，第一个测试停在 `thead th` 的 `toHaveText` 上）。

- [ ] **Step 3: 页面**

新建 `src/content/topics/sft-peft/instruction-tuning.mdx`：

```markdown
---
title: 指令微调：SFT 在学什么
module: sft-peft
order: 1
summary: SFT（监督微调）在指令和回答组成的样本上接着训，只在回答的 token 上算交叉熵。对数据分布取期望，它就是最小化数据到模型的前向 KL；数据是人或别的模型写的，RL 的说法是行为克隆，训练时只见过示范的前缀。多任务指令微调把几十个现成的数据集改写成指令，看没见过的任务类型能不能零样本做；对话式 SFT 用人写或模型生成的回答，按人或模型的偏好评测。表面对齐假说是作者提出的看法，知识几乎都在预训练里学到，SFT 主要教格式和风格，所以 1,000 条精选数据就能让 65B 的底座对话；模仿闭源模型能学到风格，学不到事实性。有示范时用 SFT，有验证器或偏好、要在模型自己的分布上改进时用 RL，SFT 常常是 RL 的起点。
keyPoints:
  - 'SFT 在指令–回答对 $(x, y)$ 上最大化 $\log\pi_\theta(y\mid x)=\sum_t\log\pi_\theta(y_t\mid x, y_{<t})$，只在回答的 token 上算。对数据分布取期望，损失等于数据的熵加上 $\mathrm{KL}(p_\text{data}\,\|\,\pi_\theta)$，所以是在最小化前向 KL，偏向覆盖示范里出现过的回答；数据不是模型自己采的，这是行为克隆，生成时却要接着自己写的前缀'
  - '`FLAN`（2109.01652 v5）把 62 个公开的数据集用每个 10 个指令模板改写，微调 137B 的 `LaMDA-PT`，按任务类型留出评测：25 个数据集里有 20 个超过零样本的 175B GPT-3（按开发集上最好的模板，§3）；422M 到 8B 的模型上，指令微调反而让留出的任务变差（§4.2）'
  - 'InstructGPT（2203.02155）的 SFT 用约 13k 个 prompt 上标注员写的示范，训 16 个 epoch。验证集的 loss 在 1 个 epoch 以后就过拟合，多训却让 reward model 的分数和人的偏好都更好，最后按 reward model 的分数挑模型（§3.5）'
  - '`LIMA`（2305.11206）在 `LLaMa 65B` 上只用 1,000 条精选的提示和回答做 SFT，人工评测里和 `GPT-4` 打平或更好的比例是 43%（明确更好的是 18%，图 1）。作者据此提出表面对齐假说，知识和能力几乎都在预训练里学到，对齐只教模型和用户交互时用哪一种格式（§2）'
  - 'SFT 和 RL 的分工：有示范、要学新的格式或行为时用 SFT；只有验证器或偏好、要在模型自己的分布上改进时用 RL。2501.17161 在 `Llama-3.2-Vision-11B` 上看到，结果奖励的 RL 能泛化到没见过的规则，SFT 倾向于记住训练数据，但底座不遵循指令时 RL 之前要先做 SFT（§5.4）'
stats:
  - { value: "20 / 25", label: "多任务指令微调的 137B 模型超过零样本 175B GPT-3 的评测数据集个数（2109.01652 v5 §3，按开发集上最好的模板；v1 是 19 个）" }
  - { value: "1,000", label: "表面对齐假说那篇论文的 SFT 数据条数，65B 的 LLaMa，约 75 万个 token（2305.11206 表 1）" }
  - { value: "43%", label: "这 1,000 条数据训出的模型在人工评测里和 GPT-4 打平或更好的比例，明确更好的是 18%（2305.11206 图 1）" }
questions:
  - id: ift-loss
    type: 概念
    q: SFT 的损失是什么？为什么说它在最小化前向 KL？为什么叫行为克隆，exposure bias 指的是什么？
    a: |
      - **损失。** $\mathcal L(\theta) = -\mathbb E_{(x, y)\sim p_\text{data}}\sum_{t=1}^{T}\log\pi_\theta(y_t\mid x, y_{<t})$，$x$ 是指令，$y = (y_1, \dots, y_T)$ 是回答。和预训练一样是下一个 token 的交叉熵，区别只在求和的范围，指令的 token 只当条件、不算损失。
      - **前向 KL。** 按链式法则，$\sum_t\log\pi_\theta(y_t\mid x, y_{<t}) = \log\pi_\theta(y\mid x)$，对固定的 $x$ 有 $\mathbb E_{y\sim p_\text{data}}[-\log\pi_\theta(y\mid x)] = \mathrm{KL}(p_\text{data}\,\|\,\pi_\theta) + H(p_\text{data})$，熵 $H$ 不含 $\theta$。所以最小化 SFT 的损失就是最小化数据到模型的 KL，期望对数据取，这是前向 KL。示范里有的回答，模型给的概率一小，$-\log\pi_\theta$ 就很大，所以它偏向覆盖示范里出现过的所有回答；示范里没有的回答，损失既不奖励也不惩罚。
      - **行为克隆。** 把生成看成 RL，状态是 $(x, y_{<t})$，动作是 $y_t$。示范是人或另一个模型写的，SFT 只在这些状态上模仿这些动作，不和环境交互、也不看 reward，在 RL 里就叫行为克隆，是 offline 的（「on-policy、off-policy 与 offline RL」那一页）。
      - **exposure bias。** 训练时条件里的前缀总是示范的 $y_{<t}$，生成时是模型自己写的。早一步写得和示范不一样，后面的状态就是训练时没见过的。RL 在模型自己的样本上训，没有这个错位。
      - **追问：SFT 的梯度能写成策略梯度吗？** `DFT`（2508.05629 v3 §3.2 的式 5、6）把对示范 $y^{*}$ 的 SFT 梯度改写成对模型自己的样本取期望：reward 是「和示范一样」的指示函数 $\mathbb 1[y = y^{*}]$，再乘重要性权重 $1/\pi_\theta(y\mid x)$。示范的概率越小，这个权重越大，作者认为这是 SFT 泛化差的一个原因，于是把每个 token 的损失乘上这个 token 的概率（取停止梯度，式 9）。v3 给这个改写加了「在一定假设下」「只作为理论视角」的限定。在 `NuminaMath-CoT` 的 10 万条上训 `Qwen2.5-Math-1.5B`，五个数学基准的平均是底座 15.92、SFT 18.01、`DFT` 31.58（表 1）。
  - id: ift-compare
    type: 对比
    q: 对照本页「图示」一节，预训练、多任务指令微调和对话式 SFT 在数据、输入的格式、算损失的 token、学到的东西和评测上各有什么不同？
    a: |
      - **预训练。** 数据是网页、代码、对话这类原始文本，`FLAN` 用的 137B 的 `LaMDA-PT` 训了 2.49T 个 token（2109.01652 v5 §2.4）。每个 token 都算损失，学到的是知识和语言本身；评测看困惑度和少样本的任务。
      - **多任务指令微调。** `FLAN` 把 62 个公开的数据集（12 类任务）用每个 10 个人写的指令模板改写，其中最多 3 个模板把任务反过来问（例如情感分类反过来写影评，§2.1）。每条样本分成输入和目标两段，长 1024 和 256 个 token（§2.4）。评测按任务类型留出，一类任务的所有数据集都没在训练里出现过，才算没见过（§2.2），问的是模型能不能按指令零样本做新任务。
      - **对话式 SFT。** 数据是人写的示范（InstructGPT 约 13k 个 prompt，2203.02155 §3.2）、精选的社区问答（`LIMA` 的 1,000 条）或模型生成的回答（Tulu 3 的 SFT 用了约 94 万个 prompt，2411.15124 v5 表 7）。输入套上多轮对话的模板，损失只算在助手的回答上；学到的是对话的格式、风格和遵循指令。评测看人或模型的偏好。
      - **两种指令数据的差别。** InstructGPT 在 175B 的 GPT-3 上分别用 `FLAN` 和 `T0` 的数据微调，在用户请求的分布上比 GPT-3 好、和写好提示词的 GPT-3 差不多、比自己的 SFT 差；175B 的 InstructGPT 对这两个模型的胜率是 78% 和 79%（§4.2）。
      - **在图上看。** 维度表里底色突出的一列是算损失的 token：全部 token、目标那一段、助手的回答。三者的损失都是下一个 token 的交叉熵，差别在算哪些 token；数据和评测两列说明了同样的损失为什么学到不一样的东西。
  - id: ift-lima
    type: 概念
    q: 表面对齐假说（`LIMA`）说了什么？证据是什么，有哪些反例和限定？
    a: |
      - **假说。** `LIMA`（2305.11206 §2）的定义是，模型的知识和能力几乎都在预训练里学到，对齐只教它和用户交互时该用哪一种格式；推论是很少的样本就够把底座调好。这是作者提出的假说，摘要说结果「强烈表明」知识几乎都来自预训练，没有证明。
      - **证据。** `LLaMa 65B`，1,000 条训练数据约 75 万个 token：Stack Exchange 400 条、wikiHow 200 条、Reddit 的 r/WritingPrompts 150 条、Super-Natural Instructions 50 条、作者写的 200 条（表 1），训 15 个 epoch，没有 RL 和偏好建模（§3）。300 个测试 prompt 的人工评测里，打平或更好的比例对 `GPT-4` 是 43%、对 Bard 是 58%、对 `DaVinci003` 是 65%，其中明确更好的是 18%、33%、44%（图 1）。
      - **消融。** 在 `LLaMa 7B` 上、用 `ChatGPT` 打分（§5）：数据更多样（Stack Exchange 对 wikiHow）、质量更高（筛过对没筛过）都明显有用；只加数量没用，从 2K 条到 32K 条都持平。多轮对话只加 30 条示范，优秀回答的比例从 45.2% 提到 76.1%（§6）。
      - **旁证。** `URIAL`（2312.01552）逐 token 比较 `Llama-2-7b` 和它的 chat 版：77.7% 的位置上 chat 版选的 token 就是底座排第一的 token，变化多在语气、过渡词和安全拒答这类 token 上（§2.2）。只用 3 个固定的上下文示例和一段系统提示，在 `Mistral-7B` 上得分 4.63，高于 `Mistral-7B-Instruct` 的 4.44；在 `Llama-2-7b` 上是 4.33，低于 SFT 的 `Vicuna-7b`（4.46）和 RLHF 的 chat 版（4.47，表 1，`GPT-4` 打 1 到 5 分）。论文的结论是底座预训练得好时，SFT 和 RLHF 对对齐未必像以前认为的那样关键（§4.3）。
      - **反例和限定。** 模仿闭源模型（2305.15717）在众包评审里看起来和 `ChatGPT` 差不多，换成针对性的基准，事实性几乎没有改善（本页「面试追问」一节里讲 Self-Instruct 和 Alpaca 的那道题）。`LIMA` 的消融说明数据的质量和多样性要紧，「1,000 条就够」是 65B 的底座、精选数据、对话评测这个设定下的结论。SFT 也能教会新的推理方式，长 CoT 的推理 SFT 能跨领域泛化，只是有条件（2604.06628，见本页「面试追问」一节里讲什么时候用 SFT、什么时候用 RL 的那道题）。
      - **追问：SFT 学的只是格式吗？** 2026 年的 2608.26661（单作者，只看了摘要）：摘要说，它把指令敏感度定义为同一任务在几种改写过的指令下表现的标准差，在 `MS MARCO` 检索排序任务上用 Qwen3 的 1.7B、4B、8B 做对照。摘要说，1.7B 和 4B 上 SFT 把敏感度降了约 54% 到 71%，8B 上单个的变化和 0 在统计上分不开。摘要说，SFT 不会一律降低指令敏感度，效果取决于适配的设置，测出来的敏感度还取决于评测协议。
  - id: ift-imitation
    type: 概念
    q: Self-Instruct 和 Alpaca 怎样造出指令数据？模仿闭源模型为什么在人工评测里看起来好，问题在哪？
    a: |
      - **Self-Instruct（2212.10560 v2 §2.2）。** 从 175 条人写的种子任务出发，每一步从任务池里抽 8 条指令当上下文示例（6 条人写、2 条之前生成的），让 GPT-3（`davinci`）写新的指令，判断它是不是分类任务，再生成输入和输出（分类任务先生成输出）。和已有指令的 `ROUGE-L` 相似度不低于 0.7 的新指令丢掉，一共留下 52,445 条指令、82,439 个实例（§3.1 表 1）。在原来的 GPT-3 上微调以后，`Super-NaturalInstructions` 上的 `ROUGE-L` 从 6.8 到 39.9（论文写成绝对提升 33%），接近 `InstructGPT-001` 的 40.8（§4.3 表 3）；人工评测里把「有小瑕疵但可以接受」也算进去，和 `InstructGPT-001` 差 5 个百分点（§4.4）。
      - **Alpaca（斯坦福的博客，2023 年 3 月）。** 用 Self-Instruct 的 175 条种子、简化过的流程，让 `text-davinci-003` 生成 52K 条指令和回答，数据花了不到 500 美元；在 `LLaMA 7B` 上微调 3 小时（8 张 80GB 的 A100，不到 100 美元）。5 位学生作者和 `text-davinci-003` 两两盲评，90 次胜、89 次负；博客也说幻觉是它常见的失败方式。
      - **Vicuna（Vicuna 团队的博客，2023 年 3 月）。** 约 7 万条 ShareGPT 上用户分享的对话，微调 `LLaMA-13B`，损失只算在聊天机器人的输出上。标题里的「90%」是 80 道题上 `GPT-4` 打分的总和之比（对 `ChatGPT` 是 92%），作者自己说这是「有趣但不科学」的评测；逐题比，`GPT-4` 只在 45% 的题上认为它不差于 `ChatGPT`。
      - **为什么看起来好。** 2305.15717 在 1.5B 到 13B 的底座上用 0.3M 到 150M 个 token 的数据模仿 `ChatGPT`。众包评审给约 70% 的输出打平或更好（图 1，13B），但在 MMLU、Natural Questions、`HumanEval` 上，宽覆盖的模仿数据几乎没有补上底座和 `ChatGPT` 之间的差距，加数据也不涨，有的还往下掉（§4.3）。作者的结论是模仿模型学到了 `ChatGPT` 的风格，流畅、自信、结构清楚，没有学到它的事实性，人工评审容易被风格带过去（§4.4）。
      - **问题在哪、怎样用。** 换更大的底座，准确率才明显上去（§4.3）。只模仿一类具体的任务是可行的：6,000 条 `ChatGPT` 生成的问答把 `LLaMA 13B` 的 Natural Questions 从 20 提到 27（`ChatGPT` 是 31，表 1）。评测指令模型时，人工或模型评审之外要有针对能力的基准。
  - id: ift-sft-vs-rl
    type: 开放
    q: 什么时候用 SFT、什么时候用 RL？为什么 SFT 常常是 RL 的起点？
    a: |
      - **按手里的信号分。** 有示范、要学新的格式或行为时用 SFT，它直接告诉模型这里该写什么，便宜也稳定。没有现成的好回答，只有验证器、reward model 或偏好，或者要在模型自己的分布上改进时用 RL。RL 的样本是模型自己采的，没有 exposure bias；加了 baseline 以后错的回答也会被往下压，只在对的回答上做 SFT 做不到（「策略梯度定理与 REINFORCE」那一页）。
      - **两者的联系。** 从当前模型采样、只留下判对的再做 SFT（拒绝采样微调），在同一道题上和策略梯度同向，长短是它的 $1/J$ 倍，$J$ 是这道题的通过率（「策略梯度定理与 REINFORCE」那一页「推导」一节讲和 SFT 的关系的那一段）。
      - **SFT 记忆、RL 泛化？** 2501.17161 用 `Llama-3.2-Vision-11B`，在算 24 点的纸牌游戏 `GeneralPoints` 和街景导航 `V-IRL` 上比较。没见过的规则（J、Q、K 当 11、12、13，训练时都当 10）下，纯文字版的 `GeneralPoints` 上 RL 把成功率从 11.5% 提到 15.0%，SFT 降到 3.4%（§5.1）。但底座不遵循指令时 SFT 对 RL 是必要的，没有 SFT 的端到端 RL 都没有涨（§5.4）；作者说这和 DeepSeek-R1 不用 SFT 的结果不矛盾，因为底座不同（「R1 式 RL：推理模型是怎么训出来的」那一页）。
      - **有条件的泛化。** 2604.06628（11 位作者）在 `Qwen3-14B-Base` 等底座上，用 20,480 条 `Qwen3-32B` 生成的数学长 CoT 做推理 SFT（§2.1）。跨领域的表现先降后升，训练短的 checkpoint 会低估泛化（§3.1）；低质量的解答普遍伤泛化，验证过的长 CoT 稳定地有收益（§4）；强的底座能学到可迁移的做法，例如回溯，弱的只模仿冗长（§5）；推理变好的同时安全变差（§6）。
      - **实际的流程。** InstructGPT 是 SFT、训练 reward model、PPO 三步（「RLHF 流程、RLAIF 与 Constitutional AI」那一页）；Tulu 3（2411.15124 v5 §2.3）公开了 SFT、DPO、RLVR 的完整流程，SFT 先把各项技能拉起来，后面两步在它的基础上调。2603.13985（6 位作者）梳理了 2023 到 2025 年的应用研究，说后训练正在快速转向两者结合的做法（摘要）。
      - **追问：SFT 泛化差，是方法的问题还是数据的问题？** 2026 年的 2611.14912（6 位作者，只看了摘要）：摘要说，它在 Qwen2.5 和 Qwen3 系列上从 SFT 数据的角度重看「SFT 记忆、RL 泛化」，精心混合的 SFT 数据明显好于只由一个更大的模型生成的数据。摘要说，让 SFT 和 RL 的正确 rollout 数相同时 SFT 的泛化大大改善，让总的 rollout 预算相同时 SFT 泛化得和 RL 一样好。摘要说，更大的数据集覆盖更多尾部的解法，这些解法带来能泛化的推理信号。同年的 2611.38365（2 位作者，只看了摘要）：摘要说，它在一个有 119 个原语的类型化领域专用语言上做程序合成，底座在微调前完全不会。摘要说，在 `Qwen3-8B` 上（4B、32B 和 `Llama-3.1-8B` 上复现）组合能力是在 SFT 阶段建立的，取决于 SFT 数据在结构上和观测上是否不可约；之后用结果奖励的 GRPO 或 PPO 只维持、不扩展这种能力。
related: [mid-training-annealing]
papers:
  - { title: "Finetuned Language Models Are Zero-Shot Learners", arxiv: "2109.01652", year: 2021 }
  - { title: "Training language models to follow instructions with human feedback", arxiv: "2203.02155", year: 2022 }
  - { title: "Self-Instruct: Aligning Language Models with Self-Generated Instructions", arxiv: "2212.10560", year: 2022 }
  - { title: "Alpaca: A Strong, Replicable Instruction-Following Model", url: "https://crfm.stanford.edu/2023/03/13/alpaca.html", year: 2023 }
  - { title: "Vicuna: An Open-Source Chatbot Impressing GPT-4 with 90%* ChatGPT Quality", url: "https://lmsys.org/blog/2023-03-30-vicuna/", year: 2023 }
  - { title: "LIMA: Less Is More for Alignment", arxiv: "2305.11206", year: 2023 }
  - { title: "The False Promise of Imitating Proprietary LLMs", arxiv: "2305.15717", year: 2023 }
  - { title: "Instruction Tuning for Large Language Models: A Survey", arxiv: "2308.10792", year: 2023 }
  - { title: "The Unlocking Spell on Base LLMs: Rethinking Alignment via In-Context Learning", arxiv: "2312.01552", year: 2023 }
  - { title: "Tulu 3: Pushing Frontiers in Open Language Model Post-Training", arxiv: "2411.15124", year: 2024 }
  - { title: "SFT Memorizes, RL Generalizes: A Comparative Study of Foundation Model Post-training", arxiv: "2501.17161", year: 2025 }
  - { title: "On the Generalization of SFT: A Reinforcement Learning Perspective with Reward Rectification", arxiv: "2508.05629", year: 2025 }
  - { title: "Supervised Fine-Tuning versus Reinforcement Learning: A Study of Post-Training Methods for Large Language Models", arxiv: "2603.13985", year: 2026 }
  - { title: "Rethinking Generalization in Reasoning SFT: A Conditional Analysis on Optimization, Data, and Model Capability", arxiv: "2604.06628", year: 2026 }
  - { title: "When Does Supervised Fine-Tuning Reduce Instruction Sensitivity?", arxiv: "2608.26661", year: 2026 }
  - { title: "Rethinking \"RL Generalizes, SFT Memorizes\": The Role of SFT Data", arxiv: "2611.14912", year: 2026 }
  - { title: "Irreducible Supervision Enables Compositional Generalization in Post-Training", arxiv: "2611.38365", year: 2026 }
reviewed: false
updated: 2026-12-20
---
import Callout from '@/components/content/Callout.astro';
import Compare from '@/components/compare/Compare.astro';

## 直觉

预训练完的底座会接着写文本，却不一定会回答问题：给它一个问题，它可能接着出几道类似的题。SFT（Supervised Fine-Tuning，监督微调）拿一批「指令 → 回答」的样本接着训，损失还是下一个 token 的交叉熵，只是只算在回答的 token 上，模型学的是看到这类指令时该怎样接下去。2308.10792 的综述把指令微调和 SFT 当成一回事，在（指令，输出）对上有监督地接着训，补上「预测下一个词」和「照人的指令做事」之间的差距。

数据从哪来，决定了 SFT 的几种样子。`FLAN`（2109.01652）把 62 个现成的自然语言处理数据集用指令模板改写，问的是没见过的任务类型能不能零样本做；InstructGPT（2203.02155）的第一步用标注员写的约 13k 个 prompt 的示范；Self-Instruct（2212.10560）让模型自己写指令和回答；Alpaca、Vicuna 用更强的闭源模型生成的回答或用户分享的对话；Tulu 3（2411.15124）公开了从 SFT 到 DPO 再到 RLVR 的完整流程。

<mark>SFT 在示范的回答上做最大似然，等于最小化数据到模型的前向 KL；示范是人或别的模型写的，所以在 RL 的语言里它是行为克隆。它很擅长教格式和风格，`LIMA` 用 1,000 条精选数据就让 65B 的底座能对话，作者因此提出表面对齐假说；但模仿得像不等于学到了能力，要在模型自己的分布上改进，靠的是 RL。</mark>

SFT 作为 RLHF 的第一步、后面两步怎样做，见「RLHF 流程、RLAIF 与 Constitutional AI」那一页。只在对的回答上做 SFT 和策略梯度是什么关系，见「策略梯度定理与 REINFORCE」那一页。指令和问答格式的数据混进预训练的最后阶段，见「Mid-training 与退火：最后阶段喂什么数据」那一页。指令遵循的评测和数据污染留给以后讲评测的模块，SFT 的学习率和调度留给以后讲优化的模块。

## 图示

<Compare
  label="三种训练的维度表：预训练、多任务指令微调和对话式 SFT 的数据、输入格式、算损失的 token、学到什么和评测"
  corner="做法"
  columns={[
    { label: '数据和规模' },
    { label: '输入的格式' },
    { label: '算损失的 token', key: true },
    { label: '学到什么' },
    { label: '评测' },
  ]}
  rows={[
    { name: '预训练', cells: ['原始文本，万亿 token', '纯文本', '全部', '知识和语言', '困惑度、少样本'] },
    { name: '多任务指令微调', cells: ['62 个数据集改写', '指令模板', '目标那一段', '照指令做新任务', '留出的任务类型'] },
    { name: '对话式 SFT', cells: ['千到百万条回答', '多轮对话模板', '助手的回答', '格式和风格', '人或模型的偏好'] },
  ]}
>
  <Fragment slot="caption">

三行用的是同一个损失，下一个 token 的交叉熵，差别在算哪些 token（底色突出的一列）和数据从哪来。「原始文本，万亿 token」以 `FLAN` 用的 137B 的 `LaMDA-PT` 为例，它训了 2.49T 个 token（2109.01652 v5 §2.4）；「62 个数据集改写」是 `FLAN` 的做法，12 类任务、每个数据集 10 个指令模板，样本分成输入和目标两段（§2.1、§2.4）；「千到百万条回答」从 `LIMA` 的 1,000 条（2305.11206）、InstructGPT 约 13k 个 prompt 的示范（2203.02155 §3.2）到 Tulu 3 约 94 万个 prompt（2411.15124 v5 表 7）。「格式和风格」是表面对齐假说的说法，SFT 能不能教会新能力见本页「面试追问」一节里讲表面对齐假说的那道题。

  </Fragment>
</Compare>

## 推导

**记号。** $x$ 是指令，多轮对话时是这一轮回答之前的全部内容；$y = (y_1, \dots, y_T)$ 是回答，$T$ 是它的 token 数，$y_{<t}$ 是它的前 $t - 1$ 个 token；$p_\text{data}$ 是 SFT 数据的分布；$\pi_\theta$ 是正在训的模型，$\theta$ 是它的参数，$\pi_0$ 是 SFT 开始时的底座；$\mathcal L$ 是损失，$H$ 是熵。

**损失。** SFT 对回答的每个 token 取负的对数概率，指令的 token 只当条件：

$$
\mathcal L(\theta) = -\mathbb E_{(x, y)\sim p_\text{data}} \sum_{t=1}^{T} \log \pi_\theta(y_t \mid x, y_{<t})
$$

训练从 $\pi_\theta = \pi_0$ 开始。预训练对整段文本的每个 token 求和，SFT 只对 $y$ 的 token 求和，梯度的形式完全一样。

**前向 KL。** 按链式法则，$\sum_t \log\pi_\theta(y_t\mid x, y_{<t}) = \log\pi_\theta(y\mid x)$。对固定的 $x$，把 $-\log\pi_\theta$ 拆成两项：

$$
\begin{aligned}
&\mathbb E_{y\sim p_\text{data}}\bigl[-\log\pi_\theta(y\mid x)\bigr] \\
&= \mathbb E_{y\sim p_\text{data}}\Bigl[\log\frac{p_\text{data}(y\mid x)}{\pi_\theta(y\mid x)}\Bigr] \\
&\quad - \mathbb E_{y\sim p_\text{data}}\bigl[\log p_\text{data}(y\mid x)\bigr]
\end{aligned}
$$

第一项是 $\mathrm{KL}(p_\text{data}\,\|\,\pi_\theta)$，第二项是数据的熵 $H(p_\text{data})$，不含 $\theta$。所以最小化 SFT 的损失就是最小化数据到模型的 KL，期望对数据取，这是前向 KL。它在 $\pi_\theta = p_\text{data}$ 时最小，损失降到数据的熵为止。反过来的 $\mathrm{KL}(\pi_\theta\,\|\,p_\text{data})$ 要对模型自己的样本取期望、还要知道 $p_\text{data}$ 的概率，SFT 的数据里没有这些。

**为什么偏向覆盖。** 示范里出现过的回答 $y$，只要 $\pi_\theta(y\mid x)$ 很小，$-\log\pi_\theta(y\mid x)$ 就很大，所以模型要给每一个示范过的回答留概率；示范里没有的回答，损失里不出现。同一个指令有几种不同的好回答时，前向 KL 把概率分给它们全部，而不是挑一个。

**行为克隆。** 把生成看成一个 RL 问题：状态是 $(x, y_{<t})$，动作是下一个 token $y_t$。上面的损失在示范的状态上最大化示范动作的对数概率，这就是行为克隆；数据是事先采好的，不是 $\pi_\theta$ 自己采的，所以是 offline 的（「on-policy、off-policy 与 offline RL」那一页）。

<Callout type="warn">
指令微调不是对什么模型都有用。`FLAN` 在 422M、2B、8B 的模型上，指令微调让 13 个留出任务的平均零样本准确率变差，68B 和 137B 才明显变好；作者猜测小模型的容量被训练的那四十来个任务占满了（2109.01652 v5 §4.2）。InstructGPT 摘要里「1.3B 的模型比 175B 的 GPT-3 更受偏好」说的是做完 RLHF 的模型，不是只做了 SFT 的（2203.02155 图 1）。
</Callout>
```

- [ ] **Step 4: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- 只有维度表的 Compare（例如 instruction-tuning）：没有面板、也没有图例时不画上面的点阵框 ---------- */
.cmp__board:not(:has(.cmp__panel, .cmp__legend)) { display: none; }
```

- [ ] **Step 5: 缩写表、四页指过来、README**

`src/data/glossary.ts`，`SFT` 的 `desc` 把「人工写好的」改成「人写或模型生成的」，加上 `topic`：

原文：

```ts
      desc: '在人工写好的「指令 → 回答」数据上继续用下一个 token 的交叉熵训练；RLHF 一般从 SFT 模型出发。',
    },
```

改成：

```ts
      desc: '在人写或模型生成的「指令 → 回答」数据上继续用下一个 token 的交叉熵训练；RLHF 一般从 SFT 模型出发。',
      topic: 'instruction-tuning',
    },
```

`src/content/topics/pretraining/mid-training-annealing.mdx`，`midtrain-what` 的「和 SFT 的区别」一条末尾（11c 页面，执行前要复核）：

原文：

```markdown
这样的「底座」已经不是纯粹的底座，比较不同的底座时要注意。
```

改成：

```markdown
这样的「底座」已经不是纯粹的底座，比较不同的底座时要注意。SFT 的目标和数据见「指令微调：SFT 在学什么」那一页。
```

`src/content/topics/pretraining/mid-training-annealing.mdx`，`related`（11c 页面，执行前要复核）：

原文：

```yaml
related: [data-mixing, pretraining-distillation, mid-training-for-rl]
```

改成：

```yaml
related: [data-mixing, pretraining-distillation, mid-training-for-rl, instruction-tuning]
```

`src/content/topics/rl-basics/on-off-policy.mdx`，`onoff-offline` 的答案里讲 SFT 是行为克隆的一句后面：

原文：

```markdown
SFT 是最简单的 offline 方法，就是行为克隆；拒绝采样微调先用 verifier 过滤，再做行为克隆。
```

改成：

```markdown
SFT 是最简单的 offline 方法，就是行为克隆；拒绝采样微调先用 verifier 过滤，再做行为克隆。SFT 的数据和目标见「指令微调：SFT 在学什么」那一页。
```

`src/content/topics/rl-basics/policy-gradient.mdx`，「推导」一节「和 SFT 的关系」一段的末尾（11c 页面，执行前要复核）：

原文：

```markdown
这就是拒绝采样微调和期望 reward 的 RL 的差别。
```

改成：

```markdown
这就是拒绝采样微调和期望 reward 的 RL 的差别。SFT 本身在学什么，见「指令微调：SFT 在学什么」那一页。
```

`src/content/topics/alignment-rl/rlhf-rlaif.mdx`，`rlhf-stages` 的答案里 SFT 那一步的末尾：

原文：

```markdown
在上面做监督微调，得到 SFT 模型。
```

改成：

```markdown
在上面做监督微调，得到 SFT 模型。SFT 学到什么、数据还能从哪来，见「指令微调：SFT 在学什么」那一页。
```

`README.md`，「组件」一节 Compare 的图注那一条后面：

原文：

```yaml
  - 图注写在 `<Fragment slot="caption">…</Fragment>` 里，前后各空一行，才会按 Markdown 解析。
```

改成：

```yaml
  - 图注写在 `<Fragment slot="caption">…</Fragment>` 里，前后各空一行，才会按 Markdown 解析。
  - 不放 `ComparePanel`、也不写 `legend` 和 `legendNote` 时，只剩维度表和图注，上面的点阵框不显示（`viz.css` 末尾的 `.cmp__board:not(:has(.cmp__panel, .cmp__legend))`），例子是 `sft-peft/instruction-tuning.mdx`。
```

`tests/e2e/mid-training-annealing.spec.ts`，最后一个测试里 `related` 的断言（11c 的 spec，执行前要复核）：

原文：

```ts
  expect(related).toEqual(['data-mixing', 'pretraining-distillation', 'mid-training-for-rl']);
```

改成：

```ts
  expect(related).toEqual(['data-mixing', 'pretraining-distillation', 'mid-training-for-rl', 'instruction-tuning']);
```

- [ ] **Step 6: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/instruction-tuning.spec.ts tests/e2e/mid-training-annealing.spec.ts`
Expected：`112 page(s) built`（多了本页和模块页 `/sft-peft/`）；`20 passed`（本页 3 × 2，mid-training-annealing 7 × 2）。

E2E 也要抓得住典型的错误。每次只做一处修改，`npm run build` 后跑 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/instruction-tuning.spec.ts`，看到失败后恢复（先 `cp` 到 `.superpowers/sdd/12a-logs/bak/`，看完 `cp` 回来，再 `cmp`）；最后一条改完恢复以后再 `npm run build` 一次：

- `{ label: '算损失的 token', key: true },` 改成 `{ label: '算损失的 token' },`（`src/content/topics/sft-peft/instruction-tuning.mdx`，突出的一列没标出来）：`2 failed`
- `'纯文本', '全部'` 改成 `'全部', '纯文本'`（`src/content/topics/sft-peft/instruction-tuning.mdx`，预训练一行的两格对调）：`2 failed`
- `'目标那一段', '照指令做新任务'` 改成 `'照指令做新任务', '目标那一段'`（`src/content/topics/sft-peft/instruction-tuning.mdx`，多任务指令微调一行的两格对调）：`2 failed`
- `.cmp__board:not(:has(.cmp__panel, .cmp__legend)) { display: none; }` 改成 `.cmp__board:not(:has(.cmp__panel, .cmp__legend)) { }`（`src/styles/viz.css`，空的点阵框还画着）：`2 failed`
- `topic: 'instruction-tuning',` 改成 `topic: 'rlhf-rlaif',`（`src/data/glossary.ts`，缩写表的 SFT 指到别的页）：`2 failed`
- `SFT 的数据和目标见「指令微调：SFT 在学什么」那一页。` 改成 ``（`src/content/topics/rl-basics/on-off-policy.mdx`，少了一处指向）：`2 failed`
- `2308.10792 的综述` 改成 `2608.26661 的综述`（`src/content/topics/sft-peft/instruction-tuning.mdx`，窗口期的论文进了正文）：`2 failed`

- [ ] **Step 7: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  130 passed (130)`、`Tests  1176 passed (1176)`（本任务没有单元测试）；pytest `1018 passed`；`112 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（在仓库根目录跑；没有这个 venv 就跳过）
Expected：`1018 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test`
Expected：0 failed，`1546 passed`、`12 skipped`（本页的 spec 3 × 2 个，`samples.spec.ts` 按知识点数多 2 个；mid-training-annealing 的 spec 只改断言）。跑完 `lsof -nP -iTCP:4397 -sTCP:LISTEN` 没有输出。演练时 code-env-hacking 的一条在电脑项目上超时 90 秒（机器负载很高），单独重跑那个 spec `14 passed`。

Run: `command grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 158、对比 94、计算 83、开放 99、手撕 74，共 508 题。

Run: `python3 -c 'import re;s=open("dist/index.html",encoding="utf-8").read();t=re.sub(r"<[^>]+>"," ",s);t=re.sub(r"\s+"," ",t);[print(m) for m in re.findall(r"(SFT 与 PEFT|手撕代码|预训练) (\d+ 个知识点 · \d+ 题|待补充)",t)]'`
Expected：`('预训练', '11 个知识点 · 60 题')`、`('SFT 与 PEFT', '1 个知识点 · 5 题')`、`('手撕代码', '88 个知识点 · 79 题')`（本页没有手撕）。

Run: `command grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少" src/content/topics/sft-peft`
Expected：没有输出。

本页按 id 引用的论文都在 `papers` 里、`papers` 里的 arXiv 条目按 id 排好序，2026 年 6 月以后的 id 只出现在答案里：

```bash
f=src/content/topics/sft-peft/instruction-tuning.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
```

Expected：`instruction-tuning.mdx [] [] True` 和 `[]`。没有 arXiv 号的 Alpaca、Vicuna 的博客用 `url`，`papers` 按年份排。

每句话最多一个全角冒号（本页和改到的四页都查；改的那几句引了本页带冒号的标题）：

Run: `python3 .superpowers/sdd/10c-logs/colons.py src/content/topics/sft-peft/instruction-tuning.mdx src/content/topics/pretraining/mid-training-annealing.mdx src/content/topics/rl-basics/on-off-policy.mdx src/content/topics/rl-basics/policy-gradient.mdx`
Expected：没有输出。rlhf-rlaif 原来就有三句（`legendNote` 一句、「标注模型的大小」和「一种理论解释」两条）各有两个全角冒号，本计划加的一句不在里面，这一页不在上面的命令里。

- [ ] **Step 8: 量表格、公式和代码块**

起预览：`npx astro preview --port 4399 --host 127.0.0.1`（它自己转到后台，记下打印的 PID）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs sft-peft/instruction-tuning/ pretraining/mid-training-annealing/ rl-basics/on-off-policy/ rl-basics/policy-gradient/ alignment-rl/rlhf-rlaif/; done`
Expected：两种配色一样。本页 `tables=[{"cw":760,"nat":705,"slack":55}] displays=2 cut=0 minDisplaySlack=427 pageOverflow=0`，390 下 `pageOverflow=0 scrollingDisplays=0`；维度表在 1280 下余 55px（要求至少 30px）。改到的四页 1280 下都是 `cut=0`、`pageOverflow=0`（mid-training-annealing 的表余 70px、on-off-policy 49px、rlhf-rlaif 193px）；rlhf-rlaif 在 390 下有 4 个在自己的框里滚动的公式，是第 5 批写的，本计划不动。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs sft-peft/instruction-tuning/ pretraining/mid-training-annealing/ rl-basics/on-off-policy/ rl-basics/policy-gradient/ alignment-rl/rlhf-rlaif/ sft-peft/ ''`
Expected：1280 下每一页都是 `scrollingPre=[] scrollingAc=[]`。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/12a-logs/slack390.mjs sft-peft/instruction-tuning/`（390、展开全部答案，量每个公式右边还剩多少）
Expected：`displays=2 min390=17`，没有 `LOW` 行。规划时「推导」里前向 KL 的一行第一版把左边和右边写在一行，390 下滚动 79px，拆成了 `aligned` 的三行。

量完按 PID 停掉预览，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 9: 人工看一遍**

1280 和 390、亮色和暗色各看一遍：「图示」一节只有维度表和图注，上面没有空的点阵框；「算损失的 token」一列底色突出；390 下维度表在自己的框里横向滚动，页面不横向滚动。首页「SFT 与 PEFT」的卡片能点，模块页 `/sft-peft/` 列出本页「5 道面试题」、没有「含手撕」。rlhf-rlaif 的 `SFT` 缩写弹窗有「详解」链接，指到本页；本页的弹窗没有。mid-training-annealing 页「和 SFT 的区别」一条末尾的标题能点到本页。

- [ ] **Step 10: 提交**

```bash
git add src/content/topics/sft-peft/instruction-tuning.mdx tests/e2e/instruction-tuning.spec.ts src/data/glossary.ts src/content/topics/pretraining/mid-training-annealing.mdx src/content/topics/rl-basics/on-off-policy.mdx src/content/topics/rl-basics/policy-gradient.mdx src/content/topics/alignment-rl/rlhf-rlaif.mdx README.md src/styles/viz.css tests/e2e/mid-training-annealing.spec.ts
git commit -m "feat: instruction-tuning topic, the first page of the sft-peft module, with the loss (next-token cross-entropy on the response tokens only, the expectation over the data being the forward KL from the data to the model plus the data's entropy, behaviour cloning in RL terms and the exposure bias it leaves), DFT's rewriting of the SFT gradient as a policy gradient with an importance weight of 1/pi under its own stated assumptions, a table-only Compare of pretraining, multi-task instruction tuning and chat SFT (data and scale, input format, which tokens carry the loss, what is learned, evaluation; FLAN's 62 datasets with 10 templates each, LaMDA-PT's 2.49T tokens, InstructGPT's 13k prompts, LIMA's 1,000 examples, Tulu 3's 940k prompts), FLAN's 20 of 25 against zero-shot GPT-3 and its 422M to 8B models made worse, the superficial alignment hypothesis as the LIMA authors' own (65B LLaMa, 43% tied or better against GPT-4, 18% strictly better, the 7B ablations) with URIAL's token shifts and its counter-results, Self-Instruct, Alpaca, Vicuna and the false promise of imitation (style without factuality on MMLU, Natural Questions and HumanEval), when to use SFT or RL with 2501.17161's setting and its counter-evidence, 2604.06628's conditional generalisation, and window papers only in follow-ups; the Compare board is hidden when there are no panels and no legend; the SFT glossary entry points here and says the data are written by people or generated by models; mid-training-annealing points here and lists it as related, and on-off-policy, policy-gradient and rlhf-rlaif point here"
```

---

### Task 2: chat-template 的 Stepper（`ChatTemplateStepper`）

**推荐模型：** standard（三个新文件照抄；CSS 末尾追加；README 两处按原文替换）

**Files:**
- Create: `src/lib/chat-template.ts`、`src/components/viz/ChatTemplateStepper.tsx`、`tests/unit/chat-template.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `ctx__` 一节）、`README.md`（图组件清单、联动 key）

**Interfaces:**
- Consumes：`Stepper`、`StepDef`（`src/components/viz/Stepper.tsx`）、`Board`（`src/components/viz/primitives/Board.tsx`）；全站的联动高亮（`data-hl`）。
- Produces：
  - `src/lib/chat-template.ts`：`CT_BOS`、`CT_EOT`、`CT_HEADER`、`CT_IGNORE`（-100）、`CT_MESSAGES`（5 条示意的消息）；`ctRender(messages, generation = false)`（返回 `{ text, role, part, msg }`，`part` 是 `bos`、`header`、`content`、`eot`；不认识的角色抛 `unknown role …`）、`ctLabelled(tokens, train = ['assistant'])`、`ctLabels`、`ctRoleCounts`、`ctPack(lengths, maxLen)`（按顺序装行，返回每行的样本下标；`maxLen`、长度不是正整数或样本放不下时抛错）、`ctPadded`、`ctPacked`、`ctDocs`、`ctBlockMask`、`ctCross`、`ctPositions`（`lengths` 为空或不是正整数时抛 `… must be positive integers`）、`ctCount`；图的玩具 `CT_LENGTHS`（5、3、6、2）、`CT_MAX_LEN`（8）、`CT_NAMES`（A–D）和几何 `CTX`、`ctxX`、`ctxY`、`ctRows`。
  - `src/components/viz/ChatTemplateStepper.tsx`：`CT_STEPS`（5 步）、命名导出 `ChatTemplateFigure({ step })`（`step` 是 0 到 4 的整数，否则抛 `step … out of range`）、默认导出 `ChatTemplateStepper`（页面里用 `client:visible`）。
  - 联动 key：`header`、`eot`（第 2–4 步的角色头和 `<eot>` 的格子，第 2 步的两行读数）、`label`（第 4 步有标签的小框和读数）、`pad`（第 5 步 padding 的格子和读数）、`mask`（第 5 步的掩码和读数）、`pos`（第 5 步的位置编号和读数）。Task 3 的解法给 `header`、`eot`、`label`、`mask`、`pos` 各挂一行代码。
  - 类名（Task 3 的 E2E 用）：`ctx__msg`、`ctx__cell`（`data-i`）、`ctx__tok`、`ctx__tok--{bos,header,content,eot}`、`ctx__tok--{system,user,assistant}`、`ctx__tok--lab`、`ctx__labg`、`ctx__labbox`（`--on`）、`ctx__lab`（`--on`）、`ctx__idx`、`ctx__prow`、`ctx__krow`（`data-row`）、`ctx__slot--{d0,d1,pad,pos}`、`ctx__pads`、`ctx__mask`、`ctx__m--on`、`ctx__m--cross`、`ctx__pos`、`ctx__read`、`ctx__row-read`，读数的 `b[data-v]`（`msgs`、`tokens`、`header`、`eot`、`roles`、`label`、`pad`、`rows`、`mask`、`pos`）。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/chat-template.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import ChatTemplateStepper, { CT_STEPS, ChatTemplateFigure } from '../../src/components/viz/ChatTemplateStepper';
import {
  CT_LENGTHS,
  CT_MAX_LEN,
  CT_MESSAGES,
  CTX,
  ctBlockMask,
  ctCount,
  ctCross,
  ctDocs,
  ctLabelled,
  ctLabels,
  ctPack,
  ctPacked,
  ctPadded,
  ctPositions,
  ctRender,
  ctRoleCounts,
  ctRows,
  ctxX,
  ctxY,
} from '../../src/lib/chat-template';

const render = (step: number) => renderToStaticMarkup(<ChatTemplateFigure step={step} />);
const count = (html: string, s: string) => html.split(s).length - 1;
const texts = (html: string, cls: string) => [...html.matchAll(new RegExp(`class="${cls}"[^>]*>([^<]*)<`, 'g'))].map((m) => m[1]);
const TEXTS = ['<bos>', '<系统>', '简短', '回答', '<eot>', '<用户>', '法国', '首都', '？', '<eot>', '<助手>', '巴黎', '。', '<eot>', '<用户>', '德国', '呢', '？', '<eot>', '<助手>', '柏林', '。', '<eot>'];

describe('rendering, roles and labels', () => {
  it('the template puts a <bos> first and wraps every message in its header and an <eot>: 23 tokens', () => {
    const t = ctRender(CT_MESSAGES);
    expect(t.map((x) => x.text)).toEqual(TEXTS);
    expect(t.filter((x) => x.part === 'header')).toHaveLength(5);
    expect(t.filter((x) => x.part === 'eot')).toHaveLength(5);
    expect(t.filter((x) => x.part === 'content')).toHaveLength(12);
    expect(t[0]).toEqual({ text: '<bos>', role: null, part: 'bos', msg: -1 });
    expect(t[13]).toEqual({ text: '<eot>', role: 'assistant', part: 'eot', msg: 2 });
    // 推理时末尾补一个助手的头，训练时不补
    const g = ctRender(CT_MESSAGES.slice(0, 2), true);
    expect(g.map((x) => x.text)).toEqual([...TEXTS.slice(0, 10), '<助手>']);
    expect(g[10]).toEqual({ text: '<助手>', role: 'assistant', part: 'header', msg: 2 });
    expect(ctRender(CT_MESSAGES.slice(0, 2))).toHaveLength(10);
    expect(() => ctRender([{ role: 'tool' as never, content: 'x' }])).toThrow('unknown role tool');
  });

  it('every token keeps its role: system 4, user 10, assistant 8 and the <bos>', () => {
    expect(ctRoleCounts(ctRender(CT_MESSAGES))).toEqual({ bos: 1, system: 4, user: 10, assistant: 8 });
  });

  it('only the assistant content and its <eot> are labelled; the headers and everything else are -100', () => {
    const t = ctRender(CT_MESSAGES);
    const keep = ctLabelled(t);
    expect(keep.flatMap((k, i) => (k ? [i] : []))).toEqual([11, 12, 13, 20, 21, 22]);
    expect(ctLabels(t)).toEqual([...Array(11).fill(-100), '巴黎', '。', '<eot>', ...Array(6).fill(-100), '柏林', '。', '<eot>']);
    // 助手的头不算（第 10、19 个），<eot> 算
    expect(keep[10]).toBe(false);
    expect(keep[19]).toBe(false);
    // train 也是参数：连 user 一起训，多 2 条 user 的 3 个内容和 <eot>
    expect(ctLabelled(t, ['assistant', 'user']).filter(Boolean)).toHaveLength(6 + 8);
    expect(ctLabelled(t, ['system']).flatMap((k, i) => (k ? [i] : []))).toEqual([2, 3, 4]);
  });

  it('the rows put the <bos> in front of the system message', () => {
    const rows = ctRows(ctRender(CT_MESSAGES));
    expect(rows.map((r) => r.length)).toEqual([5, 5, 4, 5, 4]);
    expect(rows[0].map((c) => c.index)).toEqual([0, 1, 2, 3, 4]);
    expect(rows[4].map((c) => c.token.text)).toEqual(['<助手>', '柏林', '。', '<eot>']);
    expect(() => ctRows(ctRender(CT_MESSAGES, true))).toThrow('token 23 belongs to no row');
  });
});

describe('packing', () => {
  it('next-fit in order: a sample that fills the row exactly stays, one that does not fit opens a new row', () => {
    expect(ctPack(CT_LENGTHS, CT_MAX_LEN)).toEqual([[0, 1], [2, 3]]);
    expect(ctPack([5, 4], 8)).toEqual([[0], [1]]);
    expect(ctPack([5, 4, 3], 8)).toEqual([[0], [1, 2]]);
    // 按顺序装，不回头找空位：第 3 条放得进第 1 行也不回去
    expect(ctPack([5, 6, 3], 8)).toEqual([[0], [1], [2]]);
    expect(ctPack([8], 8)).toEqual([[0]]);
    expect(ctPack([1], 1)).toEqual([[0]]);
    expect(() => ctPack([9], 8)).toThrow('a sample of 9 tokens does not fit in max_len 8');
    for (const bad of [0, 1.5, Number.NaN]) expect(() => ctPack([bad], 8), String(bad)).toThrow('must be a positive integer');
    for (const bad of [0, 2.5, Number.NaN, Number.POSITIVE_INFINITY]) expect(() => ctPack([1], bad), String(bad)).toThrow('max_len');
  });

  it('padding: 32 slots with 16 padded against 2 full rows; another set leaves 4 slots in the packed rows', () => {
    expect(ctPadded(CT_LENGTHS, CT_MAX_LEN)).toEqual({ slots: 32, pad: 16 });
    expect(ctPacked(CT_LENGTHS, CT_MAX_LEN)).toEqual({ rows: 2, slots: 16, pad: 0 });
    expect(ctPadded([5, 4, 3], 8)).toEqual({ slots: 24, pad: 12 });
    expect(ctPacked([5, 4, 3], 8)).toEqual({ rows: 2, slots: 16, pad: 4 });
    expect(() => ctPadded([9], 8)).toThrow('does not fit');
    // max_len 也要变：10 时不打包是 40 格、24 格 padding，打包是 5 + 3 和 6 + 2 两行、20 格里 4 格 padding
    expect(ctPadded(CT_LENGTHS, 10)).toEqual({ slots: 40, pad: 24 });
    expect(ctPacked(CT_LENGTHS, 10)).toEqual({ rows: 2, slots: 20, pad: 4 });
    expect(ctPacked(CT_LENGTHS, 6)).toEqual({ rows: 4, slots: 24, pad: 8 });
    expect([ctPadded([1], 1), ctPacked([1], 1)]).toEqual([{ slots: 1, pad: 0 }, { rows: 1, slots: 1, pad: 0 }]);
  });

  it('the block-diagonal causal mask keeps each sample to itself: 21 cells for 5 + 3, and a plain causal mask adds 15', () => {
    const m = ctBlockMask([5, 3]);
    expect(ctCount(m)).toBe(21);
    expect(ctCount(ctCross([5, 3]))).toBe(15);
    expect(ctCount(m) + ctCount(ctCross([5, 3]))).toBe((8 * 9) / 2);
    expect(m[4][0]).toBe(true);
    expect(m[5][4]).toBe(false); // B 的第一个 token 看不到 A
    expect(m[5][5]).toBe(true);
    expect(m[7][5]).toBe(true);
    expect(m[2][3]).toBe(false); // 不看后面的
    expect(ctCross([5, 3])[5][4]).toBe(true);
    expect(ctCount(ctBlockMask([2, 2, 2]))).toBe(9);
    expect(ctDocs([2, 1, 3])).toEqual([0, 0, 1, 2, 2, 2]);
    // 只有一条一个 token 的样本也可以
    expect([ctBlockMask([1]), ctCross([1]), ctPositions([1])]).toEqual([[[true]], [[false]], [0]]);
    for (const bad of [[], [0], [2, 1.5], [Number.NaN]]) {
      expect(() => ctBlockMask(bad), String(bad)).toThrow('must be positive integers');
      expect(() => ctPositions(bad), String(bad)).toThrow('must be positive integers');
    }
  });

  it('position ids start again from 0 in every sample', () => {
    expect(ctPositions([5, 3])).toEqual([0, 1, 2, 3, 4, 0, 1, 2]);
    expect(ctPositions([6, 2])).toEqual([0, 1, 2, 3, 4, 5, 0, 1]);
  });

  it('the layout fits the board', () => {
    expect(ctxX(0)).toBe(CTX.X0);
    expect(ctxX(4) + CTX.CELL_W).toBeLessThanOrEqual(CTX.W - 4);
    expect(ctxY(4) + CTX.CELL_H + 17).toBeLessThanOrEqual(CTX.H - 4);
    expect(CTX.MASK_X + CT_MAX_LEN * CTX.SLOT).toBeLessThanOrEqual(CTX.W - 4);
    expect(CTX.X0 + CT_MAX_LEN * CTX.SLOT).toBeLessThan(CTX.MASK_X - 20);
    expect(() => ctxX(5)).toThrow('out of range');
    expect(() => ctxY(5)).toThrow('out of range');
    expect(() => ctxX(-1)).toThrow('out of range');
    expect(() => ctxY(-1)).toThrow('out of range');
  });
});

describe('ChatTemplateStepper', () => {
  it('has five steps and names each step for screen readers', () => {
    expect(CT_STEPS.map((s) => s.title)).toEqual(['消息列表', '套上模板', 'token 和角色', '只给助手的回答标签', '打包、块对角掩码和位置重置']);
    for (let s = 0; s < CT_STEPS.length; s++) expect(render(s)).toContain(`aria-label="对话模板第 ${s + 1} 步：${CT_STEPS[s].title}"`);
    expect(() => render(5)).toThrow('step 5 out of range');
    expect(() => render(-1)).toThrow('step -1 out of range');
    expect(renderToStaticMarkup(<ChatTemplateStepper />)).toContain('对话模板第 1 步：消息列表');
    for (let s = 0; s < CT_STEPS.length; s++) expect(render(s), `step ${s}`).not.toContain('<!-- -->');
  });

  it('step 1 lists the five messages', () => {
    const h = render(0);
    expect(count(h, 'class="ctx__msg"')).toBe(5);
    expect(texts(h, 'ctx__name')).toEqual(['系统', '用户', '助手', '用户', '助手']);
    expect(h).toContain('{ role: &quot;user&quot;, content: &quot;法国 首都 ？&quot; }');
    expect(h).toContain('data-v="msgs">5 条</b>（system 1、user 2、assistant 2）');
    expect(count(h, 'class="ctx__tok ctx__tok--')).toBe(0);
  });

  it('step 2 renders 23 tokens in rows, with the five headers and five <eot> linked', () => {
    const h = render(1);
    expect(count(h, 'class="ctx__tok ctx__tok--')).toBe(23);
    expect(texts(h, 'ctx__v')).toEqual(TEXTS.map((t) => t.replace('<', '&lt;').replace('>', '&gt;')));
    expect(texts(h, 'ctx__idx')).toEqual(Array.from({ length: 23 }, (_, i) => String(i)));
    expect(count(h, 'class="ctx__cell" data-i="1" data-hl="header"')).toBe(1);
    expect(count(h, 'data-hl="header"')).toBe(5 + 1);
    expect(count(h, 'data-hl="eot"')).toBe(5 + 1);
    expect(count(h, 'ctx__tok--assistant')).toBe(0);
    expect(h).toContain('data-v="tokens">23 个 token</b>');
    expect(h).toContain('data-v="header">5 个</b>');
    expect(h).toContain('data-v="eot">5 个</b>');
  });

  it('step 3 colours the tokens by role', () => {
    const h = render(2);
    expect(count(h, 'ctx__tok--system')).toBe(4);
    expect(count(h, 'ctx__tok--user')).toBe(10);
    expect(count(h, 'ctx__tok--assistant')).toBe(8);
    expect(count(h, 'class="ctx__tok ctx__tok--bos"')).toBe(1);
    expect(h).toContain('data-v="roles">system 4、user 10、assistant 8</b>，&lt;bos&gt; 1 个');
    // 标签到下一步才画，这一步格子下面还是编号
    expect(count(h, 'ctx__labbox')).toBe(0);
    expect(count(h, 'class="ctx__idx"')).toBe(23);
  });

  it('step 4 shows the labels: six labelled boxes on the assistant content and <eot>, and -100 everywhere else', () => {
    const h = render(3);
    expect(count(h, 'class="ctx__labbox')).toBe(23);
    expect(count(h, 'class="ctx__labbox ctx__labbox--on"')).toBe(6);
    expect(count(h, 'data-hl="label"')).toBe(6 + 1);
    expect(texts(h, 'ctx__lab ctx__lab--on')).toEqual(['巴黎', '。', '&lt;eot&gt;', '柏林', '。', '&lt;eot&gt;']);
    expect(texts(h, 'ctx__lab')).toEqual(Array(17).fill('-100'));
    expect([...h.matchAll(/class="ctx__labg" data-i="(\d+)" data-hl="label"/g)].map((m) => Number(m[1]))).toEqual([11, 12, 13, 20, 21, 22]);
    expect(count(h, 'ctx__tok--lab')).toBe(6);
    expect(count(h, 'class="ctx__idx"')).toBe(0);
    expect(h).toContain('data-v="label">6 个（26%）</b>，其余 17 个是 -100');
  });

  it('step 5 packs the four samples, draws the mask of the first row and resets the positions', () => {
    const h = render(4);
    // 各补到 8：A、B、C、D 各一组 padding，一共 16 格；打包的两行装满，没有 padding
    expect(count(h, 'data-hl="pad"')).toBe(4 + 1);
    expect(count(h, 'ctx__slot--pad')).toBe(16);
    const slotsOf = (row: string) => h.split(row)[1].split('</g></g>')[0];
    expect(count(slotsOf('class="ctx__prow" data-row="3"'), 'ctx__slot--pad')).toBe(6);
    expect(count(slotsOf('class="ctx__krow" data-row="0"'), 'ctx__slot--pad')).toBe(0);
    expect(count(h, 'ctx__slot ctx__slot--d')).toBe(16 + 16);
    // 相邻的样本颜色交替：A、C 是主色，B、D 是绿色
    const kinds = (row: string) => [...slotsOf(row).matchAll(/ctx__slot--(d0|d1|pad)/g)].map((m) => m[1]).join(' ');
    expect(kinds('class="ctx__krow" data-row="0"')).toBe([...Array(5).fill('d0'), ...Array(3).fill('d1')].join(' '));
    expect(kinds('class="ctx__krow" data-row="1"')).toBe([...Array(6).fill('d0'), ...Array(2).fill('d1')].join(' '));
    expect(kinds('class="ctx__prow" data-row="1"')).toBe([...Array(3).fill('d1'), ...Array(5).fill('pad')].join(' '));
    expect(count(h, 'class="ctx__m ctx__m--on"')).toBe(21);
    expect(count(h, 'class="ctx__m ctx__m--cross"')).toBe(15);
    expect(count(h, 'data-hl="mask"')).toBe(1 + 1);
    expect(count(h, 'data-hl="pos"')).toBe(1 + 1);
    expect(texts(h, 'ctx__s').slice(-8)).toEqual(['0', '1', '2', '3', '4', '0', '1', '2']);
    expect(h).toContain('data-v="pad">32 格，16 格是 padding</b>');
    expect(h).toContain('data-v="rows">2 行，0 格 padding</b>');
    expect(h).toContain('data-v="mask">21 个</b>，普通的因果掩码多放 15 个');
    expect(h).toContain('data-v="pos">0 1 2 3 4 0 1 2</b>');
  });

  it('the captions are built from the same numbers as the figure', () => {
    const caps = CT_STEPS.map((s) => s.caption);
    expect(caps[0]).toContain('5 条，system 1 条、user 2 条、assistant 2 条');
    expect(caps[1]).toContain('一共 23 个');
    expect(caps[1]).toContain('推理时模板在末尾再补一个 <助手>');
    expect(caps[2]).toContain('system 4 个、user 10 个、assistant 8 个');
    expect(caps[3]).toContain('其余 17 个位置是 -100');
    expect(caps[4]).toContain('长度 5、3、6、2 的 4 条样本各补到 8 是 32 格，16 格是 padding');
    expect(caps[4]).toContain('只要 2 行');
    expect(caps[4]).toContain('下三角（21 格），普通的因果掩码还会放进 15 格跨样本的');
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/chat-template.test.tsx`
Expected：`Error: Cannot find module '../../src/components/viz/ChatTemplateStepper'`，`Test Files  1 failed (1)`。

- [ ] **Step 3: 渲染、标签、打包和掩码**

新建 `src/lib/chat-template.ts`：

```ts
// chat-template 的 Stepper：一段两轮的对话怎样变成训练样本。示意的模板（不是哪个模型的）：
// 开头一个 <bos>，每条消息是「角色头 + 内容 + <eot>」，内容按空格切成 token；只有助手的内容和它的 <eot> 有标签，
// 别的位置是 -100（PyTorch 的 cross_entropy 默认跳过的值）。最后一步把 4 条长度不同的样本按顺序装进长 8 的行，
// 画出第 1 行的块对角因果掩码和每个样本从 0 重新数的位置编号。
// 和 solutions/sft-peft/chat_template.py 的 render、build_labels、pack、block_causal_mask 一一对应。

export type CtRole = 'system' | 'user' | 'assistant';
export type CtPart = 'bos' | 'header' | 'content' | 'eot';
export interface CtMessage {
  role: CtRole;
  /** 按空格切成 token */
  content: string;
}

export const CT_BOS = '<bos>';
export const CT_EOT = '<eot>';
export const CT_HEADER: Record<CtRole, string> = { system: '<系统>', user: '<用户>', assistant: '<助手>' };
export const CT_IGNORE = -100;

export const CT_MESSAGES: readonly CtMessage[] = [
  { role: 'system', content: '简短 回答' },
  { role: 'user', content: '法国 首都 ？' },
  { role: 'assistant', content: '巴黎 。' },
  { role: 'user', content: '德国 呢 ？' },
  { role: 'assistant', content: '柏林 。' },
];

export interface CtToken {
  text: string;
  /** <bos> 不属于哪条消息，是 null */
  role: CtRole | null;
  part: CtPart;
  /** 第几条消息（<bos> 是 -1） */
  msg: number;
}

/** 渲染：<bos>，然后每条消息是角色头、内容、<eot>；generation 为 true 时末尾再补一个助手的头（推理时用） */
export function ctRender(messages: readonly CtMessage[], generation = false): CtToken[] {
  const out: CtToken[] = [{ text: CT_BOS, role: null, part: 'bos', msg: -1 }];
  messages.forEach((m, k) => {
    if (!(m.role in CT_HEADER)) throw new Error(`unknown role ${m.role}`);
    out.push({ text: CT_HEADER[m.role], role: m.role, part: 'header', msg: k });
    for (const t of m.content.split(' ').filter((s) => s.length > 0)) out.push({ text: t, role: m.role, part: 'content', msg: k });
    out.push({ text: CT_EOT, role: m.role, part: 'eot', msg: k });
  });
  if (generation) out.push({ text: CT_HEADER.assistant, role: 'assistant', part: 'header', msg: messages.length });
  return out;
}

/** 有标签的位置：角色在 train 里、而且不是角色头（助手的头推理时由模板补上，不用模型写） */
export function ctLabelled(tokens: readonly CtToken[], train: readonly CtRole[] = ['assistant']): boolean[] {
  return tokens.map((t) => t.role !== null && train.includes(t.role) && t.part !== 'header');
}

/** 每个位置的标签：有标签的是 token 自己，其余是 -100 */
export function ctLabels(tokens: readonly CtToken[], train: readonly CtRole[] = ['assistant']): (string | number)[] {
  const keep = ctLabelled(tokens, train);
  return tokens.map((t, i) => (keep[i] ? t.text : CT_IGNORE));
}

/** 各角色的 token 数（<bos> 单独数） */
export function ctRoleCounts(tokens: readonly CtToken[]): { bos: number; system: number; user: number; assistant: number } {
  const c = { bos: 0, system: 0, user: 0, assistant: 0 };
  for (const t of tokens) c[t.role ?? 'bos'] += 1;
  return c;
}

function checkLengths(lengths: readonly number[], maxLen: number) {
  if (!(Number.isInteger(maxLen) && maxLen >= 1)) throw new Error(`max_len ${maxLen} must be a positive integer`);
  for (const n of lengths) {
    if (!(Number.isInteger(n) && n >= 1)) throw new Error(`length ${n} must be a positive integer`);
    if (n > maxLen) throw new Error(`a sample of ${n} tokens does not fit in max_len ${maxLen}`);
  }
}

/** 按顺序装行（next-fit）：放不下就开新的一行，不拆样本；返回每行装了哪几条样本（下标） */
export function ctPack(lengths: readonly number[], maxLen: number): number[][] {
  checkLengths(lengths, maxLen);
  const rows: number[][] = [];
  let cur: number[] = [];
  let used = 0;
  lengths.forEach((n, i) => {
    if (used + n > maxLen) {
      rows.push(cur);
      cur = [];
      used = 0;
    }
    cur.push(i);
    used += n;
  });
  if (cur.length > 0) rows.push(cur);
  return rows;
}

/** 不打包、每条补到 max_len：总格数和 padding 的格数 */
export function ctPadded(lengths: readonly number[], maxLen: number): { slots: number; pad: number } {
  checkLengths(lengths, maxLen);
  const slots = lengths.length * maxLen;
  return { slots, pad: slots - lengths.reduce((a, b) => a + b, 0) };
}

/** 打包以后：行数乘 max_len 是总格数，没装满的格是 padding */
export function ctPacked(lengths: readonly number[], maxLen: number): { rows: number; slots: number; pad: number } {
  const rows = ctPack(lengths, maxLen).length;
  const slots = rows * maxLen;
  return { rows, slots, pad: slots - lengths.reduce((a, b) => a + b, 0) };
}

function checkRow(lengths: readonly number[]) {
  if (lengths.length === 0 || lengths.some((n) => !(Number.isInteger(n) && n >= 1))) throw new Error(`lengths ${lengths.join(', ')} must be positive integers`);
}

/** 一行里每个位置属于第几条样本 */
export function ctDocs(lengths: readonly number[]): number[] {
  checkRow(lengths);
  return lengths.flatMap((n, d) => Array.from({ length: n }, () => d));
}

/** 块对角的因果掩码：第 i 个位置能看第 j 个，当且仅当同一条样本、而且 j ≤ i */
export function ctBlockMask(lengths: readonly number[]): boolean[][] {
  const doc = ctDocs(lengths);
  return doc.map((di, i) => doc.map((dj, j) => di === dj && j <= i));
}

/** 普通的因果掩码会多放进来的格子：j ≤ i、但不在同一条样本里 */
export function ctCross(lengths: readonly number[]): boolean[][] {
  const doc = ctDocs(lengths);
  return doc.map((di, i) => doc.map((dj, j) => di !== dj && j <= i));
}

/** 每条样本从 0 重新数的位置编号 */
export function ctPositions(lengths: readonly number[]): number[] {
  checkRow(lengths);
  return lengths.flatMap((n) => Array.from({ length: n }, (_, k) => k));
}

export const ctCount = (m: readonly (readonly boolean[])[]) => m.flat().filter(Boolean).length;

/** 第 5 步的玩具：4 条样本的长度，每行 8 个位置 */
export const CT_LENGTHS = [5, 3, 6, 2] as const;
export const CT_MAX_LEN = 8;
export const CT_NAMES = ['A', 'B', 'C', 'D'] as const;

/** 画板：第 1 到 4 步每条消息一行（左边是行名），第 5 步左边是两种排法、右边是第 1 行的掩码 */
export const CTX = {
  W: 400,
  H: 228,
  NAME_X: 40,
  X0: 48,
  COL: 64,
  CELL_W: 58,
  CELL_H: 22,
  ROW0: 12,
  ROW: 42,
  SLOT: 14,
  SLOT_IN: 12,
  MASK_X: 252,
  MASK_Y: 30,
} as const;

/** 第 r 条消息那一行、第 c 个格子的 x、y（r 从 0 数；第 0 行的第 0 格是 <bos>） */
export function ctxX(c: number): number {
  if (!(Number.isInteger(c) && c >= 0 && c < 5)) throw new Error(`cell ${c} out of range`);
  return CTX.X0 + c * CTX.COL;
}
export function ctxY(r: number): number {
  if (!(Number.isInteger(r) && r >= 0 && r < CT_MESSAGES.length)) throw new Error(`row ${r} out of range`);
  return CTX.ROW0 + r * CTX.ROW;
}

/** 把渲染好的 token 按消息分行：<bos> 放在第 0 行的最前面 */
export function ctRows(tokens: readonly CtToken[]): { token: CtToken; index: number }[][] {
  const rows: { token: CtToken; index: number }[][] = CT_MESSAGES.map(() => []);
  tokens.forEach((token, index) => {
    const r = token.msg < 0 ? 0 : token.msg;
    if (r >= rows.length) throw new Error(`token ${index} belongs to no row`);
    rows[r].push({ token, index });
  });
  return rows;
}
```

- [ ] **Step 4: 组件**

新建 `src/components/viz/ChatTemplateStepper.tsx`：

```tsx
import { Board } from './primitives/Board';
import { Stepper, type StepDef } from './Stepper';
import {
  CT_EOT,
  CT_HEADER,
  CT_IGNORE,
  CT_LENGTHS,
  CT_MAX_LEN,
  CT_MESSAGES,
  CT_NAMES,
  CTX,
  ctBlockMask,
  ctCount,
  ctCross,
  ctDocs,
  ctLabelled,
  ctLabels,
  ctPack,
  ctPacked,
  ctPadded,
  ctPositions,
  ctRender,
  ctRoleCounts,
  ctRows,
  ctxX,
  ctxY,
  type CtRole,
  type CtToken,
} from '../../lib/chat-template';

const tokens = ctRender(CT_MESSAGES);
const rows = ctRows(tokens);
const labelled = ctLabelled(tokens);
const labels = ctLabels(tokens);
const nLab = labelled.filter(Boolean).length;
const roles = ctRoleCounts(tokens);
const msgs = { system: 0, user: 0, assistant: 0 } as Record<CtRole, number>;
for (const m of CT_MESSAGES) msgs[m.role] += 1;
const nHeader = tokens.filter((t) => t.part === 'header').length;
const nEot = tokens.filter((t) => t.part === 'eot').length;
const pack = ctPack(CT_LENGTHS, CT_MAX_LEN);
const row1 = pack[0].map((i) => CT_LENGTHS[i]);
const mask = ctBlockMask(row1);
const cross = ctCross(row1);
const pos = ctPositions(row1);
const padded = ctPadded(CT_LENGTHS, CT_MAX_LEN);
const packed = ctPacked(CT_LENGTHS, CT_MAX_LEN);
const pct = (a: number, b: number) => `${Math.round((100 * a) / b)}%`;
const ROLE_ZH: Record<CtRole, string> = { system: '系统', user: '用户', assistant: '助手' };

export const CT_STEPS: StepDef[] = [
  {
    title: '消息列表',
    caption: `训练样本先是一组消息，每条有角色和内容：${CT_MESSAGES.length} 条，system ${msgs.system} 条、user ${msgs.user} 条、assistant ${msgs.assistant} 条。`,
  },
  {
    title: '套上模板',
    caption: `模板在开头放一个 <bos>，每条消息前面加角色头、后面加 ${CT_EOT}，内容按空格切成 token，一共 ${tokens.length} 个。推理时模板在末尾再补一个 ${CT_HEADER.assistant}，模型从这里接着写；训练时不补。这个模板是示意的，真实模型的模板各不相同，训练和推理要用同一个。`,
  },
  {
    title: 'token 和角色',
    caption: `每个 token 记下它属于哪条消息的哪个角色：system ${roles.system} 个、user ${roles.user} 个、assistant ${roles.assistant} 个，<bos> 不属于任何一条消息。哪些位置算损失，就按这一列来定。`,
  },
  {
    title: '只给助手的回答标签',
    caption: `助手的内容和它的 ${CT_EOT} 拿自己当标签，其余 ${tokens.length - nLab} 个位置是 ${CT_IGNORE}，算交叉熵时跳过（PyTorch 的 ignore_index 默认就是 ${CT_IGNORE}）。助手的头不算，推理时它由模板补上；${CT_EOT} 要算，模型要学会在这里停。算损失时第 t 个位置的输出预测第 t + 1 个位置的标签。`,
  },
  {
    title: '打包、块对角掩码和位置重置',
    caption: `长度 ${CT_LENGTHS.join('、')} 的 ${CT_LENGTHS.length} 条样本各补到 ${CT_MAX_LEN} 是 ${padded.slots} 格，${padded.pad} 格是 padding；按顺序装进长 ${CT_MAX_LEN} 的行只要 ${packed.rows} 行。同一行里的样本不能互相看：第 1 行的掩码只留每条样本自己的下三角（${ctCount(mask)} 格），普通的因果掩码还会放进 ${ctCount(cross)} 格跨样本的（警示色虚线）。位置编号每条样本从 0 重新数；每条样本的第一个 token 也不当作上一条的预测目标。`,
  },
];

const partClass = (t: CtToken) => `ctx__tok ctx__tok--${t.part}`;
const roleClass = (t: CtToken) => (t.role === null ? '' : ` ctx__tok--${t.role}`);

function Names() {
  return (
    <g className="ctx__names">
      {CT_MESSAGES.map((m, r) => (
        <text key={r} className="ctx__name" x={CTX.NAME_X} y={ctxY(r) + 15} textAnchor="end">
          {ROLE_ZH[m.role]}
        </text>
      ))}
    </g>
  );
}

function Messages() {
  return (
    <g className="ctx__msgs">
      {CT_MESSAGES.map((m, r) => (
        <g key={r} className="ctx__msgbox">
          <rect className="ctx__msg" x={CTX.X0} y={ctxY(r)} width={4 * CTX.COL + CTX.CELL_W} height={CTX.CELL_H} />
          <text className="ctx__v" x={CTX.X0 + 8} y={ctxY(r) + 15}>
            {`{ role: "${m.role}", content: "${m.content}" }`}
          </text>
        </g>
      ))}
    </g>
  );
}

/** step 1、2、3：按消息分行的 token；withRole 给格子上角色的颜色，withLabel 把格子下面的编号换成标签的小框 */
function Tokens({ withRole, withLabel }: { withRole: boolean; withLabel: boolean }) {
  return (
    <g className="ctx__toks">
      {rows.map((cells, r) =>
        cells.map(({ token, index }, c) => {
          const x = ctxX(c);
          const y = ctxY(r);
          const hl = token.part === 'header' ? 'header' : token.part === 'eot' ? 'eot' : undefined;
          const on = withLabel && labelled[index];
          return (
            <g key={index}>
              <g className="ctx__cell" data-i={index} data-hl={hl}>
                <rect className={`${partClass(token)}${withRole ? roleClass(token) : ''}${on ? ' ctx__tok--lab' : ''}`} x={x} y={y} width={CTX.CELL_W} height={CTX.CELL_H} />
                <text className="ctx__v" x={x + CTX.CELL_W / 2} y={y + 15} textAnchor="middle">
                  {token.text}
                </text>
              </g>
              {withLabel ? (
                <g className="ctx__labg" data-i={index} data-hl={on ? 'label' : undefined}>
                  <rect className={on ? 'ctx__labbox ctx__labbox--on' : 'ctx__labbox'} x={x + 6} y={y + CTX.CELL_H + 3} width={CTX.CELL_W - 12} height={14} />
                  <text className={on ? 'ctx__lab ctx__lab--on' : 'ctx__lab'} x={x + CTX.CELL_W / 2} y={y + CTX.CELL_H + 13} textAnchor="middle">
                    {String(labels[index])}
                  </text>
                </g>
              ) : (
                <text className="ctx__idx" x={x + CTX.CELL_W / 2} y={y + CTX.CELL_H + 13} textAnchor="middle">
                  {String(index)}
                </text>
              )}
            </g>
          );
        }),
      )}
    </g>
  );
}

function Slots({ x, y, docs, pad }: { x: number; y: number; docs: number[]; pad: number }) {
  return (
    <>
      {docs.map((d, k) => (
        <g key={k}>
          <rect className={`ctx__slot ctx__slot--d${d % 2}`} x={x + k * CTX.SLOT} y={y} width={CTX.SLOT_IN} height={CTX.SLOT_IN} />
          <text className="ctx__s" x={x + k * CTX.SLOT + CTX.SLOT_IN / 2} y={y + 9} textAnchor="middle">
            {CT_NAMES[d]}
          </text>
        </g>
      ))}
      {pad > 0 && (
        <g className="ctx__pads" data-hl="pad">
          {Array.from({ length: pad }, (_, k) => (
            <rect key={k} className="ctx__slot ctx__slot--pad" x={x + (docs.length + k) * CTX.SLOT} y={y} width={CTX.SLOT_IN} height={CTX.SLOT_IN} />
          ))}
        </g>
      )}
    </>
  );
}

function Packing() {
  const docsOf = (idx: number[]) => idx.flatMap((i) => Array.from({ length: CT_LENGTHS[i] }, () => i));
  const rowDocs = ctDocs(row1).map((d) => pack[0][d]);
  const top = 30;
  const low = 126;
  return (
    <g className="ctx__pack">
      <text className="ctx__head" x={CTX.X0} y={top - 8}>
        {`各补到 ${CT_MAX_LEN}`}
      </text>
      {CT_LENGTHS.map((n, i) => (
        <g key={i} className="ctx__prow" data-row={i}>
          <text className="ctx__name" x={CTX.NAME_X} y={top + i * 16 + 10} textAnchor="end">
            {CT_NAMES[i]}
          </text>
          <Slots x={CTX.X0} y={top + i * 16} docs={docsOf([i])} pad={CT_MAX_LEN - n} />
        </g>
      ))}
      <text className="ctx__head" x={CTX.X0} y={low - 8}>
        {`打包进长 ${CT_MAX_LEN} 的行`}
      </text>
      {pack.map((idx, r) => {
        const used = idx.reduce((a, i) => a + CT_LENGTHS[i], 0);
        return (
          <g key={r} className="ctx__krow" data-row={r}>
            <text className="ctx__name" x={CTX.NAME_X} y={low + r * 16 + 10} textAnchor="end">
              {`行 ${r + 1}`}
            </text>
            <Slots x={CTX.X0} y={low + r * 16} docs={docsOf(idx)} pad={CT_MAX_LEN - used} />
          </g>
        );
      })}
      <text className="ctx__head" x={CTX.MASK_X} y={CTX.MASK_Y - 16}>
        第 1 行的掩码
      </text>
      {rowDocs.map((d, j) => (
        <text key={`c${j}`} className="ctx__s" x={CTX.MASK_X + j * CTX.SLOT + CTX.SLOT_IN / 2} y={CTX.MASK_Y - 4} textAnchor="middle">
          {CT_NAMES[d]}
        </text>
      ))}
      {rowDocs.map((d, i) => (
        <text key={`r${i}`} className="ctx__s" x={CTX.MASK_X - 6} y={CTX.MASK_Y + i * CTX.SLOT + 9} textAnchor="middle">
          {CT_NAMES[d]}
        </text>
      ))}
      <g className="ctx__mask" data-hl="mask">
        {mask.flatMap((r, i) => r.map((on, j) => (on ? <rect key={`${i}-${j}`} className="ctx__m ctx__m--on" x={CTX.MASK_X + j * CTX.SLOT} y={CTX.MASK_Y + i * CTX.SLOT} width={CTX.SLOT_IN} height={CTX.SLOT_IN} /> : null)))}
      </g>
      <g className="ctx__crossg">
        {cross.flatMap((r, i) => r.map((on, j) => (on ? <rect key={`${i}-${j}`} className="ctx__m ctx__m--cross" x={CTX.MASK_X + j * CTX.SLOT} y={CTX.MASK_Y + i * CTX.SLOT} width={CTX.SLOT_IN} height={CTX.SLOT_IN} /> : null)))}
      </g>
      <text className="ctx__name" x={CTX.MASK_X - 16} y={CTX.MASK_Y + row1.reduce((a, b) => a + b, 0) * CTX.SLOT + 18} textAnchor="end">
        位置
      </text>
      <g className="ctx__pos" data-hl="pos">
        {pos.map((p, j) => (
          <g key={j}>
            <rect className="ctx__slot ctx__slot--pos" x={CTX.MASK_X + j * CTX.SLOT} y={CTX.MASK_Y + row1.reduce((a, b) => a + b, 0) * CTX.SLOT + 8} width={CTX.SLOT_IN} height={CTX.SLOT_IN} />
            <text className="ctx__s" x={CTX.MASK_X + j * CTX.SLOT + CTX.SLOT_IN / 2} y={CTX.MASK_Y + row1.reduce((a, b) => a + b, 0) * CTX.SLOT + 17} textAnchor="middle">
              {String(p)}
            </text>
          </g>
        ))}
      </g>
    </g>
  );
}

export function ChatTemplateFigure({ step }: { step: number }) {
  if (!(Number.isInteger(step) && step >= 0 && step < CT_STEPS.length)) throw new Error(`step ${step} out of range`);
  return (
    <div className="ctx" data-step={step}>
      <Board width={CTX.W} height={CTX.H} label={`对话模板第 ${step + 1} 步：${CT_STEPS[step].title}`}>
        {step <= 3 && <Names />}
        {step === 0 && <Messages />}
        {step >= 1 && step <= 3 && <Tokens withRole={step >= 2} withLabel={step === 3} />}
        {step === 4 && <Packing />}
      </Board>
      <div className="ctx__read">
        {step === 0 && (
          <p className="ctx__row-read">
            消息：<b data-v="msgs">{`${CT_MESSAGES.length} 条`}</b>
            {`（system ${msgs.system}、user ${msgs.user}、assistant ${msgs.assistant}）`}
          </p>
        )}
        {step === 1 && (
          <>
            <p className="ctx__row-read">
              渲染以后：<b data-v="tokens">{`${tokens.length} 个 token`}</b>
            </p>
            <p className="ctx__row-read" data-hl="header">
              角色头：<b data-v="header">{`${nHeader} 个`}</b>
            </p>
            <p className="ctx__row-read" data-hl="eot">
              {`${CT_EOT}：`}
              <b data-v="eot">{`${nEot} 个`}</b>
            </p>
          </>
        )}
        {step === 2 && (
          <p className="ctx__row-read">
            按角色：<b data-v="roles">{`system ${roles.system}、user ${roles.user}、assistant ${roles.assistant}`}</b>
            {`，<bos> ${roles.bos} 个`}
          </p>
        )}
        {step === 3 && (
          <p className="ctx__row-read" data-hl="label">
            有标签：<b data-v="label">{`${nLab} 个（${pct(nLab, tokens.length)}）`}</b>
            {`，其余 ${tokens.length - nLab} 个是 ${CT_IGNORE}`}
          </p>
        )}
        {step === 4 && (
          <>
            <p className="ctx__row-read" data-hl="pad">
              {`各补到 ${CT_MAX_LEN}：`}
              <b data-v="pad">{`${padded.slots} 格，${padded.pad} 格是 padding`}</b>
            </p>
            <p className="ctx__row-read">
              打包：<b data-v="rows">{`${packed.rows} 行，${packed.pad} 格 padding`}</b>
            </p>
            <p className="ctx__row-read" data-hl="mask">
              第 1 行能看的格：<b data-v="mask">{`${ctCount(mask)} 个`}</b>
              {`，普通的因果掩码多放 ${ctCount(cross)} 个`}
            </p>
            <p className="ctx__row-read" data-hl="pos">
              位置编号：<b data-v="pos">{pos.join(' ')}</b>
            </p>
          </>
        )}
      </div>
    </div>
  );
}

export default function ChatTemplateStepper() {
  return (
    <Stepper
      label="一段两轮的对话怎样变成训练样本：消息列表、套上示意的模板、每个 token 的角色、只给助手的回答留标签，以及把几条样本打包进一行时的块对角掩码和位置编号"
      steps={CT_STEPS}
    >
      {(step) => <ChatTemplateFigure step={step} />}
    </Stepper>
  );
}
```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/chat-template.test.tsx`
Expected：`Tests  16 passed (16)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- ChatTemplateStepper（chat-template 的 Stepper；数据和几何在 src/lib/chat-template.ts） ---------- */
.viz-svg .ctx__name, .viz-svg .ctx__v { font-size: 10px; fill: var(--text); }
.viz-svg .ctx__head, .viz-svg .ctx__idx, .viz-svg .ctx__lab, .viz-svg .ctx__s { font-size: 9px; fill: var(--text-2); }
.viz-svg .ctx__lab--on { fill: var(--accent); font-weight: 600; }
.viz-svg .ctx__name, .viz-svg .ctx__v, .viz-svg .ctx__head, .viz-svg .ctx__idx, .viz-svg .ctx__lab, .viz-svg .ctx__s { font-family: var(--font-sans); pointer-events: none; }
.ctx__msg, .ctx__tok { fill: var(--surface-2); stroke: var(--border); stroke-width: 1; }
.ctx__tok--header, .ctx__tok--eot, .ctx__tok--bos { stroke: var(--text-2); stroke-dasharray: 3 2; }
.ctx__tok--system { fill: color-mix(in srgb, var(--viz-latent) 18%, transparent); }
.ctx__tok--user { fill: color-mix(in srgb, var(--ok) 18%, transparent); }
.ctx__tok--assistant { fill: color-mix(in srgb, var(--accent) 18%, transparent); }
.ctx__tok--lab { stroke: var(--accent); stroke-dasharray: none; }
.ctx__labbox { fill: none; stroke: var(--border); stroke-width: 1; stroke-dasharray: 2 2; }
.ctx__labbox--on { fill: color-mix(in srgb, var(--accent) 12%, transparent); stroke: var(--accent); stroke-dasharray: none; }
.ctx__slot { stroke-width: 1; }
.ctx__slot--d0 { fill: color-mix(in srgb, var(--accent) 30%, transparent); stroke: var(--accent); }
.ctx__slot--d1 { fill: color-mix(in srgb, var(--ok) 30%, transparent); stroke: var(--ok); }
.ctx__slot--pad { fill: none; stroke: var(--text-2); stroke-dasharray: 2 2; }
.ctx__slot--pos { fill: var(--surface-2); stroke: var(--border); }
.ctx__m--on { fill: var(--accent); }
.ctx__m--cross { fill: none; stroke: var(--warn); stroke-width: 1; stroke-dasharray: 2 2; }
/* 点亮时联动色和 --warn 一样，块对角的格子会和旁边警示色虚线的跨样本格子连成一片：改成细的正文色边 */
.viz-svg .ctx__mask[data-hl-on] .ctx__m--on { stroke: var(--text); stroke-width: 0.6px; }
/* 没有联动的格子不接指针：消息框、内容和 <bos> 的格子、-100 的小框、样本的格子、跨样本的格子 */
.viz-svg .ctx__msg, .viz-svg .ctx__tok--content, .viz-svg .ctx__tok--bos, .viz-svg .ctx__labbox:not(.ctx__labbox--on), .viz-svg .ctx__slot--d0, .viz-svg .ctx__slot--d1, .viz-svg .ctx__m--cross { pointer-events: none; }
/* padding 的框没有填充，默认只有描边接指针：整个框都接 */
.viz-svg .ctx__slot--pad { pointer-events: visible; }
.ctx__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.ctx__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.ctx__read b { color: var(--accent); white-space: nowrap; }
.ctx__row-read[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
```

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/chat-template.test.tsx`，看到失败后恢复（先 `cp <文件> .superpowers/sdd/12a-logs/bak/<文件名>.bak`，看完 `cp` 回来，再 `cmp` 确认一样）。第 1 到 10 条和第 21、22 条改 `src/lib/chat-template.ts`，第 11 到 20 条和第 23 条改 `src/components/viz/ChatTemplateStepper.tsx`：

1. `t.role !== null && train.includes(t.role) && t.part !== 'header'` 改成 `t.role !== null && t.part !== 'header'`（提示也算损失）：`3 failed`
2. `train.includes(t.role) && t.part !== 'header');` 改成 `train.includes(t.role));`（角色头也有标签）：`3 failed`
3. `train.includes(t.role) && t.part !== 'header');` 改成 `train.includes(t.role) && t.part === 'content');`（`<eot>` 没有标签）：`3 failed`
4. `return lengths.flatMap((n) => Array.from({ length: n }, (_, k) => k));` 改成 `return ctDocs(lengths).map((_, k) => k);`（位置不重置）：`2 failed`
5. `doc.map((dj, j) => di === dj && j <= i)` 改成 `doc.map((dj, j) => j <= i)`（普通的因果掩码）：`3 failed`
6. `messages.forEach((m, k) => {` 改成 `messages.filter((m) => m.role !== 'system').forEach((m, k) => {`（丢掉系统提示）：`9 failed`
7. `if (used + n > maxLen) {` 改成 `if (used + n >= maxLen) {`（刚好装满也开新行）：`4 failed`
8. `if (generation) out.push` 改成 `if (!generation) out.push`（训练时也补助手的头）：模块顶层的 `ctRows` 抛出 `token 23 belongs to no row`，整个文件加载失败，`Test Files  1 failed (1)`、`Tests  no tests`
9. `doc.map((dj, j) => di !== dj && j <= i)` 改成 `doc.map((dj, j) => di !== dj)`（跨样本的格子不看 j ≤ i）：`3 failed`
10. `const out: CtToken[] = [{ text: CT_BOS, role: null, part: 'bos', msg: -1 }];` 改成 `const out: CtToken[] = [];`（没有 `<bos>`）：`8 failed`
11. `token.part === 'header' ? 'header' : token.part === 'eot' ? 'eot' : undefined` 改成 `token.part === 'header' ? 'eot' : token.part === 'eot' ? 'header' : undefined`（角色头和 `<eot>` 的 key 对调）：`1 failed`
12. `withRole={step >= 2}` 改成 `withRole={step >= 1}`（第 2 步就上角色的颜色）：`1 failed`
13. `withLabel={step === 3}` 改成 `withLabel={step >= 2}`（第 3 步就画标签）：`1 failed`
14. `on ? 'ctx__labbox ctx__labbox--on' : 'ctx__labbox'` 改成 `on ? 'ctx__labbox' : 'ctx__labbox ctx__labbox--on'`（标签的小框对调）：`1 failed`
15. `className="ctx__m ctx__m--on"` 改成 `className="ctx__m ctx__m--cross"`（掩码画成跨样本的样式）：`1 failed`
16. `${packed.rows} 行，${packed.pad} 格 padding` 改成 `${packed.rows} 行，${padded.pad} 格 padding`（打包的读数用补齐时的 padding）：`1 failed`
17. `{step === 0 && <Messages />}` 改成 `{step === 1 && <Messages />}`（消息列表画在第 2 步）：`2 failed`
18. `ctx__slot--d${d % 2}` 改成 `ctx__slot--d${(d + 1) % 2}`（两种样本的颜色对调）：`1 failed`
19. `<p className="ctx__row-read" data-hl="mask">` 改成 `<p className="ctx__row-read" data-hl="pos">`（读数的 key 对调）：`1 failed`
20. `<g className="ctx__pads" data-hl="pad">` 改成 `<g className="ctx__pads">`（padding 的 key 丢掉）：`1 failed`
21. `if (!(Number.isInteger(c) && c >= 0 && c < 5))` 改成 `if (!(Number.isInteger(c) && c < 5))`（格子的下标不查下界）：`1 failed`
22. `if (!(Number.isInteger(maxLen) && maxLen >= 1))` 改成 `if (!(Number.isInteger(maxLen) && maxLen > 1))`（守卫收得太紧，`max_len = 1` 被拒）：`2 failed`
23. `step >= 0 && step < CT_STEPS.length` 改成 `step < CT_STEPS.length`（步数不查下界）：`1 failed`

第 1 到 3 条是标签（提示也算、角色头也算、`<eot>` 不算），第 4、5、9 条是位置编号和两种掩码，第 6、8、10 条是渲染（丢掉系统提示、训练时也补助手的头、没有 `<bos>`），第 7 条是装行的阈值，第 11 到 20 条是图里的 key、步骤、样式和读数，第 21 到 23 条是守卫的两边（格子下标的下界、`max_len = 1` 要能接受、步数的下界）。守卫的拒绝一侧和接受一侧在单元测试里都有断言；`ctPadded`、`ctPacked` 的 `maxLen` 在测试里换成 10 和 6 各算一次（只在图的 8 上钉数分不出公式里用错了哪个参数）。

- [ ] **Step 8: README**

`README.md`，组件列表在 `MlpBackpropStepper` 那一条前面加 `ChatTemplateStepper`：

原文：

```yaml
  - `MlpBackpropStepper`（
```

改成：

```yaml
  - `ChatTemplateStepper`（chat-template 的 Stepper，`client:visible`，示意）：一段两轮的对话怎样变成训练样本，五步。消息列表（system、user、assistant 一共 5 条）；套上示意的模板（不是哪个模型的），开头一个 `<bos>`，每条消息是角色头、内容和 `<eot>`，一共 23 个 token，推理时末尾补的助手头训练时不补；token 按角色上色（system 4 个、user 10 个、assistant 8 个，`<bos>` 不属于任何一条消息）；标签只留助手的内容和它的 `<eot>`（6 个，26%），其余 17 个是 -100；长 5、3、6、2 的 4 条样本各补到 8 是 32 格、16 格 padding，按顺序装进长 8 的行是 2 行、没有 padding，第 1 行的块对角掩码 21 格（普通的因果掩码多放 15 格跨样本的，警示色虚线），位置编号 0 1 2 3 4 0 1 2。数据、计数和几何在 `src/lib/chat-template.ts`，和 `solutions/sft-peft/chat_template.py` 一致。联动 key：`header`、`eot`（角色头和 `<eot>` 的格子和读数）、`label`（有标签的小框和读数）、`pad`（padding 的格子和读数）、`mask`（掩码和读数）、`pos`（位置编号和读数）。
  - `MlpBackpropStepper`（
```

`README.md`，联动 key 的列表在 mlp-backprop 前面加 chat-template 的 key：

原文：

```markdown
；mlp-backprop 的计算图节点 `z1`
```

改成：

```markdown
；chat-template 的 `header`、`eot`、`label`、`mask`、`pos`（Stepper 里角色头和 `<eot>` 的格子、有标签的小框、第 1 行的块对角掩码和位置编号，各对 `chat_template.py` 里 `render` 加角色头和加 `<eot>` 的两行、`build_labels` 的 return、`block_causal_mask` 的 return 和 `pack` 里接上位置编号的一行；各步的读数各对其中一个）、`pad`（第 5 步各补到 8 的 padding 格和它的读数，代码里没有对应的行）；mlp-backprop 的计算图节点 `z1`
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  131 passed (131)`、`Tests  1192 passed (1192)`（多了 `chat-template.test.tsx` 的 16 个）；pytest `1018 passed`；`112 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（没有这个 venv 就跳过）
Expected：`1018 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test`
Expected：0 failed，`1546 passed`、`12 skipped`（和 Task 1 一样，本任务没有页面）。跑完 `lsof -nP -iTCP:4397 -sTCP:LISTEN` 没有输出。

Run: `command grep -c "ctx__" src/styles/viz.css`
Expected：`26`（新加的一节里写了 `ctx__` 的行）。点亮时的联动色 `--link-hl` 和 `--warn` 是同一个颜色，第 5 步块对角的格子点亮以后会和旁边警示色虚线的跨样本格子连成一片，所以 `.ctx__mask[data-hl-on] .ctx__m--on` 改成细的正文色边（11c 审核后确认的事实），Task 3 的 E2E 在两种配色下查点亮以后的计算样式。padding 的框没有填充，SVG 默认只有描边接指针，所以单独有一条 `pointer-events: visible`，Task 3 的 E2E 指着它的中间查联动。

- [ ] **Step 10: 提交**

```bash
git add src/lib/chat-template.ts src/components/viz/ChatTemplateStepper.tsx tests/unit/chat-template.test.tsx src/styles/viz.css README.md
git commit -m "feat: ChatTemplateStepper for chat-template (five steps on a made-up template, not any model's, with a two-turn conversation: the message list of 5 messages; the rendered sequence, a <bos> and each message as its role header, its content split on spaces and an <eot>, 23 tokens, with the assistant header that inference appends and training does not; the tokens coloured by role, system 4, user 10 and assistant 8 with the <bos> in none; the labels, only the assistant content and its <eot>, 6 of 23 (26%), and -100 at the other 17; and packing, 4 samples of lengths 5, 3, 6 and 2 padded to 8 in 32 slots with 16 of padding against 2 full rows when packed in order, the block-diagonal causal mask of the first row with 21 cells and the 15 more that a plain causal mask lets in, and the position ids 0 1 2 3 4 0 1 2; the lib renders, labels, packs and builds the masks and positions, the captions are built from the same numbers, and the unit test pins the cells, the labels, the slot colours, the mask cells, the guards on both sides, the padding at a max_len of 10 and 6 as well as 8, and the readouts; the lit block-diagonal cells take a thin --text edge, since --link-hl is the --warn of the cross-sample cells next to them)"
```

---

### Task 3: chat-template 知识点（Stepper 加手撕），缩写表的 `BOS`、`EOS` 和五页指过来

**推荐模型：** standard（解法、测试、页面、spec 照抄；五页各一句和 `related`、缩写表、README、instruction-tuning 的 spec 各按原文替换）

**Files:**
- Create: `solutions/sft-peft/chat_template.py`、`solutions/sft-peft/test_chat_template.py`、`src/content/topics/sft-peft/chat-template.mdx`、`tests/e2e/chat-template.spec.ts`
- Modify: `src/data/glossary.ts`（`BOS`、`EOS`）、`src/content/topics/sft-peft/instruction-tuning.mdx`（一句、`related`）、`tests/e2e/instruction-tuning.spec.ts`（`related` 的断言）、`src/content/topics/rl-gym/rl-env-interface.mdx`、`src/content/topics/alignment-rl/loss-aggregation.mdx`、`src/content/topics/rl-gym/tool-use-rl.mdx`、`src/content/topics/reasoning/hybrid-thinking.mdx`（各一句、`related`）、`README.md`（解法清单）

**Interfaces:**
- Consumes：Task 2 的 `ChatTemplateStepper`（默认导出，`client:visible`）、它的类名和联动 key（`header`、`eot`、`label`、`pad`、`mask`、`pos`）；`AnnotatedCode`、`Callout`；Task 1 的页面（「直觉」最后一段、`related: [mid-training-annealing]`）和它的 spec；rl-env-interface、loss-aggregation、tool-use-rl、hybrid-thinking 的页面标题和原文（见「依赖已有页面的原文」）；缩写表里 11c 加的 `WSD` 一条（11c 页面，执行前要复核）。
- Produces：
  - `solutions/sft-peft/chat_template.py`：`IGNORE`（-100）、`BOS`、`EOT`、`HEADER`；`render(messages, add_generation_prompt=False)` 返回 `(tokens, roles, parts)`；`build_labels(ids, roles, parts, train_roles=('assistant',))`；`pack(samples, max_len)` 返回每行的 `input_ids`、`labels`、`position_ids`、`lengths`；`block_causal_mask(lengths)`（`torch.bool` 的方阵）；`token_nll(logits, labels)` 返回 `(nll, keep)`；`sft_loss(parts, reduction='token'|'sample')`；`accumulate(micro_batches)`；region 外的 `per_sample`、`make_vocab`、`MESSAGES`、`FIG_LENGTHS`、`FIG_MAX_LEN`。
  - 页面 `sft-peft/chat-template`：标题「对话模板、loss mask 与 packing」，`order: 2`，6 道题 `chattpl-template`、`chattpl-mask`、`chattpl-packing`（概念）、`chattpl-compare`（对比）、`chattpl-average`（计算）、`chattpl-code`（手撕）；`related: [instruction-tuning, rl-env-interface, loss-aggregation, tool-use-rl, hybrid-thinking]`。
  - instruction-tuning 的 `related` 变成 `[chat-template, mid-training-annealing]`（Task 4、6 接着在前面加）；「直觉」最后一段讲 mid-training 的一句后面多一句指向本页，Task 4、6 的指向接在这一句后面。
  - 缩写表的 `BOS`、`EOS` 接在 `WSD` 后面，Task 6 不再改缩写表。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/sft-peft/test_chat_template.py`：

```python
import math

import pytest
import torch

from chat_template import (FIG_LENGTHS, FIG_MAX_LEN, IGNORE, MESSAGES, accumulate, block_causal_mask, build_labels,
                           make_vocab, pack, per_sample, render, sft_loss, token_nll)

TEXTS = ['<bos>', '<系统>', '简短', '回答', '<eot>', '<用户>', '法国', '首都', '？', '<eot>', '<助手>', '巴黎', '。', '<eot>',
         '<用户>', '德国', '呢', '？', '<eot>', '<助手>', '柏林', '。', '<eot>']
# 打包和单独算的矩阵形状不同，float64 上只差在最后几位，所以 rtol=0、atol=1e-12
CLOSE = dict(rtol=0, atol=1e-12)


class TinyLM(torch.nn.Module):
    """一层因果 attention 加学到的位置嵌入：只为检查打包以后每个位置的输出和单独算一样。"""

    def __init__(self, vocab, d=8, max_pos=16):
        super().__init__()
        self.emb = torch.nn.Embedding(vocab, d)
        self.pos = torch.nn.Embedding(max_pos, d)
        self.qkv = torch.nn.Linear(d, 3 * d)
        self.out = torch.nn.Linear(d, vocab)

    def forward(self, ids, position_ids, mask):
        h = self.emb(ids) + self.pos(position_ids)
        q, k, v = self.qkv(h).chunk(3, -1)
        att = (q @ k.T / math.sqrt(q.shape[-1])).masked_fill(~mask, float('-inf')).softmax(-1)
        return self.out(h + att @ v)


def model(vocab=12):
    torch.manual_seed(0)
    return TinyLM(vocab).double()


def alone(m, ids):
    n = len(ids)
    return m(torch.tensor(ids), torch.arange(n), torch.ones(n, n, dtype=torch.bool).tril())


def packed(m, row, mask=None):
    lengths = row['lengths']
    return m(torch.tensor(row['input_ids']), torch.tensor(row['position_ids']),
             block_causal_mask(lengths) if mask is None else mask)


def test_render_puts_a_bos_first_and_wraps_every_message_in_its_header_and_eot():
    tokens, roles, parts = render(MESSAGES)
    assert tokens == TEXTS
    assert len(tokens) == 23
    assert parts.count('header') == 5 and parts.count('eot') == 5 and parts.count('content') == 12
    assert (tokens[0], roles[0], parts[0]) == ('<bos>', None, 'bos')
    assert (tokens[13], roles[13], parts[13]) == ('<eot>', 'assistant', 'eot')
    assert {r: roles.count(r) for r in ('system', 'user', 'assistant')} == {'system': 4, 'user': 10, 'assistant': 8}
    # 推理时末尾补一个助手的头，训练时不补
    g, gr, gp = render(MESSAGES[:2], add_generation_prompt=True)
    assert g == TEXTS[:10] + ['<助手>'] and (gr[-1], gp[-1]) == ('assistant', 'header')
    assert len(render(MESSAGES[:2])[0]) == 10
    with pytest.raises(ValueError, match='unknown role tool'):
        render([{'role': 'tool', 'content': 'x'}])


def test_only_the_assistant_content_and_its_eot_are_labelled():
    tokens, roles, parts = render(MESSAGES)
    vocab = make_vocab(tokens)
    ids = [vocab[t] for t in tokens]
    labels = build_labels(ids, roles, parts)
    kept = [i for i, y in enumerate(labels) if y != IGNORE]
    assert kept == [11, 12, 13, 20, 21, 22]
    assert [tokens[i] for i in kept] == ['巴黎', '。', '<eot>', '柏林', '。', '<eot>']
    assert all(labels[i] == ids[i] for i in kept)
    # 图里的读数：6 个有标签（26%），17 个是 -100
    assert (len(kept), f'{round(100 * len(kept) / len(tokens))}%', labels.count(IGNORE)) == (6, '26%', 17)
    # 助手的头（第 10、19 个）不算
    assert labels[10] == IGNORE and labels[19] == IGNORE
    # train_roles 也是参数
    assert sum(y != IGNORE for y in build_labels(ids, roles, parts, ('assistant', 'user'))) == 6 + 8
    assert [i for i, y in enumerate(build_labels(ids, roles, parts, ('system',))) if y != IGNORE] == [2, 3, 4]
    with pytest.raises(ValueError, match='same length'):
        build_labels(ids[:-1], roles, parts)


def test_pack_is_next_fit_in_order_and_resets_the_positions():
    samples = [([10 * k + j for j in range(n)], [10 * k + j for j in range(n)]) for k, n in enumerate(FIG_LENGTHS)]
    rows = pack(samples, FIG_MAX_LEN)
    assert [r['lengths'] for r in rows] == [[5, 3], [6, 2]]
    # 图里的读数：各补到 8 是 32 格、16 格 padding；打包 2 行，没有 padding
    assert (len(FIG_LENGTHS) * FIG_MAX_LEN, len(FIG_LENGTHS) * FIG_MAX_LEN - sum(FIG_LENGTHS)) == (32, 16)
    assert (len(rows), len(rows) * FIG_MAX_LEN - sum(FIG_LENGTHS)) == (2, 0)
    assert rows[0]['position_ids'] == [0, 1, 2, 3, 4, 0, 1, 2]
    assert rows[1]['position_ids'] == [0, 1, 2, 3, 4, 5, 0, 1]
    assert rows[0]['input_ids'] == [0, 1, 2, 3, 4, 10, 11, 12]
    # 每条样本的第一个标签换成 IGNORE，其余照抄
    assert rows[0]['labels'] == [IGNORE, 1, 2, 3, 4, IGNORE, 11, 12]
    one = lambda n: ([0] * n, [0] * n)
    assert [r['lengths'] for r in pack([one(5), one(4)], 8)] == [[5], [4]]
    assert [r['lengths'] for r in pack([one(5), one(4), one(3)], 8)] == [[5], [4, 3]]
    # 按顺序装，不回头：第 3 条放得进第 1 行也不回去
    assert [r['lengths'] for r in pack([one(5), one(6), one(3)], 8)] == [[5], [6], [3]]
    assert [r['lengths'] for r in pack([one(8)], 8)] == [[8]]
    assert [r['lengths'] for r in pack([one(1)], 1)] == [[1]]
    with pytest.raises(ValueError, match='a sample of 9 tokens does not fit in max_len 8'):
        pack([one(9)], 8)
    for bad in (0, 2.5, float('nan'), float('inf'), True):
        with pytest.raises(ValueError, match='must be a positive integer'):
            pack([one(1)], bad)
    for bad in ([], [1, 2]):
        with pytest.raises(ValueError, match='one label per token'):
            pack([([1], bad) if bad else ([], [])], 8)


def test_the_block_causal_mask_keeps_each_sample_to_itself():
    m = block_causal_mask([5, 3])
    full = torch.ones(8, 8, dtype=torch.bool).tril()
    # 图里的读数：21 格能看，普通的因果掩码多放 15 格跨样本的
    assert (int(m.sum()), int((full & ~m).sum())) == (21, 15)
    assert bool(m[4, 0]) and not bool(m[5, 4]) and bool(m[5, 5]) and bool(m[7, 5]) and not bool(m[2, 3])
    assert int(block_causal_mask([2, 2, 2]).sum()) == 9
    assert torch.equal(block_causal_mask([4]), torch.ones(4, 4, dtype=torch.bool).tril())
    assert torch.equal(block_causal_mask([1]), torch.ones(1, 1, dtype=torch.bool))
    for bad in ([], [0], [2, 1.5], [True]):
        with pytest.raises(ValueError, match='must be positive integers'):
            block_causal_mask(bad)


def test_a_packed_row_gives_every_token_the_same_output_as_its_sample_alone():
    m = model()
    a, b = [1, 5, 2, 7, 3], [4, 9, 6]
    row = pack([(a, a), (b, b)], 8)[0]
    out = packed(m, row)
    assert torch.allclose(out[:5], alone(m, a), **CLOSE)
    assert torch.allclose(out[5:], alone(m, b), **CLOSE)
    # 普通的因果掩码让 b 看到了 a；位置不重置让 b 的位置嵌入变了：两种都和单独算的不一样
    assert not torch.allclose(packed(m, row, torch.ones(8, 8, dtype=torch.bool).tril())[5:], alone(m, b), **CLOSE)
    shifted = dict(row, position_ids=list(range(8)))
    assert not torch.allclose(packed(m, shifted)[5:], alone(m, b), **CLOSE)


def test_the_loss_of_a_packed_row_has_no_term_across_the_boundary():
    m = model()
    a, b = [1, 5, 2, 7, 3], [4, 9, 6]
    row = pack([(a, a), (b, b)], 8)[0]
    nll, keep = token_nll(packed(m, row), torch.tensor(row['labels']))
    na, ka = token_nll(alone(m, a), torch.tensor(a))
    nb, kb = token_nll(alone(m, b), torch.tensor(b))
    # 预训练式的标签（每个 token 都算）：a 有 4 个预测、b 有 2 个，打包以后也是 6 个，b 的第一个 token 不算
    assert (int(keep.sum()), int(ka.sum()), int(kb.sum())) == (6, 4, 2)
    assert torch.allclose(nll.sum(), na.sum() + nb.sum(), **CLOSE)
    parts = per_sample(nll, keep, row['lengths'])
    for mode in ('token', 'sample'):
        assert torch.allclose(sft_loss(parts, mode), sft_loss([(na, ka), (nb, kb)], mode), **CLOSE)
    # 和 PyTorch 自己跳过 -100 的平均一样
    ref = torch.nn.functional.cross_entropy(alone(m, a)[:-1], torch.tensor(a[1:]), ignore_index=IGNORE)
    assert torch.allclose(sft_loss([(na, ka)]), ref, **CLOSE)


def test_token_and_sample_averages_weigh_long_and_short_samples_differently():
    one = torch.tensor([True])
    parts = [(torch.tensor([1.0, 1.0, 1.0]), torch.tensor([True, True, True])), (torch.tensor([4.0]), one)]
    # 按 token：(1 + 1 + 1 + 4) / 4；按样本：(1 + 4) / 2
    assert float(sft_loss(parts, 'token')) == 1.75
    assert float(sft_loss(parts, 'sample')) == 2.5
    with pytest.raises(ValueError, match='unknown reduction'):
        sft_loss(parts, 'mean')
    with pytest.raises(ValueError, match='a sample has no labelled token'):
        sft_loss(parts + [(torch.tensor([0.0]), torch.tensor([False]))], 'sample')
    with pytest.raises(ValueError, match='no labelled token'):
        sft_loss([(torch.tensor([0.0]), torch.tensor([False]))], 'token')


def test_gradient_accumulation_divides_by_the_tokens_of_the_whole_step():
    one = torch.tensor([True])
    mb1 = [(torch.tensor([1.0, 1.0, 1.0]), torch.tensor([True, True, True]))]
    mb2 = [(torch.tensor([4.0]), one)]
    losses = accumulate([mb1, mb2])
    assert [float(x) for x in losses] == [0.75, 1.0]
    assert float(sum(losses)) == float(sft_loss(mb1 + mb2, 'token')) == 1.75
    # 每个 micro-batch 各自平均再平均是 (1 + 4) / 2，不对
    assert float((sft_loss(mb1) + sft_loss(mb2)) / 2) == 2.5
    with pytest.raises(ValueError, match='no labelled token'):
        accumulate([[(torch.tensor([0.0]), torch.tensor([False]))]])
    # 在小模型上：两个 micro-batch 分别反传、梯度累加，等于整批一起反传
    m = model()
    samples = [[1, 5, 2, 7, 3], [4, 9], [6, 8, 2, 1]]
    parts = lambda ss: [token_nll(alone(m, s), torch.tensor(s)) for s in ss]
    m.zero_grad()
    sft_loss(parts(samples), 'token').backward()
    full = [p.grad.clone() for p in m.parameters()]
    m.zero_grad()
    for loss in accumulate([parts(samples[:1]), parts(samples[1:])]):
        loss.backward()
    assert all(torch.allclose(p.grad, g, **CLOSE) for p, g in zip(m.parameters(), full))
```

- [ ] **Step 2: 跑 pytest，确认失败**

Run: `npm run test:py -- solutions/sft-peft/test_chat_template.py`
Expected：`ModuleNotFoundError: No module named 'chat_template'`，`1 error`。

- [ ] **Step 3: 解法**

新建 `solutions/sft-peft/chat_template.py`：

```python
"""对话模板、loss mask 和 packing（chat-template 那一页的手撕）。

示意的模板，不是哪个模型的：开头一个 <bos>，每条消息是「角色头 + 内容 + <eot>」，内容按空格切成 token。
和 src/lib/chat-template.ts 的 ctRender、ctLabelled、ctPack、ctBlockMask、ctPositions 一一对应。
CPU 上的 PyTorch；测试里的小模型用 float64。
"""
import torch

IGNORE = -100  # PyTorch 的 cross_entropy 默认跳过的标签（ignore_index）
BOS, EOT = '<bos>', '<eot>'
HEADER = {'system': '<系统>', 'user': '<用户>', 'assistant': '<助手>'}


# @region:main
def render(messages, add_generation_prompt=False):
    # @step:1 开头一个 <bos>，每条消息渲染成角色头、内容和 <eot>，每个 token 记下角色和它是模板的哪一部分
    tokens, roles, parts = [], [], []

    def add(token, role, part):
        tokens.append(token)
        roles.append(role)
        parts.append(part)

    add(BOS, None, 'bos')
    for m in messages:
        if m['role'] not in HEADER:
            raise ValueError(f"unknown role {m['role']}")
        add(HEADER[m['role']], m['role'], 'header')  # @hl:header
        for t in m['content'].split():
            add(t, m['role'], 'content')
        add(EOT, m['role'], 'eot')  # @hl:eot
    if add_generation_prompt:
        # 💡 推理时在末尾补上助手的头，模型从这里接着写；训练时不补
        add(HEADER['assistant'], 'assistant', 'header')
    return tokens, roles, parts


def build_labels(ids, roles, parts, train_roles=('assistant',)):
    # @step:2 标签和 token 对齐，要训的角色的内容和 <eot> 是 token 自己，其余是 IGNORE
    if not len(ids) == len(roles) == len(parts):
        raise ValueError('ids, roles and parts must have the same length')
    # ⚠️ 角色头不算：推理时助手的头由模板补上，不用模型写
    return [i if r in train_roles and p != 'header' else IGNORE  # @hl:label
            for i, r, p in zip(ids, roles, parts)]


def pack(samples, max_len):
    # @step:3 按顺序把 (ids, labels) 装进长 max_len 的行，放不下就开新的一行，不拆样本；位置编号每条样本从 0 重来
    if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len < 1:
        raise ValueError(f'max_len {max_len} must be a positive integer')
    rows, cur, used = [], [], 0
    for ids, labels in samples:
        n = len(ids)
        if n == 0 or len(labels) != n:
            raise ValueError('a sample needs tokens and one label per token')
        if n > max_len:
            raise ValueError(f'a sample of {n} tokens does not fit in max_len {max_len}')
        if used + n > max_len:
            rows.append(cur)
            cur, used = [], 0
        cur.append((ids, labels))
        used += n
    if cur:
        rows.append(cur)
    out = []
    for row in rows:
        input_ids, labels, position_ids, lengths = [], [], [], []
        for ids, lab in row:
            input_ids += ids
            # ⚠️ 每条样本的第一个 token 不当作上一条样本的预测目标
            labels += [IGNORE] + lab[1:]
            position_ids += list(range(len(ids)))  # @hl:pos
            lengths.append(len(ids))
        out.append({'input_ids': input_ids, 'labels': labels,
                    'position_ids': position_ids, 'lengths': lengths})
    return out


def block_causal_mask(lengths):
    # @step:4 块对角的因果掩码，mask[i, j] 为 True 表示第 i 个位置能看第 j 个，要同一条样本、而且 j 不在 i 后面
    bad = [n for n in lengths if isinstance(n, bool) or not isinstance(n, int) or n < 1]
    if not lengths or bad:
        raise ValueError(f'lengths {lengths} must be positive integers')
    doc = torch.cat([torch.full((n,), d) for d, n in enumerate(lengths)])
    i = torch.arange(len(doc))
    return (doc[:, None] == doc[None, :]) & (i[None, :] <= i[:, None])  # @hl:mask


def token_nll(logits, labels):
    # @step:5 每个位置的负对数概率；logits 是 (T, V)，labels 和输入对齐，第 t 个位置的输出预测第 t + 1 个标签
    y = labels[1:]
    keep = y != IGNORE
    logp = logits[:-1].log_softmax(-1)
    nll = -logp.gather(-1, y.clamp_min(0)[:, None])[:, 0]
    return nll * keep, keep


def sft_loss(parts, reduction='token'):
    # @step:6 两种平均，token 是有标签的 token 一起平均，sample 是每条样本先平均、再对样本平均；parts 是每条样本的 (nll, keep)
    if reduction == 'token':
        total = sum(k.sum() for _, k in parts)
        if total == 0:
            raise ValueError('no labelled token')
        return sum(n.sum() for n, _ in parts) / total
    if reduction == 'sample':
        if any(k.sum() == 0 for _, k in parts):
            raise ValueError('a sample has no labelled token')
        return sum(n.sum() / k.sum() for n, k in parts) / len(parts)
    raise ValueError(f'unknown reduction {reduction}')


def accumulate(micro_batches):
    # @step:7 梯度累积时每个 micro-batch 的 nll 之和除以整个 step 里有标签的 token 总数，几个损失加起来等于整批一起算
    total = sum(k.sum() for mb in micro_batches for _, k in mb)
    if total == 0:
        raise ValueError('no labelled token')
    # ⚠️ 每个 micro-batch 各自平均再平均，micro-batch 的 token 数不一样时就和整批一起算不同
    return [sum(n.sum() for n, _ in mb) / total for mb in micro_batches]
# @endregion


def per_sample(nll, keep, lengths):
    """打包的一行算出的 (nll, keep) 按样本拆开：第 t 个位置预测的是第 t + 1 个 token，按它属于哪条样本分。"""
    doc = torch.cat([torch.full((n,), d) for d, n in enumerate(lengths)])[1:]
    return [(nll[doc == d], keep[doc == d]) for d in range(len(lengths))]


def make_vocab(*token_lists):
    """玩具的词表：出现过的 token 排好序编号。"""
    return {t: i for i, t in enumerate(sorted({t for ts in token_lists for t in ts}))}


MESSAGES = [
    {'role': 'system', 'content': '简短 回答'},
    {'role': 'user', 'content': '法国 首都 ？'},
    {'role': 'assistant', 'content': '巴黎 。'},
    {'role': 'user', 'content': '德国 呢 ？'},
    {'role': 'assistant', 'content': '柏林 。'},
]
FIG_LENGTHS, FIG_MAX_LEN = [5, 3, 6, 2], 8
```

- [ ] **Step 4: 跑 pytest，确认通过**

Run: `npm run test:py -- solutions/sft-peft/test_chat_template.py`，再用 `/private/tmp/p8d-t215/bin/python -m pytest solutions/sft-peft/test_chat_template.py` 跑一次（没有这个 venv 就跳过）
Expected：两次都是 `8 passed`。跑完 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npm run test:py -- solutions/sft-peft/test_chat_template.py -o addopts= -q`，看到失败后恢复（先 `cp solutions/sft-peft/chat_template.py .superpowers/sdd/12a-logs/bak/chat_template.py.bak`，看完 `cp` 回来，再 `cmp`；每次跑之前清掉 `__pycache__`）。都改 `solutions/sft-peft/chat_template.py`：

1. `return [i if r in train_roles and p != 'header' else IGNORE  # @hl:label` 改成 `return [i if r is not None and p != 'header' else IGNORE  # @hl:label`（提示也算损失）：`1 failed`
2. `return [i if r in train_roles and p != 'header' else IGNORE  # @hl:label` 改成 `return [i if r in train_roles else IGNORE  # @hl:label`（角色头也有标签）：`1 failed`
3. `return [i if r in train_roles and p != 'header' else IGNORE  # @hl:label` 改成 `return [i if r in train_roles and p == 'content' else IGNORE  # @hl:label`（`<eot>` 没有标签）：`1 failed`
4. `position_ids += list(range(len(ids)))  # @hl:pos` 改成 `position_ids += list(range(len(position_ids), len(position_ids) + len(ids)))  # @hl:pos`（位置不重置）：`3 failed`
5. `return (doc[:, None] == doc[None, :]) & (i[None, :] <= i[:, None])  # @hl:mask` 改成 `return i[None, :] <= i[:, None]  # @hl:mask`（普通的因果掩码）：`3 failed`
6. `labels += [IGNORE] + lab[1:]` 改成 `labels += lab`（每条样本的第一个标签没换成 -100）：`2 failed`
7. `return sum(n.sum() for n, _ in parts) / total` 改成 `return sum(n.sum() / k.sum() for n, k in parts) / len(parts)`（按 token 平均写成了按样本平均）：`2 failed`
8. `return [sum(n.sum() for n, _ in mb) / total for mb in micro_batches]` 改成 `return [sum(n.sum() for n, _ in mb) / sum(k.sum() for _, k in mb) / len(micro_batches) for mb in micro_batches]`（每个 micro-batch 各自平均再平均）：`1 failed`
9. `for m in messages:` 改成 `for m in messages[1:]:`（丢掉系统提示）：`2 failed`
10. `if add_generation_prompt:` 改成 `if True:`（训练时也补助手的头）：`2 failed`
11. `add(BOS, None, 'bos')` 改成 `pass`（没有 `<bos>`）：`2 failed`
12. `if used + n > max_len:` 改成 `if used + n >= max_len:`（正好装满的一行也开新行）：`3 failed`
13. `or not isinstance(max_len, int) or max_len < 1:` 改成 `or not isinstance(max_len, int) or max_len < 2:`（守卫收得太紧，`max_len = 1` 被拒）：`1 failed`
14. `or not isinstance(n, int) or n < 1]` 改成 `or not isinstance(n, int) or n < 2]`（守卫收得太紧，一个 token 的样本被拒）：`1 failed`

第 1 到 3 条是标签（提示也算、角色头也算、`<eot>` 不算），第 4 到 6 条是打包（位置不重置、普通的因果掩码、每条样本的第一个标签没换成 -100），第 7、8 条是两种平均和梯度累积的分母，第 9 到 11 条是渲染（丢掉系统提示、训练时也补助手的头、没有 `<bos>`），第 12 条是装行的阈值，第 13、14 条是守卫收得太紧（`max_len = 1`、一个 token 的样本被拒，测试在接受的一侧也有断言）。TypeScript 的孪生在 Task 2 里查过同样的错。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/chat-template.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'sft-peft/chat-template/';
const FIG = 'figure.viz-stepper';
const CODE = 'figure.ac';
const TITLE = '「对话模板、loss mask 与 packing」那一页';
const TITLES = ['消息列表', '套上模板', 'token 和角色', '只给助手的回答标签', '打包、块对角掩码和位置重置'];
/** 每个 key 在哪一步看、代码里那一行的字、图里挂了几个元素（格子或格子组，加上读数的那一行） */
const KEYS = {
  header: { step: 1, line: "add(HEADER[m['role']], m['role'], 'header')", n: 6 },
  eot: { step: 1, line: "add(EOT, m['role'], 'eot')", n: 6 },
  label: { step: 3, line: "return [i if r in train_roles and p != 'header' else IGNORE", n: 7 },
  mask: { step: 4, line: 'return (doc[:, None] == doc[None, :]) & (i[None, :] <= i[:, None])', n: 2 },
  pos: { step: 4, line: 'position_ids += list(range(len(ids)))', n: 2 },
} as const;

/** 按按钮：触屏上点按，免得鼠标停在带 data-hl 的元素上触发悬停高亮 */
async function press(button: Locator, mobile: boolean) {
  if (mobile) await button.tap();
  else await button.click();
}

/** 打开页面，从第 1 步往后走 n 步 */
async function stepTo(page: Page, n: number, mobile = false) {
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  const next = fig.getByRole('button', { name: '下一步 →' });
  for (let i = 0; i < n; i++) await press(next, mobile);
  await expect(fig.locator('.viz-stepper__count')).toHaveText(`${n + 1} / 5`);
  return fig;
}

test('the stepper: the message list, the template, the roles, the labels and packing with its mask and positions', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await stepTo(page, 0);
  const next = fig.getByRole('button', { name: '下一步 →' });
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  const text = fig.locator('.viz-stepper__text');

  await expect(fig.locator('.viz-stepper__title')).toHaveText(TITLES[0]);
  await expect(fig.locator('rect.ctx__msg')).toHaveCount(5);
  await expect(fig.locator('.ctx__name')).toHaveText(['系统', '用户', '助手', '用户', '助手']);
  await expect(fig.locator('.ctx__msgbox').nth(2)).toContainText('{ role: "assistant", content: "巴黎 。" }');
  await expect(v('msgs')).toHaveText('5 条');
  await expect(fig.locator('.ctx__read')).toContainText('（system 1、user 2、assistant 2）');
  await expect(text).toContainText('5 条，system 1 条、user 2 条、assistant 2 条。');

  await next.click();
  await expect(fig.locator('.viz-stepper__title')).toHaveText(TITLES[1]);
  await expect(fig.locator('rect.ctx__tok')).toHaveCount(23);
  await expect(fig.locator('.ctx__cell .ctx__v').first()).toHaveText('<bos>');
  await expect(fig.locator('.ctx__cell[data-hl="header"] .ctx__v')).toHaveText(['<系统>', '<用户>', '<助手>', '<用户>', '<助手>']);
  await expect(fig.locator('.ctx__cell[data-hl="eot"]')).toHaveCount(5);
  await expect(fig.locator('.ctx__idx')).toHaveCount(23);
  await expect(fig.locator('.ctx__idx').last()).toHaveText('22');
  await expect(fig.locator('rect.ctx__tok--assistant')).toHaveCount(0);
  await expect(v('tokens')).toHaveText('23 个 token');
  await expect(v('header')).toHaveText('5 个');
  await expect(v('eot')).toHaveText('5 个');
  await expect(text).toContainText('一共 23 个。推理时模板在末尾再补一个 <助手>，模型从这里接着写；训练时不补。');

  await next.click();
  await expect(fig.locator('.viz-stepper__title')).toHaveText(TITLES[2]);
  await expect(fig.locator('rect.ctx__tok--system')).toHaveCount(4);
  await expect(fig.locator('rect.ctx__tok--user')).toHaveCount(10);
  await expect(fig.locator('rect.ctx__tok--assistant')).toHaveCount(8);
  await expect(fig.locator('rect.ctx__tok--lab')).toHaveCount(0);
  await expect(v('roles')).toHaveText('system 4、user 10、assistant 8');
  await expect(fig.locator('.ctx__read')).toContainText('，<bos> 1 个');
  await expect(text).toContainText('<bos> 不属于任何一条消息。');

  await next.click();
  await expect(fig.locator('.viz-stepper__title')).toHaveText(TITLES[3]);
  await expect(fig.locator('rect.ctx__labbox--on')).toHaveCount(6);
  await expect(fig.locator('rect.ctx__tok--lab')).toHaveCount(6);
  await expect(fig.locator('.ctx__lab--on')).toHaveText(['巴黎', '。', '<eot>', '柏林', '。', '<eot>']);
  await expect(fig.locator('.ctx__lab:not(.ctx__lab--on)')).toHaveCount(17);
  await expect(fig.locator('.ctx__lab').nth(10)).toHaveText('-100');
  await expect(fig.locator('.ctx__idx')).toHaveCount(0);
  await expect(v('label')).toHaveText('6 个（26%）');
  await expect(fig.locator('.ctx__read')).toContainText('，其余 17 个是 -100');
  await expect(text).toContainText('PyTorch 的 ignore_index 默认就是 -100');

  await next.click();
  await expect(fig.locator('.viz-stepper__title')).toHaveText(TITLES[4]);
  await expect(fig.locator('rect.ctx__tok')).toHaveCount(0);
  await expect(fig.locator('.ctx__prow')).toHaveCount(4);
  await expect(fig.locator('.ctx__krow')).toHaveCount(2);
  await expect(fig.locator('rect.ctx__slot--pad')).toHaveCount(16);
  await expect(fig.locator('.ctx__krow rect.ctx__slot--pad')).toHaveCount(0);
  await expect(fig.locator('rect.ctx__m--on')).toHaveCount(21);
  await expect(fig.locator('rect.ctx__m--cross')).toHaveCount(15);
  await expect(fig.locator('.ctx__pos .ctx__s')).toHaveText(['0', '1', '2', '3', '4', '0', '1', '2']);
  await expect(v('pad')).toHaveText('32 格，16 格是 padding');
  await expect(v('rows')).toHaveText('2 行，0 格 padding');
  await expect(v('mask')).toHaveText('21 个');
  await expect(fig.locator('.ctx__read')).toContainText('，普通的因果掩码多放 15 个');
  await expect(v('pos')).toHaveText('0 1 2 3 4 0 1 2');
  await expect(text).toContainText('按顺序装进长 8 的行只要 2 行。');
  await expect(next).toHaveAttribute('aria-disabled', 'true');
  expect(errors).toEqual([]);
});

test('each linked line of the code lights its part of the figure at its step', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  for (const [key, k] of Object.entries(KEYS)) {
    const fig = await stepTo(page, k.step, mobile);
    const line = page.locator(`${CODE} .ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(k.line);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(fig.locator('[data-hl-on]'), key).toHaveCount(k.n);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(k.n + 1);
  }
  // padding 只在图里联动：没有对应的代码行
  await expect(page.locator(`${CODE} .ac__ln[data-hl="pad"]`)).toHaveCount(0);
});

test('pointing at a header, an eot, a label, the mask and a position lights its line, the padding lights its readout; the other cells take no pointer', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  for (const [step, sel, key] of [
    [1, '.ctx__cell[data-hl="header"] rect', 'header'],
    [1, '.ctx__cell[data-hl="eot"] rect', 'eot'],
    [3, 'rect.ctx__labbox--on', 'label'],
    [4, 'rect.ctx__m--on', 'mask'],
    [4, 'rect.ctx__slot--pos', 'pos'],
  ] as const) {
    const fig = await stepTo(page, step, mobile);
    const el = fig.locator(sel).first();
    await el.scrollIntoViewIfNeeded();
    await point(el, mobile);
    await expect(lit, key).toContainText(KEYS[key].line);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(KEYS[key].n + 1);
    // 亮起来看得出：描边换成联动高亮色；块对角的格子换成细的正文色边（联动色和旁边跨样本格子的 --warn 一样）
    const want = await tokenColor(page, key === 'mask' ? '--text' : '--link-hl');
    await expect.poll(() => el.evaluate((r) => getComputedStyle(r).stroke), key).toBe(want);
  }
  let fig = await stepTo(page, 4, mobile);
  const pad = fig.locator('rect.ctx__slot--pad').first();
  await pad.scrollIntoViewIfNeeded();
  await point(pad, mobile);
  await expect(page.locator('[data-hl-on]')).toHaveCount(5); // 4 行各补到 8 的 padding，加上读数的一行
  await expect(fig.locator('.ctx__row-read[data-hl-on]')).toContainText('32 格，16 格是 padding');
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  for (const sel of ['rect.ctx__slot--d0', 'rect.ctx__slot--d1', 'rect.ctx__m--cross', '.ctx__s', '.ctx__head']) expect(await pe(fig.locator(sel).first()), sel).toBe('none');
  fig = await stepTo(page, 0, mobile);
  for (const sel of ['rect.ctx__msg', '.ctx__v', '.ctx__name']) expect(await pe(fig.locator(sel).first()), sel).toBe('none');
  fig = await stepTo(page, 3, mobile);
  for (const sel of ['rect.ctx__tok--content', 'rect.ctx__tok--bos', 'rect.ctx__labbox:not(.ctx__labbox--on)', '.ctx__lab']) expect(await pe(fig.locator(sel).first()), sel).toBe('none');
  // 格子里的字不接指针：点在角色头的字上，落到的是下面的格子
  const head = fig.locator('.ctx__cell[data-hl="header"] .ctx__v').first();
  await head.scrollIntoViewIfNeeded();
  const box = (await head.boundingBox())!;
  const hit = await page.evaluate(([x, y]) => document.elementFromPoint(x, y)?.getAttribute('class'), [box.x + box.width / 2, box.y + box.height / 2]);
  expect(hit).toBe('ctx__tok ctx__tok--header ctx__tok--system');
});

test('the code is the hand-written solution of the page, the page has six questions with one 手撕, and the glossary sends BOS and EOS here', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/sft-peft/chat_template.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def render(messages, add_generation_prompt=False):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(8); // 7 个 @step，加上第 1 步之前 render 的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(3);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(5);
  await expect(code).toContainText('def accumulate(micro_batches):');
  await expect(code).not.toContainText('def per_sample');
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  for (const [type, n] of [['概念', 3], ['对比', 1], ['计算', 1], ['手撕', 1]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="对比"] .qi__q')).toContainText(/^对照本页「图示」一节，/);
  await expect(page.locator('#interview .qi[data-type="对比"] .answer__body')).toContainText('在图上看。');
  await expect(page.locator('#interview .qi[data-qid="chattpl-average"] .answer__body')).toContainText('再平均是 2.5，不等于整批按 token 的 1.75。');
  const article = page.locator('.prose');
  for (const t of [
    'SFT 的目标和数据见「指令微调：SFT 在学什么」那一页，本页讲一条样本怎样变成 token、标签和掩码。',
    'RL 里按 token 还是按回答聚合 loss，见「token 级与序列级 loss 聚合」那一页。',
  ])
    await expect(article).toContainText(t);
  // 缩写表的 BOS、EOS 指向本页
  for (const id of ['#gl-bos', '#gl-eos']) {
    await expect(page.locator(id), id).toHaveCount(1);
    await expect(page.locator(`${id} .gl-pop__link`), id).toHaveCount(0); // 当前页就是详解
  }
  await expect(page.locator('#gl-bos .gl-pop__desc')).toContainText('放在一段输入最前面的特殊 token。');
});

test('the labels take the accent, the headers --text-2, the cross-sample cells --warn, the second sample --ok, and the lit mask a thin --text edge, in dark mode and again in light mode', async ({ page }) => {
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color' | 'strokeWidth') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  for (const scheme of ['dark', 'light'] as const) {
    // 主题在加载时定，所以换了配色要重新打开页面
    await page.emulateMedia({ colorScheme: scheme });
    let fig = await stepTo(page, 1);
    const accent = await tokenColor(page, '--accent');
    const text2 = await tokenColor(page, '--text-2');
    expect(await style(fig.locator('.ctx__cell[data-hl="header"] rect').first(), 'stroke'), scheme).toBe(text2);
    expect(await style(fig.locator('[data-v="tokens"]'), 'color'), scheme).toBe(accent);
    fig = await stepTo(page, 3);
    expect(await style(fig.locator('rect.ctx__tok--lab').first(), 'stroke'), scheme).toBe(accent);
    expect(await style(fig.locator('rect.ctx__labbox--on').first(), 'stroke'), scheme).toBe(accent);
    expect(await style(fig.locator('.ctx__lab--on').first(), 'fill'), scheme).toBe(accent);
    expect(await style(fig.locator('.ctx__lab:not(.ctx__lab--on)').first(), 'fill'), scheme).toBe(text2);
    fig = await stepTo(page, 4);
    expect(await style(fig.locator('rect.ctx__m--on').first(), 'fill'), scheme).toBe(accent);
    expect(await style(fig.locator('rect.ctx__m--cross').first(), 'stroke'), scheme).toBe(await tokenColor(page, '--warn'));
    expect(await style(fig.locator('rect.ctx__slot--d0').first(), 'stroke'), scheme).toBe(accent);
    expect(await style(fig.locator('rect.ctx__slot--d1').first(), 'stroke'), scheme).toBe(await tokenColor(page, '--ok'));
    expect(await style(fig.locator('rect.ctx__slot--pad').first(), 'stroke'), scheme).toBe(text2);
    // 点亮以后：--link-hl 就是 --warn，块对角的格子改成细的正文色边，和跨样本的格子分得开；padding 的框照常换成联动色
    const hl = await tokenColor(page, '--link-hl');
    expect(hl, scheme).toBe(await tokenColor(page, '--warn'));
    await fig.locator('.ctx__mask').evaluate((el) => el.setAttribute('data-hl-on', ''));
    const cell = fig.locator('rect.ctx__m--on').first();
    expect(await style(cell, 'stroke'), scheme).toBe(await tokenColor(page, '--text'));
    expect(await style(cell, 'strokeWidth'), scheme).toBe('0.6px');
    expect(await style(cell, 'fill'), scheme).toBe(accent);
    const pads = fig.locator('.ctx__pads').first(); // 每一行的 padding 各是一组
    await pads.evaluate((el) => el.setAttribute('data-hl-on', ''));
    expect(await style(pads.locator('rect.ctx__slot--pad').first(), 'stroke'), scheme).toBe(hl);
  }
});

test('the figure fits at every step, five pages point here and list it, and it is the second page of the module', async ({ page }) => {
  test.slow();
  const fig = await stepTo(page, 0);
  const next = fig.getByRole('button', { name: '下一步 →' });
  for (let s = 0; s < 5; s++) {
    if (s > 0) await next.click();
    await expectFiguresFit(page);
    // 字和框都在画板里（左右留 1.5、上下留 0.5 个单位：getBBox 的高度含字体的上下留白）
    const out = await fig.locator('.ctx svg').evaluate((svg: SVGSVGElement) => {
      const vb = svg.viewBox.baseVal;
      return [...svg.querySelectorAll<SVGGraphicsElement>('text, rect')]
        .filter((t) => {
          const b = t.getBBox();
          return b.x < vb.x + 1.5 || b.y < vb.y + 0.5 || b.x + b.width > vb.x + vb.width - 1.5 || b.y + b.height > vb.y + vb.height - 0.5;
        })
        .map((t) => t.textContent || t.getAttribute('class'));
    });
    expect(out, `step ${s + 1}`).toEqual([]);
  }
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['instruction-tuning', 'rl-env-interface', 'loss-aggregation', 'tool-use-rl', 'hybrid-thinking']);
  for (const [p, where, t] of [
    ['sft-peft/instruction-tuning/', '.prose', `对话数据怎样套上模板、只在回答上算损失、打包成训练样本，见${TITLE}。`],
    ['rl-gym/rl-env-interface/', '#interview .qi[data-qid="gymenv-mask"]', `SFT 的样本怎样按角色打标签，见${TITLE}。`],
    ['alignment-rl/loss-aggregation/', '.prose', `SFT 的损失也有按 token 和按样本两种平均，梯度累积时分母怎样数，见${TITLE}。`],
    ['rl-gym/tool-use-rl/', '#interview .qi[data-qid="toolrl-mask"]', `SFT 里只在助手写的 token 上算损失的做法（标签写 -100），见${TITLE}。`],
    ['reasoning/hybrid-thinking/', '#interview .qi[data-qid="hybrid-switch"]', `对话模板怎样标出角色、多轮的历史里放不放以前各轮的思考，见${TITLE}。`],
  ] as const) {
    await page.goto(p);
    await expect(page.locator(where), p).toContainText(t);
    await expect(page.locator('#related a[href$="sft-peft/chat-template/"]'), p).toHaveCount(1);
  }
  await page.goto('sft-peft/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 2)).toEqual(['instruction-tuning', 'chat-template']);
  await expect(page.locator('article[data-topic="chat-template"]')).toContainText('6 道面试题 · 含手撕');
});
```

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/chat-template.spec.ts`
Expected：`112 page(s) built`；`12 failed`（6 个测试 × 2 个项目，页面还不存在，停在 `scrollIntoViewIfNeeded` 上）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/sft-peft/chat-template.mdx`：

````markdown
---
title: 对话模板、loss mask 与 packing
module: sft-peft
order: 2
summary: 对话模型的训练样本是一组带角色的消息，对话模板把它渲染成 token，用特殊 token 标出角色和每条消息的结束，训练和推理要用同一个模板。SFT（监督微调）一般只在助手的回答上算损失，其余位置的标签写 -100，也就是 PyTorch 的 cross_entropy 默认跳过的值；助手的结束 token 要算，角色头不算。打包把几条样本装进一行、省掉 padding，但要用块对角的因果掩码，每条样本的位置编号从 0 重来，第一个 token 也不当作上一条样本的预测目标。按 token 平均和按样本平均给长短样本的分量不同，梯度累积时要除以整个 step 里有标签的 token 总数。
keyPoints:
  - '对话模板把消息列表渲染成 token，用特殊 token 标出角色和每条消息的结束，例如 Llama 3 的 `<|start_header_id|>`、`<|end_header_id|>` 和 `<|eot_id|>`。推理时模板在末尾补上助手的头，训练时不补；模板自带 BOS 时，渲染成文字以后再分词不能再加一个（transformers 的文档）'
  - '只在回答上算损失的做法是标签和 token 对齐，助手的内容和它的结束 token 是 token 自己，其余是 -100，PyTorch 的 `cross_entropy` 默认跳过它。`TRL` v1.20.0 对对话数据默认整段都算，`assistant_only_loss=True` 才只算助手的部分'
  - '打包按顺序把样本装进定长的行，省掉 padding。要用块对角的因果掩码，每条样本的位置编号从 0 重来，每条样本的第一个 token 不当作上一条的预测目标；Krell 等（2107.02027 v2）在 `BERT` 预训练上两项调整都不做时，loss 和准确率明显变差'
  - '按 token 平均时每个 token 分量相同，按样本平均时每条样本分量相同。梯度累积要把每个 micro-batch 的负对数概率之和除以整个 step 里有标签的 token 总数，各自平均再平均就不等于整批一起算；transformers 在 v4.46.0（2024 年 10 月）修了 Trainer 里的这个问题'
  - '提示要不要算损失没有定论。2405.14394 在 `Llama-2-7B` 等模型上把指令也算进损失（模板的 token 仍然不算），在指令长、回答短或样本少时很多情况下更好；Llama 3 的 SFT 掩掉提示 token 上的损失（2407.21783 §4.1.3）'
stats:
  - { value: "-100", label: "PyTorch 的 cross_entropy 默认跳过的标签值（ignore_index），SFT 用它标出不算损失的位置" }
  - { value: "50%", label: "Krell 等统计的维基百科预训练数据在长度 512 时 padding 占全部 token 的比例（2107.02027 v2 §1）" }
  - { value: "1.75 / 2.5", label: "本页计算题里的两条样本按 token 平均和按样本平均的损失" }
questions:
  - id: chattpl-template
    type: 概念
    q: 对话模板是什么？训练和推理为什么要用同一个模板，常见的对不上的地方有哪些？
    a: |
      - **模板。** 模板把（角色，内容）组成的消息列表变成一串 token，用控制 token 标出对话的结构。transformers 的文档（v5.27.1）说不同的模型可能用不同的格式和控制 token，即使是从同一个底座微调出来的，举的例子是同样来自 `Mistral-7B` 的 `Mistral-7B-Instruct-v0.1` 和 `Zephyr-7b-beta`。在 transformers 里模板是一段 Jinja 模板，存在分词器里。
      - **Llama 3 的例子。** Meta 的说明里，`<|begin_of_text|>` 相当于 BOS，`<|start_header_id|>` 和 `<|end_header_id|>` 夹着角色名，`<|eot_id|>` 是一条消息的结束。Llama 3.1 的说明说 `<|end_of_text|>` 只有基座模型会生成，调用工具时一条消息以 `<|eom_id|>` 结束。论文（2407.21783 §4.1.1）说头 token 标出每条消息从哪来、到哪去，结束 token 标出什么时候该换人说话。`LIMA`（2305.11206 §3）在每段话末尾加了一个专门的回合结束 token，作用和 EOS 一样是停止生成，又不和底座赋予 EOS 的含义混在一起。
      - **推理时补上助手的头。** `add_generation_prompt=True` 在末尾加上表示助手开始说话的 token，训练时设成 False（transformers 的文档）。Meta 的说明说模型要在提示末尾看到助手的头才开始写回答；transformers 的文档说不加的话，模型可能接着写用户的话，而不是回答它。
      - **常见的对不上。** 一是重复的特殊 token。模板已经带了 BOS，用 `tokenize=False` 渲染成文字以后再分词，分词器会再加一个，文档要求这时设 `add_special_tokens=False`，或者直接用 `tokenize=True`。二是空白，文档说训练时没有的空白可能伤性能。三是边界上的合并，提示和回答分开分词再拼，可能和整段一起分词不同；`TRL` v1.20.0 用两者的公共前缀找回答的起点，并警告这时训练用的上下文和推理时不一样。RL 的多轮 rollout 为什么不能拼成文字再分词，见「从 Gym 到 LLM 环境：reset / step、多轮交互与观测掩码」那一页。
      - **历史里的思考。** `Qwen3-8B` 的模型卡（2025 年 5 月）建议多轮对话的历史里只放最终输出、不放思考内容，随模型发布的模板就是这样渲染的；用这个模板渲染多轮的推理样本，最后一个用户问题之前各轮的思考就不在训练样本里。DeepSeek 接口文档的规则变过。2025 年 2 月的文档说前几轮的思考不拼进上下文，传回去会报错；2026 年 12 月的文档说请求带 `tools` 参数时要把以前各轮的思考都传回、拼进上下文，不带时传回也会被忽略。两种模式怎样训，见「思考 / 不思考混合模式与推理强度」那一页。
      - **追问：加了新的特殊 token，嵌入怎样初始化？** transformers 从 v4.46.0（2024 年 10 月）起，`resize_token_embeddings` 默认 `mean_resizing=True`，新加的行从旧嵌入的均值和协方差的正态分布里采，文档的理由是这样加 token 前后下一个 token 的分布之间的 KL 小。代码里协方差乘了 $10^{-9}$，新的行实际上就是旧嵌入的均值。v4.46.0 之前用模型的正态初始化，均值 0、标准差是配置里的 `initializer_range`。
  - id: chattpl-mask
    type: 概念
    q: 只在助手的回答上算损失是怎样实现的？哪些 token 要进标签？提示也算损失会怎样？
    a: |
      - **标签写 -100。** 标签和输入的 token 一样长，要训的位置是 token 自己，不算的位置写 -100。PyTorch 的 `cross_entropy` 的 `ignore_index` 默认就是 -100，这些位置不贡献梯度，`reduction='mean'` 时只对其余位置平均（PyTorch 2.16 的文档）。-100 是库的默认值，不是损失本身的规定。
      - **哪些进标签。** 助手的内容和它的结束 token 进，角色头不进，推理时它由模板补上。`TRL` v1.20.0 给 Llama 3.1 写的训练模板就是这样分的，助手的头留在 `{% generation %}` 块外面，内容和 `<|eot_id|>` 在里面。结束 token 不进标签，训练就从来没要求模型在回答末尾写出它。
      - **框架的默认值。** `TRL` v1.20.0 的 `assistant_only_loss` 默认是 False，对话数据默认整段都算损失；设成 True 要求模板里有 `{% generation %}` 和 `{% endgeneration %}`，`TRL` 的文档说大多数随模型发布的模板没有。transformers 的 `return_assistant_tokens_mask`（v4.43.0 起）也靠这个标记，模板里没有时只给一个警告，掩码全是 0。只有提示和回答两个字段的数据，`TRL` 的 `completion_only_loss` 默认只算回答。
      - **论文里。** Llama 3（2407.21783 §4.1.3）的 SFT 用标准的交叉熵、掩掉提示 token 上的损失，没有说角色头和结束 token 算不算。§4.1.4 在 DPO 里把头和结束 token 也掩掉，说这些 token 进损失可能让模型在结尾重复，或者突然写出结束 token；这是 DPO 的做法，不是 SFT 的。`LIMA` 只说用标准的监督损失，没有说提示掩不掩。
      - **提示也算会怎样。** 2405.14394（6 位作者）在 `Llama-2-7B`、`Llama-2-13B` 和 `OPT-6.7B` 上把指令也算进损失，模板的 token 仍然不算，作者叫它 instruction modelling。21 个基准上「很多情况下」更好，尤其是指令长、回答短，或者样本少的时候；最好的情况是 `Llama-2-7B` 在 `Less MMLU Chat` 上训练，`AlpacaEval` 1.0 的胜率从 4.42 到 9.78（表 1），绝对值都是个位数。在 `LIMA` 的 1,030 条上收益很小，`AlpacaEval` 1.0 从 33.06 降到 32.94。作者把收益归于减少了对指令数据的过拟合，也说不是要取代现在的做法。
      - **只算一部分。** 2401.13586（2 位作者，摘要）研究提示 token 的损失权重。在回答短的数据上，0.01 到 0.5 的小权重在选择题和短生成的基准上更好，接近 1 的权重在长生成的基准上更好。
      - **追问：RL 里怎样掩？** 多轮 rollout 里工具和环境返回的 token 不是策略写的，也要从 loss 里掩掉，见「从 Gym 到 LLM 环境：reset / step、多轮交互与观测掩码」那一页。检索结果和解释器输出的例子，见「工具调用 RL：Search-R1、ReTool 与检索结果的掩码」那一页。
  - id: chattpl-packing
    type: 概念
    q: 为什么要打包？打包以后为什么要换掩码、重置位置编号？
    a: |
      - **省掉 padding。** 一个 batch 里的样本补到同样长，短的样本后面全是 padding。Krell 等（2107.02027 v2，4 位作者）统计，常见的自然语言处理数据集里 padding 可以占到全部 token 的 50%，`BERT` 预训练用的维基百科数据在长度 512 时就是 50%（§1）。本页图里 4 条样本各补到 8 是 32 格里 16 格 padding，打包成 2 行就没有了。
      - **块对角的掩码。** 几条样本拼进一行，用普通的因果掩码时后面的样本能看到前面的样本。Krell 等直接在 softmax 之前用块对角的掩码，并说只加分隔 token 不够（§1、§3.2.2）。Llama 3（2407.21783 §3.2）预训练时也用掩码挡住同一条序列里不同文档之间的注意力，说在标准的预训练里影响有限，在很长序列的继续预训练里重要。
      - **位置编号。** Krell 等 §3.2.1 让位置编号每条样本从 0 重来，长 2 和长 3 的两条是 [0, 1, 0, 1, 2]。消融（图 4）里两项调整都不做时，loss 和准确率明显变差；只是不调位置编号时，准确率停在 71.8%，到不了目标的 72.1%。这是 `BERT` 预训练、Graphcore 的 `IPU` 上的结果。
      - **边界上的标签。** 每条样本的第一个 token 不当作上一条样本的预测目标。transformers 的 `DataCollatorWithFlattening` 把每条样本的第一个标签换成 `separator_id`（默认 -100），`TRL` v1.20.0 的 collator 把位置编号为 0 处的标签设成 -100。
      - **实现。** FlashAttention 2 的 `flash_attn_varlen_func`（v2.8.3）接受拼平的张量，形状是（token 总数，head 数，head 维度），再用长 batch_size + 1 的 `cu_seqlens` 标出每条样本的起止。Hugging Face 的博客（2024 年 8 月）用 `DataCollatorWithFlattening` 和它做 SFT，8 张 A100-80GB、`FLAN` 和 OrcaMath 各随机取 2 万条样本，`FLAN` 上三个模型的吞吐是原来的 2 倍，OrcaMath 上是 1.4 倍。它把同一个 mini-batch 拼平，优化的步数不变，验证 loss 和补齐时一样。`TRL` v1.20.0 打包默认用 `bfd`（best-fit decreasing，超长的截掉）；`wrapped` 把所有 token 接起来再切成定长的块，会切断样本、混进无关的样本，文档说这会伤性能。
  - id: chattpl-compare
    type: 对比
    q: 对照本页「图示」一节，一段两轮的对话从消息列表变成打包好的训练样本，五步各决定了什么？哪一步做错了，训练样本会怎样不同？
    a: |
      - **消息列表。** 决定有哪些角色和内容，图里是 5 条消息。系统提示被丢掉或者角色写错，训练时看到的对话就和推理时不一样。
      - **套上模板。** 决定 token 序列的样子，开头的 `<bos>`、每条消息的角色头和 `<eot>`，图里一共 23 个 token。模板和推理时用的不一样，或者特殊 token 多一个、少一个，推理时的输入就是训练时没见过的。训练样本的末尾不补助手的头。
      - **token 和角色。** 决定每个 token 属于哪条消息的哪个角色，图里 system 4 个、user 10 个、assistant 8 个。后面的标签全按这一列来，角色记错，标签就跟着错。
      - **标签。** 决定哪些位置算损失，图里 23 个位置里 6 个有标签（26%），其余 17 个是 -100。提示也算了，模型也在学写用户的话；`<eot>` 没进标签，训练就没要求模型在回答末尾写出它；角色头进了标签，模型在学写推理时由模板补上的 token。
      - **打包。** 决定几条样本怎样共用一行。各补到 8 是 32 格里 16 格 padding，打包成 2 行就没有 padding；块对角掩码让第 1 行只留 21 格，普通的因果掩码多放 15 格跨样本的；位置编号是 0 1 2 3 4 0 1 2。掩码和位置编号只做对一个，打包以后每个位置的输出就可能和单独算时不同。
      - **在图上看。** 第 4 步主色的小框是有标签的位置，两轮助手的回答各 3 个，角色头下面是 -100。第 5 步上面 4 行是各补到 8，虚线框是 padding，下面 2 行是打包以后的行；右边主色的格子是块对角掩码留下的，警示色虚线的格子是普通的因果掩码会多放进来的，最下面一行是重置以后的位置编号。
  - id: chattpl-average
    type: 计算
    q: 一个 batch 有两条样本，A 有 3 个有标签的 token，负对数概率都是 1；B 有 1 个，负对数概率是 4。按 token 平均和按样本平均的损失各是多少？两条放进两个 micro-batch 做梯度累积，怎样算才和整批一起算一样？
    a: |
      - **按 token。** $(1 + 1 + 1 + 4) / 4 = 1.75$，每个 token 的权重都是 $1/4$。
      - **按样本。** A 的平均是 1，B 的是 4，$(1 + 4) / 2 = 2.5$。A 的每个 token 权重是 $1/6$，B 的那个是 $1/2$，短样本里的 token 分得多。
      - **梯度累积。** A、B 各一个 micro-batch，各自平均得 1 和 4，再平均是 2.5，不等于整批按 token 的 1.75。要在 step 开始前数好有标签的 token 总数 4，每个 micro-batch 的和除以它，$3/4 + 4/4 = 1.75$。
      - **2024 年的问题。** Unsloth（2024 年 10 月 15 日）和 Hugging Face（10 月 16 日）的博客指出，transformers 的 Trainer 打开梯度累积时，loss 和不累积时对不上。正确的做法是整个 step 的损失之和除以这些 batch 里不是 padding 的 token 总数，和各个 batch 的平均再平均不同。修复随 v4.46.0（2024 年 10 月 24 日）发布，Trainer 先数出整个 step 的 `num_items_in_batch`；模型不接受这个参数、自己写的损失又不用它时，仍然是每个 micro-batch 各自平均。
      - **哪种平均。** SFT 用哪种平均没有统一的规定，按 token 平均时长样本整体分得多，按样本平均时每条样本一样重。RL 里同样的问题，见「token 级与序列级 loss 聚合」那一页。
  - id: chattpl-code
    type: 手撕
    q: 用 PyTorch 写对话模板的渲染 `render`、只给助手打标签的 `build_labels`、按顺序打包并重置位置编号的 `pack`、块对角的因果掩码 `block_causal_mask`，以及按 token 和按样本平均的 `sft_loss` 和梯度累积的 `accumulate`。
    a: |
      ```python
      IGNORE = -100

      def render(messages, add_generation_prompt=False):
          tokens, roles, parts = [BOS], [None], ['bos']
          for m in messages:
              body = m['content'].split()
              tokens += [HEADER[m['role']], *body, EOT]
              roles += [m['role']] * (len(body) + 2)
              parts += ['header'] + ['content'] * len(body) + ['eot']
          if add_generation_prompt:
              tokens, roles = tokens + [HEADER['assistant']], roles + ['assistant']
              parts = parts + ['header']
          return tokens, roles, parts

      def build_labels(ids, roles, parts, train_roles=('assistant',)):
          return [i if r in train_roles and p != 'header' else IGNORE
                  for i, r, p in zip(ids, roles, parts)]

      def pack(samples, max_len):
          rows, cur, used = [], [], 0
          for ids, labels in samples:
              if used + len(ids) > max_len:
                  rows.append(cur)
                  cur, used = [], 0
              cur.append((ids, labels))
              used += len(ids)
          rows.append(cur)
          return [dict(input_ids=[t for s, _ in row for t in s],
                       labels=[y for _, lab in row for y in [IGNORE] + lab[1:]],
                       position_ids=[p for s, _ in row for p in range(len(s))],
                       lengths=[len(s) for s, _ in row]) for row in rows]

      def block_causal_mask(lengths):
          doc = torch.cat([torch.full((n,), d) for d, n in enumerate(lengths)])
          i = torch.arange(len(doc))
          return (doc[:, None] == doc[None, :]) & (i[None, :] <= i[:, None])

      def token_nll(logits, labels):
          y = labels[1:]
          keep = y != IGNORE
          logp = logits[:-1].log_softmax(-1)
          return -logp.gather(-1, y.clamp_min(0)[:, None])[:, 0] * keep, keep

      def sft_loss(parts, reduction='token'):
          if reduction == 'token':
              return sum(n.sum() for n, _ in parts) / sum(k.sum() for _, k in parts)
          return sum(n.sum() / k.sum() for n, k in parts) / len(parts)

      def accumulate(micro_batches):
          total = sum(k.sum() for mb in micro_batches for _, k in mb)
          return [sum(n.sum() for n, _ in mb) / total for mb in micro_batches]
      ```

      - **标签。** 角色头不进标签，`<eot>` 进；`train_roles` 加上 `'user'`，用户的内容也进标签。
      - **打包。** 放不下就开新的一行，样本不拆；每条样本的第一个标签换成 `IGNORE`，位置编号从 0 重来。
      - **错一位。** 第 $t$ 个位置的输出预测第 $t + 1$ 个标签，所以 `token_nll` 去掉 logits 的最后一个位置和标签的第一个位置。`clamp_min(0)` 只是让 `gather` 不越界，被跳过的位置再乘上 `keep` 清零。
      - **分母。** 梯度累积时每个 micro-batch 除以整个 step 的 token 总数，几个损失加起来、梯度累加起来都和整批一起算一样。
      - **怎么测。** 用一个学到位置嵌入的单层注意力小模型（float64），打包的一行和两条样本单独算，每个位置的 logits 一样，换成普通的因果掩码或者不重置位置编号就不一样；打包以后损失之和等于各条单独算的和；按 token 平均和 `cross_entropy(ignore_index=-100)` 一样；计算题的 1.75 和 2.5；两个 micro-batch 累加的梯度和整批一起反传的一样。
related: [instruction-tuning, rl-env-interface, loss-aggregation, tool-use-rl, hybrid-thinking]
papers:
  - { title: "Efficient Sequence Packing without Cross-contamination: Accelerating Large Language Models without Impacting Performance", arxiv: "2107.02027", year: 2021 }
  - { title: "LIMA: Less Is More for Alignment", arxiv: "2305.11206", year: 2023 }
  - { title: "Instruction Fine-Tuning: Does Prompt Loss Matter?", arxiv: "2401.13586", year: 2024 }
  - { title: "Instruction Tuning With Loss Over Instructions", arxiv: "2405.14394", year: 2024 }
  - { title: "The Llama 3 Herd of Models", arxiv: "2407.21783", year: 2024 }
  - { title: "Meta Llama 3: model card and prompt formats", url: "https://www.llama.com/docs/model-cards-and-prompt-formats/meta-llama-3/", year: 2024 }
  - { title: "Llama 3.1: model card and prompt formats", url: "https://www.llama.com/docs/model-cards-and-prompt-formats/llama3_1/", year: 2024 }
  - { title: "Improving Hugging Face Training Efficiency Through Packing with Flash Attention 2", url: "https://huggingface.co/blog/packing-with-FA2", year: 2024 }
  - { title: "Bugs in LLM Training - Gradient Accumulation Fix (Unsloth)", url: "https://unsloth.ai/blog/gradient", year: 2024 }
  - { title: "Fixing Gradient Accumulation", url: "https://huggingface.co/blog/gradient_accumulation", year: 2024 }
  - { title: "FlashAttention v2.8.3: flash_attn_interface.py", url: "https://github.com/Dao-AILab/flash-attention/blob/v2.8.3/flash_attn/flash_attn_interface.py", year: 2025 }
  - { title: "Qwen3-8B model card", url: "https://huggingface.co/Qwen/Qwen3-8B", year: 2025 }
  - { title: "CrossEntropyLoss (PyTorch 2.16 documentation)", url: "https://docs.pytorch.org/docs/2.16/generated/torch.nn.CrossEntropyLoss.html", year: 2026 }
  - { title: "Chat templates (Transformers v5.27 documentation)", url: "https://huggingface.co/docs/transformers/v5.27.0/en/chat_templating", year: 2026 }
  - { title: "SFT Trainer (TRL v1.20.0 documentation)", url: "https://huggingface.co/docs/trl/v1.20.0/en/sft_trainer", year: 2026 }
  - { title: "Thinking Mode (DeepSeek API documentation)", url: "https://api-docs.deepseek.com/guides/thinking_mode/", year: 2026 }
reviewed: false
updated: 2026-12-20
---
import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import ChatTemplateStepper from '@/components/viz/ChatTemplateStepper';

## 直觉

对话模型的一条训练样本是一组带角色的消息，系统提示、用户和助手轮流说话。训练之前，对话模板（chat template）把它渲染成一串 token：开头一般是一个 BOS（Beginning of Sequence，序列开始）token，每条消息前面加一个角色头，后面加一个结束 token。预训练用 EOS（End of Sequence，序列结束）标出一段文本的结尾，对话模型常另用一个结束一轮的 token。不同的模型模板不同，同一个模型训练和推理要用同一个模板。

SFT（Supervised Fine-Tuning，监督微调）一般只在助手的回答上算损失。做法是给每个位置一个标签，助手写的 token 的标签是它自己，其余位置写 -100，这是 PyTorch 的 `cross_entropy` 默认跳过的值。样本长短不一，补到同样长会浪费很多 padding；打包（packing）把几条样本装进一行，这时要用块对角的掩码，每条样本的位置编号从 0 重来，样本之间才互不干扰。损失按 token 平均还是按样本平均，长短样本的分量不一样；梯度累积时，分母要用整个 step 里有标签的 token 数。

<mark>模板决定模型看到什么，标签决定模型学什么，掩码和位置编号决定打包以后每条样本是不是还和单独算一样。三者任何一处和推理时对不上，模型训练时看到的就不是推理时的输入。</mark>

SFT 的目标和数据见「指令微调：SFT 在学什么」那一页，本页讲一条样本怎样变成 token、标签和掩码。RL 的多轮 rollout 里，工具和环境返回的 token 也要从 loss 里掩掉，见「从 Gym 到 LLM 环境：reset / step、多轮交互与观测掩码」那一页；RL 里按 token 还是按回答聚合 loss，见「token 级与序列级 loss 聚合」那一页。

## 图示

<ChatTemplateStepper client:visible />

图里是一段两轮的对话，系统提示是「简短 回答」，用户先问法国的首都，再问德国的。第 1 步是消息列表；第 2 步套上模板，开头一个 `<bos>`，每条消息是角色头、内容和 `<eot>`；第 3 步按角色给 token 上色；第 4 步是标签，只有助手的内容和它的 `<eot>` 有标签，其余是 -100；第 5 步把 4 条长度不同的样本打包，画出第 1 行的块对角掩码和位置编号。

示意：模板是本页编的，不是哪个模型的；内容按空格切成 token，不是真的分词器；第 5 步的 4 条样本只有长度，也是编的。

## 推导

**记号。** 一条样本渲染成 token $s_1, \dots, s_n$。$x$ 是助手这一轮回答之前的全部内容，$y$ 是要训的回答（助手的内容和它的结束 token）。$m_t = 1$ 表示 $s_t$ 有标签、属于 $y$，否则 $m_t = 0$，标签写 -100。$\pi_\theta$ 是正在训的模型，$s_{<t}$ 是 $s_t$ 前面的 token，$\ell_t = -\log\pi_\theta(s_t \mid s_{<t})$ 是第 $t$ 个 token 的负对数概率，$\mathcal L$ 是损失。一个 batch 有 $N$ 条样本，第 $i$ 条的 $m_t$、$\ell_t$ 写作 $m_{i,t}$、$\ell_{i,t}$，它有 $M_i = \sum_t m_{i,t}$ 个有标签的 token，负对数概率之和是 $S_i = \sum_t m_{i,t}\,\ell_{i,t}$。梯度累积时一个 step 分成 $K$ 个 micro-batch，第 $k$ 个的负对数概率之和与有标签的 token 数记作 $S^{(k)}$、$M^{(k)}$。

**只在回答上算。** 一条样本的损失是

$$
\mathcal L = \frac{\sum_t m_t\,\ell_t}{\sum_t m_t}
$$

多轮对话里每一轮助手的回答都可以有标签，图里两轮各有 3 个。第 $t$ 个位置的输出预测第 $t + 1$ 个 token，所以实现时 logits 去掉最后一个位置，标签去掉第一个位置。

**两种平均。** 一个 batch 的损失按 token 平均是

$$
\mathcal L_\text{token} = \frac{\sum_i S_i}{\sum_i M_i}
$$

按样本平均是

$$
\mathcal L_\text{sample} = \frac{1}{N}\sum_i \frac{S_i}{M_i}
$$

按 token 平均时每个 token 的权重都是 $1/\sum_i M_i$，长样本整体分得多；按样本平均时第 $i$ 条的每个 token 权重是 $1/(N M_i)$，短样本里的每个 token 分得多。PyTorch 的 `cross_entropy` 在 `reduction='mean'` 时对没被跳过的位置平均，把整个 batch 放进一次调用，就是按 token 平均。

**梯度累积。** 一个 step 分成 $K$ 个 micro-batch，和整批一起算一样的损失是

$$
\mathcal L = \sum_{k=1}^{K} \frac{S^{(k)}}{\sum_j M^{(j)}}
$$

每个 micro-batch 先各自平均再平均，得到的是 $\frac1K\sum_k S^{(k)}/M^{(k)}$，只有各个 $M^{(k)}$ 相同时才和上式相等。所以分母要在 step 开始前数好。

**打包为什么和单独算一样。** 第 $t$ 个位置的输出只取决于它能看到的 token 和它们的位置编号。块对角的掩码让每个位置只看自己这条样本里不在它后面的 token，位置编号每条样本从 0 重来，于是每个位置看到的内容和位置都和这条样本单独算时一样，输出也一样（本页「手撕」一节的测试在一个小模型上逐个位置对比）。普通的因果掩码让后面的样本看到前面的样本。位置编号不重置时，用学到的绝对位置嵌入的模型（Krell 等的 `BERT`，测试里的小模型）看到的位置就和单独算时不同；RoPE 的注意力分数只取决于两个位置之差，块对角掩码下整条样本的位置一起平移不改变结果。Hugging Face 的拼平做法（2024 年 8 月的博客）要模型接受 `position_ids`，再把它传给 FlashAttention 2；`TRL` v1.20.0 的源码注释说，collator 不给每条样本自己的位置编号，样本之间就会互相看到。

<Callout type="warn">
`TRL` v1.20.0 的 `assistant_only_loss` 默认是 False，对话数据默认整段都算损失，用之前要确认模板支持只算助手的部分。Hugging Face 博客里 2 倍吞吐的「打包」是把同一个 mini-batch 拼平，优化的步数不变，和把样本装进更少的行不是一回事。
</Callout>

## 手撕

CPU 上的 PyTorch：`render` 把消息渲染成 token，`build_labels` 只给要训的角色打标签，`pack` 按顺序装行、重置位置编号，`block_causal_mask` 是块对角的因果掩码，`token_nll` 算每个位置的负对数概率，`sft_loss` 按 token 或按样本平均，`accumulate` 给出梯度累积时每个 micro-batch 的损失。`IGNORE`（-100）、`BOS`、`EOT` 和三个角色头 `HEADER` 是文件开头定义的常量，测试里把打包的一行拆回各条样本的 `per_sample` 也在同一个文件里，不在下面显示的部分。测试在一个用学到的位置嵌入的单层注意力小模型上检查，打包以后每个位置的输出和单独算时一样。

<AnnotatedCode src="sft-peft/chat_template.py" region="main" />
````

- [ ] **Step 9: 缩写表、五页指过来、README**

`src/data/glossary.ts`，`WSD` 一条后面加上 `BOS`、`EOS`（11c 加的 `WSD`，执行前要复核）：

原文：

```ts
      topic: 'mid-training-annealing',
    },
  ],
```

改成：

```ts
      topic: 'mid-training-annealing',
    },
    {
      term: 'BOS',
      full: 'Beginning of Sequence',
      zh: '序列开始',
      desc: '放在一段输入最前面的特殊 token。对话模板常自带它，模板渲染成文字以后再分词，分词器可能再加一个。',
      topic: 'chat-template',
    },
    {
      term: 'EOS',
      full: 'End of Sequence',
      zh: '序列结束',
      desc: '标出一段文本结束的特殊 token，推理时模型写出它就停止生成。对话模型常另用一个结束一轮的 token。',
      topic: 'chat-template',
    },
  ],
```

`src/content/topics/sft-peft/instruction-tuning.mdx`，「直觉」一节最后一段，讲 mid-training 的一句后面：

原文：

```markdown
见「Mid-training 与退火：最后阶段喂什么数据」那一页。指令遵循的评测
```

改成：

```markdown
见「Mid-training 与退火：最后阶段喂什么数据」那一页。对话数据怎样套上模板、只在回答上算损失、打包成训练样本，见「对话模板、loss mask 与 packing」那一页。指令遵循的评测
```

`src/content/topics/sft-peft/instruction-tuning.mdx`，`related`：

原文：

```yaml
related: [mid-training-annealing]
```

改成：

```yaml
related: [chat-template, mid-training-annealing]
```

`tests/e2e/instruction-tuning.spec.ts`，最后一个测试里 `related` 的断言：

原文：

```ts
  expect(related).toEqual(['mid-training-annealing']);
```

改成：

```ts
  expect(related).toEqual(['chat-template', 'mid-training-annealing']);
```

`src/content/topics/rl-gym/rl-env-interface.mdx`，`gymenv-mask` 的「容易错的地方」一条末尾：

原文：

```markdown
模板替环境写的部分不进。
```

改成：

```markdown
模板替环境写的部分不进。SFT 的样本怎样按角色打标签，见「对话模板、loss mask 与 packing」那一页。
```

`src/content/topics/rl-gym/rl-env-interface.mdx`，`related`：

原文：

```yaml
related: [mdp-bellman, code-env-hacking, tool-use-rl, multi-turn-credit]
```

改成：

```yaml
related: [mdp-bellman, code-env-hacking, tool-use-rl, multi-turn-credit, chat-template]
```

`src/content/topics/alignment-rl/loss-aggregation.mdx`，「直觉」一节讲 GSPO 的一段后面，另起一段：

原文：

```markdown
还有一种「序列级」容易混淆：GSPO 的序列级说的是概率比，不是聚合方式，见「GRPO 变体：RLOO / Dr. GRPO / DAPO / GSPO / CISPO」那一页。
```

改成：

```markdown
还有一种「序列级」容易混淆：GSPO 的序列级说的是概率比，不是聚合方式，见「GRPO 变体：RLOO / Dr. GRPO / DAPO / GSPO / CISPO」那一页。

SFT 的损失也有按 token 和按样本两种平均，梯度累积时分母怎样数，见「对话模板、loss mask 与 packing」那一页。
```

`src/content/topics/alignment-rl/loss-aggregation.mdx`，`related`：

原文：

```yaml
related: [grpo-variants, rl-scaling, overthinking, policy-gradient]
```

改成：

```yaml
related: [grpo-variants, rl-scaling, overthinking, policy-gradient, chat-template]
```

`src/content/topics/rl-gym/tool-use-rl.mdx`，`toolrl-mask` 的「一般的道理」一条末尾：

原文：

```markdown
细节、容易错的地方和 Search-R1 掩与不掩的对比，见「从 Gym 到 LLM 环境：reset / step、多轮交互与观测掩码」那一页。
```

改成：

```markdown
细节、容易错的地方和 Search-R1 掩与不掩的对比，见「从 Gym 到 LLM 环境：reset / step、多轮交互与观测掩码」那一页。SFT 里只在助手写的 token 上算损失的做法（标签写 -100），见「对话模板、loss mask 与 packing」那一页。
```

`src/content/topics/rl-gym/tool-use-rl.mdx`，`related`：

原文：

```yaml
related: [rl-env-interface, multi-turn-credit, env-scaling]
```

改成：

```yaml
related: [rl-env-interface, multi-turn-credit, env-scaling, chat-template]
```

`src/content/topics/reasoning/hybrid-thinking.mdx`，`hybrid-switch` 讲 `/think`、`/no_think` 的一条末尾：

原文：

```markdown
开发者也可以直接在模板里接上一个空思考块，让模型不思考。
```

改成：

```markdown
开发者也可以直接在模板里接上一个空思考块，让模型不思考。对话模板怎样标出角色、多轮的历史里放不放以前各轮的思考，见「对话模板、loss mask 与 packing」那一页。
```

`src/content/topics/reasoning/hybrid-thinking.mdx`，`related`：

原文：

```yaml
related: [r1-style-rl, thinking-budget, overthinking]
```

改成：

```yaml
related: [r1-style-rl, thinking-budget, overthinking, chat-template]
```

`README.md`，「手撕代码」一节的解法列表，`coding/mlp_backprop.py` 前面：

原文：

```markdown
、`coding/mlp_backprop.py`（NumPy，测试里有中心差分的梯度检查）。
```

改成：

```markdown
、`sft-peft/chat_template.py`（PyTorch CPU；示意的对话模板的渲染（`<bos>`、角色头、内容、`<eot>`），只给助手的内容和 `<eot>` 打标签，按顺序打包、重置位置编号、每条样本的第一个标签换成 -100，块对角的因果掩码，每个位置的负对数概率，按 token 和按样本平均，以及梯度累积时每个 micro-batch 的损失。测试核对渲染出的 23 个 token 和各角色的个数、有标签的位置和 -100、打包的行和位置编号、掩码的 21 格和多放的 15 格，在一个学到位置嵌入的单层注意力小模型（float64）上核对打包的一行和单独算的每个位置一样、换成普通的因果掩码或不重置位置编号就不一样、打包以后没有跨样本的损失项、按 token 平均和 `cross_entropy(ignore_index=-100)` 一样，以及本页计算题的 1.75 和 2.5、梯度累积和整批一起反传的梯度一样）、`coding/mlp_backprop.py`（NumPy，测试里有中心差分的梯度检查）。
```

- [ ] **Step 10: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/chat-template.spec.ts tests/e2e/instruction-tuning.spec.ts tests/e2e/rl-env-interface.spec.ts tests/e2e/loss-aggregation.spec.ts tests/e2e/tool-use-rl.spec.ts tests/e2e/hybrid-thinking.spec.ts tests/e2e/quiz-bank.spec.ts`
Expected：`113 page(s) built`；`80 passed`（本页 6 个测试 × 2 个项目，其余六个 spec 照旧通过）。

E2E 也要抓得住典型的错误。每次只做一处修改，`npm run build` 后跑 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/chat-template.spec.ts`，看到失败后恢复（先 `cp` 到 `.superpowers/sdd/12a-logs/bak/`，看完 `cp` 回来，再 `cmp`）；最后一条改完恢复以后再 `npm run build` 一次：

- `.viz-svg .ctx__slot--pad { pointer-events: visible; }` 改成 `.viz-svg .ctx__slot--pad { }`（`src/styles/viz.css`，padding 的框中间指不中）：`2 failed`
- `position_ids += list(range(len(ids)))  # @hl:pos` 改成 `position_ids += list(range(len(ids)))`（`solutions/sft-peft/chat_template.py`，位置编号那一行没挂 key）：`6 failed`
- `.ctx__labbox--on { fill: color-mix(in srgb, var(--accent) 12%, transparent); stroke: var(--accent);` 改成 `.ctx__labbox--on { fill: color-mix(in srgb, var(--accent) 12%, transparent); stroke: var(--ok);`（`src/styles/viz.css`，有标签的小框换了颜色）：`2 failed`
- `.ctx__m--cross { fill: none; stroke: var(--warn);` 改成 `.ctx__m--cross { fill: none; stroke: var(--accent);`（`src/styles/viz.css`，跨样本的格子不是警示色）：`2 failed`
- `<AnnotatedCode src="sft-peft/chat_template.py" region="main" />` 改成 `<AnnotatedCode src="sft-peft/chat_template.py" />`（`src/content/topics/sft-peft/chat-template.mdx`，显示了整个文件）：`2 failed`
- `- **在图上看。** 第 4 步` 改成 `- **图上。** 第 4 步`（`src/content/topics/sft-peft/chat-template.mdx`，对比题没有「在图上看」）：`2 failed`
- `related: [instruction-tuning, rl-env-interface, loss-aggregation, tool-use-rl, hybrid-thinking]` 改成 `related: [rl-env-interface, instruction-tuning, loss-aggregation, tool-use-rl, hybrid-thinking]`（`src/content/topics/sft-peft/chat-template.mdx`，相关链接的顺序）：`2 failed`
- `让模型不思考。对话模板怎样标出角色、多轮的历史里放不放以前各轮的思考，见「对话模板、loss mask 与 packing」那一页。` 改成 `让模型不思考。`（`src/content/topics/reasoning/hybrid-thinking.mdx`，hybrid-thinking 没指过来）：`2 failed`
- `desc: '放在一段输入最前面的特殊 token。` 改成 `desc: '放在一段输入最前面的 token。`（`src/data/glossary.ts`，缩写表的 BOS 说明）：`2 failed`
- `.viz-svg .ctx__mask[data-hl-on] .ctx__m--on { stroke: var(--text); stroke-width: 0.6px; }` 改成 ``（`src/styles/viz.css`，点亮的块对角格子又是联动色，和旁边警示色的跨样本格子连成一片）：`4 failed`

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  131 passed (131)`、`Tests  1192 passed (1192)`（本任务没有单元测试）；pytest `1026 passed`（多了 `test_chat_template.py` 的 8 个）；`113 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（没有这个 venv 就跳过）
Expected：`1026 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test`
Expected：0 failed，`1560 passed`、`12 skipped`（本页的 spec 6 × 2 个，`samples.spec.ts` 按知识点数多 2 个）。跑完 `lsof -nP -iTCP:4397 -sTCP:LISTEN` 没有输出。

Run: `command grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 161、对比 95、计算 84、开放 99、手撕 75，共 514 题。

Run: `python3 -c 'import re;s=open("dist/index.html",encoding="utf-8").read();t=re.sub(r"<[^>]+>"," ",s);t=re.sub(r"\s+"," ",t);[print(m) for m in re.findall(r"(SFT 与 PEFT|手撕代码|预训练) (\d+ 个知识点 · \d+ 题|待补充)",t)]'`
Expected：`('预训练', '11 个知识点 · 60 题')`、`('SFT 与 PEFT', '2 个知识点 · 11 题')`、`('手撕代码', '89 个知识点 · 80 题')`。

Run: `command grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少" src/content/topics/sft-peft solutions/sft-peft`
Expected：没有输出。

`repeat_interleave` 只能出现在 attention-variants 的一道题里（`quiz-bank.spec.ts` 用它查题库的搜索），本页的代码用 `torch.cat` 和 `torch.full` 给每个位置标上样本号：

Run: `command grep -rln "repeat_interleave" src/content/topics`
Expected：只有 `src/content/topics/transformer/attention-variants.mdx`。

本页按 id 引用的论文都在 `papers` 里、`papers` 里的 arXiv 条目按 id 排好序，2026 年 6 月以后的 id 只出现在答案里：

```bash
f=src/content/topics/sft-peft/chat-template.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
```

Expected：`chat-template.mdx [] [] True` 和 `[]`。没有 arXiv 号的文档和博客用 `url`，`papers` 按年份排。

每句话最多一个全角冒号：

Run: `python3 .superpowers/sdd/10c-logs/colons.py src/content/topics/sft-peft/chat-template.mdx src/content/topics/sft-peft/instruction-tuning.mdx src/content/topics/rl-gym/rl-env-interface.mdx src/content/topics/rl-gym/tool-use-rl.mdx`
Expected：没有输出。loss-aggregation 原来就有两句（讲 GSPO 的一句、「手撕」一节讲测试的一句）各有两个以上的全角冒号，hybrid-thinking 原来有五句，本计划加的句子不在里面，这两页不在上面的命令里。

- [ ] **Step 12: 量表格、公式和代码块**

起预览：`npx astro preview --port 4399 --host 127.0.0.1`（它自己转到后台，记下打印的 PID）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs sft-peft/chat-template/ sft-peft/instruction-tuning/ rl-gym/rl-env-interface/ alignment-rl/loss-aggregation/ rl-gym/tool-use-rl/ reasoning/hybrid-thinking/; done`
Expected：两种配色一样。本页 `tables=[] displays=4 cut=0 minDisplaySlack=593 pageOverflow=0`，390 下 `pageOverflow=0 scrollingDisplays=0`。改到的五页 1280 下都是 `cut=0`、`pageOverflow=0`（instruction-tuning 的表余 55px、tool-use-rl 85px、hybrid-thinking 210px），390 下都是 `scrollingDisplays=0`。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs sft-peft/chat-template/ sft-peft/instruction-tuning/ rl-gym/rl-env-interface/ alignment-rl/loss-aggregation/ rl-gym/tool-use-rl/ reasoning/hybrid-thinking/ sft-peft/`
Expected：1280 下除 loss-aggregation 以外每一页都是 `scrollingPre=[] scrollingAc=[]`。loss-aggregation 的代码块原来就在 1280 下横向滚动 48px（`scrollingAc=[{"i":0,"over":48}]`，第 5 批写的），本计划只加一句正文，不动它的代码。规划时 `pack` 和 `block_causal_mask` 的守卫第一版各写成一行（最长 99 列），本页的代码块在 1280 下滚动 52px，拆短到 89 列以内以后是 0。390 下代码块在自己的框里横向滚动，不算问题。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/12a-logs/slack390.mjs sft-peft/chat-template/`（390、展开全部答案，量每个公式右边还剩多少）
Expected：`displays=4 min390=183`，没有 `LOW` 行。

Run: `STEPS=5 ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/12a-logs/svgfit.mjs figure.viz-stepper sft-peft/chat-template/`（Stepper 的五步各量一次：字都在画板里、互不重叠，读数和说明不超出 figure 的右边）
Expected：1280 和 390 下五步都是 `pageOverflow=0`，没有 `OUT`、`OVERLAP`、`READ-OUT`；`svgWidth` 在 1280 下是 704、390 下是 294；五步的 `texts` 依次是 10、51、51、51、66。

量完按 PID 停掉预览，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 人工看一遍**

1280 和 390、亮色和暗色各看一遍：Stepper 五步的格子、字和读数都在框里，第 2 步的角色头和 `<eot>` 是虚线框，第 3 步三种角色的底色分得开，第 4 步主色的小框正好是两轮助手的内容和 `<eot>`，第 5 步警示色的虚线格子在两个样本之间；悬停（触屏上点）代码里挂了 key 的五行，图里对应的部分和读数一起亮；指着 padding 的虚线框，「各补到 8」那一行读数亮。缩写弹窗里 `BOS`、`EOS` 没有「详解」链接（当前页就是详解），instruction-tuning 页「直觉」最后一段的标题能点到本页。

- [ ] **Step 14: 提交**

```bash
git add solutions/sft-peft/chat_template.py solutions/sft-peft/test_chat_template.py src/content/topics/sft-peft/chat-template.mdx tests/e2e/chat-template.spec.ts src/data/glossary.ts src/content/topics/sft-peft/instruction-tuning.mdx tests/e2e/instruction-tuning.spec.ts src/content/topics/rl-gym/rl-env-interface.mdx src/content/topics/alignment-rl/loss-aggregation.mdx src/content/topics/rl-gym/tool-use-rl.mdx src/content/topics/reasoning/hybrid-thinking.mdx README.md
git commit -m "feat: chat-template topic, the second page of the sft-peft module, with what a chat template is (the messages rendered with role headers and an end-of-turn token, Llama 3's <|start_header_id|>, <|end_header_id|> and <|eot_id|>, LIMA's end-of-turn token, the assistant header appended at inference and not in training, a second BOS when the rendered text is tokenised again, whitespace and the merges at the prompt-response boundary with TRL's common-prefix warning, Qwen3-8B's template leaving earlier thinking out of the history and DeepSeek's dated API rules, mean_resizing for new tokens), the response-only loss (labels at -100, the PyTorch default ignore_index, the assistant content and its end-of-turn token labelled and the header not, TRL v1.20.0's assistant_only_loss off by default and the generation blocks it needs, Llama 3's masked prompt tokens in SFT and its DPO masking kept apart, 2405.14394's loss over instructions on Llama-2-7B, Llama-2-13B and OPT-6.7B, at best 4.42 to 9.78 on AlpacaEval 1.0 and 33.06 to 32.94 on LIMA's 1,030 examples, 2401.13586's prompt-loss weights from its abstract), packing (Krell et al.'s 50% padding on Wikipedia at length 512, the block-diagonal causal mask and position ids restarting at 0 for each sample, their ablation on BERT, the first label of each sample set to -100, Llama 3's document masks, flash_attn_varlen_func's cu_seqlens, the Hugging Face blog's flattened mini-batches with the same number of steps, TRL's bfd and wrapped), the token and sample averages, 1.75 and 2.5 in the calculation question, and gradient accumulation divided by the labelled tokens of the whole step as fixed in transformers v4.46.0; a text comparison question that walks the five steps of the ChatTemplateStepper; in CPU PyTorch render, build_labels, pack, block_causal_mask, token_nll, sft_loss and accumulate, tested on both Pythons with a one-layer attention model in float64 whose packed row matches each sample alone and differs under a plain causal mask or without the position reset, no loss term across the boundary, cross_entropy with ignore_index, 1.75 and 2.5, the accumulated gradient equal to the full batch's and a max_len of 1 accepted, and E2E, with the lit mask checked in both colour schemes; BOS and EOS are registered in the glossary, and instruction-tuning, rl-env-interface, loss-aggregation, tool-use-rl and hybrid-thinking point here and list it as related"
```

---

### Task 4: sft-data-selection 知识点（只有维度表的 Compare，可选的解法），五页指过来

**推荐模型：** standard（解法、测试、页面、spec 照抄；五页各一句、四页的 `related`、三个 spec 的断言、README 各按原文替换）

**Files:**
- Create: `solutions/sft-peft/sft_data_selection.py`、`solutions/sft-peft/test_sft_data_selection.py`、`src/content/topics/sft-peft/sft-data-selection.mdx`、`tests/e2e/sft-data-selection.spec.ts`
- Modify: `src/content/topics/sft-peft/instruction-tuning.mdx`（一句、`related`）、`tests/e2e/instruction-tuning.spec.ts`（`related` 的断言）、`src/content/topics/reasoning/thinking-budget.mdx`、`src/content/topics/pretraining/data-curation.mdx`、`src/content/topics/rl-gym/difficulty-curriculum.mdx`（各一句、`related`）、`src/content/topics/pretraining/data-constrained-scaling.mdx`（只加一句）、`tests/e2e/data-curation.spec.ts`、`tests/e2e/difficulty-curriculum.spec.ts`（`related` 的断言）、`README.md`（解法清单）

**Interfaces:**
- Consumes：Task 1 的 `viz.css` 规则（没有面板、也没有图例时不画点阵框）和只有维度表的 Compare 的写法；`AnnotatedCode`、`Callout`；Task 3 改过的 instruction-tuning（「直觉」最后一段讲对话模板的一句、`related: [chat-template, mid-training-annealing]`）和它的 spec；thinking-budget、data-curation、difficulty-curriculum、data-constrained-scaling 的页面标题和原文（见「依赖已有页面的原文」）；Task 3 在 README 解法清单里加的 `sft-peft/chat_template.py` 一条。
- Produces：
  - `solutions/sft-peft/sft_data_selection.py`（NumPy）：`BOS`（`'<s>'`）；`bigram_counts(docs, vocab)` 返回 `(counts, index)`；`answer_nll(counts, index, context, answer)`；`ifd(counts, index, instruction, answer)`；`select_by_ifd(scores, k)` 返回下标的列表；`kcenter_greedy(emb, k, first=0)` 返回下标的列表；region 外的 `coverage_radius(emb, chosen)`、`CALC`。Task 6 不用它。
  - 页面 `sft-peft/sft-data-selection`：标题「SFT 数据：质量、数量与怎样挑」，`order: 3`，5 道题 `sftsel-less-is-more`（开放）、`sftsel-compare`（对比）、`sftsel-ifd`（计算）、`sftsel-scale`（概念）、`sftsel-repeat`（开放），没有手撕题；`related: [instruction-tuning, thinking-budget, data-curation, difficulty-curriculum]`（Task 6 加 sft-data-synthesis）。
  - 「直觉」最后一段以「…SFT 数据怎样生成，留给讲 SFT 数据合成的一页，评测集的去污染留给以后讲评测的模块。」结尾，Task 6 把前半句换成指向 sft-data-synthesis 的一句。
  - instruction-tuning 的 `related` 变成 `[chat-template, sft-data-selection, mid-training-annealing]`；「直觉」最后一段 Task 3 加的一句后面多一句指向本页，Task 6 的指向接在这一句后面。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/sft-peft/test_sft_data_selection.py`：

```python
import itertools
import math

import numpy as np
import pytest

from sft_data_selection import (BOS, CALC, answer_nll, bigram_counts, coverage_radius, ifd, kcenter_greedy,
                                select_by_ifd)

# 手算的值和代码的运算顺序不同（log 的和与平均），float64 上只差在最后几位，所以 rel_tol=0、abs_tol=1e-12
EXACT = dict(rel_tol=0, abs_tol=1e-12)

CORPUS = [
    ['法国', '首都', '巴黎', '。'],
    ['法国', '首都', '巴黎', '。'],
    ['法国', '首都', '巴黎', '。'],
    ['德国', '首都', '柏林', '。'],
    ['。', '巴黎', '很', '大', '。'],
]
VOCAB = [BOS, '。', '大', '巴黎', '很', '德国', '柏林', '法国', '首都']


def test_bigram_counts_start_every_document_with_bos():
    counts, index = bigram_counts(CORPUS, VOCAB)
    assert counts.shape == (9, 9) and counts.sum() == sum(len(d) for d in CORPUS)
    assert counts[index[BOS], index['法国']] == 3
    assert counts[index[BOS], index['。']] == 1
    assert counts[index['首都'], index['巴黎']] == 3 and counts[index['首都'], index['柏林']] == 1
    assert counts[index['。']].sum() == 1  # 只有最后一篇里的「。 巴黎」


def test_answer_nll_is_the_mean_of_add_one_smoothed_bigram_terms():
    counts, index = bigram_counts(CORPUS, VOCAB)
    # 首都 后面：巴黎 3 次、柏林 1 次，共 4 次；巴黎 后面：。 3 次、很 1 次；词表 9 个
    want = (-math.log((3 + 1) / (4 + 9)) - math.log((3 + 1) / (4 + 9))) / 2
    assert math.isclose(answer_nll(counts, index, [BOS, '法国', '首都'], ['巴黎', '。']), want, **EXACT)
    # 没有指令时第一个 token 接在 <s> 后面：<s> 后面没有过 巴黎（<s> 一共 5 次）
    want0 = (-math.log((0 + 1) / (5 + 9)) - math.log((3 + 1) / (4 + 9))) / 2
    assert math.isclose(answer_nll(counts, index, [BOS], ['巴黎', '。']), want0, **EXACT)
    with pytest.raises(ValueError, match='at least one token'):
        answer_nll(counts, index, [BOS], [])
    # 一个 token 的回答就是那一项本身
    assert math.isclose(answer_nll(counts, index, [BOS, '法国', '首都'], ['巴黎']), -math.log(4 / 13), **EXACT)


def test_ifd_is_below_one_when_the_instruction_helps_and_above_one_when_it_misleads():
    counts, index = bigram_counts(CORPUS, VOCAB)
    helped = ifd(counts, index, ['法国', '首都'], ['巴黎', '。'])
    assert helped < 1
    assert math.isclose(helped, 2 * math.log(13 / 4) / (math.log(14) + math.log(13 / 4)), **EXACT)
    assert round(helped, 3) == 0.617
    # 指令的最后一个词「。」后面很少接「法国」，没有指令时「法国」常在开头，比值大于 1，指令和回答对不上
    assert math.isclose(ifd(counts, index, ['。'], ['法国', '首都']), (math.log(10) + math.log(3)) / (math.log(14 / 4) + math.log(3)), **EXACT)
    assert ifd(counts, index, ['。'], ['法国', '首都']) > 1
    with pytest.raises(ValueError, match='the instruction needs at least one token'):
        ifd(counts, index, [], ['巴黎'])


def test_the_calculation_question_keeps_b_then_a_and_drops_c():
    scores = {k: q / a for k, (q, a) in CALC.items()}
    assert [round(scores[k], 2) for k in 'ABC'] == [0.4, 0.9, 1.1]
    names = list(CALC)
    assert [names[i] for i in select_by_ifd([scores[k] for k in names], 2)] == ['B', 'A']
    assert [names[i] for i in select_by_ifd([scores[k] for k in names], 3)] == ['B', 'A']
    # 只按有指令时的损失从大到小挑，先挑到的是 C
    assert max(names, key=lambda k: CALC[k][0]) == 'C'


def test_select_by_ifd_keeps_exactly_one_drops_above_one_and_breaks_ties_by_index():
    assert select_by_ifd([0.5, 0.7, 0.7, 1.0, 1.2], 3) == [3, 1, 2]
    assert select_by_ifd([1.0, 1.0 + 1e-9], 2) == [0]
    assert select_by_ifd([0.3, 0.9], 0) == []
    for bad in (-1, 1.5, True):
        with pytest.raises(ValueError, match='must be a non-negative integer'):
            select_by_ifd([0.5], bad)


# 三个簇，离原点的距离各不相同，免得浮点数的最后几位决定先选谁
THREE = [[0.0, 0.0], [0.1, 0.0], [0.0, 0.1], [5.0, 0.0], [5.2, 0.1], [0.0, 5.0], [0.1, 5.3]]


def test_kcenter_takes_the_farthest_point_each_time():
    chosen = kcenter_greedy(THREE, 3)
    assert chosen[0] == 0
    # 三个分得很开的簇，前三个点各来自一个簇
    cluster = [0, 0, 0, 1, 1, 2, 2]
    assert sorted(cluster[i] for i in chosen) == [0, 1, 2]
    assert chosen == [0, 6, 4]
    assert kcenter_greedy(THREE, 3, first=3)[0] == 3
    assert len(set(kcenter_greedy(THREE, 7))) == 7
    # 守卫两边：k = 1 和 k = 点数可以，first 取 0 到 6 可以
    assert kcenter_greedy(THREE, 1) == [0] and kcenter_greedy(THREE, 2, first=6) == [6, 4]
    for bad in (-1, 7, 1.0, True):
        with pytest.raises(ValueError, match='must be an index between 0 and 6'):
            kcenter_greedy(THREE, 2, first=bad)


def test_kcenter_breaks_ties_by_index():
    # 正方形的四个角，从 0 出发先选对角的 2；之后 1 和 3 离已选的点都正好是 1，选下标小的 1
    square = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    assert kcenter_greedy(square, 3) == [0, 2, 1]
    assert kcenter_greedy([[0.0], [1.0], [-1.0]], 2) == [0, 1]


def test_kcenter_is_within_twice_the_best_radius():
    pts = np.array([[0, 0], [1, 0], [2, 0], [7, 1], [8, 1], [3, 6], [4, 7], [9, 9]], dtype=float)
    for k in (2, 3, 4):
        best = min(coverage_radius(pts, list(c)) for c in itertools.combinations(range(len(pts)), k))
        for first in range(len(pts)):
            assert coverage_radius(pts, kcenter_greedy(pts, k, first)) <= 2 * best + 1e-12
    for bad in (0, 9, 2.0, True):
        with pytest.raises(ValueError, match='must be an integer between 1 and 8'):
            kcenter_greedy(pts, bad)
```

- [ ] **Step 2: 跑 pytest，确认失败**

Run: `npm run test:py -- solutions/sft-peft/test_sft_data_selection.py`
Expected：`ModuleNotFoundError: No module named 'sft_data_selection'`，`1 error`。

- [ ] **Step 3: 解法**

新建 `solutions/sft-peft/sft_data_selection.py`：

```python
"""SFT 数据的两种挑法（sft-data-selection 那一页的手撕）。

IFD：同一个模型给回答算两次平均负对数概率，一次接在指令后面、一次单独算，取比值。这里的「模型」是加一平滑的二元语法，
只为把公式落到能手算的数上；论文用的是要训的语言模型。k-center：在嵌入空间里每次挑离已选的点最远的那个。
NumPy，结果是确定的。
"""
import numpy as np

BOS = '<s>'


# @region:main
def bigram_counts(docs, vocab):
    # @step:1 数二元语法，docs 里每篇是一串 token，开头补一个 <s>
    index = {t: i for i, t in enumerate(vocab)}
    counts = np.zeros((len(vocab), len(vocab)))
    for doc in docs:
        seq = [BOS] + list(doc)
        for a, b in zip(seq, seq[1:]):
            counts[index[a], index[b]] += 1
    return counts, index


def answer_nll(counts, index, context, answer):
    # @step:2 回答里每个 token 的负对数概率的平均，前一个 token 是上下文的最后一个，加一平滑
    if len(answer) == 0:
        raise ValueError('the answer needs at least one token')
    seq = [context[-1]] + list(answer)
    v = counts.shape[1]
    nll = [-np.log((counts[index[a], index[b]] + 1) / (counts[index[a]].sum() + v))
           for a, b in zip(seq, seq[1:])]
    return float(np.mean(nll))


def ifd(counts, index, instruction, answer):
    # @step:3 有指令时回答的平均负对数概率除以没有指令时的，小于 1 说明指令帮上了忙
    if len(instruction) == 0:
        raise ValueError('the instruction needs at least one token')
    with_x = answer_nll(counts, index, [BOS] + list(instruction), answer)
    return with_x / answer_nll(counts, index, [BOS], answer)


def select_by_ifd(scores, k):
    # @step:4 去掉 IFD 大于 1 的样本，其余按 IFD 从大到小取 k 条，IFD 相同时下标小的在前
    if isinstance(k, bool) or not isinstance(k, int) or k < 0:
        raise ValueError(f'k {k} must be a non-negative integer')
    kept = [i for i, s in enumerate(scores) if s <= 1]
    # ⚠️ IFD 大于 1 是指令和回答对不上，论文把这些样本先去掉
    return sorted(kept, key=lambda i: (-scores[i], i))[:k]


def kcenter_greedy(emb, k, first=0):
    # @step:5 先放 first，之后每次挑离已选的点最近距离最大的那个点，距离相同时下标小的在前
    emb = np.asarray(emb, dtype=np.float64)
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= len(emb):
        raise ValueError(f'k {k} must be an integer between 1 and {len(emb)}')
    if isinstance(first, bool) or not isinstance(first, int) or not 0 <= first < len(emb):
        raise ValueError(f'first {first} must be an index between 0 and {len(emb) - 1}')
    chosen = [first]
    dist = np.linalg.norm(emb - emb[first], axis=1)
    while len(chosen) < k:
        # 💡 np.argmax 在最大值相同时返回第一个，也就是下标小的
        nxt = int(np.argmax(dist))
        chosen.append(nxt)
        dist = np.minimum(dist, np.linalg.norm(emb - emb[nxt], axis=1))
    return chosen
# @endregion


def coverage_radius(emb, chosen):
    """每个点到最近的已选点的距离里最大的那个，k-center 要它小。"""
    emb = np.asarray(emb, dtype=np.float64)
    d = np.linalg.norm(emb[:, None, :] - emb[None, chosen, :], axis=2)
    return float(d.min(axis=1).max())


# 计算题里三条样本的两个分数（有指令时、没有指令时的平均负对数概率）
CALC = {'A': (1.0, 2.5), 'B': (1.8, 2.0), 'C': (2.2, 2.0)}
```

- [ ] **Step 4: 跑 pytest，确认通过**

Run: `npm run test:py -- solutions/sft-peft/test_sft_data_selection.py`，再用 `/private/tmp/p8d-t215/bin/python -m pytest solutions/sft-peft/test_sft_data_selection.py` 跑一次（没有这个 venv 就跳过）
Expected：两次都是 `8 passed`。跑完 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npm run test:py -- solutions/sft-peft/test_sft_data_selection.py -o addopts= -q`，看到失败后恢复（先 `cp solutions/sft-peft/sft_data_selection.py .superpowers/sdd/12a-logs/bak/sft_data_selection.py.bak`，看完 `cp` 回来，再 `cmp`；每次跑之前清掉 `__pycache__`）。都改 `solutions/sft-peft/sft_data_selection.py`：

1. `return with_x / answer_nll(counts, index, [BOS], answer)` 改成 `return answer_nll(counts, index, [BOS], answer) / with_x`（比值倒过来）：`1 failed`
2. `nxt = int(np.argmax(dist))` 改成 `nxt = int(np.argmin(dist))`（k-center 挑最近的）：`3 failed`
3. `return sorted(kept, key=lambda i: (-scores[i], i))[:k]` 改成 `return sorted(kept, key=lambda i: (-scores[i], -i))[:k]`（`IFD` 相同时下标大的在前）：`1 failed`
4. `nxt = int(np.argmax(dist))` 改成 `nxt = len(dist) - 1 - int(np.argmax(dist[::-1]))`（k-center 距离相同时下标大的在前）：`1 failed`
5. `kept = [i for i, s in enumerate(scores) if s <= 1]` 改成 `kept = list(range(len(scores)))`（不去掉大于 1 的）：`2 failed`
6. `kept = [i for i, s in enumerate(scores) if s <= 1]` 改成 `kept = [i for i, s in enumerate(scores) if s < 1]`（正好等于 1 的也去掉）：`1 failed`
7. `(counts[index[a]].sum() + v))` 改成 `(counts[index[a]].sum() + 1))`（分母没有加上词表大小）：`2 failed`
8. `seq = [context[-1]] + list(answer)` 改成 `seq = [context[0]] + list(answer)`（拿上下文的第一个 token 当前一个 token）：`2 failed`
9. `seq = [BOS] + list(doc)` 改成 `seq = list(doc)`（数二元语法时开头不补 <s>）：`3 failed`
10. `dist = np.minimum(dist, np.linalg.norm(emb - emb[nxt], axis=1))` 改成 `dist = np.linalg.norm(emb - emb[nxt], axis=1)`（只看离最新选的点多远）：`3 failed`
11. `or not 0 <= first < len(emb):` 改成 `or not first < len(emb):`（起点不查下界，`first = -1` 取到最后一个点）：`1 failed`
12. `or not 1 <= k <= len(emb):` 改成 `or not 1 < k <= len(emb):`（守卫收得太紧，`k = 1` 被拒）：`1 failed`
13. `if len(answer) == 0:` 改成 `if len(answer) <= 1:`（守卫收得太紧，一个 token 的回答被拒）：`1 failed`

第 1 条把 `IFD` 倒过来，第 2、10 条是 k-center 挑最近的点、只看离最新选的点多远，第 3、4 条是两处平局的处理，第 5、6 条是去掉 `IFD` 大于 1 的样本的阈值，第 7 到 9 条是二元语法的平滑、上下文和开头的 `<s>`，第 11 到 13 条是守卫的两边（`first` 不查下界时 `-1` 会取到最后一个点；`k = 1`、一个 token 的回答要能接受）。本页没有图的孪生，这些错只查 Python。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/sft-data-selection.spec.ts`：

```ts
import { expect, test } from '@playwright/test';
import { expectFiguresFit } from './viz-helpers';

const URL = 'sft-peft/sft-data-selection/';
const TITLE = '「SFT 数据：质量、数量与怎样挑」那一页';
/** 维度表第 i 列（不算行名）的五格 */
const column = (page: import('@playwright/test').Page, i: number) =>
  page.locator('figure.cmp tbody tr').evaluateAll((rs, j) => rs.map((r) => r.querySelectorAll('td')[j]?.textContent?.trim()), i);

test('the table compares five ways to pick SFT data on five dimensions, with no empty board', async ({ page }) => {
  await page.goto(URL);
  const fig = page.locator('figure.cmp');
  await expect(fig.locator('thead th')).toHaveText(['办法', '需要什么', '挑一次的成本', '偏向', '论文报告的比例', '已知的失败情形']);
  await expect(fig.locator('tbody th')).toHaveText(['随机', '强模型打分', 'IFD', 'LESS', '多样性采样']);
  await expect(fig.locator('.cmp__key')).toHaveCount(0);
  expect(await column(page, 0)).toEqual(['什么都不要', '打分的模型', '要训的模型', '目标样例、梯度', '嵌入']);
  expect(await column(page, 1)).toEqual(['几乎为零', '每条调一次', '每条两次前向', '每条一次反向', '每条一次嵌入']);
  expect(await column(page, 2)).toEqual(['和池子一样', '打分标准', '指令帮不上忙', '像目标样例', '离群、少见']);
  expect(await column(page, 3)).toEqual(['对照组', '9,229 条、6K 条', '5% 到 10%', '5%', '没有单独报告']);
  expect(await column(page, 4)).toEqual(['池子不平衡', '分数挤在几档', '大池子不如随机', '大池子算不动', '不看质量']);
  await expect(fig.locator('.cmp__panel')).toHaveCount(0);
  await expect(fig.locator('.cmp__board')).toBeHidden();
  await expect(fig.locator('figcaption')).toContainText('「9,229 条」是 AlpaGasus 从 Alpaca 的 52,002 条里留下的（2307.08701 §2.3）');
  await expect(fig.locator('figcaption')).toContainText('是 2503.01807 在 580 万条的池子上的结果。');
  await expectFiguresFit(page);
});

test('the page has five questions without a 手撕 question, shows the optional solution, and keeps window papers in the answers', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  for (const [type, n] of [['概念', 1], ['对比', 1], ['计算', 1], ['开放', 2], ['手撕', 0]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  const cmp = page.locator('#interview .qi[data-qid="sftsel-compare"]');
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  await expect(cmp).toContainText('在图上看。');
  const code = page.locator('figure.ac');
  await expect(code.locator('.ac__file')).toHaveText('solutions/sft-peft/sft_data_selection.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def bigram_counts(docs, vocab):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code).not.toContainText('def coverage_radius');
  await expect(page.locator('#interview .qi[data-qid="sftsel-ifd"] .answer__body')).toContainText('剩下的按 IFD 从大到小，挑 B。');
  const prose = page.locator('.prose');
  for (const t of [
    's1 的数据怎样配合解码时的预算强制，见「Thinking budget：预算控制与 budget forcing」那一页。',
    '预训练数据的去重和质量过滤，见「网页数据流水线：去重与质量过滤」那一页。',
    'RL 里按通过率挑题和排课程，见「难度筛选与课程：通过率、零优势组与 rollout 分配」那一页。',
  ])
    await expect(prose).toContainText(t);
  for (const id of ['2609.33780', '2612.14277']) {
    await expect(prose, id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
  await expect(page.locator('#interview .qi[data-qid="sftsel-repeat"]')).toContainText('见「数据受限的 scaling：重复的 token 值多少」那一页。');
});

test('five pages point here, four list it as related both ways, and it is the third page of the module', async ({ page }) => {
  test.slow();
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['instruction-tuning', 'thinking-budget', 'data-curation', 'difficulty-curriculum']);
  for (const [p, where, t, both] of [
    ['sft-peft/instruction-tuning/', '.prose', `SFT 的数据怎样挑、挑多少、训几遍，见${TITLE}。`, true],
    ['reasoning/thinking-budget/', '#interview .qi[data-qid="budget-forcing"]', `这 1,000 道怎样挑、只用一个标准时差多少，见${TITLE}。`, true],
    ['pretraining/data-curation/', '.prose', `SFT 数据的挑选（用强模型打分、按要训的模型自己的信号、按梯度相似度），见${TITLE}。`, true],
    ['rl-gym/difficulty-curriculum/', '.prose', `SFT 阶段怎样挑数据，见${TITLE}。`, true],
    ['pretraining/data-constrained-scaling/', '.prose', `长 CoT 的 SFT 里固定更新步数时，少量数据多训几遍反而更好，见${TITLE}。`, false],
  ] as const) {
    await page.goto(p);
    await expect(page.locator(where), p).toContainText(t);
    await expect(page.locator('#related a[href$="sft-peft/sft-data-selection/"]'), p).toHaveCount(both ? 1 : 0);
  }
  await page.goto('sft-peft/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 3)).toEqual(['instruction-tuning', 'chat-template', 'sft-data-selection']);
  // 没有手撕题，但正文有「手撕」一节，卡片也写「含手撕」
  await expect(page.locator('article[data-topic="sft-data-selection"]')).toContainText('5 道面试题 · 含手撕');
});
```

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/sft-data-selection.spec.ts`
Expected：`113 page(s) built`；`6 failed`（3 个测试 × 2 个项目，页面还不存在）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/sft-peft/sft-data-selection.mdx`：

```markdown
---
title: SFT 数据：质量、数量与怎样挑
module: sft-peft
order: 3
summary: SFT（监督微调）的数据常常是少而精胜过多而杂，但「少」有前提：底座已经有相应的知识，留下的样本质量高、覆盖面广，评测和训练的分布接近。挑数据的办法有规则和启发式、用强模型打分、用要训的模型自己的信号（有指令时回答的损失除以没有指令时的）、用梯度和目标任务的少量样例算相似度，以及在嵌入空间里挑得分散（k-center）。它们需要的东西、挑一次的成本和偏向的样本各不相同；在几十万到几百万条的池子里，很多在小池子上有效的方法不如随机。固定更新步数时，长 CoT 的 SFT 在少量数据上多训几遍可以好于在更多数据上训一遍，和预训练里重复数据的结论方向不同。
keyPoints:
  - '`LIMA`、s1、`LIMO` 都只用约 1,000 条或更少的精选样本，前提都是底座已经很强：s1 和 `LIMO` 在 `Qwen2.5-32B-Instruct` 上训，推理过程来自更强的推理模型；`LIMA` 在 7B 上的消融里，多样性和质量有用，只加数量（2K 到 32K）不再变好'
  - '`IFD`（2308.12032）是同一个模型给回答算的两个平均交叉熵之比，有指令时除以没有指令时。越大说明指令越没帮上忙，挑最大的那些；大于 1 的当作指令和回答对不上，先去掉。比值去掉了回答本身难不难；只按有指令时的损失挑，`IFD` 论文里明显不如官方的 Alpaca'
  - '`LESS`（2402.04333）先在随机的 5% 上做一段 LoRA 预热，再用低维的梯度特征和目标任务的少量样例算余弦相似度，挑出 5%；在 `Mistral-7B` 上三个目标任务都好于用全部数据，在 `LLaMA-2-7B` 上只有 `TydiQA` 好于全部数据'
  - '2503.01807 在最多 580 万条的池子里挑最多 250 万条、在 7 个任务上评测，很多方法不如随机、池子变大反而更差；`IFD` 在 580 万条的池子里平均 35.8，平衡的随机是 41.1。只有对要训的模型的隐状态做加权平均池化、按余弦相似度挑的 `RDS+` 一直最好'
  - '2602.11149 在更新步数固定时，`Olmo3-7B` 在 400 条长 CoT 上训 128 个 epoch，比在 51,200 条上训 1 个 epoch 在 2024 年和 2025 年的 AIME 以及 GPQA 上高 12 到 26 个百分点，训练集上的 token 准确率到 100% 时收益停止增长'
stats:
  - { value: "9,229 / 52,002", label: "AlpaGasus 用 ChatGPT 给 Alpaca 打分、留下 4.5 分及以上的样本数（2307.08701 §2.3）" }
  - { value: "6K", label: "deita 按复杂度、质量和多样性挑出的 SFT 样本数（2312.15685）" }
  - { value: "35.8 / 41.1", label: "580 万条的池子里，按指令跟随难度和按来源平衡的随机给每个任务各挑 1 万条，7 个任务的平均分（2503.01807 表 1）" }
questions:
  - id: sftsel-less-is-more
    type: 开放
    q: '`LIMA`、s1、`LIMO` 都说少量精选的数据就够了。它们各自的前提是什么？在什么情况下不成立？'
    a: |
      - **`LIMA`（2305.11206）。** 65B 的 `LLaMa` 在 1,000 条上 SFT，750 条来自社区问答，250 条是作者写的。表面对齐假说是作者提出的，见「指令微调：SFT 在学什么」那一页。本页关心它 §5 的消融，在 7B 上、由 `ChatGPT` 给有用性打 1 到 6 分。来源更多样时更好（wikiHow 3.49，Stack Exchange 3.83），过滤过的比没过滤的高 0.5 分（3.83 和 3.33），Stack Exchange 的样本从 2K 加到 32K，分数平了。
      - **s1（2501.19393）。** 从 16 个来源的 59,029 道题里，按质量、难度和多样性挑出 1,000 道，推理过程来自 Gemini 的思考模型，在 `Qwen2.5-32B-Instruct` 上 SFT。表 2 的 `AIME24` 上，只按质量（过滤以后随机挑 1,000 道）是 36.7，只按领域均匀挑是 26.7，只挑最长的是 33.3，s1K 是 50.0，用全部 59K 是 53.3。`AIME24` 只有 30 道题，一道题是 3.3 分。训 59K 用了 394 个 H100 小时，s1K 用了 7 个。
      - **`LIMO`（2502.03387）。** 会议版（v2、v3）用 800 条，v1 是 817 条。题目先用 `Qwen2.5-Math-7B-Instruct` 去掉容易的，再留下 `DeepSeek-R1-Distill-Qwen-32B` 在 32 次里只做对 1 到 3 次的，得到 2,125 道；解答来自三个推理模型，按规则打分，取最高的 800 条。`Qwen2.5-32B-Instruct` 上 `AIME24` 63.3、`MATH500` 95.6，对照的 NuminaMath-100k SFT 是 6.5 和 59.2，比底座的 16.5 和 79.4 还低。作者提出 `LIMO` 假说，预训练已经编码了领域知识时，复杂推理靠少量作为「认知模板」的示范就能引出。
      - **共同的前提。** 底座已经很强，样本是精选出来的，推理的两篇还用了更强的模型写的推理过程。「少」说的是训练的条数，挑选和写推理过程的代价不在里面。
      - **不成立的时候。** 底座没有相应的知识，`LIMO` 假说的前提就不满足。样本里没有的能力学不到，`LIMA` 只用单轮样本时，10 段多轮对话里有 6 段在 3 轮内没能照着提示做，加上 30 段多轮对话（共 1,030 条）以后好了很多（§6）。精选也不是越少越好，`LIMO` v3 的样本量实验里，2,000 条的 `AIME24` 是 69.6，高于 800 条的 63.3。基准小的时候差几道题就是几分，s1 的 59K 和 s1K 在 `AIME24` 上的差距，论文给的置信区间包含 0。
      - **追问：「少」是不是因为训得遍数多？** 2602.11149 的小数据集是随机抽的，固定更新步数时少量数据多训几遍就好于大量数据训一遍，见本页「面试追问」一节里讲重复还是新数据的那道题。`LIMA` 训了 15 个 epoch，在第 5 到第 10 个 epoch 之间手动挑 checkpoint（§3）。
  - id: sftsel-compare
    type: 对比
    q: 对照本页「图示」一节，随机、用强模型打分、`IFD`、`LESS` 和多样性采样，各需要什么、挑一次要花多少、偏向什么样的样本？
    a: |
      - **随机。** 什么都不用，成本几乎为零，挑出来的分布和池子一样。池子不平衡时随机也不平衡，2503.01807 的池子大部分是 `FLAN` 和 Open Orca，所以另有一个按来源平衡的随机。
      - **用强模型打分。** AlpaGasus（2307.08701）让 `ChatGPT` 按准确性给 Alpaca 的 52,002 条打 0 到 5 分，留下 4.5 分及以上的 9,229 条；在 `GPT-4` 评判的四个测试集上好于用全部数据，MMLU 上 7B 和 13B 都低于全部数据（表 2）。deita（2312.15685）先让 `ChatGPT` 给同一条样本改写出的 6 个版本一起排序打分，再用这些分数训两个 `LLaMA-1 7B` 的打分模型，打复杂度和质量。每条样本都要调一次模型，偏向打分标准认为好的样本；deita 说一条一条地打，`ChatGPT` 给大多数样本的分数差不多。
      - **`IFD`（2308.12032）。** 用要训的模型给每条样本算两次前向，偏向指令帮不上忙、回答难以从指令得到的样本。论文先在 100 个聚类里各取 10 条、共 1,000 条上训 1 个 epoch，得到一个「有过经验」的模型来算分；`IFD` 依赖算分的模型。
      - **`LESS`（2402.04333）。** 需要目标任务的少量样例（MMLU 的 285 条、`TydiQA` 的 9 条、`BBH` 的 69 条）和每条训练样本的梯度。在一张 A100 上，预热训练用了 6 小时，给全部样本算梯度特征用了 48 小时、存了 17.7 GB（表 4）。偏向和目标样例相似的样本；论文说梯度的范数和回答的长度负相关，所以用余弦而不是内积，免得偏向短的样本。
      - **多样性采样（k-center）。** 只要每条样本的嵌入，每次挑离已选的样本最远的那条。偏向离群、少见的样本，只看多样性不看质量时不一定好：s1 只按领域均匀挑的 1,000 道在 `AIME24` 上最差，`IFD` 论文里只按 K-means 挑和随机差不多。deita 把多样性放在打分之后，按分数从高到低加入，和已选的样本余弦相似度超过 0.9 的不要。
      - **在图上看。** 「需要什么」一列里，随机什么都不要，强模型打分和 `IFD` 要一个模型，`LESS` 还要目标样例和梯度，多样性采样只要嵌入；「挑一次的成本」一列里只有 `LESS` 要反向传播；「论文报告的比例」一列的数各有各的池子和基座，不能横着比。
      - **追问：只挑最长的回答呢？** 2402.04833（4 位作者）在 Alpaca-52k 里挑回答最长的 1,000 条，在 `GPT-4` 和 `PaLM-2` 评判的两两对比里大多好于 `LIMA` 的 1,000 条和 AlpaGasus 打分最高的 1,000 条，`Llama-2-13B` 上不如 `LIMA` 的 1,000 条。评判的模型偏好长回答（2404.04475 里，同一个模型只改提示里要多详细，`AlpacaEval` 2.0 的胜率从 22.9% 变到 64.3%）；作者控制了生成的长度，并做了不看长度的人工评测，说收益不是来自评判偏好长度。
  - id: sftsel-ifd
    type: 计算
    q: 三条样本 A、B、C，回答接在指令后面时的平均负对数概率是 1.0、1.8、2.2，单独算回答时是 2.5、2.0、2.0。按 `IFD` 挑 1 条挑哪条？只按有指令时的损失从大到小挑呢？为什么用比值，而不是有指令时的损失本身？
    a: |
      - **`IFD`。** A 是 $1.0 / 2.5 = 0.4$，B 是 $1.8 / 2.0 = 0.9$，C 是 $2.2 / 2.0 = 1.1$。C 大于 1，有了指令回答反而更难预测，论文把这样的样本当作指令和回答对不上，先去掉。剩下的按 `IFD` 从大到小，挑 B。
      - **只按有指令时的损失。** 先挑到 C（2.2），它恰好是指令和回答对不上的那条；其次是 B。
      - **为什么用比值。** 有指令时的损失大，可能是指令没帮上忙，也可能是回答本身就难写（生僻的词、少见的格式）。除以单独算回答的损失，去掉了后一部分。`IFD` 论文的消融（§4.2）里，按有指令时的损失挑明显不如官方的 Alpaca；deita 的复现里按困惑度挑在 `MT-Bench` 上是 4.06 和 1.89，随机是 5.84 和 4.93（表 2 的两个池子），它说困惑度大的样本回答往往很短。
      - **追问：`IFD` 本身可靠吗？** deita 的同一张表里，`IFD` 在质量高的池子上是 5.91，略高于随机；在质量低的池子上是 2.46，远低于随机的 4.93。2503.01807 在大池子里 `IFD` 也不如随机，见本页「面试追问」一节里讲大池子的那道题。分数还依赖算分的模型，论文用的是先在 1,000 条上训过的模型。
  - id: sftsel-scale
    type: 概念
    q: 数据池从几万条变成几百万条以后，为什么很多挑选方法不如随机？什么方法还管用？
    a: |
      - **设定。** 2503.01807（5 位作者）指出，以前的方法多是从 10 万到 20 万条的池子里挑 1 万条左右，部署的模型却要几十万到几百万条。它从未经下采样的 Tulu 2 混合（5,817,792 条）和 Tulu 3 混合（4,783,043 条）里挑，最多挑 250 万条，在 MMLU、GSM8K、`BBH`、`TydiQA`、`HumanEval`、`Squad`、`AlpacaEval` 7 个任务上评测，主要用 `Llama 2 7B`。
      - **结果。** 每个任务挑 1 万条时（表 1，7 个任务的平均），池子从 20 万条换成 580 万条，平衡的随机从 42.2 到 41.1，`IFD` 从 38.7 到 35.8，困惑度最高的从 34.2 到 30.4；`RDS+` 从 46.4 到 50.5。7 个方法里有 4 个池子变大反而变差。一次挑 32.6 万条给所有任务时（表 2），论文说除了 `RDS+` 和一种基于嵌入的方法，其余仍不如随机（§4.2）。`LESS` 要在 580 万条上算三遍梯度，超出了算力预算，没跑全池子。
      - **为什么。** 论文统计，按困惑度和 `IFD` 挑出的数据偏向某几个来源，说这些方法偏好特定类型的数据；它用这一点解释 `IFD` 为什么在 `AlpacaEval` 上相对好、在别的任务上变差。随机挑出的分布和池子一样，不偏向哪一类。
      - **还管用的。** `RDS+` 用要训的模型最后一层的隐状态做加权平均池化（越靠后的 token 权重越大），和每个任务几十到几百条查询样例算余弦相似度。挑 32.6 万条（约为池子的 6%）时和用全部数据相当，挑 100 万条以上时好于全部数据。它比随机多花的算力要到挑大约 32.6 万条以上才划算。
      - **追问：配比也能这样挑吗？** 2026 年的 2612.14277（5 位作者，只看了摘要）：摘要说，它在推理数据的领域、推理过程的长度等属性上按目标任务优化配比，用 200 多次代理的后训练拟合一个回归器再搜索。摘要说，以 OpenThoughts-3 为来源，按任务定的配比在 AIME、MATH-500、LiveCodeBench 和 GPQA 上平均好于基线，用 7B 的代理找到的配比能迁移到更大的模型和更大的数据集。
  - id: sftsel-repeat
    type: 开放
    q: SFT 数据是多训几遍，还是多找新数据？和预训练里重复数据的结论为什么方向不同？
    a: |
      - **长 CoT 的 SFT。** 2602.11149（4 位作者）固定更新步数（batch 为 1 时等于 epoch 数乘上样本数），从 `Olmo3-7B`、`Qwen3-4B`、`Qwen3-8B` 的底座开始训，数据是随机抽的、一层套一层的子集。`Olmo3-7B` 在 400 条上训 128 个 epoch，比在 51,200 条上训 1 个 epoch，在 2024 年和 2025 年的 AIME 以及 GPQA 上高 12 到 26 个百分点。遗忘只用 MMLU 测，两种做法都比底座差，多训几遍的忘得少。
      - **什么时候停。** 训练集上的 token 准确率（模型最可能的下一个 token 和目标一样的比例）主要随 epoch 数上升，接近 100% 时收益停止增长，`Qwen3-4B` 过了 8 个 epoch 还会变差。验证集的 loss 上升时基准的准确率还在涨，论文说留出的 SFT 数据上的 loss 不能用来判断推理能力。只训 1 个 epoch 的模型只有 24% 的生成能正常结束，训 32 个 epoch 的到 89%。
      - **前提。** 学习率是在 1 个 epoch、51,200 条的设定上调的；老师弱的时候（`Qwen3-0.6B` 蒸馏出的数学数据），更多的新数据反而让最好的成绩变低。论文说最合适的数据量取决于数据和模型，事先怎样定还没有原则。
      - **预训练里。** 数据受限时，重复几遍和全用新数据相比 loss 几乎不变，但每多一遍的价值越来越低，见「数据受限的 scaling：重复的 token 值多少」那一页。那里固定的是算力，比的是同一个宽分布上的 loss，重复的 token 只是新 token 的打折替代。长 CoT 的 SFT 要学的是一种格式和行为（推理的写法、什么时候结束），分布窄，样本记熟了才稳定地照着写；比的是基准的准确率，不是 loss。
      - **别的设定。** Tulu 3（2411.15124 §4.3）的 SFT 训 2 个 epoch，作者在 Tulu 2 的混合上试过训更久，没有更好。它的配比消融（表 10，`Llama 3.1 8B`）里，去掉 WildChat 的对话数据，`AlpacaEval` 2 从 12.4 降到 7.5；去掉数学数据，GSM8K 从 76.2 降到 64.1；去掉安全数据，主要是安全的平均分从 93.1 降到 74.7，其余能力变化不大。
      - **追问：挑推理过程时看什么？** 2026 年的 2609.33780（3 位作者，只看了摘要）：摘要说，它提出一个按规则算的推理路线指纹，在同一个池子、同样的预算和训练配方下，挑路线多样的样本比挑路线相似的样本，RL 之后覆盖的题更多。摘要说，RL 之前的诊断显示，多样的 SFT 可能让更多的题上既有做对的、也有做错的尝试，组内比较的 RL 就有更多题能拿到学习信号，虽然平均准确率略低。
related: [instruction-tuning, thinking-budget, data-curation, difficulty-curriculum]
papers:
  - { title: "Active Learning for Convolutional Neural Networks: A Core-Set Approach", arxiv: "1708.00489", year: 2017 }
  - { title: "LIMA: Less Is More for Alignment", arxiv: "2305.11206", year: 2023 }
  - { title: "AlpaGasus: Training A Better Alpaca with Fewer Data", arxiv: "2307.08701", year: 2023 }
  - { title: "From Quantity to Quality: Boosting LLM Performance with Self-Guided Data Selection for Instruction Tuning", arxiv: "2308.12032", year: 2023 }
  - { title: "What Makes Good Data for Alignment? A Comprehensive Study of Automatic Data Selection in Instruction Tuning", arxiv: "2312.15685", year: 2023 }
  - { title: "LESS: Selecting Influential Data for Targeted Instruction Tuning", arxiv: "2402.04333", year: 2024 }
  - { title: "Long Is More for Alignment: A Simple but Tough-to-Beat Baseline for Instruction Fine-Tuning", arxiv: "2402.04833", year: 2024 }
  - { title: "Length-Controlled AlpacaEval: A Simple Way to Debias Automatic Evaluators", arxiv: "2404.04475", year: 2024 }
  - { title: "Tulu 3: Pushing Frontiers in Open Language Model Post-Training", arxiv: "2411.15124", year: 2024 }
  - { title: "s1: Simple test-time scaling", arxiv: "2501.19393", year: 2025 }
  - { title: "LIMO: Less is More for Reasoning", arxiv: "2502.03387", year: 2025 }
  - { title: "Large-Scale Data Selection for Instruction Tuning", arxiv: "2503.01807", year: 2025 }
  - { title: "Data Repetition Beats Data Scaling in Long-CoT Supervised Fine-Tuning", arxiv: "2602.11149", year: 2026 }
  - { title: "Selecting Diverse SFT Traces Improves Post-RL Generalization", arxiv: "2609.33780", year: 2026 }
  - { title: "ReaDMi: Task-Aware Optimization of Reasoning Data Mixtures for Large Language Model Post-Training", arxiv: "2612.14277", year: 2026 }
reviewed: false
updated: 2026-12-20
---
import Compare from '@/components/compare/Compare.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';

## 直觉

SFT（Supervised Fine-Tuning，监督微调）的数据可以从很多地方来，人写的、社区问答、现成的数据集改写、更强的模型生成的。手里的池子往往比要训的多得多，挑哪些、挑多少、训几遍，都会改变结果。

`LIMA` 只用 1,000 条精选的样本 SFT 一个 65B 的底座，s1 和 `LIMO` 在推理上也只用了约 1,000 条或更少。挑数据的办法大致有五类：规则和启发式（长度、去重、格式检查），用更强的模型给每条打分，用要训的模型自己的信号（比如 `IFD`，Instruction-Following Difficulty，指令跟随难度，是有指令时回答的损失和没有指令时的比值），用梯度和目标任务的少量样例算相似度（比如 `LESS`），以及在嵌入空间里挑得分散（k-center）。

<mark>少而精的前提是底座已经有相应的知识、留下的样本质量高而且覆盖面广；挑选方法各有偏向，在几百万条的大池子里，很多方法不如随机。</mark>

数据的配比也要定。Tulu 3 按能力分来源（对话、数学、代码、安全、多语言等），逐个去掉一个来源看哪些能力变差，见本页「面试追问」一节里讲重复还是新数据的那道题。s1 的数据怎样配合解码时的预算强制，见「Thinking budget：预算控制与 budget forcing」那一页。预训练数据的去重和质量过滤，见「网页数据流水线：去重与质量过滤」那一页。RL 里按通过率挑题和排课程，见「难度筛选与课程：通过率、零优势组与 rollout 分配」那一页。SFT 数据怎样生成，留给讲 SFT 数据合成的一页，评测集的去污染留给以后讲评测的模块。

## 图示

<Compare
  label="五种挑 SFT 数据的办法：随机、用强模型打分、IFD、LESS 和多样性采样，各需要什么、挑一次的成本、偏向什么样的样本、论文报告的比例和已知的失败情形"
  corner="办法"
  columns={[
    { label: '需要什么' },
    { label: '挑一次的成本' },
    { label: '偏向' },
    { label: '论文报告的比例' },
    { label: '已知的失败情形' },
  ]}
  rows={[
    { name: '随机', cells: ['什么都不要', '几乎为零', '和池子一样', '对照组', '池子不平衡'] },
    { name: '强模型打分', cells: ['打分的模型', '每条调一次', '打分标准', '9,229 条、6K 条', '分数挤在几档'] },
    { name: 'IFD', cells: ['要训的模型', '每条两次前向', '指令帮不上忙', '5% 到 10%', '大池子不如随机'] },
    { name: 'LESS', cells: ['目标样例、梯度', '每条一次反向', '像目标样例', '5%', '大池子算不动'] },
    { name: '多样性采样', cells: ['嵌入', '每条一次嵌入', '离群、少见', '没有单独报告', '不看质量'] },
  ]}
>
  <Fragment slot="caption">

五行不是演变关系，可以组合，deita 就是先按打分排序、再按多样性去掉相似的。「9,229 条」是 AlpaGasus 从 Alpaca 的 52,002 条里留下的（2307.08701 §2.3），「6K 条」是 deita 从约 30 万条的池子里挑的（2312.15685）；「5% 到 10%」是 `IFD` 在 `LLaMA-7B` 上用的 Alpaca 的约 5%、WizardLM 的约 10%（2308.12032 §4.1）；「5%」是 `LESS` 从约 27 万条里按 MMLU、`TydiQA`、`BBH` 各挑的（2402.04333 §5.1）。k-center 来自主动学习（1708.00489，在图像分类上），这里没有单独的 SFT 数据比例。「大池子不如随机」「大池子算不动」是 2503.01807 在 580 万条的池子上的结果。

  </Fragment>
</Compare>

## 推导

**记号。** 一条样本是指令 $x$ 和回答 $y = (y_1, \dots, y_N)$，$y$ 有 $N$ 个 token，$y_{<t}$ 是它的前 $t - 1$ 个 token；$\pi_\theta$ 是算分的模型，$s_\theta$ 是它给回答的平均负对数概率。`LESS` 一段里，$z$ 是一条训练样本，$z'$ 是一条目标样例，$\ell(z;\theta)$ 是样本在参数 $\theta$ 上的损失；预热训 $K$ 个 epoch，$\theta_i$ 是第 $i$ 个 epoch 末的 checkpoint，$\bar\eta_i$ 是这个 epoch 的平均学习率，$g_i(z') = \nabla\ell(z';\theta_i)$ 是目标样例在 $\theta_i$ 上的梯度，$\Gamma_i(z)$ 是 Adam 在 $\theta_i$ 上用 $z$ 的梯度和优化器的动量算出的更新方向。k-center 一段里，$e_u$ 是第 $u$ 条样本的嵌入，$\Delta$ 是两个嵌入之间的距离，$S$ 是挑出的样本的下标，一共挑 $k$ 条。

**`IFD`。** 回答接在指令后面时的平均负对数概率是

$$
s_\theta(y\mid x) = -\frac1N\sum_{t=1}^{N}\log\pi_\theta(y_t\mid x, y_{<t})
$$

单独算回答时是

$$
s_\theta(y) = -\frac1N\sum_{t=1}^{N}\log\pi_\theta(y_t\mid y_{<t})
$$

`IFD` 是两者之比（2308.12032 式 5）：

$$
\mathrm{IFD}_\theta(x, y) = \frac{s_\theta(y\mid x)}{s_\theta(y)}
$$

有了上下文，后面的 token 一般更好预测，所以比值通常小于 1；越接近 1，指令帮的忙越少，论文挑最大的那些。大于 1 的说明指令反而让回答更难预测，当作指令和回答对不上，先去掉。

**`LESS`。** 训练样本 $z$ 对目标样例 $z'$ 的影响（2402.04333 定义 3.1）是

$$
\mathrm{Inf}(z, z') = \sum_{i=1}^{K} \bar\eta_i \cos\bigl(g_i(z'),\ \Gamma_i(z)\bigr)
$$

论文预热 $K = 4$ 个 epoch。梯度只取 LoRA 的参数，再随机投影到 8192 维。每个目标子任务取样例梯度的平均，一条样本的分数取各子任务里最大的，挑最高的 5%。

**k-center。** 在嵌入空间里挑 $k$ 个点，让每个点到最近的已选点的距离里最大的那个尽量小：

$$
\min_{|S| = k}\ \max_u\ \min_{v \in S}\ \Delta(e_u, e_v)
$$

精确求解是 $\mathrm{NP}$ 难的。贪心法先任选一个点，之后每次加入离已选的点最远的那个；Sener 和 Savarese（1708.00489 v4 §4.3）说已经证明它的解不超过最优值的 2 倍，没有给出处。

## 手撕

NumPy：`bigram_counts` 数二元语法，`answer_nll` 用加一平滑的二元语法算回答的平均负对数概率，`ifd` 取有指令时和没有指令时的比值，`select_by_ifd` 去掉大于 1 的、按 `IFD` 从大到小挑，`kcenter_greedy` 是贪心的 k-center。二元语法只为把公式落到能手算的数上，论文里算分的是要训的语言模型；`BOS` 是文件开头定义的 `'<s>'`。测试核对手算的平滑概率、本页计算题的选择、正好等于 1 的样本留下、相同分数时下标小的在前，以及在一个小例子上 k-center 的半径不超过穷举出的最优值的 2 倍（`coverage_radius` 在同一个文件里，不在下面显示的部分）。本页的面试题里没有手撕题。

<AnnotatedCode src="sft-peft/sft_data_selection.py" region="main" />
```

`keyPoints` 和 `questions` 的 `q` 用单引号时，里面不能有英文的单引号（`AIME'24` 这样的写法会让 YAML 解析失败，所以写成「2024 年和 2025 年的 AIME」）；以反引号开头的 `q` 要加单引号。

- [ ] **Step 9: 五页指过来、三个 spec、README**

`src/content/topics/sft-peft/instruction-tuning.mdx`，「直觉」一节最后一段，Task 3 加的一句后面：

原文：

```markdown
打包成训练样本，见「对话模板、loss mask 与 packing」那一页。
```

改成：

```markdown
打包成训练样本，见「对话模板、loss mask 与 packing」那一页。SFT 的数据怎样挑、挑多少、训几遍，见「SFT 数据：质量、数量与怎样挑」那一页。
```

`src/content/topics/sft-peft/instruction-tuning.mdx`，`related`：

原文：

```yaml
related: [chat-template, mid-training-annealing]
```

改成：

```yaml
related: [chat-template, sft-data-selection, mid-training-annealing]
```

`tests/e2e/instruction-tuning.spec.ts`，最后一个测试里 `related` 的断言：

原文：

```ts
  expect(related).toEqual(['chat-template', 'mid-training-annealing']);
```

改成：

```ts
  expect(related).toEqual(['chat-template', 'sft-data-selection', 'mid-training-annealing']);
```

`src/content/topics/reasoning/thinking-budget.mdx`，`budget-forcing` 的答案里讲 s1 怎样训的一句后面：

原文：

```markdown
在 `Qwen2.5-32B-Instruct` 上 SFT，16 块 H100 训 26 分钟。
```

改成：

```markdown
在 `Qwen2.5-32B-Instruct` 上 SFT，16 块 H100 训 26 分钟。这 1,000 道怎样挑、只用一个标准时差多少，见「SFT 数据：质量、数量与怎样挑」那一页。
```

`src/content/topics/reasoning/thinking-budget.mdx`，`related`：

原文：

```yaml
related: [test-time-scaling, hybrid-thinking, overthinking]
```

改成：

```yaml
related: [test-time-scaling, hybrid-thinking, overthinking, sft-data-selection]
```

`src/content/topics/pretraining/data-curation.mdx`，「直觉」一节最后一段，讲合成数据的一句后面：

原文：

```markdown
把低质量的网页改写成合成数据，见「预训练里的合成数据：改写、教科书与模型崩溃」那一页。
```

改成：

```markdown
把低质量的网页改写成合成数据，见「预训练里的合成数据：改写、教科书与模型崩溃」那一页。SFT 数据的挑选（用强模型打分、按要训的模型自己的信号、按梯度相似度），见「SFT 数据：质量、数量与怎样挑」那一页。
```

`src/content/topics/pretraining/data-curation.mdx`，`related`：

原文：

```yaml
related: [data-mixing, data-constrained-scaling, synthetic-data]
```

改成：

```yaml
related: [data-mixing, data-constrained-scaling, synthetic-data, sft-data-selection]
```

`src/content/topics/rl-gym/difficulty-curriculum.mdx`，「直觉」一节最后一段的末尾：

原文：

```markdown
自动出题时只留解题者答对次数在中间的题，见「环境规模化：真实仓库、合成环境与自动出题」那一页。
```

改成：

```markdown
自动出题时只留解题者答对次数在中间的题，见「环境规模化：真实仓库、合成环境与自动出题」那一页。SFT 阶段怎样挑数据，见「SFT 数据：质量、数量与怎样挑」那一页。
```

`src/content/topics/rl-gym/difficulty-curriculum.mdx`，`related`：

原文：

```yaml
related: [env-scaling, rl-scaling, rl-reasoning-boundary, data-mixing]
```

改成：

```yaml
related: [env-scaling, rl-scaling, rl-reasoning-boundary, data-mixing, sft-data-selection]
```

`src/content/topics/pretraining/data-constrained-scaling.mdx`，「直觉」一节最后一段的末尾（这一页已有 5 个 `related`，只加一句）：

原文：

```markdown
混合里各来源的权重怎样定，见「数据配比：DoReMi、Data Mixing Laws 与 RegMix」那一页。

## 图示
```

改成：

```markdown
混合里各来源的权重怎样定，见「数据配比：DoReMi、Data Mixing Laws 与 RegMix」那一页。长 CoT 的 SFT 里固定更新步数时，少量数据多训几遍反而更好，见「SFT 数据：质量、数量与怎样挑」那一页。

## 图示
```

`tests/e2e/data-curation.spec.ts`，最后一个测试的标题和 `related` 的个数，加一条指向本页的断言：

原文：

```ts
test('it is the fourth page of the module, and lists data-mixing, data-constrained-scaling and synthetic-data as related', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('#related a')).toHaveCount(3);
```

改成：

```ts
test('it is the fourth page of the module, and lists data-mixing, data-constrained-scaling, synthetic-data and sft-data-selection as related', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('#related a')).toHaveCount(4);
  await expect(page.locator('#related a[href$="sft-peft/sft-data-selection/"]')).toHaveCount(1);
```

`tests/e2e/difficulty-curriculum.spec.ts`，最后一个测试里 `related` 的断言（排序以后比较）：

原文：

```ts
  expect(related.sort()).toEqual(['data-mixing', 'env-scaling', 'rl-reasoning-boundary', 'rl-scaling']);
```

改成：

```ts
  expect(related.sort()).toEqual(['data-mixing', 'env-scaling', 'rl-reasoning-boundary', 'rl-scaling', 'sft-data-selection']);
```

`README.md`，解法清单，接在 `sft-peft/chat_template.py` 一条后面：

原文：

```markdown
和整批一起反传的梯度一样）、`coding/mlp_backprop.py`（NumPy，测试里有中心差分的梯度检查）。
```

改成：

```markdown
和整批一起反传的梯度一样）、`sft-peft/sft_data_selection.py`（NumPy；二元语法的计数（每篇开头补 `<s>`），回答在有指令和没有指令时每个 token 的平均负对数概率（加一平滑），两者之比 `IFD`，去掉 `IFD` 大于 1 的样本后按 `IFD` 从大到小取 k 条，以及贪心的 k-center。测试核对计数、平滑后的负对数概率、指令帮上忙时 `IFD` 约 0.617 而对不上时大于 1、`IFD` 正好是 1 的样本留下而相同时下标小的在前、k-center 每次挑最远的点（三簇各挑一个）和距离相同时下标小的在前、覆盖半径不超过穷举出的最优的两倍，以及本页计算题的 0.4、0.9、1.1；页面上没有对应的手撕题）、`coding/mlp_backprop.py`（NumPy，测试里有中心差分的梯度检查）。
```

- [ ] **Step 10: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/sft-data-selection.spec.ts tests/e2e/instruction-tuning.spec.ts tests/e2e/thinking-budget.spec.ts tests/e2e/data-curation.spec.ts tests/e2e/difficulty-curriculum.spec.ts tests/e2e/data-constrained-scaling.spec.ts tests/e2e/samples.spec.ts`
Expected：`114 page(s) built`；`264 passed`（本页 3 个测试 × 2 个项目，其余六个 spec 照旧通过，`samples.spec.ts` 按知识点数多 2 个）。

E2E 也要抓得住典型的错误。每次只做一处修改，`npm run build` 后跑 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/sft-data-selection.spec.ts tests/e2e/thinking-budget.spec.ts`，看到失败后恢复（先 `cp` 到 `.superpowers/sdd/12a-logs/bak/`，看完 `cp` 回来，再 `cmp`）；最后一条改完恢复以后再 `npm run build` 一次：

- `'每条两次前向', '指令帮不上忙'` 改成 `'指令帮不上忙', '每条两次前向'`（`src/content/topics/sft-peft/sft-data-selection.mdx`，IFD 一行的两格对调）：`2 failed`
- `'指令帮不上忙', '5% 到 10%'` 改成 `'指令帮不上忙', '5%'`（`src/content/topics/sft-peft/sft-data-selection.mdx`，IFD 的比例写成了 LESS 的）：`2 failed`
- `{ name: '随机', cells: ['什么都不要', '几乎为零', '和池子一样', '对照组', '池子不平衡'] },` 改成 ``（`src/content/topics/sft-peft/sft-data-selection.mdx`，去掉随机一行）：`2 failed`
- `    { label: '偏向' },` 改成 `    { label: '偏好' },`（`src/content/topics/sft-peft/sft-data-selection.mdx`，列名改了）：`2 failed`
- `corner="办法"` 改成 `corner="方法"`（`src/content/topics/sft-peft/sft-data-selection.mdx`，左上角改了）：`2 failed`
- `<AnnotatedCode src="sft-peft/sft_data_selection.py" region="main" />` 改成 `<AnnotatedCode src="sft-peft/sft_data_selection.py" />`（`src/content/topics/sft-peft/sft-data-selection.mdx`，显示了整个文件）：`2 failed`
- `在图上看。` 改成 `看图。`（`src/content/topics/sft-peft/sft-data-selection.mdx`，对比题的答案没写「在图上看」）：`2 failed`
- `related: [instruction-tuning, thinking-budget, data-curation, difficulty-curriculum]` 改成 `related: [thinking-budget, instruction-tuning, data-curation, difficulty-curriculum]`（`src/content/topics/sft-peft/sft-data-selection.mdx`，related 的顺序变了）：`2 failed`
- `这 1,000 道怎样挑、只用一个标准时差多少，见「SFT 数据：质量、数量与怎样挑」那一页。` 改成 ``（`src/content/topics/reasoning/thinking-budget.mdx`，去掉 thinking-budget 的指向）：`2 failed`
- `.cmp__board:not(:has(.cmp__panel, .cmp__legend)) { display: none; }` 改成 `.cmp__board:not(:has(.cmp__panel, .cmp__legend)) { }`（`src/styles/viz.css`，空的面板区又显示出来）：`2 failed`
- `    # @step:5 ` 改成 `    # `（`solutions/sft-peft/sft_data_selection.py`，k-center 那一步没有标出来）：`2 failed`

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  131 passed (131)`、`Tests  1192 passed (1192)`（本任务没有单元测试）；pytest `1034 passed`（多了 `test_sft_data_selection.py` 的 8 个）；`114 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（没有这个 venv 就跳过）
Expected：`1034 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test`
Expected：0 failed，`1568 passed`、`12 skipped`（本页的 spec 3 × 2 个，`samples.spec.ts` 按知识点数多 2 个）。跑完 `lsof -nP -iTCP:4397 -sTCP:LISTEN` 没有输出。

Run: `command grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 162、对比 96、计算 85、开放 101、手撕 75，共 519 题。

Run: `python3 -c 'import re;s=open("dist/index.html",encoding="utf-8").read();t=re.sub(r"<[^>]+>"," ",s);t=re.sub(r"\s+"," ",t);[print(m) for m in re.findall(r"(SFT 与 PEFT|手撕代码|预训练) (\d+ 个知识点 · \d+ 题|待补充)",t)]'`
Expected：`('预训练', '11 个知识点 · 60 题')`、`('SFT 与 PEFT', '3 个知识点 · 16 题')`、`('手撕代码', '90 个知识点 · 80 题')`。本页没有手撕题，但有「手撕」一节，`src/lib/site-model.ts` 的 `hasCoding` 把它算进「手撕代码」的知识点数，题数不变。

Run: `command grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少" src/content/topics/sft-peft solutions/sft-peft`
Expected：没有输出。

本页按 id 引用的论文都在 `papers` 里、`papers` 里的 arXiv 条目按 id 排好序，2026 年 6 月以后的 id 只出现在答案里：

```bash
f=src/content/topics/sft-peft/sft-data-selection.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
```

Expected：`sft-data-selection.mdx [] [] True` 和 `[]`。

每句话最多一个全角冒号：

Run: `python3 .superpowers/sdd/10c-logs/colons.py src/content/topics/sft-peft/sft-data-selection.mdx src/content/topics/sft-peft/instruction-tuning.mdx src/content/topics/pretraining/data-curation.mdx src/content/topics/rl-gym/difficulty-curriculum.mdx src/content/topics/pretraining/data-constrained-scaling.mdx`
Expected：没有输出。thinking-budget 原来就有一句（「Test-time compute scaling：顺序、并行与搜索」那一页说的顺序扩展…本页讲反过来的问题：…）有两个全角冒号，本计划加的句子不在里面，这一页不在上面的命令里。

- [ ] **Step 12: 量表格、公式和代码块**

起预览：`npx astro preview --port 4399 --host 127.0.0.1`（它自己转到后台，记下打印的 PID）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs sft-peft/sft-data-selection/ sft-peft/instruction-tuning/ reasoning/thinking-budget/ pretraining/data-curation/ rl-gym/difficulty-curriculum/ pretraining/data-constrained-scaling/; done`
Expected：两种配色一样。本页 `tables=[{"cw":760,"nat":644,"slack":116}] displays=5 cut=0 minDisplaySlack=454 pageOverflow=0`，390 下 `pageOverflow=0 scrollingDisplays=0`。改到的五页 1280 下都是 `cut=0`、`pageOverflow=0`（instruction-tuning 的表余 55px，其余四页没有表），390 下都是 `scrollingDisplays=0`。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs sft-peft/sft-data-selection/ sft-peft/instruction-tuning/ reasoning/thinking-budget/ pretraining/data-curation/ rl-gym/difficulty-curriculum/ pretraining/data-constrained-scaling/ sft-peft/`
Expected：1280 下每一页都是 `scrollingPre=[] scrollingAc=[]`。390 下代码块在自己的框里横向滚动，不算问题。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/12a-logs/slack390.mjs sft-peft/sft-data-selection/`（390、展开全部答案，量每个公式右边还剩多少）
Expected：`displays=5 min390=44`，没有 `LOW` 行。规划时 `LESS` 的式子第一版把两个梯度写在余弦里（$\cos(\nabla\ell(z';\theta_i), \Gamma(z,\theta_i))$），390 下只余 7px；改成 $g_i(z')$、$\Gamma_i(z)$ 并在「记号」里定义以后是 44px。

量完按 PID 停掉预览，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 人工看一遍**

1280 和 390、亮色和暗色各看一遍：维度表上面没有空的点阵框，五行五列都在框里，390 下表格在自己的框里横向滚动；「推导」一节的三个式子在 390 下不滚动；「手撕」一节的代码块只显示 region 里的五个函数，⚠️ 和 💡 各一个。thinking-budget 的 `budget-forcing` 答案、data-curation、difficulty-curriculum、data-constrained-scaling 的「直觉」最后一段，指向本页的标题都能点开。

- [ ] **Step 14: 提交**

```bash
git add solutions/sft-peft/sft_data_selection.py solutions/sft-peft/test_sft_data_selection.py src/content/topics/sft-peft/sft-data-selection.mdx tests/e2e/sft-data-selection.spec.ts src/content/topics/sft-peft/instruction-tuning.mdx tests/e2e/instruction-tuning.spec.ts src/content/topics/reasoning/thinking-budget.mdx src/content/topics/pretraining/data-curation.mdx src/content/topics/rl-gym/difficulty-curriculum.mdx src/content/topics/pretraining/data-constrained-scaling.mdx tests/e2e/data-curation.spec.ts tests/e2e/difficulty-curriculum.spec.ts README.md
git commit -m "feat: sft-data-selection topic, the third page of the sft-peft module, with less-is-more and its premises (LIMA's 1,000 examples on a 65B base and its 7B ablations on diversity, quality and quantity, s1's 59,029 to 1,000 with the quality-only, domain-only and longest-only baselines on AIME24 and 59K at 53.3, LIMO's 800 in v2 and v3 and 817 in v1, 2,000 at 69.6 in v3, the hypothesis named as the authors'), a table-only Compare of random, strong-model scoring, IFD, LESS and diversity sampling on what each needs, the cost of one pass, what it favours, the fractions reported and the known failures, with every fraction tied to its pool, target and model (AlpaGasus's 9,229 of 52,002 at 4.5 and above, deita's 6K, IFD's 5% of Alpaca and 10% of WizardLM on LLaMA-7B, LESS's 5% for MMLU, TydiQA and BBH), the IFD ratio (2308.12032 eq. 5), the LESS influence (2402.04333 def. 3.1) and the k-center objective with the greedy 2-approximation as Sener and Savarese state it, the calculation question (0.4, 0.9 and 1.1, C dropped and B picked, the loss alone picking C), 2503.01807's pools of 5.8M and 4.8M where most methods fall below balanced random and RDS+ stays best, the longest-1k baseline with judges favouring length (2404.04475), and long-CoT SFT repeating 400 examples for 128 epochs against 51,200 for one (2602.11149) set against repetition in pretraining; window papers only in follow-ups; in NumPy bigram counts, the add-one smoothed answer NLL, IFD, select_by_ifd and greedy k-center that rejects a start outside the points, an optional solution without a 手撕 question, tested on both Pythons (k = 1, a one-token answer, the smoothed terms, IFD near 0.617 when the instruction helps and above 1 when it misleads, an IFD of exactly 1 kept, ties by index, the farthest point each time, the radius within twice the brute-force optimum, 0.4, 0.9 and 1.1), and E2E; instruction-tuning, thinking-budget, data-curation, difficulty-curriculum and data-constrained-scaling point here, and the first four list it as related"
```

---

### Task 5: sft-data-synthesis 的 Explorable（`RejectionExplorer`）

**推荐模型：** standard（三个新文件照抄；CSS 末尾追加；README 两处按原文替换）

**Files:**
- Create: `src/lib/rejection-sampling.ts`、`src/components/viz/RejectionExplorer.tsx`、`tests/unit/rejection-sampling.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `rsx__` 一节）、`README.md`（图组件清单、联动 key）

**Interfaces:**
- Consumes：`Explorable`（`src/components/viz/Explorable.tsx`，只有滑块，开关写成 0 到 1 的滑块）、`Board`（`src/components/viz/primitives/Board.tsx`）；全站的联动高亮（`data-hl`）；Task 2 在 README 里加的 `ChatTemplateStepper` 一条和 chat-template 的联动 key。
- Produces：
  - `src/lib/rejection-sampling.ts`：`RS_P`（20 个通过率）、`RS_KS`、`RS_K_INIT`、`RS_CAPS`（`null` 是不限）、`RS_CAP_INIT`、`RS_EXTRA`（2）、`RS_BANDS`、`RS_BAND_NAMES`；`rsPow(x, n)`（循环乘）、`rsBand(p)`（`easy`、`mid`、`hard`）、`rsKeepProb(p, n)`、`rsCappedMean(p, n, cap)`、`rsPrompt(p, k, cap, resample)`（返回 `{ p, band, base, keep, kept, samples }`）、`rsTotals(k, cap, resample)`（返回 `rows`、`prompts`、`hardPrompts`、`kept`、`hardKept`、`hardShare`、`samples`）、`rsBandCounts()`、`rsReadouts(k, cap, resample)`（五个字符串 `prompts`、`hard`、`kept`、`share`、`samples`）、`rsFmtCap`；几何 `RSX`、`rsxY`、`rsxBarX`、`rsxStack`、`rsShares`。坏的通过率抛 `pass rate … must be in [0, 1]`，坏的 `n`、`k` 抛 `… must be a non-negative integer`，坏的上限抛 `cap = … must be a positive integer or null`。
  - `src/components/viz/RejectionExplorer.tsx`：命名导出 `RejectionPlot({ k, cap, resample })`、默认导出 `RejectionExplorer`（页面里用 `client:visible`），滑块的 key 是 `k`、`c`、`r`，名字是「采样数 k」「最多留几条」「补采 2k 个」（开关的值是「开」「关」，初值「关」）。
  - 联动 key：`keep`（20 根柱和第一行读数）、`resample`（补采多留下的一截和图例，打开补采时才画）、`cap`（第二行读数）、`hard`（两根堆叠柱的难题一段和第三行读数）、`budget`（第四行读数）。Task 6 的解法给这五个 key 各挂一行代码。
  - 类名（Task 6 的 E2E 用）：`rsx`（`data-k`、`data-cap`、`data-resample`）、`rsx__bars`、`rsx__bar`（`data-i`）、`rsx__bar--{easy,mid,hard}`、`rsx__extras`、`rsx__extra`、`rsx__extra--{easy,mid,hard}`、`rsx__stack--{prompts,kept}`、`rsx__seg`、`rsx__seg--dead`、`rsx__key`、`rsx__swatch`、`rsx__swatch--dead`、`rsx__row`，读数的 `b[data-v]`（`prompts`、`hard`、`kept`、`share`、`samples`）。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/rejection-sampling.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import RejectionExplorer, { RejectionPlot } from '../../src/components/viz/RejectionExplorer';
import {
  RS_BAND_NAMES,
  RS_CAP_INIT,
  RS_CAPS,
  RS_EXTRA,
  RS_K_INIT,
  RS_KS,
  RS_P,
  RSX,
  rsBand,
  rsBandCounts,
  rsCappedMean,
  rsFmtCap,
  rsKeepProb,
  rsPow,
  rsPrompt,
  rsReadouts,
  rsShares,
  rsTotals,
  rsxBarX,
  rsxStack,
  rsxY,
} from '../../src/lib/rejection-sampling';

type Cap = number | null;
const render = (k: number, cap: Cap, resample: boolean) => renderToStaticMarkup(<RejectionPlot k={k} cap={cap} resample={resample} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const readouts = (html: string) => ['prompts', 'hard', 'kept', 'share', 'samples'].map((key) => v(html, key));
const HARD = RS_P.map((p, i) => [p, i] as const).filter(([p]) => p < 0.1).map(([, i]) => i);

/** 把 n 次采样的 2^n 种对错逐个列出来：返回 (答对的个数, 概率) */
function outcomes(p: number, n: number): [number, number][] {
  const out: [number, number][] = [];
  for (let m = 0; m < 1 << n; m++) {
    let pr = 1;
    let ok = 0;
    for (let i = 0; i < n; i++) {
      if ((m >> i) & 1) {
        pr *= p;
        ok++;
      } else pr *= 1 - p;
    }
    out.push([ok, pr]);
  }
  return out;
}
const cappedByEnum = (p: number, n: number, cap: Cap) => outcomes(p, n).reduce((a, [ok, pr]) => a + pr * Math.min(ok, cap ?? Infinity), 0);

describe('the toy prompts', () => {
  it('20 pass rates from 0.9 down to 0.02, five easy, seven medium and eight hard', () => {
    expect(RS_P).toHaveLength(20);
    expect([RS_P[0], RS_P[19]]).toEqual([0.9, 0.02]);
    for (let i = 1; i < 20; i++) expect(RS_P[i]).toBeLessThanOrEqual(RS_P[i - 1]);
    expect(rsBandCounts()).toEqual({ easy: 5, mid: 7, hard: 8 });
    // 档的边界：0.5 算易，0.1 算中，低于 0.1 才是难
    expect([rsBand(0.5), rsBand(0.4999), rsBand(0.1), rsBand(0.0999), rsBand(0)]).toEqual(['easy', 'mid', 'mid', 'hard', 'hard']);
    expect(HARD).toEqual([12, 13, 14, 15, 16, 17, 18, 19]);
    expect(RS_BAND_NAMES).toEqual({ easy: '易', mid: '中', hard: '难' });
    expect(() => rsBand(1.2)).toThrow('pass rate 1.2');
    expect(() => rsBand(-0.1)).toThrow('pass rate -0.1');
    expect(() => rsBand(Number.NaN)).toThrow('pass rate NaN');
    expect(rsBand(1)).toBe('easy');
    expect([RS_KS, RS_K_INIT, RS_CAPS, RS_CAP_INIT, RS_EXTRA]).toEqual([[1, 2, 4, 8, 16, 32, 64], 3, [1, 2, 4, 8, null], 4, 2]);
    expect(RS_CAPS.map(rsFmtCap)).toEqual(['1', '2', '4', '8', '不限']);
  });
});

describe('the expectations', () => {
  it('the keep probability is 1 − (1 − p)^n: p itself at n = 1, 0.81 at p = 0.1 and n = 16, not p^n or 1 − p^n', () => {
    for (const p of RS_P) expect(rsKeepProb(p, 1)).toBeCloseTo(p, 15);
    expect(rsKeepProb(0.1, 16).toFixed(4)).toBe('0.8147');
    // 循环乘出来的幂和 Math.pow 只差最后几位
    for (const p of [0.02, 0.3, 0.9]) for (const n of [1, 8, 64]) expect(rsKeepProb(p, n)).toBeCloseTo(1 - Math.pow(1 - p, n), 14);
    expect(rsKeepProb(0.5, 2)).toBe(0.75);
    expect(rsKeepProb(0.1, 2)).toBeCloseTo(0.19, 15);
    expect([rsKeepProb(0, 8), rsKeepProb(1, 8), rsKeepProb(0.3, 0)]).toEqual([0, 1, 0]);
    expect(rsPow(3, 4)).toBe(81);
    expect(rsPow(0, 0)).toBe(1);
    expect(() => rsKeepProb(-0.1, 2)).toThrow('pass rate -0.1');
    expect(() => rsKeepProb(1.1, 2)).toThrow('pass rate 1.1');
    expect(() => rsKeepProb(Number.NaN, 2)).toThrow('pass rate NaN');
    expect(() => rsKeepProb(0.5, 1.5)).toThrow('n = 1.5');
    expect(() => rsKeepProb(0.5, -1)).toThrow('n = -1');
  });

  it('the capped mean E[min(X, cap)] matches listing every outcome, is np without a cap and the keep probability at cap 1', () => {
    for (const p of [0, 0.03, 0.3, 0.9, 1])
      for (const n of [1, 3, 6, 10])
        for (const cap of [1, 2, 4, 8, null]) expect(rsCappedMean(p, n, cap)).toBeCloseTo(cappedByEnum(p, n, cap), 12);
    expect(rsCappedMean(0.3, 8, null)).toBeCloseTo(2.4, 14);
    expect(rsCappedMean(0.3, 8, 8)).toBe(rsCappedMean(0.3, 8, null));
    expect(rsCappedMean(0.3, 8, 2).toFixed(6)).toBe('1.687054');
    for (const p of RS_P) expect(rsCappedMean(p, 16, 1)).toBeCloseTo(rsKeepProb(p, 16), 14);
    // 上限越大留得越多，但不超过 np，也不超过上限
    for (const p of [0.05, 0.5]) {
      const m = [1, 2, 4, 8].map((c) => rsCappedMean(p, 32, c));
      for (let i = 1; i < 4; i++) expect(m[i]).toBeGreaterThan(m[i - 1]);
      for (const [i, c] of [1, 2, 4, 8].entries()) expect(m[i]).toBeLessThanOrEqual(Math.min(32 * p, c) + 1e-12);
    }
    expect(rsCappedMean(0.4, 0, 2)).toBe(0);
    expect(() => rsCappedMean(0.4, 4, 0)).toThrow('cap = 0');
    expect(() => rsCappedMean(0.4, 4, 1.5)).toThrow('cap = 1.5');
    expect(() => rsCappedMean(0.4, 4, Number.NaN)).toThrow('cap = NaN');
    expect(() => rsCappedMean(0.4, -1, 2)).toThrow('n = -1');
    expect(rsCappedMean(0.4, 1, 1)).toBe(0.4);
  });

  it('resampling draws 2k more only when the first k keep nothing; listing the 2^(3k) outcomes gives the same numbers', () => {
    for (const p of [0.05, 0.3, 0.8])
      for (const cap of [1, 2, null]) {
        const k = 2;
        let kept = 0;
        let samples = 0;
        let keep = 0;
        for (const [first, pr1] of outcomes(p, k)) {
          if (first > 0) {
            kept += pr1 * Math.min(first, cap ?? Infinity);
            samples += pr1 * k;
            keep += pr1;
            continue;
          }
          for (const [second, pr2] of outcomes(p, RS_EXTRA * k)) {
            kept += pr1 * pr2 * Math.min(second, cap ?? Infinity);
            samples += pr1 * pr2 * 3 * k;
            if (second > 0) keep += pr1 * pr2;
          }
        }
        const r = rsPrompt(p, k, cap, true);
        expect(r.kept).toBeCloseTo(kept, 12);
        expect(r.samples).toBeCloseTo(samples, 12);
        expect(r.keep).toBeCloseTo(keep, 12);
        expect(r.base).toBeCloseTo(rsKeepProb(p, k), 15);
      }
    // 不补采时，留下的概率就是第一轮的，采样数就是 k
    const off = rsPrompt(0.05, 8, null, false);
    expect([off.keep, off.samples]).toEqual([off.base, 8]);
    expect(off.kept).toBeCloseTo(0.4, 15);
    // 补采只会多留：留下的概率是 1 − (1 − p)^(3k)
    for (const p of RS_P) {
      const on = rsPrompt(p, 8, 1, true);
      expect(on.keep).toBeCloseTo(rsKeepProb(p, 24), 15);
      expect(on.keep).toBeGreaterThanOrEqual(on.base);
    }
    expect(() => rsPrompt(0.5, -1, null, false)).toThrow('k = -1');
    expect(() => rsPrompt(Number.NaN, 8, null, false)).toThrow('pass rate NaN');
    // k = 0 是允许的：什么都不采，补采也是 0 个
    expect(rsPrompt(0.5, 0, null, true)).toEqual({ p: 0.5, band: 'easy', base: 0, keep: 0, kept: 0, samples: 0 });
  });

  it('the hard share is over kept samples: 6.3% at every k without a cap, the same as over prompts only at cap 1', () => {
    const sumP = RS_P.reduce((a, p) => a + p, 0);
    const hardP = HARD.reduce((a, i) => a + RS_P[i], 0);
    for (const k of RS_KS) expect(rsTotals(k, null, false).hardShare).toBeCloseTo(hardP / sumP, 12);
    expect((100 * (hardP / sumP)).toFixed(1)).toBe('6.3');
    for (const k of RS_KS) {
      const t = rsTotals(k, 1, false);
      expect(t.hardShare).toBeCloseTo(t.hardPrompts / t.prompts, 12);
    }
    // 不设上限时两种算法差得很远：保留的样本里 6.3%，留下样本的题里 17.7%
    const t = rsTotals(8, null, false);
    expect((100 * t.hardShare).toFixed(1)).toBe('6.3');
    expect((100 * (t.hardPrompts / t.prompts)).toFixed(1)).toBe('17.7');
    expect(t.kept).toBeCloseTo(8 * sumP, 12);
    expect(t.samples).toBe(160);
    expect(t.rows).toHaveLength(20);
    expect(t.hardKept).toBeCloseTo(8 * hardP, 12);
    // 难题在留下样本的题里的份额随 k 变大，补采再往上推
    const byK = RS_KS.map((k) => rsTotals(k, 1, false).hardShare);
    for (let i = 1; i < byK.length; i++) expect(byK[i]).toBeGreaterThan(byK[i - 1]);
    for (const k of RS_KS) expect(rsTotals(k, 1, true).hardShare).toBeGreaterThan(rsTotals(k, 1, false).hardShare);
  });

  it('the readouts at the start and at the ends of the sliders (the same strings as sft_data_synthesis.py)', () => {
    expect(rsReadouts(8, null, false)).toEqual({ prompts: '12.9', hard: '2.3', kept: '42.9', share: '6.3%', samples: '160.0' });
    const table: [number, Cap, boolean, string[]][] = [
      [8, null, false, ['12.9', '2.3', '42.9', '6.3%', '160.0']],
      [8, null, true, ['16.7', '4.8', '49.8', '12.6%', '274.2']],
      [8, 1, false, ['12.9', '2.3', '12.9', '17.7%', '160.0']],
      [8, 2, false, ['12.9', '2.3', '21.8', '12.3%', '160.0']],
      [1, null, false, ['5.4', '0.3', '5.4', '6.3%', '20.0']],
      [1, 1, true, ['9.2', '1.0', '9.2', '10.5%', '49.3']],
      [4, 4, false, ['10.3', '1.3', '21.4', '6.3%', '80.0']],
      [16, 2, true, ['18.5', '6.5', '32.0', '28.3%', '468.6']],
      [32, 8, true, ['19.6', '7.6', '96.5', '16.3%', '799.5']],
      [64, 1, false, ['19.0', '7.0', '19.0', '37.0%', '1280.0']],
      [64, 1, true, ['20.0', '8.0', '20.0', '39.9%', '1402.9']],
      [64, null, true, ['20.0', '8.0', '346.3', '7.2%', '1402.9']],
    ];
    for (const [k, cap, rs, want] of table) expect(readouts(render(k, cap, rs)), `${k} ${cap} ${rs}`).toEqual(want);
  });

  it('no readout of the 70 slider positions lies near a rounding midpoint', () => {
    // 两个孪生的每一步是同样的加法和乘法；离进位的中点远，保留一位小数时不会因为最后一位进得不一样
    for (const k of RS_KS)
      for (const cap of RS_CAPS)
        for (const rs of [false, true]) {
          const t = rsTotals(k, cap, rs);
          for (const x of [t.prompts, t.hardPrompts, t.kept, 100 * t.hardShare, t.samples]) {
            const frac = (x * 10) % 1;
            expect(Math.abs(frac - 0.5), `${k} ${cap} ${rs} ${x}`).toBeGreaterThan(1e-3);
          }
        }
  });
});

describe('the plot', () => {
  it('20 bars of 7px in 10px slots, as tall as the keep probability; the axis runs from 0 to 1', () => {
    expect(rsxY(0)).toBe(RSX.TOP + RSX.PH);
    expect(rsxY(1)).toBe(RSX.TOP);
    expect(rsxY(0.5)).toBe(RSX.TOP + RSX.PH / 2);
    expect([rsxBarX(0), rsxBarX(19)]).toEqual([RSX.X0 + 1.5, RSX.X0 + 191.5]);
    expect(() => rsxY(1.01)).toThrow('value 1.01');
    expect(() => rsxY(-0.01)).toThrow('value -0.01');
    expect(() => rsxBarX(20)).toThrow('prompt 20');
    expect(() => rsxBarX(-1)).toThrow('prompt -1');
    expect(() => rsxBarX(1.5)).toThrow('prompt 1.5');
    const html = render(8, null, false);
    expect(count(html, /class="rsx__bar rsx__bar--/g)).toBe(20);
    expect(count(html, /class="rsx__bar rsx__bar--easy"/g)).toBe(5);
    expect(count(html, /class="rsx__bar rsx__bar--mid"/g)).toBe(7);
    expect(count(html, /class="rsx__bar rsx__bar--hard"/g)).toBe(8);
    const t = rsTotals(8, null, false);
    const y = rsxY(t.rows[19].base);
    expect(html).toContain(`<rect class="rsx__bar rsx__bar--hard" data-i="19" x="${rsxBarX(19)}" y="${y}" width="7" height="${Number((RSX.TOP + RSX.PH - y).toFixed(2))}"></rect>`);
    expect(html).toContain('<g class="rsx__bars" data-hl="keep">');
    // 柱高跟着 k 变：p = 0.02 在 k = 8 时是 14.9%，k = 64 时是 72.5%
    expect((RSX.TOP + RSX.PH - rsxY(rsTotals(64, null, false).rows[19].base)) / RSX.PH).toBeCloseTo(0.725, 2);
    expect((RSX.TOP + RSX.PH - y) / RSX.PH).toBeCloseTo(0.149, 2);
    expect(t.rows[18].base).toBe(t.rows[19].base);
    // 70 个设定下柱都从左到右不升，补采以后的高度也不升
    for (const k of RS_KS)
      for (const cap of RS_CAPS)
        for (const rs of [false, true]) {
          const rows = rsTotals(k, cap, rs).rows;
          for (let i = 1; i < 20; i++) {
            expect(rows[i].base, `${k} ${cap} ${rs} ${i}`).toBeLessThanOrEqual(rows[i - 1].base);
            expect(rows[i].keep, `${k} ${cap} ${rs} ${i}`).toBeLessThanOrEqual(rows[i - 1].keep);
          }
        }
    expect(html).not.toContain('<!--');
  });

  it('resampling adds a dashed piece on top of each bar and a legend entry, both on the resample key', () => {
    expect(render(8, null, false)).not.toContain('rsx__extra');
    const html = render(8, null, true);
    expect(count(html, /class="rsx__extra rsx__extra--/g)).toBe(20);
    expect(html).toContain('<g class="rsx__extras" data-hl="resample">');
    expect(html).toContain('<g class="rsx__key" data-hl="resample">');
    expect(html).toContain('补采以后多留下的');
    const r = rsTotals(8, null, true).rows[19];
    expect(html).toContain(`<rect class="rsx__extra rsx__extra--hard" data-i="19" x="${rsxBarX(19)}" y="${rsxY(r.keep)}" width="7" height="${Number((rsxY(r.base) - rsxY(r.keep)).toFixed(2))}"></rect>`);
    // k = 8 时容易的 5 道题第一轮几乎都留下了，补采的一截不到 1 个单位；难题的一截都在 10 个单位以上
    const rows = rsTotals(8, null, true).rows;
    for (const [i, q] of rows.entries()) {
      const h = rsxY(q.base) - rsxY(q.keep);
      if (q.band === 'easy') expect(h, `${i}`).toBeLessThan(1);
      if (q.band === 'hard') expect(h, `${i}`).toBeGreaterThan(10);
    }
    // 补采不改第一轮的柱
    expect(html).toContain(`y="${rsxY(r.base)}" width="7" height="${Number((RSX.TOP + RSX.PH - rsxY(r.base)).toFixed(2))}"`);
  });

  it('two stacked bars: the bands among the 20 prompts (25%, 35%, 40%) and among the kept samples; the hard pieces carry the hard key', () => {
    const t = rsTotals(8, null, false);
    const sh = rsShares(t);
    expect(sh.prompts).toEqual({ easy: 0.25, mid: 0.35, hard: 0.4 });
    expect(sh.kept.hard).toBe(t.hardShare);
    expect(sh.kept.easy + sh.kept.mid + sh.kept.hard).toBeCloseTo(1, 14);
    const segs = rsxStack(sh.prompts);
    expect(segs.map((s) => s.band)).toEqual(['easy', 'mid', 'hard']);
    expect(segs).toEqual([
      { band: 'easy', y: 133, h: 35 },
      { band: 'mid', y: 84, h: 49 },
      { band: 'hard', y: 28, h: 56 },
    ]);
    const kept = rsxStack(sh.kept);
    expect(kept[2].y).toBe(RSX.TOP);
    expect(kept.reduce((a, s) => a + s.h, 0)).toBeCloseTo(RSX.PH, 1);
    const html = render(8, null, false);
    expect(count(html, /data-hl="hard"/g)).toBe(3);
    expect(html).toContain(`<rect class="rsx__seg rsx__bar--hard" data-hl="hard" x="${RSX.SX[0]}" y="28" width="${RSX.SW}" height="56"></rect>`);
    expect(html).toContain(`<rect class="rsx__seg rsx__bar--hard" data-hl="hard" x="${RSX.SX[1]}" y="${kept[2].y}" width="${RSX.SW}" height="${kept[2].h}"></rect>`);
    expect(count(html, /rsx__seg--dead/g)).toBe(4);
    expect(html.indexOf('rsx__stack--prompts')).toBeLessThan(html.indexOf('rsx__stack--kept'));
    expect(html).toContain('>题目</text>');
    expect(html).toContain('>样本</text>');
  });

  it('four readout rows on the keep, cap, hard and budget keys, the legend and the axis note', () => {
    const html = render(8, null, false);
    const rows = [...html.matchAll(/<p class="rsx__row" data-hl="([a-z]+)">/g)].map((m) => m[1]);
    expect(rows).toEqual(['keep', 'cap', 'hard', 'budget']);
    expect(html).toContain('道（共 8 道）');
    expect(html).toContain('（占题目的 40%）');
    expect(count(html, /class="rsx__swatch rsx__swatch--dead rsx__bar--/g)).toBe(3);
    const legend = [...html.matchAll(/rsx__swatch--dead rsx__bar--([a-z]+)"[^>]*><\/rect><text class="rsx__name"[^>]*>([^<]+)</g)].map((m) => `${m[1]} ${m[2]}`);
    expect(legend).toEqual(['easy 易', 'mid 中', 'hard 难']);
    expect(html).toContain('横轴是 20 道题（通过率从高到低），柱高是这道题留下样本的概率');
    expect(html).toContain('aria-label="每道题采 8 个、留的条数不限、不补采：留下样本的题（期望）12.9 道，难题占保留样本的 6.3%"');
    expect(render(16, 2, true)).toContain('aria-label="每道题采 16 个、最多留 2 条、补采：留下样本的题（期望）18.5 道，难题占保留样本的 28.3%"');
  });

  it('the explorer starts at k = 8, no cap and no resampling, with the three slider labels', () => {
    const html = renderToStaticMarkup(<RejectionExplorer />);
    expect([...html.matchAll(/<span>([^<]*)<\/span>/g)].map((m) => m[1])).toEqual(['采样数 k', '最多留几条', '补采 2k 个']);
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((m) => m[1])).toEqual(['8', '不限', '关']);
    expect(html).toContain('data-k="8" data-cap="不限" data-resample="0"');
    expect(html).toContain('一条都没留下的题再采 2k 个');
    expect(html).toContain('示意');
    expect(readouts(html)).toEqual(['12.9', '2.3', '42.9', '6.3%', '160.0']);
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/rejection-sampling.test.tsx`
Expected：`Error: Cannot find module '../../src/components/viz/RejectionExplorer'`，`Test Files  1 failed (1)`。

- [ ] **Step 3: 通过率、期望和几何**

新建 `src/lib/rejection-sampling.ts`：

```ts
/**
 * sft-data-synthesis 页 Explorable 的数据（示意）：20 道题的通过率 p（采一个回答、答对的概率），从 0.9 降到 0.02。
 * 每道题采 k 个回答，留下答对的，每道题最多留 cap 条（null 是不限）；打开补采时，一条都没留下的题再采 2k 个。
 * 全部是二项分布上的精确期望，幂按循环乘出来，没有随机数。
 * 和 solutions/sft-peft/sft_data_synthesis.py 一一对应（keep_prob、capped_mean、prompt_stats、totals、figure_readouts）。
 */

/** 20 道题的通过率，按从高到低排 */
export const RS_P: readonly number[] = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.12, 0.1, 0.08, 0.07, 0.05, 0.04, 0.03, 0.03, 0.02, 0.02];
/** 「采样数 k」的滑块（每道题采几个）：7 档，初值 8 */
export const RS_KS: readonly number[] = [1, 2, 4, 8, 16, 32, 64];
export const RS_K_INIT = 3;
/** 「最多留几条」的滑块（每道题）：5 档，null 是不限，初值不限 */
export const RS_CAPS: readonly (number | null)[] = [1, 2, 4, 8, null];
export const RS_CAP_INIT = 4;
/** 「补采 2k 个」的开关：一条都没留下的题再采 RS_EXTRA × k 个 */
export const RS_EXTRA = 2;

export type RsBand = 'easy' | 'mid' | 'hard';
export const RS_BANDS: readonly RsBand[] = ['easy', 'mid', 'hard'];
export const RS_BAND_NAMES: Record<RsBand, string> = { easy: '易', mid: '中', hard: '难' };

function checkP(p: number): void {
  if (!(p >= 0 && p <= 1)) throw new Error(`pass rate ${p} must be in [0, 1]`);
}

function checkN(n: number, name: string): void {
  if (!(Number.isInteger(n) && n >= 0)) throw new Error(`${name} = ${n} must be a non-negative integer`);
}

function checkCap(cap: number | null): void {
  if (cap !== null && !(Number.isInteger(cap) && cap >= 1)) throw new Error(`cap = ${cap} must be a positive integer or null`);
}

/** x 的 n 次方，按循环乘出来（两个孪生的每一步都是同样的乘法，结果逐位一样） */
export function rsPow(x: number, n: number): number {
  checkN(n, 'n');
  let r = 1;
  for (let i = 0; i < n; i++) r *= x;
  return r;
}

/** 易：p ≥ 0.5；中：0.1 ≤ p < 0.5；难：p < 0.1 */
export function rsBand(p: number): RsBand {
  checkP(p);
  if (p >= 0.5) return 'easy';
  if (p >= 0.1) return 'mid';
  return 'hard';
}

/** 采 n 个、留下样本的概率：n 个都答错的概率是 (1 − p)^n */
export function rsKeepProb(p: number, n: number): number {
  checkP(p);
  return 1 - rsPow(1 - p, n);
}

/**
 * 采 n 个、答对的个数 X ~ Binomial(n, p)，每道题最多留 cap 条时留下的条数的期望 E[min(X, cap)]。
 * cap 是 null（不限）或不小于 n 时就是 np；否则 E[min(X, cap)] = Σ_{j=0}^{cap−1} P(X > j)，只用到分布的前 cap 项。
 */
export function rsCappedMean(p: number, n: number, cap: number | null): number {
  checkP(p);
  checkN(n, 'n');
  checkCap(cap);
  if (cap === null || cap >= n) return n * p;
  const q = 1 - p;
  let c = 1;
  let cdf = 0;
  let total = 0;
  for (let j = 0; j < cap; j++) {
    if (j > 0) c = (c * (n - j + 1)) / j;
    cdf += c * rsPow(p, j) * rsPow(q, n - j);
    total += 1 - cdf;
  }
  return total;
}

export interface RsPrompt {
  p: number;
  band: RsBand;
  /** 只采第一轮的 k 个时留下样本的概率 */
  base: number;
  /** 算上补采以后留下样本的概率（不补采时等于 base） */
  keep: number;
  /** 留下的条数的期望 */
  kept: number;
  /** 采样数的期望 */
  samples: number;
}

/** 一道题：先采 k 个；补采时，第一轮一条都没留下（概率 (1 − p)^k）再采 2k 个 */
export function rsPrompt(p: number, k: number, cap: number | null, resample: boolean): RsPrompt {
  checkN(k, 'k');
  const extra = resample ? RS_EXTRA * k : 0;
  const miss = rsPow(1 - p, k);
  return {
    p,
    band: rsBand(p),
    base: rsKeepProb(p, k),
    keep: rsKeepProb(p, k + extra),
    kept: rsCappedMean(p, k, cap) + miss * rsCappedMean(p, extra, cap),
    samples: k + miss * extra,
  };
}

export interface RsTotals {
  rows: RsPrompt[];
  /** 留下样本的题数的期望，其中难题的 */
  prompts: number;
  hardPrompts: number;
  /** 留下的条数的期望，其中难题的 */
  kept: number;
  hardKept: number;
  /** 难题在保留的样本里的占比：两个期望之比（不是在留下样本的题里的占比） */
  hardShare: number;
  /** 采样数的期望 */
  samples: number;
}

/** 20 道题加起来（从左到右依次加） */
export function rsTotals(k: number, cap: number | null, resample: boolean, ps: readonly number[] = RS_P): RsTotals {
  const rows = ps.map((p) => rsPrompt(p, k, cap, resample));
  const sum = (f: (r: RsPrompt) => number, only?: RsBand) => rows.reduce((a, r) => (only && r.band !== only ? a : a + f(r)), 0);
  const kept = sum((r) => r.kept);
  const hardKept = sum((r) => r.kept, 'hard');
  return {
    rows,
    prompts: sum((r) => r.keep),
    hardPrompts: sum((r) => r.keep, 'hard'),
    kept,
    hardKept,
    hardShare: hardKept / kept,
    samples: sum((r) => r.samples),
  };
}

/** 各档的题数：易 5、中 7、难 8 */
export function rsBandCounts(ps: readonly number[] = RS_P): Record<RsBand, number> {
  const out: Record<RsBand, number> = { easy: 0, mid: 0, hard: 0 };
  for (const p of ps) out[rsBand(p)] += 1;
  return out;
}

export interface RsReadouts {
  prompts: string;
  hard: string;
  kept: string;
  share: string;
  samples: string;
}

/** 读数：期望都保留一位小数，占比是一位小数的百分数（滑块的 70 种组合里没有落在进位中点附近的数） */
export function rsReadouts(k: number, cap: number | null, resample: boolean): RsReadouts {
  const t = rsTotals(k, cap, resample);
  return {
    prompts: t.prompts.toFixed(1),
    hard: t.hardPrompts.toFixed(1),
    kept: t.kept.toFixed(1),
    share: `${(100 * t.hardShare).toFixed(1)}%`,
    samples: t.samples.toFixed(1),
  };
}

export const rsFmtCap = (cap: number | null): string => (cap === null ? '不限' : String(cap));

/**
 * 几何：左边 20 根柱从 x = 34 起（左边留给纵轴的刻度，100% 的字最左到 x ≈ 5），每根占 10px、宽 7px，柱高是留下样本的概率（0 到 1，线性）；
 * 右边两根堆叠柱，三档在 20 道题里的占比和在保留的样本（期望）里的占比，从下到上是易、中、难。图例一行在 y = 12，画图区从 y = 28 到 168。
 */
export const RSX = { W: 346, H: 202, X0: 34, TOP: 28, PH: 140, SLOT: 10, BAR: 7, SX: [252, 298] as const, SW: 32 } as const;

const r2 = (v: number) => Number(v.toFixed(2));

export function rsxY(v: number): number {
  if (!(v >= 0 && v <= 1)) throw new Error(`value ${v} is outside the plot`);
  return r2(RSX.TOP + RSX.PH - v * RSX.PH);
}

export function rsxBarX(i: number): number {
  if (!(Number.isInteger(i) && i >= 0 && i < RS_P.length)) throw new Error(`prompt ${i} out of range`);
  return r2(RSX.X0 + i * RSX.SLOT + (RSX.SLOT - RSX.BAR) / 2);
}

export interface RsSeg {
  band: RsBand;
  y: number;
  h: number;
}

/** 一根堆叠柱：shares 是易、中、难的占比（加起来是 1），从下往上堆 */
export function rsxStack(shares: Record<RsBand, number>): RsSeg[] {
  const out: RsSeg[] = [];
  let acc = 0;
  for (const band of RS_BANDS) {
    const lo = rsxY(Math.min(1, acc));
    acc += shares[band];
    const hi = rsxY(Math.min(1, acc));
    out.push({ band, y: hi, h: r2(lo - hi) });
  }
  return out;
}

/** 两根堆叠柱的占比：题目按题数，样本按留下的条数的期望 */
export function rsShares(t: RsTotals): { prompts: Record<RsBand, number>; kept: Record<RsBand, number> } {
  const n = rsBandCounts();
  const kept: Record<RsBand, number> = { easy: 0, mid: 0, hard: 0 };
  for (const r of t.rows) kept[r.band] += r.kept;
  const total = RS_P.length;
  return {
    prompts: { easy: n.easy / total, mid: n.mid / total, hard: n.hard / total },
    kept: { easy: kept.easy / t.kept, mid: kept.mid / t.kept, hard: kept.hard / t.kept },
  };
}
```

左边留出 34px 给纵轴的刻度：规划时 `X0` 是 30，1280 下「100%」的字左边离画板只剩 1.5px，Task 6 的 E2E（字不出画板）查了出来，改成 34 以后约 5px。

- [ ] **Step 4: 组件**

新建 `src/components/viz/RejectionExplorer.tsx`：

```tsx
import { RS_BAND_NAMES, RS_BANDS, RS_CAP_INIT, RS_CAPS, RS_EXTRA, RS_K_INIT, RS_KS, RS_P, RSX, rsBandCounts, rsFmtCap, rsReadouts, rsShares, rsTotals, rsxBarX, rsxStack, rsxY } from '../../lib/rejection-sampling';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  k: number;
  /** 每道题最多留几条，null 是不限 */
  cap: number | null;
  resample: boolean;
}

const ROW = 12;
const Y_TICKS = [0, 0.5, 1];
const LEGEND_X = { easy: 4, mid: 44, hard: 84 } as const;

/**
 * 左边 20 根柱是 20 道题（通过率从高到低），柱高是这道题留下样本的概率，颜色按难度分档；补采时，补采多留下的一截画在柱顶，虚线框。
 * 右边两根堆叠柱是三档在 20 道题里和在保留的样本（期望）里的占比。
 * 联动 key：keep（20 根柱和第一行读数 ↔ sft_data_synthesis.py 里 keep_prob 的 return）、resample（补采多留下的一截和图例 ↔ prompt_stats 里补采的一行）、
 * cap（第二行读数 ↔ capped_mean 里按上限截断的一行）、hard（两根堆叠柱的难题一段和第三行读数 ↔ totals 里算占比的一行）、budget（第四行读数 ↔ prompt_stats 里采样数的一行）。
 */
export function RejectionPlot({ k, cap, resample }: Props) {
  const t = rsTotals(k, cap, resample);
  const rd = rsReadouts(k, cap, resample);
  const sh = rsShares(t);
  const n = rsBandCounts();
  const base = RSX.TOP + RSX.PH;
  const stacks = [
    { key: 'prompts', name: '题目', segs: rsxStack(sh.prompts) },
    { key: 'kept', name: '样本', segs: rsxStack(sh.kept) },
  ];
  return (
    <div className="rsx" data-k={k} data-cap={rsFmtCap(cap)} data-resample={resample ? 1 : 0}>
      <Board width={RSX.W} height={RSX.H} label={`每道题采 ${k} 个、${cap === null ? '留的条数不限' : `最多留 ${cap} 条`}、${resample ? '补采' : '不补采'}：留下样本的题（期望）${rd.prompts} 道，难题占保留样本的 ${rd.share}`}>
        {RS_BANDS.map((b) => (
          <g key={b} className="rsx__key">
            <rect className={`rsx__swatch rsx__swatch--dead rsx__bar--${b}`} x={LEGEND_X[b]} y={ROW - 8} width={10} height={8} />
            <text className="rsx__name" x={LEGEND_X[b] + 14} y={ROW}>
              {RS_BAND_NAMES[b]}
            </text>
          </g>
        ))}
        {resample && (
          <g className="rsx__key" data-hl="resample">
            <rect className="rsx__swatch rsx__extra" x={124} y={ROW - 8} width={10} height={8} />
            <text className="rsx__name" x={138} y={ROW}>
              补采以后多留下的
            </text>
          </g>
        )}
        <line className="rsx__axis" x1={RSX.X0} y1={base} x2={RSX.X0 + RS_P.length * RSX.SLOT} y2={base} />
        <line className="rsx__axis" x1={RSX.X0} y1={RSX.TOP} x2={RSX.X0} y2={base} />
        {Y_TICKS.map((v) => (
          <text key={`y${v}`} className="rsx__tick" x={RSX.X0 - 4} y={rsxY(v) + 3} textAnchor="end">
            {`${100 * v}%`}
          </text>
        ))}
        <g className="rsx__bars" data-hl="keep">
          {t.rows.map((r, i) => (
            <rect key={i} className={`rsx__bar rsx__bar--${r.band}`} data-i={i} x={rsxBarX(i)} y={rsxY(r.base)} width={RSX.BAR} height={Number((base - rsxY(r.base)).toFixed(2))} />
          ))}
        </g>
        {resample && (
          <g className="rsx__extras" data-hl="resample">
            {t.rows.map((r, i) => (
              <rect key={i} className={`rsx__extra rsx__extra--${r.band}`} data-i={i} x={rsxBarX(i)} y={rsxY(r.keep)} width={RSX.BAR} height={Number((rsxY(r.base) - rsxY(r.keep)).toFixed(2))} />
            ))}
          </g>
        )}
        {stacks.map((s, j) => (
          <g key={s.key} className={`rsx__stack rsx__stack--${s.key}`}>
            {s.segs.map((g) =>
              g.band === 'hard' ? (
                <rect key={g.band} className="rsx__seg rsx__bar--hard" data-hl="hard" x={RSX.SX[j]} y={g.y} width={RSX.SW} height={g.h} />
              ) : (
                <rect key={g.band} className={`rsx__seg rsx__seg--dead rsx__bar--${g.band}`} x={RSX.SX[j]} y={g.y} width={RSX.SW} height={g.h} />
              ),
            )}
            <text className="rsx__tick" x={RSX.SX[j] + RSX.SW / 2} y={base + 12} textAnchor="middle">
              {s.name}
            </text>
          </g>
        ))}
        <text className="rsx__tick" x={4} y={base + 28}>
          横轴是 20 道题（通过率从高到低），柱高是这道题留下样本的概率
        </text>
      </Board>
      <div className="rsx__read">
        <p className="rsx__row" data-hl="keep">
          {'留下样本的题（期望）：'}
          <b data-v="prompts">{rd.prompts}</b>
          {' 道，其中难题 '}
          <b data-v="hard">{rd.hard}</b>
          {` 道（共 ${n.hard} 道）`}
        </p>
        <p className="rsx__row" data-hl="cap">
          {'保留的样本（期望）：'}
          <b data-v="kept">{rd.kept}</b>
          {' 条'}
        </p>
        <p className="rsx__row" data-hl="hard">
          {'难题占保留样本的 '}
          <b data-v="share">{rd.share}</b>
          {`（占题目的 ${(100 * n.hard) / RS_P.length}%）`}
        </p>
        <p className="rsx__row" data-hl="budget">
          {'总采样数（期望）：'}
          <b data-v="samples">{rd.samples}</b>
          {' 次'}
        </p>
      </div>
    </div>
  );
}

export default function RejectionExplorer() {
  return (
    <Explorable
      label="拒绝采样留下的数据偏向容易的题：拖动每道题的采样数 k、每道题最多留几条，打开补采，看留下样本的题、保留的样本里难题的占比和总采样数"
      params={[
        { key: 'k', label: '采样数 k', min: 0, max: RS_KS.length - 1, initial: RS_K_INIT, format: (v) => String(RS_KS[v]) },
        { key: 'c', label: '最多留几条', min: 0, max: RS_CAPS.length - 1, initial: RS_CAP_INIT, format: (v) => rsFmtCap(RS_CAPS[v]) },
        { key: 'r', label: `补采 ${RS_EXTRA}k 个`, min: 0, max: 1, initial: 0, format: (v) => (v ? '开' : '关') },
      ]}
    >
      {({ k, c, r }) => (
        <>
          <RejectionPlot k={RS_KS[k]} cap={RS_CAPS[c]} resample={r === 1} />
          <p className="rsx__note">
            {`示意：20 道题的通过率 p 是编的，从 0.9 降到 0.02；易、中、难按 p ≥ 0.5、0.1 ≤ p < 0.5、p < 0.1 分，各 5、7、8 道。每道题采 k 个、留下答对的，最多留滑块定的条数；「补采 ${RS_EXTRA}k 个」打开时，一条都没留下的题再采 ${RS_EXTRA}k 个。所有的数都是二项分布上的精确期望，没有随机采样。`}
          </p>
        </>
      )}
    </Explorable>
  );
}
```

滑块的名字要短（11c 审核后确认的事实；D190 以后名字放不下时会换行，轨道至少留 100px），所以名字只写「采样数 k」「最多留几条」「补采 2k 个」，「每道题」和补采的规则写在图注里。画板的 `aria-label` 和可见的读数一样写「留下样本的题（期望）」。

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/rejection-sampling.test.tsx`
Expected：`Tests  12 passed (12)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- RejectionExplorer（sft-data-synthesis）：20 道示意题留下样本的概率，三档在题目和保留的样本里的占比 ---------- */
.rsx__axis { stroke: var(--viz-muted); stroke-width: 1; }
.viz-svg .rsx__tick { font-size: 9px; fill: var(--text-2); }
.viz-svg .rsx__name { font-size: 10px; fill: var(--text); }
.viz-svg .rsx__tick, .viz-svg .rsx__name { font-family: var(--font-sans); pointer-events: none; }
/* 三档都是主色，不透明度依次是 0.3、0.6、1；高亮的描边是 --link-hl，和三种填充都分得开 */
.rsx__bar--easy { fill: var(--accent); fill-opacity: 0.3; }
.rsx__bar--mid { fill: var(--accent); fill-opacity: 0.6; }
.rsx__bar--hard { fill: var(--accent); fill-opacity: 1; }
.rsx__extra { fill: var(--accent); fill-opacity: 0.12; stroke: var(--text-2); stroke-width: 0.8; stroke-dasharray: 2 1.5; }
.viz-svg [data-hl-on] .rsx__extra { stroke-dasharray: none; }
/* 没有挂 key 的图例色块、堆叠柱里易和中的两段不接指针 */
.viz-svg .rsx__swatch--dead, .viz-svg .rsx__seg--dead { pointer-events: none; }
.rsx__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.rsx__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.rsx__read b { color: var(--accent); white-space: nowrap; }
.rsx__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
.rsx__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

这一节不写滑块的版式：D190 以后默认的 `.viz-slider` 轨道一栏至少 100px，601px 以上控件的格子至少 320px，默认 4.5em 的值一栏放得下最长的「不限」。规划时在 `main` 的 `7d0af87` 上量过三条轨道的宽度（依次是「采样数 k」「最多留几条」「补采 2k 个」）：600 像素以下名字在上、轨道占满一行（390 下 320px，600 下控件两列、各 256px）；601 到约 730 像素控件排成一列（601 下 398、382、386px）；800 像素以上两列（1280 下 223、207、211px，最窄的是 1024 下的 195px）。三个名字在每种宽度下都只占一行（高 23px）。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/rejection-sampling.test.tsx`，看到失败后恢复（先 `cp <文件> .superpowers/sdd/12a-logs/bak/<文件名>.bak`，看完 `cp` 回来，再 `cmp` 确认一样）。第 1 到 10 条和第 21 到 23 条改 `src/lib/rejection-sampling.ts`，第 11 到 20 条和第 24 条改 `src/components/viz/RejectionExplorer.tsx`：

1. `return 1 - rsPow(1 - p, n);` 改成 `return rsPow(p, n);`（留下的概率写成 $p^k$）：`9 failed`
2. `return 1 - rsPow(1 - p, n);` 改成 `return 1 - rsPow(p, n);`（留下的概率写成 $1 - p^k$）：`9 failed`
3. `if (cap === null || cap >= n) return n * p;` 改成 `return n * p;`（每道题的上限不起作用）：`5 failed`
4. `keep: rsKeepProb(p, k + extra),` 改成 `keep: rsKeepProb(p, extra),`（补采以后只算补采的 2k 个）：`5 failed`
5. `samples: k + miss * extra,` 改成 `samples: k + extra,`（每道题都按补采算采样数）：`2 failed`
6. `kept: rsCappedMean(p, k, cap) + miss * rsCappedMean(p, extra, cap),` 改成 `kept: rsCappedMean(p, k, cap) + rsCappedMean(p, extra, cap),`（补采的条数不乘第一轮全错的概率）：`3 failed`
7. `hardShare: hardKept / kept,` 改成 `hardShare: sum((r) => r.keep, 'hard') / sum((r) => r.keep),`（占比按留下样本的题算）：`5 failed`
8. `if (p >= 0.1) return 'mid';` 改成 `if (p > 0.1) return 'mid';`（0.1 算进难题）：`7 failed`
9. `for (let j = 0; j < cap; j++) {` 改成 `for (let j = 0; j <= cap; j++) {`（多加了一项）：`5 failed`
10. `const extra = resample ? RS_EXTRA * k : 0;` 改成 `const extra = resample ? k : 0;`（补采 k 个而不是 2k 个）：`3 failed`
11. `<g className="rsx__bars" data-hl="keep">` 改成 `<g className="rsx__bars">`（20 根柱没挂 key）：`1 failed`
12. `data-hl="hard" x={RSX.SX[j]}` 改成 `x={RSX.SX[j]}`（堆叠柱的难题一段没挂 key）：`1 failed`
13. `y={rsxY(r.base)} width={RSX.BAR} height={Number((base - rsxY(r.base)).toFixed(2))}` 改成 `y={rsxY(r.keep)} width={RSX.BAR} height={Number((base - rsxY(r.keep)).toFixed(2))}`（柱高用了补采以后的概率）：`1 failed`
14. `{ key: 'prompts', name: '题目', segs: rsxStack(sh.prompts) },` 改成 `{ key: 'prompts', name: '题目', segs: rsxStack(sh.kept) },`（两根堆叠柱画成一样）：`1 failed`
15. `<p className="rsx__row" data-hl="cap">` 改成 `<p className="rsx__row" data-hl="budget">`（读数的 key 对调）：`1 failed`
16. `<g className="rsx__extras" data-hl="resample">` 改成 `<g className="rsx__extras">`（补采的一截没挂 key）：`1 failed`
17. `{ key: 'k', label: '采样数 k'` 改成 `{ key: 'k', label: '采样数'`（滑块的名字改了）：`1 failed`
18. `initial: RS_CAP_INIT` 改成 `initial: 0`（每道题最多留几条的初值是 1）：`1 failed`
19. `{RS_BAND_NAMES[b]}` 改成 `{RS_BAND_NAMES[RS_BANDS[2 - RS_BANDS.indexOf(b)]]}`（图例的名字倒过来）：`1 failed`
20. `n.hard} 道）` 改成 `n.mid} 道）`（难题的题数写成中档的）：`1 failed`
21. `if (!(p >= 0 && p <= 1)) throw` 改成 `if (!(p <= 1)) throw`（通过率不查下界）：`2 failed`
22. `checkN(k, 'k');` 改成 `checkN(k, 'k'); if (k < 1) throw new Error('k must be positive');`（守卫收得太紧，`k = 0` 被拒）：`1 failed`
23. `if (!(Number.isInteger(i) && i >= 0 && i < RS_P.length))` 改成 `if (!(Number.isInteger(i) && i < RS_P.length))`（柱的下标不查下界）：`1 failed`
24. `format: (v) => (v ? '开' : '关')` 改成 `format: (v) => (v ? '补采' : '不补采')`（开关的值不是「开」「关」）：`1 failed`

第 1、2 条是留下的概率写错（$p^k$、$1 - p^k$），第 3、9 条是每道题的上限（不起作用、多加一项），第 4、5、6、10 条是补采（只算补采的 2k 个、每道题都按补采算采样数、补采的条数不乘第一轮全错的概率、补采 k 个），第 7 条是占比按留下样本的题算（本页用的是保留的样本），第 8 条是档的边界，第 11 到 20 条是图里的 key、柱高、堆叠柱、读数、滑块和图例，第 21 到 23 条是守卫的两边（通过率和柱的下标不查下界、`k = 0` 被拒），第 24 条是开关的值。单元测试在 70 个滑块设定下都查柱从左到右不升，`k = 8` 时最右两根一样高、约 15%，打开补采时容易的 5 道题多出的一截不到 1 个单位、难题的都在 10 个单位以上，这是页面上「从左到右不升」「几乎看不出来」两句的依据。

- [ ] **Step 8: README**

`README.md`，图组件清单，接在 `ChatTemplateStepper` 一条后面：

原文：

```markdown
、`pos`（位置编号和读数）。
  - `MlpBackpropStepper`（
```

改成：

```markdown
、`pos`（位置编号和读数）。
  - `RejectionExplorer`（sft-data-synthesis 的 Explorable，`client:visible`，示意）：20 道示意题的通过率从 0.9 降到 0.02（易、中、难按 p ≥ 0.5、0.1 ≤ p < 0.5、p < 0.1 分，各 5、7、8 道），滑块是「采样数 k」（每道题采几个，1 到 64，初值 8）、「最多留几条」（每道题，1、2、4、8 或不限，初值不限）和「补采 2k 个」（一条都没留下的题再采 2k 个，开或关，初值关）。左边 20 根柱是每道题留下样本的概率 1 − (1 − p)^k，补采多留下的一截画在柱顶；右边两根堆叠柱是三档在题目里和在保留的样本（期望）里的占比；读数是留下样本的题数和其中的难题数、保留的样本数、难题在保留的样本里的占比（两个期望之比，不是在留下样本的题里的占比）和总采样数，初值是 12.9、2.3、42.9、6.3%、160.0。不设上限时难题的占比和 k 无关，都是 6.3%；每道题只留 1 条、k = 64 时是 37.0%。全是二项分布上的精确期望，幂按循环乘，没有随机数；数据和几何在 `src/lib/rejection-sampling.ts`，和 `solutions/sft-peft/sft_data_synthesis.py` 一致。联动 key：`keep`（20 根柱和第一行读数）、`resample`（补采多留下的一截和图例）、`cap`（保留的样本数）、`hard`（两根堆叠柱的难题一段和占比）、`budget`（总采样数）。
  - `MlpBackpropStepper`（
```

`README.md`，各页用到的联动 key，接在 chat-template 的后面：

原文：

```markdown
（第 5 步各补到 8 的 padding 格和它的读数，代码里没有对应的行）；mlp-backprop 的计算图节点
```

改成：

```markdown
（第 5 步各补到 8 的 padding 格和它的读数，代码里没有对应的行）；sft-data-synthesis 的 `keep`、`resample`、`cap`、`hard`、`budget`（左边的 20 根柱、补采多留下的一截和图例、保留的样本数、两根堆叠柱的难题一段、总采样数，各对 `sft_data_synthesis.py` 里 `keep_prob` 的 return、`prompt_stats` 里算补采以后条数的一行、`capped_mean` 里按上限截断后累加的一行、`totals` 里算占比的一行和 `prompt_stats` 里算采样数的一行；四行读数各对其中一个）；mlp-backprop 的计算图节点
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  132 passed (132)`、`Tests  1204 passed (1204)`（多了 `rejection-sampling.test.tsx` 的 12 个）；pytest `1034 passed`（和 Task 4 一样，本任务没有 Python）；`114 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（没有这个 venv 就跳过）
Expected：`1034 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test`
Expected：0 failed，`1568 passed`、`12 skipped`（和 Task 4 一样，本任务没有页面）。跑完 `lsof -nP -iTCP:4397 -sTCP:LISTEN` 没有输出。

Run: `command grep -c "rsx__" src/styles/viz.css`
Expected：`15`（新加的一节里写了 `rsx__` 的行）。补采的一截是虚线描边，点亮以后变成实线，Task 6 的 E2E 在 dark 和 light 两种配色下都查。

- [ ] **Step 10: 提交**

```bash
git add src/lib/rejection-sampling.ts src/components/viz/RejectionExplorer.tsx tests/unit/rejection-sampling.test.tsx src/styles/viz.css README.md
git commit -m "feat: RejectionExplorer for sft-data-synthesis (20 illustrative prompts whose pass rates fall from 0.9 to 0.02, five easy at p >= 0.5, seven medium at 0.1 <= p < 0.5 and eight hard below 0.1; sliders for the samples per prompt k, 1 to 64 starting at 8, the per-prompt cap, 1, 2, 4, 8 or none starting at none, and resampling 2k more for the prompts that kept nothing; 20 bars of the keep probability 1 - (1 - p)^k with the gain from resampling drawn dashed on top, two stacked bars with the bands' shares among the prompts and among the expected kept samples, and readouts for the prompts that keep a sample and the hard ones among them, the kept samples, the hard share of the kept samples as a ratio of expectations and the samples drawn, 12.9, 2.3, 42.9, 6.3% and 160.0 at the start; without a cap the hard share is 6.3% at every k, with one per prompt it is 37.0% at k = 64; every number an exact binomial expectation with powers multiplied out in a loop, E[min(X, cap)] as the sum of P(X > j) below the cap, the twins of sft_data_synthesis.py's figure_readouts, and the unit test lists every outcome to check the capped mean and the resampling, pins the readouts at both ends of the sliders, keeps all 70 slider positions away from a rounding midpoint, checks that the bars never rise from left to right at any of them, pins the guards on both sides, and checks the bars, the dashed pieces, the stacks, the keys and the labels; the slider names are short, 采样数 k, 最多留几条 and 补采 2k 个 with 开 and 关, the rules in the note, and the sliders keep the default layout from D190, one line per name and every track wider than 100px)"
```

---

### Task 6: sft-data-synthesis 知识点（Explorable 在 Task 5），七页指过来

**推荐模型：** standard（解法、测试、页面、spec 照抄；七页各一句、三页的 `related`、三个 spec 的断言、README 各按原文替换）

**Files:**
- Create: `solutions/sft-peft/sft_data_synthesis.py`、`solutions/sft-peft/test_sft_data_synthesis.py`、`src/content/topics/sft-peft/sft-data-synthesis.mdx`、`tests/e2e/sft-data-synthesis.spec.ts`
- Modify: `src/content/topics/sft-peft/instruction-tuning.mdx`、`src/content/topics/sft-peft/sft-data-selection.mdx`、`src/content/topics/pretraining/synthetic-data.mdx`（各一句、`related`）、`tests/e2e/instruction-tuning.spec.ts`、`tests/e2e/sft-data-selection.spec.ts`、`tests/e2e/synthetic-data.spec.ts`（`related` 的断言）、`src/content/topics/rl-basics/policy-gradient.mdx`、`src/content/topics/rl-basics/on-off-policy.mdx`、`src/content/topics/reasoning/r1-style-rl.mdx`、`src/content/topics/rl-gym/env-scaling.mdx`（只加一句）、`README.md`（解法清单）

**Interfaces:**
- Consumes：Task 5 的 `RejectionExplorer`（默认导出，`client:visible`；滑块名「采样数 k」「最多留几条」「补采 2k 个」，开关的值是「开」「关」；联动 key `keep`、`cap`、`resample`、`budget`、`hard`；类名见 Task 5 的 Produces）和 `src/lib/rejection-sampling.ts` 的 `rsReadouts`（本任务的 `figure_readouts` 和它逐个对上）；Task 4 的 sft-data-selection（「直觉」最后一段那句「SFT 数据怎样生成，留给讲 SFT 数据合成的一页，…」、`related: [instruction-tuning, thinking-budget, data-curation, difficulty-curriculum]`）和它的 spec；Task 4 改过的 instruction-tuning（「直觉」最后一段 Task 4 加的一句、`related: [chat-template, sft-data-selection, mid-training-annealing]`）和它的 spec；Task 1 在 on-off-policy 加的一句；Task 4 在 README 解法清单里加的 `sft-peft/sft_data_selection.py` 一条；synthetic-data、policy-gradient、r1-style-rl、env-scaling 的原文（见「依赖已有页面的原文」，前三页是 11c 页面，执行前要复核）。
- Produces：
  - `solutions/sft-peft/sft_data_synthesis.py`（纯 Python）：`EXTRA`（2）、`power(x, n)`、`band(p)`；region 里的 `keep_prob(p, n)`、`capped_mean(p, n, cap=None)`、`prompt_stats(p, k, cap=None, resample=False)`（返回 `band`、`base`、`keep`、`kept`、`samples`）、`totals(ps, k, cap=None, resample=False)`（返回 `prompts`、`hard_prompts`、`kept`、`hard_share`、`samples`）、`rouge_l(a, b)`、`grow_pool(seeds, candidates, threshold=0.7)`；region 外的 `FIG_P`、`FIG_KS`、`FIG_CAPS`、`figure_readouts(k, cap=None, resample=False)`。代码里挂的 key：`keep`、`cap`、`resample`、`budget`、`hard`，各一行。
  - 页面 `sft-peft/sft-data-synthesis`：标题「SFT 数据合成：Self-Instruct、Evol-Instruct、Magpie 与拒绝采样」，`order: 4`，6 道题 `sftsynth-instructions`（概念）、`sftsynth-compare`（对比，文字答案）、`sftsynth-keep`（计算）、`sftsynth-rft-rl`（开放）、`sftsynth-pitfalls`（开放）、`sftsynth-code`（手撕）；`related: [instruction-tuning, sft-data-selection, synthetic-data]`。
  - sft-peft 模块到这里有 4 个知识点、22 道题；12b、12c 的页面接在 `order: 4` 后面。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/sft-peft/test_sft_data_synthesis.py`：

```python
import itertools
import math

import pytest

from sft_data_synthesis import (EXTRA, FIG_CAPS, FIG_KS, FIG_P, band, capped_mean, figure_readouts, grow_pool,
                                keep_prob, power, prompt_stats, rouge_l, totals)

# 循环乘的幂、和逐个列出的结果比：都是 float64 上几十次加法和乘法，误差在 1e-15 量级，所以 rel_tol=0、abs_tol=1e-12
EXACT = dict(rel_tol=0, abs_tol=1e-12)
HARD = [i for i, p in enumerate(FIG_P) if p < 0.1]


def outcomes(p, n):
    """n 次采样的 2^n 种对错：(答对的个数, 概率)"""
    for bits in itertools.product([0, 1], repeat=n):
        pr = 1.0
        for b in bits:
            pr *= p if b else 1 - p
        yield sum(bits), pr


def capped_by_enum(p, n, cap):
    return sum(pr * (ok if cap is None else min(ok, cap)) for ok, pr in outcomes(p, n))


def test_keep_prob_is_one_minus_all_wrong():
    for p in FIG_P:
        assert math.isclose(keep_prob(p, 1), p, **EXACT)
    assert f'{keep_prob(0.1, 16):.4f}' == '0.8147'
    assert keep_prob(0.5, 2) == 0.75
    assert math.isclose(keep_prob(0.1, 2), 0.19, **EXACT)
    # 不是 p^n（两次全对是 0.01），也不是 1-p^n（0.99）
    assert keep_prob(0, 8) == 0 and keep_prob(1, 8) == 1 and keep_prob(0.3, 0) == 0
    assert power(3, 4) == 81 and power(0, 0) == 1
    for bad in (-0.1, 1.5, float('nan')):
        with pytest.raises(ValueError, match='pass rate'):
            keep_prob(bad, 2)
    for bad in (1.5, -1, True):
        with pytest.raises(ValueError, match='n = '):
            keep_prob(0.5, bad)


def test_capped_mean_matches_listing_every_outcome():
    for p in (0, 0.03, 0.3, 0.9, 1):
        for n in (1, 3, 6, 10):
            for cap in (1, 2, 4, 8, None):
                assert math.isclose(capped_mean(p, n, cap), capped_by_enum(p, n, cap), **EXACT)
    assert math.isclose(capped_mean(0.3, 8), 2.4, **EXACT)
    assert capped_mean(0.3, 8, 8) == capped_mean(0.3, 8)
    assert f'{capped_mean(0.3, 8, 2):.6f}' == '1.687054'
    # 每道题只留 1 条时，留下的条数的期望就是留下样本的概率
    for p in FIG_P:
        assert math.isclose(capped_mean(p, 16, 1), keep_prob(p, 16), **EXACT)
    # 上限越大留得越多，但不超过 np，也不超过上限
    for p in (0.05, 0.5):
        m = [capped_mean(p, 32, c) for c in (1, 2, 4, 8)]
        assert m == sorted(m) and len(set(m)) == 4
        assert all(x <= min(32 * p, c) + 1e-12 for x, c in zip(m, (1, 2, 4, 8)))
    assert capped_mean(0.4, 0, 2) == 0 and capped_mean(0.4, 1, 1) == 0.4
    for bad in (0, 1.5, True, float('nan')):
        with pytest.raises(ValueError, match='cap = '):
            capped_mean(0.4, 4, bad)


def test_resampling_draws_2k_more_only_when_the_first_k_keep_nothing():
    k = 2
    for p in (0.05, 0.3, 0.8):
        for cap in (1, 2, None):
            kept = samples = keep = 0.0
            for first, pr1 in outcomes(p, k):
                if first > 0:
                    kept += pr1 * (first if cap is None else min(first, cap))
                    samples += pr1 * k
                    keep += pr1
                    continue
                for second, pr2 in outcomes(p, EXTRA * k):
                    kept += pr1 * pr2 * (second if cap is None else min(second, cap))
                    samples += pr1 * pr2 * 3 * k
                    keep += pr1 * pr2 if second > 0 else 0
            r = prompt_stats(p, k, cap, resample=True)
            assert math.isclose(r['kept'], kept, **EXACT)
            assert math.isclose(r['samples'], samples, **EXACT)
            assert math.isclose(r['keep'], keep, **EXACT)
    off = prompt_stats(0.05, 8)
    assert off['keep'] == off['base'] and off['samples'] == 8
    assert math.isclose(off['kept'], 0.4, **EXACT)
    for p in FIG_P:
        on = prompt_stats(p, 8, 1, resample=True)
        assert math.isclose(on['keep'], keep_prob(p, 24), **EXACT) and on['keep'] >= on['base']
    with pytest.raises(ValueError, match='k = '):
        prompt_stats(0.5, -1)
    with pytest.raises(ValueError, match='pass rate'):
        prompt_stats(float('nan'), 8)
    # k = 0 是允许的：什么都不采，补采也是 0 个
    assert prompt_stats(0.5, 0, resample=True) == {'band': 'easy', 'base': 0, 'keep': 0, 'kept': 0, 'samples': 0}


def test_the_hard_share_is_over_kept_samples_not_over_prompts():
    assert [band(p) for p in FIG_P].count('hard') == 8 and HARD == list(range(12, 20))
    assert [band(0.5), band(0.4999), band(0.1), band(0.0999)] == ['easy', 'mid', 'mid', 'hard']
    hard_p = sum(FIG_P[i] for i in HARD)
    # 不设上限时，难题在保留的样本里的占比和 k 无关，就是通过率之比
    for k in FIG_KS:
        assert math.isclose(totals(FIG_P, k)['hard_share'], hard_p / sum(FIG_P), **EXACT)
    t = totals(FIG_P, 8)
    assert f"{100 * t['hard_share']:.1f}" == '6.3'
    assert f"{100 * t['hard_prompts'] / t['prompts']:.1f}" == '17.7'
    assert t['samples'] == 160
    # 每道题只留 1 条时两种算法一样
    for k in FIG_KS:
        t = totals(FIG_P, k, 1)
        assert math.isclose(t['hard_share'], t['hard_prompts'] / t['prompts'], **EXACT)
    by_k = [totals(FIG_P, k, 1)['hard_share'] for k in FIG_KS]
    assert by_k == sorted(by_k) and len(set(by_k)) == len(by_k)
    for k in FIG_KS:
        assert totals(FIG_P, k, 1, True)['hard_share'] > totals(FIG_P, k, 1)['hard_share']


def test_figure_readouts_match_the_typescript_twin():
    table = [
        (8, None, False, ['12.9', '2.3', '42.9', '6.3%', '160.0']),
        (8, None, True, ['16.7', '4.8', '49.8', '12.6%', '274.2']),
        (8, 1, False, ['12.9', '2.3', '12.9', '17.7%', '160.0']),
        (8, 2, False, ['12.9', '2.3', '21.8', '12.3%', '160.0']),
        (1, None, False, ['5.4', '0.3', '5.4', '6.3%', '20.0']),
        (1, 1, True, ['9.2', '1.0', '9.2', '10.5%', '49.3']),
        (4, 4, False, ['10.3', '1.3', '21.4', '6.3%', '80.0']),
        (16, 2, True, ['18.5', '6.5', '32.0', '28.3%', '468.6']),
        (32, 8, True, ['19.6', '7.6', '96.5', '16.3%', '799.5']),
        (64, 1, False, ['19.0', '7.0', '19.0', '37.0%', '1280.0']),
        (64, 1, True, ['20.0', '8.0', '20.0', '39.9%', '1402.9']),
        (64, None, True, ['20.0', '8.0', '346.3', '7.2%', '1402.9']),
    ]
    for k, cap, rs, want in table:
        r = figure_readouts(k, cap, rs)
        assert [r[key] for key in ('prompts', 'hard', 'kept', 'share', 'samples')] == want, (k, cap, rs)
    # 70 种组合里没有落在进位中点附近的数：两边保留一位小数时不会进得不一样
    for k, cap, rs in itertools.product(FIG_KS, FIG_CAPS, (False, True)):
        t = totals(FIG_P, k, cap, rs)
        for x in (t['prompts'], t['hard_prompts'], t['kept'], 100 * t['hard_share'], t['samples']):
            assert abs((x * 10) % 1 - 0.5) > 1e-3, (k, cap, rs, x)


def test_rouge_l_is_the_f_measure_of_the_longest_common_subsequence():
    a = 'write a poem about the sea'.split()
    b = 'write a short poem about the sea'.split()
    assert math.isclose(rouge_l(a, b), 12 / 13, **EXACT)
    assert rouge_l(a, b) == rouge_l(b, a)
    # 子序列不要求连续：a b c d 和 a x c y d 的最长公共子序列是 a c d
    assert math.isclose(rouge_l(list('abcd'), list('axcyd')), 2 * (3 / 4) * (3 / 5) / (3 / 4 + 3 / 5), **EXACT)
    assert rouge_l(a, a) == 1.0
    assert rouge_l(['x'], ['y']) == 0.0 and rouge_l([], a) == 0.0


def test_grow_pool_compares_each_candidate_with_the_seeds_and_the_ones_already_added():
    seeds = ['translate this sentence into french'.split()]
    first = 'write a poem about the sea'.split()
    near_first = 'write a short poem about the sea'.split()
    other = 'sort these numbers in ascending order'.split()
    pool = grow_pool(seeds, [first, near_first, other])
    # near_first 和种子不像，但和刚加进去的 first 的 ROUGE-L 是 12/13，不要
    assert pool == seeds + [first, other]
    # 正好等于阈值的也不要：两个词里共有一个，P = R = 0.5
    assert grow_pool([['a', 'b']], [['a', 'c']], threshold=0.5) == [['a', 'b']]
    assert grow_pool([['a', 'b']], [['a', 'c']], threshold=0.51) == [['a', 'b'], ['a', 'c']]
```

- [ ] **Step 2: 跑 pytest，确认失败**

Run: `npm run test:py -- solutions/sft-peft/test_sft_data_synthesis.py`
Expected：`ModuleNotFoundError: No module named 'sft_data_synthesis'`，`1 error`。

- [ ] **Step 3: 解法**

新建 `solutions/sft-peft/sft_data_synthesis.py`：

```python
"""拒绝采样留下多少数据（sft-data-synthesis 的手撕）：每道题采 k 个回答，留下答对的，期望按二项分布精确算，没有随机数。

图的 TypeScript 孪生是 src/lib/rejection-sampling.ts，figure_readouts 和它的 rsReadouts 逐个对上。
"""
import math

EXTRA = 2  # 补采：第一轮一条都没留下的题再采 EXTRA * k 个


def _check_p(p):
    if not 0 <= p <= 1:
        raise ValueError(f'pass rate {p} must be in [0, 1]')


def _check_n(n, name):
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError(f'{name} = {n} must be a non-negative integer')


def power(x, n):
    """x 的 n 次方，按循环乘出来，和 TypeScript 孪生的每一步一样"""
    _check_n(n, 'n')
    r = 1.0
    for _ in range(n):
        r *= x
    return r


def band(p):
    """易：p >= 0.5；中：0.1 <= p < 0.5；难：p < 0.1"""
    _check_p(p)
    if p >= 0.5:
        return 'easy'
    if p >= 0.1:
        return 'mid'
    return 'hard'


# @region:main
def keep_prob(p, n):
    # @step:1 采 n 个回答、留下样本的概率，n 个都答错的概率是 (1-p)^n
    _check_p(p)
    # ⚠️ 留下的是答对的，要的是不全错，不是 p^n（n 个全对），也不是 1-p^n
    return 1 - power(1 - p, n)  # @hl:keep


def capped_mean(p, n, cap=None):
    # @step:2 答对的个数 X 服从二项分布，每道题最多留 cap 条时留下的条数的期望 E[min(X, cap)]
    _check_p(p)
    _check_n(n, 'n')
    if cap is not None and (type(cap) is not int or cap < 1):
        raise ValueError(f'cap = {cap} must be a positive integer or None')
    if cap is None or cap >= n:
        return n * p
    q, cdf, total = 1 - p, 0.0, 0.0
    # 💡 E[min(X, cap)] 是 P(X > j) 对 j = 0 到 cap-1 求和，只用到分布的前 cap 项
    for j in range(cap):
        cdf += math.comb(n, j) * power(p, j) * power(q, n - j)
        total += 1 - cdf  # @hl:cap
    return total


def prompt_stats(p, k, cap=None, resample=False):
    # @step:3 一道题先采 k 个，补采时第一轮一条都没留下的题再采 2k 个
    _check_n(k, 'k')
    extra = EXTRA * k if resample else 0
    miss = power(1 - p, k)
    # ⚠️ 只有第一轮全错的题才补采，所以补采的条数和采样数都要乘上 miss
    kept = capped_mean(p, k, cap) + miss * capped_mean(p, extra, cap)  # @hl:resample
    samples = k + miss * extra  # @hl:budget
    return {'band': band(p), 'base': keep_prob(p, k),
            'keep': keep_prob(p, k + extra), 'kept': kept, 'samples': samples}


def totals(ps, k, cap=None, resample=False):
    # @step:4 各题加起来，难题在保留的样本里的占比是两个期望之比
    rows = [prompt_stats(p, k, cap, resample) for p in ps]
    kept = sum(r['kept'] for r in rows)
    hard_kept = sum(r['kept'] for r in rows if r['band'] == 'hard')
    return {
        'prompts': sum(r['keep'] for r in rows),
        'hard_prompts': sum(r['keep'] for r in rows if r['band'] == 'hard'),
        'kept': kept,
        'hard_share': hard_kept / kept,  # @hl:hard
        'samples': sum(r['samples'] for r in rows),
    }


def rouge_l(a, b):
    # @step:5 两串词的 ROUGE-L（F 值），按最长公共子序列算
    if not a or not b:
        return 0.0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    precision, recall = lcs / len(a), lcs / len(b)
    return 2 * precision * recall / (precision + recall)


def grow_pool(seeds, candidates, threshold=0.7):
    # @step:6 和池子里每一条的 ROUGE-L 都小于 threshold 才加进去，加进去的也参与后面的比较
    pool = [list(s) for s in seeds]
    for c in candidates:
        if all(rouge_l(c, s) < threshold for s in pool):
            pool.append(list(c))
    return pool
# @endregion


FIG_P = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.12, 0.1, 0.08, 0.07, 0.05, 0.04, 0.03, 0.03, 0.02, 0.02]
FIG_KS = [1, 2, 4, 8, 16, 32, 64]
FIG_CAPS = [1, 2, 4, 8, None]


def figure_readouts(k, cap=None, resample=False):
    """图的五个读数：期望保留一位小数，占比是一位小数的百分数"""
    t = totals(FIG_P, k, cap, resample)
    return {'prompts': f"{t['prompts']:.1f}", 'hard': f"{t['hard_prompts']:.1f}", 'kept': f"{t['kept']:.1f}",
            'share': f"{100 * t['hard_share']:.1f}%", 'samples': f"{t['samples']:.1f}"}
```

`cap` 的检查写成 `type(cap) is not int`，`True` 也会被拒（`type(True)` 是 `bool`），这一行比 `isinstance` 的两段写法短，1280 下代码块不横向滚动。`prompt_stats` 返回的字典分两行写也是这个原因。

- [ ] **Step 4: 跑 pytest，确认通过**

Run: `npm run test:py -- solutions/sft-peft/test_sft_data_synthesis.py`，再用 `/private/tmp/p8d-t215/bin/python -m pytest solutions/sft-peft/test_sft_data_synthesis.py` 跑一次（没有这个 venv 就跳过）
Expected：两次都是 `7 passed`。跑完 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npm run test:py -- solutions/sft-peft/test_sft_data_synthesis.py -o addopts= -q`，看到失败后恢复（先 `cp solutions/sft-peft/sft_data_synthesis.py .superpowers/sdd/12a-logs/bak/sft_data_synthesis.py.bak`，看完 `cp` 回来，再 `cmp`；每次跑之前清掉 `__pycache__`）。都改 `solutions/sft-peft/sft_data_synthesis.py`：

1. `return 1 - power(1 - p, n)  # @hl:keep` 改成 `return power(p, n)  # @hl:keep`（写成 $p^n$，n 个全对）：`5 failed`
2. `return 1 - power(1 - p, n)  # @hl:keep` 改成 `return 1 - power(p, n)  # @hl:keep`（写成 $1 - p^n$）：`5 failed`
3. `if cap is None or cap >= n:` 改成 `if True:`（每道题的上限不起作用）：`4 failed`
4. `for j in range(cap):` 改成 `for j in range(cap + 1):`（多加了一项）：`4 failed`
5. `kept = capped_mean(p, k, cap) + miss * capped_mean(p, extra, cap)` 改成 `kept = capped_mean(p, k, cap) + capped_mean(p, extra, cap)`（补采的条数没有乘上第一轮全错的概率）：`2 failed`
6. `samples = k + miss * extra` 改成 `samples = k + extra`（每道题都按补采算采样数）：`2 failed`
7. `extra = EXTRA * k if resample else 0` 改成 `extra = k if resample else 0`（补采 k 个，不是 2k 个）：`2 failed`
8. `'keep': keep_prob(p, k + extra)` 改成 `'keep': keep_prob(p, extra)`（只算补采的那一轮）：`3 failed`
9. `'hard_share': hard_kept / kept,` 改成 `'hard_share': sum(r['keep'] for r in rows if r['band'] == 'hard') / sum(r['keep'] for r in rows),`（占比按留下样本的题算）：`2 failed`
10. `if p >= 0.1:` 改成 `if p > 0.1:`（档的边界）：`2 failed`
11. `cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))` 改成 `cur.append(prev[j] + 1 if x == y else max(prev[j], cur[j]))`（最长公共子序列的递推错一格）：`2 failed`
12. `if all(rouge_l(c, s) < threshold for s in pool):` 改成 `if all(rouge_l(c, s) < threshold for s in seeds):`（只和种子比）：`1 failed`
13. `if all(rouge_l(c, s) < threshold for s in pool):` 改成 `if all(rouge_l(c, s) <= threshold for s in pool):`（正好等于阈值的也加进去）：`1 failed`
14. `if not 0 <= p <= 1:` 改成 `if not p <= 1:`（通过率不查下界）：`1 failed`
15. `_check_n(k, 'k')` 改成 `_check_n(k - (k == 0), 'k')`（守卫收得太紧，`k = 0` 被拒）：`1 failed`

第 1、2 条是留下的概率写错（$p^n$、$1 - p^n$），第 3、4 条是每道题的上限（不起作用、多加一项），第 5 到 8 条是补采（条数不乘第一轮全错的概率、每道题都按补采算采样数、补采 k 个、只算补采的那一轮），第 9 条是占比按留下样本的题算（本页用的是保留的样本），第 10 条是档的边界，第 11 条是最长公共子序列的递推，第 12、13 条是 Self-Instruct 的去重（只和种子比、正好等于阈值的也加进去），第 14、15 条是守卫的两边（通过率不查下界、`k = 0` 被拒；测试也钉了 NaN 的通过率和上限）。这些错和 Task 5 的单元测试抓的是同一套，TypeScript 和 Python 两边都查过。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/sft-data-synthesis.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'sft-peft/sft-data-synthesis/';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const TITLE = '「SFT 数据合成：Self-Instruct、Evol-Instruct、Magpie 与拒绝采样」那一页';
const LINES = {
  keep: 'return 1 - power(1 - p, n)',
  cap: 'total += 1 - cdf',
  resample: 'kept = capped_mean(p, k, cap) + miss * capped_mean(p, extra, cap)',
  budget: 'samples = k + miss * extra',
  hard: "'hard_share': hard_kept / kept,",
} as const;
/** 每个 key 在图里挂了几个元素：keep 是 20 根柱的组和第一行读数；cap、budget 各是一行读数；hard 是两根堆叠柱的难题一段和第三行读数；resample 是补采的一截和图例（打开补采时） */
const IN_FIG = { keep: 2, cap: 1, resample: 2, budget: 1, hard: 3 } as const;
const S = { k: '采样数 k', c: '最多留几条', r: '补采 2k 个' } as const;

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, k: keyof typeof S) => fig.getByRole('slider', { name: S[k], exact: true });
const reads = (fig: Locator) => Promise.all(['prompts', 'hard', 'kept', 'share', 'samples'].map((k) => fig.locator(`[data-v="${k}"]`).textContent()));
/** 20 根柱的高度占纵轴的比例（纵轴是第二条 rsx__axis） */
async function barShares(fig: Locator): Promise<number[]> {
  const axis = fig.locator('line.rsx__axis').nth(1);
  const len = Number(await axis.getAttribute('y2')) - Number(await axis.getAttribute('y1'));
  const hs = await fig.locator('.rsx__bars rect.rsx__bar').evaluateAll((rs) => rs.map((r) => Number(r.getAttribute('height'))));
  return hs.map((h) => h / len);
}

test('every slider track is wider than 100px and every name is one line; k = 8, no cap, no resampling: 12.9, 2.3, 42.9, 6.3% and 160.0, and each slider moves its own input', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.rsx');
  const at = async (k: string, c: string, r: string) => {
    await expect(box).toHaveAttribute('data-k', k);
    await expect(box).toHaveAttribute('data-cap', c);
    await expect(box).toHaveAttribute('data-resample', r === '开' ? '1' : '0');
    await expect(slider(fig, 'k')).toHaveAttribute('aria-valuetext', k);
    await expect(slider(fig, 'c')).toHaveAttribute('aria-valuetext', c);
    await expect(slider(fig, 'r')).toHaveAttribute('aria-valuetext', r);
  };
  // 名字写短（D190 以后放不下会换行）：每个滑块的轨道都要比 100 像素宽，名字只占一行（一行约 23px）
  for (const k of ['k', 'c', 'r'] as const) {
    expect((await slider(fig, k).boundingBox())!.width, k).toBeGreaterThan(100);
    expect((await fig.locator('.viz-slider__label span', { hasText: S[k] }).boundingBox())!.height, k).toBeLessThan(30);
  }
  await at('8', '不限', '关');
  expect(await reads(fig)).toEqual(['12.9', '2.3', '42.9', '6.3%', '160.0']);
  await expect(fig.locator('.rsx__bars rect.rsx__bar')).toHaveCount(20);
  await expect(fig.locator('.rsx__bars rect.rsx__bar--hard')).toHaveCount(8);
  await expect(fig.locator('rect.rsx__extra')).toHaveCount(0);
  await expect(fig.locator('.rsx__row[data-hl="keep"]')).toHaveText('留下样本的题（期望）：12.9 道，其中难题 2.3 道（共 8 道）');
  await expect(fig.locator('.rsx__row[data-hl="hard"]')).toHaveText('难题占保留样本的 6.3%（占题目的 40%）');
  // 柱从左到右不升（通过率从高到低），最右两根最矮，约 15%
  const shares = await barShares(fig);
  for (let i = 1; i < 20; i++) expect(shares[i]).toBeLessThanOrEqual(shares[i - 1]);
  expect(shares[18]).toBe(shares[19]);
  expect(shares[19]).toBeCloseTo(0.149, 2);
  expect(shares[17]).toBeGreaterThan(shares[19]);

  // 不设上限时，k 从 1 到 64，难题的占比都是 6.3%
  await slider(fig, 'k').press('Home');
  await at('1', '不限', '关');
  expect(await reads(fig)).toEqual(['5.4', '0.3', '5.4', '6.3%', '20.0']);
  await slider(fig, 'k').press('End');
  await at('64', '不限', '关');
  expect(await reads(fig)).toEqual(['19.0', '7.0', '343.0', '6.3%', '1280.0']);
  expect((await barShares(fig))[19]).toBeCloseTo(0.725, 2);
  for (let i = 0; i < 3; i++) await slider(fig, 'k').press('ArrowLeft');
  await at('8', '不限', '关');

  // 每道题只留 1 条：占比变成在留下样本的题里的份额
  await slider(fig, 'c').press('Home');
  await at('8', '1', '关');
  expect(await reads(fig)).toEqual(['12.9', '2.3', '12.9', '17.7%', '160.0']);
  await slider(fig, 'c').press('ArrowRight');
  await at('8', '2', '关');
  expect(await reads(fig)).toEqual(['12.9', '2.3', '21.8', '12.3%', '160.0']);
  await slider(fig, 'c').press('ArrowLeft');

  // 补采：柱顶多出虚线的一截，图例多一项
  await slider(fig, 'r').press('End');
  await at('8', '1', '开');
  expect(await reads(fig)).toEqual(['16.7', '4.8', '16.7', '29.0%', '274.2']);
  await expect(fig.locator('rect.rsx__extra')).toHaveCount(21); // 20 截加图例的色块
  await expect(fig.locator('.rsx__key[data-hl="resample"]')).toContainText('补采以后多留下的');
  await slider(fig, 'k').press('End');
  await at('64', '1', '开');
  expect(await reads(fig)).toEqual(['20.0', '8.0', '20.0', '39.9%', '1402.9']);
  await slider(fig, 'c').press('End');
  await at('64', '不限', '开');
  expect(await reads(fig)).toEqual(['20.0', '8.0', '346.3', '7.2%', '1402.9']);
  await slider(fig, 'r').press('Home');
  await at('64', '不限', '关');
  await expect(fig.locator('rect.rsx__extra')).toHaveCount(0);
  expect(errors).toEqual([]);
});

test('each linked line lights its part of the figure, and pointing at the figure lights the line', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  for (const key of ['keep', 'cap', 'resample', 'budget', 'hard'] as const) {
    const fig = await open(page);
    if (key === 'resample') {
      await slider(fig, 'r').press('End');
      await expect(fig.locator('.rsx')).toHaveAttribute('data-resample', '1');
    }
    const line = page.locator(`${CODE} .ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(fig.locator('[data-hl-on]'), key).toHaveCount(IN_FIG[key]);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(IN_FIG[key] + 1);
  }
  const fig = await open(page);
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  const hl = await tokenColor(page, '--link-hl');
  // 指着最后一根柱（难题），亮的是 keep 那一行，柱的描边换成联动高亮色
  const bar = fig.locator('.rsx__bars rect.rsx__bar').nth(19);
  await bar.scrollIntoViewIfNeeded();
  await point(bar, mobile);
  await expect(lit).toContainText(LINES.keep);
  await expect(page.locator('[data-hl-on]')).toHaveCount(IN_FIG.keep + 1);
  await expect.poll(() => bar.evaluate((r) => getComputedStyle(r).stroke)).toBe(hl);
  const seg = fig.locator('.rsx__stack--kept rect[data-hl="hard"]');
  await point(seg, mobile);
  await expect(lit).toContainText(LINES.hard);
  await expect(page.locator('[data-hl-on]')).toHaveCount(IN_FIG.hard + 1);
  await expect.poll(() => seg.evaluate((r) => getComputedStyle(r).stroke)).toBe(hl);
  await point(fig.locator('.rsx__row[data-hl="budget"]'), mobile);
  await expect(lit).toContainText(LINES.budget);
  await point(fig.locator('.rsx__row[data-hl="cap"]'), mobile);
  await expect(lit).toContainText(LINES.cap);
  // 柱的中间落到的是柱本身
  const b = (await fig.locator('.rsx__bars rect.rsx__bar').nth(0).boundingBox())!;
  expect(await page.evaluate(([x, y]) => document.elementFromPoint(x, y)?.getAttribute('class'), [b.x + b.width / 2, b.y + b.height / 2])).toBe('rsx__bar rsx__bar--easy');
  // 没挂 key 的图例色块、堆叠柱里易和中的两段、刻度和图例的字不接指针
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  for (const sel of ['rect.rsx__seg--dead', 'rect.rsx__swatch--dead', 'text.rsx__tick', 'text.rsx__name']) expect(await pe(fig.locator(sel).first()), sel).toBe('none');
  // 补采的一截
  await slider(fig, 'r').press('End');
  const extra = fig.locator('.rsx__extras rect.rsx__extra').nth(19);
  await extra.scrollIntoViewIfNeeded();
  await point(extra, mobile);
  await expect(lit).toContainText(LINES.resample);
  await expect(page.locator('[data-hl-on]')).toHaveCount(IN_FIG.resample + 1);
});

test('the code is the hand-written solution of the page, the page has six questions with one 手撕, and window papers stay in the answers', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/sft-peft/sft_data_synthesis.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def keep_prob(p, n):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 6 个 @step，加上第 1 步之前 keep_prob 的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(5);
  await expect(code).toContainText('def grow_pool(seeds, candidates, threshold=0.7):');
  await expect(code).not.toContainText('def figure_readouts');
  await expect(code).not.toContainText('def power');
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  for (const [type, n] of [['概念', 1], ['对比', 1], ['计算', 1], ['开放', 2], ['手撕', 1]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  const cmp = page.locator('#interview .qi[data-qid="sftsynth-compare"]');
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  await expect(cmp).toContainText('在图上看。');
  await expect(page.locator('#interview .qi[data-qid="sftsynth-keep"] .answer__body')).toContainText('分别是 1.6 和 0.32 条。');
  const prose = page.locator('.prose');
  for (const t of [
    '合成以后怎样挑，见「SFT 数据：质量、数量与怎样挑」那一页。',
    '只在对的回答上做 SFT 和策略梯度的关系，见「策略梯度定理与 REINFORCE」那一页。',
    'R1 用 RL 训出的模型拒绝采样、再蒸馏给小模型，见「R1 式 RL：推理模型是怎么训出来的」那一页。',
    'RL 的任务和环境怎样合成，见「环境规模化：真实仓库、合成环境与自动出题」那一页。',
  ])
    await expect(prose).toContainText(t);
  for (const id of ['2607.17043', '2610.25812']) {
    await expect(prose, id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
});

test('the bands are the accent at three strengths, the resampled pieces are dashed, and the lit stroke stands out, in dark mode and again in light mode', async ({ page }) => {
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'fillOpacity' | 'strokeDasharray' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  for (const scheme of ['dark', 'light'] as const) {
    // 主题在加载时定，所以换了配色要重新打开页面
    await page.emulateMedia({ colorScheme: scheme });
    const fig = await open(page);
    const accent = await tokenColor(page, '--accent');
    for (const [band, op] of [['easy', '0.3'], ['mid', '0.6'], ['hard', '1']] as const) {
      const bar = fig.locator(`.rsx__bars rect.rsx__bar--${band}`).first();
      expect(await style(bar, 'fill'), `${scheme} ${band}`).toBe(accent);
      expect(await style(bar, 'fillOpacity'), `${scheme} ${band}`).toBe(op);
    }
    expect(await style(fig.locator('[data-v="share"]'), 'color')).toBe(accent);
    await slider(fig, 'r').press('End');
    const extra = fig.locator('.rsx__extras rect.rsx__extra').first();
    expect(await style(extra, 'stroke')).toBe(await tokenColor(page, '--text-2'));
    expect(await style(extra, 'strokeDasharray')).not.toBe('none');
    // 点亮以后：描边是 --link-hl（和三种填充都不同），补采的一截变成实线
    const hl = await tokenColor(page, '--link-hl');
    expect(hl).not.toBe(accent);
    await fig.locator('.rsx__extras').evaluate((el) => el.setAttribute('data-hl-on', ''));
    expect(await style(extra, 'stroke')).toBe(hl);
    expect(await style(extra, 'strokeDasharray')).toBe('none');
    const seg = fig.locator('.rsx__stack--prompts rect[data-hl="hard"]');
    await seg.evaluate((el) => el.setAttribute('data-hl-on', ''));
    expect(await style(seg, 'stroke')).toBe(hl);
  }
});

/** 出了画板的字、压在一起的图例 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.rsx svg').evaluate((svg: SVGSVGElement) => {
    const vb = svg.viewBox.baseVal;
    const out: string[] = [];
    for (const t of [...svg.querySelectorAll<SVGTextElement>('text')]) {
      const b = t.getBBox();
      if (b.x < vb.x + 1.5 || b.y < vb.y + 0.5 || b.x + b.width > vb.x + vb.width - 1.5 || b.y + b.height > vb.y + vb.height - 0.5) out.push(`画板：${t.textContent}`);
    }
    const names = [...svg.querySelectorAll<SVGTextElement>('text.rsx__name')].map((t) => [t.textContent, t.getBBox()] as const);
    for (const [i, [na, a]] of names.entries())
      for (const [nb, b] of names.slice(i + 1))
        if (a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height) out.push(`图例：${na} 压住 ${nb}`);
    return out;
  });
}

test('the figure fits, and the labels stay on the board at the corners of the sliders', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  const box = fig.locator('.rsx');
  for (const kk of ['Home', 'End'] as const) {
    await slider(fig, 'k').press(kk);
    for (const ck of ['Home', 'End'] as const) {
      await slider(fig, 'c').press(ck);
      for (const rk of ['Home', 'End'] as const) {
        await slider(fig, 'r').press(rk);
        await expect(box).toHaveAttribute('data-resample', rk === 'Home' ? '0' : '1');
        await expect(box).toHaveAttribute('data-k', kk === 'Home' ? '1' : '64');
        expect(await stray(fig), `${kk} ${ck} ${rk}`).toEqual([]);
      }
    }
  }
  await expectFiguresFit(page);
});

test('seven pages point here, three list it as related both ways, and it is the fourth page of the module', async ({ page }) => {
  test.slow();
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['instruction-tuning', 'sft-data-selection', 'synthetic-data']);
  for (const [p, where, t, both] of [
    ['sft-peft/instruction-tuning/', '.prose', `数据怎样让模型自己造（Self-Instruct、拒绝采样），见${TITLE}。`, true],
    ['sft-peft/sft-data-selection/', '.prose', `SFT 数据怎样生成，见${TITLE}；评测集的去污染留给以后讲评测的模块。`, true],
    ['pretraining/synthetic-data/', '.prose', `SFT 数据的合成见${TITLE}。`, true],
    ['rl-basics/policy-gradient/', '#interview', `只留下判对的回答时数据偏向通过率高的题，怎样补采见${TITLE}。`, false],
    ['rl-basics/on-off-policy/', '#interview', `过滤以后留下的数据偏向哪些题、怎样补采，见${TITLE}。`, false],
    ['reasoning/r1-style-rl/', '#interview', `按对错过滤留下的数据偏向容易的题，怎样补采见${TITLE}。`, false],
    ['rl-gym/env-scaling/', '#interview', `按测试过滤留下的轨迹偏向容易的任务，怎样补采见${TITLE}。`, false],
  ] as const) {
    await page.goto(p);
    await expect(page.locator(where), p).toContainText(t);
    await expect(page.locator('#related a[href$="sft-peft/sft-data-synthesis/"]'), p).toHaveCount(both ? 1 : 0);
  }
  await page.goto('sft-peft/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids).toEqual(['instruction-tuning', 'chat-template', 'sft-data-selection', 'sft-data-synthesis']);
  await expect(page.locator('article[data-topic="sft-data-synthesis"]')).toContainText('6 道面试题 · 含手撕');
  await page.goto('');
  await expect(page.locator('a[data-module="sft-peft"]')).toContainText('4 个知识点 · 22 题');
});
```

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/sft-data-synthesis.spec.ts`
Expected：`114 page(s) built`；`12 failed`（6 个测试 × 2 个项目，页面还不存在）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/sft-peft/sft-data-synthesis.mdx`：

````markdown
---
title: SFT 数据合成：Self-Instruct、Evol-Instruct、Magpie 与拒绝采样
module: sft-peft
order: 4
summary: SFT（监督微调）的数据可以让模型自己造。造指令有三种思路：从少量种子出发让模型仿写（Self-Instruct），把已有的指令一步步改难（Evol-Instruct），只给对齐模型用户消息之前的模板、让它自己写出提问（Magpie）。造回答常用拒绝采样，每道题采几个回答、只留下判对的再拿去 SFT（拒绝采样微调），STaR 和 Llama 3 的后训练把它一轮轮迭代。按对错过滤会偏向容易的题，难题常常一条也留不下，要按难度补采、给每道题设上限。合成数据还有答案泄露、生成者的偏好被放大、反复自训练时分布变窄和评测污染这些坑。
keyPoints:
  - 'Self-Instruct（2212.10560）从 175 条人写的种子任务出发，每一步抽 8 条指令当示例让 GPT-3 仿写，和池子里已有指令的 `ROUGE-L` 不低于 0.7 的新指令丢掉；多样性来自示例的随机组合和这道去重'
  - 'Evol-Instruct（2304.12244）把指令一轮轮改写：五种往深处改（加约束、加深、具体化、增加推理步骤、复杂化输入），一种往广处改（同一领域里更少见的新指令），每轮每条指令等概率挑一种。从 Alpaca 的 52K 条出发改 4 轮，合起来 250K 条，WizardLM 从中随机取 70K 条训练（v2 在 `LLaMA 7B` 上，会议版在 13B 上）'
  - 'Magpie（2406.08464）只给 `Llama-3-Instruct` 输入用户消息之前的模板，它自己写出一条提问，再把提问按正常的格式交给它回答；从 8B 和 70B 两个对齐模型抽了 400 万条。用 70B 抽出、过滤后的 30 万条 SFT `Llama-3-8B-Base`，`AlpacaEval` 2 的长度控制胜率 25.08 高于官方 `Llama-3-8B-Instruct` 的 22.92，`Arena-Hard` 上是 18.9 和 20.6'
  - '拒绝采样：通过率为 $p$ 的题采 $k$ 个回答，留下样本的概率是 $1-(1-p)^k$，期望答对 $kp$ 个。不设上限时答对的都留下，保留的样本里各题的份额正比于 $p$，和 $k$ 无关；`DART-Math`（2407.13690）在 `MetaMathQA` 里看到 MATH 最难一档的题有 51.1% 没有新回答；按难度补采的 59 万条和同样规模、同一个生成模型的普通拒绝采样相比，`Llama3-8B` 的 MATH 从 39.7 到 46.6'
  - 'STaR（2203.14465）只在最终答对的推理上微调，答错的题把答案当提示让模型倒推一条理由；拒绝采样微调（2308.01825）在 GSM8K 上每道题采 100 个、按算式去重，说不同推理路径的数量是关键。两者都是从当前模型采、按对错过滤再做 SFT，同一道题上和策略梯度同向'
stats:
  - { value: "约 0.81", label: "通过率 0.1 的题采 16 个、留下样本的概率" }
  - { value: "51.1%", label: "一个拒绝采样合成的数学数据集里，MATH 最难一档的题没有新回答的比例（2407.13690 §1）" }
  - { value: "400 万 → 30 万", label: "Magpie 从两个对齐模型抽出的指令和回答，和挑出的高质量样本（2406.08464）" }
questions:
  - id: sftsynth-instructions
    type: 概念
    q: Self-Instruct、Evol-Instruct、Magpie 各自怎样让模型写出指令？多样性各从哪里来？
    a: |
      - **Self-Instruct（2212.10560 v2 §2.2）。** 175 条人写的种子任务，每一步从任务池里抽 8 条指令当示例（6 条人写、2 条之前生成的），让原始的 GPT-3（`davinci`）写新指令；分类任务先生成标签再生成输入，免得输入都偏向一个标签。新指令和池子里任何一条已有指令的 `ROUGE-L` 都小于 0.7 才加进去，含「图片」这类模型处理不了的关键词的丢掉。数字和效果见「指令微调：SFT 在学什么」那一页「面试追问」一节里讲 Self-Instruct 和 Alpaca 的那道题。多样性来自示例的随机组合，加上和整个池子比的去重。
      - **Evol-Instruct（2304.12244 §3.2）。** 从已有的指令出发让 `ChatGPT` 改写。往深处改有五种提示（加约束、加深、具体化、增加推理步骤、复杂化输入），每次只「难一点」、最多加 10 到 20 个词；往广处改是在同一领域里写一条更少见、长短和难度差不多的新指令。每轮每条指令从六种提示里等概率挑一种（v2 §4.2）。改写失败的四种情形去掉：没有信息增量（由 `ChatGPT` 判断）、回答里有「sorry」而且不到 80 个词、回答只有标点和停用词、照抄了提示里的词；失败的指令原样放回池子，下一轮再试。多样性来自往广处改，难度来自往深处改。
      - **Magpie（2406.08464 v2 §2）。** 对齐模型是在「模板 + 用户消息」的格式上训的，只给它用户消息之前的那段模板（`Llama-3-8B-Instruct` 是 `<|start_header_id|>user<|end_header_id|>`），它会自己写出一条用户提问，直到生成结束符；再把提问套进正常的模板让它回答。不用种子、不用写提示。多样性来自对齐模型自己采样出的提问分布，所以要按任务类别、质量、难度、最近邻距离和 reward 过滤。
      - **对照。** Self-Instruct 和 Evol-Instruct 都要一个起点（种子或已有数据），Magpie 不要；三种都由更强或同等的模型写回答，质量的上限是写回答的模型。
      - **追问：怎样让同一个模型写出不同视角的数据？** Persona Hub（2406.20094）从网页数据（`RedPajama-V2`）里抽出 1,015,863,523 个人设，约为世界人口的 13%，把人设写进合成数据的提示里。用其中 109 万个人设让 `GPT-4` 出数学题、`gpt-4o` 写解答，留出 2 万道当测试，其余 107 万道 SFT `Qwen2-7B`，MATH 上是 64.9%（表 2）。解答来自 `GPT-4` 一级的模型，这是蒸馏，不是模型自己教自己。
  - id: sftsynth-compare
    type: 对比
    q: 对照本页「图示」一节，Self-Instruct、Evol-Instruct、Magpie、拒绝采样和 STaR 在谁出题、谁写回答、怎样过滤上有什么不同？哪几种会像图里那样偏向容易的题？
    a: |
      - **Self-Instruct。** 模型照着种子仿写出题，同一个模型写回答，按 `ROUGE-L` 去重和启发式规则过滤，不看回答对不对。
      - **Evol-Instruct。** 题目是改写已有的指令得到的，`ChatGPT` 写回答，过滤的是改写失败的样本（没有信息增量、模型答不了）。
      - **Magpie。** 对齐模型自己出题、自己回答，按模型打的质量和难度、嵌入的最近邻距离和 reward model 的分数过滤。
      - **拒绝采样。** 题目是现成的（训练集、人工收集的提示），当前模型写回答，按验证器或参考答案留下判对的。Llama 3（2407.21783 §4.2.2）每个提示通常从最新的模型采 10 到 30 个，用 reward model 挑最好的一个。
      - **STaR。** 题目现成，当前模型写推理，只留下最终答对的；答错的题给出正确答案让模型倒推一条理由，训练时去掉这个提示。
      - **在图上看。** 只有按对错过滤的拒绝采样和 STaR 会出现图里的偏差：通过率低的题留下样本的概率低，左边的柱从左到右不升，最右两根最矮（初值 $k = 8$ 时约 15%）；不设上限时，保留的样本里难题只占 6.3%，题目里难题占 40%。前三种按相似度、质量或改写是否成功过滤，偏差在别处（偏向写回答的模型擅长的题型、改写的模型能处理的难度）。
      - **追问：STaR 为什么每轮从原来的模型重新训？** 论文（2203.14465 v2 §3.1）说每收集一份新数据就从原始的预训练模型重新微调，免得过拟合；采样用的是上一轮训出的模型。STaR 在 6B 的 `GPT-J` 上，`CommonsenseQA` 是 72.5%，直接预测答案的微调是 60.0%，大约 30 倍大的 GPT-3 直接微调是 73.0%（表 1）。
  - id: sftsynth-keep
    type: 计算
    q: 一道题的通过率是 0.1，另一道是 0.02，每道题采 16 个回答、留下答对的。两道题各自留下样本的概率和期望条数是多少？保留的样本里难的那道占多少，每道题只留 1 条呢？一条也没留下的题再采 32 个，难的那道留下样本的概率和期望采样数变成多少？
    a: |
      - **留下样本的概率。** 16 个都答错的概率是 $(1-p)^{16}$。$0.9^{16} \approx 0.185$，所以第一道是 $0.815$；$0.98^{16} \approx 0.724$，第二道只有 $0.276$。
      - **期望条数。** 答对的个数服从 $\mathrm{Binomial}(16, p)$，期望是 $16p$，分别是 1.6 和 0.32 条。
      - **难题的占比。** 不设上限时，保留的样本里第二道占 $0.32 / (1.6 + 0.32) = 1/6 \approx 16.7\%$，两道题里它占一半；份额正比于 $p$，和采多少无关。每道题只留 1 条时，期望条数就是留下样本的概率，占比是 $0.276 / (0.815 + 0.276) \approx 25.3\%$。本页的占比都是保留的样本里的，两个期望之比。
      - **补采。** 第一轮全错（概率 0.724）时再采 32 个，一共是 48 个都错才留不下：$1 - 0.98^{48} \approx 0.621$。期望采样数是 $16 + 0.724 \times 32 \approx 39.2$，第一道只多到 $16 + 0.185 \times 32 \approx 21.9$。补采只花在没留下的题上，难题拿到的预算更多。
      - **追问：只补采就够了吗？** 补采把难题「留下一条」的概率拉上来，但条数的份额仍然偏向容易的题，要再给每道题设上限。`DART-Math`（2407.13690 §3.2）有两种做法：每道题采到留下 40 条为止（Uniform），或按失败率成比例地留，最难的留 192 条（Prop2Diff），每道题设采样数的上限。按 Prop2Diff 造的约 59 万条，`Llama3-8B` 的 MATH 比同样规模的普通拒绝采样从 39.7 到 46.6，GSM8K 几乎不变（81.7 和 81.1）。代价是总共采了约 1.5 亿个样本，用了约 160 个 A100 天（§4.3）。
  - id: sftsynth-rft-rl
    type: 开放
    q: 拒绝采样微调和 RL 是什么关系？什么时候只做拒绝采样就够了？
    a: |
      - **关系。** 从当前模型采、只留下判对的再做 SFT，在同一道题上和策略梯度同向，长短是它的 $1/p$ 倍，$p$ 是这道题的通过率；推导见「策略梯度定理与 REINFORCE」那一页「推导」一节讲和 SFT 的关系的那一段，那里把通过率记作 $J$。它也是过滤过的行为克隆，见「on-policy、off-policy 与 offline RL」那一页。和 RL 的差别是错的回答不用（没有负的优势），数据采一次训一轮，不是每一步都从当前策略采。
      - **拒绝采样微调（2308.01825 §3.3）。** 用 SFT 模型在 GSM8K 的每道题上以温度 0.7 采 100 个，去掉答案错或算式算错的，按算式列表去重，再和原数据一起从预训练模型微调。`LLaMA-7B` 从 SFT 的 35.9 到 41.7；合并 4 个模型的样本、每道题平均 12.84 条不同路径时到 49.3。作者说不同推理路径的数量是关键因素；33B 上没有提升，每道题只有 2.78 条不同路径，作者说它在训练集上过拟合了。
      - **迭代。** Llama 3（2407.21783 §4.1.6）做了 6 轮，每轮从最新的模型拒绝采样、收集新的偏好标注再训练。R1 用推理 RL 收敛的模型拒绝采样出约 60 万条推理数据，见「R1 式 RL：推理模型是怎么训出来的」那一页。
      - **够用的时候。** 底座在这些题上的通过率已经不低（采得到对的）、要的是把已有的能力变稳定、或者要把强模型的回答蒸馏给小模型时，拒绝采样微调简单、便宜。题目大多采不到对的，或者要模型学会避开错的做法时，需要 RL 用上错的回答，或者先补采、改难度分布。
      - **追问：控制变量以后谁更好？** 2026 年的 2610.25812（1 位作者，只看了摘要）：摘要说，它在一个程序生成的计数任务上用 `Qwen3-4B-Base` 加 LoRA，同样的提示、验证器和 token 上限下比较 GRPO 和拒绝采样微调，假设和证伪条件在训练前登记。摘要说，拒绝采样微调做了 27 次超参搜索，GRPO 在每种提示集上都更好，精选提示时留出测试集上高 10.9 分。摘要说，从当前策略重新采样的迭代式拒绝采样微调补回了其中的 3.2 分（约 30%）。摘要说，这是一个合成任务族、一个底座、每组三个种子上的结果。
  - id: sftsynth-pitfalls
    type: 开放
    q: 合成的 SFT 数据有哪些坑？各怎样防？
    a: |
      - **答案泄露进推理。** 采不到对的推理时，把标准答案给生成器看、让它写一条通往答案的推理，这样的推理按构造就是对的，按对错过滤抓不到，学生学到的是从答案倒推，见「R1 式 RL：推理模型是怎么训出来的」那一页「面试追问」一节里讲为什么给小模型用蒸馏的那道题。STaR 的「倒推」也给了答案，所以训练时去掉提示、只在模型最终答对的推理上训。
      - **生成者的偏好和错误被放大。** 写回答的模型会把自己的风格、长度和事实错误带进数据；再用模型打分过滤时，打分的模型自己也有偏好，例如评判的模型偏好长回答，见「SFT 数据：质量、数量与怎样挑」那一页「面试追问」一节里讲五种挑法的那道题。能用验证器判对错的就不用模型打分，再混入人写的数据、按来源分开评测。
      - **难度和覆盖的偏差。** 按对错过滤会丢掉难题（见本页「图示」一节），按相似度去重会丢掉同一类里的变体；要按难度补采、给每道题设上限，并统计合成数据的来源和题型。
      - **反复自训练时分布变窄。** 每一代都只用上一代生成的数据训练时，分布的尾部逐代消失；把真实数据留着、各代的数据累积起来时不会这样，预训练一侧的实验见「预训练里的合成数据：改写、教科书与模型崩溃」那一页。
      - **评测污染。** 生成模型可能背过基准的题，合成出的题会和测试集重合；要和测试集做 n-gram 或嵌入的去重，评测集的去污染留给以后讲评测的模块。
      - **追问：迭代指令微调里的崩溃是什么样的？** 2026 年的 2607.17043（7 位作者，只看了摘要）：摘要说，在合成数据上反复自我改进的指令微调里，崩溃不一定是整体变差，可能表现为能力的两极分化，强的技能更强、弱的更弱。摘要说，它提出 `KITE`，按失败的样本引导生成、按模型的知识边界和不确定性挑数据，在几个数据集和几个开源模型上改进得比强的合成数据基线更稳定；摘要里没有给数字。
  - id: sftsynth-code
    type: 手撕
    q: 写出拒绝采样里每道题留下样本的概率、每道题最多留 cap 条时留下条数的期望和补采以后的期望；再写 Self-Instruct 去重用的 `ROUGE-L`。
    a: |
      - **思路。** 留下样本的概率是 1 减去全错的概率。答对的个数 $X \sim \mathrm{Binomial}(n, p)$，有上限 $c$ 时 $\mathbb E[\min(X, c)] = \sum_{j=0}^{c-1} P(X > j)$，只要分布的前 $c$ 项。补采只发生在第一轮全错时，补采的条数和采样数都乘上 $(1-p)^k$。`ROUGE-L` 是最长公共子序列算出的精确率和召回率的调和平均。
      - **代码。**

        ```python
        def keep_prob(p, n):
            return 1 - (1 - p) ** n

        def capped_mean(p, n, cap=None):
            if cap is None or cap >= n:
                return n * p
            cdf = total = 0.0
            for j in range(cap):
                cdf += math.comb(n, j) * p ** j * (1 - p) ** (n - j)
                total += 1 - cdf
            return total

        def resampled(p, k, cap=None, extra=2):
            miss = (1 - p) ** k
            kept = capped_mean(p, k, cap) + miss * capped_mean(p, extra * k, cap)
            return keep_prob(p, (1 + extra) * k), kept, k + miss * extra * k

        def rouge_l(a, b):
            prev = [0] * (len(b) + 1)
            for x in a:
                cur = [0]
                for j, y in enumerate(b):
                    cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
                prev = cur
            if prev[-1] == 0:
                return 0.0
            prec, rec = prev[-1] / len(a), prev[-1] / len(b)
            return 2 * prec * rec / (prec + rec)
        ```

      - **常见的错。** 把留下的概率写成 $p^n$（$n$ 个全对）或 $1 - p^n$；忘了上限，按 $np$ 算有上限时的条数；补采的部分不乘 $(1-p)^k$，或者补采以后只算补采的 $2k$ 个；难题的占比按留下样本的题数算，而不是按保留的样本算。
      - **追问：Self-Instruct 的去重和谁比？** 和池子里所有已有的指令比，包括前面刚生成、刚加进去的，不只和种子比；本页的 `grow_pool` 就是这样写的。完整的实现和测试见本页「手撕」一节。
related: [instruction-tuning, sft-data-selection, synthetic-data]
papers:
  - { title: "STaR: Bootstrapping Reasoning With Reasoning", arxiv: "2203.14465", year: 2022 }
  - { title: "Self-Instruct: Aligning Language Models with Self-Generated Instructions", arxiv: "2212.10560", year: 2022 }
  - { title: "WizardLM: Empowering large pre-trained language models to follow complex instructions", arxiv: "2304.12244", year: 2023 }
  - { title: "Scaling Relationship on Learning Mathematical Reasoning with Large Language Models", arxiv: "2308.01825", year: 2023 }
  - { title: "Magpie: Alignment Data Synthesis from Scratch by Prompting Aligned LLMs with Nothing", arxiv: "2406.08464", year: 2024 }
  - { title: "Scaling Synthetic Data Creation with 1,000,000,000 Personas", arxiv: "2406.20094", year: 2024 }
  - { title: "DART-Math: Difficulty-Aware Rejection Tuning for Mathematical Problem-Solving", arxiv: "2407.13690", year: 2024 }
  - { title: "The Llama 3 Herd of Models", arxiv: "2407.21783", year: 2024 }
  - { title: "Learning from Synthetic Data without Model Collapse in Iterative Instruction Tuning", arxiv: "2607.17043", year: 2026 }
  - { title: "Is it RL or Data? A Controlled Comparison of GRPO and Rejection-Sampling Fine-Tuning", arxiv: "2610.25812", year: 2026 }
reviewed: false
updated: 2026-12-20
---
import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import RejectionExplorer from '@/components/viz/RejectionExplorer';

## 直觉

SFT（Supervised Fine-Tuning，监督微调）要成对的指令 $x$ 和回答 $y$。人写的数据贵，所以常让模型来写，指令和回答都可以。

写指令的办法有三类。Self-Instruct 给模型看几条种子任务，让它仿写新的；Evol-Instruct 把已有的指令一步步改难、改得更少见；Magpie 只给对齐模型用户消息之前的那段模板，它自己就会写出一条提问。写回答时，有标准答案或验证器的题（数学、代码）常用拒绝采样，每道题让模型 $\pi_\theta$ 采 $k$ 个回答，只留下判对的，再拿这些回答做 SFT，叫拒绝采样微调。STaR 把采样和微调一轮轮迭代，Llama 3 的后训练也做了 6 轮。

<mark>按对错过滤，留下的数据偏向模型已经会的题。通过率 $p$ 低的题，$k$ 个回答全错的概率 $(1-p)^k$ 大，常常一条也留不下；就算留下了，不设上限时期望条数 $kp$ 也和 $p$ 成正比。所以要按难度补采、给每道题设上限。</mark>

指令微调本身学的是什么、只在回答上算损失，见「指令微调：SFT 在学什么」那一页。合成以后怎样挑，见「SFT 数据：质量、数量与怎样挑」那一页。只在对的回答上做 SFT 和策略梯度的关系，见「策略梯度定理与 REINFORCE」那一页。R1 用 RL 训出的模型拒绝采样、再蒸馏给小模型，见「R1 式 RL：推理模型是怎么训出来的」那一页。预训练里的改写和合成教科书，见「预训练里的合成数据：改写、教科书与模型崩溃」那一页。RL 的任务和环境怎样合成，见「环境规模化：真实仓库、合成环境与自动出题」那一页。

## 图示

<RejectionExplorer client:visible />

20 道示意题的通过率 $p$ 是编的，从 0.9 降到 0.02，按 $p \ge 0.5$、$0.1 \le p < 0.5$、$p < 0.1$ 分成易、中、难三档，各 5、7、8 道。每道题采 $k$ 个回答、留下答对的，最多留 $c$ 条；打开补采时，一条也没留下的题再采 $2k$ 个。左边 20 根柱是每道题留下样本的概率，从左到右不升；补采多留下的一截画在柱顶，$k = 8$ 时容易的 5 道题第一轮几乎都留下了，这一截薄得几乎看不出来；右边两根堆叠柱是三档在 20 道题里和在保留的样本（期望）里的占比。读数是留下样本的题数和其中的难题数、保留的样本数、难题在保留的样本里的占比和总采样数，都是二项分布上的精确期望。初值是 $k = 8$、不设上限、不补采：留下样本的题 12.9 道，难题 8 道里只有 2.3 道；保留的样本 42.9 条，难题只占 6.3%；一共采 160 次。

不设上限时，把 $k$ 从 1 拖到 64，占比一直是 6.3%：每道题的期望条数是 $kp$，份额正比于 $p$，采得再多也不变。把上限拖到 1，占比变成在留下样本的题里的份额，$k = 8$ 时是 17.7%，$k = 64$ 时是 37.0%。再打开补采，$k = 8$、上限 1 时难题留下的从 2.3 道到 4.8 道，占比到 29.0%，总采样数从 160 到 274.2。

<Callout type="warn">

示意：真实的题目没有事先知道的通过率，要先采样估计；不同的题、不同的模型差别很大。图里只说明按对错过滤以后，保留的数据怎样随 $k$、上限和补采变化。

</Callout>

## 推导

**记号。** $x$ 是指令，$y$ 是回答，$\pi_\theta$ 是采样的模型。一道题的通过率是 $p$，即 $\pi_\theta$ 采一个回答、答对的概率；每道题采 $k$ 个，答对的个数 $X \sim \mathrm{Binomial}(k, p)$，每道题最多留 $c$ 条。第 $i$ 道题答对的个数记作 $X_i$，「难」是通过率低于 0.1 的那一档题。`ROUGE-L` 一段里，$a$、$b$ 是两串词，$|a|$、$|b|$ 是它们的词数，$L$ 是它们最长公共子序列的长度。

**留下样本的概率。** 采 $k$ 个都答错的概率是 $(1-p)^k$，所以

$$
P(X \ge 1) = 1 - (1-p)^k
$$

$k = 1$ 时就是 $p$。$p = 0.1$、$k = 16$ 时约 0.81，$p = 0.02$ 时约 0.28。

**有上限时留下的条数。** $\min(X, c)$ 的期望可以写成尾概率之和：

$$
\mathbb E[\min(X, c)] = \sum_{j=0}^{c-1} P(X > j)
$$

不设上限时是 $kp$；$c = 1$ 时就是 $P(X \ge 1)$。

**难题的占比。** 本页的占比是难题在保留的样本里的份额，两个期望之比：

$$
\frac{\sum_{i \in \text{难}} \mathbb E[\min(X_i, c)]}{\sum_i \mathbb E[\min(X_i, c)]}
$$

不设上限时分子分母都乘了 $k$，结果只取决于各题的 $p$。

**补采。** 第一轮全错（概率 $(1-p)^k$）时再采 $2k$ 个，留下样本的概率变成 $1 - (1-p)^{3k}$，期望采样数是 $k + (1-p)^k \cdot 2k$，期望条数是第一轮的加上 $(1-p)^k$ 乘上第二轮的。

**`ROUGE-L`。** 两串词 $a$、$b$ 的最长公共子序列长 $L$，精确率 $L/|a|$、召回率 $L/|b|$，`ROUGE-L` 取两者的调和平均。Self-Instruct 只把和池子里每一条已有指令的 `ROUGE-L` 都小于 0.7 的新指令加进去。

## 手撕

纯 Python：`keep_prob` 算留下样本的概率，`capped_mean` 算有上限时留下条数的期望，`prompt_stats` 算一道题补采前后的期望，`totals` 把各题加起来并算难题的占比，`rouge_l` 算两串词的 `ROUGE-L`，`grow_pool` 按 Self-Instruct 的规则往池子里加指令。幂按循环乘出来，和图的数据逐位一样；`power`、`band` 和图用的 `FIG_P`、`figure_readouts` 在同一个文件里，不在下面显示的部分。测试把每次采样的对错逐个列出来，核对有上限时的期望和补采，核对不设上限时难题的占比和 $k$ 无关、每道题只留 1 条时等于按题算的占比，核对图的读数，以及 `grow_pool` 和刚加进去的指令也要比。

<AnnotatedCode src="sft-peft/sft_data_synthesis.py" region="main" />
````

`stats` 的 `label` 里不能有反引号（内容校验会报 `stats[1].label is plain text`），所以第二条不写数据集的名字，写成「一个拒绝采样合成的数学数据集里」。

- [ ] **Step 9: 七页指过来、三个 spec、README**

`src/content/topics/sft-peft/instruction-tuning.mdx`，「直觉」一节最后一段，Task 4 加的一句后面：

原文：

```markdown
SFT 的数据怎样挑、挑多少、训几遍，见「SFT 数据：质量、数量与怎样挑」那一页。
```

改成：

```markdown
SFT 的数据怎样挑、挑多少、训几遍，见「SFT 数据：质量、数量与怎样挑」那一页。数据怎样让模型自己造（Self-Instruct、拒绝采样），见「SFT 数据合成：Self-Instruct、Evol-Instruct、Magpie 与拒绝采样」那一页。
```

`src/content/topics/sft-peft/instruction-tuning.mdx`，`related`：

原文：

```yaml
related: [chat-template, sft-data-selection, mid-training-annealing]
```

改成：

```yaml
related: [chat-template, sft-data-selection, sft-data-synthesis, mid-training-annealing]
```

`tests/e2e/instruction-tuning.spec.ts`，最后一个测试里 `related` 的断言：

原文：

```ts
  expect(related).toEqual(['chat-template', 'sft-data-selection', 'mid-training-annealing']);
```

改成：

```ts
  expect(related).toEqual(['chat-template', 'sft-data-selection', 'sft-data-synthesis', 'mid-training-annealing']);
```

`src/content/topics/sft-peft/sft-data-selection.mdx`，「直觉」一节最后一段，Task 4 留下的那句纯文字（本页的）改成指向新页：

原文：

```markdown
SFT 数据怎样生成，留给讲 SFT 数据合成的一页，评测集的去污染留给以后讲评测的模块。
```

改成：

```markdown
SFT 数据怎样生成，见「SFT 数据合成：Self-Instruct、Evol-Instruct、Magpie 与拒绝采样」那一页；评测集的去污染留给以后讲评测的模块。
```

`src/content/topics/sft-peft/sft-data-selection.mdx`，`related`：

原文：

```yaml
related: [instruction-tuning, thinking-budget, data-curation, difficulty-curriculum]
```

改成：

```yaml
related: [instruction-tuning, sft-data-synthesis, thinking-budget, data-curation, difficulty-curriculum]
```

`tests/e2e/sft-data-selection.spec.ts`，最后一个测试里 `related` 的断言：

原文：

```ts
  expect(related).toEqual(['instruction-tuning', 'thinking-budget', 'data-curation', 'difficulty-curriculum']);
```

改成：

```ts
  expect(related).toEqual(['instruction-tuning', 'sft-data-synthesis', 'thinking-budget', 'data-curation', 'difficulty-curriculum']);
```

`src/content/topics/pretraining/synthetic-data.mdx`，「直觉」一节最后一段那句纯文字的占位改成指向新页，分成两句（每句只有一个全角冒号）。11c 页面，执行前要复核：

原文：

```markdown
SFT 数据的合成留给以后讲 SFT 的模块；用老师的 logits
```

改成：

```markdown
SFT 数据的合成见「SFT 数据合成：Self-Instruct、Evol-Instruct、Magpie 与拒绝采样」那一页。用老师的 logits
```

`src/content/topics/pretraining/synthetic-data.mdx`，`related`（11c 页面，执行前要复核）：

原文：

```yaml
related: [data-curation, data-constrained-scaling, env-scaling, pretraining-distillation]
```

改成：

```yaml
related: [data-curation, data-constrained-scaling, env-scaling, pretraining-distillation, sft-data-synthesis]
```

`tests/e2e/synthetic-data.spec.ts`，最后一个测试里 `related` 的断言（11c 改过这个 spec，执行前要复核）：

原文：

```ts
  expect(related).toEqual(['data-curation', 'data-constrained-scaling', 'env-scaling', 'pretraining-distillation']);
```

改成：

```ts
  expect(related).toEqual(['data-curation', 'data-constrained-scaling', 'env-scaling', 'pretraining-distillation', 'sft-data-synthesis']);
```

`src/content/topics/rl-basics/policy-gradient.mdx`，对照图示比 REINFORCE 和只在对的回答上做 SFT 的那道题，答案里讲数据是谁采的一条的末尾（这一页已有 6 个 `related`，只加一句；11c 页面，执行前要复核）：

原文：

```markdown
就不是策略梯度了，期望不是对当前的 $\pi_\theta$ 取的。
```

改成：

```markdown
就不是策略梯度了，期望不是对当前的 $\pi_\theta$ 取的。只留下判对的回答时数据偏向通过率高的题，怎样补采见「SFT 数据合成：Self-Instruct、Evol-Instruct、Magpie 与拒绝采样」那一页。
```

`src/content/topics/rl-basics/on-off-policy.mdx`，讲外推误差和 DPO 为什么算 offline 的那道题，答案里 DPO 一段的末尾、Task 1 加的一句后面（这一页已有 5 个 `related`，只加一句）：

原文：

```markdown
SFT 的数据和目标见「指令微调：SFT 在学什么」那一页。
```

改成：

```markdown
SFT 的数据和目标见「指令微调：SFT 在学什么」那一页。过滤以后留下的数据偏向哪些题、怎样补采，见「SFT 数据合成：Self-Instruct、Evol-Instruct、Magpie 与拒绝采样」那一页。
```

`src/content/topics/reasoning/r1-style-rl.mdx`，讲 R1 在 R1-Zero 之外加了哪几个阶段的那道题，答案里第 3 步的末尾（这一页已有 5 个 `related`，只加一句；11c 页面，执行前要复核）：

原文：

```markdown
从底座重新训，不是接着推理 RL 的模型训。
```

改成：

```markdown
从底座重新训，不是接着推理 RL 的模型训。按对错过滤留下的数据偏向容易的题，怎样补采见「SFT 数据合成：Self-Instruct、Evol-Instruct、Magpie 与拒绝采样」那一页。
```

`src/content/topics/rl-gym/env-scaling.mdx`，对照图示比五种环境来源的那道题，答案里讲训练方式的一条的末尾（这一页已有 5 个 `related`，只加一句）：

原文：

```markdown
Absolute Zero、R-Zero 和 `SPIRAL` 都是 RL。
```

改成：

```markdown
Absolute Zero、R-Zero 和 `SPIRAL` 都是 RL。按测试过滤留下的轨迹偏向容易的任务，怎样补采见「SFT 数据合成：Self-Instruct、Evol-Instruct、Magpie 与拒绝采样」那一页。
```

`README.md`，解法清单，接在 `sft-peft/sft_data_selection.py` 一条后面：

原文：

```markdown
以及本页计算题的 0.4、0.9、1.1；页面上没有对应的手撕题）、
```

改成：

```markdown
以及本页计算题的 0.4、0.9、1.1；页面上没有对应的手撕题）、`sft-peft/sft_data_synthesis.py`（纯 Python；拒绝采样里每道题留下样本的概率 `1 - (1 - p)^n`（幂按循环乘出来），每道题最多留 cap 条时留下条数的期望（`P(X > j)` 对 j 从 0 到 cap - 1 求和），第一轮一条都没留下的题再采 2k 个以后的期望，各题加起来时难题在保留的样本里的占比，以及 `ROUGE-L` 和 Self-Instruct 往池子里加指令的规则。测试把每次采样的对错逐个列出来，核对有上限时的期望和补采，核对不设上限时难题的占比和 k 无关、每道题只留 1 条时等于按题算的占比、图的读数和 `src/lib/rejection-sampling.ts` 一样且 70 种组合都离进位的中点远，以及 `grow_pool` 也和刚加进去的指令比）、
```

- [ ] **Step 10: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/sft-data-synthesis.spec.ts tests/e2e/instruction-tuning.spec.ts tests/e2e/sft-data-selection.spec.ts tests/e2e/synthetic-data.spec.ts tests/e2e/policy-gradient.spec.ts tests/e2e/on-off-policy.spec.ts tests/e2e/r1-style-rl.spec.ts tests/e2e/env-scaling.spec.ts tests/e2e/samples.spec.ts tests/e2e/home.spec.ts tests/e2e/module.spec.ts`
Expected：`115 page(s) built`；`312 passed`（本页 6 个测试 × 2 个项目，其余十个 spec 照旧通过，`samples.spec.ts` 按知识点数多 2 个）。

E2E 也要抓得住典型的错误。每次只做一处修改，`npm run build` 后跑 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/sft-data-synthesis.spec.ts`，看到失败后恢复（先 `cp` 到 `.superpowers/sdd/12a-logs/bak/`，看完 `cp` 回来，再 `cmp`）；最后一条改完恢复以后再 `npm run build` 一次：

- `.rsx__bar--easy { fill: var(--accent); fill-opacity: 0.3; }` 改成 `.rsx__bar--easy { fill: var(--accent); fill-opacity: 0.6; }`（`src/styles/viz.css`，易和中两档分不开）：`2 failed`
- `.viz-svg [data-hl-on] .rsx__extra { stroke-dasharray: none; }` 改成 ``（`src/styles/viz.css`，点亮以后补采的一截还是虚线）：`2 failed`
- `.viz-svg .rsx__swatch--dead, .viz-svg .rsx__seg--dead { pointer-events: none; }` 改成 ``（`src/styles/viz.css`，没挂 key 的色块又接指针）：`2 failed`
- `samples = k + miss * extra  # @hl:budget` 改成 `samples = k + miss * extra  # @hl:cap`（`solutions/sft-peft/sft_data_synthesis.py`，采样数那一行挂错了 key）：`2 failed`
- `    # @step:6 ` 改成 `    # `（`solutions/sft-peft/sft_data_synthesis.py`，grow_pool 那一步没有标出来）：`2 failed`
- `<AnnotatedCode src="sft-peft/sft_data_synthesis.py" region="main" />` 改成 `<AnnotatedCode src="sft-peft/sft_data_synthesis.py" />`（`src/content/topics/sft-peft/sft-data-synthesis.mdx`，显示了整个文件）：`2 failed`
- `在图上看。` 改成 `看图。`（`src/content/topics/sft-peft/sft-data-synthesis.mdx`，对比题的答案没写「在图上看」）：`2 failed`
- `分别是 1.6 和 0.32 条。` 改成 `分别是 1.6 和 0.3 条。`（`src/content/topics/sft-peft/sft-data-synthesis.mdx`，计算题的期望条数）：`2 failed`
- `related: [instruction-tuning, sft-data-selection, synthetic-data]` 改成 `related: [sft-data-selection, instruction-tuning, synthetic-data]`（`src/content/topics/sft-peft/sft-data-synthesis.mdx`，related 的顺序变了）：`2 failed`
- `order: 4` 改成 `order: 2`（`src/content/topics/sft-peft/sft-data-synthesis.mdx`，在模块里的位置变了）：`2 failed`
- `只留下判对的回答时数据偏向通过率高的题，怎样补采见「SFT 数据合成：Self-Instruct、Evol-Instruct、Magpie 与拒绝采样」那一页。` 改成 ``（`src/content/topics/rl-basics/policy-gradient.mdx`，去掉 policy-gradient 的指向）：`2 failed`
- `补采以后多留下的` 改成 `补采多留下的`（`src/components/viz/RejectionExplorer.tsx`，图例的字改了）：`2 failed`
- `.rsx__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }` 改成 `.rsx__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); } .viz-explorable:has(.rsx) .viz-slider { grid-template-columns: auto minmax(0, 1fr) 22em; }`（`src/styles/viz.css`，后面多一条本图自己的滑块版式，值一栏太宽，轨道被挤没）：`2 failed`

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  132 passed (132)`、`Tests  1204 passed (1204)`（和 Task 5 一样，本任务没有单元测试）；pytest `1041 passed`（多了 `test_sft_data_synthesis.py` 的 7 个）；`115 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（没有这个 venv 就跳过）
Expected：`1041 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test`
Expected：0 failed，`1582 passed`、`12 skipped`（本页的 spec 6 × 2 个，`samples.spec.ts` 按知识点数多 2 个）。跑完 `lsof -nP -iTCP:4397 -sTCP:LISTEN` 没有输出。

Run: `command grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 163、对比 97、计算 86、开放 103、手撕 76，共 525 题。

Run: `python3 -c 'import re;s=open("dist/index.html",encoding="utf-8").read();t=re.sub(r"<[^>]+>"," ",s);t=re.sub(r"\s+"," ",t);[print(m) for m in re.findall(r"(SFT 与 PEFT|手撕代码|预训练|RL 基础|RL Gym / 环境) (\d+ 个知识点 · \d+ 题|待补充)",t)]'`
Expected：`('预训练', '11 个知识点 · 60 题')`、`('RL 基础', '10 个知识点 · 53 题')`、`('SFT 与 PEFT', '4 个知识点 · 22 题')`、`('RL Gym / 环境', '10 个知识点 · 53 题')`、`('手撕代码', '91 个知识点 · 81 题')`。

Run: `command grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少" src/content/topics/sft-peft solutions/sft-peft`
Expected：没有输出。

本页按 id 引用的论文都在 `papers` 里、`papers` 里的 arXiv 条目按 id 排好序，2026 年 6 月以后的 id 只出现在答案里：

```bash
f=src/content/topics/sft-peft/sft-data-synthesis.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
```

Expected：`sft-data-synthesis.mdx [] [] True` 和 `[]`。

每句话最多一个全角冒号：

Run: `python3 .superpowers/sdd/10c-logs/colons.py src/content/topics/sft-peft/sft-data-synthesis.mdx src/content/topics/sft-peft/instruction-tuning.mdx src/content/topics/sft-peft/sft-data-selection.mdx src/content/topics/pretraining/synthetic-data.mdx src/content/topics/rl-basics/policy-gradient.mdx src/content/topics/rl-basics/on-off-policy.mdx src/content/topics/rl-gym/env-scaling.mdx`
Expected：没有输出。r1-style-rl 原来就有 5 句有两个全角冒号（冷启动、第 ④ 步、能力边界、长度上限、串行计算那几句），本计划加的句子不在里面，这一页不在上面的命令里；`python3 .superpowers/sdd/10c-logs/colons.py src/content/topics/reasoning/r1-style-rl.mdx | wc -l` 在本任务前后都是 `5`。

- [ ] **Step 12: 量表格、公式、代码块和图**

起预览：`npx astro preview --port 4399 --host 127.0.0.1`（它自己转到后台；npx 的 PID 不是监听的进程，用 `lsof -nP -t -iTCP:4399 -sTCP:LISTEN` 找到监听的 PID，`ps -o command= -p <PID>` 确认是本仓库的 `astro preview`）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs sft-peft/sft-data-synthesis/ sft-peft/instruction-tuning/ sft-peft/sft-data-selection/ pretraining/synthetic-data/ rl-basics/policy-gradient/ rl-basics/on-off-policy/ reasoning/r1-style-rl/ rl-gym/env-scaling/; done`
Expected：两种配色一样。本页 `tables=[] displays=3 cut=0 minDisplaySlack=515 pageOverflow=0`，390 下 `pageOverflow=0 scrollingDisplays=0`。改到的七页 1280 下都是 `cut=0`、`pageOverflow=0`（表的余量 instruction-tuning 55px、sft-data-selection 116px、on-off-policy 49px、env-scaling 100px，其余三页没有表），390 下都是 `scrollingDisplays=0`。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs sft-peft/sft-data-synthesis/ sft-peft/instruction-tuning/ sft-peft/sft-data-selection/ pretraining/synthetic-data/ rl-basics/policy-gradient/ rl-basics/on-off-policy/ reasoning/r1-style-rl/ rl-gym/env-scaling/ sft-peft/`
Expected：1280 下每一页都是 `scrollingPre=[] scrollingAc=[]`。390 下代码块在自己的框里横向滚动，不算问题（本页的 AnnotatedCode 多出 244px，答案里的代码块 341px）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/12a-logs/slack390.mjs sft-peft/sft-data-synthesis/`
Expected：`displays=3 min390=105`，没有 `LOW` 行（答案里只有行内公式）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/12a-logs/svgfit.mjs figure.viz-explorable sft-peft/sft-data-synthesis/`
Expected：`[1280] … texts=9 pageOverflow=0 svgWidth=704` 和 `[390] … texts=9 pageOverflow=0 svgWidth=294`，下面没有别的行（9 个字都在画板里、互不重叠）。390 下四行读数各自换行，不出框（每一行的 `scrollWidth` 等于 `clientWidth`）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/12a-logs/work/sliderw.mjs sft-peft/sft-data-synthesis/`（十种宽度下三条滑块轨道的宽度和名字的高度）
Expected：十行，每一行三个轨道都宽于 100px、名字都是 `h23`（一行），例如 `601 采样数 k=398 h23  最多留几条=382 h23  补采 2k 个=386 h23` 和 `1280 采样数 k=223 h23  最多留几条=207 h23  补采 2k 个=211 h23`；最窄的是 1024 下的 `最多留几条=195`。

量完按 PID 停掉预览，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 人工看一遍**

1280 和 390、亮色和暗色各看一遍：图里 20 根柱从左到右不升，易、中、难三档是同一个主色、不透明度不同，打开补采时柱顶多出虚线的一截、图例多一项；指着代码里挂了 key 的五行，图里对应的柱、读数或堆叠柱的一段亮起来，描边和三种填充都分得开；滑块拖到两头，纵轴的「100%」、横轴下的说明和两根堆叠柱下的「题目」「样本」都在画板里；390 下四行读数不出框；三个滑块的名字都只占一行，轨道都拖得动，「补采 2k 个」的值是「开」「关」。「推导」一节的式子在 390 下不滚动；「手撕」一节的代码块只显示 region 里的六个函数，⚠️ 两个、💡 一个。instruction-tuning、sft-data-selection、synthetic-data 的「直觉」最后一段，policy-gradient、on-off-policy、r1-style-rl、env-scaling 的答案里，指向本页的标题都能点开。

- [ ] **Step 14: 提交**

```bash
git add solutions/sft-peft/sft_data_synthesis.py solutions/sft-peft/test_sft_data_synthesis.py src/content/topics/sft-peft/sft-data-synthesis.mdx tests/e2e/sft-data-synthesis.spec.ts src/content/topics/sft-peft/instruction-tuning.mdx src/content/topics/sft-peft/sft-data-selection.mdx src/content/topics/pretraining/synthetic-data.mdx tests/e2e/instruction-tuning.spec.ts tests/e2e/sft-data-selection.spec.ts tests/e2e/synthetic-data.spec.ts src/content/topics/rl-basics/policy-gradient.mdx src/content/topics/rl-basics/on-off-policy.mdx src/content/topics/reasoning/r1-style-rl.mdx src/content/topics/rl-gym/env-scaling.mdx README.md
git commit -m "feat: sft-data-synthesis topic, the fourth and last page of plan 12a in the sft-peft module, with how models write instructions (Self-Instruct's 175 seed tasks, 8 demonstrations per step and new instructions kept only below 0.7 ROUGE-L against the whole pool, Evol-Instruct's five in-depth prompts, one in-breadth prompt and four elimination rules, 250K instructions from Alpaca's 52K in 4 rounds and 70K sampled for WizardLM, Magpie's pre-query template with 4M extracted from the 8B and 70B Llama-3-Instruct and 300K selected, LC 25.08 against 22.92 on AlpacaEval 2 and 18.9 against 20.6 on Arena-Hard for Llama-3-8B-Base, Persona Hub's 1,015,863,523 personas as distillation from GPT-4), a text comparison of who writes the question and the answer and how each method filters, rejection sampling and its bias toward easy prompts (the keep probability 1 - (1 - p)^k, the share of kept samples proportional to p and independent of k without a cap, DART-Math's 51.1% of the hardest MATH queries without a new response in MetaMathQA, Prop2Diff's 590K samples taking Llama3-8B from 39.7 to 46.6 on MATH against vanilla rejection tuning at the same size and generator, about 150M samples and 160 A100 days), STaR's rationalization and restart from the pretrained model, rejection sampling fine-tuning on GSM8K (100 samples per question at temperature 0.7, LLaMA-7B from 35.9 to 41.7 and 49.3 with four models' samples, no gain on 33B), Llama 3's six rounds and R1's 600K reasoning samples, the calculation question (0.815 and 0.276, 1.6 and 0.32, 16.7% and 25.3%, 0.621, 39.2 and 21.9), the pitfalls (answers leaking into rationales, the preferences of the generator and the judge, difficulty and coverage, narrowing under repeated self-training, contamination) and window papers only in follow-ups; RejectionExplorer in the figure section; in pure Python the keep probability, E[min(X, cap)], resampling 2k more for prompts that kept nothing, the totals with the hard share over kept samples, ROUGE-L and grow_pool, tested on both Pythons against a listing of every outcome with the figure's readouts and both sides of the guards pinned, and E2E, whose first test checks that every slider track is wider than 100px and every slider name is one line and that the last bar is about 15% at k = 8 and 72.5% at k = 64; instruction-tuning, sft-data-selection, synthetic-data, policy-gradient, on-off-policy, r1-style-rl and env-scaling point here, the first three list it as related, and synthetic-data's placeholder for SFT data synthesis becomes a pointer"
```

---

## 依赖已有页面的原文

下面 35 条原文在本计划开始以前就在分支上，各用 1 次；另外 17 处「原文」锚在本计划前面的任务写的行上（instruction-tuning 和 sft-data-selection 的句子、`related` 和 spec，README 里 Task 2 到 Task 4 加的条目，on-off-policy 里 Task 1 加的一句），不在这里。
- 6 条在 `src/data/glossary.ts` 和 README 的共享位置上（`WSD` 那一条也算在下面 11c 的 10 条里）：缩写表 `SFT` 一条的 `desc`（Task 1）和 `entries` 的末尾（Task 3），README 的 Compare 图注一条（Task 1）、图组件清单（`MlpBackpropStepper` 那一条，Task 2）、联动 key 清单（mlp-backprop 那一段的开头，Task 2）、「现有的解法」（`coding/mlp_backprop.py` 那一条，Task 3）；Task 4 到 Task 6 的 README 改动接在本计划前面加的条目上。
- **10 条在 11c 写或改过的页面上，执行前要复核**（说明里写着「11c 页面，执行前要复核」）：mid-training-annealing 的一句、`related` 和它 spec 的断言（11c 写的页面），缩写表里 11c 加的 `WSD`，synthetic-data 的一句、`related` 和它 spec 的断言（11b 的页面，11c 改过），policy-gradient 的两句、r1-style-rl 的一句（11c 改过这两页的别的行）。11c 的终审修改（D189）改过 mid-training-annealing 的 spec 的另一行，不在锚上。这些页面上只锚一句、`related` 的一行和 spec 里单独的一行，不锚整段。
- 其余 20 条在第 2 到第 6 批写的页面和 spec 上（on-off-policy、rlhf-rlaif、rl-env-interface、loss-aggregation、tool-use-rl、hybrid-thinking、thinking-budget、data-curation、difficulty-curriculum、data-constrained-scaling、env-scaling），都是 `reviewed: false`。

规划时在四棵树上逐条确认过，35 行都打印 `1`：演练的基线（11c 的重放 `f2cd403` 加 `36ee4c5`）、真仓库 11c 的最后一个功能提交 `5ff9954`、11c 终审修改以后合进 `main` 的 `421b1e9`（D189），和现在的 `main` `7d0af87`（D190 以后）。开始前在本分支上再跑一遍，每行都应该打印 `1`；有不是 `1` 的，按那一条的「找不到时」处理，处理完在那个任务的提交说明里不用另写。

1. Task 1，`src/data/glossary.ts`，`SFT` 的 `desc` 把「人工写好的」改成「人写或模型生成的」，加上 `topic`。找不到时：`SFT` 一条的 `desc` 变了：只把「人工写好的」换成「人写或模型生成的」，再加上 `topic`。
2. Task 1，`src/content/topics/pretraining/mid-training-annealing.mdx`，`midtrain-what` 的「和 SFT 的区别」一条末尾（11c 页面，执行前要复核）。找不到时：这句被改写或删掉了：把「改成」里新加的一句接在同一段（答案里是同一条）的末尾；找不到这一段时停下来问控制方，不要另找地方。
3. Task 1，`src/content/topics/pretraining/mid-training-annealing.mdx`，`related`（11c 页面，执行前要复核）。找不到时：这一行变了（别的计划给这一页加过 `related`）：在现有的列表里按「改成」的位置加上本计划的 id，别的不动；加完超过 8 个时停下来问控制方。
4. Task 1，`src/content/topics/rl-basics/on-off-policy.mdx`，`onoff-offline` 的答案里讲 SFT 是行为克隆的一句后面。找不到时：这句被改写或删掉了：把「改成」里新加的一句接在同一段（答案里是同一条）的末尾；找不到这一段时停下来问控制方，不要另找地方。
5. Task 1，`src/content/topics/rl-basics/policy-gradient.mdx`，「推导」一节「和 SFT 的关系」一段的末尾（11c 页面，执行前要复核）。找不到时：这句被改写或删掉了：把「改成」里新加的一句接在同一段（答案里是同一条）的末尾；找不到这一段时停下来问控制方，不要另找地方。
6. Task 1，`src/content/topics/alignment-rl/rlhf-rlaif.mdx`，`rlhf-stages` 的答案里 SFT 那一步的末尾。找不到时：这句被改写或删掉了：把「改成」里新加的一句接在同一段（答案里是同一条）的末尾；找不到这一段时停下来问控制方，不要另找地方。
7. Task 1，`README.md`，「组件」一节 Compare 的图注那一条后面。找不到时：这一条被别的计划改过：在同一个清单里找到同一个条目，照「改成」插在它前面（或后面），别的条目不动。
8. Task 1，`tests/e2e/mid-training-annealing.spec.ts`，最后一个测试里 `related` 的断言（11c 的 spec，执行前要复核）。找不到时：断言变了：照这一页改完以后的 `related` 重写这个列表（`.sort()` 的断言按字母排，其余和页面的顺序一样）。
9. Task 2，`README.md`，组件列表在 `MlpBackpropStepper` 那一条前面加 `ChatTemplateStepper`。找不到时：这一条被别的计划改过：在同一个清单里找到同一个条目，照「改成」插在它前面（或后面），别的条目不动。
10. Task 2，`README.md`，联动 key 的列表在 mlp-backprop 前面加 chat-template 的 key。找不到时：这一条被别的计划改过：在同一个清单里找到同一个条目，照「改成」插在它前面（或后面），别的条目不动。
11. Task 3，`src/data/glossary.ts`，`WSD` 一条后面加上 `BOS`、`EOS`（11c 加的 `WSD`，执行前要复核）。找不到时：`entries` 的最后一条不是 `WSD` 了：把 `BOS`、`EOS` 两条加在 `entries` 数组的最后。
12. Task 3，`src/content/topics/rl-gym/rl-env-interface.mdx`，`gymenv-mask` 的「容易错的地方」一条末尾。找不到时：这句被改写或删掉了：把「改成」里新加的一句接在同一段（答案里是同一条）的末尾；找不到这一段时停下来问控制方，不要另找地方。
13. Task 3，`src/content/topics/rl-gym/rl-env-interface.mdx`，`related`。找不到时：这一行变了（别的计划给这一页加过 `related`）：在现有的列表里按「改成」的位置加上本计划的 id，别的不动；加完超过 8 个时停下来问控制方。
14. Task 3，`src/content/topics/alignment-rl/loss-aggregation.mdx`，「直觉」一节讲 GSPO 的一段后面，另起一段。找不到时：这句被改写或删掉了：把「改成」里新加的一句接在同一段（答案里是同一条）的末尾；找不到这一段时停下来问控制方，不要另找地方。
15. Task 3，`src/content/topics/alignment-rl/loss-aggregation.mdx`，`related`。找不到时：这一行变了（别的计划给这一页加过 `related`）：在现有的列表里按「改成」的位置加上本计划的 id，别的不动；加完超过 8 个时停下来问控制方。
16. Task 3，`src/content/topics/rl-gym/tool-use-rl.mdx`，`toolrl-mask` 的「一般的道理」一条末尾。找不到时：这句被改写或删掉了：把「改成」里新加的一句接在同一段（答案里是同一条）的末尾；找不到这一段时停下来问控制方，不要另找地方。
17. Task 3，`src/content/topics/rl-gym/tool-use-rl.mdx`，`related`。找不到时：这一行变了（别的计划给这一页加过 `related`）：在现有的列表里按「改成」的位置加上本计划的 id，别的不动；加完超过 8 个时停下来问控制方。
18. Task 3，`src/content/topics/reasoning/hybrid-thinking.mdx`，`hybrid-switch` 讲 `/think`、`/no_think` 的一条末尾。找不到时：这句被改写或删掉了：把「改成」里新加的一句接在同一段（答案里是同一条）的末尾；找不到这一段时停下来问控制方，不要另找地方。
19. Task 3，`src/content/topics/reasoning/hybrid-thinking.mdx`，`related`。找不到时：这一行变了（别的计划给这一页加过 `related`）：在现有的列表里按「改成」的位置加上本计划的 id，别的不动；加完超过 8 个时停下来问控制方。
20. Task 3，`README.md`，「手撕代码」一节的解法列表，`coding/mlp_backprop.py` 前面。找不到时：这一条被别的计划改过：在同一个清单里找到同一个条目，照「改成」插在它前面（或后面），别的条目不动。
21. Task 4，`src/content/topics/reasoning/thinking-budget.mdx`，`budget-forcing` 的答案里讲 s1 怎样训的一句后面。找不到时：这句被改写或删掉了：把「改成」里新加的一句接在同一段（答案里是同一条）的末尾；找不到这一段时停下来问控制方，不要另找地方。
22. Task 4，`src/content/topics/reasoning/thinking-budget.mdx`，`related`。找不到时：这一行变了（别的计划给这一页加过 `related`）：在现有的列表里按「改成」的位置加上本计划的 id，别的不动；加完超过 8 个时停下来问控制方。
23. Task 4，`src/content/topics/pretraining/data-curation.mdx`，「直觉」一节最后一段，讲合成数据的一句后面。找不到时：这句被改写或删掉了：把「改成」里新加的一句接在同一段（答案里是同一条）的末尾；找不到这一段时停下来问控制方，不要另找地方。
24. Task 4，`src/content/topics/pretraining/data-curation.mdx`，`related`。找不到时：这一行变了（别的计划给这一页加过 `related`）：在现有的列表里按「改成」的位置加上本计划的 id，别的不动；加完超过 8 个时停下来问控制方。
25. Task 4，`src/content/topics/rl-gym/difficulty-curriculum.mdx`，「直觉」一节最后一段的末尾。找不到时：这句被改写或删掉了：把「改成」里新加的一句接在同一段（答案里是同一条）的末尾；找不到这一段时停下来问控制方，不要另找地方。
26. Task 4，`src/content/topics/rl-gym/difficulty-curriculum.mdx`，`related`。找不到时：这一行变了（别的计划给这一页加过 `related`）：在现有的列表里按「改成」的位置加上本计划的 id，别的不动；加完超过 8 个时停下来问控制方。
27. Task 4，`src/content/topics/pretraining/data-constrained-scaling.mdx`，「直觉」一节最后一段的末尾（这一页已有 5 个 `related`，只加一句）。找不到时：这句被改写或删掉了：把「改成」里新加的一句接在同一段（答案里是同一条）的末尾；找不到这一段时停下来问控制方，不要另找地方。
28. Task 4，`tests/e2e/data-curation.spec.ts`，最后一个测试的标题和 `related` 的个数，加一条指向本页的断言。找不到时：测试的标题或个数变了：照改完以后的 `related` 改个数，把指向本计划那一页的断言加在这个测试里。
29. Task 4，`tests/e2e/difficulty-curriculum.spec.ts`，最后一个测试里 `related` 的断言（排序以后比较）。找不到时：断言变了：照这一页改完以后的 `related` 重写这个列表（`.sort()` 的断言按字母排，其余和页面的顺序一样）。
30. Task 6，`src/content/topics/pretraining/synthetic-data.mdx`，「直觉」一节最后一段那句纯文字的占位改成指向新页，分成两句（每句只有一个全角冒号）。11c 页面，执行前要复核。找不到时：这句占位已经被别的计划换掉了：只把「改成」里指向本计划那一页的一句接在同一段的末尾。
31. Task 6，`src/content/topics/pretraining/synthetic-data.mdx`，`related`（11c 页面，执行前要复核）。找不到时：这一行变了（别的计划给这一页加过 `related`）：在现有的列表里按「改成」的位置加上本计划的 id，别的不动；加完超过 8 个时停下来问控制方。
32. Task 6，`tests/e2e/synthetic-data.spec.ts`，最后一个测试里 `related` 的断言（11c 改过这个 spec，执行前要复核）。找不到时：断言变了：照这一页改完以后的 `related` 重写这个列表（`.sort()` 的断言按字母排，其余和页面的顺序一样）。
33. Task 6，`src/content/topics/rl-basics/policy-gradient.mdx`，对照图示比 REINFORCE 和只在对的回答上做 SFT 的那道题，答案里讲数据是谁采的一条的末尾（这一页已有 6 个 `related`，只加一句；11c 页面，执行前要复核）。找不到时：这句被改写或删掉了：把「改成」里新加的一句接在同一段（答案里是同一条）的末尾；找不到这一段时停下来问控制方，不要另找地方。
34. Task 6，`src/content/topics/reasoning/r1-style-rl.mdx`，讲 R1 在 R1-Zero 之外加了哪几个阶段的那道题，答案里第 3 步的末尾（这一页已有 5 个 `related`，只加一句；11c 页面，执行前要复核）。找不到时：这句被改写或删掉了：把「改成」里新加的一句接在同一段（答案里是同一条）的末尾；找不到这一段时停下来问控制方，不要另找地方。
35. Task 6，`src/content/topics/rl-gym/env-scaling.mdx`，对照图示比五种环境来源的那道题，答案里讲训练方式的一条的末尾（这一页已有 5 个 `related`，只加一句）。找不到时：这句被改写或删掉了：把「改成」里新加的一句接在同一段（答案里是同一条）的末尾；找不到这一段时停下来问控制方，不要另找地方。

```bash
python3 -c 'print(open("src/data/glossary.ts", encoding="utf-8").read().count("      desc: \x27在人工写好的「指令 → 回答」数据上继续用下一个 token 的交叉熵训练；RLHF 一般从 SFT 模型出发。\x27,\n    },\n"))'
command grep -cF '这样的「底座」已经不是纯粹的底座，比较不同的底座时要注意。' src/content/topics/pretraining/mid-training-annealing.mdx
command grep -cxF 'related: [data-mixing, pretraining-distillation, mid-training-for-rl]' src/content/topics/pretraining/mid-training-annealing.mdx
command grep -cF 'SFT 是最简单的 offline 方法，就是行为克隆；拒绝采样微调先用 verifier 过滤，再做行为克隆。' src/content/topics/rl-basics/on-off-policy.mdx
command grep -cF '这就是拒绝采样微调和期望 reward 的 RL 的差别。' src/content/topics/rl-basics/policy-gradient.mdx
command grep -cF '在上面做监督微调，得到 SFT 模型。' src/content/topics/alignment-rl/rlhf-rlaif.mdx
python3 -c 'print(open("README.md", encoding="utf-8").read().count("  - 图注写在 `<Fragment slot=\"caption\">…</Fragment>` 里，前后各空一行，才会按 Markdown 解析。\n"))'
command grep -cxF "  expect(related).toEqual(['data-mixing', 'pretraining-distillation', 'mid-training-for-rl']);" tests/e2e/mid-training-annealing.spec.ts
command grep -cF '  - `MlpBackpropStepper`（' README.md
command grep -cF '；mlp-backprop 的计算图节点 `z1`' README.md
python3 -c 'print(open("src/data/glossary.ts", encoding="utf-8").read().count("      topic: \x27mid-training-annealing\x27,\n    },\n  ],\n"))'
command grep -cF '模板替环境写的部分不进。' src/content/topics/rl-gym/rl-env-interface.mdx
command grep -cxF 'related: [mdp-bellman, code-env-hacking, tool-use-rl, multi-turn-credit]' src/content/topics/rl-gym/rl-env-interface.mdx
python3 -c 'print(open("src/content/topics/alignment-rl/loss-aggregation.mdx", encoding="utf-8").read().count("还有一种「序列级」容易混淆：GSPO 的序列级说的是概率比，不是聚合方式，见「GRPO 变体：RLOO / Dr. GRPO / DAPO / GSPO / CISPO」那一页。\n"))'
command grep -cxF 'related: [grpo-variants, rl-scaling, overthinking, policy-gradient]' src/content/topics/alignment-rl/loss-aggregation.mdx
command grep -cF '细节、容易错的地方和 Search-R1 掩与不掩的对比，见「从 Gym 到 LLM 环境：reset / step、多轮交互与观测掩码」那一页。' src/content/topics/rl-gym/tool-use-rl.mdx
command grep -cxF 'related: [rl-env-interface, multi-turn-credit, env-scaling]' src/content/topics/rl-gym/tool-use-rl.mdx
command grep -cF '开发者也可以直接在模板里接上一个空思考块，让模型不思考。' src/content/topics/reasoning/hybrid-thinking.mdx
command grep -cxF 'related: [r1-style-rl, thinking-budget, overthinking]' src/content/topics/reasoning/hybrid-thinking.mdx
command grep -cF '、`coding/mlp_backprop.py`（NumPy，测试里有中心差分的梯度检查）。' README.md
command grep -cF '在 `Qwen2.5-32B-Instruct` 上 SFT，16 块 H100 训 26 分钟。' src/content/topics/reasoning/thinking-budget.mdx
command grep -cxF 'related: [test-time-scaling, hybrid-thinking, overthinking]' src/content/topics/reasoning/thinking-budget.mdx
command grep -cF '把低质量的网页改写成合成数据，见「预训练里的合成数据：改写、教科书与模型崩溃」那一页。' src/content/topics/pretraining/data-curation.mdx
command grep -cxF 'related: [data-mixing, data-constrained-scaling, synthetic-data]' src/content/topics/pretraining/data-curation.mdx
command grep -cF '自动出题时只留解题者答对次数在中间的题，见「环境规模化：真实仓库、合成环境与自动出题」那一页。' src/content/topics/rl-gym/difficulty-curriculum.mdx
command grep -cxF 'related: [env-scaling, rl-scaling, rl-reasoning-boundary, data-mixing]' src/content/topics/rl-gym/difficulty-curriculum.mdx
python3 -c 'print(open("src/content/topics/pretraining/data-constrained-scaling.mdx", encoding="utf-8").read().count("混合里各来源的权重怎样定，见「数据配比：DoReMi、Data Mixing Laws 与 RegMix」那一页。\n\n## 图示"))'
python3 -c 'print(open("tests/e2e/data-curation.spec.ts", encoding="utf-8").read().count("test(\x27it is the fourth page of the module, and lists data-mixing, data-constrained-scaling and synthetic-data as related\x27, async ({ page }) => {\n  await page.goto(URL);\n  await expect(page.locator(\x27#related a\x27)).toHaveCount(3);\n"))'
python3 -c 'print(open("tests/e2e/difficulty-curriculum.spec.ts", encoding="utf-8").read().count("  expect(related.sort()).toEqual([\x27data-mixing\x27, \x27env-scaling\x27, \x27rl-reasoning-boundary\x27, \x27rl-scaling\x27]);\n"))'
command grep -cF 'SFT 数据的合成留给以后讲 SFT 的模块；用老师的 logits' src/content/topics/pretraining/synthetic-data.mdx
command grep -cxF 'related: [data-curation, data-constrained-scaling, env-scaling, pretraining-distillation]' src/content/topics/pretraining/synthetic-data.mdx
command grep -cxF "  expect(related).toEqual(['data-curation', 'data-constrained-scaling', 'env-scaling', 'pretraining-distillation']);" tests/e2e/synthetic-data.spec.ts
command grep -cF '就不是策略梯度了，期望不是对当前的 $\pi_\theta$ 取的。' src/content/topics/rl-basics/policy-gradient.mdx
command grep -cF '从底座重新训，不是接着推理 RL 的模型训。' src/content/topics/reasoning/r1-style-rl.mdx
command grep -cF 'Absolute Zero、R-Zero 和 `SPIRAL` 都是 RL。' src/content/topics/rl-gym/env-scaling.mdx
```

## Self-review

- **brief 的覆盖：** 四页、22 题、order 1–4，题目 id 前缀照前沿文件 D 节（`ift-`、`chattpl-`、`sftsel-`、`sftsynth-`）；两张图（chat-template 的 Stepper、sft-data-synthesis 的 Explorable）都精确算，图注都有「示意」，另外两页是只有维度表的 Compare；两个必做的手撕（`chat_template.py` 用 CPU PyTorch，`sft_data_synthesis.py` 用纯 Python）都写了，sft-data-selection 的可选解法写了、不出手撕题（Design decision 5）；四个新页面的 `related` 照前沿文件 D 节的建议；缩写表的 `SFT` 指到 instruction-tuning，登记 `BOS`、`EOS`（D186 (5)）；15 个已有页面各加一句指针（Design decision 11 和 File Structure），这些页面的 `reviewed`、`updated` 都不动。
- **11c 审核后确认的事实：** Design decision 10 逐条写了怎样落实（滑块的名字写短、点亮的颜色等于警示色时加细的正文色边、守卫两边都钉、公式的每个参数都变一次、图里看得到的句子按像素核对、`aria-label` 带上读数的限定、「正比」写出范围、每个符号都在「记号」里、反引号的写法一致、新页面的 `updated` 写实施当天）。D190 合进 `main` 以后，RejectionExplorer 不另写滑块的版式（Task 5 Step 6）。
- **变异检查：** 单元测试 Task 2、5 各 23、24 条，pytest Task 3、4、6 各 14、13、15 条，E2E Task 1、3、4、6 各 7、10、11、13 条，每条写了改哪一行、应该看到几个失败。brief 点名的都在（Global Constraints 的「测试要能区分方案」一条列了每一种）。每张清单都在演练树上它那个任务的提交上逐条跑过，失败的个数和清单一致；四张 E2E 清单又在 `main` 的重放上跑过（见下面的「重放」）。
- **没有占位：** 每一步的代码、命令和预期输出都写全了；四个页面的 MDX、三个解法和它们的测试、两个组件、两个库文件和单元测试、四个 spec、三段 CSS 都是演练树上提交过的文件原样贴进来的。
- **名字一致：** Task 2、5 的 Interfaces 里的函数名、`data-v`、联动 key 和 Task 3、6 的 spec、页面、`@hl` 一致（演练时每个任务的 E2E 都过了）；两个 Python 孪生的读数和 TypeScript 的逐个相同（单元测试和 pytest 钉的是同一组数）。
- **演练时改过的地方（都已经在上面的文字里）：** RejectionExplorer 的画板左边留 34px（30 时「100%」离画板只剩 1.5px）；sft-data-selection 的 `LESS` 式子第一版在 390 下只余 7px，改成 $g_i(z')$、$\Gamma_i(z)$ 以后余 44px；chat-template 的两行守卫第一版让代码块在 1280 下滚动 52px，拆到 89 列以内以后不滚；sft-data-synthesis 的两行代码（`type(cap) is not int`、返回的字典分两行）。照「11c 审核后确认的事实」改的：三个滑块的名字改短（原来的长名字在 601 像素宽、两列时把轨道挤到 83、67、3px），chat-template 点亮的掩码格子加 0.6px 的 `--text` 边，几个孪生补上接受一侧的断言和「不查下界」「收得太紧」的变异，`maxLen` 换成 10 和 6 各算一次，四页的「记号」补全，反引号按 Design decision 8 统一，sft-data-synthesis 的「图示」写「几乎看不出来」（截图里容易的 5 道题顶上有一条细线）；chat-template 的颜色测试里 `.ctx__pads` 有 4 组（每行一组），改成取第一组。
- **重放：** 计划的文字在 `main` 的 `7d0af87`（11c 到 D189、D190 都在上面）的 `git archive` 上（`/private/tmp/p12a-d190`，基线提交 `57c9a86`）用 `.superpowers/sdd/12a-logs/replay.py` 从 Task 1 重放到 Task 6（`e64b4d4`、`da3e01f`、`74933b8`、`ea7d005`、`2f09c20`、`f3577bb`；patch 在 `.superpowers/sdd/12a-logs/bundles/p12a-main7d0-patches/`），和演练树逐个任务比较（`.superpowers/sdd/12a-logs/cmp.sh`）：六个任务改的文件和演练树一样（Task 1 到 Task 6 依次 10、5、12、13、5、15 个），提交说明逐字相同，每个任务自己的改动相同；整个文件不同的只有 README、`viz.css`、mid-training-annealing 的 MDX 和 spec，是基线不同（11c 的审核和终审改过 mid-training-annealing，D190 改过 README 的 Explorable 一条和 `viz.css` 的滑块）。重放树上跑了开始前和 Task 6 以后的完整检查（见「预期的数字」）、四个任务的量宽命令（15 条，端口换成 4397，数和上面写的一样）和 Task 1、3、4、6 的 E2E 变异清单（在 Task 6 的树上，41 条里 40 条的失败个数和清单一致；Task 4 的 `related` 那一条锚的行 Task 6 会改，在 Task 6 的树上找不到，它只在演练树的 Task 4 提交上跑过）。演练树 `/private/tmp/p12a-scratch`（分支 `base11c`，在 `36ee4c5` 上）上同一份文字的重放是 `bf78229`、`b30f932`、`2211763`、`fafa089`、`a74cae9`、`8ce7ddb`（bundle `.superpowers/sdd/12a-logs/bundles/p12a-t6.bundle`，要先有 `f2cd403`）。
