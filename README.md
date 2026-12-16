# LLM 面试复习

LLM Research Scientist 面试快速复习网站。Astro 静态站，部署在 GitHub Pages。

## 开发

```bash
npm install
npm run dev          # http://localhost:4321（只监听本机）
npm run typecheck    # 类型检查（astro sync + tsc；只查 .ts / .tsx）
npm test             # 单元测试（Vitest）
npm run test:py      # 手撕代码的测试（pytest，见下文「手撕代码」）
npm run build        # 构建 + 生成搜索索引（dist/）
npm run test:e2e     # 端到端测试（会自动启动 npm run preview）
npm run check        # 以上全部
```

首次运行 E2E 前执行一次 `npx playwright install chromium`。E2E 和 `npm run preview` 默认用 4399 端口（只监听本机）；被占用时可用 `E2E_PORT` 指定其他端口，例如 `E2E_PORT=4400 npm run test:e2e`。搜索只在 `build` 之后可用（`npm run preview`）。

## 写一个知识点

1. 在 `src/content/topics/<模块 id>/` 下新建 `<知识点 id>.mdx`，模块 id 见 `src/content/modules.yaml`。
2. 头部字段：`title`、`module`、`order`、`summary`、`keyPoints`（3–5 条）、`questions`（≥3 道，`id` 全站唯一，`type` ∈ 概念/对比/计算/开放/手撕）、`reviewed`、`updated`；可选 `stats`、`related`、`papers`。
3. 正文用标准二级标题：`## 直觉`、`## 图示`、`## 推导`、`## 手撕`（会自动显示 `01 // intuition` 这类编号标签）。
4. 提示框：在 frontmatter 后写 `import Callout from '@/components/content/Callout.astro';`，正文中用 `<Callout type="warn|ask|ok">…</Callout>`。
5. 缩写：正文里出现的全大写缩写（至少 2 个大写字母，如 GQA、BF16）必须先登记到 `src/data/glossary.ts`（英文全称、中文名、一句话解释、可选的详解知识点）。详解页会在 TL;DR 里列出本页缩写，并在每个缩写第一次出现的地方加虚下划线，点开显示全称。代码和公式里的不算。用 `npm run dev` 预览时，改了 `src/data/glossary.ts` 需要重启 dev server，正文里的标注才会更新。
6. 并排对比图：在 `## 图示` 下用 `Compare` + `ComparePanel`，写法见下面「组件」一节，例子是 `src/content/topics/transformer/attention-variants.mdx`、`distributed/zero-fsdp.mdx`（4 个面板，手机上 2×2）和 `alignment-rl/ppo-dpo-grpo.mdx`（3 个面板，`mobile="stack"`）。有「图示」一节时，对比题下方会自动出现「↑ 回看图示对比」。维度表的单元格要写短（每格大约 14 个汉字以内），细节写进表下的图注：`smoke.spec.ts` 在 1280 宽下逐页检查，维度表横向滚动就失败。
7. 新写或修改的内容 `reviewed: false`；审核通过后改为 `true` 并更新 `updated`。
8. 只用公开资料：网站对整个互联网公开。

E2E 里的站点级数字（题目总数、各题型的题数、可点开的模块和首页卡片上的数字、每个知识点页的题数、arXiv 论文数、「未审核」徽标和相关链接）由 `tests/e2e/content.ts` 在测试时直接读 `src/content` 算出，增删知识点、题目或改 `reviewed` 不用改测试。它用 `yaml` 包解析头部：`yaml` 是 Astro 自带的依赖，没有单独写进 `package.json`；哪天升级 Astro 后它不在了，E2E 会在 import 时报错。`samples.spec.ts` 给每个知识点生成一个测试，检查题数、论文数、徽标、相关链接（链接必须双向：A 的 `related` 里有 B，B 的也要有 A）和章节顺序（直觉 / 图示 / 推导 / 手撕 / 面试追问 / 论文，图示和手撕可以没有）；第一阶段的 5 个样例另外保留写死的结构要求（六节编号、一份带标注的代码、原有的相关链接）。还有几处写死了 attention-variants 页的细节：`glossary.spec.ts` 的缩写顺序、`figure.spec.ts` 要求只有 1 道对比题、`quiz-bank.spec.ts` 要求 `repeat_interleave` 恰好命中一道题。给 attention-variants 加题、或者在别处写 `repeat_interleave` 时，要一起看这三个文件。

构建时会校验头部字段、`related` 是否存在并且双向（A 列了 B，B 也要列 A）、题目 id 是否重复、`updated` 是否晚于今天、缩写是否已登记，有错误构建会失败。

## 组件

交互组件用 React 写（`src/components/viz/`），在 MDX 里 import 后使用。不加 `client:*` 指令时只在构建期渲染成静态 HTML；需要交互的才加 `client:visible`（滚动到可见时才加载脚本）。新组件要在电脑（1280×800）和手机（390×844）、亮色和暗色主题下都检查一遍。

- **Explorable（参数滑块 + 随参数变化的图）**：`import { Explorable } from '@/components/viz/Explorable';`。`label`（读屏用的整体说明，必填）、`params` 是 `{ key, label, min, max, step?, initial, format? }[]`，`children` 是 `(values) => 图`。`children` 是函数，不能直接从 MDX 传给水合的组件，所以每个用法包成一个自己的组件（例子：`src/components/viz/KvCacheExplorer.tsx`），MDX 里写 `<KvCacheExplorer client:visible />`。手机上滑块占满整行。
- **Stepper（分步动画）**：`import { Stepper } from '@/components/viz/Stepper';`。`label`（读屏用的整体说明，必填）、`steps` 是 `{ title, caption? }[]`，`children` 是 `(step) => 图`（step 从 0 开始）。和 Explorable 一样包成自己的组件，用 `client:visible`。只有「上一步 / 下一步」两个按钮（焦点在图内时也可以按 ← / →），不自动播放。
- **图元**（`src/components/viz/primitives/`）：`Board`（点阵画板，所有 SVG 图的外壳）、`Block`（张量方块，可等分成格）、`HeadRow`（一行 head 圆点）、`Arrow`（箭头 / 连线）、`Slider`（滑块）、`Heatmap`（热力图：`values` 是按行给出的 0–1 的数，`null` 表示被 mask 的格子；`hl`、`maskHl` 是普通格子和被 mask 的格子的联动 key，`focusCol`、`focusHl` 给一列加框，`rowLabels`、`colLabels` 是行列标签；颜色深浅就是值，格子里不写字。attention 的 softmax、熵、causal softmax 等纯函数在 `src/lib/attention.ts`）。配色用 `tone`：`muted` 灰（不在讨论的部分）、`accent` 主色（当前讨论的部分）、`warn`、`ok`、`latent`。颜色都来自 `src/styles/tokens.css`，暗色主题自动适配；样式在 `src/styles/viz.css`。
- **Compare（并排对比）**：`import Compare from '@/components/compare/Compare.astro';`、`import ComparePanel from '@/components/compare/ComparePanel.astro';`。
  - `<Compare label legend? legendNote? corner? columns? rows?>` 里直接放若干个 `<ComparePanel name note? from?>…</ComparePanel>`（必须是直接子元素）。电脑上面板排成一行，面板之间的箭头上写 `from`（从上一个变体怎么演变过来）；手机上默认排成两列网格（4 个面板就是 2×2），箭头隐藏；面板内容宽时写 `mobile="stack"`，改成上下堆叠、箭头朝下。
  - `columns` 是维度表的列 `{ label, key?, hl? }`：`key: true` 的列整列高亮（关键差异），`hl` 是联动高亮的 key。`rows` 是 `{ name, cells }`，`cells` 每列一格，支持行内 Markdown 和 `$公式$`；格数不对构建会失败。
  - 图注写在 `<Fragment slot="caption">…</Fragment>` 里，前后各空一行，才会按 Markdown 解析。
  - 面板里可以放任意组件，例如 `HeadShare`（`import HeadShare from '@/components/viz/HeadShare';`，写 `<HeadShare name heads kv cache max ratio? />`：`kv` 是 KV head 个数或 `"latent"`，`cache` 是每个 token、每层缓存的数（单位 d_h），`max` 是同一张图里最大的 `cache`，四根条因此用同一比例尺；`kv` 必须整除 `heads`，否则构建失败）。
- **各知识点的图**：每张图一个组件，几何和数据放在 `src/lib/` 里、有单元测试。
  - `RopeExplorer`（rope）：Explorable，拖动 query 位置 m 和 key 位置 n；画图的是 `RopeClocks`（`m`、`n`），4 对维度各一个钟面，数据在 `src/lib/rope.ts`。
  - `ZeroShards`（zero-fsdp 的 Compare 面板，静态）：`<ZeroShards name stage gpus />`，`stage` 是 0（DDP）到 3。
  - `FsdpStepper`（zero-fsdp 的「图示」，`client:visible`）：Stepper，FSDP（`FULL_SHARD`）一层的 7 步通信过程。两者的数据都在 `src/lib/zero.ts`。
  - `TrainLoop`（ppo-dpo-grpo 和 rlvr 的 Compare 面板）：`<TrainLoop method="ppo|grpo|dpo|rlvr-ppo|rlvr-grpo" />`，四个模型各要训练、冻结还是不需要；两种 RLVR 把 reward model 换成警示色的「验证器」（`ModelUse` 的 `'rule'`，是一段程序，不算模型）。数据在 `src/lib/alignment.ts`。
  - `FeedbackFlow`（rlhf-rlaif 的 Compare 面板，静态）：`<FeedbackFlow kind="rlhf|rlaif|cai" />`，一条偏好反馈流程的五步（RL 的起点、采两个回答、谁来比较、训练偏好模型、带 KL 惩罚的 RL），CAI 多一个指向第 1 步和第 3 步的原则清单，数据和几何在 `src/lib/feedback-flow.ts`。
  - `RmPanel`（reward-models 的 Compare 面板，静态）：`<RmPanel kind="bt|gen|rubric" />`，同一个回答交给一种 reward model：输入、中间过程、出分方式、读数，最下面的虚线框是它怎么训练。数据、rubric 的细则和分数在 `src/lib/rm-panel.ts`。
  - `StepScores`（prm-orm 的 Compare 面板，静态）：`<StepScores kind="orm|prm" />`，同一条 5 步、第 3 步算错的解答：ORM 给整条一个分；PRM 给每一步一个分并取 min 聚合，右边两列是 8 次续写的成功次数和由此得到的硬标签。数据和聚合函数在 `src/lib/step-scores.ts`。
  - `PpoClipExplorer`（ppo-clip-gae）：Explorable，切换优势的符号，拖动 clip 范围 ε、概率比 ρ 和 GAE 的 λ；画图的是 `PpoClipPlots`（`sign`、`eps`、`rho`、`lam`），上面是 clip 目标随 ρ 的折线和梯度为 0 的区间（A < 0 时加上 dual-clip 的下界），下面是 GAE 前 16 步的权重 λ^l。数据和几何在 `src/lib/ppo-clip.ts`。
  - `KlEstimatorExplorer`（kl-estimators）：Explorable，拖动 π_ref 偏离 π_θ 的程度 s；画图的是 `KlCurves`（`s`），三条曲线是 k1、k2、k3 随 x = log(π_ref/π_θ) 的变化，每条曲线上 4 个点是玩具分布的 4 个 token，水平虚线是真实的 KL；下面的读数按 π_θ 精确算出每个估计量的均值、偏差和标准差。数据和几何在 `src/lib/kl-estimators.ts`。读数的三行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `klx__` 一节。
  - `DpoLossPanel`（dpo-variants 的 Compare 面板，静态）：`<DpoLossPanel kind="dpo|ipo|kto|simpo" />`，loss 随 margin 的曲线（DPO 以外的面板用虚线画上 DPO 作对照，KTO 有好、坏两条，IPO 的目标和 SimPO 的 γ 是竖虚线，圆点是 m = 0 的位置），下面是 m = 0 时的 loss 和两个标签（要不要 π_ref、序列 log-prob 求和还是按长度平均，和 DPO 不同的标签用警示色）。数据和几何在 `src/lib/dpo-loss.ts`；标签是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `dlp__` 一节。
  - `GrpoVariantPanel`（grpo-variants 的 Compare 面板，静态）：`<GrpoVariantPanel kind="drgrpo|dapo|gspo|cispo" />`，GRPO 目标的五项（基线、std、聚合、比值、clip）从上到下各占一行，这种变体改掉的两项用警示色，其余照抄 GRPO，最下面是「和 GRPO 不同的 N 项」。数据在 `src/lib/grpo-variants.ts`。行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `grv__` 一节；同一节用 `.cmp:has(.grv)` 去掉了这张图面板之间的箭头（四个变体都直接从 GRPO 改出来，不是演变关系）。
  - `AggWeightsExplorer`（loss-aggregation）：Explorable，拖动一条正确回答和一条错误回答的长度；画图的是 `AggBars`（`pos`、`neg`），GRPO、DAPO、Dr. GRPO 三行，每行两个矩形，宽是回答长度、高是每个 token 在 loss 里的权重、面积是这条回答的总权重，下面的读数是同样的数。数据和几何在 `src/lib/loss-aggregation.ts`。读数的行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `agx__` 一节。
  - `ClipHigherExplorer`（entropy-collapse）：Explorable，拖动 p_old、ε_low 和 ε_high；画图的是 `ClipWedge`（`p`、`epsLow`、`epsHigh`），横轴 p_old、纵轴 p_new，阴影是 A > 0 和 A < 0 都还有梯度的范围（上边是 A > 0 的上界 min(1, (1 + ε_high)·p_old)，下边是 A < 0 的下界），虚线是对称 ε = 0.2 的上界，下面的读数是当前 p_old 的上下界。数据和几何在 `src/lib/clip-higher.ts`。读数的行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `chx__` 一节。
  - `MismatchStepper`（train-inference-mismatch，`client:visible`）：Stepper，一条 6 个 token 的回答在 5 步里的概率：sampler 采样、trainer 用同一份权重重算（ρ = π/μ）、trainer 已经更新（r = π′/π）、TIS 和 mask 修正、刷新 sampler；画图的是 `MismatchFigure`（`step`），最右一列是整条回答的比值和权重。数据在 `src/lib/mismatch.ts`。出界的格子用 `--warn-bg` 的底和 `--warn-text` 的字，样式在 `viz.css` 的 `mm__` 一节。
  - `ScalingCurveExplorer`（rl-scaling）：Explorable，拖动 recipe 甲的 A、B 和 C_mid；画图的是 `ScalingCurves`（`a`、`b`、`cMid`），横轴 log 算力（100 到 100k GPU 小时）、纵轴通过率，主色线是甲，灰线是固定的 recipe 乙（A = 0.55、B = 2、C_mid = 1k），虚线是甲的渐近值，圆点是甲拿到一半提升的 C_mid，小圆圈是两条曲线的交点；下面的读数是 1k、10k、100k 时两条 recipe 的通过率和交点。数据和几何在 `src/lib/rl-scaling.ts`。读数的行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `rsc__` 一节。
  - `RewardHackingExplorer`（reward-hacking）：Explorable，切换 BoN 和 RL、拖动 proxy RM 的大小（5 档）；画图的是 `HackingCurves`（`method`、`size`），横轴 √KL（0 到 5）、纵轴相对初始 policy 的 RM 分数，虚线是 proxy 分数，主色线是 Gao 等的金标准分数形式（BoN 是 d(α − βd)，RL 是 d(α − β log d)，log 是自然对数，系数示意；两种方法共用一条横轴只为方便切换，RL 的曲线处处高于 BoN 是示意系数造成的，原文按 KL 算 RL 的优化和过度优化都比 BoN 慢），圆点是峰值，峰值右边用 `--warn-bg` 的底标出过度优化的区间；下面的读数是峰值、峰值处 proxy 比金标准高多少、金标准回到优化前的位置，BoN 还有到达峰值至少要的 n（向上取整）。数据和几何在 `src/lib/reward-hacking.ts`。读数的行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `rhk__` 一节。
  - `CotPanel`（chain-of-thought 的 Compare 面板，静态）：`<CotPanel kind="direct|cot" />`，每一列是一个位置、每列 4 个方块是 4 层，下面是输入 token，上面是这一列生成的 token；主色方块是答案之前最长的串行路径，CoT 面板的折线箭头把生成的 token 写回下一列的输入；下面的读数是串行深度和生成的 token 数。数据和几何在 `src/lib/cot-depth.ts`。读数的行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `cot__` 一节。
  - `VoteExplorer`（self-consistency）：Explorable，拖动正确答案的概率 p、最常见错误答案的概率 q 和采样数 N；画图的是 `VoteCurves`（`p`、`q`、`n`），横轴 N（1 到 40）、纵轴准确率，主色线是多数投票的准确率（其余 1 − p − q 的概率各给一个只出现一次的答案，平票随机挑），虚线是 pass@1 = p，点线是 pass@N；下面的读数是当前 N 的三个准确率和 N → ∞ 时投票的极限。都是精确计算，数据和几何在 `src/lib/vote-accuracy.ts`。读数的行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `vtx__` 一节。
  - `TtsPanel`（test-time-scaling 的 Compare 面板，静态）：`<TtsPanel kind="seq|par|search" />`，同样 12 步推理的三种花法，纵向是时间、一行一步：顺序是一列 12 步（第 7 步起回头修改），并行是 3 列各 4 步、最后一个「投票或挑一条」的框，搜索是 4 层、每层 3 个带验证器分数的候选，只保留最高的一个（其余虚线框）；最下面的虚线是出答案的时刻，读数是关键路径和验证器打分的次数。数据和几何在 `src/lib/tts-panels.ts`。读数的行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `tts__` 一节。
  - `SearchTree`（bon-beam-mcts 的 Compare 面板，静态）：`<SearchTree kind="bon|beam|mcts" />`，同一棵三层、每步两个候选的玩具解答树，节点里的数是前缀分（到这一步为止步级分的 min）：Best-of-N 采 4 条完整解答、叶子下面是它们的分；beam search 宽度 2，保留的节点是主色、剪掉的是虚线框、没展开的变淡；MCTS 画第 6 次迭代，节点里是访问次数和平均价值，边上是 UCT 分，新展开的节点是主色虚线框，箭头是回传。数据和 MCTS 的模拟在 `src/lib/search-tree.ts`。读数的行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `bbm__` 一节。
  - `R1Stepper`（r1-style-rl，`client:visible`）：Stepper，DeepSeek-R1 训练流程的 6 步：R1-Zero、冷启动 SFT、推理 RL、拒绝采样加 SFT、全场景 RL、蒸馏；画图的是 `R1Figure`（`step`），右列是底座和 R1 的四个阶段、左列是 R1-Zero 和蒸馏，实线箭头是接着训这个模型、虚线箭头只传数据（第 ④ 步沿右边的竖线从底座重新训），当前一步是主色、还没做的是虚线框；最下面一排是这一步用到的信号（答案对错、格式、语言一致性、模型打分），图下的读数是起点、数据、奖励和得到的模型。数据和几何在 `src/lib/r1-pipeline.ts`。
  - `PassKExplorer`（rl-reasoning-boundary）：Explorable，拖动锐化强度 λ 和 k（对数轴，1 到 1024），切换玩具 RL 的两种做法（只锐化已解的题 / 也提升零成功的题）；画图的是 `PassKCurves`（`lam`、`log2k`、`rescue`），12 道题的玩具集合（底座成功率 0.95 到 0.01，最后两道是 0），虚线是底座的 pass@k，主色线是 RL 之后，空心圆是 RL 第一次低于底座的交叉点；下面的读数是 pass@1、当前 k 的 pass@k、交叉点和 k → ∞ 的极限。都是精确计算（交叉点用二分），数据和几何在 `src/lib/pass-at-k.ts`。读数的行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `pkx__` 一节。
  - `FaithGrid`（cot-faithfulness，静态）：提示实验的 2×2 格子，只看不给提示时没选提示答案的 1000 条样本（示意的计数），列是答案改没改成提示的选项、行是 CoT 提没提到提示；四格是「忠实地受影响」（主色，承认率的分子）、「不忠实：跟随但不提」（警示色）、「提到但没跟随」「未受影响」，「没改成」一列下面注出改成别的选项的 60 条；下面的读数是承认率和按 2505.05410 扣掉随机改答案的 α、归一化后的承认率。数据在 `src/lib/faith-grid.ts`。读数的行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `fg__` 一节。
  - `MlpBackpropStepper`（`src/components/viz/MlpGraph.tsx` 的默认导出，mlp-backprop）：两层 MLP 的计算图，forward 4 步、backward 5 步，数据在 `src/lib/mlp-graph.ts`。
  - `SdpaScaleExplorer`（attention-basics）：Explorable，拖动 head 维度 d_k；画图的是 `SdpaHeatmaps`（`dk`），不缩放和除以 √d_k 的两张 causal 热力图，数据在 `src/lib/sdpa-demo.ts`。
  - `QkNormExplorer`（qk-norm）：Explorable，拖动 ‖q‖·‖k‖；画图的是 `QkNormBars`（`normProduct`），标准 attention 和 QK-norm 对 8 个 key 的权重柱，数据在 `src/lib/qk-norm-demo.ts`。
  - `GateHeatmap`（gated-attention 的 Compare 面板，静态）：`<GateHeatmap gated />` 或 `gated={false}`，一个 head 的 causal 热力图加每个位置的门值条，数据在 `src/lib/gate-demo.ts`。
  - `NormBlock`（norm-placement 的 Compare 面板，静态）：`<NormBlock kind="post|pre|sandwich|peri" />`，上面是一个子层的方框图（主路径、子层分支、LN 的位置），下面是残差流的 RMS 随深度变化的示意小图，数据和几何在 `src/lib/norm-placement.ts`。
  - `NormDytExplorer`（rmsnorm-dyt）：Explorable，拖动离群值和 DyT 的 α；画图的是 `NormDytBars`（`outlier`、`alpha`），同一个 8 维向量过 LayerNorm、RMSNorm、DyT 的四排柱子，数据和几何在 `src/lib/norm-dyt-demo.ts`。
  - `FfnBlock`（glu-ffn 的 Compare 面板，静态）：`<FfnBlock kind="relu|swiglu" />`，上面是 FFN 的方框图（矩阵方块的面积正比于参数量），下面是 ReLU、GELU、SiLU 的小图，数据和几何在 `src/lib/ffn-blocks.ts`。
  - `ResidualStream`（residual-stream 的图，静态，直接写在 MDX 里）：`<ResidualStream />`，上面是各子层读写残差流的方框图（norm、⊕ 和 logit lens），下面是 64 个子层展开后路径长度的分布，数据和几何在 `src/lib/residual-stream.ts`。
  - `DepthMix`（hyper-connections-attnres 的 Compare 面板，静态）：`<DepthMix kind="residual|mhc|attnres" />`，标准残差和 AttnRes 画 6 层的深度矩阵（第 l 层的输入从每个来源拿多少），mHC 画 4 条残差流之间的混合矩阵（一层的，以及连乘 6 次的），数据和几何在 `src/lib/depth-mix.ts`。
  - `TieBlock`（weight-tying 的 Compare 面板，静态）：`<TieBlock kind="untied|tied" />`，上面是 token id → W_E → 各层 → W_U → logits 的方框图（共享时输出矩阵画成虚线的 W_Eᵀ），下面是 Llama 3.2 1B 配置的参数构成条，几何在 `src/lib/tie-block.ts`。参数量由 `src/lib/param-count.ts` 的 `countParams` 从模型配置算出，和 Hugging Face 上 6 个公开模型的总数逐个对得上；params-flops 的可调图也用它。
  - `ParamsFlopsExplorer`（params-flops 的可调图，水合）：`<ParamsFlopsExplorer client:visible />`，6 个滑块（d、L、V、KV head、FFN、T），默认是 Llama 3 8B；上面是参数分在哪里，下面是每个 token 的训练 FLOPs 里矩阵乘和 QKᵀ、AV 各占多少。FLOPs 的口径和配置在 `src/lib/train-flops.ts`。行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `pfx__` 一节。
  - 主色方块（`tone="accent"` 的 `Block`）上的文字由 `viz.css` 的通用规则改成 `var(--on-accent)`，不用每个组件单独写。
- **联动高亮**：任何元素写上 `data-hl="<key>"`，全页同一个 key 的元素都会加上 `data-hl-on`，一起高亮：电脑上鼠标悬停，触屏上点一下（再点一次或点空白处取消）。图元的 `hl` 属性、`Compare` 列的 `hl` 都是在写这个属性。目前有高亮样式的是 SVG 图元（`.viz-svg` 内）、Compare 的维度表和 AnnotatedCode 的代码行（`.ac__ln`）；其他地方用 `data-hl` 要自己在 `viz.css` 里补 `[data-hl-on]` 样式。各页用到的 key：attention-variants 的 `q`（query head）、`kv`（缓存的 K/V）、`expand`（query head 读哪组 K/V 的连线）；rope 的 `freq`（每对维度的频率）、`rot`（旋转后的向量）；zero-fsdp 的 `param`、`grad`、`optim`（三种模型状态）和 `ag`、`rs`（all-gather、reduce-scatter）；ppo-dpo-grpo 的 `policy`、`reference`、`reward`、`value`（四个模型）；rlhf-rlaif 的 `label`（三个面板「谁来比较」那一行和表格的第一列）、`sl`（CAI 的第一行和「RL 的起点」一列）；reward-models 的 `out`（三个面板的出分一行和表格的「输出」一列）、`last`（Bradley-Terry 面板的中间一格和 `last_token_reward` 里取最后一个 token 的一行）、`bt`（它的训练框和 `bt_loss` 的 return 一行）、`rubric`（Rubric 面板的细则和 `rubric_reward` 的 return 一行）；prm-orm 的 `mc`（PRM 面板的「8 次续写」一列、表格的「标签从哪来」一列和 `mc_step_labels` 里算软标签的一行）、`agg`（「取 min」一行和 `prm_aggregate` 里取 min 的一行）；rlvr 的 `policy`、`reference`、`reward`、`value`（和 ppo-dpo-grpo 一样是四个模型；`reward` 还连着表格的「奖励来源」一列和 `verify` 的 return 一行）；ppo-clip-gae 的 `clip`（ε 截断的阴影和 `ppo_clip_loss` 里取 min 的一行）、`dual`（dual-clip 的下界、它的阴影和 `torch.where` 那一行，A < 0 时才画出来）、`lam`（GAE 的 16 根权重柱和 `gae` 里递推的一行）；kl-estimators 的 `k1`、`k2`、`k3`（可调图里的一条曲线和它上面的 4 个点、读数的一行，以及 `kl_estimators` 里对应的一行）；dpo-variants 的 `margin`（四个面板的 loss 曲线、表格的「margin 越大时」一列和 `ipo_loss`、`simpo_loss` 的 return 一行）、`ref`（面板下的「要 π_ref」标签、表格的「reference」一列和 `ipo_loss`、`kto_loss` 里用到 reference 的一行）、`len`（「序列求和 / 按长度平均」标签、表格的「长度归一化」一列和 `average_logprob` 的一行）；grpo-variants 的 `base`、`std`、`agg`、`ratio`、`clip`（四个面板的同名一行、表格里对应的一列和 `grpo_variants.py` 里对应的行：`base` 是 RLOO 的 baseline，`std` 是 Dr. GRPO 只减均值的一行，`agg` 是 DAPO 和 CISPO 的 return 一行，`ratio` 是 GSPO 的序列级比值，`clip` 是 DAPO、GSPO、CISPO 的三行 clip）；loss-aggregation 的 `seq`、`token`、`const`（可调图里的一行矩形、读数的一行和 `loss_aggregation.py` 里 `sample_mean`、`prompt_mean`、`constant_norm` 的 return 一行）；entropy-collapse 的 `high`、`low`（可调图里 A > 0 的上界线和 A < 0 的下界线、线上的点、读数的一行和 `clip_bounds` 里算上界、下界的两行）；train-inference-mismatch 的 `rho`、`lag`、`tis`、`mask`、`seq`（分步图里 ρ、r、TIS、mask 那一行和最右的 ∏ 一列，和 `train_inference_mismatch.py` 里算训推比值、PPO 比值、TIS 权重、mask 权重和序列比值的五行）；rl-scaling 的 `curve`、`asym`、`mid`（可调图里甲的曲线、渐近线和一半提升处的点，后两个还连着读数里的一行，以及 `rl_scaling.py` 里算曲线、在 A 的网格上搜索、算 C_mid 的三行）；reward-hacking 的 `gold`、`proxy`、`peak`、`kl`（可调图里的金标准曲线、proxy 线、峰值的标记，读数里对应的一行，以及 `reward_hacking.py` 里 `gold_bon`、`gold_rl` 的 return 两行、`peak_bon`、`peak_rl` 里算峰值位置的两行和 `bon_kl` 的 return 一行；`kl` 只在 BoN 时有读数，`proxy` 没有代码行）；chain-of-thought 的 `depth`（两个面板串行路径上的方块、CoT 的写回箭头、读数的第一行和表格的「串行深度」一列）、`tokens`（生成的 token、读数的第二行和表格的「生成的 FLOPs」一列）；self-consistency 的 `vote`、`cover`（可调图里的投票曲线和 pass@N 曲线、曲线上的点、读数的一行，以及 `self_consistency.py` 里 `vote_accuracy` 累加准确率的一行和 `pass_at_n` 的 return 一行）；test-time-scaling 的 `path`（三个面板出答案的虚线、读数的第一行和表格的「关键路径」一列）、`verify`（搜索时候选里的分、并行的「投票或挑一条」、读数的第二行和表格的「要不要验证器」一列）；bon-beam-mcts 的 `score`（Best-of-N 叶子下面的分、读数的一行、表格的「打分对象」一列和 `best_of_n` 的 return 一行）、`keep`（beam search 保留下来的节点、读数的一行、「剪枝时机」一列和 `beam_search` 里排序的一行）、`uct`（MCTS 面板的 UCT 分、读数的一行和 `uct_score` 的 return 一行）、`backup`（回传的箭头、读数的一行和 `mcts` 里回传的两行）；r1-style-rl 的 `acc`、`format`、`lang`（图下面一排的三个信号格，以及 `r1_style_rl.py` 里 `r1_zero_reward` 判答案的一行、`format_reward` 的 return 一行和 `language_consistency` 的 return 一行）；rl-reasoning-boundary 的 `rl`（可调图里 RL 之后的曲线和它上面的点、当前 k 的读数一行，以及 `rl_reasoning_boundary.py` 里 `sharpen` 挪 logit 的一行）、`cross`（交叉点的竖线和空心圆、交叉点的读数一行和 `crossing` 里二分的一行）；mlp-backprop 的计算图节点 `z1`、`h`、`z2`、`loss`、`dz2`、`dw2`、`dh`、`dz1`、`dw1`；attention-basics 的 `scale`（除以 √d_k 之后的权重）、`mask`（被 causal mask 遮住的格子）；qk-norm 的 `norm`（QK-norm 之后的权重）；gated-attention 的 `gate`（门值）、`sink`（首 token 那一列）；norm-placement 的 `ln`（LN 方块）、`skip`（主路径上的箭头）、`depth`（本结构的 ‖h‖ 曲线）；rmsnorm-dyt 的 `mean`（μ 线和 LayerNorm 那一排）、`rms`（RMS 线和 RMSNorm 那一排）、`tanh`（DyT 那一排）；glu-ffn 的 `gate`（W_gate 和 SiLU）、`up`（两种 FFN 的升维矩阵）、`down`（两种 FFN 的降维矩阵）；hyper-connections-attnres 的 `ds`（mHC 的两个混合矩阵和 Sinkhorn 的两行归一化）、`depth`（AttnRes 的深度矩阵和 softmax 那一行）；weight-tying 的 `emb`（两种写法里和词表一样大的矩阵、参数条里对应的段和表格的「嵌入相关的参数」一列）；params-flops 的 `embed`（可调图里输入嵌入和输出矩阵两行，对应 `count_params` 里 `embed = …` 和 `head = …` 两行）、`attn`、`ffn`（参数的另两类行和 `count_params` 里对应的两行）、`ctx`（QKᵀ 和 AV 那一行 FLOPs 和 `train_flops` 里的 `ctx` 一行）。高亮是全页的：同一页里不要用同一个 key 表示不同的东西。
- **AnnotatedCode（带标注的手撕代码）**：`import AnnotatedCode from '@/components/code/AnnotatedCode.astro';`，在 `## 手撕` 下写 `<AnnotatedCode src="<模块 id>/<文件名>.py" region="main" />`。构建时读取 `solutions/` 里的文件，用 Shiki 上色；右上角的「复制代码」复制的是去掉标注后的代码。标注写在 Python 注释里，显示时去掉：
  - `# @region:<名字>` … `# @endregion`：只显示这一段（不传 `region` 时显示整个文件）。region 不能嵌套。
  - `# @step:<n> 说明`：单独一行，从这里开始是第 n 步（从 1 起连续编号）。自测模式下第 1 步起的代码先隐藏，点「第 n 步：说明 · 点击显示」逐步揭示。
  - 行尾 `# @hl:<key>`（可以跟在普通注释后面，如 `# (B, H, T, D) @hl:expand`）：这一行参与联动高亮，左侧显示一条琥珀色竖线。
  - 单独一行的 `# ⚠️ 说明`（易错点）、`# 💡 说明`（面试追问）：挂到下一行代码的行尾，显示成可以点开的按钮；说明支持行内 Markdown。
  - 同一页里每个 `src` + `region` 组合最多用一次，组件的 id 由它们生成，重复会冲突。
  - 标注按行的样子识别，字符串和 docstring 里长得像标注的行也会被当成标注。以 `# @单词` 开头的注释是保留写法，不认识的会让构建失败。
  - 其他注释原样显示。标注写错（未知的 `@xxx`、步号不连续、region 没有闭合等）构建会失败。
- **颜色**：只用 `src/styles/tokens.css` 里的变量。主色底上的文字用 `var(--on-accent)`；警示色的文字用 `var(--warn-text)`，`--warn` 只用于填充和边框。`tests/unit/contrast.test.ts` 检查两套主题下文字和背景的对比度不低于 4.5:1，新增文字和背景的颜色组合时，把它加进 `PAIRS`。`PAIRS` 每项是 `[前景, 背景, 底色?]`：背景是半透明色时，第三项是它叠在上面的不透明底色（默认 `--surface`，叠在页面背景上的写 `--bg`）。

## 手撕代码

手撕代码放在 `solutions/<模块 id>/<文件名>.py`，旁边的 `test_<文件名>.py` 是它的 pytest 测试（NumPy + PyTorch CPU）。文件名只用小写字母、数字和下划线，并且全站唯一（测试按文件名导入）。解法和测试的文件名不能和标准库或已安装的包重名（如 `tokenize.py`、`math.py`、`random.py`、`typing.py`、`torch.py`、`numpy.py`），因为 pytest 会把每个目录放到 `sys.path` 最前面，重名会盖掉真正的模块。`pytest.ini` 的 `pythonpath` 把 `solutions/alignment-rl` 也放进 `sys.path`：reasoning 的解法从那里导入 `rlvr`、`prm_orm`，单独跑 `npm run test:py -- solutions/reasoning` 也找得到。详解页用 `AnnotatedCode` 组件显示代码，见「组件」一节。现有的：`transformer/attention_variants.py`（GQA，PyTorch）、`transformer/attention_basics.py`（SDPA + causal mask + 可选的 QK-norm，NumPy；qk-norm 页显示其中的 `qknorm` 一段）、`transformer/gated_attention.py`（head-wise 输出门，NumPy）、`transformer/rmsnorm_dyt.py`（LayerNorm、RMSNorm、DyT 的前向和反向，NumPy，测试里有中心差分的梯度检查）、`transformer/glu_ffn.py`（ReLU FFN、SwiGLU FFN 和 Llama 取隐藏维度的规则，NumPy）、`transformer/hyper_connections_attnres.py`（mHC 的 Sinkhorn 投影和一层 mHC、Full AttnRes 的一层输入，NumPy）、`transformer/params_flops.py`（从模型配置数参数、估算训练 FLOPs 和训练时间，纯 Python；测试用 PyTorch 的 `FlopCounterMode` 核对 FLOPs）、`position-encoding/rope.py`（PyTorch）、`distributed/zero_fsdp.py`（用 NumPy 模拟多卡的 ring reduce-scatter / all-gather）、`alignment-rl/ppo_dpo_grpo.py`（DPO loss 和 GRPO，PyTorch）、`alignment-rl/ppo_clip_gae.py`（带 mask 的 GAE、优势白化、PPO 的 clip loss 和 dual-clip、带 clip 的 value loss，PyTorch；测试从 `ppo_dpo_grpo` 导入 `grpo_loss` 做对照）、`alignment-rl/kl_estimators.py`（k1、k2、k3，小词表上的精确统计，KL 当 loss 和放进 reward 两种写法，PyTorch；测试在 5 个 token 的词表上精确求期望梯度，和两个方向的 KL 的梯度比较）、`alignment-rl/dpo_variants.py`（IPO、KTO 和它的参考点、SimPO 的 loss，PyTorch；从 `ppo_dpo_grpo` 导入 `sequence_logprob`）、`alignment-rl/grpo_variants.py`（RLOO 和 Dr. GRPO 的优势、DAPO 的 dynamic sampling、超长惩罚和 loss、GSPO 的序列级比值和 loss、CISPO 的 loss，PyTorch；测试从 `ppo_dpo_grpo` 导入 `grpo_advantages` 和 `grpo_loss` 做对照）、`alignment-rl/loss_aggregation.py`（按回答、按题、整个 batch 按 token 平均，除以常数，Balanced Aggregation，PyTorch；测试用自动求导读出每个 token 的权重，并和 `grpo_loss`、`dapo_loss` 对照）、`alignment-rl/entropy_collapse.py`（clip 给新概率的上下界、从 logits 算 token 熵、逐 token 的协方差项和 Clip-Cov 挑 token，PyTorch；测试用有限差分核对「熵的变化 ≈ −η 乘上协方差」）、`alignment-rl/train_inference_mismatch.py`（训推比值、token 级和序列级的 TIS 与 mask 权重、乘上权重的 PPO 式 loss，PyTorch；测试在离散分布上精确核对「截断以后权重的期望少了 leak」，并从 `grpo_variants` 导入 `dapo_loss` 对照）、`alignment-rl/rl_scaling.py`（ScaleRL 的 sigmoid 曲线、固定 A 时线性化拟合、在 A 的网格上选最好的一组、作对照的幂律拟合，NumPy；测试用带噪声的点检查外推）、`alignment-rl/reward_hacking.py`（best-of-n 的 KL 的闭式解、蒙特卡洛估计和离散分布上的精确值，Gao 等的两种金标准分数形式和峰值，NumPy；测试核对闭式解只是上界）、`alignment-rl/reward_models.py`（reward model 的打分头、Bradley-Terry loss、排序拆成比较对、rubric 奖励，PyTorch）、`alignment-rl/prm_orm.py`（PRM 的蒙特卡洛步级标签、三种聚合、找第一个出错的步骤，纯 Python）、`alignment-rl/rlvr.py`（数学题的规则验证器：取最后一个答案框、规范化、等价判断和打分，纯 Python）、`reasoning/self_consistency.py`（等价答案的归并、多数投票、加权投票、F2R 的停止规则和精确的投票准确率，纯 Python；从 `rlvr` 导入 `is_equiv`，测试用蒙特卡洛核对精确公式）、`reasoning/test_time_scaling.py`（有完美验证器时按难度分配采样预算的贪心，纯 Python；测试用穷举核对）、`reasoning/bon_beam_mcts.py`（Best-of-N、PRM 引导的 beam search、UCT 和 MCTS 的选择、估值与回传，纯 Python；从 `prm_orm` 导入 `prm_aggregate`）、`reasoning/r1_style_rl.py`（R1 式的格式奖励、语言一致性比例，以及 R1-Zero 和 R1 推理 RL 的两种奖励组合，纯 Python；从 `rlvr` 导入 `verify`）、`reasoning/rl_reasoning_boundary.py`（pass@k 的无偏估计（连乘形式）和先估再代入的对照、题目集合上的精确 pass@k 曲线、玩具的锐化和交叉点，纯 Python；测试对二项分布精确求期望，核对无偏）、`coding/mlp_backprop.py`（NumPy，测试里有中心差分的梯度检查）。

`npm run test:py` 运行全部测试：有 `.venv/` 就用里面的 Python，否则用 PATH 里的 `python3`（需要已经装好 `solutions/requirements.txt` 里的包）。建本地虚拟环境（需要 Python ≥ 3.12）：

```bash
python3 -m venv .venv
.venv/bin/pip install -r solutions/requirements.txt
npm run test:py
```

在 Linux 上，先执行 `.venv/bin/pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu` 装 CPU 版 torch（和 CI 一样），再装 requirements.txt，可以省下几 GB 的 CUDA 依赖。

## 部署

1. 在 GitHub 新建一个**公开**仓库（免费版 Pages 需要公开仓库）。网站会对整个互联网公开。
2. 先设置 Pages：仓库 **Settings → Pages → Build and deployment → Source** 选 **GitHub Actions**（必须在第一次 push 之前，否则首次 `deploy-pages` 会失败）。
3. `git remote add origin <仓库地址> && git push -u origin main`。如果首次运行仍在部署步骤失败，到 **Actions** 页面点 **Re-run all jobs** 即可。
4. 之后每次 push 到 `main`，`.github/workflows/deploy.yml` 会跑类型检查、单元测试、构建、E2E（build job），手撕代码的 pytest 在单独的 job 里并行运行；两个 job 都通过才发布，并以匿名身份访问一次确认站点可达。
5. 网址：`https://<用户名>.github.io/<仓库名>/`。如果仓库名就是 `<用户名>.github.io`，把工作流里的 `SITE_BASE` 改成 `/`。
