# Plan 4a：transformer 模块的 attention 一组（attention-basics、qk-norm、gated-attention）Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 第二阶段第 1 批（transformer 模块，11 个知识点）的第一份计划：先做批次级的准备（E2E 的总数改成从内容文件算、共用的 attention 热力图图元），再写 attention 一组的 3 个新知识点，并给已有的 attention-variants 加 1 道题。4b（norm-placement、rmsnorm-dyt、glu-ffn）和 4c（residual-stream、hyper-connections-attnres、weight-tying、params-flops）沿用这里定下的约定，约定汇总在 `.superpowers/sdd/batch1-conventions.md`。

| 知识点 | order | 图 | 手撕 | 题数 |
|---|---|---|---|---|
| `attention-basics`（SDPA 与 causal mask） | 1 | `<SdpaScaleExplorer>`：拖动 $d_k$，不缩放和除以 $\sqrt{d_k}$ 的两张 causal 热力图，看 softmax 怎么饱和 | NumPy 的 SDPA：稳定 softmax、右下角对齐的 causal mask、缩放、加权求和 | 6 |
| `qk-norm`（QK-norm 与 attention logit 增长） | 2 | `<QkNormExplorer>`：拖动 $\|q\|\,\|k\|$，标准 attention 的熵塌缩、QK-norm 不动 | 给上面的 SDPA 加一个 `qk_norm` 开关和 `rms_norm` | 5 |
| `attention-variants`（已有） | 3 | 不变 | 不变 | 5 → 6（QK-Normed MLA） |
| `gated-attention`（Gated attention 与 attention sink） | 4 | `<Compare>` 两个面板：标准 attention 和加输出门的热力图，首 token 那一列加框 | NumPy 的 head-wise 输出门 | 6 |

**Architecture:**
- 批次准备（Task 1）：`tests/e2e/content.ts` 在测试时用 `yaml` 读 `src/content`，算出题目总数、各题型题数、首页卡片上的数字、每页的论文数和相关链接；`samples.spec.ts` 和其他写死数字的 spec 改成用它。新增共用的 `src/lib/attention.ts`（softmax、熵、causal softmax）和图元 `Heatmap`（每格一个 0–1 的数，`null` 是被 mask 的格子）。
- 每张图一个 React 组件，数据和几何放在 `src/lib/` 的纯函数模块里，用 Vitest 测；组件用 `renderToStaticMarkup` 测。要交互的图包成默认导出的 Explorable 外壳，MDX 里写 `client:visible`；Compare 面板里的图是静态的。
- 手撕代码放在 `solutions/transformer/`，旁边是 pytest；页面用 `<AnnotatedCode>` 显示，`@hl` 和图联动。qk-norm 页显示 `attention_basics.py` 里的 `qknorm` 一段，不另写文件。
- 每个新知识点一个 E2E 文件；站点级的总数由 Task 1 的 `samples.spec.ts` 自动覆盖，后面的任务不用改它。

**Tech Stack:**
- Astro 7.5（static）+ MDX、React 19（`@astrojs/react`）
- Vitest 4（`react-dom/server` 的 `renderToStaticMarkup`）、Playwright
- Python 3.12+ / pytest 9、NumPy 2、PyTorch CPU（CI：Python 3.13 + torch 2.15.0）
- `yaml` 2.x：已经在 `node_modules` 里（Astro 的依赖），不新增依赖

**相关文档：**
- Spec：`docs/superpowers/specs/2026-12-14-llm-interview-review-site-design.md`（§5.2 头部字段、§5.3 手撕代码、§7.3 对比规则、§7.4 联动、§9 准确性、§10 质量检查）。
- 前沿检索：`.superpowers/sdd/phase2-batch1-frontier.md`（A1–A4、B2、B6–B8、B11、B13）。
- Plan 3 的约束摘要：`.superpowers/sdd/p3-constraints.md`；Plan 3 本身：`docs/superpowers/plans/2026-12-15-plan-3-sample-topics.md`。
- 内容范例：`src/content/topics/transformer/attention-variants.mdx`、`src/content/topics/coding/mlp-backprop.mdx`。

**前置条件和分支：** Plan 3 已经合并到 `main`（v0.1）。开始前确认：

```bash
git switch main
test -f solutions/coding/mlp_backprop.py && test -f tests/e2e/samples.spec.ts && test -f tests/e2e/viz-helpers.ts && echo "plan 3 is on main"
git switch -c plan-4a-attention
```

Expected：打印 `plan 3 is on main`，然后切到新分支 `plan-4a-attention`。没有打印就停下。

## Design decisions

1. **E2E 的总数从内容文件算（Task 1）。** 第 1 批要新增 10 个知识点（加上已有的 attention-variants 共 11 个），`samples.spec.ts` 里写死的 31 道题、5 个模块卡片每个任务都会失效。`tests/e2e/content.ts` 用 `yaml`（Astro 的依赖，已在 `node_modules`）解析每个 MDX 的头部，按 `src/lib/site-model.ts` 的规则算出数字。**故意不 import `site-model.ts`**：页面算错时，测试要能发现。`samples.spec.ts` 只对第一阶段的 5 个样例保留结构要求（六节编号、一份带标注的代码、原有的相关链接）。`quiz-bank`、`home`、`module`、`topic`、`clamp` 里写死的数字同样改成从 `content.ts` 取；`search.spec.ts` 不再要求 GQA 的第一个结果是 attention-variants（新页面也会提到 GQA），只要求它在结果里。
2. **共用图元 `Heatmap` 和 `src/lib/attention.ts`（Task 1）。** attention-basics 和 gated-attention 都画 causal attention 矩阵；4b、4c 画残差混合矩阵时也能用。格子里不写字，值用 `fill-opacity` 表示，需要读数时在图外另写。只追加新的类名（`viz-heat__*`），不改任何已有的 CSS 规则，所以已有的图不受影响。
3. **对比度不用改 `PAIRS`。** 新图里的文字只用 `--text`、`--text-2`、`--accent`、`--warn-text`，背景都是 `--surface`，这些组合已经在 `tests/unit/contrast.test.ts` 里。sink 列的框用 `--warn-text` 描边（`--warn` 在白底上只有约 2.2:1）。
4. **知识点的 order：** attention-basics 1、qk-norm 2、attention-variants 3（不变）、gated-attention 4；4b、4c 依次是 5–11（见约定文件）。题库和模块页按 order 排，读起来是「基础 → 稳定性 → KV cache → sink」。
5. **任务顺序：** attention-basics（Task 2–3）→ qk-norm（Task 4–5）→ gated-attention（Task 6–7）→ attention-variants（Task 8）。缩写 `QK` 的 `topic` 是 qk-norm，所以 Task 5 才登记它；在那之前的页面（attention-basics）正文里不出现 `QK`。gated-attention 排在 qk-norm 后面，`related` 才能直接指向 qk-norm。
6. **`related` 只能指向已经存在的页面，每个任务把自己的反向链接补上：** Task 5 给 attention-basics 加 qk-norm；Task 7 给 attention-basics、qk-norm 加 gated-attention；Task 8 给 attention-variants 加 attention-basics、qk-norm。最终的链接见约定文件。
7. **qk-norm 不另写解法文件。** QK-norm 只是 SDPA 的一个开关：Task 5 给 `attention_basics.py` 加 `qk_norm=False` 参数和一个 `qknorm` region（`rms_norm`），qk-norm 页用 `<AnnotatedCode src="transformer/attention_basics.py" region="qknorm" />`。qk-norm 因此有 `## 手撕` 一节、算作「含手撕」，但没有手撕题；coding 模块的卡片在 4a 之后是「8 个知识点 · 12 题」。
8. **attention-variants 的新题是「概念」题，不是「对比」题：** `figure.spec.ts` 要求这个页面只有 1 个「↑ 回看图示对比」链接。新题引入缩写 `QK`、`RMS`，`glossary.spec.ts` 的 `TERMS` 末尾相应加上这两个（Task 8）。
9. **缩写：** 新登记 `SDPA`（topic `attention-basics`，Task 3）、`QK`（topic `qk-norm`，Task 5）、`RMS`（Task 5，暂不填 topic，4b 的 rmsnorm-dyt 写好后再补 `topic: 'rmsnorm-dyt'`）。`QK-MAP` 写在反引号里（`MAP` 会被当成缩写，又容易和最大后验混淆）。4a 的正文刻意不写 `FFN`、`LN`、`GLU`、`FP8`、`FP64`、`IO`、`QKV`、`BOS`、`PMLR`、`ICML`、`TF32`、`API`：这些还没登记。
10. **gated-attention 的图是示意，不是测量。** 6 个 token、手写的内容 logit；无门时给首 token 的 logit 加 2（学到的 sink 偏置），有门时不加、另有每个位置的门值。第 2–6 行给首 token 的平均权重是 57% 和 17%（第 1 行只能看自己，不计入）。图注和表头都写明「示意」，真实数字（46.7% → 4.8%）另外引用。
11. **数字的来源和口径：**
    - 46.7% → 4.8% 出自 Gated Attention 原论文（2505.06708），本计划是从 2609.08574 的摘要里读到的转述，没有回原论文核对，页面上写明「2609.08574 的摘要转述」。
    - 2609.08574 是 4 个小模型上的反例，2608.12149 说门压低 massive activation 但压不掉结构，两者都写进 gated-attention 的追问，说明证据不一边倒。
    - Kimi K3 的「KDA : Gated MLA = 3 : 1」和「SiTU-GLU」没有核实，**不写**；4a 完全不提 K3。
    - 没有 arXiv 版的 PMLR 论文（Towards Understanding Massive Activations in Attention Sink Mechanism）用 `url` 列在 gated-attention 的论文里，正文写「2026 年的一篇会议论文」加标题，不写会议名（会议没有核实）。
12. **E2E 端口：** 一律 4399（README 和 `playwright.config.ts` 的默认值），绝不碰 4321。

**联动 key（同一页里一个 key 只表示一种东西）：**

| 页面 | key | 图里 | 代码里 |
|---|---|---|---|
| attention-basics | `scale` | 右图（除以 $\sqrt{d_k}$）的 21 个权重格 | `scores = q @ … / np.sqrt(d)` |
| attention-basics | `mask` | 两张图里 30 个被 mask 的虚线格 | `np.tril(…, k=S - T)`、`np.where(mask, scores, -np.inf)` |
| qk-norm | `norm` | 下排 QK-norm 的 8 根柱子 | `x = x / np.sqrt(np.mean(x * x, …) + eps)` |
| gated-attention | `gate` | 有门面板右侧的 6 根门值条；维度表的「门」列 | `g = sigmoid(x @ Wg)`、`o = o * g…` |
| gated-attention | `sink` | 两个面板里首 token 那一列的框；维度表的「首 token 平均权重」列 | — |

**核对过的数字：**
- 图里的数（全部由单元测试锁定）：
  - SDPA 玩具：21 个 logit 的方差 0.996。$d_k = 64$ 时不缩放的平均最大权重 0.964、平均熵 0.114 nat，缩放后 0.661、0.833 nat；$d_k = 128$ 时 0.982，$d_k = 1024$ 时 1.000。第 6 行第 3 格：不缩放 0.804，缩放 0.314。
  - QK-norm 玩具（$d = 64$，8 个余弦）：QK-norm 的熵 1.406 nat、最大权重 0.533、最大 logit 2.40（上限 $\sqrt d = 8$）；标准 attention 在 $\|q\|\|k\| = 8 / 128 / 1024$ 时熵 2.066 / 0.629 / 0.000，128 时最大权重 0.825、最大 logit 4.80，1024 时最大 logit 38.40。
  - gate 玩具：首 token 平均权重 0.5688（57%）和 0.1678（17%）。
- 手算（答案里用到）：
  - $T = 4096$、$d_k = 128$、一个 key 高出 3 个标准差：缩放后 $p = e^3/(e^3 + 4095) = 0.488\%$，$p(1-p) = 4.86\times10^{-3}$；不缩放 logit $= 3\sqrt{128} = 33.94$，$1 - p = 4095/e^{33.94} = 7.4\times10^{-12}$；两者的梯度差约 6.5 亿倍。
  - $\exp$ 溢出：$\ln(\text{FP32 max}) = 88.72$（BF16 相同），$\ln 65504 = 11.09$（FP16），$\ln(\text{FP64 max}) = 709.78$。
  - 一层 attention：投影 $8Td^2$、矩阵乘 $4T^2d$；$T > 2d = 8192$ 时后者更大，$T = 32768$、$d = 4096$ 时是 4 倍。每个 head 的权重矩阵 $2^{30}$ 个数，BF16 是 2 GiB，32 个 head 是 64 GiB。
  - QK-norm 上界：$d = 128$ 时 $\sqrt{128} = 11.31$；其余 4095 个 key 余弦为 0 时最大权重 0.952，余弦为 −1 时 $1 - 6.1\times10^{-7}$。
  - head-wise 门：$D = 4096$、$H = 32$ 时 $D\times H = 131072$，attention 的 $4D^2 = 6.7\times10^7$，占 0.2%；elementwise 门 $D^2$ 占 25%。
  - QK-Normed MLA：以 DeepSeek-V2 每 token 每层 $512 + 64 = 576$ 个数的缓存为参照，每个 KV group 多 1 个标量约 0.17%。
- 论文（标题都核对过 arXiv 摘要页）：
  - 2505.06708：30 种变体、15B MoE 和 1.7B 稠密、3.5T token；SDPA 之后的 head-specific sigmoid 门一致更好，训练更稳、能用更大学习率；两个原因（低秩映射上的非线性、query 相关的稀疏门）；减弱 sink、长上下文外推更好。
  - 2609.08574（2026-09）：SinkProbe；4 个小模型；sink 来自训练目标；gating 在他们的规模上没复现；sink 质量、激活、位置偏差各自独立变化。摘要里转述 46.7% → 4.8%。
  - 2611.20403（2026-11）：sink 是 token 空间协方差里与高权重列对齐的低秩模式；门在前向削弱 sink 的谱能量、在反向减小经过 sink 列的 value 梯度；离群值质量下降、有效秩上升。
  - 2608.12149（2026-08）：12 个混合线性 attention 的公开 checkpoint（1.2B–397B）；full attention 的输出门显著压低 massive activation 但结构还在；每个 full attention 输入删掉最大的 4 个坐标，下游相对下降 21.9%–63.6%。
  - 2606.16310（2026-06）：RMSNorm 拆成静态权重（吸收进 query 侧投影）和每 token、每 KV group 一个 inverse-RMS 标量；精确算术下等价；400M、最多 100B token 时训练 loss 和下游都好于 QK clipping；H800 上到 256k 上下文延迟增加不到 2%。
  - 2608.02091（2026-08，v2 标题 One QK Channel, Many Sources）：BF16 下 GPT-2 级模型的崩溃，故障源在 streaming softmax 的累加器；放在 attention 之外的误差走同一条 QK 谱失控的通道；只修 QK 就能稳住；QK-Guard 首次越过阈值时打开无参数 QK-norm，12 组最终 loss 与一直开 QK-norm 相差不超过 0.03 nat。
  - 2611.10560（2026-11）：QK-norm 抹掉 $\|q\|$（锐度）和 $\|k\|$（吸引力）；`QK-MAP` 用多个可学习频率把幅度编码成有界相位；190M–7B 上训练和验证 loss 都低于标准 attention 和 QK-norm，首 token attention 更少。
  - 2302.05442（ViT-22B，8B 以上 logit 失控、加 QK-norm）、2309.14322（小模型大学习率复现 logit 增长，大模型的缓解办法同样有效）、2303.06296（熵的下界随 logit 谱范数指数下降，σReparam）、2010.04245、2507.20534（K2：MuonClip、15.5T token 零 loss spike）、2309.17453（保留 4 个初始 token，到 400 万 token）、2410.10781（sink 像 key 偏置；不归一化的 sigmoid attention 到 1B 无 sink）、2402.17762（约 10 万倍的激活，起偏置作用）、2504.20966（340M、1.8B，sink 比例 0）、2309.16588（register token）、1905.10650（测试时可删很多 head，有的层只留 1 个）、2002.07028（low-rank bottleneck）、1805.02867、2112.05682、2205.14135、2203.03466。
- 凭记忆、但有把握的事实（页面里没有另标来源）：Gemma 2 的 soft-capping 是 attention 50、最终 logit 30，Gemma 3 改用 QK-norm；Qwen3、Gemma 3 按 head 做 QK-norm、OLMo 2 对整个 q 投影做，都在 RoPE 之前；K2 的 QK-Clip 阈值 $\tau = 100$、每个 head 的 $W_Q$、$W_K$ 各乘 $\sqrt{\tau/S_{\max}}$、共享的 RoPE key 不动；gpt-oss 每个 head 一个可学习的 sink logit；Qwen3-Next 的 full attention 层用了输出门；T5 把 $1/\sqrt{d_k}$ 并进 $W_Q$ 的初始化；μP 用 $1/d$；PyTorch `is_causal=True` 左上角对齐、flash-attn 2.1 起右下角对齐、`F.scaled_dot_product_attention` 和 `nn.MultiheadAttention` 的 bool mask 语义相反（Task 3 的 pytest 直接验证了左上角对齐）；FP16 张量 `masked_fill(-1e9)` 报溢出错误（本地 torch 2.12 验证过）。
## Global Constraints

- **端口：** 绝不使用、也不探测 4321 端口（本机另有一个无关的服务）。
  - E2E 只用这一种方式运行：`env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`。只跑某个文件时在后面加路径，例如 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/qk-norm.spec.ts`。
  - E2E 测的是 `dist/`，改了代码要先 `npm run build`。
  - 跑完用 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 确认没有输出，也就是没有残留进程。
  - 不加 `--host`，不绑定 `0.0.0.0`：所有本地服务只监听本机。
- **每个任务的检查顺序：** `npm run typecheck` → `npx vitest run` → `npm run test:py`（有新解法时）→ `npm run build` → E2E。每一步的预期输出写在任务里。
- **依赖：** 不新增任何 npm 或 Python 依赖。`yaml` 已经在 `node_modules` 里（Astro 的依赖），直接 import，不要写进 `package.json`。万一要改 npm 依赖，用 `npx -y npm@11.21.3 install …`（CI 的 Node 24 自带 npm 11.21.3）。
- **Python：** 用 `npm run test:py`（有 `.venv/` 就用里面的 Python）。不要往全局 Python 里 `pip install`。
  - 做「确认测试抓得住错误」那几步时，如果结果和预期对不上，先执行 `find solutions -name __pycache__ -prune -exec rm -rf {} +` 再跑：同一秒内改了文件、文件大小又没变时，Python 会用旧的 `.pyc`。
- **import 路径：** `src/lib/**` 和 `src/components/viz/**` 用相对路径（`../../lib/attention`），因为 Vitest 没有 `@/` 别名；MDX 和 `.astro` 用 `@/`。`tests/e2e/content.ts` 也用相对路径（`../../src/lib/types`）。
- **内容规则：**
  - 界面和正文用中文，技术术语保留英文。只用公开资料，网站对整个互联网公开。使用包容性用语。
  - 头部：`reviewed: false`、`updated: 2026-12-15`；`related` 只能指向已经存在的知识点。
  - 章节固定为 `## 直觉`、`## 图示`、`## 推导`、`## 手撕`，「面试追问」和「论文」由页面自动生成。
  - 题目 `id` 用 kebab-case、全站唯一，前缀见约定文件（`attn-basics-`、`qk-norm-`、`gated-attn-`、`attn-variants-`）；`type` ∈ 概念 / 对比 / 计算 / 开放 / 手撕。答案是 Markdown + KaTeX，**不支持表格**。
  - 2026 年 6 月以后的论文，事实只能来自 `.superpowers/sdd/phase2-batch1-frontier.md` 或 arXiv 摘要；本计划里的内容已经按这个要求写好，照抄即可，不要自行增补数字。
  - 全大写缩写（至少两个大写字母）必须已经登记在 `src/data/glossary.ts`，否则构建失败；代码、公式、论文标题里的不算。本计划用到的新缩写只有 `SDPA`、`QK`、`RMS`。
  - MDX 里组件属性不能出现 `>`（例如 `=>`、`->`）；Compare 的单元格不要以 `+ ` 开头；KaTeX 里 `\max` 做下标要加花括号（`S_{\max}`）。
  - 任何题目和答案都不能包含 `repeat_interleave`。
- **图：**
  - 颜色只用 `src/styles/tokens.css` 的变量。文字只用 `--text`、`--text-2`、`--accent`、`--warn-text`（都已在 `PAIRS` 里）；`--warn` 只用于填充和边框。
  - 组件单元测试用 `renderToStaticMarkup`，E2E 只用 `toHaveText` / `toContainText` / 属性断言，不比较 HTML。
  - 每张图都要在 1280×800 和 390×844 下、亮色和暗色主题下各看一遍（每个内容任务都有「人工看一遍」）。
- **修改已有文件：** 每处修改都写成「原文 / 改成」两个代码块。原文在文件里恰好出现一次，可能只是一行里的一段（例如 README 的长段落）；代码块末尾的换行只是排版，不算在原文里。用编辑工具做精确替换，不要凭印象重写整段。
- **分支与提交：** 在 `plan-4a-attention` 分支上工作，每个任务一个提交，提交信息逐字使用任务里给的。git 的用户名和 noreply 邮箱已经配好，不要改 git config。不要 push、不要合并，由控制方合并和部署。

---

## File Structure

| 文件 | 职责 | 任务 |
|---|---|---|
| `tests/e2e/content.ts`（新） | E2E 的「内容真值」：读 `src/content`，算出总数、首页卡片文字、每页的论文数和相关链接 | 1 |
| `tests/e2e/samples.spec.ts`（整文件替换） | 站点级总数（全部从 `content.ts` 取）+ 第一阶段 5 个样例的结构 | 1 |
| `tests/e2e/quiz-bank.spec.ts`、`home.spec.ts`、`module.spec.ts`、`topic.spec.ts`、`clamp.spec.ts`、`search.spec.ts`（改） | 写死的数字改成从 `content.ts` 取；搜索不再要求排第一 | 1 |
| `src/lib/attention.ts`（新） | `softmax`、`entropy`、`causalSoftmax`、`visible`、`rowStats`、`columnMean` | 1 |
| `src/components/viz/primitives/Heatmap.tsx`（新） | 热力图图元 | 1 |
| `src/lib/sdpa-demo.ts`、`src/components/viz/SdpaScaleExplorer.tsx`（新） | attention-basics 的图 | 2 |
| `src/lib/qk-norm-demo.ts`、`src/components/viz/QkNormExplorer.tsx`（新） | qk-norm 的图 | 4 |
| `src/lib/gate-demo.ts`、`src/components/viz/GateHeatmap.tsx`（新） | gated-attention 的 Compare 面板 | 6 |
| `src/styles/viz.css`（末尾追加） | `viz-heat__*`、`sdpax__*`、`qkx__*`、`gh__*` 四节 | 1、2、4、6 |
| `solutions/transformer/attention_basics.py` + `test_attention_basics.py`（新，Task 5 扩充） | SDPA、causal mask、稳定 softmax；`qk_norm` 开关和 `rms_norm` | 3、5 |
| `solutions/transformer/gated_attention.py` + `test_gated_attention.py`（新） | head-wise / elementwise 输出门 | 7 |
| `src/content/topics/transformer/attention-basics.mdx`（新，Task 5、7 改 `related` 和一句话） | 知识点内容 | 3、5、7 |
| `src/content/topics/transformer/qk-norm.mdx`（新，Task 7 改 `related`） | 知识点内容 | 5、7 |
| `src/content/topics/transformer/gated-attention.mdx`（新） | 知识点内容 | 7 |
| `src/content/topics/transformer/attention-variants.mdx`（改） | 新题 `attn-variants-mla-qk-norm`、2 篇论文、`related` | 8 |
| `src/data/glossary.ts`（改） | `SDPA`；`QK`、`RMS` | 3、5 |
| `tests/unit/attention.test.ts`、`heatmap.test.tsx`、`sdpa-demo.test.ts`、`sdpa-figure.test.tsx`、`qk-norm-demo.test.ts`、`qk-norm-figure.test.tsx`、`gate-demo.test.ts`、`gate-heatmap.test.tsx`（新） | 纯函数和组件的单元测试 | 1、2、4、6 |
| `tests/e2e/attention-basics.spec.ts`、`qk-norm.spec.ts`、`gated-attention.spec.ts`（新） | 每个新知识点的 E2E | 3、5、7 |
| `tests/e2e/glossary.spec.ts`（改） | attention-variants 的缩写顺序加上 `QK`、`RMS` | 8 |
| `README.md`（改） | E2E 总数的说明、新图元和新图、联动 key、现有的解法 | 1、2、3、4、5、6、7 |
| `.superpowers/sdd/batch1-conventions.md`（已由计划作者写好，不在任务里改） | 第 1 批 11 个知识点的约定 | — |

**测试数量（用来核对每个任务的输出）：**

| 任务结束后 | Vitest | pytest | `npm run build` 的页面数 | E2E（passed / skipped） |
|---|---|---|---|---|
| 开始前（Plan 3 合并后的 main） | 234 | 54 | 14 | 187 / 11 |
| Task 1 | 246 | 54 | 14 | 187 / 11 |
| Task 2 | 256 | 54 | 14 | 187 / 11 |
| Task 3 | 256 | 60 | 15 | 193 / 11 |
| Task 4 | 265 | 60 | 15 | 193 / 11 |
| Task 5 | 265 | 63 | 16 | 199 / 11 |
| Task 6 | 271 | 63 | 16 | 199 / 11 |
| Task 7 | 271 | 68 | 17 | 205 / 11 |
| Task 8 | 271 | 68 | 17 | 205 / 11 |

这张表是在 `main`（c3d5071）的副本上按任务顺序执行本计划时跑出来的；某个任务没有改到的部分（例如 Task 2、4、6 不加页面），数字和上一行相同。开始前的数字如果不一样，后面每一行按同样的差值调整；每个任务新增的数量不变。

---
### Task 1: 批次准备：E2E 总数从内容文件算 + 共用的 attention 函数和 `Heatmap` 图元

**推荐模型：** mid（代码完整，但要理解每个 spec 为什么改、确认派生的数字和原来写死的一致）

**Files:**
- Create: `src/lib/attention.ts`、`tests/unit/attention.test.ts`
- Create: `src/components/viz/primitives/Heatmap.tsx`、`tests/unit/heatmap.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加一节）
- Create: `tests/e2e/content.ts`
- Modify: `tests/e2e/samples.spec.ts`（整文件替换）
- Modify: `tests/e2e/quiz-bank.spec.ts`、`home.spec.ts`、`module.spec.ts`、`topic.spec.ts`、`clamp.spec.ts`、`search.spec.ts`
- Modify: `README.md`

**Interfaces:**
- Consumes：`src/lib/types.ts` 的 `CODING_MODULE`、`QUESTION_TYPES`、`QuestionType`；`./primitives/tone` 的 `toneClass`、`Tone`；`yaml` 的 `parse`。
- Produces：
  - `src/lib/attention.ts`：`type AttnRow = (number | null)[]`；`softmax(logits: number[]): number[]`（先减最大值；整行 `-Infinity` 时抛错 `every logit is -Infinity`）；`entropy(p: number[]): number`（nat）；`causalSoftmax(logits: number[][], scale = 1): AttnRow[]`（第 i 行只用前 i + 1 个数，`j > i` 为 `null`）；`visible(row): number[]`；`rowStats(rows, from = 0): { meanMax: number; meanEntropy: number }`；`columnMean(rows, j, from = 0): number`。
  - `Heatmap`（具名导出，`src/components/viz/primitives/Heatmap.tsx`），props：`values: (number | null)[][]`、`x`、`y`、`cell`、`gap = 1`、`tone = 'accent'`、`hl?`、`maskHl?`、`focusCol?`、`focusHl?`、`rowLabels?`、`colLabels?`。输出 `g.viz-heat.viz-tone-<tone>`，里面是 `rect.viz-heat__cell[data-i][data-j][data-w][fill-opacity][data-hl=hl]`（`data-w` 保留 3 位小数）、`rect.viz-heat__cell.viz-heat__cell--masked[data-i][data-j][data-hl=maskHl]`、可选的 `rect.viz-heat__focus[data-hl=focusHl]`、`text.viz-heat__label`。值不在 [0, 1] 或 `focusCol` 越界时抛错。
  - `tests/e2e/content.ts`：`TopicInfo`（`id`、`module`、`title`、`questions: { id, type }[]`、`arxivPapers`、`related`、`reviewed`、`coding`）、`TOPICS`、`MODULE_IDS`、`topic(id)`、`moduleStats(id)`、`tileText(id)`、`CLICKABLE_MODULES`、`ALL_QUESTIONS`、`TYPE_COUNTS`、`moduleQuestionCount(id)`。后面的任务写 E2E 时可以直接用。

- [ ] **Step 1: 写 attention 纯函数的失败测试**

`tests/unit/attention.test.ts`：

```ts
import { describe, expect, it } from 'vitest';
import { causalSoftmax, columnMean, entropy, rowStats, softmax, visible } from '../../src/lib/attention';

describe('softmax', () => {
  it('sums to 1 and ignores a constant shift', () => {
    const p = softmax([1, 2, 3]);
    expect(p.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
    softmax([101, 102, 103]).forEach((x, i) => expect(x).toBeCloseTo(p[i], 12));
  });
  it('stays finite for huge logits because it subtracts the max first', () => {
    const p = softmax([1000, 1001, 1002]);
    expect(p.every(Number.isFinite)).toBe(true);
    p.forEach((x, i) => expect(x).toBeCloseTo(softmax([0, 1, 2])[i], 12));
  });
  it('gives masked (-Infinity) positions exactly 0 and rejects a fully masked row', () => {
    expect(softmax([0, -Infinity, 0])).toEqual([0.5, 0, 0.5]);
    expect(() => softmax([-Infinity, -Infinity])).toThrow('every logit is -Infinity');
  });
});

describe('entropy', () => {
  it('is ln n for a uniform distribution and 0 for a one-hot one', () => {
    expect(entropy([0.25, 0.25, 0.25, 0.25])).toBeCloseTo(Math.log(4), 12);
    expect(entropy([0, 1, 0])).toBe(0);
  });
});

describe('causalSoftmax', () => {
  const logits = [
    [0.4],
    [1.1, -0.6],
    [-0.9, 1.4, 0.3],
  ];
  it('masks the future (null above the diagonal) and normalizes each row', () => {
    const rows = causalSoftmax(logits);
    expect(rows.map((r) => r.map((x) => x === null))).toEqual([
      [false, true, true],
      [false, false, true],
      [false, false, false],
    ]);
    expect(rows[0][0]).toBe(1);
    for (const r of rows) expect(visible(r).reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
  });
  it('multiplies the logits by scale before the softmax', () => {
    const p = causalSoftmax(logits, 4)[1];
    expect(p[0]).toBeCloseTo(1 / (1 + Math.exp(4 * (-0.6 - 1.1))), 12);
  });
  it('rejects a row that is too short', () => {
    expect(() => causalSoftmax([[0], [1]])).toThrow('row 1 needs at least 2 logits');
  });
});

describe('rowStats / columnMean', () => {
  const rows = causalSoftmax([[0], [0, 0], [0, 0, 0]]);
  it('averages the max weight and the entropy over the rows', () => {
    const s = rowStats(rows);
    expect(s.meanMax).toBeCloseTo((1 + 1 / 2 + 1 / 3) / 3, 12);
    expect(s.meanEntropy).toBeCloseTo((0 + Math.log(2) + Math.log(3)) / 3, 12);
    expect(rowStats(rows, 1).meanMax).toBeCloseTo((1 / 2 + 1 / 3) / 2, 12);
  });
  it('averages one column over the rows where it is visible', () => {
    expect(columnMean(rows, 0)).toBeCloseTo((1 + 1 / 2 + 1 / 3) / 3, 12);
    expect(columnMean(rows, 0, 1)).toBeCloseTo((1 / 2 + 1 / 3) / 2, 12);
    expect(columnMean(rows, 2)).toBeCloseTo(1 / 3, 12);
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/attention.test.ts`
Expected: FAIL，报错找不到 `../../src/lib/attention`。

- [ ] **Step 3: 实现**

`src/lib/attention.ts`：

```ts
/** 一行 attention 权重；null 表示被 mask 掉的位置（causal mask 下是未来的 key） */
export type AttnRow = (number | null)[];

/** 数值稳定的 softmax：先减去最大值再取 exp。-Infinity 的项（被 mask 的位置）权重为 0 */
export function softmax(logits: number[]): number[] {
  const m = Math.max(...logits);
  if (m === -Infinity) throw new Error('softmax: every logit is -Infinity (the whole row is masked)');
  const e = logits.map((x) => Math.exp(x - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((x) => x / s);
}

/** 分布的熵，单位 nat：H(p) = −Σ p ln p（p = 0 的项记为 0） */
export function entropy(p: number[]): number {
  return p.reduce((s, x) => (x > 0 ? s - x * Math.log(x) : s), 0);
}

/**
 * causal attention：第 i 行只看第 0 … i 列，logit 先乘 scale 再 softmax；第 i 行第 j > i 列是 null。
 * logits 每行至少要有 i + 1 个数，多出来的（未来位置）不参与计算。
 */
export function causalSoftmax(logits: number[][], scale = 1): AttnRow[] {
  const T = logits.length;
  return logits.map((row, i) => {
    if (row.length < i + 1) throw new Error(`causalSoftmax: row ${i} needs at least ${i + 1} logits, got ${row.length}`);
    const p = softmax(row.slice(0, i + 1).map((x) => x * scale));
    return Array.from({ length: T }, (_, j) => (j <= i ? p[j] : null));
  });
}

/** 一行里没被 mask 的权重 */
export const visible = (row: AttnRow): number[] => row.filter((x): x is number => x !== null);

/** 各行最大权重的平均、各行熵的平均（只算没被 mask 的位置）；from 之前的行不计入 */
export function rowStats(rows: AttnRow[], from = 0): { meanMax: number; meanEntropy: number } {
  const used = rows.slice(from).map(visible);
  if (used.length === 0) throw new Error('rowStats: no rows');
  return {
    meanMax: used.reduce((s, p) => s + Math.max(...p), 0) / used.length,
    meanEntropy: used.reduce((s, p) => s + entropy(p), 0) / used.length,
  };
}

/** 第 j 列的平均权重（例如 attention sink：首 token 拿到的平均权重）；from 之前的行不计入，被 mask 的格子跳过 */
export function columnMean(rows: AttnRow[], j: number, from = 0): number {
  const vals = rows.slice(from).map((r) => r[j]).filter((x): x is number => x !== null && x !== undefined);
  if (vals.length === 0) throw new Error(`columnMean: column ${j} has no visible cells`);
  return vals.reduce((a, b) => a + b, 0) / vals.length;
}
```

`entropy` 用 `s - x * Math.log(x)` 累加，而不是先求和再取负：一个 one-hot 分布要得到 `0` 而不是 `-0`（测试用 `toBe(0)`）。

- [ ] **Step 4: 跑测试，确认通过**

Run: `npx vitest run tests/unit/attention.test.ts`
Expected: PASS，9 个测试。

- [ ] **Step 5: 写 `Heatmap` 的失败测试**

`tests/unit/heatmap.test.tsx`：

```tsx
import type { ReactElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { Heatmap } from '../../src/components/viz/primitives/Heatmap';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const svg = (el: ReactElement) => renderToStaticMarkup(<svg>{el}</svg>);

describe('Heatmap', () => {
  const values = [
    [1, null, null],
    [0.25, 0.75, null],
    [0.1, 0.3333, 0.5667],
  ];
  it('draws one cell per value, masked cells as dashed outlines without a value', () => {
    const out = svg(<Heatmap values={values} x={10} y={20} cell={12} gap={2} hl="w" maskHl="mask" />);
    expect(out).toContain('<g class="viz-heat viz-tone-accent">');
    expect(count(out, /class="viz-heat__cell"/g)).toBe(6);
    expect(count(out, /class="viz-heat__cell viz-heat__cell--masked"/g)).toBe(3);
    expect(count(out, /data-hl="w"/g)).toBe(6);
    expect(count(out, /data-hl="mask"/g)).toBe(3);
    expect(out).toContain('<rect class="viz-heat__cell" data-i="2" data-j="1" data-w="0.333" x="24" y="48" width="12" height="12" fill-opacity="0.333" data-hl="w"></rect>');
    expect(out).toContain('<rect class="viz-heat__cell viz-heat__cell--masked" data-i="0" data-j="2" x="38" y="20" width="12" height="12" data-hl="mask"></rect>');
    expect(out).not.toContain('viz-heat__focus');
  });
  it('frames the focus column across every row and draws the labels', () => {
    const out = svg(<Heatmap values={values} x={10} y={20} cell={12} gap={2} tone="warn" focusCol={0} focusHl="sink" rowLabels={['1', '2', '3']} colLabels={['a', 'b', 'c']} />);
    expect(out).toContain('<g class="viz-heat viz-tone-warn">');
    expect(out).toContain('<rect class="viz-heat__focus" x="8" y="18" width="16" height="44" rx="3" data-hl="sink"></rect>');
    expect(count(out, /class="viz-heat__label"/g)).toBe(6);
    expect(out).toContain('<text class="viz-heat__label" x="6" y="26" text-anchor="end" dominant-baseline="central">1</text>');
    expect(out).toContain('<text class="viz-heat__label" x="44" y="16" text-anchor="middle">c</text>');
  });
  it('rejects values outside [0, 1] and a focus column that does not exist', () => {
    expect(() => svg(<Heatmap values={[[1.2]]} x={0} y={0} cell={10} />)).toThrow('values must be in [0, 1] or null');
    expect(() => svg(<Heatmap values={[[0.5]]} x={0} y={0} cell={10} focusCol={1} />)).toThrow('focusCol must be a column index in [0, 0]');
  });
});
```

- [ ] **Step 6: 跑测试，确认失败**

Run: `npx vitest run tests/unit/heatmap.test.tsx`
Expected: FAIL，报错找不到 `../../src/components/viz/primitives/Heatmap`。

- [ ] **Step 7: 实现 `Heatmap` 并加样式**

`src/components/viz/primitives/Heatmap.tsx`：

```tsx
import { toneClass, type Tone } from './tone';

interface Props {
  /** 按行给出的格子值，取值 [0, 1]（例如 attention 权重：行是 query，列是 key）；null 表示被 mask 掉的格子 */
  values: (number | null)[][];
  /** 左上角 */
  x: number;
  y: number;
  /** 格子边长 */
  cell: number;
  /** 格子之间的空隙 */
  gap?: number;
  /** 填充色；颜色深浅（fill-opacity）就是格子的值 */
  tone?: Tone;
  /** 普通格子的联动 key */
  hl?: string;
  /** 被 mask 的格子的联动 key */
  maskHl?: string;
  /** 用框标出的一列（例如 attention sink 所在的第 0 列） */
  focusCol?: number;
  /** 这个框的联动 key */
  focusHl?: string;
  /** 每行左边的标签（右对齐），例如 query 的位置 */
  rowLabels?: string[];
  /** 每列上方的标签，例如 key 的位置 */
  colLabels?: string[];
}

const r3 = (v: number) => Number(v.toFixed(3));

/**
 * 热力图图元：attention 矩阵、混合矩阵这类「每格一个 0–1 的数」的图。
 * 普通格子 rect.viz-heat__cell（data-i、data-j、data-w = 值，保留 3 位小数）；
 * 被 mask 的格子 rect.viz-heat__cell--masked（虚线框、不填色，没有 data-w）；focusCol 画一个 rect.viz-heat__focus。
 * 格子里不写字：值靠颜色深浅表示，需要读数时在图外另写。
 */
export function Heatmap({ values, x, y, cell, gap = 1, tone = 'accent', hl, maskHl, focusCol, focusHl, rowLabels, colLabels }: Props) {
  const step = cell + gap;
  const rows = values.length;
  const cols = Math.max(0, ...values.map((r) => r.length));
  for (const r of values) for (const v of r) if (v !== null && !(v >= 0 && v <= 1)) throw new Error(`Heatmap: values must be in [0, 1] or null, got ${v}`);
  if (focusCol !== undefined && !(Number.isInteger(focusCol) && focusCol >= 0 && focusCol < cols)) {
    throw new Error(`Heatmap: focusCol must be a column index in [0, ${cols - 1}], got ${focusCol}`);
  }
  return (
    <g className={`viz-heat ${toneClass(tone)}`}>
      {rowLabels?.map((l, i) => (
        <text key={`r${i}`} className="viz-heat__label" x={x - 4} y={y + i * step + cell / 2} textAnchor="end" dominantBaseline="central">
          {l}
        </text>
      ))}
      {colLabels?.map((l, j) => (
        <text key={`c${j}`} className="viz-heat__label" x={x + j * step + cell / 2} y={y - 4} textAnchor="middle">
          {l}
        </text>
      ))}
      {values.flatMap((row, i) =>
        row.map((v, j) =>
          v === null ? (
            <rect key={`${i}-${j}`} className="viz-heat__cell viz-heat__cell--masked" data-i={i} data-j={j} x={x + j * step} y={y + i * step} width={cell} height={cell} data-hl={maskHl} />
          ) : (
            <rect key={`${i}-${j}`} className="viz-heat__cell" data-i={i} data-j={j} data-w={r3(v)} x={x + j * step} y={y + i * step} width={cell} height={cell} fillOpacity={r3(v)} data-hl={hl} />
          ),
        ),
      )}
      {focusCol !== undefined && (
        <rect className="viz-heat__focus" x={x + focusCol * step - 2} y={y - 2} width={cell + 4} height={rows * step - gap + 4} rx={3} data-hl={focusHl} />
      )}
    </g>
  );
}
```

在 `src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- 热力图图元（Heatmap：attention 矩阵等「每格一个 0–1 的数」的图） ---------- */
.viz-heat__cell { fill: var(--tone); stroke: var(--viz-muted); stroke-width: 0.5; stroke-opacity: 0.6; }
.viz-heat__cell--masked { fill: var(--surface-2); stroke-dasharray: 2 2; }
.viz-heat__focus { fill: none; stroke: var(--warn-text); stroke-width: 1.5; }
.viz-svg .viz-heat__label { font-size: 9px; fill: var(--text-2); }
```

只追加新的类名，不改已有规则。被 mask 的格子用 `--surface-2` 填充、虚线描边；联动高亮时的描边色由已有的 `.viz-svg [data-hl-on]` 规则给出。

- [ ] **Step 8: 跑测试，确认通过**

Run: `npx vitest run tests/unit/heatmap.test.tsx`
Expected: PASS，3 个测试。

- [ ] **Step 9: 写 E2E 的内容真值 `content.ts`**

`tests/e2e/content.ts`：

```ts
import { readdirSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { parse } from 'yaml';
import { CODING_MODULE, QUESTION_TYPES, type QuestionType } from '../../src/lib/types';

/**
 * E2E 用的「内容真值」：测试时直接读 src/content 里的文件，算出页面上应该出现的数字。
 * 增删知识点、题目、论文或改 reviewed 时，这里自动跟上，不用改任何写死的总数。
 * 计数规则照抄 src/lib/site-model.ts（moduleStats、hasCoding），但不 import 它：这样页面算错了，测试才发现得了。
 */

export interface TopicInfo {
  id: string;
  module: string;
  title: string;
  questions: { id: string; type: QuestionType }[];
  /** 有 arXiv 编号的论文数（页面上渲染成 https://arxiv.org/abs/… 链接） */
  arxivPapers: number;
  related: string[];
  reviewed: boolean;
  /** 含手撕：有「手撕」题，或正文里有 `## 手撕` 一节 */
  coding: boolean;
}

const CONTENT = fileURLToPath(new URL('../../src/content/', import.meta.url));

function readTopic(rel: string): TopicInfo {
  const src = readFileSync(`${CONTENT}topics/${rel}`, 'utf8');
  const m = /^---\r?\n([\s\S]*?)\r?\n---\r?\n([\s\S]*)$/.exec(src);
  if (!m) throw new Error(`${rel}: no frontmatter`);
  const fm = parse(m[1]) as {
    title: string;
    module: string;
    questions: { id: string; type: QuestionType }[];
    papers?: { arxiv?: string }[];
    related?: string[];
    reviewed: boolean;
  };
  const questions = fm.questions.map((q) => ({ id: q.id, type: q.type }));
  return {
    id: rel.split('/').pop()!.replace(/\.mdx$/, ''),
    module: fm.module,
    title: fm.title,
    questions,
    arxivPapers: (fm.papers ?? []).filter((p) => p.arxiv).length,
    related: fm.related ?? [],
    reviewed: fm.reviewed,
    coding: questions.some((q) => q.type === '手撕') || /^##[ \t]+手撕[ \t]*$/m.test(m[2]),
  };
}

export const TOPICS: TopicInfo[] = readdirSync(`${CONTENT}topics`, { recursive: true, encoding: 'utf8' })
  .filter((f) => f.endsWith('.mdx'))
  .map((f) => readTopic(f.split('\\').join('/')))
  .sort((a, b) => a.id.localeCompare(b.id));

export const MODULE_IDS: string[] = (parse(readFileSync(`${CONTENT}modules.yaml`, 'utf8')) as { id: string }[]).map((m) => m.id);

export function topic(id: string): TopicInfo {
  const t = TOPICS.find((x) => x.id === id);
  if (!t) throw new Error(`unknown topic "${id}"`);
  return t;
}

/** 首页卡片和模块页用的统计；coding 模块另外汇总其他模块里含手撕的知识点和手撕题 */
export function moduleStats(id: string): { topics: number; questions: number } {
  const own = TOPICS.filter((t) => t.module === id);
  let topics = own.length;
  let questions = own.reduce((n, t) => n + t.questions.length, 0);
  if (id === CODING_MODULE) {
    const others = TOPICS.filter((t) => t.module !== CODING_MODULE && t.coding);
    topics += others.length;
    questions += others.reduce((n, t) => n + t.questions.filter((q) => q.type === '手撕').length, 0);
  }
  return { topics, questions };
}

/** 首页卡片上的文字，例如「1 个知识点 · 5 题」 */
export const tileText = (id: string): string => {
  const s = moduleStats(id);
  return `${s.topics} 个知识点 · ${s.questions} 题`;
};

/** 有内容、首页上可以点开的模块，按 modules.yaml 的顺序 */
export const CLICKABLE_MODULES: string[] = MODULE_IDS.filter((id) => moduleStats(id).topics > 0);

/** 题库：全部题目数，以及每种题型的题数（只列出现过的题型，顺序同 QUESTION_TYPES） */
export const ALL_QUESTIONS = TOPICS.flatMap((t) => t.questions);
export const TYPE_COUNTS: [QuestionType, number][] = QUESTION_TYPES.map(
  (type) => [type, ALL_QUESTIONS.filter((q) => q.type === type).length] as [QuestionType, number],
).filter(([, n]) => n > 0);

/** 题库按模块筛选时的题数：只算这个模块自己的知识点（不含 coding 的汇总） */
export const moduleQuestionCount = (id: string): number =>
  TOPICS.filter((t) => t.module === id).reduce((n, t) => n + t.questions.length, 0);
```

这个文件只给 Playwright 的 spec import（`../../src/lib/types` 不带扩展名，靠 Playwright 的加载器解析），不要单独用 `node` 运行它。它不是 spec，文件名不以 `.spec.ts` 结尾，Playwright 不会把它当测试收集。

- [ ] **Step 10: 替换 `samples.spec.ts`**

`tests/e2e/samples.spec.ts`：

```ts
import { expect, test } from '@playwright/test';
import { ALL_QUESTIONS, CLICKABLE_MODULES, moduleStats, tileText, topic, TOPICS, TYPE_COUNTS } from './content';

// 站点级的数字都从 src/content 里算（见 ./content.ts），增删知识点和题目不用改这里。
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

test('every topic page shows its questions, arXiv papers, review badge and related links', async ({ page }) => {
  for (const t of TOPICS) {
    await page.goto(`${t.module}/${t.id}/`);
    await expect(page.locator('#interview .qi'), t.id).toHaveCount(t.questions.length);
    await expect(page.locator('#references a[href^="https://arxiv.org/abs/"]'), t.id).toHaveCount(t.arxivPapers);
    await expect(page.locator('.badge--warn'), t.id).toHaveCount(t.reviewed ? 0 : 1);
    if (!t.reviewed) await expect(page.locator('.badge--warn')).toHaveText('未审核');
    await expect(page.locator('#related a'), t.id).toHaveCount(t.related.length);
    for (const r of t.related) {
      const target = topic(r);
      await expect(page.locator(`#related a[href$="/${target.module}/${target.id}/"]`), `${t.id} → ${r}`).toHaveCount(1);
    }
  }
});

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

原来的第 5 个测试（「related topics link the samples together」）合并进了第 3、4 个：第 3 个按头部的 `related` 检查每一页的链接数和链接目标，第 4 个保证第一阶段原有的链接还在。

- [ ] **Step 11: 改其他写死数字的 spec**

每一处原文都只出现一次。

`tests/e2e/quiz-bank.spec.ts`：

第 1 行，原文：

```ts
import { expect, test } from '@playwright/test';
```

改成：

```ts
import { expect, test } from '@playwright/test';
import { moduleQuestionCount } from './content';
```

第一个 `.qi__src` 的断言，原文：

```ts
  await expect(page.locator('#bank-root .qi .qi__src').first()).toHaveAttribute('href', /transformer\/attention-variants\/$/);
```

改成：

```ts
  // 每道题底部都有「去知识点详解」链接，指向 /<模块>/<知识点>/
  await expect(page.locator('#bank-root .qi .qi__src').first()).toHaveAttribute('href', /\/[a-z0-9-]+\/[a-z0-9-]+\/$/);
```

按模块筛选后的计数，原文：

```ts
  await expect(page.locator('[data-bank-count]')).toHaveText('5');
```

改成：

```ts
  await expect(page.locator('[data-bank-count]')).toHaveText(String(moduleQuestionCount('transformer')));
```

`tests/e2e/home.spec.ts`：

原文：

```ts
import { expect, test } from '@playwright/test';
```

改成：

```ts
import { expect, test } from '@playwright/test';
import { tileText } from './content';
```

原文：

```ts
  await expect(tile).toContainText('1 个知识点 · 5 题');
```

改成：

```ts
  await expect(tile).toContainText(tileText('transformer'));
```

`tests/e2e/module.spec.ts`：

原文：

```ts
import { expect, test } from '@playwright/test';
```

改成：

```ts
import { expect, test } from '@playwright/test';
import { topic } from './content';
```

原文：

```ts
  await expect(card).toContainText('5 道面试题 · 含手撕');
```

改成：

```ts
  await expect(card).toContainText(`${topic('attention-variants').questions.length} 道面试题 · 含手撕`);
```

`tests/e2e/topic.spec.ts`：

原文：

```ts
import { expect, test } from '@playwright/test';
```

改成：

```ts
import { expect, test } from '@playwright/test';
import { topic } from './content';
```

原文：

```ts
  await expect(page.locator('#interview .qi')).toHaveCount(5);
```

改成：

```ts
  await expect(page.locator('#interview .qi')).toHaveCount(topic('attention-variants').questions.length);
```

`tests/e2e/clamp.spec.ts`：

原文：

```ts
import { expect, test, type Locator } from '@playwright/test';
```

改成：

```ts
import { expect, test, type Locator } from '@playwright/test';
import { topic } from './content';
```

原文：

```ts
  expect(rows).toHaveLength(5);
```

改成：

```ts
  expect(rows).toHaveLength(topic('attention-variants').questions.length);
```

`tests/e2e/search.spec.ts`（新页面也会提到 GQA，排序会变）：

原文：

```ts
  await expect(page.locator('[data-search-results] a').first()).toHaveAttribute('href', /transformer\/attention-variants\/$/);
```

改成：

```ts
  // 其他知识点也会提到 GQA，排序可能变；只要求 attention-variants 在结果里
  await expect(page.locator('[data-search-results] a[href$="/transformer/attention-variants/"]')).toHaveCount(1);
```

- [ ] **Step 12: 确认派生的数字和原来写死的一样**

临时新建 `tests/e2e/zz-derived.spec.ts`（确认完就删，不提交）：

```ts
import { expect, test } from '@playwright/test';
import { ALL_QUESTIONS, CLICKABLE_MODULES, moduleQuestionCount, tileText, topic, TYPE_COUNTS } from './content';

// 临时文件：确认 content.ts 算出的数字和 Plan 3 写死的一样，确认完删掉
test('the derived numbers match the phase-1 totals', () => {
  expect(ALL_QUESTIONS).toHaveLength(31);
  expect(TYPE_COUNTS).toEqual([['概念', 11], ['对比', 5], ['计算', 7], ['开放', 3], ['手撕', 5]]);
  expect(CLICKABLE_MODULES).toEqual(['transformer', 'position-encoding', 'distributed', 'alignment-rl', 'coding']);
  expect(tileText('coding')).toBe('5 个知识点 · 10 题');
  expect(tileText('transformer')).toBe('1 个知识点 · 5 题');
  expect(moduleQuestionCount('transformer')).toBe(5);
  expect([topic('attention-variants'), topic('rope'), topic('zero-fsdp'), topic('ppo-dpo-grpo'), topic('mlp-backprop')].map((t) => t.arxivPapers)).toEqual([4, 8, 9, 12, 6]);
});
```

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/zz-derived.spec.ts`
Expected: `2 passed`（desktop 和 mobile 各 1 个）。不通过说明 `content.ts` 的计数规则和页面不一致，先修 `content.ts`。

Run: `rm tests/e2e/zz-derived.spec.ts`

- [ ] **Step 13: README**

（1）「写一个知识点」一节末尾关于 E2E 总数的那一段：

原文：

```markdown
增删知识点或题目、或者改 `reviewed`，会改变 `tests/e2e/samples.spec.ts` 里写死的总数：题目总数、各题型数量、可点开的模块数、首页的卡片和「未审核」徽标。`quiz-bank.spec.ts` 还要求 `repeat_interleave` 恰好命中一道题。这些要一起更新。
```

改成：

```markdown
E2E 里的站点级数字（题目总数、各题型的题数、可点开的模块和首页卡片上的数字、每个知识点页的题数、arXiv 论文数、「未审核」徽标和相关链接）由 `tests/e2e/content.ts` 在测试时直接读 `src/content` 算出，增删知识点、题目或改 `reviewed` 不用改测试。它用 `yaml` 包解析头部：`yaml` 是 Astro 自带的依赖，没有单独写进 `package.json`；哪天升级 Astro 后它不在了，E2E 会在 import 时报错。`samples.spec.ts` 只对第一阶段的 5 个样例保留写死的结构要求（六节编号、一份带标注的代码、原有的相关链接）。还有几处写死了 attention-variants 页的细节：`glossary.spec.ts` 的缩写顺序、`figure.spec.ts` 要求只有 1 道对比题、`quiz-bank.spec.ts` 要求 `repeat_interleave` 恰好命中一道题。给 attention-variants 加题、或者在别处写 `repeat_interleave` 时，要一起看这三个文件。
```

（2）「组件」一节的图元列表：

原文：

```markdown
`Arrow`（箭头 / 连线）、`Slider`（滑块）。配色用 `tone`
```

改成：

```markdown
`Arrow`（箭头 / 连线）、`Slider`（滑块）、`Heatmap`（热力图：`values` 是按行给出的 0–1 的数，`null` 表示被 mask 的格子；`hl`、`maskHl` 是普通格子和被 mask 的格子的联动 key，`focusCol`、`focusHl` 给一列加框，`rowLabels`、`colLabels` 是行列标签；颜色深浅就是值，格子里不写字。attention 的 softmax、熵、causal softmax 等纯函数在 `src/lib/attention.ts`）。配色用 `tone`
```

- [ ] **Step 14: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected: typecheck 退出码 0；Vitest `Tests  246 passed (246)`；pytest `54 passed`；`14 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected: 0 failed，`187 passed`、`11 skipped`（和开始前一样：`samples.spec.ts` 仍是 5 个测试）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 15: 提交**

```bash
git add src/lib/attention.ts tests/unit/attention.test.ts src/components/viz/primitives/Heatmap.tsx tests/unit/heatmap.test.tsx src/styles/viz.css tests/e2e/content.ts tests/e2e/samples.spec.ts tests/e2e/quiz-bank.spec.ts tests/e2e/home.spec.ts tests/e2e/module.spec.ts tests/e2e/topic.spec.ts tests/e2e/clamp.spec.ts tests/e2e/search.spec.ts README.md
git commit -m "chore: derive E2E totals from the content files; add a Heatmap primitive"
```

---
### Task 2: SDPA 缩放热力图（`SdpaScaleExplorer`）

**推荐模型：** cheap（代码完整，照抄）

**Files:**
- Create: `src/lib/sdpa-demo.ts`、`tests/unit/sdpa-demo.test.ts`
- Create: `src/components/viz/SdpaScaleExplorer.tsx`、`tests/unit/sdpa-figure.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加一节）
- Modify: `README.md`

**Interfaces:**
- Consumes：Task 1 的 `causalSoftmax`、`rowStats`、`visible`、`AttnRow`（`../../lib/attention`）和 `Heatmap`（`./primitives/Heatmap`）；已有的 `Board`（`./primitives/Board`）、`Explorable`（`./Explorable`）。
- Produces（Task 3 用）：
  - `src/lib/sdpa-demo.ts`：`SDPA_Z: number[][]`（6 行，第 i 行 i + 1 个数）、`SdpaPanel { rows; meanMax; meanEntropy }`、`sdpaDemo(dk): { raw; scaled }`（`dk < 1` 抛错）、`SX`、`SX_SIZE`（= 118）。
  - `SdpaHeatmaps`（具名导出，props `{ dk: number }`）：`div.sdpax[data-dk]`，两张 `Heatmap`（左图只有 `maskHl="mask"`，右图 `hl="scale"`、`maskHl="mask"`），读数 `p[data-sdpax="raw"|"scaled"]` 里的 `b[data-v="max"]`、`b[data-v="h"]`（3 位小数），`p[data-sdpax="std"]`。
  - `SdpaScaleExplorer`（默认导出，无 props）：一个滑块，label `head 维度 d_k`，取值是指数 0–10（初始 6），显示 `2^e`（初始 `64`）。MDX 里写 `<SdpaScaleExplorer client:visible />`。

- [ ] **Step 1: 写数据的失败测试**

`tests/unit/sdpa-demo.test.ts`：

```ts
import { describe, expect, it } from 'vitest';
import { visible } from '../../src/lib/attention';
import { SDPA_Z, sdpaDemo, SX, SX_SIZE } from '../../src/lib/sdpa-demo';

describe('SDPA_Z', () => {
  it('is a 6-token lower-triangular toy whose 21 logits have variance close to 1', () => {
    expect(SDPA_Z.map((r) => r.length)).toEqual([1, 2, 3, 4, 5, 6]);
    const flat = SDPA_Z.flat();
    const mean = flat.reduce((a, b) => a + b, 0) / flat.length;
    const variance = flat.reduce((s, x) => s + (x - mean) ** 2, 0) / flat.length;
    expect(variance).toBeGreaterThan(0.9);
    expect(variance).toBeLessThan(1.1);
  });
});

describe('sdpaDemo', () => {
  it('is the same with and without scaling when d_k = 1', () => {
    const d = sdpaDemo(1);
    expect(d.raw.rows).toEqual(d.scaled.rows);
  });
  it('keeps the scaled panel fixed while the raw panel saturates as d_k grows', () => {
    const dks = [1, 4, 16, 64, 256, 1024];
    const raw = dks.map((dk) => sdpaDemo(dk).raw);
    for (let i = 1; i < raw.length; i++) {
      expect(raw[i].meanMax).toBeGreaterThan(raw[i - 1].meanMax);
      expect(raw[i].meanEntropy).toBeLessThan(raw[i - 1].meanEntropy);
    }
    for (const dk of dks) expect(sdpaDemo(dk).scaled).toEqual(sdpaDemo(1).scaled);
  });
  it('gives the numbers quoted on the attention-basics page', () => {
    const d = sdpaDemo(64);
    expect(d.raw.meanMax.toFixed(3)).toBe('0.964');
    expect(d.raw.meanEntropy.toFixed(3)).toBe('0.114');
    expect(d.scaled.meanMax.toFixed(3)).toBe('0.661');
    expect(d.scaled.meanEntropy.toFixed(3)).toBe('0.833');
    expect(sdpaDemo(128).raw.meanMax.toFixed(3)).toBe('0.982');
    expect(sdpaDemo(1024).raw.meanMax.toFixed(3)).toBe('1.000');
  });
  it('masks the future and normalizes every row in both panels', () => {
    const { raw, scaled } = sdpaDemo(64);
    for (const rows of [raw.rows, scaled.rows]) {
      expect(rows.flat().filter((x) => x === null)).toHaveLength(15);
      for (const r of rows) expect(visible(r).reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
    }
  });
  it('rejects d_k below 1', () => {
    expect(() => sdpaDemo(0)).toThrow('dk must be at least 1');
  });
});

describe('geometry', () => {
  it('fits both 6 × 6 heatmaps inside the board', () => {
    expect(SX_SIZE).toBe(118);
    expect(SX.LEFT + SX_SIZE).toBeLessThan(SX.RIGHT);
    expect(SX.RIGHT + SX_SIZE).toBeLessThanOrEqual(SX.W);
    expect(SX.TOP + SX_SIZE).toBeLessThanOrEqual(SX.H);
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/sdpa-demo.test.ts`
Expected: FAIL，报错找不到 `../../src/lib/sdpa-demo`。

- [ ] **Step 3: 实现数据**

`src/lib/sdpa-demo.ts`：

```ts
import { causalSoftmax, rowStats, type AttnRow } from './attention';

/**
 * attention-basics「图示」的玩具 logits：6 个 token，第 i 行只用前 i + 1 个数（其余是未来位置，被 causal mask 遮掉）。
 * 这 21 个数的方差约为 1，代表缩放之后的 q·k / √d_k；不缩放时 logit 是它们的 √d_k 倍。
 */
export const SDPA_Z: number[][] = [
  [0.4],
  [1.1, -0.6],
  [-0.9, 1.4, 0.3],
  [0.7, -1.6, 1.2, -0.2],
  [1.8, 0.1, -1.0, 0.8, -0.5],
  [-0.3, 0.9, 1.3, -1.9, 0.5, 1.1],
];

export interface SdpaPanel {
  rows: AttnRow[];
  /** 各行最大权重的平均 */
  meanMax: number;
  /** 各行熵的平均（nat） */
  meanEntropy: number;
}

function panel(scale: number): SdpaPanel {
  const rows = causalSoftmax(SDPA_Z, scale);
  return { rows, ...rowStats(rows) };
}

/** head 维度为 dk 时：不缩放（logit = √d_k · z）和缩放（logit = z）两张 causal attention 图 */
export function sdpaDemo(dk: number): { raw: SdpaPanel; scaled: SdpaPanel } {
  if (!(dk >= 1)) throw new Error(`sdpaDemo: dk must be at least 1, got ${dk}`);
  return { raw: panel(Math.sqrt(dk)), scaled: panel(1) };
}

/** 图的几何（SVG 坐标）：宽、高、格子边长和间距、两张热力图的左上角 */
export const SX = { W: 300, H: 152, CELL: 18, GAP: 2, TOP: 30, LEFT: 18, RIGHT: 164 } as const;
/** 一张 6 × 6 热力图的边长 */
export const SX_SIZE = SDPA_Z.length * (SX.CELL + SX.GAP) - SX.GAP;
```

- [ ] **Step 4: 跑测试，确认通过**

Run: `npx vitest run tests/unit/sdpa-demo.test.ts`
Expected: PASS，7 个测试。

- [ ] **Step 5: 写组件的失败测试**

`tests/unit/sdpa-figure.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import SdpaScaleExplorer, { SdpaHeatmaps } from '../../src/components/viz/SdpaScaleExplorer';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('SdpaHeatmaps', () => {
  it('draws two causal heatmaps: 21 weights and 15 masked cells each', () => {
    const out = renderToStaticMarkup(<SdpaHeatmaps dk={64} />);
    expect(out).toContain('aria-label="d_k = 64 时，不缩放和除以 √d_k 的 causal attention 权重"');
    expect(count(out, /class="viz-heat__cell"/g)).toBe(42);
    expect(count(out, /class="viz-heat__cell viz-heat__cell--masked"/g)).toBe(30);
    expect(count(out, /data-hl="mask"/g)).toBe(30);
    expect(count(out, /data-hl="scale"/g)).toBe(21);
    expect(out).toContain('softmax(q·k / √d_k)');
  });
  it('reports the saturation of both panels', () => {
    const out = renderToStaticMarkup(<SdpaHeatmaps dk={64} />);
    expect(out).toContain('不缩放：平均最大权重 <b data-v="max">0.964</b> · 平均熵 <b data-v="h">0.114</b> nat');
    expect(out).toContain('缩放：平均最大权重 <b data-v="max">0.661</b> · 平均熵 <b data-v="h">0.833</b> nat');
    expect(out).toContain('不缩放时 logit 的标准差 ≈ √d_k = <b>8</b>');
    // 第 6 行：不缩放时几乎全部给了第 3 个 key
    expect(out).toContain('data-i="5" data-j="2" data-w="0.804"');
    expect(out).toContain('data-i="5" data-j="2" data-w="0.314"');
  });
});

describe('SdpaScaleExplorer', () => {
  it('starts at d_k = 64 with one slider', () => {
    const out = renderToStaticMarkup(<SdpaScaleExplorer />);
    expect(out).toContain('<div class="sdpax" data-dk="64">');
    expect(out).toContain('aria-valuetext="64"');
    expect(count(out, /type="range"/g)).toBe(1);
  });
});
```

- [ ] **Step 6: 跑测试，确认失败**

Run: `npx vitest run tests/unit/sdpa-figure.test.tsx`
Expected: FAIL，报错找不到 `../../src/components/viz/SdpaScaleExplorer`。

- [ ] **Step 7: 实现组件并加样式**

`src/components/viz/SdpaScaleExplorer.tsx`：

```tsx
import { sdpaDemo, SX, SX_SIZE, type SdpaPanel } from '../../lib/sdpa-demo';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';
import { Heatmap } from './primitives/Heatmap';

const LABELS = ['1', '2', '3', '4', '5', '6'];

function Readout({ name, p, k }: { name: string; p: SdpaPanel; k: 'raw' | 'scaled' }) {
  return (
    <p data-sdpax={k}>
      {name}：平均最大权重 <b data-v="max">{p.meanMax.toFixed(3)}</b> · 平均熵 <b data-v="h">{p.meanEntropy.toFixed(3)}</b> nat
    </p>
  );
}

interface Props {
  /** 每个 head 的维度 d_k */
  dk: number;
}

/**
 * 同一组 q·k，不缩放（左）和除以 √d_k（右）之后的 causal attention。行是 query，列是 key；
 * 灰色虚线格是 causal mask 遮掉的未来位置。联动 key：scale（右图，缩放之后的权重）、mask（被遮掉的格子）。
 */
export function SdpaHeatmaps({ dk }: Props) {
  const { raw, scaled } = sdpaDemo(dk);
  const cx = (x: number) => x + SX_SIZE / 2;
  return (
    <div className="sdpax" data-dk={dk}>
      <Board width={SX.W} height={SX.H} label={`d_k = ${dk} 时，不缩放和除以 √d_k 的 causal attention 权重`}>
        <text className="sdpax__title" x={cx(SX.LEFT)} y={10} textAnchor="middle">不缩放</text>
        <text className="sdpax__formula" x={cx(SX.LEFT)} y={22} textAnchor="middle">softmax(q·k)</text>
        <text className="sdpax__title" x={cx(SX.RIGHT)} y={10} textAnchor="middle">除以 √d_k</text>
        <text className="sdpax__formula" x={cx(SX.RIGHT)} y={22} textAnchor="middle">softmax(q·k / √d_k)</text>
        <Heatmap values={raw.rows} x={SX.LEFT} y={SX.TOP} cell={SX.CELL} gap={SX.GAP} maskHl="mask" rowLabels={LABELS} />
        <Heatmap values={scaled.rows} x={SX.RIGHT} y={SX.TOP} cell={SX.CELL} gap={SX.GAP} hl="scale" maskHl="mask" />
      </Board>
      <div className="sdpax__read mono">
        <Readout name="不缩放" p={raw} k="raw" />
        <Readout name="缩放" p={scaled} k="scaled" />
        <p data-sdpax="std">
          不缩放时 logit 的标准差 ≈ √d_k = <b>{Number(Math.sqrt(dk).toFixed(1))}</b>
        </p>
      </div>
    </div>
  );
}

/** 拖动 head 维度 d_k，看不缩放的 softmax 怎么饱和（attention-basics 页「图示」） */
export default function SdpaScaleExplorer() {
  return (
    <Explorable
      label="缩放点积 attention：拖动 head 维度 d_k，比较不缩放和除以 √d_k 时 softmax 的饱和程度"
      params={[{ key: 'e', label: 'head 维度 d_k', min: 0, max: 10, initial: 6, format: (v) => String(2 ** v) }]}
    >
      {({ e }) => (
        <>
          <SdpaHeatmaps dk={2 ** e} />
          <p className="sdpax__note">
            玩具设定：6 个 token，右图的 logit 是一组固定的数（方差约 1），代表 q·k / √d_k；左图的 logit 是它们的 √d_k 倍，也就是不缩放时的 q·k。颜色越深，权重越大；第 1 行只能看自己，权重总是 1。
          </p>
        </>
      )}
    </Explorable>
  );
}
```

在 `src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- attention-basics：缩放与不缩放的 attention 热力图（SdpaScaleExplorer） ---------- */
.sdpax .viz-svg { max-width: 440px; margin-inline: auto; }
.viz-svg .sdpax__title { font-size: 11px; font-weight: 600; }
.viz-svg .sdpax__formula { font-size: 10px; fill: var(--text-2); }
.sdpax__read { margin: 10px 0 0; font-size: 0.82rem; line-height: 1.7; }
.sdpax__read p { margin: 0; }
.sdpax__read b { color: var(--accent); }
.sdpax__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

- [ ] **Step 8: 跑测试，确认通过**

Run: `npx vitest run tests/unit/sdpa-figure.test.tsx`
Expected: PASS，3 个测试。

- [ ] **Step 9: README**

（1）「组件」一节：

原文：

```markdown
- **样例知识点的图**：每张图一个组件
```

改成：

```markdown
- **各知识点的图**：每张图一个组件
```

（2）同一节，在主色方块那一条的前面插入一条（`MlpBackpropStepper` 那一条之后）：

原文：

```markdown
  - 主色方块（`tone="accent"` 的 `Block`）上的文字由
```

改成：

```markdown
  - `SdpaScaleExplorer`（attention-basics）：Explorable，拖动 head 维度 d_k；画图的是 `SdpaHeatmaps`（`dk`），不缩放和除以 √d_k 的两张 causal 热力图，数据在 `src/lib/sdpa-demo.ts`。
  - 主色方块（`tone="accent"` 的 `Block`）上的文字由
```

- [ ] **Step 10: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run build`
Expected: typecheck 退出码 0；Vitest `Tests  256 passed (256)`；`14 page(s) built`（图还没有页面用到）。

- [ ] **Step 11: 提交**

```bash
git add src/lib/sdpa-demo.ts tests/unit/sdpa-demo.test.ts src/components/viz/SdpaScaleExplorer.tsx tests/unit/sdpa-figure.test.tsx src/styles/viz.css README.md
git commit -m "feat: SDPA scaling explorer with causal heatmaps"
```

---
### Task 3: attention-basics 知识点（NumPy SDPA 解法 + 页面 + E2E）

**推荐模型：** cheap（内容完整，照抄）

**Files:**
- Create: `solutions/transformer/attention_basics.py`、`solutions/transformer/test_attention_basics.py`
- Modify: `src/data/glossary.ts`（加 `SDPA`）
- Create: `src/content/topics/transformer/attention-basics.mdx`
- Create: `tests/e2e/attention-basics.spec.ts`
- Modify: `README.md`

**Interfaces:**
- Consumes：Task 2 的 `SdpaScaleExplorer`（`@/components/viz/SdpaScaleExplorer`）；`AnnotatedCode`（`@/components/code/AnnotatedCode.astro`）、`Callout`（`@/components/content/Callout.astro`）；`tests/e2e/viz-helpers.ts` 的 `expectFiguresFit`、`hydrate`、`point`。
- Produces：
  - `solutions/transformer/attention_basics.py`：`stable_softmax(x, axis=-1)`、`causal_mask(T, S=None)`（`(T, S)` 的 bool，右下角对齐）、`attention_weights(q, k, mask=None)`、`sdpa(q, k, v, mask=None)`。region `main`，`@step:1`–`@step:4`；`@hl:mask` 2 行、`@hl:scale` 1 行；3 个 ⚠️、1 个 💡。Task 5 会在这个文件上加 `qk_norm` 和 `rms_norm`，Task 7 的 `gated_attention.py` 会 `from attention_basics import causal_mask, sdpa`。
  - 页面 `/transformer/attention-basics/`，6 道题：`attn-basics-why-sqrt-dk`（计算）、`attn-basics-causal-mask`（概念）、`attn-basics-stable-softmax`（概念）、`attn-basics-complexity`（计算）、`attn-basics-multi-head`（概念）、`attn-basics-sdpa-code`（手撕）；7 篇 arXiv 论文；`related: [attention-variants, rope]`（Task 5、7 再加）。
  - 缩写 `SDPA`（`topic: 'attention-basics'`）。

- [ ] **Step 1: 写失败的 pytest**

`solutions/transformer/test_attention_basics.py`：

```python
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from attention_basics import attention_weights, causal_mask, sdpa, stable_softmax


def rand(*shape, seed=0, scale=1.0):
    return np.random.default_rng(seed).standard_normal(shape) * scale


def torch_sdpa(q, k, v, **kw):
    t = lambda a: torch.from_numpy(a)
    return F.scaled_dot_product_attention(t(q), t(k), t(v), **kw).numpy()


@pytest.mark.parametrize("causal", [False, True])
def test_matches_pytorch_sdpa(causal):
    B, H, T, d = 2, 3, 7, 16
    q, k, v = rand(B, H, T, d, seed=1), rand(B, H, T, d, seed=2), rand(B, H, T, d, seed=3)
    mask = causal_mask(T) if causal else None
    np.testing.assert_allclose(sdpa(q, k, v, mask), torch_sdpa(q, k, v, is_causal=causal), rtol=1e-10, atol=1e-12)


def test_logits_are_divided_by_sqrt_d():
    # q、k 各分量独立标准正态：q·k 的方差约为 d，除以 √d 之后约为 1，和 d 无关
    for d in (16, 256, 1024):
        q, k = rand(4000, d, seed=d), rand(4000, d, seed=d + 1)
        raw = np.sum(q * k, axis=-1)
        assert np.var(raw) == pytest.approx(d, rel=0.1)
        assert np.var(raw / np.sqrt(d)) == pytest.approx(1.0, rel=0.1)
    # 实现里用的正是 q·k / √d：两个 key 的权重之比等于 exp((q·k₁ − q·k₂) / √d)
    d = 64
    q, k = rand(1, d, seed=9), rand(2, d, seed=10)
    w = attention_weights(q, k)[0]
    assert w[0] / w[1] == pytest.approx(np.exp((q[0] @ k[0] - q[0] @ k[1]) / np.sqrt(d)))


def test_every_row_sums_to_one_and_ignores_the_future():
    T, d = 6, 8
    q, k, v = rand(T, d, seed=4), rand(T, d, seed=5), rand(T, d, seed=6)
    w = attention_weights(q, k, causal_mask(T))
    np.testing.assert_allclose(w.sum(axis=-1), np.ones(T))
    assert np.all(w[np.triu_indices(T, k=1)] == 0)
    # 改未来 token 的 k、v，前面位置的输出不变
    k2, v2 = k.copy(), v.copy()
    k2[-1] += 50.0
    v2[-1] += 50.0
    np.testing.assert_allclose(sdpa(q, k2, v2, causal_mask(T))[:-1], sdpa(q, k, v, causal_mask(T))[:-1])


def test_softmax_is_stable_for_huge_logits():
    np.testing.assert_allclose(stable_softmax(np.array([1000.0, 1001.0, 1002.0])), stable_softmax(np.array([0.0, 1.0, 2.0])))
    # logit 远超 exp 的上限（float64 约 709.8），结果仍然有限并且和 PyTorch 一致
    q, k, v = rand(1, 5, 8, seed=11, scale=30.0), rand(1, 5, 8, seed=12, scale=30.0), rand(1, 5, 8, seed=13)
    out = sdpa(q, k, v, causal_mask(5))
    assert np.isfinite(out).all()
    np.testing.assert_allclose(out, torch_sdpa(q, k, v, is_causal=True), rtol=1e-10, atol=1e-12)


def test_decoding_with_a_kv_cache_uses_a_bottom_right_aligned_mask():
    S, T, d = 9, 3, 8  # 缓存里一共 9 个 key，最后 3 个是这一步新算的 query
    q, k, v = rand(S, d, seed=14), rand(S, d, seed=15), rand(S, d, seed=16)
    full = sdpa(q, k, v, causal_mask(S))
    chunk = sdpa(q[-T:], k, v, causal_mask(T, S))
    np.testing.assert_allclose(chunk, full[-T:])
    assert causal_mask(1, S).all()  # 逐 token 解码：新 token 能看缓存里的全部 key
    # PyTorch 的 is_causal=True 按左上角对齐：T ≠ S 时和 KV cache 的语义不一样
    top_left = torch_sdpa(q[None, -T:], k[None], v[None], is_causal=True)[0]
    assert not np.allclose(top_left, full[-T:])
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/transformer/test_attention_basics.py`
Expected: 收集阶段报错 `ModuleNotFoundError: No module named 'attention_basics'`（`1 error`）。

- [ ] **Step 3: 实现**

`solutions/transformer/attention_basics.py`：

```python
"""缩放点积 attention（SDPA）+ causal mask + 数值稳定的 softmax，用 NumPy 写。"""

import numpy as np


# @region:main
def stable_softmax(x, axis=-1):
    # @step:1 数值稳定的 softmax：先减去每行的最大值
    # ⚠️ 不减最大值时，logit 超过约 88.7（FP32）或 11.1（FP16）`exp` 就溢出成 inf，inf / inf 得到 NaN
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def causal_mask(T, S=None):
    # @step:2 causal mask：形状 (T, S)，True 表示可以看
    S = T if S is None else S
    # ⚠️ T 个 query 是最后 T 个位置（带 KV cache 时 S > T），对角线要右移 S − T。PyTorch 的 `is_causal=True` 按左上角对齐，T ≠ S 时结果不一样
    return np.tril(np.ones((T, S), dtype=bool), k=S - T)  # @hl:mask


def attention_weights(q, k, mask=None):
    # @step:3 打分、缩放、mask，再 softmax
    # q: (..., T, d)；k: (..., S, d)；mask: (T, S) 的 bool，可广播
    d = q.shape[-1]
    # 💡 为什么除以 √d：q、k 各分量独立、零均值、单位方差时，q·k 的方差是 d
    scores = q @ np.swapaxes(k, -1, -2) / np.sqrt(d)  # (..., T, S) @hl:scale
    if mask is not None:
        # ⚠️ mask 要在 softmax 之前加（填 −∞）。softmax 之后再把权重置 0，每行的和就不是 1，分母里还混进了未来位置
        scores = np.where(mask, scores, -np.inf)  # @hl:mask
    return stable_softmax(scores)


def sdpa(q, k, v, mask=None):
    # @step:4 按权重对 V 求和
    return attention_weights(q, k, mask) @ v  # (..., T, d_v)
# @endregion
```

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm run test:py -- solutions/transformer`
Expected: `17 passed`（attention-variants 已有的 11 个 + 新的 6 个）。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只改一处，跑 `npm run test:py -- solutions/transformer/test_attention_basics.py`，看完改回来：

1. 去掉打分里的 `/ np.sqrt(d)`（保留 `# (..., T, S) @hl:scale` 注释）。Expected: `3 failed, 3 passed`（两个 `test_matches_pytorch_sdpa` 和 `test_logits_are_divided_by_sqrt_d`）。
2. 先 softmax 再 mask：把 `if mask is not None:` 那三行和 `return stable_softmax(scores)` 换成
   ```python
       w = stable_softmax(scores)
       return w if mask is None else np.where(mask, w, 0.0)
   ```
   Expected: `3 failed, 3 passed`（`test_matches_pytorch_sdpa[True]`、`test_every_row_sums_to_one_and_ignores_the_future`、`test_softmax_is_stable_for_huge_logits`）。
3. `e = np.exp(x - m)` 改成 `e = np.exp(x)`。Expected: `1 failed, 5 passed`（`test_softmax_is_stable_for_huge_logits`，还会有溢出的 RuntimeWarning）。
4. `k=S - T` 改成 `k=0`（左上角对齐）。Expected: `1 failed, 5 passed`（`test_decoding_with_a_kv_cache_uses_a_bottom_right_aligned_mask`）。

全部改回后再跑一次：`6 passed`。结果对不上时先按 Global Constraints 清掉 `__pycache__`。

- [ ] **Step 6: 登记缩写**

`src/data/glossary.ts`，在 `MLA` 条目之后插入 `SDPA`：

原文：

```ts
      desc: 'DeepSeek-V2 提出：把 K/V 压缩成低秩 latent 向量再缓存。',
      topic: 'attention-variants',
    },
```

改成：

```ts
      desc: 'DeepSeek-V2 提出：把 K/V 压缩成低秩 latent 向量再缓存。',
      topic: 'attention-variants',
    },
    {
      term: 'SDPA',
      full: 'Scaled Dot-Product Attention',
      zh: '缩放点积注意力',
      desc: 'softmax(QKᵀ/√d_k)·V：query 和 key 的点积除以 √d_k，softmax 成权重，再对 value 加权求和。PyTorch 里是 F.scaled_dot_product_attention。',
      topic: 'attention-basics',
    },
```

- [ ] **Step 7: 写 E2E（页面还没有，先不跑）**

`tests/e2e/attention-basics.spec.ts`：

```ts
import { expect, test } from '@playwright/test';
import { expectFiguresFit, hydrate, point } from './viz-helpers';

const URL = 'transformer/attention-basics/';

test('the SDPA explorer: the unscaled softmax saturates as d_k grows, the scaled one does not move', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const stage = fig.locator('.sdpax');
  const raw = (v: string) => fig.locator(`[data-sdpax="raw"] [data-v="${v}"]`);
  const scaled = (v: string) => fig.locator(`[data-sdpax="scaled"] [data-v="${v}"]`);
  // 初始 d_k = 64：两张 6 × 6 的 causal 热力图，各 21 个权重、15 个被 mask 的格子
  await expect(stage).toHaveAttribute('data-dk', '64');
  await expect(fig.locator('.viz-heat__cell:not(.viz-heat__cell--masked)')).toHaveCount(42);
  await expect(fig.locator('.viz-heat__cell--masked')).toHaveCount(30);
  await expect(raw('max')).toHaveText('0.964');
  await expect(raw('h')).toHaveText('0.114');
  await expect(scaled('max')).toHaveText('0.661');
  await expect(scaled('h')).toHaveText('0.833');

  const dk = fig.getByRole('slider', { name: 'head 维度 d_k' });
  await dk.focus();
  await dk.press('ArrowRight'); // d_k = 128
  await expect(dk).toHaveAttribute('aria-valuetext', '128');
  await expect(raw('max')).toHaveText('0.982');
  await expect(scaled('max')).toHaveText('0.661');
  await dk.press('Home'); // d_k = 1：缩放与不缩放相同
  await expect(stage).toHaveAttribute('data-dk', '1');
  await expect(raw('max')).toHaveText('0.661');
  await expect(raw('h')).toHaveText('0.833');
  await dk.press('End'); // d_k = 1024：几乎 one-hot
  await expect(raw('max')).toHaveText('1.000');
  expect(errors).toEqual([]);
});

test('the scaling line lights up the scaled weights, the mask lines light up the masked cells', async ({ page }, info) => {
  await page.goto(URL);
  await hydrate(page, 'figure.viz-explorable');
  const code = page.locator('figure.ac');
  await expect(code.locator('.ac__file')).toHaveText('solutions/transformer/attention_basics.py');
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  const scale = code.locator('.ac__ln[data-hl="scale"]');
  await scale.scrollIntoViewIfNeeded();
  // 这一行上面有 💡，按钮挂在行尾；点行首的代码，别点到按钮上
  await point(scale.locator('span').first(), info.project.name === 'mobile');
  await expect(page.locator('.sdpax [data-hl="scale"][data-hl-on]')).toHaveCount(21);
  await expect(page.locator('.sdpax .viz-heat__cell--masked[data-hl-on]')).toHaveCount(0);

  const mask = code.locator('.ac__ln[data-hl="mask"]').first();
  await mask.scrollIntoViewIfNeeded();
  await point(mask.locator('span').first(), info.project.name === 'mobile');
  await expect(page.locator('.sdpax .viz-heat__cell--masked[data-hl-on]')).toHaveCount(30);
  await expect(code.locator('.ac__ln[data-hl-on]')).toHaveCount(2);
  await expect(page.locator('.sdpax [data-hl="scale"][data-hl-on]')).toHaveCount(0);
});

test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});
```

- [ ] **Step 8: 写页面**

`src/content/topics/transformer/attention-basics.mdx`：

````mdx
---
title: SDPA 与 causal mask
module: transformer
order: 1
summary: 缩放点积 attention：q·k 除以 √d_k 再做 softmax；causal mask 在 softmax 之前把未来位置填成 −∞；softmax 先减去每行的最大值，防止溢出
keyPoints:
  - $\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\big(QK^\top/\sqrt{d_k}\big)\,V$：每个 query 给所有 key 打分，归一化成权重，再对 value 加权求和
  - 除以 $\sqrt{d_k}$：$q$、$k$ 各分量独立、零均值、单位方差时 $\mathrm{Var}(q\cdot k) = d_k$。不缩放时 $d_k$ 越大，softmax 越接近 one-hot，梯度越小
  - causal mask 要在 softmax **之前**把 $j > i$ 的 logit 填成 $-\infty$；带 KV cache 时 query 是最后 $T$ 个位置，mask 按右下角对齐
  - 数值稳定的 softmax 先减去每行的最大值：结果不变，$\exp$ 的输入都不大于 0，不会溢出
  - 计算量 $O(T^2 d)$，朴素实现要存 $T \times T$ 的权重矩阵；FlashAttention 用 online softmax 分块计算，不存这个矩阵
stats:
  - { value: "1/√d_k", label: "logit 的缩放（d_k 是每个 head 的维度）" }
  - { value: "−∞", label: "被 mask 的位置在 softmax 之前填入的值" }
  - { value: "O(T²)", label: "朴素实现里 attention 权重矩阵的显存" }
questions:
  - id: attn-basics-why-sqrt-dk
    type: 计算
    q: attention 为什么要除以 $\sqrt{d_k}$？不除会怎样？
    a: |
      **方差。** 设 $q, k \in \mathbb{R}^{d_k}$ 的各分量独立、零均值、单位方差，则

      $$\mathbb{E}[q\cdot k] = 0,\qquad \mathrm{Var}(q\cdot k) = \sum_{i=1}^{d_k}\mathbb{E}[q_i^2]\,\mathbb{E}[k_i^2] = d_k$$

      logit 的标准差是 $\sqrt{d_k}$，除以它之后方差回到 1，和 head 维度无关。

      **不除的后果。** softmax 的雅可比是 $\frac{\partial p_i}{\partial z_j} = p_i(\delta_{ij} - p_j)$，$p$ 越接近 one-hot，所有元素越接近 0。举个例子：$T = 4096$、$d_k = 128$，某个 key 的 logit 比其余 4095 个（都是 0）高 3 个标准差。

      - 缩放后它的 logit 是 3：$p = \frac{e^3}{e^3 + 4095} \approx 0.49\%$，$p(1-p) \approx 4.9\times10^{-3}$；
      - 不缩放时 logit 是 $3\sqrt{128} \approx 33.9$：$p \approx 1 - 7.4\times10^{-12}$，$p(1-p) \approx 7.4\times10^{-12}$，梯度小了约 6.5 亿倍。

      追问：

      - **为什么不是除以 $d_k$？** 初始化时 $q$、$k$ 近似独立，$q\cdot k$ 的尺度是 $\sqrt{d_k}$。训练后 $q$、$k$ 会相关，$q\cdot k$ 可能按 $d_k$ 增长，所以 μP 改用 $1/d_k$，让最优超参数能在不同宽度之间迁移。
      - **只能除在 logit 上吗？** 不一定。T5 不除 $\sqrt{d_k}$，把这个因子并进了 $W_Q$ 的初始化；效果一样，只是初始化要跟着改。
      - 原论文的动机：加性 attention 在 $d_k$ 大时比不缩放的点积 attention 好，作者猜测正是点积变大、softmax 饱和造成的。
  - id: attn-basics-causal-mask
    type: 概念
    q: causal mask 为什么必须在 softmax 之前加？用 $-\infty$ 还是一个很大的负数？带 KV cache 时 mask 怎么对齐？
    a: |
      **先 mask 再 softmax。** 在 logit 上把 $j > i$ 的位置填成 $-\infty$，$e^{-\infty} = 0$，未来位置的权重恰好是 0，剩下的权重加起来仍然是 1。如果先 softmax 再把未来位置置 0：每行的和不再是 1；更糟的是分母 $\sum_j e^{z_{ij}}$ 里已经混进了未来的 logit，位置 $i$ 的输出依赖未来的 token，训练时等于偷看答案。

      **$-\infty$ 还是大负数。**

      - $-\infty$ 最干净，但一整行都被 mask（比如 padding 出来的 query）时，$\max = -\infty$，$-\infty - (-\infty)$ 得到 NaN；
      - 很多实现用 `torch.finfo(dtype).min`。不要写死 $-10^9$：FP16 的最大值只有 65504，对 FP16 张量 `masked_fill(-1e9)` 会直接报溢出错误，先转成 FP16 的加性 mask 则变成 $-\infty$；
      - 全被 mask 的行，输出通常直接置 0 或在 loss 里忽略。

      **KV cache。** 一次算 $T$ 个新 query、缓存里一共 $S$ 个 key 时，这 $T$ 个 query 是最后 $T$ 个位置：第 $i$ 个 query 的绝对位置是 $S - T + i$，能看 $j \le S - T + i$ 的 key，也就是 mask 按**右下角**对齐（`tril(k = S - T)`）。逐 token 解码时 $T = 1$，新 token 能看全部缓存，mask 全是 True。

      追问：PyTorch 的 `F.scaled_dot_product_attention(is_causal=True)` 在 $T \ne S$ 时按**左上角**对齐，和 KV cache 的语义不一样，要用 `torch.nn.attention.bias.causal_lower_right`；flash-attn 从 2.1 起按右下角对齐。另外，`F.scaled_dot_product_attention` 的 bool mask 里 True 表示「可以看」，`nn.MultiheadAttention` 正好相反，True 表示「不能看」。
  - id: attn-basics-stable-softmax
    type: 概念
    q: softmax 为什么要先减去最大值？online softmax 是怎么分块计算的？
    a: |
      **减最大值。** $\mathrm{softmax}(z) = \mathrm{softmax}(z - c)$ 对任意常数 $c$ 成立。取 $c = \max_j z_j$ 之后，$\exp$ 的输入都不大于 0，不会上溢；最大的那一项是 $e^0 = 1$，分母至少是 1，也不会出现 $0/0$。

      不减的话，$e^{x}$ 在 $x$ 超过约 88.7（FP32，BF16 相同）、11.1（FP16）、709.8（64 位双精度）时就溢出成 inf，inf / inf 得到 NaN。混合精度训练里 softmax 一般在 FP32 里算。

      **online softmax。** 想不存整行 logit、分块算 softmax 加权和，就维护三个量：当前最大值 $m$、分母 $\ell = \sum_j e^{z_j - m}$、加权和 $o = \sum_j e^{z_j - m} v_j$。来了一个新块（块内最大值 $m_b$）：

      $$m' = \max(m, m_b),\quad \ell' = \ell\,e^{m - m'} + \sum_{j \in b} e^{z_j - m'},\quad o' = o\,e^{m - m'} + \sum_{j \in b} e^{z_j - m'}\,v_j$$

      全部处理完后输出 $o / \ell$，和一次性算的结果完全相同。

      FlashAttention 就是用这个递推，把 $Q$、$K$、$V$ 分块搬进 GPU 的片上缓存，不在显存里存 $T \times T$ 的权重矩阵；反向时再按块重算。它省的是显存和显存读写，浮点运算量并没有变少。
  - id: attn-basics-complexity
    type: 计算
    q: 隐藏维度 $d = 4096$、32 个 head、序列长度 $T = 32768$ 时，一层 attention 的计算量和朴素实现的显存各是多少？序列多长时 $T^2$ 项开始占主导？
    a: |
      **计算量**（一次乘加算 2 次浮点运算，batch 为 1）：

      - $Q$、$K$、$V$、$O$ 四个投影，每个 $2Td^2$，合计 $8Td^2$；
      - $QK^\top$ 和权重乘 $V$，每个 $2T^2 d$，合计 $4T^2 d$（与 head 数无关：$H$ 个 head、每个 $d/H$ 维）。

      $T^2$ 项超过投影的条件是 $4T^2 d > 8Td^2$，即 $T > 2d = 8192$。$T = 32768$ 时两者之比是 $T / 2d = 4$，attention 矩阵乘法是投影的 4 倍（不含 MLP）。causal mask 下有一半的块全被遮住，FlashAttention 会跳过它们，实际约省一半。

      **显存。** 每个 head 的权重矩阵是 $T^2 = 2^{30}$ 个数，BF16 每个 2 字节，就是 2 GiB；32 个 head 一层是 64 GiB，训练时还要存下来给反向用。FlashAttention 只存每行的 $m$ 和 $\ell$，额外显存是 $O(T)$。

      追问：推理时的 KV cache 是 $O(T)$ 而不是 $O(T^2)$，因为每步只有 1 个新 query；那时的瓶颈是读 KV cache 的显存带宽，见 MHA / MQA / GQA / MLA 一节。
  - id: attn-basics-multi-head
    type: 概念
    q: 为什么要用多头？多头比单头多花多少计算？
    a: |
      **几乎不多花。** $H$ 个 head、每个 $d_k = d/H$ 维：投影矩阵还是 4 个 $d \times d$，参数量 $4d^2$ 和单头一样；$QK^\top$ 和乘 $V$ 的总计算量也一样，只是拆成了 $H$ 个小的批量矩阵乘法。

      **为什么要拆。** 一个 head 对每个 query 只给出一个权重分布，输出是 value 的一个加权平均。多个 head 可以同时看不同的位置、用不同的子空间打分（比如一个看前一个 token、一个看相同的词），最后由 $W_O$ 合起来。

      追问：

      - **缩放用哪个维度？** 除以的是每个 head 的 $\sqrt{d_k}$，不是 $\sqrt{d}$。这是手写多头时常见的错误，结果不会报错，只是 softmax 偏平。
      - **head 越多越好吗？** 不是。$d_k$ 太小时，每个 head 的打分矩阵 $QK^\top$ 的秩不超过 $d_k$，表达能力受限（low-rank bottleneck）；也有工作发现训练好的模型在测试时可以删掉很多 head，有的层只留 1 个 head 效果也基本不降。
      - **K、V 也要 $H$ 份吗？** 不一定。GQA、MQA 让多个 query head 共享 K、V，省的是推理时的 KV cache。
  - id: attn-basics-sdpa-code
    type: 手撕
    q: 用 PyTorch 手写带 causal mask 的 SDPA，并说出最常见的几个 bug。
    a: |
      ```python
      def sdpa(q, k, v, causal=True):
          # q: (B, H, T, d_k)；k, v: (B, H, S, d_k)
          scores = q @ k.transpose(-2, -1) / q.shape[-1] ** 0.5  # (B, H, T, S)
          if causal:
              T, S = scores.shape[-2:]
              mask = torch.ones(T, S, dtype=torch.bool).tril(diagonal=S - T)
              scores = scores.masked_fill(~mask, float("-inf"))
          return scores.softmax(dim=-1) @ v
      ```

      常见的 bug：

      1. **除错维度**：除以 $\sqrt{d_\text{model}}$ 而不是每个 head 的 $\sqrt{d_k}$。
      2. **softmax 之后才 mask**，或者 mask 填 0 而不是 $-\infty$：每行的和不是 1，未来信息混进了分母。
      3. **softmax 的维度写错**：`dim=-2` 是对 query 归一化，每一列加起来是 1，形状不变，不会报错。
      4. **自己写 softmax 没减最大值**：logit 一大就出 NaN。
      5. **KV cache 下 mask 没右移**：$T \ne S$ 时用 `tril()` 或 `is_causal=True`（左上角对齐），新 token 看不到最近的几个 key。
      6. **mask 的语义弄反**：`F.scaled_dot_product_attention` 的 bool mask 里 True 是「可以看」，`nn.MultiheadAttention` 里 True 是「不能看」。

      本页「手撕」一节的 NumPy 实现和测试覆盖了 1、2、4、5。
related: [attention-variants, rope]
papers:
  - { title: "Attention Is All You Need", arxiv: "1706.03762", year: 2017 }
  - { title: "Online normalizer calculation for softmax", arxiv: "1805.02867", year: 2018 }
  - { title: "Are Sixteen Heads Really Better than One?", arxiv: "1905.10650", year: 2019 }
  - { title: "Low-Rank Bottleneck in Multi-head Attention Models", arxiv: "2002.07028", year: 2020 }
  - { title: "Self-attention Does Not Need O(n²) Memory", arxiv: "2112.05682", year: 2021 }
  - { title: "Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer", arxiv: "2203.03466", year: 2022 }
  - { title: "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness", arxiv: "2205.14135", year: 2022 }
reviewed: false
updated: 2026-12-15
---
import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import SdpaScaleExplorer from '@/components/viz/SdpaScaleExplorer';

## 直觉

attention 做的事可以拆成三步：每个 query 和所有 key 做点积，得到一行打分；softmax 把打分变成加起来等于 1 的权重；按权重对 value 求和。打分高的 key，它的 value 在输出里占的比重就大。

语言模型是从左往右生成的，位置 $i$ 只能看到位置 $0$ 到 $i$。所以训练时要用 **causal mask** 把每一行里「未来」的那些 key 遮住，让并行算出来的每个位置都和逐个生成时一样。

还有一个容易被忽略的细节：打分要先除以 $\sqrt{d_k}$。点积是 $d_k$ 项之和，维度越大数值越大，softmax 会被推到只剩一个 key 的极端。

<mark>SDPA 的三个要点：除以 $\sqrt{d_k}$ 控制 logit 的尺度，在 softmax 之前用 $-\infty$ 做 mask，softmax 先减最大值。</mark>

## 图示

<SdpaScaleExplorer client:visible />

两张图用的是同一组打分，行是 query、列是 key，颜色越深权重越大，灰色虚线格是 causal mask 遮住的未来位置。拖动 $d_k$：右图（除以 $\sqrt{d_k}$）不变；左图（不缩放）的 logit 是右图的 $\sqrt{d_k}$ 倍，很快就变成每行只有一个深色格。

- $d_k = 64$ 时，左图各行最大权重的平均是 0.964、平均熵 0.114 nat；右图是 0.661 和 0.833 nat。
- $d_k = 1024$ 时，左图每一行几乎都是 one-hot（平均最大权重 1.000）。这时梯度几乎传不回 $q$、$k$，见下一节的推导。

电脑上把鼠标移到「手撕」一节带琥珀色竖线的代码行上（手机上点一下），图里对应的格子会一起高亮：除以 $\sqrt{d_k}$ 那一行对应右图的权重，两行 mask 对应虚线格。

## 推导

**为什么是 $\sqrt{d_k}$。** 设 $q, k$ 的各分量独立、零均值、单位方差（初始化时大致如此）：

$$
\mathrm{Var}(q\cdot k) = \sum_{i=1}^{d_k}\mathrm{Var}(q_i k_i) = \sum_{i=1}^{d_k}\mathbb{E}[q_i^2]\,\mathbb{E}[k_i^2] = d_k
$$

所以 $q\cdot k$ 的标准差是 $\sqrt{d_k}$。除以 $\sqrt{d_k}$ 之后，logit 的方差是 1，和 head 维度无关。

**不缩放时梯度会消失。** 记 $p = \mathrm{softmax}(z)$，

$$
\frac{\partial p_i}{\partial z_j} = p_i(\delta_{ij} - p_j)
$$

$p$ 接近 one-hot 时，这个雅可比的每个元素都接近 0：$p_m \approx 1$ 的那一项是 $p_m(1-p_m) \approx 0$，其余项含有 $p_i \approx 0$。打分的梯度经过 softmax 传回去就没了，$W_Q$、$W_K$ 学不动。

**causal mask。** 把 $j > i$ 的 logit 设为 $-\infty$：

$$
p_{ij} = \frac{e^{z_{ij}}}{\sum_{j' \le i} e^{z_{ij'}}}\ (j \le i), \qquad p_{ij} = 0\ (j > i)
$$

**数值稳定。** 对任意常数 $c$，$\mathrm{softmax}(z) = \mathrm{softmax}(z - c)$。取 $c = \max_j z_j$，$\exp$ 的输入都不大于 0。

<Callout type="warn">
$d_k$ 是**每个 head** 的维度（$d_\text{model}/H$），不是模型的隐藏维度。除错了不会报错，只会让 softmax 偏平、效果悄悄变差。
</Callout>

## 手撕

用 NumPy 写 SDPA 的四步：数值稳定的 softmax、causal mask、打分 + 缩放 + mask、对 V 加权求和。测试（`solutions/transformer/test_attention_basics.py`）检查五件事：

- 有无 causal mask 时都和 PyTorch 的 `F.scaled_dot_product_attention` 一致；
- 打分除的正是 $\sqrt{d}$，缩放后 logit 的方差约为 1；
- 每行的权重加起来是 1，改未来 token 的 K、V 不影响前面的输出；
- logit 上千时结果仍然有限；
- 带 KV cache 时只算最后几个 query，结果和完整计算的最后几行相同，而左上角对齐的 mask 会算错。

带琥珀色竖线的行和上面的「图示」联动。⚠️ 是易错点，💡 是面试追问，点开看说明。

<AnnotatedCode src="transformer/attention_basics.py" region="main" />
````

- [ ] **Step 9: README**

（1）「联动高亮」那一条，各页用到的 key 的末尾：

原文：

```markdown
。高亮是全页的：同一页里不要用同一个 key 表示不同的东西。
```

改成：

```markdown
；attention-basics 的 `scale`（除以 √d_k 之后的权重）、`mask`（被 causal mask 遮住的格子）。高亮是全页的：同一页里不要用同一个 key 表示不同的东西。
```

（2）「手撕代码」一节，现有解法的列表：

原文：

```markdown
现有的 5 份：`transformer/attention_variants.py`（GQA，PyTorch）、
```

改成：

```markdown
现有的：`transformer/attention_variants.py`（GQA，PyTorch）、`transformer/attention_basics.py`（SDPA + causal mask，NumPy）、
```

- [ ] **Step 10: 构建并检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected: typecheck 退出码 0；Vitest `Tests  256 passed (256)`；pytest `60 passed`；`15 page(s) built`（新增 `/transformer/attention-basics/`）。构建失败并提示缩写没有登记时，对照 Step 6 和 Global Constraints 的缩写规则。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/attention-basics.spec.ts`
Expected: `6 passed`（desktop 和 mobile 各 3 个）。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected: 0 failed，`193 passed`、`11 skipped`（`samples.spec.ts` 自动覆盖了新页面：题数、论文数、徽标、相关链接）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 11: 人工看一遍**

`npm run preview`（4399 端口，只监听本机），打开 `http://localhost:4399/transformer/attention-basics/`：
- 1280 宽和 390 宽、亮色和暗色各看一次：两张 6 × 6 热力图并排不挤；被 mask 的虚线格和权重很小的格子分得清（暗色下虚线是主要区别）；读数不换行或换行后仍可读。
- 拖动滑块：右图不变，左图越来越接近每行一个深色格；$d_k = 1$ 时两图相同。
- 鼠标移到 `scores = …` 那一行，右图 21 个格子高亮、其余变淡；移到 `np.tril` 那一行，两张图的虚线格一起高亮。
- 「自测」模式下答案折叠、代码按 4 步揭示；TL;DR 的「本页缩写」里有 SDPA、KV、FP32、FP16、BF16、GPU、MLP、MHA、MQA、GQA、MLA 等，点开有全称。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 12: 提交**

```bash
git add solutions/transformer/attention_basics.py solutions/transformer/test_attention_basics.py src/data/glossary.ts src/content/topics/transformer/attention-basics.mdx tests/e2e/attention-basics.spec.ts README.md
git commit -m "feat: attention-basics topic with an SDPA solution, tests and E2E"
```

---
### Task 4: QK-norm 权重柱（`QkNormExplorer`）

**推荐模型：** cheap（代码完整，照抄）

**Files:**
- Create: `src/lib/qk-norm-demo.ts`、`tests/unit/qk-norm-demo.test.ts`
- Create: `src/components/viz/QkNormExplorer.tsx`、`tests/unit/qk-norm-figure.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加一节）
- Modify: `README.md`

**Interfaces:**
- Consumes：Task 1 的 `softmax`、`entropy`（`../../lib/attention`）；已有的 `Board`、`Explorable`。
- Produces（Task 5 用）：
  - `src/lib/qk-norm-demo.ts`：`QK_D = 64`、`QK_COS`（8 个余弦）、`plainLogits(normProduct)`、`qkNormLogits()`、`QkRow { weights; entropy; max; maxLogit }`、`qkDemo(normProduct): { plain; normed }`（`normProduct <= 0` 抛错）、`QX`。
  - `QkNormBars`（具名导出，props `{ normProduct: number }`）：`div.qkx[data-np]`；`g.qkx__row.qkx__row--plain` 和 `--norm`，各 8 个 `rect.qkx__bar[data-j][data-w]`，下排的带 `data-hl="norm"`；读数 `p[data-qkx="plain"|"norm"]` 里的 `b[data-v="h"|"max"|"logit"]`。
  - `QkNormExplorer`（默认导出，无 props）：一个滑块，label `‖q‖·‖k‖`，取值是指数 3–10（初始 6），显示 `2^e`（初始 `64`）。MDX 里写 `<QkNormExplorer client:visible />`。注意 SVG 的 `aria-label` 也含 `‖q‖·‖k‖`，E2E 要用 `getByRole('slider', { name: '‖q‖·‖k‖' })`，不能用 `getByLabel`。

- [ ] **Step 1: 写数据的失败测试**

`tests/unit/qk-norm-demo.test.ts`：

```ts
import { describe, expect, it } from 'vitest';
import { plainLogits, QK_COS, QK_D, qkDemo, qkNormLogits, QX } from '../../src/lib/qk-norm-demo';

describe('qkDemo', () => {
  it('matches QK-norm exactly when ‖q‖·‖k‖ = d (what standard init gives)', () => {
    plainLogits(QK_D).forEach((x, j) => expect(x).toBeCloseTo(qkNormLogits()[j], 12));
    expect(qkDemo(QK_D).plain.entropy).toBeCloseTo(qkDemo(QK_D).normed.entropy, 12);
  });
  it('collapses the plain softmax as the norms grow, while QK-norm does not move', () => {
    const ns = [8, 16, 32, 64, 128, 256, 512, 1024];
    for (let i = 1; i < ns.length; i++) {
      expect(qkDemo(ns[i]).plain.entropy).toBeLessThan(qkDemo(ns[i - 1]).plain.entropy);
      expect(qkDemo(ns[i]).normed).toEqual(qkDemo(ns[0]).normed);
    }
    expect(qkDemo(8).plain.entropy).toBeLessThan(Math.log(QK_COS.length));
  });
  it('bounds the QK-norm logits by √d', () => {
    for (const x of qkNormLogits()) expect(Math.abs(x)).toBeLessThanOrEqual(Math.sqrt(QK_D));
  });
  it('gives the numbers quoted on the qk-norm page', () => {
    const at64 = qkDemo(64);
    expect([at64.normed.entropy.toFixed(3), at64.normed.max.toFixed(3), at64.normed.maxLogit.toFixed(2)]).toEqual(['1.406', '0.533', '2.40']);
    const at128 = qkDemo(128).plain;
    expect([at128.entropy.toFixed(3), at128.max.toFixed(3), at128.maxLogit.toFixed(2)]).toEqual(['0.629', '0.825', '4.80']);
    const at1024 = qkDemo(1024).plain;
    expect([at1024.entropy.toFixed(3), at1024.max.toFixed(3), at1024.maxLogit.toFixed(2)]).toEqual(['0.000', '1.000', '38.40']);
    const at8 = qkDemo(8).plain;
    expect([at8.entropy.toFixed(3), at8.max.toFixed(3), at8.maxLogit.toFixed(2)]).toEqual(['2.066', '0.163', '0.30']);
  });
  it('rejects a non-positive norm product', () => {
    expect(() => qkDemo(0)).toThrow('normProduct must be positive');
  });
  it('fits 8 bars per row inside the board', () => {
    expect(QX.X0 + (QK_COS.length - 1) * QX.STEP + QX.BAR).toBeLessThanOrEqual(QX.W);
    expect(QX.BASE1 - QX.MAXH).toBeGreaterThan(0);
    expect(QX.BASE1).toBeLessThan(QX.BASE2 - QX.MAXH);
    expect(QX.BASE2).toBeLessThan(QX.H - 12);
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/qk-norm-demo.test.ts`
Expected: FAIL，报错找不到 `../../src/lib/qk-norm-demo`。

- [ ] **Step 3: 实现数据**

`src/lib/qk-norm-demo.ts`：

```ts
import { entropy, softmax } from './attention';

/** qk-norm「图示」的玩具设定：head 维度 d = 64，一个 query 和 8 个 key */
export const QK_D = 64;

/** 8 个 key 和 query 的夹角余弦 cos θ_j（高维里随机方向的余弦一般在 ±1/√d ≈ ±0.125 附近） */
export const QK_COS = [0.04, 0.3, -0.15, 0.1, -0.22, 0.18, -0.02, -0.08];

/** 标准 attention：logit_j = ‖q‖‖k‖ cos θ_j / √d */
export function plainLogits(normProduct: number): number[] {
  return QK_COS.map((c) => (normProduct * c) / Math.sqrt(QK_D));
}

/** QK-norm（不带可学习 scale 的 RMSNorm）：‖q‖ = ‖k‖ = √d，logit_j = √d · cos θ_j，和 ‖q‖‖k‖ 无关 */
export function qkNormLogits(): number[] {
  return QK_COS.map((c) => Math.sqrt(QK_D) * c);
}

export interface QkRow {
  weights: number[];
  /** softmax 的熵（nat），上限 ln 8 ≈ 2.079 */
  entropy: number;
  max: number;
  maxLogit: number;
}

function row(logits: number[]): QkRow {
  const weights = softmax(logits);
  return { weights, entropy: entropy(weights), max: Math.max(...weights), maxLogit: Math.max(...logits) };
}

/** ‖q‖·‖k‖ = normProduct 时，标准 attention 和 QK-norm 的权重分布 */
export function qkDemo(normProduct: number): { plain: QkRow; normed: QkRow } {
  if (!(normProduct > 0)) throw new Error(`qkDemo: normProduct must be positive, got ${normProduct}`);
  return { plain: row(plainLogits(normProduct)), normed: row(qkNormLogits()) };
}

/** 图的几何（SVG 坐标）：宽、高、柱子的起点 x、间距、宽度、满格高度、两行柱子的底边 y */
export const QX = { W: 300, H: 148, X0: 58, STEP: 30, BAR: 18, MAXH: 46, BASE1: 58, BASE2: 128 } as const;
```

`QX.STEP = 30`：余弦标签最长是 5 个字符（`-0.15`），间距再小，手机上相邻的标签会连在一起。

- [ ] **Step 4: 跑测试，确认通过**

Run: `npx vitest run tests/unit/qk-norm-demo.test.ts`
Expected: PASS，6 个测试。

- [ ] **Step 5: 写组件的失败测试**

`tests/unit/qk-norm-figure.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import QkNormExplorer, { QkNormBars } from '../../src/components/viz/QkNormExplorer';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('QkNormBars', () => {
  it('draws 8 bars for standard attention and 8 linked bars for QK-norm', () => {
    const out = renderToStaticMarkup(<QkNormBars normProduct={128} />);
    expect(out).toContain('aria-label="‖q‖·‖k‖ = 128 时，标准 attention 和 QK-norm 对 8 个 key 的权重"');
    expect(count(out, /class="qkx__bar"/g)).toBe(16);
    expect(count(out, /data-hl="norm"/g)).toBe(8);
    expect(out).toContain('<g class="qkx__row qkx__row--norm">');
    expect(out).toContain('>cos θ</text>');
  });
  it('reports entropy, max weight and max logit for both rows', () => {
    const out = renderToStaticMarkup(<QkNormBars normProduct={128} />);
    expect(out).toContain('标准：熵 <b data-v="h">0.629</b> nat · 最大权重 <b data-v="max">0.825</b> · 最大 logit <b data-v="logit">4.80</b>');
    expect(out).toContain('QK-norm：熵 <b data-v="h">1.406</b> nat · 最大权重 <b data-v="max">0.533</b> · 最大 logit <b data-v="logit">2.40</b>（上限 √d = 8）');
  });
});

describe('QkNormExplorer', () => {
  it('starts at ‖q‖·‖k‖ = 64, where both rows are the same', () => {
    const out = renderToStaticMarkup(<QkNormExplorer />);
    expect(out).toContain('<div class="qkx" data-np="64">');
    expect(out).toContain('aria-valuetext="64"');
    expect(count(out, /熵 <b data-v="h">1.406<\/b>/g)).toBe(2);
  });
});
```

- [ ] **Step 6: 跑测试，确认失败**

Run: `npx vitest run tests/unit/qk-norm-figure.test.tsx`
Expected: FAIL，报错找不到 `../../src/components/viz/QkNormExplorer`。

- [ ] **Step 7: 实现组件并加样式**

`src/components/viz/QkNormExplorer.tsx`：

```tsx
import { QK_COS, QK_D, qkDemo, QX, type QkRow } from '../../lib/qk-norm-demo';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

const ROWS = [
  { key: 'plain', name: '标准', base: QX.BASE1 },
  { key: 'norm', name: 'QK-norm', base: QX.BASE2 },
] as const;

function Readout({ name, k, r, note }: { name: string; k: string; r: QkRow; note?: string }) {
  return (
    <p data-qkx={k}>
      {name}：熵 <b data-v="h">{r.entropy.toFixed(3)}</b> nat · 最大权重 <b data-v="max">{r.max.toFixed(3)}</b> · 最大 logit <b data-v="logit">{r.maxLogit.toFixed(2)}</b>
      {note}
    </p>
  );
}

interface Props {
  /** query 和 key 的范数之积 ‖q‖·‖k‖ */
  normProduct: number;
}

/**
 * 一个 query 对 8 个 key 的 attention 权重（柱高）：上排是标准 attention，下排是 QK-norm。
 * 两排的夹角余弦完全相同，只有 logit 的尺度不同。联动 key：norm（QK-norm 那一排柱子）。
 */
export function QkNormBars({ normProduct }: Props) {
  const d = qkDemo(normProduct);
  const rows = { plain: d.plain, norm: d.normed };
  return (
    <div className="qkx" data-np={normProduct}>
      <Board width={QX.W} height={QX.H} label={`‖q‖·‖k‖ = ${normProduct} 时，标准 attention 和 QK-norm 对 8 个 key 的权重`}>
        {ROWS.map((row) => (
          <g key={row.key} className={`qkx__row qkx__row--${row.key}`}>
            <text className="qkx__name" x={QX.X0 - 10} y={row.base - QX.MAXH / 2} textAnchor="end" dominantBaseline="central">
              {row.name}
            </text>
            <line className="qkx__axis" x1={QX.X0 - 4} y1={row.base} x2={QX.X0 + QX.STEP * QK_COS.length - QX.STEP + QX.BAR + 4} y2={row.base} />
            {rows[row.key].weights.map((w, j) => {
              const h = Number((w * QX.MAXH).toFixed(2));
              return (
                <rect
                  key={j}
                  className="qkx__bar"
                  data-j={j}
                  data-w={Number(w.toFixed(3))}
                  x={QX.X0 + j * QX.STEP}
                  y={Number((row.base - h).toFixed(2))}
                  width={QX.BAR}
                  height={h}
                  data-hl={row.key === 'norm' ? 'norm' : undefined}
                />
              );
            })}
          </g>
        ))}
        {QK_COS.map((c, j) => (
          <text key={j} className="qkx__cos" x={QX.X0 + j * QX.STEP + QX.BAR / 2} y={QX.H - 4} textAnchor="middle">
            {c}
          </text>
        ))}
        <text className="qkx__cos" x={QX.X0 - 10} y={QX.H - 4} textAnchor="end">
          cos θ
        </text>
      </Board>
      <div className="qkx__read mono">
        <Readout name="标准" k="plain" r={d.plain} />
        <Readout name="QK-norm" k="norm" r={d.normed} note={`（上限 √d = ${Math.sqrt(QK_D)}）`} />
      </div>
    </div>
  );
}

/** 拖动 ‖q‖·‖k‖，看标准 attention 的熵怎么塌缩，而 QK-norm 不受影响（qk-norm 页「图示」） */
export default function QkNormExplorer() {
  return (
    <Explorable
      label="QK-norm：拖动 query 和 key 的范数之积，比较标准 attention 和 QK-norm 的 softmax 熵与最大权重"
      params={[{ key: 'e', label: '‖q‖·‖k‖', min: 3, max: 10, initial: 6, format: (v) => String(2 ** v) }]}
    >
      {({ e }) => (
        <>
          <QkNormBars normProduct={2 ** e} />
          <p className="qkx__note">
            玩具设定：head 维度 d = 64，8 个 key 和 query 的夹角余弦固定（图下方的数）。标准 attention 的 logit 是 ‖q‖‖k‖ cos θ / √d；QK-norm 先把 q、k 各自做 RMSNorm（不带可学习的 scale），‖q‖ = ‖k‖ = √d，logit 就固定成 √d · cos θ。初始化时 ‖q‖‖k‖ ≈ d = 64，两排完全一样。
          </p>
        </>
      )}
    </Explorable>
  );
}
```

在 `src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- qk-norm：标准 attention 和 QK-norm 的权重柱（QkNormExplorer） ---------- */
.qkx .viz-svg { max-width: 440px; margin-inline: auto; }
.qkx__bar { fill: var(--viz-muted); }
.qkx__row--norm .qkx__bar { fill: var(--accent); }
.qkx__axis { stroke: var(--border); stroke-width: 1; }
.viz-svg .qkx__name { font-size: 10px; font-weight: 600; }
.viz-svg .qkx__cos { font-size: 9px; fill: var(--text-2); }
.qkx__read { margin: 10px 0 0; font-size: 0.82rem; line-height: 1.7; }
.qkx__read p { margin: 0; }
.qkx__read b { color: var(--accent); }
.qkx__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

- [ ] **Step 8: 跑测试，确认通过**

Run: `npx vitest run tests/unit/qk-norm-figure.test.tsx`
Expected: PASS，3 个测试。

- [ ] **Step 9: README**

「组件」一节，在主色方块那一条的前面插入一条（`SdpaScaleExplorer` 那一条之后）：

原文：

```markdown
  - 主色方块（`tone="accent"` 的 `Block`）上的文字由
```

改成：

```markdown
  - `QkNormExplorer`（qk-norm）：Explorable，拖动 ‖q‖·‖k‖；画图的是 `QkNormBars`（`normProduct`），标准 attention 和 QK-norm 对 8 个 key 的权重柱，数据在 `src/lib/qk-norm-demo.ts`。
  - 主色方块（`tone="accent"` 的 `Block`）上的文字由
```

- [ ] **Step 10: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run build`
Expected: typecheck 退出码 0；Vitest `Tests  265 passed (265)`；`15 page(s) built`。

- [ ] **Step 11: 提交**

```bash
git add src/lib/qk-norm-demo.ts tests/unit/qk-norm-demo.test.ts src/components/viz/QkNormExplorer.tsx tests/unit/qk-norm-figure.test.tsx src/styles/viz.css README.md
git commit -m "feat: QK-norm explorer comparing softmax entropy"
```

---
### Task 5: qk-norm 知识点（SDPA 的 `qk_norm` 开关 + 页面 + E2E）

**推荐模型：** cheap（内容完整，照抄）

**Files:**
- Modify: `solutions/transformer/attention_basics.py`、`solutions/transformer/test_attention_basics.py`（整文件替换）
- Modify: `src/data/glossary.ts`（加 `QK`、`RMS`）
- Create: `src/content/topics/transformer/qk-norm.mdx`
- Modify: `src/content/topics/transformer/attention-basics.mdx`（`related` 和「手撕」里的一句话）
- Create: `tests/e2e/qk-norm.spec.ts`
- Modify: `README.md`

**Interfaces:**
- Consumes：Task 4 的 `QkNormExplorer`（`@/components/viz/QkNormExplorer`）；Task 3 的 `attention_basics.py`。
- Produces：
  - `attention_weights(q, k, mask=None, qk_norm=False)`、`sdpa(q, k, v, mask=None, qk_norm=False)`（默认行为不变）；新 region `qknorm`：`rms_norm(x, weight=None, eps=1e-6)`（沿最后一维），`@hl:norm` 1 行，1 个 ⚠️、1 个 💡。region `main` 多 1 个 💡，`@hl` 不变（Task 3 的 E2E 仍然成立）。
  - 页面 `/transformer/qk-norm/`，5 道题：`qk-norm-logit-growth`（概念）、`qk-norm-bound`（计算）、`qk-norm-placement`（概念）、`qk-norm-vs-capping`（对比）、`qk-norm-cost`（开放）；11 篇 arXiv 论文；`related: [attention-basics, attention-variants]`（Task 7 再加 gated-attention）。没有手撕题，但有 `## 手撕` 一节，所以算「含手撕」。
  - 缩写 `QK`（`topic: 'qk-norm'`）、`RMS`（无 topic）。

- [ ] **Step 1: 写失败的 pytest**

`solutions/transformer/test_attention_basics.py` 整文件替换为下面的内容（前 6 个测试不变，import 多了 `rms_norm`，末尾加 3 个测试）：

```python
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from attention_basics import attention_weights, causal_mask, rms_norm, sdpa, stable_softmax


def rand(*shape, seed=0, scale=1.0):
    return np.random.default_rng(seed).standard_normal(shape) * scale


def torch_sdpa(q, k, v, **kw):
    t = lambda a: torch.from_numpy(a)
    return F.scaled_dot_product_attention(t(q), t(k), t(v), **kw).numpy()


@pytest.mark.parametrize("causal", [False, True])
def test_matches_pytorch_sdpa(causal):
    B, H, T, d = 2, 3, 7, 16
    q, k, v = rand(B, H, T, d, seed=1), rand(B, H, T, d, seed=2), rand(B, H, T, d, seed=3)
    mask = causal_mask(T) if causal else None
    np.testing.assert_allclose(sdpa(q, k, v, mask), torch_sdpa(q, k, v, is_causal=causal), rtol=1e-10, atol=1e-12)


def test_logits_are_divided_by_sqrt_d():
    # q、k 各分量独立标准正态：q·k 的方差约为 d，除以 √d 之后约为 1，和 d 无关
    for d in (16, 256, 1024):
        q, k = rand(4000, d, seed=d), rand(4000, d, seed=d + 1)
        raw = np.sum(q * k, axis=-1)
        assert np.var(raw) == pytest.approx(d, rel=0.1)
        assert np.var(raw / np.sqrt(d)) == pytest.approx(1.0, rel=0.1)
    # 实现里用的正是 q·k / √d：两个 key 的权重之比等于 exp((q·k₁ − q·k₂) / √d)
    d = 64
    q, k = rand(1, d, seed=9), rand(2, d, seed=10)
    w = attention_weights(q, k)[0]
    assert w[0] / w[1] == pytest.approx(np.exp((q[0] @ k[0] - q[0] @ k[1]) / np.sqrt(d)))


def test_every_row_sums_to_one_and_ignores_the_future():
    T, d = 6, 8
    q, k, v = rand(T, d, seed=4), rand(T, d, seed=5), rand(T, d, seed=6)
    w = attention_weights(q, k, causal_mask(T))
    np.testing.assert_allclose(w.sum(axis=-1), np.ones(T))
    assert np.all(w[np.triu_indices(T, k=1)] == 0)
    # 改未来 token 的 k、v，前面位置的输出不变
    k2, v2 = k.copy(), v.copy()
    k2[-1] += 50.0
    v2[-1] += 50.0
    np.testing.assert_allclose(sdpa(q, k2, v2, causal_mask(T))[:-1], sdpa(q, k, v, causal_mask(T))[:-1])


def test_softmax_is_stable_for_huge_logits():
    np.testing.assert_allclose(stable_softmax(np.array([1000.0, 1001.0, 1002.0])), stable_softmax(np.array([0.0, 1.0, 2.0])))
    # logit 远超 exp 的上限（float64 约 709.8），结果仍然有限并且和 PyTorch 一致
    q, k, v = rand(1, 5, 8, seed=11, scale=30.0), rand(1, 5, 8, seed=12, scale=30.0), rand(1, 5, 8, seed=13)
    out = sdpa(q, k, v, causal_mask(5))
    assert np.isfinite(out).all()
    np.testing.assert_allclose(out, torch_sdpa(q, k, v, is_causal=True), rtol=1e-10, atol=1e-12)


def test_decoding_with_a_kv_cache_uses_a_bottom_right_aligned_mask():
    S, T, d = 9, 3, 8  # 缓存里一共 9 个 key，最后 3 个是这一步新算的 query
    q, k, v = rand(S, d, seed=14), rand(S, d, seed=15), rand(S, d, seed=16)
    full = sdpa(q, k, v, causal_mask(S))
    chunk = sdpa(q[-T:], k, v, causal_mask(T, S))
    np.testing.assert_allclose(chunk, full[-T:])
    assert causal_mask(1, S).all()  # 逐 token 解码：新 token 能看缓存里的全部 key
    # PyTorch 的 is_causal=True 按左上角对齐：T ≠ S 时和 KV cache 的语义不一样
    top_left = torch_sdpa(q[None, -T:], k[None], v[None], is_causal=True)[0]
    assert not np.allclose(top_left, full[-T:])


def test_rms_norm_matches_pytorch():
    x, w = rand(3, 5, 16, seed=17), rand(16, seed=18)
    t = torch.from_numpy
    np.testing.assert_allclose(rms_norm(x, w), F.rms_norm(t(x), (16,), t(w), eps=1e-6).numpy(), rtol=1e-10, atol=1e-12)
    # 不带 scale 时每个向量的 RMS 是 1，于是 |q·k| / √d ≤ √d
    q, k = rms_norm(rand(50, 16, seed=19, scale=100.0)), rms_norm(rand(50, 16, seed=20, scale=100.0))
    np.testing.assert_allclose(np.sqrt(np.mean(q * q, axis=-1)), np.ones(50), rtol=1e-6)
    assert np.abs(q @ k.T / np.sqrt(16)).max() <= np.sqrt(16)


def test_qk_norm_ignores_how_long_each_q_and_k_is():
    T, d = 6, 16
    q, k, v = rand(T, d, seed=21), rand(T, d, seed=22), rand(T, d, seed=23)
    # 每个 token 的 q、k 乘上不同的倍数：QK-norm 之后 attention 不变（只差 ε 带来的微小误差），不加 QK-norm 就变了
    cq = np.array([1.0, 30.0, 0.5, 7.0, 2.0, 100.0])[:, None]
    ck = np.array([0.5, 1.0, 50.0, 3.0, 4.0, 8.0])[:, None]
    mask = causal_mask(T)
    np.testing.assert_allclose(sdpa(q * cq, k * ck, v, mask, qk_norm=True), sdpa(q, k, v, mask, qk_norm=True), rtol=1e-4, atol=1e-6)
    assert not np.allclose(sdpa(q * cq, k * ck, v, mask), sdpa(q, k, v, mask))


def test_qk_norm_is_off_by_default():
    q, k, v = rand(4, 8, seed=24, scale=5.0), rand(4, 8, seed=25, scale=5.0), rand(4, 8, seed=26)
    np.testing.assert_allclose(sdpa(q, k, v), torch_sdpa(q, k, v), rtol=1e-10, atol=1e-12)
    assert not np.allclose(sdpa(q, k, v, qk_norm=True), sdpa(q, k, v))
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/transformer/test_attention_basics.py`
Expected: 收集阶段报错 `ImportError: cannot import name 'rms_norm' from 'attention_basics'`（`1 error`）。

- [ ] **Step 3: 实现**

`solutions/transformer/attention_basics.py` 整文件替换为：

```python
"""缩放点积 attention（SDPA）+ causal mask + 数值稳定的 softmax，用 NumPy 写。"""

import numpy as np


# @region:main
def stable_softmax(x, axis=-1):
    # @step:1 数值稳定的 softmax：先减去每行的最大值
    # ⚠️ 不减最大值时，logit 超过约 88.7（FP32）或 11.1（FP16）`exp` 就溢出成 inf，inf / inf 得到 NaN
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def causal_mask(T, S=None):
    # @step:2 causal mask：形状 (T, S)，True 表示可以看
    S = T if S is None else S
    # ⚠️ T 个 query 是最后 T 个位置（带 KV cache 时 S > T），对角线要右移 S − T。PyTorch 的 `is_causal=True` 按左上角对齐，T ≠ S 时结果不一样
    return np.tril(np.ones((T, S), dtype=bool), k=S - T)  # @hl:mask


def attention_weights(q, k, mask=None, qk_norm=False):
    # @step:3 打分、缩放、mask，再 softmax
    # q: (..., T, d)；k: (..., S, d)；mask: (T, S) 的 bool，可广播
    d = q.shape[-1]
    if qk_norm:
        # 💡 QK-norm（见 qk-norm 页）：每个 head 的 q、k 各做一次 RMSNorm，放在 RoPE 之前；之后 |q·k| / √d 不超过 √d
        q, k = rms_norm(q), rms_norm(k)
    # 💡 为什么除以 √d：q、k 各分量独立、零均值、单位方差时，q·k 的方差是 d
    scores = q @ np.swapaxes(k, -1, -2) / np.sqrt(d)  # (..., T, S) @hl:scale
    if mask is not None:
        # ⚠️ mask 要在 softmax 之前加（填 −∞）。softmax 之后再把权重置 0，每行的和就不是 1，分母里还混进了未来位置
        scores = np.where(mask, scores, -np.inf)  # @hl:mask
    return stable_softmax(scores)


def sdpa(q, k, v, mask=None, qk_norm=False):
    # @step:4 按权重对 V 求和
    return attention_weights(q, k, mask, qk_norm) @ v  # (..., T, d_v)
# @endregion


# @region:qknorm
def rms_norm(x, weight=None, eps=1e-6):
    # 沿最后一维（head 维度）做 RMSNorm：除以 √(mean(x²) + ε)，每个向量的 RMS 变成 1，长度变成 √d
    # ⚠️ 对每个 token 的 q（或 k）沿 head 维度各自归一化。沿序列方向（token 维度）做，前面位置的 q 就依赖后面的 token，破坏 causal
    x = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)  # @hl:norm
    # 💡 可学习的逐维 scale（形状 (d,)）：不带它时 |q·k| / √d ≤ √d；带上它，attention 的温度变成一个显式的、可学习的参数
    return x if weight is None else x * weight
# @endregion
```

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm run test:py -- solutions/transformer`
Expected: `20 passed`（11 + 9）。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只改一处，跑 `npm run test:py -- solutions/transformer/test_attention_basics.py`，看完改回来：

1. RMSNorm 写成 L2 归一化：`x = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)` 改成 `x = x / np.linalg.norm(x, axis=-1, keepdims=True)`（保留行尾的 `# @hl:norm`）。Expected: `1 failed, 8 passed`（`test_rms_norm_matches_pytorch`；L2 归一化同样和长度无关，所以只有和 PyTorch 对比的测试抓得到）。
2. 沿序列方向归一化：同一行的 `axis=-1` 改成 `axis=-2`。Expected: `2 failed, 7 passed`（`test_rms_norm_matches_pytorch`、`test_qk_norm_ignores_how_long_each_q_and_k_is`）。
3. 去掉打分里的 `/ np.sqrt(d)`。Expected: `4 failed, 5 passed`（Task 3 的那 3 个，加上 `test_qk_norm_is_off_by_default`）。

全部改回后再跑一次：`9 passed`。

`test_qk_norm_ignores_how_long_each_q_and_k_is` 的倍数和容差是算过的：$\varepsilon = 10^{-6}$ 加在 $\mathrm{mean}(x^2)$ 上，倍数为 $c$ 时 $\mathrm{mean}(x^2) \approx c^2$，归一化结果有约 $\varepsilon / (2c^2)$ 的相对误差。$c = 0.01$ 时约 0.5%，测试会失败；所以倍数都不小于 0.5（误差约 $2\times10^{-6}$），容差取 `rtol=1e-4`。不要改这两组倍数。

- [ ] **Step 6: 登记缩写**

`src/data/glossary.ts`，在 `SDPA` 条目之后插入 `QK` 和 `RMS`：

原文：

```ts
    {
      term: 'SDPA',
      full: 'Scaled Dot-Product Attention',
      zh: '缩放点积注意力',
      desc: 'softmax(QKᵀ/√d_k)·V：query 和 key 的点积除以 √d_k，softmax 成权重，再对 value 加权求和。PyTorch 里是 F.scaled_dot_product_attention。',
      topic: 'attention-basics',
    },
```

改成：

```ts
    {
      term: 'SDPA',
      full: 'Scaled Dot-Product Attention',
      zh: '缩放点积注意力',
      desc: 'softmax(QKᵀ/√d_k)·V：query 和 key 的点积除以 √d_k，softmax 成权重，再对 value 加权求和。PyTorch 里是 F.scaled_dot_product_attention。',
      topic: 'attention-basics',
    },
    {
      term: 'QK',
      full: 'Query–Key',
      zh: 'query 与 key',
      desc: '注意力里的 query 和 key。QK-norm 指打分之前对每个 head 的 q、k 分别做归一化；QK-Clip 指最大 logit 超过阈值时按比例缩小 W_Q、W_K。',
      topic: 'qk-norm',
    },
    {
      term: 'RMS',
      full: 'Root Mean Square',
      zh: '均方根',
      desc: '√(mean(x²))：各分量平方的平均再开方。RMSNorm 只除以 RMS、再乘可学习的 scale，不减均值。',
    },
```

- [ ] **Step 7: 写 E2E（页面还没有，先不跑）**

`tests/e2e/qk-norm.spec.ts`：

```ts
import { expect, test } from '@playwright/test';
import { expectFiguresFit, hydrate, point } from './viz-helpers';

const URL = 'transformer/qk-norm/';

test('the QK-norm explorer: standard attention collapses as the norms grow, QK-norm does not move', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const plain = (v: string) => fig.locator(`[data-qkx="plain"] [data-v="${v}"]`);
  const norm = (v: string) => fig.locator(`[data-qkx="norm"] [data-v="${v}"]`);
  // 初始 ‖q‖·‖k‖ = 64 = d：两排完全一样
  await expect(fig.locator('.qkx')).toHaveAttribute('data-np', '64');
  await expect(fig.locator('.qkx__bar')).toHaveCount(16);
  await expect(fig.locator('.qkx__row--norm .qkx__bar[data-hl="norm"]')).toHaveCount(8);
  await expect(plain('h')).toHaveText('1.406');
  await expect(norm('h')).toHaveText('1.406');

  const np = fig.getByRole('slider', { name: '‖q‖·‖k‖' });
  await np.focus();
  await np.press('ArrowRight'); // 128
  await expect(np).toHaveAttribute('aria-valuetext', '128');
  await expect(plain('h')).toHaveText('0.629');
  await expect(plain('max')).toHaveText('0.825');
  await expect(norm('h')).toHaveText('1.406');
  await np.press('End'); // 1024：几乎 one-hot
  await expect(plain('h')).toHaveText('0.000');
  await expect(plain('logit')).toHaveText('38.40');
  await expect(norm('logit')).toHaveText('2.40');
  await np.press('Home'); // 8：比 QK-norm 还平
  await expect(plain('h')).toHaveText('2.066');
  expect(errors).toEqual([]);
});

test('the RMSNorm line lights up the QK-norm bars', async ({ page }, info) => {
  await page.goto(URL);
  await hydrate(page, 'figure.viz-explorable');
  const code = page.locator('figure.ac');
  await expect(code.locator('.ac__file')).toHaveText('solutions/transformer/attention_basics.py');
  const line = code.locator('.ac__ln[data-hl="norm"]');
  await expect(line).toHaveCount(1);
  await line.scrollIntoViewIfNeeded();
  await point(line.locator('span').first(), info.project.name === 'mobile');
  await expect(page.locator('.qkx__bar[data-hl-on]')).toHaveCount(8);
  await expect(page.locator('[data-hl-on]')).toHaveCount(9);
});

test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});
```

- [ ] **Step 8: 写页面**

`src/content/topics/transformer/qk-norm.mdx`：

```mdx
---
title: QK-norm 与 attention logit 增长
module: transformer
order: 2
summary: 训练中 ‖q‖‖k‖ 跟着权重一起变大，attention logit 失控、熵塌缩、loss 突刺；QK-norm 对每个 head 的 q、k 各做一次 RMSNorm，logit 只由夹角和一个可学习的 scale 决定
keyPoints:
  - logit $= \|q\|\,\|k\|\cos\theta/\sqrt d$：权重范数一涨 logit 就跟着涨，softmax 趋于 one-hot（熵塌缩），接着出现 loss spike 甚至发散
  - QK-norm：投影、拆 head 之后，RoPE 之前，对每个 token、每个 head 的 $q$ 和 $k$ 各做一次 RMSNorm（或 LayerNorm），一般带可学习的 scale
  - 不带 scale 时 $\|q\| = \|k\| = \sqrt d$，$|q\cdot k|/\sqrt d \le \sqrt d$；attention 的「温度」从权重范数的副产品变成显式的可学习参数
  - 同类手段：Gemma 2 的 logit soft-capping（$50\tanh(z/50)$），Kimi K2 的 QK-Clip（最大 logit 超过阈值时缩小 $W_Q$、$W_K$）；Gemma 3 用 QK-norm 取代了 soft-capping
  - MLA 不缓存完整的 K，看起来没法做 QK-norm；QK-Normed MLA（2606.16310）把 RMSNorm 拆成静态权重和每个 token 一个标量，与显式 QK-norm 精确等价
stats:
  - { value: "±√d", label: "不带 scale 时 logit 的范围（d 是 head 维度）" }
  - { value: "1", label: "QK-Normed MLA 每个 token、每个 KV group 多缓存的标量" }
  - { value: "0.03 nat", label: "QK-Guard 与一直开 QK-norm 的最终 loss 之差（GPT-2，上限）" }
questions:
  - id: qk-norm-logit-growth
    type: 概念
    q: 训练中 attention logit 为什么会越来越大？会造成什么后果？
    a: |
      **为什么会涨。** pre-norm 之后输入 $x$ 的尺度是固定的，logit $= x_i^\top W_Q W_K^\top x_j/\sqrt d$ 的大小由 $W_Q W_K^\top$ 决定。学习率偏大时权重范数持续增长，$\|q\|\,\|k\|$ 跟着涨；夹角不变，logit 也会被成倍放大。

      **后果。** logit 的尺度相当于 softmax 的逆温度。尺度越大，attention 越接近 one-hot，熵越接近 0（熵塌缩）；one-hot 的 softmax 几乎传不回梯度，这个 head 就卡住了。表现为 loss 突然尖起（loss spike），严重时发散。

      **证据。**

      - ViT-22B（2302.05442）在 8B 以上规模观察到 attention logit 失控增长、权重接近 one-hot、训练发散，加了 QK-norm 才训得动；
      - small-scale proxies（2309.14322）用大学习率在小模型上复现了 attention logit 增长，并发现以前在大模型上用的缓解办法（QK-layernorm）在小模型上同样有效；
      - σReparam（2303.06296）证明 attention 熵的一个下界随 logit 的谱范数指数下降，熵塌缩和训练不稳定同时出现。

      追问：BF16 训练里的突然崩溃也常常走这条路。2608.02091 在 GPT-2 级模型上把故障源定位到 streaming softmax 的累加器，但把误差放在 attention 之外也会引发同样的 QK 谱失控；只修 QK 就能稳住。他们的 QK-Guard 在监测量第一次越过阈值时才打开无参数的 QK-norm，12 组实验的最终 loss 和一直开着 QK-norm 的版本相差不超过 0.03 nat。
  - id: qk-norm-bound
    type: 计算
    q: head 维度 $d = 128$，QK-norm 不带可学习的 scale。一个 query 对 4096 个 key 做 attention，它能给一个 key 的最大权重是多少？
    a: |
      RMSNorm 之后 $\mathrm{rms}(\hat q) = 1$，所以 $\|\hat q\| = \|\hat k\| = \sqrt d$，logit 满足

      $$\frac{|\hat q\cdot\hat k|}{\sqrt d} \le \frac{\|\hat q\|\,\|\hat k\|}{\sqrt d} = \sqrt d = \sqrt{128} \approx 11.31$$

      - 目标 key 与 query 同向（logit $= 11.31$），其余 4095 个 key 和 query 正交（logit $= 0$）：$p = \frac{e^{11.31}}{e^{11.31} + 4095} = \frac{8.2\times10^4}{8.2\times10^4 + 4095} \approx 0.952$；
      - 其余 key 都反向（logit $= -11.31$）：$p = \frac{1}{1 + 4095\,e^{-22.63}} \approx 1 - 6.1\times10^{-7}$。

      结论：上界并不妨碍 attention 变得很尖，但随机方向的余弦一般只有 $\pm1/\sqrt d$ 量级，实际 logit 远小于 11.31。要在很长的上下文里聚焦，就得靠可学习的 scale 把温度调高；带逐维 scale $\gamma$ 时上界变成 $\sqrt d\,\max_i|\gamma_{q,i}\gamma_{k,i}|$。

      对比不带 QK-norm 时：logit 的大小没有上界，权重范数涨多少，logit 就涨多少。
  - id: qk-norm-placement
    type: 概念
    q: QK-norm 具体加在哪里？为什么放在 RoPE 之前？
    a: |
      **位置。** $q = xW_Q$、$k = xW_K$ 投影并拆成 head 之后，对每个 token、每个 head 的 $q$（和 $k$）沿 head 维度做 RMSNorm，然后加 RoPE，再算 $q\cdot k/\sqrt d$。Qwen3、Gemma 3 是按 head 做的；OLMo 2 是在拆 head 之前，对整个 $q$ 投影（所有 head 拼在一起）做一次，这时单个 head 的范数不再固定，上界要宽松一些。

      **不能沿 token 维度做。** 沿序列方向归一化会让位置 $i$ 的 $q$ 依赖未来的 token，破坏 causal。

      **为什么在 RoPE 之前。** RoPE 是保范数的旋转，RMS 本身不受影响；问题出在可学习的逐维 scale $\Gamma = \mathrm{diag}(\gamma)$。

      - 先 norm 后 RoPE：$(R_m\Gamma\hat q)^\top(R_n\Gamma\hat k) = (\Gamma\hat q)^\top R_{n-m}\,(\Gamma\hat k)$，仍然只依赖相对位置 $n - m$；
      - 先 RoPE 后 norm：$(\Gamma R_m\hat q)^\top(\Gamma R_n\hat k) = \hat q^\top R_m^\top\Gamma^2R_n\,\hat k$。$\Gamma^2$ 和旋转不交换（除非每一对维度的 $\gamma$ 相同），结果同时依赖 $m$ 和 $n$，相对位置的性质就没了。

      追问：QK-norm 和 z-loss 管的是两回事。QK-norm 限制 attention 的 logit；z-loss 惩罚输出层 softmax 的 $\log Z$，防止输出 logit 漂移。
  - id: qk-norm-vs-capping
    type: 对比
    q: QK-norm、logit soft-capping、QK-Clip 都是为了限制 attention logit，有什么区别？
    a: |
      - **QK-norm**：改输入。$q$、$k$ 归一化后 logit 只取决于夹角和 scale，范围天然有界。每层只多两次很便宜的 norm。缺点是抹掉了 $\|q\|$、$\|k\|$ 的信息；在 MLA 上实现要绕一下（见 MHA / MQA / GQA / MLA 一节）。OLMo 2、Qwen3、Gemma 3 都用它。
      - **logit soft-capping**：改输出。$z \leftarrow c\tanh(z/c)$，Gemma 2 对 attention logit 取 $c = 50$、最终输出 logit 取 $c = 30$。小 logit 基本不变，大 logit 被压到 $\pm c$ 以内；代价是 attention kernel 要多算一个 tanh，饱和区的梯度很小。Gemma 3 改用了 QK-norm。
      - **QK-Clip**（Kimi K2，MuonClip 的一部分）：改权重。每步更新之后检查每个 head 的最大 logit $S_{\max}$，超过阈值 $\tau$（K2 取 100）就把这个 head 的 $W_Q$、$W_K$ 各乘 $\sqrt{\tau/S_{\max}}$（MLA 里所有 head 共享的 RoPE key 不动，只缩放每个 head 自己的部分）。前向结构不变，所以能直接用在 MLA 上；K2 在 15.5T token 的预训练里没有出现 loss spike。

      一句话：QK-norm 让 logit「不可能」变大，soft-capping 让大的 logit「被截住」，QK-Clip 在 logit 变大「之后」把权重拉回来。
  - id: qk-norm-cost
    type: 开放
    q: QK-norm 有什么代价？有没有不靠归一化也能控制 logit 的办法？
    a: |
      **代价：抹掉了范数里的信息。** $\|q\|$ 决定这个 query 的 attention 有多尖：一个「知道自己要找什么」的 query 本来可以用更大的范数把权重集中起来。$\|k\|$ 决定这个 token 对所有 query 的吸引力，重要的 token 可以用更大的范数被更多地关注。QK-norm 之后，两者都只剩一个所有 token 共享的可学习 scale。

      **`QK-MAP`（2611.10560）。** 不做归一化，而是用多个可学习的频率把输入的幅度编码成有界的相位：特征的范数固定，但仍然对幅度敏感。作者在 190M 到 7B 参数上报告，训练和验证 loss 都低于标准 attention 和 QK-norm，分给首 token 的 attention 也更少。这是 2026 年 11 月的新工作，还没有被大模型采用。

      **其他控制 logit 的办法：**

      - 改权重：QK-Clip，或者 σReparam 用谱范数重参数化所有线性层；
      - 改 softmax 的输出：soft-capping；
      - 只在需要时打开 QK-norm：QK-Guard（2608.02091），检测到 QK 谱开始失控时才启用。

      面试时可以这样总结：QK-norm 是目前大模型的默认选项，因为便宜、稳定；它的代价（丢掉范数信息）有新工作在补，但还缺少大规模验证。
related: [attention-basics, attention-variants]
papers:
  - { title: "Query-Key Normalization for Transformers", arxiv: "2010.04245", year: 2020 }
  - { title: "Scaling Vision Transformers to 22 Billion Parameters", arxiv: "2302.05442", year: 2023 }
  - { title: "Stabilizing Transformer Training by Preventing Attention Entropy Collapse", arxiv: "2303.06296", year: 2023 }
  - { title: "Small-scale proxies for large-scale Transformer training instabilities", arxiv: "2309.14322", year: 2023 }
  - { title: "Gemma 2: Improving Open Language Models at a Practical Size", arxiv: "2408.00118", year: 2024 }
  - { title: "2 OLMo 2 Furious", arxiv: "2501.00656", year: 2025 }
  - { title: "Gemma 3 Technical Report", arxiv: "2503.19786", year: 2025 }
  - { title: "Kimi K2: Open Agentic Intelligence", arxiv: "2507.20534", year: 2025 }
  - { title: "QK-Normed MLA: QK normalization without full key caching", arxiv: "2606.16310", year: 2026 }
  - { title: "One QK Channel, Many Sources: Tracing Low-Precision Attention Collapse", arxiv: "2608.02091", year: 2026 }
  - { title: "Large Language Models without QK-Normalization", arxiv: "2611.10560", year: 2026 }
reviewed: false
updated: 2026-12-15
---
import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import QkNormExplorer from '@/components/viz/QkNormExplorer';

## 直觉

把 attention 的打分拆开看：$q\cdot k = \|q\|\,\|k\|\cos\theta$。真正表示「这个 key 和 query 匹配不匹配」的只有夹角 $\cos\theta$；$\|q\|\,\|k\|$ 只是把所有打分一起放大或缩小，相当于 softmax 的温度。

训练中权重的范数会变大，$\|q\|\,\|k\|$ 跟着变大。夹角一点没变，softmax 却越来越尖，最后变成 one-hot：这个 head 只盯着一个 token，梯度也传不回去，loss 随之尖起。

QK-norm 的做法很直接：打分之前，把每个 head 的 $q$ 和 $k$ 各做一次 RMSNorm，范数固定成 $\sqrt d$。logit 只剩 $\sqrt d\cos\theta$，再乘一个可学习的 scale。

<mark>QK-norm 把「看谁」（夹角）和「看得多集中」（温度）拆开：前者由内容决定，后者交给一个显式的可学习参数，不再随权重范数漂移。</mark>

## 图示

<QkNormExplorer client:visible />

上下两排用的是同一组夹角，只有 logit 的尺度不同。拖动 $\|q\|\,\|k\|$：

- 等于 64（$= d$，标准初始化下的典型值）时，两排完全一样，熵都是 1.406 nat；
- 涨到 128，标准 attention 的熵降到 0.629 nat，最大权重从 0.533 涨到 0.825；
- 涨到 1024，标准 attention 的熵是 0.000、最大 logit 是 38.4，几乎是 one-hot；QK-norm 那一排纹丝不动，最大 logit 一直不超过上限 $\sqrt d = 8$。

电脑上把鼠标移到「手撕」里带琥珀色竖线的那行代码上（手机上点一下），下排 QK-norm 的柱子会一起高亮。

## 推导

**logit 的上界。** RMSNorm（不带 scale）把向量除以它的均方根：

$$
\hat q = \frac{q}{\mathrm{rms}(q)},\qquad \mathrm{rms}(q) = \sqrt{\tfrac1d\textstyle\sum_i q_i^2}\quad\Rightarrow\quad \|\hat q\| = \sqrt d
$$

于是 $|\hat q\cdot\hat k|/\sqrt d \le \|\hat q\|\,\|\hat k\|/\sqrt d = \sqrt d$。带上逐维 scale $\gamma$ 后，上界是 $\sqrt d\,\max_i|\gamma_{q,i}\gamma_{k,i}|$。

**尺度越大，熵越小。** 固定一组 logit $z$，乘一个逆温度 $\beta$：$p_\beta = \mathrm{softmax}(\beta z)$，熵 $H(\beta) = -\beta\,\mathbb{E}_{p_\beta}[z] + \log Z(\beta)$。用 $\frac{d}{d\beta}\log Z = \mathbb{E}_{p_\beta}[z]$ 和 $\frac{d}{d\beta}\mathbb{E}_{p_\beta}[z] = \mathrm{Var}_{p_\beta}(z)$：

$$
\frac{dH}{d\beta} = -\beta\,\mathrm{Var}_{p_\beta}(z) \le 0
$$

夹角固定时 $\beta \propto \|q\|\,\|k\|$，所以范数涨多少，熵就单调地降多少。QK-norm 让 $\beta$ 只由可学习的 scale 决定。

**MLA 上怎么做。** MLA 只缓存 latent $c$，key 是 $k = W_{UK}\,c$，推理时并不显式算出 $k$。把 RMSNorm 拆成两部分：

$$
\hat q^\top\,\mathrm{RMSNorm}(k) = \frac{(\gamma\odot\hat q)^\top W_{UK}\,c}{\mathrm{rms}(W_{UK}\,c)}
$$

分子里的静态权重 $\gamma$ 可以和 $W_{UK}$ 一起吸收进 query 一侧；分母是每个 token 的一个标量，写缓存时算一次存下来。QK-Normed MLA（2606.16310）证明这与显式的 QK-norm 在精确算术下等价，每个 token、每个 KV group 只多缓存 1 个 inverse-RMS 标量（以 DeepSeek-V2 每 token 每层 576 个数的缓存为参照，每个 group 多 1 个数约占 0.17%）。

<Callout type="warn">
QK-norm 是对**每个 token** 的 $q$、$k$ 沿 head 维度归一化。沿序列方向归一化会让前面位置的 $q$ 依赖后面的 token，破坏 causal；把可学习的 scale 放到 RoPE 之后，会破坏 RoPE「只依赖相对位置」的性质。
</Callout>

## 手撕

QK-norm 只是 SDPA 里的一个开关：SDPA 与 causal mask 一节的 `attention_weights(q, k, mask, qk_norm=True)` 先对 $q$、$k$ 做下面的 RMSNorm，再打分。测试检查三件事：

- 和 PyTorch 的 `F.rms_norm` 一致，归一化后每个向量的均方根是 1，logit 不超过 $\sqrt d$；
- 把每个 token 的 $q$、$k$ 乘上任意倍数，开 QK-norm 时 attention 的输出不变，不开时会变；
- 默认不开，和标准 SDPA 完全一致。

带琥珀色竖线的那行和上面的「图示」联动。

<AnnotatedCode src="transformer/attention_basics.py" region="qknorm" />
```

- [ ] **Step 9: attention-basics 链到 qk-norm**

`src/content/topics/transformer/attention-basics.mdx`：

原文：

```mdx
related: [attention-variants, rope]
```

改成：

```mdx
related: [qk-norm, attention-variants, rope]
```

「手撕」一节代码前的那句话，原文：

```mdx
带琥珀色竖线的行和上面的「图示」联动。⚠️ 是易错点，💡 是面试追问，点开看说明。
```

改成：

```mdx
`attention_weights` 和 `sdpa` 还有一个 `qk_norm` 开关：打开后先对 $q$、$k$ 做 RMSNorm 再打分，见 QK-norm 一节。

带琥珀色竖线的行和上面的「图示」联动。⚠️ 是易错点，💡 是面试追问，点开看说明。
```

- [ ] **Step 10: README**

（1）「联动高亮」那一条的末尾：

原文：

```markdown
。高亮是全页的：同一页里不要用同一个 key 表示不同的东西。
```

改成：

```markdown
；qk-norm 的 `norm`（QK-norm 之后的权重）。高亮是全页的：同一页里不要用同一个 key 表示不同的东西。
```

（2）「手撕代码」一节：

原文：

```markdown
`transformer/attention_basics.py`（SDPA + causal mask，NumPy）、
```

改成：

```markdown
`transformer/attention_basics.py`（SDPA + causal mask + 可选的 QK-norm，NumPy；qk-norm 页显示其中的 `qknorm` 一段）、
```

- [ ] **Step 11: 构建并检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected: typecheck 退出码 0；Vitest `Tests  265 passed (265)`；pytest `63 passed`；`16 page(s) built`。构建报 KaTeX 或缩写错误时，对照 Global Constraints 的内容规则。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/qk-norm.spec.ts tests/e2e/attention-basics.spec.ts`
Expected: `12 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected: 0 failed，`199 passed`、`11 skipped`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 12: 人工看一遍**

`npm run preview`，打开 `http://localhost:4399/transformer/qk-norm/`：
- 1280 宽和 390 宽、亮色和暗色各看一次：两排柱子和底部的 8 个余弦标签不重叠；读数可读。
- 拖到最右（1024），上排只剩一根柱子；下排始终不变。
- 鼠标移到 `rms_norm` 里带竖线的那一行，下排 8 根柱子高亮、上排变淡。
- `qk-norm-vs-capping` 下方有「↑ 回看图示对比」；答案里的 $S_{\max}$、$\sqrt{\tau/S_{\max}}$ 正常渲染（没有红色的 KaTeX 错误）。
- attention-basics 页底部的「相关知识点」多了 qk-norm；「手撕」里提到 `qk_norm` 开关。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 提交**

```bash
git add solutions/transformer/attention_basics.py solutions/transformer/test_attention_basics.py src/data/glossary.ts src/content/topics/transformer/qk-norm.mdx src/content/topics/transformer/attention-basics.mdx tests/e2e/qk-norm.spec.ts README.md
git commit -m "feat: qk-norm topic with an RMSNorm switch in the SDPA solution, tests and E2E"
```

---
### Task 6: 有门 / 无门的 attention 热力图（`GateHeatmap`）

**推荐模型：** cheap（代码完整，照抄）

**Files:**
- Create: `src/lib/gate-demo.ts`、`tests/unit/gate-demo.test.ts`
- Create: `src/components/viz/GateHeatmap.tsx`、`tests/unit/gate-heatmap.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加一节）
- Modify: `README.md`

**Interfaces:**
- Consumes：Task 1 的 `causalSoftmax`、`columnMean`、`visible`、`AttnRow` 和 `Heatmap`；已有的 `Board`（`framed={false}`：Compare 面板自己有边框）。
- Produces（Task 7 用）：
  - `src/lib/gate-demo.ts`：`GATE_LOGITS`、`SINK_BIAS = 2`、`GATES`（6 个门值）、`GatePanel { rows; sink; gates }`、`gateDemo(gated: boolean): GatePanel`（`sink` 是第 2–6 行给首 token 的平均权重）、`GH`。
  - `GateHeatmap`（默认导出，props `{ gated: boolean }`）：`div.gh[data-gh="gated"|"base"]`；`Heatmap` 带行列标签、`focusCol={0}`、`focusHl="sink"`；6 个 `g.gh__gate[data-g]`（有门时 `data-hl="gate"`，无门时类名多一个 `gh__gate--off`、`data-g="1"`）；读数 `b[data-v="sink"]`（`57%` / `17%`）。MDX 里不加 `client:*`。

- [ ] **Step 1: 写数据的失败测试**

`tests/unit/gate-demo.test.ts`：

```ts
import { describe, expect, it } from 'vitest';
import { visible } from '../../src/lib/attention';
import { GATE_LOGITS, gateDemo, GATES, GH, SINK_BIAS } from '../../src/lib/gate-demo';

describe('gateDemo', () => {
  it('adds the sink bias to the first column only when there is no gate', () => {
    const base = gateDemo(false);
    const gated = gateDemo(true);
    // 第 2 行只有两个 key：权重之比就是 e^(logit 之差)
    const r = (row: (number | null)[]) => (row[0] as number) / (row[1] as number);
    expect(r(base.rows[1])).toBeCloseTo(Math.exp(GATE_LOGITS[1][0] + SINK_BIAS - GATE_LOGITS[1][1]), 12);
    expect(r(gated.rows[1])).toBeCloseTo(Math.exp(GATE_LOGITS[1][0] - GATE_LOGITS[1][1]), 12);
    for (const p of [base, gated]) for (const row of p.rows) expect(visible(row).reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
  });
  it('gives the sink shares quoted in the figure: 57% without a gate, 17% with one', () => {
    expect(Math.round(gateDemo(false).sink * 100)).toBe(57);
    expect(Math.round(gateDemo(true).sink * 100)).toBe(17);
  });
  it('only the gated panel has gate values, all strictly between 0 and 1', () => {
    expect(gateDemo(false).gates).toBeNull();
    expect(gateDemo(true).gates).toEqual(GATES);
    expect(GATES).toHaveLength(GATE_LOGITS.length);
    for (const g of GATES) {
      expect(g).toBeGreaterThan(0);
      expect(g).toBeLessThan(1);
    }
  });
  it('fits the heatmap and the gate bars inside the board', () => {
    const size = GATE_LOGITS.length * (GH.CELL + GH.GAP) - GH.GAP;
    expect(GH.LEFT + size).toBeLessThan(GH.BAR_X);
    expect(GH.BAR_X + GH.BAR_W).toBeLessThanOrEqual(GH.W);
    expect(GH.TOP + size).toBeLessThanOrEqual(GH.H);
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/gate-demo.test.ts`
Expected: FAIL，报错找不到 `../../src/lib/gate-demo`。

- [ ] **Step 3: 实现数据**

`src/lib/gate-demo.ts`：

```ts
import { causalSoftmax, columnMean, type AttnRow } from './attention';

/**
 * gated-attention「图示」的玩具设定（示意，不是真实模型的测量）：6 个 token 的内容 logits，第 i 行只用前 i + 1 个数。
 * 第 0 列（首 token）的内容分数不高：它本身和这些 query 没什么关系。
 */
export const GATE_LOGITS: number[][] = [
  [0.0],
  [0.2, 0.9],
  [-0.4, 0.6, 1.0],
  [0.1, 1.2, -0.3, 0.7],
  [-0.2, 0.4, 1.1, -0.5, 0.8],
  [0.3, -0.6, 0.9, 1.3, 0.2, 0.5],
];

/** 无门时模型学到的「sink 偏置」：给首 token 的 logit 额外加 b，让无事可做的 head 把权重倒过去 */
export const SINK_BIAS = 2;

/** 有门时每个 query 位置的门值 σ(x_t · w)：多数接近 0（这个 head 在这些位置基本不输出），少数打开 */
export const GATES = [0.85, 0.12, 0.64, 0.07, 0.91, 0.18];

export interface GatePanel {
  rows: AttnRow[];
  /** 第 2–6 行（第 1 行只能看自己，不计入）给首 token 的平均权重 */
  sink: number;
  /** 每行的门值；无门时为 null（相当于恒为 1） */
  gates: number[] | null;
}

/** 无门：内容 logits + 首 token 的 sink 偏置；有门：只有内容 logits，输出再乘每行的门值 */
export function gateDemo(gated: boolean): GatePanel {
  const logits = gated ? GATE_LOGITS : GATE_LOGITS.map((r) => r.map((x, j) => (j === 0 ? x + SINK_BIAS : x)));
  const rows = causalSoftmax(logits);
  return { rows, sink: columnMean(rows, 0, 1), gates: gated ? GATES : null };
}

/** 图的几何（SVG 坐标）：宽、高、格子边长和间距、热力图左上角、门值条的 x 和满格宽度 */
export const GH = { W: 196, H: 150, CELL: 18, GAP: 2, LEFT: 18, TOP: 30, BAR_X: 148, BAR_W: 40 } as const;
```

- [ ] **Step 4: 跑测试，确认通过**

Run: `npx vitest run tests/unit/gate-demo.test.ts`
Expected: PASS，4 个测试。

- [ ] **Step 5: 写组件的失败测试**

`tests/unit/gate-heatmap.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import GateHeatmap from '../../src/components/viz/GateHeatmap';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('GateHeatmap', () => {
  it('without a gate: the first column takes most of the weight and every bar is full', () => {
    const out = renderToStaticMarkup(<GateHeatmap gated={false} />);
    expect(out).toContain('aria-label="标准 attention：首 token 平均拿到 57% 的权重"');
    expect(count(out, /class="viz-heat__cell"/g)).toBe(21);
    expect(count(out, /viz-heat__cell--masked/g)).toBe(15);
    expect(count(out, /class="viz-heat__focus"[^>]*data-hl="sink"/g)).toBe(1);
    expect(count(out, /class="gh__gate gh__gate--off" data-g="1"/g)).toBe(6);
    expect(out).not.toContain('data-hl="gate"');
    expect(out).toContain('第 2–6 行给首 token 的平均权重 <b data-v="sink">57%</b>');
  });
  it('with a gate: the weight spreads over the content and each row shows its gate', () => {
    const out = renderToStaticMarkup(<GateHeatmap gated />);
    expect(out).toContain('<div class="gh" data-gh="gated">');
    expect(count(out, /data-hl="gate"/g)).toBe(6);
    expect(out).toContain('<g class="gh__gate" data-g="0.07" data-hl="gate">');
    expect(out).toContain('width="2.8"');
    expect(out).toContain('<b data-v="sink">17%</b>');
  });
});
```

- [ ] **Step 6: 跑测试，确认失败**

Run: `npx vitest run tests/unit/gate-heatmap.test.tsx`
Expected: FAIL，报错找不到 `../../src/components/viz/GateHeatmap`。

- [ ] **Step 7: 实现组件并加样式**

`src/components/viz/GateHeatmap.tsx`：

```tsx
import { gateDemo, GH } from '../../lib/gate-demo';
import { Board } from './primitives/Board';
import { Heatmap } from './primitives/Heatmap';

const LABELS = ['1', '2', '3', '4', '5', '6'];

interface Props {
  /** true：SDPA 输出之后乘 head-wise sigmoid 门；false：标准 attention */
  gated: boolean;
}

/**
 * 一个 head 的 causal attention 热力图（行是 query，列是 key），首 token 那一列加框；右边一列条是每个 query 位置的门值。
 * 无门时条恒为满格（相当于门恒为 1）。联动 key：sink（首 token 列的框）、gate（有门时的门值条）。
 */
export default function GateHeatmap({ gated }: Props) {
  const p = gateDemo(gated);
  const step = GH.CELL + GH.GAP;
  const pct = Math.round(p.sink * 100);
  return (
    <div className="gh" data-gh={gated ? 'gated' : 'base'}>
      <Board width={GH.W} height={GH.H} label={gated ? `加输出门：首 token 平均拿到 ${pct}% 的权重，门值决定每个位置输出多少` : `标准 attention：首 token 平均拿到 ${pct}% 的权重`} framed={false}>
        <text className="gh__head" x={GH.LEFT} y={12}>key →</text>
        <text className="gh__head" x={GH.BAR_X + GH.BAR_W / 2} y={12} textAnchor="middle">{gated ? '门值' : '无门'}</text>
        <Heatmap values={p.rows} x={GH.LEFT} y={GH.TOP} cell={GH.CELL} gap={GH.GAP} rowLabels={LABELS} colLabels={LABELS} focusCol={0} focusHl="sink" />
        {LABELS.map((_, i) => {
          const g = p.gates ? p.gates[i] : 1;
          const y = GH.TOP + i * step + 3;
          return (
            <g key={i} className={`gh__gate${p.gates ? '' : ' gh__gate--off'}`} data-g={g} data-hl={p.gates ? 'gate' : undefined}>
              <rect className="gh__track" x={GH.BAR_X} y={y} width={GH.BAR_W} height={GH.CELL - 6} rx={2} />
              <rect className="gh__fill" x={GH.BAR_X} y={y} width={Number((GH.BAR_W * g).toFixed(2))} height={GH.CELL - 6} rx={2} />
            </g>
          );
        })}
      </Board>
      <div className="gh__val mono">
        第 2–6 行给首 token 的平均权重 <b data-v="sink">{pct}%</b>
      </div>
    </div>
  );
}
```

在 `src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- gated-attention：有门 / 无门的 attention 热力图（GateHeatmap，Compare 面板） ---------- */
.gh .viz-svg { max-width: 260px; margin: 6px auto 8px; }
.viz-svg .gh__head { font-size: 9px; fill: var(--text-2); }
.gh__track { fill: var(--surface-2); stroke: var(--viz-muted); stroke-width: 0.5; }
.gh__fill { fill: var(--accent); }
.gh__gate--off .gh__fill { fill: var(--viz-muted); }
.gh__val { font-size: 0.75rem; text-align: center; }
.gh__val b { color: var(--warn-text); }
```

读数用 `<b data-v="sink">`，不要用布尔的 `data-*` 属性：React 会把布尔值渲染成字符串 `"true"`。

- [ ] **Step 8: 跑测试，确认通过**

Run: `npx vitest run tests/unit/gate-heatmap.test.tsx`
Expected: PASS，2 个测试。

- [ ] **Step 9: README**

「组件」一节，在主色方块那一条的前面插入一条（`QkNormExplorer` 那一条之后）：

原文：

```markdown
  - 主色方块（`tone="accent"` 的 `Block`）上的文字由
```

改成：

```markdown
  - `GateHeatmap`（gated-attention 的 Compare 面板，静态）：`<GateHeatmap gated />` 或 `gated={false}`，一个 head 的 causal 热力图加每个位置的门值条，数据在 `src/lib/gate-demo.ts`。
  - 主色方块（`tone="accent"` 的 `Block`）上的文字由
```

- [ ] **Step 10: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run build`
Expected: typecheck 退出码 0；Vitest `Tests  271 passed (271)`；`16 page(s) built`。

- [ ] **Step 11: 提交**

```bash
git add src/lib/gate-demo.ts tests/unit/gate-demo.test.ts src/components/viz/GateHeatmap.tsx tests/unit/gate-heatmap.test.tsx src/styles/viz.css README.md
git commit -m "feat: gated vs standard attention heatmap panels"
```

---
### Task 7: gated-attention 知识点（head-wise 输出门解法 + 页面 + E2E）

**推荐模型：** cheap（内容完整，照抄）

**Files:**
- Create: `solutions/transformer/gated_attention.py`、`solutions/transformer/test_gated_attention.py`
- Create: `src/content/topics/transformer/gated-attention.mdx`
- Modify: `src/content/topics/transformer/attention-basics.mdx`、`qk-norm.mdx`（`related`）
- Create: `tests/e2e/gated-attention.spec.ts`
- Modify: `README.md`

**Interfaces:**
- Consumes：Task 6 的 `GateHeatmap`（`@/components/viz/GateHeatmap`）；Task 5 的 `attention_basics.causal_mask`、`sdpa`；`Compare`、`ComparePanel`（`@/components/compare/…`）。
- Produces：
  - `solutions/transformer/gated_attention.py`：`sigmoid(x)`、`gated_attention(x, Wq, Wk, Wv, Wg, Wo, n_heads, causal=True)`（`Wg` 是 `(D, H)` 时 head-wise，`(D, D)` 时 elementwise）。region `main`，`@step:1`–`@step:4`；`@hl:gate` 2 行；1 个 ⚠️、1 个 💡。
  - 页面 `/transformer/gated-attention/`，6 道题：`gated-attn-what-is-sink`（概念）、`gated-attn-where-gate`（对比）、`gated-attn-why-no-sink`（概念）、`gated-attn-sink-vs-massive`（开放）、`gated-attn-alternatives`（对比）、`gated-attn-code`（手撕）；10 篇 arXiv 论文 + 1 篇 `url`；`related: [attention-basics, qk-norm]`。
  - Compare 面板名 `标准 attention`、`加输出门`（也是 `data-cmp-panel` 的值）；维度表 4 列，第 1 列 `hl: 'sink'`、第 2 列 `hl: 'gate'`。
  - attention-basics 的 `related` 变成 `[qk-norm, gated-attention, attention-variants, rope]`，qk-norm 的变成 `[attention-basics, gated-attention, attention-variants]`。

- [ ] **Step 1: 写失败的 pytest**

`solutions/transformer/test_gated_attention.py`：

```python
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from gated_attention import gated_attention


def make(T=6, D=16, H=4, elementwise=False, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((T, D))
    Wq, Wk, Wv, Wo = (rng.standard_normal((D, D)) / np.sqrt(D) for _ in range(4))
    Wg = rng.standard_normal((D, D if elementwise else H))
    return x, Wq, Wk, Wv, Wg, Wo, H


def reference(x, Wq, Wk, Wv, Wg, Wo, H, gate=True):
    # 用 PyTorch 独立写一遍：SDPA 的输出 (T, H, dh) 乘门 (T, H, 1) 或 (T, H, dh)，再拼回去做 W_O
    t = torch.from_numpy
    T, D = x.shape
    heads = lambda W: (t(x) @ t(W)).reshape(T, H, D // H).transpose(0, 1)  # (H, T, dh)
    o = F.scaled_dot_product_attention(heads(Wq), heads(Wk), heads(Wv), is_causal=True).transpose(0, 1)  # (T, H, dh)
    if gate:
        o = o * torch.sigmoid(t(x) @ t(Wg)).reshape(T, H, -1)
    return (o.reshape(T, D) @ t(Wo)).numpy()


@pytest.mark.parametrize("elementwise", [False, True], ids=["head-wise", "elementwise"])
def test_matches_a_pytorch_reference(elementwise):
    args = make(elementwise=elementwise)
    np.testing.assert_allclose(gated_attention(*args), reference(*args), rtol=1e-10, atol=1e-12)


def test_a_zero_gate_weight_halves_the_output():
    # Wg = 0 时每个门都是 σ(0) = 0.5；W_O 是线性的，所以输出正好是不加门时的一半
    x, Wq, Wk, Wv, Wg, Wo, H = make()
    half = gated_attention(x, Wq, Wk, Wv, np.zeros_like(Wg), Wo, H)
    np.testing.assert_allclose(half, 0.5 * reference(x, Wq, Wk, Wv, Wg, Wo, H, gate=False), rtol=1e-10, atol=1e-12)


def test_closing_one_head_removes_exactly_its_contribution():
    x, Wq, Wk, Wv, Wg, Wo, H = make()
    dh = x.shape[1] // H
    # 让 x 的第 0 维恒为 1，第 2 个 head 的门权重只在这一维上取 −60：这个 head 在每个位置的门都是 σ(−60) ≈ 0
    x[:, 0] = 1.0
    closed = Wg.copy()
    closed[:, 2] = 0.0
    closed[0, 2] = -60.0
    out = gated_attention(x, Wq, Wk, Wv, closed, Wo, H)
    # 等价于：第 2 个 head 的门照常，但 W_O 里属于它的那几行置 0
    Wo_without = Wo.copy()
    Wo_without[2 * dh : 3 * dh] = 0.0
    np.testing.assert_allclose(out, gated_attention(x, Wq, Wk, Wv, Wg, Wo_without, H), rtol=1e-10, atol=1e-12)
    assert not np.allclose(out, gated_attention(x, Wq, Wk, Wv, Wg, Wo, H))


def test_the_gate_keeps_attention_causal():
    # 门只用当前位置的 x_t：改最后一个 token，前面位置的输出不变
    x, Wq, Wk, Wv, Wg, Wo, H = make()
    x2 = x.copy()
    x2[-1] += 5.0
    a = gated_attention(x, Wq, Wk, Wv, Wg, Wo, H)
    b = gated_attention(x2, Wq, Wk, Wv, Wg, Wo, H)
    np.testing.assert_allclose(a[:-1], b[:-1], rtol=1e-10, atol=1e-12)
    assert not np.allclose(a[-1], b[-1])
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/transformer/test_gated_attention.py`
Expected: 收集阶段报错 `ModuleNotFoundError: No module named 'gated_attention'`（`1 error`）。

- [ ] **Step 3: 实现**

`solutions/transformer/gated_attention.py`：

```python
"""Gated attention：在多头 SDPA 的输出上乘一个由当前 token 算出的 sigmoid 门，再做输出投影。"""

import numpy as np

from attention_basics import causal_mask, sdpa


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


# @region:main
def gated_attention(x, Wq, Wk, Wv, Wg, Wo, n_heads, causal=True):
    # x: (T, D)，已经过 pre-norm；Wq, Wk, Wv, Wo: (D, D)
    # Wg: (D, H) 是 head-wise 门（每个 head 一个标量）；(D, D) 是 elementwise 门（每一维一个）
    T, D = x.shape
    H, dh = n_heads, D // n_heads
    # @step:1 投影，拆成 H 个 head
    split = lambda t: t.reshape(T, H, dh).transpose(1, 0, 2)  # (T, D) → (H, T, dh)
    q, k, v = split(x @ Wq), split(x @ Wk), split(x @ Wv)
    # @step:2 标准的 SDPA（attention-basics 里的实现）
    o = sdpa(q, k, v, causal_mask(T) if causal else None)  # (H, T, dh)
    # @step:3 门：由 query 所在 token 的 x_t 算出，取值 (0, 1)
    # 💡 门值大多接近 0：head 可以对某些 query 直接「不输出」，不再需要把注意力倒向首 token
    g = sigmoid(x @ Wg)  # (T, H) 或 (T, D) @hl:gate
    # ⚠️ 门乘在 SDPA 的输出上、按 query 的位置 t 取值；乘在 v 上就变成按 key 的位置取值，是另一种（效果更差的）门
    o = o * g.reshape(T, H, -1).transpose(1, 0, 2)  # (H, T, dh)：(H, T, 1) 时广播到 dh 维 @hl:gate
    # @step:4 拼回 (T, D)，再做输出投影 W_O
    return o.transpose(1, 0, 2).reshape(T, D) @ Wo
# @endregion
```

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm run test:py -- solutions/transformer`
Expected: `25 passed`（11 + 9 + 5）。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只改一处，跑 `npm run test:py -- solutions/transformer/test_gated_attention.py`，看完改回来：

1. 形状对、语义错：`g.reshape(T, H, -1).transpose(1, 0, 2)` 改成 `g.reshape(H, T, -1)`。Expected: `4 failed, 1 passed`（两个 `test_matches_a_pytorch_reference`、`test_closing_one_head_removes_exactly_its_contribution`、`test_the_gate_keeps_attention_causal`）。
2. 门乘在 V 上：删掉 `o = o * g.reshape(…)` 那一行，并把 `o = sdpa(q, k, v, …)` 改成
   ```python
       g0 = sigmoid(x @ Wg).reshape(T, H, -1).transpose(1, 0, 2)
       o = sdpa(q, k, v * g0, causal_mask(T) if causal else None)  # (H, T, dh)
   ```
   Expected: `2 failed, 3 passed`（两个 `test_matches_a_pytorch_reference`：门变成按 key 的位置取值，和参考实现对不上）。
3. 不乘门：`o = o * g.reshape(T, H, -1).transpose(1, 0, 2)` 改成 `o = o`（保留注释）。Expected: `4 failed, 1 passed`（两个 `test_matches_a_pytorch_reference`、`test_a_zero_gate_weight_halves_the_output`、`test_closing_one_head_removes_exactly_its_contribution`）。

全部改回后再跑一次：`5 passed`。

- [ ] **Step 6: 写 E2E（页面还没有，先不跑）**

`tests/e2e/gated-attention.spec.ts`：

```ts
import { expect, test } from '@playwright/test';
import { expectFiguresFit, point } from './viz-helpers';

const URL = 'transformer/gated-attention/';

test('without a gate the first token takes 57% of the weight, with a gate 17%', async ({ page }) => {
  await page.goto(URL);
  const fig = page.locator('figure.cmp');
  await expect(fig.locator('.cmp__name')).toHaveText(['标准 attention', '加输出门']);
  const base = fig.locator('[data-cmp-panel="标准 attention"]');
  const gated = fig.locator('[data-cmp-panel="加输出门"]');
  await expect(base.locator('[data-v="sink"]')).toHaveText('57%');
  await expect(gated.locator('[data-v="sink"]')).toHaveText('17%');
  for (const panel of [base, gated]) {
    await expect(panel.locator('.viz-heat__cell:not(.viz-heat__cell--masked)')).toHaveCount(21);
    await expect(panel.locator('.viz-heat__focus[data-hl="sink"]')).toHaveCount(1);
  }
  // 无门：6 根门值条都是满格；有门：每个位置一个门值
  await expect(base.locator('.gh__gate--off[data-g="1"]')).toHaveCount(6);
  await expect(gated.locator('.gh__gate[data-hl="gate"]')).toHaveCount(6);
  await expect(gated.locator('.gh__gate[data-g="0.07"]')).toHaveCount(1);
  await expect(fig.locator('tbody tr').first().locator('td').first()).toHaveText('57%');
});

test('pointing at the gate column lights up the gate bars and the two gate lines in the code', async ({ page }, info) => {
  await page.goto(URL);
  const code = page.locator('figure.ac');
  await expect(code.locator('.ac__file')).toHaveText('solutions/transformer/gated_attention.py');
  await expect(code.locator('.ac__ln[data-hl="gate"]')).toHaveCount(2);
  const cell = page.locator('figure.cmp tbody td[data-hl="gate"]').first();
  await point(cell, info.project.name === 'mobile');
  await expect(page.locator('.gh__gate[data-hl-on]')).toHaveCount(6);
  await expect(code.locator('.ac__ln[data-hl-on]')).toHaveCount(2);
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveCount(2);

  const sink = page.locator('figure.cmp tbody td[data-hl="sink"]').first();
  await point(sink, info.project.name === 'mobile');
  await expect(page.locator('.viz-heat__focus[data-hl-on]')).toHaveCount(2);
  await expect(page.locator('.gh__gate[data-hl-on]')).toHaveCount(0);
});

test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});
```

- [ ] **Step 7: 写页面**

`src/content/topics/transformer/gated-attention.mdx`：

````mdx
---
title: Gated attention 与 attention sink
module: transformer
order: 4
summary: 在 SDPA 的输出上乘一个由当前 token 算出的 sigmoid 门：head 可以对某个 query 直接「不输出」，不再需要把权重倒给首 token；loss 更低、训练更稳，attention sink 大幅减弱
keyPoints:
  - attention sink：很多 head 把大部分权重给了首 token，它的 value 很小，相当于一次「空操作」；根源是 softmax 的权重必须加起来等于 1
  - gated attention：$\tilde o_t = o_t \odot \sigma(x_t W_g)$，门乘在 SDPA 的输出上、按 query 的位置取值；head-wise 时每个 token、每个 head 一个标量
  - 2505.06708 在 15B MoE 和 1.7B 稠密模型、3.5T token 上比较了 30 种变体：SDPA 输出之后的 head-specific sigmoid 门一致更好，训练更稳，能用更大的学习率
  - 两个原因：在 $W_V W_O$ 这个低秩线性映射里加了非线性；门值稀疏、随 query 变化，head 可以直接关掉，不用靠 sink 空转
  - 证据并不一边倒：小模型上的复现（2609.08574）没有重现门的去 sink 效果；门能大幅压低 massive activation，但压不掉它的结构（2608.12149）
stats:
  - { value: "46.7% → 4.8%", label: "首 token 拿到的 attention：无门 → 有门（原论文报告）" }
  - { value: "30", label: "原论文比较的 gating 变体数" }
  - { value: "D × H", label: "head-wise 门每层新增的参数（D 是隐藏维度，H 是 head 数）" }
questions:
  - id: gated-attn-what-is-sink
    type: 概念
    q: 什么是 attention sink？它为什么会出现？
    a: |
      **现象。** 很多 head 不管输入是什么，都把很大一部分权重给了第一个 token（有时是分隔符），尽管它在语义上并不重要。StreamingLLM（2309.17453）发现：做滑动窗口推理时，只要把最开始的几个 token 踢出 KV cache，困惑度就会崩；保留前 4 个 token 再加滑动窗口，就能稳定地处理到 400 万 token。

      **成因。** softmax 的权重必须加起来等于 1。一个 head 在某个位置「没什么可看的」时，权重总得放在某个地方。首 token 在 causal mask 下对所有 query 都可见，而且模型可以让它的 value 很小，于是它成了一个天然的「垃圾桶」：权重倒过去，输出接近 0，相当于这个 head 什么都没做。

      **相关证据：**

      - 2410.10781：sink 在充分训练之后才出现，作用像是 key 上的偏置；把 softmax 换成不归一化的 sigmoid attention，到 1B 参数也没有出现 sink；
      - massive activations（2402.17762）：残差流里少数几个维度、在少数几个 token（首 token、分隔符）上出现比其他激活大约 10 万倍的值，起固定偏置的作用，并且和 sink 同时出现；
      - 视觉模型里也有类似现象：ViT 会挑一些背景 patch 存全局信息，加几个专门的 register token 就能消掉（2309.16588）。

      追问：sink 不一定是坏事。StreamingLLM 正是利用它来保留少量 KV；很多量化和长上下文的问题，则来自 sink 和 massive activation 带来的离群值。
  - id: gated-attn-where-gate
    type: 对比
    q: 门可以加在 attention 的哪些位置？为什么 SDPA 输出之后最好？
    a: |
      Gated attention 论文（2505.06708）比较了 $Q$、$K$、$V$ 投影之后，SDPA 输出之后，以及输出投影 $W_O$ 之后等位置，还比较了门的粒度、是否在 head 之间共享等计算方式。最好的是：**SDPA 输出之后、每个 head 独立参数（head-specific）的 sigmoid 门**。

      为什么是这里，看一个 head 的输出：

      $$\tilde o_t = \sigma(x_t W_g)\odot\sum_{j\le t} p_{tj}\,x_j W_V,\qquad y_t = \tilde o_t\,W_O$$

      - **非线性。** 不加门时 $x_j \mapsto x_j W_V W_O$ 是一个秩不超过 $d_h$ 的线性映射；门插在 $W_V$ 和 $W_O$ 中间，给它加了一个依赖输入的非线性。
      - **门跟着 query 走。** 门值由 $x_t$（query 所在的 token）算出，可以对某个 query 整个关掉这个 head。乘在 $V$ 上的门由 $x_j$（key 所在的 token）算出，只能调节「每个 key 贡献多少」，做不到「这个 query 什么都不要」。
      - **放在 $W_O$ 之后太晚。** 那时各个 head 已经混在一起，门没法单独关掉某一个 head。

      论文还发现门值是稀疏的：大多数接近 0。Qwen3-Next 的 full attention 层也采用了这种输出门。
  - id: gated-attn-why-no-sink
    type: 概念
    q: 为什么加了输出门，attention sink 就大幅减弱了？
    a: |
      **前向。** 没有门时，head 想在位置 $t$ 输出接近 0，只能让 $\sum_j p_{tj}v_j \approx 0$；在 $\sum_j p_{tj} = 1$ 的约束下，最省事的办法就是把权重集中到一个 value 很小的 key 上，也就是 sink。有了门，令 $\sigma(x_t W_g) \approx 0$ 就行，权重不必再集中。2609.08574 的摘要转述原论文的结果：首 token 拿到的 attention 从 46.7% 降到 4.8%。

      **反向。** 记 $\delta_t = \partial L/\partial\tilde o_t$，$g_t$ 是位置 $t$ 的门值，传给首 token value 的梯度是

      $$\frac{\partial L}{\partial v_1} = \sum_t g_t\,p_{t1}\,\delta_t$$

      没有门时 $g_t \equiv 1$，而 $p_{t1}$ 对很多 $t$ 都很大，梯度不断累加到同一个 value 上，进一步强化 sink；有了门，这些项被 $g_t$ 压小。

      2611.20403 给出了更系统的解释：把 sink 看成 token 空间协方差里、与高权重列对齐的低秩模式，SDPA 之后的门是一种按模式收缩的算子。前向时它削弱 sink 对应的谱能量，反向时减小经过 sink 列的 value 梯度；随机矩阵诊断显示离群值的质量下降、有效秩上升。

      追问：这个效果依赖规模吗？2609.08574 在 4 个小模型上没有复现，认为 sink 主要来自训练目标而不是结构。面试时应该说明：原论文的结论来自 1.7B 到 15B 的模型，小模型上的反例目前只有这一篇。
  - id: gated-attn-sink-vs-massive
    type: 开放
    q: attention sink 和 massive activations 是一回事吗？输出门消掉的到底是哪一个？
    a: |
      不是一回事，但关系很紧。

      - **attention sink** 说的是 attention 权重：很多 head 把权重集中给少数几个 token。
      - **massive activations** 说的是残差流里的值：少数维度、少数 token 上的激活比其他大约 10 万倍（2402.17762），起固定偏置的作用。显式地给 attention 加一组 K、V 偏置，massive activations 就会消失。

      两者怎么分工，2026 年的一篇会议论文（Towards Understanding Massive Activations in Attention Sink Mechanism，没有 arXiv 版）给了一种解释：它们共同防止 token 被过度混合，sink 抑制非 sink token 之间的混合，massive activations 抑制 sink 与非 sink token 之间的混合；KV 偏置、门和归一化能去掉 massive activations，sink 却基本保留。

      输出门的实际效果，几篇工作说得不完全一样：

      - 原论文（2505.06708）：sink 大幅减弱，长上下文外推更好；
      - 2608.12149：在 12 个线性 attention 与 full attention 混合的公开模型（1.2B 到 397B）里，full attention 的输出门能显著压低 massive activation 的幅度，但它们的组织结构还在；只删掉每个 full attention 输入里最大的 4 个坐标，下游准确率就相对下降 21.9% 到 63.6%；
      - 2609.08574：小模型上门没有复现去 sink 的效果，sink 的质量、massive activation 和位置偏差各自独立变化。

      比较稳妥的说法：门给了 head 一个「不输出」的出口，所以不再需要 sink；massive activation 被大幅削弱但没有消失；效果和规模、训练设置有关。
  - id: gated-attn-alternatives
    type: 对比
    q: 除了输出门，还有哪些办法处理 attention sink？各自的代价是什么？
    a: |
      - **可学习的 sink logit**（gpt-oss）：每个 head 一个可学习的标量 $b$，加进 softmax 的分母：$p_j = \frac{e^{z_j}}{e^{b} + \sum_k e^{z_k}}$，相当于多了一个 value 为 0 的虚拟 key。每个 head 只多 1 个参数，kernel 改动很小。
      - **softmax 分母加 1**（off-by-one）：上面 $b = 0$ 的特例，权重加起来可以小于 1。
      - **Softpick**（2504.20966）：把 softmax 换成整流的、不要求和为 1 的版本；作者在 340M 和 1.8B 模型上报告 sink 比例为 0，也没有 massive activation。改动了归一化方式，现有的 attention kernel 要跟着改。
      - **专门的 sink token**：StreamingLLM 在预训练时加一个可学习的占位 token，让它专门充当 sink；视觉模型里的 register token 是同一个思路。
      - **KV 偏置**：给每层的 K、V 拼上一组可学习的偏置，能消掉 massive activations。
      - **输出门**：多 $D \times H$ 个参数和一次 sigmoid，不改 softmax，现有 kernel 照用；同时还带来非线性和训练稳定性的收益。

      共同点：都是给 head 一个「不看任何 token」的出口，区别在出口放在 softmax 里面（sink logit、加 1、Softpick）还是外面（输出门）。
  - id: gated-attn-code
    type: 手撕
    q: 在多头 attention 里加 head-wise 输出门，写出关键几行并标出形状。门的参数量相对 attention 是多少？
    a: |
      ```python
      # x: (T, D)；o: SDPA 的输出 (H, T, d_h)；W_g: (D, H)；W_o: (D, D)
      g = torch.sigmoid(x @ W_g)         # (T, H)：每个 token、每个 head 一个门
      o = o * g.T.unsqueeze(-1)          # (H, T, 1)，广播到 d_h
      y = o.transpose(0, 1).reshape(T, D) @ W_o
      ```

      要点：

      1. **门由 query 所在的 token 算**，乘在 SDPA 的输出上，不是乘在 $V$ 上。
      2. **形状别对错**：`g` 是 $(T, H)$，要先转置成 $(H, T)$ 再加一维。直接 `g.reshape(H, T, 1)` 形状对、不报错，但把不同 token、不同 head 的门搅乱了。
      3. **参数量**：$D = 4096$、$H = 32$ 时，head-wise 门是 $D \times H = 131072$ 个参数，attention 本身是 $4D^2 \approx 6.7\times10^7$，只多了约 0.2%；elementwise 门（每一维一个，$W_g$ 是 $D \times D$）要多 25%。
      4. **causal 不受影响**：门只用当前位置的 $x_t$。

      本页「手撕」一节的 NumPy 实现和测试覆盖了这几点。
related: [attention-basics, qk-norm]
papers:
  - { title: "Vision Transformers Need Registers", arxiv: "2309.16588", year: 2023 }
  - { title: "Efficient Streaming Language Models with Attention Sinks", arxiv: "2309.17453", year: 2023 }
  - { title: "Massive Activations in Large Language Models", arxiv: "2402.17762", year: 2024 }
  - { title: "When Attention Sink Emerges in Language Models: An Empirical View", arxiv: "2410.10781", year: 2024 }
  - { title: "Softpick: No Attention Sink, No Massive Activations with Rectified Softmax", arxiv: "2504.20966", year: 2025 }
  - { title: "Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free", arxiv: "2505.06708", year: 2025 }
  - { title: "gpt-oss-120b & gpt-oss-20b Model Card", arxiv: "2508.10925", year: 2025 }
  - { title: "Massive Activations in Hybrid Linear Attention Large Language Models: Pre-Attention Spikes and Inter-Spike Plateaus", arxiv: "2608.12149", year: 2026 }
  - { title: "Do New Attention Mechanisms Actually Fix Attention Sinks at Million-Token Context?", arxiv: "2609.08574", year: 2026 }
  - { title: "Towards Understanding Massive Activations in Attention Sink Mechanism", url: "https://proceedings.mlr.press/v306/wang26ed.html", year: 2026 }
  - { title: "Attention Sinks as Spectral Spikes: A Mechanism Analysis of Gated Attention", arxiv: "2611.20403", year: 2026 }
reviewed: false
updated: 2026-12-15
---
import Callout from '@/components/content/Callout.astro';
import Compare from '@/components/compare/Compare.astro';
import ComparePanel from '@/components/compare/ComparePanel.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import GateHeatmap from '@/components/viz/GateHeatmap';

## 直觉

softmax 的权重必须加起来等于 1。可是一个 head 并不是在每个位置都有东西要读：有时它学到的模式在这句话里根本没出现。这时它也得把权重放在某个地方。

模型找到的办法是把权重倒给首 token，并让首 token 的 value 很小。这样输出接近 0，相当于「这个 head 这次不说话」。这就是 **attention sink**：大量权重流向一个语义上不重要的 token。

Gated attention 给了 head 一个更直接的出口：在 SDPA 的输出上乘一个门 $\sigma(x_t W_g)$，门值由当前 token 算出，在 0 到 1 之间。想不说话，把门关小就行，权重不必再集中到首 token 上。

<mark>sink 是 softmax「权重和为 1」逼出来的空操作；输出门把「输出多少」从 softmax 里拿出来单独决定，sink 就没必要了。</mark>

## 图示

<Compare
  label="标准 attention 和加输出门：首 token 拿到多少权重"
  legend={[{ tone: 'accent', label: 'attention 权重：颜色越深越大' }]}
  legendNote="框出的是首 token 那一列；右边的条是每个 query 位置的门值。数字是示意"
  corner="变体"
  mobile="stack"
  columns={[
    { label: '首 token 平均权重（示意）', key: true, hl: 'sink' },
    { label: '门', hl: 'gate' },
    { label: '没东西可看时' },
    { label: '每层新增参数' },
  ]}
  rows={[
    { name: '标准 attention', cells: ['57%', '无（恒为 1）', '权重倒给首 token', '0'] },
    { name: '加输出门', cells: ['17%', '$\\sigma(x_t W_g)$', '把门关小', '$D \\times H$'] },
  ]}
>
  <ComparePanel name="标准 attention" note="softmax 的权重必须加起来等于 1">
    <GateHeatmap gated={false} />
  </ComparePanel>
  <ComparePanel name="加输出门" note="SDPA 的输出再乘一个 sigmoid 门" from="加 sigmoid 门">
    <GateHeatmap gated />
  </ComparePanel>
  <Fragment slot="caption">

一个 head、6 个 token 的玩具例子：行是 query，列是 key，灰色虚线格是 causal mask 遮住的未来位置。两边的内容打分相同；没有门时，模型学到给首 token 的 logit 额外加 2（sink 偏置），第 2 到 6 行平均把 57% 的权重给了它。有门时不需要这个偏置，首 token 只拿到 17%，每个位置输出多少由右边的门值决定。真实模型里，原论文报告首 token 拿到的 attention 从 46.7% 降到 4.8%（2609.08574 的摘要转述）。电脑上把鼠标移到表格的「门」一列或「手撕」里带琥珀色竖线的代码行上（手机上点一下），门值条会一起高亮；移到「首 token 平均权重」一列，两边首 token 那一列的框会一起高亮。

  </Fragment>
</Compare>

## 推导

**一个 head 的输出。** 记 $p_{tj}$ 为 attention 权重，$v_j = x_j W_V$：

$$
o_t = \sum_{j \le t} p_{tj}\,v_j, \qquad y_t = o_t W_O
$$

对固定的权重 $p$，$x_j \mapsto x_j W_V W_O$ 是一个秩不超过 $d_h$ 的线性映射。head-wise 门把它改成

$$
y_t = \sigma(x_t w_g)\; o_t\,W_O
$$

$w_g$ 是这个 head 的门向量（$W_g$ 的一列）。门值依赖 query 所在的 token $x_t$，在 $W_V$ 和 $W_O$ 之间加了一个非线性。

**为什么不再需要 sink。** 没有门时，head 想在位置 $t$ 输出接近 0，要满足

$$
\sum_{j \le t} p_{tj}\,v_j \approx 0, \qquad \sum_{j \le t} p_{tj} = 1
$$

最省事的解是把权重集中到某个 $v_j \approx 0$ 的 key 上，首 token 对所有 query 都可见，最适合。有了门，令 $\sigma(x_t w_g) \approx 0$ 就行，$p_{tj}$ 可以照常按内容分配。

**梯度。** 记 $g_t = \sigma(x_t w_g)$、$\delta_t = \partial L/\partial(g_t o_t)$，则 $\partial L/\partial v_1 = \sum_t g_t\,p_{t1}\,\delta_t$。没有门时每一项都以 $g_t = 1$ 累加到首 token 的 value 上；门值大多接近 0 时，这条「梯度汇聚」的路径被削弱。

<Callout type="warn">
「门让 sink 消失」是原论文在 1.7B 到 15B 模型上的结论；2609.08574 在 4 个小模型上没有复现。面试时引用 46.7% → 4.8% 这个数字，最好同时说明规模和争议。
</Callout>

## 手撕

在多头 attention 里加 head-wise 门：投影、拆 head，用 SDPA 与 causal mask 一节的 `sdpa` 算每个 head 的输出，乘上由当前 token 算出的门，再拼回去做输出投影。测试（`solutions/transformer/test_gated_attention.py`）检查四件事：

- head-wise 和 elementwise 两种门都和独立写的 PyTorch 参考实现一致；
- 门的权重全为 0 时，每个门都是 0.5，输出恰好是不加门时的一半；
- 把某个 head 的门关到 0，等价于在 $W_O$ 里删掉这个 head 对应的行；
- 门不破坏 causal：改最后一个 token，前面位置的输出不变。

带琥珀色竖线的两行是门，和上面的门值条、表格的「门」一列联动。

<AnnotatedCode src="transformer/gated_attention.py" region="main" />
````

- [ ] **Step 8: 把 gated-attention 加进另外两页的 `related`**

`src/content/topics/transformer/attention-basics.mdx`：

原文：

```mdx
related: [qk-norm, attention-variants, rope]
```

改成：

```mdx
related: [qk-norm, gated-attention, attention-variants, rope]
```

`src/content/topics/transformer/qk-norm.mdx`：

原文：

```mdx
related: [attention-basics, attention-variants]
```

改成：

```mdx
related: [attention-basics, gated-attention, attention-variants]
```

- [ ] **Step 9: README**

（1）「联动高亮」那一条的末尾：

原文：

```markdown
。高亮是全页的：同一页里不要用同一个 key 表示不同的东西。
```

改成：

```markdown
；gated-attention 的 `gate`（门值）、`sink`（首 token 那一列）。高亮是全页的：同一页里不要用同一个 key 表示不同的东西。
```

（2）「手撕代码」一节：

原文：

```markdown
`transformer/attention_basics.py`（SDPA + causal mask + 可选的 QK-norm，NumPy；qk-norm 页显示其中的 `qknorm` 一段）、
```

改成：

```markdown
`transformer/attention_basics.py`（SDPA + causal mask + 可选的 QK-norm，NumPy；qk-norm 页显示其中的 `qknorm` 一段）、`transformer/gated_attention.py`（head-wise 输出门，NumPy）、
```

- [ ] **Step 10: 构建并检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected: typecheck 退出码 0；Vitest `Tests  271 passed (271)`；pytest `68 passed`；`17 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/gated-attention.spec.ts`
Expected: `6 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected: 0 failed，`205 passed`、`11 skipped`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 11: 人工看一遍**

`npm run preview`，打开 `http://localhost:4399/transformer/gated-attention/`：
- 1280 宽：两个面板并排，中间的箭头上写「加 sigmoid 门」；维度表 4 列都在框内，不需要横向滚动。390 宽：面板上下堆叠（`mobile="stack"`），箭头朝下；维度表放不下时在自己的框里横向滚动（`.cmp__table-wrap`），页面本身不横向滚动。
- 亮色和暗色：首 token 那一列的琥珀色框清楚；无门面板的灰色满格条和有门面板的门值条分得清；`57%`、`17%` 是琥珀色文字。
- 鼠标移到表格「门」一列，有门面板的 6 根条和代码里的 2 行一起高亮；移到「首 token 平均权重」一列，两个框一起高亮。
- 题目里两道对比题下方都有「↑ 回看图示对比」；论文列表最后几篇里，PMLR 那篇是普通链接（没有 arXiv 编号）。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 12: 提交**

```bash
git add solutions/transformer/gated_attention.py solutions/transformer/test_gated_attention.py src/content/topics/transformer/gated-attention.mdx src/content/topics/transformer/attention-basics.mdx src/content/topics/transformer/qk-norm.mdx tests/e2e/gated-attention.spec.ts README.md
git commit -m "feat: gated-attention topic with a head-wise gate solution, tests and E2E"
```

---
### Task 8: attention-variants 的新题（QK-Normed MLA）+ 全站检查

**推荐模型：** mid（改动小，但要跑完整检查、在两种尺寸和两套主题下把 4 个 attention 页面过一遍，并判断问题出在哪个任务）

**Files:**
- Modify: `src/content/topics/transformer/attention-variants.mdx`（新题、2 篇论文、`related`）
- Modify: `tests/e2e/glossary.spec.ts`

**Interfaces:**
- Consumes：Task 3、5 的页面（`related` 指向它们）；Task 5 登记的 `QK`、`RMS`。
- Produces：最终状态：
  - attention-variants 6 道题，新题 `attn-variants-mla-qk-norm`（概念）排在最后；6 篇 arXiv 论文；`related: [rope, attention-basics, qk-norm]`。
  - 首页 transformer 卡片「4 个知识点 · 23 题」，coding 卡片「8 个知识点 · 12 题」；题库 49 道题：概念 19、对比 8、计算 10、开放 5、手撕 7（都由 `samples.spec.ts` 从内容文件算出来检查）。

- [ ] **Step 1: 改 E2E（先失败）**

`tests/e2e/glossary.spec.ts`：

原文：

```ts
const TERMS = ['MHA', 'MQA', 'GQA', 'MLA', 'KV', 'RoPE', 'BF16', 'TP'];
```

改成：

```ts
// 最后两个来自最后一道题（attn-variants-mla-qk-norm）
const TERMS = ['MHA', 'MQA', 'GQA', 'MLA', 'KV', 'RoPE', 'BF16', 'TP', 'QK', 'RMS'];
```

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/glossary.spec.ts`
Expected: `4 failed`：`the TL;DR box lists every abbreviation on the page in order of appearance` 和 `each abbreviation is marked once, at its first occurrence outside the TL;DR box`，desktop、mobile 各一次（页面上还没有 `QK`、`RMS`）；这个文件的其余测试通过或跳过。

- [ ] **Step 2: 加题、加论文、加链接**

`src/content/topics/transformer/attention-variants.mdx`：

（1）在最后一道题（`attn-variants-gqa-expand`）之后、`related` 之前插入新题，并改 `related`：

原文：

```mdx
related: [rope]
```

改成：

```mdx
  - id: attn-variants-mla-qk-norm
    type: 概念
    q: MLA 只缓存 latent、不缓存完整的 K，还能用 QK-norm 吗？Kimi K2 为什么改用 QK-Clip？
    a: |
      **难点。** QK-norm 要对每个 token 投影出来的 $k$ 做 RMSNorm，需要 $k$ 本身的均方根。MLA 推理时把 K 的上投影吸收进 query 一侧，只缓存低秩 latent $c$，从不显式算出完整的 $k$，看起来就没法归一化。Kimi K2 因此没有用 QK-norm，而是用 QK-Clip：最大 logit 超过阈值时直接缩小 $W_Q$、$W_K$，前向结构不变（详见 QK-norm 一节）。

      **QK-Normed MLA（2606.16310）的解法。** RMSNorm 可以拆成静态的逐维权重 $\gamma$ 和动态的标量 $1/\mathrm{rms}(k)$：

      $$\hat q^\top\,\mathrm{RMSNorm}(k) = \frac{(\gamma\odot\hat q)^\top W_{UK}\,c}{\mathrm{rms}(W_{UK}\,c)}$$

      - $\gamma$ 和 $W_{UK}$ 一样吸收进 query 一侧的投影；
      - $1/\mathrm{rms}(k)$ 在写缓存时算一次，每个 token、每个 KV group 只多存 1 个标量（inverse-RMS）。

      在精确算术下和显式的 QK RMSNorm 完全等价，MLA 的 latent 解码路径不变。作者在 400M 参数、最多 100B token 的训练里报告：训练 loss 和下游准确率都好于 QK clipping；H800 上的解码延迟到 256k 上下文时增加不到 2%。

      追问：这只是 400M 规模的结果，大模型上 QK-Clip 和 QK-Normed MLA 谁更好还没有定论。
related: [rope, attention-basics, qk-norm]
```

（2）论文列表末尾加两篇：

原文：

```mdx
  - { title: "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model", arxiv: "2405.04434", year: 2024 }
```

改成：

```mdx
  - { title: "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model", arxiv: "2405.04434", year: 2024 }
  - { title: "Kimi K2: Open Agentic Intelligence", arxiv: "2507.20534", year: 2025 }
  - { title: "QK-Normed MLA: QK normalization without full key caching", arxiv: "2606.16310", year: 2026 }
```

`updated` 已经是 `2026-12-15`，不用改。新题是「概念」题：`figure.spec.ts` 要求这个页面只有 1 个「↑ 回看图示对比」。

- [ ] **Step 3: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected: typecheck 退出码 0；Vitest `Tests  271 passed (271)`；pytest `68 passed`；`17 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected: 0 failed，`205 passed`、`11 skipped`（其中 `glossary.spec.ts` 恢复通过）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 4: 四个 attention 页面人工过一遍**

`npm run preview`，打开首页 `http://localhost:4399/`：
- transformer 卡片是「4 个知识点 · 23 题」，coding 卡片是「8 个知识点 · 12 题」。
- `/transformer/` 模块页的顺序是 SDPA 与 causal mask → QK-norm 与 attention logit 增长 → MHA / MQA / GQA / MLA → Gated attention 与 attention sink，4 张卡片都标「含手撕」。
- `/coding/` 的「其他模块中的手撕」里多了 attention-basics、qk-norm、gated-attention。
- 依次打开 4 个页面，1280 宽和 390 宽、亮色和暗色各看一次：
  - 章节编号 01–06 齐全，右上角是「未审核」；
  - 缩写第一次出现时有虚下划线；attention-variants 的「本页缩写」末尾是 QK、RMS，QK 的弹框里有指向 qk-norm 的详解链接；attention-basics 页 SDPA 的弹框不显示指向本页的链接；
  - 「自测」模式下答案折叠、代码按步骤揭示；
  - 页面底部「相关知识点」的链接都能点通。
- 题库页（`/quiz/`）：总数 49；按模块筛选 transformer 是 23 道；新题目的「去知识点详解」链接指向各自的页面。
- 搜索页（`/search/`）：搜 `QK-norm` 能找到 qk-norm，搜 `causal mask` 能找到 attention-basics，搜 `GQA` 的结果里有 attention-variants。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

发现问题时，回到对应的任务修，修完在这个任务里重新跑 Step 3。

- [ ] **Step 5: 提交**

```bash
git add src/content/topics/transformer/attention-variants.mdx tests/e2e/glossary.spec.ts
git commit -m "feat: attention-variants question on QK-norm for MLA; link the attention topics"
```

---
## Self-review

**1. 需求覆盖**

| 需求 | 在哪里 |
|---|---|
| 批次准备：站点级总数在测试时从内容文件算，用现成的 YAML 解析器，不加依赖 | Task 1（`content.ts` 用 `yaml`；Step 12 确认派生值等于原来写死的 31 / 11-5-7-3-5 / 卡片文字 / 论文数） |
| 只对第一阶段 5 个样例保留逐页的写死断言 | `samples.spec.ts` 的 `PHASE1`（六节编号、`figure.ac`、原有链接） |
| `quiz-bank.spec.ts` 等对增长稳健 | Task 1 Step 11（quiz-bank、home、module、topic、clamp、search）；`glossary.spec`、`figure.spec` 的固定细节在 Design decision 8 和 README 里写明 |
| README 说明 | Task 1 Step 13 及 Task 2–7 的 README 步骤 |
| 共用图元：带 causal mask 格子的 attention 热力图；对比度；不影响已有的图 | Task 1（`Heatmap`、`src/lib/attention.ts`、只追加 CSS）；Design decision 3（不需要新 `PAIRS`） |
| 不做 quiz 扩容（D10）、Shiki 主题（D12） | 本计划没有相关改动 |
| attention-basics：6 题、`<Explorable>`、手撕 SDPA + causal mask + 稳定 softmax | Task 2、3 |
| gated-attention：6 题、`<Compare>` 有门 / 无门热力图和 sink 列、手撕 head-wise sigmoid 门 | Task 6、7 |
| qk-norm：5 题、`<Explorable>` 拖 ‖q‖‖k‖ 看熵和最大权重、attention-basics 代码里可选的 QK-norm 开关 | Task 4、5 |
| attention-variants 新增 1 题（QK-Normed MLA，2606.16310） | Task 8 |
| 2026-06 以后的事实只来自前沿文件或 arXiv 摘要；K3 的两条未核实说法不写；2609.08574 标为小规模反例 | Design decision 11；「核对过的数字」 |
| 每页 直觉 / 图示 / 推导 / 手撕 + keyPoints、stats、题目、论文 | 三个 MDX 都有；`samples.spec.ts` 检查题数、论文数、徽标、相关链接 |
| 解法 NumPy + pytest，测试抓得住典型 bug，有针对改动的用例 | Task 3 Step 5（4 种改动）、Task 5 Step 5（3 种）、Task 7 Step 5（3 种），预期的失败数都实际跑过 |
| `# @step`、行尾 `# @hl:<key>`、单独一行的 ⚠️ / 💡；`data-hl` 联动图和代码 | 「联动 key」表；三个 E2E 各有一条联动测试 |
| 约定文件 | `.superpowers/sdd/batch1-conventions.md`（计划作者已写好） |
| `updated: 2026-12-15`、`reviewed: false` | 三个新 MDX 的头部；attention-variants 原本就是 |

**2. 占位符检查：** 没有 TBD / TODO / 「同 Task N」；每个新文件都给了完整内容，每处修改都给了原文和替换后的文字（原文在文件里只出现一次）。

**3. 名字和类型一致性：**
- 联动 key：`attention_basics.py` 的 `scale`、`mask` ↔ `SdpaHeatmaps` 右图的 `hl="scale"`、两图的 `maskHl="mask"`；`rms_norm` 的 `norm` ↔ `QkNormBars` 下排的 `data-hl="norm"`；`gated_attention.py` 的 `gate` ↔ `GateHeatmap` 的 `g.gh__gate[data-hl="gate"]` 和维度表第 2 列；`sink` ↔ `Heatmap` 的 `focusHl="sink"` 和维度表第 1 列。
- E2E 用到的类名和文字都来自同一份组件代码：`.sdpax[data-dk]`、`[data-sdpax="raw"|"scaled"] [data-v="max"|"h"]`、`.viz-heat__cell`、`.viz-heat__cell--masked`、`.viz-heat__focus`、`.qkx[data-np]`、`.qkx__bar`、`.qkx__row--norm`、`[data-qkx="plain"|"norm"] [data-v="h"|"max"|"logit"]`、`.gh__gate`、`.gh__gate--off`、`[data-v="sink"]`；滑块的 label `head 维度 d_k`、`‖q‖·‖k‖`；面板名 `标准 attention`、`加输出门`；文件名 `solutions/transformer/attention_basics.py`、`solutions/transformer/gated_attention.py`。
- 解法函数名和测试的 import 一致：`attention_weights`、`causal_mask`、`rms_norm`、`sdpa`、`stable_softmax`；`gated_attention`。
- 单元测试里引用的数字和「核对过的数字」一致（0.964 / 0.114 / 0.661 / 0.833 / 0.982 / 1.000；1.406 / 0.533 / 2.40 / 0.629 / 0.825 / 4.80 / 38.40 / 2.066；57% / 17%），页面正文引用的也是这几个数。
- 测试数量逐任务累加，和 File Structure 里的表一致（Vitest 234 → 271，pytest 54 → 68，页面 14 → 17，E2E 187 → 205 passed）。整份计划在 `main` 的副本上按任务顺序执行过一遍：每个任务结束时都跑了 typecheck 和这个任务改到的那几项检查（E2E 全量在 Task 1、3、5、7、8 跑），结果和表里一致；最终状态再跑了一次全部检查。

**4. 已知的取舍：**
- `content.ts` 复制了 `site-model.ts` 的计数规则（coding 模块的汇总、`## 手撕` 的判定）。规则改了要两边一起改；好处是页面算错时测试能发现。
- 搜索的排序不再测；如果以后需要「GQA 排第一」，要先给 pagefind 加权重。
- gated-attention 的图是示意数字；表头和图注都写了「示意」，真实数字在正文另外引用。
