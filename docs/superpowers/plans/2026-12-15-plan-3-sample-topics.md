# Plan 3：四个样例知识点（rope、zero-fsdp、ppo-dpo-grpo、mlp-backprop）Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 补齐第一阶段剩下的 4 个样例知识点，每个都有完整的六节内容、至少 5 道面试题、自己的图、带测试的手撕代码。做完以后，首页上正好 5 个模块可以点击。

| 知识点 | 模块 | 图 | 手撕 |
|---|---|---|---|
| `rope` | `position-encoding` | `<RopeExplorer>`：拖动 query / key 的位置，看 4 对维度各自旋转，`q·k` 只随 `m − n` 变 | `apply_rope`（PyTorch） |
| `zero-fsdp` | `distributed` | `<Compare>` 4 个面板：每卡存什么；`<FsdpStepper>`：FSDP 一层的 all-gather / reduce-scatter | ring reduce-scatter / all-gather + ZeRO 分片更新（NumPy 模拟多卡） |
| `ppo-dpo-grpo` | `alignment-rl` | `<Compare>` 3 个面板：一轮训练要几个模型、哪些要训练 | 序列 log-prob、DPO loss、GRPO 优势和 loss（PyTorch） |
| `mlp-backprop` | `coding` | `<MlpBackpropStepper>`：两层 MLP 计算图，forward 4 步、backward 5 步 | 两层 MLP 的 forward / backward（NumPy），中心差分检查梯度 |

**Architecture:**
- 每张图一个 React 组件，放在 `src/components/viz/`，只用 Plan 2a 的图元（`Board`、`Block`、`Arrow`）和交互外壳（`Explorable`、`Stepper`）。
- 图的数据和几何放在 `src/lib/` 的纯函数模块里（`rope.ts`、`zero.ts`、`alignment.ts`、`mlp-graph.ts`），用 Vitest 测；组件用 `renderToStaticMarkup` 测。
- 要交互的图（Explorable、Stepper）各包成一个默认导出的组件，MDX 里写 `client:visible`；Compare 面板里的图是静态的。
- 手撕代码放在 `solutions/<模块 id>/<文件名>.py`，旁边是 pytest 测试；页面用 Plan 2b 的 `<AnnotatedCode>` 显示，代码行用 `@hl` 和图联动。
- 每个知识点一个 E2E 文件（1280×800 和 390×844 两个 Playwright 项目都跑）；最后一个任务加 `samples.spec.ts`，检查 5 个样例的总数。

**Tech Stack:**
- Astro 7.5（static）+ MDX、React 19（`@astrojs/react`）
- Vitest 4（`react-dom/server` 的 `renderToStaticMarkup`）、Playwright
- Python 3.12+ / pytest 9、NumPy 2、PyTorch CPU（CI：Python 3.13 + torch 2.15.0）

**相关文档：**
- Spec：`docs/superpowers/specs/2026-12-14-llm-interview-review-site-design.md`，见 §5.2 头部字段、§5.3 手撕代码、§7.3 对比规则、§7.4 联动、§9 准确性、§10 质量检查、§12 验收。
- Plan 2a（React、图元、Compare、联动高亮）：`docs/superpowers/plans/2026-12-14-plan-2a-react-and-viz.md`。
- Plan 2b（`solutions/`、pytest、AnnotatedCode、对比度）：`docs/superpowers/plans/2026-12-14-plan-2b-annotated-code-and-ci.md`。
- 内容范例：`src/content/topics/transformer/attention-variants.mdx`。

**前置条件和分支：** Plan 2b（分支 `plan-2b-code`）已经合并到 `main`。开始前确认：

```bash
git switch main
test -f solutions/transformer/attention_variants.py && grep -q '"test:py"' package.json && test -f tests/unit/contrast.test.ts && echo "plan 2b is on main"
git switch -c plan-3-topics
```

Expected：打印 `plan 2b is on main`，然后切到新分支 `plan-3-topics`。没有打印就停下，Plan 2b 还没合并。

## Design decisions

1. **两个可选的手撕都做。**
   - zero-fsdp：用 NumPy 模拟 N 张卡，写 ring reduce-scatter、ring all-gather，再用它们实现 ZeRO 的分片更新（带动量的 SGD，动量就是优化器状态）。测试检查 reduce-scatter + all-gather 等于 all-reduce、每张卡只给右边发 2(N−1) 片，以及分片更新和普通数据并行结果完全一样。这是面试里真会被要求写的东西，也不需要多卡。
   - ppo-dpo-grpo：写序列 log-prob、DPO loss、GRPO 的组内优势和带 clip、带 $k_3$ KL 的 loss。PPO 的完整循环（rollout、GAE、value loss）太长，不写；GAE 放在面试题里讲。
2. **mlp-backprop 的手撕用 NumPy**（spec §12 的表里写明 NumPy），rope 和 ppo-dpo-grpo 用 PyTorch。
3. **文件名：** spec §5.3 写的是 `solutions/<module>/<topic>.py`；topic id 带连字符（`zero-fsdp`），而 Plan 2b 规定测试按文件名导入、文件名只用小写字母、数字和下划线。按 Plan 2b：`zero_fsdp.py`、`ppo_dpo_grpo.py`、`mlp_backprop.py`、`rope.py`。`rope` 恰好也是 PyPI 上一个重构工具的名字，但它不在依赖里，也不会被装上（Step 里有检查命令）。
4. **联动高亮用 Plan 2a 的全页 `data-hl` 机制**，不是 spec §7.4 写的 React context：Plan 2a 已经这样实现，并且对静态图、水合的图和代码行都有效。各页的 key 见下面「联动 key」。
5. **Compare 在手机上的排法：** zero-fsdp 4 个面板用默认的 2×2 网格（Plan 2a 和用户确认过的排法）；ppo-dpo-grpo 只有 3 个面板，网格会剩一个空格，所以用 `mobile="stack"`。
6. **ppo-dpo-grpo 面板的顺序按模型个数**（PPO 4 → GRPO 3 → DPO 2），不按提出时间；图注里写明。
7. **论文只列有 arXiv 编号的**（头部 `papers` 的格式要求）。Xavier 初始化、Bradley-Terry 模型这类没有 arXiv 版本的，只在正文里提名字，不进论文列表。所有 arXiv 编号都已经在 `https://arxiv.org/abs/<id>` 上核对过标题，用到的关键数字也核对过原文（见下面「核对过的数字」）。`2309.16039` 的摘要没有讲 RoPE base 调整，所以没有引用它。
8. **E2E 里写死的题目数改成从页面上数。** 现有的 `quiz-bank.spec.ts`、`quiz-random.spec.ts` 写死了 5 道题、4 个题型、1 道手撕；第一个内容任务（Task 2）就会让它们失败。Task 2 把它们改成从 `#bank-root .qi` 数出来，Task 9 的 `samples.spec.ts` 再检查最终的准确数字。
9. **颜色：** 主色方块上的文字统一用 `--on-accent`，由 Task 3 在 `viz.css` 里加一条通用规则（`.viz-svg .viz-block.viz-tone-accent .viz-block__label`）。本计划用到的文字 / 背景组合都已经在 `tests/unit/contrast.test.ts` 的 `PAIRS` 里：`--text` / `--surface`、`--text` / `--surface-2`（灰色方块上的标签）、`--text-2` / `--surface`（灰色说明文字）、`--accent` / `--surface`（主色说明文字）、`--on-accent` / `--accent`（主色方块上的标签）。所以不需要改 `PAIRS`；如果实现时加了别的组合，按 README「颜色」一节把它加进去。
10. **模块能否点击不用改代码：** `moduleHasContent` 看模块里有没有知识点，coding 模块还会汇总其他模块里含手撕的知识点。4 个新知识点一加，`position-encoding`、`distributed`、`alignment-rl` 自动变成可点击；`coding` 本来就能点。
11. **审核：** spec §12 的验收要求用户审核后改成 `reviewed: true`。本计划的内容全部是 `reviewed: false`，审核是用户自己的步骤，不在本计划里。
12. **attention-variants 已经完整**（六节、5 道题、Plan 2b 加的手撕），不重做；Task 9 只把 `related` 指向 `rope`。

**联动 key（同一页里一个 key 只表示一种东西）：**

| 页面 | key | 图里 | 代码里 |
|---|---|---|---|
| rope | `freq` | 每个钟面下的 θᵢ | `inv_freq = …` |
| rope | `rot` | 旋转后的 q、k 指针 | `out1`、`out2` 两行 |
| zero-fsdp | `param`、`grad`、`optim` | Compare 面板里的三行 | — |
| zero-fsdp | `ag`、`rs` | 分步图的色条（all-gather / reduce-scatter 那几步） | `out[…] = data`、`buf[…] += data` |
| ppo-dpo-grpo | `policy`、`reference`、`reward`、`value` | Compare 面板里的四个模型；`reward`、`value` 还有维度表的列 | `reference`：$k_3$ KL；`reward`：DPO 的隐式 reward；`value`：GRPO 的组内平均分 |
| mlp-backprop | `z1`、`h`、`z2`、`loss`、`dz2`、`dw2`、`dh`、`dz1`、`dw1` | 计算图的节点 | 算这个节点的那一行 |

**核对过的数字（来源都是公开论文）：**
- RoPE：$\theta_i = b^{-2i/d}$（2104.09864）；GPT-NeoX 只旋转前 25% 的维度（2204.06745）；Llama 3 把 base 调到 500,000（2407.21783）；p-RoPE 去掉最低频的一部分，Gemma 2B 上 $p = 0.75$ 的困惑度略低（2410.06205）；PI 把位置压成 $m/s$（2306.15595）；YaRN 的 NTK base $b' = b\cdot s^{|D|/(|D|-2)}$、温度 $\sqrt{1/t} = 0.1\ln s + 1$、Llama 上 $\alpha = 1$、$\beta = 32$、比此前方法少 10 倍 token 和 2.5 倍步数（2309.00071）。$d = 128$、$b = 10^4$ 时最低频一对的波长 $2\pi\cdot 10^4\cdot(10^4)^{-2/128}$ ≈ 54,410 token，训练长度 4096 时第 46–63 对（18 对）转不满一圈，由单元测试和 pytest 算出。
- ZeRO：每参数 $2 + 2 + 12 = 16$ 字节；7.5B、64 卡时每卡 120 / 31.4 / 16.6 / 1.88 GB；通信 $2\Psi$ / $2\Psi$ / $3\Psi$（1910.02054）。FSDP1 的 FlatParameter、backward prefetch、rate limiter、hybrid sharding（2304.11277）；FSDP2 每个参数沿第 0 维切成 DTensor，Llama 2 7B 上显存约低 7%、吞吐约高 1.5%（2410.06511）；ZeRO++ 通信量降到 1/4（2306.10209）。FSDP 的分片策略和 `reshard_after_forward` 的语义按 PyTorch 官方文档。
- 对齐：InstructGPT 的逐 token KL 惩罚、value function 用 RM 初始化、175B 的 RM 不稳定所以用 6B（2203.02155）；DPO 的推导和梯度（2305.18290）；GRPO 的目标、$k_3$ KL、组内标准化、每题 64 个样本、KL 系数 0.04（2402.03300）；Dr. GRPO 指出的长度偏差和难度偏差（2503.20783）；DAPO 的 $\varepsilon_\text{low} = 0.2$、$\varepsilon_\text{high} = 0.28$、动态采样、token 级 loss、超长惩罚、去掉 KL（2503.14476）；RLOO 用其余 $k-1$ 个样本的平均当 baseline（2402.14740）；IPO 对确定性偏好的分析（2310.12036）；GSPO 用序列级的概率比和 clip（2507.18071）。
- MLP：forward 每 token 约 $2N$、训练约 $6N$ 次浮点运算（2001.08361）；Kaiming 初始化方差 $2/d_\text{in}$（1502.01852）；按范数裁剪梯度（1211.5063）；activation checkpointing（1604.06174）；自动微分的前向 / 反向模式（1502.05767）。

## Global Constraints

- **端口：** 绝不使用、也不探测 4321 端口（本机另有一个无关的服务）。
  - E2E 只用这一种方式运行：`env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`。只跑某个文件时，在后面加文件路径，例如 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/rope.spec.ts`。
  - E2E 测的是 `dist/`，改了代码要先 `npm run build`。
  - 跑完用 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 确认没有输出，也就是没有残留进程。
  - 不加 `--host`，不绑定 `0.0.0.0`：所有本地服务只监听本机。
- **每个任务的检查顺序：** `npm run typecheck` → `npx vitest run` → `npm run test:py -- solutions/<模块 id>`（有新解法时）→ `npm run build` → E2E。每一步的预期输出写在任务里。
- **依赖：** 不新增任何 npm 或 Python 依赖。万一要改 npm 依赖，用 `npx -y npm@11.21.3 install …`（CI 的 Node 24 自带 npm 11.21.3，其他版本生成的 lockfile 会让 `npm ci` 失败）。
- **Python：** 用 `npm run test:py`（有 `.venv/` 就用里面的 Python）。不要往全局 Python 里 `pip install`；缺包时按 README「手撕代码」一节建 `.venv`。
  - 做「确认测试抓得住错误」那几步时，如果结果和预期对不上，先执行 `find solutions -name __pycache__ -prune -exec rm -rf {} +` 再跑：同一秒内改了文件、文件大小又没变时，Python 会用旧的 `.pyc`。
- **import 路径：** `src/lib/**` 和 `src/components/viz/**` 用相对路径（`../../lib/rope`），因为 Vitest 没有 `@/` 别名；MDX 和 `.astro` 用 `@/`。
- **内容规则：**
  - 界面和正文用中文，技术术语保留英文。只用公开资料，网站对整个互联网公开。使用包容性用语。
  - 头部：`reviewed: false`、`updated: 2026-12-15`；`related` 只能指向 5 个样例的 slug（`attention-variants`、`rope`、`zero-fsdp`、`ppo-dpo-grpo`、`mlp-backprop`），并且必须已经存在。
  - 章节固定为 `## 直觉`、`## 图示`、`## 推导`、`## 手撕`，「面试追问」和「论文」由页面自动生成（编号 01–06）。
  - 题目 `id` 用 kebab-case，全站唯一；`type` ∈ 概念 / 对比 / 计算 / 开放 / 手撕。答案是 Markdown + KaTeX，**不支持表格**（答案的 Markdown 没有开 GFM），用列表代替。
  - 正文、标题、摘要、要点、题目和答案里出现的全大写缩写（至少两个大写字母，例如 `GQA`、`BF16`、`FP32`），必须已经登记在 `src/data/glossary.ts`，否则构建失败。代码（反引号里）和公式里的不算；`ZeRO`、`YaRN`、`FLOPs` 这类大小写混写的不强制。每个任务的「缩写」一步列出了要加的条目。
  - MDX 里组件属性不能出现 `>`（例如 `=>`、`->`）：缩写检查用 `<[A-Za-z][^>]*>` 去掉 JSX 标签，属性里的 `>` 会让后面的文字被当成正文检查。
  - Compare 的单元格不要以 `+ ` 开头（会被当成 Markdown 列表）。
  - 任何答案都不能包含 `repeat_interleave`：`quiz-bank.spec.ts` 搜这个词，要求只命中 attention-variants 的一道题。
- **图：**
  - 颜色只用 `src/styles/tokens.css` 的变量，暗色主题自动适配；主色方块上的文字用 `var(--on-accent)`（Task 3 的通用规则）。
  - 组件单元测试用 `renderToStaticMarkup`：它不输出 `<!-- -->` 文字分隔符，所以断言里的 HTML 片段可以连着写。Astro 构建出的页面里有这些分隔符，所以 E2E 只用 `toHaveText` / `toContainText`，不比较 HTML。
  - 每张图都要在 1280×800 和 390×844 下检查：没有横向溢出、交互可用（E2E 的 `desktop` / `mobile` 两个项目自动覆盖），亮色和暗色主题都看一遍。
- **分支与提交：** 在 `plan-3-topics` 分支上工作，每个任务一个提交，提交信息逐字使用任务里给的。git 的用户名和 noreply 邮箱已经配好，不要改 git config。不要 push、不要合并，由控制方合并和部署。

---

## File Structure

| 文件 | 职责 | 任务 |
|---|---|---|
| `src/lib/rope.ts`（新） | θᵢ、波长、二维旋转、玩具 RoPE 和 q·k；钟面几何 `RC` | 1 |
| `src/components/viz/RopeClocks.tsx`（新） | 4 个钟面：q、k 指针各转 mθᵢ、nθᵢ，下方读数 | 1 |
| `src/components/viz/RopeExplorer.tsx`（新） | Explorable 外壳：滑块 m、n | 1 |
| `src/lib/zero.ts`（新） | ZeRO 各级每卡字节数、通信量；FSDP 分步帧；几何 `ZS`、`FS` | 3 |
| `src/components/viz/ZeroShards.tsx`（新） | Compare 面板：4 张卡上 P / G / OS 的分片 | 3 |
| `src/components/viz/FsdpStepper.tsx`（新） | 分步图：FSDP 一层的 7 步 | 3 |
| `src/lib/alignment.ts`（新） | PPO / GRPO / DPO 各要哪些模型；几何 `TL` | 5 |
| `src/components/viz/TrainLoop.tsx`（新） | Compare 面板：四个模型、训练循环步骤 | 5 |
| `src/lib/mlp-graph.ts`（新） | 计算图节点、边、每步状态和公式；几何 `MG` | 7 |
| `src/components/viz/MlpGraph.tsx`（新） | 计算图分步图 + 默认导出的 Stepper 外壳 | 7 |
| `src/styles/viz.css`（改） | 每张图一节样式；主色方块文字的通用规则 | 1、3、5、7 |
| `solutions/position-encoding/rope.py` + `test_rope.py`（新） | `rope_cache`、`apply_rope`（相邻两维一对）和 HF 的 `rotate_half` 写法 | 2 |
| `solutions/distributed/zero_fsdp.py` + `test_zero_fsdp.py`（新） | ring reduce-scatter / all-gather、ZeRO 分片更新 | 4 |
| `solutions/alignment-rl/ppo_dpo_grpo.py` + `test_ppo_dpo_grpo.py`（新） | 序列 log-prob、DPO loss、GRPO 优势和 loss | 6 |
| `solutions/coding/mlp_backprop.py` + `test_mlp_backprop.py`（新） | 两层 MLP 的 forward / backward / SGD | 8 |
| `src/content/topics/position-encoding/rope.mdx`（新） | 知识点内容 | 2 |
| `src/content/topics/distributed/zero-fsdp.mdx`（新，Task 9 改 `related`） | 知识点内容 | 4、9 |
| `src/content/topics/alignment-rl/ppo-dpo-grpo.mdx`（新） | 知识点内容 | 6 |
| `src/content/topics/coding/mlp-backprop.mdx`（新） | 知识点内容 | 8 |
| `src/content/topics/transformer/attention-variants.mdx`（改） | `related: [rope]` | 9 |
| `src/data/glossary.ts`（改） | 新缩写 | 2、4、6、8 |
| `tests/unit/rope.test.ts`、`rope-clocks.test.tsx`、`zero.test.ts`、`zero-figures.test.tsx`、`train-loop.test.tsx`、`mlp-graph.test.ts`、`mlp-graph-figure.test.tsx`（新） | 纯函数和组件的单元测试 | 1、3、5、7 |
| `tests/e2e/viz-helpers.ts`（新） | E2E 共用：视口检查、主题颜色、悬停 / 点按、等待水合 | 2 |
| `tests/e2e/rope.spec.ts`、`zero-fsdp.spec.ts`、`ppo-dpo-grpo.spec.ts`、`mlp-backprop.spec.ts`（新） | 每个知识点的 E2E | 2、4、6、8 |
| `tests/e2e/quiz-bank.spec.ts`、`quiz-random.spec.ts`（改） | 题目数改成从页面上数 | 2 |
| `tests/e2e/samples.spec.ts`（新） | 5 个样例的总数、可点击的模块、相关链接 | 9 |
| `README.md`（改） | 新组件、各页的联动 key、现有的解法 | 9 |

**测试数量（用来核对每个任务的输出）：**

| 任务结束后 | Vitest | pytest | `npm run build` 的页面数 |
|---|---|---|---|
| 开始前（Plan 2b 合并后的 main） | 189 | 11 | 7 |
| Task 1 | 200 | 11 | 7 |
| Task 2 | 200 | 19 | 9 |
| Task 3 | 217 | 19 | 9 |
| Task 4 | 217 | 30 | 11 |
| Task 5 | 221 | 30 | 11 |
| Task 6 | 221 | 43 | 13 |
| Task 7 | 233 | 43 | 13 |
| Task 8 | 233 | 52 | 14 |
| Task 9 | 233 | 52 | 14 |

如果开始前的数字不一样（例如 Plan 2b 合并后又加了测试），后面每一行按同样的差值调整；每个任务新增的数量不变。

---

### Task 1: RoPE 旋转示意图（`RopeClocks` + `RopeExplorer`）

**推荐模型：** cheap（代码完整，照抄）

**Files:**
- Create: `src/lib/rope.ts`
- Create: `tests/unit/rope.test.ts`
- Create: `src/components/viz/RopeClocks.tsx`
- Create: `src/components/viz/RopeExplorer.tsx`
- Create: `tests/unit/rope-clocks.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加一节）

**Interfaces:**
- Consumes（Plan 2a）：`Board`（`./primitives/Board`）、`Arrow`（`./primitives/Arrow`，`tone`、`hl`）、`Explorable`（`./Explorable`，`params: { key, label, min, max, step?, initial, format? }[]`，`children: (values) => ReactNode`）；CSS 类 `cmp__sw`、`cmp__sw--round`、`viz-tone-*`。
- Produces（Task 2 用）：
  - `src/lib/rope.ts`：`ropeTheta(i, d, base = 10000): number`、`ropeWavelength(i, d, base = 10000): number`、`rotate2(x, y, a): [number, number]`、`applyRope(v: number[], pos, base = 10000): number[]`、`ropeDot(q, k, m, n, base = 10000): number`、`RC`、`clockX(j, n)`、`handTip(cx, a, r = RC.R)`。
  - `RopeClocks`（默认导出，props `{ m: number; n: number }`）：每对维度一个 `g.ropec__clock[data-pair=i]`，里面是 `circle.ropec__dial`、`g.ropec__hand--k[data-angle]`、`g.ropec__hand--q[data-angle]`（指针是 `hl="rot"` 的 `Arrow`）、`text.ropec__freq[data-hl="freq"]`；下方读数 `[data-ropec="delta"]`（`m − n = …`）和 `[data-ropec="dot"]`（`q·k = …`，三位小数）。
  - `RopeExplorer`（默认导出，无 props）：滑块的 label 是 `query 位置 m`（0–48，初始 6）和 `key 位置 n`（0–48，初始 2）。MDX 里写 `<RopeExplorer client:visible />`。

- [ ] **Step 1: 写纯函数的失败测试**

`tests/unit/rope.test.ts`：

```ts
import { describe, expect, it } from 'vitest';
import { applyRope, clockX, handTip, RC, ropeDot, ropeTheta, ropeWavelength, rotate2 } from '../../src/lib/rope';

describe('ropeTheta / ropeWavelength', () => {
  it('uses θ_i = base^(−2i/d)', () => {
    expect([0, 1, 2, 3].map((i) => ropeTheta(i, 8))).toEqual([1, 0.1, 0.01, 0.001].map((x) => expect.closeTo(x, 12)));
    expect(ropeTheta(63, 128)).toBeCloseTo(10000 ** (-126 / 128), 12);
  });
  it('gives the wavelengths quoted on the rope page', () => {
    expect(ropeWavelength(0, 128)).toBeCloseTo(2 * Math.PI, 10);
    expect(Math.round(ropeWavelength(63, 128))).toBe(54410);
    expect(ropeWavelength(45, 128)).toBeLessThan(4096);
    expect(ropeWavelength(46, 128)).toBeGreaterThan(4096);
    expect(ropeWavelength(63, 128, 500000)).toBeCloseTo(2.56e6, -4);
  });
  it('rejects odd dimensions and out-of-range pairs', () => {
    expect(() => ropeTheta(0, 7)).toThrow('d must be a positive even integer');
    expect(() => ropeTheta(4, 8)).toThrow('pair index must be in [0, 3]');
  });
});

describe('rotate2 / applyRope', () => {
  it('rotates counterclockwise and keeps the length', () => {
    const [x, y] = rotate2(1, 0, Math.PI / 2);
    expect(x).toBeCloseTo(0, 12);
    expect(y).toBeCloseTo(1, 12);
    const v = applyRope([3, 4, 1, 2], 7);
    expect(Math.hypot(v[0], v[1])).toBeCloseTo(5, 12);
    expect(Math.hypot(v[2], v[3])).toBeCloseTo(Math.hypot(1, 2), 12);
  });
  it('is the identity at position 0', () => {
    expect(applyRope([0.3, -1, 2, 5], 0)).toEqual([0.3, -1, 2, 5]);
  });
});

describe('ropeDot', () => {
  const q = [0.2, -1.3, 0.7, 0.4, 1.1, -0.5, 0.9, 0.3];
  const k = [1.0, 0.6, -0.8, 0.2, 0.3, 1.4, -0.2, 0.7];
  it('depends only on m − n', () => {
    expect(ropeDot(q, k, 9, 4)).toBeCloseTo(ropeDot(q, k, 25, 20), 10);
    expect(ropeDot(q, k, 9, 4)).not.toBeCloseTo(ropeDot(q, k, 9, 5), 3);
  });
  it('equals Σ cos((m − n)θ_i) when every pair of q and k is (1, 0)', () => {
    const e = [1, 0, 1, 0, 1, 0, 1, 0];
    const expected = [0, 1, 2, 3].reduce((s, i) => s + Math.cos(3 * ropeTheta(i, 8)), 0);
    expect(ropeDot(e, e, 5, 2)).toBeCloseTo(expected, 12);
  });
});

describe('clock geometry', () => {
  it('spreads clocks across the width and points hands counterclockwise', () => {
    expect([0, 1, 2, 3].map((j) => clockX(j, 4))).toEqual([40, 120, 200, 280]);
    expect(handTip(40, 0)).toEqual({ x: 70, y: RC.CY });
    expect(handTip(40, Math.PI / 2)).toEqual({ x: 40, y: RC.CY - RC.R });
  });
});
```

- [ ] **Step 2: 运行，确认失败**

Run: `npx vitest run tests/unit/rope.test.ts`
Expected: FAIL，报错找不到 `../../src/lib/rope`（`Failed to resolve import` / `Cannot find module`）。

- [ ] **Step 3: 实现 `src/lib/rope.ts`**

```ts
/** RoPE 第 i 对维度（i = 0 … d/2 − 1）的角频率 θ_i = base^(−2i/d) */
export function ropeTheta(i: number, d: number, base = 10000): number {
  if (!Number.isInteger(d) || d < 2 || d % 2 !== 0) throw new Error(`ropeTheta: d must be a positive even integer, got ${d}`);
  if (!Number.isInteger(i) || i < 0 || i >= d / 2) throw new Error(`ropeTheta: pair index must be in [0, ${d / 2 - 1}], got ${i}`);
  return base ** ((-2 * i) / d);
}

/** 第 i 对维度转一整圈需要的 token 数：λ_i = 2π / θ_i */
export function ropeWavelength(i: number, d: number, base = 10000): number {
  return (2 * Math.PI) / ropeTheta(i, d, base);
}

/** 把平面向量 (x, y) 逆时针旋转 a 弧度 */
export function rotate2(x: number, y: number, a: number): [number, number] {
  const c = Math.cos(a);
  const s = Math.sin(a);
  return [x * c - y * s, x * s + y * c];
}

/** d 维向量 v 放在位置 pos 上做 RoPE：第 i 对 (v[2i], v[2i+1]) 旋转 pos·θ_i */
export function applyRope(v: number[], pos: number, base = 10000): number[] {
  const d = v.length;
  const out = [...v];
  for (let i = 0; i < d / 2; i++) {
    const [a, b] = rotate2(v[2 * i], v[2 * i + 1], pos * ropeTheta(i, d, base));
    out[2 * i] = a;
    out[2 * i + 1] = b;
  }
  return out;
}

/** q 在位置 m、k 在位置 n 时 RoPE 之后的点积 */
export function ropeDot(q: number[], k: number[], m: number, n: number, base = 10000): number {
  if (q.length !== k.length) throw new Error('ropeDot: q and k must have the same length');
  const a = applyRope(q, m, base);
  const b = applyRope(k, n, base);
  return a.reduce((s, x, j) => s + x * b[j], 0);
}

/** RoPE 示意图的几何（SVG 坐标）：宽、高、钟面半径、钟面圆心 y、两行标签的 y */
export const RC = { W: 320, H: 128, R: 30, CY: 44, LY1: 96, LY2: 112 } as const;

/** 第 j 个钟面的圆心 x：n 个钟面均匀铺满宽度 */
export function clockX(j: number, n: number): number {
  return (RC.W * (j + 0.5)) / n;
}

/** 钟面上角度 a 的指针终点（SVG 的 y 轴朝下，所以逆时针要减 sin） */
export function handTip(cx: number, a: number, r: number = RC.R): { x: number; y: number } {
  return { x: Number((cx + r * Math.cos(a)).toFixed(2)), y: Number((RC.CY - r * Math.sin(a)).toFixed(2)) };
}
```

- [ ] **Step 4: 运行，确认通过**

Run: `npx vitest run tests/unit/rope.test.ts`
Expected: PASS，`Tests  8 passed (8)`。

- [ ] **Step 5: 写组件的失败测试**

`tests/unit/rope-clocks.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import RopeClocks from '../../src/components/viz/RopeClocks';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('RopeClocks', () => {
  it('draws one dial per pair with a q hand and a k hand', () => {
    const out = renderToStaticMarkup(<RopeClocks m={6} n={2} />);
    expect(out).toContain('aria-label="RoPE：query 在位置 6、key 在位置 2，4 对维度各按自己的频率旋转"');
    expect(count(out, /class="ropec__dial"/g)).toBe(4);
    expect(count(out, /<g class="viz-arrow viz-tone-accent" data-hl="rot">/g)).toBe(4);
    expect(count(out, /<g class="viz-arrow viz-tone-warn" data-hl="rot">/g)).toBe(4);
    expect(count(out, /data-hl="freq"/g)).toBe(4);
    expect(out).toContain('θ₀ = 1');
    expect(out).toContain('θ₃ = 0.001');
    expect(out).toContain('λ ≈ 6.3');
    expect(out).toContain('λ ≈ 6283');
  });
  it('turns pair i by m·θ_i for q and n·θ_i for k', () => {
    const out = renderToStaticMarkup(<RopeClocks m={6} n={2} />);
    expect(out).toContain('class="ropec__hand ropec__hand--q" data-angle="6"');
    expect(out).toContain('class="ropec__hand ropec__hand--k" data-angle="2"');
    expect(out).toContain('class="ropec__hand ropec__hand--q" data-angle="0.6"');
    expect(out).toContain('class="ropec__hand ropec__hand--q" data-angle="0.006"');
  });
  it('reports q·k = Σ cos((m − n)θ_i), which only depends on m − n', () => {
    const a = renderToStaticMarkup(<RopeClocks m={6} n={2} />);
    const b = renderToStaticMarkup(<RopeClocks m={30} n={26} />);
    const expected = [1, 0.1, 0.01, 0.001].reduce((s, t) => s + Math.cos(4 * t), 0).toFixed(3);
    expect(a).toContain(`q·k = <b>${expected}</b>`);
    expect(b).toContain(`q·k = <b>${expected}</b>`);
    expect(a).toContain('m − n = 4');
    expect(renderToStaticMarkup(<RopeClocks m={5} n={5} />)).toContain('q·k = <b>4.000</b>');
  });
});
```

- [ ] **Step 6: 运行，确认失败**

Run: `npx vitest run tests/unit/rope-clocks.test.tsx`
Expected: FAIL，找不到 `../../src/components/viz/RopeClocks`。

- [ ] **Step 7: 实现两个组件**

`src/components/viz/RopeClocks.tsx`：

```tsx
import { clockX, handTip, RC, ropeDot, ropeTheta, ropeWavelength } from '../../lib/rope';
import { Arrow } from './primitives/Arrow';
import { Board } from './primitives/Board';

/** 示意用的玩具设定：d = 8（4 对维度）、base = 10⁴，θ 依次是 1、0.1、0.01、0.001 */
export const TOY = { d: 8, base: 10000 } as const;
const PAIRS = TOY.d / 2;
/** q 和 k 的每一对都从 (1, 0) 出发，RoPE 之后 q·k = Σ cos((m − n)·θ_i) */
const UNIT = Array.from({ length: TOY.d }, (_, j) => (j % 2 === 0 ? 1 : 0));

const fmt = (x: number) => (x >= 100 ? String(Math.round(x)) : String(Number(x.toPrecision(2))));

interface Props {
  /** query 的位置 */
  m: number;
  /** key 的位置 */
  n: number;
}

/**
 * RoPE 的旋转示意：每对维度一个钟面，指针是这一对的二维向量。
 * q（主色）转 m·θ_i，k（警示色）转 n·θ_i，两根指针的夹角 (m − n)·θ_i 决定这一对对 q·k 的贡献。
 * 联动 key：freq（每对的频率 θ_i）、rot（旋转后的指针）。
 */
export default function RopeClocks({ m, n }: Props) {
  const dot = ropeDot(UNIT, UNIT, m, n, TOY.base);
  return (
    <div className="ropec" data-m={m} data-n={n}>
      <Board width={RC.W} height={RC.H} label={`RoPE：query 在位置 ${m}、key 在位置 ${n}，4 对维度各按自己的频率旋转`}>
        {Array.from({ length: PAIRS }, (_, i) => {
          const cx = clockX(i, PAIRS);
          const theta = ropeTheta(i, TOY.d, TOY.base);
          const q = handTip(cx, m * theta);
          const k = handTip(cx, n * theta);
          return (
            <g key={i} className="ropec__clock" data-pair={i}>
              <circle className="ropec__dial" cx={cx} cy={RC.CY} r={RC.R} />
              <line className="ropec__axis" x1={cx} y1={RC.CY} x2={cx + RC.R} y2={RC.CY} />
              <g className="ropec__hand ropec__hand--k" data-angle={Number((n * theta).toFixed(4))}>
                <Arrow x1={cx} y1={RC.CY} x2={k.x} y2={k.y} tone="warn" hl="rot" />
              </g>
              <g className="ropec__hand ropec__hand--q" data-angle={Number((m * theta).toFixed(4))}>
                <Arrow x1={cx} y1={RC.CY} x2={q.x} y2={q.y} tone="accent" hl="rot" />
              </g>
              <circle className="ropec__hub" cx={cx} cy={RC.CY} r={2.5} />
              <text className="ropec__freq" x={cx} y={RC.LY1} textAnchor="middle" data-hl="freq">
                θ{String.fromCharCode(0x2080 + i)} = {theta}
              </text>
              <text className="ropec__wave" x={cx} y={RC.LY2} textAnchor="middle">
                λ ≈ {fmt(ropeWavelength(i, TOY.d, TOY.base))}
              </text>
            </g>
          );
        })}
      </Board>
      <p className="ropec__read mono">
        <span className="ropec__key">
          <i className="cmp__sw cmp__sw--round viz-tone-accent" />q：位置 m = {m}
        </span>
        <span className="ropec__key">
          <i className="cmp__sw cmp__sw--round viz-tone-warn" />k：位置 n = {n}
        </span>
        <span data-ropec="delta">m − n = {m - n}</span>
        <span data-ropec="dot">
          q·k = <b>{dot.toFixed(3)}</b>
        </span>
      </p>
    </div>
  );
}
```

`src/components/viz/RopeExplorer.tsx`：

```tsx
import { Explorable } from './Explorable';
import RopeClocks from './RopeClocks';

/** 拖动 query 位置 m 和 key 位置 n，看每对维度怎么转、q·k 怎么变（rope 页「图示」） */
export default function RopeExplorer() {
  return (
    <Explorable
      label="RoPE：拖动 query 和 key 的位置，看每对维度旋转，以及 q·k 只随 m − n 变化"
      params={[
        { key: 'm', label: 'query 位置 m', min: 0, max: 48, initial: 6 },
        { key: 'n', label: 'key 位置 n', min: 0, max: 48, initial: 2 },
      ]}
    >
      {({ m, n }) => (
        <>
          <RopeClocks m={m} n={n} />
          <p className="ropec__note">
            玩具设定：d = 8（4 对维度）、b = 10<sup>4</sup>。q 和 k 的每一对都从 (1, 0) 出发，所以 q·k = Σ cos((m − n)·θ<sub>i</sub>)。把 m 和 n 同时加减同一个数，q·k 不变。
          </p>
        </>
      )}
    </Explorable>
  );
}
```

- [ ] **Step 8: 追加样式**

在 `src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- RoPE 旋转示意（RopeClocks / RopeExplorer） ---------- */
.ropec .viz-svg { max-width: 480px; margin-inline: auto; }
.ropec__dial { fill: none; stroke: var(--viz-muted); stroke-width: 1; }
.ropec__axis { stroke: var(--viz-muted); stroke-width: 1; stroke-dasharray: 2 3; }
.ropec__hand .viz-arrow__line { stroke-width: 2.2; stroke-opacity: 1; }
.ropec__hub { fill: var(--text-2); }
.viz-svg .ropec__wave { font-size: 10px; fill: var(--text-2); }
.ropec__read { display: flex; flex-wrap: wrap; gap: 4px 18px; margin: 10px 0 0; font-size: 0.85rem; }
.ropec__read b { color: var(--accent); }
.ropec__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

- [ ] **Step 9: 运行全部检查**

Run: `npx vitest run tests/unit/rope-clocks.test.tsx`
Expected: PASS，`Tests  3 passed (3)`。

Run: `npm run typecheck && npx vitest run`
Expected: typecheck 退出码 0；Vitest `Tests  200 passed (200)`（开始前 189 + 11）。

Run: `npm run build`
Expected: 成功，`7 page(s) built`（组件还没有页面用到）。

- [ ] **Step 10: 提交**

```bash
git add src/lib/rope.ts tests/unit/rope.test.ts src/components/viz/RopeClocks.tsx src/components/viz/RopeExplorer.tsx tests/unit/rope-clocks.test.tsx src/styles/viz.css
git commit -m "feat: RoPE rotation explorer figure"
```

---

### Task 2: rope 知识点（`apply_rope` 解法 + 页面 + E2E）

**推荐模型：** cheap（内容完整，照抄）

**Files:**
- Create: `solutions/position-encoding/rope.py`
- Create: `solutions/position-encoding/test_rope.py`
- Create: `tests/e2e/viz-helpers.ts`
- Create: `tests/e2e/rope.spec.ts`
- Modify: `tests/e2e/quiz-bank.spec.ts`、`tests/e2e/quiz-random.spec.ts`（整文件替换）
- Modify: `src/data/glossary.ts`
- Create: `src/content/topics/position-encoding/rope.mdx`

**Interfaces:**
- Consumes：Task 1 的 `RopeExplorer`（`@/components/viz/RopeExplorer`）；Plan 2b 的 `AnnotatedCode`（`@/components/code/AnnotatedCode.astro`，`src`、`region`）、`Callout`（`@/components/content/Callout.astro`，`type="warn|ask|ok"`）。
- Produces：
  - `solutions/position-encoding/rope.py`：`rope_cache(T, D, base=10000.0) -> (cos, sin)`（形状 `(T, D/2)`）、`apply_rope(x, cos, sin)`（`x: (B, H, T, D)`，相邻两维一对）、`rotate_half_rope(x, cos, sin)`（HF 写法，只给测试对照）。region `main`；`@step:1`–`@step:3`；`@hl` 依次是 `freq`、`rot`、`rot`；1 个 ⚠️、1 个 💡。
  - `tests/e2e/viz-helpers.ts`（Task 4、6、8 也用）：`expectFiguresFit(page)`、`tokenColor(page, token)`、`point(locator, mobile)`、`hydrate(page, figureSelector)`。
  - 页面 `/position-encoding/rope/`，7 道题，题目 id：`rope-relative-proof`、`rope-wavelength`、`rope-extension-compare`、`rope-qk-not-v`、`rope-partial`、`rope-impl-layout`、`rope-long-context-plan`。
  - 缩写：`RoPE` 加上 `topic: 'rope'`；新增 `PI`、`NTK`、`YaRN`、`GPT`、`FP32`。

- [ ] **Step 1: 确认 `rope` 这个模块名没有被已安装的包占用**

Run: `(test -x .venv/bin/python && .venv/bin/python || python3) -I -c "import importlib.util as u; print(u.find_spec('rope'))"`
Expected: `None`。如果打印出路径，说明环境里装了 PyPI 的 `rope`，先从 `.venv` 里卸掉它（它不是本项目的依赖）。

- [ ] **Step 2: 写失败的 pytest**

`solutions/position-encoding/test_rope.py`：

```python
import math

import pytest
import torch

from rope import apply_rope, rope_cache, rotate_half_rope


def rand(*shape, seed=0):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def test_cache_holds_the_frequency_ladder():
    cos, sin = rope_cache(T=5, D=8)
    assert cos.shape == sin.shape == (5, 4)
    angles = torch.atan2(sin[1], cos[1])  # 位置 1 的角度就是 θ_i
    torch.testing.assert_close(angles, torch.tensor([1.0, 0.1, 0.01, 0.001]))
    torch.testing.assert_close(cos[0], torch.ones(4))  # 位置 0 不转


def test_matches_complex_multiplication():
    # Meta 原版 Llama 的写法：相邻两维看成一个复数，乘以 e^{i·m·θ}
    B, H, T, D = 2, 3, 7, 16
    x = rand(B, H, T, D)
    cos, sin = rope_cache(T, D)
    z = torch.view_as_complex(x.reshape(B, H, T, D // 2, 2))
    expected = torch.view_as_real(z * torch.polar(torch.ones_like(cos), torch.atan2(sin, cos))).flatten(-2)
    torch.testing.assert_close(apply_rope(x, cos, sin), expected)


def test_rotation_keeps_every_pair_length():
    x = rand(1, 2, 6, 8)
    cos, sin = rope_cache(6, 8)
    y = apply_rope(x, cos, sin)
    pair_len = lambda t: t.reshape(*t.shape[:-1], -1, 2).norm(dim=-1)
    torch.testing.assert_close(pair_len(y), pair_len(x))


@pytest.mark.parametrize("shift", [1, 5, 17])
def test_scores_depend_only_on_relative_position(shift):
    D, T = 16, 40
    q, k = rand(D, seed=1), rand(D, seed=2)
    cos, sin = rope_cache(T, D)
    # 同一个 q、k 放到每个位置上：qs[m] 是位置 m 的 q，ks[n] 是位置 n 的 k
    qs = apply_rope(q.expand(1, 1, T, D), cos, sin)[0, 0]
    ks = apply_rope(k.expand(1, 1, T, D), cos, sin)[0, 0]
    scores = qs @ ks.T  # scores[m, n]
    m, n = 9, 3
    torch.testing.assert_close(scores[m + shift, n + shift], scores[m, n], rtol=1e-4, atol=1e-4)
    assert not torch.isclose(scores[m, n], scores[m, n + 1], atol=1e-3)


def test_rotate_half_is_the_same_rotation_after_reordering_dims():
    D = 8
    x = rand(1, 1, 4, D)
    cos, sin = rope_cache(4, D)
    # 偶数维放前一半、奇数维放后一半，就从「相邻配对」变成「隔 D/2 配对」
    perm = torch.cat((torch.arange(0, D, 2), torch.arange(1, D, 2)))
    torch.testing.assert_close(rotate_half_rope(x[..., perm], cos, sin), apply_rope(x, cos, sin)[..., perm])
    # 不重排直接混用，结果就不对
    assert not torch.allclose(rotate_half_rope(x, cos, sin), apply_rope(x, cos, sin))


def test_lowest_frequency_wavelength_for_head_dim_128():
    D = 128
    theta_min = 10000 ** (-(D - 2) / D)
    assert round(2 * math.pi / theta_min) == 54410
```

- [ ] **Step 3: 运行，确认失败**

Run: `npm run test:py -- solutions/position-encoding`
Expected: 收集阶段报错 `ModuleNotFoundError: No module named 'rope'`，`1 error`。

- [ ] **Step 4: 写解法**

`solutions/position-encoding/rope.py`：

```python
"""RoPE（rotary position embedding）：按位置旋转 q、k 的每一对维度。"""

import torch


# @region:main
def rope_cache(T, D, base=10000.0):
    # 每对维度一个角频率 θ_i = base^(−2i/D)，i = 0 … D/2 − 1
    inv_freq = base ** (-torch.arange(0, D, 2, dtype=torch.float32) / D)  # (D/2,) @hl:freq
    pos = torch.arange(T, dtype=torch.float32)  # (T,)
    angles = torch.outer(pos, inv_freq)  # (T, D/2)：位置 m 的第 i 对转 m·θ_i
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    # x: (B, H, T, D)；cos, sin: (T, D/2)，会广播到 (B, H, T, D/2)
    # @step:1 拆成 D/2 对：(x0, x1), (x2, x3), …
    # ⚠️ 这里是相邻两维配对（RoFormer、Meta 原版 Llama）。Hugging Face 的 Llama 用 `rotate_half`：第 i 维和第 i + D/2 维配对。两种写法差一个维度重排，加载别家权重时要相应重排 `W_q`、`W_k` 的输出维
    x1 = x[..., 0::2]  # (B, H, T, D/2)
    x2 = x[..., 1::2]
    # @step:2 每一对旋转 m·θ_i：(x1, x2) → (x1·cos − x2·sin, x1·sin + x2·cos)
    out1 = x1 * cos - x2 * sin  # @hl:rot
    out2 = x1 * sin + x2 * cos  # @hl:rot
    # @step:3 交错放回原位
    # 💡 只对 q、k 做，不对 v 做：位置信息只需要进入 attention 分数 $q^\top k$
    return torch.stack((out1, out2), dim=-1).flatten(-2)  # (B, H, T, D)
# @endregion


def rotate_half_rope(x, cos, sin):
    """Hugging Face Llama 的写法：第 i 维和第 i + D/2 维配对（测试里用来对照）。"""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
```

- [ ] **Step 5: 运行，确认通过**

Run: `npm run test:py -- solutions/position-encoding`
Expected: `8 passed`。

- [ ] **Step 6: 确认测试抓得住配对写错**

临时把 `apply_rope` 里的两行

```python
    x1 = x[..., 0::2]  # (B, H, T, D/2)
    x2 = x[..., 1::2]
```

改成前后两半配对（也就是 `rotate_half` 的写法）：

```python
    x1 = x[..., : x.shape[-1] // 2]  # (B, H, T, D/2)
    x2 = x[..., x.shape[-1] // 2 :]
```

Run: `npm run test:py -- solutions/position-encoding`
Expected: `3 failed, 5 passed`（`test_matches_complex_multiplication`、`test_rotation_keeps_every_pair_length`、`test_rotate_half_is_the_same_rotation_after_reordering_dims` 失败）。

改回原来的两行，再运行一次，Expected: `8 passed`。

- [ ] **Step 7: 写 E2E 共用函数和 rope 的 E2E**

`tests/e2e/viz-helpers.ts`（不以 `.spec.ts` 结尾，Playwright 不会把它当测试文件）：

```ts
import { expect, type Locator, type Page } from '@playwright/test';

/** 页面没有横向溢出，正文里的每个 figure 都在视口内 */
export async function expectFiguresFit(page: Page): Promise<void> {
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  expect(overflow, `横向溢出 ${overflow}px`).toBeLessThanOrEqual(1);
  const vw = page.viewportSize()!.width;
  const figures = await page.locator('.article figure').all();
  expect(figures.length, '页面上没有 figure').toBeGreaterThan(0);
  for (const fig of figures) {
    const b = (await fig.boundingBox())!;
    expect(b.x).toBeGreaterThanOrEqual(0);
    expect(b.x + b.width).toBeLessThanOrEqual(vw + 1);
  }
}

/** 主题变量解析成的颜色，格式和 getComputedStyle 一致（rgb(…)） */
export async function tokenColor(page: Page, token: string): Promise<string> {
  return page.evaluate((t) => {
    const probe = document.createElement('i');
    probe.style.color = getComputedStyle(document.documentElement).getPropertyValue(t);
    document.body.append(probe);
    const c = getComputedStyle(probe).color;
    probe.remove();
    return c;
  }, token);
}

/** 触发联动高亮：电脑上悬停，触屏上点一下 */
export async function point(target: Locator, mobile: boolean): Promise<void> {
  if (mobile) await target.tap();
  else await target.hover();
}

/** 等 client:visible 的岛水合完成（滚到可见，astro-island 去掉 ssr 属性），返回其中的 figure */
export async function hydrate(page: Page, figure: string): Promise<Locator> {
  const fig = page.locator(figure);
  await fig.scrollIntoViewIfNeeded();
  await expect(page.locator(`astro-island:has(${figure})`)).not.toHaveAttribute('ssr', '');
  return fig;
}
```

`tests/e2e/rope.spec.ts`。初始值 m = 6、n = 2 时，玩具设定（d = 8、θ = 1, 0.1, 0.01, 0.001，q、k 每对都是 (1, 0)）下 q·k = cos 4 + cos 0.4 + cos 0.04 + cos 0.004 = 2.267；m − n = 5 时是 3.160；m = n 时是 4.000：

```ts
import { expect, test } from '@playwright/test';
import { expectFiguresFit, hydrate, point } from './viz-helpers';

const URL = 'position-encoding/rope/';

test('the RoPE explorer rotates every pair and q·k only depends on m − n', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const delta = fig.locator('[data-ropec="delta"]');
  const dot = fig.locator('[data-ropec="dot"]');
  const fastest = fig.locator('[data-pair="0"] .ropec__hand--q');
  // 初始值 m = 6、n = 2：q·k = cos 4 + cos 0.4 + cos 0.04 + cos 0.004
  await expect(fig.locator('.ropec__dial')).toHaveCount(4);
  await expect(delta).toHaveText('m − n = 4');
  await expect(dot).toHaveText('q·k = 2.267');
  await expect(fastest).toHaveAttribute('data-angle', '6');

  const m = fig.getByLabel('query 位置 m');
  await m.focus();
  await m.press('ArrowRight'); // m = 7
  await expect(m).toHaveAttribute('aria-valuetext', '7');
  await expect(fastest).toHaveAttribute('data-angle', '7');
  await expect(fig.locator('[data-pair="3"] .ropec__hand--q')).toHaveAttribute('data-angle', '0.007');
  await expect(delta).toHaveText('m − n = 5');
  await expect(dot).toHaveText('q·k = 3.160');

  const n = fig.getByLabel('key 位置 n');
  await n.focus();
  await n.press('ArrowRight'); // n = 3：m − n 回到 4，q·k 也回到原值
  await expect(delta).toHaveText('m − n = 4');
  await expect(dot).toHaveText('q·k = 2.267');

  await n.press('Home'); // n = 0
  await m.focus();
  await m.press('Home'); // m = 0：两根指针重合
  await expect(dot).toHaveText('q·k = 4.000');
  expect(errors).toEqual([]);
});

test('the frequency line in the code lights up the four frequencies in the figure', async ({ page }, info) => {
  await page.goto(URL);
  const code = page.locator('figure.ac');
  await expect(code.locator('.ac__file')).toHaveText('solutions/position-encoding/rope.py');
  await expect(code.locator('.ac__ln[data-hl="rot"]')).toHaveCount(2);
  const line = code.locator('.ac__ln[data-hl="freq"]');
  await expect(line).toHaveCount(1);
  await line.scrollIntoViewIfNeeded();
  await point(line, info.project.name === 'mobile');
  await expect(line).toHaveAttribute('data-hl-on', '');
  await expect(page.locator('.ropec__freq[data-hl-on]')).toHaveCount(4);
});

test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});
```

- [ ] **Step 8: 把题库 E2E 里写死的数字改成从页面上数**

rope 页加了「开放」题，题型会从 4 种变成 5 种，题目从 5 道变成 12 道，手撕题从 1 道变成 2 道；后面每个知识点还会再变。`tests/e2e/quiz-bank.spec.ts` 整文件替换为：

```ts
import { expect, test } from '@playwright/test';

test('bank mode groups questions by type', async ({ page }) => {
  await page.goto('quiz/');
  await expect(page.getByRole('tab', { name: '题库模式' })).toHaveAttribute('aria-selected', 'true');
  // 每种出现过的题型一组，计数是全部题目数（具体数字由 samples.spec.ts 检查）
  const questions = page.locator('#bank-root .qi');
  const types = await questions.evaluateAll((els) => new Set(els.map((el) => (el as HTMLElement).dataset.type)).size);
  await expect(page.locator('[data-bank-group]')).toHaveCount(types);
  await expect(page.locator('[data-bank-count]')).toHaveText(String(await questions.count()));
  await expect(page.locator('#bank-root .qi .qi__src').first()).toHaveAttribute('href', /transformer\/attention-variants\/$/);
});

test('search narrows the list and hides empty groups', async ({ page }) => {
  await page.goto('quiz/');
  await page.getByLabel('搜索题目').fill('repeat_interleave');
  await expect(page.locator('[data-bank-count]')).toHaveText('1');
  await expect(page.locator('#bank-root .qi:visible')).toHaveCount(1);
  await expect(page.locator('#bank-root .qi:visible')).toHaveAttribute('data-qid', 'attn-variants-gqa-expand');
  await expect(page.locator('[data-bank-group]:visible')).toHaveCount(1);
});

test('module filter keeps matching questions', async ({ page }) => {
  await page.goto('quiz/');
  await page.getByLabel('按模块筛选').selectOption('transformer');
  await expect(page.locator('[data-bank-count]')).toHaveText('5');
});

test('answers follow read/test mode in bank', async ({ page }) => {
  await page.goto('quiz/');
  const first = page.locator('#bank-root .qi__answer').first();
  await expect(first).toHaveAttribute('open', '');
  await page.getByRole('button', { name: '自测' }).click();
  await expect(first).not.toHaveAttribute('open', '');
});

test('bank group headings carry an English key label', async ({ page }) => {
  await page.goto('quiz/');
  const h = page.locator('[data-bank-group] h2').first();
  await expect(h).toHaveAttribute('data-key', 'concept');
  expect(await h.evaluate((el) => getComputedStyle(el).borderTopWidth)).toBe('1px');
});
```

`tests/e2e/quiz-random.spec.ts` 整文件替换为：

```ts
import { expect, test } from '@playwright/test';

test('random mode deals every question once per round', async ({ page }) => {
  await page.goto('quiz/#random');
  await expect(page.getByRole('tab', { name: '随机模式' })).toHaveAttribute('aria-selected', 'true');
  // 一轮发完题库里的全部题目（具体数字由 samples.spec.ts 检查）
  const total = await page.locator('#bank-root .qi').count();
  await page.getByRole('button', { name: '开始', exact: true }).click();
  const progress = page.locator('[data-rand-progress]');
  await expect(progress).toHaveText(`1 / ${total}`);

  const answer = page.locator('[data-rand-slot] .qi__answer');
  await expect(answer).not.toHaveAttribute('open', '');
  // 用 data 属性定位，避免和题目里的 <summary>显示答案</summary> 混淆
  await page.locator('[data-rand-reveal]').click();
  await expect(answer).toHaveAttribute('open', '');

  const seen = new Set<string>();
  for (let i = 1; i <= total; i++) {
    await expect(progress).toHaveText(`${i} / ${total}`);
    seen.add((await page.locator('[data-rand-slot] .qi').getAttribute('data-qid'))!);
    await page.locator('[data-rand-next]').click();
  }
  expect(seen.size).toBe(total);
  await expect(page.getByText('本轮完成')).toBeVisible();
});

test('answers stay hidden in random mode even in read mode', async ({ page }) => {
  await page.goto('quiz/#random');
  await expect(page.locator('html')).toHaveAttribute('data-mode', 'read');
  await page.getByRole('button', { name: '开始', exact: true }).click();
  await expect(page.locator('[data-rand-slot] .qi__answer')).not.toHaveAttribute('open', '');
});

test('type filter limits the round', async ({ page }) => {
  await page.goto('quiz/#random');
  const coding = await page.locator('#bank-root .qi[data-type="手撕"]').count();
  await page.getByLabel('手撕', { exact: true }).check();
  await page.getByRole('button', { name: '开始', exact: true }).click();
  await expect(page.locator('[data-rand-progress]')).toHaveText(`1 / ${coding}`);
  await expect(page.locator('[data-rand-slot] .qi')).toHaveAttribute('data-type', '手撕');
});
```

- [ ] **Step 9: 运行 rope 的 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/rope.spec.ts`
Expected: FAIL，页面 `/position-encoding/rope/` 还不存在（404），6 个测试全部失败。跑完用 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 确认没有残留进程。

- [ ] **Step 10: 登记缩写**

在 `src/data/glossary.ts` 里，把 RoPE 条目

```ts
      desc: '按位置旋转 Q、K 的各对维度，使注意力分数里的位置信息只以相对位置 m−n 的形式出现。',
    },
    { term: 'TP', full: 'Tensor Parallelism', zh: '张量并行', desc: '把一层内的权重矩阵切分到多张卡上并行计算。' },
```

替换为：

```ts
      desc: '按位置旋转 Q、K 的各对维度，使注意力分数里的位置信息只以相对位置 m−n 的形式出现。',
      topic: 'rope',
    },
    {
      term: 'PI',
      full: 'Position Interpolation',
      zh: '位置插值',
      desc: '把位置 m 线性压缩成 m/s 再做 RoPE，让扩展后的位置落回训练时见过的角度范围；需要少量微调。',
      topic: 'rope',
    },
    {
      term: 'NTK',
      full: 'Neural Tangent Kernel',
      zh: '神经正切核',
      desc: '分析宽网络训练动态的理论工具。NTK-aware 插值借用它的直觉：改大 RoPE 的 base，高频维度基本不变，低频维度被插值。',
      topic: 'rope',
    },
    {
      term: 'YaRN',
      full: 'Yet another RoPE extensioN method',
      zh: 'YaRN 长度扩展',
      desc: '按每对维度的波长分段插值 RoPE，并给 attention logits 加温度系数，用少量微调扩展上下文长度。',
      topic: 'rope',
    },
    {
      term: 'GPT',
      full: 'Generative Pre-trained Transformer',
      zh: '生成式预训练 Transformer',
      desc: '只有 decoder 的自回归语言模型路线；GPT-J、GPT-NeoX 等开源模型沿用了这个名字。',
    },
    { term: 'TP', full: 'Tensor Parallelism', zh: '张量并行', desc: '把一层内的权重矩阵切分到多张卡上并行计算。' },
```

再把数组结尾

```ts
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

替换为：

```ts
    {
      term: 'FP32',
      full: '32-bit floating point (single precision)',
      zh: '32 位单精度浮点数',
      desc: '1 位符号、8 位指数、23 位尾数。混合精度训练里用它保存主参数和优化器状态。',
    },
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

- [ ] **Step 11: 写知识点**

`src/content/topics/position-encoding/rope.mdx`：

````mdx
---
title: RoPE 旋转位置编码
module: position-encoding
order: 3
summary: 把 q、k 的每两维看成一个平面向量，按 token 的位置旋转相应的角度，让 attention 分数只依赖相对位置
keyPoints:
  - 第 $i$ 对维度按频率 $\theta_i = b^{-2i/d}$ 旋转（$b$ 常取 10000）：高频对分辨相邻 token，低频对覆盖长距离
  - $(R_m q)^\top (R_n k) = q^\top R_{n-m}\, k$：分数只依赖 $m-n$，但每个 token 仍按自己的绝对位置旋转
  - 只旋转 q 和 k，不旋转 v；KV cache 里存的是旋转后的 k
  - 低频维度在训练长度内转不满一圈，超出训练长度会遇到没见过的角度，这是直接外推失败的根源
  - PI 线性压缩位置；NTK-aware 改大 base；YaRN 按波长分段插值，并给 attention 加温度
stats:
  - { value: "m − n", label: "q·k 只依赖相对位置" }
  - { value: "≈ 5.4 万", label: "最低频一对的波长（d_h = 128、b = 10⁴，单位 token）" }
  - { value: "18 / 64", label: "训练长度 4096 时转不满一圈的维度对" }
questions:
  - id: rope-relative-proof
    type: 概念
    q: 证明 RoPE 之后 $q_m^\top k_n$ 只依赖相对位置 $m-n$。RoPE 算绝对位置编码，还是相对位置编码？
    a: |
      **二维。** 旋转矩阵满足 $R(\alpha)^\top = R(-\alpha)$、$R(\alpha)R(\beta) = R(\alpha+\beta)$，所以

      $$
      \big(R(m\theta)q\big)^\top \big(R(n\theta)k\big) = q^\top R(-m\theta)R(n\theta)\,k = q^\top R\big((n-m)\theta\big)\,k
      $$

      **$d$ 维。** $R_m = \mathrm{diag}\big(R(m\theta_0), \dots, R(m\theta_{d/2-1})\big)$ 是分块对角矩阵，每一块都满足上式，所以 $q_m^\top k_n = q^\top R_{n-m}\,k$。

      **复数写法更短。** 把第 $i$ 对看成 $\tilde q_i = q_{2i} + \mathrm{i}\,q_{2i+1}$，RoPE 就是乘以 $e^{\mathrm{i}m\theta_i}$：$q_m^\top k_n = \mathrm{Re}\sum_i \tilde q_i\,\overline{\tilde k_i}\,e^{\mathrm{i}(m-n)\theta_i}$。

      **绝对还是相对？** 实现方式是绝对的：每个 token 只按自己的位置旋转一次，不需要额外的相对位置偏置表。起作用的方式是相对的：分数里位置只以 $m-n$ 出现。正因为如此，它能直接配合 KV cache 使用。

      追问时可以补一句：「只依赖 $m-n$」说的是单层的 attention 分数。整个模型并不严格平移不变，因果 mask 本身就会泄露位置信息，这也是不加位置编码（NoPE）的 decoder 仍然能工作的原因。
  - id: rope-wavelength
    type: 计算
    q: $d_h = 128$、$b = 10^4$ 时，RoPE 最高频和最低频那一对的波长各是多少个 token？训练长度 4096 时，有多少对维度在训练中转不满一圈？换成 Llama 3 的 $b = 5\times10^5$ 呢？
    a: |
      波长是转一整圈需要的 token 数：$\lambda_i = 2\pi/\theta_i = 2\pi\,b^{2i/d}$。

      - 最高频 $i = 0$：$\lambda_0 = 2\pi \approx 6.3$，与 $b$ 无关。
      - 最低频 $i = 63$：$\lambda_{63} = 2\pi\cdot 10^{4\times126/128} \approx 5.4\times10^4$。
      - $\lambda_i > 4096 \iff 10^{i/16} > 4096/(2\pi) \approx 652 \iff i > 45.03$，即 $i = 46,\dots,63$，共 **18 对**（36 维）。

      $b = 5\times10^5$ 时，$\lambda_{63} \approx 2.6\times10^6$；在 4096 内转不满一圈的变成 32 对（$i \ge 32$），在 8192 内是 29 对。

      怎么解读：这些低频维度在训练中只见过一段弧。推理时位置超出训练长度，它们就转到训练中从没出现过的角度，attention 分数随之失真，这是直接外推失败的主要原因。YaRN 正是按 $L/\lambda_i$（训练长度内转了几圈）把维度分段处理。调大 $b$ 会降低除 $\theta_0$ 以外的所有频率、拉长波长；Llama 3 把 $b$ 调到 500000，用来更好地支持长上下文。
  - id: rope-extension-compare
    type: 对比
    q: PI、NTK-aware 插值、YaRN 分别怎么改 RoPE？各自的问题是什么？
    a: |
      设训练长度 $L$、目标长度 $L' = sL$。

      - **PI**：位置 $m \to m/s$，等价于所有 $\theta_i$ 除以 $s$。角度全部落回训练范围；但高频维度也被压缩，相邻 token 的角度差缩小 $s$ 倍，局部位置分辨率下降，需要微调（论文在 1000 步以内把 LLaMA 扩到 32768）。
      - **NTK-aware**：不动位置，把 base 改成 $b' = b\cdot s^{d/(d-2)}$。最高频 $\theta_0 = 1$ 不变，最低频恰好变成 $\theta/s$，中间的缩放比例按几何级数从 1 过渡到 $1/s$：高频外推、低频插值。问题是中间频段仍有一部分在外推。例如 $d = 128$、$s = 8$ 时，$b' \approx 8.27\times10^4$。
      - **YaRN**：按 $r_i = L/\lambda_i$ 分三段：$r_i < \alpha$ 的维度全插值（$\theta_i/s$），$r_i > \beta$ 的维度不动，中间线性过渡；Llama 系列取 $\alpha = 1$、$\beta = 32$。另外把 attention logits 乘以 $1/t$，$\sqrt{1/t} = 0.1\ln s + 1$（论文对 LLaMA 拟合的经验式，$s = 8$ 时 $1/t \approx 1.46$）。论文报告比之前的方法少用 10 倍 token、少 2.5 倍训练步数。

      共同点：都承认问题出在没转满一圈的低频维度上，区别只在于怎么对待不同频段。面试时能把这条主线讲清楚，比背公式更重要。
  - id: rope-qk-not-v
    type: 概念
    q: RoPE 为什么只作用于 q、k，不作用于 v？KV cache 里存的是旋转前还是旋转后的 k？
    a: |
      - 位置只需要影响「看谁」，也就是分数 $q^\top k$。$v$ 是被加权求和的内容；如果也旋转 $v$，输出 $\sum_n a_{mn} R_n v_n$ 会带上每个 key 的绝对位置，相对性就没有了，下一层还得想办法「转回来」。
      - KV cache 存**旋转后**的 $k$。位置 $n$ 的 $k_n$ 只按自己的 $n$ 旋转一次，之后每一步解码都直接复用：分数只依赖 $m-n$，不会因为当前位置 $m$ 变了就要重算。$v$ 不旋转，原样缓存。
      - 易错点：带 KV cache 解码时，新 token 的位置是**已经缓存的长度**，不是 0。位置传错不会报错，只会让输出悄悄变差。
      - 和 MLA 的冲突：MLA 想把 $k$ 的上投影矩阵吸收进 $q$ 的投影，但 $q^\top R_{n-m}k$ 中间夹着随位置变化的 $R_{n-m}$，矩阵乘法不能交换顺序，吸收就失效了。DeepSeek-V2 的解法是解耦 RoPE：另用一小段维度单独承载 RoPE，其余维度不旋转。
  - id: rope-partial
    type: 概念
    q: 什么是 partial RoPE？为什么有的模型只旋转一部分维度？
    a: |
      partial RoPE 只旋转每个 head 的一部分维度，其余维度不带位置信息，相当于留出一些 NoPE 通道。

      - GPT-NeoX-20B 只旋转前 25% 的维度，论文说初步实验里这样在效果和计算效率之间最平衡。
      - DeepSeek-V2 的 MLA 为了矩阵吸收，每个 head 的 query / key 由不旋转的部分和单独的 RoPE 部分（$d_h^R = d_h/2 = 64$ 维）拼接而成。
      - 一种解释来自 Barbero 等（2024）对 Gemma 7B 的分析：最高频的维度被用来构造纯按位置的注意力模式；最低频的维度在常见距离内几乎不转，更多用来承载语义。他们提出 p-RoPE，去掉最低的一部分频率（$p$ 是保留的比例，$p = 0$ 就是 NoPE），在 Gemma 2B 上 $p = 0.75$ 的验证 perplexity 略低于标准 RoPE。论文也提醒：perplexity 更低不等于下游任务更好。

      权衡：不旋转的维度不受「位置超出训练范围」的影响；代价是用来分辨位置的维度变少了，所以通常只拿出一部分维度。
  - id: rope-impl-layout
    type: 手撕
    q: 用 PyTorch 实现 `apply_rope(x, cos, sin)`。「相邻两维配对」和 Hugging Face 的 `rotate_half`（前后两半配对）有什么区别？
    a: |
      ```python
      def apply_rope(x, cos, sin):       # x: (..., T, D)；cos, sin: (T, D/2)
          x1, x2 = x[..., 0::2], x[..., 1::2]
          out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
          return out.flatten(-2)

      def rotate_half(x):                # 第 i 维和第 i + D/2 维配对
          x1, x2 = x.chunk(2, dim=-1)
          return torch.cat((-x2, x1), dim=-1)
      # 用法：x * cat(cos, cos) + rotate_half(x) * cat(sin, sin)
      ```

      两种写法是**同一个旋转，只差一个固定的维度重排**（偶数维放前一半、奇数维放后一半）。从头训练时用哪种都行，因为 $W_q$、$W_k$ 会学出对应的排列；但用一种写法训练的权重换到另一种实现上，必须先重排 $W_q$、$W_k$ 的输出维，Hugging Face 把 Meta 原版 Llama 权重转过来时做的就是这件事。不重排直接混用不会报错，只是效果变差，很难排查。

      另一个坑是精度：位置乘频率 $m\theta_i$ 要用 FP32 算。BF16 只有 8 位有效二进制位，256 以上的整数就不能精确表示，2048–4096 之间相邻可表示值相差 16，角度会被量化。
  - id: rope-long-context-plan
    type: 开放
    q: 一个在 4K 长度上训练的模型，要支持 32K 上下文，你会怎么做？怎么验证效果？
    a: |
      1. **先定位置方案。** (a) 调大 base 后在长数据上继续训练（Llama 3 预训练就用 $b = 5\times10^5$）；(b) 用 PI 或 YaRN，$s = 8$，再做少量长文本微调。YaRN 不动高频维度，短文本能力掉得更少，所需数据也更少。只在推理时改缩放、完全不训练也能用一些，但一般不如继续训练。
      2. **数据。** 长文档（书、代码仓库、长对话）按比例混入，同时保留短数据，防止短上下文能力退化；可以分几个阶段逐步加长。
      3. **工程。** 32K 下 attention 的计算随长度平方增长，激活显存也大，需要 FlashAttention、activation checkpointing，以及按序列切分的并行（context parallel）。
      4. **验证。** 看 perplexity 随位置的曲线在 4K 之后是否上翘；做大海捞针类的检索测试；做长文档问答和多跳推理；同时回归短上下文的 benchmark，确认没有退化。

      追问「为什么不一开始就训 32K」：长序列的 attention 成本按平方增长，高质量长文本又少，所以通常先在短序列上训练大部分 token，最后再扩展长度。
related: [attention-variants]
papers:
  - { title: "Attention Is All You Need", arxiv: "1706.03762", year: 2017 }
  - { title: "RoFormer: Enhanced Transformer with Rotary Position Embedding", arxiv: "2104.09864", year: 2021 }
  - { title: "GPT-NeoX-20B: An Open-Source Autoregressive Language Model", arxiv: "2204.06745", year: 2022 }
  - { title: "Extending Context Window of Large Language Models via Positional Interpolation", arxiv: "2306.15595", year: 2023 }
  - { title: "YaRN: Efficient Context Window Extension of Large Language Models", arxiv: "2309.00071", year: 2023 }
  - { title: "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model", arxiv: "2405.04434", year: 2024 }
  - { title: "The Llama 3 Herd of Models", arxiv: "2407.21783", year: 2024 }
  - { title: "Round and Round We Go! What makes Rotary Positional Encodings useful?", arxiv: "2410.06205", year: 2024 }
reviewed: false
updated: 2026-12-15
---
import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import RopeExplorer from '@/components/viz/RopeExplorer';

## 直觉

不加 mask 的 attention 对位置不敏感：把输入 token 打乱，每个 token 的输出只是跟着换了位置。所以位置信息必须另外放进模型。

早期做法是把位置向量**加**到输入上（sinusoidal 或可学习的）。这样位置和内容在 $q^\top k$ 里搅在一起，展开后有内容–内容、内容–位置、位置–位置几项。我们真正想要的是：位置 $m$ 的 query 和位置 $n$ 的 key 之间的分数，只取决于两者的内容和<mark>相对距离 $m-n$</mark>。

RoPE 的出发点是平面上的一个事实：两个向量各自旋转 $\alpha$ 和 $\beta$ 之后，内积只取决于夹角的变化，也就是只依赖 $\alpha-\beta$。于是：

- 把 $q$、$k$ 的 $d$ 维拆成 $d/2$ 对，每一对看成一个平面向量；
- 位置 $m$ 的 token，第 $i$ 对旋转 $m\theta_i$；
- 旋转不改变长度，只改变方向：内容留在模长和初始方向里，位置变成转过的角度。

不同的对用不同的频率 $\theta_i = b^{-2i/d}$，从 1 一路降到约 $1/b$。就像钟表的秒针、分针和时针：高频对转得快，能分辨相邻的 token；低频对转得慢，负责长距离。

RoPE 没有可学习的参数，在每一层 attention 里作用于 $q$ 和 $k$。它天然适配 KV cache：新 token 的 $k$ 按自己的位置旋转一次就存进 cache，之后不用再改。

## 图示

下面是 $d = 8$ 的玩具版本：4 对维度，频率依次是 1、0.1、0.01、0.001。每个钟面是一对维度，主色指针是位置 $m$ 上的 $q$，琥珀色指针是位置 $n$ 上的 $k$。拖动两个滑块：

<RopeExplorer client:visible />

- 只拖 $m$：最左边的钟（$\theta_0 = 1$）每前进一个位置转约 57°，几步就转一圈；最右边的钟（$\theta_3 = 0.001$）拖满 48 个位置也只转了约 2.75°。
- 记下 $q\cdot k$，再把 $m$ 和 $n$ 同时加上同一个数：每个钟面上的两根指针一起转，夹角不变，$q\cdot k$ 也不变。
- 设想训练长度只有 48：最右边那对在训练中只见过 0° 到 2.75° 这一小段角度，位置一旦超过 48，就会转到从没见过的角度。这就是长度外推问题的缩影，见下一节。

## 推导

**二维。** 记 $R(\alpha) = \begin{pmatrix}\cos\alpha & -\sin\alpha \\ \sin\alpha & \cos\alpha\end{pmatrix}$。旋转矩阵满足 $R(\alpha)^\top = R(-\alpha)$、$R(\alpha)R(\beta) = R(\alpha+\beta)$，所以

$$
\big(R(m\theta)\,q\big)^\top \big(R(n\theta)\,k\big) = q^\top R\big((n-m)\theta\big)\,k
$$

**$d$ 维。** 把 $d$ 维拆成 $d/2$ 对，用分块对角矩阵

$$
R_m = \mathrm{diag}\big(R(m\theta_0),\, R(m\theta_1),\, \dots,\, R(m\theta_{d/2-1})\big), \qquad \theta_i = b^{-2i/d}
$$

每一块都满足上式，所以 $q_m^\top k_n = (R_m q)^\top (R_n k) = q^\top R_{n-m}\,k$：位置只以 $n-m$ 的形式出现。

**复数形式。** 把第 $i$ 对看成复数 $\tilde x_i = x_{2i} + \mathrm{i}\,x_{2i+1}$，RoPE 就是乘以 $e^{\mathrm{i}m\theta_i}$：

$$
q_m^\top k_n = \mathrm{Re}\sum_{i=0}^{d/2-1} \tilde q_i\,\overline{\tilde k_i}\;e^{\mathrm{i}(m-n)\theta_i}
$$

**计算量。** $R_m$ 很稀疏，不用真的做矩阵乘法：预先算好 $\cos(m\theta_i)$、$\sin(m\theta_i)$ 两张 $(T, d/2)$ 的表，每个元素只做两次乘法和一次加减，开销是 $O(Td)$，相对 attention 本身可以忽略。

**波长与外推。** 第 $i$ 对转一整圈需要 $\lambda_i = 2\pi/\theta_i = 2\pi\,b^{2i/d}$ 个 token。$d_h = 128$、$b = 10^4$ 时 $\lambda_0 \approx 6.3$、$\lambda_{63} \approx 5.4\times10^4$。训练长度 $L = 4096$ 时，$i \ge 46$ 的 18 对维度在训练中没转满一圈，只见过一段弧；推理位置超过 $L$ 后，它们会出现训练中没见过的角度。

扩展上下文的三种常见改法（目标长度 $L' = sL$）：

- **PI**：把位置线性压缩成 $m/s$，等价于所有 $\theta_i$ 除以 $s$。角度全部落回训练范围，但高频维度也被压缩，相邻 token 的角度差缩小 $s$ 倍，需要微调来适应。
- **NTK-aware**：不动位置，改大 base：$b' = b\cdot s^{d/(d-2)}$。最高频 $\theta_0 = 1$ 不变，最低频恰好变成原来的 $1/s$：高频外推、低频插值。
- **YaRN**：按 $r_i = L/\lambda_i$（训练长度内转了几圈）分段：没转满一圈的维度全插值，转了很多圈的维度不动，中间线性过渡；再给 attention logits 乘一个温度系数。

<Callout type="ask">
partial RoPE（只旋转一部分维度）、NoPE 与交错 NoPE，以及 PI / NTK / YaRN 的细节，会在第二阶段位置编码模块的知识点里单独展开。这里记住一条主线：**外推的麻烦出在没转满一圈的低频维度上**，各种方法的区别在于怎么对待不同的频段。
</Callout>

## 手撕

先预计算 $\cos(m\theta_i)$ 和 $\sin(m\theta_i)$，再对每一对维度做二维旋转。带琥珀色竖线的代码行和「图示」联动：`inv_freq` 那一行对应钟面下方的 $\theta_i$，`out1`、`out2` 两行对应旋转后的指针。

<AnnotatedCode src="position-encoding/rope.py" region="main" />

测试（`solutions/position-encoding/test_rope.py`）检查五件事：频率表正确；和复数乘法的写法结果一致；旋转不改变每一对的长度；同时平移 $m$、$n$ 不改变分数；`rotate_half` 写法在重排维度之后和本实现相同。

<Callout type="warn">
加载别人的权重时，先确认 RoPE 是「相邻两维配对」还是「前后两半配对」。两种写法混用不会报错，只会让效果悄悄变差。
</Callout>
````

- [ ] **Step 12: 构建并检查页面**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected: typecheck 退出码 0；Vitest `Tests  200 passed (200)`；pytest `19 passed`；构建成功，`9 page(s) built`（新增 `/position-encoding/` 和 `/position-encoding/rope/`）。构建失败并提示缩写没有登记时，回到 Step 10 对照。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/rope.spec.ts tests/e2e/quiz-bank.spec.ts tests/e2e/quiz-random.spec.ts`
Expected: 全部通过（rope 6 个，desktop 和 mobile 各 3 个）。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected: 全部通过，0 failed（`smoke.spec.ts` 会爬到新页面，检查 KaTeX 和手机上的横向溢出）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 人工看一遍**

`npm run preview`（4399 端口，只监听本机），打开 `http://localhost:4399/position-encoding/rope/`：
- 1280 宽和 390 宽（浏览器开发者工具的设备模式）各看一次，亮色、暗色各看一次：4 个钟面不挤、文字可读，q（主色）和 k（警示色）两根指针分得清。
- 拖动两个滑块，指针转动、读数更新；把 m 和 n 一起加 1，`q·k` 不变。
- 鼠标移到代码里 `inv_freq` 那一行，图里的 4 个 θ 一起高亮。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 14: 提交**

```bash
git add solutions/position-encoding/rope.py solutions/position-encoding/test_rope.py tests/e2e/viz-helpers.ts tests/e2e/rope.spec.ts tests/e2e/quiz-bank.spec.ts tests/e2e/quiz-random.spec.ts src/data/glossary.ts src/content/topics/position-encoding/rope.mdx
git commit -m "feat: rope topic with an apply_rope solution, tests and E2E"
```

---

### Task 3: ZeRO 分片面板和 FSDP 分步图（`ZeroShards` + `FsdpStepper`）

**推荐模型：** cheap（代码完整，照抄）

**Files:**
- Create: `src/lib/zero.ts`
- Create: `tests/unit/zero.test.ts`
- Create: `src/components/viz/ZeroShards.tsx`
- Create: `src/components/viz/FsdpStepper.tsx`
- Create: `tests/unit/zero-figures.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加三节）

**Interfaces:**
- Consumes（Plan 2a）：`Board`、`Block`（`x, y, w, h, tone, hl, label, cells, dashed, className`）、`Stepper`（`./Stepper`，`label`、`steps: StepDef[]`、`children: (step) => ReactNode`）。
- Produces（Task 4 用）：
  - `src/lib/zero.ts`：`ZeroStage = 0 | 1 | 2 | 3`、`ZeroState = 'param' | 'grad' | 'optim'`、`ZERO_STATES`、`BYTES_PER_PARAM`、`isSharded(stage, state)`、`zeroBytesPerParam(stage, gpus)`、`zeroCommPerParam(stage)`、`CellState`、`FsdpFrame`、`FSDP_STEP_COUNT = 7`、`fsdpFrame(step, gpus = 4)`、`heldCount(row)`、几何 `ZS`、`FS`。
  - `ZeroShards`（默认导出，props `{ name: string; stage: ZeroStage; gpus: number }`）：没切分的状态是 `g.zs__full`（灰色），切分的状态是 `g.zs__absent`（虚线框）加本卡那一格 `g.zs__own`（主色）；三种状态的 `data-hl` 是 `param`、`grad`、`optim`；底部 `.zs__val` 读数（例如 `4Ψ（DDP 的 25%）`）。
  - `FsdpStepper`（默认导出，无 props）：7 步；色条 `g.fsdp__band` 在 all-gather 那几步 `data-hl="ag"`、reduce-scatter 那一步 `data-hl="rs"`；`.fsdp__held` 读数 `每卡持有：W x/4 · ∇W y/4`。也导出 `FSDP_STEPS`、`FsdpStepFigure({ step })`。
  - `viz.css` 的通用规则：`tone="accent"` 的 `Block` 上的标签用 `var(--on-accent)`（Task 5、7 的图也靠它）。

- [ ] **Step 1: 写纯函数的失败测试**

`tests/unit/zero.test.ts`。ZeRO 论文的例子：7.5B 参数、64 卡、$K = 12$，每卡 120 / 31.4 / 16.6 / 1.88 GB：

```ts
import { describe, expect, it } from 'vitest';
import { fsdpFrame, FSDP_STEP_COUNT, heldCount, isSharded, zeroBytesPerParam, zeroCommPerParam } from '../../src/lib/zero';

describe('zeroBytesPerParam', () => {
  it('reproduces the ZeRO paper numbers for 7.5B parameters on 64 GPUs', () => {
    const gb = (stage: 0 | 1 | 2 | 3) => (7.5e9 * zeroBytesPerParam(stage, 64)) / 1e9;
    expect(gb(0)).toBeCloseTo(120, 6);
    expect(gb(1)).toBeCloseTo(31.4, 1);
    expect(gb(2)).toBeCloseTo(16.6, 1);
    expect(gb(3)).toBeCloseTo(1.875, 6);
  });
  it('gives 16, 7, 5.5 and 4 bytes per parameter on 4 GPUs', () => {
    expect([0, 1, 2, 3].map((s) => zeroBytesPerParam(s as 0 | 1 | 2 | 3, 4))).toEqual([16, 7, 5.5, 4]);
  });
  it('rejects a non-integer GPU count', () => {
    expect(() => zeroBytesPerParam(1, 0)).toThrow('gpus must be a positive integer');
  });
});

describe('isSharded / zeroCommPerParam', () => {
  it('shards optimizer states, then gradients, then parameters', () => {
    expect([0, 1, 2, 3].map((s) => isSharded(s as 0 | 1 | 2 | 3, 'optim'))).toEqual([false, true, true, true]);
    expect([0, 1, 2, 3].map((s) => isSharded(s as 0 | 1 | 2 | 3, 'grad'))).toEqual([false, false, true, true]);
    expect([0, 1, 2, 3].map((s) => isSharded(s as 0 | 1 | 2 | 3, 'param'))).toEqual([false, false, false, true]);
  });
  it('costs 2Ψ per step up to ZeRO-2 and 3Ψ for ZeRO-3', () => {
    expect([0, 1, 2, 3].map((s) => zeroCommPerParam(s as 0 | 1 | 2 | 3))).toEqual([2, 2, 2, 3]);
  });
});

describe('fsdpFrame', () => {
  const held = (step: number) => {
    const f = fsdpFrame(step);
    return [heldCount(f.param[0]), heldCount(f.grad[0])];
  };
  it('gathers parameters before forward and backward, and keeps only one shard otherwise', () => {
    expect(Array.from({ length: FSDP_STEP_COUNT }, (_, s) => held(s))).toEqual([
      [1, 0],
      [4, 0],
      [1, 0],
      [4, 0],
      [4, 4],
      [1, 1],
      [1, 1],
    ]);
  });
  it('names the collective of each step', () => {
    expect(Array.from({ length: FSDP_STEP_COUNT }, (_, s) => fsdpFrame(s).collective)).toEqual([
      null,
      'all-gather',
      null,
      'all-gather',
      null,
      'reduce-scatter',
      null,
    ]);
  });
  it('keeps GPU g on shard g after reduce-scatter and marks the update on that shard', () => {
    const rs = fsdpFrame(5);
    expect(rs.grad.map((row) => row.indexOf('new'))).toEqual([0, 1, 2, 3]);
    expect(fsdpFrame(6).param.map((row) => row.indexOf('new'))).toEqual([0, 1, 2, 3]);
  });
  it('rejects steps outside the range', () => {
    expect(() => fsdpFrame(7)).toThrow('step must be in [0, 6]');
  });
});
```

- [ ] **Step 2: 运行，确认失败**

Run: `npx vitest run tests/unit/zero.test.ts`
Expected: FAIL，找不到 `../../src/lib/zero`。

- [ ] **Step 3: 实现 `src/lib/zero.ts`**

```ts
/** ZeRO 级别；0 表示普通 DDP（什么都不切） */
export type ZeroStage = 0 | 1 | 2 | 3;

/** 模型状态：参数、梯度、优化器状态 */
export type ZeroState = 'param' | 'grad' | 'optim';
export const ZERO_STATES: readonly ZeroState[] = ['param', 'grad', 'optim'];

/**
 * 混合精度 Adam 每个参数占的字节：BF16 / FP16 参数 2、梯度 2，
 * 优化器状态 K = 12（FP32 主参数、一阶矩、二阶矩各 4）。合计 16，见 ZeRO 论文。
 */
export const BYTES_PER_PARAM: Readonly<Record<ZeroState, number>> = { param: 2, grad: 2, optim: 12 };

/** 第 stage 级 ZeRO 是否切分这一种状态：1 切优化器状态，2 再切梯度，3 再切参数 */
export function isSharded(stage: ZeroStage, state: ZeroState): boolean {
  const from: Record<ZeroState, ZeroStage> = { optim: 1, grad: 2, param: 3 };
  return stage >= from[state];
}

/** 每张卡上、每个参数平均占的模型状态字节数（gpus = 数据并行的卡数 N） */
export function zeroBytesPerParam(stage: ZeroStage, gpus: number): number {
  if (!Number.isInteger(gpus) || gpus < 1) throw new Error(`zeroBytesPerParam: gpus must be a positive integer, got ${gpus}`);
  return ZERO_STATES.reduce((s, st) => s + BYTES_PER_PARAM[st] / (isSharded(stage, st) ? gpus : 1), 0);
}

/**
 * 每一步训练每张卡的通信量，单位是 Ψ（参数个数）个元素，按 ZeRO 论文的口径（忽略 (N−1)/N）：
 * DDP 的 all-reduce = reduce-scatter + all-gather = 2Ψ；ZeRO-1/2 同样是 2Ψ；
 * ZeRO-3 在 forward、backward 前各 all-gather 一次参数，再 reduce-scatter 梯度，共 3Ψ。
 */
export function zeroCommPerParam(stage: ZeroStage): number {
  return stage === 3 ? 3 : 2;
}

/** 分步图里一个分片格子的状态：不在本卡 / 本卡持有 / 这一步刚出现或刚改变 */
export type CellState = 'absent' | 'held' | 'new';

export interface FsdpFrame {
  /** param[g][j]：GPU g 上参数第 j 个分片的状态 */
  param: CellState[][];
  /** grad[g][j]：GPU g 上梯度第 j 个分片的状态 */
  grad: CellState[][];
  /** 这一步的集合通信；只计算、不通信时为 null */
  collective: 'all-gather' | 'reduce-scatter' | null;
  /** 分步图下方色条上的文字 */
  band: string;
}

/** FSDP（FULL_SHARD，即 ZeRO-3）一层的分步过程，共 7 步 */
export const FSDP_STEP_COUNT = 7;

/** 第 step 步（0 起）时各卡的参数 / 梯度分片状态 */
export function fsdpFrame(step: number, gpus = 4): FsdpFrame {
  if (!Number.isInteger(step) || step < 0 || step >= FSDP_STEP_COUNT) throw new Error(`fsdpFrame: step must be in [0, ${FSDP_STEP_COUNT - 1}], got ${step}`);
  const grid = (f: (g: number, j: number) => CellState) => Array.from({ length: gpus }, (_, g) => Array.from({ length: gpus }, (_, j) => f(g, j)));
  const own = (mine: CellState, others: CellState) => grid((g, j) => (g === j ? mine : others));
  const none = grid(() => 'absent');
  switch (step) {
    case 0:
      return { param: own('held', 'absent'), grad: none, collective: null, band: '常驻：每卡只存自己的 1/4' };
    case 1:
      return { param: own('held', 'new'), grad: none, collective: 'all-gather', band: 'all-gather 参数' };
    case 2:
      return { param: own('held', 'absent'), grad: none, collective: null, band: 'forward 计算，算完释放' };
    case 3:
      return { param: own('held', 'new'), grad: none, collective: 'all-gather', band: 'all-gather 参数' };
    case 4:
      return { param: grid(() => 'held'), grad: grid(() => 'new'), collective: null, band: 'backward 计算本地梯度' };
    case 5:
      return { param: own('held', 'absent'), grad: own('new', 'absent'), collective: 'reduce-scatter', band: 'reduce-scatter 梯度' };
    default:
      return { param: own('new', 'absent'), grad: own('held', 'absent'), collective: null, band: '优化器只更新本卡分片' };
  }
}

/** 一张卡持有几个分片（absent 以外的格子数） */
export function heldCount(row: CellState[]): number {
  return row.filter((c) => c !== 'absent').length;
}

/** ZeroShards 面板的几何（SVG 坐标）：宽、高、左侧标签宽、GPU 列宽与间距、各行的 y 与高（高度按每参数字节数 ×4） */
export const ZS = {
  W: 132,
  H: 92,
  LEFT: 16,
  COL: 26,
  GAP: 4,
  rows: { param: { y: 16, h: 8 }, grad: { y: 28, h: 8 }, optim: { y: 40, h: 48 } } as Record<ZeroState, { y: number; h: number }>,
} as const;

/** FsdpStepFigure 的几何：宽、高、GPU 列起点 / 间距 / 列宽，两行的 y、格子高，色条 y / 高，底部文字 y */
export const FS = { W: 320, H: 124, X0: 44, STEP: 68, COL: 60, PY: 20, GY: 44, CH: 14, BY: 70, BH: 20, TY: 112 } as const;
```

- [ ] **Step 4: 运行，确认通过**

Run: `npx vitest run tests/unit/zero.test.ts`
Expected: PASS，`Tests  9 passed (9)`。

- [ ] **Step 5: 写组件的失败测试**

`tests/unit/zero-figures.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import FsdpStepper, { FsdpStepFigure, FSDP_STEPS } from '../../src/components/viz/FsdpStepper';
import ZeroShards from '../../src/components/viz/ZeroShards';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('ZeroShards', () => {
  it('draws DDP as full copies of every state on every GPU', () => {
    const out = renderToStaticMarkup(<ZeroShards name="DDP" stage={0} gpus={4} />);
    expect(out).toContain('aria-label="DDP：4 张卡，每卡存完整的参数、梯度和优化器状态"');
    expect(count(out, /zs__full/g)).toBe(12);
    expect(count(out, /zs__own/g)).toBe(0);
    expect(out).toContain('style="width:100%"');
    expect(out).toContain('16Ψ<span class="zs__ratio">（基准）</span>');
  });
  it('shards only the optimizer states in ZeRO-1, each GPU owning one slice', () => {
    const out = renderToStaticMarkup(<ZeroShards name="ZeRO-1" stage={1} gpus={4} />);
    expect(out).toContain('aria-label="ZeRO-1：4 张卡，切分优化器状态"');
    expect(count(out, /zs__full/g)).toBe(8);
    expect(count(out, /class="viz-block viz-tone-accent zs__own" data-hl="optim"/g)).toBe(4);
    expect(out).toContain('7Ψ<span class="zs__ratio">（DDP 的 44%）</span>');
  });
  it('shards everything in ZeRO-3 and lands at 1/N', () => {
    const out = renderToStaticMarkup(<ZeroShards name="ZeRO-3" stage={3} gpus={4} />);
    expect(count(out, /zs__full/g)).toBe(0);
    expect(count(out, /zs__own/g)).toBe(12);
    expect(count(out, /zs__absent/g)).toBe(12);
    expect(out).toContain('style="width:25%"');
    expect(out).toContain('4Ψ<span class="zs__ratio">（DDP 的 25%）</span>');
  });
  it('puts GPU g on slice g', () => {
    const out = renderToStaticMarkup(<ZeroShards name="ZeRO-2" stage={2} gpus={4} />);
    // 第 3 张卡（x = 16 + 3·30 = 106）负责第 3 格（宽 6.5）：106 + 3·6.5 = 125.5
    expect(out).toContain('<rect class="viz-block__rect" x="125.5" y="28" width="6.5" height="8" rx="2"></rect>');
  });
});

describe('FsdpStepFigure', () => {
  it('starts with one shard per GPU and no gradients', () => {
    const out = renderToStaticMarkup(<FsdpStepFigure step={0} />);
    expect(count(out, /fsdp__cell--held/g)).toBe(4);
    expect(count(out, /fsdp__cell--absent/g)).toBe(28);
    expect(out).toContain('每卡持有：W 1/4 · ∇W 0/4');
    expect(out).toContain('class="viz-block viz-tone-muted fsdp__band"');
  });
  it('marks the all-gather band with the ag key and the gathered shards in accent', () => {
    const out = renderToStaticMarkup(<FsdpStepFigure step={1} />);
    expect(count(out, /fsdp__cell--new/g)).toBe(12);
    expect(out).toContain('class="viz-block viz-tone-accent fsdp__band" data-hl="ag"');
    expect(out).toContain('>all-gather 参数</text>');
    expect(out).toContain('每卡持有：W 4/4 · ∇W 0/4');
  });
  it('marks reduce-scatter with the rs key, leaving one gradient shard per GPU', () => {
    const out = renderToStaticMarkup(<FsdpStepFigure step={5} />);
    expect(out).toContain('class="viz-block viz-tone-accent fsdp__band" data-hl="rs"');
    expect(out).toContain('每卡持有：W 1/4 · ∇W 1/4');
    expect(count(out, /fsdp__cell--new/g)).toBe(4);
  });
  it('wraps the figure in a seven-step Stepper', () => {
    expect(FSDP_STEPS).toHaveLength(7);
    const out = renderToStaticMarkup(<FsdpStepper />);
    expect(out).toContain('<span class="viz-stepper__count mono">1 / 7</span>');
    expect(out).toContain('起点：每卡只存 1/4');
  });
});
```

- [ ] **Step 6: 运行，确认失败**

Run: `npx vitest run tests/unit/zero-figures.test.tsx`
Expected: FAIL，找不到 `../../src/components/viz/ZeroShards`。

- [ ] **Step 7: 实现两个组件**

`src/components/viz/ZeroShards.tsx`：

```tsx
import { isSharded, ZERO_STATES, zeroBytesPerParam, ZS, type ZeroStage, type ZeroState } from '../../lib/zero';
import { Block } from './primitives/Block';
import { Board } from './primitives/Board';

const ROW_LABEL: Record<ZeroState, string> = { param: 'P', grad: 'G', optim: 'OS' };
const STATE_NAME: Record<ZeroState, string> = { param: '参数', grad: '梯度', optim: '优化器状态' };

interface Props {
  /** 面板名，用在读屏说明里 */
  name: string;
  /** 0 = DDP，1–3 = ZeRO-1/2/3 */
  stage: ZeroStage;
  /** 数据并行的卡数 N */
  gpus: number;
}

const fmt = (n: number) => String(Number(n.toFixed(2)));

/**
 * 一种数据并行方案下每张卡存什么：每列一张卡，三行依次是参数 P、梯度 G、优化器状态 OS，行高按每参数字节数（2 : 2 : 12）。
 * 没切分的状态画成灰色完整方块；切分的状态画成 N 格虚线框，本卡负责的那一格用主色。
 * 底部条是每卡模型状态字节数，和 DDP 用同一比例尺。联动 key：param、grad、optim。
 */
export default function ZeroShards({ name, stage, gpus }: Props) {
  const sharded = ZERO_STATES.filter((s) => isSharded(stage, s));
  const bytes = zeroBytesPerParam(stage, gpus);
  const full = zeroBytesPerParam(0, gpus);
  const pct = Math.round((bytes / full) * 100);
  const label = sharded.length === 0 ? `${name}：${gpus} 张卡，每卡存完整的参数、梯度和优化器状态` : `${name}：${gpus} 张卡，切分${sharded.map((s) => STATE_NAME[s]).join('、')}`;
  return (
    <div className="zs" data-zs={stage}>
      <Board width={ZS.W} height={ZS.H} label={label} framed={false}>
        {Array.from({ length: gpus }, (_, g) => {
          const x = ZS.LEFT + g * (ZS.COL + ZS.GAP);
          return (
            <text key={`t${g}`} className="zs__gpu" x={x + ZS.COL / 2} y={9} textAnchor="middle">
              GPU{g}
            </text>
          );
        })}
        {ZERO_STATES.map((s) => (
          <text key={`r${s}`} className="zs__row" x={0} y={ZS.rows[s].y + Math.min(ZS.rows[s].h, 12) / 2} dominantBaseline="central">
            {ROW_LABEL[s]}
          </text>
        ))}
        {ZERO_STATES.flatMap((s) =>
          Array.from({ length: gpus }, (_, g) => {
            const x = ZS.LEFT + g * (ZS.COL + ZS.GAP);
            const { y, h } = ZS.rows[s];
            if (!isSharded(stage, s)) return <Block key={`${s}${g}`} x={x} y={y} w={ZS.COL} h={h} tone="muted" hl={s} className="zs__full" />;
            const w = ZS.COL / gpus;
            return (
              <g key={`${s}${g}`}>
                <Block x={x} y={y} w={ZS.COL} h={h} tone="muted" hl={s} cells={gpus} dashed className="zs__absent" />
                <Block x={x + g * w} y={y} w={w} h={h} tone="accent" hl={s} className="zs__own" />
              </g>
            );
          }),
        )}
      </Board>
      <div className="zs__bar" aria-hidden="true">
        <span className="zs__fill" style={{ width: `${pct}%` }} />
      </div>
      <div className="zs__val mono">
        {fmt(bytes)}Ψ<span className="zs__ratio">{stage === 0 ? '（基准）' : `（DDP 的 ${pct}%）`}</span>
      </div>
    </div>
  );
}
```

`src/components/viz/FsdpStepper.tsx`：

```tsx
import { fsdpFrame, FS, FSDP_STEP_COUNT, heldCount, type CellState } from '../../lib/zero';
import { Block } from './primitives/Block';
import { Board } from './primitives/Board';
import { Stepper, type StepDef } from './Stepper';

const GPUS = 4;

/** 7 步的标题和说明（顺序和 src/lib/zero.ts 的 fsdpFrame 一致） */
export const FSDP_STEPS: StepDef[] = [
  { title: '起点：每卡只存 1/4', caption: 'FULL_SHARD（ZeRO-3）下，这一层的参数、梯度和优化器状态都切成 4 份，GPU k 只常驻第 k 份。' },
  { title: 'forward 前：all-gather 参数', caption: '每卡把自己的分片发给其他卡，拼出完整的 W；每卡收发约 3/4 层参数。FSDP 在算上一层时就预取这一层，让通信和计算重叠。' },
  { title: 'forward 算完：释放别人的分片', caption: 'reshard_after_forward=True：算完立刻释放，只留自己那份。设为 False 就一直留到 backward、省掉下一次 all-gather，行为接近 SHARD_GRAD_OP（ZeRO-2）。' },
  { title: 'backward 前：再 all-gather 一次', caption: '反向要用完整的 W 求输入的梯度，所以再拼一次。这一次就是 ZeRO-3 比 DDP 多出来的那 Ψ 通信。' },
  { title: 'backward：算出本地梯度', caption: '每卡用自己那份数据算出完整的 ∇W，各卡的 ∇W 互不相同；算完就释放别人的参数分片。' },
  { title: 'reduce-scatter 梯度', caption: 'GPU k 收到所有卡第 k 份梯度之和（除以卡数就是平均），完整的本地梯度随即释放。DDP 的 all-reduce = reduce-scatter + all-gather，这里只做前一半。' },
  { title: '优化器只更新本卡分片', caption: '每卡用自己的梯度分片和优化器状态分片，只更新自己那 1/4 参数。不需要再 all-gather，下一次 forward 前自然会拼。' },
];

if (FSDP_STEPS.length !== FSDP_STEP_COUNT) throw new Error('FSDP_STEPS must match FSDP_STEP_COUNT');

function Row({ cells, y, kind }: { cells: CellState[]; y: number; kind: 'param' | 'grad' }) {
  const x0 = FS.X0;
  return (
    <>
      {cells.map((c, j) => {
        const w = FS.COL / cells.length;
        return (
          <Block
            key={`${kind}${j}`}
            x={x0 + j * w}
            y={y}
            w={w}
            h={FS.CH}
            tone={c === 'new' ? 'accent' : 'muted'}
            dashed={c === 'absent'}
            className={`fsdp__cell fsdp__cell--${c}`}
          />
        );
      })}
    </>
  );
}

/** FSDP 一层在第 step 步时各卡的状态：上行参数分片 W，下行梯度分片 ∇W，色条是这一步做什么 */
export function FsdpStepFigure({ step }: { step: number }) {
  const f = fsdpFrame(step, GPUS);
  const hl = f.collective === 'all-gather' ? 'ag' : f.collective === 'reduce-scatter' ? 'rs' : undefined;
  return (
    <div className="fsdp">
      <Board width={FS.W} height={FS.H} label={`FSDP 第 ${step + 1} 步：${f.band}`}>
        <text className="fsdp__row" x={4} y={FS.PY + FS.CH / 2} dominantBaseline="central">
          W
        </text>
        <text className="fsdp__row" x={4} y={FS.GY + FS.CH / 2} dominantBaseline="central">
          ∇W
        </text>
        {Array.from({ length: GPUS }, (_, g) => (
          <g key={g} transform={`translate(${g * FS.STEP} 0)`} data-gpu={g}>
            <text className="fsdp__gpu" x={FS.X0 + FS.COL / 2} y={11} textAnchor="middle">
              GPU{g}
            </text>
            <Row cells={f.param[g]} y={FS.PY} kind="param" />
            <Row cells={f.grad[g]} y={FS.GY} kind="grad" />
          </g>
        ))}
        <Block
          x={FS.X0}
          y={FS.BY}
          w={FS.STEP * (GPUS - 1) + FS.COL}
          h={FS.BH}
          tone={f.collective ? 'accent' : 'muted'}
          hl={hl}
          label={f.band}
          className="fsdp__band"
        />
        <text className="fsdp__held" x={FS.X0 + (FS.STEP * (GPUS - 1) + FS.COL) / 2} y={FS.TY} textAnchor="middle">
          每卡持有：W {heldCount(f.param[0])}/{GPUS} · ∇W {heldCount(f.grad[0])}/{GPUS}
        </text>
      </Board>
    </div>
  );
}

/** zero-fsdp 页「图示」的分步动画：FSDP（ZeRO-3）一层的 all-gather / reduce-scatter 过程 */
export default function FsdpStepper() {
  return (
    <Stepper label="FSDP（ZeRO-3）一层的通信过程：4 张卡的参数分片和梯度分片" steps={FSDP_STEPS}>
      {(step) => <FsdpStepFigure step={step} />}
    </Stepper>
  );
}
```

- [ ] **Step 8: 追加样式**

在 `src/styles/viz.css` 末尾追加（前面空一行）。第一条是通用规则：主色方块上的文字用 `--on-accent`，`--on-accent` / `--accent` 已经在 `tests/unit/contrast.test.ts` 的 `PAIRS` 里。

```css
/* ---------- 图元文字：主色填充的方块上，标签用 --on-accent（对比度见 tests/unit/contrast.test.ts） ---------- */
.viz-svg .viz-block.viz-tone-accent .viz-block__label { fill: var(--on-accent); }

/* ---------- ZeroShards（zero-fsdp 的 Compare 面板：每卡存什么） ---------- */
.zs .viz-svg { margin: 6px 0 8px; }
.viz-svg .zs__gpu, .viz-svg .zs__row { font-size: 9px; fill: var(--text-2); }
.zs__absent .viz-block__rect { fill: none; }
.zs__absent .viz-block__cell { stroke: var(--viz-muted); stroke-width: 0.6; stroke-dasharray: 2 2; }
.zs__bar { height: 8px; border: 1px solid var(--border); border-radius: 3px; background: var(--surface-2); overflow: hidden; }
.zs__fill { display: block; height: 100%; background: var(--accent); }
.zs__val { font-size: 0.75rem; margin-top: 4px; }
.zs__ratio { color: var(--text-2); }

/* ---------- FSDP 分步图（FsdpStepper） ---------- */
.fsdp .viz-svg { max-width: 520px; margin-inline: auto; }
.viz-svg .fsdp__gpu, .viz-svg .fsdp__row, .viz-svg .fsdp__held { font-size: 10px; fill: var(--text-2); }
.fsdp__cell--absent .viz-block__rect { fill: none; }
.fsdp__cell .viz-block__rect, .fsdp__band .viz-block__rect { transition: fill 0.2s, stroke 0.2s; }
@media (prefers-reduced-motion: reduce) {
  .fsdp__cell .viz-block__rect, .fsdp__band .viz-block__rect { transition: none; }
}
```

- [ ] **Step 9: 运行全部检查**

Run: `npx vitest run tests/unit/zero-figures.test.tsx`
Expected: PASS，`Tests  8 passed (8)`。

Run: `npm run typecheck && npx vitest run && npm run build`
Expected: typecheck 退出码 0；Vitest `Tests  217 passed (217)`；构建成功，`9 page(s) built`。

- [ ] **Step 10: 提交**

```bash
git add src/lib/zero.ts tests/unit/zero.test.ts src/components/viz/ZeroShards.tsx src/components/viz/FsdpStepper.tsx tests/unit/zero-figures.test.tsx src/styles/viz.css
git commit -m "feat: ZeRO shard panels and an FSDP stepper"
```

---

### Task 4: zero-fsdp 知识点（ring reduce-scatter 解法 + 页面 + E2E）

**推荐模型：** cheap（内容完整，照抄）

**Files:**
- Create: `solutions/distributed/zero_fsdp.py`
- Create: `solutions/distributed/test_zero_fsdp.py`
- Create: `tests/e2e/zero-fsdp.spec.ts`
- Modify: `src/data/glossary.ts`
- Create: `src/content/topics/distributed/zero-fsdp.mdx`

**Interfaces:**
- Consumes：Task 3 的 `ZeroShards`、`FsdpStepper`；Task 2 的 `tests/e2e/viz-helpers.ts`；Plan 2a 的 `Compare`、`ComparePanel`；Plan 2b 的 `AnnotatedCode`、`Callout`。
- Produces：
  - `solutions/distributed/zero_fsdp.py`：`ring_reduce_scatter(chunks, log=None)`（`chunks[r]` 是第 r 张卡的完整本地梯度，形状 `(N, M)`；返回长度 N 的列表，第 r 项是分片 r 在所有卡上的和，形状 `(M,)`；不修改输入）、`ring_all_gather(shards, log=None)`（`shards[r]` 形状 `(M,)`；返回长度 N 的列表，每项都是拼好的 `(N, M)`）、`zero_step(param_shards, momentum_shards, local_grads, lr=0.1, beta=0.9)`（原地更新两个分片列表，返回 all-gather 后每张卡的完整参数）。`log` 是可选的列表，每次发送追加一个 `(src, dst, shard)`。region `main`；`@step:1`–`@step:5`；`@hl` 依次是 `rs`、`ag`；1 个 ⚠️、1 个 💡。
  - 页面 `/distributed/zero-fsdp/`，6 道题：`zero-memory-7b`、`zero-comm-volume`、`zero-fsdp2-vs-fsdp1`、`zero-what-remains`、`zero-choose-70b`、`zero-ring-reduce-scatter`。`related: []`，Task 9 再补。
  - 缩写：`FP16`、`ZeRO`、`DDP`、`FSDP`、`FSDP1`、`FSDP2`、`HSDP`、`GPU`、`CPU`、`CUDA`、`SGD`。

- [ ] **Step 1: 写失败的 pytest**

`solutions/distributed/test_zero_fsdp.py`：

```python
import numpy as np
import pytest

from zero_fsdp import ring_all_gather, ring_reduce_scatter, zero_step


def local_grads(n, m, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.normal(size=(n, m)) for _ in range(n)]


@pytest.mark.parametrize("n", [1, 2, 4, 5])
def test_reduce_scatter_leaves_each_rank_with_the_sum_of_its_shard(n):
    chunks = local_grads(n, m=3)
    total = sum(chunks)
    out = ring_reduce_scatter(chunks)
    for r in range(n):
        np.testing.assert_allclose(out[r], total[r])


@pytest.mark.parametrize("n", [1, 3, 4])
def test_all_gather_gives_every_rank_every_shard(n):
    shards = [np.full(2, float(r)) for r in range(n)]
    for full in ring_all_gather(shards):
        np.testing.assert_array_equal(full, np.stack(shards))


def test_reduce_scatter_then_all_gather_is_all_reduce():
    chunks = local_grads(4, m=5, seed=1)
    gathered = ring_all_gather(ring_reduce_scatter(chunks))
    for full in gathered:
        np.testing.assert_allclose(full, sum(chunks))


def test_each_rank_sends_n_minus_1_shards_to_its_right_neighbour():
    n = 4
    log = []
    ring_reduce_scatter(local_grads(n, m=2), log=log)
    ring_all_gather([np.zeros(2) for _ in range(n)], log=log)
    for r in range(n):
        sent = [(dst, j) for src, dst, j in log if src == r]
        assert len(sent) == 2 * (n - 1)  # reduce-scatter 和 all-gather 各 N − 1 片
        assert {dst for dst, _ in sent} == {(r + 1) % n}


def test_inputs_are_not_modified():
    chunks = local_grads(3, m=2)
    before = [c.copy() for c in chunks]
    ring_reduce_scatter(chunks)
    for c, b in zip(chunks, before):
        np.testing.assert_array_equal(c, b)


def test_sharded_momentum_sgd_matches_plain_data_parallel():
    n, m, lr, beta = 4, 3, 0.1, 0.9
    rng = np.random.default_rng(2)
    full = rng.normal(size=(n, m))
    # 数据并行的参照：每张卡存完整参数和动量，梯度先 all-reduce 再取平均
    ref_param, ref_mom = full.copy(), np.zeros((n, m))
    # ZeRO：第 r 张卡只存第 r 片
    shards = [full[r].copy() for r in range(n)]
    moms = [np.zeros(m) for _ in range(n)]
    for step in range(3):
        grads = local_grads(n, m, seed=10 + step)
        ref_mom = beta * ref_mom + sum(grads) / n
        ref_param = ref_param - lr * ref_mom
        gathered = zero_step(shards, moms, grads, lr=lr, beta=beta)
        for g in gathered:
            np.testing.assert_allclose(g, ref_param)
    for r in range(n):
        np.testing.assert_allclose(moms[r], ref_mom[r])
```

- [ ] **Step 2: 运行，确认失败**

Run: `npm run test:py -- solutions/distributed`
Expected: 收集阶段报错 `ModuleNotFoundError: No module named 'zero_fsdp'`，`1 error`。

- [ ] **Step 3: 写解法**

`solutions/distributed/zero_fsdp.py`：

```python
"""用 NumPy 模拟 N 张卡：ring reduce-scatter、ring all-gather，以及 ZeRO 式的分片优化器更新。"""

import numpy as np


# @region:main
def ring_reduce_scatter(chunks, log=None):
    # chunks[r]: 第 r 张卡的完整本地梯度，形状 (N, M)：切成 N 个分片，每片 M 个数
    n = len(chunks)
    buf = [c.astype(np.float64, copy=True) for c in chunks]
    # @step:1 reduce-scatter：N − 1 轮，每轮把一片发给右边的卡累加
    # 第 s 轮，第 r 张卡发送分片 (r − s − 1) mod N
    for s in range(n - 1):
        sends = [(r, (r - s - 1) % n) for r in range(n)]
        payload = [buf[r][j].copy() for r, j in sends]  # 同一轮所有卡同时发送
        for (r, j), data in zip(sends, payload):
            buf[(r + 1) % n][j] += data  # @hl:rs
            if log is not None:
                log.append((r, (r + 1) % n, j))
    # 💡 每张卡发了 N − 1 个分片，即 (N − 1)/N 份梯度：和卡数基本无关，这是 ring 带宽最优的原因
    return [buf[r][r] for r in range(n)]  # 第 r 张卡拿到分片 r 在所有卡上的和


def ring_all_gather(shards, log=None):
    # shards[r]: 第 r 张卡持有的分片 r，形状 (M,)
    n = len(shards)
    out = [np.zeros((n,) + shards[0].shape) for _ in range(n)]
    for r in range(n):
        out[r][r] = shards[r]
    # @step:2 all-gather：N − 1 轮，每轮把一片转发给右边的卡
    # 第 s 轮，第 r 张卡转发分片 (r − s) mod N
    for s in range(n - 1):
        sends = [(r, (r - s) % n) for r in range(n)]
        payload = [out[r][j].copy() for r, j in sends]
        for (r, j), data in zip(sends, payload):
            out[(r + 1) % n][j] = data  # @hl:ag
            if log is not None:
                log.append((r, (r + 1) % n, j))
    return out  # 每张卡都拿到完整的 (N, M)


def zero_step(param_shards, momentum_shards, local_grads, lr=0.1, beta=0.9):
    # 第 r 张卡只存参数分片 param_shards[r] 和动量分片 momentum_shards[r]；local_grads[r] 是它的完整本地梯度 (N, M)
    n = len(local_grads)
    # @step:3 reduce-scatter 梯度，再除以 N 取平均
    # 每张卡只拿到自己那一片梯度的总和
    grads = [g / n for g in ring_reduce_scatter(local_grads)]
    # @step:4 每张卡只更新自己的分片
    # 优化器状态（这里是动量）也只存这一片；两个列表原地更新
    for r in range(n):
        momentum_shards[r] = beta * momentum_shards[r] + grads[r]
        param_shards[r] = param_shards[r] - lr * momentum_shards[r]
    # @step:5 ZeRO-1/2：all-gather 更新后的参数
    # ⚠️ ZeRO-3 / FSDP 不做这一步：参数一直分片存放，下一次 forward 用到某一层时才 all-gather
    return ring_all_gather(param_shards)
# @endregion
```

- [ ] **Step 4: 运行，确认通过**

Run: `npm run test:py -- solutions/distributed`
Expected: `11 passed`。

- [ ] **Step 5: 确认测试抓得住发错分片**

临时把 `ring_reduce_scatter` 里的

```python
        sends = [(r, (r - s - 1) % n) for r in range(n)]
```

改成

```python
        sends = [(r, (r - s) % n) for r in range(n)]
```

Run: `npm run test:py -- solutions/distributed`
Expected: `5 failed, 6 passed`（`test_reduce_scatter_leaves_each_rank_with_the_sum_of_its_shard` 的 n = 2、4、5，`test_reduce_scatter_then_all_gather_is_all_reduce`，`test_sharded_momentum_sgd_matches_plain_data_parallel`）。

改回原来那一行，再运行一次，Expected: `11 passed`。

- [ ] **Step 6: 写失败的 E2E**

`tests/e2e/zero-fsdp.spec.ts`：

```ts
import { expect, test, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'distributed/zero-fsdp/';
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

test('each panel shards one more kind of model state', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(['DDP', 'ZeRO-1', 'ZeRO-2', 'ZeRO-3 / FSDP']);
  const own: Record<string, number> = { DDP: 0, 'ZeRO-1': 4, 'ZeRO-2': 8, 'ZeRO-3 / FSDP': 12 };
  for (const [name, n] of Object.entries(own)) await expect(panel(page, name).locator('.zs__own')).toHaveCount(n);
  await expect(panel(page, 'DDP').locator('.zs__val')).toHaveText('16Ψ（基准）');
  await expect(panel(page, 'ZeRO-3 / FSDP').locator('.zs__val')).toHaveText('4Ψ（DDP 的 25%）');
  // ZeRO 论文 64 卡、7.5B 的数字
  await expect(page.locator('figure.cmp tbody tr').nth(3).locator('td').nth(3)).toHaveText('1.88 GB');
});

test('pointing at an optimizer-state shard highlights that state in all four panels', async ({ page }, info) => {
  await page.goto(URL);
  const shard = panel(page, 'ZeRO-1').locator('.zs__own[data-hl="optim"]').first();
  await point(shard, info.project.name === 'mobile');
  await expect(page.locator('html')).toHaveAttribute('data-hl-active', '');
  await expect(page.locator('figure.cmp [data-hl="optim"][data-hl-on]')).toHaveCount(28); // 4 + 8 + 8 + 8
  await expect(page.locator('figure.cmp [data-hl="param"][data-hl-on]')).toHaveCount(0);
});

test('on mobile the four panels form a 2×2 grid', async ({ page }, info) => {
  test.skip(info.project.name !== 'mobile', 'mobile layout only');
  await page.goto(URL);
  const box = async (name: string) => (await panel(page, name).locator('.cmp__panel').boundingBox())!;
  const [a, b, c, d] = [await box('DDP'), await box('ZeRO-1'), await box('ZeRO-2'), await box('ZeRO-3 / FSDP')];
  expect(Math.abs(a.y - b.y)).toBeLessThan(1);
  expect(b.x).toBeGreaterThan(a.x + a.width - 1);
  expect(c.y).toBeGreaterThan(a.y + a.height - 1);
  expect(Math.abs(c.x - a.x)).toBeLessThan(1);
  expect(Math.abs(d.y - c.y)).toBeLessThan(1);
});

test('the FSDP stepper walks one layer through all-gather and reduce-scatter', async ({ page }) => {
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-stepper');
  const count = fig.locator('.viz-stepper__count');
  const held = fig.locator('.fsdp__held');
  const prev = fig.getByRole('button', { name: '← 上一步' });
  const next = fig.getByRole('button', { name: '下一步 →' });
  await expect(count).toHaveText('1 / 7');
  await expect(held).toHaveText('每卡持有：W 1/4 · ∇W 0/4');
  await expect(prev).toHaveAttribute('aria-disabled', 'true');

  await next.click();
  await expect(fig.locator('.viz-stepper__title')).toHaveText('forward 前：all-gather 参数');
  await expect(held).toHaveText('每卡持有：W 4/4 · ∇W 0/4');
  await expect(fig.locator('.fsdp__band[data-hl="ag"]')).toHaveCount(1);

  for (let i = 0; i < 4; i++) await next.click();
  await expect(count).toHaveText('6 / 7');
  await expect(fig.locator('.fsdp__band[data-hl="rs"]')).toHaveCount(1);
  await expect(held).toHaveText('每卡持有：W 1/4 · ∇W 1/4');

  await next.click();
  await expect(count).toHaveText('7 / 7');
  await expect(next).toHaveAttribute('aria-disabled', 'true');
  await next.click(); // 已经是最后一步，不再前进
  await expect(count).toHaveText('7 / 7');
});

test('the reduce-scatter line in the code lights up the reduce-scatter band', async ({ page }, info) => {
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-stepper');
  const next = fig.getByRole('button', { name: '下一步 →' });
  for (let i = 0; i < 5; i++) await next.click(); // 第 6 步：reduce-scatter 梯度
  await expect(fig.locator('.viz-stepper__count')).toHaveText('6 / 7');
  const line = page.locator('figure.ac .ac__ln[data-hl="rs"]');
  await line.scrollIntoViewIfNeeded();
  await point(line, info.project.name === 'mobile');
  await expect(fig.locator('.fsdp__band[data-hl-on]')).toHaveCount(1);
  await expect(page.locator('[data-hl-on]')).toHaveCount(2);
});

test('band labels on the accent color stay readable in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-stepper');
  await fig.getByRole('button', { name: '下一步 →' }).click(); // all-gather：色条用主色
  const label = fig.locator('.fsdp__band .viz-block__label');
  await expect(label).toHaveText('all-gather 参数');
  expect(await label.evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--on-accent'));
});

test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});
```

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/zero-fsdp.spec.ts`
Expected: FAIL，页面还不存在（404）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 7: 登记缩写**

在 `src/data/glossary.ts` 里，把数组结尾

```ts
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

替换为：

```ts
    {
      term: 'FP16',
      full: '16-bit floating point (half precision)',
      zh: '16 位半精度浮点数',
      desc: '1 位符号、5 位指数、10 位尾数。动态范围比 BF16 小，混合精度训练时通常要配合 loss scaling。',
    },
    {
      term: 'ZeRO',
      full: 'Zero Redundancy Optimizer',
      zh: '零冗余优化器',
      desc: '把数据并行中每张卡重复存放的优化器状态、梯度和参数切分到各卡；1、2、3 级依次多切一种。',
      topic: 'zero-fsdp',
    },
    {
      term: 'DDP',
      full: 'Distributed Data Parallel',
      zh: '分布式数据并行',
      desc: '每张卡一份完整模型、各算一部分数据，反向时 all-reduce 梯度，让各卡的参数保持一致。',
      topic: 'zero-fsdp',
    },
    {
      term: 'FSDP',
      full: 'Fully Sharded Data Parallel',
      zh: '全分片数据并行',
      desc: 'PyTorch 对 ZeRO-3 思路的实现：参数、梯度、优化器状态都分片，每层用前 all-gather，反向后 reduce-scatter 梯度。',
      topic: 'zero-fsdp',
    },
    {
      term: 'FSDP1',
      full: 'Fully Sharded Data Parallel, version 1',
      zh: 'FSDP 第一版',
      desc: '把每个 FSDP unit 里的参数拉平、拼成一个一维的 FlatParameter，再等分给各卡。',
      topic: 'zero-fsdp',
    },
    {
      term: 'FSDP2',
      full: 'Fully Sharded Data Parallel, version 2',
      zh: 'FSDP 第二版',
      desc: '接口是 fully_shard：每个参数单独沿第 0 维切成 DTensor，更容易和张量并行组合、冻结部分参数。',
      topic: 'zero-fsdp',
    },
    {
      term: 'HSDP',
      full: 'Hybrid Sharded Data Parallel',
      zh: '混合分片数据并行',
      desc: '节点内做全分片、节点之间复制，用更多的显存换更少的跨节点通信。',
      topic: 'zero-fsdp',
    },
    { term: 'GPU', full: 'Graphics Processing Unit', zh: '图形处理器', desc: '大规模并行的计算芯片，深度学习训练和推理的主力硬件。' },
    { term: 'CPU', full: 'Central Processing Unit', zh: '中央处理器', desc: '通用处理器。训练时可以把放不下的优化器状态或参数卸载到 CPU 内存，用传输带宽换显存。' },
    {
      term: 'CUDA',
      full: 'Compute Unified Device Architecture',
      zh: 'CUDA 计算平台',
      desc: 'NVIDIA 的 GPU 编程平台。一个 CUDA stream 是按顺序执行的 GPU 任务队列，不同 stream 之间可以并行，常用来让通信和计算重叠。',
    },
    {
      term: 'SGD',
      full: 'Stochastic Gradient Descent',
      zh: '随机梯度下降',
      desc: '每一步用一个 mini-batch 的梯度更新参数；带动量的 SGD 还要保存一份梯度的指数滑动平均。',
    },
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

- [ ] **Step 8: 写知识点**

`src/content/topics/distributed/zero-fsdp.mdx`。正文里的 `FULL_SHARD` 等 FSDP 选项名一律放在反引号里（不然 `FULL`、`SHARD` 会被当成缩写检查）：

````mdx
---
title: ZeRO-1/2/3 与 FSDP
module: distributed
order: 2
summary: 把数据并行中每张卡都存一份的优化器状态、梯度和参数切成 N 份，用 reduce-scatter 和 all-gather 换显存
keyPoints:
  - 混合精度 Adam 每个参数要 $2 + 2 + 12 = 16$ 字节，优化器状态独占 12 字节（$K = 12$）
  - ZeRO-1 切优化器状态，ZeRO-2 再切梯度，每步通信量都和 DDP 一样是 $2\Psi$
  - ZeRO-3 / FSDP 连参数也切，每卡只剩 $16\Psi/N$；代价是每层用前要 all-gather，通信变成 $3\Psi$
  - FSDP2 把每个参数沿第 0 维切成 DTensor，取代 FSDP1 把整组参数拼平的 FlatParameter
  - ZeRO 只解决模型状态；激活值要靠 activation checkpointing、张量并行或序列切分
stats:
  - { value: "16Ψ", label: "混合精度 Adam 每卡模型状态（DDP，Ψ 为参数个数）" }
  - { value: "16Ψ/N", label: "ZeRO-3 每卡模型状态" }
  - { value: "1.5×", label: "ZeRO-3 的通信量（相对 DDP）" }
questions:
  - id: zero-memory-7b
    type: 计算
    q: 7B 参数的模型，用 BF16 混合精度 + Adam，在 8 张 80 GB 的卡上做数据并行。DDP、ZeRO-1、ZeRO-2、ZeRO-3 每卡的模型状态各占多少？
    a: |
      每参数字节数：BF16 参数 2、BF16 梯度 2、优化器状态 $K = 12$（FP32 主参数、一阶矩、二阶矩各 4）。$\Psi = 7\times10^9$，$N = 8$，1 GB 按 $10^9$ 字节算：

      - DDP：$16\Psi = 112$ GB，放不下。
      - ZeRO-1：$4\Psi + 12\Psi/N = 28 + 10.5 = 38.5$ GB。
      - ZeRO-2：$2\Psi + 14\Psi/N = 14 + 12.25 = 26.25$ GB。
      - ZeRO-3：$16\Psi/N = 14$ GB。

      这只是模型状态。还要加上激活值（和 batch、序列长度成正比，长序列下常常比模型状态还大）、通信缓冲、FSDP 当前正在用的那一两层的完整参数，以及显存碎片。所以面试时要接着说：ZeRO-1/2 在这里已经能放下模型状态，剩下的余量够不够放激活值，要看 micro-batch 和序列长度，不够时加 activation checkpointing 或换 ZeRO-3。
  - id: zero-comm-volume
    type: 对比
    q: 为什么 ZeRO-1 / ZeRO-2 的通信量和 DDP 一样，而 ZeRO-3 是它的 1.5 倍？
    a: |
      按 ZeRO 论文的口径，每张卡每步收发的数据量用 $\Psi$（参数个数）衡量，忽略 $(N-1)/N$：

      - **DDP**：ring all-reduce 梯度 = reduce-scatter（$\Psi$）+ all-gather（$\Psi$）= $2\Psi$。
      - **ZeRO-1 / ZeRO-2**：把 all-reduce 拆开用。先 reduce-scatter 梯度（$\Psi$），每张卡只拿到自己负责的那一片梯度的和；用它更新自己那一片参数；再 all-gather 更新后的参数（$\Psi$）。合计还是 $2\Psi$，只是把「先汇总、再更新」变成了「各自更新一片、再汇总参数」。ZeRO-2 让完整梯度一算完就 reduce-scatter 掉，所以不需要额外通信就省了梯度显存。
      - **ZeRO-3**：参数平时也是分片的。forward 每层用前 all-gather 一次（$\Psi$），backward 每层用前再 all-gather 一次（$\Psi$），梯度 reduce-scatter（$\Psi$），合计 $3\Psi$。更新完不用再 all-gather 参数，下一次 forward 自然会拼，所以是 $3\Psi$ 而不是 $4\Psi$。

      追问：通信量是 1.5 倍，不代表时间是 1.5 倍。FSDP 会预取下一层的参数，和当前层的计算重叠；每卡算力足够、batch 足够大时，多出来的通信基本能被盖住。
  - id: zero-fsdp2-vs-fsdp1
    type: 概念
    q: FSDP1 和 FSDP2 在分片方式上有什么不同？为什么要改？
    a: |
      - **FSDP1**：每个 FSDP unit 把里面所有参数拉平、拼成一个一维的 FlatParameter，补齐到能被卡数整除，再等分给各卡。通信一次处理一整个 unit，效率高；但单个参数在分片之后已经不是一个完整的张量了。例如 `use_orig_params=False` 时，一个 unit 里的参数必须全都冻结或者全都不冻结。
      - **FSDP2**（`fully_shard`）：每个参数单独沿第 0 维切开（`torch.chunk(dim=0)`），表示成 DTensor。通信时仍然把同一组的参数放在一次集合通信里：forward 前一起 all-gather，backward 后一起 reduce-scatter。

      好处：参数还是参数，冻结一部分参数、不同 dtype、和张量并行组合（同样是 DTensor）、保存分片的 state dict 都更直接。TorchTitan 报告，在 Llama 2 7B 上 FSDP2 的显存平均比 FSDP1 低约 7%，吞吐平均高约 1.5%。

      相关参数：`reshard_after_forward=True` 时 forward 后立刻释放完整参数，backward 再 all-gather 一次（ZeRO-3 的做法）；`False` 时一直保留到 backward，省一次 all-gather、多占显存；传一个整数表示 forward 后只在更小的组内保持分片。
  - id: zero-what-remains
    type: 概念
    q: 用了 ZeRO-3 以后，显存还被什么占着？分别怎么处理？
    a: |
      ZeRO 的 1/2/3 级只切**模型状态**。剩下的大头：

      1. **激活值**：forward 存下来给 backward 用，和 micro-batch × 序列长度 × 层数成正比，长序列时往往是最大头。办法：activation checkpointing（只存部分层的输入，backward 时重算，Chen 等（2016）的方案可以把显存降到 $O(\sqrt n)$ 层）、张量并行或序列切分把激活值分到多卡上、减小 micro-batch 用梯度累积补回来。
      2. **临时的完整参数**：FSDP 正在计算的 unit，加上预取的下一个 unit，是完整的；unit 切得太粗，这一块就大。
      3. **通信缓冲和碎片**：all-gather / reduce-scatter 的缓冲；频繁分配释放造成的碎片。ZeRO 论文里的 ZeRO-R 专门处理激活值分片、固定大小的缓冲和碎片整理。
      4. **还放不下**：把优化器状态甚至参数放到 CPU 内存或 NVMe 上（ZeRO-Offload、ZeRO-Infinity），用 PCIe 带宽换显存。
  - id: zero-choose-70b
    type: 开放
    q: 用 64 张 80 GB 的卡训练一个 70B 的稠密模型，你会怎么选 ZeRO 级别和并行方式？
    a: |
      **先算模型状态。** $\Psi = 7\times10^{10}$，$16\Psi = 1120$ GB。

      - ZeRO-2：$2\Psi + 14\Psi/64 = 140 + 15.3 \approx 155$ GB/卡，光是 BF16 参数就有 140 GB，放不下。
      - ZeRO-3 / FSDP：$16\Psi/64 = 17.5$ GB/卡，模型状态没问题，剩下的显存留给激活值。

      **再看通信。** ZeRO-3 每步每卡要收发约 $3\Psi \times 2$ 字节 $\approx 420$ GB。节点内有 NVLink，节点间带宽低一个量级，所以：

      - **HSDP**（`HYBRID_SHARD`）：节点内 8 卡做 `FULL_SHARD`，节点之间只复制、做梯度 all-reduce，跨节点流量小很多。代价是每卡模型状态变成 $16\Psi/8 = 140$ GB，对 70B 不可行；更适合中等规模的模型，或者和张量并行一起用。
      - **TP + FSDP**：节点内 8 卡做张量并行（TP 的通信量大，必须走 NVLink），节点之间做 FSDP。每卡模型状态约 $16\Psi/64$，还把激活值切小了。这是 70B 级别常见的组合；再大就加流水线并行。
      - 也可以用 ZeRO++ 这类方法压缩通信（论文报告通信量降到 ZeRO 的 1/4）。

      **最后看计算能不能盖住通信。** 每卡 micro-batch 太小时，每层的计算时间短于 all-gather 时间，GPU 会空等；可以加大 micro-batch（配合 activation checkpointing）、调整 FSDP unit 的粒度、打开预取。答题时把「能不能放下 → 通信走哪条链路 → 能不能重叠」三步讲清楚，比给出唯一答案更重要。
  - id: zero-ring-reduce-scatter
    type: 手撕
    q: 用 NumPy 模拟 N 张卡，实现 ring reduce-scatter。每张卡要发送多少数据？为什么说 ring all-reduce 在带宽上是最优的？
    a: |
      每张卡把梯度切成 $N$ 片。第 $s$ 轮（$s = 0, \dots, N-2$），第 $r$ 张卡把分片 $(r-s-1) \bmod N$ 发给右边的卡，对方加到自己的同一分片上。$N-1$ 轮之后，第 $r$ 张卡的分片 $r$ 就是所有卡之和。完整代码和测试见本页「手撕」一节。

      ```python
      for s in range(n - 1):
          sends = [(r, (r - s - 1) % n) for r in range(n)]
          payload = [buf[r][j].copy() for r, j in sends]   # 同一轮同时发送
          for (r, j), data in zip(sends, payload):
              buf[(r + 1) % n][j] += data
      ```

      **通信量。** 每张卡发 $N-1$ 片，每片 $\Psi/N$，共 $\frac{N-1}{N}\Psi$。all-gather 也一样，所以 ring all-reduce 是 $2\frac{N-1}{N}\Psi$，几乎和卡数无关。

      **为什么带宽最优。** 做 reduce-scatter 时，每张卡的 $N-1$ 片梯度都必须离开它，否则别的卡没法求和，所以每张卡至少要发 $\frac{N-1}{N}\Psi$；ring 正好达到这个下界。

      **代价是延迟。** 一共 $2(N-1)$ 轮，每轮都有固定的启动开销。卡很多、消息很小时，树形或分层的算法更好，通信库会按消息大小和拓扑自动选。
related: []
papers:
  - { title: "Mixed Precision Training", arxiv: "1710.03740", year: 2017 }
  - { title: "ZeRO: Memory Optimizations Toward Training Trillion Parameter Models", arxiv: "1910.02054", year: 2019 }
  - { title: "Training Deep Nets with Sublinear Memory Cost", arxiv: "1604.06174", year: 2016 }
  - { title: "PyTorch Distributed: Experiences on Accelerating Data Parallel Training", arxiv: "2006.15704", year: 2020 }
  - { title: "ZeRO-Offload: Democratizing Billion-Scale Model Training", arxiv: "2101.06840", year: 2021 }
  - { title: "ZeRO-Infinity: Breaking the GPU Memory Wall for Extreme Scale Deep Learning", arxiv: "2104.07857", year: 2021 }
  - { title: "PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel", arxiv: "2304.11277", year: 2023 }
  - { title: "ZeRO++: Extremely Efficient Collective Communication for Giant Model Training", arxiv: "2306.10209", year: 2023 }
  - { title: "TorchTitan: One-stop PyTorch native solution for production ready LLM pre-training", arxiv: "2410.06511", year: 2024 }
reviewed: false
updated: 2026-12-15
---
import Callout from '@/components/content/Callout.astro';
import Compare from '@/components/compare/Compare.astro';
import ComparePanel from '@/components/compare/ComparePanel.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import ZeroShards from '@/components/viz/ZeroShards';
import FsdpStepper from '@/components/viz/FsdpStepper';

## 直觉

数据并行（DDP）里，每张卡都有一份完整的模型：参数、梯度、优化器状态一样不少，只有数据是分开的。$N$ 张卡就存了 $N$ 份一模一样的东西。

用混合精度 Adam 时，每个参数要 16 字节，其中 12 字节是优化器状态（FP32 主参数和 Adam 的两个矩）。7.5B 的模型光模型状态就要 120 GB，一张 80 GB 的卡放不下，加多少张卡都没用。

ZeRO 的观察是：这些冗余大部分都不必要。

- **优化器状态**只在更新参数时用到，而每个参数的更新互不相关。让每张卡只负责 $1/N$ 的参数更新，它就只需要 $1/N$ 的优化器状态（ZeRO-1）。
- **梯度**：负责更新哪一片参数，就只需要那一片的梯度总和。把 all-reduce 换成 reduce-scatter，每张卡只收到自己那一片（ZeRO-2），通信量不变。
- **参数**：计算时一层一层地用。用到哪层，临时把哪层 all-gather 齐，算完就释放（ZeRO-3）。代价是 backward 时还要再拼一次，通信多出一半。

PyTorch 的 FSDP 就是 ZeRO-3 思路的实现：`FULL_SHARD` 对应 ZeRO-3，`SHARD_GRAD_OP` 对应 ZeRO-2，`NO_SHARD` 就是 DDP，`HYBRID_SHARD` 在节点内做 `FULL_SHARD`、节点之间复制。

## 图示

<Compare
  label="DDP 与 ZeRO-1/2/3：4 张卡上每卡存什么"
  legend={[
    { tone: 'accent', label: '本卡负责的分片' },
    { tone: 'muted', label: '每卡都存的完整副本' },
  ]}
  legendNote="虚线框：别的卡负责、本卡不存。P 参数 · G 梯度 · OS 优化器状态，行高按每参数字节数 2 : 2 : 12；底部条是每卡模型状态，同一比例尺"
  corner="方案"
  columns={[
    { label: '切分的状态', key: true },
    { label: '每卡模型状态', key: true },
    { label: 'N = 4' },
    { label: '7.5B、N = 64' },
    { label: '每步通信' },
  ]}
  rows={[
    { name: 'DDP', cells: ['无', '$(2 + 2 + K)\\Psi = 16\\Psi$', '$16\\Psi$', '120 GB', '$2\\Psi$'] },
    { name: 'ZeRO-1', cells: ['优化器状态', '$4\\Psi + K\\Psi/N$', '$7\\Psi$', '31.4 GB', '$2\\Psi$'] },
    { name: 'ZeRO-2', cells: ['优化器状态、梯度', '$2\\Psi + (2 + K)\\Psi/N$', '$5.5\\Psi$', '16.6 GB', '$2\\Psi$'] },
    { name: 'ZeRO-3 / FSDP', cells: ['全部，含参数', '$(4 + K)\\Psi/N$', '$4\\Psi$', '1.88 GB', '$3\\Psi$'] },
  ]}
>
  <ComparePanel name="DDP" note="每张卡一份完整副本">
    <ZeroShards name="DDP" stage={0} gpus={4} />
  </ComparePanel>
  <ComparePanel name="ZeRO-1" note="优化器状态切成 N 份" from="切优化器状态">
    <ZeroShards name="ZeRO-1" stage={1} gpus={4} />
  </ComparePanel>
  <ComparePanel name="ZeRO-2" note="梯度也切" from="再切梯度">
    <ZeroShards name="ZeRO-2" stage={2} gpus={4} />
  </ComparePanel>
  <ComparePanel name="ZeRO-3 / FSDP" note="参数也切，用时再拼" from="再切参数">
    <ZeroShards name="ZeRO-3" stage={3} gpus={4} />
  </ComparePanel>
  <Fragment slot="caption">

以 $N = 4$ 张卡、混合精度 Adam（$K = 12$）为例，$\Psi$ 是参数个数。每多切一种状态，那一行就从 4 份完整副本变成 4 个分片，每张卡只留自己那一格。通信量按 ZeRO 论文的口径（忽略 $(N-1)/N$）。7.5B、64 卡的数字取自 ZeRO 论文：ZeRO-3 把 120 GB 降到 1.88 GB。电脑上把鼠标移到某一行的方块上（手机上点一下），四个面板的同一种状态会一起高亮。

  </Fragment>
</Compare>

ZeRO-3 怎么做到「用时再拼」？下面是 FSDP（`FULL_SHARD`）处理一层的完整过程，4 张卡，上行是参数分片 $W$，下行是梯度分片 $\nabla W$。主色是这一步新出现或刚改变的分片，灰色是一直存着的，虚线是不在本卡。按「下一步」走一遍：

<FsdpStepper client:visible />

## 推导

**每参数的字节数。** 混合精度训练里，前向和反向用 BF16（或 FP16）的参数和梯度，各 2 字节；Adam 更新要用 FP32 的主参数、一阶矩和二阶矩，各 4 字节，合计 $K = 12$。所以每个参数是 $2 + 2 + K = 16$ 字节。

**每卡模型状态**（$N$ 张卡）：

$$
\underbrace{(2 + 2 + K)\Psi}_{\text{DDP}} \;\to\; \underbrace{4\Psi + \frac{K\Psi}{N}}_{\text{ZeRO-1}} \;\to\; \underbrace{2\Psi + \frac{(2 + K)\Psi}{N}}_{\text{ZeRO-2}} \;\to\; \underbrace{\frac{(4 + K)\Psi}{N}}_{\text{ZeRO-3}}
$$

$N$ 很大时，ZeRO-1 趋近 $4\Psi$，ZeRO-2 趋近 $2\Psi$（只剩完整的 BF16 参数），ZeRO-3 随 $N$ 线性下降。

**每步通信量**（每张卡）。ring all-reduce 由 reduce-scatter 和 all-gather 两步组成，每步每张卡发送 $\frac{N-1}{N}\Psi$ 个数：

- DDP：all-reduce 梯度，$2\Psi$。
- ZeRO-1/2：reduce-scatter 梯度 $\Psi$，更新自己那一片之后 all-gather 参数 $\Psi$，共 $2\Psi$。
- ZeRO-3：forward 前 all-gather $\Psi$，backward 前再 all-gather $\Psi$，reduce-scatter 梯度 $\Psi$，共 $3\Psi$。

<Callout type="warn">
$\Psi$ 是**参数个数**，不是字节数。算显存时乘每参数字节数（16），算通信时间时乘通信的数据类型（BF16 是 2 字节），再除以链路带宽。
</Callout>

**FSDP 的实现细节。**

- **unit 粒度**：通常每个 Transformer block 包成一个 FSDP unit。峰值显存 ≈ 所有分片 + 正在计算的 unit 的完整参数 + 预取的下一个 unit。
- **重叠**：all-gather 放在单独的 CUDA stream 上；backward 时在当前 reduce-scatter 之前先发出下一层的 all-gather（backward prefetch），forward 也可以预取。
- **限流**：FSDP 有一个 rate limiter，限制同时在途的 all-gather 个数，避免预取太多把显存撑爆。
- **FSDP2**：每个参数单独沿第 0 维切成 DTensor，不再拼成 FlatParameter；`reshard_after_forward` 控制 forward 之后是否立刻释放完整参数。

## 手撕

下面用 NumPy 模拟 $N$ 张卡：ring reduce-scatter、ring all-gather，以及用它们实现的分片优化器更新（带动量的 SGD，动量就是这里的优化器状态）。测试检查 reduce-scatter 加 all-gather 等于 all-reduce、每张卡只发 $N-1$ 片，以及分片更新和普通数据并行的结果完全一样。带琥珀色竖线的两行和上面分步图的色条联动：`+= data` 是 reduce-scatter，`= data` 是 all-gather。

<AnnotatedCode src="distributed/zero_fsdp.py" region="main" />
````

- [ ] **Step 9: 构建并检查页面**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected: typecheck 退出码 0；Vitest `Tests  217 passed (217)`；pytest `30 passed`；构建成功，`11 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/zero-fsdp.spec.ts`
Expected: `13 passed, 1 skipped`（7 个测试 × 2 个项目；「2×2 网格」只在 mobile 跑）。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected: 全部通过，0 failed。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 人工看一遍**

`npm run preview`，打开 `http://localhost:4399/distributed/zero-fsdp/`，1280 宽和 390 宽、亮色和暗色各看一次：
- 4 个面板里 GPU 标签和 P / G / OS 能看清；手机上是 2×2，维度表可以横向滚动，页面本身不横向滚动。
- 分步图走完 7 步，色条在 all-gather / reduce-scatter 那几步是主色，上面的字在暗色主题下清楚。
- 鼠标移到代码里 `buf[(r + 1) % n][j] += data` 那一行：分步图走到第 6 步时，色条一起高亮。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 11: 提交**

```bash
git add solutions/distributed/zero_fsdp.py solutions/distributed/test_zero_fsdp.py tests/e2e/zero-fsdp.spec.ts src/data/glossary.ts src/content/topics/distributed/zero-fsdp.mdx
git commit -m "feat: zero-fsdp topic with a ring reduce-scatter solution, tests and E2E"
```

---

### Task 5: 训练循环面板（`TrainLoop`）

**推荐模型：** cheap（代码完整，照抄）

**Files:**
- Create: `src/lib/alignment.ts`
- Create: `src/components/viz/TrainLoop.tsx`
- Create: `tests/unit/train-loop.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加一节）

**Interfaces:**
- Consumes（Plan 2a）：`Board`（`framed={false}`）、`Block`；Task 3 的通用规则（主色方块上的标签用 `--on-accent`）。
- Produces（Task 6 用）：
  - `src/lib/alignment.ts`：`ModelRole = 'policy' | 'reference' | 'reward' | 'value'`、`MODEL_ROLES`、`ModelUse = 'train' | 'frozen' | 'none'`、`AlignMethod = 'ppo' | 'grpo' | 'dpo'`、`MethodSpec`、`ROLE_LABEL`、`USE_LABEL`、`METHODS`、`modelCount(m) -> { total, trained }`、几何 `TL`、`TL_H`。
  - `TrainLoop`（默认导出，props `{ method: AlignMethod }`）：四行 `g.tl__row[data-role]`，每行一个 `g.tl__box.tl__box--{train|frozen|none}`（`data-hl` 是角色名，要训练的用主色，冻结的灰色，不需要的虚线框）和右侧标签 `text.tl__tag`；下方 `ol.tl__loop`（一轮训练的步骤）和 `.tl__count`（例如 `4 个模型 · 2 个训练`）。

- [ ] **Step 1: 写失败的测试**

`tests/unit/train-loop.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { METHODS, modelCount } from '../../src/lib/alignment';
import TrainLoop from '../../src/components/viz/TrainLoop';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('modelCount', () => {
  it('counts 4 / 3 / 2 models and how many of them are trained', () => {
    expect(modelCount(METHODS.ppo)).toEqual({ total: 4, trained: 2 });
    expect(modelCount(METHODS.grpo)).toEqual({ total: 3, trained: 1 });
    expect(modelCount(METHODS.dpo)).toEqual({ total: 2, trained: 1 });
  });
});

describe('TrainLoop', () => {
  it('draws PPO with two trained models and two frozen ones', () => {
    const out = renderToStaticMarkup(<TrainLoop method="ppo" />);
    expect(out).toContain('aria-label="PPO：需要 4 个模型，其中 2 个要训练"');
    expect(count(out, /tl__box--train/g)).toBe(2);
    expect(count(out, /tl__box--frozen/g)).toBe(2);
    expect(count(out, /tl__box--none/g)).toBe(0);
    expect(out).toContain('class="viz-block viz-tone-accent tl__box tl__box--train" data-hl="value"');
    expect(out).toContain('<div class="tl__count mono">4 个模型 · 2 个训练</div>');
    expect(count(out, /<li>/g)).toBe(4);
  });
  it('draws GRPO without a value model and labels the reward as RM or rules', () => {
    const out = renderToStaticMarkup(<TrainLoop method="grpo" />);
    expect(out).toContain('class="viz-block viz-tone-muted tl__box tl__box--none" data-hl="value"');
    expect(out).toContain('stroke-dasharray="4 3"');
    expect(out).toContain('>RM 或规则</text>');
    expect(out).toContain('>不需要</text>');
  });
  it('draws DPO with only the policy and the reference', () => {
    const out = renderToStaticMarkup(<TrainLoop method="dpo" />);
    expect(count(out, /tl__box--none/g)).toBe(2);
    expect(out).toContain('>隐式</text>');
    expect(out).toContain('>reference πref</text>');
  });
});
```

- [ ] **Step 2: 运行，确认失败**

Run: `npx vitest run tests/unit/train-loop.test.tsx`
Expected: FAIL，找不到 `../../src/lib/alignment`。

- [ ] **Step 3: 实现数据和组件**

`src/lib/alignment.ts`：

```ts
/** 对齐算法里可能用到的四个模型 */
export type ModelRole = 'policy' | 'reference' | 'reward' | 'value';
export const MODEL_ROLES: readonly ModelRole[] = ['policy', 'reference', 'reward', 'value'];

/** 训练中要更新 / 只做推理 / 不需要 */
export type ModelUse = 'train' | 'frozen' | 'none';

export type AlignMethod = 'ppo' | 'grpo' | 'dpo';

export interface MethodSpec {
  name: string;
  models: Record<ModelRole, ModelUse>;
  /** 右侧标签：不写时按 use 显示「训练」「冻结」「不需要」 */
  notes?: Partial<Record<ModelRole, string>>;
  /** 一轮训练循环的步骤 */
  loop: string[];
}

export const ROLE_LABEL: Readonly<Record<ModelRole, string>> = {
  policy: 'policy πθ',
  reference: 'reference πref',
  reward: 'reward model',
  value: 'value model',
};

export const USE_LABEL: Readonly<Record<ModelUse, string>> = { train: '训练', frozen: '冻结', none: '不需要' };

export const METHODS: Readonly<Record<AlignMethod, MethodSpec>> = {
  ppo: {
    name: 'PPO',
    models: { policy: 'train', reference: 'frozen', reward: 'frozen', value: 'train' },
    loop: ['在线采样', 'RM 打分 + 逐 token KL', 'GAE 算优势', 'clip 更新 π 和 V'],
  },
  grpo: {
    name: 'GRPO',
    models: { policy: 'train', reference: 'frozen', reward: 'frozen', value: 'none' },
    notes: { reward: 'RM 或规则' },
    loop: ['每题采样 G 个', '打分', '组内标准化', 'clip 更新 π，KL 进 loss'],
  },
  dpo: {
    name: 'DPO',
    models: { policy: 'train', reference: 'frozen', reward: 'none', value: 'none' },
    notes: { reward: '隐式' },
    loop: ['离线偏好对', '算 4 个序列 log-prob', 'logistic loss'],
  },
};

/** 一共要几个模型、其中几个要训练 */
export function modelCount(m: MethodSpec): { total: number; trained: number } {
  const uses = MODEL_ROLES.map((r) => m.models[r]);
  return { total: uses.filter((u) => u !== 'none').length, trained: uses.filter((u) => u === 'train').length };
}

/** TrainLoop 面板的几何（SVG 坐标）：宽、行高、行距、上边距、方块宽、右侧标签的 x */
export const TL = { W: 200, ROW: 22, GAP: 6, TOP: 4, BOX: 122, TAG: 132 } as const;
export const TL_H = TL.TOP * 2 + MODEL_ROLES.length * TL.ROW + (MODEL_ROLES.length - 1) * TL.GAP;
```

`src/components/viz/TrainLoop.tsx`：

```tsx
import { METHODS, MODEL_ROLES, modelCount, ROLE_LABEL, TL, TL_H, USE_LABEL, type AlignMethod } from '../../lib/alignment';
import { Block } from './primitives/Block';
import { Board } from './primitives/Board';

interface Props {
  method: AlignMethod;
}

/**
 * 一种对齐算法的训练循环要几个模型：四行依次是 policy、reference、reward、value。
 * 要训练的用主色，冻结（只推理）的用灰色，不需要的画成虚线框。下面是一轮循环的步骤和模型个数。
 * 联动 key：policy、reference、reward、value。
 */
export default function TrainLoop({ method }: Props) {
  const m = METHODS[method];
  const { total, trained } = modelCount(m);
  return (
    <div className="tl" data-tl={method}>
      <Board width={TL.W} height={TL_H} label={`${m.name}：需要 ${total} 个模型，其中 ${trained} 个要训练`} framed={false}>
        {MODEL_ROLES.map((role, i) => {
          const use = m.models[role];
          const y = TL.TOP + i * (TL.ROW + TL.GAP);
          return (
            <g key={role} className={`tl__row tl__row--${use}`} data-role={role}>
              <Block
                x={2}
                y={y}
                w={TL.BOX}
                h={TL.ROW}
                tone={use === 'train' ? 'accent' : 'muted'}
                dashed={use === 'none'}
                hl={role}
                label={ROLE_LABEL[role]}
                className={`tl__box tl__box--${use}`}
              />
              <text className={`tl__tag tl__tag--${use}`} x={TL.TAG} y={y + TL.ROW / 2} dominantBaseline="central">
                {m.notes?.[role] ?? USE_LABEL[use]}
              </text>
            </g>
          );
        })}
      </Board>
      <ol className="tl__loop">
        {m.loop.map((s) => (
          <li key={s}>{s}</li>
        ))}
      </ol>
      <div className="tl__count mono">
        {total} 个模型 · {trained} 个训练
      </div>
    </div>
  );
}
```

- [ ] **Step 4: 追加样式**

在 `src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- TrainLoop（ppo-dpo-grpo 的 Compare 面板：训练循环要几个模型） ---------- */
.tl .viz-svg { max-width: 260px; margin: 6px auto 8px; }
.viz-svg .tl__box .viz-block__label { font-size: 10.5px; }
.tl__box--none .viz-block__rect { fill: none; }
.viz-svg .tl__box--none .viz-block__label { fill: var(--text-2); }
.viz-svg .tl__tag { font-size: 10px; fill: var(--text-2); }
.viz-svg .tl__tag--train { fill: var(--accent); font-weight: 600; }
.tl__loop { display: flex; flex-wrap: wrap; margin: 0; padding: 0; list-style: none; font-size: 0.72rem; line-height: 1.5; color: var(--text-2); }
.tl__loop li:not(:last-child)::after { content: '→'; margin: 0 4px; color: var(--accent); }
.tl__count { margin-top: 6px; font-size: 0.75rem; font-weight: 600; }
```

- [ ] **Step 5: 运行全部检查**

Run: `npx vitest run tests/unit/train-loop.test.tsx`
Expected: PASS，`Tests  4 passed (4)`。

Run: `npm run typecheck && npx vitest run && npm run build`
Expected: typecheck 退出码 0；Vitest `Tests  221 passed (221)`；构建成功，`11 page(s) built`。

- [ ] **Step 6: 提交**

```bash
git add src/lib/alignment.ts src/components/viz/TrainLoop.tsx tests/unit/train-loop.test.tsx src/styles/viz.css
git commit -m "feat: TrainLoop panels for PPO, GRPO and DPO"
```

---

### Task 6: ppo-dpo-grpo 知识点（DPO / GRPO 解法 + 页面 + E2E）

**推荐模型：** cheap（内容完整，照抄）

**Files:**
- Create: `solutions/alignment-rl/ppo_dpo_grpo.py`
- Create: `solutions/alignment-rl/test_ppo_dpo_grpo.py`
- Create: `tests/e2e/ppo-dpo-grpo.spec.ts`
- Modify: `src/data/glossary.ts`
- Create: `src/content/topics/alignment-rl/ppo-dpo-grpo.mdx`

**Interfaces:**
- Consumes：Task 5 的 `TrainLoop`；Task 2 的 `tests/e2e/viz-helpers.ts`；Plan 2a 的 `Compare`（`mobile="stack"`、列的 `hl`）、`ComparePanel`；Plan 2b 的 `AnnotatedCode`、`Callout`。
- Produces：
  - `solutions/alignment-rl/ppo_dpo_grpo.py`（PyTorch）：
    - `sequence_logprob(logits, labels, mask)`：`logits (B, T, V)`、`labels (B, T)`、`mask (B, T)` → `(B,)`，被 mask 的位置不计入；
    - `dpo_loss(pi_chosen, pi_rejected, ref_chosen, ref_rejected, beta=0.1)` → `(loss, chosen_reward, rejected_reward)`，后两个是 detach 过的隐式 reward；
    - `grpo_advantages(rewards, eps=1e-6)`：`rewards (Q, G)` → 组内标准化的 `(Q, G)`；
    - `grpo_loss(logp, old_logp, ref_logp, adv, mask, clip_eps=0.2, beta=0.04)`：前三个 `(N, T)`，`adv (N,)`，返回标量。
    - region `main`；`@step:1`–`@step:5`；`@hl` 依次是 `reward`、`reward`、`value`、`reference`；2 个 ⚠️、2 个 💡。
  - 页面 `/alignment-rl/ppo-dpo-grpo/`，7 道题：`align-memory-7b`、`align-dpo-derivation`、`align-ppo-gae`、`align-grpo-variants`、`align-k3-kl`、`align-dpo-loss-impl`、`align-choose-method`。`related: [zero-fsdp]`。
  - 缩写：`LLM`、`SFT`、`RL`、`RLHF`、`KL`、`PPO`、`GAE`、`DPO`、`GRPO`、`IPO`、`RLOO`、`DAPO`、`GSPO`。

- [ ] **Step 1: 写失败的 pytest**

`solutions/alignment-rl/test_ppo_dpo_grpo.py`：

```python
import math

import pytest
import torch
import torch.nn.functional as F

from ppo_dpo_grpo import dpo_loss, grpo_advantages, grpo_loss, sequence_logprob


def rand(*shape, seed=0):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def test_sequence_logprob_sums_only_the_masked_tokens():
    B, T, V = 2, 5, 7
    logits = rand(B, T, V)
    labels = torch.randint(0, V, (B, T), generator=torch.Generator().manual_seed(1))
    mask = torch.tensor([[0, 0, 1, 1, 1], [0, 1, 1, 0, 0]], dtype=torch.float32)
    expected = torch.zeros(B)
    for b in range(B):
        for t in range(T):
            if mask[b, t]:
                expected[b] += torch.log_softmax(logits[b, t], -1)[labels[b, t]]
    torch.testing.assert_close(sequence_logprob(logits, labels, mask), expected)
    # 改 prompt / padding 位置的 logits 不影响结果
    logits2 = logits.clone()
    logits2[0, 0] += 100.0
    logits2[1, 4] -= 100.0
    torch.testing.assert_close(sequence_logprob(logits2, labels, mask), expected)


def test_dpo_loss_is_log2_when_policy_equals_reference():
    lp = rand(4)
    loss, chosen, rejected = dpo_loss(lp, lp + 1.0, lp, lp + 1.0)
    assert math.isclose(loss.item(), math.log(2), rel_tol=1e-6)
    torch.testing.assert_close(chosen, torch.zeros(4))
    torch.testing.assert_close(rejected, torch.zeros(4))


def test_dpo_loss_matches_the_formula():
    pc, pr, rc, rr = rand(8, seed=1), rand(8, seed=2), rand(8, seed=3), rand(8, seed=4)
    beta = 0.5
    expected = -torch.log(torch.sigmoid(beta * ((pc - rc) - (pr - rr)))).mean()
    torch.testing.assert_close(dpo_loss(pc, pr, rc, rr, beta)[0], expected)


def test_dpo_gradient_raises_chosen_lowers_rejected_and_is_weighted_by_the_mistake():
    pc = torch.tensor([0.0, 0.0], requires_grad=True)
    pr = torch.tensor([0.0, 0.0], requires_grad=True)
    rc = torch.tensor([0.0, 2.0])  # 第 2 个样本：隐式 reward 把 chosen 排得更低（排错了）
    rr = torch.tensor([0.0, -2.0])
    beta = 1.0
    loss, chosen, rejected = dpo_loss(pc, pr, rc, rr, beta)
    loss.backward()
    assert (pc.grad < 0).all() and (pr.grad > 0).all()  # 梯度下降会提高 chosen、压低 rejected
    # dL/dπ_chosen = −β·σ(r̂_rejected − r̂_chosen)/B：排错得越厉害，权重越大
    weight = torch.sigmoid(rejected - chosen)
    torch.testing.assert_close(pc.grad, -beta * weight / 2)
    assert pc.grad[1].abs() > pc.grad[0].abs()


def test_dpo_loss_stays_finite_for_huge_margins():
    loss, _, _ = dpo_loss(torch.tensor([-1000.0]), torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([0.0]), beta=1.0)
    assert torch.isfinite(loss) and math.isclose(loss.item(), 1000.0, rel_tol=1e-6)


def test_grpo_advantages_are_standardized_within_each_group():
    rewards = torch.tensor([[1.0, 0.0, 0.0, 1.0], [0.2, 0.5, 0.9, 0.4]])
    adv = grpo_advantages(rewards)
    torch.testing.assert_close(adv.mean(dim=1), torch.zeros(2), atol=1e-6, rtol=0)
    torch.testing.assert_close(adv.std(dim=1), torch.ones(2), atol=1e-4, rtol=0)
    expected = (rewards[1] - rewards[1].mean()) / (rewards[1].std() + 1e-6)
    torch.testing.assert_close(adv[1], expected)


def test_groups_that_are_all_right_or_all_wrong_give_no_signal():
    adv = grpo_advantages(torch.tensor([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]]))
    torch.testing.assert_close(adv, torch.zeros(2, 3))


def test_grpo_loss_on_policy_is_minus_mean_advantage():
    N, T = 3, 4
    lp = rand(N, T)
    adv = torch.tensor([1.0, -0.5, 0.25])
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0], [1, 1, 1, 1]], dtype=torch.float32)
    loss = grpo_loss(lp, lp, lp, adv, mask)
    torch.testing.assert_close(loss, -adv.mean())


@pytest.mark.parametrize("adv,expect_grad", [(1.0, False), (-1.0, True)])
def test_clip_stops_the_gradient_only_in_the_favourable_direction(adv, expect_grad):
    old = torch.zeros(1, 1)
    logp = torch.full((1, 1), math.log(1.5), requires_grad=True)  # ratio = 1.5，超出 1 + ε
    loss = grpo_loss(logp, old, logp.detach(), torch.tensor([adv]), torch.ones(1, 1), beta=0.0)
    loss.backward()
    assert (logp.grad.abs() > 0).item() == expect_grad


@pytest.mark.parametrize("delta", [1.0, -1.0, 0.0])
def test_k3_kl_is_non_negative_on_every_token(delta):
    N, T = 2, 6
    lp = rand(N, T)
    ref = lp + delta  # log(π_ref / π) = delta
    mask = torch.ones(N, T)
    # 优势为 0 时 loss 只剩 β·KL；k3 = e^δ − δ − 1，两个方向都 ≥ 0，只有 δ = 0 时为 0
    loss = grpo_loss(lp, lp, ref, torch.zeros(N), mask, beta=1.0)
    assert math.isclose(loss.item(), math.exp(delta) - delta - 1, abs_tol=1e-6)
```

- [ ] **Step 2: 运行，确认失败**

Run: `npm run test:py -- solutions/alignment-rl`
Expected: 收集阶段报错 `ModuleNotFoundError: No module named 'ppo_dpo_grpo'`，`1 error`。

- [ ] **Step 3: 写解法**

`solutions/alignment-rl/ppo_dpo_grpo.py`：

```python
"""DPO 的 loss、GRPO 的组内优势和 clip loss（PyTorch）。"""

import torch
import torch.nn.functional as F


# @region:main
def sequence_logprob(logits, labels, mask):
    # logits: (B, T, V)；labels: (B, T)；mask: (B, T)，回答部分为 1，prompt 和 padding 为 0
    # ⚠️ `logits[:, t]` 预测的是第 t + 1 个 token：调用前先把 labels 左移一位，和 logits 对齐
    logp = torch.log_softmax(logits.float(), dim=-1)
    token_logp = logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)  # (B, T)
    return (token_logp * mask).sum(-1)  # (B,)：整条回答的 log π(y|x)


def dpo_loss(pi_chosen, pi_rejected, ref_chosen, ref_rejected, beta=0.1):
    # 四个输入都是 (B,) 的序列 log-prob；ref_* 来自冻结的 reference model，不带梯度
    # @step:1 隐式 reward：β · log(π_θ / π_ref)
    chosen = beta * (pi_chosen - ref_chosen)  # @hl:reward
    rejected = beta * (pi_rejected - ref_rejected)  # @hl:reward
    # @step:2 Bradley-Terry：让 chosen 的隐式 reward 高于 rejected
    # 💡 用 `logsigmoid`，不要写成 `log(sigmoid(·))`：差值很负时后者会下溢成 log 0
    loss = -F.logsigmoid(chosen - rejected).mean()
    return loss, chosen.detach(), rejected.detach()


def grpo_advantages(rewards, eps=1e-6):
    # rewards: (Q, G)，每道题采样 G 个回答
    # @step:3 组内标准化：同一题的 G 个回答互为 baseline，不需要 value model
    mean = rewards.mean(dim=1, keepdim=True)  # @hl:value
    std = rewards.std(dim=1, keepdim=True)
    # ⚠️ 一组全对或全错时 std = 0、优势全是 0：这组没有学习信号，DAPO 的 dynamic sampling 会把它过滤掉
    return (rewards - mean) / (std + eps)  # (Q, G)


def grpo_loss(logp, old_logp, ref_logp, adv, mask, clip_eps=0.2, beta=0.04):
    # logp / old_logp / ref_logp: (N, T) 每个 token 的 log-prob；adv: (N,) 每条回答一个优势；mask: (N, T)
    # @step:4 PPO 式 clip：ratio 越过 1 ± ε 且方向有利时，不再给梯度
    ratio = torch.exp(logp - old_logp)
    a = adv.unsqueeze(-1)  # 一条回答的所有 token 共享同一个优势
    surrogate = torch.min(ratio * a, ratio.clamp(1 - clip_eps, 1 + clip_eps) * a)
    # @step:5 KL 直接加进 loss，用 k3 估计：π_ref/π − log(π_ref/π) − 1，恒 ≥ 0
    log_r = ref_logp - logp
    kl = torch.exp(log_r) - log_r - 1  # @hl:reference
    per_token = -(surrogate - beta * kl)
    # 💡 原版 GRPO 先在每条回答内按长度平均、再对回答平均；DAPO 改成整组 token 一起平均，Dr. GRPO 去掉了按长度归一化
    return ((per_token * mask).sum(-1) / mask.sum(-1)).mean()
# @endregion
```

- [ ] **Step 4: 运行，确认通过**

Run: `npm run test:py -- solutions/alignment-rl`
Expected: `13 passed`。

- [ ] **Step 5: 确认测试抓得住 clip 和 KL 写错**

1. 临时把 `surrogate = torch.min(` 改成 `surrogate = torch.max(`。Run: `npm run test:py -- solutions/alignment-rl`，Expected: `2 failed, 11 passed`（`test_clip_stops_the_gradient_only_in_the_favourable_direction` 的两个参数）。改回 `torch.min`。
2. 临时把 `kl = torch.exp(log_r) - log_r - 1  # @hl:reference` 改成 `kl = -log_r  # @hl:reference`（最直接的 $k_1$ 估计）。Run 同上，Expected: `2 failed, 11 passed`（`test_k3_kl_is_non_negative_on_every_token` 的 δ = 1 和 δ = −1）。改回原样。

再运行一次，Expected: `13 passed`。

- [ ] **Step 6: 写失败的 E2E**

`tests/e2e/ppo-dpo-grpo.spec.ts`：

```ts
import { expect, test, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'alignment-rl/ppo-dpo-grpo/';
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

test('the panels need 4, 3 and 2 models', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(['PPO', 'GRPO', 'DPO']);
  await expect(panel(page, 'PPO').locator('.tl__count')).toHaveText('4 个模型 · 2 个训练');
  await expect(panel(page, 'GRPO').locator('.tl__count')).toHaveText('3 个模型 · 1 个训练');
  await expect(panel(page, 'DPO').locator('.tl__count')).toHaveText('2 个模型 · 1 个训练');
  await expect(panel(page, 'PPO').locator('.tl__box--train')).toHaveCount(2);
  await expect(panel(page, 'GRPO').locator('.tl__box--none')).toHaveCount(1);
  await expect(panel(page, 'DPO').locator('.tl__box--none')).toHaveCount(2);
  await expect(panel(page, 'DPO').locator('.tl__loop li')).toHaveText(['离线偏好对', '算 4 个序列 log-prob', 'logistic loss']);
});

test('pointing at the value model links the panels, the table column and the GRPO baseline line', async ({ page }, info) => {
  await page.goto(URL);
  // PPO 的 value model 是实心的主色方块（GRPO、DPO 里是虚线空框，不好点中）
  await point(panel(page, 'PPO').locator('.tl__box[data-hl="value"]'), info.project.name === 'mobile');
  await expect(page.locator('.cmp__panels [data-hl="value"][data-hl-on]')).toHaveCount(3);
  await expect(page.locator('figure.cmp th[data-hl-on]')).toHaveCount(1);
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveCount(3);
  const line = page.locator('figure.ac .ac__ln[data-hl-on]');
  await expect(line).toHaveCount(1);
  await expect(line).toContainText('mean = rewards.mean(dim=1, keepdim=True)');
});

test('on mobile the three panels stack with downward arrows', async ({ page }, info) => {
  test.skip(info.project.name !== 'mobile', 'mobile layout only');
  await page.goto(URL);
  const box = async (name: string) => (await panel(page, name).locator('.cmp__panel').boundingBox())!;
  const [ppo, grpo, dpo] = [await box('PPO'), await box('GRPO'), await box('DPO')];
  expect(grpo.y).toBeGreaterThan(ppo.y + ppo.height - 1);
  expect(dpo.y).toBeGreaterThan(grpo.y + grpo.height - 1);
  expect(Math.abs(grpo.x - ppo.x)).toBeLessThan(1);
  await expect(panel(page, 'GRPO').locator('.cmp__arrow')).toBeVisible();
  await expect(panel(page, 'GRPO').locator('.cmp__from')).toHaveText('去掉 value model');
});

test('labels on trained models stay readable in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const label = panel(page, 'PPO').locator('.tl__box--train .viz-block__label').first();
  await expect(label).toHaveText('policy πθ');
  expect(await label.evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--on-accent'));
});

test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});
```

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/ppo-dpo-grpo.spec.ts`
Expected: FAIL，页面还不存在（404）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 7: 登记缩写**

在 `src/data/glossary.ts` 里，把数组结尾

```ts
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

替换为：

```ts
    { term: 'LLM', full: 'Large Language Model', zh: '大语言模型', desc: '参数量很大、在海量文本上预训练的语言模型。' },
    {
      term: 'SFT',
      full: 'Supervised Fine-Tuning',
      zh: '监督微调',
      desc: '在人工写好的「指令 → 回答」数据上继续用下一个 token 的交叉熵训练；RLHF 一般从 SFT 模型出发。',
    },
    { term: 'RL', full: 'Reinforcement Learning', zh: '强化学习', desc: '策略和环境交互、根据 reward 更新策略。LLM 里一个回答就是一条轨迹，每个 token 是一步动作。' },
    {
      term: 'RLHF',
      full: 'Reinforcement Learning from Human Feedback',
      zh: '基于人类反馈的强化学习',
      desc: '用人工偏好训练 reward model，再用强化学习让模型最大化 reward，同时用 KL 惩罚限制它偏离 SFT 模型。',
      topic: 'ppo-dpo-grpo',
    },
    {
      term: 'KL',
      full: 'Kullback-Leibler divergence',
      zh: 'KL 散度',
      desc: '衡量两个分布差多少，不对称。对齐训练里用它限制 policy 离 reference 的距离。',
    },
    {
      term: 'PPO',
      full: 'Proximal Policy Optimization',
      zh: '近端策略优化',
      desc: '用截断（clip）的概率比限制每次更新的幅度；做 RLHF 时要 policy、reference、reward model、value model 四个模型。',
      topic: 'ppo-dpo-grpo',
    },
    {
      term: 'GAE',
      full: 'Generalized Advantage Estimation',
      zh: '广义优势估计',
      desc: '把 value model 每一步的估计误差按 (γλ) 的幂次加权求和得到优势，λ 在偏差和方差之间折中。',
      topic: 'ppo-dpo-grpo',
    },
    {
      term: 'DPO',
      full: 'Direct Preference Optimization',
      zh: '直接偏好优化',
      desc: '把 RLHF 目标改写成偏好对上的分类 loss，隐式 reward 是 β·log(π/π_ref)，不需要 reward model 和在线采样。',
      topic: 'ppo-dpo-grpo',
    },
    {
      term: 'GRPO',
      full: 'Group Relative Policy Optimization',
      zh: '组相对策略优化',
      desc: '每题采样一组回答，用组内标准化的分数当优势，省掉 value model；KL 直接加进 loss。',
      topic: 'ppo-dpo-grpo',
    },
    {
      term: 'IPO',
      full: 'Identity Preference Optimization',
      zh: 'IPO 偏好优化',
      desc: '把 DPO 的 logistic loss 换成平方 loss，让隐式 reward 的差值回归到一个固定目标，偏好确定时也不会过拟合。',
      topic: 'ppo-dpo-grpo',
    },
    {
      term: 'RLOO',
      full: 'REINFORCE Leave-One-Out',
      zh: '留一法 REINFORCE',
      desc: '每题采样 k 个回答，每个回答的 baseline 用其余 k − 1 个的平均分，不需要 value model。',
      topic: 'ppo-dpo-grpo',
    },
    {
      term: 'DAPO',
      full: 'Decoupled Clip and Dynamic sAmpling Policy Optimization',
      zh: 'DAPO 策略优化',
      desc: '在 GRPO 上做的四个改动：上下界分开的 clip、过滤无梯度的组、token 级平均的 loss、超长回答的长度惩罚。',
      topic: 'ppo-dpo-grpo',
    },
    {
      term: 'GSPO',
      full: 'Group Sequence Policy Optimization',
      zh: '组序列策略优化',
      desc: '把 GRPO 逐 token 的概率比换成整个序列的似然比，clip 也按序列做。',
      topic: 'ppo-dpo-grpo',
    },
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

- [ ] **Step 8: 写知识点**

`src/content/topics/alignment-rl/ppo-dpo-grpo.mdx`：

````mdx
---
title: PPO、DPO 与 GRPO
module: alignment-rl
order: 3
summary: 三种常用的 LLM 对齐方法：PPO 带着 reward model 和 value model 在线优化，DPO 把 RLHF 目标变成偏好对上的分类 loss，GRPO 用组内平均分代替 value model
keyPoints:
  - PPO 做 RLHF 要 4 个模型：policy、reference、reward model、value model，其中 policy 和 value model 都要训练
  - DPO 从带 KL 约束的 RLHF 目标解出最优策略，把 reward 写成 $\beta\log\frac{\pi_\theta}{\pi_\text{ref}}$，只用偏好对和 reference 就能训练
  - GRPO 每题采样 $G$ 个回答，用组内标准化后的分数当优势，省掉 value model；KL 直接加进 loss
  - 对 GRPO 的改进集中在 loss 的归一化上：Dr. GRPO 去掉按长度和按标准差的归一化，DAPO 改成 token 级平均并放宽上侧的 clip
  - 怎么选要看 reward 从哪来：答案能自动判对错时适合 GRPO，只有人工偏好对时 DPO 最省
stats:
  - { value: "4 → 3 → 2", label: "PPO、GRPO、DPO 训练时要用的模型个数" }
  - { value: "36Ψ", label: "PPO 四个同规模模型的模型状态（两个训练 16Ψ + 两个冻结 2Ψ）" }
  - { value: "log 2", label: "DPO 刚开始训练时的 loss（policy 等于 reference）" }
questions:
  - id: align-memory-7b
    type: 计算
    q: policy、reward model、value model 都是 7B，训练用 BF16 混合精度 + Adam。PPO、GRPO、DPO 各要多少显存放模型状态？
    a: |
      沿用 ZeRO 那一页的口径：训练中的模型每参数 16 字节（BF16 参数和梯度各 2，Adam 的 FP32 状态 12），只做推理的模型每参数 2 字节（BF16 权重）。$\Psi = 7\times10^9$，1 GB 按 $10^9$ 字节算：

      - **PPO**：policy 和 value model 要训练（$16\Psi + 16\Psi$），reference 和 reward model 冻结（$2\Psi + 2\Psi$），共 $36\Psi = 252$ GB。
      - **GRPO**：去掉 value model，$16\Psi + 2\Psi + 2\Psi = 20\Psi = 140$ GB；reward 用规则判分时再省掉 reward model，$18\Psi = 126$ GB。
      - **DPO**：policy 训练、reference 冻结，$18\Psi = 126$ GB；训练前先把 reference 在所有偏好对上的 log-prob 算好存下来，训练时就只剩 policy，$16\Psi = 112$ GB。

      追问要点：

      - 这只是模型状态。PPO 和 GRPO 还要在线生成回答：生成时的 KV cache 要显存；很多框架用单独的推理引擎生成，又要再放一份 policy 权重。一轮训练里，生成往往是最花时间的部分。
      - 四个模型不必一样大。InstructGPT 给 175B 的 policy 配的是 6B 的 reward model（论文说 175B 的 reward model 训练不稳定），value model 也从这个 reward model 初始化。
      - 放不下时，用 ZeRO-3 / FSDP 把两个要训练的模型切到多张卡上：8 张卡时 PPO 每卡约 $252/8 \approx 31.5$ GB，再加激活值。
  - id: align-dpo-derivation
    type: 概念
    q: DPO 为什么不需要 reward model？从 RLHF 的目标推一遍。
    a: |
      RLHF 的目标是在 KL 约束下最大化 reward：

      $$\max_{\pi}\ \mathbb{E}_{x,\, y\sim\pi}\big[r(x,y)\big] - \beta\, \mathbb{D}_\text{KL}\big[\pi(y|x)\,\|\,\pi_\text{ref}(y|x)\big]$$

      1. 这个问题有闭式解：$\pi^*(y|x) = \frac{1}{Z(x)}\pi_\text{ref}(y|x)\exp\big(r(x,y)/\beta\big)$。$Z(x)$ 要对所有可能的回答求和，算不出来。
      2. 反过来，把 reward 用策略表示：$r(x,y) = \beta\log\frac{\pi^*(y|x)}{\pi_\text{ref}(y|x)} + \beta\log Z(x)$。
      3. 偏好用 Bradley-Terry 模型：$p(y_w \succ y_l \mid x) = \sigma\big(r(x,y_w) - r(x,y_l)\big)$。两个回答的 reward 相减，$\beta\log Z(x)$ 正好抵消。
      4. 把 $\pi^*$ 换成要训练的 $\pi_\theta$，在偏好数据上做最大似然：

      $$\mathcal{L}_\text{DPO} = -\mathbb{E}\Big[\log\sigma\Big(\beta\log\frac{\pi_\theta(y_w|x)}{\pi_\text{ref}(y_w|x)} - \beta\log\frac{\pi_\theta(y_l|x)}{\pi_\text{ref}(y_l|x)}\Big)\Big]$$

      reward model 并没有消失，而是藏进了 policy：$\hat r_\theta = \beta\log\frac{\pi_\theta}{\pi_\text{ref}}$ 就是隐式 reward，论文标题 "Your Language Model is Secretly a Reward Model" 说的就是这个。训练变成固定数据集上的二分类问题，不需要采样，也不需要 value model。

      追问：DPO 依赖两点。一是偏好服从 Bradley-Terry 模型。二是偏好数据和 $\pi_\text{ref}$ 的分布接近，所以 DPO 论文在没有现成 SFT 模型时，先在 chosen 回答上做最大似然得到 $\pi_\text{ref}$。另外，偏好几乎是确定的时候（同一对总是同一边赢），IPO 的分析指出 DPO 会把 rejected 回答的概率一直推向 0，$\beta$ 再大也拦不住。
  - id: align-ppo-gae
    type: 概念
    q: PPO 里的 value model 和 GAE 起什么作用？GRPO 为什么能把 value model 去掉？
    a: |
      RLHF 里一个回答的 reward 只在最后一个 token 给出（每个 token 上还有 KL 惩罚）。为了给每个 token 分配功劳，PPO 训练一个 value model $V(s_t)$，预测从第 $t$ 个 token 往后的期望回报，再用 GAE 算优势：

      $$\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t), \qquad \hat A_t = \sum_{l\ge 0}(\gamma\lambda)^l\,\delta_{t+l}$$

      $\lambda$ 在偏差和方差之间折中：$\lambda = 0$ 只看一步，方差小，但准不准全看 $V$；$\lambda = 1$ 就是蒙特卡洛回报减去 $V(s_t)$，无偏但方差大。

      代价是 value model 一般和 policy 差不多大，也要训练，显存和计算都多一份；它还要从只在结尾出现的 reward 里学会给每个前缀打分，本身就不好训。

      GRPO 的做法：同一道题采样 $G$ 个回答，用这组回答的平均分当 baseline，$\hat A_i = \big(r_i - \text{mean}(\mathbf r)\big)/\text{std}(\mathbf r)$，同一个回答的所有 token 共用这个优势。这是蒙特卡洛估计，不用学 $V$。

      - 好处：少训练一个大模型；「最后答对没有」这种 reward 用起来很自然。
      - 坏处：每道题要采样很多次（DeepSeekMath 每题采样 64 个）；同一个回答里每个 token 的优势都一样，没有逐 token 的功劳分配。
      - 同样思路的还有 RLOO：每个样本的 baseline 用同组其余 $k-1$ 个样本的平均，不把自己算进去。
  - id: align-grpo-variants
    type: 对比
    q: GRPO 的 loss 有哪些已知的偏差？Dr. GRPO 和 DAPO 各自怎么改？
    a: |
      GRPO 的目标（省略 KL 项）：

      $$\frac1G\sum_{i=1}^G\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\min\Big(\rho_{i,t}\hat A_i,\ \text{clip}(\rho_{i,t}, 1-\varepsilon, 1+\varepsilon)\,\hat A_i\Big),\qquad \hat A_i = \frac{r_i - \text{mean}(\mathbf r)}{\text{std}(\mathbf r)}$$

      $\rho_{i,t}$ 是新旧策略在第 $t$ 个 token 上的概率比。Dr. GRPO 指出两个归一化各带来一种偏差：

      - **除以回答长度 $|o_i|$**：答错（$\hat A_i < 0$）时，回答越长，每个 token 分到的惩罚越小，错误的回答会越写越长；答对时则偏向更短的回答。
      - **除以组内标准差**：分数几乎一样的组（太简单或太难的题）标准差很小，优势被放大，这些题在更新里的权重反而更高。

      **Dr. GRPO**：两处都去掉。不再除以标准差；也不按每个回答的长度平均，改成除以一个常数（例如最大生成长度）。

      **DAPO** 的四个改动：

      1. **Clip-Higher**：上下界分开设，$\varepsilon_\text{low} = 0.2$，$\varepsilon_\text{high} = 0.28$。放宽上界，原本概率低的 token 也能被明显抬高，保持探索，避免熵塌缩。
      2. **Dynamic Sampling**：过滤掉全对或全错的组（这些组的优势全是 0，没有梯度），继续采样，直到 batch 里都是有效的组。
      3. **token 级的 loss**：一组里所有 token 的 loss 加起来，再除以总 token 数 $\sum_i|o_i|$。长回答里的每个 token 不再因为回答长而被稀释。
      4. **Overlong Reward Shaping**：对超长的回答按长度逐步加罚，减少截断带来的 reward 噪声。

      DAPO 还去掉了 KL 项，理由是训练长链推理时，模型本来就要离初始模型很远。
  - id: align-k3-kl
    type: 计算
    q: GRPO 用 $\frac{\pi_\text{ref}}{\pi_\theta} - \log\frac{\pi_\text{ref}}{\pi_\theta} - 1$ 估计 KL 散度。证明它非负，并且是 $\mathbb{D}_\text{KL}[\pi_\theta\|\pi_\text{ref}]$ 的无偏估计。
    a: |
      记 $x = \log\frac{\pi_\text{ref}(o_t)}{\pi_\theta(o_t)}$，这个估计量是 $k_3 = e^x - x - 1$。

      - **非负**：$f(x) = e^x - x - 1$ 的导数 $f'(x) = e^x - 1$ 在 $x < 0$ 时为负、$x > 0$ 时为正，最小值是 $f(0) = 0$。所以 $k_3 \ge 0$，只有两个分布在这个 token 上概率相同时才等于 0。
      - **无偏**：token 是从 $\pi_\theta$ 采样的，$\mathbb{E}_{\pi_\theta}\big[\frac{\pi_\text{ref}}{\pi_\theta}\big] = \sum_o \pi_\text{ref}(o) = 1$，所以

      $$\mathbb{E}_{\pi_\theta}[k_3] = 1 - \mathbb{E}_{\pi_\theta}\Big[\log\frac{\pi_\text{ref}}{\pi_\theta}\Big] - 1 = \mathbb{E}_{\pi_\theta}\Big[\log\frac{\pi_\theta}{\pi_\text{ref}}\Big] = \mathbb{D}_\text{KL}[\pi_\theta\|\pi_\text{ref}]$$

      对比最直接的估计 $k_1 = -x = \log\frac{\pi_\theta}{\pi_\text{ref}}$：它也无偏，但单个样本可以是负数。$k_3$ 等于 $k_1$ 加上一个期望为 0 的项 $e^x - 1$，每个样本都非负；两个分布接近时方差通常也更小。

      GRPO 和 PPO 放 KL 的位置也不一样：PPO（InstructGPT 的做法）把 $-\beta\log\frac{\pi_\theta}{\pi_\text{ref}}$ 加进每个 token 的 reward，经过 GAE 进入优势；GRPO 把 $\beta k_3$ 直接加进 loss，不参与优势的计算。
  - id: align-dpo-loss-impl
    type: 手撕
    q: 给你 policy 和 reference 在一批偏好对上的 logits，实现 DPO loss。哪些地方容易写错？
    a: |
      完整代码和测试见本页「手撕」一节，核心只有几行：

      ```python
      def dpo_loss(pi_chosen, pi_rejected, ref_chosen, ref_rejected, beta=0.1):
          chosen = beta * (pi_chosen - ref_chosen)        # 隐式 reward
          rejected = beta * (pi_rejected - ref_rejected)
          loss = -F.logsigmoid(chosen - rejected).mean()
          return loss, chosen.detach(), rejected.detach()
      ```

      容易写错的地方：

      1. **错位**：`logits[:, t]` 预测的是第 $t+1$ 个 token，labels 要左移一位再对齐。
      2. **mask**：只算回答部分的 log-prob，prompt 和 padding 都要 mask 掉。
      3. **求和，不是平均**：序列的 $\log\pi(y|x)$ 是每个 token 的 log-prob 之和。按长度平均就不再是 DPO 的目标，会改变对长短回答的偏好。
      4. **reference 不带梯度**：在 `torch.no_grad()` 下算，或者训练前一次算好存下来。
      5. **数值稳定**：用 `logsigmoid`，不要写成 `log(sigmoid(·))`。
      6. **效率**：chosen 和 rejected 拼进同一个 batch 做一次 forward，比分两次快。

      梯度：

      $$\nabla_\theta\mathcal L = -\beta\,\mathbb E\Big[\sigma\big(\hat r_\theta(x,y_l) - \hat r_\theta(x,y_w)\big)\big(\nabla_\theta\log\pi_\theta(y_w|x) - \nabla_\theta\log\pi_\theta(y_l|x)\big)\Big]$$

      隐式 reward 排错得越厉害（$\hat r_\theta(x,y_l) > \hat r_\theta(x,y_w)$），这一对的权重越大。训练时可以监控 chosen 和 rejected 的隐式 reward、二者之差，以及 chosen 更高的比例。policy 等于 reference 时 loss 正好是 $\log 2$，可以用来检查实现。
  - id: align-choose-method
    type: 开放
    q: 手上有一个 SFT 过的模型，要继续做对齐。什么情况下选 DPO，什么情况下选 PPO 或 GRPO？
    a: |
      先看 reward 从哪来：

      - **只有一批人工标注的偏好对，没有可靠的 reward model**：DPO 或它的变体最省事。离线训练，只要 policy 和 reference，超参少。风险一是偏好数据由别的模型生成，和当前 policy 的分布不一致；二是偏好几乎确定时会过拟合，可以换 IPO 这类加了正则的 loss，或者早停。
      - **答案能自动判对错**（数学题对答案、代码跑单测）：适合 GRPO 这类在线 RL。reward 由规则算，不容易被 hack；不需要 value model，省显存。DeepSeek-R1 走的就是这条路。要注意题目难度：全对或全错的组没有梯度，需要筛题，或者像 DAPO 那样动态采样。
      - **有训练好的 reward model，任务是开放的**（对话、写作）：用 PPO，或者 GRPO、RLOO 这类不需要 value model 的方法在线优化。在线的好处是 policy 在自己生成的回答上得到反馈，不受离线数据分布的限制。代价是工程量大，还要防 reward hacking：保留 KL 惩罚、监控回答长度、用新数据定期重训 reward model。RLOO 的论文认为，PPO 的很多组件在 LLM 的 RLHF 里并不必要。

      也可以组合起来：先用 DPO 对齐到一个不错的起点，再做在线 RL；或者做迭代式的 DPO，每轮用当前 policy 生成新回答、重新标注偏好，缩小分布差异。

      回答时讲清三点：reward 信号从哪来、可信度如何；在线还是离线（分布偏移）；算力和工程成本。
related: [zero-fsdp]
papers:
  - { title: "High-Dimensional Continuous Control Using Generalized Advantage Estimation", arxiv: "1506.02438", year: 2015 }
  - { title: "Proximal Policy Optimization Algorithms", arxiv: "1707.06347", year: 2017 }
  - { title: "Fine-Tuning Language Models from Human Preferences", arxiv: "1909.08593", year: 2019 }
  - { title: "Training language models to follow instructions with human feedback", arxiv: "2203.02155", year: 2022 }
  - { title: "Direct Preference Optimization: Your Language Model is Secretly a Reward Model", arxiv: "2305.18290", year: 2023 }
  - { title: "A General Theoretical Paradigm to Understand Learning from Human Preferences", arxiv: "2310.12036", year: 2023 }
  - { title: "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models", arxiv: "2402.03300", year: 2024 }
  - { title: "Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs", arxiv: "2402.14740", year: 2024 }
  - { title: "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning", arxiv: "2501.12948", year: 2025 }
  - { title: "DAPO: An Open-Source LLM Reinforcement Learning System at Scale", arxiv: "2503.14476", year: 2025 }
  - { title: "Understanding R1-Zero-Like Training: A Critical Perspective", arxiv: "2503.20783", year: 2025 }
  - { title: "Group Sequence Policy Optimization", arxiv: "2507.18071", year: 2025 }
reviewed: false
updated: 2026-12-15
---
import Callout from '@/components/content/Callout.astro';
import Compare from '@/components/compare/Compare.astro';
import ComparePanel from '@/components/compare/ComparePanel.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import TrainLoop from '@/components/viz/TrainLoop';

## 直觉

对齐（alignment）要让模型的回答更符合人的偏好。经典的 RLHF 分三步：先 SFT；再用人工标注的偏好对训练一个 reward model；最后用强化学习（PPO）最大化 reward，同时用 KL 惩罚拉住模型，不让它离 SFT 模型太远。

三种方法的区别，从「一轮训练要几个模型」就能看出来：

- **PPO** 要 4 个：生成回答、被训练的 policy；冻结的 reference（一般就是 SFT 模型，用来算 KL）；冻结的 reward model（给回答打分）；要训练的 value model（估计每个前缀的期望回报，把最终的分数分摊到每个 token）。
- **GRPO** 去掉 value model：同一道题采样一组回答，比组内平均分高的回答优势为正，低的为负。reward 可以来自 reward model，也可以来自规则（答案对不对）。
- **DPO** 连 reward model 和在线采样也去掉：RLHF 目标的最优策略和 reward 之间有一一对应的关系，于是可以直接在偏好对上训练 policy，reward 隐含在 $\beta\log\frac{\pi_\theta}{\pi_\text{ref}}$ 里。

<mark>模型越少，训练越省；代价是学习信号从「在线、逐 token」变成「在线、逐回答」，再变成「离线、逐对」。</mark>

## 图示

<Compare
  label="PPO、GRPO、DPO：一轮训练要用几个模型"
  legend={[
    { tone: 'accent', label: '要训练' },
    { tone: 'muted', label: '冻结，只做推理' },
  ]}
  legendNote="虚线框：这种方法不需要这个模型。方块下面是一轮训练的步骤"
  corner="方法"
  mobile="stack"
  columns={[
    { label: '模型（其中训练）' },
    { label: 'reward', hl: 'reward' },
    { label: 'value model', key: true, hl: 'value' },
    { label: '数据', key: true },
    { label: '优势 / 学习信号' },
  ]}
  rows={[
    { name: 'PPO', cells: ['4（2）', 'reward model，冻结', '要训练，常用 reward model 初始化', '在线采样', 'GAE 算出的逐 token $\\hat A_t$'] },
    { name: 'GRPO', cells: ['3（1）', 'reward model 或规则', '不需要', '在线，每题采样 $G$ 个', '组内标准化 $(r_i - \\bar r)/\\sigma$'] },
    { name: 'DPO', cells: ['2（1）', '不需要，隐式', '不需要', '离线偏好对', '两个隐式 reward $\\beta\\log\\frac{\\pi_\\theta}{\\pi_\\text{ref}}$ 之差'] },
  ]}
>
  <ComparePanel name="PPO" note="在线 RL，value model 算优势">
    <TrainLoop method="ppo" />
  </ComparePanel>
  <ComparePanel name="GRPO" note="组内平均分当 baseline" from="去掉 value model">
    <TrainLoop method="grpo" />
  </ComparePanel>
  <ComparePanel name="DPO" note="偏好对上的分类 loss" from="再去掉 reward model 和采样">
    <TrainLoop method="dpo" />
  </ComparePanel>
  <Fragment slot="caption">

按模型个数从多到少排列（4 → 3 → 2），不是提出的先后：PPO 最早用于语言模型的 RLHF（2019 年的偏好微调、2022 年的 InstructGPT），DPO 发表于 2023 年，GRPO 发表于 2024 年。电脑上把鼠标移到某个模型方块上（手机上点一下），三个面板里的同一个模型和表格里对应的列会一起高亮。

  </Fragment>
</Compare>

## 推导

**PPO（RLHF 版）。** 每个 token 的 reward 是：最后一个 token 拿到 reward model 的分数，每个 token 都扣掉 KL 惩罚。

$$
r_t = \mathbb{1}[t = T]\; r_\phi(x, o) - \beta\log\frac{\pi_\theta(o_t \mid s_t)}{\pi_\text{ref}(o_t \mid s_t)}
$$

用 value model 和 GAE 算出 $\hat A_t$，再最大化 clip 目标：

$$
\mathcal{J}_\text{PPO} = \mathbb{E}_t\Big[\min\big(\rho_t\hat A_t,\ \text{clip}(\rho_t, 1-\varepsilon, 1+\varepsilon)\,\hat A_t\big)\Big],\qquad \rho_t = \frac{\pi_\theta(o_t \mid s_t)}{\pi_{\theta_\text{old}}(o_t \mid s_t)}
$$

value model 同时用回归 loss 拟合回报。clip 的作用：概率比已经越过 $1 \pm \varepsilon$、而且还在朝有利的方向走时，梯度为 0，防止在同一批数据上更新过头。

**GRPO。** 同一道题 $q$ 采样 $G$ 个回答 $\{o_i\}$，打分得到 $\mathbf r$。优势 $\hat A_{i,t} = \frac{r_i - \text{mean}(\mathbf r)}{\text{std}(\mathbf r)}$，对回答里的每个 token 都一样：

$$
\mathcal{J}_\text{GRPO} = \frac1G\sum_{i=1}^G\frac1{|o_i|}\sum_{t=1}^{|o_i|}\Big[\min\big(\rho_{i,t}\hat A_{i,t},\ \text{clip}(\rho_{i,t}, 1-\varepsilon, 1+\varepsilon)\,\hat A_{i,t}\big) - \beta\,\mathbb{D}_\text{KL}\big[\pi_\theta\,\|\,\pi_\text{ref}\big]\Big]
$$

KL 用 $k_3$ 估计（推导见面试追问），直接放进 loss，不进 reward。

**DPO。** 从带 KL 约束的 RLHF 目标出发，最优策略是 $\pi^*(y|x) \propto \pi_\text{ref}(y|x)\,e^{r(x,y)/\beta}$。反解出 $r = \beta\log\frac{\pi^*}{\pi_\text{ref}} + \beta\log Z(x)$，代入 Bradley-Terry 偏好模型，$Z(x)$ 抵消：

$$
\mathcal{L}_\text{DPO} = -\mathbb{E}_{(x, y_w, y_l)}\Big[\log\sigma\Big(\beta\log\frac{\pi_\theta(y_w|x)}{\pi_\text{ref}(y_w|x)} - \beta\log\frac{\pi_\theta(y_l|x)}{\pi_\text{ref}(y_l|x)}\Big)\Big]
$$

<Callout type="warn">
三个方法里的 $\beta$ 都在控制「离 reference 多远」，但用法不同：PPO 里它乘每个 token 上的 KL 惩罚；GRPO 里它乘 loss 里的 KL 项（DeepSeekMath 用 0.04）；DPO 里它是原始目标的 KL 系数，训练时不显式算 KL，只体现为隐式 reward 的缩放。三者的数值不能直接比较。
</Callout>

**之后的改进。**

- **Dr. GRPO**：去掉按回答长度和按组内标准差的归一化，消除「错误回答越写越长」和「难度」两种偏差。
- **DAPO**：上下界分开的 clip（Clip-Higher）、过滤全对或全错的组、token 级平均的 loss、超长回答的长度惩罚，并去掉 KL 项。
- **GSPO**：概率比改用整个序列的似然比，clip 也按序列做，而不是逐 token。

## 手撕

下面实现最常被要求手写的几部分：序列 log-prob、DPO loss、GRPO 的组内优势，以及带 clip 和 $k_3$ KL 的 GRPO loss。测试检查：policy 等于 reference 时 DPO loss 是 $\log 2$；梯度方向正确，并按「排错的程度」加权；全对或全错的组优势为 0；clip 只在有利的方向截断梯度；$k_3$ KL 在两个方向都非负。带琥珀色竖线的行和上面图里的模型联动：隐式 reward 对应 reward model，组内平均分对应它取代的 value model，$k_3$ KL 对应 reference。

<AnnotatedCode src="alignment-rl/ppo_dpo_grpo.py" region="main" />
````

- [ ] **Step 9: 构建并检查页面**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected: typecheck 退出码 0；Vitest `Tests  221 passed (221)`；pytest `43 passed`；构建成功，`13 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/ppo-dpo-grpo.spec.ts`
Expected: `9 passed, 1 skipped`（5 个测试 × 2 个项目；「上下堆叠」只在 mobile 跑）。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected: 全部通过，0 failed。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 人工看一遍**

`npm run preview`，打开 `http://localhost:4399/alignment-rl/ppo-dpo-grpo/`，1280 宽和 390 宽、亮色和暗色各看一次：
- 电脑上 3 个面板一行，箭头上写「去掉 value model」「再去掉 reward model 和采样」；手机上上下堆叠，箭头朝下。
- 主色方块（要训练的模型）上的字在暗色主题下清楚；虚线框（不需要的模型）一眼能和灰色（冻结）分开。
- 鼠标移到 value model 上：三个面板的 value model、维度表的 value model 列、代码里 `mean = …` 那一行一起高亮。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 11: 提交**

```bash
git add solutions/alignment-rl/ppo_dpo_grpo.py solutions/alignment-rl/test_ppo_dpo_grpo.py tests/e2e/ppo-dpo-grpo.spec.ts src/data/glossary.ts src/content/topics/alignment-rl/ppo-dpo-grpo.mdx
git commit -m "feat: ppo-dpo-grpo topic with DPO and GRPO loss solutions, tests and E2E"
```

---

### Task 7: MLP 计算图分步图（`MlpBackpropStepper`）

**推荐模型：** cheap（代码完整，照抄）

**Files:**
- Create: `src/lib/mlp-graph.ts`
- Create: `tests/unit/mlp-graph.test.ts`
- Create: `src/components/viz/MlpGraph.tsx`
- Create: `tests/unit/mlp-graph-figure.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加一节）

**Interfaces:**
- Consumes（Plan 2a）：`Board`、`Block`、`Arrow`（`label` 写在线段中点上方）、`Stepper`；Task 3 的通用规则。
- Produces（Task 8 用）：
  - `src/lib/mlp-graph.ts`：`MlpNode = 'z1' | 'h' | 'z2' | 'loss' | 'dz2' | 'dw2' | 'dh' | 'dz1' | 'dw1'`、`MLP_ORDER`（第 i 步算出 `MLP_ORDER[i]`）、`MLP_STEP_COUNT = 9`、`MLP_FORWARD = 4`、`Phase = 'todo' | 'now' | 'done'`、`mlpCurrent(step)`、`mlpPhase(node, step)`、`MlpEdge`、`MLP_EDGES`、`MLP_USES`、`MLP_LABEL`、`MLP_EQ`、几何 `MG`、`MLP_POS`、`edgeEnds(edge)`。
  - `src/components/viz/MlpGraph.tsx`：默认导出 `MlpBackpropStepper`（无 props，MDX 里写 `<MlpBackpropStepper client:visible />`）；也导出 `MLP_STEPS`、`MlpGraphFigure({ step })`。节点是 `g.mlpg__node.mlpg__node--{todo|now|done}`，`data-hl` 是节点 id（输入 `x` 没有 `data-hl`）；backward 时要读的 forward 值多一个类 `mlpg__node--used`；外层 `.mlpg[data-pass="forward|backward"]`；公式 `text.mlpg__eq`。

- [ ] **Step 1: 写纯函数的失败测试**

`tests/unit/mlp-graph.test.ts`：

```ts
import { describe, expect, it } from 'vitest';
import { edgeEnds, MLP_EDGES, MLP_EQ, MLP_FORWARD, MLP_ORDER, MLP_STEP_COUNT, MLP_USES, mlpCurrent, mlpPhase, MG } from '../../src/lib/mlp-graph';

describe('mlpPhase', () => {
  it('runs 4 forward steps and then 5 backward steps', () => {
    expect(MLP_STEP_COUNT).toBe(9);
    expect(MLP_ORDER.slice(0, MLP_FORWARD)).toEqual(['z1', 'h', 'z2', 'loss']);
    expect(MLP_ORDER.slice(MLP_FORWARD)).toEqual(['dz2', 'dw2', 'dh', 'dz1', 'dw1']);
  });
  it('marks earlier nodes done, the current one now, later ones todo', () => {
    expect(mlpPhase('z1', 0)).toBe('now');
    expect(mlpPhase('h', 0)).toBe('todo');
    expect(mlpPhase('loss', 4)).toBe('done');
    expect(mlpPhase('dz2', 4)).toBe('now');
    expect(mlpPhase('dw1', 8)).toBe('now');
    expect(MLP_ORDER.map((n) => mlpPhase(n, 8)).filter((p) => p === 'done')).toHaveLength(8);
  });
  it('names the node computed at each step', () => {
    expect(mlpCurrent(0)).toBe('z1');
    expect(mlpCurrent(4)).toBe('dz2');
    expect(mlpCurrent(8)).toBe('dw1');
    expect(() => mlpCurrent(9)).toThrow('mlpCurrent: step must be an integer in [0, 8], got 9');
  });
  it('rejects steps outside the graph', () => {
    expect(() => mlpPhase('z1', 9)).toThrow('mlpPhase: step must be an integer in [0, 8], got 9');
    expect(() => mlpPhase('z1', -1)).toThrow('got -1');
    expect(() => mlpPhase('z1', 1.5)).toThrow('got 1.5');
  });
});

describe('graph wiring', () => {
  it('feeds every node from exactly one edge, in an order where inputs come first', () => {
    for (const n of MLP_ORDER) expect(MLP_EDGES.filter((e) => e.to === n)).toHaveLength(1);
    for (const e of MLP_EDGES) {
      if (e.from !== 'x') expect(MLP_ORDER.indexOf(e.from)).toBeLessThan(MLP_ORDER.indexOf(e.to));
    }
  });
  it('only reads forward values from the cache during backward', () => {
    for (const [node, uses] of Object.entries(MLP_USES)) {
      expect(MLP_ORDER.indexOf(node as (typeof MLP_ORDER)[number])).toBeGreaterThanOrEqual(MLP_FORWARD);
      for (const u of uses ?? []) if (u !== 'x') expect(MLP_ORDER.indexOf(u)).toBeLessThan(MLP_FORWARD);
    }
    expect(MLP_USES.dw2).toEqual(['h']);
  });
  it('has an equation for every step', () => {
    expect(Object.keys(MLP_EQ).sort()).toEqual([...MLP_ORDER].sort());
  });
  it('connects same-row nodes side to side and rows top to bottom', () => {
    expect(edgeEnds(MLP_EDGES[0])).toEqual({ x1: 44, y1: 25, x2: 76, y2: 25 });
    // backward 在中间一行从右往左：dz2 → dh
    expect(edgeEnds(MLP_EDGES[6])).toEqual({ x1: 224, y1: 77, x2: 190, y2: 77 });
    // L 的底边 → dz₂ 的右边
    expect(edgeEnds(MLP_EDGES[4])).toEqual({ x1: 316, y1: 36, x2: 264, y2: 77 });
    // dz₂ 的底边 → dW₂ 的顶边
    expect(edgeEnds(MLP_EDGES[5])).toEqual({ x1: 244, y1: 88, x2: 207, y2: MG.ROWS[2] });
  });
});
```

- [ ] **Step 2: 运行，确认失败**

Run: `npx vitest run tests/unit/mlp-graph.test.ts`
Expected: FAIL，找不到 `../../src/lib/mlp-graph`。

- [ ] **Step 3: 实现 `src/lib/mlp-graph.ts`**

```ts
/**
 * 两层 MLP + softmax 交叉熵的计算图，给 mlp-backprop 页的分步图用：
 * x → z1 = xW1 + b1 → h = ReLU(z1) → z2 = hW2 + b2 → L = CE(softmax(z2), y)。
 * 每一步算出一个节点：前 4 步是 forward，后 5 步是 backward。节点 id 同时是联动高亮的 key。
 */
export type MlpNode = 'z1' | 'h' | 'z2' | 'loss' | 'dz2' | 'dw2' | 'dh' | 'dz1' | 'dw1';

/** 计算顺序：第 i 步算出 MLP_ORDER[i] */
export const MLP_ORDER: readonly MlpNode[] = ['z1', 'h', 'z2', 'loss', 'dz2', 'dw2', 'dh', 'dz1', 'dw1'];
export const MLP_STEP_COUNT = MLP_ORDER.length;
/** forward 的步数：step < MLP_FORWARD 是 forward，之后是 backward */
export const MLP_FORWARD = 4;

/** 节点在第 step 步时的状态：还没算 / 这一步正在算 / 已经算好 */
export type Phase = 'todo' | 'now' | 'done';

function checkStep(fn: string, step: number): void {
  if (!Number.isInteger(step) || step < 0 || step >= MLP_STEP_COUNT) {
    throw new Error(`${fn}: step must be an integer in [0, ${MLP_STEP_COUNT - 1}], got ${step}`);
  }
}

/** 第 step 步算出的节点 */
export function mlpCurrent(step: number): MlpNode {
  checkStep('mlpCurrent', step);
  return MLP_ORDER[step];
}

export function mlpPhase(node: MlpNode, step: number): Phase {
  checkStep('mlpPhase', step);
  const i = MLP_ORDER.indexOf(node);
  return i < step ? 'done' : i === step ? 'now' : 'todo';
}

/** 一条边：from 的值参与计算 to；边的状态跟着 to 走 */
export interface MlpEdge {
  from: MlpNode | 'x';
  to: MlpNode;
  /** 边上的运算 */
  op: string;
}

export const MLP_EDGES: readonly MlpEdge[] = [
  { from: 'x', to: 'z1', op: 'W₁' },
  { from: 'z1', to: 'h', op: 'ReLU' },
  { from: 'h', to: 'z2', op: 'W₂' },
  { from: 'z2', to: 'loss', op: 'CE' },
  { from: 'loss', to: 'dz2', op: 'p − Y' },
  { from: 'dz2', to: 'dw2', op: 'hᵀ·' },
  { from: 'dz2', to: 'dh', op: '·W₂ᵀ' },
  { from: 'dh', to: 'dz1', op: 'ReLU′' },
  { from: 'dz1', to: 'dw1', op: 'xᵀ·' },
];

/** backward 每一步要从 forward 的 cache 里读哪个值（图里给它描一圈主色边） */
export const MLP_USES: Readonly<Partial<Record<MlpNode, readonly (MlpNode | 'x')[]>>> = {
  dz2: ['z2'],
  dw2: ['h'],
  dz1: ['z1'],
  dw1: ['x'],
};

/** 每个节点在图里显示的名字 */
export const MLP_LABEL: Readonly<Record<MlpNode | 'x', string>> = {
  x: 'x',
  z1: 'z₁',
  h: 'h',
  z2: 'z₂',
  loss: 'L',
  dz2: 'dz₂',
  dw2: 'dW₂',
  dh: 'dh',
  dz1: 'dz₁',
  dw1: 'dW₁',
};

/** 每一步的公式（图下方显示，顺序和 MLP_ORDER 一致） */
export const MLP_EQ: Readonly<Record<MlpNode, string>> = {
  z1: 'z₁ = x·W₁ + b₁    (B, H)',
  h: 'h = ReLU(z₁)    (B, H)',
  z2: 'z₂ = h·W₂ + b₂    (B, C)',
  loss: 'L = −(1/B)·Σ log softmax(z₂)[y]',
  dz2: 'dz₂ = (softmax(z₂) − Y) / B    (B, C)',
  dw2: 'dW₂ = hᵀ·dz₂    db₂ = Σ dz₂',
  dh: 'dh = dz₂·W₂ᵀ    (B, H)',
  dz1: 'dz₁ = dh ⊙ 1[z₁ > 0]    (B, H)',
  dw1: 'dW₁ = xᵀ·dz₁    db₁ = Σ dz₁',
};

/**
 * 分步图的几何（SVG 坐标）：宽、高、节点宽高；三行的顶边 y（forward 值、反传的梯度、参数梯度）；公式的基线 y；
 * 每个节点的中心 x 和所在的行。
 */
export const MG = { W: 340, H: 158, NW: 40, NH: 22, ROWS: [14, 66, 112], EQ: 152 } as const;

export const MLP_POS: Readonly<Record<MlpNode | 'x', { x: number; row: 0 | 1 | 2 }>> = {
  x: { x: 24, row: 0 },
  z1: { x: 96, row: 0 },
  h: { x: 170, row: 0 },
  z2: { x: 244, row: 0 },
  loss: { x: 316, row: 0 },
  dz2: { x: 244, row: 1 },
  dh: { x: 170, row: 1 },
  dz1: { x: 96, row: 1 },
  dw2: { x: 207, row: 2 },
  dw1: { x: 59, row: 2 },
};

/**
 * 边的起止点：同一行从 from 的侧边连到 to 的侧边；跨行从 from 的底边中点连到 to 的顶边
 * （loss → dz2 从 L 的底边连到 dz₂ 的右边）。
 */
export function edgeEnds(e: MlpEdge): { x1: number; y1: number; x2: number; y2: number } {
  const a = MLP_POS[e.from];
  const b = MLP_POS[e.to];
  const top = (row: number) => MG.ROWS[row];
  const mid = (row: number) => MG.ROWS[row] + MG.NH / 2;
  const half = MG.NW / 2;
  if (a.row === b.row) {
    const dir = b.x > a.x ? 1 : -1;
    return { x1: a.x + dir * half, y1: mid(a.row), x2: b.x - dir * half, y2: mid(b.row) };
  }
  if (e.from === 'loss') return { x1: a.x, y1: top(a.row) + MG.NH, x2: b.x + half, y2: mid(b.row) };
  return { x1: a.x, y1: top(a.row) + MG.NH, x2: b.x, y2: top(b.row) };
}
```

- [ ] **Step 4: 运行，确认通过**

Run: `npx vitest run tests/unit/mlp-graph.test.ts`
Expected: PASS，`Tests  8 passed (8)`。

- [ ] **Step 5: 写组件的失败测试**

`tests/unit/mlp-graph-figure.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import MlpBackpropStepper, { MLP_STEPS, MlpGraphFigure } from '../../src/components/viz/MlpGraph';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('MlpGraphFigure', () => {
  it('starts with only z1 being computed and everything after it still to do', () => {
    const out = renderToStaticMarkup(<MlpGraphFigure step={0} />);
    expect(out).toContain('aria-label="两层 MLP 的计算图，第 1 步：z₁ = x·W₁ + b₁    (B, H)"');
    expect(out).toContain('class="viz-block viz-tone-accent mlpg__node mlpg__node--now" data-hl="z1"');
    expect(count(out, /mlpg__node--now/g)).toBe(1);
    expect(count(out, /mlpg__node--todo/g)).toBe(8);
    expect(count(out, /mlpg__node--done/g)).toBe(1); // 只有输入 x
    expect(count(out, /class="viz-arrow /g)).toBe(9);
    expect(count(out, /class="viz-arrow viz-tone-accent"/g)).toBe(1);
    expect(out).toContain('data-pass="forward"');
  });
  it('at dW2 reads h from the forward cache', () => {
    const out = renderToStaticMarkup(<MlpGraphFigure step={5} />);
    expect(out).toContain('data-pass="backward"');
    expect(out).toContain('class="viz-block viz-tone-accent mlpg__node mlpg__node--now" data-hl="dw2"');
    expect(out).toContain('class="viz-block viz-tone-muted mlpg__node mlpg__node--done mlpg__node--used" data-hl="h"');
    expect(count(out, /mlpg__node--used/g)).toBe(1);
    expect(out).toContain('>dW₂ = hᵀ·dz₂    db₂ = Σ dz₂</text>');
  });
  it('ends with every node computed', () => {
    const out = renderToStaticMarkup(<MlpGraphFigure step={8} />);
    expect(count(out, /mlpg__node--todo/g)).toBe(0);
    expect(count(out, /mlpg__node--done/g)).toBe(9);
    expect(out).toContain('class="viz-block viz-tone-muted mlpg__node mlpg__node--done mlpg__node--used"');
  });
});

describe('MlpBackpropStepper', () => {
  it('renders the first of 9 steps', () => {
    expect(MLP_STEPS).toHaveLength(9);
    const out = renderToStaticMarkup(<MlpBackpropStepper />);
    expect(out).toContain('<span class="viz-stepper__count mono">1 / 9</span>');
    expect(out).toContain('forward ①：第一层线性');
  });
});
```

- [ ] **Step 6: 运行，确认失败**

Run: `npx vitest run tests/unit/mlp-graph-figure.test.tsx`
Expected: FAIL，找不到 `../../src/components/viz/MlpGraph`。

- [ ] **Step 7: 实现组件**

`src/components/viz/MlpGraph.tsx`：

```tsx
import {
  edgeEnds,
  MG,
  MLP_EDGES,
  MLP_EQ,
  MLP_FORWARD,
  MLP_LABEL,
  MLP_ORDER,
  MLP_POS,
  MLP_STEP_COUNT,
  MLP_USES,
  mlpCurrent,
  mlpPhase,
  type MlpNode,
  type Phase,
} from '../../lib/mlp-graph';
import { Arrow } from './primitives/Arrow';
import { Block } from './primitives/Block';
import { Board } from './primitives/Board';
import { Stepper, type StepDef } from './Stepper';

/** 9 步的标题和说明（顺序和 src/lib/mlp-graph.ts 的 MLP_ORDER 一致） */
export const MLP_STEPS: StepDef[] = [
  { title: 'forward ①：第一层线性', caption: 'x 是 (B, D) 的一批输入。z₁ = x·W₁ + b₁，形状 (B, H)。x 要留在 cache 里，最后算 dW₁ 要用。' },
  { title: 'forward ②：ReLU', caption: 'h = max(z₁, 0)。z₁ 也要存下来（或者只存 z₁ > 0 的掩码），反传时靠它决定梯度能不能通过。' },
  { title: 'forward ③：第二层线性', caption: 'z₂ = h·W₂ + b₂，形状 (B, C)，就是 logits。h 也要存，算 dW₂ 要用。' },
  { title: 'forward ④：softmax + 交叉熵', caption: 'L 是每个样本 −log softmax(z₂)[y] 的平均。先减掉每行的最大值再取指数，避免溢出。' },
  { title: 'backward ①：loss 对 logits 的梯度', caption: 'softmax 和交叉熵合起来求导，结果很简单：dz₂ = (softmax(z₂) − Y) / B，Y 是 one-hot 标签。每一行加起来都是 0。' },
  { title: 'backward ②：第二层的参数梯度', caption: 'dW₂ = hᵀ·dz₂，db₂ 是 dz₂ 沿 batch 求和。形状和 W₂、b₂ 完全一样，这是手写时最先该检查的地方。' },
  { title: 'backward ③：传回隐藏层', caption: 'dh = dz₂·W₂ᵀ。线性层的反传就是乘转置：对输入的梯度右乘 Wᵀ，对权重的梯度左乘输入的转置。' },
  { title: 'backward ④：穿过 ReLU', caption: 'dz₁ = dh ⊙ 1[z₁ > 0]。forward 时被截成 0 的单元，梯度也是 0；对所有输入都为 0 的神经元就是「死掉」的 ReLU。' },
  { title: 'backward ⑤：第一层的参数梯度', caption: 'dW₁ = xᵀ·dz₁，db₁ 是 dz₁ 沿 batch 求和。x 是输入，不需要它的梯度，反传到这里结束。' },
];

if (MLP_STEPS.length !== MLP_STEP_COUNT) throw new Error('MLP_STEPS must match MLP_STEP_COUNT');

function Node({ id, phase, used }: { id: MlpNode | 'x'; phase: Phase; used: boolean }) {
  const p = MLP_POS[id];
  return (
    <Block
      x={p.x - MG.NW / 2}
      y={MG.ROWS[p.row]}
      w={MG.NW}
      h={MG.NH}
      tone={phase === 'now' ? 'accent' : 'muted'}
      dashed={phase === 'todo'}
      hl={id === 'x' ? undefined : id}
      label={MLP_LABEL[id]}
      className={`mlpg__node mlpg__node--${phase}${used ? ' mlpg__node--used' : ''}`}
    />
  );
}

/**
 * 两层 MLP 的计算图在第 step 步时的状态：上行是 forward 的值，中间一行是反传的梯度，下行是参数梯度。
 * 正在算的节点和它的入边用主色，算好的用灰色，还没算的画成虚线框；backward 这一步要读的 forward 值描一圈主色边。
 * 联动 key：z1、h、z2、loss、dz2、dw2、dh、dz1、dw1。
 */
export function MlpGraphFigure({ step }: { step: number }) {
  const cur = mlpCurrent(step);
  const uses = new Set(MLP_USES[cur] ?? []);
  const backward = step >= MLP_FORWARD;
  return (
    <div className="mlpg" data-pass={backward ? 'backward' : 'forward'}>
      <Board width={MG.W} height={MG.H} label={`两层 MLP 的计算图，第 ${step + 1} 步：${MLP_EQ[cur]}`}>
        <text className="mlpg__row" x={0} y={MG.ROWS[0] - 5}>
          forward
        </text>
        <text className="mlpg__row" x={0} y={MG.ROWS[1] + MG.NH / 2} dominantBaseline="central">
          backward
        </text>
        {MLP_EDGES.map((e) => {
          const phase = mlpPhase(e.to, step);
          return (
            <Arrow
              key={`${e.from}-${e.to}`}
              {...edgeEnds(e)}
              tone={phase === 'now' ? 'accent' : 'muted'}
              dashed={phase === 'todo'}
              label={e.op}
            />
          );
        })}
        <Node id="x" phase="done" used={uses.has('x')} />
        {MLP_ORDER.map((n) => (
          <Node key={n} id={n} phase={mlpPhase(n, step)} used={uses.has(n)} />
        ))}
        <text className="mlpg__eq" x={MG.W / 2} y={MG.EQ} textAnchor="middle">
          {MLP_EQ[cur]}
        </text>
      </Board>
    </div>
  );
}

/** mlp-backprop 页「图示」的分步动画：两层 MLP 先 forward 4 步、再 backward 5 步 */
export default function MlpBackpropStepper() {
  return (
    <Stepper label="两层 MLP 的 forward 和 backward：每一步算出计算图里的一个节点" steps={MLP_STEPS}>
      {(step) => <MlpGraphFigure step={step} />}
    </Stepper>
  );
}
```

- [ ] **Step 8: 追加样式**

在 `src/styles/viz.css` 末尾追加（前面空一行）。公式里用连续空格隔开形状，所以 `.mlpg__eq` 要 `white-space: pre`：

```css
/* ---------- MLP 计算图（mlp-backprop 的分步图 MlpBackpropStepper） ---------- */
.mlpg .viz-svg { max-width: 520px; margin-inline: auto; }
.mlpg__node--todo .viz-block__rect { fill: none; }
.viz-svg .mlpg__node--todo .viz-block__label { fill: var(--text-2); }
.mlpg__node--used .viz-block__rect { stroke: var(--accent); stroke-width: 2; }
.viz-svg .mlpg__row { font-size: 9px; fill: var(--text-2); }
.viz-svg .mlpg__eq { font-size: 11px; white-space: pre; }
.mlpg__node .viz-block__rect { transition: fill 0.2s, stroke 0.2s; }
@media (prefers-reduced-motion: reduce) {
  .mlpg__node .viz-block__rect { transition: none; }
}
```

- [ ] **Step 9: 运行全部检查**

Run: `npx vitest run tests/unit/mlp-graph-figure.test.tsx`
Expected: PASS，`Tests  4 passed (4)`。

Run: `npm run typecheck && npx vitest run && npm run build`
Expected: typecheck 退出码 0；Vitest `Tests  233 passed (233)`；构建成功，`13 page(s) built`。

- [ ] **Step 10: 提交**

```bash
git add src/lib/mlp-graph.ts tests/unit/mlp-graph.test.ts src/components/viz/MlpGraph.tsx tests/unit/mlp-graph-figure.test.tsx src/styles/viz.css
git commit -m "feat: MLP computation-graph stepper"
```

---

### Task 8: mlp-backprop 知识点（NumPy 反向传播 + 梯度检查 + 页面 + E2E）

**推荐模型：** cheap（内容完整，照抄）

**Files:**
- Create: `solutions/coding/mlp_backprop.py`
- Create: `solutions/coding/test_mlp_backprop.py`
- Create: `tests/e2e/mlp-backprop.spec.ts`
- Modify: `src/data/glossary.ts`
- Create: `src/content/topics/coding/mlp-backprop.mdx`

**Interfaces:**
- Consumes：Task 7 的 `MlpBackpropStepper`；Task 2 的 `tests/e2e/viz-helpers.ts`；Plan 2b 的 `AnnotatedCode`、`Callout`。
- Produces：
  - `solutions/coding/mlp_backprop.py`（NumPy）：`init_params(d_in, d_hidden, n_classes, seed=0) -> {"W1", "b1", "W2", "b2"}`（Kaiming 初始化）、`forward(params, x, y) -> (loss, cache)`、`backward(params, cache) -> grads`（键和 `params` 一样）、`sgd_step(params, grads, lr)`（原地更新）。region `main`；`@step:1`–`@step:5`；`@hl` 依次是 `z1`、`h`、`z2`、`loss`、`dz2`、`dw2`、`dh`、`dz1`、`dw1`（和 Task 7 计算图的节点 id 一一对应）；1 个 ⚠️、2 个 💡。
  - 页面 `/coding/mlp-backprop/`，6 道题：`mlp-softmax-ce-grad`、`mlp-linear-backward`、`mlp-flops-6n`、`mlp-grad-check`、`mlp-vanishing-grad`、`mlp-autodiff-modes`。`related: [zero-fsdp]`。
  - 缩写：`MLP`、`GELU`、`RNN`、`VJP`、`JVP`。

- [ ] **Step 1: 写失败的 pytest**

`solutions/coding/test_mlp_backprop.py`。核心是中心差分的梯度检查：float64 下对每个参数的每个元素扰动 ±ε，和解析梯度比较相对误差：

```python
import numpy as np
import pytest

from mlp_backprop import backward, forward, init_params, sgd_step


def batch(B=5, D=4, C=3, seed=1):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(B, D)), rng.integers(0, C, size=B)


def numerical_grad(params, x, y, name, eps=1e-6):
    """中心差分：(L(θ + ε) − L(θ − ε)) / 2ε，逐个元素扰动"""
    grad = np.zeros_like(params[name])
    for idx in np.ndindex(params[name].shape):
        old = params[name][idx]
        params[name][idx] = old + eps
        up, _ = forward(params, x, y)
        params[name][idx] = old - eps
        down, _ = forward(params, x, y)
        params[name][idx] = old
        grad[idx] = (up - down) / (2 * eps)
    return grad


def test_gradients_have_the_same_shapes_as_the_parameters():
    params = init_params(4, 6, 3)
    x, y = batch()
    grads = backward(params, forward(params, x, y)[1])
    assert {k: v.shape for k, v in grads.items()} == {k: v.shape for k, v in params.items()}


@pytest.mark.parametrize("name", ["W1", "b1", "W2", "b2"])
def test_backward_matches_finite_differences(name):
    params = init_params(4, 6, 3, seed=2)
    params["b1"] += 0.1  # 让 b1 也不为 0，梯度检查覆盖到偏置
    x, y = batch()
    analytic = backward(params, forward(params, x, y)[1])[name]
    numeric = numerical_grad(params, x, y, name)
    rel = np.abs(analytic - numeric).max() / max(np.abs(analytic).max() + np.abs(numeric).max(), 1e-12)
    assert rel < 1e-6


def test_logit_gradients_sum_to_zero_over_classes():
    params = init_params(4, 6, 3)
    x, y = batch()
    grads = backward(params, forward(params, x, y)[1])
    # db2 = Σ_b dz2，而 dz2 的每一行 (p − Y)/B 加起来都是 0
    assert abs(grads["b2"].sum()) < 1e-12


def test_huge_logits_stay_finite():
    params = init_params(4, 6, 3)
    params["W2"] *= 1e4
    x, y = batch()
    loss, cache = forward(params, x, y)
    grads = backward(params, cache)
    assert np.isfinite(loss)
    assert all(np.isfinite(g).all() for g in grads.values())


def test_dead_relu_blocks_the_gradient():
    params = init_params(4, 6, 3)
    params["b1"][:] = -1e3  # 所有隐藏单元在 forward 时都是 0
    x, y = batch()
    grads = backward(params, forward(params, x, y)[1])
    assert not grads["W1"].any() and not grads["b1"].any() and not grads["W2"].any()


def test_training_fits_three_separable_blobs():
    rng = np.random.default_rng(0)
    centers = np.array([[3.0, 0.0], [-3.0, 0.0], [0.0, 3.0]])
    y = rng.integers(0, 3, size=96)
    x = centers[y] + rng.normal(scale=0.5, size=(96, 2))
    params = init_params(2, 16, 3, seed=3)
    first, _ = forward(params, x, y)
    for _ in range(200):
        loss, cache = forward(params, x, y)
        sgd_step(params, backward(params, cache), lr=0.5)
    last, cache = forward(params, x, y)
    assert last < 0.1 * first
    assert (cache["p"].argmax(axis=1) == y).mean() == 1.0
```

- [ ] **Step 2: 运行，确认失败**

Run: `npm run test:py -- solutions/coding`
Expected: 收集阶段报错 `ModuleNotFoundError: No module named 'mlp_backprop'`，`1 error`。

- [ ] **Step 3: 写解法**

`solutions/coding/mlp_backprop.py`：

```python
"""两层 MLP + softmax 交叉熵：手写 forward 和 backward（NumPy）。"""

import numpy as np


# @region:main
def init_params(d_in, d_hidden, n_classes, seed=0):
    rng = np.random.default_rng(seed)
    # 💡 ReLU 前面的层用 Kaiming 初始化：方差取 $2/d_\text{in}$，每层输出的方差大致不变
    return {
        "W1": rng.normal(0.0, np.sqrt(2.0 / d_in), (d_in, d_hidden)),
        "b1": np.zeros(d_hidden),
        "W2": rng.normal(0.0, np.sqrt(2.0 / d_hidden), (d_hidden, n_classes)),
        "b2": np.zeros(n_classes),
    }


def forward(params, x, y):
    # x: (B, D)；y: (B,) 类别下标
    # @step:1 forward：两层线性夹一个 ReLU，算出 logits
    z1 = x @ params["W1"] + params["b1"]  # (B, H) @hl:z1
    h = np.maximum(z1, 0.0)  # @hl:h
    z2 = h @ params["W2"] + params["b2"]  # (B, C) @hl:z2
    # @step:2 softmax + 交叉熵，取 batch 平均
    # ⚠️ 先减掉每行的最大值再取指数，否则 logits 一大，`exp` 就溢出成 inf
    shifted = z2 - z2.max(axis=1, keepdims=True)
    log_p = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    B = x.shape[0]
    loss = -log_p[np.arange(B), y].mean()  # @hl:loss
    cache = {"x": x, "y": y, "z1": z1, "h": h, "p": np.exp(log_p)}
    return loss, cache


def backward(params, cache):
    x, y, z1, h, p = cache["x"], cache["y"], cache["z1"], cache["h"], cache["p"]
    B = x.shape[0]
    # @step:3 loss 对 logits：softmax 和交叉熵合起来求导，等于 (p − Y) / B
    dz2 = p.copy()
    dz2[np.arange(B), y] -= 1.0
    dz2 /= B  # (B, C) @hl:dz2
    # @step:4 第二层：先算参数梯度，再把梯度传回 h
    dW2 = h.T @ dz2  # (H, C) @hl:dw2
    db2 = dz2.sum(axis=0)
    dh = dz2 @ params["W2"].T  # (B, H) @hl:dh
    # @step:5 穿过 ReLU，再算第一层的参数梯度
    # 💡 ReLU 在 0 处的导数取 0：forward 时被截成 0 的单元，梯度在这里也被截断
    dz1 = dh * (z1 > 0)  # @hl:dz1
    dW1 = x.T @ dz1  # (D, H) @hl:dw1
    db1 = dz1.sum(axis=0)
    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}


def sgd_step(params, grads, lr):
    for k in params:
        params[k] -= lr * grads[k]
# @endregion
```

- [ ] **Step 4: 运行，确认通过**

Run: `npm run test:py -- solutions/coding`
Expected: `9 passed`。

- [ ] **Step 5: 确认梯度检查抓得住常见错误**

1. 临时把 `    dz2 /= B  # (B, C) @hl:dz2` 改成 `    pass  # @hl:dz2`（忘了除以 batch 大小）。Run: `npm run test:py -- solutions/coding`，Expected: `5 failed, 4 passed`（四个参数的梯度检查，加上 `test_training_fits_three_separable_blobs`：梯度大了 B 倍，训练不再收敛）。改回原样。
2. 临时把 `    dz1 = dh * (z1 > 0)  # @hl:dz1` 改成 `    dz1 = dh  # @hl:dz1`（忘了 ReLU 的掩码）。Run 同上，Expected: `3 failed, 6 passed`（`W1`、`b1` 的梯度检查和 `test_dead_relu_blocks_the_gradient`）。改回原样。

再运行一次，Expected: `9 passed`。

- [ ] **Step 6: 写失败的 E2E**

`tests/e2e/mlp-backprop.spec.ts`：

```ts
import { expect, test } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'coding/mlp-backprop/';

test('the stepper runs 4 forward steps, then 5 backward steps', async ({ page }) => {
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-stepper');
  const count = fig.locator('.viz-stepper__count');
  const graph = fig.locator('.mlpg');
  const now = fig.locator('.mlpg__node--now');
  const next = fig.getByRole('button', { name: '下一步 →' });
  await expect(count).toHaveText('1 / 9');
  await expect(graph).toHaveAttribute('data-pass', 'forward');
  await expect(now).toHaveAttribute('data-hl', 'z1');
  await expect(fig.locator('.mlpg__node--todo')).toHaveCount(8);

  for (let i = 0; i < 4; i++) await next.click();
  await expect(count).toHaveText('5 / 9');
  await expect(graph).toHaveAttribute('data-pass', 'backward');
  await expect(now).toHaveAttribute('data-hl', 'dz2');
  await expect(fig.locator('.mlpg__eq')).toContainText('dz₂ = (softmax(z₂) − Y) / B');

  await next.click(); // dW₂ 要用 forward 存下来的 h
  await expect(now).toHaveAttribute('data-hl', 'dw2');
  await expect(fig.locator('.mlpg__node--used')).toHaveAttribute('data-hl', 'h');

  for (let i = 0; i < 3; i++) await next.click();
  await expect(count).toHaveText('9 / 9');
  await expect(fig.locator('.mlpg__node--todo')).toHaveCount(0);
  await expect(next).toHaveAttribute('aria-disabled', 'true');
});

test('arrow keys step through the graph', async ({ page }, info) => {
  test.skip(info.project.name === 'mobile', 'keyboard only');
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-stepper');
  const count = fig.locator('.viz-stepper__count');
  await fig.getByRole('button', { name: '下一步 →' }).focus();
  await page.keyboard.press('ArrowRight');
  await expect(count).toHaveText('2 / 9');
  await page.keyboard.press('ArrowLeft');
  await expect(count).toHaveText('1 / 9');
});

test('pointing at a line of the backward pass lights up its node in the graph', async ({ page }, info) => {
  await page.goto(URL);
  const code = page.locator('figure.ac');
  await expect(code.locator('.ac__file')).toHaveText('solutions/coding/mlp_backprop.py');
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(9);
  const line = code.locator('.ac__ln[data-hl="dz1"]');
  await line.scrollIntoViewIfNeeded();
  await point(line, info.project.name === 'mobile');
  await expect(page.locator('.mlpg [data-hl="dz1"]')).toHaveAttribute('data-hl-on', '');
  await expect(page.locator('[data-hl-on]')).toHaveCount(2);
});

test('the node being computed keeps a readable label in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-stepper');
  const label = fig.locator('.mlpg__node--now .viz-block__label');
  await expect(label).toHaveText('z₁');
  expect(await label.evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--on-accent'));
});

test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});
```

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/mlp-backprop.spec.ts`
Expected: FAIL，页面还不存在（404）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 7: 登记缩写**

在 `src/data/glossary.ts` 里，把数组结尾

```ts
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

替换为：

```ts
    {
      term: 'MLP',
      full: 'Multi-Layer Perceptron',
      zh: '多层感知机',
      desc: '线性层和逐元素激活函数交替堆叠的网络；Transformer 每层里的 FFN 就是一个两层 MLP。',
      topic: 'mlp-backprop',
    },
    {
      term: 'GELU',
      full: 'Gaussian Error Linear Unit',
      zh: '高斯误差线性单元',
      desc: '激活函数 x·Φ(x)，Φ 是标准正态分布的累积分布函数；处处可导，很多 Transformer 用它代替 ReLU。',
    },
    { term: 'RNN', full: 'Recurrent Neural Network', zh: '循环神经网络', desc: '按时间步循环使用同一组权重的网络；序列一长，反传时梯度要连乘很多次，容易消失或爆炸。' },
    {
      term: 'VJP',
      full: 'Vector-Jacobian Product',
      zh: '向量乘雅可比',
      desc: '计算 uᵀJ 而不显式构造雅可比矩阵 J；反向模式自动微分（反向传播）每一步做的就是 VJP。',
      topic: 'mlp-backprop',
    },
    {
      term: 'JVP',
      full: 'Jacobian-Vector Product',
      zh: '雅可比乘向量',
      desc: '计算 Jv 而不显式构造雅可比矩阵 J；前向模式自动微分每次传播的就是一个 JVP。',
      topic: 'mlp-backprop',
    },
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

- [ ] **Step 8: 写知识点**

`src/content/topics/coding/mlp-backprop.mdx`：

````mdx
---
title: MLP 反向传播
module: coding
order: 1
summary: 用 NumPy 手写两层 MLP 的 forward 和 backward：softmax 交叉熵的梯度、线性层乘转置、ReLU 的掩码，最后用中心差分检查梯度
keyPoints:
  - softmax 和交叉熵合在一起求导，对 logits 的梯度就是 $(p - Y)/B$，每一行加起来是 0
  - 线性层 $z = xW + b$ 的反传：$dW = x^\top dz$，$dx = dz\,W^\top$，$db$ 是 $dz$ 沿 batch 求和；梯度的形状总和对应的张量一样
  - ReLU 的反传是乘上 forward 时的掩码 $\mathbb{1}[z > 0]$，所以 forward 要把反传要用的中间值存进 cache
  - 手写的梯度一定要用中心差分检查：float64 下逐个元素扰动，比较相对误差
  - 一步训练的计算量约是 forward 的 3 倍，所以训练每个 token 约 $6N$ 次浮点运算
stats:
  - { value: "(p − Y)/B", label: "softmax 交叉熵对 logits 的梯度" }
  - { value: "≈ 3×", label: "一步训练的计算量（相对 forward）" }
  - { value: "6N", label: "训练每个 token 的浮点运算次数（N 为参数量）" }
questions:
  - id: mlp-softmax-ce-grad
    type: 计算
    q: 推导 softmax + 交叉熵对 logits 的梯度。为什么实现时要把两者合在一起算？
    a: |
      一个样本的 logits 是 $z \in \mathbb{R}^C$，标签是 $y$。$p_j = \frac{e^{z_j}}{\sum_k e^{z_k}}$，loss 是

      $$L = -\log p_y = -z_y + \log\sum_k e^{z_k}$$

      对 $z_j$ 求导：第一项给出 $-\mathbb{1}[j = y]$，第二项给出 $\frac{e^{z_j}}{\sum_k e^{z_k}} = p_j$。所以

      $$\frac{\partial L}{\partial z_j} = p_j - \mathbb{1}[j = y], \qquad \frac{\partial L}{\partial z} = p - Y$$

      $Y$ 是 one-hot 标签。对 batch 取平均时再除以 $B$。每个分量都在 $[-1, 1]$ 里，每一行加起来是 0。

      如果分开算：先求 softmax 的雅可比矩阵 $\frac{\partial p_i}{\partial z_j} = p_i(\delta_{ij} - p_j)$（$C \times C$），再乘交叉熵的梯度 $-\frac{1}{p_y}$。结果一样，但有两个问题：

      1. **数值**：$p_y$ 很小时会下溢成 0，$\log 0$ 和 $1/p_y$ 都会出问题。合起来用 log-sum-exp（先减去每行的最大值）就没有这个问题。
      2. **开销**：不用构造 $C \times C$ 的矩阵。词表有十几万时这一点很关键。

      所以 PyTorch 的 `F.cross_entropy` 接收的是 logits，不是概率。
  - id: mlp-linear-backward
    type: 概念
    q: 线性层 $Y = XW$ 的反传为什么是 $dX = dY\,W^\top$、$dW = X^\top dY$？偏置的梯度呢？
    a: |
      按下标写：$Y_{ij} = \sum_k X_{ik}W_{kj}$。

      - $\frac{\partial L}{\partial X_{ik}} = \sum_j \frac{\partial L}{\partial Y_{ij}}W_{kj} = (dY\,W^\top)_{ik}$
      - $\frac{\partial L}{\partial W_{kj}} = \sum_i X_{ik}\frac{\partial L}{\partial Y_{ij}} = (X^\top dY)_{kj}$

      **用形状记。** $X$ 是 $(B, D)$，$W$ 是 $(D, H)$，$dY$ 是 $(B, H)$。$dW$ 必须是 $(D, H)$，能拼出这个形状的只有 $X^\top dY$；$dX$ 必须是 $(B, D)$，只能是 $dY\,W^\top$。

      **偏置。** forward 时 $b$ 被广播到 batch 的每一行，反传时就沿 batch 求和：$db = \sum_i dY_i$。规律是：forward 里的广播，backward 里就是求和；forward 里的求和，backward 里就是广播。

      **计算量。** forward 是一次 $(B, D) \times (D, H)$ 的矩阵乘法，约 $2BDH$ 次浮点运算；backward 要算 $dX$ 和 $dW$ 两次同样大小的乘法，约 $4BDH$。所以 backward 大约是 forward 的 2 倍，这就是「训练 ≈ 3 倍 forward」的来源。
  - id: mlp-flops-6n
    type: 计算
    q: 训练一个参数量为 $N$ 的稠密 Transformer，每个 token 大约要多少次浮点运算？7B 模型训练 1T token 呢？
    a: |
      **forward 约 $2N$。** 每个参数对每个 token 做一次乘加，算 2 次浮点运算。（attention 里 $QK^\top$ 和乘 $V$ 还有一项和上下文长度成正比的开销，上下文不太长时可以忽略。）

      **backward 约 $4N$。** 每个线性层都要对输入和权重各求一次梯度（见上一题），是 forward 的 2 倍。

      **合计约 $6N$ 每 token。** 7B 模型训练 1T token：$6 \times 7\times10^9 \times 10^{12} = 4.2\times10^{22}$ 次浮点运算。假设集群的有效算力是每秒 $10^{18}$ 次，约需 $4.2\times10^4$ 秒，也就是 11.7 小时。

      追问：

      - 开 activation checkpointing 时，backward 前要把 forward 重算一遍，变成约 $8N$。
      - 推理（只做 forward）每个生成的 token 约 $2N$。
      - 实际训练时间还要除以硬件利用率：通信、数据加载、流水线的空泡都会吃掉一部分算力。
  - id: mlp-grad-check
    type: 手撕
    q: 你手写了一个层的 backward，怎么确认梯度是对的？
    a: |
      用中心差分和解析梯度逐个元素比较：

      ```python
      def numerical_grad(f, theta, eps=1e-6):
          grad = np.zeros_like(theta)
          for idx in np.ndindex(theta.shape):
              old = theta[idx]
              theta[idx] = old + eps
              up = f()
              theta[idx] = old - eps
              down = f()
              theta[idx] = old
              grad[idx] = (up - down) / (2 * eps)
          return grad
      ```

      要点：

      1. **用中心差分**：误差是 $O(\varepsilon^2)$，单边差分是 $O(\varepsilon)$。
      2. **用 float64**：$\varepsilon$ 取 $10^{-6}$ 左右。截断误差约 $\varepsilon^2$，舍入误差约 $10^{-16}/\varepsilon$，两者都很小；float32 下舍入误差会大到看不出 bug。
      3. **看相对误差**：$\frac{\max|g_a - g_n|}{\max|g_a| + \max|g_n|}$。梯度本身很小时，绝对误差没有意义。
      4. **固定随机性**：dropout、数据增强都要固定种子或关掉，否则两次 forward 不是同一个函数。
      5. **注意不可导点**：ReLU 在 0 处不可导，扰动刚好跨过 0 的元素会对不上。偶尔一两个元素不对时先检查是不是这个原因。
      6. **大模型只抽查**：每个元素要两次 forward，只能随机抽一部分元素查。

      本页「手撕」一节的测试就是这样检查 $W_1, b_1, W_2, b_2$ 的梯度的。用 PyTorch 写的自定义算子可以用 `torch.autograd.gradcheck`，它的默认容差也是按 float64 设计的。
  - id: mlp-vanishing-grad
    type: 概念
    q: 深层网络为什么会梯度消失或爆炸？初始化、归一化和残差连接各怎么缓解？
    a: |
      反传时梯度逐层乘雅可比矩阵：$dh_{l-1} = \big(dh_l \odot \sigma'(z_l)\big)\,W_l^\top$。每层如果都让梯度的尺度缩小一点，深度一大就指数级地消失；放大一点就指数级地爆炸。sigmoid 的导数最大只有 $1/4$，堆多层就很容易消失。

      - **初始化**：让每一层前后的方差保持不变。tanh 这类以 0 为中心的激活函数用 Xavier 初始化（方差 $\frac{2}{d_\text{in} + d_\text{out}}$）；ReLU 会把一半的输入截成 0、二阶矩减半，所以 Kaiming 初始化把方差取成 $\frac{2}{d_\text{in}}$。
      - **归一化**：LayerNorm、BatchNorm 把每层的激活值拉回固定的尺度，不再依赖初始化一直保持住。
      - **残差连接**：$x_{l+1} = x_l + F(x_l)$ 的雅可比是 $I + \frac{\partial F}{\partial x_l}$，梯度总有一条恒等的通路直接传回浅层。现在的 LLM 大多把归一化放在残差分支里面（pre-norm），这条恒等通路不经过归一化，深层也好训练。
      - **梯度裁剪**：对付爆炸的直接办法，梯度范数超过阈值时按比例缩小。Pascanu 等人在分析 RNN 的训练难点时提出了按范数裁剪，现在训练 LLM 也很常用。
  - id: mlp-autodiff-modes
    type: 对比
    q: 反向模式和前向模式的自动微分有什么区别？深度学习为什么用反向模式？
    a: |
      设函数 $f: \mathbb{R}^n \to \mathbb{R}^m$，雅可比矩阵 $J$ 是 $m \times n$。

      - **前向模式**：和 forward 一起传播「切向量」，一次得到 $Jv$（JVP，雅可比乘向量）。要完整的 $J$ 需要 $n$ 次，每次对应一个输入方向。
      - **反向模式**：先 forward，再从输出往回传「伴随向量」，一次得到 $u^\top J$（VJP，向量乘雅可比）。要完整的 $J$ 需要 $m$ 次，每次对应一个输出。

      训练时 $f$ 是 loss，$m = 1$，$n$ 是参数量（几十亿）。反向模式一次就得到全部梯度，开销是 forward 的常数倍（约 2 到 3 倍）；前向模式要几十亿次。这就是反向传播。

      代价是显存：反传要用 forward 的中间结果，必须存下来，和层数、batch、序列长度成正比。activation checkpointing 只存一部分，反传时重算，用计算换显存。

      前向模式也有用处：输入少、输出多的时候更省；和反向模式组合，可以不构造 Hessian 就算出 Hessian 乘向量。
related: [zero-fsdp]
papers:
  - { title: "On the difficulty of training Recurrent Neural Networks", arxiv: "1211.5063", year: 2012 }
  - { title: "Automatic differentiation in machine learning: a survey", arxiv: "1502.05767", year: 2015 }
  - { title: "Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification", arxiv: "1502.01852", year: 2015 }
  - { title: "Deep Residual Learning for Image Recognition", arxiv: "1512.03385", year: 2015 }
  - { title: "Training Deep Nets with Sublinear Memory Cost", arxiv: "1604.06174", year: 2016 }
  - { title: "Scaling Laws for Neural Language Models", arxiv: "2001.08361", year: 2020 }
reviewed: false
updated: 2026-12-15
---
import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import MlpBackpropStepper from '@/components/viz/MlpGraph';

## 直觉

反向传播就是链式法则，只是换了一个计算顺序：从 loss 出发往回走，每一步都复用后一步已经算好的梯度。

把网络看成一张计算图。forward 从左往右算出每个节点的值，同时把反传要用的中间值存下来；backward 从右往左，每个节点拿到「loss 对我的梯度」，乘上自己这一步的局部导数，再交给前一个节点。每种运算只需要知道自己的局部规则：

- 线性层：对输入的梯度乘 $W^\top$，对权重的梯度是输入的转置乘回传的梯度；
- 逐元素的激活函数：乘上它在 forward 输入处的导数（ReLU 就是一个 0/1 掩码）；
- forward 里的广播（加偏置）：backward 里沿广播的维度求和。

<mark>手写 backward 时，先写出每个梯度的形状，再拼矩阵乘法，大部分错误都能在形状这一步发现。</mark>

## 图示

下面是一个两层 MLP：$x \to z_1 = xW_1 + b_1 \to h = \text{ReLU}(z_1) \to z_2 = hW_2 + b_2 \to L$。上行是 forward 的值，中间一行是传回去的梯度，下行是参数的梯度。主色是这一步正在算的节点和它的入边，灰色是已经算好的，虚线框还没算；backward 时要从 cache 里读的 forward 值，会描一圈主色边。按「下一步」走一遍：

<MlpBackpropStepper client:visible />

- forward 4 步，backward 5 步。backward 每一步都只用到后一步传来的梯度和 forward 存下的值，不需要重新算 forward。
- 中间一行从右往左：$dz_2 \to dh \to dz_1$，每一步都乘一个局部导数；下行的 $dW_2$、$dW_1$ 是旁支，算完就交给优化器，不再往回传。
- 电脑上把鼠标移到某个节点上（手机上点一下），「手撕」一节里算这个节点的那一行代码会一起高亮。

## 推导

记 batch 大小为 $B$，输入维度 $D$，隐藏层 $H$，类别数 $C$。

**forward**（括号里是形状）：

$$
z_1 = xW_1 + b_1\ (B, H), \quad h = \max(z_1, 0)\ (B, H), \quad z_2 = hW_2 + b_2\ (B, C), \quad L = -\frac{1}{B}\sum_{i=1}^{B}\log \text{softmax}(z_2)_{i, y_i}
$$

**backward**，从 loss 开始：

$$
\begin{aligned}
dz_2 &= \frac{1}{B}\big(\text{softmax}(z_2) - Y\big) && (B, C) \\
dW_2 &= h^\top dz_2 \quad (H, C), \qquad db_2 = \textstyle\sum_i dz_{2,i} && (C) \\
dh &= dz_2\,W_2^\top && (B, H) \\
dz_1 &= dh \odot \mathbb{1}[z_1 > 0] && (B, H) \\
dW_1 &= x^\top dz_1 \quad (D, H), \qquad db_1 = \textstyle\sum_i dz_{1,i} && (H)
\end{aligned}
$$

每个参数梯度的形状都和参数本身一样，这是最先该检查的。

**为什么 $dz_2$ 这么简单。** 对一个样本，$L = -z_y + \log\sum_k e^{z_k}$，求导得到 $p - Y$（推导见面试追问）。softmax 的雅可比和交叉熵的梯度相乘后，大部分项都消掉了。

**forward 要存什么。** backward 用到了 $x$（算 $dW_1$）、$z_1$ 或它的掩码（穿过 ReLU）、$h$（算 $dW_2$）和 softmax 的输出 $p$（算 $dz_2$）。这些就是 cache，也就是训练时激活值占显存的来源。

<Callout type="warn">
ReLU 在 $z = 0$ 处不可导，实现里约定导数取 0（`z1 > 0`）。用 `h > 0` 判断结果一样，但如果换成 GELU 这类处处可导的激活函数，就必须存 $z_1$，用它在 $z_1$ 处的导数。
</Callout>

## 手撕

下面是完整的 NumPy 实现：初始化、forward、backward 和一步 SGD。测试用中心差分在 float64 下逐个元素检查四个参数的梯度，还检查了：logits 很大时不溢出；所有隐藏单元都「死掉」时梯度为 0；在三团可分的数据上训练 200 步，loss 降到初始值的十分之一以下、全部分类正确。带琥珀色竖线的行和上面分步图里的节点联动。

<AnnotatedCode src="coding/mlp_backprop.py" region="main" />
````

- [ ] **Step 9: 构建并检查页面**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected: typecheck 退出码 0；Vitest `Tests  233 passed (233)`；pytest `52 passed`；构建成功，`14 page(s) built`（coding 模块页本来就有，只新增 `/coding/mlp-backprop/`）。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/mlp-backprop.spec.ts tests/e2e/module.spec.ts`
Expected: 全部通过；mlp-backprop 是 `9 passed, 1 skipped`（5 个测试 × 2 个项目；方向键只在 desktop 跑）。`module.spec.ts` 里「coding 模块汇总其他模块的手撕」那条照样通过：coding 页先列 mlp-backprop，再在「其他模块中的手撕」下列另外 4 个。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected: 全部通过，0 failed。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 人工看一遍**

`npm run preview`，打开 `http://localhost:4399/coding/mlp-backprop/`，1280 宽和 390 宽、亮色和暗色各看一次：
- 计算图的节点名、边上的运算（`W₁`、`ReLU`、`·W₂ᵀ` 等）在手机上能看清，不互相压住；公式一行放得下。
- 走完 9 步：前 4 步上面一行从左往右亮，后 5 步中间一行从右往左、下面一行是参数梯度；算 `dW₂` 时 `h` 描了主色边。
- 鼠标移到代码里 `dz1 = …` 那一行，图里的 `dz₁` 一起高亮。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 11: 提交**

```bash
git add solutions/coding/mlp_backprop.py solutions/coding/test_mlp_backprop.py tests/e2e/mlp-backprop.spec.ts src/data/glossary.ts src/content/topics/coding/mlp-backprop.mdx
git commit -m "feat: mlp-backprop topic with NumPy backprop, a gradient check and E2E"
```

---

### Task 9: 五个样例互相链接、总数检查、README

**推荐模型：** mid（改动小，但要跑完整检查、在两种尺寸和两套主题下把 5 个页面过一遍，并判断问题出在哪个任务）

**Files:**
- Modify: `src/content/topics/transformer/attention-variants.mdx`（`related`、`updated`）
- Modify: `src/content/topics/distributed/zero-fsdp.mdx`（`related`）
- Create: `tests/e2e/samples.spec.ts`
- Modify: `README.md`

**Interfaces:**
- Consumes：Task 2、4、6、8 的 4 个页面和 attention-variants。
- Produces：最终状态（`samples.spec.ts` 检查）：
  - 首页正好 5 个模块可以点击：`transformer`「1 个知识点 · 5 题」、`position-encoding`「1 个知识点 · 7 题」、`distributed`「1 个知识点 · 6 题」、`alignment-rl`「1 个知识点 · 7 题」、`coding`「5 个知识点 · 10 题」（自己的 6 道题 + 其他 4 个知识点各 1 道手撕）。
  - 题库 31 道题，5 个题型：概念 11、对比 5、计算 7、开放 3、手撕 5。
  - `related`：attention-variants ↔ rope；zero-fsdp → ppo-dpo-grpo、mlp-backprop；ppo-dpo-grpo → zero-fsdp；mlp-backprop → zero-fsdp。

- [ ] **Step 1: 写失败的 E2E**

`tests/e2e/samples.spec.ts`：

```ts
import { expect, test } from '@playwright/test';

// Plan 3 结束时的 5 个样例知识点；改了题目数量要同步改这里
const SAMPLES = [
  { module: 'transformer', topic: 'attention-variants', tile: '1 个知识点 · 5 题', papers: 4 },
  { module: 'position-encoding', topic: 'rope', tile: '1 个知识点 · 7 题', papers: 8 },
  { module: 'distributed', topic: 'zero-fsdp', tile: '1 个知识点 · 6 题', papers: 9 },
  { module: 'alignment-rl', topic: 'ppo-dpo-grpo', tile: '1 个知识点 · 7 题', papers: 12 },
  // coding 模块：自己的 mlp-backprop（6 题）+ 其他 4 个知识点里的手撕题（各 1 道）
  { module: 'coding', topic: 'mlp-backprop', tile: '5 个知识点 · 10 题', papers: 6 },
];

test('exactly the five sample modules are clickable', async ({ page }) => {
  await page.goto('./');
  await expect(page.locator('a[data-module]')).toHaveCount(SAMPLES.length);
  for (const s of SAMPLES) await expect(page.locator(`a[data-module="${s.module}"]`)).toContainText(s.tile);
});

test('the quiz bank holds all 31 questions in five type groups', async ({ page }) => {
  await page.goto('quiz/');
  await expect(page.locator('[data-bank-count]')).toHaveText('31');
  await expect(page.locator('[data-bank-group]')).toHaveCount(5);
  const perType: [string, number][] = [
    ['概念', 11],
    ['对比', 5],
    ['计算', 7],
    ['开放', 3],
    ['手撕', 5],
  ];
  for (const [type, n] of perType) await expect(page.locator(`#bank-root .qi[data-type="${type}"]`)).toHaveCount(n);
});

test('every sample topic has the six numbered sections, a tested solution and arXiv papers', async ({ page }) => {
  for (const s of SAMPLES) {
    await page.goto(`${s.module}/${s.topic}/`);
    await expect(page.locator('h2[data-n]')).toHaveText(['直觉', '图示', '推导', '手撕', '面试追问', '论文']);
    await expect(page.locator('figure.ac')).toHaveCount(1);
    await expect(page.locator('.badge--warn')).toHaveText('未审核');
    await expect(page.locator('#references a[href^="https://arxiv.org/abs/"]')).toHaveCount(s.papers);
  }
});

test('the coding module lists its own topic first, then 手撕 from the other modules', async ({ page }) => {
  await page.goto('coding/');
  await expect(page.locator('.cards').first().locator('article[data-topic]')).toHaveCount(1);
  await expect(page.locator('.cards').first().locator('article[data-topic="mlp-backprop"]')).toBeVisible();
  const others = page.locator('section', { has: page.getByRole('heading', { name: '其他模块中的手撕' }) });
  await expect(others.locator('article[data-topic]')).toHaveCount(4);
});

test('related topics link the samples together', async ({ page }) => {
  const links: [string, string[]][] = [
    ['transformer/attention-variants/', ['position-encoding/rope/']],
    ['position-encoding/rope/', ['transformer/attention-variants/']],
    ['distributed/zero-fsdp/', ['alignment-rl/ppo-dpo-grpo/', 'coding/mlp-backprop/']],
    ['alignment-rl/ppo-dpo-grpo/', ['distributed/zero-fsdp/']],
    ['coding/mlp-backprop/', ['distributed/zero-fsdp/']],
  ];
  for (const [from, to] of links) {
    await page.goto(from);
    await expect(page.locator('#related a')).toHaveCount(to.length);
    for (const t of to) await expect(page.locator(`#related a[href$="/${t}"]`)).toHaveCount(1);
  }
});
```

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/samples.spec.ts`
Expected: `related topics link the samples together` 在两个项目上都失败（attention-variants 和 zero-fsdp 还没有相关链接），其余 8 个通过：`2 failed, 8 passed`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

如果别的测试也失败，说明前面某个任务的题目数、论文数或页面结构和计划不一致：对照 Task 2、4、6、8 的「Produces」找出是哪一个，修那个任务的内容，不要改这里的数字。

- [ ] **Step 2: 补上相关链接**

`src/content/topics/transformer/attention-variants.mdx` 头部：

```yaml
related: []
```

改为

```yaml
related: [rope]
```

同一个文件里

```yaml
updated: 2026-12-14
```

改为

```yaml
updated: 2026-12-15
```

`src/content/topics/distributed/zero-fsdp.mdx` 头部：

```yaml
related: []
```

改为

```yaml
related: [ppo-dpo-grpo, mlp-backprop]
```

- [ ] **Step 3: 更新 README**

`README.md` 里四处修改。

(1)「写一个知识点」第 6 条，把

```markdown
6. 并排对比图：在 `## 图示` 下用 `Compare` + `ComparePanel`，写法见下面「组件」一节，例子是 `src/content/topics/transformer/attention-variants.mdx`。
```

替换为

```markdown
6. 并排对比图：在 `## 图示` 下用 `Compare` + `ComparePanel`，写法见下面「组件」一节，例子是 `src/content/topics/transformer/attention-variants.mdx`、`distributed/zero-fsdp.mdx`（4 个面板，手机上 2×2）和 `alignment-rl/ppo-dpo-grpo.mdx`（3 个面板，`mobile="stack"`）。
```

（这一行后面原有的「有「图示」一节时，对比题下方会自动出现「↑ 回看图示对比」。」保持不变。）

(2)「组件」一节，在 `- **联动高亮**：任何元素写上` 这一条的前面插入：

```markdown
- **样例知识点的图**：每张图一个组件，几何和数据放在 `src/lib/` 里、有单元测试。
  - `RopeExplorer`（rope）：Explorable，拖动 query 位置 m 和 key 位置 n；画图的是 `RopeClocks`（`m`、`n`），4 对维度各一个钟面，数据在 `src/lib/rope.ts`。
  - `ZeroShards`（zero-fsdp 的 Compare 面板）：`<ZeroShards name stage gpus />`，`stage` 是 0（DDP）到 3；`FsdpStepper`：FSDP 一层的 7 步通信过程。数据在 `src/lib/zero.ts`。
  - `TrainLoop`（ppo-dpo-grpo 的 Compare 面板）：`<TrainLoop method="ppo|grpo|dpo" />`，四个模型各要训练、冻结还是不需要，数据在 `src/lib/alignment.ts`。
  - `MlpBackpropStepper`（`src/components/viz/MlpGraph.tsx` 的默认导出，mlp-backprop）：两层 MLP 的计算图，forward 4 步、backward 5 步，数据在 `src/lib/mlp-graph.ts`。
  - 主色方块（`tone="accent"` 的 `Block`）上的文字由 `viz.css` 的通用规则改成 `var(--on-accent)`，不用每个组件单独写。
```

(3) 同一条「联动高亮」的最后一句，把

```markdown
attention-variants 用到的 key：`q`（query head）、`kv`（缓存的 K/V）、`expand`（query head 读哪组 K/V 的连线）。
```

替换为

```markdown
各页用到的 key：attention-variants 的 `q`（query head）、`kv`（缓存的 K/V）、`expand`（query head 读哪组 K/V 的连线）；rope 的 `freq`（每对维度的频率）、`rot`（旋转后的向量）；zero-fsdp 的 `param`、`grad`、`optim`（三种模型状态）和 `ag`、`rs`（all-gather、reduce-scatter）；ppo-dpo-grpo 的 `policy`、`reference`、`reward`、`value`（四个模型）；mlp-backprop 的计算图节点 `z1`、`h`、`z2`、`loss`、`dz2`、`dw2`、`dh`、`dz1`、`dw1`。高亮是全页的：同一页里不要用同一个 key 表示不同的东西。
```

(4)「手撕代码」一节第一段的最后一句，把

```markdown
详解页用 `AnnotatedCode` 组件显示代码，见「组件」一节。
```

替换为

```markdown
详解页用 `AnnotatedCode` 组件显示代码，见「组件」一节。现有的 5 份：`transformer/attention_variants.py`（GQA，PyTorch）、`position-encoding/rope.py`（PyTorch）、`distributed/zero_fsdp.py`（用 NumPy 模拟多卡的 ring reduce-scatter / all-gather）、`alignment-rl/ppo_dpo_grpo.py`（DPO loss 和 GRPO，PyTorch）、`coding/mlp_backprop.py`（NumPy，测试里有中心差分的梯度检查）。
```

每一处的原文在 README 里都只出现一次；找不到原文时，说明 README 在 Plan 2b 之后又改过，按同样的意思改写到对应位置。

- [ ] **Step 4: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected: typecheck 退出码 0；Vitest `Tests  233 passed (233)`；pytest `52 passed`；构建成功，`14 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected: 全部通过，0 failed（其中 `samples.spec.ts` 是 `10 passed`）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 5: 五个页面人工过一遍**

`npm run preview`，打开首页 `http://localhost:4399/`：
- 首页只有 5 个模块能点，其余显示「待补充」。
- 依次打开 5 个知识点，1280 宽和 390 宽、亮色和暗色各看一次：
  - 章节编号 01–06 齐全，右上角是「未审核」；
  - 每个缩写第一次出现时有虚下划线，点开有全称；rope、zero-fsdp 等页面的缩写弹框里，「→ 详解」指向对应的知识点（当前页的不显示）；
  - 「自测」模式下要点、答案折叠，手撕代码按步骤揭示；
  - 页面底部「相关知识点」的链接能点通。
- 题库页：搜索 `GRPO` 能找到 ppo-dpo-grpo 的题；随机模式勾「手撕」，一轮正好 5 道。
- 搜索页（`/search/`）：搜 `RoPE` 能找到 rope，搜 `reduce-scatter` 能找到 zero-fsdp。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

发现问题时，回到对应的任务修，修完在这个任务里重新跑 Step 4。

- [ ] **Step 6: 提交**

```bash
git add src/content/topics/transformer/attention-variants.mdx src/content/topics/distributed/zero-fsdp.mdx tests/e2e/samples.spec.ts README.md
git commit -m "chore: link the five sample topics, check their totals in E2E, document the new figures"
```

---

## Self-review

**1. 需求覆盖**

| 需求 | 在哪里 |
|---|---|
| rope：`<Explorable>` 拖动位置看向量旋转 | Task 1（`RopeExplorer`）、Task 2（页面「图示」） |
| zero-fsdp：`<Compare>` 显存切分 + `<Stepper>` 通信过程 | Task 3（`ZeroShards`、`FsdpStepper`）、Task 4 |
| ppo-dpo-grpo：并排的训练循环，标出各自要几个模型 | Task 5（`TrainLoop`）、Task 6 |
| mlp-backprop：计算图正反向动画 + `<AnnotatedCode>`（NumPy） | Task 7（`MlpBackpropStepper`）、Task 8 |
| attention-variants 已完整，不重做 | Design decision 12；Task 9 只改 `related` |
| 六节固定编号（01 直觉 … 06 论文） | 每个 MDX 有 `## 直觉`、`## 图示`、`## 推导`、`## 手撕`；`samples.spec.ts` 检查 6 个 `h2[data-n]` |
| 手撕：rope 的 `apply_rope`（PyTorch + pytest）、mlp-backprop（NumPy，含有限差分梯度检查） | Task 2、Task 8（`test_backward_matches_finite_differences`） |
| zero-fsdp、ppo-dpo-grpo 是否做手撕 | 都做，理由见 Design decision 1 |
| 每个知识点 ≥ 5 道题，题型混合，id 全站唯一 | rope 7、zero-fsdp 6、ppo-dpo-grpo 7、mlp-backprop 6；五种题型都有；构建时检查 id 唯一 |
| 前沿追问：partial RoPE、NTK / YaRN、Dr. GRPO、DAPO、FSDP2 | `rope-partial`、`rope-extension-compare`、`align-grpo-variants`、`zero-fsdp2-vs-fsdp1`；正文「推导」里也有 |
| 论文都有 arXiv 编号、核对过；只用公开资料 | Design decision 7；「核对过的数字」 |
| `reviewed: false`、`updated: 2026-12-15`、`related` 只指向样例 | 各 MDX 头部；Task 9 |
| 新缩写全部登记 | Task 2、4、6、8 的「登记缩写」；构建时检查 |
| 每张图一个组件，用 Plan 2a 图元，`renderToStaticMarkup` 单元测试 | Task 1、3、5、7 |
| E2E：1280×800 和 390×844，无横向溢出，交互可用 | 每个知识点的 spec 都跑两个项目；`expectFiguresFit`；`smoke.spec.ts` |
| 交互图用 `client:visible` 的外壳组件 | `RopeExplorer`、`FsdpStepper`、`MlpBackpropStepper` |
| `data-hl` 联动图、代码、表格 | 「联动 key」表；rope / zero-fsdp / ppo-dpo-grpo / mlp-backprop 的 E2E 各有一条联动测试 |
| 颜色只用 token，暗色主题可用，主色上的文字用 `--on-accent`，新组合进 `PAIRS` | Design decision 9；Task 3 的通用规则；Task 4、6、8 的暗色 E2E |
| 解法放在 `solutions/<模块>/<文件名>.py` + `test_<文件名>.py`，遵守 Plan 2b 的约定 | Design decision 3 |
| 每个任务：typecheck、vitest、pytest、build、E2E（4399 端口） | 每个任务的检查步骤；Global Constraints |
| 只有 5 个样例模块可以点击 | Design decision 10；`samples.spec.ts` |
| README | Task 9 Step 3 |

**2. 占位符检查：** 没有 TBD / TODO / 「同 Task N」；每个代码步骤都给了完整文件，改动都给了原文和替换后的文字。

**3. 名字和类型一致性：**
- 联动 key：`rope.py` 的 `freq`、`rot` ↔ `RopeClocks` 的 `ropec__freq`、指针 `Arrow hl="rot"`；`zero_fsdp.py` 的 `rs`、`ag` ↔ `FsdpStepFigure` 色条的 `hl`；`ppo_dpo_grpo.py` 的 `reward`、`value`、`reference` ↔ `TrainLoop` 方块的 `hl={role}` 和 Compare 列的 `hl`；`mlp_backprop.py` 的 9 个 key ↔ `MLP_ORDER`。
- E2E 用到的类名和文字都来自同一份组件代码：`.ropec__hand--q[data-angle]`、`[data-ropec="delta"|"dot"]`、`.zs__own`、`.zs__val`、`.fsdp__band`、`.fsdp__held`、`.tl__box--{use}`、`.tl__count`、`.mlpg__node--{phase}`、`.mlpg[data-pass]`、`.mlpg__eq`；滑块的 label `query 位置 m`、`key 位置 n`；Stepper 按钮 `← 上一步`、`下一步 →`。
- 解法函数名和测试的 import 一致：`apply_rope`、`rope_cache`、`rotate_half_rope`；`ring_reduce_scatter`、`ring_all_gather`、`zero_step`；`sequence_logprob`、`dpo_loss`、`grpo_advantages`、`grpo_loss`；`init_params`、`forward`、`backward`、`sgd_step`。
- 测试数量逐任务累加，和 File Structure 里的表一致（Vitest 189 → 233，pytest 11 → 52，页面 7 → 14）。
