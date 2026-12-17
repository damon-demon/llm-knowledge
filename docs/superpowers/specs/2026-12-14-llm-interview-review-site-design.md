# LLM Research Scientist 面试复习网站 — 设计文档

- 日期：2026-12-14
- 状态：待用户审阅
- 视觉参考稿：`.superpowers/brainstorm/86822-1797284431/content/`（`home-layout.html`、`module-and-detail.html`、`visual-style-v2.html`、`interaction-demo-v2.html`）

---

## 1. 目标与定位

为 LLM Research Scientist 面试做**快速知识复习**的静态网站。

- **全面**：覆盖通才型 RS 面试的全部领域（23 个模块，约 220 个知识点，约 900–1200 道面试题）。
- **可深入**：先看速览，点进去看详解（推导、图示、手撕代码、面试追问、论文出处）。
- **图形优先**：每个知识点至少 1 张图；重点知识点配交互图或分步动画；对比类内容并排展示。
- **双端可用**：电脑和手机都能用。卡片层手机优先，交互图以电脑体验为主、手机可用。

## 2. 分阶段

| 阶段 | 内容 |
|---|---|
| 第一阶段 | 网站骨架（全部页面与功能）+ 5 个样板主题，打磨组件、内容模板和写作深度 |
| 第二阶段 | 按模块分批填充内容，每批由用户审阅。批次顺序在第一阶段结束时确定 |

### 2.1 第二阶段每批的流程

1. **前沿扫描**：用论文检索工具查该模块近 6 个月的重要论文与综述，列出新增或需要更新的知识点，交用户确认后并入清单。用来弥补知识截止（2026 年年中）之后的空白。
2. **写作**：按 5.2 的内容模型写知识点，手撕代码配测试。
3. **核对**：核对 arXiv 编号、关键数字和出处。
4. **用户审阅**：用户审阅通过后，把 `reviewed` 改为 `true`，并更新 `updated` 日期。

## 3. 内容范围：23 个模块

模块 ID 用于目录名和 URL。知识点清单以 2026 年年中为基准；之后的新进展由第二阶段每批开工前的"前沿扫描"补充（见 2.1）。

| 分组 | # | 模块 ID | 名称 | 核心知识点 |
|---|---|---|---|---|
| 基础层 | 1 | `ml-basics` | ML 基础 | 反向传播、梯度消失/爆炸、激活函数（GELU/SwiGLU）、初始化（Xavier/Kaiming/μP）、交叉熵/KL/perplexity、bias-variance、MLE/MAP、L1/L2 正则、dropout、BatchNorm、CNN/RNN/LSTM 基础、SVD 与低秩、数值精度（FP32/BF16/FP16/FP8/MXFP4/NVFP4） |
| | 2 | `optimization` | 优化器与训练动态 | SGD→Momentum→Adam→AdamW、Lion、Muon、MuonClip、Shampoo、schedule-free；warmup/cosine/WSD；weight decay；临界 batch size、gradient noise scale |
| | 3 | `transformer` | Transformer 架构 | attention 推导（√d）、causal mask、MHA/MQA/GQA/MLA、gated attention、QK-norm、Pre-LN/Post-LN/Sandwich/Peri-LN、LayerNorm vs RMSNorm、DyT、GLU FFN、残差流、weight tying、参数量与 FLOPs（6ND） |
| | 4 | `position-encoding` | 位置编码 | sinusoidal、learned、RoPE、partial RoPE、ALiBi、NoPE、交错 NoPE（iRoPE）；PI/NTK/YaRN 外推 |
| | 5 | `tokenization` | Tokenization | BPE、WordPiece、Unigram、byte-level、SuperBPE、词表大小权衡、数字/多语言问题、BLT |
| 模型与训练 | 6 | `architectures` | 新架构 / 替代架构 | MoE（路由、负载均衡、aux-loss-free、shared expert、fine-grained）、线性 attention、Mamba 1/2、RWKV、Gated DeltaNet、Kimi Linear、混合架构（Jamba；线性层与 attention 层配比）、NSA/DSA、diffusion LM、循环 Transformer（Universal Transformer、MoR、Ouro） |
| | 7 | `pretraining` | 预训练 | Kaplan vs Chinchilla scaling law、数据受限 scaling（多 epoch 重复）、数据流水线（MinHash 去重、质量过滤、配比 law）、合成数据、预训练蒸馏、mid-training（两个知识点：mid-training 与退火；面向推理和 RL 的 mid-training，2026-12-17 用户决定）、稳定性（loss spike、z-loss）、multi-token prediction |
| | 8 | `distributed` | 分布式训练 / Infra | DP/DDP、ZeRO-1/2/3、FSDP、TP（Megatron）、PP（1F1B、DualPipe）、SP/CP（Ring Attention）、EP 与 DeepEP、通信原语、通信计算重叠、activation checkpointing、FP8/FP4 训练、显存估算、MFU、容错 |
| | 9 | `hardware` | GPU 与硬件 | SM/HBM/SRAM、Tensor Core、roofline、算术强度、CUDA 编程模型（warp/block）、kernel fusion、Triton、NVLink/InfiniBand、TPU（systolic array） |
| 后训练 | 10 | `rl-basics` | RL 基础 | MDP、Bellman 方程、policy gradient 定理、REINFORCE 与 baseline、actor-critic、TD 与 Q-learning、重要性采样、on-policy vs off-policy。作为 11–14 模块的前置 |
| | 11 | `sft-peft` | SFT 与 PEFT | 指令微调、chat template、LIMA、数据合成（rejection sampling、Evol-Instruct）、LoRA/QLoRA/DoRA、model merging（TIES/DARE/soups）、灾难性遗忘、蒸馏（logit、on-policy） |
| | 12 | `alignment-rl` | 对齐与 RL | RLHF、RLVR（可验证奖励）、Bradley-Terry RM、生成式 RM、rubric 奖励、PPO（GAE、clip、KL）、KL 估计器（k1/k2/k3）、DPO 及变体（IPO/KTO/SimPO）、GRPO/RLOO/DAPO/Dr.GRPO/GSPO/CISPO、entropy collapse、clip-higher、token 级与序列级 loss 聚合、训推不一致修正、RL scaling（ProRL、ScaleRL）、RLAIF/Constitutional AI、reward hacking、PRM vs ORM |
| | 13 | `reasoning` | Reasoning | CoT、self-consistency、test-time compute scaling、R1 式 RL、思考/不思考混合模式、thinking budget、并行思考、Best-of-N/PRM 搜索/MCTS、overthinking 与长度控制、"RL 是否扩展能力"（pass@k 之争）、CoT 忠实性、latent reasoning |
| | 14 | `rl-gym` | RL Gym / 环境 | Gym 接口、多轮环境、verifier（数学匹配、代码沙箱）、reward shaping、工具调用 RL（Search-R1）、代码环境 reward hacking（改测试）、多轮 credit assignment、异步 rollout（actor/learner 解耦、off-policy 修正、partial rollout）、RL 框架（verl/slime/AReaL）、难度筛选与课程、环境规模化 |
| 推理与应用 | 15 | `inference` | 推理优化 | prefill vs decode、TTFT/TPOT 指标、KV cache、PagedAttention、prefix caching、KV 分层缓存、continuous batching、chunked prefill、FlashAttention 1/2/3、投机解码（draft/Medusa/EAGLE-3/MTP）、量化（GPTQ/AWQ/SmoothQuant/FP8/FP4）、MoE 推理（wide EP）、PD 分离、采样策略（含 min-p）、constrained decoding |
| | 16 | `long-context` | 长上下文 | 外推方法、lost in the middle、大海捞针、RULER、context rot、KV 压缩（H2O、attention sink） |
| | 17 | `multimodal` | 多模态 | ViT、NaViT、CLIP/SigLIP、VLM 架构（projector / cross-attn / Q-Former / early fusion）、M-RoPE、高分辨率处理、视频 token 压缩、diffusion（DDPM/DDIM/CFG/LDM/DiT/flow matching/few-step）、VQ-VAE、自回归图像生成（VAR）、视频生成、语音（Whisper、codec）、Omni 模型、理解生成统一、VLA |
| | 18 | `agent-rag` | Agent 与 RAG | ReAct、function calling、planning/reflection、记忆、context engineering、multi-agent、MCP、deep research、RAG（chunking、dense/sparse/hybrid、rerank、GraphRAG）、embedding 模型训练（hard negative、Matryoshka）、computer use、code agent / SWE-bench、agent 评估（METR time horizon） |
| 横向模块 | 19 | `evaluation` | 评估 | 主流 benchmark（HLE、GPQA、SWE-bench Verified、Terminal-Bench、τ-bench 等）、数据污染、LLM-as-judge 偏差、Arena/Elo、pass@k、评估的方差与置信区间 |
| | 20 | `interpretability-safety` | 可解释性与安全 | induction head、superposition、SAE、attribution graph、logit lens、steering vector、知识编辑（ROME/MEMIT）、幻觉成因、sycophancy、emergent misalignment、alignment faking、jailbreak、prompt injection |
| | 21 | `coding` | 手撕代码 | 以实现为主体的题：MLP 反向传播、mini autograd、BPE、top-k/top-p 采样、beam search、k-means、logistic regression 等。依附于某个概念的实现（attention、RoPE、LoRA、DPO loss…）写在该概念知识点的 `04 // implementation` 章节里；本模块页同时汇总列出所有含手撕章节的知识点 |
| | 22 | `papers` | 论文与模型 | 三块：① **代表模型拆解**，每个主流开源模型的关键设计（DeepSeek-V3/R1/V3.2、Qwen3/Qwen3-Next、Kimi K2、Llama 4、gpt-oss、GLM、MiniMax 等）；② **前沿开放问题**，应对"你怎么看 X 的未来"（数据墙、合成数据退化、RL scaling、持续学习、长程 agent 等）；③ **论文时间线**，Transformer → 至今，每篇一句话贡献 |
| | 23 | `system-design` | 系统设计 | 2026-12-17 用户决定新增，所有模块之后最后做。每页一个设计案例：需求 → 粗略估算 → 架构 → 瓶颈与取舍 → 追问，配一个可调的容量估算器；题目以开放题和计算题为主。例：给定 QPS 和延迟目标的推理服务、在 N 张卡上训练 70B 或 MoE 模型、RL 后训练系统、RAG / agent 系统、评估平台 |

## 4. 信息架构与页面

### 4.1 全局

- **顶栏**：站名、搜索框、阅读 / 自测模式开关、亮 / 暗主题开关。
- **模式开关**只是界面偏好，存在 `localStorage`。不存任何学习进度。
- **语言**：中文为主，术语保留英文。

### 4.2 首页：知识地图（分组卡片墙）

- 按 5 个分组展示 23 个模块卡片（`system-design` 的卡片在最后一批加入）。每张卡显示：模块名、知识点数、题目数、2–3 个代表知识点 chip。
- 还没有内容的模块显示为"待补充"状态（变灰，不可点击）。
- 电脑端每行 4 列；手机端单列。

### 4.3 模块页：知识点卡片列表

- 面包屑 + 模块简介 + 知识点卡片网格（电脑 2 列，手机 1 列）。
- **阅读模式的卡片**：标题、一句话 summary、3–5 条 keyPoints、页脚（"N 道面试题 · 含手撕"、"详解 →"）。
- **自测模式的卡片**：标题 + 提示语"它是什么？为什么用？代价是什么？"，keyPoints 折叠，点击才展开。

### 4.4 详解页：单栏长文 + 右侧目录

- 正文单栏，图占满正文宽度。电脑端右侧是吸附目录，滚动时高亮当前章节；手机端目录收到顶部的下拉菜单。
- **标准章节**是约定，不是每个知识点都必须有全部章节；没有的章节直接省略：

| 标签 | 章节 | 内容 |
|---|---|---|
| `00 // overview` | 速览 | summary + StatCards（2–3 个关键数字）+ keyPoints |
| `01 // intuition` | 直觉 | 为什么需要它，要解决什么问题 |
| `02 // visual` | 图示 | Compare / Stepper / Explorable / 静态图 |
| `03 // derivation` | 推导 | 公式（KaTeX）、复杂度、显存计算 |
| `04 // implementation` | 手撕 | AnnotatedCode |
| `05 // interview` | 面试追问 | 该知识点的 questions。自测模式下答案折叠 |
| `06 // references` | 论文 | papers 列表 |
| — | 相关知识点 | 小型星形图：中心是当前知识点，周围是 related，点击跳转 |

- 未审核的知识点（`reviewed: false`）在标题旁显示"未审核"标签；标题下方的元信息行显示"内容更新于 YYYY-MM"（来自 `updated`）。
- 少数过程很长的旗舰主题（如 FlashAttention、PPO/GRPO、流水线并行），可以在正文中嵌一段滚动叙事。这是第二阶段的可选增强，第一阶段不做。

### 4.5 Quiz 页（两种模式，用页内标签切换）

**题库模式**
- 按题型分组（概念 / 对比 / 计算 / 开放 / 手撕），可按模块筛选，支持搜索。
- 每题原地展开答案，答案底部有"去知识点详解 →"链接。
- 受全局模式控制：阅读模式下答案默认展开，自测模式下默认折叠。

**随机模式**
- 先选范围（模块多选、题型多选），然后逐题出现："显示答案" → "下一题"。
- 一轮之内不重复：开始时打乱题目顺序，存在内存里。刷新页面就重新开始一轮。
- 答案始终默认折叠，不受全局模式影响。

## 5. 内容模型

### 5.1 目录与文件

- `src/content/modules.yaml`：23 个模块（`system-design` 最后一批加入）的 `id`、`name`、`group`、`order`、`description`。
- `src/content/topics/<module>/<topic>.mdx`：一个知识点一个文件，文件名即 topic slug（全站唯一）。
- **粒度约定**：一组通常放在一起比较的方法合成一个知识点（例如 `attention-variants` 覆盖 MHA/MQA/GQA/MLA，`zero-fsdp` 覆盖 ZeRO 1/2/3 与 FSDP，`ppo-dpo-grpo` 覆盖三种对齐算法）；单独成立的概念各自一个知识点（例如 `rope`、`kv-cache`）。

### 5.2 知识点头部字段（构建时校验）

```yaml
---
title: MHA / MQA / GQA / MLA            # 必填
module: transformer                     # 必填，必须是 modules.yaml 里的 id
order: 3                                # 必填，模块内排序
summary: 通过让多个 query head 共享（或压缩）KV，用少量效果换取大幅缩小的 KV cache   # 必填，一句话
keyPoints:                              # 必填，3–5 条
  - GQA 的 KV cache 降为 MHA 的 G/H
  - GQA 效果接近 MHA，速度接近 MQA
  - MLA 把 KV 压成低秩 latent 再缓存
stats:                                  # 可选，0–3 个，渲染为 StatCards
  - { value: "↓75%", label: "GQA KV cache（8→2 组）" }
questions:                              # 必填，至少 3 道
  - id: gqa-kv-saving                   # 全站唯一
    type: 计算                          # 概念 | 对比 | 计算 | 开放 | 手撕
    q: GQA 的 KV cache 能省多少？
    a: |                                # Markdown，支持 KaTeX 公式和代码
      ...
related: [rope]                         # 可选，必须指向已存在的 topic slug（第一阶段只能指向 5 个样板）
papers:                                 # 可选
  - { title: "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints", arxiv: "2305.13245", year: 2023 }
reviewed: false                         # 必填，用户审核后改为 true
updated: 2026-12-14                     # 必填，内容最近一次更新的日期，页面上显示为"内容更新于 2026-12"
---
```

正文是 MDX，按 4.4 的标准章节组织，可以嵌入第 7 节的组件。

### 5.3 手撕代码文件与标注语法

- 答案代码：`solutions/<module>/<topic>.py`；测试：`solutions/<module>/test_<topic>.py`（pytest）。
- MDX 通过 `<AnnotatedCode src="transformer/gqa.py" region="main" />` 引用文件，**页面显示的就是测试过的代码**。
- 代码注释里的标注语法。构建时解析成交互元素，再从显示的代码里去掉：

| 语法 | 作用 |
|---|---|
| `# @region:<name>` … `# @endregion` | 只展示文件中的这一段（隐藏 import、辅助代码） |
| `# @hl:<key>` | 这一行和图里 `data-hl="<key>"` 的元素联动高亮 |
| `# @step:<n>` | 自测模式下按步骤分段揭示 |
| `# ⚠️ <文字>` | 易错点标记，点击展开说明 |
| `# 💡 <文字>` | 面试追问标记，点击展开 |
| `# (B,T,D)` 等普通注释 | 原样显示（shape 标注） |

## 6. 视觉规范：白日技术风

学术简洁做底，技术元素只用来让重点一眼可见。参考稿：`visual-style-v2.html` 的方案 2。

- **配色（亮色）**：正文 `#1f2328`、次要文字 `#656d76`、边框 `#e3e5e8`、背景 `#fcfcfd`、主色 `#3b4fd8`。暗色主题在实施时按同一套语义定义。
- **语义色（全站固定）**：⚠️ 易错 `#e5a000` / `#fff8e6`；💡 追问 `#3b4fd8` / `#f1f3ff`；✓ 结论 `#1a7f37` / `#effaf2`；荧光笔 `#ffe58a`；联动高亮琥珀色 `#e5a000`。
- **字体**：正文和标题用系统无衬线（-apple-system / PingFang SC / Noto Sans SC）；等宽（SF Mono / JetBrains Mono / Menlo）用于 chip、章节标签、数字卡、代码。
- **重点元素**：
  - 等宽 chip：shape、超参、函数名
  - 编号章节标签：`01 // intuition`
  - 数字卡：顶部主色边
  - 荧光笔：每段最多一处
  - 色块提示框：⚠️ / 💡 / ✓
- **图的规范**：点阵网格背景（12px）；只有当前讨论的部分用主色，其余灰色；标签用等宽字体。

## 7. 可视化组件体系

### 7.1 基础图元（`components/viz/primitives/`）

张量方块、head 行、箭头/连线、热力图、时间线、滑块、点阵画板。所有具体的图都由它们组合而成，保证风格统一、复用率高。

### 7.2 交互组件

| 组件 | 用途 | 手机端 |
|---|---|---|
| `<Compare>` | 对比 | 上下堆叠，箭头转向下 |
| `<Stepper>` | 分步动画（ring all-reduce、PP 调度等） | 只用"上一步 / 下一步"按钮，不自动播放 |
| `<Explorable>` | 参数滑块（temperature、RoPE 位置、序列长度等） | 滑块加宽 |
| `<AnnotatedCode>` | 带标注的代码，和图联动 | 悬停改为点按 |
| `<Callout>` | ⚠️ / 💡 / ✓ 提示框 | 不变 |
| `<StatCards>` | 关键数字 | 横向滑动 |

### 7.3 对比规则（`<Compare>`）

- **默认并排展示**（small multiples）：最多 4 个变体，布局完全对齐；相同的部分画成灰色，有差异的部分上色。
- 面板之间用**带说明的箭头**表示演变关系，例如"每 4 个 Q 共享 1 组"。
- 下方是维度表，所有行都显示，关键差异列高亮。
- **时间线类**（PP 调度、同步 vs 异步 RL）：多行上下对齐，共用同一条时间轴。
- **变体超过 4 个**：退回切换模式（按钮组 + 动画过渡）。

### 7.4 联动机制

- 一个 React context 广播"当前高亮的 key"。
- 代码行（来自 `@hl` 标注）、图中元素（`data-hl`）、维度表单元格，都订阅同一个 key。
- 交互方式：电脑上悬停，手机上点按。

## 8. 技术栈与目录结构

**技术栈**：Astro（静态输出）+ MDX + React + TypeScript。
- 公式：remark-math + rehype-katex
- 代码高亮：Shiki（Astro 内置）
- 动画：Motion
- 数据图：D3 的 scale / shape 模块
- 搜索：Pagefind
- 测试：Vitest + Playwright + pytest

版本以实施时的最新稳定版为准。

```
/
  astro.config.mjs            # site、base（GitHub Pages 仓库路径）
  package.json
  src/
    content.config.ts         # 内容集合 + Zod schema
    content/
      modules.yaml
      topics/<module>/<topic>.mdx
    components/
      viz/primitives/  viz/<具体图>.tsx
      compare/ stepper/ explorable/ code/ callout/ stats/
      card/ quiz/ layout/
    lib/                      # 纯函数：标注解析、对比布局、抽题、校验
    pages/
      index.astro
      [module]/index.astro
      [module]/[topic].astro
      quiz/index.astro
    styles/tokens.css         # 亮/暗主题 CSS 变量
  solutions/<module>/<topic>.py, test_<topic>.py
  tests/unit/                 # Vitest
  tests/e2e/                  # Playwright
  .github/workflows/deploy.yml
  .gitignore                  # 包含 .superpowers/、node_modules/、dist/
```

## 9. 准确性保障

1. **手撕代码先测试再展示**：页面代码直接读自 `solutions/` 里通过 pytest 的文件。
2. **核对出处**：用论文检索工具核对 arXiv 编号和关键数字；每个知识点附原文出处。
3. **审核标记**：`reviewed: false` 的知识点显示"未审核"标签；用户审核后改为 `true`。
4. **只用公开资料**：网站完全公开，不放任何公司内部材料；论文原图不直接搬用，全部自己重画。

## 10. 质量检查

以下任何一项失败，构建都会失败：

- **内容校验**：Zod schema 检查头部字段；额外检查 `module` 存在、`related` 指向存在的知识点、`questions[].id` 全站唯一、`keyPoints` 为 3–5 条、`questions` 至少 3 道、`updated` 是合法日期且不晚于构建当天。
- **pytest**：`solutions/` 下的全部测试（NumPy + PyTorch CPU）。
- **Vitest**：`lib/` 下的纯函数，包括标注解析、抽题不重复、对比布局计算。
- **Playwright 冒烟测试**：所有页面分别在 1280px 和 390px 宽度下检查：
  - 无 JS 报错
  - 有公式的页面 KaTeX 渲染成功
  - 模式开关生效
  - quiz 随机模式能完整走完一轮

## 11. 部署

- GitHub Pages，构建来源设为 GitHub Actions：用 `withastro/action` 构建，`actions/deploy-pages` 发布。
- 触发：push 到 `main`。依次运行 构建 → pytest → Vitest → Playwright，全部通过才发布。
- 仓库公开（免费版 Pages 要求）。网站对整个互联网公开。
- 部署后验证：以匿名身份访问首页和一个详解页，要求返回成功。

## 12. 第一阶段交付与验收

**交付**
- 全部页面和功能：首页、模块页、详解页、quiz 两种模式、阅读/自测开关、搜索、亮/暗主题。
- 全部组件：7.1 的基础图元 + 7.2 的 6 个交互组件。
- 质量检查流水线与自动部署。
- 5 个样板主题：

| 样板主题（slug） | 模块 | 主要验证的组件 |
|---|---|---|
| MHA / MQA / GQA / MLA（`attention-variants`） | `transformer` | `<Compare>` + 代码联动 |
| RoPE（`rope`） | `position-encoding` | `<Explorable>`（拖动位置，看向量旋转） |
| ZeRO 1/2/3 + FSDP（`zero-fsdp`） | `distributed` | `<Compare>`（显存切分）+ `<Stepper>`（通信过程） |
| PPO / DPO / GRPO（`ppo-dpo-grpo`） | `alignment-rl` | 流程对比（并排的训练循环，标出各自需要几个模型） |
| MLP 反向传播（`mlp-backprop`，NumPy） | `coding` | 计算图正反向动画 + `<AnnotatedCode>` |

**验收标准**
1. 首页显示 22 个模块、5 个分组；只有 5 个样板所在的模块可以点击，其余显示"待补充"。
2. 5 个样板主题各自具备 4.4 中适用的全部章节，每个至少 5 道面试题，且经用户审核（`reviewed: true`）。
3. quiz 两种模式在样板题目上能正常使用。
4. 质量检查流水线全部通过，网站已部署，匿名访问正常。
5. 用户在手机上实际浏览一遍，确认卡片、详解页、quiz 可用。

## 13. 不做的事

- 学习进度记录、跨设备同步、用户账号、后端服务、评论。
- 浏览器内运行代码、"在 Colab 中打开"。代码只读，提供"复制代码"按钮。
- 间隔重复算法、英文版。
- 第一阶段不做滚动叙事；`papers` 模块的专门版式（模型拆解卡、时间线）留到第二阶段。

## 14. 待定项与风险

**待定**
- GitHub 仓库名，决定 `base` 路径。部署前确定。
- 第二阶段的批次顺序。第一阶段结束时确定。
- ~~Pagefind 的中文分词~~：已核实，Pagefind 默认发行版对 `lang="zh-cn"` 页面做中文分词；Plan 1 用中文搜索的 E2E 用例验证。

**风险**
- **内容量大**（约 220 个知识点、900–1200 道题），这是主要成本。应对：分批生产，组件复用；每个知识点至少 1 张图，交互图优先给重点知识点。
- **准确性**：靠代码测试、出处核对、用户审核标记三重保障。
