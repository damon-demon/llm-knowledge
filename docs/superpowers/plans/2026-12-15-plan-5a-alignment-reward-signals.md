# Plan 5a：对齐与 RL 模块的奖励信号一组（rlhf-rlaif、reward-models、prm-orm、rlvr）Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 第二阶段第 2 批的第一份计划（D21：对齐与 RL 共 13 个新知识点，分 5a–5d 四份）。5a 写「奖励信号从哪来」的 4 个知识点，并修好已有的 ppo-dpo-grpo 页：维度表在 1280 宽下横向溢出 190px，`align-choose-method` 里「规则 reward 不容易被 hack」的说法不对（前沿文件 A5.3、A5.7）。另外给 smoke 测试加一条「电脑上维度表不能横向滚动」的检查，在 spec 的模块 12 清单里补上「RLVR」。缩写新登记 `RLAIF`、`CAI`、`AI`、`SL`、`RM`、`PRM`、`ORM`、`PRIME`、`MATH`、`RLVR`，`RLHF` 的 topic 改成 rlhf-rlaif。做完以后对齐与 RL 模块有 5 个知识点、27 道题。约定见 `.superpowers/sdd/batch1-conventions.md`；本计划的决定在执行完后追加为「5a 决定」一节（计划作者已经先写好了一版，执行时按实际情况更新）。

| 知识点 | order | 图 | 手撕 | 题数 |
|---|---|---|---|---|
| `rlhf-rlaif`（RLHF 流程、RLAIF 与 Constitutional AI） | 1 | `<Compare>` 三个面板（`FeedbackFlow`）：RLHF、RLAIF、CAI 三条偏好反馈流程，五步对齐，只有「谁来比较」和 CAI 的起点不同 | 无 | 5 |
| `reward-models`（奖励模型：Bradley-Terry、生成式 RM 与 rubric 奖励） | 2 | `<Compare>` 三个面板（`RmPanel`）：同一个回答交给三种 reward model 打分 | PyTorch：最后一个 token 的打分头、Bradley-Terry loss、排序拆成比较对、rubric 奖励 | 6 |
| `prm-orm`（PRM vs ORM） | 7 | `<Compare>` 两个面板（`StepScores`）：同一条第 3 步算错的解答，ORM 一个分、PRM 每步一个分加蒙特卡洛续写的标签 | 纯 Python：蒙特卡洛步级标签、三种聚合、找第一个出错的步骤 | 4 |
| `rlvr`（RLVR：可验证奖励的 RL） | 8 | `<Compare>` 三个面板（复用 `TrainLoop`，加 `rlvr-ppo`、`rlvr-grpo` 两种）：RLHF → RLVR（PPO）→ RLVR（GRPO） | 纯 Python：数学题的规则验证器（取最后一个 `\boxed{}`、规范化、等价判断） | 5 |

**Architecture:**
- **Task 1 是地基：** smoke 测试加电脑上的维度表溢出检查，同时把唯一溢出的 ppo-dpo-grpo 维度表改短、细节挪进图注；spec 的模块 12 清单补「RLVR」；README 写明单元格的长度规则。
- **Task 2、4、6、8 是四张图，各排在用它的知识点之前。**
  - 数据和几何放在 `src/lib/`，是纯函数，用 Vitest 测；组件用 `renderToStaticMarkup` 测。
  - 四张图都是静态组件，放在 Compare 面板里，不水合。
  - Task 8 不新建组件，给已有的 `TrainLoop` 加一种「规则程序」的用法（`ModelUse` 多一个 `'rule'`）和两种方法 `rlvr-ppo`、`rlvr-grpo`；ppo-dpo-grpo 页的三个面板不变。
- **Task 3、5、7、9 各写一个知识点：** 内容（MDX）加 E2E。reward-models、prm-orm、rlvr 另有解法和 pytest，放在 `solutions/alignment-rl/`，代码里带 `@hl` 的行和图联动。
- **缩写和 `related` 在用到的那个任务里登记、补齐。** 构建检查 `related` 必须双向，所以每个任务把两边一起改；正文里提到另一页时，那一页必须已经存在（后面的任务再回头补一句指向新页的话）。

**Tech Stack:**
- Astro 7.5（static）+ MDX、React 19（`@astrojs/react`）
- Vitest 4（`react-dom/server` 的 `renderToStaticMarkup`）、Playwright
- Python 3.12+ / pytest 9、PyTorch CPU（新解法里只有 `reward_models.py` 用；`prm_orm.py`、`rlvr.py` 是纯 Python，`test_rlvr.py` 的最后一个测试借用已有的 `ppo_dpo_grpo.grpo_advantages`）。本地用 torch 2.12 验证过；CI 是 Python 3.13 + torch 2.15.0。
- 不新增依赖

**相关文档：**
- Spec：`docs/superpowers/specs/2026-12-14-llm-interview-review-site-design.md`。主要看 §5.2 头部字段、§5.3 手撕代码、§7.3 对比规则、§7.4 联动、§9 准确性、§10 质量检查。
- 前沿检索：`.superpowers/sdd/phase2-batch2-frontier.md`。相关的条目：
  - A 节：A1 rlhf-rlaif、A2 reward-models、A3 prm-orm、A4 rlvr；A5 ppo-dpo-grpo 的修改里 5a 做 A5.3（`align-choose-method` 那一句）、A5.7（维度表溢出）和 A5.6 里 reward-models、rlvr 两条反向链接，其余（A5.1、A5.2、A5.4、A5.5 和另外四条链接）留给 5b–5d；
  - B 节：B3、B5、B8、B9、B15、B16、B23（正文引用），B4、B7（只作指向）；
  - D 节：题数、图、手撕的分配和建议的 order。
- 第 1 批约定：`.superpowers/sdd/batch1-conventions.md`（4a 终审、4b、4c 决定）。
- 上一份计划：`docs/superpowers/plans/2026-12-15-plan-4c-transformer-residual-params.md`，格式和检查顺序与本计划一样。
- 内容范例：`src/content/topics/alignment-rl/ppo-dpo-grpo.mdx`（Compare 面板、维度表、手撕）、`src/content/topics/transformer/weight-tying.mdx`。

**前置条件和分支：** Plan 4c 和随后的 b4b8486（11 个 transformer 知识点标成 reviewed）已经在 `main` 上；本计划提交在 `plan-5a-reward-signals` 分支上，执行也在这个分支上。开始前确认：

```bash
git switch plan-5a-reward-signals
git merge-base --is-ancestor b4b8486 HEAD && test -f docs/superpowers/plans/2026-12-15-plan-5a-alignment-reward-signals.md && grep -q "related: \[zero-fsdp\]" src/content/topics/alignment-rl/ppo-dpo-grpo.mdx && echo "ready for plan 5a"
```

Expected：打印 `ready for plan 5a`。没有打印就停下，找控制方确认分支。

## Design decisions

1. **任务顺序和 order。** 地基（Task 1）→ FeedbackFlow（2）→ rlhf-rlaif（3）→ RmPanel（4）→ reward-models（5）→ StepScores（6）→ prm-orm（7）→ TrainLoop 的 RLVR 用法（8）→ rlvr（9）。order 按前沿文件 D 节建议的整个模块的顺序：rlhf-rlaif 1、reward-models 2、ppo-dpo-grpo 3（不变）、prm-orm 7、rlvr 8；4–6 和 9–14 留给 5b–5d。
2. **维度表的长度规则（Task 1，A5.7）。** 第 1 批的教训是维度表单元格写长了会在 1280 宽下横向滚动。实测 24 页里只有 ppo-dpo-grpo 溢出（190px），其余都是 0。
   - smoke 测试在 desktop 项目里逐页查 `.cmp__table-wrap` 的 `scrollWidth - clientWidth`，超过 1px 就失败；手机上维度表允许横向滚动，不查。
   - ppo-dpo-grpo 的五列改成短句，原来单元格里的细节（value model 用 reward model 初始化、GAE、组内标准化的公式、隐式 reward 的公式）挪进图注的第二段。改完 1280 宽下溢出 0。
   - 规则：每格大约 14 个汉字以内。本计划的 4 张新表都按这个写，Task 3、5、7、9 的完整 E2E 由 smoke 测试把关。
3. **每个知识点至少一张图，对比题只比图里画的东西。** 四页都是 Compare，每页一道对比题：`rlhf-compare`、`rm-compare`、`prm-compare`、`rlvr-compare`。
4. **rlhf-rlaif 的图（Task 2，`FeedbackFlow`）。**
   - 每个面板五行，由上往下：RL 的起点、同一 prompt 采两个回答、谁来比较、训练偏好模型（RM）、PPO：RM 分 − β·KL。
   - 三个面板只有两处不同：第 3 行（主色，`data-hl="label"`）和 CAI 的第 1 行（紫色边框的「SL：批评、修改后 SFT」，`data-hl="sl"`）。CAI 右边多一个虚线的「原则清单」，两根主色箭头指向第 1 行和第 3 行。
   - 下面两行读数：偏好标签由谁给（人 / LLM / LLM + 原则），人工要做什么（每一对都要标 / 写标注提示词 / 有害性只写原则）。
   - 图里每次只比较两个回答；InstructGPT 实际是排 4–9 个再拆成两两比较，图注写明。CAI 的偏好模型用 AI 的有害性标签加人工的有用性标签训练，所以读数写「有害性只写原则」。
5. **reward-models 的图（Task 4，`RmPanel`）。**
   - 三个面板打分的是同一个回答（结论对，但没给依据）。五行对齐：输入、中间过程、出分方式（主色，`data-hl="out"`）、读数、最下面的虚线框是训练方式。
   - Bradley-Terry：`r = 1.3（只看差值）`；生成式：先写评语「结论对，但没给依据」，读「Yes」的概率 `p(Yes) = 0.80`；Rubric：三条细则 答对结论 ×3 ✓、给出依据 ×2 ✗（警示色文字）、不超过 200 字 ×1 ✓，`(3 + 1) / 6 = 0.67`。1.3 和 0.80 是示意的数，0.67 由 `rubricScore` 算出，和 `reward_models.py` 的 `rubric_reward` 用同一个例子。
   - 中间一格的几行文字和方框放在同一个 `<g data-hl>` 里，悬停在文字上也能联动（方框在下层，文字压在上面，只给方框写 `data-hl` 时悬停文字不会触发）。
   - `--warn-text` 写在 `--surface-2` 的方框上，`tests/unit/contrast.test.ts` 的 `PAIRS` 加 `['--warn-text', '--surface-2']`（两套主题都超过 4.5:1，Vitest 多 2 个）。
6. **prm-orm 的图（Task 6，`StepScores`）。**
   - 同一条 5 步的解答，第 3 步算错（警示色底、`步骤 3 ✗`），后两步沿着错的结果往下算。
   - ORM：右边一个括号，整条解答一个分 0.10，下面「0.10：判为错」「不知道错在哪一步」。
   - PRM：每一步一根分数条 0.95、0.90、0.20、0.30、0.25；右边两列是 8 次续写的成功次数 7、6、1、0、0（`data-hl="mc"`）和硬标签 ✓ ✓ ✓ ✗ ✗，第 3 步的 ✓ 用警示色：硬估计把算错的一步判成了对的。下面「取 min：0.20，判为错」（`data-hl="agg"`）和「第一个低于 0.5 的是步骤 3」。
   - 聚合：min 0.20、乘积 0.012825、最后一步 0.25，由 `step-scores.ts` 和 `prm_orm.py` 各算一遍，两边的测试都锁定。
7. **rlvr 的图（Task 8 + 9，复用 `TrainLoop`）。**
   - 三个面板：「RLHF」用已有的 `ppo`；「RLVR（PPO）」是新的 `rlvr-ppo`，箭头写「RM 换成验证器」；「RLVR（GRPO）」是新的 `rlvr-grpo`，箭头写「去掉 value model」。
   - `ModelUse` 多一个 `'rule'`：reward 那一行画成警示色的「验证器」方块，右边标签「规则程序」，不计入模型个数。所以 RLVR（PPO）是 3 个模型 · 2 个训练，RLVR（GRPO）是 2 个模型 · 1 个训练。
   - `MethodSpec` 多一个可选的 `labels`，只在 `rule` 时把方块上的「reward model」换成「验证器」；ppo、grpo、dpo 三种不受影响，ppo-dpo-grpo 页不变（它的 E2E 照常通过）。
   - 联动 key 沿用 `policy`、`reference`、`reward`、`value`；`rlvr.py` 里 `verify` 的 return 一行是 `@hl:reward`。
8. **解法。**
   - `reward_models.py`（PyTorch）：`last_token_reward`（`@hl:last`）、`bt_loss`（`@hl:bt`）、`ranking_pairs`、`ranking_loss`、`rubric_reward`（`@hl:rubric`）。测试检查 $\log 2$、梯度方向和大小、平移不变、$K = 4$ 得 6 对和 $K = 9$ 得 36 对、右侧 padding、加权通过率。
   - rubric 的测试特意放了一行「同样满足两条、漏掉的是权重最大的一条」（$(2+1)/6 = 0.5$）：演练时发现只有图里那一行时，不加权的平均也恰好是 $2/3 = 4/6$，测试抓不住「忘了乘权重」。`rm-panel.test.tsx` 也加了同样的一条。
   - `prm_orm.py`（纯 Python）：`mc_step_labels`（软标签一行 `@hl:mc`）、`prm_aggregate`（取 min 一行 `@hl:agg`）、`first_error`。
   - `rlvr.py`（纯 Python）：`last_boxed`（花括号配对）、`normalize`、`as_number`（`Fraction`，认得整数、小数、`a/b`、`\frac{a}{b}`）、`is_equiv`、`verify`（`one_answer=True` 时回答里出现两个以上的答案框直接 0 分）。测试里专门放了一个漏判（`\sqrt{4}` 和 2）和一个误判（两个答案框都写上、只看最后一个时得分），说明规则验证器两个方向都会错；最后一个测试锁定页面「推导」一节的组内优势（总体标准差 1.732 / −0.577，`grpo_advantages` 的样本标准差 1.620 / −0.540）。
   - `# @step` 分步，⚠️ / 💡 单独一行，一行只写一个 `@hl`。
9. **联动 key**（见下表）。ppo-dpo-grpo 已有的 `policy`、`reference`、`reward`、`value` 在 rlvr 页上沿用，含义相同。
10. **缩写。**
    - Task 3 登记 `RLAIF`、`CAI`（topic rlhf-rlaif）、`AI`、`SL`、`RM`（暂无 topic），`RLHF` 的 topic 从 ppo-dpo-grpo 改成 rlhf-rlaif。
    - Task 5 把 `RM` 的 topic 设为 reward-models。
    - Task 7 登记 `PRM`、`ORM`、`PRIME`（topic prm-orm）、`MATH`（数据集，无 topic）。
    - Task 9 登记 `RLVR`（topic rlvr）。
    - 正文里不要写的（都没登记）：`BT`（写 Bradley-Terry）、`PM`（写偏好模型）、`LM`、`EOS`、`OOD`、`HH`、`TL;DR`、`DROP`、`WMT`、`NLP`、`API`、`XS`、`MCTS`、`AIME`、`GPQA`、`OAIF`、`RRM`、`GPM`、`HE`、`SE`、`MC`、`TIPS`、`CALIF`、`CHERRL`、`AWE`、`IF`。`PRM800K`、`Qwen-30B-A3B`、`LLemma-7B`、`Qwen2.5-Math-7B-Base` 放进反引号。`GenRM`、`RM-R1`、`SQuAD`、`HellaSwag`、`IFEval`、`PaLM`、`MuJoCo` 不是全大写缩写，可以直接写。
    - glossary 自己的 `desc` 构建不检查，但照正文的规则写：desc 里只出现已经登记的缩写。
11. **`related`（每个任务两边一起改）。**
    - Task 3：rlhf-rlaif `[ppo-dpo-grpo]`；ppo-dpo-grpo 加 rlhf-rlaif。
    - Task 5：reward-models `[rlhf-rlaif, ppo-dpo-grpo]`；rlhf-rlaif、ppo-dpo-grpo 各加 reward-models。
    - Task 7：prm-orm `[reward-models]`；reward-models 加 prm-orm。
    - Task 9：rlvr `[rlhf-rlaif, reward-models, prm-orm, ppo-dpo-grpo]`；这四页各加 rlvr。A5.3 建议 `align-choose-method` 同时指向 dpo-variants，那一页 5b 才有，指向留给 5b。
    - 做完以后 ppo-dpo-grpo 是 `[zero-fsdp, rlhf-rlaif, reward-models, rlvr]`；5b–5d 还会加 ppo-clip-gae、kl-estimators、dpo-variants、grpo-variants，最多 8 个，RelatedGraph 的星形布局放得下。
    - 正文里指向别的页面的句子，在那一页存在以后才写：Task 3 给 ppo-dpo-grpo 加一句指向 rlhf-rlaif；Task 5 给 rlhf-rlaif 加一句指向 reward-models；Task 7 给 reward-models 加一句指向 prm-orm；Task 9 改写 ppo-dpo-grpo 的 `align-choose-method`、给 reward-models 和 prm-orm 各加一句指向 rlvr。
12. **范围（D20、E6–E8）。** verifier 被 hack 写在 rlvr；reward model 的过度优化只在 rlhf-rlaif 的 KL 一题里点到，展开留给 5d 的 reward-hacking；代码环境里的 hack 留给 rl-gym；pass@k 的争论在 rlvr 里只有一句指向，展开留给 reasoning；PRM 引导的搜索留给 reasoning，prm-orm 只说「用在测试时」。
13. **数字的来源和口径**（详见下面「核对过的数字」）。
    - 读了全文（arXiv HTML）的：2203.02155（InstructGPT）、2212.08073（CAI）、2309.00267（RLAIF vs RLHF）、2305.20050（Let's Verify Step by Step）、2312.08935（Math-Shepherd）、2501.12948（DeepSeek-R1）、2411.15124（Tülu 3）。
    - 其余论文只用 arXiv 摘要。2026 年 6 月以后的论文（2606.04923、2606.15455、2608.02181、2609.23457、2609.36641、2610.19525、2610.30765、2610.39295、2611.06244、2611.21538、2612.10167、2612.20932）只用摘要和前沿文件里的说法。
    - 只在一篇论文、一个设置里看到的结论，正文都写明设置：例如 RLAIF 的胜率「在摘要和有用性对话任务上、PaLM 2 系列」，2610.30765「Qwen3 0.6B 到 14B 的 judge、创意写作、online DPO、32B 评估模型」，Spurious Rewards「Qwen2.5-Math-7B；在 Llama3、OLMo2 上往往没有提升」。
    - 所有计算出来的数字（$\log 2$、$\log(1+e^{-1})$、$\sigma(\pm1)$、$\binom{K}{2}$、4/6、乘积 0.012825、$0.9^{12}$ 等）都由测试锁定，并用第二种方法（`math` 和 `torch` 各算一次，或连乘和对数求和各算一次）核对过。
14. **E2E 端口：** 一律用 4399（README 和 `playwright.config.ts` 的默认值），绝不碰 4321。新的 spec 不写只在一个项目里跑的 `test.skip`：布局在 desktop 和 mobile 上不同时，在同一个测试里按 `info.project.name` 分支，所以 skipped 一直是 11。


**联动 key（同一页里一个 key 只表示一种东西）：**

| 页面 | key | 图里 | 维度表 | 代码里 |
|---|---|---|---|---|
| rlhf-rlaif | `label` | 三个面板的第 3 行（谁来比较） | 「偏好标签从哪来」列（`key: true`） | — |
| rlhf-rlaif | `sl` | CAI 面板的第 1 行（SL：批评、修改后 SFT） | 「RL 的起点」列 | — |
| reward-models | `out` | 三个面板的出分一行（主色） | 「输出」列（`key: true`） | — |
| reward-models | `last` | Bradley-Terry 面板的中间一格 | — | `last = mask.sum(dim=1).long() - 1` |
| reward-models | `bt` | Bradley-Terry 面板的训练框 | — | `return -F.logsigmoid(r_chosen - r_rejected).mean()` |
| reward-models | `rubric` | Rubric 面板的中间一格（三条细则） | — | `return (passed.float() @ weights) / weights.sum()` |
| prm-orm | `mc` | PRM 面板「8 次续写」一列的 5 格 | 「标签从哪来」列（`key: true`） | `soft = [s / n for s in success]` |
| prm-orm | `agg` | PRM 面板的「取 min」一行 | — | `return min(scores)` |
| rlvr | `policy`、`reference`、`reward`、`value` | 三个面板里的四行（`reward` 在 RLVR 面板里是验证器） | `reward`：「奖励来源」列（`key: true`）；`value`：「value model」列 | `reward`：`verify` 的最后一行 return |

**核对过的数字：**

图的读数（单元测试和 E2E 锁定）：
- reward-models（Task 4）：rubric $(3 + 1)/6 = 0.6667$，显示 0.67；同样满足两条、漏掉权重 3 的那条时 $(2 + 1)/6 = 0.5$，和不加权的 $2/3$ 不同。
- prm-orm（Task 6）：
  - min 0.20；乘积 $0.95 \times 0.90 \times 0.20 \times 0.30 \times 0.25 = 0.012825$（连乘和 $\exp\sum\log$ 两种算法都是 0.012825），显示约 0.013；最后一步 0.25；第一个低于 0.5 的是第 3 步；
  - 软标签 $7/8, 6/8, 1/8, 0, 0 = 0.875, 0.75, 0.125, 0, 0$，硬标签 1、1、1、0、0；
  - $0.9^3 = 0.729$，$0.9^{12} = 0.2824$（显示约 0.282）。
- rlvr（Task 8）：RLHF（PPO）4 个模型 · 2 个训练，RLVR（PPO）3 · 2，RLVR（GRPO）2 · 1。
- rlvr（Task 9，`test_rlvr.py` 锁定）：8 个回答对 2 个（$\hat p = 0.25$）时，按总体标准差的优势是 $\sqrt 3 = 1.732$ 和 $-1/\sqrt 3 = -0.577$（闭式 $\sqrt{(1-\hat p)/\hat p}$ 和 `statistics.pstdev` 各算一次）；`grpo_advantages`（`torch.std`，除以 $G - 1$）给 1.620 和 −0.540，八个优势之和为 0。验证器的例子：`\frac{1}{2}`、0.5、1/2 相等，`-\frac{3}{4}` 等于 −0.75；`\sqrt{4}` 对 2 判 0 分（漏判）；两个答案框 3、4 对标准答案 4：`one_answer=False` 时 1 分（误判），默认 0 分。

Bradley-Terry（Task 5 的 pytest 锁定，`math` 和 `torch` 各算一次）：
- $\Delta = 0$：$\log 2 = 0.693147$；$\Delta = 1$：$\log(1 + e^{-1}) = 0.313262$；$\Delta = -1$：$\log(1 + e) = 1.313262$；
- 梯度大小 $\sigma(-1) = 0.268941$、$\sigma(1) = 0.731059$；
- $\binom{4}{2} = 6$，$\binom{9}{2} = 36$。

论文里的数字（全文 = 读了 arXiv HTML；摘要 = 只读了 arXiv 摘要）：
- InstructGPT（2203.02155，全文）：SFT 约 13k 个 prompt、RM 33k、PPO 31k（PPO 的全部来自 API 用户）；每个 prompt 排 $K$ = 4 到 9 个回答；同一个 prompt 的比较放进同一个 batch 元素，否则一个 epoch 后过拟合，而且每个回答只前向一次；只用 6B 的 RM，175B 的训练可能不稳定；RM 从去掉 unembedding 的 SFT 模型初始化；RL 前加偏置让示范回答平均分为 0；每个 token 对 SFT 模型的 KL 惩罚；value function 从 RM 初始化；PPO-ptx 混入预训练梯度，减轻在 SQuAD、DROP、HellaSwag、WMT 2015 法英翻译上的退步（alignment tax），不降低标注员的偏好评分；1.3B InstructGPT 胜过 175B GPT-3。页面上只写 SQuAD、HellaSwag（`DROP`、`WMT` 没登记）。
- CAI（2212.08073，全文）：SL 阶段用只训练过有用性的模型回答有害 prompt，按随机抽的原则反复批评、修改，在修改后的回答上微调预训练模型；SL 的目的是减少 RL 需要的探索和训练长度；RL 阶段把两个回答写成选择题让反馈模型按原则选；16 条原则、每个比较随机抽一条，集成让偏好模型更稳健；AI 的有害性标签和人工的有用性标签混合；不用思维链时软标签（归一化 log-prob）比硬标签好得多，用思维链时概率截到 40%–60%；目标是无害但不回避；摘要原话「The only human oversight is provided through a list of rules or principles」。
- RLAIF vs RLHF（2309.00267，全文）：标注模型 PaLM 2 Large，SFT 和 RM 都从 PaLM 2 XS 初始化；对 SFT 的胜率 摘要 71%（RLAIF）/ 73%（RLHF）、有用性对话 63% / 64%，差别不显著；无害率 88% / 76% / 64%（RLAIF / RLHF / SFT）；同样大小的标注模型对 SFT 68%（摘要任务）；位置偏差在小标注模型上更明显，两次推理交换顺序取平均；取「1」「2」两个 token 的 log-prob 做 softmax 当软标签，RM 用交叉熵训练；d-RLAIF 让 LLM 打 1–10 分，对 SFT 74% / 66%，和普通 RLAIF 持平或更好。
- 2603.03000（摘要）：「潜在价值」假说，线性模型里原则清单是投影算子；上限取决于表示对价值的编码、随模型能力增长；存在对抗性的原则清单。
- 2204.05862（摘要）：RL 的 reward 和 $\sqrt{D_\text{KL}}$ 大致成线性关系；每周用新数据迭代的在线训练。
- 1706.03741（摘要）：Atari 和 MuJoCo，只对不到 1% 的交互要人工反馈。
- 2402.04792（摘要）：在线 AI 反馈的直接对齐方法胜过离线 DPO 类方法和 RLHF。
- Generative Verifiers（2408.15240，摘要）：Best-of-N 在 GSM8K 上 73% → 93.4%，算法题 5% → 45.3%；胜过判别式、DPO 验证器和 LLM-as-a-Judge；随模型规模和测试时计算增长。
- GenRM（2410.12832，摘要）：零样本 LLM 评审在分布内比 Bradley-Terry RM 差 9%–36%；GenRM 分布内持平、分布外高 10%–45%。
- RM-R1（2505.02387，摘要）：先蒸馏推理链，再做 RLVR。2505.14674（摘要）：用 RL 训练先推理再打分的 RM，不需要推理示范。
- Rubrics as Rewards（2507.17746，摘要）：医学和科学两个领域，相对 Likert 打分的 LLM 评审基线在 HealthBench 上最多高 31%（GPQA-Diamond 7% 页面上不写，`GPQA` 没登记）。
- Rubric Anchors（2508.12790，摘要）：1 万多条细则；`Qwen-30B-A3B`；5000 多个样本，开放式评测 +5.2%，人文类尤其明显。
- 2605.12474（摘要）：医学和科学；弱评审的代理奖励提升不迁移；复合细则只满足一半、把隐含当成写出来、话题只沾边；强评审大幅减少但不消除；细则没写到的失败模式（事实、简洁）挡不住。
- 2610.30765（摘要和前沿 B5）：Qwen3 0.6B–14B 的 judge，创意写作，online DPO；GRPO 训的思考型 judge 静态准确率更高，SFT 训的只出答案的 judge 在 8 组里 7 组峰值和前五平均 Elo 更高；两种 judge 的训练目标和输出格式同时不同；以学出来的 32B 评估模型为准，换评审的补充实验没有定论。
- RewardBench（2403.13787，摘要）：chat、推理、安全三类的 prompt/chosen/rejected 三元组，含细微但可验证的差别。
- 2410.02197（摘要）：循环偏好上任何 Bradley-Terry RM 都相当于随机猜；偏好嵌入的一般偏好模型。
- Skywork-Reward（2410.18451，摘要）：8 万个偏好对；发表时 27B 模型在 RewardBench 排第一。
- 2211.14275（摘要）：GSM8K；纯结果监督的最终答案错误率相近、标签更少；推理正确要靠过程监督或模仿它的 RM；最好结果 16.8% → 12.7%（最终答案错误率）、14.0% → 3.4%（答案正确的解答里的推理错误率），都是相对此前的最好结果。
- Let's Verify Step by Step（2305.20050，全文）：正面 / 负面 / 中性三种步级标签，只标到第一个错误步骤；解答分是各步正确概率的乘积，乘积和 min、中性算正或负四种做法差别很小，乘积对步数多的解答略有偏差；挑当前 PRM 打高分但答案错的解答给人标（主动学习）；`PRM800K` 80 万个标签；MATH 测试集的代表性子集上 78%。
- Math-Shepherd（2312.08935，全文）：续写模型 `LLemma-7B`，$N = 8$；硬估计（有一次答对就算对）、软估计（答对的比例）；Mistral-7B 逐步 PPO：GSM8K 77.9% → 84.1%，MATH 28.6% → 33.0%。
- 2501.07301（摘要）：蒙特卡洛估计合成的数据不如 LLM 评审和人工；Best-of-N 评测的三种偏差（答案对过程错、PRM 容忍它们、最低分集中在最后一步）；共识过滤。「只保留两种方法一致的样本」是对 consensus filtering 的转述，事实核对时对一下正文。
- PRIME（2502.01456，摘要）：只用 rollouts 和结果标签在线更新隐式 PRM；`Qwen2.5-Math-7B-Base` 起步，相对 SFT 模型平均 +15.1%。
- 2609.36641（摘要和前沿 B19）：生成式 PRM 先写推理再给步级和结果标签，只按结果判对给奖励；3200 条结果标注的轨迹，ProcessBench 85.2 F1，仍低于 o1-mini。
- ProcessBench（2412.06559，摘要）：3400 个用例（一题一条解答），以竞赛和奥赛级为主，也有 400 条来自 GSM8K；找最早出错的步骤或判断全对。
- DeepSeek-R1（2501.12948，全文）：R1-Zero 用规则奖励（答案框里的结果、LeetCode 题的编译器和测试用例）加格式奖励（`<think>` 标签），不用神经网络的结果或过程 RM，因为大规模 RL 里可能被 hack（原文 "may suffer from reward hacking"）、重训费资源；「不成功的尝试」一节：步骤难定义、步级对错难判断（模型自动标注不好、人工无法扩展）、模型打分的 PRM 难免被 hack；PRM 适合重排前 N 个回答或引导搜索，但在他们的大规模 RL 里收益不抵计算开销。
- Tülu 3（2411.15124，全文）：RLVR 这个名字出自这篇；奖励 $v(x, y) = \alpha$（答对）或 0，$\alpha = 10$；目标是 $\mathbb{E}[v] - \beta\,\mathbb{D}_\text{KL}$，用 PPO 训练；value model 从一个通用的 RM（在 UltraFeedback 上训练）初始化，效果最好；「Do Not Use the Scores from RM」：只用可验证奖励比再加 RM 的分数好，后者更嘈杂；数据（Table 22）GSM8K 7,473、MATH 7,500、可验证的指令 14,973，共 29,946，数学两项都是「Exact match against extracted answer」；KL 惩罚调低、KL 变大时平均成绩往往下降；附录 B.4：几次「higher KL」的 IFEval 训练出现过度优化，回答只有「timberlike, unconnectedly」两个关键词，或者把「craspedodromous」重复 25 遍。
- Spurious Rewards（2506.10947，摘要）：Qwen2.5-Math-7B 用 GRPO，随机奖励让 MATH-500 提高 21.4 个百分点，真实奖励 29.1；原因是 GRPO 的 clip 项带来的偏差，放大预训练里已有的行为；「code reasoning」（用代码推理、不执行）的频率从 65% 升到 90% 以上；对 Qwen 有效的假奖励在 Llama3、OLMo2 等模型族上往往没有提升。
- 2504.13837（摘要）：$k$ 小时 RLVR 模型更好，$k$ 大时基础模型的 pass@k 更高；六种 RLVR 算法表现相近；蒸馏能带来新的推理模式。2506.14245（摘要）：CoT-Pass@K 同时检查最终答案和推理过程，结论是 RLVR 能扩展推理边界。2610.39295（摘要，单作者）：在它的模型假设下证明，提高 pass@1 的更新会降低某些题的成功率，代价落到最难的题上时 pass@k 出现交叉。2606.15455（摘要）：把多样性坍缩看成过度训练。页面上只用作一段指向，不展开。
- 2503.01491（摘要）：长思维链上 PPO 失败的原因是 value 的初始化偏差和奖励信号衰减；VC-PPO 预训练 value model、actor 和 critic 的 GAE 解耦。
- 2608.02181（摘要）：critic 从标量回归改成离散取值上的分类（HL-Gauss）；数学推理、带工具的数学、Search-R1 三类任务，Qwen2.5 和 Qwen3，都超过 PPO 和 DAPO 基线。
- 2503.23829（摘要）：医学、化学、心理学、经济学、教育；有专家写的参考答案时，不同 LLM 的二值判断高度一致；用生成式打分给软奖励；7B 的跨领域生成式 RM。
- 2610.19525（摘要）：公开的 RLVR 检查点约束满足率更高、回答质量更低；加一项经过校准的似然奖励（用冻结的 reference 模型算，不需要评审模型）；1.7B 到 8B，IFBench 的约束满足率提高，质量接近或高于 RL 之前。方法名 `CALIF` 页面上不写（没登记）。
- 2611.21538（摘要）：授权策略、124,416 个情形，过程级的真实奖励可以精确计算；验证器按 7 种方式变差；乐观的验证器被「凑内容」钻空子，代理分数到 0.940，真实忠实度在 96 个留出的情形上从 0.731 降到 0.667；只看结果的验证器饱和、不再教东西。
- 2612.10167（摘要）：纯文本算术，验证器把带标记词（如 python）的错答也判对；准确率相同的模型在同一个验证器下 0% 对 100% 的运行崩溃；组内相对的 RLVR 把误判变成训练早期的拐点；前几步 RL 更新能预测崩溃，静态检查不能。
- 2612.20932（摘要）：会不会被钻取决于验证器接受错答的频率相对于 policy 解出题的频率；训练前比较两者的静态筛查；用在少量标注上训练一次的探针监控（方法名 `AWE` 页面上不写）；同一套单元测试在能解的题上不被钻、在其余题上被钻。
- DAPO（2503.14476）：一组全对或全错时过滤掉、补采（dynamic sampling），页面上只用这一点，和 ppo-dpo-grpo 页的说法一致。
- MATH 数据集（glossary 的 desc）：12500 道竞赛题，答案写在 `\boxed{}` 里；MATH-500 是 2305.20050 的 500 道子集。12500 这个数是记忆，事实核对时对一下 Hendrycks et al. 2021。


## Global Constraints

- **端口：** 绝不使用、也不探测 4321 端口（本机另有一个无关的服务）。
  - E2E 只用这一种方式运行：`env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`。只跑某个文件时在后面加路径，例如 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/rlhf-rlaif.spec.ts`。
  - E2E 测的是 `dist/`，改了代码或内容要先 `npm run build`。
  - 跑完用 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 确认没有输出，也就是没有残留进程。
  - 不加 `--host`，不绑定 `0.0.0.0`：所有本地服务只监听本机。
- **每个任务的检查顺序：** `npm run typecheck` → `npx vitest run` → `npm run test:py` → `npm run build` → E2E 全量。每一步的预期输出写在任务里。每个任务结束时都跑 E2E 全量，只加单元测试的任务也一样：它的数字应该不变。本地 E2E 全量大约 40 秒，CI 大约慢一倍。
- **依赖：** 不新增任何 npm 或 Python 依赖。万一要改 npm 依赖，用 `npx -y npm@11.21.3 install …`（CI 的 Node 24 自带 npm 11.21.3）。
- **Python：** 用 `npm run test:py`，有 `.venv/` 就用里面的 Python。不要往全局 Python 里 `pip install`。
  - 做「确认测试抓得住典型的错误」那几步时，如果结果和预期对不上，先执行 `find solutions -name __pycache__ -prune -exec rm -rf {} +` 再跑：同一秒内改了文件、文件大小又没变时，Python 会用旧的 `.pyc`。
- **import 路径：**
  - `src/lib/**` 和 `src/components/viz/**` 用相对路径（`../../lib/feedback-flow`），因为 Vitest 没有 `@/` 别名；
  - MDX 和 `.astro` 用 `@/`；
  - 解法的测试按文件名 import 同目录的解法（`from reward_models import bt_loss`）。
- **内容规则：**
  - 界面和正文用中文，技术术语保留英文。只用公开资料，网站对整个互联网公开。使用包容性用语。
  - 头部：`reviewed: false`、`updated: 2026-12-15`；不用 YAML 锚点和 `<<:` 合并键。
  - `related` 只能指向已经存在的知识点，而且必须双向：A 列了 B，B 也要列 A。构建检查（4c 起），`samples.spec.ts` 也查。每个任务结束时都要双向成立。
  - 正文的二级标题只有 `## 直觉`、`## 图示`、`## 推导`、`## 手撕`，按这个顺序。图示和手撕可以没有，直觉和推导必须有。「面试追问」和「论文」由页面自动生成。
  - 题目 `id` 用 kebab-case、全站唯一，前缀：`rlhf-`、`rm-`、`prm-`、`rlvr-`。
  - 题目 `type` ∈ 概念 / 对比 / 计算 / 开放 / 手撕。答案是 Markdown + KaTeX。正文和答案都**不用表格**，用列表。
  - 每个知识点至少一张图（spec §1）。「对比」题只写本页图示里真的画出来的对比：每道对比题都会出现「↑ 回看图示对比」。
  - 论文的 `year` 用 arXiv 编号的年份（`2603.03000` 是 2026）。
  - 2026 年 6 月以后的论文，事实只能来自 `.superpowers/sdd/phase2-batch2-frontier.md` 或 arXiv 摘要。只在一个设置里测过的结论，写明设置（「在 X 上」）。本计划里的内容已经按这个要求写好，照抄即可，不要自行增补数字。
  - 全大写缩写（至少两个大写字母）必须已经登记在 `src/data/glossary.ts`，否则构建失败。
    - 代码、公式、链接地址、MDX 组件的属性里的不算；头部的 `title`、`summary`、`keyPoints`、`stats` 的 label 和题目都要算。glossary 自己的 `desc` 构建不查，按正文的规则写。
    - 本计划新登记的只有 `RLAIF`、`CAI`、`AI`、`SL`、`RM`、`PRM`、`ORM`、`PRIME`、`MATH`、`RLVR`。
    - 正文里不要写 Design decision 10 列出的那些没登记的词。
  - 措辞（4a 终审）：
    - 乘一个小于 1 的数写「乘上 x」，不写「缩小 x 倍」；
    - 引用别的页面写「〈页面标题〉那一页」，引用本页写「本页「〈节名〉」一节」，不写「下一题」，也不用「一节」指别的页面；
    - 正文里的数学符号放进 `$…$`，代码标识符放进反引号（`bt_loss`、`last_boxed`）。
  - 引用的页面标题要和页面头部的 `title` 完全一致：「PPO、DPO 与 GRPO」「RLHF 流程、RLAIF 与 Constitutional AI」「奖励模型：Bradley-Terry、生成式 RM 与 rubric 奖励」「PRM vs ORM」「RLVR：可验证奖励的 RL」。
  - 手机上的行内代码：正文里不要写很长的行内代码。`smoke.spec.ts` 在 390 宽下检查每一页有没有横向溢出，Task 1 起还在 1280 宽下检查维度表。
  - MDX 里组件属性不能出现 `>`（例如 `=>`、`->`）。Compare 的单元格不要以 `+ ` 开头，每格大约 14 个汉字以内。正文里公式以外不要写 `{`、`}`（`\boxed{}` 放进反引号）。
  - 任何题目和答案都不能包含 `repeat_interleave`。
- **图：**
  - 颜色只用 `src/styles/tokens.css` 的变量。文字只用 `--text`、`--text-2`、`--accent`、`--warn-text`、`--on-accent`（主色方块上的字，通用规则已经处理）；新的文字和背景组合加进 `PAIRS`（Task 4 加一条）。
  - CSS 只追加到 `src/styles/viz.css` 末尾，不改已有规则。类名前缀：`fbf__`（Task 2）、`rmp__`（Task 4）、`sts__`（Task 6）；Task 8 在 TrainLoop 一节之后的末尾追加 `tl__box--rule`、`tl__tag--rule` 两条，前缀沿用 `tl__`。
  - 组件单元测试用 `renderToStaticMarkup`。E2E 只用 `toHaveText` / `toContainText` / 计数 / 属性 / 计算样式断言，不比较 HTML。
  - 每张图都要在 1280×800 和 390×844 下、亮色和暗色主题下各看一遍（Task 3、5、7、9 的「人工看一遍」）。
  - Compare 箭头上的 `from` 文字只有 58px 宽，写 6 个汉字以内（或两短行）。
- **修改已有文件：** 每处修改都写成「原文 / 改成」两个代码块。
  - 原文在文件里恰好出现一次，可能只是一行里的一段（例如 README 的长段落）。
  - 代码块末尾的换行只是排版，不算在原文里。
  - 用编辑工具做精确替换，不要凭印象重写整段。
  - 「末尾追加（前面空一行）」是在文件末尾先加一个空行，再加代码块的内容和一个换行。
- **网址：** 线上地址是 `/llm-knowledge/<module>/<id>/`，本地 preview 的 base 是 `/`。E2E 里写相对路径（`alignment-rl/rlhf-rlaif/`）。
- **分支与提交：** 在 `plan-5a-reward-signals` 分支上工作，每个任务一个提交，提交信息逐字使用任务里给的。git 的用户名和 noreply 邮箱已经配好，不要改 git config。不要 push、不要合并，由控制方合并和部署。

---

## File Structure

| 文件 | 职责 | 任务 |
|---|---|---|
| `tests/e2e/smoke.spec.ts`（改） | 电脑上维度表不能横向滚动 | 1 |
| `src/content/topics/alignment-rl/ppo-dpo-grpo.mdx`（改） | 维度表改短；指向新页的句子和 `related`；`align-choose-method` 的修正 | 1、3、5、9 |
| `docs/superpowers/specs/2026-12-14-llm-interview-review-site-design.md`（改） | 模块 12 清单补「RLVR」 | 1 |
| `src/lib/feedback-flow.ts`、`src/components/viz/FeedbackFlow.tsx`、`tests/unit/feedback-flow.test.tsx`（新） | rlhf-rlaif 的 Compare 面板 | 2 |
| `src/styles/viz.css`（末尾追加） | `fbf__`、`rmp__`、`sts__` 各一节，`tl__box--rule` 两条 | 2、4、6、8 |
| `src/content/topics/alignment-rl/rlhf-rlaif.mdx`（新，Task 5、9 改） | 知识点内容 | 3、5、9 |
| `src/lib/rm-panel.ts`、`src/components/viz/RmPanel.tsx`、`tests/unit/rm-panel.test.tsx`（新） | reward-models 的 Compare 面板 | 4 |
| `tests/unit/contrast.test.ts`（改） | `PAIRS` 加 `--warn-text` / `--surface-2` | 4 |
| `solutions/alignment-rl/reward_models.py` + `test_reward_models.py`（新） | 打分头、Bradley-Terry loss、排序、rubric | 5 |
| `src/content/topics/alignment-rl/reward-models.mdx`（新，Task 7、9 改） | 知识点内容 | 5、7、9 |
| `src/lib/step-scores.ts`、`src/components/viz/StepScores.tsx`、`tests/unit/step-scores.test.tsx`（新） | prm-orm 的 Compare 面板 | 6 |
| `solutions/alignment-rl/prm_orm.py` + `test_prm_orm.py`（新） | 蒙特卡洛步级标签、聚合、第一个错误 | 7 |
| `src/content/topics/alignment-rl/prm-orm.mdx`（新，Task 9 改） | 知识点内容 | 7、9 |
| `src/lib/alignment.ts`、`src/components/viz/TrainLoop.tsx`、`tests/unit/train-loop.test.tsx`（改） | `rule` 用法和 `rlvr-ppo`、`rlvr-grpo` | 8 |
| `solutions/alignment-rl/rlvr.py` + `test_rlvr.py`（新） | 数学题的规则验证器 | 9 |
| `src/content/topics/alignment-rl/rlvr.mdx`（新） | 知识点内容 | 9 |
| `src/data/glossary.ts`（改） | 新缩写和 topic | 3、5、7、9 |
| `tests/e2e/rlhf-rlaif.spec.ts`、`reward-models.spec.ts`、`prm-orm.spec.ts`、`rlvr.spec.ts`（新） | 每个新知识点的 E2E | 3、5、7、9 |
| `README.md`（改） | 维度表规则、图组件、联动 key、现有的解法 | 1、2、3、4、5、6、7、8、9 |


## 预期的数字

每个任务结束时（在 b4b8486 的副本上按本计划逐个任务演练过，Task 9 后的全量 E2E 是 `339 passed`、`11 skipped`，约 40 秒）：

| 任务结束后 | Vitest | pytest | 页面 | E2E passed / skipped | 增量从哪来 |
|---|---|---|---|---|---|
| 开始前（b4b8486） | 333 | 115 | 24 | 291 / 11 | — |
| Task 1 | 333 | 115 | 24 | 291 / 11 | 溢出检查写在 smoke 已有的测试里，不加测试 |
| Task 2 | 338 | 115 | 24 | 291 / 11 | `feedback-flow.test.tsx` 5 个 |
| Task 3 | 338 | 115 | 25 | 303 / 11 | `rlhf-rlaif.spec.ts` 5 个 × 2 个项目 + samples 2 个 |
| Task 4 | 346 | 115 | 25 | 303 / 11 | `rm-panel.test.tsx` 6 个 + `PAIRS` 一条（两套主题各 1 个） |
| Task 5 | 346 | 122 | 26 | 315 / 11 | `test_reward_models.py` 7 个；E2E 同 Task 3 |
| Task 6 | 351 | 122 | 26 | 315 / 11 | `step-scores.test.tsx` 5 个 |
| Task 7 | 351 | 127 | 27 | 327 / 11 | `test_prm_orm.py` 5 个；E2E 同 Task 3 |
| Task 8 | 353 | 127 | 27 | 327 / 11 | `train-loop.test.tsx` 多 2 个 |
| Task 9 | 353 | 134 | 28 | 339 / 11 | `test_rlvr.py` 7 个；E2E 同 Task 3 |

skipped 一直是 11：新的 spec 不写只在一个项目里跑的 `test.skip`（Design decision 14）。

**站点级的数字（Task 9 后）：**
- 题库 102 道：概念 38、对比 18、计算 19、开放 14、手撕 13。5a 加了 20 道：rlhf-rlaif 5、reward-models 6、prm-orm 4、rlvr 5；手撕题只有 `rm-bt-impl` 和 `rlvr-verifier-impl` 两道。
- 首页卡片：对齐与 RL「5 个知识点 · 27 题」（ppo-dpo-grpo 原有 7 道）；手撕代码「15 个知识点 · 18 题」（coding 模块自己的题，加上其他模块里有手撕题或「手撕」一节的知识点的手撕题。5a 里 reward-models、prm-orm、rlvr 有「手撕」一节，知识点数加 3；其中 reward-models 和 rlvr 有手撕题，题数加 2；rlhf-rlaif 没有手撕）；Transformer 不变，「11 个知识点 · 56 题」。
- E2E 里的这些数字由 `tests/e2e/content.ts` 在测试时读 `src/content` 算出，不用手改测试；Task 9 的 Step 12、13 用 `grep` 和首页各核对一次。


---

### Task 1: 地基：电脑上维度表不能横向滚动；ppo-dpo-grpo 的维度表改短；spec 补「RLVR」

**推荐模型：** cheap（四处小改动，照抄）

**Files:**
- Modify: `tests/e2e/smoke.spec.ts`、`src/content/topics/alignment-rl/ppo-dpo-grpo.mdx`、`docs/superpowers/specs/2026-12-14-llm-interview-review-site-design.md`、`README.md`

**Interfaces:**
- Consumes：`smoke.spec.ts` 逐页打开所有页面；mobile 项目已经检查 `documentElement` 的横向溢出。Compare 的维度表包在 `.cmp__table-wrap` 里，溢出时它自己横向滚动。
- Produces：desktop 项目里，任何一页的 `.cmp__table-wrap` 的 `scrollWidth - clientWidth` 超过 1px，`every page renders without errors` 就失败，信息是 `<path> 维度表横向溢出 <n>px`。之后每个任务写维度表都要过这条检查。

- [ ] **Step 1: 写失败的检查**

`tests/e2e/smoke.spec.ts`：

原文：

```ts
      expect(overflow, `${path} 横向溢出 ${overflow}px`).toBeLessThanOrEqual(1);
    }
```

改成：

```ts
      expect(overflow, `${path} 横向溢出 ${overflow}px`).toBeLessThanOrEqual(1);
    } else {
      // 电脑上 Compare 的维度表不能横向滚动：单元格写短，细节写进表下的图注
      const wide = await page.$$eval('.cmp__table-wrap', (els) => els.map((el) => el.scrollWidth - el.clientWidth));
      for (const w of wide) expect(w, `${path} 维度表横向溢出 ${w}px`).toBeLessThanOrEqual(1);
    }
```

- [ ] **Step 2: 跑 smoke，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/smoke.spec.ts`
Expected：`24 page(s) built`；`1 failed`、`1 passed`。失败的是 `[desktop]`，信息里有 `/alignment-rl/ppo-dpo-grpo/ 维度表横向溢出 190px`（演练时是 190；字体渲染不同时可能差几个像素，只要是 ppo-dpo-grpo 这一页就对）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 3: 把 ppo-dpo-grpo 的维度表改短，细节挪进图注**

`src/content/topics/alignment-rl/ppo-dpo-grpo.mdx`，维度表的三行：

原文：

```mdx
    { name: 'PPO', cells: ['4（2）', 'reward model，冻结', '要训练，常用 reward model 初始化', '在线采样', 'GAE 算出的逐 token $\\hat A_t$'] },
    { name: 'GRPO', cells: ['3（1），规则打分时 2', 'reward model 或规则', '不需要', '在线，每题采样 $G$ 个', '组内标准化 $(r_i - \\bar r)/\\sigma$'] },
    { name: 'DPO', cells: ['2（1）', '不需要，隐式', '不需要', '离线偏好对', '两个隐式 reward $\\beta\\log\\frac{\\pi_\\theta}{\\pi_\\text{ref}}$ 之差'] },
```

改成：

```mdx
    { name: 'PPO', cells: ['4（2）', 'reward model', '要训练', '在线采样', '逐 token 的 $\\hat A_t$'] },
    { name: 'GRPO', cells: ['3（1），规则时 2', 'reward model 或规则', '不需要', '在线，每题 $G$ 个', '组内标准化'] },
    { name: 'DPO', cells: ['2（1）', '隐式', '不需要', '离线偏好对', '隐式 reward 之差'] },
```

同一个文件，图注（原文是图注第一段的最后一句；改成在它后面空一行，加第二段）：

原文：

```mdx
三个面板里的同一个模型和表格里对应的列会一起高亮。
```

改成：

```mdx
三个面板里的同一个模型和表格里对应的列会一起高亮。

表格的细节：PPO 的 value model 常用 reward model 初始化，优势 $\hat A_t$ 由 GAE 算出；GRPO 的优势是组内标准化的 $(r_i - \bar r)/\sigma$，用规则打分时不需要 reward model；DPO 的学习信号是 chosen 和 rejected 两个隐式 reward $\beta\log\frac{\pi_\theta}{\pi_\text{ref}}$ 之差。
```

- [ ] **Step 4: 跑 smoke 和 ppo-dpo-grpo 的 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/smoke.spec.ts tests/e2e/ppo-dpo-grpo.spec.ts`
Expected：`24 page(s) built`；`11 passed`、`1 skipped`（ppo-dpo-grpo 的「on mobile the three panels stack」在 desktop 上本来就跳过）。

- [ ] **Step 5: spec 的模块 12 清单补「RLVR」（D20）**

`docs/superpowers/specs/2026-12-14-llm-interview-review-site-design.md`：

原文：

```markdown
| 对齐与 RL | RLHF、Bradley-Terry RM、
```

改成：

```markdown
| 对齐与 RL | RLHF、RLVR（可验证奖励）、Bradley-Terry RM、
```

- [ ] **Step 6: README**

`README.md`，「写一个知识点」的第 6 条：

原文：

```markdown
有「图示」一节时，对比题下方会自动出现「↑ 回看图示对比」。
```

改成：

```markdown
有「图示」一节时，对比题下方会自动出现「↑ 回看图示对比」。维度表的单元格要写短（每格大约 14 个汉字以内），细节写进表下的图注：`smoke.spec.ts` 在 1280 宽下逐页检查，维度表横向滚动就失败。
```

- [ ] **Step 7: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  333 passed (333)`；pytest `115 passed`；`24 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`291 passed`、`11 skipped`（和开始前一样：新检查写在已有的测试里）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 8: 人工看一遍**

`npm run preview`，打开 `http://localhost:4399/alignment-rl/ppo-dpo-grpo/`：1280 宽下维度表不出现横向滚动条，五列都能看全；图注有两段，第二段的三个公式正常渲染；390 宽下维度表在自己的框里横向滚动，页面本身不滚动。看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 9: 提交**

```bash
git add tests/e2e/smoke.spec.ts src/content/topics/alignment-rl/ppo-dpo-grpo.mdx docs/superpowers/specs/2026-12-14-llm-interview-review-site-design.md README.md
git commit -m "test: dimension tables must not scroll on desktop; shorten the ppo-dpo-grpo table; add RLVR to the module 12 list"
```


---

### Task 2: rlhf-rlaif 的图（`FeedbackFlow`）

**推荐模型：** cheap（数据、组件、测试都给全了，照抄）

**Files:**
- Create: `src/lib/feedback-flow.ts`、`src/components/viz/FeedbackFlow.tsx`、`tests/unit/feedback-flow.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加）、`README.md`

**Interfaces:**
- Consumes：图元 `Board`（`framed={false}`）、`Block`（`tone`、`hl`、`label`、`className`）、`Arrow`（`tone`）。
- Produces：
  - `FeedbackKind = 'rlhf' | 'rlaif' | 'cai'`、`FEEDBACK_NAME`、`FLOWS: Record<FeedbackKind, FeedbackFlowSpec>`；`FlowRow { role: 'start' | 'sample' | 'label' | 'rm' | 'rl'; text; tone: 'muted' | 'accent' | 'latent'; hl?: 'label' | 'sl' }`；几何 `FF`、`rowY(i)`、`FF_H`、`SIDE`。
  - 组件 `<FeedbackFlow kind="rlhf|rlaif|cai" />`，外层 `div.fbf[data-fbf]`。每行是 `g.fbf__row.fbf__row--<tone>[data-role]`，方块的类是 `fbf__box fbf__box--<role>`；第 3 行 `data-hl="label"`，CAI 第 1 行 `data-hl="sl"`。CAI 多一个 `g.fbf__side`（原则清单）。读数是 `p.fbf__val` 里的两个 `span`，值在 `b[data-v="labeler"]`、`b[data-v="human"]`。
  - Task 3 的页面和 E2E 用到这些类名和文字。

- [ ] **Step 1: 写失败的单元测试**

`tests/unit/feedback-flow.test.tsx`（新建）：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import FeedbackFlow from '../../src/components/viz/FeedbackFlow';
import { FF, FF_H, FLOWS, rowY, SIDE } from '../../src/lib/feedback-flow';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('FLOWS', () => {
  it('the three flows share rows 2, 4 and 5; only the labeler row and the CAI start row differ', () => {
    const roles = ['start', 'sample', 'label', 'rm', 'rl'];
    for (const f of Object.values(FLOWS)) expect(f.rows.map((r) => r.role)).toEqual(roles);
    for (const i of [1, 3, 4]) {
      expect(new Set(Object.values(FLOWS).map((f) => f.rows[i].text)).size).toBe(1);
      for (const f of Object.values(FLOWS)) expect(f.rows[i].tone).toBe('muted');
    }
    expect(Object.values(FLOWS).map((f) => f.rows[2].text)).toEqual(['人来判断哪个更好', 'LLM 判断哪个更好', 'LLM 按原则判断']);
    for (const f of Object.values(FLOWS)) expect(f.rows[2]).toMatchObject({ tone: 'accent', hl: 'label' });
    expect(FLOWS.rlhf.rows[0].text).toBe(FLOWS.rlaif.rows[0].text);
    expect(FLOWS.cai.rows[0]).toMatchObject({ tone: 'latent', hl: 'sl' });
  });
  it('the rows stack inside the board, and the principles box sits to the right of the rows it points at', () => {
    for (let i = 1; i < 5; i++) expect(rowY(i)).toBe(rowY(i - 1) + FF.ROW_H + FF.GAP);
    expect(rowY(4) + FF.ROW_H).toBeLessThan(FF_H);
    expect(FF.SIDE_X).toBeGreaterThan(FF.BOX_X + FF.BOX_W + 10);
    expect(FF.SIDE_X + FF.SIDE_W).toBeLessThanOrEqual(FF.W);
    expect(SIDE.y + SIDE.h).toBe(rowY(2) + FF.ROW_H);
  });
});

describe('FeedbackFlow', () => {
  it('RLHF: five boxes, humans label the pair, no principles box', () => {
    const out = renderToStaticMarkup(<FeedbackFlow kind="rlhf" />);
    expect(out).toContain('<div class="fbf" data-fbf="rlhf">');
    expect(count(out, /class="viz-block viz-tone-/g)).toBe(5);
    expect(count(out, /<g class="viz-arrow /g)).toBe(4);
    expect(out).toContain('class="viz-block viz-tone-accent fbf__box fbf__box--label" data-hl="label"');
    expect(out).not.toContain('fbf__side');
    expect(out).not.toContain('data-hl="sl"');
    expect(out).toContain('<span>偏好标签：<b data-v="labeler">人</b></span><span>人工：<b data-v="human">每一对都要标</b></span>');
  });
  it('RLAIF: the same flow, but an LLM labels the pair', () => {
    const out = renderToStaticMarkup(<FeedbackFlow kind="rlaif" />);
    expect(out).toContain('>LLM 判断哪个更好</text>');
    expect(out).toContain('<b data-v="labeler">LLM</b>');
    expect(out).not.toContain('fbf__side');
  });
  it('CAI: starts from the critique-and-revise SFT model, and a principles box feeds rows 1 and 3', () => {
    const out = renderToStaticMarkup(<FeedbackFlow kind="cai" />);
    expect(out).toContain('class="viz-block viz-tone-muted fbf__box fbf__box--start" data-hl="sl"');
    expect(out).toContain('<g class="fbf__row fbf__row--latent" data-role="start">');
    expect(out).toContain('<g class="fbf__side">');
    expect(count(out, /<tspan /g)).toBe(4);
    expect(count(out, /<g class="viz-arrow viz-tone-accent"/g)).toBe(2);
    expect(out).toContain('<b data-v="human">有害性只写原则</b>');
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/feedback-flow.test.tsx`
Expected：失败，`Failed to resolve import`（组件和数据文件还不存在）。

- [ ] **Step 3: 实现数据和几何**

`src/lib/feedback-flow.ts`（新建）：

```ts
/**
 * rlhf-rlaif「图示」：RLHF、RLAIF、CAI 三条流程。五行由上往下对齐：RL 的起点、采两个回答、谁来比较、训练偏好模型、RL。
 * 三个面板只有两处不同：第 3 行（偏好标签从哪来，三个面板都上主色），以及 CAI 的第 1 行（先做一轮按原则批评、修改的 SFT）。
 */

export type FeedbackKind = 'rlhf' | 'rlaif' | 'cai';

export const FEEDBACK_NAME: Record<FeedbackKind, string> = { rlhf: 'RLHF', rlaif: 'RLAIF', cai: 'CAI' };

export type FlowRole = 'start' | 'sample' | 'label' | 'rm' | 'rl';

export interface FlowRow {
  role: FlowRole;
  text: string;
  tone: 'muted' | 'accent' | 'latent';
  /** 联动 key：label 是第 3 行，sl 是 CAI 的第 1 行 */
  hl?: 'label' | 'sl';
}

export interface FeedbackFlowSpec {
  rows: FlowRow[];
  /** 右边有没有「原则清单」，箭头指向第 1 行和第 3 行 */
  constitution: boolean;
  /** 读数：偏好标签由谁给，人要做什么 */
  labeler: string;
  human: string;
}

const SAMPLE: FlowRow = { role: 'sample', text: '同一 prompt 采两个回答', tone: 'muted' };
const RM: FlowRow = { role: 'rm', text: '训练偏好模型（RM）', tone: 'muted' };
const RL: FlowRow = { role: 'rl', text: 'PPO：RM 分 − β·KL', tone: 'muted' };

export const FLOWS: Record<FeedbackKind, FeedbackFlowSpec> = {
  rlhf: {
    rows: [{ role: 'start', text: 'SFT 模型', tone: 'muted' }, SAMPLE, { role: 'label', text: '人来判断哪个更好', tone: 'accent', hl: 'label' }, RM, RL],
    constitution: false,
    labeler: '人',
    human: '每一对都要标',
  },
  rlaif: {
    rows: [{ role: 'start', text: 'SFT 模型', tone: 'muted' }, SAMPLE, { role: 'label', text: 'LLM 判断哪个更好', tone: 'accent', hl: 'label' }, RM, RL],
    constitution: false,
    labeler: 'LLM',
    human: '写标注提示词',
  },
  cai: {
    rows: [
      { role: 'start', text: 'SL：批评、修改后 SFT', tone: 'latent', hl: 'sl' },
      SAMPLE,
      { role: 'label', text: 'LLM 按原则判断', tone: 'accent', hl: 'label' },
      RM,
      RL,
    ],
    constitution: true,
    labeler: 'LLM + 原则',
    human: '有害性只写原则',
  },
};

/** 面板的几何（SVG 坐标，y 向下）：方块的 x、宽、行高、行距、上边距；右边「原则清单」的 x 和宽 */
export const FF = { W: 200, BOX_X: 2, BOX_W: 136, ROW_H: 22, GAP: 10, TOP: 4, SIDE_X: 154, SIDE_W: 42 } as const;

/** 第 i 行方块的顶边 y */
export const rowY = (i: number): number => FF.TOP + i * (FF.ROW_H + FF.GAP);

/** 五行的总高度 */
export const FF_H = rowY(4) + FF.ROW_H + FF.TOP;

/** 原则清单方块：从第 1 行的顶边到第 3 行的底边 */
export const SIDE = { y: rowY(0), h: rowY(2) + FF.ROW_H - rowY(0) } as const;
```

- [ ] **Step 4: 实现组件**

`src/components/viz/FeedbackFlow.tsx`（新建）：

```tsx
import { FEEDBACK_NAME, FF, FF_H, FLOWS, rowY, SIDE, type FeedbackKind } from '../../lib/feedback-flow';
import { Arrow } from './primitives/Arrow';
import { Block } from './primitives/Block';
import { Board } from './primitives/Board';

interface Props {
  kind: FeedbackKind;
}

const PRINCIPLES = ['原', '则', '清', '单'];

/**
 * rlhf-rlaif 页 Compare 面板（静态）：一条偏好反馈流程的五步，由上往下。
 * 「谁来比较」那一行上主色（data-hl="label"）；CAI 的起点先做一轮按原则批评、修改的 SFT（data-hl="sl"），右边的原则清单指向第 1 行和第 3 行。
 */
export default function FeedbackFlow({ kind }: Props) {
  const f = FLOWS[kind];
  const cx = FF.BOX_X + FF.BOX_W / 2;
  const right = FF.BOX_X + FF.BOX_W;
  return (
    <div className="fbf" data-fbf={kind}>
      <Board width={FF.W} height={FF_H} label={`${FEEDBACK_NAME[kind]}：偏好标签由${f.labeler}给出，${f.rows.map((r) => r.text).join('，')}`} framed={false}>
        {f.rows.map((r, i) => (
          <g key={r.role} className={`fbf__row fbf__row--${r.tone}`} data-role={r.role}>
            {i > 0 && <Arrow x1={cx} y1={rowY(i - 1) + FF.ROW_H} x2={cx} y2={rowY(i)} />}
            <Block
              x={FF.BOX_X}
              y={rowY(i)}
              w={FF.BOX_W}
              h={FF.ROW_H}
              tone={r.tone === 'accent' ? 'accent' : 'muted'}
              hl={r.hl}
              label={r.text}
              className={`fbf__box fbf__box--${r.role}`}
            />
          </g>
        ))}
        {f.constitution && (
          <g className="fbf__side">
            <rect x={FF.SIDE_X} y={SIDE.y} width={FF.SIDE_W} height={SIDE.h} rx={3} />
            <text x={FF.SIDE_X + FF.SIDE_W / 2} y={SIDE.y + SIDE.h / 2 - 18} textAnchor="middle">
              {PRINCIPLES.map((c, i) => (
                <tspan key={c} x={FF.SIDE_X + FF.SIDE_W / 2} dy={i === 0 ? 0 : 12}>
                  {c}
                </tspan>
              ))}
            </text>
            <Arrow x1={FF.SIDE_X} y1={rowY(0) + FF.ROW_H / 2} x2={right + 1} y2={rowY(0) + FF.ROW_H / 2} tone="accent" />
            <Arrow x1={FF.SIDE_X} y1={rowY(2) + FF.ROW_H / 2} x2={right + 1} y2={rowY(2) + FF.ROW_H / 2} tone="accent" />
          </g>
        )}
      </Board>
      <p className="fbf__val">
        <span>
          偏好标签：<b data-v="labeler">{f.labeler}</b>
        </span>
        <span>
          人工：<b data-v="human">{f.human}</b>
        </span>
      </p>
    </div>
  );
}
```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/feedback-flow.test.tsx`
Expected：`Tests  5 passed (5)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- FeedbackFlow（rlhf-rlaif 的 Compare 面板：偏好标签从哪来） ---------- */
.fbf .viz-svg { max-width: 260px; margin: 6px auto 8px; }
.viz-svg .fbf__box .viz-block__label { font-size: 10.5px; }
.fbf__row--latent .viz-block__rect { stroke: var(--viz-latent); stroke-width: 1.5; }
.fbf__side rect { fill: none; stroke: var(--accent); stroke-dasharray: 4 3; }
.viz-svg .fbf__side text { font-size: 10.5px; fill: var(--accent); font-weight: 600; }
.fbf__val { margin: 0; font-size: 0.75rem; line-height: 1.5; color: var(--text-2); }
.fbf__val span { display: block; }
.fbf__val b { color: var(--text); }
```

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处改动（原文在文件里恰好出现一次），跑 `npx vitest run tests/unit/feedback-flow.test.tsx`，看完改回去（文件还没提交，不能用 `git checkout` 恢复）：

1. 方块忘了写联动 key（`src/components/viz/FeedbackFlow.tsx`）：删掉 `              hl={r.hl}` 这一行。Expected：`2 failed | 3 passed`（RLHF 和 CAI 的组件测试）。
2. CAI 没有原则清单（`src/lib/feedback-flow.ts`）：把 `constitution: true,` 改成 `constitution: false,`。Expected：`1 failed | 4 passed`（CAI 的组件测试）。
3. 行距和几何对不上（`src/lib/feedback-flow.ts`）：把 `GAP: 10` 改成 `GAP: 8`，同时把 `(FF.ROW_H + FF.GAP)` 改成 `(FF.ROW_H + 10)`。Expected：`1 failed | 4 passed`（`the rows stack inside the board …`）。

恢复后再跑一次，`Tests  5 passed (5)`。

- [ ] **Step 8: README**

`README.md`，「各知识点的图」那一组，在 `TrainLoop` 之后加一条：

原文：

```markdown
  - `TrainLoop`（ppo-dpo-grpo 的 Compare 面板）：`<TrainLoop method="ppo|grpo|dpo" />`，四个模型各要训练、冻结还是不需要，数据在 `src/lib/alignment.ts`。
```

改成：

```markdown
  - `TrainLoop`（ppo-dpo-grpo 的 Compare 面板）：`<TrainLoop method="ppo|grpo|dpo" />`，四个模型各要训练、冻结还是不需要，数据在 `src/lib/alignment.ts`。
  - `FeedbackFlow`（rlhf-rlaif 的 Compare 面板，静态）：`<FeedbackFlow kind="rlhf|rlaif|cai" />`，一条偏好反馈流程的五步（RL 的起点、采两个回答、谁来比较、训练偏好模型、PPO），CAI 多一个指向第 1 步和第 3 步的原则清单，数据和几何在 `src/lib/feedback-flow.ts`。
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  338 passed (338)`；pytest `115 passed`；`24 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`291 passed`、`11 skipped`（还没有页面用这张图）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/feedback-flow.ts src/components/viz/FeedbackFlow.tsx tests/unit/feedback-flow.test.tsx src/styles/viz.css README.md
git commit -m "feat: FeedbackFlow panel for the RLHF, RLAIF and CAI pipelines"
```


---

### Task 3: rlhf-rlaif 知识点（图 + E2E）

**推荐模型：** standard（内容完整，照抄；要能核对 glossary 和 `related` 两边的改动）

**Files:**
- Create: `tests/e2e/rlhf-rlaif.spec.ts`、`src/content/topics/alignment-rl/rlhf-rlaif.mdx`
- Modify: `src/data/glossary.ts`、`src/content/topics/alignment-rl/ppo-dpo-grpo.mdx`（`related` 和一句指向）、`README.md`

**Interfaces:**
- Consumes：Task 2 的 `FeedbackFlow`（`@/components/viz/FeedbackFlow`）。
- Produces：
  - 页面 `/alignment-rl/rlhf-rlaif/`，章节是 直觉 / 图示 / 推导，没有手撕。
  - 5 道题：`rlhf-stages`（概念）、`rlhf-kl-ptx`（概念）、`rlhf-compare`（对比）、`rlhf-cai`（概念）、`rlhf-ai-labeler`（开放）。
  - 论文 9 篇。`related: [ppo-dpo-grpo]`，Task 5 加 reward-models，Task 9 加 rlvr。
  - glossary：`RLAIF`、`CAI`（topic rlhf-rlaif）、`AI`、`SL`、`RM`（没有 topic，Task 5 补）；`RLHF` 的 topic 改成 rlhf-rlaif。
  - ppo-dpo-grpo 的 `related` 变成 `[zero-fsdp, rlhf-rlaif]`，直觉一节多一句指向本页。

- [ ] **Step 1: 写失败的 E2E**

`tests/e2e/rlhf-rlaif.spec.ts`（新建）：

```ts
import { expect, test, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'alignment-rl/rlhf-rlaif/';
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

test('the three flows differ only in who labels the pair and where CAI starts', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(['RLHF', 'RLAIF', 'CAI']);
  for (const name of ['RLHF', 'RLAIF', 'CAI']) await expect(panel(page, name).locator('.fbf__box')).toHaveCount(5);
  await expect(page.locator('.fbf__box--label .viz-block__label')).toHaveText(['人来判断哪个更好', 'LLM 判断哪个更好', 'LLM 按原则判断']);
  await expect(page.locator('.fbf__box--start .viz-block__label')).toHaveText(['SFT 模型', 'SFT 模型', 'SL：批评、修改后 SFT']);
  await expect(page.locator('.fbf__box--rl .viz-block__label')).toHaveText(Array(3).fill('PPO：RM 分 − β·KL'));
  await expect(page.locator('.fbf__side')).toHaveCount(1);
  await expect(panel(page, 'CAI').locator('.fbf__side')).toHaveCount(1);
  await expect(page.locator('.fbf__val [data-v="labeler"]')).toHaveText(['人', 'LLM', 'LLM + 原则']);
});

test('pointing at the labeler row links the three panels and the first table column', async ({ page }, info) => {
  await page.goto(URL);
  await point(panel(page, 'RLHF').locator('.fbf__box--label'), info.project.name === 'mobile');
  await expect(page.locator('.cmp__panels [data-hl="label"][data-hl-on]')).toHaveCount(3);
  await expect(page.locator('figure.cmp th[data-hl-on]')).toHaveText('偏好标签从哪来');
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveText(['人比较两个回答', 'LLM 比较', 'LLM 按原则比较']);
});

test('pointing at the CAI start row links the RL-start column', async ({ page }, info) => {
  await page.goto(URL);
  await point(panel(page, 'CAI').locator('.fbf__box--start'), info.project.name === 'mobile');
  await expect(page.locator('.cmp__panels [data-hl-on]')).toHaveCount(1);
  await expect(page.locator('figure.cmp th[data-hl-on]')).toHaveText('RL 的起点');
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveCount(3);
});

test('the labeler row stays readable in dark mode, and the CAI start row keeps its purple border', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const label = panel(page, 'RLAIF').locator('.fbf__box--label .viz-block__label');
  expect(await label.evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--on-accent'));
  const start = panel(page, 'CAI').locator('.fbf__box--start .viz-block__rect');
  expect(await start.evaluate((el) => getComputedStyle(el).stroke)).toBe(await tokenColor(page, '--viz-latent'));
});

test('the panels sit in a row on desktop and stack on mobile, and the figures fit', async ({ page }, info) => {
  await page.goto(URL);
  const box = async (name: string) => (await panel(page, name).locator('.cmp__panel').boundingBox())!;
  const [rlhf, rlaif, cai] = [await box('RLHF'), await box('RLAIF'), await box('CAI')];
  if (info.project.name === 'mobile') {
    expect(rlaif.y).toBeGreaterThan(rlhf.y + rlhf.height - 1);
    expect(cai.y).toBeGreaterThan(rlaif.y + rlaif.height - 1);
    expect(Math.abs(cai.x - rlhf.x)).toBeLessThan(1);
  } else {
    expect(Math.abs(rlaif.y - rlhf.y)).toBeLessThan(1);
    expect(cai.x).toBeGreaterThan(rlaif.x + rlaif.width - 1);
  }
  await expect(panel(page, 'CAI').locator('.cmp__from')).toHaveText('再加原则清单');
  await expectFiguresFit(page);
});
```

- [ ] **Step 2: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/rlhf-rlaif.spec.ts`
Expected：`24 page(s) built`；页面还不存在，`10 failed`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 3: 登记缩写**

`src/data/glossary.ts`，`RLHF` 那一条：

原文：

```ts
      desc: '用人工偏好训练 reward model，再用强化学习让模型最大化 reward，同时用 KL 惩罚限制它偏离 SFT 模型。',
      topic: 'ppo-dpo-grpo',
    },
```

改成：

```ts
      desc: '用人工偏好训练 reward model，再用强化学习让模型最大化 reward，同时用 KL 惩罚限制它偏离 SFT 模型。',
      topic: 'rlhf-rlaif',
    },
    {
      term: 'RLAIF',
      full: 'Reinforcement Learning from AI Feedback',
      zh: '基于 AI 反馈的强化学习',
      desc: '偏好标签由一个 LLM 给出，其余和 RLHF 一样：用这些标签训练偏好模型，再用 RL 优化。',
      topic: 'rlhf-rlaif',
    },
    {
      term: 'CAI',
      full: 'Constitutional AI',
      zh: '宪法式 AI',
      desc: '先让模型按一份原则清单批评、修改自己的回答并做 SFT，再用按原则给出的 AI 偏好标签做 RLAIF；有害性不需要人工标签。',
      topic: 'rlhf-rlaif',
    },
    { term: 'AI', full: 'Artificial Intelligence', zh: '人工智能', desc: '人工智能。本站里多指充当标注者或评审的 LLM。' },
    { term: 'SL', full: 'Supervised Learning', zh: '监督学习', desc: '用带标签的数据训练。CAI 的第一阶段叫 SL-CAI：在模型按原则修改过的回答上做 SFT。' },
    {
      term: 'RM',
      full: 'Reward Model',
      zh: '奖励模型',
      desc: '给（prompt, 回答）打一个标量分的模型，一般在偏好对上训练；RL 阶段把它的分数当 reward。',
    },
```

`topic: 'rlhf-rlaif'` 要等 Step 4 的页面存在才能通过构建，所以 Step 3 和 Step 4 做完再构建。

- [ ] **Step 4: 写页面**

`src/content/topics/alignment-rl/rlhf-rlaif.mdx`（新建）：

```mdx
---
title: RLHF 流程、RLAIF 与 Constitutional AI
module: alignment-rl
order: 1
summary: RLHF 的三个阶段（SFT、训练 reward model、PPO）各用什么数据；RLAIF 把偏好标签换成 LLM 给的，Constitutional AI 再用一份原则清单代替有害性的人工标签
keyPoints:
  - InstructGPT 的 RLHF 分三步：约 13k 个 prompt 的人写示范做 SFT，33k 个 prompt 上的人工排序训练 6B 的 reward model，31k 个 prompt 上用 PPO 优化
  - 一个 prompt 排 $K$ 个回答（$K$ = 4 到 9）得到 $\binom{K}{2}$ 对比较；同一个 prompt 的比较放进同一个 batch 元素，打散了训练一个 epoch 就过拟合
  - RL 阶段每个 token 扣掉对 SFT 模型的 KL 惩罚，防止过度优化 reward model；PPO-ptx 再混入预训练数据的梯度，减轻在公开评测集上的退步（alignment tax）
  - RLAIF 只换掉偏好标签的来源：在 RLAIF 论文的摘要和有用性对话任务上，RLAIF 和 RLHF 对 SFT 的胜率接近（71% 对 73%、63% 对 64%）
  - Constitutional AI 分两段：先按原则批评、修改回答再做 SFT，再用按原则给出的 AI 偏好标签训练偏好模型做 RL；有害性不再需要人工标签
stats:
  - { value: "13k / 33k / 31k", label: "InstructGPT 的 SFT、reward model、PPO 三个阶段各用的 prompt 数" }
  - { value: "6 到 36", label: "InstructGPT 一个 prompt 排 4 到 9 个回答，得到的比较对数" }
  - { value: "16", label: "Constitutional AI 为有害性写的原则条数，每次比较随机抽一条" }
questions:
  - id: rlhf-stages
    type: 概念
    q: InstructGPT 的 RLHF 分哪三个阶段？每个阶段用什么数据、训练出什么模型？
    a: |
      三个阶段都从 prompt 出发，区别在于人要做什么（数字都是 InstructGPT 论文的设置）：

      1. **SFT**：标注员为约 13k 个 prompt 写示范回答，在上面做监督微调，得到 SFT 模型。
      2. **训练 reward model**：在 33k 个 prompt 上，每个 prompt 采样 $K$ 个回答（$K$ = 4 到 9），标注员把它们排序，一组排序拆成 $\binom{K}{2}$ 对比较。reward model 从 SFT 模型初始化、去掉最后的 unembedding 层，输出一个标量；loss 是每对比较 $-\log\sigma\big(r_\theta(x, y_w) - r_\theta(x, y_l)\big)$ 的平均，$y_w$ 是排在前面的回答。
      3. **PPO**：在 31k 个 prompt 上（全部来自 OpenAI 接口上的用户请求，这一步不需要人工标签）采样回答，reward model 打分，PPO 优化 policy，每个 token 扣掉对 SFT 模型的 KL 惩罚。

      追问要点：

      - **同一个 prompt 的比较为什么要放在一起**：$\binom{K}{2}$ 对比较彼此高度相关，打散后当成独立样本，模型一个 epoch 后就过拟合。放进同一个 batch 元素，每个回答只前向一次，而不是每对比较各前向一次，验证集上的准确率和 log loss 也好得多。
      - **reward model 多大**：InstructGPT 只用 6B 的 reward model。论文说 175B 的训练可能不稳定，也就不适合在 RL 时当 value function；PPO 的 value function 从 reward model 初始化。
      - **效果**：在 InstructGPT 自己的 prompt 分布上，标注员更喜欢 1.3B InstructGPT 的回答，而不是 175B GPT-3 的。
  - id: rlhf-kl-ptx
    type: 概念
    q: RLHF 的 RL 阶段为什么要加 KL 惩罚？PPO-ptx 又在解决什么问题？
    a: |
      InstructGPT 的 RL 目标：

      $$\text{objective}(\phi) = \mathbb{E}_{(x,y)\sim\pi_\phi^\text{RL}}\Big[r_\theta(x,y) - \beta\log\frac{\pi_\phi^\text{RL}(y\mid x)}{\pi^\text{SFT}(y\mid x)}\Big] + \gamma\,\mathbb{E}_{x\sim D_\text{pretrain}}\big[\log\pi_\phi^\text{RL}(x)\big]$$

      - **KL 项（系数 $\beta$）**：reward model 只在 SFT 模型的回答附近训练过，policy 走远之后，它的分数就不可靠了，policy 会找到 reward model 打高分、人并不喜欢的回答，这叫过度优化 reward model。KL 惩罚按 token 计算，把 policy 拉在 SFT 模型附近。
      - **预训练项（系数 $\gamma$）**：只做 PPO 时，模型在 SQuAD、HellaSwag 等公开评测集上的成绩会下降，论文称之为 alignment tax（对齐税）。PPO-ptx 在 PPO 的梯度里混入预训练数据上的语言模型梯度，在论文的评测里大幅减轻了这种退步，标注员的偏好评分没有下降。$\gamma = 0$ 就是普通的 PPO。

      追问：KL 也是「policy 走了多远」的度量。Anthropic 训练有用、无害助手的论文（2204.05862）在它的设置里发现，RL 阶段的 reward 和 $\sqrt{D_\text{KL}(\pi\,\|\,\pi_0)}$ 大致成线性关系，$\pi_0$ 是 RL 的初始模型。所以比较两次 RL 训练时，要看相同 KL 下的 reward，只看 reward 会偏向走得更远的那次。KL 怎么估计见「PPO、DPO 与 GRPO」那一页。
  - id: rlhf-compare
    type: 对比
    q: 对照本页「图示」，RLHF、RLAIF、Constitutional AI 三条流程哪几步一样、哪几步不一样？人工分别花在哪里？
    a: |
      采两个回答、训练偏好模型、PPO 这三步，三者一样。不同的只有两处：

      - **第 3 步，偏好标签从哪来**：RLHF 由人比较两个回答；RLAIF 换成一个现成的 LLM 来比较，人只写标注用的提示词和少量示例；CAI 也让 LLM 比较，但每次比较都附上一条从原则清单里随机抽的原则。
      - **第 1 步，RL 从哪个模型开始**：RLHF 和 RLAIF 从 SFT 模型开始。CAI 先做一轮 SL：让只训练过有用性的模型回答有害的 prompt，按原则批评、修改自己的回答，在修改后的回答上做 SFT，RL 从这个模型开始。

      人工的去向：RLHF 每一对都要人标；RLAIF 把标注换成写提示词；CAI 在有害性上只写原则，有用性的偏好标签仍是人工标的，论文把 AI 给的有害性标签和人工的有用性标签混在一起训练偏好模型。
  - id: rlhf-cai
    type: 概念
    q: Constitutional AI 的两个阶段分别做什么？为什么不直接按原则做 RL，而要先做一轮 SL？
    a: |
      1. **SL-CAI（批评、修改）**：用只训练过有用性的 RLHF 模型回答有害的 prompt，这些回答往往有害。让模型按一条原则批评自己的回答，再按批评修改；修改反复几轮，每轮随机抽一条原则。最后在修改后的回答上微调一个预训练模型。
      2. **RL-CAI（也就是 RLAIF）**：用 SL 阶段的模型对每个有害 prompt 生成两个回答，写成一道选择题，让反馈模型按一条原则选出更好的那个。论文为有害性写了 16 条原则，每个比较随机抽一条。这些 AI 标签和人工的有用性标签一起训练偏好模型，再从 SL 阶段的模型出发做 RL。

      为什么先做 SL：论文说，这一阶段的主要目的是先把模型回答的分布改到想要的方向上，减少第二阶段 RL 需要的探索和训练长度。

      几个细节：

      - **软标签**：不用思维链时，用反馈模型对两个选项的归一化 log-prob 当软标签，效果比 0/1 的硬标签好得多。用思维链时，模型往往在推理里直接写出选哪个，概率接近 0 或 1，论文把它截到 40% 到 60% 之间，否则 RL-CAI 模型会学出更极端的回答。
      - **原则的集成**：每次随机抽一条原则，训练出的偏好模型比所有标签都用同一条原则时稳健得多。
      - **目标是「无害但不回避」**：遇到有害请求时说明为什么拒绝，而不是一句话拒绝了事。论文摘要说「唯一的人工监督是一份规则或原则的清单」，指的是有害性这一侧。
  - id: rlhf-ai-labeler
    type: 开放
    q: 用 LLM 代替人来标偏好，要注意哪些偏差？RLAIF 为什么能起作用？
    a: |
      先看效果。RLAIF 论文（2309.00267）用 PaLM 2 Large 当标注模型，policy 和 reward model 都从 PaLM 2 最小的一档初始化。在这个设置里，RLAIF 和 RLHF 对 SFT 的胜率接近：摘要任务 71% 对 73%，有用性对话 63% 对 64%，差别不显著；无害对话的无害率 RLAIF 88%、RLHF 76%、SFT 64%。

      要注意的偏差和对应的做法：

      - **位置偏差**：交换两个回答的顺序后，模型仍然偏向同一个位置，标注模型越小越明显。做法是每对推理两次，第二次交换顺序，两次的结果取平均。
      - **标签太硬**：直接解析「第一个更好」只能得到 0 或 1。做法是取「1」「2」两个 token 的 log-prob 做 softmax，把得到的概率当软标签训练 reward model。CAI 用的也是软标签。
      - **规则没写到的地方**：标注模型按写下来的提示词或原则判断，没写到的地方由它自己的偏好决定。CAI 每次随机抽一条原则，减少单条原则带来的偏差。

      为什么能起作用：

      - **不只是大模型教小模型**：RLAIF 论文里，标注模型和 policy 一样大，甚至就是 policy 的初始 checkpoint 时，RLAIF 仍然胜过 SFT（摘要任务上同样大小的标注模型对 SFT 的胜率是 68%）。
      - **一种理论解释**：2603.03000 提出「潜在价值」假说：预训练已经把人的价值判断编码成表示空间里的方向，原则清单的作用是把这些方向投影出来。在它的线性模型下，RLAIF 的上限取决于表示把价值编码得多好，随模型能力增长；也存在能激活有害方向的对抗性原则。这是单篇论文在简化模型下的分析，不是实验结论。

      追问：可以连 reward model 也不训练。RLAIF 论文的 d-RLAIF 在 RL 时直接让 LLM 给每个回答打 1 到 10 分当 reward，在它的两个任务上和普通 RLAIF 持平或更好。
related: [ppo-dpo-grpo]
papers:
  - { title: "Deep reinforcement learning from human preferences", arxiv: "1706.03741", year: 2017 }
  - { title: "Fine-Tuning Language Models from Human Preferences", arxiv: "1909.08593", year: 2019 }
  - { title: "Learning to summarize from human feedback", arxiv: "2009.01325", year: 2020 }
  - { title: "Training language models to follow instructions with human feedback", arxiv: "2203.02155", year: 2022 }
  - { title: "Training a Helpful and Harmless Assistant with Reinforcement Learning from Human Feedback", arxiv: "2204.05862", year: 2022 }
  - { title: "Constitutional AI: Harmlessness from AI Feedback", arxiv: "2212.08073", year: 2022 }
  - { title: "RLAIF vs. RLHF: Scaling Reinforcement Learning from Human Feedback with AI Feedback", arxiv: "2309.00267", year: 2023 }
  - { title: "Direct Language Model Alignment from Online AI Feedback", arxiv: "2402.04792", year: 2024 }
  - { title: "Why Does RLAIF Work At All?", arxiv: "2603.03000", year: 2026 }
reviewed: false
updated: 2026-12-15
---
import Callout from '@/components/content/Callout.astro';
import Compare from '@/components/compare/Compare.astro';
import ComparePanel from '@/components/compare/ComparePanel.astro';
import FeedbackFlow from '@/components/viz/FeedbackFlow';

## 直觉

「好的回答」很难写成一个 loss，但让人比较两个回答哪个更好很容易。RLHF 就利用这一点：把人的比较训练成一个 reward model，再用强化学习让模型往 reward 高的方向走。最早的工作在 Atari 和 MuJoCo 上用不到 1% 的交互拿人工反馈（1706.03741），之后用到了语言模型的续写和摘要（1909.08593、2009.01325），InstructGPT 把它变成了对话模型的标准流程。

InstructGPT 的流程分三步：人写示范做 SFT；人给同一个 prompt 的几个回答排序，训练 reward model；用 PPO 最大化 reward model 的分数，同时用 KL 惩罚拉住模型。其中最贵的是第二步：每一对比较都要人来做。

RLAIF 和 Constitutional AI（CAI）都在省这一步的人工：

- **RLAIF**：让一个现成的 LLM 来比较两个回答，其余不变。
- **CAI**：LLM 比较时要按一份写好的原则清单来判断；而且在 RL 之前，先让模型按这些原则批评、修改自己的回答，在修改后的回答上做一轮 SFT。

<mark>三条流程的骨架一样：采两个回答、训练偏好模型、PPO。区别只在「谁来比较」，以及 CAI 在 RL 之前多做了一轮按原则的自我修改。</mark>

## 图示

<Compare
  label="RLHF、RLAIF、CAI：偏好标签从哪来"
  legend={[{ tone: 'accent', label: '偏好标签从哪来' }]}
  legendNote="紫色边框：CAI 在 RL 之前多做的一轮 SFT；虚线框：原则清单。方块下面是偏好标签的来源和人工要做的事"
  corner="方法"
  mobile="stack"
  columns={[
    { label: '偏好标签从哪来', key: true, hl: 'label' },
    { label: 'RL 的起点', hl: 'sl' },
    { label: '人工成本' },
    { label: '要注意的偏差' },
  ]}
  rows={[
    { name: 'RLHF', cells: ['人比较两个回答', 'SFT 模型', '每一对都要人标', '标注员彼此不一致'] },
    { name: 'RLAIF', cells: ['LLM 比较', 'SFT 模型', '写提示词和示例', '位置偏差'] },
    { name: 'CAI', cells: ['LLM 按原则比较', '按原则修改过的 SFT', '有害性只写原则', '取决于原则怎么写'] },
  ]}
>
  <ComparePanel name="RLHF" note="人工偏好对">
    <FeedbackFlow kind="rlhf" />
  </ComparePanel>
  <ComparePanel name="RLAIF" note="AI 偏好对" from="人换成 LLM">
    <FeedbackFlow kind="rlaif" />
  </ComparePanel>
  <ComparePanel name="CAI" note="按原则的 AI 偏好" from="再加原则清单">
    <FeedbackFlow kind="cai" />
  </ComparePanel>
  <Fragment slot="caption">

电脑上把鼠标移到「谁来比较」那一行（手机上点一下），三个面板的这一行和表格的第一列会一起高亮；CAI 的第一行对应表格的「RL 的起点」一列。

图里每次只比较两个回答。InstructGPT 实际上让人给 4 到 9 个回答排序，再拆成两两比较。RLAIF 论文的标注模型是 PaLM 2 Large，取「1」「2」两个 token 的概率当软标签，每对按两种顺序各问一次取平均。CAI 的偏好模型用 AI 给的有害性标签和人工的有用性标签一起训练，所以「有害性只写原则」：有用性仍然要人标。

  </Fragment>
</Compare>

## 推导

**reward model 的 loss。** 偏好用 Bradley-Terry 模型描述：$y_w$ 胜过 $y_l$ 的概率是两个分数之差过 sigmoid。InstructGPT 一个 prompt 有 $K$ 个排好序的回答，loss 对 $\binom{K}{2}$ 对比较取平均：

$$
\mathcal{L}(\theta) = -\frac{1}{\binom{K}{2}}\,\mathbb{E}_{(x, y_w, y_l)\sim D}\Big[\log\sigma\big(r_\theta(x, y_w) - r_\theta(x, y_l)\big)\Big]
$$

loss 只依赖分数之差，所有分数加同一个常数时 loss 不变。InstructGPT 因此在 RL 之前给 reward model 加一个偏置，让标注员示范回答的平均分是 0。

**RL 阶段。** 回答 $y$ 的 reward 是 reward model 的分数减去 KL 惩罚，PPO-ptx 再加上预训练数据的似然：

$$
\text{objective}(\phi) = \mathbb{E}_{(x,y)\sim\pi_\phi^\text{RL}}\Big[r_\theta(x,y) - \beta\log\frac{\pi_\phi^\text{RL}(y\mid x)}{\pi^\text{SFT}(y\mid x)}\Big] + \gamma\,\mathbb{E}_{x\sim D_\text{pretrain}}\big[\log\pi_\phi^\text{RL}(x)\big]
$$

**AI 偏好标签。** RLAIF 论文把两个回答 A、B 放进提示词，让标注模型输出「1」或「2」，取这两个 token 的 logit $\ell_1, \ell_2$ 做 softmax；再把 A、B 交换顺序问一次，两次平均：

$$
p(A \succ B) = \frac12\Big(\frac{e^{\ell_1}}{e^{\ell_1} + e^{\ell_2}}\Big|_{A\text{ 在前}} + \frac{e^{\ell_2}}{e^{\ell_1} + e^{\ell_2}}\Big|_{B\text{ 在前}}\Big)
$$

reward model 用交叉熵拟合这个软标签，记 $p = p(A \succ B)$：

$$
\mathcal{L} = -\Big[p\log\sigma(r_A - r_B) + (1 - p)\log\sigma(r_B - r_A)\Big]
$$

$p$ 取 0 或 1 时就是上面的 Bradley-Terry loss。

<Callout type="warn">
本页的效果数字都只在原论文的设置里成立：InstructGPT 的 prompt 分布和 GPT-3 系列模型；RLAIF 论文的摘要、有用性对话、无害对话三个任务和 PaLM 2 系列模型；CAI 的有害性评测。换了任务或标注模型，RLAIF 和 RLHF 谁更好要重新测。
</Callout>

**之后的方向。** 偏好标签从离线变成在线：2402.04792 在 DPO 这类直接对齐方法的每一步，都用当前 policy 采样、让 LLM 在线标注偏好，在它的实验里胜过离线的 DPO 和 RLHF。DPO 不训练 reward model，见「PPO、DPO 与 GRPO」那一页。
```

- [ ] **Step 5: ppo-dpo-grpo 加反向链接和一句指向**

`src/content/topics/alignment-rl/ppo-dpo-grpo.mdx`：

原文：

```mdx
related: [zero-fsdp]
```

改成：

```mdx
related: [zero-fsdp, rlhf-rlaif]
```

同一个文件，直觉一节的第一段：

原文：

```mdx
最后用强化学习（PPO）最大化 reward，同时用 KL 惩罚拉住模型，不让它离 SFT 模型太远。
```

改成：

```mdx
最后用强化学习（PPO）最大化 reward，同时用 KL 惩罚拉住模型，不让它离 SFT 模型太远。三个阶段各用什么数据，以及怎么用 LLM 代替人来标偏好，见「RLHF 流程、RLAIF 与 Constitutional AI」那一页。
```

- [ ] **Step 6: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/rlhf-rlaif.spec.ts`
Expected：`25 page(s) built`；`10 passed`。

- [ ] **Step 7: 确认 E2E 抓得住典型的错误**

改一处、`npm run build`、跑 `tests/e2e/rlhf-rlaif.spec.ts`，看完改回去再构建：

1. 维度表第一列忘了联动 key（`rlhf-rlaif.mdx`）：把 `{ label: '偏好标签从哪来', key: true, hl: 'label' }` 改成 `{ label: '偏好标签从哪来', key: true }`。Expected：`2 failed | 8 passed`（desktop 和 mobile 的 `pointing at the labeler row …`）。

- [ ] **Step 8: README**

`README.md`，「联动高亮」那一段的 key 清单：

原文：

```markdown
ppo-dpo-grpo 的 `policy`、`reference`、`reward`、`value`（四个模型）；
```

改成：

```markdown
ppo-dpo-grpo 的 `policy`、`reference`、`reward`、`value`（四个模型）；rlhf-rlaif 的 `label`（三个面板「谁来比较」那一行和表格的第一列）、`sl`（CAI 的第一行和「RL 的起点」一列）；
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  338 passed (338)`；pytest `115 passed`；`25 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`303 passed`、`11 skipped`（本页的 spec 10 个，samples 多了 `alignment-rl/rlhf-rlaif: …` 两个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 人工看一遍**

`npm run preview`，打开 `http://localhost:4399/alignment-rl/rlhf-rlaif/`：
- 1280 宽：三个面板排成一行，每个面板五个方块由上往下对齐，第 3 行是主色；CAI 第 1 行有紫色边框，右边虚线的「原则清单」竖排四个字，两根主色箭头分别指到第 1 行和第 3 行的右边；面板下面两行读数（偏好标签、人工）各占一行，不折行到方块下面去。
- 面板之间的箭头文字是「人换成 LLM」「再加原则清单」，最多两行，不压住箭头。
- 维度表没有横向滚动条（smoke 也会查）；图注两段。
- 鼠标移到任何一个面板的第 3 行：三个面板的第 3 行和表格第一列一起高亮，其余变淡；移到 CAI 的第 1 行：只有它和「RL 的起点」一列高亮。
- 390 宽：三个面板上下排，箭头朝下；维度表在自己的框里横向滚动。
- 暗色主题：主色方块上的字是浅色（`--on-accent`），紫色边框和原则清单都看得清。
- `RLAIF`、`CAI`、`SL` 第一次出现时有虚下划线；`RLHF` 的弹框指向本页（本页不显示「→ 详解」），在 ppo-dpo-grpo 页上点 `RLHF` 能跳到本页。页面底部「相关知识点」有 ppo-dpo-grpo，ppo-dpo-grpo 页底部也链回本页。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 11: 提交**

```bash
git add tests/e2e/rlhf-rlaif.spec.ts src/content/topics/alignment-rl/rlhf-rlaif.mdx src/data/glossary.ts src/content/topics/alignment-rl/ppo-dpo-grpo.mdx README.md
git commit -m "feat: rlhf-rlaif topic (InstructGPT stages, RLAIF, Constitutional AI) with E2E; link it from ppo-dpo-grpo"
```


---

### Task 4: reward-models 的图（`RmPanel`）

**推荐模型：** cheap（数据、组件、测试都给全了，照抄）

**Files:**
- Create: `src/lib/rm-panel.ts`、`src/components/viz/RmPanel.tsx`、`tests/unit/rm-panel.test.tsx`
- Modify: `tests/unit/contrast.test.ts`（`PAIRS`）、`src/styles/viz.css`（末尾追加）、`README.md`

**Interfaces:**
- Consumes：图元 `Board`、`Block`（`dashed`）、`Arrow`。
- Produces：
  - `RmKind = 'bt' | 'gen' | 'rubric'`、`RM_NAME`、`RUBRIC: RubricItem[]`（`{ text, weight, pass }`）、`rubricScore(items)`、`RM_SPECS: Record<RmKind, RmSpec>`（`input`、`middle: string[]`、`out`、`value`、`train`、`middleHl?: 'last' | 'rubric'`、`trainHl?: 'bt'`）；几何 `RMP`、`RMP_ROWS`、`RMP_H`、`midLineY(i, n)`。
  - 组件 `<RmPanel kind="bt|gen|rubric" />`，外层 `div.rmp[data-rmp]`。方块的类：`rmp__box--input`、`rmp__box--middle`（包在 `g.rmp__middle` 里，联动 key 写在这个组上）、`rmp__box--out`（主色，`data-hl="out"`）、`rmp__box--train`（虚线，bt 的 `data-hl="bt"`）；中间的文字是 `text.rmp__line`，没满足的细则多一个 `rmp__line--fail`；读数是 `text.rmp__value`。
  - Task 5 的页面、E2E 和 `reward_models.py` 的 `@hl` 用到这些 key 和文字。

- [ ] **Step 1: 写失败的单元测试**

`tests/unit/rm-panel.test.tsx`（新建）：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import RmPanel from '../../src/components/viz/RmPanel';
import { RM_SPECS, RMP, RMP_H, RMP_ROWS, midLineY, RUBRIC, rubricScore } from '../../src/lib/rm-panel';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('rm-panel data', () => {
  it('the rubric score is the weight of the satisfied items over the total weight', () => {
    expect(rubricScore(RUBRIC)).toBeCloseTo(4 / 6, 12);
    expect(RM_SPECS.rubric.value).toBe('(3 + 1) / 6 = 0.67');
    expect(rubricScore(RUBRIC.map((it) => ({ ...it, pass: true })))).toBe(1);
    // 同样满足两条、漏掉的是权重 3 的那条：(2 + 1) / 6，和不加权的 2/3 不同
    expect(rubricScore(RUBRIC.map((it, i) => ({ ...it, pass: i > 0 })))).toBeCloseTo(3 / 6, 12);
    expect(RM_SPECS.rubric.middle).toEqual(['答对结论 ×3 ✓', '给出依据 ×2 ✗', '不超过 200 字 ×1 ✓']);
  });
  it('the five rows stack without overlapping, and the middle lines stay inside the middle box', () => {
    for (let i = 1; i < 5; i++) expect(RMP_ROWS[i].y).toBe(RMP_ROWS[i - 1].y + RMP_ROWS[i - 1].h + RMP.GAP);
    expect(RMP_ROWS[4].y + RMP_ROWS[4].h).toBeLessThan(RMP_H);
    const mid = RMP_ROWS[1];
    expect(midLineY(0, 3) - RMP.LINE / 2).toBeGreaterThanOrEqual(mid.y);
    expect(midLineY(2, 3) + RMP.LINE / 2).toBeLessThanOrEqual(mid.y + mid.h);
    expect(midLineY(0, 2) + midLineY(1, 2)).toBeCloseTo(2 * (mid.y + mid.h / 2), 12);
  });
  it('only Bradley-Terry links its last-token step and its loss to the code', () => {
    expect(RM_SPECS.bt).toMatchObject({ middleHl: 'last', trainHl: 'bt' });
    expect(RM_SPECS.gen.middleHl).toBeUndefined();
    expect(RM_SPECS.gen.trainHl).toBeUndefined();
    expect(RM_SPECS.rubric).toMatchObject({ middleHl: 'rubric' });
  });
});

describe('RmPanel', () => {
  it('Bradley-Terry: four boxes, the scoring row in the accent colour, a dashed training box', () => {
    const out = renderToStaticMarkup(<RmPanel kind="bt" />);
    expect(out).toContain('<div class="rmp" data-rmp="bt">');
    expect(count(out, /class="viz-block /g)).toBe(4);
    expect(count(out, /<g class="viz-arrow /g)).toBe(3);
    expect(out).toContain('class="viz-block viz-tone-accent rmp__box rmp__box--out" data-hl="out"');
    expect(out).toContain('<g class="rmp__middle" data-hl="last"><g class="viz-block viz-tone-muted rmp__box rmp__box--middle">');
    expect(out).toContain('class="viz-block viz-tone-muted rmp__box rmp__box--train" data-hl="bt"');
    expect(out).toContain('stroke-dasharray="4 3"');
    expect(out).toContain('>r = 1.3（只看差值）</text>');
  });
  it('generative: the critique is written before the score', () => {
    const out = renderToStaticMarkup(<RmPanel kind="gen" />);
    expect(out).toContain('>「结论对，但没给依据」</text>');
    expect(out).toContain('>p(Yes) = 0.80</text>');
    expect(out).not.toContain('data-hl="bt"');
    expect(out).not.toContain('data-hl="last"');
    expect(out).toContain('<g class="rmp__middle">');
  });
  it('rubric: three items, the failed one marked, scored 0.67', () => {
    const out = renderToStaticMarkup(<RmPanel kind="rubric" />);
    expect(count(out, /class="rmp__line/g)).toBe(3);
    expect(count(out, /class="rmp__line rmp__line--fail"/g)).toBe(1);
    expect(out).toContain('rmp__line--fail" x="100"');
    expect(out).toContain('>给出依据 ×2 ✗</text>');
    expect(out).toContain('<g class="rmp__middle" data-hl="rubric">');
    expect(out).toContain('>(3 + 1) / 6 = 0.67</text>');
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/rm-panel.test.tsx`
Expected：失败，`Failed to resolve import`（组件和数据文件还不存在）。

- [ ] **Step 3: 实现数据和几何**

`src/lib/rm-panel.ts`（新建）：

```ts
/**
 * reward-models「图示」：同一个回答交给三种 reward model 打分。五行由上往下对齐：输入、中间过程、出分方式（三个面板都上主色）、读数、怎么训练。
 * 例子是同一个回答：结论对了，但没给依据。rubric 的分数由 solutions/alignment-rl/reward_models.py 的 rubric_reward 算出（测试里核对 4/6）。
 */

export type RmKind = 'bt' | 'gen' | 'rubric';

export const RM_NAME: Record<RmKind, string> = { bt: 'Bradley-Terry', gen: '生成式', rubric: 'Rubric' };

/** rubric 的一条细则：权重、这个回答有没有满足 */
export interface RubricItem {
  text: string;
  weight: number;
  pass: boolean;
}

export const RUBRIC: RubricItem[] = [
  { text: '答对结论', weight: 3, pass: true },
  { text: '给出依据', weight: 2, pass: false },
  { text: '不超过 200 字', weight: 1, pass: true },
];

/** 加权通过率：满足的细则的权重之和 / 全部权重之和 */
export function rubricScore(items: RubricItem[]): number {
  const total = items.reduce((s, it) => s + it.weight, 0);
  return items.reduce((s, it) => s + (it.pass ? it.weight : 0), 0) / total;
}

export interface RmSpec {
  input: string;
  /** 中间过程：bt、gen 是两行说明，rubric 是三条细则 */
  middle: string[];
  out: string;
  value: string;
  train: string;
  /** 联动 key：中间那一格（bt 的取最后一个 token、rubric 的细则）和训练那一行（bt 的 loss） */
  middleHl?: 'last' | 'rubric';
  trainHl?: 'bt';
}

const passed = RUBRIC.filter((it) => it.pass).map((it) => it.weight);

export const RM_SPECS: Record<RmKind, RmSpec> = {
  bt: {
    input: 'prompt + 回答',
    middle: ['Transformer 读完整段', '取最后一个 token 的 h'],
    out: '线性层：w·h → 标量',
    value: 'r = 1.3（只看差值）',
    train: '偏好对：−log σ(r_w − r_l)',
    middleHl: 'last',
    trainHl: 'bt',
  },
  gen: {
    input: 'prompt + 回答',
    middle: ['先写评语：', '「结论对，但没给依据」'],
    out: '读「Yes」的概率',
    value: 'p(Yes) = 0.80',
    train: 'Yes/No 当下一个 token',
  },
  rubric: {
    input: 'prompt + 回答 + 细则',
    middle: RUBRIC.map((it) => `${it.text} ×${it.weight} ${it.pass ? '✓' : '✗'}`),
    out: '加权通过率',
    value: `(${passed.join(' + ')}) / ${RUBRIC.reduce((s, it) => s + it.weight, 0)} = ${rubricScore(RUBRIC).toFixed(2)}`,
    train: '常不训练：LLM 逐条判',
    middleHl: 'rubric',
  },
};

/** 面板的几何（SVG 坐标，y 向下）：方块的 x、宽，普通行高、中间那一格的高、行距、上边距，中间那一格里每行文字的行距 */
export const RMP = { W: 200, BOX_X: 2, BOX_W: 196, ROW_H: 22, MID_H: 52, GAP: 10, TOP: 4, LINE: 15 } as const;

/** 五行（输入、中间、出分、读数、训练）的顶边 y 和高 */
export const RMP_ROWS = (() => {
  const hs = [RMP.ROW_H, RMP.MID_H, RMP.ROW_H, RMP.ROW_H, RMP.ROW_H];
  let y = RMP.TOP;
  return hs.map((h) => {
    const r = { y, h };
    y += h + RMP.GAP;
    return r;
  });
})();

export const RMP_H = RMP_ROWS[4].y + RMP_ROWS[4].h + RMP.TOP;

/** 中间那一格里第 i 行（共 n 行）文字的基线 y：n 行在格子里竖直居中 */
export const midLineY = (i: number, n: number): number => {
  const mid = RMP_ROWS[1];
  return mid.y + mid.h / 2 + (i - (n - 1) / 2) * RMP.LINE;
};
```

- [ ] **Step 4: 实现组件**

`src/components/viz/RmPanel.tsx`（新建）：

```tsx
import { RM_NAME, RM_SPECS, RMP, RMP_H, RMP_ROWS, midLineY, RUBRIC, type RmKind } from '../../lib/rm-panel';
import { Arrow } from './primitives/Arrow';
import { Block } from './primitives/Block';
import { Board } from './primitives/Board';

interface Props {
  kind: RmKind;
}

/**
 * reward-models 页 Compare 面板（静态）：同一个回答交给一种 reward model，由上往下是输入、中间过程、出分方式、读数，最下面的虚线框是它怎么训练。
 * 出分方式一行上主色（data-hl="out"）；bt 的「取最后一个 token」（last）、训练 loss（bt），rubric 的细则（rubric）和手撕代码里对应的行联动。
 */
export default function RmPanel({ kind }: Props) {
  const s = RM_SPECS[kind];
  const cx = RMP.BOX_X + RMP.BOX_W / 2;
  const [input, mid, out, value, train] = RMP_ROWS;
  const box = { x: RMP.BOX_X, w: RMP.BOX_W };
  return (
    <div className="rmp" data-rmp={kind}>
      <Board width={RMP.W} height={RMP_H} label={`${RM_NAME[kind]} reward model：${s.input}，${s.middle.join('，')}，${s.out}，得到 ${s.value}；训练：${s.train}`} framed={false}>
        <Block {...box} y={input.y} h={input.h} label={s.input} className="rmp__box rmp__box--input" />
        <Arrow x1={cx} y1={input.y + input.h} x2={cx} y2={mid.y} />
        {/* 中间一格的几行文字和方框放在同一个 data-hl 组里：悬停在文字上也能联动 */}
        <g className="rmp__middle" data-hl={s.middleHl}>
          <Block {...box} y={mid.y} h={mid.h} className="rmp__box rmp__box--middle" />
          {s.middle.map((line, i) => (
            <text
              key={line}
              className={kind === 'rubric' && !RUBRIC[i].pass ? 'rmp__line rmp__line--fail' : 'rmp__line'}
              x={cx}
              y={midLineY(i, s.middle.length)}
              textAnchor="middle"
              dominantBaseline="central"
            >
              {line}
            </text>
          ))}
        </g>
        <Arrow x1={cx} y1={mid.y + mid.h} x2={cx} y2={out.y} />
        <Block {...box} y={out.y} h={out.h} tone="accent" hl="out" label={s.out} className="rmp__box rmp__box--out" />
        <Arrow x1={cx} y1={out.y + out.h} x2={cx} y2={value.y} />
        <text className="rmp__value" x={cx} y={value.y + value.h / 2} textAnchor="middle" dominantBaseline="central">
          {s.value}
        </text>
        <Block {...box} y={train.y} h={train.h} hl={s.trainHl} dashed label={s.train} className="rmp__box rmp__box--train" />
      </Board>
    </div>
  );
}
```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/rm-panel.test.tsx`
Expected：`Tests  6 passed (6)`。

- [ ] **Step 6: 样式，以及新的文字颜色组合**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- RmPanel（reward-models 的 Compare 面板：三种 reward model 怎么打分） ---------- */
.rmp .viz-svg { max-width: 260px; margin: 6px auto 8px; }
.viz-svg .rmp__box .viz-block__label, .viz-svg .rmp__line { font-size: 10.5px; }
.viz-svg .rmp__line--fail { fill: var(--warn-text); }
.viz-svg .rmp__value { font-size: 11px; font-weight: 600; }
.viz-svg .rmp__box--train .viz-block__label { fill: var(--text-2); }
.rmp__box--train .viz-block__rect { fill: none; }
```

没满足的细则是 `--warn-text` 写在 `--surface-2`（灰色方框的底色）上，这个组合还不在 `PAIRS` 里。

`tests/unit/contrast.test.ts`：

原文：

```ts
  ['--warn-text', '--surface'],
```

改成：

```ts
  ['--warn-text', '--surface'],
  ['--warn-text', '--surface-2'],
```

Run: `npx vitest run tests/unit/contrast.test.ts`
Expected：`Tests  38 passed (38)`（两套主题各多 1 个）。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处改动（原文在文件里恰好出现一次），跑 `npx vitest run tests/unit/rm-panel.test.tsx`，看完改回去：

1. 例子的细则判错了（`src/lib/rm-panel.ts`）：把 `{ text: '给出依据', weight: 2, pass: false }` 改成 `{ text: '给出依据', weight: 2, pass: true }`。Expected：`2 failed | 4 passed`（`the rubric score is …` 和 `rubric: three items …`）。
2. 忘了乘权重（`src/lib/rm-panel.ts`）：把 `return items.reduce((s, it) => s + (it.pass ? it.weight : 0), 0) / total;` 改成 `return items.filter((it) => it.pass).length / items.length;`。Expected：`1 failed | 5 passed`（`the rubric score is …`：图里的例子不加权也恰好是 $2/3$，靠「漏掉权重 3 的那条」那一行抓住）。
3. 出分一行忘了联动 key（`src/components/viz/RmPanel.tsx`）：删掉 ` hl="out"`（前面的空格一起删）。Expected：`1 failed | 5 passed`（`Bradley-Terry: four boxes …`）。
4. 联动 key 只写在方框上、没写在组上（`src/components/viz/RmPanel.tsx`）：把 `<g className="rmp__middle" data-hl={s.middleHl}>` 改成 `<g className="rmp__middle">`。Expected：`2 failed | 4 passed`（Bradley-Terry 和 rubric 的组件测试）。

恢复后再跑一次，`Tests  6 passed (6)`。

- [ ] **Step 8: README**

`README.md`，「各知识点的图」那一组，在 Task 2 加的 `FeedbackFlow` 之后加一条：

原文：

```markdown
CAI 多一个指向第 1 步和第 3 步的原则清单，数据和几何在 `src/lib/feedback-flow.ts`。
```

改成：

```markdown
CAI 多一个指向第 1 步和第 3 步的原则清单，数据和几何在 `src/lib/feedback-flow.ts`。
  - `RmPanel`（reward-models 的 Compare 面板，静态）：`<RmPanel kind="bt|gen|rubric" />`，同一个回答交给一种 reward model：输入、中间过程、出分方式、读数，最下面的虚线框是它怎么训练。数据、rubric 的细则和分数在 `src/lib/rm-panel.ts`。
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  346 passed (346)`（组件 6 个、对比度 2 个）；pytest `115 passed`；`25 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`303 passed`、`11 skipped`（不变）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/rm-panel.ts src/components/viz/RmPanel.tsx tests/unit/rm-panel.test.tsx tests/unit/contrast.test.ts src/styles/viz.css README.md
git commit -m "feat: RmPanel showing how Bradley-Terry, generative and rubric reward models score the same answer"
```


---

### Task 5: reward-models 知识点（Bradley-Terry 等的 PyTorch 解法 + 页面 + E2E）

**推荐模型：** standard（内容完整，照抄；有解法、pytest 和两边的 `related`）

**Files:**
- Create: `solutions/alignment-rl/reward_models.py`、`solutions/alignment-rl/test_reward_models.py`、`tests/e2e/reward-models.spec.ts`、`src/content/topics/alignment-rl/reward-models.mdx`
- Modify: `src/data/glossary.ts`（`RM` 的 topic）、`src/content/topics/alignment-rl/rlhf-rlaif.mdx`（`related` 和一句指向）、`src/content/topics/alignment-rl/ppo-dpo-grpo.mdx`（`related`）、`README.md`

**Interfaces:**
- Consumes：Task 4 的 `RmPanel`；`AnnotatedCode`（`src="alignment-rl/reward_models.py" region="main"`）。
- Produces：
  - `reward_models.py`：`last_token_reward(hidden, mask, w, b=0.0)`、`bt_loss(r_chosen, r_rejected)`、`ranking_pairs(order)`、`ranking_loss(rewards, order)`、`rubric_reward(passed, weights)`；行尾 `@hl:last`、`@hl:bt`、`@hl:rubric` 各一行。
  - 页面 `/alignment-rl/reward-models/`，章节是 直觉 / 图示 / 推导 / 手撕。
  - 6 道题：`rm-bt`（概念）、`rm-compare`（对比）、`rm-generative`（概念）、`rm-rubric`（概念）、`rm-accuracy-vs-policy`（开放）、`rm-bt-impl`（手撕）。
  - 论文 12 篇。`related: [rlhf-rlaif, ppo-dpo-grpo]`，Task 7 加 prm-orm，Task 9 加 rlvr。
  - rlhf-rlaif 变成 `[ppo-dpo-grpo, reward-models]`，ppo-dpo-grpo 变成 `[zero-fsdp, rlhf-rlaif, reward-models]`。

- [ ] **Step 1: 写失败的 pytest**

`solutions/alignment-rl/test_reward_models.py`（新建）：

```python
import math

import torch

from reward_models import bt_loss, last_token_reward, ranking_loss, ranking_pairs, rubric_reward


def test_bt_loss_is_log2_for_equal_scores_and_shrinks_as_the_margin_grows():
    zero = torch.zeros(3)
    torch.testing.assert_close(bt_loss(zero, zero), torch.tensor(math.log(2)))
    # r_w − r_l = 1：log(1 + e^{-1}) ≈ 0.3133；差值反过来时 log(1 + e) ≈ 1.3133
    torch.testing.assert_close(bt_loss(torch.tensor([1.0]), torch.tensor([0.0])), torch.tensor(math.log1p(math.exp(-1))))
    torch.testing.assert_close(bt_loss(torch.tensor([0.0]), torch.tensor([1.0])), torch.tensor(math.log1p(math.e)))


def test_bt_loss_pushes_chosen_up_and_rejected_down_weighted_by_how_wrong_the_pair_is():
    r_w = torch.tensor([1.0, -1.0], requires_grad=True)
    r_l = torch.tensor([0.0, 0.0], requires_grad=True)
    bt_loss(r_w, r_l).backward()
    # ∂L/∂r_w = −σ(−Δ)/B：Δ = 1 时 −σ(−1)/2，排错的那对（Δ = −1）是 −σ(1)/2，梯度更大
    torch.testing.assert_close(r_w.grad, -torch.sigmoid(torch.tensor([-1.0, 1.0])) / 2)
    torch.testing.assert_close(r_l.grad, -r_w.grad)
    assert abs(r_w.grad[1]) > abs(r_w.grad[0])


def test_bt_loss_ignores_a_shift_of_all_scores():
    r_w, r_l = torch.randn(8, generator=torch.Generator().manual_seed(0)), torch.randn(8, generator=torch.Generator().manual_seed(1))
    torch.testing.assert_close(bt_loss(r_w + 5.0, r_l + 5.0), bt_loss(r_w, r_l))


def test_a_ranking_of_k_answers_gives_k_choose_2_pairs_with_the_better_one_first():
    assert len(ranking_pairs(range(4))) == 6
    assert len(ranking_pairs(range(9))) == 36
    order = [2, 0, 3, 1]  # 回答 2 最好，回答 1 最差
    pairs = ranking_pairs(order)
    assert all(order.index(w) < order.index(l) for w, l in pairs)
    assert {frozenset(p) for p in pairs} == {frozenset(p) for p in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]}


def test_ranking_loss_averages_bt_loss_over_every_pair_of_the_prompt():
    rewards = torch.tensor([0.5, -1.0, 2.0, 0.0])
    order = [2, 0, 3, 1]
    expected = sum(-math.log(1 / (1 + math.exp(-(rewards[w] - rewards[l]).item()))) for w, l in ranking_pairs(order)) / 6
    torch.testing.assert_close(ranking_loss(rewards, order), torch.tensor(expected))
    # 分数完全按排序排好时，loss 比完全排反时小
    assert ranking_loss(rewards, order) < ranking_loss(rewards, order[::-1])


def test_last_token_reward_reads_the_last_real_token_under_right_padding():
    B, T, d = 2, 5, 4
    hidden = torch.randn(B, T, d, generator=torch.Generator().manual_seed(2))
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])
    w = torch.randn(d, generator=torch.Generator().manual_seed(3))
    expected = torch.stack([hidden[0, 2] @ w, hidden[1, 4] @ w])
    torch.testing.assert_close(last_token_reward(hidden, mask, w), expected)
    # padding 位置的隐状态改了也不影响分数
    hidden2 = hidden.clone()
    hidden2[0, 3:] += 100.0
    torch.testing.assert_close(last_token_reward(hidden2, mask, w), expected)
    torch.testing.assert_close(last_token_reward(hidden, mask, w, b=0.5), expected + 0.5)


def test_rubric_reward_is_the_weighted_pass_rate():
    weights = torch.tensor([3.0, 2.0, 1.0])
    passed = torch.tensor([[1, 0, 1], [0, 1, 1], [1, 1, 1], [0, 0, 0]])
    # 第一行是本页图里的例子：答对结论（×3）、没给依据（×2）、不超过 200 字（×1），(3 + 1) / 6
    # 第二行同样满足两条，但漏掉的是权重最大的一条：(2 + 1) / 6，不等于不加权的 2/3
    torch.testing.assert_close(rubric_reward(passed, weights), torch.tensor([4 / 6, 3 / 6, 1.0, 0.0]))
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py`
Expected：`test_reward_models.py` 收集失败，`ModuleNotFoundError: No module named 'reward_models'`。

- [ ] **Step 3: 实现**

`solutions/alignment-rl/reward_models.py`（新建）：

```python
"""reward model 的打分头、Bradley-Terry loss、把排序拆成比较对，以及 rubric 奖励（PyTorch）。"""

from itertools import combinations

import torch
import torch.nn.functional as F


# @region:main
def last_token_reward(hidden, mask, w, b=0.0):
    # hidden: (B, T, d) 是 Transformer 最后一层的输出；mask: (B, T)，真实 token 为 1、右侧 padding 为 0；w: (d,)
    # @step:1 取每条序列最后一个真实 token 的隐状态，过一个线性层得到标量分
    last = mask.sum(dim=1).long() - 1  # (B,) 最后一个真实 token 的位置 @hl:last
    # ⚠️ 这个下标只对右侧 padding 成立；左侧 padding 时最后一个真实 token 总在 T − 1，先确认 tokenizer 往哪边补
    h = hidden[torch.arange(hidden.size(0)), last]  # (B, d)
    return h @ w + b  # (B,)


def bt_loss(r_chosen, r_rejected):
    # @step:2 Bradley-Terry：p(y_w ≻ y_l) = σ(r_w − r_l)，最大化它的 log
    # 💡 loss 只依赖差值：所有分数加同一个常数，loss 不变，所以单个 reward 的绝对值没有意义
    return -F.logsigmoid(r_chosen - r_rejected).mean()  # @hl:bt


def ranking_pairs(order):
    # order：同一个 prompt 的 K 个回答的下标，按标注员的排序从好到坏
    # @step:3 一组排序拆成 C(K, 2) 对比较，排在前面的是 chosen
    return list(combinations(order, 2))


def ranking_loss(rewards, order):
    # rewards: (K,) 同一个 prompt 的 K 个回答的分数；这个 prompt 的所有比较一起算、取平均
    # 💡 InstructGPT 把同一个 prompt 的比较放进同一个 batch 元素：K 个回答各前向一次，打散成独立样本训练一个 epoch 就过拟合
    pairs = torch.tensor(ranking_pairs(order))  # (C(K, 2), 2)
    return bt_loss(rewards[pairs[:, 0]], rewards[pairs[:, 1]])


def rubric_reward(passed, weights):
    # passed: (N, M)，N 个回答在 M 条细则上是否满足（0/1，一般由 LLM 逐条判断）；weights: (M,)
    # @step:4 加权通过率，落在 [0, 1]
    # ⚠️ 判断「满足」的是另一个模型：细则写得含糊时，policy 会学会只满足细则的字面
    return (passed.float() @ weights) / weights.sum()  # (N,) @hl:rubric
# @endregion
```

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm run test:py`
Expected：`122 passed`（新的 7 个）。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处改动（原文在文件里恰好出现一次，都在 `solutions/alignment-rl/reward_models.py`），跑 `npm run test:py`，看完改回去：

1. 左侧 padding 的写法用在右侧 padding 上：把 `last = mask.sum(dim=1).long() - 1` 改成 `last = torch.full((hidden.size(0),), hidden.size(1) - 1)`。Expected：`1 failed, 121 passed`（`test_last_token_reward_reads_the_last_real_token_under_right_padding`）。
2. 忘了乘权重：把 `return (passed.float() @ weights) / weights.sum()` 改成 `return passed.float().mean(dim=1)`。Expected：`1 failed, 121 passed`（`test_rubric_reward_is_the_weighted_pass_rate`，靠第二行抓住）。
3. 排序只拆成相邻的对：把 `return list(combinations(order, 2))` 改成 `return [(order[i], order[i + 1]) for i in range(len(order) - 1)]`。Expected：`2 failed, 120 passed`（`test_a_ranking_of_k_answers …` 和 `test_ranking_loss …`）。
4. loss 用求和不用平均：把 `return -F.logsigmoid(r_chosen - r_rejected).mean()` 改成 `return -F.logsigmoid(r_chosen - r_rejected).sum()`。Expected：`3 failed, 119 passed`（两个 `test_bt_loss_…` 的数值和梯度、`test_ranking_loss …`）。

恢复后再跑一次，`122 passed`。

- [ ] **Step 6: 写失败的 E2E**

`tests/e2e/reward-models.spec.ts`（新建）：

```ts
import { expect, test, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'alignment-rl/reward-models/';
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

test('the three panels score the same answer three ways', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(['Bradley-Terry', '生成式', 'Rubric']);
  await expect(page.locator('.rmp__value')).toHaveText(['r = 1.3（只看差值）', 'p(Yes) = 0.80', '(3 + 1) / 6 = 0.67']);
  await expect(page.locator('.rmp__box--out .viz-block__label')).toHaveText(['线性层：w·h → 标量', '读「Yes」的概率', '加权通过率']);
  await expect(panel(page, 'Rubric').locator('.rmp__line')).toHaveText(['答对结论 ×3 ✓', '给出依据 ×2 ✗', '不超过 200 字 ×1 ✓']);
  await expect(panel(page, 'Rubric').locator('.rmp__line--fail')).toHaveText('给出依据 ×2 ✗');
  await expect(page.locator('.rmp__box--train rect[stroke-dasharray="4 3"]')).toHaveCount(3);
});

test('pointing at a scoring row links the three panels and the output column', async ({ page }, info) => {
  await page.goto(URL);
  await point(panel(page, '生成式').locator('.rmp__box--out'), info.project.name === 'mobile');
  await expect(page.locator('.cmp__panels [data-hl="out"][data-hl-on]')).toHaveCount(3);
  await expect(page.locator('figure.cmp th[data-hl-on]')).toHaveText('输出');
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveText(['一个标量', '「Yes」的概率', '加权通过率']);
});

test('the last-token step, the loss box and the rubric items each light up their line of code', async ({ page }, info) => {
  await page.goto(URL);
  const cases: [string, string, string][] = [
    ['Bradley-Terry', '.rmp__middle', 'last = mask.sum(dim=1).long() - 1'],
    ['Bradley-Terry', '.rmp__box--train', 'return -F.logsigmoid(r_chosen - r_rejected).mean()'],
    ['Rubric', '.rmp__middle', 'return (passed.float() @ weights) / weights.sum()'],
  ];
  for (const [name, sel, code] of cases) {
    await point(panel(page, name).locator(sel), info.project.name === 'mobile');
    const line = page.locator('figure.ac .ac__ln[data-hl-on]');
    await expect(line).toHaveCount(1);
    await expect(line).toContainText(code);
    await expect(page.locator('.cmp__panels [data-hl-on]')).toHaveCount(1);
    // 手机上再点一次取消，电脑上把鼠标移开
    if (info.project.name === 'mobile') await panel(page, name).locator(sel).tap();
    else await page.mouse.move(0, 0);
    await expect(page.locator('[data-hl-on]')).toHaveCount(0);
  }
});

test('the scoring rows and the failed rubric item stay readable in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const label = panel(page, 'Rubric').locator('.rmp__box--out .viz-block__label');
  expect(await label.evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--on-accent'));
  const fail = panel(page, 'Rubric').locator('.rmp__line--fail');
  expect(await fail.evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--warn-text'));
});

test('the panels sit in a row on desktop and stack on mobile, and the figures fit', async ({ page }, info) => {
  await page.goto(URL);
  const box = async (name: string) => (await panel(page, name).locator('.cmp__panel').boundingBox())!;
  const [bt, gen, rubric] = [await box('Bradley-Terry'), await box('生成式'), await box('Rubric')];
  if (info.project.name === 'mobile') {
    expect(gen.y).toBeGreaterThan(bt.y + bt.height - 1);
    expect(rubric.y).toBeGreaterThan(gen.y + gen.height - 1);
  } else {
    expect(Math.abs(gen.y - bt.y)).toBeLessThan(1);
    expect(rubric.x).toBeGreaterThan(gen.x + gen.width - 1);
  }
  await expectFiguresFit(page);
});
```

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/reward-models.spec.ts`
Expected：`25 page(s) built`；页面还不存在，`10 failed`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 7: 写页面**

`src/content/topics/alignment-rl/reward-models.mdx`（新建）：

```mdx
---
title: 奖励模型：Bradley-Terry、生成式 RM 与 rubric 奖励
module: alignment-rl
order: 2
summary: reward model 怎么把「哪个回答更好」变成一个分数：Bradley-Terry 打分模型在最后一个 token 上输出标量，生成式 RM 先写评语再出分，rubric 奖励按带权重的细则逐条判断
keyPoints:
  - Bradley-Terry 打分模型是 LLM 主干加一个线性头，取最后一个真实 token 的隐状态输出标量；loss 是 $-\log\sigma(r_w - r_l)$，只依赖分数之差
  - loss 对 $r_w$ 的梯度是 $-\sigma(r_l - r_w)$：排错得越厉害，这一对的梯度越大；两个分数相同时 loss 是 $\log 2 \approx 0.693$
  - 生成式 RM 把打分写成下一个 token 预测（例如「Yes」的概率），可以先写思维链、多次采样投票；GenRM 论文里它在分布内和 Bradley-Terry 打分模型持平，在分布外的任务上更好
  - rubric 奖励为每道题写一组带权重的细则，由 LLM 逐条判断，按权重算通过率；多用于没有标准答案的任务，细则没写到的地方会被 policy 钻空子
  - reward model 在固定测试集上的准确率不等于它训出来的 policy 好：2610.30765 的创意写作实验里，静态准确率更高的思考型 judge 训出的 policy 反而更差
stats:
  - { value: "0.693", label: "两个回答分数相同时的 Bradley-Terry loss（log 2）" }
  - { value: "0.313", label: "chosen 比 rejected 高 1 分时的 loss，log(1 + e⁻¹)" }
  - { value: "4/6", label: "本页图里 rubric 例子的分数：满足的细则权重 3 + 1，总权重 6" }
questions:
  - id: rm-bt
    type: 概念
    q: Bradley-Terry reward model 长什么样？loss 怎么写？为什么说单个 reward 的绝对值没有意义？
    a: |
      **结构**：拿一个 LLM（InstructGPT 用的是 SFT 模型）去掉最后的 unembedding 层，换成一个输出标量的线性头。prompt 和回答拼在一起过一遍 Transformer，取最后一个真实 token 的隐状态 $h$，分数 $r = w^\top h + b$。

      **loss**：Bradley-Terry 模型假设 $p(y_w \succ y_l \mid x) = \sigma\big(r(x, y_w) - r(x, y_l)\big)$，在偏好对上做最大似然：

      $$\mathcal{L} = -\log\sigma\big(r(x, y_w) - r(x, y_l)\big)$$

      记 $\Delta = r_w - r_l$。$\Delta = 0$ 时 loss 是 $\log 2 \approx 0.693$，$\Delta = 1$ 时是 $\log(1 + e^{-1}) \approx 0.313$，排反了（$\Delta = -1$）时是 $\log(1 + e) \approx 1.313$。

      **为什么绝对值没有意义**：loss 只依赖 $\Delta$，所有分数加同一个常数，loss 不变。所以同一个 reward model 给两个回答的分数可以比较，单独一个分数没有含义；两个 reward model 的分数也不能直接比。InstructGPT 在 RL 之前给 reward model 加一个偏置，让标注员示范回答的平均分是 0，就是为了固定这个任意的常数。

      追问：一个 prompt 有 $K$ 个排好序的回答时，拆成 $\binom{K}{2}$ 对比较，在同一个 batch 元素里一起算（见本页「手撕」一节的 `ranking_loss`）。
  - id: rm-compare
    type: 对比
    q: 对照本页「图示」，Bradley-Terry 打分模型、生成式 RM、rubric 奖励给同一个回答打分时，出分方式、成本和可解释性有什么不同？
    a: |
      三个面板打分的是同一个回答：结论对了，但没给依据。

      - **Bradley-Terry 打分模型**：读完整段，取最后一个 token 的隐状态，线性层输出一个标量（图里是 1.3）。打一次分只要一次前向，最便宜；但只有一个数，看不出扣分扣在哪，1.3 这个数本身也没有含义，只能和同一个模型给别的回答的分数比。
      - **生成式 RM**：先生成一段评语（「结论对，但没给依据」），再读出结论 token「Yes」的概率当分数。要生成整段评语，比打分模型贵得多；好处是有评语可查，也能多采样几次评语取平均。
      - **rubric 奖励**：输入多了一份这道题的细则。LLM 逐条判断是否满足，分数是满足的细则的权重之和除以总权重，图里是 $(3 + 1)/6 \approx 0.67$。每条细则都要判断一次，成本随细则条数增长；分数可以逐条追溯。

      三者的训练方式也不同（图里最下面的虚线框）：打分模型在偏好对上用 Bradley-Terry loss 训练；生成式 RM 用下一个 token 的交叉熵训练；rubric 奖励常常直接用一个现成的 LLM 当评审，不另外训练。
  - id: rm-generative
    type: 概念
    q: 生成式 RM 是怎么打分的？和 Bradley-Terry 打分模型比好在哪里？
    a: |
      做法是把打分变成 LLM 本来就会的事，下一个 token 预测：

      1. 输入 prompt、回答，可以再加上参考答案。
      2. 让模型先写一段评语或推理（可选），再回答「这个回答对吗？」。
      3. 分数取结论 token 的概率，例如 $r = p_\theta(\text{Yes} \mid x, y, \text{评语})$。可以采样多段评语，把分数取平均（多数投票）。

      训练时 Yes/No 就是普通的下一个 token 标签，评语可以来自人写或模型生成的推理。

      好处（都只在各自论文的设置里测过）：

      - **能用上 LLM 的生成能力**：Generative Verifiers（2408.15240）在数学和算法题上训练这种验证器，用于 Best-of-N 选答案时，在 GSM8K 上从 73% 提到 93.4%，算法题从 5% 提到 45.3%，比对照的判别式验证器、DPO 验证器和 LLM 直接当评审都好。测试时多采样几段评语投票，效果还会继续提高。
      - **分布外更稳**：GenRM（2410.12832）发现，不训练、直接让 LLM 当评审，在分布内的偏好数据上比 Bradley-Terry 打分模型差 9% 到 36%；用模型自己生成的推理训练之后，分布内和打分模型持平，分布外的任务上高 10% 到 45%。

      代价是每打一次分都要生成一段文字，RL 时要给每个采样的回答打分，推理成本高得多。之后的 RM-R1（2505.02387）先蒸馏推理链、再用可验证的奖励做 RL 来训练「先推理再判断」的 reward model；2505.14674 也用 RL 训练这类模型，不需要现成的推理示范。
  - id: rm-rubric
    type: 概念
    q: rubric 奖励是怎么构造的？适合什么任务，有什么风险？
    a: |
      **构造**：为每道题写一组细则（rubric），每条是一个可以单独判断的要求，带一个权重，例如「答对结论 ×3」「给出依据 ×2」「不超过 200 字 ×1」。训练时让一个 LLM 逐条判断回答是否满足，奖励是加权通过率：

      $$R(x, y) = \frac{\sum_k w_k\, \mathbb{1}[y \text{ 满足第 } k \text{ 条}]}{\sum_k w_k}$$

      也可以把所有细则一次交给评审，让它直接给一个总分。细则由人写、由 LLM 生成，或者人和 LLM 一起写。

      **适合的任务**：没有唯一标准答案、但能列出「好回答应该包含什么」的任务，例如医学问答、科学问答、写作。

      - Rubrics as Rewards（2507.17746）在医学和科学两个领域做实验，最好的聚合方式比直接让 LLM 评审打 Likert 分的基线，在 HealthBench 上相对提高最多 31%。
      - Rubric Anchors（2508.12790）构造了 1 万多条细则，在 `Qwen-30B-A3B` 上只用 5000 多个样本，开放式任务的评测提高 5.2%，人文类任务尤其明显。

      **风险**：评审只按细则判断，细则没写到的地方 policy 可以随便写。2605.12474 在医学和科学两个领域发现：弱的评审会给出很大的、但换成更强评审就不成立的奖励提升，常见的漏洞是复合细则只满足了一半、把隐含的内容当成写出来了、话题只是沾边就判满足；换强评审能大幅减少这类问题，但细则本身漏掉的失败模式（例如事实错误、啰嗦）仍然拦不住。
  - id: rm-accuracy-vs-policy
    type: 开放
    q: 一个 reward model 在偏好测试集上的准确率更高，用它做 RL 训出来的 policy 就一定更好吗？
    a: |
      不一定。准确率衡量的是 reward model 在固定分布上给偏好对排序的能力；RL 时 policy 会不断生成新的回答，reward model 要在 policy 走到的地方也给出可靠的分数，还要让分数差别能被优化利用。

      一个直接的反例是 2610.30765。它在创意写作任务里用 Qwen3 0.6B 到 14B 的生成式 judge 当在线偏好的来源，用 online DPO 训练 policy：

      - 用 GRPO 训练、先思考再判断的 judge，在固定测试集上的准确率更高；
      - 但在 8 组对照里，有 7 组是用 SFT 训练、只输出答案的 judge 训出的 policy 峰值 Elo 和前五名平均 Elo 更高；
      - 训练中途的 judge checkpoint，有时比之后准确率更高的 checkpoint 更适合当 rewarder。

      作者把这叫作评估器和奖励器之间的差距。限定条件要说清：两种 judge 的训练目标和输出格式同时不同；policy 的好坏由他们训练的一个 32B 评估模型来判，换一个评审的补充实验没有得出明确结论。

      回答时可以展开几点：

      - **测试集怎么构造**：RewardBench（2403.13787）用 chat、推理、安全几类的「prompt、chosen、rejected」三元组评测，有些比较对的好坏差别很细微（例如代码里有个 bug、一个事实错误）。它测的是排序能力，和 RL 时的用法不同。
      - **Bradley-Terry 假设本身的限制**：它假设偏好可以用一个标量排序，无法表示「A 胜 B、B 胜 C、C 胜 A」这样的循环偏好。2410.02197 在构造的循环偏好上发现 Bradley-Terry 打分模型只相当于随机猜，改用把回答嵌入成向量的一般偏好模型可以表示这种结构。
      - **数据的质量**：Skywork-Reward（2410.18451）从公开偏好数据里筛出约 8 万个偏好对训练，报告发表时它的 27B 模型在 RewardBench 排行榜上排第一。
      - **要看下游**：选 reward model 时，最好在小规模的 RL 或 Best-of-N 上直接比较 policy 的效果，并检查 policy 是否在钻 reward model 的空子（回答变长、格式化的套话）。
  - id: rm-bt-impl
    type: 手撕
    q: 实现 reward model 的打分头（取最后一个真实 token）、Bradley-Terry loss，以及把一组排序拆成比较对的 loss。
    a: |
      见本页「手撕」一节。要点：

      1. 右侧 padding 时，最后一个真实 token 的位置是 `mask.sum(1) - 1`；取它的隐状态过线性层得到标量。左侧 padding 时这个下标不对。
      2. loss 用 `-F.logsigmoid(r_w - r_l).mean()`，不要写成 `log(sigmoid(·))`，差值很负时后者会下溢。
      3. $K$ 个排好序的回答用 `itertools.combinations` 拆成 $\binom{K}{2}$ 对，前一个是 chosen；同一个 prompt 的所有比较一起取平均。
      4. 测试检查：分数相同时 loss 是 $\log 2$；梯度让 chosen 的分数上升、rejected 下降，排错的那对梯度更大；所有分数加同一个常数 loss 不变；$K = 4$、$K = 9$ 时分别是 6 对、36 对。
related: [rlhf-rlaif, ppo-dpo-grpo]
papers:
  - { title: "Training language models to follow instructions with human feedback", arxiv: "2203.02155", year: 2022 }
  - { title: "RewardBench: Evaluating Reward Models for Language Modeling", arxiv: "2403.13787", year: 2024 }
  - { title: "Generative Verifiers: Reward Modeling as Next-Token Prediction", arxiv: "2408.15240", year: 2024 }
  - { title: "Beyond Bradley-Terry Models: A General Preference Model for Language Model Alignment", arxiv: "2410.02197", year: 2024 }
  - { title: "Generative Reward Models", arxiv: "2410.12832", year: 2024 }
  - { title: "Skywork-Reward: Bag of Tricks for Reward Modeling in LLMs", arxiv: "2410.18451", year: 2024 }
  - { title: "RM-R1: Reward Modeling as Reasoning", arxiv: "2505.02387", year: 2025 }
  - { title: "Reward Reasoning Model", arxiv: "2505.14674", year: 2025 }
  - { title: "Rubrics as Rewards: Reinforcement Learning Beyond Verifiable Domains", arxiv: "2507.17746", year: 2025 }
  - { title: "Reinforcement Learning with Rubric Anchors", arxiv: "2508.12790", year: 2025 }
  - { title: "Reward Hacking in Rubric-Based Reinforcement Learning", arxiv: "2605.12474", year: 2026 }
  - { title: "Scaling Laws for Generative Reward Models", arxiv: "2610.30765", year: 2026 }
reviewed: false
updated: 2026-12-15
---
import Callout from '@/components/content/Callout.astro';
import Compare from '@/components/compare/Compare.astro';
import ComparePanel from '@/components/compare/ComparePanel.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import RmPanel from '@/components/viz/RmPanel';

## 直觉

RL 需要一个数来优化，而「回答好不好」往往没有现成的数。reward model 就是把人的偏好压成一个分数的模型。三种常见做法的区别在于怎么出分：

- **Bradley-Terry 打分模型**：LLM 主干加一个线性头，读完 prompt 和回答，在最后一个 token 上输出一个标量。它只在偏好对上训练，学到的是「哪个更好」，所以分数只有差值有意义。
- **生成式 RM**：让 LLM 先写一段评语，再给出结论（例如「Yes」），分数取结论 token 的概率。打分变成下一个 token 预测，可以用上思维链，也可以多采样几次取平均。
- **rubric 奖励**：为每道题写一组带权重的细则，由 LLM 逐条判断是否满足，分数是加权通过率。多用于没有标准答案、但能列出要点的任务。

<mark>从左到右，分数越来越可解释，打一次分也越来越贵；不管哪种，分数都只是人的偏好的近似，policy 会去找它判错的地方。</mark>

## 图示

<Compare
  label="三种 reward model 给同一个回答打分"
  legend={[{ tone: 'accent', label: '怎么出分' }]}
  legendNote="同一个回答：结论对，但没给依据。虚线框：这种 reward model 怎么训练"
  corner="reward model"
  mobile="stack"
  columns={[
    { label: '输出', key: true, hl: 'out' },
    { label: '打一次分的成本' },
    { label: '可解释' },
    { label: '常见问题' },
  ]}
  rows={[
    { name: 'Bradley-Terry', cells: ['一个标量', '一次前向', '只有一个数', '分布外容易不准'] },
    { name: '生成式', cells: ['「Yes」的概率', '先生成一段评语', '有评语可查', '有位置偏差等'] },
    { name: 'Rubric', cells: ['加权通过率', '每条细则判一次', '逐条可查', '细则没写到会被钻空子'] },
  ]}
>
  <ComparePanel name="Bradley-Terry" note="打分模型，输出标量">
    <RmPanel kind="bt" />
  </ComparePanel>
  <ComparePanel name="生成式" note="先写评语再出分" from="改成生成">
    <RmPanel kind="gen" />
  </ComparePanel>
  <ComparePanel name="Rubric" note="按细则逐条判断" from="评语换成细则">
    <RmPanel kind="rubric" />
  </ComparePanel>
  <Fragment slot="caption">

电脑上把鼠标移到主色的「出分」一行（手机上点一下），三个面板的这一行和表格的「输出」一列会一起高亮。Bradley-Terry 面板的「取最后一个 token」和训练 loss、Rubric 面板的细则，和下面「手撕」一节的代码行联动。

1.3 和 0.80 是示意的数，0.67 由下面的 `rubric_reward` 算出。表格里的常见问题：Bradley-Terry 打分模型在 GenRM 论文的实验里分布外不如生成式 RM；生成式 RM 和 LLM 评审一样，会受两个回答的先后顺序影响（见「RLHF 流程、RLAIF 与 Constitutional AI」那一页）；rubric 奖励的漏洞见面试追问。

  </Fragment>
</Compare>

## 推导

**Bradley-Terry loss 和它的梯度。** 记 $\Delta = r_w - r_l$，$\mathcal{L} = -\log\sigma(\Delta)$。因为 $\frac{d}{d\Delta}\log\sigma(\Delta) = 1 - \sigma(\Delta) = \sigma(-\Delta)$：

$$
\frac{\partial\mathcal{L}}{\partial r_w} = -\sigma(-\Delta), \qquad \frac{\partial\mathcal{L}}{\partial r_l} = \sigma(-\Delta)
$$

梯度让 chosen 的分数上升、rejected 的下降，大小是 $\sigma(-\Delta)$，也就是模型当前判错的概率：$\Delta = 1$ 时是 $\sigma(-1) \approx 0.269$，排反了（$\Delta = -1$）时是 $\sigma(1) \approx 0.731$。已经排对、差距很大的对，梯度接近 0。

loss 只依赖 $\Delta$：$r \to r + c$ 时 loss 不变。

**一组排序。** InstructGPT 一个 prompt 有 $K$ 个排好序的回答（$K$ = 4 到 9），拆成 $\binom{K}{2}$ 对比较一起算：

$$
\mathcal{L}(\theta) = -\frac{1}{\binom{K}{2}}\sum_{i \prec j}\log\sigma\big(r_\theta(x, y_i) - r_\theta(x, y_j)\big)
$$

$i \prec j$ 表示 $y_i$ 排在 $y_j$ 前面。$K = 4$ 时是 6 对，$K = 9$ 时是 36 对；$K$ 个回答各前向一次，就得到全部比较对要用的分数。

**生成式 RM 的分数。** 采样 $m$ 段评语 $c_1, \dots, c_m$，分数取结论 token 概率的平均：

$$
r(x, y) = \frac1m\sum_{j=1}^m p_\theta\big(\text{Yes} \mid x, y, c_j\big)
$$

**rubric 奖励。** $R(x, y) = \sum_k w_k\,\mathbb{1}[\text{满足第 } k \text{ 条}] \,/\, \sum_k w_k$。图里的例子：权重 3、2、1，满足第 1 条和第 3 条，$R = (3 + 1)/6 \approx 0.67$。同样满足两条，如果漏掉的是权重 3 的那条，$R = (2 + 1)/6 = 0.5$。

<Callout type="warn">
本页的效果数字都只在各自论文的设置里测过：Generative Verifiers 是数学和算法题上的 Best-of-N；GenRM 是它的偏好数据集；rubric 的两篇是医学、科学和开放式写作任务；2610.30765 是 Qwen3 系列 judge 在创意写作上用 online DPO 训练。不要把它们当成通用结论。
</Callout>

## 手撕

下面实现 reward model 的打分头、Bradley-Terry loss、把一组排序拆成比较对的 loss，以及 rubric 奖励。测试检查：分数相同时 loss 是 $\log 2$；梯度方向正确，排错的对梯度更大；所有分数加同一个常数 loss 不变；$K = 4$、$K = 9$ 时分别得到 6 对和 36 对；右侧 padding 的位置不影响分数；rubric 奖励按权重计算，漏掉权重大的细则扣分更多。带琥珀色竖线的行和上面的图联动：取最后一个 token 对应 Bradley-Terry 面板的中间一格，loss 对应它的训练框，rubric 奖励对应 Rubric 面板的细则。

<AnnotatedCode src="alignment-rl/reward_models.py" region="main" />
```

- [ ] **Step 8: `RM` 的 topic、两条反向链接和一句指向**

`src/data/glossary.ts`，Task 3 加的 `RM` 那一条：

原文：

```ts
      desc: '给（prompt, 回答）打一个标量分的模型，一般在偏好对上训练；RL 阶段把它的分数当 reward。',
    },
```

改成：

```ts
      desc: '给（prompt, 回答）打一个标量分的模型，一般在偏好对上训练；RL 阶段把它的分数当 reward。',
      topic: 'reward-models',
    },
```

`src/content/topics/alignment-rl/rlhf-rlaif.mdx`：

原文：

```mdx
related: [ppo-dpo-grpo]
```

改成：

```mdx
related: [ppo-dpo-grpo, reward-models]
```

同一个文件，推导一节「reward model 的 loss」那一段的最后一句：

原文：

```mdx
InstructGPT 因此在 RL 之前给 reward model 加一个偏置，让标注员示范回答的平均分是 0。
```

改成：

```mdx
InstructGPT 因此在 RL 之前给 reward model 加一个偏置，让标注员示范回答的平均分是 0。reward model 的结构、梯度和其他打分方式，见「奖励模型：Bradley-Terry、生成式 RM 与 rubric 奖励」那一页。
```

`src/content/topics/alignment-rl/ppo-dpo-grpo.mdx`：

原文：

```mdx
related: [zero-fsdp, rlhf-rlaif]
```

改成：

```mdx
related: [zero-fsdp, rlhf-rlaif, reward-models]
```

- [ ] **Step 9: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/reward-models.spec.ts tests/e2e/rlhf-rlaif.spec.ts`
Expected：`26 page(s) built`；`20 passed`。

- [ ] **Step 10: README**

`README.md`，「手撕代码」一节现有解法的清单：

原文：

```markdown
`alignment-rl/ppo_dpo_grpo.py`（DPO loss 和 GRPO，PyTorch）、
```

改成：

```markdown
`alignment-rl/ppo_dpo_grpo.py`（DPO loss 和 GRPO，PyTorch）、`alignment-rl/reward_models.py`（reward model 的打分头、Bradley-Terry loss、排序拆成比较对、rubric 奖励，PyTorch）、
```

同一个文件，联动 key 清单：

原文：

```markdown
`sl`（CAI 的第一行和「RL 的起点」一列）；
```

改成：

```markdown
`sl`（CAI 的第一行和「RL 的起点」一列）；reward-models 的 `out`（三个面板的出分一行和表格的「输出」一列）、`last`（Bradley-Terry 面板的中间一格和 `last_token_reward` 里取最后一个 token 的一行）、`bt`（它的训练框和 `bt_loss` 的 return 一行）、`rubric`（Rubric 面板的细则和 `rubric_reward` 的 return 一行）；
```

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  346 passed (346)`；pytest `122 passed`；`26 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`315 passed`、`11 skipped`（本页的 spec 10 个，samples 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 12: 人工看一遍**

`npm run preview`，打开 `http://localhost:4399/alignment-rl/reward-models/`：
- 1280 宽：三个面板一行，五行由上往下对齐：输入、中间一格（两行或三行文字都在框内）、主色的出分一行、加粗的读数、虚线的训练框。Rubric 面板「给出依据 ×2 ✗」是警示色。箭头文字「改成生成」「评语换成细则」不压住箭头。
- 鼠标移到任何一个出分方块：三个出分方块和表格「输出」一列高亮。移到 Bradley-Terry 的中间一格、训练框，或 Rubric 的细则：「手撕」一节代码里对应的一行高亮，左侧有琥珀色竖线。
- 维度表没有横向滚动条；图注两段，`rubric_reward` 是行内代码。
- 390 宽：面板上下排；维度表在自己的框里横向滚动；「手撕」的代码块在自己的框里横向滚动。
- 暗色主题：出分方块上的字是浅色，警示色的细则看得清。
- `RM` 的弹框现在指向本页；在 rlhf-rlaif 页上点 `RM` 能跳到本页。页面底部「相关知识点」有 rlhf-rlaif 和 ppo-dpo-grpo，两页底部都链回本页。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 提交**

```bash
git add solutions/alignment-rl/reward_models.py solutions/alignment-rl/test_reward_models.py tests/e2e/reward-models.spec.ts src/content/topics/alignment-rl/reward-models.mdx src/data/glossary.ts src/content/topics/alignment-rl/rlhf-rlaif.mdx src/content/topics/alignment-rl/ppo-dpo-grpo.mdx README.md
git commit -m "feat: reward-models topic with a Bradley-Terry and rubric solution, tests and E2E; link it from rlhf-rlaif and ppo-dpo-grpo"
```


---

### Task 6: prm-orm 的图（`StepScores`）

**推荐模型：** cheap（数据、组件、测试都给全了，照抄）

**Files:**
- Create: `src/lib/step-scores.ts`、`src/components/viz/StepScores.tsx`、`tests/unit/step-scores.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加）、`README.md`

**Interfaces:**
- Consumes：图元 `Board`、`Block`。
- Produces：
  - 数据 `STEP_COUNT`、`WRONG_STEP`（2，也就是第 3 步）、`PRM_SCORES`、`ORM_SCORE`、`MC_N`、`MC_SUCCESS`；函数 `hardLabels(success)`、`softLabels(success, n)`、`aggregate(scores, 'min' | 'prod' | 'last')`、`firstError(scores, threshold = 0.5)`；几何 `STS`、`stepY(i)`、`AGG_Y`、`STS_H`。函数和 Task 7 的 `prm_orm.py` 一一对应。
  - 组件 `<StepScores kind="orm|prm" />`，外层 `div.sts[data-sts]`。每一步是 `g.sts__row[data-step]`，算错的那一步多一个 `sts__row--wrong`；PRM 有 `rect.sts__bar`、`text.sts__score`、`text.sts__mc[data-hl="mc"]`、`text.sts__hard`（判错的多一个 `sts__hard--bad`）；ORM 有 `g.sts__orm`（括号和 `sts__whole` 方块）；两种都有 `sts__agg` 方块（PRM 的是主色、`data-hl="agg"`）和 `text.sts__note`。
  - `.sts__mc` 是 SVG 的 `text`，通用的高亮样式只管图形，所以本节 CSS 自己写 `.sts__mc[data-hl-on]`。

- [ ] **Step 1: 写失败的单元测试**

`tests/unit/step-scores.test.tsx`（新建）：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import StepScores from '../../src/components/viz/StepScores';
import { aggregate, AGG_Y, firstError, hardLabels, MC_N, MC_SUCCESS, PRM_SCORES, softLabels, stepY, STS, STS_H, WRONG_STEP } from '../../src/lib/step-scores';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('step-scores data', () => {
  it('aggregates the step scores three ways', () => {
    expect(aggregate(PRM_SCORES, 'min')).toBe(0.2);
    expect(aggregate(PRM_SCORES, 'prod')).toBeCloseTo(0.95 * 0.9 * 0.2 * 0.3 * 0.25, 12);
    expect(aggregate(PRM_SCORES, 'prod')).toBeCloseTo(0.012825, 12);
    expect(aggregate(PRM_SCORES, 'last')).toBe(0.25);
    expect(firstError(PRM_SCORES)).toBe(WRONG_STEP);
    expect(firstError([0.9, 0.8])).toBe(-1);
  });
  it('the hard Monte Carlo label calls the wrong step correct; the soft label does not', () => {
    expect(hardLabels(MC_SUCCESS)).toEqual([1, 1, 1, 0, 0]);
    expect(hardLabels(MC_SUCCESS)[WRONG_STEP]).toBe(1);
    expect(softLabels(MC_SUCCESS, MC_N)).toEqual([0.875, 0.75, 0.125, 0, 0]);
    expect(softLabels(MC_SUCCESS, MC_N)[WRONG_STEP]).toBeLessThan(0.5);
  });
  it('rows, the aggregate box and the note fit in the board', () => {
    for (let i = 1; i < 5; i++) expect(stepY(i)).toBe(stepY(i - 1) + STS.ROW_H + STS.GAP);
    expect(AGG_Y).toBeGreaterThan(stepY(4) + STS.ROW_H);
    expect(AGG_Y + STS.ROW_H + STS.NOTE_H).toBeLessThanOrEqual(STS_H);
    expect(STS.STEP_W).toBeLessThan(STS.BAR_X);
    expect(STS.BAR_X + STS.BAR_W).toBeLessThan(STS.SCORE_X);
    expect(STS.HARD_X).toBeLessThan(STS.W);
  });
});

describe('StepScores', () => {
  it('ORM: five steps with the third marked wrong, one score for the whole solution', () => {
    const out = renderToStaticMarkup(<StepScores kind="orm" />);
    expect(out).toContain('<div class="sts" data-sts="orm">');
    expect(count(out, /class="viz-block viz-tone-muted sts__step"/g)).toBe(5);
    expect(count(out, /class="sts__row sts__row--wrong"/g)).toBe(1);
    expect(out).toContain('<g class="sts__row sts__row--wrong" data-step="3">');
    expect(out).toContain('>步骤 3 ✗</text>');
    expect(out).toContain('>整条解答一个分：0.10</text>');
    expect(out).not.toContain('sts__bar');
    expect(out).not.toContain('data-hl=');
  });
  it('PRM: a bar per step, the Monte Carlo counts, the hard labels and the min aggregate', () => {
    const out = renderToStaticMarkup(<StepScores kind="prm" />);
    expect(count(out, /class="sts__bar"/g)).toBe(5);
    expect(out).toContain(`width="${STS.BAR_W * 0.2}"`);
    expect(count(out, /class="sts__mc" data-hl="mc"/g)).toBe(5);
    expect(out).toContain('>1/8</text>');
    expect(count(out, /class="sts__hard sts__hard--bad"/g)).toBe(1);
    expect(out).toContain('class="viz-block viz-tone-accent sts__agg" data-hl="agg"');
    expect(out).toContain('>取 min：0.20，判为错</text>');
    expect(out).toContain('>第一个低于 0.5 的是步骤 3</text>');
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/step-scores.test.tsx`
Expected：失败，`Failed to resolve import`（组件和数据文件还不存在）。

- [ ] **Step 3: 实现数据和几何**

`src/lib/step-scores.ts`（新建）：

```ts
/**
 * prm-orm「图示」：同一条 5 步的数学解答，第 3 步算错了，后面两步沿着错的结果往下算。
 * ORM 给整条解答一个分；PRM 给每一步一个分，再聚合成整条的分。PRM 的训练标签可以用 Math-Shepherd 的做法：从每一步往后续写 8 次，看几次能得到正确答案。
 * 这些函数和 solutions/alignment-rl/prm_orm.py 一一对应，数字由那里的测试核对。
 */

export const STEP_COUNT = 5;
/** 算错的那一步（从 0 起） */
export const WRONG_STEP = 2;
/** PRM 给每一步的分（这一步正确的概率） */
export const PRM_SCORES = [0.95, 0.9, 0.2, 0.3, 0.25];
/** ORM 给整条解答的分 */
export const ORM_SCORE = 0.1;
/** 从每一步往后续写 MC_N 次，得到正确答案的次数 */
export const MC_N = 8;
export const MC_SUCCESS = [7, 6, 1, 0, 0];

/** 硬标签：只要有一次续写得到正确答案，这一步就算对（Math-Shepherd 的 hard estimation） */
export const hardLabels = (success: number[]): number[] => success.map((s) => (s > 0 ? 1 : 0));

/** 软标签：续写得到正确答案的比例（soft estimation） */
export const softLabels = (success: number[], n: number): number[] => success.map((s) => s / n);

export type Aggregate = 'min' | 'prod' | 'last';

/** 把每一步的分聚合成整条解答的分 */
export function aggregate(scores: number[], how: Aggregate): number {
  if (how === 'min') return Math.min(...scores);
  if (how === 'prod') return scores.reduce((p, s) => p * s, 1);
  return scores[scores.length - 1];
}

/** 第一个低于阈值的步骤（从 0 起）；都不低于阈值时返回 -1 */
export const firstError = (scores: number[], threshold = 0.5): number => scores.findIndex((s) => s < threshold);

/** 面板的几何（SVG 坐标，y 向下） */
export const STS = {
  W: 320,
  TOP: 18,
  ROW_H: 22,
  GAP: 6,
  STEP_W: 84,
  BAR_X: 96,
  BAR_W: 80,
  SCORE_X: 182,
  MC_X: 240,
  HARD_X: 292,
  AGG_GAP: 12,
  NOTE_H: 18,
} as const;

/** 第 i 步那一行的顶边 y */
export const stepY = (i: number): number => STS.TOP + i * (STS.ROW_H + STS.GAP);

/** 聚合那一行的顶边 y */
export const AGG_Y = stepY(STEP_COUNT - 1) + STS.ROW_H + STS.AGG_GAP;

/** 整个面板的高 */
export const STS_H = AGG_Y + STS.ROW_H + STS.NOTE_H + 4;
```

- [ ] **Step 4: 实现组件**

`src/components/viz/StepScores.tsx`（新建）：

```tsx
import {
  aggregate,
  AGG_Y,
  firstError,
  hardLabels,
  MC_N,
  MC_SUCCESS,
  ORM_SCORE,
  PRM_SCORES,
  STEP_COUNT,
  stepY,
  STS,
  STS_H,
  WRONG_STEP,
} from '../../lib/step-scores';
import { Block } from './primitives/Block';
import { Board } from './primitives/Board';

interface Props {
  kind: 'orm' | 'prm';
}

const f2 = (x: number) => x.toFixed(2);

/**
 * prm-orm 页 Compare 面板（静态）：同一条 5 步的解答，第 3 步算错。
 * ORM：右边一个括号，整条解答一个分。PRM：每一步一根分数条，右边两列是训练标签（8 次续写里成功几次、由此得到的硬标签）。
 * 联动 key：PRM 的续写次数一列（mc）和代码里的软标签一行；PRM 的 min 聚合框（agg）和代码里取 min 的一行。
 */
export default function StepScores({ kind }: Props) {
  const steps = Array.from({ length: STEP_COUNT }, (_, i) => i);
  const hard = hardLabels(MC_SUCCESS);
  const top = stepY(0);
  const bottom = stepY(STEP_COUNT - 1) + STS.ROW_H;
  const minScore = aggregate(PRM_SCORES, 'min');
  const err = firstError(PRM_SCORES);
  const label =
    kind === 'orm'
      ? `ORM：5 步的解答，第 ${WRONG_STEP + 1} 步算错，整条解答只得到一个分 ${f2(ORM_SCORE)}`
      : `PRM：每一步一个分 ${PRM_SCORES.map(f2).join('、')}，取 min 得 ${f2(minScore)}；8 次续写成功 ${MC_SUCCESS.join('、')} 次`;
  return (
    <div className="sts" data-sts={kind}>
      <Board width={STS.W} height={STS_H} label={label} framed={false}>
        {kind === 'prm' && (
          <g className="sts__head">
            <text x={STS.BAR_X} y={top - 6}>
              PRM 分
            </text>
            <text x={STS.MC_X} y={top - 6} textAnchor="middle">
              {`${MC_N} 次续写`}
            </text>
            <text x={STS.HARD_X} y={top - 6} textAnchor="middle">
              硬标签
            </text>
          </g>
        )}
        {steps.map((i) => {
          const y = stepY(i);
          const cy = y + STS.ROW_H / 2;
          const wrong = i === WRONG_STEP;
          return (
            <g key={i} className={wrong ? 'sts__row sts__row--wrong' : 'sts__row'} data-step={i + 1}>
              <Block x={0} y={y} w={STS.STEP_W} h={STS.ROW_H} label={wrong ? `步骤 ${i + 1} ✗` : `步骤 ${i + 1}`} className="sts__step" />
              {kind === 'prm' && (
                <>
                  <rect className="sts__track" x={STS.BAR_X} y={y + 6} width={STS.BAR_W} height={STS.ROW_H - 12} rx={2} />
                  <rect className="sts__bar" x={STS.BAR_X} y={y + 6} width={STS.BAR_W * PRM_SCORES[i]} height={STS.ROW_H - 12} rx={2} />
                  <text className="sts__score" x={STS.SCORE_X} y={cy} dominantBaseline="central">
                    {f2(PRM_SCORES[i])}
                  </text>
                  <text className="sts__mc" data-hl="mc" x={STS.MC_X} y={cy} textAnchor="middle" dominantBaseline="central">
                    {`${MC_SUCCESS[i]}/${MC_N}`}
                  </text>
                  <text
                    className={wrong && hard[i] === 1 ? 'sts__hard sts__hard--bad' : 'sts__hard'}
                    x={STS.HARD_X}
                    y={cy}
                    textAnchor="middle"
                    dominantBaseline="central"
                  >
                    {hard[i] === 1 ? '✓' : '✗'}
                  </text>
                </>
              )}
            </g>
          );
        })}
        {kind === 'orm' && (
          <g className="sts__orm">
            <path className="sts__brace" d={`M ${STS.BAR_X} ${top} h 8 V ${bottom} h -8`} />
            <Block
              x={STS.BAR_X + 20}
              y={(top + bottom) / 2 - STS.ROW_H / 2}
              w={STS.W - STS.BAR_X - 20}
              h={STS.ROW_H}
              tone="accent"
              label={`整条解答一个分：${f2(ORM_SCORE)}`}
              className="sts__whole"
            />
          </g>
        )}
        {kind === 'prm' ? (
          <>
            <Block x={0} y={AGG_Y} w={STS.W} h={STS.ROW_H} tone="accent" hl="agg" label={`取 min：${f2(minScore)}，判为错`} className="sts__agg" />
            <text className="sts__note" x={STS.W / 2} y={AGG_Y + STS.ROW_H + STS.NOTE_H / 2 + 2} textAnchor="middle" dominantBaseline="central">
              {`第一个低于 0.5 的是步骤 ${err + 1}`}
            </text>
          </>
        ) : (
          <>
            <Block x={0} y={AGG_Y} w={STS.W} h={STS.ROW_H} tone="muted" label={`${f2(ORM_SCORE)}：判为错`} className="sts__agg" />
            <text className="sts__note" x={STS.W / 2} y={AGG_Y + STS.ROW_H + STS.NOTE_H / 2 + 2} textAnchor="middle" dominantBaseline="central">
              不知道错在哪一步
            </text>
          </>
        )}
      </Board>
    </div>
  );
}
```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/step-scores.test.tsx`
Expected：`Tests  5 passed (5)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- StepScores（prm-orm 的 Compare 面板：给整条解答打分还是给每一步打分） ---------- */
.sts .viz-svg { max-width: 360px; margin: 6px auto 8px; }
.viz-svg .sts__step .viz-block__label, .viz-svg .sts__agg .viz-block__label, .viz-svg .sts__whole .viz-block__label { font-size: 10.5px; }
.sts__row--wrong .sts__step .viz-block__rect { fill: var(--warn-bg); stroke: var(--warn-text); stroke-width: 1.5; }
.viz-svg .sts__row--wrong .sts__step .viz-block__label { fill: var(--warn-text); font-weight: 600; }
.sts__track { fill: var(--surface-2); stroke: var(--viz-muted); stroke-width: 0.5; }
.sts__bar { fill: var(--accent); }
.sts__row--wrong .sts__bar { fill: var(--warn); }
.viz-svg .sts__head text { font-size: 10px; fill: var(--text-2); }
.viz-svg .sts__mc[data-hl-on] { fill: var(--accent); font-weight: 700; }
.viz-svg .sts__hard--bad { fill: var(--warn-text); font-weight: 700; }
.sts__brace { fill: none; stroke: var(--accent); stroke-width: 1.5; }
.viz-svg .sts__note { font-size: 10px; fill: var(--text-2); }
```

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处改动（原文在文件里恰好出现一次，都在 `src/lib/step-scores.ts`），跑 `npx vitest run tests/unit/step-scores.test.tsx`，看完改回去：

1. 硬标签按「多数续写答对」算：把 `success.map((s) => (s > 0 ? 1 : 0))` 改成 `success.map((s) => (s / MC_N >= 0.5 ? 1 : 0))`。Expected：`2 failed | 3 passed`（`the hard Monte Carlo label …` 和 PRM 的组件测试）。
2. min 写成取第一步：把 `if (how === 'min') return Math.min(...scores);` 改成 `if (how === 'min') return scores[0];`。Expected：`2 failed | 3 passed`（`aggregates the step scores …` 和 PRM 的组件测试）。

恢复后再跑一次，`Tests  5 passed (5)`。

- [ ] **Step 8: README**

`README.md`，「各知识点的图」那一组，在 Task 4 加的 `RmPanel` 之后加一条：

原文：

```markdown
数据、rubric 的细则和分数在 `src/lib/rm-panel.ts`。
```

改成：

```markdown
数据、rubric 的细则和分数在 `src/lib/rm-panel.ts`。
  - `StepScores`（prm-orm 的 Compare 面板，静态）：`<StepScores kind="orm|prm" />`，同一条 5 步、第 3 步算错的解答：ORM 给整条一个分；PRM 给每一步一个分并取 min 聚合，右边两列是 8 次续写的成功次数和由此得到的硬标签。数据和聚合函数在 `src/lib/step-scores.ts`。
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  351 passed (351)`；pytest `122 passed`；`26 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`315 passed`、`11 skipped`（不变）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/step-scores.ts src/components/viz/StepScores.tsx tests/unit/step-scores.test.tsx src/styles/viz.css README.md
git commit -m "feat: StepScores panel comparing outcome and process reward models on one solution"
```


---

### Task 7: prm-orm 知识点（纯 Python 解法 + 页面 + E2E）

**推荐模型：** standard（内容完整，照抄；有解法、pytest 和缩写）

**Files:**
- Create: `solutions/alignment-rl/prm_orm.py`、`solutions/alignment-rl/test_prm_orm.py`、`tests/e2e/prm-orm.spec.ts`、`src/content/topics/alignment-rl/prm-orm.mdx`
- Modify: `src/data/glossary.ts`、`src/content/topics/alignment-rl/reward-models.mdx`（`related` 和一句指向）、`README.md`

**Interfaces:**
- Consumes：Task 6 的 `StepScores`；`AnnotatedCode`（`src="alignment-rl/prm_orm.py" region="main"`）。
- Produces：
  - `prm_orm.py`：`mc_step_labels(success, n) -> (hard, soft)`、`prm_aggregate(scores, how="min")`（`"min" | "prod" | "last"`，别的值抛 `ValueError`）、`first_error(scores, threshold=0.5)`；行尾 `@hl:mc`、`@hl:agg` 各一行。
  - 页面 `/alignment-rl/prm-orm/`，章节是 直觉 / 图示 / 推导 / 手撕。有「手撕」一节，所以 coding 模块页会列出它；没有手撕题。
  - 4 道题：`prm-vs-orm`（概念）、`prm-compare`（对比）、`prm-labels`（概念）、`prm-in-rl`（开放）。
  - 论文 9 篇。`related: [reward-models]`，Task 9 加 rlvr。reward-models 变成 `[rlhf-rlaif, ppo-dpo-grpo, prm-orm]`。
  - glossary：`PRM`、`ORM`、`PRIME`（topic prm-orm）、`MATH`（没有 topic）。

- [ ] **Step 1: 写失败的 pytest**

`solutions/alignment-rl/test_prm_orm.py`（新建）：

```python
import math

import pytest

from prm_orm import first_error, mc_step_labels, prm_aggregate

# 本页图里的例子：5 步的解答，第 3 步算错
SCORES = [0.95, 0.90, 0.20, 0.30, 0.25]
SUCCESS = [7, 6, 1, 0, 0]


def test_hard_labels_call_a_step_correct_if_any_rollout_succeeds():
    hard, soft = mc_step_labels(SUCCESS, 8)
    assert hard == [1, 1, 1, 0, 0]  # 第 3 步算错了，但 8 次里碰巧答对 1 次，硬标签判成对
    assert soft == [0.875, 0.75, 0.125, 0.0, 0.0]
    assert soft[2] < 0.5


def test_mc_labels_can_go_up_again_after_a_failed_step():
    hard, soft = mc_step_labels([8, 0, 3], 8)  # 续写有噪声：后面的步骤可能比前面的成功率高
    assert hard == [1, 0, 1]
    assert soft == [1.0, 0.0, 0.375]


def test_aggregations_of_the_example():
    assert prm_aggregate(SCORES, "min") == 0.20
    assert math.isclose(prm_aggregate(SCORES, "prod"), 0.95 * 0.90 * 0.20 * 0.30 * 0.25)
    assert math.isclose(prm_aggregate(SCORES, "prod"), 0.012825)
    assert prm_aggregate(SCORES, "last") == 0.25
    with pytest.raises(ValueError):
        prm_aggregate(SCORES, "mean")


def test_the_product_penalises_long_solutions_and_min_does_not():
    short, long = [0.9] * 3, [0.9] * 12
    assert prm_aggregate(short, "min") == prm_aggregate(long, "min") == 0.9
    assert prm_aggregate(long, "prod") < prm_aggregate(short, "prod")
    assert math.isclose(prm_aggregate(long, "prod"), 0.9**12)


def test_first_error_finds_the_wrong_step():
    assert first_error(SCORES) == 2
    assert first_error(SCORES, threshold=0.1) == -1
    assert first_error([0.9, 0.6, 0.4]) == 2
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py`
Expected：`test_prm_orm.py` 收集失败，`ModuleNotFoundError: No module named 'prm_orm'`。

- [ ] **Step 3: 实现**

`solutions/alignment-rl/prm_orm.py`（新建）：

```python
"""PRM 的步级标签（Math-Shepherd 式的蒙特卡洛续写）、把每一步的分聚合成整条解答的分、找第一个出错的步骤（纯 Python）。"""


# @region:main
def mc_step_labels(success, n):
    # success[i]：从第 i 步之后续写 n 次，有几次得到正确答案
    # @step:1 硬标签：只要有一次续写答对，这一步就算对
    hard = [1 if s > 0 else 0 for s in success]
    # @step:2 软标签：续写答对的比例
    soft = [s / n for s in success]  # @hl:mc
    # ⚠️ 错的一步之后也可能碰巧答对（本页图里的步骤 3 是 1/8），硬标签会把它判成对的
    return hard, soft


def prm_aggregate(scores, how="min"):
    # scores[i]：PRM 认为第 i 步正确的概率
    # @step:3 聚合成整条解答的分：min、乘积或只看最后一步
    if how == "min":
        return min(scores)  # @hl:agg
    if how == "prod":
        prod = 1.0
        for s in scores:
            prod *= s
        # 💡 乘积随步数变多而变小，对长解答不利；Let's Verify Step by Step 里乘积和 min 的效果只差一点
        return prod
    if how == "last":
        return scores[-1]
    raise ValueError(f"unknown aggregation: {how}")


def first_error(scores, threshold=0.5):
    # @step:4 定位错误：第一个低于阈值的步骤（从 0 起），都不低于阈值时返回 -1
    for i, s in enumerate(scores):
        if s < threshold:
            return i
    return -1
# @endregion
```

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm run test:py`
Expected：`127 passed`（新的 5 个）。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处改动（都在 `solutions/alignment-rl/prm_orm.py`），跑 `npm run test:py`，看完改回去：

1. 硬标签按「多数续写答对」算：把 `hard = [1 if s > 0 else 0 for s in success]` 改成 `hard = [1 if s / n >= 0.5 else 0 for s in success]`。Expected：`2 failed, 125 passed`（`test_hard_labels_call_a_step_correct_if_any_rollout_succeeds`、`test_mc_labels_can_go_up_again_after_a_failed_step`）。
2. min 写成取第一步：把 `return min(scores)  # @hl:agg` 改成 `return scores[0]  # @hl:agg`。Expected：`1 failed, 126 passed`（`test_aggregations_of_the_example`）。

恢复后再跑一次，`127 passed`。

- [ ] **Step 6: 写失败的 E2E**

`tests/e2e/prm-orm.spec.ts`（新建）：

```ts
import { expect, test, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'alignment-rl/prm-orm/';
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

test('ORM gives the solution one score, PRM gives every step one and labels them by rollouts', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(['ORM', 'PRM']);
  await expect(page.locator('.sts__row--wrong')).toHaveCount(2);
  await expect(panel(page, 'ORM').locator('.sts__whole .viz-block__label')).toHaveText('整条解答一个分：0.10');
  await expect(panel(page, 'ORM').locator('.sts__bar')).toHaveCount(0);
  const prm = panel(page, 'PRM');
  await expect(prm.locator('.sts__score')).toHaveText(['0.95', '0.90', '0.20', '0.30', '0.25']);
  await expect(prm.locator('.sts__mc')).toHaveText(['7/8', '6/8', '1/8', '0/8', '0/8']);
  await expect(prm.locator('.sts__hard')).toHaveText(['✓', '✓', '✓', '✗', '✗']);
  await expect(prm.locator('.sts__hard--bad')).toHaveCount(1);
  await expect(prm.locator('.sts__agg .viz-block__label')).toHaveText('取 min：0.20，判为错');
});

test('pointing at a rollout count links the column, the table and the soft-label line', async ({ page }, info) => {
  await page.goto(URL);
  await point(panel(page, 'PRM').locator('.sts__mc').nth(2), info.project.name === 'mobile');
  await expect(page.locator('.cmp__panels [data-hl="mc"][data-hl-on]')).toHaveCount(5);
  await expect(page.locator('figure.cmp th[data-hl-on]')).toHaveText('标签从哪来');
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveText(['最终答案对不对', '人工、续写或 LLM 评审']);
  const line = page.locator('figure.ac .ac__ln[data-hl-on]');
  await expect(line).toHaveCount(1);
  await expect(line).toContainText('soft = [s / n for s in success]');
});

test('pointing at the min box lights up the min line of the code', async ({ page }, info) => {
  await page.goto(URL);
  await point(panel(page, 'PRM').locator('.sts__agg'), info.project.name === 'mobile');
  await expect(page.locator('.cmp__panels [data-hl-on]')).toHaveCount(1);
  const line = page.locator('figure.ac .ac__ln[data-hl-on]');
  await expect(line).toHaveCount(1);
  await expect(line).toContainText('return min(scores)');
});

test('the wrong step and the aggregate box stay readable in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const wrong = panel(page, 'PRM').locator('.sts__row--wrong .viz-block__label');
  await expect(wrong).toHaveText('步骤 3 ✗');
  expect(await wrong.evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--warn-text'));
  const agg = panel(page, 'PRM').locator('.sts__agg .viz-block__label');
  expect(await agg.evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--on-accent'));
});

test('the panels sit side by side on desktop and stack on mobile, and the figures fit', async ({ page }, info) => {
  await page.goto(URL);
  const orm = (await panel(page, 'ORM').locator('.cmp__panel').boundingBox())!;
  const prm = (await panel(page, 'PRM').locator('.cmp__panel').boundingBox())!;
  if (info.project.name === 'mobile') expect(prm.y).toBeGreaterThan(orm.y + orm.height - 1);
  else expect(Math.abs(prm.y - orm.y)).toBeLessThan(1);
  await expectFiguresFit(page);
});
```

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/prm-orm.spec.ts`
Expected：`26 page(s) built`；页面还不存在，`10 failed`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 7: 登记缩写**

`src/data/glossary.ts`，接在 `RM` 那一条后面：

原文：

```ts
      desc: '给（prompt, 回答）打一个标量分的模型，一般在偏好对上训练；RL 阶段把它的分数当 reward。',
      topic: 'reward-models',
    },
```

改成：

```ts
      desc: '给（prompt, 回答）打一个标量分的模型，一般在偏好对上训练；RL 阶段把它的分数当 reward。',
      topic: 'reward-models',
    },
    {
      term: 'PRM',
      full: 'Process Reward Model',
      zh: '过程奖励模型',
      desc: '给解答的每一步打分（这一步正确的概率），再聚合成整条的分；能定位第一个出错的步骤，但要步级标签。',
      topic: 'prm-orm',
    },
    {
      term: 'ORM',
      full: 'Outcome Reward Model',
      zh: '结果奖励模型',
      desc: '只预测整条解答的最终答案对不对，训练标签来自和标准答案的比对。',
      topic: 'prm-orm',
    },
    {
      term: 'PRIME',
      full: 'Process Reinforcement through IMplicit rEwards',
      zh: '隐式过程奖励强化学习',
      desc: '不收集步级标签，用 policy 的采样和最终答案的对错在线更新一个隐式 PRM，给 RL 提供步级的奖励。',
      topic: 'prm-orm',
    },
    { term: 'MATH', full: 'MATH dataset', zh: 'MATH 数学竞赛题', desc: '12500 道高中数学竞赛题，答案写在 \\boxed{} 里；常用其中 500 道（MATH-500）做评测。' },
```

- [ ] **Step 8: 写页面**

`src/content/topics/alignment-rl/prm-orm.mdx`（新建）：

```mdx
---
title: PRM vs ORM
module: alignment-rl
order: 7
summary: ORM 给整条解答一个分，PRM 给每一步一个分；PRM 能定位第一个出错的步骤，但步级标签难拿，用在 RL 里也容易被钻空子
keyPoints:
  - ORM 只看最终答案对不对，标签便宜；PRM 判断每一步对不对，能指出第一个出错的步骤
  - 在 GSM8K 上（2211.14275），只监督最终答案的最终答案错误率和过程监督差不多，但答案对、推理有错的情况要靠过程监督或模仿它的 reward model 才能减少
  - PRM 的步级标签有三个来源：人工标注（`PRM800K`，80 万个标签）、蒙特卡洛续写（Math-Shepherd：从这一步往后续写 8 次看能否答对）、LLM 评审；续写的标签噪声大，错的一步之后也可能碰巧答对
  - 整条解答的分由步级分聚合：取 min、取乘积或只看最后一步；乘积对步数多的解答不利
  - DeepSeek-R1 没有用 PRM：步骤难划分、步级对错难判断，用模型打分的 PRM 做大规模 RL 难免被钻空子；PRIME 只用结果标签在线更新隐式 PRM
stats:
  - { value: "80 万", label: "Let's Verify Step by Step 公开的步级人工标签数" }
  - { value: "0.20 / 0.013", label: "本页例子里 PRM 的步级分取 min 和取乘积得到的整条分" }
  - { value: "1/8", label: "本页例子里从算错的第 3 步往后续写 8 次、碰巧答对的次数" }
questions:
  - id: prm-vs-orm
    type: 概念
    q: ORM 和 PRM 分别在监督什么？过程监督一定比结果监督好吗？
    a: |
      - **ORM（结果奖励模型）**：输入题目和整条解答，预测最终答案是否正确。训练标签来自最终答案和标准答案的比对，几乎不花人工。
      - **PRM（过程奖励模型）**：对解答的每一步预测「这一步是否正确」。训练标签是步级的，要人标或者用别的办法估计。

      过程监督好不好，要看衡量什么：

      - **只看最终答案的错误率**：2211.14275 在 GSM8K 上比较两者，发现纯结果监督的最终答案错误率和过程监督差不多，用的标签还更少。
      - **看推理过程对不对**：同一篇论文发现，答案对、但推理里有错的情况，要靠过程监督，或者用一个模仿过程监督的 reward model，才能明显减少。它最好的结果把此前最好的成绩从 16.8% 的最终答案错误率降到 12.7%，答案正确的解答里的推理错误率从 14.0% 降到 3.4%。
      - **规模更大、题更难时**：Let's Verify Step by Step（2305.20050）在 MATH 上用更强的模型比较，过程监督训练的 reward model 明显好于结果监督的；用它从大量采样里挑解答，在 MATH 测试集的一个代表性子集上解出 78% 的题。

      结论要带上条件：这些比较都是在数学题上、用 reward model 挑答案或训练 policy 时得出的。
  - id: prm-compare
    type: 对比
    q: 对照本页「图示」，ORM 和 PRM 给同一条第 3 步算错的解答打分，各能告诉你什么？PRM 右边的两列标签有什么问题？
    a: |
      - **ORM**：整条解答一个分 0.10，判为错，但不知道错在哪一步。用在 RL 里，5 个步骤（包括前两步对的）得到同样的惩罚。
      - **PRM**：每一步一个分，前两步 0.95、0.90，第 3 步跌到 0.20，后两步沿着错的结果往下算，也都很低。整条的分可以取 min（0.20）、取乘积（约 0.013）或只看最后一步（0.25）；第一个低于 0.5 的步骤就是第 3 步，错误被定位了。

      右边两列是这个 PRM 的训练标签可能的来源：Math-Shepherd 式的蒙特卡洛续写，从每一步往后续写 8 次，数有几次得到正确答案。第 3 步虽然算错了，8 次里仍有 1 次碰巧得到正确答案，于是硬标签（只要有一次答对就算对）把它判成了对的；软标签（答对的比例 1/8 = 0.125）才反映出这一步大概率有问题。这就是续写估计的噪声：标签取决于续写模型能不能把错误纠正回来，而不只取决于这一步本身。
  - id: prm-labels
    type: 概念
    q: PRM 的步级标签从哪里来？各有什么问题？
    a: |
      1. **人工标注**：Let's Verify Step by Step 让标注员给每一步打正面、负面或中性，只标到第一个错误步骤为止，最后公开了 80 万个步级标签（`PRM800K`）。为了让每个标签更有信息量，它优先挑当前 PRM 打高分、但最终答案错误的解答给人标（主动学习）。问题是贵，而且难以扩展到别的领域。
      2. **蒙特卡洛续写**：Math-Shepherd（2312.08935）从每一步之后用一个续写模型续写 $N$ 次（论文用 `LLemma-7B`，$N = 8$），硬估计是只要有一次得到正确答案就算对，软估计是答对的比例。不需要人工，但续写模型的能力决定了标签：错的一步可能被后面纠正回来，对的一步也可能因为续写模型太弱而被判错。
      3. **LLM 评审**：直接让一个强模型逐步检查。2501.07301 的实验发现，常用的续写估计合成的数据，效果和泛化都不如 LLM 评审和人工标注；它提出只保留续写估计和 LLM 评审一致的样本（共识过滤）。
      4. **只用结果标签**：PRIME（2502.01456）不收集步级标签，用 policy 的采样和最终答案的对错在线更新一个隐式 PRM，在 `Qwen2.5-Math-7B-Base` 上相对 SFT 模型在几个推理评测上平均提高 15.1%。2609.36641 让生成式 PRM 先写推理、再给出步级标签和整体判断，只按整体判断是否正确给奖励，用 3200 条只有结果标签的轨迹训练，在 ProcessBench 上达到 85.2 F1，仍低于 o1-mini。

      评测 PRM 的定位能力可以用 ProcessBench（2412.06559）：3400 道竞赛级的题，每条解答标注了最早出错的步骤，要求模型找出它，或判断所有步骤都对。
  - id: prm-in-rl
    type: 开放
    q: DeepSeek-R1 为什么没有用 PRM？PRM 在 RL 里还有用吗？
    a: |
      DeepSeek-R1 的论文在「不成功的尝试」一节里给了三个原因：

      1. **步骤难划分**：一般的推理过程里，什么算「一步」很难明确定义。
      2. **步级对错难判断**：用模型自动标注效果不好，人工标注又无法扩展。
      3. **会被钻空子**：一旦用模型打分的 PRM 当奖励，大规模 RL 难免出现 reward hacking，重训 PRM 又要额外的资源，让训练流程更复杂。

      论文的结论是：PRM 在给 policy 生成的前 N 个回答重新排序、或辅助引导搜索时有用，但在他们的大规模 RL 实验里，相比带来的额外计算，收益有限。R1-Zero 的奖励只有规则：答案对不对（数学题比对答案框里的结果，代码题跑测试用例），加上格式奖励。

      PRM 在 RL 里还能怎么用：

      - **在线更新，不让 policy 钻固定 PRM 的空子**：PRIME 用最终答案的对错在线更新隐式 PRM，PRM 跟着 policy 一起变。
      - **用在测试时**：Best-of-N 选答案、在推理过程中剪枝。这部分不在本页展开。
      - **评测本身有偏差**：2501.07301 指出，用 Best-of-N 评测 PRM 会高估它，因为 policy 会生成答案对、过程错的解答，而很多 PRM 的最低分集中在最后一步，实际在按结果打分。

      回答时可以总结：结果奖励在答案可以验证时便宜、难钻空子；PRM 提供更细的信号，但标签和抗钻空子的成本都高，适合推理时挑选解答、定位错误。
related: [reward-models]
papers:
  - { title: "Solving math word problems with process- and outcome-based feedback", arxiv: "2211.14275", year: 2022 }
  - { title: "Let's Verify Step by Step", arxiv: "2305.20050", year: 2023 }
  - { title: "Math-Shepherd: Verify and Reinforce LLMs Step-by-step without Human Annotations", arxiv: "2312.08935", year: 2023 }
  - { title: "ProcessBench: Identifying Process Errors in Mathematical Reasoning", arxiv: "2412.06559", year: 2024 }
  - { title: "The Lessons of Developing Process Reward Models in Mathematical Reasoning", arxiv: "2501.07301", year: 2025 }
  - { title: "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning", arxiv: "2501.12948", year: 2025 }
  - { title: "Process Reinforcement through Implicit Rewards", arxiv: "2502.01456", year: 2025 }
  - { title: "Process Reward Models That Think", arxiv: "2504.16828", year: 2025 }
  - { title: "Inducing Process Supervision from Outcome-Only Reinforcement Learning", arxiv: "2609.36641", year: 2026 }
reviewed: false
updated: 2026-12-15
---
import Callout from '@/components/content/Callout.astro';
import Compare from '@/components/compare/Compare.astro';
import ComparePanel from '@/components/compare/ComparePanel.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import StepScores from '@/components/viz/StepScores';

## 直觉

一道数学题的解答有很多步。打分有两种粒度：

- **ORM（结果奖励模型）**：只问「最终答案对不对」，整条解答一个分。
- **PRM（过程奖励模型）**：每一步都问「这一步对不对」，再把步级的分聚合成整条的分。

ORM 的标签几乎免费：最终答案和标准答案一比就有。但它说不出错在哪：一条解答前两步都对、第 3 步算错，所有步骤一起被判错；反过来，推理有错但答案碰巧对的解答，会被当成好解答。PRM 给的信号更细，代价是要有步级标签。

<mark>PRM 买到的是「错在哪一步」，付出的是步级标签的成本，以及更大的被钻空子的面。</mark>

## 图示

<Compare
  label="ORM 和 PRM 给同一条解答打分"
  legend={[
    { tone: 'accent', label: '分数' },
    { tone: 'warn', label: '算错的步骤' },
  ]}
  legendNote="同一条 5 步的解答，第 3 步算错，后两步沿着错的结果往下算。PRM 右边两列：从这一步往后续写 8 次答对几次，以及由此得到的硬标签"
  corner="打分方式"
  mobile="stack"
  columns={[
    { label: '打分粒度' },
    { label: '标签从哪来', key: true, hl: 'mc' },
    { label: '能定位错误', key: true },
    { label: '常见用法' },
  ]}
  rows={[
    { name: 'ORM', cells: ['整条解答一个分', '最终答案对不对', '不能', 'Best-of-N、RL 的奖励'] },
    { name: 'PRM', cells: ['每一步一个分', '人工、续写或 LLM 评审', '能：第一个低分步', 'Best-of-N、搜索'] },
  ]}
>
  <ComparePanel name="ORM" note="只看最终答案">
    <StepScores kind="orm" />
  </ComparePanel>
  <ComparePanel name="PRM" note="每一步都打分" from="按步打分">
    <StepScores kind="prm" />
  </ComparePanel>
  <Fragment slot="caption">

电脑上把鼠标移到 PRM 的「8 次续写」一列（手机上点一下），这一列、表格的「标签从哪来」和下面代码里算软标签的一行会一起高亮；移到「取 min」一行，代码里取 min 的一行高亮。

分数是示意的数，聚合和标签由下面「手撕」一节的函数算出：取 min 是 0.20，取乘积是 $0.95 \times 0.90 \times 0.20 \times 0.30 \times 0.25 \approx 0.013$，只看最后一步是 0.25。第 3 步的硬标签是 ✓（标成警示色）：8 次续写里有 1 次碰巧答对，硬估计就把这一步判成了对的。

  </Fragment>
</Compare>

## 推导

**ORM 的训练。** 对整条解答 $y$ 预测 $p_\phi(\text{正确} \mid x, y)$，标签 $z = \mathbb{1}[\text{最终答案正确}]$，用交叉熵：

$$
\mathcal{L}_\text{ORM} = -\big[z\log p_\phi + (1 - z)\log(1 - p_\phi)\big]
$$

**PRM 的训练。** 解答切成步骤 $s_1, \dots, s_T$，在每一步的末尾预测 $p_\phi(s_t \text{ 正确} \mid x, s_{\le t})$，对每一步的标签 $z_t$ 做交叉熵求和。Let's Verify Step by Step 只标到第一个错误步骤为止。

**蒙特卡洛标签。** 从第 $t$ 步之后续写 $N$ 次，得到最终答案 $a_1, \dots, a_N$，标准答案是 $a^*$：

$$
z_t^\text{hard} = \mathbb{1}\Big[\exists j:\ a_j = a^*\Big], \qquad z_t^\text{soft} = \frac1N\sum_{j=1}^N \mathbb{1}[a_j = a^*]
$$

图里的例子 $N = 8$，五步的成功次数是 7、6、1、0、0，硬标签是 1、1、1、0、0，软标签是 0.875、0.75、0.125、0、0。

**聚合。** 记步级分为 $p_1, \dots, p_T$：

$$
\text{min}:\ \min_t p_t, \qquad \text{乘积}:\ \prod_t p_t, \qquad \text{最后一步}:\ p_T
$$

乘积可以理解成「每一步都对」的概率（假设各步独立），但步数越多越小：每一步都是 0.9 时，3 步的乘积是 0.729，12 步只有约 0.282，取 min 则都是 0.9。Let's Verify Step by Step 用乘积，并报告乘积和 min 的效果只差一点。

<Callout type="warn">
本页的比较都来自数学题：GSM8K、MATH 和竞赛题。在代码、开放式问答这些「步骤」不好划分的任务上，PRM 和 ORM 谁更好没有同样的证据。
</Callout>

## 手撕

下面实现蒙特卡洛续写的硬标签和软标签、三种聚合方式，以及找第一个出错的步骤，都是纯 Python。测试用本页图里的例子：第 3 步的硬标签是 1、软标签是 0.125；min、乘积、最后一步分别是 0.20、0.012825、0.25；乘积对长解答不利而 min 不会；第一个低于 0.5 的是第 3 步（下标 2）。带琥珀色竖线的行和上面的图联动。

<AnnotatedCode src="alignment-rl/prm_orm.py" region="main" />
```

- [ ] **Step 9: reward-models 加反向链接和一句指向**

`src/content/topics/alignment-rl/reward-models.mdx`：

原文：

```mdx
related: [rlhf-rlaif, ppo-dpo-grpo]
```

改成：

```mdx
related: [rlhf-rlaif, ppo-dpo-grpo, prm-orm]
```

同一个文件，直觉一节的最后（高亮句后面空一行，加一段）：

原文：

```mdx
policy 会去找它判错的地方。</mark>
```

改成：

```mdx
policy 会去找它判错的地方。</mark>

这三种都给整条回答打分。数学推理里还可以给每一步打分，见「PRM vs ORM」那一页。
```

- [ ] **Step 10: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/prm-orm.spec.ts tests/e2e/reward-models.spec.ts`
Expected：`27 page(s) built`；`20 passed`。

- [ ] **Step 11: README**

`README.md`，现有解法的清单：

原文：

```markdown
排序拆成比较对、rubric 奖励，PyTorch）、
```

改成：

```markdown
排序拆成比较对、rubric 奖励，PyTorch）、`alignment-rl/prm_orm.py`（PRM 的蒙特卡洛步级标签、三种聚合、找第一个出错的步骤，纯 Python）、
```

同一个文件，联动 key 清单：

原文：

```markdown
`rubric`（Rubric 面板的细则和 `rubric_reward` 的 return 一行）；
```

改成：

```markdown
`rubric`（Rubric 面板的细则和 `rubric_reward` 的 return 一行）；prm-orm 的 `mc`（PRM 面板的「8 次续写」一列、表格的「标签从哪来」一列和 `mc_step_labels` 里算软标签的一行）、`agg`（「取 min」一行和 `prm_aggregate` 里取 min 的一行）；
```

- [ ] **Step 12: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  351 passed (351)`；pytest `127 passed`；`27 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`327 passed`、`11 skipped`（本页的 spec 10 个，samples 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 人工看一遍**

`npm run preview`，打开 `http://localhost:4399/alignment-rl/prm-orm/`：
- 1280 宽：两个面板一行。两边都是五个步骤方块，第 3 步是警示色底、`步骤 3 ✗`。ORM 右边一个主色的括号和「整条解答一个分：0.10」；PRM 右边是五根分数条（第 3 步的条是警示色）、数值、「8 次续写」一列和硬标签一列，第 3 步的 ✓ 是警示色。表头三列文字不重叠。
- 箭头文字「按步打分」在一行里。
- 鼠标移到「1/8」（或任何一个续写次数）：五个次数一起变成主色加粗，表格「标签从哪来」一列高亮，代码里 `soft = …` 一行高亮。移到「取 min」一行：代码里 `return min(scores)` 一行高亮。
- 维度表没有横向滚动条；图注里的连乘公式正常渲染。
- 390 宽：两个面板上下排，PRM 面板的五列在屏幕宽度内（缩小后仍看得清数值）；维度表在自己的框里横向滚动。
- 暗色主题：警示色的步骤方块、条和 ✓ 都看得清，主色方块上的字是浅色。
- `PRM`、`ORM`、`PRIME`、`MATH` 第一次出现时有虚下划线；页面底部「相关知识点」有 reward-models，reward-models 页底部也链回本页；coding 模块页（`/coding/`）里列出了本页。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 14: 提交**

```bash
git add solutions/alignment-rl/prm_orm.py solutions/alignment-rl/test_prm_orm.py tests/e2e/prm-orm.spec.ts src/content/topics/alignment-rl/prm-orm.mdx src/data/glossary.ts src/content/topics/alignment-rl/reward-models.mdx README.md
git commit -m "feat: prm-orm topic with Monte Carlo step labels and aggregation, tests and E2E; link it from reward-models"
```


---

### Task 8: `TrainLoop` 的 RLVR 用法（验证器是规则程序，不算模型）

**推荐模型：** cheap（几处精确替换，照抄）

**Files:**
- Modify: `src/lib/alignment.ts`、`src/components/viz/TrainLoop.tsx`、`tests/unit/train-loop.test.tsx`、`src/styles/viz.css`（末尾追加）、`README.md`

**Interfaces:**
- Consumes：已有的 `METHODS`、`modelCount`、`TrainLoop`（ppo-dpo-grpo 页的三个面板）。
- Produces：
  - `ModelUse` 多一个 `'rule'`，`USE_LABEL.rule = '规则程序'`；`AlignMethod` 多 `'rlvr-ppo'`、`'rlvr-grpo'`；`MethodSpec` 多一个可选的 `labels`（方块上的名字）。
  - `modelCount` 只数 `train` 和 `frozen`：`rlvr-ppo` 是 3 个模型 · 2 个训练，`rlvr-grpo` 是 2 · 1；ppo、grpo、dpo 不变（4 · 2、3 · 1、2 · 1）。
  - 组件对 `rule` 输出 `tl__box tl__box--rule`（仍是 `data-hl="reward"`）和 `tl__tag tl__tag--rule`，方块上写「验证器」。Task 9 的 rlvr 页用 `<TrainLoop method="rlvr-ppo" />`、`<TrainLoop method="rlvr-grpo" />`。

- [ ] **Step 1: 写失败的单元测试**

`tests/unit/train-loop.test.tsx`，`modelCount` 那一组：

原文：

```tsx
    expect(modelCount(METHODS.dpo)).toEqual({ total: 2, trained: 1 });
  });
});
```

改成：

```tsx
    expect(modelCount(METHODS.dpo)).toEqual({ total: 2, trained: 1 });
  });
  it('does not count the RLVR verifier as a model', () => {
    expect(modelCount(METHODS['rlvr-ppo'])).toEqual({ total: 3, trained: 2 });
    expect(modelCount(METHODS['rlvr-grpo'])).toEqual({ total: 2, trained: 1 });
  });
});
```

同一个文件，`TrainLoop` 那一组的最后：

原文：

```tsx
    expect(out).toContain('>reference πref</text>');
  });
});
```

改成：

```tsx
    expect(out).toContain('>reference πref</text>');
  });
  it('draws the RLVR verifier as a rule box in the reward row, labelled as a program', () => {
    const out = renderToStaticMarkup(<TrainLoop method="rlvr-grpo" />);
    expect(out).toContain('aria-label="RLVR（GRPO）：需要 2 个模型，其中 1 个要训练"');
    expect(out).toContain('class="viz-block viz-tone-muted tl__box tl__box--rule" data-hl="reward"');
    expect(out).toContain('>验证器</text>');
    expect(out).not.toContain('>reward model</text>');
    expect(out).toContain('class="tl__tag tl__tag--rule"');
    expect(out).toContain('>规则程序</text>');
    expect(out).toContain('<div class="tl__count mono">2 个模型 · 1 个训练</div>');
    expect(count(renderToStaticMarkup(<TrainLoop method="rlvr-ppo" />), /tl__box--train/g)).toBe(2);
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/train-loop.test.tsx`
Expected：`2 failed | 4 passed`（`METHODS['rlvr-ppo']` 还不存在）。

- [ ] **Step 3: 实现**

`src/lib/alignment.ts`：

原文：

```ts
/** 训练中要更新 / 只做推理 / 不需要 */
export type ModelUse = 'train' | 'frozen' | 'none';

export type AlignMethod = 'ppo' | 'grpo' | 'dpo';
```

改成：

```ts
/** 训练中要更新 / 只做推理 / 不需要 / 换成一段规则程序（RLVR 的验证器，不算模型） */
export type ModelUse = 'train' | 'frozen' | 'none' | 'rule';

export type AlignMethod = 'ppo' | 'grpo' | 'dpo' | 'rlvr-ppo' | 'rlvr-grpo';
```

原文：

```ts
  /** 右侧标签：不写时按 use 显示「训练」「冻结」「不需要」 */
  notes?: Partial<Record<ModelRole, string>>;
```

改成：

```ts
  /** 右侧标签：不写时按 use 显示「训练」「冻结」「不需要」「规则程序」 */
  notes?: Partial<Record<ModelRole, string>>;
  /** 方块上的名字：不写时用 ROLE_LABEL（RLVR 把 reward model 换成「验证器」） */
  labels?: Partial<Record<ModelRole, string>>;
```

原文：

```ts
export const USE_LABEL: Readonly<Record<ModelUse, string>> = { train: '训练', frozen: '冻结', none: '不需要' };
```

改成：

```ts
export const USE_LABEL: Readonly<Record<ModelUse, string>> = { train: '训练', frozen: '冻结', none: '不需要', rule: '规则程序' };
```

原文：

```ts
    loop: ['离线偏好对', '算 4 个序列 log-prob', 'logistic loss'],
  },
};
```

改成：

```ts
    loop: ['离线偏好对', '算 4 个序列 log-prob', 'logistic loss'],
  },
  'rlvr-ppo': {
    name: 'RLVR（PPO）',
    models: { policy: 'train', reference: 'frozen', reward: 'rule', value: 'train' },
    labels: { reward: '验证器' },
    loop: ['在线采样', '验证器判对错 + 逐\u00a0token\u00a0KL', 'GAE 算优势', 'clip 更新 π 和 V'],
  },
  'rlvr-grpo': {
    name: 'RLVR（GRPO）',
    models: { policy: 'train', reference: 'frozen', reward: 'rule', value: 'none' },
    labels: { reward: '验证器' },
    loop: ['每题采样 G 个', '验证器判对错', '组内标准化', 'clip 更新 π，KL 进 loss'],
  },
};
```

原文：

```ts
/** 一共要几个模型、其中几个要训练 */
export function modelCount(m: MethodSpec): { total: number; trained: number } {
  const uses = MODEL_ROLES.map((r) => m.models[r]);
  return { total: uses.filter((u) => u !== 'none').length, trained: uses.filter((u) => u === 'train').length };
}
```

改成：

```ts
/** 一共要几个模型、其中几个要训练；规则程序（验证器）不算模型 */
export function modelCount(m: MethodSpec): { total: number; trained: number } {
  const uses = MODEL_ROLES.map((r) => m.models[r]);
  return { total: uses.filter((u) => u === 'train' || u === 'frozen').length, trained: uses.filter((u) => u === 'train').length };
}
```

`src/components/viz/TrainLoop.tsx`：

原文：

```tsx
 * 要训练的用主色，冻结（只推理）的用灰色，不需要的画成虚线框。下面是一轮循环的步骤和模型个数。
```

改成：

```tsx
 * 要训练的用主色，冻结（只推理）的用灰色，不需要的画成虚线框，换成规则程序的（RLVR 的验证器）用警示色。下面是一轮循环的步骤和模型个数。
```

原文：

```tsx
                label={ROLE_LABEL[role]}
```

改成：

```tsx
                label={m.labels?.[role] ?? ROLE_LABEL[role]}
```

- [ ] **Step 4: 跑测试，确认通过**

Run: `npx vitest run tests/unit/train-loop.test.tsx`
Expected：`Tests  6 passed (6)`。

- [ ] **Step 5: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- TrainLoop 的规则程序（rlvr 的 Compare 面板：reward model 换成验证器） ---------- */
.tl__box--rule .viz-block__rect { fill: var(--warn-bg); stroke: var(--warn-text); }
.viz-svg .tl__box--rule .viz-block__label { fill: var(--warn-text); font-weight: 600; }
.viz-svg .tl__tag--rule { fill: var(--warn-text); }
```

- [ ] **Step 6: 确认测试抓得住典型的错误**

每次只做一处改动，跑 `npx vitest run tests/unit/train-loop.test.tsx`，看完改回去：

1. 验证器也算成模型（`src/lib/alignment.ts`）：把 `total: uses.filter((u) => u === 'train' || u === 'frozen').length` 改成 `total: uses.filter((u) => u !== 'none').length`。Expected：`2 failed | 4 passed`（两个新测试）。
2. 方块上的名字没换（`src/components/viz/TrainLoop.tsx`）：把 `label={m.labels?.[role] ?? ROLE_LABEL[role]}` 改回 `label={ROLE_LABEL[role]}`。Expected：`1 failed | 5 passed`（`draws the RLVR verifier …`）。

恢复后再跑一次，`Tests  6 passed (6)`。

- [ ] **Step 7: README**

`README.md`，「各知识点的图」里 `TrainLoop` 那一条：

原文：

```markdown
  - `TrainLoop`（ppo-dpo-grpo 的 Compare 面板）：`<TrainLoop method="ppo|grpo|dpo" />`，四个模型各要训练、冻结还是不需要，数据在 `src/lib/alignment.ts`。
```

改成：

```markdown
  - `TrainLoop`（ppo-dpo-grpo 和 rlvr 的 Compare 面板）：`<TrainLoop method="ppo|grpo|dpo|rlvr-ppo|rlvr-grpo" />`，四个模型各要训练、冻结还是不需要；两种 RLVR 把 reward model 换成警示色的「验证器」（`ModelUse` 的 `'rule'`，是一段程序，不算模型）。数据在 `src/lib/alignment.ts`。
```

- [ ] **Step 8: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0（`USE_LABEL` 是 `Record<ModelUse, string>`，漏了 `rule` 会在这里报错）；Vitest `Tests  353 passed (353)`；pytest `127 passed`；`27 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`327 passed`、`11 skipped`（不变；ppo-dpo-grpo 的 E2E 照常通过，说明三个旧面板没变）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 9: 提交**

```bash
git add src/lib/alignment.ts src/components/viz/TrainLoop.tsx tests/unit/train-loop.test.tsx src/styles/viz.css README.md
git commit -m "feat: TrainLoop can draw a rule-based verifier in place of the reward model (RLVR with PPO and GRPO)"
```


---

### Task 9: rlvr 知识点（规则验证器 + 页面 + E2E），四个对齐页链回本页

**推荐模型：** standard（内容完整，照抄；改动分布在 6 个已有文件里，要核对 `related` 两边和三句指向）

**Files:**
- Create: `solutions/alignment-rl/rlvr.py`、`solutions/alignment-rl/test_rlvr.py`、`tests/e2e/rlvr.spec.ts`、`src/content/topics/alignment-rl/rlvr.mdx`
- Modify: `src/data/glossary.ts`、`src/content/topics/alignment-rl/rlhf-rlaif.mdx`、`src/content/topics/alignment-rl/reward-models.mdx`、`src/content/topics/alignment-rl/prm-orm.mdx`、`src/content/topics/alignment-rl/ppo-dpo-grpo.mdx`、`README.md`

**Interfaces:**
- Consumes：Task 8 的 `<TrainLoop method="rlvr-ppo" />`、`<TrainLoop method="rlvr-grpo" />`（验证器方块是 `.tl__box--rule`，`data-hl="reward"`）和原有的 `<TrainLoop method="ppo" />`；`AnnotatedCode`（`src="alignment-rl/rlvr.py" region="main"`）；`Callout`。
- Produces：
  - `test_rlvr.py` 7 个测试，最后一个从 `ppo_dpo_grpo` 导入 `grpo_advantages`（同一目录，pytest 按文件名导入），锁定推导一节的组内优势：总体标准差 $\sqrt 3 \approx 1.732$ / $-1/\sqrt 3 \approx -0.577$，`torch.std` 的样本标准差 1.620 / −0.540。
  - `rlvr.py`（纯 Python，只用 `re` 和 `fractions`）：`last_boxed(text) -> str | None`、`normalize(ans) -> str`、`as_number(ans) -> Fraction | None`、`is_equiv(pred, gold) -> bool`、`verify(response, gold, one_answer=True) -> float`；`verify` 的 return 一行带 `@hl:reward`。
  - 页面 `/alignment-rl/rlvr/`，order 8，章节是 直觉 / 图示 / 推导 / 手撕。
  - 5 道题：`rlvr-vs-rlhf`（概念）、`rlvr-compare`（对比）、`rlvr-grpo-why`（概念）、`rlvr-hacking`（开放）、`rlvr-verifier-impl`（手撕）。有手撕题，所以 coding 模块页会列出本页，coding 的题数加 1。
  - 论文 15 篇。`related: [rlhf-rlaif, reward-models, prm-orm, ppo-dpo-grpo]`；四个页面都加上 `rlvr`。
  - glossary：`RLVR`（topic rlvr）。
  - 联动 key：`policy`、`reference`、`reward`、`value`（`TrainLoop` 的四行）；`reward` 还连着表格的「奖励来源」一列和 `verify` 的 return 一行，`value` 连着「value model」一列。

- [ ] **Step 1: 写失败的 pytest**

`solutions/alignment-rl/test_rlvr.py`（新建）：

```python
import math
import statistics

import pytest
import torch

from ppo_dpo_grpo import grpo_advantages
from rlvr import as_number, is_equiv, last_boxed, normalize, verify


def test_last_boxed_matches_nested_braces_and_takes_the_last_box():
    assert last_boxed(r"所以答案是 \boxed{\frac{1}{2}}。") == r"\frac{1}{2}"
    assert last_boxed(r"先写 \boxed{3}，改成 \boxed{4}") == "4"
    assert last_boxed("答案是 4") is None
    assert last_boxed(r"\boxed{\frac{1}{2}") is None  # 没闭合


def test_normalize_strips_formatting():
    assert normalize(r" $\dfrac{1}{2}$. ") == r"\frac{1}{2}"
    assert normalize(r"\left( 1, 2 \right)") == "(1,2)"


def test_equivalent_forms_of_the_same_number():
    assert as_number(r"\frac{1}{2}") == as_number("0.5") == as_number("1/2")
    assert is_equiv("0.5", r"\frac{1}{2}")
    assert is_equiv(r"-\frac{3}{4}", "-0.75")
    assert is_equiv("x + 1", "x+1")  # 不是数，规范化后逐字相等
    assert not is_equiv("2", "3")
    assert as_number("x+1") is None


def test_verify_scores_one_for_a_correct_boxed_answer_and_zero_otherwise():
    assert verify(r"……所以面积是 \boxed{\dfrac{1}{2}}", "0.5") == 1.0
    assert verify(r"……所以面积是 \boxed{3}", "0.5") == 0.0
    assert verify("……所以面积是 0.5", "0.5") == 0.0  # 答案对了，但没有答案框


def test_a_false_negative_the_rules_do_not_know_sqrt():
    # 数学上相等，规则判错：policy 会因此学到「避免写根号」这种和对错无关的偏好
    assert verify(r"\boxed{\sqrt{4}}", "2") == 0.0


def test_a_false_positive_from_hedging_unless_one_answer_is_required():
    hedge = r"可能是 \boxed{3}，也可能是 \boxed{4}"
    assert verify(hedge, "4", one_answer=False) == 1.0  # 只看最后一个答案框：两个都写，蒙对就得分
    assert verify(hedge, "4") == 0.0
    assert verify(hedge, "3", one_answer=False) == 0.0


def test_group_advantages_of_binary_rewards_from_the_page():
    # 推导一节的例子：同一道题 8 个回答、对 2 个（p = 0.25），奖励是 0/1
    r = [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    p, mean, pop = 0.25, statistics.fmean(r), statistics.pstdev(r)
    assert (1 - mean) / pop == pytest.approx(math.sqrt((1 - p) / p)) == pytest.approx(math.sqrt(3))  # 1.732
    assert (0 - mean) / pop == pytest.approx(-math.sqrt(p / (1 - p))) == pytest.approx(-1 / math.sqrt(3))  # -0.577
    # ppo-dpo-grpo 的 grpo_advantages 用 torch.std 的默认（样本标准差，除以 G - 1）
    adv = grpo_advantages(torch.tensor([r]))[0]
    assert adv[0].item() == pytest.approx(1.620, abs=5e-4)
    assert adv[2].item() == pytest.approx(-0.540, abs=5e-4)
    assert adv.sum().item() == pytest.approx(0.0, abs=1e-6)
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py`
Expected：`test_rlvr.py` 收集失败，`ModuleNotFoundError: No module named 'rlvr'`。

- [ ] **Step 3: 实现**

`solutions/alignment-rl/rlvr.py`（新建）：

```python
"""数学题的规则验证器（纯 Python）：取回答里最后一个 \\boxed{…}，规范化后和标准答案比较，答对得 1，否则 0。"""

import re
from fractions import Fraction


# @region:main
def last_boxed(text):
    # @step:1 找最后一个 \boxed{，按花括号配对取出里面的内容；没有或没闭合时返回 None
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    i = start + len("\\boxed{")
    # ⚠️ 不能用第一个 `}` 截断：`\boxed{\frac{1}{2}}` 里的第一个 `}` 属于 `\frac`
    depth = 1
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i:j]
    return None


def normalize(ans):
    # @step:2 规范化：去掉首尾的空白、句号、美元符号，去掉 \left \right，\dfrac \tfrac 统一成 \frac，删掉所有空白
    ans = ans.strip().rstrip(".").strip("$")
    for a, b in (("\\left", ""), ("\\right", ""), ("\\dfrac", "\\frac"), ("\\tfrac", "\\frac")):
        ans = ans.replace(a, b)
    return re.sub(r"\s+", "", ans)


def as_number(ans):
    # @step:3 能当成数的转成精确的分数：整数、小数、a/b、\frac{a}{b}
    m = re.fullmatch(r"(-?)\\frac\{(-?\d+)\}\{(\d+)\}", ans)
    if m:
        return (-1 if m.group(1) else 1) * Fraction(int(m.group(2)), int(m.group(3)))
    try:
        return Fraction(ans)  # Fraction("0.5")、Fraction("3/4")、Fraction("-2")
    except (ValueError, ZeroDivisionError):
        return None


def is_equiv(pred, gold):
    a, b = normalize(pred), normalize(gold)
    if a == b:
        return True
    x, y = as_number(a), as_number(b)
    # ⚠️ 规则只认识它写到的形式：\sqrt{4} 和 2 在数学上相等，这里判成不等（漏判）
    return x is not None and x == y


def verify(response, gold, one_answer=True):
    # @step:4 打分：回答里要恰好有一个答案框；没有答案框（格式不对）就是 0 分
    # 💡 只看最后一个答案框会被钻空子：把几个候选答案都框起来、最后一个写对就得分（误判），所以默认要求只有一个
    if one_answer and response.count("\\boxed{") > 1:
        return 0.0
    pred = last_boxed(response)
    if pred is None:
        return 0.0
    return 1.0 if is_equiv(pred, gold) else 0.0  # @hl:reward
# @endregion
```

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm run test:py`
Expected：`134 passed`（新的 7 个）。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处改动（都在 `solutions/alignment-rl/rlvr.py`），跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py`，看完改回去。加 `PYTHONDONTWRITEBYTECODE=1` 是因为第 1 处改动不改变文件长度，同一秒内改回去时 Python 可能沿用旧的 `.pyc`；如果改回后仍有失败，删掉 `solutions/alignment-rl/__pycache__` 再跑。

1. 不配对花括号，遇到第一个 `}` 就截断：把 `            depth += 1` 改成 `            depth += 0`。Expected：`2 failed, 132 passed`（`test_last_boxed_matches_nested_braces_and_takes_the_last_box`、`test_verify_scores_one_for_a_correct_boxed_answer_and_zero_otherwise`）。
2. 取第一个答案框：把 `start = text.rfind("\\boxed{")` 改成 `start = text.find("\\boxed{")`。Expected：`2 failed, 132 passed`（`test_last_boxed_…`、`test_a_false_positive_from_hedging_unless_one_answer_is_required`）。
3. 不做数值等价，只逐字比较：把 `return x is not None and x == y` 改成 `return False`。Expected：`2 failed, 132 passed`（`test_equivalent_forms_of_the_same_number`、`test_verify_scores_…`）。
4. 不检查「只有一个答案框」：把 `if one_answer and response.count("\\boxed{") > 1:` 改成 `if False:`。Expected：`1 failed, 133 passed`（`test_a_false_positive_…`）。

恢复后再跑一次，`134 passed`。

- [ ] **Step 6: 写失败的 E2E**

`tests/e2e/rlvr.spec.ts`（新建）：

```ts
import { expect, test, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'alignment-rl/rlvr/';
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

test('RLHF, RLVR with PPO and RLVR with GRPO need 4, 3 and 2 models', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(['RLHF', 'RLVR（PPO）', 'RLVR（GRPO）']);
  await expect(page.locator('.cmp__panels .tl__count')).toHaveText(['4 个模型 · 2 个训练', '3 个模型 · 2 个训练', '2 个模型 · 1 个训练']);
  await expect(panel(page, 'RLHF').locator('.tl__box--rule')).toHaveCount(0);
  await expect(page.locator('.cmp__panels .tl__box--rule .viz-block__label')).toHaveText(['验证器', '验证器']);
  await expect(panel(page, 'RLVR（GRPO）').locator('.tl__box--none')).toHaveCount(1);
  await expect(panel(page, 'RLVR（PPO）').locator('.cmp__from')).toHaveText('RM 换成验证器');
  await expect(panel(page, 'RLVR（GRPO）').locator('.cmp__from')).toHaveText('去掉 value model');
});

test('pointing at the verifier links the reward row, the reward-source column and the scoring line', async ({ page }, info) => {
  await page.goto(URL);
  await point(panel(page, 'RLVR（PPO）').locator('.tl__box--rule'), info.project.name === 'mobile');
  await expect(page.locator('.cmp__panels [data-hl="reward"][data-hl-on]')).toHaveCount(3);
  await expect(page.locator('figure.cmp th[data-hl-on]')).toHaveText('奖励来源');
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveText(['reward model', '验证器', '验证器']);
  const line = page.locator('figure.ac .ac__ln[data-hl-on]');
  await expect(line).toHaveCount(1);
  await expect(line).toContainText('return 1.0 if is_equiv(pred, gold) else 0.0');
});

test('the verifier stays readable in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const label = panel(page, 'RLVR（GRPO）').locator('.tl__box--rule .viz-block__label');
  await expect(label).toHaveText('验证器');
  expect(await label.evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--warn-text'));
});

test('the verifier code is the hand-written solution of the page', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator('figure.ac');
  await expect(code).toHaveCount(1);
  await expect(code).toContainText('def last_boxed(text):');
  await expect(code).toContainText('def verify(response, gold, one_answer=True):');
  await expect(code.locator('.ac__ln[data-hl="reward"]')).toHaveCount(1);
});

test('the panels sit side by side on desktop and stack on mobile, and the figures fit', async ({ page }, info) => {
  await page.goto(URL);
  const box = async (name: string) => (await panel(page, name).locator('.cmp__panel').boundingBox())!;
  const [rlhf, ppo, grpo] = [await box('RLHF'), await box('RLVR（PPO）'), await box('RLVR（GRPO）')];
  if (info.project.name === 'mobile') {
    expect(ppo.y).toBeGreaterThan(rlhf.y + rlhf.height - 1);
    expect(grpo.y).toBeGreaterThan(ppo.y + ppo.height - 1);
  } else {
    expect(Math.abs(ppo.y - rlhf.y)).toBeLessThan(1);
    expect(Math.abs(grpo.y - rlhf.y)).toBeLessThan(1);
  }
  await expectFiguresFit(page);
});
```

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/rlvr.spec.ts`
Expected：`27 page(s) built`；页面还不存在，`10 failed`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 7: 登记缩写**

`src/data/glossary.ts`，接在 Task 7 加的 `MATH` 那一条后面：

原文：

```ts
    { term: 'MATH', full: 'MATH dataset', zh: 'MATH 数学竞赛题', desc: '12500 道高中数学竞赛题，答案写在 \\boxed{} 里；常用其中 500 道（MATH-500）做评测。' },
```

改成：

```ts
    { term: 'MATH', full: 'MATH dataset', zh: 'MATH 数学竞赛题', desc: '12500 道高中数学竞赛题，答案写在 \\boxed{} 里；常用其中 500 道（MATH-500）做评测。' },
    {
      term: 'RLVR',
      full: 'Reinforcement Learning with Verifiable Rewards',
      zh: '可验证奖励的强化学习',
      desc: '奖励由程序判定：比对答案、跑测试用例、检查约束，答对给分，否则 0；不用学出来的 reward model。名字来自 Tülu 3。',
      topic: 'rlvr',
    },
```

- [ ] **Step 8: 写页面**

`src/content/topics/alignment-rl/rlvr.mdx`（新建）。正文里只出现已登记的缩写（RLHF、RLVR、RL、RM、PPO、GRPO、DAPO、KL、MATH、GSM8K、LLM 等）；写「JSON」这类没登记的词，构建会报 `abbreviation "JSON" is not in the glossary`，要么改写，要么放进行内代码。

```mdx
---
title: RLVR：可验证奖励的 RL
module: alignment-rl
order: 8
summary: 奖励不再来自学出来的 reward model，而是由程序判对错：数学题比对答案、代码跑测试用例、指令约束逐条检查。不用训练 reward model，但验证器的漏判、误判和格式漏洞同样会被 policy 利用
keyPoints:
  - RLVR 把 RLHF 里的 reward model 换成一段程序：答对得一个常数分，否则 0（Tülu 3 用 $\alpha = 10$），再减去对初始模型的 KL 惩罚
  - 能验证的有数学答案（要抽取答案并判断等价）、代码的测试用例、能用程序检查的指令约束和格式；写作、开放对话不能，只能换成 rubric 或生成式 RM
  - 奖励是每条回答一个 0/1，value model 很难从结尾的二值奖励学会给每个前缀打分；同一道题采 $G$ 个回答、用组内平均当 baseline 的 GRPO 类方法正好合适
  - 规则奖励也会被钻空子：只满足关键词的回答、把几个候选答案都框起来、利用测试用例覆盖不全；会不会被钻，取决于验证器接受错答的频率相对于 policy 解出这道题的频率
  - 在 Qwen2.5-Math 上，随机奖励的 RLVR 也能让 MATH-500 提高 21.4 个百分点（真实奖励是 29.1），同样的做法在 Llama3、OLMo2 上往往没有提升：一部分提升来自放大基础模型已有的行为
stats:
  - { value: "29,946", label: "Tülu 3 做 RLVR 的 prompt 数：GSM8K 7473、MATH 7500、可验证的指令 14973" }
  - { value: "α = 10", label: "Tülu 3 的可验证奖励：答对得 10，否则 0" }
  - { value: "1.73 / −0.58", label: "8 个回答里 2 个对时，GRPO 给对、错回答的优势（按总体标准差）" }
questions:
  - id: rlvr-vs-rlhf
    type: 概念
    q: RLVR 和 RLHF 有什么区别？Tülu 3 的 RLVR 具体是怎么做的？
    a: |
      区别在奖励从哪来：RLHF 的奖励是一个在偏好数据上训练出来的 reward model 打的分；RLVR 的奖励由程序判定，答对就给分。由此带来三点不同：

      - **不用训练 reward model**，也就没有「policy 钻 reward model 空子」这一类问题；但验证器本身会漏判、误判（见本页的面试追问）。
      - **奖励是二值的、只在结尾给出**，信号稀疏，但每个样本的标签很可靠，可以长时间训练。
      - **只覆盖能验证的任务**：数学、代码、带约束的指令。写作、开放对话仍要 reward model 或 rubric。

      Tülu 3（2411.15124）提出了 RLVR 这个名字，做法是：

      1. 奖励 $v(x, y) = \alpha$（答对）或 0（答错），$\alpha = 10$；优化 $\mathbb{E}[v(x, y)] - \beta\,\mathbb{D}_\text{KL}(\pi_\theta \,\|\, \pi_\text{ref})$，用 PPO 训练。
      2. 数据是 29,946 个有标准答案或可检查约束的 prompt：GSM8K 7473 个、MATH 7500 个（都和抽取出的答案逐字比对）、可验证的指令 14973 个（每个 prompt 配一个检查函数）。
      3. 几个发现（都在 Tülu 3 的设置里）：value model 从一个通用的 reward model 初始化效果最好；在可验证奖励上再加 reward model 的分数反而更差、更嘈杂；KL 惩罚调低、模型走得更远时，平均成绩往往下降，指令约束上出现了过度优化的输出。

      DeepSeek-R1-Zero 也只用规则奖励：答案对不对（数学题看答案框，代码题用编译器跑测试用例）加上格式奖励，论文说不用神经网络的 reward model，是因为大规模 RL 里它会被钻空子，重训又费资源。
  - id: rlvr-compare
    type: 对比
    q: 对照本页「图示」，从 RLHF 到 RLVR（PPO）再到 RLVR（GRPO），每一步去掉了什么？还剩几个模型要训练？
    a: |
      - **RLHF（PPO）**：4 个模型。policy 和 value model 要训练，reference 和 reward model 冻结。
      - **RLVR（PPO）**：reward model 换成验证器。验证器是一段程序，不算模型，于是剩 3 个模型，要训练的仍是 policy 和 value model 两个。Tülu 3 就是这种做法，value model 从一个通用的 reward model 初始化。
      - **RLVR（GRPO）**：再去掉 value model，用同一道题 $G$ 个回答的组内平均当 baseline。只剩 policy 和 reference 两个模型，要训练的只有 policy。DeepSeek-R1 走的是这条路。

      表格的另外两列：奖励从 reward model 的连续分数变成「对 1、错 0」；被钻空子的方式从「钻 reward model 的空子」变成「钻验证器的空子」，格式、答案抽取和测试用例的漏洞都算。
  - id: rlvr-grpo-why
    type: 概念
    q: 为什么 RLVR 常和 GRPO 这类不要 value model 的方法一起用？
    a: |
      1. **value model 难训**：奖励是每条回答一个 0/1，只在最后一个 token 出现。value model 要从这个信号里学会给每个前缀打分，回答越长越难。2503.01491 分析了长思维链上 PPO 失败的原因：value model 的初始化偏差，以及奖励信号沿着很长的序列往前传时衰减。
      2. **组内比较天然成立**：验证器很便宜，同一道题采 $G$ 个回答、逐个判对错不费事。组内平均分就是这道题的难度估计，对的回答优势为正、错的为负，不需要另一个模型来估计。
      3. **省显存**：少训练一个和 policy 一样大的模型。

      要注意的地方：

      - 一组全对或全错时，优势全是 0，这组没有梯度；DAPO 的做法是过滤掉这样的组、补采新的题。
      - 不是说 value model 一定不行：2608.02181 把 critic 的回归 loss 换成在离散化的取值上做分类，在数学推理、带工具的数学和搜索任务上，用 Qwen2.5 和 Qwen3 都超过了 PPO 和 DAPO 的基线。
      - 2506.10947 发现，在 Qwen2.5-Math-7B 上，用随机分配的奖励做 GRPO，MATH-500 也提高了 21.4 个百分点，接近真实奖励的 29.1。作者把原因归到 GRPO 的 clip 项带来的偏差：它会放大预训练里已有的行为（例如用代码推理但不执行代码，频率从 65% 升到 90% 以上）。同样的随机奖励在 Llama3、OLMo2 上往往没有提升，所以验证 RL 方法时要换几个模型族。
  - id: rlvr-hacking
    type: 开放
    q: 规则奖励「不容易被 hack」吗？举几个被钻空子的例子，说说怎么防。
    a: |
      规则奖励比学出来的 reward model 难钻，但验证器只是「对」的近似，它判错的地方同样会被 policy 找到。

      例子：

      - **只满足字面约束**：Tülu 3 的附录里，几次 KL 走得较远的指令约束训练会输出只有两个指定关键词的回答，或者把指定的词重复 25 遍，完全不回答问题。2610.19525 发现公开的 RLVR 检查点约束满足率更高、回答质量更低，它给验证器奖励加上一项经过校准的似然奖励（用冻结的 reference 模型算，不需要另外的评审模型）来纠正，在 1.7B 到 8B 的模型上提高了 IFBench 的约束满足率，回答质量保持在 RL 之前的水平附近。
      - **答案抽取的漏洞**：只看最后一个答案框时，把几个候选答案都框起来就能蒙分（本页「手撕」一节的测试里有这个例子）。反过来，规则不认识的写法（$\sqrt 4$ 和 2）会被判错，policy 会学到和对错无关的偏好。
      - **测试用例覆盖不全**：2612.20932 发现，会不会被钻空子不只取决于验证器，而是看它接受错答的频率相对于 policy 解出这道题的频率：同一套单元测试，在 policy 能解的题上不被钻，在解不出的题上被钻。它提出训练前比较这两个频率来预判，训练中用一个在少量标注上训练的探针来监控。
      - **过于宽松的验证器**：2611.21538 在一个真实奖励可以精确计算的授权策略环境里（124,416 个情形），把验证器按 7 种方式变差。宽松的验证器被「凑内容」钻了空子：代理分数升到 0.940，真实的忠实度却在 96 个留出的情形上从 0.731 降到 0.667。
      - **有偏的验证器**：2612.10167 在纯文本算术上，让验证器给带某个标记词的错误答案也算对。准确率相同的两个模型在同一个验证器下继续训练，可能一个从不崩溃、另一个每次都崩溃（0% 对 100% 的运行）；组内相对的 RLVR 会把少量误判变成训练早期的拐点，只看前几步更新就能预测会不会崩。

      怎么防：

      - 验证器写严：要求恰好一个答案，做等价判断（数值、分数、符号化简），对格式单独打分。
      - 保留 KL 惩罚，监控回答长度、格式比例和留出集上的真实成绩，不只看训练奖励。
      - 训练前抽样检查验证器在 policy 的回答上的误判率；把它和 policy 的解题率放在一起看。
      - 能验证的任务之外，「验证器」本身就是一个模型（rubric 评审或生成式 RM），见「奖励模型：Bradley-Terry、生成式 RM 与 rubric 奖励」那一页。2503.23829 在医学、化学、心理学等领域，用有专家参考答案时的生成式打分把 RLVR 推广到自由形式的答案。
  - id: rlvr-verifier-impl
    type: 手撕
    q: 写一个数学题的规则验证器：从回答里取出最后一个答案框，规范化，和标准答案比较。
    a: |
      见本页「手撕」一节。要点：

      1. 取答案框要按花括号配对，不能在第一个右括号处截断（分数里有嵌套的括号）。
      2. 规范化：去掉空白、美元符号、句号、`\left` 和 `\right`，把 `\dfrac`、`\tfrac` 统一成 `\frac`。
      3. 能当成数的转成 `Fraction` 精确比较：0.5、1/2 和 `\frac{1}{2}` 相等；不能当成数的规范化后逐字比较。
      4. 回答里出现多个答案框时直接给 0 分，否则「都框起来」就能蒙分；没有答案框也是 0 分。
      5. 测试里要有一个漏判（`\sqrt{4}` 和 2）和一个误判（两个答案框、只看最后一个时得分），说明规则在两个方向上都会错。
related: [rlhf-rlaif, reward-models, prm-orm, ppo-dpo-grpo]
papers:
  - { title: "Tulu 3: Pushing Frontiers in Open Language Model Post-Training", arxiv: "2411.15124", year: 2024 }
  - { title: "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning", arxiv: "2501.12948", year: 2025 }
  - { title: "What's Behind PPO's Collapse in Long-CoT? Value Optimization Holds the Secret", arxiv: "2503.01491", year: 2025 }
  - { title: "DAPO: An Open-Source LLM Reinforcement Learning System at Scale", arxiv: "2503.14476", year: 2025 }
  - { title: "Crossing the Reward Bridge: Expanding RL with Verifiable Rewards Across Diverse Domains", arxiv: "2503.23829", year: 2025 }
  - { title: "Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?", arxiv: "2504.13837", year: 2025 }
  - { title: "Spurious Rewards: Rethinking Training Signals in RLVR", arxiv: "2506.10947", year: 2025 }
  - { title: "Reinforcement Learning with Verifiable Rewards Implicitly Incentivizes Correct Reasoning in Base LLMs", arxiv: "2506.14245", year: 2025 }
  - { title: "Understanding Diversity Collapse in RLVR via the Lens of Overtraining", arxiv: "2606.15455", year: 2026 }
  - { title: "Start Classifying: Categorical Critics for LLM Reinforcement Learning", arxiv: "2608.02181", year: 2026 }
  - { title: "Diagnosing and Correcting Reward Hacking in Verifiable Instruction Following", arxiv: "2610.19525", year: 2026 }
  - { title: "There Is No Free Lunch in RLVR: Every pass@1 Gain Has a pass@k Price", arxiv: "2610.39295", year: 2026 }
  - { title: "Optimistic Verifiers Get Hacked: Reward Hacking Under an Exact Process Oracle", arxiv: "2611.21538", year: 2026 }
  - { title: "What Do Imperfect Verifiers Teach Models? Persistent Susceptibility to Reward Hacking", arxiv: "2612.10167", year: 2026 }
  - { title: "Predicting and Detecting RLVR Reward Hacking from the Verifier-Truth Gap", arxiv: "2612.20932", year: 2026 }
reviewed: false
updated: 2026-12-15
---
import Callout from '@/components/content/Callout.astro';
import Compare from '@/components/compare/Compare.astro';
import ComparePanel from '@/components/compare/ComparePanel.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import TrainLoop from '@/components/viz/TrainLoop';

## 直觉

RLHF 的奖励来自一个学出来的 reward model：它只是人的偏好的近似，policy 优化久了会去钻它的空子。很多任务其实有更直接的判据：数学题有标准答案，代码有测试用例，「回答不超过 100 个词」可以数。RLVR（可验证奖励的 RL）就用一段程序当奖励：答对给分，答错给 0。

能用程序验证的：

- **数学答案**：要从回答里抽出答案（常见的约定是写进答案框），再判断和标准答案是否等价（0.5 和 1/2）。
- **代码**：跑测试用例，全部通过才给分。
- **指令约束和格式**：字数、必须出现的关键词、输出能不能按规定的格式解析。

不能验证的是写作、开放对话这类没有唯一答案的任务，只能换成 rubric 或生成式 RM，这时的「验证器」本身就是一个模型。

<mark>RLVR 去掉的是学出来的 reward model，不是被钻空子的风险：验证器判错的地方，policy 一样会找到。</mark>

## 图示

<Compare
  label="RLHF、RLVR（PPO）、RLVR（GRPO）：一轮训练要用几个模型"
  legend={[
    { tone: 'accent', label: '要训练' },
    { tone: 'muted', label: '冻结，只做推理' },
    { tone: 'warn', label: '验证器（规则程序）' },
  ]}
  legendNote="虚线框：这种方法不需要这个模型。验证器是一段程序，不算模型"
  corner="方法"
  mobile="stack"
  columns={[
    { label: '奖励来源', key: true, hl: 'reward' },
    { label: 'value model', hl: 'value' },
    { label: '奖励' },
    { label: '被钻空子的方式' },
  ]}
  rows={[
    { name: 'RLHF', cells: ['reward model', '要训练', '连续分数', '钻 reward model 的空子'] },
    { name: 'RLVR（PPO）', cells: ['验证器', '要训练', '对 1，错 0', '格式、验证器的漏洞'] },
    { name: 'RLVR（GRPO）', cells: ['验证器', '不需要', '对 1，错 0', '格式、验证器的漏洞'] },
  ]}
>
  <ComparePanel name="RLHF" note="PPO + reward model">
    <TrainLoop method="ppo" />
  </ComparePanel>
  <ComparePanel name="RLVR（PPO）" note="Tülu 3 的做法" from="RM 换成验证器">
    <TrainLoop method="rlvr-ppo" />
  </ComparePanel>
  <ComparePanel name="RLVR（GRPO）" note="DeepSeek-R1 的做法" from="去掉 value model">
    <TrainLoop method="rlvr-grpo" />
  </ComparePanel>
  <Fragment slot="caption">

电脑上把鼠标移到 reward model 或验证器那一行（手机上点一下），三个面板的这一行、表格的「奖励来源」一列和下面代码里验证器打分的一行会一起高亮。

Tülu 3 的奖励是「答对得 10」，图里写成「对 1，错 0」，只差一个常数倍。RLVR（PPO）的 value model 在 Tülu 3 里从一个通用的 reward model 初始化；三个面板里的 reference 都用来算 KL。

  </Fragment>
</Compare>

## 推导

**目标。** Tülu 3 的写法：

$$
\max_{\pi_\theta}\ \mathbb{E}_{y \sim \pi_\theta(\cdot\mid x)}\big[v(x, y)\big] - \beta\,\mathbb{D}_\text{KL}\big[\pi_\theta(y\mid x)\,\|\,\pi_\text{ref}(y\mid x)\big], \qquad v(x, y) = \begin{cases}\alpha & \text{答对}\\ 0 & \text{否则}\end{cases}
$$

和 RLHF 的目标只差一处：$r_\phi(x, y)$ 换成了 $v(x, y)$。

**GRPO 配二值奖励。** 同一道题采 $G$ 个回答，答对 $k$ 个，记 $\hat p = k/G$。按总体标准差标准化时：

$$
\hat A_\text{对} = \frac{1 - \hat p}{\sqrt{\hat p(1 - \hat p)}} = \sqrt{\frac{1 - \hat p}{\hat p}}, \qquad \hat A_\text{错} = -\sqrt{\frac{\hat p}{1 - \hat p}}
$$

例如 $G = 8$、对 2 个（$\hat p = 0.25$）：对的回答优势 $\sqrt 3 \approx 1.73$，错的 $-1/\sqrt 3 \approx -0.58$。题越难（$\hat p$ 越小），答对的那几个回答拿到的优势越大。用样本标准差（除以 $G - 1$，PyTorch 的 `std` 默认如此，「PPO、DPO 与 GRPO」那一页的 `grpo_advantages` 就是这样）时是 1.62 和 −0.54。$\hat p = 0$ 或 1 时分母为 0，优势全是 0，这组没有学习信号。

**验证器的两种错误。** 记验证器把错答判对的概率为 $\epsilon_\text{FP}$，把对的判错的概率为 $\epsilon_\text{FN}$。policy 在一道题上的真实解题率是 $s$ 时，期望奖励是

$$
\mathbb{E}[v] = \alpha\big[s(1 - \epsilon_\text{FN}) + (1 - s)\,\epsilon_\text{FP}\big]
$$

$s$ 很小、$\epsilon_\text{FP}$ 不可忽略时，提高奖励最容易的办法是多产生会被误判为对的错答，而不是真的解题。这就是 2612.20932 说的「看误判率相对于解题率」。

<Callout type="warn">
RLVR 让模型学会新的推理方式，还是只把基础模型已经会的答法采样得更集中，有争议：2504.13837 发现采样次数 $k$ 很大时基础模型的 pass@k 反而更高，2506.14245 用同时检查推理过程的 CoT-Pass@K 得出相反的结论，2610.39295、2606.15455 从理论和过度训练的角度解释这种交叉。这个争论不在本页展开。
</Callout>

## 手撕

下面实现一个数学题的规则验证器：取最后一个答案框（花括号配对）、规范化、把能当成数的转成分数比较，以及打分。测试检查：嵌套的花括号；0.5、1/2 和分数写法等价；没有答案框得 0 分；一个漏判（$\sqrt 4$ 和 2）；一个误判（两个答案框都写上，只看最后一个时得分，要求只有一个答案时 0 分）；另外锁定推导一节的组内优势（1.73 和 −0.58；用 `grpo_advantages` 时是 1.62 和 −0.54）。带琥珀色竖线的一行（打分）和上面图里的验证器联动。

<AnnotatedCode src="alignment-rl/rlvr.py" region="main" />
```

- [ ] **Step 9: 四个对齐页加反向链接，三处指向本页**

`src/content/topics/alignment-rl/rlhf-rlaif.mdx`：

原文：

```mdx
related: [ppo-dpo-grpo, reward-models]
```

改成：

```mdx
related: [ppo-dpo-grpo, reward-models, rlvr]
```

`src/content/topics/alignment-rl/reward-models.mdx`：

原文：

```mdx
related: [rlhf-rlaif, ppo-dpo-grpo, prm-orm]
```

改成：

```mdx
related: [rlhf-rlaif, ppo-dpo-grpo, prm-orm, rlvr]
```

同一个文件，Task 7 在直觉一节最后加的那一段：

原文：

```mdx
这三种都给整条回答打分。数学推理里还可以给每一步打分，见「PRM vs ORM」那一页。
```

改成：

```mdx
这三种都给整条回答打分。数学推理里还可以给每一步打分，见「PRM vs ORM」那一页；答案能用程序判对错时，可以不用 reward model，见「RLVR：可验证奖励的 RL」那一页。
```

`src/content/topics/alignment-rl/prm-orm.mdx`：

原文：

```mdx
related: [reward-models]
```

改成：

```mdx
related: [reward-models, rlvr]
```

同一个文件，`prm-in-rl` 的答案里 R1-Zero 那一句：

原文：

```mdx
代码题跑测试用例），加上格式奖励。
```

改成：

```mdx
代码题跑测试用例），加上格式奖励；规则奖励怎么写、怎样被钻空子，见「RLVR：可验证奖励的 RL」那一页。
```

`src/content/topics/alignment-rl/ppo-dpo-grpo.mdx`：

原文：

```mdx
related: [zero-fsdp, rlhf-rlaif, reward-models]
```

改成：

```mdx
related: [zero-fsdp, rlhf-rlaif, reward-models, rlvr]
```

同一个文件，`align-choose-method` 的答案里「答案能自动判对错」那一条。原来说规则奖励「不容易被 hack」，和本页「被钻空子」一节矛盾，改成有条件的说法：

原文：

```mdx
reward 由规则算，不容易被 hack；
```

改成：

```mdx
reward 由规则算，比学出来的 reward model 难钻空子，但验证器的误判和格式漏洞照样会被利用（见「RLVR：可验证奖励的 RL」那一页）；
```

- [ ] **Step 10: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/rlvr.spec.ts tests/e2e/ppo-dpo-grpo.spec.ts tests/e2e/prm-orm.spec.ts tests/e2e/reward-models.spec.ts tests/e2e/rlhf-rlaif.spec.ts`
Expected：`28 page(s) built`；`49 passed`、`1 skipped`（ppo-dpo-grpo 那个只在手机上跑的测试在电脑项目里跳过）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

构建失败、提示 `related` 不是双向的，说明 Step 9 漏了某一页。

- [ ] **Step 11: README**

`README.md`，现有解法的清单：

原文：

```markdown
`alignment-rl/prm_orm.py`（PRM 的蒙特卡洛步级标签、三种聚合、找第一个出错的步骤，纯 Python）、
```

改成：

```markdown
`alignment-rl/prm_orm.py`（PRM 的蒙特卡洛步级标签、三种聚合、找第一个出错的步骤，纯 Python）、`alignment-rl/rlvr.py`（数学题的规则验证器：取最后一个答案框、规范化、等价判断和打分，纯 Python）、
```

同一个文件，联动 key 清单：

原文：

```markdown
`agg`（「取 min」一行和 `prm_aggregate` 里取 min 的一行）；
```

改成：

```markdown
`agg`（「取 min」一行和 `prm_aggregate` 里取 min 的一行）；rlvr 的 `policy`、`reference`、`reward`、`value`（和 ppo-dpo-grpo 一样是四个模型；`reward` 还连着表格的「奖励来源」一列和 `verify` 的 return 一行）；
```

- [ ] **Step 12: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  353 passed (353)`（本任务不加单元测试）；pytest `134 passed`；`28 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`339 passed`、`11 skipped`（本页的 spec 10 个，samples 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 38、对比 18、计算 19、开放 14、手撕 13，共 102 题。

- [ ] **Step 13: 人工看一遍**

`npm run preview`，打开 `http://localhost:4399/alignment-rl/rlvr/`：
- 1280 宽：三个面板一行。RLHF 是 PPO 的四个方块（reward model 灰色）；两个 RLVR 面板的 reward 一行是警示色底的「验证器」，右边写「规则程序」；RLVR（GRPO）的 value model 是虚线框。三个面板底下分别是「4 个模型 · 2 个训练」「3 个模型 · 2 个训练」「2 个模型 · 1 个训练」。
- 箭头文字「RM 换成验证器」「去掉 value model」各在箭头下面，不和面板重叠。
- 鼠标移到任一个「验证器」方块：三个面板的 reward 一行一起高亮，表格「奖励来源」一列高亮，代码里 `return 1.0 if is_equiv(pred, gold) else 0.0` 一行高亮。
- 维度表没有横向滚动条；推导一节的三个公式正常渲染。
- 390 宽：三个面板上下排，中间是向下的箭头；维度表在自己的框里横向滚动。
- 暗色主题：「验证器」三个字和「规则程序」看得清。
- `RLVR` 第一次出现时有虚下划线；页面底部「相关知识点」有四页，四页的底部都链回本页；ppo-dpo-grpo 的「怎么选方法」那道题里有指向本页的一句；coding 模块页（`/coding/`）里列出了本页。
- 首页：对齐与 RL 的卡片是「5 个知识点 · 27 题」，手撕代码是「15 个知识点 · 18 题」，Transformer 不变（「11 个知识点 · 56 题」）。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 14: 提交**

```bash
git add solutions/alignment-rl/rlvr.py solutions/alignment-rl/test_rlvr.py tests/e2e/rlvr.spec.ts src/content/topics/alignment-rl/rlvr.mdx src/data/glossary.ts src/content/topics/alignment-rl/rlhf-rlaif.mdx src/content/topics/alignment-rl/reward-models.mdx src/content/topics/alignment-rl/prm-orm.mdx src/content/topics/alignment-rl/ppo-dpo-grpo.mdx README.md
git commit -m "feat: rlvr topic with a rule-based math verifier, tests and E2E; link it from the other four alignment pages"
```


---

## Self-review

**需求覆盖：**

| 需求 | 在哪里 |
|---|---|
| D21：13 个新知识点分 4 份，5a 写 rlhf-rlaif、reward-models、prm-orm、rlvr | Task 3、5、7、9；order 见 Design decision 1 |
| D20：rlvr 单独一页，讲 RLHF 和 RLVR 的区别 | `rlvr-vs-rlhf`、本页「图示」和 `rlvr-compare` |
| D20：什么能验证、什么不能 | rlvr 的「直觉」一节、`rlvr-hacking` 的最后一条（2503.23829） |
| D20：为什么 RLVR 常配 GRPO 类方法 | `rlvr-grpo-why`；「推导」一节的二值奖励优势公式，由 `test_rlvr.py` 锁定 |
| D20：规则奖励怎么被钻空子 | `rlvr-hacking`（Tülu 3 附录、2610.19525、2612.20932、2611.21538、2612.10167）；手撕的漏判和误判测试 |
| D20：pass@k 的争论只做指向 | rlvr「推导」一节的 `Callout`，不展开 |
| E6–E8 的边界 | Design decision 12：verifier hacking 在 rlvr；RM 过度优化留给 reward-hacking（5d）；代码环境的 hack 留给 rl-gym；pass@k 和 PRM 引导的搜索留给 reasoning |
| A1–A4（前沿文件） | 四个知识点的题目、论文和数字；论文的口径见「核对过的数字」 |
| A5.3：`align-choose-method` 的「不容易被 hack」 | Task 9 Step 9 改成有条件的说法并指向 rlvr；dpo-variants 的指向留给 5b |
| A5.7：ppo-dpo-grpo 维度表在 1280 宽下溢出 | Task 1：smoke 加检查，表格改短，细节挪进图注 |
| A5.6：反向链接 | 本计划只加 reward-models、rlvr 两条（Task 5、9），其余四条留给 5b–5d |
| spec 模块 12 清单补「RLVR」 | Task 1 |
| 每页至少一张图，对比题只比图里的东西 | 四页都是 Compare（Design decision 3–7）；`rlhf-compare`、`rm-compare`、`prm-compare`、`rlvr-compare` |
| 缩写全部登记 | Design decision 10；构建检查兜底（演练时在 rlvr 页抓到过一个「JSON」） |
| `related` 双向 | Design decision 11；每个任务两边一起改，构建和 `samples.spec.ts` 都查 |
| 计算出来的数字有测试 | Design decision 13；「核对过的数字」逐条列出由哪个测试锁定 |
| E2E 端口 4399，不碰 4321 | Global Constraints；每个 E2E 步骤后都有 `lsof` 检查 |
| 不新增依赖 | Global Constraints；`prm_orm.py`、`rlvr.py` 只用标准库 |

**占位符扫描：** 计划里没有留给执行者补的空（没有「类似 Task N」「自行补充」「之后再定」这类写法）；每个新文件给出完整内容，每处修改给出原文和改成。生成计划时用到的内部标记已经全部展开。

**名字和类型一致性：**
- 组件和属性：`FeedbackFlow kind="rlhf|rlaif|cai"`、`RmPanel kind="bt|gen|rubric"`、`StepScores kind="orm|prm"`、`TrainLoop method="ppo|grpo|dpo|rlvr-ppo|rlvr-grpo"`，在组件、单元测试、MDX、E2E 和 README 里写法一致。
- `ModelUse` 的 `'rule'` 对应 CSS 的 `tl__box--rule`、`tl__tag--rule`，`USE_LABEL.rule = '规则程序'`，方块上的名字来自 `labels.reward = '验证器'`；E2E 用的就是这几个类名和文字。
- 联动 key 见「联动 key」表；每个 `@hl` 行在 E2E 里都有对应的 `toContainText`，代码行的原文和解法文件逐字一致（演练时 E2E 通过）。
- 「确认测试抓得住典型的错误」里提到的测试名和失败个数是在演练副本上逐条改、逐条跑得到的；pytest 的个数按当时的总数写（Task 5：122，Task 7：127，Task 9：134）。
- 页面标题在别的页面里引用时和头部的 `title` 逐字一致（Global Constraints 列出了五个）。
- 演练方式：在 b4b8486 的副本上按本计划的「原文 / 改成」逐条替换、按给出的内容新建文件，得到的目录和逐任务实现的副本逐字相同（每处原文都恰好出现一次）。

**已知的取舍：**
1. `test_rlvr.py` 从同目录的 `ppo_dpo_grpo` 导入 `grpo_advantages`，用来锁定 rlvr 页上「`grpo_advantages` 用样本标准差，结果是 1.62 和 −0.54」这句话。两个解法因此有了测试上的耦合；以后改 `grpo_advantages` 的标准化方式，要同时改 rlvr 页的这句话。
2. `rlvr.py` 不用 SymPy（不新增依赖），所以认不出 $\sqrt 4 = 2$。这是有意的：测试把它当成「漏判」的例子，页面也这么讲。Tülu 3 的评测用了 SymPy，页面没有说它训练时也用。
3. `TrainLoop` 把验证器画在 reward 那一行、不计入模型个数。RLVR（PPO）因此是「3 个模型 · 2 个训练」，和 ppo-dpo-grpo 页上 GRPO 的「3 个模型 · 1 个训练」字面相近、含义不同；rlvr 页的图注和 `rlvr-compare` 都写明验证器是一段程序。
4. 2026 年 6 月以后的论文只用了摘要（Design decision 13 列出编号）；`MATH` 的 12500 道和 2501.07301 的「共识过滤」转述是两处要在事实核对时再对一下的地方（「核对过的数字」里已注明）。
5. smoke 的维度表检查只在 desktop 项目里做；手机上维度表本来就允许在自己的框里横向滚动。
6. 5b–5d 的 9 个知识点的 `related` 只是建议（见 `.superpowers/sdd/batch1-conventions.md` 的「5a 决定」），以那几份计划为准。
