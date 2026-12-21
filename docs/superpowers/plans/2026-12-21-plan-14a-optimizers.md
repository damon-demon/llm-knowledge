# Plan 14a：优化器与训练动态（一）SGD、动量与 Adam，AdamW 与 weight decay，Lion 与符号更新 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 第二阶段第 9 批 `optimization`（「优化器与训练动态」，D249）三份计划（14a、14b、14c，D251）的第一份。14a 写这个模块的前三页：order 1 的 SGD、动量与 Adam（病态二次函数上 SGD 为什么慢、动量的两种写法、Adam 的偏差修正、$\epsilon$ 和 $\beta_2$），order 2 的 AdamW 与 weight decay（L2 和解耦的 weight decay、乘不乘学习率、指数移动平均的时间尺度、平衡时的范数），order 3 的 Lion 与符号更新（signSGD 和 Signum、Lion 的两个 $\beta$ 和衰减、符号更新是 $\ell_\infty$ 下的最速下降、Adam 和符号更新的关系、从 AdamW 换过来时学习率和 weight decay 的换算）。新题 16 道（前沿文件 `.superpowers/sdd/phase2-batch9-optimization-frontier.md` 的 A1–A3 和 D 节表格的第 1–3 行）。已有页面只加指向和 `related`。

本计划不登记新缩写，只给已经登记的 `SGD` 加 `topic: 'sgd-momentum-adam'`（D251）。做完以后 optimization 模块有 3 个知识点、16 道题，首页「优化器与训练动态」的卡片从「待补充」变成「3 个知识点 · 16 题」，「手撕代码」从「103 个知识点 · 88 题」变成「106 个知识点 · 91 题」。约定见 `.superpowers/sdd/batch1-conventions.md`；本计划的决定追加在那里的「14a 决定」一节（规划时已经先写好了一版，执行时按实际情况更新）。本计划写成后放在 `docs/superpowers/plans/2026-12-21-plan-14a-optimizers.md`。

| 知识点 | order | 图 | 手撕 | 题数 |
|---|---|---|---|---|
| `sgd-momentum-adam`（SGD、动量与 Adam：偏差修正、ε 与 β₂） | 1 | Explorable（`OptPathExplorer`）：$f = \tfrac12(h_x x^2 + h_y y^2)$，$h_y = 10$、$h_x = 10/\kappa$，从 $(-1, 0.5)$ 走 50 步的轨迹（左）和 loss 比（右，对数轴，虚线是同样 $\kappa$、$\eta$ 下的 SGD）；滑块「方法」（SGD、动量、Adam）、「κ」（1 到 100）、「学习率 η」（0.01 到 0.19）和「偏差修正」（开、关） | 必做，NumPy + CPU 上的 `torch`：`adam.py`（`sgd_momentum_step`、`adam_step`；测试逐步对 `torch.optim.SGD`、`torch.optim.Adam`；region 外是图的轨迹和读数） | 6 |
| `adamw-weight-decay`（AdamW 与 weight decay：解耦、时间尺度与平衡范数） | 2 | Explorable（`WeightDecayExplorer`）：10000 步里过去的更新在当前权重里的份量 $1-(1-d)^k$（左，$1 - 1/e$ 的虚线和 $k = \tau$ 的圆点）和每个坐标的均方根从 0.02 走向平衡值 $\eta/\sqrt{2d-d^2}$（右）；滑块「学习率 η」（$2.5\times10^{-4}$ 到 $3\times10^{-3}$）、「λ」（0.01 到 1）和「衰减」（乘学习率、不乘学习率） | 必做，NumPy + CPU 上的 `torch`：`adamw.py`（`adamw_step`、`param_groups`、`timescale`、`equilibrium_rms`；测试逐步对 `torch.optim.AdamW`、`torch.optim.Adam`；region 外是图的孪生） | 5 |
| `lion-sign-descent`（Lion 与符号更新：signSGD、Lion 与最速下降的范数视角） | 3 | Explorable（`SteepestExplorer`）：二维的梯度 $g = (\cos\varphi, \sin\varphi)$ 在 $\ell_2$（圆）和 $\ell_\infty$（正方形）的单位球上最速下降的方向 $u$ 和一步 $\Delta\theta$（左），对偶范数 $g^\top u$ 随 $\varphi$ 的曲线（右）；滑块「梯度方向 φ」（0° 到 90°，每 15° 一档）和「范数」（ℓ2、ℓ∞） | 必做，NumPy：`lion.py`（`lion_step`、`steepest_step`；`torch` 没有 Lion，测试对算法 2 和 Program 1 的照抄、signSGD 和 Signum 的特例、$\ell_\infty$ 最速下降的闭式和 2310.05898 的框；region 外是图的孪生） | 5 |

**Architecture:**
- **一共 6 个任务：Task 1、3、5 是三张图，Task 2、4、6 是用它们的三页。** 每页的图放在它前面的任务里（图的库、组件、单元测试和 CSS 一起），页面任务写解法、pytest、页面、spec 和指针。三页按 order 建：sgd-momentum-adam 是模块的第一页，它的任务同时生成模块页 `/optimization/`、把首页的卡片变成链接；adamw-weight-decay 的 `related` 指向 sgd-momentum-adam，lion-sign-descent 的指向前两页，任何时候都没有指向还没建的页面的句子。指向一页的句子在那一页建好的任务里加（Task 2 加 training-stability、mlp-backprop 指向 sgd-momentum-adam 的两句，Task 4 把 data-constrained-scaling 留给优化器模块的那句话换成指向 adamw-weight-decay 的链接、给 sgd-momentum-adam 加一句指向 adamw-weight-decay，Task 6 给 sgd-momentum-adam、adamw-weight-decay 各加一句指向 lion-sign-descent）。
- 图的数和几何放在 `src/lib/`（`opt-path.ts`、`weight-decay.ts`、`steepest.ts`），是纯函数，用 Vitest 测，不依赖已有的库。组件用 `renderToStaticMarkup` 测：画图部分是命名导出的 `PathPlot`（和后两张图的同类组件），单元测试直接渲染它们；滑块的参数导出成 `OP_PARAMS`（和后两张图的同类常数），单元测试逐个核对名字、范围、初值和每一档的写法。
  - 每张图在 `solutions/optimization/` 里有一个 Python 孪生（`adam.py` 等文件里的 `figure_readouts`），图里的读数逐个对上，守卫也对等（TypeScript 拒绝的坏值，Python 一样拒绝，报一样的话，数字照 TypeScript 的 `String(x)` 打印）。`solutions/optimization/` 是新目录；三个解法各自独立，不互相导入，测试按 pytest 默认的 prepend 导入，`pytest.ini` 不用改。
- **图里的数都是确定的。** 二次函数上的轨迹是没有噪声的全批量梯度按固定的式子迭代，动量和 Adam 的写法照 `torch` 2.12.0 和 2.15.0 的 `torch.optim`（两个版本一样）；后两张图的权重、范数和方向都是闭式或固定的递推。玩具的设定在图下的说明和提示框里写「示意」或「玩具」，不冒充测出来的结果。读数在每个滑块设定上都离进位的中点远（单元测试和 pytest 各查一次）。
- **页数：** 127 → 129（Task 2：本页和新的模块页 `/optimization/`）→ 130（Task 4）→ 131（Task 6），Task 1、3、5 不加页。模块页、首页、`samples.spec.ts`、`smoke.spec.ts` 都按 `src/content` 自动算。
- **已有页面只加指向、改 `related`：** 见各任务的「原文 / 改成」和末尾「依赖已有页面的原文」。`src/styles/viz.css` 有 3 处「末尾追加」（Task 1、3、5），不用原文定位。
- **`related` 在用到的那个任务里补齐。** 构建检查 `related` 必须双向、指向的知识点必须存在，所以每个任务把两边一起改：Task 2 后 sgd-momentum-adam 是 `[training-stability, mlp-backprop]`，training-stability 的末尾加 sgd-momentum-adam（共 4 个），mlp-backprop 的末尾加 sgd-momentum-adam（共 2 个）。Task 4 后 adamw-weight-decay 是 `[sgd-momentum-adam]`，sgd-momentum-adam 的末尾加 adamw-weight-decay（共 3 个）；data-constrained-scaling 只换一句话，`related` 不改。Task 6 后 lion-sign-descent 是 `[sgd-momentum-adam, adamw-weight-decay]`，sgd-momentum-adam 的末尾加 lion-sign-descent（共 4 个），adamw-weight-decay 的末尾加 lion-sign-descent（共 2 个）。lion-sign-descent 在正文里单向指向 lora：lora 的 `related` 已有 5 个（前沿文件 D 节说不加），它的正文也不改。

**Tech Stack:**
- Astro 7.5（static）+ MDX、React 19（`@astrojs/react`）
- Vitest 4（`react-dom/server` 的 `renderToStaticMarkup`）、Playwright
- Python 3.12+ / pytest 9、NumPy 和 CPU 上的 PyTorch（都是已有的依赖；`solutions/sft-peft/test_lora_layer.py` 已经在 CI 里用 `torch.optim.AdamW`）。规划时本机的 Python 是 3.14.6（numpy 2.4.6、pytest 9.0.3、torch 2.12.0），CI 版本的 venv `/private/tmp/p8d-t215` 是 numpy 2.5.5、pytest 9.2.0、torch 2.15.0，两边的结果一样。测试不依赖哪个版本的库才有的行为、不依赖时钟和 libm 的最后一位：和 `torch.optim` 比较时用 float64、CPU（默认 `foreach=False`，走单张量的那一支），写 `rtol=0` 和明确的绝对误差，理由写在注释里；没有用 SciPy。
- 不新增依赖

**相关文档：**
- Spec：`docs/superpowers/specs/2026-12-14-llm-interview-review-site-design.md`。主要看 §3 里 optimization 那一行、§5.2 头部字段、§5.3 手撕代码、§7.2 交互组件（Explorable）、§7.4 联动、§9 准确性、§10 质量检查。
- 前沿检索：`.superpowers/sdd/phase2-batch9-optimization-frontier.md`。相关的条目：A1 sgd-momentum-adam、A2 adamw-weight-decay、A3 lion-sign-descent，以及它们引用的 B、C 条目（2026 年 6 月以后的只进追问）；D 节表格的第 1–3 行和表格之后的说明（14a 的指针和 `related`、E11 的可建性清单、题目 id 的前缀、解法的文件名、不写的清单、要核对的 [记忆]）；E 节。`.superpowers/sdd/progress.md` 的 D249、D251。
- 第 1 批约定和 5a–13b 的决定：`.superpowers/sdd/batch1-conventions.md`，尤其是「13a 审核后确认的事实（13b 起照用）」「13b 决定」「13b 审核后确认的事实（14a 起照用）」（本计划的 Design decision 逐条落实了；执行前再读一遍，控制方以后又加了的照它改）。
- 上一份计划：`docs/superpowers/plans/2026-12-21-plan-13b-position.md`，格式、检查顺序和 Explorable 的写法都和本计划一样；四个滑块里两档的开关照 13b 的 `NopeExplorer` 的「温度」。
- 内容范例：13b 的 `src/content/topics/position-encoding/nope-interleaved.mdx`（Explorable 加解法）、9a 的 `src/content/topics/rl-basics/` 下第一页（新模块的第一页怎样带出模块页和首页卡片）。

**前置条件和分支：** `main` 在 `61bbaf4`（13b 在 `87ac89c` 合并，加上 D250 的 CI 超时修改）。本计划在 `61bbaf4` 的副本上演练，并按本计划的文字在新的副本上重放过。控制方从 `main` 建 `plan-14a-optimizers`。开始前按末尾的检查命令逐条复核。

```bash
git switch plan-14a-optimizers
test -f docs/superpowers/plans/2026-12-21-plan-13b-position.md && test -f src/content/topics/pretraining/training-stability.mdx && test -f src/content/topics/coding/mlp-backprop.mdx && test -f src/content/topics/pretraining/data-constrained-scaling.mdx && test -f solutions/sft-peft/test_lora_layer.py && test -f tests/e2e/slider-track.spec.ts && test ! -e src/content/topics/optimization && test ! -e solutions/optimization && test ! -e src/lib/opt-path.ts && test ! -e src/lib/weight-decay.ts && test ! -e src/lib/steepest.ts && test "$(command grep -rc 'opx__\|wdx__\|stx__' src tests | command grep -v ':0$' | wc -l | tr -d ' ')" = 0 && command grep -q '^- id: optimization$' src/content/modules.yaml && echo 'ready for plan 14a'
```

Expected：打印 `ready for plan 14a`（最后两项确认 CSS 前缀 `opx__`、`wdx__`、`stx__` 还没有人用过，`modules.yaml` 里已经有 optimization 这个模块）。没有打印就停下，找控制方确认分支。然后按末尾「依赖已有页面的原文」一节的检查命令逐条确认；有对不上的，按那一节的说明处理。

## Design decisions

1. **对比题：三页各一道（E12），题干都以「对照本页「图示」一节，」开头，答案里各有一条「**在图上看。**」，按它点名的设定核对过，读到的每个数由 E2E 钉住。** `sgdadam-compare` 比 SGD、动量和 Adam 在 $\kappa = 100$ 的二次函数上的走法（OptPathExplorer 的默认 SGD、$\eta = 0.19$，切到动量和 Adam，$\eta$ 拖到 0.05，$\kappa$ 拖到 1）。`wdecay-compare` 比衰减乘不乘学习率时改学习率对时间尺度和平衡范数的影响（WeightDecayExplorer 的默认 $\eta = 10^{-3}$、$\lambda = 0.1$、乘学习率，学习率拖到 $3\times10^{-3}$，切到不乘学习率，再拖到 $2.5\times10^{-4}$、切回乘学习率）。`lion-compare` 比同一个梯度在 $\ell_2$ 和 $\ell_\infty$ 下最速下降的方向、对偶范数和一步的长度（SteepestExplorer 的默认 30°、$\ell_2$，切到 $\ell_\infty$，拖到 45°、15°、0°）。三道都是对着图的文字对比题（12a–13b 的先例），**要用户在批次审核时确认**，不同意的改成概念题（id、题数不变）。
2. **任务顺序、order、前缀和标题。** `OptPathExplorer`（Task 1）→ sgd-momentum-adam（2）→ `WeightDecayExplorer`（3）→ adamw-weight-decay（4）→ `SteepestExplorer`（5）→ lion-sign-descent（6），理由见 Architecture。order 照前沿文件 D 表：1、2、3（14b、14c 的六页是 4–9）。题目 id 前缀 `sgdadam-`、`wdecay-`、`lion-`。CSS 前缀 `opx__`、`wdx__`、`stx__`（规划时在 `src`、`tests` 里查过没人用）。库文件 `src/lib/opt-path.ts`、`src/lib/weight-decay.ts`、`src/lib/steepest.ts`（`src/lib/weight-quantization.ts` 是量化的库，名字不冲突）。
3. **记号（前沿文件 E10，Adam 的记号照 training-stability 的 `stability-adam` 答案）：** 学习率 $\eta$（峰值 $\eta_{\max}$、第 $t$ 步 $\eta_t$；1412.6980 记作 $\alpha$，页面说明一次），第 $t$ 步的梯度 $g_t$（$t$ 从 1 数），Adam 的 $m_t$、$v_t$、$\hat m_t$、$\hat v_t$、$\beta_1$、$\beta_2$、$\epsilon$；SGD 动量的系数 $\beta$、缓冲 $b_t$；weight decay $\lambda$；AdamW 的时间尺度 $\tau$；batch 大小 $B$；$N$、$D$ 照 params-flops。sgd-momentum-adam 另有二次函数的曲率 $h_i$、$h_{\max}$、$h_{\min}$、条件数 $\kappa$、图里的 $h_x$、$h_y$、乘在梯度上的常数 $c$ 和梯度裁剪的阈值 $G$。adamw-weight-decay 另有每步的衰减 $d$、Adam 不乘学习率的一步 $u_t$、日程系数 $c_t$、回看的步数 $k$、一行权重的个数 $C$ 和它每个坐标的均方根 $r_t$。lion-sign-descent 的参数是 $\theta$，Lion 取符号之前的插值是 $c_t$，最速下降的锐度写 $h$（2409.20325 记作 $\lambda$，和 weight decay 分开），单位球上的方向写 $u$（$t$ 留给步数），一步写 $\Delta\theta$，图里梯度的方向角写 $\varphi$（$\theta$ 留给参数），另有步长 $s$、坐标数 $n$、不为 0 的坐标数 $k$ 和 loss $L$。每页一个符号只有一个意思，「记号」一段定义正文、keyPoints、「推导」和图注用到的每个符号。别的模块里同一个字母的意思不同：$\beta$ 在 RL 的页面上是 KL 的系数，$\epsilon$ 是 PPO 的截断范围和 ε-greedy，$\lambda$ 是 GAE 和 TD($\lambda$) 的；本模块的页面各自在「记号」里定义，不引用那些页面的记号。各页完整的记号见「14a 决定」。
4. **缩写表（D251、E6）：** 不登记新缩写。`SGD` 已经登记，只加 `topic`；`SOAP` 放反引号、不登记（14b 用）；指数移动平均、学习率、weight decay 都写中文或英文全称，不写 `LR`、`EMA`、`WD`、`SWA`。构建会拦下的名字都放反引号（`BERT`、`C4` 这一类）；`LLaMA`、`ACClip` 大小写混合、构建不拦，按「名字放反引号」也放反引号；`title`、`summary`、`stats` 里不能放反引号，这几个名字在那里写普通文字。图里的字只有已经登记的 `SGD`，`figabbr.py` 查图的源文件都是 `[]`。
5. **示意和精确。** 见 Architecture。sgd-momentum-adam 的提示框写明图是没有噪声、只有两维、曲率和坐标轴对齐的玩具，关掉偏差修正有时更快不能拿来说明真实训练。
6. **2026 年 6 月以后的论文（D36、E11 的严格读法）：** 只在「**追问」开头的段落里，第一次出现写「2026 年的 xxxx（N 位作者，只看了摘要）」，转述摘要的每一句都带「摘要说」；图注、图里的字、速览里不出现（E2E 查 `#overview`、`.prose` 和图）。sgd-momentum-adam 有 2 篇：2609.30957（7 位作者）、2609.37535（1 位作者）。adamw-weight-decay 有 3 篇：2606.16899（5 位作者）、2608.24814（7 位作者）、2611.29588（3 位作者）。lion-sign-descent 有 2 篇：2608.05136（1 位作者）、2609.35392（7 位作者）。
7. **写作口径（前沿文件 E 节、brief 和 11a–13b 的教训）：**
   - 每一句结论都写明设定：模型和大小、token 数、batch、比的是谁、是不是训练结束时比的（2605.17787 v2 表 1 是 `LLaMA` 结构的 7B、`C4`、100B token、batch 1M token，Adam 2.21、SGD 3.48、加了裁剪的 SGD 2.26，SGD 都带动量 0.9，Adam 的 $\beta_2 = 0.95$）。
   - 摘要里的限定照写（「一个原因」「很大一部分」「初步的理论分析表明」）；没在原文里确认的不写成事实；标准结果和本页自己的推导不挂到论文上（heavy-ball 的最好参数、偏差修正以后第一步的大小、梯度裁剪和 Adam 的关系）。
   - 代码的行为带版本：`torch` 2.12.0 和 2.15.0 的 `torch.optim`（规划时读了两个版本的源码，本计划用到的默认值和式子都一样）；论文写版本 vN 和节、式、表。
   - 引用本页的题写「见本页「面试追问」一节里讲…的那道题」，别的页的题写「那一页「面试追问」一节里讲…的那道题」，别的页写「「〈标题〉」那一页」，读者看到的文字里不写题目 id。
8. **13a、13b 审核后确认的事实，本计划这样落实：**
   - **钉住哪个是哪个。** 图的单元测试钉每条等高线、每个刻度和标题的位置（用 lib 的 `opx*` 算）、每条线的点、第 1 步那一段、图例的每一对（色块和名字）、每个读数的 key 在它自己那一行、每个滑块的名字、范围、初值和每一档的写法（`OP_PARAMS`）。E2E 在初值和两端查每个滑块的 `aria-valuetext`。
   - **每个参数都变一次，守卫两边都钉，两个孪生都钉。** $\beta$、$\beta_1$、$\beta_2$、$\epsilon$、$\kappa$、学习率、步数、开关都在测试里换过值；每个守卫拒绝的一侧钉报错的整句，接受的一侧钉边界上的值能过，空的输入也走一遍；Python 和 TS 的同一个守卫报同样的话（`_js` 按 ECMAScript 的 `Number::toString` 打印，`1e-8` 不写成 `1e-08`）。
   - **注释说查了的，后面就有断言。** 图下的说明和图注里每一句关于图的话，在所有滑块设定上用 lib 核对过（例如「Adam 的轨迹几乎不随 $\kappa$ 变」：$\kappa = 1$ 和 100 之间最多差 $5\times10^{-7}$，不修正时 $10^{-5}$）。
   - **条件跟着走**；**「记号」写全**，图注里的符号也放 `$…$`；**标签、图注、读数在 1280 和 390 下都放得下**（spec 的第五个测试在每种方法和三组 $\kappa$、$\eta$ 下查字没有出框、没有互相压住；「步数」和「25」压住过一次，见 Task 1 的 Step 4）。
   - 滑块的名字写短：「方法」「κ」「学习率 η」「偏差修正」，「学习率 η」「λ」「衰减」，「梯度方向 φ」「范数」。spec 的第一个测试查每个滑块 `boundingBox().width > 100`、名字只占一行；`tests/e2e/slider-track.spec.ts` 也会逐页量到。两档的开关是 `min: 0, max: 1` 的滑块，`aria-valuetext` 是档的名字。
   - 命中路径写 `.viz-svg .xx__hitline, .viz-svg [data-hl-on] .xx__hitline { … }`，点亮时要赢的规则加 `.viz-svg` 前缀，点亮的描边是 2.5px 的 `--link-hl`（第 1 步那一段是 4px）；细线垫 12px 的透明粗线；没有 key 的图例在它不讲的组点亮时变淡、讲的那一组点亮时不变淡（`html[data-hl-active]:not(:has(.opx__walk[data-hl-on])):not(:has(.opx__curve[data-hl-on])) .viz-svg .opx__key { opacity: 0.25; }`）；后两张图的图例按对变淡，每一对只在它讲的那一组点亮时不变淡（`WeightDecayExplorer` 三对、`SteepestExplorer` 四对，E2E 逐对查 `opacity`）；看起来能点、其实没有响应的元素设 `pointer-events: none`。
   - **点亮时的 CSS 在 E2E 里真的用指针点亮、两种主题都查**；折线的粗线用 `pointAtLine` 算出线上一点的屏幕坐标、先用 `elementFromPoint` 确认最上面的是那条粗线再指；手机上再点一次同一组会熄掉，相邻两次指的 key 都不一样。
   - `@step` 的说明里不写全角冒号；⚠️、💡 的注释紧贴在它解释的那一行上面，守卫放在 `@step` 那一行下面、⚠️ / 💡 注释上面；页面显示的代码用到没显示的辅助函数或常量时，「手撕」那一段写一句它是什么、在哪个文件里。
   - 读数里数和单位之间是不换行的空格（`\u00a0`），单元测试按 `\u00a0` 比对。
   - 锚在前面任务写的行上的「原文」，写的是那个任务改完以后的样子（12b 的 D204-1 / C26）；执行时前面的任务被审核改过，先按改过的复核。
9. **每页加了什么（和已有页面的分工，前沿文件 E3、E4）：** training-stability 讲 Adam 作为 loss spike 的来源（$\epsilon$、$\beta_2$、`OLMo 2` 的设置），sgd-momentum-adam 只推更新式和偏差修正、链过去；mlp-backprop 讲梯度裁剪的来历，sgd-momentum-adam 讲裁剪在优化器步里的位置；zero-fsdp 讲优化器状态的显存；data-constrained-scaling 讲数据有限时 weight decay 取多大，adamw-weight-decay 讲 weight decay 本身；weight-tying（`reviewed: true`）讲「AdamW 让嵌入的所有行都动」，residual-stream（`reviewed: true`）讲 Adam 按坐标归一化和特权基，本计划都不改，只在新页里按它们自己的说法指过去；`ml-basics`（还没建）讲 L2 正则和 MAP、初始化和 μP 的参数化，本计划不写。deltanet-family 的 $\beta_t$ 是 delta rule 的步长，不是动量。
10. **`related` 和指针（前沿文件 D 节、E4、D251）：** 见 Architecture 和「14a 决定」的指针一条。改到的已有页面都是 `reviewed: false`，`reviewed`、`updated` 都不动；`reviewed: true` 的页面（qk-norm、weight-tying、residual-stream、params-flops 等）不改，新页面只单向链过去。

### 联动 key

| 页面 | key | 图里 | 代码里 |
|---|---|---|---|
| sgd-momentum-adam | `momentum`、`adam`、`bias` | 当前方法的轨迹、loss 曲线的实线和第一行读数（SGD 和动量用 `momentum`，Adam 用 `adam`，按「方法」的档只有一个在图里）；Adam 时第 1 步那一段和第三行读数 | `sgd_momentum_step`、`adam_step` 的 return，`adam_step` 里偏差修正的一行 |
| adamw-weight-decay | `tau`、`decay`、`norm` | 左边 $1 - 1/e$ 的虚线、$k = \tau$ 的圆点和第一行读数；左边的曲线和第二行读数；右边的曲线、平衡值的虚线和第三行读数 | `timescale` 的 return，`adamw_step` 里解耦衰减的一行，`equilibrium_rms` 的 return |
| lion-sign-descent | `dir`、`dual`、`step` | 左边当前范数的方向 $u$ 和末端的圆点、第一行读数；右边当前范数的曲线和圆点、第二行读数；左边的一步（点线和圆点）、第三行读数 | `steepest_step` 里求 $u$ 的一行、算对偶范数的一行和 return |

每页的 key 不重复；两页之间可以重复（联动只在一页之内）。

### 核对过的数字

规划时按 2026-12-21 能取到的版本读了原文的相关小节（核对笔记在 `.superpowers/sdd/14a-logs/facts/facts-adam.md`、`facts-adamw.md`、`facts-lion.md`、`facts-torch.md`），页面里的数都写了出处（节、式、表、图、版本）。图里的数、「推导」里代入的数和计算题的数由本计划的代码算出，测试逐个核对；「14a 决定」列出最需要再核对的事实。

### 维度表和公式的余量

三页都没有维度表（Compare）。规划时在 4397 上量（命令写 4399），两种配色一样：
- sgd-momentum-adam：1280 下 5 个显示公式最小余量 488px，没有被截断的；390 下展开全部答案最小余量 78px，没有滚动的公式；1280 下 AnnotatedCode 和答案里的代码块都不滚动（`adam_step` 的签名拆成两行以前滚动 5px）。图里 20 个字在 1280 和 390 下都在画板里、互不重叠；四条滑块轨道十种宽度下最窄 208px（1024 下的「偏差修正」），名字都是一行（23px）。
- adamw-weight-decay：1280 下 4 个显示公式最小余量 473px，没有被截断的；390 下展开全部答案最小余量 63px（指数移动平均的两行），没有滚动的公式；1280 下代码块都不滚动（`adamw_step` 的签名拆成两行）。图里 19 个字在 1280 和 390 下都在画板里、互不重叠；三条滑块轨道十种宽度下最窄 210px（1024 下的「学习率 η」），名字都是一行（23px）。
- lion-sign-descent：1280 下 3 个显示公式最小余量 435px，没有被截断的；390 下展开全部答案最小余量 25px（两种范数下最优的一步那一行），没有滚动的公式；1280 下代码块都不滚动。图里 16 个字在 1280 和 390 下都在画板里、互不重叠；两条滑块轨道十种宽度下最窄 195px（1024 下的「梯度方向 φ」），名字都是一行（23px）。
- 改到的已有页面：training-stability 1280 / 390 下最小余量 534 / 124px；data-constrained-scaling 432 / 22px（和改以前一样）；sgd-momentum-adam、adamw-weight-decay 在 Task 4、6 加的句子在「直觉」里，余量不变；mlp-backprop「推导」一节开始前就有两个过宽的式子（1280 下 `cut=1`，见 `batch1-conventions.md` 的「公式宽度」），本计划不动。

## Global Constraints

- **端口：** 绝不使用、也不探测 4321 端口（本机另有一个无关的服务）。
  - E2E 只用这一种方式运行：`env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`。只跑某个文件时在后面加路径，例如 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/sgd-momentum-adam.spec.ts`。4399 是控制方分配给实施者的端口（规划时演练用的是 4397，审核用 4393–4396，控制方用 4398）；控制方指定别的端口时，全文的 4399 一起换。量宽度时起的预览也用 4399，见下面的「测量工具」。
  - E2E 测的是 `dist/`，改了代码或内容要先 `npm run build`。
  - Playwright 的 `webServer` 会复用已经在这个端口上的服务：跑 E2E 前先停掉自己开的 preview，否则测到的是旧的 `dist`。端口上已经有别人的服务时换一个空端口，不要动别人的进程。
  - 跑完用 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 确认没有输出。停服务只停自己开的，按自己记下的、或 `lsof` 查到的自己那个进程的 PID 停（`astro preview` 会自己转到后台，PID 在它打印的那一行里）。别的代理可能同时在 4393–4398 上跑服务，那些进程一律不碰。跑完也查一下有没有自己留下的无头 Chromium。
  - 只监听本机：预览用 `npx astro preview --port 4399 --host 127.0.0.1`，不绑定 `0.0.0.0`。
- **shell：** 命令都写 `command grep`、`command find`。macOS 的 `sed -i` 要写成 `sed -i ''`。不带引号的 heredoc 里不要写反引号。zsh 里变量后面紧跟冒号时写成 `"${rev}:path"`，zsh 也不会按空格拆开 `$G` 这样的变量（要拆时写成数组 `"${G[@]}"`，或写成脚本用 bash 跑）。不要用 `git stash`。
- **每个任务的检查顺序：** `npm run typecheck` → `npx vitest run` → `npm run test:py`（和 CI 版本的 Python，见下） → `npm run build` → E2E 全量 → 题数和措辞的 `command grep`、图的源文件里的缩写、`papers` 的核对、`@step` 里的全角冒号、全角冒号的检查。每一步的预期输出写在任务里。只加单元测试的任务也跑 E2E 全量：它的数字应该不变。本地 E2E 全量大约 6 到 7 分钟。机器负载很高时，偶尔有和本计划无关的测试在 `page.goto`、点击或水合上超时；单独重跑那个 spec 能过的，不算失败。
- **日期：** 新页面的 `updated` 写实施当天的日期（控制方给出，或者 `date +%F`，本地时间）。下面三个新页面的文件里写的 `updated: 2026-12-21` 只是占位，建页面时就换成实施当天。构建拒绝晚于本地当天的日期（D183），不要用 `TZ` 之类的办法绕过。被改的已有页面的 `updated`、`reviewed` 都不动（本计划不整页改写已有页面）。
- **依赖：** 不新增任何 npm 或 Python 依赖。
- **日志和备份：** 写进 `.superpowers/sdd/14a-logs/`（`.superpowers/` 已经 gitignore；开始前 `mkdir -p .superpowers/sdd/14a-logs/bak`），不要只放在 `/tmp`。这个目录里已经有规划时演练的日志和快照（`rec/`、`tmpl/`、`bak/`、`bundles/`、`facts/`、`scripts/`、`*.out`、`*.log`），不用管；备份文件的名字是文件名加 `.bak`。
- **测量工具就地运行：** `.superpowers/sdd/tools/measure.mjs`、`pre-scroll.mjs` 和 `.superpowers/sdd/14a-logs/scripts/` 里的 `slack390.mjs`、`slack390all.mjs`、`svgfit.mjs`、`sliderw.mjs`、`acwide.mjs` 在仓库根目录直接 `node …` 运行，不要拷进仓库根目录。`measure.mjs` 加 `SHOTS=0` 不存截图。量的时候开一个 preview：`npx astro preview --port 4399 --host 127.0.0.1`，每条命令都写 `ORIGIN=http://127.0.0.1:4399/`（`14a-logs/scripts` 里的几个脚本不写时默认是规划时演练用的 4397，`measure.mjs` 默认 4398，所以一定要写）。量完按 PID 停掉；4399 被别人占着时换一个空端口。
- **Python：** 用 `npm run test:py`，有 `.venv/` 就用里面的 Python。不要往全局 Python 里 `pip install`。只跑一个文件时在后面加路径：`npm run test:py -- solutions/optimization/test_adam.py`。`pytest.ini` 的 `addopts` 已经有 `-q`，命令里不要再加 `-q`，变异检查时用 `-q -o addopts=` 换掉它。`pytest.ini` 不用改（见 Architecture）。和 `torch.optim` 比较的测试用 CPU、float64，两个版本的 `torch`（2.12.0 和 2.15.0）都要过。
  - CI 版本的 venv：`/private/tmp/p8d-t215`，它是指向 `.superpowers/sdd/ci-venv` 的符号链接；不在时用 `ln -sfn "$PWD/.superpowers/sdd/ci-venv" /private/tmp/p8d-t215` 重建，不要改这个 venv。每个任务的完整检查也用它跑一遍 `python -m pytest`（它的 `torch` 是 CI 的 2.15.0）；没有就跳过，在报告里说。
  - 做「确认测试抓得住典型的错误」那几步时，先执行 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`，并在命令前加 `PYTHONDONTWRITEBYTECODE=1`。
  - 这几步改的文件都还没提交：恢复要靠备份，**不要用 git 的检出或还原命令恢复文件**，那会把同一任务里其他还没提交的修改也一起冲掉。改之前 `cp <文件> .superpowers/sdd/14a-logs/bak/<文件名>.bak`，看完 `cp` 回来，再用 `cmp` 确认和备份一样。
  - 变异检查和完整检查不要同时跑（AnnotatedCode 在构建时读解法文件），两个变异检查也不要同时跑（它们共用备份）。提交前再清一次 `__pycache__`。
  - 一个变异跑了 5 分钟还没结束就按 PID 停掉，算「抓得住」以外的问题记下来，不要让它一直跑（本计划的库和解法里的循环都有固定的步数）。
- **import 路径：** `src/lib/**` 和 `src/components/viz/**` 用相对路径（Vitest 没有 `@/` 别名）；MDX 和 `.astro` 用 `@/`；解法和测试按模块名 import（`from adam import …`）。
- **内容规则：**
  - 界面和正文用中文，技术术语保留英文。只用公开资料，网站对整个互联网公开。使用包容性用语。
  - 新页面的头部：`reviewed: false`，`updated` 写实施当天（见上面的「日期」）。不用 YAML 锚点和 `<<:` 合并键。被改的已有页面不改 `updated`，也不改 `reviewed`。`reviewed: true` 的页面一页都不改（本计划改的已有页面 training-stability、mlp-backprop、data-constrained-scaling 都是 `reviewed: false`；qk-norm、weight-tying、residual-stream、params-flops 是 `reviewed: true`，不动）。
  - YAML 的普通标量里不能有「空格 + 冒号 + 空格」，也不能以反引号开头（这样的行整行加单引号）。keyPoints 最多 5 条，单引号里的 `'` 写成 `''`；单引号的标量里不能有英文的单引号。
  - `related` 只能指向已经存在的知识点，而且必须双向，最多 8 个。构建检查，`samples.spec.ts` 也查。每个任务结束时都要双向成立。
  - 正文的二级标题只有 `## 直觉`、`## 图示`、`## 推导`、`## 手撕`，按这个顺序。
  - 题目 `id` 用 kebab-case、全站唯一，前缀见 Design decision 2。题目 `type` ∈ 概念 / 对比 / 计算 / 开放 / 手撕。答案是 Markdown + KaTeX。正文和答案都**不用表格**，用列表。
  - 「对比」题题干以「对照本页「图示」一节，」开头；答案里有一条「**在图上看。**」对着图说。
  - 论文的 `year` 用 arXiv 编号的年份，没有 arXiv 号的用 `url` 和发表的年份（博客、代码和文档写读到的那一版的 tag 或日期）。`papers` 按年份排，同一年里 arXiv 条目按 id 排在前面。页面里按 id 引用的论文都进 `papers`，没引用的不进。
  - **2026 年 6 月以后的论文：** 见 Design decision 6。本计划里的内容已经按这个要求写好，照抄即可，不要自行增补数字。
  - keyPoint 写单篇论文的结论时带上 arXiv 号。
  - 全大写缩写（至少两个大写字母）必须已经登记在 `src/data/glossary.ts`，否则构建失败。代码、公式、反引号、链接地址、MDX 组件的属性、论文标题里的不算；头部的 `title`、`summary`、`keyPoints`、`stats` 的 `label` 和题目都要算。连字符连着的名字（`Transformer-XL` 的 `XL`、`SWAN-GPT`）也会被拦下。罗马数字单独写也会被拦下。
  - **写作口径：** 见 Design decision 7。第一次出现的术语写全称；名字放反引号。
  - 措辞（4a 终审）：完整检查里的 `command grep` 查的那几种说法都不要写（同一行里先有「少」后有「倍」也会命中，「多少」也算；「至少」也算；「缩小」也算；「乘以」「单作者」也算，同一行里「省」或「慢」后面有「倍」也算）；倍数写「是它的 x 倍」；乘法写「乘上 x」；「最多」表示 up to；引用别的页面写「「〈页面标题〉」那一页」，引用本页写「本页「〈节名〉」一节」；不写题目 id；不写「下一题」；正文里的数学符号放进 `$…$`，代码标识符放进反引号；一句话里最多一个全角冒号（页面标题里的冒号也算：一句只引一个带冒号的标题，引用它的那一句里不能再有别的全角冒号；`python3 .superpowers/sdd/10c-logs/colons.py <文件>` 检查）；不写给写作者看的话（规划、作者、计划这类词）；颜色的说法两种主题都成立（写主色、警示色、灰色，不写深浅）；百分数和百分点分清。
  - 公式宽度：1280 宽下不能有被截断的公式；不要用 `\qquad` 把两个式子连成一行，放不下的拆成两个 `$$` 或用 `aligned`；新页面在 390 上不能有滚动的公式，答案里的显示公式要短。
  - 代码块宽度：答案里的代码块和 AnnotatedCode 在 1280 上不能横向滚动（`pre-scroll.mjs` 报 0），注释写短、不要对齐注释，长的一行拆成两行（一行超过约 90 个字符时 AnnotatedCode 在 1280 下就会滚动，`scripts/acwide.mjs` 列出是哪一行）。
  - 本计划没有维度表（Compare）；以后加表时 1280 下余量至少 30px（CI 的字体宽约 1.2%），390 下不横向溢出。
  - MDX 里组件属性不能出现 `>`。正文里 `$…$` 以外不要写 `{`、`}`。`Callout` 的 `type` 只有 `warn`、`ask`、`ok`。
- **代码：**
  - 手撕代码用 `# @step:n 说明`（单独一行，说明里不写全角冒号）、`# @hl:key`、`# @region:main` / `# @endregion` 标记；⚠️ 和 💡 的注释各占一行，放在它解释的那一行代码正上方，守卫放在注释上面。
  - 一个页面里的 `data-hl` key 不重复（见「联动 key」）。
  - 三个解法都只用 NumPy（测试另用 CPU 上的 `torch` 对 `torch.optim`）；比较的值都用 float64。三角函数、`exp`、`log` 的结果在不同的 libm 上最后几位可能不同，测试里和它们比较时写 `rtol=0` 和明确的 `atol`，理由写在注释里；逐个相等只用在整数、2 的幂和按同一个式子算出来的两边。
  - 每个守卫两侧都钉：拒绝的一侧钉报错的整句（`match` 写全），接受的一侧钉边界上的值能过；有 TypeScript 孪生的，两边报同样的话（逐字一样）。
- **图：**
  - 颜色只用 `src/styles/tokens.css` 的变量。文字只用 `--text`、`--text-2`、`--accent`、`--warn-text`。条形上不写字。`tests/unit/contrast.test.ts` 不用改。
  - CSS 只追加到 `src/styles/viz.css` 末尾，不改已有规则。类名前缀见 Design decision 2。
  - 命中路径写成 `.viz-svg .xx__hit, .viz-svg [data-hl-on] .xx__hit { … }`（D166）。点亮时要赢的规则也加 `.viz-svg` 前缀。细的柱子和小格子垫一块透明的矩形、细的线垫一条 12px 的透明粗线接指针；看起来能点、其实没有响应的元素设 `pointer-events: none`。
  - 带 `data-hl` 的 `g` 不要嵌套。SVG 里的文字宽度要实测（`svgfit.mjs`、spec 里的 `expectFiguresFit`）。
  - React 组件里一段文字有变量时用一个模板字符串写成一个文字节点（单元测试查没有注释节点）。
  - 单元测试钉「哪一个是哪一个」（Design decision 8 的第一条）：每个格子、每根柱子、每个刻度、每条虚线和短线、每个图例对、每个读数的 key 和每个滑块的参数（组件导出的 `XX_PARAMS`）；图下的说明里关于形状的每一句在所有设定上用 lib 核对。
  - E2E 只用 `toHaveText` / `toContainText` / 计数 / 属性 / 计算样式断言，不比较 HTML。手机上用 `tap`。Explorable 用 `hydrate()` 等水合以后再操作。点亮时的样式用真的指针（`hover`，手机上 `tap`）点亮以后查，两种主题各查一遍（Design decision 8）。
  - 测试要能区分方案：每个任务的「确认测试抓得住典型的错误」一步写了换一种实现时应该失败的测试（brief 点名的几种都在：Adam 的 $m$ 或 $v$ 不做偏差修正、$\epsilon$ 在开方里面或加在修正以前、$\beta_1$ 和 $\beta_2$ 对调、步数从 0 数、$v$ 用 $|g|$；SGD 的动量写成 $\beta b + (1-\beta)g$、Nesterov 被丢掉、学习率乘进缓冲；AdamW 的衰减乘不乘学习率、在 Adam 的更新之前还是之后、L2 加进梯度代替解耦的衰减、衰减用到页面说不衰减的参数上；Lion 的两个 $\beta$ 对调、用动量的符号代替插值的符号、$\mathrm{sign}(0)$ 当成 ±1、不衰减；最速下降的 $\ell_\infty$ 方向按 $\ell_2$ 范数归一化、丢掉对偶范数的尺度；图里每一条线、每个刻度、图例对、读数的 key、滑块的名字、范围、初值和写法的对调，守卫两侧的放宽和收紧，点亮时的线宽、底色和变淡）。
  - 每张图都要在 1280×800 和 390×844 下、亮色和暗色主题下各看一遍（Task 2、4、6 的「人工看一遍」）。
- **修改已有文件：** 每处修改都写成「原文 / 改成」两个代码块。原文在文件里恰好出现一次，可能只是一行里的一段；代码块末尾的换行只是排版，不算在原文里。用编辑工具做精确替换，不要凭印象重写整段。「末尾追加（前面空一行）」是在文件末尾先加一个空行，再加代码块的内容和一个换行。本计划开始以前就有的原文对不上时，按「依赖已有页面的原文」一节处理。
- **网址：** 线上地址是 `/llm-knowledge/<module>/<id>/`，本地 preview 的 base 是 `/`。E2E 里写相对路径（`optimization/sgd-momentum-adam/`）。
- **分支与提交：** 在 `plan-14a-optimizers` 分支上工作（控制方从 `main` 建），每个任务一个提交，提交信息逐字使用任务里给的。`git add` 只加任务里列出的文件（不要 `git add -A`）。git 的用户名和 noreply 邮箱已经配好，不要改 git config。不要 push、不要合并，由控制方合并和部署。
- **评审快照：** 评审要拷一份树时，`node_modules` 用 `cp -cR` 克隆，不要软链，并删掉 `node_modules/.astro`；同时跑的两个评审用不同端口。

---

## File Structure

| 文件 | 职责 | 任务 |
|---|---|---|
| `src/lib/opt-path.ts`、`src/components/viz/OptPathExplorer.tsx`、`tests/unit/opt-path.test.tsx`（新） | 病态二次函数、SGD、动量和 Adam 的一步（`torch` 的写法）、50 步的轨迹和 loss 比、读数和几何，sgd-momentum-adam 的 Explorable | 1 |
| `src/styles/viz.css`（末尾追加） | `opx__`、`wdx__`、`stx__` 各一节 | 1、3、5 |
| `solutions/optimization/adam.py` + `test_adam.py`（新） | 带动量的 SGD（含 Nesterov）和 Adam 的一步、图的轨迹和读数（NumPy，必做；测试对 `torch.optim.SGD`、`torch.optim.Adam`） | 2 |
| `src/content/topics/optimization/sgd-momentum-adam.mdx`、`tests/e2e/sgd-momentum-adam.spec.ts`（新） | 知识点内容和 E2E；模块的第一页（带出模块页和首页卡片） | 2 |
| training-stability 的 MDX 和 spec（Task 2） | `stability-adam` 答案里的一句指针和 `related` | 2 |
| mlp-backprop 的 MDX（Task 2） | 「梯度裁剪」一条的一句指针和 `related`（它的 spec 不查 `related`） | 2 |
| `src/data/glossary.ts`（Task 2） | `SGD` 加 `topic: 'sgd-momentum-adam'` | 2 |
| `src/lib/weight-decay.ts`、`src/components/viz/WeightDecayExplorer.tsx`、`tests/unit/weight-decay.test.tsx`（新） | 解耦衰减下过去的更新在当前权重里的份量、每个坐标的均方根和平衡值、读数和几何，adamw-weight-decay 的 Explorable | 3 |
| `solutions/optimization/adamw.py` + `test_adamw.py`（新） | AdamW 和 Adam 加 L2 的一步、参数组、时间尺度、平衡的均方根、图的孪生（NumPy，必做；测试对 `torch.optim.AdamW`、`torch.optim.Adam`） | 4 |
| `src/content/topics/optimization/adamw-weight-decay.mdx`、`tests/e2e/adamw-weight-decay.spec.ts`（新） | 知识点内容和 E2E；模块的第二页 | 4 |
| data-constrained-scaling 的 MDX（Task 4） | 「**正则。**」一条的最后一句换成指向 adamw-weight-decay 的指针（`related` 不变） | 4 |
| `src/lib/steepest.ts`、`src/components/viz/SteepestExplorer.tsx`、`tests/unit/steepest.test.tsx`（新） | 二维梯度在 $\ell_2$、$\ell_\infty$ 单位球上最速下降的方向、对偶范数和一步，读数和几何，lion-sign-descent 的 Explorable | 5 |
| `solutions/optimization/lion.py` + `test_lion.py`（新） | Lion 的一步、一个范数下的最速下降、图的孪生（NumPy，必做；`torch` 没有 Lion，测试对算法 2 和 Program 1 的照抄和论文的性质） | 6 |
| `src/content/topics/optimization/lion-sign-descent.mdx`、`tests/e2e/lion-sign-descent.spec.ts`（新） | 知识点内容和 E2E；模块的第三页 | 6 |
| sgd-momentum-adam 的 MDX 和 spec（Task 4、6） | 「直觉」最后一段末尾指向 adamw-weight-decay、lion-sign-descent 的两句和 `related` | 4、6 |
| adamw-weight-decay 的 MDX 和 spec（Task 6） | 「直觉」第二段末尾指向 lion-sign-descent 的一句和 `related` | 6 |
| `README.md`（改） | 图组件、联动 key、现有的解法 | 1–6 |

## 预期的数字

**基线（明确的假设）：** `61bbaf4` 的副本上的完整检查，规划时量的：typecheck 0，Vitest 142 个文件 / 1371 个测试，pytest 两个 Python 都是 1189，127 页，E2E 1742 passed + 12 skipped，题库 591（概念 187、对比 109、计算 99、开放 113、手撕 83），首页「优化器与训练动态」「待补充」、「位置编码」「7 个知识点 · 40 题」、「手撕代码」「103 个知识点 · 88 题」、「SFT 与 PEFT」「10 个知识点 · 55 题」、「预训练」「11 个知识点 · 60 题」。这和 13b 的计划写的 Task 6 以后的数字一样。开始前先跑一次完整检查；`main` 上的数和这里不同时，下表每一格按同样的差值平移，**增量**（最后一列）不变。

每个任务结束时：

| 任务结束后 | Vitest（文件 / 测试） | pytest | 页面 | E2E passed / skipped | 题库 | 增量从哪来 |
|---|---|---|---|---|---|---|
| 开始前 | 142 / 1371 | 1189 | 127 | 1742 / 12 | 591 | — |
| Task 1 | 143 / 1394 | 1189 | 127 | 1742 / 12 | 591 | `opt-path.test.tsx` 23 个（+1 / +23） |
| Task 2 | 143 / 1394 | 1203 | 129 | 1756 / 12 | 597 | `test_adam.py` 14 个；`sgd-momentum-adam.spec.ts` 6 个 × 2 个项目，加上按知识点和模块算的测试；知识点 1 页和模块页 1 页；题 +6 |
| Task 3 | 144 / 1411 | 1203 | 129 | 1756 / 12 | 597 | `weight-decay.test.tsx` 17 个（+1 / +17） |
| Task 4 | 144 / 1411 | 1218 | 130 | 1770 / 12 | 602 | `test_adamw.py` 15 个；`adamw-weight-decay.spec.ts` 6 个 × 2 个项目，`samples.spec.ts` 按知识点数多 2 个；知识点 1 页；题 +5 |
| Task 5 | 145 / 1427 | 1218 | 130 | 1770 / 12 | 602 | `steepest.test.tsx` 16 个（+1 / +16） |
| Task 6 | 145 / 1427 | 1231 | 131 | 1784 / 12 | 607 | `test_lion.py` 13 个；`lion-sign-descent.spec.ts` 6 个 × 2 个项目，`samples.spec.ts` 按知识点数多 2 个；知识点 1 页；题 +5 |

**站点级的数字：**
- 题库：Task 2 后 597 道（概念 189、对比 110、计算 100、开放 114、手撕 84），Task 4 后 602 道（概念 191、对比 111、计算 101、开放 114、手撕 85），Task 6 后 607 道（概念 193、对比 112、计算 102、开放 114、手撕 86）。sgd-momentum-adam 加了 6 道：概念 2，计算、对比、开放、手撕各 1；adamw-weight-decay、lion-sign-descent 各加 5 道：概念 2，计算、对比、手撕各 1。
- 首页卡片：「优化器与训练动态」从「待补充」到 Task 2 后「1 个知识点 · 6 题」、Task 4 后「2 个知识点 · 11 题」、Task 6 后「3 个知识点 · 16 题」；「手撕代码」从「103 个知识点 · 88 题」到 Task 2 后「104 · 89」、Task 4 后「105 · 90」、Task 6 后「106 · 91」；其他模块不变。
- 模块页 `/optimization/`：Task 2 起生成，Task 2 后 1 张卡片：sgd-momentum-adam「6 道面试题 · 含手撕」；Task 4 后多 adamw-weight-decay「5 道面试题 · 含手撕」，Task 6 后多 lion-sign-descent「5 道面试题 · 含手撕」，按 order 排。
- E2E 里的这些数字由 `tests/e2e/content.ts` 在测试时读 `src/content` 算出（`home.spec.ts`、`module.spec.ts`、`smoke.spec.ts`、`samples.spec.ts` 都不用手改）；每个页面任务的完整检查用 `command grep` 核对一次题数。

---

## Tasks

### Task 1: sgd-momentum-adam 的 Explorable（`OptPathExplorer`）

**推荐模型：** standard（三个新文件照抄；CSS 末尾追加；README 一处按原文替换）

**Files:**
- Create: `src/lib/opt-path.ts`、`src/components/viz/OptPathExplorer.tsx`、`tests/unit/opt-path.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `opx__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`Explorable`、`Board`、全站的联动高亮（和 13b 的 `NopeExplorer` 一样的用法）。不依赖已有的库。
- Produces：
  - `src/lib/opt-path.ts`：设定 `OP_H`（10）、`OP_X0`（−1）、`OP_Y0`（0.5）、`OP_STEPS`（50）、`OP_BETA`（0.9）、`OP_BETA1`（0.9）、`OP_BETA2`（0.999）、`OP_EPS`（1e-8）；滑块的取值 `OP_KAPPAS`（1、2、5、10、20、50、100）、`OP_ETAS`（0.01、0.02、0.05、0.1、0.15、0.19）、`OP_METHODS`（`SGD`、`动量`、`Adam`）、`OP_KEYS`（`momentum`、`momentum`、`adam`）、`OP_BC_NAMES`（`开`、`关`）、`OP_INIT`（`{ method: 0, kappa: 6, eta: 5, bc: 0 }`，是档的下标：SGD、$\kappa = 100$、$\eta = 0.19$、修正开）；`opLoss`、`opGrad`、`opMomentumStep(theta, g, buf, lr, beta)`（torch 的写法：第一步缓冲是 $g$ 的拷贝，以后 $b \leftarrow \beta b + g$，$\theta \leftarrow \theta - \eta b$）、`opAdamStep(theta, g, m, v, t, lr, beta1, beta2, eps, bc)`（`bc` 是 0 时除以 $1 - \beta^t$，1 时不修正；$\epsilon$ 加在开方和修正之后）、`opPath(method, kappa, lr, bc)`（51 个点）、`opLossRatios`、`opSci`（两位有效数字，`\u00a0×\u00a010` 加上标的指数）、`opReadouts`（`name`、`key`、`ratio`、`first`、`sgd`、`dx`、`dy`、`times`）；几何 `OPX`、`opxX`、`opxY`、`opxStep`、`opxLoss`。坏的参数抛整句（方法不是 0、1、2，开关不是 0 或 1，$\kappa$ 小于 1 或不是有限数，学习率不是正的有限数，$\beta$ 不在 $[0, 1)$，$t$ 不是正整数，$\beta_1$、$\beta_2$ 不在 $[0, 1)$，$\epsilon$ 不是非负的有限数，坐标、步数和 loss 比出了画板的范围）。
  - `src/components/viz/OptPathExplorer.tsx`：命名导出 `PathPlot({ method, ki, ei, bc })`、默认导出 `OptPathExplorer`（页面里用 `client:visible`），四个滑块的参数导出成 `OP_PARAMS`（单元测试逐个核对名字、范围、初值和每一档的写法）。滑块的 key 是 `method`、`k`、`e`、`bc`，名字是「方法」「κ」「学习率 η」「偏差修正」。
  - 联动 key：`momentum`（SGD 和动量时：轨迹、实线和第一行读数）、`adam`（Adam 时：同样三样）、`bias`（只在 Adam 时：第 1 步那一段和第三行读数）；第二行读数没有 key。Task 2 的解法给这三个 key 各挂一行代码。
  - 类名（Task 2 的 E2E 用）：`opx`（`data-method`、`data-kappa`、`data-eta`、`data-bc`）、`opx__contour`、`opx__min`、`opx__walk`、`opx__hitline`、`opx__path`、`opx__end`、`opx__first`、`opx__step1`、`opx__start`、`opx__frame`、`opx__grid`、`opx__grid--1pc`、`opx__curve`、`opx__loss`、`opx__loss--ref`、`opx__tick`、`opx__ytick`、`opx__title`、`opx__key`、`opx__swatch`、`opx__name`、`opx__read`、`opx__row-read`、`opx__note`，读数的 `b[data-v]`（`ratio`、`first`、`sgd`、`dx`、`dy`）。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/opt-path.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import OptPathExplorer, { OP_PARAMS, PathPlot } from '../../src/components/viz/OptPathExplorer';
import {
  OP_BC_NAMES,
  OP_BETA,
  OP_BETA1,
  OP_BETA2,
  OP_EPS,
  OP_ETAS,
  OP_H,
  OP_INIT,
  OP_KAPPAS,
  OP_KEYS,
  OP_METHODS,
  OP_STEPS,
  OP_X0,
  OP_Y0,
  OPX,
  opAdamStep,
  opGrad,
  opLoss,
  opLossRatios,
  opMomentumStep,
  opPath,
  opReadouts,
  opSci,
  opxLoss,
  opxStep,
  opxX,
  opxY,
} from '../../src/lib/opt-path';

const render = (method: number, ki: number, ei: number, bc: number) => renderToStaticMarkup(<PathPlot method={method} ki={ki} ei={ei} bc={bc} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const range = (a: number, b: number) => Array.from({ length: b - a + 1 }, (_, k) => a + k);
const pathPoints = (p: number[][]) => p.map((q) => `${opxX(q[0])},${opxY(q[1])}`).join(' ');
const lossPoints = (r: number[]) => r.map((x, t) => `${opxStep(t)},${opxLoss(x)}`).join(' ');
const short = (s: string) => s.replace('\u00a0×\u00a010', 'e');
const NB = '\u00a0';
const SETTINGS = OP_KAPPAS.flatMap((k) => OP_ETAS.map((e) => [k, e] as const));
const VARIANTS: readonly (readonly [number, number])[] = [[0, 0], [1, 0], [2, 0], [2, 1]];
// 四种（SGD、动量、Adam 修正、Adam 不修正）在 7 个 κ × 6 个 η 上的读数：50 步后的 loss 比（「e」代替「 × 10」）和第一次低于 1% 的步数，按 κ 再按 η 排
const SGD_R = '2.7e⁻⁵,2.0e⁻¹⁰,7.9e⁻³¹,0,7.9e⁻³¹,2.7e⁻⁵,4.0e⁻³,1.8e⁻⁵,2.1e⁻¹³,5.3e⁻³¹,2.6e⁻³¹,8.9e⁻⁶,5.9e⁻²,7.5e⁻³,1.2e⁻⁵,9.1e⁻¹¹,1.4e⁻¹⁶,1.5e⁻⁵,1.0e⁻¹,3.8e⁻²,1.7e⁻³,7.6e⁻⁶,2.5e⁻⁸,1.9e⁻⁵,1.0e⁻¹,6.1e⁻²,1.3e⁻²,9.9e⁻⁴,6.9e⁻⁵,3.0e⁻⁵,6.1e⁻²,5.0e⁻²,2.7e⁻²,9.8e⁻³,3.5e⁻³,1.6e⁻³,3.5e⁻²,3.1e⁻²,2.3e⁻²,1.4e⁻²,8.5e⁻³,5.7e⁻³'.split(',');
const SGD_F = [22,11,4,1,4,22,41,20,8,4,3,17,null,47,19,9,6,20,null,null,33,16,11,21,null,null,null,28,19,23,null,null,null,50,33,29,null,null,null,null,45,37];
const MOM_R = '4.4e⁻³,9.3e⁻⁴,5.0e⁻³,2.5e⁻³,5.9e⁻³,5.2e⁻³,1.5e⁻³,3.3e⁻³,3.2e⁻³,4.1e⁻³,4.2e⁻³,4.6e⁻³,4.9e⁻³,2.6e⁻³,4.7e⁻³,1.8e⁻³,5.5e⁻³,3.8e⁻³,4.2e⁻³,2.2e⁻³,3.6e⁻³,3.0e⁻³,4.6e⁻³,4.8e⁻³,3.7e⁻³,1.3e⁻³,4.3e⁻³,2.1e⁻³,5.0e⁻³,5.2e⁻³,1.5e⁻²,1.2e⁻³,4.9e⁻³,2.7e⁻³,5.5e⁻³,5.2e⁻³,2.0e⁻²,6.5e⁻³,4.8e⁻³,2.5e⁻³,5.7e⁻³,5.2e⁻³'.split(',');
const MOM_F = [5,3,6,1,3,43,33,24,27,27,35,34,14,23,23,24,19,41,24,17,23,33,26,43,33,23,27,30,17,43,null,31,19,27,10,43,null,44,23,27,17,43];
const ADAM_R = '2.4e⁻¹,2.7e⁻²,1.2e⁻³,6.2e⁻⁴,6.5e⁻⁴,3.2e⁻³,2.0e⁻¹,2.4e⁻²,9.6e⁻⁴,1.0e⁻³,8.4e⁻⁴,3.2e⁻³,1.5e⁻¹,1.8e⁻²,6.5e⁻⁴,1.7e⁻³,1.2e⁻³,3.2e⁻³,1.1e⁻¹,1.3e⁻²,4.3e⁻⁴,2.1e⁻³,1.4e⁻³,3.2e⁻³,7.5e⁻²,1.0e⁻²,2.6e⁻⁴,2.5e⁻³,1.5e⁻³,3.2e⁻³,5.1e⁻²,7.9e⁻³,1.3e⁻⁴,2.8e⁻³,1.7e⁻³,3.2e⁻³,4.2e⁻²,6.9e⁻³,7.8e⁻⁵,2.9e⁻³,1.7e⁻³,3.2e⁻³'.split(',');
const ADAM_F = [null,null,24,28,22,19,null,null,26,29,22,19,null,null,28,29,22,19,null,null,28,29,22,19,null,null,28,29,23,20,null,48,28,18,23,20,null,29,11,17,13,11];
const ADAM_NOBC_R = '1.4e⁻⁴,1.1e⁻³,8.2e⁻⁴,1.5e⁻³,1.4e⁻³,1.5e⁻³,1.8e⁻⁴,1.6e⁻³,1.0e⁻³,1.3e⁻³,1.2e⁻³,1.4e⁻³,2.5e⁻⁴,2.4e⁻³,1.3e⁻³,8.7e⁻⁴,9.0e⁻⁴,1.3e⁻³,2.9e⁻⁴,2.9e⁻³,1.5e⁻³,5.7e⁻⁴,6.6e⁻⁴,1.2e⁻³,3.3e⁻⁴,3.3e⁻³,1.7e⁻³,3.4e⁻⁴,4.8e⁻⁴,1.1e⁻³,3.6e⁻⁴,3.7e⁻³,1.8e⁻³,1.7e⁻⁴,3.4e⁻⁴,1.1e⁻³,3.7e⁻⁴,3.8e⁻³,1.9e⁻³,9.8e⁻⁵,2.8e⁻⁴,1.0e⁻³'.split(',');
const ADAM_NOBC_F = [41,27,25,17,13,28,41,28,25,17,13,28,41,28,24,16,13,28,28,28,24,16,13,28,27,28,17,16,13,24,27,28,17,11,13,24,10,17,17,11,13,24];

describe('the quadratic and the two update rules', () => {
  it('the setting: h_y = 10, start (−1, 0.5), 50 steps, β = 0.9, Adam’s torch defaults, the slider values and the switches', () => {
    expect([OP_H, OP_X0, OP_Y0, OP_STEPS, OP_BETA, OP_BETA1, OP_BETA2, OP_EPS]).toEqual([10, -1, 0.5, 50, 0.9, 0.9, 0.999, 1e-8]);
    expect(OP_KAPPAS).toEqual([1, 2, 5, 10, 20, 50, 100]);
    expect(OP_ETAS).toEqual([0.01, 0.02, 0.05, 0.1, 0.15, 0.19]);
    expect(OP_METHODS).toEqual(['SGD', '动量', 'Adam']);
    expect(OP_KEYS).toEqual(['momentum', 'momentum', 'adam']);
    expect(OP_BC_NAMES).toEqual(['开', '关']);
    expect(OP_INIT).toEqual({ method: 0, kappa: 6, eta: 5, bc: 0 });
  });

  it('f = ½(h_x x² + h_y y²) with h_x = 10/κ, h_y = 10, and its gradient; κ is guarded', () => {
    expect(opLoss([-1, 0.5], 1)).toBe(6.25);
    expect(opLoss([-1, 0.5], 10)).toBe(1.75);
    expect(opLoss([2, 0], 4)).toBe(5);
    expect(opGrad([-1, 0.5], 10)).toEqual([-1, 5]);
    expect(opGrad([3, -2], 2)).toEqual([15, -20]);
    // 守卫的两侧：κ = 1 能过，比 1 小、无穷、NaN 报错
    expect(opLoss([0, 0], 1)).toBe(0);
    for (const bad of [0.5, 0, Infinity, NaN]) {
      expect(() => opLoss([0, 0], bad)).toThrow(`kappa must be a finite number of at least 1, got ${bad}`);
      expect(() => opGrad([0, 0], bad)).toThrow(`kappa must be a finite number of at least 1, got ${bad}`);
    }
  });

  it('momentum the torch way: the first buffer is g itself, then b = βb + g, and θ moves by η b (η outside the buffer); β = 0 is SGD', () => {
    const s1 = opMomentumStep([1, 2], [0.5, -1], null, 0.1, 0.9);
    expect(s1.buf).toEqual([0.5, -1]);
    expect(s1.theta).toEqual([1 - 0.1 * 0.5, 2 + 0.1]);
    const g = [0.5, -1];
    const first = opMomentumStep([0, 0], g, null, 1, 0.9);
    first.buf[0] = 99;
    expect(g).toEqual([0.5, -1]); // 缓冲是梯度的拷贝，不是同一个数组
    const s2 = opMomentumStep(s1.theta, [1, 1], s1.buf, 0.1, 0.9);
    expect(s2.buf).toEqual([0.9 * 0.5 + 1, 0.9 * -1 + 1]);
    expect(s2.theta).toEqual([s1.theta[0] - 0.1 * (0.9 * 0.5 + 1), s1.theta[1] - 0.1 * (0.9 * -1 + 1)]);
    // (1 − β) 加权的写法给的是 0.9·0.5 + 0.1·1 = 0.55，不是 1.45
    expect(s2.buf[0]).not.toBeCloseTo(0.55, 5);
    // β 换一个值；β = 0 时缓冲就是这一步的梯度
    expect(opMomentumStep([0, 0], [2, 4], [1, 1], 0.5, 0.5).buf).toEqual([2.5, 4.5]);
    expect(opMomentumStep([0, 0], [2, 4], [1, 1], 0.5, 0.5).theta).toEqual([-1.25, -2.25]);
    expect(opMomentumStep([1, 1], [2, 4], [7, 7], 0.25, 0).theta).toEqual([0.5, 0]);
    // 守卫的两侧：β = 0 和 0.999 能过，1 和 −0.1 报错；学习率要是正的有限数
    expect(opMomentumStep([0], [1], [1], 1, 0.999).buf).toEqual([1.999]);
    for (const bad of [1, -0.1, NaN]) expect(() => opMomentumStep([0], [1], null, 1, bad)).toThrow(`beta must be in [0, 1), got ${bad}`);
    for (const bad of [0, -0.1, Infinity, NaN]) expect(() => opMomentumStep([0], [1], null, bad, 0.9)).toThrow(`the learning rate must be a positive finite number, got ${bad}`);
    expect(opMomentumStep([], [], null, 0.1, 0.9)).toEqual({ theta: [], buf: [] });
  });

  it('Adam: m and v are moving averages of g and g², bias-corrected by 1 − β^t, and ε is added after the square root', () => {
    // 第 1 步、修正：更新是 η g/(|g| + ε)；ε = 0.1 时和「ε 在开方里面」（2/√4.1）、「ε 加在修正以前」分得开
    const a = opAdamStep([0, 0], [2, -0.5], [0, 0], [0, 0], 1, 0.1, 0.9, 0.999, 0.1, 0);
    // toBeCloseTo(…, 14)：|差| < 5 × 10⁻¹⁵；(1 − β₁)g 再除以 1 − β₁ 和 g 可能差在末位
    expect(a.theta[0]).toBeCloseTo(-0.1 * (2 / 2.1), 14);
    expect(a.theta[1]).toBeCloseTo(0.1 * (0.5 / 0.6), 14);
    expect(Math.abs(a.theta[0] + 0.1 * (2 / Math.sqrt(4.1)))).toBeGreaterThan(1e-3);
    expect(Math.abs(a.theta[0] + 0.1 * (Math.sqrt(0.001) / 0.1) * (0.2 / (Math.sqrt(0.004) + 0.1)))).toBeGreaterThan(1e-3);
    expect(a.m).toEqual([0.1 * 2, 0.1 * -0.5].map((x) => x * ((1 - 0.9) / 0.1)));
    expect(a.v[0]).toBeCloseTo(0.004, 15);
    // 不修正（bc = 1）、ε = 0：第 1 步是 η(1 − β₁)/√(1 − β₂) = 3.16η 乘上 sign(g)
    const b = opAdamStep([0, 0], [2, -0.5], [0, 0], [0, 0], 1, 0.1, 0.9, 0.999, 0, 1);
    expect(b.theta[0] / -0.1).toBeCloseTo(0.1 / Math.sqrt(0.001), 12);
    expect(b.theta[1] / 0.1).toBeCloseTo(0.1 / Math.sqrt(0.001), 12);
    // 第 2 步：v 来自 g²（用 |g| 的话第二维不一样），β₁、β₂ 对调的话也不一样
    const c = opAdamStep(a.theta, [-1, 3], a.m, a.v, 2, 0.1, 0.9, 0.999, 0, 0);
    const m2 = [0.9 * a.m[0] + 0.1 * -1, 0.9 * a.m[1] + 0.1 * 3];
    const v2 = [0.999 * a.v[0] + 0.001 * 1, 0.999 * a.v[1] + 0.001 * 9];
    const want = [0, 1].map((i) => a.theta[i] - (0.1 * (m2[i] / (1 - 0.81))) / Math.sqrt(v2[i] / (1 - 0.998001)));
    // 1 − 0.9² 和 1 − 0.999² 在这里按常数写，和 Math.pow 差在末几位：toBeCloseTo(…, 12) 即 |差| < 5 × 10⁻¹³
    want.forEach((x, i) => expect(c.theta[i]).toBeCloseTo(x, 12));
    const swapped = opAdamStep(a.theta, [-1, 3], a.m, a.v, 2, 0.1, 0.999, 0.9, 0, 0);
    expect(Math.abs(swapped.theta[1] - c.theta[1])).toBeGreaterThan(1e-3);
    // t 从 1 数：t = 2 当成第 1 步（少修正一次）会给出不同的数
    expect(Math.abs(opAdamStep(a.theta, [-1, 3], a.m, a.v, 1, 0.1, 0.9, 0.999, 0, 0).theta[1] - c.theta[1])).toBeGreaterThan(1e-3);
    // β₁、β₂、ε 和学习率各换一个值
    const d = opAdamStep([1], [4], [0], [0], 1, 0.5, 0.5, 0.75, 1, 0);
    expect(d.theta[0]).toBeCloseTo(1 - 0.5 * (4 / 5), 14);
    expect(d.m).toEqual([2]);
    expect(d.v).toEqual([4]);
    const e = opAdamStep([1], [4], [0], [0], 1, 0.5, 0.5, 0.75, 1, 1);
    expect(e.theta[0]).toBeCloseTo(1 - 0.5 * (2 / (2 + 1)), 14);
  });

  it('Adam’s guards on both sides', () => {
    const ok = (t: number, b1: number, b2: number, eps: number, bc: number, lr = 0.1) => opAdamStep([0], [1], [0], [0], t, lr, b1, b2, eps, bc);
    expect(ok(1, 0, 0, 0, 0).theta[0]).toBe(-0.1);
    expect(ok(3, 0.999, 0.999, 0, 1).theta.length).toBe(1);
    for (const bad of [0, 1.5, -1, NaN, Infinity]) expect(() => ok(bad, 0.9, 0.999, 1e-8, 0)).toThrow(`the step t must be a positive integer, got ${bad}`);
    // 空的参数也能走一步（和 adam.py 一样）
    expect(opAdamStep([], [], [], [], 1, 0.1, 0.9, 0.999, 1e-8, 0)).toEqual({ theta: [], m: [], v: [] });
    expect(() => ok(1, 1, 0.999, 1e-8, 0)).toThrow('beta1 and beta2 must be in [0, 1), got 1 and 0.999');
    expect(() => ok(1, -0.1, 0.999, 1e-8, 0)).toThrow('beta1 and beta2 must be in [0, 1), got -0.1 and 0.999');
    expect(() => ok(1, 0.9, 1, 1e-8, 0)).toThrow('beta1 and beta2 must be in [0, 1), got 0.9 and 1');
    expect(() => ok(1, 0.9, -0.5, 1e-8, 0)).toThrow('beta1 and beta2 must be in [0, 1), got 0.9 and -0.5');
    for (const bad of [-1e-8, Infinity, NaN]) expect(() => ok(1, 0.9, 0.999, bad, 0)).toThrow(`eps must be a non-negative finite number, got ${bad}`);
    for (const bad of [2, -1, 0.5]) expect(() => ok(1, 0.9, 0.999, 1e-8, bad)).toThrow(`the bias-correction switch is 0 or 1, got ${bad}`);
    for (const bad of [0, Infinity]) expect(() => ok(1, 0.9, 0.999, 1e-8, 0, bad)).toThrow(`the learning rate must be a positive finite number, got ${bad}`);
  });
});

describe('the paths', () => {
  it('51 points from (−1, 0.5); SGD is x_t = (1 − η h_x)^t x₀, y_t = (1 − η h_y)^t y₀', () => {
    for (const [k, e] of [[50, 0.19], [10, 0.05], [1, 0.15]]) {
      const p = opPath(0, k, e, 0);
      expect(p.length).toBe(51);
      expect(p[0]).toEqual([-1, 0.5]);
      // toBeCloseTo(…, 12)：连乘 50 次和一次乘方差在末几位
      for (const t of [1, 7, 50]) {
        expect(p[t][0]).toBeCloseTo((1 - (e * 10) / k) ** t * -1, 12);
        expect(p[t][1]).toBeCloseTo((1 - e * 10) ** t * 0.5, 12);
      }
    }
    // κ = 1、η = 0.1 = 1/h：一步到最低点，正好是 0（图注的「包括正好是 0」）
    expect(opPath(0, 1, 0.1, 0)[1]).toEqual([0, 0]);
    expect(opLossRatios(0, 1, 0.1, 0)[50]).toBe(0);
  });

  it('momentum runs the torch rule with β = 0.9; the bias-correction switch only changes Adam', () => {
    let th = [-1, 0.5];
    let buf: number[] | null = null;
    const want = [th];
    for (let t = 1; t <= 50; t++) {
      const g = [(10 / 50) * th[0], 10 * th[1]];
      buf = buf === null ? g : buf.map((b, i) => 0.9 * b + g[i]);
      th = th.map((x, i) => x - 0.1 * buf![i]);
      want.push(th);
    }
    expect(opPath(1, 50, 0.1, 0)).toEqual(want);
    for (const m of [0, 1]) expect(opPath(m, 20, 0.15, 1)).toEqual(opPath(m, 20, 0.15, 0));
    expect(opPath(2, 20, 0.15, 1)).not.toEqual(opPath(2, 20, 0.15, 0));
    // SGD 和动量在这里分得开（换掉 method 的映射会被抓到）
    expect(opPath(1, 50, 0.1, 0)[5]).not.toEqual(opPath(0, 50, 0.1, 0)[5]);
  });

  it('Adam’s path hardly depends on κ (each coordinate’s scale cancels in m/√v); SGD’s does', () => {
    for (const bc of [0, 1])
      for (const e of OP_ETAS) {
        const a = opPath(2, 1, e, bc);
        const b = opPath(2, 100, e, bc);
        const gap = Math.max(...a.map((p, t) => Math.max(Math.abs(p[0] - b[t][0]), Math.abs(p[1] - b[t][1]))));
        // 差来自 ε = 10⁻⁸：修正时最大 1.5 × 10⁻⁷，不修正时 √v 小 √(1 − β₂ᵗ) 倍、ε 显得大，最大 4.7 × 10⁻⁶，画出来不到 0.001 像素
        expect(gap).toBeLessThan(bc === 0 ? 5e-7 : 1e-5);
      }
    expect(Math.abs(opPath(0, 1, 0.05, 0)[10][0] - opPath(0, 100, 0.05, 0)[10][0])).toBeGreaterThan(0.3);
  });

  it('the guards of opPath on both sides', () => {
    expect(opPath(2, 1, 0.01, 1).length).toBe(51);
    for (const bad of [3, -1, 0.5]) expect(() => opPath(bad, 10, 0.1, 0)).toThrow(`the method is 0, 1 or 2, got ${bad}`);
    for (const bad of [0.9, Infinity]) expect(() => opPath(0, bad, 0.1, 0)).toThrow(`kappa must be a finite number of at least 1, got ${bad}`);
    for (const bad of [0, -0.1, Infinity]) expect(() => opPath(0, 10, bad, 0)).toThrow(`the learning rate must be a positive finite number, got ${bad}`);
    for (const bad of [2, 0.5]) expect(() => opPath(0, 10, 0.1, bad)).toThrow(`the bias-correction switch is 0 or 1, got ${bad}`);
  });

  it('every path at every setting stays inside x ∈ [−1.2, 1.2], y ∈ [−0.6, 0.6], and no loss ratio passes 10 (the note)', () => {
    let maxRatio = 0;
    for (const [m, bc] of VARIANTS)
      for (const [k, e] of SETTINGS) {
        for (const p of opPath(m, k, e, bc)) {
          expect(Math.abs(p[0])).toBeLessThanOrEqual(1.2);
          expect(Math.abs(p[1])).toBeLessThanOrEqual(0.6);
        }
        maxRatio = Math.max(maxRatio, ...opLossRatios(m, k, e, bc));
      }
    // 最大的是动量在 κ = 1、η = 0.15 时冲过头的 1.21
    expect(maxRatio).toBeCloseTo(1.21, 12);
  });
});

describe('the readouts', () => {
  it('the loss ratio after 50 steps and the first step below 1%, at every setting of all four', () => {
    const tables = [
      [SGD_R, SGD_F],
      [MOM_R, MOM_F],
      [ADAM_R, ADAM_F],
      [ADAM_NOBC_R, ADAM_NOBC_F],
    ] as const;
    VARIANTS.forEach(([m, bc], i) => {
      const rd = SETTINGS.map(([k, e]) => opReadouts(m, k, e, bc));
      expect(rd.map((r) => short(r.ratio))).toEqual(tables[i][0]);
      expect(rd.map((r) => r.first)).toEqual(tables[i][1]);
      expect(rd.map((r) => short(r.sgd))).toEqual(SGD_R);
      expect(new Set(rd.map((r) => `${r.name}/${r.key}`))).toEqual(new Set([`${OP_METHODS[m]}/${OP_KEYS[m]}`]));
    });
  });

  it('the first step: η times the starting gradient for SGD and momentum; η (corrected) or 3.16η (not) for Adam', () => {
    for (const [k, e] of SETTINGS) {
      for (const m of [0, 1]) {
        const r = opReadouts(m, k, e, 0);
        expect([r.dx, r.dy, r.times]).toEqual([((e * 10) / k).toFixed(3), (e * 5).toFixed(3), null]);
      }
      const on = opReadouts(2, k, e, 0);
      const off = opReadouts(2, k, e, 1);
      expect([on.dx, on.dy, on.times]).toEqual([e.toFixed(3), e.toFixed(3), '1.00']);
      expect([off.dx, off.dy, off.times]).toEqual([((e * 0.1) / Math.sqrt(0.001)).toFixed(3), ((e * 0.1) / Math.sqrt(0.001)).toFixed(3), '3.16']);
    }
  });

  it('no readout sits near a rounding midpoint, and no loss ratio near the 1% line', () => {
    let worst = 1;
    let near = Infinity;
    let step = 1;
    for (const [m, bc] of VARIANTS)
      for (const [k, e] of SETTINGS) {
        const r = opLossRatios(m, k, e, bc);
        const x = r[50];
        if (x > 0) worst = Math.min(worst, Math.abs((((x / 10 ** Math.floor(Math.log10(x))) * 10) % 1) - 0.5));
        for (const y of r) if (y > 0) near = Math.min(near, Math.abs(Math.log10(y / 0.01)));
        const p = opPath(m, k, e, bc);
        for (const d of [Math.abs(p[1][0] - p[0][0]), Math.abs(p[1][1] - p[0][1])]) step = Math.min(step, Math.abs(((d * 1000) % 1) - 0.5));
      }
    // 最近的一个离中点 3 × 10⁻⁴ 个末位，离 1% 那条线 log₁₀ 差 1.8 × 10⁻⁴（相对 4 × 10⁻⁴）：都比 libm 末位的差别大得多
    expect(worst).toBeGreaterThan(2e-4);
    expect(near).toBeGreaterThan(1e-4);
    expect(step).toBeGreaterThan(0.1);
  });

  it('opSci: two significant digits, superscript exponents, no power between 1 and 10, 0 as 0', () => {
    expect(opSci(0.0143)).toBe(`1.4${NB}×${NB}10⁻²`);
    expect(opSci(2.629536350736706e-31)).toBe(`2.6${NB}×${NB}10⁻³¹`);
    expect(opSci(0.1)).toBe(`1.0${NB}×${NB}10⁻¹`);
    expect(opSci(1.21)).toBe('1.2');
    expect(opSci(0)).toBe('0');
    expect(opSci(123)).toBe(`1.2${NB}×${NB}10²`);
    for (const bad of [-0.1, NaN, Infinity]) expect(() => opSci(bad)).toThrow(`a non-negative finite number, got ${bad}`);
  });
});

describe('PathPlot', () => {
  it('three contour ellipses round the minimum, x half-axes 0.2, 0.4, 0.6 and y half-axes those over √κ', () => {
    for (const [ki, k] of [[0, 1], [5, 50], [6, 100]]) {
      const html = render(0, ki, 5, 0);
      const es = [...html.matchAll(/<ellipse class="opx__contour" cx="([\d.]+)" cy="([\d.]+)" rx="([\d.]+)" ry="([\d.]+)"/g)].map((m) => m.slice(1).map(Number));
      expect(es).toEqual([0.2, 0.4, 0.6].map((a) => [138, 76, Number((a * 90).toFixed(2)), Number(((a / Math.sqrt(k)) * 90).toFixed(2))]));
    }
    const html = render(0, 5, 5, 0);
    expect(html).toContain('<line class="opx__min" x1="134" y1="76" x2="142" y2="76"></line><line class="opx__min" x1="138" y1="72" x2="138" y2="80"></line>');
    expect(html).toContain('<circle class="opx__start" cx="48" cy="31" r="2.5"></circle>');
    expect(html).toContain('<rect class="opx__frame" x="30" y="22" width="216" height="108"></rect>');
    expect(html).toContain('<rect class="opx__frame" x="278" y="22" width="108" height="108"></rect>');
  });

  it('the titles, ticks and grid lines', () => {
    const html = render(0, 5, 5, 0);
    expect([...html.matchAll(/class="opx__title" x="(\d+)" y="(\d+)">([^<]*)</g)].map((m) => [m[3], Number(m[1]), Number(m[2])])).toEqual([
      ['轨迹（x 平、y 陡）', 30, 16],
      ['loss ÷ 起点的 loss', 278, 16],
    ]);
    expect([...html.matchAll(/class="opx__tick" x="([\d.]+)" y="(\d+)" text-anchor="middle">([^<]*)</g)].map((m) => [m[3], Number(m[1]), Number(m[2])])).toEqual([
      ['−1', opxX(-1), 145],
      ['0', opxX(0), 145],
      ['1', opxX(1), 145],
      ['0', opxStep(0), 145],
      ['25', opxStep(25), 145],
      ['50', opxStep(50), 145],
      ['步数', 332, 156],
    ]);
    expect([...html.matchAll(/class="opx__ytick" x="(\d+)" y="([\d.]+)" text-anchor="end">([^<]*)</g)].map((m) => [m[3], Number(m[1]), Number(m[2])])).toEqual([
      ['0.5', 27, opxY(0.5) + 3],
      ['0', 27, opxY(0) + 3],
      ['−0.5', 27, opxY(-0.5) + 3],
      ['1', 275, opxLoss(1) + 3],
      ['1%', 275, opxLoss(0.01) + 3],
      ['10⁻⁴', 275, opxLoss(1e-4) + 3],
      ['10⁻⁸', 275, opxLoss(1e-8) + 3],
    ]);
    expect([...html.matchAll(/<line class="(opx__grid[^"]*)" x1="278" y1="([\d.]+)" x2="386" y2="([\d.]+)"/g)].map((m) => [m[1], Number(m[2]), Number(m[3])])).toEqual([
      ['opx__grid', 34, 34],
      ['opx__grid opx__grid--1pc', 58, 58],
      ['opx__grid', 82, 82],
      ['opx__grid', 130, 130],
    ]);
  });

  it('the path: a hit line, the visible line and the end dot, keyed by the method; Adam alone has the first-step segment keyed bias', () => {
    for (const [m, ki, ei, bc] of [[0, 5, 5, 0], [1, 6, 2, 0], [2, 6, 2, 0], [2, 0, 5, 1], [1, 0, 4, 1]]) {
      const html = render(m, ki, ei, bc);
      const p = opPath(m, OP_KAPPAS[ki], OP_ETAS[ei], bc);
      expect(html).toContain(
        `<g class="opx__walk" data-hl="${OP_KEYS[m]}"><polyline class="opx__hitline" points="${pathPoints(p)}"></polyline><polyline class="opx__path" points="${pathPoints(p)}"></polyline><circle class="opx__end" cx="${opxX(p[50][0])}" cy="${opxY(p[50][1])}" r="2.5"></circle></g>`,
      );
      const seg = `x1="${opxX(p[0][0])}" y1="${opxY(p[0][1])}" x2="${opxX(p[1][0])}" y2="${opxY(p[1][1])}"`;
      if (m === 2) expect(html).toContain(`<g class="opx__first" data-hl="bias"><line class="opx__hitline" ${seg}></line><line class="opx__step1" ${seg}></line></g>`);
      else expect(count(html, /opx__first|data-hl="bias"/g)).toBe(0);
      expect(html).toContain(`data-method="${m}" data-kappa="${OP_KAPPAS[ki]}" data-eta="${OP_ETAS[ei]}" data-bc="${bc}"`);
    }
    // 不修正时第 1 步落在 (−1 + 3.16 × 0.19, 0.5 − 3.16 × 0.19)
    expect(render(2, 5, 5, 1)).toContain('<line class="opx__step1" x1="48" y1="31" x2="102.07" y2="85.07"></line>');
    expect(render(2, 5, 5, 0)).toContain('<line class="opx__step1" x1="48" y1="31" x2="65.1" y2="48.1"></line>');
  });

  it('the loss panel: the dashed SGD reference without a key, then the current method’s curve with its hit line and key', () => {
    for (const [m, ki, ei, bc] of [[0, 5, 5, 0], [1, 6, 5, 0], [2, 6, 2, 0], [2, 3, 1, 1]]) {
      const html = render(m, ki, ei, bc);
      const ref = opLossRatios(0, OP_KAPPAS[ki], OP_ETAS[ei], bc);
      const cur = opLossRatios(m, OP_KAPPAS[ki], OP_ETAS[ei], bc);
      expect(html).toContain(
        `<polyline class="opx__loss opx__loss--ref" points="${lossPoints(ref)}"></polyline><g class="opx__curve" data-hl="${OP_KEYS[m]}"><polyline class="opx__hitline" points="${lossPoints(cur)}"></polyline><polyline class="opx__loss" points="${lossPoints(cur)}"></polyline></g>`,
      );
    }
    // 动量和 SGD 的两条在 κ = 100、η = 0.19 时分得开；SGD 时两条重合
    expect(lossPoints(opLossRatios(1, 100, 0.19, 0))).not.toBe(lossPoints(opLossRatios(0, 100, 0.19, 0)));
    expect(render(0, 5, 5, 0)).toContain(`<polyline class="opx__loss opx__loss--ref" points="${lossPoints(opLossRatios(0, 50, 0.19, 0))}"`);
  });

  it('the legend pairs, and the keys: one method key on the path, the curve and the first readout; bias only for Adam', () => {
    const html = render(1, 5, 5, 0);
    expect(html).toContain('<line class="opx__swatch opx__path" x1="4" y1="165" x2="16" y2="165"></line><text class="opx__name" x="20" y="168">当前方法</text>');
    expect(html).toContain('<line class="opx__swatch opx__loss opx__loss--ref" x1="74" y1="165" x2="86" y2="165"></line><text class="opx__name" x="90" y="168">SGD（同样的 κ、η）</text>');
    expect(html).toContain('<circle class="opx__swatch opx__start" cx="198" cy="165" r="2.5"></circle><text class="opx__name" x="204" y="168">起点</text>');
    expect(html).toContain('<line class="opx__swatch opx__min" x1="236" y1="165" x2="244" y2="165"></line><line class="opx__swatch opx__min" x1="240" y1="161" x2="240" y2="169"></line><text class="opx__name" x="248" y="168">最低点</text>');
    for (const [m, n, b] of [[0, 3, 0], [1, 3, 0], [2, 3, 2]]) {
      const h = render(m, 5, 5, 0);
      expect(count(h, new RegExp(`data-hl="${OP_KEYS[m]}"`, 'g'))).toBe(n);
      expect(count(h, /data-hl="bias"/g)).toBe(b);
      expect(count(h, /data-hl=/g)).toBe(n + b);
    }
  });

  it('the readout rows carry their keys and the numbers, and the aria-label says the same', () => {
    const sgd = render(0, 5, 5, 0);
    expect(['ratio', 'first', 'sgd', 'dx', 'dy'].map((k) => v(sgd, k))).toEqual([`1.6${NB}×${NB}10⁻³`, `第${NB}29${NB}步`, `1.6${NB}×${NB}10⁻³`, '0.038', '0.950']);
    expect(sgd).toContain(`<p class="opx__row-read" data-hl="momentum">SGD：50 步后 loss 是起点的 <b data-v="ratio">1.6${NB}×${NB}10⁻³</b>，第一次低于 1% 在 <b data-v="first">第${NB}29${NB}步</b></p>`);
    expect(sgd).toContain(`<p class="opx__row-read">SGD（同样的 κ、η，虚线）：50 步后是起点的 <b data-v="sgd">1.6${NB}×${NB}10⁻³</b></p>`);
    expect(sgd).toContain('<p class="opx__row-read">第 1 步：x 走了 <b data-v="dx">0.038</b>，y 走了 <b data-v="dy">0.950</b>（η 乘上起点的梯度）</p>');
    expect(sgd).toContain(`aria-label="SGD、κ = 50、η = 0.19：50 步后 loss 是起点的 1.6${NB}×${NB}10⁻³，第一次低于 1% 在第 29 步"`);
    const none = render(0, 6, 0, 0);
    expect(none).toContain(`<p class="opx__row-read" data-hl="momentum">SGD：50 步后 loss 是起点的 <b data-v="ratio">3.5${NB}×${NB}10⁻²</b>，<b data-v="first">50 步内都没有</b>低于 1%</p>`);
    expect(none).toContain('aria-label="SGD、κ = 100、η = 0.01：50 步后 loss 是起点的 3.5\u00a0×\u00a010⁻²，50 步内都没有低于 1%"');
    const adam = render(2, 6, 2, 1);
    expect(adam).toContain(`<p class="opx__row-read" data-hl="adam">Adam：50 步后 loss 是起点的 <b data-v="ratio">1.9${NB}×${NB}10⁻³</b>，第一次低于 1% 在 <b data-v="first">第${NB}17${NB}步</b></p>`);
    expect(adam).toContain('<p class="opx__row-read" data-hl="bias">第 1 步：x 走了 <b data-v="dx">0.158</b>，y 走了 <b data-v="dy">0.158</b>（都是 η 的 3.16 倍）</p>');
    expect(adam).toContain(`aria-label="Adam、κ = 100、η = 0.05、偏差修正关：50 步后 loss 是起点的 1.9${NB}×${NB}10⁻³，第一次低于 1% 在第 17 步"`);
    expect(render(2, 6, 2, 0)).toContain('（都是 η 的 1.00 倍）');
    expect(render(1, 0, 3, 0)).toContain(`<b data-v="ratio">2.5${NB}×${NB}10⁻³</b>`);
    expect(render(0, 0, 3, 0)).toContain('<b data-v="ratio">0</b>');
  });

  it('the geometry helpers, with their guards', () => {
    expect([opxX(-1.2), opxX(0), opxX(1.2), opxY(0.6), opxY(0), opxY(-0.6)]).toEqual([30, 138, 246, 22, 76, 130]);
    expect([opxStep(0), opxStep(25), opxStep(50)]).toEqual([278, 332, 386]);
    expect([opxLoss(10), opxLoss(1), opxLoss(0.01), opxLoss(1e-8), opxLoss(1e-12), opxLoss(0)]).toEqual([22, 34, 58, 130, 130, 130]);
    expect(opxLoss(1.21)).toBe(Number((22 + (1 - Math.log10(1.21)) * 12).toFixed(2)));
    // 两块面板之间留出刻度的位置，刻度和图例都在画板里
    expect(OPX.PX + 2 * OPX.XR * OPX.S + 30).toBeLessThanOrEqual(OPX.LX);
    expect(OPX.LX + OPX.LW).toBeLessThan(OPX.W);
    expect(OPX.TICK_Y - 9).toBeGreaterThan(OPX.PY + 2 * OPX.YR * OPX.S);
    // 9px 的字框高约 10.8：「步数」的基线比刻度低 11 才不压住「25」，图例在它下面 12（横向错开）
    expect(OPX.LEGEND_Y - (OPX.TICK_Y + 11)).toBeGreaterThanOrEqual(12);
    expect(OPX.LEGEND_Y + 3).toBeLessThan(OPX.H);
    for (const bad of [1.21, -1.3, NaN]) expect(() => opxX(bad)).toThrow(`x ${bad} outside [-1.2, 1.2]`);
    for (const bad of [0.61, -0.7]) expect(() => opxY(bad)).toThrow(`y ${bad} outside [-0.6, 0.6]`);
    for (const bad of [-1, 51, 2.5]) expect(() => opxStep(bad)).toThrow(`step ${bad} out of range`);
    for (const bad of [10.5, -1e-9, NaN]) expect(() => opxLoss(bad)).toThrow(`a loss ratio in [0, 10], got ${bad}`);
  });

  it('the explorer starts with SGD at κ = 100 and η = 0.19, bias correction on, with the four slider labels and the note', () => {
    const html = renderToStaticMarkup(<OptPathExplorer />);
    expect(html).toContain('<figure class="viz-explorable" aria-label="病态二次上的 SGD、动量和 Adam：换方法、拖动 κ 和学习率 η、开关 Adam 的偏差修正，看轨迹、loss 曲线和读数">');
    expect(html).toContain(
      '<p class="opx__note">设定：f(x, y) = ½(h_x x² + h_y y²)，陡的 y 方向曲率 h_y = 10，平的 x 方向 h_x = 10/κ，条件数就是 κ；从 (−1, 0.5) 出发，用精确的梯度（不加噪声）走 50 步。SGD 是 θ ← θ − η g，要 η &lt; 2/h_y = 0.2 才不发散；动量照 torch 2.15.0 里 SGD 的写法 b ← 0.9 b + g、θ ← θ − η b，梯度不变时一步走 η/(1 − 0.9) = 10η；Adam 用 torch 2.15.0 的默认 β₁ = 0.9、β₂ = 0.999、ε = 10⁻⁸，「偏差修正」只对 Adam 起作用。左边的三个椭圆是等高线，x 方向的半轴是 y 方向的 √κ 倍。右边的纵轴是对数的，低于 10⁻⁸（包括正好是 0）的画在底边；这些设定下 loss 比没有超过 10 的。这是一个玩具二次，图里的数都由这个设定精确算出，不是在真实模型上测的。</p>',
    );
    expect([...html.matchAll(/<span>([^<]*)<\/span>/g)].map((m) => m[1])).toEqual(['方法', 'κ', '学习率 η', '偏差修正']);
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((m) => m[1])).toEqual(['SGD', '100', '0.19', '开']);
    expect(html).toContain('data-method="0" data-kappa="100" data-eta="0.19" data-bc="0"');
    expect(v(html, 'first')).toBe(`第${NB}37${NB}步`);
    expect(v(html, 'ratio')).toBe(`5.7${NB}×${NB}10⁻³`);
    expect(html).not.toContain('<!--');
    for (const [m, ki, ei, bc] of [[2, 6, 0, 1], [0, 6, 0, 0], [1, 0, 3, 0]]) expect(render(m, ki, ei, bc)).not.toContain('<!--');
  });

  it('OP_PARAMS: the method, κ, η and bias-correction sliders, with every step’s format', () => {
    expect(OP_PARAMS.some((q) => 'step' in q)).toBe(false);
    expect(OP_PARAMS.map((q) => [q.key, q.label, q.min, q.max, q.initial])).toEqual([
      ['method', '方法', 0, 2, 0],
      ['k', 'κ', 0, 6, 6],
      ['e', '学习率 η', 0, 5, 5],
      ['bc', '偏差修正', 0, 1, 0],
    ]);
    expect(range(0, 2).map((i) => OP_PARAMS[0].format(i))).toEqual(['SGD', '动量', 'Adam']);
    expect(range(0, 6).map((i) => OP_PARAMS[1].format(i))).toEqual(['1', '2', '5', '10', '20', '50', '100']);
    expect(range(0, 5).map((i) => OP_PARAMS[2].format(i))).toEqual(['0.01', '0.02', '0.05', '0.1', '0.15', '0.19']);
    expect([0, 1].map((i) => OP_PARAMS[3].format(i))).toEqual(['开', '关']);
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/opt-path.test.tsx`
Expected：失败，报找不到 `../../src/components/viz/OptPathExplorer`（文件还不存在）。

- [ ] **Step 3: 二次函数、三种方法的一步、轨迹和几何**

新建 `src/lib/opt-path.ts`：

```ts
/** sgd-momentum-adam 的图的设定：f(x, y) = ½(h_x x² + h_y y²)，陡的 y 方向曲率 h_y = 10，平的 x 方向 h_x = 10/κ；从 (−1, 0.5) 出发走 50 步，不加噪声 */
export const OP_H = 10;
export const OP_X0 = -1;
export const OP_Y0 = 0.5;
export const OP_STEPS = 50;
/** 动量的系数（torch 的写法 b = βb + g）和 Adam 的 β₁、β₂、ε（torch 的默认） */
export const OP_BETA = 0.9;
export const OP_BETA1 = 0.9;
export const OP_BETA2 = 0.999;
export const OP_EPS = 1e-8;
/** 三个滑块的取值：κ、学习率 η，以及方法和偏差修正两个开关的档 */
export const OP_KAPPAS: readonly number[] = [1, 2, 5, 10, 20, 50, 100];
export const OP_ETAS: readonly number[] = [0.01, 0.02, 0.05, 0.1, 0.15, 0.19];
export const OP_METHODS: readonly string[] = ['SGD', '动量', 'Adam'];
/** 每种方法的联动 key：SGD 是 β = 0 的动量，和动量共用一个 key */
export const OP_KEYS: readonly string[] = ['momentum', 'momentum', 'adam'];
export const OP_BC_NAMES: readonly string[] = ['开', '关'];
export const OP_INIT = { method: 0, kappa: 6, eta: 5, bc: 0 } as const;

function checkMethod(method: number) {
  if (!(method === 0 || method === 1 || method === 2)) throw new Error(`the method is 0, 1 or 2, got ${method}`);
}
function checkSwitch(bc: number) {
  if (!(bc === 0 || bc === 1)) throw new Error(`the bias-correction switch is 0 or 1, got ${bc}`);
}
function checkKappa(kappa: number) {
  if (!(kappa >= 1 && Number.isFinite(kappa))) throw new Error(`kappa must be a finite number of at least 1, got ${kappa}`);
}
function checkLr(lr: number) {
  if (!(lr > 0 && Number.isFinite(lr))) throw new Error(`the learning rate must be a positive finite number, got ${lr}`);
}

/** loss f(x, y) = ½(h_x x² + h_y y²)，h_x = OP_H/κ，h_y = OP_H */
export function opLoss(p: readonly number[], kappa: number): number {
  checkKappa(kappa);
  return 0.5 * ((OP_H / kappa) * p[0] * p[0] + OP_H * p[1] * p[1]);
}

/** 梯度 (h_x x, h_y y) */
export function opGrad(p: readonly number[], kappa: number): number[] {
  checkKappa(kappa);
  return [(OP_H / kappa) * p[0], OP_H * p[1]];
}

/** 动量一步（torch 的写法）：第一步 b = g，以后 b = βb + g，θ ← θ − η b；β = 0 就是 SGD */
export function opMomentumStep(theta: readonly number[], g: readonly number[], buf: readonly number[] | null, lr: number, beta: number) {
  checkLr(lr);
  if (!(beta >= 0 && beta < 1)) throw new Error(`beta must be in [0, 1), got ${beta}`);
  const b = buf === null ? [...g] : buf.map((x, i) => beta * x + g[i]);
  return { theta: theta.map((x, i) => x - lr * b[i]), buf: b };
}

/** Adam 一步（第 t 步，t 从 1 数）：m、v 是指数移动平均，偏差修正除以 1 − β^t（bc = 0 时修正，1 时不修正），ε 加在开方之后 */
export function opAdamStep(
  theta: readonly number[],
  g: readonly number[],
  m: readonly number[],
  v: readonly number[],
  t: number,
  lr: number,
  beta1: number,
  beta2: number,
  eps: number,
  bc: number,
) {
  checkLr(lr);
  checkSwitch(bc);
  if (!(Number.isInteger(t) && t >= 1)) throw new Error(`the step t must be a positive integer, got ${t}`);
  if (!(beta1 >= 0 && beta1 < 1 && beta2 >= 0 && beta2 < 1)) throw new Error(`beta1 and beta2 must be in [0, 1), got ${beta1} and ${beta2}`);
  if (!(eps >= 0 && Number.isFinite(eps))) throw new Error(`eps must be a non-negative finite number, got ${eps}`);
  const m2 = m.map((x, i) => beta1 * x + (1 - beta1) * g[i]);
  const v2 = v.map((x, i) => beta2 * x + (1 - beta2) * g[i] * g[i]);
  const c1 = bc === 0 ? 1 - beta1 ** t : 1;
  const c2 = bc === 0 ? 1 - beta2 ** t : 1;
  const th = theta.map((x, i) => x - (lr * (m2[i] / c1)) / (Math.sqrt(v2[i] / c2) + eps));
  return { theta: th, m: m2, v: v2 };
}

/** 从起点走 OP_STEPS 步的轨迹（含起点，共 51 个点）；method 0 是 SGD、1 是动量（β = OP_BETA）、2 是 Adam */
export function opPath(method: number, kappa: number, lr: number, bc: number): number[][] {
  checkMethod(method);
  checkKappa(kappa);
  checkLr(lr);
  checkSwitch(bc);
  let theta = [OP_X0, OP_Y0];
  let buf: number[] | null = null;
  let m = [0, 0];
  let v = [0, 0];
  const out = [theta];
  for (let t = 1; t <= OP_STEPS; t++) {
    const g = opGrad(theta, kappa);
    if (method === 2) {
      const r = opAdamStep(theta, g, m, v, t, lr, OP_BETA1, OP_BETA2, OP_EPS, bc);
      [theta, m, v] = [r.theta, r.m, r.v];
    } else {
      const r = opMomentumStep(theta, g, buf, lr, method === 1 ? OP_BETA : 0);
      [theta, buf] = [r.theta, r.buf];
    }
    out.push(theta);
  }
  return out;
}

/** 每一步的 loss 除以起点的 loss（51 个数，第一个是 1） */
export function opLossRatios(method: number, kappa: number, lr: number, bc: number): number[] {
  const path = opPath(method, kappa, lr, bc);
  const f0 = opLoss(path[0], kappa);
  return path.map((p) => opLoss(p, kappa) / f0);
}

const SUP: Record<string, string> = { '-': '⁻', '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹' };
/** 两位有效数字的科学记数法：0.0143 写成「1.4 × 10⁻²」，0 写成「0」，1 到 10 之间不写 10 的幂 */
export function opSci(x: number): string {
  if (!(x >= 0 && Number.isFinite(x))) throw new Error(`a non-negative finite number, got ${x}`);
  if (x === 0) return '0';
  const [mant, exp] = x.toExponential(1).split('e');
  const e = Number(exp);
  return e === 0 ? mant : `${mant}\u00a0×\u00a010${String(e).split('').map((c) => SUP[c]).join('')}`;
}

/** 图下面的读数：50 步后的 loss 比、第一次低于 1% 的步数（没有时是 null）、同样 κ、η 下 SGD 的 loss 比，第 1 步在 x、y 上的长度（三位小数）和 Adam 时它是 η 的几倍（两位小数） */
export function opReadouts(method: number, kappa: number, lr: number, bc: number) {
  const r = opLossRatios(method, kappa, lr, bc);
  const sgd = opLossRatios(0, kappa, lr, bc);
  const k = r.findIndex((x) => x < 0.01);
  const p = opPath(method, kappa, lr, bc);
  const dx = Math.abs(p[1][0] - p[0][0]);
  return {
    name: OP_METHODS[method],
    key: OP_KEYS[method],
    ratio: opSci(r[OP_STEPS]),
    first: k < 0 ? null : k,
    sgd: opSci(sgd[OP_STEPS]),
    dx: dx.toFixed(3),
    dy: Math.abs(p[1][1] - p[0][1]).toFixed(3),
    times: method === 2 ? (dx / lr).toFixed(2) : null,
  };
}

/** 图的几何：左边是轨迹（x 从 −1.2 到 1.2、y 从 −0.6 到 0.6，一个单位 90 个画板单位），右边是 loss 比的对数（10¹ 到 10⁻⁸，每个数量级 12）随步数（每步 2.16） */
export const OPX = {
  W: 400,
  H: 176,
  PX: 30,
  PY: 22,
  S: 90,
  XR: 1.2,
  YR: 0.6,
  LX: 278,
  LW: 108,
  DEC: 12,
  TOP: 1,
  BOT: -8,
  TICK_Y: 145,
  LEGEND_Y: 168,
} as const;

/** 轨迹上 x 的画板横坐标（超出 ±1.2 报错） */
export function opxX(x: number): number {
  if (!(Math.abs(x) <= OPX.XR)) throw new Error(`x ${x} outside [-1.2, 1.2]`);
  return Number((OPX.PX + (x + OPX.XR) * OPX.S).toFixed(2));
}
/** 轨迹上 y 的画板纵坐标（超出 ±0.6 报错） */
export function opxY(y: number): number {
  if (!(Math.abs(y) <= OPX.YR)) throw new Error(`y ${y} outside [-0.6, 0.6]`);
  return Number((OPX.PY + (OPX.YR - y) * OPX.S).toFixed(2));
}
/** 第 t 步在 loss 图上的横坐标 */
export function opxStep(t: number): number {
  if (!(Number.isInteger(t) && t >= 0 && t <= OP_STEPS)) throw new Error(`step ${t} out of range`);
  return Number((OPX.LX + (t * OPX.LW) / OP_STEPS).toFixed(2));
}
/** loss 比 r 在 loss 图上的纵坐标：log₁₀ r 从 1 到 −8，低于 10⁻⁸（包括 0）画在底边；高于 10 报错 */
export function opxLoss(r: number): number {
  if (!(r >= 0 && r <= 10)) throw new Error(`a loss ratio in [0, 10], got ${r}`);
  const l = r > 0 ? Math.max(Math.log10(r), OPX.BOT) : OPX.BOT;
  return Number((OPX.PY + (OPX.TOP - l) * OPX.DEC).toFixed(2));
}
```

图里的数都是精确的：没有噪声的全批量梯度，在 $f = \tfrac12(h_x x^2 + h_y y^2)$ 上从 $(-1, 0.5)$ 按固定的式子迭代 50 步。动量和 Adam 的写法照 `torch` 2.12.0 和 2.15.0 的 `torch.optim.SGD`、`torch.optim.Adam`（两个版本一样；规划时读了两个版本的源码），Task 2 的 pytest 拿 `torch.optim` 逐步核对 Python 孪生，Python 孪生的读数又和本文件逐个对上。这是二维的玩具，Task 2 的页面在提示框里写明。

- [ ] **Step 4: 组件**

新建 `src/components/viz/OptPathExplorer.tsx`：

```tsx
import {
  OP_BC_NAMES,
  OP_BETA,
  OP_ETAS,
  OP_H,
  OP_INIT,
  OP_KAPPAS,
  OP_KEYS,
  OP_METHODS,
  OP_STEPS,
  OP_X0,
  OP_Y0,
  OPX,
  opLossRatios,
  opPath,
  opReadouts,
  opxLoss,
  opxStep,
  opxX,
  opxY,
} from '../../lib/opt-path';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

/** 等高线：x 方向半轴 0.2、0.4、0.6 的三个椭圆，y 方向半轴是它除以 √κ */
const RADII = [0.2, 0.4, 0.6];
const X_TICKS = [-1, 0, 1];
const Y_TICKS = [0.5, 0, -0.5];
const L_TICKS: readonly (readonly [number, string])[] = [
  [1, '1'],
  [0.01, '1%'],
  [1e-4, '10⁻⁴'],
  [1e-8, '10⁻⁸'],
];
const S_TICKS = [0, 25, 50];
const LH = (OPX.TOP - OPX.BOT) * OPX.DEC;
const PW = 2 * OPX.XR * OPX.S;
const PH = 2 * OPX.YR * OPX.S;
const pathPoints = (p: number[][]) => p.map((q) => `${opxX(q[0])},${opxY(q[1])}`).join(' ');
const lossPoints = (r: number[]) => r.map((x, t) => `${opxStep(t)},${opxLoss(x)}`).join(' ');

/**
 * 左边：病态二次 f = ½(h_x x² + h_y y²) 的等高线和当前方法从 (−1, 0.5) 走 50 步的轨迹；Adam 时第 1 步另画一段。
 * 右边：每一步的 loss 除以起点的 loss（对数轴），实线是当前方法，虚线是同样 κ、η 下的 SGD。
 * 联动 key：momentum / adam（按方法：轨迹、实线和第一行读数 ↔ adam.py 里 sgd_momentum_step / adam_step 的 return）、
 * bias（只在 Adam 时：第 1 步那一段和第三行读数 ↔ adam_step 里偏差修正的两行）；第二行读数没有 key。
 */
export function PathPlot({ method, ki, ei, bc }: { method: number; ki: number; ei: number; bc: number }) {
  const kappa = OP_KAPPAS[ki];
  const lr = OP_ETAS[ei];
  const rd = opReadouts(method, kappa, lr, bc);
  const path = opPath(method, kappa, lr, bc);
  const loss = opLossRatios(method, kappa, lr, bc);
  const ref = opLossRatios(0, kappa, lr, bc);
  const adam = method === 2;
  const cx = opxX(0);
  const cy = opxY(0);
  return (
    <div className="opx" data-method={method} data-kappa={kappa} data-eta={lr} data-bc={bc}>
      <Board
        width={OPX.W}
        height={OPX.H}
        label={`${rd.name}、κ = ${kappa}、η = ${lr}${adam ? `、偏差修正${OP_BC_NAMES[bc]}` : ''}：${OP_STEPS} 步后 loss 是起点的 ${rd.ratio}，${rd.first === null ? `${OP_STEPS} 步内都没有低于 1%` : `第一次低于 1% 在第 ${rd.first} 步`}`}
      >
        <text className="opx__title" x={OPX.PX} y={OPX.PY - 6}>
          轨迹（x 平、y 陡）
        </text>
        <text className="opx__title" x={OPX.LX} y={OPX.PY - 6}>
          loss ÷ 起点的 loss
        </text>
        <rect className="opx__frame" x={OPX.PX} y={OPX.PY} width={PW} height={PH} />
        {RADII.map((a) => (
          <ellipse key={a} className="opx__contour" cx={cx} cy={cy} rx={Number((a * OPX.S).toFixed(2))} ry={Number(((a / Math.sqrt(kappa)) * OPX.S).toFixed(2))} />
        ))}
        <line className="opx__min" x1={cx - 4} y1={cy} x2={cx + 4} y2={cy} />
        <line className="opx__min" x1={cx} y1={cy - 4} x2={cx} y2={cy + 4} />
        {X_TICKS.map((x) => (
          <text key={x} className="opx__tick" x={opxX(x)} y={OPX.TICK_Y} textAnchor="middle">
            {x < 0 ? `−${-x}` : String(x)}
          </text>
        ))}
        {Y_TICKS.map((y) => (
          <text key={y} className="opx__ytick" x={OPX.PX - 3} y={opxY(y) + 3} textAnchor="end">
            {y < 0 ? `−${-y}` : String(y)}
          </text>
        ))}
        <g className="opx__walk" data-hl={rd.key}>
          <polyline className="opx__hitline" points={pathPoints(path)} />
          <polyline className="opx__path" points={pathPoints(path)} />
          <circle className="opx__end" cx={opxX(path[OP_STEPS][0])} cy={opxY(path[OP_STEPS][1])} r={2.5} />
        </g>
        {adam && (
          <g className="opx__first" data-hl="bias">
            <line className="opx__hitline" x1={opxX(path[0][0])} y1={opxY(path[0][1])} x2={opxX(path[1][0])} y2={opxY(path[1][1])} />
            <line className="opx__step1" x1={opxX(path[0][0])} y1={opxY(path[0][1])} x2={opxX(path[1][0])} y2={opxY(path[1][1])} />
          </g>
        )}
        <circle className="opx__start" cx={opxX(OP_X0)} cy={opxY(OP_Y0)} r={2.5} />
        <rect className="opx__frame" x={OPX.LX} y={OPX.PY} width={OPX.LW} height={LH} />
        {L_TICKS.map(([r, s]) => (
          <g key={s}>
            <line className={r === 0.01 ? 'opx__grid opx__grid--1pc' : 'opx__grid'} x1={OPX.LX} y1={opxLoss(r)} x2={OPX.LX + OPX.LW} y2={opxLoss(r)} />
            <text className="opx__ytick" x={OPX.LX - 3} y={opxLoss(r) + 3} textAnchor="end">
              {s}
            </text>
          </g>
        ))}
        {S_TICKS.map((t) => (
          <text key={t} className="opx__tick" x={opxStep(t)} y={OPX.TICK_Y} textAnchor="middle">
            {String(t)}
          </text>
        ))}
        <text className="opx__tick" x={OPX.LX + OPX.LW / 2} y={OPX.TICK_Y + 11} textAnchor="middle">
          步数
        </text>
        <polyline className="opx__loss opx__loss--ref" points={lossPoints(ref)} />
        <g className="opx__curve" data-hl={rd.key}>
          <polyline className="opx__hitline" points={lossPoints(loss)} />
          <polyline className="opx__loss" points={lossPoints(loss)} />
        </g>
        <g className="opx__key">
          <line className="opx__swatch opx__path" x1={4} y1={OPX.LEGEND_Y - 3} x2={16} y2={OPX.LEGEND_Y - 3} />
          <text className="opx__name" x={20} y={OPX.LEGEND_Y}>
            当前方法
          </text>
          <line className="opx__swatch opx__loss opx__loss--ref" x1={74} y1={OPX.LEGEND_Y - 3} x2={86} y2={OPX.LEGEND_Y - 3} />
          <text className="opx__name" x={90} y={OPX.LEGEND_Y}>
            SGD（同样的 κ、η）
          </text>
          <circle className="opx__swatch opx__start" cx={198} cy={OPX.LEGEND_Y - 3} r={2.5} />
          <text className="opx__name" x={204} y={OPX.LEGEND_Y}>
            起点
          </text>
          <line className="opx__swatch opx__min" x1={236} y1={OPX.LEGEND_Y - 3} x2={244} y2={OPX.LEGEND_Y - 3} />
          <line className="opx__swatch opx__min" x1={240} y1={OPX.LEGEND_Y - 7} x2={240} y2={OPX.LEGEND_Y + 1} />
          <text className="opx__name" x={248} y={OPX.LEGEND_Y}>
            最低点
          </text>
        </g>
      </Board>
      <div className="opx__read">
        <p className="opx__row-read" data-hl={rd.key}>
          {`${rd.name}：${OP_STEPS} 步后 loss 是起点的 `}
          <b data-v="ratio">{rd.ratio}</b>
          {rd.first === null ? '，' : '，第一次低于 1% 在 '}
          <b data-v="first">{rd.first === null ? `${OP_STEPS} 步内都没有` : `第\u00a0${rd.first}\u00a0步`}</b>
          {rd.first === null ? '低于 1%' : ''}
        </p>
        <p className="opx__row-read">
          {'SGD（同样的 κ、η，虚线）：50 步后是起点的 '}
          <b data-v="sgd">{rd.sgd}</b>
        </p>
        <p className="opx__row-read" data-hl={adam ? 'bias' : undefined}>
          {'第 1 步：x 走了 '}
          <b data-v="dx">{rd.dx}</b>
          {'，y 走了 '}
          <b data-v="dy">{rd.dy}</b>
          {adam ? `（都是 η 的 ${rd.times} 倍）` : '（η 乘上起点的梯度）'}
        </p>
      </div>
    </div>
  );
}

/** 四个滑块：方法、κ、学习率 η、偏差修正（只对 Adam 起作用）；导出给单元测试核对 */
export const OP_PARAMS = [
  { key: 'method', label: '方法', min: 0, max: OP_METHODS.length - 1, initial: OP_INIT.method, format: (v: number) => OP_METHODS[v] },
  { key: 'k', label: 'κ', min: 0, max: OP_KAPPAS.length - 1, initial: OP_INIT.kappa, format: (v: number) => String(OP_KAPPAS[v]) },
  { key: 'e', label: '学习率 η', min: 0, max: OP_ETAS.length - 1, initial: OP_INIT.eta, format: (v: number) => String(OP_ETAS[v]) },
  { key: 'bc', label: '偏差修正', min: 0, max: 1, initial: OP_INIT.bc, format: (v: number) => OP_BC_NAMES[v] },
];

export default function OptPathExplorer() {
  return (
    <Explorable label="病态二次上的 SGD、动量和 Adam：换方法、拖动 κ 和学习率 η、开关 Adam 的偏差修正，看轨迹、loss 曲线和读数" params={OP_PARAMS}>
      {({ method, k, e, bc }) => (
        <>
          <PathPlot method={method} ki={k} ei={e} bc={bc} />
          <p className="opx__note">
            {`设定：f(x, y) = ½(h_x x² + h_y y²)，陡的 y 方向曲率 h_y = ${OP_H}，平的 x 方向 h_x = ${OP_H}/κ，条件数就是 κ；从 (${OP_X0 < 0 ? '−' : ''}${Math.abs(OP_X0)}, ${OP_Y0}) 出发，用精确的梯度（不加噪声）走 ${OP_STEPS} 步。SGD 是 θ ← θ − η g，要 η < 2/h_y = 0.2 才不发散；动量照 torch 2.15.0 里 SGD 的写法 b ← ${OP_BETA} b + g、θ ← θ − η b，梯度不变时一步走 η/(1 − ${OP_BETA}) = 10η；Adam 用 torch 2.15.0 的默认 β₁ = 0.9、β₂ = 0.999、ε = 10⁻⁸，「偏差修正」只对 Adam 起作用。左边的三个椭圆是等高线，x 方向的半轴是 y 方向的 √κ 倍。右边的纵轴是对数的，低于 10⁻⁸（包括正好是 0）的画在底边；这些设定下 loss 比没有超过 10 的。这是一个玩具二次，图里的数都由这个设定精确算出，不是在真实模型上测的。`}
          </p>
        </>
      )}
    </Explorable>
  );
}
```

轨迹、loss 曲线和第 1 步那一段都细，各垫一条 12px 的透明粗线接指针；第 1 步那一段（只在 Adam 时有）画在轨迹上面，它的粗线也在轨迹的粗线上面。看得见的线、圆点、等高线、刻度和图例自己不接指针。图例讲的是轨迹、两条 loss 曲线、起点和最低点：点亮轨迹或 loss 曲线时不变淡，点亮第 1 步那一段时才变淡。「步数」两个字的基线比刻度低 11：9px 的字框高约 10.8，低 10 时会压住「25」（Task 2 的 E2E 量到过）。

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/opt-path.test.tsx`
Expected：`Tests  23 passed (23)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- OptPathExplorer（sgd-momentum-adam 的 Explorable；数据和几何在 src/lib/opt-path.ts） ---------- */
/* 轨迹、loss 曲线和第 1 步那一段都细：各垫一条透明的粗线接指针，看得见的线、圆点、等高线、刻度自己不接 */
/* 第 1 步那一段（只在 Adam 时有）画在轨迹上面，它的粗线也在轨迹的粗线上面，指得到 */
/* 图例讲的是轨迹、两条 loss 曲线、起点和最低点：点亮轨迹或 loss 曲线时图例不变淡，点亮第 1 步那一段时才变淡 */
.viz-svg .opx__name, .viz-svg .opx__title { font-family: var(--font-sans); font-size: 10px; fill: var(--text); }
.viz-svg .opx__ytick, .viz-svg .opx__tick { font-size: 9px; fill: var(--text-2); }
.viz-svg .opx__name, .viz-svg .opx__title, .viz-svg .opx__ytick, .viz-svg .opx__tick { pointer-events: none; }
.opx__frame { fill: none; stroke: var(--border); stroke-width: 1; }
.opx__contour { fill: none; stroke: var(--viz-muted); stroke-width: 1; }
.opx__min { stroke: var(--text); stroke-width: 1.5; }
.opx__grid { stroke: var(--border); stroke-width: 1; }
.opx__grid--1pc { stroke: var(--viz-muted); stroke-dasharray: 2 2; }
.opx__path { fill: none; stroke: var(--accent); stroke-width: 1.5; }
.opx__end { fill: var(--accent); stroke: var(--surface); stroke-width: 1; }
.opx__start { fill: var(--text-2); stroke: var(--surface); stroke-width: 1; }
.opx__step1 { stroke: var(--text); stroke-width: 3; stroke-linecap: round; }
.opx__loss { fill: none; stroke: var(--accent); stroke-width: 1.5; }
.opx__loss--ref { stroke: var(--viz-muted); stroke-dasharray: 4 3; }
.viz-svg .opx__frame, .viz-svg .opx__contour, .viz-svg .opx__min, .viz-svg .opx__grid, .viz-svg .opx__path, .viz-svg .opx__end, .viz-svg .opx__start, .viz-svg .opx__step1, .viz-svg .opx__loss, .viz-svg .opx__swatch { pointer-events: none; }
.viz-svg .opx__hitline, .viz-svg [data-hl-on] .opx__hitline { fill: none; stroke: transparent; stroke-width: 12px; pointer-events: stroke; }
.viz-svg [data-hl-on] .opx__path, .viz-svg [data-hl-on] .opx__loss { stroke: var(--link-hl); stroke-width: 2.5px; }
.viz-svg [data-hl-on] .opx__end { fill: var(--link-hl); stroke: var(--text); stroke-width: 1px; }
.viz-svg [data-hl-on] .opx__step1 { stroke: var(--link-hl); stroke-width: 4px; }
html[data-hl-active]:not(:has(.opx__walk[data-hl-on])):not(:has(.opx__curve[data-hl-on])) .viz-svg .opx__key { opacity: 0.25; }
.opx__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.opx__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.opx__read b { color: var(--accent); white-space: nowrap; }
.opx__row-read[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
.opx__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/opt-path.test.tsx`，看到失败后恢复（先 `cp <文件> .superpowers/sdd/14a-logs/bak/<文件名>.bak`，看完 `cp` 回来，再 `cmp` 确认一样）。第 1 到 40 条改 `src/lib/opt-path.ts`，第 41 到 61 条改 `src/components/viz/OptPathExplorer.tsx`：

`src/lib/opt-path.ts`：

1. `const b = buf === null ? [...g] : buf.map((x, i) => beta * x + g[i]);` 改成 `const b = buf === null ? [...g] : buf.map((x, i) => beta * x + (1 - beta) * g[i]);`（缓冲写成 βb + (1 − β)g）：`9 failed`
2. `const b = buf === null ? [...g] : buf.map` 改成 `const b = buf === null ? (g as number[]) : buf.map`（第一步的缓冲不拷贝，和梯度是同一个数组）：`1 failed`
3. `const b = buf === null ? [...g] : buf.map((x, i) => beta * x + g[i]);\n  return { theta: theta.map((x, i) => x - lr * b[i]), buf: b };` 改成 `const b = buf === null ? g.map((x) => lr * x) : buf.map((x, i) => beta * x + lr * g[i]);\n  return { theta: theta.map((x, i) => x - b[i]), buf: b };`（学习率乘进缓冲里）：`2 failed`
4. `const m2 = m.map((x, i) => beta1 * x + (1 - beta1) * g[i]);` 改成 `const m2 = m.map((x, i) => beta1 * x + g[i]);`（m 不乘 1 − β₁）：`9 failed`
5. `(1 - beta2) * g[i] * g[i]` 改成 `(1 - beta2) * Math.abs(g[i])`（v 用 |g| 而不是 g²）：`8 failed`
6. `const c1 = bc === 0 ? 1 - beta1 ** t : 1;` 改成 `const c1 = 1;`（m 不做偏差修正）：`6 failed`
7. `const c2 = bc === 0 ? 1 - beta2 ** t : 1;` 改成 `const c2 = 1;`（v 不做偏差修正）：`10 failed`
8. `Math.sqrt(v2[i] / c2) + eps` 改成 `Math.sqrt(v2[i] / c2 + eps)`（ε 在开方里面）：`4 failed`
9. `(lr * (m2[i] / c1)) / (Math.sqrt(v2[i] / c2) + eps)` 改成 `(lr * (m2[i] / c1)) / ((Math.sqrt(v2[i]) + eps) / Math.sqrt(c2))`（ε 加在修正以前）：`2 failed`
10. `OP_BETA1, OP_BETA2, OP_EPS, bc` 改成 `OP_BETA2, OP_BETA1, OP_EPS, bc`（β₁、β₂ 对调）：`5 failed`
11. `const r = opAdamStep(theta, g, m, v, t, lr` 改成 `const r = opAdamStep(theta, g, m, v, t + 1, lr`（步数从 0 数，第一步就修正了两次）：`5 failed`
12. `return [(OP_H / kappa) * p[0], OP_H * p[1]];` 改成 `return [(OP_H / Math.sqrt(kappa)) * p[0], OP_H * p[1]];`（梯度的 x 方向曲率写成 h_y/√κ）：`8 failed`
13. `return 0.5 * ((OP_H / kappa)` 改成 `return ((OP_H / kappa)`（loss 不乘 ½（比不变，loss 本身变））：`1 failed`
14. `method === 1 ? OP_BETA : 0` 改成 `method === 0 ? OP_BETA : 0`（SGD 和动量对调）：`5 failed`
15. `if (!(kappa >= 1 && Number.isFinite(kappa)))` 改成 `if (!(kappa > 1 && Number.isFinite(kappa)))`：`12 failed`
16. `if (!(lr > 0 && Number.isFinite(lr)))` 改成 `if (!(lr >= 0 && Number.isFinite(lr)))`：`3 failed`
17. `if (!(beta >= 0 && beta < 1))` 改成 `if (!(beta >= 0 && beta <= 1))`：`1 failed`
18. `if (!(Number.isInteger(t) && t >= 1))` 改成 `if (!(Number.isInteger(t) && t >= 0))`：`1 failed`
19. `beta2 >= 0 && beta2 < 1))` 改成 `beta2 >= 0 && beta2 <= 1))`：`1 failed`
20. `if (!(eps >= 0 && Number.isFinite(eps)))` 改成 `if (!(eps > 0 && Number.isFinite(eps)))`：`2 failed`
21. `if (!(bc === 0 || bc === 1))` 改成 `if (!(bc >= 0 && bc <= 1))`：`2 failed`
22. `if (!(method === 0 || method === 1 || method === 2))` 改成 `if (!(method >= 0 && method <= 2))`：`1 failed`
23. `x.toExponential(1)` 改成 `x.toExponential(2)`（三位有效数字）：`4 failed`
24. `return e === 0 ? mant :` 改成 `return e === 99 ? mant :`（1 到 10 之间也写 × 10⁰）：`1 failed`
25. `  if (x === 0) return '0';\n` 改成 ``（0 不单独处理）：`3 failed`
26. `const k = r.findIndex((x) => x < 0.01);` 改成 `const k = r.findIndex((x) => x < 0.001);`（阈值写成 0.1%）：`3 failed`
27. `ratio: opSci(r[OP_STEPS]),` 改成 `ratio: opSci(r[OP_STEPS - 1]),`（读第 49 步）：`3 failed`
28. `const sgd = opLossRatios(0, kappa, lr, bc);` 改成 `const sgd = opLossRatios(1, kappa, lr, bc);`（对照写成动量）：`2 failed`
29. `(dx / lr).toFixed(2)` 改成 `(dx / lr).toFixed(1)`：`2 failed`
30. `dy: Math.abs(p[1][1] - p[0][1]).toFixed(3)` 改成 `dy: Math.abs(p[1][0] - p[0][0]).toFixed(3)`（dy 读成 x 方向）：`2 failed`
31. `OPX.PY + (OPX.YR - y) * OPX.S` 改成 `OPX.PY + (OPX.YR + y) * OPX.S`（y 轴上下颠倒）：`3 failed`
32. `Math.max(Math.log10(r), OPX.BOT)` 改成 `Math.log10(r)`（低于 10⁻⁸ 不压在底边）：`1 failed`
33. `r > 0 ? Math.max(Math.log10(r), OPX.BOT) : OPX.BOT` 改成 `r > 0 ? Math.max(Math.log10(r), OPX.BOT) : OPX.TOP`（0 画在顶上）：`1 failed`
34. `(t * OPX.LW) / OP_STEPS` 改成 `(t * OPX.LW) / (OP_STEPS + 1)`：`1 failed`
35. `if (!(Math.abs(x) <= OPX.XR))` 改成 `if (!(Math.abs(x) < OPX.XR))`：`1 failed`
36. `if (!(r >= 0 && r <= 10))` 改成 `if (!(r >= 0 && r <= 100))`：`1 failed`
37. `export const OP_BETA = 0.9;` 改成 `export const OP_BETA = 0.95;`：`6 failed`
38. `export const OP_EPS = 1e-8;` 改成 `export const OP_EPS = 1e-6;`：`3 failed`
39. `['momentum', 'momentum', 'adam']` 改成 `['momentum', 'adam', 'adam']`（动量的 key 写成 adam）：`1 failed`
40. `export const OP_INIT = { method: 0, kappa: 6, eta: 5, bc: 0 } as const;` 改成 `export const OP_INIT = { method: 0, kappa: 6, eta: 4, bc: 0 } as const;`：`3 failed`
`src/components/viz/OptPathExplorer.tsx`：

41. `const RADII = [0.2, 0.4, 0.6];` 改成 `const RADII = [0.2, 0.4, 0.8];`：`1 failed`
42. `ry={Number(((a / Math.sqrt(kappa)) * OPX.S).toFixed(2))}` 改成 `ry={Number(((a / kappa) * OPX.S).toFixed(2))}`（y 方向半轴除以 κ）：`1 failed`
43. `x1={cx - 4} y1={cy} x2={cx + 4}` 改成 `x1={cx - 5} y1={cy} x2={cx + 5}`：`1 failed`
44. `{y < 0 ? `−${-y}` : String(y)}` 改成 `{String(y)}`（纵轴负号写成连字符）：`1 failed`
45. `<g className="opx__walk" data-hl={rd.key}>` 改成 `<g className="opx__walk" data-hl="momentum">`（轨迹的 key 不跟方法走）：`2 failed`
46. `<line className="opx__step1" x1={opxX(path[0][0])} y1={opxY(path[0][1])} x2={opxX(path[1][0])}` 改成 `<line className="opx__step1" x1={opxX(path[0][0])} y1={opxY(path[0][1])} x2={opxX(path[2][0])}`（第 1 步那段画到第 2 步）：`1 failed`
47. `const ref = opLossRatios(0, kappa, lr, bc);` 改成 `const ref = opLossRatios(method, kappa, lr, bc);`（虚线画成当前方法）：`1 failed`
48. `<polyline className="opx__loss opx__loss--ref" points={lossPoints(ref)} />` 改成 `<polyline className="opx__loss opx__loss--ref" data-hl={rd.key} points={lossPoints(ref)} />`（虚线也带 key）：`2 failed`
49. `<line className="opx__swatch opx__path" x1={4}` 改成 `<line className="opx__swatch opx__loss" x1={4}`：`1 failed`
50. `            当前方法\n` 改成 `            当前的方法\n`：`1 failed`
51. `        <p className="opx__row-read">\n          {'SGD` 改成 `        <p className="opx__row-read" data-hl={rd.key}>\n          {'SGD`（第二行读数也带 key）：`2 failed`
52. `data-hl={adam ? 'bias' : undefined}` 改成 `data-hl="bias"`（SGD、动量时第三行也带 bias）：`3 failed`
53. `{adam ? `（都是 η 的 ${rd.times} 倍）` : '（η 乘上起点的梯度）'}` 改成 `{`（都是 η 的 ${rd.times} 倍）`}`：`1 failed`
54. ``、偏差修正${OP_BC_NAMES[bc]}`` 改成 ``、偏差修正${OP_BC_NAMES[1 - bc]}``：`1 failed`
55. `r === 0.01 ? 'opx__grid opx__grid--1pc'` 改成 `r === 1e-4 ? 'opx__grid opx__grid--1pc'`：`1 failed`
56. `[0.01, '1%'],` 改成 `[0.01, '0.01'],`：`1 failed`
57. `y={OPX.TICK_Y + 11} textAnchor="middle">` 改成 `y={OPX.TICK_Y + 10} textAnchor="middle">`（「步数」压住「25」）：`1 failed`
58. `label: '学习率 η'` 改成 `label: 'η'`：`2 failed`
59. `format: (v: number) => OP_BC_NAMES[v] }` 改成 `format: (v: number) => OP_BC_NAMES[1 - v] }`：`2 failed`
60. `{ key: 'k', label: 'κ', min: 0, max: OP_KAPPAS.length - 1, initial: OP_INIT.kappa,` 改成 `{ key: 'k', label: 'κ', min: 0, max: OP_KAPPAS.length - 1, initial: OP_INIT.eta,`：`2 failed`
61. `<PathPlot method={method} ki={k} ei={e} bc={bc} />` 改成 `<PathPlot method={method} ki={e} ei={k} bc={bc} />`（κ 和 η 的滑块接反）：`1 failed`

lib 的几条是 brief 点名的几种错（缓冲写成 $\beta b + (1-\beta)g$、学习率乘进缓冲、$m$ 或 $v$ 不修正、$\epsilon$ 在开方里面或加在修正以前、$\beta_1$ 和 $\beta_2$ 对调、步数从 0 数、$v$ 用 $|g|$）和图的设定、读数、守卫（每个守卫的两侧都放宽或收紧一格，测试在两侧各钉了一个值）；组件的几条是等高线、刻度、网格线、轨迹和曲线、第 1 步那一段、图例的色块和名字、读数的 key 和写法、说明里的句子，最后几条是 `OP_PARAMS` 的名字、写法、档的顺序、初值和两个滑块接反。

- [ ] **Step 8: README**

`README.md`，图组件清单里 `AbsPosExplorer` 那一条的开头（13b 写的），前面插一条 `OptPathExplorer`：

原文：

```yaml
  - `AbsPosExplorer`（absolute-position 的 Explorable，
```

改成：

```yaml
  - `OptPathExplorer`（sgd-momentum-adam 的 Explorable，`client:visible`）：病态二次 f = ½(h_x x² + h_y y²)（h_y = 10、h_x = 10/κ），从 (−1, 0.5) 出发用精确的梯度走 50 步。左边是三个等高线椭圆（x 方向半轴 0.2、0.4、0.6，y 方向是它除以 √κ）、最低点的十字和当前方法的轨迹，Adam 时第 1 步另画一段粗线；右边是每一步的 loss 除以起点的 loss（对数轴，10 到 10⁻⁸，低于 10⁻⁸ 和正好是 0 的画在底边，虚线是 1%），实线是当前方法，虚线是同样 κ、η 下的 SGD。四个滑块是「方法」（SGD、动量、Adam，初值 SGD）、「κ」（1、2、5、10、20、50、100，初值 100）、「学习率 η」（0.01、0.02、0.05、0.1、0.15、0.19，初值 0.19）和「偏差修正」（开、关，初值开，只对 Adam 起作用）。动量照 `torch.optim.SGD` 的写法（第一步 b = g，以后 b = 0.9b + g，θ ← θ − ηb），Adam 用 `torch.optim.Adam` 的默认 β₁ = 0.9、β₂ = 0.999、ε = 10⁻⁸，偏差修正除以 1 − βᵗ，ε 加在开方和修正之后。三行读数：50 步后的 loss 比（两位有效数字）和第一次低于 1% 的步数、同样 κ、η 下 SGD 的 loss 比、第 1 步在 x 和 y 上各走了多少（Adam 时再写它是 η 的几倍，修正时 1.00，不修正时 (1 − β₁)/√(1 − β₂) ≈ 3.16）。Adam 的轨迹几乎不随 κ 变（各坐标的尺度在 m/√v 里约掉，κ = 1 和 100 的轨迹差不到 10⁻⁵）。数据和几何在 `src/lib/opt-path.ts`（`opLoss`、`opGrad`、`opMomentumStep`、`opAdamStep`、`opPath`、`opLossRatios`、`opSci`、`opReadouts`）。滑块的参数导出成 `OP_PARAMS` 给单元测试核对。联动 key：`momentum` / `adam`（按方法：轨迹、实线和第一行读数）、`bias`（只在 Adam 时：第 1 步那一段和第三行读数）；第二行读数没有 key。
  - `AbsPosExplorer`（absolute-position 的 Explorable，
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  143 passed (143)`、`Tests  1394 passed (1394)`（多了 `opt-path.test.tsx` 的 23 个）；pytest `1189 passed`（和开始前一样）；`127 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（没有这个 venv 就跳过）
Expected：`1189 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1742 passed`、`12 skipped`（和开始前一样，本任务没有页面）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -c "opx__" src/styles/viz.css`
Expected：`25`（新加的一节里写了 `opx__` 的行；开始前是 0）。

- [ ] **Step 10: 图的源文件里的措辞和缩写**

Run: `command grep -n "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少\|乘以\|单作者\|省.*倍\|慢.*倍" src/lib/opt-path.ts src/components/viz/OptPathExplorer.tsx tests/unit/opt-path.test.tsx`
Expected：没有输出。

Run: `python3 -I .superpowers/sdd/14a-logs/scripts/figabbr.py src/components/viz/OptPathExplorer.tsx src/lib/opt-path.ts`
Expected：`OptPathExplorer.tsx []` 和 `opt-path.ts []`（图里的全大写的词只有已经登记的 `SGD`）。

- [ ] **Step 11: 提交**

```bash
git add src/lib/opt-path.ts src/components/viz/OptPathExplorer.tsx tests/unit/opt-path.test.tsx src/styles/viz.css README.md
git commit -m "feat: OptPathExplorer, sgd-momentum-adam's Explorable: SGD, momentum and Adam on the ill-conditioned quadratic f = (h_x x^2 + h_y y^2)/2 with h_y = 10 and h_x = 10/kappa, 50 exact-gradient steps from (-1, 0.5), the path over three contour ellipses on the left and the loss over the starting loss on a log axis on the right with SGD at the same kappa and eta dashed; sliders for the method, kappa (1 to 100, starting at 100), the learning rate (0.01 to 0.19, starting at 0.19) and Adam's bias correction; momentum written as torch.optim.SGD does it (the first buffer is g, then b = 0.9b + g, theta moves by eta b) and Adam with torch.optim.Adam's defaults (correction by 1 - beta^t, eps after the square root and the correction), so the first Adam step is eta in both coordinates with the correction and 3.16 eta without it, and Adam's path hardly moves with kappa (under 1e-5 between kappa 1 and 100); readouts of the loss ratio after 50 steps, the first step below 1%, SGD's ratio and the first step; data and geometry in src/lib/opt-path.ts with guards on both sides, OP_PARAMS exported, the keys momentum, adam and bias, a unit test pinning every setting's readouts, the ellipses, ticks, lines, legend pairs, readout rows and slider labels (61 mutations killed), the opx__ CSS section and README's figure list (Vitest 143 files / 1394 tests, pytest 1189, 127 pages)"
```

---

### Task 2: sgd-momentum-adam 知识点（Explorable 在 Task 1），优化器模块的第一页；training-stability、mlp-backprop 指过来

**推荐模型：** standard（解法、测试、页面、spec 照抄；training-stability 两处、它的 spec 一处、mlp-backprop 两处、glossary 一处、README 两处各按原文替换）

**Files:**
- Create: `solutions/optimization/adam.py`、`solutions/optimization/test_adam.py`、`src/content/topics/optimization/sgd-momentum-adam.mdx`、`tests/e2e/sgd-momentum-adam.spec.ts`
- Modify: `src/content/topics/pretraining/training-stability.mdx`（`stability-adam` 答案里「**Adam 的更新。**」一条的一句、`related`）、`tests/e2e/training-stability.spec.ts`（`related` 的断言）、`src/content/topics/coding/mlp-backprop.mdx`（「**梯度裁剪**」一条的一句、`related`）、`src/data/glossary.ts`（`SGD` 加 `topic`）、`README.md`（联动 key、解法清单）

**Interfaces:**
- Consumes：Task 1 的 `OptPathExplorer`（默认导出，`client:visible`；滑块名「方法」「κ」「学习率 η」「偏差修正」；联动 key `momentum`、`adam`、`bias`；类名和读数的 `b[data-v]` 见 Task 1 的 Produces）和 `src/lib/opt-path.ts` 的 `opPath`、`opReadouts`、`opSci`（本任务的 `figure_path`、`figure_readouts`、`figure_sci` 和它们逐个对上，单元测试里的四张表原样抄进 pytest）；training-stability 的 `stability-adam` 答案和 `related`、它的 spec 的 `related` 断言、mlp-backprop 的「梯度裁剪」一条和 `related`、glossary 的 `SGD` 词条、README 里 absolute-position 的 key 和 `position-encoding/absolute_position.py` 那一条（见「依赖已有页面的原文」）。
- Produces：
  - `solutions/optimization/adam.py`（NumPy，必做；测试用 CPU 上的 `torch`）：region 里的 `sgd_momentum_step(theta, g, buf, lr, beta, nesterov=False)`（返回新的 $\theta$ 和缓冲）、`adam_step(theta, g, m, v, t, lr, beta1=0.9, beta2=0.999, eps=1e-8, bias_correction=True)`（返回新的 $\theta$、$m$、$v$）；region 外的常数 `H`、`X0`、`Y0`、`STEPS`、`BETA`、`BETA1`、`BETA2`、`EPS`、`KAPPAS`、`ETAS`、`METHODS`、`KEYS`，`_num`、`_js`（按 TypeScript 的 `String(x)` 打印数）、`_check_lr`、`_check_beta`、`_check_adam`、`_check_kappa`，图的 `figure_path(method, kappa, lr, bc)`、`figure_loss_ratios`、`figure_sci`、`figure_readouts`。代码里挂的 key：`momentum`、`bias`、`adam`，各一行。
  - 页面 `optimization/sgd-momentum-adam`：标题「SGD、动量与 Adam：偏差修正、ε 与 β₂」，`order: 1`，6 道题 `sgdadam-momentum`（概念）、`sgdadam-bias`（概念）、`sgdadam-calc`（计算）、`sgdadam-compare`（对比）、`sgdadam-why-adam`（开放）、`sgdadam-code`（手撕）；`related: [training-stability, mlp-backprop]`（Task 4 在末尾加 adamw-weight-decay，Task 6 再加 lion-sign-descent）。它是 optimization 模块的第一页：模块页 `/optimization/` 从这个任务开始生成，首页「优化器与训练动态」的卡片从「待补充」变成链接。
  - training-stability 的 `related` 末尾加本页（共 4 个），`stability-adam` 答案的「**Adam 的更新。**」一条末尾加一句指向本页；mlp-backprop 的 `related` 末尾加本页（共 2 个），「**梯度裁剪**」一条末尾加一句指向本页；`training-stability.spec.ts` 的 `related` 断言跟着改。glossary 的 `SGD` 加 `topic: 'sgd-momentum-adam'`。README 的联动 key 清单在 absolute-position 的 key 前面多了本页的一段、解法清单在 `position-encoding/absolute_position.py` 前面多了 `optimization/adam.py` 一条（Task 4、Task 6 接在它们后面）。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/optimization/test_adam.py`：

```python
import math
import re

import numpy as np
import pytest
import torch

from adam import (
    BETA,
    BETA1,
    BETA2,
    EPS,
    ETAS,
    KAPPAS,
    _js,
    adam_step,
    figure_loss_ratios,
    figure_path,
    figure_readouts,
    figure_sci,
    sgd_momentum_step,
)

# 和 tests/unit/opt-path.test.tsx 的表一样：SGD、动量、Adam（修正）、Adam（不修正）在 7 个 κ × 6 个 η 上 50 步后的 loss 比（「e」代替「 × 10」）和第一次低于 1% 的步数，按 κ 再按 η 排
SGD_R = '2.7e⁻⁵,2.0e⁻¹⁰,7.9e⁻³¹,0,7.9e⁻³¹,2.7e⁻⁵,4.0e⁻³,1.8e⁻⁵,2.1e⁻¹³,5.3e⁻³¹,2.6e⁻³¹,8.9e⁻⁶,5.9e⁻²,7.5e⁻³,1.2e⁻⁵,9.1e⁻¹¹,1.4e⁻¹⁶,1.5e⁻⁵,1.0e⁻¹,3.8e⁻²,1.7e⁻³,7.6e⁻⁶,2.5e⁻⁸,1.9e⁻⁵,1.0e⁻¹,6.1e⁻²,1.3e⁻²,9.9e⁻⁴,6.9e⁻⁵,3.0e⁻⁵,6.1e⁻²,5.0e⁻²,2.7e⁻²,9.8e⁻³,3.5e⁻³,1.6e⁻³,3.5e⁻²,3.1e⁻²,2.3e⁻²,1.4e⁻²,8.5e⁻³,5.7e⁻³'.split(',')
SGD_F = [22,11,4,1,4,22,41,20,8,4,3,17,None,47,19,9,6,20,None,None,33,16,11,21,None,None,None,28,19,23,None,None,None,50,33,29,None,None,None,None,45,37]
MOM_R = '4.4e⁻³,9.3e⁻⁴,5.0e⁻³,2.5e⁻³,5.9e⁻³,5.2e⁻³,1.5e⁻³,3.3e⁻³,3.2e⁻³,4.1e⁻³,4.2e⁻³,4.6e⁻³,4.9e⁻³,2.6e⁻³,4.7e⁻³,1.8e⁻³,5.5e⁻³,3.8e⁻³,4.2e⁻³,2.2e⁻³,3.6e⁻³,3.0e⁻³,4.6e⁻³,4.8e⁻³,3.7e⁻³,1.3e⁻³,4.3e⁻³,2.1e⁻³,5.0e⁻³,5.2e⁻³,1.5e⁻²,1.2e⁻³,4.9e⁻³,2.7e⁻³,5.5e⁻³,5.2e⁻³,2.0e⁻²,6.5e⁻³,4.8e⁻³,2.5e⁻³,5.7e⁻³,5.2e⁻³'.split(',')
MOM_F = [5,3,6,1,3,43,33,24,27,27,35,34,14,23,23,24,19,41,24,17,23,33,26,43,33,23,27,30,17,43,None,31,19,27,10,43,None,44,23,27,17,43]
ADAM_R = '2.4e⁻¹,2.7e⁻²,1.2e⁻³,6.2e⁻⁴,6.5e⁻⁴,3.2e⁻³,2.0e⁻¹,2.4e⁻²,9.6e⁻⁴,1.0e⁻³,8.4e⁻⁴,3.2e⁻³,1.5e⁻¹,1.8e⁻²,6.5e⁻⁴,1.7e⁻³,1.2e⁻³,3.2e⁻³,1.1e⁻¹,1.3e⁻²,4.3e⁻⁴,2.1e⁻³,1.4e⁻³,3.2e⁻³,7.5e⁻²,1.0e⁻²,2.6e⁻⁴,2.5e⁻³,1.5e⁻³,3.2e⁻³,5.1e⁻²,7.9e⁻³,1.3e⁻⁴,2.8e⁻³,1.7e⁻³,3.2e⁻³,4.2e⁻²,6.9e⁻³,7.8e⁻⁵,2.9e⁻³,1.7e⁻³,3.2e⁻³'.split(',')
ADAM_F = [None,None,24,28,22,19,None,None,26,29,22,19,None,None,28,29,22,19,None,None,28,29,22,19,None,None,28,29,23,20,None,48,28,18,23,20,None,29,11,17,13,11]
ADAM_NOBC_R = '1.4e⁻⁴,1.1e⁻³,8.2e⁻⁴,1.5e⁻³,1.4e⁻³,1.5e⁻³,1.8e⁻⁴,1.6e⁻³,1.0e⁻³,1.3e⁻³,1.2e⁻³,1.4e⁻³,2.5e⁻⁴,2.4e⁻³,1.3e⁻³,8.7e⁻⁴,9.0e⁻⁴,1.3e⁻³,2.9e⁻⁴,2.9e⁻³,1.5e⁻³,5.7e⁻⁴,6.6e⁻⁴,1.2e⁻³,3.3e⁻⁴,3.3e⁻³,1.7e⁻³,3.4e⁻⁴,4.8e⁻⁴,1.1e⁻³,3.6e⁻⁴,3.7e⁻³,1.8e⁻³,1.7e⁻⁴,3.4e⁻⁴,1.1e⁻³,3.7e⁻⁴,3.8e⁻³,1.9e⁻³,9.8e⁻⁵,2.8e⁻⁴,1.0e⁻³'.split(',')
ADAM_NOBC_F = [41,27,25,17,13,28,41,28,25,17,13,28,41,28,24,16,13,28,28,28,24,16,13,28,27,28,17,16,13,24,27,28,17,11,13,24,10,17,17,11,13,24]
SETTINGS = [(k, e) for k in KAPPAS for e in ETAS]
# atol 1e-12：torch 的 addcdiv_ 先除以 √(1 − β₂ᵗ) 再加 ε、乘法也可能走 FMA，和这里的 √(v̂) 差在最后几位；20 步累积以后比 1e-14 还小
ATOL = 1e-12


def _torch_steps(opt_cls, grads, theta0, **kw):
    """用 CPU 上 float64 的 torch 优化器走 len(grads) 步，每步把 p.grad 设成给定的梯度（foreach=False 是单张量的那条路）。"""
    p = torch.tensor(theta0, dtype=torch.float64, requires_grad=True)
    opt = opt_cls([p], foreach=False, **kw)
    out = []
    for g in grads:
        p.grad = torch.tensor(g, dtype=torch.float64)
        opt.step()
        out.append(p.detach().numpy().copy())
    return out


def _grads(n=20, d=5, seed=0):
    rng = np.random.default_rng(seed)
    # 各坐标的量级差三个数量级，Adam 的逐坐标缩放和 SGD 才分得开
    return [rng.standard_normal(d) * np.array([1e-3, 1e-2, 1.0, 10.0, 0.5]) for _ in range(n)]


def test_sgd_momentum_matches_torch_sgd_for_20_steps_with_and_without_nesterov():
    theta0 = np.array([0.3, -1.2, 2.0, 0.7, -0.4])
    grads = _grads()
    for lr, beta, nesterov in ((0.05, 0.9, False), (0.05, 0.9, True), (0.2, 0.5, True), (0.1, 0.0, False)):
        want = _torch_steps(torch.optim.SGD, grads, theta0, lr=lr, momentum=beta, nesterov=nesterov)
        theta, buf = theta0.copy(), None
        for g, w in zip(grads, want):
            theta, buf = sgd_momentum_step(theta, g, buf, lr, beta, nesterov=nesterov)
            np.testing.assert_allclose(theta, w, rtol=0, atol=ATOL)
    # 第一步的缓冲就是 g（拷贝，不是同一个数组），第二步是 βb + g，不是 βb + (1 − β)g
    g = np.array([1.0, -2.0])
    th1, b1 = sgd_momentum_step(np.zeros(2), g, None, 0.1, 0.9)
    assert b1.tolist() == [1.0, -2.0] and b1 is not g
    np.testing.assert_array_equal(th1, [-0.1, 0.2])
    th2, b2 = sgd_momentum_step(th1, np.array([1.0, 1.0]), b1, 0.1, 0.9)
    np.testing.assert_allclose(b2, [1.9, -0.8], rtol=0, atol=1e-15)
    np.testing.assert_allclose(th2, [-0.1 - 0.19, 0.2 + 0.08], rtol=0, atol=1e-15)
    # Nesterov 的第一步按 g + βg 走
    np.testing.assert_allclose(sgd_momentum_step(np.zeros(1), [2.0], None, 0.5, 0.5, nesterov=True)[0], [-1.5], rtol=0, atol=1e-15)


def test_momentum_with_a_constant_gradient_steps_toward_lr_over_one_minus_beta():
    theta, buf = np.zeros(1), None
    for _ in range(300):
        prev = theta
        theta, buf = sgd_momentum_step(theta, np.ones(1), buf, 0.01, 0.9)
    # 第 t 步走 η(1 − βᵗ)/(1 − β)，300 步时和 10η 只差 0.9³⁰⁰ 乘上 10η
    assert abs((prev - theta)[0] - 0.1) < 1e-14
    # 指数移动平均的写法 m = βm + (1 − β)g 是 (1 − β) 乘上 torch 的缓冲：学习率取 η/(1 − β) 时轨迹一样
    grads = _grads(seed=3)
    a, b, m = np.ones(5), np.ones(5), np.zeros(5)
    buf = None
    for g in grads:
        a, buf = sgd_momentum_step(a, g, buf, 0.01, 0.9)
        m = 0.9 * m + 0.1 * g
        b = b - (0.01 / 0.1) * m
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-13)


def test_heavy_ball_on_a_quadratic_contracts_by_sqrt_kappa_minus_one_over_sqrt_kappa_plus_one():
    # 本页推导里的数：κ = 100、取最好的 η 和 β 时动量每步缩到 (√κ − 1)/(√κ + 1) = 9/11，梯度下降最好是 (κ − 1)/(κ + 1) = 99/101
    hmin, hmax = 0.1, 10.0
    eta = 4 / (math.sqrt(hmax) + math.sqrt(hmin)) ** 2
    beta = ((math.sqrt(100) - 1) / (math.sqrt(100) + 1)) ** 2
    rho = 0.0
    for h in (hmin, 1.0, hmax):
        # (θ, b) 的一步：b' = βb + hθ，θ' = θ − ηb'
        A = np.array([[1 - eta * h, -eta * beta], [h, beta]])
        rho = max(rho, max(abs(np.linalg.eigvals(A))))
    assert abs(rho - 9 / 11) < 1e-7
    gd = max(abs(1 - 2 / (hmax + hmin) * h) for h in (hmin, hmax))
    assert abs(gd - 99 / 101) < 1e-15
    # 缩到 1% 要的步数：梯度下降约 230 步，动量约 23 步
    assert f'{math.log(0.01) / math.log(99 / 101):.0f}' == '230'
    assert f'{math.log(0.01) / math.log(9 / 11):.0f}' == '23'
    # η = 1、h = ηh 时的同一个矩阵：β = 0.9 时 ηh < 2(1 + β) = 3.8 就不发散；特征值是复数时（ηh = 1.9）模长都是 √β
    for eta_h, ok in ((3.79, True), (3.81, False)):
        A = np.array([[1 - eta_h, -0.9], [eta_h, 0.9]])
        assert bool(max(abs(np.linalg.eigvals(A))) < 1) == ok
    A = np.array([[1 - 1.9, -0.9], [1.9, 0.9]])
    np.testing.assert_allclose(abs(np.linalg.eigvals(A)), [math.sqrt(0.9)] * 2, rtol=0, atol=1e-12)


def test_torch_dampening_does_not_damp_the_first_step():
    # 页面说的：dampening 取 β 时以后各步是指数移动平均，可第一步的缓冲仍是整个 g（torch 的 sgd.py 里第一步直接拷贝梯度）
    out = _torch_steps(torch.optim.SGD, [np.array([2.0]), np.array([2.0])], np.zeros(1), lr=0.1, momentum=0.9, dampening=0.9)
    np.testing.assert_allclose(out[0], [-0.2], rtol=0, atol=1e-15)
    np.testing.assert_allclose(out[1], [-0.2 - 0.1 * (0.9 * 2 + 0.1 * 2)], rtol=0, atol=1e-15)


def test_adam_matches_torch_adam_for_20_steps():
    theta0 = np.array([0.3, -1.2, 2.0, 0.7, -0.4])
    grads = _grads(seed=1)
    for lr, b1, b2, eps in ((1e-3, 0.9, 0.999, 1e-8), (0.01, 0.5, 0.9, 1e-3), (0.05, 0.0, 0.95, 0.1)):
        want = _torch_steps(torch.optim.Adam, grads, theta0, lr=lr, betas=(b1, b2), eps=eps)
        theta, m, v = theta0.copy(), np.zeros(5), np.zeros(5)
        for t, (g, w) in enumerate(zip(grads, want), start=1):
            theta, m, v = adam_step(theta, g, m, v, t, lr, b1, b2, eps)
            np.testing.assert_allclose(theta, w, rtol=0, atol=ATOL)
    # 默认参数就是 torch 的默认
    assert torch.optim.Adam([torch.zeros(1, requires_grad=True)]).defaults['betas'] == (BETA1, BETA2)
    assert torch.optim.Adam([torch.zeros(1, requires_grad=True)]).defaults['eps'] == EPS


def test_the_first_adam_step_is_lr_g_over_abs_g_plus_eps_and_3_16_times_larger_without_the_correction():
    g = np.array([2.0, -0.5, 1e-9])
    th, m, v = adam_step(np.zeros(3), g, np.zeros(3), np.zeros(3), 1, 0.1, 0.9, 0.999, 0.1)
    # ε = 0.1 时和「ε 放进根号里」「ε 加在修正以前」分得开
    np.testing.assert_allclose(th, -0.1 * g / (np.abs(g) + 0.1), rtol=0, atol=1e-15)
    assert abs(th[0] + 0.1 * 2 / math.sqrt(4.1)) > 1e-3
    np.testing.assert_allclose(m, 0.1 * g, rtol=0, atol=1e-16)
    np.testing.assert_allclose(v, 0.001 * g * g, rtol=0, atol=1e-16)
    for b1, b2 in ((0.9, 0.999), (0.9, 0.95), (0.5, 0.99)):
        on = adam_step(np.zeros(2), [3.0, -0.2], np.zeros(2), np.zeros(2), 1, 0.01, b1, b2, 0.0)[0]
        off = adam_step(np.zeros(2), [3.0, -0.2], np.zeros(2), np.zeros(2), 1, 0.01, b1, b2, 0.0, bias_correction=False)[0]
        np.testing.assert_allclose(on, [-0.01, 0.01], rtol=0, atol=1e-17)
        np.testing.assert_allclose(off / on, [(1 - b1) / math.sqrt(1 - b2)] * 2, rtol=0, atol=1e-13)
    assert f'{0.1 / math.sqrt(0.001):.2f}' == '3.16'
    # 梯度平稳时，不修正的步是修正的 (1 − β₁ᵗ)/√(1 − β₂ᵗ) 倍：第 12 步前后最大（6.57），第 1000 步还多 26%
    ratio = [(1 - 0.9**t) / math.sqrt(1 - 0.999**t) for t in range(1, 2001)]
    assert ratio.index(max(ratio)) + 1 == 12 and f'{max(ratio):.2f}' == '6.57'
    assert f'{ratio[999]:.3f}' == '1.258'


def test_adam_ignores_a_common_scale_of_the_gradients_and_a_per_coordinate_scale_of_the_curvature_but_not_a_rotation():
    grads = _grads(seed=2)
    a, b = np.ones(5), np.ones(5)
    ma = va = mb = vb = np.zeros(5)
    for t, g in enumerate(grads, start=1):
        a, ma, va = adam_step(a, g, ma, va, t, 0.01, eps=0.0)
        b, mb, vb = adam_step(b, 1000.0 * g, mb, vb, t, 0.01, eps=0.0)
    # 所有步的梯度都乘 1000（比如裁剪的系数一直不变），m 乘 1000、√v 也乘 1000，ε = 0 时更新不变
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-14)

    def run(Hm, n=50, lr=0.05):
        th, m, v = np.array([-1.0, 0.5]), np.zeros(2), np.zeros(2)
        for t in range(1, n + 1):
            th, m, v = adam_step(th, Hm @ th, m, v, t, lr, eps=0.0)
        return th

    # 对角的曲率：x 方向的曲率从 10 换成 0.1，Adam 的轨迹不变
    np.testing.assert_allclose(run(np.diag([10.0, 10.0])), run(np.diag([0.1, 10.0])), rtol=0, atol=1e-12)
    # 转 30°：曲率的方向和坐标轴不重合，逐坐标的缩放对不上，轨迹就变了
    c, s = math.cos(math.pi / 6), math.sin(math.pi / 6)
    R = np.array([[c, -s], [s, c]])
    assert np.abs(run(R @ np.diag([10.0, 10.0]) @ R.T) - run(R @ np.diag([0.1, 10.0]) @ R.T)).max() > 0.05


def test_beta2_half_life_memory_and_the_uncorrected_first_step_at_0_95():
    half = [math.log(2) / -math.log(b) for b in (0.95, 0.99, 0.999)]
    assert [f'{h:.1f}' for h in half] == ['13.5', '69.0', '692.8']
    # k 步以前那个 g² 的权重是 (1 − β₂)β₂ᵏ：加起来是 1，平均落后 β₂/(1 − β₂) 步（19 和 999）
    for b in (0.95, 0.999):
        k = np.arange(200_000)
        w = (1 - b) * b**k
        assert abs(w.sum() - 1) < 1e-12 and abs((k * w).sum() - b / (1 - b)) < 1e-8
    # β₂ = 0.95 时 1 − β₁ 比 √(1 − β₂) 小，不修正的第一步反而只有修正后的 0.447
    assert f'{(1 - 0.9) / math.sqrt(1 - 0.95):.3f}' == '0.447'
    # 不修正的 v_t 偏小的那个系数 1 − 0.999ᵗ：第 10 步不到 0.01，第 693 步过半，约 3000 步（2994）到 0.95
    assert 1 - 0.999**10 < 0.01 and 1 - 0.999**692 < 0.5 < 1 - 0.999**693
    assert f'{math.log(0.05) / math.log(0.999):.0f}' == '2994'


def test_eps_decides_between_a_sign_like_step_and_sgd_with_lr_over_eps():
    # 梯度一直不变：修正后 m̂ = g、v̂ = g²，一步走 η|g|/(|g| + ε)
    for gval, frac in ((1e-6, 0.990), (1e-9, 0.091)):
        th, m, v = np.zeros(1), np.zeros(1), np.zeros(1)
        for t in range(1, 101):
            prev = th
            th, m, v = adam_step(th, [gval], m, v, t, 1e-3)
        step = (prev - th)[0] / 1e-3
        assert abs(step - gval / (gval + 1e-8)) < 1e-9
        assert f'{step:.3f}' == f'{frac:.3f}'
    # |g| 比 ε 小得多时接近学习率 η/ε 的 SGD：差是 |g|/ε 的量级
    th = adam_step(np.zeros(1), [1e-12], np.zeros(1), np.zeros(1), 1, 1e-3)[0]
    assert abs(th[0] / (-(1e-3 / 1e-8) * 1e-12) - 1) < 1e-3


def test_the_guards_on_both_sides():
    z = np.zeros(1)
    # 接受的一侧：β = 0 和 0.999、t = 1、ε = 0 都能过，空的参数也能走一步（和 opt-path.ts 一样）
    assert [a.size for a in sgd_momentum_step(np.zeros(0), [], None, 0.1, 0.9)] == [0, 0]
    assert [a.size for a in adam_step(np.zeros(0), [], np.zeros(0), np.zeros(0), 1, 0.1)] == [0, 0, 0]
    sgd_momentum_step(z, [1.0], None, 1e-9, 0.0)
    sgd_momentum_step(z, [1.0], None, 1.0, 0.999, nesterov=True)
    adam_step(z, [1.0], z, z, 1, 1e-9, 0.0, 0.0, 0.0)
    adam_step(z, [1.0], z, z, 1, 1.0, 0.999, 0.999, 1.0)
    for bad, shown in ((0, '0'), (-0.1, '-0.1'), (math.inf, 'Infinity'), (math.nan, 'NaN')):
        with pytest.raises(ValueError, match=re.escape(f'the learning rate must be a positive finite number, got {shown}')):
            sgd_momentum_step(z, [1.0], None, bad, 0.9)
        with pytest.raises(ValueError, match=re.escape(f'the learning rate must be a positive finite number, got {shown}')):
            adam_step(z, [1.0], z, z, 1, bad)
    for bad, shown in ((1, '1'), (1.0, '1'), (-0.1, '-0.1'), (math.nan, 'NaN')):
        with pytest.raises(ValueError, match=re.escape(f'beta must be in [0, 1), got {shown}')):
            sgd_momentum_step(z, [1.0], None, 0.1, bad)
    with pytest.raises(ValueError, match='Nesterov momentum requires a momentum and zero dampening'):
        sgd_momentum_step(z, [1.0], None, 0.1, 0.0, nesterov=True)
    adam_step(z, [1.0], z, z, 2.0, 0.1)  # 和 TypeScript 一样，2.0 也算整数
    # NumPy 的整数也是数（比如 t 从 np.arange 里取），走的和 Python 的 3 一样
    assert np.array_equal(adam_step(z, [1.0], z, z, np.int64(3), 0.1)[0], adam_step(z, [1.0], z, z, 3, 0.1)[0])
    with pytest.raises(ValueError, match=re.escape('the step t must be a positive integer, got True')):
        adam_step(z, [1.0], z, z, True, 0.1)
    for bad, shown in ((0, '0'), (1.5, '1.5'), (-1, '-1'), (math.nan, 'NaN'), (math.inf, 'Infinity')):
        with pytest.raises(ValueError, match=re.escape(f'the step t must be a positive integer, got {shown}')):
            adam_step(z, [1.0], z, z, bad, 0.1)
    for b1, b2, shown in ((1.0, 0.999, '1 and 0.999'), (-0.1, 0.999, '-0.1 and 0.999'), (0.9, 1, '0.9 and 1'), (0.9, -0.5, '0.9 and -0.5')):
        with pytest.raises(ValueError, match=re.escape(f'beta1 and beta2 must be in [0, 1), got {shown}')):
            adam_step(z, [1.0], z, z, 1, 0.1, b1, b2)
    for bad, shown in ((-1e-8, '-1e-8'), (math.inf, 'Infinity'), (math.nan, 'NaN')):
        with pytest.raises(ValueError, match=re.escape(f'eps must be a non-negative finite number, got {shown}')):
            adam_step(z, [1.0], z, z, 1, 0.1, eps=bad)


def test_js_prints_numbers_as_typescript_string_does():
    # 错误信息里的数要和 TypeScript 的模板字符串一字不差：String(1e-8) 是 1e-8，Python 的 repr 是 1e-08
    for x, s in ((2.0, '2'), (-0.1, '-0.1'), (1e-8, '1e-8'), (-1e-8, '-1e-8'), (1e-7, '1e-7'), (1e-6, '0.000001'), (0.0001, '0.0001'),
                 (1.5e-7, '1.5e-7'), (1e21, '1e+21'), (1.5e21, '1.5e+21'), (1e20, '100000000000000000000'), (123.45, '123.45'),
                 (0, '0'), (-0.0, '0'), (math.nan, 'NaN'), (-math.inf, '-Infinity'), (np.float64(0.25), '0.25'), (np.int64(7), '7')):
        assert _js(x) == s, x
    assert _js(True) == 'True' and _js('a') == "'a'"


def test_the_figure_readouts_match_the_typescript_twin_at_every_setting():
    short = lambda s: s.replace('\u00a0×\u00a010', 'e')
    tables = ((0, 0, SGD_R, SGD_F), (1, 0, MOM_R, MOM_F), (2, 0, ADAM_R, ADAM_F), (2, 1, ADAM_NOBC_R, ADAM_NOBC_F))
    for method, bc, R, F in tables:
        rd = [figure_readouts(method, k, e, bc) for k, e in SETTINGS]
        assert [short(r['ratio']) for r in rd] == R
        assert [r['first'] for r in rd] == F
        assert [short(r['sgd']) for r in rd] == SGD_R
        assert {(r['name'], r['key']) for r in rd} == {(('SGD', '动量', 'Adam')[method], ('momentum', 'momentum', 'adam')[method])}
    # 第 1 步：SGD 和动量是 η 乘上起点的梯度 (10/κ, 5)，Adam 修正时两个坐标都走 η（1.00 倍），不修正时 3.16 倍
    for k, e in SETTINGS:
        for method in (0, 1):
            r = figure_readouts(method, k, e, 0)
            assert (r['dx'], r['dy'], r['times']) == (f'{e * 10 / k:.3f}', f'{e * 5:.3f}', None)
        assert figure_readouts(2, k, e, 0)['times'] == '1.00'
        assert figure_readouts(2, k, e, 1)['times'] == '3.16'
    # 默认（SGD、κ = 100、η = 0.19）和对比题用到的几个设定
    d = figure_readouts(0, 100, 0.19, 0)
    assert (d['ratio'], d['first'], d['dx'], d['dy']) == ('5.7\u00a0×\u00a010⁻³', 37, '0.019', '0.950')
    # 图示一节说的：50 步后 SGD 还在 x ≈ −0.38
    assert f'{figure_path(0, 100, 0.19, 0)[50, 0]:.2f}' == '-0.38'
    assert figure_readouts(2, 100, 0.05, 0)['ratio'] == '7.8\u00a0×\u00a010⁻⁵'
    # κ = 1、η = 0.1 = 1/h 时 SGD 一步到最低点，loss 比正好是 0
    assert figure_loss_ratios(0, 1, 0.1, 0)[1] == 0.0 and figure_readouts(0, 1, 0.1, 0)['ratio'] == '0'


def test_no_readout_sits_near_a_rounding_midpoint_and_no_loss_ratio_near_the_1_percent_line():
    # 和 tests/unit/opt-path.test.tsx 的同名检查一样：两位有效数字的 loss 比离进位的中点、每一步的 loss 比离 1%、第 1 步的三位小数离中点都有距离，
    # 所以 libm 末位的差别改不了读数，「低于 1%」写成 < 还是 <= 也一样
    worst, near, step = 1.0, math.inf, 1.0
    for m, bc in ((0, 0), (1, 0), (2, 0), (2, 1)):
        for k, e in SETTINGS:
            r = figure_loss_ratios(m, k, e, bc)
            x = r[50]
            if x > 0:
                worst = min(worst, abs((x / 10 ** math.floor(math.log10(x)) * 10) % 1 - 0.5))
            near = min(near, np.abs(np.log10(r[r > 0] / 0.01)).min())
            p = figure_path(m, k, e, bc)
            for d in (abs(p[1, 0] - p[0, 0]), abs(p[1, 1] - p[0, 1])):
                step = min(step, abs((d * 1000) % 1 - 0.5))
    assert worst > 2e-4 and near > 1e-4 and step > 0.1


def test_the_figure_path_its_shape_and_its_guards():
    # SGD 是 x_t = (1 − η h_x)ᵗ x₀、y_t = (1 − η h_y)ᵗ y₀；atol 1e-15：连乘和乘方差在末位
    p = figure_path(0, 50, 0.19, 0)
    assert p.shape == (51, 2) and p[0].tolist() == [-1.0, 0.5]
    t = np.arange(51)
    np.testing.assert_allclose(p[:, 0], -((1 - 0.19 * 10 / 50) ** t), rtol=0, atol=1e-15)
    np.testing.assert_allclose(p[:, 1], 0.5 * (1 - 1.9) ** t, rtol=0, atol=1e-15)
    # Adam 的轨迹几乎不随 κ 变（差来自 ε）；偏差修正的开关只对 Adam 起作用
    for bc, tol in ((0, 5e-7), (1, 1e-5)):
        for e in ETAS:
            assert np.abs(figure_path(2, 1, e, bc) - figure_path(2, 100, e, bc)).max() < tol
    for method in (0, 1):
        np.testing.assert_array_equal(figure_path(method, 20, 0.15, 1), figure_path(method, 20, 0.15, 0))
    # 每个设定都在画板的范围里，loss 比不超过 10
    worst = max(figure_loss_ratios(m, k, e, bc).max() for m, bc in ((0, 0), (1, 0), (2, 0), (2, 1)) for k, e in SETTINGS)
    assert abs(worst - 1.21) < 1e-12
    assert max(np.abs(figure_path(m, k, e, bc)).max(axis=0).tolist()[0] for m, bc in ((0, 0), (1, 0), (2, 0), (2, 1)) for k, e in SETTINGS) <= 1.2
    assert figure_sci(0.0143) == '1.4\u00a0×\u00a010⁻²' and figure_sci(1.21) == '1.2' and figure_sci(123.0) == '1.2\u00a0×\u00a010²'
    figure_path(2, 1, 1e-9, 1)
    # True == 1 在 Python 里成立，所以开关和方法都要另外挡掉 bool
    for bad, shown in ((3, '3'), (-1, '-1'), (0.5, '0.5'), (True, 'True')):
        with pytest.raises(ValueError, match=re.escape(f'the method is 0, 1 or 2, got {shown}')):
            figure_path(bad, 10, 0.1, 0)
    for bad, shown in ((0.9, '0.9'), (math.inf, 'Infinity'), (math.nan, 'NaN')):
        with pytest.raises(ValueError, match=re.escape(f'kappa must be a finite number of at least 1, got {shown}')):
            figure_path(0, bad, 0.1, 0)
    for bad, shown in ((2, '2'), (0.5, '0.5'), (True, 'True'), (False, 'False')):
        with pytest.raises(ValueError, match=re.escape(f'the bias-correction switch is 0 or 1, got {shown}')):
            figure_path(0, 10, 0.1, bad)
    for bad, shown in ((-0.1, '-0.1'), (math.nan, 'NaN'), (math.inf, 'Infinity')):
        with pytest.raises(ValueError, match=re.escape(f'a non-negative finite number, got {shown}')):
            figure_sci(bad)
```

- [ ] **Step 2: 跑 pytest，确认失败**

Run: `npm run test:py -- solutions/optimization/test_adam.py`
Expected：收集时报 `ModuleNotFoundError: No module named 'adam'`（`1 error`）。

- [ ] **Step 3: 解法**

新建 `solutions/optimization/adam.py`：

```python
"""带动量的 SGD 和 Adam 的一步（sgd-momentum-adam 的手撕题）：照 `torch.optim.SGD` 和 `torch.optim.Adam`（2.12.0 和 2.15.0 的写法一样）的式子，NumPy。

图的 TypeScript 孪生是 src/lib/opt-path.ts，figure_readouts 和它的 opReadouts 逐个对上。
"""
import decimal
import math
import numbers

import numpy as np

H, X0, Y0, STEPS = 10.0, -1.0, 0.5, 50  # 图的设定：f = ½(h_x x² + h_y y²)，h_y = 10、h_x = 10/κ，从 (−1, 0.5) 走 50 步
BETA, BETA1, BETA2, EPS = 0.9, 0.9, 0.999, 1e-8  # 动量的 β，Adam 的 β₁、β₂、ε（`torch.optim.Adam` 的默认）
KAPPAS = (1, 2, 5, 10, 20, 50, 100)
ETAS = (0.01, 0.02, 0.05, 0.1, 0.15, 0.19)
METHODS = ('SGD', '动量', 'Adam')
KEYS = ('momentum', 'momentum', 'adam')


def _num(x):
    """和 TypeScript 的 number 对应：int、float 和 NumPy 的数都算，bool 不算"""
    return isinstance(x, numbers.Real) and not isinstance(x, (bool, np.bool_))


def _js(x):
    """标量按 TypeScript 的 String(x) 打印（NaN、Infinity、2 而不是 2.0、1e-8 而不是 1e-08），错误信息和 src/lib/opt-path.ts 的一样"""
    if not _num(x):
        return repr(x)
    x = float(x)
    if math.isnan(x):
        return 'NaN'
    if math.isinf(x):
        return 'Infinity' if x > 0 else '-Infinity'
    # repr 给出最短的能还原的数字，和 JavaScript 的一样；小数点和指数照 ECMAScript 的 Number::toString 放
    t = decimal.Decimal(repr(abs(x))).normalize().as_tuple()
    d = ''.join(map(str, t.digits))
    k, n = len(d), len(d) + t.exponent
    if k <= n <= 21:
        out = d + '0' * (n - k)
    elif 0 < n <= 21:
        out = f'{d[:n]}.{d[n:]}'
    elif -6 < n <= 0:
        out = '0.' + '0' * -n + d
    else:
        out = d[0] + (f'.{d[1:]}' if k > 1 else '') + f'e{"+" if n > 0 else "-"}{abs(n - 1)}'
    return ('-' if x < 0 else '') + out


def _check_lr(lr):
    if not (_num(lr) and lr > 0 and math.isfinite(lr)):
        raise ValueError(f'the learning rate must be a positive finite number, got {_js(lr)}')


def _check_beta(beta):
    if not (_num(beta) and 0 <= beta < 1):
        raise ValueError(f'beta must be in [0, 1), got {_js(beta)}')


def _check_adam(t, beta1, beta2, eps):
    if not (_num(t) and math.isfinite(t) and t == int(t) and t >= 1):
        raise ValueError(f'the step t must be a positive integer, got {_js(t)}')
    if not (_num(beta1) and _num(beta2) and 0 <= beta1 < 1 and 0 <= beta2 < 1):
        raise ValueError(f'beta1 and beta2 must be in [0, 1), got {_js(beta1)} and {_js(beta2)}')
    if not (_num(eps) and eps >= 0 and math.isfinite(eps)):
        raise ValueError(f'eps must be a non-negative finite number, got {_js(eps)}')


# @region:main
def sgd_momentum_step(theta, g, buf, lr, beta, nesterov=False):
    # @step:1 缓冲照 torch 的写法 b ← βb + g，第一步 b 就是 g
    _check_lr(lr)
    _check_beta(beta)
    if nesterov and beta == 0:
        raise ValueError('Nesterov momentum requires a momentum and zero dampening')
    g = np.asarray(g, dtype=float)
    # ⚠️ g 不乘 1 − β：梯度不变时 b 长到 g/(1 − β)，一步走 η/(1 − β)
    b = g.copy() if buf is None else beta * buf + g
    # @step:2 Nesterov 按 g + βb 走，学习率乘在缓冲外面
    d = g + beta * b if nesterov else b
    return theta - lr * d, b  # @hl:momentum


def adam_step(theta, g, m, v, t, lr, beta1=0.9, beta2=0.999, eps=1e-8,
              bias_correction=True):
    # @step:3 m、v 是 g 和 g² 的指数移动平均，t 从 1 数
    _check_lr(lr)
    _check_adam(t, beta1, beta2, eps)
    g = np.asarray(g, dtype=float)
    m = beta1 * m + (1 - beta1) * g
    v = beta2 * v + (1 - beta2) * g * g
    # @step:4 m、v 从 0 起步，前几步偏小，各除以 1 − βᵗ
    if bias_correction:
        m_hat, v_hat = m / (1 - beta1**t), v / (1 - beta2**t)  # @hl:bias
    else:
        m_hat, v_hat = m, v
    # @step:5 ε 加在开方之后，也在修正之后
    # ⚠️ 不是 sqrt(v_hat + eps)：放进根号里，梯度小的坐标步长差很多
    return theta - lr * m_hat / (np.sqrt(v_hat) + eps), m, v  # @hl:adam
# @endregion


def _check_kappa(kappa):
    if not (_num(kappa) and kappa >= 1 and math.isfinite(kappa)):
        raise ValueError(f'kappa must be a finite number of at least 1, got {_js(kappa)}')


def figure_path(method, kappa, lr, bc):
    """图左边的轨迹：从 (−1, 0.5) 走 50 步（51 个点）；method 0 是 SGD、1 是动量（β = 0.9）、2 是 Adam，bc = 1 时 Adam 不做偏差修正。"""
    if method not in (0, 1, 2) or isinstance(method, bool):
        raise ValueError(f'the method is 0, 1 or 2, got {_js(method)}')
    _check_kappa(kappa)
    _check_lr(lr)
    if bc not in (0, 1) or isinstance(bc, bool):
        raise ValueError(f'the bias-correction switch is 0 or 1, got {_js(bc)}')
    h = np.array([H / kappa, H])
    theta = np.array([X0, Y0])
    buf, m, v = None, np.zeros(2), np.zeros(2)
    out = [theta]
    for t in range(1, STEPS + 1):
        g = h * theta
        if method == 2:
            theta, m, v = adam_step(theta, g, m, v, t, lr, BETA1, BETA2, EPS, bias_correction=bc == 0)
        else:
            theta, buf = sgd_momentum_step(theta, g, buf, lr, BETA if method == 1 else 0.0)
        out.append(theta)
    return np.array(out)


def figure_loss_ratios(method, kappa, lr, bc):
    """每一步的 loss 除以起点的 loss。"""
    p = figure_path(method, kappa, lr, bc)
    loss = 0.5 * ((H / kappa) * p[:, 0] * p[:, 0] + H * p[:, 1] * p[:, 1])
    return loss / loss[0]


_SUP = str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹')


def figure_sci(x):
    """两位有效数字的科学记数法，和 opSci 一样：0.0143 写成 1.4 × 10⁻²（中间是不换行的空格），0 写成 0。"""
    if not (_num(x) and x >= 0 and math.isfinite(x)):
        raise ValueError(f'a non-negative finite number, got {_js(x)}')
    if x == 0:
        return '0'
    mant, e = f'{x:.1e}'.split('e')
    e = int(e)
    return mant if e == 0 else f'{mant}\u00a0×\u00a010{str(e).translate(_SUP)}'


def figure_readouts(method, kappa, lr, bc):
    """OptPathExplorer 的读数：和 src/lib/opt-path.ts 的 opReadouts 一样。"""
    r = figure_loss_ratios(method, kappa, lr, bc)
    below = np.flatnonzero(r < 0.01)
    p = figure_path(method, kappa, lr, bc)
    dx = abs(p[1, 0] - p[0, 0])
    return {
        'name': METHODS[method],
        'key': KEYS[method],
        'ratio': figure_sci(float(r[STEPS])),
        'first': int(below[0]) if below.size else None,
        'sgd': figure_sci(float(figure_loss_ratios(0, kappa, lr, bc)[STEPS])),
        'dx': f'{dx:.3f}',
        'dy': f'{abs(p[1, 1] - p[0, 1]):.3f}',
        'times': f'{dx / lr:.2f}' if method == 2 else None,
    }
```

两个函数照 `torch` 2.12.0 和 2.15.0 的 `torch.optim.SGD`、`torch.optim.Adam` 的单张量写法（CPU 上默认 `foreach=False` 时走的那一支）：SGD 的第一步缓冲是梯度的拷贝，以后 `buf.mul_(momentum).add_(grad, alpha=1 - dampening)`，Nesterov 用 `grad + momentum * buf`；Adam 先 `step += 1`，分母是 `sqrt(v) / sqrt(1 - beta2**step) + eps`，步长是 `lr / (1 - beta1**step)`，这和 1412.6980 v9 算法 1 的 $\hat m_t/(\sqrt{\hat v_t}+\epsilon)$ 是同一个数（规划时读了两个版本的源码，没有差别）。测试拿 float64 的 `torch.optim` 逐步核对，比较写 `rtol=0, atol=1e-12`，理由在测试的注释里。`_js` 按 ECMAScript 的 `Number::toString` 打印数（`1e-8`，不是 Python 的 `1e-08`），所以守卫报的话和 `src/lib/opt-path.ts` 的逐字一样。

- [ ] **Step 4: 跑 pytest，确认通过**

Run: `npm run test:py -- solutions/optimization/test_adam.py`，再用 `/private/tmp/p8d-t215/bin/python -m pytest solutions/optimization/test_adam.py` 跑一次（没有这个 venv 就跳过）
Expected：两次都是 `14 passed`（`torch` 2.12.0 和 2.15.0）。跑完 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/optimization/test_adam.py -o addopts= -q`，看到失败后恢复（先 `cp solutions/optimization/adam.py .superpowers/sdd/14a-logs/bak/adam.py.bak`，看完 `cp` 回来，再 `cmp`；每次跑之前清掉 `__pycache__`）。都改 `solutions/optimization/adam.py`：

`solutions/optimization/adam.py`：

1. `    m = beta1 * m + (1 - beta1) * g\n    v = beta2 * v + (1 - beta2) * g * g` 改成 `    m = beta2 * m + (1 - beta2) * g\n    v = beta1 * v + (1 - beta1) * g * g`（β₁、β₂ 接反）：`5 failed`
2. `np.sqrt(v_hat) + eps)` 改成 `np.sqrt(v_hat + eps))`（ε 在开方里面）：`5 failed`
3. `np.sqrt(v_hat) + eps)` 改成 `np.sqrt(v_hat) + eps / math.sqrt(1 - beta2**t))`（ε 加在修正以前）：`4 failed`
4. `m / (1 - beta1**t), v / (1 - beta2**t)` 改成 `m / (1 - beta1**(t + 1)), v / (1 - beta2**(t + 1))`（步数从 0 数，修正多算一步）：`4 failed`
5. `adam_step(theta, g, m, v, t, lr, BETA1` 改成 `adam_step(theta, g, m, v, t + 1, lr, BETA1`（图里的步数从 0 数）：`1 failed`
6. `(1 - beta2) * g * g` 改成 `(1 - beta2) * np.abs(g)`（v 用 |g| 而不是 g²）：`6 failed`
7. `d = g + beta * b if nesterov else b` 改成 `d = b`（Nesterov 被丢掉）：`1 failed`
8. `beta * buf + g` 改成 `beta * buf + (1 - beta) * g`（缓冲写成 βb + (1 − β)g）：`4 failed`
9. `    b = g.copy() if buf is None else beta * buf + g\n    # @step:2 Nesterov 按 g + βb 走，学习率乘在缓冲外面\n    d = g + beta * b if nesterov else b\n    return theta - lr * d, b` 改成 `    b = lr * g if buf is None else beta * buf + lr * g\n    # @step:2 Nesterov 按 g + βb 走，学习率乘在缓冲外面\n    d = lr * g + beta * b if nesterov else b\n    return theta - d, b`（学习率乘进缓冲里）：`1 failed`
10. `b = g.copy() if buf is None else` 改成 `b = (1 - beta) * g if buf is None else`（第一步的缓冲是 (1 − β)g）：`4 failed`
11. `d = g + beta * b if nesterov else b` 改成 `d = b + beta * g if nesterov else b`（Nesterov 写成 b + βg）：`1 failed`
12. `    if nesterov and beta == 0:\n` 改成 `    if False:\n`（Nesterov 的守卫去掉）：`1 failed`
13. `m = beta1 * m + (1 - beta1) * g` 改成 `m = beta1 * m + g`（m 不乘 1 − β₁）：`5 failed`
14. `m / (1 - beta1**t), v / (1 - beta2**t)` 改成 `m / (1 - beta1**t), v`（v 不做偏差修正）：`5 failed`
15. `m / (1 - beta1**t), v / (1 - beta2**t)` 改成 `m, v / (1 - beta2**t)`（m 不做偏差修正）：`4 failed`
16. `    if bias_correction:\n` 改成 `    if True:\n`（开关不起作用）：`2 failed`
17. `+ eps), m, v  # @hl:adam` 改成 `+ eps), v, m  # @hl:adam`（返回的 m、v 接反）：`6 failed`
18. `+ eps), m, v  # @hl:adam` 改成 `+ eps), m_hat, v_hat  # @hl:adam`（返回修正以后的 m̂、v̂）：`5 failed`
19. `m_hat / (np.sqrt(v_hat) + eps)` 改成 `m_hat / (v_hat + eps)`（分母不开方）：`6 failed`
20. `BETA, BETA1, BETA2, EPS = 0.9, 0.9, 0.999, 1e-8` 改成 `BETA, BETA1, BETA2, EPS = 0.9, 0.9, 0.99, 1e-8`（β₂ 的默认写成 0.99）：`2 failed`
21. `def adam_step(theta, g, m, v, t, lr, beta1=0.9, beta2=0.999, eps=1e-8,` 改成 `def adam_step(theta, g, m, v, t, lr, beta1=0.9, beta2=0.999, eps=1e-6,`（ε 的默认写成 1e-6）：`1 failed`
22. `lr > 0 and math.isfinite(lr)` 改成 `lr >= 0 and math.isfinite(lr)`（学习率 0 也放过）：`1 failed`
23. `lr > 0 and math.isfinite(lr)` 改成 `lr > 0`（学习率无穷也放过）：`1 failed`
24. `0 <= beta < 1)` 改成 `0 <= beta <= 1)`（β = 1 也放过）：`1 failed`
25. `0 <= beta < 1)` 改成 `0 < beta < 1)`（β = 0 不放过）：`4 failed`
26. `t == int(t) and t >= 1` 改成 `t >= 1`（t = 1.5 也放过）：`1 failed`
27. `t == int(t) and t >= 1` 改成 `t == int(t) and t >= 0`（t = 0 也放过）：`1 failed`
28. `math.isfinite(t) and t == int(t)` 改成 `t == int(t)`（t 无穷时报的不是 ValueError）：`1 failed`
29. `0 <= beta1 < 1 and 0 <= beta2 < 1` 改成 `0 <= beta1 <= 1 and 0 <= beta2 < 1`（β₁ = 1 也放过）：`1 failed`
30. `0 <= beta1 < 1 and 0 <= beta2 < 1` 改成 `0 <= beta1 < 1 and 0 <= beta2`（β₂ 不设上限）：`1 failed`
31. `eps >= 0 and math.isfinite(eps)` 改成 `eps > 0 and math.isfinite(eps)`（ε = 0 不放过）：`3 failed`
32. `eps >= 0 and math.isfinite(eps)` 改成 `eps >= 0`（ε 无穷也放过）：`1 failed`
33. `kappa >= 1 and math.isfinite(kappa)` 改成 `kappa > 1 and math.isfinite(kappa)`（κ = 1 不放过）：`2 failed`
34. `    if method not in (0, 1, 2) or isinstance(method, bool):` 改成 `    if method not in (0, 1, 2, 3) or isinstance(method, bool):`（method 3 也放过）：`1 failed`
35. `    if bc not in (0, 1) or isinstance(bc, bool):` 改成 `    if bc not in (0, 1):`（bc 取 True 也放过）：`1 failed`
36. `not isinstance(x, (bool, np.bool_))` 改成 `True`（bool 也算数）：`3 failed`
37. `    if method not in (0, 1, 2) or isinstance(method, bool):` 改成 `    if method not in (0, 1, 2):`（method 取 True 也放过）：`1 failed`
38. `    elif -6 < n <= 0:` 改成 `    elif -7 < n <= 0:`（1e-7 写成 0.0000001）：`1 failed`
39. `    if k <= n <= 21:` 改成 `    if k <= n <= 20:`（1e20 写成 1e+20）：`1 failed`
40. `f'e{"+" if n > 0 else "-"}{abs(n - 1)}'` 改成 `f'e{"+" if n > 0 else "-"}{abs(n)}'`（指数差一）：`2 failed`
41. `decimal.Decimal(repr(abs(x))).normalize().as_tuple()` 改成 `decimal.Decimal(repr(abs(x))).as_tuple()`（不去掉尾巴上的 0）：`2 failed`
42. `    return ('-' if x < 0 else '') + out` 改成 `    return out`（负号丢掉）：`3 failed`
43. `h = np.array([H / kappa, H])` 改成 `h = np.array([H, H / kappa])`（平的方向接反）：`2 failed`
44. `loss = 0.5 * ((H / kappa) * p[:, 0] * p[:, 0] + H * p[:, 1] * p[:, 1])` 改成 `loss = 0.5 * (H * p[:, 0] * p[:, 0] + H * p[:, 1] * p[:, 1])`（loss 里 h_x 写成 h_y）：`1 failed`
45. `return loss / loss[0]` 改成 `return loss / loss[1]`（除以第 1 步的 loss）：`2 failed`
46. `below = np.flatnonzero(r < 0.01)` 改成 `below = np.flatnonzero(r <= 0.01)`（低于 1% 写成不高于）：`0 failed`，等价：test_no_readout_sits_near_a_rounding_midpoint_and_no_loss_ratio_near_the_1_percent_line 核对了每个设定每一步的 loss 比离 1% 的 log₁₀ 距离都超过 10⁻⁴，没有哪一步正好是 1%
47. `'times': f'{dx / lr:.2f}'` 改成 `'times': f'{dx:.2f}'`（倍数不除以 η）：`1 failed`
48. `'sgd': figure_sci(float(figure_loss_ratios(0, kappa, lr, bc)[STEPS]))` 改成 `'sgd': figure_sci(float(figure_loss_ratios(method, kappa, lr, bc)[STEPS]))`（参照线用当前方法）：`1 failed`
49. `BETA if method == 1 else 0.0` 改成 `BETA`（SGD 也带动量）：`2 failed`
50. `bias_correction=bc == 0)` 改成 `bias_correction=bc == 1)`（开关接反）：`2 failed`
51. `KEYS = ('momentum', 'momentum', 'adam')` 改成 `KEYS = ('momentum', 'adam', 'adam')`（动量的 key 写成 adam）：`1 failed`
52. `mant, e = f'{x:.1e}'.split('e')` 改成 `mant, e = f'{x:.2e}'.split('e')`（三位有效数字）：`2 failed`
53. `    return mant if e == 0 else` 改成 `    return mant if e == 99 else`（10⁰ 也写出来）：`1 failed`
54. `if not (_num(x) and x >= 0 and math.isfinite(x)):` 改成 `if not (_num(x) and x > 0 and math.isfinite(x)):`（0 不放过）：`1 failed`
55. `for t in range(1, STEPS + 1):` 改成 `for t in range(1, STEPS):`（只走 49 步）：`2 failed`

前九条是 brief 点名的几种错（$\beta_1$、$\beta_2$ 接反，$\epsilon$ 在开方里面或加在修正以前，步数从 0 数，$v$ 用 $|g|$，Nesterov 被丢掉，缓冲写成 $\beta b + (1-\beta)g$，学习率乘进缓冲），然后是动量和 Adam 的其他写法、默认值、守卫的两侧、`_js` 的每一支和图的读数。第 46 条是等价的变异：`test_no_readout_sits_near_a_rounding_midpoint_and_no_loss_ratio_near_the_1_percent_line` 核对了没有哪个设定的哪一步正好是 1%，所以「低于 1%」写成 `<` 还是 `<=` 读数一样。用 CI 版本的 venv（`/private/tmp/p8d-t215/bin/python -m pytest solutions/optimization/test_adam.py -o addopts= -q`）跑，每一条失败的个数都一样（规划时两个 Python 都跑过）。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/sgd-momentum-adam.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'optimization/sgd-momentum-adam/';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const SLIDERS = ['方法', 'κ', '学习率 η', '偏差修正'] as const;
const LINES = {
  momentum: 'return theta - lr * d, b',
  adam: 'return theta - lr * m_hat / (np.sqrt(v_hat) + eps), m, v',
  bias: 'm_hat, v_hat = m / (1 - beta1**t), v / (1 - beta2**t)',
} as const;
const NB = '\u00a0';
const sci = (m: string, e: string) => `${m}${NB}×${NB}10${e}`;
const step = (n: number) => `第${NB}${n}${NB}步`;

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, name: string) => fig.getByRole('slider', { name, exact: true });
const READS = ['ratio', 'first', 'sgd', 'dx', 'dy'] as const;
const reads = (fig: Locator) => Promise.all(READS.map((k) => fig.locator(`[data-v="${k}"]`).textContent()));

/** 滑块先到最左边，再往右走 n 档 */
async function to(fig: Locator, name: string, n: number) {
  await slider(fig, name).press('Home');
  for (let i = 0; i < n; i++) await slider(fig, name).press('ArrowRight');
}

test('every slider track is wider than 100px and every name is one line; the method, κ, η and the bias switch move the path and the readouts', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.opx');
  // 名字写短（D190 以后放不下会换行）：每个滑块的轨道都要比 100 像素宽，名字只占一行（一行约 23px）
  for (const name of SLIDERS) {
    expect((await slider(fig, name).boundingBox())!.width, name).toBeGreaterThan(100);
    expect((await fig.locator('.viz-slider__label span', { hasText: new RegExp(`^${name}$`) }).boundingBox())!.height, name).toBeLessThan(30);
  }
  // 初值：SGD、κ = 100、η = 0.19、修正开
  for (const [name, v] of [['方法', 'SGD'], ['κ', '100'], ['学习率 η', '0.19'], ['偏差修正', '开']] as const) await expect(slider(fig, name), name).toHaveAttribute('aria-valuetext', v);
  for (const [a, v] of [['data-method', '0'], ['data-kappa', '100'], ['data-eta', '0.19'], ['data-bc', '0']] as const) await expect(box, a).toHaveAttribute(a, v);
  expect(await reads(fig)).toEqual([sci('5.7', '⁻³'), step(37), sci('5.7', '⁻³'), '0.019', '0.950']);
  await expect(fig.locator('.opx__first')).toHaveCount(0);
  const solid = () => fig.locator('.opx__curve polyline.opx__loss').getAttribute('points');
  const dashed = () => fig.locator('polyline.opx__loss--ref').getAttribute('points');
  expect(await solid()).toBe(await dashed());
  // 方法的三档：动量、Adam（第 1 步那一段只在 Adam 时有）
  await slider(fig, '方法').press('ArrowRight');
  await expect(slider(fig, '方法')).toHaveAttribute('aria-valuetext', '动量');
  await expect(box).toHaveAttribute('data-method', '1');
  expect(await reads(fig)).toEqual([sci('5.2', '⁻³'), step(43), sci('5.7', '⁻³'), '0.019', '0.950']);
  expect(await solid()).not.toBe(await dashed());
  await slider(fig, '方法').press('End');
  await expect(slider(fig, '方法')).toHaveAttribute('aria-valuetext', 'Adam');
  expect(await reads(fig)).toEqual([sci('3.2', '⁻³'), step(11), sci('5.7', '⁻³'), '0.190', '0.190']);
  await expect(fig.locator('.opx__first')).toHaveCount(1);
  await expect(fig.locator('[data-hl="bias"]')).toHaveCount(2);
  // 偏差修正的两端：关掉时第 1 步是 3.16 倍
  await slider(fig, '偏差修正').press('End');
  await expect(slider(fig, '偏差修正')).toHaveAttribute('aria-valuetext', '关');
  await expect(box).toHaveAttribute('data-bc', '1');
  expect(await reads(fig)).toEqual([sci('1.0', '⁻³'), step(24), sci('5.7', '⁻³'), '0.601', '0.601']);
  await expect(fig.locator('.opx__row-read[data-hl="bias"]')).toContainText('（都是 η 的 3.16 倍）');
  await slider(fig, '偏差修正').press('Home');
  await expect(fig.locator('.opx__row-read[data-hl="bias"]')).toContainText('（都是 η 的 1.00 倍）');
  // η 的两端和对比题用到的 0.05：Adam 在 κ 的两端轨迹一样
  await to(fig, '学习率 η', 2);
  await expect(slider(fig, '学习率 η')).toHaveAttribute('aria-valuetext', '0.05');
  expect(await reads(fig)).toEqual([sci('7.8', '⁻⁵'), step(11), sci('2.3', '⁻²'), '0.050', '0.050']);
  const path = () => fig.locator('polyline.opx__path').getAttribute('points');
  const at100 = await path();
  await slider(fig, 'κ').press('Home');
  await expect(slider(fig, 'κ')).toHaveAttribute('aria-valuetext', '1');
  await expect(box).toHaveAttribute('data-kappa', '1');
  expect(await path()).toBe(at100);
  expect(await reads(fig)).toEqual([sci('1.2', '⁻³'), step(24), sci('7.9', '⁻³¹'), '0.050', '0.050']);
  await slider(fig, 'κ').press('End');
  await slider(fig, '方法').press('Home');
  await expect(fig.locator('[data-v="first"]')).toHaveText('50 步内都没有');
  await expect(fig.locator('.opx__row-read[data-hl="momentum"]')).toHaveText(`SGD：50 步后 loss 是起点的 ${sci('2.3', '⁻²')}，50 步内都没有低于 1%`);
  await slider(fig, '方法').press('ArrowRight');
  expect(await reads(fig)).toEqual([sci('4.8', '⁻³'), step(23), sci('2.3', '⁻²'), '0.005', '0.250']);
  await slider(fig, '学习率 η').press('Home');
  await expect(slider(fig, '学习率 η')).toHaveAttribute('aria-valuetext', '0.01');
  await slider(fig, '学习率 η').press('End');
  await expect(slider(fig, '学习率 η')).toHaveAttribute('aria-valuetext', '0.19');
  expect(errors).toEqual([]);
});

/** 指着一条折线：折线的包围盒不贴着线，所以按坐标点在第 n 个点上 */
async function pointAtLine(page: Page, hit: Locator, n: number, mobile: boolean) {
  await hit.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  const xy = await hit.evaluate((el, i) => {
    const m = (el as SVGGraphicsElement).getScreenCTM()!;
    let p: { x: number; y: number };
    if (el instanceof SVGPolylineElement) p = el.points.getItem(i);
    else {
      const l = el as SVGLineElement;
      p = { x: (l.x1.baseVal.value + l.x2.baseVal.value) / 2, y: (l.y1.baseVal.value + l.y2.baseVal.value) / 2 };
    }
    return { x: m.a * p.x + m.c * p.y + m.e, y: m.b * p.x + m.d * p.y + m.f };
  }, n);
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy)).toBe('opx__hitline');
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}

test('each linked line lights its part of the figure, and pointing at the figure lights the line', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  /** 每个 key 在图里挂了几个元素（method 是「方法」的档）：轨迹一组、loss 曲线一组和第一行读数；bias 是第 1 步那一段和第三行读数；最后一项是图例的透明度 */
  const CASES = [
    ['momentum', 0, 3, '1'],
    ['adam', 2, 3, '1'],
    ['bias', 2, 2, '0.25'],
    ['momentum', 2, 0, '0.25'],
    ['bias', 0, 0, '0.25'],
  ] as const;
  for (const [key, method, n, legend] of CASES) {
    const fig = await open(page);
    await to(fig, '方法', method);
    await expect(fig.locator('.opx__key'), key).toHaveCSS('opacity', '1');
    const line = page.locator(`${CODE} .ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(fig.locator('[data-hl-on]'), `${key} ${method}`).toHaveCount(n);
    await expect(page.locator('[data-hl-on]'), `${key} ${method}`).toHaveCount(n + 1);
    // 图例没有 key：讲的是轨迹和 loss 曲线，它们点亮时不变淡，别的点亮时变淡
    await expect(fig.locator('.opx__key'), `${key} ${method}`).toHaveCSS('opacity', legend);
  }
  const fig = await open(page);
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  // 指着轨迹（第 30 个点）、loss 曲线（第 20 个点）和第一行读数，亮的是当前方法的 return。
  // 触屏上再点一次同一个 key 会取消，所以相邻两次指的 key 都不一样
  await pointAtLine(page, fig.locator('.opx__walk polyline.opx__hitline'), 30, mobile);
  await expect(lit).toContainText(LINES.momentum);
  await expect(page.locator('[data-hl-on]')).toHaveCount(4);
  await slider(fig, '方法').press('End');
  await pointAtLine(page, fig.locator('.opx__curve polyline.opx__hitline'), 20, mobile);
  await expect(lit).toContainText(LINES.adam);
  // 第 1 步那一段：指着它的中点，亮的是偏差修正那一行
  await pointAtLine(page, fig.locator('.opx__first line.opx__hitline'), 0, mobile);
  await expect(lit).toContainText(LINES.bias);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  await pointAtLine(page, fig.locator('.opx__walk polyline.opx__hitline'), 30, mobile);
  await expect(lit).toContainText(LINES.adam);
  await slider(fig, '方法').press('Home');
  await point(fig.locator('.opx__row-read[data-hl="momentum"]'), mobile);
  await expect(lit).toContainText(LINES.momentum);
  await point(page.locator(`${CODE} .ac__ln[data-hl="adam"] span`).first(), mobile);
  await expect(lit).toContainText(LINES.adam);
  await pointAtLine(page, fig.locator('.opx__curve polyline.opx__hitline'), 20, mobile);
  await expect(lit).toContainText(LINES.momentum);
  await expect(lit).toHaveCount(1);
  // 框、等高线、十字、网格、线、圆点、图例和字都不接指针（第 1 步那一段只在 Adam 时有）
  await slider(fig, '方法').press('End');
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  for (const sel of ['rect.opx__frame', 'ellipse.opx__contour', 'line.opx__min', 'line.opx__grid', 'polyline.opx__path', 'polyline.opx__loss', 'line.opx__step1', 'circle.opx__end', 'circle.opx__start', 'line.opx__swatch', 'text.opx__name', 'text.opx__title', 'text.opx__tick', 'text.opx__ytick'])
    expect(await pe(fig.locator(sel).first()), sel).toBe('none');
});

test('the code is the 手撕 of the page, the page has six questions, and the compare question reads the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/optimization/adam.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def sgd_momentum_step(theta, g, buf, lr, beta, nesterov=False):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前 sgd_momentum_step 的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(0);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  // 1280 下一行放不下，签名拆成两行
  await expect(code).toContainText('def adam_step(theta, g, m, v, t, lr, beta1=0.9, beta2=0.999, eps=1e-8,');
  await expect(code).toContainText('bias_correction=True):');
  for (const t of ['def figure_readouts', 'def figure_path', 'def _check_lr', 'def _js']) await expect(code, t).not.toContainText(t);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  for (const [type, n] of [['概念', 2], ['计算', 1], ['对比', 1], ['开放', 1], ['手撕', 1]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  const cmp = page.locator('#interview .qi[data-qid="sgdadam-compare"]');
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  const body = cmp.locator('.answer__body');
  await expect(body).toContainText('在图上看。');
  for (const s of ['第 37 步才低于 1%', '第 43 步，反而更晚', '第 11 步', '一直没有低于 1%', '动量第 23 步低于 1%', '各走 0.050', '时 SGD 反而远好过 Adam，50 步后是']) await expect(body, s).toContainText(s);
  const calc = page.locator('#interview .qi[data-qid="sgdadam-calc"]');
  for (const s of ['13.5 步', '69.0 步', '692.8 步', '0.990', '0.091']) await expect(calc, s).toContainText(s);
  const bias = page.locator('#interview .qi[data-qid="sgdadam-bias"]');
  for (const s of ['3.16 倍', '0.447 倍', '约 6.57', '1.258 倍']) await expect(bias, s).toContainText(s);
  await expect(page.locator('#interview .qi[data-qid="sgdadam-momentum"]')).toContainText('缩到 1% 只要约 23 步');
  await expect(page.locator('#interview .qi[data-qid="sgdadam-why-adam"]')).toContainText('见「ZeRO-1/2/3 与 FSDP」那一页。');
  await expect(page.locator('#interview .qi[data-qid="sgdadam-calc"]')).toContainText('见「训练稳定性：loss spike、z-loss 与输出 logit 发散」那一页。');
  const article = page.locator('.prose');
  await expect(article).toContainText('怎样取，见「训练稳定性：loss spike、z-loss 与输出 logit 发散」那一页。');
  await expect(article).toContainText('梯度裁剪最早怎样提出，见「MLP 反向传播」那一页。');
  await expect(article).toContainText('再把「偏差修正」关掉，加粗的第一步变成原来的 3.16 倍长。');
  // 速览的三个数
  await expect(page.locator('#overview .stat__v')).toHaveText(['3.16', '692.8', '2.3%']);
  // 2026 年 6 月以后的论文只在答案里，速览、正文和图里都没有
  for (const id of ['2609.30957', '2609.37535']) {
    await expect(article, id).not.toContainText(id);
    await expect(page.locator('#overview'), id).not.toContainText(id);
    await expect(page.locator(FIG), id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
});

test('the path and the solid curve take the accent, the dashed SGD curve and the contours the muted colour of the legend, and pointing at a group lights it in --link-hl, shades its readout row and dims the legend only for the first step, in both themes', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color' | 'strokeWidth') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const CLEAR = 'rgba(0, 0, 0, 0)';
  for (const scheme of ['dark', 'light'] as const) {
    // 主题在加载时定，所以换了配色要重新打开页面
    await page.emulateMedia({ colorScheme: scheme });
    const fig = await open(page);
    await slider(fig, '方法').press('End');
    const accent = await tokenColor(page, '--accent');
    const muted = await tokenColor(page, '--viz-muted');
    const text = await tokenColor(page, '--text');
    const hl = await tokenColor(page, '--link-hl');
    expect(hl).not.toBe(accent);
    const path = fig.locator('polyline.opx__path:not(.opx__swatch)');
    const curve = fig.locator('.opx__curve polyline.opx__loss');
    const dashed = fig.locator('polyline.opx__loss--ref');
    const step1 = fig.locator('line.opx__step1');
    expect(await style(path, 'stroke'), scheme).toBe(accent);
    expect(await style(curve, 'stroke'), scheme).toBe(accent);
    expect(await style(dashed, 'stroke'), scheme).toBe(muted);
    await expect(dashed, scheme).toHaveCSS('stroke-dasharray', '4px, 3px');
    expect(await style(fig.locator('ellipse.opx__contour').first(), 'stroke'), scheme).toBe(muted);
    expect(await style(fig.locator('line.opx__min').first(), 'stroke'), scheme).toBe(text);
    expect(await style(step1, 'stroke'), scheme).toBe(text);
    await expect(step1, scheme).toHaveCSS('stroke-width', '3px');
    expect(await style(fig.locator('circle.opx__end'), 'fill'), scheme).toBe(accent);
    // 图例的实线、虚线和十字和图里的一样，字也是对的那一个的
    const sw = fig.locator('.opx__key line.opx__swatch');
    expect(await sw.evaluateAll((els) => els.map((el) => getComputedStyle(el).stroke)), scheme).toEqual([accent, muted, text, text]);
    expect(await sw.evaluateAll((els) => els.map((el) => getComputedStyle(el).strokeDasharray)), scheme).toEqual(['none', '4px, 3px', 'none', 'none']);
    await expect(fig.locator('.opx__key text')).toHaveText(['当前方法', 'SGD（同样的 κ、η）', '起点', '最低点']);
    expect(await style(fig.locator('.opx__key circle.opx__swatch'), 'fill'), scheme).toBe(await style(fig.locator('circle.opx__start:not(.opx__swatch)'), 'fill'));
    expect(await style(fig.locator('[data-v="ratio"]'), 'color'), scheme).toBe(accent);
    const row = (key: string) => fig.locator(`.opx__row-read[data-hl="${key}"]`);
    await expect(row('adam'), scheme).toHaveCSS('background-color', CLEAR);
    // 真的用指针指着轨迹：轨迹和 loss 实线变成 2.5px 的 --link-hl，终点填 --link-hl、描 1px 的 --text，透明的粗线 12px、只在描边上接指针，
    // 第一行读数有底色、第三行没有，虚线不变，讲轨迹的图例不变淡
    const hitline = fig.locator('.opx__walk polyline.opx__hitline');
    await pointAtLine(page, hitline, 30, mobile);
    await expect(fig.locator('.opx__walk'), scheme).toHaveAttribute('data-hl-on', '');
    await expect(path, scheme).toHaveCSS('stroke', hl);
    await expect(path, scheme).toHaveCSS('stroke-width', '2.5px');
    await expect(curve, scheme).toHaveCSS('stroke', hl);
    await expect(fig.locator('circle.opx__end'), scheme).toHaveCSS('fill', hl);
    await expect(fig.locator('circle.opx__end'), scheme).toHaveCSS('stroke', text);
    expect(await style(dashed, 'stroke'), scheme).toBe(muted);
    await expect(hitline, scheme).toHaveCSS('stroke', CLEAR);
    await expect(hitline, scheme).toHaveCSS('stroke-width', '12px');
    await expect(hitline, scheme).toHaveCSS('pointer-events', 'stroke');
    await expect(row('adam'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(row('bias'), scheme).toHaveCSS('background-color', CLEAR);
    await expect(fig.locator('.opx__key'), scheme).toHaveCSS('opacity', '1');
    // 指着第 1 步那一段：它变成 4px 的 --link-hl，轨迹不亮，第三行读数有底色，图例变淡
    await pointAtLine(page, fig.locator('.opx__first line.opx__hitline'), 0, mobile);
    await expect(fig.locator('.opx__first'), scheme).toHaveAttribute('data-hl-on', '');
    await expect(step1, scheme).toHaveCSS('stroke', hl);
    await expect(step1, scheme).toHaveCSS('stroke-width', '4px');
    expect(await style(path, 'stroke'), scheme).toBe(accent);
    await expect(row('bias'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(row('adam'), scheme).toHaveCSS('background-color', CLEAR);
    await expect(fig.locator('.opx__key'), scheme).toHaveCSS('opacity', '0.25');
  }
});

/** 出了画板的字、压在一起的字 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.opx svg').evaluate((svg: SVGSVGElement) => {
    const vb = svg.viewBox.baseVal;
    const out: string[] = [];
    const texts = [...svg.querySelectorAll<SVGTextElement>('text')];
    for (const t of texts) {
      const b = t.getBBox();
      if (b.x < vb.x + 1.5 || b.y < vb.y + 0.5 || b.x + b.width > vb.x + vb.width - 1.5 || b.y + b.height > vb.y + vb.height - 0.5) out.push(`画板：${t.textContent}`);
    }
    const boxes = texts.map((t) => [t.textContent, t.getBBox()] as const);
    for (const [i, [na, a]] of boxes.entries())
      for (const [nb, b] of boxes.slice(i + 1))
        if (a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height) out.push(`${na} 压住 ${nb}`);
    return out;
  });
}

test('the figure fits, the axes carry their labels, and no label leaves the board or covers another at any method, κ or η', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  await expect(fig.locator('text.opx__ytick')).toHaveText(['0.5', '0', '−0.5', '1', '1%', '10⁻⁴', '10⁻⁸']);
  await expect(fig.locator('text.opx__tick')).toHaveText(['−1', '0', '1', '0', '25', '50', '步数']);
  await expect(fig.locator('text.opx__title')).toHaveText(['轨迹（x 平、y 陡）', 'loss ÷ 起点的 loss']);
  for (const m of [0, 2]) {
    await to(fig, '方法', m);
    for (const [k, e] of [[0, 0], [6, 5], [3, 2]]) {
      await to(fig, 'κ', k);
      await to(fig, '学习率 η', e);
      expect(await stray(fig), `method ${m} κ ${k} η ${e}`).toEqual([]);
    }
  }
  await expectFiguresFit(page);
});

test('training-stability and mlp-backprop list it as related both ways and point here, the glossary sends SGD here, and it opens the optimization module', async ({ page }) => {
  const TITLE = '「SGD、动量与 Adam：偏差修正、ε 与 β₂」那一页';
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['training-stability', 'mlp-backprop']);
  await expect(page.locator('#gl-sgd')).toHaveCount(1);
  await expect(page.locator('#gl-sgd .gl-pop__link')).toHaveCount(0); // 当前页就是详解
  const CASES = [
    ['pretraining/training-stability/', '#interview', `更新式和偏差修正的推导见${TITLE}。`],
    ['coding/mlp-backprop/', '#interview', `裁剪在优化器步里的位置、它和 Adam 的关系见${TITLE}。`],
  ] as const;
  for (const [p, where, text] of CASES) {
    await page.goto(p);
    await expect(page.locator('#related a[href$="optimization/sgd-momentum-adam/"]'), p).toHaveCount(1);
    await expect(page.locator(where), p).toContainText(text);
  }
  await expect(page.locator('#gl-sgd .gl-pop__link')).toHaveAttribute('href', /\/optimization\/sgd-momentum-adam\/$/);
  await page.goto('optimization/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids[0]).toBe('sgd-momentum-adam');
  await expect(page.locator('article[data-topic="sgd-momentum-adam"]')).toContainText('6 道面试题 · 含手撕');
  await page.goto('./');
  await expect(page.locator('a[data-module="optimization"]')).toHaveAttribute('href', /optimization\/$/);
});
```

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/sgd-momentum-adam.spec.ts`
Expected：`127 page(s) built`；`12 failed`（6 个测试 × 2 个项目，页面还不存在）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/optimization/sgd-momentum-adam.mdx`（`updated` 换成实施当天）：

````markdown
---
title: SGD、动量与 Adam：偏差修正、ε 与 β₂
module: optimization
order: 1
summary: 二次函数上，SGD 的学习率被最陡的方向限住，最平的方向每步只走一小步，条件数越大越慢；动量把过去的梯度累加起来，在平的方向上越走越快。Adam 给每个坐标除以梯度平方的指数移动平均的平方根，每步大约走学习率那么远，和这个坐标的曲率、梯度的尺度都无关。两个移动平均从 0 起步，所以要做偏差修正；ε 加在开方之后，梯度比 ε 小得多时 Adam 退化成学习率很大的 SGD。
keyPoints:
  - 'Adam（1412.6980 v9 算法 1，论文把学习率记作 $\alpha$）：$m_t = \beta_1 m_{t-1} + (1-\beta_1)g_t$，$v_t = \beta_2 v_{t-1} + (1-\beta_2)g_t^2$，$\hat m_t$、$\hat v_t$ 各除以 $1-\beta_1^t$、$1-\beta_2^t$，$\theta_t = \theta_{t-1} - \eta\,\hat m_t/(\sqrt{\hat v_t}+\epsilon)$，$\epsilon$ 在开方之外、也在修正之后。论文说对它测过的问题，好的默认值是 $\eta = 0.001$、$\beta_1 = 0.9$、$\beta_2 = 0.999$、$\epsilon = 10^{-8}$，`torch.optim.Adam`（2.12.0、2.15.0）的默认和写法一样。'
  - '偏差修正：$m_0 = 0$ 时 $m_t = (1-\beta_1)\sum_{i\le t}\beta_1^{t-i}g_i$，梯度平稳时 $\mathbb E[m_t] = (1-\beta_1^t)\,\mathbb E[g]$（1412.6980 §3 对 $v_t$ 推的是同一个式子）。修正后第一步正好是 $\eta g_1/(|g_1|+\epsilon)$；不修正时是它的 $(1-\beta_1)/\sqrt{1-\beta_2}$ 倍，默认参数下约 3.16，$\beta_2 = 0.95$ 时只有 0.447（本页算的）。'
  - '动量的两种写法：`torch.optim.SGD` 是 $b_t = \beta b_{t-1} + g_t$、$\theta \leftarrow \theta - \eta b_t$，梯度不变时一步走 $\eta/(1-\beta)$；指数移动平均 $m_t = \beta m_{t-1} + (1-\beta)g_t$ 一步走 $\eta$，学习率取 $\eta/(1-\beta)$ 时两者的轨迹一样。二次函数上梯度下降要 $\eta < 2/h_{\max}$，最平的方向每步只缩到 $1 - \eta h_{\min}$。'
  - '$\epsilon$ 的两头：梯度一直是 $g$ 时每步走 $\eta|g|/(|g|+\epsilon)$，$|g| \gg \epsilon$ 时约是 $\eta$、接近符号更新，$|g| \ll \epsilon$ 时约是 $(\eta/\epsilon)|g|$、成了学习率 $\eta/\epsilon$ 的 SGD。$\beta_2$ 的半衰期 $\ln 2/(-\ln\beta_2)$ 在 0.95 时是 13.5 步、0.999 时是 692.8 步。'
  - '为什么 Transformer 上 Adam 比 SGD 好：2402.16788 v4 说各参数块的 Hessian 谱差别很大、SGD 只有一个学习率；1912.03194 v2 说重尾的梯度噪声是「一个原因」；2605.17787 v2 说差距的「很大一部分」来自 SGD 撑不住 Adam 那样大的有效学习率，加两种裁剪以后，7B 的 `LLaMA` 在 `C4` 上验证 loss 和 Adam 只差约 2.3%。'
stats:
  - { value: "3.16", label: "β₁ = 0.9、β₂ = 0.999 时不做偏差修正的第一步是修正后的几倍，(1 − β₁)/√(1 − β₂)" }
  - { value: "692.8", label: "β₂ = 0.999 时二阶矩的半衰期（步）；β₂ = 0.95 时是 13.5" }
  - { value: "2.3%", label: "7B 的 LLaMA 在 C4 上，加了裁剪、学习率 300 的 SGD 的验证 loss 比 Adam 相对高出多少（2605.17787 v2 表 1）" }
questions:
  - id: sgdadam-momentum
    type: 概念
    q: SGD 在病态的二次函数上为什么慢？动量怎样帮忙？`torch` 的动量写法和指数移动平均的写法怎样换算？
    a: |
      - **梯度下降在二次函数上。** 设 $f(\theta) = \tfrac12\sum_i h_i\theta_i^2$，第 $i$ 个坐标的梯度是 $h_i\theta_i$，一步以后 $\theta_i \leftarrow (1-\eta h_i)\theta_i$。每个方向都不发散要 $|1-\eta h_i| < 1$，也就是 $\eta < 2/h_{\max}$；最平的方向每步只缩到 $1-\eta h_{\min}$。两头一起照顾时最好的是 $\eta = 2/(h_{\max}+h_{\min})$，每步缩到 $(\kappa-1)/(\kappa+1)$，$\kappa = 100$ 时是 0.980，把最平的方向缩到 1% 要约 230 步。条件数越大，学习率越被陡的方向限住，平的方向越走不动。这是全批量的梯度下降，mini-batch 的 SGD 还要加上噪声。
      - **动量。** `torch.optim.SGD` 的写法是 $b_t = \beta b_{t-1} + g_t$、$\theta \leftarrow \theta - \eta b_t$（第一步 $b_1 = g_1$）。梯度在一个方向上一直同号时 $b_t$ 越积越大，梯度不变时一步走 $\eta/(1-\beta)$，$\beta = 0.9$ 时是 $10\eta$；在陡的方向上梯度来回变号，累加时互相抵消。把它写成 $\theta_{t+1} = \theta_t - \eta g_t + \beta(\theta_t - \theta_{t-1})$ 就是 heavy-ball 动量。在二次函数上取 $\eta = 4/(\sqrt{h_{\max}}+\sqrt{h_{\min}})^2$、$\beta = \big((\sqrt\kappa-1)/(\sqrt\kappa+1)\big)^2$ 时每步缩到 $(\sqrt\kappa-1)/(\sqrt\kappa+1)$，$\kappa = 100$ 时是 $9/11 \approx 0.818$，缩到 1% 只要约 23 步（本页用迭代矩阵的特征值核对过）。
      - **两种写法怎样换算。** 指数移动平均的写法是 $m_t = \beta m_{t-1} + (1-\beta)g_t$、$\theta \leftarrow \theta - \eta' m_t$，Adam 的 $\beta_1$ 就是这样用的。从 $m_0 = 0$ 起，$m_t = (1-\beta)b_t$，所以 $\eta' = \eta/(1-\beta)$ 时两种写法走出同一条轨迹；照搬学习率而换了写法，步长就变成原来的 $1-\beta$ 或 $1/(1-\beta)$ 倍。`torch.optim.SGD` 的 `dampening` 取 $\beta$ 时，以后各步按指数移动平均累加，可第一步的缓冲仍是整个 $g_1$（`torch` 2.12.0 和 2.15.0 的 `sgd.py` 第一步直接拷贝梯度），和从 0 起步的平均差一个 $1-\beta$。
      - **追问：动量加速，是因为累加了梯度，还是因为能用更大的学习率？** 2026 年的 2609.30957（7 位作者，只看了摘要）：摘要说，它在河谷（river-valley）型的 loss 地形上做理论分析，动量稳住了普通梯度下降承受不了的大学习率，又不会偏离河道太远，大学习率反过来让它沿着河走得更快。摘要说，河道很平、转得很慢时，动量本身对沿河的速度没有直接的贡献，主要的加速来自能用的学习率更大。摘要没有提实验，也没有提模型的规模。
  - id: sgdadam-bias
    type: 概念
    q: 推导 Adam 的偏差修正：$m_0 = 0$ 时 $m_t$ 的期望等于什么？不修正时第一步是修正后的几倍？$\epsilon$ 放在哪里？
    a: |
      - **展开。** $m_t = \beta_1 m_{t-1} + (1-\beta_1)g_t$ 从 $m_0 = 0$ 展开是 $m_t = (1-\beta_1)\sum_{i=1}^{t}\beta_1^{t-i}g_i$。梯度的期望不随时间变时，

        $$
        \mathbb E[m_t] = (1-\beta_1^t)\,\mathbb E[g]
        $$

        $v_t$ 同理，$\mathbb E[v_t] = (1-\beta_2^t)\,\mathbb E[g^2]$（1412.6980 v9 §3 的式 (1) 到 (4)；二阶矩不平稳时多一项 $\zeta$，论文说可以让它很小）。所以 $\hat m_t = m_t/(1-\beta_1^t)$、$\hat v_t = v_t/(1-\beta_2^t)$ 才是没有偏的估计。$\beta_2 = 0.999$ 时 $1-\beta_2^t$ 在第 10 步还不到 0.01，第 693 步才到一半，约 3000 步才到 0.95。
      - **第一步。** $t = 1$ 时 $m_1 = (1-\beta_1)g_1$、$v_1 = (1-\beta_2)g_1^2$。修正后 $\hat m_1 = g_1$、$\hat v_1 = g_1^2$，每个坐标走 $\eta g_1/(|g_1|+\epsilon)$，约是 $\eta\operatorname{sign}(g_1)$。不修正时（$\epsilon$ 忽略不计）是

        $$
        \frac{1-\beta_1}{\sqrt{1-\beta_2}}\;\eta\operatorname{sign}(g_1)
        $$

        默认的 $\beta_1 = 0.9$、$\beta_2 = 0.999$ 下是修正后的 $0.1/0.0316 \approx 3.16$ 倍；LLM 预训练常用的 $\beta_2 = 0.95$（2309.14322 的默认设置就是它）下是 $0.1/0.224 \approx 0.447$ 倍，反而更小（本页算的）。梯度平稳时，不修正的步一直是修正后的 $(1-\beta_1^t)/\sqrt{1-\beta_2^t}$ 倍，默认参数下第 12 步前后最大（约 6.57），第 1000 步还是 1.258 倍。
      - **3.16 也是论文里的一个上界。** 1412.6980 v9 §2.1 说，$\epsilon = 0$ 时修正后的步长在 $1-\beta_1 > \sqrt{1-\beta_2}$ 时不超过 $\eta(1-\beta_1)/\sqrt{1-\beta_2}$，否则不超过 $\eta$；前一种只在最稀疏的情形碰到（梯度只在当前这一步不是 0），一般的情形步长约是 $\eta$，论文把这叫作当前参数周围的「信赖域」。§5 说 $\beta_2$ 接近 1 时（稀疏梯度需要这样取）不修正偏差会让步长很大、常常发散；§6.4 在变分自编码器上比较（图 4），$\beta_2$ 接近 1 又不修正时训练不稳定，开头几个 epoch 尤其明显。
      - **$\epsilon$ 放在哪里。** 算法 1 是 $\hat m_t/(\sqrt{\hat v_t}+\epsilon)$，先修正、开方，再加 $\epsilon$。`torch.optim.Adam`（2.12.0、2.15.0 的 `_single_tensor_adam`）也是这样：分母是 $\sqrt{v_t}/\sqrt{1-\beta_2^t} + \epsilon$，再把 $m_t$ 乘上 $\eta/(1-\beta_1^t)$。论文 §2 另给了一种省计算的次序，$\alpha_t = \alpha\sqrt{1-\beta_2^t}/(1-\beta_1^t)$、$\theta_t = \theta_{t-1} - \alpha_t m_t/(\sqrt{v_t}+\hat\epsilon)$，没有说 $\hat\epsilon$ 是什么；按式子推，它和算法 1 只在 $\hat\epsilon = \epsilon\sqrt{1-\beta_2^t}$ 时相等，$\hat\epsilon$ 取常数时前几步略有不同（这一步是本页推的）。把 $\epsilon$ 放进根号里（$\sqrt{\hat v_t + \epsilon}$）是另一种算法，梯度小的坐标步长差得很多。
      - **修正了期望，没有修正方差。** RAdam（1908.03265）v4 的摘要说，自适应学习率在训练早期的方差大得有问题，它认为 warmup 起的作用是降低这个方差（摘要称这是它的假设，给了实验和理论上的证据），再给 Adam 加一项来修正这个方差。
  - id: sgdadam-calc
    type: 计算
    q: $\beta_2 = 0.95$ 和 $0.999$ 时 $v_t$ 大约记得多少步、半衰期是多少？$\epsilon = 10^{-8}$ 时，一个坐标的梯度一直是 $10^{-6}$ 或 $10^{-9}$，Adam 每步走多远？
    a: |
      - **记忆长度。** $k$ 步以前那个 $g^2$ 在 $v_t$ 里的权重是 $(1-\beta_2)\beta_2^k$，加起来是 1，平均落后 $\beta_2/(1-\beta_2)$ 步。常说的「记得最近 $1/(1-\beta_2)$ 步」指的就是它，$\beta_2 = 0.95$ 时约 20 步，$0.999$ 时约 1000 步。
      - **半衰期。** 权重降到一半要 $\ln 2/(-\ln\beta_2)$ 步，$\beta_2 = 0.95$ 是 13.5 步，$0.99$ 是 69.0 步，$0.999$ 是 692.8 步。$\beta_2 = 0.999$ 时一次很大的梯度要过约 693 步，它在 $v_t$ 里的权重才减半；梯度突然变小以后，$\sqrt{v_t}$ 也要这么久才跟着变小。
      - **$\epsilon$ 的两头。** 梯度一直是 $g$ 时，修正后 $\hat m_t = g$、$\hat v_t = g^2$（正好相等，不只是期望），每步走 $\eta|g|/(|g|+\epsilon)$。$|g| = 10^{-6}$ 时是 $10^{-6}/(1.01\times10^{-6}) \approx 0.990$ 乘上 $\eta$，和梯度的大小几乎无关。$|g| = 10^{-9}$ 时是 $10^{-9}/(1.1\times10^{-8}) \approx 0.091$ 乘上 $\eta$；梯度再小下去，步长约是 $(\eta/\epsilon)|g|$，成了学习率 $\eta/\epsilon$ 的 SGD（$\eta = 10^{-3}$ 时是 $10^5$）。
      - **大模型上。** Wortsman 等（2309.14322）v2 §3.4 看到，模型越大、学习率越大，梯度的 RMS 越小，在他们试的最大规模和学习率上已经和默认的 $\epsilon = 10^{-8}$ 差不多，更新随之变小；4.8B 的模型在学习率 0.3 时把 $\epsilon$ 降到 $10^{-15}$ 后 loss 变好，升到 $10^{-6}$ 则出现不稳定。大模型的训练里 $\beta_2$、$\epsilon$ 和 loss spike 的关系，见「训练稳定性：loss spike、z-loss 与输出 logit 发散」那一页。
  - id: sgdadam-compare
    type: 对比
    q: 对照本页「图示」一节，SGD、动量和 Adam 在条件数很大的二次函数上各怎样走？为什么 Adam 的轨迹几乎不随 $\kappa$ 变？
    a: |
      - **SGD。** 学习率被陡的方向限住（这里 $h_y = 10$，要 $\eta < 0.2$），平的方向每步只缩到 $1 - 10\eta/\kappa$；$\eta$ 靠近 0.2 时陡的方向每步乘上 $1 - 10\eta$，接近 $-1$，来回跳。
      - **动量（$\beta = 0.9$）。** 平的方向上梯度一直同号，累加以后越走越快；陡的方向上来回变号、互相抵消，只要 $\eta h < 2(1+\beta) = 3.8$ 就不发散。可 $\beta$ 固定在 0.9 时，振荡的方向每步只缩到 $\sqrt{0.9} \approx 0.949$，学习率大了，陡的方向要振荡很久。
      - **Adam。** 每个坐标除以自己梯度大小的平均，修正后第一步两个坐标都正好走 $\eta$，之后每步也大约走 $\eta$，方向接近 $-\operatorname{sign}(g)$，不是沿着负梯度。平的方向和陡的方向走得一样快，所以条件数对它几乎没有影响。
      - **为什么不随 $\kappa$ 变。** 图里只有 $h_x = 10/\kappa$ 随 $\kappa$ 变。在同一个 $\theta$ 上把 $h_x$ 乘上 $c$，$x$ 方向的梯度也乘上 $c$，$m_x$ 和 $\sqrt{v_x}$ 都乘上 $c$，更新不变（$\epsilon$ 忽略不计）；从起点一步一步推下去，整条轨迹都一样。这只对和坐标轴对齐的曲率成立，把二次函数转 30°，逐坐标的缩放就对不上曲率的方向，轨迹会变（本页的测试核对过）。真实网络的曲率不是对角的，Adam 只照顾到对角的那一部分。
      - **在图上看。** 默认是 SGD、$\kappa = 100$、$\eta = 0.19$（离发散的 0.2 很近），50 步后 loss 是起点的 $5.7\times10^{-3}$，第 37 步才低于 1%。切到「动量」是 $5.2\times10^{-3}$、第 43 步，反而更晚；切到「Adam」是 $3.2\times10^{-3}$、第 11 步。把 $\eta$ 拖到 0.05，SGD 50 步只到 $2.3\times10^{-2}$、一直没有低于 1%，动量第 23 步低于 1%（50 步后 $4.8\times10^{-3}$），Adam 第 11 步（50 步后 $7.8\times10^{-5}$）。选 Adam、把 $\kappa$ 从 100 拖到 1，轨迹一动不动，第三行读数一直是 x、y 各走 0.050；loss 曲线会变，因为 loss 本身随 $h_x$ 变。$\kappa = 1$ 时 SGD 反而远好过 Adam，50 步后是 $7.9\times10^{-31}$（Adam 是 $1.2\times10^{-3}$），因为 $\eta = 0.05$ 时两个方向每步都乘 $1 - 10\eta = 0.5$。
      - **这是一个玩具。** 没有噪声、只有两维、曲率和坐标轴对齐。关掉偏差修正时这里有的设定反而更快（$\kappa = 100$、$\eta = 0.01$ 时 Adam 修正后 50 步是 $4.2\times10^{-2}$，不修正是 $3.7\times10^{-4}$），因为不修正的前几百步走得更远，在这个没有噪声的二次函数上正好是好事，不能拿来说明真实训练里该不该修正。
  - id: sgdadam-why-adam
    type: 开放
    q: 为什么训练 Transformer 一般用 Adam（AdamW），不用 SGD？
    a: |
      - **一种解释是曲率在参数块之间差别很大。** Zhang 等（2402.16788）v4 的摘要说，Transformer 各参数块的 Hessian 谱差别很大（他们叫 block heterogeneity），这时 SGD 不如 Adam；没有这种差别的问题上（他们查了 Transformer、卷积网络、MLP 和二次函数）SGD 可以和 Adam 一样好。摘要说他们初步的理论分析表明，SGD 不如 Adam 是因为所有块只用一个学习率，按坐标给学习率（Adam 的做法）可以缓解。本页「图示」一节的二次函数是这件事最简单的版本，$x$ 方向的曲率只有 $y$ 方向的 $1/\kappa$。
      - **一种解释是重尾的梯度噪声。** Zhang 等（1912.03194）v2 的摘要说，随机梯度的噪声是重尾分布，这是 SGD 在注意力模型上表现差的一个原因；梯度裁剪在对付这种噪声时起关键作用，他们据此提出按坐标自适应裁剪的 `ACClip`，在 `BERT` 的预训练和微调上效果更好。
      - **一种解释是有效学习率。** Glentis 等（2605.17787）v2 的摘要把差距的「很大一部分」归因于 SGD 撑不住和 Adam 的有效学习率相当的大学习率。摘要说，预训练里梯度的范数小、权重和梯度的范数之比大，batch 越大越明显，需要很大的有效学习率；输出层各个 token 类别的梯度大小很不均匀，训练中又常有很大的梯度尖峰，都限制了 SGD 能用的学习率。他们给 SGD 加了两种裁剪（按层裁剪更新的 RMS、输出层按 token 类别裁剪，论文叫 `SGD-LL`），学习率用到 100 到 300。正文的表 1 里，`LLaMA` 结构的 7B 模型在 `C4` 上训练 100B token（batch 是 1M token），验证 loss 是 Adam 2.21、SGD 3.48、加了裁剪的 SGD 2.26，相对差距从 57% 降到约 2.3%，没有完全消失。这里的 SGD 都带动量（$\beta = 0.9$），Adam 的 $\beta_2 = 0.95$。
      - **代价。** Adam 每个参数要多存 $m$、$v$ 两份状态，带动量的 SGD 只存一份缓冲。混合精度下每个参数的字节数怎样数，见「ZeRO-1/2/3 与 FSDP」那一页。
      - **追问：Adam 这类按坐标归一化的方法，对稀有 token 有什么副作用？** 2026 年的 2609.37535（1 位作者，只看了摘要）：摘要说，在 softmax 输出层里，一个稀有 token 大多数步只收到一个小的正的 logit 梯度，只在它是目标的那几步收到大得多的负梯度；SGD 把这些直接相加，Adam、RMSProp 和符号下降却给每次更新除以对它大小的滑动估计，而这个估计正好在这个 token 刚出现以后最大。摘要说，在 unigram 模型里，符号下降会以固定的期望速度压低每个出现在不到一半 minibatch 里的 token 的 logit。摘要说，对周期出现的 token，RMSProp 的不动点有闭式解，一个 token 连续两个或更多的 minibatch 不出现时，不管学习率是多少，它平衡时的概率都严格低于它在数据里的频率；同一个模型里 SGD 和 AMSGrad 的不动点没有偏。摘要说，它在 unigram 模型和一个按已知分布生成数据训练的小语言模型上检验了这些预测，摘要没有给模型的规模。
  - id: sgdadam-code
    type: 手撕
    q: 手撕：带动量的 SGD（含 Nesterov）和 Adam 的一步，和 `torch.optim.SGD`、`torch.optim.Adam` 一步一步对上。
    a: |
      - **代码。**

        ```python
        import numpy as np

        def sgd_momentum_step(theta, g, buf, lr, beta, nesterov=False):
            g = np.asarray(g, dtype=float)
            b = g.copy() if buf is None else beta * buf + g
            d = g + beta * b if nesterov else b
            return theta - lr * d, b

        def adam_step(theta, g, m, v, t, lr, beta1=0.9, beta2=0.999, eps=1e-8):
            m = beta1 * m + (1 - beta1) * g
            v = beta2 * v + (1 - beta2) * g * g
            m_hat = m / (1 - beta1**t)
            v_hat = v / (1 - beta2**t)
            return theta - lr * m_hat / (np.sqrt(v_hat) + eps), m, v
        ```

      - **要点。** 动量的缓冲不乘 $1-\beta$（`torch.optim.SGD` 默认 `dampening=0`），学习率乘在缓冲外面；Nesterov 按 $g + \beta b$ 走一步。Adam 的 $t$ 从 1 数（`torch` 先把步数加一再算），$\epsilon$ 加在修正和开方之后；$\beta_1$、$\beta_2$ 写反，$v$ 用 $|g|$ 而不是 $g^2$，只修正 $m$ 不修正 $v$，第一步就对不上。函数返回新的状态，不在原地改调用者的数组。
      - **怎样验证。** 在 CPU 上用 float64 的 `torch.optim.SGD`（含 `nesterov=True`）和 `torch.optim.Adam` 走 20 步，每步把同一个梯度放进 `p.grad`，每一步的参数都对上（误差在 $10^{-12}$ 以内，`torch` 的除法次序不同，最后几位会差）；第一步等于 $\eta g/(|g|+\epsilon)$；关掉修正时第一步是修正后的 $(1-\beta_1)/\sqrt{1-\beta_2}$ 倍；$\epsilon = 0$ 时所有梯度乘同一个常数，Adam 的轨迹不变；梯度不变时动量的步长趋向 $\eta/(1-\beta)$。
papers:
  - { title: "Adam: A Method for Stochastic Optimization", arxiv: "1412.6980", year: 2014 }
  - { title: "On the Variance of the Adaptive Learning Rate and Beyond", arxiv: "1908.03265", year: 2019 }
  - { title: "Why are Adaptive Methods Good for Attention Models?", arxiv: "1912.03194", year: 2019 }
  - { title: "Small-scale proxies for large-scale Transformer training instabilities", arxiv: "2309.14322", year: 2023 }
  - { title: "Why Transformers Need Adam: A Hessian Perspective", arxiv: "2402.16788", year: 2024 }
  - { title: "Revisiting the Adam-SGD Gap in LLM Pre-Training: The Role of Large Effective Learning Rates", arxiv: "2605.17787", year: 2026 }
  - { title: "Towards Understanding Momentum Acceleration in River-Valley Loss Landscape", arxiv: "2609.30957", year: 2026 }
  - { title: "Why Adaptive Optimizers Underestimate Rare Tokens", arxiv: "2609.37535", year: 2026 }
related: [training-stability, mlp-backprop]
reviewed: false
updated: 2026-12-21
---

import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import OptPathExplorer from '@/components/viz/OptPathExplorer';

## 直觉

训练神经网络的 loss 在不同的方向上弯曲得很不一样。梯度下降每步沿负梯度走 $\eta$ 乘上梯度那么远，陡的方向梯度大，学习率稍大一点就来回跳、发散；平的方向梯度小，同一个学习率下几乎不动。最简单的例子是二次函数，最陡和最平的两个方向的曲率之比就是条件数 $\kappa$，梯度下降要的步数大约和 $\kappa$ 成正比。

动量把过去的梯度累加起来，平的方向上梯度一直同号、越积越快，陡的方向上来回变号、互相抵消。<mark>Adam 换了一个思路：每个坐标除以它自己梯度大小的移动平均，于是每步在每个坐标上大约走 $\eta$，和这个坐标的曲率、梯度的尺度都无关；两个移动平均都从 0 起步，所以要除以 $1-\beta^t$ 做偏差修正。</mark>代价是每个参数要多存两份状态，走的方向也不再是负梯度。

Adam 怎样引出 loss spike，大模型上 $\beta_2$ 和 $\epsilon$ 怎样取，见「训练稳定性：loss spike、z-loss 与输出 logit 发散」那一页。反向传播怎样算出梯度、梯度裁剪最早怎样提出，见「MLP 反向传播」那一页。

## 图示

<OptPathExplorer client:visible />

左边是 $f(x, y) = \tfrac12(h_x x^2 + h_y y^2)$ 的三条等高线和从 $(-1, 0.5)$ 出发走 50 步的轨迹，$h_y = 10$、$h_x = 10/\kappa$；右边是每一步的 loss 除以起点的 loss（对数轴）。默认是 SGD、$\kappa = 100$、$\eta = 0.19$，轨迹在陡的 $y$ 方向上来回跳，在平的 $x$ 方向上一步只挪一点，50 步后还在 $x \approx -0.38$。切到「动量」，$x$ 方向走得快多了，$y$ 方向却振荡得更久。切到「Adam」，第一步在两个坐标上都正好走 $\eta$，轨迹先朝右下斜着走，不是沿着几乎竖直向下的负梯度；这时拖动 $\kappa$，轨迹不变。再把「偏差修正」关掉，加粗的第一步变成原来的 3.16 倍长。

<Callout type="warn">

图里的数由这个设定精确算出：确定性的二次函数、精确的梯度（不加噪声）、只有两维、曲率和坐标轴对齐。这个二次函数本身是示意，不代表真实网络的 loss 地形；关掉偏差修正时有的设定反而更快，也不说明真实训练里该关掉。

</Callout>

## 推导

**记号。** $\theta$ 是参数，$g_t$ 是第 $t$ 步的梯度（$t$ 从 1 数），$\eta$ 是学习率（1412.6980 记作 $\alpha$）。动量的系数是 $\beta$、缓冲是 $b_t$；Adam 的 $m_t$、$v_t$ 是 $g_t$ 和 $g_t^2$（逐个坐标平方）的指数移动平均，衰减系数是 $\beta_1$、$\beta_2$，$\hat m_t$、$\hat v_t$ 是除以 $1-\beta_1^t$、$1-\beta_2^t$ 以后的值，$\epsilon$ 是加在分母上的小常数，这几个记号和「训练稳定性：loss spike、z-loss 与输出 logit 发散」那一页一样。动量的 $\beta$ 和 Adam 的 $\beta_1$ 都是平均过去梯度的系数，写法不同（见下面的动量）。二次函数 $f(\theta) = \tfrac12\sum_i h_i\theta_i^2$ 的第 $i$ 个方向的曲率是 $h_i$，最大、最小的是 $h_{\max}$、$h_{\min}$，条件数 $\kappa = h_{\max}/h_{\min}$；图里只有两维，$h_y = 10$、$h_x = 10/\kappa$。$c$ 是乘在梯度上的常数，$G$ 是梯度裁剪的阈值。

**二次函数上的梯度下降。** 每个坐标各走各的：

$$
\begin{aligned}
\theta_{t,i} &= (1-\eta h_i)\,\theta_{t-1,i} \\
|1-\eta h_i| < 1 &\iff 0 < \eta < 2/h_i
\end{aligned}
$$

所以 $\eta < 2/h_{\max}$，最平的方向每步只缩到 $1-\eta h_{\min}$。

**动量（`torch.optim.SGD` 的写法）。**

$$
\begin{aligned}
b_t &= \beta\, b_{t-1} + g_t \\
\theta_t &= \theta_{t-1} - \eta\, b_t
\end{aligned}
$$

第一步 $b_1 = g_1$。梯度不变时 $b_t \to g/(1-\beta)$；Nesterov 用 $g_t + \beta b_t$ 代替 $b_t$。指数移动平均的写法 $m_t = \beta m_{t-1} + (1-\beta)g_t$ 从 $m_0 = 0$ 起满足 $m_t = (1-\beta)\,b_t$。

**Adam（1412.6980 v9 算法 1）。** $m_0 = v_0 = 0$，

$$
\begin{aligned}
m_t &= \beta_1 m_{t-1} + (1-\beta_1)\, g_t \\
v_t &= \beta_2 v_{t-1} + (1-\beta_2)\, g_t^2 \\
\theta_t &= \theta_{t-1} - \eta\,\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon}
\end{aligned}
$$

$\hat m_t = m_t/(1-\beta_1^t)$，$\hat v_t = v_t/(1-\beta_2^t)$。

**偏差修正。** 梯度平稳时 $\mathbb E[m_t] = (1-\beta_1^t)\,\mathbb E[g]$、$\mathbb E[v_t] = (1-\beta_2^t)\,\mathbb E[g^2]$。$\epsilon = 0$ 时，同样的 $m_t$、$v_t$ 下不修正的步是修正后的 $(1-\beta_1^t)/\sqrt{1-\beta_2^t}$ 倍，$t = 1$ 时是 $(1-\beta_1)/\sqrt{1-\beta_2}$。

**尺度不变。** $\epsilon = 0$ 时把所有的 $g_t$ 都乘上 $c > 0$，$m_t$ 乘上 $c$、$\sqrt{v_t}$ 也乘上 $c$，更新不变；只把某一个坐标的梯度乘上 $c$ 也一样（1412.6980 v9 §2.1 也说有效步长对梯度的尺度不变）。

**梯度裁剪在哪一步。** 按全局范数裁剪在算出梯度之后、优化器这一步之前，$g_t \leftarrow g_t\cdot\min(1, G/\lVert g_t\rVert)$。SGD 的步长和梯度成正比，裁剪直接限住这一步走多远。Adam 对所有步一起乘的常数不敏感，裁剪只在梯度范数超过 $G$ 的那几步把梯度按比例压到范数 $G$，这几步在 $m_t$、$v_t$ 的平均里的分量变小，相当于降低了这几步的权重；梯度小到和 $\epsilon$ 相当时，缩放才直接改变步长（这一段是本页按式子推的）。

## 手撕

NumPy，本页的手撕题。`sgd_momentum_step` 是带动量的 SGD 的一步（`buf` 是 `None` 时是第一步），`adam_step` 是 Adam 的一步（`t` 从 1 数，`bias_correction=False` 时不修正，只用来和图对照）。守卫用到文件开头的 `_check_lr`、`_check_beta`、`_check_adam`（学习率是正的有限数，$\beta$ 在 $[0, 1)$ 里，$t$ 是正整数，$\epsilon$ 是非负的有限数），报错的话和图的 `src/lib/opt-path.ts` 一样，只用 `numpy`。

<AnnotatedCode src="optimization/adam.py" region="main" />

测试（`solutions/optimization/test_adam.py`）核对：在 CPU 上用 float64 的 `torch.optim.SGD`（$\beta$ 取 0.9、0.5、0，含 Nesterov）和 `torch.optim.Adam`（三组学习率、$\beta_1$、$\beta_2$、$\epsilon$）走 20 步，每一步都对上，`torch` 2.12.0 和 2.15.0 都一样；动量第一步的缓冲是 $g$ 的拷贝、第二步是 $\beta b + g$，梯度不变时步长趋向 $10\eta$，指数移动平均的写法学习率取 $\eta/(1-\beta)$ 时轨迹一样，`dampening` 取 $\beta$ 时第一步不打折；heavy-ball 取最好的参数时 $\kappa = 100$ 下每步缩到 $9/11$；Adam 的第一步是 $\eta g/(|g|+\epsilon)$，不修正时是它的 $(1-\beta_1)/\sqrt{1-\beta_2}$ 倍；所有梯度乘 1000 时轨迹不变，曲率按坐标缩放时轨迹不变、转 30° 以后就变；$\epsilon$ 两头的步长和 $\beta_2$ 的半衰期；守卫的两侧（空的参数也能走一步，NumPy 的整数也能当 $t$，报错里的数照 TypeScript 的 `String` 打印）；图里每个设定的读数和 `src/lib/opt-path.ts` 逐个对上，没有读数挨着四舍五入的中点，每一步的 loss 比离 1% 都有距离。
````

页面里有三处是本页自己推的，不挂到论文上：偏差修正以后第一步正好是 $\eta g_1/(|g_1|+\epsilon)$、不修正时是它的 $(1-\beta_1)/\sqrt{1-\beta_2}$ 倍（1412.6980 §2.1 给的是上界 $\alpha(1-\beta_1)/\sqrt{1-\beta_2}$，前提是 $(1-\beta_1) > \sqrt{1-\beta_2}$）；heavy-ball 的最好参数和每步缩到 $(\sqrt\kappa-1)/(\sqrt\kappa+1)$（标准结果，测试用迭代矩阵的特征值核对）；梯度裁剪和 Adam 的关系（页面写了「这一段是本页按式子推的」）。

- [ ] **Step 9: training-stability、mlp-backprop、glossary、README**

先建页面再改两页的 `related`：`related` 要指向已有的页面，而且必须双向，构建才过。

`src/content/topics/pretraining/training-stability.mdx`，`stability-adam` 的「**Adam 的更新。**」那一条的末尾（只有这一处）：

原文：

```markdown
$0.999$ 时约 1000 步。
```

改成：

```markdown
$0.999$ 时约 1000 步。更新式和偏差修正的推导见「SGD、动量与 Adam：偏差修正、ε 与 β₂」那一页。
```

`src/content/topics/pretraining/training-stability.mdx`，frontmatter 的 `related`：

原文：

```yaml
related: [qk-norm, moe-load-balancing, scaling-laws]
```

改成：

```yaml
related: [qk-norm, moe-load-balancing, scaling-laws, sgd-momentum-adam]
```

`tests/e2e/training-stability.spec.ts`，最后一个测试里 `related` 的断言：

原文：

```ts
  expect(related).toEqual(['qk-norm', 'moe-load-balancing', 'scaling-laws']);
```

改成：

```ts
  expect(related).toEqual(['qk-norm', 'moe-load-balancing', 'scaling-laws', 'sgd-momentum-adam']);
```

`src/content/topics/coding/mlp-backprop.mdx`，「**梯度裁剪**」那一条的末尾：

原文：

```markdown
现在训练 LLM 也很常用。
```

改成：

```markdown
现在训练 LLM 也很常用。裁剪在优化器步里的位置、它和 Adam 的关系见「SGD、动量与 Adam：偏差修正、ε 与 β₂」那一页。
```

`src/content/topics/coding/mlp-backprop.mdx`，frontmatter 的 `related`：

原文：

```yaml
related: [zero-fsdp]
```

改成：

```yaml
related: [zero-fsdp, sgd-momentum-adam]
```

`src/data/glossary.ts`，`SGD` 词条的 `desc` 后面加一行 `topic`：

原文：

```ts
      desc: '每一步用一个 mini-batch 的梯度更新参数；带动量的 SGD 还要保存一份梯度的指数加权累积（动量缓冲）。',
```

改成：

```ts
      desc: '每一步用一个 mini-batch 的梯度更新参数；带动量的 SGD 还要保存一份梯度的指数加权累积（动量缓冲）。',
      topic: 'sgd-momentum-adam',
```

`README.md`，「联动高亮」那一条里 absolute-position 的 key 前面（13b 写的）：

原文：

```markdown
；absolute-position 的 `pe`
```

改成：

```markdown
；sgd-momentum-adam 的 `momentum` / `adam`（按「方法」的档：轨迹、实线和第一行读数，各对 `adam.py` 里 `sgd_momentum_step` 和 `adam_step` 的 return，SGD 也用 `momentum`）、`bias`（只在 Adam 时：第 1 步那一段和第三行读数，对 `adam_step` 里偏差修正的那一行）；absolute-position 的 `pe`
```

`README.md`，手撕代码清单里 `position-encoding/absolute_position.py` 那一条前面（13b 写的）：

原文：

```markdown
、`position-encoding/absolute_position.py`（NumPy
```

改成：

```markdown
、`optimization/adam.py`（NumPy，测试用 CPU 上的 PyTorch，sgd-momentum-adam 的手撕题；带动量的 SGD（含 Nesterov）和 Adam 的一步，图里的轨迹和读数用 `figure_path`、`figure_readouts` 算。测试核对 float64 下和 `torch.optim.SGD`、`torch.optim.Adam` 走 20 步每一步都对上（`torch` 2.12.0 和 2.15.0），动量第一步的缓冲是 g 的拷贝、梯度不变时步长趋向 η/(1 − β)、指数移动平均的写法学习率取 η/(1 − β) 时轨迹一样、`dampening` 取 β 时第一步不打折，heavy-ball 取最好的参数时 κ = 100 下每步缩到 9/11，Adam 的第一步是 ηg/(|g| + ε)、不修正时是它的 (1 − β₁)/√(1 − β₂) 倍，所有梯度乘 1000 时轨迹不变、曲率按坐标缩放时不变而转 30° 以后会变，ε 两头的步长和 β₂ 的半衰期，守卫的两侧（空的参数也能走一步，NumPy 的整数也能当 t，报错里的数照 TypeScript 的 `String` 打印），图里每个设定的读数和 `src/lib/opt-path.ts` 一样、没有读数挨着四舍五入的中点、每一步的 loss 比离 1% 都有距离）、`position-encoding/absolute_position.py`（NumPy
```

- [ ] **Step 10: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/sgd-momentum-adam.spec.ts tests/e2e/training-stability.spec.ts tests/e2e/mlp-backprop.spec.ts tests/e2e/glossary.spec.ts tests/e2e/slider-track.spec.ts tests/e2e/samples.spec.ts tests/e2e/home.spec.ts tests/e2e/module.spec.ts tests/e2e/smoke.spec.ts`
Expected：`129 page(s) built`（本页和新的模块页 `/optimization/`）；0 failed。

E2E 也要抓得住典型的错误。每次只做一处修改，`npm run build` 后跑 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/sgd-momentum-adam.spec.ts`，看到失败后恢复（先 `cp` 到 `.superpowers/sdd/14a-logs/bak/`，看完 `cp` 回来，再 `cmp`）；最后一条改完恢复以后再 `npm run build` 一次：

- `.viz-svg [data-hl-on] .opx__hitline { fill: none; stroke: transparent; stroke-width: 12px; pointer-events: stroke; }` 改成 `.viz-svg [data-hl-on] .opx__hitline { fill: none; stroke: transparent; stroke-width: 12px; pointer-events: none; }`（`src/styles/viz.css`，粗线不接指针）：`4 failed`
- `.viz-svg [data-hl-on] .opx__step1 { stroke: var(--link-hl); stroke-width: 4px; }` 改成 `.viz-svg [data-hl-on] .opx__step1 { stroke: var(--link-hl); stroke-width: 3px; }`（`src/styles/viz.css`，第 1 步点亮时不加粗）：`2 failed`
- `.viz-svg .opx__key { opacity: 0.25; }` 改成 `.viz-svg .opx__key { opacity: 1; }`（`src/styles/viz.css`，图例不变淡）：`4 failed`
- `.opx__row-read[data-hl-on] { background:` 改成 `.opx__row-read[data-hl-off] { background:`（`src/styles/viz.css`，读数行点亮时没有底色）：`2 failed`
- `.viz-svg [data-hl-on] .opx__path, .viz-svg [data-hl-on] .opx__loss { stroke: var(--link-hl);` 改成 `.viz-svg [data-hl-on] .opx__path, .viz-svg [data-hl-on] .opx__loss { stroke: var(--accent);`（`src/styles/viz.css`，点亮时还是 accent）：`2 failed`
- `  # @hl:bias` 改成 ``（`solutions/optimization/adam.py`，偏差修正那一行没有 key）：`4 failed`
- `第 37 步才低于 1%` 改成 `第 36 步才低于 1%`（`src/content/topics/optimization/sgd-momentum-adam.mdx`，对比题的读数写错）：`2 failed`
- `时 SGD 反而远好过 Adam，50 步后是` 改成 `时 SGD 反而好过 Adam，50 步后是`（`src/content/topics/optimization/sgd-momentum-adam.mdx`，改写的句子）：`2 failed`
- `topic: 'sgd-momentum-adam',` 改成 `topic: 'zero-fsdp',`（`src/data/glossary.ts`，术语表指到别的页）：`2 failed`
- `裁剪在优化器步里的位置、它和 Adam 的关系见` 改成 `裁剪的位置见`（`src/content/topics/coding/mlp-backprop.mdx`，mlp-backprop 的指针句改了）：`2 failed`
- `<OptPathExplorer client:visible />` 改成 `<OptPathExplorer />`（`src/content/topics/optimization/sgd-momentum-adam.mdx`，图不水合）：`8 failed`

前五条是 Task 1 的样式（透明粗线接指针、第 1 步那一段点亮时 4px、图例变淡、读数行的底色、点亮时的 `--link-hl`），只有真的用指针点亮、在两种主题下查计算样式才抓得住；后面是本页的解法挂的 key、对比题里的读数、改写的句子、术语表的 `topic`、mlp-backprop 指过来的一句和图的水合。去掉 training-stability 或 mlp-backprop 的 `related` 里的本页不用试，`related` 不是双向的话构建就失败。

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  143 passed (143)`、`Tests  1394 passed (1394)`（和 Task 1 一样）；pytest `1203 passed`（多了 `test_adam.py` 的 14 个）；`129 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（没有这个 venv 就跳过）
Expected：`1203 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1756 passed`、`12 skipped`（本页的 spec 6 个 × 2 个项目，`samples.spec.ts` 按知识点数多 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 189、对比 110、计算 100、开放 114、手撕 84，共 597 题。

Run: `python3 -c 'import re;s=open("dist/index.html",encoding="utf-8").read();t=re.sub(r"<[^>]+>"," ",s);t=re.sub(r"\s+"," ",t);[print(m) for m in re.findall(r"(优化器与训练动态|位置编码|手撕代码) (\d+ 个知识点 · \d+ 题|待补充)",t)]'`
Expected：`('优化器与训练动态', '1 个知识点 · 6 题')`、`('位置编码', '7 个知识点 · 40 题')`、`('手撕代码', '104 个知识点 · 89 题')`。

Run: `command grep -n "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少\|乘以\|单作者\|省.*倍\|慢.*倍" src/content/topics/optimization/sgd-momentum-adam.mdx solutions/optimization/adam.py solutions/optimization/test_adam.py tests/e2e/sgd-momentum-adam.spec.ts`
Expected：没有输出。

Run: `command grep -n '@step:[0-9]* .*：' solutions/optimization/adam.py`
Expected：没有输出。

本页按 id 引用的论文都在 `papers` 里，`papers` 里的每一篇正文都引到了，2026 年 6 月以后的 id 只出现在答案里：

```bash
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))))' src/content/topics/optimization/sgd-momentum-adam.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' src/content/topics/optimization/sgd-momentum-adam.mdx
```

Expected：`sgd-momentum-adam.mdx [] []`，第二行 `[]`。

每句话最多一个全角冒号：

Run: `python3 .superpowers/sdd/10c-logs/colons.py src/content/topics/optimization/sgd-momentum-adam.mdx src/content/topics/pretraining/training-stability.mdx src/content/topics/coding/mlp-backprop.mdx`
Expected：没有输出（training-stability、mlp-backprop 加的两句各引了一个带冒号的标题，句子里没有别的全角冒号）。

- [ ] **Step 12: 量公式、代码块和图**

起预览：`npx astro preview --port 4399 --host 127.0.0.1`（用 `lsof -nP -t -iTCP:4399 -sTCP:LISTEN` 找到监听的 PID，`ps -o command= -p <PID>` 确认是本仓库的 `astro preview`）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs optimization/sgd-momentum-adam/ pretraining/training-stability/ coding/mlp-backprop/; done`
Expected：两种配色一样。本页 `tables=[] displays=5 cut=0 minDisplaySlack=488 pageOverflow=0`，390 下 `pageOverflow=0 scrollingDisplays=0`；training-stability 是 `tables=[] displays=3 cut=0 minDisplaySlack=534 pageOverflow=0`，390 下 `pageOverflow=0 scrollingDisplays=0`；mlp-backprop 是 `cut=1 minDisplaySlack=-125`、390 下 `scrollingDisplays=2`，那是「推导」一节开始前就有的两个式子（5c 终审记下、留给用户决定的那一个和它后面的一个，见 `batch1-conventions.md` 的「公式宽度」），本计划只在「梯度裁剪」一条末尾加了一句，不动它们。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs optimization/sgd-momentum-adam/ pretraining/training-stability/ coding/mlp-backprop/ optimization/`
Expected：1280 下四页都是 `scrollingPre=[] scrollingAc=[]`（`adam_step` 的签名拆成两行以前，本页的 AnnotatedCode 在 1280 下滚动 5px）。390 下本页的 AnnotatedCode 在自己的框里多出 287px、手撕题答案里的代码块多出 309px，training-stability 和 mlp-backprop 的代码块也在 390 下滚动，不算问题（D62）；模块页是 `scrollingPre=[] scrollingAc=[]`。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/14a-logs/scripts/slack390.mjs optimization/sgd-momentum-adam/ pretraining/training-stability/`
Expected：本页 `displays=5 min390=78`，training-stability `displays=3 min390=124`，没有 `LOW` 行。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/14a-logs/scripts/svgfit.mjs figure.viz-explorable optimization/sgd-momentum-adam/`
Expected：`[1280] optimization/sgd-momentum-adam/ texts=20 pageOverflow=0 svgWidth=704` 和 `[390] optimization/sgd-momentum-adam/ texts=20 pageOverflow=0 svgWidth=294`，下面没有别的行（只量默认的设定；别的方法、$\kappa$ 和 $\eta$ 下有没有字出框、压住，由 spec 的第五个测试查）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/14a-logs/scripts/sliderw.mjs optimization/sgd-momentum-adam/`（十种宽度下四条滑块轨道的宽度和名字的高度）
Expected：「方法」「κ」「学习率 η」「偏差修正」390 下都是 320px、480 下 410px、600 下 256px；601 下 423、442、397、395px，700 下 522、541、496、494px；800、900、1280、1600 下 248、267、222、220px；1024 下 236、255、210、208px。四条的名字高度都是 23px（一行）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/14a-logs/scripts/acwide.mjs optimization/sgd-momentum-adam/`（1280 下 AnnotatedCode 里离框的右边不到 40px 的行）
Expected：一个代码框，`"cw": 758`、`"sw": 758`（不滚动），`"wide": []`。

量完按 PID 停掉预览，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 人工看一遍**

1280 和 390、亮色和暗色各看一遍：左边三个椭圆是等高线、中间有十字（最低点），轨迹从左上的起点出发；默认 SGD、$\kappa = 100$、$\eta = 0.19$ 时轨迹在 $y$ 方向上来回跳、在 $x$ 方向上一步只挪一点，右边实线和虚线重合；切到「动量」实线离开虚线，切到「Adam」出现加粗的第 1 步，拖 $\kappa$ 轨迹不动，再把「偏差修正」关掉，第 1 步变长到 3.16 倍。指着代码里挂了 key 的三行，图里对应的轨迹、曲线、第 1 步或读数亮起来（`momentum`、`adam` 按「方法」的档只有一个在图里，`bias` 只在 Adam 时有）；指着轨迹、曲线或第 1 步，对应的代码亮；点亮第 1 步时图例变淡，点亮轨迹或曲线时图例不变淡；390 下四个滑块各占一行，名字都只占一行，读数不出框，「步数」不压住「25」。「推导」一节的式子在 390 下不滚动；「手撕」一节的代码块只显示 region 里的两个函数。training-stability 那一页 `stability-adam` 的答案里「**Adam 的更新。**」一条末尾链到本页、「相关」里有本页；mlp-backprop 那一页「**梯度裁剪**」一条末尾链到本页、「相关」里有本页；术语表的 `SGD` 弹出框在别的页面上链到本页。首页「优化器与训练动态」的卡片是链接，点进去的模块页有本页一张卡片。

- [ ] **Step 14: 提交**

```bash
git add solutions/optimization/adam.py solutions/optimization/test_adam.py src/content/topics/optimization/sgd-momentum-adam.mdx tests/e2e/sgd-momentum-adam.spec.ts src/content/topics/pretraining/training-stability.mdx tests/e2e/training-stability.spec.ts src/content/topics/coding/mlp-backprop.mdx src/data/glossary.ts README.md
git commit -m "feat: sgd-momentum-adam topic, the first page of the optimization module, with why SGD is slow on an ill-conditioned quadratic (eta below 2/h_max, the flat direction shrinking by 1 - eta h_min, 230 steps at kappa = 100 against about 23 for heavy-ball momentum at its best parameters, 9/11 a step, checked on the iteration matrix), momentum as torch.optim.SGD writes it (the first buffer a copy of g, then b = beta b + g, a step of eta/(1 - beta) under a constant gradient, the same path as the moving-average form at a learning rate of eta/(1 - beta), Nesterov as g + beta b), Adam as 1412.6980 v9 algorithm 1 and torch.optim.Adam write it (eps outside the square root and after the correction, the first corrected step eta g/(|g| + eps), 3.16 times that without the correction at the defaults and 0.447 at beta2 = 0.95, the largest ratio 6.57 at step 12, beta2's half-life 13.5, 69.0 and 692.8 steps, eps deciding between a sign-like step and SGD at eta/eps), three readings of why Adam beats SGD on Transformers (2402.16788 v4's block heterogeneity, 1912.03194 v2's heavy-tailed noise as one cause, 2605.17787 v2's large effective learning rate with LLaMA 7B on C4 at 2.21, 3.48 and 2.26), where gradient clipping sits in the step (the page's own derivation) and two 2026 papers only in an answer (2609.30957, 2609.37535); OptPathExplorer in the figure section with a warning that it is a two-dimensional toy, the figure-anchored compare question (SGD 5.7e-3 and step 37, momentum 5.2e-3 and step 43, Adam 3.2e-3 and step 11 at the default, the kappa = 1 case where SGD reaches 7.9e-31), and a NumPy solution sgd_momentum_step and adam_step tested against float64 torch.optim.SGD and torch.optim.Adam for 20 steps on torch 2.12.0 and 2.15.0 (beta, Nesterov, three Adam settings, dampening on the first step), the steady states, the heavy-ball spectral radius, the corrected and uncorrected first steps, the invariance to a common scale and to a per-coordinate curvature but not to a 30 degree rotation, the half-lives and eps's two regimes, the guards on both sides with TypeScript's number printing, the readouts equal to src/lib/opt-path.ts at every setting and none near a rounding midpoint or the 1% line (55 mutations, one equivalent), and E2E whose theme test points for real at the path, the curve and the first step in both themes (11 E2E mutations killed); training-stability's stability-adam answer and mlp-backprop's gradient-clipping item point here and list it as related, the glossary's SGD sends here, the module page /optimization/ and the home tile come with it, README lists the keys and the solution (Vitest 143 files / 1394, pytest 1203, 129 pages)"
```

---

### Task 3: adamw-weight-decay 的 Explorable（`WeightDecayExplorer`）

**推荐模型：** standard（三个新文件照抄；CSS 末尾追加；README 一处按原文替换）

**Files:**
- Create: `src/lib/weight-decay.ts`、`src/components/viz/WeightDecayExplorer.tsx`、`tests/unit/weight-decay.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `wdx__` 一节）、`README.md`（图组件清单，Task 1 加的 `OptPathExplorer` 那一条后面）

**Interfaces:**
- Consumes：`Explorable`、`Board`、全站的联动高亮（和 Task 1 的 `OptPathExplorer` 一样的用法）。不依赖 Task 1、Task 2 的文件。
- Produces：
  - `src/lib/weight-decay.ts`：设定 `WD_STEPS`（10000）、`WD_EVERY`（100，每 100 步一个点）、`WD_R0`（0.02）、`WD_EREF`（1e-3）、`WD_WINDOW`（1000）、`WD_E`（$1 - 1/e$）；滑块的取值 `WD_ETAS`（2.5e-4、5e-4、1e-3、2e-3、3e-3）和它们的写法 `WD_ETA_NAMES`（`2.5 × 10⁻⁴` 等，空格是 `\u00a0`）、`WD_LAMS`（0.01、0.03、0.1、0.3、1）、`WD_MODES`（`乘学习率`、`不乘学习率`）、`WD_INIT`（`{ eta: 2, lam: 2, mode: 0 }`，是档的下标：$\eta = 10^{-3}$、$\lambda = 0.1$、乘学习率）；`wdDecay(eta, lam, mode)`（每步的衰减 $d$：`mode` 是 0 时 $\eta\lambda$，1 时 $10^{-3}\lambda$）、`wdShare(d)`（101 个 $1 - (1-d)^k$，$k = 0, 100, \dots, 10000$，逐步连乘）、`wdNorm(eta, d)`（101 个每个坐标的均方根，从 0.02 起 $r^2 \leftarrow (1-d)^2 r^2 + \eta^2$）、`wdEquilibrium(eta, d)`（$\eta/\sqrt{2d - d^2}$）、`wdFix`（两位有效数字）、`wdReadouts(eta, lam, mode)`（`mode`、`tau`、`ratio`、`last`、`init`、`end`、`eq`）；几何 `WDX`、`wdxK`、`wdxShare`、`wdxT`、`wdxNorm`。坏的参数抛整句：`the learning rate must be a positive finite number, got …`、`the weight decay must be a positive finite number, got …`、`the decay switch is 0 or 1, got …`、`the decay per step must be in (0, 1), got …`（Task 4 的 `adamw.py` 用同样的四句），以及范数、步数和份量出了画板的范围。
  - `src/components/viz/WeightDecayExplorer.tsx`：命名导出 `DecayPlot({ ei, li, mode })`、默认导出 `WeightDecayExplorer`（页面里用 `client:visible`），三个滑块的参数导出成 `WD_PARAMS`。滑块的 key 是 `e`、`l`、`m`，名字是「学习率 η」「λ」「衰减」。
  - 联动 key：`tau`（左边 $1 - 1/e$ 的虚线、$k = \tau$ 的圆点和第一行读数）、`decay`（左边的曲线和第二行读数）、`norm`（右边的曲线、平衡值的虚线和第三行读数）。Task 4 的解法给这三个 key 各挂一行代码。
  - 类名（Task 4 的 E2E 用）：`wdx`（`data-eta`、`data-lam`、`data-mode`）、`wdx__share`、`wdx__tau`、`wdx__norm`、`wdx__hitline`、`wdx__line`、`wdx__ref`、`wdx__dot`、`wdx__frame`、`wdx__grid`、`wdx__tick`、`wdx__ytick`、`wdx__title`、`wdx__key`、`wdx__swatch`、`wdx__name`、`wdx__read`、`wdx__row-read`、`wdx__note`，读数的 `b[data-v]`（`tau`、`ratio`、`last`、`init`、`end`、`eq`）。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/weight-decay.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import WeightDecayExplorer, { DecayPlot, WD_PARAMS } from '../../src/components/viz/WeightDecayExplorer';
import {
  WD_E,
  WD_EREF,
  WD_ETA_NAMES,
  WD_ETAS,
  WD_EVERY,
  WD_INIT,
  WD_LAMS,
  WD_MODES,
  WD_R0,
  WD_STEPS,
  WD_WINDOW,
  WDX,
  wdDecay,
  wdEquilibrium,
  wdFix,
  wdNorm,
  wdReadouts,
  wdShare,
  wdxK,
  wdxNorm,
  wdxShare,
  wdxT,
} from '../../src/lib/weight-decay';

const render = (ei: number, li: number, mode: number) => renderToStaticMarkup(<DecayPlot ei={ei} li={li} mode={mode} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const sharePoints = (s: number[]) => s.map((y, i) => `${wdxK(i * 100)},${wdxShare(y)}`).join(' ');
const normPoints = (r: number[]) => r.map((y, i) => `${wdxT(i * 100)},${wdxNorm(y)}`).join(' ');
const NB = '\u00a0';
const SETTINGS = [0, 1].flatMap((m) => WD_ETAS.flatMap((_, ei) => WD_LAMS.map((_, li) => [ei, li, m] as const)));
// 「乘学习率」时 5 个 η × 5 个 λ 的读数：τ（步）/ 训练步数的几倍 / 最后 1000 步占多少 / 初始化还剩多少 / 均方根的终点 / 平衡值，按 η 再按 λ 排
const MUL = [
  '400000/40.00/0.2%/97.5%/0.031/0.11 133333/13.33/0.7%/92.8%/0.030/0.065 40000/4.00/2.5%/77.9%/0.027/0.035 13333/1.33/7.2%/47.2%/0.020/0.020 4000/0.40/22.1%/8.2%/0.011/0.011',
  '200000/20.00/0.5%/95.1%/0.052/0.16 66667/6.67/1.5%/86.1%/0.050/0.091 20000/2.00/4.9%/60.7%/0.042/0.050 6667/0.67/13.9%/22.3%/0.028/0.029 2000/0.20/39.4%/0.7%/0.016/0.016',
  '100000/10.00/1.0%/90.5%/0.097/0.22 33333/3.33/3.0%/74.1%/0.088/0.13 10000/1.00/9.5%/36.8%/0.066/0.071 3333/0.33/25.9%/5.0%/0.041/0.041 1000/0.10/63.2%/0.0%/0.022/0.022',
  '50000/5.00/2.0%/81.9%/0.18/0.32 16667/1.67/5.8%/54.9%/0.15/0.18 5000/0.50/18.1%/13.5%/0.099/0.10 1667/0.17/45.1%/0.2%/0.058/0.058 500/0.05/86.5%/0.0%/0.032/0.032',
  '33333/3.33/3.0%/74.1%/0.26/0.39 11111/1.11/8.6%/40.7%/0.20/0.22 3333/0.33/25.9%/5.0%/0.12/0.12 1111/0.11/59.4%/0.0%/0.071/0.071 333/0.03/95.0%/0.0%/0.039/0.039',
];
// 「不乘学习率」时前四个读数只看 λ（d = 10⁻³λ），后两个按 η 再按 λ 排
const FREE_TAU = '100000/10.00/1.0%/90.5% 33333/3.33/3.0%/74.1% 10000/1.00/9.5%/36.8% 3333/0.33/25.9%/5.0% 1000/0.10/63.2%/0.0%'.split(' ');
const FREE_NORM = [
  '0.030/0.056 0.026/0.032 0.018/0.018 0.010/0.010 0.0056/0.0056',
  '0.051/0.11 0.046/0.065 0.034/0.035 0.020/0.020 0.011/0.011',
  '0.097/0.22 0.088/0.13 0.066/0.071 0.041/0.041 0.022/0.022',
  '0.19/0.45 0.17/0.26 0.13/0.14 0.082/0.082 0.045/0.045',
  '0.29/0.67 0.26/0.39 0.20/0.21 0.12/0.12 0.067/0.067',
];
const line = (r: ReturnType<typeof wdReadouts>) => `${r.tau}/${r.ratio}/${r.last}/${r.init}/${r.end}/${r.eq}`;

describe('the setting and the two decay rules', () => {
  it('10000 steps, a point every 100, the norm from 0.02, η_ref = 10⁻³, the last 1000 steps, the slider values', () => {
    expect([WD_STEPS, WD_EVERY, WD_R0, WD_EREF, WD_WINDOW]).toEqual([10000, 100, 0.02, 1e-3, 1000]);
    expect(WD_ETAS).toEqual([2.5e-4, 5e-4, 1e-3, 2e-3, 3e-3]);
    expect(WD_ETA_NAMES).toEqual([`2.5${NB}×${NB}10⁻⁴`, `5${NB}×${NB}10⁻⁴`, '10⁻³', `2${NB}×${NB}10⁻³`, `3${NB}×${NB}10⁻³`]);
    expect(WD_LAMS).toEqual([0.01, 0.03, 0.1, 0.3, 1]);
    expect(WD_MODES).toEqual(['乘学习率', '不乘学习率']);
    expect(WD_INIT).toEqual({ eta: 2, lam: 2, mode: 0 });
    expect(WD_E).toBeCloseTo(0.6321205588, 10);
  });

  it('the decay per step: ηλ the torch way, 10⁻³λ without the learning rate; the same at η = 10⁻³', () => {
    expect(wdDecay(2e-3, 0.1, 0)).toBe(2e-3 * 0.1);
    expect(wdDecay(2e-3, 0.1, 1)).toBe(1e-3 * 0.1);
    expect(wdDecay(5e-4, 0.3, 1)).toBe(1e-3 * 0.3);
    for (const l of WD_LAMS) expect(wdDecay(1e-3, l, 0)).toBe(wdDecay(1e-3, l, 1));
    // 换一个 η 时两种写法分得开
    expect(wdDecay(3e-3, 1, 0)).not.toBe(wdDecay(3e-3, 1, 1));
  });

  it('wdDecay’s guards on both sides', () => {
    expect(wdDecay(0.5, 1.9, 0)).toBeCloseTo(0.95, 15);
    expect(wdDecay(1e-12, 1e-6, 0)).toBeCloseTo(1e-18, 30);
    for (const bad of [0, -1e-3, Infinity, NaN]) expect(() => wdDecay(bad, 0.1, 0)).toThrow(`the learning rate must be a positive finite number, got ${bad}`);
    for (const bad of [0, -0.1, Infinity, NaN]) expect(() => wdDecay(1e-3, bad, 0)).toThrow(`the weight decay must be a positive finite number, got ${bad}`);
    for (const bad of [2, -1, 0.5, NaN]) expect(() => wdDecay(1e-3, 0.1, bad)).toThrow(`the decay switch is 0 or 1, got ${bad}`);
    // d 要在 (0, 1) 里：ηλ = 1 和 1000 × 10⁻³ 报错
    expect(() => wdDecay(1, 1, 0)).toThrow('the decay per step must be in (0, 1), got 1');
    expect(() => wdDecay(1e-3, 1000, 1)).toThrow('the decay per step must be in (0, 1), got 1');
    expect(() => wdDecay(2, 1, 0)).toThrow('the decay per step must be in (0, 1), got 2');
  });

  it('the share of the last k updates is 1 − (1 − d)^k, multiplied out step by step', () => {
    for (const d of [1e-4, 3e-3, 0.25]) {
      const s = wdShare(d);
      expect(s.length).toBe(101);
      expect(s[0]).toBe(0);
      // toBeCloseTo(…, 12)：连乘一万次和一次乘方差在末几位
      for (const i of [1, 10, 37, 100]) expect(s[i]).toBeCloseTo(1 - (1 - d) ** (i * 100), 12);
      for (let i = 1; i < 101; i++) expect(s[i]).toBeGreaterThanOrEqual(s[i - 1]);
    }
    // d = 10⁻⁴：回看 τ = 10000 步正好是 1 − (1 − 10⁻⁴)^10000 ≈ 1 − 1/e
    expect(wdShare(1e-4)[100]).toBeCloseTo(WD_E, 4);
    expect(Math.abs(wdShare(1e-4)[100] - WD_E)).toBeGreaterThan(1e-5);
    // 每 100 步取一个点：第 1 个点是 100 步，不是 1 步
    expect(wdShare(1e-3)[1]).toBeCloseTo(1 - 0.999 ** 100, 12);
    expect(wdShare(0.5)[1]).toBe(1);
    for (const bad of [0, 1, -0.1, NaN]) expect(() => wdShare(bad)).toThrow(`the decay per step must be in (0, 1), got ${bad}`);
    expect(wdShare(0.999999).length).toBe(101);
  });

  it('the per-coordinate RMS follows r² ← (1 − d)² r² + η² from 0.02, the closed form of 2305.17212’s eq. (16), towards η/√(2d − d²)', () => {
    for (const [eta, d] of [[1e-3, 1e-4], [3e-3, 3e-3], [2.5e-4, 1e-5], [0.1, 0.3]]) {
      const r = wdNorm(eta, d);
      expect(r.length).toBe(101);
      expect(r[0]).toBe(0.02);
      const a = (1 - d) ** 2;
      // r_t² = aᵗ r₀² + η²(1 − aᵗ)/(1 − a)；toBeCloseTo(…, 12)：递推和闭式差在末几位
      for (const i of [1, 10, 100]) expect(r[i]).toBeCloseTo(Math.sqrt(a ** (i * 100) * 0.0004 + (eta * eta * (1 - a ** (i * 100))) / (1 - a)), 12);
      // 不动点：(1 − d)² q² + η² = q²
      const q = wdEquilibrium(eta, d);
      expect((1 - d) ** 2 * q * q + eta * eta).toBeCloseTo(q * q, 15);
    }
    // d = ηλ 时平衡值是 √(η/(2λ − ηλ²))，比 √(η/(2λ)) 大一点
    for (const [eta, lam] of [[1e-3, 0.1], [3e-3, 1], [0.1, 3]]) {
      expect(wdEquilibrium(eta, eta * lam)).toBeCloseTo(Math.sqrt(eta / (2 * lam - eta * lam * lam)), 15);
      expect(wdEquilibrium(eta, eta * lam)).toBeGreaterThan(Math.sqrt(eta / (2 * lam)));
    }
    expect(wdEquilibrium(0.1, 0.3)).toBeCloseTo(0.1 / Math.sqrt(0.51), 15);
    // 衰减快时第 10000 步已经在平衡值上；η 进了递推（换成 1 的话不一样）
    expect(wdNorm(1e-3, 0.1)[100]).toBeCloseTo(wdEquilibrium(1e-3, 0.1), 12);
    // (1 − 10⁻⁴)² = 0.99980001
    expect(wdNorm(1e-3, 1e-4)[1]).toBeCloseTo(Math.sqrt(0.99980001 ** 100 * 0.0004 + (1e-6 * (1 - 0.99980001 ** 100)) / (1 - 0.99980001)), 12);
    for (const bad of [0, -1, Infinity, NaN]) {
      expect(() => wdNorm(bad, 0.1)).toThrow(`the learning rate must be a positive finite number, got ${bad}`);
      expect(() => wdEquilibrium(bad, 0.1)).toThrow(`the learning rate must be a positive finite number, got ${bad}`);
    }
    for (const bad of [0, 1, NaN]) {
      expect(() => wdNorm(1e-3, bad)).toThrow(`the decay per step must be in (0, 1), got ${bad}`);
      expect(() => wdEquilibrium(1e-3, bad)).toThrow(`the decay per step must be in (0, 1), got ${bad}`);
    }
  });

  it('wdFix: two significant digits, and its guard on both sides', () => {
    expect([0.00559, 0.0099, 0.01, 0.0661, 0.0995, 0.1, 0.894, 0.999, 1, 9.94].map(wdFix)).toEqual(['0.0056', '0.0099', '0.010', '0.066', '0.100', '0.10', '0.89', '1.00', '1.0', '9.9']);
    expect(wdFix(1e-6)).toBe('0.0000');
    for (const bad of [0, -0.1, 10, Infinity, NaN]) expect(() => wdFix(bad)).toThrow(`a norm in (0, 10), got ${bad}`);
  });
});

describe('the readouts', () => {
  it('every setting’s τ, its ratio to the run, the shares and the two norms', () => {
    WD_ETAS.forEach((e, ei) => {
      expect(WD_LAMS.map((l) => line(wdReadouts(e, l, 0))).join(' ')).toBe(MUL[ei]);
      expect(WD_LAMS.map((l) => line(wdReadouts(e, l, 1)))).toEqual(FREE_TAU.map((t, li) => `${t}/${FREE_NORM[ei].split(' ')[li]}`));
    });
    for (const [ei, li, m] of SETTINGS) expect(wdReadouts(WD_ETAS[ei], WD_LAMS[li], m).mode).toBe(WD_MODES[m]);
    // η = 10⁻³ 时两种写法给一样的读数
    for (const l of WD_LAMS) expect(wdReadouts(1e-3, l, 1)).toEqual({ ...wdReadouts(1e-3, l, 0), mode: '不乘学习率' });
  });

  it('the shares are the curve’s points at 1000 and 10000 steps; τ and the ratio are 1/d', () => {
    const r = wdReadouts(2e-3, 0.3, 0);
    const s = wdShare(6e-4);
    expect(r.last).toBe(`${(100 * s[10]).toFixed(1)}%`);
    expect(r.init).toBe(`${(100 * (1 - s[100])).toFixed(1)}%`);
    expect([r.tau, r.ratio]).toEqual(['1667', '0.17']);
    expect(r.end).toBe(wdFix(wdNorm(2e-3, 6e-4)[100]));
    expect(r.eq).toBe(wdFix(wdEquilibrium(2e-3, 6e-4)));
  });

  it('no readout sits near a rounding midpoint', () => {
    const mid = (x: number, dec: number) => Math.abs(((x * 10 ** dec) % 1) - 0.5);
    const dec = (x: number) => (x < 0.01 ? 4 : x < 0.1 ? 3 : x < 1 ? 2 : 1);
    let tau = 1;
    let pct = 1;
    let norm = 1;
    for (const [ei, li, m] of SETTINGS) {
      const e = WD_ETAS[ei];
      const d = wdDecay(e, WD_LAMS[li], m);
      const s = wdShare(d);
      tau = Math.min(tau, mid(1 / d, 0), mid(1 / d / WD_STEPS, 2));
      pct = Math.min(pct, mid(100 * s[10], 1), mid(100 * (1 - s[100]), 1));
      for (const x of [wdNorm(e, d)[100], wdEquilibrium(e, d)]) norm = Math.min(norm, mid(x, dec(x)));
    }
    // 最近的一个：τ 和倍数离中点 1/6 个末位，百分比 0.003 个末位（3 × 10⁻⁶ 个百分点），范数 0.0075 个末位：都比连乘一万次的舍入误差大得多
    expect(tau).toBeGreaterThan(0.1);
    expect(pct).toBeGreaterThan(0.002);
    expect(norm).toBeGreaterThan(0.005);
  });
});

describe('DecayPlot', () => {
  it('the titles, the frames, the ticks and the grid lines', () => {
    const html = render(2, 2, 0);
    expect([...html.matchAll(/class="wdx__title" x="(\d+)" y="(\d+)">([^<]*)</g)].map((m) => [m[3], Number(m[1]), Number(m[2])])).toEqual([
      ['回看 k 步的更新占多少', 36, 16],
      ['每个坐标的均方根（对数轴）', 230, 16],
    ]);
    expect(html).toContain('<rect class="wdx__frame" x="36" y="22" width="150" height="108"></rect>');
    expect(html).toContain('<rect class="wdx__frame" x="230" y="22" width="150" height="108"></rect>');
    expect([...html.matchAll(/class="wdx__tick" x="([\d.]+)" y="(\d+)" text-anchor="middle">([^<]*)</g)].map((m) => [m[3], Number(m[1]), Number(m[2])])).toEqual([
      ['0', 36, 145],
      ['5000', 111, 145],
      ['10000', 186, 145],
      ['回看的步数 k', 111, 156],
      ['0', 230, 145],
      ['5000', 305, 145],
      ['10000', 380, 145],
      ['步数', 305, 156],
    ]);
    expect([...html.matchAll(/class="wdx__ytick" x="(\d+)" y="([\d.]+)" text-anchor="end">([^<]*)</g)].map((m) => [m[3], Number(m[1]), Number(m[2])])).toEqual([
      ['0', 33, 133],
      ['0.5', 33, 79],
      ['1', 33, 25],
      ['1', 227, 25],
      ['0.1', 227, 68.2],
      ['0.01', 227, 111.4],
    ]);
    expect([...html.matchAll(/<line class="wdx__grid" x1="(\d+)" y1="([\d.]+)" x2="(\d+)" y2="([\d.]+)"/g)].map((m) => m.slice(1).map(Number))).toEqual([
      [36, 130, 186, 130],
      [36, 76, 186, 76],
      [36, 22, 186, 22],
      [230, 22, 380, 22],
      [230, 65.2, 380, 65.2],
      [230, 108.4, 380, 108.4],
    ]);
  });

  it('the share curve keyed decay, the 1 − 1/e line keyed tau with the dot at k = τ when τ is within the run, the norm curve and its equilibrium keyed norm', () => {
    for (const [ei, li, m] of [[2, 2, 0], [0, 0, 0], [4, 4, 0], [3, 1, 1], [0, 4, 1], [4, 0, 1]]) {
      const html = render(ei, li, m);
      const e = WD_ETAS[ei];
      const d = wdDecay(e, WD_LAMS[li], m);
      expect(html).toContain(`<g class="wdx__share" data-hl="decay"><polyline class="wdx__hitline" points="${sharePoints(wdShare(d))}"></polyline><polyline class="wdx__line" points="${sharePoints(wdShare(d))}"></polyline></g>`);
      const dot = 1 / d <= 10000 ? `<circle class="wdx__dot" cx="${wdxK(1 / d)}" cy="61.73" r="2.5"></circle>` : '';
      expect(html).toContain(`<g class="wdx__tau" data-hl="tau"><line class="wdx__hitline" x1="36" y1="61.73" x2="186" y2="61.73"></line><line class="wdx__ref" x1="36" y1="61.73" x2="186" y2="61.73"></line>${dot}</g>`);
      const y = wdxNorm(wdEquilibrium(e, d));
      const pts = normPoints(wdNorm(e, d));
      expect(html).toContain(
        `<g class="wdx__norm" data-hl="norm"><line class="wdx__hitline" x1="230" y1="${y}" x2="380" y2="${y}"></line><polyline class="wdx__hitline" points="${pts}"></polyline><line class="wdx__ref" x1="230" y1="${y}" x2="380" y2="${y}"></line><polyline class="wdx__line" points="${pts}"></polyline></g>`,
      );
      expect(html).toContain(`<div class="wdx" data-eta="${e}" data-lam="${WD_LAMS[li]}" data-mode="${m}">`);
    }
    // 起点 τ = 10000 步：圆点在右边框上；λ = 0.01 时 τ 比训练长，没有圆点；λ = 1 时在 1000 步
    expect(render(2, 2, 0)).toContain('<circle class="wdx__dot" cx="186" cy="61.73" r="2.5"></circle>');
    expect(count(render(2, 0, 0), /wdx__dot/g)).toBe(1);
    expect(render(2, 4, 1)).toContain('<circle class="wdx__dot" cx="51" cy="61.73" r="2.5"></circle>');
    expect(render(4, 2, 0)).toContain('<circle class="wdx__dot" cx="86" cy="61.73" r="2.5"></circle>');
    // 「不乘学习率」时左边只看 λ，右边仍跟着 η
    expect(render(0, 3, 1).match(/wdx__share[^]*?<\/g>/)?.[0]).toBe(render(4, 3, 1).match(/wdx__share[^]*?<\/g>/)?.[0]);
    expect(render(0, 3, 1).match(/wdx__norm[^]*?<\/g>/)?.[0]).not.toBe(render(4, 3, 1).match(/wdx__norm[^]*?<\/g>/)?.[0]);
  });

  it('the legend pairs, and each key on one figure group and one readout row', () => {
    const html = render(2, 2, 0);
    expect(html).toContain('<g class="wdx__pair wdx__pair--line"><line class="wdx__swatch wdx__line" x1="4" y1="168" x2="16" y2="168"></line><text class="wdx__name" x="20" y="171">当前设定</text></g>');
    expect(html).toContain('<g class="wdx__pair wdx__pair--ref"><line class="wdx__swatch wdx__ref" x1="74" y1="168" x2="86" y2="168"></line><text class="wdx__name" x="90" y="171">1 − 1/e 和平衡值</text></g>');
    expect(html).toContain('<g class="wdx__pair wdx__pair--dot"><circle class="wdx__swatch wdx__dot" cx="182" cy="168" r="2.5"></circle><text class="wdx__name" x="188" y="171">k = τ</text></g>');
    for (const [ei, li, m] of [[2, 2, 0], [0, 0, 1]]) {
      const h = render(ei, li, m);
      for (const k of ['tau', 'decay', 'norm']) expect(count(h, new RegExp(`data-hl="${k}"`, 'g'))).toBe(2);
      expect(count(h, /data-hl=/g)).toBe(6);
    }
  });

  it('the readout rows carry their keys and the numbers, and the aria-label says the same', () => {
    const html = render(2, 2, 0);
    expect(['tau', 'ratio', 'last', 'init', 'end', 'eq'].map((k) => v(html, k))).toEqual([`10000${NB}步`, '1.00', '9.5%', '36.8%', '0.066', '0.071']);
    expect(html).toContain(`<p class="wdx__row-read" data-hl="tau">时间尺度 τ = 1/(ηλ) = <b data-v="tau">10000${NB}步</b>，是训练步数的 <b data-v="ratio">1.00</b> 倍</p>`);
    expect(html).toContain('<p class="wdx__row-read" data-hl="decay">最后 1000 步的更新占当前权重的 <b data-v="last">9.5%</b>，初始化还剩 <b data-v="init">36.8%</b></p>');
    expect(html).toContain('<p class="wdx__row-read" data-hl="norm">每个坐标的均方根从 0.020 走到 <b data-v="end">0.066</b>，平衡值是 <b data-v="eq">0.071</b></p>');
    expect(html).toContain('aria-label="衰减乘学习率、η = 10⁻³、λ = 0.1：τ = 10000 步，最后 1000 步的更新占 9.5%，初始化还剩 36.8%；每个坐标的均方根从 0.020 走到 0.066，平衡值 0.071"');
    const free = render(4, 4, 1);
    expect(free).toContain(`<p class="wdx__row-read" data-hl="tau">时间尺度 τ = 1/(10⁻³λ) = <b data-v="tau">1000${NB}步</b>，是训练步数的 <b data-v="ratio">0.10</b> 倍</p>`);
    expect(free).toContain(`aria-label="衰减不乘学习率、η = 3${NB}×${NB}10⁻³、λ = 1：τ = 1000 步，最后 1000 步的更新占 63.2%，初始化还剩 0.0%；每个坐标的均方根从 0.020 走到 0.067，平衡值 0.067"`);
    expect(v(render(0, 0, 0), 'tau')).toBe(`400000${NB}步`);
    expect(v(render(0, 4, 1), 'end')).toBe('0.0056');
  });

  it('every setting renders inside the panels (the norms stay in [10^−2.5, 1]), with no comment nodes', () => {
    let lo = Infinity;
    let hi = 0;
    for (const [ei, li, m] of SETTINGS) {
      const html = render(ei, li, m);
      expect(html).not.toContain('<!--');
      const e = WD_ETAS[ei];
      const d = wdDecay(e, WD_LAMS[li], m);
      for (const x of [...wdNorm(e, d), wdEquilibrium(e, d)]) {
        lo = Math.min(lo, x);
        hi = Math.max(hi, x);
      }
    }
    // 最小的是 η = 2.5 × 10⁻⁴、λ = 1、不乘学习率时的平衡值 0.0056，最大的是 η = 3 × 10⁻³、λ = 0.01、不乘学习率时的 0.67
    expect(lo).toBeCloseTo(2.5e-4 / Math.sqrt(2e-3 - 1e-6), 15);
    expect(hi).toBeCloseTo(3e-3 / Math.sqrt(2e-5 - 1e-10), 15);
  });

  it('the geometry helpers, with their guards', () => {
    expect([wdxK(0), wdxK(5000), wdxK(10000), wdxT(0), wdxT(10000)]).toEqual([36, 111, 186, 230, 380]);
    expect([wdxShare(0), wdxShare(0.5), wdxShare(1), wdxShare(WD_E)]).toEqual([130, 76, 22, 61.73]);
    expect([wdxNorm(1), wdxNorm(0.1), wdxNorm(0.01), wdxNorm(10 ** -2.5)]).toEqual([22, 65.2, 108.4, 130]);
    expect(wdxNorm(0.066)).toBe(Number((22 - (Math.log10(0.066) * 108) / 2.5).toFixed(2)));
    // 两块面板之间留出纵轴刻度的位置；最右的「10000」9px 下宽约 27.1，一半 13.6，离画板的右边还要 1.5（Task 4 的 E2E 用这个边距查出框；规划时 RX 取过 236，出了框）；「步数」不压住刻度；
    // 横轴的名字（9px）的字框到基线下 2.7，图例的字（10px）到基线上 9.7，手机上图例取 168 时两者叠了 0.2（Task 4 的 E2E 查出），隔 15 留出 2.6；图例的字框到基线下 2.7，离画板的下边还要 0.5
    expect(WDX.LX + WDX.PW + 30).toBeLessThanOrEqual(WDX.RX);
    expect(WDX.RX + WDX.PW + 13.6 + 1.5).toBeLessThanOrEqual(WDX.W);
    expect(WDX.TICK_Y - 9).toBeGreaterThan(WDX.PY + WDX.PH);
    expect(WDX.LEGEND_Y - (WDX.TICK_Y + 11)).toBeGreaterThanOrEqual(15);
    expect(WDX.LEGEND_Y + 2.7 + 0.5).toBeLessThanOrEqual(WDX.H);
    for (const bad of [-1, 10001, NaN]) {
      expect(() => wdxK(bad)).toThrow(`step ${bad} out of range`);
      expect(() => wdxT(bad)).toThrow(`step ${bad} out of range`);
    }
    for (const bad of [-0.01, 1.01, NaN]) expect(() => wdxShare(bad)).toThrow(`a share in [0, 1], got ${bad}`);
    for (const bad of [0.003, 1.01, 0, NaN]) expect(() => wdxNorm(bad)).toThrow(`a norm in [10^-2.5, 1], got ${bad}`);
  });

  it('the explorer starts at η = 10⁻³, λ = 0.1 with the decay multiplied by the learning rate, with the three slider labels and the note', () => {
    const html = renderToStaticMarkup(<WeightDecayExplorer />);
    expect(html).toContain('<figure class="viz-explorable" aria-label="AdamW 的 weight decay：拖动学习率 η 和 λ、切换衰减乘不乘学习率，看过去的更新在权重里占多少、范数怎样走到平衡值">');
    expect(html).toContain(
      '<p class="wdx__note">示意：学习率不变、没有 warmup，训练 10000 步。衰减照 torch 2.15.0 的 AdamW 写成每步先把权重乘上 1 − d：「乘学习率」时 d = ηλ；「不乘学习率」时 d = 10⁻³λ，像 1711.05101 的算法 2 那样衰减不乘学习率（那里只乘日程的系数，这里学习率不变），系数取成 η = 10⁻³ 时两种写法一样。照 2405.13698，权重可以看成初始化和过去每一步更新的指数加权平均，回看 k 步，这 k 步一共占 1 − (1 − d)ᵏ（左边的曲线），剩下的是初始化和更早的更新；横的虚线是 1 − 1/e ≈ 63.2%，曲线在 k = τ = 1/d 碰到它（圆点，τ 比训练步数长时不画）。右边照 2305.17212 的随机游走：每步的更新互不相关、和权重垂直（该文假设权重尺度不变），每个坐标的大小是 η（忽略 ε 和偏差修正），每个坐标的均方根从 0.02 起按 r² ← (1 − d)² r² + η² 走，横的虚线是平衡值 η/√(2d − d²)，d = ηλ 时就是 √(η/(2λ − ηλ²))。图里的数都由这个设定精确算出，不是在真实模型上测的。</p>',
    );
    expect([...html.matchAll(/<span>([^<]*)<\/span>/g)].map((m) => m[1])).toEqual(['学习率 η', 'λ', '衰减']);
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((m) => m[1])).toEqual(['10⁻³', '0.1', '乘学习率']);
    expect(html).toContain('data-eta="0.001" data-lam="0.1" data-mode="0"');
    expect(v(html, 'init')).toBe('36.8%');
    expect(html).not.toContain('<!--');
  });

  it('WD_PARAMS: the η, λ and decay sliders, with every step’s format', () => {
    expect(WD_PARAMS.some((q) => 'step' in q)).toBe(false);
    expect(WD_PARAMS.map((q) => [q.key, q.label, q.min, q.max, q.initial])).toEqual([
      ['e', '学习率 η', 0, 4, 2],
      ['l', 'λ', 0, 4, 2],
      ['m', '衰减', 0, 1, 0],
    ]);
    expect([0, 1, 2, 3, 4].map((i) => WD_PARAMS[0].format(i))).toEqual([`2.5${NB}×${NB}10⁻⁴`, `5${NB}×${NB}10⁻⁴`, '10⁻³', `2${NB}×${NB}10⁻³`, `3${NB}×${NB}10⁻³`]);
    expect([0, 1, 2, 3, 4].map((i) => WD_PARAMS[1].format(i))).toEqual(['0.01', '0.03', '0.1', '0.3', '1']);
    expect([0, 1].map((i) => WD_PARAMS[2].format(i))).toEqual(['乘学习率', '不乘学习率']);
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/weight-decay.test.tsx`
Expected：失败，报找不到 `../../src/components/viz/WeightDecayExplorer`（文件还不存在），`Tests  no tests`。

- [ ] **Step 3: 衰减、份量、范数和几何**

新建 `src/lib/weight-decay.ts`：

```ts
/**
 * adamw-weight-decay 的图的设定（示意）：学习率不变、没有 warmup，训练 10000 步。
 * 衰减照 torch 的 AdamW 写成每步 θ ← (1 − d)θ − η u，「乘学习率」时 d = ηλ，「不乘学习率」时 d = η_ref λ（η_ref = 10⁻³，η = 10⁻³ 时两种写法一样）。
 * 范数照 2305.17212 的随机游走：每步的更新 u 互不相关、和权重垂直（该文假设权重尺度不变）、每个坐标的均方根是 1（忽略 ε 和偏差修正），每个坐标的均方根 r 满足 r² ← (1 − d)² r² + η²
 */
export const WD_STEPS = 10000;
export const WD_EVERY = 100;
export const WD_R0 = 0.02;
export const WD_EREF = 1e-3;
export const WD_WINDOW = 1000;
/** 左边那条横的虚线：回看 τ = 1/d 步时这 τ 步的更新大约占 1 − 1/e */
export const WD_E = 1 - Math.exp(-1);
/** 三个滑块的取值：学习率 η、λ 和「衰减」的两档 */
export const WD_ETAS: readonly number[] = [2.5e-4, 5e-4, 1e-3, 2e-3, 3e-3];
export const WD_ETA_NAMES: readonly string[] = ['2.5\u00a0×\u00a010⁻⁴', '5\u00a0×\u00a010⁻⁴', '10⁻³', '2\u00a0×\u00a010⁻³', '3\u00a0×\u00a010⁻³'];
export const WD_LAMS: readonly number[] = [0.01, 0.03, 0.1, 0.3, 1];
export const WD_MODES: readonly string[] = ['乘学习率', '不乘学习率'];
export const WD_INIT = { eta: 2, lam: 2, mode: 0 } as const;

function checkEta(eta: number) {
  if (!(eta > 0 && Number.isFinite(eta))) throw new Error(`the learning rate must be a positive finite number, got ${eta}`);
}
function checkLam(lam: number) {
  if (!(lam > 0 && Number.isFinite(lam))) throw new Error(`the weight decay must be a positive finite number, got ${lam}`);
}
function checkMode(mode: number) {
  if (!(mode === 0 || mode === 1)) throw new Error(`the decay switch is 0 or 1, got ${mode}`);
}
function checkD(d: number) {
  if (!(d > 0 && d < 1)) throw new Error(`the decay per step must be in (0, 1), got ${d}`);
}

/** 每步的衰减 d：「乘学习率」（torch 的写法）是 ηλ，「不乘学习率」是 η_ref λ */
export function wdDecay(eta: number, lam: number, mode: number): number {
  checkEta(eta);
  checkLam(lam);
  checkMode(mode);
  const d = mode === 0 ? eta * lam : WD_EREF * lam;
  checkD(d);
  return d;
}

/** 回看 k 步（k = 0, 100, …, 10000）时，这 k 步的更新在当前权重里一共占多少：1 − (1 − d)^k，逐步连乘 */
export function wdShare(d: number): number[] {
  checkD(d);
  const out = [0];
  let p = 1;
  for (let k = 1; k <= WD_STEPS; k++) {
    p *= 1 - d;
    if (k % WD_EVERY === 0) out.push(1 - p);
  }
  return out;
}

/** 每个坐标的均方根范数在第 0, 100, …, 10000 步的值：从 0.02 起，r² ← (1 − d)² r² + η² */
export function wdNorm(eta: number, d: number): number[] {
  checkEta(eta);
  checkD(d);
  let r2 = WD_R0 * WD_R0;
  const out = [WD_R0];
  for (let t = 1; t <= WD_STEPS; t++) {
    r2 = (1 - d) * (1 - d) * r2 + eta * eta;
    if (t % WD_EVERY === 0) out.push(Math.sqrt(r2));
  }
  return out;
}

/** 平衡时每个坐标的均方根：r² = (1 − d)² r² + η² 的不动点 η/√(2d − d²)；d = ηλ 时就是 √(η/(2λ − ηλ²)) */
export function wdEquilibrium(eta: number, d: number): number {
  checkEta(eta);
  checkD(d);
  return eta / Math.sqrt(2 * d - d * d);
}

/** 范数的写法：两位有效数字（0.0056、0.071、0.89） */
export function wdFix(x: number): string {
  if (!(x > 0 && x < 10)) throw new Error(`a norm in (0, 10), got ${x}`);
  if (x < 0.01) return x.toFixed(4);
  if (x < 0.1) return x.toFixed(3);
  if (x < 1) return x.toFixed(2);
  return x.toFixed(1);
}

/** 图下面的读数：时间尺度 τ = 1/d（步，取整）和它是训练步数的几倍，最后 1000 步的更新和初始化在当前权重里各占多少，范数的终点和平衡值 */
export function wdReadouts(eta: number, lam: number, mode: number) {
  const d = wdDecay(eta, lam, mode);
  const share = wdShare(d);
  const norm = wdNorm(eta, d);
  const total = share[WD_STEPS / WD_EVERY];
  const tau = 1 / d;
  return {
    mode: WD_MODES[mode],
    tau: tau.toFixed(0),
    ratio: (tau / WD_STEPS).toFixed(2),
    last: `${(100 * share[WD_WINDOW / WD_EVERY]).toFixed(1)}%`,
    init: `${(100 * (1 - total)).toFixed(1)}%`,
    end: wdFix(norm[WD_STEPS / WD_EVERY]),
    eq: wdFix(wdEquilibrium(eta, d)),
  };
}

/** 图的几何：左边是回看的步数（0 到 10000）对份量（0 到 1），右边是步数对范数的对数（10⁻²·⁵ 到 1） */
export const WDX = {
  W: 400,
  H: 176,
  LX: 36,
  RX: 230,
  PW: 150,
  PY: 22,
  PH: 108,
  TOP: 0,
  BOT: -2.5,
  TICK_Y: 145,
  LEGEND_Y: 171,
} as const;

/** 左边：回看 k 步的横坐标 */
export function wdxK(k: number): number {
  if (!(k >= 0 && k <= WD_STEPS)) throw new Error(`step ${k} out of range`);
  return Number((WDX.LX + (k * WDX.PW) / WD_STEPS).toFixed(2));
}
/** 左边：份量 s 的纵坐标 */
export function wdxShare(s: number): number {
  if (!(s >= 0 && s <= 1)) throw new Error(`a share in [0, 1], got ${s}`);
  return Number((WDX.PY + (1 - s) * WDX.PH).toFixed(2));
}
/** 右边：第 t 步的横坐标 */
export function wdxT(t: number): number {
  if (!(t >= 0 && t <= WD_STEPS)) throw new Error(`step ${t} out of range`);
  return Number((WDX.RX + (t * WDX.PW) / WD_STEPS).toFixed(2));
}
/** 右边：范数 r 的纵坐标，log₁₀ r 从 0 到 −2.5（出了这个范围报错） */
export function wdxNorm(r: number): number {
  if (!(r >= 10 ** WDX.BOT && r <= 1)) throw new Error(`a norm in [10^-2.5, 1], got ${r}`);
  return Number((WDX.PY + ((WDX.TOP - Math.log10(r)) * WDX.PH) / (WDX.TOP - WDX.BOT)).toFixed(2));
}
```

图里的数都是精确的：没有噪声也没有模型，只有两条递推。份量是 $(1-d)$ 连乘一万次，范数是 Kosson 等人（2305.17212）的随机游走模型（每步的更新互不相关、每个坐标的大小是 $\eta$，忽略 $\epsilon$ 和偏差修正）下的期望平方的递推，它的闭式是该文的式 (16)，平衡值是 $\eta/\sqrt{2d - d^2}$（$d = \eta\lambda$ 时就是该文式 (18) 的 $\sqrt{\eta/(2\lambda - \eta\lambda^2)}$；表 1 写的 $\sqrt{\eta/(2\lambda)}$ 是它丢掉 $\eta\lambda^2$ 的近似）。读数里没有 libm 的函数（只有乘法、加法和 `Math.sqrt`，都是正确舍入的），Task 4 的 Python 孪生按同样的顺序算，读数逐个对上。「不乘学习率」一档的系数取 $10^{-3}$，是为了 $\eta = 10^{-3}$ 时两档一样、别的 $\eta$ 下看得出差别；它对应 1711.05101 算法 2 在学习率不变时的写法（衰减只乘日程的系数 $\eta_t$，不乘 $\alpha$）。这是示意，Task 4 的页面在提示框里写明。

- [ ] **Step 4: 组件**

新建 `src/components/viz/WeightDecayExplorer.tsx`：

```tsx
import {
  WD_E,
  WD_ETA_NAMES,
  WD_ETAS,
  WD_EVERY,
  WD_INIT,
  WD_LAMS,
  WD_MODES,
  WD_R0,
  WD_STEPS,
  WD_WINDOW,
  WDX,
  wdDecay,
  wdEquilibrium,
  wdNorm,
  wdReadouts,
  wdShare,
  wdxK,
  wdxNorm,
  wdxShare,
  wdxT,
} from '../../lib/weight-decay';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

const S_TICKS: readonly (readonly [number, string])[] = [
  [0, '0'],
  [0.5, '0.5'],
  [1, '1'],
];
const N_TICKS: readonly (readonly [number, string])[] = [
  [1, '1'],
  [0.1, '0.1'],
  [0.01, '0.01'],
];
const K_TICKS = [0, 5000, 10000];
const sharePoints = (s: number[]) => s.map((y, i) => `${wdxK(i * WD_EVERY)},${wdxShare(y)}`).join(' ');
const normPoints = (r: number[]) => r.map((y, i) => `${wdxT(i * WD_EVERY)},${wdxNorm(y)}`).join(' ');

/**
 * 左边：回看 k 步时这 k 步的更新在当前权重里一共占多少（1 − (1 − d)^k），横的虚线是 1 − 1/e，圆点是曲线在 k = τ = 1/d 碰到它的地方（τ 比训练步数长时不画）。
 * 右边：每个坐标的均方根从 0.02 起走 10000 步（对数轴），横的虚线是平衡值。
 * 联动 key：tau（1 − 1/e 的虚线、圆点和第一行读数 ↔ adamw.py 里 timescale 的 return）、decay（左边的曲线和第二行读数 ↔ adamw_step 里衰减的一行）、
 * norm（右边的曲线、平衡值的虚线和第三行读数 ↔ equilibrium_rms 的 return）。
 * 图例没有 key，三对各讲一两组：实线是两条曲线（decay、norm），虚线是 1 − 1/e 和平衡值（tau、norm），圆点是 k = τ（tau）；点亮的组里没有它讲的东西时，那一对变淡。
 */
export function DecayPlot({ ei, li, mode }: { ei: number; li: number; mode: number }) {
  const eta = WD_ETAS[ei];
  const lam = WD_LAMS[li];
  const d = wdDecay(eta, lam, mode);
  const share = wdShare(d);
  const norm = wdNorm(eta, d);
  const eq = wdEquilibrium(eta, d);
  const rd = wdReadouts(eta, lam, mode);
  const tau = 1 / d;
  const ye = wdxShare(WD_E);
  const yq = wdxNorm(eq);
  const left = WDX.LX + WDX.PW;
  const right = WDX.RX + WDX.PW;
  return (
    <div className="wdx" data-eta={eta} data-lam={lam} data-mode={mode}>
      <Board
        width={WDX.W}
        height={WDX.H}
        label={`衰减${rd.mode}、η = ${WD_ETA_NAMES[ei]}、λ = ${lam}：τ = ${rd.tau} 步，最后 ${WD_WINDOW} 步的更新占 ${rd.last}，初始化还剩 ${rd.init}；每个坐标的均方根从 0.020 走到 ${rd.end}，平衡值 ${rd.eq}`}
      >
        <text className="wdx__title" x={WDX.LX} y={WDX.PY - 6}>
          回看 k 步的更新占多少
        </text>
        <text className="wdx__title" x={WDX.RX} y={WDX.PY - 6}>
          每个坐标的均方根（对数轴）
        </text>
        <rect className="wdx__frame" x={WDX.LX} y={WDX.PY} width={WDX.PW} height={WDX.PH} />
        {S_TICKS.map(([s, t]) => (
          <g key={t}>
            <line className="wdx__grid" x1={WDX.LX} y1={wdxShare(s)} x2={left} y2={wdxShare(s)} />
            <text className="wdx__ytick" x={WDX.LX - 3} y={wdxShare(s) + 3} textAnchor="end">
              {t}
            </text>
          </g>
        ))}
        {K_TICKS.map((k) => (
          <text key={`k${k}`} className="wdx__tick" x={wdxK(k)} y={WDX.TICK_Y} textAnchor="middle">
            {String(k)}
          </text>
        ))}
        <text className="wdx__tick" x={WDX.LX + WDX.PW / 2} y={WDX.TICK_Y + 11} textAnchor="middle">
          回看的步数 k
        </text>
        <g className="wdx__share" data-hl="decay">
          <polyline className="wdx__hitline" points={sharePoints(share)} />
          <polyline className="wdx__line" points={sharePoints(share)} />
        </g>
        <g className="wdx__tau" data-hl="tau">
          <line className="wdx__hitline" x1={WDX.LX} y1={ye} x2={left} y2={ye} />
          <line className="wdx__ref" x1={WDX.LX} y1={ye} x2={left} y2={ye} />
          {tau <= WD_STEPS && <circle className="wdx__dot" cx={wdxK(tau)} cy={ye} r={2.5} />}
        </g>
        <rect className="wdx__frame" x={WDX.RX} y={WDX.PY} width={WDX.PW} height={WDX.PH} />
        {N_TICKS.map(([r, t]) => (
          <g key={t}>
            <line className="wdx__grid" x1={WDX.RX} y1={wdxNorm(r)} x2={right} y2={wdxNorm(r)} />
            <text className="wdx__ytick" x={WDX.RX - 3} y={wdxNorm(r) + 3} textAnchor="end">
              {t}
            </text>
          </g>
        ))}
        {K_TICKS.map((t) => (
          <text key={`t${t}`} className="wdx__tick" x={wdxT(t)} y={WDX.TICK_Y} textAnchor="middle">
            {String(t)}
          </text>
        ))}
        <text className="wdx__tick" x={WDX.RX + WDX.PW / 2} y={WDX.TICK_Y + 11} textAnchor="middle">
          步数
        </text>
        <g className="wdx__norm" data-hl="norm">
          <line className="wdx__hitline" x1={WDX.RX} y1={yq} x2={right} y2={yq} />
          <polyline className="wdx__hitline" points={normPoints(norm)} />
          <line className="wdx__ref" x1={WDX.RX} y1={yq} x2={right} y2={yq} />
          <polyline className="wdx__line" points={normPoints(norm)} />
        </g>
        <g className="wdx__key">
          <g className="wdx__pair wdx__pair--line">
            <line className="wdx__swatch wdx__line" x1={4} y1={WDX.LEGEND_Y - 3} x2={16} y2={WDX.LEGEND_Y - 3} />
            <text className="wdx__name" x={20} y={WDX.LEGEND_Y}>
              当前设定
            </text>
          </g>
          <g className="wdx__pair wdx__pair--ref">
            <line className="wdx__swatch wdx__ref" x1={74} y1={WDX.LEGEND_Y - 3} x2={86} y2={WDX.LEGEND_Y - 3} />
            <text className="wdx__name" x={90} y={WDX.LEGEND_Y}>
              1 − 1/e 和平衡值
            </text>
          </g>
          <g className="wdx__pair wdx__pair--dot">
            <circle className="wdx__swatch wdx__dot" cx={182} cy={WDX.LEGEND_Y - 3} r={2.5} />
            <text className="wdx__name" x={188} y={WDX.LEGEND_Y}>
              k = τ
            </text>
          </g>
        </g>
      </Board>
      <div className="wdx__read">
        <p className="wdx__row-read" data-hl="tau">
          {`时间尺度 τ = ${mode === 0 ? '1/(ηλ)' : '1/(10⁻³λ)'} = `}
          <b data-v="tau">{`${rd.tau}\u00a0步`}</b>
          {'，是训练步数的 '}
          <b data-v="ratio">{rd.ratio}</b>
          {' 倍'}
        </p>
        <p className="wdx__row-read" data-hl="decay">
          {`最后 ${WD_WINDOW} 步的更新占当前权重的 `}
          <b data-v="last">{rd.last}</b>
          {'，初始化还剩 '}
          <b data-v="init">{rd.init}</b>
        </p>
        <p className="wdx__row-read" data-hl="norm">
          {'每个坐标的均方根从 0.020 走到 '}
          <b data-v="end">{rd.end}</b>
          {'，平衡值是 '}
          <b data-v="eq">{rd.eq}</b>
        </p>
      </div>
    </div>
  );
}

/** 三个滑块：学习率 η、λ、衰减乘不乘学习率；导出给单元测试核对 */
export const WD_PARAMS = [
  { key: 'e', label: '学习率 η', min: 0, max: WD_ETAS.length - 1, initial: WD_INIT.eta, format: (v: number) => WD_ETA_NAMES[v] },
  { key: 'l', label: 'λ', min: 0, max: WD_LAMS.length - 1, initial: WD_INIT.lam, format: (v: number) => String(WD_LAMS[v]) },
  { key: 'm', label: '衰减', min: 0, max: 1, initial: WD_INIT.mode, format: (v: number) => WD_MODES[v] },
];

export default function WeightDecayExplorer() {
  return (
    <Explorable label="AdamW 的 weight decay：拖动学习率 η 和 λ、切换衰减乘不乘学习率，看过去的更新在权重里占多少、范数怎样走到平衡值" params={WD_PARAMS}>
      {({ e, l, m }) => (
        <>
          <DecayPlot ei={e} li={l} mode={m} />
          <p className="wdx__note">
            {`示意：学习率不变、没有 warmup，训练 ${WD_STEPS} 步。衰减照 torch 2.15.0 的 AdamW 写成每步先把权重乘上 1 − d：「${WD_MODES[0]}」时 d = ηλ；「${WD_MODES[1]}」时 d = 10⁻³λ，像 1711.05101 的算法 2 那样衰减不乘学习率（那里只乘日程的系数，这里学习率不变），系数取成 η = 10⁻³ 时两种写法一样。照 2405.13698，权重可以看成初始化和过去每一步更新的指数加权平均，回看 k 步，这 k 步一共占 1 − (1 − d)ᵏ（左边的曲线），剩下的是初始化和更早的更新；横的虚线是 1 − 1/e ≈ 63.2%，曲线在 k = τ = 1/d 碰到它（圆点，τ 比训练步数长时不画）。右边照 2305.17212 的随机游走：每步的更新互不相关、和权重垂直（该文假设权重尺度不变），每个坐标的大小是 η（忽略 ε 和偏差修正），每个坐标的均方根从 ${WD_R0} 起按 r² ← (1 − d)² r² + η² 走，横的虚线是平衡值 η/√(2d − d²)，d = ηλ 时就是 √(η/(2λ − ηλ²))。图里的数都由这个设定精确算出，不是在真实模型上测的。`}
          </p>
        </>
      )}
    </Explorable>
  );
}
```

两条曲线和两条横的虚线都细，各垫一条 12px 的透明粗线接指针（`tau` 一组的粗线垫在 $1 - 1/e$ 的虚线下面，圆点在虚线上）；看得见的线、圆点、刻度和图例自己不接指针。图例没有 key，三对各讲一两组：实线讲两条曲线（`decay`、`norm`），虚线讲 $1 - 1/e$ 和平衡值（`tau`、`norm`），圆点讲 $k = \tau$（`tau`）；点亮的组里没有它讲的东西时那一对变淡（CSS 用 `html[data-hl-active]:not(:has(…))`，和 13b 的 `nox__key` 一样，只是按对分开写；Task 4 的 E2E 逐对查 `opacity`）。默认的设定 $\tau = 1/(10^{-3} \times 0.1) = 10000$ 步正好等于训练步数（浮点里也正好是 10000），圆点画在左边面板的右边框上；$\lambda = 0.01$、$0.03$ 时 $\tau$ 比训练长，不画圆点。「回看的步数 k」和「步数」的基线比刻度低 11（9px 的字框高约 10.8，和 Task 1 一样）。右边的面板从 $x = 230$ 起：最右的刻度「10000」宽约 27px，面板从 236 起时它离画板的右边不到 1.5px，Task 4 的 E2E 会报出框（规划时量到过）。图例的基线在 $y = 171$，比横轴名字的基线低 15：横轴名字的字框到基线下约 2.7，图例的字到基线上约 9.7，图例取 168 时手机上两者叠了 0.2px，Task 4 的 E2E 会报「压住」（规划时量到过）。

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/weight-decay.test.tsx`
Expected：`Tests  17 passed (17)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- WeightDecayExplorer（adamw-weight-decay 的 Explorable；数据和几何在 src/lib/weight-decay.ts） ---------- */
/* 两条曲线和两条横的虚线都细：各垫一条透明的粗线接指针，看得见的线、圆点、刻度自己不接 */
/* 图例没有 key：三对各讲一两组（实线是两条曲线，虚线是 1 − 1/e 和平衡值，圆点是 k = τ），点亮的组里没有它讲的东西时那一对变淡 */
.viz-svg .wdx__name, .viz-svg .wdx__title { font-family: var(--font-sans); font-size: 10px; fill: var(--text); }
.viz-svg .wdx__ytick, .viz-svg .wdx__tick { font-size: 9px; fill: var(--text-2); }
.viz-svg .wdx__name, .viz-svg .wdx__title, .viz-svg .wdx__ytick, .viz-svg .wdx__tick { pointer-events: none; }
.wdx__frame { fill: none; stroke: var(--border); stroke-width: 1; }
.wdx__grid { stroke: var(--border); stroke-width: 1; }
.wdx__line { fill: none; stroke: var(--accent); stroke-width: 1.5; }
.wdx__ref { stroke: var(--viz-muted); stroke-width: 1.5; stroke-dasharray: 4 3; }
.wdx__dot { fill: var(--text); stroke: var(--surface); stroke-width: 1; }
.viz-svg .wdx__frame, .viz-svg .wdx__grid, .viz-svg .wdx__line, .viz-svg .wdx__ref, .viz-svg .wdx__dot, .viz-svg .wdx__swatch { pointer-events: none; }
.viz-svg .wdx__hitline, .viz-svg [data-hl-on] .wdx__hitline { fill: none; stroke: transparent; stroke-width: 12px; pointer-events: stroke; }
.viz-svg [data-hl-on] .wdx__line, .viz-svg [data-hl-on] .wdx__ref { stroke: var(--link-hl); stroke-width: 2.5px; }
.viz-svg [data-hl-on] .wdx__dot { fill: var(--link-hl); stroke: var(--text); stroke-width: 1px; }
.wdx__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.wdx__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.wdx__read b { color: var(--accent); white-space: nowrap; }
.wdx__row-read[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
html[data-hl-active]:not(:has(.wdx__share[data-hl-on], .wdx__norm[data-hl-on])) .viz-svg .wdx__pair--line { opacity: 0.25; }
html[data-hl-active]:not(:has(.wdx__tau[data-hl-on], .wdx__norm[data-hl-on])) .viz-svg .wdx__pair--ref { opacity: 0.25; }
html[data-hl-active]:not(:has(.wdx__tau[data-hl-on])) .viz-svg .wdx__pair--dot { opacity: 0.25; }
.wdx__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/weight-decay.test.tsx`，看到失败后恢复（先 `cp <文件> .superpowers/sdd/14a-logs/bak/<文件名>.bak`，看完 `cp` 回来，再 `cmp` 确认一样）。第 1 到 57 条改 `src/lib/weight-decay.ts`，第 58 到 113 条改 `src/components/viz/WeightDecayExplorer.tsx`：

`src/lib/weight-decay.ts`：

1. `const d = mode === 0 ? eta * lam : WD_EREF * lam;` 改成 `const d = mode === 0 ? WD_EREF * lam : eta * lam;`（两档对调）：`6 failed`
2. `const d = mode === 0 ? eta * lam : WD_EREF * lam;` 改成 `const d = mode === 0 ? lam : WD_EREF * lam;`（「乘学习率」时不乘 η）：`11 failed`
3. `const d = mode === 0 ? eta * lam : WD_EREF * lam;` 改成 `const d = mode === 0 ? eta * lam : eta * WD_EREF * lam;`（「不乘学习率」时也乘了 η）：`8 failed`
4. `export const WD_EREF = 1e-3;` 改成 `export const WD_EREF = 1e-4;`：`7 failed`
5. `  const d = mode === 0 ? eta * lam : WD_EREF * lam;\n  checkD(d);\n` 改成 `  const d = mode === 0 ? eta * lam : WD_EREF * lam;\n`（wdDecay 不查 d）：`1 failed`
6. `    if (k % WD_EVERY === 0) out.push(1 - p);` 改成 `    if (k % WD_EVERY === 0) out.push(p);`（画成初始化剩下的份量）：`4 failed`
7. `    if (k % WD_EVERY === 0) out.push(1 - p);` 改成 `    if (k % WD_EVERY === 1) out.push(1 - p);`（取点错开一步）：`4 failed`
8. `    p *= 1 - d;` 改成 `    p *= 1 - 2 * d;`：`4 failed`
9. `  checkD(d);\n  const out = [0];` 改成 `  const out = [0];`（wdShare 不查 d）：`1 failed`
10. `  const out = [0];\n  let p = 1;` 改成 `  const out = [1];\n  let p = 1;`（k = 0 时写成 1）：`1 failed`
11. `    r2 = (1 - d) * (1 - d) * r2 + eta * eta;` 改成 `    r2 = (1 - d) * r2 + eta * eta;`（r² 只乘一次 1 − d）：`3 failed`
12. `    r2 = (1 - d) * (1 - d) * r2 + eta * eta;` 改成 `    r2 = (1 - d) * (1 - d) * r2 + eta;`（η 不平方）：`9 failed`
13. `    r2 = (1 - d) * (1 - d) * r2 + eta * eta;` 改成 `    r2 = (1 - d) * (1 - d) * (r2 + eta * eta);`（先加更新再衰减）：`2 failed`
14. `  let r2 = WD_R0 * WD_R0;` 改成 `  let r2 = WD_R0;`（起点的 r² 写成 r）：`3 failed`
15. `    if (t % WD_EVERY === 0) out.push(Math.sqrt(r2));` 改成 `    if (t % WD_EVERY === 0) out.push(r2);`（不开方）：`9 failed`
16. `export const WD_R0 = 0.02;` 改成 `export const WD_R0 = 0.01;`：`4 failed`
17. `  return eta / Math.sqrt(2 * d - d * d);` 改成 `  return eta / Math.sqrt(2 * d);`（平衡值写成 η/√(2d)（2305.17212 表 1 的近似））：`2 failed`
18. `  return eta / Math.sqrt(2 * d - d * d);` 改成 `  return Math.sqrt(eta / (2 * d));`（平衡值写成 √(η/(2d))）：`8 failed`
19. `export function wdNorm(eta: number, d: number): number[] {\n  checkEta(eta);\n` 改成 `export function wdNorm(eta: number, d: number): number[] {\n`（wdNorm 不查 η）：`1 failed`
20. `export function wdEquilibrium(eta: number, d: number): number {\n  checkEta(eta);\n  checkD(d);\n` 改成 `export function wdEquilibrium(eta: number, d: number): number {\n  checkEta(eta);\n`（wdEquilibrium 不查 d）：`1 failed`
21. `if (!(eta > 0 && Number.isFinite(eta)))` 改成 `if (!(eta >= 0 && Number.isFinite(eta)))`：`2 failed`
22. `if (!(eta > 0 && Number.isFinite(eta)))` 改成 `if (!(eta > 0))`：`2 failed`
23. `if (!(lam > 0 && Number.isFinite(lam)))` 改成 `if (!(lam >= 0 && Number.isFinite(lam)))`：`1 failed`
24. `if (!(lam > 0 && Number.isFinite(lam)))` 改成 `if (!(lam > 0))`：`1 failed`
25. `if (!(mode === 0 || mode === 1))` 改成 `if (!(mode >= 0 && mode <= 1))`：`1 failed`
26. `if (!(d > 0 && d < 1))` 改成 `if (!(d >= 0 && d < 1))`：`2 failed`
27. `if (!(d > 0 && d < 1))` 改成 `if (!(d > 0 && d <= 1))`：`3 failed`
28. `if (!(x > 0 && x < 10))` 改成 `if (!(x >= 0 && x < 10))`：`1 failed`
29. `if (!(x > 0 && x < 10))` 改成 `if (!(x > 0 && x <= 10))`：`1 failed`
30. `  if (x < 0.01) return x.toFixed(4);` 改成 `  if (x <= 0.01) return x.toFixed(4);`：`1 failed`
31. `  if (x < 0.01) return x.toFixed(4);` 改成 `  if (x < 0.01) return x.toFixed(3);`：`3 failed`
32. `  if (x < 0.1) return x.toFixed(3);` 改成 `  if (x <= 0.1) return x.toFixed(3);`：`1 failed`
33. `  if (x < 1) return x.toFixed(2);` 改成 `  if (x <= 1) return x.toFixed(2);`：`1 failed`
34. `  return x.toFixed(1);\n}` 改成 `  return x.toFixed(2);\n}`：`1 failed`
35. `    tau: tau.toFixed(0),` 改成 `    tau: String(Math.floor(tau)),`（τ 向下取整）：`3 failed`
36. `    ratio: (tau / WD_STEPS).toFixed(2),` 改成 `    ratio: (tau / WD_STEPS).toFixed(1),`：`3 failed`
37. `    last: `${(100 * share[WD_WINDOW / WD_EVERY]).toFixed(1)}%`,` 改成 `    last: `${(100 * share[WD_WINDOW / WD_EVERY - 1]).toFixed(1)}%`,`（读第 900 步）：`3 failed`
38. `    init: `${(100 * (1 - total)).toFixed(1)}%`,` 改成 `    init: `${(100 * total).toFixed(1)}%`,`（初始化写成更新的份量）：`4 failed`
39. `    end: wdFix(norm[WD_STEPS / WD_EVERY]),` 改成 `    end: wdFix(norm[WD_STEPS / WD_EVERY - 1]),`（读第 9900 步）：`1 failed`
40. `    eq: wdFix(wdEquilibrium(eta, d)),` 改成 `    eq: wdFix(wdEquilibrium(eta, eta * lam)),`（平衡值不看「衰减」那一档）：`2 failed`
41. `export const WD_WINDOW = 1000;` 改成 `export const WD_WINDOW = 2000;`：`4 failed`
42. `export const WD_E = 1 - Math.exp(-1);` 改成 `export const WD_E = Math.exp(-1);`：`4 failed`
43. `export const WD_INIT = { eta: 2, lam: 2, mode: 0 } as const;` 改成 `export const WD_INIT = { eta: 2, lam: 3, mode: 0 } as const;`：`3 failed`
44. `'2.5\u00a0×\u00a010⁻⁴',` 改成 `'2.5 × 10⁻⁴',`（名字里不用不换行的空格）：`2 failed`
45. `return Number((WDX.LX + (k * WDX.PW) / WD_STEPS).toFixed(2));` 改成 `return Number((WDX.LX + (k * WDX.PW) / (WD_STEPS + 100)).toFixed(2));`：`3 failed`
46. `return Number((WDX.PY + (1 - s) * WDX.PH).toFixed(2));` 改成 `return Number((WDX.PY + s * WDX.PH).toFixed(2));`（份量轴上下颠倒）：`3 failed`
47. `((WDX.TOP - Math.log10(r)) * WDX.PH)` 改成 `((WDX.TOP + Math.log10(r)) * WDX.PH)`（范数轴上下颠倒）：`2 failed`
48. `if (!(k >= 0 && k <= WD_STEPS)) throw new Error(`step ${k} out of range`);` 改成 `if (!(k >= 0 && k < WD_STEPS)) throw new Error(`step ${k} out of range`);`：`7 failed`
49. `if (!(t >= 0 && t <= WD_STEPS))` 改成 `if (!(t >= 0 && t <= WD_STEPS + 100))`：`1 failed`
50. `if (!(s >= 0 && s <= 1))` 改成 `if (!(s >= 0 && s < 1))`：`7 failed`
51. `if (!(r >= 10 ** WDX.BOT && r <= 1))` 改成 `if (!(r > 10 ** WDX.BOT && r <= 1))`：`1 failed`
52. `if (!(r >= 10 ** WDX.BOT && r <= 1))` 改成 `if (!(r > 0 && r <= 1))`（范数轴的下限不查）：`1 failed`
53. `  TICK_Y: 145,` 改成 `  TICK_Y: 144,`：`1 failed`
54. `  LEGEND_Y: 171,` 改成 `  LEGEND_Y: 168,`（图例压住横轴的名字，Task 4 的 E2E 在手机上查出）：`2 failed`
55. `  LEGEND_Y: 171,` 改成 `  LEGEND_Y: 174,`（图例出了画板的下边）：`2 failed`
56. `  RX: 230,` 改成 `  RX: 214,`（两块面板挨得太近）：`3 failed`
57. `  RX: 230,` 改成 `  RX: 236,`（最右的「10000」出了画板）：`3 failed`
`src/components/viz/WeightDecayExplorer.tsx`：

58. `          回看 k 步的更新占多少\n` 改成 `          回看 k 步\n`：`1 failed`
59. `          每个坐标的均方根（对数轴）\n` 改成 `          均方根\n`：`1 failed`
60. `x={WDX.LX} y={WDX.PY - 6}>` 改成 `x={WDX.LX} y={WDX.PY - 8}>`：`1 failed`
61. `  [0.5, '0.5'],\n` 改成 ``：`1 failed`
62. `  [0.1, '0.1'],` 改成 `  [0.1, '0.10'],`：`1 failed`
63. `const K_TICKS = [0, 5000, 10000];` 改成 `const K_TICKS = [0, 5000];`：`1 failed`
64. `y={WDX.TICK_Y + 11} textAnchor="middle">\n          回看的步数 k` 改成 `y={WDX.TICK_Y + 10} textAnchor="middle">\n          回看的步数 k`（「回看的步数 k」压住刻度）：`1 failed`
65. `y={WDX.TICK_Y + 11} textAnchor="middle">\n          步数` 改成 `y={WDX.TICK_Y + 10} textAnchor="middle">\n          步数`（「步数」压住刻度）：`1 failed`
66. `x={WDX.LX - 3} y={wdxShare(s) + 3}` 改成 `x={WDX.LX - 2} y={wdxShare(s) + 3}`：`1 failed`
67. `x={WDX.RX - 3} y={wdxNorm(r) + 3}` 改成 `x={WDX.RX - 3} y={wdxNorm(r) + 4}`：`1 failed`
68. `<line className="wdx__grid" x1={WDX.RX} y1={wdxNorm(r)} x2={right} y2={wdxNorm(r)} />\n` 改成 ``（右边没有格线）：`1 failed`
69. `<rect className="wdx__frame" x={WDX.LX} y={WDX.PY} width={WDX.PW} height={WDX.PH} />` 改成 `<rect className="wdx__frame" x={WDX.LX} y={WDX.PY} width={WDX.PW} height={WDX.PH - 1} />`：`1 failed`
70. `  const left = WDX.LX + WDX.PW;` 改成 `  const left = WDX.LX + WDX.PW - 1;`：`2 failed`
71. `{tau <= WD_STEPS && ` 改成 `{tau < WD_STEPS && `（τ 正好等于训练步数时不画圆点）：`1 failed`
72. `{tau <= WD_STEPS && ` 改成 `{tau <= 2 * WD_STEPS && `（τ 比训练长时也画）：`1 failed`
73. `<circle className="wdx__dot" cx={wdxK(tau)} cy={ye} r={2.5} />` 改成 `<circle className="wdx__dot" cx={wdxK(WD_STEPS)} cy={ye} r={2.5} />`（圆点总在右边框上）：`1 failed`
74. `  const ye = wdxShare(WD_E);` 改成 `  const ye = wdxShare(0.5);`（横的虚线画在 0.5）：`1 failed`
75. `  const yq = wdxNorm(eq);` 改成 `  const yq = wdxNorm(WD_R0);`（平衡值的虚线画在起点）：`1 failed`
76. `          <line className="wdx__hitline" x1={WDX.LX} y1={ye} x2={left} y2={ye} />\n` 改成 ``（1 − 1/e 的虚线没有粗线）：`1 failed`
77. `          <polyline className="wdx__hitline" points={sharePoints(share)} />\n` 改成 ``（份量曲线没有粗线）：`1 failed`
78. `          <line className="wdx__hitline" x1={WDX.RX} y1={yq} x2={right} y2={yq} />\n` 改成 ``（平衡值的虚线没有粗线）：`1 failed`
79. `          <polyline className="wdx__hitline" points={normPoints(norm)} />\n` 改成 ``（范数曲线没有粗线）：`1 failed`
80. `<polyline className="wdx__line" points={sharePoints(share)} />` 改成 `<polyline className="wdx__line" points={sharePoints(share.map((x) => 1 - x))} />`（画成初始化的份量）：`1 failed`
81. `const normPoints = (r: number[]) => r.map((y, i) => `${wdxT(i * WD_EVERY)}` 改成 `const normPoints = (r: number[]) => r.map((y, i) => `${wdxK(i * WD_EVERY)}`（范数曲线画到左边）：`1 failed`
82. `<g className="wdx__tau" data-hl="tau">` 改成 `<g className="wdx__tau">`：`2 failed`
83. `<g className="wdx__share" data-hl="decay">` 改成 `<g className="wdx__share">`：`2 failed`
84. `<g className="wdx__norm" data-hl="norm">` 改成 `<g className="wdx__norm" data-hl="tau">`：`2 failed`
85. `<p className="wdx__row-read" data-hl="tau">` 改成 `<p className="wdx__row-read">`：`2 failed`
86. `<p className="wdx__row-read" data-hl="decay">` 改成 `<p className="wdx__row-read" data-hl="tau">`：`2 failed`
87. `<p className="wdx__row-read" data-hl="norm">` 改成 `<p className="wdx__row-read" data-hl="decay">`：`2 failed`
88. `            当前设定\n` 改成 `            当前\n`：`1 failed`
89. `            1 − 1/e 和平衡值\n` 改成 `            平衡值\n`：`1 failed`
90. `            k = τ\n` 改成 `            τ\n`：`1 failed`
91. `<line className="wdx__swatch wdx__ref" x1={74}` 改成 `<line className="wdx__swatch wdx__line" x1={74}`（虚线的图例画成实线）：`1 failed`
92. `<g className="wdx__pair wdx__pair--line">` 改成 `<g className="wdx__pair wdx__pair--ref">`（实线一对挂成虚线一对的类）：`1 failed`
93. `<g className="wdx__pair wdx__pair--dot">` 改成 `<g className="wdx__pair wdx__pair--ref">`（圆点一对挂成虚线一对的类）：`1 failed`
94. `cx={182} cy={WDX.LEGEND_Y - 3}` 改成 `cx={178} cy={WDX.LEGEND_Y - 3}`：`1 failed`
95. `<text className="wdx__name" x={188} y={WDX.LEGEND_Y}>` 改成 `<text className="wdx__name" x={192} y={WDX.LEGEND_Y}>`：`1 failed`
96. `{`时间尺度 τ = ${mode === 0 ? '1/(ηλ)' : '1/(10⁻³λ)'} = `}` 改成 `{`时间尺度 τ = ${mode === 1 ? '1/(ηλ)' : '1/(10⁻³λ)'} = `}`（两档的公式对调）：`1 failed`
97. `{`${rd.tau}\u00a0步`}` 改成 `{`${rd.tau} 步`}`：`1 failed`
98. `{'，是训练步数的 '}` 改成 `{'，是训练的 '}`：`1 failed`
99. `<b data-v="ratio">{rd.ratio}</b>` 改成 `<b data-v="ratio">{rd.tau}</b>`：`1 failed`
100. `<b data-v="last">{rd.last}</b>` 改成 `<b data-v="last">{rd.init}</b>`：`1 failed`
101. `<b data-v="end">{rd.end}</b>` 改成 `<b data-v="end">{rd.eq}</b>`：`1 failed`
102. `{'，平衡值是 '}` 改成 `{'，平衡值 '}`：`1 failed`
103. `label={`衰减${rd.mode}、` 改成 `label={`衰减${WD_MODES[0]}、`（aria-label 不跟着「衰减」那一档）：`1 failed`
104. `最后 ${WD_WINDOW} 步的更新占 ${rd.last}，初始化还剩 ${rd.init}；` 改成 `最后 ${WD_WINDOW} 步的更新占 ${rd.init}，初始化还剩 ${rd.last}；`：`1 failed`
105. `data-mode={mode}>` 改成 `data-mode={1 - mode}>`：`2 failed`
106. `label: '学习率 η'` 改成 `label: 'η'`：`2 failed`
107. `{ key: 'l', label: 'λ',` 改成 `{ key: 'l', label: 'weight decay λ',`：`2 failed`
108. `label: '衰减', min: 0, max: 1` 改成 `label: '衰减方式', min: 0, max: 1`：`2 failed`
109. `format: (v: number) => String(WD_LAMS[v]) }` 改成 `format: (v: number) => String(v) }`：`2 failed`
110. `format: (v: number) => WD_MODES[v] }` 改成 `format: (v: number) => WD_MODES[1 - v] }`：`2 failed`
111. `initial: WD_INIT.mode,` 改成 `initial: 1,`：`2 failed`
112. `max: WD_LAMS.length - 1,` 改成 `max: WD_LAMS.length,`：`1 failed`
113. `{`示意：学习率不变` 改成 `{`设定：学习率不变`（图注不写「示意」）：`1 failed`

lib 的几条是 brief 点名的「衰减乘不乘学习率」（两档对调、乘学习率时不乘 $\eta$、不乘学习率时也乘了 $\eta$）、递推里常见的错（$r^2$ 只乘一次 $1-d$、$\eta$ 不平方、先加更新再衰减、不开方）、平衡值的两种近似，以及读数、写法、几何和守卫（每个守卫的两侧都放宽或收紧一格，测试在两侧各钉了一个值）；lib 的最后四条把图例挪回 168（压住横轴的名字）、挪出画板，把右边的面板挪近和挪远；组件的几条是标题、刻度、格线、边框、圆点画不画和画在哪、两条虚线的位置、四条粗线、三个 key 在图和读数上的位置、图例的色块和名字、读数的写法、aria-label、`data-mode`、`WD_PARAMS` 的名字、写法、范围、初值和图注的「示意」。「$\eta$ 和 $\lambda$ 的滑块接反」在服务端渲染里看不出（两个滑块的初值都是下标 2），由 Task 4 的 E2E 抓。

- [ ] **Step 8: README**

`README.md`，图组件清单里 `AbsPosExplorer` 那一条的开头（13b 写的），前面插一条 `WeightDecayExplorer`（T1 的 `OptPathExplorer` 那一条在它前面）：

原文：

```yaml
  - `AbsPosExplorer`（absolute-position 的 Explorable，
```

改成：

```yaml
  - `WeightDecayExplorer`（adamw-weight-decay 的 Explorable，`client:visible`）：学习率不变、没有 warmup 的 10000 步，衰减照 `torch.optim.AdamW` 写成每步先把权重乘上 1 − d。左边是回看 k 步时这 k 步的更新在当前权重里一共占多少，即 1 − (1 − d)ᵏ（k 从 0 到 10000，每 100 步一个点），横的虚线是 1 − 1/e，圆点是 k = τ = 1/d（τ 比 10000 长时不画）；右边是每个坐标的均方根从 0.02 起按 r² ← (1 − d)² r² + η² 走 10000 步（2305.17212 的随机游走，对数轴，10^−2.5 到 1），横的虚线是平衡值 η/√(2d − d²)。三个滑块是「学习率 η」（2.5 × 10⁻⁴、5 × 10⁻⁴、10⁻³、2 × 10⁻³、3 × 10⁻³，初值 10⁻³）、「λ」（0.01、0.03、0.1、0.3、1，初值 0.1）和「衰减」（乘学习率、不乘学习率，初值乘学习率）；「乘学习率」时 d = ηλ（torch 的写法），「不乘学习率」时 d = 10⁻³λ（衰减不跟着学习率走，η = 10⁻³ 时两种一样）。三行读数：τ（步）和它是训练步数的几倍、最后 1000 步的更新和初始化各占当前权重的百分之几（一位小数）、均方根的终点和平衡值（两位有效数字）。数据和几何在 `src/lib/weight-decay.ts`（`wdDecay`、`wdShare`、`wdNorm`、`wdEquilibrium`、`wdFix`、`wdReadouts`）。滑块的参数导出成 `WD_PARAMS` 给单元测试核对。联动 key：`tau`（1 − 1/e 的虚线、圆点和第一行读数）、`decay`（左边的曲线和第二行读数）、`norm`（右边的曲线、平衡值的虚线和第三行读数）。
  - `AbsPosExplorer`（absolute-position 的 Explorable，
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  144 passed (144)`、`Tests  1411 passed (1411)`（多了 `weight-decay.test.tsx` 的 17 个）；pytest `1203 passed`（和 Task 2 之后一样）；`129 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（没有这个 venv 就跳过）
Expected：`1203 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1756 passed`、`12 skipped`（和 Task 2 之后一样，本任务没有页面）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -c "wdx__" src/styles/viz.css`
Expected：`17`（新加的一节里写了 `wdx__` 的行；开始前是 0）。

- [ ] **Step 10: 图的源文件里的措辞和缩写**

Run: `command grep -n "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少\|乘以\|单作者\|省.*倍\|慢.*倍" src/lib/weight-decay.ts src/components/viz/WeightDecayExplorer.tsx tests/unit/weight-decay.test.tsx`
Expected：没有输出。

Run: `python3 -I .superpowers/sdd/14a-logs/scripts/figabbr.py src/components/viz/WeightDecayExplorer.tsx src/lib/weight-decay.ts`
Expected：`WeightDecayExplorer.tsx []` 和 `weight-decay.ts []`。

- [ ] **Step 11: 提交**

```bash
git add src/lib/weight-decay.ts src/components/viz/WeightDecayExplorer.tsx tests/unit/weight-decay.test.tsx src/styles/viz.css README.md
git commit -m "feat: WeightDecayExplorer, adamw-weight-decay's Explorable: 10000 steps at a constant learning rate with the decay written as torch.optim.AdamW does it (the weights multiplied by 1 - d first), d = eta lambda or, with the switch, 1e-3 lambda (the decay not following the learning rate, the same at eta = 1e-3); on the left the share of the last k updates in the current weights, 1 - (1 - d)^k, with 1 - 1/e dashed and a dot at k = tau = 1/d when tau is within the run (2405.13698's reading of the weights as an exponential average); on the right the per-coordinate RMS from 0.02 under r^2 <- (1 - d)^2 r^2 + eta^2 on a log axis (2305.17212's random walk) with the equilibrium eta/sqrt(2d - d^2) dashed; sliders for eta (2.5e-4 to 3e-3, starting at 1e-3), lambda (0.01 to 1, starting at 0.1) and the switch; readouts of tau and its ratio to the run (10000 steps and 1.00 at the start), the last 1000 steps' share and what is left of the initialisation (9.5% and 36.8%), and the RMS's end and equilibrium (0.066 and 0.071); data and geometry in src/lib/weight-decay.ts with guards on both sides, WD_PARAMS exported, the keys tau, decay and norm, a unit test pinning all 50 settings' readouts (none near a rounding midpoint), the recurrence against its closed form, the ticks, lines, dot, legend pairs (each pair dimming when the lit group holds nothing it describes), readout rows and slider labels (113 mutations killed), the wdx__ CSS section and README's figure list (Vitest 144 files / 1411 tests, pytest 1203, 129 pages)"
```

---

### Task 4: adamw-weight-decay 知识点（Explorable 在 Task 3），优化器模块的第二页；sgd-momentum-adam、data-constrained-scaling 指过来

**推荐模型：** standard（解法、测试、页面、spec 照抄；data-constrained-scaling 一处、sgd-momentum-adam 两处、它的 spec 一处、README 两处各按原文替换）

**Files:**
- Create: `solutions/optimization/adamw.py`、`solutions/optimization/test_adamw.py`、`src/content/topics/optimization/adamw-weight-decay.mdx`、`tests/e2e/adamw-weight-decay.spec.ts`
- Modify: `src/content/topics/pretraining/data-constrained-scaling.mdx`（「**正则。**」一条的最后一句）、`src/content/topics/optimization/sgd-momentum-adam.mdx`（「直觉」最后一段的末尾、`related`）、`tests/e2e/sgd-momentum-adam.spec.ts`（`related` 的断言）、`README.md`（联动 key、解法清单）

**Interfaces:**
- Consumes：Task 3 的 `WeightDecayExplorer`（默认导出，`client:visible`；滑块名「学习率 η」「λ」「衰减」；联动 key `tau`、`decay`、`norm`；类名和读数的 `b[data-v]` 见 Task 3 的 Produces）和 `src/lib/weight-decay.ts` 的 `wdDecay`、`wdShare`、`wdNorm`、`wdEquilibrium`、`wdFix`、`wdReadouts`（本任务的 `figure_decay`、`figure_share`、`figure_norm`、`equilibrium_rms`、`figure_fix`、`figure_readouts` 和它们逐个对上，单元测试里的三张读数表原样抄进 pytest，守卫的话一字不差）；Task 2 的 `solutions/optimization/adam.py` 的 `_num`、`_js`、`_check_lr`、`_check_adam`（本任务的文件里各抄一份，不 import）、`sgd-momentum-adam` 页面的标题和 `related`、它的 spec 的 `related` 断言。
- Produces：
  - `solutions/optimization/adamw.py`（NumPy，必做；测试用 CPU 上的 `torch`）：region 里的 `adamw_step(theta, g, m, v, t, lr, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01, decoupled=True)`（返回新的 $\theta$、$m$、$v$；`decoupled=False` 是 Adam 加 L2）、`param_groups(params, weight_decay)`（`params` 是名字到数组的 `dict`，返回两个参数组，维数 $\ge 2$ 的衰减、其余的 `weight_decay` 是 0）、`timescale(lr, weight_decay, steps)`（返回 $\tau = 1/(\eta\lambda)$ 和 $\tau$ 除以步数）、`equilibrium_rms(lr, decay)`（$\eta/\sqrt{2d - d^2}$）；region 外的常数 `STEPS`、`EVERY`、`R0`、`EREF`、`WINDOW`、`ETAS`、`LAMS`、`MODES`，守卫 `_check_lr`、`_check_adam`、`_check_wd`（一步里的 $\lambda$ 可以是 0）、`_check_lam`（时间尺度和图里的 $\lambda$ 要是正的，和 TypeScript 的 `checkLam` 同一句话）、`_check_decay`、`_check_steps`、`_check_mode`，图的孪生 `figure_decay`、`figure_share`、`figure_norm`、`figure_fix`、`figure_readouts`。
  - 页面 `optimization/adamw-weight-decay`：标题「AdamW 与 weight decay：解耦、时间尺度与平衡范数」，`order: 2`，5 道题 `wdecay-l2`（概念）、`wdecay-ema`（概念）、`wdecay-calc`（计算）、`wdecay-compare`（对比）、`wdecay-code`（手撕）；`related: [sgd-momentum-adam]`（Task 6 在末尾加 lion-sign-descent）。
  - sgd-momentum-adam 的 `related` 末尾加本页（共 3 个），「直觉」最后一段末尾加一句指向本页；`sgd-momentum-adam.spec.ts` 的 `related` 断言跟着改。data-constrained-scaling 的「**正则。**」一条原来说 weight decay 的细节留给以后的优化器模块，改成指向本页（`related` 不变：只是答案里的一句指针）。README 的联动 key 清单在 absolute-position 的 key 前面多了本页的一段、解法清单在 `position-encoding/absolute_position.py` 前面多了 `optimization/adamw.py` 一条（都接在 Task 2 加的 sgd-momentum-adam 那一条后面）。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/optimization/test_adamw.py`：

```python
import inspect
import math

import numpy as np
import pytest
import torch

from adamw import (
    ETAS,
    LAMS,
    MODES,
    STEPS,
    _js,
    adamw_step,
    equilibrium_rms,
    figure_decay,
    figure_fix,
    figure_norm,
    figure_readouts,
    figure_share,
    param_groups,
    timescale,
)

# 和 tests/unit/weight-decay.test.tsx 的表一样：「乘学习率」时 5 个 η × 5 个 λ 的 τ / 倍数 / 最后 1000 步 / 初始化 / 均方根的终点 / 平衡值，按 η 再按 λ 排
MUL = [
    '400000/40.00/0.2%/97.5%/0.031/0.11 133333/13.33/0.7%/92.8%/0.030/0.065 40000/4.00/2.5%/77.9%/0.027/0.035 13333/1.33/7.2%/47.2%/0.020/0.020 4000/0.40/22.1%/8.2%/0.011/0.011',
    '200000/20.00/0.5%/95.1%/0.052/0.16 66667/6.67/1.5%/86.1%/0.050/0.091 20000/2.00/4.9%/60.7%/0.042/0.050 6667/0.67/13.9%/22.3%/0.028/0.029 2000/0.20/39.4%/0.7%/0.016/0.016',
    '100000/10.00/1.0%/90.5%/0.097/0.22 33333/3.33/3.0%/74.1%/0.088/0.13 10000/1.00/9.5%/36.8%/0.066/0.071 3333/0.33/25.9%/5.0%/0.041/0.041 1000/0.10/63.2%/0.0%/0.022/0.022',
    '50000/5.00/2.0%/81.9%/0.18/0.32 16667/1.67/5.8%/54.9%/0.15/0.18 5000/0.50/18.1%/13.5%/0.099/0.10 1667/0.17/45.1%/0.2%/0.058/0.058 500/0.05/86.5%/0.0%/0.032/0.032',
    '33333/3.33/3.0%/74.1%/0.26/0.39 11111/1.11/8.6%/40.7%/0.20/0.22 3333/0.33/25.9%/5.0%/0.12/0.12 1111/0.11/59.4%/0.0%/0.071/0.071 333/0.03/95.0%/0.0%/0.039/0.039',
]
FREE_TAU = '100000/10.00/1.0%/90.5% 33333/3.33/3.0%/74.1% 10000/1.00/9.5%/36.8% 3333/0.33/25.9%/5.0% 1000/0.10/63.2%/0.0%'.split(' ')
FREE_NORM = [
    '0.030/0.056 0.026/0.032 0.018/0.018 0.010/0.010 0.0056/0.0056',
    '0.051/0.11 0.046/0.065 0.034/0.035 0.020/0.020 0.011/0.011',
    '0.097/0.22 0.088/0.13 0.066/0.071 0.041/0.041 0.022/0.022',
    '0.19/0.45 0.17/0.26 0.13/0.14 0.082/0.082 0.045/0.045',
    '0.29/0.67 0.26/0.39 0.20/0.21 0.12/0.12 0.067/0.067',
]
# atol 1e-12：torch 的 addcdiv_ 先除以 √(1 − β₂ᵗ) 再加 ε、乘法也可能走 FMA，和这里的 √(v̂) 差在最后几位；20 步累积以后比 1e-14 还小
ATOL = 1e-12


def _torch_steps(opt_cls, grads, theta0, **kw):
    """用 CPU 上 float64 的 torch 优化器走 len(grads) 步，每步把 p.grad 设成给定的梯度（foreach=False 是单张量的那条路）。"""
    p = torch.tensor(theta0, dtype=torch.float64, requires_grad=True)
    opt = opt_cls([p], foreach=False, **kw)
    out = []
    for g in grads:
        p.grad = torch.tensor(g, dtype=torch.float64)
        opt.step()
        out.append(p.detach().numpy().copy())
    return out


def _grads(n=20, d=5, seed=0):
    rng = np.random.default_rng(seed)
    # 各坐标的量级差三个数量级，L2 被 √v̂ 除以后各坐标拉回得不一样，和解耦的分得开
    return [rng.standard_normal(d) * np.array([1e-3, 1e-2, 1.0, 10.0, 0.5]) for _ in range(n)]


SETS = ((1e-3, 0.9, 0.999, 1e-8, 0.01), (0.1, 0.9, 0.95, 1e-8, 0.5), (0.05, 0.5, 0.75, 1e-3, 0.1), (0.02, 0.9, 0.999, 1e-8, 0.0))


def _ours(grads, theta0, lr, b1, b2, eps, wd, decoupled):
    theta, m, v, out = theta0.copy(), np.zeros_like(theta0), np.zeros_like(theta0), []
    for t, g in enumerate(grads, 1):
        theta, m, v = adamw_step(theta, g, m, v, t, lr, b1, b2, eps, weight_decay=wd, decoupled=decoupled)
        out.append(theta)
    return out


def test_adamw_matches_torch_adamw_for_20_steps():
    theta0 = np.array([0.3, -1.2, 2.0, 0.7, -0.4])
    grads = _grads()
    for lr, b1, b2, eps, wd in SETS:
        want = _torch_steps(torch.optim.AdamW, grads, theta0, lr=lr, betas=(b1, b2), eps=eps, weight_decay=wd)
        for got, w in zip(_ours(grads, theta0, lr, b1, b2, eps, wd, True), want):
            np.testing.assert_allclose(got, w, rtol=0, atol=ATOL)
    # 默认的 weight decay 和 torch.optim.AdamW 一样是 0.01（2.12.0、2.15.0）；Adam 的默认是 0
    assert inspect.signature(adamw_step).parameters['weight_decay'].default == 0.01
    assert inspect.signature(torch.optim.AdamW).parameters['weight_decay'].default == 0.01
    assert inspect.signature(torch.optim.Adam).parameters['weight_decay'].default == 0


def test_l2_matches_torch_adam_with_weight_decay_and_the_decoupled_flag_is_adamw():
    theta0 = np.array([0.3, -1.2, 2.0, 0.7, -0.4])
    grads = _grads(seed=1)
    for lr, b1, b2, eps, wd in SETS:
        want = _torch_steps(torch.optim.Adam, grads, theta0, lr=lr, betas=(b1, b2), eps=eps, weight_decay=wd)
        for got, w in zip(_ours(grads, theta0, lr, b1, b2, eps, wd, False), want):
            np.testing.assert_allclose(got, w, rtol=0, atol=ATOL)
        # torch.optim.Adam(decoupled_weight_decay=True) 就是 AdamW（两个版本都有这个参数）
        dec = _torch_steps(torch.optim.Adam, grads, theta0, lr=lr, betas=(b1, b2), eps=eps, weight_decay=wd, decoupled_weight_decay=True)
        for got, w in zip(_ours(grads, theta0, lr, b1, b2, eps, wd, True), dec):
            np.testing.assert_allclose(got, w, rtol=0, atol=ATOL)
    # λ = 0 时两种写法一样；λ > 0 时分得开
    np.testing.assert_array_equal(_ours(grads, theta0, 0.1, 0.9, 0.95, 1e-8, 0.0, False)[-1], _ours(grads, theta0, 0.1, 0.9, 0.95, 1e-8, 0.0, True)[-1])
    assert np.abs(_ours(grads, theta0, 0.1, 0.9, 0.95, 1e-8, 0.5, False)[-1] - _ours(grads, theta0, 0.1, 0.9, 0.95, 1e-8, 0.5, True)[-1]).max() > 1e-3


def test_one_step_shrinks_first_then_takes_the_adam_step():
    # θ' = (1 − ηλ)θ − η m̂/(√v̂ + ε)：先衰减再更新，不是 (θ − η u)(1 − ηλ)
    theta, g = np.array([2.0, -1.0]), np.array([0.5, 4.0])
    lr, wd, eps = 0.1, 0.5, 0.25
    got = adamw_step(theta, g, np.zeros(2), np.zeros(2), 1, lr, 0.9, 0.999, eps, weight_decay=wd)[0]
    u = g / (np.abs(g) + eps)
    np.testing.assert_allclose(got, (1 - lr * wd) * theta - lr * u, rtol=0, atol=1e-15)
    assert np.abs(got - (theta - lr * u) * (1 - lr * wd)).max() > 1e-3
    # 衰减乘的是学习率乘 λ：只乘 λ 的话差得很远
    assert np.abs(got - ((1 - wd) * theta - lr * u)).max() > 0.5
    # L2：λθ 进了梯度，第 1 步按 (g + λθ)/(|g + λθ| + ε) 走，θ 不先乘 1 − ηλ
    g2 = g + wd * theta
    np.testing.assert_allclose(adamw_step(theta, g, np.zeros(2), np.zeros(2), 1, lr, 0.9, 0.999, eps, weight_decay=wd, decoupled=False)[0], theta - lr * g2 / (np.abs(g2) + eps), rtol=0, atol=1e-15)
    # 返回新的状态，不改调用者的数组
    m, v = np.zeros(2), np.zeros(2)
    adamw_step(theta, g, m, v, 1, lr, weight_decay=wd)
    assert theta.tolist() == [2.0, -1.0] and m.tolist() == [0.0, 0.0] and v.tolist() == [0.0, 0.0]


def test_l2_pulls_back_small_gradient_coordinates_much_harder_than_decoupled_decay():
    # 1711.05101 v3 命题 2 的机制：L2 的 λθ 被 √v̂ 除，v̂ 小（梯度小）的坐标被拉回得多；解耦的衰减两个坐标一样
    theta = np.array([1.0, 1.0])
    m, v = np.zeros(2), np.array([1e-6, 1.0])  # 梯度的量级 10⁻³ 和 1 留下的二阶矩
    t, lr, wd = 10000, 1e-3, 0.01  # t 很大，偏差修正可以忽略
    dec = theta - adamw_step(theta, np.zeros(2), m, v, t, lr, weight_decay=wd)[0]
    l2 = theta - adamw_step(theta, np.zeros(2), m, v, t, lr, weight_decay=wd, decoupled=False)[0]
    # atol 1e-15：1 − (1 − ηλ) 差在末位
    np.testing.assert_allclose(dec, [lr * wd, lr * wd], rtol=0, atol=1e-15)
    # 页面上说的「约 950 倍」：拉回的量是 9.54 × 10⁻⁴ 和 1.00 × 10⁻⁶，解耦的两个都是 10⁻⁵
    assert 950 < l2[0] / l2[1] < 960
    assert l2[0] / dec[0] > 90 and l2[1] / dec[1] < 0.2
    # SGD 上两者一样（命题 1）：torch.optim.SGD 的 weight_decay 是 L2，不带动量时等于每步先乘 1 − ηλ
    grads = _grads(seed=2)
    theta0 = np.array([0.3, -1.2, 2.0, 0.7, -0.4])
    want = _torch_steps(torch.optim.SGD, grads, theta0, lr=0.05, weight_decay=0.2)
    th = theta0.copy()
    for g, w in zip(grads, want):
        th = (1 - 0.05 * 0.2) * th - 0.05 * g
        np.testing.assert_allclose(th, w, rtol=0, atol=ATOL)


def test_with_no_data_gradient_adamw_shrinks_by_a_factor_and_l2_by_about_lr_a_step():
    # AdamW：m、v 一直是 0，权重正好是 (1 − ηλ)ᵗ θ₀；Adam 加 L2：m̂/√v̂ 约是 sign(θ)，每步缩约 η，大小权重缩得一样多，和 λ 几乎无关
    lr = 1e-3
    out = {}
    for wd in (0.1, 0.01):
        for dec in (True, False):
            th, m, v = np.array([1.0, 10.0]), np.zeros(2), np.zeros(2)
            for t in range(1, 101):
                th, m, v = adamw_step(th, np.zeros(2), m, v, t, lr, weight_decay=wd, decoupled=dec)
            out[wd, dec] = th
    np.testing.assert_allclose(out[0.1, True], (1 - lr * 0.1) ** 100 * np.array([1.0, 10.0]), rtol=0, atol=1e-14)
    assert [f'{x:.3f}' for x in out[0.1, True]] == ['0.990', '9.900']
    # 页面上说的 0.098 和 0.0998：100 步各缩了约 100η = 0.1；λ 换成 0.01 差不到 10⁻⁶
    shrink = np.array([1.0, 10.0]) - out[0.1, False]
    np.testing.assert_allclose(shrink, [0.0983, 0.0998], rtol=0, atol=1e-4)
    np.testing.assert_allclose(np.array([1.0, 10.0]) - out[0.01, False], shrink, rtol=0, atol=1e-6)


def test_the_weights_are_an_exponential_average_of_minus_u_over_lambda():
    # 2405.13698 v3 式 (6)：θ_t = (1 − ηλ)θ_{t−1} + ηλ q_t，q_t = −u_t/λ；展开以后系数加起来是 1
    rng = np.random.default_rng(3)
    grads = [rng.standard_normal(4) for _ in range(200)]
    theta0, lr, wd = np.array([1.0, -2.0, 0.5, 3.0]), 0.01, 0.4
    d = lr * wd
    # 解耦时 m、v 和 θ 无关：λ = 0 时每步走的 −η u_t 就是 λ > 0 时的那一步更新
    plain = _ours(grads, theta0, lr, 0.9, 0.999, 1e-8, 0.0, True)
    u = [-(b - a) / lr for a, b in zip([theta0] + plain[:-1], plain)]
    T = len(grads)
    coef = [d * (1 - d) ** (T - t) for t in range(1, T + 1)]
    want = (1 - d) ** T * theta0 + sum(c * (-ut / wd) for c, ut in zip(coef, u))
    # atol 1e-12：两种求和次序差在最后几位
    np.testing.assert_allclose(_ours(grads, theta0, lr, 0.9, 0.999, 1e-8, wd, True)[-1], want, rtol=0, atol=1e-12)
    assert math.isclose((1 - d) ** T + sum(coef), 1, rel_tol=0, abs_tol=1e-14)


def test_param_groups_decay_only_the_matrices_and_match_torch_with_two_groups():
    params = {'w': np.ones((3, 2)), 'b': np.ones(3), 'ln': np.ones(3), 'emb': np.ones((4, 2))}
    groups = param_groups(params, 0.1)
    assert groups == [{'params': ['w', 'emb'], 'weight_decay': 0.1}, {'params': ['b', 'ln'], 'weight_decay': 0.0}]
    assert param_groups({}, 0.1) == [{'params': [], 'weight_decay': 0.1}, {'params': [], 'weight_decay': 0.0}]
    # 换一个 λ；三维的（卷积核）衰减，标量不衰减
    assert param_groups({'k': np.ones((2, 2, 2)), 's': np.float64(1.0), 'g': np.ones(2)}, 0.3) == [{'params': ['k'], 'weight_decay': 0.3}, {'params': ['s', 'g'], 'weight_decay': 0.0}]
    # 两组交给 torch.optim.AdamW，梯度一直是 0：矩阵每步乘 1 − ηλ，一维的不动
    tp = {n: torch.tensor(p, dtype=torch.float64, requires_grad=True) for n, p in params.items()}
    opt = torch.optim.AdamW([{'params': [tp[n] for n in gr['params']], 'weight_decay': gr['weight_decay']} for gr in groups], lr=0.1, foreach=False)
    ours = {n: p.copy() for n, p in params.items()}
    state = {n: (np.zeros_like(p), np.zeros_like(p)) for n, p in params.items()}
    wd = {n: gr['weight_decay'] for gr in groups for n in gr['params']}
    for t in range(1, 11):
        for p in tp.values():
            p.grad = torch.zeros_like(p)
        opt.step()
        for n in ours:
            ours[n], *s = adamw_step(ours[n], np.zeros_like(ours[n]), *state[n], t, 0.1, weight_decay=wd[n])
            state[n] = tuple(s)
    for n in ours:
        np.testing.assert_allclose(ours[n], tp[n].detach().numpy(), rtol=0, atol=ATOL)
    np.testing.assert_allclose(ours['w'], 0.99**10 * np.ones((3, 2)), rtol=0, atol=1e-15)
    assert ours['b'].tolist() == [1.0, 1.0, 1.0]


def test_timescale_is_one_over_lr_times_lambda_and_its_fraction_of_the_run():
    assert timescale(1e-3, 0.1, 10000) == (10000.0, 1.0)
    tau, frac = timescale(3e-4, 0.1, 50000)
    assert math.isclose(tau, 1 / 3e-5, rel_tol=1e-15) and math.isclose(frac, 1 / 1.5, rel_tol=1e-15)
    # 2505.13738 v2 式 (2)：τ = B/(ηλD)，步数是 D/B（这里 B 是 512 个 2048 token 的序列，D 约 1050 亿 token，走 10⁵ 步）
    B = 512 * 2048
    D = B * 10**5
    assert math.isclose(timescale(2e-3, 0.1, D // B)[1], B / (2e-3 * 0.1 * D), rel_tol=1e-15)
    # 学习率和 λ 各换一个值；η 翻倍时 τ 减半
    assert timescale(2e-3, 0.1, 10000)[0] == pytest.approx(5000, rel=1e-15, abs=0)
    assert timescale(1e-3, 0.4, 10000)[0] == pytest.approx(2500, rel=1e-15, abs=0)


def test_equilibrium_rms_is_the_fixed_point_and_the_closed_form_of_2305_17212():
    for lr, d in ((1e-3, 1e-4), (3e-3, 3e-3), (0.1, 0.3)):
        q = equilibrium_rms(lr, d)
        assert math.isclose((1 - d) ** 2 * q * q + lr * lr, q * q, rel_tol=1e-14)
        # 式 (16)：r_t² = aᵗ r₀² + η²(1 − aᵗ)/(1 − a)，a = (1 − d)²；1 − a = 2d − d²
        a = (1 - d) ** 2
        r = figure_norm(lr, d)
        for i in (1, 10, 100):
            assert math.isclose(r[i], math.sqrt(a ** (i * 100) * 0.0004 + lr * lr * (1 - a ** (i * 100)) / (1 - a)), rel_tol=1e-12)
    # d = ηλ 时是 √(η/(2λ − ηλ²))（式 (18)），比表 1 的 √(η/(2λ)) 大一点
    for lr, wd in ((1e-3, 0.1), (3e-3, 1), (0.1, 3)):
        assert math.isclose(equilibrium_rms(lr, lr * wd), math.sqrt(lr / (2 * wd - lr * wd * wd)), rel_tol=1e-14)
        assert equilibrium_rms(lr, lr * wd) > math.sqrt(lr / (2 * wd))
    assert math.isclose(equilibrium_rms(0.1, 0.3), 0.1 / math.sqrt(0.51), rel_tol=1e-15)


def test_the_numbers_of_the_calc_and_compare_answers():
    # 计算题：一行 C = 4096 个数、η = 10⁻³、λ = 0.1，范数 4.53（√(4.096/0.19999) = 4.5256），每个坐标 0.0707
    C, lr, wd = 4096, 1e-3, 0.1
    rms = equilibrium_rms(lr, lr * wd)
    assert round(math.sqrt(C) * rms, 2) == 4.53 and round(rms, 4) == 0.0707
    # 转角 √(2d − d²) = 0.0141 弧度、0.81°；表 1 带动量的 √(2ηλ(1 − β₁)/(1 + β₁))，β₁ = 0.9 时 3.24 × 10⁻³ 弧度、0.19°
    turn = math.sqrt(2 * lr * wd - (lr * wd) ** 2)
    assert round(turn, 4) == 0.0141 and round(math.degrees(turn), 2) == 0.81
    turn1 = math.sqrt(2 * lr * wd * (1 - 0.9) / (1 + 0.9))
    assert round(turn1, 5) == 0.00324 and round(math.degrees(turn1), 2) == 0.19
    # η 翻倍范数是 6.40，λ 翻倍是 3.20，哪个翻倍转角都是 0.0200、时间尺度都是 5000 步
    assert round(math.sqrt(C) * equilibrium_rms(2 * lr, 2 * lr * wd), 2) == 6.40
    assert round(math.sqrt(C) * equilibrium_rms(lr, 2 * lr * wd), 2) == 3.20
    assert round(math.sqrt(4 * lr * wd - (2 * lr * wd) ** 2), 4) == 0.0200
    assert round(timescale(2 * lr, wd, 10000)[0]) == round(timescale(lr, 2 * wd, 10000)[0]) == 5000
    # 概念题：η = 3 × 10⁻⁴、λ = 0.1 时是 33333 步
    assert round(timescale(3e-4, 0.1, 10000)[0]) == 33333
    # 对比题：转角在默认、乘学习率且 η = 3 × 10⁻³、不乘学习率时是 0.014、0.024、0.014
    assert [round(math.sqrt(2 * d - d * d), 3) for d in (1e-4, 3e-4, 1e-4)] == [0.014, 0.024, 0.014]
    # 不乘学习率时平衡值是默认的 3 倍（d 不变，和 η 成正比），乘学习率时约 √3 倍（多出 √((2 − 10⁻⁴)/(2 − 3 × 10⁻⁴)) − 1 ≈ 5 × 10⁻⁵）
    base = equilibrium_rms(1e-3, 1e-4)
    assert math.isclose(equilibrium_rms(3e-3, 1e-4) / base, 3, rel_tol=1e-14)
    assert math.isclose(equilibrium_rms(3e-3, 3e-4) / base, math.sqrt(3), rel_tol=1e-4)


def test_a_random_walk_of_sign_updates_reaches_the_equilibrium_rms():
    # β₁ = β₂ = 0、ε = 0 时 Adam 的更新正好是 sign(g)；梯度的符号随机、和权重无关，每个坐标就是每步 ±η 的随机游走
    rng = np.random.default_rng(4)
    C, lr, wd = 20000, 0.01, 1.0
    theta, m, v = np.full(C, 0.02), np.zeros(C), np.zeros(C)
    rms = {}
    for t in range(1, 3001):
        g = rng.integers(0, 2, C) * 2.0 - 1.0
        theta, m, v = adamw_step(theta, g, m, v, t, lr, 0.0, 0.0, 0.0, weight_decay=wd)
        if t in (50, 3000):
            rms[t] = math.sqrt(float(np.mean(theta * theta)))
    d = lr * wd
    a = (1 - d) ** 2
    # 2 万个坐标的均方，相对的标准差约 √(2/C) = 1%，均方根约 0.5%；2% 的容差约是 4 倍
    assert math.isclose(rms[50], math.sqrt(a**50 * 0.0004 + lr * lr * (1 - a**50) / (1 - a)), rel_tol=0.02)
    assert math.isclose(rms[3000], equilibrium_rms(lr, d), rel_tol=0.02)
    # 平衡值 0.071 离起点 0.02 和不衰减时的 √(0.0004 + 3000η²) = 0.55 都很远
    assert equilibrium_rms(lr, d) == pytest.approx(0.0709, abs=5e-5)


def test_the_guards_on_both_sides_with_typescript_number_printing():
    ok = dict(theta=np.zeros(1), g=[1.0], m=np.zeros(1), v=np.zeros(1))
    assert adamw_step(t=np.int64(3), lr=0.1, weight_decay=0.0, **ok)[0].shape == (1,)
    assert adamw_step(np.zeros(0), [], np.zeros(0), np.zeros(0), 1, 0.1)[0].shape == (0,)
    for bad, s in ((0, '0'), (-1e-3, '-0.001'), (math.inf, 'Infinity'), (math.nan, 'NaN'), (True, 'True')):
        with pytest.raises(ValueError, match=f'^the learning rate must be a positive finite number, got {s}$'):
            adamw_step(t=1, lr=bad, **ok)
    for bad, s in ((0, '0'), (1.5, '1.5'), (math.inf, 'Infinity'), (True, 'True')):
        with pytest.raises(ValueError, match=f'^the step t must be a positive integer, got {s}$'):
            adamw_step(t=bad, lr=0.1, **ok)
    with pytest.raises(ValueError, match=r'^beta1 and beta2 must be in \[0, 1\), got 1 and 0.999$'):
        adamw_step(t=1, lr=0.1, beta1=1, **ok)
    with pytest.raises(ValueError, match=r'^beta1 and beta2 must be in \[0, 1\), got 0.9 and -0.5$'):
        adamw_step(t=1, lr=0.1, beta2=-0.5, **ok)
    with pytest.raises(ValueError, match='^eps must be a non-negative finite number, got -1e-8$'):
        adamw_step(t=1, lr=0.1, eps=-1e-8, **ok)
    # λ = 0 能过（不衰减的那一组），负的、无穷、NaN 和 True 报错
    for bad, s in ((-0.1, '-0.1'), (math.inf, 'Infinity'), (math.nan, 'NaN'), (True, 'True')):
        with pytest.raises(ValueError, match=f'^the weight decay must be a non-negative finite number, got {s}$'):
            adamw_step(t=1, lr=0.1, weight_decay=bad, **ok)
        with pytest.raises(ValueError, match=f'^the weight decay must be a non-negative finite number, got {s}$'):
            adamw_step(t=1, lr=0.1, weight_decay=bad, decoupled=False, **ok)
    # timescale：λ 要是正的，步数是正整数
    assert timescale(1e-3, 1e-12, 1)[0] == pytest.approx(1e15, rel=1e-15, abs=0)
    for bad, s in ((0, '0'), (-0.1, '-0.1'), (math.inf, 'Infinity')):
        with pytest.raises(ValueError, match=f'^the weight decay must be a positive finite number, got {s}$'):
            timescale(1e-3, bad, 100)
    for bad, s in ((0, '0'), (2.5, '2.5'), (math.inf, 'Infinity'), (True, 'True')):
        with pytest.raises(ValueError, match=f'^the number of steps must be a positive integer, got {s}$'):
            timescale(1e-3, 0.1, bad)
    with pytest.raises(ValueError, match='^the learning rate must be a positive finite number, got 0$'):
        timescale(0, 0.1, 100)
    # equilibrium_rms：d 在 (0, 1) 里
    assert equilibrium_rms(1e-3, 0.999999) > 0
    for bad, s in ((0, '0'), (1, '1'), (math.nan, 'NaN'), (-0.5, '-0.5')):
        with pytest.raises(ValueError, match=rf'^the decay per step must be in \(0, 1\), got {s}$'):
            equilibrium_rms(1e-3, bad)
    with pytest.raises(ValueError, match='^the learning rate must be a positive finite number, got -1$'):
        equilibrium_rms(-1, 0.1)
    # _js 和 TypeScript 的 String 一样
    assert [_js(x) for x in (1e-8, 1e-6, 1e21, 2.0, -0.0, np.float64(0.25), np.int64(7))] == ['1e-8', '0.000001', '1e+21', '2', '0', '0.25', '7']


def test_the_figure_twins_guards_match_src_lib_weight_decay_ts():
    assert figure_decay(0.5, 1.9, 0) == pytest.approx(0.95, rel=1e-15, abs=0)
    assert figure_decay(2e-3, 0.1, 1) == 1e-3 * 0.1
    for bad, s in ((0, '0'), (-1e-3, '-0.001'), (math.inf, 'Infinity'), (math.nan, 'NaN')):
        with pytest.raises(ValueError, match=f'^the learning rate must be a positive finite number, got {s}$'):
            figure_decay(bad, 0.1, 0)
        with pytest.raises(ValueError, match=f'^the learning rate must be a positive finite number, got {s}$'):
            figure_norm(bad, 0.1)
    for bad, s in ((0, '0'), (-0.1, '-0.1'), (math.inf, 'Infinity'), (math.nan, 'NaN')):
        with pytest.raises(ValueError, match=f'^the weight decay must be a positive finite number, got {s}$'):
            figure_decay(1e-3, bad, 0)
    for bad, s in ((2, '2'), (-1, '-1'), (0.5, '0.5'), (math.nan, 'NaN'), (True, 'True')):
        with pytest.raises(ValueError, match=f'^the decay switch is 0 or 1, got {s}$'):
            figure_decay(1e-3, 0.1, bad)
    for args, s in (((1, 1, 0), '1'), ((1e-3, 1000, 1), '1'), ((2, 1, 0), '2')):
        with pytest.raises(ValueError, match=rf'^the decay per step must be in \(0, 1\), got {s}$'):
            figure_decay(*args)
    for bad, s in ((0, '0'), (1, '1'), (-0.1, '-0.1'), (math.nan, 'NaN')):
        with pytest.raises(ValueError, match=rf'^the decay per step must be in \(0, 1\), got {s}$'):
            figure_share(bad)
        with pytest.raises(ValueError, match=rf'^the decay per step must be in \(0, 1\), got {s}$'):
            figure_norm(1e-3, bad)
    assert len(figure_share(0.999999)) == 101
    assert [figure_fix(x) for x in (0.00559, 0.0099, 0.01, 0.0661, 0.0995, 0.1, 0.894, 0.999, 1, 9.94, 1e-6)] == ['0.0056', '0.0099', '0.010', '0.066', '0.100', '0.10', '0.89', '1.00', '1.0', '9.9', '0.0000']
    for bad, s in ((0, '0'), (-0.1, '-0.1'), (10, '10'), (math.inf, 'Infinity'), (math.nan, 'NaN')):
        with pytest.raises(ValueError, match=rf'^a norm in \(0, 10\), got {s}$'):
            figure_fix(bad)


def test_the_figure_readouts_equal_src_lib_weight_decay_ts_at_every_setting():
    line = lambda r: f"{r['tau']}/{r['ratio']}/{r['last']}/{r['init']}/{r['end']}/{r['eq']}"
    for ei, e in enumerate(ETAS):
        assert ' '.join(line(figure_readouts(e, lam, 0)) for lam in LAMS) == MUL[ei]
        assert [line(figure_readouts(e, lam, 1)) for lam in LAMS] == [f'{t}/{n}' for t, n in zip(FREE_TAU, FREE_NORM[ei].split(' '))]
        for lam in LAMS:
            assert [figure_readouts(e, lam, m)['mode'] for m in (0, 1)] == list(MODES)
    # 份量是 1 − (1 − d)^k（toBeCloseTo 一样的理由：连乘一万次和一次乘方差在末几位），第 0 点是 0、第 1 点是 100 步
    s = figure_share(1e-3)
    assert s[0] == 0 and len(s) == 101
    assert math.isclose(s[1], 1 - 0.999**100, rel_tol=1e-12) and math.isclose(s[100], 1 - 0.999**STEPS, rel_tol=1e-12)
    assert figure_norm(1e-3, 1e-4)[0] == 0.02


def test_no_readout_sits_near_a_rounding_midpoint():
    mid = lambda x, k: abs((x * 10**k) % 1 - 0.5)
    dec = lambda x: 4 if x < 0.01 else 3 if x < 0.1 else 2 if x < 1 else 1
    tau = pct = norm = 1.0
    for e in ETAS:
        for lam in LAMS:
            for mode in (0, 1):
                d = figure_decay(e, lam, mode)
                s = figure_share(d)
                tau = min(tau, mid(1 / d, 0), mid(1 / d / STEPS, 2))
                pct = min(pct, mid(100 * s[10], 1), mid(100 * (1 - s[100]), 1))
                for x in (float(figure_norm(e, d)[100]), equilibrium_rms(e, d)):
                    norm = min(norm, mid(x, dec(x)))
    # 和 TypeScript 的同一个测试一样：最近的 τ 和倍数离中点 1/6 个末位，百分比 0.003 个末位，范数 0.0075 个末位
    assert tau > 0.1 and pct > 0.002 and norm > 0.005
```

- [ ] **Step 2: 跑 pytest，确认失败**

Run: `npm run test:py -- solutions/optimization/test_adamw.py`
Expected：收集时报 `ModuleNotFoundError: No module named 'adamw'`（`1 error`）。

- [ ] **Step 3: 解法**

新建 `solutions/optimization/adamw.py`：

```python
"""AdamW 和 Adam 加 L2 的一步（adamw-weight-decay 的手撕题）：照 `torch.optim.AdamW` 和 `torch.optim.Adam(weight_decay=...)`（2.12.0 和 2.15.0 的写法一样）的式子，NumPy。

图的 TypeScript 孪生是 src/lib/weight-decay.ts，figure_readouts 和它的 wdReadouts 逐个对上。
"""
import decimal
import math
import numbers

import numpy as np

STEPS, EVERY, R0, EREF, WINDOW = 10000, 100, 0.02, 1e-3, 1000  # 图的设定：训练 10000 步、每 100 步一个点、均方根从 0.02 起、「不乘学习率」的系数、最后 1000 步
ETAS = (2.5e-4, 5e-4, 1e-3, 2e-3, 3e-3)
LAMS = (0.01, 0.03, 0.1, 0.3, 1)
MODES = ('乘学习率', '不乘学习率')


def _num(x):
    """和 TypeScript 的 number 对应：int、float 和 NumPy 的数都算，bool 不算"""
    return isinstance(x, numbers.Real) and not isinstance(x, (bool, np.bool_))


def _js(x):
    """标量按 TypeScript 的 String(x) 打印（NaN、Infinity、2 而不是 2.0、1e-8 而不是 1e-08），错误信息和 src/lib/weight-decay.ts 的一样"""
    if not _num(x):
        return repr(x)
    x = float(x)
    if math.isnan(x):
        return 'NaN'
    if math.isinf(x):
        return 'Infinity' if x > 0 else '-Infinity'
    # repr 给出最短的能还原的数字，和 JavaScript 的一样；小数点和指数照 ECMAScript 的 Number::toString 放
    t = decimal.Decimal(repr(abs(x))).normalize().as_tuple()
    d = ''.join(map(str, t.digits))
    k, n = len(d), len(d) + t.exponent
    if k <= n <= 21:
        out = d + '0' * (n - k)
    elif 0 < n <= 21:
        out = f'{d[:n]}.{d[n:]}'
    elif -6 < n <= 0:
        out = '0.' + '0' * -n + d
    else:
        out = d[0] + (f'.{d[1:]}' if k > 1 else '') + f'e{"+" if n > 0 else "-"}{abs(n - 1)}'
    return ('-' if x < 0 else '') + out


def _check_lr(lr):
    if not (_num(lr) and lr > 0 and math.isfinite(lr)):
        raise ValueError(f'the learning rate must be a positive finite number, got {_js(lr)}')


def _check_adam(t, beta1, beta2, eps):
    if not (_num(t) and math.isfinite(t) and t == int(t) and t >= 1):
        raise ValueError(f'the step t must be a positive integer, got {_js(t)}')
    if not (_num(beta1) and _num(beta2) and 0 <= beta1 < 1 and 0 <= beta2 < 1):
        raise ValueError(f'beta1 and beta2 must be in [0, 1), got {_js(beta1)} and {_js(beta2)}')
    if not (_num(eps) and eps >= 0 and math.isfinite(eps)):
        raise ValueError(f'eps must be a non-negative finite number, got {_js(eps)}')


def _check_wd(weight_decay):
    """一步里的 weight decay 可以是 0（不衰减的那一组参数）"""
    if not (_num(weight_decay) and weight_decay >= 0 and math.isfinite(weight_decay)):
        raise ValueError(f'the weight decay must be a non-negative finite number, got {_js(weight_decay)}')


def _check_lam(lam):
    """时间尺度和图里的 λ 要是正的（λ = 0 时 τ 是无穷大）"""
    if not (_num(lam) and lam > 0 and math.isfinite(lam)):
        raise ValueError(f'the weight decay must be a positive finite number, got {_js(lam)}')


def _check_decay(d):
    if not (_num(d) and 0 < d < 1):
        raise ValueError(f'the decay per step must be in (0, 1), got {_js(d)}')


def _check_steps(steps):
    if not (_num(steps) and math.isfinite(steps) and steps == int(steps) and steps >= 1):
        raise ValueError(f'the number of steps must be a positive integer, got {_js(steps)}')


# @region:main
def adamw_step(theta, g, m, v, t, lr, beta1=0.9, beta2=0.999, eps=1e-8,
               weight_decay=0.01, decoupled=True):
    # @step:1 两种 weight decay 都在 Adam 的矩更新之前
    _check_lr(lr)
    _check_adam(t, beta1, beta2, eps)
    _check_wd(weight_decay)
    g = np.asarray(g, dtype=float)
    if decoupled:
        # ⚠️ torch 乘了学习率；1711.05101 的算法 2 不乘
        theta = theta * (1 - lr * weight_decay)  # @hl:decay
    else:
        # 💡 L2 为什么不等于衰减？λθ 下面也被 √v̂ 除
        g = g + weight_decay * theta
    # @step:2 再走一步 Adam，和 torch.optim.Adam 一样
    m = beta1 * m + (1 - beta1) * g
    v = beta2 * v + (1 - beta2) * g * g
    m_hat, v_hat = m / (1 - beta1**t), v / (1 - beta2**t)
    return theta - lr * m_hat / (np.sqrt(v_hat) + eps), m, v


def param_groups(params, weight_decay):
    # @step:3 一维的参数（偏置、归一化层的增益）不衰减
    decay = [n for n, p in params.items() if np.ndim(p) >= 2]
    rest = [n for n, p in params.items() if np.ndim(p) < 2]
    return [{'params': decay, 'weight_decay': weight_decay},
            {'params': rest, 'weight_decay': 0.0}]


def timescale(lr, weight_decay, steps):
    # @step:4 每步乘 1 − ηλ，τ = 1/(ηλ) 步，再除以训练的步数
    _check_lr(lr)
    _check_lam(weight_decay)
    _check_steps(steps)
    tau = 1 / (lr * weight_decay)
    return tau, tau / steps  # @hl:tau


def equilibrium_rms(lr, decay):
    # @step:5 r² ← (1 − d)² r² + η² 的不动点，每个坐标
    _check_lr(lr)
    _check_decay(decay)
    return lr / math.sqrt(2 * decay - decay * decay)  # @hl:norm
# @endregion


def _check_mode(mode):
    if mode not in (0, 1) or isinstance(mode, (bool, np.bool_)):
        raise ValueError(f'the decay switch is 0 or 1, got {_js(mode)}')


def figure_decay(eta, lam, mode):
    """每步的衰减 d：mode 0 是 ηλ（torch 的写法），1 是 10⁻³λ，和 wdDecay 一样。"""
    _check_lr(eta)
    _check_lam(lam)
    _check_mode(mode)
    d = eta * lam if mode == 0 else EREF * lam
    _check_decay(d)
    return d


def figure_share(d):
    """回看 k 步（k = 0, 100, …, 10000）时这 k 步的更新占多少：1 − (1 − d)^k，逐步连乘，和 wdShare 一样。"""
    _check_decay(d)
    out, p = [0.0], 1.0
    for k in range(1, STEPS + 1):
        p *= 1 - d
        if k % EVERY == 0:
            out.append(1 - p)
    return np.array(out)


def figure_norm(eta, d):
    """每个坐标的均方根在第 0, 100, …, 10000 步的值：从 0.02 起 r² ← (1 − d)² r² + η²，和 wdNorm 一样。"""
    _check_lr(eta)
    _check_decay(d)
    r2, out = R0 * R0, [R0]
    for t in range(1, STEPS + 1):
        r2 = (1 - d) * (1 - d) * r2 + eta * eta
        if t % EVERY == 0:
            out.append(math.sqrt(r2))
    return np.array(out)


def figure_fix(x):
    """两位有效数字，和 wdFix 一样。"""
    if not (_num(x) and 0 < x < 10):
        raise ValueError(f'a norm in (0, 10), got {_js(x)}')
    if x < 0.01:
        return f'{x:.4f}'
    if x < 0.1:
        return f'{x:.3f}'
    if x < 1:
        return f'{x:.2f}'
    return f'{x:.1f}'


def figure_readouts(eta, lam, mode):
    """WeightDecayExplorer 的读数：和 src/lib/weight-decay.ts 的 wdReadouts 一样（τ 和平衡值用上面 region 里的 timescale、equilibrium_rms 算）。"""
    d = figure_decay(eta, lam, mode)
    share = figure_share(d)
    tau, ratio = timescale(eta if mode == 0 else EREF, lam, STEPS)
    return {
        'mode': MODES[mode],
        'tau': f'{tau:.0f}',
        'ratio': f'{ratio:.2f}',
        'last': f'{100 * share[WINDOW // EVERY]:.1f}%',
        'init': f'{100 * (1 - share[STEPS // EVERY]):.1f}%',
        'end': figure_fix(float(figure_norm(eta, d)[STEPS // EVERY])),
        'eq': figure_fix(equilibrium_rms(eta, d)),
    }
```

`adamw_step` 照 `torch` 2.12.0 和 2.15.0 的 `torch.optim.AdamW` 单张量写法（CPU 上默认 `foreach=False` 时走的那一支）：先 `param.mul_(1 - lr * weight_decay)`，再更新 $m$、$v$，后面和 `torch.optim.Adam` 一样；`torch.optim.Adam` 的 `weight_decay` 是把 `weight_decay * param` 加进梯度（L2），`decoupled_weight_decay=True` 时走 AdamW 的那一支（规划时读了两个版本的源码，没有差别）。1711.05101 v3 的算法 2 第 12 行是 $\theta_t \leftarrow \theta_{t-1} - \eta_t(\alpha\,\hat m_t/(\sqrt{\hat v_t}+\epsilon) + \lambda\theta_{t-1})$，其中 $\eta_t$ 是日程的系数、$\alpha$ 是学习率，所以论文的衰减不乘学习率，这是 ⚠️ 那一行注释说的事；页面上为了不和学习率 $\eta$ 撞名，把日程的系数记作 $c_t$。`param_groups` 只按维数分（一维的偏置和归一化层的增益不衰减；2502.15938 v2 的附录写的是 LayerNorm 层不加 weight decay，`OLMo 2` 连嵌入也不衰减，嵌入是二维的，按维数分不出来，页面的第五条要点提了它）。测试拿 float64 在 CPU 上跑 `torch`，误差在 $10^{-12}$ 以内。

- [ ] **Step 4: 跑 pytest，确认通过**

Run: `npm run test:py -- solutions/optimization/test_adamw.py`，再用 `/private/tmp/p8d-t215/bin/python -m pytest solutions/optimization/test_adamw.py` 跑一次（没有这个 venv 就跳过）
Expected：两次都是 `15 passed`（`torch` 2.12.0 和 2.15.0）。跑完 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/optimization/test_adamw.py -o addopts= -q`，看到失败后恢复（先 `cp solutions/optimization/adamw.py .superpowers/sdd/14a-logs/bak/adamw.py.bak`，看完 `cp` 回来，再 `cmp`；每次跑之前清掉 `__pycache__`）。都改 `solutions/optimization/adamw.py`：

`solutions/optimization/adamw.py`：

1. `theta = theta * (1 - lr * weight_decay)  # @hl:decay` 改成 `theta = theta * (1 - weight_decay)  # @hl:decay`（衰减不乘学习率（1711.05101 算法 2 的写法））：`8 failed`
2. `theta = theta * (1 - lr * weight_decay)  # @hl:decay` 改成 `theta = theta * (1 - lr * lr * weight_decay)  # @hl:decay`（衰减乘了两次学习率）：`8 failed`
3. `theta = theta * (1 - lr * weight_decay)  # @hl:decay` 改成 `theta = theta - lr * weight_decay  # @hl:decay`（减去 ηλ 而不是按比例缩）：`7 failed`
4. `        theta = theta * (1 - lr * weight_decay)  # @hl:decay\n    else:\n        # 💡 L2 为什么不等于衰减？λθ 下面也被 √v̂ 除\n        g = g + weight_decay * theta\n    # @step:2 再走一步 Adam，和 torch.optim.Adam 一样\n    m = beta1 * m + (1 - beta1) * g\n    v = beta2 * v + (1 - beta2) * g * g\n    m_hat, v_hat = m / (1 - beta1**t), v / (1 - beta2**t)\n    return theta - lr * m_hat / (np.sqrt(v_hat) + eps), m, v` 改成 `        pass  # @hl:decay\n    else:\n        # 💡 L2 为什么不等于衰减？λθ 下面也被 √v̂ 除\n        g = g + weight_decay * theta\n    # @step:2 再走一步 Adam，和 torch.optim.Adam 一样\n    m = beta1 * m + (1 - beta1) * g\n    v = beta2 * v + (1 - beta2) * g * g\n    m_hat, v_hat = m / (1 - beta1**t), v / (1 - beta2**t)\n    theta = theta - lr * m_hat / (np.sqrt(v_hat) + eps)\n    return (theta * (1 - lr * weight_decay) if decoupled else theta), m, v`（先走 Adam 的一步再衰减）：`4 failed`
5. `theta = theta * (1 - lr * weight_decay)  # @hl:decay` 改成 `g = g + weight_decay * theta  # @hl:decay`（解耦的一档也写成 L2）：`8 failed`
6. `        g = g + weight_decay * theta\n` 改成 `        theta = theta * (1 - lr * weight_decay)\n`（L2 的一档也写成解耦的衰减）：`4 failed`
7. `        g = g + weight_decay * theta\n` 改成 `        g = g + lr * weight_decay * theta\n`（L2 的梯度乘了学习率）：`4 failed`
8. `    if decoupled:\n` 改成 `    if not decoupled:\n`（两档对调）：`8 failed`
9. `    m = beta1 * m + (1 - beta1) * g\n` 改成 `    m = beta1 * m + (1 - beta2) * g\n`：`5 failed`
10. `    v = beta2 * v + (1 - beta2) * g * g\n` 改成 `    v = beta2 * v + (1 - beta2) * np.abs(g)\n`：`5 failed`
11. `m_hat, v_hat = m / (1 - beta1**t), v / (1 - beta2**t)` 改成 `m_hat, v_hat = m, v`（没有偏差修正）：`4 failed`
12. `(np.sqrt(v_hat) + eps)` 改成 `np.sqrt(v_hat + eps)`（ε 放进根号）：`5 failed`
13. `    g = np.asarray(g, dtype=float)\n` 改成 ``（不转成数组）：`1 failed`
14. `if np.ndim(p) >= 2]` 改成 `if np.ndim(p) >= 1]`（一维的参数也衰减）：`1 failed`
15. `if np.ndim(p) < 2]` 改成 `if np.ndim(p) <= 2]`（矩阵也进了不衰减的一组）：`1 failed`
16. `{'params': rest, 'weight_decay': 0.0}` 改成 `{'params': rest, 'weight_decay': weight_decay}`（不衰减的一组也衰减）：`1 failed`
17. `    return [{'params': decay, 'weight_decay': weight_decay},\n            {'params': rest, 'weight_decay': 0.0}]` 改成 `    return [{'params': rest, 'weight_decay': weight_decay},\n            {'params': decay, 'weight_decay': 0.0}]`（两组对调）：`1 failed`
18. `    tau = 1 / (lr * weight_decay)\n` 改成 `    tau = 1 / weight_decay\n`（τ 不除以学习率）：`4 failed`
19. `    tau = 1 / (lr * weight_decay)\n` 改成 `    tau = 1 / (2 * lr * weight_decay)\n`：`4 failed`
20. `return tau, tau / steps  # @hl:tau` 改成 `return tau, steps / tau  # @hl:tau`（比例倒过来）：`2 failed`
21. `return lr / math.sqrt(2 * decay - decay * decay)  # @hl:norm` 改成 `return lr / math.sqrt(2 * decay)  # @hl:norm`（平衡值写成 η/√(2d)（表 1 的近似））：`2 failed`
22. `return lr / math.sqrt(2 * decay - decay * decay)  # @hl:norm` 改成 `return lr / math.sqrt(decay)  # @hl:norm`（r² 只乘一次 1 − d 的平衡值）：`4 failed`
23. `return lr / math.sqrt(2 * decay - decay * decay)  # @hl:norm` 改成 `return lr * lr / (2 * decay - decay * decay)  # @hl:norm`（返回 r² 不开方）：`5 failed`
24. `return lr / math.sqrt(2 * decay - decay * decay)  # @hl:norm` 改成 `return math.sqrt(lr / (2 * decay - decay * decay))  # @hl:norm`（写成 √(η/(2d − d²))）：`4 failed`
25. `    _check_wd(weight_decay)\n    g = np.asarray` 改成 `    g = np.asarray`（一步不查 λ）：`1 failed`
26. `weight_decay >= 0 and math.isfinite(weight_decay)` 改成 `weight_decay > 0 and math.isfinite(weight_decay)`（一步里 λ = 0 不能过）：`5 failed`
27. `weight_decay >= 0 and math.isfinite(weight_decay)` 改成 `weight_decay >= 0`（一步不查 λ 有限）：`1 failed`
28. `_check_lam(weight_decay)\n    _check_steps` 改成 `_check_wd(weight_decay)\n    _check_steps`（时间尺度的 λ 可以是 0）：`1 failed`
29. `lam > 0 and math.isfinite(lam)` 改成 `lam >= 0 and math.isfinite(lam)`：`2 failed`
30. `lam > 0 and math.isfinite(lam)` 改成 `lam > 0`（λ 不查有限）：`2 failed`
31. `    _check_steps(steps)\n` 改成 ``（时间尺度不查步数）：`1 failed`
32. `steps == int(steps) and steps >= 1` 改成 `steps >= 1`（步数可以不是整数）：`1 failed`
33. `steps == int(steps) and steps >= 1` 改成 `steps == int(steps) and steps >= 0`：`1 failed`
34. `(_num(steps) and math.isfinite(steps)` 改成 `(math.isfinite(steps)`（步数可以是 True）：`1 failed`
35. `    _check_decay(decay)\n    return lr` 改成 `    return lr`（平衡值不查 d）：`1 failed`
36. `_num(d) and 0 < d < 1` 改成 `_num(d) and 0 <= d < 1`：`2 failed`
37. `_num(d) and 0 < d < 1` 改成 `_num(d) and 0 < d <= 1`：`2 failed`
38. `    _check_lr(lr)\n    _check_decay(decay)` 改成 `    _check_decay(decay)`（平衡值不查学习率）：`1 failed`
39. `    _check_lr(lr)\n    _check_lam(weight_decay)` 改成 `    _check_lam(weight_decay)`（时间尺度不查学习率）：`1 failed`
40. `the weight decay must be a non-negative finite number, got` 改成 `the weight decay must be a nonnegative finite number, got`（报错的话和 TypeScript 的不一样）：`1 failed`
41. `the number of steps must be a positive integer, got` 改成 `the steps must be a positive integer, got`：`1 failed`
42. `the decay per step must be in (0, 1), got {_js(d)}` 改成 `the decay per step must be in (0, 1), got {d}`（报错里的数不按 TypeScript 打印）：`2 failed`
43. `if mode not in (0, 1) or isinstance(mode, (bool, np.bool_)):` 改成 `if mode not in (0, 1):`（开关可以是 True）：`1 failed`
44. `    d = eta * lam if mode == 0 else EREF * lam\n` 改成 `    d = EREF * lam if mode == 0 else eta * lam\n`（图的两档对调）：`2 failed`
45. `    d = eta * lam if mode == 0 else EREF * lam\n` 改成 `    d = eta * lam if mode == 0 else eta * EREF * lam\n`（「不乘学习率」也乘了 η）：`3 failed`
46. `    d = eta * lam if mode == 0 else EREF * lam\n    _check_decay(d)\n` 改成 `    d = eta * lam if mode == 0 else EREF * lam\n`（图的 d 不查）：`1 failed`
47. `    _check_lam(lam)\n    _check_mode(mode)` 改成 `    _check_mode(mode)`（图的 λ 不查）：`1 failed`
48. `timescale(eta if mode == 0 else EREF, lam, STEPS)` 改成 `timescale(eta, lam, STEPS)`（「不乘学习率」时 τ 仍按 η 算）：`1 failed`
49. `            out.append(1 - p)\n` 改成 `            out.append(p)\n`：`1 failed`
50. `        if k % EVERY == 0:\n            out.append(1 - p)` 改成 `        if k % EVERY == 1:\n            out.append(1 - p)`（取点错开一步）：`1 failed`
51. `        r2 = (1 - d) * (1 - d) * r2 + eta * eta\n` 改成 `        r2 = (1 - d) * (1 - d) * (r2 + eta * eta)\n`（先加更新再衰减）：`1 failed`
52. `    r2, out = R0 * R0, [R0]\n` 改成 `    r2, out = R0, [R0]\n`：`2 failed`
53. `STEPS, EVERY, R0, EREF, WINDOW = 10000, 100, 0.02, 1e-3, 1000` 改成 `STEPS, EVERY, R0, EREF, WINDOW = 10000, 100, 0.02, 1e-4, 1000`：`2 failed`
54. `STEPS, EVERY, R0, EREF, WINDOW = 10000, 100, 0.02, 1e-3, 1000` 改成 `STEPS, EVERY, R0, EREF, WINDOW = 10000, 100, 0.02, 1e-3, 100`：`1 failed`
55. `    if x < 0.01:\n        return f'{x:.4f}'` 改成 `    if x < 0.01:\n        return f'{x:.3f}'`：`2 failed`
56. `    if x < 0.1:\n        return f'{x:.3f}'` 改成 `    if x < 0.1:\n        return f'{x:.2f}'`：`2 failed`
57. `'init': f'{100 * (1 - share[STEPS // EVERY]):.1f}%'` 改成 `'init': f'{100 * share[STEPS // EVERY]:.1f}%'`：`1 failed`
58. `'last': f'{100 * share[WINDOW // EVERY]:.1f}%'` 改成 `'last': f'{100 * share[WINDOW // EVERY + 1]:.1f}%'`：`1 failed`
59. `'ratio': f'{ratio:.2f}'` 改成 `'ratio': f'{ratio:.1f}'`：`1 failed`
60. `'end': figure_fix(float(figure_norm(eta, d)[STEPS // EVERY]))` 改成 `'end': figure_fix(float(figure_norm(eta, d)[STEPS // EVERY - 1]))`：`1 failed`
61. `LAMS = (0.01, 0.03, 0.1, 0.3, 1)` 改成 `LAMS = (0.01, 0.03, 0.1, 0.3, 0.9)`：`2 failed`

前八条是 brief 点名的几种错（衰减不乘学习率、乘了两次、减去而不是按比例缩、先走 Adam 的一步再衰减、解耦的一档写成 L2、L2 的一档写成衰减、L2 的梯度乘了学习率、两档对调），然后是 Adam 的部分、参数组（一维的参数也衰减、矩阵进了不衰减的一组、不衰减的一组也衰减、两组对调）、时间尺度和平衡值的写法（平衡值写成表 1 的近似 $\eta/\sqrt{2d}$、写成 $\sqrt{\eta/(2d-d^2)}$）、守卫的两侧（一步里 $\lambda = 0$ 能过，时间尺度的 $\lambda = 0$ 不能过）和图的孪生。用 CI 版本的 venv（`/private/tmp/p8d-t215/bin/python -m pytest solutions/optimization/test_adamw.py -o addopts= -q`）跑同样的修改，每条失败的个数一样（规划时两个版本都跑了一遍）。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/adamw-weight-decay.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'optimization/adamw-weight-decay/';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const SLIDERS = ['学习率 η', 'λ', '衰减'] as const;
const LINES = {
  tau: 'return tau, tau / steps',
  decay: 'theta = theta * (1 - lr * weight_decay)',
  norm: 'return lr / math.sqrt(2 * decay - decay * decay)',
} as const;
const NB = '\u00a0';
const steps = (n: number) => `${n}${NB}步`;

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, name: string) => fig.getByRole('slider', { name, exact: true });
const READS = ['tau', 'ratio', 'last', 'init', 'end', 'eq'] as const;
const reads = (fig: Locator) => Promise.all(READS.map((k) => fig.locator(`[data-v="${k}"]`).textContent()));

/** 滑块先到最左边，再往右走 n 档 */
async function to(fig: Locator, name: string, n: number) {
  await slider(fig, name).press('Home');
  for (let i = 0; i < n; i++) await slider(fig, name).press('ArrowRight');
}

test('every slider track is wider than 100px and every name is one line; η, λ and the decay switch move the curves and the readouts', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.wdx');
  for (const name of SLIDERS) {
    expect((await slider(fig, name).boundingBox())!.width, name).toBeGreaterThan(100);
    expect((await fig.locator('.viz-slider__label span', { hasText: new RegExp(`^${name}$`) }).boundingBox())!.height, name).toBeLessThan(30);
  }
  // 初值：η = 10⁻³、λ = 0.1、乘学习率；τ 正好是 10000 步，圆点在左边面板的右边框上
  for (const [name, v] of [['学习率 η', '10⁻³'], ['λ', '0.1'], ['衰减', '乘学习率']] as const) await expect(slider(fig, name), name).toHaveAttribute('aria-valuetext', v);
  for (const [a, v] of [['data-eta', '0.001'], ['data-lam', '0.1'], ['data-mode', '0']] as const) await expect(box, a).toHaveAttribute(a, v);
  expect(await reads(fig)).toEqual([steps(10000), '1.00', '9.5%', '36.8%', '0.066', '0.071']);
  await expect(fig.locator('circle.wdx__dot:not(.wdx__swatch)')).toHaveAttribute('cx', '186');
  await expect(fig.locator('.wdx__row-read[data-hl="tau"]')).toContainText('时间尺度 τ = 1/(ηλ) = ');
  // 对比题：η 拖到 3 × 10⁻³（最右一档），再切到「不乘学习率」
  await slider(fig, '学习率 η').press('End');
  await expect(slider(fig, '学习率 η')).toHaveAttribute('aria-valuetext', `3${NB}×${NB}10⁻³`);
  await expect(box).toHaveAttribute('data-eta', '0.003');
  expect(await reads(fig)).toEqual([steps(3333), '0.33', '25.9%', '5.0%', '0.12', '0.12']);
  const share = () => fig.locator('.wdx__share polyline.wdx__line').getAttribute('points');
  const faster = await share();
  await slider(fig, '衰减').press('End');
  await expect(slider(fig, '衰减')).toHaveAttribute('aria-valuetext', '不乘学习率');
  await expect(box).toHaveAttribute('data-mode', '1');
  expect(await reads(fig)).toEqual([steps(10000), '1.00', '9.5%', '36.8%', '0.20', '0.21']);
  await expect(fig.locator('.wdx__row-read[data-hl="tau"]')).toContainText('时间尺度 τ = 1/(10⁻³λ) = ');
  // 「不乘学习率」时左边只看 λ：拖 η 左边不动、右边动
  const free = await share();
  expect(free).not.toBe(faster);
  const norm = () => fig.locator('.wdx__norm polyline.wdx__line').getAttribute('points');
  const n3 = await norm();
  await slider(fig, '学习率 η').press('Home');
  await expect(slider(fig, '学习率 η')).toHaveAttribute('aria-valuetext', `2.5${NB}×${NB}10⁻⁴`);
  expect(await share()).toBe(free);
  expect(await norm()).not.toBe(n3);
  expect(await reads(fig)).toEqual([steps(10000), '1.00', '9.5%', '36.8%', '0.018', '0.018']);
  // 切回「乘学习率」：η = 2.5 × 10⁻⁴ 时 τ 是训练的 4 倍，没有圆点
  await slider(fig, '衰减').press('Home');
  await expect(box).toHaveAttribute('data-mode', '0');
  expect(await reads(fig)).toEqual([steps(40000), '4.00', '2.5%', '77.9%', '0.027', '0.035']);
  await expect(fig.locator('circle.wdx__dot:not(.wdx__swatch)')).toHaveCount(0);
  // λ 的两端（η 回到 10⁻³）：图示一节读的数
  await to(fig, '学习率 η', 2);
  await expect(box).toHaveAttribute('data-eta', '0.001');
  await slider(fig, 'λ').press('End');
  await expect(slider(fig, 'λ')).toHaveAttribute('aria-valuetext', '1');
  await expect(box).toHaveAttribute('data-lam', '1');
  expect(await reads(fig)).toEqual([steps(1000), '0.10', '63.2%', '0.0%', '0.022', '0.022']);
  await expect(fig.locator('circle.wdx__dot:not(.wdx__swatch)')).toHaveAttribute('cx', '51');
  await slider(fig, 'λ').press('Home');
  await expect(slider(fig, 'λ')).toHaveAttribute('aria-valuetext', '0.01');
  expect(await reads(fig)).toEqual([steps(100000), '10.00', '1.0%', '90.5%', '0.097', '0.22']);
  await expect(fig.locator('circle.wdx__dot:not(.wdx__swatch)')).toHaveCount(0);
  expect(errors).toEqual([]);
});

/** 指着一条线：折线按坐标点在第 n 个点上，直线点在中点 */
async function pointAtLine(page: Page, hit: Locator, n: number, mobile: boolean) {
  await hit.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  const xy = await hit.evaluate((el, i) => {
    const m = (el as SVGGraphicsElement).getScreenCTM()!;
    let p: { x: number; y: number };
    if (el instanceof SVGPolylineElement) p = el.points.getItem(i);
    else {
      const l = el as SVGLineElement;
      p = { x: (l.x1.baseVal.value + l.x2.baseVal.value) / 2, y: (l.y1.baseVal.value + l.y2.baseVal.value) / 2 };
    }
    return { x: m.a * p.x + m.c * p.y + m.e, y: m.b * p.x + m.d * p.y + m.f };
  }, n);
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy)).toBe('wdx__hitline');
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}

test('each linked line lights its part of the figure, and pointing at the figure lights the line', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  // 每个 key 在图里挂一组和一行读数；图例的三对（实线、虚线、圆点）没有 key，点亮的组里没有它讲的东西时变淡
  const PAIRS = { tau: ['0.25', '1', '1'], decay: ['1', '0.25', '0.25'], norm: ['1', '1', '0.25'] } as const;
  for (const key of ['tau', 'decay', 'norm'] as const) {
    const fig = await open(page);
    const line = page.locator(`${CODE} .ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(fig.locator('[data-hl-on]'), key).toHaveCount(2);
    await expect(fig.locator(`.wdx__row-read[data-hl="${key}"]`), key).toHaveAttribute('data-hl-on', '');
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(3);
    for (const [i, p] of ['line', 'ref', 'dot'].entries()) await expect(fig.locator(`.wdx__pair--${p}`), `${key} ${p}`).toHaveCSS('opacity', PAIRS[key][i]);
  }
  const fig = await open(page);
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  // 指着份量曲线（第 50 个点）、1 − 1/e 的虚线和范数曲线（第 50 个点）、读数、代码和平衡值的虚线；触屏上再点一次同一个 key 会取消，所以相邻两次指的 key 都不一样
  await pointAtLine(page, fig.locator('.wdx__share polyline.wdx__hitline'), 50, mobile);
  await expect(lit).toContainText(LINES.decay);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  await pointAtLine(page, fig.locator('.wdx__tau line.wdx__hitline'), 0, mobile);
  await expect(lit).toContainText(LINES.tau);
  await pointAtLine(page, fig.locator('.wdx__norm polyline.wdx__hitline'), 50, mobile);
  await expect(lit).toContainText(LINES.norm);
  await point(fig.locator('.wdx__row-read[data-hl="tau"]'), mobile);
  await expect(lit).toContainText(LINES.tau);
  await point(page.locator(`${CODE} .ac__ln[data-hl="decay"] span`).first(), mobile);
  await expect(lit).toContainText(LINES.decay);
  await pointAtLine(page, fig.locator('.wdx__norm line.wdx__hitline'), 0, mobile);
  await expect(lit).toContainText(LINES.norm);
  await expect(lit).toHaveCount(1);
  // 框、格线、看得见的线、圆点、图例和字都不接指针
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  for (const sel of ['rect.wdx__frame', 'line.wdx__grid', 'polyline.wdx__line', 'line.wdx__ref', 'circle.wdx__dot', 'line.wdx__swatch', 'text.wdx__name', 'text.wdx__title', 'text.wdx__tick', 'text.wdx__ytick'])
    expect(await pe(fig.locator(sel).first()), sel).toBe('none');
});

test('the code is the 手撕 of the page, the page has five questions, and the compare question reads the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/optimization/adamw.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def adamw_step(theta, g, m, v, t, lr, beta1=0.9, beta2=0.999, eps=1e-8,');
  await expect(code).toContainText('weight_decay=0.01, decoupled=True):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前 adamw_step 的 def 两行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  for (const t of ['def figure_readouts', 'def figure_decay', 'def _check_lr', 'def _js']) await expect(code, t).not.toContainText(t);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  for (const [type, n] of [['概念', 2], ['计算', 1], ['对比', 1], ['开放', 0], ['手撕', 1]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  const cmp = page.locator('#interview .qi[data-qid="wdecay-compare"]');
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  const body = cmp.locator('.answer__body');
  await expect(body).toContainText('在图上看。');
  for (const s of [
    '训练步数的 1.00 倍，最后 1000 步的更新占 9.5%，初始化还剩 36.8%，均方根从 0.020 走到 0.066，平衡值 0.071',
    '变成 3333 步（0.33 倍），初始化只剩 5.0%，均方根走到 0.12，已经在平衡值 0.12 上',
    '回到 10000 步、初始化 36.8%，均方根却走到 0.20、平衡值 0.21，是默认的 3 倍',
    '默认是 0.014',
    '时是 0.024，不乘学习率时仍是 0.014',
    '是 40000 步、训练的 4.00 倍，初始化还剩 77.9%，均方根 0.027 离平衡值 0.035 还远',
  ])
    await expect(body, s).toContainText(s);
  const calc = page.locator('#interview .qi[data-qid="wdecay-calc"]');
  for (const s of ['4.53', '0.0707', '平衡值读数 0.071', '0.0141 弧度（约 0.81°）', '弧度（约 0.19°）', '（6.40）', '（3.20）', '（0.0200 弧度）', '10000 步变成 5000 步']) await expect(calc, s).toContainText(s);
  const l2 = page.locator('#interview .qi[data-qid="wdecay-l2"]');
  for (const s of ['差约 950 倍', '缩到 0.990 和 9.900', '各缩了 0.098 和 0.0998', '相对低 15%']) await expect(l2, s).toContainText(s);
  const ema = page.locator('#interview .qi[data-qid="wdecay-ema"]');
  for (const s of ['是 33333 步（本页算的）', '约 4 个 epoch', '附录的文字写的是', '每个参数 80 个 token']) await expect(ema, s).toContainText(s);
  const article = page.locator('.prose');
  await expect(article).toContainText('Adam 的更新式和偏差修正见「SGD、动量与 Adam：偏差修正、ε 与 β₂」那一页。');
  await expect(article).toContainText('数据有限时 weight decay 取多大，见「数据受限的 scaling：重复的 token 值多少」那一页。');
  for (const s of ['圆点落在左边面板的右边框上', '最后 1000 步的更新占了 63.2%，均方根很快停在 0.022', '圆点不见了，初始化还剩 90.5%', '左边不动，右边的平衡值和学习率成正比']) await expect(article, s).toContainText(s);
  // 速览的三个数
  await expect(page.locator('#overview .stat__v')).toHaveText(['10000', '0.21', '15%']);
  // 2026 年 6 月以后的论文只在答案里，速览、正文和图里都没有
  for (const id of ['2606.16899', '2608.24814', '2611.29588']) {
    await expect(article, id).not.toContainText(id);
    await expect(page.locator('#overview'), id).not.toContainText(id);
    await expect(page.locator(FIG), id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
});

test('the curves take the accent, the dashed lines the muted colour of the legend, the dot the text colour, and pointing at a group lights it in --link-hl, shades its readout row and dims the legend pairs it does not hold, in both themes', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color' | 'strokeWidth') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const CLEAR = 'rgba(0, 0, 0, 0)';
  for (const scheme of ['dark', 'light'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    const fig = await open(page);
    const accent = await tokenColor(page, '--accent');
    const muted = await tokenColor(page, '--viz-muted');
    const text = await tokenColor(page, '--text');
    const hl = await tokenColor(page, '--link-hl');
    expect(hl).not.toBe(accent);
    const shareLine = fig.locator('.wdx__share polyline.wdx__line');
    const normLine = fig.locator('.wdx__norm polyline.wdx__line');
    const tauRef = fig.locator('.wdx__tau line.wdx__ref');
    const eqRef = fig.locator('.wdx__norm line.wdx__ref');
    const dot = fig.locator('circle.wdx__dot:not(.wdx__swatch)');
    for (const l of [shareLine, normLine]) expect(await style(l, 'stroke'), scheme).toBe(accent);
    for (const l of [tauRef, eqRef]) {
      expect(await style(l, 'stroke'), scheme).toBe(muted);
      await expect(l, scheme).toHaveCSS('stroke-dasharray', '4px, 3px');
    }
    expect(await style(dot, 'fill'), scheme).toBe(text);
    // 图例的实线、虚线和圆点和图里的一样
    const sw = fig.locator('.wdx__key line.wdx__swatch');
    expect(await sw.evaluateAll((els) => els.map((el) => getComputedStyle(el).stroke)), scheme).toEqual([accent, muted]);
    expect(await sw.evaluateAll((els) => els.map((el) => getComputedStyle(el).strokeDasharray)), scheme).toEqual(['none', '4px, 3px']);
    expect(await style(fig.locator('.wdx__key circle.wdx__swatch'), 'fill'), scheme).toBe(text);
    await expect(fig.locator('.wdx__key text')).toHaveText(['当前设定', '1 − 1/e 和平衡值', 'k = τ']);
    expect(await style(fig.locator('[data-v="tau"]'), 'color'), scheme).toBe(accent);
    const row = (key: string) => fig.locator(`.wdx__row-read[data-hl="${key}"]`);
    for (const k of ['tau', 'decay', 'norm']) await expect(row(k), scheme).toHaveCSS('background-color', CLEAR);
    const pairs = (want: readonly string[]) => Promise.all(['line', 'ref', 'dot'].map((p, i) => expect(fig.locator(`.wdx__pair--${p}`), `${scheme} ${p}`).toHaveCSS('opacity', want[i])));
    await pairs(['1', '1', '1']);
    // 真的用指针指着份量曲线：它变成 2.5px 的 --link-hl，透明的粗线 12px、只在描边上接指针，第二行读数有底色，别的不变
    const hit = fig.locator('.wdx__share polyline.wdx__hitline');
    await pointAtLine(page, hit, 50, mobile);
    await expect(fig.locator('.wdx__share'), scheme).toHaveAttribute('data-hl-on', '');
    await expect(shareLine, scheme).toHaveCSS('stroke', hl);
    await expect(shareLine, scheme).toHaveCSS('stroke-width', '2.5px');
    expect(await style(normLine, 'stroke'), scheme).toBe(accent);
    expect(await style(tauRef, 'stroke'), scheme).toBe(muted);
    await expect(hit, scheme).toHaveCSS('stroke', CLEAR);
    await expect(hit, scheme).toHaveCSS('stroke-width', '12px');
    await expect(hit, scheme).toHaveCSS('pointer-events', 'stroke');
    await expect(row('decay'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(row('tau'), scheme).toHaveCSS('background-color', CLEAR);
    await pairs(['1', '0.25', '0.25']);
    // 指着 1 − 1/e 的虚线：它变成 2.5px 的 --link-hl、还是虚线，圆点填 --link-hl、描 1px 的 --text，第一行读数有底色
    await pointAtLine(page, fig.locator('.wdx__tau line.wdx__hitline'), 0, mobile);
    await expect(fig.locator('.wdx__tau'), scheme).toHaveAttribute('data-hl-on', '');
    await expect(tauRef, scheme).toHaveCSS('stroke', hl);
    await expect(tauRef, scheme).toHaveCSS('stroke-width', '2.5px');
    await expect(tauRef, scheme).toHaveCSS('stroke-dasharray', '4px, 3px');
    await expect(dot, scheme).toHaveCSS('fill', hl);
    await expect(dot, scheme).toHaveCSS('stroke', text);
    expect(await style(eqRef, 'stroke'), scheme).toBe(muted);
    expect(await style(shareLine, 'stroke'), scheme).toBe(accent);
    await expect(row('tau'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(row('decay'), scheme).toHaveCSS('background-color', CLEAR);
    await pairs(['0.25', '1', '1']);
    // 指着范数曲线：范数曲线和平衡值的虚线一起亮，第三行读数有底色
    await pointAtLine(page, fig.locator('.wdx__norm polyline.wdx__hitline'), 50, mobile);
    await expect(normLine, scheme).toHaveCSS('stroke', hl);
    await expect(eqRef, scheme).toHaveCSS('stroke', hl);
    expect(await style(tauRef, 'stroke'), scheme).toBe(muted);
    await expect(row('norm'), scheme).not.toHaveCSS('background-color', CLEAR);
    await pairs(['1', '1', '0.25']);
  }
});

/** 出了画板的字、压在一起的字 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.wdx svg').evaluate((svg: SVGSVGElement) => {
    const vb = svg.viewBox.baseVal;
    const out: string[] = [];
    const texts = [...svg.querySelectorAll<SVGTextElement>('text')];
    for (const t of texts) {
      const b = t.getBBox();
      if (b.x < vb.x + 1.5 || b.y < vb.y + 0.5 || b.x + b.width > vb.x + vb.width - 1.5 || b.y + b.height > vb.y + vb.height - 0.5) out.push(`画板：${t.textContent}`);
    }
    const boxes = texts.map((t) => [t.textContent, t.getBBox()] as const);
    for (const [i, [na, a]] of boxes.entries())
      for (const [nb, b] of boxes.slice(i + 1))
        if (a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height) out.push(`${na} 压住 ${nb}`);
    return out;
  });
}

test('the figure fits, the axes carry their labels, and no label leaves the board or covers another at any η, λ or decay switch', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  await expect(fig.locator('text.wdx__ytick')).toHaveText(['0', '0.5', '1', '1', '0.1', '0.01']);
  await expect(fig.locator('text.wdx__tick')).toHaveText(['0', '5000', '10000', '回看的步数 k', '0', '5000', '10000', '步数']);
  await expect(fig.locator('text.wdx__title')).toHaveText(['回看 k 步的更新占多少', '每个坐标的均方根（对数轴）']);
  for (const m of [0, 1]) {
    await to(fig, '衰减', m);
    for (const [e, l] of [[0, 0], [4, 4], [2, 2], [4, 0]]) {
      await to(fig, '学习率 η', e);
      await to(fig, 'λ', l);
      expect(await stray(fig), `mode ${m} η ${e} λ ${l}`).toEqual([]);
    }
  }
  await expectFiguresFit(page);
});

test('sgd-momentum-adam lists it as related both ways and points here, data-constrained-scaling points here, and the module lists it second', async ({ page }) => {
  const TITLE = '「AdamW 与 weight decay：解耦、时间尺度与平衡范数」那一页';
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['sgd-momentum-adam']);
  await page.goto('optimization/sgd-momentum-adam/');
  await expect(page.locator('#related a[href$="optimization/adamw-weight-decay/"]')).toHaveCount(1);
  await expect(page.locator('.prose')).toContainText(`Adam 怎样加 weight decay，见${TITLE}。`);
  await page.goto('pretraining/data-constrained-scaling/');
  await expect(page.locator('#interview')).toContainText(`weight decay 本身怎样起作用（和 L2 的区别、乘不乘学习率、时间尺度和平衡范数），见${TITLE}。`);
  await expect(page.locator('#interview')).not.toContainText('留给以后讲优化器的模块');
  await expect(page.locator('#related a[href$="optimization/adamw-weight-decay/"]')).toHaveCount(0);
  await page.goto('optimization/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 2)).toEqual(['sgd-momentum-adam', 'adamw-weight-decay']);
  await expect(page.locator('article[data-topic="adamw-weight-decay"]')).toContainText('5 道面试题 · 含手撕');
});
```

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/adamw-weight-decay.spec.ts`
Expected：`129 page(s) built`；`12 failed`（6 个测试 × 2 个项目，页面还不存在；四个用到图的测试要等到 `test.slow()` 的 90 秒超时，一共约 3 分钟）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/optimization/adamw-weight-decay.mdx`（`updated` 换成实施当天）：

````markdown
---
title: AdamW 与 weight decay：解耦、时间尺度与平衡范数
module: optimization
order: 2
summary: 给 loss 加 L2 正则，在 SGD 下等于每步把权重乘上一个略小于 1 的数；在 Adam 下，L2 的梯度也被二阶矩的平方根除，梯度大的坐标几乎不受正则。AdamW 把衰减移到 Adam 的归一化之外，torch 的写法每步把权重乘上 1 − ηλ，学习率也管着衰减。这样权重成了最近各步更新的指数移动平均，时间尺度是 1/(ηλ) 步；后面接归一化的权重，范数会走到只由 η 和 λ 决定的平衡值。
keyPoints:
  - 'L2 和 weight decay：SGD 下给 loss 加 $\tfrac{\lambda}{2}\lVert\theta\rVert^2$，一步是 $\theta \leftarrow (1-\eta\lambda)\theta - \eta g$，和每步先衰减一样（1711.05101 v3 命题 1）；Adam 下 $\lambda\theta$ 进了 $m_t$、$v_t$，再被 $\sqrt{\hat v_t}$ 除，历史梯度大的坐标被拉回的量小，这类自适应的方法找不到和 weight decay 等价的 L2 系数（命题 2）。'
  - 'AdamW 的两种写法：`torch.optim.AdamW`（2.12.0、2.15.0）每步先把权重乘上 $1 - \eta\lambda$，衰减乘了学习率，默认 $\lambda = 0.01$；1711.05101 v3 算法 2 第 12 行的衰减只乘日程的系数、不乘学习率。2309.14322 v2 §3.2.2 把后一种叫 independent weight decay，默认取 $10^{-4}$，对照的 torch 式取 0.1。'
  - '指数移动平均：记 $u_t = \hat m_t/(\sqrt{\hat v_t}+\epsilon)$，AdamW 的 $\theta_t = (1-\eta\lambda)\theta_{t-1} + \eta\lambda\,(-u_t/\lambda)$ 是 $-u_t/\lambda$ 的指数移动平均（2405.13698 v3 式 (6)），时间尺度 $\tau = 1/(\eta\lambda)$ 步，$\eta = 10^{-3}$、$\lambda = 0.1$ 时是 10000 步；2505.13738 v2 式 (2) 把它除以总步数 $D/B$，$B/(\eta\lambda D)$ 是它占训练的比例。'
  - '平衡范数（2305.17212 v4）：后面接归一化、只看方向的一行权重，梯度和它垂直；每步的更新互不相关时 $\lVert\theta_t\rVert^2 = (1-\eta\lambda)^2\lVert\theta_{t-1}\rVert^2 + \eta^2 C$，平衡时 $\lVert\theta\rVert = \sqrt{\eta C/(2\lambda - \eta\lambda^2)} \approx \sqrt{\eta C/(2\lambda)}$（式 (18)），AdamW 每步转过的角度约 $\sqrt{2\eta\lambda(1-\beta_1)/(1+\beta_1)}$（表 1）。范数看 $\eta/\lambda$，转角和时间尺度看 $\eta\lambda$。'
  - '取值和不衰减的参数：2502.15938 v2 §2.3 说 LLM 训练里 $\lambda$ 通常取 0.1，它的实验不给 LayerNorm 层加 weight decay；常见的做法是偏置和归一化层的增益不衰减，`OLMo 2` 连嵌入也不衰减。2505.13738 v2 在 610M、每个参数 20 个 token 时看到，batch 大小从 63 到 2016，最优的时间尺度都在训练的 0.21 左右，最优的 $\lambda$ 和 batch 大小成正比（图 2）。'
stats:
  - { value: "10000", label: "η = 10⁻³、λ = 0.1 时 AdamW 的时间尺度 1/(ηλ)（步）" }
  - { value: "0.21", label: "610M 的模型、每个参数 20 个 token 时最优的时间尺度占训练的比例，batch 从 63 到 2016 都差不多（2505.13738 v2 图 2）" }
  - { value: "15%", label: "1711.05101 v3 里 AdamW 比 Adam 加 L2 的测试错误率相对低的比例（两个图像分类数据集，Adam 的默认学习率 0.001）" }
questions:
  - id: wdecay-l2
    type: 概念
    q: L2 正则和 weight decay 在 SGD 下为什么等价、在 Adam 下为什么不同？数据的梯度为 0 时，AdamW 和 Adam 加 L2 各怎样把权重往 0 拉？
    a: |
      - **SGD 下等价。** 给 loss 加 $\tfrac{\lambda}{2}\lVert\theta\rVert^2$，梯度多了 $\lambda\theta$，一步是 $\theta \leftarrow \theta - \eta(g + \lambda\theta) = (1-\eta\lambda)\theta - \eta g$，和每步先把权重乘上 $1-\eta\lambda$ 再走 $-\eta g$ 一样。1711.05101 v3 的命题 1 说的就是这件事：每步衰减 $\lambda$ 和 L2 系数 $\lambda/\alpha$（$\alpha$ 是论文的学习率）走出同样的步，所以最好的 L2 系数和学习率绑在一起。带动量时两者就不一样了，论文的算法 1 把两种并排写了出来。
      - **Adam 下不同。** Adam 加 L2 把 $g + \lambda\theta$ 当成梯度，$\lambda\theta$ 进了 $m_t$、$v_t$，最后被 $\sqrt{\hat v_t}$ 除。历史梯度大的坐标 $\sqrt{\hat v_t}$ 大，被拉回的量小；梯度小的坐标被拉回的量大。命题 2 说，预条件不是单位阵乘常数的优化器，找不到一个 L2 系数让它和 weight decay 走出一样的步。AdamW（论文的算法 2）把衰减放在归一化之外，每个坐标按同样的比例缩。本页的测试里，两个坐标的二阶矩是 $10^{-6}$ 和 1、$\eta = 10^{-3}$、$\lambda = 0.01$ 时，L2 一步拉回的量差约 950 倍，解耦的衰减两个坐标一样（本页算的）。
      - **数据的梯度为 0 时。** AdamW 的 $m_t$、$v_t$ 都是 0，更新是 0，权重正好是 $(1-\eta\lambda)^t\theta_0$，按比例缩。Adam 加 L2 的梯度只剩 $\lambda\theta$，$\hat m_t/\sqrt{\hat v_t}$ 约是 $\operatorname{sign}(\theta)$，每步大约缩 $\eta$，和 $\lambda$ 几乎无关（只要 $\lambda\lvert\theta\rvert \gg \epsilon$），大的权重和小的权重缩得一样多。本页的测试里 $\eta = 10^{-3}$、$\lambda = 0.1$，100 步后 AdamW 把 1 和 10 缩到 0.990 和 9.900，Adam 加 L2 把它们各缩了 0.098 和 0.0998，$\lambda$ 换成 0.01 几乎不变（本页算的）。
      - **效果。** 1711.05101 v3 在 `CIFAR-10` 和 `ImageNet32x32` 上报告，AdamW 的测试错误率比 Adam 加 L2 相对低 15%（Adam 的默认学习率 0.001），最优的学习率和 weight decay 也分得更开；论文的说法是「largely decouples」，不是完全无关。
  - id: wdecay-ema
    type: 概念
    q: 为什么说 AdamW 的权重是最近各步更新的指数移动平均？时间尺度 $1/(\eta\lambda)$ 和比例 $B/(\eta\lambda D)$ 各是什么意思？学习率调度怎样改变它？
    a: |
      - **展开。** 记 $u_t = \hat m_t/(\sqrt{\hat v_t}+\epsilon)$，`torch` 的 AdamW 是 $\theta_t = (1-\eta\lambda)\theta_{t-1} - \eta u_t$，写成 $\theta_t = (1-\eta\lambda)\theta_{t-1} + \eta\lambda\,(-u_t/\lambda)$，就是系数为 $\eta\lambda$、输入为 $-u_t/\lambda$ 的指数移动平均（2405.13698 v3 式 (5)、(6)）。展开 $t$ 步，初始化的系数是 $(1-\eta\lambda)^t$，第 $s$ 步的是 $\eta\lambda(1-\eta\lambda)^{t-s}$，加起来正好是 1（本页的测试核对了展开式）。论文说这只是近似：标准的指数移动平均假设输入互相独立，AdamW 的这些输入彼此相关。
      - **时间尺度。** $k$ 步以前那一步的系数约是 $\eta\lambda e^{-k\eta\lambda}$，过 $1/(\eta\lambda)$ 步降到 $1/e$；回看这么多步，它们一共约占 $1 - 1/e \approx 63\%$。$\eta = 3\times10^{-4}$、$\lambda = 0.1$ 时是 33333 步（本页算的）。2405.13698 v3 式 (10) 把它换算成 epoch 数；2505.13738 v2 式 (2) 针对只过一遍数据的 LLM 预训练，把它除以总步数 $D/B$，比例 $B/(\eta\lambda D)$ 是它占训练的几分之几，1 是整个训练（论文把这个比例记作 $\tau$）。
      - **两篇论文怎样用它。** 2405.13698 v3 的假设是最优的按 epoch 计的时间尺度不随模型和数据的大小变，在 `ResNet-18`、`ViT` 和 124M 的 `NanoGPT`（`OpenWebText`，约 4 个 epoch）上验证；由此预测数据越多最优的 $\lambda$ 越小，按 μP 让学习率随宽度变小时 $\lambda$ 要随宽度同比变大（式 (15)）。论文自己说这些都是多个 epoch 的设定，单个 epoch 时不一定成立（§5.1）。2505.13738 v2 在 111M 到 3.3B 的 LLM、每个参数 20 到 1280 个 token 上拟合出最优的比例是 $1.084\,(D/N)^{-0.527}$（图 1、式 (3)；附录的文字写的是 $-0.520$），每个参数的 token 越多，最优的比例越小。
      - **学习率调度。** `torch` 的写法里衰减乘的是当前的学习率，学习率降下来，每步的衰减跟着变小，时间尺度变长，平均的更新更多。2502.15938 v2 用这个视角解释为什么线性衰减到 0 好：前期要离开初始化，后期要平均更多的更新来压住梯度噪声；它的实验里，610M 的模型线性衰减到 0、每个参数 80 个 token，loss 比衰减到峰值的 10%、每个参数 200 个 token 的还低。衰减不乘学习率时，时间尺度不随调度变。
      - **追问：动量的记忆和 weight decay 的时间尺度怎样相互作用？** 2026 年的 2611.29588（3 位作者，只看了摘要）：摘要说，从解耦 weight decay 下精确的范数动力学出发，参数的范数取决于更新在时间上的相关性，weight decay 决定这些相关性影响优化多久。摘要说，一个单独加权的慢动量可以显著增大参数的范数，对瞬时更新的贡献却可以忽略，于是起到内生的退火调度的作用。摘要说，受控的干预实验表明这个机制有明确的实际后果，是 `AdEMAMix` 胜过 AdamW 的一个重要因素。
  - id: wdecay-calc
    type: 计算
    q: 后面接归一化的一行权重有 $C = 4096$ 个数，AdamW 的 $\eta = 10^{-3}$、$\lambda = 0.1$。平衡时这行权重的范数、每步转过的角度各是什么？$\eta$ 或 $\lambda$ 翻倍，各怎样变？
    a: |
      - **递推。** 后面接归一化、输出只看方向的权重，loss 对它的尺度不变，梯度和它垂直（2305.17212 v4 式 (4)、(5)）。设每步的更新互不相关、和权重垂直，每个坐标的大小是 $\eta$（忽略 $\epsilon$ 和偏差修正），一步以后 $\lVert\theta_t\rVert^2 = (1-\eta\lambda)^2\lVert\theta_{t-1}\rVert^2 + \eta^2 C$（期望），它的解是论文的式 (16)。
      - **平衡范数。** 不动点是 $\lVert\theta\rVert^2 = \eta^2 C/(2\eta\lambda - \eta^2\lambda^2)$，即 $\sqrt{\eta C/(2\lambda - \eta\lambda^2)}$（式 (18)），$\eta\lambda \ll 2$ 时约 $\sqrt{\eta C/(2\lambda)}$（表 1）。代入是 $\sqrt{4.096/0.19999} \approx 4.53$，每个坐标的均方根约 0.0707，和初始化无关；本页「图示」一节的默认设定就是这里的一个坐标，平衡值读数 0.071（本页算的）。
      - **转角。** 每步的更新 $\eta\sqrt C$ 和权重垂直，转角约是 $\eta\sqrt C/\lVert\theta\rVert = \sqrt{2\eta\lambda - \eta^2\lambda^2} \approx \sqrt{2\eta\lambda}$，代入是 0.0141 弧度（约 0.81°）。带动量时，表 1 给 AdamW 的是 $\sqrt{2\eta\lambda(1-\beta_1)/(1+\beta_1)}$，$\beta_1 = 0.9$ 时是 $3.24\times10^{-3}$ 弧度（约 0.19°）：表 1 里每步更新的大小多了 $\sqrt{(1-\beta_1)/(1+\beta_1)}$ 这个系数，平衡范数没有。
      - **翻倍。** 范数看 $\eta/\lambda$：$\eta$ 翻倍是 $\sqrt2$ 倍（6.40），$\lambda$ 翻倍是 $1/\sqrt2$（3.20）。转角和时间尺度看 $\eta\lambda$：哪个翻倍，转角都变成 $\sqrt2$ 倍（0.0200 弧度），时间尺度都减半，10000 步变成 5000 步（本页算的）。
      - **前提。** 这是随机游走的模型。Transformer 的权重不加 Weight Standardization 时不严格尺度不变，论文说平衡时的转角仍常常接近尺度不变时的值（§5.1，`GPT-2` 见附录 J）。Adam 加 L2 时，论文附录 E 算出的平衡范数和转角都和梯度的大小有关，论文认为这种不均衡可能是解耦的 weight decay 对 Adam 更有效的原因（§3.3）。
      - **追问：既然 weight decay 在平衡时只是定了转角，能不能直接把范数固定住？** 2026 年的 2606.16899（5 位作者，只看了摘要）：摘要说，用标准的常数解耦 weight decay 时，`Muon` 这类基于矩阵的优化器相对 AdamW 的优势随模型和数据的规模变小。摘要说，它提出的 Hyperball 是一个包装，给定 Adam 或 `Muon` 这样的基础优化器，把权重矩阵和对应更新的 Frobenius 范数都设成固定的常数。摘要说，在最大 1.2B 的 `Qwen3` 式模型上，`Muon` 加 Hyperball 比 weight decay 的基线有 20% 到 30% 的等效 token 加速，宽度和深度上的学习率迁移也比解耦 weight decay 好。摘要说，它的动机是已有的理论表明带 weight decay 训练的平衡范数只取决于超参，weight decay 由此决定角学习率，也就是权重矩阵的方向变得多快。
  - id: wdecay-compare
    type: 对比
    q: 对照本页「图示」一节，衰减乘学习率（`torch` 的 AdamW）和不乘学习率（1711.05101 的算法 2、2309.14322 的 independent weight decay）时，改学习率各会怎样改变时间尺度和平衡范数？
    a: |
      - **乘学习率。** 每步衰减 $d = \eta\lambda$，时间尺度 $1/(\eta\lambda)$ 跟着学习率变；平衡时每个坐标的均方根 $\sqrt{\eta/(2\lambda - \eta\lambda^2)}$ 约和 $\sqrt\eta$ 成正比，每步转角约 $\sqrt{2\eta\lambda}$ 也跟着学习率变。学习率调度降下来时，衰减也跟着变小。
      - **不乘学习率。** 每步衰减 $d$ 只由 $\lambda$ 定，时间尺度不随学习率变；平衡的均方根 $\eta/\sqrt{2d - d^2}$ 和 $\eta$ 成正比，转角约是 $\eta$ 除以均方根，即 $\sqrt{2d - d^2}$，和学习率无关（本页推的）。对尺度不变的权重，学习率在平衡时只改范数，不改方向变得多快。2309.14322 v2 §3.2.2 的实验说独立地设 weight decay 降低了 loss 对学习率的敏感度（图 6），这里的推导是本页的一个解释，不是那篇论文的说法。
      - **在图上看。** 默认 $\eta = 10^{-3}$、$\lambda = 0.1$、乘学习率：$\tau$ 是 10000 步、训练步数的 1.00 倍，最后 1000 步的更新占 9.5%，初始化还剩 36.8%，均方根从 0.020 走到 0.066，平衡值 0.071。把学习率拖到 $3\times10^{-3}$，$\tau$ 变成 3333 步（0.33 倍），初始化只剩 5.0%，均方根走到 0.12，已经在平衡值 0.12 上。再切到「不乘学习率」，$\tau$ 回到 10000 步、初始化 36.8%，均方根却走到 0.20、平衡值 0.21，是默认的 3 倍；乘学习率时是 $0.12/0.071$，约 $\sqrt3$ 倍。转角是 $\sqrt{2d - d^2}$：默认是 0.014，乘学习率、$\eta = 3\times10^{-3}$ 时是 0.024，不乘学习率时仍是 0.014（本页算的）。把学习率拖到 $2.5\times10^{-4}$、切回乘学习率，$\tau$ 是 40000 步、训练的 4.00 倍，初始化还剩 77.9%，均方根 0.027 离平衡值 0.035 还远。
      - **追问：学习率和范数，到底哪一个决定 loss 怎样走？** 2026 年的 2608.24814（7 位作者，只看了摘要）：摘要说，语言模型预训练里学习率和参数范数主要通过两者之比，也就是有效学习率，决定 loss 的走势；有效学习率对齐时，学习率和范数差别很大的几次训练，loss 曲线全程重合。摘要说，跨优化器、架构、数据和规模，平均的重合误差通常是几个 $10^{-3}$，低于一个代表性配置里不同随机种子之间的差异。摘要说，受控的干预实验进一步表明，weight decay 和 Hyperball 主要通过它们诱导的有效学习率调度影响 loss 的走势；用有效学习率代替学习率以后，拟合的函数式 scaling law 能在不同的范数控制方法之间迁移。
  - id: wdecay-code
    type: 手撕
    q: 手撕：AdamW 和「Adam 加 L2」的一步，和 `torch.optim.AdamW`、带 `weight_decay` 的 `torch.optim.Adam` 一步一步对上；哪些参数不加 weight decay？
    a: |
      - **代码。**

        ```python
        import numpy as np

        def adamw_step(theta, g, m, v, t, lr, beta1=0.9, beta2=0.999, eps=1e-8,
                       weight_decay=0.01, decoupled=True):
            if decoupled:
                theta = theta * (1 - lr * weight_decay)
            else:
                g = g + weight_decay * theta
            m = beta1 * m + (1 - beta1) * g
            v = beta2 * v + (1 - beta2) * g * g
            m_hat, v_hat = m / (1 - beta1**t), v / (1 - beta2**t)
            return theta - lr * m_hat / (np.sqrt(v_hat) + eps), m, v
        ```

      - **要点。** 解耦的衰减在矩更新之前，乘的是 `lr * weight_decay`：`torch.optim.AdamW`（2.12.0、2.15.0）每步先做 `param.mul_(1 - lr * weight_decay)`，默认 `weight_decay=1e-2`；先更新再衰减会差一个 $\eta^2\lambda u_t$。L2 是把 $\lambda\theta$ 加进梯度，`torch.optim.Adam` 的 `weight_decay` 就是这样（默认 0），`Adam(decoupled_weight_decay=True)` 等于 AdamW。偏置和归一化层的增益一般不衰减，`torch` 里用两个参数组，把它们那一组的 `weight_decay` 设成 0。
      - **怎样验证。** 在 CPU 上用 float64 的 `torch.optim.AdamW`、`torch.optim.Adam(weight_decay=...)` 和 `Adam(decoupled_weight_decay=True)` 走 20 步，每一步都对上（误差在 $10^{-12}$ 以内）；$\lambda = 0$ 时两种写法一样；数据的梯度为 0 时 AdamW 正好是 $(1-\eta\lambda)^t\theta_0$；不带动量的 `torch.optim.SGD` 的 `weight_decay` 等于每步先衰减（命题 1）；分两组交给 `torch.optim.AdamW` 时，一维的参数不动。
papers:
  - { title: "Decoupled Weight Decay Regularization", arxiv: "1711.05101", year: 2017 }
  - { title: "Rotational Equilibrium: How Weight Decay Balances Learning Across Neural Networks", arxiv: "2305.17212", year: 2023 }
  - { title: "Small-scale proxies for large-scale Transformer training instabilities", arxiv: "2309.14322", year: 2023 }
  - { title: "How to set AdamW's weight decay as you scale model and dataset size", arxiv: "2405.13698", year: 2024 }
  - { title: "Straight to Zero: Why Linearly Decaying the Learning Rate to Zero Works Best for LLMs", arxiv: "2502.15938", year: 2025 }
  - { title: "Power Lines: Scaling Laws for Weight Decay and Batch Size in LLM Pre-training", arxiv: "2505.13738", year: 2025 }
  - { title: "Fantastic Pretraining Optimizers and Where to Find Them II: Hyperball Optimization", arxiv: "2606.16899", year: 2026 }
  - { title: "Effective Learning Rate Governs Loss Dynamics in Language Model Pretraining", arxiv: "2608.24814", year: 2026 }
  - { title: "How Multi-Timescale Memory Cools Optimization: Theory and Evidence from AdEMAMix", arxiv: "2611.29588", year: 2026 }
related: [sgd-momentum-adam]
reviewed: false
updated: 2026-12-21
---

import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import WeightDecayExplorer from '@/components/viz/WeightDecayExplorer';

## 直觉

weight decay 每步把权重往 0 拉一点。SGD 下，它和给 loss 加 L2 正则是一回事；Adam 下不是，L2 的梯度也会被 Adam 按坐标除以梯度大小的平均，梯度大的坐标几乎不受正则。<mark>AdamW 把衰减从梯度里拿出来，每步先把权重乘上 $1-\eta\lambda$，再走 Adam 的一步；这样权重成了最近各步更新的指数移动平均，时间尺度是 $1/(\eta\lambda)$ 步，后面接归一化的权重，范数也会停在一个只由 $\eta$、$\lambda$ 决定的平衡值上。</mark>`torch` 的写法里衰减乘了学习率，学习率调度因此也在调衰减；原论文的写法不乘学习率，两种写法下 $\lambda$ 的取值差得很多。

Adam 的更新式和偏差修正见「SGD、动量与 Adam：偏差修正、ε 与 β₂」那一页。数据有限时 weight decay 取多大，见「数据受限的 scaling：重复的 token 值多少」那一页。

## 图示

<WeightDecayExplorer client:visible />

左边是回看 $k$ 步时这 $k$ 步的更新在当前权重里一共占的份额，即 $1-(1-d)^k$，$d$ 是每步的衰减；横的虚线是 $1-1/e$，圆点在 $k = \tau = 1/d$。右边是一个坐标的均方根 $r$ 从 0.02 走 10000 步（对数轴），横的虚线是平衡值。默认 $\eta = 10^{-3}$、$\lambda = 0.1$、衰减乘学习率，$\tau$ 正好等于训练的 10000 步，圆点落在左边面板的右边框上，初始化还剩 $1/e \approx 36.8\%$。把 $\lambda$ 拖到 1，$\tau$ 只有 1000 步，最后 1000 步的更新占了 63.2%，均方根很快停在 0.022；拖到 0.01，$\tau$ 是训练的 10 倍，圆点不见了，初始化还剩 90.5%，均方根到 10000 步还在往上走。切到「不乘学习率」再拖学习率，左边不动，右边的平衡值和学习率成正比。

<Callout type="warn">

图是示意：学习率不变、没有 warmup，右边是 2305.17212 的随机游走模型（每步的更新互不相关、和权重垂直，每个坐标的大小是 $\eta$），不是在真实模型上测的。真实训练里更新的大小和方向都随训练变，Transformer 的权重也不严格尺度不变。「不乘学习率」一档的系数取 $10^{-3}$，只是为了在默认的学习率上和「乘学习率」对齐。

</Callout>

## 推导

**记号。** $\theta$ 是参数，$\theta_0$ 是初始化，$g_t$ 是第 $t$ 步的梯度，$\eta$ 是学习率；$m_t$、$v_t$、$\hat m_t$、$\hat v_t$、$\beta_1$、$\beta_2$、$\epsilon$ 和「SGD、动量与 Adam：偏差修正、ε 与 β₂」那一页一样，$u_t = \hat m_t/(\sqrt{\hat v_t}+\epsilon)$ 是 Adam 不乘学习率的那一步。$\lambda$ 是 weight decay 的系数（L2 正则写成 $\tfrac{\lambda}{2}\lVert\theta\rVert^2$），$d$ 是每步的衰减（权重乘上 $1-d$，`torch` 的 AdamW 是 $d = \eta\lambda$），$q_t$ 是指数移动平均的输入。1711.05101 把学习率记作 $\alpha$，$c_t$ 是它的日程系数（论文记作 $\eta_t$）。$\tau$ 是按步计的时间尺度（2405.13698 记作 $\tau_{\text{iter}}$），$k$ 是回看的步数，$s$ 是求和的下标，$e$ 是自然对数的底。$B$ 是 batch 大小，$D$ 是训练的数据量，两者用同一个单位（比如 token），$D/B$ 是总步数；$N$ 是参数量。$C$ 是一行权重的个数，$r_t$ 是这行权重每个坐标的均方根，$\lVert\theta_t\rVert^2 = C r_t^2$。

**L2 和解耦的衰减。** SGD 下给 loss 加 $\tfrac{\lambda}{2}\lVert\theta\rVert^2$：

$$
\begin{aligned}
\theta_t &= \theta_{t-1} - \eta\,(g_t + \lambda\theta_{t-1}) \\
&= (1-\eta\lambda)\,\theta_{t-1} - \eta\, g_t
\end{aligned}
$$

Adam 加 L2 把 $g_t + \lambda\theta_{t-1}$ 当成梯度送进 $m_t$、$v_t$。AdamW（`torch.optim.AdamW` 的写法）的 $m_t$、$v_t$ 只用 $g_t$：

$$
\theta_t = (1-\eta\lambda)\,\theta_{t-1} - \eta\, u_t
$$

1711.05101 v3 算法 2 第 12 行是 $\theta_t = \theta_{t-1} - c_t(\alpha u_t + \lambda\theta_{t-1})$，衰减乘日程的系数 $c_t$，不乘学习率 $\alpha$；学习率不变时（$c_t = 1$）每步衰减 $\lambda$。

**指数移动平均。** 令 $d = \eta\lambda$、$q_t = -u_t/\lambda$：

$$
\begin{aligned}
\theta_t &= (1-d)\,\theta_{t-1} + d\, q_t \\
\theta_t &= (1-d)^t\theta_0 + \sum_{s=1}^{t} d\,(1-d)^{t-s} q_s
\end{aligned}
$$

系数加起来是 1。回看 $k$ 步，这 $k$ 步一共占 $1-(1-d)^k$；$k = \tau = 1/d$ 时约是 $1-1/e$。总步数是 $D/B$，$\tau$ 占训练的比例是 $\tau B/D = B/(\eta\lambda D)$。

**平衡范数。** 每步先乘 $1-d$，再加一个和权重垂直、每个坐标大小为 $\eta$ 的更新：

$$
\begin{aligned}
r_t^2 &= (1-d)^2\, r_{t-1}^2 + \eta^2 \\
r^2 &= \eta^2/(2d - d^2)
\end{aligned}
$$

$d = \eta\lambda$ 时 $\lVert\theta\rVert = \sqrt{C}\,r = \sqrt{\eta C/(2\lambda - \eta\lambda^2)}$（2305.17212 v4 式 (18)）。每步的更新 $\eta\sqrt C$ 和权重垂直，转角约 $\eta\sqrt C/\lVert\theta\rVert = \sqrt{2d - d^2}$。前提是 loss 对这行权重的尺度不变、更新互不相关，忽略 $\epsilon$ 和偏差修正（论文 §2、§3）。

## 手撕

NumPy，本页的手撕题。`adamw_step` 是 AdamW（`decoupled=True`）或 Adam 加 L2（`decoupled=False`）的一步，`param_groups` 把参数按维数分成衰减和不衰减的两组，`timescale` 算 $1/(\eta\lambda)$ 和它占训练的比例，`equilibrium_rms` 算平衡时每个坐标的均方根。守卫用到文件开头的 `_check_lr`、`_check_adam`、`_check_wd`、`_check_lam`、`_check_steps`、`_check_decay`（学习率是正的有限数，$t$ 是正整数，$\beta_1$、$\beta_2$ 在 $[0, 1)$ 里，$\epsilon$ 是非负的有限数，一步里的 $\lambda$ 可以是 0，时间尺度的 $\lambda$ 要是正的，步数是正整数，每步的衰减在 $(0, 1)$ 里），报错的话和图的 `src/lib/weight-decay.ts` 一样，只用 `numpy` 和 `math`。

<AnnotatedCode src="optimization/adamw.py" region="main" />

测试（`solutions/optimization/test_adamw.py`）核对：在 CPU 上用 float64 的 `torch.optim.AdamW`、`torch.optim.Adam(weight_decay=...)` 和 `Adam(decoupled_weight_decay=True)` 走 20 步（四组学习率、$\beta_1$、$\beta_2$、$\epsilon$、$\lambda$，含 $\lambda = 0$），每一步都对上，`torch` 2.12.0 和 2.15.0 都一样；一步是先衰减再更新，衰减乘的是 $\eta\lambda$；L2 一步拉回的量在二阶矩小的坐标上大约 950 倍，解耦的两个坐标一样；数据的梯度为 0 时 AdamW 是 $(1-\eta\lambda)^t\theta_0$，Adam 加 L2 每步缩约 $\eta$；不带动量的 `torch.optim.SGD` 的 `weight_decay` 等于先衰减；权重等于 $-u_t/\lambda$ 的指数移动平均，系数加起来是 1；两个参数组交给 `torch.optim.AdamW` 时和 `param_groups` 一样；时间尺度和 $B/(\eta\lambda D)$；计算题和对比题里的范数、转角和时间尺度；平衡值是递推的不动点、递推和式 (16) 的闭式一样；按符号更新的随机游走的均方根走到平衡值；守卫的两侧（$\lambda = 0$ 能过，报错里的数照 TypeScript 的 `String` 打印）；图里每个设定的读数和 `src/lib/weight-decay.ts` 逐个对上，没有读数挨着四舍五入的中点。
````

页面里有几处是本页自己算或推的，不挂到论文上：两个坐标的二阶矩差 $10^6$ 倍时 L2 一步拉回的量差约 950 倍、数据的梯度为 0 时 100 步后的 0.990 和 9.900、0.098 和 0.0998（测试算的，页面写了「本页算的」）；对比题里「衰减不乘学习率时平衡的转角和学习率无关」（页面写了「本页推的」，并说明 2309.14322 只报告了对学习率的敏感度降低）；$\eta = 3\times10^{-4}$、$\lambda = 0.1$ 时 $\tau$ 是 33333 步。本页用 $\tau$ 表示按步计的时间尺度（2405.13698 记作 $\tau_{\text{iter}}$），2505.13738 的比例写成 $B/(\eta\lambda D)$（论文把这个比例记作 $\tau$，页面在第一次出现时说了）。手撕题的题干只放短的行内代码：`torch.optim.Adam(weight_decay=...)` 放在题干里时，390 下它一个就比题干的框宽 17px（行内代码在题干里不折行），整页横向溢出（规划时 spec 的第五个测试这样报过）。

- [ ] **Step 9: sgd-momentum-adam、data-constrained-scaling、README**

先建页面再改 sgd-momentum-adam 的 `related`：`related` 要指向已有的页面，而且必须双向，构建才过。

`src/content/topics/pretraining/data-constrained-scaling.mdx`，「**正则。**」那一条的最后一句（只有这一处）：

原文：

```markdown
weight decay 作为优化器超参的细节，留给以后讲优化器的模块。
```

改成：

```markdown
weight decay 本身怎样起作用（和 L2 的区别、乘不乘学习率、时间尺度和平衡范数），见「AdamW 与 weight decay：解耦、时间尺度与平衡范数」那一页。
```

`src/content/topics/optimization/sgd-momentum-adam.mdx`，「直觉」最后一段的末尾（Task 2 写的）：

原文：

```markdown
反向传播怎样算出梯度、梯度裁剪最早怎样提出，见「MLP 反向传播」那一页。
```

改成：

```markdown
反向传播怎样算出梯度、梯度裁剪最早怎样提出，见「MLP 反向传播」那一页。Adam 怎样加 weight decay，见「AdamW 与 weight decay：解耦、时间尺度与平衡范数」那一页。
```

`src/content/topics/optimization/sgd-momentum-adam.mdx`，frontmatter 的 `related`（Task 2 写的）：

原文：

```yaml
related: [training-stability, mlp-backprop]
```

改成：

```yaml
related: [training-stability, mlp-backprop, adamw-weight-decay]
```

`tests/e2e/sgd-momentum-adam.spec.ts`，最后一个测试里 `related` 的断言（Task 2 写的）：

原文：

```ts
  expect(related).toEqual(['training-stability', 'mlp-backprop']);
```

改成：

```ts
  expect(related).toEqual(['training-stability', 'mlp-backprop', 'adamw-weight-decay']);
```

`README.md`，「联动高亮」那一条里 absolute-position 的 key 前面（Task 2 在它前面加了 sgd-momentum-adam 的 key）：

原文：

```markdown
；absolute-position 的 `pe`
```

改成：

```markdown
；adamw-weight-decay 的 `tau`（1 − 1/e 的虚线、圆点和第一行读数，对 `adamw.py` 里 `timescale` 的 return）、`decay`（左边的曲线和第二行读数，对 `adamw_step` 里解耦衰减的那一行）、`norm`（右边的曲线、平衡值的虚线和第三行读数，对 `equilibrium_rms` 的 return）；absolute-position 的 `pe`
```

`README.md`，手撕代码清单里 `position-encoding/absolute_position.py` 那一条前面（Task 2 在它前面加了 `optimization/adam.py`）：

原文：

```markdown
、`position-encoding/absolute_position.py`（NumPy
```

改成：

```markdown
、`optimization/adamw.py`（NumPy，测试用 CPU 上的 PyTorch，adamw-weight-decay 的手撕题；AdamW 和 Adam 加 L2 的一步、按维数分成衰减和不衰减的两个参数组、时间尺度 1/(ηλ) 和它占训练的比例、平衡时每个坐标的均方根，图里的读数用 `figure_readouts` 算。测试核对 float64 下和 `torch.optim.AdamW`、`torch.optim.Adam(weight_decay=...)`、`Adam(decoupled_weight_decay=True)` 走 20 步每一步都对上（`torch` 2.12.0 和 2.15.0），一步是先衰减再更新、衰减乘 ηλ，L2 在二阶矩小的坐标上拉回的量大约 950 倍、解耦的两个坐标一样，数据的梯度为 0 时 AdamW 是 (1 − ηλ)ᵗθ₀、Adam 加 L2 每步缩约 η，不带动量的 `torch.optim.SGD` 的 `weight_decay` 等于先衰减，权重是 −u/λ 的指数移动平均，两个参数组交给 `torch.optim.AdamW` 时一样，时间尺度和 B/(ηλD)，计算题和对比题里的范数、转角和时间尺度，平衡值是递推的不动点、递推和 2305.17212 式 (16) 的闭式一样，按符号更新的随机游走走到平衡值，守卫的两侧（λ = 0 能过，报错里的数照 TypeScript 的 `String` 打印），图里每个设定的读数和 `src/lib/weight-decay.ts` 一样、没有读数挨着四舍五入的中点）、`position-encoding/absolute_position.py`（NumPy
```

- [ ] **Step 10: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/adamw-weight-decay.spec.ts tests/e2e/sgd-momentum-adam.spec.ts tests/e2e/data-constrained-scaling.spec.ts tests/e2e/slider-track.spec.ts tests/e2e/samples.spec.ts tests/e2e/home.spec.ts tests/e2e/module.spec.ts tests/e2e/smoke.spec.ts`
Expected：`130 page(s) built`；0 failed。

E2E 也要抓得住典型的错误。每次只做一处修改，`npm run build` 后跑 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/adamw-weight-decay.spec.ts tests/e2e/sgd-momentum-adam.spec.ts tests/e2e/data-constrained-scaling.spec.ts`，看到失败后恢复（先 `cp` 到 `.superpowers/sdd/14a-logs/bak/`，看完 `cp` 回来，再 `cmp`）；最后一条改完恢复以后再 `npm run build` 一次：

- `{({ e, l, m }) => (` 改成 `{({ e: l, l: e, m }) => (`（`src/components/viz/WeightDecayExplorer.tsx`，η 和 λ 的滑块对调）：`2 failed`
- `.viz-svg [data-hl-on] .wdx__line, .viz-svg [data-hl-on] .wdx__ref { stroke: var(--link-hl);` 改成 `.viz-svg [data-hl-on] .wdx__line, .viz-svg [data-hl-on] .wdx__ref { stroke: var(--accent);`（`src/styles/viz.css`，点亮时还是 accent）：`2 failed`
- `.viz-svg .wdx__hitline, .viz-svg [data-hl-on] .wdx__hitline { fill: none; stroke: transparent; stroke-width: 12px; pointer-events: stroke; }` 改成 `.viz-svg .wdx__hitline, .viz-svg [data-hl-on] .wdx__hitline { fill: none; stroke: transparent; stroke-width: 12px; pointer-events: none; }`（`src/styles/viz.css`，粗线不接指针）：`4 failed`
- `.wdx__row-read[data-hl-on] { background:` 改成 `.wdx__row-read[data-hl-off] { background:`（`src/styles/viz.css`，读数行点亮时没有底色）：`2 failed`
- `.viz-svg [data-hl-on] .wdx__dot { fill: var(--link-hl);` 改成 `.viz-svg [data-hl-on] .wdx__dot { fill: var(--text);`（`src/styles/viz.css`，圆点点亮时不变色）：`2 failed`
- `html[data-hl-active]:not(:has(.wdx__tau[data-hl-on])) .viz-svg .wdx__pair--dot { opacity: 0.25; }` 改成 ``（`src/styles/viz.css`，圆点一对不变淡）：`4 failed`
- `html[data-hl-active]:not(:has(.wdx__share[data-hl-on], .wdx__norm[data-hl-on])) .viz-svg .wdx__pair--line` 改成 `html[data-hl-active]:not(:has(.wdx__share[data-hl-on])) .viz-svg .wdx__pair--line`（`src/styles/viz.css`，点亮范数一组时实线一对也变淡）：`4 failed`
- `.wdx__ref { stroke: var(--viz-muted); stroke-width: 1.5; stroke-dasharray: 4 3; }` 改成 `.wdx__ref { stroke: var(--viz-muted); stroke-width: 1.5; }`（`src/styles/viz.css`，虚线画成实线）：`2 failed`
- `  # @hl:tau` 改成 ``（`solutions/optimization/adamw.py`，timescale 的 return 没有 key）：`4 failed`
- `  LEGEND_Y: 171,` 改成 `  LEGEND_Y: 168,`（`src/lib/weight-decay.ts`，图例压住横轴的名字）：`1 failed`
- `  RX: 230,` 改成 `  RX: 236,`（`src/lib/weight-decay.ts`，最右的「10000」出了画板）：`2 failed`
- `变成 3333 步（0.33 倍）` 改成 `变成 3334 步（0.33 倍）`（`src/content/topics/optimization/adamw-weight-decay.mdx`，对比题的读数写错）：`2 failed`
- `左边不动，右边的平衡值和学习率成正比。` 改成 `左边不动，右边的平衡值和学习率成正比（2606.16899）。`（`src/content/topics/optimization/adamw-weight-decay.mdx`，2026 年 6 月以后的论文进了正文）：`2 failed`
- `weight decay 本身怎样起作用（和 L2 的区别、` 改成 `weight decay 怎样起作用（和 L2 的区别、`（`src/content/topics/pretraining/data-constrained-scaling.mdx`，指针句改了）：`2 failed`
- `Adam 怎样加 weight decay，见` 改成 `Adam 怎样加衰减，见`（`src/content/topics/optimization/sgd-momentum-adam.mdx`，sgd-momentum-adam 的指针句改了）：`2 failed`
- `<WeightDecayExplorer client:visible />` 改成 `<WeightDecayExplorer />`（`src/content/topics/optimization/adamw-weight-decay.mdx`，图不水合）：`8 failed`

第一条是 brief 点名的「η 和 λ 的滑块对调」：两个滑块都是 5 档、默认都在第 3 档，只有拖动以后的读数抓得住。接着是 Task 3 的样式（点亮时的 `--link-hl`、透明粗线接指针、读数行的底色、圆点点亮时变色、图例的三对按点亮的那组变淡、虚线），只有真的用指针点亮、在两种主题下查计算样式才抓得住；然后是本页的解法挂的 key、图例和右边面板的位置（Task 3 的单元测试也抓得住，这里是确认 E2E 在手机上也查出来）、对比题里的读数、2026 年 6 月以后的论文进了正文、两页指过来的句子和图的水合。去掉 sgd-momentum-adam 的 `related` 里的本页不用试，`related` 不是双向的话构建就失败。

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  144 passed (144)`、`Tests  1411 passed (1411)`（和 Task 3 一样）；pytest `1218 passed`（多了 `test_adamw.py` 的 15 个）；`130 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（没有这个 venv 就跳过）
Expected：`1218 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1770 passed`、`12 skipped`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 191、对比 111、计算 101、开放 114、手撕 85，共 602 题。

Run: `python3 -c 'import re;s=open("dist/index.html",encoding="utf-8").read();t=re.sub(r"<[^>]+>"," ",s);t=re.sub(r"\s+"," ",t);[print(m) for m in re.findall(r"(优化器与训练动态|位置编码|手撕代码) (\d+ 个知识点 · \d+ 题|待补充)",t)]'`
Expected：`('优化器与训练动态', '2 个知识点 · 11 题')`、`('位置编码', '7 个知识点 · 40 题')`、`('手撕代码', '105 个知识点 · 90 题')`。

Run: `command grep -n "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少\|乘以\|单作者\|省.*倍\|慢.*倍" src/content/topics/optimization/adamw-weight-decay.mdx solutions/optimization/adamw.py solutions/optimization/test_adamw.py tests/e2e/adamw-weight-decay.spec.ts`
Expected：没有输出。

Run: `command grep -n '@step:[0-9]* .*：' solutions/optimization/adamw.py`
Expected：没有输出。

本页按 id 引用的论文都在 `papers` 里，`papers` 里的每一篇正文都引到了，2026 年 6 月以后的 id 只出现在答案里：

```bash
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))))' src/content/topics/optimization/adamw-weight-decay.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' src/content/topics/optimization/adamw-weight-decay.mdx
```

Expected：`adamw-weight-decay.mdx [] []`，第二行 `[]`。

每句话最多一个全角冒号：

Run: `python3 .superpowers/sdd/10c-logs/colons.py src/content/topics/optimization/adamw-weight-decay.mdx src/content/topics/optimization/sgd-momentum-adam.mdx src/content/topics/pretraining/data-constrained-scaling.mdx`
Expected：没有输出（加的两句各引了一个带冒号的标题，句子里没有别的全角冒号）。

- [ ] **Step 12: 量公式、代码块和图**

起预览：`npx astro preview --port 4399 --host 127.0.0.1`（用 `lsof -nP -t -iTCP:4399 -sTCP:LISTEN` 找到监听的 PID，`ps -o command= -p <PID>` 确认是本仓库的 `astro preview`）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs optimization/adamw-weight-decay/ optimization/sgd-momentum-adam/ pretraining/data-constrained-scaling/; done`
Expected：两种配色一样。本页 `tables=[] displays=4 cut=0 minDisplaySlack=473 pageOverflow=0`，390 下 `pageOverflow=0 scrollingDisplays=0`；sgd-momentum-adam 和 Task 2 一样（`displays=5 cut=0 minDisplaySlack=488`）；data-constrained-scaling 是 `tables=[] displays=8 cut=0 minDisplaySlack=432 pageOverflow=0`，390 下 `pageOverflow=0 scrollingDisplays=0`（改的一句在答案里，和改以前一样）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs optimization/adamw-weight-decay/ optimization/sgd-momentum-adam/ pretraining/data-constrained-scaling/ optimization/`
Expected：1280 下四页都是 `scrollingPre=[] scrollingAc=[]`。390 下本页的 AnnotatedCode 在自己的框里多出 193px、手撕题答案里的代码块多出 309px，sgd-momentum-adam 和 data-constrained-scaling 的代码框也在 390 下滚动，不算问题（D62）；模块页是 `scrollingPre=[] scrollingAc=[]`。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/14a-logs/scripts/slack390.mjs optimization/adamw-weight-decay/ pretraining/data-constrained-scaling/`
Expected：本页 `displays=4 min390=63`（最窄的是指数移动平均的两行），data-constrained-scaling `displays=8 min390=22`（和改以前一样），没有 `LOW` 行。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/14a-logs/scripts/svgfit.mjs figure.viz-explorable optimization/adamw-weight-decay/`
Expected：`[1280] optimization/adamw-weight-decay/ texts=19 pageOverflow=0 svgWidth=704` 和 `[390] optimization/adamw-weight-decay/ texts=19 pageOverflow=0 svgWidth=294`，下面没有别的行（别的设定下有没有字出框、压住，由 spec 的第五个测试查）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/14a-logs/scripts/sliderw.mjs optimization/adamw-weight-decay/`
Expected：「学习率 η」「λ」「衰减」390 下都是 320px、480 下 410px、600 下 256px；601 下 397、442、423px，700 下 496、541、522px；800、900、1280、1600 下 222、267、248px；1024 下 210、255、236px。三条的名字高度都是 23px（一行）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/14a-logs/scripts/acwide.mjs optimization/adamw-weight-decay/`
Expected：一个代码框，`"cw": 758`、`"sw": 758`（不滚动），`"wide": []`（`adamw_step` 的签名拆成两行）。

量完按 PID 停掉预览，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 人工看一遍**

1280 和 390、亮色和暗色各看一遍：左边是从 0 升到 1 的份量曲线、$1-1/e$ 的横虚线和圆点，默认时圆点正好在左边面板的右边框上；右边对数轴上的均方根从 0.02 往上走，横虚线是平衡值 0.071。把学习率拖到最右，圆点左移到 3333 步、右边的曲线贴上平衡值；切到「不乘学习率」，圆点回到右边框、右边的平衡值升到 0.21；把 $\lambda$ 拖到 0.01，圆点不见。指着代码里挂了 key 的三行，图里对应的曲线、虚线、圆点和读数亮起来；指着曲线或虚线，对应的代码亮；点亮 `tau` 时图例的实线一对变淡，点亮 `decay` 时虚线和圆点两对变淡，点亮 `norm` 时圆点一对变淡；390 下三个滑块各占一行，名字都只占一行，图例不压住「回看的步数 k」，读数不出框。手撕题的题干在 390 下不出框。「推导」一节的式子在 390 下不滚动。

- [ ] **Step 14: 提交**

```bash
git add solutions/optimization/adamw.py solutions/optimization/test_adamw.py src/content/topics/optimization/adamw-weight-decay.mdx tests/e2e/adamw-weight-decay.spec.ts src/content/topics/pretraining/data-constrained-scaling.mdx src/content/topics/optimization/sgd-momentum-adam.mdx tests/e2e/sgd-momentum-adam.spec.ts README.md
git commit -m "feat: adamw-weight-decay topic, the second page of the optimization module, with why L2 and weight decay coincide under SGD and not under Adam (1711.05101 v3's propositions 1 and 2, algorithm 2 decaying by the schedule multiplier and not the learning rate, a 15% relative test-error improvement on CIFAR-10 and ImageNet32x32 and 'largely decouples'; the page's own test giving a 950-fold difference in the L2 pull between second moments of 1e-6 and 1, and with no data gradient AdamW scaling 1 and 10 to 0.990 and 9.900 while Adam with L2 takes about eta off each), the weights as an exponential average of -u/lambda (2405.13698 v3 eq. 5 and 6 with its caveat that the inputs are correlated, a timescale of 1/(eta lambda) steps, 33333 at eta = 3e-4 and lambda = 0.1, its multi-epoch scope), the fraction B/(eta lambda D) of 2505.13738 v2 (eq. 2, the fit 1.084 (D/N)^-0.527 in fig. 1 and eq. 3 and -0.520 in the appendix text), 2502.15938 v2's linear decay to zero at 610M and 80 tokens per parameter, the equilibrium norm and angle of 2305.17212 v4 (eq. 16 and 18, table 1, sqrt(eta C/(2 lambda - eta lambda^2)) = 4.53 for C = 4096, eta = 1e-3, lambda = 0.1, an angle of 0.0141 rad and 3.24e-3 rad with momentum, its scale-invariance and random-walk assumptions and section 3.3's reading of Adam with L2), 2309.14322 v2's independent weight decay as the other way of writing it, and three 2026 papers only in answers (2606.16899, 2608.24814, 2611.29588); WeightDecayExplorer in the figure section with a warning that it is a random-walk toy, the figure-anchored compare question (tau 10000 steps, 9.5%, 36.8%, 0.066 and 0.071 at the default; 3333 steps, 5.0% and 0.12 at eta = 3e-3; 10000 steps and 0.20 against 0.21 without the learning rate; the angles 0.014, 0.024 and 0.014), and a NumPy solution adamw_step (decoupled or L2), param_groups, timescale and equilibrium_rms tested against float64 torch.optim.AdamW, torch.optim.Adam(weight_decay=...) and Adam(decoupled_weight_decay=True) for 20 steps on torch 2.12.0 and 2.15.0 (four settings with lambda = 0 among them), the decay before the moments, the L2 pull ratio, the zero-gradient case, SGD's weight_decay as proposition 1, the exponential average unrolled, two parameter groups against torch, the timescale and its fraction, the fixed point against eq. 16, a sign random walk reaching the equilibrium, the numbers of the calc and compare answers, the guards on both sides with TypeScript's number printing and the readouts equal to src/lib/weight-decay.ts at every setting (61 mutations killed on both Pythons), and E2E whose theme test points for real at the share curve, the 1 - 1/e line and the norm curve in both themes and the legend pairs dimming by group (16 E2E mutations killed); the code question's stem keeps its inline code short enough for 390px; sgd-momentum-adam's intuition points here and lists it as related, data-constrained-scaling's regularisation item points here instead of to a later module, README lists the keys and the solution (Vitest 144 files / 1411, pytest 1218, 130 pages)"
```

---

### Task 5: lion-sign-descent 的 Explorable（`SteepestExplorer`）

**推荐模型：** standard（三个新文件照抄；CSS 末尾追加；README 一处按原文替换）

**Files:**
- Create: `src/lib/steepest.ts`、`src/components/viz/SteepestExplorer.tsx`、`tests/unit/steepest.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `stx__` 一节）、`README.md`（图组件清单，Task 3 加的 `WeightDecayExplorer` 那一条后面）

**Interfaces:**
- Consumes：`Explorable`、`Board`、全站的联动高亮（和 Task 1、Task 3 一样的用法）。不依赖前面几个任务的文件。
- Produces：
  - `src/lib/steepest.ts`：设定 `ST_ANGLES`（0°、15°、…、90°）、`ST_NORMS`（`ℓ2`、`ℓ∞`）、`ST_INIT`（`{ angle: 2, norm: 0 }`，是档的下标：30°、$\ell_2$）、`ST_H`（锐度 1）；`stGrad(deg)`（$(\cos\varphi, \sin\varphi)$，小于 $10^{-12}$ 的坐标写成 0）、`stArgmax(g, norm)`（单位球上和 $g$ 内积最大的方向 $u$：`norm` 是 0 时 $g/\lVert g\rVert_2$，1 时 $\operatorname{sign}(g)$，$\operatorname{sign}(0) = 0$）、`stDual(g, norm)`（$g^\top u$）、`stStep(g, norm, h)`（$-(g^\top u/h)\,u$）、`stAngle(g, norm)`（$u$ 和 $g$ 的夹角，度）、`stCurve(norm)`（$\varphi = 0°, 1°, \dots, 90°$ 的 91 个对偶范数）、`stReadouts(deg, norm)`（`norm`、`u`、`ulen`、`angle`、`dual`、`step`）；几何 `STX`、`stxPt`、`stxA`、`stxV`。坏的参数抛整句：`the angle must be in [0, 90] degrees, got …`、`the norm switch is 0 or 1, got …`、`a gradient of two finite numbers, got …`、`the sharpness must be a positive finite number, got …`（Task 6 的 `lion.py` 的图的孪生用同样的话），以及点出了画板的范围。
  - `src/components/viz/SteepestExplorer.tsx`：命名导出 `SteepestPlot({ ai, norm })`、默认导出 `SteepestExplorer`（页面里用 `client:visible`），两个滑块的参数导出成 `ST_PARAMS`。滑块的 key 是 `a`、`n`，名字是「梯度方向 φ」「范数」。
  - 联动 key：`dir`（左边当前范数的方向 $u$ 和第一行读数）、`dual`（右边当前范数的曲线和圆点、第二行读数）、`step`（左边的一步 $\Delta\theta$ 和第三行读数）。Task 6 的解法给这三个 key 各挂一行代码。
  - 类名（Task 6 的 E2E 用）：`stx`（`data-angle`、`data-norm`）、`stx__ball`（当前的一个带 `stx__ball--on`）、`stx__g`、`stx__gtip`、`stx__dir`、`stx__step`、`stx__dual`、`stx__hitline`、`stx__u`、`stx__u--other`、`stx__utip`、`stx__stepline`、`stx__stepdot`、`stx__curve`、`stx__curve--other`、`stx__dot`、`stx__frame`、`stx__axis`、`stx__grid`、`stx__tick`、`stx__ytick`、`stx__title`、`stx__key`、`stx__pair`（`--g`、`--cur`、`--other`、`--step`）、`stx__swatch`、`stx__name`、`stx__read`、`stx__row-read`、`stx__note`，读数的 `b[data-v]`（`u`、`ulen`、`angle`、`dual`、`step`）。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/steepest.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import SteepestExplorer, { ST_PARAMS, SteepestPlot } from '../../src/components/viz/SteepestExplorer';
import { ST_ANGLES, ST_H, ST_INIT, ST_NORMS, STX, stAngle, stArgmax, stCurve, stDual, stGrad, stReadouts, stStep, stxA, stxPt, stxV } from '../../src/lib/steepest';

const render = (ai: number, norm: number) => renderToStaticMarkup(<SteepestPlot ai={ai} norm={norm} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const line = (r: ReturnType<typeof stReadouts>) => `${r.u}/${r.ulen}/${r.angle}/${r.dual}/${r.step}`;
// 每个角度的读数：方向 u / ‖u‖₂ / u 和 g 的夹角 / 对偶范数 gᵀu / h = 1 时一步的 ℓ2 长度，按 0°、15°、…、90° 排
const L2 = '(1.00, 0.00)/1.00/0°/1.00/1.00 (0.97, 0.26)/1.00/0°/1.00/1.00 (0.87, 0.50)/1.00/0°/1.00/1.00 (0.71, 0.71)/1.00/0°/1.00/1.00 (0.50, 0.87)/1.00/0°/1.00/1.00 (0.26, 0.97)/1.00/0°/1.00/1.00 (0.00, 1.00)/1.00/0°/1.00/1.00';
const LINF = '(1.00, 0.00)/1.00/0°/1.00/1.00 (1.00, 1.00)/1.41/30°/1.22/1.73 (1.00, 1.00)/1.41/15°/1.37/1.93 (1.00, 1.00)/1.41/0°/1.41/2.00 (1.00, 1.00)/1.41/15°/1.37/1.93 (1.00, 1.00)/1.41/30°/1.22/1.73 (0.00, 1.00)/1.00/0°/1.00/1.00';

describe('the gradient, the two unit balls and the steepest-descent step', () => {
  it('the slider values, the switch and the sharpness', () => {
    expect(ST_ANGLES).toEqual([0, 15, 30, 45, 60, 75, 90]);
    expect(ST_NORMS).toEqual(['ℓ2', 'ℓ∞']);
    expect(ST_INIT).toEqual({ angle: 2, norm: 0 });
    expect(ST_H).toBe(1);
  });

  it('the gradient (cos φ, sin φ) with the 6 × 10⁻¹⁷ of cos 90° set to 0, and its guard on both sides', () => {
    expect(stGrad(0)).toEqual([1, 0]);
    expect(stGrad(90)).toEqual([0, 1]);
    expect(Math.cos(Math.PI / 2)).toBeGreaterThan(0); // 不归零的话 sign 会给 1
    const g = stGrad(30);
    expect(g[0]).toBeCloseTo(Math.sqrt(3) / 2, 15);
    expect(g[1]).toBeCloseTo(0.5, 15);
    expect(Math.hypot(...stGrad(75))).toBeCloseTo(1, 15);
    for (const bad of [-1, 91, NaN]) expect(() => stGrad(bad)).toThrow(`the angle must be in [0, 90] degrees, got ${bad}`);
  });

  it('the direction of largest inner product: g/‖g‖₂ on the ℓ2 ball, sign(g) on the ℓ∞ ball, with sign(0) = 0', () => {
    expect(stArgmax([3, 4], 0)).toEqual([0.6, 0.8]);
    expect(stArgmax([3, -4], 1)).toEqual([1, -1]);
    expect(stArgmax([-0.2, 5], 1)).toEqual([-1, 1]);
    // 一个坐标是 0：ℓ∞ 上和 g 内积最大的是一整条边，sign 取中点；−0 也写成 0
    expect(stArgmax([0, 2], 1)).toEqual([0, 1]);
    expect(Object.is(stArgmax([-0, 2], 1)[0], 0)).toBe(true);
    expect(stArgmax([0, 0], 0)).toEqual([0, 0]);
    expect(stArgmax([0, 0], 1)).toEqual([0, 0]);
    // ℓ∞ 的方向不再除以 ℓ2 范数：长度是 √2，不是 1
    expect(Math.hypot(...stArgmax([1, 2], 1))).toBeCloseTo(Math.SQRT2, 15);
    for (const bad of [2, -1, 0.5, NaN]) expect(() => stArgmax([1, 1], bad)).toThrow(`the norm switch is 0 or 1, got ${bad}`);
    expect(() => stArgmax([1], 0)).toThrow('a gradient of two finite numbers, got 1 numbers');
    expect(() => stArgmax([1, 2, 3], 0)).toThrow('a gradient of two finite numbers, got 3 numbers');
    expect(() => stArgmax([], 1)).toThrow('a gradient of two finite numbers, got 0 numbers');
    expect(() => stArgmax([1, NaN], 1)).toThrow('a gradient of two finite numbers, got 1, NaN');
    expect(() => stArgmax([Infinity, 0], 0)).toThrow('a gradient of two finite numbers, got Infinity, 0');
  });

  it('the dual norm gᵀu: ‖g‖₂ for ℓ2 and ‖g‖₁ for ℓ∞, the largest inner product over each unit ball', () => {
    for (const g of [[3, 4], [-1, 2], [0.3, -0.7], [0, -5]]) {
      expect(stDual(g, 0)).toBeCloseTo(Math.hypot(g[0], g[1]), 14);
      expect(stDual(g, 1)).toBeCloseTo(Math.abs(g[0]) + Math.abs(g[1]), 14);
      // 球面上 720 个方向（ℓ2）和正方形边上 800 个点（ℓ∞）里，内积最大的就是它
      let b2 = -Infinity;
      let bi = -Infinity;
      for (let k = 0; k < 720; k++) b2 = Math.max(b2, g[0] * Math.cos((k * Math.PI) / 360) + g[1] * Math.sin((k * Math.PI) / 360));
      for (let k = 0; k <= 200; k++) {
        const s = -1 + k / 100;
        for (const [x, y] of [[1, s], [-1, s], [s, 1], [s, -1]]) bi = Math.max(bi, g[0] * x + g[1] * y);
      }
      expect(b2).toBeLessThanOrEqual(stDual(g, 0) + 1e-12);
      expect(stDual(g, 0) - b2).toBeLessThan(1e-4 * Math.hypot(g[0], g[1]));
      expect(bi).toBeCloseTo(stDual(g, 1), 12);
    }
  });

  it('the step −(gᵀu/h) u minimises gᵀΔ + (h/2)‖Δ‖² for both norms (2409.20325 v2 propositions 1 and 2), with h varied', () => {
    const g = [0.6, -0.25];
    for (const h of [1, 2, 0.5]) {
      for (const norm of [0, 1]) {
        const s = stStep(g, norm, h);
        const want = stArgmax(g, norm).map((x) => -(stDual(g, norm) / h) * x);
        expect(s[0]).toBeCloseTo(want[0], 15);
        expect(s[1]).toBeCloseTo(want[1], 15);
        // 网格上找二次模型的最小值：网格的间距 0.005，最小点离步长的结果不到一格
        const nrm = (x: number, y: number) => (norm === 0 ? Math.hypot(x, y) : Math.max(Math.abs(x), Math.abs(y)));
        let best = Infinity;
        let at = [0, 0];
        for (let i = -400; i <= 400; i++)
          for (let j = -400; j <= 400; j++) {
            const x = i * 0.005;
            const y = j * 0.005;
            const f = g[0] * x + g[1] * y + (h / 2) * nrm(x, y) ** 2;
            if (f < best) {
              best = f;
              at = [x, y];
            }
          }
        expect(Math.abs(at[0] - s[0])).toBeLessThanOrEqual(0.005);
        expect(Math.abs(at[1] - s[1])).toBeLessThanOrEqual(0.005);
      }
    }
    // ℓ∞ 一步的大小由 ‖g‖₁ 定：只走 −u/h 的话差得很远
    expect(stStep([0.6, -0.25], 1, 1)).toEqual([-0.85, 0.85]);
    expect(stStep([3, 4], 0, 2)).toEqual([-1.5, -2]);
    expect(stStep([0, 0], 1, 1)).toEqual([0, 0]);
    for (const bad of [0, -1, Infinity, NaN]) expect(() => stStep([1, 1], 0, bad)).toThrow(`the sharpness must be a positive finite number, got ${bad}`);
    expect(stStep([1, 1], 0, 1e-9)[0]).toBeCloseTo(-1e9, 3);
  });

  it('the angle between t and g: 0 on the ℓ2 ball, |45° − φ| on the ℓ∞ ball (cos clipped to 1, which it passes at 15° on the ℓ2 ball)', () => {
    for (const d of ST_ANGLES) {
      expect(stAngle(stGrad(d), 0)).toBeCloseTo(0, 5);
      expect(stAngle(stGrad(d), 1)).toBeCloseTo(d === 0 || d === 90 ? 0 : Math.abs(45 - d), 5);
    }
    // 上面的循环里 15°、ℓ2 的 cos 在 V8 里是 1 + 4 × 10⁻¹⁶，不截的话读数是 NaN°；acos 在 1 附近只准到约 10⁻⁶ 度
    expect(stAngle([1, 1], 1)).toBeCloseTo(0, 5);
    expect(stAngle([1, -1], 1)).toBeCloseTo(0, 5);
    expect(stAngle([3, 1], 1)).toBeCloseTo((Math.atan2(1, 1) - Math.atan2(1, 3)) * (180 / Math.PI), 12);
  });

  it('the readouts at every angle and both norms, none near a rounding midpoint', () => {
    expect(ST_ANGLES.map((d) => line(stReadouts(d, 0))).join(' ')).toBe(L2);
    expect(ST_ANGLES.map((d) => line(stReadouts(d, 1))).join(' ')).toBe(LINF);
    expect(stReadouts(30, 1).norm).toBe('ℓ∞');
    expect(stReadouts(30, 0).norm).toBe('ℓ2');
    // 两位小数的读数离 x.xx5 都在 3 × 10⁻⁴ 以外（最近的是 ℓ∞ 在 15° 的 ‖g‖₁ = 1.22474），角度离 x.5° 都远
    for (const norm of [0, 1])
      for (const d of ST_ANGLES) {
        const g = stGrad(d);
        const u = stArgmax(g, norm);
        const s = stStep(g, norm, 1);
        for (const x of [u[0], u[1], Math.hypot(u[0], u[1]), stDual(g, norm), Math.hypot(s[0], s[1])]) {
          const r = (x * 100) % 1;
          expect(Math.abs(r - 0.5)).toBeGreaterThan(0.02);
        }
        expect(Math.abs((stAngle(g, norm) % 1) - 0.5)).toBeGreaterThan(0.4);
      }
  });

  it('the two curves: 91 dual norms from 0° to 90°, flat at 1 for ℓ2 and cos φ + sin φ for ℓ∞', () => {
    const c2 = stCurve(0);
    const ci = stCurve(1);
    expect(c2).toHaveLength(91);
    expect(ci).toHaveLength(91);
    for (let d = 0; d <= 90; d++) {
      expect(c2[d]).toBeCloseTo(1, 15);
      expect(ci[d]).toBeCloseTo(Math.abs(stGrad(d)[0]) + Math.abs(stGrad(d)[1]), 15);
    }
    expect(Math.max(...ci)).toBeCloseTo(Math.SQRT2, 15);
    expect(ci[45]).toBe(Math.max(...ci));
    // 开关由 stArgmax 查
    for (const bad of [2, -1, NaN]) expect(() => stCurve(bad)).toThrow(`the norm switch is 0 or 1, got ${bad}`);
  });
});

describe('SteepestPlot', () => {
  it('the geometry helpers, with their guards and the layout', () => {
    expect(stxPt(0, 0)).toEqual([96, 86]);
    expect(stxPt(1, 1)).toEqual([136, 46]);
    expect(stxPt(-1, 0.5)).toEqual([56, 66]);
    expect(stxPt(-1.6, -1.6)).toEqual([32, 150]);
    for (const [x, y] of [[1.61, 0], [0, -1.61], [NaN, 0]]) expect(() => stxPt(x, y)).toThrow(`a point inside the box, got ${x}, ${y}`);
    expect([stxA(0), stxA(45), stxA(90)]).toEqual([230, 305, 380]);
    expect([stxV(1.5), stxV(1.2), stxV(1), stxV(0.9)]).toEqual([22, 86, 128.67, 150]);
    for (const bad of [-1, 91, NaN]) expect(() => stxA(bad)).toThrow(`the angle must be in [0, 90] degrees, got ${bad}`);
    for (const bad of [0.89, 1.51, NaN]) expect(() => stxV(bad)).toThrow(`a dual norm in [0.9, 1.5], got ${bad}`);
    // 左边的框和右边的面板一样高；ℓ∞ 在 45° 的一步 √2 × (1, 1) 还在框里；右边纵轴的「1.4」（9px，约宽 13）不压住左边的框；
    // 最右的「90°」约宽 15，一半 7.5，离画板的右边还要 1.5；横轴的名字和图例隔 15（和 Task 3 一样），图例的字框离画板的下边还要 0.5
    expect(STX.CY - STX.BOX).toBe(STX.PY);
    expect(STX.CY + STX.BOX).toBe(STX.PY + STX.PH);
    expect(Math.SQRT2 * STX.R).toBeLessThan(STX.BOX);
    expect(STX.CX + STX.BOX + 13 + 3 + 20).toBeLessThanOrEqual(STX.RX);
    expect(STX.RX + STX.PW + 7.5 + 1.5).toBeLessThanOrEqual(STX.W);
    expect(STX.TICK_Y - 9).toBeGreaterThan(STX.PY + STX.PH);
    expect(STX.LEGEND_Y - (STX.TICK_Y + 11)).toBeGreaterThanOrEqual(15);
    expect(STX.LEGEND_Y + 2.7 + 0.5).toBeLessThanOrEqual(STX.H);
  });

  it('the two balls with the current one marked, the axes, the ticks and the titles', () => {
    const l2 = render(2, 0);
    expect(l2).toContain('<circle class="stx__ball stx__ball--on" cx="96" cy="86" r="40"></circle><rect class="stx__ball" x="56" y="46" width="80" height="80"></rect>');
    expect(render(2, 1)).toContain('<circle class="stx__ball" cx="96" cy="86" r="40"></circle><rect class="stx__ball stx__ball--on" x="56" y="46" width="80" height="80"></rect>');
    expect(l2).toContain('<rect class="stx__frame" x="32" y="22" width="128" height="128"></rect><line class="stx__axis" x1="32" y1="86" x2="160" y2="86"></line><line class="stx__axis" x1="96" y1="22" x2="96" y2="150"></line>');
    expect([...l2.matchAll(/class="stx__tick" x="([^"]+)" y="([^"]+)" text-anchor="middle">([^<]*)</g)].map((m) => `${m[3]}@${m[1]},${m[2]}`)).toEqual([
      '−1@56,161',
      '0@96,161',
      '1@136,161',
      '0°@230,161',
      '45°@305,161',
      '90°@380,161',
      '梯度方向 φ@305,172',
    ]);
    expect([...l2.matchAll(/class="stx__ytick" x="227" y="([^"]+)" text-anchor="end">([^<]*)</g)].map((m) => `${m[2]}@${m[1]}`)).toEqual(['1@131.67', '1.2@89', '1.4@46.33']);
    expect([...l2.matchAll(/<line class="stx__grid" x1="230" y1="([^"]+)" x2="380" y2="([^"]+)"/g)].map((m) => `${m[1]}=${m[2]}`)).toEqual(['128.67=128.67', '86=86', '43.33=43.33']);
    expect(l2).toContain('<text class="stx__title" x="32" y="16">单位球（半径 1）</text><text class="stx__title" x="230" y="16">对偶范数 gᵀu</text>');
    expect(l2).toContain('<rect class="stx__frame" x="230" y="22" width="150" height="128"></rect>');
  });

  it('g, the two directions t, the step and the dot sit where the lib puts them', () => {
    // 30°、ℓ2：u 就是 g，另一个范数（ℓ∞）的 u 是 (1, 1)，一步是 −g
    const l2 = render(2, 0);
    const g = stGrad(30).map((x) => x);
    const [gx, gy] = stxPt(g[0], g[1]);
    expect(l2).toContain(`<line class="stx__u stx__u--other" x1="96" y1="86" x2="136" y2="46"></line><line class="stx__g" x1="96" y1="86" x2="${gx}" y2="${gy}"></line><circle class="stx__gtip" cx="${gx}" cy="${gy}" r="2"></circle>`);
    expect(l2).toContain(`<g class="stx__dir" data-hl="dir"><line class="stx__hitline" x1="96" y1="86" x2="${gx}" y2="${gy}"></line><line class="stx__u" x1="96" y1="86" x2="${gx}" y2="${gy}"></line><circle class="stx__utip" cx="${gx}" cy="${gy}" r="2.5"></circle></g>`);
    const [sx, sy] = stxPt(-g[0], -g[1]);
    expect(l2).toContain(`<g class="stx__step" data-hl="step"><line class="stx__hitline" x1="96" y1="86" x2="${sx}" y2="${sy}"></line><line class="stx__stepline" x1="96" y1="86" x2="${sx}" y2="${sy}"></line><circle class="stx__stepdot" cx="${sx}" cy="${sy}" r="3"></circle></g>`);
    expect([gx, gy, sx, sy]).toEqual([130.64, 66, 61.36, 106]);
    expect(l2).toContain(`<circle class="stx__dot" cx="${stxA(30)}" cy="${stxV(1)}" r="3"></circle>`);
    // 30°、ℓ∞：u 是 (1, 1)，另一个范数（ℓ2）的 u 是 g，一步是 −1.366 × (1, 1)，圆点在 cos 30° + sin 30° 上
    const li = render(2, 1);
    expect(li).toContain(`<line class="stx__u stx__u--other" x1="96" y1="86" x2="${gx}" y2="${gy}"></line><line class="stx__g" x1="96" y1="86" x2="${gx}" y2="${gy}"></line><circle class="stx__gtip" cx="${gx}" cy="${gy}" r="2"></circle>`);
    expect(li).toContain('<line class="stx__u" x1="96" y1="86" x2="136" y2="46"></line><circle class="stx__utip" cx="136" cy="46" r="2.5"></circle>');
    expect(li).toContain('<circle class="stx__stepdot" cx="41.36" cy="140.64" r="3"></circle>');
    expect(li).toContain(`<circle class="stx__dot" cx="280" cy="${stxV((Math.sqrt(3) + 1) / 2)}" r="3"></circle>`);
    expect(stxV((Math.sqrt(3) + 1) / 2)).toBe(50.58);
    // 0°、ℓ∞：sign(0) = 0，u 是 (1, 0)，不是 (1, 1)
    expect(render(0, 1)).toContain('<line class="stx__u" x1="96" y1="86" x2="136" y2="86"></line>');
    // 90°、ℓ∞：cos 90° 归零以后 u 是 (0, 1)
    expect(render(6, 1)).toContain('<line class="stx__u" x1="96" y1="86" x2="96" y2="46"></line>');
    // 45°、ℓ∞：一步最长，√2 × (1, 1) 落在框里
    expect(render(3, 1)).toContain('<circle class="stx__stepdot" cx="39.43" cy="142.57" r="3"></circle>');
  });

  it('the curves: the current norm in the dual group, the other one dashed outside it', () => {
    const pts = (n: number) => stCurve(n).map((y, d) => `${stxA(d)},${stxV(y)}`).join(' ');
    const l2 = render(2, 0);
    expect(l2).toContain(`<polyline class="stx__curve stx__curve--other" points="${pts(1)}"></polyline><g class="stx__dual" data-hl="dual"><polyline class="stx__hitline" points="${pts(0)}"></polyline><polyline class="stx__curve" points="${pts(0)}"></polyline>`);
    const li = render(2, 1);
    expect(li).toContain(`<polyline class="stx__curve stx__curve--other" points="${pts(0)}"></polyline><g class="stx__dual" data-hl="dual"><polyline class="stx__hitline" points="${pts(1)}"></polyline><polyline class="stx__curve" points="${pts(1)}"></polyline>`);
    expect(pts(1).split(' ')[45]).toBe('305,40.3');
    expect(pts(0).split(' ')[0]).toBe('230,128.67');
  });

  it('the legend pairs, and each key on one figure group and one readout row', () => {
    const html = render(2, 0);
    expect(html).toContain('<g class="stx__pair stx__pair--g"><line class="stx__swatch stx__g" x1="4" y1="184" x2="16" y2="184"></line><text class="stx__name" x="20" y="187">梯度 g</text></g>');
    expect(html).toContain('<g class="stx__pair stx__pair--cur"><line class="stx__swatch stx__u" x1="66" y1="184" x2="78" y2="184"></line><text class="stx__name" x="82" y="187">当前范数</text></g>');
    expect(html).toContain('<g class="stx__pair stx__pair--other"><line class="stx__swatch stx__u--other" x1="136" y1="184" x2="148" y2="184"></line><text class="stx__name" x="152" y="187">另一个范数</text></g>');
    expect(html).toContain('<g class="stx__pair stx__pair--step"><circle class="stx__swatch stx__stepdot" cx="218" cy="184" r="3"></circle><text class="stx__name" x="224" y="187">一步 Δθ（h = 1）</text></g>');
    for (const [ai, n] of [[2, 0], [0, 1], [6, 1]]) {
      const h = render(ai, n);
      for (const k of ['dir', 'dual', 'step']) expect(count(h, new RegExp(`data-hl="${k}"`, 'g'))).toBe(2);
      expect(count(h, /data-hl=/g)).toBe(6);
      expect(h).not.toContain('<!--');
    }
  });

  it('the readout rows carry their keys and the numbers, and the aria-label says the same', () => {
    const l2 = render(2, 0);
    expect(['u', 'ulen', 'angle', 'dual', 'step'].map((k) => v(l2, k))).toEqual(['(0.87, 0.50)', '1.00', '0°', '1.00', '1.00']);
    expect(l2).toContain('<p class="stx__row-read" data-hl="dir">方向 u = <b data-v="u">(0.87, 0.50)</b>，‖u‖₂ = <b data-v="ulen">1.00</b>，和 g 的夹角 <b data-v="angle">0°</b></p>');
    expect(l2).toContain('<p class="stx__row-read" data-hl="dual">对偶范数 gᵀu = ‖g‖₂ = <b data-v="dual">1.00</b></p>');
    expect(l2).toContain('<p class="stx__row-read" data-hl="step">h = 1 时一步 Δθ = −(gᵀu/h) u，长度 ‖Δθ‖₂ = <b data-v="step">1.00</b></p>');
    expect(l2).toContain('aria-label="ℓ2 范数、梯度方向 φ = 30°：方向 u = (0.87, 0.50)，和 g 的夹角 0°，对偶范数 gᵀu = 1.00，h = 1 时一步的长度 1.00"');
    expect(l2).toContain('data-angle="30" data-norm="0"');
    const li = render(1, 1);
    expect(['u', 'ulen', 'angle', 'dual', 'step'].map((k) => v(li, k))).toEqual(['(1.00, 1.00)', '1.41', '30°', '1.22', '1.73']);
    expect(li).toContain('<p class="stx__row-read" data-hl="dual">对偶范数 gᵀu = ‖g‖₁ = <b data-v="dual">1.22</b></p>');
    expect(li).toContain('aria-label="ℓ∞ 范数、梯度方向 φ = 15°：方向 u = (1.00, 1.00)，和 g 的夹角 30°，对偶范数 gᵀu = 1.22，h = 1 时一步的长度 1.73"');
    expect(li).toContain('data-angle="15" data-norm="1"');
  });

  it('the explorer starts at 30° on the ℓ2 ball, with the two slider labels and the note', () => {
    const html = renderToStaticMarkup(<SteepestExplorer />);
    expect(html).toContain('<figure class="viz-explorable" aria-label="最速下降：拖动梯度的方向、切换 ℓ2 和 ℓ∞ 范数，看单位球上的方向、对偶范数和一步的长度">');
    expect(html).toContain(
      '<p class="stx__note">示意：二维的梯度 g = (cos φ, sin φ)，ℓ2 长度是 1。照 2409.20325 的命题 1，在单位球上找和 g 内积最大的方向 u（左边，ℓ2 的单位球是圆，ℓ∞ 的是正方形），gᵀu 就是 g 的对偶范数（右边，ℓ2 的是 ‖g‖₂ = 1，ℓ∞ 的是 ‖g‖₁ = cos φ + sin φ），锐度为 h 时最速下降的一步是 Δθ = −(gᵀu/h) u，图里 h = 1。ℓ∞ 的 u 是 sign(g)（命题 2）；φ = 0° 或 90° 时 g 有一个坐标是 0，和 g 内积最大的方向是正方形的一整条边，sign 取 0，落在这条边的中点。图里的数都由这个设定精确算出。</p>',
    );
    expect([...html.matchAll(/<span>([^<]*)<\/span>/g)].map((m) => m[1])).toEqual(['梯度方向 φ', '范数']);
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((m) => m[1])).toEqual(['30°', 'ℓ2']);
    expect(html).toContain('data-angle="30" data-norm="0"');
    expect(html).not.toContain('<!--');
  });

  it('ST_PARAMS: the angle and norm sliders, with every step’s format', () => {
    expect(ST_PARAMS.some((q) => 'step' in q)).toBe(false);
    expect(ST_PARAMS.map((q) => [q.key, q.label, q.min, q.max, q.initial])).toEqual([
      ['a', '梯度方向 φ', 0, 6, 2],
      ['n', '范数', 0, 1, 0],
    ]);
    expect([0, 1, 2, 3, 4, 5, 6].map((i) => ST_PARAMS[0].format(i))).toEqual(['0°', '15°', '30°', '45°', '60°', '75°', '90°']);
    expect([0, 1].map((i) => ST_PARAMS[1].format(i))).toEqual(['ℓ2', 'ℓ∞']);
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/steepest.test.tsx`
Expected：失败，报找不到 `../../src/components/viz/SteepestExplorer`（文件还不存在），`Tests  no tests`。

- [ ] **Step 3: 方向、对偶范数、一步和几何**

新建 `src/lib/steepest.ts`：

```ts
/**
 * lion-sign-descent 的图的设定（示意）：二维的梯度 g = (cos φ, sin φ)（ℓ2 长度是 1），φ 从 0° 到 90°。
 * 照 2409.20325 v2 的命题 1：在某个范数的单位球上找和 g 内积最大的方向 u，gᵀu 就是 g 的对偶范数，
 * 锐度为 h 时最速下降的一步是 Δθ = −(gᵀu/h) u。ℓ2 的 u 是 g/‖g‖₂、对偶范数是 ‖g‖₂；ℓ∞ 的 u 是 sign(g)、对偶范数是 ‖g‖₁（命题 2）。
 */
export const ST_ANGLES: readonly number[] = [0, 15, 30, 45, 60, 75, 90];
export const ST_NORMS: readonly string[] = ['ℓ2', 'ℓ∞'];
export const ST_INIT = { angle: 2, norm: 0 } as const;
/** 图里的锐度：h = 1 */
export const ST_H = 1;

function checkAngle(deg: number) {
  if (!(deg >= 0 && deg <= 90)) throw new Error(`the angle must be in [0, 90] degrees, got ${deg}`);
}
function checkNorm(norm: number) {
  if (!(norm === 0 || norm === 1)) throw new Error(`the norm switch is 0 or 1, got ${norm}`);
}
function checkVec(g: readonly number[]) {
  if (!(g.length === 2 && g.every((x) => Number.isFinite(x)))) throw new Error(`a gradient of two finite numbers, got ${g.length === 2 ? g.join(', ') : g.length + ' numbers'}`);
}

/** φ 度的梯度 (cos φ, sin φ)；cos 90° 在浮点里是 6 × 10⁻¹⁷，不归零的话 sign 会把它当成正数，所以小于 10⁻¹² 的坐标写成 0 */
export function stGrad(deg: number): [number, number] {
  checkAngle(deg);
  const r = (deg * Math.PI) / 180;
  const snap = (x: number) => (Math.abs(x) < 1e-12 ? 0 : x);
  return [snap(Math.cos(r)), snap(Math.sin(r))];
}

/** 单位球上和 g 内积最大的方向：ℓ2 是 g/‖g‖₂，ℓ∞ 是 sign(g)（某个坐标是 0 时 sign 取 0，是一整条边里的中点） */
export function stArgmax(g: readonly number[], norm: number): [number, number] {
  checkVec(g);
  checkNorm(norm);
  if (norm === 0) {
    const n = Math.hypot(g[0], g[1]);
    return n > 0 ? [g[0] / n, g[1] / n] : [0, 0];
  }
  return [Math.sign(g[0]) + 0, Math.sign(g[1]) + 0];
}

/** 对偶范数：gᵀu，u 是上面的方向 */
export function stDual(g: readonly number[], norm: number): number {
  const u = stArgmax(g, norm);
  return g[0] * u[0] + g[1] * u[1];
}

/** 锐度为 h 时最速下降的一步：−(gᵀu/h) u */
export function stStep(g: readonly number[], norm: number, h: number): [number, number] {
  if (!(h > 0 && Number.isFinite(h))) throw new Error(`the sharpness must be a positive finite number, got ${h}`);
  const u = stArgmax(g, norm);
  const s = stDual(g, norm) / h;
  return [-s * u[0] + 0, -s * u[1] + 0];
}

/** u 和 g 的夹角（度）：cos 截到 [−1, 1] 里，ℓ2 时 gᵀu/(‖g‖‖u‖) 在浮点里会比 1 大一点（15° 时是 1 + 4 × 10⁻¹⁶，不截的话 acos 给 NaN） */
export function stAngle(g: readonly number[], norm: number): number {
  const u = stArgmax(g, norm);
  const c = (g[0] * u[0] + g[1] * u[1]) / (Math.hypot(g[0], g[1]) * Math.hypot(u[0], u[1]));
  return (Math.acos(Math.min(1, Math.max(-1, c))) * 180) / Math.PI;
}

const f2 = (x: number) => (x + 0).toFixed(2);

/** SteepestExplorer 的读数：方向 u、‖u‖₂、u 和 g 的夹角、对偶范数 gᵀu、h = 1 时一步的 ℓ2 长度 */
export function stReadouts(deg: number, norm: number) {
  const g = stGrad(deg);
  const u = stArgmax(g, norm);
  const step = stStep(g, norm, ST_H);
  return {
    norm: ST_NORMS[norm],
    u: `(${f2(u[0])}, ${f2(u[1])})`,
    ulen: f2(Math.hypot(u[0], u[1])),
    angle: `${stAngle(g, norm).toFixed(0)}°`,
    dual: f2(stDual(g, norm)),
    step: f2(Math.hypot(step[0], step[1])),
  };
}

/** 图的几何：左边是以原点为中心的两个单位球（半径 R），右边是 φ（0° 到 90°）对对偶范数（0.9 到 1.5） */
export const STX = {
  W: 400,
  H: 192,
  CX: 96,
  CY: 86,
  R: 40,
  BOX: 64,
  RX: 230,
  PW: 150,
  PY: 22,
  PH: 128,
  YMIN: 0.9,
  YMAX: 1.5,
  TICK_Y: 161,
  LEGEND_Y: 187,
} as const;

/** 左边：平面上的点 (x, y) 换成画板坐标（y 朝上） */
export function stxPt(x: number, y: number): [number, number] {
  if (!(Math.abs(x) * STX.R <= STX.BOX && Math.abs(y) * STX.R <= STX.BOX)) throw new Error(`a point inside the box, got ${x}, ${y}`);
  return [Number((STX.CX + x * STX.R).toFixed(2)), Number((STX.CY - y * STX.R).toFixed(2))];
}
/** 右边：φ 度的横坐标 */
export function stxA(deg: number): number {
  checkAngle(deg);
  return Number((STX.RX + (deg * STX.PW) / 90).toFixed(2));
}
/** 右边：对偶范数 v 的纵坐标 */
export function stxV(v: number): number {
  if (!(v >= STX.YMIN && v <= STX.YMAX)) throw new Error(`a dual norm in [0.9, 1.5], got ${v}`);
  return Number((STX.PY + ((STX.YMAX - v) * STX.PH) / (STX.YMAX - STX.YMIN)).toFixed(2));
}
/** 右边的两条曲线：φ = 0°, 1°, …, 90° 时两种范数的对偶范数 */
export function stCurve(norm: number): number[] {
  return Array.from({ length: 91 }, (_, d) => stDual(stGrad(d), norm));
}
```

图里的数都是精确的闭式：$\ell_2$ 下 $u = g$、对偶范数 1、一步的长度 1；$\ell_\infty$ 下 $u = \operatorname{sign}(g)$、对偶范数 $\cos\varphi + \sin\varphi$、一步的长度 $\sqrt2(\cos\varphi + \sin\varphi)$（0° 和 90° 时 $g$ 有一个坐标是 0，$u$ 只有一个坐标，长度 1）。读数只到两位小数和整数度，最近的中点是 $\ell_\infty$ 在 15° 和 75° 的 $\lVert g\rVert_1 = 1.22474$，离 1.225 差 $2.6\times10^{-4}$，`Math.hypot`、`Math.acos` 末位的差别不会改读数；Task 6 的 Python 孪生按同样的顺序算，读数逐个对上。两处要注意的浮点：$\cos 90°$ 在浮点里是 $6\times10^{-17}$，不归零的话 $\operatorname{sign}$ 给 1、方向成了 (1, 1)；$\ell_2$ 下 15° 时 $g^\top u/(\lVert g\rVert\lVert u\rVert)$ 算出来是 $1 + 4\times10^{-16}$，`Math.acos` 给 `NaN`，所以夹角的 cos 截到 $[-1, 1]$ 里。本页的 $\theta$ 是参数，图里梯度的方向角写 $\varphi$，单位球上的方向写 $u$（2409.20325 写 $t$，本页的 $t$ 是步数），一步写 $\Delta\theta$（那篇写 $\Delta w$），锐度写 $h$（那篇写 $\lambda$，本页的 $\lambda$ 是 weight decay）。

- [ ] **Step 4: 组件**

新建 `src/components/viz/SteepestExplorer.tsx`：

```tsx
import { ST_ANGLES, ST_H, ST_INIT, ST_NORMS, STX, stArgmax, stCurve, stDual, stGrad, stReadouts, stStep, stxA, stxPt, stxV } from '../../lib/steepest';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

const V_TICKS: readonly (readonly [number, string])[] = [
  [1, '1'],
  [1.2, '1.2'],
  [1.4, '1.4'],
];
const A_TICKS = [0, 45, 90];
const X_TICKS: readonly (readonly [number, string])[] = [
  [-1, '−1'],
  [0, '0'],
  [1, '1'],
];
const curvePoints = (v: number[]) => v.map((y, d) => `${stxA(d)},${stxV(y)}`).join(' ');

/**
 * 左边：ℓ2 的单位球（圆）和 ℓ∞ 的单位球（正方形），梯度 g，两种范数下和 g 内积最大的方向 u（当前范数实线、另一个虚线），锐度 h = 1 时的一步 Δθ。
 * 右边：φ 从 0° 到 90° 时两种范数的对偶范数 gᵀu（ℓ2 是 1，ℓ∞ 是 cos φ + sin φ），圆点是当前的 φ。
 * 联动 key：dir（当前范数的 u 和第一行读数 ↔ lion.py 里求 u 的一行）、dual（右边当前范数的曲线和圆点、第二行读数 ↔ 求 gᵀu 的一行）、
 * step（左边的 Δθ 和第三行读数 ↔ steepest_step 的 return）。
 * 图例没有 key：梯度 g 和「另一个范数」不在任何一组里，点亮哪一组都变淡；「当前范数」讲 u 和右边的曲线（dir、dual），「一步 Δθ」讲 step，点亮的组里没有它讲的东西时变淡。
 */
export function SteepestPlot({ ai, norm }: { ai: number; norm: number }) {
  const deg = ST_ANGLES[ai];
  const g = stGrad(deg);
  const u = stArgmax(g, norm);
  const other = stArgmax(g, 1 - norm);
  const step = stStep(g, norm, ST_H);
  const rd = stReadouts(deg, norm);
  const [ox, oy] = stxPt(0, 0);
  const [gx, gy] = stxPt(g[0], g[1]);
  const [ux, uy] = stxPt(u[0], u[1]);
  const [qx, qy] = stxPt(other[0], other[1]);
  const [sx, sy] = stxPt(step[0], step[1]);
  const dx = stxA(deg);
  const dy = stxV(stDual(g, norm));
  const right = STX.RX + STX.PW;
  return (
    <div className="stx" data-angle={deg} data-norm={norm}>
      <Board
        width={STX.W}
        height={STX.H}
        label={`${rd.norm} 范数、梯度方向 φ = ${deg}°：方向 u = ${rd.u}，和 g 的夹角 ${rd.angle}，对偶范数 gᵀu = ${rd.dual}，h = 1 时一步的长度 ${rd.step}`}
      >
        <text className="stx__title" x={STX.CX - STX.BOX} y={STX.PY - 6}>
          单位球（半径 1）
        </text>
        <text className="stx__title" x={STX.RX} y={STX.PY - 6}>
          对偶范数 gᵀu
        </text>
        <rect className="stx__frame" x={STX.CX - STX.BOX} y={STX.CY - STX.BOX} width={2 * STX.BOX} height={2 * STX.BOX} />
        <line className="stx__axis" x1={STX.CX - STX.BOX} y1={oy} x2={STX.CX + STX.BOX} y2={oy} />
        <line className="stx__axis" x1={ox} y1={STX.CY - STX.BOX} x2={ox} y2={STX.CY + STX.BOX} />
        <circle className={`stx__ball${norm === 0 ? ' stx__ball--on' : ''}`} cx={ox} cy={oy} r={STX.R} />
        <rect className={`stx__ball${norm === 1 ? ' stx__ball--on' : ''}`} x={ox - STX.R} y={oy - STX.R} width={2 * STX.R} height={2 * STX.R} />
        {X_TICKS.map(([x, s]) => (
          <text key={s} className="stx__tick" x={stxPt(x, 0)[0]} y={STX.TICK_Y} textAnchor="middle">
            {s}
          </text>
        ))}
        <line className="stx__u stx__u--other" x1={ox} y1={oy} x2={qx} y2={qy} />
        <line className="stx__g" x1={ox} y1={oy} x2={gx} y2={gy} />
        <circle className="stx__gtip" cx={gx} cy={gy} r={2} />
        <g className="stx__dir" data-hl="dir">
          <line className="stx__hitline" x1={ox} y1={oy} x2={ux} y2={uy} />
          <line className="stx__u" x1={ox} y1={oy} x2={ux} y2={uy} />
          <circle className="stx__utip" cx={ux} cy={uy} r={2.5} />
        </g>
        <g className="stx__step" data-hl="step">
          <line className="stx__hitline" x1={ox} y1={oy} x2={sx} y2={sy} />
          <line className="stx__stepline" x1={ox} y1={oy} x2={sx} y2={sy} />
          <circle className="stx__stepdot" cx={sx} cy={sy} r={3} />
        </g>
        <rect className="stx__frame" x={STX.RX} y={STX.PY} width={STX.PW} height={STX.PH} />
        {V_TICKS.map(([v, s]) => (
          <g key={s}>
            <line className="stx__grid" x1={STX.RX} y1={stxV(v)} x2={right} y2={stxV(v)} />
            <text className="stx__ytick" x={STX.RX - 3} y={stxV(v) + 3} textAnchor="end">
              {s}
            </text>
          </g>
        ))}
        {A_TICKS.map((d) => (
          <text key={d} className="stx__tick" x={stxA(d)} y={STX.TICK_Y} textAnchor="middle">
            {`${d}°`}
          </text>
        ))}
        <text className="stx__tick" x={STX.RX + STX.PW / 2} y={STX.TICK_Y + 11} textAnchor="middle">
          梯度方向 φ
        </text>
        <polyline className="stx__curve stx__curve--other" points={curvePoints(stCurve(1 - norm))} />
        <g className="stx__dual" data-hl="dual">
          <polyline className="stx__hitline" points={curvePoints(stCurve(norm))} />
          <polyline className="stx__curve" points={curvePoints(stCurve(norm))} />
          <circle className="stx__dot" cx={dx} cy={dy} r={3} />
        </g>
        <g className="stx__key">
          <g className="stx__pair stx__pair--g">
            <line className="stx__swatch stx__g" x1={4} y1={STX.LEGEND_Y - 3} x2={16} y2={STX.LEGEND_Y - 3} />
            <text className="stx__name" x={20} y={STX.LEGEND_Y}>
              梯度 g
            </text>
          </g>
          <g className="stx__pair stx__pair--cur">
            <line className="stx__swatch stx__u" x1={66} y1={STX.LEGEND_Y - 3} x2={78} y2={STX.LEGEND_Y - 3} />
            <text className="stx__name" x={82} y={STX.LEGEND_Y}>
              当前范数
            </text>
          </g>
          <g className="stx__pair stx__pair--other">
            <line className="stx__swatch stx__u--other" x1={136} y1={STX.LEGEND_Y - 3} x2={148} y2={STX.LEGEND_Y - 3} />
            <text className="stx__name" x={152} y={STX.LEGEND_Y}>
              另一个范数
            </text>
          </g>
          <g className="stx__pair stx__pair--step">
            <circle className="stx__swatch stx__stepdot" cx={218} cy={STX.LEGEND_Y - 3} r={3} />
            <text className="stx__name" x={224} y={STX.LEGEND_Y}>
              一步 Δθ（h = 1）
            </text>
          </g>
        </g>
      </Board>
      <div className="stx__read">
        <p className="stx__row-read" data-hl="dir">
          {'方向 u = '}
          <b data-v="u">{rd.u}</b>
          {'，‖u‖₂ = '}
          <b data-v="ulen">{rd.ulen}</b>
          {'，和 g 的夹角 '}
          <b data-v="angle">{rd.angle}</b>
        </p>
        <p className="stx__row-read" data-hl="dual">
          {`对偶范数 gᵀu = ${norm === 0 ? '‖g‖₂' : '‖g‖₁'} = `}
          <b data-v="dual">{rd.dual}</b>
        </p>
        <p className="stx__row-read" data-hl="step">
          {'h = 1 时一步 Δθ = −(gᵀu/h) u，长度 ‖Δθ‖₂ = '}
          <b data-v="step">{rd.step}</b>
        </p>
      </div>
    </div>
  );
}

/** 两个滑块：梯度的方向 φ、范数；导出给单元测试核对 */
export const ST_PARAMS = [
  { key: 'a', label: '梯度方向 φ', min: 0, max: ST_ANGLES.length - 1, initial: ST_INIT.angle, format: (v: number) => `${ST_ANGLES[v]}°` },
  { key: 'n', label: '范数', min: 0, max: 1, initial: ST_INIT.norm, format: (v: number) => ST_NORMS[v] },
];

export default function SteepestExplorer() {
  return (
    <Explorable label="最速下降：拖动梯度的方向、切换 ℓ2 和 ℓ∞ 范数，看单位球上的方向、对偶范数和一步的长度" params={ST_PARAMS}>
      {({ a, n }) => (
        <>
          <SteepestPlot ai={a} norm={n} />
          <p className="stx__note">
            {`示意：二维的梯度 g = (cos φ, sin φ)，ℓ2 长度是 1。照 2409.20325 的命题 1，在单位球上找和 g 内积最大的方向 u（左边，ℓ2 的单位球是圆，ℓ∞ 的是正方形），gᵀu 就是 g 的对偶范数（右边，ℓ2 的是 ‖g‖₂ = 1，ℓ∞ 的是 ‖g‖₁ = cos φ + sin φ），锐度为 h 时最速下降的一步是 Δθ = −(gᵀu/h) u，图里 h = ${ST_H}。ℓ∞ 的 u 是 sign(g)（命题 2）；φ = 0° 或 90° 时 g 有一个坐标是 0，和 g 内积最大的方向是正方形的一整条边，sign 取 0，落在这条边的中点。图里的数都由这个设定精确算出。`}
          </p>
        </>
      )}
    </Explorable>
  );
}
```

方向 $u$、一步和右边的曲线都细，各垫一条 12px 的透明粗线接指针；看得见的线、圆点、单位球、刻度和图例自己不接指针。图例没有 key，四对：「梯度 g」和「另一个范数」不在任何一组里，点亮哪一组都变淡；「当前范数」讲左边的 $u$ 和右边的曲线（`dir`、`dual`），「一步 Δθ」讲 `step`，点亮的组里没有它讲的东西时变淡（CSS 用 `html[data-hl-active]:not(:has(…))`，和 Task 3 一样按对分开写；Task 6 的 E2E 逐对查 `opacity`）。$\ell_2$ 下 $u$ 和 $g$ 重合，黑色的 $g$ 被蓝色的 $u$ 盖住，只剩末端的小圆点；切到 $\ell_\infty$ 才看得出两者分开。$\ell_\infty$ 在 45° 时一步是 $(-1.41, -1.41)$，在单位正方形外面、在左边面板的框里（框的半宽是 64，单位球的半径是 40，$1.41 \times 40 = 56.6$）。图例的基线在 $y = 187$，比横轴名字「梯度方向 φ」的基线低 15（和 Task 3 一样的间距）。

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/steepest.test.tsx`
Expected：`Tests  16 passed (16)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- SteepestExplorer（lion-sign-descent 的 Explorable；数据和几何在 src/lib/steepest.ts） ---------- */
/* 方向 u、一步 Δθ 和右边的曲线都细：各垫一条透明的粗线接指针，看得见的线、圆点、单位球和刻度自己不接 */
/* 图例没有 key：梯度 g 和「另一个范数」不在任何一组里，点亮哪一组都变淡；「当前范数」讲 u 和右边的曲线，「一步 Δθ」讲一步，点亮的组里没有它讲的东西时变淡 */
.viz-svg .stx__name, .viz-svg .stx__title { font-family: var(--font-sans); font-size: 10px; fill: var(--text); }
.viz-svg .stx__ytick, .viz-svg .stx__tick { font-size: 9px; fill: var(--text-2); }
.viz-svg .stx__name, .viz-svg .stx__title, .viz-svg .stx__ytick, .viz-svg .stx__tick { pointer-events: none; }
.stx__frame { fill: none; stroke: var(--border); stroke-width: 1; }
.stx__grid, .stx__axis { stroke: var(--border); stroke-width: 1; }
.stx__ball { fill: none; stroke: var(--viz-muted); stroke-width: 1; }
.stx__ball--on { stroke: var(--text); stroke-width: 1.5; }
.stx__g { stroke: var(--text); stroke-width: 1.5; }
.stx__gtip { fill: var(--text); }
.stx__u { stroke: var(--accent); stroke-width: 2; }
.stx__u--other { stroke: var(--viz-muted); stroke-width: 1.5; stroke-dasharray: 4 3; }
.stx__utip { fill: var(--accent); }
.stx__stepline { stroke: var(--accent); stroke-width: 1; stroke-dasharray: 2 2; }
.stx__stepdot { fill: var(--accent); stroke: var(--surface); stroke-width: 1; }
.stx__curve { fill: none; stroke: var(--accent); stroke-width: 1.5; }
.stx__curve--other { stroke: var(--viz-muted); stroke-dasharray: 4 3; }
.stx__dot { fill: var(--accent); stroke: var(--surface); stroke-width: 1; }
.viz-svg .stx__frame, .viz-svg .stx__grid, .viz-svg .stx__axis, .viz-svg .stx__ball, .viz-svg .stx__g, .viz-svg .stx__gtip, .viz-svg .stx__u, .viz-svg .stx__utip, .viz-svg .stx__stepline, .viz-svg .stx__stepdot, .viz-svg .stx__curve, .viz-svg .stx__dot, .viz-svg .stx__swatch { pointer-events: none; }
.viz-svg .stx__hitline, .viz-svg [data-hl-on] .stx__hitline { fill: none; stroke: transparent; stroke-width: 12px; pointer-events: stroke; }
.viz-svg [data-hl-on] .stx__u, .viz-svg [data-hl-on] .stx__curve, .viz-svg [data-hl-on] .stx__stepline { stroke: var(--link-hl); stroke-width: 2.5px; }
.viz-svg [data-hl-on] .stx__utip, .viz-svg [data-hl-on] .stx__dot, .viz-svg [data-hl-on] .stx__stepdot { fill: var(--link-hl); stroke: var(--text); stroke-width: 1px; }
.stx__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.stx__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.stx__read b { color: var(--accent); white-space: nowrap; }
.stx__row-read[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
html[data-hl-active] .viz-svg .stx__pair--g, html[data-hl-active] .viz-svg .stx__pair--other { opacity: 0.25; }
html[data-hl-active]:not(:has(.stx__dir[data-hl-on], .stx__dual[data-hl-on])) .viz-svg .stx__pair--cur { opacity: 0.25; }
html[data-hl-active]:not(:has(.stx__step[data-hl-on])) .viz-svg .stx__pair--step { opacity: 0.25; }
.stx__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/steepest.test.tsx`，看到失败后恢复（先 `cp <文件> .superpowers/sdd/14a-logs/bak/<文件名>.bak`，看完 `cp` 回来，再 `cmp` 确认一样）。第 1 到 55 条改 `src/lib/steepest.ts`，第 56 到 98 条改 `src/components/viz/SteepestExplorer.tsx`：

`src/lib/steepest.ts`：

1. `  return [Math.sign(g[0]) + 0, Math.sign(g[1]) + 0];` 改成 `  const n = Math.hypot(Math.sign(g[0]), Math.sign(g[1])) || 1;\n  return [Math.sign(g[0]) / n + 0, Math.sign(g[1]) / n + 0];`（ℓ∞ 的方向又除以 ℓ2 范数）：`11 failed`
2. `  const s = stDual(g, norm) / h;` 改成 `  const s = 1 / h;`（步长丢掉对偶范数）：`4 failed`
3. `  const s = stDual(g, norm) / h;` 改成 `  const s = stDual(g, norm);`（步长不除以锐度）：`1 failed`
4. `  const s = stDual(g, norm) / h;` 改成 `  const s = stDual(g, 0) / h;`（步长总用 ℓ2 的对偶范数）：`4 failed`
5. `  return [Math.sign(g[0]) + 0, Math.sign(g[1]) + 0];` 改成 `  return [g[0] >= 0 ? 1 : -1, g[1] >= 0 ? 1 : -1];`（sign(0) 当成 +1）：`4 failed`
6. `  return [Math.sign(g[0]) + 0, Math.sign(g[1]) + 0];` 改成 `  return [Math.sign(g[0]), Math.sign(g[1])];`（−0 不写成 0）：`1 failed`
7. `(Math.abs(x) < 1e-12 ? 0 : x)` 改成 `x`（cos 90° 不归零）：`4 failed`
8. `    return n > 0 ? [g[0] / n, g[1] / n] : [0, 0];` 改成 `    return [g[0], g[1]];`（ℓ2 的方向不归一化）：`3 failed`
9. `    return n > 0 ? [g[0] / n, g[1] / n] : [0, 0];` 改成 `    return [g[0] / n, g[1] / n];`（g = 0 时除以 0）：`1 failed`
10. `  if (norm === 0) {\n    const n` 改成 `  if (norm === 1) {\n    const n`（两种范数对调）：`9 failed`
11. `  return g[0] * u[0] + g[1] * u[1];\n}` 改成 `  return Math.hypot(g[0], g[1]);\n}`（对偶范数总是 ℓ2）：`7 failed`
12. `  return [-s * u[0] + 0, -s * u[1] + 0];` 改成 `  return [s * u[0] + 0, s * u[1] + 0];`（一步沿着 g 走）：`2 failed`
13. `Math.acos(Math.min(1, Math.max(-1, c)))` 改成 `Math.acos(c)`（cos 不截）：`2 failed`
14. `  return (Math.acos(Math.min(1, Math.max(-1, c))) * 180) / Math.PI;` 改成 `  return Math.acos(Math.min(1, Math.max(-1, c)));`（夹角用弧度）：`3 failed`
15. `    u: `(${f2(u[0])}, ${f2(u[1])})`,` 改成 `    u: `(${f2(u[1])}, ${f2(u[0])})`,`（u 的两个坐标对调）：`2 failed`
16. `    ulen: f2(Math.hypot(u[0], u[1])),` 改成 `    ulen: f2(Math.hypot(step[0], step[1])),`：`2 failed`
17. `    step: f2(Math.hypot(step[0], step[1])),` 改成 `    step: f2(Math.abs(step[0]) + Math.abs(step[1])),`（一步的长度用 ℓ1）：`2 failed`
18. `    dual: f2(stDual(g, norm)),` 改成 `    dual: f2(stDual(g, 1 - norm)),`：`2 failed`
19. `const f2 = (x: number) => (x + 0).toFixed(2);` 改成 `const f2 = (x: number) => (x + 0).toFixed(1);`：`2 failed`
20. `    angle: `${stAngle(g, norm).toFixed(0)}°`,` 改成 `    angle: `${stAngle(g, norm).toFixed(1)}°`,`：`2 failed`
21. `export const ST_ANGLES: readonly number[] = [0, 15, 30, 45, 60, 75, 90];` 改成 `export const ST_ANGLES: readonly number[] = [0, 15, 30, 45, 60, 80, 90];`：`3 failed`
22. `export const ST_NORMS: readonly string[] = ['ℓ2', 'ℓ∞'];` 改成 `export const ST_NORMS: readonly string[] = ['ℓ∞', 'ℓ2'];`（两档的名字对调）：`5 failed`
23. `export const ST_INIT = { angle: 2, norm: 0 } as const;` 改成 `export const ST_INIT = { angle: 3, norm: 0 } as const;`：`3 failed`
24. `export const ST_INIT = { angle: 2, norm: 0 } as const;` 改成 `export const ST_INIT = { angle: 2, norm: 1 } as const;`：`3 failed`
25. `export const ST_H = 1;` 改成 `export const ST_H = 2;`：`5 failed`
26. `  if (!(deg >= 0 && deg <= 90))` 改成 `  if (!(deg > 0 && deg <= 90))`：`11 failed`
27. `  if (!(deg >= 0 && deg <= 90))` 改成 `  if (!(deg >= 0 && deg < 90))`：`11 failed`
28. `  if (!(deg >= 0 && deg <= 90))` 改成 `  if (!(deg >= 0 && deg <= 91))`：`2 failed`
29. `  if (!(norm === 0 || norm === 1))` 改成 `  if (!(norm >= 0 && norm <= 1))`（开关可以是 0.5）：`1 failed`
30. `  if (!(g.length === 2 && g.every((x) => Number.isFinite(x))))` 改成 `  if (!(g.length >= 2 && g.every((x) => Number.isFinite(x))))`：`1 failed`
31. `  if (!(g.length === 2 && g.every((x) => Number.isFinite(x))))` 改成 `  if (!(g.length === 2 && g.every((x) => !Number.isNaN(x))))`（不查无穷大）：`1 failed`
32. `got ${g.length === 2 ? g.join(', ') : g.length + ' numbers'}` 改成 `got ${g.join(', ')}`（报错不写个数）：`1 failed`
33. `  if (!(h > 0 && Number.isFinite(h)))` 改成 `  if (!(h >= 0 && Number.isFinite(h)))`：`1 failed`
34. `  if (!(h > 0 && Number.isFinite(h)))` 改成 `  if (!(h > 0))`（锐度不查有限）：`1 failed`
35. `  checkVec(g);\n  checkNorm(norm);\n  if` 改成 `  checkNorm(norm);\n  if`（不查梯度）：`1 failed`
36. `  checkVec(g);\n  checkNorm(norm);\n  if` 改成 `  checkVec(g);\n  if`（不查开关）：`2 failed`
37. `  checkAngle(deg);\n  const r` 改成 `  const r`（stGrad 不查角度）：`1 failed`
38. `  return Array.from({ length: 91 },` 改成 `  return Array.from({ length: 90 },`：`1 failed`
39. `  CX: 96,` 改成 `  CX: 100,`：`3 failed`
40. `  CY: 86,` 改成 `  CY: 90,`（左边的框和右边的面板不一样高）：`3 failed`
41. `  R: 40,` 改成 `  R: 44,`：`3 failed`
42. `  BOX: 64,` 改成 `  BOX: 54,`（√2 × (1, 1) 出了框）：`4 failed`
43. `  RX: 230,` 改成 `  RX: 200,`（右边的纵轴刻度压住左边的框）：`4 failed`
44. `  PH: 128,` 改成 `  PH: 120,`：`4 failed`
45. `  YMIN: 0.9,` 改成 `  YMIN: 0.8,`：`4 failed`
46. `  YMAX: 1.5,` 改成 `  YMAX: 1.6,`：`4 failed`
47. `  TICK_Y: 161,` 改成 `  TICK_Y: 158,`：`2 failed`
48. `  LEGEND_Y: 187,` 改成 `  LEGEND_Y: 184,`（图例压住横轴的名字）：`2 failed`
49. `  H: 192,` 改成 `  H: 189,`（图例出了画板的下边）：`1 failed`
50. `  W: 400,` 改成 `  W: 386,`（最右的「90°」出了画板）：`1 failed`
51. `  return [Number((STX.CX + x * STX.R).toFixed(2)), Number((STX.CY - y * STX.R).toFixed(2))];` 改成 `  return [Number((STX.CX + x * STX.R).toFixed(2)), Number((STX.CY + y * STX.R).toFixed(2))];`（左边的 y 轴朝下）：`2 failed`
52. `  if (!(Math.abs(x) * STX.R <= STX.BOX && Math.abs(y) * STX.R <= STX.BOX))` 改成 `  if (!(Math.abs(x) * STX.R <= STX.BOX))`（只查 x）：`1 failed`
53. `  return Number((STX.RX + (deg * STX.PW) / 90).toFixed(2));` 改成 `  return Number((STX.RX + STX.PW - (deg * STX.PW) / 90).toFixed(2));`（右边的横轴左右颠倒）：`4 failed`
54. `  return Number((STX.PY + ((STX.YMAX - v) * STX.PH) / (STX.YMAX - STX.YMIN)).toFixed(2));` 改成 `  return Number((STX.PY + ((v - STX.YMIN) * STX.PH) / (STX.YMAX - STX.YMIN)).toFixed(2));`（右边的纵轴上下颠倒）：`4 failed`
55. `  if (!(v >= STX.YMIN && v <= STX.YMAX))` 改成 `  if (!(v > STX.YMIN && v <= STX.YMAX))`：`1 failed`
`src/components/viz/SteepestExplorer.tsx`：

56. `className={`stx__ball${norm === 0 ? ' stx__ball--on' : ''}`}` 改成 `className={`stx__ball${norm === 1 ? ' stx__ball--on' : ''}`}`（圆标成当前的单位球的条件反了）：`1 failed`
57. `className={`stx__ball${norm === 1 ? ' stx__ball--on' : ''}`} x=` 改成 `className={`stx__ball${norm === 0 ? ' stx__ball--on' : ''}`} x=`（正方形标成当前的条件反了）：`1 failed`
58. `  const other = stArgmax(g, 1 - norm);` 改成 `  const other = stArgmax(g, norm);`（另一个范数的 u 画成当前的）：`1 failed`
59. `  [-1, '−1'],` 改成 `  [-1, '-1'],`（左边的刻度用连字符）：`1 failed`
60. `  [1.2, '1.2'],` 改成 `  [1.2, '1.25'],`：`1 failed`
61. `const A_TICKS = [0, 45, 90];` 改成 `const A_TICKS = [0, 30, 90];`：`1 failed`
62. `          梯度方向 φ\n        </text>` 改成 `          φ\n        </text>`：`1 failed`
63. `          单位球（半径 1）\n` 改成 `          单位球\n`：`1 failed`
64. `          对偶范数 gᵀu\n` 改成 `          gᵀu\n`：`1 failed`
65. `          <line className="stx__hitline" x1={ox} y1={oy} x2={ux} y2={uy} />\n` 改成 ``（u 没有粗线）：`1 failed`
66. `          <line className="stx__hitline" x1={ox} y1={oy} x2={sx} y2={sy} />\n` 改成 ``（一步没有粗线）：`1 failed`
67. `          <polyline className="stx__hitline" points={curvePoints(stCurve(norm))} />\n` 改成 ``（曲线没有粗线）：`1 failed`
68. `<g className="stx__dir" data-hl="dir">` 改成 `<g className="stx__dir" data-hl="step">`（u 挂成 step）：`2 failed`
69. `<g className="stx__step" data-hl="step">` 改成 `<g className="stx__step" data-hl="dir">`（一步挂成 dir）：`2 failed`
70. `<g className="stx__dual" data-hl="dual">` 改成 `<g className="stx__dual">`（曲线没有 key）：`2 failed`
71. `<p className="stx__row-read" data-hl="dir">` 改成 `<p className="stx__row-read" data-hl="dual">`（第一行读数挂成 dual）：`2 failed`
72. `<p className="stx__row-read" data-hl="step">` 改成 `<p className="stx__row-read">`（第三行读数没有 key）：`2 failed`
73. `<polyline className="stx__curve stx__curve--other" points={curvePoints(stCurve(1 - norm))} />` 改成 `<polyline className="stx__curve stx__curve--other" points={curvePoints(stCurve(norm))} />`（另一条曲线画成当前的）：`1 failed`
74. `  const dy = stxV(stDual(g, norm));` 改成 `  const dy = stxV(stDual(g, 1 - norm));`（圆点在另一条曲线上）：`1 failed`
75. `  const [sx, sy] = stxPt(step[0], step[1]);` 改成 `  const [sx, sy] = stxPt(-step[0], -step[1]);`（一步画在 g 那一边）：`1 failed`
76. `<circle className="stx__gtip" cx={gx} cy={gy} r={2} />` 改成 `<circle className="stx__gtip" cx={ux} cy={uy} r={2} />`：`1 failed`
77. `<circle className="stx__stepdot" cx={sx} cy={sy} r={3} />` 改成 `<circle className="stx__stepdot" cx={sx} cy={sy} r={2} />`：`1 failed`
78. `<g className="stx__pair stx__pair--g">` 改成 `<g className="stx__pair stx__pair--other">`（g 一对挂成另一个范数的类）：`1 failed`
79. `<g className="stx__pair stx__pair--cur">` 改成 `<g className="stx__pair stx__pair--step">`（当前范数一对挂成一步的类）：`1 failed`
80. `<g className="stx__pair stx__pair--step">` 改成 `<g className="stx__pair stx__pair--cur">`（一步一对挂成当前范数的类）：`1 failed`
81. `<line className="stx__swatch stx__u--other" x1={136}` 改成 `<line className="stx__swatch stx__u" x1={136}`（另一个范数的图例画成实线）：`1 failed`
82. `<line className="stx__swatch stx__g" x1={4}` 改成 `<line className="stx__swatch stx__u" x1={4}`（g 的图例画成 accent）：`1 failed`
83. `              当前范数\n` 改成 `              当前\n`：`1 failed`
84. `              另一个范数\n` 改成 `              另一个\n`：`1 failed`
85. `              一步 Δθ（h = 1）\n` 改成 `              一步 Δθ\n`：`1 failed`
86. `              梯度 g\n` 改成 `              g\n`：`1 failed`
87. `x={224} y={STX.LEGEND_Y}>` 改成 `x={228} y={STX.LEGEND_Y}>`：`1 failed`
88. `{`对偶范数 gᵀu = ${norm === 0 ? '‖g‖₂' : '‖g‖₁'} = `}` 改成 `{`对偶范数 gᵀu = ${norm === 1 ? '‖g‖₂' : '‖g‖₁'} = `}`（读数里的 ‖g‖₂、‖g‖₁ 对调）：`1 failed`
89. `{'，‖u‖₂ = '}` 改成 `{'，‖u‖ = '}`：`1 failed`
90. `{'h = 1 时一步 Δθ = −(gᵀu/h) u，长度 ‖Δθ‖₂ = '}` 改成 `{'一步的长度 ‖Δθ‖₂ = '}`：`1 failed`
91. `<div className="stx" data-angle={deg} data-norm={norm}>` 改成 `<div className="stx" data-angle={ai} data-norm={norm}>`（data-angle 写成档的下标）：`2 failed`
92. `label={`${rd.norm} 范数、梯度方向 φ = ${deg}°` 改成 `label={`${rd.norm} 范数、梯度方向 φ = ${ai}°`：`1 failed`
93. `，h = 1 时一步的长度 ${rd.step}`}` 改成 ``}`（aria-label 不说一步的长度）：`1 failed`
94. `label: '梯度方向 φ', min: 0, max: ST_ANGLES.length - 1,` 改成 `label: '方向 φ', min: 0, max: ST_ANGLES.length - 1,`：`2 failed`
95. `max: ST_ANGLES.length - 1, initial: ST_INIT.angle,` 改成 `max: ST_ANGLES.length, initial: ST_INIT.angle,`：`1 failed`
96. `format: (v: number) => `${ST_ANGLES[v]}°` },` 改成 `format: (v: number) => `${ST_ANGLES[v]}` },`：`2 failed`
97. `{ key: 'n', label: '范数',` 改成 `{ key: 'n', label: '范数 ‖·‖',`：`2 failed`
98. `{`示意：二维的梯度` 改成 `{`设定：二维的梯度`（图注不写「示意」）：`1 failed`

lib 的前几条是 brief 点名的两种错（$\ell_\infty$ 的方向又除以 $\ell_2$ 范数、步长丢掉对偶范数），然后是 $\operatorname{sign}(0)$ 当成 $+1$、$\cos 90°$ 不归零、$\ell_2$ 的方向不归一化、步长不除以锐度、夹角的 cos 不截、读数的写法和键、几何（两个面板的位置、纵轴和横轴的方向）和守卫（每个守卫的两侧都放宽或收紧一格，测试在两侧各钉了一个值）；组件的几条是哪个单位球标成当前的、另一个范数的方向画成当前的、$g$ 和它的小圆点、三个 key 在图和读数上的位置、四条粗线、刻度、标题、图例的色块和名字、读数的写法、aria-label、`data-angle`、`ST_PARAMS` 的名字、写法、范围、初值和图注的「示意」。规划时有两条等价的改动没有列：`stCurve` 里再查一次开关（`stArgmax` 已经查了），图注里的 `${ST_H}` 写成 1（`ST_H` 就是 1）。

- [ ] **Step 8: README**

`README.md`，图组件清单里 `AbsPosExplorer` 那一条的开头（13b 写的），前面插一条 `SteepestExplorer`（Task 3 的 `WeightDecayExplorer` 那一条在它前面）：

原文：

```yaml
  - `AbsPosExplorer`（absolute-position 的 Explorable，
```

改成：

```yaml
  - `SteepestExplorer`（lion-sign-descent 的 Explorable，`client:visible`）：二维的梯度 g = (cos φ, sin φ)。左边是 ℓ2 的单位球（圆）和 ℓ∞ 的单位球（正方形），画着 g、两种范数下单位球上和 g 内积最大的方向 u（当前范数实线、另一个虚线）和锐度 h = 1 时最速下降的一步 Δθ = −(gᵀu/h) u（2409.20325 v2 的命题 1、2）；右边是 φ 从 0° 到 90° 时两种范数的对偶范数 gᵀu（ℓ2 是 1，ℓ∞ 是 cos φ + sin φ），圆点是当前的 φ。两个滑块是「梯度方向 φ」（0°、15°、30°、45°、60°、75°、90°，初值 30°）和「范数」（ℓ2、ℓ∞，初值 ℓ2）；ℓ∞ 的 u 是 sign(g)，φ = 0° 或 90° 时有一个坐标是 0，sign 取 0。三行读数：u、‖u‖₂ 和 u 与 g 的夹角，对偶范数，h = 1 时一步的 ℓ2 长度（都是两位小数，角度取整）。数据和几何在 `src/lib/steepest.ts`（`stGrad`、`stArgmax`、`stDual`、`stStep`、`stAngle`、`stCurve`、`stReadouts`）。滑块的参数导出成 `ST_PARAMS` 给单元测试核对。联动 key：`dir`（当前范数的 u 和第一行读数）、`dual`（右边当前范数的曲线和圆点、第二行读数）、`step`（左边的一步 Δθ 和第三行读数）。
  - `AbsPosExplorer`（absolute-position 的 Explorable，
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  145 passed (145)`、`Tests  1427 passed (1427)`（多了 `steepest.test.tsx` 的 16 个）；pytest `1218 passed`（和 Task 4 之后一样）；`130 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（没有这个 venv 就跳过）
Expected：`1218 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1770 passed`、`12 skipped`（和 Task 4 之后一样，本任务没有页面）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -c "stx__" src/styles/viz.css`
Expected：`29`（新加的一节里写了 `stx__` 的行；开始前是 0）。

- [ ] **Step 10: 图的源文件里的措辞和缩写**

Run: `command grep -n "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少\|乘以\|单作者\|省.*倍\|慢.*倍" src/lib/steepest.ts src/components/viz/SteepestExplorer.tsx tests/unit/steepest.test.tsx`
Expected：没有输出。

Run: `python3 -I .superpowers/sdd/14a-logs/scripts/figabbr.py src/components/viz/SteepestExplorer.tsx src/lib/steepest.ts`
Expected：`SteepestExplorer.tsx []` 和 `steepest.ts []`。

- [ ] **Step 11: 提交**

```bash
git add src/lib/steepest.ts src/components/viz/SteepestExplorer.tsx tests/unit/steepest.test.tsx src/styles/viz.css README.md
git commit -m "feat: SteepestExplorer, lion-sign-descent's Explorable: a two-dimensional gradient g = (cos phi, sin phi) of l2 length 1 with phi from 0 to 90 degrees in steps of 15 (starting at 30); on the left the l2 unit ball (a circle) and the l-infinity unit ball (a square), g, the direction u on the current ball with the largest inner product with g (solid) and the other ball's (dashed), and the steepest-descent step -(g^T u/h) u at sharpness h = 1 (2409.20325 v2's propositions 1 and 2, sign(0) taken as 0 so that the l-infinity direction at 0 and 90 degrees is the midpoint of an edge); on the right the dual norm g^T u over phi for both norms (1 for l2, cos phi + sin phi for l-infinity) with a dot at the current angle; sliders for the angle and the norm; readouts of u, its l2 length and its angle to g, the dual norm, and the step's l2 length ((0.87, 0.50), 1.00, 0 degrees, 1.00 and 1.00 at the start; (1.00, 1.00), 1.41, 15 degrees, 1.37 and 1.93 under l-infinity; 2.00 at 45 degrees); data and geometry in src/lib/steepest.ts with guards on both sides, ST_PARAMS exported, the keys dir, dual and step, a unit test pinning every setting's readouts (none near a rounding midpoint), the step against a brute-force minimum of the quadratic model with h varied, the dual norm as the largest inner product over each ball, the positions of the lines, dots, ticks and curves, the legend pairs (each dimming when the lit group holds nothing it describes), readout rows and slider labels (98 mutations killed), the stx__ CSS section and README's figure list (Vitest 145 files / 1427 tests, pytest 1218, 130 pages)"
```

---

### Task 6: lion-sign-descent 知识点（Explorable 在 Task 5），优化器模块的第三页；sgd-momentum-adam、adamw-weight-decay 指过来

**推荐模型：** standard（解法、测试、页面、spec 照抄；sgd-momentum-adam 两处、adamw-weight-decay 两处、它们的 spec 各一处、README 两处各按原文替换）

**Files:**
- Create: `solutions/optimization/lion.py`、`solutions/optimization/test_lion.py`、`src/content/topics/optimization/lion-sign-descent.mdx`、`tests/e2e/lion-sign-descent.spec.ts`
- Modify: `src/content/topics/optimization/sgd-momentum-adam.mdx`（「直觉」最后一段的末尾、`related`）、`src/content/topics/optimization/adamw-weight-decay.mdx`（「直觉」第二段的末尾、`related`）、`tests/e2e/sgd-momentum-adam.spec.ts`、`tests/e2e/adamw-weight-decay.spec.ts`（`related` 的断言）、`README.md`（联动 key、解法清单）

**Interfaces:**
- Consumes：Task 5 的 `SteepestExplorer`（默认导出，`client:visible`；滑块名「梯度方向 φ」「范数」；联动 key `dir`、`dual`、`step`；类名和读数的 `b[data-v]` 见 Task 5 的 Produces）和 `src/lib/steepest.ts` 的 `stGrad`、`stArgmax`、`stDual`、`stAngle`、`stCurve`、`stReadouts`（本任务的 `figure_grad`、`figure_argmax`、`figure_dual`、`figure_angle`、`figure_curve`、`figure_readouts` 和它们逐个对上，单元测试里的两张读数表原样抄进 pytest，守卫的话一字不差）；Task 2 的 `adam.py` 的 `_num`、`_js`、`_check_lr`（本任务的文件里各抄一份，不 import）；Task 2、Task 4 的两页的标题、「直觉」的原文和 `related`，它们的 spec 的 `related` 断言。
- Produces：
  - `solutions/optimization/lion.py`（NumPy，必做；`torch` 没有 Lion，测试按论文的式子和性质写）：region 里的 `lion_step(theta, g, m, lr, beta1=0.9, beta2=0.99, weight_decay=0.0)`（返回新的 $\theta$ 和 $m$，不改调用者的数组）、`steepest_step(g, norm, sharpness=1.0)`（`norm` 是 `'l2'` 或 `'linf'`，返回 $-(g^\top u/h)\,u$）；region 外的常数 `ANGLES`、`NORMS`、`H`，守卫 `_check_lr`、`_check_betas`、`_check_wd`、`_check_norm`、`_check_sharpness`、`_check_angle`、`_check_switch`、`_check_vec`，图的孪生 `figure_grad`、`figure_argmax`、`figure_dual`、`figure_angle`、`figure_curve`、`figure_readouts`。
  - 页面 `optimization/lion-sign-descent`：标题「Lion 与符号更新：signSGD、Lion 与最速下降的范数视角」，`order: 3`，5 道题 `lion-what`（概念）、`lion-steepest`（概念）、`lion-calc`（计算）、`lion-compare`（对比）、`lion-code`（手撕）；`related: [sgd-momentum-adam, adamw-weight-decay]`（14b 的 `muon`、`shampoo-soap` 由 14b 加）。
  - sgd-momentum-adam 的 `related` 末尾加本页（共 4 个），adamw-weight-decay 的 `related` 末尾加本页（共 2 个），两页的「直觉」各加一句指向本页；两份 spec 的 `related` 断言跟着改。本页在「直觉」里单向指向 lora（它的 `related` 已有 5 个，前沿文件 D 节说不加；lora 的正文也不改）。README 的联动 key 清单在 absolute-position 的 key 前面多了本页的一段、解法清单在 `position-encoding/absolute_position.py` 前面多了 `optimization/lion.py` 一条（都接在 Task 4 加的 adamw-weight-decay 那一条后面）。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/optimization/test_lion.py`：

```python
import itertools
import math

import numpy as np
import pytest

from lion import (
    ANGLES,
    H,
    NORMS,
    _js,
    figure_angle,
    figure_argmax,
    figure_curve,
    figure_dual,
    figure_grad,
    figure_readouts,
    lion_step,
    steepest_step,
)

# 和 tests/unit/steepest.test.tsx 的表一样：每个角度的方向 u / ‖u‖₂ / u 和 g 的夹角 / 对偶范数 / h = 1 时一步的 ℓ2 长度，按 0°、15°、…、90° 排
L2 = '(1.00, 0.00)/1.00/0°/1.00/1.00 (0.97, 0.26)/1.00/0°/1.00/1.00 (0.87, 0.50)/1.00/0°/1.00/1.00 (0.71, 0.71)/1.00/0°/1.00/1.00 (0.50, 0.87)/1.00/0°/1.00/1.00 (0.26, 0.97)/1.00/0°/1.00/1.00 (0.00, 1.00)/1.00/0°/1.00/1.00'
LINF = '(1.00, 0.00)/1.00/0°/1.00/1.00 (1.00, 1.00)/1.41/30°/1.22/1.73 (1.00, 1.00)/1.41/15°/1.37/1.93 (1.00, 1.00)/1.41/0°/1.41/2.00 (1.00, 1.00)/1.41/15°/1.37/1.93 (1.00, 1.00)/1.41/30°/1.22/1.73 (0.00, 1.00)/1.00/0°/1.00/1.00'


def _algorithm2(theta, grads, lr, b1, b2, wd):
    """2302.06675 v4 附录 A 的算法 2，逐行照抄：c_t = β₁m_{t−1} + (1 − β₁)g_t，θ_t = θ_{t−1} − η(sign(c_t) + λθ_{t−1})，m_t = β₂m_{t−1} + (1 − β₂)g_t"""
    m, out = np.zeros_like(theta), []
    for g in grads:
        c = b1 * m + (1 - b1) * g
        theta = theta - lr * (np.sign(c) + wd * theta)
        m = b2 * m + (1 - b2) * g
        out.append(theta)
    return out


def _program1(theta, grads, lr, b1, b2, wd):
    """同一篇的 Program 1：interp(a, b, β) = (1 − β)a + βb，update = sign(interp(g, m, β₁)) + λw，再乘学习率"""
    interp = lambda a, b, beta: (1 - beta) * a + beta * b  # noqa: E731
    m, out = np.zeros_like(theta), []
    for g in grads:
        update = np.sign(interp(g, m, b1))
        m = interp(g, m, b2)
        update = (update + theta * wd) * lr
        theta = theta - update
        out.append(theta)
    return out


def _grads(n=20, d=6, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.standard_normal(d) for _ in range(n)]


SETS = ((1e-4, 0.9, 0.99, 0.0), (1e-4, 0.9, 0.99, 10.0), (3e-5, 0.95, 0.98, 0.1), (0.01, 0.5, 0.2, 1.0), (0.01, 0.0, 0.0, 0.0))


def _ours(theta, grads, lr, b1, b2, wd):
    m, out = np.zeros_like(theta), []
    for g in grads:
        theta, m = lion_step(theta, g, m, lr, b1, b2, wd)
        out.append(theta)
    return out


def test_lion_matches_algorithm_2_and_program_1_for_20_steps():
    # 固定种子的 20 个梯度；默认的 0.9、0.99，§4.4 语言任务上调过的 0.95、0.98，两个 β 不相等的一组和 β 都是 0 的一组
    theta0 = np.array([0.3, -1.2, 2.0, 0.7, -0.4, 0.05])
    grads = _grads()
    for lr, b1, b2, wd in SETS:
        for got, a, p in zip(_ours(theta0, grads, lr, b1, b2, wd), _algorithm2(theta0, grads, lr, b1, b2, wd), _program1(theta0, grads, lr, b1, b2, wd)):
            # atol 1e-15：Program 1 先乘 λ 再乘学习率，和算法 2 的次序差在末位
            np.testing.assert_allclose(got, a, rtol=0, atol=1e-15)
            np.testing.assert_allclose(got, p, rtol=0, atol=1e-15)
    # 默认的 β₁ = 0.9、β₂ = 0.99（v4 图 1 的说明），weight decay 默认 0
    th, m = lion_step(theta0, grads[0], np.zeros(6), 1e-4)
    np.testing.assert_array_equal(th, _algorithm2(theta0, grads[:1], 1e-4, 0.9, 0.99, 0.0)[0])
    np.testing.assert_array_equal(m, (1 - 0.99) * grads[0])


def test_beta1_interpolates_the_update_and_beta2_updates_the_momentum():
    # 两个 β 对调：第 1 步动量是 0，取的符号一样；之后分开（20 步里最大的差超过 0.015，固定种子）
    theta0 = np.zeros(6)
    grads = _grads(seed=1)
    lion = _ours(theta0, grads, 0.01, 0.9, 0.99, 0.0)
    swapped = _ours(theta0, grads, 0.01, 0.99, 0.9, 0.0)
    np.testing.assert_array_equal(lion[0], swapped[0])
    assert max(np.abs(a - b).max() for a, b in zip(lion, swapped)) > 0.015
    # 动量是 β₂ 的指数移动平均：20 步以后正好是 Σ (1 − β₂) β₂^(20 − s) g_s
    m = np.zeros(6)
    for g in grads:
        _, m = lion_step(np.zeros(6), g, m, 0.01, 0.9, 0.99)
    want = sum((1 - 0.99) * 0.99 ** (20 - s) * g for s, g in enumerate(grads, 1))
    np.testing.assert_allclose(m, want, rtol=0, atol=1e-15)
    # 一步里取 c = β₁m + (1 − β₁)g 的符号。m = 1 和 g = −2 方向相反：β₁ = 0.9 时 c = 0.7，听 m 的，一步走 −1；β₁ = 0.1 时 c = −1.7，听 g 的，一步走 +1
    m0, g0 = np.array([1.0]), np.array([-2.0])
    assert lion_step(np.zeros(1), g0, m0, 1.0, 0.9, 0.99)[0].tolist() == [-1.0]
    assert lion_step(np.zeros(1), g0, m0, 1.0, 0.1, 0.99)[0].tolist() == [1.0]
    # 换成取新动量的符号（Signum 的写法）：β₂ = 0.99 时新的 m 是 0.97，一步走 −1，和 β₁ = 0.1 的 Lion 相反
    assert (-np.sign(0.99 * m0 + (1 - 0.99) * g0)).tolist() == [-1.0]


def test_every_coordinate_moves_by_exactly_the_learning_rate_and_sign_zero_leaves_only_the_decay():
    theta = np.array([0.5, -2.0, 3.0, 0.0])
    m = np.array([0.0, 0.3, -0.1, 0.0])
    g = np.array([0.0, -5.0, 1e-9, 2.0])
    lr, wd = 0.01, 0.5
    new, _ = lion_step(theta, g, m, lr, 0.9, 0.99, wd)
    # c = 0.9m + 0.1g = (0, −0.23, −0.09, 0.2)：第一个坐标 sign(0) = 0，只乘 1 − ηλ；别的都是 ±η 再加衰减
    np.testing.assert_allclose(new, [0.5 * (1 - lr * wd), -2.0 + lr - lr * wd * -2.0, 3.0 + lr - lr * wd * 3.0, -lr], rtol=0, atol=1e-15)
    # 不带衰减时每个坐标正好走 η（c ≠ 0 的坐标），ℓ∞ 长度是 η、ℓ2 长度是 η√(非零的个数)
    # atol 1e-15：步长是两个 3 左右的数相减得来的，3 的末位是 4.4 × 10⁻¹⁶
    step = lion_step(theta, g, m, lr, 0.9, 0.99)[0] - theta
    np.testing.assert_allclose(np.abs(step), [0, lr, lr, lr], rtol=0, atol=1e-15)
    assert math.isclose(float(np.linalg.norm(step)), lr * math.sqrt(3), rel_tol=1e-12)
    # 梯度一直是 0、动量从 0 起：c 一直是 0，权重正好是 (1 − ηλ)ᵗθ₀，和 AdamW 一样；2302.06675 v4 §5 的 ViT 例子 η = 10⁻⁴、λ = 10 和 AdamW 的 10⁻³、1 每步衰减一样
    th, mm = theta.copy(), np.zeros(4)
    for _ in range(100):
        th, mm = lion_step(th, np.zeros(4), mm, 1e-4, weight_decay=10.0)
    np.testing.assert_allclose(th, (1 - 1e-4 * 10.0) ** 100 * theta, rtol=0, atol=1e-14)
    assert math.isclose(1e-4 * 10.0, 1e-3 * 1.0, rel_tol=1e-12)
    # 返回新的状态，不改调用者的数组
    assert theta.tolist() == [0.5, -2.0, 3.0, 0.0] and m.tolist() == [0.0, 0.3, -0.1, 0.0]


def test_special_cases_signsgd_and_signum():
    grads = _grads(seed=2)
    theta0 = np.array([0.3, -1.2, 2.0, 0.7, -0.4, 0.05])
    # β₁ = 0：更新只看当前梯度，就是 1802.04434 的 signSGD（算法 1）：θ ← θ − η sign(g)
    th = theta0.copy()
    for got, g in zip(_ours(theta0, grads, 0.01, 0.0, 0.99, 0.0), grads):
        th = th - 0.01 * np.sign(g)
        np.testing.assert_allclose(got, th, rtol=0, atol=1e-15)
    # β₁ = β₂ = β：c_t 就是新的动量 m_t，Lion 是同一篇的 Signum（算法 2）：m ← βm + (1 − β)g，θ ← θ − η sign(m)
    th, mm = theta0.copy(), np.zeros(6)
    for got, g in zip(_ours(theta0, grads, 0.01, 0.9, 0.9, 0.0), grads):
        mm = 0.9 * mm + 0.1 * g
        th = th - 0.01 * np.sign(mm)
        np.testing.assert_allclose(got, th, rtol=0, atol=1e-15)
    # β₁ ≠ β₂ 时不是 Signum
    assert max(np.abs(a - b).max() for a, b in zip(_ours(theta0, grads, 0.01, 0.9, 0.99, 0.0), _ours(theta0, grads, 0.01, 0.9, 0.9, 0.0))) > 0.015


def test_the_lion_update_is_the_linf_steepest_direction_of_c_with_the_step_fixed_at_the_learning_rate():
    # Lion 的一步是 c 的 ℓ∞ 最速下降方向；步长固定成 η，不是 ‖c‖₁/h：等于锐度 h = ‖c‖₁/η 时的最速下降
    rng = np.random.default_rng(3)
    for _ in range(5):
        theta, g, m = rng.standard_normal(7), rng.standard_normal(7), rng.standard_normal(7)
        c = 0.9 * m + 0.1 * g
        new, _ = lion_step(theta, g, m, 1e-3)
        np.testing.assert_allclose(new - theta, steepest_step(c, 'linf', float(np.abs(c).sum()) / 1e-3), rtol=0, atol=1e-15)


def test_steepest_step_in_closed_form_with_the_sharpness_varied():
    g = np.array([0.6, -0.25, 0.0, 2.0])
    for h in (1.0, 2.0, 0.5):
        # ℓ2：u = g/‖g‖₂、gᵀu = ‖g‖₂，一步是 −g/h
        np.testing.assert_allclose(steepest_step(g, 'l2', h), -g / h, rtol=0, atol=1e-15)
        # ℓ∞（2409.20325 v2 命题 2）：−(‖g‖₁/h) sign(g)，sign(0) = 0
        np.testing.assert_allclose(steepest_step(g, 'linf', h), -(2.85 / h) * np.array([1.0, -1.0, 0.0, 1.0]), rtol=0, atol=1e-15)
    # 丢掉对偶范数的话只剩 −sign(g)/h：差 2.85 倍
    assert steepest_step(g, 'linf', 1.0)[0] == pytest.approx(-2.85, rel=1e-15, abs=0)
    # ℓ∞ 的方向不再除以 ℓ2 范数：每个坐标的长度都是 ‖g‖₁/h
    assert np.abs(steepest_step(g, 'linf')).tolist() == pytest.approx([2.85, 2.85, 0.0, 2.85], rel=1e-15, abs=0)
    # 零梯度时两种都是 0，不是 NaN；空的梯度
    assert steepest_step(np.zeros(3), 'l2').tolist() == [0.0, 0.0, 0.0]
    assert steepest_step(np.zeros(3), 'linf').tolist() == [0.0, 0.0, 0.0]
    assert steepest_step([], 'l2').shape == (0,)
    assert steepest_step([3.0, 4.0], 'l2', 1.0).tolist() == pytest.approx([-3.0, -4.0], rel=1e-15, abs=0)
    # 「推导」一节：k 个坐标不为 0 时，ℓ∞ 那一步的 ℓ2 长度是 ℓ2 那一步的 √k 到 k 倍（不是 1 到 k 倍）
    def ratio(v):
        return float(np.linalg.norm(steepest_step(v, 'linf')) / np.linalg.norm(steepest_step(v, 'l2')))

    rng = np.random.default_rng(3)
    for k in (1, 2, 5):
        for _ in range(200):
            v = np.concatenate([rng.standard_normal(k), np.zeros(2)])
            # 1e-12：两个范数的舍入，k 不超过 5
            assert math.sqrt(k) - 1e-12 <= ratio(v) <= k + 1e-12
        # 各坐标一样大时正好是 k 倍；一个坐标远大于其余时接近 √k（其余 k − 1 个 10⁻⁹ 让它大出约 (k − 1)·10⁻⁹·√k，所以容差 10⁻⁷）
        assert abs(ratio(np.r_[np.full(k, -0.3), 0.0]) - k) <= 1e-12
        assert abs(ratio(np.r_[1.0, np.full(k - 1, 1e-9)]) - math.sqrt(k)) <= 1e-7


def test_steepest_step_minimises_the_quadratic_model_and_the_dual_norm_is_the_largest_inner_product():
    # 2409.20325 v2 命题 1：argmin_Δ gᵀΔ + (h/2)‖Δ‖² = −(‖g‖†/h) argmax_{‖u‖=1} gᵀu；最小值是 −‖g‖†²/(2h)
    rng = np.random.default_rng(5)
    for d in (2, 3, 6):
        g = rng.standard_normal(d)
        for norm, nrm, dual in (('l2', lambda x: np.linalg.norm(x), np.linalg.norm(g)), ('linf', lambda x: np.abs(x).max(), np.abs(g).sum())):
            for h in (1.0, 3.0):
                q = lambda x: float(g @ x) + h / 2 * nrm(x) ** 2  # noqa: E731
                s = steepest_step(g, norm, h)
                assert q(s) == pytest.approx(-dual**2 / (2 * h), rel=1e-12, abs=0)
                # 固定种子的 3000 个随机的 Δ（各种长度），没有一个比它低
                for x in rng.standard_normal((3000, d)) * rng.uniform(0, 3, (3000, 1)):
                    assert q(x) >= q(s) - 1e-12
    # 对偶范数：ℓ∞ 单位球的 2^d 个顶点里 gᵀu 最大的就是 ‖g‖₁（d 从 1 到 8），取到它的顶点就是 sign(g)
    for d in range(1, 9):
        g = rng.standard_normal(d)
        best = max(itertools.product((-1.0, 1.0), repeat=d), key=lambda t: float(g @ np.array(t)))
        assert np.array(best).tolist() == np.sign(g).tolist()
        assert float(g @ np.array(best)) == pytest.approx(float(np.abs(g).sum()), rel=1e-14, abs=0)
        # atol 1e-15：gᵀu 和 np.abs(g).sum() 的加法次序不同，末位可以差一点
        np.testing.assert_allclose(-steepest_step(g, 'linf') / np.abs(g).sum(), np.sign(g), rtol=0, atol=1e-15)


def test_with_weight_decay_lion_ends_inside_the_box_of_2310_05898():
    # 2310.05898：带解耦 weight decay λ 的 Lion 在 ‖θ‖∞ ≤ 1/λ 的约束下最小化 f。f = ½‖θ − a‖²，a 在框外：
    # |θᵢ| > 1/λ 时 sign + λθᵢ 和 θᵢ 同号，这一步把 |θᵢ| 拉小，最后停在 1/λ 附近（差一步 η(1 + λ|θ|) 以内）
    a = np.array([5.0, -4.0, 0.5])
    lr, wd = 0.01, 0.5
    theta, m = np.zeros(3), np.zeros(3)
    for _ in range(3000):
        theta, m = lion_step(theta, theta - a, m, lr, weight_decay=wd)
    assert np.abs(theta[:2]).max() <= 1 / wd + 2 * lr
    assert np.abs(theta[:2]).min() >= 1 / wd - 2 * lr
    # 框里的那个坐标走到 a 附近（在 a 两边来回，每步 η 再加衰减）
    assert abs(theta[2] - a[2]) <= 0.05
    # 不加衰减时直接走到 a
    theta, m = np.zeros(3), np.zeros(3)
    for _ in range(3000):
        theta, m = lion_step(theta, theta - a, m, lr)
    assert np.abs(theta - a).max() <= 0.05


def test_the_numbers_of_the_calc_answer_from_adamw_to_lion():
    # 计算题：AdamW 的 η = 3 × 10⁻⁴、λ = 0.1 换成 Lion 的 η = 10⁻⁴、λ = 0.3 或 η = 3 × 10⁻⁵、λ = 1，每步的衰减 ηλ 都是 3 × 10⁻⁵，时间尺度 33333 步
    for lr, wd in ((3e-4, 0.1), (1e-4, 0.3), (3e-5, 1.0)):
        assert lr * wd == pytest.approx(3e-5, rel=1e-15, abs=0) and int(1 / (lr * wd)) == 33333
    for lr, wd in ((1e-4, 0.3), (3e-5, 1.0)):
        # 梯度和动量都是 0 时 sign 取 0，Lion 的一步只剩衰减，权重乘上 1 − 3 × 10⁻⁵（atol 1e-15：乘法的末位）
        theta, _ = lion_step(np.array([2.0, -0.5]), np.zeros(2), np.zeros(2), lr, weight_decay=wd)
        np.testing.assert_allclose(theta, (1 - 3e-5) * np.array([2.0, -0.5]), rtol=0, atol=1e-15)
    # §5 的三个例子：两边的 ηλ 相等，AdamW（7.5B 是 Adafactor）的学习率都是 Lion 的 10 倍
    for (l1, w1), (l2, w2) in (((1e-4, 10.0), (1e-3, 1.0)), ((3e-5, 0.1), (3e-4, 0.01)), ((1e-4, 0.01), (1e-3, 0.001))):
        assert l1 * w1 == pytest.approx(l2 * w2, rel=1e-15, abs=0) and l2 / l1 == pytest.approx(10.0, rel=1e-15, abs=0)
    # 框：梯度一直是 −1 时权重往外走，停在 1/λ，λ = 0.3 时 3.33，λ = 1 时 1；在 1/λ 上衰减 ηλ·(1/λ) 正好抵掉符号的一步 η
    for wd, box in ((0.3, 3.33), (1.0, 1.0)):
        theta, m = np.zeros(1), np.zeros(1)
        for _ in range(10000):
            theta, m = lion_step(theta, np.array([-1.0]), m, 1e-2, weight_decay=wd)
        # 1e-9：离不动点还差 (1/λ)(1 − ηλ)^10000，λ = 0.3 时约 3 × 10⁻¹³
        assert abs(theta[0] - 1 / wd) <= 1e-9 and round(1 / wd, 2) == box
        fixed, _ = lion_step(np.array([1 / wd]), np.array([-1.0]), np.array([-1.0]), 1e-4, weight_decay=wd)
        assert abs(fixed[0] - 1 / wd) <= 1e-15
    # 一行 n = 4096 个数、c 没有 0 时一步的 ℓ2 范数是 η√n = 64η：η = 10⁻⁴ 时 6.4 × 10⁻³，3 × 10⁻⁵ 时 1.92 × 10⁻³
    g = np.random.default_rng(11).standard_normal(4096)
    assert np.count_nonzero(g) == 4096
    for lr, want in ((1e-4, 6.4e-3), (3e-5, 1.92e-3)):
        theta, _ = lion_step(np.zeros(4096), g, np.zeros(4096), lr)
        # 1e-14：4096 个平方相加的次序随 BLAS 变，最坏的相对误差约 4096 × 2⁻⁵³，开方后在 6.4 × 10⁻³ 上约 1.5 × 10⁻¹⁵
        assert abs(float(np.linalg.norm(theta)) - want) <= 1e-14


def test_the_guards_on_both_sides_with_typescript_number_printing():
    ok = dict(theta=np.zeros(1), g=[1.0], m=np.zeros(1))
    assert lion_step(lr=np.float64(0.1), beta1=0.0, beta2=0.0, weight_decay=0.0, **ok)[0].shape == (1,)
    assert lion_step(np.zeros(0), [], np.zeros(0), 0.1)[0].shape == (0,)
    for bad, s in ((0, '0'), (-1e-3, '-0.001'), (math.inf, 'Infinity'), (math.nan, 'NaN'), (True, 'True')):
        with pytest.raises(ValueError, match=f'^the learning rate must be a positive finite number, got {s}$'):
            lion_step(lr=bad, **ok)
    for b1, b2, s in ((1, 0.99, '1 and 0.99'), (-0.1, 0.99, '-0.1 and 0.99'), (0.9, 1.0, '0.9 and 1'), (0.9, -0.1, '0.9 and -0.1'), (0.9, math.nan, '0.9 and NaN'), (True, 0.99, 'True and 0.99'), (False, 0.99, 'False and 0.99'), (0.9, False, '0.9 and False')):
        with pytest.raises(ValueError, match=f'^beta1 and beta2 must be in \\[0, 1\\), got {s}$'):
            lion_step(lr=0.1, beta1=b1, beta2=b2, **ok)
    for bad, s in ((-1e-8, '-1e-8'), (math.inf, 'Infinity'), (math.nan, 'NaN'), (False, 'False')):
        with pytest.raises(ValueError, match=f'^the weight decay must be a non-negative finite number, got {s}$'):
            lion_step(lr=0.1, weight_decay=bad, **ok)
    assert steepest_step([1.0], 'linf', np.float64(2.0)).tolist() == [-0.5]
    for bad in ('l1', 'L2', 2, None):
        with pytest.raises(ValueError, match=f"^the norm must be 'l2' or 'linf', got {bad!r}$"):
            steepest_step([1.0], bad)
    for bad, s in ((0, '0'), (-1, '-1'), (math.inf, 'Infinity'), (math.nan, 'NaN'), (True, 'True')):
        with pytest.raises(ValueError, match=f'^the sharpness must be a positive finite number, got {s}$'):
            steepest_step([1.0], 'l2', bad)
    # 和 JavaScript 的 String 一样：10⁻⁶ 还写成小数，10⁻⁷ 起写成指数，指数不补 0
    assert _js(1e-8) == '1e-8' and _js(1e-7) == '1e-7' and _js(1e-6) == '0.000001' and _js(2.0) == '2' and _js(-0.001) == '-0.001'


def test_the_figure_twins_guards_match_src_lib_steepest_ts():
    # TS 的 stGrad、stArgmax、stStep 报同样的话；开关接受 1.0（TS 的 number），不接受 True
    assert figure_grad(0) == (1.0, 0.0) and figure_grad(90) == (0.0, 1.0) and figure_grad(np.int64(45))[0] == pytest.approx(math.sqrt(0.5), rel=1e-15, abs=0)
    assert math.cos(math.pi / 2) > 0  # 不归零的话 sign 会给 1
    for bad, s in ((-1, '-1'), (91, '91'), (math.nan, 'NaN'), (True, 'True')):
        with pytest.raises(ValueError, match=f'^the angle must be in \\[0, 90\\] degrees, got {s}$'):
            figure_grad(bad)
    assert figure_argmax((0.0, 2.0), 1.0) == (0.0, 1.0) and figure_argmax((-0.0, 2.0), 1)[0] == 0.0
    assert math.copysign(1, figure_argmax((-0.0, 2.0), 1)[0]) == 1.0
    assert figure_argmax((3.0, 4.0), 0) == (0.6, 0.8) and figure_argmax((0.0, 0.0), 0) == (0.0, 0.0)
    for bad, s in ((2, '2'), (-1, '-1'), (0.5, '0.5'), (math.nan, 'NaN'), (True, 'True')):
        with pytest.raises(ValueError, match=f'^the norm switch is 0 or 1, got {s}$'):
            figure_argmax((1.0, 1.0), bad)
    for bad, s in (((1.0,), '1 numbers'), ((1.0, 2.0, 3.0), '3 numbers'), ((), '0 numbers'), ((1.0, math.nan), '1, NaN'), ((math.inf, 0.0), 'Infinity, 0')):
        with pytest.raises(ValueError, match=f'^a gradient of two finite numbers, got {s}$'):
            figure_argmax(bad, 0)
    assert figure_dual((3.0, -4.0), 1) == 7.0 and figure_dual((3.0, -4.0), 0) == pytest.approx(5.0, rel=1e-15, abs=0)
    assert figure_angle((3.0, 1.0), 1) == pytest.approx(math.degrees(math.atan2(1, 1) - math.atan2(1, 3)), rel=1e-12, abs=0)
    # (0.1, 0.1) 在 ℓ2 下 cos 算出来是 1 + 2.2 × 10⁻¹⁶（只有除法和 math.hypot，不经过 libm），不截到 1 的话 math.acos 报错
    assert figure_angle((0.1, 0.1), 0) == 0.0
    c2, ci = figure_curve(0), figure_curve(1)
    assert len(c2) == len(ci) == 91 and max(ci) == pytest.approx(math.sqrt(2), rel=1e-15, abs=0) and ci[45] == max(ci)
    assert all(abs(x - 1) < 1e-15 for x in c2)


def test_the_figure_readouts_equal_src_lib_steepest_ts_at_every_angle_and_both_norms():
    assert ANGLES == (0, 15, 30, 45, 60, 75, 90) and NORMS == ('ℓ2', 'ℓ∞') and H == 1
    line = lambda r: f"{r['u']}/{r['ulen']}/{r['angle']}/{r['dual']}/{r['step']}"  # noqa: E731
    assert ' '.join(line(figure_readouts(d, 0)) for d in ANGLES) == L2
    assert ' '.join(line(figure_readouts(d, 1)) for d in ANGLES) == LINF
    assert figure_readouts(30, 1)['norm'] == 'ℓ∞' and figure_readouts(30, 0)['norm'] == 'ℓ2'
    # 开关写成 1.0 也行（TS 的 number 没有整数和小数之分）
    assert figure_readouts(30, 1.0) == figure_readouts(30, 1)


def test_no_readout_sits_near_a_rounding_midpoint():
    # Python 的格式化按四舍六入五成双，TypeScript 的 toFixed 不是：读数离 x.xx5 都远就没有差别（最近的是 ℓ∞ 在 15° 和 75° 的 ‖g‖₁ = 1.22474，离 1.225 差 2.6 × 10⁻⁴）
    for norm in (0, 1):
        for d in ANGLES:
            g = figure_grad(d)
            u = figure_argmax(g, norm)
            s = steepest_step(g, ('l2', 'linf')[norm], H)
            for x in (*u, math.hypot(*u), figure_dual(g, norm), math.hypot(*s)):
                assert abs((x * 100) % 1 - 0.5) > 0.02
            assert abs(figure_angle(g, norm) % 1 - 0.5) > 0.4
```

- [ ] **Step 2: 跑 pytest，确认失败**

Run: `npm run test:py -- solutions/optimization/test_lion.py`
Expected：收集时报 `ModuleNotFoundError: No module named 'lion'`（`1 error`）。

- [ ] **Step 3: 解法**

新建 `solutions/optimization/lion.py`：

```python
"""Lion 的一步和按范数的最速下降（lion-sign-descent 的手撕题）：照 2302.06675 v4 的 Program 1 和附录 A 的算法 2、2409.20325 v2 的命题 1 和命题 2，NumPy。

`torch` 没有 Lion（2.12.0、2.15.0 都没有），测试按论文的式子和性质核对。图的 TypeScript 孪生是 src/lib/steepest.ts，figure_readouts 和它的 stReadouts 逐个对上。
"""
import decimal
import math
import numbers

import numpy as np

ANGLES = (0, 15, 30, 45, 60, 75, 90)  # 图里梯度方向的七档（度）
NORMS = ('ℓ2', 'ℓ∞')
H = 1  # 图里的锐度


def _num(x):
    """和 TypeScript 的 number 对应：int、float 和 NumPy 的数都算，bool 不算"""
    return isinstance(x, numbers.Real) and not isinstance(x, (bool, np.bool_))


def _js(x):
    """标量按 TypeScript 的 String(x) 打印（NaN、Infinity、2 而不是 2.0、1e-8 而不是 1e-08），错误信息和 src/lib/steepest.ts 的一样"""
    if not _num(x):
        return repr(x)
    x = float(x)
    if math.isnan(x):
        return 'NaN'
    if math.isinf(x):
        return 'Infinity' if x > 0 else '-Infinity'
    # repr 给出最短的能还原的数字，和 JavaScript 的一样；小数点和指数照 ECMAScript 的 Number::toString 放
    t = decimal.Decimal(repr(abs(x))).normalize().as_tuple()
    d = ''.join(map(str, t.digits))
    k, n = len(d), len(d) + t.exponent
    if k <= n <= 21:
        out = d + '0' * (n - k)
    elif 0 < n <= 21:
        out = f'{d[:n]}.{d[n:]}'
    elif -6 < n <= 0:
        out = '0.' + '0' * -n + d
    else:
        out = d[0] + (f'.{d[1:]}' if k > 1 else '') + f'e{"+" if n > 0 else "-"}{abs(n - 1)}'
    return ('-' if x < 0 else '') + out


def _check_lr(lr):
    if not (_num(lr) and lr > 0 and math.isfinite(lr)):
        raise ValueError(f'the learning rate must be a positive finite number, got {_js(lr)}')


def _check_betas(beta1, beta2):
    if not (_num(beta1) and _num(beta2) and 0 <= beta1 < 1 and 0 <= beta2 < 1):
        raise ValueError(f'beta1 and beta2 must be in [0, 1), got {_js(beta1)} and {_js(beta2)}')


def _check_wd(weight_decay):
    if not (_num(weight_decay) and weight_decay >= 0 and math.isfinite(weight_decay)):
        raise ValueError(f'the weight decay must be a non-negative finite number, got {_js(weight_decay)}')


def _check_norm(norm):
    if norm not in ('l2', 'linf'):
        raise ValueError(f"the norm must be 'l2' or 'linf', got {norm!r}")


def _check_sharpness(h):
    if not (_num(h) and h > 0 and math.isfinite(h)):
        raise ValueError(f'the sharpness must be a positive finite number, got {_js(h)}')


# @region:main
def lion_step(theta, g, m, lr, beta1=0.9, beta2=0.99, weight_decay=0.0):
    # @step:1 当前梯度和动量按 β₁ 插值，再取符号
    _check_lr(lr)
    _check_betas(beta1, beta2)
    _check_wd(weight_decay)
    g = np.asarray(g, dtype=float)
    c = beta1 * m + (1 - beta1) * g
    # ⚠️ np.sign(0) 是 0，这个坐标这一步只剩衰减
    update = np.sign(c)
    # @step:2 动量按 β₂ 更新，用的是同一个 g
    m = beta2 * m + (1 - beta2) * g
    # @step:3 解耦的衰减，和 AdamW 一样也乘学习率
    return theta - lr * (update + weight_decay * theta), m


def steepest_step(g, norm, sharpness=1.0):
    # @step:4 单位球上和 g 内积最大的方向 u
    _check_norm(norm)
    _check_sharpness(sharpness)
    g = np.asarray(g, dtype=float)
    n2 = math.sqrt(float(g @ g))
    # 💡 ℓ∞ 的方向为什么是 sign(g)？每个坐标都取到 ±1 时 gᵀu 最大
    u = (g / n2 if n2 > 0 else 0 * g) if norm == 'l2' else np.sign(g)  # @hl:dir
    # @step:5 gᵀu 就是对偶范数，步长再除以锐度
    dual = float(g @ u)  # @hl:dual
    return -(dual / sharpness) * u  # @hl:step
# @endregion


def _check_angle(deg):
    if not (_num(deg) and 0 <= deg <= 90):
        raise ValueError(f'the angle must be in [0, 90] degrees, got {_js(deg)}')


def _check_switch(norm):
    if not (_num(norm) and norm in (0, 1)):
        raise ValueError(f'the norm switch is 0 or 1, got {_js(norm)}')


def _check_vec(g):
    if not (len(g) == 2 and all(_num(x) and math.isfinite(x) for x in g)):
        got = ', '.join(_js(x) for x in g) if len(g) == 2 else f'{len(g)} numbers'
        raise ValueError(f'a gradient of two finite numbers, got {got}')


def figure_grad(deg):
    """φ 度的梯度 (cos φ, sin φ)，小于 10⁻¹² 的坐标写成 0（cos 90° 在浮点里是 6 × 10⁻¹⁷），和 stGrad 一样。"""
    _check_angle(deg)
    r = deg * math.pi / 180
    return tuple(0.0 if abs(x) < 1e-12 else x for x in (math.cos(r), math.sin(r)))


def figure_argmax(g, norm):
    """单位球上和 g 内积最大的方向（norm 是 0 时 ℓ2、1 时 ℓ∞，sign(0) 取 0），和 stArgmax 一样。"""
    _check_vec(g)
    _check_switch(norm)
    if norm == 0:
        n = math.hypot(g[0], g[1])
        return (g[0] / n, g[1] / n) if n > 0 else (0.0, 0.0)
    return tuple(float(np.sign(x)) + 0.0 for x in g)


def figure_dual(g, norm):
    """对偶范数 gᵀu，和 stDual 一样。"""
    u = figure_argmax(g, norm)
    return g[0] * u[0] + g[1] * u[1]


def figure_angle(g, norm):
    """u 和 g 的夹角（度），cos 截到 [−1, 1] 里，和 stAngle 一样。"""
    u = figure_argmax(g, norm)
    c = (g[0] * u[0] + g[1] * u[1]) / (math.hypot(g[0], g[1]) * math.hypot(u[0], u[1]))
    return math.degrees(math.acos(min(1.0, max(-1.0, c))))


def figure_curve(norm):
    """φ = 0°, 1°, …, 90° 时的对偶范数，和 stCurve 一样。"""
    return [figure_dual(figure_grad(d), norm) for d in range(91)]


def _f2(x):
    return f'{x + 0.0:.2f}'


def figure_readouts(deg, norm):
    """SteepestExplorer 的读数：和 src/lib/steepest.ts 的 stReadouts 一样（一步用上面 region 里的 steepest_step 算）。"""
    g = figure_grad(deg)
    u = figure_argmax(g, norm)
    step = steepest_step(g, ('l2', 'linf')[int(norm)], H)
    return {
        'norm': NORMS[int(norm)],
        'u': f'({_f2(u[0])}, {_f2(u[1])})',
        'ulen': _f2(math.hypot(u[0], u[1])),
        'angle': f'{figure_angle(g, norm):.0f}°',
        'dual': _f2(figure_dual(g, norm)),
        'step': _f2(math.hypot(float(step[0]), float(step[1]))),
    }
```

`lion_step` 照 2302.06675 v4 附录 A 的算法 2（和图 1 右边的 Program 1 一样，v1 也一样）：先用旧的动量和当前梯度按 $\beta_1$ 插值、取符号，再按 $\beta_2$ 用同一个梯度更新动量；衰减 $\lambda\theta_{t-1}$ 写在括号里、和符号一起乘学习率，所以每步的衰减是 $\eta\lambda$，和 `torch.optim.AdamW` 一样。默认 $\beta_1 = 0.9$、$\beta_2 = 0.99$ 是图 1 的说明写的；weight decay 的默认值取 0（论文没有给默认值，§5 的例子都是按任务定的）。`torch` 2.12.0 和 2.15.0 的 `torch.optim` 都没有 Lion（规划时查过两个版本），测试按两种照抄的写法和论文的性质核对：Program 1 先乘 $\lambda$ 再乘学习率，和算法 2 的次序差在末位，所以用 `atol=1e-15`。`steepest_step` 照 2409.20325 v2 的命题 1、2：方向 $u$ 先求，再乘上对偶范数 $g^\top u$、除以锐度；$\ell_\infty$ 的 $u$ 是 `np.sign(g)`，$g_i = 0$ 的坐标取 0。图的孪生的 `figure_argmax` 里那个 `+ 0.0` 和 TypeScript 的 `+ 0` 对应；`np.sign(-0.0)` 在 numpy 2.4.6 和 2.5.5 都已经是 $+0$，去掉它不改变结果，所以下面的修改清单里没有这一条。

- [ ] **Step 4: 跑 pytest，确认通过**

Run: `npm run test:py -- solutions/optimization/test_lion.py`，再用 `/private/tmp/p8d-t215/bin/python -m pytest solutions/optimization/test_lion.py` 跑一次（没有这个 venv 就跳过）
Expected：两次都是 `13 passed`。跑完 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/optimization/test_lion.py -o addopts= -q`，看到失败后恢复（先 `cp solutions/optimization/lion.py .superpowers/sdd/14a-logs/bak/lion.py.bak`，看完 `cp` 回来，再 `cmp`；每次跑之前清掉 `__pycache__`）。都改 `solutions/optimization/lion.py`：

`solutions/optimization/lion.py`：

1. `    c = beta1 * m + (1 - beta1) * g\n` 改成 `    c = beta2 * m + (1 - beta2) * g\n`（两个 β 对调（插值用 β₂））：`5 failed`
2. `    m = beta2 * m + (1 - beta2) * g\n` 改成 `    m = beta1 * m + (1 - beta1) * g\n`（两个 β 对调（动量用 β₁））：`3 failed`
3. `    update = np.sign(c)\n` 改成 `    update = np.sign(beta2 * m + (1 - beta2) * g)\n`（取新动量的符号，不是插值的符号）：`5 failed`
4. `    update = np.sign(c)\n` 改成 `    update = np.where(c >= 0, 1.0, -1.0)\n`（sign(0) 当成 +1）：`2 failed`
5. `    update = np.sign(c)\n` 改成 `    update = c\n`（不取符号）：`7 failed`
6. `    return theta - lr * (update + weight_decay * theta), m` 改成 `    return theta - lr * update, m`（不衰减）：`4 failed`
7. `    return theta - lr * (update + weight_decay * theta), m` 改成 `    return theta - lr * update - weight_decay * theta, m`（衰减不乘学习率）：`4 failed`
8. `    return theta - lr * (update + weight_decay * theta), m` 改成 `    return (theta - lr * update) * (1 - lr * weight_decay), m`（先走一步再衰减）：`3 failed`
9. `    c = beta1 * m + (1 - beta1) * g\n` 改成 `    c = (1 - beta1) * m + beta1 * g\n`（插值的两个系数对调）：`4 failed`
10. `    m = beta2 * m + (1 - beta2) * g\n` 改成 `    m = beta2 * m + (1 - beta2) * c\n`（动量用插值更新）：`3 failed`
11. `    m = beta2 * m + (1 - beta2) * g\n` 改成 `    m = beta2 * m + g\n`（动量不乘 1 − β₂）：`4 failed`
12. `    return theta - lr * (update + weight_decay * theta), m` 改成 `    return theta - lr * (update + weight_decay * theta), c`（返回插值，不是动量）：`3 failed`
13. `    u = (g / n2 if n2 > 0 else 0 * g) if norm == 'l2' else np.sign(g)  # @hl:dir` 改成 `    u = (g / n2 if n2 > 0 else 0 * g) if norm == 'l2' else np.sign(g) / math.sqrt(max(1, int(np.count_nonzero(g))))  # @hl:dir`（ℓ∞ 的方向又除以 ℓ2 范数）：`4 failed`
14. `    return -(dual / sharpness) * u  # @hl:step` 改成 `    return -(1 / sharpness) * u  # @hl:step`（步长丢掉对偶范数）：`4 failed`
15. `    return -(dual / sharpness) * u  # @hl:step` 改成 `    return -dual * u  # @hl:step`（步长不除以锐度）：`4 failed`
16. `    u = (g / n2 if n2 > 0 else 0 * g) if norm == 'l2' else np.sign(g)  # @hl:dir` 改成 `    u = g if norm == 'l2' else np.sign(g)  # @hl:dir`（ℓ2 的方向不归一化）：`2 failed`
17. `    u = (g / n2 if n2 > 0 else 0 * g) if norm == 'l2' else np.sign(g)  # @hl:dir` 改成 `    u = g / n2 if norm == 'l2' else np.sign(g)  # @hl:dir`（零梯度时除以 0）：`1 failed`
18. `    u = (g / n2 if n2 > 0 else 0 * g) if norm == 'l2' else np.sign(g)  # @hl:dir` 改成 `    u = (g / n2 if n2 > 0 else 0 * g) if norm != 'l2' else np.sign(g)  # @hl:dir`（两种范数对调）：`4 failed`
19. `    dual = float(g @ u)  # @hl:dual` 改成 `    dual = math.sqrt(float(g @ g))  # @hl:dual`（对偶范数总是 ℓ2）：`4 failed`
20. `    u = (g / n2 if n2 > 0 else 0 * g) if norm == 'l2' else np.sign(g)  # @hl:dir` 改成 `    u = (g / n2 if n2 > 0 else 0 * g) if norm == 'l2' else np.where(g >= 0, 1.0, -1.0)  # @hl:dir`（ℓ∞ 的 sign(0) 当成 +1）：`2 failed`
21. `    if not (_num(lr) and lr > 0 and math.isfinite(lr)):` 改成 `    if not (_num(lr) and lr >= 0 and math.isfinite(lr)):`：`1 failed`
22. `    if not (_num(lr) and lr > 0 and math.isfinite(lr)):` 改成 `    if not (_num(lr) and lr > 0):`：`1 failed`
23. `    if not (_num(beta1) and _num(beta2) and 0 <= beta1 < 1 and 0 <= beta2 < 1):` 改成 `    if not (_num(beta1) and _num(beta2) and 0 <= beta1 <= 1 and 0 <= beta2 < 1):`：`1 failed`
24. `    if not (_num(beta1) and _num(beta2) and 0 <= beta1 < 1 and 0 <= beta2 < 1):` 改成 `    if not (_num(beta1) and _num(beta2) and 0 < beta1 < 1 and 0 <= beta2 < 1):`：`3 failed`
25. `    if not (_num(beta1) and _num(beta2) and 0 <= beta1 < 1 and 0 <= beta2 < 1):` 改成 `    if not (_num(beta1) and _num(beta2) and 0 <= beta1 < 1 and 0 <= beta2 <= 1):`：`1 failed`
26. `    if not (_num(beta1) and _num(beta2) and 0 <= beta1 < 1 and 0 <= beta2 < 1):` 改成 `    if not (_num(beta1) and _num(beta2) and 0 <= beta1 < 1 and -1 < beta2 < 1):`：`1 failed`
27. `    if not (_num(beta1) and _num(beta2) and 0 <= beta1 < 1 and 0 <= beta2 < 1):` 改成 `    if not (_num(beta2) and 0 <= beta1 < 1 and 0 <= beta2 < 1):`（β₁ 可以是 True）：`1 failed`
28. `        raise ValueError(f'beta1 and beta2 must be in [0, 1), got {_js(beta1)} and {_js(beta2)}')` 改成 `        raise ValueError(f'beta1 and beta2 must be in [0, 1), got {_js(beta1)}, {_js(beta2)}')`（报错的写法）：`1 failed`
29. `    if not (_num(weight_decay) and weight_decay >= 0 and math.isfinite(weight_decay)):` 改成 `    if not (_num(weight_decay) and weight_decay > 0 and math.isfinite(weight_decay)):`（λ = 0 不能过）：`8 failed`
30. `    if not (_num(weight_decay) and weight_decay >= 0 and math.isfinite(weight_decay)):` 改成 `    if not (_num(weight_decay) and weight_decay >= 0):`：`1 failed`
31. `    if norm not in ('l2', 'linf'):` 改成 `    if norm not in ('l2', 'linf', 'L2'):`：`1 failed`
32. `    if norm not in ('l2', 'linf'):` 改成 `    if norm not in ('l2', 'linf', 'l1'):`：`1 failed`
33. `    if not (_num(h) and h > 0 and math.isfinite(h)):` 改成 `    if not (_num(h) and h >= 0 and math.isfinite(h)):`：`1 failed`
34. `    if not (_num(h) and h > 0 and math.isfinite(h)):` 改成 `    if not (h > 0 and math.isfinite(h)):`（锐度可以是 True）：`1 failed`
35. `    return isinstance(x, numbers.Real) and not isinstance(x, (bool, np.bool_))` 改成 `    return isinstance(x, numbers.Real)`（bool 也算数）：`2 failed`
36. `        return 'NaN'` 改成 `        return 'nan'`：`2 failed`
37. `        return 'Infinity' if x > 0 else '-Infinity'` 改成 `        return 'inf' if x > 0 else '-inf'`：`2 failed`
38. `    elif -6 < n <= 0:` 改成 `    elif -7 < n <= 0:`（1e-8 写成小数）：`1 failed`
39. `        out = d[0] + (f'.{d[1:]}' if k > 1 else '') + f'e{"+" if n > 0 else "-"}{abs(n - 1)}'` 改成 `        out = d[0] + (f'.{d[1:]}' if k > 1 else '') + f'e{"+" if n > 0 else "-"}{abs(n - 1):02d}'`（指数写成两位）：`1 failed`
40. `    _check_lr(lr)\n    _check_betas(beta1, beta2)\n` 改成 `    _check_betas(beta1, beta2)\n`（lion_step 不查学习率）：`1 failed`
41. `    _check_betas(beta1, beta2)\n    _check_wd(weight_decay)\n` 改成 `    _check_wd(weight_decay)\n`（lion_step 不查 β）：`1 failed`
42. `    _check_wd(weight_decay)\n    g = np.asarray(g, dtype=float)\n    c =` 改成 `    g = np.asarray(g, dtype=float)\n    c =`（lion_step 不查衰减）：`1 failed`
43. `    _check_norm(norm)\n    _check_sharpness(sharpness)\n` 改成 `    _check_sharpness(sharpness)\n`（steepest_step 不查范数）：`1 failed`
44. `    _check_norm(norm)\n    _check_sharpness(sharpness)\n` 改成 `    _check_norm(norm)\n`（steepest_step 不查锐度）：`1 failed`
45. `def lion_step(theta, g, m, lr, beta1=0.9, beta2=0.99, weight_decay=0.0):` 改成 `def lion_step(theta, g, m, lr, beta1=0.9, beta2=0.999, weight_decay=0.0):`（β₂ 的默认值写成 Adam 的）：`1 failed`
46. `def lion_step(theta, g, m, lr, beta1=0.9, beta2=0.99, weight_decay=0.0):` 改成 `def lion_step(theta, g, m, lr, beta1=0.9, beta2=0.99, weight_decay=0.01):`（weight decay 的默认值不是 0）：`3 failed`
47. `def steepest_step(g, norm, sharpness=1.0):` 改成 `def steepest_step(g, norm, sharpness=2.0):`（锐度的默认值不是 1）：`2 failed`
48. `    if not (_num(deg) and 0 <= deg <= 90):` 改成 `    if not (_num(deg) and 0 < deg <= 90):`：`3 failed`
49. `    if not (_num(deg) and 0 <= deg <= 90):` 改成 `    if not (_num(deg) and 0 <= deg <= 91):`：`1 failed`
50. `    if not (_num(norm) and norm in (0, 1)):` 改成 `    if not (_num(norm) and norm in (0, 1, 2)):`：`1 failed`
51. `    if not (_num(norm) and norm in (0, 1)):` 改成 `    if not (norm in (0, 1)):`（开关可以是 True）：`1 failed`
52. `    if not (len(g) == 2 and all(_num(x) and math.isfinite(x) for x in g)):` 改成 `    if not (len(g) >= 2 and all(_num(x) and math.isfinite(x) for x in g)):`：`1 failed`
53. `    if not (len(g) == 2 and all(_num(x) and math.isfinite(x) for x in g)):` 改成 `    if not (len(g) == 2 and all(_num(x) for x in g)):`（不查无穷大和 NaN）：`1 failed`
54. `        got = ', '.join(_js(x) for x in g) if len(g) == 2 else f'{len(g)} numbers'` 改成 `        got = ', '.join(_js(x) for x in g)`（报错不写个数）：`1 failed`
55. `    return tuple(0.0 if abs(x) < 1e-12 else x for x in (math.cos(r), math.sin(r)))` 改成 `    return (math.cos(r), math.sin(r))`（cos 90° 不归零）：`2 failed`
56. `    return tuple(float(np.sign(x)) + 0.0 for x in g)` 改成 `    return tuple(1.0 if x >= 0 else -1.0 for x in g)`（图的 sign(0) 当成 +1）：`2 failed`
57. `        return (g[0] / n, g[1] / n) if n > 0 else (0.0, 0.0)` 改成 `        return (g[0], g[1])`（图的 ℓ2 方向不归一化）：`1 failed`
58. `    if norm == 0:\n        n = math.hypot` 改成 `    if norm == 1:\n        n = math.hypot`（图的两种范数对调）：`2 failed`
59. `    return math.degrees(math.acos(min(1.0, max(-1.0, c))))` 改成 `    return math.degrees(math.acos(c))`（cos 不截）：`1 failed`
60. `    return math.degrees(math.acos(min(1.0, max(-1.0, c))))` 改成 `    return math.acos(min(1.0, max(-1.0, c)))`（夹角用弧度）：`3 failed`
61. `    return [figure_dual(figure_grad(d), norm) for d in range(91)]` 改成 `    return [figure_dual(figure_grad(d), norm) for d in range(90)]`：`1 failed`
62. `    return [figure_dual(figure_grad(d), norm) for d in range(91)]` 改成 `    return [figure_dual(figure_grad(d), 1 - norm) for d in range(91)]`（曲线画成另一个范数的）：`1 failed`
63. `    return f'{x + 0.0:.2f}'` 改成 `    return f'{x + 0.0:.3f}'`：`1 failed`
64. `        'norm': NORMS[int(norm)],` 改成 `        'norm': NORMS[1 - int(norm)],`（两档的名字对调）：`1 failed`
65. `        'u': f'({_f2(u[0])}, {_f2(u[1])})',` 改成 `        'u': f'({_f2(u[1])}, {_f2(u[0])})',`（u 的两个坐标对调）：`1 failed`
66. `        'ulen': _f2(math.hypot(u[0], u[1])),` 改成 `        'ulen': _f2(abs(u[0]) + abs(u[1])),`（u 的长度用 ℓ1）：`1 failed`
67. `        'angle': f'{figure_angle(g, norm):.0f}°',` 改成 `        'angle': f'{figure_angle(g, norm):.1f}°',`：`1 failed`
68. `        'dual': _f2(figure_dual(g, norm)),` 改成 `        'dual': _f2(figure_dual(g, 1 - norm)),`：`1 failed`
69. `        'step': _f2(math.hypot(float(step[0]), float(step[1]))),` 改成 `        'step': _f2(abs(float(step[0])) + abs(float(step[1]))),`（一步的长度用 ℓ1）：`1 failed`
70. `    step = steepest_step(g, ('l2', 'linf')[int(norm)], H)` 改成 `    step = steepest_step(g, ('linf', 'l2')[int(norm)], H)`（一步用另一个范数）：`1 failed`
71. `ANGLES = (0, 15, 30, 45, 60, 75, 90)` 改成 `ANGLES = (0, 15, 30, 45, 60, 75, 85)`：`1 failed`
72. `NORMS = ('ℓ2', 'ℓ∞')` 改成 `NORMS = ('ℓ∞', 'ℓ2')`：`1 failed`
73. `H = 1  # 图里的锐度` 改成 `H = 2  # 图里的锐度`：`1 failed`

前几条是 brief 点名的 Lion 的错（两个 $\beta$ 对调、取新动量的符号而不是插值的符号、$\operatorname{sign}(0)$ 当成 $\pm1$、不衰减），接着是衰减的写法（不乘学习率、先走一步再衰减）、插值和动量的其他写法；然后是 brief 点名的最速下降的错（$\ell_\infty$ 的方向又除以 $\ell_2$ 范数、步长丢掉对偶范数）和它的其他写法；然后是守卫的两侧、`_js` 的写法、默认值和图的孪生。用 CI 版本的 venv（`/private/tmp/p8d-t215/bin/python -m pytest solutions/optimization/test_lion.py -o addopts= -q`）跑同样的修改，每条失败的个数一样（规划时两个版本都跑了一遍）。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/lion-sign-descent.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'optimization/lion-sign-descent/';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const SLIDERS = ['梯度方向 φ', '范数'] as const;
const LINES = {
  dir: "u = (g / n2 if n2 > 0 else 0 * g) if norm == 'l2' else np.sign(g)",
  dual: 'dual = float(g @ u)',
  step: 'return -(dual / sharpness) * u',
} as const;

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, name: string) => fig.getByRole('slider', { name, exact: true });
const READS = ['u', 'ulen', 'angle', 'dual', 'step'] as const;
const reads = (fig: Locator) => Promise.all(READS.map((k) => fig.locator(`[data-v="${k}"]`).textContent()));
/** KaTeX 的公式：按源码找（渲染出来的字和 MathML 混在一起，不好按文字比） */
const tex = (loc: Locator, s: string) => expect(loc.locator('annotation[encoding="application/x-tex"]', { hasText: s }), s).not.toHaveCount(0);

/** 滑块先到最左边，再往右走 n 档 */
async function to(fig: Locator, name: string, n: number) {
  await slider(fig, name).press('Home');
  for (let i = 0; i < n; i++) await slider(fig, name).press('ArrowRight');
}

test('every slider track is wider than 100px and every name is one line; the angle and the norm move the direction, the dual norm and the step', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.stx');
  for (const name of SLIDERS) {
    expect((await slider(fig, name).boundingBox())!.width, name).toBeGreaterThan(100);
    expect((await fig.locator('.viz-slider__label span', { hasText: new RegExp(`^${name}$`) }).boundingBox())!.height, name).toBeLessThan(30);
  }
  const on = fig.locator('.stx__ball--on');
  // 初值：30°、ℓ2；方向就是 g，圆标成当前的单位球
  for (const [name, v] of [['梯度方向 φ', '30°'], ['范数', 'ℓ2']] as const) await expect(slider(fig, name), name).toHaveAttribute('aria-valuetext', v);
  for (const [a, v] of [['data-angle', '30'], ['data-norm', '0']] as const) await expect(box, a).toHaveAttribute(a, v);
  expect(await reads(fig)).toEqual(['(0.87, 0.50)', '1.00', '0°', '1.00', '1.00']);
  await expect(on).toHaveCount(1);
  expect(await on.evaluate((el) => el.tagName)).toBe('circle');
  await expect(fig.locator('.stx__row-read[data-hl="dual"]')).toContainText('对偶范数 gᵀu = ‖g‖₂ = ');
  // 切到 ℓ∞（对比题和图示一节读的数）：方向跳到正方形的角，正方形标成当前的
  await slider(fig, '范数').press('End');
  await expect(slider(fig, '范数')).toHaveAttribute('aria-valuetext', 'ℓ∞');
  await expect(box).toHaveAttribute('data-norm', '1');
  expect(await reads(fig)).toEqual(['(1.00, 1.00)', '1.41', '15°', '1.37', '1.93']);
  expect(await on.evaluate((el) => el.tagName)).toBe('rect');
  await expect(fig.locator('.stx__row-read[data-hl="dual"]')).toContainText('对偶范数 gᵀu = ‖g‖₁ = ');
  // 45°：一步最长，2.00；圆点在 (39.43, 142.57)，右边的圆点在 ℓ∞ 曲线的最高处
  await to(fig, '梯度方向 φ', 3);
  await expect(slider(fig, '梯度方向 φ')).toHaveAttribute('aria-valuetext', '45°');
  await expect(box).toHaveAttribute('data-angle', '45');
  expect(await reads(fig)).toEqual(['(1.00, 1.00)', '1.41', '0°', '1.41', '2.00']);
  for (const [a, v] of [['cx', '39.43'], ['cy', '142.57']] as const) await expect(fig.locator('circle.stx__stepdot:not(.stx__swatch)'), a).toHaveAttribute(a, v);
  for (const [a, v] of [['cx', '305'], ['cy', '40.3']] as const) await expect(fig.locator('circle.stx__dot'), a).toHaveAttribute(a, v);
  // 15°：夹角 30°
  await to(fig, '梯度方向 φ', 1);
  expect(await reads(fig)).toEqual(['(1.00, 1.00)', '1.41', '30°', '1.22', '1.73']);
  // 两端：0° 和 90° 时 g 有一个坐标是 0，sign 取 0，方向落在边的中点，和 ℓ2 一样
  await slider(fig, '梯度方向 φ').press('Home');
  await expect(slider(fig, '梯度方向 φ')).toHaveAttribute('aria-valuetext', '0°');
  await expect(box).toHaveAttribute('data-angle', '0');
  expect(await reads(fig)).toEqual(['(1.00, 0.00)', '1.00', '0°', '1.00', '1.00']);
  await slider(fig, '梯度方向 φ').press('End');
  await expect(slider(fig, '梯度方向 φ')).toHaveAttribute('aria-valuetext', '90°');
  await expect(box).toHaveAttribute('data-angle', '90');
  expect(await reads(fig)).toEqual(['(0.00, 1.00)', '1.00', '0°', '1.00', '1.00']);
  // 回到 ℓ2、15°：方向又是 g
  await slider(fig, '范数').press('Home');
  await expect(slider(fig, '范数')).toHaveAttribute('aria-valuetext', 'ℓ2');
  await to(fig, '梯度方向 φ', 1);
  expect(await reads(fig)).toEqual(['(0.97, 0.26)', '1.00', '0°', '1.00', '1.00']);
  expect(await on.evaluate((el) => el.tagName)).toBe('circle');
  expect(errors).toEqual([]);
});

/** 指着一条线：折线按坐标点在第 n 个点上，直线点在中点 */
async function pointAtLine(page: Page, hit: Locator, n: number, mobile: boolean) {
  await hit.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  const xy = await hit.evaluate((el, i) => {
    const m = (el as SVGGraphicsElement).getScreenCTM()!;
    let p: { x: number; y: number };
    if (el instanceof SVGPolylineElement) p = el.points.getItem(i);
    else {
      const l = el as SVGLineElement;
      p = { x: (l.x1.baseVal.value + l.x2.baseVal.value) / 2, y: (l.y1.baseVal.value + l.y2.baseVal.value) / 2 };
    }
    return { x: m.a * p.x + m.c * p.y + m.e, y: m.b * p.x + m.d * p.y + m.f };
  }, n);
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy)).toBe('stx__hitline');
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}

const PAIRS = ['g', 'cur', 'other', 'step'] as const;

test('each linked line lights its part of the figure, and pointing at the figure lights the line', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  // 每个 key 在图里挂一组和一行读数；图例的四对没有 key：g 和另一个范数点亮哪组都变淡，当前范数讲 dir 和 dual，一步讲 step
  const WANT = { dir: ['0.25', '1', '0.25', '0.25'], dual: ['0.25', '1', '0.25', '0.25'], step: ['0.25', '0.25', '0.25', '1'] } as const;
  for (const key of ['dir', 'dual', 'step'] as const) {
    const fig = await open(page);
    const line = page.locator(`${CODE} .ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(fig.locator('[data-hl-on]'), key).toHaveCount(2);
    await expect(fig.locator(`.stx__row-read[data-hl="${key}"]`), key).toHaveAttribute('data-hl-on', '');
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(3);
    for (const [i, p] of PAIRS.entries()) await expect(fig.locator(`.stx__pair--${p}`), `${key} ${p}`).toHaveCSS('opacity', WANT[key][i]);
  }
  const fig = await open(page);
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  // 指着方向 u、右边的曲线（第 45 个点）、一步、读数、代码和方向；触屏上再点一次同一个 key 会取消，所以相邻两次指的 key 都不一样
  await pointAtLine(page, fig.locator('.stx__dir line.stx__hitline'), 0, mobile);
  await expect(lit).toContainText(LINES.dir);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  await pointAtLine(page, fig.locator('.stx__dual polyline.stx__hitline'), 45, mobile);
  await expect(lit).toContainText(LINES.dual);
  await pointAtLine(page, fig.locator('.stx__step line.stx__hitline'), 0, mobile);
  await expect(lit).toContainText(LINES.step);
  await point(fig.locator('.stx__row-read[data-hl="dir"]'), mobile);
  await expect(lit).toContainText(LINES.dir);
  await point(page.locator(`${CODE} .ac__ln[data-hl="dual"] span`).first(), mobile);
  await expect(lit).toContainText(LINES.dual);
  await pointAtLine(page, fig.locator('.stx__dir line.stx__hitline'), 0, mobile);
  await expect(lit).toContainText(LINES.dir);
  await expect(lit).toHaveCount(1);
  // 框、轴、单位球、看得见的线、圆点、图例和字都不接指针
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  for (const sel of ['rect.stx__frame', 'line.stx__axis', 'line.stx__grid', 'circle.stx__ball', 'line.stx__g', 'circle.stx__gtip', 'line.stx__u', 'circle.stx__utip', 'line.stx__stepline', 'circle.stx__stepdot', 'polyline.stx__curve', 'circle.stx__dot', 'line.stx__swatch', 'text.stx__name', 'text.stx__title', 'text.stx__tick', 'text.stx__ytick'])
    expect(await pe(fig.locator(sel).first()), sel).toBe('none');
});

test('the code is the 手撕 of the page, the page has five questions, and the compare question reads the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/optimization/lion.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def lion_step(theta, g, m, lr, beta1=0.9, beta2=0.99, weight_decay=0.0):');
  await expect(code).toContainText('def steepest_step(g, norm, sharpness=1.0):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前 lion_step 的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  for (const t of ['def figure_readouts', 'def figure_grad', 'def _check_lr', 'def _js']) await expect(code, t).not.toContainText(t);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  for (const [type, n] of [['概念', 2], ['计算', 1], ['对比', 1], ['开放', 0], ['手撕', 1]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  const cmp = page.locator('#interview .qi[data-qid="lion-compare"]');
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  const body = cmp.locator('.answer__body');
  await expect(body).toContainText('在图上看。');
  for (const s of [
    '默认在 30°',
    '方向是 (0.87, 0.50)，和梯度的夹角 0°，对偶范数 1.00，一步的长度 1.00',
    '方向变成 (1.00, 1.00)，长度 1.41，和梯度的夹角 15°，对偶范数 1.37，一步的长度 1.93',
    '拖到 45°，夹角 0°，对偶范数 1.41，一步的长度 2.00',
    '拖到 15°，夹角 30°，对偶范数 1.22，长度 1.73',
    '方向是 (1.00, 0.00)',
    '是 1.00 和 0°',
    '45° 时最高',
    '各坐标一样大时是',
  ])
    await expect(body, s).toContainText(s);
  const calc = page.locator('#interview .qi[data-qid="lion-calc"]');
  for (const s of ['是 33333 步（本页算的）', '框是 3.33，换成 1 时是 1（本页算的）', 'AdamW 的学习率都是 Lion 的 10 倍', '这是经验，不是定理', '最优的 weight decay 约 0.6，AdamW 约 0.1']) await expect(calc, s).toContainText(s);
  for (const s of ['6.4\\times10^{-3}', '1.92\\times10^{-3}', '\\eta\\sqrt n']) await tex(calc, s);
  const what = page.locator('#interview .qi[data-qid="lion-what"]');
  for (const s of ['调成 0.95、0.98', '低约 2 个百分点', 'AdamW 最优的 batch 是 256、Lion 是 4096', '高 2.5 个百分点（77.9% 对 75.4%）', '差距最多 5%，有时还更好', '加速是 1.07 倍', '是 1.32 倍', '是否同样通不过这个检验，摘要没有说']) await expect(what, s).toContainText(s);
  const steep = page.locator('#interview .qi[data-qid="lion-steepest"]');
  for (const s of ['（证明在论文的附录 B）', '（本页的测试核对了）', '这是本页的读法，不是那两篇论文的说法', 'torch 默认的 0.9 和 0.999 不相等']) await expect(steep, s).toContainText(s);
  const article = page.locator('.prose');
  await expect(article).toContainText('见「SGD、动量与 Adam：偏差修正、ε 与 β₂」那一页。');
  await expect(article).toContainText('weight decay 乘学习率时每步的衰减和时间尺度，见「AdamW 与 weight decay：解耦、时间尺度与平衡范数」那一页。');
  await expect(article).toContainText('用 LionW 做 LoRA 和全量微调时最好的学习率差多少，见「LoRA：低秩更新、α/r 与合并回去」那一页。');
  for (const s of ['一步的长度 1.00', '跳到正方形的角 (1.00, 1.00)', '差 15°，一步的长度变成 1.93；拖到 45°，长度 2.00', '落在正方形一条边的中点，和', '它走的方向不会跟着转']) await expect(article, s).toContainText(s);
  // 速览的三个数
  await expect(page.locator('#overview .stat__v')).toHaveText(['3–10', '4096', '0.6']);
  // 2026 年 6 月以后的论文只在答案里，速览、正文和图里都没有
  for (const id of ['2608.05136', '2609.35392']) {
    await expect(article, id).not.toContainText(id);
    await expect(page.locator('#overview'), id).not.toContainText(id);
    await expect(page.locator(FIG), id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
});

test('the direction and the curve take the accent, g the text colour, the other norm the muted dashes of the legend, and pointing at a group lights it in --link-hl, shades its readout row and dims the legend pairs it does not hold, in both themes', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color' | 'strokeWidth') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const CLEAR = 'rgba(0, 0, 0, 0)';
  for (const scheme of ['dark', 'light'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    const fig = await open(page);
    const accent = await tokenColor(page, '--accent');
    const muted = await tokenColor(page, '--viz-muted');
    const text = await tokenColor(page, '--text');
    const hl = await tokenColor(page, '--link-hl');
    expect(hl).not.toBe(accent);
    const u = fig.locator('.stx__dir line.stx__u');
    const utip = fig.locator('circle.stx__utip');
    const other = fig.locator('line.stx__u--other:not(.stx__swatch)');
    const g = fig.locator('line.stx__g:not(.stx__swatch)');
    const stepLine = fig.locator('line.stx__stepline');
    const stepDot = fig.locator('circle.stx__stepdot:not(.stx__swatch)');
    const curve = fig.locator('.stx__dual polyline.stx__curve');
    const otherCurve = fig.locator('polyline.stx__curve--other');
    const dot = fig.locator('circle.stx__dot');
    for (const l of [u, stepLine, curve]) expect(await style(l, 'stroke'), scheme).toBe(accent);
    for (const l of [utip, stepDot, dot]) expect(await style(l, 'fill'), scheme).toBe(accent);
    expect(await style(g, 'stroke'), scheme).toBe(text);
    for (const l of [other, otherCurve]) {
      expect(await style(l, 'stroke'), scheme).toBe(muted);
      await expect(l, scheme).toHaveCSS('stroke-dasharray', '4px, 3px');
    }
    await expect(stepLine, scheme).toHaveCSS('stroke-dasharray', '2px, 2px');
    // 当前的单位球描 --text，另一个描 --viz-muted
    expect(await style(fig.locator('.stx__ball--on'), 'stroke'), scheme).toBe(text);
    expect(await style(fig.locator('.stx__ball:not(.stx__ball--on)'), 'stroke'), scheme).toBe(muted);
    // 图例的三条线和圆点和图里的一样
    const sw = fig.locator('.stx__key line.stx__swatch');
    expect(await sw.evaluateAll((els) => els.map((el) => getComputedStyle(el).stroke)), scheme).toEqual([text, accent, muted]);
    expect(await sw.evaluateAll((els) => els.map((el) => getComputedStyle(el).strokeDasharray)), scheme).toEqual(['none', 'none', '4px, 3px']);
    expect(await style(fig.locator('.stx__key circle.stx__swatch'), 'fill'), scheme).toBe(accent);
    await expect(fig.locator('.stx__key text')).toHaveText(['梯度 g', '当前范数', '另一个范数', '一步 Δθ（h = 1）']);
    expect(await style(fig.locator('[data-v="dual"]'), 'color'), scheme).toBe(accent);
    const row = (key: string) => fig.locator(`.stx__row-read[data-hl="${key}"]`);
    for (const k of ['dir', 'dual', 'step']) await expect(row(k), scheme).toHaveCSS('background-color', CLEAR);
    const pairs = (want: readonly string[]) => Promise.all(PAIRS.map((p, i) => expect(fig.locator(`.stx__pair--${p}`), `${scheme} ${p}`).toHaveCSS('opacity', want[i])));
    await pairs(['1', '1', '1', '1']);
    // 真的用指针指着方向 u：它变成 2.5px 的 --link-hl，末端的圆点填 --link-hl、描 1px 的 --text，透明的粗线 12px、只在描边上接指针，第一行读数有底色
    const hit = fig.locator('.stx__dir line.stx__hitline');
    await pointAtLine(page, hit, 0, mobile);
    await expect(fig.locator('.stx__dir'), scheme).toHaveAttribute('data-hl-on', '');
    await expect(u, scheme).toHaveCSS('stroke', hl);
    await expect(u, scheme).toHaveCSS('stroke-width', '2.5px');
    await expect(utip, scheme).toHaveCSS('fill', hl);
    await expect(utip, scheme).toHaveCSS('stroke', text);
    expect(await style(curve, 'stroke'), scheme).toBe(accent);
    expect(await style(stepLine, 'stroke'), scheme).toBe(accent);
    expect(await style(g, 'stroke'), scheme).toBe(text);
    await expect(hit, scheme).toHaveCSS('stroke', CLEAR);
    await expect(hit, scheme).toHaveCSS('stroke-width', '12px');
    await expect(hit, scheme).toHaveCSS('pointer-events', 'stroke');
    await expect(row('dir'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(row('dual'), scheme).toHaveCSS('background-color', CLEAR);
    await pairs(['0.25', '1', '0.25', '0.25']);
    // 指着右边的曲线：曲线变成 2.5px 的 --link-hl，圆点填 --link-hl，第二行读数有底色
    await pointAtLine(page, fig.locator('.stx__dual polyline.stx__hitline'), 45, mobile);
    await expect(curve, scheme).toHaveCSS('stroke', hl);
    await expect(curve, scheme).toHaveCSS('stroke-width', '2.5px');
    await expect(dot, scheme).toHaveCSS('fill', hl);
    await expect(dot, scheme).toHaveCSS('stroke', text);
    expect(await style(u, 'stroke'), scheme).toBe(accent);
    expect(await style(otherCurve, 'stroke'), scheme).toBe(muted);
    await expect(row('dual'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(row('dir'), scheme).toHaveCSS('background-color', CLEAR);
    await pairs(['0.25', '1', '0.25', '0.25']);
    // 指着一步：线变成 2.5px 的 --link-hl、还是点线，圆点填 --link-hl，第三行读数有底色
    await pointAtLine(page, fig.locator('.stx__step line.stx__hitline'), 0, mobile);
    await expect(stepLine, scheme).toHaveCSS('stroke', hl);
    await expect(stepLine, scheme).toHaveCSS('stroke-width', '2.5px');
    await expect(stepLine, scheme).toHaveCSS('stroke-dasharray', '2px, 2px');
    await expect(stepDot, scheme).toHaveCSS('fill', hl);
    expect(await style(curve, 'stroke'), scheme).toBe(accent);
    await expect(row('step'), scheme).not.toHaveCSS('background-color', CLEAR);
    await pairs(['0.25', '0.25', '0.25', '1']);
  }
});

/** 出了画板的字、压在一起的字 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.stx svg').evaluate((svg: SVGSVGElement) => {
    const vb = svg.viewBox.baseVal;
    const out: string[] = [];
    const texts = [...svg.querySelectorAll<SVGTextElement>('text')];
    for (const t of texts) {
      const b = t.getBBox();
      if (b.x < vb.x + 1.5 || b.y < vb.y + 0.5 || b.x + b.width > vb.x + vb.width - 1.5 || b.y + b.height > vb.y + vb.height - 0.5) out.push(`画板：${t.textContent}`);
    }
    const boxes = texts.map((t) => [t.textContent, t.getBBox()] as const);
    for (const [i, [na, a]] of boxes.entries())
      for (const [nb, b] of boxes.slice(i + 1))
        if (a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height) out.push(`${na} 压住 ${nb}`);
    return out;
  });
}

test('the figure fits, the axes carry their labels, and no label leaves the board or covers another at any angle or norm', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  await expect(fig.locator('text.stx__ytick')).toHaveText(['1', '1.2', '1.4']);
  await expect(fig.locator('text.stx__tick')).toHaveText(['−1', '0', '1', '0°', '45°', '90°', '梯度方向 φ']);
  await expect(fig.locator('text.stx__title')).toHaveText(['单位球（半径 1）', '对偶范数 gᵀu']);
  for (const n of [0, 1]) {
    await to(fig, '范数', n);
    for (let a = 0; a < 7; a++) {
      await to(fig, '梯度方向 φ', a);
      expect(await stray(fig), `norm ${n} angle ${a}`).toEqual([]);
    }
  }
  await expectFiguresFit(page);
});

test('sgd-momentum-adam and adamw-weight-decay list it as related both ways and point here, lora does not, and the module lists the three pages in order', async ({ page }) => {
  const TITLE = '「Lion 与符号更新：signSGD、Lion 与最速下降的范数视角」那一页';
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['sgd-momentum-adam', 'adamw-weight-decay']);
  const CASES = [
    ['optimization/sgd-momentum-adam/', `只看梯度符号的 signSGD 和 Lion，见${TITLE}。`],
    ['optimization/adamw-weight-decay/', `换成 Lion 时学习率和 weight decay 怎样换算，见${TITLE}。`],
  ] as const;
  for (const [p, text] of CASES) {
    await page.goto(p);
    await expect(page.locator('#related a[href$="optimization/lion-sign-descent/"]'), p).toHaveCount(1);
    await expect(page.locator('.prose'), p).toContainText(text);
  }
  // lora 的 related 已有 5 个（前沿文件 D 节说不加），只从本页单向指过去
  await page.goto('sft-peft/lora/');
  await expect(page.locator('#related a[href$="optimization/lion-sign-descent/"]')).toHaveCount(0);
  await page.goto('optimization/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids).toEqual(['sgd-momentum-adam', 'adamw-weight-decay', 'lion-sign-descent']);
  await expect(page.locator('article[data-topic="lion-sign-descent"]')).toContainText('5 道面试题 · 含手撕');
  // 首页的「优化器与训练动态」卡片：3 个知识点、16 道题
  await page.goto('');
  await expect(page.locator('a[data-module="optimization"]')).toContainText('3 个知识点 · 16 题');
});
```

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/lion-sign-descent.spec.ts`
Expected：`130 page(s) built`；`12 failed`（6 个测试 × 2 个项目，页面还不存在；四个用到图的测试要等到 `test.slow()` 的 90 秒超时，一共约 3 分钟）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/optimization/lion-sign-descent.mdx`（`updated` 换成实施当天）：

````markdown
---
title: Lion 与符号更新：signSGD、Lion 与最速下降的范数视角
module: optimization
order: 3
summary: Adam 每步在每个坐标上大约走学习率那么远；只取梯度的符号，每个坐标就正好走这么远，这是 signSGD，先做动量再取符号是 Signum。Lion 是程序搜索找到的优化器，把当前梯度和动量按 β₁ 插值后取符号，动量按 β₂ 更新，只存一份动量，再加上和 AdamW 一样乘学习率的解耦衰减。符号更新是 ℓ∞ 范数下的最速下降，和梯度内积最大的单位方向是 sign(g)，下降量是 ‖g‖₁；Lion 的一步每个坐标都是 ±η，范数比 AdamW 的大，学习率要相应调小、weight decay 调大。
keyPoints:
  - 'Lion 的一步（2302.06675 v4 附录 A 的算法 2）：$c_t = \beta_1 m_{t-1} + (1-\beta_1) g_t$，$\theta_t = \theta_{t-1} - \eta_t(\operatorname{sign}(c_t) + \lambda\theta_{t-1})$，$m_t = \beta_2 m_{t-1} + (1-\beta_2) g_t$，默认 $\beta_1 = 0.9$、$\beta_2 = 0.99$（图 1 的说明）。$\beta_1$ 管这一步用多少当前梯度，$\beta_2$ 管动量记多久；只存一份动量，不算衰减时每个坐标走 $\pm\eta_t$ 或者不动，§3.1 说偏差修正不改变方向、不需要。'
  - '从 AdamW 换过来（2302.06675 v4 §5）：论文的经验是 Lion 合适的学习率通常是 AdamW 的 1/10 到 1/3（v1 写的是 1/10、有时 1/3 更好），初值、峰值和终值按同一个比例改；有效的衰减是 $\eta\lambda$，所以 $\lambda$ 要取 AdamW 的 3 到 10 倍来保持差不多的强度。§5 的三个例子两边的 $\eta\lambda$ 都相等，比如 `ViT-B/16` 上 Lion 用 $10^{-4}$、10，AdamW 用 $10^{-3}$、1。'
  - '最速下降（2409.20325 v2 命题 1、2）：在二次模型 $g^\top\Delta\theta + \tfrac{h}{2}\lVert\Delta\theta\rVert^2$ 下，最优的一步是 $-(\lVert g\rVert_\dagger/h)\arg\max_{\lVert u\rVert=1} g^\top u$，步长是对偶范数除以锐度 $h$（论文记作 $\lambda$），方向是单位球上和 $g$ 内积最大的方向。$\ell_2$ 下是 $-g/h$，$\ell_\infty$ 下是 $-(\lVert g\rVert_1/h)\operatorname{sign}(g)$，$\ell_\infty$ 的对偶范数是 $\ell_1$。Adam 的 $\beta_1$、$\beta_2$、$\epsilon$ 都取 0 时就是 signSGD（1802.04434 v3 §2）。'
  - '约束的解释（2310.05898 v7）：带解耦 weight decay $\lambda$ 的 Lion 是在 $\lVert\theta\rVert_\infty \le 1/\lambda$ 的约束下最小化 loss，框的大小只由 $\lambda$ 决定。结论有条件：连续时间的分析要求步长和动量系数满足一个不等式，离散时间的定理另有光滑性的假设；过程分两段，先进到框里，再在框里下降。'
  - '效果和局限：2302.06675 v4 的摘要说 `ViT` 在 `ImageNet` 上的准确率最多高 2 个百分点，扩散模型的训练算力最多降为 1/2.3；§6 说数据大而干净的任务上和 AdamW 差不多，batch 小于 64 时可能不比 AdamW 好。2509.02046 v3 在 0.1B 到 1.2B 的语言模型上调好各自的超参以后，Lion 和 AdamW 很接近（差距最多 5%），模型越大落后得越多，它最优的 weight decay 约 0.6，AdamW 约 0.1。'
stats:
  - { value: "3–10", label: "2302.06675 v4 §5 的经验：AdamW 的学习率是 Lion 的这么多倍，Lion 的 weight decay 是 AdamW 的这么多倍" }
  - { value: "4096", label: "ViT-B/16 在 ImageNet 上 Lion 最优的 batch 大小，AdamW 是 256（2302.06675 v4 §4.6）" }
  - { value: "0.6", label: "2509.02046 v3 的扫描里 Lion 最优的 weight decay，AdamW 约 0.1" }
questions:
  - id: lion-what
    type: 概念
    q: Lion 的一步怎样写？和 AdamW 比，它的状态、每个坐标的更新大小和两个 $\beta$ 各有什么不同？它在什么情况下占不到便宜？
    a: |
      - **更新式。** 2302.06675 v4 附录 A 的算法 2 先算 $c_t = \beta_1 m_{t-1} + (1-\beta_1)g_t$，参数走 $\theta_t = \theta_{t-1} - \eta_t(\operatorname{sign}(c_t) + \lambda\theta_{t-1})$，最后更新动量 $m_t = \beta_2 m_{t-1} + (1-\beta_2) g_t$，两处用的是同一个 $g_t$。默认 $\beta_1 = 0.9$、$\beta_2 = 0.99$（图 1 的说明），§4.4 的语言任务上调成 0.95、0.98。它是程序搜索找到、再化简出来的（§3.1），论文说偏差修正不改变方向，所以不需要。
      - **和 AdamW 的不同。** 状态上，Lion 只存一份动量，AdamW 存 $m_t$、$v_t$ 两份，摘要说它因此比 Adam 更节约显存。大小上，$\operatorname{sign}$ 给的是 $\pm1$，不算衰减时每个坐标正好走 $\eta_t$（$c_t$ 是 0 的坐标不动）；AdamW 的 $\hat m_t/(\sqrt{\hat v_t}+\epsilon)$ 随坐标变，§5 说 Lion 的更新范数比别的优化器大。两个 $\beta$ 分工不同，动量按 $\beta_2 = 0.99$ 记很长的历史，这一步却给当前梯度 $1-\beta_1 = 0.1$ 的权重；§3.2 说这是在动量里记住约 10 倍长的历史、在更新里给当前梯度更大权重之间的平衡。
      - **两个特例。** $\beta_1 = 0$ 时只看当前梯度，就是 1802.04434 的 signSGD（算法 1）；$\beta_1 = \beta_2$ 时 $c_t$ 就是新的动量，是同一篇的 Signum（算法 2，动量取符号）。那篇论文在 `ImageNet` 的 `ResNet-50` 上看到 Signum 和 Adam 的表现很接近，两者的测试准确率都比 SGD 低约 2 个百分点。本页的测试核对了这两个特例。
      - **什么时候占不到便宜。** 2302.06675 v4 §6 说，`ResNet` 上 Lion、AdamW 和带动量的 SGD 差别很小，强数据增强时优势变小；数据大而干净的几个任务上和 AdamW 差不多（`Imagen` 的文生图基础模型、内部大数据集上自回归语言模型的困惑度、`C4` 上的掩码语言模型）；batch 小于 64 时可能不比 AdamW 好。§4.6 里 `ViT-B/16` 在 `ImageNet` 上 AdamW 最优的 batch 是 256、Lion 是 4096，batch 到 32K 时 Lion 的准确率高 2.5 个百分点（77.9% 对 75.4%）。2509.02046 v3 在 0.1B 到 1.2B 的语言模型上把各个优化器的超参都调好以后，Lion 和 AdamW 很接近（差距最多 5%，有时还更好），模型越大落后得越多。2602.07425 v2 在一种广义的重尾噪声假设下给出 signSGD 和 Lion 的收敛率（上界），它在 124M 的 `GPT2`（token 数约是 `Chinchilla` 最优的 1 倍）上的实验里，Lion 相对 AdamW 的加速是 1.07 倍，`Muon` 是 1.32 倍。
      - **追问：按坐标取符号依赖坐标基，这会有什么后果？** 2026 年的 2608.05136（1 位作者，只看了摘要）：摘要说，梯度下降对旋转是等变的，把分解的模型 $W = UV^\top$ 的两个因子同时乘上一个正交阵，loss 不变、解跟着旋转，Adam 却不是。摘要说，只用当前梯度、又尊重旋转对称的算法等于一个只依赖梯度 Gram 矩阵的左预条件，由此得到一个按范数的检验，`Muon` 的谱范数通过，Adam 的 $\ell_\infty$ 范数不通过。摘要说，在 Transformer 和 LoRA adapter 里，Adam 从第一步起就区分两个旋转等价的模型，学到秩更高的 attention 更新。摘要没有提 Lion；Lion 也按坐标取符号，但它用了动量，是否同样通不过这个检验，摘要没有说。
  - id: lion-steepest
    type: 概念
    q: 为什么说 $\operatorname{sign}(g)$ 是 $\ell_\infty$ 范数下的最速下降？Adam 在什么情况下就是 signSGD，Lion 的一步又对应哪个锐度？
    a: |
      - **最速下降。** 2409.20325 v2 的最速下降是在 loss 的局部二次模型 $L(\theta) + g^\top\Delta\theta + \tfrac{h}{2}\lVert\Delta\theta\rVert^2$ 下选 $\Delta\theta$，范数和锐度 $h$ 事先选定（论文把锐度记作 $\lambda$，本页的 $\lambda$ 是 weight decay）。命题 1（式 (1)）说最优的一步是 $-(\lVert g\rVert_\dagger/h)\arg\max_{\lVert u\rVert=1} g^\top u$，步长是对偶范数除以锐度，方向是单位球上和 $g$ 内积最大的方向。思路是写 $\Delta\theta = -s\,u$、$\lVert u\rVert = 1$，目标变成 $-s\,g^\top u + \tfrac{h}{2}s^2$，先对 $u$ 取最大的 $g^\top u = \lVert g\rVert_\dagger$，再对 $s$ 求最小，$s = \lVert g\rVert_\dagger/h$，最小值 $-\lVert g\rVert_\dagger^2/(2h)$（证明在论文的附录 B）。
      - **两种范数。** $\ell_2$ 下 $u = g/\lVert g\rVert_2$，对偶范数是 $\lVert g\rVert_2$，一步是 $-g/h$，就是学习率 $1/h$ 的梯度下降。$\ell_\infty$ 的单位球上 $\lvert u_i\rvert \le 1$，$g^\top u = \sum_i g_i u_i$ 每一项都取 $u_i = \operatorname{sign}(g_i)$ 时最大，最大值是 $\lVert g\rVert_1$，一步是 $-(\lVert g\rVert_1/h)\operatorname{sign}(g)$（命题 2、式 (8)），所以 $\ell_\infty$ 的对偶范数是 $\ell_1$。某个 $g_i = 0$ 时 $u_i$ 取 $[-1, 1]$ 里的哪个都一样，$\operatorname{sign}$ 取 0。
      - **Adam 什么时候是 signSGD。** $\beta_1 = \beta_2 = 0$、$\epsilon = 0$ 时 $\hat m_t = g_t$、$\hat v_t = g_t^2$，一步是 $\eta\, g_t/\lvert g_t\rvert = \eta\operatorname{sign}(g_t)$。1802.04434 v3 §2 就这样说（两个移动平均的时间尺度取到 0），2409.20325 v2 的第一个故事也说，关掉指数移动平均，Adam 就是符号梯度下降，也就是 $\ell_\infty$ 下的最速下降。$\epsilon$ 不是 0 时梯度小的坐标走得比 $\eta$ 短，见「SGD、动量与 Adam：偏差修正、ε 与 β₂」那一页。
      - **Lion 对应的锐度。** Lion 每步沿 $-\operatorname{sign}(c_t)$ 走，方向是 $c_t$ 在 $\ell_\infty$ 下的最速下降方向，步长却固定是 $\eta_t$，不是 $\lVert c_t\rVert_1/h$。所以不算衰减时，Lion 的一步等于锐度取 $h = \lVert c_t\rVert_1/\eta_t$ 时 $c_t$ 的 $\ell_\infty$ 最速下降，锐度跟着 $c_t$ 变（本页的测试核对了）。这是本页的读法，不是那两篇论文的说法。
      - **追问：两个 $\beta$ 不是 0 时，Adam 和符号更新还有什么关系？** 2026 年的 2609.35392（7 位作者，只看了摘要）：摘要说，它研究两个衰减系数相等（$\beta_1 = \beta_2$）的 Adam，自适应的动态可以用一个变换后的比值表示，这个比值在任务、模型规模和训练阶段之间有稳定的重尾分布。摘要说，Adam 由此化成被这个比值调制的符号动量，把比值换成常数就得到 Signum 这个极限，还给出在两者之间迁移学习率的一条简单规则。摘要说，在它的实验里一个固定的 4 bit 码本不加额外的缩放就够存这个状态，效果可以和全精度的 Adam 相比。摘要说的是两个 $\beta$ 相等的 Adam，`torch` 默认的 0.9 和 0.999 不相等。
  - id: lion-calc
    type: 计算
    q: AdamW 用 $\eta = 3\times10^{-4}$、$\lambda = 0.1$，换成 Lion 时学习率和 weight decay 怎样取？换算前后每步的衰减、时间尺度和 $\ell_\infty$ 的框各是多少？一行 $n = 4096$ 个数的权重，Lion 一步的 $\ell_2$ 范数是多少？
    a: |
      - **论文的建议。** 2302.06675 v4 §5 说，按他们的经验，Lion 合适的学习率通常是 AdamW 的 1/10 到 1/3，学习率的初值、峰值和终值按同一个比例改，调度和裁剪不动；有效的衰减是 $\eta\lambda$，所以 Lion 的 $\lambda$ 要取 AdamW 的 3 到 10 倍来保持差不多的强度。这是经验，不是定理；v1 写的是 1/10（有时 1/3 更好）。
      - **换算。** 学习率取 $10^{-4}$（AdamW 的 1/3）到 $3\times10^{-5}$（1/10），weight decay 相应取 0.3 到 1，$\eta\lambda$ 都是 $3\times10^{-5}$，和 AdamW 一样，每步把权重乘上 $1 - 3\times10^{-5}$，时间尺度 $1/(\eta\lambda)$ 是 33333 步（本页算的）。§5 的三个例子也是这样：`ViT-B/16` 上 Lion 用 $10^{-4}$、10，AdamW 用 $10^{-3}$、1；扩散模型 $3\times10^{-5}$、0.1 对 $3\times10^{-4}$、0.01；7.5B 的语言模型 $10^{-4}$、0.01 对 `Adafactor` 的 $10^{-3}$、0.001。三组两边的 $\eta\lambda$ 都相等，AdamW 的学习率都是 Lion 的 10 倍。
      - **框。** 按 2310.05898 的读法，Lion 的权重最后停在 $\lVert\theta\rVert_\infty \le 1/\lambda$ 里，$\lambda$ 换成 0.3 时框是 3.33，换成 1 时是 1（本页算的）。$\eta\lambda$ 不变，框却跟着 $\lambda$ 变。道理是 $\lvert\theta_i\rvert = 1/\lambda$ 时衰减 $\eta\lambda\lvert\theta_i\rvert$ 正好等于符号的一步 $\eta$，再往外衰减就比符号的一步大，把 $\lvert\theta_i\rvert$ 拉回来（本页推的）。
      - **一步的大小。** 不算衰减、$c_t$ 没有 0 时，Lion 每个坐标都走 $\eta$，一行 $n$ 个数的 $\ell_2$ 范数是 $\eta\sqrt n$。$n = 4096$、$\eta = 10^{-4}$ 时是 $6.4\times10^{-3}$，$\eta = 3\times10^{-5}$ 时是 $1.92\times10^{-3}$（本页算的）。AdamW 每个坐标的 $\lvert\hat m_t\rvert/(\sqrt{\hat v_t}+\epsilon)$ 一般小于 1，梯度有噪声、方向来回变时 $\hat m_t$ 比 $\sqrt{\hat v_t}$ 小，同样的学习率下一步的范数比 Lion 的小；论文要小的学习率，说的就是这个原因（§3.2、§5）。
      - **最优值不一定照搬。** 2509.02046 v3 的扫描里 Lion 最优的 weight decay 约 0.6，AdamW 约 0.1（图 1 右上），那篇论文借此说明一个优化器的最优超参放到另一个上可能不是最优的。
  - id: lion-compare
    type: 对比
    q: 对照本页「图示」一节，同一个梯度在 $\ell_2$ 和 $\ell_\infty$ 范数下，最速下降的方向、对偶范数和一步的长度各有什么不同？为什么 $\ell_\infty$ 下的一步更长？
    a: |
      - **$\ell_2$。** 方向 $u = g/\lVert g\rVert_2$，和 $g$ 同向；对偶范数是 $\lVert g\rVert_2$；一步是 $-g/h$，长度 $\lVert g\rVert_2/h$。
      - **$\ell_\infty$。** 方向 $u = \operatorname{sign}(g)$，是单位正方形（$n$ 维时是立方体）的一个顶点，一般和 $g$ 有夹角；对偶范数是 $\lVert g\rVert_1$，在 $\lVert g\rVert_2$ 和 $\sqrt k\,\lVert g\rVert_2$ 之间，$k$ 是 $g$ 不为 0 的坐标数；一步是 $-(\lVert g\rVert_1/h)\operatorname{sign}(g)$，$\ell_2$ 长度是 $\lVert g\rVert_1\sqrt k/h$。所以它的 $\ell_2$ 长度是 $\ell_2$ 那一步的 $\sqrt k$ 到 $k$ 倍，各坐标一样大时是 $k$ 倍（本页推的）。
      - **在图上看。** 默认在 30°、$\ell_2$ 一档，方向是 (0.87, 0.50)，和梯度的夹角 0°，对偶范数 1.00，一步的长度 1.00。切到 $\ell_\infty$，方向变成 (1.00, 1.00)，长度 1.41，和梯度的夹角 15°，对偶范数 1.37，一步的长度 1.93。拖到 45°，夹角 0°，对偶范数 1.41，一步的长度 2.00，是 $\ell_2$ 一档的 2 倍；拖到 15°，夹角 30°，对偶范数 1.22，长度 1.73；拖到 0°，梯度的第二个坐标是 0，sign 取 0，方向是 (1.00, 0.00)，读数和 $\ell_2$ 一档一样，是 1.00 和 0°。右边 $\ell_2$ 的曲线平在 1，$\ell_\infty$ 的是 $\cos\varphi + \sin\varphi$，45° 时最高，是 $\sqrt2$。这些都是 $h = 1$、梯度的 $\ell_2$ 长度为 1 的示意。
      - **和 Lion 的关系。** Lion 的方向就是 $\ell_\infty$ 这一档的 $-\operatorname{sign}$，步长却固定是 $\eta$，每个坐标都走 $\eta$，一行 $n$ 个数的 $\ell_2$ 范数是 $\eta\sqrt n$，和梯度本身的大小无关。学习率要比 AdamW 的小，原因就在这里，见本页「面试追问」一节里讲从 AdamW 换算学习率的那道题。
  - id: lion-code
    type: 手撕
    q: 手撕：Lion 的一步和按范数（$\ell_2$、$\ell_\infty$）的最速下降；`torch` 没有 Lion，怎样验证？
    a: |
      - **代码。**

        ```python
        import numpy as np

        def lion_step(theta, g, m, lr, beta1=0.9, beta2=0.99, weight_decay=0.0):
            c = beta1 * m + (1 - beta1) * g
            update = np.sign(c)
            m = beta2 * m + (1 - beta2) * g
            return theta - lr * (update + weight_decay * theta), m

        def steepest_step(g, norm, sharpness=1.0):
            if norm == 'l2':
                n2 = np.linalg.norm(g)
                u = g / n2 if n2 > 0 else 0 * g
            else:
                u = np.sign(g)
            return -(g @ u / sharpness) * u
        ```

      - **要点。** 先用旧的动量插值、取符号，再更新动量，两个 $\beta$ 不能对调；$\operatorname{sign}(0) = 0$，那个坐标这一步只剩衰减；衰减和 AdamW 一样乘学习率，写在括号里（2302.06675 v4 的算法 2 和 Program 1）。最速下降先求方向 $u$，再乘上对偶范数 $g^\top u$、除以锐度；$\ell_\infty$ 的方向是 $\operatorname{sign}(g)$，不能再除以它的 $\ell_2$ 范数，否则步长差一个 $\sqrt k$。
      - **怎样验证。** `torch` 2.12.0 和 2.15.0 都没有 Lion，测试照论文的式子和性质写：和逐行照抄的算法 2、Program 1 走 20 步一样；$\beta_1 = 0$ 时是 signSGD，$\beta_1 = \beta_2$ 时是 Signum；不带衰减时每个坐标正好走 $\eta$；梯度一直为 0 时权重是 $(1-\eta\lambda)^t\theta_0$；最速下降的一步在随机的候选里让二次模型最低，$\ell_\infty$ 的对偶范数等于枚举立方体的 $2^d$ 个顶点得到的最大值。
papers:
  - { title: "signSGD: Compressed Optimisation for Non-Convex Problems", arxiv: "1802.04434", year: 2018 }
  - { title: "Symbolic Discovery of Optimization Algorithms", arxiv: "2302.06675", year: 2023 }
  - { title: "Lion Secretly Solves Constrained Optimization: As Lyapunov Predicts", arxiv: "2310.05898", year: 2023 }
  - { title: "Old Optimizer, New Norm: An Anthology", arxiv: "2409.20325", year: 2024 }
  - { title: "Fantastic Pretraining Optimizers and Where to Find Them", arxiv: "2509.02046", year: 2025 }
  - { title: "Sign-Based Optimizers Are Effective Under Heavy-Tailed Noise", arxiv: "2602.07425", year: 2026 }
  - { title: "The Loss Does Not See the Basis, but Adam Does", arxiv: "2608.05136", year: 2026 }
  - { title: "The Hidden Ratio in Adam: Stable Structure, Compression, and Sign Dynamics", arxiv: "2609.35392", year: 2026 }
related: [sgd-momentum-adam, adamw-weight-decay]
reviewed: false
updated: 2026-12-21
---

import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import SteepestExplorer from '@/components/viz/SteepestExplorer';

## 直觉

Adam 给每个坐标除以它自己梯度大小的平均，每步在每个坐标上大约走 $\eta$。把这件事做到底，就只看梯度的符号，每个坐标正好走 $\eta$，这是 signSGD；先做动量、再取符号，是 Signum。<mark>Lion 是程序搜索找到的优化器：先把当前梯度和动量按 $\beta_1$ 插值、取符号，每个坐标走 $\pm\eta$，再按 $\beta_2$ 更新动量；它只存一份动量，衰减和 AdamW 一样乘学习率。</mark>每个坐标都走满 $\eta$，Lion 一步的范数比 AdamW 的大，学习率要调小，weight decay 相应调大。

符号更新也是一种最速下降。在 loss 的二次模型里选一步，范数用 $\ell_2$ 时最陡的方向是负梯度，用 $\ell_\infty$ 时是 $-\operatorname{sign}(g)$，下降量是 $\lVert g\rVert_1$。范数选得不同，「最陡」的方向就不同；按坐标取符号的方法因此依赖坐标基，把参数空间转一个角度，它走的方向不会跟着转。

Adam 的更新式、梯度不变且比 $\epsilon$ 大得多时它接近符号更新，见「SGD、动量与 Adam：偏差修正、ε 与 β₂」那一页。weight decay 乘学习率时每步的衰减和时间尺度，见「AdamW 与 weight decay：解耦、时间尺度与平衡范数」那一页。用 LionW 做 LoRA 和全量微调时最好的学习率差多少，见「LoRA：低秩更新、α/r 与合并回去」那一页。

## 图示

<SteepestExplorer client:visible />

左边是二维的梯度 $g = (\cos\varphi, \sin\varphi)$（$\ell_2$ 长度是 1），圆是 $\ell_2$ 的单位球，正方形是 $\ell_\infty$ 的。实线是当前范数下单位球上和 $g$ 内积最大的方向 $u$，虚线是另一个范数的，末端带圆点的线是锐度 $h = 1$ 时最速下降的一步 $\Delta\theta = -(g^\top u/h)\,u$。右边是 $\varphi$ 从 0° 到 90° 时的对偶范数 $g^\top u$，$\ell_2$ 平在 1，$\ell_\infty$ 是 $\cos\varphi + \sin\varphi$。默认 $\varphi = 30°$、$\ell_2$，$u$ 和 $g$ 重合，一步的长度 1.00。切到 $\ell_\infty$，$u$ 跳到正方形的角 (1.00, 1.00)，和 $g$ 差 15°，一步的长度变成 1.93；拖到 45°，长度 2.00；拖到 0° 或 90°，$g$ 有一个坐标是 0，$u$ 落在正方形一条边的中点，和 $\ell_2$ 一样。

<Callout type="warn">

图是示意：二维、梯度的 $\ell_2$ 长度固定为 1、锐度 $h = 1$，不是在真实模型上测的。真实网络有成千上万个坐标，$\ell_\infty$ 那一步的 $\ell_2$ 长度可以是 $\ell_2$ 那一步的很多倍（各坐标一样大时是坐标数那么多倍）。Lion 也不用 $\lVert c_t\rVert_1/h$ 当步长，而是固定走 $\eta$。

</Callout>

## 推导

**记号。** $\theta$ 是参数，$\theta_i$ 是它的第 $i$ 个坐标，$\theta_0$ 是初始化，$L$ 是 loss。$g_t$ 是第 $t$ 步的梯度（不标步数时写 $g$，$g_i$ 是它的第 $i$ 个坐标），$\eta$ 是学习率（第 $t$ 步是 $\eta_t$），$\lambda$ 是 weight decay 的系数。Lion 的 $m_t$ 是动量，也是它唯一的状态，$c_t$ 是取符号之前的插值，$\beta_1$ 管插值，$\beta_2$ 管动量；Adam 的 $m_t$、$v_t$、$\hat m_t$、$\hat v_t$、$\epsilon$ 和「SGD、动量与 Adam：偏差修正、ε 与 β₂」那一页一样。$\operatorname{sign}$ 按坐标取符号，$\operatorname{sign}(0) = 0$。$\Delta\theta$ 是一步，$\Delta\theta^\star$ 是最优的一步，$h$ 是锐度（2409.20325 记作 $\lambda$），$\lVert\cdot\rVert$ 是一个范数，$\lVert\cdot\rVert_\dagger$ 是它的对偶范数，$\lVert\cdot\rVert_1$、$\lVert\cdot\rVert_2$、$\lVert\cdot\rVert_\infty$ 是 $\ell_1$、$\ell_2$、$\ell_\infty$ 范数。$u$ 是单位球上的方向，$s$ 是步长，$n$ 是坐标数，$k$ 是不为 0 的坐标数。图里的 $\varphi$ 是梯度的方向角。

**Lion 的一步。** 2302.06675 v4 附录 A 的算法 2：

$$
\begin{aligned}
c_t &= \beta_1 m_{t-1} + (1-\beta_1)\, g_t \\
\theta_t &= \theta_{t-1} - \eta_t\big(\operatorname{sign}(c_t) + \lambda\,\theta_{t-1}\big) \\
m_t &= \beta_2 m_{t-1} + (1-\beta_2)\, g_t
\end{aligned}
$$

$\beta_1 = 0$ 时 $c_t = g_t$，是 signSGD；$\beta_1 = \beta_2$ 时 $c_t = m_t$，是 Signum（1802.04434 的算法 1、2）。不算衰减时每个坐标走 $\eta_t$ 或者不动，一步的 $\ell_2$ 范数是 $\eta_t\sqrt k$。

**最速下降。** 2409.20325 v2 的命题 1：

$$
\begin{aligned}
\Delta\theta^\star &= \arg\min_{\Delta\theta}\ g^\top\Delta\theta + \tfrac{h}{2}\lVert\Delta\theta\rVert^2 \\
&= -\frac{\lVert g\rVert_\dagger}{h}\ \arg\max_{\lVert u\rVert = 1} g^\top u
\end{aligned}
$$

写 $\Delta\theta = -s\,u$、$\lVert u\rVert = 1$、$s \ge 0$，目标是 $-s\,g^\top u + \tfrac{h}{2}s^2$。对 $u$ 取最大是 $\lVert g\rVert_\dagger$（对偶范数的定义），再对 $s$ 求最小，$s = \lVert g\rVert_\dagger/h$，最小值是 $-\lVert g\rVert_\dagger^2/(2h)$。两种范数下：

$$
\begin{aligned}
\lVert u\rVert_2 = 1 &:\quad \Delta\theta^\star = -g/h \\
\lVert u\rVert_\infty = 1 &:\quad \Delta\theta^\star = -(\lVert g\rVert_1/h)\operatorname{sign}(g)
\end{aligned}
$$

$\ell_\infty$ 的单位球上 $\lvert u_i\rvert \le 1$，$g^\top u = \sum_i g_i u_i$ 每一项都取 $u_i = \operatorname{sign}(g_i)$ 时最大，最大值 $\sum_i \lvert g_i\rvert = \lVert g\rVert_1$（命题 2）。$\lVert g\rVert_2 \le \lVert g\rVert_1 \le \sqrt k\,\lVert g\rVert_2$，所以 $\ell_\infty$ 这一步的 $\ell_2$ 长度 $\lVert g\rVert_1\sqrt k/h$ 是 $\ell_2$ 那一步的 $\sqrt k$ 到 $k$ 倍。Adam 的 $\beta_1 = \beta_2 = 0$、$\epsilon = 0$ 时一步是 $\eta\, g/\lvert g\rvert = \eta\operatorname{sign}(g)$，方向和 $\ell_\infty$ 的一样，步长固定是 $\eta$。Lion 不算衰减的一步是 $h = \lVert c_t\rVert_1/\eta_t$ 时 $c_t$ 的 $\ell_\infty$ 最速下降。

**约束。** $\lvert\theta_i\rvert > 1/\lambda$ 时 $\lvert\lambda\theta_i\rvert > 1$，括号里的 $\operatorname{sign}(c_{t,i}) + \lambda\theta_i$ 和 $\theta_i$ 同号，这一步把 $\lvert\theta_i\rvert$ 往回拉（学习率小的时候）。2310.05898 v7 证明的是更强的结论，Lion 在 $\lVert\theta\rVert_\infty \le 1/\lambda$ 的约束下最小化 $L$，前提是连续时间的分析里步长和动量系数满足一个不等式，离散时间另有光滑性的假设。

## 手撕

NumPy，本页的手撕题。`lion_step` 是 Lion 的一步（2302.06675 v4 的算法 2），返回新的参数和动量；`steepest_step` 是锐度为 $h$ 时 `'l2'` 或 `'linf'` 范数下的最速下降（2409.20325 v2 的命题 1、2）。守卫用到文件开头的 `_check_lr`、`_check_betas`、`_check_wd`、`_check_norm`、`_check_sharpness`（学习率和锐度是正的有限数，$\beta_1$、$\beta_2$ 在 $[0, 1)$ 里，weight decay 是非负的有限数，范数只能是 `'l2'` 或 `'linf'`），报错的话和图的 `src/lib/steepest.ts` 一样，只用 `numpy` 和 `math`。`torch` 2.12.0 和 2.15.0 都没有 Lion，测试按论文的式子和性质核对。

<AnnotatedCode src="optimization/lion.py" region="main" />

测试（`solutions/optimization/test_lion.py`）核对：和逐行照抄的 2302.06675 v4 算法 2、Program 1 走 20 步一样（固定种子的梯度，五组学习率、$\beta_1$、$\beta_2$、$\lambda$，含默认的 0.9、0.99，§4.4 的 0.95、0.98 和两个 $\beta$ 都是 0），默认值也对；两个 $\beta$ 对调以后第 1 步一样、之后分开，动量正好是 $\beta_2$ 的指数移动平均，一步里取的是插值的符号，不是新动量的符号；不带衰减时每个坐标正好走 $\eta$，$\operatorname{sign}(0)$ 的坐标只剩衰减，梯度一直为 0 时权重是 $(1-\eta\lambda)^t\theta_0$，§5 的 `ViT` 例子两边每步的衰减一样，不改调用者的数组；$\beta_1 = 0$ 时是 signSGD、$\beta_1 = \beta_2$ 时是 Signum；Lion 的一步是 $h = \lVert c_t\rVert_1/\eta$ 时 $c_t$ 的 $\ell_\infty$ 最速下降；最速下降的闭式（锐度取 1、2、0.5），零梯度和空的梯度；二维、三维和六维里最优的一步让二次模型最低、最小值是 $-\lVert g\rVert_\dagger^2/(2h)$（和固定种子的 3000 个随机候选比），$\ell_\infty$ 的对偶范数等于 1 到 8 维立方体顶点里最大的内积；带衰减的 Lion 在一个二次函数上停在 2310.05898 的框边上，不带衰减时走到最小点；守卫的两侧（报错里的数照 TypeScript 的 `String` 打印）；图的孪生函数的守卫和 `src/lib/steepest.ts` 一样，开关接受 1.0；图里每个角度、两种范数的读数和 `src/lib/steepest.ts` 逐个对上，没有读数挨着四舍五入的中点。
````

页面里有几处是本页自己算或推的，不挂到论文上：计算题里换算前后每步的衰减 $3\times10^{-5}$ 和 33333 步、$\lambda$ 取 0.3 和 1 时的框 3.33 和 1、$n = 4096$ 时一步的 $\ell_2$ 范数 $6.4\times10^{-3}$ 和 $1.92\times10^{-3}$（页面写了「本页算的」，`test_the_numbers_of_the_calc_answer_from_adamw_to_lion` 逐个算过）；框的道理（$\lvert\theta_i\rvert = 1/\lambda$ 时衰减正好抵掉符号的一步）和 $\ell_\infty$ 那一步的 $\ell_2$ 长度是 $\ell_2$ 那一步的 $\sqrt k$ 到 $k$ 倍（页面写了「本页推的」，后者 pytest 在 $k = 1, 2, 5$ 上查了两端）；Lion 是 $h = \lVert c_t\rVert_1/\eta$ 时 $c_t$ 的 $\ell_\infty$ 最速下降（页面写了「这是本页的读法，不是那两篇论文的说法」）。2302.06675 v4 §5 的「3–10x smaller」写成「是 AdamW 的 1/10 到 1/3」，$\lambda$ 写成「是 AdamW 的 3 到 10 倍」：「小 3–10 倍」「大 3–10 倍」有歧义（`batch1-conventions.md` 的「乘上 x」一条和 6a 的「少 2.4 倍」）。本页把 2409.20325 的锐度 $\lambda$ 写成 $h$、单位球上的方向 $t$ 写成 $u$，图里的角写 $\varphi$，「记号」一段说了。lora 的 `related` 已有 5 个（前沿文件 D 节说不加），本页只在「直觉」里单向指过去，`related` 里没有它。

- [ ] **Step 9: sgd-momentum-adam、adamw-weight-decay、README**

先建页面再改两页的 `related`：`related` 要指向已有的页面，而且必须双向，构建才过。

`src/content/topics/optimization/sgd-momentum-adam.mdx`，「直觉」最后一段的末尾（Task 4 加的句子后面）：

原文：

```markdown
Adam 怎样加 weight decay，见「AdamW 与 weight decay：解耦、时间尺度与平衡范数」那一页。
```

改成：

```markdown
Adam 怎样加 weight decay，见「AdamW 与 weight decay：解耦、时间尺度与平衡范数」那一页。只看梯度符号的 signSGD 和 Lion，见「Lion 与符号更新：signSGD、Lion 与最速下降的范数视角」那一页。
```

`src/content/topics/optimization/sgd-momentum-adam.mdx`，frontmatter 的 `related`（Task 4 改过）：

原文：

```yaml
related: [training-stability, mlp-backprop, adamw-weight-decay]
```

改成：

```yaml
related: [training-stability, mlp-backprop, adamw-weight-decay, lion-sign-descent]
```

`tests/e2e/sgd-momentum-adam.spec.ts`，最后一个测试里 `related` 的断言（Task 4 改过）：

原文：

```ts
  expect(related).toEqual(['training-stability', 'mlp-backprop', 'adamw-weight-decay']);
```

改成：

```ts
  expect(related).toEqual(['training-stability', 'mlp-backprop', 'adamw-weight-decay', 'lion-sign-descent']);
```

`src/content/topics/optimization/adamw-weight-decay.mdx`，「直觉」第二段的末尾（Task 4 写的）：

原文：

```markdown
数据有限时 weight decay 取多大，见「数据受限的 scaling：重复的 token 值多少」那一页。
```

改成：

```markdown
数据有限时 weight decay 取多大，见「数据受限的 scaling：重复的 token 值多少」那一页。换成 Lion 时学习率和 weight decay 怎样换算，见「Lion 与符号更新：signSGD、Lion 与最速下降的范数视角」那一页。
```

`src/content/topics/optimization/adamw-weight-decay.mdx`，frontmatter 的 `related`（Task 4 写的）：

原文：

```yaml
related: [sgd-momentum-adam]
```

改成：

```yaml
related: [sgd-momentum-adam, lion-sign-descent]
```

`tests/e2e/adamw-weight-decay.spec.ts`，最后一个测试里 `related` 的断言（Task 4 写的）：

原文：

```ts
  expect(related).toEqual(['sgd-momentum-adam']);
```

改成：

```ts
  expect(related).toEqual(['sgd-momentum-adam', 'lion-sign-descent']);
```

`README.md`，「联动高亮」那一条里 absolute-position 的 key 前面（Task 4 在它前面加了 adamw-weight-decay 的 key）：

原文：

```markdown
；absolute-position 的 `pe`
```

改成：

```markdown
；lion-sign-descent 的 `dir`（左边当前范数的方向 u 和第一行读数，对 `lion.py` 里 `steepest_step` 求 u 的一行）、`dual`（右边当前范数的曲线和圆点、第二行读数，对求对偶范数 gᵀu 的一行）、`step`（左边的一步 Δθ 和第三行读数，对 `steepest_step` 的 return）；absolute-position 的 `pe`
```

`README.md`，手撕代码清单里 `position-encoding/absolute_position.py` 那一条前面（Task 4 在它前面加了 `optimization/adamw.py`）：

原文：

```markdown
、`position-encoding/absolute_position.py`（NumPy
```

改成：

```markdown
、`optimization/lion.py`（NumPy，lion-sign-descent 的手撕题；Lion 的一步和锐度为 h 时 ℓ2 或 ℓ∞ 范数下的最速下降，图里的读数用 `figure_readouts` 算。`torch` 2.12.0 和 2.15.0 都没有 Lion，测试核对和逐行照抄的 2302.06675 v4 算法 2、Program 1 走 20 步一样（五组学习率、β₁、β₂、λ），默认的 β₁ = 0.9、β₂ = 0.99，两个 β 对调以后第 1 步一样、之后分开，动量是 β₂ 的指数移动平均，一步里取的是插值的符号，不带衰减时每个坐标正好走 η、sign(0) 的坐标只剩衰减，梯度为 0 时权重是 (1 − ηλ)ᵗθ₀，§5 的 ViT 例子两边每步的衰减一样，不改调用者的数组，β₁ = 0 时是 signSGD、β₁ = β₂ 时是 Signum，Lion 的一步是 h = ‖c‖₁/η 时的 ℓ∞ 最速下降，最速下降的闭式（锐度取 1、2、0.5）、k 个坐标不为 0 时 ℓ∞ 那一步的 ℓ2 长度是 ℓ2 那一步的 √k 到 k 倍、零梯度和空的梯度，最优的一步在固定种子的随机候选里让二次模型最低、最小值是 −‖g‖†²/(2h)（2409.20325 v2 命题 1、2），ℓ∞ 的对偶范数等于 1 到 8 维立方体顶点里最大的内积，带衰减的 Lion 在一个二次函数上停在 2310.05898 的框 ‖θ‖∞ ≤ 1/λ 的边上、不带衰减时走到最小点，计算题里的数（换算前后每步的衰减 3 × 10⁻⁵ 和 33333 步、§5 三个例子两边的 ηλ 相等而学习率差 10 倍、λ 取 0.3 和 1 时权重停在 3.33 和 1、n = 4096 时一步的 ℓ2 范数 6.4 × 10⁻³ 和 1.92 × 10⁻³），守卫的两侧（报错里的数照 TypeScript 的 `String` 打印），图的孪生函数的守卫和 `src/lib/steepest.ts` 一样、开关接受 1.0，图里每个角度和两种范数的读数和 `src/lib/steepest.ts` 一样、没有读数挨着四舍五入的中点）、`position-encoding/absolute_position.py`（NumPy
```

- [ ] **Step 10: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/lion-sign-descent.spec.ts tests/e2e/adamw-weight-decay.spec.ts tests/e2e/sgd-momentum-adam.spec.ts tests/e2e/slider-track.spec.ts tests/e2e/samples.spec.ts tests/e2e/home.spec.ts tests/e2e/module.spec.ts tests/e2e/smoke.spec.ts`
Expected：`131 page(s) built`；0 failed。

E2E 也要抓得住典型的错误。每次只做一处修改，`npm run build` 后跑 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/lion-sign-descent.spec.ts`，看到失败后恢复（先 `cp` 到 `.superpowers/sdd/14a-logs/bak/`，看完 `cp` 回来，再 `cmp`）；最后一条改完恢复以后再 `npm run build` 一次：

- `<SteepestPlot ai={a} norm={n} />` 改成 `<SteepestPlot ai={a} norm={1 - n} />`（`src/components/viz/SteepestExplorer.tsx`，图里的范数和开关相反）：`2 failed`
- `initial: ST_INIT.angle,` 改成 `initial: ST_INIT.angle + 1,`（`src/components/viz/SteepestExplorer.tsx`，方向的滑块从 45° 起）：`2 failed`
- `.viz-svg [data-hl-on] .stx__u, .viz-svg [data-hl-on] .stx__curve, .viz-svg [data-hl-on] .stx__stepline { stroke: var(--link-hl);` 改成 `.viz-svg [data-hl-on] .stx__u, .viz-svg [data-hl-on] .stx__curve, .viz-svg [data-hl-on] .stx__stepline { stroke: var(--accent);`（`src/styles/viz.css`，点亮时还是 accent）：`2 failed`
- `.viz-svg .stx__hitline, .viz-svg [data-hl-on] .stx__hitline { fill: none; stroke: transparent; stroke-width: 12px; pointer-events: stroke; }` 改成 `.viz-svg .stx__hitline, .viz-svg [data-hl-on] .stx__hitline { fill: none; stroke: transparent; stroke-width: 12px; pointer-events: none; }`（`src/styles/viz.css`，粗线不接指针）：`4 failed`
- `.stx__row-read[data-hl-on] { background:` 改成 `.stx__row-read[data-hl-off] { background:`（`src/styles/viz.css`，读数行点亮时没有底色）：`2 failed`
- `.viz-svg [data-hl-on] .stx__utip, .viz-svg [data-hl-on] .stx__dot, .viz-svg [data-hl-on] .stx__stepdot { fill: var(--link-hl);` 改成 `.viz-svg [data-hl-on] .stx__utip, .viz-svg [data-hl-on] .stx__dot, .viz-svg [data-hl-on] .stx__stepdot { fill: var(--text);`（`src/styles/viz.css`，圆点点亮时不变色）：`2 failed`
- `html[data-hl-active]:not(:has(.stx__step[data-hl-on])) .viz-svg .stx__pair--step { opacity: 0.25; }` 改成 ``（`src/styles/viz.css`，「一步」一对不变淡）：`4 failed`
- `html[data-hl-active]:not(:has(.stx__dir[data-hl-on], .stx__dual[data-hl-on])) .viz-svg .stx__pair--cur` 改成 `html[data-hl-active]:not(:has(.stx__dir[data-hl-on])) .viz-svg .stx__pair--cur`（`src/styles/viz.css`，点亮对偶范数一组时「当前范数」一对也变淡）：`4 failed`
- `.stx__u--other { stroke: var(--viz-muted); stroke-width: 1.5; stroke-dasharray: 4 3; }` 改成 `.stx__u--other { stroke: var(--viz-muted); stroke-width: 1.5; }`（`src/styles/viz.css`，另一个范数的方向画成实线）：`2 failed`
- `.stx__ball--on { stroke: var(--text); stroke-width: 1.5; }` 改成 `.stx__ball--on { stroke: var(--viz-muted); stroke-width: 1.5; }`（`src/styles/viz.css`，当前的单位球和另一个一样）：`2 failed`
- `  # @hl:dir` 改成 ``（`solutions/optimization/lion.py`，方向那一行没有 key）：`4 failed`
- `  LEGEND_Y: 187,` 改成 `  LEGEND_Y: 184,`（`src/lib/steepest.ts`，图例压住横轴的名字）：`1 failed`
- `一步的长度 1.93。拖到 45°` 改成 `一步的长度 1.92。拖到 45°`（`src/content/topics/optimization/lion-sign-descent.mdx`，对比题的读数写错）：`2 failed`
- `$6.4\times10^{-3}$` 改成 `$6.5\times10^{-3}$`（`src/content/topics/optimization/lion-sign-descent.mdx`，计算题的数写错）：`2 failed`
- `{ value: "0.6", label:` 改成 `{ value: "0.5", label:`（`src/content/topics/optimization/lion-sign-descent.mdx`，速览的数写错）：`2 failed`
- `和 $g$ 差 15°，` 改成 `和 $g$ 差 15°（2608.05136），`（`src/content/topics/optimization/lion-sign-descent.mdx`，2026 年 6 月以后的论文进了正文）：`2 failed`
- `只看梯度符号的 signSGD 和 Lion，见` 改成 `只看梯度符号的 signSGD，见`（`src/content/topics/optimization/sgd-momentum-adam.mdx`，sgd-momentum-adam 的指针句改了）：`2 failed`
- `换成 Lion 时学习率和 weight decay 怎样换算，见` 改成 `换成 Lion 时学习率怎样换算，见`（`src/content/topics/optimization/adamw-weight-decay.mdx`，adamw-weight-decay 的指针句改了）：`2 failed`
- `<SteepestExplorer client:visible />` 改成 `<SteepestExplorer />`（`src/content/topics/optimization/lion-sign-descent.mdx`，图不水合）：`8 failed`

前两条是滑块：图里的范数和「范数」开关反了（读数和 `data-norm` 抓得住）、方向的滑块从 45° 起（初值的 `aria-valuetext` 抓得住）。接着是 Task 5 的样式（点亮时的 `--link-hl`、透明粗线接指针、读数行的底色、圆点点亮时变色、图例的四对按点亮的那组变淡、另一个范数的虚线、当前的单位球描 `--text`），只有真的用指针点亮、在两种主题下查计算样式才抓得住；然后是本页的解法挂的 key、图例压住横轴的名字（Task 5 的单元测试也抓得住，这里是确认 E2E 也查出来）、对比题和计算题里的数、速览的数、2026 年 6 月以后的论文进了正文、两页指过来的句子和图的水合。去掉 sgd-momentum-adam 或 adamw-weight-decay 的 `related` 里的本页不用试，`related` 不是双向的话构建就失败。

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  145 passed (145)`、`Tests  1427 passed (1427)`（和 Task 5 一样）；pytest `1231 passed`（多了 `test_lion.py` 的 13 个）；`131 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（没有这个 venv 就跳过）
Expected：`1231 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1784 passed`、`12 skipped`（本页的 spec 6 个 × 2 个项目，`samples.spec.ts` 按知识点数多 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 193、对比 112、计算 102、开放 114、手撕 86，共 607 题。

Run: `python3 -c 'import re;s=open("dist/index.html",encoding="utf-8").read();t=re.sub(r"<[^>]+>"," ",s);t=re.sub(r"\s+"," ",t);[print(m) for m in re.findall(r"(优化器与训练动态|位置编码|手撕代码) (\d+ 个知识点 · \d+ 题|待补充)",t)]'`
Expected：`('优化器与训练动态', '3 个知识点 · 16 题')`、`('位置编码', '7 个知识点 · 40 题')`、`('手撕代码', '106 个知识点 · 91 题')`。

Run: `command grep -n "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少\|乘以\|单作者\|省.*倍\|慢.*倍" src/content/topics/optimization/lion-sign-descent.mdx solutions/optimization/lion.py solutions/optimization/test_lion.py tests/e2e/lion-sign-descent.spec.ts`
Expected：没有输出。

Run: `command grep -n '@step:[0-9]* .*：' solutions/optimization/lion.py`
Expected：没有输出。

本页按 id 引用的论文都在 `papers` 里，`papers` 里的每一篇正文都引到了，2026 年 6 月以后的 id 只出现在答案里：

```bash
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))))' src/content/topics/optimization/lion-sign-descent.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' src/content/topics/optimization/lion-sign-descent.mdx
```

Expected：`lion-sign-descent.mdx [] []`，第二行 `[]`。

每句话最多一个全角冒号：

Run: `python3 .superpowers/sdd/10c-logs/colons.py src/content/topics/optimization/lion-sign-descent.mdx src/content/topics/optimization/sgd-momentum-adam.mdx src/content/topics/optimization/adamw-weight-decay.mdx`
Expected：没有输出（加的两句各引了一个带冒号的标题，句子里没有别的全角冒号）。

- [ ] **Step 12: 量公式、代码块和图**

起预览：`npx astro preview --port 4399 --host 127.0.0.1`（用 `lsof -nP -t -iTCP:4399 -sTCP:LISTEN` 找到监听的 PID，`ps -o command= -p <PID>` 确认是本仓库的 `astro preview`）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs optimization/lion-sign-descent/ optimization/sgd-momentum-adam/ optimization/adamw-weight-decay/; done`
Expected：两种配色一样。本页 `tables=[] displays=3 cut=0 minDisplaySlack=435 pageOverflow=0`，390 下 `pageOverflow=0 scrollingDisplays=0`；sgd-momentum-adam 和 Task 2 一样（`displays=5 cut=0 minDisplaySlack=488`），adamw-weight-decay 和 Task 4 一样（`displays=4 cut=0 minDisplaySlack=473`），390 下都是 `pageOverflow=0 scrollingDisplays=0`（加的两句在「直觉」里，没有式子）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs optimization/lion-sign-descent/ optimization/sgd-momentum-adam/ optimization/adamw-weight-decay/ optimization/`
Expected：1280 下四页都是 `scrollingPre=[] scrollingAc=[]`。390 下本页的 AnnotatedCode 在自己的框里多出 213px、手撕题答案里的代码块多出 317px，sgd-momentum-adam（309、287px）和 adamw-weight-decay（309、193px）也和以前一样，不算问题（D62）；模块页是 `scrollingPre=[] scrollingAc=[]`。

Run: `ORIGIN=http://127.0.0.1:4399/ ALL=1 node .superpowers/sdd/14a-logs/scripts/slack390all.mjs optimization/lion-sign-descent/`
Expected：`displays=3 min390=25`，三个式子的余量是 76、84、25px（最窄的是两种范数下最优的一步那一行），没有 `LOW` 行。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/14a-logs/scripts/svgfit.mjs figure.viz-explorable optimization/lion-sign-descent/`
Expected：`[1280] optimization/lion-sign-descent/ texts=16 pageOverflow=0 svgWidth=704` 和 `[390] optimization/lion-sign-descent/ texts=16 pageOverflow=0 svgWidth=294`，下面没有别的行（别的角度和范数下有没有字出框、压住，由 spec 的第五个测试查）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/14a-logs/scripts/sliderw.mjs optimization/lion-sign-descent/`
Expected：「梯度方向 φ」「范数」390 下都是 320px、480 下 410px、600 下 256px；601 下 382、423px，700 下 481、522px；800、900、1280、1600 下 207、248px；1024 下 195、236px。两条的名字高度都是 23px（一行）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/14a-logs/scripts/acwide.mjs optimization/lion-sign-descent/`
Expected：一个代码框，`"cw": 758`、`"sw": 758`（不滚动），`"wide": []`。

量完按 PID 停掉预览，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 人工看一遍**

1280 和 390、亮色和暗色各看一遍：左边是圆和正方形两个单位球，默认 30°、$\ell_2$ 时蓝色的方向 $u$ 和黑色（暗色里是白色）的 $g$ 重合、到圆上，虚线到正方形的角 (1, 1)，点线和圆点是反方向的一步；右边 $\ell_2$ 的曲线平在 1、$\ell_\infty$ 的虚线在 45° 拱到 1.41。切到 $\ell_\infty$，正方形变粗、圆变细，方向跳到角上，一步伸到正方形外面；拖到 45°，右边的圆点在拱顶；拖到 0° 或 90°，方向落在正方形一条边的中点。指着代码里挂了 key 的三行，图里对应的方向、曲线和圆点、一步和读数亮起来；指着它们，对应的代码亮；点亮 `dir` 或 `dual` 时图例里「梯度 g」「另一个范数」「一步」三对变淡，点亮 `step` 时只有「一步」不变淡。390 下两个滑块各占一行，名字都只占一行，图例不压住「梯度方向 φ」，读数不出框。「推导」一节的式子在 390 下不滚动。

- [ ] **Step 14: 提交**

```bash
git add solutions/optimization/lion.py solutions/optimization/test_lion.py src/content/topics/optimization/lion-sign-descent.mdx tests/e2e/lion-sign-descent.spec.ts src/content/topics/optimization/sgd-momentum-adam.mdx src/content/topics/optimization/adamw-weight-decay.mdx tests/e2e/sgd-momentum-adam.spec.ts tests/e2e/adamw-weight-decay.spec.ts README.md
git commit -m "feat: lion-sign-descent topic, the third and last page of plan 14a, with Lion as 2302.06675 v4 writes it (appendix A's algorithm 2 and program 1: the sign of beta1 m + (1 - beta1) g, then the momentum updated with beta2 from the same gradient, the decoupled decay multiplied by the learning rate, defaults 0.9 and 0.99 from figure 1's caption, 0.95 and 0.98 in section 4.4, no bias correction because it does not change the direction), its special cases signSGD and Signum (1802.04434 v3, Signum close to Adam and both about 2 points below SGD on ImageNet), the switch from AdamW (section 5's 3-10x smaller learning rate and larger decay as experience, v1's 10x, the three examples with equal eta lambda, 33333 steps at eta lambda = 3e-5, the update's l2 norm eta sqrt(n), 6.4e-3 and 1.92e-3 at n = 4096), steepest descent under a norm (2409.20325 v2's propositions 1 and 2 with the sharpness renamed h, l2 giving -g/h and l-infinity -(||g||_1/h) sign(g), Adam with both betas and eps at 0 as signSGD, Lion as the l-infinity step of c at h = ||c||_1/eta, the page's own reading), 2310.05898 v7's box ||theta||_inf <= 1/lambda with its conditions (3.33 and 1 at lambda = 0.3 and 1), the results and limits (section 4.6's batch 4096 against 256 and 77.9% against 75.4% at 32K, section 6, 2509.02046 v3 within 5% and an optimal decay of about 0.6 against 0.1, 2602.07425 v2's rates under heavy-tailed noise and 1.07x at 124M), and two 2026 papers only in answers (2608.05136, 2609.35392); SteepestExplorer in the figure section with a warning that it is a two-dimensional toy, the figure-anchored compare question ((0.87, 0.50), 0 degrees, 1.00 and 1.00 under l2 at 30 degrees; (1.00, 1.00), 1.41, 15 degrees, 1.37 and 1.93 under l-infinity; 2.00 at 45, 30 degrees, 1.22 and 1.73 at 15, the l2 readouts at 0), and a NumPy solution lion_step and steepest_step tested against line-by-line transcriptions of algorithm 2 and program 1 for 20 steps (five settings), the two betas' roles, each coordinate moving by exactly eta with sign(0) leaving only the decay, the zero-gradient decay and section 5's equal eta lambda, signSGD and Signum, Lion as an l-infinity steepest step, the closed forms with h varied, the l-infinity step between sqrt(k) and k times the l2 one in l2 length, the minimum of the quadratic model against 3000 random candidates and the dual norm against the cube's vertices, the box on a quadratic, the calc answer's numbers (3e-5 per step, 33333 steps, section 5's equal eta lambda with a 10x learning rate, the boxes 3.33 and 1, 6.4e-3 and 1.92e-3), the guards on both sides with TypeScript's number printing and the figure's readouts equal to src/lib/steepest.ts at every setting (73 mutations killed on both Pythons; torch has no Lion in 2.12.0 or 2.15.0), and E2E whose theme test points for real at the direction, the curve and the step in both themes and checks the legend pairs dimming by group (19 E2E mutations killed); sgd-momentum-adam's and adamw-weight-decay's intuitions point here and list it as related, the page points one way to lora, the module page lists the three pages and the home tile reads 3 topics and 16 questions, README lists the keys and the solution (Vitest 145 files / 1427, pytest 1231, 131 pages)"
```

---

## 依赖已有页面的原文

下面 10 条原文在本计划开始以前就在分支上（重放的基线 `61bbaf4`），一共用 16 次（第 1、8、9 条各用三次，见各条）；另外 9 处「原文」锚在本计划前面的任务写的行上（Task 4 改 sgd-momentum-adam 的「直觉」最后一句、`related` 和它的 spec 的断言，Task 6 改 sgd-momentum-adam、adamw-weight-decay 的「直觉」各一句、`related` 和两份 spec 的断言），不在这里，执行时前面的任务被审核改过的话，按改过的样子复核。
- **3 条在 13b 写的行上**：README 的图组件清单（`AbsPosExplorer` 那一条）、联动 key 清单（absolute-position 的 key）、手撕代码清单（`position-encoding/absolute_position.py` 那一条）。13b 已经在 `87ac89c` 合并，`61bbaf4` 以后还会有别的计划改这三个清单。
- **其余 7 条在以前的批次写的文件上**：training-stability 的一句、`related` 和它的 spec 的断言，mlp-backprop 的一句和 `related`，data-constrained-scaling 的一句（三页都是 `reviewed: false`），`src/data/glossary.ts` 里 `SGD` 词条的 `desc`。

规划时在重放的基线（`61bbaf4` 的副本）上逐条确认过，10 行都打印 `1`；也用只读的 `git show` 在真仓库的 `main` 上查过（规划结束时 `main` 还在 `61bbaf4`），10 条都是 `1`。开始前在本分支上再跑一遍，每行都应该打印 `1`；有不是 `1` 的，按那一条的「找不到时」处理，处理完在那个任务的提交说明里不用另写。

1. Task 1、3、5，`README.md`，图组件清单里 `AbsPosExplorer` 那一条的开头（`  - \`AbsPosExplorer\`（absolute-position 的 Explorable，`，13b 写的）：Task 1 在它前面插 `OptPathExplorer`，Task 3 在它前面（`OptPathExplorer` 后面）插 `WeightDecayExplorer`，Task 5 在它前面（`WeightDecayExplorer` 后面）插 `SteepestExplorer`。找不到时：这一条被别的计划改过：在同一个清单里找到 `AbsPosExplorer` 那一条，照「改成」把新条目插在它前面，别的条目不动；找不到 `AbsPosExplorer` 时停下来问控制方。
2. Task 2，`src/content/topics/pretraining/training-stability.mdx`，`stability-adam` 的「**Adam 的更新。**」那一条的末尾（`$0.999$ 时约 1000 步。`），后面接一句指向 sgd-momentum-adam。找不到时：这句被改写了：把「改成」里新加的一句接在「**Adam 的更新。**」那一条的末尾；找不到这一条时停下来问控制方。Task 2 的 spec 钉着新加的那一句。
3. Task 2，`src/content/topics/pretraining/training-stability.mdx`，`related` 的末尾加 sgd-momentum-adam（共 4 个）。找不到时：这一行变了：在现有的列表末尾加上 `sgd-momentum-adam`，别的不动；加完超过 8 个时停下来问控制方。
4. Task 2，`tests/e2e/training-stability.spec.ts`，最后一个测试里 `related` 的断言。找不到时：照 training-stability 的 MDX 现在的 `related` 写断言（顺序和 MDX 一样）。
5. Task 2，`src/content/topics/coding/mlp-backprop.mdx`，「**梯度裁剪**」那一条的末尾（`现在训练 LLM 也很常用。`），后面接一句指向 sgd-momentum-adam。找不到时：这句被改写了：把「改成」里新加的一句接在「**梯度裁剪**」那一条的末尾；找不到这一条时停下来问控制方。Task 2 的 spec 钉着新加的那一句。
6. Task 2，`src/content/topics/coding/mlp-backprop.mdx`，`related` 的末尾加 sgd-momentum-adam（共 2 个）。找不到时：在现有的列表末尾加上 `sgd-momentum-adam`，别的不动；加完超过 8 个时停下来问控制方。mlp-backprop 的 spec 不查 `related`。
7. Task 2，`src/data/glossary.ts`，`SGD` 词条的 `desc` 那一行，后面加一行 `topic: 'sgd-momentum-adam',`。找不到时：`desc` 被改写了：在 `SGD` 词条里 `desc` 那一行后面加 `topic` 一行，别的字段不动；`SGD` 已经有 `topic` 时停下来问控制方。
8. Task 2、4、6，`README.md`，「联动高亮」那一条里 absolute-position 的 key（`；absolute-position 的 \`pe\``，13b 写的）前面：Task 2 插 sgd-momentum-adam 的三个 key，Task 4 插 adamw-weight-decay 的三个 key（接在 Task 2 那一段后面），Task 6 插 lion-sign-descent 的三个 key（接在 Task 4 那一段后面）。找不到时：这一条被别的计划改过：在同一个清单里找到 absolute-position 的 key，照「改成」把新的一段插在它前面，别的条目不动。
9. Task 2、4、6，`README.md`，手撕代码清单里 `position-encoding/absolute_position.py`（NumPy）那一条前面：Task 2 插 `optimization/adam.py`，Task 4 插 `optimization/adamw.py`（接在 Task 2 那一条后面），Task 6 插 `optimization/lion.py`（接在 Task 4 那一条后面）。找不到时：这一条被别的计划改过：在同一个清单里找到 `absolute_position.py` 那一条，照「改成」把新条目插在它前面，别的条目不动。
10. Task 4，`src/content/topics/pretraining/data-constrained-scaling.mdx`，「**正则。**」那一条的最后一句（`weight decay 作为优化器超参的细节，留给以后讲优化器的模块。`），换成指向 adamw-weight-decay 的一句（`related` 已有 5 个，不改）。找不到时：这句被改写或删掉了：把「改成」里的一句接在「**正则。**」那一条的末尾；找不到这一条时停下来问控制方。Task 4 的 spec 钉着改完以后的那一句。

检查命令（在仓库根目录跑，每行都应该打印 `1`，顺序和上面的编号一样）：

```bash
command grep -cF '  - `AbsPosExplorer`（absolute-position 的 Explorable，' README.md
command grep -cF '$0.999$ 时约 1000 步。' src/content/topics/pretraining/training-stability.mdx
command grep -cxF 'related: [qk-norm, moe-load-balancing, scaling-laws]' src/content/topics/pretraining/training-stability.mdx
command grep -cxF "  expect(related).toEqual(['qk-norm', 'moe-load-balancing', 'scaling-laws']);" tests/e2e/training-stability.spec.ts
command grep -cF '现在训练 LLM 也很常用。' src/content/topics/coding/mlp-backprop.mdx
command grep -cxF 'related: [zero-fsdp]' src/content/topics/coding/mlp-backprop.mdx
python3 -c 'print(open("src/data/glossary.ts", encoding="utf-8").read().count("      desc: \x27每一步用一个 mini-batch 的梯度更新参数；带动量的 SGD 还要保存一份梯度的指数加权累积（动量缓冲）。\x27,\n"))'
command grep -cF '；absolute-position 的 `pe`' README.md
command grep -cF '、`position-encoding/absolute_position.py`（NumPy' README.md
command grep -cF 'weight decay 作为优化器超参的细节，留给以后讲优化器的模块。' src/content/topics/pretraining/data-constrained-scaling.mdx
```

## Self-review

- **brief 的覆盖：** 三页新页（sgd-momentum-adam、adamw-weight-decay、lion-sign-descent），order 1、2、3，新题 6 + 5 + 5 = 16 道，题目 id 前缀 `sgdadam-`、`wdecay-`、`lion-`，每页一道对比题、对着本页的图；三张 Explorable（`OptPathExplorer`、`WeightDecayExplorer`、`SteepestExplorer`）的数都在 `src/lib/` 里精确算出，玩具（没有噪声的两维二次函数、学习率不变的随机游走、二维单位长度的梯度）的图注和提示框写「示意」；三个必做的 NumPy 解法 `adam.py`、`adamw.py`、`lion.py` 各有一道手撕题，前两个的测试逐步对 `torch.optim`，`lion.py` 对论文算法的两种照抄（`torch` 2.12.0 和 2.15.0 都没有 Lion）；`related` 都是双向的，training-stability、mlp-backprop、data-constrained-scaling 的指针加在答案里，sgd-momentum-adam、adamw-weight-decay 的指针加在「直觉」里；`SGD` 加了 `topic`，不登记新缩写；`reviewed: true` 的页面不动；窗口以后的 7 篇论文只在答案的「**追问」段落里；「14a 决定」接在 `batch1-conventions.md` 的末尾。brief 点名的典型错误（Adam 不做偏差修正、$\epsilon$ 的位置、两个 $\beta$ 对调；SGD 动量的两种写法、Nesterov；AdamW 的衰减乘不乘学习率、在更新之前还是之后、L2 代替解耦；Lion 的两个 $\beta$ 对调、取错符号、$\operatorname{sign}(0)$、不衰减；最速下降的归一化和对偶范数）都在变异清单里，都被测试抓住。
- **13b 审核的教训：** 逐条对过（Design decision 8）：两个孪生报一样的错、数字照 TypeScript 的 `String` 打印（`_js`，pytest 钉 `1e-7` 和 `0.000001`）；Python 的图读数接受 `1.0` 的开关；每个守卫的两半都钉（含空的输入），近似比较旁边写容差的理由；版本号每次出现都写（`torch` 2.12.0 和 2.15.0、论文的 vN）；经验和本页的读法不写成定理（Lion 的 1/10 到 1/3、Lion 是 $\ell_\infty$ 最速下降的读法）；论文的记号和本页冲突时换名字并在「记号」里说（锐度 $h$、方向 $u$、角 $\varphi$）；示意的数在答案里也写示意；「本页算的」「本页推的」每个数和不等式都有测试。
- **变异检查：** 单元测试 Task 1、3、5 各 61、113、98 条，pytest Task 2、4、6 各 55、61、73 条（两种 Python 失败的个数一样），E2E Task 2、4、6 各 11、16、19 条，每条写了改哪一行、应该看到几个失败。每张清单都在演练树上逐条跑过（改了测试以后整张重跑），失败的个数和清单一致；Task 2 的 pytest 第 46 条是等价的变异（0 个失败，清单里写了为什么等价），其余都被抓住。
- **没有占位：** 每一步的代码、命令和预期输出都写全了；三个新页面、三个解法和它们的测试、三个组件、三个库文件和单元测试、三个 spec、三段 CSS 都是演练树上的文件原样贴进来的。
- **名字一致：** Task 1、3、5 的 Interfaces 里的函数名、类名、`data-v`、联动 key 和 Task 2、4、6 的 spec、页面、`@hl` 一致（演练时每个任务的 E2E 都过了）；三个 Python 孪生的读数和守卫和 TypeScript 的逐个相同（单元测试和 pytest 钉的是同一组数、同一句报错）。
- **演练时改过的地方（都已经在上面的文字里）：** 图例改成按对变淡（每一对只在它讲的那一组点亮时不变淡），E2E 逐组点亮、逐对查；`stx__u--other` 同时是线和色块，spec 的定位器加 `:not(.stx__swatch)`；lion-sign-descent 的五处「小 3–10 倍」「大 3–10 倍」改成「是 AdamW 的 1/10 到 1/3」「是 AdamW 的 3 到 10 倍」；「$\ell_\infty$ 那一步的 $\ell_2$ 长度是 $\ell_2$ 那一步的 1 到 $k$ 倍」的下界改成 $\sqrt k$，pytest 查两端；计算题的数加了一个 pytest（`test_the_numbers_of_the_calc_answer_from_adamw_to_lion`）；「$\epsilon$ 很小时 Adam 接近符号更新」补上「梯度不变且比 $\epsilon$ 大得多时」；「省显存」和同一行的「10 倍长的历史」被「省…倍」的 `grep` 命中，改成「更节约显存」；lora 不在 `related` 里的理由是它已有 5 个（不是已审）；adamw-weight-decay 的 README 条目补上计算题和对比题的测试；Task 4 的提交说明里的双引号改成单引号；`(0.1, 0.1)` 在 $\ell_2$ 下 cos 算出 $1 + 2.2\times10^{-16}$，孪生先截再 `acos`；4096 个数的范数的容差按最坏的舍入定。
- **重放：** 计划写完以后，在 `61bbaf4` 的一份新副本（从演练树克隆，新建分支 `plan-14a-replay`）上只按本计划的文字逐个任务重放（`.superpowers/sdd/14a-logs/scripts/replay.py`，每个任务后跑 `14a-logs/checks.sh`）：开始前的检查打印 `ready for plan 14a`，10 条原文的检查命令都打印 `1`；6 个任务都干净地提交（Task 1 到 6 依次是 `bf1a743`、`3c799b3`、`386a818`、`dafef58`、`e327a74`、`aa542d1`），每个任务的「原文」都正好用上、没有剩下的。每个任务后的检查都和「预期的数字」一致：typecheck 都是 0；Vitest 143/1394、143/1394、144/1411、144/1411、145/1427、145/1427；pytest 1189、1203、1203、1218、1218、1231（两种 Python 一样）；127、129、129、130、130、131 页；题库 591、597、597、602、602、607；卡片 优化器与训练动态「待补充」、1 · 6、1 · 6、2 · 11、2 · 11、3 · 16，手撕代码 103 · 88、104 · 89、104 · 89、105 · 90、105 · 90、106 · 91。Task 6 以后的 E2E 是 1784 passed、12 skipped（Task 1–5 的 E2E 数在演练树上逐个任务跑过，1742、1756、1756、1770、1770）。重放的每个任务的树和演练树的同一个任务逐个一样（`git diff` 为空），最终的树和演练树逐个文件一样（`diff -rq`，不算 `node_modules`、`dist`、`.git`）；宽度和滑块轨道在演练树最后的样子上量的（4397 端口，亮暗两种）。6 个 format-patch 在 `.superpowers/sdd/14a-logs/bundles/replay-patches/`，bundle 是 `.superpowers/sdd/14a-logs/bundles/plan-14a-replay.bundle`（需要 `61bbaf4`），演练的 bundle 是同一目录的 `rehearsal-all.bundle`。
