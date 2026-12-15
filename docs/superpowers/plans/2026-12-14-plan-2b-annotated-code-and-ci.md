# Plan 2b：带标注的手撕代码 + pytest + Shiki + 对比度 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 本计划做四件事：
- 建 `solutions/` 和 pytest 流水线（本地 + CI）；
- 做 `<AnnotatedCode>`：构建期读取并解析带标注的 Python，用 Shiki 上色，支持复制、⚠️ / 💡 展开、自测模式逐步揭示，并和图联动高亮；
- 在 attention-variants 页上加「手撕」一节（GQA，带测试）；
- 补上答案代码块的高亮、文字对比度和键盘焦点。

**Architecture:**
- 标注语法由 `src/lib/annotations.ts` 解析。它是纯函数，有单元测试，格式错误直接让构建失败。
- `src/lib/code-tokens.ts` 用 Shiki 把代码切成 token，`src/lib/annotated-html.ts` 把解析结果和 token 拼成 HTML。两者都在构建期运行，页面上不需要高亮用的 JS。
- `AnnotatedCode.astro` 在构建期读文件，交互由一个小的原生脚本 `src/components/code/annotated.ts` 负责。
- 代码行带 `data-hl`，直接接入 Plan 2a 的全页联动高亮。

**Tech Stack:**
- Astro 7.5（static）+ MDX、Shiki 4.6
- Vitest 4、Playwright 1.66
- Python 3.12+ / pytest 9、PyTorch CPU（CI：Python 3.13 + torch 2.15.0）
- GitHub Actions（Node 24）

**相关文档：**
- Spec：`docs/superpowers/specs/2026-12-14-llm-interview-review-site-design.md`，见 §5.3 标注语法、§7.2 AnnotatedCode、§7.4 联动、§10 质量门、§13 复制按钮。
- **前置条件：** `docs/superpowers/plans/2026-12-14-plan-2a-react-and-viz.md` 已经合并到 `main`。本计划要用到它的 React 接入、`Compare` 和联动高亮。

## Design decisions

Spec 留了余地的地方，本计划这样定：

1. **标注语法的细节：**
   - `# @step:<n> 说明` 单独一行，n 从 1 起连续编号；说明就是自测时揭示按钮上的文字。
   - `# @hl:<key>` 放在行尾，只能一个 key，可以跟在普通注释后面。
   - `# ⚠️ …` / `# 💡 …` 单独一行，挂到下一行代码上。
   - region 不能嵌套，名字不能重复。
   - 显示时去掉公共缩进。
   - 格式写错一律让构建失败。
2. **自测模式下，第 1 步起的代码先隐藏，逐步揭示。** 每次切到自测都重新隐藏，和答案的折叠行为一致；阅读模式下全部显示。
3. **高亮在构建期完成。** 用 Shiki 的 `codeToTokens`，主题是 github-light / github-dark，和 MDX 代码块一致；按行拼 HTML。页面上的脚本只负责复制、展开说明和揭示步骤。
4. **复制按钮只加在 AnnotatedCode 上**，复制的是去掉标注之后的代码。普通代码块的复制按钮推迟。
5. **题目答案里的代码块也用 Shiki。** 写一个自己的 rehype 插件，复用同一套主题和 `astro-code` class，暗色规则和 global.css 共用。
6. **pytest：**
   - 本地由 `scripts/pytest.mjs` 选 Python：有 `.venv/bin/python` 就用它，否则用 `python3`。
   - CI 用 Python 3.13，从 PyTorch 的 CPU 索引装 torch 2.15.0。
   - 版本钉在 `solutions/requirements.txt`。
   - 测试按文件名导入（pytest 默认的 prepend 模式），所以文件名必须全站唯一，目录里不需要 `__init__.py`。
7. **对比度：** 新增两个颜色变量。
   - `--on-accent`：主色底上的文字。暗色主题下 `#fff` 叠在主色上只有约 3:1。
   - `--warn-text`：警示色的文字。`#e5a000` 当文字只有约 2.1:1。

   spec 的 `#e5a000` 只用于填充和边框。单元测试按 WCAG AA（4.5:1）检查两套主题下的 12 组文字 / 背景组合。
8. **键盘焦点：** 全站统一用 `:focus-visible` 加 2px 主色描边。
9. **GQA 代码沿用 Plan 2a 对比图的联动 key**：`q`、`kv`、`expand`。代码行和图、维度表因此互相联动。

## Global Constraints

- **端口：** 绝不使用、也不探测 4321 端口（本机另有一个无关的服务）。
  - E2E 只用这一种方式运行：`env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npm run test:e2e`。只跑某个文件时，在后面加 `-- tests/e2e/<文件>.spec.ts`。
  - E2E 测的是 `dist/`，改了代码要先 `npm run build`。
  - 跑完用 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 确认没有输出，也就是没有残留进程。
  - 不加 `--host`，不绑定 `0.0.0.0`：所有本地服务只监听本机。
- **完整检查：** `npm run typecheck && npm test && npm run test:py && npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npm run test:e2e`。Task 1 加上 `test:py` 脚本之前，用去掉 `npm run test:py` 的版本。
- **Python：**
  - 不要假设装了 torch，用 Task 1 Step 3 的命令检查。
  - 缺包时按 README「手撕代码」一节建 `.venv`。
  - 不要往全局 Python 里 `pip install`。
- **依赖：** 只新增本计划列出的依赖（npm：`shiki@^4.6.1`；Python：`solutions/requirements.txt`）。
  - 改 npm 依赖用 `npx -y npm@11.21.3 install …`。CI 的 Node 24 自带 npm 11.21.3，别的 npm 版本生成的 `package-lock.json` 会让 CI 的 `npm ci` 失败。
  - 改完跑 `npx -y npm@11.21.3 ci`，确认能装上。
- **import 路径：**
  - `src/lib/**`、`src/data/**` 一律用相对路径，因为 `astro.config.ts` 直接 import 这些文件。
  - 被 Vitest 测试的 `.ts` 也用相对路径（`vitest.config.ts` 没有 `@/` 别名）。
  - `.astro` 组件、页面和组件里的 `<script>` 可以用 `@/`。
- **每个新组件都要检查：**
  - 两种尺寸：1280×800 和 390×844（Playwright 的 `desktop` / `mobile` 项目）；
  - 亮色和暗色两套主题（`html[data-theme='dark']`）；
  - 不能破坏阅读 / 自测模式（`html[data-mode]`）、答案折叠、缩写弹出框和 Pagefind 搜索索引。
- **界面文案逐字使用：**
  - 复制按钮：`复制代码`、`已复制`、`复制失败`
  - 自测提示：`自测：按步骤揭示`
  - 揭示按钮：`第 <n> 步：<说明> · 点击显示`；没有说明时是 `第 <n> 步 · 点击显示`
  - 标记按钮的 aria-label：`易错点`（⚠️）、`面试追问`（💡）
- **内容：** 只用公开资料，网站对整个互联网公开。使用包容性用语。
- **分支与提交：** 在 `plan-2b-code` 分支上工作，每个任务一个提交。不要 push、不要合并，由控制方合并和部署。

---

## File Structure

| 文件 | 职责 |
|---|---|
| `solutions/requirements.txt`（新） | Python 测试依赖（钉版本） |
| `solutions/transformer/attention_variants.py`（新） | GQA 实现，带标注 |
| `solutions/transformer/test_attention_variants.py`（新） | 对照 PyTorch 的 `scaled_dot_product_attention` |
| `pytest.ini`（新） | 只收 `solutions/` |
| `scripts/pytest.mjs`（新） | 选 Python 解释器，运行 pytest |
| `package.json` / `package-lock.json`（改） | `test:py`、`check`；显式依赖 `shiki` |
| `.gitignore`、`.github/workflows/deploy.yml`（改） | 忽略 `.venv/` 等；CI 跑 pytest |
| `src/lib/annotations.ts`（新） | 标注解析（纯函数） |
| `src/lib/code-tokens.ts`（新） | Shiki 分词，双主题 |
| `src/lib/annotated-html.ts`（新） | 解析结果 + token → HTML |
| `src/components/code/AnnotatedCode.astro`（新） | 构建期读文件、渲染 |
| `src/components/code/annotated.ts`（新） | 复制、展开说明、逐步揭示 |
| `src/styles/viz.css`（改） | AnnotatedCode 样式 |
| `src/content/topics/transformer/attention-variants.mdx`（改） | 新增 `## 手撕` |
| `src/lib/rehype-code.ts`（新）、`src/lib/markdown.ts`（改） | 答案代码块用 Shiki |
| `src/lib/contrast.ts`（新） | WCAG 对比度计算 |
| `src/styles/tokens.css`、`global.css`（改） | `--on-accent`、`--warn-text`、`:focus-visible` |
| `QuestionItem.astro`、`Callout.astro`、`RelatedGraph.astro`、`src/pages/quiz/index.astro`（改） | 换用新的文字颜色变量 |
| `tests/unit/*.test.ts`、`tests/e2e/*.spec.ts` | 见各任务 |
| `README.md`（改） | 手撕代码、AnnotatedCode、颜色规则 |

---

### Task 1: `solutions/` + pytest + CI，以及 GQA 实现

**推荐模型：** mid

**Files:**
- Create: `solutions/requirements.txt`
- Create: `solutions/transformer/attention_variants.py`
- Create: `solutions/transformer/test_attention_variants.py`
- Create: `pytest.ini`
- Create: `scripts/pytest.mjs`
- Modify: `package.json`
- Modify: `.gitignore`
- Modify: `.github/workflows/deploy.yml`
- Modify: `README.md`

**Interfaces:**
- Produces：
  - `npm run test:py`：运行 `solutions/` 下的全部 pytest；
  - `npm run check` 也包含 `test:py`；
  - `gqa_attention(q, k, v, causal=True)`（`solutions/transformer/attention_variants.py`），形状 `q: (B, H, T, D)`、`k, v: (B, G, T, D)` → `(B, H, T, D)`。
- 这个文件里的标注（Task 2–4 要用）：
  - region `main`；
  - `@step:1`、`@step:2`；
  - `@hl` 依次是 `q`、`kv`、`expand`、`expand`；
  - 1 个 ⚠️、1 个 💡。

- [ ] **Step 1: 确认 Plan 2a 已合并，建分支**

```bash
git checkout main
test -f src/components/viz/highlight.ts && test -f src/components/compare/Compare.astro && echo "plan 2a present"
git checkout -b plan-2b-code
```

Expected: 打印 `plan 2a present`。没有打印就停下：Plan 2a 还没合并。

- [ ] **Step 2: 依赖清单 `solutions/requirements.txt`**

```text
# 手撕代码（solutions/）的测试依赖。
# CI 在 Linux 上先从 PyTorch 的 CPU 索引装 torch（见 .github/workflows/deploy.yml），再装这个文件，torch 那一行就已经满足了。
numpy==2.5.5
pytest==9.2.0
torch==2.15.0
```

- [ ] **Step 3: 检查本机 Python**

Run: `python3 -c "import torch, numpy, pytest; print(torch.__version__, numpy.__version__, pytest.__version__)"`
Expected: 打印三个版本号，torch 至少 2.5（测试用到 `scaled_dot_product_attention` 的 `enable_gqa` 参数）。

如果报 `ModuleNotFoundError` 或 torch 低于 2.5，建本地虚拟环境，之后 `npm run test:py` 会自动用它：

```bash
python3 -m venv .venv
.venv/bin/pip install -r solutions/requirements.txt
```

- [ ] **Step 4: pytest 配置和运行脚本**

`pytest.ini`：

```ini
[pytest]
testpaths = solutions
addopts = -q
```

`scripts/pytest.mjs`：

```js
// 运行 solutions/ 下的 pytest：有 .venv 就用 .venv 里的 Python，否则用 PATH 里的 python3。
import { existsSync } from 'node:fs';
import { spawnSync } from 'node:child_process';

const python = existsSync('.venv/bin/python') ? '.venv/bin/python' : 'python3';
const result = spawnSync(python, ['-m', 'pytest', ...process.argv.slice(2)], { stdio: 'inherit' });
if (result.error) {
  console.error(`无法运行 ${python}：${result.error.message}。安装方法见 README 的「手撕代码」一节。`);
  process.exit(1);
}
process.exit(result.status ?? 1);
```

`package.json` 的 `"scripts"` 整块换成：

```json
  "scripts": {
    "test": "vitest run",
    "typecheck": "astro sync && tsc --noEmit",
    "dev": "astro dev",
    "build": "astro build && pagefind --site dist",
    "preview": "astro preview --port 4399",
    "test:e2e": "playwright test",
    "test:py": "node scripts/pytest.mjs",
    "check": "npm run typecheck && npm test && npm run test:py && npm run build && npm run test:e2e"
  },
```

`.gitignore` 末尾追加：

```text
.venv/
__pycache__/
.pytest_cache/
```

- [ ] **Step 5: 写失败的测试 `solutions/transformer/test_attention_variants.py`**

```python
import pytest
import torch
import torch.nn.functional as F

from attention_variants import gqa_attention


def make(B=2, H=8, G=2, T=5, D=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(B, H, T, D, generator=g)
    k = torch.randn(B, G, T, D, generator=g)
    v = torch.randn(B, G, T, D, generator=g)
    return q, k, v


@pytest.mark.parametrize("H,G", [(8, 8), (8, 2), (8, 1), (6, 3)])
@pytest.mark.parametrize("causal", [True, False])
def test_matches_pytorch_sdpa_with_gqa(H, G, causal):
    q, k, v = make(H=H, G=G)
    expected = F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=True)
    torch.testing.assert_close(gqa_attention(q, k, v, causal=causal), expected)


def test_each_query_head_reads_its_own_group():
    H, G = 8, 2
    q, k, v = make(H=H, G=G)
    out = gqa_attention(q, k, v)
    for h in range(H):
        g = h // (H // G)  # 相邻的 H/G 个 head 一组
        ref = F.scaled_dot_product_attention(q[:, h : h + 1], k[:, g : g + 1], v[:, g : g + 1], is_causal=True)
        torch.testing.assert_close(out[:, h : h + 1], ref)


def test_repeat_would_pair_heads_with_the_wrong_group():
    H, G = 8, 2
    q, k, v = make(H=H, G=G)
    wrong_k = k.repeat(1, H // G, 1, 1)
    wrong_v = v.repeat(1, H // G, 1, 1)
    wrong = F.scaled_dot_product_attention(q, wrong_k, wrong_v, is_causal=True)
    assert not torch.allclose(gqa_attention(q, k, v), wrong)


def test_causal_mask_blocks_future_tokens():
    q, k, v = make(T=4)
    out = gqa_attention(q, k, v)
    v2 = v.clone()
    v2[:, :, -1] += 100.0  # 只改最后一个 token 的 V
    out2 = gqa_attention(q, k, v2)
    torch.testing.assert_close(out[:, :, :-1], out2[:, :, :-1])
```

- [ ] **Step 6: 跑测试，确认失败**

Run: `npm run test:py`
Expected: 收集阶段报错 `ModuleNotFoundError: No module named 'attention_variants'`，最后一行是 `1 error in …`，退出码非 0。

- [ ] **Step 7: 实现 `solutions/transformer/attention_variants.py`**

标注语法见 spec §5.3。Task 2 的解析器和 Task 4 的页面都依赖这里的标注，一个字符都不要改。

```python
"""GQA（grouped-query attention）：H 个 query head 分成 G 组，每组共享一组 K/V。"""

import math

import torch


# @region:main
def gqa_attention(q, k, v, causal=True):
    # q: (B, H, T, D)；k, v: (B, G, T, D)，H 必须是 G 的整数倍
    B, H, T, D = q.shape  # @hl:q
    G = k.shape[1]  # @hl:kv
    # @step:1 把每组 K/V 复制给相邻的 H/G 个 query head
    # ⚠️ 用 `repeat_interleave`，不能用 `repeat`：`repeat` 得到 kv0, kv1, kv0, kv1…，query head 和组就对不上了
    k = k.repeat_interleave(H // G, dim=1)  # (B, H, T, D) @hl:expand
    v = v.repeat_interleave(H // G, dim=1)  # (B, H, T, D) @hl:expand
    # @step:2 标准的缩放点积 attention
    scores = q @ k.transpose(-2, -1) / math.sqrt(D)  # (B, H, T, T)
    if causal:
        mask = torch.ones(T, T, dtype=torch.bool, device=q.device).triu(1)
        scores = scores.masked_fill(mask, float("-inf"))
    # 💡 推理时 KV cache 只存 G 组；复制只发生在计算时，高效的 kernel 甚至不复制，直接按组号读
    return scores.softmax(dim=-1) @ v  # (B, H, T, D)
# @endregion
```

- [ ] **Step 8: 跑测试，确认通过**

Run: `npm run test:py`
Expected: `11 passed`

- [ ] **Step 9: 反向验证：测试确实能抓住 ⚠️ 说的那个错误**

把两处 `repeat_interleave(H // G, dim=1)` 临时换成 `repeat(1, H // G, 1, 1)`，跑测试，再换回来：

```bash
perl -pi -e 's/repeat_interleave\(H \/\/ G, dim=1\)/repeat(1, H \/\/ G, 1, 1)/' solutions/transformer/attention_variants.py
npm run test:py
perl -pi -e 's/repeat\(1, H \/\/ G, 1, 1\)/repeat_interleave(H \/\/ G, dim=1)/' solutions/transformer/attention_variants.py
grep -c "repeat_interleave(H // G, dim=1)" solutions/transformer/attention_variants.py
npm run test:py
```

Expected:
- 第一次 `npm run test:py`：`6 failed, 5 passed`。失败的是 `test_matches_pytorch_sdpa_with_gqa` 的 `8-2`、`6-3` 两组（各含 causal 为 True 和 False），以及 `test_each_query_head_reads_its_own_group` 和 `test_repeat_would_pair_heads_with_the_wrong_group`。
- `grep -c` 打印 `2`。
- 第二次 `npm run test:py`：`11 passed`。

- [ ] **Step 10: CI 跑 pytest**

用下面的内容整个替换 `.github/workflows/deploy.yml`。和 Plan 2a 之后的版本相比，只多了三处：
- `actions/setup-python@v7`（Python 3.13，按 requirements.txt 缓存 pip）；
- 两条 `pip install`：先从 PyTorch 的 CPU 索引装 torch，requirements.txt 里的 `torch==2.15.0` 就已经满足，不会再去下载几 GB 的 CUDA 版；
- `npm test` 之后的 `npm run test:py`。

```yaml
name: CI & Deploy

on:
  push:
    branches: [main]
  pull_request:
  workflow_dispatch:

permissions:
  contents: read

concurrency:
  group: pages-${{ github.ref }}
  cancel-in-progress: false

jobs:
  build:
    runs-on: ubuntu-latest
    timeout-minutes: 30
    env:
      SITE_URL: https://${{ github.repository_owner }}.github.io
      # 仓库名就是 <owner>.github.io 时，把这一行改成 SITE_BASE: /
      SITE_BASE: /${{ github.event.repository.name }}/
    steps:
      - uses: actions/checkout@v7
        with:
          # 后续步骤不需要 git 凭据，不把 token 留在 .git/config 里
          persist-credentials: false
      - uses: actions/setup-node@v7
        with:
          node-version: 24
          cache: npm
      - uses: actions/setup-python@v7
        with:
          python-version: '3.13'
          cache: pip
          cache-dependency-path: solutions/requirements.txt
      # 只要 CPU 版 torch：先从 PyTorch 的 CPU 索引装，requirements.txt 里的 torch==2.15.0 就不会再去下载 CUDA 版
      - run: python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
      - run: python -m pip install -r solutions/requirements.txt
      - run: npm ci
      - run: npm run typecheck
      - run: npm test
      - run: npm run test:py
      - run: npm run build
      - run: npx playwright install --with-deps chromium
      - run: npm run test:e2e
      # 失败时上传 Playwright 的 trace，方便排查；内容只是这个公开网站的页面，不含任何凭据
      - uses: actions/upload-artifact@v7
        if: failure()
        with:
          name: playwright-test-results
          path: test-results/
          retention-days: 7
          if-no-files-found: ignore
      - uses: actions/upload-pages-artifact@v5
        if: github.event_name != 'pull_request'
        with:
          path: dist

  deploy:
    if: github.event_name != 'pull_request' && github.ref == 'refs/heads/main'
    needs: build
    runs-on: ubuntu-latest
    timeout-minutes: 10
    permissions:
      pages: write
      id-token: write
    environment:
      name: github-pages
      url: ${{ steps.deployment.outputs.page_url }}
    steps:
      - id: deployment
        uses: actions/deploy-pages@v5
      - name: Verify the public site is reachable anonymously
        run: |
          curl --retry 3 --retry-all-errors --fail --silent --show-error --location "${{ steps.deployment.outputs.page_url }}" -o /dev/null
          curl --retry 3 --retry-all-errors --fail --silent --show-error --location "${{ steps.deployment.outputs.page_url }}quiz/" -o /dev/null
          curl --retry 3 --retry-all-errors --fail --silent --show-error --location "${{ steps.deployment.outputs.page_url }}transformer/attention-variants/" -o /dev/null
```

- [ ] **Step 11: README**

1. 「## 开发」的命令块里，在 `npm test             # 单元测试（Vitest）` 的下一行加：

```text
npm run test:py      # 手撕代码的测试（pytest，见下文「手撕代码」）
```

2. 在 `## 部署` 之前（也就是「## 组件」一节之后）插入：

````markdown
## 手撕代码

手撕代码放在 `solutions/<模块 id>/<文件名>.py`，旁边的 `test_<文件名>.py` 是它的 pytest 测试（NumPy + PyTorch CPU）。文件名只用小写字母、数字和下划线，并且全站唯一（测试按文件名导入）。详解页用 `AnnotatedCode` 组件显示代码，见「组件」一节。

`npm run test:py` 运行全部测试：有 `.venv/` 就用里面的 Python，否则用 PATH 里的 `python3`（需要已经装好 `solutions/requirements.txt` 里的包）。建本地虚拟环境（需要 Python ≥ 3.12）：

```bash
python3 -m venv .venv
.venv/bin/pip install -r solutions/requirements.txt
npm run test:py
```

在 Linux 上，先执行 `.venv/bin/pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu` 装 CPU 版 torch（和 CI 一样），再装 requirements.txt，可以省下几 GB 的 CUDA 依赖。

````

3. 「## 部署」第 4 条里的 `会依次跑类型检查、单元测试、构建、E2E` 改为 `会依次跑类型检查、单元测试、手撕代码的 pytest、构建、E2E`。

- [ ] **Step 12: 完整检查**

Run: `npm run typecheck && npm test && npm run test:py && npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npm run test:e2e`
Expected: 全部通过

Run: `lsof -nP -iTCP:4399 -sTCP:LISTEN`
Expected: 没有输出

Run: `git status --short`
Expected: 不出现 `.venv/`、`__pycache__/`、`.pytest_cache/`

- [ ] **Step 13: Commit**

```bash
git add solutions pytest.ini scripts/pytest.mjs package.json .gitignore .github/workflows/deploy.yml README.md
git commit -m "feat: solutions/ with pytest locally and in CI; GQA reference implementation"
```

---

### Task 2: 标注解析器

**推荐模型：** cheap

**Files:**
- Create: `src/lib/annotations.ts`
- Test: `tests/unit/annotations.test.ts`

**Interfaces:**
- Consumes（Task 1）：`solutions/transformer/attention_variants.py`，有一个用例解析这个真实文件。
- Produces（`src/lib/annotations.ts`）：
  - `type NoteKind = 'warn' | 'ask'`
  - `interface CodeNote { kind: NoteKind; text: string }`
  - `interface CodeLine { text: string; hl: string | null; notes: CodeNote[] }`
  - `interface CodeStep { n: number; title: string; lines: CodeLine[] }`：`n = 0` 是第一个 `@step` 之前的代码；
  - `interface ParsedCode { steps: CodeStep[]; code: string }`：`steps[0].n` 总是 0，`code` 是显示的全部代码，按行用 `\n` 连接；
  - `parseAnnotatedCode(source: string, region?: string, file = 'source'): ParsedCode`，格式错误时抛 `Error`，消息以 `file` 开头。

- [ ] **Step 1: 写失败的测试 `tests/unit/annotations.test.ts`**

```ts
import { describe, expect, it } from 'vitest';
import { parseAnnotatedCode } from '../../src/lib/annotations';

const src = (...lines: string[]) => lines.join('\n');
const texts = (code: ReturnType<typeof parseAnnotatedCode>) => code.steps.map((s) => s.lines.map((l) => l.text));

describe('parseAnnotatedCode: regions', () => {
  const file = src('import torch', '', '# @region:main', 'def f(x):', '    return x', '# @endregion', '', '# @region:other', 'y = 1', '# @endregion');
  it('shows only the selected region, without the markers', () => {
    expect(parseAnnotatedCode(file, 'main').code).toBe('def f(x):\n    return x');
    expect(parseAnnotatedCode(file, 'other').code).toBe('y = 1');
  });
  it('shows the whole file without any region markers when no region is given', () => {
    expect(parseAnnotatedCode(file).code).toBe('import torch\n\ndef f(x):\n    return x\n\ny = 1');
  });
  it('rejects missing, unclosed, nested and duplicate regions', () => {
    expect(() => parseAnnotatedCode(file, 'nope', 'a.py')).toThrow('a.py: region "nope" not found');
    expect(() => parseAnnotatedCode(src('# @region:a', 'x = 1'), 'a', 'a.py')).toThrow('region "a" is never closed');
    expect(() => parseAnnotatedCode(src('# @region:a', '# @region:b', '# @endregion', '# @endregion'), 'a')).toThrow('cannot nest');
    expect(() => parseAnnotatedCode(src('# @region:a', 'x', '# @endregion', '# @region:a', 'y', '# @endregion'), 'a')).toThrow('duplicate region "a"');
    expect(() => parseAnnotatedCode(src('x = 1', '# @endregion'))).toThrow('@endregion without a matching @region');
  });
  it('removes the common indentation and blank lines at both ends', () => {
    const code = parseAnnotatedCode(src('class A:', '    # @region:m', '', '    def f(self):', '        return 1', '', '    # @endregion'), 'm');
    expect(code.code).toBe('def f(self):\n    return 1');
  });
});

describe('parseAnnotatedCode: @hl', () => {
  it('reads a trailing key and strips it, dropping a comment that becomes empty', () => {
    const code = parseAnnotatedCode(src('B, H = q.shape  # @hl:q', 'k = k.repeat_interleave(2, dim=1)  # (B, H, T, D) @hl:expand', 'x = 1'));
    expect(code.steps[0].lines).toEqual([
      { text: 'B, H = q.shape', hl: 'q', notes: [] },
      { text: 'k = k.repeat_interleave(2, dim=1)  # (B, H, T, D)', hl: 'expand', notes: [] },
      { text: 'x = 1', hl: null, notes: [] },
    ]);
  });
  it('rejects @hl outside a comment, misplaced annotations and unknown ones', () => {
    expect(() => parseAnnotatedCode('x = 1 @hl:a')).toThrow('must be inside a # comment');
    expect(() => parseAnnotatedCode('x = 1  # @hl:a 说明')).toThrow('misplaced "@hl"');
    expect(() => parseAnnotatedCode('x = 1  # @step:1')).toThrow('misplaced "@step"');
    expect(() => parseAnnotatedCode('x = 1  # @highlight:a')).toThrow('unknown annotation "@highlight"');
  });
  it('leaves decorators and ordinary comments alone', () => {
    expect(parseAnnotatedCode(src('@torch.no_grad()', 'def f():  # (B, T, D)', '    pass')).code).toBe('@torch.no_grad()\ndef f():  # (B, T, D)\n    pass');
  });
});

describe('parseAnnotatedCode: notes', () => {
  it('attaches ⚠️ and 💡 lines to the next non-blank code line', () => {
    const code = parseAnnotatedCode(src('a = 1', '# ⚠️ 别用 `repeat`', '', '# 💡 为什么？', 'b = 2'));
    expect(code.code).toBe('a = 1\n\nb = 2');
    expect(code.steps[0].lines[2].notes).toEqual([
      { kind: 'warn', text: '别用 `repeat`' },
      { kind: 'ask', text: '为什么？' },
    ]);
    expect(code.steps[0].lines[0].notes).toEqual([]);
  });
  it('accepts ⚠ without the emoji variation selector', () => {
    expect(parseAnnotatedCode(src('# ⚠ 注意', 'a = 1')).steps[0].lines[0].notes).toEqual([{ kind: 'warn', text: '注意' }]);
  });
  it('attaches trailing notes to the last code line', () => {
    expect(parseAnnotatedCode(src('a = 1', '# 💡 追问')).steps[0].lines[0].notes).toEqual([{ kind: 'ask', text: '追问' }]);
  });
  it('rejects empty notes and notes without code', () => {
    expect(() => parseAnnotatedCode(src('# ⚠️', 'a = 1'))).toThrow('empty');
    expect(() => parseAnnotatedCode('# 💡 只有说明')).toThrow('notes without any code line');
  });
});

describe('parseAnnotatedCode: steps', () => {
  const file = src('def f(x):', '    # @step:1 先加一', '    y = x + 1', '', '    # @step:2 再乘二', '    return y * 2');
  it('splits the code into step 0 and numbered steps with titles', () => {
    const code = parseAnnotatedCode(file);
    expect(code.steps.map((s) => [s.n, s.title])).toEqual([
      [0, ''],
      [1, '先加一'],
      [2, '再乘二'],
    ]);
    expect(texts(code)).toEqual([['def f(x):'], ['    y = x + 1', ''], ['    return y * 2']]);
    expect(code.code).toBe('def f(x):\n    y = x + 1\n\n    return y * 2');
  });
  it('requires consecutive step numbers starting at 1, each with code', () => {
    expect(() => parseAnnotatedCode(src('# @step:2', 'a = 1'))).toThrow('expected "# @step:1", got "# @step:2"');
    expect(() => parseAnnotatedCode(src('# @step:1', 'a = 1', '# @step:1', 'b = 2'))).toThrow('expected "# @step:2"');
    expect(() => parseAnnotatedCode(src('a = 1', '# @step:1', ''))).toThrow('step 1 has no code');
  });
  it('keeps step 0 empty when the code starts with a step', () => {
    const code = parseAnnotatedCode(src('# @step:1', 'a = 1'));
    expect(code.steps[0].lines).toEqual([]);
    expect(code.steps[1].lines.map((l) => l.text)).toEqual(['a = 1']);
  });
});

describe('parseAnnotatedCode: the GQA solution', () => {
  it('parses the real file', async () => {
    const { readFileSync } = await import('node:fs');
    const code = parseAnnotatedCode(readFileSync('solutions/transformer/attention_variants.py', 'utf8'), 'main', 'solutions/transformer/attention_variants.py');
    expect(code.steps.map((s) => s.n)).toEqual([0, 1, 2]);
    expect(code.code).not.toMatch(/@hl|@step|@region|⚠|💡/);
    const hl = code.steps.flatMap((s) => s.lines).filter((l) => l.hl).map((l) => l.hl);
    expect(hl).toEqual(['q', 'kv', 'expand', 'expand']);
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/annotations.test.ts`
Expected: FAIL，报 `Error: Cannot find module '../../src/lib/annotations'`

- [ ] **Step 3: 实现 `src/lib/annotations.ts`**

```ts
/** ⚠️ 易错点 / 💡 面试追问 */
export type NoteKind = 'warn' | 'ask';

export interface CodeNote {
  kind: NoteKind;
  /** 说明文字（行内 Markdown） */
  text: string;
}

export interface CodeLine {
  /** 显示的代码（标注已去掉） */
  text: string;
  /** # @hl:<key> 的 key */
  hl: string | null;
  /** 挂在这一行上的 ⚠️ / 💡 说明 */
  notes: CodeNote[];
}

export interface CodeStep {
  /** 0 表示第一个 # @step 之前的代码（始终显示）；之后依次是 1, 2, 3… */
  n: number;
  /** # @step:<n> 后面的说明 */
  title: string;
  lines: CodeLine[];
}

export interface ParsedCode {
  /** 第一项总是 n = 0 */
  steps: CodeStep[];
  /** 显示的全部代码，按行用 \n 连接：语法高亮和"复制代码"都用它 */
  code: string;
}

const REGION = /^\s*#\s*@region:([A-Za-z0-9_-]+)\s*$/;
const END_REGION = /^\s*#\s*@endregion\s*$/;
const STEP = /^\s*#\s*@step:(\d+)\s*(.*)$/;
const NOTE = /^\s*#\s*(⚠️?|💡)\s*(.*)$/u;
const HL_TAIL = /\s+@hl:([A-Za-z0-9_-]+)\s*$/;
const DIRECTIVE = /#\s*@([A-Za-z_]+)/;
const KNOWN = new Set(['region', 'endregion', 'step', 'hl']);

interface Region {
  name: string;
  start: number;
  end: number;
}

function findRegions(lines: string[], file: string): Region[] {
  const regions: Region[] = [];
  let open: { name: string; start: number } | null = null;
  lines.forEach((line, i) => {
    const m = REGION.exec(line);
    if (m) {
      if (open) throw new Error(`${file}:${i + 1}: region "${m[1]}" starts inside region "${open.name}" (regions cannot nest)`);
      if (regions.some((r) => r.name === m[1])) throw new Error(`${file}:${i + 1}: duplicate region "${m[1]}"`);
      open = { name: m[1], start: i };
    } else if (END_REGION.test(line)) {
      if (!open) throw new Error(`${file}:${i + 1}: @endregion without a matching @region`);
      regions.push({ name: open.name, start: open.start, end: i });
      open = null;
    }
  });
  if (open) throw new Error(`${file}: region "${(open as { name: string }).name}" is never closed with # @endregion`);
  return regions;
}

const isBlank = (l: CodeLine) => l.text.trim() === '';

/**
 * 解析 solutions/ 里的标注语法（见设计文档 5.3）：
 * - `# @region:<name>` … `# @endregion`：只取这一段；不传 region 时取整个文件。标注行本身不显示。
 * - `# @step:<n> 说明`：单独一行，从这里开始是第 n 步（n 从 1 起连续编号），自测模式下分段揭示。
 * - 行尾 `# @hl:<key>`（可以跟在普通注释后面）：这一行和 data-hl="<key>" 的元素联动高亮。
 * - 单独一行的 `# ⚠️ 说明` / `# 💡 说明`：挂到下一行非空代码上（后面没有代码时挂到上一行）。
 * 结果去掉公共缩进和首尾空行。任何格式错误都抛异常，让构建失败。
 */
export function parseAnnotatedCode(source: string, region?: string, file = 'source'): ParsedCode {
  const all = source.replace(/\r\n?/g, '\n').split('\n');
  const regions = findRegions(all, file);
  let body = all;
  if (region !== undefined) {
    const r = regions.find((x) => x.name === region);
    if (!r) throw new Error(`${file}: region "${region}" not found`);
    body = all.slice(r.start + 1, r.end);
  }
  body = body.filter((l) => !REGION.test(l) && !END_REGION.test(l));

  const steps: CodeStep[] = [{ n: 0, title: '', lines: [] }];
  let pending: CodeNote[] = [];
  let lastCode: CodeLine | null = null;

  for (const raw of body) {
    const step = STEP.exec(raw);
    if (step) {
      const n = Number(step[1]);
      const expected = steps[steps.length - 1].n + 1;
      if (n !== expected) throw new Error(`${file}: expected "# @step:${expected}", got "# @step:${n}"`);
      steps.push({ n, title: step[2].trim(), lines: [] });
      continue;
    }
    const note = NOTE.exec(raw);
    if (note) {
      const text = note[2].trim();
      if (!text) throw new Error(`${file}: empty ${note[1]} note`);
      pending.push({ kind: note[1] === '💡' ? 'ask' : 'warn', text });
      continue;
    }
    let text = raw.trimEnd();
    let hl: string | null = null;
    const tail = HL_TAIL.exec(text);
    if (tail) {
      const before = text.slice(0, tail.index);
      if (!before.includes('#')) throw new Error(`${file}: "@hl:${tail[1]}" must be inside a # comment`);
      hl = tail[1];
      text = before.replace(/\s*#\s*$/, '').trimEnd();
    }
    const directive = DIRECTIVE.exec(text);
    if (directive) {
      const name = directive[1];
      if (!KNOWN.has(name)) throw new Error(`${file}: unknown annotation "@${name}" in: ${raw.trim()}`);
      throw new Error(`${file}: misplaced "@${name}" (@hl goes at the end of a line, @step / @region on their own line) in: ${raw.trim()}`);
    }
    const line: CodeLine = { text, hl, notes: [] };
    if (!isBlank(line)) {
      line.notes = pending;
      pending = [];
      lastCode = line;
    }
    steps[steps.length - 1].lines.push(line);
  }
  if (pending.length > 0) {
    if (!lastCode) throw new Error(`${file}: notes without any code line`);
    lastCode.notes.push(...pending);
  }

  const lines = steps.flatMap((s) => s.lines);
  const code = lines.filter((l) => !isBlank(l));
  if (code.length === 0) throw new Error(`${file}: no code to show${region ? ` in region "${region}"` : ''}`);
  for (const s of steps.slice(1)) {
    if (!s.lines.some((l) => !isBlank(l))) throw new Error(`${file}: step ${s.n} has no code`);
  }

  const indent = Math.min(...code.map((l) => /^[ \t]*/.exec(l.text)![0].length));
  for (const l of lines) l.text = isBlank(l) ? '' : l.text.slice(indent);

  // 去掉开头和结尾的空行（步与步之间的空行保留）
  const first = steps[0].lines;
  while (first.length > 0 && isBlank(first[0])) first.shift();
  const last = steps[steps.length - 1].lines;
  while (last.length > 0 && isBlank(last[last.length - 1])) last.pop();

  return { steps, code: steps.flatMap((s) => s.lines.map((l) => l.text)).join('\n') };
}
```

- [ ] **Step 4: 跑测试，确认通过**

Run: `npx vitest run tests/unit/annotations.test.ts`
Expected: PASS（15 个用例）

- [ ] **Step 5: 检查**

Run: `npm run typecheck && npm test && npm run test:py`
Expected: 全部通过

- [ ] **Step 6: Commit**

```bash
git add src/lib/annotations.ts tests/unit/annotations.test.ts
git commit -m "feat: parser for the solutions/ annotation syntax"
```

---

### Task 3: Shiki 分词 + 代码 HTML 渲染

**推荐模型：** cheap

**Files:**
- Modify: `package.json`、`package-lock.json`（显式依赖 shiki）
- Create: `src/lib/code-tokens.ts`
- Create: `src/lib/annotated-html.ts`
- Test: `tests/unit/annotated-html.test.ts`

**Interfaces:**
- Consumes（Task 2）：`parseAnnotatedCode`、`ParsedCode`、`CodeLine`、`NoteKind`。
- Produces（`src/lib/code-tokens.ts`）：
  - `CODE_THEMES = { light: 'github-light', dark: 'github-dark' } as const`；
  - `interface CodeToken { content: string; color?: string; dark?: string }`；
  - `tokenizeCode(code: string, lang: BundledLanguage): Promise<CodeToken[][]>`，每行一组，行数等于 `code.split('\n').length`。
- Produces（`src/lib/annotated-html.ts`）：
  - `renderCodeHtml(parsed: ParsedCode, tokens: CodeToken[][], noteHtml: (text: string) => string, id: string): string`
  - 输出的 DOM 结构：
    - 每一步一个 `.ac__seg[data-step]`；
    - 每行一个 `.ac__ln`，有 `@hl` 时带 `[data-hl]`；
    - 标记按钮是 `button.ac__mark--warn|ask[data-ac-mark][aria-controls="<id>-n<i>"]`；
    - 说明是 `div.ac__note[hidden]#<id>-n<i>`；
    - 揭示按钮是 `button.ac__reveal[data-ac-reveal][aria-controls="<id>-s<n>"]`，对应 `.ac__seg#<id>-s<n>`。

- [ ] **Step 1: 把 shiki 变成显式依赖**

现在 shiki 只是 astro 的间接依赖。

```bash
npx -y npm@11.21.3 install shiki@^4.6.1
npx -y npm@11.21.3 ci
```

Expected: 两条都成功，dependencies 里有 `"shiki": "^4.6.1"`。

- [ ] **Step 2: 写失败的测试 `tests/unit/annotated-html.test.ts`**

```ts
import { describe, expect, it } from 'vitest';
import { parseAnnotatedCode } from '../../src/lib/annotations';
import { renderCodeHtml } from '../../src/lib/annotated-html';
import { tokenizeCode } from '../../src/lib/code-tokens';

const plain = (code: string) => code.split('\n').map((l) => (l ? [{ content: l }] : []));
const note = (t: string) => `<em>${t}</em>`;

describe('renderCodeHtml', () => {
  it('renders lines, hl keys and escaped text', () => {
    const p = parseAnnotatedCode('if a < b:  # @hl:cmp\n    pass');
    expect(renderCodeHtml(p, plain(p.code), note, 'ac-x')).toBe(
      '<div class="ac__seg" data-step="0"><div class="ac__ln" data-hl="cmp">if a &lt; b:</div><div class="ac__ln">    pass</div></div>',
    );
  });
  it('renders note buttons at the end of the line and hidden notes right after it', () => {
    const p = parseAnnotatedCode('# ⚠️ 小心\n# 💡 为什么\nx = 1');
    expect(renderCodeHtml(p, plain(p.code), note, 'ac-x')).toBe(
      '<div class="ac__seg" data-step="0"><div class="ac__ln">x = 1' +
        '<button type="button" class="ac__mark ac__mark--warn" data-ac-mark aria-expanded="false" aria-controls="ac-x-n0" aria-label="易错点">⚠️</button>' +
        '<button type="button" class="ac__mark ac__mark--ask" data-ac-mark aria-expanded="false" aria-controls="ac-x-n1" aria-label="面试追问">💡</button></div>' +
        '<div class="ac__note ac__note--warn" id="ac-x-n0" hidden><em>小心</em></div>' +
        '<div class="ac__note ac__note--ask" id="ac-x-n1" hidden><em>为什么</em></div></div>',
    );
  });
  it('puts a reveal button before every numbered step', () => {
    const p = parseAnnotatedCode('a = 1\n# @step:1 加一\nb = a + 1\n# @step:2\nc = b');
    expect(renderCodeHtml(p, plain(p.code), note, 'ac-x')).toBe(
      '<div class="ac__seg" data-step="0"><div class="ac__ln">a = 1</div></div>' +
        '<button type="button" class="ac__reveal" data-ac-reveal aria-controls="ac-x-s1">第 1 步：加一 · 点击显示</button>' +
        '<div class="ac__seg" data-step="1" id="ac-x-s1"><div class="ac__ln">b = a + 1</div></div>' +
        '<button type="button" class="ac__reveal" data-ac-reveal aria-controls="ac-x-s2">第 2 步 · 点击显示</button>' +
        '<div class="ac__seg" data-step="2" id="ac-x-s2"><div class="ac__ln">c = b</div></div>',
    );
  });
  it('rejects tokens that do not match the code lines', () => {
    const p = parseAnnotatedCode('a = 1\nb = 2');
    expect(() => renderCodeHtml(p, plain('a = 1'), note, 'x')).toThrow('1 token lines for 2 code lines');
  });
});

describe('tokenizeCode', () => {
  it('returns one token list per line with light and dark colors', async () => {
    const tokens = await tokenizeCode('def f():\n\n    return 1', 'python');
    expect(tokens).toHaveLength(3);
    expect(tokens[1]).toEqual([]);
    expect(tokens[0][0]).toEqual({ content: 'def', color: expect.stringMatching(/^#[0-9A-F]{6}$/i), dark: expect.stringMatching(/^#[0-9A-F]{6}$/i) });
    expect(tokens[2].map((t) => t.content).join('')).toBe('    return 1');
  });
  it('produces colored spans through renderCodeHtml', async () => {
    const p = parseAnnotatedCode('return 1');
    const html = renderCodeHtml(p, await tokenizeCode(p.code, 'python'), note, 'x');
    expect(html).toMatch(/<span style="color:#[0-9A-F]{6};--shiki-dark:#[0-9A-F]{6}">return<\/span>/i);
  });
});
```

- [ ] **Step 3: 跑测试，确认失败**

Run: `npx vitest run tests/unit/annotated-html.test.ts`
Expected: FAIL，报 `Error: Cannot find module '../../src/lib/annotated-html'`

- [ ] **Step 4: 实现**

`src/lib/code-tokens.ts`：

```ts
import { codeToTokens, type BundledLanguage } from 'shiki';

/** 和 astro.config.ts 的 shikiConfig 一致：亮色 / 暗色两套主题 */
export const CODE_THEMES = { light: 'github-light', dark: 'github-dark' } as const;

/** 一个语法高亮片段：color 是亮色主题的颜色，dark 是暗色主题的颜色 */
export interface CodeToken {
  content: string;
  color?: string;
  dark?: string;
}

/** 用 Shiki 把代码切成每行一组的 token；行数和 code.split('\n') 相同 */
export async function tokenizeCode(code: string, lang: BundledLanguage): Promise<CodeToken[][]> {
  const { tokens } = await codeToTokens(code, { lang, themes: CODE_THEMES });
  return tokens.map((line) =>
    line.map((t) => ({ content: t.content, color: t.htmlStyle?.color, dark: t.htmlStyle?.['--shiki-dark'] })),
  );
}
```

`src/lib/annotated-html.ts`：

```ts
import type { CodeToken } from './code-tokens';
import type { CodeLine, NoteKind, ParsedCode } from './annotations';

const esc = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

const MARK: Record<NoteKind, { icon: string; label: string }> = {
  warn: { icon: '⚠️', label: '易错点' },
  ask: { icon: '💡', label: '面试追问' },
};

function tokenHtml(t: CodeToken): string {
  if (!t.color) return esc(t.content);
  const dark = t.dark ? `;--shiki-dark:${t.dark}` : '';
  return `<span style="color:${t.color}${dark}">${esc(t.content)}</span>`;
}

/**
 * 把解析结果和 Shiki token 拼成 AnnotatedCode 的内部 HTML。
 * tokens 必须和 parsed.code 逐行对应；noteHtml 把说明文字变成 HTML；id 是这段代码的唯一前缀。
 * 结构：每一步一个 .ac__seg[data-step]，每行一个 .ac__ln（有 @hl 时带 data-hl），
 * 行尾是 ⚠️ / 💡 按钮，说明是紧跟在行后的 .ac__note[hidden]；n ≥ 1 的步前面有一个 .ac__reveal 按钮（自测模式用）。
 */
export function renderCodeHtml(parsed: ParsedCode, tokens: CodeToken[][], noteHtml: (text: string) => string, id: string): string {
  const total = parsed.steps.reduce((n, s) => n + s.lines.length, 0);
  if (tokens.length !== total) throw new Error(`renderCodeHtml: ${tokens.length} token lines for ${total} code lines`);
  let row = 0;
  let noteId = 0;
  const line = (l: CodeLine): string => {
    const toks = tokens[row++].map(tokenHtml).join('');
    const notes = l.notes.map((n) => ({ ...n, id: `${id}-n${noteId++}` }));
    const marks = notes
      .map((n) => `<button type="button" class="ac__mark ac__mark--${n.kind}" data-ac-mark aria-expanded="false" aria-controls="${n.id}" aria-label="${MARK[n.kind].label}">${MARK[n.kind].icon}</button>`)
      .join('');
    const hl = l.hl ? ` data-hl="${esc(l.hl)}"` : '';
    const body = notes.map((n) => `<div class="ac__note ac__note--${n.kind}" id="${n.id}" hidden>${noteHtml(n.text)}</div>`).join('');
    return `<div class="ac__ln"${hl}>${toks}${marks}</div>${body}`;
  };
  return parsed.steps
    .filter((s) => s.lines.length > 0)
    .map((s) => {
      const lines = s.lines.map(line).join('');
      if (s.n === 0) return `<div class="ac__seg" data-step="0">${lines}</div>`;
      const label = s.title ? `第 ${s.n} 步：${esc(s.title)} · 点击显示` : `第 ${s.n} 步 · 点击显示`;
      return `<button type="button" class="ac__reveal" data-ac-reveal aria-controls="${id}-s${s.n}">${label}</button><div class="ac__seg" data-step="${s.n}" id="${id}-s${s.n}">${lines}</div>`;
    })
    .join('');
}
```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/annotated-html.test.ts`
Expected: PASS（6 个用例）

- [ ] **Step 6: 检查**

Run: `npm run typecheck && npm test && npm run test:py`
Expected: 全部通过

- [ ] **Step 7: Commit**

```bash
git add package.json package-lock.json src/lib/code-tokens.ts src/lib/annotated-html.ts tests/unit/annotated-html.test.ts
git commit -m "feat: Shiki tokens and HTML for annotated code"
```

---

### Task 4: AnnotatedCode 组件 + attention-variants 的「手撕」一节

**推荐模型：** mid

**Files:**
- Create: `src/components/code/AnnotatedCode.astro`
- Create: `src/components/code/annotated.ts`
- Modify: `src/styles/viz.css`（末尾追加）
- Modify: `src/content/topics/transformer/attention-variants.mdx`
- Modify: `tests/e2e/figure.spec.ts`（第一个用例的章节顺序）
- Modify: `README.md`
- Test: `tests/e2e/annotated-code.spec.ts`

**Interfaces:**
- Consumes：
  - Task 2：`parseAnnotatedCode`；
  - Task 3：`tokenizeCode`、`renderCodeHtml`；
  - `renderInline`（`src/lib/markdown.ts`）；
  - Plan 2a 的联动高亮，带 `data-hl` 的元素自动参与；
  - 页面的 `html[data-mode='read'|'test']`，由 Plan 1 的「阅读 / 自测」按钮切换。
- Produces：
  - `<AnnotatedCode src="<module>/<file>.py" region? />`（`src/components/code/AnnotatedCode.astro`）：
    - `src` 必须匹配 `/^[a-z0-9-]+\/[a-z0-9_]+\.py$/`；
    - 读的是 `solutions/<src>`；
    - 读不到文件或标注有错时，构建失败；
  - `initAnnotatedCode(root: ParentNode = document): void`（`src/components/code/annotated.ts`），可重复调用；
  - DOM：`figure.ac[data-ac][data-ac-code]`、`.ac__file`、`[data-ac-copy]`、`.ac__code`，以及 Task 3 的内部结构。

- [ ] **Step 1: 写失败的 E2E `tests/e2e/annotated-code.spec.ts`**

```ts
import { expect, test } from '@playwright/test';

const URL = 'transformer/attention-variants/';
const CODE = 'figure.ac';

test('the implementation section shows the tested solution without annotations', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('h2[data-label="04 // implementation"]')).toHaveText('手撕');
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/transformer/attention_variants.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def gqa_attention(q, k, v, causal=True):');
  await expect(code.locator('.ac__code')).not.toContainText('@hl');
  await expect(code.locator('.ac__code')).not.toContainText('@step');
  await expect(code.locator('.ac__code')).not.toContainText('import torch');
  await expect(code.locator('.ac__ln[data-hl="expand"]')).toHaveCount(2);
  // Shiki 上色：亮色主题的颜色写在 style 里
  await expect(code.locator('.ac__ln span[style*="--shiki-dark"]').first()).toBeVisible();
});

test('the copy button copies the displayed code', async ({ page, context }) => {
  await context.grantPermissions(['clipboard-read', 'clipboard-write']);
  await page.goto(URL);
  const btn = page.locator(`${CODE} [data-ac-copy]`);
  await btn.click();
  await expect(btn).toHaveText('已复制');
  const text = await page.evaluate(() => navigator.clipboard.readText());
  expect(text.startsWith('def gqa_attention(q, k, v, causal=True):\n')).toBe(true);
  expect(text).toContain('k = k.repeat_interleave(H // G, dim=1)  # (B, H, T, D)\n');
  expect(text).not.toMatch(/@hl|@step|⚠|💡/);
  await expect(btn).toHaveText('复制代码', { timeout: 3000 });
});

test('⚠️ and 💡 markers expand their notes', async ({ page }) => {
  await page.goto(URL);
  const mark = page.locator(`${CODE} .ac__mark--warn`);
  await expect(mark).toHaveCount(1);
  const note = page.locator(`${CODE} .ac__note--warn`);
  await expect(note).toBeHidden();
  await mark.click();
  await expect(note).toBeVisible();
  await expect(note).toContainText('不能用');
  await expect(note.locator('code').first()).toHaveText('repeat_interleave');
  await expect(mark).toHaveAttribute('aria-expanded', 'true');
  await mark.click();
  await expect(note).toBeHidden();
  await page.locator(`${CODE} .ac__mark--ask`).click();
  await expect(page.locator(`${CODE} .ac__note--ask`)).toBeVisible();
});

test('test mode hides the numbered steps until revealed, and hides them again on the next switch', async ({ page }) => {
  await page.goto(URL);
  const step1 = page.locator(`${CODE} .ac__seg[data-step="1"]`);
  const reveal1 = page.locator(`${CODE} [data-ac-reveal][aria-controls$="-s1"]`);
  await expect(step1).toBeVisible();
  await expect(reveal1).toBeHidden();

  await page.getByRole('button', { name: '自测' }).click();
  await expect(page.locator(`${CODE} .ac__seg[data-step="0"]`)).toBeVisible();
  await expect(step1).toBeHidden();
  await expect(page.locator(`${CODE} .ac__seg[data-step="2"]`)).toBeHidden();
  await expect(reveal1).toHaveText('第 1 步：把每组 K/V 复制给相邻的 H/G 个 query head · 点击显示');
  await reveal1.click();
  await expect(step1).toBeVisible();
  await expect(reveal1).toBeHidden();
  await expect(page.locator(`${CODE} .ac__seg[data-step="2"]`)).toBeHidden();

  await page.getByRole('button', { name: '阅读' }).click();
  await page.getByRole('button', { name: '自测' }).click();
  await expect(step1).toBeHidden();
  await expect(reveal1).toBeVisible();
});

test('code lines and the figure highlight each other', async ({ page }, info) => {
  await page.goto(URL);
  const line = page.locator(`${CODE} .ac__ln[data-hl="expand"]`).first();
  const links = page.locator('figure.cmp .cmp__panels [data-hl="expand"]');
  await expect(links).toHaveCount(24); // MHA、MQA、GQA 各 8 条连线；MLA 的虚线不参与
  if (info.project.name === 'mobile') await line.tap();
  else await line.hover();
  await expect(page.locator('figure.cmp .cmp__panels [data-hl-on]')).toHaveCount(24);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toHaveCount(2);

  const kvCell = page.locator('figure.cmp tbody td[data-hl="kv"]').first();
  if (info.project.name === 'mobile') await kvCell.tap();
  else await kvCell.hover();
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toHaveText('G = k.shape[1]');
});

test('the code block scrolls inside itself on mobile', async ({ page }, info) => {
  test.skip(info.project.name !== 'mobile', 'mobile only');
  await page.goto(URL);
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  const scroll = await page.locator(`${CODE} .ac__code`).evaluate((el) => el.scrollWidth - el.clientWidth);
  expect(scroll).toBeGreaterThan(0);
});
```

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npm run test:e2e -- tests/e2e/annotated-code.spec.ts`
Expected: 除了 skipped 的那个，其余用例全部 FAIL：还没有 `04 // implementation` 标题，也没有 `figure.ac`。

- [ ] **Step 2: 交互脚本 `src/components/code/annotated.ts`**

```ts
const COPY = '复制代码';
const COPIED = '已复制';
const FAILED = '复制失败';

/** 自测模式下重新隐藏已揭示的步骤（和答案一样：每次切到自测都从头开始） */
function resetSteps(): void {
  document.querySelectorAll('.ac__seg[data-shown]').forEach((s) => s.removeAttribute('data-shown'));
  document.querySelectorAll<HTMLButtonElement>('[data-ac-reveal]').forEach((b) => {
    b.hidden = false;
  });
}

let watching = false;

/** AnnotatedCode 的交互：复制代码、展开 ⚠️ / 💡 说明、自测模式下逐步揭示 */
export function initAnnotatedCode(root: ParentNode = document): void {
  root.querySelectorAll<HTMLElement>('[data-ac]').forEach((fig) => {
    if (fig.dataset.acReady) return;
    fig.dataset.acReady = '1';

    const copy = fig.querySelector<HTMLButtonElement>('[data-ac-copy]');
    copy?.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(fig.dataset.acCode ?? '');
        copy.textContent = COPIED;
      } catch {
        copy.textContent = FAILED;
      }
      setTimeout(() => {
        copy.textContent = COPY;
      }, 1500);
    });

    fig.querySelectorAll<HTMLButtonElement>('[data-ac-mark]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const note = document.getElementById(btn.getAttribute('aria-controls') ?? '');
        if (!note) return;
        const open = btn.getAttribute('aria-expanded') === 'true';
        btn.setAttribute('aria-expanded', String(!open));
        note.hidden = open;
      });
    });

    fig.querySelectorAll<HTMLButtonElement>('[data-ac-reveal]').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.getElementById(btn.getAttribute('aria-controls') ?? '')?.setAttribute('data-shown', '');
        btn.hidden = true;
      });
    });
  });

  if (!watching) {
    watching = true;
    new MutationObserver(() => {
      if (document.documentElement.dataset.mode === 'test') resetSteps();
    }).observe(document.documentElement, { attributes: true, attributeFilter: ['data-mode'] });
  }
}
```

- [ ] **Step 3: 组件 `src/components/code/AnnotatedCode.astro`**

```astro
---
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { parseAnnotatedCode } from '@/lib/annotations';
import { renderCodeHtml } from '@/lib/annotated-html';
import { tokenizeCode } from '@/lib/code-tokens';
import { renderInline } from '@/lib/markdown';

interface Props {
  /** solutions/ 下的相对路径，如 'transformer/attention_variants.py' */
  src: string;
  /** 只显示 # @region:<name> … # @endregion 之间的代码；不传则显示整个文件 */
  region?: string;
}
const { src, region } = Astro.props;
if (!/^[a-z0-9-]+\/[a-z0-9_]+\.py$/.test(src)) {
  throw new Error(`AnnotatedCode: src must look like "<module>/<file>.py", got "${src}"`);
}
const file = `solutions/${src}`;
let source: string;
try {
  source = readFileSync(resolve(process.cwd(), file), 'utf8');
} catch {
  throw new Error(`AnnotatedCode: cannot read ${file}`);
}
const parsed = parseAnnotatedCode(source, region, file);
const tokens = await tokenizeCode(parsed.code, 'python');
const noteTexts = [...new Set(parsed.steps.flatMap((s) => s.lines.flatMap((l) => l.notes.map((n) => n.text))))];
const notes = new Map(await Promise.all(noteTexts.map(async (t) => [t, await renderInline(t)] as const)));
const id = `ac-${src.replace(/[^a-z0-9]+/g, '-')}${region ? `-${region}` : ''}`;
const html = renderCodeHtml(parsed, tokens, (t) => notes.get(t)!, id);
const hasSteps = parsed.steps.some((s) => s.n > 0);
---
<figure class="ac" id={id} data-ac data-ac-code={parsed.code}>
  <figcaption class="ac__bar">
    <span class="ac__file mono">{file}</span>
    {hasSteps && <span class="ac__hint">自测：按步骤揭示</span>}
    <button type="button" class="ac__copy" data-ac-copy>复制代码</button>
  </figcaption>
  <div class="ac__code"><div class="ac__inner" set:html={html} /></div>
</figure>

<script>
  import { initAnnotatedCode } from '@/components/code/annotated';
  initAnnotatedCode();
</script>
```

- [ ] **Step 4: 样式**

在 `src/styles/viz.css` 末尾追加，前面空一行：

```css
/* ---------- AnnotatedCode（src/components/code/AnnotatedCode.astro；内部 HTML 由 src/lib/annotated-html.ts 生成） ---------- */
.ac { margin: 1rem 0 1.25rem; border: 1px solid var(--border); border-radius: var(--radius); background: var(--surface-2); overflow: hidden; }
.ac__bar { display: flex; align-items: center; gap: 10px; padding: 6px 10px 6px 14px; border-bottom: 1px solid var(--border); font-size: 0.75rem; color: var(--text-2); }
.ac__file { min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.ac__hint { display: none; white-space: nowrap; }
html[data-mode='test'] .ac__hint { display: inline; }
.ac__copy { margin-left: auto; flex-shrink: 0; font: inherit; padding: 2px 10px; border: 1px solid var(--border); border-radius: 999px; background: var(--surface); color: var(--text); cursor: pointer; }
.ac__code { overflow-x: auto; padding: 10px 0; font-family: var(--font-mono); font-size: 0.82rem; line-height: 1.6; container-type: inline-size; }
/* 内层和最长的一行一样宽，所有行的底色铺满横向滚动的全宽；说明和揭示按钮用可见宽度（100cqi）并贴住左边，横向滚动时不跑出视野 */
.ac__inner { width: max-content; min-width: 100%; }
.ac__ln { min-height: 1lh; padding: 0 14px; white-space: pre; }
/* 有联动的行：左侧一条淡琥珀色竖线；高亮时整行底色 */
.ac__ln[data-hl] { box-shadow: inset 2px 0 color-mix(in srgb, var(--link-hl) 55%, transparent); }
.ac__ln[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 20%, transparent); box-shadow: inset 3px 0 var(--link-hl); }
html[data-theme='dark'] .ac__code span[style] { color: var(--shiki-dark) !important; }
.ac__mark { margin-left: 8px; padding: 0 4px; font: inherit; font-size: 0.8rem; line-height: 1.3; border: 1px solid var(--c); border-radius: 4px; background: var(--surface); cursor: pointer; }
.ac__mark--warn, .ac__note--warn { --c: var(--warn); --c-bg: var(--warn-bg); }
.ac__mark--ask, .ac__note--ask { --c: var(--ask); --c-bg: var(--ask-bg); }
.ac__mark[aria-expanded='true'] { background: var(--c-bg); }
.ac__note { position: sticky; left: 14px; box-sizing: border-box; width: calc(100cqi - 28px); margin: 2px 14px 6px; padding: 6px 10px; border-left: 3px solid var(--c); border-radius: 0 6px 6px 0; background: var(--c-bg); font-family: var(--font-sans); font-size: 0.85rem; line-height: 1.6; white-space: normal; }
.ac__note code { font-family: var(--font-mono); font-size: 0.85em; padding: 1px 5px; border-radius: 4px; background: var(--accent-soft); color: var(--accent); }
.ac__reveal { display: none; position: sticky; left: 14px; box-sizing: border-box; width: calc(100cqi - 28px); margin: 4px 14px; padding: 6px 10px; border: 1px dashed var(--accent); border-radius: 6px; background: var(--accent-soft); color: var(--accent); font: inherit; font-family: var(--font-sans); font-size: 0.85rem; text-align: left; cursor: pointer; }
html[data-mode='test'] .ac__reveal { display: block; }
html[data-mode='test'] .ac__seg:not([data-step='0']):not([data-shown]) { display: none; }
@media (max-width: 600px) {
  .ac__code { font-size: 0.75rem; }
}
```

- [ ] **Step 5: 在 attention-variants 加「手撕」一节**

`src/content/topics/transformer/attention-variants.mdx`：

1. 在 `import KvCacheExplorer from '@/components/viz/KvCacheExplorer';` 的下一行加：

```mdx
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
```

2. 在文件末尾（「推导」一节的 `</Callout>` 之后）空一行，追加：

```mdx
## 手撕

GQA 的前向：先把 $G$ 组 K/V 复制给 $H$ 个 query head，再做标准 attention。左侧带琥珀色竖线的代码行和上面的「图示」联动：电脑上把鼠标移上去，手机上点一下。⚠️ 是易错点，💡 是面试追问，点开看说明。

<AnnotatedCode src="transformer/attention_variants.py" region="main" />
```

3. `tests/e2e/figure.spec.ts` 第一个用例里的

```ts
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导']);
```

改为：

```ts
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
```

- [ ] **Step 6: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npm run test:e2e -- tests/e2e/annotated-code.spec.ts tests/e2e/figure.spec.ts`
Expected: PASS。`annotated-code.spec.ts` 在 desktop 上 5 个通过、1 个 skipped，在 mobile 上 6 个通过；`figure.spec.ts` 每个项目 7 个通过。

- [ ] **Step 7: README**

在「## 组件」列表的末尾（`- **联动高亮**…` 那一条之后）追加：

```markdown
- **AnnotatedCode（带标注的手撕代码）**：`import AnnotatedCode from '@/components/code/AnnotatedCode.astro';`，在 `## 手撕` 下写 `<AnnotatedCode src="<模块 id>/<文件名>.py" region="main" />`。构建时读取 `solutions/` 里的文件，用 Shiki 上色；右上角的「复制代码」复制的是去掉标注后的代码。标注写在 Python 注释里，显示时去掉：
  - `# @region:<名字>` … `# @endregion`：只显示这一段（不传 `region` 时显示整个文件）。region 不能嵌套。
  - `# @step:<n> 说明`：单独一行，从这里开始是第 n 步（从 1 起连续编号）。自测模式下第 1 步起的代码先隐藏，点「第 n 步：说明 · 点击显示」逐步揭示。
  - 行尾 `# @hl:<key>`（可以跟在普通注释后面，如 `# (B, H, T, D) @hl:expand`）：这一行参与联动高亮，左侧显示一条琥珀色竖线。
  - 单独一行的 `# ⚠️ 说明`（易错点）、`# 💡 说明`（面试追问）：挂到下一行代码的行尾，显示成可以点开的按钮；说明支持行内 Markdown。
  - 其他注释原样显示。标注写错（未知的 `@xxx`、步号不连续、region 没有闭合等）构建会失败。
```

- [ ] **Step 8: 完整检查**

Run: `npm run typecheck && npm test && npm run test:py && npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npm run test:e2e`
Expected: 全部通过

Run: `lsof -nP -iTCP:4399 -sTCP:LISTEN`
Expected: 没有输出

- [ ] **Step 9: Commit**

```bash
git add src/components/code src/styles/viz.css src/content/topics/transformer/attention-variants.mdx tests/e2e/annotated-code.spec.ts tests/e2e/figure.spec.ts README.md
git commit -m "feat: AnnotatedCode with copy, notes, step reveal and linked lines; GQA 手撕 section"
```

---

### Task 5: 题目答案里的代码块用 Shiki 上色

**推荐模型：** cheap

**Files:**
- Create: `src/lib/rehype-code.ts`
- Modify: `src/lib/markdown.ts`
- Test: `tests/unit/markdown.test.ts`
- Test: `tests/e2e/answer-code.spec.ts`

**Interfaces:**
- Consumes（Task 3）：`CODE_THEMES`（`src/lib/code-tokens.ts`）。
- Produces：`rehypeCode()`（`src/lib/rehype-code.ts`），一个 async rehype 插件，处理规则：
  - 带已知语言的 `pre > code.language-<lang>`，换成 Shiki 的 `<pre class="astro-code shiki shiki-themes github-light github-dark" data-language="<lang>" style="…">`；
  - 没写语言或语言不认识的代码块保持原样。

  `renderMarkdown` / `renderInline` 的签名不变。

- [ ] **Step 1: 写失败的单元测试**

`tests/unit/markdown.test.ts` 里，把这个用例

````ts
  it('renders fenced code blocks with a language class', async () => {
    const html = await renderMarkdown('```python\nprint(1)\n```');
    expect(html).toContain('<pre><code class="language-python">');
  });
````

换成下面三个：

````ts
  it('highlights fenced code blocks with Shiki, like MDX code blocks', async () => {
    const html = await renderMarkdown('```python\nprint(1)\n```');
    expect(html.startsWith('<pre ')).toBe(true);
    expect(html).toContain('class="astro-code shiki shiki-themes github-light github-dark"');
    expect(html).toContain('--shiki-dark-bg:');
    expect(html).toContain('data-language="python"');
    expect(html).toMatch(/<span style="color:#[0-9A-F]{6};--shiki-dark:#[0-9A-F]{6}">print<\/span>/i);
    expect(html).not.toContain('language-python');
  });
  it('leaves code blocks without a known language alone', async () => {
    expect(await renderMarkdown('```\nplain\n```')).toBe('<pre><code>plain\n</code></pre>');
    expect(await renderMarkdown('```nope\nx\n```')).toBe('<pre><code class="language-nope">x\n</code></pre>');
  });
  it('does not mark glossary terms inside highlighted code', async () => {
    const html = await renderMarkdown('GQA\n\n```python\nGQA = 1\n```', { glossarySeen: new Set() });
    expect(html.match(/class="gl"/g)).toHaveLength(1);
  });
````

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/markdown.test.ts`
Expected: 1 个 FAIL，是 `highlights fenced code blocks with Shiki, like MDX code blocks`：现在输出以 `<pre><code` 开头。另外两个新用例是回归保护，现在就通过。

- [ ] **Step 3: 写失败的 E2E `tests/e2e/answer-code.spec.ts`**

`attn-variants-gqa-expand` 这道「手撕」题的答案里有一个 python 代码块。详解页和题库页都要上色，暗色主题下要切到暗色配色。

```ts
import { expect, test } from '@playwright/test';

const ANSWER = '.qi[data-qid="attn-variants-gqa-expand"]';

test('code in answers is highlighted like the article code blocks', async ({ page }) => {
  await page.goto('transformer/attention-variants/');
  const pre = page.locator(`${ANSWER} pre.astro-code`);
  await expect(pre).toHaveCount(1);
  await expect(pre).toHaveAttribute('data-language', 'python');
  await expect(pre.locator('span[style*="--shiki-dark"]').first()).toBeAttached();
});

test('the quiz bank highlights answer code too', async ({ page }) => {
  await page.goto('quiz/');
  await expect(page.locator(`${ANSWER} pre.astro-code`)).toHaveCount(1);
});

test('answer code uses the dark palette in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto('transformer/attention-variants/');
  const token = page.locator(`${ANSWER} pre.astro-code span[style*="--shiki-dark"]`).first();
  const matches = await token.evaluate((el) => {
    const probe = document.createElement('span');
    probe.style.color = getComputedStyle(el).getPropertyValue('--shiki-dark').trim();
    document.body.append(probe);
    const want = getComputedStyle(probe).color;
    probe.remove();
    return getComputedStyle(el).color === want;
  });
  expect(matches).toBe(true);
});
```

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npm run test:e2e -- tests/e2e/answer-code.spec.ts`
Expected: 每个项目 3 个都 FAIL：前两个是 `toHaveCount` 期望 1、实际 0；第三个是定位器等待超时。

- [ ] **Step 4: 实现 `src/lib/rehype-code.ts`**

````ts
import type { Element, ElementContent, Root } from 'hast';
import { codeToHast, type BundledLanguage } from 'shiki';
import { visit } from 'unist-util-visit';
import { CODE_THEMES } from './code-tokens';

function textOf(node: ElementContent): string {
  if (node.type === 'text') return node.value;
  if (node.type === 'element') return node.children.map(textOf).join('');
  return '';
}

/**
 * 题目答案里的 ```lang 代码块用 Shiki 上色，输出和 MDX 正文的代码块一样（class="astro-code"，亮 / 暗双主题），
 * 共用 global.css 里的暗色规则。没写语言或语言不认识的代码块保持原样。
 */
export function rehypeCode() {
  return async (tree: Root) => {
    const jobs: Promise<void>[] = [];
    visit(tree, 'element', (node: Element, index, parent) => {
      if (node.tagName !== 'pre' || !parent || index === undefined) return;
      const code = node.children[0];
      if (!code || code.type !== 'element' || code.tagName !== 'code') return;
      const classes = (code.properties.className as string[] | undefined) ?? [];
      const lang = classes.map(String).find((c) => c.startsWith('language-'))?.slice('language-'.length);
      if (!lang) return;
      const text = textOf(code).replace(/\n$/, '');
      jobs.push(
        codeToHast(text, { lang: lang as BundledLanguage, themes: CODE_THEMES })
          .then((root) => {
            const pre = root.children[0] as Element;
            // Shiki 把 class 写成字符串属性 class；合并成 className 并加上 astro-code
            const shikiClasses = String(pre.properties.class ?? '').split(' ').filter(Boolean);
            delete pre.properties.class;
            pre.properties.className = ['astro-code', ...shikiClasses];
            pre.properties.dataLanguage = lang;
            parent.children[index] = pre;
          })
          .catch(() => {
            /* 不认识的语言：保持原样 */
          }),
      );
    });
    await Promise.all(jobs);
  };
}
````

- [ ] **Step 5: 接入 `src/lib/markdown.ts`**

1. 在 `import rehypeStringify from 'rehype-stringify';` 的下一行加：

```ts
import { rehypeCode } from './rehype-code';
```

2. `const base = …` 那一行改为：

```ts
const base = () => unified().use(remarkParse).use(remarkMath).use(remarkRehype).use(rehypeKatex).use(rehypeCode);
```

- [ ] **Step 6: 跑测试，确认通过**

Run: `npx vitest run tests/unit/markdown.test.ts`
Expected: PASS

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npm run test:e2e -- tests/e2e/answer-code.spec.ts`
Expected: PASS（每个项目 3 个）

- [ ] **Step 7: 完整检查**

Run: `npm run typecheck && npm test && npm run test:py && npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npm run test:e2e`
Expected: 全部通过。答案折叠的 `clamp.spec.ts` 也要通过：代码块变高时，折叠仍然按高度工作。

Run: `lsof -nP -iTCP:4399 -sTCP:LISTEN`
Expected: 没有输出

- [ ] **Step 8: Commit**

```bash
git add src/lib/rehype-code.ts src/lib/markdown.ts tests/unit/markdown.test.ts tests/e2e/answer-code.spec.ts
git commit -m "feat: Shiki highlighting for code in question answers"
```

---

### Task 6: 文字对比度 + 键盘焦点 + 收尾检查

**推荐模型：** mid

**Files:**
- Create: `src/lib/contrast.ts`
- Modify: `src/styles/tokens.css`
- Modify: `src/styles/global.css`
- Modify: `src/components/content/QuestionItem.astro`
- Modify: `src/components/content/Callout.astro`
- Modify: `src/components/content/RelatedGraph.astro`
- Modify: `src/pages/quiz/index.astro`
- Modify: `README.md`
- Test: `tests/unit/contrast.test.ts`
- Test: `tests/e2e/a11y.spec.ts`

**Interfaces:**
- Produces（`src/lib/contrast.ts`）：
  - `parseColor(c: string): [r, g, b, a]`；
  - `over(fg: string, bg: string): [r, g, b]`；
  - `contrast(text: string, bg: string, base = '#ffffff'): number`：WCAG 对比度；
  - `readTokens(css: string, selector: string): Record<string, string>`。
- Produces（CSS 变量，两套主题都有）：
  - `--on-accent`：主色底上的文字；
  - `--warn-text`：警示色的文字。

- [ ] **Step 1: 写失败的测试 `tests/unit/contrast.test.ts`**

```ts
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { contrast, parseColor, readTokens } from '../../src/lib/contrast';

describe('contrast helpers', () => {
  it('parses hex and rgba colors', () => {
    expect(parseColor('#fff')).toEqual([255, 255, 255, 1]);
    expect(parseColor('#3b4fd8')).toEqual([59, 79, 216, 1]);
    expect(parseColor('rgba(124, 140, 255, 0.14)')).toEqual([124, 140, 255, 0.14]);
  });
  it('computes WCAG ratios', () => {
    expect(contrast('#000000', '#ffffff')).toBeCloseTo(21, 1);
    expect(contrast('#ffffff', '#ffffff')).toBeCloseTo(1, 5);
  });
});

// 文字和它所在背景的组合，两套主题都要达到 WCAG AA（4.5:1）
const PAIRS: [string, string][] = [
  ['--text', '--bg'],
  ['--text-2', '--bg'],
  ['--text-2', '--surface'],
  ['--text-2', '--surface-2'],
  ['--accent', '--surface'],
  ['--accent', '--surface-2'],
  ['--accent', '--accent-soft'],
  ['--on-accent', '--accent'],
  ['--warn-text', '--warn-bg'],
  ['--warn-text', '--surface'],
  ['--ok', '--ok-bg'],
  ['--ask', '--ask-bg'],
];

describe('theme tokens', () => {
  const css = readFileSync('src/styles/tokens.css', 'utf8');
  for (const selector of [':root', "html[data-theme='dark']"]) {
    const t = readTokens(css, selector);
    for (const [fg, bg] of PAIRS) {
      it(`${selector}: ${fg} on ${bg} is at least 4.5:1`, () => {
        expect(contrast(t[fg], t[bg], t['--surface'])).toBeGreaterThanOrEqual(4.5);
      });
    }
  }
});
```

- [ ] **Step 2: 实现 `src/lib/contrast.ts`，跑测试，确认只有新变量那几组失败**

```ts
/** 解析 #rgb、#rrggbb、rgb()/rgba()；返回 [r, g, b, a]，r/g/b 为 0–255 */
export function parseColor(c: string): [number, number, number, number] {
  const s = c.trim();
  let m = /^#([0-9a-f]{3})$/i.exec(s);
  if (m) return [...m[1]].map((h) => parseInt(h + h, 16)).concat(1) as [number, number, number, number];
  m = /^#([0-9a-f]{6})$/i.exec(s);
  if (m) return [0, 2, 4].map((i) => parseInt(m![1].slice(i, i + 2), 16)).concat(1) as [number, number, number, number];
  m = /^rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*(?:,\s*([\d.]+)\s*)?\)$/i.exec(s);
  if (m) return [Number(m[1]), Number(m[2]), Number(m[3]), m[4] === undefined ? 1 : Number(m[4])];
  throw new Error(`cannot parse color "${c}"`);
}

/** 半透明的 fg 叠在不透明的 bg 上之后的颜色 */
export function over(fg: string, bg: string): [number, number, number] {
  const [r, g, b, a] = parseColor(fg);
  const [R, G, B] = parseColor(bg);
  return [r * a + R * (1 - a), g * a + G * (1 - a), b * a + B * (1 - a)];
}

function luminance([r, g, b]: [number, number, number]): number {
  const lin = (v: number) => {
    const x = v / 255;
    return x <= 0.03928 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4;
  };
  return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b);
}

/** WCAG 对比度：text 和 bg 可以是半透明色，依次叠在不透明的 base 上 */
export function contrast(text: string, bg: string, base = '#ffffff'): number {
  const back = over(bg, base);
  const backHex = `rgb(${back.join(',')})`;
  const fore = over(text, backHex);
  const [l1, l2] = [luminance(fore), luminance(back)].sort((a, b) => b - a);
  return (l1 + 0.05) / (l2 + 0.05);
}

/** 从 tokens.css 读出某个选择器块里的 CSS 变量 */
export function readTokens(css: string, selector: string): Record<string, string> {
  const start = css.indexOf(`${selector} {`);
  if (start < 0) throw new Error(`selector "${selector}" not found`);
  const block = css.slice(start, css.indexOf('}', start));
  return Object.fromEntries([...block.matchAll(/(--[\w-]+):\s*([^;]+);/g)].map((m) => [m[1], m[2].trim()]));
}
```

Run: `npx vitest run tests/unit/contrast.test.ts`
Expected: `6 failed`、`20 passed`。失败的是两套主题各 3 组：`--on-accent on --accent`、`--warn-text on --warn-bg`、`--warn-text on --surface`（这两个变量还不存在）。

- [ ] **Step 3: 加颜色变量**

`src/styles/tokens.css`：

1. `:root` 块里，`--viz-muted: #8c959f;` 的下一行加：

```css
  --on-accent: #ffffff;
  --warn-text: #8a5c00;
```

2. `html[data-theme='dark']` 块里，`--viz-muted: #6e7681;` 的下一行加：

```css
  --on-accent: #0f1115;
  --warn-text: #f0b429;
```

Run: `npx vitest run tests/unit/contrast.test.ts`
Expected: PASS（26 个用例）

- [ ] **Step 4: 写失败的 E2E `tests/e2e/a11y.spec.ts`**

```ts
import { expect, test } from '@playwright/test';

test('keyboard focus shows an accent outline', async ({ page }, info) => {
  test.skip(info.project.name === 'mobile', 'keyboard only');
  await page.goto('./');
  await page.keyboard.press('Tab');
  const focused = page.locator(':focus');
  await expect(focused).toHaveCount(1);
  const s = await focused.evaluate((el) => ({ style: getComputedStyle(el).outlineStyle, width: getComputedStyle(el).outlineWidth }));
  expect(s).toEqual({ style: 'solid', width: '2px' });
});

test('text on the accent color stays readable in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto('./');
  const pressed = page.locator('.seg button[aria-pressed="true"]');
  expect(await pressed.evaluate((el) => getComputedStyle(el).color)).toBe('rgb(15, 17, 21)');
});

test('the 未审核 badge uses the darker warning text color', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'light' });
  await page.goto('transformer/attention-variants/');
  expect(await page.locator('.badge--warn').evaluate((el) => getComputedStyle(el).color)).toBe('rgb(138, 92, 0)');
});
```

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npm run test:e2e -- tests/e2e/a11y.spec.ts`
Expected: 除了 skipped 的那个，其余全部 FAIL：
- 焦点描边现在是浏览器默认的 `auto`；
- 暗色下按钮文字是 `rgb(255, 255, 255)`；
- 徽章文字是 `rgb(229, 160, 0)`。

- [ ] **Step 5: 换用新变量，加焦点样式**

1. `src/styles/global.css`：
   - 在 `[hidden] { display: none !important; }` 的下一行加：

```css
/* 键盘焦点：统一的主色描边（鼠标点击不显示） */
:where(a, button, input, select, textarea, summary, [tabindex]):focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
```

   - `.badge--warn` 那一行改为：

```css
.badge--warn { border-color: var(--warn); color: var(--warn-text); background: var(--warn-bg); }
```

   - `.btn--primary` 那一行改为：

```css
.btn--primary { background: var(--accent); border-color: var(--accent); color: var(--on-accent); }
```

   - `.seg button[aria-pressed='true']` 那一行改为：

```css
.seg button[aria-pressed='true'] { background: var(--accent); color: var(--on-accent); }
```

2. `src/components/content/QuestionItem.astro`：`.qi__type--calc` 那一行改为：

```css
  .qi__type--calc { background: var(--warn-bg); color: var(--warn-text); }
```

3. `src/components/content/Callout.astro`：
   - `.callout--warn` 那一行改为：

```css
  .callout--warn { --c: var(--warn); --c-text: var(--warn-text); --c-bg: var(--warn-bg); }
```

   - `.callout__title` 那一行改为：

```css
  .callout__title { font-weight: 600; color: var(--c-text, var(--c)); font-size: 0.85rem; }
```

4. `src/components/content/RelatedGraph.astro`：`.rg__center-t` 那一行改为：

```css
  .rg__center-t { fill: var(--on-accent); font-size: 13px; font-weight: 600; }
```

5. `src/pages/quiz/index.astro`：`.tabs button[aria-selected='true']` 那一行改为：

```css
  .tabs button[aria-selected='true'] { background: var(--accent); color: var(--on-accent); }
```

Run: `grep -rn -e "color: #fff" -e "fill: #fff" src`
Expected: 只剩一行：`src/components/content/QuestionItem.astro` 里的 `.qi__type--code { background: #1f2328; color: #fff; }`。它的底色是固定的深色，不随主题变化，所以不用改。

- [ ] **Step 6: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npm run test:e2e -- tests/e2e/a11y.spec.ts`
Expected: PASS（desktop 3 个；mobile 2 个通过、1 个 skipped）

- [ ] **Step 7: README**

在「## 组件」列表的末尾（`- **AnnotatedCode（带标注的手撕代码）**…` 那一条和它的子列表之后）追加：

```markdown
- **颜色**：只用 `src/styles/tokens.css` 里的变量。主色底上的文字用 `var(--on-accent)`；警示色的文字用 `var(--warn-text)`，`--warn` 只用于填充和边框。`tests/unit/contrast.test.ts` 检查两套主题下文字和背景的对比度不低于 4.5:1，新增文字和背景的颜色组合时，把它加进 `PAIRS`。
```

- [ ] **Step 8: 完整检查 + 暴露面检查**

Run: `npm run typecheck && npm test && npm run test:py && npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npm run test:e2e`
Expected: 全部通过

Run: `npx -y npm@11.21.3 ci`
Expected: 成功（确认最终的 lockfile 在 CI 上能装）

Run: `grep -rnE "0\.0\.0\.0|--host" src tests scripts solutions astro.config.ts playwright.config.ts package.json .github`
Expected: 没有输出（所有服务只监听本机）

Run: `lsof -nP -iTCP:4399 -sTCP:LISTEN`
Expected: 没有输出

- [ ] **Step 9: Commit**

```bash
git add src/lib/contrast.ts src/styles/tokens.css src/styles/global.css src/components/content/QuestionItem.astro src/components/content/Callout.astro src/components/content/RelatedGraph.astro src/pages/quiz/index.astro README.md tests/unit/contrast.test.ts tests/e2e/a11y.spec.ts
git commit -m "fix: WCAG AA text colors on accent and warning backgrounds; visible keyboard focus"
```

---

## Self-review

- **Spec 覆盖：**
  - §5.3 标注语法：region / hl / step / ⚠️ / 💡 / 普通注释 → Task 2，细节见 Design decisions 1。
  - §7.2 AnnotatedCode：
    - 构建期读 `solutions/` → Task 4；
    - Shiki 上色 → Task 3；
    - ⚠️ / 💡 可展开 → Task 3、4；
    - 自测模式按 `@step` 揭示 → Task 4；
    - 手机上 hover 改成点按 → 沿用 Plan 2a 的联动高亮，Task 4 的 E2E 在手机上用 `tap()` 验证。
  - §7.4 `@hl` 同时联动图和维度表：同一个 `data-hl` 机制，Task 4 的 E2E 覆盖代码 → 图、维度表 → 代码两个方向。
  - §10 质量门：pytest 进了 `npm run check` 和 CI → Task 1。
  - §13 复制按钮 → Task 4（只在 AnnotatedCode 上，见 Design decisions 4）。
  - Plan 1 遗留的对比度、焦点、答案代码高亮 → Task 5、6。
- **占位符：** 每个代码步骤都给了完整代码。改动已有文件的地方，都给了原文定位和替换后的文字。
- **类型一致：**
  - `ParsedCode` / `CodeLine` / `NoteKind` 在 Task 2 定义，Task 3 使用。
  - `CodeToken` / `CODE_THEMES` 在 Task 3 定义，Task 4、5 使用。
  - `renderCodeHtml` 输出的 class / data 属性和 Task 4 的脚本、CSS、E2E 一致：`data-ac-mark`、`data-ac-reveal`、`data-shown`、`.ac__seg[data-step]`。
  - 联动 key `q` / `kv` / `expand` 和 Plan 2a 的 `HeadShare`、维度表一致。
- **中间状态：** 每个任务结束时完整检查都能通过。
  - `figure.spec.ts` 的章节顺序和 `## 手撕` 一节在同一个任务（Task 4）里改。
  - 给 attention-variants 加 `## 手撕` 后，`hasCoding` 仍然是 true（这个知识点本来就有「手撕」题）。
