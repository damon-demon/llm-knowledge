import { expect, test, type Page } from '@playwright/test';
import { expectFiguresFit } from './viz-helpers';

const URL = 'position-encoding/partial-rope/';
const TITLE = '「partial RoPE：只给一部分维度加位置」那一页';
/** 维度表第 i 列（不算行名）的七格 */
const column = (page: Page, i: number) =>
  page.locator('figure.cmp tbody tr').evaluateAll((rs, j) => rs.map((r) => r.querySelectorAll('td')[j]?.textContent?.trim()), i);

test('the table compares seven ways to add positions on four dimensions, which dimensions rotate is the key column, with no empty board', async ({ page }) => {
  await page.goto(URL);
  const fig = page.locator('figure.cmp');
  await expect(fig.locator('thead th')).toHaveText(['做法', '转哪些维度', '频率', 'KV cache 里带位置的', '代表结果']);
  await expect(fig.locator('tbody th')).toHaveText(['全量 RoPE', 'NeoX 式', 'p-RoPE', 'MLA 的解耦', 'MHA2MLA', 'RoPE-ID', 'NoPE']);
  await expect(fig.locator('thead th.cmp__key')).toHaveText('转哪些维度');
  await expect(fig.locator('tbody td.cmp__key')).toHaveCount(7);
  expect(await column(page, 0)).toEqual(['全部维度', '每个 head 的前 25%', '去掉最低频的几对', '另加的 64 维', '按贡献挑的几对', '每个 head 的一半', '不转']);
  expect(await column(page, 1)).toEqual(['在全部维度上排开', '在被转的维上排开', '原来的高频', '在 64 维上排开', '原来的那几对', '32 到 2048 一圈', '没有']);
  expect(await column(page, 2)).toEqual(['整个 key', 'key 的前 25%', 'key 里留下的对', '共享的 64 维 key', '每个 head 留的对', 'key 的一半', '没有']);
  expect(await column(page, 3)).toEqual(['对照组', '约 10% 就和全量一样', '困惑度略低', '缓存是 MHA 的 1.8%', '0.6% 到 1% 的数据', '不微调，和 YaRN 相当', '可能有 loss 尖峰']);
  await expect(fig.locator('.cmp__panel')).toHaveCount(0);
  await expect(fig.locator('.cmp__board')).toBeHidden();
  const cap = fig.locator('figcaption');
  await expect(cap).toContainText('NeoX 式的 25% 是 GPT-NeoX-20B 的设置（2204.06745），MLA 的 64 维是 DeepSeek-V2 的设置（2405.04434）。');
  await expect(cap).toContainText('在 Wiki 上的验证困惑度 4.4414，RoPE 是 4.4627（2410.06205 表 2）');
  await expect(cap).toContainText('MLA 是 DeepSeek-V2 每个 token、每层缓存的 576 个数，128 个 head、每个 128 维的 MHA 要 32,768 个（2405.04434 表 1、§3.1.2）');
  await expect(cap).toContainText('微调用的 token 约是预训练的 0.6% 到 1%（arXiv 摘要页和 v1 写的是 0.3% 到 0.6%）');
  await expect(cap).toContainText('加按长度调的温度以后是 30.83，预先知道长度的 YaRN 是 30.25，原来的 RoPE 是 0.03（表 1）');
  // 图注和格子里没有 2026 年 6 月以后的论文
  for (const id of ['2606.21249', '2607.19363', '2611.23035']) await expect(fig, id).not.toContainText(id);
  await expectFiguresFit(page);
});

test('the page has five questions without a 手撕 one, shows the optional solution, and keeps window papers in the answers', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  for (const [type, n] of [['概念', 2], ['对比', 1], ['计算', 1], ['开放', 1], ['手撕', 0]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  const cmp = page.locator('#interview .qi[data-qid="partrope-compare"]');
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  const body = cmp.locator('.answer__body');
  await expect(body).toContainText('在图上看。');
  for (const s of ['NeoX 式和 RoPE-ID 是每个 head 固定的一部分，p-RoPE 和 MHA2MLA 是从原来的对里去掉一些，MLA 是另加的 64 维', '「频率」那一列里，NeoX 式和 MLA 在被转的维上重新排开，p-RoPE 和 MHA2MLA 沿用原来的那几对', '「转哪些维度」那一列分三种', '只有 RoPE-ID 换成了一套高频', '只有 MLA 是所有 head 共享的一份'])
    await expect(body, s).toContainText(s);
  await expect(body).toContainText('K 和 V 怎样只存一份，见「PagedAttention：分页的 KV cache、块表与写时复制」那一页「面试追问」一节里算每个 token 的 KV 占多少的那道题。');
  await expect(body).toContainText('为什么要解耦，见「MHA / MQA / GQA / MLA」那一页「面试追问」一节里讲 MLA 为什么要单独处理 RoPE 的那道题。');
  const calc = page.locator('#interview .qi[data-qid="partrope-calc"]');
  for (const s of ['是第 12 到 15 对，共 4 对', '只有第 46、47 对，共 2 对', '的第 23 到 31 对共 9 对', '第 8 到 11 对转不满一圈', '转 32 维是 512 KiB，是原来的 1/4', '约 5,441', '约 47,117', '全转 128 维是 2 MiB', '35,333'])
    await expect(calc, s).toContainText(s);
  await expect(page.locator('#interview .qi[data-qid="partrope-lowfreq"]')).toContainText('QK-norm 本身见「QK-norm 与 attention logit 增长」那一页。');
  await expect(page.locator('#interview .qi[data-qid="partrope-design"]')).toContainText('见本页「面试追问」一节里算转不满一圈的对的那道题');
  const code = page.locator('figure.ac');
  await expect(code.locator('.ac__file')).toHaveText('solutions/position-encoding/partial_rope.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def inv_freq(n, base=10000.0):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 6 个 @step，加上第 1 步之前 inv_freq 的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(0);
  await expect(code).toContainText('return torch.cat((rotate(x_rot, pos, inv_freq(rot_dims, base)), x_pass), dim=-1)');
  await expect(code).toContainText('k_rope = apply_rope(k_r, cos, sin).expand(q_c.shape[0], -1, -1)');
  for (const t of ['def incomplete_pairs', 'def rope_table_bytes', 'def kv_per_token', 'def _check_rot', 'def rotate_half']) await expect(code).not.toContainText(t);
  const prose = page.locator('.prose');
  await expect(prose).toContainText('RoPE 本身的推导见「RoPE 旋转位置编码」那一页，改频率的插值办法见「RoPE 插值：PI、NTK-aware、YaRN 与 LongRoPE」那一页。');
  // 2026 年 6 月以后的论文只在答案里
  for (const id of ['2606.21249', '2607.19363', '2611.23035']) {
    await expect(prose, id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
    await expect(page.locator('ul.keypoints'), id).not.toContainText(id);
  }
});

test('rope and rope-interpolation list it as related both ways, rope-interpolation points here, and it is the last page of the module so far', async ({ page }) => {
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['rope', 'rope-interpolation']);
  for (const p of ['position-encoding/rope/', 'position-encoding/rope-interpolation/']) {
    await page.goto(p);
    await expect(page.locator('#related a[href$="position-encoding/partial-rope/"]'), p).toHaveCount(1);
  }
  await expect(page.locator('#interview .qi[data-qid="ropeinterp-compare"]')).toContainText(`哪些维度带 RoPE、共享的 key 怎样拼进每个 head，见${TITLE}。`);
  await page.goto('position-encoding/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids).toEqual(['rope', 'rope-interpolation', 'rope-base-length', 'partial-rope']);
  // 没有手撕题，但正文有「手撕」一节，卡片也写「含手撕」
  await expect(page.locator('article[data-topic="partial-rope"]')).toContainText('5 道面试题 · 含手撕');
  // 首页的「位置编码」卡片：4 个知识点、23 道题
  await page.goto('');
  await expect(page.locator('a[data-module="position-encoding"]')).toContainText('4 个知识点 · 23 题');
});
