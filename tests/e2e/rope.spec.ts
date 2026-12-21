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

test('the 对比 answer reads the four clocks at m = 48 and n = 0', async ({ page }) => {
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  await expect(fig.locator('.ropec__freq')).toHaveText(['θ₀ = 1', 'θ₁ = 0.1', 'θ₂ = 0.01', 'θ₃ = 0.001']);
  await expect(fig.locator('.ropec__wave')).toHaveText(['λ ≈ 6.3', 'λ ≈ 63', 'λ ≈ 628', 'λ ≈ 6283']);
  const n = fig.getByLabel('key 位置 n');
  await n.focus();
  await n.press('Home');
  const m = fig.getByLabel('query 位置 m');
  await m.focus();
  await m.press('End');
  await expect(n).toHaveAttribute('aria-valuetext', '0');
  await expect(m).toHaveAttribute('aria-valuetext', '48');
  // 最左边的钟 48 弧度，七圈多；最右边的钟 0.048 弧度
  await expect(fig.locator('[data-pair="0"] .ropec__hand--q')).toHaveAttribute('data-angle', '48');
  await expect(fig.locator('[data-pair="3"] .ropec__hand--q')).toHaveAttribute('data-angle', '0.048');
  const cmp = page.locator('#interview .qi[data-qid="rope-extension-compare"]');
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  const body = cmp.locator('.answer__body');
  await expect(body).toContainText('在图上看。');
  for (const s of [
    '最右边的钟只转了 0.048 弧度（约 2.75°）',
    '依次转了约 7.64、0.764、0.0764、0.00764 圈',
    '频率变成 0.5、0.05、0.005、0.0005',
    '训练时只到 0.48 弧度',
    '频率乘上约 0.607',
    '有 21 对转了 32 圈以上',
  ])
    await expect(body, s).toContainText(s);
  await expect(body).toContainText('见「RoPE 插值：PI、NTK-aware、YaRN 与 LongRoPE」那一页。');
});

test('the answers and the derivation point to the new pages, prefix-caching and kv-tiered-cache point back, and the old Callout is gone', async ({ page }) => {
  await page.goto(URL);
  const q = (id: string) => page.locator(`#interview .qi[data-qid="${id}"]`);
  const BASE = '「RoPE 的 base 与训练长度：调大 base、base 的下界与 PoSE」那一页';
  await expect(q('rope-wavelength')).toContainText(`调大以后能外推多远，见${BASE}。`);
  await expect(q('rope-relative-proof')).toContainText('分数不一定随距离衰减');
  await expect(q('rope-qk-not-v')).toContainText('见「Prefix caching：radix tree、前缀命中与驱逐」那一页「面试追问」一节里讲为什么只能是前缀的那道题。');
  await expect(q('rope-qk-not-v')).toContainText('见「KV 分层缓存与卸载：显存、主机内存与固态硬盘」那一页。');
  await expect(q('rope-qk-not-v')).toContainText('见「MHA / MQA / GQA / MLA」那一页「面试追问」一节里讲 MLA 为什么要单独处理 RoPE 的那道题');
  await expect(q('rope-partial')).toContainText('KV cache 里带位置的是哪一部分，见「partial RoPE：只给一部分维度加位置」那一页。');
  await expect(q('rope-impl-layout')).toContainText(`见${BASE}「面试追问」一节里讲位置用 BF16 存的那道题。`);
  await expect(q('rope-long-context-plan')).toContainText('见「FlashAttention 1/2/3：分块、online softmax 与 split-KV」那一页。');
  const prose = page.locator('.prose');
  for (const s of [
    '见「RoPE 插值：PI、NTK-aware、YaRN 与 LongRoPE」那一页。',
    `调大 base 再在更长的序列上训，见${BASE}。`,
    '只给一部分维度加 RoPE 的做法，见「partial RoPE：只给一部分维度加位置」那一页。',
  ])
    await expect(prose, s).toContainText(s);
  await expect(prose).not.toContainText('第二阶段');
  await expect(page.locator('.callout--ask')).toHaveCount(0);
  await expect(page.locator('.callout--warn')).toHaveCount(1);
  const back = '见「RoPE 旋转位置编码」那一页「面试追问」一节里讲 RoPE 为什么只作用于 q、k 的那道题';
  await page.goto('inference/prefix-caching/');
  await expect(page.locator('#interview .qi[data-qid="prefix-cache-why"]')).toContainText(`改正位置就能对上（把存下的 K 再转过新旧位置之差的角度，${back}）。`);
  await page.goto('inference/kv-tiered-cache/');
  await expect(page.locator('.prose .callout--warn')).toContainText(`这和把已经转过的 K 再转过新旧位置之差的角度是一回事（旋转可以叠加，不算浮点舍入的差别），${back}。`);
});
