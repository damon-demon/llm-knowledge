import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit } from './viz-helpers';

const URL = 'optimization/shampoo-soap/';
const TITLE = '「Shampoo 与 Adafactor：Kronecker 预条件与分解的二阶矩」那一页';
/** 一格的文字，公式换回 $TeX$ */
const column = (page: Page, i: number) =>
  page.locator('figure.cmp tbody tr').evaluateAll(
    (rs, j) =>
      rs.map((r) => {
        const c = r.querySelectorAll('td')[j]?.cloneNode(true) as HTMLElement;
        c.querySelectorAll('.katex').forEach((k) => k.replaceWith(`$${k.querySelector('annotation')?.textContent ?? ''}$`));
        return c.textContent?.trim();
      }),
    i,
  );
/** 一个 KaTeX 公式的 TeX 原文里含有 s */
const tex = (loc: Locator, s: string) => expect(loc.locator('annotation[encoding="application/x-tex"]', { hasText: s }), s).not.toHaveCount(0);

test('the table compares five optimizers on how they store the second moment, the state of a 4096 × 4096 matrix and the extra computation, with no empty board', async ({ page }) => {
  await page.goto(URL);
  const fig = page.locator('figure.cmp');
  await expect(fig.locator('thead th')).toHaveText(['优化器', '二阶矩怎样存', '4096 × 4096 的状态', '额外的计算']);
  await expect(fig.locator('tbody th')).toHaveText(['AdamW', 'Adafactor', 'Shampoo', 'SOAP', 'Muon']);
  await expect(fig.locator('thead th.cmp__key')).toHaveText('二阶矩怎样存');
  await expect(fig.locator('tbody td.cmp__key')).toHaveCount(5);
  expect(await column(page, 0)).toEqual(['每个元素一个 $v$', '每行、每列一个均值', '左右两个因子 $L$、$R$', '特征基里的 $v$', '不存']);
  // 和 solutions/optimization/shampoo.py 的 state_floats 在 4096 × 4096 上乘 4 字节一样
  expect(await column(page, 1)).toEqual(['128 MiB', '32 KiB', '128 MiB', '384 MiB', '64 MiB']);
  expect(await column(page, 2)).toEqual(['无', '一次外积', '隔几十步重算逆根', '每 $f$ 步换特征基', '5 步 Newton–Schulz']);
  await expect(fig.locator('.cmp__panel')).toHaveCount(0);
  await expect(fig.locator('.cmp__board')).toBeHidden();
  const cap = fig.locator('figcaption');
  for (const t of [
    '底色突出的一列「二阶矩怎样存」决定了另外两列',
    '实际的实现还存动量、grafting 的状态和算好的逆根',
    '本页「手撕」一节的 state_floats 算这一列，测试核对了。',
    '1802.09568 v2 隔 20 到 100 步才重算逆根',
    '2409.11321 v2 的主要实验取 10',
    'LM1B 上的 attention 模型每秒 3.5 步，Adam 是 4.9 步',
    '训 60 个 epoch，就达到 SGD 加 Nesterov 动量 90 个 epoch 的验证准确率',
    '比 AdamW 迭代次数降低 40% 以上、墙钟时间降低 35% 以上',
    '在 0.1B 时约 1.4 倍，在 1.2B 时约 1.1 倍',
    '在 0.1B 是 1.3 倍',
  ])
    await expect(cap, t).toContainText(t);
  await tex(cap, '4096\\times4096');
  // 图注和表里不放 2026 年 6 月以后的论文
  await expect(fig).not.toContainText(/26(0[6-9]|1[0-2])\.\d{5}/);
  await expectFiguresFit(page);
});

test('the page has five questions without a 手撕 question, shows the optional solution, pins the numbers of its answers and keeps window papers in the answers', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  for (const [type, n] of [['概念', 2], ['计算', 1], ['对比', 1], ['开放', 1], ['手撕', 0]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('#overview .stat__v')).toHaveText(['−1/4', '32 KiB', '40%']);
  const cmp = page.locator('#interview .qi[data-qid="shampoo-compare"]');
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  for (const t of ['AdamW 128 MiB，Adafactor 32 KiB，Shampoo 128 MiB', '384 MiB，Muon 64 MiB', 'Adafactor 只有 AdamW 的 1/4096', 'SOAP 是 AdamW 的 3 倍', '1802.09568 v2 隔 20 到 100 步', '主要实验取 10', '在 520M 以下约快 1.3 倍，1.2B 时只剩约 1.1 倍', '（本页的读法）', '在图上看。', '用 Newton–Schulz 把动量（Nesterov 时是它和梯度的插值）换成奇异值大都接近 1 的矩阵。'])
    await expect(cmp, t).toContainText(t);
  await tex(cmp, '4096\\times4096');
  const calc = page.locator('#interview .qi[data-qid="shampoo-calc"]');
  for (const t of ['1 PiB', '128 MiB', '32 KiB', '384 MiB，是 AdamW 的 3 倍', '64 MiB（本页算的）', '是 AdamW 的 2.125 倍', '正好和 AdamW 一样', '1/32.5（本页算的）', '1024、2048、4096、8192', '2309.06497 v1 §4.2.1 说', '文档写 weight_decay 默认 1e-2，代码是 0.0', '第 1 步是 0'])
    await expect(calc, t).toContainText(t);
  for (const s of ['4096^4 = 2^{48}', '2\\times4096^2', '4096 + 4096 = 8192', '6\\times4096^2', '4096^2 + 16384^2', '64\\times2\\times1024^2', '4096^3 + 16384^3', '64\\times2\\times1024^3', '2\\times4096\\times16384', '\\hat\\beta_{2,t} = 1 - t^{-0.8}', '\\rho_t = \\min(10^{-2}, 1/\\sqrt t)', '\\epsilon_2 = 10^{-3}', '\\epsilon_1 = 10^{-30}', 'd = 1', '2d_{\\text{out}}^2 + 2d_{\\text{in}}^2 + 3d_{\\text{out}}d_{\\text{in}}'])
    await tex(calc, s);
  const kron = page.locator('#interview .qi[data-qid="shampoo-kron"]');
  for (const t of ['FP32 正好 1 PiB', '（本页算的）', '（本页的测试核对了）', '（本页的读法）', '隔 20 到 100 步才重算一次矩阵的根', '系数 0.9 的动量', '大约超过 1200', 'Agarwal 等人 2020 年的工作', '1802.09568 本身没有 grafting'])
    await expect(kron, t).toContainText(t);
  for (const s of ['4096^4 = 2^{48}', '-1/(2k)', 'U\\Sigma^{-1/2}\\Sigma\\Sigma^{-1/2}V^\\top = UV^\\top', '\\sigma/\\sqrt{\\sigma^2 + \\epsilon_0}', '\\epsilon_0 \\to 0'])
    await tex(kron, s);
  const soap = page.locator('#interview .qi[data-qid="shampoo-soap"]');
  for (const t of ['360m、660m', '降低 40% 以上', '降低 35% 以上', '两项都降低约 20%', '比 AdamW 迭代次数降低 25%、比 Shampoo 约 10%', '作者说是初步的分析', '（本页的测试核对了，次幂取', '只在一边转的版本升高得更多', '和 Shampoo 持平或略好', '都是单位阵时就是没有偏差修正的 Adam（本页的测试核对了）'])
    await expect(soap, t).toContainText(t);
  for (const s of ['f = 10', 'f = 80', '\\sqrt{\\operatorname{tr}L}', '\\sqrt{\\lambda_i\\mu_j/\\operatorname{tr}L}', '\\lambda_i\\mu_j/\\sum_i\\lambda_i'])
    await tex(soap, s);
  const scale = page.locator('#interview .qi[data-qid="shampoo-scale"]');
  for (const t of ['从 0.1B 的 1.4 倍降到 1.2B 的 1.1 倍', '53.1%', '隔 20 步 12.80%', '隔 50 步 5.15%', '隔 100 步 1.98%', '77.4% 到 77.5%', '最多比逐元素的自适应方法长 10%', '步数是它的 1/1.5、墙钟时间是 1/1.35', '0.003 nats', '降低 68%', '1/6.5', '15% 到 20%', '124M 到 760M'])
    await expect(scale, t).toContainText(t);
  const code = page.locator('figure.ac');
  await expect(code.locator('.ac__file')).toHaveText('solutions/optimization/shampoo.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def mat_power(A, p):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前 mat_power 的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(0);
  for (const t of ['W = W - lr * mat_power(L, -0.25) @ G @ mat_power(R, -0.25)', 'V = r @ c / max(r.mean(), eps1)', 'W = W - lr * QL @ N @ QR.T'])
    await expect(code).toContainText(t);
  for (const t of ['def soap_factors', 'def eigenbasis', 'def state_floats', 'def _check_spd']) await expect(code).not.toContainText(t);
  const prose = page.locator('.prose');
  await expect(prose.locator('mark')).toHaveCount(1);
  for (const t of [
    'Muon 和 Newton–Schulz 迭代，见「Muon 与 MuonClip：Newton–Schulz 正交化」那一页。',
    '下的最速下降和范数视角，见「Lion 与符号更新：signSGD、Lion 与最速下降的范数视角」那一页。',
    '和偏差修正，见「SGD、动量与 Adam：偏差修正、ε 与 β₂」那一页。',
    '（三种形状、四组设置）',
    '是形状相容的任意矩阵），',
    '是单位阵，',
    '一样，不标步数时写',
    '是逐元素取最大绝对值的范数。',
    '两种写法里第',
    '两个下限都起作用（',
    '整句核对报错，np.True_、np.False_ 也拒绝，空矩阵、不对称的矩阵、非有限的幂、步数、d_out 和 d_in、不是整数的块都报错',
  ])
    await expect(prose, t).toContainText(t);
  for (const s of ['W_{t+1} = W_t - \\dots', 'W_t = W_{t-1} - \\dots']) await tex(prose, s);
  for (const id of ['2610.18695', '2611.16905', '2612.27616']) {
    await expect(prose, id).not.toContainText(id);
    await expect(page.locator('#overview'), id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
});

test('muon and lion-sign-descent list it as related both ways and point here, and it is the fifth page of the module', async ({ page }) => {
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['muon', 'optimizer-memory', 'lion-sign-descent']);
  const CASES = [
    ['optimization/muon/', `、要满足哪些条件，以及用两个 Kronecker 因子做预条件的 Shampoo、SOAP 和只存每行、每列二阶矩的 Adafactor，见${TITLE}。`],
    ['optimization/lion-sign-descent/', `按两个 Kronecker 因子给整个矩阵做预条件的 Shampoo、SOAP，以及只存每行、每列二阶矩的 Adafactor，见${TITLE}。`],
  ] as const;
  for (const [p, text] of CASES) {
    await page.goto(p);
    await expect(page.locator('#related a[href$="optimization/shampoo-soap/"]'), p).toHaveCount(1);
    await expect(page.locator('.prose').filter({ hasText: text }), p).toHaveCount(1);
  }
  await page.goto('optimization/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 5)).toEqual(['sgd-momentum-adam', 'adamw-weight-decay', 'lion-sign-descent', 'muon', 'shampoo-soap']);
  // 没有手撕题，但正文有「手撕」一节，卡片也写「含手撕」
  await expect(page.locator('article[data-topic="shampoo-soap"]')).toContainText('5 道面试题 · 含手撕');
});
