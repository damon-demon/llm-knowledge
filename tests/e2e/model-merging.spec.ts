import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'sft-peft/model-merging/';
const FIG = 'figure.viz-stepper';
const CODE = 'figure.ac';
const TITLE = '「模型合并：model soups、task arithmetic、TIES 与 DARE」那一页';
const TITLES = ['任务向量', '任务算术', 'TIES 修剪', 'TIES 选符号', 'TIES 合并', 'DARE'];
/** 每个 key 在哪一步看、代码里那一行的字、图里挂了几个元素（格子的组，加上读数的那一行） */
const KEYS = {
  tv: { step: 0, line: 'return np.asarray(theta_ft) - np.asarray(theta_0)', n: 2 },
  ta: { step: 1, line: 'return np.asarray(theta_0) + lam * _stack(deltas).sum(axis=0)', n: 2 },
  trim: { step: 2, line: 'out[order[:m]] = delta[order[:m]]', n: 4 },
  elect: { step: 3, line: 'return np.sign(_stack(trimmed).sum(axis=0))', n: 2 },
  disjoint: { step: 4, line: 'mean = np.where(agree, t, 0.0).sum(axis=0) / np.maximum(n, 1)', n: 2 },
  dare: { step: 5, line: 'return np.where(keep, delta / (1 - p), 0.0)', n: 2 },
} as const;

/** 按按钮：触屏上点按，免得鼠标停在带 data-hl 的元素上触发悬停高亮 */
async function press(button: Locator, mobile: boolean) {
  if (mobile) await button.tap();
  else await button.click();
}

/** 打开页面，从第 1 步往后走 n 步 */
async function stepTo(page: Page, n: number, mobile = false) {
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  const next = fig.getByRole('button', { name: '下一步 →' });
  for (let i = 0; i < n; i++) await press(next, mobile);
  await expect(fig.locator('.viz-stepper__count')).toHaveText(`${n + 1} / 6`);
  return fig;
}

test('the stepper: the task vectors, task arithmetic, the three steps of TIES and DARE', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await stepTo(page, 0);
  const next = fig.getByRole('button', { name: '下一步 →' });
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  const text = fig.locator('.viz-stepper__text');
  const read = fig.locator('.mgx__read');
  const row = (t: number) => fig.locator(`.mgx__row[data-row="${t}"] .mgx__c--full .mgx__v`);
  const merged = fig.locator('.mgx__merged .mgx__v');

  await expect(fig.locator('.viz-stepper__title')).toHaveText(TITLES[0]);
  await expect(fig.locator('.mgx__c')).toHaveCount(24);
  await expect(fig.locator('.mgx__c--full')).toHaveCount(24);
  await expect(fig.locator('rect.mgx__cell--pos')).toHaveCount(16);
  await expect(fig.locator('rect.mgx__cell--neg')).toHaveCount(8);
  await expect(fig.locator('.mgx__name')).toHaveText(['Δ₁', 'Δ₂', 'Δ₃']);
  await expect(row(1)).toHaveText(['0.40', '−0.50', '−0.03', '0.70', '0.25', '0.06', '0.10', '−0.06']);
  await expect(fig.locator('.mgx__col--x')).toHaveText(['2', '3', '5', '6', '7', '8']);
  await expect(fig.locator('.mgx__merged')).toHaveCount(0);
  await expect(v('conflict')).toHaveText('6 维（第 2、3、5、6、7、8 维）');
  await expect(text).toContainText('有 6 维三个向量的符号不全一样（列号是警示色），其中不少只是很小的值。');

  await next.click();
  await expect(fig.locator('.viz-stepper__title')).toHaveText(TITLES[1]);
  await expect(fig.locator('.mgx__col--x')).toHaveCount(0);
  await expect(fig.locator('.mgx__name')).toHaveText(['Δ₁', 'Δ₂', 'Δ₃', '合并']);
  await expect(merged).toHaveText(['0.40', '0.10', '0.02', '0.25', '−0.05', '−0.01', '−0.22', '0.01']);
  await expect(v('norm')).toHaveText('0.53');
  await expect(text).toContainText('这里 λ = 1/3，就是三个模型权重的平均。');

  await next.click();
  await expect(fig.locator('.viz-stepper__title')).toHaveText(TITLES[2]);
  await expect(fig.locator('.mgx__c--cut')).toHaveCount(12);
  await expect(fig.locator('.mgx__kept')).toHaveCount(3);
  await expect(fig.locator('.mgx__kept .mgx__c')).toHaveCount(12);
  await expect(row(0)).toHaveText(['0.50', '0.60', '0.30', '−0.40']);
  await expect(fig.locator('.mgx__c--cut .mgx__v--dim')).toHaveCount(12);
  await expect(fig.locator('.mgx__col--x')).toHaveText(['2', '5']);
  await expect(fig.locator('.mgx__merged')).toHaveCount(0);
  await expect(v('kept')).toHaveText('4 / 8 个');
  await expect(read).toContainText('，修剪以后符号不一致的 2 维（第 2、5 维）');
  await expect(text).toContainText('丢掉的值绝对值都不超过 0.10；修剪以后，符号不一致的只剩第 2、第 5 维。');

  await next.click();
  await expect(fig.locator('.viz-stepper__title')).toHaveText(TITLES[3]);
  await expect(fig.locator('.mgx__c--against')).toHaveCount(3);
  await expect(fig.locator('.mgx__c--against .mgx__v')).toHaveText(['0.30', '−0.50', '0.25']);
  await expect(fig.locator('.mgx__signs .mgx__v')).toHaveText(['+', '+', '0', '+', '−', '0', '−', '0']);
  await expect(fig.locator('rect.mgx__sign--zero')).toHaveCount(3);
  await expect(v('sign')).toHaveText('+ + 0 + − 0 − 0');
  await expect(text).toContainText('和是 −0.15，选负号');

  await next.click();
  await expect(fig.locator('.viz-stepper__title')).toHaveText(TITLES[4]);
  await expect(fig.locator('.mgx__c--against')).toHaveCount(3);
  await expect(fig.locator('.mgx__signs')).toHaveCount(1);
  await expect(merged).toHaveText(['0.40', '0.40', '0', '0.70', '−0.70', '0', '−0.38', '0']);
  await expect(v('norm')).toHaveText('1.20');
  await expect(read).toContainText('，平均是 0.53');
  await expect(text).toContainText('第 4 维只有 Δ₂ 的 0.70，结果是 0.70；第 5 维是 −0.70；');

  await next.click();
  await expect(fig.locator('.viz-stepper__title')).toHaveText(TITLES[5]);
  await expect(fig.locator('.mgx__signs')).toHaveCount(0);
  await expect(fig.locator('.mgx__c--cut')).toHaveCount(12);
  await expect(fig.locator('.mgx__c--against')).toHaveCount(0);
  await expect(row(0)).toHaveText(['1.20', '0.06', '0.60', '−0.80']);
  await expect(merged).toHaveText(['0.47', '0.40', '−0.02', '0.02', '−0.10', '0', '−0.51', '0']);
  await expect(v('norm')).toHaveText('0.80');
  await expect(read).toContainText('，平均是 0.53；留下 4、4、4 个');
  await expect(text).toContainText('固定种子 8 的掩码，这次每个向量都留下 4 个');
  await expect(next).toHaveAttribute('aria-disabled', 'true');
  expect(errors).toEqual([]);
});

test('each linked line of the code lights its part of the figure at its step', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  for (const [key, k] of Object.entries(KEYS)) {
    const fig = await stepTo(page, k.step, mobile);
    const line = page.locator(`${CODE} .ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(k.line);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(fig.locator('[data-hl-on]'), key).toHaveCount(k.n);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(k.n + 1);
  }
});

test('pointing at a vector, a merged cell, a kept cell and a sign lights its line; the other cells take no pointer', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  for (const [step, sel, key] of [
    [0, '.mgx__deltas rect.mgx__cell', 'tv'],
    [1, '.mgx__merged rect.mgx__cell', 'ta'],
    [2, '.mgx__kept rect.mgx__cell', 'trim'],
    [3, 'rect.mgx__sign', 'elect'],
    [4, '.mgx__merged rect.mgx__cell', 'disjoint'],
    [5, '.mgx__merged rect.mgx__cell', 'dare'],
  ] as const) {
    const fig = await stepTo(page, step, mobile);
    const el = fig.locator(sel).first();
    await el.scrollIntoViewIfNeeded();
    await point(el, mobile);
    await expect(lit, key).toContainText(KEYS[key].line);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(KEYS[key].n + 1);
    await expect(fig.locator('.mgx__row-read[data-hl-on]'), key).toHaveCount(1);
    // 亮起来看得出：描边换成联动高亮色，和格子的填充不一样
    const want = await tokenColor(page, '--link-hl');
    await expect.poll(() => el.evaluate((r) => getComputedStyle(r).stroke), key).toBe(want);
    expect(await el.evaluate((r) => getComputedStyle(r).fill), key).not.toBe(want);
  }
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  let fig = await stepTo(page, 1, mobile);
  for (const sel of ['.mgx__deltas rect.mgx__cell', '.mgx__v', '.mgx__name', '.mgx__col']) expect(await pe(fig.locator(sel).first()), sel).toBe('none');
  fig = await stepTo(page, 2, mobile);
  expect(await pe(fig.locator('.mgx__c--cut rect').first()), 'cut').toBe('none');
  fig = await stepTo(page, 4, mobile);
  for (const sel of ['.mgx__c--against rect', '.mgx__c--full rect']) expect(await pe(fig.locator(sel).first()), sel).toBe('none');
  // 格子里的字不接指针：点在合并一行的数上，落到的是下面的格子
  const num = fig.locator('.mgx__merged .mgx__v').first();
  await num.scrollIntoViewIfNeeded();
  const box = (await num.boundingBox())!;
  const hit = await page.evaluate(([x, y]) => document.elementFromPoint(x, y)?.getAttribute('class'), [box.x + box.width / 2, box.y + box.height / 2]);
  expect(hit).toBe('mgx__cell mgx__cell--pos');
});

test('the code is the hand-written solution of the page, the page has six questions with one 手撕, and the glossary sends TIES and DARE here', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/sft-peft/model_merging.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def task_vector(theta_ft, theta_0):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(9); // 8 个 @step，加上第 1 步之前 task_vector 的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(4);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(2);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(6);
  await expect(code).toContainText('def greedy_soup(thetas, val_score):');
  await expect(code).not.toContainText('def figure');
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  for (const [type, n] of [['概念', 2], ['对比', 1], ['计算', 1], ['开放', 1], ['手撕', 1]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  const cmp = page.locator('#interview .qi[data-qid="merge-compare"]');
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  await expect(cmp.locator('.answer__body')).toContainText('在图上看。');
  await expect(cmp.locator('.answer__body')).toContainText('符号不一致的维从 6 个降到 2 个（第 2、5 维）');
  await expect(page.locator('#interview .qi[data-qid="merge-dare"] .answer__body')).toContainText('这是本页按伯努利分布算的');
  await expect(page.locator('#interview .qi[data-qid="merge-code"] .answer__body')).toContainText('文档说它是很粗的近似');
  const article = page.locator('.prose');
  for (const t of [
    '合并 LoRA 的低秩更新、怎样合并回权重，见「LoRA：低秩更新、α/r 与合并回去」那一页。',
    '退火以后把几次退火平均，见「Mid-training 与退火：最后阶段喂什么数据」那一页。',
  ])
    await expect(article).toContainText(t);
  // 2026 年 6 月以后的论文只在答案里
  for (const id of ['2606.02252', '2606.03391', '2607.27240', '2610.03199']) {
    await expect(article, id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
  // 缩写表的 TIES、DARE 指向本页
  for (const id of ['#gl-ties', '#gl-dare']) {
    await expect(page.locator(id), id).toHaveCount(1);
    await expect(page.locator(`${id} .gl-pop__link`), id).toHaveCount(0); // 当前页就是详解
  }
  await expect(page.locator('#gl-dare .gl-pop__desc')).toContainText('留下的乘上 1/(1 − p)');
});

test('positive cells take the accent, negative ones the purple, cut cells a dashed --text-2 edge and the cells against the sign a dashed --warn edge that dims while another part is lit, in dark mode and again in light mode', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color' | 'strokeDasharray' | 'opacity') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  for (const scheme of ['dark', 'light'] as const) {
    // 主题在加载时定，所以换了配色要重新打开页面
    await page.emulateMedia({ colorScheme: scheme });
    let fig = await stepTo(page, 0);
    const accent = await tokenColor(page, '--accent');
    expect(await style(fig.locator('rect.mgx__cell--pos').first(), 'stroke'), scheme).toBe(accent);
    expect(await style(fig.locator('rect.mgx__cell--neg').first(), 'stroke'), scheme).toBe(await tokenColor(page, '--viz-latent'));
    expect(await style(fig.locator('.mgx__col--x').first(), 'fill'), scheme).toBe(await tokenColor(page, '--warn-text'));
    expect(await style(fig.locator('.mgx__col:not(.mgx__col--x)').first(), 'fill'), scheme).toBe(await tokenColor(page, '--text-2'));
    expect(await style(fig.locator('[data-v="conflict"]'), 'color'), scheme).toBe(accent);
    fig = await stepTo(page, 2);
    const cut = fig.locator('rect.mgx__cell--cut').first();
    expect(await style(cut, 'stroke'), scheme).toBe(await tokenColor(page, '--text-2'));
    expect(await style(cut, 'strokeDasharray'), scheme).toBe('3px, 2px');
    fig = await stepTo(page, 3);
    const against = fig.locator('rect.mgx__cell--against').first();
    expect(await style(against, 'stroke'), scheme).toBe(await tokenColor(page, '--warn'));
    expect(await style(against, 'strokeDasharray'), scheme).toBe('3px, 2px');
    expect(await style(fig.locator('rect.mgx__sign--zero').first(), 'stroke'), scheme).toBe(await tokenColor(page, '--border'));
    // 点亮符号一行时，和选出的符号相反的格子是这一步要说明的东西，不变淡
    const sign = fig.locator('rect.mgx__sign').first();
    await sign.scrollIntoViewIfNeeded();
    await point(sign, mobile);
    await expect.poll(() => style(sign, 'stroke'), scheme).toBe(await tokenColor(page, '--link-hl'));
    expect(await style(fig.locator('.mgx__c--against').first(), 'opacity'), scheme).toBe('1');
    // 点亮合并的一行时，和联动色一样的警示色虚线框跟着变淡
    fig = await stepTo(page, 4);
    const cell = fig.locator('.mgx__merged rect.mgx__cell').first();
    await cell.scrollIntoViewIfNeeded();
    await point(cell, mobile);
    await expect.poll(() => style(fig.locator('.mgx__c--against').first(), 'opacity'), scheme).toBe('0.25');
  }
});

test('the figure fits at every step, mid-training-annealing points here, three pages list it, and it is the eighth page of the module', async ({ page }) => {
  test.slow();
  const fig = await stepTo(page, 0);
  const next = fig.getByRole('button', { name: '下一步 →' });
  for (let s = 0; s < 6; s++) {
    if (s > 0) await next.click();
    await expectFiguresFit(page);
    // 字和框都在画板里（左右留 1.5、上下留 0.5 个单位：getBBox 的高度含字体的上下留白）
    const out = await fig.locator('.mgx svg').evaluate((svg: SVGSVGElement) => {
      const vb = svg.viewBox.baseVal;
      return [...svg.querySelectorAll<SVGGraphicsElement>('text, rect')]
        .filter((t) => {
          const b = t.getBBox();
          return b.x < vb.x + 1.5 || b.y < vb.y + 0.5 || b.x + b.width > vb.x + vb.width - 1.5 || b.y + b.height > vb.y + vb.height - 0.5;
        })
        .map((t) => t.textContent || t.getAttribute('class'));
    });
    expect(out, `step ${s + 1}`).toEqual([]);
  }
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['lora', 'peft-variants', 'catastrophic-forgetting', 'mid-training-annealing']);
  await page.goto('pretraining/mid-training-annealing/');
  await expect(page.locator('#interview .qi[data-qid="midtrain-mix-risk"]')).toContainText(`不是几次独立的退火。权重平均和模型合并的一般做法见${TITLE}。`);
  for (const p of ['pretraining/mid-training-annealing/', 'sft-peft/lora/', 'sft-peft/peft-variants/']) {
    await page.goto(p);
    await expect(page.locator('#related a[href$="sft-peft/model-merging/"]'), p).toHaveCount(1);
  }
  await page.goto('sft-peft/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 8)).toEqual(['instruction-tuning', 'chat-template', 'sft-data-selection', 'sft-data-synthesis', 'lora', 'qlora', 'peft-variants', 'model-merging']);
  await expect(page.locator('article[data-topic="model-merging"]')).toContainText('6 道面试题 · 含手撕');
});
