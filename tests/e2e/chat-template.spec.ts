import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'sft-peft/chat-template/';
const FIG = 'figure.viz-stepper';
const CODE = 'figure.ac';
const TITLE = '「对话模板、loss mask 与 packing」那一页';
const TITLES = ['消息列表', '套上模板', 'token 和角色', '只给助手的回答标签', '打包、块对角掩码和位置重置'];
/** 每个 key 在哪一步看、代码里那一行的字、图里挂了几个元素（格子或格子组，加上读数的那一行） */
const KEYS = {
  header: { step: 1, line: "add(HEADER[m['role']], m['role'], 'header')", n: 6 },
  eot: { step: 1, line: "add(EOT, m['role'], 'eot')", n: 6 },
  label: { step: 3, line: "return [i if r in train_roles and p != 'header' else IGNORE", n: 7 },
  mask: { step: 4, line: 'return (doc[:, None] == doc[None, :]) & (i[None, :] <= i[:, None])', n: 2 },
  pos: { step: 4, line: 'position_ids += list(range(len(ids)))', n: 2 },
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
  await expect(fig.locator('.viz-stepper__count')).toHaveText(`${n + 1} / 5`);
  return fig;
}

test('the stepper: the message list, the template, the roles, the labels and packing with its mask and positions', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await stepTo(page, 0);
  const next = fig.getByRole('button', { name: '下一步 →' });
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  const text = fig.locator('.viz-stepper__text');

  await expect(fig.locator('.viz-stepper__title')).toHaveText(TITLES[0]);
  await expect(fig.locator('rect.ctx__msg')).toHaveCount(5);
  await expect(fig.locator('.ctx__name')).toHaveText(['系统', '用户', '助手', '用户', '助手']);
  await expect(fig.locator('.ctx__msgbox').nth(2)).toContainText('{ role: "assistant", content: "巴黎 。" }');
  await expect(v('msgs')).toHaveText('5 条');
  await expect(fig.locator('.ctx__read')).toContainText('（system 1、user 2、assistant 2）');
  await expect(text).toContainText('5 条，system 1 条、user 2 条、assistant 2 条。');

  await next.click();
  await expect(fig.locator('.viz-stepper__title')).toHaveText(TITLES[1]);
  await expect(fig.locator('rect.ctx__tok')).toHaveCount(23);
  await expect(fig.locator('.ctx__cell .ctx__v').first()).toHaveText('<bos>');
  await expect(fig.locator('.ctx__cell[data-hl="header"] .ctx__v')).toHaveText(['<系统>', '<用户>', '<助手>', '<用户>', '<助手>']);
  await expect(fig.locator('.ctx__cell[data-hl="eot"]')).toHaveCount(5);
  await expect(fig.locator('.ctx__idx')).toHaveCount(23);
  await expect(fig.locator('.ctx__idx').last()).toHaveText('22');
  await expect(fig.locator('rect.ctx__tok--assistant')).toHaveCount(0);
  await expect(v('tokens')).toHaveText('23 个 token');
  await expect(v('header')).toHaveText('5 个');
  await expect(v('eot')).toHaveText('5 个');
  await expect(text).toContainText('一共 23 个。推理时模板在末尾再补一个 <助手>，模型从这里接着写；训练时不补。');

  await next.click();
  await expect(fig.locator('.viz-stepper__title')).toHaveText(TITLES[2]);
  await expect(fig.locator('rect.ctx__tok--system')).toHaveCount(4);
  await expect(fig.locator('rect.ctx__tok--user')).toHaveCount(10);
  await expect(fig.locator('rect.ctx__tok--assistant')).toHaveCount(8);
  await expect(fig.locator('rect.ctx__tok--lab')).toHaveCount(0);
  await expect(v('roles')).toHaveText('system 4、user 10、assistant 8');
  await expect(fig.locator('.ctx__read')).toContainText('，<bos> 1 个');
  await expect(text).toContainText('<bos> 不属于任何一条消息。');

  await next.click();
  await expect(fig.locator('.viz-stepper__title')).toHaveText(TITLES[3]);
  await expect(fig.locator('rect.ctx__labbox--on')).toHaveCount(6);
  await expect(fig.locator('rect.ctx__tok--lab')).toHaveCount(6);
  await expect(fig.locator('.ctx__lab--on')).toHaveText(['巴黎', '。', '<eot>', '柏林', '。', '<eot>']);
  await expect(fig.locator('.ctx__lab:not(.ctx__lab--on)')).toHaveCount(17);
  await expect(fig.locator('.ctx__lab').nth(10)).toHaveText('-100');
  await expect(fig.locator('.ctx__idx')).toHaveCount(0);
  await expect(v('label')).toHaveText('6 个（26%）');
  await expect(fig.locator('.ctx__read')).toContainText('，其余 17 个是 -100');
  await expect(text).toContainText('PyTorch 的 ignore_index 默认就是 -100');

  await next.click();
  await expect(fig.locator('.viz-stepper__title')).toHaveText(TITLES[4]);
  await expect(fig.locator('rect.ctx__tok')).toHaveCount(0);
  await expect(fig.locator('.ctx__prow')).toHaveCount(4);
  await expect(fig.locator('.ctx__krow')).toHaveCount(2);
  await expect(fig.locator('rect.ctx__slot--pad')).toHaveCount(16);
  await expect(fig.locator('.ctx__krow rect.ctx__slot--pad')).toHaveCount(0);
  await expect(fig.locator('rect.ctx__m--on')).toHaveCount(21);
  await expect(fig.locator('rect.ctx__m--cross')).toHaveCount(15);
  await expect(fig.locator('.ctx__pos .ctx__s')).toHaveText(['0', '1', '2', '3', '4', '0', '1', '2']);
  await expect(v('pad')).toHaveText('32 格，16 格是 padding');
  await expect(v('rows')).toHaveText('2 行，0 格 padding');
  await expect(v('mask')).toHaveText('21 个');
  await expect(fig.locator('.ctx__read')).toContainText('，普通的因果掩码多放 15 个');
  await expect(v('pos')).toHaveText('0 1 2 3 4 0 1 2');
  await expect(text).toContainText('按顺序装进长 8 的行只要 2 行。');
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
  // padding 只在图里联动：没有对应的代码行
  await expect(page.locator(`${CODE} .ac__ln[data-hl="pad"]`)).toHaveCount(0);
});

test('pointing at a header, an eot, a label, the mask and a position lights its line, the padding lights its readout; the other cells take no pointer', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  for (const [step, sel, key] of [
    [1, '.ctx__cell[data-hl="header"] rect', 'header'],
    [1, '.ctx__cell[data-hl="eot"] rect', 'eot'],
    [3, 'rect.ctx__labbox--on', 'label'],
    [4, 'rect.ctx__m--on', 'mask'],
    [4, 'rect.ctx__slot--pos', 'pos'],
  ] as const) {
    const fig = await stepTo(page, step, mobile);
    const el = fig.locator(sel).first();
    await el.scrollIntoViewIfNeeded();
    await point(el, mobile);
    await expect(lit, key).toContainText(KEYS[key].line);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(KEYS[key].n + 1);
    // 亮起来看得出：描边换成联动高亮色；块对角的格子换成细的正文色边（联动色和旁边跨样本格子的 --warn 一样）
    const want = await tokenColor(page, key === 'mask' ? '--text' : '--link-hl');
    await expect.poll(() => el.evaluate((r) => getComputedStyle(r).stroke), key).toBe(want);
  }
  let fig = await stepTo(page, 4, mobile);
  const pad = fig.locator('rect.ctx__slot--pad').first();
  await pad.scrollIntoViewIfNeeded();
  await point(pad, mobile);
  await expect(page.locator('[data-hl-on]')).toHaveCount(5); // 4 行各补到 8 的 padding，加上读数的一行
  await expect(fig.locator('.ctx__row-read[data-hl-on]')).toContainText('32 格，16 格是 padding');
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  for (const sel of ['rect.ctx__slot--d0', 'rect.ctx__slot--d1', 'rect.ctx__m--cross', '.ctx__s', '.ctx__head']) expect(await pe(fig.locator(sel).first()), sel).toBe('none');
  fig = await stepTo(page, 0, mobile);
  for (const sel of ['rect.ctx__msg', '.ctx__v', '.ctx__name']) expect(await pe(fig.locator(sel).first()), sel).toBe('none');
  fig = await stepTo(page, 3, mobile);
  for (const sel of ['rect.ctx__tok--content', 'rect.ctx__tok--bos', 'rect.ctx__labbox:not(.ctx__labbox--on)', '.ctx__lab']) expect(await pe(fig.locator(sel).first()), sel).toBe('none');
  // 格子里的字不接指针：点在角色头的字上，落到的是下面的格子
  const head = fig.locator('.ctx__cell[data-hl="header"] .ctx__v').first();
  await head.scrollIntoViewIfNeeded();
  const box = (await head.boundingBox())!;
  const hit = await page.evaluate(([x, y]) => document.elementFromPoint(x, y)?.getAttribute('class'), [box.x + box.width / 2, box.y + box.height / 2]);
  expect(hit).toBe('ctx__tok ctx__tok--header ctx__tok--system');
});

test('the code is the hand-written solution of the page, the page has six questions with one 手撕, and the glossary sends BOS and EOS here', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/sft-peft/chat_template.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def render(messages, add_generation_prompt=False):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(8); // 7 个 @step，加上第 1 步之前 render 的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(3);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(5);
  await expect(code).toContainText('def accumulate(micro_batches):');
  await expect(code).not.toContainText('def per_sample');
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  for (const [type, n] of [['概念', 3], ['对比', 1], ['计算', 1], ['手撕', 1]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="对比"] .qi__q')).toContainText(/^对照本页「图示」一节，/);
  await expect(page.locator('#interview .qi[data-type="对比"] .answer__body')).toContainText('在图上看。');
  await expect(page.locator('#interview .qi[data-qid="chattpl-average"] .answer__body')).toContainText('再平均是 2.5，不等于整批按 token 的 1.75。');
  const article = page.locator('.prose');
  for (const t of [
    'SFT 的目标和数据见「指令微调：SFT 在学什么」那一页，本页讲一条样本怎样变成 token、标签和掩码。',
    'RL 里按 token 还是按回答聚合 loss，见「token 级与序列级 loss 聚合」那一页。',
  ])
    await expect(article).toContainText(t);
  // 缩写表的 BOS、EOS 指向本页
  for (const id of ['#gl-bos', '#gl-eos']) {
    await expect(page.locator(id), id).toHaveCount(1);
    await expect(page.locator(`${id} .gl-pop__link`), id).toHaveCount(0); // 当前页就是详解
  }
  await expect(page.locator('#gl-bos .gl-pop__desc')).toContainText('放在一段输入最前面的特殊 token。');
});

test('the labels take the accent, the headers --text-2, the cross-sample cells --warn, the second sample --ok, and the lit mask a thin --text edge, in dark mode and again in light mode', async ({ page }) => {
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color' | 'strokeWidth') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  for (const scheme of ['dark', 'light'] as const) {
    // 主题在加载时定，所以换了配色要重新打开页面
    await page.emulateMedia({ colorScheme: scheme });
    let fig = await stepTo(page, 1);
    const accent = await tokenColor(page, '--accent');
    const text2 = await tokenColor(page, '--text-2');
    expect(await style(fig.locator('.ctx__cell[data-hl="header"] rect').first(), 'stroke'), scheme).toBe(text2);
    expect(await style(fig.locator('[data-v="tokens"]'), 'color'), scheme).toBe(accent);
    fig = await stepTo(page, 3);
    expect(await style(fig.locator('rect.ctx__tok--lab').first(), 'stroke'), scheme).toBe(accent);
    expect(await style(fig.locator('rect.ctx__labbox--on').first(), 'stroke'), scheme).toBe(accent);
    expect(await style(fig.locator('.ctx__lab--on').first(), 'fill'), scheme).toBe(accent);
    expect(await style(fig.locator('.ctx__lab:not(.ctx__lab--on)').first(), 'fill'), scheme).toBe(text2);
    fig = await stepTo(page, 4);
    expect(await style(fig.locator('rect.ctx__m--on').first(), 'fill'), scheme).toBe(accent);
    expect(await style(fig.locator('rect.ctx__m--cross').first(), 'stroke'), scheme).toBe(await tokenColor(page, '--warn'));
    expect(await style(fig.locator('rect.ctx__slot--d0').first(), 'stroke'), scheme).toBe(accent);
    expect(await style(fig.locator('rect.ctx__slot--d1').first(), 'stroke'), scheme).toBe(await tokenColor(page, '--ok'));
    expect(await style(fig.locator('rect.ctx__slot--pad').first(), 'stroke'), scheme).toBe(text2);
    // 点亮以后：--link-hl 就是 --warn，块对角的格子改成细的正文色边，和跨样本的格子分得开；padding 的框照常换成联动色
    const hl = await tokenColor(page, '--link-hl');
    expect(hl, scheme).toBe(await tokenColor(page, '--warn'));
    await fig.locator('.ctx__mask').evaluate((el) => el.setAttribute('data-hl-on', ''));
    const cell = fig.locator('rect.ctx__m--on').first();
    expect(await style(cell, 'stroke'), scheme).toBe(await tokenColor(page, '--text'));
    expect(await style(cell, 'strokeWidth'), scheme).toBe('0.6px');
    expect(await style(cell, 'fill'), scheme).toBe(accent);
    const pads = fig.locator('.ctx__pads').first(); // 每一行的 padding 各是一组
    await pads.evaluate((el) => el.setAttribute('data-hl-on', ''));
    expect(await style(pads.locator('rect.ctx__slot--pad').first(), 'stroke'), scheme).toBe(hl);
  }
});

test('the figure fits at every step, five pages point here and list it, and it is the second page of the module', async ({ page }) => {
  test.slow();
  const fig = await stepTo(page, 0);
  const next = fig.getByRole('button', { name: '下一步 →' });
  for (let s = 0; s < 5; s++) {
    if (s > 0) await next.click();
    await expectFiguresFit(page);
    // 字和框都在画板里（左右留 1.5、上下留 0.5 个单位：getBBox 的高度含字体的上下留白）
    const out = await fig.locator('.ctx svg').evaluate((svg: SVGSVGElement) => {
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
  expect(related).toEqual(['instruction-tuning', 'rl-env-interface', 'loss-aggregation', 'tool-use-rl', 'hybrid-thinking']);
  for (const [p, where, t] of [
    ['sft-peft/instruction-tuning/', '.prose', `对话数据怎样套上模板、只在回答上算损失、打包成训练样本，见${TITLE}。`],
    ['rl-gym/rl-env-interface/', '#interview .qi[data-qid="gymenv-mask"]', `SFT 的样本怎样按角色打标签，见${TITLE}。`],
    ['alignment-rl/loss-aggregation/', '.prose', `SFT 的损失也有按 token 和按样本两种平均，梯度累积时分母怎样数，见${TITLE}。`],
    ['rl-gym/tool-use-rl/', '#interview .qi[data-qid="toolrl-mask"]', `SFT 里只在助手写的 token 上算损失的做法（标签写 -100），见${TITLE}。`],
    ['reasoning/hybrid-thinking/', '#interview .qi[data-qid="hybrid-switch"]', `对话模板怎样标出角色、多轮的历史里放不放以前各轮的思考，见${TITLE}。`],
  ] as const) {
    await page.goto(p);
    await expect(page.locator(where), p).toContainText(t);
    await expect(page.locator('#related a[href$="sft-peft/chat-template/"]'), p).toHaveCount(1);
  }
  await page.goto('sft-peft/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 2)).toEqual(['instruction-tuning', 'chat-template']);
  await expect(page.locator('article[data-topic="chat-template"]')).toContainText('6 道面试题 · 含手撕');
});
