import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'sft-peft/lora/';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const TITLE = '「LoRA：低秩更新、α/r 与合并回去」那一页';
const MODS = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'] as const;
const LINES = {
  params: 'return r * (d_in + d_out)',
  mem: 'lora = BYTES_FROZEN * total + BYTES_TRAIN * trainable',
  flops: 'return (4 * n_mm + 6 * trainable) / (6 * n_mm)',
} as const;

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, name: string) => fig.getByRole('slider', { name, exact: true });
const reads = (fig: Locator) => Promise.all(['params', 'share', 'file', 'full', 'lora', 'flops'].map((k) => fig.locator(`[data-v="${k}"]`).textContent()));

test('every slider track is wider than 100px and every name is one line; q_proj and v_proj at r = 8: 3,407,872, 0.042%, 16.1 GB and 66.7%, and each switch adds its dot', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.lox');
  // 名字写短（D190 以后放不下会换行）：每个滑块的轨道都要比 100 像素宽，名字只占一行（一行约 23px）
  for (const name of ['秩 r', ...MODS]) {
    expect((await slider(fig, name).boundingBox())!.width, name).toBeGreaterThan(100);
    expect((await fig.locator('.viz-slider__label span', { hasText: new RegExp(`^${name}$`) }).boundingBox())!.height, name).toBeLessThan(30);
  }
  await expect(box).toHaveAttribute('data-r', '8');
  await expect(box).toHaveAttribute('data-on', 'q_proj,v_proj');
  await expect(slider(fig, '秩 r')).toHaveAttribute('aria-valuetext', '8');
  for (const m of MODS) await expect(slider(fig, m), m).toHaveAttribute('aria-valuetext', m === 'q_proj' || m === 'v_proj' ? '开' : '关');
  expect(await reads(fig)).toEqual(['3,407,872', '0.042%', '6.8 MB', '128.5 GB', '16.1 GB', '66.7%']);
  await expect(fig.locator('.lox__mod circle.lox__full')).toHaveCount(8);
  await expect(fig.locator('.lox__mod circle.lox__lora')).toHaveCount(3);
  await expect(fig.locator('.lox__mod--off')).toHaveCount(5);
  await expect(fig.locator('.lox__row[data-hl="mem"]')).toHaveText('显存（不含激活）：全量微调 128.5 GB，LoRA 16.1 GB');
  await expect(fig.locator('.lox__row').nth(1)).toHaveText('A 和 B 存成 BF16：6.8 MB（整个模型 16.1 GB）');
  // q_proj 的实心点在空心点左边 2.4 个数量级（65,536 对 16,777,216）
  const q = fig.locator('[data-mod="q_proj"]');
  const gap = Number(await q.locator('circle.lox__full').getAttribute('cx')) - Number(await q.locator('circle.lox__lora').getAttribute('cx'));
  expect(gap / ((334 - 70) / 7)).toBeCloseTo(Math.log10(16_777_216 / 65_536), 2);

  // 7 个都打开、r = 16：41,943,040，0.52%，16.7 GB，67.2%
  for (const m of MODS) await slider(fig, m).press('End');
  await slider(fig, '秩 r').press('ArrowRight');
  await expect(box).toHaveAttribute('data-r', '16');
  await expect(box).toHaveAttribute('data-on', MODS.join(','));
  expect(await reads(fig)).toEqual(['41,943,040', '0.52%', '83.9 MB', '128.5 GB', '16.7 GB', '67.2%']);
  await expect(fig.locator('.lox__mod circle.lox__lora')).toHaveCount(8);
  await expect(fig.locator('.lox__mod--off')).toHaveCount(0);
  // r = 256：8.4%，模型状态也只到 26.8 GB，FLOPs 75.6%
  await slider(fig, '秩 r').press('End');
  await expect(box).toHaveAttribute('data-r', '256');
  expect(await reads(fig)).toEqual(['671,088,640', '8.4%', '1342.2 MB', '128.5 GB', '26.8 GB', '75.6%']);
  await slider(fig, '秩 r').press('Home');
  await expect(box).toHaveAttribute('data-r', '1');
  expect(await reads(fig)).toEqual(['2,621,440', '0.033%', '5.2 MB', '128.5 GB', '16.1 GB', '66.7%']);
  // 全关：没有实心点，可训练参数是 0
  for (const m of MODS) await slider(fig, m).press('Home');
  await expect(box).toHaveAttribute('data-on', '');
  expect(await reads(fig)).toEqual(['0', '0%', '0.0 MB', '128.5 GB', '16.1 GB', '66.7%']);
  await expect(fig.locator('.lox__mod circle.lox__lora')).toHaveCount(0);
  expect(errors).toEqual([]);
});

test('each linked line lights its part of the figure, and pointing at the figure lights the line', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  /** 初值时每个 key 在图里挂了几个元素：params 是两个实心点、整个模型一行的实心点和第一行读数 */
  const IN_FIG = { params: 4, mem: 1, flops: 1 } as const;
  for (const key of ['params', 'mem', 'flops'] as const) {
    const fig = await open(page);
    const line = page.locator(`${CODE} .ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(fig.locator('[data-hl-on]'), key).toHaveCount(IN_FIG[key]);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(IN_FIG[key] + 1);
    await expect(fig.locator('circle.lox__lora.lox__dead'), key).toHaveCSS('opacity', key === 'params' ? '1' : '0.25');
  }
  const fig = await open(page);
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  // 指着 v_proj 的实心点，亮的是 params 那一行
  const dot = fig.locator('[data-mod="v_proj"] circle.lox__lora');
  await dot.scrollIntoViewIfNeeded();
  await point(dot, mobile);
  await expect(lit).toContainText(LINES.params);
  await expect(page.locator('[data-hl-on]')).toHaveCount(IN_FIG.params + 1);
  await point(fig.locator('.lox__row[data-hl="flops"]'), mobile);
  await expect(lit).toContainText(LINES.flops);
  await point(fig.locator('.lox__row[data-hl="mem"]'), mobile);
  await expect(lit).toContainText(LINES.mem);
  // 实心点中间落到的是它自己，点外面 6.5 个单位（还在半径 9 的透明大圆里）落到的是大圆；空心点、连线、网格、字不接指针
  const b = (await fig.locator('[data-mod="q_proj"] circle.lox__lora').boundingBox())!;
  const at = (dx: number) => page.evaluate(([x, y]) => document.elementFromPoint(x, y)?.getAttribute('class'), [b.x + b.width / 2 + dx, b.y + b.height / 2]);
  expect(await at(0)).toBe('lox__lora');
  expect(await at((6.5 * b.width) / 8)).toBe('lox__hit');
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  for (const sel of ['circle.lox__full', 'line.lox__gap', 'line.lox__grid', 'text.lox__label', 'text.lox__tick', 'text.lox__name']) expect(await pe(fig.locator(sel).first()), sel).toBe('none');
});

test('the code is the hand-written solution of the page, the page has six questions with one 手撕, and window papers stay in the answers', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/sft-peft/lora_layer.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('class LoRALinear(nn.Module):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 6 个 @step，加上第 1 步之前 class 的一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(4);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(code).toContainText('def merge(self):');
  await expect(code).not.toContainText('def figure_readouts');
  await expect(code).not.toContainText('def shapes');
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  for (const [type, n] of [['概念', 2], ['对比', 1], ['计算', 1], ['开放', 1], ['手撕', 1]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  const cmp = page.locator('#interview .qi[data-qid="lora-compare"]');
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  await expect(cmp).toContainText('在图上看。');
  await expect(page.locator('#interview .qi[data-qid="lora-count"] .answer__body')).toContainText('32 层是 41,943,040，占');
  const prose = page.locator('.prose');
  for (const t of ['这笔账见「ZeRO-1/2/3 与 FSDP」那一页。', 'SFT 本身在学什么，见「指令微调：SFT 在学什么」那一页。', '的来历，见「参数量与 FLOPs（6ND）」那一页。']) await expect(prose).toContainText(t);
  await expect(page.locator('#interview .qi[data-qid="lora-what"]')).toContainText('见「Prefix caching：radix tree、前缀命中与驱逐」那一页。');
  for (const id of ['2606.12921']) {
    await expect(prose, id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
});

test('the LoRA dots are the accent, the matrix dots are hollow, the lit stroke stands out and the hit circle stays clear, in dark mode and again in light mode', async ({ page }) => {
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  for (const scheme of ['dark', 'light'] as const) {
    // 主题在加载时定，所以换了配色要重新打开页面
    await page.emulateMedia({ colorScheme: scheme });
    const fig = await open(page);
    const accent = await tokenColor(page, '--accent');
    const pt = fig.locator('[data-mod="q_proj"] .lox__pt');
    expect(await style(pt.locator('circle.lox__lora'), 'fill'), scheme).toBe(accent);
    const full = fig.locator('[data-mod="q_proj"] circle.lox__full');
    expect(await style(full, 'stroke'), scheme).toBe(await tokenColor(page, '--text-2'));
    expect(await style(full, 'fill'), scheme).toBe(await tokenColor(page, '--surface'));
    expect(await style(fig.locator('[data-v="share"]'), 'color')).toBe(accent);
    // 关掉的矩阵名字是 --text-2，打开的是 --text
    expect(await style(fig.locator('[data-mod="k_proj"] text.lox__label'), 'fill')).toBe(await tokenColor(page, '--text-2'));
    expect(await style(fig.locator('[data-mod="q_proj"] text.lox__label'), 'fill')).toBe(await tokenColor(page, '--text'));
    // 点亮以后：实心点的描边是 --link-hl（和主色的填充不同），透明的大圆仍然看不见
    const hl = await tokenColor(page, '--link-hl');
    expect(hl).not.toBe(accent);
    await pt.evaluate((el) => el.setAttribute('data-hl-on', ''));
    expect(await style(pt.locator('circle.lox__lora'), 'stroke')).toBe(hl);
    expect(await style(pt.locator('circle.lox__hit'), 'stroke')).toBe('none');
    expect(await style(pt.locator('circle.lox__hit'), 'fill')).toBe('rgba(0, 0, 0, 0)');
  }
});

/** 出了画板的字、压在一起的字 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.lox svg').evaluate((svg: SVGSVGElement) => {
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
    // 实心点和名字不重叠
    for (const c of svg.querySelectorAll<SVGCircleElement>('circle.lox__lora, circle.lox__full')) {
      const b = c.getBBox();
      for (const [n, t] of boxes) if (t.x < b.x + b.width && b.x < t.x + t.width && t.y < b.y + b.height && b.y < t.y + t.height) out.push(`点压住 ${n}`);
    }
    return out;
  });
}

test('the figure fits, and the labels stay on the board at the ends of the rank slider with every switch on or off', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  const box = fig.locator('.lox');
  for (const on of ['End', 'Home'] as const) {
    for (const m of MODS) await slider(fig, m).press(on);
    for (const rk of ['Home', 'End'] as const) {
      await slider(fig, '秩 r').press(rk);
      await expect(box).toHaveAttribute('data-r', rk === 'Home' ? '1' : '256');
      await expect(box).toHaveAttribute('data-on', on === 'End' ? MODS.join(',') : '');
      expect(await stray(fig), `${on} ${rk}`).toEqual([]);
    }
  }
  await expectFiguresFit(page);
});

test('four pages point here, zero-fsdp lists it as related both ways, and it is the fifth page of the module', async ({ page }) => {
  test.slow();
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['qlora', 'peft-variants', 'zero-fsdp', 'model-merging', 'catastrophic-forgetting']);
  for (const [p, where, t, both] of [
    ['distributed/zero-fsdp/', '.prose', `只训练少量参数、其余冻结时这笔账怎么变，见${TITLE}。`, true],
    ['inference/prefix-caching/', '.prose', `LoRA 本身见${TITLE}。`, false],
    ['sft-peft/sft-data-selection/', '.prose', `梯度只取 LoRA 的参数，再随机投影到 8192 维。LoRA 本身见${TITLE}。`, false],
    ['sft-peft/sft-data-synthesis/', '#interview .qi[data-qid="sftsynth-rft-rl"]', `每组三个种子上的结果。LoRA 本身见${TITLE}。`, false],
  ] as const) {
    await page.goto(p);
    await expect(page.locator(where), p).toContainText(t);
    await expect(page.locator('#related a[href$="sft-peft/lora/"]'), p).toHaveCount(both ? 1 : 0);
  }
  await page.goto('sft-peft/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 5)).toEqual(['instruction-tuning', 'chat-template', 'sft-data-selection', 'sft-data-synthesis', 'lora']);
  await expect(page.locator('article[data-topic="lora"]')).toContainText('6 道面试题 · 含手撕');
});
