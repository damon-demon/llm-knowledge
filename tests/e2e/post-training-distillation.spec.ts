import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'sft-peft/post-training-distillation/';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const TITLE = '「后训练蒸馏：序列级、logit 与 on-policy」那一页';
const SLIDERS = ['峰距', '主峰占比'] as const;
const LINES = {
  fwd: 'return tau**2 * kl.mean()',
  rev: 'return -(r * logp_s).mean()',
} as const;
const KEYS = ['tlow', 'fwdat', 'fwdsig', 'fwdkl', 'fwdlow', 'revat', 'revsig', 'revkl', 'revlow'] as const;

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, name: string) => fig.getByRole('slider', { name, exact: true });
/** 老师的一个读数，两个学生各四个：峰的位置、σ、自己那个方向的 KL、在老师给的不到 1% 的 token 上放了多少 */
const reads = (fig: Locator) => Promise.all(KEYS.map((k) => fig.locator(`[data-v="${k}"]`).textContent()));

/** 滑块先到最左，再往右走 n 档 */
async function to(fig: Locator, name: string, n: number) {
  await slider(fig, name).press('Home');
  for (let i = 0; i < n; i++) await slider(fig, name).press('ArrowRight');
}

/** 一个学生的第 i 个点的中心（点不接指针，落到的是它下面的透明宽线） */
async function dot(fig: Locator, kind: 'fwd' | 'rev', i: number) {
  const b = (await fig.locator(`.ptd__fit--${kind} circle.ptd__dot`).nth(i).boundingBox())!;
  return { x: b.x + b.width / 2, y: b.y + b.height / 2 };
}

async function pointAt(page: Page, at: { x: number; y: number }, mobile: boolean) {
  if (mobile) await page.touchscreen.tap(at.x, at.y);
  else await page.mouse.move(at.x, at.y);
}

test('every slider track is wider than 100px and every name is one line; at distance 5 and 70% the forward student spreads and the reverse one sits on the main peak, and the readouts follow the sliders', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.ptd');
  // 名字写短（D190 以后放不下会换行）：每个滑块的轨道都要比 100 像素宽，名字只占一行（一行约 23px）
  for (const name of SLIDERS) {
    expect((await slider(fig, name).boundingBox())!.width, name).toBeGreaterThan(100);
    expect((await fig.locator('.viz-slider__label span', { hasText: new RegExp(`^${name}$`) }).boundingBox())!.height, name).toBeLessThan(30);
  }
  await expect(slider(fig, '峰距')).toHaveAttribute('aria-valuetext', '5');
  await expect(slider(fig, '主峰占比')).toHaveAttribute('aria-valuetext', '70%');
  await expect(box).toHaveAttribute('data-d', '5');
  await expect(box).toHaveAttribute('data-w', '0.7');
  await expect(fig.locator('rect.ptd__bar')).toHaveCount(12);
  await expect(fig.locator('circle.ptd__dot')).toHaveCount(24);
  await expect(fig.locator('text.ptd__col--low')).toHaveText(['1', '2', '6', '7', '11', '12']);
  expect(await reads(fig)).toEqual(['1.9%', '5.25', '2.75', '0.596', '41.7%', '4.00', '0.75', '0.361', '3.1%']);
  await expect(fig.locator('.ptd__row-read--t')).toContainText('老师：峰在 4.0 和 9.0，主峰占 70%；给的概率不到 1% 的 6 个 token 一共 1.9%');
  // 主峰占 90%：前向的学生往主峰挪，反向的不动
  await slider(fig, '主峰占比').press('End');
  await expect(slider(fig, '主峰占比')).toHaveAttribute('aria-valuetext', '90%');
  await expect(box).toHaveAttribute('data-w', '0.9');
  expect(await reads(fig)).toEqual(['1.9%', '4.50', '1.75', '0.529', '35.7%', '4.00', '0.75', '0.110', '3.1%']);
  // 峰距 2、主峰占 60%：两个峰几乎连成一个，两个方向挑出同一个学生
  await slider(fig, '峰距').press('Home');
  await slider(fig, '主峰占比').press('Home');
  await expect(slider(fig, '峰距')).toHaveAttribute('aria-valuetext', '2');
  await expect(slider(fig, '主峰占比')).toHaveAttribute('aria-valuetext', '60%');
  expect(await reads(fig)).toEqual(['0.1%', '6.25', '1.25', '0.052', '1.6%', '6.25', '1.25', '0.073', '1.6%']);
  // 峰距 6、主峰占 70%
  await slider(fig, '峰距').press('End');
  await to(fig, '主峰占比', 1);
  await expect(box).toHaveAttribute('data-d', '6');
  expect(await reads(fig)).toEqual(['0.2%', '4.25', '4.00', '0.703', '31.8%', '3.50', '0.75', '0.362', '0.4%']);
  await expect(fig.locator('.ptd__row-read--t')).toContainText('老师：峰在 3.5 和 9.5，主峰占 70%；给的概率不到 1% 的 4 个 token 一共 0.2%');
  await expect(fig.locator('text.ptd__col--low')).toHaveText(['1', '6', '7', '12']);
  expect(errors).toEqual([]);
});

test('each linked line lights its student, and pointing at a student lights its line', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  for (const key of ['fwd', 'rev'] as const) {
    const fig = await open(page);
    await expect(fig.locator('.ptd__key'), key).toHaveCSS('opacity', '1');
    const line = page.locator(`${CODE} .ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    // 一个学生的折线一组、读数一行
    await expect(fig.locator('[data-hl-on]'), key).toHaveCount(2);
    await expect(fig.locator(`.ptd__fit--${key}[data-hl-on]`), key).toHaveCount(1);
    await expect(fig.locator(`.ptd__row-read[data-hl="${key}"][data-hl-on]`), key).toHaveCount(1);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(3);
    // 图例没有 key，点亮任何一个学生时变淡；老师那一行读数没有 key，不亮
    await expect(fig.locator('.ptd__key'), key).toHaveCSS('opacity', '0.25');
    // 亮起的读数行有底色，老师那一行没有
    await expect(fig.locator(`.ptd__row-read[data-hl="${key}"]`), key).not.toHaveCSS('background-color', 'rgba(0, 0, 0, 0)');
    await expect(fig.locator('.ptd__row-read--t'), key).toHaveCSS('background-color', 'rgba(0, 0, 0, 0)');
    await expect(fig.locator('.ptd__row-read--t[data-hl-on]'), key).toHaveCount(0);
  }
  const fig = await open(page);
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  await fig.scrollIntoViewIfNeeded();
  // 前向的学生取第 7 个点，反向的取第 4 个点：那里两条线离得远
  const f = await dot(fig, 'fwd', 6);
  const r = await dot(fig, 'rev', 3);
  const at = (p: { x: number; y: number }) =>
    page.evaluate(([x, y]) => {
      const el = document.elementFromPoint(x, y);
      return `${el?.getAttribute('class')} ${el?.closest('[data-hl]')?.getAttribute('data-hl')}`;
    }, [p.x, p.y]);
  expect(await at(f)).toBe('ptd__hit fwd');
  expect(await at(r)).toBe('ptd__hit rev');
  await pointAt(page, f, mobile);
  await expect(lit).toContainText(LINES.fwd);
  await pointAt(page, r, mobile);
  await expect(lit).toContainText(LINES.rev);
  await point(fig.locator('.ptd__row-read[data-hl="fwd"]'), mobile);
  await expect(lit).toContainText(LINES.fwd);
  // 柱子、点、线本身、轴线、图例和字都不接指针
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  for (const sel of ['rect.ptd__bar', 'circle.ptd__dot', 'path.ptd__line', 'line.ptd__axis', 'rect.ptd__swatch', 'line.ptd__swatch-line', 'text.ptd__name', 'text.ptd__col', 'text.ptd__tick'])
    expect(await pe(fig.locator(sel).first()), sel).toBe('none');
  expect(await pe(fig.locator('path.ptd__hit').first())).toBe('stroke');
  await expect(fig.locator('path.ptd__hit').first()).toHaveCSS('stroke-width', '12px');
});

test('the code is the hand-written solution of the page, the page has six questions with one 手撕, and the glossary sends GKD here', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/sft-peft/post_training_distillation.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def seq_kd_loss(student_logits, teacher_tokens):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前 seq_kd_loss 的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(3);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(2);
  await expect(code).toContainText('def opd_loss(student_logits, tokens, teacher_logits):');
  await expect(code).toContainText('r = token_reward(logp_s, logp_t).detach()');
  await expect(code).not.toContainText('def figure');
  await expect(code).not.toContainText('def fit');
  await expect(code).not.toContainText('def _check_tau');
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  for (const [type, n] of [['概念', 1], ['对比', 1], ['计算', 1], ['开放', 2], ['手撕', 1]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  const cmp = page.locator('#interview .qi[data-qid="postdistill-compare"]');
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  await expect(cmp.locator('.answer__body')).toContainText('在图上看。');
  await expect(cmp.locator('.answer__body')).toContainText('前向 KL 最小的学生峰在 5.25、σ = 2.75，在这 6 个 token 上放了 41.7%；反向 KL 最小的学生峰在 4.00、σ = 0.75，贴着主峰，只放了 3.1%。');
  await expect(cmp.locator('.answer__body')).toContainText('峰距拉到 6 时，老师给的不到 1% 的只剩 4 个 token，一共 0.2%；前向的学生 σ = 4.00，在这 4 个上还放了 31.8%，反向的峰在 3.50，只放 0.4%。');
  await expect(cmp.locator('.answer__body')).toContainText('两个方向挑出的是同一个学生（峰在 6.25、σ = 1.25）。');
  await expect(page.locator('#interview .qi[data-qid="postdistill-grad"] .answer__body')).toContainText('梯度下降把第 1 个 token 的 logit 往上推，学生向老师靠。');
  const article = page.locator('.prose');
  for (const t of [
    'on-policy 蒸馏一般用逐 token 的反向 KL，但学生和老师的思维方式差得太远，或者老师没有新东西可教时，它就不灵。',
    'R1 和 Qwen3 的蒸馏数字见「R1 式 RL：推理模型是怎么训出来的」那一页。',
    '见「KL 估计器（k1/k2/k3）与 KL 放在哪里」那一页。',
    'on-policy 和 off-policy 怎样区分，见「on-policy、off-policy 与 offline RL」那一页。',
  ])
    await expect(article).toContainText(t);
  await expect(page.locator('#interview .qi[data-qid="postdistill-why"]')).toContainText('遗忘本身见「灾难性遗忘：怎样测、为什么 SFT 忘得多、怎样缓解」那一页。');
  await expect(page.locator('#interview .qi[data-qid="postdistill-fail"]')).toContainText('见「思考 / 不思考混合模式与推理强度」那一页；它对 pass@k 的影响，见「RL 能否扩展推理能力：pass@k 之争」那一页。');
  await expect(page.locator('#interview .qi[data-qid="postdistill-kinds"]')).toContainText('见「指令微调：SFT 在学什么」那一页。');
  await expect(page.locator('#interview .qi[data-qid="postdistill-grad"]')).toContainText('KL 正则的闭式解见「熵正则、soft Bellman 与 KL 正则的最优策略」那一页。');
  // 2026 年 6 月以后的论文只在答案里
  for (const id of ['2606.00306', '2607.28582', '2608.09228', '2608.14685', '2608.16647', '2608.18271', '2609.04172', '2609.21432', '2609.28145', '2610.07842', '2610.09639', '2610.30844', '2611.26803', '2611.35936', '2612.21617']) {
    await expect(article, id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
  // 缩写表的 GKD 指向本页
  await expect(page.locator('#gl-gkd')).toHaveCount(1);
  await expect(page.locator('#gl-gkd .gl-pop__link')).toHaveCount(0); // 当前页就是详解
  await expect(page.locator('#gl-gkd .gl-pop__desc')).toContainText('学生在自己生成的序列上训练');
});

test('the teacher\'s bars are grey, the forward student takes the accent and the reverse one purple like their legend lines, the low tokens are numbered in --warn-text, and a lit student is drawn in --link-hl while its hit line stays clear, in dark mode and again in light mode', async ({ page }) => {
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color' | 'opacity') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  for (const scheme of ['dark', 'light'] as const) {
    // 主题在加载时定，所以换了配色要重新打开页面
    await page.emulateMedia({ colorScheme: scheme });
    const fig = await open(page);
    const accent = await tokenColor(page, '--accent');
    const latent = await tokenColor(page, '--viz-latent');
    const fwd = fig.locator('.ptd__fit--fwd path.ptd__line');
    const rev = fig.locator('.ptd__fit--rev path.ptd__line');
    expect(await style(fwd, 'stroke'), scheme).toBe(accent);
    expect(await style(rev, 'stroke'), scheme).toBe(latent);
    expect(await style(fig.locator('.ptd__fit--fwd circle.ptd__dot').first(), 'fill'), scheme).toBe(accent);
    expect(await style(fig.locator('.ptd__fit--rev circle.ptd__dot').first(), 'fill'), scheme).toBe(latent);
    // 图例：线的颜色和图里的一样，色块和老师的柱子一样
    expect(await style(fig.locator('line.ptd__swatch-line--fwd'), 'stroke'), scheme).toBe(accent);
    expect(await style(fig.locator('line.ptd__swatch-line--rev'), 'stroke'), scheme).toBe(latent);
    const bar = await style(fig.locator('rect.ptd__bar').first(), 'fill');
    expect(bar, scheme).not.toBe(accent);
    expect(await style(fig.locator('rect.ptd__swatch'), 'fill'), scheme).toBe(bar);
    await expect(fig.locator('.ptd__key text')).toHaveText(['老师', '前向 KL 最小的学生', '反向 KL 最小的学生']);
    expect(await style(fig.locator('text.ptd__col--low').first(), 'fill'), scheme).toBe(await tokenColor(page, '--warn-text'));
    expect(await style(fig.locator('text.ptd__col:not(.ptd__col--low)').first(), 'fill'), scheme).toBe(await tokenColor(page, '--text-2'));
    expect(await style(fig.locator('[data-v="fwdkl"]'), 'color'), scheme).toBe(accent);
    // 点亮以后：线和点的边是 --link-hl（和点的填充色不同），透明的宽线仍然看不见
    const hl = await tokenColor(page, '--link-hl');
    expect(hl).not.toBe(accent);
    expect(hl).not.toBe(latent);
    const g = fig.locator('.ptd__fit--rev');
    await g.evaluate((el) => el.setAttribute('data-hl-on', ''));
    expect(await style(rev, 'stroke'), scheme).toBe(hl);
    expect(await style(g.locator('circle.ptd__dot').first(), 'stroke'), scheme).toBe(hl);
    expect(await style(g.locator('circle.ptd__dot').first(), 'fill'), scheme).toBe(latent);
    expect(await style(g.locator('path.ptd__hit'), 'stroke'), scheme).toBe('rgba(0, 0, 0, 0)');
    expect(await style(g.locator('path.ptd__hit'), 'fill'), scheme).toBe('none');
  }
});

/** 出了画板的字、压在一起的字 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.ptd svg').evaluate((svg: SVGSVGElement) => {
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

test('the figure fits, and the labels stay on the board at every peak distance with the main peak at 60% and at 90%', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  for (let d = 0; d < 5; d++) {
    await to(fig, '峰距', d);
    for (const w of [0, 3]) {
      await to(fig, '主峰占比', w);
      await expect(fig.locator('.ptd')).toHaveAttribute('data-d', String(d + 2));
      expect(await stray(fig), `distance ${d + 2} weight ${w}`).toEqual([]);
    }
  }
  await expectFiguresFit(page);
});

test('seven pages point here, four list it as related both ways, and it is the last page of the module', async ({ page }) => {
  test.slow();
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['pretraining-distillation', 'sft-data-synthesis', 'catastrophic-forgetting', 'hybrid-thinking']);
  for (const [p, where, t, both] of [
    ['pretraining/pretraining-distillation/', '.prose', `学生自己生成、再向老师靠拢的 on-policy 蒸馏，见${TITLE}。`, true],
    ['sft-peft/sft-data-synthesis/', '.prose', `在老师的回答上 SFT、逐 token 对齐老师的 logits、让学生在自己的回答上向老师靠拢，这三种蒸馏的比较见${TITLE}。`, true],
    ['sft-peft/catastrophic-forgetting/', '#interview .qi[data-qid="forget-mitigate"]', `更进一步是 on-policy 的方法，RL 或者 on-policy 蒸馏，后者见${TITLE}。`, true],
    ['reasoning/hybrid-thinking/', '#interview .qi[data-qid="hybrid-switch"]', `序列级奖励带来的压缩则能迁移。on-policy 蒸馏本身见${TITLE}。`, true],
    ['reasoning/r1-style-rl/', '#interview .qi[data-qid="r1-distill"]', `GPU 小时只要四阶段训练的 1/10。on-policy 蒸馏的梯度、为什么比 RL 省，见${TITLE}。`, false],
    ['reasoning/rl-reasoning-boundary/', '#interview .qi[data-qid="passk-evidence"]', `老师在每道题上都更准时也会这样。on-policy 蒸馏本身见${TITLE}。`, false],
    ['alignment-rl/kl-estimators/', '#interview .qi[data-qid="kl-placement"]', `蒸馏的目标里，学生只能有一个峰时两个方向各学成什么样，见${TITLE}。`, false],
  ] as const) {
    await page.goto(p);
    await expect(page.locator(where), p).toContainText(t);
    await expect(page.locator('#related a[href$="sft-peft/post-training-distillation/"]'), p).toHaveCount(both ? 1 : 0);
  }
  await page.goto('sft-peft/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids).toEqual(['instruction-tuning', 'chat-template', 'sft-data-selection', 'sft-data-synthesis', 'lora', 'qlora', 'peft-variants', 'model-merging', 'catastrophic-forgetting', 'post-training-distillation']);
  await expect(page.locator('article[data-topic="post-training-distillation"]')).toContainText('6 道面试题 · 含手撕');
  await page.goto('');
  await expect(page.locator('a[data-module="sft-peft"]')).toContainText('10 个知识点 · 55 题');
});
