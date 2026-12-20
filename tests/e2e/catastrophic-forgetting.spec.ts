import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'sft-peft/catastrophic-forgetting/';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const TITLE = '「灾难性遗忘：怎样测、为什么 SFT 忘得多、怎样缓解」那一页';
const SLIDERS = ['SFT 目标', '进度 λ'] as const;
const LINES = {
  succ: 'return float(_dist(p)[np.asarray(correct, dtype=bool)].sum())',
  proj: 'return mix(pi0, star, lam)',
  sft: 'return mix(pi0, target, lam)',
} as const;

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, name: string) => fig.getByRole('slider', { name, exact: true });
const reads = (fig: Locator) => Promise.all(['succ', 'klproj', 'klsft'].map((k) => fig.locator(`[data-v="${k}"]`).textContent()));
/** 每一行 S 里三根柱子上的百分数：底座、KL 最小解、SFT */
const labels = (fig: Locator) => Promise.all([0, 1, 2].map((r) => fig.locator(`.cfx__row--${r} .cfx__val`).allTextContents()));

/** 「进度 λ」先到 0，再往右走 n 档 */
async function lamTo(fig: Locator, n: number) {
  await slider(fig, '进度 λ').press('Home');
  for (let i = 0; i < n; i++) await slider(fig, '进度 λ').press('ArrowRight');
}

/** 「SFT 目标」先到第一档，再往右走 n 档 */
async function targetTo(fig: Locator, n: number) {
  await slider(fig, 'SFT 目标').press('Home');
  for (let i = 0; i < n; i++) await slider(fig, 'SFT 目标').press('ArrowRight');
}

test('every slider track is wider than 100px and every name is one line; at answer 2 and lambda = 1.0 both reach 100% with KL 1.022 against 1.609, and the readouts follow the sliders', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.cfx');
  // 名字写短（D190 以后放不下会换行）：每个滑块的轨道都要比 100 像素宽，名字只占一行（一行约 23px）
  for (const name of SLIDERS) {
    expect((await slider(fig, name).boundingBox())!.width, name).toBeGreaterThan(100);
    expect((await fig.locator('.viz-slider__label span', { hasText: new RegExp(`^${name}$`) }).boundingBox())!.height, name).toBeLessThan(30);
  }
  await expect(slider(fig, 'SFT 目标')).toHaveAttribute('aria-valuetext', '答案 2');
  await expect(slider(fig, '进度 λ')).toHaveAttribute('aria-valuetext', '1.0');
  await expect(box).toHaveAttribute('data-target', '0');
  await expect(box).toHaveAttribute('data-lam', '1');
  await expect(fig.locator('.cfx__bar')).toHaveCount(24);
  await expect(fig.locator('.cfx__val')).toHaveCount(9);
  expect(await reads(fig)).toEqual(['100.0%', '1.022', '1.609']);
  expect(await labels(fig)).toEqual([['20.0', '10.0', '6.0'], ['55.6', '27.8', '16.7'], ['100.0', '0.0', '0.0']]);
  await expect(fig.locator('.cfx__read')).toContainText('底座是 36.0%');
  await expect(fig.locator('.cfx__read')).toContainText('成功率到 100% 时是 −log π₀(S) = 1.022');
  const NAMES = ['答案 2', '答案 5', '答案 7', '均匀', '按底座'];
  for (let t = 0; t < 5; t++) {
    await targetTo(fig, t);
    await expect(slider(fig, 'SFT 目标')).toHaveAttribute('aria-valuetext', NAMES[t]);
    await expect(box).toHaveAttribute('data-target', String(t));
  }
  await targetTo(fig, 1);
  expect(await reads(fig)).toEqual(['100.0%', '1.022', '2.303']);
  await targetTo(fig, 0);
  await slider(fig, '进度 λ').press('Home');
  for (let k = 0; k <= 10; k++) {
    await expect(slider(fig, '进度 λ')).toHaveAttribute('aria-valuetext', (k / 10).toFixed(1));
    await expect(box).toHaveAttribute('data-lam', String(k / 10));
    if (k < 10) await slider(fig, '进度 λ').press('ArrowRight');
  }
  // λ = 0.5：成功率一样是 68.0%，KL 0.211 对 0.382
  await lamTo(fig, 5);
  await expect(box).toHaveAttribute('data-lam', '0.5');
  await expect(slider(fig, '进度 λ')).toHaveAttribute('aria-valuetext', '0.5');
  expect(await reads(fig)).toEqual(['68.0%', '0.211', '0.382']);
  expect(await labels(fig)).toEqual([['20.0', '10.0', '6.0'], ['37.8', '18.9', '11.3'], ['60.0', '5.0', '3.0']]);
  // 示范换成答案 7、λ = 0.3
  await targetTo(fig, 2);
  await lamTo(fig, 3);
  await expect(slider(fig, 'SFT 目标')).toHaveAttribute('aria-valuetext', '答案 7');
  expect(await reads(fig)).toEqual(['55.2%', '0.076', '0.361']);
  expect((await labels(fig))[2]).toEqual(['14.0', '7.0', '34.2']);
  // λ = 1.0：答案 7 的 SFT 离底座最远
  await slider(fig, '进度 λ').press('End');
  expect(await reads(fig)).toEqual(['100.0%', '1.022', '2.813']);
  // S 里均匀、λ = 0.7
  await targetTo(fig, 3);
  await lamTo(fig, 7);
  await expect(slider(fig, 'SFT 目标')).toHaveAttribute('aria-valuetext', '均匀');
  expect(await reads(fig)).toEqual(['80.8%', '0.422', '0.496']);
  // 按底座的比例：和 KL 最小解一样
  await slider(fig, 'SFT 目标').press('End');
  await lamTo(fig, 4);
  await expect(box).toHaveAttribute('data-target', '4');
  await expect(slider(fig, 'SFT 目标')).toHaveAttribute('aria-valuetext', '按底座');
  expect(await reads(fig)).toEqual(['61.6%', '0.135', '0.135']);
  expect((await labels(fig))[1]).toEqual((await labels(fig))[2]);
  // λ = 0：两行都是底座
  await slider(fig, '进度 λ').press('Home');
  await expect(box).toHaveAttribute('data-lam', '0');
  expect(await reads(fig)).toEqual(['36.0%', '0.000', '0.000']);
  expect(await labels(fig)).toEqual([['20.0', '10.0', '6.0'], ['20.0', '10.0', '6.0'], ['20.0', '10.0', '6.0']]);
  expect(errors).toEqual([]);
});

test('each linked line lights its part of the figure, and pointing at the figure lights the line', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  /** 每个 key 在图里挂了几个元素：succ 只有一行读数，proj、sft 是一行柱子和一行读数 */
  const IN_FIG = { succ: 1, proj: 2, sft: 2 } as const;
  for (const key of ['succ', 'proj', 'sft'] as const) {
    const fig = await open(page);
    await expect(fig.locator('.cfx__key'), key).toHaveCSS('opacity', '1');
    const line = page.locator(`${CODE} .ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(fig.locator('[data-hl-on]'), key).toHaveCount(IN_FIG[key]);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(IN_FIG[key] + 1);
    // 图例没有 key，点亮任何一行时变淡；底座一行没有 key，不变
    await expect(fig.locator('.cfx__key'), key).toHaveCSS('opacity', '0.25');
    await expect(fig.locator('.cfx__bars--base'), key).toHaveCSS('opacity', '1');
  }
  const fig = await open(page);
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  // 指着 KL 最小解那一行（落到透明的矩形上），亮的是 proj 那一行
  const proj = fig.locator('.cfx__bars[data-hl="proj"] rect.cfx__hit');
  await proj.scrollIntoViewIfNeeded();
  await point(proj, mobile);
  await expect(lit).toContainText(LINES.proj);
  await point(fig.locator('.cfx__bars[data-hl="sft"] rect.cfx__hit'), mobile);
  await expect(lit).toContainText(LINES.sft);
  await point(fig.locator('.cfx__row-read[data-hl="succ"]'), mobile);
  await expect(lit).toContainText(LINES.succ);
  await expect(page.locator('[data-hl-on]')).toHaveCount(IN_FIG.succ + 1);
  // 柱子、轴线、图例和字都不接指针：一行的中间落到的是透明的矩形
  const b = (await proj.boundingBox())!;
  const at = await page.evaluate(([x, y]) => document.elementFromPoint(x, y)?.getAttribute('class'), [b.x + b.width / 2, b.y + b.height / 2]);
  expect(at).toBe('cfx__hit');
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  for (const sel of ['rect.cfx__bar', 'line.cfx__axis', 'rect.cfx__swatch', 'text.cfx__name', 'text.cfx__col', 'text.cfx__val']) expect(await pe(fig.locator(sel).first()), sel).toBe('none');
});

test('the code is the optional solution of the page, the page has five questions without a 手撕, and the glossary sends EWC here', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/sft-peft/catastrophic_forgetting.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def kl(p, q):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(8); // 7 个 @step，加上第 1 步之前 kl 的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(code).toContainText('def ewc_penalty(theta, theta_star, fisher, gamma):');
  await expect(code).not.toContainText('def figure');
  await expect(code).not.toContainText('def target');
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  for (const [type, n] of [['概念', 2], ['对比', 1], ['开放', 2], ['手撕', 0]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  const cmp = page.locator('#interview .qi[data-qid="forget-compare"]');
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  await expect(cmp.locator('.answer__body')).toContainText('在图上看。');
  await expect(cmp.locator('.answer__body')).toContainText('示范换成答案 7，SFT 的 KL 到 2.813');
  await expect(cmp.locator('.answer__body')).toContainText('成功率都是 68.0%，KL 是 0.211 对 0.382。');
  await expect(cmp.locator('.answer__body')).toContainText('（这一步是本页推的）');
  const article = page.locator('.prose');
  for (const t of [
    'SFT 本身和「SFT 记忆、RL 泛化」的讨论见「指令微调：SFT 在学什么」那一页。',
    'LoRA 和全量微调忘多少的比较见「LoRA：低秩更新、α/r 与合并回去」那一页。合并回底座见「模型合并：model soups、task arithmetic、TIES 与 DARE」那一页。',
  ])
    await expect(article).toContainText(t);
  await expect(page.locator('#interview .qi[data-qid="forget-compare"]')).toContainText('见「on-policy、off-policy 与 offline RL」那一页。');
  await expect(page.locator('#interview .qi[data-qid="forget-compare"]')).toContainText('「熵正则、soft Bellman 与 KL 正则的最优策略」那一页的一步闭式解');
  await expect(page.locator('#interview .qi[data-qid="forget-cpt"]')).toContainText('见「Mid-training 与退火：最后阶段喂什么数据」那一页。');
  // 2026 年 6 月以后的论文只在答案里
  for (const id of ['2608.16620', '2609.25618', '2610.27555', '2612.03595']) {
    await expect(article, id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
  // 缩写表的 EWC 指向本页
  await expect(page.locator('#gl-ewc')).toHaveCount(1);
  await expect(page.locator('#gl-ewc .gl-pop__link')).toHaveCount(0); // 当前页就是详解
  await expect(page.locator('#gl-ewc .gl-pop__desc')).toContainText('按 Fisher 信息给每个参数加权');
});

test('the correct answers take the accent and the others the grey of their legend swatch, and a lit row is outlined in --link-hl while its hit rectangle stays clear, in dark mode and again in light mode', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color' | 'opacity') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  for (const scheme of ['dark', 'light'] as const) {
    // 主题在加载时定，所以换了配色要重新打开页面
    await page.emulateMedia({ colorScheme: scheme });
    const fig = await open(page);
    const accent = await tokenColor(page, '--accent');
    const s = fig.locator('.cfx__row--1 rect.cfx__bar--s').first();
    const o = fig.locator('.cfx__row--1 rect.cfx__bar--o').first();
    expect(await style(s, 'fill'), scheme).toBe(accent);
    expect(await style(o, 'fill'), scheme).not.toBe(accent);
    // 图例的两块和图里的两种柱子一样
    expect(await style(fig.locator('rect.cfx__swatch.cfx__bar--s'), 'fill'), scheme).toBe(accent);
    expect(await style(fig.locator('rect.cfx__swatch.cfx__bar--o'), 'fill'), scheme).toBe(await style(o, 'fill'));
    await expect(fig.locator('.cfx__key text')).toHaveText(['新任务认为对的回答（2、5、7）', '其他回答']);
    // 列号：S 里的是主色，其余是 --text-2
    expect(await style(fig.locator('text.cfx__col--s').first(), 'fill'), scheme).toBe(accent);
    expect(await style(fig.locator('text.cfx__col:not(.cfx__col--s)').first(), 'fill'), scheme).toBe(await tokenColor(page, '--text-2'));
    expect(await style(fig.locator('[data-v="klsft"]'), 'color'), scheme).toBe(accent);
    // 点亮以后：柱子的边是 --link-hl（和主色不同），透明的矩形仍然看不见
    const hl = await tokenColor(page, '--link-hl');
    expect(hl).not.toBe(accent);
    const row = fig.locator('.cfx__bars[data-hl="proj"]');
    const hit = row.locator('rect.cfx__hit');
    const bar = row.locator('rect.cfx__bar--s').first();
    // 没点亮时：图例不变淡，透明的矩形接指针、柱子不接
    await expect(fig.locator('.cfx__key'), scheme).toHaveCSS('opacity', '1');
    await expect(hit, scheme).toHaveCSS('pointer-events', 'all');
    await expect(bar, scheme).toHaveCSS('pointer-events', 'none');
    // 真的指着 KL 最小解那一行（html 上也有 data-hl-active）
    await hit.scrollIntoViewIfNeeded();
    await point(hit, mobile);
    await expect(row, scheme).toHaveAttribute('data-hl-on', '');
    await expect(page.locator('html'), scheme).toHaveAttribute('data-hl-active', '');
    await expect(bar, scheme).toHaveCSS('stroke', hl);
    await expect(bar, scheme).toHaveCSS('stroke-width', '2.5px');
    await expect(bar, scheme).toHaveCSS('pointer-events', 'none');
    await expect(hit, scheme).toHaveCSS('stroke', 'none');
    await expect(hit, scheme).toHaveCSS('fill', 'rgba(0, 0, 0, 0)');
    await expect(hit, scheme).toHaveCSS('pointer-events', 'all');
    // 图例和没点亮的 SFT 一行变淡，底座一行不变
    await expect(fig.locator('.cfx__key'), scheme).toHaveCSS('opacity', '0.25');
    await expect(fig.locator('.cfx__bars[data-hl="sft"]'), scheme).toHaveCSS('opacity', '0.25');
    await expect(fig.locator('.cfx__bars--base'), scheme).toHaveCSS('opacity', '1');
  }
});

/** 出了画板的字、压在一起的字 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.cfx svg').evaluate((svg: SVGSVGElement) => {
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

test('the figure fits, and the labels stay on the board for every target at lambda = 0, 0.5 and 1.0', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  for (let t = 0; t < 5; t++) {
    await targetTo(fig, t);
    for (const n of [0, 5, 10]) {
      await lamTo(fig, n);
      await expect(fig.locator('.cfx')).toHaveAttribute('data-lam', String(n / 10));
      expect(await stray(fig), `target ${t} lambda ${n / 10}`).toEqual([]);
    }
  }
  await expectFiguresFit(page);
});

test('six pages point here, three list it as related both ways, and it is the ninth page of the module', async ({ page }) => {
  test.slow();
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['instruction-tuning', 'lora', 'model-merging', 'post-training-distillation']);
  for (const [p, where, t, both] of [
    ['sft-peft/lora/', '#interview .qi[data-qid="lora-vs-full"]', `几乎和全量微调忘得一样多。灾难性遗忘本身见${TITLE}。`, true],
    ['sft-peft/model-merging/', '#interview .qi[data-qid="merge-practice"]', `微调为什么会遗忘、还有哪些办法，见${TITLE}。`, true],
    ['sft-peft/instruction-tuning/', '#interview .qi[data-qid="ift-sft-vs-rl"]', `这一篇看的是没见过的规则上的泛化；新任务学得一样好时 RL 往往比 SFT 少忘原有的能力，是另一件事，见${TITLE}。`, true],
    ['pretraining/mid-training-annealing/', '#interview .qi[data-qid="midtrain-mix-risk"]', `回放一点原来的数据能缓解（2506.16029 v2 §3.2）。微调和继续预训练里的遗忘怎样测、怎样缓解，见${TITLE}。`, false],
    ['rl-basics/maxent-rl/', '.prose', `和遗忘有什么关系，见${TITLE}。`, false],
    ['rl-basics/on-off-policy/', '.prose', `微调大模型时，新任务上学得一样好的话，on-policy 的 RL 往往比在别人写的示范上做 SFT 忘得少，见${TITLE}。`, false],
  ] as const) {
    await page.goto(p);
    await expect(page.locator(where), p).toContainText(t);
    await expect(page.locator('#related a[href$="sft-peft/catastrophic-forgetting/"]'), p).toHaveCount(both ? 1 : 0);
  }
  await page.goto('sft-peft/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 9)).toEqual(['instruction-tuning', 'chat-template', 'sft-data-selection', 'sft-data-synthesis', 'lora', 'qlora', 'peft-variants', 'model-merging', 'catastrophic-forgetting']);
  await expect(page.locator('article[data-topic="catastrophic-forgetting"]')).toContainText('5 道面试题 · 含手撕');
});
