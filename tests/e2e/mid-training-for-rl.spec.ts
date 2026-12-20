import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'pretraining/mid-training-for-rl/';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const TITLE = '「面向推理和 RL 的 mid-training」那一页';
const LINES = {
  init: 'z[correct] = exposure',
  grad: 'grad = (pi * rewards) @ score',
  half: 'if success(z, r) >= threshold:',
  end: 'return np.array(curve)',
} as const;
/** 每个 key 在图里挂了几个元素：init 是起点和一行读数；grad 是图例和主色的线；half 是虚线、到 50% 的点和一行读数；end 是终点和一行读数 */
const IN_FIG = { init: 2, grad: 2, half: 3, end: 2 } as const;
const S = { x: 'mid-training 接触度', l: '学习率 η', s: '步数（横轴画到第几步）' } as const;

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, k: keyof typeof S) => fig.getByRole('slider', { name: S[k], exact: true });
const reads = (fig: Locator) => Promise.all(['init', 'half', 'end'].map((k) => fig.locator(`[data-v="${k}"]`).textContent()));
/** 三个点的 (cx, cy)（到 50% 的点不在横轴以内时是 null），竖的细线的 x，50% 虚线的 y */
const geo = (fig: Locator) =>
  fig.locator('.epg svg').evaluate((svg) => {
    const dot = (k: string) => {
      const c = svg.querySelector(`circle.epg__dot--${k}`);
      return c ? [Number(c.getAttribute('cx')), Number(c.getAttribute('cy'))] : null;
    };
    const guide = svg.querySelector('line.epg__guide');
    return {
      init: dot('init'),
      half: dot('half'),
      end: dot('end'),
      guide: guide ? Number(guide.getAttribute('x1')) : null,
      dash: Number(svg.querySelector('.epg__half line.epg__dash')!.getAttribute('y1')),
    };
  });

test('exposure −2, η = 1 and 100 steps: 1.9% at the start, 54 steps to 50% and 97.9% at step 100, and each slider moves its own input', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  for (const k of ['x', 'l', 's'] as const) expect((await slider(fig, k).boundingBox())!.width, k).toBeGreaterThan(100);
  const box = fig.locator('.epg');
  const at = async (x: string, l: string, s: string) => {
    await expect(box).toHaveAttribute('data-x', x.replace('−', '-'));
    await expect(box).toHaveAttribute('data-lr', l);
    await expect(box).toHaveAttribute('data-steps', s);
    await expect(slider(fig, 'x')).toHaveAttribute('aria-valuetext', x);
    await expect(slider(fig, 'l')).toHaveAttribute('aria-valuetext', l);
    await expect(slider(fig, 's')).toHaveAttribute('aria-valuetext', s);
  };
  const halfRow = fig.locator('.epg__row[data-hl="half"]');
  await at('−2', '1', '100');
  expect(await reads(fig)).toEqual(['1.9%', '54', '97.9%']);
  await expect(halfRow).toHaveText('成功率到 50% 要 54 步');
  // 起点在左端、终点在右端；到 50% 的点和竖的细线在第 54 步，点在虚线上方（SVG 的 y 向下）
  let g = await geo(fig);
  expect(g.init![0]).toBe(34);
  expect(g.end![0]).toBe(330);
  expect(g.half![0]).toBe(193.84);
  expect(g.guide).toBe(193.84);
  expect(g.half![1]).toBeLessThanOrEqual(g.dash);
  expect(g.init![1]).toBeGreaterThan(g.dash);

  await slider(fig, 's').press('Home');
  await at('−2', '1', '20');
  // 20 步还没到 50%：读数照样给 54 步，说明在横轴以外，图上不画那个点和竖线
  expect(await reads(fig)).toEqual(['1.9%', '54', '3.2%']);
  await expect(halfRow).toHaveText('成功率到 50% 要 54 步，在横轴以外');
  g = await geo(fig);
  expect(g.half).toBeNull();
  expect(g.guide).toBeNull();
  await slider(fig, 's').press('End');
  await at('−2', '1', '800');
  expect(await reads(fig)).toEqual(['1.9%', '54', '99.88%']);
  for (let i = 0; i < 3; i++) await slider(fig, 's').press('ArrowLeft');
  await at('−2', '1', '100');

  await slider(fig, 'l').press('Home');
  await at('−2', '0.25', '100');
  expect(await reads(fig)).toEqual(['1.9%', '210', '3.9%']);
  await expect(halfRow).toHaveText('成功率到 50% 要 210 步，在横轴以外');
  await slider(fig, 'l').press('End');
  await at('−2', '4', '100');
  expect(await reads(fig)).toEqual(['1.9%', '15', '99.74%']);
  for (let i = 0; i < 2; i++) await slider(fig, 'l').press('ArrowLeft');
  await at('−2', '1', '100');

  await slider(fig, 'x').press('Home');
  await at('−8', '1', '100');
  // 初始概率小两个数量级多，100 步里几乎不动
  expect(await reads(fig)).toEqual(['0.0048%', '18281', '0.0048%']);
  await slider(fig, 'x').press('End');
  await at('1', '1', '100');
  expect(await reads(fig)).toEqual(['28.0%', '4', '99.04%']);
  for (let i = 0; i < 5; i++) await slider(fig, 'x').press('ArrowLeft');
  for (let i = 0; i < 2; i++) await slider(fig, 's').press('ArrowRight');
  await at('−4', '1', '400');
  expect(await reads(fig)).toEqual(['0.26%', '348', '98.2%']);
  expect(errors).toEqual([]);
});

test('each linked line lights its marks and readout, and pointing at the figure lights the line', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  for (const key of ['init', 'grad', 'half', 'end'] as const) {
    const fig = await open(page);
    const line = page.locator(`${CODE} .ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(IN_FIG[key] + 1);
    await expect(fig.locator('[data-hl-on]'), key).toHaveCount(IN_FIG[key]);
  }
  const fig = await open(page);
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  // 主色的线的外框中心不一定在线上：取第 30 步的点（路径的第 31 个点），离 50% 的虚线也远
  const hit = fig.locator('.epg__curve .epg__hit');
  await hit.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  const xy = (await hit.getAttribute('d'))!.split(' ')[30].slice(1).split(',').map(Number);
  const onCurve = await hit.evaluate((el, [x, y]) => {
    const m = (el as SVGGraphicsElement).getScreenCTM()!;
    return { x: m.a * x + m.c * y + m.e, y: m.b * x + m.d * y + m.f };
  }, xy);
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.parentElement?.getAttribute('class'), onCurve)).toBe('epg__curve');
  if (mobile) await page.touchscreen.tap(onCurve.x, onCurve.y);
  else await page.mouse.move(onCurve.x, onCurve.y);
  await expect(lit).toContainText(LINES.grad);
  await expect(page.locator('[data-hl-on]')).toHaveCount(IN_FIG.grad + 1);
  await point(fig.locator('.epg__half .epg__hitbox'), mobile);
  await expect(lit).toContainText(LINES.half);
  await expect(page.locator('[data-hl-on]')).toHaveCount(IN_FIG.half + 1);
  await point(fig.locator('circle.epg__dot--init'), mobile);
  await expect(lit).toContainText(LINES.init);
  await point(fig.locator('.epg__row[data-hl="end"]'), mobile);
  await expect(lit).toContainText(LINES.end);
  // 灰色的参照曲线、它的图例和竖的细线不接指针
  for (const sel of ['.epg__refs path.epg__ref', 'line.epg__ref', 'line.epg__guide'])
    expect(await fig.locator(sel).first().evaluate((el) => getComputedStyle(el).pointerEvents), sel).toBe('none');
  // 到 50% 的点在横轴以外时不画，half 只剩虚线和读数
  await slider(fig, 'x').press('Home');
  await expect(fig.locator('.epg')).toHaveAttribute('data-x', '-8');
  const line = page.locator(`${CODE} .ac__ln[data-hl="half"]`);
  await line.scrollIntoViewIfNeeded();
  await point(line.locator('span').first(), mobile);
  await expect(fig.locator('[data-hl-on]')).toHaveCount(IN_FIG.half - 1);
});

test('the code has the base, the expected gradient, the curve and the steps to a threshold, and the page has six questions without a 手撕', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/pretraining/mid_training_for_rl.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def initial_logits(exposure, k=K, correct=CORRECT):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(5); // 4 个 @step，加上第 1 步之前 initial_logits 的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(4);
  await expect(code).toContainText('def steps_to_threshold(initial_logit, lr, threshold=0.5, max_steps=10**6):');
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  for (const [type, n] of [['概念', 3], ['计算', 1], ['对比', 1], ['开放', 1], ['手撕', 0]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-qid="rlready-compare"]')).toContainText('对照本页「图示」一节，');
  await expect(page.locator('#interview .qi[data-qid="rlready-compare"]')).toContainText('在图上看。');
  // 整句核对：几个标题在正文和面试题里各出现不止一次，只查标题抓不住「直觉」里少了哪一句；正文的指针只在 .prose 里找
  const prose = page.locator('.prose');
  for (const t of [
    '2503.01307 把差别归到底座里有没有验证、回溯这类认知行为，见「R1 式 RL：推理模型是怎么训出来的」那一页。',
    '上也能涨分，在 Llama3、OLMo2 上往往不行，见「RLVR：可验证奖励的 RL」那一页。',
    '实际训练时也几乎采不到，见「策略梯度定理与 REINFORCE」那一页。',
    '探索也从底座的分布出发，见「探索与多臂老虎机：ε-greedy、UCB 与 Thompson sampling」那一页。',
    'RL 能不能做出底座做不出的题，见「RL 能否扩展推理能力：pass@k 之争」那一页。',
    '退火和换数据的做法见「Mid-training 与退火：最后阶段喂什么数据」那一页。',
    'RL 阶段按难度挑题，见「难度筛选与课程：通过率、零优势组与 rollout 分配」那一页。',
    '这一项和「baseline、优势与方差缩减」那一页的',
  ])
    await expect(prose).toContainText(t);
  await expect(page.locator('#interview .qi[data-qid="rlready-side-effects"]')).toContainText('细节见「代码环境里的 reward hacking：改测试、写死输出与防御」那一页。');
});

test('the chosen curve and its dots take the accent, the references the muted colour, and the hit strokes stay transparent when lit, in dark mode and again in light mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  const fig = await open(page);
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'strokeWidth' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const accent = await tokenColor(page, '--accent');
  const muted = await tokenColor(page, '--viz-muted');
  expect(await style(fig.locator('.epg__curve .epg__line'), 'stroke')).toBe(accent);
  expect(await style(fig.locator('.epg__key .epg__line'), 'stroke')).toBe(accent);
  for (const k of ['init', 'half', 'end']) expect(await style(fig.locator(`circle.epg__dot--${k}`), 'fill'), k).toBe(accent);
  expect(await style(fig.locator('.epg__refs path.epg__ref').first(), 'stroke')).toBe(muted);
  expect(await style(fig.locator('line.epg__ref'), 'stroke')).toBe(muted);
  expect(await style(fig.locator('.epg__half line.epg__dash'), 'stroke')).toBe(await tokenColor(page, '--text'));
  expect(await style(fig.locator('[data-v="half"]'), 'color')).toBe(accent);
  // 全局的高亮规则给图元描边；透明的粗线和窄条点亮时也不能被描出来
  for (const [g, sel] of [['.epg__curve', '.epg__hit'], ['.epg__half', '.epg__hitbox']] as const) {
    await fig.locator(g).evaluate((el) => el.setAttribute('data-hl-on', ''));
    expect(await style(fig.locator(`${g} ${sel}`), 'stroke'), g).toMatch(/^(rgba\(0, 0, 0, 0\)|none)$/);
    expect(await style(fig.locator(`${g} ${sel}`), 'fill'), g).toMatch(/^(rgba\(0, 0, 0, 0\)|none)$/);
  }
  expect(await style(fig.locator('.epg__curve .epg__line'), 'strokeWidth')).toBe('3px');
  // 主题在加载时定，所以重新打开页面再查一遍浅色
  await page.emulateMedia({ colorScheme: 'light' });
  const light = await open(page);
  expect(await style(light.locator('.epg__curve .epg__line'), 'stroke')).toBe(await tokenColor(page, '--accent'));
  expect(await style(light.locator('.epg__refs path.epg__ref').first(), 'stroke')).toBe(await tokenColor(page, '--viz-muted'));
  expect(await style(light.locator('.epg__half line.epg__dash'), 'stroke')).toBe(await tokenColor(page, '--text'));
  expect(await tokenColor(page, '--accent')).not.toBe(accent);
});

/** 出了画板的字、压在一起的图例，和出了坐标区的点 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.epg svg').evaluate((svg: SVGSVGElement) => {
    const vb = svg.viewBox.baseVal;
    const out: string[] = [];
    // 左右各留 1.5 个单位；上下留 0.5：getBBox 的高度含字体的上下留白，比字形本身高，各平台的字体也不一样
    for (const t of [...svg.querySelectorAll<SVGTextElement>('text')]) {
      const b = t.getBBox();
      if (b.x < vb.x + 1.5 || b.y < vb.y + 0.5 || b.x + b.width > vb.x + vb.width - 1.5 || b.y + b.height > vb.y + vb.height - 0.5) out.push(`画板：${t.textContent}`);
    }
    const names = [...svg.querySelectorAll<SVGTextElement>('text.epg__name')].map((t) => [t.textContent, t.getBBox()] as const);
    for (const [i, [na, a]] of names.entries())
      for (const [nb, b] of names.slice(i + 1))
        if (a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height) out.push(`图例：${na} 压住 ${nb}`);
    for (const c of [...svg.querySelectorAll<SVGCircleElement>('circle.epg__dot')]) {
      const x = Number(c.getAttribute('cx'));
      const y = Number(c.getAttribute('cy'));
      if (x < 34 || x > 330 || y < 26 || y > 176) out.push(`点：${c.getAttribute('class')} 在 (${x}, ${y})`);
    }
    return out;
  });
}

test('the figure fits, and the labels and dots stay on the board at the corners of the sliders', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  const box = fig.locator('.epg');
  for (const xk of ['Home', 'End'] as const) {
    await slider(fig, 'x').press(xk);
    for (const lk of ['Home', 'End'] as const) {
      await slider(fig, 'l').press(lk);
      for (const sk of ['Home', 'End'] as const) {
        await slider(fig, 's').press(sk);
        await expect(box).toHaveAttribute('data-steps', sk === 'Home' ? '20' : '800');
        await expect(box).toHaveAttribute('data-lr', lk === 'Home' ? '0.25' : '4');
        expect(await stray(fig), `${xk} ${lk} ${sk}`).toEqual([]);
      }
    }
  }
  await expectFiguresFit(page);
});

test('seven pages point here, four list it as related both ways, and it is the eleventh page of the module', async ({ page }) => {
  test.slow();
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['mid-training-annealing', 'policy-gradient', 'exploration-bandits', 'rl-reasoning-boundary']);
  // 正文里的指针在 .prose 里找，答案里的在那道题里找
  for (const [p, where, text] of [
    ['pretraining/mid-training-annealing/', '.prose', `推理和 RL（强化学习）之前的 mid-training 该放什么数据，见${TITLE}。`],
    ['rl-basics/policy-gradient/', '.prose', `底座几乎不生成的回答也几乎分不到梯度，见${TITLE}。`],
    ['rl-basics/exploration-bandits/', '#interview .qi[data-qid="bandit-llm"]', `先把这类路径的概率抬起来，见${TITLE}。`],
    ['reasoning/rl-reasoning-boundary/', '#interview .qi[data-qid="passk-expand"]', `RL 才有可挪的概率，见${TITLE}。`],
    ['reasoning/r1-style-rl/', '#interview .qi[data-qid="r1-aha"]', `怎样把 Llama 这类底座补上来，见${TITLE}。`],
    ['alignment-rl/rlvr/', '#interview .qi[data-qid="rlvr-grpo-why"]', `能改变什么，见${TITLE}。`],
    ['rl-gym/code-env-hacking/', '#interview .qi[data-qid="codehack-why-rl"]', `mid-training 里放进去的东西怎样影响之后的 RL，见${TITLE}。`],
  ] as const) {
    await page.goto(p);
    await expect(page.locator(where), p).toContainText(text);
  }
  for (const p of ['pretraining/mid-training-annealing/', 'rl-basics/policy-gradient/', 'rl-basics/exploration-bandits/', 'reasoning/rl-reasoning-boundary/']) {
    await page.goto(p);
    await expect(page.locator('#related a[href$="pretraining/mid-training-for-rl/"]'), p).toHaveCount(1);
  }
  await page.goto('pretraining/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(9, 11)).toEqual(['mid-training-annealing', 'mid-training-for-rl']);
  await expect(page.locator('article[data-topic="mid-training-for-rl"]')).toContainText('6 道面试题 · 含手撕');
});
