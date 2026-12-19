import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'rl-gym/async-rollout/';
const TITLE = '「异步 rollout：长尾、过时数据与 decoupled PPO」那一页';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const LINES = {
  util: ['"util": busy / (S * t),'],
  stale: ['stale = [j // B - vs[0] for j, vs in enumerate(versions)]'],
  partial: ['v_eng = v'],
  admit: ['if slots[s] is None and not pending and nxt < n and nxt // B <= v_eng + eta:'],
} as const;
/** 初始状态（长尾中、η = 1、partial rollout 关）每个 key 在图里挂了几个元素：util 是 6 个训练块和一行读数，stale 是 20 段、图例的 1 到 3 和一行读数 */
const IN_FIG = { util: 7, stale: 24, partial: 2, admit: 1 } as const;
const S = { tail: '长尾', eta: 'η（最多落后几个版本）', partial: 'partial rollout' } as const;

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, k: keyof typeof S) => fig.getByRole('slider', { name: S[k], exact: true });
const reads = (fig: Locator) => Promise.all(['T', 'util', 'train', 'stale-mean', 'stale-max', 'stale-tok', 'cross', 'eta'].map((k) => fig.locator(`[data-v="${k}"]`).textContent()));

test('the middle tail at η = 1 with partial rollout off takes 37 ticks, and all three sliders move the timeline and the readouts', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.arx');
  await expect(box).toHaveAttribute('data-tail', 'some');
  await expect(box).toHaveAttribute('data-eta', '1');
  await expect(box).toHaveAttribute('data-partial', 'off');
  await expect(slider(fig, 'tail')).toHaveAttribute('aria-valuetext', '中');
  await expect(slider(fig, 'eta')).toHaveAttribute('aria-valuetext', '1');
  await expect(slider(fig, 'partial')).toHaveAttribute('aria-valuetext', '关');
  expect(await reads(fig)).toEqual(['37 格', '64.9%', '48.6%', '0.83', '1', '0.83', '0 / 24', 'η = 1']);
  await expect(fig.locator('.arx__train')).toHaveCount(6);
  await expect(fig.locator('.arx__seg[data-slot]')).toHaveCount(24);
  await expect(fig.locator('.arx__switch[data-v]')).toHaveCount(5);

  await slider(fig, 'tail').press('Home');
  await expect(box).toHaveAttribute('data-tail', 'none');
  await expect(slider(fig, 'tail')).toHaveAttribute('aria-valuetext', '无');
  expect(await reads(fig)).toEqual(['27 格', '88.9%', '66.7%', '0.83', '1', '0.83', '0 / 24', 'η = 1']);
  await slider(fig, 'tail').press('End');
  await expect(box).toHaveAttribute('data-tail', 'heavy');
  await expect(slider(fig, 'tail')).toHaveAttribute('aria-valuetext', '重');
  expect(await reads(fig)).toEqual(['51 格', '47.1%', '35.3%', '0.83', '1', '0.83', '0 / 24', 'η = 1']);
  await slider(fig, 'eta').press('Home');
  await expect(box).toHaveAttribute('data-eta', '0');
  await expect(slider(fig, 'eta')).toHaveAttribute('aria-valuetext', '0');
  expect(await reads(fig)).toEqual(['72 格', '33.3%', '25.0%', '0.00', '0', '0.00', '0 / 24', 'η = 0']);
  // 同步：每段的版本差都是 0
  await expect(fig.locator('.arx__seg[data-slot]:not(.arx__seg--s0)')).toHaveCount(0);
  await slider(fig, 'eta').press('End');
  await expect(box).toHaveAttribute('data-eta', '3');
  await expect(slider(fig, 'eta')).toHaveAttribute('aria-valuetext', '3');
  expect(await reads(fig)).toEqual(['41 格', '58.5%', '43.9%', '1.08', '3', '1.19', '0 / 24', 'η = 3']);
  await slider(fig, 'partial').press('End');
  await expect(box).toHaveAttribute('data-partial', 'on');
  await expect(slider(fig, 'partial')).toHaveAttribute('aria-valuetext', '开');
  expect(await reads(fig)).toEqual(['32 格', '75.0%', '56.3%', '1.54', '3', '1.24', '6 / 24', 'η = 3']);
  await expect(fig.locator('.arx__seg--resumed[data-slot]')).toHaveCount(9);
  await slider(fig, 'partial').press('Home');
  await expect(slider(fig, 'partial')).toHaveAttribute('aria-valuetext', '关');
  await expect(fig.locator('.arx__seg--resumed[data-slot]')).toHaveCount(0);
  expect(errors).toEqual([]);
});

test('each linked line lights its segments, blocks and readouts, and pointing at the figure lights the line', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  for (const key of ['util', 'stale', 'partial', 'admit'] as const) {
    const fig = await open(page);
    const lines = page.locator(`${CODE} .ac__ln[data-hl="${key}"]`);
    await expect(lines, key).toHaveCount(LINES[key].length);
    for (const [i, text] of LINES[key].entries()) await expect(lines.nth(i), key).toContainText(text);
    await lines.first().scrollIntoViewIfNeeded();
    await point(lines.first().locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(IN_FIG[key] + LINES[key].length);
    await expect(fig.locator('[data-hl-on]'), key).toHaveCount(IN_FIG[key]);
  }
  let fig = await open(page);
  const block = fig.locator('.arx__train[data-k="2"]');
  await block.scrollIntoViewIfNeeded();
  await point(block.locator('rect'), mobile);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText(LINES.util[0]);
  const seg = fig.locator('.arx__seg[data-req="9"]');
  await point(seg, mobile);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText(LINES.stale[0]);
  await expect(fig.locator('[data-hl-on]')).toHaveCount(IN_FIG.stale);
  const row = fig.locator('.arx__row-read[data-hl="admit"]');
  await point(row, mobile);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText(LINES.admit[0]);
  // 打开 partial rollout 以后，接着写的段点亮换权重的那一行
  fig = await open(page);
  await slider(fig, 'tail').press('End');
  await slider(fig, 'partial').press('End');
  const resumed = fig.locator('.arx__seg--resumed[data-slot]').first();
  await resumed.scrollIntoViewIfNeeded();
  await point(resumed, mobile);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText(LINES.partial[0]);
  // 版本差是 0、又不是接着写的段不挂 key
  await expect(fig.locator('.arx__seg--s0:not(.arx__seg--resumed)[data-hl]')).toHaveCount(0);
});

test('the code is the simulator and the decoupled objective, and the page has six questions with one 对比 and one 手撕', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/rl-gym/async_rollout.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def simulate(lengths, eta, partial, max_ticks=10_000):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 6 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(4);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="计算"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="概念"]')).toHaveCount(3);
  const article = page.locator('.article');
  for (const t of [
    '「on-policy、off-policy 与 offline RL」那一页',
    '「重要性采样：无偏、方差与截断」那一页',
    '「TRPO、自然梯度与 PPO 的由来」那一页',
    '「从 Gym 到 LLM 环境：reset / step、多轮交互与观测掩码」那一页',
    '「训推不一致与修正」那一页',
    '「Continuous batching：迭代级调度与 chunked prefill」那一页',
    '「难度筛选与课程：通过率、零优势组与 rollout 分配」那一页',
  ])
    await expect(article).toContainText(t);
});

test('gaps 0 and 1 take the accent colour, 2 and 3 the warning colour, resumed segments and switches are dashed, in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  const fig = await open(page);
  await slider(fig, 'tail').press('End');
  await slider(fig, 'eta').press('End');
  await slider(fig, 'partial').press('End');
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'strokeDasharray') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  for (const [g, token] of [[0, '--accent'], [1, '--accent'], [2, '--warn'], [3, '--warn']] as const) {
    expect(await style(fig.locator(`.arx__key[data-gap="${g}"] rect`), 'fill'), String(g)).toBe(await tokenColor(page, token));
    await expect(fig.locator(`.arx__seg--s${g}[data-slot]`).first(), String(g)).toBeAttached();
  }
  expect(await style(fig.locator('.arx__seg--resumed[data-slot]').first(), 'strokeDasharray')).not.toBe('none');
  expect(await style(fig.locator('.arx__seg[data-slot]:not(.arx__seg--resumed)').first(), 'stroke')).toBe('none');
  expect(await style(fig.locator('.arx__switch[data-v]').first(), 'strokeDasharray')).not.toBe('none');
});

/** 出了画板的字，和相互压住的字 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.arx svg').evaluate((svg: SVGSVGElement) => {
    const vb = svg.viewBox.baseVal;
    const out: string[] = [];
    const ts = [...svg.querySelectorAll<SVGTextElement>('text')];
    const bs = ts.map((t) => t.getBBox());
    // 左右各留 1.5 个单位；上下留 0.5：getBBox 的高度含字体的上下留白，比字形本身高，各平台的字体也不一样
    ts.forEach((t, i) => {
      const b = bs[i];
      if (b.x < vb.x + 1.5 || b.y < vb.y + 0.5 || b.x + b.width > vb.x + vb.width - 1.5 || b.y + b.height > vb.y + vb.height - 0.5) out.push(`画板：${t.textContent}`);
      for (let j = 0; j < i; j++) {
        const a = bs[j];
        if (a.x < b.x + b.width - 0.5 && b.x < a.x + a.width - 0.5 && a.y < b.y + b.height - 0.5 && b.y < a.y + a.height - 0.5) out.push(`${ts[j].textContent} 和 ${t.textContent}`);
      }
    });
    return out;
  });
}

test('the figure fits, and the labels stay on the board for every tail at both ends of η, with partial rollout off and on', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  const box = fig.locator('.arx');
  for (const tk of ['Home', 'End'] as const) {
    await slider(fig, 'tail').press(tk);
    for (const ek of ['Home', 'End'] as const) {
      await slider(fig, 'eta').press(ek);
      for (const pk of ['Home', 'End'] as const) {
        await slider(fig, 'partial').press(pk);
        await expect(box).toHaveAttribute('data-partial', pk === 'Home' ? 'off' : 'on');
        expect(await stray(fig), `${tk} ${ek} ${pk}`).toEqual([]);
      }
    }
  }
  await expectFiguresFit(page);
});

test('eight pages point here, six list it as related, and async-rollout is the ninth page of rl-gym', async ({ page }) => {
  test.slow(); // 16 次跳转
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related.sort()).toEqual(['continuous-batching', 'kl-estimators', 'on-off-policy', 'rl-frameworks', 'rl-scaling', 'train-inference-mismatch']);
  const back = ['alignment-rl/train-inference-mismatch/', 'alignment-rl/rl-scaling/', 'alignment-rl/kl-estimators/', 'inference/continuous-batching/', 'rl-basics/on-off-policy/', 'rl-gym/rl-frameworks/'];
  for (const p of [...back, 'reasoning/r1-style-rl/', 'rl-gym/tool-use-rl/']) {
    await page.goto(p);
    await expect(page.locator('.article'), p).toContainText(TITLE);
  }
  for (const p of back) {
    await page.goto(p);
    await expect(page.locator('#related a[href$="rl-gym/async-rollout/"]'), p).toHaveCount(1);
  }
  await page.goto('rl-gym/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 9)).toEqual(['rl-env-interface', 'verifiers', 'reward-shaping', 'code-env-hacking', 'tool-use-rl', 'multi-turn-credit', 'env-scaling', 'difficulty-curriculum', 'async-rollout']);
  await expect(page.locator('article[data-topic="async-rollout"]')).toContainText('6 道面试题 · 含手撕');
});
