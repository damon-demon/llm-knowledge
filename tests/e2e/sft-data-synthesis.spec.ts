import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'sft-peft/sft-data-synthesis/';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const TITLE = '「SFT 数据合成：Self-Instruct、Evol-Instruct、Magpie 与拒绝采样」那一页';
const LINES = {
  keep: 'return 1 - power(1 - p, n)',
  cap: 'total += 1 - cdf',
  resample: 'kept = capped_mean(p, k, cap) + miss * capped_mean(p, extra, cap)',
  budget: 'samples = k + miss * extra',
  hard: "'hard_share': hard_kept / kept,",
} as const;
/** 每个 key 在图里挂了几个元素：keep 是 20 根柱的组和第一行读数；cap、budget 各是一行读数；hard 是两根堆叠柱的难题一段和第三行读数；resample 是补采的一截和图例（打开补采时） */
const IN_FIG = { keep: 2, cap: 1, resample: 2, budget: 1, hard: 3 } as const;
const S = { k: '采样数 k', c: '最多留几条', r: '补采 2k 个' } as const;

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, k: keyof typeof S) => fig.getByRole('slider', { name: S[k], exact: true });
const reads = (fig: Locator) => Promise.all(['prompts', 'hard', 'kept', 'share', 'samples'].map((k) => fig.locator(`[data-v="${k}"]`).textContent()));
/** 20 根柱的高度占纵轴的比例（纵轴是第二条 rsx__axis） */
async function barShares(fig: Locator): Promise<number[]> {
  const axis = fig.locator('line.rsx__axis').nth(1);
  const len = Number(await axis.getAttribute('y2')) - Number(await axis.getAttribute('y1'));
  const hs = await fig.locator('.rsx__bars rect.rsx__bar').evaluateAll((rs) => rs.map((r) => Number(r.getAttribute('height'))));
  return hs.map((h) => h / len);
}

test('every slider track is wider than 100px and every name is one line; k = 8, no cap, no resampling: 12.9, 2.3, 42.9, 6.3% and 160.0, and each slider moves its own input', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.rsx');
  const at = async (k: string, c: string, r: string) => {
    await expect(box).toHaveAttribute('data-k', k);
    await expect(box).toHaveAttribute('data-cap', c);
    await expect(box).toHaveAttribute('data-resample', r === '开' ? '1' : '0');
    await expect(slider(fig, 'k')).toHaveAttribute('aria-valuetext', k);
    await expect(slider(fig, 'c')).toHaveAttribute('aria-valuetext', c);
    await expect(slider(fig, 'r')).toHaveAttribute('aria-valuetext', r);
  };
  // 名字写短（D190 以后放不下会换行）：每个滑块的轨道都要比 100 像素宽，名字只占一行（一行约 23px）
  for (const k of ['k', 'c', 'r'] as const) {
    expect((await slider(fig, k).boundingBox())!.width, k).toBeGreaterThan(100);
    expect((await fig.locator('.viz-slider__label span', { hasText: S[k] }).boundingBox())!.height, k).toBeLessThan(30);
  }
  await at('8', '不限', '关');
  expect(await reads(fig)).toEqual(['12.9', '2.3', '42.9', '6.3%', '160.0']);
  await expect(fig.locator('.rsx__bars rect.rsx__bar')).toHaveCount(20);
  await expect(fig.locator('.rsx__bars rect.rsx__bar--hard')).toHaveCount(8);
  await expect(fig.locator('rect.rsx__extra')).toHaveCount(0);
  await expect(fig.locator('.rsx__row[data-hl="keep"]')).toHaveText('留下样本的题（期望）：12.9 道，其中难题 2.3 道（共 8 道）');
  await expect(fig.locator('.rsx__row[data-hl="hard"]')).toHaveText('难题占保留样本的 6.3%（占题目的 40%）');
  // 柱从左到右不升（通过率从高到低），最右两根最矮，约 15%
  const shares = await barShares(fig);
  for (let i = 1; i < 20; i++) expect(shares[i]).toBeLessThanOrEqual(shares[i - 1]);
  expect(shares[18]).toBe(shares[19]);
  expect(shares[19]).toBeCloseTo(0.149, 2);
  expect(shares[17]).toBeGreaterThan(shares[19]);

  // 不设上限时，k 从 1 到 64，难题的占比都是 6.3%
  await slider(fig, 'k').press('Home');
  await at('1', '不限', '关');
  expect(await reads(fig)).toEqual(['5.4', '0.3', '5.4', '6.3%', '20.0']);
  await slider(fig, 'k').press('End');
  await at('64', '不限', '关');
  expect(await reads(fig)).toEqual(['19.0', '7.0', '343.0', '6.3%', '1280.0']);
  expect((await barShares(fig))[19]).toBeCloseTo(0.725, 2);
  for (let i = 0; i < 3; i++) await slider(fig, 'k').press('ArrowLeft');
  await at('8', '不限', '关');

  // 每道题只留 1 条：占比变成在留下样本的题里的份额
  await slider(fig, 'c').press('Home');
  await at('8', '1', '关');
  expect(await reads(fig)).toEqual(['12.9', '2.3', '12.9', '17.7%', '160.0']);
  await slider(fig, 'c').press('ArrowRight');
  await at('8', '2', '关');
  expect(await reads(fig)).toEqual(['12.9', '2.3', '21.8', '12.3%', '160.0']);
  await slider(fig, 'c').press('ArrowLeft');

  // 补采：柱顶多出虚线的一截，图例多一项
  await slider(fig, 'r').press('End');
  await at('8', '1', '开');
  expect(await reads(fig)).toEqual(['16.7', '4.8', '16.7', '29.0%', '274.2']);
  await expect(fig.locator('rect.rsx__extra')).toHaveCount(21); // 20 截加图例的色块
  await expect(fig.locator('.rsx__key[data-hl="resample"]')).toContainText('补采以后多留下的');
  await slider(fig, 'k').press('End');
  await at('64', '1', '开');
  expect(await reads(fig)).toEqual(['20.0', '8.0', '20.0', '39.9%', '1402.9']);
  await slider(fig, 'c').press('End');
  await at('64', '不限', '开');
  expect(await reads(fig)).toEqual(['20.0', '8.0', '346.3', '7.2%', '1402.9']);
  await slider(fig, 'r').press('Home');
  await at('64', '不限', '关');
  await expect(fig.locator('rect.rsx__extra')).toHaveCount(0);
  expect(errors).toEqual([]);
});

test('each linked line lights its part of the figure, and pointing at the figure lights the line', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  for (const key of ['keep', 'cap', 'resample', 'budget', 'hard'] as const) {
    const fig = await open(page);
    if (key === 'resample') {
      await slider(fig, 'r').press('End');
      await expect(fig.locator('.rsx')).toHaveAttribute('data-resample', '1');
    }
    const line = page.locator(`${CODE} .ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(fig.locator('[data-hl-on]'), key).toHaveCount(IN_FIG[key]);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(IN_FIG[key] + 1);
  }
  const fig = await open(page);
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  const hl = await tokenColor(page, '--link-hl');
  // 指着最后一根柱（难题），亮的是 keep 那一行，柱的描边换成联动高亮色
  const bar = fig.locator('.rsx__bars rect.rsx__bar').nth(19);
  await bar.scrollIntoViewIfNeeded();
  await point(bar, mobile);
  await expect(lit).toContainText(LINES.keep);
  await expect(page.locator('[data-hl-on]')).toHaveCount(IN_FIG.keep + 1);
  await expect.poll(() => bar.evaluate((r) => getComputedStyle(r).stroke)).toBe(hl);
  const seg = fig.locator('.rsx__stack--kept rect[data-hl="hard"]');
  await point(seg, mobile);
  await expect(lit).toContainText(LINES.hard);
  await expect(page.locator('[data-hl-on]')).toHaveCount(IN_FIG.hard + 1);
  await expect.poll(() => seg.evaluate((r) => getComputedStyle(r).stroke)).toBe(hl);
  await point(fig.locator('.rsx__row[data-hl="budget"]'), mobile);
  await expect(lit).toContainText(LINES.budget);
  await point(fig.locator('.rsx__row[data-hl="cap"]'), mobile);
  await expect(lit).toContainText(LINES.cap);
  // 柱的中间落到的是柱本身
  const b = (await fig.locator('.rsx__bars rect.rsx__bar').nth(0).boundingBox())!;
  expect(await page.evaluate(([x, y]) => document.elementFromPoint(x, y)?.getAttribute('class'), [b.x + b.width / 2, b.y + b.height / 2])).toBe('rsx__bar rsx__bar--easy');
  // 没挂 key 的图例色块、堆叠柱里易和中的两段、刻度和图例的字不接指针
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  for (const sel of ['rect.rsx__seg--dead', 'rect.rsx__swatch--dead', 'text.rsx__tick', 'text.rsx__name']) expect(await pe(fig.locator(sel).first()), sel).toBe('none');
  // 补采的一截
  await slider(fig, 'r').press('End');
  const extra = fig.locator('.rsx__extras rect.rsx__extra').nth(19);
  await extra.scrollIntoViewIfNeeded();
  await point(extra, mobile);
  await expect(lit).toContainText(LINES.resample);
  await expect(page.locator('[data-hl-on]')).toHaveCount(IN_FIG.resample + 1);
});

test('the code is the hand-written solution of the page, the page has six questions with one 手撕, and window papers stay in the answers', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/sft-peft/sft_data_synthesis.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def keep_prob(p, n):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 6 个 @step，加上第 1 步之前 keep_prob 的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(5);
  await expect(code).toContainText('def grow_pool(seeds, candidates, threshold=0.7):');
  await expect(code).not.toContainText('def figure_readouts');
  await expect(code).not.toContainText('def power');
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  for (const [type, n] of [['概念', 1], ['对比', 1], ['计算', 1], ['开放', 2], ['手撕', 1]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  const cmp = page.locator('#interview .qi[data-qid="sftsynth-compare"]');
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  await expect(cmp).toContainText('在图上看。');
  await expect(page.locator('#interview .qi[data-qid="sftsynth-keep"] .answer__body')).toContainText('分别是 1.6 和 0.32 条。');
  const prose = page.locator('.prose');
  for (const t of [
    '合成以后怎样挑，见「SFT 数据：质量、数量与怎样挑」那一页。',
    '只在对的回答上做 SFT 和策略梯度的关系，见「策略梯度定理与 REINFORCE」那一页。',
    'R1 用 RL 训出的模型拒绝采样、再蒸馏给小模型，见「R1 式 RL：推理模型是怎么训出来的」那一页。',
    'RL 的任务和环境怎样合成，见「环境规模化：真实仓库、合成环境与自动出题」那一页。',
  ])
    await expect(prose).toContainText(t);
  for (const id of ['2607.17043', '2610.25812']) {
    await expect(prose, id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
});

test('the bands are the accent at three strengths, the resampled pieces are dashed, and the lit stroke stands out, in dark mode and again in light mode', async ({ page }) => {
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'fillOpacity' | 'strokeDasharray' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  for (const scheme of ['dark', 'light'] as const) {
    // 主题在加载时定，所以换了配色要重新打开页面
    await page.emulateMedia({ colorScheme: scheme });
    const fig = await open(page);
    const accent = await tokenColor(page, '--accent');
    for (const [band, op] of [['easy', '0.3'], ['mid', '0.6'], ['hard', '1']] as const) {
      const bar = fig.locator(`.rsx__bars rect.rsx__bar--${band}`).first();
      expect(await style(bar, 'fill'), `${scheme} ${band}`).toBe(accent);
      expect(await style(bar, 'fillOpacity'), `${scheme} ${band}`).toBe(op);
    }
    expect(await style(fig.locator('[data-v="share"]'), 'color')).toBe(accent);
    await slider(fig, 'r').press('End');
    const extra = fig.locator('.rsx__extras rect.rsx__extra').first();
    expect(await style(extra, 'stroke')).toBe(await tokenColor(page, '--text-2'));
    expect(await style(extra, 'strokeDasharray')).not.toBe('none');
    // 点亮以后：描边是 --link-hl（和三种填充都不同），补采的一截变成实线
    const hl = await tokenColor(page, '--link-hl');
    expect(hl).not.toBe(accent);
    await fig.locator('.rsx__extras').evaluate((el) => el.setAttribute('data-hl-on', ''));
    expect(await style(extra, 'stroke')).toBe(hl);
    expect(await style(extra, 'strokeDasharray')).toBe('none');
    const seg = fig.locator('.rsx__stack--prompts rect[data-hl="hard"]');
    await seg.evaluate((el) => el.setAttribute('data-hl-on', ''));
    expect(await style(seg, 'stroke')).toBe(hl);
  }
});

/** 出了画板的字、压在一起的图例 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.rsx svg').evaluate((svg: SVGSVGElement) => {
    const vb = svg.viewBox.baseVal;
    const out: string[] = [];
    for (const t of [...svg.querySelectorAll<SVGTextElement>('text')]) {
      const b = t.getBBox();
      if (b.x < vb.x + 1.5 || b.y < vb.y + 0.5 || b.x + b.width > vb.x + vb.width - 1.5 || b.y + b.height > vb.y + vb.height - 0.5) out.push(`画板：${t.textContent}`);
    }
    const names = [...svg.querySelectorAll<SVGTextElement>('text.rsx__name')].map((t) => [t.textContent, t.getBBox()] as const);
    for (const [i, [na, a]] of names.entries())
      for (const [nb, b] of names.slice(i + 1))
        if (a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height) out.push(`图例：${na} 压住 ${nb}`);
    return out;
  });
}

test('the figure fits, and the labels stay on the board at the corners of the sliders', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  const box = fig.locator('.rsx');
  for (const kk of ['Home', 'End'] as const) {
    await slider(fig, 'k').press(kk);
    for (const ck of ['Home', 'End'] as const) {
      await slider(fig, 'c').press(ck);
      for (const rk of ['Home', 'End'] as const) {
        await slider(fig, 'r').press(rk);
        await expect(box).toHaveAttribute('data-resample', rk === 'Home' ? '0' : '1');
        await expect(box).toHaveAttribute('data-k', kk === 'Home' ? '1' : '64');
        expect(await stray(fig), `${kk} ${ck} ${rk}`).toEqual([]);
      }
    }
  }
  await expectFiguresFit(page);
});

test('seven pages point here, three list it as related both ways, and it is the fourth page of the module', async ({ page }) => {
  test.slow();
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['instruction-tuning', 'sft-data-selection', 'synthetic-data']);
  for (const [p, where, t, both] of [
    ['sft-peft/instruction-tuning/', '.prose', `数据怎样让模型自己造（Self-Instruct、拒绝采样），见${TITLE}。`, true],
    ['sft-peft/sft-data-selection/', '.prose', `SFT 数据怎样生成，见${TITLE}；评测集的去污染留给以后讲评测的模块。`, true],
    ['pretraining/synthetic-data/', '.prose', `SFT 数据的合成见${TITLE}。`, true],
    ['rl-basics/policy-gradient/', '#interview', `只留下判对的回答时数据偏向通过率高的题，怎样补采见${TITLE}。`, false],
    ['rl-basics/on-off-policy/', '#interview', `过滤以后留下的数据偏向哪些题、怎样补采，见${TITLE}。`, false],
    ['reasoning/r1-style-rl/', '#interview', `按对错过滤留下的数据偏向容易的题，怎样补采见${TITLE}。`, false],
    ['rl-gym/env-scaling/', '#interview', `按测试过滤留下的轨迹偏向容易的任务，怎样补采见${TITLE}。`, false],
  ] as const) {
    await page.goto(p);
    await expect(page.locator(where), p).toContainText(t);
    await expect(page.locator('#related a[href$="sft-peft/sft-data-synthesis/"]'), p).toHaveCount(both ? 1 : 0);
  }
  await page.goto('sft-peft/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids).toEqual(['instruction-tuning', 'chat-template', 'sft-data-selection', 'sft-data-synthesis']);
  await expect(page.locator('article[data-topic="sft-data-synthesis"]')).toContainText('6 道面试题 · 含手撕');
  await page.goto('');
  await expect(page.locator('a[data-module="sft-peft"]')).toContainText('4 个知识点 · 22 题');
});
