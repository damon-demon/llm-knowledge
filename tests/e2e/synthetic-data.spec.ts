import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'pretraining/synthetic-data/';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const TITLE = '「预训练里的合成数据：改写、教科书与模型崩溃」那一页';
const LINES = {
  replace: 'counts = new',
  keep: 'counts = [a + b for a, b in zip(new, kept)]',
  acc: 'counts = [a + b for a, b in zip(counts, new)]',
  alive: 'return sum(1 for c in counts if c > 0)',
  tail: 'return sum(counts[-tail:]) / sum(counts)',
} as const;
/** 每个 key 在图里挂了几个元素：三种做法各是图例和两块里的线；alive 是上面的点和前两行读数；tail 是下面的点和第三行读数 */
const IN_FIG = { replace: 3, keep: 3, acc: 3, alive: 3, tail: 2 } as const;
const S = { n: '每代的样本数 n', m: '下一代的数据', t: '第几代 t' } as const;

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, k: keyof typeof S) => fig.getByRole('slider', { name: S[k], exact: true });
const reads = (fig: Locator) => Promise.all(['alive', 'tailAlive', 'tail', 'head'].map((k) => fig.locator(`[data-v="${k}"]`).textContent()));
/** 两条竖的细线的 x，两个点的 (cx, cy) */
const geo = (fig: Locator) =>
  fig.locator('.mcx svg').evaluate((svg) => {
    const n = (el: Element, a: string) => Number(el.getAttribute(a));
    const [ga, gb] = [...svg.querySelectorAll('line.mcx__guide')];
    const [da, db] = [...svg.querySelectorAll('circle.mcx__dot')];
    return { guides: [n(ga, 'x1'), n(gb, 'x1')], alive: [n(da, 'cx'), n(da, 'cy')], tail: [n(db, 'cx'), n(db, 'cy')] };
  });

test('200 samples, replace and generation 10 start at 15 classes alive and a tail of 0.055, and each slider moves its own input', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.mcx');
  const at = async (n: string, mode: string, name: string, t: string) => {
    await expect(box).toHaveAttribute('data-n', n);
    await expect(box).toHaveAttribute('data-mode', mode);
    await expect(box).toHaveAttribute('data-t', t);
    await expect(slider(fig, 'n')).toHaveAttribute('aria-valuetext', n);
    await expect(slider(fig, 'm')).toHaveAttribute('aria-valuetext', name);
    await expect(slider(fig, 't')).toHaveAttribute('aria-valuetext', t);
  };
  await at('200', 'replace', '替换', '10');
  expect(await reads(fig)).toEqual(['15', '2', '0.055', '0.215']);
  // 两块里竖的细线和两个点都在第 10 代上；选中的做法画粗
  let g = await geo(fig);
  expect(g.guides).toEqual([132.67, 132.67]);
  expect([g.alive[0], g.tail[0]]).toEqual([132.67, 132.67]);
  await expect(fig.locator('.mcx__run--on')).toHaveCount(2);
  await expect(fig.locator('.mcx__run--on .mcx__line--replace')).toHaveCount(2);

  await slider(fig, 't').press('Home');
  await at('200', 'replace', '替换', '0');
  // 第 0 代是同一份真实样本：200 个只见到 40 类
  expect(await reads(fig)).toEqual(['40', '12', '0.090', '0.215']);
  g = await geo(fig);
  expect(g.guides).toEqual([34, 34]);
  await slider(fig, 'm').press('End');
  await at('200', 'accumulate', '累积', '0');
  expect(await reads(fig)).toEqual(['40', '12', '0.090', '0.215']);
  await slider(fig, 't').press('End');
  await at('200', 'accumulate', '累积', '30');
  // 累积时一类也不死
  expect(await reads(fig)).toEqual(['40', '12', '0.075', '0.234']);
  await slider(fig, 'n').press('End');
  await at('2000', 'accumulate', '累积', '30');
  expect(await reads(fig)).toEqual(['50', '20', '0.100', '0.224']);
  await slider(fig, 'n').press('Home');
  await at('100', 'accumulate', '累积', '30');
  expect(await reads(fig)).toEqual(['32', '8', '0.072', '0.228']);
  await slider(fig, 'm').press('ArrowLeft');
  await at('100', 'keep', '保留 10% 真实数据', '30');
  // 保留下来的 10 个真实样本里有 9 类，它们一直活着
  expect(await reads(fig)).toEqual(['9', '1', '0.040', '0.180']);
  await slider(fig, 'm').press('Home');
  await at('100', 'replace', '替换', '30');
  expect(await reads(fig)).toEqual(['3', '0', '0.000', '0.290']);
  g = await geo(fig);
  expect(g.guides).toEqual([330, 330]);
  // 尾部全死：下面的点落在横轴上
  expect(g.tail[1]).toBe(206);
  await expect(fig.locator('.mcx__run--on .mcx__line--replace')).toHaveCount(2);
  expect(errors).toEqual([]);
});

test('each linked line lights its marks or readouts, and pointing at a line, a dot or a readout lights the line', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  for (const key of ['replace', 'keep', 'acc', 'alive', 'tail'] as const) {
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
  const tapAt = async (xy: { x: number; y: number }) => {
    if (mobile) await page.touchscreen.tap(xy.x, xy.y);
    else await page.mouse.move(xy.x, xy.y);
  };
  // 两块里各取一代，三条线在那里分得开：上面一块第 20 代（还活着 10、18、40 类），下面一块第 15 代（尾部 0.01、0.055、0.079）
  for (const [panel, gen] of [[0, 20], [1, 15]] as const) {
    for (const [i, key] of (['replace', 'keep', 'acc'] as const).entries()) {
      const hit = fig.locator('.mcx__run .mcx__hit').nth(3 * panel + i);
      await hit.evaluate((el) => el.scrollIntoView({ block: 'center' }));
      const [x, y] = (await hit.getAttribute('d'))!.split(' ')[gen].slice(1).split(',').map(Number);
      const xy = await hit.evaluate((el, [px, py]) => {
        const m = (el as SVGGraphicsElement).getScreenCTM()!;
        return { x: m.a * px + m.c * py + m.e, y: m.b * px + m.d * py + m.f };
      }, [x, y]);
      expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.parentElement?.getAttribute('data-hl'), xy), `${panel} ${key}`).toBe(key);
      await tapAt(xy);
      await expect(lit, `${panel} ${key}`).toContainText(LINES[key]);
      await expect(page.locator('[data-hl-on]'), `${panel} ${key}`).toHaveCount(IN_FIG[key] + 1);
    }
  }
  await point(fig.locator('circle.mcx__dot[data-hl="alive"]'), mobile);
  await expect(lit).toContainText(LINES.alive);
  await point(fig.locator('circle.mcx__dot[data-hl="tail"]'), mobile);
  await expect(lit).toContainText(LINES.tail);
  await point(fig.locator('.mcx__row[data-hl="alive"]').nth(1), mobile);
  await expect(lit).toContainText(LINES.alive);
  await point(fig.locator('.mcx__row[data-hl="tail"]'), mobile);
  await expect(lit).toContainText(LINES.tail);
  for (const sel of ['line.mcx__guide', 'line.mcx__true'])
    expect(await fig.locator(sel).first().evaluate((el) => getComputedStyle(el).pointerEvents), sel).toBe('none');
});

test('the code has the Gaussian and the categorical collapse with the three modes, and the page has six questions with one 手撕', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/pretraining/synthetic_data.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def std_normal(rnd):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 6 个 @step，加上第 1 步之前的 std_normal 一段
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(5);
  await expect(code).toContainText('def collapse_categorical(weights, n, generations, mode, seed):');
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  for (const [type, n] of [['概念', 2], ['计算', 0], ['对比', 1], ['开放', 2], ['手撕', 1]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  // 整句核对，只在正文（.prose）里找：第一句在答案里也有一遍，几页的标题在答案里也都出现过
  const article = page.locator('.prose');
  for (const t of [
    '独有数据不够时只能重复，重复的价值递减，见「数据受限的 scaling：重复的 token 值多少」那一页。',
    '改写之前先要过滤，低质量的网页怎样挑出来，见「网页数据流水线：去重与质量过滤」那一页。',
    '这里讲的是预训练的文本；RL 里合成的是任务和环境，见「环境规模化：真实仓库、合成环境与自动出题」那一页。',
  ])
    await expect(article).toContainText(t);
  // 答案里的指向各自核对：这几页的标题在页面上出现不止一次，删掉一道题里的那句，上面的整句核对发现不了
  for (const [qid, t] of [
    ['synth-why', '见「数据受限的 scaling：重复的 token 值多少」那一页'],
    ['synth-ratio', '见「数据受限的 scaling：重复的 token 值多少」那一页'],
    ['synth-sources', '见「网页数据流水线：去重与质量过滤」那一页'],
  ] as const)
    await expect(page.locator(`#interview .qi[data-qid="${qid}"]`), qid).toContainText(t);
});

test('replace is dashed in the text colour, keep green, accumulate the accent, and the hit strokes stay transparent when lit, in dark mode and again in light mode', async ({ page }) => {
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'strokeWidth' | 'strokeDasharray') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  for (const scheme of ['dark', 'light'] as const) {
    // 主题在加载时定，所以每种主题重新打开页面
    await page.emulateMedia({ colorScheme: scheme });
    const fig = await open(page);
    const want = { replace: await tokenColor(page, '--text'), keep: await tokenColor(page, '--ok'), accumulate: await tokenColor(page, '--accent') };
    for (const [m, c] of Object.entries(want)) {
      expect(await style(fig.locator(`.mcx__run path.mcx__line--${m}`).first(), 'stroke'), `${scheme} ${m}`).toBe(c);
      expect(await style(fig.locator(`g.mcx__key line.mcx__line--${m}`).first(), 'stroke'), `${scheme} ${m} key`).toBe(c);
    }
    expect(await style(fig.locator('.mcx__run path.mcx__line--replace').first(), 'strokeDasharray'), scheme).toBe('5px, 3px');
    expect(await style(fig.locator('.mcx__run path.mcx__line--keep').first(), 'strokeDasharray'), scheme).toBe('none');
    expect(await style(fig.locator('circle.mcx__dot--replace').first(), 'fill'), scheme).toBe(want.replace);
    // 保留和累积的点：切到那种做法才画出来
    for (const [m, key] of [['keep', 'ArrowRight'], ['accumulate', 'ArrowRight']] as const) {
      await slider(fig, 'm').press(key);
      expect(await style(fig.locator(`circle.mcx__dot--${m}`).first(), 'fill'), `${scheme} ${m} dot`).toBe(want[m]);
    }
    await slider(fig, 'm').press('Home');
    expect(await style(fig.locator('line.mcx__true'), 'stroke'), scheme).toBe(await tokenColor(page, '--viz-muted'));
    // 选中的做法画粗
    expect(await style(fig.locator('.mcx__run--on path.mcx__line').first(), 'strokeWidth'), scheme).toBe('2.5px');
    expect(await style(fig.locator('.mcx__run:not(.mcx__run--on) path.mcx__line').first(), 'strokeWidth'), scheme).toBe('1.5px');
    // 全局的高亮规则给图元描边；透明的粗线点亮时也不能被描出来，点亮的线更粗
    const run = fig.locator('.mcx__run[data-hl="keep"]').first();
    await run.evaluate((el) => el.setAttribute('data-hl-on', ''));
    expect(await style(run.locator('.mcx__hit'), 'stroke'), scheme).toMatch(/^(rgba\(0, 0, 0, 0\)|none)$/);
    expect(await style(run.locator('.mcx__hit'), 'fill'), scheme).toMatch(/^(rgba\(0, 0, 0, 0\)|none)$/);
    expect(await style(run.locator('.mcx__line'), 'strokeWidth'), scheme).toBe('3px');
  }
});

/** 出了画板的字，和压在一起的图例 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.mcx svg').evaluate((svg: SVGSVGElement) => {
    const vb = svg.viewBox.baseVal;
    const out: string[] = [];
    // 左右各留 1.5 个单位；上下留 0.5：getBBox 的高度含字体的上下留白，比字形本身高，各平台的字体也不一样
    for (const t of [...svg.querySelectorAll<SVGTextElement>('text')]) {
      const b = t.getBBox();
      if (b.x < vb.x + 1.5 || b.y < vb.y + 0.5 || b.x + b.width > vb.x + vb.width - 1.5 || b.y + b.height > vb.y + vb.height - 0.5) out.push(`画板：${t.textContent}`);
    }
    const keys = [...svg.querySelectorAll<SVGTextElement>('.mcx__key text')].map((t) => [t.textContent, t.getBBox()] as const);
    for (const [i, [na, a]] of keys.entries())
      for (const [nb, b] of keys.slice(i + 1))
        if (a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height) out.push(`图例：${na} 压住 ${nb}`);
    return out;
  });
}

test('the figure fits, and the labels stay on the board at the four corners of n and t', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  const box = fig.locator('.mcx');
  for (const nk of ['Home', 'End'] as const) {
    await slider(fig, 'n').press(nk);
    for (const tk of ['Home', 'End'] as const) {
      await slider(fig, 't').press(tk);
      await expect(box).toHaveAttribute('data-t', tk === 'Home' ? '0' : '30');
      await expect(box).toHaveAttribute('data-n', nk === 'Home' ? '100' : '2000');
      expect(await stray(fig), `${nk} ${tk}`).toEqual([]);
    }
  }
  await expectFiguresFit(page);
});

test('data-curation, data-constrained-scaling and env-scaling point here and list it as related both ways, and it is the seventh page of the module', async ({ page }) => {
  test.slow();
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['data-curation', 'data-constrained-scaling', 'env-scaling', 'pretraining-distillation', 'sft-data-synthesis']);
  for (const p of ['pretraining/data-curation/', 'pretraining/data-constrained-scaling/', 'rl-gym/env-scaling/']) {
    await page.goto(p);
    await expect(page.locator('.article'), p).toContainText(TITLE);
    await expect(page.locator('#related a[href$="pretraining/synthetic-data/"]'), p).toHaveCount(1);
  }
  await page.goto('pretraining/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 7)).toEqual(['scaling-laws', 'inference-aware-scaling', 'training-stability', 'data-curation', 'data-mixing', 'data-constrained-scaling', 'synthetic-data']);
  await expect(page.locator('article[data-topic="synthetic-data"]')).toContainText('6 道面试题 · 含手撕');
});
