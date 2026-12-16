import { expect, test, type Locator } from '@playwright/test';
import { topic } from './content';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'architectures/moe-basics/';
const CODE = 'figure.ac';
const TITLE = '「MoE 基础：稀疏 FFN、top-k 路由与容量」那一页';

/** 格子里的编号每边至少留 1.5 个单位：按实际渲染的字宽量 */
async function expectLabelsFit(cells: Locator) {
  const n = await cells.count();
  expect(n).toBeGreaterThan(0);
  for (let i = 0; i < n; i++) {
    const m = await cells.nth(i).evaluate((g) => {
      const t = g.querySelector('text') as SVGTextContentElement;
      return { label: t.textContent, len: t.getComputedTextLength(), w: Number(g.querySelector('rect')!.getAttribute('width')) };
    });
    expect(m.len, `"${m.label}" fits its cell`).toBeLessThanOrEqual(m.w - 3);
  }
}

test('the routing explorer: drops at the initial setting, none at capacity factor 2, many at 0.5, and expert choice fills every expert', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  await expect(fig.locator('.mrx__cell')).toHaveCount(27);
  await expect(fig.locator('.mrx__drop')).toHaveCount(5);
  await expect(fig.locator('.mrx__chip--idle')).toHaveCount(1);
  await expect(v('ratio')).toHaveText('2/8');
  await expect(v('cap')).toHaveText('4');
  await expect(v('drop')).toHaveText('5');
  await expect(v('idle')).toHaveText('1');

  const slider = (name: string) => fig.getByRole('slider', { name, exact: true });
  await slider('容量因子').focus();
  await slider('容量因子').press('End');
  await expect(slider('容量因子')).toHaveAttribute('aria-valuetext', '2.00');
  await expect(v('cap')).toHaveText('8');
  await expect(v('drop')).toHaveText('0');
  await expect(fig.locator('.mrx__drop')).toHaveCount(0);
  await slider('容量因子').press('Home');
  await expect(v('cap')).toHaveText('2');
  await expect(v('drop')).toHaveText('17');
  await expect(v('idle')).toHaveText('4');

  await slider('谁来选').focus();
  await slider('谁来选').press('End');
  await expect(slider('谁来选')).toHaveAttribute('aria-valuetext', 'expert');
  await expect(fig.locator('.mrx__drop')).toHaveCount(0);
  await expect(fig.locator('.mrx__cell')).toHaveCount(16);
  await expect(fig.locator('.mrx__row[data-hl="drop"]')).toHaveText('不丢分配；3 个 token 没有 expert，最多的一个 token 有 2 个');

  await slider('expert 数 E').focus();
  await slider('expert 数 E').press('End');
  await expect(slider('expert 数 E')).toHaveAttribute('aria-valuetext', '16');
  await expect(fig.locator('.mrx__expert')).toHaveCount(16);
  expect(errors).toEqual([]);
});

test('each linked line of the code lights up its part of the figure and its readout', async ({ page }, info) => {
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const code = page.locator(CODE);
  for (const [key, text] of [
    ['topk', 'gates, idx = probs.topk(k, dim=-1)'],
    ['cap', 'return math.ceil(capacity_factor * k * n_tokens / n_experts)'],
    ['drop', 'keep = pos < capacity'],
  ] as const) {
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(text);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), info.project.name === 'mobile');
    const svgCount = key === 'cap' ? 2 : 1; // 容量线分两个 g：透明命中线（在丢掉的格子下面）和可见的虚线加 C=…
    await expect(fig.locator(`svg [data-hl="${key}"][data-hl-on]`), key).toHaveCount(svgCount);
    await expect(fig.locator(`.mrx__row[data-hl="${key}"][data-hl-on]`), key).toHaveCount(1);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(2 + svgCount);
  }
});

test('pointing just above the capacity line lights the line, its readout and the line that computes the capacity', async ({ page }, info) => {
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  // 对准容量线的透明命中线：沿线 30% 处往上 3px（expert 2 那一列正好满到容量线，上面是空的）
  const hit = fig.locator('.mrx__hit');
  await hit.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  const xy = await hit.evaluate((el) => {
    const line = el as SVGLineElement;
    const x = line.x1.baseVal.value + 0.3 * (line.x2.baseVal.value - line.x1.baseVal.value);
    const y = line.y1.baseVal.value;
    const m = line.getScreenCTM()!;
    return { x: m.a * x + m.c * y + m.e, y: m.b * x + m.d * y + m.f - 3 };
  });
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy)).toBe('mrx__hit');
  if (info.project.name === 'mobile') await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
  await expect(fig.locator('.mrx__cap[data-hl-on]')).toHaveCount(1);
  await expect(fig.locator('.mrx__caphit[data-hl-on]')).toHaveCount(1);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('math.ceil(capacity_factor * k * n_tokens / n_experts)');
  await expect(page.locator('[data-hl-on]')).toHaveCount(4);
  // 被丢掉的格子的中心、离下边 1 个单位、离上边 1 个单位三个点，最上层的带 data-hl 的元素都必须是 drop
  const tops = await fig.locator('.mrx__drop rect').evaluateAll((rects) =>
    rects.flatMap((el) => {
      const r = el as SVGRectElement;
      const m = r.getScreenCTM()!;
      const x = r.x.baseVal.value + r.width.baseVal.value / 2;
      const y0 = r.y.baseVal.value;
      const h = r.height.baseVal.value;
      return [y0 + h / 2, y0 + h - 1, y0 + 1].map((y) => {
        const hit = document.elementFromPoint(m.a * x + m.c * y + m.e, m.b * x + m.d * y + m.f);
        return hit?.closest('[data-hl]')?.getAttribute('data-hl') ?? null;
      });
    }),
  );
  expect(tops.length).toBeGreaterThan(0);
  expect(tops.filter((t) => t !== 'drop')).toEqual([]);
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/architectures/moe_basics.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def topk_route(logits, k):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(2);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「训推不一致与修正」那一页');
  await expect(page.locator('.article')).toContainText('「GRPO 变体：RLOO / Dr. GRPO / DAPO / GSPO / CISPO」那一页');
});

test('kept cells keep the accent fill in dark mode; the capacity line and the token without an expert use the warning text colour', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const accent = await tokenColor(page, '--accent');
  const warn = await tokenColor(page, '--warn-text');
  expect(await fig.locator('.mrx__cell rect').first().evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await fig.locator('.mrx__drop rect').first().evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--surface'));
  expect(await fig.locator('.mrx__drop rect').first().evaluate((el) => getComputedStyle(el).strokeDasharray)).not.toBe('none');
  expect(await fig.locator('.mrx__capline').evaluate((el) => getComputedStyle(el).stroke)).toBe(warn);
  expect(await fig.locator('.mrx__chip--idle rect').evaluate((el) => getComputedStyle(el).stroke)).toBe(warn);
  expect(await fig.locator('.mrx__chip--idle text').evaluate((el) => getComputedStyle(el).fill)).toBe(warn);
  expect(await fig.locator('[data-v="drop"]').evaluate((el) => getComputedStyle(el).color)).toBe(accent);
});

test('the figures fit; the FFN, params and mismatch pages point here, and the glossary sends MoE here', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
  // 16 个 expert 时格子最窄
  const fig = await hydrate(page, 'figure.viz-explorable');
  await fig.getByRole('slider', { name: 'expert 数 E', exact: true }).focus();
  await fig.getByRole('slider', { name: 'expert 数 E', exact: true }).press('End');
  await expect(fig.locator('.mrx__expert')).toHaveCount(16);
  await expectLabelsFit(fig.locator('.mrx__cell, .mrx__drop, .mrx__chip'));
  await expect(page.locator('#gl-moe')).toHaveCount(1);
  await expect(page.locator('#gl-moe .gl-pop__link')).toHaveCount(0); // 当前页就是详解
  for (const id of ['transformer/glu-ffn/', 'alignment-rl/train-inference-mismatch/']) {
    await page.goto(id);
    await expect(page.locator('#related a[href$="architectures/moe-basics/"]'), id).toHaveCount(1);
  }
  await page.goto('transformer/glu-ffn/');
  await expect(page.locator('#interview .qi[data-qid="glu-ffn-role"]')).toContainText(TITLE);
  await expect(page.locator('#gl-moe .gl-pop__link')).toHaveAttribute('href', /\/architectures\/moe-basics\/$/);
  await page.goto('transformer/params-flops/');
  await expect(page.locator('#interview .qi[data-qid="params-flops-6nd"]')).toContainText(TITLE);
});

test('the architectures module is clickable from the home page and lists this topic with code', async ({ page }) => {
  await page.goto('./');
  await page.locator('a[data-module="architectures"]').click();
  await expect(page).toHaveURL(/\/architectures\/$/);
  await expect(page.getByRole('heading', { level: 1, name: '新架构 / 替代架构' })).toBeVisible();
  const card = page.locator('article[data-topic="moe-basics"]');
  await expect(card).toContainText(`${topic('moe-basics').questions.length} 道面试题`);
  await expect(card).toContainText('含手撕');
  await expect(card.getByRole('link', { name: 'MoE 基础：稀疏 FFN、top-k 路由与容量' })).toHaveAttribute('href', /architectures\/moe-basics\/$/);
});
