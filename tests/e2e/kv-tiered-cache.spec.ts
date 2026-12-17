import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'inference/kv-tiered-cache/';
const TITLE = 'KV 分层缓存与卸载：显存、主机内存与固态硬盘';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';

const readouts = async (fig: Locator, want: Record<string, string>) => {
  for (const [key, text] of Object.entries(want)) await expect(fig.locator(`[data-v="${key}"]`), key).toHaveText(text);
};
const press = async (fig: Locator, name: string, key: string, times = 1) => {
  const s = fig.getByRole('slider', { name, exact: true });
  await s.focus();
  for (let i = 0; i < times; i++) await s.press(key);
};

/** 指一条曲线：取曲线上靠左的一点（两条线在右边靠得近），往下挪 3px，落在 2px 宽的线外、10px 宽的透明命中线里；先确认这一点上最上面的是这条线的命中线 */
async function pointAtCurve(page: Page, hit: Locator, mobile: boolean, at = 0.12) {
  await hit.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  const xy = await hit.evaluate((el, f) => {
    const p = el as SVGPathElement;
    const q = p.getPointAtLength(p.getTotalLength() * f);
    const m = p.getScreenCTM()!;
    return { x: m.a * q.x + m.c * q.y + m.e, y: m.b * q.x + m.d * q.y + m.f + 3 };
  }, at);
  const top = await page.evaluate(({ x, y }) => {
    const el = document.elementFromPoint(x, y);
    return `${el?.getAttribute('class')} ${el?.closest('[data-hl]')?.getAttribute('data-hl')}`;
  }, xy);
  expect(top).toBe(`kvt__hit ${await hit.evaluate((el) => el.closest('[data-hl]')!.getAttribute('data-hl'))}`);
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}

test('the explorable: from the disk 16K tokens of the GQA model just load faster, host memory always does, and MHA moves the crossover right', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  const plot = fig.locator('.kvt');
  await expect(fig.getByRole('slider', { name: '前缀长度', exact: true })).toHaveAttribute('aria-valuetext', '16K');
  await expect(fig.getByRole('slider', { name: 'KV 存在', exact: true })).toHaveAttribute('aria-valuetext', '本地固态硬盘');
  await expect(fig.getByRole('slider', { name: '模型', exact: true })).toHaveAttribute('aria-valuetext', 'GQA，8 个 KV head');
  await expect(fig.locator('.kvt__other')).toHaveCount(2);
  await readouts(fig, { load: '536.9 毫秒', re: '554.2 毫秒', faster: '读回更快', cross: '13.6K' });
  await expect(fig.locator('.kvt__row[data-hl="load"]')).toHaveText('读回：16K × 128 KiB ÷ 4 GB/s = 536.9 毫秒');
  await expect(fig.locator('.kvt__cross')).toHaveCount(1);
  // 主机内存：每个 token 读回都比重算的线性层快，没有交点
  await press(fig, 'KV 存在', 'Home');
  await expect(plot).toHaveAttribute('data-link', 'host');
  await expect(fig.getByRole('slider', { name: 'KV 存在', exact: true })).toHaveAttribute('aria-valuetext', '主机内存（PCIe）');
  await readouts(fig, { load: '67.1 毫秒', re: '554.2 毫秒', faster: '读回更快', cross: '多长都是读回快' });
  await expect(fig.locator('.kvt__cross')).toHaveCount(0);
  await press(fig, 'KV 存在', 'ArrowRight');
  await expect(fig.getByRole('slider', { name: 'KV 存在', exact: true })).toHaveAttribute('aria-valuetext', '别的机器（RDMA）');
  await readouts(fig, { load: '171.8 毫秒', cross: '多长都是读回快' });
  // MHA：每个 token 的 KV 是 GQA 的 4 倍，经 RDMA 有了交点，16K 时重算快
  await press(fig, '模型', 'End');
  await expect(plot).toHaveAttribute('data-model', 'mha');
  await expect(fig.getByRole('slider', { name: '模型', exact: true })).toHaveAttribute('aria-valuetext', 'MHA，32 个 KV head');
  await expect(fig.locator('.kvt__note')).toContainText('三种读回的带宽都是假设的（主机内存经 PCIe 32 GB/s、经 RDMA（远程直接内存访问）从别的机器 12.5 GB/s、本地固态硬盘 4 GB/s）');
  await readouts(fig, { load: '687.2 毫秒', re: '554.2 毫秒', faster: '重算更快', cross: '34.1K' });
  await expect(fig.locator('.kvt__cross')).toHaveCount(1);
  await press(fig, '前缀长度', 'End');
  await expect(fig.getByRole('slider', { name: '前缀长度', exact: true })).toHaveAttribute('aria-valuetext', '128K');
  await readouts(fig, { load: '5.50 秒', re: '11.00 秒', faster: '读回更快' });
  // 固态硬盘上的 MHA：交点在 128K 以外，读数照写，图上不画
  await press(fig, 'KV 存在', 'End');
  await readouts(fig, { load: '17.18 秒', faster: '重算更快', cross: '233.4K' });
  await expect(fig.locator('.kvt__cross')).toHaveCount(0);
  await press(fig, '前缀长度', 'Home');
  await readouts(fig, { load: '134.2 毫秒', re: '27.8 毫秒', faster: '重算更快' });
  expect(errors).toEqual([]);
});

test('pointing at a curve, the crossover or a readout lights the same thing and its line of code', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  // 交点：空心圆 + 交点那一行 + crossover 的 return
  await point(fig.locator('.kvt__cross circle'), mobile);
  await expect(fig.locator('.kvt__row[data-hl-on] [data-v="cross"]')).toHaveText('13.6K');
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('return 2 * peak * per_token / (4 * hidden * layers) - 1');
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  // 默认状态：可见的重算曲线上的点，指到的是重算，不是盖在上面的读回命中线
  const curve = fig.locator('.kvt__re .kvt__curve');
  await curve.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  const hits = await curve.evaluate((el) => {
    const p = el as SVGPathElement;
    const m = p.getScreenCTM()!;
    const len = p.getTotalLength();
    let n = 0;
    for (let i = 0; i < 49; i++) {
      const q = p.getPointAtLength((len * (i + 0.5)) / 49);
      const hit = document.elementFromPoint(m.a * q.x + m.c * q.y + m.e, m.b * q.x + m.d * q.y + m.f);
      if (hit?.closest('[data-hl]')?.getAttribute('data-hl') === 'recompute') n++;
    }
    return n;
  });
  expect(hits).toBeGreaterThanOrEqual(40);
  // 换到主机内存，两条线离得远
  await press(fig, 'KV 存在', 'Home');
  await pointAtCurve(page, fig.locator('g[data-hl="recompute"] > .kvt__hit'), mobile);
  await expect(fig.locator('.kvt__row[data-hl-on] [data-v="re"]')).toHaveText('554.2 毫秒');
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('attn = max(tokens * kv_per_token / hbm_bw, 4 * hidden * layers * pairs / peak)');
  await expect(page.locator('[data-hl-on]')).toHaveCount(4);
  await pointAtCurve(page, fig.locator('g[data-hl="load"] > .kvt__hit'), mobile);
  await expect(fig.locator('.kvt__row[data-hl-on] [data-v="load"]')).toHaveText('67.1 毫秒');
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('return tokens * kv_per_token / bandwidth');
  await expect(page.locator('[data-hl-on]')).toHaveCount(4);
  // 没有交点时那一行不链代码
  await point(fig.locator('.kvt__row').nth(2), mobile);
  await expect(page.locator('[data-hl-on]')).toHaveCount(0);
  await point(fig.locator('.kvt__row[data-hl="load"]'), mobile);
  await expect(fig.locator('.kvt__load[data-hl-on]')).toHaveCount(1);
  await expect(page.locator('[data-hl-on]')).toHaveCount(4);
});

test('each linked line of the code lights its curve and readout', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  await hydrate(page, FIG);
  const code = page.locator(CODE);
  for (const [key, text, n] of [
    ['load', 'return tokens * kv_per_token / bandwidth', 4],
    ['recompute', 'attn = max(tokens * kv_per_token / hbm_bw, 4 * hidden * layers * pairs / peak)', 4],
    ['cross', 'return 2 * peak * per_token / (4 * hidden * layers) - 1', 3],
  ] as const) {
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(text);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('the code is the cost model of the figure plus a tiered cache, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/inference/kv_tiered_cache.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def kv_bytes_per_token(layers, kv_heads, head_dim, bytes_per_value=2):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 6 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(0);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  for (const title of ['Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT', 'Prefix caching：radix tree、前缀命中与驱逐', 'PagedAttention：分页的 KV cache、块表与写时复制', 'MHA / MQA / GQA / MLA']) {
    await expect(page.locator('.article'), title).toContainText(`「${title}」那一页`);
  }
});

test('the recompute curve keeps the accent colour and the load curve the warning colour in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  const stroke = (sel: string) => fig.locator(sel).evaluate((el) => getComputedStyle(el).stroke);
  const accent = await tokenColor(page, '--accent');
  expect(await stroke('.kvt__re .kvt__curve')).toBe(accent);
  expect(await stroke('.kvt__load .kvt__curve')).toBe(await tokenColor(page, '--warn-text'));
  expect(await fig.locator('[data-v="load"]').evaluate((el) => getComputedStyle(el).color)).toBe(accent);
  expect(await fig.locator('.kvt__re .kvt__dot').evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
});

test('the figure fits, the ticks stay inside the plot, and the slider values stay on one line', async ({ page }) => {
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  await expectFiguresFit(page);
  for (const [name, key] of [['模型', 'End'], ['KV 存在', 'Home']] as const) await press(fig, name, key); // 取值最长的两个：「MHA，32 个 KV head」「主机内存（PCIe）」
  await expectFiguresFit(page);
  const boxes = await fig.locator('.kvt__tick').evaluateAll((els) => els.map((el) => (el as SVGGraphicsElement).getBBox()).map((b) => [b.x, b.x + b.width, b.y, b.y + b.height]));
  expect(boxes).toHaveLength(6 + 8 + 1);
  for (const [x0, x1, y0, y1] of boxes) {
    expect(x0).toBeGreaterThanOrEqual(0);
    expect(x1).toBeLessThanOrEqual(300);
    expect(y0).toBeGreaterThanOrEqual(0);
    expect(y1).toBeLessThanOrEqual(168);
  }
  const values = await fig.locator('.viz-slider__value').evaluateAll((els) => els.map((el) => el.getBoundingClientRect().height / parseFloat(getComputedStyle(el).fontSize)));
  expect(values).toHaveLength(3);
  for (const h of values) expect(h).toBeLessThan(2);
});

test('the glossary sends RDMA here; paged-attention, prefix-caching and pd-disaggregation point here', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('#gl-rdma')).toHaveCount(1);
  await expect(page.locator('#gl-rdma .gl-pop__link')).toHaveCount(0); // 当前页就是详解
  const others = ['inference/paged-attention', 'inference/prefix-caching', 'inference/pd-disaggregation'];
  await expect(page.locator('#related a')).toHaveCount(others.length);
  for (const other of others) {
    await expect(page.locator(`#related a[href$="${other}/"]`), other).toHaveCount(1);
    await page.goto(`${other}/`);
    await expect(page.locator('#related a[href$="inference/kv-tiered-cache/"]'), other).toHaveCount(1);
    await expect(page.locator('.article'), other).toContainText(`「${TITLE}」那一页`);
    await page.goto(URL);
  }
});

test('the inference module lists kv-tiered-cache sixth, with code', async ({ page }) => {
  await page.goto('inference/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 6)).toEqual(['prefill-decode', 'flash-attention', 'paged-attention', 'continuous-batching', 'prefix-caching', 'kv-tiered-cache']);
  await expect(page.locator('article[data-topic="kv-tiered-cache"]')).toContainText('5 道面试题 · 含手撕');
});
