import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'pretraining/training-stability/';
const TITLE = '「训练稳定性：loss spike、z-loss 与输出 logit 发散」那一页';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const LINES = {
  lse: ['return m.squeeze(-1) + (logits - m).exp().sum(dim=-1).log()'],
  ce: ['return (log_z(logits) - z_y).mean()'],
  zloss: ['return c_z * log_z(logits).pow(2).mean()'],
  grad: ['return 2 * c_z * log_z(logits).unsqueeze(-1) * logits.softmax(dim=-1) / n'],
  bf16: ['return torch.ldexp(torch.ones((), dtype=torch.float64), k - 8)'],
} as const;
/** 每个 key 在图里挂了几个元素：lse 是 log Z 的竖线和读数，ce 是交叉熵那一行条形和读数，grad 是 z-loss 那一行条形和各分量之和的读数，zloss、bf16 各是一行读数 */
const IN_FIG = { lse: 2, ce: 2, zloss: 1, grad: 2, bf16: 1 } as const;
const S = { c: 'c（每个 logit 加的数）', s: 's（每个 logit 乘的数）', cz: 'c_z（z-loss 的系数）' } as const;

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, k: keyof typeof S) => fig.getByRole('slider', { name: S[k], exact: true });
const reads = (fig: Locator) => Promise.all(['logz', 'ce', 'zloss', 'gsum', 'maxabs', 'range', 'spacing'].map((k) => fig.locator(`[data-v="${k}"]`).textContent()));

test('c = 0, s = 1.0 and c_z = 10⁻⁴ start at log Z = 3.56 and a cross-entropy of 1.158, the shift moves log Z but not the cross-entropy, and each slider moves its own input', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.zlx');
  const at = async (c: string, s: string, cz: string, label: string, text: string) => {
    await expect(box).toHaveAttribute('data-c', c);
    await expect(box).toHaveAttribute('data-s', s);
    await expect(box).toHaveAttribute('data-cz', cz);
    await expect(slider(fig, 'c')).toHaveAttribute('aria-valuetext', text);
    await expect(slider(fig, 's')).toHaveAttribute('aria-valuetext', s);
    await expect(slider(fig, 'cz')).toHaveAttribute('aria-valuetext', label);
  };
  await at('0', '1.0', '0.0001', '10⁻⁴', '0');
  expect(await reads(fig)).toEqual(['3.56', '1.158', '1.27×10⁻³', '7.12×10⁻⁴', '2.50', '[2, 4)', '0.015625']);
  await expect(fig.locator('.zlx__tok')).toHaveCount(16);
  await expect(fig.locator('.zlx__bar')).toHaveCount(32);

  await slider(fig, 'c').press('Home');
  await at('-32', '1.0', '0.0001', '10⁻⁴', '−32');
  // 交叉熵不变，log Z 跟着减了 32
  expect(await reads(fig)).toEqual(['−28.44', '1.158', '8.09×10⁻²', '−5.69×10⁻³', '34.50', '[32, 64)', '0.25']);
  await slider(fig, 's').press('End');
  await at('-32', '3.0', '0.0001', '10⁻⁴', '−32');
  expect(await reads(fig)).toEqual(['−24.53', '0.268', '6.02×10⁻²', '−4.91×10⁻³', '39.50', '[32, 64)', '0.25']);
  await slider(fig, 'cz').press('End');
  await at('-32', '3.0', '0.001', '10⁻³', '−32');
  expect(await reads(fig)).toEqual(['−24.53', '0.268', '6.02×10⁻¹', '−4.91×10⁻²', '39.50', '[32, 64)', '0.25']);
  await slider(fig, 'c').press('End');
  await at('8', '3.0', '0.001', '10⁻³', '+8');
  expect(await reads(fig)).toEqual(['15.47', '0.268', '2.39×10⁻¹', '3.09×10⁻²', '15.20', '[8, 16)', '0.0625']);
  await slider(fig, 'cz').press('Home');
  await at('8', '3.0', '0', '0', '+8');
  expect(await reads(fig)).toEqual(['15.47', '0.268', '0', '0', '15.20', '[8, 16)', '0.0625']);
  // c_z = 0 时 z-loss 那一行的条形高度都是 0
  const heights = await fig.locator('.zlx__bars--z .zlx__bar').evaluateAll((rs) => rs.map((r) => r.getAttribute('height')));
  expect(new Set(heights)).toEqual(new Set(['0']));
  await slider(fig, 's').press('Home');
  await at('8', '0.5', '0', '0', '+8');
  expect(await reads(fig)).toEqual(['10.99', '1.787', '0', '0', '9.20', '[8, 16)', '0.0625']);
  for (let i = 0; i < 2; i++) await slider(fig, 'c').press('ArrowLeft');
  await at('0', '0.5', '0', '0', '0');
  expect(await reads(fig)).toEqual(['2.99', '1.787', '0', '0', '1.25', '[1, 2)', '0.0078125']);
  expect(errors).toEqual([]);
});

test('each linked line lights its marks or readout, and pointing at the figure lights the line', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  for (const key of ['lse', 'ce', 'zloss', 'grad', 'bf16'] as const) {
    const fig = await open(page);
    const lines = page.locator(`${CODE} .ac__ln[data-hl="${key}"]`);
    await expect(lines, key).toHaveCount(LINES[key].length);
    for (const [i, text] of LINES[key].entries()) await expect(lines.nth(i), key).toContainText(text);
    await lines.first().scrollIntoViewIfNeeded();
    await point(lines.first().locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(IN_FIG[key] + LINES[key].length);
    await expect(fig.locator('[data-hl-on]'), key).toHaveCount(IN_FIG[key]);
  }
  const fig = await open(page);
  const lz = fig.locator('.zlx__logz .zlx__lz');
  await lz.scrollIntoViewIfNeeded();
  await point(lz, mobile);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText(LINES.lse[0]);
  await expect(page.locator('[data-hl-on]')).toHaveCount(IN_FIG.lse + 1);
  const bar = fig.locator('.zlx__bars--ce .zlx__bar--y');
  await point(bar, mobile);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText(LINES.ce[0]);
  await expect(fig.locator('.zlx__bars[data-hl-on]')).toHaveCount(1);
  const zbar = fig.locator('.zlx__bars--z .zlx__bar--y');
  await point(zbar, mobile);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText(LINES.grad[0]);
  const row = fig.locator('.zlx__row[data-hl="bf16"]');
  await point(row, mobile);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText(LINES.bf16[0]);
});

test('the code has log Z, the two losses, the gradient, the BF16 spacing, the guard and the rollback, and the page has six questions with one 手撕', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/pretraining/training_stability.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def log_z(logits):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(9); // 8 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(5);
  await expect(code).toContainText('class SpikeGuard:');
  await expect(code).toContainText('def train_with_rollback(targets, n_updates, lr, guard, ckpt_every, skip, max_rollbacks=3):');
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  for (const [type, n] of [['概念', 1], ['计算', 1], ['对比', 1], ['开放', 2], ['手撕', 1]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  const article = page.locator('.article');
  for (const t of [
    '「QK-norm 与 attention logit 增长」那一页',
    '「MoE 负载均衡：辅助损失、z-loss 与 aux-loss-free」那一页',
    '「Scaling law：Kaplan、Chinchilla 与怎样拟合」那一页',
    '「norm 的位置：Post-LN、Pre-LN、Sandwich、Peri-LN」那一页',
    '「Weight Tying 与 Embedding 设计」那一页',
  ])
    await expect(article).toContainText(t);
});

test('the target takes the accent colour, log Z and the z-loss bars the warning colour, the other logits and cross-entropy bars a muted grey, in dark mode, and log Z and the z-loss bars take --warn, not --warn-text, in light mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  const fig = await open(page);
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'strokeWidth') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const accent = await tokenColor(page, '--accent');
  const warn = await tokenColor(page, '--warn');
  const grey = await tokenColor(page, '--text-2');
  expect(await style(fig.locator('.zlx__tok--y'), 'stroke')).toBe(accent);
  expect(await style(fig.locator('.zlx__tok--y'), 'strokeWidth')).toBe('2.5px');
  expect(await style(fig.locator('.zlx__tok:not(.zlx__tok--y)').first(), 'stroke')).toBe(grey);
  expect(await style(fig.locator('.zlx__lz'), 'fill')).toBe(warn);
  expect(await style(fig.locator('.zlx__hit'), 'fill')).toBe('rgba(0, 0, 0, 0)');
  expect(await style(fig.locator('.zlx__bars--ce .zlx__bar--y'), 'fill')).toBe(accent);
  expect(await style(fig.locator('.zlx__bars--ce .zlx__bar:not(.zlx__bar--y)').first(), 'fill')).toBe(grey);
  expect(await style(fig.locator('.zlx__bars--z .zlx__bar').first(), 'fill')).toBe(warn);
  expect(await style(fig.locator('.zlx__bars--z .zlx__bar--y'), 'fill')).toBe(warn);
  // 亮起时接指针的透明矩形不描边（全站的亮起规则不能盖过它）
  await fig.locator('.zlx__logz').evaluate((el) => el.setAttribute('data-hl-on', ''));
  expect(await style(fig.locator('.zlx__hit'), 'stroke')).toBe('none');
  // 浅色下 --warn 和 --warn-text 不同（深色里两者相同），log Z 和 z-loss 的条形用的是 --warn；主题在加载时定，所以重新打开页面
  await page.emulateMedia({ colorScheme: 'light' });
  const light = await open(page);
  const lightWarn = await tokenColor(page, '--warn');
  expect(lightWarn).not.toBe(await tokenColor(page, '--warn-text'));
  expect(await style(light.locator('.zlx__lz'), 'fill')).toBe(lightWarn);
  expect(await style(light.locator('.zlx__bars--z .zlx__bar').first(), 'fill')).toBe(lightWarn);
});

/** 出了画板的字，和压在一起的字 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.zlx svg').evaluate((svg: SVGSVGElement) => {
    const vb = svg.viewBox.baseVal;
    const out: string[] = [];
    // 左右各留 1.5 个单位；上下留 0.5：getBBox 的高度含字体的上下留白，比字形本身高，各平台的字体也不一样
    const texts = [...svg.querySelectorAll<SVGTextElement>('text')];
    for (const t of texts) {
      const b = t.getBBox();
      if (b.x < vb.x + 1.5 || b.y < vb.y + 0.5 || b.x + b.width > vb.x + vb.width - 1.5 || b.y + b.height > vb.y + vb.height - 0.5) out.push(`画板：${t.textContent}`);
    }
    // log Z 的字不压住标题和刻度
    const lz = texts.find((t) => t.textContent === 'log Z')!.getBBox();
    for (const t of texts) {
      if (t.textContent === 'log Z') continue;
      const b = t.getBBox();
      if (lz.x < b.x + b.width && b.x < lz.x + lz.width && lz.y < b.y + b.height && b.y < lz.y + lz.height) out.push(`log Z 压住：${t.textContent}`);
    }
    return out;
  });
}

test('the figure fits, and the labels stay on the board at the four corners of c and s', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  const box = fig.locator('.zlx');
  for (const ck of ['Home', 'End'] as const) {
    await slider(fig, 'c').press(ck);
    for (const sk of ['Home', 'End'] as const) {
      await slider(fig, 's').press(sk);
      await expect(box).toHaveAttribute('data-s', sk === 'Home' ? '0.5' : '3.0');
      expect(await stray(fig), `${ck} ${sk}`).toEqual([]);
    }
  }
  await expectFiguresFit(page);
});

test('qk-norm and moe-load-balancing point here, they, scaling-laws and fault-tolerance list it as related both ways, and it is the third page of the module', async ({ page }) => {
  test.slow();
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['qk-norm', 'moe-load-balancing', 'scaling-laws', 'sgd-momentum-adam', 'fault-tolerance']);
  for (const p of ['transformer/qk-norm/', 'architectures/moe-load-balancing/']) {
    await page.goto(p);
    await expect(page.locator('.article'), p).toContainText(TITLE);
  }
  for (const p of ['transformer/qk-norm/', 'architectures/moe-load-balancing/', 'pretraining/scaling-laws/', 'distributed/fault-tolerance/']) {
    await page.goto(p);
    await expect(page.locator('#related a[href$="pretraining/training-stability/"]'), p).toHaveCount(1);
  }
  await page.goto('pretraining/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 3)).toEqual(['scaling-laws', 'inference-aware-scaling', 'training-stability']);
  await expect(page.locator('article[data-topic="training-stability"]')).toContainText('6 道面试题 · 含手撕');
});
