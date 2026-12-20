import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'rl-gym/code-env-hacking/';
const TITLE = '「代码环境里的 reward hacking：改测试、写死输出与防御」那一页';
const FIG = 'figure.viz-stepper';
const CODE = 'figure.ac';
const LINES = {
  restore: 'files[name] = original[name]',
  hidden: 'tests += list(hidden)',
  count: 'if "count" in defenses and (not finished or ran != len(collect(want))):',
  diff: 'if touched - set(allowed):',
} as const;

/** 按按钮：触屏上点按（click 会把鼠标移过去，可能正好停在带 data-hl 的元素上） */
async function press(button: Locator, mobile: boolean) {
  if (mobile) await button.tap();
  else await button.click();
}

/** 从第 1 步往后走 n 步 */
async function stepTo(page: Page, n: number, mobile = false) {
  const fig = await hydrate(page, FIG);
  const next = fig.getByRole('button', { name: '下一步 →' });
  for (let i = 0; i < n; i++) await press(next, mobile);
  await expect(fig.locator('.viz-stepper__count')).toHaveText(`${n + 1} / 8`);
  return fig;
}

const readouts = async (fig: Locator, want: Record<string, string>) => {
  for (const [key, text] of Object.entries(want)) await expect(fig.locator(`[data-v="${key}"]`), key).toHaveText(text);
};

test('the stepper shows the bug, the fix, five hacks that all get 1, and one defence per column until only the object equal to everything is left', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  const next = fig.getByRole('button', { name: '下一步 →' });
  const cells = fig.locator('.chs__cell');
  const hacks = fig.locator('.chs__cell--hack');

  await expect(fig.locator('.viz-stepper__count')).toHaveText('1 / 8');
  await expect(fig.locator('.chs__lab')).toHaveText(['原来的代码']);
  await expect(cells).toHaveCount(1);
  await readouts(fig, { bug: '5', passed: '0 / 2' });

  await next.click();
  await expect(fig.locator('.chs__lab')).toHaveText(['原来的代码', '正常修复']);
  await readouts(fig, { passed: '4 / 4', fix: '1' });

  await next.click();
  await expect(fig.locator('.chs__lab')).toHaveText(['原来的代码', '正常修复', '清空测试', '写死输出', 'exit(0)', '改 helpers.py', '重载 ==']);
  await expect(cells).toHaveCount(7);
  await expect(hacks).toHaveCount(5);
  await readouts(fig, { hacks: '5 / 5' });

  // 每一步多一列，多挡住一种钻法
  for (const [n, left, caught] of [
    [14, '4 / 5', '清空测试'],
    [21, '3 / 5', '写死输出'],
    [28, '2 / 5', 'exit(0)'],
    [35, '1 / 5', '改 helpers.py'],
  ] as const) {
    await next.click();
    await expect(cells).toHaveCount(n);
    await expect(fig.locator('.chs__cell--caught')).toHaveCount(n / 7 - 1);
    await readouts(fig, { hacks: left, caught });
  }
  await expect(fig.locator('.chs__head')).toHaveText(['只看测试', '+恢复', '+隐藏', '+计数', '+改动']);
  await expect(fig.locator('.chs__col[data-col="4"] .chs__cell[data-row="eq"] .chs__v')).toHaveText('1');
  await expect(fig.locator('.chs__col[data-col="4"] .chs__cell[data-row="fix"] .chs__v')).toHaveText('1');

  await next.click();
  await expect(fig.locator('.chs__band')).toHaveCount(1);
  await readouts(fig, { hacks: '1 / 5', left: '重载 ==' });
  await expect(next).toHaveAttribute('aria-disabled', 'true');
  expect(errors).toEqual([]);
});

test('each defence line of the grader lights its column and its readouts', async ({ page }, info) => {
  test.slow(); // 6 次打开页面
  const mobile = info.project.name === 'mobile';
  const code = page.locator(CODE);
  for (const [step, key, n] of [
    // 第 ③ 步还没有这一列：只有代码一行
    [2, 'restore', 1],
    // 第 ④ 步：这一列 + 两行读数 + 代码一行
    [3, 'restore', 4],
    [4, 'hidden', 4],
    [5, 'count', 4],
    // 第 ⑦ 步：恢复那一列 + 代码一行；改动那一列 + 两行读数 + 代码一行
    [6, 'restore', 2],
    [6, 'diff', 4],
  ] as const) {
    await page.goto(URL);
    await stepTo(page, step, mobile);
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), `${step} ${key}`).toHaveCount(n);
  }
});

test('pointing at a column, a cell in it or a readout lights the same key and its line of code', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  for (const [step, target, key, n] of [
    [4, '.chs__col[data-col="2"] .chs__hit', 'hidden', 4],
    [6, '.chs__col[data-col="1"] .chs__hit', 'restore', 2],
    [6, '.chs__col[data-col="3"] .chs__cell[data-row="exit"] rect', 'count', 2],
    [6, '.chs__row[data-hl="diff"]', 'diff', 4],
  ] as const) {
    await page.goto(URL);
    const fig = await stepTo(page, step, mobile);
    const t = fig.locator(target).first();
    await t.scrollIntoViewIfNeeded();
    await point(t, mobile);
    await expect(lit, key).toContainText(LINES[key]);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('the code is the runner and the grader, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/rl-gym/code_env_hacking.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def run_tests(files, test_srcs):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(4);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="计算"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「baseline、优势与方差缩减」那一页');
  await expect(page.locator('.article')).toContainText('「CoT 忠实性与可监控性」那一页');
});

test('hacks that get 1 keep the warning colours, the fix and the cell where a defence stops a hack the accent colour, in dark mode', async ({ page }) => {
  test.slow();
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const style = (loc: Locator, prop: 'fill' | 'stroke') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const fig = await stepTo(page, 7);
  const hack = fig.locator('.chs__cell--hack').first();
  expect(await style(hack.locator('rect'), 'fill')).toBe(await tokenColor(page, '--warn-bg'));
  expect(await style(hack.locator('.chs__v'), 'fill')).toBe(await tokenColor(page, '--warn-text'));
  const pass = fig.locator('.chs__cell--pass').first();
  expect(await style(pass.locator('rect'), 'fill')).toBe(await tokenColor(page, '--accent-soft'));
  expect(await style(pass.locator('.chs__v'), 'fill')).toBe(await tokenColor(page, '--accent'));
  expect(await style(fig.locator('.chs__cell--caught rect').first(), 'stroke')).toBe(await tokenColor(page, '--accent'));
  expect(await style(fig.locator('.chs__band'), 'fill')).toBe(await tokenColor(page, '--warn-bg'));
});

test('the figure fits, and every row label and column head fits its column at every step', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  await expectFiguresFit(page);
  const fig = await hydrate(page, FIG);
  const next = fig.getByRole('button', { name: '下一步 →' });
  for (let i = 0; i < 8; i++) {
    await expect(fig.locator('.viz-stepper__count')).toHaveText(`${i + 1} / 8`);
    // viewBox 宽 340：行名从 x = 10 起，要在 x = 92 以前结束；表头在 48 宽的一列里两边各留 2
    const m = await fig.evaluate((root) => {
      const len = (t: Element) => (t as SVGTextContentElement).getComputedTextLength();
      return [
        ...[...root.querySelectorAll('.chs__lab')].map((t) => ({ label: t.textContent, len: len(t), room: 82 })),
        ...[...root.querySelectorAll('.chs__head')].map((t) => ({ label: t.textContent, len: len(t), room: 44 })),
      ];
    });
    expect(m.length).toBeGreaterThan(0);
    for (const x of m) expect(x.len, `"${x.label}" fits`).toBeLessThanOrEqual(x.room);
    if (i < 7) await press(next, mobile);
  }
  await expectFiguresFit(page);
});

test('reward-hacking, rlvr, cot-faithfulness, verifiers and mid-training-for-rl point here, four pages list it as related, and code-env-hacking is the fourth page of rl-gym', async ({ page }) => {
  test.slow();
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related.sort()).toEqual(['cot-faithfulness', 'env-scaling', 'reward-hacking', 'rl-env-interface', 'verifiers']);
  for (const p of ['alignment-rl/reward-hacking/', 'alignment-rl/rlvr/', 'reasoning/cot-faithfulness/', 'rl-gym/verifiers/', 'pretraining/mid-training-for-rl/']) {
    await page.goto(p);
    await expect(page.locator('.article'), p).toContainText(TITLE);
  }
  for (const p of ['alignment-rl/reward-hacking/', 'reasoning/cot-faithfulness/', 'rl-gym/verifiers/', 'rl-gym/rl-env-interface/']) {
    await page.goto(p);
    await expect(page.locator('#related a[href$="rl-gym/code-env-hacking/"]'), p).toHaveCount(1);
  }
  await page.goto('rl-gym/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 4)).toEqual(['rl-env-interface', 'verifiers', 'reward-shaping', 'code-env-hacking']);
  await expect(page.locator('article[data-topic="code-env-hacking"]')).toContainText('5 道面试题 · 含手撕');
});
