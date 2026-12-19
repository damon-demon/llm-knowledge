import { expect, test, type Locator } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'rl-gym/env-scaling/';
const CODE = 'figure.ac';
const LINES = {
  src: 'ops.append((op, 2 + rng.below(2) if op == "*" else 1 + rng.below(9)))',
  verify: 'return int(bool(nums) and int(nums[-1]) == task["answer"])',
  keep: 'return ok and lo <= k <= hi',
  learn: 'return 0.0 if k == 0 else 1 - k / n',
} as const;
const panel = (page: import('@playwright/test').Page, kind: string) => page.locator(`.esp[data-esp="${kind}"]`);

test('four panels: where the task comes from, how it is judged and which tasks stay, and a table of five sources', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  await expect(page.locator('.cmp__panel')).toHaveCount(4);
  await expect(page.locator('.cmp__name')).toHaveText(['真实仓库', '合成 bug', '程序生成', '自我出题']);
  await expect(page.locator('.cmp__arrow:visible')).toHaveCount(0);
  await expect(page.locator('.esp')).toHaveCount(4);
  await expect(page.locator('.esp__line .esp__k')).toHaveText(['任务', '判分', '任务', '判分', '任务', '判分', '任务', '判分']);

  const repo = panel(page, 'repo');
  await expect(repo.locator('.esp__item')).toHaveText([/修复前失败、修复后通过\s*留下/, /由失败变通过\s*扔掉/, /跑不起来\s*扔掉/]);
  await expect(panel(page, 'bug').locator('.esp__tag')).toHaveText(['留下', '扔掉']);

  const gen = panel(page, 'gen');
  await expect(gen.locator('.esp__rule')).toHaveText('解题者答 10 次，对 3 到 7 次的留下');
  await expect(gen.locator('.esp__what')).toHaveText(['6 +6 = ?', '6 +6 −1 ×2 ×2 = ?', '6 +6 −1 ×2 ×2 ×2 −2 ×2 +4 = ?']);
  await expect(gen.locator('.esp__tag')).toHaveText(['对 8 次，太简单', '对 7 次，留下', '对 2 次，太难']);
  await expect(gen.locator('.esp__item--keep .esp__what')).toHaveText(['6 +6 −1 ×2 ×2 = ?']);

  const self = panel(page, 'self');
  await expect(self.locator('.esp__rule')).toHaveText('解题者答 8 次，奖励给出题者');
  await expect(self.locator('.esp__what')).toHaveText(['8 次全对', '对 3 次', '全错']);
  await expect(self.locator('.esp__tag')).toHaveText(['奖励 0', '奖励 0.625', '奖励 0']);
  await expect(self.locator('.esp__item--keep .esp__what')).toHaveText(['对 3 次']);

  await expect(page.locator('.cmp__table thead th')).toHaveText(['类别', '来源', 'verifier', '规模', '真实度', '成本', '风险']);
  await expect(page.locator('.cmp__table tbody th')).toHaveText(['真实仓库', '合成 bug', '程序生成', '合成世界', '自我出题']);
  expect(errors).toEqual([]);
});

test('each linked line of the code lights its rows of the panels and its column of the table', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const code = page.locator(CODE);
  for (const [key, n] of [
    // 「来源」的表头和 5 格 + 四个面板的「任务」行 + 代码一行
    ['src', 11],
    // 「verifier」的表头和 5 格 + 四个面板的「判分」行 + 代码一行
    ['verify', 11],
    // 前三个面板留下和扔掉的行（3 + 2 + 3）+ 代码一行，维度表里没有这一列
    ['keep', 9],
    // 自我出题面板的三行奖励 + 代码一行
    ['learn', 4],
  ] as const) {
    await page.goto(URL);
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('pointing at a row of a panel or a cell of the table lights the same key and its line of code', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  for (const [target, key, n] of [
    ['.esp[data-esp="bug"] .esp__line[data-hl="src"]', 'src', 11],
    ['.cmp__table td[data-hl="verify"]', 'verify', 11],
    ['.esp[data-esp="gen"] .esp__item--keep', 'keep', 9],
    ['.esp[data-esp="self"] .esp__item--drop', 'learn', 4],
  ] as const) {
    await page.goto(URL);
    const t = page.locator(target).first();
    await t.scrollIntoViewIfNeeded();
    await point(t, mobile);
    await expect(lit, key).toContainText(LINES[key]);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('the rules light nothing, and the code is the generator, the verifier, the filters, dedup and the reward', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('.esp__rule[data-hl]')).toHaveCount(0);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/rl-gym/env_scaling.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def make_task(seed, difficulty):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(4);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(0);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  for (const title of ['baseline、优势与方差缩减', 'Verifier：规则匹配、代码沙箱与模型判定', '代码环境里的 reward hacking：改测试、写死输出与防御']) {
    await expect(page.locator('.article'), title).toContainText(`「${title}」那一页`);
  }
});

test('kept rows take the accent frame and dropped rows the muted dashed one, in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const style = (loc: Locator, prop: 'color' | 'backgroundColor' | 'borderTopColor' | 'borderTopStyle') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const kept = page.locator('.esp__item--keep').first();
  expect(await style(kept, 'borderTopColor')).toBe(await tokenColor(page, '--accent'));
  expect(await style(kept, 'borderTopStyle')).toBe('solid');
  expect(await style(kept.locator('.esp__tag'), 'color')).toBe(await tokenColor(page, '--accent'));
  expect(await style(kept.locator('.esp__tag'), 'backgroundColor')).toBe(await tokenColor(page, '--accent-soft'));
  const dropped = page.locator('.esp__item--drop').first();
  expect(await style(dropped, 'borderTopColor')).toBe(await tokenColor(page, '--viz-muted'));
  expect(await style(dropped, 'borderTopStyle')).toBe('dashed');
  expect(await style(dropped.locator('.esp__tag'), 'color')).toBe(await tokenColor(page, '--text-2'));
});

test('the panels fit, no text sticks out of its row, and each panel note stays on one line', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
  const over = await page.locator('.esp__item, .esp__line').evaluateAll((rows) =>
    rows.flatMap((r) => [...r.children].filter((c) => c.getBoundingClientRect().right > r.getBoundingClientRect().right + 0.5).map((c) => c.textContent)),
  );
  expect(over).toEqual([]);
  // 说明的行数按 Range 的矩形数不同的 top，不用元素高度（含 padding）
  const lines = await page.locator('.cmp__note').evaluateAll((ns) =>
    ns.map((n) => {
      const r = document.createRange();
      r.selectNodeContents(n);
      return new Set([...r.getClientRects()].map((x) => Math.round(x.top))).size;
    }),
  );
  expect(lines).toEqual([1, 1, 1, 1]);
});

test('four pages point here, four list it as related, and env-scaling is the seventh page of rl-gym', async ({ page }) => {
  test.slow();
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related.sort()).toEqual(['code-env-hacking', 'difficulty-curriculum', 'synthetic-data', 'tool-use-rl', 'verifiers']);
  const title = '「环境规模化：真实仓库、合成环境与自动出题」那一页';
  for (const p of ['rl-gym/verifiers/', 'rl-gym/tool-use-rl/', 'rl-gym/rl-env-interface/', 'pretraining/synthetic-data/']) {
    await page.goto(p);
    await expect(page.locator('.article'), p).toContainText(title);
  }
  for (const p of ['rl-gym/verifiers/', 'rl-gym/code-env-hacking/', 'rl-gym/tool-use-rl/', 'pretraining/synthetic-data/']) {
    await page.goto(p);
    await expect(page.locator('#related a[href$="rl-gym/env-scaling/"]'), p).toHaveCount(1);
  }
  await page.goto('rl-gym/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 7)).toEqual(['rl-env-interface', 'verifiers', 'reward-shaping', 'code-env-hacking', 'tool-use-rl', 'multi-turn-credit', 'env-scaling']);
  await expect(page.locator('article[data-topic="env-scaling"]')).toContainText('5 道面试题 · 含手撕');
});
